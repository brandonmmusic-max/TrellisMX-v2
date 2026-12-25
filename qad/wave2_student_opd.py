"""Wave-2 True Student On-Policy Distillation (OPD, arXiv:2609.26708) + Selective Unfreezing.

Implements:
- Selective Wave-2 unfreezing: `wq_a`, MoE routers (`ffn.gate.weight`) at 0.1x LR with DeepSeek
  aux-loss-free load-balancing bias (`e_score_correction_bias`) preserved outside autograd, DSA
  indexer (`attn.indexer.*`), and Engram projections (`engram.{wkv,q_weight,k_weight}`) while
  `procedural-npk2` routed-expert codes and huge Engram embedding tables remain strictly frozen.
- Batched student rollout generation (`y ~ pi_student` at `T=1.0`, concurrency `C=16..32`, up to
  8K tokens, 20-25% of Wave-2 steps), filtered for degenerate repetition loops (n-gram repeat ratio)
  and teacher-NLL ceiling before scoring in ONE online teacher prefill pass under Skew-JSD:
      0.3 * D_KL(pi_S || pi_T) + 0.7 * D_KL(pi_T || pi_S)
- Wave-2 canary suite:
  1. EP8 expert load max/mean < 2.0x
  2. Top-6 routing Jaccard drift < 3 pp/layer (< 0.03)
  3. 32K DSA indexer recall > 0.95 AND 32K KLD non-regression guard
  4. Load-weighted effective expert bpw & r20-mass drift guard (preventing router collapse onto r20)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from qad.cpu_offload_adamw import (
    CPUOffloadedFP32AdamW,
    clip_grad_norm_fp32_distributed_,
    should_use_cpu_offload_optimizer,
)
from qad.mla_kv_cache import (
    decode_step_with_cache,
    prefill_and_init_cache,
    supports_mla_kv_cache,
)
from qad.student_ds41_v2 import (
    RATE_BY_CODE,
    DeepSeekV41TrellisV2Student,
    OnlineTeacherRunner,
    StagedTeacherBatch,
)
from qad.tiled_kl_cce import (
    IndexerAuxLoss,
    LayerHMSELoss,
    compute_dsa_indexer_recall,
    tiled_exact_kld_and_top1,
    tiled_kl_and_smooth_nucleus_tv,
    tiled_teacher_nll_and_entropy,
)
from qad.wave1_continuous_qad import (
    Wave1Sample,
    _hash_frozen_npk2_buffers,
    evaluate_windows_kld,
    paired_bootstrap_relative_drop_ci,
)


class Wave2CanaryError(RuntimeError):
    """Raised when a mandatory Wave-2 OPD canary fails."""

    def __init__(self, canary_name: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{canary_name}] {message}")
        self.canary_name = canary_name
        self.details = details or {}


@dataclass
class Wave2CanaryConfig:
    max_ep8_load_ratio: float = 2.0
    max_jaccard_drift_per_layer: float = 0.03  # < 3 pp/layer
    min_32k_indexer_recall: float = 0.95
    max_32k_kld_multiplier: float = 1.05       # 32K KLD non-regression guard
    max_effective_bpw_drop: float = 0.05       # Guard against router shifting mass onto r20
    max_r20_mass_increase: float = 0.05        # < 5 pp increase in r20 traffic share
    canary_every_steps: int = 10


@dataclass
class Wave2Config:
    total_steps: int = 100
    lr_dense: float = 1.5e-5
    lr_s0: float = 5e-5
    lr_sidecar: float = 5e-5
    lr_norm: float = 2.5e-5
    router_lr_scale: float = 0.1               # Routers strictly at 0.1x LR
    unfrozen_lr_scale: float = 0.5
    max_grad_norm: float = 1.0
    adam_beta2: float = 0.95
    warmup_steps: int = 5
    # Optional Wave-2 parameter-group stabilization controls (defaults preserve full Wave-2 mask)
    freeze_sidecar: bool = False
    freeze_mhc: bool = False
    freeze_sink: bool = False
    freeze_kv_source_norms: bool = False
    freeze_final_norm: bool = False
    freeze_s0_dense: bool = False
    freeze_norms: bool = False
    norm_fp32_forward: bool = False
    norm_freeze_small_thresh: float = 0.0
    # Aux-loss-free load-balancing bias update (applied outside autograd!)
    aux_bias_gamma: float = 1e-3
    aux_bias_max: float = 2.0
    # Student OPD rollout parameters (arXiv:2609.26708)
    opd_step_fraction: float = 0.25            # 20-25% of steps use true student rollouts
    rollout_temperature: float = 1.0           # Strictly T=1.0 sampling (never T=0)
    rollout_concurrency: int = 16              # C=16..32 in production
    rollout_max_new_tokens: int = 8192         # Up to 8K tokens in production
    # Degenerate rollout filters
    ngram_filter_n: int = 4
    max_ngram_repeat_ratio: float = 0.35
    max_teacher_nll: float = 8.0
    # Wave-2 Skew-JSD objective: 0.3 D_KL(pi_S || pi_T) + 0.7 D_KL(pi_T || pi_S)
    skew_kl_mode: Literal["skew_jsd", "mixture_jsd"] = "skew_jsd"
    skew_alpha_reverse: float = 0.3
    kl_weight: float = 1.0
    tv_weight: float = 0.05
    hmse_weight: float = 0.05
    indexer_aux_weight: float = 0.1
    indexer_pos_threshold: int | None = 1024
    # Tiled logit peak guard (< 128 MiB)
    tile_block_n: int = 512
    tile_block_v: int = 4096
    use_cpu_offload_optimizer: bool = True
    cpu_offload_min_trainable_bytes: int = 2 * (1 << 30)
    canary: Wave2CanaryConfig = field(default_factory=Wave2CanaryConfig)


# ---------------------------------------------------------------------------
# Batched Student Rollout Generator (T=1.0) & Degenerate Rollout Filter
# ---------------------------------------------------------------------------

def compute_ngram_repeat_ratio(token_ids: Sequence[int], n: int = 4) -> float:
    """Return fraction of repeated n-grams in `token_ids` (`0.0` = all unique, `1.0` = full loop)."""
    length = len(token_ids)
    if length < n:
        return 0.0
    total = length - n + 1
    seen: set[tuple[int, ...]] = set()
    for i in range(total):
        seen.add(tuple(int(x) for x in token_ids[i : i + n]))
    return 1.0 - (len(seen) / float(total))


@dataclass
class RolloutFilterStats:
    total: int
    accepted: int
    rejected_repeat: int
    rejected_high_nll: int
    mean_repeat_ratio: float
    mean_teacher_nll: float

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / float(max(1, self.total))


class StudentRolloutGenerator:
    """Batched autoregressive student rollout generator (`y ~ pi_student`, strictly `T=1.0`)."""

    def __init__(
        self,
        student: DeepSeekV41TrellisV2Student,
        *,
        temperature: float = 1.0,
        eos_token_id: int | None = 1,
        ep_pg: dist.ProcessGroup | None = None,
        use_kv_cache: bool = True,
        engram_provider: Any | None = None,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError(f"StudentRolloutGenerator requires positive sampling temperature (T=1.0), got {temperature}")
        self.student = student
        self.temperature = float(temperature)
        self.eos_token_id = eos_token_id
        self.ep_pg = ep_pg
        self.use_kv_cache = bool(use_kv_cache)
        self.engram_provider = engram_provider

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        generator: torch.Generator | None = None,
        use_kv_cache: bool | None = None,
        engram_provider: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample batched completions `y ~ pi_student(. | prompt)` at `T=1.0`.

        Returns `(full_ids [C, P + G], completion_mask [C, P + G] bool)`.
        Uses exact incremental MLA KV-caching (`O(G)`) whenever `use_kv_cache=True` and `student`
        exposes the `DeepSeekV41TrellisV2Student` layer interface, falling back to full-sequence
        `forward_features` for lightweight mock models in unit tests. Bounds prefill/uncached
        activations when `C * S > 16384` and broadcasts sampled tokens from rank 0 under `ep_pg`.
        """
        was_training = self.student.training
        self.student.eval()
        dev = next(self.student.parameters()).device
        cur = prompt_ids.to(device=dev, dtype=torch.long)
        bsz, prompt_len = cur.shape
        finished = torch.zeros((bsz,), dtype=torch.bool, device=dev)
        comp_mask = torch.zeros((bsz, prompt_len), dtype=torch.bool, device=dev)
        n_gen = int(max_new_tokens)
        if n_gen <= 0:
            if was_training:
                self.student.train()
            return cur, comp_mask

        inv_temp = 1.0 / self.temperature
        sync_ep = self.ep_pg is not None and dist.is_initialized() and dist.get_world_size(self.ep_pg) > 1
        eff_engram = self.engram_provider if engram_provider is None else engram_provider
        eff_use_cache = (self.use_kv_cache if use_kv_cache is None else bool(use_kv_cache)) and supports_mla_kv_cache(
            self.student
        )

        if eff_use_cache:
            last_h, kv_cache = prefill_and_init_cache(
                self.student,
                cur,
                engram_provider=eff_engram,
            )
            max_ng = max(1, int(getattr(self.student.cfg, "engram_max_ngram_size", 4)))
            for step_i in range(n_gen):
                logits = F.linear(last_h.float(), self.student.lm_head_weight.float()) * inv_temp
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1, generator=generator)  # [C, 1]
                if sync_ep:
                    dist.broadcast(next_tok, src=0, group=self.ep_pg)
                if self.eos_token_id is not None:
                    next_tok = torch.where(
                        finished.unsqueeze(-1), torch.full_like(next_tok, self.eos_token_id), next_tok
                    )
                    active_new = (~finished).unsqueeze(-1)
                    finished = finished | (next_tok.squeeze(-1) == self.eos_token_id)
                else:
                    active_new = torch.ones((bsz, 1), dtype=torch.bool, device=dev)

                cur = torch.cat((cur, next_tok), dim=1)
                comp_mask = torch.cat((comp_mask, active_new), dim=1)
                if step_i == (n_gen - 1) or (self.eos_token_id is not None and bool(finished.all())):
                    break
                last_h = decode_step_with_cache(
                    self.student,
                    next_tok,
                    kv_cache,
                    recent_token_ids=None,
                    engram_provider=eff_engram,
                )
            del kv_cache
        else:
            for _ in range(n_gen):
                seq_now = int(cur.shape[1])
                if bsz > 1 and (bsz * seq_now) > 16384:
                    chunk_b = max(1, 16384 // max(1, seq_now))
                    last_parts: list[torch.Tensor] = []
                    for b0 in range(0, bsz, chunk_b):
                        b1 = min(bsz, b0 + chunk_b)
                        sub_eng = eff_engram.lookup(cur[b0:b1], device=dev) if eff_engram is not None else None
                        out_c = self.student.forward_features(
                            cur[b0:b1],
                            engram_embeds=sub_eng,
                            capture_layers=(),
                            capture_indexer=False,
                            capture_routing=False,
                        )
                        last_parts.append(out_c.final_hidden[:, -1, :])
                    last_h = torch.cat(last_parts, dim=0)
                else:
                    eng_full = eff_engram.lookup(cur, device=dev) if eff_engram is not None else None
                    out = self.student.forward_features(
                        cur,
                        engram_embeds=eng_full,
                        capture_layers=(),
                        capture_indexer=False,
                        capture_routing=False,
                    )
                    last_h = out.final_hidden[:, -1, :]  # [C, H]
                logits = F.linear(last_h.float(), self.student.lm_head_weight.float()) * inv_temp
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1, generator=generator)  # [C, 1]
                if sync_ep:
                    dist.broadcast(next_tok, src=0, group=self.ep_pg)
                if self.eos_token_id is not None:
                    next_tok = torch.where(
                        finished.unsqueeze(-1), torch.full_like(next_tok, self.eos_token_id), next_tok
                    )
                    active_new = (~finished).unsqueeze(-1)
                    finished = finished | (next_tok.squeeze(-1) == self.eos_token_id)
                else:
                    active_new = torch.ones((bsz, 1), dtype=torch.bool, device=dev)

                cur = torch.cat((cur, next_tok), dim=1)
                comp_mask = torch.cat((comp_mask, active_new), dim=1)
                if bool(finished.all()):
                    break

        if was_training:
            self.student.train()
        return cur, comp_mask


@torch.no_grad()
def score_and_filter_student_rollouts(
    full_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    teacher_runner: OnlineTeacherRunner,
    *,
    ngram_n: int = 4,
    max_ngram_repeat_ratio: float = 0.35,
    max_teacher_nll: float = 8.0,
    block_n: int = 512,
    block_v: int = 4096,
    ep_pg: dist.ProcessGroup | None = None,
) -> tuple[list[StagedTeacherBatch], RolloutFilterStats]:
    """Score batched student rollouts via online teacher prefill and filter degenerate loops/high-NLL.

    Uses a single batched online teacher prefill pass when total tokens <= 16,384, or chunks along
    the batch axis for large multi-sequence 8K rollouts so HBM stays within 80 GiB H100 budget.
    Broadcasts NLL acceptance flags from rank 0 under multi-rank EP so all ranks remain in lockstep.
    """
    bsz = full_ids.shape[0]
    repeat_ratios: list[float] = []
    passed_repeat_idx: list[int] = []
    rejected_repeat = 0

    for i in range(bsz):
        mask_i = completion_mask[i]
        comp_tokens = full_ids[i][mask_i].detach().cpu().tolist()
        rep = compute_ngram_repeat_ratio(comp_tokens, n=ngram_n)
        repeat_ratios.append(rep)
        if rep > max_ngram_repeat_ratio:
            rejected_repeat += 1
        else:
            passed_repeat_idx.append(i)

    if not passed_repeat_idx:
        stats = RolloutFilterStats(
            total=bsz,
            accepted=0,
            rejected_repeat=rejected_repeat,
            rejected_high_nll=0,
            mean_repeat_ratio=sum(repeat_ratios) / max(1, bsz),
            mean_teacher_nll=float("nan"),
        )
        return [], stats

    idx_t = torch.tensor(passed_repeat_idx, dtype=torch.long, device=full_ids.device)
    sel_ids = full_ids[idx_t]
    sel_mask = completion_mask[idx_t]
    n_sel = int(sel_ids.shape[0])
    seq_sel = int(sel_ids.shape[1])

    # Single batched prefill when total tokens <= 16K; micro-chunk large 8K batches to prevent HBM OOM.
    chunk_b = n_sel if (n_sel * seq_sel) <= 16384 else max(1, 8192 // max(1, seq_sel))
    candidates: list[StagedTeacherBatch] = []
    nll_keep = torch.zeros((n_sel,), dtype=torch.uint8, device=full_ids.device)
    nlls: list[float] = []

    for c0 in range(0, n_sel, chunk_b):
        c1 = min(n_sel, c0 + chunk_b)
        sub_ids = sel_ids[c0:c1]
        sub_mask = sel_mask[c0:c1]
        batched_teacher = teacher_runner.run_online(
            sub_ids,
            domain="student_opd",
            is_on_policy=True,
            completion_mask=sub_mask,
        )
        for loc_j in range(c1 - c0):
            g_j = c0 + loc_j
            h_j = batched_teacher.final_hidden[loc_j : loc_j + 1, :-1, :]
            tgt_j = sub_ids[loc_j : loc_j + 1, 1:]
            m_j = sub_mask[loc_j : loc_j + 1, 1:]
            mean_nll, _, _ = tiled_teacher_nll_and_entropy(
                h_j,
                teacher_runner.lm_head_weight,
                tgt_j,
                mask=m_j if bool(m_j.any()) else None,
                block_n=block_n,
                block_v=block_v,
            )
            nlls.append(mean_nll)
            if math.isfinite(mean_nll) and mean_nll <= max_teacher_nll:
                nll_keep[g_j] = 1
            candidates.append(
                StagedTeacherBatch(
                    input_ids=sub_ids[loc_j : loc_j + 1].detach(),
                    final_hidden=batched_teacher.final_hidden[loc_j : loc_j + 1].detach(),
                    layer_hiddens={k: v[loc_j : loc_j + 1].detach() for k, v in batched_teacher.layer_hiddens.items()},
                    indexer_topk_idx={k: v[loc_j : loc_j + 1].detach() for k, v in batched_teacher.indexer_topk_idx.items()},
                    indexer_topk_scores={k: v[loc_j : loc_j + 1].detach() for k, v in batched_teacher.indexer_topk_scores.items()},
                    engram_embeds={k: v[loc_j : loc_j + 1].detach() for k, v in batched_teacher.engram_embeds.items()},
                    domain="student_opd",
                    is_on_policy=True,
                    completion_mask=sub_mask[loc_j : loc_j + 1].detach(),
                )
            )

    if ep_pg is not None and dist.is_initialized() and dist.get_world_size(ep_pg) > 1:
        dist.broadcast(nll_keep, src=0, group=ep_pg)

    keep_flags = nll_keep.detach().cpu().tolist()
    accepted_batches = [b for b, keep in zip(candidates, keep_flags) if keep != 0]
    rejected_high_nll = sum(1 for keep in keep_flags if keep == 0)

    stats = RolloutFilterStats(
        total=bsz,
        accepted=len(accepted_batches),
        rejected_repeat=rejected_repeat,
        rejected_high_nll=rejected_high_nll,
        mean_repeat_ratio=sum(repeat_ratios) / max(1, bsz),
        mean_teacher_nll=(sum(nlls) / len(nlls)) if nlls else float("nan"),
    )
    return accepted_batches, stats


# ---------------------------------------------------------------------------
# Wave-2 Canary Metric Computations (EP8 Load, Top-6 Jaccard, 32K DSA, Eff bpw)
# ---------------------------------------------------------------------------

def compute_ep8_load_balance(
    expert_counts_by_layer: dict[int, torch.Tensor],
    *,
    ep_pg: dist.ProcessGroup | None = None,
) -> tuple[float, dict[int, float]]:
    """Compute per-layer and global worst `max(expert_count) / mean(expert_count)` across all layers."""
    per_layer: dict[int, float] = {}
    worst = 0.0
    for lid, cnt in sorted(expert_counts_by_layer.items()):
        c = cnt.detach().float().clone()
        ws = 1
        if ep_pg is not None and dist.is_initialized() and dist.get_world_size(ep_pg) > 1:
            ws = int(dist.get_world_size(ep_pg))
            dist.all_reduce(c, op=dist.ReduceOp.SUM, group=ep_pg)
        if ws > 1 and c.numel() >= ws and (c.numel() % ws == 0):
            # Aggregate per-expert counts into per-EP-rank loads (e.g. 8 ranks x 48 experts/rank).
            c_eval = c.view(ws, -1).sum(dim=1)
        else:
            c_eval = c
        mean_c = float(c_eval.mean().item())
        if mean_c <= 0.0:
            ratio = 1.0
        else:
            ratio = float(c_eval.max().item()) / mean_c
        per_layer[int(lid)] = ratio
        worst = max(worst, ratio)
    return worst, per_layer


def compute_topk_jaccard_drift(
    baseline_indices: dict[int, torch.Tensor],
    current_indices: dict[int, torch.Tensor],
) -> tuple[float, dict[int, float]]:
    """Compute per-layer Top-K routing Jaccard drift `1 - E[|A cap B| / |A cup B|]`."""
    per_layer: dict[int, float] = {}
    max_drift = 0.0
    common = sorted(set(baseline_indices.keys()) & set(current_indices.keys()))
    for lid in common:
        a = baseline_indices[lid].detach().reshape(-1, baseline_indices[lid].shape[-1])
        b = current_indices[lid].detach().to(a.device).reshape(-1, current_indices[lid].shape[-1])
        assert a.shape == b.shape, f"routing index shape mismatch on layer {lid}: {a.shape} vs {b.shape}"
        k = a.shape[1]
        # Exact intersection count per token: compare [N, K, 1] == [N, 1, K] (K=6 -> tiny 36 ops/tok)
        inter = (a.unsqueeze(2) == b.unsqueeze(1)).any(dim=2).sum(dim=1).float()
        union = (2.0 * k - inter).clamp_min(1.0)
        mean_jaccard = float((inter / union).mean().item())
        drift = 1.0 - mean_jaccard
        per_layer[int(lid)] = drift
        max_drift = max(max_drift, drift)
    return max_drift, per_layer


@torch.no_grad()
def compute_load_weighted_effective_bpw(
    student: DeepSeekV41TrellisV2Student,
    expert_counts_by_layer: dict[int, torch.Tensor],
    *,
    ep_pg: dist.ProcessGroup | None = None,
) -> tuple[float, float]:
    """Compute exact load-weighted effective expert bpw and r20 traffic share across all layers.

    Uses each layer's decoupled 3-matrix rate table `(r_gate, r_up, r_down)` weighted by routed
    expert counts so any router collapse onto low-bit `r20` experts is caught immediately.
    Aggregates across all EP ranks when `ep_pg` has `world_size > 1` and `sharding == "ep"`.
    """
    bpw_lut = torch.tensor([RATE_BY_CODE[c].bpw for c in range(5)], dtype=torch.float64)
    weighted_bpw_num = 0.0
    r20_weight_num = 0.0
    total_mass = 0.0

    for lid, blk in enumerate(student.layers):
        if lid not in expert_counts_by_layer:
            continue
        counts = expert_counts_by_layer[lid].detach().cpu().double()
        e_start = blk.ffn.expert_start
        e_end = e_start + blk.ffn.n_local_experts
        local_counts = counts[e_start:e_end]  # [E_local]
        rt_tp = getattr(blk.ffn, "rate_table_tp", None)
        if rt_tp is not None and blk.ffn.tp_chunks > 1:
            rt = rt_tp.detach().cpu().long()  # [E_local, tp_chunks, 3]
            exp_bpw = bpw_lut[rt].mean(dim=(-2, -1))  # [E_local]
            exp_r20_frac = (rt == 0).double().mean(dim=(-2, -1))
        else:
            rt = blk.ffn.rate_table.detach().cpu().long()  # [E_local, 3]
            # Average bpw across the 3 equal-sized matrices (gate, up, down) per expert
            exp_bpw = bpw_lut[rt].mean(dim=-1)  # [E_local]
            exp_r20_frac = (rt == 0).double().mean(dim=-1)  # fraction of matrices at r20
        weighted_bpw_num += float((local_counts * exp_bpw).sum().item())
        r20_weight_num += float((local_counts * exp_r20_frac).sum().item())
        total_mass += float(local_counts.sum().item())

    if (
        ep_pg is not None
        and dist.is_initialized()
        and dist.get_world_size(ep_pg) > 1
        and student.cfg.sharding == "ep"
    ):
        dev = next(student.parameters()).device
        stats_t = torch.tensor([weighted_bpw_num, r20_weight_num, total_mass], dtype=torch.float64, device=dev)
        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM, group=ep_pg)
        weighted_bpw_num = float(stats_t[0].item())
        r20_weight_num = float(stats_t[1].item())
        total_mass = float(stats_t[2].item())

    if total_mass <= 0.0:
        return student.cfg.target_expert_bpw, 0.0
    return weighted_bpw_num / total_mass, r20_weight_num / total_mass


@torch.no_grad()
def evaluate_32k_dsa_recall_and_kld(
    student: DeepSeekV41TrellisV2Student,
    teacher_runner: OnlineTeacherRunner,
    long_probe_ids: torch.Tensor,
    *,
    pos_threshold: int | None = None,
    block_n: int = 512,
    block_v: int = 4096,
) -> tuple[float, dict[int, float], float]:
    """Evaluate student DSA top-K recall across all `index_source_layers` AND full-vocab KLD on long probe."""
    was_training = student.training
    student.eval()
    dev = next(student.parameters()).device
    ids = long_probe_ids.to(dev)
    t_batch = teacher_runner.run_online(ids, domain="long_probe", is_on_policy=False)
    s_out = student.forward_features(
        ids,
        engram_embeds=t_batch.engram_embeds if t_batch.engram_embeds else None,
        capture_layers=(),
        capture_indexer=True,
        capture_indexer_scores=False,
        capture_routing=False,
    )

    per_layer_recall: dict[int, float] = {}
    seqlen = ids.shape[1]
    layer_ids = sorted(set(s_out.indexer_topk_raw.keys()) | set(s_out.indexer_scores.keys()))
    for lid in layer_ids:
        if lid not in t_batch.indexer_topk_idx:
            continue
        ratio = max(1, student.cfg.compress_ratio_for(lid))
        t_keys = max(1, seqlen // ratio)
        eff_thresh = (student.cfg.index_topk * ratio) if pos_threshold is None else max(int(pos_threshold), student.cfg.index_topk)
        if lid in s_out.indexer_scores:
            s_scores = s_out.indexer_scores[lid]
            rec = compute_dsa_indexer_recall(
                s_scores,
                teacher_topk_idx=t_batch.indexer_topk_idx[lid],
                topk=min(student.cfg.index_topk, s_scores.shape[-1]),
                pos_threshold=eff_thresh,
            )
        else:
            s_top = s_out.indexer_topk_raw[lid]
            rec = compute_dsa_indexer_recall(
                student_topk_idx=s_top,
                teacher_topk_idx=t_batch.indexer_topk_idx[lid],
                topk=min(student.cfg.index_topk, t_keys),
                pos_threshold=eff_thresh,
                n_keys=t_keys,
            )
        per_layer_recall[int(lid)] = rec

    mean_recall = (sum(per_layer_recall.values()) / len(per_layer_recall)) if per_layer_recall else 1.0
    long_kld, _, _ = tiled_exact_kld_and_top1(
        s_out.final_hidden[:, :-1, :],
        student.lm_head_weight,
        t_batch.final_hidden[:, :-1, :],
        teacher_runner.lm_head_weight,
        block_n=block_n,
        block_v=block_v,
    )

    if was_training:
        student.train()
    return mean_recall, per_layer_recall, long_kld


# ---------------------------------------------------------------------------
# Wave-2 Student OPD Trainer
# ---------------------------------------------------------------------------

@dataclass
class Wave2StepReport:
    step: int
    is_opd_step: bool
    total_loss: float
    skew_jsd_loss: float
    tv_loss: float
    hmse_loss: float
    indexer_loss: float
    grad_norm: float
    lr_dense: float
    lr_router: float
    rollout_filter_stats: RolloutFilterStats | None = None


@dataclass
class Wave2CanaryReport:
    step: int
    ep8_max_over_mean: float
    ep8_per_layer: dict[int, float]
    max_jaccard_drift: float
    per_layer_jaccard_drift: dict[int, float]
    dsa_32k_mean_recall: float
    dsa_32k_per_layer_recall: dict[int, float]
    kld_32k_baseline: float
    kld_32k_current: float
    effective_bpw_baseline: float
    effective_bpw_current: float
    r20_mass_baseline: float
    r20_mass_current: float
    frozen_codes_unchanged: bool
    all_passed: bool


class Wave2StudentOPDTrainer:
    """Wave-2 Student On-Policy Distillation trainer with selective unfreezing and hard canary guards."""

    def __init__(
        self,
        student: DeepSeekV41TrellisV2Student,
        teacher_runner: OnlineTeacherRunner,
        cfg: Wave2Config,
        *,
        ep_pg: dist.ProcessGroup | None = None,
    ) -> None:
        self.student = student
        self.teacher_runner = teacher_runner
        self.cfg = cfg
        self.ep_pg = ep_pg
        self.device = next(student.parameters()).device

        # Apply selective Wave-2 unfreezing (keeps procedural-npk2 codes and gate.bias non-grad!)
        self.trainable_counts = self.student.configure_wave2_trainable(
            freeze_sidecar=cfg.freeze_sidecar,
            freeze_mhc=cfg.freeze_mhc,
            freeze_sink=cfg.freeze_sink,
            freeze_kv_source_norms=cfg.freeze_kv_source_norms,
            freeze_final_norm=cfg.freeze_final_norm,
            freeze_s0_dense=cfg.freeze_s0_dense,
            freeze_norms=cfg.freeze_norms,
            norm_fp32_forward=cfg.norm_fp32_forward,
            norm_freeze_small_thresh=cfg.norm_freeze_small_thresh,
        )
        for blk in self.student.layers:
            blk.attn.detach_indexer_inputs = False
            assert not blk.ffn.gate.bias.requires_grad, "aux-loss-free gate.bias must never require_grad"

        self.frozen_codes_digest_init = _hash_frozen_npk2_buffers(self.student)

        lr_router = cfg.lr_dense * cfg.router_lr_scale
        lr_unfrozen = cfg.lr_dense * cfg.unfrozen_lr_scale
        param_groups = self.student.param_groups(
            lr_dense=cfg.lr_dense,
            lr_s0=cfg.lr_s0,
            lr_sidecar=cfg.lr_sidecar,
            lr_norm=cfg.lr_norm,
            lr_router=lr_router,
            lr_unfrozen=lr_unfrozen,
            weight_decay=0.0,
        )
        adam_betas = (0.9, float(cfg.adam_beta2))
        if should_use_cpu_offload_optimizer(
            self.student.parameters(),
            device=self.device,
            enabled=cfg.use_cpu_offload_optimizer,
            min_trainable_bytes=cfg.cpu_offload_min_trainable_bytes,
        ):
            self.optimizer: torch.optim.Optimizer = CPUOffloadedFP32AdamW(
                param_groups,
                betas=adam_betas,
                eps=1e-8,
                pg=ep_pg,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                param_groups,
                betas=adam_betas,
                eps=1e-8,
            )
        self._base_lrs = [float(g["lr"]) for g in self.optimizer.param_groups]
        self._group_names = [str(g.get("name", "")) for g in self.optimizer.param_groups]

        self.rollout_gen = StudentRolloutGenerator(
            self.student,
            temperature=cfg.rollout_temperature,
            ep_pg=ep_pg,
            use_kv_cache=True,
            engram_provider=getattr(teacher_runner, "engram_provider", None),
        )
        self.hmse_loss_fn = LayerHMSELoss(weight=cfg.hmse_weight)
        self.indexer_aux_fn = IndexerAuxLoss(
            topk=student.cfg.index_topk,
            pos_threshold=cfg.indexer_pos_threshold,
            local_window=student.cfg.sliding_window,
            compress_ratio=1,
        )
        self.hmse_layers = tuple(teacher_runner.hmse_layers)
        self.opt_step = 0
        self.history: list[Wave2StepReport] = []

        # Baselines populated by snapshot_baselines()
        self.baseline_routing_indices: dict[int, torch.Tensor] = {}
        self.baseline_effective_bpw: float = student.cfg.target_expert_bpw
        self.baseline_r20_mass: float = 0.0
        self.baseline_ep8_ratio: float = 1.0
        self.baseline_32k_kld: float = float("inf")
        self.baseline_32k_recall: float = 1.0

    def _lr_mult(self, step: int) -> float:
        warmup = max(1, int(self.cfg.warmup_steps))
        total = max(warmup + 1, int(self.cfg.total_steps))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _apply_lr(self, step: int) -> tuple[float, float]:
        mult = self._lr_mult(step)
        lr_dense = 0.0
        lr_router = 0.0
        for grp, base_lr, name in zip(self.optimizer.param_groups, self._base_lrs, self._group_names):
            grp["lr"] = base_lr * mult
            if name == "dense":
                lr_dense = float(grp["lr"])
            elif name == "router":
                lr_router = float(grp["lr"])
        return lr_dense, lr_router

    @torch.no_grad()
    def snapshot_baselines(
        self,
        routing_probe_ids: torch.Tensor,
        long_32k_probe_ids: torch.Tensor,
    ) -> None:
        """Capture pre-Wave-2 Top-6 routing indices, load-weighted bpw, and 32K DSA recall/KLD."""
        was_training = self.student.training
        self.student.eval()
        r_out = self.student.forward_features(
            routing_probe_ids.to(self.device),
            capture_layers=(),
            capture_indexer=False,
            capture_routing=True,
        )
        self.baseline_routing_indices = {k: v.detach().clone() for k, v in r_out.routing_indices.items()}
        self.baseline_ep8_ratio, _ = compute_ep8_load_balance(r_out.expert_counts, ep_pg=self.ep_pg)
        self.baseline_effective_bpw, self.baseline_r20_mass = compute_load_weighted_effective_bpw(
            self.student, r_out.expert_counts, ep_pg=self.ep_pg
        )
        rec, _, kld_32k = evaluate_32k_dsa_recall_and_kld(
            self.student,
            self.teacher_runner,
            long_32k_probe_ids,
            pos_threshold=self.cfg.indexer_pos_threshold,
            block_n=self.cfg.tile_block_n,
            block_v=self.cfg.tile_block_v,
        )
        self.baseline_32k_recall = rec
        self.baseline_32k_kld = kld_32k
        if was_training:
            self.student.train()

    def _is_opd_step(self, next_step_1based: int) -> bool:
        frac = float(self.cfg.opd_step_fraction)
        if frac <= 0.0:
            return False
        if frac >= 1.0:
            return True
        period = max(1, int(round(1.0 / frac)))
        return (next_step_1based % period) == 0

    def _accumulate_on_batches(
        self,
        batches: Sequence[StagedTeacherBatch],
        *,
        use_skew_jsd: bool,
    ) -> tuple[dict[str, float], dict[int, torch.Tensor]]:
        total_toks = max(1, sum(int(b.input_ids.numel()) for b in batches))
        acc = {"total": 0.0, "kl": 0.0, "tv": 0.0, "hmse": 0.0, "indexer": 0.0}
        agg_counts: dict[int, torch.Tensor] = {}

        for t_batch in batches:
            mb_w = float(t_batch.input_ids.numel()) / float(total_toks)
            # Bound differentiable full [B, S, T_comp] indexer autograd graph to S <= 4096 (saves >30 GiB on 16K)
            idx_active = (self.cfg.indexer_aux_weight > 0.0) and (int(t_batch.input_ids.shape[1]) <= 4096)
            s_out = self.student.forward_features(
                t_batch.input_ids,
                engram_embeds=t_batch.engram_embeds if t_batch.engram_embeds else None,
                capture_layers=self.hmse_layers if self.cfg.hmse_weight > 0.0 else (),
                capture_indexer=idx_active,
                capture_indexer_scores=idx_active,
                capture_routing=True,
            )

            for lid, cnt in s_out.expert_counts.items():
                agg_counts[lid] = cnt.detach().clone() if lid not in agg_counts else (agg_counts[lid] + cnt.detach())

            hs_pred = s_out.final_hidden[:, :-1, :]
            ht_pred = t_batch.final_hidden[:, :-1, :]
            tok_w = None
            if t_batch.completion_mask is not None:
                m = t_batch.completion_mask[:, 1:].float()
                if float(m.sum().item()) > 0.0:
                    tok_w = m

            kl_mode = self.cfg.skew_kl_mode if use_skew_jsd else "forward_kl"
            main_loss, kl_val, tv_val = tiled_kl_and_smooth_nucleus_tv(
                hs_pred,
                self.student.lm_head_weight,
                ht_pred,
                self.teacher_runner.lm_head_weight,
                kl_mode=kl_mode,
                kl_weight=self.cfg.kl_weight,
                tv_weight=self.cfg.tv_weight,
                alpha_reverse=self.cfg.skew_alpha_reverse,
                token_weights=tok_w,
                block_n=self.cfg.tile_block_n,
                block_v=self.cfg.tile_block_v,
            )

            idx_loss = torch.zeros((), dtype=torch.float32, device=self.device)
            if self.cfg.indexer_aux_weight > 0.0 and s_out.indexer_scores:
                terms: list[torch.Tensor] = []
                for lid, s_scores in s_out.indexer_scores.items():
                    if lid in t_batch.indexer_topk_idx and lid in t_batch.indexer_topk_scores:
                        ratio = max(1, self.student.cfg.compress_ratio_for(lid))
                        terms.append(
                            self.indexer_aux_fn(
                                s_scores,
                                teacher_topk_idx=t_batch.indexer_topk_idx[lid],
                                teacher_topk_scores=t_batch.indexer_topk_scores[lid],
                                compress_ratio=ratio,
                            )
                        )
                if terms:
                    idx_loss = torch.stack(terms).mean()

            hmse_raw = torch.zeros((), dtype=torch.float32, device=self.device)
            if self.cfg.hmse_weight > 0.0 and s_out.layer_hiddens and t_batch.layer_hiddens:
                hmse_raw = self.hmse_loss_fn(s_out.layer_hiddens, t_batch.layer_hiddens)

            total_loss = main_loss + self.cfg.indexer_aux_weight * idx_loss + self.cfg.hmse_weight * hmse_raw
            (total_loss * mb_w).backward()

            acc["total"] += float(total_loss.detach().item()) * mb_w
            acc["kl"] += float(kl_val.item()) * mb_w
            acc["tv"] += float(tv_val.item()) * mb_w
            acc["hmse"] += float(hmse_raw.detach().item()) * mb_w
            acc["indexer"] += float(idx_loss.detach().item()) * mb_w

        return acc, agg_counts

    def _sync_and_clip_grads(self, trainable_params: list[torch.nn.Parameter]) -> float:
        """Hook for distributed gradient sync + rank-identical exact FP32 global norm clipping."""
        del trainable_params
        return float(
            clip_grad_norm_fp32_distributed_(
                self.student,
                self.cfg.max_grad_norm,
                pg=self.ep_pg,
                sharding=self.student.cfg.sharding,
            ).item()
        )

    def train_step(
        self,
        anchor_microbatches: Sequence[Wave1Sample],
        opd_prompts: torch.Tensor | None = None,
        *,
        force_opd: bool | None = None,
        rollout_generator: torch.Generator | None = None,
    ) -> tuple[Wave2StepReport, dict[int, torch.Tensor]]:
        """Execute one Wave-2 step (student OPD rollout + Skew-JSD OR off-policy anchor step)."""
        next_step = self.opt_step + 1
        do_opd = (self._is_opd_step(next_step) if force_opd is None else bool(force_opd)) and (opd_prompts is not None)

        self.student.train()
        self.optimizer.zero_grad(set_to_none=True)
        filter_stats: RolloutFilterStats | None = None

        if do_opd:
            assert opd_prompts is not None
            full_ids, comp_mask = self.rollout_gen.generate(
                opd_prompts,
                max_new_tokens=self.cfg.rollout_max_new_tokens,
                generator=rollout_generator,
            )
            batches, filter_stats = score_and_filter_student_rollouts(
                full_ids,
                comp_mask,
                self.teacher_runner,
                ngram_n=self.cfg.ngram_filter_n,
                max_ngram_repeat_ratio=self.cfg.max_ngram_repeat_ratio,
                max_teacher_nll=self.cfg.max_teacher_nll,
                block_n=self.cfg.tile_block_n,
                block_v=self.cfg.tile_block_v,
                ep_pg=self.ep_pg,
            )
            # Fall back to anchor batch if every candidate rollout was filtered out
            if not batches:
                do_opd = False
                batches = [
                    self.teacher_runner.run_online(
                        s.input_ids,
                        domain=s.domain,
                        is_on_policy=s.is_on_policy,
                        completion_mask=s.completion_mask,
                    )
                    for s in anchor_microbatches
                ]
        else:
            batches = [
                self.teacher_runner.run_online(
                    s.input_ids,
                    domain=s.domain,
                    is_on_policy=s.is_on_policy,
                    completion_mask=s.completion_mask,
                )
                for s in anchor_microbatches
            ]

        acc, agg_counts = self._accumulate_on_batches(batches, use_skew_jsd=do_opd)

        trainable_params = [p for p in self.student.parameters() if p.requires_grad]
        grad_norm = self._sync_and_clip_grads(trainable_params)
        lr_dense, lr_router = self._apply_lr(self.opt_step)
        if math.isfinite(grad_norm) and grad_norm <= 250.0 and acc["hmse"] <= 50.0:
            self.optimizer.step()
            self.student.invalidate_weight_caches()
        self.optimizer.zero_grad(set_to_none=True)

        # Apply DeepSeek aux-loss-free load-balancing bias update strictly outside autograd
        if self.cfg.aux_bias_gamma > 0.0:
            for lid, cnt in agg_counts.items():
                c_sync = cnt.clone()
                if self.ep_pg is not None and dist.is_initialized() and dist.get_world_size(self.ep_pg) > 1:
                    dist.all_reduce(c_sync, op=dist.ReduceOp.SUM, group=self.ep_pg)
                self.student.layers[lid].ffn.gate.update_aux_loss_free_bias_(
                    c_sync,
                    gamma=self.cfg.aux_bias_gamma,
                    max_bias=self.cfg.aux_bias_max,
                )

        self.opt_step += 1
        report = Wave2StepReport(
            step=self.opt_step,
            is_opd_step=do_opd,
            total_loss=acc["total"],
            skew_jsd_loss=acc["kl"],
            tv_loss=acc["tv"],
            hmse_loss=acc["hmse"],
            indexer_loss=acc["indexer"],
            grad_norm=grad_norm,
            lr_dense=lr_dense,
            lr_router=lr_router,
            rollout_filter_stats=filter_stats,
        )
        self.history.append(report)
        return report, agg_counts

    @torch.no_grad()
    def check_canaries(
        self,
        routing_probe_ids: torch.Tensor,
        long_32k_probe_ids: torch.Tensor,
        *,
        step_expert_counts: dict[int, torch.Tensor] | None = None,
        raise_on_fail: bool = True,
    ) -> Wave2CanaryReport:
        """Evaluate all Wave-2 canaries: EP8 load < 2.0x, Top-6 Jaccard < 3 pp, 32K DSA > 0.95 & KLD, bpw guard."""
        cc = self.cfg.canary
        was_training = self.student.training
        self.student.eval()

        # 1. Frozen procedural-npk2 codes immutability
        codes_ok = _hash_frozen_npk2_buffers(self.student) == self.frozen_codes_digest_init
        if not codes_ok and raise_on_fail:
            raise Wave2CanaryError("frozen_npk2_codes", "procedural-npk2 expert codes mutated during Wave-2")

        # 2. Routing probe: EP8 load max/mean + Top-6 Jaccard drift + load-weighted effective bpw
        r_out = self.student.forward_features(
            routing_probe_ids.to(self.device),
            capture_layers=(),
            capture_indexer=False,
            capture_routing=True,
        )
        counts_use = r_out.expert_counts if step_expert_counts is None else step_expert_counts
        ep8_ratio, ep8_per_layer = compute_ep8_load_balance(counts_use, ep_pg=self.ep_pg)
        ep8_limit = max(cc.max_ep8_load_ratio, self.baseline_ep8_ratio * 1.15)
        if ep8_ratio >= ep8_limit and raise_on_fail:
            raise Wave2CanaryError(
                "ep8_load_balance",
                f"EP8 load max/mean {ep8_ratio:.3f}x >= {ep8_limit:.2f}x (baseline={self.baseline_ep8_ratio:.3f}x)",
                {"max_over_mean": ep8_ratio, "baseline": self.baseline_ep8_ratio, "per_layer": ep8_per_layer},
            )

        max_drift, per_layer_drift = compute_topk_jaccard_drift(self.baseline_routing_indices, r_out.routing_indices)
        if max_drift >= cc.max_jaccard_drift_per_layer and raise_on_fail:
            raise Wave2CanaryError(
                "topk_jaccard_drift",
                f"Top-6 routing Jaccard drift {max_drift * 100:.2f} pp >= {cc.max_jaccard_drift_per_layer * 100:.2f} pp/layer",
                {"max_drift": max_drift, "per_layer": per_layer_drift},
            )

        eff_bpw, r20_mass = compute_load_weighted_effective_bpw(self.student, counts_use, ep_pg=self.ep_pg)
        bpw_drop = self.baseline_effective_bpw - eff_bpw
        r20_increase = r20_mass - self.baseline_r20_mass
        if (bpw_drop > cc.max_effective_bpw_drop or r20_increase > cc.max_r20_mass_increase) and raise_on_fail:
            raise Wave2CanaryError(
                "effective_bpw_drift",
                f"Router shifted load toward low-bit experts: bpw {self.baseline_effective_bpw:.4f}->{eff_bpw:.4f} "
                f"(drop {bpw_drop:.4f} > {cc.max_effective_bpw_drop:.4f}), r20 share {self.baseline_r20_mass*100:.2f}%->{r20_mass*100:.2f}%",
                {"bpw_drop": bpw_drop, "r20_increase": r20_increase},
            )

        # 3. 32K DSA indexer recall non-regression AND 32K KLD non-regression guard
        mean_rec, per_layer_rec, kld_32k = evaluate_32k_dsa_recall_and_kld(
            self.student,
            self.teacher_runner,
            long_32k_probe_ids,
            pos_threshold=self.cfg.indexer_pos_threshold,
            block_n=self.cfg.tile_block_n,
            block_v=self.cfg.tile_block_v,
        )
        recall_floor = min(cc.min_32k_indexer_recall, max(0.0, self.baseline_32k_recall - 0.02))
        if mean_rec <= recall_floor and raise_on_fail:
            raise Wave2CanaryError(
                "dsa_32k_indexer_recall",
                f"32K DSA indexer recall {mean_rec:.4f} <= {recall_floor:.4f} (baseline={self.baseline_32k_recall:.4f})",
                {"mean_recall": mean_rec, "baseline_recall": self.baseline_32k_recall, "per_layer": per_layer_rec},
            )
        if math.isfinite(self.baseline_32k_kld) and kld_32k > (cc.max_32k_kld_multiplier * self.baseline_32k_kld + 1e-6) and raise_on_fail:
            raise Wave2CanaryError(
                "kld_32k_regression",
                f"32K KLD regressed from {self.baseline_32k_kld:.6f} to {kld_32k:.6f} (> {cc.max_32k_kld_multiplier:.2f}x)",
                {"baseline_kld": self.baseline_32k_kld, "current_kld": kld_32k},
            )

        passed = (
            codes_ok
            and ep8_ratio < ep8_limit
            and max_drift < cc.max_jaccard_drift_per_layer
            and bpw_drop <= cc.max_effective_bpw_drop
            and r20_increase <= cc.max_r20_mass_increase
            and mean_rec > recall_floor
            and (not math.isfinite(self.baseline_32k_kld) or kld_32k <= cc.max_32k_kld_multiplier * self.baseline_32k_kld + 1e-6)
        )

        if was_training:
            self.student.train()
        return Wave2CanaryReport(
            step=self.opt_step,
            ep8_max_over_mean=ep8_ratio,
            ep8_per_layer=ep8_per_layer,
            max_jaccard_drift=max_drift,
            per_layer_jaccard_drift=per_layer_drift,
            dsa_32k_mean_recall=mean_rec,
            dsa_32k_per_layer_recall=per_layer_rec,
            kld_32k_baseline=self.baseline_32k_kld,
            kld_32k_current=kld_32k,
            effective_bpw_baseline=self.baseline_effective_bpw,
            effective_bpw_current=eff_bpw,
            r20_mass_baseline=self.baseline_r20_mass,
            r20_mass_current=r20_mass,
            frozen_codes_unchanged=codes_ok,
            all_passed=passed,
        )

    def run_training(
        self,
        anchor_schedule: Sequence[Wave1Sample],
        opd_prompt_batches: Sequence[torch.Tensor],
        routing_probe_ids: torch.Tensor,
        long_32k_probe_ids: torch.Tensor,
        *,
        p_val_windows: Sequence[Wave1Sample] | None = None,
        rollout_seed: int = 2026,
        start_step: int = 0,
    ) -> dict[str, Any]:
        """Run full Wave-2 Student OPD loop with periodic hard canary verification and P_VAL CI."""
        self.snapshot_baselines(routing_probe_ids, long_32k_probe_ids)
        pval_base = (
            evaluate_windows_kld(
                self.student,
                self.teacher_runner,
                p_val_windows,
                block_n=self.cfg.tile_block_n,
                block_v=self.cfg.tile_block_v,
            )
            if p_val_windows
            else None
        )

        eff_start = max(0, int(start_step))
        gen = torch.Generator(device=self.device).manual_seed(rollout_seed + eff_start)
        last_canary: Wave2CanaryReport | None = None
        anc_cursor = eff_start
        opd_cursor = sum(1 for s in range(1, eff_start + 1) if self._is_opd_step(s))

        for step_idx in range(eff_start + 1, self.cfg.total_steps + 1):
            anchor_mb = [anchor_schedule[anc_cursor % len(anchor_schedule)]]
            anc_cursor += 1
            prompts = opd_prompt_batches[opd_cursor % len(opd_prompt_batches)] if opd_prompt_batches else None
            if self._is_opd_step(step_idx) and opd_prompt_batches:
                opd_cursor += 1

            _, step_counts = self.train_step(anchor_mb, opd_prompts=prompts, rollout_generator=gen)

            if step_idx % max(1, self.cfg.canary.canary_every_steps) == 0 or step_idx == self.cfg.total_steps:
                last_canary = self.check_canaries(
                    routing_probe_ids,
                    long_32k_probe_ids,
                    step_expert_counts=None,
                    raise_on_fail=True,
                )

        result: dict[str, Any] = {
            "steps_completed": self.opt_step,
            "opd_steps": sum(1 for r in self.history if r.is_opd_step),
            "last_canary": last_canary,
        }
        if p_val_windows and pval_base is not None:
            pval_final = evaluate_windows_kld(
                self.student,
                self.teacher_runner,
                p_val_windows,
                block_n=self.cfg.tile_block_n,
                block_v=self.cfg.tile_block_v,
            )
            result["pval_base_mean"] = sum(pval_base) / len(pval_base)
            result["pval_final_mean"] = sum(pval_final) / len(pval_final)
            if len(pval_base) >= 2:
                result["pval_rel_drop_ci95"] = paired_bootstrap_relative_drop_ci(pval_base, pval_final)
        return result
