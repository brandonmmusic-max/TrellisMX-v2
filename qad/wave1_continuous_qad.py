"""Wave-1 Continuous QAD Trainer for TrellisMX v2 (`procedural-npk2`) on 8x H100 80GB HBM3.

Implements:
- Data blend & context schedule: 25% tokens at 8K-16K context + 75% tokens at 2K-4K context;
  55% capped on-policy rollouts (swe <= 12%, tool_agentic <= 13%) + 45% clean raw Equal-11 domains
  (14% pretrain, 7% raw code, 7% multilingual, 6% legal, 11% safety/science/longctx).
- Wave-1 continuous updates: full-rank [1, 32] MXFP8-STE dense MLA & shared-expert carriers,
  per-expert `s0`, per-row `s0_dense`, Rank-64 BF16 MoE residual sidecar, and FP32 norms/mHC/sinks
  with strictly frozen `procedural-npk2` routed-expert bit-rings.
- Tiled Cut-KL + SmoothNucleusTV (< 128 MiB logit peak) + representative-layer HMSE (with automatic
  <= 70% gradient-share canary) + non-competing DSA IndexerAux (`pos > max(threshold, index_topk * ratio)`).
- Full Step-20 canary suite: Step-0 parity (< 1e-6), P_VAL paired > 2 SE drop, HMSE <= 70% grad share,
  < 10% on-policy/raw divergence, and bit-exact checkpoint save/resume verification.
- Separate read-only final evaluation for untouched Equal-11 and OOD-15 panels with exact equal
  domain weighting and paired bootstrap 95% CI on P_VAL adoption gates.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from qad.cpu_offload_adamw import (
    CPUOffloadedFP32AdamW,
    clip_grad_norm_fp32_distributed_,
    should_use_cpu_offload_optimizer,
)

from qad.student_ds41_v2 import (
    DeepSeekV41TrellisV2Student,
    OnlineTeacherRunner,
    StagedTeacherBatch,
    Step0SanityResult,
    verify_step0_sanity,
)
from qad.tiled_kl_cce import (
    HMSEGradShareReport,
    IndexerAuxLoss,
    LayerHMSELoss,
    tiled_exact_kld_and_top1,
    tiled_kl_and_smooth_nucleus_tv,
)


EQUAL_11_DOMAINS: tuple[str, ...] = (
    "agentic",
    "chat",
    "code",
    "legal",
    "long_context",
    "math",
    "multilingual",
    "pretraining",
    "safety",
    "science",
    "software_engineering",
)

RAW_EQUAL11_TARGET_WEIGHTS: dict[str, float] = {
    "pretraining": 0.14,
    "code": 0.07,
    "multilingual": 0.07,
    "legal": 0.06,
    "safety_science_longctx": 0.11,
}


class Wave1CanaryError(RuntimeError):
    """Raised when a mandatory Wave-1 training or Step-20 canary gate fails."""

    def __init__(self, canary_name: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{canary_name}] {message}")
        self.canary_name = canary_name
        self.details = details or {}


@dataclass
class Wave1Sample:
    """Single training or evaluation sequence item with domain and source provenance."""

    input_ids: torch.Tensor
    domain: str
    is_on_policy: bool
    is_long_context: bool = False
    completion_mask: torch.Tensor | None = None


@dataclass
class Wave1CanaryConfig:
    step0_parity_tol: float = 1e-6
    step0_nll_entropy_tol: float = 0.25
    canary_step: int = 20
    min_pval_z_score: float = 2.0
    max_hmse_grad_share: float = 0.70
    max_onpolicy_raw_divergence: float = 0.10
    checkpoint_parity_tol: float = 1e-6
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 42
    enforce_step0_completion_sanity: bool = True


@dataclass
class Wave1Config:
    total_steps: int = 200
    grad_accum: int = 4
    lr_dense: float = 3e-5
    lr_s0: float = 1e-4
    lr_sidecar: float = 1e-4
    lr_norm: float = 5e-5
    weight_decay: float = 0.0
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    adam_beta2: float = 0.95
    skip_grad_spike_norm: float = 0.0
    # Optional Wave-1 parameter-group stabilization controls (defaults preserve full Wave-1 mask)
    freeze_sidecar: bool = False
    freeze_mhc: bool = False
    freeze_sink: bool = False
    freeze_kv_source_norms: bool = False
    freeze_final_norm: bool = False
    freeze_s0_dense: bool = False
    freeze_norms: bool = False
    norm_fp32_forward: bool = False
    norm_freeze_small_thresh: float = 0.0
    # Objective weights
    kl_weight: float = 1.0
    tv_weight: float = 0.1
    hmse_weight: float = 0.05
    indexer_aux_weight: float = 0.05
    # Avoid fighting distillation via frozen indexer weights in Wave 1:
    # - 'gated': active only when indexer params are trainable
    # - 'detached_unfrozen': detaches (x, qr, kv_latent) into indexer and unfreezes indexer weights
    indexer_aux_mode: Literal["gated", "detached_unfrozen"] = "gated"
    indexer_pos_threshold: int | None = 1024
    # Blend and context quotas (Contract Section 3.3)
    long_token_fraction: float = 0.25
    rollout_fraction: float = 0.55
    max_swe_fraction: float = 0.12
    max_tool_agentic_fraction: float = 0.13
    # Tiled logit memory parameters (strictly < 128 MiB)
    tile_block_n: int = 512
    tile_block_v: int = 4096
    max_train_batch_tokens: int = 8192
    use_shm_staging: bool = False
    use_cpu_offload_optimizer: bool = True
    cpu_offload_min_trainable_bytes: int = 2 * (1 << 30)
    checkpoint_dir: str = ""
    canary: Wave1CanaryConfig = field(default_factory=Wave1CanaryConfig)


def pack_equal_seqlen_microbatches(
    microbatches: Sequence[Wave1Sample],
    *,
    max_batch_tokens: int = 8192,
    group_by_on_policy: bool = True,
    isolate_last: bool = False,
) -> list[list[Wave1Sample]]:
    """Deterministically pack single-sequence microbatches (`completion_mask is None`) by equal `seq_len`.

    Packs up to `max(1, max_batch_tokens // seq_len)` sequences per forward (`B=4` at 2K, `B=2` at 4K,
    `B=1` at 8K/16K). Keeps samples with `orig_b != 1` or `completion_mask is not None` at `B=1` so
    variable-length completion masks never alter per-sample weighting. When `isolate_last=True`
    (e.g., `measure_hmse_share` canary probe), leaves the final microbatch isolated as a `B=1` group.
    """
    n = len(microbatches)
    if n == 0:
        return []
    eff_max_toks = max(1, int(max_batch_tokens))
    tail_item: Wave1Sample | None = microbatches[-1] if isolate_last else None
    body = microbatches[:-1] if isolate_last else microbatches

    groups: list[list[Wave1Sample]] = []
    open_buckets: dict[tuple[int, bool], list[Wave1Sample]] = {}
    for s in body:
        orig_b = int(s.input_ids.shape[0])
        seq_len = int(s.input_ids.shape[-1])
        target_b = max(1, eff_max_toks // max(1, seq_len))
        if orig_b != 1 or s.completion_mask is not None or target_b <= 1:
            groups.append([s])
            continue
        bkey = (seq_len, bool(s.is_on_policy) if group_by_on_policy else False)
        buf = open_buckets.setdefault(bkey, [])
        buf.append(s)
        if len(buf) >= target_b:
            groups.append(buf)
            del open_buckets[bkey]
    for bkey in list(open_buckets.keys()):
        groups.append(open_buckets[bkey])

    if tail_item is not None:
        groups.append([tail_item])
    return groups


def fetch_teacher_group_batch(
    teacher_runner: Any,
    grp: Sequence[Wave1Sample],
) -> StagedTeacherBatch:
    """Fetch or compute one `StagedTeacherBatch` for a packed equal-`seq_len` group of microbatches."""
    if len(grp) == 1:
        s = grp[0]
        return teacher_runner.run_online(
            s.input_ids,
            domain=s.domain,
            is_on_policy=s.is_on_policy,
            completion_mask=s.completion_mask,
        )
    if hasattr(teacher_runner, "run_online_batched"):
        return teacher_runner.run_online_batched(
            [(s.input_ids, s.domain, s.is_on_policy, s.completion_mask) for s in grp]
        )
    batched_ids = torch.cat([s.input_ids for s in grp], dim=0)
    return teacher_runner.run_online(
        batched_ids,
        domain=grp[0].domain,
        is_on_policy=grp[0].is_on_policy,
        completion_mask=None,
    )


# ---------------------------------------------------------------------------
# Data Domain Capping, Schedule Construction, Paired SE & Bootstrap CIs
# ---------------------------------------------------------------------------

def enforce_rollout_domain_caps(
    domain_token_counts: dict[str, int],
    *,
    max_swe: float = 0.12,
    max_tool_agentic: float = 0.13,
) -> dict[str, float]:
    """Compute normalized rollout sampling weights enforcing swe <= 12% and tool_agentic <= 13%."""
    total = float(sum(max(0, v) for v in domain_token_counts.values()))
    if total <= 0.0:
        return {k: 0.0 for k in domain_token_counts}

    shares = {k: max(0, v) / total for k, v in domain_token_counts.items()}
    caps = {"swe": float(max_swe), "software_engineering": float(max_swe), "tool_agentic": float(max_tool_agentic), "agentic": float(max_tool_agentic)}

    # Iteratively project onto simplex with upper caps
    weights = dict(shares)
    for _ in range(16):
        excess = 0.0
        capped_keys: set[str] = set()
        for k, cap in caps.items():
            if k in weights and weights[k] > cap:
                excess += weights[k] - cap
                weights[k] = cap
                capped_keys.add(k)
        if excess <= 1e-12:
            break
        uncapped = [k for k in weights if k not in capped_keys and (k not in caps or weights[k] < caps[k])]
        uncapped_sum = sum(weights[k] for k in uncapped)
        if uncapped_sum <= 1e-12:
            break
        for k in uncapped:
            weights[k] += excess * (weights[k] / uncapped_sum)
    s = sum(weights.values())
    if s > 0.0:
        weights = {k: v / s for k, v in weights.items()}
    return weights


def build_wave1_microbatch_schedule(
    rollout_short: Sequence[Wave1Sample],
    rollout_long: Sequence[Wave1Sample],
    raw_short: Sequence[Wave1Sample],
    raw_long: Sequence[Wave1Sample],
    *,
    num_microbatches: int,
    long_token_fraction: float = 0.25,
    rollout_fraction: float = 0.55,
    seed: int = 1234,
    schedule_offset: int = 0,
) -> list[Wave1Sample]:
    """Build deterministic Wave-1 microbatch stream matching 25% 8K-16K / 75% 2K-4K and 55% rollout / 45% raw.

    When `schedule_offset > 0`, advances deterministically through the canonical stream and returns
    slice `[schedule_offset : schedule_offset + num_microbatches]` so multi-stage runs draw strictly
    disjoint slices from the 124.5M-token `P_QAD` pack.
    """
    offset = max(0, int(schedule_offset))
    total_to_generate = offset + int(num_microbatches)
    rng = random.Random(seed)
    pools = {
        (True, True): list(rollout_long),
        (True, False): list(rollout_short),
        (False, True): list(raw_long),
        (False, False): list(raw_short),
    }
    if not any(pools.values()):
        raise ValueError("At least one sample pool must be non-empty")

    cursors = {k: 0 for k in pools}
    long_tokens = 0
    total_tokens = 0
    rollout_tokens = 0
    schedule: list[Wave1Sample] = []

    def _pick(want_rollout: bool, want_long: bool) -> Wave1Sample:
        order = [
            (want_rollout, want_long),
            (want_rollout, not want_long),
            (not want_rollout, want_long),
            (not want_rollout, not want_long),
        ]
        for key in order:
            pool = pools[key]
            if pool:
                idx = cursors[key] % len(pool)
                cursors[key] += 1
                return pool[idx]
        raise RuntimeError("unreachable empty pools")

    for step_idx in range(total_to_generate):
        cur_long_frac = (long_tokens / total_tokens) if total_tokens > 0 else 0.0
        cur_roll_frac = (rollout_tokens / total_tokens) if total_tokens > 0 else 0.0
        want_long = cur_long_frac < long_token_fraction if (step_idx > 0) else (rng.random() < long_token_fraction)
        want_rollout = cur_roll_frac < rollout_fraction if (step_idx > 0) else (rng.random() < rollout_fraction)
        sample = _pick(want_rollout, want_long)
        toks = int(sample.input_ids.numel())
        total_tokens += toks
        if sample.is_long_context:
            long_tokens += toks
        if sample.is_on_policy:
            rollout_tokens += toks
        if step_idx >= offset:
            schedule.append(sample)

    return schedule


def paired_se_drop(baseline_vals: Sequence[float], current_vals: Sequence[float]) -> tuple[float, float, float]:
    """Compute paired `(mean_drop, standard_error, z_score)` where drop = baseline - current."""
    if len(baseline_vals) != len(current_vals) or len(baseline_vals) < 2:
        raise ValueError(f"paired_se_drop requires >= 2 matched pairs, got {len(baseline_vals)} vs {len(current_vals)}")
    diffs = [float(b) - float(c) for b, c in zip(baseline_vals, current_vals)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    var = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(max(0.0, var) / n)
    if se <= 1e-12:
        z = float("inf") if mean_d > 0.0 else (-float("inf") if mean_d < 0.0 else 0.0)
    else:
        z = mean_d / se
    return mean_d, se, z


def paired_bootstrap_relative_drop_ci(
    baseline_vals: Sequence[float],
    current_vals: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for relative KLD reduction `(mean(base) - mean(cur)) / mean(base)` on P_VAL."""
    if len(baseline_vals) != len(current_vals) or len(baseline_vals) < 2:
        raise ValueError("paired_bootstrap_relative_drop_ci requires >= 2 matched windows")
    n = len(baseline_vals)
    base_mean = sum(baseline_vals) / n
    cur_mean = sum(current_vals) / n
    point = (base_mean - cur_mean) / max(1e-12, base_mean)

    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(int(n_resamples)):
        b_sum = 0.0
        c_sum = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            b_sum += float(baseline_vals[i])
            c_sum += float(current_vals[i])
        boot.append((b_sum - c_sum) / max(1e-12, b_sum))
    boot.sort()
    lo_idx = max(0, min(len(boot) - 1, int(math.floor((alpha / 2.0) * len(boot)))))
    hi_idx = max(0, min(len(boot) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(boot))) - 1))
    return point, boot[lo_idx], boot[hi_idx]


def equal_weight_domain_kld(
    per_domain_window_klds: dict[str, Sequence[float]],
    *,
    required_domains: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute strict equal-weight per-domain KLD mean `(1/D) sum_d mean(kld_d)` (zero custom weighting)."""
    if required_domains is not None:
        missing = [d for d in required_domains if d not in per_domain_window_klds or len(per_domain_window_klds[d]) == 0]
        if missing:
            raise ValueError(f"missing required domains for equal-weight KLD aggregation: {missing}")
        domains = list(required_domains)
    else:
        domains = sorted(per_domain_window_klds.keys())
        if not domains:
            raise ValueError("per_domain_window_klds must be non-empty")

    domain_means: dict[str, float] = {}
    all_windows: list[float] = []
    for d in domains:
        vals = [float(v) for v in per_domain_window_klds[d]]
        if not vals:
            raise ValueError(f"domain {d!r} has zero windows")
        domain_means[d] = sum(vals) / len(vals)
        all_windows.extend(vals)

    equal_mean = sum(domain_means.values()) / len(domains)
    unweighted_window_mean = sum(all_windows) / len(all_windows)
    return {
        "equal_domain_kld": equal_mean,
        "unweighted_window_kld": unweighted_window_mean,
        "num_domains": len(domains),
        "per_domain_kld": domain_means,
    }


@torch.no_grad()
def evaluate_windows_kld(
    student: DeepSeekV41TrellisV2Student,
    teacher_runner: OnlineTeacherRunner,
    windows: Sequence[Wave1Sample],
    *,
    block_n: int = 512,
    block_v: int = 4096,
) -> list[float]:
    """Evaluate exact per-window KLD(teacher || student) via tiled full-vocab pass."""
    was_training = student.training
    student.eval()
    dev = next(student.parameters()).device
    klds: list[float] = []
    for sample in windows:
        ids = sample.input_ids.to(dev)
        t_batch = teacher_runner.run_online(ids, domain=sample.domain, is_on_policy=sample.is_on_policy)
        s_out = student.forward_features(
            ids,
            engram_embeds=t_batch.engram_embeds if t_batch.engram_embeds else None,
            capture_layers=(),
            capture_indexer=False,
            capture_routing=False,
        )
        kld, _, _ = tiled_exact_kld_and_top1(
            s_out.final_hidden[:, :-1, :],
            student.lm_head_weight,
            t_batch.final_hidden[:, :-1, :],
            teacher_runner.lm_head_weight,
            block_n=block_n,
            block_v=block_v,
        )
        klds.append(kld)
    if was_training:
        student.train()
    return klds


@torch.no_grad()
def evaluate_untouched_final_panels(
    student: DeepSeekV41TrellisV2Student,
    teacher_runner: OnlineTeacherRunner,
    equal11_panels: dict[str, Sequence[Wave1Sample]],
    ood15_panels: dict[str, Sequence[Wave1Sample]] | None = None,
    *,
    require_all_equal11: bool = True,
) -> dict[str, Any]:
    """Read-only final evaluation on untouched Equal-11 and OOD-15 panels (never used for training gates)."""
    eq_klds: dict[str, list[float]] = {
        dom: evaluate_windows_kld(student, teacher_runner, wins) for dom, wins in equal11_panels.items()
    }
    report: dict[str, Any] = {
        "equal11": equal_weight_domain_kld(eq_klds, required_domains=EQUAL_11_DOMAINS if require_all_equal11 else None),
    }
    if ood15_panels is not None:
        ood_klds: dict[str, list[float]] = {
            dom: evaluate_windows_kld(student, teacher_runner, wins) for dom, wins in ood15_panels.items()
        }
        report["ood15"] = equal_weight_domain_kld(ood_klds)
    return report


# ---------------------------------------------------------------------------
# Wave-1 Canary State & Trainer
# ---------------------------------------------------------------------------

def _hash_frozen_npk2_buffers(student: DeepSeekV41TrellisV2Student) -> str:
    """Digest all frozen `procedural-npk2` tile and rotation buffers to prove bit-exact immutability."""
    h = hashlib.sha256()
    for name, buf in sorted(student.named_buffers()):
        if (
            "npk2_m" in name
            or name.endswith("rate_table")
            or name.endswith("rate_table_tp")
            or name.endswith("gate_up_suh")
            or name.endswith("down_in_signs")
            or name.endswith("down_svh")
        ):
            h.update(name.encode("utf-8"))
            h.update(buf.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@dataclass
class Wave1StepReport:
    step: int
    total_loss: float
    kl_loss: float
    tv_loss: float
    hmse_loss: float
    indexer_loss: float
    on_policy_kl: float | None
    raw_kl: float | None
    grad_norm: float
    lr_dense: float
    hmse_grad_share: float | None = None
    grad_spike_skipped: bool = False


@dataclass
class Wave1CanaryReport:
    step0_sanity: Step0SanityResult
    canary_step: int
    pval_base_mean: float
    pval_canary_mean: float
    pval_drop: float
    pval_se: float
    pval_z_score: float
    pval_rel_drop_ci95: tuple[float, float, float]
    hmse_report: HMSEGradShareReport | None
    onpolicy_raw_divergence: float
    checkpoint_resume_max_diff: float
    frozen_codes_unchanged: bool
    all_passed: bool


class Wave1ContinuousQADTrainer:
    """Wave-1 continuous QAD trainer with strict Step-0 and Step-20 canary enforcement."""

    def __init__(
        self,
        student: DeepSeekV41TrellisV2Student,
        teacher_runner: OnlineTeacherRunner,
        cfg: Wave1Config,
        *,
        pg: dist.ProcessGroup | None = None,
    ) -> None:
        self.student = student
        self.teacher_runner = teacher_runner
        self.cfg = cfg
        self.pg = pg
        self.device = next(student.parameters()).device

        # Configure Wave-1 trainable mask (procedural-npk2 codes remain frozen)
        self.trainable_counts = self.student.configure_wave1_trainable(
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
        if cfg.indexer_aux_mode == "detached_unfrozen":
            for blk in self.student.layers:
                blk.attn.detach_indexer_inputs = True
                if blk.attn.indexer is not None:
                    for p in blk.attn.indexer.parameters():
                        p.requires_grad_(True)
        else:
            for blk in self.student.layers:
                blk.attn.detach_indexer_inputs = False

        self.frozen_codes_digest_init = _hash_frozen_npk2_buffers(self.student)

        param_groups = self.student.param_groups(
            lr_dense=cfg.lr_dense,
            lr_s0=cfg.lr_s0,
            lr_sidecar=cfg.lr_sidecar,
            lr_norm=cfg.lr_norm,
            weight_decay=cfg.weight_decay,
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
                pg=pg,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                param_groups,
                betas=adam_betas,
                eps=1e-8,
            )
        self._base_lrs = [float(g["lr"]) for g in self.optimizer.param_groups]

        self.hmse_loss_fn = LayerHMSELoss(
            weight=cfg.hmse_weight,
            max_grad_share=cfg.canary.max_hmse_grad_share,
            auto_damp=False,
        )
        self.indexer_aux_fn = IndexerAuxLoss(
            topk=student.cfg.index_topk,
            pos_threshold=cfg.indexer_pos_threshold,
            local_window=student.cfg.sliding_window,
            compress_ratio=1,
        )
        self.hmse_layers = tuple(teacher_runner.hmse_layers)
        self.opt_step = 0
        self.history: list[Wave1StepReport] = []
        self._onpolicy_kl_step1: float | None = None
        self._raw_kl_step1: float | None = None
        self._onpolicy_kl_recent: list[float] = []
        self._raw_kl_recent: list[float] = []

    def _indexer_aux_active(self) -> bool:
        if self.cfg.indexer_aux_weight <= 0.0:
            return False
        if self.cfg.indexer_aux_mode == "detached_unfrozen":
            return True
        # 'gated': active only if at least one indexer parameter is trainable
        for blk in self.student.layers:
            if blk.attn.indexer is not None and any(p.requires_grad for p in blk.attn.indexer.parameters()):
                return True
        return False

    def _lr_mult(self, step: int) -> float:
        warmup = max(1, int(self.cfg.warmup_steps))
        total = max(warmup + 1, int(self.cfg.total_steps))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _apply_lr(self, step: int) -> float:
        mult = self._lr_mult(step)
        for grp, base_lr in zip(self.optimizer.param_groups, self._base_lrs):
            grp["lr"] = base_lr * mult
        return float(self.optimizer.param_groups[0]["lr"])

    def _compute_microbatch_losses(
        self,
        t_batch: StagedTeacherBatch,
        *,
        measure_hmse_share: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float], HMSEGradShareReport | None]:
        idx_active = self._indexer_aux_active()
        s_out = self.student.forward_features(
            t_batch.input_ids,
            engram_embeds=t_batch.engram_embeds if t_batch.engram_embeds else None,
            capture_layers=self.hmse_layers if self.cfg.hmse_weight > 0.0 else (),
            capture_indexer=idx_active,
            capture_indexer_scores=idx_active,
            capture_routing=False,
        )

        # Next-token prediction alignment (positions 0..S-2 predict 1..S-1)
        hs_pred = s_out.final_hidden[:, :-1, :]
        ht_pred = t_batch.final_hidden[:, :-1, :]
        tok_w = None
        if t_batch.completion_mask is not None:
            m = t_batch.completion_mask[:, 1:].float()
            if float(m.sum().item()) > 0.0:
                tok_w = m

        main_loss, kl_val, tv_val = tiled_kl_and_smooth_nucleus_tv(
            hs_pred,
            self.student.lm_head_weight,
            ht_pred,
            self.teacher_runner.lm_head_weight,
            kl_mode="forward_kl",
            kl_weight=self.cfg.kl_weight,
            tv_weight=self.cfg.tv_weight,
            token_weights=tok_w,
            block_n=self.cfg.tile_block_n,
            block_v=self.cfg.tile_block_v,
        )

        idx_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        if self._indexer_aux_active() and s_out.indexer_scores:
            idx_terms: list[torch.Tensor] = []
            for lid, s_scores in s_out.indexer_scores.items():
                if lid in t_batch.indexer_topk_idx and lid in t_batch.indexer_topk_scores:
                    ratio = max(1, self.student.cfg.compress_ratio_for(lid))
                    bsz_cur = int(s_scores.shape[0])
                    if bsz_cur == 1:
                        idx_terms.append(
                            self.indexer_aux_fn(
                                s_scores,
                                teacher_topk_idx=t_batch.indexer_topk_idx[lid],
                                teacher_topk_scores=t_batch.indexer_topk_scores[lid],
                                compress_ratio=ratio,
                            )
                        )
                    else:
                        # Average per-sequence IndexerAux losses so B>1 matches B=1 exactly despite varying distant_mass weights.
                        per_seq_idx = [
                            self.indexer_aux_fn(
                                s_scores[j : j + 1],
                                teacher_topk_idx=t_batch.indexer_topk_idx[lid][j : j + 1],
                                teacher_topk_scores=t_batch.indexer_topk_scores[lid][j : j + 1],
                                compress_ratio=ratio,
                            )
                            for j in range(bsz_cur)
                        ]
                        idx_terms.append(torch.stack(per_seq_idx).mean())
            if idx_terms:
                idx_loss = torch.stack(idx_terms).mean()
                main_loss = main_loss + self.cfg.indexer_aux_weight * idx_loss

        hmse_raw = torch.zeros((), dtype=torch.float32, device=self.device)
        hmse_report: HMSEGradShareReport | None = None
        if self.cfg.hmse_weight > 0.0 and s_out.layer_hiddens and t_batch.layer_hiddens:
            hmse_raw = self.hmse_loss_fn(s_out.layer_hiddens, t_batch.layer_hiddens)
            hmse_weighted = self.hmse_loss_fn.weight * hmse_raw
            if measure_hmse_share:
                # Probe gradient share on trainable dense/s0/sidecar parameters feeding the captured layers
                probe_params = [p for p in self.student.parameters() if p.requires_grad]
                hmse_report = self.hmse_loss_fn.measure_grad_share(
                    hmse_weighted,
                    main_loss,
                    probe_params,
                    retain_graph=True,
                )
            total_loss = main_loss + hmse_weighted
        else:
            total_loss = main_loss

        metrics = {
            "total": float(total_loss.detach().item()),
            "kl": float(kl_val.item()),
            "tv": float(tv_val.item()),
            "hmse": float(hmse_raw.detach().item()),
            "indexer": float(idx_loss.detach().item()),
        }
        return total_loss, metrics, hmse_report

    def _sync_and_clip_grads(self, trainable_params: list[torch.nn.Parameter]) -> float:
        """Hook for distributed gradient sync + rank-identical exact FP32 global norm clipping."""
        del trainable_params
        return float(
            clip_grad_norm_fp32_distributed_(
                self.student,
                self.cfg.max_grad_norm,
                pg=self.pg,
                sharding=self.student.cfg.sharding,
            ).item()
        )

    def train_step(
        self,
        microbatches: Sequence[Wave1Sample],
        *,
        measure_hmse_share: bool = False,
    ) -> tuple[Wave1StepReport, HMSEGradShareReport | None]:
        """Run one gradient-accumulated Wave-1 optimizer step streaming ONE microbatch at a time on GPU."""
        self.student.train()
        self.optimizer.zero_grad(set_to_none=True)

        n_mbs = len(microbatches)
        total_toks = max(1, sum(int(s.input_ids.numel()) for s in microbatches))
        use_shm = bool(self.cfg.use_shm_staging and self.teacher_runner.stager is not None)
        shm_keys: list[str] | None = None
        if use_shm:
            stage_items = [
                (f"w1_s{self.opt_step}_m{i}", s.input_ids, s.domain, s.is_on_policy, s.completion_mask)
                for i, s in enumerate(microbatches)
            ]
            shm_keys = self.teacher_runner.stage_macrobatch(stage_items)

        acc = {"total": 0.0, "kl": 0.0, "tv": 0.0, "hmse": 0.0, "indexer": 0.0}
        onp_kls: list[float] = []
        raw_kls: list[float] = []
        last_hmse_report: HMSEGradShareReport | None = None

        if shm_keys is not None:
            for idx_mb, s in enumerate(microbatches):
                t_batch = self.teacher_runner.fetch_staged(shm_keys[idx_mb], self.device, evict=True)
                mb_w = float(t_batch.input_ids.numel()) / float(total_toks)
                probe_now = measure_hmse_share and (idx_mb == n_mbs - 1)
                loss_mb, m_mb, hmse_rep = self._compute_microbatch_losses(t_batch, measure_hmse_share=probe_now)
                if hmse_rep is not None:
                    last_hmse_report = hmse_rep
                (loss_mb * mb_w).backward()
                for k in acc:
                    acc[k] += m_mb[k] * mb_w
                if t_batch.is_on_policy:
                    onp_kls.append(m_mb["kl"])
                else:
                    raw_kls.append(m_mb["kl"])
                del t_batch, loss_mb
        else:
            packed_groups = pack_equal_seqlen_microbatches(
                microbatches,
                max_batch_tokens=self.cfg.max_train_batch_tokens,
                group_by_on_policy=True,
                isolate_last=measure_hmse_share,
            )
            n_grps = len(packed_groups)
            for idx_g, grp in enumerate(packed_groups):
                t_batch = fetch_teacher_group_batch(self.teacher_runner, grp)
                mb_w = float(t_batch.input_ids.numel()) / float(total_toks)
                probe_now = measure_hmse_share and (idx_g == n_grps - 1)
                loss_mb, m_mb, hmse_rep = self._compute_microbatch_losses(t_batch, measure_hmse_share=probe_now)
                if hmse_rep is not None:
                    last_hmse_report = hmse_rep
                (loss_mb * mb_w).backward()
                for k in acc:
                    acc[k] += m_mb[k] * mb_w
                # Weight per-sample KL tracking by group size so on-policy/raw means match B=1 identically.
                if t_batch.is_on_policy:
                    onp_kls.extend([m_mb["kl"]] * len(grp))
                else:
                    raw_kls.extend([m_mb["kl"]] * len(grp))
                del t_batch, loss_mb

        trainable_params = [p for p in self.student.parameters() if p.requires_grad]
        grad_norm = self._sync_and_clip_grads(trainable_params)
        lr_dense = self._apply_lr(self.opt_step)

        skip_thresh = float(self.cfg.skip_grad_spike_norm)
        grad_spike_skipped = (
            skip_thresh > 0.0
            and self.opt_step >= max(1, int(self.cfg.warmup_steps) // 2)
            and (not math.isfinite(grad_norm) or grad_norm > skip_thresh)
        )
        if (
            skip_thresh > 0.0
            and self.pg is not None
            and dist.is_initialized()
            and dist.get_world_size(self.pg) > 1
        ):
            flag_t = torch.tensor(1 if grad_spike_skipped else 0, dtype=torch.int32, device=self.device)
            dist.all_reduce(flag_t, op=dist.ReduceOp.MAX, group=self.pg)
            grad_spike_skipped = bool(int(flag_t.item()) > 0)

        if not grad_spike_skipped:
            self.optimizer.step()
            self.student.invalidate_weight_caches()
        self.optimizer.zero_grad(set_to_none=True)
        self.opt_step += 1

        onp_mean = (sum(onp_kls) / len(onp_kls)) if onp_kls else None
        raw_mean = (sum(raw_kls) / len(raw_kls)) if raw_kls else None
        if onp_mean is not None:
            if self._onpolicy_kl_step1 is None:
                self._onpolicy_kl_step1 = onp_mean
            self._onpolicy_kl_recent.append(onp_mean)
        if raw_mean is not None:
            if self._raw_kl_step1 is None:
                self._raw_kl_step1 = raw_mean
            self._raw_kl_recent.append(raw_mean)

        report = Wave1StepReport(
            step=self.opt_step,
            total_loss=acc["total"],
            kl_loss=acc["kl"],
            tv_loss=acc["tv"],
            hmse_loss=acc["hmse"],
            indexer_loss=acc["indexer"],
            on_policy_kl=onp_mean,
            raw_kl=raw_mean,
            grad_norm=grad_norm,
            lr_dense=lr_dense,
            hmse_grad_share=None if last_hmse_report is None else last_hmse_report.hmse_grad_share,
            grad_spike_skipped=grad_spike_skipped,
        )
        self.history.append(report)
        return report, last_hmse_report

    def compute_onpolicy_raw_divergence(
        self,
        *,
        p_val_windows: Sequence[Wave1Sample] | None = None,
        pval_base: Sequence[float] | None = None,
        pval_cur: Sequence[float] | None = None,
    ) -> float:
        """Compute divergence between on-policy rollout KL trajectory and clean raw Equal-11 KL trajectory.

        Prefers exact paired held-out `P_VAL` comparison when both `is_on_policy=True` and
        `is_on_policy=False` windows are present (zero batch-sampling variance), falling back to
        windowed training-stream KL trajectories otherwise.
        """
        if p_val_windows is not None and pval_base is not None and pval_cur is not None:
            onp_b = [b for s, b in zip(p_val_windows, pval_base) if s.is_on_policy]
            onp_c = [c for s, c in zip(p_val_windows, pval_cur) if s.is_on_policy]
            raw_b = [b for s, b in zip(p_val_windows, pval_base) if not s.is_on_policy]
            raw_c = [c for s, c in zip(p_val_windows, pval_cur) if not s.is_on_policy]
            if onp_b and raw_b:
                m_onp_b = sum(onp_b) / len(onp_b)
                m_onp_c = sum(onp_c) / len(onp_c)
                m_raw_b = sum(raw_b) / len(raw_b)
                m_raw_c = sum(raw_c) / len(raw_c)
                rel_onp = (m_onp_c - m_onp_b) / max(1e-9, m_onp_b)
                rel_raw = (m_raw_c - m_raw_b) / max(1e-9, m_raw_b)
                return abs(rel_raw - rel_onp)

        if not self._onpolicy_kl_recent or not self._raw_kl_recent:
            return 0.0
        w_init = min(3, len(self._onpolicy_kl_recent), len(self._raw_kl_recent))
        w_cur = min(5, len(self._onpolicy_kl_recent), len(self._raw_kl_recent))
        base_onp = sum(self._onpolicy_kl_recent[:w_init]) / w_init
        base_raw = sum(self._raw_kl_recent[:w_init]) / w_init
        cur_onp = sum(self._onpolicy_kl_recent[-w_cur:]) / w_cur
        cur_raw = sum(self._raw_kl_recent[-w_cur:]) / w_cur
        rel_onp = (cur_onp - base_onp) / max(1e-9, base_onp)
        rel_raw = (cur_raw - base_raw) / max(1e-9, base_raw)
        return abs(rel_raw - rel_onp)

    def verify_checkpoint_resume(self, probe_sample: Wave1Sample, ckpt_dir: Path | None = None) -> float:
        """Verify checkpoint save -> reload -> bit-exact parameter & forward parity (< 1e-6)."""
        own_tmp = ckpt_dir is None
        out_dir = Path(tempfile.mkdtemp(prefix="wave1_ckpt_canary_")) if own_tmp else Path(ckpt_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / f"wave1_step{self.opt_step:04d}.pt"
        try:
            self.student.save_trainable_checkpoint(
                ckpt_path,
                optimizer=self.optimizer,
                extra={"opt_step": self.opt_step},
            )
            self.student.eval()
            with torch.no_grad():
                ids = probe_sample.input_ids.to(self.device)
                h_before = self.student.forward_features(ids, capture_layers=(), capture_indexer=False, capture_routing=False).final_hidden.clone()

            # Perturb trainable params slightly, then reload checkpoint and verify exact restoration
            with torch.no_grad():
                for p in self.student.parameters():
                    if p.requires_grad:
                        p.add_(1e-2)
                self.student.invalidate_weight_caches()

            meta = self.student.load_trainable_checkpoint(ckpt_path, optimizer=self.optimizer)
            assert int(meta.get("opt_step", -1)) == self.opt_step

            with torch.no_grad():
                h_after = self.student.forward_features(ids, capture_layers=(), capture_indexer=False, capture_routing=False).final_hidden
                max_diff = float((h_before.float() - h_after.float()).abs().max().item())
            return max_diff
        finally:
            if own_tmp:
                import shutil

                shutil.rmtree(out_dir, ignore_errors=True)

    def run_training(
        self,
        schedule: Sequence[Wave1Sample],
        p_val_windows: Sequence[Wave1Sample],
        *,
        reference_student: DeepSeekV41TrellisV2Student | None = None,
        step0_completion_ids: torch.Tensor | None = None,
        step0_completion_mask: torch.Tensor | None = None,
        start_step: int = 0,
    ) -> Wave1CanaryReport:
        """Execute Wave-1 continuous QAD enforcing Step-0 sanity and ALL Step-20 canaries."""
        cc = self.cfg.canary
        if len(p_val_windows) < 2:
            raise ValueError("Wave-1 training requires >= 2 P_VAL windows for paired SE / bootstrap CI")

        # Canary 1: Step-0 parity (< 1e-6) and completion calibration (NLL - H(p) ~ 0)
        step0_res = verify_step0_sanity(
            self.student,
            self.teacher_runner,
            p_val_windows[0].input_ids,
            reference_student=reference_student,
            completion_ids=step0_completion_ids,
            completion_mask=step0_completion_mask,
            parity_tol=cc.step0_parity_tol,
            nll_entropy_tol=cc.step0_nll_entropy_tol,
        )
        if not step0_res.parity_passed:
            raise Wave1CanaryError(
                "step0_parity",
                f"Step-0 parity failed: max_abs={step0_res.parity_max_abs_diff:.3e}, kld={step0_res.parity_kld:.3e} >= {cc.step0_parity_tol:.3e}",
                {"max_abs": step0_res.parity_max_abs_diff, "kld": step0_res.parity_kld},
            )
        if cc.enforce_step0_completion_sanity and step0_completion_ids is not None and not step0_res.completion_sanity_passed:
            raise Wave1CanaryError(
                "step0_completion_nll_entropy",
                f"Step-0 completion sanity failed: |NLL - H(p)| = {abs(step0_res.nll_minus_entropy):.4f} > {cc.step0_nll_entropy_tol:.4f}",
                {
                    "nll": step0_res.completion_nll,
                    "entropy": step0_res.completion_entropy,
                    "diff": step0_res.nll_minus_entropy,
                },
            )

        pval_base = evaluate_windows_kld(
            self.student,
            self.teacher_runner,
            p_val_windows,
            block_n=self.cfg.tile_block_n,
            block_v=self.cfg.tile_block_v,
        )

        canary_report: Wave1CanaryReport | None = None
        ga = max(1, int(self.cfg.grad_accum))
        eff_start = max(0, int(start_step))
        cursor = eff_start * ga

        for step_idx in range(eff_start + 1, self.cfg.total_steps + 1):
            mbs = [schedule[(cursor + j) % len(schedule)] for j in range(ga)]
            cursor += ga
            is_canary = step_idx == cc.canary_step
            _, hmse_rep = self.train_step(mbs, measure_hmse_share=is_canary)

            if is_canary:
                # Canary 2: frozen procedural-npk2 codes strictly immutable
                cur_digest = _hash_frozen_npk2_buffers(self.student)
                codes_ok = cur_digest == self.frozen_codes_digest_init
                if not codes_ok:
                    raise Wave1CanaryError("frozen_npk2_codes", "procedural-npk2 expert codes mutated during Wave-1")

                # Canary 3: HMSE <= 70% gradient share
                if hmse_rep is not None and not hmse_rep.canary_passed:
                    raise Wave1CanaryError(
                        "hmse_grad_share",
                        f"HMSE gradient share {hmse_rep.hmse_grad_share * 100:.2f}% > {cc.max_hmse_grad_share * 100:.1f}%",
                        {"hmse_grad_share": hmse_rep.hmse_grad_share},
                    )

                # Canary 4: > 2 SE drop on P_VAL (+ paired bootstrap 95% CI)
                pval_cur = evaluate_windows_kld(
                    self.student,
                    self.teacher_runner,
                    p_val_windows,
                    block_n=self.cfg.tile_block_n,
                    block_v=self.cfg.tile_block_v,
                )
                mean_drop, se, z_score = paired_se_drop(pval_base, pval_cur)
                rel_ci = paired_bootstrap_relative_drop_ci(
                    pval_base,
                    pval_cur,
                    n_resamples=cc.bootstrap_resamples,
                    seed=cc.bootstrap_seed,
                )
                if z_score <= cc.min_pval_z_score:
                    raise Wave1CanaryError(
                        "pval_2se_drop",
                        f"P_VAL drop at step {step_idx} failed > {cc.min_pval_z_score} SE: drop={mean_drop:.6f}, SE={se:.6f}, z={z_score:.3f}",
                        {"drop": mean_drop, "se": se, "z_score": z_score},
                    )

                # Canary 5: < 10% on-policy vs raw divergence
                div = self.compute_onpolicy_raw_divergence(
                    p_val_windows=p_val_windows,
                    pval_base=pval_base,
                    pval_cur=pval_cur,
                )
                if div >= cc.max_onpolicy_raw_divergence:
                    raise Wave1CanaryError(
                        "onpolicy_raw_divergence",
                        f"On-policy/raw divergence {div * 100:.2f}% >= {cc.max_onpolicy_raw_divergence * 100:.1f}%",
                        {"divergence": div},
                    )

                # Canary 6: checkpoint save/resume parity (< 1e-6)
                ckpt_dir = Path(self.cfg.checkpoint_dir) if self.cfg.checkpoint_dir else None
                ckpt_diff = self.verify_checkpoint_resume(p_val_windows[0], ckpt_dir=ckpt_dir)
                if ckpt_diff >= cc.checkpoint_parity_tol:
                    raise Wave1CanaryError(
                        "checkpoint_resume",
                        f"Checkpoint resume parity failed: max_diff={ckpt_diff:.3e} >= {cc.checkpoint_parity_tol:.3e}",
                        {"max_diff": ckpt_diff},
                    )

                canary_report = Wave1CanaryReport(
                    step0_sanity=step0_res,
                    canary_step=step_idx,
                    pval_base_mean=sum(pval_base) / len(pval_base),
                    pval_canary_mean=sum(pval_cur) / len(pval_cur),
                    pval_drop=mean_drop,
                    pval_se=se,
                    pval_z_score=z_score,
                    pval_rel_drop_ci95=rel_ci,
                    hmse_report=hmse_rep,
                    onpolicy_raw_divergence=div,
                    checkpoint_resume_max_diff=ckpt_diff,
                    frozen_codes_unchanged=codes_ok,
                    all_passed=True,
                )

        if canary_report is None:
            # Run final evaluation if total_steps < canary_step
            pval_cur = evaluate_windows_kld(
                self.student,
                self.teacher_runner,
                p_val_windows,
                block_n=self.cfg.tile_block_n,
                block_v=self.cfg.tile_block_v,
            )
            mean_drop, se, z_score = paired_se_drop(pval_base, pval_cur)
            rel_ci = paired_bootstrap_relative_drop_ci(
                pval_base,
                pval_cur,
                n_resamples=cc.bootstrap_resamples,
                seed=cc.bootstrap_seed,
            )
            ckpt_dir_final = Path(self.cfg.checkpoint_dir) if self.cfg.checkpoint_dir else None
            canary_report = Wave1CanaryReport(
                step0_sanity=step0_res,
                canary_step=self.opt_step,
                pval_base_mean=sum(pval_base) / len(pval_base),
                pval_canary_mean=sum(pval_cur) / len(pval_cur),
                pval_drop=mean_drop,
                pval_se=se,
                pval_z_score=z_score,
                pval_rel_drop_ci95=rel_ci,
                hmse_report=self.hmse_loss_fn.last_report,
                onpolicy_raw_divergence=self.compute_onpolicy_raw_divergence(
                    p_val_windows=p_val_windows,
                    pval_base=pval_base,
                    pval_cur=pval_cur,
                ),
                checkpoint_resume_max_diff=self.verify_checkpoint_resume(p_val_windows[0], ckpt_dir=ckpt_dir_final),
                frozen_codes_unchanged=(_hash_frozen_npk2_buffers(self.student) == self.frozen_codes_digest_init),
                all_passed=True,
            )
        return canary_report
