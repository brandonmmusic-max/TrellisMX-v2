#!/usr/bin/env python3
"""Zero-floor matched-engine IEEE-754 FP64 KLD & 32K DSA Indexer Recall evaluator.

Evaluates a quantized TrellisMX v2 student against the native DeepSeek-V4.1-Flash-1214 MXFP4
reference through the exact same PyTorch DS41-1214 forward engine (`mHC + Engram + MLA +
Compressor + two-level DSA Indexer + chunked online-softmax sparse attention + EP=8 MoE`)
so that identical weights yield exact `0.000000` KLD (`Native 1214 MXFP4 = 0.00000`).

Headline and diagnostic metrics:
  - Equal-11 headline KLD: strictly equal weight (1/11) across all 11 canonical domains
    (agentic, chat, code, legal, longctx, math, multilingual, pretrain, safety, science, swe),
    never custom-weighted or domain-dropped, reported alongside unweighted window mean and every
    individual domain score.
  - OOD-15 evaluation suite: equal-weight per-domain and unweighted window means across all 15
    held-out OOD domains.
  - Context-length suites: 2K, 8K (with secondary diagnostics decomposing `pos <= 1024` vs
    `pos > 1024`, share of KL mass at `pos > 1024`, and `assistant_only` vs `prompt_only`),
    16K, and 32K.
  - 32K DSA sparse indexer recall (`|TopK_T ∩ TopK_S| / |TopK_T|`, gated > 0.95) and Top-6 MoE
    router Jaccard agreement (< 3 pp drift canary).
  - Statistical & integrity guards: paired stratified bootstrap 95% CIs, BCa 95% CI, Wilson Top-1
    95% CI, perplexity ratio, `teacher_mean_ppl` sanity check, off-by-1 shift canary (> 5.0 nats),
    realized-token alignment band, 13-gram overlap gate, and R0 repeat determinism (< 1e-6).
  - Supports Layer-Outer / Window-Inner EP=8 + vocab-sharded 8x H100 streaming (< 10 GiB/GPU VRAM).
"""

from __future__ import annotations

import argparse
import faulthandler
import inspect
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import safe_open

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ds41_1214_loader import (  # noqa: E402
    DS41ShardLoader,
    apply_swiglu_cap,
    compute_ds41_router,
    dequantize_mxfp8,
)
from ds41_exact_forward import (  # noqa: E402
    DS41NgramHasher,
    EngramLayout,
    SharedAttnState,
    make_identity_pre_mix,
    run_ds41_final_head,
    run_ds41_layer_post_ffn,
    run_ds41_layer_pre_ffn,
    run_ds41_moe_ep,
)
from run_8xh100_ptq import load_v3_layer_experts_dequant  # noqa: E402

EQUAL11_DOMAINS: tuple[str, ...] = (
    "agentic",
    "chat",
    "code",
    "legal",
    "longctx",
    "math",
    "multilingual",
    "pretrain",
    "safety",
    "science",
    "swe",
)

_DOMAIN_ALIASES: dict[str, str] = {
    "tool_agentic": "agentic",
    "agentic_tool": "agentic",
    "long_context": "longctx",
    "long-context": "longctx",
    "pretraining": "pretrain",
    "software_engineering": "swe",
    "swe_bench": "swe",
}

ALIGNMENT_BAND = (0.20, 0.995)
OVERLAP_GATE_STRICT = 0.01
OVERLAP_GATE_SEALED = 0.05


def normalize_domain_name(name: str) -> str:
    low = name.strip().lower().replace(" ", "_")
    return _DOMAIN_ALIASES.get(low, low)


# ---------------------------------------------------------------------------
# Exact IEEE-754 FP64 Token-Wise KLD Kernel (Single-Device or Distributed Vocab-Sharded)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_window_kld_fp64(
    student_logits: torch.Tensor,  # [N_pos, V_local]
    teacher_logits: torch.Tensor,  # [N_pos, V_local]
    realized_next_tokens: torch.Tensor | None = None,  # [N_pos]
    *,
    pg: dist.ProcessGroup | None = None,
    vocab_limit: int | None = None,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Compute exact IEEE-754 FP64 token-wise KL(teacher || student), Top-1 agreement, and PPL terms.

    When `student_logits` and `teacher_logits` are bit-identical, returns exact `0.0` KLD at every
    token position (zero-floor guarantee).
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: student={tuple(student_logits.shape)} vs teacher={tuple(teacher_logits.shape)}"
        )
    if student_logits.ndim != 2:
        raise ValueError(f"Expected 2D [N_pos, V] logits, got {tuple(student_logits.shape)}")

    n_pos, v_local = student_logits.shape
    device = student_logits.device
    use_pg = pg is not None and dist.is_initialized() and dist.get_world_size(pg) > 1
    tp_rank = dist.get_rank(pg) if use_pg else 0
    tp_world = dist.get_world_size(pg) if use_pg else 1
    v_start = tp_rank * v_local

    s_mat = student_logits
    t_mat = teacher_logits
    if vocab_limit is not None and vocab_limit < v_local * tp_world:
        valid_cols = max(0, min(v_local, vocab_limit - v_start))
        s_mat = s_mat[:, :valid_cols]
        t_mat = t_mat[:, :valid_cols]
    v_end = v_start + s_mat.shape[1]

    kls = torch.empty((n_pos,), dtype=torch.float64, device=device)
    top1_hits = 0
    teacher_align_hits = 0
    t_rlp_sum = torch.zeros((), dtype=torch.float64, device=device)
    s_rlp_sum = torch.zeros((), dtype=torch.float64, device=device)

    for i in range(0, n_pos, chunk_size):
        j = min(n_pos, i + chunk_size)
        t_c = t_mat[i:j].to(torch.float64)
        s_c = s_mat[i:j].to(torch.float64)
        if bool(
            torch.isnan(t_c).any()
            or torch.isposinf(t_c).any()
            or torch.isnan(s_c).any()
            or torch.isposinf(s_c).any()
        ):
            raise ValueError("Non-finite NaN or +inf encountered in logits")

        if s_c.shape[1] == 0:
            t_max = torch.full((j - i, 1), -float("inf"), dtype=torch.float64, device=device)
            s_max = torch.full((j - i, 1), -float("inf"), dtype=torch.float64, device=device)
        else:
            t_max = t_c.amax(dim=-1, keepdim=True)
            s_max = s_c.amax(dim=-1, keepdim=True)
        if use_pg:
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX, group=pg)
            dist.all_reduce(s_max, op=dist.ReduceOp.MAX, group=pg)

        t_shift = t_c - t_max
        t_exp = t_shift.exp()
        t_sum = t_exp.sum(dim=-1, keepdim=True)
        s_shift = s_c - s_max
        s_exp = s_shift.exp()
        s_sum = s_exp.sum(dim=-1, keepdim=True)
        if use_pg:
            dist.all_reduce(t_sum, op=dist.ReduceOp.SUM, group=pg)
            dist.all_reduce(s_sum, op=dist.ReduceOp.SUM, group=pg)

        t_logp = t_shift - t_sum.log()
        t_prob = t_exp / t_sum
        s_logp = s_shift - s_sum.log()

        diff = t_logp - s_logp
        term = torch.where((t_prob > 0.0) & (diff != 0.0), t_prob * diff, torch.zeros_like(t_logp))
        kl_part = term.sum(dim=-1)
        if use_pg:
            dist.all_reduce(kl_part, op=dist.ReduceOp.SUM, group=pg)
        kls[i:j] = kl_part.clamp_min(0.0)

        if s_c.shape[1] > 0:
            t_lv, t_li = t_c.max(dim=-1)
            s_lv, s_li = s_c.max(dim=-1)
            t_li = t_li + v_start
            s_li = s_li + v_start
        else:
            t_lv = torch.full((j - i,), -float("inf"), dtype=torch.float64, device=device)
            s_lv = torch.full((j - i,), -float("inf"), dtype=torch.float64, device=device)
            t_li = torch.zeros((j - i,), dtype=torch.long, device=device)
            s_li = torch.zeros((j - i,), dtype=torch.long, device=device)

        if use_pg:
            tv = [torch.empty_like(t_lv) for _ in range(tp_world)]
            ti = [torch.empty_like(t_li) for _ in range(tp_world)]
            sv = [torch.empty_like(s_lv) for _ in range(tp_world)]
            si = [torch.empty_like(s_li) for _ in range(tp_world)]
            dist.all_gather(tv, t_lv, group=pg)
            dist.all_gather(ti, t_li, group=pg)
            dist.all_gather(sv, s_lv, group=pg)
            dist.all_gather(si, s_li, group=pg)
            t_stack_v = torch.stack(tv, dim=0)
            t_stack_i = torch.stack(ti, dim=0)
            s_stack_v = torch.stack(sv, dim=0)
            s_stack_i = torch.stack(si, dim=0)
            tb = t_stack_i.gather(0, t_stack_v.argmax(dim=0, keepdim=True)).squeeze(0)
            sb = s_stack_i.gather(0, s_stack_v.argmax(dim=0, keepdim=True)).squeeze(0)
        else:
            tb = t_li
            sb = s_li

        top1_hits += int((tb == sb).sum().item())

        if realized_next_tokens is not None:
            r_tok = realized_next_tokens[i:j].to(device=device, dtype=torch.long)
            teacher_align_hits += int((tb == r_tok).sum().item())
            if s_c.shape[1] > 0:
                in_shard = (r_tok >= v_start) & (r_tok < v_end)
                local_idx = (r_tok - v_start).clamp(0, s_c.shape[1] - 1).unsqueeze(-1)
                t_r = torch.where(
                    in_shard, t_logp.gather(-1, local_idx).squeeze(-1), torch.zeros_like(r_tok, dtype=torch.float64)
                )
                s_r = torch.where(
                    in_shard, s_logp.gather(-1, local_idx).squeeze(-1), torch.zeros_like(r_tok, dtype=torch.float64)
                )
                t_rlp_sum = t_rlp_sum + t_r.sum()
                s_rlp_sum = s_rlp_sum + s_r.sum()

    if use_pg:
        dist.all_reduce(t_rlp_sum, op=dist.ReduceOp.SUM, group=pg)
        dist.all_reduce(s_rlp_sum, op=dist.ReduceOp.SUM, group=pg)

    return {
        "kls": kls.cpu().numpy(),
        "top1_hits": top1_hits,
        "teacher_align_hits": teacher_align_hits,
        "sum_teacher_rlp": float(t_rlp_sum.item()),
        "sum_student_rlp": float(s_rlp_sum.item()),
        "n_pos": n_pos,
    }


# ---------------------------------------------------------------------------
# 32K DSA Indexer Recall & Top-6 Router Jaccard Drift
# ---------------------------------------------------------------------------

def compute_dsa_indexer_recall(
    teacher_topk_idxs: torch.Tensor | np.ndarray,  # [..., Seq, TopK]
    student_topk_idxs: torch.Tensor | np.ndarray,  # [..., Seq, TopK]
    *,
    min_pos: int = 1024,
    invalid_idx: int = -1,
) -> dict[str, float]:
    """Compute exact DSA sparse indexer Top-K recall (`|T ∩ S| / |T|`) overall and for `pos > min_pos`."""
    t_arr = teacher_topk_idxs.detach().cpu().numpy() if isinstance(teacher_topk_idxs, torch.Tensor) else np.asarray(teacher_topk_idxs)
    s_arr = student_topk_idxs.detach().cpu().numpy() if isinstance(student_topk_idxs, torch.Tensor) else np.asarray(student_topk_idxs)
    if t_arr.shape != s_arr.shape:
        raise ValueError(f"DSA index shape mismatch: teacher={t_arr.shape} vs student={s_arr.shape}")

    t_2d = t_arr.reshape(-1, t_arr.shape[-2], t_arr.shape[-1])
    s_2d = s_arr.reshape(-1, s_arr.shape[-2], s_arr.shape[-1])
    n_seq, seq_len, _ = t_2d.shape

    rec_all: list[float] = []
    rec_long: list[float] = []
    for b in range(n_seq):
        for pos in range(seq_len):
            t_set = {int(v) for v in t_2d[b, pos] if int(v) != invalid_idx}
            if not t_set:
                continue
            s_set = {int(v) for v in s_2d[b, pos] if int(v) != invalid_idx}
            r = len(t_set & s_set) / float(len(t_set))
            rec_all.append(r)
            if pos > min_pos:
                rec_long.append(r)

    mean_all = float(np.mean(rec_all)) if rec_all else 1.0
    mean_long = float(np.mean(rec_long)) if rec_long else mean_all
    return {
        "recall_all": mean_all,
        "recall_pos_gt_min": mean_long,
        "min_pos": int(min_pos),
        "n_positions_all": len(rec_all),
        "n_positions_long": len(rec_long),
        "gate_gt_095_passed": bool(mean_long > 0.95),
    }


def compute_router_top6_jaccard(
    teacher_expert_idxs: torch.Tensor | np.ndarray,  # [N_tok, top_k]
    student_expert_idxs: torch.Tensor | np.ndarray,  # [N_tok, top_k]
) -> dict[str, float]:
    """Compute exact Top-k MoE router Jaccard overlap and drift percentage points (< 3 pp canary)."""
    t_arr = teacher_expert_idxs.detach().cpu().numpy() if isinstance(teacher_expert_idxs, torch.Tensor) else np.asarray(teacher_expert_idxs)
    s_arr = student_expert_idxs.detach().cpu().numpy() if isinstance(student_expert_idxs, torch.Tensor) else np.asarray(student_expert_idxs)
    t_2d = t_arr.reshape(-1, t_arr.shape[-1])
    s_2d = s_arr.reshape(-1, s_arr.shape[-1])
    jacc = []
    for i in range(t_2d.shape[0]):
        ts = set(int(v) for v in t_2d[i])
        ss = set(int(v) for v in s_2d[i])
        union = len(ts | ss)
        jacc.append(len(ts & ss) / float(union) if union > 0 else 1.0)
    mean_j = float(np.mean(jacc)) if jacc else 1.0
    drift_pp = (1.0 - mean_j) * 100.0
    return {
        "mean_jaccard": mean_j,
        "drift_pp": drift_pp,
        "gate_lt_3pp_passed": bool(drift_pp < 3.0),
    }


# ---------------------------------------------------------------------------
# Statistical Confidence Intervals: Paired Stratified Bootstrap, BCa, Wilson
# ---------------------------------------------------------------------------

def wilson_ci95_pct(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = successes / float(total)
    den = 1.0 + z * z / total
    ctr = (p + z * z / (2.0 * total)) / den
    rad = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / den
    return max(0.0, (ctr - rad) * 100.0), min(100.0, (ctr + rad) * 100.0)


def bca_ci95(win_means: np.ndarray, *, resamples: int = 5000, seed: int = 20261223) -> tuple[float, float]:
    arr = np.asarray(win_means, dtype=np.float64)
    n = len(arr)
    obs = float(arr.mean()) if n > 0 else 0.0
    if n < 2 or float(arr.std()) == 0.0:
        return obs, obs
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    boots = arr[idx].mean(axis=1)
    jack = (arr.sum() - arr) / float(n - 1)
    diffs = jack.mean() - jack
    denom = float((diffs**2).sum())
    accel = float((diffs**3).sum() / (6.0 * (denom**1.5))) if denom > 0.0 else 0.0
    prob_less = float((boots < obs).mean())
    norm = NormalDist()
    z0 = norm.inv_cdf(max(min(prob_less, 1.0 - 1e-9), 1e-9))
    qs = []
    for q in (0.025, 0.975):
        zq = norm.inv_cdf(q)
        den = 1.0 - accel * (z0 + zq)
        adj = norm.cdf(z0 + (z0 + zq) / den) if abs(den) >= 1e-12 else q
        qs.append(float(np.quantile(boots, min(max(adj, 0.0), 1.0))))
    return qs[0], qs[1]


def paired_bootstrap_ci95(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    domains: Sequence[str] | None = None,
    resamples: int = 10000,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for `delta = A - B` preserving domain equal-weighting when `domains` is given."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape} vs {b.shape}")
    if len(a) == 0:
        return {"mean_diff": 0.0, "ci95": [0.0, 0.0], "p_two_sided": 1.0, "resamples": resamples}

    diff = a - b
    rng = np.random.default_rng(seed)

    if domains is None:
        obs = float(diff.mean())
        if len(diff) < 2 or float(diff.std()) == 0.0:
            return {"mean_diff": obs, "ci95": [obs, obs], "p_two_sided": 1.0 if obs == 0.0 else 0.0, "resamples": resamples}
        idx = rng.integers(0, len(diff), size=(resamples, len(diff)))
        boots = diff[idx].mean(axis=1)
        lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
        p_pos = float((boots >= 0.0).mean())
        p_neg = float((boots <= 0.0).mean())
        return {
            "mean_diff": obs,
            "ci95": [lo, hi],
            "p_two_sided": min(1.0, 2.0 * min(p_pos, p_neg)),
            "resamples": int(resamples),
            "stratified_equal_domain": False,
        }

    norm_doms = [normalize_domain_name(d) for d in domains]
    if len(norm_doms) != len(diff):
        raise ValueError(f"domains length {len(norm_doms)} != values length {len(diff)}")
    by_dom: dict[str, np.ndarray] = {}
    for d in sorted(set(norm_doms)):
        by_dom[d] = np.array([diff[i] for i, dn in enumerate(norm_doms) if dn == d], dtype=np.float64)

    n_doms = len(by_dom)
    obs = float(np.mean([vals.mean() for vals in by_dom.values()]))
    boot_sum = np.zeros((resamples,), dtype=np.float64)
    per_domain_ci: dict[str, dict[str, Any]] = {}

    for d, vals in sorted(by_dom.items()):
        nd = len(vals)
        if nd == 1:
            d_boots = np.full((resamples,), float(vals[0]), dtype=np.float64)
        else:
            idx = rng.integers(0, nd, size=(resamples, nd))
            d_boots = vals[idx].mean(axis=1)
        boot_sum += d_boots
        per_domain_ci[d] = {
            "n_windows": int(nd),
            "mean_diff": float(vals.mean()),
            "ci95": [float(np.quantile(d_boots, 0.025)), float(np.quantile(d_boots, 0.975))],
        }

    boots = boot_sum / float(n_doms)
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    p_pos = float((boots >= 0.0).mean())
    p_neg = float((boots <= 0.0).mean())
    return {
        "mean_diff": obs,
        "ci95": [lo, hi],
        "p_two_sided": min(1.0, 2.0 * min(p_pos, p_neg)),
        "resamples": int(resamples),
        "n_domains": n_doms,
        "stratified_equal_domain": True,
        "per_domain": per_domain_ci,
    }


# ---------------------------------------------------------------------------
# Equal-11 / OOD-15 / 8K Position & Assistant Decomposition Aggregator
# ---------------------------------------------------------------------------

@dataclass
class WindowEvalRecord:
    """Single-window evaluation outcome with token-level KLD and optional diagnostics."""

    window_id: int
    domain: str
    kls: np.ndarray  # [N_pos] float64
    top1_hits: int
    teacher_align_hits: int
    sum_teacher_rlp: float
    sum_student_rlp: float
    assistant_mask: np.ndarray | None = None  # [N_pos] bool
    cal_13gram_fraction: float = 0.0
    dsa_recall: dict[str, float] | None = None
    router_jaccard: dict[str, float] | None = None

    @property
    def mean_kld(self) -> float:
        return float(self.kls.mean()) if len(self.kls) > 0 else 0.0


def aggregate_suite_results(
    records: Sequence[WindowEvalRecord],
    *,
    suite_name: str = "equal11_8k",
    expected_domains: Sequence[str] | None = EQUAL11_DOMAINS,
    pos_split: int = 1024,
    baseline_records: Sequence[WindowEvalRecord] | None = None,
    bootstrap_resamples: int = 5000,
    seed: int = 20261223,
    canary_shift1_kld: float | None = None,
    r0_repeat_kld: float | None = None,
) -> dict[str, Any]:
    """Aggregate window-level FP64 KLD records with strict equal-domain headline weighting & teacher PPL."""
    if not records:
        raise ValueError("Cannot aggregate empty evaluation record list")

    by_dom_wins: dict[str, list[float]] = defaultdict(list)
    win_means = []
    win_domains = []
    all_kls = []

    pos_le_kls = []
    pos_gt_kls = []
    asst_kls = []
    prompt_kls = []

    top1_total = 0
    align_total = 0
    pos_total = 0
    t_rlp_total = 0.0
    s_rlp_total = 0.0
    max_overlap = 0.0
    rows = []

    dsa_all_vals: list[float] = []
    dsa_long_vals: list[float] = []
    jacc_vals: list[float] = []

    for rec in records:
        dom = normalize_domain_name(rec.domain)
        wm = rec.mean_kld
        by_dom_wins[dom].append(wm)
        win_means.append(wm)
        win_domains.append(dom)
        all_kls.append(rec.kls)

        n_p = len(rec.kls)
        pos_total += n_p
        top1_total += int(rec.top1_hits)
        align_total += int(rec.teacher_align_hits)
        t_rlp_total += float(rec.sum_teacher_rlp)
        s_rlp_total += float(rec.sum_student_rlp)
        max_overlap = max(max_overlap, float(rec.cal_13gram_fraction))

        positions = np.arange(1, n_p + 1)
        m_le = positions <= pos_split
        m_gt = positions > pos_split
        if bool(m_le.any()):
            pos_le_kls.append(rec.kls[m_le])
        if bool(m_gt.any()):
            pos_gt_kls.append(rec.kls[m_gt])

        asst_mean = None
        prompt_mean = None
        if rec.assistant_mask is not None:
            am = np.asarray(rec.assistant_mask, dtype=bool)
            if len(am) != n_p:
                raise ValueError(f"assistant_mask len {len(am)} != n_pos {n_p} on window {rec.window_id}")
            if bool(am.any()):
                asst_kls.append(rec.kls[am])
                asst_mean = float(rec.kls[am].mean())
            if bool((~am).any()):
                prompt_kls.append(rec.kls[~am])
                prompt_mean = float(rec.kls[~am].mean())

        if rec.dsa_recall is not None:
            dsa_all_vals.append(float(rec.dsa_recall["recall_all"]))
            dsa_long_vals.append(float(rec.dsa_recall["recall_pos_gt_min"]))
        if rec.router_jaccard is not None:
            jacc_vals.append(float(rec.router_jaccard["mean_jaccard"]))

        rows.append(
            {
                "window_id": rec.window_id,
                "domain": dom,
                "n_pos": n_p,
                "mean_kld": wm,
                "median_kld": float(np.median(rec.kls)),
                "p90_kld": float(np.quantile(rec.kls, 0.90)),
                "top1_pct": 100.0 * rec.top1_hits / max(1, n_p),
                "teacher_ppl": math.exp(min(max(-rec.sum_teacher_rlp / max(1, n_p), -700.0), 700.0)),
                "pos_le_1024_kld": float(rec.kls[m_le].mean()) if bool(m_le.any()) else None,
                "pos_gt_1024_kld": float(rec.kls[m_gt].mean()) if bool(m_gt.any()) else None,
                "assistant_only_kld": asst_mean,
                "prompt_only_kld": prompt_mean,
            }
        )

    by_domain_mean = {d: float(np.mean(vs)) for d, vs in sorted(by_dom_wins.items())}
    by_domain_counts = {d: len(vs) for d, vs in sorted(by_dom_wins.items())}

    equal_domain_present = float(np.mean(list(by_domain_mean.values())))
    missing_expected: list[str] = []
    if expected_domains is not None:
        exp_norm = [normalize_domain_name(d) for d in expected_domains]
        missing_expected = [d for d in exp_norm if d not in by_domain_mean]
        equal_expected_complete = len(missing_expected) == 0
        equal_expected_kld = (
            float(np.mean([by_domain_mean[d] for d in exp_norm])) if equal_expected_complete else None
        )
    else:
        equal_expected_complete = True
        equal_expected_kld = equal_domain_present

    wm_arr = np.array(win_means, dtype=np.float64)
    flat_kls = np.concatenate(all_kls)
    ci_lo, ci_hi = bca_ci95(wm_arr, resamples=bootstrap_resamples, seed=seed)
    w_lo, w_hi = wilson_ci95_pct(top1_total, pos_total)

    denom_pos = float(max(1, pos_total))
    teacher_mean_nll = -t_rlp_total / denom_pos
    student_mean_nll = -s_rlp_total / denom_pos
    teacher_mean_ppl = math.exp(min(max(teacher_mean_nll, -700.0), 700.0))
    student_mean_ppl = math.exp(min(max(student_mean_nll, -700.0), 700.0))
    ppl_ratio = math.exp(min(max((t_rlp_total - s_rlp_total) / denom_pos, -700.0), 700.0))
    align_rate = align_total / denom_pos

    flat_le = np.concatenate(pos_le_kls) if pos_le_kls else np.array([], dtype=np.float64)
    flat_gt = np.concatenate(pos_gt_kls) if pos_gt_kls else np.array([], dtype=np.float64)
    total_kl_mass = float(flat_kls.sum())
    gt_kl_mass_share = float(flat_gt.sum() / total_kl_mass) if (total_kl_mass > 0.0 and len(flat_gt) > 0) else 0.0

    position_decomp = {
        "split_pos": int(pos_split),
        "pos_le_count": int(len(flat_le)),
        "pos_gt_count": int(len(flat_gt)),
        "pos_le_mean_kld": float(flat_le.mean()) if len(flat_le) > 0 else None,
        "pos_gt_mean_kld": float(flat_gt.mean()) if len(flat_gt) > 0 else None,
        "pos_gt_kl_mass_fraction": gt_kl_mass_share,
    }
    role_decomp = {
        "assistant_count": int(sum(len(a) for a in asst_kls)),
        "prompt_count": int(sum(len(p) for p in prompt_kls)),
        "assistant_only_mean_kld": float(np.concatenate(asst_kls).mean()) if asst_kls else None,
        "prompt_only_mean_kld": float(np.concatenate(prompt_kls).mean()) if prompt_kls else None,
    }

    if baseline_records is not None:
        base_means = np.array([r.mean_kld for r in baseline_records], dtype=np.float64)
        paired_ci = paired_bootstrap_ci95(
            wm_arr, base_means, domains=win_domains, resamples=bootstrap_resamples, seed=seed
        )
    else:
        paired_ci = paired_bootstrap_ci95(
            wm_arr, np.zeros_like(wm_arr), domains=win_domains, resamples=bootstrap_resamples, seed=seed
        )

    r0_first = float(records[0].mean_kld)
    r0_diff = abs(r0_repeat_kld - r0_first) if r0_repeat_kld is not None else None

    return {
        "suite": suite_name,
        "windows": len(records),
        "positions": int(pos_total),
        "equal_domain_mean_kld": equal_domain_present,
        "equal_expected_complete": equal_expected_complete,
        "equal_expected_mean_kld": equal_expected_kld,
        "missing_expected_domains": missing_expected,
        "unweighted_window_mean_kld": float(wm_arr.mean()),
        "unweighted_bca_ci95": [ci_lo, ci_hi],
        "paired_bootstrap_ci95": paired_ci,
        "median_kld": float(np.median(flat_kls)),
        "p90_kld": float(np.quantile(flat_kls, 0.90)),
        "p99_kld": float(np.quantile(flat_kls, 0.99)),
        "p99_9_kld": float(np.quantile(flat_kls, 0.999)),
        "max_kld": float(flat_kls.max()),
        "top1_agreement_pct": 100.0 * top1_total / denom_pos,
        "top1_wilson95_pct": [w_lo, w_hi],
        "perplexity_ratio": ppl_ratio,
        "teacher_mean_ppl": teacher_mean_ppl,
        "student_mean_ppl": student_mean_ppl,
        "teacher_mean_nll": teacher_mean_nll,
        "student_mean_nll": student_mean_nll,
        "by_domain_mean_kld": by_domain_mean,
        "by_domain_window_counts": by_domain_counts,
        "secondary_diagnostics": {
            "position_decomposition": position_decomp,
            "role_decomposition": role_decomp,
            "dsa_indexer_recall_all": float(np.mean(dsa_all_vals)) if dsa_all_vals else None,
            "dsa_indexer_recall_pos_gt_1024": float(np.mean(dsa_long_vals)) if dsa_long_vals else None,
            "dsa_recall_gate_gt_095_passed": bool(np.mean(dsa_long_vals) > 0.95) if dsa_long_vals else None,
            "router_top6_mean_jaccard": float(np.mean(jacc_vals)) if jacc_vals else None,
            "router_top6_drift_pp": float((1.0 - np.mean(jacc_vals)) * 100.0) if jacc_vals else None,
        },
        "checks": {
            "one_window_per_forward": True,
            "max_cal_13gram_overlap": max_overlap,
            "overlap_gate_strict_passed": max_overlap <= OVERLAP_GATE_STRICT,
            "overlap_gate_sealed_passed": max_overlap <= OVERLAP_GATE_SEALED,
            "realized_alignment_rate": align_rate,
            "canary_shift1_kld": canary_shift1_kld,
            "canary_passed": (canary_shift1_kld > 5.0) if canary_shift1_kld is not None else None,
            "r0_first_kld": r0_first,
            "r0_repeat_kld": r0_repeat_kld,
            "r0_repeat_abs_diff": r0_diff,
            "r0_repeat_passed": (r0_diff < 1e-6) if r0_diff is not None else None,
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Student v3 Layer Loader Helper (Supports EP-Local Subset Decoding)
# ---------------------------------------------------------------------------

_QAD_PARAM_TO_DENSE_KEY: dict[str, str] = {
    "qad.param.attn_norm.weight": "attn_norm",
    "qad.param.ffn_norm.weight": "ffn_norm",
    "qad.param.attn.q_norm.weight": "attn.q_norm",
    "qad.param.attn.kv_norm.weight": "attn.kv_norm",
    "qad.param.attn.attn_sink": "attn.attn_sink",
    "qad.param.attn.wq_a.weight": "attn.wq_a",
    "qad.param.hc_attn_fn": "hc_attn_fn",
    "qad.param.hc_attn_base": "hc_attn_base",
    "qad.param.hc_attn_scale": "hc_attn_scale",
    "qad.param.hc_ffn_fn": "hc_ffn_fn",
    "qad.param.hc_ffn_base": "hc_ffn_base",
    "qad.param.hc_ffn_scale": "hc_ffn_scale",
    "qad.param.ffn.gate.weight": "router.weight",
    "qad.param.ffn.gate.bias": "router.bias",
    "qad.param.attn.indexer.wq_b.weight": "attn.indexer.wq_b",
    "qad.param.attn.indexer.weights_proj.weight": "attn.indexer.weights_proj",
    "qad.param.attn.indexer.wk.weight": "attn.indexer.wk",
    "qad.param.attn.indexer.k_norm.weight": "attn.indexer.k_norm",
    "qad.param.engram.wkv.weight": "engram.wkv",
    "qad.param.engram.q_weight": "engram.q_weight",
    "qad.param.engram.k_weight": "engram.k_weight",
}


def _apply_v3_qad_overrides(
    dense_w: dict[str, torch.Tensor],
    v3_dir: Path,
    layer_id: int,
    *,
    tp_size: int,
    dense_s0_map: Mapping[str, torch.Tensor] | None,
    device: torch.device,
) -> bool:
    """Apply optional post-QAD `qad.dense.*` and `qad.param.*` tensors from rank-0 v3 safetensors.

    No-op on Step 3 PTQ checkpoints (which contain no `qad.*` keys), preserving exact zero-floor
    parity. On Step 4/5/6 post-QAD checkpoints, reconstructs exact `[1, 32]` MXFP8 trained dense
    weights multiplied by `s0_dense_fp16` and applies trained norms, mHC, sinks, `wq_a`, routers,
    DSA indexer, and Engram projection overrides.
    """
    r0_path = v3_dir / "trellismx_v2" / f"tp{tp_size}" / f"layer-{layer_id:03d}-rank-0.safetensors"
    if not r0_path.is_file():
        return False
    with safe_open(str(r0_path), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        if not any(k.startswith("qad.") for k in keys):
            return False

        for dname in (
            "attn.wq_b",
            "attn.wkv",
            "attn.wo_a",
            "attn.wo_b",
            "ffn.shared_experts.w1",
            "ffn.shared_experts.w3",
            "ffn.shared_experts.w2",
        ):
            wk = f"qad.dense.{dname}.weight_fp8"
            sk = f"qad.dense.{dname}.scale_e8m0"
            if dname in dense_w and wk in keys and sk in keys:
                dst = dense_w[dname]
                w_fp8 = sf.get_tensor(wk).to(device=device)
                s_u8 = sf.get_tensor(sk).to(device=device)
                deq = dequantize_mxfp8(w_fp8, s_u8, block_shape=(1, 32), out_dtype=torch.float32)
                if dense_s0_map is not None and dname in dense_s0_map:
                    s0 = dense_s0_map[dname].to(device=device, dtype=torch.float32).reshape(-1)
                    if s0.shape[0] == deq.shape[0] and not bool((s0 == 1.0).all()):
                        deq = deq * s0.unsqueeze(1)
                if deq.numel() == dst.numel():
                    dense_w[dname] = deq.reshape_as(dst).to(dtype=dst.dtype).contiguous()

        for qk, canon_k in _QAD_PARAM_TO_DENSE_KEY.items():
            if qk in keys and canon_k in dense_w:
                dst = dense_w[canon_k]
                src = sf.get_tensor(qk).to(device=device)
                if src.numel() == dst.numel():
                    dense_w[canon_k] = src.reshape_as(dst).to(dtype=dst.dtype).contiguous()
    return True


def _load_v3_final_norm_override(
    v3_dir: Path | None,
    last_layer_id: int,
    *,
    tp_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Load optional QAD-trained `qad.param.final_norm.weight` from the final layer's rank-0 v3 file."""
    if v3_dir is None:
        return None
    r0_path = v3_dir / "trellismx_v2" / f"tp{tp_size}" / f"layer-{last_layer_id:03d}-rank-0.safetensors"
    if not r0_path.is_file():
        return None
    with safe_open(str(r0_path), framework="pt", device="cpu") as sf:
        if "qad.param.final_norm.weight" in set(sf.keys()):
            return sf.get_tensor("qad.param.final_norm.weight").to(device=device, dtype=torch.float32).contiguous()
    return None


def _load_v3_student_layer_ep(
    v3_dir: Path,
    layer_id: int,
    *,
    tp_size: int,
    expert_ids: Sequence[int],
    device: torch.device,
    out_dtype: torch.dtype,
) -> tuple[dict[int, dict[str, torch.Tensor]], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Load and reassemble TP ranks for a rank's EP-local subset of v3 experts, sidecar, and s0_dense."""
    g_parts, u_parts, d_parts, sc_u_parts, sc_v_parts = [], [], [], [], []
    dense_s0_map: dict[str, torch.Tensor] = {}
    for r in range(tp_size):
        p = v3_dir / "trellismx_v2" / f"tp{tp_size}" / f"layer-{layer_id:03d}-rank-{r}.safetensors"
        dec = load_v3_layer_experts_dequant(p, device=device, expert_ids=expert_ids, out_dtype=out_dtype)
        g_parts.append(dec["gate"])
        u_parts.append(dec["up"])
        d_parts.append(dec["down"])
        sc_u_parts.append(dec["sidecar_u_bf16"])
        sc_v_parts.append(dec["sidecar_v_bf16"])
        if r == 0:
            dense_s0_map = dec["dense_s0_fp16"]

    w_g = torch.cat(g_parts, dim=1)
    w_u = torch.cat(u_parts, dim=1)
    w_d = torch.cat(d_parts, dim=2)
    sc_u = torch.cat(sc_u_parts, dim=1)
    sc_v = torch.cat(sc_v_parts, dim=1)

    local_map: dict[int, dict[str, torch.Tensor]] = {}
    for slot, eid in enumerate(expert_ids):
        local_map[int(eid)] = {"gate": w_g[slot], "up": w_u[slot], "down": w_d[slot]}
    return local_map, sc_u, sc_v, dense_s0_map


# ---------------------------------------------------------------------------
# Matched-Engine Window-by-Window Forward Engine (Backward-Compatible API)
# ---------------------------------------------------------------------------

class MatchedDS41StreamingEngine:
    """Layer-streaming PyTorch forward engine ensuring exact 0.00000 zero-floor parity.

    Executes the exact DS41-1214 architecture (`mHC + Engram + MLA + Compressor + two-level DSA
    Indexer + chunked online-softmax sparse attention + MoE`) when present in the checkpoint, and
    gracefully falls back to residual-FFN mode for synthetic unit-test checkpoints lacking `mHC`/`wo_a`.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        v3_dir: str | Path | None = None,
        layer_ids: Sequence[int] | None = None,
        device: torch.device | str = "cpu",
        tp_size: int = 2,
        vocab_pg: dist.ProcessGroup | None = None,
    ) -> None:
        self.loader = DS41ShardLoader(model_dir)
        self.schema = self.loader.schema
        self.v3_dir = Path(v3_dir) if v3_dir is not None else None
        self.layer_ids = list(range(self.schema.num_layers)) if layer_ids is None else [int(l) for l in layer_ids]
        self.device = torch.device(device)
        self.tp_size = int(tp_size)
        self.vocab_pg = vocab_pg
        self.mat_dtype = torch.bfloat16 if (self.device.type == "cuda" or self.schema.num_experts >= 32) else torch.float32

        top = self.loader.load_embeddings_and_head(device=self.device)
        self.embed = top["embed"].to(self.mat_dtype)
        self.final_norm = top.get("norm")
        if self.final_norm is not None:
            self.final_norm = self.final_norm.to(torch.float32)
        if self.v3_dir is not None and self.layer_ids:
            qad_fn = _load_v3_final_norm_override(
                self.v3_dir, self.layer_ids[-1], tp_size=self.tp_size, device=self.device
            )
            if qad_fn is not None and (self.final_norm is None or qad_fn.shape == self.final_norm.shape):
                self.final_norm = qad_fn

        head_full = top["head"].to(torch.float32)
        if vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
            r = dist.get_rank(vocab_pg)
            ws = dist.get_world_size(vocab_pg)
            v_chunk = head_full.shape[0] // ws
            self.head_shard = head_full[r * v_chunk : (r + 1) * v_chunk].contiguous()
        else:
            self.head_shard = head_full

        engram_layout = EngramLayout.from_schema(self.schema) if self.schema.has_full_ds41_arch else None
        self.engram_hasher = (
            DS41NgramHasher(self.loader.ckpt_dir, self.schema, engram_layout) if engram_layout is not None else None
        )

    @torch.no_grad()
    def forward_window(
        self,
        input_ids: torch.Tensor,  # [Seq] int64
        *,
        collect_router_indices: bool = False,
        collect_dsa_topk: int = 0,
    ) -> dict[str, Any]:
        """Run one window (`batch=1`, `start_pos=0`) layer-by-layer and return sharded FP32 logits."""
        ids_1d = input_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        ids_2d = ids_1d.unsqueeze(0)
        seq_len = int(ids_1d.shape[0])

        h_emb = F.embedding(ids_2d, self.embed)  # [1, S, H]
        if self.schema.has_full_ds41_arch:
            h = h_emb.unsqueeze(2).repeat(1, 1, self.schema.hc_mult, 1)
            pre_mix: torch.Tensor | None = make_identity_pre_mix(1, seq_len, self.schema.hc_mult, self.device)
        else:
            h = h_emb
            pre_mix = None

        engram_hashes = self.engram_hasher.compute_hashes(ids_2d) if self.engram_hasher is not None else None
        shared_state = SharedAttnState()

        use_ep = self.vocab_pg is not None and dist.is_initialized() and dist.get_world_size(self.vocab_pg) > 1
        ep_rank = dist.get_rank(self.vocab_pg) if use_ep else 0
        ep_world = dist.get_world_size(self.vocab_pg) if use_ep else 1
        my_eids = [e for e in range(self.schema.num_experts) if e % ep_world == ep_rank]

        router_idxs: dict[int, torch.Tensor] = {}
        dsa_topks: dict[int, torch.Tensor] = {}

        for lid in self.layer_ids:
            sc_u: torch.Tensor | None = None
            sc_v: torch.Tensor | None = None
            dense_s0: dict[str, torch.Tensor] | None = None
            if self.v3_dir is None:
                local_exps = self.loader.load_layer_routed_experts_packed_mxfp4(lid, expert_ids=my_eids, device=self.device)
                exps_packed = True
            else:
                local_exps, sc_u, sc_v, dense_s0 = _load_v3_student_layer_ep(
                    self.v3_dir,
                    lid,
                    tp_size=self.tp_size,
                    expert_ids=my_eids,
                    device=self.device,
                    out_dtype=self.mat_dtype,
                )
                exps_packed = False

            dense_w = self.loader.load_layer_full_dense(
                lid, device=self.device, out_dtype=self.mat_dtype, dense_s0_overrides=dense_s0
            )
            if self.v3_dir is not None:
                _apply_v3_qad_overrides(
                    dense_w,
                    self.v3_dir,
                    lid,
                    tp_size=self.tp_size,
                    dense_s0_map=dense_s0,
                    device=self.device,
                )

            eng_h_layer = None
            if engram_hashes is not None and self.engram_hasher is not None and lid in self.engram_hasher.layout.layer_ids:
                l_idx = self.engram_hasher.layout.layer_ids.index(lid)
                eng_h_layer = engram_hashes[:, :, l_idx, :]

            # Synthetic fallback proxy DSA scoring when checkpoint lacks full DS41 Indexer tensors.
            if collect_dsa_topk > 0 and (not self.schema.has_full_ds41_arch) and "attn.wq_a" in dense_w:
                h_2d = h.squeeze(0)
                if "attn_norm" in dense_w:
                    nw = dense_w["attn_norm"].float()
                    x_a = h_2d.float() * torch.rsqrt(h_2d.float().square().mean(dim=-1, keepdim=True) + self.schema.norm_eps) * nw
                else:
                    x_a = h_2d.float()
                q_lat = F.linear(x_a, dense_w["attn.wq_a"].float())
                k_lat = F.linear(x_a, dense_w["attn.wkv"].float()) if "attn.wkv" in dense_w else q_lat
                d_min = min(q_lat.shape[-1], k_lat.shape[-1])
                scores = torch.matmul(q_lat[:, :d_min], k_lat[:, :d_min].t()) * (d_min**-0.5)
                causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=self.device), diagonal=1)
                scores = scores.masked_fill(causal, -float("inf"))
                k_eff = min(int(collect_dsa_topk), seq_len)
                dsa_topks[lid] = scores.topk(k_eff, dim=-1).indices.cpu()

            ctx = _call_run_ds41_layer_pre_ffn(
                h,
                pre_mix,
                lid,
                dense_w,
                shared_state,
                self.schema,
                loader=self.loader,
                engram_hash_ids_layer=eng_h_layer,
                ep_group=self.vocab_pg if use_ep else None,
            )
            if collect_dsa_topk > 0 and ctx.compress_idxs is not None and ctx.compress_idxs.numel() > 0:
                dsa_topks[lid] = ctx.compress_idxs.squeeze(0).cpu()

            y_moe, r_indices = run_ds41_moe_ep(
                ctx.x_ffn,
                dense_w,
                local_exps,
                self.schema,
                experts_are_packed=exps_packed,
                ep_group=self.vocab_pg if use_ep else None,
                sidecar_u_bf16=sc_u,
                sidecar_v_bf16=sc_v,
                compute_dtype=self.mat_dtype,
            )
            if collect_router_indices:
                router_idxs[lid] = r_indices.cpu()

            h, pre_mix = run_ds41_layer_post_ffn(y_moe, ctx, self.schema)
            del local_exps, dense_w, sc_u, sc_v

        logits = run_ds41_final_head(h, pre_mix, self.final_norm, self.head_shard, self.schema).squeeze(0)
        return {
            "logits": logits,
            "router_indices": router_idxs,
            "dsa_topk": dsa_topks,
        }


@torch.no_grad()
def evaluate_matched_suite(
    teacher_engine: MatchedDS41StreamingEngine,
    student_engine: MatchedDS41StreamingEngine,
    windows: Sequence[Mapping[str, Any]],
    *,
    suite_name: str = "equal11_8k",
    expected_domains: Sequence[str] | None = EQUAL11_DOMAINS,
    pos_split: int = 1024,
    vocab_limit: int | None = None,
    collect_dsa_topk: int = 0,
    collect_router_jaccard: bool = True,
    run_shift_canary: bool = True,
    run_r0_repeat: bool = True,
    baseline_records: Sequence[WindowEvalRecord] | None = None,
    bootstrap_resamples: int = 5000,
    seed: int = 20261223,
) -> tuple[dict[str, Any], list[WindowEvalRecord]]:
    """Run matched-engine zero-floor KLD evaluation over a list of window dicts (window-outer API)."""
    pg = student_engine.vocab_pg
    records: list[WindowEvalRecord] = []
    canary_kld: float | None = None
    r0_repeat_kld: float | None = None

    for wid, w in enumerate(windows):
        ids = torch.as_tensor(w["input_ids"], dtype=torch.long).reshape(-1)
        t_out = teacher_engine.forward_window(
            ids, collect_router_indices=collect_router_jaccard, collect_dsa_topk=collect_dsa_topk
        )
        s_out = student_engine.forward_window(
            ids, collect_router_indices=collect_router_jaccard, collect_dsa_topk=collect_dsa_topk
        )
        t_logits = t_out["logits"][:-1]
        s_logits = s_out["logits"][:-1]
        realized = ids[1:]

        sc = score_window_kld_fp64(s_logits, t_logits, realized, pg=pg, vocab_limit=vocab_limit)
        if wid == 0 and run_shift_canary and t_logits.shape[0] > 2:
            c_sc = score_window_kld_fp64(s_logits[:-1], t_logits[1:], realized[1:], pg=pg, vocab_limit=vocab_limit)
            canary_kld = float(c_sc["kls"].mean())

        asst_mask = None
        if "assistant_mask" in w and w["assistant_mask"] is not None:
            am = np.asarray(w["assistant_mask"], dtype=bool).reshape(-1)
            asst_mask = am[:-1] if len(am) == len(ids) else am

        dsa_rec = None
        if collect_dsa_topk > 0 and t_out["dsa_topk"]:
            per_l = [
                compute_dsa_indexer_recall(t_out["dsa_topk"][lid], s_out["dsa_topk"][lid], min_pos=min(pos_split, len(ids) // 2))
                for lid in sorted(t_out["dsa_topk"])
            ]
            dsa_rec = {
                "recall_all": float(np.mean([x["recall_all"] for x in per_l])),
                "recall_pos_gt_min": float(np.mean([x["recall_pos_gt_min"] for x in per_l])),
            }

        router_j = None
        if collect_router_jaccard and t_out["router_indices"]:
            per_j = [
                compute_router_top6_jaccard(t_out["router_indices"][lid], s_out["router_indices"][lid])
                for lid in sorted(t_out["router_indices"])
            ]
            mean_j = float(np.mean([x["mean_jaccard"] for x in per_j]))
            router_j = {"mean_jaccard": mean_j, "drift_pp": (1.0 - mean_j) * 100.0}

        records.append(
            WindowEvalRecord(
                window_id=wid,
                domain=str(w["domain"]),
                kls=sc["kls"],
                top1_hits=sc["top1_hits"],
                teacher_align_hits=sc["teacher_align_hits"],
                sum_teacher_rlp=sc["sum_teacher_rlp"],
                sum_student_rlp=sc["sum_student_rlp"],
                assistant_mask=asst_mask,
                cal_13gram_fraction=float(w.get("cal_13gram_fraction", 0.0)),
                dsa_recall=dsa_rec,
                router_jaccard=router_j,
            )
        )

    if run_r0_repeat and windows:
        ids0 = torch.as_tensor(windows[0]["input_ids"], dtype=torch.long).reshape(-1)
        t0 = teacher_engine.forward_window(ids0)["logits"][:-1]
        s0 = student_engine.forward_window(ids0)["logits"][:-1]
        sc0 = score_window_kld_fp64(s0, t0, ids0[1:], pg=pg, vocab_limit=vocab_limit)
        r0_repeat_kld = float(sc0["kls"].mean())

    summary = aggregate_suite_results(
        records,
        suite_name=suite_name,
        expected_domains=expected_domains,
        pos_split=pos_split,
        baseline_records=baseline_records,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        canary_shift1_kld=canary_kld,
        r0_repeat_kld=r0_repeat_kld,
    )
    return summary, records


# ---------------------------------------------------------------------------
# Layer-Outer / Window-Inner EP=8 Streaming Evaluator (< 10 GiB/GPU VRAM)
# ---------------------------------------------------------------------------

def _call_run_ds41_layer_pre_ffn(
    h: torch.Tensor,
    pre_mix: torch.Tensor | None,
    layer_id: int,
    dense_weights: Mapping[str, torch.Tensor],
    shared_state: SharedAttnState,
    schema: Any,
    *,
    loader: DS41ShardLoader | None = None,
    engram_hash_ids_layer: torch.Tensor | None = None,
    ep_group: dist.ProcessGroup | None = None,
) -> Any:
    """Invoke `run_ds41_layer_pre_ffn`, forwarding `ep_group` when accepted by its signature."""
    kwargs: dict[str, Any] = {
        "loader": loader,
        "engram_hash_ids_layer": engram_hash_ids_layer,
    }
    if "ep_group" in inspect.signature(run_ds41_layer_pre_ffn).parameters:
        kwargs["ep_group"] = ep_group
    return run_ds41_layer_pre_ffn(h, pre_mix, layer_id, dense_weights, shared_state, schema, **kwargs)


def _move_shared_attn_state_sync(
    state: SharedAttnState,
    device: torch.device | str,
) -> SharedAttnState:
    """Transfer `SharedAttnState` tensors synchronously without unpinned async DMA."""
    dev = torch.device(device)
    return SharedAttnState(
        compress_kv=state.compress_kv.to(device=dev).contiguous() if state.compress_kv is not None else None,
        index_k=state.index_k.to(device=dev).contiguous() if state.index_k is not None else None,
        topk_idxs=state.topk_idxs.to(device=dev).contiguous() if state.topk_idxs is not None else None,
        candidate_blocks=(
            state.candidate_blocks.to(device=dev).contiguous() if state.candidate_blocks is not None else None
        ),
        candidate_block_size=state.candidate_block_size,
    )


def _bcast_window_tensor(
    cpu_store: list[torch.Tensor] | None,
    w_idx: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    pg: dist.ProcessGroup | None,
    rank: int,
) -> torch.Tensor:
    """Synchronously transfer one window's hidden state from rank 0 CPU store to all ranks on `device`."""
    if pg is None:
        assert cpu_store is not None
        return cpu_store[w_idx].to(device=device, dtype=dtype).contiguous()
    if rank == 0:
        assert cpu_store is not None
        buf = cpu_store[w_idx].to(device=device, dtype=dtype).contiguous()
    else:
        buf = torch.empty(shape, dtype=dtype, device=device)
    dist.broadcast(buf, src=0, group=pg)
    return buf


@torch.no_grad()
def evaluate_matched_suite_streaming(
    model_dir: str | Path,
    windows: Sequence[Mapping[str, Any]],
    *,
    v3_dir: str | Path | None = None,
    layer_ids: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
    tp_size: int = 2,
    pg: dist.ProcessGroup | None = None,
    suite_name: str = "equal11_8k",
    expected_domains: Sequence[str] | None = EQUAL11_DOMAINS,
    pos_split: int = 1024,
    vocab_limit: int | None = None,
    collect_dsa_topk: int = 0,
    collect_router_jaccard: bool = True,
    run_shift_canary: bool = True,
    run_r0_repeat: bool = True,
    baseline_records: Sequence[WindowEvalRecord] | None = None,
    bootstrap_resamples: int = 5000,
    seed: int = 20261223,
) -> tuple[dict[str, Any], list[WindowEvalRecord]]:
    """Layer-outer / window-inner EP=8 matched-engine zero-floor KLD evaluator.

    Loads each layer ONCE across all evaluation windows (plus R0 repeat window), sharding routed
    experts across EP ranks (48 packed MXFP4 experts = ~0.85 GiB for teacher; 48 decoded NPK2
    experts = ~3.4 GiB for student) and storing compact `[1, Seq, hc_mult, H]` BF16 hidden states
    on rank 0 CPU only (eliminating 8x host RAM duplication).
    """
    t0_all = time.time()
    dev = torch.device(device)
    use_pg = pg is not None and dist.is_initialized() and dist.get_world_size(pg) > 1
    rank = dist.get_rank(pg) if use_pg else 0
    world_size = dist.get_world_size(pg) if use_pg else 1

    loader = DS41ShardLoader(model_dir)
    schema = loader.schema
    lids = list(range(schema.num_layers)) if layer_ids is None else [int(l) for l in layer_ids]
    v3_path = Path(v3_dir) if v3_dir is not None and str(v3_dir) else None
    mat_dt = torch.bfloat16 if (dev.type == "cuda" or schema.num_experts >= 32) else torch.float32
    store_dt = torch.bfloat16 if (dev.type == "cuda" or schema.num_experts >= 32) else torch.float32

    n_real = len(windows)
    if n_real == 0:
        raise ValueError("Cannot evaluate empty windows list")
    eval_ids: list[torch.Tensor] = [torch.as_tensor(w["input_ids"], dtype=torch.long).reshape(-1) for w in windows]
    if run_r0_repeat:
        eval_ids.append(eval_ids[0].clone())
    n_total = len(eval_ids)
    seq_lens = [int(ids.shape[0]) for ids in eval_ids]

    # Precompute Engram hashes per window on CPU (if full arch has Engram layers).
    engram_layout = EngramLayout.from_schema(schema) if schema.has_full_ds41_arch else None
    engram_hasher = DS41NgramHasher(loader.ckpt_dir, schema, engram_layout) if engram_layout is not None else None

    # Initialize teacher & student BF16 hidden states on rank 0 CPU ONLY.
    h_t_cpu: list[torch.Tensor] | None = [] if rank == 0 else None
    h_s_cpu: list[torch.Tensor] | None = [] if rank == 0 else None
    pm_t_cpu: list[torch.Tensor] | None = ([] if schema.has_full_ds41_arch else None) if rank == 0 else None
    pm_s_cpu: list[torch.Tensor] | None = ([] if schema.has_full_ds41_arch else None) if rank == 0 else None

    if rank == 0:
        assert h_t_cpu is not None and h_s_cpu is not None
        emb = loader.load_embeddings_and_head(device="cpu")["embed"].to(store_dt)
        for ids in eval_ids:
            e = F.embedding(ids.unsqueeze(0), emb)  # [1, S, H]
            if schema.has_full_ds41_arch:
                assert pm_t_cpu is not None and pm_s_cpu is not None
                h0 = e.unsqueeze(2).repeat(1, 1, schema.hc_mult, 1).contiguous()
                pm0 = make_identity_pre_mix(1, int(ids.shape[0]), schema.hc_mult, torch.device("cpu"))
                h_t_cpu.append(h0)
                h_s_cpu.append(h0.clone())
                pm_t_cpu.append(pm0)
                pm_s_cpu.append(pm0.clone())
            else:
                h_t_cpu.append(e.contiguous())
                h_s_cpu.append(e.clone())
        del emb
    if use_pg:
        dist.barrier(group=pg)

    states_t_cpu: list[SharedAttnState] = [SharedAttnState() for _ in range(n_total)]
    states_s_cpu: list[SharedAttnState] = [SharedAttnState() for _ in range(n_total)]

    my_eids = [e for e in range(schema.num_experts) if e % world_size == rank]

    # Per-window running accumulators for Router Jaccard and DSA Indexer Recall (tiny CPU footprint).
    jacc_sum = [0.0] * n_real
    jacc_cnt = [0] * n_real
    dsa_all_sum = [0.0] * n_real
    dsa_long_sum = [0.0] * n_real
    dsa_cnt = [0] * n_real

    for idx_l, lid in enumerate(lids):
        t_l0 = time.time()
        # --- 1. Teacher pass across all windows for layer `lid` ---
        t_dense = loader.load_layer_full_dense(lid, device=dev, out_dtype=mat_dt)
        t_experts_packed = loader.load_layer_routed_experts_packed_mxfp4(lid, expert_ids=my_eids, device=dev)

        r_idx_t_layer: list[torch.Tensor | None] = [None] * n_real
        dsa_t_layer: list[torch.Tensor | None] = [None] * n_real

        eng_layer_idx = (
            engram_hasher.layout.layer_ids.index(lid)
            if (engram_hasher is not None and lid in engram_hasher.layout.layer_ids)
            else -1
        )

        for w_idx in range(n_total):
            s_len = seq_lens[w_idx]
            h_shape = (1, s_len, schema.hc_mult, schema.hidden_size) if schema.has_full_ds41_arch else (1, s_len, schema.hidden_size)
            # Complete local CPU<->GPU prep BEFORE collective broadcast so no rank stalls mid-collective.
            st_dev = _move_shared_attn_state_sync(states_t_cpu[w_idx], dev)
            eng_h = (
                engram_hasher.compute_hashes(eval_ids[w_idx].unsqueeze(0))[:, :, eng_layer_idx, :]
                if (eng_layer_idx >= 0 and engram_hasher is not None)
                else None
            )
            h_w = _bcast_window_tensor(h_t_cpu, w_idx, h_shape, mat_dt, dev, pg if use_pg else None, rank)
            pm_w = (
                _bcast_window_tensor(pm_t_cpu, w_idx, (1, s_len, schema.hc_mult), torch.float32, dev, pg if use_pg else None, rank)
                if schema.has_full_ds41_arch
                else None
            )

            # Proxy DSA score on tiny synthetic checkpoints lacking Indexer tensors.
            if w_idx < n_real and collect_dsa_topk > 0 and (not schema.has_full_ds41_arch) and "attn.wq_a" in t_dense:
                h_2d = h_w.squeeze(0).float()
                if "attn_norm" in t_dense:
                    h_2d = h_2d * torch.rsqrt(h_2d.square().mean(dim=-1, keepdim=True) + schema.norm_eps) * t_dense["attn_norm"].float()
                q_lat = F.linear(h_2d, t_dense["attn.wq_a"].float())
                k_lat = F.linear(h_2d, t_dense["attn.wkv"].float()) if "attn.wkv" in t_dense else q_lat
                d_min = min(q_lat.shape[-1], k_lat.shape[-1])
                sc_m = torch.matmul(q_lat[:, :d_min], k_lat[:, :d_min].t()) * (d_min**-0.5)
                sc_m.masked_fill_(torch.triu(torch.ones((s_len, s_len), dtype=torch.bool, device=dev), diagonal=1), -float("inf"))
                dsa_t_layer[w_idx] = sc_m.topk(min(int(collect_dsa_topk), s_len), dim=-1).indices.cpu()

            ctx = _call_run_ds41_layer_pre_ffn(
                h_w,
                pm_w,
                lid,
                t_dense,
                st_dev,
                schema,
                loader=loader,
                engram_hash_ids_layer=eng_h,
                ep_group=pg if use_pg else None,
            )
            if w_idx < n_real and collect_dsa_topk > 0 and ctx.compress_idxs is not None and ctx.compress_idxs.numel() > 0:
                dsa_t_layer[w_idx] = ctx.compress_idxs.squeeze(0).cpu()

            y_moe, r_idx = run_ds41_moe_ep(
                ctx.x_ffn,
                t_dense,
                t_experts_packed,
                schema,
                experts_are_packed=True,
                ep_group=pg if use_pg else None,
                compute_dtype=mat_dt,
            )
            if w_idx < n_real and collect_router_jaccard and rank == 0:
                r_idx_t_layer[w_idx] = r_idx.to(torch.int16).cpu()

            h_next, pm_next = run_ds41_layer_post_ffn(y_moe, ctx, schema)
            states_t_cpu[w_idx] = _move_shared_attn_state_sync(st_dev, "cpu")
            if rank == 0:
                assert h_t_cpu is not None
                h_t_cpu[w_idx] = h_next.to(device="cpu", dtype=store_dt).contiguous()
                if pm_t_cpu is not None and pm_next is not None:
                    pm_t_cpu[w_idx] = pm_next.to(device="cpu", dtype=torch.float32).contiguous()

        # --- 2. Student pass across all windows for layer `lid` ---
        if v3_path is None:
            # Identity zero-floor check: reuse exact loaded teacher weights on independent h_s stream!
            s_dense = t_dense
            s_experts: dict[int, dict[str, Any]] = t_experts_packed
            s_packed = True
            sc_u, sc_v = None, None
        else:
            del t_experts_packed, t_dense
            if use_pg:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                dist.barrier(group=pg)
            s_experts, sc_u, sc_v, dense_s0 = _load_v3_student_layer_ep(
                v3_path,
                lid,
                tp_size=tp_size,
                expert_ids=my_eids,
                device=dev,
                out_dtype=mat_dt,
            )
            s_dense = loader.load_layer_full_dense(lid, device=dev, out_dtype=mat_dt, dense_s0_overrides=dense_s0)
            _apply_v3_qad_overrides(
                s_dense,
                v3_path,
                lid,
                tp_size=tp_size,
                dense_s0_map=dense_s0,
                device=dev,
            )
            s_packed = False

        for w_idx in range(n_total):
            s_len = seq_lens[w_idx]
            h_shape = (1, s_len, schema.hc_mult, schema.hidden_size) if schema.has_full_ds41_arch else (1, s_len, schema.hidden_size)
            # Complete local CPU<->GPU prep BEFORE collective broadcast so no rank stalls mid-collective.
            st_dev = _move_shared_attn_state_sync(states_s_cpu[w_idx], dev)
            eng_h = (
                engram_hasher.compute_hashes(eval_ids[w_idx].unsqueeze(0))[:, :, eng_layer_idx, :]
                if (eng_layer_idx >= 0 and engram_hasher is not None)
                else None
            )
            h_w = _bcast_window_tensor(h_s_cpu, w_idx, h_shape, mat_dt, dev, pg if use_pg else None, rank)
            pm_w = (
                _bcast_window_tensor(pm_s_cpu, w_idx, (1, s_len, schema.hc_mult), torch.float32, dev, pg if use_pg else None, rank)
                if schema.has_full_ds41_arch
                else None
            )

            dsa_s_w: torch.Tensor | None = None
            if w_idx < n_real and collect_dsa_topk > 0 and (not schema.has_full_ds41_arch) and "attn.wq_a" in s_dense:
                h_2d = h_w.squeeze(0).float()
                if "attn_norm" in s_dense:
                    h_2d = h_2d * torch.rsqrt(h_2d.square().mean(dim=-1, keepdim=True) + schema.norm_eps) * s_dense["attn_norm"].float()
                q_lat = F.linear(h_2d, s_dense["attn.wq_a"].float())
                k_lat = F.linear(h_2d, s_dense["attn.wkv"].float()) if "attn.wkv" in s_dense else q_lat
                d_min = min(q_lat.shape[-1], k_lat.shape[-1])
                sc_m = torch.matmul(q_lat[:, :d_min], k_lat[:, :d_min].t()) * (d_min**-0.5)
                sc_m.masked_fill_(torch.triu(torch.ones((s_len, s_len), dtype=torch.bool, device=dev), diagonal=1), -float("inf"))
                dsa_s_w = sc_m.topk(min(int(collect_dsa_topk), s_len), dim=-1).indices.cpu()

            ctx = _call_run_ds41_layer_pre_ffn(
                h_w,
                pm_w,
                lid,
                s_dense,
                st_dev,
                schema,
                loader=loader,
                engram_hash_ids_layer=eng_h,
                ep_group=pg if use_pg else None,
            )
            if w_idx < n_real and collect_dsa_topk > 0 and ctx.compress_idxs is not None and ctx.compress_idxs.numel() > 0:
                dsa_s_w = ctx.compress_idxs.squeeze(0).cpu()

            y_moe, r_idx_s = run_ds41_moe_ep(
                ctx.x_ffn,
                s_dense,
                s_experts,
                schema,
                experts_are_packed=s_packed,
                ep_group=pg if use_pg else None,
                sidecar_u_bf16=sc_u,
                sidecar_v_bf16=sc_v,
                compute_dtype=mat_dt,
            )

            if w_idx < n_real and rank == 0:
                if collect_router_jaccard and r_idx_t_layer[w_idx] is not None:
                    jr = compute_router_top6_jaccard(r_idx_t_layer[w_idx], r_idx_s.to(torch.int16).cpu())
                    jacc_sum[w_idx] += float(jr["mean_jaccard"])
                    jacc_cnt[w_idx] += 1
                if collect_dsa_topk > 0 and dsa_t_layer[w_idx] is not None and dsa_s_w is not None:
                    dr = compute_dsa_indexer_recall(
                        dsa_t_layer[w_idx], dsa_s_w, min_pos=min(pos_split, s_len // 2)
                    )
                    dsa_all_sum[w_idx] += float(dr["recall_all"])
                    dsa_long_sum[w_idx] += float(dr["recall_pos_gt_min"])
                    dsa_cnt[w_idx] += 1

            h_next, pm_next = run_ds41_layer_post_ffn(y_moe, ctx, schema)
            states_s_cpu[w_idx] = _move_shared_attn_state_sync(st_dev, "cpu")
            if rank == 0:
                assert h_s_cpu is not None
                h_s_cpu[w_idx] = h_next.to(device="cpu", dtype=store_dt).contiguous()
                if pm_s_cpu is not None and pm_next is not None:
                    pm_s_cpu[w_idx] = pm_next.to(device="cpu", dtype=torch.float32).contiguous()

        del s_experts, s_dense, sc_u, sc_v, r_idx_t_layer, dsa_t_layer
        if v3_path is None:
            del t_experts_packed, t_dense
        if use_pg:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dist.barrier(group=pg)

        if rank == 0 and (idx_l == 0 or (idx_l + 1) % 5 == 0 or idx_l + 1 == len(lids)):
            peak_gib = (torch.cuda.max_memory_allocated(dev) / float(1 << 30)) if dev.type == "cuda" else 0.0
            print(
                f"[eval-zf:{suite_name}] layer={idx_l + 1}/{len(lids)} (id={lid}) "
                f"elapsed={time.time() - t_l0:.1f}s peak_vram={peak_gib:.2f}GiB",
                flush=True,
            )

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # --- 3. Final Norm + Vocab-Sharded LM Head + Exact IEEE-754 FP64 KLD ---
    top = loader.load_embeddings_and_head(device=dev)
    t_final_norm = top.get("norm")
    if t_final_norm is not None:
        t_final_norm = t_final_norm.to(torch.float32)
    s_final_norm = t_final_norm
    if v3_path is not None and lids:
        qad_fn = _load_v3_final_norm_override(v3_path, lids[-1], tp_size=tp_size, device=dev)
        if qad_fn is not None and (s_final_norm is None or qad_fn.shape == s_final_norm.shape):
            s_final_norm = qad_fn
    head_full = top["head"].to(torch.float32)
    if use_pg:
        v_chunk = head_full.shape[0] // world_size
        head_shard = head_full[rank * v_chunk : (rank + 1) * v_chunk].contiguous()
    else:
        head_shard = head_full
    del top, head_full

    records: list[WindowEvalRecord] = []
    canary_kld: float | None = None
    r0_repeat_kld: float | None = None

    for w_idx in range(n_total):
        s_len = seq_lens[w_idx]
        h_shape = (1, s_len, schema.hc_mult, schema.hidden_size) if schema.has_full_ds41_arch else (1, s_len, schema.hidden_size)
        ht = _bcast_window_tensor(h_t_cpu, w_idx, h_shape, mat_dt, dev, pg if use_pg else None, rank)
        hs = _bcast_window_tensor(h_s_cpu, w_idx, h_shape, mat_dt, dev, pg if use_pg else None, rank)
        pmt = (
            _bcast_window_tensor(pm_t_cpu, w_idx, (1, s_len, schema.hc_mult), torch.float32, dev, pg if use_pg else None, rank)
            if schema.has_full_ds41_arch
            else None
        )
        pms = (
            _bcast_window_tensor(pm_s_cpu, w_idx, (1, s_len, schema.hc_mult), torch.float32, dev, pg if use_pg else None, rank)
            if schema.has_full_ds41_arch
            else None
        )

        t_logits = run_ds41_final_head(ht, pmt, t_final_norm, head_shard, schema).squeeze(0)[:-1]
        s_logits = run_ds41_final_head(hs, pms, s_final_norm, head_shard, schema).squeeze(0)[:-1]
        realized = eval_ids[w_idx][1:]

        sc = score_window_kld_fp64(s_logits, t_logits, realized, pg=pg if use_pg else None, vocab_limit=vocab_limit)
        if w_idx == 0 and run_shift_canary and t_logits.shape[0] > 2:
            c_sc = score_window_kld_fp64(
                s_logits[:-1], t_logits[1:], realized[1:], pg=pg if use_pg else None, vocab_limit=vocab_limit
            )
            canary_kld = float(c_sc["kls"].mean())

        if w_idx == n_real:
            r0_repeat_kld = float(sc["kls"].mean())
            continue

        w = windows[w_idx]
        asst_mask = None
        if "assistant_mask" in w and w["assistant_mask"] is not None:
            am = np.asarray(w["assistant_mask"], dtype=bool).reshape(-1)
            asst_mask = am[:-1] if len(am) == s_len else am

        dsa_rec = None
        if dsa_cnt[w_idx] > 0:
            dsa_rec = {
                "recall_all": dsa_all_sum[w_idx] / float(dsa_cnt[w_idx]),
                "recall_pos_gt_min": dsa_long_sum[w_idx] / float(dsa_cnt[w_idx]),
            }
        router_j = None
        if jacc_cnt[w_idx] > 0:
            mj = jacc_sum[w_idx] / float(jacc_cnt[w_idx])
            router_j = {"mean_jaccard": mj, "drift_pp": (1.0 - mj) * 100.0}

        records.append(
            WindowEvalRecord(
                window_id=w_idx,
                domain=str(w["domain"]),
                kls=sc["kls"],
                top1_hits=sc["top1_hits"],
                teacher_align_hits=sc["teacher_align_hits"],
                sum_teacher_rlp=sc["sum_teacher_rlp"],
                sum_student_rlp=sc["sum_student_rlp"],
                assistant_mask=asst_mask,
                cal_13gram_fraction=float(w.get("cal_13gram_fraction", 0.0)),
                dsa_recall=dsa_rec,
                router_jaccard=router_j,
            )
        )

    summary = aggregate_suite_results(
        records,
        suite_name=suite_name,
        expected_domains=expected_domains,
        pos_split=pos_split,
        baseline_records=baseline_records,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        canary_shift1_kld=canary_kld,
        r0_repeat_kld=r0_repeat_kld,
    )
    summary["elapsed_total_s"] = round(time.time() - t0_all, 2)
    summary["streaming_mode"] = "layer_outer_ep"
    return summary, records


# ---------------------------------------------------------------------------
# Step 1 `.safetensors` + Manifest & Legacy `.pt` Evaluation Window Loader
# ---------------------------------------------------------------------------

def _resolve_safetensors_window_metadata(
    st_path: Path,
    n_windows: int,
    *,
    manifest_path: Path | None = None,
    suite_key: str | None = None,
    st_metadata: Mapping[str, str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Resolve per-window domain labels and optional window metadata dicts for a `.safetensors` eval pack."""
    stem = st_path.stem
    base_label = stem
    for suf in ("_all", "_windows", "_needles"):
        if base_label.endswith(suf):
            base_label = base_label[: -len(suf)]
            break
    target_key = suite_key or base_label

    if st_metadata:
        for mk in ("window_domains", "domains"):
            if mk in st_metadata:
                parsed = json.loads(st_metadata[mk])
                if isinstance(parsed, list) and len(parsed) == n_windows:
                    return [str(x) for x in parsed], [{} for _ in range(n_windows)]

    cand_manifests: list[Path] = []
    if manifest_path is not None:
        cand_manifests.append(Path(manifest_path))
    cand_manifests.extend(
        [
            st_path.with_name(f"{base_label}_manifest.json"),
            st_path.with_name(f"{stem}_manifest.json"),
            st_path.parent / "equal11_manifest.json",
            st_path.parent / "ood15_manifest.json",
            st_path.parent / "longctx_32k_manifest.json",
            st_path.parent / "manifest.json",
            st_path.parent.parent / "eval_seal.json",
        ]
    )

    seen_mp: set[Path] = set()
    for mp in cand_manifests:
        try:
            rp = mp.resolve()
        except Exception:
            rp = mp
        if rp in seen_mp or not mp.is_file():
            continue
        seen_mp.add(rp)
        try:
            doc = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue

        def _extract_from_suite_dict(sdict: Mapping[str, Any]) -> tuple[list[str], list[dict[str, Any]]] | None:
            wdoms = sdict.get("window_domains")
            if isinstance(wdoms, list) and len(wdoms) == n_windows:
                wlist = sdict.get("windows")
                extras = [
                    dict(wlist[i]) if isinstance(wlist, list) and i < len(wlist) and isinstance(wlist[i], dict) else {}
                    for i in range(n_windows)
                ]
                return [str(x) for x in wdoms], extras
            wlist = sdict.get("windows")
            if isinstance(wlist, list) and len(wlist) == n_windows and all(isinstance(x, dict) for x in wlist):
                default_dom = "longctx" if "longctx" in base_label.lower() else base_label
                doms = [str(w.get("domain", default_dom)) for w in wlist]
                return doms, [dict(w) for w in wlist]
            dom_map = sdict.get("domains")
            if isinstance(dom_map, dict) and dom_map:
                for dom_name, dentry in dom_map.items():
                    if isinstance(dentry, dict) and dentry.get("path"):
                        if Path(dentry["path"]).name == st_path.name and int(dentry.get("num_windows", n_windows)) == n_windows:
                            return [str(dentry.get("domain", dom_name))] * n_windows, [{} for _ in range(n_windows)]
                ordered_doms: list[str] = []
                for dom_name, dentry in dom_map.items():
                    if isinstance(dentry, dict) and "num_windows" in dentry:
                        ordered_doms.extend([str(dentry.get("domain", dom_name))] * int(dentry["num_windows"]))
                if len(ordered_doms) == n_windows:
                    return ordered_doms, [{} for _ in range(n_windows)]
            return None

        direct = _extract_from_suite_dict(doc)
        if direct is not None:
            return direct

        suites_map = doc.get("suites")
        if isinstance(suites_map, dict):
            if target_key in suites_map and isinstance(suites_map[target_key], dict):
                hit = _extract_from_suite_dict(suites_map[target_key])
                if hit is not None:
                    return hit
            for sname, sdict in suites_map.items():
                if not isinstance(sdict, dict):
                    continue
                cpath = sdict.get("combined_path", "")
                if cpath and Path(cpath).name == st_path.name:
                    hit = _extract_from_suite_dict(sdict)
                    if hit is not None:
                        return hit
                dom_map = sdict.get("domains", {})
                if isinstance(dom_map, dict):
                    for dom_name, dentry in dom_map.items():
                        if isinstance(dentry, dict) and Path(str(dentry.get("path", ""))).name == st_path.name:
                            return [str(dentry.get("domain", dom_name))] * n_windows, [{} for _ in range(n_windows)]

        for top_key in ("equal11", "ood15", "longctx_32k"):
            sub = doc.get(top_key)
            if not isinstance(sub, dict):
                continue
            hit = _extract_from_suite_dict(sub)
            if hit is not None:
                return hit
            sub_suites = sub.get("suites")
            if isinstance(sub_suites, dict) and target_key in sub_suites and isinstance(sub_suites[target_key], dict):
                hit = _extract_from_suite_dict(sub_suites[target_key])
                if hit is not None:
                    return hit

    for pref in ("equal11_2k_", "equal11_8k_", "equal11_16k_", "equal11_32k_", "ood15_"):
        if stem.startswith(pref) and stem != f"{pref}all":
            dom = stem[len(pref) :]
            return [dom] * n_windows, [{} for _ in range(n_windows)]
    if "longctx" in stem.lower():
        return ["longctx"] * n_windows, [{} for _ in range(n_windows)]

    return ["general"] * n_windows, [{} for _ in range(n_windows)]


def load_eval_windows(
    windows_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    suite_key: str | None = None,
) -> list[dict[str, Any]]:
    """Load evaluation windows from Step 1 `.safetensors` (+ companion manifest JSON) or legacy `.pt`."""
    p = Path(windows_path)
    man_p = Path(manifest_path) if manifest_path is not None else None

    if p.suffix.lower() == ".json":
        doc = json.loads(p.read_text(encoding="utf-8"))
        target_st: Path | None = None
        if isinstance(doc, dict):
            if "combined_path" in doc:
                target_st = Path(doc["combined_path"])
            elif "path" in doc:
                target_st = Path(doc["path"])
            elif "suites" in doc and isinstance(doc["suites"], dict):
                sk = suite_key if (suite_key and suite_key in doc["suites"]) else next(iter(doc["suites"]))
                sdict = doc["suites"][sk]
                target_st = Path(sdict["combined_path"])
                suite_key = sk
        if target_st is None:
            raise KeyError(f"Could not resolve safetensors path from manifest {p}")
        if not target_st.is_absolute():
            target_st = p.parent / target_st
        return load_eval_windows(target_st, manifest_path=p, suite_key=suite_key)

    if p.suffix.lower() == ".safetensors":
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            st_meta = sf.metadata() or {}
            if "input_ids" not in keys:
                raise KeyError(f"Expected 'input_ids' tensor in {p}; found {sorted(keys)}")
            ids_all = sf.get_tensor("input_ids").to(torch.long)
            if ids_all.ndim == 1:
                ids_all = ids_all.unsqueeze(0)
            asst_all = sf.get_tensor("assistant_mask").to(torch.bool) if "assistant_mask" in keys else None
            if asst_all is not None and asst_all.ndim == 1:
                asst_all = asst_all.unsqueeze(0)

        n_win = int(ids_all.shape[0])
        domains, extras = _resolve_safetensors_window_metadata(
            p, n_win, manifest_path=man_p, suite_key=suite_key, st_metadata=st_meta
        )
        windows: list[dict[str, Any]] = []
        for i in range(n_win):
            item: dict[str, Any] = dict(extras[i])
            item["input_ids"] = ids_all[i]
            item["domain"] = domains[i]
            if asst_all is not None:
                item["assistant_mask"] = asst_all[i].numpy()
            windows.append(item)
        return windows

    raw = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and "input_ids" in raw:
        ids_all = torch.as_tensor(raw["input_ids"], dtype=torch.long)
        if ids_all.ndim == 1:
            ids_all = ids_all.unsqueeze(0)
        doms = list(raw.get("domains", raw.get("window_domains", ["general"] * int(ids_all.shape[0]))))
        asst = raw.get("assistant_mask")
        windows = []
        for i in range(int(ids_all.shape[0])):
            w: dict[str, Any] = {"input_ids": ids_all[i], "domain": str(doms[i])}
            if asst is not None:
                w["assistant_mask"] = np.asarray(asst[i], dtype=bool)
            windows.append(w)
        return windows
    raise TypeError(f"Unsupported evaluation windows payload in {p}: {type(raw)}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Zero-floor matched-engine FP64 KLD & DSA indexer recall evaluator.")
    p.add_argument("--model-dir", required=True, help="Path to native DeepSeek-V4.1-Flash-1214 safetensors checkpoint.")
    p.add_argument("--v3-dir", default="", help="Path to TrellisMX v2 v3 output dir (omit for zero-floor identity check).")
    p.add_argument(
        "--windows-pt",
        "--windows",
        dest="windows_pt",
        required=True,
        help="Path to evaluation windows (.safetensors pack, *_manifest.json, or legacy .pt file).",
    )
    p.add_argument(
        "--manifest-json",
        default="",
        help="Optional companion *_manifest.json for .safetensors domain labels (auto-discovered if omitted).",
    )
    p.add_argument("--suite-name", default="equal11_8k")
    p.add_argument("--suite-type", choices=["equal11", "ood15", "custom"], default="equal11")
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--smoke-layers", type=int, default=0)
    p.add_argument("--dsa-topk", type=int, default=0, help="Top-K for DSA indexer recall (e.g. 512 on 32K suite).")
    p.add_argument("--vocab-limit", type=int, default=0, help="Optional vocab truncation; 0=full vocab.")
    p.add_argument(
        "--self-check-zero-floor",
        action="store_true",
        help="Run teacher-vs-teacher zero-floor check on first 2 windows and assert KLD == 0.000000 + finite teacher PPL.",
    )
    p.add_argument(
        "--faulthandler-timeout",
        type=int,
        default=0,
        help="Optional periodic Python traceback dump timeout in seconds via faulthandler (0=disabled).",
    )
    p.add_argument("--out-json", required=True)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.faulthandler_timeout < 0:
        raise ValueError(f"--faulthandler-timeout must be >= 0, got {args.faulthandler_timeout}")
    if args.faulthandler_timeout > 0:
        faulthandler.dump_traceback_later(args.faulthandler_timeout, repeat=True)

    use_dist = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", 0))) if use_dist else 0
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if use_dist:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        init_kwargs: dict[str, Any] = {"backend": backend}
        if backend == "nccl":
            init_kwargs["device_id"] = device
        dist.init_process_group(**init_kwargs)
        rank = dist.get_rank()
        vocab_pg = dist.group.WORLD
        dist.barrier(group=vocab_pg)
    else:
        rank = 0
        vocab_pg = None

    try:
        loader_probe = DS41ShardLoader(args.model_dir)
        n_layers = args.smoke_layers if args.smoke_layers > 0 else loader_probe.schema.num_layers
        layer_ids = list(range(min(n_layers, loader_probe.schema.num_layers)))

        windows = load_eval_windows(
            args.windows_pt,
            manifest_path=args.manifest_json if args.manifest_json else None,
            suite_key=args.suite_name,
        )
        vlim = args.vocab_limit if args.vocab_limit > 0 else None

        if args.self_check_zero_floor:
            check_windows = windows[:2]
            summary, _ = evaluate_matched_suite_streaming(
                args.model_dir,
                check_windows,
                v3_dir=None,
                layer_ids=layer_ids,
                device=device,
                tp_size=args.tp_size,
                pg=vocab_pg,
                suite_name=f"{args.suite_name}_zerofloor_selfcheck",
                expected_domains=None,
                vocab_limit=vlim,
                collect_dsa_topk=args.dsa_topk,
                run_shift_canary=False,
                bootstrap_resamples=200,
            )
            if rank == 0:
                if summary["equal_domain_mean_kld"] != 0.0 or summary["unweighted_window_mean_kld"] != 0.0:
                    raise RuntimeError(
                        f"Zero-floor self-check FAILED: equal_domain_KLD={summary['equal_domain_mean_kld']}, "
                        f"unweighted_KLD={summary['unweighted_window_mean_kld']}"
                    )
                if not math.isfinite(summary["teacher_mean_ppl"]) or summary["teacher_mean_ppl"] <= 0.0:
                    raise RuntimeError(f"Zero-floor self-check FAILED: non-finite teacher_mean_ppl={summary['teacher_mean_ppl']}")
                out_p = Path(args.out_json)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(summary, indent=2) + "\n")
                print(
                    f"[eval-zf:self-check] PASS equal_domain_KLD=0.000000 | "
                    f"Top-1={summary['top1_agreement_pct']:.2f}% | teacher_PPL={summary['teacher_mean_ppl']:.3f} | "
                    f"saved={out_p}",
                    flush=True,
                )
        else:
            exp_doms = EQUAL11_DOMAINS if args.suite_type == "equal11" else None
            v3_target = args.v3_dir if args.v3_dir else None
            if loader_probe.schema.num_experts >= 32 or len(windows) > 1:
                summary, _ = evaluate_matched_suite_streaming(
                    args.model_dir,
                    windows,
                    v3_dir=v3_target,
                    layer_ids=layer_ids,
                    device=device,
                    tp_size=args.tp_size,
                    pg=vocab_pg,
                    suite_name=args.suite_name,
                    expected_domains=exp_doms,
                    vocab_limit=vlim,
                    collect_dsa_topk=args.dsa_topk,
                )
            else:
                teacher = MatchedDS41StreamingEngine(
                    args.model_dir, v3_dir=None, layer_ids=layer_ids, device=device, tp_size=args.tp_size, vocab_pg=vocab_pg
                )
                student = MatchedDS41StreamingEngine(
                    args.model_dir, v3_dir=v3_target, layer_ids=layer_ids, device=device, tp_size=args.tp_size, vocab_pg=vocab_pg
                )
                summary, _ = evaluate_matched_suite(
                    teacher,
                    student,
                    windows,
                    suite_name=args.suite_name,
                    expected_domains=exp_doms,
                    vocab_limit=vlim,
                    collect_dsa_topk=args.dsa_topk,
                )

            if rank == 0:
                out_p = Path(args.out_json)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(summary, indent=2) + "\n")
                print(
                    f"[eval-zf:{args.suite_name}] equal_domain_KLD={summary['equal_domain_mean_kld']:.6f} | "
                    f"unweighted_KLD={summary['unweighted_window_mean_kld']:.6f} | "
                    f"Top-1={summary['top1_agreement_pct']:.2f}% | PPL_ratio={summary['perplexity_ratio']:.5f} | "
                    f"teacher_PPL={summary['teacher_mean_ppl']:.3f} | saved={out_p}",
                    flush=True,
                )

        if use_dist:
            dist.barrier(group=vocab_pg)
            dist.destroy_process_group()
    finally:
        if args.faulthandler_timeout > 0:
            faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
