#!/usr/bin/env python3
"""Zero-floor distributed evaluator for LIL DeepSeek-V4.1-Flash-1214 yardstick packs.

Evaluates a native DeepSeek-V4.1-Flash-1214 MXFP4 teacher and a TrellisMX v2 student
(Step-0 PTQ or post-QAD with `qad.dense.*` / `qad.param.*` / `final_norm` overrides)
through the exact same matched PyTorch DS41-1214 streaming engine on LIL's reference
yardstick packs (`ref_1214_eval_pack.pt`, `ood_raw_text_15doc_pack.pt`, and optional
`native_1214_mxfp4_flare_tp4.logq.pt`).

Position indexing contract (verified against `eval_lil_yardstick/eval_kld.py`):
  Each pack document stores `input_ids [S]`, `positions [N_pos]`, and `gt_next [N_pos]`
  satisfying `input_ids[pos + 1] == gt_next[i]`. In `eval_kld.py`, each probe passes
  `prompt = input_ids[:pos + 1]` (last token at index `pos`). In a full-sequence causal
  forward pass over `input_ids`, the exact corresponding next-token distribution is
  `logits[pos]`.

Reports three IEEE-754 FP64 metrics per suite (plus per-doc, per-domain / easy-hard
breakdowns, and 95% doc-level bootstrap CIs):
  1. Same-engine full-vocab zero-floor forward KL(P_teacher || Q_student), Top-1,
     full-vocab Nucleus-95% TV, and teacher/student PPL (`Native 1214 = 0.00000`).
  2. Same-engine LIL-exact top-128 lumped-tail forward KL(P_teacher || Q_student)
     on the pack's exact 128 `top_ids` per position (`Native 1214 = 0.00000`).
  3. Cross-engine LIL-exact top-128 lumped-tail forward KL against the pack's embedded
     B200 teacher distribution and (when provided) `native_1214_mxfp4_flare_tp4.logq.pt`,
     alongside same-engine teacher-vs-packed-B200 alignment sanity KL.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ds41_1214_loader import DS41ShardLoader  # noqa: E402
from ds41_exact_forward import (  # noqa: E402
    DS41NgramHasher,
    EngramLayout,
    SharedAttnState,
    make_identity_pre_mix,
    run_ds41_final_head,
    run_ds41_layer_post_ffn,
    run_ds41_moe_ep,
)
from eval_kld_zerofloor import (  # noqa: E402
    MatchedDS41StreamingEngine,
    _apply_v3_qad_overrides,
    _bcast_window_tensor,
    _call_run_ds41_layer_pre_ffn,
    _load_v3_final_norm_override,
    _load_v3_student_layer_ep,
    _move_shared_attn_state_sync,
)

DEFAULT_YARDSTICK_DIR = REPO_ROOT / "eval_lil_yardstick"
DEFAULT_REF_PACK = DEFAULT_YARDSTICK_DIR / "ref_1214_eval_pack.pt"
DEFAULT_OOD_PACK = DEFAULT_YARDSTICK_DIR / "ood_raw_text_15doc_pack.pt"
DEFAULT_NATIVE_REF = DEFAULT_YARDSTICK_DIR / "native_1214_mxfp4_flare_tp4.logq.pt"

# Default prefill suites per pack when `--suites` is omitted and `--all-suites` is not set.
DEFAULT_PREFILL_SUITES: tuple[str, ...] = (
    "2k_prefill_s16",
    "8k_prefill_s64",
    "ood_raw_text",
)


# ---------------------------------------------------------------------------
# Bootstrap CI & Pack Validation Helpers
# ---------------------------------------------------------------------------

def bootstrap_ci(doc_vals: Sequence[float], n_boot: int = 4000, seed: int = 42) -> tuple[float, float]:
    """Doc-level percentile 95% bootstrap CI matching `eval_lil_yardstick/eval_kld.py`."""
    if len(doc_vals) < 2:
        v = float(doc_vals[0]) if doc_vals else 0.0
        return v, v
    rng = np.random.default_rng(seed)
    arr = np.asarray(doc_vals, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(int(n_boot), len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def validate_doc_position_alignment(doc: Mapping[str, Any], *, max_pos: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract and validate `(input_ids, positions, gt_next, top_ids)` with zero-off-by-one check.

    In LIL yardstick packs, `positions[i]` is the index of the final prompt token (`input_ids[:pos + 1]`),
    so causal `logits[positions[i]]` predicts `gt_next[i] == input_ids[positions[i] + 1]`.
    """
    ids = torch.as_tensor(doc["input_ids"], dtype=torch.long).reshape(-1)
    pos = torch.as_tensor(doc["positions"], dtype=torch.long).reshape(-1)
    gt = torch.as_tensor(doc["gt_next"], dtype=torch.long).reshape(-1)
    top_ids = torch.as_tensor(doc["top_ids"], dtype=torch.long)

    if max_pos is not None and max_pos > 0:
        n_keep = min(int(max_pos), int(pos.numel()))
        pos = pos[:n_keep]
        gt = gt[:n_keep]
        top_ids = top_ids[:n_keep]

    seq_len = int(ids.numel())
    n_pos = int(pos.numel())
    if n_pos == 0:
        raise ValueError(f"Document {doc.get('doc_name', '<unknown>')} has zero evaluation positions")
    if int(pos.min().item()) < 0 or int(pos.max().item()) >= seq_len:
        raise ValueError(
            f"Position out of range on {doc.get('doc_name', '<unknown>')}: "
            f"[{int(pos.min().item())}, {int(pos.max().item())}] vs seq_len={seq_len}"
        )
    if int(gt.numel()) != n_pos or int(top_ids.shape[0]) != n_pos:
        raise ValueError(
            f"Position count mismatch on {doc.get('doc_name', '<unknown>')}: "
            f"positions={n_pos}, gt_next={int(gt.numel())}, top_ids={tuple(top_ids.shape)}"
        )

    in_bounds = (pos + 1) < seq_len
    if bool(in_bounds.any()):
        expected_next = ids[pos[in_bounds] + 1]
        if not bool(torch.equal(expected_next, gt[in_bounds])):
            raise ValueError(
                f"Off-by-one position mismatch on {doc.get('doc_name', '<unknown>')}: "
                f"input_ids[positions + 1] != gt_next"
            )
    return ids, pos, gt, top_ids


def _safe_exp_ppl(mean_nll: float) -> float:
    return math.exp(min(max(float(mean_nll), -700.0), 700.0))


# ---------------------------------------------------------------------------
# Exact IEEE-754 FP64 Full-Vocab & LIL Top-128 Lumped-Tail Scoring Kernels
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_positions_full_vocab_fp64(
    student_logits: torch.Tensor,  # [N_pos, V_local]
    teacher_logits: torch.Tensor,  # [N_pos, V_local]
    top_ids: torch.Tensor,  # [N_pos, K] int64
    gt_next: torch.Tensor,  # [N_pos] int64
    *,
    pg: dist.ProcessGroup | None = None,
    vocab_limit: int | None = None,
    chunk_size: int = 32,
) -> dict[str, np.ndarray]:
    """Compute exact IEEE-754 FP64 full-vocab KL, Top-1, Nucleus-95% TV, NLL, and top-K logprobs.

    Supports both single-device full logits and vocab-sharded distributed logits (`pg`).
    Guarantees exact `0.0` KL and `0.0` Nucleus-95% TV whenever `student_logits == teacher_logits`.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: student={tuple(student_logits.shape)} vs teacher={tuple(teacher_logits.shape)}"
        )
    if student_logits.ndim != 2:
        raise ValueError(f"Expected 2D [N_pos, V] logits, got {tuple(student_logits.shape)}")

    n_pos = int(student_logits.shape[0])
    k_sup = int(top_ids.shape[1])
    device = student_logits.device
    use_pg = pg is not None and dist.is_initialized() and dist.get_world_size(pg) > 1
    world_size = dist.get_world_size(pg) if use_pg else 1

    kl_full = np.empty((n_pos,), dtype=np.float64)
    tv95_full = np.empty((n_pos,), dtype=np.float64)
    t_best_id = np.empty((n_pos,), dtype=np.int64)
    s_best_id = np.empty((n_pos,), dtype=np.int64)
    t_nll = np.empty((n_pos,), dtype=np.float64)
    s_nll = np.empty((n_pos,), dtype=np.float64)
    t_log_p_sup = np.empty((n_pos, k_sup), dtype=np.float64)
    s_log_q_sup = np.empty((n_pos, k_sup), dtype=np.float64)

    top_ids_dev = top_ids.to(device=device, dtype=torch.long)
    gt_next_dev = gt_next.to(device=device, dtype=torch.long)

    for i in range(0, n_pos, max(1, int(chunk_size))):
        j = min(n_pos, i + max(1, int(chunk_size)))
        t_part = teacher_logits[i:j].contiguous()
        s_part = student_logits[i:j].contiguous()

        if use_pg:
            t_list = [torch.empty_like(t_part) for _ in range(world_size)]
            s_list = [torch.empty_like(s_part) for _ in range(world_size)]
            dist.all_gather(t_list, t_part, group=pg)
            dist.all_gather(s_list, s_part, group=pg)
            t_cat = torch.cat(t_list, dim=-1)
            s_cat = torch.cat(s_list, dim=-1)
        else:
            t_cat = t_part
            s_cat = s_part

        if vocab_limit is not None and int(vocab_limit) < int(t_cat.shape[-1]):
            t_cat = t_cat[:, : int(vocab_limit)]
            s_cat = s_cat[:, : int(vocab_limit)]

        v_full = int(t_cat.shape[-1])
        t_f64 = t_cat.to(torch.float64)
        s_f64 = s_cat.to(torch.float64)
        if bool(
            torch.isnan(t_f64).any()
            or torch.isposinf(t_f64).any()
            or torch.isnan(s_f64).any()
            or torch.isposinf(s_f64).any()
        ):
            raise ValueError("Non-finite NaN or +inf encountered in full-vocab logits")

        # Exact IEEE-754 FP64 log-softmax & probabilities.
        t_max = t_f64.amax(dim=-1, keepdim=True)
        t_shift = t_f64 - t_max
        t_exp = t_shift.exp()
        t_sum = t_exp.sum(dim=-1, keepdim=True)
        t_logp = t_shift - t_sum.log()
        t_prob = t_exp / t_sum

        s_max = s_f64.amax(dim=-1, keepdim=True)
        s_shift = s_f64 - s_max
        s_exp = s_shift.exp()
        s_sum = s_exp.sum(dim=-1, keepdim=True)
        s_logp = s_shift - s_sum.log()
        s_prob = s_exp / s_sum

        # 1. Exact full-vocab zero-floor KL(P_teacher || Q_student).
        diff = t_logp - s_logp
        term = torch.where((t_prob > 0.0) & (diff != 0.0), t_prob * diff, torch.zeros_like(t_logp))
        kl_c = term.sum(dim=-1).clamp_min(0.0)

        # 2. Exact full-vocab Top-1 argmax IDs.
        tb_c = t_f64.argmax(dim=-1)
        sb_c = s_f64.argmax(dim=-1)

        # 3. Exact full-vocab Nucleus-95% TV on U_P union U_Q.
        t_vals, t_ord = torch.sort(t_prob, dim=-1, descending=True)
        u_t = torch.zeros_like(t_prob, dtype=torch.bool).scatter_(
            -1, t_ord, (torch.cumsum(t_vals, dim=-1) - t_vals) < 0.95
        )
        s_vals, s_ord = torch.sort(s_prob, dim=-1, descending=True)
        u_s = torch.zeros_like(s_prob, dtype=torch.bool).scatter_(
            -1, s_ord, (torch.cumsum(s_vals, dim=-1) - s_vals) < 0.95
        )
        u_union = u_t | u_s
        pu = torch.where(u_union, t_prob, torch.zeros_like(t_prob))
        qu = torch.where(u_union, s_prob, torch.zeros_like(s_prob))
        pr = (1.0 - pu.sum(dim=-1)).clamp_min(0.0)
        qr = (1.0 - qu.sum(dim=-1)).clamp_min(0.0)
        tv_c = 0.5 * ((qu - pu).abs().sum(dim=-1) + (qr - pr).abs())

        # 4. Exact FP64 gathered logprobs on pack top_ids and realized next-token NLL.
        tid_c = top_ids_dev[i:j]
        gt_c = gt_next_dev[i:j]
        if int(tid_c.max().item()) >= v_full or int(gt_c.max().item()) >= v_full:
            raise ValueError(
                f"Pack token ID exceeds model vocab size {v_full}: "
                f"max_top_id={int(tid_c.max().item())}, max_gt={int(gt_c.max().item())}"
            )
        t_sup_c = t_logp.gather(-1, tid_c)
        s_sup_c = s_logp.gather(-1, tid_c)
        t_nll_c = -t_logp.gather(-1, gt_c.unsqueeze(-1)).squeeze(-1)
        s_nll_c = -s_logp.gather(-1, gt_c.unsqueeze(-1)).squeeze(-1)

        kl_full[i:j] = kl_c.cpu().numpy()
        tv95_full[i:j] = tv_c.cpu().numpy()
        t_best_id[i:j] = tb_c.cpu().numpy()
        s_best_id[i:j] = sb_c.cpu().numpy()
        t_nll[i:j] = t_nll_c.cpu().numpy()
        s_nll[i:j] = s_nll_c.cpu().numpy()
        t_log_p_sup[i:j] = t_sup_c.cpu().numpy()
        s_log_q_sup[i:j] = s_sup_c.cpu().numpy()

    return {
        "kl_full": kl_full,
        "tv95_full": tv95_full,
        "t_best_id": t_best_id,
        "s_best_id": s_best_id,
        "t_nll": t_nll,
        "s_nll": s_nll,
        "t_log_p_sup": t_log_p_sup,
        "s_log_q_sup": s_log_q_sup,
    }


def compute_lumped_tail_metrics_from_logprobs(
    log_p: np.ndarray,  # [N_pos, K] float64
    log_q: np.ndarray,  # [N_pos, K] float64
    ref_top1: np.ndarray,  # [N_pos] int64/int32
    stu_top1: np.ndarray,  # [N_pos] int64/int32
) -> dict[str, float]:
    """LIL-exact top-K lumped-tail forward KL(P || Q), Top-1, and TV95 from two logprob matrices.

    Matches `eval_lil_yardstick/eval_kld.py:compute_kl_vs_saved_ref` identically and preserves
    exact `0.0` KL and `0.0` TV95 when `log_p == log_q`.
    """
    lp = np.asarray(log_p, dtype=np.float64)
    lq = np.asarray(log_q, dtype=np.float64)
    n = min(len(lp), len(lq))
    lp, lq = lp[:n], lq[:n]
    r1 = np.asarray(ref_top1)[:n]
    s1 = np.asarray(stu_top1)[:n]

    p = np.exp(lp)
    q = np.exp(lq)
    p_sum = p.sum(axis=-1)
    q_sum = q.sum(axis=-1)
    p_tail = np.clip(1.0 - p_sum, 1e-15, 1.0)
    q_tail = np.clip(1.0 - q_sum, 1e-15, 1.0)

    kl_head = (p * (lp - lq)).sum(axis=-1)
    kl_tail = p_tail * (np.log(p_tail) - np.log(q_tail))
    kl = np.maximum(kl_head + kl_tail, 0.0)

    p_ren = p / np.maximum(p_sum, 1e-15)[:, None]
    q_ren = q / np.maximum(q_sum, 1e-15)[:, None]
    kl_renorm = np.maximum(
        (p_ren * (np.log(np.clip(p_ren, 1e-30, 1.0)) - np.log(np.clip(q_ren, 1e-30, 1.0)))).sum(axis=-1),
        0.0,
    )

    k_sup = lp.shape[1]
    tvs = np.empty((n,), dtype=np.float64)
    for i in range(n):
        pi, qi = p[i], q[i]
        op = np.argsort(-pi)
        ps = pi[op]
        oq = np.argsort(-qi)
        qs = qi[oq]
        u = np.zeros(k_sup, dtype=bool)
        u[op[(np.cumsum(ps) - ps) < 0.95]] = True
        u[oq[(np.cumsum(qs) - qs) < 0.95]] = True
        pu = np.where(u, pi, 0.0)
        qu = np.where(u, qi, 0.0)
        pr = max(1.0 - float(pu.sum()), 0.0)
        qr = max(1.0 - float(qu.sum()), 0.0)
        tvs[i] = 0.5 * (float(np.abs(qu - pu).sum()) + abs(qr - pr))

    top1_pct = float((r1 == s1).astype(np.float64).mean() * 100.0)
    return {
        "kl_lumped": float(kl.mean()),
        "kl_renorm": float(kl_renorm.mean()),
        "top1_pct": top1_pct,
        "tv95": float(tvs.mean()),
        "p_cov_pct": float(p_sum.mean() * 100.0),
        "q_cov_pct": float(q_sum.mean() * 100.0),
    }


def compute_lumped_tail_metrics_vs_pack_teacher(
    doc: Mapping[str, Any],
    log_q: np.ndarray,  # [N_pos, K] float64
    cand_best_id: np.ndarray,  # [N_pos] int64
    cand_nll: np.ndarray,  # [N_pos] float64
) -> dict[str, float]:
    """LIL-exact top-128 lumped-tail forward KL(P_pack_B200 || Q_candidate) matching `eval_kld.py:eval_doc_explicit_ids`."""
    n = int(log_q.shape[0])
    k_sup = int(log_q.shape[1])

    p = torch.as_tensor(doc["top_p"]).double().numpy()[:n]
    log_p = torch.as_tensor(doc["top_log_p"]).double().numpy()[:n]
    p_tail = np.maximum(torch.as_tensor(doc["p_tail"]).double().numpy()[:n], 1e-15)
    t_top1 = torch.as_tensor(doc["teacher_top1"]).numpy()[:n]
    t_nll = torch.as_tensor(doc["teacher_nll"]).double().numpy()[:n]
    nuc95_masks = torch.as_tensor(doc["nuc95_mask64"]).numpy()[:n]

    lq = np.clip(np.asarray(log_q, dtype=np.float64), -50.0, 0.0)
    q = np.exp(lq)
    p_sum = p.sum(axis=-1)
    q_sum = q.sum(axis=-1)
    q_tail = np.maximum(1.0 - q_sum, 1e-15)

    kl_head = (p * (log_p - lq)).sum(axis=-1)
    kl_tail = p_tail * (np.log(p_tail) - np.log(q_tail))
    kl_lumped = np.maximum(kl_head + kl_tail, 0.0)

    p_ren = p / np.maximum(p_sum, 1e-15)[:, None]
    q_ren = q / np.maximum(q_sum, 1e-15)[:, None]
    kl_renorm = np.maximum(
        (p_ren * (np.log(np.clip(p_ren, 1e-30, 1.0)) - np.log(np.clip(q_ren, 1e-30, 1.0)))).sum(axis=-1),
        0.0,
    )

    tvs = np.empty((n,), dtype=np.float64)
    for i in range(n):
        pi, qi = p[i], q[i]
        u_t = nuc95_masks[i]
        order_q = np.argsort(-qi)
        q_sorted = qi[order_q]
        u_s = np.zeros(k_sup, dtype=bool)
        u_s[order_q[(np.cumsum(q_sorted) - q_sorted) < 0.95]] = True
        u_union = u_s.copy()
        u_union[: len(u_t)] |= u_t
        pu = np.where(u_union, pi, 0.0)
        qu = np.where(u_union, qi, 0.0)
        pr = max(1.0 - float(pu.sum()), 0.0)
        qr = max(1.0 - float(qu.sum()), 0.0)
        tvs[i] = 0.5 * (float(np.abs(qu - pu).sum()) + abs(qr - pr))

    top1_pct = float((np.asarray(cand_best_id)[:n] == t_top1).astype(np.float64).mean() * 100.0)
    mean_cand_nll = float(np.asarray(cand_nll, dtype=np.float64)[:n].mean())
    mean_t_nll = float(t_nll.mean())
    return {
        "kl_lumped": float(kl_lumped.mean()),
        "kl_renorm": float(kl_renorm.mean()),
        "top1_pct": top1_pct,
        "tv95": float(tvs.mean()),
        "cand_nll": mean_cand_nll,
        "cand_ppl": _safe_exp_ppl(mean_cand_nll),
        "packed_teacher_nll": mean_t_nll,
        "packed_teacher_ppl": _safe_exp_ppl(mean_t_nll),
        "p_cov_pct": float(p_sum.mean() * 100.0),
        "q_cov_pct": float(q_sum.mean() * 100.0),
    }


def _build_doc_record(
    doc: Mapping[str, Any],
    scored: Mapping[str, np.ndarray],
    *,
    native_ref_entry: Mapping[str, torch.Tensor] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Combine full-vocab, same-engine top-128, packed-B200, and native-TP4 metrics for one document."""
    n_pos = int(scored["kl_full"].shape[0])
    t_nll_mean = float(scored["t_nll"].mean())
    s_nll_mean = float(scored["s_nll"].mean())
    full_vocab = {
        "kl": float(scored["kl_full"].mean()),
        "median_kl": float(np.median(scored["kl_full"])),
        "p90_kl": float(np.quantile(scored["kl_full"], 0.90)),
        "max_kl": float(scored["kl_full"].max()),
        "top1_pct": float((scored["t_best_id"] == scored["s_best_id"]).astype(np.float64).mean() * 100.0),
        "tv95": float(scored["tv95_full"].mean()),
        "teacher_nll": t_nll_mean,
        "student_nll": s_nll_mean,
        "teacher_ppl": _safe_exp_ppl(t_nll_mean),
        "student_ppl": _safe_exp_ppl(s_nll_mean),
        "ppl_ratio": _safe_exp_ppl(s_nll_mean - t_nll_mean),
    }

    same_top128 = compute_lumped_tail_metrics_from_logprobs(
        scored["t_log_p_sup"],
        scored["s_log_q_sup"],
        scored["t_best_id"],
        scored["s_best_id"],
    )

    vs_b200_student = compute_lumped_tail_metrics_vs_pack_teacher(
        doc, scored["s_log_q_sup"], scored["s_best_id"], scored["s_nll"]
    )
    vs_b200_teacher = compute_lumped_tail_metrics_vs_pack_teacher(
        doc, scored["t_log_p_sup"], scored["t_best_id"], scored["t_nll"]
    )

    rec: dict[str, Any] = {
        "doc_name": str(doc["doc_name"]),
        "full_doc_ppl": float(doc.get("full_doc_ppl", 0.0)),
        "n_pos": n_pos,
        "same_engine_full_vocab": full_vocab,
        "same_engine_top128_lumped": same_top128,
        "vs_packed_b200_teacher": {
            "kl_lumped": vs_b200_student["kl_lumped"],
            "kl_renorm": vs_b200_student["kl_renorm"],
            "top1_pct": vs_b200_student["top1_pct"],
            "tv95": vs_b200_student["tv95"],
            "stu_nll": vs_b200_student["cand_nll"],
            "stu_ppl": vs_b200_student["cand_ppl"],
            "teacher_nll": vs_b200_student["packed_teacher_nll"],
            "teacher_ppl": vs_b200_student["packed_teacher_ppl"],
            "p_cov_pct": vs_b200_student["p_cov_pct"],
            "q_cov_pct": vs_b200_student["q_cov_pct"],
        },
        "teacher_vs_packed_b200_sanity": {
            "kl_lumped": vs_b200_teacher["kl_lumped"],
            "kl_renorm": vs_b200_teacher["kl_renorm"],
            "top1_pct": vs_b200_teacher["top1_pct"],
            "tv95": vs_b200_teacher["tv95"],
            "same_engine_teacher_nll": vs_b200_teacher["cand_nll"],
            "same_engine_teacher_ppl": vs_b200_teacher["cand_ppl"],
            "packed_b200_teacher_nll": vs_b200_teacher["packed_teacher_nll"],
            "packed_b200_teacher_ppl": vs_b200_teacher["packed_teacher_ppl"],
            "p_cov_pct": vs_b200_teacher["p_cov_pct"],
            "q_cov_pct": vs_b200_teacher["q_cov_pct"],
        },
    }
    if "domain" in doc:
        rec["domain"] = str(doc["domain"])

    if native_ref_entry is not None:
        ref_log_p = torch.as_tensor(native_ref_entry["log_q"]).double().numpy()[:n_pos]
        ref_best = torch.as_tensor(native_ref_entry["best_id"]).numpy()[:n_pos]
        rec["vs_native_flare_tp4"] = compute_lumped_tail_metrics_from_logprobs(
            ref_log_p, scored["s_log_q_sup"], ref_best, scored["s_best_id"]
        )
        rec["teacher_vs_native_flare_tp4_sanity"] = compute_lumped_tail_metrics_from_logprobs(
            ref_log_p, scored["t_log_p_sup"], ref_best, scored["t_best_id"]
        )

    stu_logq_entry = {
        "log_q": torch.from_numpy(np.clip(scored["s_log_q_sup"], -50.0, 0.0).astype(np.float32)),
        "best_id": torch.from_numpy(scored["s_best_id"].astype(np.int32)),
    }
    tea_logq_entry = {
        "log_q": torch.from_numpy(np.clip(scored["t_log_p_sup"], -50.0, 0.0).astype(np.float32)),
        "best_id": torch.from_numpy(scored["t_best_id"].astype(np.int32)),
    }
    return rec, stu_logq_entry, tea_logq_entry


def _aggregate_subset(
    docs: Sequence[Mapping[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Aggregate all three metric families over a list of doc records with 95% doc-bootstrap CIs."""
    fv_kls = [d["same_engine_full_vocab"]["kl"] for d in docs]
    fv_ci = list(bootstrap_ci(fv_kls, n_boot=n_boot, seed=seed))
    fv_t_nll = float(np.mean([d["same_engine_full_vocab"]["teacher_nll"] for d in docs]))
    fv_s_nll = float(np.mean([d["same_engine_full_vocab"]["student_nll"] for d in docs]))

    st_kls = [d["same_engine_top128_lumped"]["kl_lumped"] for d in docs]
    st_ci = list(bootstrap_ci(st_kls, n_boot=n_boot, seed=seed))

    b2_kls = [d["vs_packed_b200_teacher"]["kl_lumped"] for d in docs]
    b2_ci = list(bootstrap_ci(b2_kls, n_boot=n_boot, seed=seed))
    b2_s_nll = float(np.mean([d["vs_packed_b200_teacher"]["stu_nll"] for d in docs]))
    b2_t_nll = float(np.mean([d["vs_packed_b200_teacher"]["teacher_nll"] for d in docs]))

    ts_kls = [d["teacher_vs_packed_b200_sanity"]["kl_lumped"] for d in docs]
    ts_ci = list(bootstrap_ci(ts_kls, n_boot=n_boot, seed=seed))
    ts_se_nll = float(np.mean([d["teacher_vs_packed_b200_sanity"]["same_engine_teacher_nll"] for d in docs]))

    out: dict[str, Any] = {
        "n_docs": len(docs),
        "total_pos": int(sum(d["n_pos"] for d in docs)),
        "same_engine_full_vocab": {
            "kl": float(np.mean(fv_kls)),
            "kl_ci95": fv_ci,
            "top1_pct": float(np.mean([d["same_engine_full_vocab"]["top1_pct"] for d in docs])),
            "tv95": float(np.mean([d["same_engine_full_vocab"]["tv95"] for d in docs])),
            "teacher_nll": fv_t_nll,
            "student_nll": fv_s_nll,
            "teacher_ppl": _safe_exp_ppl(fv_t_nll),
            "student_ppl": _safe_exp_ppl(fv_s_nll),
            "ppl_ratio": _safe_exp_ppl(fv_s_nll - fv_t_nll),
        },
        "same_engine_top128_lumped": {
            "kl_lumped": float(np.mean(st_kls)),
            "kl_lumped_ci95": st_ci,
            "kl_renorm": float(np.mean([d["same_engine_top128_lumped"]["kl_renorm"] for d in docs])),
            "top1_pct": float(np.mean([d["same_engine_top128_lumped"]["top1_pct"] for d in docs])),
            "tv95": float(np.mean([d["same_engine_top128_lumped"]["tv95"] for d in docs])),
            "p_cov_pct": float(np.mean([d["same_engine_top128_lumped"]["p_cov_pct"] for d in docs])),
            "q_cov_pct": float(np.mean([d["same_engine_top128_lumped"]["q_cov_pct"] for d in docs])),
        },
        "vs_packed_b200_teacher": {
            "kl_lumped": float(np.mean(b2_kls)),
            "kl_lumped_ci95": b2_ci,
            "kl_renorm": float(np.mean([d["vs_packed_b200_teacher"]["kl_renorm"] for d in docs])),
            "top1_pct": float(np.mean([d["vs_packed_b200_teacher"]["top1_pct"] for d in docs])),
            "tv95": float(np.mean([d["vs_packed_b200_teacher"]["tv95"] for d in docs])),
            "stu_ppl": _safe_exp_ppl(b2_s_nll),
            "teacher_ppl": _safe_exp_ppl(b2_t_nll),
            "p_cov_pct": float(np.mean([d["vs_packed_b200_teacher"]["p_cov_pct"] for d in docs])),
            "q_cov_pct": float(np.mean([d["vs_packed_b200_teacher"]["q_cov_pct"] for d in docs])),
        },
        "teacher_vs_packed_b200_sanity": {
            "kl_lumped": float(np.mean(ts_kls)),
            "kl_lumped_ci95": ts_ci,
            "top1_pct": float(np.mean([d["teacher_vs_packed_b200_sanity"]["top1_pct"] for d in docs])),
            "tv95": float(np.mean([d["teacher_vs_packed_b200_sanity"]["tv95"] for d in docs])),
            "same_engine_teacher_ppl": _safe_exp_ppl(ts_se_nll),
            "packed_b200_teacher_ppl": _safe_exp_ppl(b2_t_nll),
            "p_cov_pct": float(np.mean([d["teacher_vs_packed_b200_sanity"]["p_cov_pct"] for d in docs])),
            "q_cov_pct": float(np.mean([d["teacher_vs_packed_b200_sanity"]["q_cov_pct"] for d in docs])),
        },
    }

    nat_docs = [d for d in docs if "vs_native_flare_tp4" in d]
    if nat_docs:
        nkls = [d["vs_native_flare_tp4"]["kl_lumped"] for d in nat_docs]
        out["vs_native_flare_tp4"] = {
            "n_docs": len(nat_docs),
            "kl_lumped": float(np.mean(nkls)),
            "kl_lumped_ci95": list(bootstrap_ci(nkls, n_boot=n_boot, seed=seed)),
            "kl_renorm": float(np.mean([d["vs_native_flare_tp4"]["kl_renorm"] for d in nat_docs])),
            "top1_pct": float(np.mean([d["vs_native_flare_tp4"]["top1_pct"] for d in nat_docs])),
            "tv95": float(np.mean([d["vs_native_flare_tp4"]["tv95"] for d in nat_docs])),
        }
        tnkls = [d["teacher_vs_native_flare_tp4_sanity"]["kl_lumped"] for d in nat_docs]
        out["teacher_vs_native_flare_tp4_sanity"] = {
            "n_docs": len(nat_docs),
            "kl_lumped": float(np.mean(tnkls)),
            "kl_lumped_ci95": list(bootstrap_ci(tnkls, n_boot=n_boot, seed=seed)),
            "top1_pct": float(np.mean([d["teacher_vs_native_flare_tp4_sanity"]["top1_pct"] for d in nat_docs])),
            "tv95": float(np.mean([d["teacher_vs_native_flare_tp4_sanity"]["tv95"] for d in nat_docs])),
        }
    return out


def summarize_lil_suite(
    doc_records: Sequence[Mapping[str, Any]],
    suite_name: str,
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize one LIL yardstick suite including `by_domain` or `easy_subset`/`hard_subset`."""
    summary = {"suite": suite_name, **_aggregate_subset(doc_records, n_boot=n_boot, seed=seed)}
    domains = sorted({str(d["domain"]) for d in doc_records if "domain" in d})
    if domains:
        summary["by_domain"] = {
            dom: _aggregate_subset([d for d in doc_records if d.get("domain") == dom], n_boot=n_boot, seed=seed)
            for dom in domains
        }
    else:
        easy = [d for d in doc_records if float(d["full_doc_ppl"]) <= 4.5]
        hard = [d for d in doc_records if float(d["full_doc_ppl"]) > 4.5]
        if easy:
            summary["easy_subset"] = _aggregate_subset(easy, n_boot=n_boot, seed=seed)
        if hard:
            summary["hard_subset"] = _aggregate_subset(hard, n_boot=n_boot, seed=seed)
    return summary


# ---------------------------------------------------------------------------
# Engine Mode A: Direct `MatchedDS41StreamingEngine` Window-by-Window API
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_lil_suite_with_engines(
    teacher_engine: MatchedDS41StreamingEngine,
    student_engine: MatchedDS41StreamingEngine,
    docs: Sequence[Mapping[str, Any]],
    *,
    suite_name: str,
    native_ref_suite: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    max_pos: int | None = None,
    bootstrap_resamples: int = 4000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, torch.Tensor]], dict[str, dict[str, torch.Tensor]]]:
    """Evaluate one LIL suite directly via `MatchedDS41StreamingEngine` instances (window-outer)."""
    t0 = time.time()
    pg = student_engine.vocab_pg
    vocab_limit = int(student_engine.schema.vocab_size)

    doc_records: list[dict[str, Any]] = []
    stu_logq: dict[str, dict[str, torch.Tensor]] = {}
    tea_logq: dict[str, dict[str, torch.Tensor]] = {}

    for doc in docs:
        ids, pos, gt, top_ids = validate_doc_position_alignment(doc, max_pos=max_pos)
        t_out = teacher_engine.forward_window(ids)
        s_out = student_engine.forward_window(ids)
        pos_dev = pos.to(device=t_out["logits"].device)
        t_logits_pos = t_out["logits"].index_select(0, pos_dev)
        s_logits_pos = s_out["logits"].index_select(0, pos_dev)

        scored = score_positions_full_vocab_fp64(
            s_logits_pos, t_logits_pos, top_ids, gt, pg=pg, vocab_limit=vocab_limit
        )
        dname = str(doc["doc_name"])
        n_entry = native_ref_suite.get(dname) if native_ref_suite is not None else None
        rec, s_lq, t_lq = _build_doc_record(doc, scored, native_ref_entry=n_entry)
        doc_records.append(rec)
        stu_logq[dname] = s_lq
        tea_logq[dname] = t_lq

    summary = summarize_lil_suite(doc_records, suite_name, n_boot=bootstrap_resamples, seed=seed)
    summary["wall_sec"] = round(time.time() - t0, 2)
    summary["engine_mode"] = "window"
    return summary, doc_records, stu_logq, tea_logq


# ---------------------------------------------------------------------------
# Engine Mode B: Layer-Outer / Doc-Inner EP=8 Streaming Across All Suites
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_lil_suites_streaming(
    model_dir: str | Path,
    suites_docs: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    v3_dir: str | Path | None = None,
    native_ref: Mapping[str, Mapping[str, Mapping[str, torch.Tensor]]] | None = None,
    layer_ids: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
    tp_size: int = 2,
    pg: dist.ProcessGroup | None = None,
    max_pos: int | None = None,
    bootstrap_resamples: int = 4000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, torch.Tensor]]], dict[str, dict[str, dict[str, torch.Tensor]]]]:
    """Layer-outer / doc-inner EP=8 streaming zero-floor evaluator across one or more LIL suites.

    Deduplicates unique `input_ids` sequences across all requested suites (so e.g. `2k_prefill_s16`,
    `8k_prefill_s64`, and `ood_raw_text` share one single 40-layer pass!), loading every layer's
    teacher and student weights (including `qad.dense.*` / `qad.param.*` / `final_norm` overrides)
    EXACTLY ONCE TOTAL.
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

    # Validate all documents up-front and deduplicate unique token sequences.
    unique_ids: list[torch.Tensor] = []
    seq_key_to_uid: dict[bytes, int] = {}
    suite_plan: dict[str, list[tuple[Mapping[str, Any], int, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}

    for sname, docs in suites_docs.items():
        if not docs:
            continue
        plan_list: list[tuple[Mapping[str, Any], int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for doc in docs:
            ids, pos, gt, top_ids = validate_doc_position_alignment(doc, max_pos=max_pos)
            key = ids.to(torch.int32).contiguous().numpy().tobytes()
            uid = seq_key_to_uid.get(key)
            if uid is None:
                uid = len(unique_ids)
                seq_key_to_uid[key] = uid
                unique_ids.append(ids)
            plan_list.append((doc, uid, pos, gt, top_ids))
        suite_plan[sname] = plan_list

    n_unique = len(unique_ids)
    if n_unique == 0:
        raise ValueError("No documents found in requested LIL yardstick suites")
    seq_lens = [int(ids.shape[0]) for ids in unique_ids]

    engram_layout = EngramLayout.from_schema(schema) if schema.has_full_ds41_arch else None
    engram_hasher = DS41NgramHasher(loader.ckpt_dir, schema, engram_layout) if engram_layout is not None else None

    # Rank 0 owns CPU hidden-state buffers (zero 8x host RAM duplication).
    h_t_cpu: list[torch.Tensor] | None = [] if rank == 0 else None
    h_s_cpu: list[torch.Tensor] | None = [] if rank == 0 else None
    pm_t_cpu: list[torch.Tensor] | None = ([] if schema.has_full_ds41_arch else None) if rank == 0 else None
    pm_s_cpu: list[torch.Tensor] | None = ([] if schema.has_full_ds41_arch else None) if rank == 0 else None

    if rank == 0:
        assert h_t_cpu is not None and h_s_cpu is not None
        emb = loader.load_embeddings_and_head(device="cpu")["embed"].to(store_dt)
        for ids in unique_ids:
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

    states_t_cpu: list[SharedAttnState] = [SharedAttnState() for _ in range(n_unique)]
    states_s_cpu: list[SharedAttnState] = [SharedAttnState() for _ in range(n_unique)]
    my_eids = [e for e in range(schema.num_experts) if e % world_size == rank]
    qad_override_layers = 0

    for idx_l, lid in enumerate(lids):
        t_l0 = time.time()
        eng_layer_idx = (
            engram_hasher.layout.layer_ids.index(lid)
            if (engram_hasher is not None and lid in engram_hasher.layout.layer_ids)
            else -1
        )

        # --- 1. Teacher pass across all unique docs ---
        t_dense = loader.load_layer_full_dense(lid, device=dev, out_dtype=mat_dt)
        t_experts_packed = loader.load_layer_routed_experts_packed_mxfp4(lid, expert_ids=my_eids, device=dev)

        for uid in range(n_unique):
            s_len = seq_lens[uid]
            h_shape = (1, s_len, schema.hc_mult, schema.hidden_size) if schema.has_full_ds41_arch else (1, s_len, schema.hidden_size)
            st_dev = _move_shared_attn_state_sync(states_t_cpu[uid], dev)
            eng_h = (
                engram_hasher.compute_hashes(unique_ids[uid].unsqueeze(0))[:, :, eng_layer_idx, :]
                if (eng_layer_idx >= 0 and engram_hasher is not None)
                else None
            )
            h_w = _bcast_window_tensor(h_t_cpu, uid, h_shape, mat_dt, dev, pg if use_pg else None, rank)
            pm_w = (
                _bcast_window_tensor(pm_t_cpu, uid, (1, s_len, schema.hc_mult), torch.float32, dev, pg if use_pg else None, rank)
                if schema.has_full_ds41_arch
                else None
            )
            ctx = _call_run_ds41_layer_pre_ffn(
                h_w, pm_w, lid, t_dense, st_dev, schema, loader=loader, engram_hash_ids_layer=eng_h, ep_group=pg if use_pg else None
            )
            y_moe, _ = run_ds41_moe_ep(
                ctx.x_ffn, t_dense, t_experts_packed, schema, experts_are_packed=True, ep_group=pg if use_pg else None, compute_dtype=mat_dt
            )
            h_next, pm_next = run_ds41_layer_post_ffn(y_moe, ctx, schema)
            states_t_cpu[uid] = _move_shared_attn_state_sync(st_dev, "cpu")
            if rank == 0:
                assert h_t_cpu is not None
                h_t_cpu[uid] = h_next.to(device="cpu", dtype=store_dt).contiguous()
                if pm_t_cpu is not None and pm_next is not None:
                    pm_t_cpu[uid] = pm_next.to(device="cpu", dtype=torch.float32).contiguous()

        # --- 2. Student pass across all unique docs ---
        if v3_path is None:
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
                v3_path, lid, tp_size=tp_size, expert_ids=my_eids, device=dev, out_dtype=mat_dt
            )
            s_dense = loader.load_layer_full_dense(lid, device=dev, out_dtype=mat_dt, dense_s0_overrides=dense_s0)
            if _apply_v3_qad_overrides(s_dense, v3_path, lid, tp_size=tp_size, dense_s0_map=dense_s0, device=dev):
                qad_override_layers += 1
            s_packed = False

        for uid in range(n_unique):
            s_len = seq_lens[uid]
            h_shape = (1, s_len, schema.hc_mult, schema.hidden_size) if schema.has_full_ds41_arch else (1, s_len, schema.hidden_size)
            st_dev = _move_shared_attn_state_sync(states_s_cpu[uid], dev)
            eng_h = (
                engram_hasher.compute_hashes(unique_ids[uid].unsqueeze(0))[:, :, eng_layer_idx, :]
                if (eng_layer_idx >= 0 and engram_hasher is not None)
                else None
            )
            h_w = _bcast_window_tensor(h_s_cpu, uid, h_shape, mat_dt, dev, pg if use_pg else None, rank)
            pm_w = (
                _bcast_window_tensor(pm_s_cpu, uid, (1, s_len, schema.hc_mult), torch.float32, dev, pg if use_pg else None, rank)
                if schema.has_full_ds41_arch
                else None
            )
            ctx = _call_run_ds41_layer_pre_ffn(
                h_w, pm_w, lid, s_dense, st_dev, schema, loader=loader, engram_hash_ids_layer=eng_h, ep_group=pg if use_pg else None
            )
            y_moe, _ = run_ds41_moe_ep(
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
            h_next, pm_next = run_ds41_layer_post_ffn(y_moe, ctx, schema)
            states_s_cpu[uid] = _move_shared_attn_state_sync(st_dev, "cpu")
            if rank == 0:
                assert h_s_cpu is not None
                h_s_cpu[uid] = h_next.to(device="cpu", dtype=store_dt).contiguous()
                if pm_s_cpu is not None and pm_next is not None:
                    pm_s_cpu[uid] = pm_next.to(device="cpu", dtype=torch.float32).contiguous()

        del s_experts, s_dense, sc_u, sc_v
        if v3_path is None:
            del t_experts_packed, t_dense
        if use_pg:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dist.barrier(group=pg)

        if rank == 0 and (idx_l == 0 or (idx_l + 1) % 5 == 0 or idx_l + 1 == len(lids)):
            peak_gib = (torch.cuda.max_memory_allocated(dev) / float(1 << 30)) if dev.type == "cuda" else 0.0
            print(
                f"[lil-zf] layer={idx_l + 1}/{len(lids)} (id={lid}) unique_docs={n_unique} "
                f"elapsed={time.time() - t_l0:.1f}s peak_vram={peak_gib:.2f}GiB",
                flush=True,
            )

    # --- 3. Final Norm + Vocab-Sharded LM Head at Exact Pack Positions + FP64 Metrics ---
    top = loader.load_embeddings_and_head(device=dev)
    t_final_norm = top.get("norm")
    if t_final_norm is not None:
        t_final_norm = t_final_norm.to(torch.float32)
    s_final_norm = t_final_norm
    final_norm_overridden = False
    if v3_path is not None and lids:
        qad_fn = _load_v3_final_norm_override(v3_path, lids[-1], tp_size=tp_size, device=dev)
        if qad_fn is not None and (s_final_norm is None or qad_fn.shape == s_final_norm.shape):
            s_final_norm = qad_fn
            final_norm_overridden = True

    head_full = top["head"].to(torch.float32)
    orig_vocab = int(head_full.shape[0])
    if use_pg:
        v_chunk = (orig_vocab + world_size - 1) // world_size
        v_pad = v_chunk * world_size - orig_vocab
        if v_pad > 0:
            head_full = F.pad(head_full, (0, 0, 0, v_pad))
        head_shard = head_full[rank * v_chunk : (rank + 1) * v_chunk].contiguous()
    else:
        head_shard = head_full
    del top, head_full

    suites_out: dict[str, Any] = {}
    all_stu_logq: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    all_tea_logq: dict[str, dict[str, dict[str, torch.Tensor]]] = {}

    for sname, plan_list in suite_plan.items():
        doc_records: list[dict[str, Any]] = []
        stu_logq: dict[str, dict[str, torch.Tensor]] = {}
        tea_logq: dict[str, dict[str, torch.Tensor]] = {}
        nref_suite = native_ref.get(sname) if native_ref is not None else None

        for doc, uid, pos, gt, top_ids in plan_list:
            n_pos = int(pos.numel())
            pos_shape = (1, n_pos, schema.hc_mult, schema.hidden_size) if schema.has_full_ds41_arch else (1, n_pos, schema.hidden_size)
            ht_sel = (
                h_t_cpu[uid][:, pos].to(device=dev, dtype=mat_dt).contiguous()
                if (rank == 0 and h_t_cpu is not None)
                else torch.empty(pos_shape, dtype=mat_dt, device=dev)
            )
            hs_sel = (
                h_s_cpu[uid][:, pos].to(device=dev, dtype=mat_dt).contiguous()
                if (rank == 0 and h_s_cpu is not None)
                else torch.empty(pos_shape, dtype=mat_dt, device=dev)
            )
            if use_pg:
                dist.broadcast(ht_sel, src=0, group=pg)
                dist.broadcast(hs_sel, src=0, group=pg)

            if schema.has_full_ds41_arch:
                pm_shape = (1, n_pos, schema.hc_mult)
                pmt_sel: torch.Tensor | None = (
                    pm_t_cpu[uid][:, pos].to(device=dev, dtype=torch.float32).contiguous()
                    if (rank == 0 and pm_t_cpu is not None)
                    else torch.empty(pm_shape, dtype=torch.float32, device=dev)
                )
                pms_sel: torch.Tensor | None = (
                    pm_s_cpu[uid][:, pos].to(device=dev, dtype=torch.float32).contiguous()
                    if (rank == 0 and pm_s_cpu is not None)
                    else torch.empty(pm_shape, dtype=torch.float32, device=dev)
                )
                if use_pg:
                    assert pmt_sel is not None and pms_sel is not None
                    dist.broadcast(pmt_sel, src=0, group=pg)
                    dist.broadcast(pms_sel, src=0, group=pg)
            else:
                pmt_sel = None
                pms_sel = None

            t_logits_pos = run_ds41_final_head(ht_sel, pmt_sel, t_final_norm, head_shard, schema).squeeze(0)
            s_logits_pos = run_ds41_final_head(hs_sel, pms_sel, s_final_norm, head_shard, schema).squeeze(0)

            scored = score_positions_full_vocab_fp64(
                s_logits_pos, t_logits_pos, top_ids, gt, pg=pg if use_pg else None, vocab_limit=orig_vocab
            )
            dname = str(doc["doc_name"])
            n_entry = nref_suite.get(dname) if nref_suite is not None else None
            rec, s_lq, t_lq = _build_doc_record(doc, scored, native_ref_entry=n_entry)
            doc_records.append(rec)
            stu_logq[dname] = s_lq
            tea_logq[dname] = t_lq

        summary = summarize_lil_suite(doc_records, sname, n_boot=bootstrap_resamples, seed=seed)
        summary["engine_mode"] = "streaming"
        summary["qad_override_layers"] = qad_override_layers
        summary["final_norm_overridden"] = final_norm_overridden
        suites_out[sname] = {"summary": summary, "docs": doc_records}
        all_stu_logq[sname] = stu_logq
        all_tea_logq[sname] = tea_logq

    del head_shard, t_final_norm, s_final_norm
    result = {
        "schema": "trellismx.v2.lil-yardstick-zerofloor.v1",
        "elapsed_total_s": round(time.time() - t0_all, 2),
        "n_layers": len(lids),
        "n_unique_docs": n_unique,
        "qad_override_layers": qad_override_layers,
        "final_norm_overridden": final_norm_overridden,
        "suites": suites_out,
    }
    return result, all_stu_logq, all_tea_logq


# ---------------------------------------------------------------------------
# Pack Loading & CLI
# ---------------------------------------------------------------------------

def load_lil_packs(
    pack_paths: Sequence[str | Path],
    *,
    suites_filter: Sequence[str] | None = None,
    all_suites: bool = False,
    max_docs: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """Load one or more LIL `.pt` packs and select requested suites cleanly."""
    wanted = set(suites_filter) if suites_filter else None
    out: dict[str, list[dict[str, Any]]] = {}
    for p_raw in pack_paths:
        p = Path(p_raw)
        if not p.is_file():
            raise FileNotFoundError(f"LIL yardstick pack not found: {p}")
        pack = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(pack, dict):
            raise TypeError(f"Expected dict of suites in {p}, got {type(pack)}")
        for sname, docs in pack.items():
            if not isinstance(docs, list):
                continue
            if wanted is not None:
                if sname not in wanted:
                    continue
            elif (not all_suites) and (sname not in DEFAULT_PREFILL_SUITES):
                # Default to prefill suites (2k_prefill_s16, 8k_prefill_s64, ood_raw_text) unless all_suites is requested.
                if any(k in pack for k in DEFAULT_PREFILL_SUITES):
                    continue
            sel_docs = list(docs[:max_docs]) if max_docs > 0 else list(docs)
            out[sname] = sel_docs
    return out


def _print_suite_report(name: str, sname: str, summary: Mapping[str, Any]) -> None:
    fv = summary["same_engine_full_vocab"]
    st = summary["same_engine_top128_lumped"]
    b2 = summary["vs_packed_b200_teacher"]
    ts = summary["teacher_vs_packed_b200_sanity"]

    print(
        f"\n[{name}] {sname} ({summary['n_docs']} docs, {summary['total_pos']} pos):\n"
        f"  (a) Same-Engine Full-Vocab : KL={fv['kl']:.5f} [{fv['kl_ci95'][0]:.5f}, {fv['kl_ci95'][1]:.5f}] | "
        f"Top1={fv['top1_pct']:.2f}% | TV95={fv['tv95']:.5f} | "
        f"PPL={fv['student_ppl']:.3f} (teacher {fv['teacher_ppl']:.3f}, ratio {fv['ppl_ratio']:.4f})\n"
        f"  (b) Same-Engine Top128 LIL : KL={st['kl_lumped']:.5f} [{st['kl_lumped_ci95'][0]:.5f}, {st['kl_lumped_ci95'][1]:.5f}] | "
        f"Top1={st['top1_pct']:.2f}% | TV95={st['tv95']:.5f} | cov P={st['p_cov_pct']:.2f}% Q={st['q_cov_pct']:.2f}%\n"
        f"  (c) vs Packed B200 Teacher : KL={b2['kl_lumped']:.5f} [{b2['kl_lumped_ci95'][0]:.5f}, {b2['kl_lumped_ci95'][1]:.5f}] | "
        f"Top1={b2['top1_pct']:.2f}% | TV95={b2['tv95']:.5f} | "
        f"PPL={b2['stu_ppl']:.3f} (B200 {b2['teacher_ppl']:.3f})\n"
        f"      Teacher-vs-B200 Sanity : KL={ts['kl_lumped']:.5f} [{ts['kl_lumped_ci95'][0]:.5f}, {ts['kl_lumped_ci95'][1]:.5f}] | "
        f"Top1={ts['top1_pct']:.2f}% | PPL={ts['same_engine_teacher_ppl']:.3f} vs B200 {ts['packed_b200_teacher_ppl']:.3f}",
        flush=True,
    )
    if "vs_native_flare_tp4" in summary:
        vn = summary["vs_native_flare_tp4"]
        tn = summary["teacher_vs_native_flare_tp4_sanity"]
        print(
            f"      vs Native FLARE TP4    : KL={vn['kl_lumped']:.5f} [{vn['kl_lumped_ci95'][0]:.5f}, {vn['kl_lumped_ci95'][1]:.5f}] | "
            f"Top1={vn['top1_pct']:.2f}% | TV95={vn['tv95']:.5f} "
            f"(Teacher-vs-TP4 sanity KL={tn['kl_lumped']:.5f}, Top1={tn['top1_pct']:.2f}%)",
            flush=True,
        )
    if "by_domain" in summary:
        for dom, dv in summary["by_domain"].items():
            dfv = dv["same_engine_full_vocab"]
            dst = dv["same_engine_top128_lumped"]
            db2 = dv["vs_packed_b200_teacher"]
            print(
                f"    domain {dom:12s} ({dv['n_docs']} docs): "
                f"full_KL={dfv['kl']:.5f} | top128_KL={dst['kl_lumped']:.5f} | "
                f"vs_B200_KL={db2['kl_lumped']:.5f} | Top1={dfv['top1_pct']:.2f}% | "
                f"PPL={dfv['student_ppl']:.3f} (tea {dfv['teacher_ppl']:.3f})",
                flush=True,
            )
    else:
        for sub_key, label in (("easy_subset", "easy (PPL<=4.5)"), ("hard_subset", "hard (PPL>4.5) ")):
            if sub_key in summary:
                sv = summary[sub_key]
                sfv = sv["same_engine_full_vocab"]
                sst = sv["same_engine_top128_lumped"]
                sb2 = sv["vs_packed_b200_teacher"]
                print(
                    f"    {label} ({sv['n_docs']:2d} docs): "
                    f"full_KL={sfv['kl']:.5f} | top128_KL={sst['kl_lumped']:.5f} | "
                    f"vs_B200_KL={sb2['kl_lumped']:.5f} | Top1={sfv['top1_pct']:.2f}%",
                    flush=True,
                )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-floor distributed evaluator for LIL DeepSeek-V4.1-Flash-1214 yardstick packs."
    )
    p.add_argument("--name", default="trellismx_v2", help="Run label recorded in output JSON and stdout.")
    p.add_argument("--model-dir", required=True, help="Path to native DeepSeek-V4.1-Flash-1214 checkpoint.")
    p.add_argument(
        "--v3-dir",
        default="",
        help="Path to TrellisMX v2 Step-0 PTQ or post-QAD student checkpoint (empty = teacher vs teacher zero-floor).",
    )
    p.add_argument(
        "--packs",
        default=f"{DEFAULT_REF_PACK},{DEFAULT_OOD_PACK}",
        help="Comma-separated paths to LIL yardstick packs (default: ref_1214_eval_pack.pt,ood_raw_text_15doc_pack.pt).",
    )
    p.add_argument("--pack", default="", help="Optional single pack path override (supersedes --packs if set).")
    p.add_argument(
        "--native-ref",
        default=str(DEFAULT_NATIVE_REF),
        help="Optional path to native_1214_mxfp4_flare_tp4.logq.pt for cross-engine Native TP4 comparison.",
    )
    p.add_argument(
        "--suites",
        default="",
        help="Optional comma-separated suite filter (default: 2k_prefill_s16,8k_prefill_s64,ood_raw_text).",
    )
    p.add_argument("--all-suites", action="store_true", help="Include decode1 suites when --suites is omitted.")
    p.add_argument("--tp-size", type=int, default=2, help="Student checkpoint TP degree (default: 2).")
    p.add_argument("--smoke-layers", type=int, default=0, help="Limit evaluation to first N layers (0 = all layers).")
    p.add_argument("--max-docs", type=int, default=0, help="Optional cap on docs per suite (0 = all docs).")
    p.add_argument("--max-pos", type=int, default=0, help="Optional cap on positions per doc (0 = all positions).")
    p.add_argument("--engine-mode", choices=["streaming", "window"], default="streaming")
    p.add_argument("--bootstrap-resamples", type=int, default=4000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-check-zero-floor", action="store_true", help="Force teacher==student and assert exact 0.0 KL.")
    p.add_argument("--out", default="", help="Output JSON report path (also writes <out>.student.logq.pt unless --no-save-logq).")
    p.add_argument("--no-save-logq", action="store_true", help="Skip saving .logq.pt files alongside --out.")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    faulthandler.enable(all_threads=True)
    args = build_arg_parser().parse_args(argv)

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
        pg = dist.group.WORLD
    else:
        rank = 0
        pg = None

    try:
        pack_list = [args.pack] if args.pack else [x.strip() for x in args.packs.split(",") if x.strip()]
        suites_filter = [s.strip() for s in args.suites.split(",") if s.strip()] if args.suites else None
        suites_docs = load_lil_packs(
            pack_list, suites_filter=suites_filter, all_suites=args.all_suites, max_docs=args.max_docs
        )
        native_ref = None
        if args.native_ref and os.path.isfile(args.native_ref):
            native_ref = torch.load(args.native_ref, map_location="cpu", weights_only=False)

        loader = DS41ShardLoader(args.model_dir)
        n_layers = args.smoke_layers if args.smoke_layers > 0 else loader.schema.num_layers
        layer_ids = list(range(min(n_layers, loader.schema.num_layers)))
        v3_arg = None if (args.self_check_zero_floor or not args.v3_dir) else args.v3_dir
        max_pos = args.max_pos if args.max_pos > 0 else None

        if args.engine_mode == "window":
            t0 = time.time()
            teacher_eng = MatchedDS41StreamingEngine(
                args.model_dir, v3_dir=None, layer_ids=layer_ids, device=device, tp_size=args.tp_size, vocab_pg=pg
            )
            student_eng = (
                teacher_eng
                if v3_arg is None
                else MatchedDS41StreamingEngine(
                    args.model_dir, v3_dir=v3_arg, layer_ids=layer_ids, device=device, tp_size=args.tp_size, vocab_pg=pg
                )
            )
            suites_out: dict[str, Any] = {}
            stu_logq: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
            tea_logq: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
            for sname, docs in suites_docs.items():
                nref_s = native_ref.get(sname) if native_ref is not None else None
                summ, drecs, slq, tlq = evaluate_lil_suite_with_engines(
                    teacher_eng,
                    student_eng,
                    docs,
                    suite_name=sname,
                    native_ref_suite=nref_s,
                    max_pos=max_pos,
                    bootstrap_resamples=args.bootstrap_resamples,
                    seed=args.seed,
                )
                suites_out[sname] = {"summary": summ, "docs": drecs}
                stu_logq[sname] = slq
                tea_logq[sname] = tlq
            result: dict[str, Any] = {
                "schema": "trellismx.v2.lil-yardstick-zerofloor.v1",
                "elapsed_total_s": round(time.time() - t0, 2),
                "n_layers": len(layer_ids),
                "suites": suites_out,
            }
        else:
            result, stu_logq, tea_logq = evaluate_lil_suites_streaming(
                args.model_dir,
                suites_docs,
                v3_dir=v3_arg,
                native_ref=native_ref,
                layer_ids=layer_ids,
                device=device,
                tp_size=args.tp_size,
                pg=pg,
                max_pos=max_pos,
                bootstrap_resamples=args.bootstrap_resamples,
                seed=args.seed,
            )

        result["name"] = args.name
        result["model_dir"] = str(args.model_dir)
        result["v3_dir"] = str(v3_arg) if v3_arg is not None else None
        result["packs"] = [str(p) for p in pack_list]
        result["self_check_zero_floor"] = bool(args.self_check_zero_floor)

        if args.self_check_zero_floor:
            for sname, sdata in result["suites"].items():
                summ = sdata["summary"]
                fv_kl = float(summ["same_engine_full_vocab"]["kl"])
                st_kl = float(summ["same_engine_top128_lumped"]["kl_lumped"])
                t1 = float(summ["same_engine_full_vocab"]["top1_pct"])
                if fv_kl != 0.0 or st_kl != 0.0 or t1 != 100.0:
                    raise RuntimeError(
                        f"Zero-floor self-check FAILED on {sname}: "
                        f"full_kl={fv_kl}, top128_kl={st_kl}, top1={t1}%"
                    )

        if rank == 0:
            for sname, sdata in result["suites"].items():
                _print_suite_report(args.name, sname, sdata["summary"])
            if args.out:
                out_p = Path(args.out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
                tmp_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_p, out_p)
                if not args.no_save_logq:
                    torch.save(stu_logq, str(out_p) + ".student.logq.pt")
                    torch.save(tea_logq, str(out_p) + ".teacher.logq.pt")
                print(f"\n[lil-zf] Wrote {out_p} (elapsed={result['elapsed_total_s']:.1f}s)", flush=True)
        if use_dist:
            dist.barrier(group=pg)
    finally:
        if use_dist and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
