#!/usr/bin/env python3
"""Distributed 8x H100 CLI entrypoint for 64-step & 192-step windowed discrete QAD and A/B gate.

Verifies `spec/npk2_lock.json`, initializes CPU-pinned int8 dW master storage via
`PinnedInt8MasterStore` (local NUMA-bound, 1.582 GiB/GPU/layer at 40L 543.6B), executes
windowed half2 re-Viterbi + 12-bit ring-seam excursion-split exact FP32 `tau=0.05` Schmitt
hysteresis via `DiscreteWindowedQADEngine` (with CPU parity fallback for non-CUDA smoke tests),
logs structured JSONL telemetry, evaluates the equal-GPU-hour 64-step & 192-step A/B adoption gate
via `qad.discrete_ab_gate.evaluate_discrete_ab_gate`, and atomically writes the selected post-Step-5
checkpoint pointer (`ENABLE_DISCRETE_FLIPS` vs `KEEP_CONTINUOUS_ONLY`).
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import math
import os
from pathlib import Path
import re
import resource
import sys
import time
from typing import Any, Literal, Mapping, Sequence

faulthandler.enable()

import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from encoder import npk2_spec
from qad.discrete_ab_gate import (
    ArmEvaluation,
    GateThresholds,
    evaluate_discrete_ab_gate,
)
from qad.discrete_windowed_qad import (
    DiscreteQADConfig,
    DiscreteWindowedQADEngine,
    LayerStepTelemetry,
    PinnedInt8MasterStore,
    TILE_STEPS,
    TILE_WEIGHTS,
    _expand_row_vec_for_n4k64,
    compute_543b_host_ram_ledger,
    excursion_split_hysteresis_tile,
    pack_symbols_to_bit_ring,
    post_flip_llvq_s0_refit,
    resolve_rate_profile,
    tile_tensor_n4_k64,
    unpack_bit_ring_to_symbols,
    untile_tensor_n4_k64,
)
from qad.run_wave1_qad import (
    append_metrics_jsonl,
    atomic_write_json,
    build_ds41_v2_config_from_checkpoint,
    destroy_distributed_context,
    export_student_checkpoint,
    init_distributed_context,
    load_eval_panel_samples,
    load_lm_head_weight_from_ds41_checkpoint,
    load_qad_blend_pools,
    load_split_windows,
    load_student_from_v3_or_qad_dir,
    maybe_create_engram_provider,
    populate_teacher_from_ds41_checkpoint,
    select_hmse_layers,
    utc_now_iso,
    verify_and_load_lock,
)
from qad.student_ds41_v2 import (
    CachedTeacherRunner,
    RATE_BY_CODE,
    DeepSeekV41TrellisV2Student,
    OnlineTeacherRunner,
    decode_npk2_tiles_ref,
    encode_matrix_to_npk2_greedy,
)
from qad.tiled_kl_cce import tiled_kl_and_smooth_nucleus_tv
from qad.wave1_continuous_qad import (
    Wave1Sample,
    build_wave1_microbatch_schedule,
    evaluate_windows_kld,
    fetch_teacher_group_batch,
    pack_equal_seqlen_microbatches,
)


_MATRIX_SPECS = (
    (0, "gate_proj", "s0_gate"),
    (1, "up_proj", "s0_up"),
    (2, "down_proj", "s0_down"),
)


_PROJ_BY_ID: tuple[str, str, str] = ("gate_proj", "up_proj", "down_proj")


def _register_student_shards_into_master_store(
    student: DeepSeekV41TrellisV2Student,
    store: PinnedInt8MasterStore,
    *,
    bit_mode: str,
) -> list[tuple[int, str]]:
    """Register heterogeneous per-rate, per-TP-chunk routed expert shards losslessly (zero rate collapse)."""
    del bit_mode  # Codes are registered bit-exact as stored on student; never re-encoded!
    layer_order: list[tuple[int, str]] = []
    for lid, blk in enumerate(student.layers):
        ffn = blk.ffn
        n_chunks = int(ffn.tp_chunks)
        chunk_inter = int(ffn.chunk_inter)
        tile_layout = str(ffn.tile_layout)

        for m_idx, m_name, _ in _MATRIX_SPECS:
            rows_e = chunk_inter if m_idx in (0, 1) else ffn.hidden
            cols_e = ffn.hidden if m_idx in (0, 1) else chunk_inter

            for tp_c in range(n_chunks):
                c_lo = tp_c * chunk_inter
                c_hi = c_lo + chunk_inter
                buckets: dict[int, list[int]] = {}
                packed_by_e: dict[int, torch.Tensor] = {}

                for e_loc in range(ffn.n_local_experts):
                    if n_chunks == 1:
                        rc = int(ffn.rate_table[e_loc, m_idx].item())
                        raw_p = getattr(ffn, f"npk2_m{m_idx}_e{e_loc}")
                    else:
                        assert ffn.rate_table_tp is not None
                        rc = int(ffn.rate_table_tp[e_loc, tp_c, m_idx].item())
                        raw_p = getattr(ffn, f"npk2_m{m_idx}_e{e_loc}_c{tp_c}")
                    buckets.setdefault(rc, []).append(e_loc)
                    packed_by_e[e_loc] = raw_p.detach().cpu().contiguous()

                for rc in sorted(buckets.keys()):
                    bucket_eids = buckets[rc]
                    rate_id = RATE_BY_CODE[rc].rate_id
                    shard_name = f"{m_name}_tp{tp_c}_{rate_id}"
                    packed_all = torch.cat([packed_by_e[e] for e in bucket_eids], dim=0).contiguous()

                    if m_idx == 0:
                        s0_bucket = ffn.s0_gate[bucket_eids, c_lo:c_hi].detach().cpu().to(torch.float32)
                    elif m_idx == 1:
                        s0_bucket = ffn.s0_up[bucket_eids, c_lo:c_hi].detach().cpu().to(torch.float32)
                    else:
                        if n_chunks > 1 and ffn.s0_down_tp is not None:
                            s0_bucket = ffn.s0_down_tp[bucket_eids, tp_c, :].detach().cpu().to(torch.float32)
                        else:
                            s0_bucket = ffn.s0_down[bucket_eids, :].detach().cpu().to(torch.float32)

                    store.register_shard(
                        layer_id=lid,
                        matrix_name=shard_name,
                        rate_id=rate_id,
                        num_local_experts=len(bucket_eids),
                        expert_offset=ffn.expert_start + int(bucket_eids[0]),
                        rows_per_expert=rows_e,
                        cols=cols_e,
                        packed_codes=packed_all,
                        s0=s0_bucket,
                        local_expert_ids=bucket_eids,
                        tp_chunk_idx=tp_c,
                        tile_layout=tile_layout,
                    )
                    layer_order.append((lid, shard_name))
    return layer_order


def _quantize_rowwise_int8_gpu(g_gpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D expert gradient on GPU to per-row symmetric int8 + FP32 scale."""
    g_f32 = g_gpu if g_gpu.dtype == torch.float32 else g_gpu.float()
    row_scale = g_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / 127.0
    q_i8 = torch.round(g_f32 / row_scale).clamp_(-127.0, 127.0).to(torch.int8)
    return q_i8, row_scale


def _pack_rowwise_int8_grad(g_gpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D expert gradient on GPU and copy to fresh CPU tensors (4x smaller host RAM)."""
    q_i8, row_scale = _quantize_rowwise_int8_gpu(g_gpu)
    return (
        q_i8.to(device="cpu", non_blocking=False).contiguous(),
        row_scale.to(device="cpu", non_blocking=False).contiguous(),
    )


def _try_malloc_trim() -> None:
    """Ask glibc to return free heap arena pages to the OS after large CPU dict clears."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _freeze_non_s0_params_for_discrete_qad(student: DeepSeekV41TrellisV2Student) -> dict[str, bool]:
    """Freeze all non-expert dense weights during discrete QAD, keeping only expert `s0` trainable so
    backward flows cleanly through every `_NPK2ExpertMatmulFn` without computing unused dense `dL/dW`."""
    saved: dict[str, bool] = {}
    for name, p in student.named_parameters():
        saved[name] = bool(p.requires_grad)
        is_expert_s0 = (".ffn.s0_gate" in name) or (".ffn.s0_up" in name) or (".ffn.s0_down" in name)
        p.requires_grad_(is_expert_s0)
    return saved


def _restore_param_requires_grad(student: DeepSeekV41TrellisV2Student, saved: Mapping[str, bool]) -> None:
    for name, p in student.named_parameters():
        if name in saved:
            p.requires_grad_(saved[name])


def _compute_routed_expert_gradients_accum(
    student: DeepSeekV41TrellisV2Student,
    teacher_runner: OnlineTeacherRunner | CachedTeacherRunner,
    microbatches: Sequence[Wave1Sample],
    *,
    tile_block_n: int,
    tile_block_v: int,
    max_batch_tokens: int = 8192,
    grad_storage_dtype: Literal["fp32", "int8_rowwise"] = "fp32",
) -> tuple[
    float,
    float,
    dict[tuple[int, str, int, int], Any],
    dict[tuple[int, str, int, int], int],
    dict[int, torch.Tensor],
]:
    """Capture exact token-weighted active-expert `dL/dW_rot` with equal-`seq_len` microbatch packing.

    Packs equal-`seq_len` microbatches up to `max_batch_tokens` (`B=4` at 2K, `B=2` at 4K, `B=1` at 8K/16K).
    When `grad_storage_dtype == 'int8_rowwise'`, stages active-layer gradients on GPU and flushes ONCE per
    `(layer, proj, tp_chunk)` slab (`~240` bulk transfers per group instead of `~46,080` per-expert blocking
    syncs) into in-place per-row symmetric `int8` + FP32 scale CPU buffers (`~506 GiB` across 8 ranks).
    """
    sparse_grads: dict[tuple[int, str, int, int], Any] = {}
    sparse_tokens: dict[tuple[int, str, int, int], int] = {}
    expert_counts_cpu: dict[int, torch.Tensor] = {}

    # Active-layer GPU staging for int8_rowwise mode (flushed once per layer transition in backward).
    active_gpu_layer: list[int | None] = [None]
    gpu_layer_q: dict[tuple[str, int, int], torch.Tensor] = {}
    gpu_layer_s: dict[tuple[str, int, int], torch.Tensor] = {}

    def _flush_active_gpu_layer() -> None:
        lid = active_gpu_layer[0]
        if lid is None or not gpu_layer_q:
            active_gpu_layer[0] = None
            return
        # Group by (proj_name, tp_chunk) so each slab does ONE contiguous D2H / H2D bulk transfer!
        by_slab: dict[tuple[str, int], list[int]] = {}
        for pname, tpc, eloc in gpu_layer_q.keys():
            by_slab.setdefault((pname, tpc), []).append(eloc)
        for (pname, tpc), elocs in by_slab.items():
            elocs.sort()
            existing = [e for e in elocs if (lid, pname, tpc, e) in sparse_grads]
            fresh = [e for e in elocs if (lid, pname, tpc, e) not in sparse_grads]
            if existing:
                dev = gpu_layer_q[(pname, tpc, existing[0])].device
                prev_q_stack = torch.stack([sparse_grads[(lid, pname, tpc, e)][0] for e in existing], dim=0).to(
                    device=dev, dtype=torch.float32, non_blocking=False
                )
                prev_s_stack = torch.stack([sparse_grads[(lid, pname, tpc, e)][1] for e in existing], dim=0).to(
                    device=dev, dtype=torch.float32, non_blocking=False
                )
                new_q_stack = torch.stack([gpu_layer_q[(pname, tpc, e)] for e in existing], dim=0).float()
                new_s_stack = torch.stack([gpu_layer_s[(pname, tpc, e)] for e in existing], dim=0)
                acc_stack = prev_q_stack * prev_s_stack + new_q_stack * new_s_stack
                del prev_q_stack, prev_s_stack, new_q_stack, new_s_stack
                out_s = acc_stack.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / 127.0
                out_q = torch.round(acc_stack / out_s).clamp_(-127.0, 127.0).to(torch.int8)
                del acc_stack
                out_q_cpu = out_q.to(device="cpu", non_blocking=False)
                out_s_cpu = out_s.to(device="cpu", non_blocking=False)
                del out_q, out_s
                for idx_e, e in enumerate(existing):
                    pq_c, ps_c = sparse_grads[(lid, pname, tpc, e)]
                    pq_c.copy_(out_q_cpu[idx_e])
                    ps_c.copy_(out_s_cpu[idx_e])
                del out_q_cpu, out_s_cpu
            if fresh:
                q_cpu_stack = torch.stack([gpu_layer_q[(pname, tpc, e)] for e in fresh], dim=0).to(
                    device="cpu", non_blocking=False
                )
                s_cpu_stack = torch.stack([gpu_layer_s[(pname, tpc, e)] for e in fresh], dim=0).to(
                    device="cpu", non_blocking=False
                )
                for idx_e, e in enumerate(fresh):
                    sparse_grads[(lid, pname, tpc, e)] = (
                        q_cpu_stack[idx_e].clone().contiguous(),
                        s_cpu_stack[idx_e].clone().contiguous(),
                    )
                del q_cpu_stack, s_cpu_stack
        gpu_layer_q.clear()
        gpu_layer_s.clear()
        active_gpu_layer[0] = None

    def _on_expert_grad(
        layer_id: int,
        proj_name: str,
        e_loc: int,
        tp_chunk: int,
        dw_rot: torch.Tensor,
        n_tokens: int,
    ) -> None:
        lid = int(layer_id)
        pname = str(proj_name)
        tpc = int(tp_chunk)
        eloc = int(e_loc)
        key = (lid, pname, tpc, eloc)
        if grad_storage_dtype == "int8_rowwise":
            if active_gpu_layer[0] is not None and active_gpu_layer[0] != lid:
                _flush_active_gpu_layer()
            active_gpu_layer[0] = lid
            q_gpu, s_gpu = _quantize_rowwise_int8_gpu(dw_rot.detach())
            subk = (pname, tpc, eloc)
            if subk in gpu_layer_q:
                acc = gpu_layer_q[subk].float() * gpu_layer_s[subk] + q_gpu.float() * s_gpu
                q_gpu, s_gpu = _quantize_rowwise_int8_gpu(acc)
                del acc
            gpu_layer_q[subk] = q_gpu
            gpu_layer_s[subk] = s_gpu
        else:
            g_cpu = dw_rot.detach().to(device="cpu", dtype=torch.float32)
            if key in sparse_grads:
                sparse_grads[key].add_(g_cpu)
            else:
                sparse_grads[key] = g_cpu
        sparse_tokens[key] = sparse_tokens.get(key, 0) + int(n_tokens)

    total_toks = max(1, sum(int(s.input_ids.numel()) for s in microbatches))
    packed_groups = pack_equal_seqlen_microbatches(
        microbatches,
        max_batch_tokens=max_batch_tokens,
        group_by_on_policy=False,
        isolate_last=False,
    )
    # Process longest sequences (16K -> 8K -> 4K -> 2K) first so peak checkpoint boundary buffers never
    # coincide with full sparse_grads AND never trigger CachingHostAllocator pool resizing.
    packed_groups = sorted(
        packed_groups,
        key=lambda g: (max(int(s.input_ids.shape[1]) for s in g), sum(int(s.input_ids.numel()) for s in g)),
        reverse=True,
    )
    acc_loss = 0.0
    acc_kl = 0.0

    student.train()
    saved_req_grad = _freeze_non_s0_params_for_discrete_qad(student)
    student.zero_grad(set_to_none=True)
    is_rank0 = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
    try:
        with student.capture_expert_weight_grads(_on_expert_grad):
            for g_idx, grp in enumerate(packed_groups):
                t_batch = fetch_teacher_group_batch(teacher_runner, grp)
                mb_w = float(t_batch.input_ids.numel()) / float(total_toks)
                s_out = student.forward_features(
                    t_batch.input_ids,
                    engram_embeds=t_batch.engram_embeds if t_batch.engram_embeds else None,
                    capture_layers=(),
                    capture_indexer=False,
                    capture_routing=True,
                )
                loss, kl_val, _ = tiled_kl_and_smooth_nucleus_tv(
                    s_out.final_hidden[:, :-1, :],
                    student.lm_head_weight,
                    t_batch.final_hidden[:, :-1, :],
                    teacher_runner.lm_head_weight,
                    kl_mode="forward_kl",
                    kl_weight=1.0,
                    tv_weight=0.1,
                    block_n=tile_block_n,
                    block_v=tile_block_v,
                )
                (loss * mb_w).backward()
                _flush_active_gpu_layer()

                acc_loss += float(loss.detach().item()) * mb_w
                acc_kl += float(kl_val.item()) * mb_w
                for lid, cnt in s_out.expert_counts.items():
                    c_cpu = cnt.detach().cpu()
                    if lid in expert_counts_cpu:
                        expert_counts_cpu[lid].add_(c_cpu)
                    else:
                        expert_counts_cpu[lid] = c_cpu
                student.zero_grad(set_to_none=True)
                student.clear_checkpoint_pin_pool()
                del t_batch, s_out, loss, kl_val
                if is_rank0:
                    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / float(1 << 20)
                    sg_bytes = sum(
                        (v[0].nbytes + v[1].nbytes) if isinstance(v, tuple) else v.nbytes
                        for v in sparse_grads.values()
                    )
                    vram_gib = (
                        float(torch.cuda.memory_allocated()) / float(1 << 30)
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    print(
                        f"[discrete-qad:accum] grp={g_idx + 1}/{len(packed_groups)} "
                        f"shards_hit={len(sparse_grads)} sparse_grads_gib={sg_bytes / float(1 << 30):.2f} "
                        f"rank0_maxrss_gib={rss_gib:.2f} vram_gib={vram_gib:.2f}",
                        flush=True,
                    )
    finally:
        _flush_active_gpu_layer()
        _restore_param_requires_grad(student, saved_req_grad)

    return acc_loss, acc_kl, sparse_grads, sparse_tokens, expert_counts_cpu


def _compute_routed_expert_gradients(
    student: DeepSeekV41TrellisV2Student,
    teacher_runner: OnlineTeacherRunner | CachedTeacherRunner,
    sample: Wave1Sample,
    *,
    tile_block_n: int,
    tile_block_v: int,
) -> tuple[
    float,
    float,
    dict[tuple[int, str, int, int], torch.Tensor],
    dict[tuple[int, str, int, int], int],
    dict[int, torch.Tensor],
]:
    """Single-microbatch compatibility wrapper around `_compute_routed_expert_gradients_accum`."""
    return _compute_routed_expert_gradients_accum(
        student,
        teacher_runner,
        [sample],
        tile_block_n=tile_block_n,
        tile_block_v=tile_block_v,
    )


def _materialize_bucket_grad(
    shard: Any,
    student: DeepSeekV41TrellisV2Student,
    sparse_grads: dict[tuple[int, str, int, int], Any],
    sparse_tokens: dict[tuple[int, str, int, int], int],
    expert_counts_cpu: Mapping[int, torch.Tensor],
    target_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble ONE rate/TP bucket's `[E_bucket, rows, cols]` grad + `[E_bucket]` token counts on `target_device`."""
    ffn = student.layers[shard.layer_id].ffn
    base_proj = _PROJ_BY_ID[shard.matrix_id]
    tp_c = 0 if shard.tp_chunk_idx is None else int(shard.tp_chunk_idx)

    g_bucket = torch.zeros(
        (shard.num_local_experts, shard.rows_per_expert, shard.cols),
        dtype=torch.float32,
        device=target_device,
    )
    n_tok_bucket = torch.zeros((shard.num_local_experts,), dtype=torch.int64, device=target_device)
    counts_l = expert_counts_cpu.get(shard.layer_id)

    for pos, e_loc in enumerate(shard.local_expert_ids):
        skey = (shard.layer_id, base_proj, tp_c, int(e_loc))
        g_e = sparse_grads.pop(skey, None)
        if g_e is not None:
            if isinstance(g_e, tuple):
                q_cpu, s_cpu = g_e
                g_deq = q_cpu.to(device=target_device, dtype=torch.float32) * s_cpu.to(
                    device=target_device, dtype=torch.float32
                )
                g_bucket[pos].copy_(g_deq, non_blocking=False)
                del g_deq
            else:
                g_bucket[pos].copy_(g_e.to(device=target_device, non_blocking=False), non_blocking=False)
        nt_val = sparse_tokens.pop(skey, 0)
        if nt_val == 0 and counts_l is not None:
            g_eid = ffn.expert_start + int(e_loc)
            if g_eid < counts_l.numel():
                nt_val = int(counts_l[g_eid].item())
        n_tok_bucket[pos] = nt_val

    return g_bucket, n_tok_bucket


@torch.no_grad()
def _cpu_reference_discrete_step(
    store: PinnedInt8MasterStore,
    config: DiscreteQADConfig,
    layer_order: Sequence[tuple[int, str]],
    grad_provider: Any,
    *,
    step_id: int,
    apply_post_flip_s0_refit: bool = False,
) -> list[LayerStepTelemetry]:
    """Deterministic CPU reference step exercising S3R-EC int8 dW, excursion hysteresis, and LLVQ s0 refit.

    Supports both `tile_layout == "n4k64"` and `"linear"` as well as heterogeneous per-shard rates.
    """
    results: list[LayerStepTelemetry] = []
    full_sweep = config.full_sweep_interval > 0 and step_id > 0 and (step_id % config.full_sweep_interval == 0)

    for key in layer_order:
        t0 = time.perf_counter()
        shard = store.shards[key]
        shard.assert_single_owner(config.ep_rank)
        prof = resolve_rate_profile(shard.rate_id)
        dw_scale = config.resolved_dw_scale(shard.rate_id)
        sigma_r = config.resolved_sigma_r(shard.rate_id)

        grad, n_tokens, _ = grad_provider(shard.layer_id, shard.matrix_name)
        g_cpu = grad.detach().cpu().float().reshape(shard.num_local_experts, shard.rows_per_expert, shard.cols)
        n_tok = n_tokens.detach().cpu().float().clamp_min(0.0)

        # Cold-expert trust-ratio SGD step size per expert
        w_norm = torch.sqrt((shard.s0_cpu.float().square().sum(dim=1) * float(shard.cols)).clamp_min(1e-12))
        g_norm = g_cpu.flatten(1).norm(dim=1).clamp_min(config.trust_ratio_eps)
        trust_r = (w_norm / g_norm).clamp(max=config.max_trust_ratio)
        cold_cap = torch.minimum(torch.ones_like(n_tok), torch.sqrt(n_tok / max(1.0, config.n_ref_tokens)))
        eta = config.lr * trust_r * cold_cap  # [E_local]

        # Align grad and s0 with shard's exact tile layout (`n4k64` or `linear`)
        if shard.tile_layout == "n4k64":
            g_tiles = tile_tensor_n4_k64(g_cpu)  # [N_tiles, 256]
            s0_sub = _expand_row_vec_for_n4k64(
                shard.s0_cpu.float(), shard.num_local_experts, shard.rows_per_expert, shard.cols
            )  # [N_tiles * 4]
            s0_tiles = s0_sub.view(shard.n_tiles, 4, 1).expand(shard.n_tiles, 4, 64).reshape(shard.n_tiles, TILE_WEIGHTS)
        else:
            g_tiles = g_cpu.reshape(shard.n_tiles, TILE_WEIGHTS)
            s0_tiles = (
                shard.s0_cpu.float()
                .unsqueeze(-1)
                .expand(shard.num_local_experts, shard.rows_per_expert, shard.cols)
                .reshape(shard.n_tiles, TILE_WEIGHTS)
            )
        eta_tiles = eta.repeat_interleave(shard.tiles_per_expert).unsqueeze(1)  # [N_tiles, 1]

        # QuEST trust mask + stochastic rounding into int8 dW
        dw_f = shard.dw_i8_cpu.float()  # [N_tiles, 256]
        trust_lim = config.tau_trust * sigma_r
        in_trust = (dw_f.abs() * dw_scale) <= trust_lim
        masked_count = int((~in_trust).sum().item())

        s0_safe = s0_tiles.abs().clamp_min(1e-6)
        step_norm = (-eta_tiles * (g_tiles / s0_safe)) * in_trust.float()
        delta_lsb = step_norm / dw_scale
        gen = torch.Generator(device="cpu").manual_seed(
            (config.seed + step_id * 1009 + shard.layer_id * 37 + shard.matrix_id * 7 + (shard.tp_chunk_idx or 0))
            & 0x7FFFFFFF
        )
        u_rand = torch.rand(delta_lsb.shape, generator=gen, dtype=torch.float32)
        delta_i = torch.floor(delta_lsb + u_rand)
        new_dw = (dw_f + delta_i).clamp(-127.0, 127.0).to(torch.int8)

        changed_count = int((new_dw != shard.dw_i8_cpu).sum().item())
        sat_count = int((new_dw.abs() >= 127).sum().item())
        shard.dw_i8_cpu.copy_(new_dw)

        # Check dirty tiles where RMS drift exceeds threshold (or full sweep)
        dw_tiles = shard.dw_i8_cpu.float() * dw_scale
        tile_rms = dw_tiles.square().mean(dim=1).sqrt()
        dirty_mask = tile_rms > (0.25 * sigma_r)
        dirty_ids = torch.arange(shard.n_tiles, dtype=torch.long) if full_sweep else torch.nonzero(dirty_mask, as_tuple=False).view(-1)
        max_sel = min(int(dirty_ids.numel()), min(64, config.max_dirty_tiles_per_step))
        sel_ids = dirty_ids[:max_sel]

        n_exc_tot = 0
        n_acc_tot = 0
        tiles_flipped = 0
        reversals_4step = 0

        if sel_ids.numel() > 0:
            packed_old = shard.packed_codes_cpu[sel_ids]
            u_old = unpack_bit_ring_to_symbols(packed_old, prof.k_step)
            c_old = decode_npk2_tiles_ref(packed_old, prof.k_step, bit_mode=config.mode, out_dtype=torch.float32)
            x_master = c_old + shard.dw_i8_cpu[sel_ids].float() * dw_scale

            # Re-encode candidate tiles via greedy trle-v1 search and apply exact FP32 excursion-split hysteresis
            prop_packed, _ = encode_matrix_to_npk2_greedy(
                x_master.reshape(-1, 16), prof.k_step, bit_mode=config.mode
            )
            prop_packed = prop_packed.view(sel_ids.numel(), prof.tile_bytes)
            u_prop = unpack_bit_ring_to_symbols(prop_packed, prof.k_step)
            c_prop = decode_npk2_tiles_ref(prop_packed, prof.k_step, bit_mode=config.mode, out_dtype=torch.float32)

            u_fin = u_old.clone()
            c_fin = c_old.clone()
            for i in range(int(sel_ids.numel())):
                uf_i, cf_i, ne_i, na_i, _ = excursion_split_hysteresis_tile(
                    u_old[i],
                    u_prop[i],
                    c_old[i],
                    c_prop[i],
                    x_master[i],
                    prof.k_step,
                    tau=config.hysteresis_tau,
                )
                u_fin[i] = uf_i
                c_fin[i] = cf_i
                n_exc_tot += ne_i
                n_acc_tot += na_i

            packed_fin = pack_symbols_to_bit_ring(u_fin, prof.k_step)
            flipped_mask = (packed_fin != packed_old).any(dim=1)
            tiles_flipped = int(flipped_mask.sum().item())
            if tiles_flipped > 0:
                shard.packed_codes_cpu[sel_ids] = packed_fin
                dw_rec = torch.round((x_master - c_fin) / dw_scale).clamp(-127.0, 127.0).to(torch.int8)
                shard.dw_i8_cpu[sel_ids] = dw_rec

                if apply_post_flip_s0_refit:
                    c_all_new = decode_npk2_tiles_ref(shard.packed_codes_cpu, prof.k_step, bit_mode=config.mode, out_dtype=torch.float32)
                    c_all_old = c_all_new.clone()
                    c_all_old[sel_ids] = c_old
                    if shard.tile_layout == "n4k64":
                        c_old_rm = untile_tensor_n4_k64(c_all_old, shard.rows_per_expert, shard.cols, num_experts=shard.num_local_experts)
                        c_new_rm = untile_tensor_n4_k64(c_all_new, shard.rows_per_expert, shard.cols, num_experts=shard.num_local_experts)
                        dw_rm = untile_tensor_n4_k64(shard.dw_i8_cpu, shard.rows_per_expert, shard.cols, num_experts=shard.num_local_experts)
                    else:
                        c_old_rm, c_new_rm, dw_rm = c_all_old, c_all_new, shard.dw_i8_cpu
                    refit_rep, dw_refit = post_flip_llvq_s0_refit(
                        shard.s0_cpu,
                        c_old_rm,
                        c_new_rm,
                        dw_rm,
                        dw_scale=dw_scale,
                        ridge_lambda=config.llvq_ridge_lambda,
                        max_log_drift=config.max_s0_log_drift,
                    )
                    shard.s0_cpu.copy_(refit_rep.s0_new)
                    if shard.tile_layout == "n4k64":
                        shard.dw_i8_cpu.copy_(tile_tensor_n4_k64(dw_refit))
                    else:
                        shard.dw_i8_cpu.copy_(dw_refit)

        dw_rms = float(torch.sqrt((shard.dw_i8_cpu.float() ** 2).mean()).item()) * dw_scale
        noise_floor = math.sqrt(max(1, step_id)) * max(dw_scale, 1e-12)
        dw_snr = dw_rms / noise_floor
        tot_w = shard.total_weights

        results.append(
            LayerStepTelemetry(
                layer_id=shard.layer_id,
                matrix_name=shard.matrix_name,
                rate_id=shard.rate_id,
                step_id=step_id,
                n_tiles=shard.n_tiles,
                total_weights=tot_w,
                sat_count=sat_count,
                sat_frac=sat_count / float(max(1, tot_w)),
                changed_count=changed_count,
                changed_frac=changed_count / float(max(1, tot_w)),
                masked_count=masked_count,
                masked_frac=masked_count / float(max(1, tot_w)),
                dirty_tile_count=int(dirty_ids.numel()),
                selected_dirty_tiles=int(sel_ids.numel()),
                deferred_dirty_tiles=max(0, int(dirty_ids.numel()) - int(sel_ids.numel())),
                excursions_proposed=n_exc_tot,
                excursions_accepted=n_acc_tot,
                tiles_flipped=tiles_flipped,
                flip_rate=tiles_flipped / float(max(1, shard.n_tiles)),
                reversals_4step=reversals_4step,
                reversal_rate_4step=0.0,
                round_err_mean=0.0,
                dw_rms_norm=dw_rms,
                dw_snr_vs_sqrt_steps_lsb=dw_snr,
                full_sweep_ran=full_sweep,
                viterbi_elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                viterbi_backend="cpu_reference",
            )
        )
    return results


@torch.no_grad()
def _sync_master_store_back_to_student(
    student: DeepSeekV41TrellisV2Student,
    store: PinnedInt8MasterStore,
    *,
    sync_s0: bool = False,
) -> None:
    """Write every bucket's updated discrete bit-rings (and optional refitted s0) into exact `(e_loc, tp_chunk)` slots."""
    dev = next(student.parameters()).device
    for (lid, _shard_name), shard in store.shards.items():
        ffn = student.layers[lid].ffn
        m_idx = shard.matrix_id
        t_per_e = shard.tiles_per_expert
        tp_c = 0 if shard.tp_chunk_idx is None else int(shard.tp_chunk_idx)
        c_lo = tp_c * ffn.chunk_inter
        c_hi = c_lo + ffn.chunk_inter
        slist = (ffn._packed_gate, ffn._packed_up, ffn._packed_down)[m_idx]

        for pos, e_loc in enumerate(shard.local_expert_ids):
            sub = shard.packed_codes_cpu[pos * t_per_e : (pos + 1) * t_per_e].to(device=dev).contiguous()
            buf_name = f"npk2_m{m_idx}_e{e_loc}" if ffn.tp_chunks == 1 else f"npk2_m{m_idx}_e{e_loc}_c{tp_c}"
            setattr(ffn, buf_name, sub)
            if ffn.tp_chunks == 1 and e_loc < len(slist):
                slist[e_loc] = getattr(ffn, buf_name)
            if sync_s0:
                s0_row = shard.s0_cpu[pos].to(device=dev, dtype=torch.float32)
                if m_idx == 0:
                    ffn.s0_gate[e_loc, c_lo:c_hi].copy_(s0_row)
                elif m_idx == 1:
                    ffn.s0_up[e_loc, c_lo:c_hi].copy_(s0_row)
                else:
                    if ffn.tp_chunks > 1 and ffn.s0_down_tp is not None:
                        ffn.s0_down_tp[e_loc, tp_c].copy_(s0_row)
                        if tp_c == 0:
                            ffn.s0_down[e_loc].copy_(s0_row)
                    else:
                        ffn.s0_down[e_loc].copy_(s0_row)
    student.invalidate_weight_caches()


def _arm_to_dict(arm: ArmEvaluation) -> dict[str, Any]:
    return {
        "arm_name": arm.arm_name,
        "checkpoint_step": arm.checkpoint_step,
        "gpu_hours": arm.gpu_hours,
        "kld_2k": arm.kld_2k,
        "kld_ood": arm.kld_ood,
        "kld_2k_samples": list(arm.kld_2k_samples) if arm.kld_2k_samples is not None else None,
        "kld_ood_samples": list(arm.kld_ood_samples) if arm.kld_ood_samples is not None else None,
        "sat_frac": arm.sat_frac,
        "reversal_rate_4step": arm.reversal_rate_4step,
        "viterbi_sec_per_step": arm.viterbi_sec_per_step,
        "flip_rate_by_rate": dict(arm.flip_rate_by_rate),
        "dw_snr_vs_sqrt_steps_lsb": arm.dw_snr_vs_sqrt_steps_lsb,
    }


def _arm_from_dict(d: Mapping[str, Any], default_name: str, step: int) -> ArmEvaluation:
    return ArmEvaluation(
        arm_name=str(d.get("arm_name", default_name)),
        checkpoint_step=int(d.get("checkpoint_step", step)),
        gpu_hours=float(d["gpu_hours"]),
        kld_2k=float(d["kld_2k"]),
        kld_ood=float(d["kld_ood"]),
        kld_2k_samples=d.get("kld_2k_samples"),
        kld_ood_samples=d.get("kld_ood_samples"),
        sat_frac=float(d.get("sat_frac", 0.0)),
        reversal_rate_4step=float(d.get("reversal_rate_4step", 0.0)),
        viterbi_sec_per_step=float(d.get("viterbi_sec_per_step", 0.0)),
        flip_rate_by_rate=dict(d.get("flip_rate_by_rate", {})),
        dw_snr_vs_sqrt_steps_lsb=d.get("dw_snr_vs_sqrt_steps_lsb"),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Distributed 8x H100 windowed discrete QAD & 64/192-step A/B adoption gate for TrellisMX v2."
    )
    p.add_argument("--teacher-dir", required=True, help="Path to native DeepSeek-V4.1-Flash-1214 teacher checkpoint.")
    p.add_argument("--student-dir", required=True, help="Path to input student checkpoint (Wave-1 or 64-step discrete).")
    p.add_argument("--baseline-dir", default="", help="Path to continuous-only Arm A baseline (Wave-1) for A/B gate.")
    p.add_argument(
        "--lock-file",
        default=str(npk2_spec.LOCK_FILE_PATH),
        help="Path to signed spec/npk2_lock.json (verified fail-closed).",
    )
    p.add_argument("--splits-dir", required=True, help="Path to Step 1 disjoint splits directory (P_QAD, P_VAL).")
    p.add_argument("--eval-dir", default="", help="Optional path to sealed Step 1 eval directory (OOD-15, Equal-11).")
    p.add_argument("--out-dir", required=True, help="Output directory for discrete QAD checkpoint and NVMe snapshots.")
    p.add_argument("--steps", type=int, default=64, help="Total target discrete QAD step count (e.g. 64 or 192).")
    p.add_argument("--hysteresis-tau", type=float, default=0.05, help="Exact FP32 excursion-split Schmitt hysteresis tau.")
    p.add_argument("--full-sweep-interval", type=int, default=64, help="Periodic full-tile re-Viterbi sweep cadence.")
    p.add_argument("--lr", type=float, default=5e-3, help="Discrete trust-ratio SGD learning rate.")
    p.add_argument(
        "--max-trust-ratio",
        type=float,
        default=1e6,
        help="Upper cap on per-expert LARS trust ratio ||W||/||g|| (1e6 prevents clamping sparse 384-expert MoE grads).",
    )
    p.add_argument("--tau-trust", type=float, default=2.5, help="QuEST trust-mask radius multiplier in sigma_R.")
    p.add_argument(
        "--min-relative-drop",
        type=float,
        default=0.03,
        help="Minimum extra relative held-out KLD drop on BOTH 2K and OOD to PASS the A/B gate (default: 0.03).",
    )
    p.add_argument(
        "--prev-gate-json",
        default="",
        help="Optional prior gate JSON (e.g. step-64 checkpoint) merged into the 64/192-step gate verdict.",
    )
    p.add_argument("--gate-out-json", default="", help="Output JSON path for equal-GPU-hour A/B gate verdict.")
    p.add_argument(
        "--selected-pointer",
        default="",
        help="Output text file recording the selected post-Step-5 checkpoint directory (PASS -> out-dir, HOLD -> baseline-dir).",
    )
    p.add_argument("--metrics-jsonl", default="", help="Output JSONL path for live per-step discrete telemetry.")
    p.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Microbatches accumulated per discrete QAD step before calling the Viterbi engine (default: 1).",
    )
    p.add_argument(
        "--teacher-mode",
        choices=["resident", "shm_staging", "pinned_cpu_stream", "nvme_cache"],
        default="shm_staging",
        help="Online teacher staging mode (`nvme_cache` runs two-phase precompute then frees teacher).",
    )
    p.add_argument(
        "--teacher-cache-dir",
        default="",
        help="NVMe directory for `--teacher-mode nvme_cache` target cache (defaults to `<out-dir>/teacher_cache`).",
    )
    p.add_argument(
        "--schedule-offset",
        type=int,
        default=0,
        help="Deterministic microbatch offset into the shuffled P_QAD stream for disjoint multi-stage slices.",
    )
    p.add_argument("--sharding", choices=["ep", "tp"], default="ep", help="Routed expert sharding mode.")
    p.add_argument("--tp-size", type=int, default=2, help="Target TP degree for exported v3 safetensors.")
    p.add_argument("--smoke-layers", type=int, default=0, help="Limit model to first N layers (e.g. 2 for smoke tests).")
    p.add_argument("--max-tokens-per-sample", type=int, default=0, help="Optional per-sample token cap for smoke runs.")
    p.add_argument("--max-eval-windows", type=int, default=8, help="Maximum held-out windows per split for A/B gate.")
    p.add_argument("--tile-block-n", type=int, default=512, help="Tiled Cut-KL token block size.")
    p.add_argument("--tile-block-v", type=int, default=4096, help="Tiled Cut-KL vocab block size.")
    p.add_argument("--post-flip-s0-refit", action="store_true", help="Run LLVQ Alg. 3 Hessian s0 refit after accepted flips.")
    p.add_argument("--resume", action="store_true", help="Resume from existing NVMe int8 dW snapshot if present.")
    p.add_argument(
        "--grad-storage",
        choices=["auto", "fp32", "int8_rowwise"],
        default="auto",
        help="CPU sparse gradient storage dtype (`auto` selects `int8_rowwise` for >=8 layers to avoid 2 TiB FP32 OOM).",
    )
    p.add_argument("--seed", type=int, default=20261223, help="Deterministic RNG seed.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    lock_body, lock_sha = verify_and_load_lock(args.lock_file)
    bit_mode: Literal["direct", "monokor"] = "monokor" if npk2_spec.normalize_bit_mode(lock_body["bit_mode"]) == npk2_spec.BIT_MODE_MONOKOR else "direct"

    use_dist, rank, world_size, local_rank, device, pg = init_distributed_context()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "nvme_snapshots"
    done_marker = out_dir / f"discrete_step{args.steps}_complete.json"

    try:
        has_exported_artifact = (out_dir / "student_npk2_buffers.pt").is_file() or (
            out_dir / "trellismx_v2_manifest.json"
        ).is_file()
        if args.resume and done_marker.is_file() and has_exported_artifact:
            if rank == 0:
                print(f"[discrete-qad] Resume found completed artifact at {done_marker}; skipping.", flush=True)
            return 0

        torch.manual_seed(int(args.seed))
        cfg = build_ds41_v2_config_from_checkpoint(
            args.teacher_dir,
            smoke_layers=args.smoke_layers,
            bit_mode=bit_mode,
            sharding=args.sharding,
            world_size=world_size,
        )

        teacher_mode = args.teacher_mode
        if device.type == "cpu" and teacher_mode == "pinned_cpu_stream":
            teacher_mode = "resident"
        hmse_layers = select_hmse_layers(cfg, teacher_mode=teacher_mode)
        eff_grad_accum = max(1, int(args.grad_accum))

        ledger = compute_543b_host_ram_ledger(num_gpus=max(1, world_size), num_layers=max(1, cfg.n_layers))
        if rank == 0:
            print(
                f"[discrete-qad] lock={lock_sha[:12]} mode={bit_mode} steps={args.steps} "
                f"grad_accum={eff_grad_accum} schedule_offset={args.schedule_offset} "
                f"teacher_mode={teacher_mode} tau={args.hysteresis_tau} layers={cfg.n_layers} device={device} "
                f"dw_per_gpu_layer_543b_ref={ledger.dw_master_per_gpu_layer_gib:.3f}GiB",
                flush=True,
            )

        # Build schedules and A/B gate eval windows BEFORE GPU allocation so nvme_cache runs cleanly in 2 phases.
        rollout_short, rollout_long, raw_short, raw_long, _ = load_qad_blend_pools(
            args.splits_dir,
            vocab_size=cfg.vocab_size,
            max_tokens_per_sample=args.max_tokens_per_sample,
            pool_seed=int(args.seed),
        )
        schedule = build_wave1_microbatch_schedule(
            rollout_short,
            rollout_long,
            raw_short,
            raw_long,
            num_microbatches=max(int(args.steps) * eff_grad_accum, 4),
            long_token_fraction=0.25,
            rollout_fraction=0.55,
            # All EP ranks must process identical input_ids so MoE all_reduce sums matched activations.
            seed=int(args.seed),
            schedule_offset=int(args.schedule_offset),
        )

        def _snap_step_num(p: Path) -> int:
            m = re.search(r"_step(\d+)\.json$", p.name)
            return int(m.group(1)) if m else -1

        resume_snap_path: Path | None = None
        probed_start_step = 0
        if args.resume:
            cand_dirs = [snap_dir]
            student_snap_dir = Path(args.student_dir) / "nvme_snapshots"
            if student_snap_dir.is_dir() and student_snap_dir.resolve() != snap_dir.resolve():
                cand_dirs.append(student_snap_dir)
            for sdir_cand in cand_dirs:
                if sdir_cand.is_dir():
                    snaps_c = sorted(sdir_cand.glob(f"manifest_rank{rank}_step*.json"), key=_snap_step_num)
                    if snaps_c:
                        resume_snap_path = snaps_c[-1]
                        probed_start_step = max(0, _snap_step_num(resume_snap_path))
                        break

        want_ab_gate = bool(args.gate_out_json or args.selected_pointer or args.baseline_dir)
        wins_2k: list[Wave1Sample] = []
        wins_ood: list[Wave1Sample] = []
        if want_ab_gate:
            p_val_ids, _ = load_split_windows(
                args.splits_dir,
                "P_VAL",
                vocab_size=cfg.vocab_size,
                max_tokens_per_sample=args.max_tokens_per_sample,
                max_windows=max(4, args.max_eval_windows),
            )
            wins_2k = [
                Wave1Sample(input_ids=p_val_ids[i : i + 1], domain="p_val_2k", is_on_policy=False, is_long_context=False)
                for i in range(int(p_val_ids.shape[0]))
            ]
            if args.eval_dir:
                ood_map = load_eval_panel_samples(
                    args.eval_dir,
                    "ood15",
                    vocab_size=cfg.vocab_size,
                    max_tokens_per_sample=args.max_tokens_per_sample,
                    max_windows_per_domain=1,
                )
                for dom_wins in ood_map.values():
                    wins_ood.extend(dom_wins)
            if len(wins_ood) < 2:
                wins_ood = wins_2k
            wins_ood = wins_ood[: max(2, args.max_eval_windows)]

        engram_provider = maybe_create_engram_provider(args.teacher_dir, cfg, ep_group=pg)
        runner: OnlineTeacherRunner | CachedTeacherRunner | None = None
        teacher: DeepSeekV41TrellisV2Student | None = None

        try:
            if teacher_mode == "nvme_cache":
                cache_dir = Path(args.teacher_cache_dir) if args.teacher_cache_dir else (out_dir / "teacher_cache")
                # Defer loading standalone lm_head_w (~1.32 GB) until AFTER Phase-1 teacher is freed!
                cached_runner = CachedTeacherRunner(
                    cache_dir,
                    lm_head_weight=None,
                    cfg=cfg,
                    hmse_layers=hmse_layers,
                    compute_device=device,
                    engram_provider=engram_provider,
                )
                precompute_items: list[tuple[torch.Tensor, str, bool, torch.Tensor | None]] = []
                for step_id in range(probed_start_step + 1, int(args.steps) + 1):
                    c_base = (step_id - 1) * eff_grad_accum
                    for j in range(eff_grad_accum):
                        s_i = schedule[(c_base + j) % len(schedule)]
                        precompute_items.append((s_i.input_ids, s_i.domain, s_i.is_on_policy, s_i.completion_mask))
                for w in wins_2k:
                    precompute_items.append((w.input_ids, w.domain, w.is_on_policy, w.completion_mask))
                for w in wins_ood:
                    precompute_items.append((w.input_ids, w.domain, w.is_on_policy, w.completion_mask))

                missing_items = cached_runner.find_missing_items(precompute_items)
                if missing_items:
                    if rank == 0:
                        print(
                            f"[discrete-qad] Phase 1 nvme_cache: loading teacher on {device} to precompute "
                            f"{len(missing_items)} missing unique microbatches into {cache_dir}",
                            flush=True,
                        )
                    torch.manual_seed(int(args.seed))
                    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, pg=pg, device=device)
                    populate_teacher_from_ds41_checkpoint(teacher, args.teacher_dir)
                    pre_runner = OnlineTeacherRunner(
                        teacher,
                        mode="resident",
                        hmse_layers=hmse_layers,
                        compute_device=device,
                        engram_provider=engram_provider,
                    )
                    try:
                        stats = cached_runner.precompute_missing(
                            pre_runner,
                            precompute_items,
                            pg=pg,
                            rank=rank,
                            log_prefix="[discrete-qad:nvme-cache]",
                        )
                        if rank == 0:
                            print(f"[discrete-qad] Phase 1 nvme_cache complete: {stats}", flush=True)
                    finally:
                        pre_runner.engram_provider = None
                        pre_runner.close()
                    # Phase 2 boundary: release teacher HBM completely before loading lm_head_w and student.
                    del pre_runner, teacher
                    teacher = None
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                elif rank == 0:
                    print(
                        f"[discrete-qad] Phase 1 nvme_cache: 100% cache hit in {cache_dir} (0 teacher HBM allocated).",
                        flush=True,
                    )

                lm_head_w = load_lm_head_weight_from_ds41_checkpoint(args.teacher_dir, device)
                cached_runner.set_lm_head_weight(lm_head_w)
                del lm_head_w

                torch.manual_seed(int(args.seed))
                student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, pg=pg, device=device)
                load_info = load_student_from_v3_or_qad_dir(
                    student,
                    None,
                    args.student_dir,
                    tp_size=args.tp_size,
                    base_model_dir=args.teacher_dir,
                )
                runner = cached_runner
            else:
                teacher_init_dev = (
                    torch.device("cpu")
                    if (teacher_mode == "pinned_cpu_stream" and device.type == "cuda")
                    else device
                )
                torch.manual_seed(int(args.seed))
                teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, pg=pg, device=teacher_init_dev)
                populate_teacher_from_ds41_checkpoint(teacher, args.teacher_dir)

                runner = OnlineTeacherRunner(
                    teacher,
                    mode=teacher_mode,
                    hmse_layers=hmse_layers,
                    compute_device=device,
                    engram_provider=engram_provider,
                )

                torch.manual_seed(int(args.seed))
                student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, pg=pg, device=device)
                load_info = load_student_from_v3_or_qad_dir(student, teacher, args.student_dir, tp_size=args.tp_size)

            # Avoid PyTorch CachingHostAllocator power-of-2 pinned-RAM bloat (~1.1 TiB locked Shmem across 968 shards/rank
            # plus ~408 GiB pinned checkpoint boundary pool resizing on 2K->16K) on full 40-layer 543.6B runs;
            # exact-byte NUMA-local pageable tensors keep total host RAM comfortably inside 1.77 TiB.
            pin_backing = cfg.n_layers < 8
            if not pin_backing:
                student._ckpt_pin_memory = False
            master_store = PinnedInt8MasterStore(
                ep_rank=rank,
                ep_world_size=world_size,
                local_rank=local_rank,
                pin_backing_store=pin_backing,
            )
            layer_order = _register_student_shards_into_master_store(student, master_store, bit_mode=bit_mode)
            registered_rates = sorted({master_store.shards[k].rate_id for k in layer_order})

            dq_cfg = DiscreteQADConfig(
                rate_id=master_store.shards[layer_order[0]].rate_id,
                mode=bit_mode,
                tau_trust=float(args.tau_trust),
                hysteresis_tau=float(args.hysteresis_tau),
                full_sweep_interval=int(args.full_sweep_interval),
                lr=float(args.lr),
                max_trust_ratio=float(args.max_trust_ratio),
                seed=int(args.seed),
                freeze_s0_during_discrete_gate=not args.post_flip_s0_refit,
                ep_rank=rank,
                ep_world_size=world_size,
            )

            start_step = 0
            if resume_snap_path is not None:
                start_step = master_store.load_nvme_snapshot(resume_snap_path)
                _sync_master_store_back_to_student(student, master_store, sync_s0=args.post_flip_s0_refit)
                if rank == 0:
                    print(f"[discrete-qad] Restored NVMe snapshot from {resume_snap_path} at step={start_step}", flush=True)

            use_cuda_engine = device.type == "cuda" and torch.cuda.is_available()
            engine: DiscreteWindowedQADEngine | None = None
            if use_cuda_engine:
                engine = DiscreteWindowedQADEngine(dq_cfg, master_store, device=device)

            grad_storage_dtype: Literal["fp32", "int8_rowwise"] = (
                "int8_rowwise"
                if (args.grad_storage == "int8_rowwise" or (args.grad_storage == "auto" and cfg.n_layers >= 8))
                else "fp32"
            )
            if rank == 0:
                rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / float(1 << 20)
                print(
                    f"[discrete-qad] engine={'cuda_DiscreteWindowedQADEngine' if engine is not None else 'cpu_reference'} "
                    f"tile_layout={load_info.get('tile_layout')} tp_chunks={load_info.get('tp_chunks')} "
                    f"shards={len(layer_order)} rates={registered_rates} "
                    f"pin_backing={pin_backing} grad_storage={grad_storage_dtype} "
                    f"rank0_maxrss_gib={rss_gib:.2f} engram_mmap={engram_provider is not None}",
                    flush=True,
                )

            tile_n = min(int(args.tile_block_n), max(8, int(schedule[0].input_ids.shape[1])))
            tile_v = min(int(args.tile_block_v), cfg.vocab_size)
            metrics_path = args.metrics_jsonl or str(out_dir / f"discrete_step{args.steps}_metrics.jsonl")

            all_tels: list[LayerStepTelemetry] = []
            t_run_start = time.perf_counter()

            for step_id in range(start_step + 1, int(args.steps) + 1):
                t_step_start = time.perf_counter()
                c_base = (step_id - 1) * eff_grad_accum
                step_mbs = [schedule[(c_base + j) % len(schedule)] for j in range(eff_grad_accum)]
                loss_val, kl_val, sparse_grads, sparse_tokens, expert_counts_cpu = (
                    _compute_routed_expert_gradients_accum(
                        student,
                        runner,
                        step_mbs,
                        tile_block_n=tile_n,
                        tile_block_v=tile_v,
                        grad_storage_dtype=grad_storage_dtype,
                    )
                )

                if engine is not None:
                    def _grad_provider(lid: int, mname: str) -> tuple[torch.Tensor, torch.Tensor, None]:
                        shard = master_store.shards[(lid, mname)]
                        g_b, nt_b = _materialize_bucket_grad(
                            shard, student, sparse_grads, sparse_tokens, expert_counts_cpu, device
                        )
                        return g_b, nt_b, None

                    step_tels = engine.step_streamed_layers(
                        layer_order,
                        _grad_provider,
                        step_id=step_id,
                        apply_post_flip_s0_refit=bool(args.post_flip_s0_refit),
                    )
                else:
                    def _cpu_grad_provider(lid: int, mname: str) -> tuple[torch.Tensor, torch.Tensor, None]:
                        shard = master_store.shards[(lid, mname)]
                        g_b, nt_b = _materialize_bucket_grad(
                            shard, student, sparse_grads, sparse_tokens, expert_counts_cpu, torch.device("cpu")
                        )
                        return g_b, nt_b, None

                    step_tels = _cpu_reference_discrete_step(
                        master_store,
                        dq_cfg,
                        layer_order,
                        _cpu_grad_provider,
                        step_id=step_id,
                        apply_post_flip_s0_refit=bool(args.post_flip_s0_refit),
                    )

                _sync_master_store_back_to_student(student, master_store, sync_s0=bool(args.post_flip_s0_refit))
                sparse_grads.clear()
                _try_malloc_trim()
                all_tels.extend(step_tels)
                step_elapsed_s = max(1e-3, time.perf_counter() - t_step_start)
                peak_vram_gib = (
                    float(torch.cuda.max_memory_allocated(device)) / float(1 << 30)
                    if device.type == "cuda"
                    else 0.0
                )

                if rank == 0:
                    max_sat = max((t.sat_frac for t in step_tels), default=0.0)
                    max_rev = max((t.reversal_rate_4step for t in step_tels), default=0.0)
                    tot_flips = sum(t.tiles_flipped for t in step_tels)
                    mean_flip_rate = sum(t.flip_rate for t in step_tels) / max(1, len(step_tels))
                    vit_ms = sum(t.viterbi_elapsed_ms for t in step_tels)
                    mean_snr = sum(t.dw_snr_vs_sqrt_steps_lsb for t in step_tels) / max(1, len(step_tels))
                    backends = sorted({t.viterbi_backend for t in step_tels})
                    print(
                        f"[discrete-qad] step={step_id}/{int(args.steps)} kl={kl_val:.5f} loss={loss_val:.5f} "
                        f"flips={tot_flips} flip_rate={mean_flip_rate:.5f} sat={max_sat:.5f} rev={max_rev:.5f} "
                        f"vit_ms={vit_ms:.1f} step_s={step_elapsed_s:.1f} peak_vram_gib={peak_vram_gib:.2f}",
                        flush=True,
                    )
                    append_metrics_jsonl(
                        metrics_path,
                        {
                            "timestamp_utc": utc_now_iso(),
                            "stage": "discrete_windowed_qad",
                            "step": step_id,
                            "loss": loss_val,
                            "kld": kl_val,
                            "sat_frac": max_sat,
                            "reversal_rate_4step": max_rev,
                            "tiles_flipped": tot_flips,
                            "flip_rate": mean_flip_rate,
                            "viterbi_elapsed_ms": round(vit_ms, 2),
                            "viterbi_backends": backends,
                            "dw_snr_vs_sqrt_steps_lsb": round(mean_snr, 4),
                            "full_sweep_ran": any(t.full_sweep_ran for t in step_tels),
                            "step_s": round(step_elapsed_s, 2),
                            "peak_vram_gib": round(peak_vram_gib, 3),
                        },
                    )
                if step_id % max(1, min(64, int(args.steps))) == 0 or step_id == int(args.steps):
                    master_store.save_nvme_snapshot(snap_dir, step=step_id)

            elapsed_s = max(1e-3, time.perf_counter() - t_run_start)
            gpu_hours_b = (elapsed_s * max(1, world_size)) / 3600.0

            # Summarize discrete health canaries
            if engine is not None:
                health = engine.summarize_health_canaries()
            else:
                per_rate: dict[str, list[float]] = {}
                for t in all_tels:
                    per_rate.setdefault(t.rate_id, []).append(t.flip_rate)
                health = {
                    "max_sat_frac": max((t.sat_frac for t in all_tels), default=0.0),
                    "sat_canary_pass": max((t.sat_frac for t in all_tels), default=0.0) < dq_cfg.sat_canary_limit,
                    "max_reversal_rate_4step": max((t.reversal_rate_4step for t in all_tels), default=0.0),
                    "reversal_canary_pass": max((t.reversal_rate_4step for t in all_tels), default=0.0) < dq_cfg.reversal_canary_limit,
                    "total_tiles_flipped": sum(t.tiles_flipped for t in all_tels),
                    "mean_flip_rate_by_rate": {r: sum(vs) / len(vs) for r, vs in per_rate.items()},
                    "pinned_host_bytes": master_store.total_pinned_bytes(),
                }
            vit_sec_per_step = (
                sum(t.viterbi_elapsed_ms for t in all_tels) / 1000.0 / float(max(1, int(args.steps) - start_step))
            )
            last_snr = all_tels[-1].dw_snr_vs_sqrt_steps_lsb if all_tels else None

            # Release ~695 GiB pinned master store before checkpoint export & A/B gate evaluation
            if engine is not None:
                del engine
                engine = None
            del master_store
            gc.collect()

            # Export lossless v3 N4 x K64 discrete checkpoint BEFORE A/B gate (so student memory can be reused!)
            manifest = export_student_checkpoint(
                student,
                out_dir,
                lock_file=args.lock_file,
                source_v3_dir=None,
                tp_size=args.tp_size,
                extra={
                    "stage": f"discrete_qad_{args.steps}step",
                    "steps": int(args.steps),
                    "hysteresis_tau": float(args.hysteresis_tau),
                    "lock_sha256": lock_sha,
                    "registered_rates": registered_rates,
                },
                stage_name=f"discrete_qad_{args.steps}step",
                pg=pg,
                rank=rank,
            )

            # Evaluate A/B gate across ALL ranks (prevents EP all_reduce deadlock & zero extra 20 GiB allocation!)
            gate_result: dict[str, Any] | None = None
            selected_ckpt = str(out_dir.resolve())
            if want_ab_gate:
                baseline_dir = Path(args.baseline_dir) if args.baseline_dir else Path(args.student_dir)

                # Score Arm B (current discrete student) first, then reload Arm A in-place (zero extra VRAM)
                kld_b_2k = evaluate_windows_kld(student, runner, wins_2k, block_n=tile_n, block_v=tile_v)
                kld_b_ood = evaluate_windows_kld(student, runner, wins_ood, block_n=tile_n, block_v=tile_v)

                load_student_from_v3_or_qad_dir(
                    student,
                    teacher,
                    baseline_dir,
                    tp_size=args.tp_size,
                    base_model_dir=args.teacher_dir,
                )
                kld_a_2k = evaluate_windows_kld(student, runner, wins_2k, block_n=tile_n, block_v=tile_v)
                kld_a_ood = evaluate_windows_kld(student, runner, wins_ood, block_n=tile_n, block_v=tile_v)

                if rank == 0:
                    arm_a = ArmEvaluation(
                        arm_name="continuous_only",
                        checkpoint_step=int(args.steps),
                        gpu_hours=gpu_hours_b,
                        kld_2k=sum(kld_a_2k) / len(kld_a_2k),
                        kld_ood=sum(kld_a_ood) / len(kld_a_ood),
                        kld_2k_samples=kld_a_2k,
                        kld_ood_samples=kld_a_ood,
                    )
                    arm_b = ArmEvaluation(
                        arm_name="continuous_plus_discrete",
                        checkpoint_step=int(args.steps),
                        gpu_hours=gpu_hours_b,
                        kld_2k=sum(kld_b_2k) / len(kld_b_2k),
                        kld_ood=sum(kld_b_ood) / len(kld_b_ood),
                        kld_2k_samples=kld_b_2k,
                        kld_ood_samples=kld_b_ood,
                        sat_frac=float(health["max_sat_frac"]),
                        reversal_rate_4step=float(health["max_reversal_rate_4step"]),
                        viterbi_sec_per_step=float(vit_sec_per_step),
                        flip_rate_by_rate=dict(health["mean_flip_rate_by_rate"]),
                        dw_snr_vs_sqrt_steps_lsb=last_snr,
                    )

                    checkpoints_map: dict[int, tuple[ArmEvaluation, ArmEvaluation]] = {}
                    raw_arms_map: dict[str, dict[str, Any]] = {}
                    if args.prev_gate_json and Path(args.prev_gate_json).is_file():
                        prev_doc = json.loads(Path(args.prev_gate_json).read_text(encoding="utf-8"))
                        for sk, pair in prev_doc.get("checkpoints_raw", {}).items():
                            s_int = int(sk)
                            checkpoints_map[s_int] = (
                                _arm_from_dict(pair["continuous_only"], "continuous_only", s_int),
                                _arm_from_dict(pair["continuous_plus_discrete"], "continuous_plus_discrete", s_int),
                            )
                            raw_arms_map[str(s_int)] = pair

                    checkpoints_map[int(args.steps)] = (arm_a, arm_b)
                    raw_arms_map[str(args.steps)] = {
                        "continuous_only": _arm_to_dict(arm_a),
                        "continuous_plus_discrete": _arm_to_dict(arm_b),
                    }

                    thresholds = GateThresholds(
                        min_extra_kld_drop=float(args.min_relative_drop),
                        bootstrap_seed=int(args.seed),
                    )
                    gate_result = evaluate_discrete_ab_gate(checkpoints_map, thresholds=thresholds)
                    gate_result["lock_sha256"] = lock_sha
                    gate_result["baseline_dir"] = str(baseline_dir.resolve())
                    gate_result["discrete_dir"] = str(out_dir.resolve())
                    gate_result["checkpoints_raw"] = raw_arms_map

                    selected_ckpt = (
                        str(out_dir.resolve())
                        if gate_result["decision"] == "PASS"
                        else str(baseline_dir.resolve())
                    )
                    gate_result["selected_checkpoint"] = selected_ckpt

                    if args.gate_out_json:
                        atomic_write_json(args.gate_out_json, gate_result)
                    if args.selected_pointer:
                        ptr = Path(args.selected_pointer)
                        ptr.parent.mkdir(parents=True, exist_ok=True)
                        tmp_ptr = ptr.with_suffix(ptr.suffix + ".tmp")
                        tmp_ptr.write_text(selected_ckpt + "\n", encoding="utf-8")
                        os.replace(tmp_ptr, ptr)

            if rank == 0:
                summary_doc = {
                    "schema_version": "trellismx.v2.discrete_qad_run.v1",
                    "timestamp_utc": utc_now_iso(),
                    "lock_sha256": lock_sha,
                    "bit_mode": bit_mode,
                    "steps": int(args.steps),
                    "hysteresis_tau": float(args.hysteresis_tau),
                    "engine_backend": "cuda_DiscreteWindowedQADEngine" if engine is not None else "cpu_reference",
                    "tile_layout": load_info.get("tile_layout"),
                    "tp_chunks": load_info.get("tp_chunks"),
                    "registered_rates": registered_rates,
                    "engram_provider_active": engram_provider is not None,
                    "health_canaries": health,
                    "gate_result": gate_result,
                    "selected_checkpoint": selected_ckpt,
                    "manifest_sha256": manifest.get("manifest_sha256", ""),
                }
                atomic_write_json(done_marker, summary_doc)
                decision_str = gate_result["decision"] if gate_result is not None else "NO_GATE"
                print(
                    f"[discrete-qad] DONE steps={args.steps} flips={health['total_tiles_flipped']} "
                    f"sat={health['max_sat_frac']:.6f} rates={registered_rates} "
                    f"gate={decision_str} selected={selected_ckpt}",
                    flush=True,
                )
        finally:
            if runner is not None:
                runner.close()
            elif engram_provider is not None:
                engram_provider.close()
    finally:
        destroy_distributed_context(use_dist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
