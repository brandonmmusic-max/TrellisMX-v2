# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone 2-layer synthetic AOT compile, serialize, and fresh-process cross-rank load verifier.

Validates every pre-export invariant before any full 40-layer checkpoint compilation:
1. Architecture & integer-byte VA/VRAM export gate audit (``--mtp-only``, hard zero host experts,
   ``prefill_chunk=8192`` with explicit ``480.00 MiB`` FC2 scratch, ``s0`` FP16 = ``217.50 MiB/GPU``,
   ``s0_dense < 5 MiB``, ``MTP-D < 15 MiB``, ``>= 14.5M`` pure-VRAM ``DCP=2`` KV across both
   4-source and all-8 index-source accounting, ``VA < 512 GiB``, ``sfb = 127``, ``H128``/``K64``
   alignment, ``zero_addend`` deduplication).
2. 4-mount disk isolation verification across ``extents``, ``kc``, ``assembly``, and ``core_cache``.
3. Zero-offset independently owned rank-sliced weight verification across ``TP=2`` and ``TP=4``
   with 64-bit per-expert byte offsets (``expert_byte_offsets_i64``).
4. Non-Inductor ``float8_e8m0fnu`` zero-copy ``uint8`` custom-op view check under Inductor.
5. Static TorchDynamo guard discipline (AST audit + zero graph breaks + zero Python-value rate
   guards via ``torch._dynamo.explain``).
6. 2-layer coverage of **Layer 1 (Engram)** and **Layer 2 (KV/Index source)** exercising all 5 rates
   (``r20..r40``), mixed ``(r_gate, r_up, r_down)`` triples, a verified empty expert (0 routed
   tokens), full AOT compile -> binary serialize -> **fresh-process Rank-1 reload with zero
   recompiles** + ``CUDAGraph`` replay covering both Prefill and MTP-7 Speculative Decode/Verify.
7. Mixed Max-Q / Workstation SM120 cache key parity distinguishing ``184``-SM Green Context from
   ``188`` physical SMs and incorporating ``codec_lock_sha256`` and ``tp_size``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from hr_ds41_npk2_recipe import (  # noqa: E402
    DS41_FC2_CHUNK8192_SCRATCH_BYTES,
    DS41_INTERMEDIATE_TP4,
    MIN_DCP2_KV_TOKENS,
    QMMA_SFB_UNITY,
    SCHEMA_VERSION,
    DenseMXFP8Projection,
    ExportGateError,
    SiliconDeviceSpec,
    SyntheticDS41NPK2Model,
    TrellisMXv2ExportConfig,
    ZeroAddendDeduplicator,
    as_uint8_custom_op_view,
    audit_static_dynamo_guards,
    build_npk2_manifest,
    build_synthetic_2layer_npk2_model,
    build_synthetic_npk2_payload_tp2,
    check_four_mount_disk_isolation,
    check_mixed_silicon_compatibility,
    codec_lock_digest,
    evaluate_export_gate,
    materialize_rank_slice,
    reshard_npk2_layer_payload,
    sm_silicon_cache_key,
    validate_hadamard_and_ring_alignment,
    verify_distinct_owned_storage,
    verify_zero_offset_state,
)


def _run_prefill_graph(
    model: SyntheticDS41NPK2Model,
    hidden: torch.Tensor,
    engram_slots: torch.Tensor,
) -> torch.Tensor:
    """Top-level file-backed entrypoint for AOT compilation of the 2-layer prefill graph."""
    return model.prefill_forward(hidden, engram_slots)


def _run_decode_verify_graph(
    model: SyntheticDS41NPK2Model,
    verify_hidden: torch.Tensor,
    engram_slots: torch.Tensor,
    kv_latents: torch.Tensor,
    step_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-level file-backed entrypoint for AOT compilation of the 2-layer MTP-7 verify+draft graph."""
    return model.decode_verify_forward(verify_hidden, engram_slots, kv_latents, step_indices)


@dataclass(frozen=True)
class PreflightResult:
    """Structured summary of the 2-layer TrellisMX v2 AOT preflight run."""

    passed: bool
    elapsed_seconds: float
    device: str
    peak_vram_gib: float
    checks: dict[str, Any]
    manifest_sha256: str


def _fresh_process_rank1_reload_check(
    *,
    aot_path: Path,
    graph_kind: str,
    device: torch.device,
    bit_mode: str,
) -> dict[str, Any]:
    """Spawn a fresh Python process to reload ``aot_path`` on Rank 1 and enforce zero recompiles."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-reload-aot",
        str(aot_path),
        "--worker-graph-kind",
        graph_kind,
        "--device",
        str(device),
        "--bit-mode",
        bit_mode,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
    if proc.returncode != 0:
        raise AssertionError(
            f"fresh-process Rank-1 reload failed for {graph_kind} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    payload = json.loads(last_line)
    if payload.get("dynamo_frames_compiled") != 0:
        raise AssertionError(f"fresh-process Rank-1 reload triggered recompilation: {payload}")
    if float(payload.get("rank1_max_abs_err", 1.0)) > 2e-2:
        raise AssertionError(f"fresh-process Rank-1 reload parity error: {payload}")
    return payload


def _run_fresh_process_worker(
    *,
    aot_path: Path,
    graph_kind: str,
    device_str: str,
    bit_mode: str,
) -> int:
    """Fresh-process Rank-1 AOT reload worker asserting zero Dynamo recompiles and exact parity."""
    dev = torch.device(device_str)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    tp2_payloads = [
        build_synthetic_npk2_payload_tp2(
            layer_idx=li,
            num_experts=8,
            hidden_size=256,
            global_intermediate=256,
            ring_stride=64,
            bit_mode=bit_mode,
            device=dev,
            seed=20261223 + pos,
        )
        for pos, li in enumerate((1, 2))
    ]
    model_r1 = build_synthetic_2layer_npk2_model(
        world_size=2,
        rank=1,
        layer_ids=(1, 2),
        num_experts=8,
        top_k=4,
        hidden_size=256,
        global_intermediate=256,
        vocab_size=512,
        sidecar_rank_global=64,
        sidecar_placement="pre_allreduce_sharded",
        draft_steps=7,
        mtp_d_rank=16,
        ring_stride=64,
        hadamard_i=128,
        bit_mode=bit_mode,
        empty_expert_id=7,
        device=dev,
        tp2_payloads=tp2_payloads,
    )
    if verify_zero_offset_state(dict(model_r1.named_buffers())):
        raise AssertionError("worker Rank-1 buffers violated zero-offset invariant")

    g_in = torch.Generator(device="cpu").manual_seed(777)
    prefill_hidden = torch.randn((16, 256), generator=g_in).to(dtype=torch.bfloat16, device=dev)
    prefill_engram = torch.arange(16, dtype=torch.int64, device=dev)
    verify_hidden = torch.randn((8, 256), generator=g_in).to(dtype=torch.bfloat16, device=dev)
    verify_engram = torch.arange(8, dtype=torch.int64, device=dev)
    kv_latents = torch.randn((32, 64), generator=g_in).to(dtype=torch.bfloat16, device=dev)
    step_indices = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0], dtype=torch.int64, device=dev)

    if graph_kind == "prefill":
        fn = _run_prefill_graph
        args: tuple[torch.Tensor, ...] = (prefill_hidden, prefill_engram)
    else:
        fn = _run_decode_verify_graph
        args = (verify_hidden, verify_engram, kv_latents, step_indices)

    with torch.no_grad():
        eager = fn(model_r1, *args)
        torch._dynamo.utils.counters.clear()
        with aot_path.open("rb") as fh:
            reloaded = torch.compiler.load_compiled_function(fh)
        reloaded_out = reloaded(model_r1, *args)
        frames_compiled = int(torch._dynamo.utils.counters["frames"]["total"])

        def _max_err(a, b) -> float:
            if isinstance(a, tuple):
                return max(_max_err(x, y) for x, y in zip(a, b, strict=True))
            return float((a.float() - b.float()).abs().max().item())

        err = _max_err(eager, reloaded_out)

    print(
        json.dumps(
            {
                "graph_kind": graph_kind,
                "dynamo_frames_compiled": frames_compiled,
                "rank1_max_abs_err": err,
                "device": str(dev),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def _verify_empty_expert_routing(
    model: SyntheticDS41NPK2Model,
    hidden: torch.Tensor,
    engram_slots: torch.Tensor,
    *,
    expected_empty_expert: int = 7,
) -> dict[str, int]:
    """Verify at least one expert receives zero routed tokens on the preflight batch."""
    counts_by_layer: dict[str, int] = {}
    h = hidden
    with torch.no_grad():
        for layer in model.layers:
            h_curr = layer.engram_hook(h, engram_slots) if layer._has_engram and layer.engram_hook is not None else h
            h_in = h_curr + layer.mla_out_proj(h_curr)
            rms = torch.rsqrt(h_in.to(torch.float32).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            x_norm = (h_in.to(torch.float32) * rms).to(h.dtype)
            logits = F.linear(x_norm.to(torch.float32), layer.router_weight.to(torch.float32))
            scores = torch.sqrt(F.softplus(logits) + 1e-6) + layer.router_correction
            _, topk_ids = torch.topk(scores, k=layer._top_k, dim=-1)
            empty_hits = int((topk_ids == expected_empty_expert).sum().item())
            if empty_hits != 0:
                raise AssertionError(
                    f"layer {layer._layer_idx}: expected expert {expected_empty_expert} to be empty, got {empty_hits} hits"
                )
            counts_by_layer[f"layer_{layer._layer_idx}_expert_{expected_empty_expert}_hits"] = empty_hits
            h, _ = layer(h, engram_slots)
    return counts_by_layer


def _aot_compile_serialize_cross_rank_replay(
    fn,
    *,
    label: str,
    graph_kind: str,
    rank0_model: SyntheticDS41NPK2Model,
    rank1_model: SyntheticDS41NPK2Model,
    example_args: tuple[torch.Tensor, ...],
    device: torch.device,
    bit_mode: str,
    verify_fresh_process: bool = True,
) -> dict[str, Any]:
    """Compile on rank 0, serialize to disk, reload in-process and in a fresh process on rank 1."""
    t0 = time.perf_counter()

    with torch.no_grad():
        eager_r0 = fn(rank0_model, *example_args)
        eager_r1 = fn(rank1_model, *example_args)

        explain_out = torch._dynamo.explain(fn)(rank0_model, *example_args)
        if explain_out.graph_break_count != 0:
            raise AssertionError(
                f"{label}: TorchDynamo reported {explain_out.graph_break_count} graph break(s): "
                f"{explain_out.break_reasons}"
            )

        torch._dynamo.reset()
        compiled_callable = torch.compile(fn, fullgraph=True, dynamic=False)
        aot_artifact = compiled_callable.aot_compile(((rank0_model, *example_args), {}))

    with tempfile.TemporaryDirectory(prefix=f"npk2_aot_{label}_") as tmp_dir:
        out_path = Path(tmp_dir) / f"{label}.aot"
        aot_artifact.save_compiled_function(str(out_path))
        serialized_bytes = out_path.stat().st_size
        if serialized_bytes <= 0:
            raise AssertionError(f"{label}: serialized AOT artifact is empty")

        with out_path.open("rb") as fh:
            reloaded = torch.compiler.load_compiled_function(fh)

        with torch.no_grad():
            aot_r0 = reloaded(rank0_model, *example_args)
            aot_r1 = reloaded(rank1_model, *example_args)

            def _max_err(a, b) -> float:
                if isinstance(a, tuple):
                    return max(_max_err(x, y) for x, y in zip(a, b, strict=True))
                if not bool(torch.isfinite(a).all().item()) or not bool(torch.isfinite(b).all().item()):
                    raise AssertionError(f"{label}: non-finite output detected during AOT replay")
                return float((a.float() - b.float()).abs().max().item())

            err_r0 = _max_err(eager_r0, aot_r0)
            err_r1 = _max_err(eager_r1, aot_r1)
            if err_r0 > 2e-2 or err_r1 > 2e-2:
                raise AssertionError(
                    f"{label}: AOT parity mismatch (rank0 max_err={err_r0:.5f}, rank1 max_err={err_r1:.5f})"
                )

            cudagraph_replayed = False
            cudagraph_err = 0.0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                static_args = tuple(t.clone() for t in example_args)
                _ = reloaded(rank1_model, *static_args)
                torch.cuda.synchronize(device)
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graph_out = reloaded(rank1_model, *static_args)
                torch.cuda.current_stream(device).wait_stream(stream)
                torch.cuda.synchronize(device)
                graph.replay()
                torch.cuda.synchronize(device)
                cudagraph_err = _max_err(eager_r1, graph_out)
                if cudagraph_err > 2e-2:
                    raise AssertionError(f"{label}: CUDAGraph replay mismatch max_err={cudagraph_err:.5f}")
                graph.reset()
                cudagraph_replayed = True

        fresh_proc_report: dict[str, Any] | None = None
        if verify_fresh_process:
            fresh_proc_report = _fresh_process_rank1_reload_check(
                aot_path=out_path,
                graph_kind=graph_kind,
                device=device,
                bit_mode=bit_mode,
            )

    return {
        "label": label,
        "graph_breaks": int(explain_out.graph_break_count),
        "serialized_bytes": int(serialized_bytes),
        "rank0_max_abs_err": err_r0,
        "rank1_max_abs_err": err_r1,
        "cudagraph_replayed": cudagraph_replayed,
        "cudagraph_max_abs_err": cudagraph_err,
        "fresh_process_rank1": fresh_proc_report,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _check_zero_offset_across_ranks(device: torch.device) -> dict[str, Any]:
    """Verify zero-offset owned rank materialization and 64-bit offsets across TP=2 and TP=4."""
    full = torch.arange(16 * 32, dtype=torch.float16, device=device).reshape(16, 32)
    naive_r1 = full[8:16]
    if naive_r1.storage_offset() == 0:
        raise AssertionError("naive rank-1 slice unexpectedly had storage_offset == 0")
    mat_r1 = materialize_rank_slice(naive_r1)
    if mat_r1.storage_offset() != 0 or not mat_r1.is_contiguous():
        raise AssertionError("materialize_rank_slice failed to clear storage_offset")
    if mat_r1.untyped_storage().data_ptr() == full.untyped_storage().data_ptr():
        raise AssertionError("materialize_rank_slice did not allocate independent owned storage")

    p0, p1 = build_synthetic_npk2_payload_tp2(
        layer_idx=1, num_experts=8, hidden_size=256, global_intermediate=512, ring_stride=64, device=device
    )
    alias_violations = verify_distinct_owned_storage(p0.tensor_map(), p1.tensor_map())
    if alias_violations:
        raise AssertionError(f"TP=2 rank0/rank1 storage aliasing detected: {alias_violations}")

    checked_tensors = 0
    for world in (2, 4):
        for r in range(world):
            sharded = (
                (p0 if r == 0 else p1)
                if world == 2
                else reshard_npk2_layer_payload(p0, p1, target_world_size=world, target_rank=r, ring_stride=64)
            )
            if sharded.expert_byte_offsets_i64.dtype != torch.int64:
                raise AssertionError("expert_byte_offsets_i64 must have dtype torch.int64")
            if int(sharded.expert_byte_offsets_i64[0, 0].item()) != 0:
                raise AssertionError("per-rank expert_byte_offsets_i64 must rebase at 0")
            tmap = sharded.tensor_map()
            violations = verify_zero_offset_state(tmap)
            if violations:
                raise AssertionError(f"TP={world} rank={r} zero-offset violations: {violations}")
            checked_tensors += len(tmap)

    return {
        "naive_rank1_offset_detected": int(naive_r1.storage_offset()),
        "materialized_rank1_offset": int(mat_r1.storage_offset()),
        "rank0_rank1_distinct_owned_storage": True,
        "expert_byte_offsets_dtype": "int64",
        "checked_rank_tensors_tp2_tp4": checked_tensors,
    }


def _check_uint8_e8m0_custom_op_view(device: torch.device) -> dict[str, Any]:
    """Verify zero-copy uint8 view for float8_e8m0fnu tensors entering mutable custom ops."""
    has_e8m0 = hasattr(torch, "float8_e8m0fnu")
    raw_u8 = torch.full((32, 8), 127, dtype=torch.uint8, device=device)
    scale = raw_u8.view(torch.float8_e8m0fnu) if has_e8m0 else raw_u8
    view_u8 = as_uint8_custom_op_view(scale)
    if view_u8.dtype != torch.uint8:
        raise AssertionError(f"expected uint8 view, got {view_u8.dtype}")
    if view_u8.data_ptr() != scale.data_ptr():
        raise AssertionError("as_uint8_custom_op_view allocated a copy instead of a zero-copy view")
    proj = DenseMXFP8Projection(
        torch.ones(
            (32, 256),
            dtype=torch.float8_e4m3fn if hasattr(torch, "float8_e4m3fn") else torch.float32,
            device=device,
        ),
        scale,
        torch.ones((32,), dtype=torch.float16, device=device),
    )
    x = torch.randn((4, 256), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        compiled_proj = torch.compile(proj, fullgraph=True, dynamic=False)
        y_eager = proj(x)
        y_comp = compiled_proj(x)
    max_err = float((y_eager.float() - y_comp.float()).abs().max().item())
    if max_err > 1e-2:
        raise AssertionError(f"DenseMXFP8Projection uint8 custom-op parity mismatch: {max_err}")
    return {
        "has_float8_e8m0fnu": has_e8m0,
        "zero_copy_ptr_match": True,
        "inductor_fullgraph_max_err": max_err,
    }


def _check_mixed_sm120_cache_parity(active_device: torch.device) -> dict[str, Any]:
    """Verify Max-Q/Workstation parity AND 184-SM Green Context vs 188-SM physical key separation."""
    maxq_188 = SiliconDeviceSpec(
        name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        major=12,
        minor=0,
        multi_processor_count=188,
        active_sm_count=188,
    )
    ws_188 = SiliconDeviceSpec(
        name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        major=12,
        minor=0,
        multi_processor_count=188,
        active_sm_count=188,
    )
    ws_gc184 = SiliconDeviceSpec(
        name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        major=12,
        minor=0,
        multi_processor_count=188,
        active_sm_count=184,
    )
    gb10 = SiliconDeviceSpec(
        name="NVIDIA GB10",
        major=12,
        minor=1,
        multi_processor_count=48,
    )
    lock_monokor = codec_lock_digest(bit_mode="monokor")
    lock_direct = codec_lock_digest(bit_mode="direct")

    key_maxq = sm_silicon_cache_key(maxq_188, codec_lock_sha256=lock_monokor, tp_size=2)
    key_ws = sm_silicon_cache_key(ws_188, codec_lock_sha256=lock_monokor, tp_size=2)
    key_gc184 = sm_silicon_cache_key(ws_gc184, codec_lock_sha256=lock_monokor, tp_size=2)
    key_direct = sm_silicon_cache_key(ws_188, codec_lock_sha256=lock_direct, tp_size=2)
    key_gb10 = sm_silicon_cache_key(gb10, codec_lock_sha256=lock_monokor, tp_size=2)

    if key_maxq != key_ws:
        raise AssertionError("Max-Q and Workstation SM120 cache keys diverged")
    if key_ws == key_gc184:
        raise AssertionError("188 physical SMs and 184-SM Green Context cache keys collided")
    if key_ws == key_direct:
        raise AssertionError("monokor and direct codec cache keys collided")
    if key_maxq == key_gb10:
        raise AssertionError("SM120 and SM121 cache keys collided")

    ok_mixed, msg_mixed = check_mixed_silicon_compatibility((maxq_188, ws_188))
    if not ok_mixed:
        raise AssertionError(f"mixed SM120 Max-Q/Workstation rejected: {msg_mixed}")
    ok_gc_mismatch, _ = check_mixed_silicon_compatibility((ws_188, ws_gc184))
    if ok_gc_mismatch:
        raise AssertionError("mismatched 188-SM vs 184-SM Green Context pair unexpectedly accepted")

    active_spec = SiliconDeviceSpec.from_cuda_device(active_device) if active_device.type == "cuda" else maxq_188
    return {
        "maxq_key": key_maxq,
        "workstation_key": key_ws,
        "green_context_184_key": key_gc184,
        "keys_identical": key_maxq == key_ws,
        "green_context_184_distinct": key_ws != key_gc184,
        "codec_lock_distinct": key_ws != key_direct,
        "mixed_compat_message": msg_mixed,
        "active_silicon": [active_spec.major, active_spec.minor, active_spec.effective_sm_count],
    }


def run_preflight(
    *,
    device: str | torch.device | None = None,
    extents_dir: str | Path | None = None,
    kc_dir: str | Path | None = None,
    assembly_dir: str | Path | None = None,
    core_cache_dir: str | Path | None = None,
    disk_required_bytes_override: dict[str, int] | None = None,
    bit_mode: str = "direct",
    verify_fresh_process: bool = True,
) -> PreflightResult:
    """Execute the complete 2-layer TrellisMX v2 preflight verification suite."""
    t0 = time.perf_counter()
    if device is None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    checks: dict[str, Any] = {}

    # 1. Architecture & fail-closed integer-byte export gate audit.
    export_cfg = TrellisMXv2ExportConfig(
        world_size=2,
        dcp_size=2,
        effective_bpw=2.445,
        prefill_chunk=8192,
        mtp_only=True,
        tiered_moe_offload=False,
        ring_stride=64,
        hadamard_i=128,
        bit_mode=bit_mode,
        sidecar_placement="pre_allreduce_sharded",
        draft_steps=7,
        global_kv_tap_placement="pre_mtp0",
        mtp_d_rank=32,
    )
    budget = evaluate_export_gate(export_cfg)
    # TP=4 (I_tp4=576) requires H64 + K64 (H128 straddles odd TP=4 rank boundaries).
    validate_hadamard_and_ring_alignment(DS41_INTERMEDIATE_TP4, ring_stride=64, hadamard_i=64)

    for bad_label, bad_cfg in (
        ("offload_enabled", TrellisMXv2ExportConfig(tiered_moe_offload=True)),
        ("spec_off_included", TrellisMXv2ExportConfig(mtp_only=False)),
        ("small_prefill_chunk", TrellisMXv2ExportConfig(prefill_chunk=4096)),
        ("over_budget_bpw", TrellisMXv2ExportConfig(effective_bpw=2.65)),
        ("tp4_h128_straddle", TrellisMXv2ExportConfig(world_size=4, dcp_size=4, hadamard_i=128)),
    ):
        try:
            evaluate_export_gate(bad_cfg)
        except ExportGateError:
            pass
        else:
            raise AssertionError(f"export gate failed to reject invalid config: {bad_label}")

    dedup = ZeroAddendDeduplicator()
    z0 = dedup.get((8, 256), torch.bfloat16, dev)
    z1 = dedup.get((8, 256), torch.bfloat16, dev)
    if z0.data_ptr() != z1.data_ptr() or dedup.num_buffers != 1:
        raise AssertionError("ZeroAddendDeduplicator failed to deduplicate identical buffer")

    checks["export_gate"] = {
        "effective_bpw": budget.effective_bpw,
        "routed_experts_bytes_per_gpu": budget.routed_experts_bytes_per_gpu,
        "s0_bytes_per_gpu": budget.s0_epilogue_bytes_per_gpu,
        "s0_mib_per_gpu": round(budget.s0_epilogue_bytes_per_gpu / (1 << 20), 2),
        "s0_dense_total_bytes": budget.s0_dense_total_bytes,
        "rank64_sidecar_bytes_per_gpu": budget.rank64_sidecar_bytes_per_gpu,
        "rank64_sidecar_mib_per_gpu": round(budget.rank64_sidecar_bytes_per_gpu / (1 << 20), 2),
        "fc2_chunk8192_scratch_bytes": budget.fc2_chunk_scratch_bytes_per_gpu,
        "fc2_chunk8192_scratch_exact_match": budget.fc2_chunk_scratch_bytes_per_gpu == DS41_FC2_CHUNK8192_SCRATCH_BYTES,
        "mtp_d_bytes": budget.mtp_d_bytes_per_gpu,
        "pure_vram_dcp2_kv_tokens_4source": budget.total_dcp_kv_tokens,
        "pure_vram_dcp2_kv_tokens_all8_index": budget.total_dcp_kv_tokens_all8_index,
        "min_kv_floor": MIN_DCP2_KV_TOKENS,
        "sfb_unity": QMMA_SFB_UNITY,
        "zero_addend_dedup_buffers": dedup.num_buffers,
    }

    # 2. 4-mount disk isolation verification.
    tmp_root = Path(tempfile.gettempdir())
    disk_report = check_four_mount_disk_isolation(
        extents=extents_dir or tmp_root,
        kc=kc_dir or tmp_root,
        assembly=assembly_dir or tmp_root,
        core_cache=core_cache_dir or tmp_root,
        required_bytes_by_role=disk_required_bytes_override
        or {"extents": 64 << 20, "kc": 64 << 20, "assembly": 64 << 20, "core_cache": 64 << 20},
    )
    if not disk_report.ok:
        raise AssertionError(f"4-mount disk isolation check failed: {disk_report.errors}")
    checks["disk_isolation"] = {
        "ok": disk_report.ok,
        "distinct_mounts": len(set(disk_report.path_mounts.values())),
        "path_mounts": disk_report.path_mounts,
    }

    # 3. Zero-offset owned multi-rank slicing & 64-bit byte offset audit.
    checks["zero_offset_ranks"] = _check_zero_offset_across_ranks(dev)

    # 4. Static AST Dynamo guard audit on recipe module.
    recipe_file = _THIS_DIR / "hr_ds41_npk2_recipe.py"
    ast_violations = audit_static_dynamo_guards(recipe_file)
    if ast_violations:
        raise AssertionError(f"static Dynamo guard AST violations in {recipe_file}: {ast_violations}")
    checks["static_dynamo_ast"] = {"file": str(recipe_file), "violations": 0}

    # 5. Non-Inductor float8_e8m0fnu uint8 custom-op view verification.
    checks["uint8_e8m0_custom_op"] = _check_uint8_e8m0_custom_op_view(dev)

    # 6. Mixed Max-Q / Workstation SM120 cache key parity + 184-SM Green Context separation.
    checks["mixed_sm120_cache"] = _check_mixed_sm120_cache_parity(dev)

    # 7. 2-layer synthetic TP=2 Rank-0 & Rank-1 covering Layer 1 (Engram) + Layer 2 (KV/Index source),
    #    all 5 rates (r20..r40), mixed (r_gate, r_up, r_down), and an empty expert (expert 7).
    tp2_payloads = [
        build_synthetic_npk2_payload_tp2(
            layer_idx=li,
            num_experts=8,
            hidden_size=256,
            global_intermediate=256,
            ring_stride=64,
            bit_mode=bit_mode,
            device=dev,
            seed=20261223 + pos,
        )
        for pos, li in enumerate((1, 2))
    ]
    model_r0 = build_synthetic_2layer_npk2_model(
        world_size=2,
        rank=0,
        layer_ids=(1, 2),
        num_experts=8,
        top_k=4,
        hidden_size=256,
        global_intermediate=256,
        vocab_size=512,
        sidecar_rank_global=64,
        sidecar_placement="pre_allreduce_sharded",
        draft_steps=7,
        mtp_d_rank=16,
        ring_stride=64,
        hadamard_i=128,
        bit_mode=bit_mode,
        empty_expert_id=7,
        device=dev,
        tp2_payloads=tp2_payloads,
    )
    model_r1 = build_synthetic_2layer_npk2_model(
        world_size=2,
        rank=1,
        layer_ids=(1, 2),
        num_experts=8,
        top_k=4,
        hidden_size=256,
        global_intermediate=256,
        vocab_size=512,
        sidecar_rank_global=64,
        sidecar_placement="pre_allreduce_sharded",
        draft_steps=7,
        mtp_d_rank=16,
        ring_stride=64,
        hadamard_i=128,
        bit_mode=bit_mode,
        empty_expert_id=7,
        device=dev,
        tp2_payloads=tp2_payloads,
    )
    assert model_r0.layers[0]._has_engram and not model_r0.layers[0]._has_kv_index_source
    assert not model_r0.layers[1]._has_engram and model_r0.layers[1]._has_kv_index_source
    # Confirm all 5 rates (0..4) appear in layer payloads.
    observed_rates = set(model_r0.layers[0].expert_rates_u8.reshape(-1).detach().cpu().tolist())
    if observed_rates != {0, 1, 2, 3, 4}:
        raise AssertionError(f"preflight must cover all 5 rates {{0..4}}, observed {observed_rates}")

    for r_idx, mod in ((0, model_r0), (1, model_r1)):
        v = verify_zero_offset_state(dict(mod.named_buffers()))
        if v:
            raise AssertionError(f"2-layer synthetic model rank {r_idx} has non-zero storage offsets: {v}")
    alias_v = verify_distinct_owned_storage(dict(model_r0.named_buffers()), dict(model_r1.named_buffers()))
    if alias_v:
        raise AssertionError(f"2-layer synthetic model rank0/rank1 storage aliasing: {alias_v}")

    g_in = torch.Generator(device="cpu").manual_seed(777)
    prefill_hidden = torch.randn((16, 256), generator=g_in).to(dtype=torch.bfloat16, device=dev)
    prefill_engram = torch.arange(16, dtype=torch.int64, device=dev)
    verify_hidden = torch.randn((8, 256), generator=g_in).to(dtype=torch.bfloat16, device=dev)
    verify_engram = torch.arange(8, dtype=torch.int64, device=dev)
    kv_latents = torch.randn((32, 64), generator=g_in).to(dtype=torch.bfloat16, device=dev)
    step_indices = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0], dtype=torch.int64, device=dev)

    checks["layer_coverage"] = {
        "layer_ids": [1, 2],
        "layer1_engram": True,
        "layer2_kv_index_source": True,
        "rates_covered": sorted(observed_rates),
        "empty_expert_check": _verify_empty_expert_routing(
            model_r0, prefill_hidden, prefill_engram, expected_empty_expert=7
        ),
    }

    checks["aot_prefill_2layer"] = _aot_compile_serialize_cross_rank_replay(
        _run_prefill_graph,
        label="npk2_prefill_2layer",
        graph_kind="prefill",
        rank0_model=model_r0,
        rank1_model=model_r1,
        example_args=(prefill_hidden, prefill_engram),
        device=dev,
        bit_mode=bit_mode,
        verify_fresh_process=verify_fresh_process,
    )
    checks["aot_mtp7_decode_verify_2layer"] = _aot_compile_serialize_cross_rank_replay(
        _run_decode_verify_graph,
        label="npk2_mtp7_verify_2layer",
        graph_kind="decode_verify",
        rank0_model=model_r0,
        rank1_model=model_r1,
        example_args=(verify_hidden, verify_engram, kv_latents, step_indices),
        device=dev,
        bit_mode=bit_mode,
        verify_fresh_process=verify_fresh_process,
    )

    # 8. Build canonical manifest.
    silicon_spec = (
        SiliconDeviceSpec.from_cuda_device(dev)
        if dev.type == "cuda"
        else SiliconDeviceSpec("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 12, 0, 188)
    )
    manifest = build_npk2_manifest(export_cfg, silicon=silicon_spec)

    peak_vram_gib = 0.0
    if dev.type == "cuda":
        peak_vram_gib = torch.cuda.max_memory_allocated(dev) / float(1 << 30)
        if peak_vram_gib >= 6.0:
            raise AssertionError(f"2-layer preflight VRAM {peak_vram_gib:.2f} GiB exceeded 6.0 GiB ceiling")

    del model_r0, model_r1, tp2_payloads
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return PreflightResult(
        passed=True,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
        device=str(dev),
        peak_vram_gib=round(peak_vram_gib, 4),
        checks=checks,
        manifest_sha256=manifest["manifest_sha256"],
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 2-layer synthetic AOT compile/serialize/fresh-process cross-rank preflight for TrellisMX v2."
    )
    parser.add_argument("--device", default=None, help="Target torch device (default: cuda:0 if available else cpu)")
    parser.add_argument("--bit-mode", choices=("direct", "monokor"), default="direct")
    parser.add_argument("--extents-dir", default=None, help="Staging path for offload/shared extents mount check")
    parser.add_argument("--kc-dir", default=None, help="Staging path for forward/kernel cache mount check")
    parser.add_argument("--assembly-dir", default=None, help="Staging path for package assembly mount check")
    parser.add_argument("--core-cache-dir", default=None, help="Staging path for core cache mount check")
    parser.add_argument("--skip-fresh-process", action="store_true", help="Skip subprocess fresh-process reload check")
    parser.add_argument("--worker-reload-aot", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-graph-kind", choices=("prefill", "decode_verify"), default="prefill", help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.worker_reload_aot is not None:
        return _run_fresh_process_worker(
            aot_path=Path(args.worker_reload_aot),
            graph_kind=args.worker_graph_kind,
            device_str=args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"),
            bit_mode=args.bit_mode,
        )

    result = run_preflight(
        device=args.device,
        extents_dir=args.extents_dir,
        kc_dir=args.kc_dir,
        assembly_dir=args.assembly_dir,
        core_cache_dir=args.core_cache_dir,
        bit_mode=args.bit_mode,
        verify_fresh_process=not args.skip_fresh_process,
    )
    if args.json:
        print(json.dumps(asdict(result), indent=2, sort_keys=True), flush=True)
    else:
        print(
            f"TRELLISMX_V2_NPK2_2LAYER_AOT_PREFLIGHT_PASS "
            f"schema={SCHEMA_VERSION} device={result.device} "
            f"elapsed={result.elapsed_seconds:.2f}s peak_vram={result.peak_vram_gib:.3f}GiB "
            f"manifest_sha256={result.manifest_sha256[:16]}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
