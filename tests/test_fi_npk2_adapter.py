"""Unit and torch.compile AOT tests for the TrellisMX v2 (procedural NPK 2.0) adapter and custom op."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flare_integration.fi_npk2_adapter import (  # noqa: E402
    LANE_RING_K64,
    LANE_RING_K128,
    NPK2_ACTIVATION,
    NPK2_ALPHABET,
    NPK2_BOUNDARY,
    NPK2_C_CONST,
    NPK2_CODEC_LABEL,
    NPK2_M_CONST_BY_MODE,
    NPK2_PROJECTIONS,
    NPK2_RATES,
    NPK2_RATE_CODE,
    NPK2_RATE_TILE_U32,
    NPK2_SCALE_MODE,
    NPK2_SCHEMA_V3,
    NPK2_SWIGLU_LIMIT,
    NPK2_TILE_WEIGHTS,
    NPK2_VARIANT_PRIMARY,
    Npk2LayerAdapter,
    VramBudgetExceededError,
    VramBudgetSpec,
    check_zero_host_experts_vram_budget,
    load_npk2_rank_sidecar,
    materialize_rank_slice,
    require_zero_offset_contiguous,
    silicon_cache_key_from_props,
    validate_lane_ring_stride,
)
from flare_integration.fi_npk2_custom_op import (  # noqa: E402
    BIT_MODE_DIRECT,
    BIT_MODE_MONOKOR,
    NPK2_SFB_UNIT_EXPONENT,
    trellismx_v2_moe_forward,
    view_e8m0_as_u8,
    view_u8_as_e8m0,
)


def _make_synthetic_v3_sidecar(
    *,
    num_experts: int = 10,
    hidden_size: int = 512,
    intermediate_size: int = 128,
    top_k: int = 2,
    tp_size: int = 2,
    rank: int = 0,
    layer: int = 0,
    lane_ring_stride: int = LANE_RING_K64,
    bit_mode: str = "direct",
    residual_rank: int = 64,
    include_residual: bool = True,
    include_s0_dense: bool = True,
    seed: int = 1234,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Decoupled 3-matrix rates: deliberately assign distinct rates across
    # (r_gate, r_up, r_down) covering all 5 rates r20..r40.
    expert_rate_u8 = torch.empty((num_experts, 3), dtype=torch.uint8)
    for e in range(num_experts):
        expert_rate_u8[e, 0] = e % 5  # gate
        expert_rate_u8[e, 1] = (e + 2) % 5  # up (asymmetric vs gate)
        expert_rate_u8[e, 2] = (e + 3) % 5  # down

    expert_slot_u16 = torch.empty((num_experts, 3), dtype=torch.int16)
    for p in range(3):
        seen = [0] * 5
        for e in range(num_experts):
            c = int(expert_rate_u8[e, p])
            expert_slot_u16[e, p] = seen[c]
            seen[c] += 1

    tiles_per_matrix = (hidden_size * intermediate_size) // NPK2_TILE_WEIGHTS
    tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": expert_rate_u8,
        "expert_slot_u16": expert_slot_u16,
    }

    for proj_idx, proj in enumerate(NPK2_PROJECTIONS):
        for rate_name in NPK2_RATES:
            code = NPK2_RATE_CODE[rate_name]
            count = int((expert_rate_u8[:, proj_idx] == code).sum().item())
            if count == 0:
                continue
            tile_u32 = NPK2_RATE_TILE_U32[rate_name]
            bank = torch.randint(
                -2**31,
                2**31 - 1,
                (count, tiles_per_matrix, tile_u32),
                dtype=torch.int32,
                generator=gen,
            ).contiguous()
            tensors[f"{proj}_trellis_{rate_name}"] = bank

    tensors["s0_gate_fp16"] = (
        torch.rand((num_experts, intermediate_size), generator=gen) * 0.5 + 0.25
    ).to(torch.float16)
    tensors["s0_up_fp16"] = (
        torch.rand((num_experts, intermediate_size), generator=gen) * 0.5 + 0.25
    ).to(torch.float16)
    tensors["s0_down_fp16"] = (
        torch.rand((num_experts, hidden_size), generator=gen) * 0.5 + 0.25
    ).to(torch.float16)
    tensors["gate_up_suh_fp16"] = (
        torch.rand((hidden_size,), generator=gen) * 0.5 + 0.5
    ).to(torch.float16)
    tensors["down_svh_fp16"] = (
        torch.rand((hidden_size,), generator=gen) * 0.5 + 0.5
    ).to(torch.float16)
    tensors["intermediate_scales_fp16"] = (
        torch.rand((num_experts, 3 * intermediate_size), generator=gen) * 0.5 + 0.5
    ).to(torch.float16)

    if include_residual and residual_rank > 0:
        rank_local = residual_rank // tp_size
        tensors["residual_u_bf16"] = (
            torch.randn((hidden_size, rank_local), generator=gen) * 0.02
        ).to(torch.bfloat16)
        tensors["residual_v_bf16"] = (
            torch.randn((hidden_size, rank_local), generator=gen) * 0.02
        ).to(torch.bfloat16)

    s0_dense = None
    if include_s0_dense:
        s0_dense = {
            "q_a_proj": (torch.rand((hidden_size,), generator=gen) * 0.5 + 0.5).to(
                torch.float16
            ),
            "shared_down": (torch.rand((hidden_size,), generator=gen) * 0.5 + 0.5).to(
                torch.float16
            ),
        }

    metadata: dict[str, object] = {
        "schema": NPK2_SCHEMA_V3,
        "law": NPK2_CODEC_LABEL,
        "variant": NPK2_VARIANT_PRIMARY,
        "bit_mode": bit_mode,
        "m_const": hex(NPK2_M_CONST_BY_MODE[bit_mode]),
        "c_const": hex(NPK2_C_CONST),
        "gain": "1.0,1.0,1.0,1.0,1.0",
        "alphabet": NPK2_ALPHABET,
        "scale": NPK2_SCALE_MODE,
        "boundary": NPK2_BOUNDARY,
        "activation": NPK2_ACTIVATION,
        "swiglu_limit": str(NPK2_SWIGLU_LIMIT),
        "rate_set": ",".join(NPK2_RATES),
        "lane_ring_stride": str(lane_ring_stride),
        "layer": str(layer),
        "rank": str(rank),
        "tp_size": str(tp_size),
        "num_experts": str(num_experts),
        "hidden_size": str(hidden_size),
        "intermediate_size": str(intermediate_size),
        "global_intermediate": str(intermediate_size * tp_size),
        "top_k": str(top_k),
        "experts_start": "0",
        "residual_rank": str(residual_rank if include_residual else 0),
    }

    sidecar = load_npk2_rank_sidecar(
        tensors,
        metadata,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tp_size=tp_size,
        rank=rank,
        layer=layer,
        s0_dense=s0_dense,
    )
    return sidecar, tensors, metadata, s0_dense


def _make_inputs(
    *,
    tokens: int = 4,
    hidden_size: int = 512,
    num_experts: int = 10,
    top_k: int = 2,
    use_e8m0: bool = True,
):
    gen = torch.Generator(device="cpu").manual_seed(99)
    x = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, generator=gen)
    raw_u8 = torch.randint(
        125, 130, (tokens, hidden_size // 32), dtype=torch.uint8, generator=gen
    )
    if use_e8m0 and hasattr(torch, "float8_e8m0fnu"):
        a_scales = raw_u8.view(torch.float8_e8m0fnu)
    else:
        a_scales = raw_u8
    topk_ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, generator=gen)
    topk_weights = torch.softmax(
        torch.randn((tokens, top_k), dtype=torch.float32, generator=gen), dim=-1
    )
    return x, a_scales, topk_weights, topk_ids


# --------------------------------------------------------------------------- #
# 1. Zero-copy uint8 <-> float8_e8m0fnu roundtrip
# --------------------------------------------------------------------------- #


def test_uint8_e8m0_zero_copy_roundtrip() -> None:
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch build lacks float8_e8m0fnu")

    all_bytes = torch.arange(256, dtype=torch.uint8).reshape(8, 32).contiguous()
    e8m0 = view_u8_as_e8m0(all_bytes)
    assert e8m0.dtype == torch.float8_e8m0fnu
    assert e8m0.data_ptr() == all_bytes.data_ptr()
    assert e8m0.storage_offset() == 0

    back_u8 = view_e8m0_as_u8(e8m0)
    assert back_u8.dtype == torch.uint8
    assert back_u8.data_ptr() == all_bytes.data_ptr()
    assert back_u8.untyped_storage().data_ptr() == all_bytes.untyped_storage().data_ptr()
    assert torch.equal(back_u8, all_bytes)

    # Non-zero storage_offset on e8m0 scale slice must fail closed.
    sliced_e8m0 = e8m0[1:]
    assert sliced_e8m0.storage_offset() != 0
    with pytest.raises(ValueError, match="storage_offset == 0"):
        view_e8m0_as_u8(sliced_e8m0)


# --------------------------------------------------------------------------- #
# 2. Zero-offset contiguous rank slice invariant (storage_offset == 0)
# --------------------------------------------------------------------------- #


def test_zero_offset_rank_slice_enforcement() -> None:
    full = torch.randn((4, 512), dtype=torch.float16)
    rank0_slice = full[0:2]
    rank1_slice = full[2:4]
    assert rank0_slice.storage_offset() == 0
    assert rank1_slice.storage_offset() > 0

    require_zero_offset_contiguous(rank0_slice, "rank0")
    with pytest.raises(ValueError, match="storage_offset"):
        require_zero_offset_contiguous(rank1_slice, "rank1")

    materialized = materialize_rank_slice(rank1_slice)
    assert materialized.storage_offset() == 0
    assert materialized.is_contiguous()
    assert torch.equal(materialized, rank1_slice)
    require_zero_offset_contiguous(materialized, "rank1_materialized")

    # Non-contiguous transposed view fails closed even with storage_offset == 0.
    non_contig = full.transpose(0, 1)
    assert non_contig.storage_offset() == 0
    assert not non_contig.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        require_zero_offset_contiguous(non_contig, "non_contig")

    # Sidecar loader fails closed when a rank-1 sliced tensor enters directly.
    _, tensors, metadata, s0_dense = _make_synthetic_v3_sidecar()
    big_s0_down = torch.cat((tensors["s0_down_fp16"], tensors["s0_down_fp16"]), dim=0)
    tensors_bad = dict(tensors)
    tensors_bad["s0_down_fp16"] = big_s0_down[10:20]
    assert tensors_bad["s0_down_fp16"].storage_offset() > 0
    with pytest.raises(ValueError, match="storage_offset"):
        load_npk2_rank_sidecar(
            tensors_bad,
            metadata,
            num_experts=10,
            hidden_size=512,
            intermediate_size=128,
            top_k=2,
            tp_size=2,
            rank=0,
            layer=0,
            s0_dense=s0_dense,
        )


# --------------------------------------------------------------------------- #
# 3. K64 vs K128 lane-ring validation across TP1 / TP2 / TP4
# --------------------------------------------------------------------------- #


def test_lane_ring_k64_vs_k128_tp_validation() -> None:
    # DeepSeek-V4.1-Flash-1214 dimensions: H=5120, I_full=2304, I_tp2=1152, I_tp4=576.
    assert validate_lane_ring_stride(LANE_RING_K64, hidden_size=5120, intermediate_size=2304, tp_size=1) == 64
    assert validate_lane_ring_stride(LANE_RING_K64, hidden_size=5120, intermediate_size=1152, tp_size=2) == 64
    assert validate_lane_ring_stride(LANE_RING_K64, hidden_size=5120, intermediate_size=576, tp_size=4) == 64

    assert validate_lane_ring_stride(LANE_RING_K128, hidden_size=5120, intermediate_size=2304, tp_size=1) == 128
    assert validate_lane_ring_stride(LANE_RING_K128, hidden_size=5120, intermediate_size=1152, tp_size=2) == 128

    # TP4 (I_tp4 = 576 = 4*128 + 64) must fail closed on K128.
    with pytest.raises(ValueError, match="K128"):
        validate_lane_ring_stride(LANE_RING_K128, hidden_size=5120, intermediate_size=576, tp_size=4)

    # Sidecar loader enforces K128 guard end-to-end on TP4 geometry.
    sidecar_tp4_k64, _, _, _ = _make_synthetic_v3_sidecar(
        num_experts=5,
        hidden_size=512,
        intermediate_size=576,
        tp_size=4,
        rank=1,
        lane_ring_stride=LANE_RING_K64,
        include_residual=False,
    )
    assert sidecar_tp4_k64.meta.lane_ring_stride == LANE_RING_K64

    with pytest.raises(ValueError, match="K128"):
        _make_synthetic_v3_sidecar(
            num_experts=5,
            hidden_size=512,
            intermediate_size=576,
            tp_size=4,
            rank=1,
            lane_ring_stride=LANE_RING_K128,
            include_residual=False,
        )

    # TP2 (I_tp2 = 1152) accepts K128 cleanly.
    sidecar_tp2_k128, _, _, _ = _make_synthetic_v3_sidecar(
        num_experts=5,
        hidden_size=512,
        intermediate_size=1152,
        tp_size=2,
        rank=0,
        lane_ring_stride=LANE_RING_K128,
        include_residual=False,
    )
    assert sidecar_tp2_k128.meta.lane_ring_stride == LANE_RING_K128


# --------------------------------------------------------------------------- #
# 4. Decoupled 3-matrix sidecar validation & fail-closed checks
# --------------------------------------------------------------------------- #


def test_decoupled_3matrix_sidecar_and_fail_closed_checks() -> None:
    sidecar, tensors, metadata, s0_dense = _make_synthetic_v3_sidecar()
    assert sidecar.packed.expert_rates_u8.shape == (10, 3)
    assert sidecar.packed.expert_bases_i64.shape == (10, 3)
    # Every base offset is 16-byte aligned (multiple of 4 uint32 words).
    assert bool(((sidecar.packed.expert_bases_i64 % 4) == 0).all().item())
    # Distinct rates across gate, up, down preserved.
    assert not torch.equal(
        sidecar.packed.expert_rates_u8[:, 0], sidecar.packed.expert_rates_u8[:, 1]
    )
    assert sidecar.s0_fc1.shape == (10, 256)
    assert sidecar.s0_fc2.shape == (10, 512)
    assert sidecar.residual_u_bf16 is not None
    assert sidecar.residual_u_bf16.shape == (512, 32)
    assert sidecar.s0_dense is not None and "q_a_proj" in sidecar.s0_dense

    # Lock alignment with spec/npk2_lock.json.
    assert BIT_MODE_DIRECT == 0
    assert BIT_MODE_MONOKOR == 1
    assert NPK2_VARIANT_PRIMARY == "utcvq2-direct-u4096"
    assert NPK2_M_CONST_BY_MODE["direct"] == 0x61C86A4D
    assert NPK2_M_CONST_BY_MODE["monokor"] == 0x61C86A4D

    # Wrong m_const fails closed.
    bad_meta = dict(metadata, m_const=hex(0x85EBCA6B))
    with pytest.raises(ValueError, match="m_const mismatch"):
        load_npk2_rank_sidecar(
            tensors,
            bad_meta,
            num_experts=10,
            hidden_size=512,
            intermediate_size=128,
            top_k=2,
            tp_size=2,
            rank=0,
            layer=0,
            s0_dense=s0_dense,
        )

    # Non-zero experts_start (EP sharding) fails closed.
    ep_meta = dict(metadata, experts_start="192")
    with pytest.raises(ValueError, match="experts_start == 0"):
        load_npk2_rank_sidecar(
            tensors,
            ep_meta,
            num_experts=10,
            hidden_size=512,
            intermediate_size=128,
            top_k=2,
            tp_size=2,
            rank=0,
            layer=0,
            s0_dense=s0_dense,
        )

    # Direct custom-op call with raw float8_e8m0fnu (skipping uint8 view) fails closed.
    if hasattr(torch, "float8_e8m0fnu"):
        adapter = Npk2LayerAdapter(sidecar)
        try:
            x, a_scales, topk_weights, topk_ids = _make_inputs(use_e8m0=True)
            out = torch.empty_like(x)
            with pytest.raises(ValueError, match="torch.uint8"):
                trellismx_v2_moe_forward(
                    x,
                    a_scales,  # intentionally NOT viewed as uint8
                    topk_weights,
                    topk_ids,
                    adapter.gate_stream,
                    adapter.up_stream,
                    adapter.down_stream,
                    adapter.expert_rates_u8,
                    adapter.expert_bases_i64,
                    adapter.s0_fc1,
                    adapter.s0_fc2,
                    adapter.gate_up_suh,
                    adapter.down_svh,
                    out,
                    adapter._plan_handle,
                    LANE_RING_K64,
                    BIT_MODE_DIRECT,
                    NPK2_SFB_UNIT_EXPONENT,
                    10.0,
                )
        finally:
            adapter.close()


# --------------------------------------------------------------------------- #
# 5. torch.compile(fullgraph=True) tracing (aot_eager + inductor)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("include_residual", [True, False])
def test_torch_compile_fullgraph_zero_breaks(
    backend: str, include_residual: bool
) -> None:
    sidecar, _, _, _ = _make_synthetic_v3_sidecar(include_residual=include_residual)
    adapter = Npk2LayerAdapter(sidecar)
    try:
        x, a_scales, topk_weights, topk_ids = _make_inputs(use_e8m0=True)

        eager_out = adapter(x, a_scales, topk_weights, topk_ids)
        assert eager_out.shape == x.shape
        assert eager_out.dtype == x.dtype
        assert bool(torch.isfinite(eager_out).all().item())

        # Verify zero graph breaks with Dynamo explain().
        explanation = torch._dynamo.explain(adapter)(
            x, a_scales, topk_weights, topk_ids
        )
        assert explanation.graph_count == 1
        assert explanation.graph_break_count == 0

        # Compile with fullgraph=True and verify parity.
        torch._dynamo.reset()
        compiled = torch.compile(adapter, fullgraph=True, backend=backend)
        compiled_out = compiled(x, a_scales, topk_weights, topk_ids)
        if not include_residual or backend == "aot_eager":
            assert torch.equal(compiled_out, eager_out)
        else:
            # Inductor lowers BF16 matmul+add epilogue with fused accumulation.
            torch.testing.assert_close(compiled_out, eager_out, rtol=1e-2, atol=1e-2)
    finally:
        adapter.close()
        torch._dynamo.reset()


def test_inductor_fullgraph_restores_e8m0_scale_view_in_kernel() -> None:
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch build lacks float8_e8m0fnu")

    seen: dict[str, object] = {}

    def _capture_kernel(**kwargs) -> None:
        scales = kwargs["a_scales"]
        seen["dtype"] = scales.dtype
        seen["bytes"] = scales.view(torch.uint8).clone()
        kwargs["output"].zero_()

    sidecar, _, _, _ = _make_synthetic_v3_sidecar(include_residual=False)
    adapter = Npk2LayerAdapter(sidecar, kernel_fn=_capture_kernel)
    try:
        x, a_scales, topk_weights, topk_ids = _make_inputs(use_e8m0=True)
        torch._dynamo.reset()
        compiled = torch.compile(adapter, fullgraph=True, backend="inductor")
        out = compiled(x, a_scales, topk_weights, topk_ids)
        assert seen["dtype"] == torch.float8_e8m0fnu
        assert torch.equal(seen["bytes"], a_scales.view(torch.uint8))
        assert bool((out == 0).all().item())
    finally:
        adapter.close()
        torch._dynamo.reset()


# --------------------------------------------------------------------------- #
# 6. Zero-host-experts VRAM budget & silicon cache key parity
# --------------------------------------------------------------------------- #


def test_zero_host_experts_vram_budget() -> None:
    spec = VramBudgetSpec()
    report_2445 = check_zero_host_experts_vram_budget(
        effective_bpw=2.445, spec=spec, strict=True
    )
    assert report_2445.fits_pure_vram is True
    assert report_2445.host_experts_triggered is False
    assert report_2445.kv_tokens_total_dcp >= 14_500_000
    # 77.36 GiB routed experts per GPU at TP=2, 2.445 bpw.
    routed_gib = report_2445.routed_expert_bytes_per_gpu / (1024**3)
    assert 77.3 <= routed_gib <= 77.5
    # Exact FP16 s0 across 40*384*(2*1152+5120)*2 = 228,065,280 B (~217.5 MiB).
    assert report_2445.s0_bytes_per_gpu == 40 * 384 * (2 * 1152 + 5120) * 2
    # Rank-64 BF16 sidecar sharded across TP=2: 40 * 2 * 5120 * 32 * 2 = 26,214,400 B.
    assert report_2445.sidecar_bytes_per_gpu == 40 * 2 * 5120 * 32 * 2

    # Excess bitrate (e.g. 3.0 bpw) exceeds pure-VRAM KV floor and fails closed.
    with pytest.raises(VramBudgetExceededError, match="zero-host-experts"):
        check_zero_host_experts_vram_budget(effective_bpw=3.0, spec=spec, strict=True)

    report_30 = check_zero_host_experts_vram_budget(
        effective_bpw=3.0, spec=spec, strict=False
    )
    assert report_30.host_experts_triggered is True
    assert report_30.fits_pure_vram is False


def test_heterogeneous_identical_silicon_cache_key_parity() -> None:
    # Max-Q Workstation Edition vs Workstation Edition on GB202 (SM 12.0, 188 SMs)
    # must share the exact same cache key.
    maxq_key = silicon_cache_key_from_props(12, 0, 188)
    workstation_key = silicon_cache_key_from_props(12, 0, 188)
    green_ctx_key = silicon_cache_key_from_props(12, 0, 188, active_sm_cap=184)

    assert maxq_key == workstation_key
    assert maxq_key.as_tuple() == (12, 0, 188, None)
    assert maxq_key.digest() == workstation_key.digest()
    assert green_ctx_key != maxq_key
    assert green_ctx_key.as_tuple() == (12, 0, 188, 184)
    assert green_ctx_key.effective_sm_count() == 184

    sidecar, _, _, _ = _make_synthetic_v3_sidecar()
    adapter_a = Npk2LayerAdapter(sidecar, silicon_key=maxq_key)
    adapter_b = Npk2LayerAdapter(sidecar, silicon_key=workstation_key)
    try:
        assert adapter_a.aot_cache_key() == adapter_b.aot_cache_key()
    finally:
        adapter_a.close()
        adapter_b.close()


# --------------------------------------------------------------------------- #
# 7. Static Dynamo guard discipline in Npk2LayerAdapter.forward
# --------------------------------------------------------------------------- #


def test_adapter_forward_static_dynamo_guard_discipline() -> None:
    src = inspect.getsource(Npk2LayerAdapter.forward)
    tree = ast.parse(src.lstrip())

    forbidden_calls = {"signature", "callable"}
    forbidden_names = {"stream_handle", "inspect"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in forbidden_names, f"forbidden name {node.id} in forward"
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in forbidden_calls, f"forbidden call {func.id} in forward"
            elif isinstance(func, ast.Attribute):
                assert func.attr not in forbidden_calls, f"forbidden attr call {func.attr} in forward"

    sidecar, _, _, _ = _make_synthetic_v3_sidecar()
    adapter = Npk2LayerAdapter(sidecar)
    try:
        for attr in (
            "_has_residual_sidecar",
            "_has_intermediate_scales",
            "_has_s0_dense",
            "_has_aux_stream",
            "_use_k128_ring",
            "_use_monokor",
        ):
            assert type(getattr(adapter, attr)) is bool
    finally:
        adapter.close()
