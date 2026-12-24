# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``trellismx.v2.procedural-npk2.v3`` schema validation,
exact integer-byte AOT VA/VRAM/zero-host-expert enforcement,
hardened AOT cache keys, collective-safe unbiased verification contracts,
and marginal-cost verification length scheduling optimality.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from flare_integration.hi_marginal_verify_sim import (  # noqa: E402
    ACCEPT_RATE_GRID,
    CONCURRENCY_GRID,
    VERIFY_K_GRID,
    HardwareVerifyProfile,
    build_decision_table,
    expected_unique_experts,
    format_decision_table,
    select_marginal_verify_width,
)
from flare_integration.hi_v3_schema import (  # noqa: E402
    CODEC_NAME,
    DEFAULT_FC2_BF16_SCRATCH_BYTES,
    DEFAULT_MIN_DCP2_KV_TOKENS,
    DEFAULT_VARIANT,
    DSV41_INDEX_PAGE_BYTES_ALL_8,
    DSV41_KV_PAGE_BYTES_4KV_ONLY,
    DSV41_PAGE_BYTES_4KV_8INDEX,
    DYNAMIC_VA_CAP_BYTES,
    PRIMARY_SCALE_STORAGE,
    RATE_MENU,
    SCHEMA_VERSION,
    SURVIVOR_STATES,
    VARIANT_SPECS,
    AotCacheKey,
    DenseScaleAttachment,
    ExpertMatrixRates,
    HostDualTrellisEngramV2Attachment,
    HostExpertOffloadError,
    ModelGeometry,
    Rank64SidecarAttachment,
    SchemaValidationError,
    ServingBudgetSpec,
    VaBudgetError,
    VerifyScheduleContract,
    VramBudgetError,
    build_reference_dsv41_v3_manifest,
    validate_v3_manifest,
    verify_vram_and_va_budget,
)

_DUMMY_KERNEL_SHA = "a" * 64


# ---------------------------------------------------------------------------
# 1. Schema Validation, Sidecar Placement, TP=2 Lock, & AOT Cache Key Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["utcvq2-direct-u4096", "utcvq2-monokor-u4096"])
def test_valid_v3_manifest_roundtrip_both_variants(variant: str) -> None:
    assert DEFAULT_VARIANT == "utcvq2-direct-u4096"
    assert VARIANT_SPECS["utcvq2-direct-u4096"].m_const == 0x61C86A4D
    assert build_reference_dsv41_v3_manifest().variant == "utcvq2-direct-u4096"
    manifest = build_reference_dsv41_v3_manifest(
        variant=variant,
        include_s0_dense=True,
        include_rank64_sidecar=True,
        sidecar_fused_into="PreAllReduceMoE",
        include_host_engram_v2=True,
    )
    raw = manifest.to_dict()
    reparsed = validate_v3_manifest(raw)
    assert reparsed == manifest
    assert reparsed.schema == SCHEMA_VERSION
    assert reparsed.codec == CODEC_NAME
    assert reparsed.variant == variant
    assert reparsed.m_const == VARIANT_SPECS[variant].m_const
    assert reparsed.c_const == VARIANT_SPECS[variant].c_const
    assert reparsed.survivor_states == SURVIVOR_STATES
    assert reparsed.scale_storage == PRIMARY_SCALE_STORAGE
    assert reparsed.geometry.locked_tp_size == 2
    assert reparsed.active_attachments == (
        "s0-dense-fp16",
        "rank64-bf16-sidecar",
        "host-dual-trellis-engram-v2",
    )
    # Exact 2.445 bpw target across 40 x 384 x 3 = 46,080 expert matrices.
    assert abs(reparsed.effective_expert_bpw - 2.445) < 1e-4
    # Exact TP=2 payload bytes (~77.36 GiB/GPU).
    tp2_expert_bytes = reparsed.expert_payload_bytes_per_rank(world_size=2)
    expected_exact = int(round(271_790_899_200 * reparsed.effective_expert_bpw / 8.0))
    assert tp2_expert_bytes == expected_exact
    # Exact per-row FP16 s0 epilogue bytes: 228,065,280 B = 217.5 MiB/GPU.
    s0_bytes = reparsed.s0_epilogue_bytes_per_rank(world_size=2)
    assert s0_bytes == 228_065_280
    assert s0_bytes == int(217.5 * (1 << 20))
    # Exact Rank-64 BF16 sidecar sharded pre-AllReduce: 26,214,400 B = 25.0 MiB/GPU.
    assert reparsed.rank64_sidecar is not None
    assert reparsed.rank64_sidecar.bytes_per_rank(num_layers=40, hidden_size=5120, world_size=2) == 26_214_400


def test_rank64_sidecar_placement_exact_bytes_and_fail_closed_mismatch() -> None:
    # Added BEFORE AllReduce (sharded): exact 25.0 MiB/GPU = 26,214,400 B.
    pre_ar = Rank64SidecarAttachment(sharded_along_rank=True, fused_into="PreAllReduceMoE")
    assert pre_ar.bytes_per_rank(num_layers=40, hidden_size=5120, world_size=2) == 25 << 20

    # Added AFTER AllReduce in PostFFN (replicated): exact 50.0 MiB/GPU = 52,428,800 B.
    post_ffn = Rank64SidecarAttachment(sharded_along_rank=False, fused_into="PostFFN")
    assert post_ffn.bytes_per_rank(num_layers=40, hidden_size=5120, world_size=2) == 50 << 20

    # Inconsistent combinations fail closed.
    with pytest.raises(SchemaValidationError, match="PostFFN"):
        Rank64SidecarAttachment(sharded_along_rank=True, fused_into="PostFFN")
    with pytest.raises(SchemaValidationError, match="PreAllReduceMoE"):
        Rank64SidecarAttachment(sharded_along_rank=False, fused_into="PreAllReduceMoE")


def test_decoupled_3_matrix_rate_table_and_code_normalization() -> None:
    entry = ExpertMatrixRates(0, "r35", 4)
    assert entry.as_tuple() == ("r20", "r35", "r40")
    assert entry.tile_bytes_sum() == (
        RATE_MENU["r20"].tile_bytes + RATE_MENU["r35"].tile_bytes + RATE_MENU["r40"].tile_bytes
    )
    assert abs(entry.mean_bpw - (2.0 + 3.5 + 4.0) / 3.0) < 1e-12

    manifest = build_reference_dsv41_v3_manifest()
    gate_avg = sum(RATE_MENU[e.r_gate].bpw for e in manifest.layer_rates[0].experts) / 384
    up_avg = sum(RATE_MENU[e.r_up].bpw for e in manifest.layer_rates[0].experts) / 384
    assert up_avg > gate_avg + 0.5


def test_rejects_invalid_schema_codec_variant_and_constants() -> None:
    base = build_reference_dsv41_v3_manifest().to_dict()

    bad_schema = copy.deepcopy(base)
    bad_schema["schema"] = "trellismx.v1.exl3.v2"
    with pytest.raises(SchemaValidationError, match="schema"):
        validate_v3_manifest(bad_schema)

    bad_codec = copy.deepcopy(base)
    bad_codec["codec"] = "exl3"
    with pytest.raises(SchemaValidationError, match="codec"):
        validate_v3_manifest(bad_codec)

    bad_variant = copy.deepcopy(base)
    bad_variant["variant"] = "utcvq2-monokor-u1024"
    with pytest.raises(SchemaValidationError, match="variant"):
        validate_v3_manifest(bad_variant)

    bad_m_const = copy.deepcopy(base)
    bad_m_const["m_const"] = 0xDEADBEEF
    with pytest.raises(SchemaValidationError, match="M_CONST"):
        validate_v3_manifest(bad_m_const)

    bad_scale = copy.deepcopy(base)
    bad_scale["scale_storage"] = "ue8m0-csf-k32"
    with pytest.raises(SchemaValidationError, match="scale_storage"):
        validate_v3_manifest(bad_scale)

    bad_rate = copy.deepcopy(base)
    bad_rate["layer_rates"][0]["experts"][0] = ("r20", "r45", "r25")
    with pytest.raises(SchemaValidationError, match="r_up"):
        validate_v3_manifest(bad_rate)


def test_rejects_unknown_attachments_and_invalid_attachment_bounds() -> None:
    base = build_reference_dsv41_v3_manifest().to_dict()

    unknown_att = copy.deepcopy(base)
    unknown_att["attachments"]["mystery-sidecar"] = {"bytes": 123}
    with pytest.raises(SchemaValidationError, match="unsupported attachments"):
        validate_v3_manifest(unknown_att)

    with pytest.raises(SchemaValidationError, match="5 MiB"):
        DenseScaleAttachment(total_bytes=(5 << 20) + 1)

    with pytest.raises(SchemaValidationError, match="rank=64"):
        Rank64SidecarAttachment(rank=32)

    with pytest.raises(SchemaValidationError, match="zero GPU VRAM"):
        HostDualTrellisEngramV2Attachment(
            host_ram_bytes=16 << 30,
            target_layers=(1, 14),
            device_bytes=4096,
        )

    with pytest.raises(SchemaValidationError, match="zero GPU VRAM"):
        HostDualTrellisEngramV2Attachment(
            host_ram_bytes=16 << 30,
            target_layers=(1, 14),
            device_va_bytes=2 << 20,
        )

    with pytest.raises(SchemaValidationError, match="strictly advisory"):
        HostDualTrellisEngramV2Attachment(
            host_ram_bytes=16 << 30,
            target_layers=(1, 14),
            advisory_only_with_sync_miss_path=False,
        )


def test_explicit_tp2_h128_lock_and_k64_k128_alignment() -> None:
    # Default reference geometry locks TP=2 with H128 on I_tp2 = 1152 = 9 * 128.
    geom_locked = ModelGeometry(
        num_layers=40, num_routed_experts=384, hidden_size=5120, intermediate_size=2304, top_k=6,
        ring_stride_k=64, hadamard_intermediate_block=128, locked_tp_size=2,
    )
    assert geom_locked.intermediate_per_rank(2) == 1152
    with pytest.raises(SchemaValidationError, match="locked to TP=2"):
        geom_locked.intermediate_per_rank(4)
    with pytest.raises(SchemaValidationError, match="locked to TP=2"):
        geom_locked.intermediate_per_rank(1)

    # Even unlocked, H128 on I_tp4 = 576 fails closed (576 % 128 != 0); H64 allows TP=4 under K64.
    geom_unlocked_h128 = ModelGeometry(
        num_layers=40, num_routed_experts=384, hidden_size=5120, intermediate_size=2304, top_k=6,
        ring_stride_k=64, hadamard_intermediate_block=128, locked_tp_size=None,
    )
    assert geom_unlocked_h128.intermediate_per_rank(2) == 1152
    with pytest.raises(SchemaValidationError, match="H128"):
        geom_unlocked_h128.intermediate_per_rank(4)

    geom_unlocked_h64_k128 = ModelGeometry(
        num_layers=40, num_routed_experts=384, hidden_size=5120, intermediate_size=2304, top_k=6,
        ring_stride_k=128, hadamard_intermediate_block=64, locked_tp_size=None,
    )
    assert geom_unlocked_h64_k128.intermediate_per_rank(2) == 1152
    with pytest.raises(SchemaValidationError, match="ring_stride_k=128"):
        geom_unlocked_h64_k128.intermediate_per_rank(4)


def test_verify_schedule_contract_enforces_broadcast_presampling_and_atomic_rollback() -> None:
    valid = VerifyScheduleContract(aot_compiled_k_buckets=(1, 2, 4, 7))
    assert valid.aot_compiled_k_buckets == (1, 2, 4, 7)

    with pytest.raises(SchemaValidationError, match="rank0_broadcast_required"):
        VerifyScheduleContract(rank0_broadcast_required=False)
    with pytest.raises(SchemaValidationError, match="pre_sampling_decision_only"):
        VerifyScheduleContract(pre_sampling_decision_only=False)
    with pytest.raises(SchemaValidationError, match="atomic_versioned_state_rollback"):
        VerifyScheduleContract(atomic_versioned_state_rollback=False)
    with pytest.raises(SchemaValidationError, match="aot_compiled_k_buckets"):
        VerifyScheduleContract(aot_compiled_k_buckets=(1, 8))
    with pytest.raises(SchemaValidationError, match="aot_compiled_k_buckets"):
        VerifyScheduleContract(aot_compiled_k_buckets=(3, 2))


def test_aot_cache_key_distinguishes_greenctx_184sm_from_physical_188sm() -> None:
    monokor = build_reference_dsv41_v3_manifest(variant="utcvq2-monokor-u4096")
    direct = build_reference_dsv41_v3_manifest(variant="utcvq2-direct-u4096")

    key_184 = monokor.build_aot_cache_key(
        major=12,
        minor=0,
        active_sm_count_greenctx=184,
        physical_sm_count=188,
        kernel_src_sha256=_DUMMY_KERNEL_SHA,
        tp_size=2,
        cuda_version="12.9",
    )
    key_188 = monokor.build_aot_cache_key(
        major=12,
        minor=0,
        active_sm_count_greenctx=188,
        physical_sm_count=188,
        kernel_src_sha256=_DUMMY_KERNEL_SHA,
        tp_size=2,
        cuda_version="12.9",
    )
    key_direct_184 = direct.build_aot_cache_key(
        major=12,
        minor=0,
        active_sm_count_greenctx=184,
        physical_sm_count=188,
        kernel_src_sha256=_DUMMY_KERNEL_SHA,
        tp_size=2,
        cuda_version="12.9",
    )

    assert len(key_184.as_tuple()) == 8
    assert key_184.as_tuple() != key_188.as_tuple()
    assert key_184.digest() != key_188.digest()
    assert key_184.codec_lock_sha256 != key_direct_184.codec_lock_sha256
    assert key_184.digest() != key_direct_184.digest()
    assert key_184.rate_set == ("r20", "r25", "r30", "r35", "r40")

    with pytest.raises(SchemaValidationError, match="physical_sm_count"):
        AotCacheKey(
            major=12,
            minor=0,
            active_sm_count_greenctx=192,
            physical_sm_count=188,
            codec_lock_sha256=monokor.codec_lock_sha256(),
            kernel_src_sha256=_DUMMY_KERNEL_SHA,
            tp_size=2,
            rate_set=("r20",),
            cuda_version="12.9",
        )
    with pytest.raises(SchemaValidationError, match="SHA-256"):
        AotCacheKey(
            major=12,
            minor=0,
            active_sm_count_greenctx=184,
            codec_lock_sha256="not-a-sha",
            kernel_src_sha256=_DUMMY_KERNEL_SHA,
            tp_size=2,
            rate_set=("r20",),
            cuda_version="12.9",
        )


# ---------------------------------------------------------------------------
# 2. Exact Integer-Byte AOT VRAM, 8-Index KV, Scratch, & VA Cap Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sidecar_placement", "expected_sidecar_bytes"),
    [
        ("PreAllReduceMoE", 26_214_400),  # 25.0 MiB/GPU sharded before AllReduce
        ("PostFFN", 52_428_800),          # 50.0 MiB/GPU replicated after AllReduce
    ],
)
def test_dsv41_tp2_2445bpw_passes_aot_preflight_with_8_index_layers_fc2_scratch_and_mirror_reserve(
    sidecar_placement: str,
    expected_sidecar_bytes: int,
) -> None:
    manifest = build_reference_dsv41_v3_manifest(
        include_s0_dense=True,
        include_rank64_sidecar=True,
        sidecar_fused_into=sidecar_placement,
        include_host_engram_v2=True,
    )
    budget = ServingBudgetSpec()
    report = verify_vram_and_va_budget(manifest, budget)

    assert report.world_size == 2
    assert report.dcp_degree == 2
    assert report.host_expert_bytes == 0
    assert report.offloaded_experts == 0
    assert report.device_pool_va_bytes == 0
    assert report.s0_epilogue_bytes_per_rank == 228_065_280  # exact 217.5 MiB/GPU
    assert report.attachment_device_bytes_per_rank == 4_194_304 + expected_sidecar_bytes
    assert report.fc2_bf16_scratch_bytes_per_rank == DEFAULT_FC2_BF16_SCRATCH_BYTES  # exact 480.0 MiB
    assert report.kv_latent_page_bytes_per_rank == DSV41_KV_PAGE_BYTES_4KV_ONLY      # 92,160 B
    assert report.kv_index_page_bytes_per_rank == DSV41_INDEX_PAGE_BYTES_ALL_8       # 56,576 B (all 8 layers)
    assert report.kv_page_bytes_per_rank == DSV41_PAGE_BYTES_4KV_8INDEX              # 148,736 B/page
    assert report.mirrored_kv_reserve_pages == 1024
    assert report.net_dcp2_kv_pages == report.kv_pages - 1024
    assert report.total_dynamic_va_bytes < DYNAMIC_VA_CAP_BYTES
    assert report.pure_vram_kv_tokens >= DEFAULT_MIN_DCP2_KV_TOKENS
    assert report.effective_page_tokens == 256
    assert report.host_engram_v2_ram_bytes == (24 << 30)
    assert report.headroom_bytes == (1 << 30) + 4096 * (128 << 10)  # 1.5 GiB at prefill_chunk=8192

    # Proving FC2 scatter-add fusion reclaims exact 480.0 MiB into additional KV pages.
    fused_report = verify_vram_and_va_budget(manifest, ServingBudgetSpec(fc2_scatter_add_fused=True))
    assert fused_report.fc2_bf16_scratch_bytes_per_rank == 0
    assert fused_report.available_kv_vram_bytes_per_rank - report.available_kv_vram_bytes_per_rank == (
        DEFAULT_FC2_BF16_SCRATCH_BYTES
    )


def test_fail_closed_rejects_host_experts_and_device_pool() -> None:
    raw = build_reference_dsv41_v3_manifest().to_dict()
    raw["host_expert_bytes"] = 5_408_119
    manifest_host_bytes = validate_v3_manifest(raw)
    with pytest.raises(HostExpertOffloadError, match="zero-host-expert"):
        verify_vram_and_va_budget(manifest_host_bytes, ServingBudgetSpec())

    raw_count = build_reference_dsv41_v3_manifest().to_dict()
    raw_count["offloaded_experts"] = 1
    manifest_offload_count = validate_v3_manifest(raw_count)
    with pytest.raises(HostExpertOffloadError, match="zero-host-expert"):
        verify_vram_and_va_budget(manifest_offload_count, ServingBudgetSpec())

    clean = build_reference_dsv41_v3_manifest()
    with pytest.raises(HostExpertOffloadError, match="DEVICE_POOL"):
        verify_vram_and_va_budget(
            clean,
            ServingBudgetSpec(device_pool_va_bytes=64 << 30),
        )


def test_dynamic_va_cap_exact_512gib_boundary() -> None:
    manifest = build_reference_dsv41_v3_manifest()
    base_budget = ServingBudgetSpec(require_zero_host_experts=False)
    baseline = verify_vram_and_va_budget(manifest, base_budget)
    used_non_pool_va = baseline.state_rows_va_bytes + baseline.kv_pages_va_bytes

    just_under = DYNAMIC_VA_CAP_BYTES - used_non_pool_va - (2 << 20)
    ok_report = verify_vram_and_va_budget(
        manifest,
        ServingBudgetSpec(require_zero_host_experts=False, device_pool_va_bytes=just_under),
    )
    assert ok_report.total_dynamic_va_bytes == DYNAMIC_VA_CAP_BYTES - (2 << 20)

    at_cap = DYNAMIC_VA_CAP_BYTES - used_non_pool_va
    with pytest.raises(VaBudgetError, match="Dynamic VA cap"):
        verify_vram_and_va_budget(
            manifest,
            ServingBudgetSpec(require_zero_host_experts=False, device_pool_va_bytes=at_cap),
        )


def test_rejects_bitrate_or_zero_index_accounting_or_excess_mirror_reserve() -> None:
    heavy = build_reference_dsv41_v3_manifest(uniform_rate="r30")
    with pytest.raises(VramBudgetError):
        verify_vram_and_va_budget(heavy, ServingBudgetSpec())

    # Omitting index_source_layers byte charge fails closed.
    clean = build_reference_dsv41_v3_manifest()
    with pytest.raises(SchemaValidationError, match="kv_index_page_bytes_per_rank"):
        verify_vram_and_va_budget(clean, ServingBudgetSpec(kv_index_page_bytes_per_rank=0))

    # Over-allocating mirrored reserve below the 14.5M net DCP=2 floor fails closed.
    with pytest.raises(VramBudgetError, match="net pure-VRAM"):
        verify_vram_and_va_budget(clean, ServingBudgetSpec(mirrored_kv_reserve_pages=4096))


# ---------------------------------------------------------------------------
# 3. Marginal-Cost Verification Simulator & Hybrid DCP=2 Optimality Tests
# ---------------------------------------------------------------------------


def test_marginal_verify_decision_table_matches_global_optimum() -> None:
    profile = HardwareVerifyProfile()
    rows = build_decision_table(profile, hybrid_dcp2_mirror=True)
    assert len(rows) == len(CONCURRENCY_GRID) * len(ACCEPT_RATE_GRID)

    for row in rows:
        assert row.optimal_k in VERIFY_K_GRID
        assert row.marginal_rule_k == row.optimal_k, (
            f"C={row.concurrency}, p={row.accept_rate}: marginal_k={row.marginal_rule_k} "
            f"!= optimal_k={row.optimal_k}"
        )
        assert row.speedup_vs_static_k7 >= 1.0 - 1e-12
        assert row.mirrored_dcp2 is (row.concurrency <= 2)

    by_c: dict[int, list[int]] = {c: [] for c in CONCURRENCY_GRID}
    for row in rows:
        by_c[row.concurrency].append(row.optimal_k)
    for c, ks in by_c.items():
        assert ks == sorted(ks), f"optimal_k not monotone in p for C={c}: {ks}"

    by_cp = {(r.concurrency, r.accept_rate): r for r in rows}
    assert by_cp[(8, 0.70)].optimal_k < 7
    assert by_cp[(8, 0.70)].speedup_vs_static_k7 > 1.20
    assert by_cp[(16, 0.65)].optimal_k < 7
    assert by_cp[(16, 0.65)].speedup_vs_static_k7 > 1.20

    rendered = format_decision_table(rows)
    assert "mirror" in rendered and "dist" in rendered
    assert len(rendered.splitlines()) == len(rows) + 2


def test_marginal_verify_restricts_to_aot_compiled_k_buckets() -> None:
    compiled = (1, 2, 4, 7)
    opt_k, marg_k, sweep = select_marginal_verify_width(
        1, 0.75, HardwareVerifyProfile(), k_values=compiled
    )
    assert opt_k in compiled
    assert marg_k in compiled
    assert opt_k == marg_k
    assert tuple(item.k for item in sweep) == compiled


def test_hybrid_dcp2_mirroring_recovers_single_stream_tax() -> None:
    profile = HardwareVerifyProfile()
    ok_dist, _, sweep_dist = select_marginal_verify_width(1, 0.75, profile, hybrid_dcp2_mirror=False)
    ok_mir, _, sweep_mir = select_marginal_verify_width(1, 0.75, profile, hybrid_dcp2_mirror=True)
    dist_tps = next(item.user_tps for item in sweep_dist if item.k == ok_dist)
    mir_tps = next(item.user_tps for item in sweep_mir if item.k == ok_mir)

    assert 275.0 <= dist_tps <= 295.0
    assert mir_tps >= 325.0
    recovered_tax = 1.0 - (dist_tps / mir_tps)
    assert 0.10 <= recovered_tax <= 0.18


def test_non_geometric_survival_curve_and_zipf_routing() -> None:
    curve = (0.85, 0.70, 0.15, 0.05, 0.02, 0.01, 0.005)
    opt_k, marg_k, _ = select_marginal_verify_width(1, curve, HardwareVerifyProfile())
    assert opt_k == 2
    assert marg_k == 2

    u_uniform = expected_unique_experts(64, num_experts=384, top_k=6, zipf_alpha=0.0)
    u_zipf = expected_unique_experts(64, num_experts=384, top_k=6, zipf_alpha=0.8)
    assert 0.0 < u_zipf < u_uniform < 384.0
