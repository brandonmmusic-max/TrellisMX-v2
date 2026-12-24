# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for DS41 TrellisMX v2 (procedural NPK 2.0) recipe and 2-layer AOT preflight."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FLARE_DIR = _REPO_ROOT / "flare_integration"
if str(_FLARE_DIR) not in sys.path:
    sys.path.insert(0, str(_FLARE_DIR))

import hr_ds41_npk2_recipe as recipe  # noqa: E402
import preflight_2layer_aot as preflight  # noqa: E402


def _test_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def test_utcvq2_5rate_menu_and_hadamard_ring_alignment() -> None:
    expected_tile_bytes = {"r20": 64, "r25": 80, "r30": 96, "r35": 112, "r40": 128}
    for name, expected_bytes in expected_tile_bytes.items():
        spec = recipe.NPK2_RATE_SPECS[name]
        assert spec.tile_bytes == expected_bytes
        assert spec.tile_bytes % 16 == 0
        assert spec.states == 4096
        assert spec.window_bits == 12 + spec.k_step
        assert spec.ring_bits == 128 * spec.k_step

        g = torch.Generator(device="cpu").manual_seed(100 + spec.code)
        syms = torch.randint(0, 1 << spec.k_step, (3, recipe.TRELLIS_M), generator=g)
        packed = recipe.pack_ring_words_to_bytes(syms, name)
        assert packed.dtype == torch.uint8
        assert packed.shape == (3, expected_bytes)

        for bit_mode in ("monokor", "direct"):
            decoded = recipe.decode_utcvq2_bit_ring(packed, name, bit_mode=bit_mode)
            assert decoded.shape == (3, recipe.TRELLIS_T)
            assert torch.isfinite(decoded).all()
            decoded_again = recipe.decode_utcvq2_bit_ring(packed, name, bit_mode=bit_mode)
            assert torch.equal(decoded, decoded_again)

    # Golden-vector lock alignment check against spec/npk2_lock.json (M_CONST=0x61C86A4D, C_CONST=0x85EBCA6B).
    assert recipe.CODEC_VARIANT == "utcvq2-direct-u4096"
    assert recipe.BIT_MODE_CONSTANTS["direct"] == 0x61C86A4D
    assert recipe.BIT_MODE_CONSTANTS["monokor"] == 0x61C86A4D
    w_golden = torch.tensor([0, 1], dtype=torch.int64)
    d0, d1 = recipe._hash_words_to_e4m3_bytes(w_golden, bit_mode="direct")
    assert [int(d0[0]), int(d1[0])] == [0x9B, 0x85]
    assert [int(d0[1]), int(d1[1])] == [0x9C, 0x97]
    m0, m1 = recipe._hash_words_to_e4m3_bytes(w_golden, bit_mode="monokor")
    assert [int(m0[0]), int(m1[0])] == [0x1D, 0x02]
    assert [int(m0[1]), int(m1[1])] == [0x12, 0x1B]

    # K64 + H64 supports TP=4 (I_tp4=576); K128 and H128 both reject TP=4 because 576 % 128 == 64.
    recipe.validate_hadamard_and_ring_alignment(recipe.DS41_INTERMEDIATE_TP4, ring_stride=64, hadamard_i=64)
    recipe.validate_hadamard_and_ring_alignment(recipe.DS41_INTERMEDIATE_TP2, ring_stride=64, hadamard_i=128)
    recipe.validate_hadamard_and_ring_alignment(recipe.DS41_INTERMEDIATE_TP2, ring_stride=128, hadamard_i=128)
    with pytest.raises(ValueError, match="ring_stride=128"):
        recipe.validate_hadamard_and_ring_alignment(recipe.DS41_INTERMEDIATE_TP4, ring_stride=128, hadamard_i=64)
    with pytest.raises(ValueError, match="hadamard_i=128"):
        recipe.validate_hadamard_and_ring_alignment(recipe.DS41_INTERMEDIATE_TP4, ring_stride=64, hadamard_i=128)


def test_zero_offset_owned_rank_slicing_64bit_offsets_and_reshard_parity() -> None:
    dev = _test_device()
    p0, p1 = recipe.build_synthetic_npk2_payload_tp2(
        layer_idx=1,
        num_experts=8,
        hidden_size=256,
        global_intermediate=512,
        ring_stride=64,
        bit_mode="direct",
        device=dev,
        seed=42,
    )
    # Decoupled 3-matrix rates cover all 5 rates (0..4) and distinct columns.
    assert p0.expert_rates_u8.shape == (8, 3)
    assert set(p0.expert_rates_u8.reshape(-1).detach().cpu().tolist()) == {0, 1, 2, 3, 4}
    assert not torch.equal(p0.expert_rates_u8[:, 0], p0.expert_rates_u8[:, 1])
    assert not torch.equal(p0.expert_rates_u8[:, 1], p0.expert_rates_u8[:, 2])

    # 64-bit rebased byte offsets per expert.
    assert p0.expert_byte_offsets_i64.dtype == torch.int64
    assert p1.expert_byte_offsets_i64.dtype == torch.int64
    assert int(p0.expert_byte_offsets_i64[0, 0].item()) == 0
    assert int(p1.expert_byte_offsets_i64[0, 0].item()) == 0

    # Zero-offset AND independently owned storage across TP=2 ranks.
    assert recipe.verify_zero_offset_state(p0.tensor_map()) == []
    assert recipe.verify_zero_offset_state(p1.tensor_map()) == []
    assert recipe.verify_distinct_owned_storage(p0.tensor_map(), p1.tensor_map()) == []

    # Reshard canonical TP=2 -> TP=1 and TP=2 -> TP=4 and verify bit-exact decoded weights + s0.
    tp1 = recipe.reshard_npk2_layer_payload(p0, p1, target_world_size=1, target_rank=0, ring_stride=64)
    assert recipe.verify_zero_offset_state(tp1.tensor_map()) == []
    wg_tp1, wu_tp1, wd_tp1 = recipe.decode_payload_expert_weights(tp1)

    tp4_ranks = [
        recipe.reshard_npk2_layer_payload(p0, p1, target_world_size=4, target_rank=r, ring_stride=64)
        for r in range(4)
    ]
    for r_payload in tp4_ranks:
        assert recipe.verify_zero_offset_state(r_payload.tensor_map()) == []
        assert r_payload.expert_byte_offsets_i64.dtype == torch.int64
        assert int(r_payload.expert_byte_offsets_i64[0, 0].item()) == 0

    decoded_tp4 = [recipe.decode_payload_expert_weights(rp) for rp in tp4_ranks]
    assert torch.equal(wg_tp1, torch.cat([d[0] for d in decoded_tp4], dim=1))
    assert torch.equal(wu_tp1, torch.cat([d[1] for d in decoded_tp4], dim=1))
    assert torch.equal(wd_tp1, torch.cat([d[2] for d in decoded_tp4], dim=2))
    assert torch.equal(tp1.s0_gate, torch.cat([rp.s0_gate for rp in tp4_ranks], dim=1))
    assert torch.equal(tp1.s0_up, torch.cat([rp.s0_up for rp in tp4_ranks], dim=1))


def test_rank64_sidecar_tp2_vs_tp1_parity_both_placements() -> None:
    dev = _test_device()
    g = torch.Generator(device="cpu").manual_seed(999)
    u_full = (torch.randn((256, 64), generator=g) * 0.03).to(dtype=torch.bfloat16, device=dev)
    v_full = (torch.randn((64, 256), generator=g) * 0.03).to(dtype=torch.bfloat16, device=dev)
    x = torch.randn((8, 256), generator=g).to(dtype=torch.bfloat16, device=dev)

    # 1. pre_allreduce_sharded (25.0 MiB/GPU at DS41 TP=2): rank sum matches TP=1 reference.
    sc_tp1 = recipe.Rank64ResidualSidecar(u_full, v_full, placement="pre_allreduce_sharded")
    sc_r0 = recipe.Rank64ResidualSidecar(u_full[:, :32], v_full[:32, :], placement="pre_allreduce_sharded")
    sc_r1 = recipe.Rank64ResidualSidecar(u_full[:, 32:], v_full[32:, :], placement="pre_allreduce_sharded")
    assert sc_r0.nbytes == sc_tp1.nbytes // 2
    assert recipe.verify_zero_offset_state(dict(sc_r1.named_buffers())) == []
    assert recipe.verify_distinct_owned_storage(dict(sc_r0.named_buffers()), dict(sc_r1.named_buffers())) == []
    out_tp1 = sc_tp1(x)
    out_tp2_allreduced = sc_r0(x) + sc_r1(x)
    assert float((out_tp1.float() - out_tp2_allreduced.float()).abs().max().item()) < 5e-3

    # 2. post_allreduce_replicated (50.0 MiB/GPU at DS41 TP=2): each rank produces identical full output.
    sc_rep_r0 = recipe.Rank64ResidualSidecar(u_full, v_full, placement="post_allreduce_replicated")
    sc_rep_r1 = recipe.Rank64ResidualSidecar(u_full, v_full, placement="post_allreduce_replicated")
    assert sc_rep_r0.nbytes == sc_tp1.nbytes
    assert torch.equal(sc_rep_r0(x), sc_rep_r1(x))
    assert float((out_tp1.float() - sc_rep_r0(x).float()).abs().max().item()) == 0.0


def test_2layer_engram_kv_index_forward_parity_and_localspark_v4() -> None:
    dev = _test_device()
    g = torch.Generator(device="cpu").manual_seed(1234)
    model = recipe.build_synthetic_2layer_npk2_model(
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
        empty_expert_id=7,
        device=dev,
    )
    assert recipe.verify_zero_offset_state(dict(model.named_buffers())) == []
    assert model.layers[0]._has_engram is True
    assert model.layers[1]._has_kv_index_source is True
    assert model.draft._tap_is_pre_mtp0 is True
    assert model.draft._has_mtp_d is True
    assert model.draft.mtp_d.total_bytes < recipe.MAX_MTP_D_BYTES

    prefill_x = torch.randn((12, 256), generator=g).to(dtype=torch.bfloat16, device=dev)
    prefill_eng = torch.arange(12, dtype=torch.int64, device=dev)
    verify_x = torch.randn((8, 256), generator=g).to(dtype=torch.bfloat16, device=dev)
    verify_eng = torch.arange(8, dtype=torch.int64, device=dev)
    kv_latents = torch.randn((32, 64), generator=g).to(dtype=torch.bfloat16, device=dev)
    step_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0], dtype=torch.int64, device=dev)

    with torch.no_grad():
        pf_eager = model.prefill_forward(prefill_x, prefill_eng)
        tgt_eager, dft_eager = model.decode_verify_forward(verify_x, verify_eng, kv_latents, step_ids)
        assert pf_eager.shape == (12, 512) and torch.isfinite(pf_eager).all()
        assert tgt_eager.shape == (8, 512) and torch.isfinite(tgt_eager).all()
        assert dft_eager.shape == (8, 512) and torch.isfinite(dft_eager).all()

        pf_comp = torch.compile(model.prefill_forward, fullgraph=True, dynamic=False)(prefill_x, prefill_eng)
        tgt_comp, dft_comp = torch.compile(model.decode_verify_forward, fullgraph=True, dynamic=False)(
            verify_x, verify_eng, kv_latents, step_ids
        )
        assert float((pf_eager - pf_comp).abs().max().item()) < 2e-2
        assert float((tgt_eager - tgt_comp).abs().max().item()) < 2e-2
        assert float((dft_eager - dft_comp).abs().max().item()) < 2e-2

    # MTP-D >= 15 MiB must fail closed.
    with pytest.raises(recipe.ExportGateError, match="MTP-D"):
        recipe.MTPDStepAdapters(num_steps=7, hidden_size=5120, rank=128, device=dev)


def test_static_dynamo_guards_and_uint8_e8m0_views() -> None:
    recipe_path = _FLARE_DIR / "hr_ds41_npk2_recipe.py"
    assert recipe.audit_static_dynamo_guards(recipe_path) == []

    dev = _test_device()
    raw = torch.full((32, 8), 127, dtype=torch.uint8, device=dev)
    scale = raw.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else raw
    view_u8 = recipe.as_uint8_custom_op_view(scale)
    assert view_u8.dtype == torch.uint8
    assert view_u8.data_ptr() == scale.data_ptr()


def test_fail_closed_export_gate_exact_integer_ledger_and_disk_isolation(tmp_path: Path) -> None:
    valid_cfg = recipe.TrellisMXv2ExportConfig(
        world_size=2,
        dcp_size=2,
        effective_bpw=2.445,
        prefill_chunk=8192,
        mtp_only=True,
        tiered_moe_offload=False,
        ring_stride=64,
        hadamard_i=128,
        bit_mode="direct",
        sidecar_placement="pre_allreduce_sharded",
        draft_steps=7,
        global_kv_tap_placement="pre_mtp0",
        mtp_d_rank=32,
    )
    budget = recipe.evaluate_export_gate(valid_cfg)
    assert budget.host_experts_required is False
    # Exact integer-byte checks from Audit #6.
    assert budget.s0_epilogue_bytes_per_gpu == 228_065_280  # 217.50 MiB/GPU
    assert budget.rank64_sidecar_bytes_per_gpu == 26_214_400  # 25.00 MiB/GPU pre-AllReduce sharded
    assert budget.fc2_chunk_scratch_bytes_per_gpu == 503_316_480  # 480.00 MiB exact at chunk=8192
    assert budget.s0_dense_total_bytes == 4_613_120  # 4.40 MiB < 5 MiB
    assert budget.mtp_d_bytes_per_gpu < recipe.MAX_MTP_D_BYTES
    assert budget.total_dcp_kv_tokens >= recipe.MIN_DCP2_KV_TOKENS
    assert budget.total_dcp_kv_tokens_all8_index > 0
    assert budget.va_reservation_bytes_per_gpu < recipe.CORE_STORAGE_VA_HALF_CEILING_BYTES

    # Mirroring 50% of KV reduces DCP=2 capacity below 14.5M and must fail closed.
    with pytest.raises(recipe.ExportGateError, match="14,500,000"):
        recipe.evaluate_export_gate(recipe.TrellisMXv2ExportConfig(dcp_mirror_fraction=0.50))

    # Post-AllReduce replicated sidecar doubles per-GPU sidecar bytes to 50.00 MiB/GPU.
    rep_budget = recipe.evaluate_export_gate(
        recipe.TrellisMXv2ExportConfig(sidecar_placement="post_allreduce_replicated")
    )
    assert rep_budget.rank64_sidecar_bytes_per_gpu == 52_428_800

    # Hard fail-closed gate rejections.
    with pytest.raises(recipe.ExportGateError, match="mtp-only"):
        recipe.evaluate_export_gate(recipe.TrellisMXv2ExportConfig(mtp_only=False))
    with pytest.raises(recipe.ExportGateError, match="zero host experts"):
        recipe.evaluate_export_gate(recipe.TrellisMXv2ExportConfig(tiered_moe_offload=True))
    with pytest.raises(recipe.ExportGateError, match="prefill_chunk"):
        recipe.evaluate_export_gate(recipe.TrellisMXv2ExportConfig(prefill_chunk=4096))
    with pytest.raises(recipe.ExportGateError, match="14,500,000"):
        recipe.evaluate_export_gate(recipe.TrellisMXv2ExportConfig(effective_bpw=2.65))
    with pytest.raises(recipe.ExportGateError, match="hadamard_i=128"):
        recipe.evaluate_export_gate(recipe.TrellisMXv2ExportConfig(world_size=4, dcp_size=4, hadamard_i=128))

    # 4-mount disk isolation: passes with realistic small requirement, fails closed on impossible budget.
    ok_disk = recipe.check_four_mount_disk_isolation(
        extents=tmp_path / "extents",
        kc=tmp_path / "kc",
        assembly=tmp_path / "assembly",
        core_cache=tmp_path / "core_cache",
        required_bytes_by_role={"extents": 1 << 20, "kc": 1 << 20, "assembly": 1 << 20, "core_cache": 1 << 20},
    )
    assert ok_disk.ok is True
    bad_disk = recipe.check_four_mount_disk_isolation(
        extents=tmp_path / "extents",
        kc=tmp_path / "kc",
        assembly=tmp_path / "assembly",
        core_cache=tmp_path / "core_cache",
        required_bytes_by_role={"extents": 1 << 50, "kc": 1 << 20, "assembly": 1 << 20, "core_cache": 1 << 20},
    )
    assert bad_disk.ok is False and len(bad_disk.errors) >= 1


def test_mixed_sm120_cache_key_green_context_and_manifest_generation() -> None:
    maxq = recipe.SiliconDeviceSpec("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", 12, 0, 188, active_sm_count=188)
    ws = recipe.SiliconDeviceSpec("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 12, 0, 188, active_sm_count=188)
    ws_gc184 = recipe.SiliconDeviceSpec("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 12, 0, 188, active_sm_count=184)
    gb10 = recipe.SiliconDeviceSpec("NVIDIA GB10", 12, 1, 48)

    lock_m = recipe.codec_lock_digest(bit_mode="monokor")
    lock_d = recipe.codec_lock_digest(bit_mode="direct")
    assert recipe.sm_silicon_cache_key(maxq, codec_lock_sha256=lock_m, tp_size=2) == recipe.sm_silicon_cache_key(
        ws, codec_lock_sha256=lock_m, tp_size=2
    )
    assert recipe.sm_silicon_cache_key(ws, codec_lock_sha256=lock_m, tp_size=2) != recipe.sm_silicon_cache_key(
        ws_gc184, codec_lock_sha256=lock_m, tp_size=2
    )
    assert recipe.sm_silicon_cache_key(ws, codec_lock_sha256=lock_m, tp_size=2) != recipe.sm_silicon_cache_key(
        ws, codec_lock_sha256=lock_d, tp_size=2
    )
    assert recipe.sm_silicon_cache_key(maxq, codec_lock_sha256=lock_m, tp_size=2) != recipe.sm_silicon_cache_key(
        gb10, codec_lock_sha256=lock_m, tp_size=2
    )
    assert recipe.check_mixed_silicon_compatibility((maxq, ws))[0] is True
    assert recipe.check_mixed_silicon_compatibility((ws, ws_gc184))[0] is False
    assert recipe.check_mixed_silicon_compatibility((maxq, gb10))[0] is False

    cfg = recipe.TrellisMXv2ExportConfig()
    manifest = recipe.build_npk2_manifest(cfg, silicon=maxq)
    manifest_ws = recipe.build_npk2_manifest(cfg, silicon=ws)
    assert manifest["schema_version"] == recipe.SCHEMA_VERSION
    assert manifest["codec"] == recipe.CODEC_LABEL
    assert manifest["inference_codec"] == recipe.INFERENCE_SCHEMA_CODEC
    assert manifest["variant"] == "utcvq2-direct-u4096"
    assert manifest["codec_constants"]["bit_mode"] == "direct"
    assert manifest["codec_constants"]["M_CONST"] == "0x61C86A4D"
    assert manifest["codec_constants"]["C_CONST"] == "0x85EBCA6B"
    assert manifest["codec_constants"]["sfb_unity"] == 127
    assert manifest["codec_constants"]["s0_dtype"] == "float16"
    assert manifest["architecture_extensions"]["decoupled_3matrix_rates"] is True
    assert manifest["architecture_extensions"]["expert_byte_offset_dtype"] == "int64"
    assert manifest["architecture_extensions"]["rank64_bf16_sidecar"]["placement"] == "pre_allreduce_sharded"
    assert manifest["architecture_extensions"]["localspark_v4"]["global_kv_tap_placement"] == "pre_mtp0"
    assert manifest["aot_preflight_invariants"]["aot_cache_key_sha256"] == manifest_ws["aot_preflight_invariants"]["aot_cache_key_sha256"]
    assert manifest["manifest_sha256"] == manifest_ws["manifest_sha256"]

    serialized = json.dumps(manifest).lower()
    banned_hex = (
        "636c61756465",
        "616e7468726f706963",
        "6f70656e6169",
        "67656d696e69",
        "636f70696c6f74",
        "636f2d617574686f7265642d6279",
    )
    for token_hex in banned_hex:
        assert bytes.fromhex(token_hex).decode("ascii") not in serialized


def test_preflight_2layer_aot_end_to_end_with_fresh_process_rank1() -> None:
    dev = _test_device()
    result = preflight.run_preflight(device=dev, bit_mode="direct", verify_fresh_process=True)
    assert result.passed is True
    assert result.checks["static_dynamo_ast"]["violations"] == 0
    assert result.checks["layer_coverage"]["layer_ids"] == [1, 2]
    assert result.checks["layer_coverage"]["rates_covered"] == [0, 1, 2, 3, 4]
    assert result.checks["layer_coverage"]["empty_expert_check"] == {
        "layer_1_expert_7_hits": 0,
        "layer_2_expert_7_hits": 0,
    }
    assert result.checks["mixed_sm120_cache"]["keys_identical"] is True
    assert result.checks["mixed_sm120_cache"]["green_context_184_distinct"] is True
    assert result.checks["mixed_sm120_cache"]["codec_lock_distinct"] is True

    for key in ("aot_prefill_2layer", "aot_mtp7_decode_verify_2layer"):
        info = result.checks[key]
        assert info["graph_breaks"] == 0
        assert info["serialized_bytes"] > 0
        assert info["fresh_process_rank1"]["dynamo_frames_compiled"] == 0
        assert info["fresh_process_rank1"]["rank1_max_abs_err"] < 2e-2
        if dev.type == "cuda":
            assert info["cudagraph_replayed"] is True

    if dev.type == "cuda":
        assert result.peak_vram_gib < 6.0
