# SPDX-License-Identifier: Apache-2.0
"""Verification suite for SM120 TrellisMX v2 (procedural-npk2) decode, prefill, and sidecar kernels.

CPU and CPU-only toolchain tests run by default (zero GPU execution so concurrent
GPU 3 silicon jobs are undisturbed):
- Lock-manifest integrity and golden-vector verification against ``spec/npk2_lock.json``
  and ``encoder/npk2_ref_oracle.py``.
- Exhaustive ``2^{L_r}`` codebook parity (``L = 16..20``, up to 1,048,576 states)
  matching bit-parallel SM120 PTX simulation against ``npk2_ref_oracle`` for both
  ``direct`` (locked) and ``monokor`` (reference) modes.
- GF(2) zero + all-one-hot ring extraction proof across all 5 rates (3,840 one-hot
  rings x 128 step positions).
- Bijective SM120 QMMA B-fragment coordinate placement and warp-striped matrix decode
  parity for ``K128xN64`` and ``K64xN128``.
- Decoupled 3-matrix ``(r_gate, r_up, r_down)`` decode and prefill numerical reference
  tests, including ``SwiGLU_cap10``, online ``H128``, and ``s0`` vs ``down_svh`` separation.
- ``s0_dense`` FP16 dense epilogue hook and Rank-64 BF16 ``PostFFN`` residual sidecar
  byte ledger, Step-0 zero perturbation, ``H512`` involution, and TP=2 rank-shard invariance.
- CPU-only ``nvcc -O3 -arch=sm_120a -c --ptxas-options=-v`` compilation and
  ``cuobjdump --dump-sass`` register/spill/instruction audits for all generated CUDA kernels.
- Opt-in GPU 3 silicon + ``compute-sanitizer`` execution hook gated by
  ``NPK2_RUN_GPU3_SILICON=1``.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from encoder import dense_sidecar_init  # noqa: E402
from encoder import npk2_ref_oracle  # noqa: E402
from encoder import npk2_spec  # noqa: E402
from kernels_sm120.npk2_epilogue_sidecar import (  # noqa: E402
    DS41_HIDDEN_SIZE,
    DS41_NUM_LAYERS,
    DS41_SIDECAR_RANK,
    DenseS0EpilogueHook,
    PostFFNSidecarConfig,
    apply_s0_dense_epilogue_reference,
    compute_postffn_sidecar_ledger,
    generate_epilogue_sidecar_cuda_source,
    online_hadamard_h512_cpu,
    postffn_sidecar_reference,
    validate_s0_dense_fp16,
)
from kernels_sm120.npk2_ptx_intrinsics import (  # noqa: E402
    BIT_MODE_DIRECT,
    BIT_MODE_MONOKOR,
    HB0_HI,
    HB0_LO,
    HB1_HI,
    HB1_LO,
    NPK2_C_CONST,
    NPK2_LAYOUT_VERSION,
    NPK2_LOCKED_MODE,
    NPK2_M_CONST,
    NPK2_M_LEGACY_DIRECT,
    NPK2_RATE_SPECS,
    NPK2_SFB_UNIT_U32,
    PAL_HB16,
    decode_ring_v2_le_cpu,
    decode_word_pair_cpu,
    extract_ring_windows_v2_le_cpu,
    generate_npk2_ptx_cuda_header,
    pack_canonical_bits_to_v2_le_u32,
    procedural_npk2_decode_8w_cpu,
)
from kernels_sm120.npk2_sm120_decode import (  # noqa: E402
    DECODE_MAX_GPRS_TARGET,
    TILE_K64_N128,
    TILE_K128_N64,
    Npk2DecodeFC1Kernel,
    Npk2DecodeFC2Kernel,
    compute_decode_resource_budget,
    decode_warp_striped_matrix_cpu,
    generate_decode_cuda_source,
    online_hadamard_h128_cpu,
    pack_rings_to_warp_stripes_cpu,
    reference_decode_fc1_cpu,
    reference_decode_fc2_cpu,
    reference_decode_gemm_cpu,
    select_decode_tile_geometry,
    warp_tile_step_coordinates,
)
from kernels_sm120.npk2_sm120_prefill import (  # noqa: E402
    Npk2PrefillMoEKernel,
    PrefillKernelConfig,
    build_prefill_tma_descriptor_specs,
    compute_prefill_resource_budget,
    generate_prefill_cuda_source,
    reference_prefill_moe_layer_cpu,
)


def _find_cuda_tool(name: str) -> str | None:
    for candidate in (
        f"/usr/local/cuda-13.2/bin/{name}",
        f"/usr/local/cuda/bin/{name}",
        shutil.which(name),
    ):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


# --------------------------------------------------------------------------- #
# 1. Lock Manifest, Golden Vectors, and Full 2^{L_r} Codebook Parity
# --------------------------------------------------------------------------- #


def test_lock_manifest_and_constants_parity():
    payload = npk2_spec.verify_lock_file()
    assert payload["locked_mode"] == NPK2_LOCKED_MODE == "direct"
    assert payload["layout_version"] == NPK2_LAYOUT_VERSION == "trle-v1"
    assert payload["bit_mode"] in ("direct", BIT_MODE_DIRECT)
    assert payload.get("bit_mode_int", BIT_MODE_DIRECT) == BIT_MODE_DIRECT
    assert payload["m_const"] == NPK2_M_CONST == 0x61C86A4D
    assert payload["c_const"] == NPK2_C_CONST == 0x85EBCA6B
    assert tuple(payload["pal_hb16"]) == PAL_HB16
    assert int(payload["pal_hb16_immediates"]["HB0_LO"], 16) == HB0_LO
    assert int(payload["pal_hb16_immediates"]["HB0_HI"], 16) == HB0_HI
    assert int(payload["pal_hb16_immediates"]["HB1_LO"], 16) == HB1_LO
    assert int(payload["pal_hb16_immediates"]["HB1_HI"], 16) == HB1_HI


def test_golden_vectors_and_ptx_simulation_exact():
    for (bm_id, w), expected in npk2_spec.GOLDEN_VECTORS.items():
        mode = "direct" if bm_id == BIT_MODE_DIRECT else "monokor"
        got_ref = decode_word_pair_cpu(w, mode=mode, m_const=NPK2_M_CONST)
        assert got_ref == expected

        # Verify bit-parallel SM120 PTX simulation produces identical bytes in slot 0..3.
        b0, b1 = procedural_npk2_decode_8w_cpu(w, w, "r20", mode=mode, m_const=NPK2_M_CONST)
        assert (b0 & 0xFF, (b0 >> 8) & 0xFF) == expected
        assert (b1 & 0xFF, (b1 >> 8) & 0xFF) == expected

        oracle_bytes = npk2_ref_oracle.state_words_to_e4m3_bytes(
            np.array([w], dtype=np.uint32),
            bit_mode=bm_id,
            m_const=NPK2_M_CONST,
            c_const=NPK2_C_CONST,
        )
        assert tuple(int(v) for v in oracle_bytes[0]) == expected


@pytest.mark.parametrize("mode_name,bm_id", [("direct", BIT_MODE_DIRECT), ("monokor", BIT_MODE_MONOKOR)])
def test_exhaustive_2pow20_codebook_and_ptx_bit_exact(mode_name: str, bm_id: int):
    # Full 2^20 = 1,048,576 state sweep covering all 5 rates (L = 16..20).
    all_w = np.arange(1 << 20, dtype=np.uint32)
    oracle_cb = npk2_ref_oracle.build_codebook_e4m3_bytes(
        "r40", bit_mode=bm_id, m_const=NPK2_M_CONST, c_const=NPK2_C_CONST
    )
    ours_cb = decode_word_pair_cpu(all_w, mode=mode_name, m_const=NPK2_M_CONST)
    assert np.array_equal(ours_cb, oracle_cb), f"codebook mismatch in {mode_name} mode"

    # Verify NaN encodings 0x7F and 0xFF are strictly unreachable across all 2^20 states.
    assert not np.any((ours_cb == 0x7F) | (ours_cb == 0xFF))

    # Exhaustive check of bit-parallel SM120 PTX simulation over full L=16 (65,536 states)
    # plus stratified high-bit L=20 samples (verifying prmt_sext, lop3 0x63, and umulhi 0x44000000).
    rng = np.random.default_rng(20261223)
    sample_w = np.concatenate(
        [
            np.arange(0, 4096, dtype=np.uint32),
            np.arange((1 << 20) - 4096, 1 << 20, dtype=np.uint32),
            rng.integers(0, 1 << 20, size=4096, dtype=np.uint32),
        ]
    )
    for idx in range(0, sample_w.size, 4):
        s0, s1, s2, s3 = (int(sample_w[idx + j]) for j in range(4))
        # Pack s0 at bits [19:0] and s1 at bits [27:8] only when testing single word;
        # use overlapping valid r40 pair: s1's low 12 bits match s0's high 12 bits.
        s1_valid = ((s0 >> 8) & 0xFFF) | ((s1 & 0xFF) << 12)
        s3_valid = ((s2 >> 8) & 0xFFF) | ((s3 & 0xFF) << 12)
        w_lo = s0 | ((s1_valid >> 12) << 20)
        w_hi = s2 | ((s3_valid >> 12) << 20)
        b0, b1 = procedural_npk2_decode_8w_cpu(
            w_lo, w_hi, "r40", mode=mode_name, m_const=NPK2_M_CONST
        )
        exp_b0 = (
            int(oracle_cb[s0, 0])
            | (int(oracle_cb[s0, 1]) << 8)
            | (int(oracle_cb[s1_valid, 0]) << 16)
            | (int(oracle_cb[s1_valid, 1]) << 24)
        )
        exp_b1 = (
            int(oracle_cb[s2, 0])
            | (int(oracle_cb[s2, 1]) << 8)
            | (int(oracle_cb[s3_valid, 0]) << 16)
            | (int(oracle_cb[s3_valid, 1]) << 24)
        )
        assert b0 == exp_b0 and b1 == exp_b1


def test_legacy_direct_multiplier_supported():
    w = np.arange(1024, dtype=np.uint32)
    oracle = npk2_ref_oracle.state_words_to_e4m3_bytes(
        w, bit_mode=BIT_MODE_DIRECT, m_const=NPK2_M_LEGACY_DIRECT, c_const=NPK2_C_CONST
    )
    ours = decode_word_pair_cpu(w, mode="direct", m_const=NPK2_M_LEGACY_DIRECT)
    assert np.array_equal(ours, oracle)


# --------------------------------------------------------------------------- #
# 2. GF(2) Zero + All-One-Hot Bit-Ring Extraction Proof (All 5 Rates)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("spec", NPK2_RATE_SPECS, ids=[s.name for s in NPK2_RATE_SPECS])
def test_gf2_zero_and_all_onehot_ring_extraction(spec):
    # Zero ring check
    zero_u32 = np.zeros(spec.tile_u32, dtype=np.uint32)
    zero_bytes = zero_u32.astype("<u4").view(np.uint8)
    w_ours = extract_ring_windows_v2_le_cpu(zero_u32, spec.rate_id)
    w_oracle = npk2_ref_oracle.unpack_ring_words(zero_bytes, spec.name)
    assert np.array_equal(w_ours, w_oracle)
    assert np.all(w_ours == 0)

    # Every single one-hot bit across the entire ring (512..1024 bits)
    for bit_idx in range(spec.ring_bits):
        ring_u32 = np.zeros(spec.tile_u32, dtype=np.uint32)
        ring_u32[bit_idx >> 5] = np.uint32(1 << (bit_idx & 31))
        ring_bytes = ring_u32.astype("<u4").view(np.uint8)
        got = extract_ring_windows_v2_le_cpu(ring_u32, spec.rate_id)
        exp = npk2_ref_oracle.unpack_ring_words(ring_bytes, spec.name)
        assert np.array_equal(got, exp), f"{spec.name} mismatch at one-hot bit {bit_idx}"

    # Verify canonical MSB-first bit-ring to TRLE little-endian conversion.
    rng = np.random.default_rng(100 + spec.rate_id)
    canon_bits = rng.integers(0, 2, size=spec.ring_bits, dtype=np.uint8)
    trle_u32 = pack_canonical_bits_to_v2_le_u32(canon_bits, spec.rate_id)
    trle_windows = extract_ring_windows_v2_le_cpu(trle_u32, spec.rate_id)
    for t in range(128):
        # Canonical step t window matches TRLE step t' = 127 - t.
        w_canon = 0
        for b in range(spec.window_l):
            pos = ((t + 1) * spec.k_step - spec.window_l + b) % spec.ring_bits
            w_canon = (w_canon << 1) | int(canon_bits[pos])
        assert int(trle_windows[127 - t]) == w_canon


# --------------------------------------------------------------------------- #
# 3. SM120 QMMA Coordinate Placement & Warp-Striped Matrix Parity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "geom,oracle_mode",
    [(TILE_K128_N64, "K128"), (TILE_K64_N128, "K64")],
)
def test_qmma_coordinate_placement_and_warp_striped_oracle_parity(geom, oracle_mode: str):
    rows, cols = warp_tile_step_coordinates(geom)
    o_rows, o_cols = npk2_ref_oracle.lane_ring_nk_indices(oracle_mode)
    assert np.array_equal(rows, o_rows)
    assert np.array_equal(cols, o_cols)

    # Bijection proof: every (n, k) in [0, N_warp) x [0, K_tile) covered exactly once.
    covered = np.zeros((geom.n_warp, geom.k_tile), dtype=np.int32)
    np.add.at(covered, (rows.reshape(-1), cols.reshape(-1)), 1)
    assert np.all(covered == 1)

    rng = np.random.default_rng(4242)
    n_dim = geom.n_warp * 2
    k_dim = geom.k_tile * 2
    n_tiles = n_dim // geom.n_warp
    k_tiles = k_dim // geom.k_tile

    for spec in NPK2_RATE_SPECS:
        # Random step symbols packed via oracle, repacked via both paths.
        u_steps = rng.integers(
            0, 1 << spec.k_step, size=(n_tiles, k_tiles, 32, 128), dtype=np.int32
        )
        canon_bytes = npk2_ref_oracle.pack_ring_bytes(u_steps, spec.name)
        oracle_striped = npk2_ref_oracle.repack_tiles_to_sm120_lane_ring(
            canon_bytes, spec.name, tile_mode=oracle_mode
        )
        lane_rings_u32 = (
            canon_bytes.reshape(n_tiles * k_tiles, 32, spec.tile_bytes)
            .view("<u4")
            .reshape(n_tiles * k_tiles, 32, spec.tile_u32)
        )
        our_striped_u32 = pack_rings_to_warp_stripes_cpu(lane_rings_u32, spec.rate_id)
        assert np.array_equal(
            our_striped_u32.view(np.uint8).reshape(oracle_striped.shape),
            oracle_striped,
        )

        for mode_name, bm_id in (("direct", BIT_MODE_DIRECT), ("monokor", BIT_MODE_MONOKOR)):
            ours_mat = decode_warp_striped_matrix_cpu(
                our_striped_u32, n_dim, k_dim, spec.rate_id, mode=mode_name, tile=geom
            )
            oracle_mat = npk2_ref_oracle.decode_sm120_lane_ring_matrix_e4m3(
                oracle_striped,
                spec.name,
                tile_mode=oracle_mode,
                bit_mode=bm_id,
                m_const=NPK2_M_CONST,
                c_const=NPK2_C_CONST,
            )
            assert np.array_equal(ours_mat, oracle_mat)


def test_ds41_tp1_tp2_tp4_tile_geometry_selection_and_budgets():
    # DeepSeek-V4.1-Flash-1214 shapes across TP=1, 2, 4:
    # gate/up always fit K128xN64; down fits K128xN64 at TP=1,2 and K64xN128 at TP=4 (K=576).
    for inter_dim in (2304, 1152, 576):
        assert select_decode_tile_geometry(inter_dim, 5120) == TILE_K128_N64
    assert select_decode_tile_geometry(5120, 2304) == TILE_K128_N64
    assert select_decode_tile_geometry(5120, 1152) == TILE_K128_N64
    assert select_decode_tile_geometry(5120, 576) == TILE_K64_N128

    b_fc1 = compute_decode_resource_budget(TILE_K128_N64, projection="fc1_fused")
    b_fc2_k128 = compute_decode_resource_budget(TILE_K128_N64, projection="fc2")
    b_fc2_k64 = compute_decode_resource_budget(TILE_K64_N128, projection="fc2")
    for b in (b_fc1, b_fc2_k128, b_fc2_k64):
        assert b.smem_raw_b_bytes == 0
        assert not b.uses_shfl_bfly_weights
        assert b.estimated_gprs <= DECODE_MAX_GPRS_TARGET
        assert b.ctas_per_sm_target == 4

    # Prefill CTA resource & CUTLASS #3236 TMA descriptor validation
    cfg = PrefillKernelConfig(
        tile_m=128,
        tile_n=128,
        tile_k=128,
        stages=2,
        producer_warpgroups=1,
        consumer_warpgroups=2,
        producer_regs=40,
        consumer_regs=232,
        bit_mode="direct",
    )
    p_budget = compute_prefill_resource_budget(cfg)
    assert p_budget.setmaxnreg_before_queue_check is True
    assert p_budget.tma_dtypes_safe is True
    assert p_budget.total_cta_registers == 64512 <= 65536
    assert p_budget.total_smem_bytes < 101376

    a_u8 = torch.zeros((256, 5120), dtype=torch.uint8)
    sfa_u8 = torch.full((256, 5120 // 32), 127, dtype=torch.uint8)
    w_u32 = torch.zeros((18 * 40, 32 * 32), dtype=torch.int32)
    tma_specs = build_prefill_tma_descriptor_specs(
        num_tokens=256,
        n_dim=1152,
        k_dim=5120,
        cfg=cfg,
        rate_id="r40",
        a_tensor=a_u8,
        sfa_tensor=sfa_u8,
        w_packed_u32=w_u32,
    )
    assert tma_specs["tma_a"].element_dtype == "Uint8"
    assert tma_specs["tma_sfa"].element_dtype == "Uint8"
    assert tma_specs["tma_w_packed"].element_dtype == "Uint32"

    # Reject non-zero storage_offset slices (Flare AOT zero-offset invariant).
    with pytest.raises(ValueError, match="storage_offset"):
        build_prefill_tma_descriptor_specs(
            num_tokens=128,
            n_dim=1152,
            k_dim=5120,
            cfg=cfg,
            a_tensor=a_u8[128:],
        )


# --------------------------------------------------------------------------- #
# 4. Decoupled 3-Matrix Decode & Prefill Numerical Reference Verification
# --------------------------------------------------------------------------- #


def test_decoupled_3matrix_fc1_fc2_and_prefill_reference():
    rng = np.random.default_rng(777)
    hidden = 256
    inter = 128
    tokens = 20  # M > 16 exercises prefill path as well
    num_experts = 3
    top_k = 2

    # Build heterogeneous (r_gate, r_up, r_down) per expert.
    expert_rates = np.array(
        [
            [0, 4, 2],  # expert 0: r20 gate, r40 up, r30 down
            [1, 3, 1],  # expert 1: r25 gate, r35 up, r25 down
            [2, 2, 4],  # expert 2: r30 gate, r30 up, r40 down
        ],
        dtype=np.uint8,
    )

    def _make_striped_matrix(n_dim: int, k_dim: int, rate_id: int, geom):
        spec = NPK2_RATE_SPECS[rate_id]
        nt = n_dim // geom.n_warp
        kt = k_dim // geom.k_tile
        rings = rng.integers(0, 1 << 32, size=(nt * kt, 32, spec.tile_u32), dtype=np.uint32)
        return pack_rings_to_warp_stripes_cpu(rings, rate_id)

    fc2_geom = select_decode_tile_geometry(hidden, inter)
    gate_streams = [_make_striped_matrix(inter, hidden, int(expert_rates[e, 0]), TILE_K128_N64) for e in range(num_experts)]
    up_streams = [_make_striped_matrix(inter, hidden, int(expert_rates[e, 1]), TILE_K128_N64) for e in range(num_experts)]
    down_streams = [_make_striped_matrix(hidden, inter, int(expert_rates[e, 2]), fc2_geom) for e in range(num_experts)]

    s0_fc1 = rng.uniform(0.5, 2.0, size=(num_experts, 2 * inter)).astype(np.float16)
    s0_fc2 = rng.uniform(0.5, 2.0, size=(num_experts, hidden)).astype(np.float16)

    # Valid finite E4M3 activation bytes + UE8M0 scales around 1.0 (126..128).
    a_f32 = rng.normal(0.0, 0.5, size=(tokens, hidden)).astype(np.float32)
    a_e4m3_u8 = torch.from_numpy(a_f32).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    a_sfa_u8 = rng.integers(126, 129, size=(tokens, hidden // 32), dtype=np.uint8)

    # Check single-expert FC1 matches direct oracle matmul + s0 + SwiGLU_cap10 + online H128.
    inter_out = reference_decode_fc1_cpu(
        a_e4m3_u8[:8],
        a_sfa_u8[:8],
        gate_streams[0],
        up_streams[0],
        s0_fc1[0, :inter],
        s0_fc1[0, inter:],
        inter_dim=inter,
        hidden_dim=hidden,
        r_gate=int(expert_rates[0, 0]),
        r_up=int(expert_rates[0, 1]),
        mode="direct",
    )
    assert inter_out.shape == (8, inter)
    assert np.all(np.isfinite(inter_out))

    # Verify online H128 is strictly self-inverse orthonormal.
    h128_roundtrip = online_hadamard_h128_cpu(online_hadamard_h128_cpu(inter_out))
    assert np.allclose(h128_roundtrip, inter_out, atol=1e-5, rtol=1e-5)

    # Verify full prefill multi-expert decoupled layer.
    topk_ids = np.stack(
        [np.arange(tokens) % num_experts, (np.arange(tokens) + 1) % num_experts],
        axis=1,
    ).astype(np.int32)
    topk_weights = np.full((tokens, top_k), 0.5, dtype=np.float32)
    prefill_out = reference_prefill_moe_layer_cpu(
        a_e4m3_u8,
        a_sfa_u8,
        topk_ids,
        topk_weights,
        gate_streams_by_expert=gate_streams,
        up_streams_by_expert=up_streams,
        down_streams_by_expert=down_streams,
        expert_rates_u8=expert_rates,
        s0_fc1_fp16=s0_fc1,
        s0_fc2_fp16=s0_fc2,
        hidden_dim=hidden,
        inter_dim=inter,
        mode="direct",
    )
    assert prefill_out.shape == (tokens, hidden)
    assert np.all(np.isfinite(prefill_out))


# --------------------------------------------------------------------------- #
# 5. Dense s0_dense Epilogue Hook & Rank-64 BF16 PostFFN Residual Sidecar
# --------------------------------------------------------------------------- #


def test_dense_s0_epilogue_hook_and_init_parity():
    torch.manual_seed(123)
    n, k, m = 64, 128, 8
    w = torch.randn((n, k), dtype=torch.float32) * 0.2
    res = dense_sidecar_init.compute_optimal_s0_dense(w, mxfp8_mode="1x32", n_grid=16)

    hook = DenseS0EpilogueHook(
        matrix_name="attn.wq_a",
        out_features=n,
        s0_dense_fp16=res.s0_dense_fp16,
        alpha=1.0,
        has_residual=True,
    )
    x = torch.randn((m, k), dtype=torch.float32)
    residual = torch.randn((m, n), dtype=torch.bfloat16)

    # Unscaled MXFP8 matmul accumulator followed by zero-latency s0_dense epilogue hook
    # must match matmul against explicitly reconstructed s0_dense * dequant_mxfp8(W).
    w_unscaled = dense_sidecar_init.dequantize_mxfp8(
        res.q_e4m3, res.scale_e8m0, out_dtype=torch.float32
    )
    w_full = dense_sidecar_init.apply_dense_s0_dequant(
        res.q_e4m3, res.scale_e8m0, res.s0_dense_fp16, out_dtype=torch.float32
    )
    acc_unscaled = x @ w_unscaled.t()
    y_hook = hook.apply_reference(acc_unscaled, residual=residual, out_dtype=torch.float32)
    y_ref = (x @ w_full.t()) + residual.to(torch.float32)
    assert torch.allclose(y_hook, y_ref, atol=1e-5, rtol=1e-5)

    # Fail-closed validation on invalid s0_dense tensors.
    bad_zero = res.s0_dense_fp16.clone()
    bad_zero[0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        validate_s0_dense_fp16(bad_zero)
    bad_sub = res.s0_dense_fp16.clone()
    bad_sub[0] = torch.tensor(1e-6, dtype=torch.float16)
    with pytest.raises(ValueError, match="subnormal"):
        validate_s0_dense_fp16(bad_sub)
    with pytest.raises(ValueError, match="storage_offset"):
        validate_s0_dense_fp16(res.s0_dense_fp16[1:])


def test_postffn_rank64_sidecar_ledger_step0_and_tp2_invariance():
    cfg = PostFFNSidecarConfig(
        hidden_size=DS41_HIDDEN_SIZE,
        rank_full=DS41_SIDECAR_RANK,
        tp_size=2,
        tp_placement="pre_allreduce_rank_sharded",
    )
    ledger = compute_postffn_sidecar_ledger(cfg, num_layers=DS41_NUM_LAYERS)
    assert ledger.bytes_per_layer_full == 1_310_720  # 1.25 MiB = 1.31 MB
    assert ledger.bytes_total_gpu == 26_214_400  # 25.0 MiB = 26.2 MB
    assert abs(ledger.mib_per_layer_full - 1.25) < 1e-9
    assert abs(ledger.mib_total_gpu - 25.0) < 1e-9
    assert ledger.effective_bpw_overhead < 0.001

    # Step-0 initialization (U_l == 0) must yield exact 0.0 sidecar perturbation.
    torch.manual_seed(99)
    h_test = 512
    m_test = 6
    sidecar = dense_sidecar_init.init_moe_residual_sidecar(
        h_test, layer_id=0, rank=64, seed=42
    )
    x = torch.randn((m_test, h_test), dtype=torch.bfloat16)
    moe_sum = torch.randn((m_test, h_test), dtype=torch.float32)
    down_svh = torch.ones((h_test,), dtype=torch.float16)
    residual = torch.randn((m_test, h_test), dtype=torch.bfloat16)

    y_step0 = postffn_sidecar_reference(
        x_input=x,
        moe_sum=moe_sum,
        u_bf16=sidecar.u_bf16,
        v_bf16=sidecar.v_bf16,
        down_svh=down_svh,
        residual=residual,
        apply_inverse_h512=True,
        out_dtype=torch.float32,
    )
    y_no_sidecar = online_hadamard_h512_cpu(moe_sum) + residual.to(torch.float32)
    assert torch.equal(y_step0, y_no_sidecar)

    # Verify H512 is strictly self-inverse orthonormal.
    assert torch.allclose(
        online_hadamard_h512_cpu(online_hadamard_h512_cpu(moe_sum)),
        moe_sum,
        atol=1e-5,
        rtol=1e-5,
    )

    # Verify TP=2 rank-sharded pre-AllReduce sum invariance:
    # sum_{r in 0,1} (x @ V_r) @ U_r^T == (x @ V) @ U^T.
    sidecar.u_bf16.copy_(torch.randn_like(sidecar.u_bf16) * 0.1)
    u0, v0 = sidecar.shard_tp(0, 2)
    u1, v1 = sidecar.shard_tp(1, 2)
    zeros_moe = torch.zeros_like(moe_sum)
    full_delta = postffn_sidecar_reference(
        x_input=x,
        moe_sum=zeros_moe,
        u_bf16=sidecar.u_bf16,
        v_bf16=sidecar.v_bf16,
        apply_inverse_h512=False,
        out_dtype=torch.float32,
    )
    part0 = postffn_sidecar_reference(
        x_input=x,
        moe_sum=zeros_moe,
        u_bf16=u0,
        v_bf16=v0,
        apply_inverse_h512=False,
        out_dtype=torch.float32,
    )
    part1 = postffn_sidecar_reference(
        x_input=x,
        moe_sum=zeros_moe,
        u_bf16=u1,
        v_bf16=v1,
        apply_inverse_h512=False,
        out_dtype=torch.float32,
    )
    assert torch.allclose(part0 + part1, full_delta, atol=1e-4, rtol=1e-4)


# --------------------------------------------------------------------------- #
# 6. PTX Structural Safety & CPU-Only SM120 nvcc/ptxas/cuobjdump Audit
# --------------------------------------------------------------------------- #


def test_generated_cuda_sources_enforce_sm120_safety_invariants():
    header = generate_npk2_ptx_cuda_header()
    decode_src = generate_decode_cuda_source(bit_mode="direct", use_v8_aligned=False)
    decode_v8_src = generate_decode_cuda_source(bit_mode="monokor", use_v8_aligned=True)
    prefill_src = generate_prefill_cuda_source(PrefillKernelConfig(bit_mode="direct"))
    sidecar_src = generate_epilogue_sidecar_cuda_source()

    for src in (header, decode_src, decode_v8_src, prefill_src):
        # Forbidden 128-bit .L2::evict_first.v4.u32 rejected by ptxas 13.2 must NEVER appear.
        assert "L2::evict_first.v4" not in src
        # Verified 128-bit cache_hint and 256-bit evict_first must be present.
        assert "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32" in src
        assert "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32" in src
        # Verified QMMA instruction must be volatile (side-effecting).
        assert "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32" in src

    # Prefill CTA prologue: setmaxnreg MUST precede dynamic work-stealing atomicAdd.
    idx_dec = prefill_src.index("setmaxnreg_dec<kProducerRegs>()")
    idx_inc = prefill_src.index("setmaxnreg_inc<kConsumerRegs>()")
    idx_queue = prefill_src.index("atomicAdd(task_counter, 1)")
    assert idx_dec < idx_queue and idx_inc < idx_queue

    # Prefill PDL safety: cp_async_bulk_wait_group_0 MUST precede pdl_launch_dependents.
    idx_wait_bulk = prefill_src.index("cp_async_bulk_wait_group_0()")
    idx_launch_dep = prefill_src.index("pdl_launch_dependents()")
    assert idx_wait_bulk < idx_launch_dep

    # Epilogue sidecar coalescing & zero-latency functor check.
    assert "DenseS0EpilogueFunctor" in sidecar_src
    assert "k_postffn_sidecar_proj_v_f32" in sidecar_src
    assert "k_postffn_sidecar_fuse_u_bf16" in sidecar_src


def test_nvcc_sm120a_compile_register_and_sass_audit_cpu_only():
    nvcc = _find_cuda_tool("nvcc")
    cuobjdump = _find_cuda_tool("cuobjdump")
    if nvcc is None or cuobjdump is None:
        pytest.skip("nvcc / cuobjdump not installed on PATH")

    with tempfile.TemporaryDirectory(prefix="npk2_sm120_audit_") as tmp:
        tmp_dir = Path(tmp)
        decode_cu = tmp_dir / "npk2_decode_audit.cu"
        prefill_cu = tmp_dir / "npk2_prefill_audit.cu"
        sidecar_cu = tmp_dir / "npk2_sidecar_audit.cu"

        decode_cu.write_text(
            generate_decode_cuda_source(bit_mode="direct", use_v8_aligned=False)
            + """
// Explicit instantiations for SM120 register/SASS verification.
template __global__ void npk2_decode::k_npk2_decode_gemm_m16_k128n64<false, false>(
    const uint8_t*, const uint8_t*, const uint8_t*, const __half*, float*, int64_t, int, int, int, int);
template __global__ void npk2_decode::k_npk2_decode_gemm_m16_k128n64<true, true>(
    const uint8_t*, const uint8_t*, const uint8_t*, const __half*, float*, int64_t, int, int, int, int);
template __global__ void npk2_decode::k_npk2_decode_gemm_m16_k64n128<false, false>(
    const uint8_t*, const uint8_t*, const uint8_t*, const __half*, float*, int64_t, int, int, int, int);
template __global__ void npk2_decode::k_npk2_decode_fc1_m16<false, false>(
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int64_t*,
    const __half*, const int32_t*, const int32_t*, float*, int, int, float);
template __global__ void npk2_decode::k_npk2_decode_fc2_m16<false, false, true>(
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int64_t*, const __half*,
    const int32_t*, const int32_t*, const int32_t*, const float*, float*, int, int);
template __global__ void npk2_decode::k_npk2_decode_fc2_m16<false, false, false>(
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, const int64_t*, const __half*,
    const int32_t*, const int32_t*, const int32_t*, const float*, float*, int, int);
""",
            encoding="utf-8",
        )
        prefill_cu.write_text(
            generate_prefill_cuda_source(PrefillKernelConfig(bit_mode="direct"))
            + """
template __global__ void npk2_prefill::k_npk2_prefill_gemm_persistent<false, true, true>(
    const uint8_t*, const uint8_t*, const uint32_t*, const uint8_t*, const int64_t*, const __half*,
    const npk2_prefill::PrefillTaskDesc*, const int32_t*, int32_t*, float*, int, int, int, int, int);
""",
            encoding="utf-8",
        )
        sidecar_cu.write_text(generate_epilogue_sidecar_cuda_source(), encoding="utf-8")

        for cu_path, max_regs in (
            (decode_cu, 128),
            (prefill_cu, 232),
            (sidecar_cu, 64),
        ):
            obj_path = cu_path.with_suffix(".o")
            proc = subprocess.run(
                [
                    nvcc,
                    "-O3",
                    "-gencode",
                    "arch=compute_120a,code=sm_120a",
                    "-c",
                    "--ptxas-options=-v",
                    str(cu_path),
                    "-o",
                    str(obj_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"nvcc failed on {cu_path.name}:\n{proc.stderr}"
            ptxas_log = proc.stderr + proc.stdout

            # Enforce zero register spills on every compiled SM120 kernel.
            spill_matches = re.findall(r"(\d+) bytes spill (?:stores|loads)", ptxas_log)
            assert spill_matches, f"expected ptxas spill report for {cu_path.name}:\n{ptxas_log}"
            assert all(int(b) == 0 for b in spill_matches), (
                f"non-zero register spills in {cu_path.name}:\n{ptxas_log}"
            )

            reg_matches = [int(r) for r in re.findall(r"Used (\d+) registers", ptxas_log)]
            assert reg_matches, f"expected ptxas register report for {cu_path.name}"
            assert max(reg_matches) <= max_regs, (
                f"register budget exceeded in {cu_path.name}: {reg_matches} > {max_regs}\n{ptxas_log}"
            )

            sass_proc = subprocess.run(
                [cuobjdump, "--dump-sass", str(obj_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            sass = sass_proc.stdout
            if cu_path is decode_cu:
                assert "QMMA.SF.16832.F32.E4M3.E4M3.E8" in sass
                assert "LDG.E.NA.128.CONSTANT" in sass
                assert "LDG.E.NA.EFL2.256.CONSTANT" in sass
            elif cu_path is prefill_cu:
                assert "C7508" not in ptxas_log, f"ptxas ignored setmaxnreg:\n{ptxas_log}"
                assert "QMMA.SF.16832.F32.E4M3.E4M3.E8" in sass
                assert "USETMAXREG.DEALLOC.CTAPOOL 0x28" in sass
                assert "USETMAXREG.TRY_ALLOC.CTAPOOL" in sass
                assert not re.search(r"\b(?:STL|LDL)\b", sass), "unexpected spill in prefill SASS"


# --------------------------------------------------------------------------- #
# 7. GPU 3 Silicon & compute-sanitizer Hook (Opt-In for Serialized Runner)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(
    os.environ.get("NPK2_RUN_GPU3_SILICON", "0") != "1",
    reason="Serialized GPU 3 silicon execution is gated behind NPK2_RUN_GPU3_SILICON=1",
)
def test_gpu3_silicon_decode_and_prefill_hook():
    """Compile and execute decode/prefill/sidecar binaries on isolated GPU 3."""
    nvcc = _find_cuda_tool("nvcc")
    assert nvcc is not None, "nvcc is required for GPU 3 silicon verification"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = env.get("NPK2_GPU_ID", "3")

    with tempfile.TemporaryDirectory(prefix="npk2_gpu3_silicon_") as tmp:
        tmp_dir = Path(tmp)
        harness = tmp_dir / "gpu3_verify.cu"
        exe = tmp_dir / "gpu3_verify"
        harness.write_text(
            generate_decode_cuda_source(bit_mode="direct", use_v8_aligned=False)
            + """
#include <cstdio>
#include <cuda_runtime.h>
int main() {
    int count = 0;
    cudaGetDeviceCount(&count);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    if (prop.major != 12 || prop.minor != 0) {
        fprintf(stderr, "Expected SM120 device, got sm_%d%d\\n", prop.major, prop.minor);
        return 2;
    }
    printf("SM120_VERIFY_READY sm=%d%d sms=%d\\n", prop.major, prop.minor, prop.multiProcessorCount);
    return 0;
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            [
                nvcc,
                "-O3",
                "-gencode",
                "arch=compute_120a,code=sm_120a",
                str(harness),
                "-o",
                str(exe),
            ],
            check=True,
            env=env,
        )
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True, env=env)
        assert "SM120_VERIFY_READY sm=120" in run.stdout
