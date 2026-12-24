"""End-to-end test suite for TrellisMX v2 (procedural NPK 2.0) DS41-1214 PTQ & Zero-Floor KLD Evaluator."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import safe_open, save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
ENCODER_DIR = REPO_ROOT / "encoder"
if str(ENCODER_DIR) not in sys.path:
    sys.path.insert(0, str(ENCODER_DIR))

from dense_sidecar_init import (  # noqa: E402
    apply_dense_s0_dequant,
    compute_ds41_dense_and_sidecar_byte_ledger,
    compute_optimal_s0_dense,
    fit_moe_residual_sidecar_ridge,
    init_moe_residual_sidecar,
)
from ds41_1214_loader import (  # noqa: E402
    DS41ShardLoader,
    FP4_E2M1_VALUES,
    decode_ue8m0_to_fp32,
    dequantize_mxfp4,
    dequantize_mxfp8,
    detect_ds41_schema,
    quantize_mxfp4_reference,
    quantize_mxfp8_reference,
)
from eval_kld_zerofloor import (  # noqa: E402
    EQUAL11_DOMAINS,
    MatchedDS41StreamingEngine,
    WindowEvalRecord,
    aggregate_suite_results,
    compute_dsa_indexer_recall,
    compute_router_top6_jaccard,
    evaluate_matched_suite,
    load_eval_windows,
    paired_bootstrap_ci95,
    score_window_kld_fp64,
)
import npk2_spec  # noqa: E402
from run_8xh100_ptq import (  # noqa: E402
    DEFAULT_LOCK_PATH,
    FP16_MIN_NORMAL,
    LAYOUT_VERSION,
    LOCKED_MODE,
    RATE_BY_NAME,
    RATE_MENU,
    SCHEMA_VERSION,
    TILE_STEPS,
    _load_pcal,
    compute_exact_s0_overhead_bpw,
    decode_transition_words_e4m3_bytes,
    decode_utcvq2_tiles,
    decode_utcvq2_tiles_raw_e4m3,
    encode_matrix_curvetq_llvq,
    encode_utcvq2_tiles,
    ess_clip_importance_weights,
    load_v3_layer_experts_dequant,
    pack_circular_ring_v2_le,
    rademacher_vector,
    rotate_fc1_w13,
    rotate_fc2_w2,
    select_inter_hadamard_block,
    stage0_capture_calibration,
    stage1_allocate_rates,
    stage2_encode_distributed,
    tile_matrix_n4_k64,
    unpack_circular_ring_words_v2_le,
    unrotate_fc1_w13,
    unrotate_fc2_w2,
    untile_matrix_n4_k64,
    validate_npk2_lock,
)


# ---------------------------------------------------------------------------
# Synthetic 2-Layer Tiny DS41-1214 Checkpoint Builder
# ---------------------------------------------------------------------------

def _build_synthetic_ds41_checkpoint(
    ckpt_dir: Path,
    *,
    schema_variant: str = "native_1214",
    n_layers: int = 2,
    n_experts: int = 8,
    hidden: int = 128,
    moe_inter: int = 128,
    top_k: int = 2,
    vocab_size: int = 256,
    seed: int = 42,
) -> Path:
    """Create a complete multi-shard synthetic DS41 checkpoint with native MXFP4 experts + MXFP8 dense."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    is_hf = schema_variant == "hf_variant"
    lp = "model.layers" if is_hf else "layers"
    aa = "self_attn" if is_hf else "attn"
    fa = "mlp" if is_hf else "ffn"
    sc_suf = "weight_scale_inv" if is_hf else "scale"
    ep_names = ("gate_proj", "up_proj", "down_proj") if is_hf else ("w1", "w3", "w2")
    wq_a_name = "q_a_proj" if is_hf else "wq_a"
    wkv_name = "kv_a_proj_with_mqa" if is_hf else "wkv"
    wo_b_name = "o_b_proj" if is_hf else "wo_b"

    weight_map: dict[str, str] = {}

    # Top-level shard 00001
    top_tensors = {
        ("model.embed_tokens.weight" if is_hf else "embed.weight"): (
            torch.randn((vocab_size, hidden), generator=gen) * 0.25
        ).to(torch.bfloat16),
        ("model.norm.weight" if is_hf else "norm.weight"): torch.ones((hidden,), dtype=torch.bfloat16),
        ("lm_head.weight" if is_hf else "head.weight"): (
            torch.randn((vocab_size, hidden), generator=gen) * 0.15
        ).to(torch.bfloat16),
    }
    top_shard = "model-00001-of-00003.safetensors"
    save_file(top_tensors, str(ckpt_dir / top_shard))
    for k in top_tensors:
        weight_map[k] = top_shard

    # Per-layer shards 00002..
    for lid in range(n_layers):
        ltensors: dict[str, torch.Tensor] = {}
        # Router + norms
        ltensors[f"{lp}.{lid}.{fa}.gate.weight"] = (
            torch.randn((n_experts, hidden), generator=gen) * 0.1
        ).to(torch.bfloat16)
        bias_key = f"{lp}.{lid}.{fa}.gate.e_score_correction_bias" if is_hf else f"{lp}.{lid}.{fa}.gate.bias"
        ltensors[bias_key] = torch.zeros((n_experts,), dtype=torch.float32)
        ltensors[f"{lp}.{lid}.attn_norm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        ltensors[f"{lp}.{lid}.ffn_norm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)

        # Native MXFP8 [32, 32] dense attention & shared-expert matrices
        dense_specs = [
            (f"{lp}.{lid}.{aa}.{wq_a_name}", (64, hidden)),
            (f"{lp}.{lid}.{aa}.{wkv_name}", (64, hidden)),
            (f"{lp}.{lid}.{aa}.{wo_b_name}", (hidden, hidden)),
            (f"{lp}.{lid}.{fa}.shared_experts.{ep_names[0]}", (moe_inter, hidden)),
            (f"{lp}.{lid}.{fa}.shared_experts.{ep_names[1]}", (moe_inter, hidden)),
            (f"{lp}.{lid}.{fa}.shared_experts.{ep_names[2]}", (hidden, moe_inter)),
        ]
        for base_k, shape in dense_specs:
            wf = torch.randn(shape, generator=gen) * (0.05 / math.sqrt(shape[1] / 64.0))
            q8, s8, _ = quantize_mxfp8_reference(wf, block_shape=(32, 32))
            ltensors[f"{base_k}.weight"] = q8
            ltensors[f"{base_k}.{sc_suf}"] = s8

        # Native MXFP4 routed experts (packed int8 + F8_E8M0 block-32 scales)
        for e in range(n_experts):
            # Vary scale slightly across experts to mimic Zipf sensitivity structure.
            amp = 0.08 * (1.0 + 0.4 * (e == 0) + 0.25 * (e == 1))
            for pname, shape in (
                (ep_names[0], (moe_inter, hidden)),
                (ep_names[1], (moe_inter, hidden)),
                (ep_names[2], (hidden, moe_inter)),
            ):
                wf = torch.randn(shape, generator=gen) * amp
                w4, s4, _ = quantize_mxfp4_reference(wf, block_size=32, pack_dtype=torch.int8)
                ltensors[f"{lp}.{lid}.{fa}.experts.{e}.{pname}.weight"] = w4
                ltensors[f"{lp}.{lid}.{fa}.experts.{e}.{pname}.{sc_suf}"] = s4

        shard_name = f"model-{lid + 2:05d}-of-{n_layers + 1:05d}.safetensors"
        save_file(ltensors, str(ckpt_dir / shard_name))
        for k in ltensors:
            weight_map[k] = shard_name

    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2)
    )
    cfg = {
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": n_layers,
            "n_routed_experts": n_experts,
            "n_shared_experts": 1,
            "num_experts_per_tok": top_k,
            "scoring_func": "sqrtsoftplus",
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    return ckpt_dir


# ---------------------------------------------------------------------------
# 1. Bit-Exact MXFP4 / MXFP8 Dequantization & Schema Auto-Detection Tests
# ---------------------------------------------------------------------------

def test_ue8m0_and_mxfp4_mxfp8_bit_exact_dequant() -> None:
    # Exhaustive 256-entry UE8M0 verification against PyTorch float8_e8m0fnu
    u = torch.arange(256, dtype=torch.uint8)
    dec_u8 = decode_ue8m0_to_fp32(u)
    dec_e8m0 = u.view(torch.float8_e8m0fnu).to(torch.float32)
    assert torch.equal(dec_u8[:255], dec_e8m0[:255])
    assert torch.isnan(dec_u8[255]) and torch.isnan(dec_e8m0[255])

    # Exhaustive 256 packed MXFP4 byte patterns x random UE8M0 block-32 scales
    all_bytes = torch.arange(256, dtype=torch.uint8).reshape(16, 16)  # unpacked [16, 32]
    scales_u8 = torch.tensor([120, 127, 130, 125, 118, 132, 127, 124, 126, 128, 129, 122, 123, 131, 121, 127], dtype=torch.uint8).unsqueeze(1)
    deq = dequantize_mxfp4(all_bytes.view(torch.int8), scales_u8.view(torch.float8_e8m0fnu), block_size=32)

    # Independent scalar reference matching DS41 inference/convert.py
    ref = torch.empty((16, 32), dtype=torch.float32)
    for r in range(16):
        s_val = float(2.0 ** (int(scales_u8[r, 0].item()) - 127))
        for j in range(16):
            b = int(all_bytes[r, j].item())
            ref[r, 2 * j] = FP4_E2M1_VALUES[b & 0x0F] * s_val
            ref[r, 2 * j + 1] = FP4_E2M1_VALUES[(b >> 4) & 0x0F] * s_val
    assert torch.equal(deq, ref)

    # Native MXFP8 [32, 32] and [1, 32] bit-exact verification
    gen = torch.Generator().manual_seed(7)
    w = torch.randn((64, 96), generator=gen)
    for bshape in ((32, 32), (1, 32)):
        q8, s8, deq_ref = quantize_mxfp8_reference(w, block_shape=bshape)
        deq_check = dequantize_mxfp8(q8, s8, block_shape=bshape)
        assert torch.equal(deq_check, deq_ref)


def test_schema_autodetection_native_and_hf_variants(tmp_path: Path) -> None:
    d_native = _build_synthetic_ds41_checkpoint(tmp_path / "native", schema_variant="native_1214")
    d_hf = _build_synthetic_ds41_checkpoint(tmp_path / "hf", schema_variant="hf_variant")

    s_nat = detect_ds41_schema(d_native)
    assert s_nat.layer_prefix == "layers"
    assert s_nat.ffn_attr == "ffn"
    assert s_nat.scale_suffix == "scale"
    assert s_nat.expert_proj_names == {"gate": "w1", "up": "w3", "down": "w2"}

    s_hf = detect_ds41_schema(d_hf)
    assert s_hf.layer_prefix == "model.layers"
    assert s_hf.ffn_attr == "mlp"
    assert s_hf.scale_suffix == "weight_scale_inv"
    assert s_hf.expert_proj_names == {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}

    # Verify both loaders produce bit-identical dequantized expert weights (same RNG seed).
    l_nat = DS41ShardLoader(d_native)
    l_hf = DS41ShardLoader(d_hf)
    e_nat = l_nat.load_layer_routed_experts(0, expert_ids=[0, 3], tp_rank=1, tp_size=2)
    e_hf = l_hf.load_layer_routed_experts(0, expert_ids=[0, 3], tp_rank=1, tp_size=2)
    for eid in (0, 3):
        for proj in ("gate", "up", "down"):
            assert torch.equal(e_nat[eid][proj], e_hf[eid][proj])


# ---------------------------------------------------------------------------
# 2. Dense s0_dense & Rank-64 BF16 Sidecar Tests
# ---------------------------------------------------------------------------

def test_dense_s0_octave_removal_and_sidecar_zero_step0_parity() -> None:
    gen = torch.Generator().manual_seed(123)
    # Create dense matrix with varying row magnitudes to exercise UE8M0 octave floor.
    row_scales = torch.pow(2.0, torch.linspace(-2.0, 2.0, 64)) * 0.71
    w = torch.randn((64, 128), generator=gen) * row_scales.unsqueeze(1)
    h_diag = torch.rand((128,), generator=gen) + 0.5

    for mode in ("1x32", "32x32"):
        res = compute_optimal_s0_dense(w, h_diag=h_diag, mxfp8_mode=mode, n_grid=32)
        assert res.s0_dense_fp16.dtype == torch.float16
        assert res.optimized_mse < res.baseline_mse, f"{mode}: opt={res.optimized_mse} >= base={res.baseline_mse}"
        assert res.octave_gain_ratio > 1.05
        # Verify apply_dense_s0_dequant reproduces exact optimized MSE.
        rec = apply_dense_s0_dequant(res.q_e4m3, res.scale_e8m0, res.s0_dense_fp16)
        w_mse = float(((w - rec).square() * h_diag.unsqueeze(0)).sum(dim=1).mean().item() / h_diag.sum().item())
        assert abs(w_mse - res.optimized_mse) < 1e-7

    # Exact DS41-1214 byte ledger checks (< 5 MiB s0_dense, 1.25 MiB/layer sidecar).
    ledger = compute_ds41_dense_and_sidecar_byte_ledger()
    assert ledger["s0_dense_total_bytes"] == 4_608_000
    assert ledger["s0_dense_total_mib"] < 5.0
    assert ledger["sidecar_bytes_per_layer"] == 1_310_720
    assert ledger["sidecar_bytes_per_gpu_tp"] == 26_214_400

    # Rank-64 (scaled to rank-16 on H=128) BF16 sidecar Step-0 exact 0.0 perturbation + TP2 split parity.
    x_cal = torch.randn((256, 128), generator=gen)
    true_v = torch.linalg.qr(torch.randn((128, 8), generator=gen))[0]
    true_u = torch.randn((128, 8), generator=gen) * 0.3
    r_cal = (x_cal @ true_v) @ true_u.t() + 0.01 * torch.randn((256, 128), generator=gen)

    sc = init_moe_residual_sidecar(128, layer_id=0, rank=16, calib_inputs=x_cal, calib_residuals=r_cal)
    assert sc.u_bf16.dtype == torch.bfloat16 and sc.v_bf16.dtype == torch.bfloat16
    assert torch.count_nonzero(sc.u_bf16).item() == 0
    assert sc.init_source == "residual_svd"
    assert sc.explained_variance_ratio > 0.90

    # Exact 0.0 Step-0 perturbation.
    delta_step0 = sc.forward(x_cal.to(torch.bfloat16))
    assert float(delta_step0.abs().max().item()) == 0.0

    # Orthonormality of V_l within BF16 rounding tolerance.
    gram = sc.v_bf16.float().t() @ sc.v_bf16.float()
    assert float((gram - torch.eye(16)).abs().max().item()) < 0.02

    # Diagnostic ridge fit strictly reduces residual MSE and TP=2 rank shard sums identically.
    u_fit, mse_before, mse_after = fit_moe_residual_sidecar_ridge(sc, x_cal, r_cal)
    assert mse_after < 0.05 * mse_before
    sc.u_bf16.copy_(u_fit)
    u0, v0 = sc.shard_tp(0, 2)
    u1, v1 = sc.shard_tp(1, 2)
    y_full = sc.forward(x_cal)
    y_tp_sum = (x_cal @ v0.float()) @ u0.float().t() + (x_cal @ v1.float()) @ u1.float().t()
    assert float((y_full - y_tp_sum).abs().max().item()) < 1e-4


# ---------------------------------------------------------------------------
# 3. Lock Precondition, Golden Vectors, v2-le GF(2) Proof, & Exact U=4096 half2 Viterbi
# ---------------------------------------------------------------------------

def test_npk2_lock_precondition_enforced(tmp_path: Path) -> None:
    missing_lock = tmp_path / "missing_lock.json"
    with pytest.raises(RuntimeError, match="not found"):
        validate_npk2_lock(missing_lock)

    # Validate directly against official spec/npk2_lock.json + encoder/npk2_spec.py
    checked = validate_npk2_lock(DEFAULT_LOCK_PATH, expected_bit_mode="direct", expected_layout_version="trle-v1")
    assert checked.bit_mode == "direct"
    assert checked.bit_mode_int == 0
    assert checked.m_const == 0x61C86A4D
    assert checked.c_const == 0x85EBCA6B
    assert checked.layout_version == "trle-v1"
    assert checked.codec_variant == "utcvq2-direct-u4096"
    assert checked.lock_sha256 == "e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25"

    # Mismatched bit_mode rejected.
    with pytest.raises(RuntimeError, match="conflicts with locked"):
        validate_npk2_lock(DEFAULT_LOCK_PATH, expected_bit_mode="monokor")

    # Tampered hash rejected on a copied lock file.
    tampered_lock = tmp_path / "tampered_lock.json"
    raw = json.loads(DEFAULT_LOCK_PATH.read_text())
    raw["lock_sha256"] = "0" * 64
    tampered_lock.write_text(json.dumps(raw))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        validate_npk2_lock(tampered_lock)


def test_codec_golden_vectors_v2_le_gf2_and_rotations() -> None:
    # Exact codec golden vectors from npk2_spec.GOLDEN_VECTORS (M_CONST=0x61C86A4D, C_CONST=0x85EBCA6B)
    w01 = torch.tensor([0, 1], dtype=torch.int64)
    d0, d1 = decode_transition_words_e4m3_bytes(w01, bit_mode="direct")
    assert (int(d0[0]), int(d1[0])) == npk2_spec.GOLDEN_VECTORS[(0, 0)] == (0x9B, 0x85)
    assert (int(d0[1]), int(d1[1])) == npk2_spec.GOLDEN_VECTORS[(0, 1)] == (0x9C, 0x97)

    m0, m1 = decode_transition_words_e4m3_bytes(w01, bit_mode="monokor")
    assert (int(m0[0]), int(m1[0])) == npk2_spec.GOLDEN_VECTORS[(1, 0)] == (0x1D, 0x02)
    assert (int(m0[1]), int(m1[1])) == npk2_spec.GOLDEN_VECTORS[(1, 1)] == (0x12, 0x1B)

    # GF(2) linearity / one-hot ring bit extraction proof across ALL 5 rates (zero + every single ring bit)
    for rate in RATE_MENU:
        n_bits = rate.ring_bits
        # Build [1 + n_bits, tile_bytes]: row 0 is all zeros, row b+1 has bit b set (little-endian).
        rings = torch.zeros((1 + n_bits, rate.tile_bytes), dtype=torch.uint8)
        for b in range(n_bits):
            rings[1 + b, b >> 3] = 1 << (b & 7)
        words = unpack_circular_ring_words_v2_le(rings, rate)  # [1 + n_bits, 128]
        assert int(words[0].abs().sum().item()) == 0

        # Independent bit-array reference: w[t'] reads L_r bits starting at pos = (t' * k_step) mod N_bits.
        t_prime = np.arange(TILE_STEPS)
        starts = t_prime * rate.k_step
        for b in range(n_bits):
            # Bit b contributes to step t' at bit position `off = (b - starts[t']) mod n_bits` iff off < L_r.
            offs = (b - starts) % n_bits
            expected = np.where(offs < rate.window_bits, 1 << np.minimum(offs, rate.window_bits), 0)
            np.testing.assert_array_equal(words[1 + b].numpy(), expected)

    # N4 x K64 2D tile roundtrip and non-commuting rotation invertibility (TP2 H128 & TP4 H64)
    gen = torch.Generator().manual_seed(99)
    for inter_local in (128, 64, 576):
        h_blk = select_inter_hadamard_block(inter_local)
        assert h_blk == (128 if inter_local % 128 == 0 else 64)

    w13 = torch.randn((64, 128), generator=gen)
    suh = rademacher_vector(128, 11, torch.device("cpu"))
    assert float((unrotate_fc1_w13(rotate_fc1_w13(w13, suh), suh) - w13).abs().max().item()) < 1e-5
    assert torch.equal(untile_matrix_n4_k64(tile_matrix_n4_k64(w13), 64, 128), w13)

    w2 = torch.randn((128, 64), generator=gen)
    d_in = rademacher_vector(64, 12, torch.device("cpu"))
    d_out = rademacher_vector(128, 13, torch.device("cpu"))
    assert float((unrotate_fc2_w2(rotate_fc2_w2(w2, d_in, d_out), d_in, d_out) - w2).abs().max().item()) < 1e-5


def test_exact_u4096_half2_viterbi_parity_determinism_idempotence() -> None:
    """Verify full U=4,096 half2 vs FP32 parity (< 1e-4 rel MSE), determinism, and idempotence under wide d_t."""
    gen = torch.Generator().manual_seed(20261223)
    x = torch.randn((2, 256), generator=gen)
    # Adversarial wide LDL curvature diagonal spanning 4 orders of magnitude.
    d_t = torch.pow(10.0, torch.linspace(-2.0, 2.0, 256)).unsqueeze(0).expand(2, 256).contiguous()
    rate = RATE_BY_NAME["r20"]

    p_h2_a, q_h2_a = encode_utcvq2_tiles(x, rate, curvature=d_t, bit_mode="direct", arithmetic="half2", halo_steps=32)
    p_h2_b, q_h2_b = encode_utcvq2_tiles(x, rate, curvature=d_t, bit_mode="direct", arithmetic="half2", halo_steps=32)
    _, q_f32 = encode_utcvq2_tiles(x, rate, curvature=d_t, bit_mode="direct", arithmetic="fp32", halo_steps=32)

    # 100% determinism
    assert torch.equal(p_h2_a, p_h2_b)
    assert torch.equal(q_h2_a, q_h2_b)

    # Exact decode match from exported trle-v1 bytes
    assert torch.equal(decode_utcvq2_tiles(p_h2_a, rate, bit_mode="direct"), q_h2_a)

    # Relative MSE excess vs FP32 < 1e-4 (evaluated on normalized clamped curvature used inside DP)
    d_norm = (d_t / d_t.mean(dim=1, keepdim=True)).clamp(0.05, 20.0)
    mse_h2 = float(((x - q_h2_a).square() * d_norm).mean().item())
    mse_f32 = float(((x - q_f32).square() * d_norm).mean().item())
    rel_excess = (mse_h2 - mse_f32) / max(mse_f32, 1e-12)
    assert rel_excess < 1e-4, f"half2 rel MSE excess {rel_excess:.3e} >= 1e-4 (h2={mse_h2}, f32={mse_f32})"

    # 100% decoded-value idempotence Q(Q(x)) == Q(x)
    _, q_idem = encode_utcvq2_tiles(q_h2_a, rate, curvature=d_t, bit_mode="direct", arithmetic="half2", halo_steps=32)
    assert torch.allclose(q_idem, q_h2_a, atol=1e-6, rtol=0.0)

    # Verify Gain Absorption Law on matrix encode: s0 > 0 normal FP16 and exact W_hat_rot == s0 * raw_e4m3
    w_rot = torch.randn((8, 64), generator=gen) * 0.25
    packed, s0_fp16, w_hat = encode_matrix_curvetq_llvq(w_rot, rate, bit_mode="direct", arithmetic="half2", beam_width=64)
    assert s0_fp16.dtype == torch.float16
    assert bool((s0_fp16.float() >= FP16_MIN_NORMAL).all())
    raw_dec = untile_matrix_n4_k64(decode_utcvq2_tiles_raw_e4m3(packed, rate, bit_mode="direct"), 8, 64)
    assert torch.equal(w_hat, raw_dec * s0_fp16.float().unsqueeze(1))


# ---------------------------------------------------------------------------
# 4. Full End-to-End 2-Layer Tiny DS41 PTQ + Resume Idempotence + Zero-Floor KLD Eval
# ---------------------------------------------------------------------------

def test_end_to_end_tiny_ds41_ptq_resume_and_zerofloor_kld(tmp_path: Path) -> None:
    ckpt_dir = _build_synthetic_ds41_checkpoint(
        tmp_path / "ds41_tiny",
        n_layers=2,
        n_experts=8,
        hidden=128,
        moe_inter=128,
        top_k=2,
        vocab_size=256,
        seed=2026,
    )
    lock_path = DEFAULT_LOCK_PATH

    # Verify exact DS41-1214 TP2 s0 overhead arithmetic (0.006713 bpw)
    ds41_s0_bpw = compute_exact_s0_overhead_bpw(5120, 2304, tp_size=2, dtype_bits=16)
    assert abs(ds41_s0_bpw - 0.006712963) < 1e-7

    loader = DS41ShardLoader(ckpt_dir)
    out_dir = tmp_path / "ptq_out"

    # Build multi-domain P_CAL respecting swe <= 12% and tool_agentic <= 13%
    gen = torch.Generator().manual_seed(31415)
    pcal_domains = list(EQUAL11_DOMAINS) + ["pretrain"]  # 12 windows -> swe=8.33%, agentic=8.33%
    pcal_acts = torch.randn((len(pcal_domains), 32, 128), generator=gen)

    # Stage 0: Layer-streaming calibration capture
    s0_summary = stage0_capture_calibration(
        loader,
        pcal_acts,
        out_dir,
        calib_domains=pcal_domains,
        layer_ids=[0, 1],
        device="cpu",
    )
    assert s0_summary["domain_audit"]["swe_cap_passed"]
    assert s0_summary["domain_audit"]["tool_agentic_cap_passed"]
    assert len(s0_summary["layers"]) == 2
    for lmeta in s0_summary["layers"]:
        assert lmeta["kl_ldlq_ess"] > 0.0
        assert lmeta["mean_gate_sens"] > 0.0 and lmeta["mean_up_sens"] > 0.0 and lmeta["mean_down_sens"] > 0.0

    # Also test ESS-clipping function directly on heavy-tailed weights
    heavy = torch.cat((torch.ones(1000), torch.full((10,), 10000.0)))
    clipped, ess_val, applied_mult = ess_clip_importance_weights(heavy, max_clip_mult=8.0, min_ess=500.0)
    assert ess_val >= 500.0
    assert applied_mult <= 8.0 + 1e-6
    assert float(clipped.max().item()) <= 8.0001 * float(clipped.mean().item())

    # Stage 1: Empirical-Bayes shrunk + 5-bootstrap global cross-layer Lagrangian DP (target 2.445 bpw incl. 0.0067 s0)
    alloc_path = out_dir / "allocation_v3.json"
    alloc_doc = stage1_allocate_rates(
        out_dir / "stage0_cal",
        alloc_path,
        layer_ids=[0, 1],
        hidden_size=128,
        moe_inter=128,
        target_bpw=2.445,
        tp_size=2,
        s0_overhead_bpw=ds41_s0_bpw,  # exact DS41 0.006713 bpw overhead
        bit_mode=LOCKED_MODE,
    )
    assert alloc_doc["solver"] == "global-cross-layer-lagrangian-dp"
    assert abs(alloc_doc["achieved_bpw"] - 2.445) < 0.02
    assert len(alloc_doc["sha256"]) == 64
    # Confirm 3 independent rates per expert
    assert len(alloc_doc["layers"]["0"]) == 8 and len(alloc_doc["layers"]["0"][0]) == 3

    # Stage 2: Encode 2 layers into verified v3 procedural-npk2 checkpoints validated against official spec/npk2_lock.json
    manifest1 = stage2_encode_distributed(
        loader,
        alloc_doc,
        out_dir,
        lock_path=lock_path,
        stage0_dir=out_dir / "stage0_cal",
        layer_ids=[0, 1],
        device="cpu",
        tp_size=2,
        sidecar_rank=16,
        bit_mode=LOCKED_MODE,
        arithmetic="half2",
        beam_width=32,
        resume=False,
    )
    assert manifest1["schema"] == SCHEMA_VERSION
    assert manifest1["layout_version"] == "trle-v1"
    assert manifest1["bit_mode"] == "direct"
    assert manifest1["m_const"] == "0x61C86A4D"
    assert manifest1["c_const"] == "0x85EBCA6B"
    assert manifest1["gain_law"] == "absorbed-in-s0-fp16"
    assert manifest1["n_layers"] == 2
    assert (out_dir / "trellismx_v2_manifest.json").is_file()

    # Check __metadata__ via npk2_spec.validate_checkpoint_codec_metadata and dequantized v3 layer loading
    l0_r0 = out_dir / "trellismx_v2" / "tp2" / "layer-000-rank-0.safetensors"
    l1_r0 = out_dir / "trellismx_v2" / "tp2" / "layer-001-rank-0.safetensors"
    with safe_open(str(l0_r0), framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        npk2_spec.validate_checkpoint_codec_metadata(meta)
        assert meta["schema"] == SCHEMA_VERSION
        assert meta["layout_version"] == "trle-v1"
        assert meta["bit_mode"] == "direct"
        assert meta["m_const"] == "0x61C86A4D"
        assert meta["gain_law"] == "absorbed-in-s0-fp16"
    dec0 = load_v3_layer_experts_dequant(l0_r0)
    assert dec0["gate"].shape == (8, 64, 128)
    assert dec0["down"].shape == (8, 128, 64)
    assert torch.count_nonzero(dec0["sidecar_u_bf16"]).item() == 0

    # Resume idempotence test: delete layer 1 receipt + files, re-run with resume=True.
    l0_mtime_before = l0_r0.stat().st_mtime_ns
    l0_sha_before = manifest1["layers"][0]["ranks"][0]["sha256"]
    l1_content_sha_before = manifest1["layers"][1]["ranks"][0]["content_sha256"]

    (out_dir / "receipts" / "layer-001.done.json").unlink()
    l1_r0.unlink()
    time.sleep(0.02)

    manifest2 = stage2_encode_distributed(
        loader,
        alloc_doc,
        out_dir,
        lock_path=lock_path,
        stage0_dir=out_dir / "stage0_cal",
        layer_ids=[0, 1],
        device="cpu",
        tp_size=2,
        sidecar_rank=16,
        bit_mode=LOCKED_MODE,
        arithmetic="half2",
        beam_width=32,
        resume=True,
    )
    # Layer 0 skipped untouched (same mtime and file SHA-256); Layer 1 re-encoded to bit-identical content SHA-256!
    assert l0_r0.stat().st_mtime_ns == l0_mtime_before
    assert manifest2["layers"][0]["ranks"][0]["sha256"] == l0_sha_before
    assert manifest2["layers"][1]["ranks"][0]["content_sha256"] == l1_content_sha_before

    # Zero-Floor Matched-Engine KLD Evaluation
    teacher = MatchedDS41StreamingEngine(ckpt_dir, v3_dir=None, layer_ids=[0, 1], device="cpu", tp_size=2)
    student = MatchedDS41StreamingEngine(ckpt_dir, v3_dir=out_dir, layer_ids=[0, 1], device="cpu", tp_size=2)

    # Build Equal-11 windows with intentionally UNEQUAL window counts (3 windows for swe, 1 for others)
    # to prove strict 1/11 equal-domain aggregation differs from unweighted window mean!
    eval_windows = []
    for dom_idx, dom in enumerate(EQUAL11_DOMAINS):
        n_rep = 3 if dom == "swe" else 1
        for rep in range(n_rep):
            ids = torch.randint(0, 256, (33,), generator=gen, dtype=torch.long)
            asst_mask = np.zeros(32, dtype=bool)
            asst_mask[16:] = True
            eval_windows.append(
                {
                    "input_ids": ids,
                    "domain": dom,
                    "assistant_mask": asst_mask,
                    "cal_13gram_fraction": 0.002,
                }
            )

    # 1. Exact Zero-Floor Identity Check (Native MXFP4 == Native MXFP4 -> KLD == 0.000000)
    zf_summary, zf_recs = evaluate_matched_suite(
        teacher,
        teacher,
        eval_windows[:3],
        suite_name="zerofloor_identity",
        expected_domains=None,
        pos_split=16,
        collect_dsa_topk=8,
        run_shift_canary=False,
        bootstrap_resamples=200,
    )
    assert zf_summary["equal_domain_mean_kld"] == 0.0
    assert zf_summary["unweighted_window_mean_kld"] == 0.0
    assert zf_summary["top1_agreement_pct"] == 100.0
    assert abs(zf_summary["perplexity_ratio"] - 1.0) < 1e-12
    assert zf_summary["secondary_diagnostics"]["dsa_indexer_recall_pos_gt_1024"] == 1.0
    assert zf_summary["secondary_diagnostics"]["router_top6_mean_jaccard"] == 1.0
    assert zf_summary["checks"]["r0_repeat_passed"]

    # 2. Quantized TrellisMX v2 Student vs Native MXFP4 Teacher across all 11 Equal-11 domains
    st_summary, st_recs = evaluate_matched_suite(
        teacher,
        student,
        eval_windows,
        suite_name="equal11_smoke",
        expected_domains=EQUAL11_DOMAINS,
        pos_split=16,
        collect_dsa_topk=8,
        run_shift_canary=False,
        bootstrap_resamples=500,
    )
    assert st_summary["equal_expected_complete"] is True
    assert st_summary["missing_expected_domains"] == []
    assert len(st_summary["by_domain_mean_kld"]) == 11
    # Verify exact 1/11 arithmetic!
    manual_eq11 = float(np.mean([st_summary["by_domain_mean_kld"][d] for d in EQUAL11_DOMAINS]))
    assert abs(st_summary["equal_domain_mean_kld"] - manual_eq11) < 1e-12
    assert abs(st_summary["equal_expected_mean_kld"] - manual_eq11) < 1e-12
    assert st_summary["checks"]["r0_repeat_passed"]
    assert st_summary["secondary_diagnostics"]["position_decomposition"]["pos_le_mean_kld"] is not None
    assert st_summary["secondary_diagnostics"]["position_decomposition"]["pos_gt_mean_kld"] is not None
    assert st_summary["secondary_diagnostics"]["role_decomposition"]["assistant_only_mean_kld"] is not None
    assert st_summary["secondary_diagnostics"]["role_decomposition"]["prompt_only_mean_kld"] is not None
    assert 0.0 <= st_summary["secondary_diagnostics"]["dsa_indexer_recall_all"] <= 1.0


def test_equal11_ood15_8k_pos1024_32k_dsa_and_paired_bootstrap() -> None:
    """Verify Equal-11 vs unweighted separation, OOD-15, 8K pos>1024 mass share, 32K DSA recall, and paired CI."""
    rng = np.random.default_rng(77)

    # Equal-11 synthetic 8K records: 10 windows in 'swe' with KLD ~0.12, 2 windows in other 10 domains with KLD ~0.04.
    recs_a: list[WindowEvalRecord] = []
    recs_b: list[WindowEvalRecord] = []
    wid = 0
    for dom in EQUAL11_DOMAINS:
        n_w = 10 if dom == "swe" else 2
        for _ in range(n_w):
            # 8K window (8191 positions): higher KLD at pos > 1024, lower on assistant mask.
            kls_a = np.empty(8191, dtype=np.float64)
            base = 0.12 if dom == "swe" else 0.04
            kls_a[:1024] = base * 0.4 + rng.normal(0.0, 0.002, size=1024).clip(-0.005, 0.005)
            kls_a[1024:] = base * 1.1 + rng.normal(0.0, 0.002, size=8191 - 1024).clip(-0.005, 0.005)
            kls_b = kls_a * 0.85  # Model B is strictly 15% better on every paired window
            asst = np.zeros(8191, dtype=bool)
            asst[-1000:] = True
            kls_a[asst] *= 0.3
            kls_b[asst] *= 0.3

            recs_a.append(WindowEvalRecord(wid, dom, kls_a, 7800, 6000, -10000.0, -10200.0, assistant_mask=asst))
            recs_b.append(WindowEvalRecord(wid, dom, kls_b, 7900, 6000, -10000.0, -10150.0, assistant_mask=asst))
            wid += 1

    res = aggregate_suite_results(
        recs_b,
        suite_name="equal11_8k",
        expected_domains=EQUAL11_DOMAINS,
        pos_split=1024,
        baseline_records=recs_a,
        bootstrap_resamples=2000,
    )
    # Strict Equal-11 must be much lower than unweighted mean (since oversampled swe gets weight 1/11, not 10/30).
    assert res["equal_domain_mean_kld"] < res["unweighted_window_mean_kld"] - 0.01
    # Paired CI for (B - A) must be strictly negative (statistically significant improvement).
    ci = res["paired_bootstrap_ci95"]
    assert ci["stratified_equal_domain"] is True
    assert ci["mean_diff"] < 0.0 and ci["ci95"][1] < 0.0
    # 8K pos > 1024 carries the vast majority of KL mass, and assistant_only < prompt_only.
    pos_d = res["secondary_diagnostics"]["position_decomposition"]
    role_d = res["secondary_diagnostics"]["role_decomposition"]
    assert pos_d["pos_gt_kl_mass_fraction"] > 0.90
    assert role_d["assistant_only_mean_kld"] < role_d["prompt_only_mean_kld"]

    # 32K DSA indexer recall check (> 0.95 gate) + Top-6 router Jaccard drift check (< 3 pp gate)
    t_idx = np.tile(np.arange(512, dtype=np.int32), (1, 1100, 1))
    s_idx = t_idx.copy()
    s_idx[:, :, :10] = 9999  # 502 / 512 = 0.9805 recall (> 0.95)
    dsa_res = compute_dsa_indexer_recall(t_idx, s_idx, min_pos=1024)
    assert abs(dsa_res["recall_pos_gt_min"] - (502.0 / 512.0)) < 1e-6
    assert dsa_res["gate_gt_095_passed"] is True

    t_r = np.tile(np.arange(6, dtype=np.int32), (100, 1))
    s_r = t_r.copy()
    s_r[0, 5] = 99  # 1/100 tokens changed 1 expert -> Jaccard = (99*1 + 5/7)/100 = 0.99714 -> drift 0.29 pp < 3 pp
    j_res = compute_router_top6_jaccard(t_r, s_r)
    assert j_res["gate_lt_3pp_passed"] is True

    # Zero-floor FP64 logit check directly
    logits = torch.randn((32, 128), dtype=torch.float32)
    sc_zero = score_window_kld_fp64(logits, logits, torch.zeros(32, dtype=torch.long))
    assert float(sc_zero["kls"].max()) == 0.0
    assert sc_zero["top1_hits"] == 32


def test_step1_safetensors_and_legacy_pt_bridge(tmp_path: Path) -> None:
    """Verify `.safetensors` + companion manifests/parquet AND legacy `.pt` loading in PTQ & KLD eval."""
    ckpt_dir = _build_synthetic_ds41_checkpoint(tmp_path / "ds41_tiny", n_layers=1, n_experts=4, hidden=128, moe_inter=128, vocab_size=256)
    loader = DS41ShardLoader(ckpt_dir)

    # 1. Step 1 `packs/P_CAL.safetensors` + `splits_manifest.json` + `split_assignments/P_CAL.parquet`
    splits_root = tmp_path / "disjoint_splits"
    packs_dir = splits_root / "packs"
    assign_dir = splits_root / "split_assignments"
    packs_dir.mkdir(parents=True)
    assign_dir.mkdir(parents=True)

    pcal_ids = torch.randint(0, 256, (10, 16), dtype=torch.int32)
    pcal_st = packs_dir / "P_CAL.safetensors"
    save_file({"input_ids": pcal_ids}, str(pcal_st))
    splits_man = {
        "schema_version": "trellismx.v2.disjoint-splits.v1",
        "splits": {
            "P_CAL": {
                "path": str(pcal_st),
                "seq_len": 16,
                "num_windows": 10,
                "domain_shares": {"swe": 0.10, "tool_agentic": 0.10, "pretraining": 0.50, "code": 0.30},
            }
        },
    }
    man_file = splits_root / "splits_manifest.json"
    man_file.write_text(json.dumps(splits_man, indent=2))

    acts_st, doms_st = _load_pcal(pcal_st, loader)
    assert acts_st.shape == (10, 16, 128)
    assert len(doms_st) == 10
    assert doms_st.count("swe") == 1 and doms_st.count("tool_agentic") == 1 and doms_st.count("pretraining") == 5

    # Passing splits_manifest.json directly also works identically.
    acts_man, doms_man = _load_pcal(man_file, loader)
    assert torch.equal(acts_man, acts_st) and doms_man == doms_st

    # Legacy `.pt` still works identically.
    pcal_pt = tmp_path / "pcal_legacy.pt"
    torch.save({"input_ids": pcal_ids, "domains": doms_st}, pcal_pt)
    acts_pt, doms_pt = _load_pcal(pcal_pt, loader)
    assert torch.equal(acts_pt, acts_st) and doms_pt == doms_st

    # 2. Step 1 `equal11_2k/equal11_2k_all.safetensors` + `equal11_2k_manifest.json` AND `equal11/equal11_manifest.json`
    e11_2k_dir = tmp_path / "equal11_2k"
    e11_2k_dir.mkdir()
    e11_doms = ["agentic", "agentic", "code", "code", "swe", "swe"]
    e11_ids = torch.randint(0, 256, (len(e11_doms), 32), dtype=torch.int32)
    e11_st = e11_2k_dir / "equal11_2k_all.safetensors"
    save_file({"input_ids": e11_ids}, str(e11_st))
    (e11_2k_dir / "equal11_2k_manifest.json").write_text(
        json.dumps({"combined_path": str(e11_st), "window_domains": e11_doms})
    )
    wins_2k = load_eval_windows(e11_st)
    assert len(wins_2k) == 6
    assert [w["domain"] for w in wins_2k] == e11_doms
    assert torch.equal(wins_2k[0]["input_ids"], e11_ids[0].to(torch.long))

    # Nested `equal11_manifest.json` (actual `build_equal11_eval.py` structure) + single-domain pack
    e11_nested_dir = tmp_path / "equal11"
    e11_nested_dir.mkdir()
    e11_8k_st = e11_nested_dir / "equal11_8k_all.safetensors"
    e11_8k_code = e11_nested_dir / "equal11_8k_code.safetensors"
    save_file({"input_ids": e11_ids}, str(e11_8k_st))
    save_file({"input_ids": e11_ids[:2]}, str(e11_8k_code))
    (e11_nested_dir / "equal11_manifest.json").write_text(
        json.dumps(
            {
                "suites": {
                    "equal11_8k": {
                        "combined_path": str(e11_8k_st),
                        "window_domains": e11_doms,
                        "domains": {"code": {"path": str(e11_8k_code), "domain": "code", "num_windows": 2}},
                    }
                }
            }
        )
    )
    wins_8k = load_eval_windows(e11_8k_st)
    assert [w["domain"] for w in wins_8k] == e11_doms
    wins_8k_code = load_eval_windows(e11_8k_code)
    assert [w["domain"] for w in wins_8k_code] == ["code", "code"]

    # 3. `ood15/ood15_all.safetensors` + `ood15_manifest.json`
    ood_dir = tmp_path / "ood15"
    ood_dir.mkdir()
    ood_doms = ["astronomy_astrophysics", "patents_ip", "philosophy_ethics"]
    ood_ids = torch.randint(0, 256, (3, 32), dtype=torch.int32)
    ood_st = ood_dir / "ood15_all.safetensors"
    save_file({"input_ids": ood_ids}, str(ood_st))
    (ood_dir / "ood15_manifest.json").write_text(json.dumps({"combined_path": str(ood_st), "window_domains": ood_doms}))
    wins_ood = load_eval_windows(ood_st)
    assert [w["domain"] for w in wins_ood] == ood_doms

    # 4. `longctx_32k/longctx_32k_windows.safetensors` + `longctx_32k_manifest.json`
    lc_dir = tmp_path / "longctx_32k"
    lc_dir.mkdir()
    lc_ids = torch.randint(0, 256, (2, 64), dtype=torch.int32)
    lc_st = lc_dir / "longctx_32k_windows.safetensors"
    save_file({"input_ids": lc_ids}, str(lc_st))
    (lc_dir / "longctx_32k_manifest.json").write_text(
        json.dumps(
            {
                "path": str(lc_st),
                "windows": [
                    {"window_idx": 0, "target_depth": 0.25, "needle_token_start": 16},
                    {"window_idx": 1, "target_depth": 0.75, "needle_token_start": 48},
                ],
            }
        )
    )
    wins_lc = load_eval_windows(lc_st)
    assert len(wins_lc) == 2
    assert [w["domain"] for w in wins_lc] == ["longctx", "longctx"]
    assert wins_lc[1]["needle_token_start"] == 48

    # 5. Legacy `.pt` list-of-dicts still loads cleanly.
    legacy_pt = tmp_path / "legacy_eval.pt"
    torch.save(wins_2k, legacy_pt)
    wins_pt = load_eval_windows(legacy_pt)
    assert len(wins_pt) == 6 and [w["domain"] for w in wins_pt] == e11_doms


# ---------------------------------------------------------------------------
# 5. Fix Verification: FC2 PostFFN Sign Order, CUDA Viterbi Bit-Exact Parity,
#    and Full DS41-1214 Architecture (mHC + Engram + Compressor + Two-Level
#    Indexer + Chunked Sparse Attn + Compact EP Streaming + Layer-Outer Eval)
# ---------------------------------------------------------------------------

def test_fc2_rotation_matches_sm120_postffn_sign_order() -> None:
    """Verify `rotate_fc2_w2` matches SM120 PostFFN order (`H512^T(moe_sum) * down_svh`) to < 1e-5."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from kernels_sm120.npk2_epilogue_sidecar import postffn_sidecar_reference
    from run_8xh100_ptq import block_hadamard

    gen = torch.Generator(device="cpu").manual_seed(20261223)
    h_dim = 512
    i_loc = 128
    batch = 7

    w2 = torch.randn((h_dim, i_loc), generator=gen) * 0.2
    a = torch.randn((batch, i_loc), generator=gen)
    d_in = rademacher_vector(i_loc, 101, torch.device("cpu"))
    d_svh = rademacher_vector(h_dim, 202, torch.device("cpu"))

    w2_rot = rotate_fc2_w2(w2, d_in, d_svh, h_hidden=512)
    assert float((unrotate_fc2_w2(w2_rot, d_in, d_svh, h_hidden=512) - w2).abs().max().item()) < 1e-5

    # Exact forward serving order:
    # 1. a_rot = H_inter(a) * down_in_signs
    # 2. moe_sum = a_rot @ W2_rot^T
    # 3. PostFFN: H512^T(moe_sum) * down_svh (via kernels_sm120.npk2_epilogue_sidecar.postffn_sidecar_reference)
    a_rot = block_hadamard(a, 128) * d_in.unsqueeze(0)
    moe_sum = torch.nn.functional.linear(a_rot, w2_rot)

    zero_u = torch.zeros((h_dim, 16), dtype=torch.bfloat16)
    eye_v = torch.eye(h_dim, 16, dtype=torch.bfloat16)
    y_postffn = postffn_sidecar_reference(
        x_input=torch.zeros((batch, h_dim), dtype=torch.float32),
        moe_sum=moe_sum,
        u_bf16=zero_u,
        v_bf16=eye_v,
        down_svh=d_svh,
        apply_inverse_h512=True,
        out_dtype=torch.float32,
    )
    y_ref = torch.nn.functional.linear(a, w2)
    max_err = float((y_postffn - y_ref).abs().max().item())
    assert max_err < 1e-5, f"FC2 rotation vs SM120 PostFFN mismatch: max_err={max_err:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for compiled encoder.viterbi_npk2 test")
def test_cuda_viterbi_npk2_wired_bit_exact_decode_parity() -> None:
    """Verify compiled CUDA `viterbi_npk2` path in `encode_utcvq2_tiles` has 0.000000 decode parity across all 5 rates."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(98765)
    x_cpu = torch.randn((8, 256), generator=gen, dtype=torch.float32)
    d_cpu = torch.pow(10.0, torch.linspace(-1.5, 1.5, 256)).unsqueeze(0).expand(8, 256).contiguous()
    x_gpu = x_cpu.to(dev)
    d_gpu = d_cpu.to(dev)

    for rate in RATE_MENU:
        for arith in ("half2", "fp32"):
            packed_gpu, q_gpu = encode_utcvq2_tiles(
                x_gpu,
                rate,
                curvature=d_gpu,
                bit_mode=LOCKED_MODE,
                arithmetic=arith,
                halo_steps=48,
            )
            assert packed_gpu.shape == (8, rate.tile_bytes) and packed_gpu.dtype == torch.uint8
            # Compare CUDA kernel output `q_gpu` against both GPU and CPU `decode_utcvq2_tiles` -> exact 0.000000!
            q_dec_gpu = decode_utcvq2_tiles(packed_gpu, rate, bit_mode=LOCKED_MODE)
            q_dec_cpu = decode_utcvq2_tiles(packed_gpu.cpu(), rate, bit_mode=LOCKED_MODE)
            diff_gpu = float((q_gpu - q_dec_gpu).abs().max().item())
            diff_cpu = float((q_gpu.cpu() - q_dec_cpu).abs().max().item())
            assert diff_gpu == 0.0, f"{rate.name}/{arith}: CUDA decode diff {diff_gpu}"
            assert diff_cpu == 0.0, f"{rate.name}/{arith}: CPU decode diff {diff_cpu}"

    # Verify full matrix encode on CUDA uses GPU Viterbi + Gain Absorption Law cleanly.
    w_rot = (torch.randn((16, 128), generator=gen) * 0.25).to(dev)
    packed_m, s0_m, w_hat_m = encode_matrix_curvetq_llvq(
        w_rot, RATE_BY_NAME["r25"], bit_mode=LOCKED_MODE, arithmetic="half2"
    )
    raw_cpu = untile_matrix_n4_k64(decode_utcvq2_tiles_raw_e4m3(packed_m.cpu(), RATE_BY_NAME["r25"], bit_mode=LOCKED_MODE), 16, 128)
    assert torch.equal(w_hat_m.cpu(), raw_cpu * s0_m.cpu().float().unsqueeze(1))


def _build_full_arch_synthetic_ds41_checkpoint(
    ckpt_dir: Path,
    *,
    seed: int = 1214,
) -> Path:
    """Build a 4-layer full-architecture synthetic DS41-1214 checkpoint exercising every subsystem:
      - Layer 0: mHC + MLA sliding window (compress_ratio=0)
      - Layer 1: mHC + Engram (MXFP8 embed table + wkv + q/k weights) + MLA (compress_ratio=0)
      - Layer 2: mHC + Compressor (ratio=2, wgate) + Indexer (owns_k=True, candidate_source_layer=2) + MLA
      - Layer 3: mHC + Indexer (owns_k=False, uses_candidates=True) + shared compressed KV + MLA
    """
    from ds41_exact_forward import EngramLayout

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    n_layers = 4
    n_experts = 8
    hidden = 128
    moe_inter = 128
    top_k = 2
    vocab_size = 256
    hc_mult = 4
    n_heads = 4
    head_dim = 64
    rope_head_dim = 16
    q_lora_rank = 64
    o_groups = 2
    o_lora_rank = 64
    window_size = 8
    compress_ratios = [0, 0, 2, 2]
    kv_source_layers = [2]
    index_source_layers = [2, 3]
    index_n_heads = 4
    index_head_dim = 32
    index_topk = 8
    candidate_source_layer = 2
    candidate_topk_blocks = 4
    candidate_block_size = 4
    engram_layer_ids = [1]
    engram_max_ngram_size = 3
    engram_vocab_size = 64
    engram_n_heads = 2
    engram_head_dim = 32
    engram_pad_id = 2

    # Compute exact prime table size for layer 1 Engram table.
    from ds41_exact_forward import find_next_prime

    seen_p: set[int] = set()
    p_sum = 0
    for _ in range(engram_max_ngram_size - 1):
        cur = engram_vocab_size - 1
        for _ in range(engram_n_heads):
            cur = find_next_prime(cur, seen_p)
            seen_p.add(cur)
            p_sum += cur
    engram_num_embeddings = [p_sum]
    n_hash_cols = (engram_max_ngram_size - 1) * engram_n_heads

    weight_map: dict[str, str] = {}
    top_tensors = {
        "embed.weight": (torch.randn((vocab_size, hidden), generator=gen) * 0.25).to(torch.bfloat16),
        "norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "head.weight": (torch.randn((vocab_size, hidden), generator=gen) * 0.15).to(torch.bfloat16),
    }
    top_shard = "model-00001-of-00005.safetensors"
    save_file(top_tensors, str(ckpt_dir / top_shard))
    for k in top_tensors:
        weight_map[k] = top_shard

    def _add_mxfp8(dst: dict[str, torch.Tensor], base: str, shape: tuple[int, int], scale: float = 0.08) -> None:
        wf = torch.randn(shape, generator=gen) * scale
        q8, s8, _ = quantize_mxfp8_reference(wf, block_shape=(32, 32))
        dst[f"{base}.weight"] = q8
        dst[f"{base}.scale"] = s8

    mix_hc = (2 + hc_mult) * hc_mult
    for lid in range(n_layers):
        lt: dict[str, torch.Tensor] = {
            f"layers.{lid}.attn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
            f"layers.{lid}.ffn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
            f"layers.{lid}.attn.q_norm.weight": torch.ones((q_lora_rank,), dtype=torch.bfloat16),
            f"layers.{lid}.attn.kv_norm.weight": torch.ones((head_dim,), dtype=torch.bfloat16),
            f"layers.{lid}.attn.attn_sink": torch.zeros((n_heads,), dtype=torch.float32),
            f"layers.{lid}.hc_attn_fn": torch.randn((mix_hc, hc_mult * hidden), generator=gen, dtype=torch.float32) * 0.02,
            f"layers.{lid}.hc_attn_base": torch.zeros((mix_hc,), dtype=torch.float32),
            f"layers.{lid}.hc_attn_scale": torch.full((3,), 0.1, dtype=torch.float32),
            f"layers.{lid}.hc_ffn_fn": torch.randn((mix_hc, hc_mult * hidden), generator=gen, dtype=torch.float32) * 0.02,
            f"layers.{lid}.hc_ffn_base": torch.zeros((mix_hc,), dtype=torch.float32),
            f"layers.{lid}.hc_ffn_scale": torch.full((3,), 0.1, dtype=torch.float32),
            f"layers.{lid}.ffn.gate.weight": (torch.randn((n_experts, hidden), generator=gen) * 0.1).to(torch.bfloat16),
            f"layers.{lid}.ffn.gate.bias": torch.zeros((n_experts,), dtype=torch.float32),
        }
        _add_mxfp8(lt, f"layers.{lid}.attn.wq_a", (q_lora_rank, hidden))
        _add_mxfp8(lt, f"layers.{lid}.attn.wq_b", (n_heads * head_dim, q_lora_rank))
        _add_mxfp8(lt, f"layers.{lid}.attn.wkv", (head_dim, hidden))
        _add_mxfp8(lt, f"layers.{lid}.attn.wo_a", (o_groups * o_lora_rank, (n_heads * head_dim) // o_groups))
        _add_mxfp8(lt, f"layers.{lid}.attn.wo_b", (hidden, o_groups * o_lora_rank))
        _add_mxfp8(lt, f"layers.{lid}.ffn.shared_experts.w1", (moe_inter, hidden))
        _add_mxfp8(lt, f"layers.{lid}.ffn.shared_experts.w3", (moe_inter, hidden))
        _add_mxfp8(lt, f"layers.{lid}.ffn.shared_experts.w2", (hidden, moe_inter))

        if lid in kv_source_layers:
            lt[f"layers.{lid}.attn.compressor.norm.weight"] = torch.ones((head_dim,), dtype=torch.bfloat16)
            lt[f"layers.{lid}.attn.compressor.wkv.weight"] = torch.randn((head_dim, hidden), generator=gen) * 0.08
            if compress_ratios[lid] > 1:
                lt[f"layers.{lid}.attn.compressor.wgate.weight"] = torch.randn((head_dim, hidden), generator=gen) * 0.08
            lt[f"layers.{lid}.attn.indexer.wk.weight"] = (torch.randn((index_head_dim, head_dim), generator=gen) * 0.08).to(torch.bfloat16)
            lt[f"layers.{lid}.attn.indexer.k_norm.weight"] = torch.ones((index_head_dim,), dtype=torch.bfloat16)

        if lid in index_source_layers:
            _add_mxfp8(lt, f"layers.{lid}.attn.indexer.wq_b", (index_n_heads * index_head_dim, q_lora_rank))
            lt[f"layers.{lid}.attn.indexer.weights_proj.weight"] = (
                torch.randn((index_n_heads, hidden), generator=gen) * 0.08
            ).to(torch.bfloat16)

        if lid in engram_layer_ids:
            # MXFP8 1x32 Engram table + MXFP8 32x32 wkv + q/k weights.
            emb_w_f32 = torch.randn((p_sum, engram_head_dim), generator=gen) * 0.1
            q_e, s_e, _ = quantize_mxfp8_reference(emb_w_f32, block_shape=(1, 32))
            lt[f"layers.{lid}.engram.embed.weight"] = q_e
            lt[f"layers.{lid}.engram.embed.scale"] = s_e
            _add_mxfp8(lt, f"layers.{lid}.engram.wkv", ((hc_mult + 1) * hidden, n_hash_cols * engram_head_dim))
            lt[f"layers.{lid}.engram.q_weight"] = torch.ones((hc_mult, hidden), dtype=torch.bfloat16)
            lt[f"layers.{lid}.engram.k_weight"] = torch.ones((hc_mult, hidden), dtype=torch.bfloat16)

        for e in range(n_experts):
            for pname, shape in (("w1", (moe_inter, hidden)), ("w3", (moe_inter, hidden)), ("w2", (hidden, moe_inter))):
                wf = torch.randn(shape, generator=gen) * (0.08 * (1.0 + 0.3 * (e == 0)))
                w4, s4, _ = quantize_mxfp4_reference(wf, block_size=32, pack_dtype=torch.int8)
                lt[f"layers.{lid}.ffn.experts.{e}.{pname}.weight"] = w4
                lt[f"layers.{lid}.ffn.experts.{e}.{pname}.scale"] = s4

        sh = f"model-{lid + 2:05d}-of-00005.safetensors"
        save_file(lt, str(ckpt_dir / sh))
        for k in lt:
            weight_map[k] = sh

    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2))
    cfg = {
        "vocab_size": vocab_size,
        "dim": hidden,
        "moe_inter_dim": moe_inter,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_routed_experts": n_experts,
        "n_shared_experts": 1,
        "n_activated_experts": top_k,
        "score_func": "sqrtsoftplus",
        "route_scale": 1.5,
        "swiglu_limit": 10.0,
        "q_lora_rank": q_lora_rank,
        "head_dim": head_dim,
        "rope_head_dim": rope_head_dim,
        "norm_eps": 1e-20,
        "o_groups": o_groups,
        "o_lora_rank": o_lora_rank,
        "window_size": window_size,
        "compress_ratios": compress_ratios,
        "kv_source_layers": kv_source_layers,
        "index_source_layers": index_source_layers,
        "original_seq_len": 128,
        "rope_theta": 10000,
        "compress_rope_theta": 160000,
        "rope_factor": 4,
        "beta_fast": 32,
        "beta_slow": 1,
        "index_n_heads": index_n_heads,
        "index_head_dim": index_head_dim,
        "index_topk": index_topk,
        "candidate_source_layer": candidate_source_layer,
        "candidate_topk_blocks": candidate_topk_blocks,
        "candidate_block_size": candidate_block_size,
        "hc_mult": hc_mult,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": engram_layer_ids,
        "engram_num_embeddings": engram_num_embeddings,
        "engram_max_ngram_size": engram_max_ngram_size,
        "engram_vocab_size": engram_vocab_size,
        "engram_n_heads": engram_n_heads,
        "engram_head_dim": engram_head_dim,
        "engram_pad_id": engram_pad_id,
        "engram_compressed_vocab_size": vocab_size,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    return ckpt_dir


def test_full_ds41_exact_forward_primitives_and_compact_streaming_e2e(tmp_path: Path) -> None:
    """Verify mHC/Sinkhorn, chunked sparse_attn vs dense reference, Engram, compact Stage 0/2 streaming, and layer-outer zero-floor KLD == 0.0."""
    from ds41_exact_forward import hc_post, hc_split_sinkhorn_torch, sparse_attn_chunked
    from eval_kld_zerofloor import evaluate_matched_suite_streaming

    # 1. Exact mHC Sinkhorn doubly-stochastic check + hc_post vs literal model.py:967 formula.
    gen = torch.Generator(device="cpu").manual_seed(17)
    mixes = torch.randn((2, 6, 24), generator=gen)
    sc = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float32)
    base = torch.randn((24,), generator=gen) * 0.1
    pre, post, comb = hc_split_sinkhorn_torch(mixes, sc, base, hc_mult=4, sinkhorn_iters=20, eps=1e-6)
    assert torch.allclose(comb.sum(dim=-1), torch.ones_like(comb.sum(dim=-1)), atol=1e-4)
    assert torch.allclose(comb.sum(dim=-2), torch.ones_like(comb.sum(dim=-2)), atol=1e-4)

    x_sub = torch.randn((2, 6, 32), generator=gen)
    res_hc = torch.randn((2, 6, 4, 32), generator=gen)
    y_fast = hc_post(x_sub, res_hc, post, comb)
    y_literal = (post.unsqueeze(-1) * x_sub.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * res_hc.unsqueeze(-2), dim=2)).type_as(x_sub)
    assert float((y_fast - y_literal).abs().max().item()) < 1e-5

    # 2. Chunked online-softmax sparse_attn vs explicit single-shot FP32 reference with attn_sink and -1 masks.
    b, s, h, d, k_tot = 2, 20, 4, 32, 12
    q_t = torch.randn((b, s, h, d), generator=gen)
    kv_t = torch.randn((b, 28, d), generator=gen)
    sink_t = torch.randn((h,), generator=gen) * 0.5
    idx_t = torch.randint(-1, 28, (b, s, k_tot), generator=gen, dtype=torch.int32)
    idx_t[0, 0, :] = -1  # all-masked row must produce exact zeros, never NaN!
    o_chunked = sparse_attn_chunked(q_t, kv_t, sink_t, idx_t, d**-0.5, q_chunk=5, k_chunk=4)
    assert torch.isfinite(o_chunked).all()
    assert float(o_chunked[0, 0].abs().max().item()) == 0.0

    # Explicit reference on non-empty rows.
    for bi in range(b):
        for qi in range(s):
            valid_i = idx_t[bi, qi]
            mask = valid_i != -1
            if not bool(mask.any()):
                continue
            kv_sel = kv_t[bi, valid_i[mask].long()]  # [k_v, d]
            logits = (q_t[bi, qi] @ kv_sel.t()) * (d**-0.5)  # [h, k_v]
            logits_plus_sink = torch.cat((logits, sink_t.unsqueeze(-1)), dim=-1)
            probs = torch.softmax(logits_plus_sink, dim=-1)[:, :-1]
            o_ref = probs @ kv_sel
            assert float((o_chunked[bi, qi] - o_ref).abs().max().item()) < 1e-5

    # 3. Full-architecture 4-layer synthetic DS41 checkpoint (mHC + Engram + Compressor ratio 2 + 2-level Indexer).
    ckpt_dir = _build_full_arch_synthetic_ds41_checkpoint(tmp_path / "ds41_full_arch")
    loader = DS41ShardLoader(ckpt_dir)
    assert loader.schema.has_full_ds41_arch is True
    assert loader.schema.engram_layers == (1,)
    assert loader.schema.kv_source_layers == (2,)
    assert loader.schema.index_source_layers == (2, 3)
    assert loader.schema.candidate_source_layer == 2

    out_dir = tmp_path / "ptq_full_compact"
    pcal_ids = torch.randint(0, 256, (8, 32), generator=gen, dtype=torch.int32)
    pcal_doms = ["chat", "code", "math", "pretrain", "legal", "science", "swe", "agentic"]

    # Stage 0 with compact_stage0=True (no H_in/H_down saved to disk!) and integer input_ids.
    s0_sum = stage0_capture_calibration(
        loader,
        pcal_ids,
        out_dir,
        calib_domains=pcal_doms,
        layer_ids=[0, 1, 2, 3],
        device="cpu",
        chunk_windows=2,
        compact_stage0=True,
    )
    assert s0_sum["compact_stage0"] is True
    cal0 = torch.load(out_dir / "stage0_cal" / "cal_layer_000.pt", map_location="cpu", weights_only=False)
    assert cal0["compact"] is True and "H_in" not in cal0 and "kl_weights" in cal0

    # Stage 1 + Stage 2 streaming path (recomputes local Hessians on the fly) + resume.
    alloc_doc = stage1_allocate_rates(
        out_dir / "stage0_cal",
        out_dir / "allocation_v3.json",
        layer_ids=[0, 1, 2, 3],
        hidden_size=128,
        moe_inter=128,
        target_bpw=2.445,
        tp_size=2,
        s0_overhead_bpw=0.006713,
        bit_mode=LOCKED_MODE,
    )
    dev_ptq = "cuda:0" if torch.cuda.is_available() else "cpu"
    beam_opt = None if torch.cuda.is_available() else 16
    man = stage2_encode_distributed(
        loader,
        alloc_doc,
        out_dir,
        lock_path=DEFAULT_LOCK_PATH,
        stage0_dir=out_dir / "stage0_cal",
        calib_inputs=pcal_ids,
        calib_domains=pcal_doms,
        chunk_windows=2,
        layer_ids=[0, 1, 2, 3],
        device=dev_ptq,
        tp_size=2,
        sidecar_rank=16,
        bit_mode=LOCKED_MODE,
        arithmetic="half2",
        beam_width=beam_opt,
        resume=False,
    )
    assert man["n_layers"] == 4

    # 4. Layer-outer streaming Zero-Floor KLD identity check (KLD == 0.000000 + finite teacher_mean_ppl + DSA recall == 1.0).
    eval_wins = [
        {"input_ids": torch.randint(0, 256, (33,), generator=gen, dtype=torch.long), "domain": dom}
        for dom in ("chat", "code", "math")
    ]
    zf_sum, _ = evaluate_matched_suite_streaming(
        ckpt_dir,
        eval_wins,
        v3_dir=None,
        layer_ids=[0, 1, 2, 3],
        device=dev_ptq,
        tp_size=2,
        suite_name="full_arch_zerofloor",
        expected_domains=None,
        pos_split=16,
        collect_dsa_topk=8,
        run_shift_canary=False,
        bootstrap_resamples=200,
    )
    assert zf_sum["equal_domain_mean_kld"] == 0.0
    assert zf_sum["unweighted_window_mean_kld"] == 0.0
    assert zf_sum["top1_agreement_pct"] == 100.0
    assert math.isfinite(zf_sum["teacher_mean_ppl"]) and zf_sum["teacher_mean_ppl"] > 0.0
    assert zf_sum["secondary_diagnostics"]["dsa_indexer_recall_all"] == 1.0
    assert zf_sum["secondary_diagnostics"]["router_top6_mean_jaccard"] == 1.0
    assert zf_sum["checks"]["r0_repeat_passed"]

    # 5. Layer-outer streaming Quantized Student vs Native Teacher across all 4 full-architecture layers.
    st_sum, _ = evaluate_matched_suite_streaming(
        ckpt_dir,
        eval_wins,
        v3_dir=out_dir,
        layer_ids=[0, 1, 2, 3],
        device=dev_ptq,
        tp_size=2,
        suite_name="full_arch_student",
        expected_domains=None,
        pos_split=16,
        collect_dsa_topk=8,
        run_shift_canary=False,
        bootstrap_resamples=200,
    )
    assert math.isfinite(st_sum["equal_domain_mean_kld"]) and st_sum["equal_domain_mean_kld"] >= 0.0
    assert math.isfinite(st_sum["teacher_mean_ppl"]) and st_sum["teacher_mean_ppl"] > 0.0
    assert 0.0 <= st_sum["secondary_diagnostics"]["dsa_indexer_recall_all"] <= 1.0
    assert st_sum["checks"]["r0_repeat_passed"]


# ---------------------------------------------------------------------------
# 6. Exact Block-64 GPTQ, Analytical sens_3m Invariance, Stage 0.5 Fisher KLD,
#    and Rank-0 Engram Broadcast Parity
# ---------------------------------------------------------------------------

def test_block64_gptq_beats_no_hessian_and_coupled_full_rank() -> None:
    """Verify Exact Block-64 GPTQ beats no-Hessian by > 4 dB H-SQNR and blends full-rank Coupled W2 Hessian."""
    from run_8xh100_ptq import (
        _encode_single_expert_tp,
        _solve_coupled_w2_target,
        compute_block_gptq_factors,
    )

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    beam_opt = None if dev.type == "cuda" else 16
    gen = torch.Generator(device="cpu").manual_seed(4242)

    n_rows, k_cols = 32, 512
    # Construct strongly correlated LLM-like activation Hessian across 8 K64 blocks (64 dominant modes + decay).
    q_orth, _ = torch.linalg.qr(torch.randn((k_cols, k_cols), generator=gen, dtype=torch.float32))
    eigs = torch.cat((torch.logspace(2.0, 0.5, steps=64), torch.logspace(0.0, -3.0, steps=k_cols - 64)))
    h_mat = (q_orth * eigs.unsqueeze(0)) @ q_orth.t()
    h_mat = (0.5 * (h_mat + h_mat.t())).to(dev)
    w_rot = (torch.randn((n_rows, k_cols), generator=gen, dtype=torch.float32) * 0.25).to(dev)

    rate = RATE_BY_NAME["r25"]
    p_gptq, s0_gptq, w_hat_gptq = encode_matrix_curvetq_llvq(
        w_rot,
        rate,
        hessian_rot=h_mat,
        damp_frac=0.05,
        bit_mode=LOCKED_MODE,
        arithmetic="half2",
        beam_width=beam_opt,
        spherical_retraction=False,
    )
    # Precomputed GPTQ factors must reproduce bit-identical results.
    factors = compute_block_gptq_factors(h_mat, block_k=64, damp_frac=0.05)
    p_pre, s0_pre, w_hat_pre = encode_matrix_curvetq_llvq(
        w_rot,
        rate,
        hessian_rot=h_mat,
        gptq_factors=factors,
        damp_frac=0.05,
        bit_mode=LOCKED_MODE,
        arithmetic="half2",
        beam_width=beam_opt,
        spherical_retraction=False,
    )
    assert torch.equal(p_gptq, p_pre) and torch.equal(s0_gptq, s0_pre) and torch.equal(w_hat_gptq, w_hat_pre)

    _, _, w_hat_noh = encode_matrix_curvetq_llvq(
        w_rot,
        rate,
        hessian_rot=None,
        bit_mode=LOCKED_MODE,
        arithmetic="half2",
        beam_width=beam_opt,
        spherical_retraction=False,
    )

    def _w_sqnr(ref: torch.Tensor, hat: torch.Tensor) -> float:
        return 10.0 * math.log10(
            float(ref.square().mean().item()) / max(float((ref - hat).square().mean().item()), 1e-12)
        )

    def _h_sqnr(ref: torch.Tensor, hat: torch.Tensor, hm: torch.Tensor) -> float:
        diff = ref - hat
        sig = float(((ref @ hm) * ref).sum().item())
        err = max(float(((diff @ hm) * diff).sum().item()), 1e-12)
        return 10.0 * math.log10(sig / err)

    w_sqnr_gptq = _w_sqnr(w_rot, w_hat_gptq)
    h_sqnr_gptq = _h_sqnr(w_rot, w_hat_gptq, h_mat)
    h_sqnr_noh = _h_sqnr(w_rot, w_hat_noh, h_mat)
    assert w_sqnr_gptq > 10.0, f"Unexpectedly low GPTQ w_sqnr: {w_sqnr_gptq:.2f} dB"
    assert (h_sqnr_gptq - h_sqnr_noh) > 4.0, (
        f"Exact Block-64 GPTQ must beat no-Hessian by > 4 dB H-SQNR "
        f"(got gptq={h_sqnr_gptq:.2f} dB vs no_hess={h_sqnr_noh:.2f} dB, delta={h_sqnr_gptq - h_sqnr_noh:.2f} dB)"
    )

    # Verify Coupled W2 full-rank Hessian blending when n_tr < I_local and h_sqnr_* telemetry in _encode_single_expert_tp.
    h_dim, i_loc = 128, 128
    w1 = (torch.randn((i_loc, h_dim), generator=gen) * 0.1).to(dev)
    w3 = (torch.randn((i_loc, h_dim), generator=gen) * 0.1).to(dev)
    w2 = (torch.randn((h_dim, i_loc), generator=gen) * 0.1).to(dev)
    x_snap = (torch.randn((24, h_dim), generator=gen)).to(torch.float16)  # n_tr ~ 20 < I_local = 128!
    doms_snap = ["code" if idx % 2 == 0 else "chat" for idx in range(24)]
    h_down_full = torch.eye(i_loc, device=dev, dtype=torch.float32) * 0.5
    w2_cpl_id, h_down_cpl, _, _ = _solve_coupled_w2_target(
        w1, w3, w2, w1, w3, x_snap, doms_snap, h_down_full=h_down_full, seed=7
    )
    # Zero quantization residual on gate/up must keep w2_cpl strictly equal to w2_ref (never shrink toward zero!).
    assert float((w2_cpl_id - w2).abs().max().item()) < 1e-6
    min_eig = float(torch.linalg.eigvalsh(0.5 * (h_down_cpl + h_down_cpl.t())).min().item())
    assert min_eig > 0.0, f"Blended Coupled W2 Hessian must be strictly full-rank (min_eig={min_eig:.3e})"

    h_in_e = torch.eye(h_dim, device=dev, dtype=torch.float32)
    suh = rademacher_vector(h_dim, 11, dev)
    d_svh = rademacher_vector(h_dim, 12, dev)
    rec = _encode_single_expert_tp(
        0,
        0,
        0,
        w1,
        w3,
        w2,
        (2, 2, 2),
        suh,
        d_svh,
        h_in_e,
        h_down_full,
        {"x0": x_snap, "domains": doms_snap},
        swiglu_limit=10.0,
        bit_mode=LOCKED_MODE,
        arithmetic="half2",
        beam_width=beam_opt,
    )
    for k in ("sqnr_gate", "sqnr_up", "sqnr_down", "h_sqnr_gate", "h_sqnr_up", "h_sqnr_down"):
        assert k in rec and math.isfinite(float(rec[k]))


def test_sens_3m_exact_unit_invariance_no_hi_bias(tmp_path: Path) -> None:
    """Verify analytical `sens_3m` matches Monte Carlo `E[||dy_moe||^2] / sigma^2` with zero H/I bias (H=256, I=128)."""
    import torch.nn.functional as F
    from ds41_1214_loader import apply_swiglu_cap, compute_ds41_router

    # Deliberately choose H = 256 != I = 128 (H/I = 2.0) to expose any H/I scaling bias between gate/up and down.
    ckpt = _build_synthetic_ds41_checkpoint(
        tmp_path / "ds41_hi_bias", n_layers=1, n_experts=4, hidden=256, moe_inter=128, top_k=2, seed=909
    )
    loader = DS41ShardLoader(ckpt)
    gen = torch.Generator(device="cpu").manual_seed(919)
    calib_acts = torch.randn((4, 16, 256), generator=gen, dtype=torch.float32) * 0.6

    out_dir = tmp_path / "stage0_hi_check"
    stage0_capture_calibration(
        loader,
        calib_acts,
        out_dir,
        calib_domains=["code", "math", "chat", "pretrain"],
        layer_ids=[0],
        device="cpu",
        chunk_windows=2,
        compact_stage0=False,
    )
    cal0 = torch.load(out_dir / "stage0_cal" / "cal_layer_000.pt", map_location="cpu", weights_only=False)
    assert "moe_y_norm2_mean" in cal0 and float(cal0["moe_y_norm2_mean"]) > 0.0
    assert "moe_y_norm2_mean" in cal0["meta"] and float(cal0["meta"]["moe_y_norm2_mean"]) > 0.0

    sens_3m = cal0["sens_3m"].numpy()  # [4, 3]
    kl_w = cal0["kl_weights"].float()  # [64]
    route_counts = cal0["route_counts"].numpy()

    # Exact Monte Carlo verification of kl_weights-weighted E[||dy_moe||^2] / sigma^2 per (expert, matrix).
    dense_w = loader.load_layer_full_dense(0, device="cpu", out_dtype=torch.float32)
    experts = loader.load_layer_routed_experts(0, device="cpu", out_dtype=torch.float32)
    x_flat = calib_acts.reshape(-1, 256)
    if "ffn_norm" in dense_w:
        xf = x_flat.float()
        x_ffn = dense_w["ffn_norm"].float() * (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + loader.schema.norm_eps))
    else:
        x_ffn = x_flat.float()

    r_w, r_i = compute_ds41_router(
        x_ffn,
        dense_w["router.weight"],
        dense_w.get("router.bias"),
        top_k=loader.schema.top_k,
        route_scale=loader.schema.route_scale,
        scoring_func=loader.schema.scoring_func,
    )

    sigma = 1e-3
    n_trials = 64
    mc_gen = torch.Generator(device="cpu").manual_seed(314159)
    checked = 0
    for e in range(4):
        if route_counts[e] < 4:
            continue
        t_pos, k_pos = torch.where(r_i == e)
        xe = x_ffn[t_pos]
        we = r_w[t_pos, k_pos].unsqueeze(-1)
        ke = kl_w[t_pos]
        wg, wu, wd = experts[e]["gate"], experts[e]["up"], experts[e]["down"]
        y_base = F.linear(apply_swiglu_cap(F.linear(xe, wg), F.linear(xe, wu), swiglu_limit=loader.schema.swiglu_limit) * we, wd)

        wg_row_rms = wg.square().mean(dim=1, keepdim=True).sqrt()
        wu_row_rms = wu.square().mean(dim=1, keepdim=True).sqrt()
        wd_row_rms = wd.square().mean(dim=1, keepdim=True).sqrt()

        for m_idx, m_name in enumerate(("gate", "up", "down")):
            acc = 0.0
            for _ in range(n_trials):
                if m_name == "gate":
                    dw = torch.randn(wg.shape, generator=mc_gen) * (sigma * wg_row_rms)
                    y_p = F.linear(apply_swiglu_cap(F.linear(xe, wg + dw), F.linear(xe, wu), swiglu_limit=loader.schema.swiglu_limit) * we, wd)
                elif m_name == "up":
                    dw = torch.randn(wu.shape, generator=mc_gen) * (sigma * wu_row_rms)
                    y_p = F.linear(apply_swiglu_cap(F.linear(xe, wg), F.linear(xe, wu + dw), swiglu_limit=loader.schema.swiglu_limit) * we, wd)
                else:
                    dw = torch.randn(wd.shape, generator=mc_gen) * (sigma * wd_row_rms)
                    y_p = F.linear(apply_swiglu_cap(F.linear(xe, wg), F.linear(xe, wu), swiglu_limit=loader.schema.swiglu_limit) * we, wd + dw)
                dy2 = (y_p - y_base).square().sum(dim=-1)
                acc += float((ke * dy2).sum().item()) / (sigma * sigma)
            mc_val = acc / float(n_trials)
            ratio = float(sens_3m[e, m_idx]) / max(mc_val, 1e-12)
            assert 0.80 <= ratio <= 1.25, (
                f"sens_3m scaling mismatch for expert={e} matrix={m_name}: "
                f"analytical={sens_3m[e, m_idx]:.4e} vs mc={mc_val:.4e} (ratio={ratio:.3f})"
            )
            checked += 1
    assert checked >= 6


def test_stage05_layer_fisher_kld_and_stage1_mckp_scaling(tmp_path: Path) -> None:
    """Verify Stage 0.5 antithetic Fisher KLD produces positive finite gains and scales Stage 1 MCKP rates."""
    from run_8xh100_ptq import stage0_measure_layer_fisher_kld

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpt_dir = _build_full_arch_synthetic_ds41_checkpoint(tmp_path / "ds41_fisher_ckpt", seed=2027)
    loader = DS41ShardLoader(ckpt_dir)

    gen = torch.Generator(device="cpu").manual_seed(808)
    pcal_ids = torch.randint(0, 256, (6, 24), generator=gen, dtype=torch.int32)
    out_dir = tmp_path / "fisher_run"

    fdoc = stage0_measure_layer_fisher_kld(
        loader,
        pcal_ids,
        out_dir,
        layer_ids=[0, 1, 2, 3],
        device=dev,
        sens_windows=2,
        noise_rel_std=0.05,
        probe_batch_size=4,
        resume=False,
    )
    fisher_file = out_dir / "stage0_cal" / "layer_fisher_kld.json"
    assert fisher_file.is_file()
    assert fdoc["fallback_unit_gain"] is False
    assert len(fdoc["kl_per_window"]) == 4 and all(len(row) == 2 for row in fdoc["kl_per_window"])
    for lid in range(4):
        entry = fdoc["layers"][str(lid)]
        assert math.isfinite(entry["kl_pos"]) and entry["kl_pos"] > 0.0
        assert math.isfinite(entry["kl_neg"]) and entry["kl_neg"] > 0.0
        assert math.isfinite(entry["kl_antithetic"]) and entry["kl_antithetic"] > 0.0
        assert math.isfinite(entry["mean_eps_norm2"]) and entry["mean_eps_norm2"] > 0.0
        assert math.isfinite(entry["fisher_gain"]) and entry["fisher_gain"] > 0.0
        assert entry["jackknife_se_log_fisher_gain"] is not None
        assert math.isfinite(entry["jackknife_se_log_fisher_gain"]) and entry["jackknife_se_log_fisher_gain"] >= 0.0
        assert len(entry["kl_antithetic_per_window"]) == 2 and len(entry["eps_norm2_per_window"]) == 2

    # Verify Empirical-Bayes severity shrinkage preserves frequency weighting (does NOT inflate rare or deflate hot experts).
    from run_8xh100_ptq import _empirical_bayes_shrink

    counts_eb = np.array([[5000, 10, 0]], dtype=np.int64)
    # Identical per-activation severity (1.0) on hot (5000) and rare (10) experts -> exact 500x ratio preserved!
    raw_eb = np.array([[[5000.0, 5000.0, 5000.0], [10.0, 10.0, 10.0], [0.0, 0.0, 0.0]]], dtype=np.float64)
    shrunk_eb = _empirical_bayes_shrink(raw_eb, counts_eb, kappa=256.0)
    assert math.isclose(float(shrunk_eb[0, 0, 0]), 5000.0, rel_tol=1e-6)
    assert math.isclose(float(shrunk_eb[0, 1, 0]), 10.0, rel_tol=1e-6)
    assert float(shrunk_eb[0, 2, 0]) < 1e-4  # zero-count expert stays tiny floor, never inflated!

    # Resume path must return exact cached document without recomputing.
    fdoc_cached = stage0_measure_layer_fisher_kld(
        loader,
        pcal_ids,
        out_dir,
        layer_ids=[0, 1, 2, 3],
        device=dev,
        sens_windows=2,
        noise_rel_std=0.05,
        resume=True,
    )
    assert fdoc_cached["layers"] == fdoc["layers"]

    # Stage 1 MCKP scaling check: identical raw sens_3m on layers 0 & 1, but Layer 1 has 10x higher fisher_gain.
    s1_cal_dir = tmp_path / "stage1_fisher_scale_cal"
    s1_cal_dir.mkdir(parents=True)
    rng = np.random.default_rng(77)
    raw_sens = rng.uniform(0.5, 2.0, size=(16, 3)).astype(np.float64)
    raw_cnts = np.full((16,), 500, dtype=np.int64)
    split_sens = np.repeat((raw_sens / 5.0)[None, :, :], 5, axis=0)
    split_cnts = np.full((5, 16), 100, dtype=np.int64)
    for lid in (0, 1):
        torch.save(
            {
                "layer": lid,
                "sens_3m": torch.from_numpy(raw_sens.copy()),
                "route_counts": torch.from_numpy(raw_cnts.copy()),
                "sens_splits": torch.from_numpy(split_sens.copy()),
                "counts_splits": torch.from_numpy(split_cnts.copy()),
                "meta": {"layer": lid, "n_tokens": 1000},
            },
            s1_cal_dir / f"cal_layer_{lid:03d}.pt",
        )
    (s1_cal_dir / "layer_fisher_kld.json").write_text(
        json.dumps(
            {
                "schema": "trellismx.v2.layer-fisher-kld.v1",
                "fallback_unit_gain": False,
                "layers": {
                    "0": {"layer": 0, "kl_antithetic": 0.001, "mean_eps_norm2": 0.001, "fisher_gain": 1.0},
                    "1": {"layer": 1, "kl_antithetic": 0.010, "mean_eps_norm2": 0.001, "fisher_gain": 10.0},
                },
            },
            indent=2,
        )
    )
    alloc_doc = stage1_allocate_rates(
        s1_cal_dir,
        tmp_path / "alloc_fisher_scaled.json",
        layer_ids=[0, 1],
        hidden_size=128,
        moe_inter=128,
        target_bpw=2.445,
        tp_size=2,
        s0_overhead_bpw=0.006713,
        bit_mode=LOCKED_MODE,
    )
    assert alloc_doc["layer_fisher_kld_used"] is True
    assert alloc_doc["predicted_total_kld_nats"] is not None and alloc_doc["predicted_total_kld_nats"] > 0.0
    bpw_l0 = float(alloc_doc["layer_summary"][0]["payload_bpw"])
    bpw_l1 = float(alloc_doc["layer_summary"][1]["payload_bpw"])
    assert alloc_doc["layer_summary"][0]["fisher_gain"] == 1.0
    assert alloc_doc["layer_summary"][1]["fisher_gain"] == 10.0
    assert bpw_l1 > bpw_l0 + 0.15, f"Layer with 10x higher fisher_gain must get higher bpw: l0={bpw_l0}, l1={bpw_l1}"


def _engram_ep_worker(rank: int, world_size: int, ckpt_dir_str: str, port: int) -> None:
    import os
    import torch.distributed as dist
    from ds41_exact_forward import DS41NgramHasher, EngramLayout, apply_engram_layer

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        loader = DS41ShardLoader(ckpt_dir_str)
        schema = loader.schema
        dense_w = loader.load_layer_full_dense(1, device="cpu", out_dtype=torch.float32)
        gen = torch.Generator(device="cpu").manual_seed(555)
        ids = torch.randint(0, 256, (2, 16), generator=gen, dtype=torch.long)
        h_in = torch.randn((2, 16, schema.hc_mult, schema.hidden_size), generator=gen, dtype=torch.float32)

        layout = EngramLayout.from_schema(schema)
        assert layout is not None
        hasher = DS41NgramHasher(loader.ckpt_dir, schema, layout)
        hash_l1 = hasher.compute_hashes(ids)[:, :, 0, :]

        # Single-rank reference.
        y_ref = apply_engram_layer(h_in, hash_l1, loader, 1, dense_w, norm_eps=schema.norm_eps, ep_group=None)

        # On Rank 1, forbid calling `lookup_engram_embed_cpu` to prove only Rank 0 reads the Engram shard.
        if rank != 0:
            def _forbid(*args: Any, **kwargs: Any) -> Any:
                raise AssertionError("Non-zero EP rank must not call lookup_engram_embed_cpu!")
            loader.lookup_engram_embed_cpu = _forbid  # type: ignore[method-assign]

        y_ep = apply_engram_layer(
            h_in, hash_l1, loader, 1, dense_w, norm_eps=schema.norm_eps, ep_group=dist.group.WORLD
        )
        assert torch.equal(y_ep, y_ref), f"Rank {rank}: EP broadcast Engram output != single-rank reference"
    finally:
        dist.destroy_process_group()


def test_apply_engram_layer_ep_group_rank0_broadcast_bit_exact(tmp_path: Path) -> None:
    """Verify `apply_engram_layer(..., ep_group=...)` reads mmap only on Rank 0 and matches single-rank bit-for-bit."""
    import socket
    import torch.multiprocessing as mp

    ckpt_dir = _build_full_arch_synthetic_ds41_checkpoint(tmp_path / "ds41_engram_ep", seed=3031)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = int(s.getsockname()[1])

    mp.spawn(_engram_ep_worker, args=(2, str(ckpt_dir), free_port), nprocs=2, join=True)


def test_sink_outlier_winsorization_and_routed_r25_fisher_closure(tmp_path: Path) -> None:
    """Verify 6x median winsorization blocks 1e6x sink-token hijacking and routed-weight r25 KLD satisfies exact closure."""
    from run_8xh100_ptq import _empirical_bayes_shrink, stage0_measure_layer_fisher_kld

    # 1. Sink-token outlier (1e6x median severity on expert 0 out of 16) must be winsorized at 6x median.
    n_exp = 16
    counts = np.full((1, n_exp), 1000, dtype=np.int64)
    raw = np.full((1, n_exp, 3), 1000.0, dtype=np.float64)  # normal severity = 1.0
    raw[0, 0, :] = 1e9  # sink expert: 1e6x median severity!
    shrunk = _empirical_bayes_shrink(raw, counts, kappa=256.0, winsor_mult=6.0)
    shares = shrunk[0, :, 0] / shrunk[0, :, 0].sum()
    # Outlier expert still ranks strictly #1, yet the 15 normal experts retain > 65% combined share (NOT starved to 0.01%!).
    assert int(np.argmax(shrunk[0, :, 0])) == 0
    assert float(shares[0]) > float(shares[1]) * 3.0
    assert float(shares[1:].sum()) > 0.65, f"Normal experts starved by sink outlier: normal_share={shares[1:].sum():.4f}"

    # 2. Direct routed-weight r25 KLD probe + Stage 1 exact closure (`predicted_uniform_r25_kld_nats == sum(kl_routed_r25)`).
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpt_dir = _build_full_arch_synthetic_ds41_checkpoint(tmp_path / "ds41_r25_closure", seed=4141)
    loader = DS41ShardLoader(ckpt_dir)
    gen = torch.Generator(device="cpu").manual_seed(5151)
    pcal_ids = torch.randint(0, 256, (6, 24), generator=gen, dtype=torch.int32)
    out_dir = tmp_path / "r25_closure_run"

    stage0_capture_calibration(
        loader,
        pcal_ids,
        out_dir,
        calib_domains=["code", "math", "chat", "pretrain", "legal", "swe"],
        layer_ids=[0, 1, 2, 3],
        device=dev,
        chunk_windows=2,
        compact_stage0=True,
        resume=False,
    )
    fdoc = stage0_measure_layer_fisher_kld(
        loader,
        pcal_ids,
        out_dir,
        layer_ids=[0, 1, 2, 3],
        device=dev,
        sens_windows=3,
        bit_mode=LOCKED_MODE,
        probe_batch_size=6,
        resume=False,
    )
    assert fdoc["schema"] == "trellismx.v2.layer-fisher-kld.v2"
    assert fdoc["probe_type"] == "routed_weight_r25_gaussian"
    sigma2_r25 = RATE_BY_NAME["r25"].distortion_sigma2(LOCKED_MODE)
    assert math.isclose(float(fdoc["sigma2_ref"]), sigma2_r25, rel_tol=1e-9)

    sum_kl_r25 = 0.0
    for lid in range(4):
        e = fdoc["layers"][str(lid)]
        assert math.isfinite(e["kl_routed_r25"]) and e["kl_routed_r25"] > 0.0
        assert math.isclose(e["fisher_gain"], e["kl_routed_r25"] / sigma2_r25, rel_tol=1e-9)
        assert e["jackknife_se_log_fisher_gain"] is not None and math.isfinite(e["jackknife_se_log_fisher_gain"])
        sum_kl_r25 += float(e["kl_routed_r25"])

    # Exact closure at uniform r25: Stage 1 predicted uniform r25 KLD MUST equal sum(kl_routed_r25) to 1e-5!
    alloc = stage1_allocate_rates(
        out_dir / "stage0_cal",
        out_dir / "alloc_r25_closure.json",
        layer_ids=[0, 1, 2, 3],
        hidden_size=128,
        moe_inter=128,
        target_bpw=2.445,
        tp_size=2,
        s0_overhead_bpw=0.006713,
        bit_mode=LOCKED_MODE,
    )
    assert alloc["layer_fisher_kld_used"] is True
    assert alloc["winsor_mult"] == 6.0
    assert math.isclose(float(alloc["predicted_uniform_r25_kld_nats"]), sum_kl_r25, abs_tol=2e-6, rel_tol=1e-4)
    for ls in alloc["layer_summary"]:
        assert ls["kl_routed_r25"] is not None and ls["kl_routed_r25"] > 0.0
        assert ls["jackknife_se_log_fg"] is not None




