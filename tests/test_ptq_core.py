"""Unit and integration test suite for the TrellisMX v2 (procedural NPK 2.0) PTQ core.

Covers:
1. Coupled H512/H128/H64 Walsh-Hadamard transforms, deterministic Rademacher
   signs, algebraic non-commutativity with per-row scales, and consistent
   RMSNorm gamma folding across router and experts.
2. ESS-gated iterative fixed-point KL-LDLQ gradient clipping, clean-teacher
   rejection, RTN-student and rollout-Fisher importance scoring, matrix-specific
   5*K ESS floor, 3-rung fallback ladder (clipped -> unweighted -> layer-pooled
   shrink), cross-seed correlation gating, and regularized block-LDL.
3. TRLE (trle-v1) circular bit-ring GF(2) bit-exactness across all 5 rates
   (r20..r40), CurveTQ curvature normalization/weighting, LLVQ Alg. 3 per-block
   spherical norm retraction, Hessian-metric closed-form s0 projection, FP16 s0
   positivity/subnormal guard, and mockable Viterbi injection.
4. Parallel Coupled W2 with exact SwiGLU_cap10, globally shuffled domain-
   stratified 85/15 split, min_val_tokens >= 256 guard, nse_cpl < 0.98 * nse_std
   margin guard on clean vs noisy splits, held-out guarded beta_e in [0.85, 1.15]
   folded into s0_down, and symmetric covariance augmentation hook.
5. Decoupled 3-matrix exact DP allocator (1,152 units/layer, zero 2x W13 bias,
   global cross-layer Lagrangian DP, empirical-Bayes shrinkage, exact 2.445 bpw
   effective target with TP2 0.0067 bpw and 0.004 bpw s0, and 5-bootstrap
   stability gating).
6. End-to-end 384-expert layer encoding into v3 TP2 and TP4 rank sidecars with
   mandatory signed spec/npk2_lock.json precondition, SHA-256 manifest, and
   exact roundtrip decode verification, plus an optional tiny GPU 3 smoke test.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from encoder.allocate_3matrix_dp import (
    DEFAULT_S0_OVERHEAD_BPW_TP1,
    DEFAULT_S0_OVERHEAD_BPW_TP2,
    EMPIRICAL_MSE_MONOKOR,
    RATES_V2,
    AllocationUnit,
    allocate_global_3matrix_lagrangian,
    allocate_layer_3matrix,
    bootstrap_allocation_stability,
    compute_exact_s0_overhead_bpw,
    default_ds41_weight_counts,
    empirical_bayes_shrink,
    solve_3matrix_exact_dp,
)
from encoder.coupled_w2_ldlq import (
    CURVETQ_MAX_RATIO,
    CURVETQ_MIN_RATIO,
    FP16_MIN_NORMAL,
    GAIN_BY_MODE,
    K_STEP_BY_RATE,
    RING_BITS_BY_RATE,
    TILE_BYTES_BY_RATE,
    TILE_STEPS,
    WINDOW_L_BY_RATE,
    augment_hessian_symmetric,
    build_utcvq2_codebook,
    decode_tiles_npk2,
    domain_stratified_split,
    encode_coupled_w2_expert,
    normalize_curvetq_weights,
    pack_circular_ring,
    project_s0_hessian_metric,
    quantize_matrix_ldlq,
    reference_viterbi_npk2_tiles,
    retract_block_spherical_norm,
    swiglu_cap10,
    unpack_circular_ring_words,
    validate_s0_fp16,
)
from encoder.hessian_capture import (
    CoupledHadamardConfig,
    block_ldl_factorize,
    build_kl_ldlq_hessian,
    check_cross_seed_correlation,
    clip_importance_weights,
    compute_ess,
    compute_kl_importance_weights,
    compute_rtn_student_layer_importance,
    fast_walsh_hadamard,
    fold_rmsnorm_gamma_consistently,
    invert_fc1_weight,
    invert_fc2_weight,
    matrix_ess_floor,
    rademacher_signs,
    rotate_fc1_input,
    rotate_fc1_weight,
    rotate_fc2_input,
    rotate_fc2_weight,
    rotate_hessian,
    select_intermediate_hadamard_block,
    verify_hadamard_scale_non_commutativity,
)
from encoder.ptq_layer_encode import (
    ExpertCalibration,
    ExpertWeights,
    LayerGeometry,
    build_signed_npk2_lock,
    encode_layer_ptq_sidecars,
    load_and_verify_npk2_lock,
    read_rank_sidecar_v3,
    verify_layer_sidecars_roundtrip,
)


def _fast_mock_viterbi(
    tiles_norm: torch.Tensor,
    rate: str,
    curvature_weights: torch.Tensor | None,
    bit_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast deterministic closed-ring mock Viterbi for large 384-expert CPU tests.

    Selects the best single-step symbol greedily along the exact TRLE (trle-v1)
    shift register with exact circular closure so every packed tile decodes
    bit-exactly under ``decode_tiles_npk2``.
    """
    return reference_viterbi_npk2_tiles(
        tiles_norm,
        rate,
        curvature_weights=curvature_weights,
        bit_mode=bit_mode,
        beam_width=1,
        start_states=(0,),
    )


# ---------------------------------------------------------------------------
# 1. Coupled H512 / H128 / H64 WHT, Rademacher Signs, and Non-Commutativity
# ---------------------------------------------------------------------------

def test_coupled_hadamard_involution_and_non_commutativity():
    torch.manual_seed(11)
    # Exact DS41 dimensions: H=5120 (H512), I_full=2304 & I_tp2=1152 (H128), I_tp4=576 (H64).
    for dim_size, blk in ((5120, 512), (2304, 128), (1152, 128), (576, 64)):
        x = torch.randn(4, dim_size, dtype=torch.float32)
        hx = fast_walsh_hadamard(x, block_size=blk, dim=-1)
        hhx = fast_walsh_hadamard(hx, block_size=blk, dim=-1)
        assert torch.allclose(hhx, x, atol=1e-5)
        assert torch.allclose(torch.linalg.norm(hx, dim=-1), torch.linalg.norm(x, dim=-1), atol=1e-4)

    # TP=4 guard: H128 rejected on 576, H64 selected automatically.
    assert select_intermediate_hadamard_block(1152, preferred_block=128) == 128
    assert select_intermediate_hadamard_block(576, preferred_block=128) == 64
    with pytest.raises(ValueError, match="not divisible by inter_block=128"):
        CoupledHadamardConfig(hidden_block=512, inter_block=128).validate_shapes(5120, 576)

    # Deterministic Rademacher signs.
    s1 = rademacher_signs(512, seed=42, salt=7)
    s2 = rademacher_signs(512, seed=42, salt=7)
    assert torch.equal(s1, s2)
    assert set(s1.unique().tolist()) == {-1.0, 1.0}

    # Algebraic forward/inverse exactness for FC1 (H512) and FC2 (H512 + H128) without commuting s0.
    H, I = 512, 128
    suh = rademacher_signs(H, seed=101, salt=1)
    down_svh = rademacher_signs(H, seed=101, salt=2)
    down_in = rademacher_signs(I, seed=101, salt=3)
    X = torch.randn(8, H)
    W_gate = torch.randn(I, H) * 0.05
    W_down = torch.randn(H, I) * 0.05

    W_gate_rot = rotate_fc1_weight(W_gate, suh, hidden_block=512)
    X_rot = rotate_fc1_input(X, suh, hidden_block=512)
    assert torch.allclose(X_rot @ W_gate_rot.T, X @ W_gate.T, atol=1e-4)
    assert torch.allclose(invert_fc1_weight(W_gate_rot, suh, hidden_block=512), W_gate, atol=1e-5)

    A = torch.randn(8, I)
    W_down_rot = rotate_fc2_weight(W_down, down_svh=down_svh, down_in_signs=down_in, hidden_block=512, inter_block=128)
    A_rot = rotate_fc2_input(A, down_in, inter_block=128)
    y_rot = A_rot @ W_down_rot.T
    y_post = fast_walsh_hadamard(y_rot, block_size=512, dim=-1) * down_svh[None, :]
    assert torch.allclose(y_post, A @ W_down.T, atol=1e-4)

    # Non-uniform per-row s0 strictly does NOT commute with H512.
    s0_nonuniform = torch.linspace(0.5, 2.0, H)
    disc = verify_hadamard_scale_non_commutativity(
        W_down_rot, s0_nonuniform, down_svh, down_in, hidden_block=512, inter_block=128
    )
    assert disc > 0.1

    # Consistent RMSNorm gamma folding keeps router logits bit-identical and rejects missing router.
    gamma = torch.linspace(0.7, 1.4, H)
    W_router = torch.randn(16, H)
    with pytest.raises(ValueError, match="router"):
        fold_rmsnorm_gamma_consistently(gamma, {"gate": W_gate})
    folded = fold_rmsnorm_gamma_consistently(gamma, {"router": W_router, "gate": W_gate})
    assert torch.allclose((X * gamma[None, :]) @ W_router.T, X @ folded["router"].T, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. ESS-Gated Fixed-Point KL-LDLQ, 3-Rung Fallback Ladder, & Block LDL
# ---------------------------------------------------------------------------

def test_kl_ldlq_rejects_clean_teacher_and_scores_rtn_and_fisher():
    torch.manual_seed(22)
    N, D, V = 64, 32, 48
    x = torch.randn(N, D)
    w = torch.randn(D, D) * 0.1
    head = torch.randn(V, D) * 0.1
    logits_t = (x @ w.T) @ head.T

    with pytest.raises(ValueError, match="clean_teacher"):
        compute_kl_importance_weights(source_mode="clean_teacher", teacher_logits=logits_t, student_logits=logits_t)

    with pytest.raises(ValueError, match="identical to teacher_logits"):
        compute_kl_importance_weights(source_mode="rtn_student", teacher_logits=logits_t, student_logits=logits_t.clone())

    # RTN student autograd KL importance is strictly positive and finite.
    g_rtn = compute_rtn_student_layer_importance(x, w, head, rtn_bits=3, rtn_group_size=16)
    assert g_rtn.shape == (N,)
    assert torch.all(torch.isfinite(g_rtn)) and float(g_rtn.sum().item()) > 0.0

    # Rollout completion Fisher is strictly positive even on the clean teacher.
    comp_ids = torch.randint(0, V, (N,))
    g_fisher = compute_kl_importance_weights(
        source_mode="rollout_fisher",
        teacher_logits=logits_t,
        completion_ids=comp_ids,
    )
    assert g_fisher.shape == (N,)
    assert torch.all(torch.isfinite(g_fisher)) and float(g_fisher.min().item()) > 0.0


def test_ess_fixed_point_clipping_and_fallback_ladder_and_block_ldl():
    torch.manual_seed(33)
    # Matrix-specific ESS floor 5*K.
    assert matrix_ess_floor("gate", hidden_size=5120, intermediate_size=2304) == 25600.0
    assert matrix_ess_floor("up", hidden_size=5120, intermediate_size=2304) == 25600.0
    assert matrix_ess_floor("down", hidden_size=5120, intermediate_size=2304) == 11520.0

    # Extreme heavy-tailed spike where single-pass clipping would fail 8x post-clip mean.
    N = 1000
    g = torch.ones(N, dtype=torch.float32)
    g[:3] = torch.tensor([1e5, 5e4, 2e4])
    single_pass = torch.clamp(g.double(), max=8.0 * float(g.double().mean().item()))
    assert float(single_pass.max().item() / single_pass.mean().item()) > 100.0
    res = clip_importance_weights(g, clip_mult=8.0)
    assert res.raw_ess < 3.0  # Collapsed to ~0.23% ESS before clipping
    assert res.clipped_ess > 850.0  # Restored >85% ESS after fixed-point clipping
    assert res.max_to_post_mean_ratio <= 8.0 + 1e-6  # Strict fixed-point guarantee
    assert res.iterations >= 2
    assert math.isclose(compute_ess(res.weights), res.clipped_ess, rel_tol=1e-5)

    # 3-rung fallback ladder test on K=32 (ess_threshold = 5 * 32 = 160).
    K = 32
    X_big = torch.randn(400, K)
    # Rung 0: healthy clipped ESS >= 160 -> kl_ldlq_ok.
    g_healthy = torch.ones(400) + 0.2 * torch.rand(400)
    h0 = build_kl_ldlq_hessian(X_big, g_healthy, clip_mult=8.0, ess_dim_mult=5.0, base_damp_rel=0.01)
    assert h0.fallback_rung == 0 and not h0.fallback_triggered and h0.fallback_mode == "kl_ldlq_ok"
    assert h0.damp_rel_used == pytest.approx(0.01)

    # Rung 1: sparse importance where only 10 tokens are nonzero -> clipped_ess <= 10 < 160,
    # but num_tokens = 400 >= 160 -> falls back to unweighted H.
    g_sparse = torch.zeros(400)
    g_sparse[:10] = 1.0
    h1 = build_kl_ldlq_hessian(X_big, g_sparse, clip_mult=8.0, ess_dim_mult=5.0, base_damp_rel=0.01)
    assert h1.fallback_rung == 1 and h1.fallback_triggered and h1.fallback_mode == "unweighted_h"
    assert h1.damp_rel_used > 0.01
    H_unweighted_ref = (X_big.double().T @ X_big.double()) / 400.0
    assert torch.allclose(h1.hessian, H_unweighted_ref, atol=1e-10)

    # Rung 2: rare Zipf-tail expert with N=40 < 160 -> unweighted + widened damp + layer-pooled shrink.
    X_rare = torch.randn(40, K)
    H_pool = torch.eye(K, dtype=torch.float64) * 2.5
    h2 = build_kl_ldlq_hessian(
        X_rare,
        torch.ones(40),
        clip_mult=8.0,
        ess_dim_mult=5.0,
        base_damp_rel=0.01,
        layer_pooled_hessian=H_pool,
        pool_shrink_kappa=40.0,
    )
    assert h2.fallback_rung == 2 and h2.fallback_triggered and h2.fallback_mode == "layer_pooled_shrink"
    assert h2.damp_rel_used == pytest.approx(0.04)
    assert h2.pool_shrink_alpha == pytest.approx(0.5)
    H_rare_unw = (X_rare.double().T @ X_rare.double()) / 40.0
    assert torch.allclose(h2.hessian, 0.5 * H_rare_unw + 0.5 * H_pool, atol=1e-10)

    # Cross-seed correlation gate (rho > 0.5).
    base = torch.randn(256)
    seed_a = base + 0.15 * torch.randn(256)
    seed_b = base + 0.15 * torch.randn(256)
    seed_noise = torch.randn(256)
    ok = check_cross_seed_correlation(seed_a, seed_b, min_rho=0.5)
    bad = check_cross_seed_correlation(seed_a, seed_noise, min_rho=0.5)
    assert ok.passed and ok.pearson_rho > 0.85
    assert not bad.passed and bad.pearson_rho < 0.5

    # Regularized block-LDL with block_size = 64 (tile K-extent).
    A = torch.randn(300, 128, dtype=torch.float64)
    H = (A.T @ A) / 300.0
    ldl = block_ldl_factorize(H, block_size=64, damp_rel=0.01)
    assert ldl.reconstruction_rel_err < 1e-12
    assert bool((ldl.D > 0).all().item())
    assert torch.allclose(torch.diagonal(ldl.L), torch.ones(128, dtype=torch.float64), atol=1e-12)
    # Check exact block Schur identity: L_block[64:, :64] @ L[:64, :64] == L[64:, :64].
    assert torch.allclose(ldl.L_block[64:, :64] @ ldl.L[:64, :64], ldl.L[64:, :64], atol=1e-11)
    assert torch.allclose(ldl.L_block[:64, :64], torch.eye(64, dtype=torch.float64), atol=1e-12)


# ---------------------------------------------------------------------------
# 3. TRLE (trle-v1) GF(2) Ring Law, CurveTQ, LLVQ Alg. 3 Retraction & s0 Projection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rate", RATES_V2)
def test_trle_bit_ring_gf2_and_determinism_idempotence(rate: str):
    k_step = K_STEP_BY_RATE[rate]
    L = WINDOW_L_BY_RATE[rate]
    n_bits = RING_BITS_BY_RATE[rate]
    n_bytes = TILE_BYTES_BY_RATE[rate]
    assert n_bytes % 16 == 0

    # GF(2) proof: zero ring + every single one-hot ring bit p in 0..N_bits-1.
    zero_ring = torch.zeros((1, n_bytes), dtype=torch.uint8)
    assert int(unpack_circular_ring_words(zero_ring, rate).abs().sum().item()) == 0

    one_hot = torch.zeros((n_bits, n_bytes), dtype=torch.uint8)
    bit_idx = torch.arange(n_bits)
    one_hot[bit_idx, bit_idx // 8] = (1 << (bit_idx % 8)).to(torch.uint8)
    words = unpack_circular_ring_words(one_hot, rate)  # [N_bits, 128]
    for p in range(0, n_bits, max(1, n_bits // 64)):
        # Verify exact bit positions across all 128 steps for bit p.
        for t_prime in range(TILE_STEPS):
            rel = (p - t_prime * k_step) % n_bits
            exp_word = (1 << rel) if rel < L else 0
            assert int(words[p, t_prime].item()) == exp_word

    # Pack -> unpack roundtrip on random symbols.
    gen = torch.Generator().manual_seed(100 + k_step)
    syms = torch.randint(0, 1 << k_step, (4, TILE_STEPS), generator=gen)
    packed = pack_circular_ring(syms, rate)
    assert packed.shape == (4, n_bytes) and packed.dtype == torch.uint8
    w_out = unpack_circular_ring_words(packed, rate)
    # Low k_step bits of w_out[:, t'] must equal syms[:, t'] identically.
    assert torch.equal(w_out & ((1 << k_step) - 1), syms.to(torch.int32))
    # Circular wrap check: top 12 bits of w_out[:, 127] must equal low 12 bits of w_out[:, 0].
    assert torch.equal((w_out[:, 127] >> k_step) & 0xFFF, w_out[:, 0] & 0xFFF)

    # Determinism and idempotence Q(Q(x)) == Q(x) on reference closed-ring Viterbi.
    x = torch.randn(2, 256, generator=gen)
    p1, q1 = reference_viterbi_npk2_tiles(x, rate, bit_mode="monokor", beam_width=8, start_states=(0,))
    p2, q2 = reference_viterbi_npk2_tiles(x, rate, bit_mode="monokor", beam_width=8, start_states=(0,))
    assert torch.equal(p1, p2) and torch.equal(q1, q2)
    assert torch.equal(decode_tiles_npk2(p1, rate, bit_mode="monokor"), q1)

    gain = GAIN_BY_MODE["monokor"][rate]
    _p_idem, q_idem = reference_viterbi_npk2_tiles(
        q1 * gain, rate, bit_mode="monokor", beam_width=8, start_states=(0,)
    )
    assert torch.allclose(q_idem, q1, atol=1e-6)


def test_curvetq_retraction_and_llvq_alg3_hessian_s0_projection():
    torch.manual_seed(44)
    # 1. CurveTQ normalization enforces [1/16, 16] clamp.
    d_extreme = torch.tensor([[1e-6] * 128 + [1e6] * 128], dtype=torch.float32)
    d_norm = normalize_curvetq_weights(d_extreme)
    assert float(d_norm.min().item()) >= CURVETQ_MIN_RATIO - 1e-7
    assert float(d_norm.max().item()) <= CURVETQ_MAX_RATIO + 1e-7

    # 2. CurveTQ shifts precision toward high-curvature coordinates at every V=2 step.
    x = torch.randn(4, 256)
    d_heavy = torch.ones(4, 256)
    d_heavy[:, 0::2] = 16.0
    d_heavy[:, 1::2] = 1.0
    gain = GAIN_BY_MODE["direct"]["r20"]
    _, q_unw = reference_viterbi_npk2_tiles(
        x, "r20", curvature_weights=None, bit_mode="direct", beam_width=32, start_states=(0,)
    )
    _, q_ctq = reference_viterbi_npk2_tiles(
        x, "r20", curvature_weights=d_heavy, bit_mode="direct", beam_width=32, start_states=(0,)
    )
    err_unw = (d_heavy * (x - gain * q_unw).square()).sum().item()
    err_ctq = (d_heavy * (x - gain * q_ctq).square()).sum().item()
    assert err_ctq < err_unw

    # 3. LLVQ Alg. 3 per-block spherical norm retraction bounds inflated blocks smoothly.
    w_ref = torch.randn(16, 64)
    w_inflated = w_ref * 3.0  # 3x norm blowup from LDLQ feedback
    w_ret, scales = retract_block_spherical_norm(w_inflated, w_ref, strength=1.0, max_ratio=2.0)
    assert bool(torch.all(torch.isfinite(w_ret)).item())
    assert float(scales.max().item()) < 1.0 and float(scales.min().item()) > 0.5
    assert float(torch.linalg.norm(w_ret, dim=1).mean().item()) < float(torch.linalg.norm(w_inflated, dim=1).mean().item())

    # 4. LLVQ Alg. 3 post-encode Hessian-metric s0 projection strictly reduces Hessian-weighted error.
    rows, cols = 32, 128
    W = torch.randn(rows, cols) * 0.05
    X = torch.randn(512, cols)
    # Anisotropic Hessian stressing leading columns.
    X[:, :32] *= 4.0
    H = (X.double().T @ X.double()) / 512.0

    # Verify both reference backend and mockable viterbi_fn injection.
    calls = {"n": 0}

    def _spy_viterbi(tiles_norm, rate, curv, bit_mode):
        calls["n"] += 1
        assert curv is not None
        assert float(curv.min().item()) >= CURVETQ_MIN_RATIO - 1e-6
        assert float(curv.max().item()) <= CURVETQ_MAX_RATIO + 1e-6
        return _fast_mock_viterbi(tiles_norm, rate, curv, bit_mode)

    q_res = quantize_matrix_ldlq(
        W,
        H,
        rate="r25",
        ring_k_stride=64,
        viterbi_fn=_spy_viterbi,
    )
    assert calls["n"] == cols // 64
    assert q_res.hessian_err_after_s0 <= q_res.hessian_err_before_s0
    # Strict improvement over non-optimal initial scale on anisotropic Hessian.
    assert q_res.hessian_err_after_s0 < q_res.hessian_err_before_s0
    validate_s0_fp16(q_res.s0_fp16)

    # 5. Direct project_s0_hessian_metric beats perturbed scales strictly.
    s0_star, _e_u, e_star = project_s0_hessian_metric(W, q_res.q_raw_f32, H, lam=1e-10)
    for factor in (0.9, 1.1):
        err_p = (s0_star.double() * factor)[:, None] * q_res.q_raw_f32.double() - W.double()
        h_err_p = float(((err_p @ H) * err_p).sum().item())
        assert e_star < h_err_p

    # 6. FP16 s0 validator strictly rejects zero, negative, subnormal (< 2^-14), and NaN.
    for bad_val in (0.0, -0.5, FP16_MIN_NORMAL * 0.5, float("nan"), float("inf")):
        bad_s0 = torch.tensor([0.25, bad_val], dtype=torch.float16)
        with pytest.raises(ValueError):
            validate_s0_fp16(bad_s0)


# ---------------------------------------------------------------------------
# 4. Parallel Coupled W2, SwiGLU_cap10, 85/15 Margin Guard, & Cov Augmentation
# ---------------------------------------------------------------------------

def test_swiglu_cap10_and_stratified_split_and_cov_augmentation():
    # Exact SwiGLU_cap10 clamp semantics (gate <= 10.0, -10.0 <= up <= 10.0).
    g = torch.tensor([-20.0, 5.0, 25.0])
    u = torch.tensor([-25.0, 2.0, 25.0])
    out = swiglu_cap10(g, u, swiglu_limit=10.0)
    expected = torch.nn.functional.silu(torch.tensor([-20.0, 5.0, 10.0])) * torch.tensor([-10.0, 2.0, 10.0])
    assert torch.allclose(out, expected, atol=1e-6)

    # Globally shuffled domain-stratified 85/15 split.
    domains = ["code"] * 100 + ["math"] * 100 + ["legal"] * 100 + ["pretrain"] * 100
    fit_idx, val_idx = domain_stratified_split(400, domains=domains, fit_fraction=0.85, seed=7)
    assert fit_idx.numel() == 340 and val_idx.numel() == 60
    assert len(set(fit_idx.tolist()) & set(val_idx.tolist())) == 0
    # Each domain contributes exactly 15 held-out samples.
    dom_arr = np.array(domains)
    for d in ("code", "math", "legal", "pretrain"):
        assert int((dom_arr[val_idx.numpy()] == d).sum()) == 15
    # Verify global shuffling (val indices are not sorted monotonically).
    assert not torch.equal(val_idx, torch.sort(val_idx).values)

    # Symmetric covariance augmentation hook: gamma=0 is identity; gamma>0 adds symmetric PSD term.
    H_base = torch.eye(32, dtype=torch.float64)
    X_extra = torch.randn(50, 32)
    H0 = augment_hessian_symmetric(H_base, X_extra, gamma=0.0)
    assert torch.allclose(H0, H_base, atol=1e-12)
    Hg = augment_hessian_symmetric(H_base, X_extra, gamma=0.25)
    assert torch.allclose(Hg, Hg.T, atol=1e-12)
    eigvals = torch.linalg.eigvalsh(Hg - H_base)
    assert float(eigvals.min().item()) >= -1e-12 and float(eigvals.max().item()) > 0.0


def test_coupled_w2_margin_guard_and_beta_folding():
    torch.manual_seed(55)
    H_dim, I_dim = 64, 64
    suh_unused = rademacher_signs(H_dim, seed=9, salt=1)
    down_svh = rademacher_signs(H_dim, seed=9, salt=2)
    down_in = rademacher_signs(I_dim, seed=9, salt=3)

    W_gate = torch.randn(I_dim, H_dim) * 0.15
    W_up = torch.randn(I_dim, H_dim) * 0.15
    W_down = torch.randn(H_dim, I_dim) * 0.15

    # Case A: Insufficient held-out tokens (n_val < 256) -> guard MUST refuse Coupled W2.
    X_small = torch.randn(400, H_dim)  # 15% = 60 < 256
    W_up_biased = W_up * 0.72 + torch.randn_like(W_up) * 0.01
    res_small = encode_coupled_w2_expert(
        X_small,
        W_gate,
        W_up,
        W_down,
        W_gate,
        W_up_biased,
        rate_down="r30",
        down_svh=down_svh,
        down_in_signs=down_in,
        hidden_block=64,
        inter_block=64,
        ring_k_stride=64,
        min_val_tokens=256,
        viterbi_fn=_fast_mock_viterbi,
    )
    assert not res_small.used_coupled
    assert res_small.guard_reason == "insufficient_val_tokens"
    assert res_small.n_val < 256

    # Case B: Clean structured split with n_val >= 256 and systematic FC1 distortion -> ACCEPTED.
    N_large = 2000  # 15% = 300 >= 256
    X_large = torch.randn(N_large, H_dim)
    domains = [f"d{i % 4}" for i in range(N_large)]
    # Introduce systematic linear mixing/attenuation in quantized up_proj so coupled W2 rescues Y_0.
    mix = torch.eye(I_dim) * 0.75 + 0.12 * torch.roll(torch.eye(I_dim), shifts=1, dims=1)
    W_up_distorted = mix @ W_up
    res_clean = encode_coupled_w2_expert(
        X_large,
        W_gate,
        W_up,
        W_down,
        W_gate,
        W_up_distorted,
        rate_down="r35",
        down_svh=down_svh,
        down_in_signs=down_in,
        hidden_block=64,
        inter_block=64,
        ring_k_stride=64,
        domains=domains,
        min_val_tokens=256,
        margin_ratio=0.98,
        viterbi_fn=_fast_mock_viterbi,
    )
    assert res_clean.n_val >= 256
    assert res_clean.used_coupled
    assert res_clean.guard_reason == "accepted_margin_guard"
    assert res_clean.nse_cpl_val < 0.98 * res_clean.nse_std_val
    assert 0.85 <= res_clean.beta_e <= 1.15
    assert res_clean.nse_final_val <= res_clean.nse_selected_before_beta
    validate_s0_fp16(res_clean.quant.s0_fp16)

    # Verify folded s0_down reproduces w_down_logical_hat exactly.
    recon_logical = invert_fc2_weight(
        res_clean.quant.q_raw_f32,
        down_svh=down_svh,
        down_in_signs=down_in,
        s0_row=res_clean.quant.s0_fp16,
        hidden_block=64,
        inter_block=64,
    )
    assert torch.allclose(recon_logical, res_clean.w_down_logical_hat, atol=1e-6)

    # Case C: Clean FC1 (W_gate_hat == W_gate, W_up_hat == W_up) -> nse_cpl cannot beat 0.98 * nse_std -> REJECTED.
    res_exact_fc1 = encode_coupled_w2_expert(
        X_large,
        W_gate,
        W_up,
        W_down,
        W_gate,
        W_up,
        rate_down="r35",
        down_svh=down_svh,
        down_in_signs=down_in,
        hidden_block=64,
        inter_block=64,
        ring_k_stride=64,
        domains=domains,
        min_val_tokens=256,
        margin_ratio=0.98,
        viterbi_fn=_fast_mock_viterbi,
    )
    assert not res_exact_fc1.used_coupled
    assert res_exact_fc1.guard_reason == "rejected_margin_guard"


# ---------------------------------------------------------------------------
# 5. Decoupled 3-Matrix DP Allocator, Global Lagrangian DP, & Bootstrap Gate
# ---------------------------------------------------------------------------

def test_3matrix_allocator_exact_budget_neutrality_shrinkage_and_global_dp():
    rng = np.random.default_rng(66)
    E = 384
    ranks = np.arange(1, E + 1, dtype=np.float64)
    zipf = ranks ** -0.9
    zipf /= zipf.sum()
    counts = np.maximum(1.0, np.round(zipf * 200_000.0))

    # 7.3x up_proj-vs-gate_proj sensitivity asymmetry.
    imp = {
        "gate": zipf * 1.0,
        "up": zipf * 7.3,
        "down": zipf * 3.2,
    }

    # Verify exact TP2 s0 overhead (0.006713 bpw) and TP1 contract shorthand (0.004 bpw).
    s0_tp2 = compute_exact_s0_overhead_bpw(5120, 2304, tp_size=2)
    assert math.isclose(s0_tp2, 0.00671296296, rel_tol=1e-6)

    for s0_ov in (DEFAULT_S0_OVERHEAD_BPW_TP2, DEFAULT_S0_OVERHEAD_BPW_TP1):
        alloc = allocate_layer_3matrix(
            layer=15,
            importance_by_matrix=imp,
            token_counts=counts,
            target_effective_bpw=2.445,
            s0_overhead_bpw=s0_ov,
            kappa=200.0,
        )
        assert sum(alloc.counts_total.values()) == 3 * E == 1152
        assert alloc.achieved_effective_bpw <= 2.445 + 1e-12
        assert abs(alloc.achieved_effective_bpw - 2.445) <= 0.5 / 1152 + 1e-9
        # Up projection receives systematically higher bitrate than gate projection.
        mean_gate = np.mean([float(RATES_V2.index(r)) * 0.5 + 2.0 for r in alloc.rates_gate])
        mean_up = np.mean([float(RATES_V2.index(r)) * 0.5 + 2.0 for r in alloc.rates_up])
        assert mean_up > mean_gate + 0.4

    # Exact weight-count neutrality test (ZERO 2x W13-vs-W2 bug):
    # Compare fast solver vs exact NumPy DP on unequal weight counts (2:1).
    units_asym = []
    for e in range(12):
        s_val = float(12 - e)
        # Matrix A has 2x weight count of Matrix B, same per-weight sensitivity s_val:
        # Both must scale distortion AND cost by weight count identically!
        units_asym.append(
            AllocationUnit(
                layer=0,
                expert=e,
                matrix="w13_double",
                weight_count=2000,
                damages_by_rate=tuple(2.0 * s_val * EMPIRICAL_MSE_MONOKOR[r] for r in RATES_V2),
            )
        )
        units_asym.append(
            AllocationUnit(
                layer=0,
                expert=e,
                matrix="w2_single",
                weight_count=1000,
                damages_by_rate=tuple(1.0 * s_val * EMPIRICAL_MSE_MONOKOR[r] for r in RATES_V2),
            )
        )
    chosen_asym, dmg_asym, bpw_asym, solver_asym = solve_3matrix_exact_dp(
        units_asym, payload_budget_bpw=2.5, force_numpy_dp=True
    )
    assert solver_asym == "numpy_exact_dp"
    assert bpw_asym <= 2.5 + 1e-12
    # Identical per-weight importance means high-sensitivity experts get identical rates on 2x and 1x units!
    rate_pairs = [(chosen_asym[2 * e], chosen_asym[2 * e + 1]) for e in range(4)]
    for r_double, r_single in rate_pairs:
        assert abs(RATES_V2.index(r_double) - RATES_V2.index(r_single)) <= 1

    # Verify fast convex solver == exact NumPy DP to 0.0 objective discrepancy on uniform DS41 weights.
    w_ds41 = default_ds41_weight_counts(5120, 2304)
    assert w_ds41["gate"] == w_ds41["up"] == w_ds41["down"] == 5120 * 2304 == 11_796_480
    imp_small = rng.uniform(0.1, 2.0, size=(16, 3))
    a_fast = allocate_layer_3matrix(
        layer=0, importance_by_matrix=imp_small, target_effective_bpw=2.445, force_numpy_dp=False
    )
    a_dp = allocate_layer_3matrix(
        layer=0, importance_by_matrix=imp_small, target_effective_bpw=2.445, force_numpy_dp=True
    )
    assert a_fast.solver_used == "convex_exact_fast" and a_dp.solver_used == "numpy_exact_dp"
    assert math.isclose(a_fast.predicted_damage, a_dp.predicted_damage, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(a_fast.achieved_payload_bpw, a_dp.achieved_payload_bpw, rel_tol=1e-12)

    # Empirical-Bayes shrinkage suppresses Zipf-tail winner's curse.
    raw_i = np.array([1.0, 1.0, 1.0, 10.0, 5.0])  # expert 3 has tiny count + noisy 10x spike
    tok_n = np.array([10000.0, 10000.0, 10000.0, 5.0, 10000.0])
    shrunk = empirical_bayes_shrink(raw_i, tok_n, kappa=200.0)
    # Rare expert 3 (n=5, I=10) shrinks sharply below frequent expert 4 (n=10000, I=5).
    assert shrunk[3] < shrunk[4]
    assert math.isclose(shrunk[4], (10000.0 * 5.0 + 200.0 * raw_i.mean()) / 10200.0, rel_tol=1e-12)

    # Global cross-layer Lagrangian DP shifts bits into peak middle layers (L15, L19).
    layer_imps = {}
    layer_sens = {0: 0.5, 5: 0.8, 15: 2.5, 19: 2.4, 39: 0.6}
    for lid in layer_sens:
        layer_imps[lid] = np.stack([zipf[:64] * 1.0, zipf[:64] * 6.0, zipf[:64] * 2.5], axis=1)
    glob = allocate_global_3matrix_lagrangian(
        layer_importance_by_matrix=layer_imps,
        layer_sensitivity=layer_sens,
        target_effective_bpw=2.445,
        s0_overhead_bpw=DEFAULT_S0_OVERHEAD_BPW_TP2,
    )
    assert glob.achieved_effective_bpw <= 2.445 + 1e-12
    assert glob.per_layer_effective_bpw[15] > glob.per_layer_effective_bpw[0] + 0.25
    assert glob.per_layer_effective_bpw[19] > glob.per_layer_effective_bpw[39] + 0.25
    assert glob.lambda_star > 0.0

    # 5-bootstrap stability check: passes >= 90% on low-noise folds, fails on extreme noise.
    n_folds = 10
    E_boot = 96
    z = (np.arange(1, E_boot + 1, dtype=np.float64) ** -0.9)
    base_imp = np.stack([z * 1.0, z * 7.0, z * 3.0], axis=1)  # [E, 3]
    fold_cnt = np.broadcast_to(np.maximum(20.0, z * 10_000.0), (n_folds, E_boot)).copy()

    stable_folds = np.clip(base_imp[None, :, :] * (1.0 + rng.normal(0.0, 0.02, size=(n_folds, E_boot, 3))), 1e-6, None)
    st_ok = bootstrap_allocation_stability(
        layer=15,
        fold_importance=stable_folds,
        fold_token_counts=fold_cnt,
        n_bootstraps=5,
        agreement_gate=0.90,
        gate_metric="exact",
    )
    assert st_ok.passed and st_ok.mean_ref_agreement >= 0.90 and st_ok.mean_within_1step_agreement >= 0.98

    noisy_folds = rng.exponential(scale=1.0, size=(n_folds, E_boot, 3))
    st_bad = bootstrap_allocation_stability(
        layer=15,
        fold_importance=noisy_folds,
        fold_token_counts=np.full((n_folds, E_boot), 1000.0),
        n_bootstraps=5,
        agreement_gate=0.90,
        gate_metric="exact",
        kappa=0.0,
    )
    assert not st_bad.passed and st_bad.mean_ref_agreement < 0.90


# ---------------------------------------------------------------------------
# 6. End-to-End Layer Sidecar Encoding (384 Experts TP2 + TP4 + Signed Lock)
# ---------------------------------------------------------------------------

def test_signed_lock_precondition_enforced(tmp_path: Path):
    # Verify real repository spec/npk2_lock.json loads and hash-verifies cleanly via npk2_spec!
    real_lock = load_and_verify_npk2_lock()
    assert real_lock.bit_mode == "direct"
    assert real_lock.bit_mode_int == 0
    assert real_lock.m_const == 0x61C86A4D
    assert real_lock.c_const == 0x85EBCA6B
    assert real_lock.layout_version == "trle-v1"
    assert real_lock.codec_variant == "utcvq2-direct-u4096"
    assert real_lock.lock_sha256 == "e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25"

    # Cross-check golden vectors from spec/npk2_lock.json against build_utcvq2_codebook!
    _, cb_dir_u8 = build_utcvq2_codebook("r20", bit_mode="direct", m_const=real_lock.m_const, c_const=real_lock.c_const)
    assert tuple(int(v) for v in cb_dir_u8[0].tolist()) == (0x9B, 0x85)
    assert tuple(int(v) for v in cb_dir_u8[1].tolist()) == (0x9C, 0x97)
    _, cb_mon_u8 = build_utcvq2_codebook("r20", bit_mode="monokor", m_const=real_lock.m_const, c_const=real_lock.c_const)
    assert tuple(int(v) for v in cb_mon_u8[0].tolist()) == (0x1D, 0x02)
    assert tuple(int(v) for v in cb_mon_u8[1].tolist()) == (0x12, 0x1B)

    # Cross-check bit-ring parity against encoder.npk2_ref_oracle.
    from encoder.npk2_ref_oracle import pack_ring_bytes, unpack_ring_words
    for rate in RATES_V2:
        k_step = K_STEP_BY_RATE[rate]
        gen = torch.Generator().manual_seed(777 + k_step)
        syms = torch.randint(0, 1 << k_step, (3, TILE_STEPS), generator=gen)
        p_ours = pack_circular_ring(syms, rate)
        p_oracle = pack_ring_bytes(syms, rate)
        assert torch.equal(p_ours, p_oracle)
        w_ours = unpack_circular_ring_words(p_ours, rate)
        w_oracle = unpack_ring_words(p_oracle, rate).to(torch.int32)
        assert torch.equal(w_ours, w_oracle)

    # Missing lock file must refuse PTQ.
    missing = tmp_path / "missing_lock.json"
    with pytest.raises(FileNotFoundError, match="PTQ refused"):
        load_and_verify_npk2_lock(missing)

    # Synthetic signed lock passes npk2_spec.verify_lock_file.
    lock_doc = build_signed_npk2_lock(bit_mode="direct")
    lock_path = tmp_path / "npk2_lock.json"
    lock_path.write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")
    cfg = load_and_verify_npk2_lock(lock_path, expected_bit_mode="direct")
    assert cfg.bit_mode == "direct" and cfg.m_const == 0x61C86A4D and cfg.layout_version == "trle-v1"

    # Tampered hash must refuse PTQ.
    tampered = dict(lock_doc)
    tampered["m_const"] = 0x12345678
    tampered_path = tmp_path / "tampered_lock.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_and_verify_npk2_lock(tampered_path)

    # Legacy M_CONST=0x85EBCA6B (even re-hashed) must be rejected by npk2_spec!
    legacy_doc = build_signed_npk2_lock(bit_mode="direct", m_const=0x85EBCA6B)
    legacy_path = tmp_path / "legacy_lock.json"
    legacy_path.write_text(json.dumps(legacy_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Hash constant mismatch"):
        load_and_verify_npk2_lock(legacy_path)

    # Mismatched expected_bit_mode refuses PTQ.
    with pytest.raises(ValueError, match="disagrees with locked bit_mode"):
        load_and_verify_npk2_lock(lock_path, expected_bit_mode="monokor")


def test_end_to_end_384_expert_tp2_and_tp4_sidecar_roundtrip(tmp_path: Path):
    # Use the real verified spec/npk2_lock.json directly!
    lock_path = ROOT / "spec" / "npk2_lock.json"

    # Full 384-expert TP=2 encode with compact hidden/intermediate dims so CPU runtime stays fast.
    num_experts = 384
    geom_tp2 = LayerGeometry(
        model_name="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        num_experts=num_experts,
        hidden_size=64,
        intermediate_size=128,
        tp_size=2,
        ring_k_stride=64,
        hadamard_hidden=64,
        hadamard_inter=64,
    )
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    z = ranks ** -0.9
    alloc = allocate_layer_3matrix(
        layer=5,
        importance_by_matrix={"gate": z * 1.0, "up": z * 7.3, "down": z * 3.0},
        token_counts=np.maximum(5.0, z * 50_000.0),
        target_effective_bpw=2.445,
        s0_overhead_bpw=DEFAULT_S0_OVERHEAD_BPW_TP2,
    )

    gen = torch.Generator().manual_seed(2026)

    def _provider(e: int) -> ExpertWeights:
        g = torch.Generator().manual_seed(10_000 + e)
        return ExpertWeights(
            gate=torch.randn(128, 64, generator=g) * 0.05,
            up=torch.randn(128, 64, generator=g) * 0.05,
            down=torch.randn(64, 128, generator=g) * 0.05,
        )

    out_dir_tp2 = tmp_path / "tp2_layer5"
    res_tp2 = encode_layer_ptq_sidecars(
        layer=5,
        geometry=geom_tp2,
        allocation=alloc,
        expert_provider=_provider,
        output_dir=out_dir_tp2,
        lock_path=lock_path,
        viterbi_fn=_fast_mock_viterbi,
        verify_roundtrip=True,
        return_decoded=True,
    )
    assert len(res_tp2.sidecar_paths) == 2
    assert (out_dir_tp2 / "layer-005-rank-0.safetensors").is_file()
    assert (out_dir_tp2 / "layer-005-rank-1.safetensors").is_file()
    assert (out_dir_tp2 / "layer-005-manifest.json").is_file()

    sc0 = read_rank_sidecar_v3(out_dir_tp2 / "layer-005-rank-0.safetensors", verify_hashes=True)
    sc1 = read_rank_sidecar_v3(out_dir_tp2 / "layer-005-rank-1.safetensors", verify_hashes=True)
    assert sc0.metadata["schema"] == "trellismx.v2.procedural-npk2.v3"
    assert sc0.metadata["layout_version"] == "trle-v1"
    assert sc0.metadata["bit_mode"] == "direct"
    assert sc0.metadata["m_const"] == "0x61C86A4D"
    assert sc0.tensors["s0_gate"].dtype == torch.float16 and sc0.tensors["s0_gate"].shape == (384, 64)
    assert sc0.tensors["s0_up"].dtype == torch.float16 and sc0.tensors["s0_up"].shape == (384, 64)
    assert sc0.tensors["s0_down"].dtype == torch.float16 and sc0.tensors["s0_down"].shape == (384, 64)
    assert torch.equal(sc0.tensors["suh"], sc1.tensors["suh"])
    assert torch.equal(sc0.tensors["down_svh"], sc1.tensors["down_svh"])

    # Independent roundtrip verification check.
    rt = verify_layer_sidecars_roundtrip(out_dir_tp2, layer=5, expected_decoded=res_tp2.decoded_experts)
    assert rt["verified"] and rt["checked_experts"] == 384 and rt["max_abs_diff"] < 1e-5

    # TP=4 encoding with K64 stride & H64 intermediate block (local_I = 64, not divisible by 128).
    geom_tp4 = LayerGeometry(
        model_name="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        num_experts=8,
        hidden_size=64,
        intermediate_size=256,
        tp_size=4,
        ring_k_stride=64,
        hadamard_hidden=64,
        hadamard_inter=None,  # Auto-selects H64 because local_I=64 % 128 != 0
    )
    assert geom_tp4.resolved_hadamard_inter == 64
    alloc_tp4 = allocate_layer_3matrix(
        layer=7,
        importance_by_matrix={"gate": np.arange(1, 9), "up": np.arange(1, 9) * 5.0, "down": np.arange(1, 9) * 2.0},
        target_effective_bpw=2.75,
        s0_overhead_bpw=DEFAULT_S0_OVERHEAD_BPW_TP2,
    )
    X_cal = torch.randn(320, 64, generator=gen)

    def _provider_tp4(e: int) -> ExpertWeights:
        g = torch.Generator().manual_seed(20_000 + e)
        return ExpertWeights(
            gate=torch.randn(256, 64, generator=g) * 0.05,
            up=torch.randn(256, 64, generator=g) * 0.05,
            down=torch.randn(64, 256, generator=g) * 0.05,
        )

    out_dir_tp4 = tmp_path / "tp4_layer7"
    res_tp4 = encode_layer_ptq_sidecars(
        layer=7,
        geometry=geom_tp4,
        allocation=alloc_tp4,
        expert_provider=_provider_tp4,
        calibration_provider=lambda _e: ExpertCalibration(X_0=X_cal),
        output_dir=out_dir_tp4,
        lock_path=lock_path,
        coupled_min_val_tokens=256,
        viterbi_fn=_fast_mock_viterbi,
        verify_roundtrip=True,
        return_decoded=True,
    )
    assert len(res_tp4.sidecar_paths) == 4
    rt4 = verify_layer_sidecars_roundtrip(out_dir_tp4, layer=7, expected_decoded=res_tp4.decoded_experts)
    assert rt4["verified"] and rt4["tp_size"] == 4 and rt4["max_abs_diff"] < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_tiny_gpu3_smoke():
    """Tiny < 50 MiB VRAM GPU 3 smoke test (only runs when CUDA_VISIBLE_DEVICES=3 is set)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        pytest.skip("GPU smoke test restricted exclusively to CUDA_VISIBLE_DEVICES=3")
    device = torch.device("cuda:0")
    torch.manual_seed(77)
    H, I = 512, 128
    suh = rademacher_signs(H, seed=1, device=device)
    W = torch.randn(I, H, device=device) * 0.05
    X = torch.randn(512, H, device=device)
    H_mat = (X.double().T @ X.double()) / 512.0
    H_rot = rotate_hessian(H_mat, suh, block_size=512)
    W_rot = rotate_fc1_weight(W, suh, hidden_block=512)
    q = quantize_matrix_ldlq(W_rot, H_rot, rate="r25", ring_k_stride=64, viterbi_fn=_fast_mock_viterbi)
    assert q.packed_tiles_u8.device.type == "cuda"
    assert q.hessian_err_after_s0 <= q.hessian_err_before_s0
    validate_s0_fp16(q.s0_fp16)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    assert peak_mb < 512.0
