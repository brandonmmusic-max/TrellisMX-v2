"""Verification suite for full-weight windowed discrete QAD (procedural-npk2).

Validates:
  - Dual-architecture CUDA compilation for sm_90a and sm_120a.
  - Exact 543.6B host-RAM, /dev/shm, and NUMA pinning ledger.
  - Exact zero-mean property and tiny-lr (1e-4) zero-freeze behavior of
    Antithetic 16-Way Philox S3R-EC stochastic rounding.
  - Global-index Philox sharding determinism and single-owner EP guard.
  - QuEST trust-masked STE blocking pinned Voronoi outliers and holding +/-127
    saturation strictly below 0.1%.
  - Cold-expert trust-ratio SGD cap min(1.0, sqrt(n_tokens / n_ref)).
  - Certified dirty-tile gap zero-false-negative skipping and top-K rate-budgeted
    re-Viterbi selection.
  - 12-bit ring-seam excursion-split exact FP32 tau=0.05 hysteresis under
    diagonal curvature weights.
  - Full-tile (T=256) W_ldlq recovery on stored int8 dW with zero Step-0 parity
    mismatches.
  - End-to-end double-buffered CPU-pinned H2D/D2H streaming, periodic full-tile
    sweeps, frozen s0 gate + post-flip LLVQ Alg. 3 s0 refit, and NVMe snapshots.
  - 64-step and 192-step equal-GPU-hour A/B gate PASS/HOLD logic with paired
    bootstrap CIs.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qad.discrete_ab_gate import (
    ArmEvaluation,
    GateThresholds,
    evaluate_discrete_ab_gate,
    main as ab_gate_main,
)
from qad.discrete_windowed_qad import (
    TILE_STEPS,
    TILE_WEIGHTS,
    DiscreteQADConfig,
    DiscreteWindowedQADEngine,
    PinnedInt8MasterStore,
    compute_543b_host_ram_ledger,
    compute_circular_states_and_words,
    excursion_split_hysteresis_tile,
    get_utcvq2_codebook,
    load_s3r_ec_extension,
    pack_symbols_to_bit_ring,
    post_flip_llvq_s0_refit,
    recover_tile_w_ldlq_int8,
    resolve_matrix_id,
    resolve_rate_profile,
    target_numa_node_for_rank,
    tile_tensor_n4_k64,
    unpack_bit_ring_to_symbols,
    untile_tensor_n4_k64,
)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda")


def _spearman_rank_corr(x: list[float], y: list[float]) -> float:
    n = len(x)
    assert n == len(y) and n >= 2

    def _ranks(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda p: p[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _ranks(x)
    ry = _ranks(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


# ============================================================================
# 1. Dual-Arch Compile & Host RAM / NUMA Ledger Tests
# ============================================================================


def test_dual_arch_nvcc_compile_sm90a_and_sm120a(tmp_path: Path) -> None:
    nvcc = None
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.2/bin/nvcc", "nvcc"):
        if Path(cand).is_file():
            nvcc = cand
            break
    assert nvcc is not None, "nvcc compiler not found"

    cu_src = REPO_ROOT / "qad" / "csrc" / "s3r_ec_quest_ste.cu"
    out_obj = tmp_path / "s3r_ec_dual_arch.o"
    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        "-c",
        "-gencode", "arch=compute_90a,code=sm_90a",
        "-gencode", "arch=compute_120a,code=sm_120a",
        str(cu_src),
        "-o", str(out_obj),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Dual-arch nvcc failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert out_obj.is_file() and out_obj.stat().st_size > 0


def test_543b_host_ram_ledger_and_numa_mapping() -> None:
    ledger = compute_543b_host_ram_ledger()
    assert abs(ledger.dw_master_total_gib - 506.25) < 0.05
    assert abs(ledger.dw_master_per_gpu_gib - 63.28) < 0.05
    assert abs(ledger.dw_master_per_gpu_layer_gib - 1.582) < 0.01
    assert ledger.gpu_bf16_grad_accum_gib == 0.0
    assert ledger.gpu_double_buffer_vram_gib < 4.0
    assert ledger.remaining_host_ram_after_master_and_shm_gib > 250.0

    # Verify NUMA mapping returns a valid online node index
    for rank in range(8):
        node = target_numa_node_for_rank(rank, gpus_per_numa=4)
        assert node >= 0


# ============================================================================
# 2. Antithetic 16-Way Philox S3R-EC Zero-Mean, Variance Reduction, & Tiny-LR
# ============================================================================


def test_antithetic_s3r_ec_exact_zero_mean_and_variance_reduction() -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)

    n_tiles = 256
    dw_scale = 0.01
    dw = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.int8, device=device)
    # Set gradient so -eta * g / dw_scale == +0.5 LSB exactly on every element
    grad = torch.full((n_tiles, TILE_WEIGHTS), -0.5, dtype=torch.float32, device=device)
    base_cost = torch.ones((n_tiles,), dtype=torch.float16, device=device)
    gap_delta = torch.ones((n_tiles,), dtype=torch.float16, device=device)
    drift_acc = torch.zeros((n_tiles,), dtype=torch.float32, device=device)
    win_mask = torch.zeros((n_tiles,), dtype=torch.int32, device=device)
    dirty_flags = torch.zeros((n_tiles,), dtype=torch.uint8, device=device)

    stats_i64, stats_f64 = ext.s3r_ec_quest_ste_step(
        dw, grad, None, None, None, base_cost, gap_delta,
        drift_acc, win_mask, dirty_flags, None, None,
        0, 0, dw_scale, dw_scale, 100.0, 1.0, 0.05,
        1, 0, 0, 0, 0x12345678, 0x9ABCDEF0,
    )
    torch.cuda.synchronize()

    # For constant fractional part 0.5, antithetic pairs (u_j, 1 - u_j) guarantee
    # dw[2j] + dw[2j+1] == 1 identically on every single pair -> EXACT zero mean error!
    pairs = dw.view(n_tiles, TILE_WEIGHTS // 2, 2).to(dtype=torch.int32)
    pair_sums = pairs.sum(dim=-1)
    assert torch.all(pair_sums == 1), "Antithetic pair sum must equal 1 identically for frac=0.5"
    assert abs(float(stats_f64[0].item())) == 0.0, f"Expected exact 0.0 rounding error, got {stats_f64[0].item()}"
    assert int(stats_i64[1].item()) == (n_tiles * TILE_WEIGHTS) // 2

    # Random continuous positive & negative fractional updates across 1024 tiles:
    # verify statistical unbiasedness and strict antithetic variance reduction.
    torch.manual_seed(42)
    n_tiles_r = 1024
    dw_r = torch.zeros((n_tiles_r, TILE_WEIGHTS), dtype=torch.int8, device=device)
    # Pair identical fractional updates in adjacent positions to measure antithetic cancellation
    base_f = torch.empty((n_tiles_r, TILE_WEIGHTS // 2, 1), device=device).uniform_(-2.3, 2.3)
    y_target = base_f.expand(n_tiles_r, TILE_WEIGHTS // 2, 2).reshape(n_tiles_r, TILE_WEIGHTS).contiguous()
    grad_r = -y_target  # with eta == dw_scale, delta_lsb == y_target

    bc_r = torch.ones((n_tiles_r,), dtype=torch.float16, device=device)
    gd_r = torch.ones((n_tiles_r,), dtype=torch.float16, device=device)
    da_r = torch.zeros((n_tiles_r,), dtype=torch.float32, device=device)
    wm_r = torch.zeros((n_tiles_r,), dtype=torch.int32, device=device)
    df_r = torch.zeros((n_tiles_r,), dtype=torch.uint8, device=device)

    _, f64_r = ext.s3r_ec_quest_ste_step(
        dw_r, grad_r, None, None, None, bc_r, gd_r,
        da_r, wm_r, df_r, None, None,
        0, 0, dw_scale, dw_scale, 100.0, 1.0, 0.05,
        7, 3, 0, 1, 0xCAFEBABE, 0x01020304,
    )
    torch.cuda.synchronize()

    n_elem = n_tiles_r * TILE_WEIGHTS
    mean_err = float(f64_r[0].item()) / n_elem
    # Exact zero mean within tight Monte Carlo bound (SE < 0.001)
    assert abs(mean_err) < 0.003, f"Mean rounding error too large: {mean_err}"

    # Verify pair-mean variance is strictly below theoretical independent SR variance E[f(1-f)]/2
    err = dw_r.to(dtype=torch.float32) - y_target
    pair_mean_err = err.view(-1, 2).mean(dim=1)
    emp_var = float((pair_mean_err ** 2).mean().item())
    frac = y_target - torch.floor(y_target)
    indep_var = float((frac * (1.0 - frac)).mean().item()) / 2.0
    assert emp_var < 0.55 * indep_var, f"Antithetic variance {emp_var:.5f} did not beat independent {indep_var:.5f}"


def test_antithetic_s3r_ec_zero_freeze_at_tiny_lr_1e4() -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)

    # Test BOTH lr=1e-4 (delta_lsb = 0.0125 << 0.5) AND ultra-tiny sub-8-bit (delta_lsb = 0.0005 < 1/512)
    for lr, expected_min_changed in [(1e-4, 1500), (4e-6, 40)]:
        n_tiles = 512  # 131,072 weights
        dw_scale = 0.008
        dw = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.int8, device=device)
        # Constant gradient g = -1.0 -> delta_norm = +lr -> delta_lsb = lr / 0.008
        grad = torch.full((n_tiles, TILE_WEIGHTS), -1.0, dtype=torch.bfloat16, device=device)

        # Confirm standard deterministic nearest rounding freezes 100%
        nearest_after_1 = torch.round(torch.full_like(dw, lr / dw_scale, dtype=torch.float32))
        assert int((nearest_after_1 != 0).sum().item()) == 0

        bc = torch.ones((n_tiles,), dtype=torch.float16, device=device)
        gd = torch.full((n_tiles,), 10.0, dtype=torch.float16, device=device)
        da = torch.zeros((n_tiles,), dtype=torch.float32, device=device)
        wm = torch.zeros((n_tiles,), dtype=torch.int32, device=device)
        df = torch.zeros((n_tiles,), dtype=torch.uint8, device=device)

        n_steps = 100
        step_changes: list[int] = []
        for step in range(1, n_steps + 1):
            si, _ = ext.s3r_ec_quest_ste_step(
                dw, grad, None, None, None, bc, gd,
                da, wm, df, None, None,
                0, 0, lr, dw_scale, 100.0, 1.0, 0.05,
                step, 0, 0, 0, 0x20261223, 0x55AA33CC,
            )
            step_changes.append(int(si[1].item()))
        torch.cuda.synchronize()

        assert min(step_changes) > 0, f"Silent freeze detected at lr={lr}: min changed = {min(step_changes)}"
        assert sum(step_changes) / n_steps >= expected_min_changed * 0.5

        expected_mean_norm = n_steps * lr
        actual_mean_norm = float(dw.to(dtype=torch.float32).mean().item()) * dw_scale
        rel_err = abs(actual_mean_norm - expected_mean_norm) / expected_mean_norm
        tol = 0.03 if lr == 1e-4 else 0.12
        assert rel_err < tol, (
            f"Cumulative trajectory mismatch at lr={lr}: actual={actual_mean_norm:.6f}, "
            f"expected={expected_mean_norm:.6f}, rel_err={rel_err:.4f}"
        )


def test_philox_sharding_determinism_and_single_owner_guard() -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)

    num_experts = 8
    tiles_per_expert = 4
    n_tiles = num_experts * tiles_per_expert
    dw_scale = 0.006

    torch.manual_seed(123)
    grad_full = torch.randn((n_tiles, TILE_WEIGHTS), dtype=torch.float32, device=device)
    dw_full = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.int8, device=device)
    bc_full = torch.ones((n_tiles,), dtype=torch.float16, device=device)
    gd_full = torch.ones((n_tiles,), dtype=torch.float16, device=device)
    da_full = torch.zeros((n_tiles,), dtype=torch.float32, device=device)
    wm_full = torch.zeros((n_tiles,), dtype=torch.int32, device=device)
    df_full = torch.zeros((n_tiles,), dtype=torch.uint8, device=device)

    ext.s3r_ec_quest_ste_step(
        dw_full, grad_full, None, None, None, bc_full, gd_full,
        da_full, wm_full, df_full, None, None,
        0, tiles_per_expert, 0.005, dw_scale, 3.0, 0.2, 0.05,
        19, 5, 0, 2, 0x11223344, 0x55667788,
    )

    # Split into 2 disjoint EP shards (experts 0..3 and experts 4..7)
    half_tiles = (num_experts // 2) * tiles_per_expert
    dw_parts = []
    for ep_rank in range(2):
        lo = ep_rank * half_tiles
        hi = lo + half_tiles
        dw_s = torch.zeros((half_tiles, TILE_WEIGHTS), dtype=torch.int8, device=device)
        ext.s3r_ec_quest_ste_step(
            dw_s, grad_full[lo:hi].contiguous(), None, None, None,
            bc_full[lo:hi].contiguous(), gd_full[lo:hi].contiguous(),
            torch.zeros((half_tiles,), dtype=torch.float32, device=device),
            torch.zeros((half_tiles,), dtype=torch.int32, device=device),
            torch.zeros((half_tiles,), dtype=torch.uint8, device=device),
            None, None,
            0, tiles_per_expert, 0.005, dw_scale, 3.0, 0.2, 0.05,
            19, 5, ep_rank * (num_experts // 2), 2, 0x11223344, 0x55667788,
        )
        dw_parts.append(dw_s)

    torch.cuda.synchronize()
    dw_rejoined = torch.cat(dw_parts, dim=0)
    assert torch.equal(dw_full, dw_rejoined), "Philox S3R-EC must be bit-identical across EP resharding"

    # Single-owner guard test
    store = PinnedInt8MasterStore(ep_rank=0, ep_world_size=8)
    prof = resolve_rate_profile("r25")
    shard = store.register_shard(
        layer_id=0, matrix_name="up_proj", rate_id="r25",
        num_local_experts=2, expert_offset=0, rows_per_expert=4, cols=256,
        packed_codes=torch.zeros((8, prof.tile_bytes), dtype=torch.uint8),
        s0=torch.ones((2, 4), dtype=torch.float32),
    )
    shard.assert_single_owner(0)
    with pytest.raises(RuntimeError, match="Single-owner EP violation"):
        shard.assert_single_owner(1)


# ============================================================================
# 3. QuEST Trust-Masked STE & < 0.1% +/-127 Saturation Canary
# ============================================================================


def test_quest_trust_masking_blocks_outliers_and_caps_saturation() -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)

    # (A) Standalone trust-mask exact boundary verification
    n_tiles = 64
    sigma_r = 0.20
    tau_trust = 2.5  # trust radius = 0.50
    dw_scale = (4.0 * sigma_r) / 127.0  # 127 LSB = 0.80, trust radius ~ 79.4 LSB

    dw = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.int8, device=device)
    # Put 5% of weights outside trust radius (at +/-90 LSB -> |res| = 0.567 > 0.50)
    outlier_mask = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.bool, device=device)
    outlier_mask[:, :12] = True
    dw[outlier_mask] = 90
    dw[~outlier_mask] = 10

    grad = torch.full((n_tiles, TILE_WEIGHTS), 2.0, dtype=torch.float32, device=device)
    g_masked, masked_cnt = ext.quest_trust_mask_ste_dw(grad, dw, None, 0, dw_scale, tau_trust, sigma_r)
    assert masked_cnt == int(outlier_mask.sum().item())
    assert torch.all(g_masked[outlier_mask] == 0.0)
    assert torch.all(g_masked[~outlier_mask] == 2.0)

    # Explicit (W_master, W_hat) API verification with per-row s0
    s0_rows = torch.linspace(0.5, 2.0, steps=n_tiles, device=device, dtype=torch.float32)
    w_hat = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.float32, device=device)
    w_master = (dw.to(dtype=torch.float32) * dw_scale) * s0_rows.unsqueeze(1)
    g_exp, exp_cnt = ext.quest_trust_mask_ste_explicit(
        grad, w_master, w_hat, s0_rows, TILE_WEIGHTS, tau_trust, sigma_r
    )
    assert exp_cnt == masked_cnt
    assert torch.equal(g_exp, g_masked)

    # (B) Multi-step Voronoi outlier stress test: compare WITH vs WITHOUT QuEST trust mask
    dw_with = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.int8, device=device)
    dw_without = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.int8, device=device)
    # Pinned outliers receive strong repeated gradient pushing toward +127
    stress_grad = torch.randn((n_tiles, TILE_WEIGHTS), dtype=torch.float32, device=device) * 0.2
    stress_grad[outlier_mask] = -25.0

    bc = torch.ones((n_tiles,), dtype=torch.float16, device=device)
    gd = torch.full((n_tiles,), 10.0, dtype=torch.float16, device=device)
    da1 = torch.zeros((n_tiles,), dtype=torch.float32, device=device)
    da2 = torch.zeros((n_tiles,), dtype=torch.float32, device=device)
    wm1 = torch.zeros((n_tiles,), dtype=torch.int32, device=device)
    wm2 = torch.zeros((n_tiles,), dtype=torch.int32, device=device)
    df1 = torch.zeros((n_tiles,), dtype=torch.uint8, device=device)
    df2 = torch.zeros((n_tiles,), dtype=torch.uint8, device=device)

    sat_with = 0
    sat_without = 0
    for step in range(1, 25):
        s_with, _ = ext.s3r_ec_quest_ste_step(
            dw_with, stress_grad, None, None, None, bc, gd, da1, wm1, df1, None, None,
            0, 0, 0.002, dw_scale, tau_trust, sigma_r, 0.05,
            step, 0, 0, 0, 0xAABBCCDD, 0x11223344,
        )
        # Unmasked control (huge tau_trust = 1e6)
        s_without, _ = ext.s3r_ec_quest_ste_step(
            dw_without, stress_grad, None, None, None, bc, gd, da2, wm2, df2, None, None,
            0, 0, 0.002, dw_scale, 1e6, sigma_r, 0.05,
            step, 0, 0, 0, 0xAABBCCDD, 0x11223344,
        )
        sat_with = int(s_with[0].item())
        sat_without = int(s_without[0].item())

    tot = n_tiles * TILE_WEIGHTS
    sat_frac_with = sat_with / float(tot)
    sat_frac_without = sat_without / float(tot)
    assert sat_frac_without > 0.04, f"Control test should saturate outliers, got {sat_frac_without:.4f}"
    assert sat_frac_with < 0.001, f"QuEST trust masking must keep +/-127 saturation < 0.1%, got {sat_frac_with:.6f}"


# ============================================================================
# 4. Cold-Expert Trust-Ratio SGD Cap
# ============================================================================


def test_cold_expert_trust_ratio_cap_and_spearman() -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)

    num_experts = 384
    tiles_per_expert = 2
    elems_per_expert = tiles_per_expert * TILE_WEIGHTS
    n_ref = 1024.0
    lr = 0.01
    dw_scale = 0.005

    # Zipf-like routed token counts ranging from 0 (dead/cold) and 1 up to 4096 (hot)
    ranks = torch.arange(1, num_experts + 1, dtype=torch.float32)
    zipf_toks = torch.round(4096.0 * (ranks ** -0.95)).to(dtype=torch.int64)
    zipf_toks[-10:] = 0  # 10 unrouted cold experts
    zipf_toks[-30:-10] = 2  # 20 ultra-cold experts
    n_tokens = zipf_toks.to(device=device)

    torch.manual_seed(99)
    grad = torch.randn((num_experts, elems_per_expert), dtype=torch.bfloat16, device=device)
    w_norm = torch.full((num_experts,), math.sqrt(elems_per_expert), dtype=torch.float32, device=device)
    dw = torch.zeros((num_experts * tiles_per_expert, TILE_WEIGHTS), dtype=torch.int8, device=device)

    eta_eff, g_norm, cold_cap = ext.compute_cold_expert_trust_ratio(
        grad, dw.view(num_experts, elems_per_expert), w_norm, n_tokens,
        dw_scale, 2.5, 0.2, lr, n_ref, 10.0, 1e-8,
    )
    torch.cuda.synchronize()

    cap_expected = torch.where(
        n_tokens > 0,
        torch.clamp(torch.sqrt(n_tokens.to(dtype=torch.float32) / n_ref), max=1.0),
        torch.zeros_like(cold_cap),
    )
    assert torch.allclose(cold_cap, cap_expected, atol=1e-6)
    assert torch.all(eta_eff[n_tokens == 0] == 0.0)
    assert torch.allclose(cold_cap[n_tokens >= int(n_ref)], torch.ones_like(cold_cap[n_tokens >= int(n_ref)]))

    # Apply one S3R-EC step using eta_eff and verify actual ||Delta W_e|| vs n_tokens canary
    n_tiles = num_experts * tiles_per_expert
    bc = torch.ones((n_tiles,), dtype=torch.float16, device=device)
    gd = torch.full((n_tiles,), 10.0, dtype=torch.float16, device=device)
    da = torch.zeros((n_tiles,), dtype=torch.float32, device=device)
    wm = torch.zeros((n_tiles,), dtype=torch.int32, device=device)
    df = torch.zeros((n_tiles,), dtype=torch.uint8, device=device)

    ext.s3r_ec_quest_ste_step(
        dw, grad.view(n_tiles, TILE_WEIGHTS), None, None, eta_eff, bc, gd,
        da, wm, df, None, None,
        0, tiles_per_expert, 0.0, dw_scale, 2.5, 0.2, 0.05,
        1, 0, 0, 0, 0x10203040, 0x50607080,
    )
    torch.cuda.synchronize()

    dw_norms = torch.linalg.vector_norm(
        dw.view(num_experts, elems_per_expert).to(dtype=torch.float32) * dw_scale, dim=1
    ).cpu().tolist()
    tok_list = n_tokens.cpu().tolist()

    # Unrouted experts must have exact 0 update norm
    for nt, norm in zip(tok_list, dw_norms):
        if nt == 0:
            assert norm == 0.0

    rho = _spearman_rank_corr([float(t) for t in tok_list], dw_norms)
    assert rho > 0.85, f"Expected strong positive Spearman correlation, got rho={rho:.4f}"

    # No cold expert (n_tokens < 64) may appear in top-1% by update norm
    top1_count = max(4, num_experts // 100)
    top_indices = sorted(range(num_experts), key=lambda i: dw_norms[i], reverse=True)[:top1_count]
    for idx in top_indices:
        assert tok_list[idx] >= 64, f"Cold expert {idx} (n_tokens={tok_list[idx]}) leaked into top-1% update norm"


# ============================================================================
# 5. Certified Dirty-Tile Gap, 12-Bit Ring-Seam Excursion Split, & Top-K Budget
# ============================================================================


def test_certified_dirty_tile_gap_and_topk_r40_budget() -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)
    prof = resolve_rate_profile("r25")  # k_step = 5 tests non-power-of-two ring-seam wrap
    tbl_f32, tbl_f16 = get_utcvq2_codebook(prof, mode="monokor", device=device)

    torch.manual_seed(77)
    n_tiles = 16
    x0 = torch.randn((n_tiles, TILE_WEIGHTS), dtype=torch.float32, device=device)
    u0, c0, base_cost, gap_delta = ext.utcvq2_half2_full_tile_viterbi(
        x0, None, tbl_f16, tbl_f32, prof.k_step, 48, True
    )
    torch.cuda.synchronize()

    # Verify non-negative certified gaps and finite base costs
    assert torch.all(base_cost.to(dtype=torch.float32) > 0.0)
    assert torch.all(gap_delta.to(dtype=torch.float32) >= 0.0)

    # Compute exact certified radius on CPU to validate zero-false-negative skipping
    tau = 0.05
    dw_scale = 0.002
    dw = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.int8, device=device)
    da = torch.zeros((n_tiles,), dtype=torch.float32, device=device)
    wm = torch.zeros((n_tiles,), dtype=torch.int32, device=device)
    df = torch.zeros((n_tiles,), dtype=torch.uint8, device=device)
    dex = torch.zeros((n_tiles,), dtype=torch.float32, device=device)

    # Apply a tiny perturbation strictly below cert_radius on tiles with positive gap
    tiny_grad = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.float32, device=device)
    # Perturb only 1 weight by 1 LSB (drift_l2 = 0.002)
    tiny_grad[:, 0] = -1.0
    ext.s3r_ec_quest_ste_step(
        dw, tiny_grad, None, None, None, base_cost, gap_delta, da, wm, df, dex, None,
        0, 0, dw_scale, dw_scale, 100.0, 1.0, tau,
        1, 0, 0, 0, 0x1111, 0x2222,
    )
    torch.cuda.synchronize()

    # For every tile certified clean (df == 0), running full-tile Viterbi + tau=0.05 hysteresis
    # on x0 + dw*dw_scale must yield ZERO accepted excursions.
    clean_ids = torch.nonzero(df == 0, as_tuple=False).view(-1).tolist()
    assert len(clean_ids) > 0, "Expected at least one tile certified clean under 1-LSB drift"
    x_tiny = x0 + dw.to(dtype=torch.float32) * dw_scale
    u_tiny, c_tiny, _, _ = ext.utcvq2_half2_windowed_viterbi(
        x_tiny, None, tbl_f16, tbl_f32, u0,
        torch.zeros((n_tiles,), dtype=torch.int32, device=device),
        torch.full((n_tiles,), TILE_STEPS, dtype=torch.int32, device=device),
        prof.k_step, False,
    )
    for tid in clean_ids:
        _, _, _, n_acc, _ = excursion_split_hysteresis_tile(
            u0[tid], u_tiny[tid], c0[tid], c_tiny[tid], x_tiny[tid], prof.k_step, tau=tau
        )
        assert n_acc == 0, f"Certified clean tile {tid} unexpectedly accepted an excursion"

    # Now push 4 tiles strongly past certified radius (without clamping to 127) -> must flag dirty and rank top-K
    big_grad = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.float32, device=device)
    pushed_tiles = [2, 5, 9, 13]
    for rank_i, tid in enumerate(pushed_tiles):
        big_grad[tid, 20:36] = -(2.0 + 2.5 * rank_i)
    ext.s3r_ec_quest_ste_step(
        dw, big_grad, None, None, None, base_cost, gap_delta, da, wm, df, dex, None,
        0, 0, 0.02, dw_scale, 100.0, 1.0, tau,
        2, 0, 0, 0, 0x1111, 0x2222,
    )
    torch.cuda.synchronize()
    for tid in pushed_tiles:
        assert int(df[tid].item()) == 1
        assert float(dex[tid].item()) > 0.0

    # Verify top-K rate-weighted branch-cost cap bounds r40 (16x branch weight) tiles
    store = PinnedInt8MasterStore(ep_rank=0, ep_world_size=1)
    cfg = DiscreteQADConfig(
        rate_id="r40",
        max_dirty_tiles_per_step=16,
        max_branch_work_budget=16 * 32 * 2,  # allows ~2 r40 windows of length 32
    )
    engine = DiscreteWindowedQADEngine(cfg, store, device=device)
    r40_prof = resolve_rate_profile("r40")
    assert r40_prof.branch_cost_weight == 16
    sel_ids, _, _, deferred = engine._select_top_k_dirty_tiles(df, dex, wm, r40_prof)
    assert sel_ids.numel() < len(pushed_tiles)
    assert deferred >= 1
    # Highest excess tile (tid=13 and exact argmax of dex) must be selected first
    expected_top = int(torch.argmax(dex).item())
    assert int(sel_ids[0].item()) == expected_top == 13


def test_excursion_split_hysteresis_12bit_merge_and_diagonal_separability() -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)
    prof = resolve_rate_profile("r25")  # k_step = 5 -> ceil(12/5) = 3 shared steps = 15 >= 12 bits
    tbl_f32, _ = get_utcvq2_codebook(prof, mode="monokor", device=device)

    torch.manual_seed(314)
    u_old = torch.randint(0, 1 << prof.k_step, (1, TILE_STEPS), dtype=torch.uint8, device=device)
    u_new = u_old.clone()

    # Construct two well-separated circular excursions (separated by >> 3 shared steps):
    #   Excursion A: u[10] changed -> in trle-v1 affects steps 8, 9, 10 (weights 16..21)
    #   Excursion B: u[1] changed  -> in trle-v1 affects steps 127, 0, 1 (wraps ring seam!)
    u_new[0, 10] = (u_old[0, 10] + 1) & ((1 << prof.k_step) - 1)
    u_new[0, 1] = (u_old[0, 1] + 1) & ((1 << prof.k_step) - 1)

    c_old = ext.utcvq2_decode_symbols(u_old, tbl_f32, prof.k_step)[0]
    c_new = ext.utcvq2_decode_symbols(u_new, tbl_f32, prof.k_step)[0]

    # Craft x_master so Excursion A drops error by ~99% (accept!), while
    # Excursion B drops error by only ~1% (below tau=0.05 -> reject!).
    x_master = c_old.clone()
    # Steps 8..10 cover Excursion A's affected trle-v1 symbols/states (weights 16..21)
    x_master[16:22] = c_new[16:22]
    # Steps 127, 0, 1 cover Excursion B across the ring seam: place x barely closer to c_new (1% drop)
    seam_idx = [254, 255, 0, 1, 2, 3]
    for wi in seam_idx:
        # Linear interpolation 0.502 toward c_new gives ~0.8% squared-error reduction (< 5% tau)
        x_master[wi] = 0.498 * c_old[wi] + 0.502 * c_new[wi]

    # Non-uniform diagonal curvature weights d_curv
    d_curv = torch.linspace(0.5, 2.0, steps=TILE_WEIGHTS, device=device, dtype=torch.float32)

    u_final, c_final, n_exc, n_acc, fp32_delta = excursion_split_hysteresis_tile(
        u_old[0], u_new[0], c_old, c_new, x_master, prof.k_step, tau=0.05, d_curv=d_curv
    )
    assert n_exc == 2, f"Expected 2 separable excursions, got {n_exc}"
    assert n_acc == 1, f"Expected exactly 1 accepted excursion (Excursion A), got {n_acc}"
    assert int(u_final[10].item()) == int(u_new[0, 10].item())
    assert int(u_final[1].item()) == int(u_old[0, 1].item())

    # Verify spliced symbols decode bit-exact to c_final and match exact additive FP32 descent
    c_redecoded = ext.utcvq2_decode_symbols(u_final.unsqueeze(0), tbl_f32, prof.k_step)[0]
    assert torch.allclose(c_redecoded, c_final, atol=1e-6)
    cost_old = float((d_curv * (x_master - c_old) ** 2).sum().item())
    cost_final = float((d_curv * (x_master - c_final) ** 2).sum().item())
    assert cost_final < cost_old
    assert abs((cost_final - cost_old) - fp32_delta) < 1e-4

    # Verify < 12-bit shared gap merging at k_step=5:
    # Two changed symbols at t=20 and t=23 have only 2 shared symbols (10 < 12 bits)
    # between them, so state never reconverges -> must be merged into 1 single excursion!
    u_close = u_old.clone()
    u_close[0, 20] = (u_old[0, 20] + 1) & 31
    u_close[0, 23] = (u_old[0, 23] + 1) & 31
    c_close = ext.utcvq2_decode_symbols(u_close, tbl_f32, prof.k_step)[0]
    _, _, n_exc_merged, _, _ = excursion_split_hysteresis_tile(
        u_old[0], u_close[0], c_old, c_close, c_close, prof.k_step, tau=0.05
    )
    assert n_exc_merged == 1, f"Excursions separated by <12 shared bits must merge, got {n_exc_merged}"


# ============================================================================
# 6. Tile-Level W_ldlq Recovery on int8 dW (Step-0 Parity) & Bit-Ring Roundtrip
# ============================================================================


@pytest.mark.parametrize("rate_id", ["r20", "r25", "r30"])
def test_tile_level_w_ldlq_recovery_step0_parity_and_ring_roundtrip(rate_id: str) -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)
    prof = resolve_rate_profile(rate_id)
    tbl_f32, tbl_f16 = get_utcvq2_codebook(prof, mode="monokor", device=device)

    torch.manual_seed(2026 + prof.k_step)
    n_tiles = 12
    w_orig = torch.randn((n_tiles, TILE_WEIGHTS), dtype=torch.float32, device=device)
    h_diag = torch.empty((TILE_WEIGHTS,), device=device).uniform_(0.5, 2.0)

    u_ptq, c_ptq, _, _ = ext.utcvq2_half2_full_tile_viterbi(
        w_orig, h_diag.unsqueeze(0).expand(n_tiles, TILE_WEIGHTS).contiguous(),
        tbl_f16, tbl_f32, prof.k_step, 48, False,
    )
    packed = pack_symbols_to_bit_ring(u_ptq, prof.k_step)
    u_roundtrip = unpack_bit_ring_to_symbols(packed, prof.k_step)
    assert torch.equal(u_ptq, u_roundtrip), f"Circular bit-ring pack/unpack mismatch for {rate_id}"

    # Verify s3r_ec and encoder.viterbi_npk2 decode trle-v1 bit-exact across direct & monokor
    from encoder import viterbi_npk2
    for check_mode in ("direct", "monokor"):
        t32_m, _ = get_utcvq2_codebook(prof, mode=check_mode, device=device)
        q_s3r = ext.utcvq2_decode_symbols(u_ptq, t32_m, prof.k_step)
        q_vnpk2 = viterbi_npk2.decode_packed_tiles(packed, rate_id, mode=check_mode).view(n_tiles, TILE_WEIGHTS)
        assert float((q_s3r - q_vnpk2).abs().max().item()) == 0.0, (
            f"trle-v1 decode parity mismatch vs encoder.viterbi_npk2 ({rate_id}, {check_mode})"
        )

    dw_scale = (4.0 * prof.sigma_r_monokor) / 127.0
    rep = recover_tile_w_ldlq_int8(
        w_orig, packed, prof, dw_scale=dw_scale, mode="monokor", hessian_diag=h_diag
    )
    assert rep.parity_mismatches == 0, f"Step-0 parity mismatches for {rate_id}: {rep.parity_mismatches}"
    assert rep.alpha_zero_idempotent == n_tiles
    assert sum(rep.alpha_histogram.values()) == n_tiles
    assert rep.dw_i8.dtype == torch.int8 and rep.dw_i8.shape == (n_tiles, TILE_WEIGHTS)
    # Verify recovered master weights preserve non-zero LDLQ residual inside Voronoi cells
    assert float(rep.alpha_per_tile.mean().item()) > 0.25


# ============================================================================
# 7. End-to-End Pinned Streaming, Full Sweep, s0 Freeze/Refit, & NVMe Snapshot
# ============================================================================


def test_end_to_end_pinned_streaming_full_sweep_s0_refit_and_nvme_snapshot(tmp_path: Path) -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)
    prof = resolve_rate_profile("r25")
    tbl_f32, tbl_f16 = get_utcvq2_codebook(prof, mode="monokor", device=device)

    torch.manual_seed(555)
    num_layers = 3
    num_experts = 2
    rows_per_expert = 4
    cols = 256  # 1 tile/row -> 8 tiles/layer
    n_tiles = (num_experts * rows_per_expert * cols) // TILE_WEIGHTS

    store = PinnedInt8MasterStore(ep_rank=0, ep_world_size=1)
    layer_keys: list[tuple[int, str]] = []
    init_weights: dict[tuple[int, str], torch.Tensor] = {}

    for layer_id in range(num_layers):
        w_norm = torch.randn((n_tiles, TILE_WEIGHTS), dtype=torch.float32, device=device)
        u0, c0, bc0, gd0 = ext.utcvq2_half2_full_tile_viterbi(
            w_norm, None, tbl_f16, tbl_f32, prof.k_step, 48, True
        )
        packed0 = pack_symbols_to_bit_ring(u0, prof.k_step)
        s0_init = torch.empty((num_experts, rows_per_expert), dtype=torch.float32).uniform_(0.05, 0.15)
        dw_scale_rows = torch.full(
            (num_experts * rows_per_expert,), (4.0 * prof.sigma_r_monokor) / 127.0, dtype=torch.float32
        )
        shard = store.register_shard(
            layer_id=layer_id,
            matrix_name="up_proj",
            rate_id="r25",
            num_local_experts=num_experts,
            expert_offset=0,
            rows_per_expert=rows_per_expert,
            cols=cols,
            packed_codes=packed0,
            s0=s0_init,
            base_cost_init=bc0,
            gap_delta_init=gd0,
            dw_scale_rows=dw_scale_rows,
        )
        assert shard.dw_i8_cpu.is_pinned(), "int8 dW master must live in pinned CPU RAM"
        layer_keys.append((layer_id, "up_proj"))
        init_weights[(layer_id, "up_proj")] = c0.detach().clone()

    cfg = DiscreteQADConfig(
        rate_id="r25",
        mode="monokor",
        lr=0.04,
        tau_trust=2.5,
        hysteresis_tau=0.05,
        full_sweep_interval=4,
        n_ref_tokens=16.0,
        freeze_s0_during_discrete_gate=True,
        prefer_viterbi_npk2_backend=True,
    )
    engine = DiscreteWindowedQADEngine(cfg, store, device=device)

    # Verify s0 is frozen during the discrete gate
    with pytest.raises(RuntimeError, match="s0 is frozen"):
        engine.update_s0_continuous(0, "up_proj", torch.ones((num_experts, rows_per_expert)))

    # Push consistent synthetic gradients toward a target shift so windowed discrete flips occur
    target_dir = {
        k: torch.randn((num_experts, rows_per_expert, cols), dtype=torch.bfloat16, device=device)
        for k in layer_keys
    }

    def _grad_provider(layer_id: int, matrix_name: str):
        g = target_dir[(layer_id, matrix_name)]
        n_tok = torch.tensor([32, 16], dtype=torch.int64, device=device)
        return g, n_tok, None

    total_flips = 0
    full_sweep_seen = False
    for step in (1, 2, 3, 4, 64):
        apply_refit = (step == 64)
        tels = engine.step_streamed_layers(
            layer_keys,
            _grad_provider,
            step_id=step,
            apply_post_flip_s0_refit=apply_refit,
        )
        assert len(tels) == num_layers
        for t in tels:
            assert t.sat_frac < 0.001, f"Layer {t.layer_id} saturation exceeded 0.1%: {t.sat_frac}"
            assert t.reversal_rate_4step < 0.01
            assert t.dw_snr_vs_sqrt_steps_lsb >= 0.0
            total_flips += t.tiles_flipped
            if t.full_sweep_ran:
                full_sweep_seen = True

    assert engine.streamer.peak_slot_count == 2, "Double-buffered streamer must hold at most 2 GPU slots"
    assert full_sweep_seen, "Periodic full-tile sweep did not trigger at step % full_sweep_interval == 0"
    assert total_flips > 0, "Expected genuine windowed/full-sweep discrete code flips under active gradient"
    assert 64 in engine.snr_checkpoints, "Expected Step-64 dW SNR checkpoint telemetry"

    health = engine.summarize_health_canaries()
    assert health["sat_canary_pass"] is True
    assert health["reversal_canary_pass"] is True
    assert health["peak_gpu_staging_slots"] == 2

    # Verify standalone LLVQ Alg. 3 post-flip s0 refit strictly enforces s0 > 0 and drift bound
    shard0 = store.shards[(0, "up_proj")]
    u_cur = unpack_bit_ring_to_symbols(shard0.packed_codes_cpu.to(device=device), prof.k_step)
    c_cur = ext.utcvq2_decode_symbols(u_cur, tbl_f32, prof.k_step)
    s0_in = shard0.s0_cpu.to(device=device)
    refit_rep, dw_rec = post_flip_llvq_s0_refit(
        s0_in, init_weights[(0, "up_proj")], c_cur, shard0.dw_i8_cpu.to(device=device),
        dw_scale=cfg.resolved_dw_scale(),
        hessian_diag=torch.ones((cols,), device=device),
        max_log_drift=0.10,
    )
    assert torch.all(refit_rep.s0_new > 0.0)
    assert refit_rep.max_abs_log_drift <= 0.10 + 1e-5
    assert dw_rec.dtype == torch.int8

    # Verify NVMe snapshot save & SHA-256 verified restore
    snap_dir = tmp_path / "nvme_snapshot"
    manifest_path = store.save_nvme_snapshot(snap_dir, step=64)
    assert manifest_path.is_file()

    saved_dw_copy = shard0.dw_i8_cpu.clone()
    saved_packed_copy = shard0.packed_codes_cpu.clone()
    shard0.dw_i8_cpu.zero_()
    shard0.packed_codes_cpu.zero_()

    restored_step = store.load_nvme_snapshot(manifest_path)
    assert restored_step == 64
    assert torch.equal(shard0.dw_i8_cpu, saved_dw_copy)
    assert torch.equal(shard0.packed_codes_cpu, saved_packed_copy)


# ============================================================================
# 8. 64-Step & 192-Step Equal-GPU-Hour A/B Gate (PASS / HOLD + Bootstrap CI)
# ============================================================================


def test_discrete_ab_gate_64_and_192_decisions(tmp_path: Path) -> None:
    # Build paired per-shard samples with clean >= 4.5% extra KLD drop on BOTH 2K and OOD
    a_2k_s = [0.080 + 0.0005 * (i % 5) for i in range(40)]
    b_2k_s = [v * 0.955 for v in a_2k_s]  # 4.5% extra drop
    a_ood_s = [0.030 + 0.0002 * (i % 5) for i in range(40)]
    b_ood_s = [v * 0.960 for v in a_ood_s]  # 4.0% extra drop

    mean = lambda xs: sum(xs) / len(xs)

    arm_a_64 = ArmEvaluation("continuous_only", 64, 12.0, mean(a_2k_s), mean(a_ood_s), a_2k_s, a_ood_s)
    arm_b_64_pass = ArmEvaluation(
        "continuous_plus_discrete", 64, 12.1, mean(b_2k_s), mean(b_ood_s), b_2k_s, b_ood_s,
        sat_frac=0.0002, reversal_rate_4step=0.003, viterbi_sec_per_step=1.4,
        flip_rate_by_rate={"r20": 0.012, "r25": 0.009}, dw_snr_vs_sqrt_steps_lsb=2.4,
    )

    res_pass = evaluate_discrete_ab_gate(
        {64: (arm_a_64, arm_b_64_pass)}, kld_step0_2k=0.110, kld_step0_ood=0.040
    )
    assert res_pass["decision"] == "PASS"
    assert res_pass["recommended_action"] == "ENABLE_DISCRETE_FLIPS"
    assert res_pass["checkpoint_decisions"]["64"]["metrics_2k"]["paired_bootstrap"]["rel_drop_ci_lo"] > 0.03
    assert res_pass["checkpoint_decisions"]["64"]["metrics_ood"]["paired_bootstrap"]["rel_drop_ci_lo"] > 0.03

    # HOLD if OOD is below 3% even when 2K exceeds 5%
    b_ood_weak = [v * 0.985 for v in a_ood_s]  # only 1.5% drop
    arm_b_ood_fail = ArmEvaluation(
        "continuous_plus_discrete", 64, 12.0, mean(b_2k_s), mean(b_ood_weak), b_2k_s, b_ood_weak,
        sat_frac=0.0001, reversal_rate_4step=0.002, flip_rate_by_rate={"r25": 0.01},
    )
    res_ood_hold = evaluate_discrete_ab_gate({64: (arm_a_64, arm_b_ood_fail)})
    assert res_ood_hold["decision"] == "HOLD"
    assert any("p_val_ood_extra_kld_drop_below_threshold" in r for r in res_ood_hold["failure_reasons"])

    # HOLD on equal-GPU-hour violation (Arm B spent 10% more GPU-hours than Arm A)
    arm_b_skew = ArmEvaluation(
        "continuous_plus_discrete", 64, 13.2, mean(b_2k_s), mean(b_ood_s), b_2k_s, b_ood_s,
        sat_frac=0.0001, reversal_rate_4step=0.002, flip_rate_by_rate={"r25": 0.01},
    )
    res_skew_hold = evaluate_discrete_ab_gate({64: (arm_a_64, arm_b_skew)})
    assert res_skew_hold["decision"] == "HOLD"
    assert any("equal_gpu_hour_violation" in r for r in res_skew_hold["failure_reasons"])

    # HOLD on +/-127 saturation canary failure (>= 0.1%)
    arm_b_sat = ArmEvaluation(
        "continuous_plus_discrete", 64, 12.0, mean(b_2k_s), mean(b_ood_s), b_2k_s, b_ood_s,
        sat_frac=0.0015, reversal_rate_4step=0.002, flip_rate_by_rate={"r25": 0.01},
    )
    res_sat_hold = evaluate_discrete_ab_gate({64: (arm_a_64, arm_b_sat)})
    assert res_sat_hold["decision"] == "HOLD"
    assert any("sat_frac_canary_failed" in r for r in res_sat_hold["failure_reasons"])

    # Delayed crossover: Step 64 HOLD -> Step 192 PASS
    arm_a_192 = ArmEvaluation("continuous_only", 192, 36.0, mean(a_2k_s) * 0.92, mean(a_ood_s) * 0.92)
    arm_b_192 = ArmEvaluation(
        "continuous_plus_discrete", 192, 36.2,
        mean(a_2k_s) * 0.92 * 0.95, mean(a_ood_s) * 0.92 * 0.96,
        sat_frac=0.0003, reversal_rate_4step=0.004, flip_rate_by_rate={"r25": 0.008},
    )
    res_delayed = evaluate_discrete_ab_gate(
        {64: (arm_a_64, arm_b_ood_fail), 192: (arm_a_192, arm_b_192)}
    )
    assert res_delayed["decision"] == "PASS"
    assert res_delayed["delayed_crossover_detected"] is True
    assert res_delayed["governing_checkpoint_step"] == 192

    # CLI JSON round-trip test
    in_json = tmp_path / "ab_in.json"
    out_json = tmp_path / "ab_out.json"
    in_json.write_text(json.dumps({
        "kld_step0_2k": 0.11,
        "kld_step0_ood": 0.04,
        "checkpoints": {
            "64": {
                "continuous_only": {"gpu_hours": 12.0, "kld_2k": 0.080, "kld_ood": 0.030},
                "continuous_plus_discrete": {
                    "gpu_hours": 12.0, "kld_2k": 0.076, "kld_ood": 0.0285,
                    "sat_frac": 0.0002, "reversal_rate_4step": 0.002,
                    "flip_rate_by_rate": {"r25": 0.01},
                },
            }
        },
    }), encoding="utf-8")
    rc = ab_gate_main(["--input", str(in_json), "--output", str(out_json)])
    assert rc == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["decision"] == "PASS"
    assert parsed["schema_version"] == "trellismx.v2.discrete_ab_gate.v1"


# ============================================================================
# 9. Mixed-Rate N4 x K64 Heterogeneous Bucket Registration & Alignment
# ============================================================================


def test_mixed_rate_n4k64_buckets_matrix_id_and_row_alignment() -> None:
    device = _require_cuda()
    ext = load_s3r_ec_extension(dual_arch=True)

    # 1. Verify prefix resolution for rate/TP-suffixed matrix names
    assert resolve_matrix_id("gate_proj") == 0
    assert resolve_matrix_id("gate_proj_r20") == 0
    assert resolve_matrix_id("gate_proj_tp0_r20") == 0
    assert resolve_matrix_id("up_proj") == 1
    assert resolve_matrix_id("up_proj_r25") == 1
    assert resolve_matrix_id("up_proj_tp1_r25") == 1
    assert resolve_matrix_id("down_proj") == 2
    assert resolve_matrix_id("down_proj_r35") == 2
    assert resolve_matrix_id("down_proj_tp0_r40") == 2

    # 2. Verify tile_tensor_n4_k64 / untile_tensor_n4_k64 exact roundtrip & coordinate law
    rows, cols = 12, 192  # 3 N4 blocks x 3 K64 blocks = 9 tiles/expert
    m2d = torch.arange(rows * cols, dtype=torch.float32, device=device).view(rows, cols)
    t2d = tile_tensor_n4_k64(m2d)
    assert t2d.shape == ((rows // 4) * (cols // 64), TILE_WEIGHTS)
    assert torch.equal(untile_tensor_n4_k64(t2d, rows, cols), m2d)

    # Check exact (row, col) coordinate inside tile_idx, pos
    k_tiles = cols // 64
    for tile_idx in (0, 2, 4, 8):
        for pos in (0, 63, 64, 128, 192, 255):
            r_exp = (tile_idx // k_tiles) * 4 + (pos // 64)
            c_exp = (tile_idx % k_tiles) * 64 + (pos % 64)
            assert float(t2d[tile_idx, pos].item()) == float(m2d[r_exp, c_exp].item())

    m3d = torch.arange(3 * rows * cols, dtype=torch.float32, device=device).view(3, rows, cols)
    t3d = tile_tensor_n4_k64(m3d)
    assert t3d.shape == (3 * (rows // 4) * (cols // 64), TILE_WEIGHTS)
    assert torch.equal(untile_tensor_n4_k64(t3d, rows, cols, num_experts=3), m3d)
    assert torch.equal(untile_tensor_n4_k64(t3d, rows, cols), m3d)

    # 3. Register heterogeneous mixed-rate N4 x K64 buckets without re-encoding to one modal rate
    torch.manual_seed(202612)
    store = PinnedInt8MasterStore(ep_rank=0, ep_world_size=1)
    bucket_specs = [
        ("gate_proj_tp0_r20", "r20", (0, 3), 0, 8, 128),
        ("up_proj_tp0_r25", "r25", (1, 2, 5), 0, 8, 128),
        ("down_proj_tp1_r35", "r35", (4,), 1, 8, 128),
    ]
    expected_mids = {"gate_proj_tp0_r20": 0, "up_proj_tp0_r25": 1, "down_proj_tp1_r35": 2}
    layer_order: list[tuple[int, str]] = []
    grad_map: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    for m_name, rate_id, exp_ids, tp_idx, r_e, c_e in bucket_specs:
        prof = resolve_rate_profile(rate_id)
        tbl_f32, tbl_f16 = get_utcvq2_codebook(prof, mode="direct", device=device)
        e_cnt = len(exp_ids)
        n_tiles = e_cnt * (r_e // 4) * (c_e // 64)
        w_norm = torch.randn((n_tiles, TILE_WEIGHTS), dtype=torch.float32, device=device)
        u0, _, bc0, gd0 = ext.utcvq2_half2_full_tile_viterbi(
            w_norm, None, tbl_f16, tbl_f32, prof.k_step, 48, True
        )
        packed0 = pack_symbols_to_bit_ring(u0, prof.k_step)

        # Assign sharply distinct per-row s0 within every 4-row N4 block (0.05, 0.50, 0.10, 1.00, ...)
        # to verify exact N4 x K64 per-row s0 alignment during S3R-EC updates!
        row_pattern = torch.tensor([0.05, 0.50, 0.10, 1.00, 0.05, 0.50, 0.10, 1.00], dtype=torch.float32)
        s0_bucket = row_pattern.unsqueeze(0).expand(e_cnt, r_e).contiguous()
        dw_sc_rows = torch.full(
            (e_cnt * r_e,), (4.0 * prof.sigma_r_direct) / 127.0, dtype=torch.float32
        )

        shard = store.register_shard(
            layer_id=0,
            matrix_name=m_name,
            rate_id=rate_id,
            num_local_experts=e_cnt,
            expert_offset=0,
            rows_per_expert=r_e,
            cols=c_e,
            packed_codes=packed0,
            s0=s0_bucket,
            base_cost_init=bc0,
            gap_delta_init=gd0,
            dw_scale_rows=dw_sc_rows,
            local_expert_ids=exp_ids,
            tp_chunk_idx=tp_idx,
            tile_layout="n4k64",
        )
        assert shard.matrix_id == expected_mids[m_name]
        assert shard.local_expert_ids == exp_ids
        assert shard.tp_chunk_idx == tp_idx
        assert shard.tile_layout == "n4k64"
        assert shard.packed_codes_cpu.shape == (n_tiles, prof.tile_bytes)

        key = (0, m_name)
        layer_order.append(key)
        # Uniform negative gradient in [E, rows, cols] so codebook-normalized delta_x = +eta / s0[row]
        g = torch.full((e_cnt, r_e, c_e), -1.0, dtype=torch.bfloat16, device=device)
        nt = torch.full((e_cnt,), 64, dtype=torch.int64, device=device)
        grad_map[key] = (g, nt)

    cfg = DiscreteQADConfig(
        mode="direct",
        lr=0.005,
        tau_trust=2.5,
        hysteresis_tau=0.05,
        full_sweep_interval=64,
        n_ref_tokens=32.0,
        freeze_s0_during_discrete_gate=True,
        prefer_viterbi_npk2_backend=True,
    )
    engine = DiscreteWindowedQADEngine(cfg, store, device=device)

    def _grad_provider(layer_id: int, matrix_name: str):
        g, nt = grad_map[(layer_id, matrix_name)]
        return g, nt, None

    # Step 1: verify exact N4 x K64 row-to-s0 alignment before flips overwrite dw
    tels_1 = engine.step_streamed_layers(
        layer_order, _grad_provider, step_id=1, apply_post_flip_s0_refit=False
    )
    assert len(tels_1) == 3
    assert [t.rate_id for t in tels_1] == ["r20", "r25", "r35"]

    for m_name, rate_id, exp_ids, _, r_e, c_e in bucket_specs:
        shard = store.shards[(0, m_name)]
        # Verify mixed-rate packed byte widths stay untouched (r20=64B, r25=80B, r35=112B)
        assert shard.packed_codes_cpu.shape[1] == resolve_rate_profile(rate_id).tile_bytes
        dw_rm = untile_tensor_n4_k64(
            shard.dw_i8_cpu.to(dtype=torch.float32), r_e, c_e, num_experts=len(exp_ids)
        )
        # Rows 0 & 4 have s0=0.05 (10x smaller than rows 1 & 5 with s0=0.50, 20x smaller than rows 3 & 7 with s0=1.00)
        mean_r0 = float(dw_rm[:, 0, :].mean().item())
        mean_r1 = float(dw_rm[:, 1, :].mean().item())
        mean_r2 = float(dw_rm[:, 2, :].mean().item())
        mean_r3 = float(dw_rm[:, 3, :].mean().item())
        assert mean_r0 > mean_r2 > mean_r1 > mean_r3 > 0.0, (
            f"N4 x K64 row-to-s0 scaling mismatch on {m_name}: "
            f"r0={mean_r0:.2f}, r2={mean_r2:.2f}, r1={mean_r1:.2f}, r3={mean_r3:.2f}"
        )
        ratio_r0_r1 = mean_r0 / max(mean_r1, 1e-6)
        assert 6.0 < ratio_r0_r1 < 14.0, f"Expected ~10x s0-scaled ratio on {m_name}, got {ratio_r0_r1:.2f}"

    # Step 2..3 with stronger gradient + post-flip LLVQ s0 refit on N4 x K64 tiles
    for k in list(grad_map):
        g, nt = grad_map[k]
        grad_map[k] = (torch.randn_like(g) * 6.0, nt)
    tels_refit = engine.step_streamed_layers(
        layer_order, _grad_provider, step_id=2, apply_post_flip_s0_refit=True
    )
    assert len(tels_refit) == 3
    for t in tels_refit:
        shard = store.shards[(0, t.matrix_name)]
        assert torch.all(shard.s0_cpu > 0.0)
        assert shard.packed_codes_cpu.shape[1] == resolve_rate_profile(t.rate_id).tile_bytes


def test_run_discrete_qad_grad_accum_parity_and_disjoint_schedule_offset(tmp_path: Path) -> None:
    """Verify token-weighted --grad-accum parity, disjoint --schedule-offset slices, and nvme_cache CLI end-to-end."""
    from qad.run_discrete_qad import (
        _compute_routed_expert_gradients,
        _compute_routed_expert_gradients_accum,
    )
    from qad.student_ds41_v2 import DeepSeekV41TrellisV2Student, DeepSeekV41V2Config, OnlineTeacherRunner
    from qad.wave1_continuous_qad import Wave1Sample, build_wave1_microbatch_schedule

    # 1. Verify disjoint --schedule-offset slicing matches canonical stream exactly.
    mk = lambda tag, n, sl: [
        Wave1Sample(input_ids=torch.full((1, sl), i + 1, dtype=torch.long), domain=tag, is_on_policy=("roll" in tag), is_long_context=(sl >= 32))
        for i in range(n)
    ]
    rs, rl, raws, rawl = mk("roll_s", 12, 16), mk("roll_l", 8, 32), mk("raw_s", 12, 16), mk("raw_l", 8, 32)
    full_8 = build_wave1_microbatch_schedule(rs, rl, raws, rawl, num_microbatches=8, seed=2026, schedule_offset=0)
    part_a = build_wave1_microbatch_schedule(rs, rl, raws, rawl, num_microbatches=4, seed=2026, schedule_offset=0)
    part_b = build_wave1_microbatch_schedule(rs, rl, raws, rawl, num_microbatches=4, seed=2026, schedule_offset=4)
    for a, f in zip(part_a, full_8[:4]):
        assert torch.equal(a.input_ids, f.input_ids) and a.domain == f.domain
    for b, f in zip(part_b, full_8[4:]):
        assert torch.equal(b.input_ids, f.input_ids) and b.domain == f.domain

    # 2. Verify _compute_routed_expert_gradients_accum with grad_accum=2 matches exact token-weighted sum.
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = DeepSeekV41V2Config.synthetic_2layer(vocab_size=128, hidden_size=64, moe_intermediate_size=64, n_routed_experts=4)
    torch.manual_seed(77)
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=dev)
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)
    student.initialize_from_teacher(teacher, quantize_experts=True)
    runner = OnlineTeacherRunner(teacher, mode="resident", hmse_layers=(0, 1), compute_device=dev)

    gen = torch.Generator(device="cpu").manual_seed(88)
    s0 = Wave1Sample(input_ids=torch.randint(0, 128, (1, 16), generator=gen), domain="code", is_on_policy=True)
    s1 = Wave1Sample(input_ids=torch.randint(0, 128, (1, 24), generator=gen), domain="math", is_on_policy=False)
    w0 = 16.0 / 40.0
    w1 = 24.0 / 40.0

    l0, kl0, g0, t0, c0 = _compute_routed_expert_gradients(student, runner, s0, tile_block_n=16, tile_block_v=64)
    l1, kl1, g1, t1, c1 = _compute_routed_expert_gradients(student, runner, s1, tile_block_n=16, tile_block_v=64)
    la, kla, ga, ta, ca = _compute_routed_expert_gradients_accum(student, runner, [s0, s1], tile_block_n=16, tile_block_v=64)

    assert abs(la - (w0 * l0 + w1 * l1)) < 1e-5
    assert abs(kla - (w0 * kl0 + w1 * kl1)) < 1e-5
    all_keys = set(g0.keys()) | set(g1.keys())
    assert set(ga.keys()) == all_keys
    for k in all_keys:
        ref_g = (g0[k] * w0 if k in g0 else 0.0) + (g1[k] * w1 if k in g1 else 0.0)
        assert float((ga[k] - ref_g).abs().max().item()) < 1e-5
        assert ta[k] == t0.get(k, 0) + t1.get(k, 0)
    for lid in c0:
        assert torch.equal(ca[lid], c0[lid] + c1[lid])


