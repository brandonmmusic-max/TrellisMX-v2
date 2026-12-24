"""Verification and benchmark suite for procedural-npk2 half2 CurveTQ Viterbi kernels.

Verifies across all 5 constant-U=4096 rates (r20..r40, L=16..20) and both
codeword modes (locked primary direct bit_mode=0 and secondary monokor bit_mode=1):
  1. Bit-exact full-table parity across all 2^{L_r} states + locked golden vectors
     against encoder.npk2_ref_oracle.
  2. Direct bit-exact trle-v1 parity with encoder.npk2_ref_oracle.decode_tiles_e4m3
     and decode_tiles_f32.
  3. Relative MSE excess < 1e-4 vs exact FP32 Halo-Wrap reference on closed
     circular rings (both unweighted and worst-case 1000x / 1e-6..1e4 CurveTQ d_t).
  4. Halo-Wrap (W=48) optimality vs exact all-4,096-start-state circular DP at U=4096.
  5. 100% closed circular ring closure, 100% determinism across repeated runs,
     and 100% decoded-value idempotence decode(Q(decode(Q(x)))) == decode(Q(x)).
  6. CurveTQ non-uniform d_t beats unweighted Viterbi under weighted MSE
     (including broadcast [128, 2], per-tile [N, 128, 2], and explicit d_clamp=16.0).
  7. Windowed fixed-endpoint QAD re-Viterbi strictly improves or preserves objective,
     produces zero seam corruption (interior + wraparound spans), maintains 100%
     ring closure, and enforces exact excursion-split FP32 tau hysteresis.
  8. Live GPU throughput measurement (us/tile) across all 5 rates at U=4,096.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from encoder.npk2_ref_oracle import (  # noqa: E402
    build_codebook_e4m3_bytes,
    build_codebook_f32,
    decode_tiles_e4m3,
    decode_tiles_f32,
)
from encoder.npk2_spec import (  # noqa: E402
    BIT_MODE_DIRECT,
    BIT_MODE_MONOKOR,
    C_CONST,
    DEFAULT_GAIN,
    GOLDEN_VECTORS,
    LOCKED_MODE,
    M_CONST,
    verify_lock_file,
)
from encoder.viterbi_npk2 import (  # noqa: E402
    MODE_SPECS,
    RATE_SPECS,
    build_codebook_table,
    decode_packed_reference_cpu,
    decode_packed_tiles,
    load_extension,
    viterbi_circular_curvetq_fp32,
    viterbi_circular_curvetq_half2,
    viterbi_exact_all_starts_mse,
    viterbi_windowed_qad_half2,
)

ALL_RATES = ("r20", "r25", "r30", "r35", "r40")
ALL_MODES = ("direct", "monokor")


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    return torch.device("cuda:0")


def _make_gaussian_tiles(n_tiles: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((n_tiles, 128, 2), generator=gen, dtype=torch.float32).to(device)


def _make_curvetq_weights(
    n_tiles: int,
    seed: int,
    device: torch.device,
    broadcast: bool = False,
    ratio_target: float = 100.0,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shape = (128, 2) if broadcast else (n_tiles, 128, 2)
    u = torch.rand(shape, generator=gen, dtype=torch.float32)
    half_log = 0.5 * math.log(ratio_target)
    d_t = torch.exp((2.0 * u - 1.0) * half_log)
    return d_t.to(device)


def test_lock_manifest_integrity() -> None:
    """Verify spec/npk2_lock.json SHA-256 and locked codec defaults."""
    doc = verify_lock_file()
    assert doc["locked_mode"] == LOCKED_MODE == "direct"
    assert doc["bit_mode_int"] == BIT_MODE_DIRECT == 0
    assert doc["m_const"] == M_CONST == 0x61C86A4D
    assert doc["c_const"] == C_CONST == 0x85EBCA6B
    for r in ALL_RATES:
        assert MODE_SPECS["direct"].default_gains[r] == pytest.approx(DEFAULT_GAIN[r])


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("rate", ALL_RATES)
def test_codebook_table_builder_full_sweep_and_golden_vectors(rate: str, mode: str) -> None:
    """Verify bit-exact parity of GPU codebook builder over all 2^{L_r} states vs oracle."""
    device = _require_cuda()
    tbl = build_codebook_table(rate, mode=mode, device=device, use_cache=False)
    spec = RATE_SPECS[rate]
    n_entries = 1 << spec.window_bits

    assert tbl.tbl_f32.shape == (n_entries, 2)
    assert tbl.tbl_f16.shape == (n_entries, 2)
    assert tbl.tbl_h2x4.shape == (n_entries // 4, 4)
    assert tbl.tbl_e4m3.shape == (n_entries, 2)

    e4_cpu = tbl.tbl_e4m3.cpu()
    bm = BIT_MODE_DIRECT if mode == "direct" else BIT_MODE_MONOKOR
    assert tuple(e4_cpu[0].tolist()) == GOLDEN_VECTORS[(bm, 0)]
    assert tuple(e4_cpu[1].tolist()) == GOLDEN_VECTORS[(bm, 1)]

    ref_e4 = build_codebook_e4m3_bytes(
        rate, bit_mode=bm, m_const=tbl.M_const, c_const=tbl.C_const, as_torch=True
    )
    ref_f32 = build_codebook_f32(
        rate, bit_mode=bm, m_const=tbl.M_const, c_const=tbl.C_const, as_torch=True
    )
    assert torch.equal(e4_cpu, ref_e4)
    assert torch.equal(tbl.tbl_f32.cpu(), ref_f32)
    assert torch.equal(tbl.tbl_f16.cpu(), ref_f32.to(torch.float16))

    packed_h = tbl.tbl_h2x4.cpu().view(torch.float16).view(n_entries // 4, 8)
    expected_16 = (ref_f32 * 16.0).to(torch.float16).view(n_entries // 4, 4, 2)
    expected_packed = torch.stack(
        [
            expected_16[:, 0, 0], expected_16[:, 1, 0],
            expected_16[:, 0, 1], expected_16[:, 1, 1],
            expected_16[:, 2, 0], expected_16[:, 3, 0],
            expected_16[:, 2, 1], expected_16[:, 3, 1],
        ],
        dim=1,
    )
    assert torch.equal(packed_h, expected_packed)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("rate", ALL_RATES)
def test_circular_half2_vs_fp32_precision_and_oracle_trle_parity(rate: str, mode: str) -> None:
    """Verify <1e-4 rel MSE vs FP32, 100% closure, and bit-exact trle-v1 oracle parity."""
    device = _require_cuda()
    n_tiles = 128
    x = _make_gaussian_tiles(n_tiles, seed=20261223, device=device)

    res_h2 = viterbi_circular_curvetq_half2(x, rate, mode=mode)
    res_f32 = viterbi_circular_curvetq_fp32(x, rate, mode=mode)

    spec = RATE_SPECS[rate]
    assert res_h2.packed.shape == (n_tiles, spec.tile_bytes)
    assert res_h2.q.shape == x.shape
    assert res_h2.mse.shape == (n_tiles,)
    assert res_h2.closed.shape == (n_tiles,)

    assert torch.all(res_h2.closed > 0), f"Unclosed half2 tiles at {rate}/{mode}"
    assert torch.all(res_f32.closed > 0), f"Unclosed fp32 tiles at {rate}/{mode}"

    mse_h2 = float(res_h2.mse.mean().item())
    mse_f32 = float(res_f32.mse.mean().item())
    rel_excess = (mse_h2 - mse_f32) / mse_f32
    assert rel_excess < 1e-4, (
        f"{rate}/{mode}: half2 rel_excess={rel_excess:.3e} >= 1e-4 "
        f"(mse_h2={mse_h2:.6f}, mse_f32={mse_f32:.6f})"
    )

    calc_mse = ((x.double() - res_h2.q.double()) ** 2).mean(dim=(1, 2)).float()
    assert torch.allclose(res_h2.mse, calc_mse, rtol=1e-5, atol=1e-7)

    # Direct GPU decode parity.
    q_gpu_dec, e4_gpu_dec = decode_packed_tiles(
        res_h2.packed, rate, mode=mode, return_e4m3=True
    )
    assert torch.equal(q_gpu_dec, res_h2.q)

    # Pure-Python trle-v1 reference parity + normative encoder.npk2_ref_oracle parity.
    bm = BIT_MODE_DIRECT if mode == "direct" else BIT_MODE_MONOKOR
    gain = MODE_SPECS[mode].default_gains[rate]
    q_cpu_ref, e4_cpu_ref = decode_packed_reference_cpu(
        res_h2.packed[:16], rate, mode=mode
    )
    assert torch.equal(e4_gpu_dec[:16].cpu(), e4_cpu_ref)
    assert torch.allclose(q_gpu_dec[:16].cpu(), q_cpu_ref, rtol=0.0, atol=1e-6)

    packed_np = res_h2.packed.cpu().numpy()
    oracle_e4 = decode_tiles_e4m3(packed_np, rate, bit_mode=bm).reshape(n_tiles, 128, 2)
    oracle_f32 = decode_tiles_f32(
        packed_np, rate, s0=np.float32(gain), bit_mode=bm, strict_s0=False
    ).reshape(n_tiles, 128, 2)
    assert np.array_equal(oracle_e4, e4_gpu_dec.cpu().numpy())
    assert np.allclose(oracle_f32, res_h2.q.cpu().numpy(), rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("rate", ALL_RATES)
def test_halo_wrap_vs_exact_all_4096_starts(rate: str) -> None:
    """Compare W=48 Halo-Wrap against exact all-4096-start-state circular DP at U=4096."""
    device = _require_cuda()
    n_subset = 8
    x = _make_gaussian_tiles(n_subset, seed=13579, device=device)

    res_h2 = viterbi_circular_curvetq_half2(x, rate, mode=LOCKED_MODE, w_halo=48)
    res_f32 = viterbi_circular_curvetq_fp32(x, rate, mode=LOCKED_MODE, w_halo=48)
    assert torch.all(res_h2.closed > 0)
    assert torch.all(res_f32.closed > 0)

    exact_mses = []
    for i in range(n_subset):
        s0_mse = viterbi_exact_all_starts_mse(x[i], rate, mode=LOCKED_MODE)
        exact_mses.append(float(s0_mse.min().item()))
    exact_mean = sum(exact_mses) / n_subset
    halo_mean = float(res_h2.mse.mean().item())
    fp32_mean = float(res_f32.mse.mean().item())
    assert halo_mean >= exact_mean * (1.0 - 1e-5)
    rel_gap = (halo_mean - exact_mean) / exact_mean
    assert rel_gap < 5e-3, f"{rate}: W=48 halo gap vs exact all-4096 DP = {rel_gap:.4e}"
    assert (halo_mean - fp32_mean) / fp32_mean < 1e-4


@pytest.mark.parametrize("rate", ALL_RATES)
def test_determinism_and_decoded_value_idempotence(rate: str) -> None:
    """Verify 100% run-to-run determinism and 100% decoded-value idempotence."""
    device = _require_cuda()
    n_tiles = 64
    x = _make_gaussian_tiles(n_tiles, seed=77123, device=device)

    r1 = viterbi_circular_curvetq_half2(x, rate, mode=LOCKED_MODE)
    r2 = viterbi_circular_curvetq_half2(x, rate, mode=LOCKED_MODE)
    assert torch.equal(r1.packed, r2.packed), f"Non-deterministic packed output at {rate}"
    assert torch.equal(r1.q, r2.q), f"Non-deterministic q output at {rate}"
    assert torch.equal(r1.closed, r2.closed)

    # Idempotence on decoded values: decode(Q(decode(Q(x)))) == decode(Q(x)).
    q1 = decode_packed_tiles(r1.packed, rate, mode=LOCKED_MODE)
    r_idem = viterbi_circular_curvetq_half2(q1, rate, mode=LOCKED_MODE)
    q2 = decode_packed_tiles(r_idem.packed, rate, mode=LOCKED_MODE)
    assert torch.all(r_idem.closed > 0)
    max_diff = float((q2 - q1).abs().max().item())
    assert max_diff < 1e-6, f"Decoded-value idempotence failed at {rate}: max_diff={max_diff}"
    assert float(r_idem.mse.max().item()) < 1e-10

    # Determinism and decoded-value idempotence under non-uniform CurveTQ d_t.
    d_t = _make_curvetq_weights(n_tiles, seed=88456, device=device, ratio_target=1000.0)
    rw1 = viterbi_circular_curvetq_half2(x, rate, d_t=d_t, mode=LOCKED_MODE)
    rw2 = viterbi_circular_curvetq_half2(x, rate, d_t=d_t, mode=LOCKED_MODE)
    assert torch.equal(rw1.packed, rw2.packed)
    qw1 = decode_packed_tiles(rw1.packed, rate, mode=LOCKED_MODE)
    rw_idem = viterbi_circular_curvetq_half2(qw1, rate, d_t=d_t, mode=LOCKED_MODE)
    qw2 = decode_packed_tiles(rw_idem.packed, rate, mode=LOCKED_MODE)
    assert float((qw2 - qw1).abs().max().item()) < 1e-6


@pytest.mark.parametrize("rate", ALL_RATES)
def test_curvetq_worst_case_dt_spreads_and_scale_invariance(rate: str) -> None:
    """Verify CurveTQ beats unweighted Viterbi and stays <1e-4 vs FP32 at 1000x+ d_t spreads."""
    device = _require_cuda()
    n_tiles = 64
    x = _make_gaussian_tiles(n_tiles, seed=314159, device=device)

    for broadcast, ratio_target in ((False, 1000.0), (True, 1000.0)):
        d_t = _make_curvetq_weights(
            n_tiles, seed=271828, device=device, broadcast=broadcast, ratio_target=ratio_target
        )
        res_unw = viterbi_circular_curvetq_half2(x, rate, d_t=None, mode=LOCKED_MODE)
        res_w_h2 = viterbi_circular_curvetq_half2(x, rate, d_t=d_t, mode=LOCKED_MODE)
        res_w_f32 = viterbi_circular_curvetq_fp32(x, rate, d_t=d_t, mode=LOCKED_MODE)

        assert torch.all(res_w_h2.closed > 0)
        assert torch.all(torch.isfinite(res_w_h2.mse))

        d_exp = d_t.unsqueeze(0).expand_as(x) if broadcast else d_t
        wmse_unw = float((d_exp.double() * (x.double() - res_unw.q.double()) ** 2).mean().item())
        wmse_h2 = float((d_exp.double() * (x.double() - res_w_h2.q.double()) ** 2).mean().item())
        wmse_f32 = float((d_exp.double() * (x.double() - res_w_f32.q.double()) ** 2).mean().item())

        assert wmse_h2 < 0.85 * wmse_unw, (
            f"{rate} (broadcast={broadcast}): CurveTQ wmse={wmse_h2:.6f} "
            f"did not decisively beat unweighted {wmse_unw:.6f}"
        )

        rel_ex = (wmse_h2 - wmse_f32) / wmse_f32
        assert rel_ex < 1e-4, f"{rate} (broadcast={broadcast}, 1000x d_t): rel_ex={rel_ex:.3e} >= 1e-4"

        calc_wmse = (d_exp.double() * (x.double() - res_w_h2.q.double()) ** 2).mean(dim=(1, 2)).float()
        assert torch.allclose(res_w_h2.mse, calc_wmse, rtol=1e-5, atol=1e-6)

    # Extreme 1e-6..1e4 (10^10x) LDL diagonal stress test (both unclamped and d_clamp=16.0).
    gen = torch.Generator(device="cpu").manual_seed(9090)
    u = torch.rand((n_tiles, 128, 2), generator=gen, dtype=torch.float32)
    d_extreme = (10.0 ** (-6.0 + 10.0 * u)).to(device)
    r_ext_h2 = viterbi_circular_curvetq_half2(x, rate, d_t=d_extreme, mode=LOCKED_MODE)
    r_ext_f32 = viterbi_circular_curvetq_fp32(x, rate, d_t=d_extreme, mode=LOCKED_MODE)
    assert torch.all(r_ext_h2.closed > 0)
    assert torch.all(torch.isfinite(r_ext_h2.mse))
    rel_ext = (float(r_ext_h2.mse.mean().item()) - float(r_ext_f32.mse.mean().item())) / float(
        r_ext_f32.mse.mean().item()
    )
    assert rel_ext < 1e-4, f"{rate} (1e-6..1e4 d_t): rel_ex={rel_ext:.3e} >= 1e-4"

    # Explicit d_clamp=16.0 parity check (clamping d_t/mean to [1/16, 16]).
    r_cl_h2 = viterbi_circular_curvetq_half2(x, rate, d_t=d_extreme, d_clamp=16.0, mode=LOCKED_MODE)
    r_cl_f32 = viterbi_circular_curvetq_fp32(x, rate, d_t=d_extreme, d_clamp=16.0, mode=LOCKED_MODE)
    assert torch.all(r_cl_h2.closed > 0)
    d_clamped = torch.clamp(d_extreme / d_extreme.mean(dim=(1, 2), keepdim=True), 1.0 / 16.0, 16.0)
    cmse_h2 = float((d_clamped.double() * (x.double() - r_cl_h2.q.double()) ** 2).mean().item())
    cmse_f32 = float((d_clamped.double() * (x.double() - r_cl_f32.q.double()) ** 2).mean().item())
    assert (cmse_h2 - cmse_f32) / cmse_f32 < 1e-4

    # Uniform scale invariance: 1e-4 * d vs 1.0 * d vs 1e4 * d yields bit-identical rings.
    x16 = x[:16]
    d_base = _make_curvetq_weights(16, seed=999, device=device, ratio_target=100.0)
    r_mid = viterbi_circular_curvetq_half2(x16, rate, d_t=d_base, mode=LOCKED_MODE)
    r_lo = viterbi_circular_curvetq_half2(x16, rate, d_t=d_base * 1e-4, mode=LOCKED_MODE)
    r_hi = viterbi_circular_curvetq_half2(x16, rate, d_t=d_base * 1e4, mode=LOCKED_MODE)
    assert torch.equal(r_mid.packed, r_lo.packed)
    assert torch.equal(r_mid.packed, r_hi.packed)


@pytest.mark.parametrize("rate", ALL_RATES)
def test_windowed_qad_descent_zero_seam_and_wraparound(rate: str) -> None:
    """Verify windowed QAD re-Viterbi improves/preserves MSE with zero seam jumps."""
    device = _require_cuda()
    n_tiles = 48
    x_orig = _make_gaussian_tiles(n_tiles, seed=4242, device=device)
    d_t = _make_curvetq_weights(n_tiles, seed=4343, device=device, ratio_target=25.0)
    base = viterbi_circular_curvetq_half2(x_orig, rate, d_t=d_t, mode=LOCKED_MODE)

    for t_start, t_end in ((20, 51), (114, 17)):
        win_len = ((t_end - t_start) % 128) + 1
        win_steps = [(t_start + j) % 128 for j in range(win_len)]
        win_mask = torch.zeros(128, dtype=torch.bool, device=device)
        win_mask[win_steps] = True

        gen = torch.Generator(device="cpu").manual_seed(1000 + t_start)
        delta = torch.randn(x_orig.shape, generator=gen, dtype=torch.float32).to(device) * 0.45
        x_new = x_orig.clone()
        x_new[:, win_mask, :] += delta[:, win_mask, :]

        old_wmse = (d_t.double() * (x_new.double() - base.q.double()) ** 2).mean(dim=(1, 2)).float()

        res_tau0 = viterbi_windowed_qad_half2(
            x_new, base.packed, rate, t_start=t_start, t_end=t_end, tau=0.0, d_t=d_t, mode=LOCKED_MODE
        )
        res_tau05 = viterbi_windowed_qad_half2(
            x_new, base.packed, rate, t_start=t_start, t_end=t_end, tau=0.05, d_t=d_t, mode=LOCKED_MODE
        )
        res_tau_hi = viterbi_windowed_qad_half2(
            x_new, base.packed, rate, t_start=t_start, t_end=t_end, tau=0.99, d_t=d_t, mode=LOCKED_MODE
        )

        gain = MODE_SPECS[LOCKED_MODE].default_gains[rate]
        for res in (res_tau0, res_tau05, res_tau_hi):
            assert torch.all(res.mse <= old_wmse + 1e-6)
            out_mask = ~win_mask
            assert torch.equal(res.q[:, out_mask, :], base.q[:, out_mask, :]), (
                f"{rate} [{t_start},{t_end}]: seam corruption outside window"
            )
            q_dec, e4_dec = decode_packed_tiles(res.packed, rate, mode=LOCKED_MODE, return_e4m3=True)
            assert torch.equal(q_dec, res.q)
            oracle_e4 = decode_tiles_e4m3(res.packed.cpu().numpy(), rate).reshape(n_tiles, 128, 2)
            oracle_q = decode_tiles_f32(
                res.packed.cpu().numpy(), rate, s0=np.float32(gain), strict_s0=False
            ).reshape(n_tiles, 128, 2)
            assert np.array_equal(oracle_e4, e4_dec.cpu().numpy())
            assert np.allclose(oracle_q, res.q.cpu().numpy(), rtol=0.0, atol=1e-6)

        assert float(res_tau0.mse.mean().item()) < float(old_wmse.mean().item()) * 0.85
        assert int(res_tau0.n_accepted.sum().item()) > 0
        assert int(res_tau_hi.n_accepted.sum().item()) <= int(res_tau05.n_accepted.sum().item())
        assert int(res_tau05.n_accepted.sum().item()) <= int(res_tau0.n_accepted.sum().item())


def test_windowed_excursion_split_independence_and_per_tile_spans() -> None:
    """Verify independent excursion-split tau acceptance and per-tile skip spans."""
    device = _require_cuda()
    rate = "r25"
    n_tiles = 16
    x = _make_gaussian_tiles(n_tiles, seed=5150, device=device)
    base = viterbi_circular_curvetq_half2(x, rate, mode=LOCKED_MODE)

    x_mod = base.q.clone()
    gen = torch.Generator(device="cpu").manual_seed(6060)
    big_shift = torch.randn((n_tiles, 7, 2), generator=gen).to(device) * 1.2
    tiny_shift = torch.randn((n_tiles, 7, 2), generator=gen).to(device) * 0.04
    x_mod[:, 18:25, :] += big_shift
    x_mod[:, 54:61, :] += tiny_shift

    res_t0 = viterbi_windowed_qad_half2(
        x_mod, base.packed, rate, t_start=10, win_len=64, tau=0.0, mode=LOCKED_MODE
    )
    res_t25 = viterbi_windowed_qad_half2(
        x_mod, base.packed, rate, t_start=10, win_len=64, tau=0.25, mode=LOCKED_MODE
    )

    big_changed = (res_t25.q[:, 18:25, :] != base.q[:, 18:25, :]).any(dim=(1, 2))
    assert int(big_changed.sum().item()) == n_tiles
    assert torch.equal(res_t25.q[:, :10, :], base.q[:, :10, :])
    assert torch.equal(res_t25.q[:, 74:, :], base.q[:, 74:, :])
    assert int(res_t25.n_accepted.sum().item()) <= int(res_t0.n_accepted.sum().item())

    t_starts = torch.tensor([0, 10, 115, 40] * 4, dtype=torch.int32, device=device)
    win_lens = torch.tensor([0, 24, 24, 0] * 4, dtype=torch.int32, device=device)
    res_var = viterbi_windowed_qad_half2(
        x_mod, base.packed, rate, t_start=t_starts, win_len=win_lens, tau=0.05, mode=LOCKED_MODE
    )
    skip_mask = win_lens == 0
    assert torch.equal(res_var.packed[skip_mask], base.packed[skip_mask])
    assert torch.equal(res_var.q[skip_mask], base.q[skip_mask])
    assert torch.all(res_var.n_excursions[skip_mask] == 0)
    assert torch.all(res_var.n_accepted[skip_mask] == 0)


def benchmark_all_rates(n_tiles: int = 1024, repeats: int = 5) -> Dict[str, Dict[str, float]]:
    """Measure live GPU us/tile across all 5 constant-U=4096 rates (locked primary mode)."""
    device = _require_cuda()
    load_extension()
    x = _make_gaussian_tiles(n_tiles, seed=20261223, device=device)
    d_t = _make_curvetq_weights(n_tiles, seed=20261224, device=device, ratio_target=1000.0)

    results: Dict[str, Dict[str, float]] = {}
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    for rate in ALL_RATES:
        tbl = build_codebook_table(rate, mode=LOCKED_MODE, device=device)
        base = viterbi_circular_curvetq_half2(x, rate, table=tbl)
        _ = viterbi_circular_curvetq_half2(x, rate, d_t=d_t, table=tbl)
        _ = viterbi_windowed_qad_half2(x, base.packed, rate, t_start=16, win_len=24, tau=0.05, table=tbl)
        _ = viterbi_windowed_qad_half2(x, base.packed, rate, t_start=16, win_len=48, tau=0.05, table=tbl)
        torch.cuda.synchronize()

        def _time_us_per_tile(fn) -> float:
            start_ev.record()
            for _ in range(repeats):
                fn()
            end_ev.record()
            torch.cuda.synchronize()
            ms = start_ev.elapsed_time(end_ev) / repeats
            return (ms * 1000.0) / n_tiles

        circ_unw = _time_us_per_tile(lambda: viterbi_circular_curvetq_half2(x, rate, table=tbl))
        circ_ctq = _time_us_per_tile(lambda: viterbi_circular_curvetq_half2(x, rate, d_t=d_t, table=tbl))
        win24 = _time_us_per_tile(
            lambda: viterbi_windowed_qad_half2(x, base.packed, rate, t_start=16, win_len=24, tau=0.05, table=tbl)
        )
        win48 = _time_us_per_tile(
            lambda: viterbi_windowed_qad_half2(x, base.packed, rate, t_start=16, win_len=48, tau=0.05, table=tbl)
        )

        r_h2 = viterbi_circular_curvetq_half2(x[:128], rate, table=tbl)
        r_f32 = viterbi_circular_curvetq_fp32(x[:128], rate, table=tbl)
        mse_h2 = float(r_h2.mse.mean().item())
        mse_f32 = float(r_f32.mse.mean().item())
        rel_ex = (mse_h2 - mse_f32) / mse_f32
        sqnr_db = -10.0 * math.log10(mse_h2 / float((x[:128] ** 2).mean().item()))

        rw_h2 = viterbi_circular_curvetq_half2(x[:128], rate, d_t=d_t[:128], table=tbl)
        rw_f32 = viterbi_circular_curvetq_fp32(x[:128], rate, d_t=d_t[:128], table=tbl)
        rel_ex_ctq = (float(rw_h2.mse.mean().item()) - float(rw_f32.mse.mean().item())) / float(
            rw_f32.mse.mean().item()
        )

        results[rate] = {
            "circ_unw_us": circ_unw,
            "circ_ctq_us": circ_ctq,
            "win24_us": win24,
            "win48_us": win48,
            "mse_h2": mse_h2,
            "rel_ex": rel_ex,
            "rel_ex_ctq": rel_ex_ctq,
            "sqnr_db": sqnr_db,
        }
    return results


if __name__ == "__main__":
    dev = _require_cuda()
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs)")
    print(f"Locked mode: {LOCKED_MODE} (M=0x{M_CONST:08X}, C=0x{C_CONST:08X}, U=4096)")
    bench = benchmark_all_rates(n_tiles=1024, repeats=5)
    print(
        f"{'Rate':<5} | {'SQNR(dB)':>8} | {'rel_ex(unw)':>12} | {'rel_ex(1000x)':>13} | "
        f"{'Circ(unw)':>10} | {'Circ(CTQ)':>10} | {'Win24':>8} | {'Win48':>8}"
    )
    print("-" * 98)
    for r in ALL_RATES:
        m = bench[r]
        print(
            f"{r:<5} | {m['sqnr_db']:8.3f} | {m['rel_ex']:+12.2e} | {m['rel_ex_ctq']:+13.2e} | "
            f"{m['circ_unw_us']:7.2f} us | {m['circ_ctq_us']:7.2f} us | "
            f"{m['win24_us']:5.2f} us | {m['win48_us']:5.2f} us"
        )
