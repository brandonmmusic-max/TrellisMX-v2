"""Block LDLQ quantizer with CurveTQ, LLVQ Alg. 3, and Parallel Coupled W2.

Implements the TrellisMX v2 (procedural NPK 2.0 / UTCVQ2-E4M3) weight
quantization core:
1. Bit-exact circular tail-biting bit-ring packer/unpacker and UTCVQ2-E4M3
   codebook (monokor primary and direct fallback) across r20..r40 with constant
   U=4,096 states via L_r = 12 + k_step and 16B-aligned tiles (64..128 B).
2. Clean mockable Viterbi backend bridge to ``encoder.viterbi_npk2`` plus a
   vectorized closed-ring reference Viterbi fallback supporting CurveTQ
   diagonal curvature branch-metric weighting ``d_t``.
3. Block LDLQ right-to-left error feedback with LLVQ Alg. 3 per-block spherical
   norm retraction and post-encode Hessian-metric closed-form ``s0`` projection:
   ``s0_i* = (w_hat_i^T H w_i) / (w_hat_i^T H w_hat_i + lam)``.
4. Parallel Coupled W2 targeting ``Y_0 = f_e(X_0)`` from quantized-FC1
   intermediates ``A_q = SwiGLU_cap10(W_gate_hat X_0, W_up_hat X_0)`` with a
   globally shuffled domain-stratified 85/15 held-out margin guard
   (``nse_cpl < 0.98 * nse_std``), held-out guarded per-expert
   ``beta_e in [0.85, 1.15]`` folded cleanly into ``s0_down``, and an optional
   symmetric covariance augmentation hook ``H_e = H(X_0) + gamma * H(X_q \\ R_0)``.
"""

from __future__ import annotations

import importlib
import inspect
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .allocate_3matrix_dp import RATES_V2
from .hessian_capture import (
    block_ldl_factorize,
    invert_fc2_weight,
    rotate_fc2_input,
    rotate_fc2_weight,
    rotate_hessian,
)
from .npk2_spec import (
    BIT_MODE as LOCKED_BIT_MODE_INT,
    C_CONST,
    CODEC_NAME as CODEC_LABEL_V2,
    CODEC_VARIANT as LOCKED_CODEC_VARIANT,
    DEFAULT_GAIN as LOCKED_DEFAULT_GAIN,
    DEFAULT_GAIN_MONOKOR,
    DISPLAY_NAME as DISPLAY_NAME_V2,
    K_STEP as _SPEC_K_STEP,
    L_WINDOW as _SPEC_L_WINDOW,
    LAYOUT_VERSION,
    LOCKED_MODE,
    M_CONST,
    PAL_HB16,
    RING_BITS as _SPEC_RING_BITS,
    S0_FP16_MIN_NORMAL as FP16_MIN_NORMAL,
    SCHEMA_VERSION as SCHEMA_VERSION_V3,
    STATE_BITS,
    TILE_BYTES as _SPEC_TILE_BYTES,
    TILE_STEPS,
    TILE_WEIGHTS,
    U_STATES as NUM_STATES,
    VECTOR_DIM,
)

FP16_MAX_FINITE: float = 65504.0
CURVETQ_MIN_RATIO: float = 1.0 / 16.0
CURVETQ_MAX_RATIO: float = 16.0

K_STEP_BY_RATE: dict[str, int] = dict(_SPEC_K_STEP)
WINDOW_L_BY_RATE: dict[str, int] = dict(_SPEC_L_WINDOW)
RING_BITS_BY_RATE: dict[str, int] = dict(_SPEC_RING_BITS)
TILE_BYTES_BY_RATE: dict[str, int] = dict(_SPEC_TILE_BYTES)

M_CONST_BY_MODE: dict[str, int] = {
    "direct": M_CONST,
    "monokor": M_CONST,
}
VARIANT_BY_MODE: dict[str, str] = {
    "direct": "utcvq2-direct-u4096",
    "monokor": "utcvq2-monokor-u4096",
}

# Silicon-verified UTCVQ2-E4M3 unit-Gaussian optimal gains by bit_mode and rate.
GAIN_BY_MODE: dict[str, dict[str, float]] = {
    "direct": dict(LOCKED_DEFAULT_GAIN),
    "monokor": dict(DEFAULT_GAIN_MONOKOR),
}

ViterbiFn = Callable[
    [torch.Tensor, str, torch.Tensor | None, str],
    tuple[torch.Tensor, torch.Tensor],
]


@dataclass(frozen=True)
class MatrixQuantResult:
    """Quantized matrix output from block LDLQ + LLVQ Alg. 3."""

    rate: str
    bit_mode: str
    ring_k_stride: int
    packed_tiles_u8: torch.Tensor     # [n_tiles, TILE_BYTES[rate]] uint8
    q_raw_f32: torch.Tensor           # [N_out, K] float32 (raw decoded E4M3 values)
    s0_fp16: torch.Tensor             # [N_out] float16
    s0_fp32: torch.Tensor             # [N_out] float32 (pre-FP16 closed-form projection)
    dequant_f32: torch.Tensor         # [N_out, K] float32 = s0_fp16.float()[:, None] * q_raw_f32
    hessian_err_before_s0: float
    hessian_err_after_s0: float
    max_retract_ratio: float
    mean_retract_ratio: float


@dataclass(frozen=True)
class CoupledW2Result:
    """Result of Parallel Coupled W2 quantization with held-out 85/15 guard."""

    quant: MatrixQuantResult
    w_down_logical_hat: torch.Tensor  # [H, I] float32 (exact decoded logical weight incl. beta_e)
    used_coupled: bool
    guard_reason: str
    nse_std_val: float
    nse_cpl_val: float
    nse_selected_before_beta: float
    nse_final_val: float
    margin_ratio: float
    min_val_tokens: int
    beta_e: float
    beta_accepted: bool
    n_fit: int
    n_val: int
    cov_aug_gamma: float


def validate_rate(rate: str) -> None:
    if rate not in K_STEP_BY_RATE:
        raise ValueError(f"unsupported rate {rate!r}; expected one of {RATES_V2}")


def validate_bit_mode(bit_mode: str) -> None:
    if bit_mode not in M_CONST_BY_MODE:
        raise ValueError(f"unsupported bit_mode {bit_mode!r}; expected 'monokor' or 'direct'")


@lru_cache(maxsize=4)
def e4m3fn_lut_f32() -> torch.Tensor:
    """Exact 256-entry OCP FP8 E4M3FN byte-to-float32 lookup table."""
    vals = []
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 7
        if e == 15 and m == 7:
            v = float("nan")
        elif e == 0:
            v = math.ldexp(float(m), -9)
        else:
            v = math.ldexp(1.0 + m / 8.0, e - 7)
        vals.append(-v if s else v)
    return torch.tensor(vals, dtype=torch.float32)


@lru_cache(maxsize=32)
def _build_utcvq2_codebook_cpu(
    rate: str,
    bit_mode: str,
    m_const: int,
    c_const: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_rate(rate)
    validate_bit_mode(bit_mode)
    L = WINDOW_L_BY_RATE[rate]
    n_entries = 1 << L
    m_u64 = np.uint64(int(m_const) & 0xFFFFFFFF)
    c_u64 = np.uint64(int(c_const) & 0xFFFFFFFF)
    pal = np.array(PAL_HB16, dtype=np.uint8)

    w = np.arange(n_entries, dtype=np.uint64)
    h = ((w * m_u64 + c_u64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    u0 = ((h >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    u1 = ((h >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8)
    u_pair = np.stack((u0, u1), axis=1)  # [2^L, 2]

    if bit_mode == "monokor":
        is_neg = u_pair < 128
        sgn = np.where(is_neg, np.uint8(0x80), np.uint8(0x00))
        mag7 = np.where(is_neg, (127 - u_pair).astype(np.uint8), (u_pair - 128).astype(np.uint8))
        hb = pal[(mag7 >> np.uint8(3)) & np.uint8(0xF)]
        m2 = (mag7 >> np.uint8(1)) & np.uint8(0x3)
        e4m3_bytes = (sgn | hb | m2).astype(np.uint8)
    else:
        hb = pal[(u_pair >> np.uint8(2)) & np.uint8(0xF)]
        e4m3_bytes = (hb | (u_pair & np.uint8(0x83))).astype(np.uint8)

    lut_np = e4m3fn_lut_f32().numpy()
    table_f32 = torch.from_numpy(lut_np[e4m3_bytes].astype(np.float32, copy=True))
    table_u8 = torch.from_numpy(e4m3_bytes.copy())
    return table_f32, table_u8


def build_utcvq2_codebook(
    rate: str,
    *,
    bit_mode: str = "direct",
    m_const: int | None = None,
    c_const: int = C_CONST,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(table_f32 [2^L, 2], table_e4m3_u8 [2^L, 2])`` for UTCVQ2-E4M3."""
    mc = M_CONST_BY_MODE[bit_mode] if m_const is None else (int(m_const) & 0xFFFFFFFF)
    cc = int(c_const) & 0xFFFFFFFF
    f32_cpu, u8_cpu = _build_utcvq2_codebook_cpu(rate, bit_mode, mc, cc)
    dev = torch.device(device)
    if dev.type == "cpu":
        return f32_cpu, u8_cpu
    return f32_cpu.to(dev), u8_cpu.to(dev)


def validate_s0_fp16(s0: torch.Tensor, *, name: str = "s0") -> torch.Tensor:
    """Validate that FP16 per-row scales ``s0`` are finite, strictly positive, and non-subnormal."""
    if s0.dtype != torch.float16:
        raise TypeError(f"{name} must be float16, got {s0.dtype}")
    s_f32 = s0.detach().to(torch.float32)
    if not torch.all(torch.isfinite(s_f32)):
        raise ValueError(f"{name} contains NaN or Inf values")
    if bool((s_f32 <= 0.0).any().item()):
        raise ValueError(f"{name} contains non-positive values (min={float(s_f32.min().item()):.3e})")
    if bool((s_f32 < FP16_MIN_NORMAL).any().item()):
        raise ValueError(
            f"{name} contains FP16 subnormal values < 2^-14 (min={float(s_f32.min().item()):.3e})"
        )
    return s0


def clamp_s0_fp16(s0_f32: torch.Tensor, *, fallback_s0: torch.Tensor | None = None) -> torch.Tensor:
    """Clamp positive FP32 scales strictly into FP16 normal range ``[2^-14, 65504]`` and cast to FP16."""
    s = s0_f32.detach().to(torch.float32)
    bad = (~torch.isfinite(s)) | (s < FP16_MIN_NORMAL)
    if fallback_s0 is not None and bool(bad.any().item()):
        fb = fallback_s0.detach().to(device=s.device, dtype=torch.float32).abs().clamp(FP16_MIN_NORMAL, FP16_MAX_FINITE)
        s = torch.where(bad, fb, s)
    s = s.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE)
    out = s.to(torch.float16)
    validate_s0_fp16(out)
    return out


def normalize_curvetq_weights(
    d_tiles: torch.Tensor,
    *,
    min_ratio: float = CURVETQ_MIN_RATIO,
    max_ratio: float = CURVETQ_MAX_RATIO,
) -> torch.Tensor:
    """Tile-normalize CurveTQ curvature weights and clamp to ``[1/16, 16]`` for half2 stability."""
    d_f = d_tiles.detach().to(torch.float32).clamp_min(1e-12)
    mean_d = d_f.mean(dim=-1, keepdim=True).clamp_min(1e-12)
    return (d_f / mean_d).clamp(min=min_ratio, max=max_ratio)


def pack_circular_ring(symbols: torch.Tensor, rate: str) -> torch.Tensor:
    """Pack step symbols ``[..., 128]`` into TRLE (``trle-v1``) little-endian limbs ``[..., TILE_BYTES]`` uint8.

    In TRLE layout (``trle-v1``, time-reversed little-endian limbs), symbol ``symbols[..., t']``
    (``t' in 0..127``, ``k_step`` bits) occupies bits ``[t' * k_step, (t' + 1) * k_step)``
    of the contiguous ``N_bits``-bit little-endian integer stored as little-endian
    ``uint32`` words (equivalent to LSB-first bit order per byte).
    """
    validate_rate(rate)
    if symbols.shape[-1] != TILE_STEPS:
        raise ValueError(f"symbols last dim must be {TILE_STEPS}, got {symbols.shape[-1]}")
    k_step = K_STEP_BY_RATE[rate]
    n_bytes = TILE_BYTES_BY_RATE[rate]
    prefix = symbols.shape[:-1]
    sym_i64 = symbols.reshape(-1, TILE_STEPS).to(torch.int64)
    if sym_i64.numel() > 0:
        if int(sym_i64.min().item()) < 0 or int(sym_i64.max().item()) >= (1 << k_step):
            raise ValueError(f"symbols out of range [0, {(1 << k_step) - 1}] for rate {rate}")

    bit_shifts = torch.arange(k_step, device=sym_i64.device, dtype=torch.int64)
    bits = ((sym_i64.unsqueeze(-1) >> bit_shifts) & 1).reshape(-1, n_bytes, 8)
    byte_shifts = torch.arange(8, device=sym_i64.device, dtype=torch.int64)
    packed = (bits << byte_shifts).sum(dim=-1).to(torch.uint8)
    return packed.reshape(*prefix, n_bytes).contiguous()


def unpack_circular_ring_words(packed: torch.Tensor, rate: str) -> torch.Tensor:
    """Extract canonical ``L_r``-bit circular transition words ``w[t']`` under TRLE (``trle-v1``).

    Treats ``packed`` as little-endian ``uint32`` limbs ``u32[0 .. n_words - 1]``
    and extracts for each step ``t' in 0..127`` the ``L_r`` contiguous bits
    starting at ``pos = t' * k_step`` via ``((lo | (hi << 32)) >> (pos & 31)) & mask``
    with ``hi = u32[(word_idx + 1) % n_words]``, matching SM120 ``shf.r.wrap.b32``
    with zero shift-by-32 wrap hazard.
    """
    validate_rate(rate)
    k_step = K_STEP_BY_RATE[rate]
    L = WINDOW_L_BY_RATE[rate]
    n_bytes = TILE_BYTES_BY_RATE[rate]
    n_words = n_bytes // 4
    if packed.dtype != torch.uint8 or packed.shape[-1] != n_bytes:
        raise ValueError(
            f"packed must be uint8 with last dim {n_bytes} for {rate}, got {packed.dtype} {tuple(packed.shape)}"
        )

    prefix = packed.shape[:-1]
    flat_u8 = packed.reshape(-1, n_words, 4).to(torch.int64)
    u32 = (
        flat_u8[..., 0]
        | (flat_u8[..., 1] << 8)
        | (flat_u8[..., 2] << 16)
        | (flat_u8[..., 3] << 24)
    )  # [N, n_words] unsigned 32-bit values in int64

    t_prime = torch.arange(TILE_STEPS, device=flat_u8.device, dtype=torch.int64)
    pos = t_prime * k_step
    w_idx = pos >> 5
    next_w_idx = (w_idx + 1) % n_words
    bit_off = pos & 31

    lo = u32[:, w_idx]
    hi = u32[:, next_w_idx]
    mask = (1 << L) - 1
    words = (((lo | (hi << 32)) >> bit_off[None, :]) & mask).to(torch.int32)
    return words.reshape(*prefix, TILE_STEPS).contiguous()


def decode_tiles_npk2(
    packed: torch.Tensor,
    rate: str,
    *,
    bit_mode: str = "direct",
    m_const: int | None = None,
    c_const: int = C_CONST,
) -> torch.Tensor:
    """Decode packed circular tail-biting tiles ``[..., TILE_BYTES]`` to raw E4M3 FP32 ``[..., 256]``."""
    validate_rate(rate)
    validate_bit_mode(bit_mode)
    words = unpack_circular_ring_words(packed, rate)
    table_f32, _ = build_utcvq2_codebook(
        rate,
        bit_mode=bit_mode,
        m_const=m_const,
        c_const=c_const,
        device=packed.device,
    )
    vals = table_f32[words.to(torch.long)]  # [..., 128, 2]
    return vals.reshape(*packed.shape[:-1], TILE_WEIGHTS).contiguous()


def _tail_step_constraint(t: int, k_step: int) -> tuple[int, int, int]:
    """Return ``(n_free_hi_bits, n_fixed_lo_bits, s_start_rshift)`` for circular closure at step ``t``."""
    n_bits = TILE_STEPS * k_step
    tail_start = n_bits - STATE_BITS
    step_start = t * k_step
    step_end = (t + 1) * k_step
    ov_start = max(step_start, tail_start)
    if ov_start >= step_end:
        return k_step, 0, 0
    n_fixed = step_end - ov_start
    n_free = k_step - n_fixed
    rshift = n_bits - step_end
    return n_free, n_fixed, rshift


def _run_closed_beam_viterbi_single_start(
    x_pairs: torch.Tensor,         # [N, 128, 2] float32
    d_pairs: torch.Tensor,         # [N, 128, 2] float32
    codebook_scaled: torch.Tensor, # [2^L, 2] float32
    k_step: int,
    s_start: int,
    beam_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run vectorized deterministic beam Viterbi with exact circular closure ``s[128] == s_start``."""
    device = x_pairs.device
    n_tiles = x_pairs.shape[0]
    n_sym = 1 << k_step
    state_mask = NUM_STATES - 1
    c0_tbl = codebook_scaled[:, 0]
    c1_tbl = codebook_scaled[:, 1]
    all_u = torch.arange(n_sym, device=device, dtype=torch.int64)

    # Beam state per tile: active_states [N, B_cur], active_costs [N, B_cur]
    active_states = torch.full((n_tiles, 1), s_start, dtype=torch.int64, device=device)
    active_costs = torch.zeros((n_tiles, 1), dtype=torch.float32, device=device)

    # Traceback storage: parent_beam_idx [128, N, B_step], chosen_u [128, N, B_step]
    bp_parent: list[torch.Tensor] = []
    bp_sym: list[torch.Tensor] = []

    tile_arange = torch.arange(n_tiles, device=device, dtype=torch.int64)[:, None]

    for t in range(TILE_STEPS):
        # TRLE (trle-v1) time-reversed stepping: t=0..127 targets ring step t' = 127 - t.
        t_prime = TILE_STEPS - 1 - t
        n_free, n_fixed, rshift = _tail_step_constraint(t, k_step)
        if n_fixed == 0:
            allowed_u = all_u
        else:
            fixed_val = (s_start >> rshift) & ((1 << n_fixed) - 1)
            if n_free == 0:
                allowed_u = torch.tensor([fixed_val], dtype=torch.int64, device=device)
            else:
                hi = torch.arange(1 << n_free, device=device, dtype=torch.int64)
                allowed_u = (hi << n_fixed) | fixed_val

        n_allowed = allowed_u.numel()
        b_cur = active_states.shape[1]

        # Transitions: [N, B_cur, n_allowed]
        w = (active_states.unsqueeze(-1) << k_step) | allowed_u[None, None, :]
        next_s = w & state_mask
        c0 = c0_tbl[w]
        c1 = c1_tbl[w]
        x0 = x_pairs[:, t_prime, 0][:, None, None]
        x1 = x_pairs[:, t_prime, 1][:, None, None]
        d0 = d_pairs[:, t_prime, 0][:, None, None]
        d1 = d_pairs[:, t_prime, 1][:, None, None]
        branch = d0 * (x0 - c0).square() + d1 * (x1 - c1).square()
        cand_costs = active_costs.unsqueeze(-1) + branch

        flat_costs = cand_costs.reshape(n_tiles, b_cur * n_allowed)
        flat_next_s = next_s.reshape(n_tiles, b_cur * n_allowed)
        flat_parent = (
            torch.arange(b_cur, device=device, dtype=torch.int64)[None, :, None]
            .expand(n_tiles, b_cur, n_allowed)
            .reshape(n_tiles, b_cur * n_allowed)
        )
        flat_sym = allowed_u[None, None, :].expand(n_tiles, b_cur, n_allowed).reshape(n_tiles, b_cur * n_allowed)

        # Keep top-K lowest-cost transitions per tile, deduplicating identical next_s
        # so survivor slots are not wasted on duplicate states.
        k_keep = min(beam_width, flat_costs.shape[1])
        if flat_costs.shape[1] > k_keep:
            # Stable deterministic tie-breaking by small lexicographic bias on index order.
            order = torch.argsort(flat_costs, dim=1, stable=True)
            sorted_s = flat_next_s.gather(1, order)
            # Fast vectorized dedup: penalize duplicates in sorted order by checking against
            # all earlier positions only when k_keep is small, or scatter-min on full U=4096.
            if n_tiles * NUM_STATES <= 2_000_000:
                best_state_cost = torch.full((n_tiles, NUM_STATES), float("inf"), dtype=torch.float32, device=device)
                best_state_cost.scatter_reduce_(
                    1, flat_next_s, flat_costs, reduce="amin", include_self=True
                )
                # Keep only candidates that match their state's minimum cost, keeping the first tie.
                min_for_cand = best_state_cost.gather(1, sorted_s)
                sorted_c = flat_costs.gather(1, order)
                # Mark first occurrence of each state in sorted order via state-seen mask.
                is_best = sorted_c <= (min_for_cand + 1e-12)
                # Assign huge cost to non-best so top-k picks distinct winning states.
                # For exact dedup of exact ties on the same state, use unique-state scatter.
                idx_pos = torch.arange(flat_costs.shape[1], device=device, dtype=torch.int64)[None, :].expand(n_tiles, -1)
                first_pos = torch.full((n_tiles, NUM_STATES), flat_costs.shape[1], dtype=torch.int64, device=device)
                first_pos.scatter_reduce_(1, sorted_s, idx_pos, reduce="amin", include_self=True)
                is_first = idx_pos == first_pos.gather(1, sorted_s)
                keep_mask = is_best & is_first
                masked_costs = torch.where(keep_mask, sorted_c, torch.full_like(sorted_c, float("inf")))
                top_val, top_pos = torch.topk(masked_costs, k=k_keep, dim=1, largest=False, sorted=True)
                sel = order.gather(1, top_pos)
                # Guard against fewer than k_keep unique reachable states (e.g., final closing steps).
                valid_count = int(torch.isfinite(top_val).any(dim=0).sum().item())
                valid_count = max(1, valid_count)
                sel = sel[:, :valid_count]
            else:
                sel = order[:, :k_keep]
        else:
            sel = torch.argsort(flat_costs, dim=1, stable=True)

        active_states = flat_next_s.gather(1, sel)
        active_costs = flat_costs.gather(1, sel)
        bp_parent.append(flat_parent.gather(1, sel))
        bp_sym.append(flat_sym.gather(1, sel))

    # Final step must close at s_start; choose lowest-cost slot with active_states == s_start.
    closed_mask = active_states == s_start
    if not bool(closed_mask.any(dim=1).all().item()):
        raise RuntimeError("circular tail-biting closure invariant violated")
    final_costs = torch.where(closed_mask, active_costs, torch.full_like(active_costs, float("inf")))
    best_slot = torch.argmin(final_costs, dim=1)
    best_total_cost = final_costs[torch.arange(n_tiles, device=device), best_slot]

    symbols = torch.empty((n_tiles, TILE_STEPS), dtype=torch.int64, device=device)
    cur_slot = best_slot
    for t in range(TILE_STEPS - 1, -1, -1):
        t_prime = TILE_STEPS - 1 - t
        symbols[:, t_prime] = bp_sym[t][tile_arange[:, 0], cur_slot]
        cur_slot = bp_parent[t][tile_arange[:, 0], cur_slot]
    return symbols, best_total_cost


def reference_viterbi_npk2_tiles(
    tiles_norm: torch.Tensor,
    rate: str,
    curvature_weights: torch.Tensor | None = None,
    bit_mode: str = "direct",
    *,
    m_const: int | None = None,
    c_const: int = C_CONST,
    beam_width: int = 32,
    start_states: Sequence[int] = (0, 1365),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-ring UTCVQ2-E4M3 reference Viterbi encoder with CurveTQ weighting.

    Produces 100% valid, closed circular tail-biting ``procedural-npk2`` tiles
    in TRLE layout (``trle-v1``) whose ``decode_tiles_npk2``
    reconstruction is bit-identical to the returned ``q_raw_f32``.
    """
    validate_rate(rate)
    validate_bit_mode(bit_mode)
    if tiles_norm.ndim != 2 or tiles_norm.shape[1] != TILE_WEIGHTS:
        raise ValueError(f"tiles_norm must have shape [N, 256], got {tuple(tiles_norm.shape)}")
    n_tiles = tiles_norm.shape[0]
    device = tiles_norm.device
    k_step = K_STEP_BY_RATE[rate]
    gain = GAIN_BY_MODE[bit_mode][rate]

    table_f32, _ = build_utcvq2_codebook(
        rate,
        bit_mode=bit_mode,
        m_const=m_const,
        c_const=c_const,
        device=device,
    )
    codebook_scaled = table_f32 * gain
    x_pairs = tiles_norm.to(torch.float32).reshape(n_tiles, TILE_STEPS, 2)

    if curvature_weights is None:
        d_pairs = torch.ones_like(x_pairs)
    else:
        if curvature_weights.shape != tiles_norm.shape:
            raise ValueError(
                f"curvature_weights shape {tuple(curvature_weights.shape)} != {tuple(tiles_norm.shape)}"
            )
        d_norm = normalize_curvetq_weights(curvature_weights.to(device=device))
        d_pairs = d_norm.reshape(n_tiles, TILE_STEPS, 2)

    best_symbols = None
    best_costs = None
    for s0 in start_states:
        s0_masked = int(s0) & (NUM_STATES - 1)
        syms, costs = _run_closed_beam_viterbi_single_start(
            x_pairs,
            d_pairs,
            codebook_scaled,
            k_step,
            s0_masked,
            beam_width=max(1, min(int(beam_width), NUM_STATES)),
        )
        if best_symbols is None or best_costs is None:
            best_symbols = syms
            best_costs = costs
        else:
            better = costs < best_costs
            best_costs = torch.where(better, costs, best_costs)
            best_symbols = torch.where(better[:, None], syms, best_symbols)

    assert best_symbols is not None
    packed = pack_circular_ring(best_symbols, rate)
    q_raw = decode_tiles_npk2(packed, rate, bit_mode=bit_mode, m_const=m_const, c_const=c_const)
    return packed, q_raw


def _msb_packed_to_trle_packed(packed_msb: torch.Tensor, rate: str) -> torch.Tensor:
    """Convert canonical MSB-first ring bytes ``u_enc[0..127]`` into TRLE ``trle-v1`` bytes."""
    k_step = K_STEP_BY_RATE[rate]
    n_bytes = TILE_BYTES_BY_RATE[rate]
    n_bits = RING_BITS_BY_RATE[rate]
    flat = packed_msb.reshape(-1, n_bytes).to(torch.int64)
    byte_shifts = torch.arange(7, -1, -1, device=flat.device, dtype=torch.int64)
    bits = ((flat.unsqueeze(-1) >> byte_shifts) & 1).reshape(-1, TILE_STEPS, k_step)
    sym_shifts = torch.arange(k_step - 1, -1, -1, device=flat.device, dtype=torch.int64)
    u_enc = (bits << sym_shifts).sum(dim=-1)  # [N, 128]
    u_trle = torch.flip(u_enc, dims=[-1])
    return pack_circular_ring(u_trle, rate).reshape(*packed_msb.shape[:-1], n_bytes)


def _adapt_external_viterbi_module(
    vmod: Any,
    *,
    m_const: int | None = None,
    c_const: int = C_CONST,
) -> ViterbiFn | None:
    """Adapt ``encoder.viterbi_npk2`` public CUDA entrypoint into the ``trle-v1`` ViterbiFn interface."""
    fn_h2 = getattr(vmod, "viterbi_circular_curvetq_half2", None)
    if callable(fn_h2):
        def _adapter_h2(
            tiles_norm: torch.Tensor,
            rate: str,
            curvature_weights: torch.Tensor | None,
            bit_mode: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not tiles_norm.is_cuda:
                return reference_viterbi_npk2_tiles(
                    tiles_norm,
                    rate,
                    curvature_weights=curvature_weights,
                    bit_mode=bit_mode,
                    m_const=m_const,
                    c_const=c_const,
                )
            mc = M_CONST_BY_MODE[bit_mode] if m_const is None else (int(m_const) & 0xFFFFFFFF)
            cc = int(c_const) & 0xFFFFFFFF
            gain = GAIN_BY_MODE[bit_mode][rate]
            # Feed time-reversed steps to MSB-first encoder so flipping symbols gives bit-exact TRLE.
            x_rev = tiles_norm.to(torch.float32).reshape(-1, TILE_STEPS, 2).flip(1).reshape(-1, TILE_WEIGHTS).contiguous()
            d_rev = None
            if curvature_weights is not None:
                d_norm = normalize_curvetq_weights(curvature_weights)
                d_rev = d_norm.reshape(-1, TILE_STEPS, 2).flip(1).reshape(-1, TILE_WEIGHTS).contiguous()
            res = fn_h2(
                x_rev,
                rate,
                gain=gain,
                d_t=d_rev,
                mode=bit_mode,
                M_const=mc,
                C_const=cc,
            )
            packed_trle = _msb_packed_to_trle_packed(res.packed, rate)
            q_raw = decode_tiles_npk2(packed_trle, rate, bit_mode=bit_mode, m_const=mc, c_const=cc)
            return packed_trle, q_raw

        return _adapter_h2

    for fn_name in (
        "viterbi_npk2_tiles",
        "viterbi_encode_tiles",
        "encode_tiles_npk2",
        "quantize_tiles_npk2",
        "quantize_tiles",
    ):
        fn = getattr(vmod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            params = sig.parameters

            def _adapter(
                tiles_norm: torch.Tensor,
                rate: str,
                curvature_weights: torch.Tensor | None,
                bit_mode: str,
                _fn: Callable[..., Any] = fn,
                _params: Mapping[str, inspect.Parameter] = params,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                kwargs: dict[str, Any] = {}
                if "curvature_weights" in _params:
                    kwargs["curvature_weights"] = curvature_weights
                elif "curvature" in _params:
                    kwargs["curvature"] = curvature_weights
                elif "d_t" in _params:
                    kwargs["d_t"] = curvature_weights
                if "bit_mode" in _params:
                    kwargs["bit_mode"] = bit_mode
                out = _fn(tiles_norm, rate, **kwargs)
                if isinstance(out, tuple) and len(out) >= 2:
                    packed, q_out = out[0], out[1]
                    if packed.dtype == torch.uint8 and packed.shape[-1] == TILE_BYTES_BY_RATE[rate]:
                        return packed, q_out.to(torch.float32)
                raise TypeError(f"unexpected return format from encoder.viterbi_npk2.{fn_name}")

            return _adapter
    return None


def resolve_viterbi_backend(
    viterbi_fn: ViterbiFn | None = None,
    *,
    prefer_external: bool = True,
    m_const: int | None = None,
    c_const: int = C_CONST,
    ref_beam_width: int = 32,
    ref_start_states: Sequence[int] = (0, 1365),
) -> ViterbiFn:
    """Resolve Viterbi tile quantizer: explicit mock -> ``encoder.viterbi_npk2`` -> reference."""
    if viterbi_fn is not None:
        return viterbi_fn
    if prefer_external:
        for mod_name in ("encoder.viterbi_npk2", ".viterbi_npk2"):
            try:
                vmod = importlib.import_module(mod_name, package=__package__)
                adapted = _adapt_external_viterbi_module(vmod, m_const=m_const, c_const=c_const)
                if adapted is not None:
                    return adapted
            except ImportError:
                continue

    def _ref(
        tiles_norm: torch.Tensor,
        rate: str,
        curvature_weights: torch.Tensor | None,
        bit_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return reference_viterbi_npk2_tiles(
            tiles_norm,
            rate,
            curvature_weights=curvature_weights,
            bit_mode=bit_mode,
            m_const=m_const,
            c_const=c_const,
            beam_width=ref_beam_width,
            start_states=ref_start_states,
        )

    return _ref


def retract_block_spherical_norm(
    w_blk: torch.Tensor,
    w_ref: torch.Tensor,
    *,
    strength: float = 1.0,
    max_ratio: float = 2.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LLVQ Alg. 3 per-block spherical norm retraction with smooth log-tanh bounds.

    Contracts LDLQ-compensated rows back toward the reference block norm
    ``w_blk <- w_blk * (||w_ref|| / ||w_blk||)`` with smooth bounding inside
    ``(1 / max_ratio, max_ratio)`` so norm drift cannot push weights outside
    the E4M3 dynamic range and near-zero blocks never blow up.

    Returns:
        ``(w_retracted, applied_scale_per_row)``.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if max_ratio <= 1.0:
        raise ValueError(f"max_ratio must be > 1.0, got {max_ratio}")

    blk_f = w_blk.to(torch.float32)
    ref_f = w_ref.to(torch.float32)
    if strength == 0.0:
        ones = torch.ones(blk_f.shape[0], dtype=torch.float32, device=blk_f.device)
        return blk_f, ones

    ref_norm = torch.linalg.norm(ref_f, dim=-1)
    blk_norm = torch.linalg.norm(blk_f, dim=-1)
    active = (ref_norm > eps) & (blk_norm > eps)

    safe_ref = torch.where(active, ref_norm, torch.ones_like(ref_norm))
    safe_blk = torch.where(active, blk_norm, torch.ones_like(blk_norm))
    log_r = torch.log(safe_ref / safe_blk)
    max_log = math.log(max_ratio)
    smooth_ratio = torch.exp(max_log * torch.tanh(log_r / max_log))
    ratio = torch.where(active, smooth_ratio, torch.ones_like(smooth_ratio))
    eff_scale = (1.0 - strength) + strength * ratio
    return blk_f * eff_scale[:, None], eff_scale


def project_s0_hessian_metric(
    W: torch.Tensor,
    Q_raw: torch.Tensor,
    H: torch.Tensor,
    *,
    lam: float = 1e-8,
) -> tuple[torch.Tensor, float, float]:
    """LLVQ Alg. 3 closed-form Hessian-metric per-row scale projection.

    Computes ``s0_i* = (w_hat_i^T H w_i) / (w_hat_i^T H w_hat_i + lam)`` in
    float64 across all rows of ``W`` (`[N_out, K]`) and raw quantized rows
    ``Q_raw`` (`[N_out, K]`).

    Returns:
        ``(s0_star_f32 [N_out], hessian_err_unit_scale, hessian_err_projected)``.
    """
    if lam < 0.0 or not math.isfinite(lam):
        raise ValueError(f"lam must be finite and non-negative, got {lam}")
    W64 = W.detach().to(torch.float64)
    Q64 = Q_raw.detach().to(torch.float64)
    H64 = 0.5 * (H.detach().to(torch.float64) + H.detach().to(torch.float64).T)

    QH = Q64 @ H64
    num = (QH * W64).sum(dim=1)
    den = (QH * Q64).sum(dim=1)
    # Protect degenerate zero rows while keeping exact formula for active rows.
    s0 = torch.where(den + lam > 0.0, num / (den + lam), torch.zeros_like(num))

    err_unit = Q64 - W64
    h_err_unit = float(((err_unit @ H64) * err_unit).sum().item())
    err_proj = s0[:, None] * Q64 - W64
    h_err_proj = float(((err_proj @ H64) * err_proj).sum().item())
    return s0.to(torch.float32), h_err_unit, h_err_proj


def _validate_ring_geometry(rows: int, cols: int, ring_k_stride: int) -> int:
    if ring_k_stride not in (16, 32, 64, 128, 256):
        raise ValueError(f"ring_k_stride must be in (16, 32, 64, 128, 256), got {ring_k_stride}")
    if ring_k_stride == 128 and cols % 128 != 0:
        raise ValueError(
            f"K128 ring stride requires K % 128 == 0; got K={cols}. Use default K64 stride for TP=4."
        )
    if cols % ring_k_stride != 0:
        raise ValueError(f"cols={cols} must be divisible by ring_k_stride={ring_k_stride}")
    tile_rows = TILE_WEIGHTS // ring_k_stride
    if rows % tile_rows != 0:
        raise ValueError(f"rows={rows} must be divisible by tile_rows={tile_rows} (256 // {ring_k_stride})")
    return tile_rows


def quantize_matrix_ldlq(
    W: torch.Tensor,
    H: torch.Tensor,
    *,
    rate: str,
    bit_mode: str = "direct",
    m_const: int | None = None,
    c_const: int = C_CONST,
    ring_k_stride: int = 64,
    damp_rel: float = 0.01,
    use_curvetq: bool = True,
    retract_strength: float = 1.0,
    retract_max_ratio: float = 2.0,
    s0_proj_lam: float = 1e-8,
    viterbi_fn: ViterbiFn | None = None,
    prefer_external_viterbi: bool = True,
    ref_beam_width: int = 32,
) -> MatrixQuantResult:
    """Quantize ``W [N_out, K]`` with block LDLQ, CurveTQ, LLVQ Alg. 3 retraction, and s0 projection.

    Layout of ``packed_tiles_u8``:
    Block strips along ``K`` of width ``B = ring_k_stride`` (``n_blocks = K // B``),
    each strip partitioned along rows into ``N_out // tile_rows`` tiles of shape
    ``[tile_rows, B]`` (``tile_rows = 256 // B``), flattened row-major to 256
    weights per tile in ``[n_blocks, N_out // tile_rows, TILE_BYTES]`` reshaped to
    ``[n_tiles, TILE_BYTES]``.
    """
    validate_rate(rate)
    validate_bit_mode(bit_mode)
    if W.ndim != 2:
        raise ValueError(f"W must be 2D [N_out, K], got {tuple(W.shape)}")
    rows, cols = W.shape
    tile_rows = _validate_ring_geometry(rows, cols, ring_k_stride)
    n_blocks = cols // ring_k_stride
    tiles_per_block = rows // tile_rows
    n_bytes = TILE_BYTES_BY_RATE[rate]
    gain = GAIN_BY_MODE[bit_mode][rate]

    device = W.device
    W_f32 = W.detach().to(torch.float32)
    ldl = block_ldl_factorize(H, block_size=ring_k_stride, damp_rel=damp_rel)
    L_fb = ldl.L_block.to(device=device, dtype=torch.float32)
    D_curv = ldl.D.to(device=device, dtype=torch.float32)

    backend = resolve_viterbi_backend(
        viterbi_fn,
        prefer_external=prefer_external_viterbi,
        m_const=m_const,
        c_const=c_const,
        ref_beam_width=ref_beam_width,
    )

    # Initial per-row RMS scaling so Viterbi targets have unit RMS.
    row_rms = W_f32.square().mean(dim=1).sqrt().clamp_min(1e-8)
    s0_init = row_rms * gain

    packed_blocks = torch.empty((n_blocks, tiles_per_block, n_bytes), dtype=torch.uint8, device=device)
    q_raw = torch.empty((rows, cols), dtype=torch.float32, device=device)
    err = torch.zeros((rows, cols), dtype=torch.float32, device=device)

    retract_ratios: list[torch.Tensor] = []

    # Right-to-left block LDLQ sweep.
    for b in range(n_blocks - 1, -1, -1):
        j0 = b * ring_k_stride
        j1 = j0 + ring_k_stride
        w_ref = W_f32[:, j0:j1]

        if j1 < cols:
            w_comp = w_ref - err[:, j1:] @ L_fb[j1:, j0:j1]
        else:
            w_comp = w_ref

        w_ret, r_scale = retract_block_spherical_norm(
            w_comp,
            w_ref,
            strength=retract_strength,
            max_ratio=retract_max_ratio,
        )
        retract_ratios.append(r_scale)

        w_norm = w_ret / row_rms[:, None]
        tiles_in = w_norm.reshape(tiles_per_block, tile_rows, ring_k_stride).reshape(tiles_per_block, TILE_WEIGHTS)

        if use_curvetq:
            d_blk = D_curv[j0:j1]
            # Weight each tile entry by exact LDL diagonal curvature d_t and row scale^2,
            # tile-normalized and clamped to [1/16, 16] for half2 Viterbi stability.
            row_sq = row_rms.square().reshape(tiles_per_block, tile_rows, 1)
            d_raw = (row_sq * d_blk[None, None, :]).reshape(tiles_per_block, TILE_WEIGHTS)
            d_tiles = normalize_curvetq_weights(d_raw)
        else:
            d_tiles = None

        packed_b, q_raw_b = backend(tiles_in, rate, d_tiles, bit_mode)
        packed_blocks[b] = packed_b
        q_blk = q_raw_b.reshape(tiles_per_block, tile_rows, ring_k_stride).reshape(rows, ring_k_stride)
        q_raw[:, j0:j1] = q_blk

        w_hat_blk = s0_init[:, None] * q_blk
        err[:, j0:j1] = w_hat_blk - w_ref

    # Measure pre-projection Hessian error using initial RMS*gain scales.
    W64 = W_f32.to(torch.float64)
    H64 = 0.5 * (H.detach().to(device=device, dtype=torch.float64) + H.detach().to(device=device, dtype=torch.float64).T)
    err_init = s0_init.to(torch.float64)[:, None] * q_raw.to(torch.float64) - W64
    h_err_before = float(((err_init @ H64) * err_init).sum().item())

    # Post-encode LLVQ Alg. 3 Hessian-metric closed-form s0 scale projection.
    # Absorb gain[r] directly into FP16 s0 and enforce strict s0 >= 2^-14 (reject zero/subnormal/NaN).
    s0_proj_f32, _h_unit, h_err_after = project_s0_hessian_metric(W_f32, q_raw, H64, lam=s0_proj_lam)
    s0_fp16 = clamp_s0_fp16(s0_proj_f32, fallback_s0=s0_init)
    dequant = (s0_fp16.to(torch.float32)[:, None] * q_raw).contiguous()

    all_ratios = torch.cat(retract_ratios, dim=0)
    return MatrixQuantResult(
        rate=rate,
        bit_mode=bit_mode,
        ring_k_stride=ring_k_stride,
        packed_tiles_u8=packed_blocks.reshape(n_blocks * tiles_per_block, n_bytes).contiguous(),
        q_raw_f32=q_raw.contiguous(),
        s0_fp16=s0_fp16.contiguous(),
        s0_fp32=s0_proj_f32.contiguous(),
        dequant_f32=dequant,
        hessian_err_before_s0=h_err_before,
        hessian_err_after_s0=h_err_after,
        max_retract_ratio=float(all_ratios.max().item()),
        mean_retract_ratio=float(all_ratios.mean().item()),
    )


def unpack_matrix_q_raw(
    packed_tiles_u8: torch.Tensor,
    *,
    rows: int,
    cols: int,
    rate: str,
    bit_mode: str = "direct",
    m_const: int | None = None,
    c_const: int = C_CONST,
    ring_k_stride: int = 64,
) -> torch.Tensor:
    """Decode ``packed_tiles_u8`` back into the exact ``[rows, cols]`` raw E4M3 FP32 matrix."""
    tile_rows = _validate_ring_geometry(rows, cols, ring_k_stride)
    n_blocks = cols // ring_k_stride
    tiles_per_block = rows // tile_rows
    expected_tiles = n_blocks * tiles_per_block
    if packed_tiles_u8.shape[0] != expected_tiles:
        raise ValueError(f"expected {expected_tiles} tiles for ({rows}, {cols}), got {packed_tiles_u8.shape[0]}")
    decoded = decode_tiles_npk2(packed_tiles_u8, rate, bit_mode=bit_mode, m_const=m_const, c_const=c_const)
    blk = decoded.reshape(n_blocks, tiles_per_block, tile_rows, ring_k_stride)
    # Permute [n_blocks, tiles_per_block, tile_rows, ring_k_stride] -> [tiles_per_block, tile_rows, n_blocks, ring_k_stride]
    return blk.permute(1, 2, 0, 3).contiguous().reshape(rows, cols)


def swiglu_cap10(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """DeepSeek-V4.1 SwiGLU with cap ``gate <= limit`` and ``-limit <= up <= limit``."""
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    if swiglu_limit > 0.0:
        g = g.clamp(max=swiglu_limit)
        u = u.clamp(min=-swiglu_limit, max=swiglu_limit)
    return F.silu(g) * u


def domain_stratified_split(
    num_tokens: int,
    *,
    domains: Sequence[str | int] | np.ndarray | None = None,
    fit_fraction: float = 0.85,
    seed: int = 0x20261223,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build globally shuffled, domain-stratified 85/15 fit and held-out index splits."""
    if num_tokens < 2:
        raise ValueError(f"need at least 2 tokens for fit/val split, got {num_tokens}")
    if not 0.0 < fit_fraction < 1.0:
        raise ValueError(f"fit_fraction must be in (0, 1), got {fit_fraction}")

    rng = np.random.default_rng(seed)
    if domains is None:
        perm = rng.permutation(num_tokens)
        n_fit = max(1, min(num_tokens - 1, int(math.floor(fit_fraction * num_tokens))))
        fit_idx = perm[:n_fit]
        val_idx = perm[n_fit:]
    else:
        dom_arr = np.asarray(domains)
        if dom_arr.shape != (num_tokens,):
            raise ValueError(f"domains length {dom_arr.shape} != ({num_tokens},)")
        fit_parts: list[np.ndarray] = []
        val_parts: list[np.ndarray] = []
        # Deterministic sorted unique domain traversal.
        unique_doms = sorted(set(dom_arr.tolist()), key=str)
        for d in unique_doms:
            idx = np.flatnonzero(dom_arr == d)
            idx = rng.permutation(idx)
            n_d = idx.shape[0]
            if n_d == 1:
                fit_parts.append(idx)
            else:
                n_fit_d = max(1, min(n_d - 1, int(round(fit_fraction * n_d))))
                fit_parts.append(idx[:n_fit_d])
                val_parts.append(idx[n_fit_d:])
        if not val_parts:
            # Degenerate all-singleton domains: fall back to global split.
            perm = rng.permutation(num_tokens)
            n_fit = max(1, min(num_tokens - 1, int(math.floor(fit_fraction * num_tokens))))
            fit_idx = perm[:n_fit]
            val_idx = perm[n_fit:]
        else:
            fit_idx = rng.permutation(np.concatenate(fit_parts))
            val_idx = rng.permutation(np.concatenate(val_parts))

    return torch.from_numpy(fit_idx.astype(np.int64)), torch.from_numpy(val_idx.astype(np.int64))


def augment_hessian_symmetric(
    H_base: torch.Tensor,
    X_extra: torch.Tensor | None = None,
    *,
    gamma: float = 0.0,
    weights_extra: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric PSD covariance augmentation hook ``H_e = H(X_0) + gamma * H(X_q \\ R_0)``.

    Defaults to ``gamma = 0.0`` (returns symmetrized ``H_base`` unchanged).
    """
    if gamma < 0.0 or not math.isfinite(gamma):
        raise ValueError(f"gamma must be finite and non-negative, got {gamma}")
    H64 = 0.5 * (H_base.detach().to(torch.float64) + H_base.detach().to(torch.float64).T)
    if gamma == 0.0 or X_extra is None or X_extra.shape[0] == 0:
        return H64
    if X_extra.ndim != 2 or X_extra.shape[1] != H64.shape[0]:
        raise ValueError(
            f"X_extra must have shape [N_extra, {H64.shape[0]}], got {tuple(X_extra.shape)}"
        )
    xe = X_extra.detach().to(device=H64.device, dtype=torch.float64)
    if weights_extra is None:
        w = torch.ones(xe.shape[0], dtype=torch.float64, device=H64.device)
    else:
        w = weights_extra.detach().to(device=H64.device, dtype=torch.float64).reshape(-1).clamp_min(0.0)
        if w.numel() != xe.shape[0] or float(w.sum().item()) <= 0.0:
            raise ValueError("weights_extra must match X_extra rows and have positive sum")
    H_extra = ((xe * w[:, None]).T @ xe) / float(w.sum().item())
    H_extra = 0.5 * (H_extra + H_extra.T)
    return 0.5 * ((H64 + gamma * H_extra) + (H64 + gamma * H_extra).T)


def _weighted_nse(
    y_pred: torch.Tensor,
    y_target: torch.Tensor,
    weights: torch.Tensor,
) -> float:
    w64 = weights.to(device=y_pred.device, dtype=torch.float64).reshape(-1)
    diff_sq = (y_pred.to(torch.float64) - y_target.to(torch.float64)).square().sum(dim=-1)
    ref_sq = y_target.to(torch.float64).square().sum(dim=-1)
    num = float((w64 * diff_sq).sum().item())
    den = float((w64 * ref_sq).sum().item())
    return float(num / max(den, 1e-12))


def encode_coupled_w2_expert(
    X_0: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    W_gate_hat: torch.Tensor,
    W_up_hat: torch.Tensor,
    *,
    rate_down: str,
    down_svh: torch.Tensor,
    down_in_signs: torch.Tensor,
    hidden_block: int = 512,
    inter_block: int = 128,
    ring_k_stride: int = 64,
    bit_mode: str = "direct",
    m_const: int | None = None,
    c_const: int = C_CONST,
    swiglu_limit: float = 10.0,
    token_weights: torch.Tensor | None = None,
    domains: Sequence[str | int] | np.ndarray | None = None,
    fit_fraction: float = 0.85,
    split_seed: int = 0x20261223,
    margin_ratio: float = 0.98,
    min_val_tokens: int = 256,
    ridge_rel: float = 0.05,
    damp_rel: float = 0.01,
    beta_bounds: tuple[float, float] = (0.85, 1.15),
    beta_guard_ratio: float = 0.999,
    cov_aug_gamma: float = 0.0,
    A_extra: torch.Tensor | None = None,
    A_extra_weights: torch.Tensor | None = None,
    use_curvetq: bool = True,
    retract_strength: float = 1.0,
    s0_proj_lam: float = 1e-8,
    viterbi_fn: ViterbiFn | None = None,
    prefer_external_viterbi: bool = True,
    ref_beam_width: int = 32,
) -> CoupledW2Result:
    """Quantize expert ``W_down`` via Parallel Coupled W2 with 85/15 held-out guard.

    Compares standard LDLQ on ``W_down`` against Parallel Coupled W2 targeting
    teacher output ``Y_0 = SwiGLU_cap10(W_gate X_0, W_up X_0) @ W_down^T`` from
    quantized-FC1 activations ``A_q = SwiGLU_cap10(W_gate_hat X_0, W_up_hat X_0)``.
    Accepts coupled W2 strictly iff held-out ``nse_cpl < margin_ratio * nse_std``
    (default ``0.98``), then fits a held-out guarded scalar ``beta_e in [0.85, 1.15]``
    and folds ``beta_e`` cleanly into ``s0_down`` (FP16).
    """
    device = W_down.device
    X_f = X_0.detach().to(device=device, dtype=torch.float32)
    Wg = W_gate.detach().to(device=device, dtype=torch.float32)
    Wu = W_up.detach().to(device=device, dtype=torch.float32)
    Wd = W_down.detach().to(device=device, dtype=torch.float32)
    Wg_h = W_gate_hat.detach().to(device=device, dtype=torch.float32)
    Wu_h = W_up_hat.detach().to(device=device, dtype=torch.float32)

    n_tok = X_f.shape[0]
    if token_weights is None:
        w_tok = torch.ones(n_tok, dtype=torch.float64, device=device)
    else:
        w_tok = token_weights.detach().to(device=device, dtype=torch.float64).reshape(-1).clamp_min(0.0)
        if w_tok.numel() != n_tok or float(w_tok.sum().item()) <= 0.0:
            raise ValueError("token_weights must match X_0 rows and have positive sum")

    A_0 = swiglu_cap10(X_f @ Wg.T, X_f @ Wu.T, swiglu_limit=swiglu_limit)
    Y_0 = A_0 @ Wd.T
    A_q = swiglu_cap10(X_f @ Wg_h.T, X_f @ Wu_h.T, swiglu_limit=swiglu_limit)

    fit_idx, val_idx = domain_stratified_split(
        n_tok,
        domains=domains,
        fit_fraction=fit_fraction,
        seed=split_seed,
    )
    fit_idx = fit_idx.to(device)
    val_idx = val_idx.to(device)

    A0_fit, A0_val = A_0[fit_idx], A_0[val_idx]
    Aq_fit, Aq_val = A_q[fit_idx], A_q[val_idx]
    Y0_fit, Y0_val = Y_0[fit_idx], Y_0[val_idx]
    w_fit, w_val = w_tok[fit_idx], w_tok[val_idx]
    w_fit_sum = max(float(w_fit.sum().item()), 1e-12)

    # Logical-space Hessians on the 85% fit split.
    A0_fit64 = A0_fit.to(torch.float64)
    Aq_fit64 = Aq_fit.to(torch.float64)
    H_00 = ((A0_fit64 * w_fit[:, None]).T @ A0_fit64) / w_fit_sum
    H_00 = augment_hessian_symmetric(H_00, A_extra, gamma=cov_aug_gamma, weights_extra=A_extra_weights)

    H_qq = ((Aq_fit64 * w_fit[:, None]).T @ Aq_fit64) / w_fit_sum
    H_qq_aug = augment_hessian_symmetric(H_qq, A_extra, gamma=cov_aug_gamma, weights_extra=A_extra_weights)
    C_q0 = ((Aq_fit64 * w_fit[:, None]).T @ A0_fit64) / w_fit_sum

    # 1. Standard W2 quantization (in coupled H512/H_inter rotated basis).
    W_down_std_rot = rotate_fc2_weight(
        Wd,
        down_svh=down_svh,
        down_in_signs=down_in_signs,
        hidden_block=hidden_block,
        inter_block=inter_block,
    )
    H_std_rot = rotate_hessian(H_00, down_in_signs, block_size=inter_block)
    q_std = quantize_matrix_ldlq(
        W_down_std_rot,
        H_std_rot,
        rate=rate_down,
        bit_mode=bit_mode,
        m_const=m_const,
        c_const=c_const,
        ring_k_stride=ring_k_stride,
        damp_rel=damp_rel,
        use_curvetq=use_curvetq,
        retract_strength=retract_strength,
        s0_proj_lam=s0_proj_lam,
        viterbi_fn=viterbi_fn,
        prefer_external_viterbi=prefer_external_viterbi,
        ref_beam_width=ref_beam_width,
    )
    W_down_std_hat = invert_fc2_weight(
        q_std.q_raw_f32,
        down_svh=down_svh,
        down_in_signs=down_in_signs,
        s0_row=q_std.s0_fp16,
        hidden_block=hidden_block,
        inter_block=inter_block,
    )

    # 2. Parallel Coupled W2 continuous target solved on the 85% fit split:
    # (H_qq + lam I) @ Delta_W^T = (C_q0 - H_qq) @ W_down^T
    diag_mean_qq = max(float(torch.diagonal(H_qq).mean().item()), 1e-8)
    lam_ridge = ridge_rel * diag_mean_qq
    eye_i = torch.eye(H_qq.shape[0], dtype=torch.float64, device=device)
    lhs = 0.5 * (H_qq + H_qq.T) + lam_ridge * eye_i
    rhs = (C_q0 - H_qq) @ Wd.to(torch.float64).T
    delta_wt = torch.linalg.solve(lhs, rhs)
    W_down_cpl_target = (Wd.to(torch.float64) + delta_wt.T).to(torch.float32)

    W_down_cpl_rot = rotate_fc2_weight(
        W_down_cpl_target,
        down_svh=down_svh,
        down_in_signs=down_in_signs,
        hidden_block=hidden_block,
        inter_block=inter_block,
    )
    H_cpl_rot = rotate_hessian(H_qq_aug, down_in_signs, block_size=inter_block)
    q_cpl = quantize_matrix_ldlq(
        W_down_cpl_rot,
        H_cpl_rot,
        rate=rate_down,
        bit_mode=bit_mode,
        m_const=m_const,
        c_const=c_const,
        ring_k_stride=ring_k_stride,
        damp_rel=damp_rel,
        use_curvetq=use_curvetq,
        retract_strength=retract_strength,
        s0_proj_lam=s0_proj_lam,
        viterbi_fn=viterbi_fn,
        prefer_external_viterbi=prefer_external_viterbi,
        ref_beam_width=ref_beam_width,
    )
    W_down_cpl_hat = invert_fc2_weight(
        q_cpl.q_raw_f32,
        down_svh=down_svh,
        down_in_signs=down_in_signs,
        s0_row=q_cpl.s0_fp16,
        hidden_block=hidden_block,
        inter_block=inter_block,
    )

    # 3. Held-out 15% margin guard: require n_val >= min_val_tokens AND nse_cpl < margin_ratio * nse_std.
    n_val = int(val_idx.numel())
    nse_std_val = _weighted_nse(Aq_val @ W_down_std_hat.T, Y0_val, w_val)
    nse_cpl_val = _weighted_nse(Aq_val @ W_down_cpl_hat.T, Y0_val, w_val)
    if n_val < min_val_tokens:
        use_cpl = False
        guard_reason = "insufficient_val_tokens"
    elif nse_cpl_val < margin_ratio * nse_std_val:
        use_cpl = True
        guard_reason = "accepted_margin_guard"
    else:
        use_cpl = False
        guard_reason = "rejected_margin_guard"

    sel_quant = q_cpl if use_cpl else q_std
    sel_logical = W_down_cpl_hat if use_cpl else W_down_std_hat
    nse_sel_before_beta = nse_cpl_val if use_cpl else nse_std_val

    # 4. Held-out guarded per-expert scalar beta_e in [0.85, 1.15] folded into s0_down.
    beta_lo, beta_hi = float(beta_bounds[0]), float(beta_bounds[1])
    y_fit_pred = Aq_fit @ sel_logical.T
    num_b = float((w_fit * (y_fit_pred.to(torch.float64) * Y0_fit.to(torch.float64)).sum(dim=-1)).sum().item())
    den_b = float((w_fit * y_fit_pred.to(torch.float64).square().sum(dim=-1)).sum().item())
    beta_raw = num_b / max(den_b, 1e-12)
    beta_cand = max(beta_lo, min(beta_hi, beta_raw))

    # Fold scalar beta_cand into s0_down (FP16, strictly positive normal) and verify on held-out 15%.
    s0_folded_f32 = sel_quant.s0_fp32 * beta_cand
    s0_folded_fp16 = clamp_s0_fp16(s0_folded_f32, fallback_s0=sel_quant.s0_fp16.to(torch.float32))
    W_down_folded = invert_fc2_weight(
        sel_quant.q_raw_f32,
        down_svh=down_svh,
        down_in_signs=down_in_signs,
        s0_row=s0_folded_fp16,
        hidden_block=hidden_block,
        inter_block=inter_block,
    )
    nse_with_beta = _weighted_nse(Aq_val @ W_down_folded.T, Y0_val, w_val)

    if nse_with_beta < beta_guard_ratio * nse_sel_before_beta:
        beta_e = float(beta_cand)
        beta_accepted = True
        final_quant = MatrixQuantResult(
            rate=sel_quant.rate,
            bit_mode=sel_quant.bit_mode,
            ring_k_stride=sel_quant.ring_k_stride,
            packed_tiles_u8=sel_quant.packed_tiles_u8,
            q_raw_f32=sel_quant.q_raw_f32,
            s0_fp16=s0_folded_fp16.contiguous(),
            s0_fp32=s0_folded_f32.contiguous(),
            dequant_f32=(s0_folded_fp16.to(torch.float32)[:, None] * sel_quant.q_raw_f32).contiguous(),
            hessian_err_before_s0=sel_quant.hessian_err_before_s0,
            hessian_err_after_s0=sel_quant.hessian_err_after_s0,
            max_retract_ratio=sel_quant.max_retract_ratio,
            mean_retract_ratio=sel_quant.mean_retract_ratio,
        )
        final_logical = W_down_folded
        nse_final = nse_with_beta
    else:
        beta_e = 1.0
        beta_accepted = False
        final_quant = sel_quant
        final_logical = sel_logical
        nse_final = nse_sel_before_beta

    return CoupledW2Result(
        quant=final_quant,
        w_down_logical_hat=final_logical.contiguous(),
        used_coupled=use_cpl,
        guard_reason=guard_reason,
        nse_std_val=nse_std_val,
        nse_cpl_val=nse_cpl_val,
        nse_selected_before_beta=nse_sel_before_beta,
        nse_final_val=nse_final,
        margin_ratio=float(margin_ratio),
        min_val_tokens=int(min_val_tokens),
        beta_e=beta_e,
        beta_accepted=beta_accepted,
        n_fit=int(fit_idx.numel()),
        n_val=n_val,
        cov_aug_gamma=float(cov_aug_gamma),
    )
