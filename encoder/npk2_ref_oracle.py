"""Vectorized NumPy and PyTorch reference oracle for TrellisMX v2 (procedural-npk2).

Implements exact, bit-verified reference operations matching SM120 PTX kernels:
- Codebook synthesis (`build_codebook_e4m3_bytes`, `build_codebook_f32`)
- Canonical time-reversed little-endian circular bit-ring packing/unpacking
  (`pack_ring_bytes`, `unpack_ring_words`, `unpack_ring_steps`)
- SM120 QMMA m16n8k32 B-fragment coordinate mapping and warp-striped lane-ring
  repacking (`repack_tiles_to_sm120_lane_ring`, `unpack_sm120_lane_ring`,
  `matrix_to_lane_tiles`, `lane_tiles_to_matrix`)
- Tile and full-matrix E4M3 / FP32 decoders (`decode_tiles_e4m3`,
  `decode_tiles_f32`, `decode_sm120_lane_ring_matrix_e4m3`,
  `decode_sm120_lane_ring_matrix_f32`)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, overload

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from .npk2_spec import (
        BIT_MODE,
        BIT_MODE_DIRECT,
        BIT_MODE_MONOKOR,
        C_CONST,
        K_STEP,
        L_WINDOW,
        LANE_RING_SPECS,
        M_CONST,
        PAL_HB16,
        RING_BITS,
        S0_FP16_MIN_NORMAL,
        STRIPE_BYTES,
        TILE_BYTES,
        TILE_STEPS,
        TILE_STRIPES_16B,
        TILE_U32,
        TILE_WEIGHTS,
        WARP_LANES,
        normalize_bit_mode,
        validate_rate,
        validate_tile_mode,
    )
except ImportError:  # pragma: no cover
    from npk2_spec import (  # type: ignore[no-redef]
        BIT_MODE,
        BIT_MODE_DIRECT,
        BIT_MODE_MONOKOR,
        C_CONST,
        K_STEP,
        L_WINDOW,
        LANE_RING_SPECS,
        M_CONST,
        PAL_HB16,
        RING_BITS,
        S0_FP16_MIN_NORMAL,
        STRIPE_BYTES,
        TILE_BYTES,
        TILE_STEPS,
        TILE_STRIPES_16B,
        TILE_U32,
        TILE_WEIGHTS,
        WARP_LANES,
        normalize_bit_mode,
        validate_rate,
        validate_tile_mode,
    )

# ---------------------------------------------------------------------------
# Exact 256-Entry OCP FP8 E4M3FN -> Float32 Lookup Table
# ---------------------------------------------------------------------------
def _build_e4m3_f32_table() -> np.ndarray:
    tbl = np.empty(256, dtype=np.float32)
    for b in range(256):
        sgn = (b >> 7) & 1
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 15 and man == 7:
            val = np.float32(np.nan)
        elif exp == 0:
            val = np.float32(np.ldexp(float(man), -9))
        else:
            val = np.float32(np.ldexp(1.0 + man / 8.0, exp - 7))
        tbl[b] = -val if sgn else val
    return tbl


E4M3_F32_TABLE: np.ndarray = _build_e4m3_f32_table()
E4M3_F32_TABLE.setflags(write=False)

_PAL_HB16_NP: np.ndarray = np.asarray(PAL_HB16, dtype=np.uint8)
_PAL_HB16_NP.setflags(write=False)


def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _to_numpy_view(x: Any) -> tuple[np.ndarray, bool, Any]:
    """Convert NumPy array or PyTorch tensor to host NumPy array, recording origin."""
    if _is_torch_tensor(x):
        return x.detach().cpu().numpy(), True, x.device
    return np.asarray(x), False, None


def _restore_backend(arr: np.ndarray, was_torch: bool, device: Any, dtype_override: Any = None) -> Any:
    if not was_torch:
        return arr
    assert torch is not None
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if dtype_override is not None:
        t = t.to(dtype=dtype_override)
    if device is not None and device.type != "cpu":
        t = t.to(device=device)
    return t


# ---------------------------------------------------------------------------
# s0 FP16 Scale Validation (Gain Absorption Law)
# ---------------------------------------------------------------------------
def validate_s0_fp16(s0: Any) -> None:
    """Reject zero, subnormal, or non-finite FP16 per-row scales ``s0``."""
    arr, _, _ = _to_numpy_view(s0)
    if arr.dtype != np.float16:
        raise ValueError(f"Expected s0 dtype float16, got {arr.dtype}")
    f32 = arr.astype(np.float32)
    if not np.all(np.isfinite(f32)):
        raise ValueError("s0 contains non-finite (NaN or Inf) values")
    abs_f32 = np.abs(f32)
    if np.any(abs_f32 == 0.0):
        raise ValueError("s0 contains exact zero entries")
    if np.any(abs_f32 < S0_FP16_MIN_NORMAL):
        raise ValueError(
            f"s0 contains subnormal FP16 entries (min |s0|={float(abs_f32.min()):.3e} < {S0_FP16_MIN_NORMAL:.3e})"
        )


# ---------------------------------------------------------------------------
# Codebook Synthesis (Direct & MonoKor, L = 16..20)
# ---------------------------------------------------------------------------
def state_words_to_e4m3_bytes(
    words: Any,
    *,
    bit_mode: int | str = BIT_MODE,
    m_const: int = M_CONST,
    c_const: int = C_CONST,
) -> Any:
    """Map transition words ``w`` of arbitrary shape ``[...]`` to ``[..., 2]`` uint8 E4M3 bytes."""
    bm = normalize_bit_mode(bit_mode)
    arr, was_torch, device = _to_numpy_view(words)
    w_u64 = arr.astype(np.uint64, copy=False)
    h = (w_u64 * np.uint64(m_const & 0xFFFFFFFF) + np.uint64(c_const & 0xFFFFFFFF)) & np.uint64(0xFFFFFFFF)
    u = np.stack(
        [
            ((h >> np.uint64(16)) & np.uint64(0xFF)).astype(np.uint8),
            ((h >> np.uint64(24)) & np.uint64(0xFF)).astype(np.uint8),
        ],
        axis=-1,
    )
    if bm == BIT_MODE_DIRECT:
        hb = _PAL_HB16_NP[(u >> np.uint8(2)) & np.uint8(0x0F)]
        eb = (hb | (u & np.uint8(0x83))).astype(np.uint8)
    else:
        neg = u < np.uint8(128)
        sgn = np.where(neg, np.uint8(0x80), np.uint8(0x00))
        mag7 = np.where(neg, np.uint8(127) - u, u - np.uint8(128)).astype(np.uint8)
        hb = _PAL_HB16_NP[(mag7 >> np.uint8(3)) & np.uint8(0x0F)]
        m2 = (mag7 >> np.uint8(1)) & np.uint8(0x03)
        eb = (sgn | hb | m2).astype(np.uint8)
    return _restore_backend(eb, was_torch, device)


@lru_cache(maxsize=32)
def _cached_codebook_e4m3_bytes(rate: str, bit_mode: int, m_const: int, c_const: int) -> np.ndarray:
    validate_rate(rate)
    n_states = 1 << L_WINDOW[rate]
    w = np.arange(n_states, dtype=np.uint32)
    cb = state_words_to_e4m3_bytes(w, bit_mode=bit_mode, m_const=m_const, c_const=c_const)
    cb.setflags(write=False)
    return cb


def build_codebook_e4m3_bytes(
    rate: str,
    *,
    bit_mode: int | str = BIT_MODE,
    m_const: int = M_CONST,
    c_const: int = C_CONST,
    as_torch: bool = False,
) -> Any:
    """Return ``[2^{L_r}, 2]`` uint8 E4M3 codebook for ``rate``."""
    bm = normalize_bit_mode(bit_mode)
    cb = _cached_codebook_e4m3_bytes(rate, bm, int(m_const) & 0xFFFFFFFF, int(c_const) & 0xFFFFFFFF)
    if as_torch:
        if torch is None:
            raise RuntimeError("PyTorch is not available")
        return torch.from_numpy(cb.copy())
    return cb.copy()


def build_codebook_f32(
    rate: str,
    *,
    bit_mode: int | str = BIT_MODE,
    m_const: int = M_CONST,
    c_const: int = C_CONST,
    as_torch: bool = False,
) -> Any:
    """Return ``[2^{L_r}, 2]`` float32 codebook for ``rate``."""
    bm = normalize_bit_mode(bit_mode)
    cb_u8 = _cached_codebook_e4m3_bytes(rate, bm, int(m_const) & 0xFFFFFFFF, int(c_const) & 0xFFFFFFFF)
    cb_f32 = E4M3_F32_TABLE[cb_u8]
    if as_torch:
        if torch is None:
            raise RuntimeError("PyTorch is not available")
        return torch.from_numpy(np.ascontiguousarray(cb_f32))
    return cb_f32


# ---------------------------------------------------------------------------
# Canonical Time-Reversed Little-Endian (TRLE) Circular Bit-Ring (`trle-v1`)
# ---------------------------------------------------------------------------
def encode_reverse_steps_to_trle_steps(u_enc: Any) -> Any:
    """Convert encoder-order steps ``u_enc[..., 0..127]`` to TRLE forward steps ``u[..., 127..0]``."""
    arr, was_torch, device = _to_numpy_view(u_enc)
    if arr.ndim < 1 or arr.shape[-1] != TILE_STEPS:
        raise ValueError(f"Expected trailing dimension {TILE_STEPS}, got shape {arr.shape}")
    out = np.ascontiguousarray(arr[..., ::-1])
    return _restore_backend(out, was_torch, device)


def pack_ring_bytes(u_steps: Any, rate: str) -> Any:
    """Pack TRLE forward step symbols ``u_steps[..., 128]`` into canonical ``uint8 [..., TILE_BYTES]``.

    Ring integer: ``R = sum_{t'=0}^{127} u_steps[..., t'] * 2^{t' * k_step}``,
    stored in little-endian ``uint32`` limbs (``TILE_BYTES`` bytes per ring).
    """
    validate_rate(rate)
    k = K_STEP[rate]
    n_u32 = TILE_U32[rate]
    max_sym = (1 << k) - 1

    arr, was_torch, device = _to_numpy_view(u_steps)
    if arr.ndim < 1 or arr.shape[-1] != TILE_STEPS:
        raise ValueError(f"u_steps must have shape [..., {TILE_STEPS}], got {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating) or arr.dtype == np.bool_:
        raise ValueError(f"u_steps must have integer dtype, got {arr.dtype}")
    if arr.size > 0:
        if int(arr.min()) < 0 or int(arr.max()) > max_sym:
            raise ValueError(
                f"u_steps values must be in [0, {max_sym}] for rate {rate!r}; "
                f"got [{int(arr.min())}, {int(arr.max())}]"
            )

    batch_shape = arr.shape[:-1]
    u = arr.astype(np.uint32, copy=False)
    words = np.zeros((*batch_shape, n_u32), dtype=np.uint32)

    for step in range(TILE_STEPS):
        bit_pos = step * k
        wi = bit_pos >> 5
        sh = bit_pos & 31
        sym = u[..., step]
        words[..., wi] |= sym << np.uint32(sh)
        if sh + k > 32:
            words[..., wi + 1] |= sym >> np.uint32(32 - sh)

    # Explicitly little-endian byte serialization regardless of host endianness.
    ring_bytes = words.astype("<u4", copy=False).view(np.uint8).reshape(*batch_shape, TILE_BYTES[rate])
    return _restore_backend(ring_bytes, was_torch, device)


def unpack_ring_words(ring_bytes: Any, rate: str) -> Any:
    """Extract all 128 circular ``L_r``-bit transition words ``[..., 128]`` from ``ring_bytes``.

    For each forward step ``t' in 0..127``, ``w[..., t']`` is the ``L_r``-bit
    unsigned integer starting at bit ``t' * k_step`` modulo ``N_bits``.
    Returns ``uint32`` for NumPy inputs and ``int32`` for PyTorch tensor inputs
    (all values lie in ``[0, 2^20 - 1]``).
    """
    validate_rate(rate)
    k = K_STEP[rate]
    l_bits = L_WINDOW[rate]
    n_u32 = TILE_U32[rate]
    tile_bytes = TILE_BYTES[rate]
    mask = np.uint64((1 << l_bits) - 1)

    arr, was_torch, device = _to_numpy_view(ring_bytes)
    if arr.dtype != np.uint8 or arr.ndim < 1 or arr.shape[-1] != tile_bytes:
        raise ValueError(
            f"ring_bytes must be uint8 with shape [..., {tile_bytes}] for rate {rate!r}, "
            f"got dtype={arr.dtype}, shape={arr.shape}"
        )

    batch_shape = arr.shape[:-1]
    contig = np.ascontiguousarray(arr)
    words = contig.view("<u4").reshape(*batch_shape, n_u32).astype(np.uint64, copy=False)

    steps = np.arange(TILE_STEPS, dtype=np.int64)
    bit_pos = steps * k
    wi = bit_pos >> 5
    wi_next = (wi + 1) % n_u32
    sh = (bit_pos & 31).astype(np.uint64)

    lo = words[..., wi]
    hi = words[..., wi_next]
    pair = lo | (hi << np.uint64(32))
    out = ((pair >> sh) & mask).astype(np.uint32)

    if was_torch:
        assert torch is not None
        return _restore_backend(out.astype(np.int32), True, device, dtype_override=torch.int32)
    return out


def unpack_ring_steps(ring_bytes: Any, rate: str) -> Any:
    """Extract the 128 packed ``k_step``-bit step symbols ``u_steps[..., 128]`` from ``ring_bytes``."""
    validate_rate(rate)
    mask = (1 << K_STEP[rate]) - 1
    words = unpack_ring_words(ring_bytes, rate)
    return words & mask


# ---------------------------------------------------------------------------
# SM120 Lane-Local QMMA B-Fragment Coordinate Map & Warp-Striped Repacker
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def lane_ring_nk_indices(tile_mode: str = "K64") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(n_idx, k_idx)`` of shape ``(32, 256)`` mapping ``(lane, pos) -> (n, k)``.

    Matches SM120 ``mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32``:
    - ``lane = 4 * g + q`` (``g in 0..7`` is ``n % 8``, ``q in 0..3`` is K quarter)
    - ``pos = 2 * step + slot`` (``step in 0..127``, ``slot in 0..1``)
    - ``atom = step // 4`` (``0..31``), K-major: ``k_atom = atom // n_atoms``,
      ``n_atom = atom % n_atoms``
    - ``in_atom_step = step % 4``: steps ``0..1`` emit ``b0`` (``k_half = 0``),
      steps ``2..3`` emit ``b1`` (``k_half = 1``), byte index ``c = 2*(in_atom_step&1) + slot``
    """
    spec = validate_tile_mode(tile_mode)
    lanes = np.arange(WARP_LANES, dtype=np.int32)[:, None]  # (32, 1)
    pos = np.arange(TILE_WEIGHTS, dtype=np.int32)[None, :]  # (1, 256)

    g = lanes >> 2
    q = lanes & 3

    step = pos >> 1
    slot = pos & 1
    atom = step >> 2
    in_atom_step = step & 3

    k_atom = atom // spec.n_atoms
    n_atom = atom % spec.n_atoms
    k_half = in_atom_step >> 1
    c = ((in_atom_step & 1) << 1) | slot

    n_idx = (n_atom * spec.atom_n + g).astype(np.int32)
    k_idx = (k_atom * spec.atom_k + k_half * 16 + q * 4 + c).astype(np.int32)
    n_idx.setflags(write=False)
    k_idx.setflags(write=False)
    return n_idx, k_idx


def matrix_to_lane_tiles(matrix: Any, tile_mode: str = "K64") -> Any:
    """Gather matrix ``[..., N, K]`` into SM120 lane-ring tiles ``[..., N_tiles, K_tiles, 32, 256]``."""
    spec = validate_tile_mode(tile_mode)
    arr, was_torch, device = _to_numpy_view(matrix)
    if arr.ndim < 2:
        raise ValueError(f"Expected matrix with ndim >= 2, got shape {arr.shape}")
    n, k = arr.shape[-2], arr.shape[-1]
    spec.check_matrix_shape(n, k)

    batch_shape = arr.shape[:-2]
    n_tiles = n // spec.n_tile
    k_tiles = k // spec.k_tile
    # Reshape to [..., N_tiles, N_TILE, K_tiles, K_TILE] -> [..., N_tiles, K_tiles, N_TILE, K_TILE]
    tiled = arr.reshape(*batch_shape, n_tiles, spec.n_tile, k_tiles, spec.k_tile)
    tiled = np.swapaxes(tiled, -3, -2)
    n_idx, k_idx = lane_ring_nk_indices(tile_mode)
    out = np.ascontiguousarray(tiled[..., n_idx, k_idx])
    return _restore_backend(out, was_torch, device)


def lane_tiles_to_matrix(lane_tiles: Any, tile_mode: str = "K64") -> Any:
    """Scatter SM120 lane-ring tiles ``[..., N_tiles, K_tiles, 32, 256]`` back to ``[..., N, K]``."""
    spec = validate_tile_mode(tile_mode)
    arr, was_torch, device = _to_numpy_view(lane_tiles)
    if arr.ndim < 4 or arr.shape[-2:] != (WARP_LANES, TILE_WEIGHTS):
        raise ValueError(
            f"Expected lane_tiles shape [..., N_tiles, K_tiles, {WARP_LANES}, {TILE_WEIGHTS}], "
            f"got {arr.shape}"
        )
    batch_shape = arr.shape[:-4]
    n_tiles, k_tiles = arr.shape[-4], arr.shape[-3]
    n_idx, k_idx = lane_ring_nk_indices(tile_mode)

    tiled = np.empty((*batch_shape, n_tiles, k_tiles, spec.n_tile, spec.k_tile), dtype=arr.dtype)
    tiled[..., n_idx, k_idx] = arr
    out = np.ascontiguousarray(
        np.swapaxes(tiled, -3, -2).reshape(*batch_shape, n_tiles * spec.n_tile, k_tiles * spec.k_tile)
    )
    return _restore_backend(out, was_torch, device)


def repack_tiles_to_sm120_lane_ring(
    canonical_rings: Any,
    rate: str,
    tile_mode: str = "K64",
    *,
    flat_tile_bytes: bool = False,
) -> Any:
    """Repack canonical lane rings ``[..., 32, TILE_BYTES]`` into coalesced SM120 warp stripes.

    Output layout is ``[..., N_STRIPES, 32, 16]`` uint8 (or ``[..., 32 * TILE_BYTES]``
    when ``flat_tile_bytes=True``), where ``N_STRIPES = TILE_BYTES // 16 in {4,5,6,7,8}``.
    Each stripe is 512 bytes aligned so every warp issues pure 128-bit ``uint4``
    coalesced loads across all 5 rates with zero scalar tails.
    """
    validate_rate(rate)
    validate_tile_mode(tile_mode)
    tile_bytes = TILE_BYTES[rate]
    n_stripes = TILE_STRIPES_16B[rate]

    arr, was_torch, device = _to_numpy_view(canonical_rings)
    if arr.dtype != np.uint8 or arr.ndim < 2 or arr.shape[-2:] != (WARP_LANES, tile_bytes):
        raise ValueError(
            f"canonical_rings must be uint8 with shape [..., {WARP_LANES}, {tile_bytes}] "
            f"for rate {rate!r}, got dtype={arr.dtype}, shape={arr.shape}"
        )

    batch_shape = arr.shape[:-2]
    striped = np.swapaxes(arr.reshape(*batch_shape, WARP_LANES, n_stripes, STRIPE_BYTES), -3, -2)
    striped = np.ascontiguousarray(striped)
    if flat_tile_bytes:
        striped = striped.reshape(*batch_shape, WARP_LANES * tile_bytes)
    return _restore_backend(striped, was_torch, device)


def unpack_sm120_lane_ring(
    lane_ring: Any,
    rate: str,
    tile_mode: str = "K64",
) -> Any:
    """Inverse of ``repack_tiles_to_sm120_lane_ring`` returning canonical ``[..., 32, TILE_BYTES]``."""
    validate_rate(rate)
    validate_tile_mode(tile_mode)
    tile_bytes = TILE_BYTES[rate]
    n_stripes = TILE_STRIPES_16B[rate]

    arr, was_torch, device = _to_numpy_view(lane_ring)
    if arr.dtype != np.uint8:
        raise ValueError(f"lane_ring must be uint8, got {arr.dtype}")

    if arr.ndim >= 3 and arr.shape[-3:] == (n_stripes, WARP_LANES, STRIPE_BYTES):
        batch_shape = arr.shape[:-3]
        view = arr
    elif arr.ndim >= 1 and arr.shape[-1] == WARP_LANES * tile_bytes:
        batch_shape = arr.shape[:-1]
        view = arr.reshape(*batch_shape, n_stripes, WARP_LANES, STRIPE_BYTES)
    else:
        raise ValueError(
            f"lane_ring must have shape [..., {n_stripes}, {WARP_LANES}, {STRIPE_BYTES}] "
            f"or [..., {WARP_LANES * tile_bytes}] for rate {rate!r}, got {arr.shape}"
        )

    canonical = np.ascontiguousarray(
        np.swapaxes(view, -3, -2).reshape(*batch_shape, WARP_LANES, tile_bytes)
    )
    return _restore_backend(canonical, was_torch, device)


# ---------------------------------------------------------------------------
# Tile & Matrix Decoders (E4M3 Bytes and Scaled FP32)
# ---------------------------------------------------------------------------
def decode_tiles_e4m3(
    ring_bytes: Any,
    rate: str,
    *,
    bit_mode: int | str = BIT_MODE,
    m_const: int = M_CONST,
    c_const: int = C_CONST,
) -> Any:
    """Decode canonical ``ring_bytes[..., TILE_BYTES]`` to ``[..., 256]`` uint8 E4M3 bytes."""
    validate_rate(rate)
    bm = normalize_bit_mode(bit_mode)
    arr, was_torch, device = _to_numpy_view(ring_bytes)
    words = unpack_ring_words(arr, rate)
    cb = _cached_codebook_e4m3_bytes(rate, bm, int(m_const) & 0xFFFFFFFF, int(c_const) & 0xFFFFFFFF)
    decoded = cb[words].reshape(*arr.shape[:-1], TILE_WEIGHTS)
    return _restore_backend(decoded, was_torch, device)


def decode_tiles_f32(
    ring_bytes: Any,
    rate: str,
    s0: Any = None,
    *,
    bit_mode: int = BIT_MODE,
    m_const: int = M_CONST,
    c_const: int = C_CONST,
    strict_s0: bool = True,
) -> Any:
    """Decode canonical ``ring_bytes[..., TILE_BYTES]`` to ``[..., 256]`` float32 weights.

    Applies the Gain Absorption Law ``W_hat = s0 * E4M3(byte)`` when ``s0`` is
    provided (broadcastable to ``[..., 256]``). When ``s0`` is ``None``, returns
    unscaled ``E4M3(byte)`` in ``float32``.
    """
    arr, was_torch, device = _to_numpy_view(ring_bytes)
    e4_u8 = decode_tiles_e4m3(arr, rate, bit_mode=bit_mode, m_const=m_const, c_const=c_const)
    vals = E4M3_F32_TABLE[e4_u8]
    if s0 is not None:
        s0_arr, _, _ = _to_numpy_view(s0)
        if strict_s0 and s0_arr.dtype == np.float16:
            validate_s0_fp16(s0_arr)
        s0_f32 = s0_arr.astype(np.float32, copy=False)
        if not np.all(np.isfinite(s0_f32)):
            raise ValueError("s0 contains non-finite values")
        vals = (vals * s0_f32).astype(np.float32, copy=False)
    return _restore_backend(vals, was_torch, device)


def decode_sm120_lane_ring_matrix_e4m3(
    lane_ring: Any,
    rate: str,
    tile_mode: str = "K64",
    *,
    bit_mode: int = BIT_MODE,
    m_const: int = M_CONST,
    c_const: int = C_CONST,
) -> Any:
    """Decode SM120 warp-striped lane rings ``[..., N_tiles, K_tiles, ...]`` to ``[..., N, K]`` E4M3."""
    canonical = unpack_sm120_lane_ring(lane_ring, rate, tile_mode=tile_mode)
    lane_e4 = decode_tiles_e4m3(canonical, rate, bit_mode=bit_mode, m_const=m_const, c_const=c_const)
    return lane_tiles_to_matrix(lane_e4, tile_mode=tile_mode)


def decode_sm120_lane_ring_matrix_f32(
    lane_ring: Any,
    rate: str,
    s0: Any = None,
    tile_mode: str = "K64",
    *,
    bit_mode: int = BIT_MODE,
    m_const: int = M_CONST,
    c_const: int = C_CONST,
    strict_s0: bool = True,
) -> Any:
    """Decode SM120 warp-striped lane rings to ``[..., N, K]`` float32 with per-row ``s0[..., N]``."""
    arr, was_torch, device = _to_numpy_view(lane_ring)
    mat_u8 = decode_sm120_lane_ring_matrix_e4m3(
        arr, rate, tile_mode=tile_mode, bit_mode=bit_mode, m_const=m_const, c_const=c_const
    )
    vals = E4M3_F32_TABLE[mat_u8]
    if s0 is not None:
        s0_arr, _, _ = _to_numpy_view(s0)
        if strict_s0 and s0_arr.dtype == np.float16:
            validate_s0_fp16(s0_arr)
        s0_f32 = s0_arr.astype(np.float32, copy=False)
        if not np.all(np.isfinite(s0_f32)):
            raise ValueError("s0 contains non-finite values")
        if s0_f32.ndim == vals.ndim - 1 and s0_f32.shape == vals.shape[:-1]:
            s0_f32 = s0_f32[..., None]
        vals = (vals * s0_f32).astype(np.float32, copy=False)
    return _restore_backend(vals, was_torch, device)
