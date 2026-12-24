"""Exhaustive verification suite for TrellisMX v2 (procedural-npk2) spec & oracle.

Validates:
- Signed lock manifest integrity (`spec/npk2_lock.json`) and frozen constants
- Hand-computed golden vectors and explicit sign polarity for direct and monokor
- Exact E4M3FN float32 lookup table parity with PyTorch `float8_e4m3fn`
- Exhaustive 2^{L_r} codebook parity up to 2^{20} = 1,048,576 states (L=16..20)
- GF(2) zero + one-hot ring bit extraction proof across all 5 rates (`trle-v1`)
- Bit-exact roundtrip of canonical ring <-> SM120 warp-striped lane ring (`K64` & `K128`)
- End-to-end GPU 3 SM120 PTX parity (1,048,576 states, all 5 T=256 streaming rates,
  and fused m16n8k32 QMMA tensor-core matrix-multiply agreement)
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from encoder.npk2_spec import (  # noqa: E402
    BIT_MODE,
    BIT_MODE_DIRECT,
    BIT_MODE_MONOKOR,
    C_CONST,
    CODEC_NAME,
    CODEC_VARIANT,
    DEFAULT_GAIN,
    DISPLAY_NAME,
    GOLDEN_VECTORS,
    HADAMARD_TP_RULES,
    HB0_HI,
    HB0_LO,
    HB1_HI,
    HB1_LO,
    K_STEP,
    L_WINDOW,
    LANE_RING_SPECS,
    LAYOUT_VERSION,
    LOCK_FILE_PATH,
    LOCKED_MODE,
    M_CONST,
    PAL_HB16,
    RATES,
    RING_BITS,
    STRIPE_BYTES,
    TILE_BYTES,
    TILE_STEPS,
    TILE_STRIPES_16B,
    TILE_U32,
    TILE_WEIGHTS,
    U_STATES,
    WARP_LANES,
    checkpoint_codec_metadata,
    select_tile_mode,
    validate_checkpoint_codec_metadata,
    verify_lock_file,
)
from encoder.npk2_ref_oracle import (  # noqa: E402
    E4M3_F32_TABLE,
    build_codebook_e4m3_bytes,
    build_codebook_f32,
    decode_sm120_lane_ring_matrix_e4m3,
    decode_sm120_lane_ring_matrix_f32,
    decode_tiles_e4m3,
    decode_tiles_f32,
    encode_reverse_steps_to_trle_steps,
    lane_ring_nk_indices,
    lane_tiles_to_matrix,
    matrix_to_lane_tiles,
    pack_ring_bytes,
    repack_tiles_to_sm120_lane_ring,
    state_words_to_e4m3_bytes,
    unpack_ring_steps,
    unpack_ring_words,
    unpack_sm120_lane_ring,
    validate_s0_fp16,
)


def _find_nvcc() -> str | None:
    for candidate in ("/usr/local/cuda-13.2/bin/nvcc", "/usr/local/cuda/bin/nvcc", shutil.which("nvcc")):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def test_lock_manifest_and_spec_invariants() -> None:
    payload = verify_lock_file(LOCK_FILE_PATH)
    assert CODEC_NAME == "procedural-npk2"
    assert DISPLAY_NAME == "TrellisMX v2 (procedural NPK 2.0)"
    assert CODEC_VARIANT == "utcvq2-direct-u4096"
    assert LAYOUT_VERSION == "trle-v1"
    assert LOCKED_MODE == "direct"
    assert BIT_MODE == BIT_MODE_DIRECT == 0
    assert M_CONST == 0x61C86A4D
    assert C_CONST == 0x85EBCA6B
    assert M_CONST != C_CONST
    assert (M_CONST & 1) == 1
    assert payload["m_const"] == M_CONST
    assert payload["c_const"] == C_CONST
    assert payload["bit_mode"] == "direct"
    assert payload["bit_mode_int"] == BIT_MODE

    assert RATES == ("r20", "r25", "r30", "r35", "r40")
    assert U_STATES == 4096
    assert TILE_WEIGHTS == 256
    assert TILE_STEPS == 128

    for r, expected_k, expected_bytes in [
        ("r20", 4, 64),
        ("r25", 5, 80),
        ("r30", 6, 96),
        ("r35", 7, 112),
        ("r40", 8, 128),
    ]:
        assert K_STEP[r] == expected_k
        assert L_WINDOW[r] == 12 + expected_k
        assert (1 << (L_WINDOW[r] - K_STEP[r])) == U_STATES
        assert TILE_BYTES[r] == expected_bytes
        assert TILE_BYTES[r] % 16 == 0
        assert DEFAULT_GAIN[r] > 10.0

    # Verify PAL_HB16 register immediates match little-endian byte packing and stay < 0x80.
    assert len(PAL_HB16) == 16
    assert all(0 <= b < 0x80 and (b & 0x03) == 0 for b in PAL_HB16)
    imms = [HB0_LO, HB0_HI, HB1_LO, HB1_HI]
    unpacked = [((imms[i // 4] >> (8 * (i % 4))) & 0xFF) for i in range(16)]
    assert tuple(unpacked) == PAL_HB16

    # Metadata loader guard rejects tampered tuples.
    meta = checkpoint_codec_metadata()
    validate_checkpoint_codec_metadata(meta)
    for field, bad_val in [
        ("codec_name", "procedural-npk"),
        ("layout_version", "msb-v0"),
        ("bit_mode", 1),
        ("m_const", "0x85EBCA6B"),
        ("c_const", "0x00000001"),
    ]:
        bad = dict(meta)
        bad[field] = bad_val
        with pytest.raises(ValueError):
            validate_checkpoint_codec_metadata(bad)

    # TP=1,2,4 geometry selection and Hadamard rules.
    assert select_tile_mode(2304, 5120) == "K128"
    assert select_tile_mode(1152, 5120) == "K128"
    assert select_tile_mode(576, 5120) == "K128"
    assert select_tile_mode(5120, 1152) == "K128"
    assert select_tile_mode(5120, 576) == "K64"
    assert HADAMARD_TP_RULES[2]["intermediate_hadamard"] == 128
    assert HADAMARD_TP_RULES[4]["intermediate_hadamard"] == 64


def test_s0_fp16_validation_rules() -> None:
    good = np.array([0.25, -1.5, 16.0, 2.0**-14], dtype=np.float16)
    validate_s0_fp16(good)
    validate_s0_fp16(torch.from_numpy(good))

    for bad in [
        np.array([0.0, 1.0], dtype=np.float16),
        np.array([-0.0, 1.0], dtype=np.float16),
        np.array([2.0**-15, 1.0], dtype=np.float16),  # subnormal
        np.array([np.nan, 1.0], dtype=np.float16),
        np.array([np.inf, 1.0], dtype=np.float16),
        np.array([1.0, 2.0], dtype=np.float32),  # wrong dtype
    ]:
        with pytest.raises(ValueError):
            validate_s0_fp16(bad)


def test_e4m3_table_matches_pytorch() -> None:
    all_u8 = torch.arange(256, dtype=torch.uint8)
    pt_f32 = all_u8.view(torch.float8_e4m3fn).to(torch.float32).numpy()
    for b in range(256):
        if b in (0x7F, 0xFF):
            assert np.isnan(E4M3_F32_TABLE[b]) and np.isnan(pt_f32[b])
        else:
            assert E4M3_F32_TABLE[b] == pt_f32[b]
            assert np.signbit(E4M3_F32_TABLE[b]) == np.signbit(pt_f32[b])


def test_golden_vectors_and_sign_polarity() -> None:
    for (mode, w), expected in GOLDEN_VECTORS.items():
        got = tuple(int(x) for x in state_words_to_e4m3_bytes(np.array([w], dtype=np.uint32), bit_mode=mode)[0])
        assert got == expected, f"Golden mismatch for mode={mode}, w={w}: got {got}, expected {expected}"

    # Verify explicit sign polarity across all 256 raw byte values u in 0..255.
    u_vals = np.arange(256, dtype=np.uint8)
    pal = np.asarray(PAL_HB16, dtype=np.uint8)

    eb_dir = pal[(u_vals >> 2) & 0xF] | (u_vals & 0x83)
    assert np.all((eb_dir[:128] & 0x80) == 0x00)   # direct: u < 128 positive
    assert np.all((eb_dir[128:] & 0x80) == 0x80)   # direct: u >= 128 negative

    neg = u_vals < 128
    mag7 = np.where(neg, 127 - u_vals, u_vals - 128).astype(np.uint8)
    eb_mono = np.where(neg, 0x80, 0x00).astype(np.uint8) | pal[(mag7 >> 3) & 0xF] | ((mag7 >> 1) & 3)
    assert np.all((eb_mono[:128] & 0x80) == 0x80)  # monokor: u < 128 negative
    assert np.all((eb_mono[128:] & 0x80) == 0x00)  # monokor: u >= 128 positive
    mono_f32 = E4M3_F32_TABLE[eb_mono]
    # PAL_HB16 is non-decreasing across slots 0..15, and each 8-value half-binade slot is
    # non-decreasing in signed value (with sawtooth reset only when adjacent slots repeat hb).
    assert np.all(np.diff(pal) >= 0)
    assert np.all(mono_f32[:128] <= 0.0) and np.all(mono_f32[128:] >= 0.0)
    for slot in range(16):
        lo_pos = 128 + slot * 8
        lo_neg = 120 - slot * 8
        assert np.all(np.diff(mono_f32[lo_pos : lo_pos + 8]) >= 0.0)
        assert np.all(np.diff(mono_f32[lo_neg : lo_neg + 8]) >= 0.0)
    assert float(np.max(np.abs(mono_f32))) == 0.171875  # E4M3(0x23) = 11/64

    # Exactly 72 distinct signed bytes -> 71 distinct numeric values (merging +0.0 and -0.0).
    assert len(np.unique(eb_dir)) == 72
    assert len(np.unique(E4M3_F32_TABLE[eb_dir])) == 71
    assert len(np.unique(eb_mono)) == 72
    assert len(np.unique(mono_f32)) == 71


@pytest.mark.parametrize("bit_mode", [BIT_MODE_DIRECT, BIT_MODE_MONOKOR])
def test_exhaustive_2pow20_codebooks_all_rates(bit_mode: int) -> None:
    cb_r40 = build_codebook_e4m3_bytes("r40", bit_mode=bit_mode)
    cb_r40_pt = build_codebook_e4m3_bytes("r40", bit_mode=bit_mode, as_torch=True).numpy()
    cb_r40_f32 = build_codebook_f32("r40", bit_mode=bit_mode)

    assert cb_r40.shape == (1 << 20, 2)
    assert cb_r40.dtype == np.uint8
    assert np.array_equal(cb_r40, cb_r40_pt)
    assert np.all(np.isfinite(cb_r40_f32))
    assert np.all((cb_r40 & 0x7F) <= 0x23)

    # Independent bit-level verification across all 1,048,576 states.
    w = np.arange(1 << 20, dtype=np.uint64)
    h = (w * np.uint64(M_CONST) + np.uint64(C_CONST)) & np.uint64(0xFFFFFFFF)
    u0 = ((h >> np.uint64(16)) & np.uint64(0xFF)).astype(np.uint8)
    u1 = ((h >> np.uint64(24)) & np.uint64(0xFF)).astype(np.uint8)
    pal = np.asarray(PAL_HB16, dtype=np.uint8)

    for j, u in enumerate((u0, u1)):
        if bit_mode == BIT_MODE_DIRECT:
            ref = (pal[(u >> 2) & 0xF] | (u & 0x83)).astype(np.uint8)
        else:
            sgn = ((~u) & 0x80).astype(np.uint8)
            mask = np.where((u & 0x80) == 0, 0x7F, 0x00).astype(np.uint8)
            mag7 = ((u ^ mask) & 0x7F).astype(np.uint8)
            ref = (sgn | pal[(mag7 >> 3) & 0xF] | ((mag7 >> 1) & 3)).astype(np.uint8)
        mismatches = int(np.count_nonzero(cb_r40[:, j] != ref))
        assert mismatches == 0

    # Every smaller rate r20..r35 must match exact leading 2^{L_r} slice of r40.
    for rate in RATES:
        n = 1 << L_WINDOW[rate]
        cb_r = build_codebook_e4m3_bytes(rate, bit_mode=bit_mode)
        assert cb_r.shape == (n, 2)
        assert np.array_equal(cb_r, cb_r40[:n])


@pytest.mark.parametrize("rate", RATES)
def test_gf2_zero_and_onehot_ring_extraction_all_rates(rate: str) -> None:
    """GF(2) linearity proof: zero ring + all N_bits single-bit rings cover every phase & wrap."""
    n_bits = RING_BITS[rate]
    tile_bytes = TILE_BYTES[rate]
    k = K_STEP[rate]
    l_bits = L_WINDOW[rate]

    rings = np.zeros((1 + n_bits, tile_bytes), dtype=np.uint8)
    for b in range(n_bits):
        rings[1 + b, b >> 3] = np.uint8(1 << (b & 7))

    words_np = unpack_ring_words(rings, rate)
    words_pt = unpack_ring_words(torch.from_numpy(rings), rate).numpy().astype(np.uint32)
    assert np.array_equal(words_np, words_pt)

    # Zero ring yields all zero words.
    assert np.all(words_np[0] == 0)

    # Every one-hot bit b appears at bit offset `off` of step `t'` iff (t' * k + off) % n_bits == b.
    ref = np.zeros((n_bits, TILE_STEPS), dtype=np.uint32)
    for t in range(TILE_STEPS):
        start = t * k
        for off in range(l_bits):
            b = (start + off) % n_bits
            ref[b, t] |= np.uint32(1 << off)

    assert np.array_equal(words_np[1:], ref)

    # Verify TRLE circular state recursion (w[t'] >> k) == (w[(t' + 1) % 128] & 0xFFF).
    rng = np.random.default_rng(20261223 + k)
    u_steps = rng.integers(0, 1 << k, size=(16, TILE_STEPS), dtype=np.uint32)
    packed_np = pack_ring_bytes(u_steps, rate)
    packed_pt = pack_ring_bytes(torch.from_numpy(u_steps.astype(np.int32)), rate).numpy()
    assert np.array_equal(packed_np, packed_pt)
    assert np.array_equal(unpack_ring_steps(packed_np, rate), u_steps)

    w = unpack_ring_words(packed_np, rate)
    next_w = np.roll(w, -1, axis=-1)
    assert np.array_equal(w >> np.uint32(k), next_w & np.uint32(0xFFF))

    # Encoder-order reverse involution.
    rev = encode_reverse_steps_to_trle_steps(u_steps)
    assert np.array_equal(encode_reverse_steps_to_trle_steps(rev), u_steps)


@pytest.mark.parametrize("tile_mode", ["K64", "K128"])
def test_lane_ring_2d_bijection_and_matrix_roundtrip(tile_mode: str) -> None:
    spec = LANE_RING_SPECS[tile_mode]
    n_idx, k_idx = lane_ring_nk_indices(tile_mode)
    assert n_idx.shape == (WARP_LANES, TILE_WEIGHTS)
    assert k_idx.shape == (WARP_LANES, TILE_WEIGHTS)

    flat_coords = n_idx * spec.k_tile + k_idx
    assert np.array_equal(np.sort(flat_coords.ravel()), np.arange(spec.n_tile * spec.k_tile))

    # Multi-tile matrix roundtrip with unique coordinate tags.
    n_total, k_total = 2 * spec.n_tile, 3 * spec.k_tile
    mat = np.arange(n_total * k_total, dtype=np.int32).reshape(n_total, k_total)
    lane_tiles = matrix_to_lane_tiles(mat, tile_mode=tile_mode)
    assert lane_tiles.shape == (2, 3, WARP_LANES, TILE_WEIGHTS)
    mat_rt = lane_tiles_to_matrix(lane_tiles, tile_mode=tile_mode)
    assert np.array_equal(mat_rt, mat)

    # PyTorch tensor roundtrip parity.
    mat_t = torch.from_numpy(mat)
    assert torch.equal(lane_tiles_to_matrix(matrix_to_lane_tiles(mat_t, tile_mode), tile_mode), mat_t)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("tile_mode", ["K64", "K128"])
def test_sm120_lane_ring_roundtrip_and_decode_all_rates(rate: str, tile_mode: str) -> None:
    spec = LANE_RING_SPECS[tile_mode]
    k = K_STEP[rate]
    n_stripes = TILE_STRIPES_16B[rate]
    rng = np.random.default_rng(1000 + k * 17 + (0 if tile_mode == "K64" else 1))

    n_tiles, k_tiles = 2, 2
    u_steps = rng.integers(0, 1 << k, size=(n_tiles, k_tiles, WARP_LANES, TILE_STEPS), dtype=np.uint32)
    canonical = pack_ring_bytes(u_steps, rate)
    assert canonical.shape == (n_tiles, k_tiles, WARP_LANES, TILE_BYTES[rate])

    striped = repack_tiles_to_sm120_lane_ring(canonical, rate, tile_mode=tile_mode)
    assert striped.shape == (n_tiles, k_tiles, n_stripes, WARP_LANES, STRIPE_BYTES)
    assert np.array_equal(unpack_sm120_lane_ring(striped, rate, tile_mode=tile_mode), canonical)

    flat = repack_tiles_to_sm120_lane_ring(canonical, rate, tile_mode=tile_mode, flat_tile_bytes=True)
    assert flat.shape == (n_tiles, k_tiles, WARP_LANES * TILE_BYTES[rate])
    assert np.array_equal(unpack_sm120_lane_ring(flat, rate, tile_mode=tile_mode), canonical)

    # PyTorch roundtrip parity.
    canonical_pt = torch.from_numpy(canonical)
    striped_pt = repack_tiles_to_sm120_lane_ring(canonical_pt, rate, tile_mode=tile_mode)
    assert torch.equal(unpack_sm120_lane_ring(striped_pt, rate, tile_mode=tile_mode), canonical_pt)

    # Canonical decode vs SM120 lane-ring matrix decode parity (E4M3 and scaled FP32).
    lane_e4 = decode_tiles_e4m3(canonical, rate)
    mat_e4_expected = lane_tiles_to_matrix(lane_e4, tile_mode=tile_mode)
    mat_e4_actual = decode_sm120_lane_ring_matrix_e4m3(striped, rate, tile_mode=tile_mode)
    assert np.array_equal(mat_e4_actual, mat_e4_expected)

    n_total = n_tiles * spec.n_tile
    s0 = rng.uniform(0.5, 4.0, size=(n_total,)).astype(np.float16)
    mat_f32 = decode_sm120_lane_ring_matrix_f32(striped, rate, s0=s0, tile_mode=tile_mode)
    expected_f32 = E4M3_F32_TABLE[mat_e4_expected] * s0.astype(np.float32)[:, None]
    assert np.array_equal(mat_f32, expected_f32)

    # Tile-level FP32 decode with per-tile scale.
    tile_s0 = rng.uniform(0.5, 4.0, size=(n_tiles, k_tiles, WARP_LANES, 1)).astype(np.float16)
    tile_f32 = decode_tiles_f32(canonical, rate, s0=tile_s0)
    assert np.array_equal(tile_f32, E4M3_F32_TABLE[lane_e4] * tile_s0.astype(np.float32))


_GPU3_PARITY_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static constexpr uint32_t kM_Const = 0x61C86A4Du;
static constexpr uint32_t kC_Const = 0x85EBCA6Bu;
static constexpr uint32_t kHB0Lo   = 0x08040400u;
static constexpr uint32_t kHB0Hi   = 0x10100C0Cu;
static constexpr uint32_t kHB1Lo   = 0x18181414u;
static constexpr uint32_t kHB1Hi   = 0x201C1C18u;

__device__ __forceinline__ uint32_t d_prmt(uint32_t lo, uint32_t hi, uint32_t sel) {
    return __byte_perm(lo, hi, sel);
}
__device__ __forceinline__ uint32_t d_prmt_sext(uint32_t lo, uint32_t hi, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(sel));
    return out;
}
template <int IMM_LUT>
__device__ __forceinline__ uint32_t d_lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(out) : "r"(a), "r"(b), "r"(c), "n"(IMM_LUT));
    return out;
}
__device__ __forceinline__ uint32_t pin_r(uint32_t v, int lane) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, 0, 0xf0;" : "=r"(out) : "r"(v), "r"(lane));
    return out;
}
__device__ __forceinline__ uint4 ld_cache_hint_v4(const uint4* ptr, uint64_t policy) {
    uint4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr), "l"(policy)
    );
    return r;
}

__device__ __forceinline__ uint32_t map4_direct(uint32_t sa, uint32_t sb, uint32_t hb0l, uint32_t hb1l, uint32_t M) {
    uint32_t ha  = sa * M + kC_Const;
    uint32_t hb  = sb * M + kC_Const;
    uint32_t u   = d_prmt(ha, hb, 0x7632u);
    uint32_t t0  = (u >> 2) & 0x0F0F0F0Fu;
    uint32_t t1  = t0 | (t0 >> 4);
    uint32_t sel = d_prmt(t1, 0u, 0x4420u);
    uint32_t p0  = d_prmt_sext(hb0l, kHB0Hi, sel);
    uint32_t p1  = d_prmt_sext(hb1l, kHB1Hi, sel ^ 0x8888u);
    return d_lop3<0xF8>(p0 | p1, u, 0x83838383u);
}

__device__ __forceinline__ uint32_t map4_monokor(uint32_t sa, uint32_t sb, uint32_t hb0l, uint32_t hb1l, uint32_t M) {
    uint32_t ha  = sa * M + kC_Const;
    uint32_t hb  = sb * M + kC_Const;
    uint32_t u   = d_prmt(ha, hb, 0x7632u);
    uint32_t m   = d_prmt_sext(u, 0u, 0xBA98u);
    uint32_t q   = d_lop3<0x63>(u >> 1, m, 0x80808080u);
    uint32_t t0  = (q >> 2) & 0x0F0F0F0Fu;
    uint32_t t1  = t0 | (t0 >> 4);
    uint32_t sel = d_prmt(t1, 0u, 0x4420u);
    uint32_t p0  = d_prmt_sext(hb0l, kHB0Hi, sel);
    uint32_t p1  = d_prmt_sext(hb1l, kHB1Hi, sel ^ 0x8888u);
    return d_lop3<0xF8>(p0 | p1, q, 0x83838383u);
}

__device__ __forceinline__ void mxf8_mma(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

__global__ void k_dump_1m(uint16_t* out_direct, uint16_t* out_monokor) {
    uint32_t idx = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    uint32_t s0 = idx * 2u, s1 = s0 + 1u;
    if (s1 >= (1u << 20)) return;
    int lane = threadIdx.x & 31;
    uint32_t hb0l = pin_r(kHB0Lo, lane), hb1l = pin_r(kHB1Lo, lane), M = pin_r(kM_Const, lane);
    uint32_t rd = map4_direct(s0, s1, hb0l, hb1l, M);
    uint32_t rm = map4_monokor(s0, s1, hb0l, hb1l, M);
    out_direct[s0]  = (uint16_t)(rd & 0xFFFFu);
    out_direct[s1]  = (uint16_t)(rd >> 16);
    out_monokor[s0] = (uint16_t)(rm & 0xFFFFu);
    out_monokor[s1] = (uint16_t)(rm >> 16);
}

template <int RATE_ID>
__device__ __forceinline__ uint32_t extract_trle_win(
    const uint32_t c_cur[4], const uint32_t c_nxt[4], uint32_t w0_wrap, int cur_stripe, int step
) {
    constexpr int K_STEP = 4 + RATE_ID;
    constexpr int L_BITS = 12 + K_STEP;
    constexpr uint32_t MASK = (1u << L_BITS) - 1u;
    constexpr int N_U32 = (4 + RATE_ID) * 4;
    int bp = step * K_STEP;
    int wi = bp >> 5;
    int sh = bp & 31;
    int wn = wi + 1;
    int bw = cur_stripe * 4;
    uint32_t lo = (wi < bw + 4) ? c_cur[wi - bw] : c_nxt[wi - bw - 4];
    uint32_t hi = (wn == N_U32) ? w0_wrap : ((wn < bw + 4) ? c_cur[wn - bw] : c_nxt[wn - bw - 4]);
    return ((sh == 0) ? lo : __funnelshift_r(lo, hi, (uint32_t)sh)) & MASK;
}

template <int RATE_ID, int N_ATOMS>
__global__ void k_decode_and_gemm_warp_tile(
    const uint4* __restrict__ striped_tile, // [N_STRIPES, 32] uint4 (1 warp tile)
    const uint8_t* __restrict__ A_e4m3,     // [16, K_TILE] row-major E4M3
    uint8_t* __restrict__ out_W_e4m3,       // [N_TILE, K_TILE] row-major E4M3
    float* __restrict__ out_C_f32           // [16, N_TILE] row-major FP32
) {
    constexpr int N_STRIPES = 4 + RATE_ID;
    constexpr int K_STEP    = 4 + RATE_ID;
    constexpr int N_TILE    = N_ATOMS * 8;
    constexpr int K_ATOMS   = 32 / N_ATOMS;
    constexpr int K_TILE    = K_ATOMS * 32;

    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int q = lane & 3;

    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint32_t hb0l = pin_r(kHB0Lo, lane), hb1l = pin_r(kHB1Lo, lane), M = pin_r(kM_Const, lane);

    uint32_t c_cur[4], c_nxt[4];
    uint4 v0 = ld_cache_hint_v4(striped_tile + 0 * 32 + lane, policy);
    c_cur[0] = v0.x; c_cur[1] = v0.y; c_cur[2] = v0.z; c_cur[3] = v0.w;
    uint32_t w0_wrap = v0.x & 0xFFFu;
    uint4 v1 = ld_cache_hint_v4(striped_tile + 1 * 32 + lane, policy);
    c_nxt[0] = v1.x; c_nxt[1] = v1.y; c_nxt[2] = v1.z; c_nxt[3] = v1.w;
    int cur_stripe = 0;

    float d[N_ATOMS][4];
    #pragma unroll
    for (int na = 0; na < N_ATOMS; ++na) { d[na][0] = 0; d[na][1] = 0; d[na][2] = 0; d[na][3] = 0; }

    #pragma unroll
    for (int atom = 0; atom < 32; ++atom) {
        uint32_t s[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int step = atom * 4 + j;
            int need_stripe = ((step * K_STEP) >> 5) >> 2;
            if (need_stripe > cur_stripe) {
                c_cur[0] = c_nxt[0]; c_cur[1] = c_nxt[1]; c_cur[2] = c_nxt[2]; c_cur[3] = c_nxt[3];
                cur_stripe = need_stripe;
                if (cur_stripe + 1 < N_STRIPES) {
                    uint4 vn = ld_cache_hint_v4(striped_tile + (cur_stripe + 1) * 32 + lane, policy);
                    c_nxt[0] = vn.x; c_nxt[1] = vn.y; c_nxt[2] = vn.z; c_nxt[3] = vn.w;
                }
            }
            s[j] = extract_trle_win<RATE_ID>(c_cur, c_nxt, w0_wrap, cur_stripe, step);
        }
        uint32_t b0 = map4_direct(s[0], s[1], hb0l, hb1l, M);
        uint32_t b1 = map4_direct(s[2], s[3], hb0l, hb1l, M);

        int k_atom = atom / N_ATOMS;
        int n_atom = atom % N_ATOMS;
        int row = n_atom * 8 + g;
        int k_base = k_atom * 32;

        // Write decoded E4M3 weights at exact QMMA B-fragment coordinates
        for (int c = 0; c < 4; ++c) {
            out_W_e4m3[row * K_TILE + k_base +      4 * q + c] = (uint8_t)((b0 >> (8 * c)) & 0xFFu);
            out_W_e4m3[row * K_TILE + k_base + 16 + 4 * q + c] = (uint8_t)((b1 >> (8 * c)) & 0xFFu);
        }

        // Load A fragment for m16n8k32.row.col and execute live SM120 QMMA
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int c = 0; c < 4; ++c) {
            a0 |= (uint32_t)A_e4m3[g       * K_TILE + k_base +      4 * q + c] << (8 * c);
            a1 |= (uint32_t)A_e4m3[(g + 8) * K_TILE + k_base +      4 * q + c] << (8 * c);
            a2 |= (uint32_t)A_e4m3[g       * K_TILE + k_base + 16 + 4 * q + c] << (8 * c);
            a3 |= (uint32_t)A_e4m3[(g + 8) * K_TILE + k_base + 16 + 4 * q + c] << (8 * c);
        }
        mxf8_mma(d[n_atom], a0, a1, a2, a3, b0, b1, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    }

    // Store C[16, N_TILE]
    for (int na = 0; na < N_ATOMS; ++na) {
        int n0 = na * 8 + 2 * q;
        out_C_f32[g       * N_TILE + n0    ] = d[na][0];
        out_C_f32[g       * N_TILE + n0 + 1] = d[na][1];
        out_C_f32[(g + 8) * N_TILE + n0    ] = d[na][2];
        out_C_f32[(g + 8) * N_TILE + n0 + 1] = d[na][3];
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    if (strcmp(argv[1], "lut1m") == 0 && argc == 4) {
        constexpr size_t N = 1u << 20;
        uint16_t *dd, *dm;
        CUDA_CHECK(cudaMalloc(&dd, N * 2));
        CUDA_CHECK(cudaMalloc(&dm, N * 2));
        k_dump_1m<<<(N / 2) / 256, 256>>>(dd, dm);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hd(N), hm(N);
        CUDA_CHECK(cudaMemcpy(hd.data(), dd, N * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hm.data(), dm, N * 2, cudaMemcpyDeviceToHost));
        FILE* fd = fopen(argv[2], "wb"); fwrite(hd.data(), 2, N, fd); fclose(fd);
        FILE* fm = fopen(argv[3], "wb"); fwrite(hm.data(), 2, N, fm); fclose(fm);
        cudaFree(dd); cudaFree(dm);
        return 0;
    }
    if (strcmp(argv[1], "tile") == 0 && argc == 8) {
        int rate_id = atoi(argv[2]);
        int n_atoms = atoi(argv[3]); // 8 (K128xN64) or 16 (K64xN128)
        int n_tile = n_atoms * 8;
        int k_tile = (32 / n_atoms) * 32;
        size_t tile_bytes = (size_t)(4 + rate_id) * 16 * 32;

        std::vector<uint8_t> h_ring(tile_bytes), h_A(16 * k_tile);
        FILE* fr = fopen(argv[4], "rb"); if (fread(h_ring.data(), 1, tile_bytes, fr) != tile_bytes) return 3; fclose(fr);
        FILE* fa = fopen(argv[5], "rb"); if (fread(h_A.data(), 1, 16 * k_tile, fa) != (size_t)(16 * k_tile)) return 4; fclose(fa);

        uint4* d_ring; uint8_t *d_A, *d_W; float* d_C;
        CUDA_CHECK(cudaMalloc(&d_ring, tile_bytes));
        CUDA_CHECK(cudaMalloc(&d_A, 16 * k_tile));
        CUDA_CHECK(cudaMalloc(&d_W, n_tile * k_tile));
        CUDA_CHECK(cudaMalloc(&d_C, 16 * n_tile * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_ring, h_ring.data(), tile_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), 16 * k_tile, cudaMemcpyHostToDevice));

        #define DISPATCH(R, NA) \
            if (rate_id == R && n_atoms == NA) k_decode_and_gemm_warp_tile<R, NA><<<1, 32>>>(d_ring, d_A, d_W, d_C)
        DISPATCH(0, 8);  DISPATCH(1, 8);  DISPATCH(2, 8);  DISPATCH(3, 8);  DISPATCH(4, 8);
        DISPATCH(0, 16); DISPATCH(1, 16); DISPATCH(2, 16); DISPATCH(3, 16); DISPATCH(4, 16);
        #undef DISPATCH
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_W(n_tile * k_tile);
        std::vector<float> h_C(16 * n_tile);
        CUDA_CHECK(cudaMemcpy(h_W.data(), d_W, h_W.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));
        FILE* fw = fopen(argv[6], "wb"); fwrite(h_W.data(), 1, h_W.size(), fw); fclose(fw);
        FILE* fc = fopen(argv[7], "wb"); fwrite(h_C.data(), sizeof(float), h_C.size(), fc); fclose(fc);
        cudaFree(d_ring); cudaFree(d_A); cudaFree(d_W); cudaFree(d_C);
        return 0;
    }
    return 1;
}
"""


def test_gpu3_sm120_ptx_bit_exact_1m_and_t256_qmma(tmp_path: Path) -> None:
    """Verify bit-exact 2^20 parity + all 5 rates T=256 streaming + QMMA on live GPU 3 SM120."""
    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available")

    cu_path = tmp_path / "gpu3_parity.cu"
    bin_path = tmp_path / "gpu3_parity"
    cu_path.write_text(_GPU3_PARITY_CUDA_SRC, encoding="utf-8")

    subprocess.run(
        [nvcc, "-O3", "-gencode", "arch=compute_120a,code=sm_120a", str(cu_path), "-o", str(bin_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "3"

    # 1. Exhaustive 2^20 = 1,048,576 state parity for BOTH locked direct and monokor.
    dir_bin = tmp_path / "lut_direct.bin"
    mono_bin = tmp_path / "lut_monokor.bin"
    subprocess.run([str(bin_path), "lut1m", str(dir_bin), str(mono_bin)], env=env, check=True)

    gpu_dir = np.fromfile(dir_bin, dtype=np.uint8).reshape(1 << 20, 2)
    gpu_mono = np.fromfile(mono_bin, dtype=np.uint8).reshape(1 << 20, 2)
    py_dir = build_codebook_e4m3_bytes("r40", bit_mode=BIT_MODE_DIRECT)
    py_mono = build_codebook_e4m3_bytes("r40", bit_mode=BIT_MODE_MONOKOR)
    assert int(np.count_nonzero(gpu_dir != py_dir)) == 0
    assert int(np.count_nonzero(gpu_mono != py_mono)) == 0

    # 2. End-to-end T=256 warp-striped streaming decode + live SM120 m16n8k32 QMMA across all 5 rates & K64/K128.
    rng = np.random.default_rng(20261223)
    valid_a_bytes = np.array([b for b in range(256) if (b & 0x7F) <= 0x48], dtype=np.uint8)

    for rate_id, rate in enumerate(RATES):
        k_step = K_STEP[rate]
        for tile_mode in ("K128", "K64"):
            spec = LANE_RING_SPECS[tile_mode]
            u_steps = rng.integers(0, 1 << k_step, size=(1, 1, WARP_LANES, TILE_STEPS), dtype=np.uint32)
            canonical = pack_ring_bytes(u_steps, rate)
            striped = repack_tiles_to_sm120_lane_ring(canonical, rate, tile_mode=tile_mode)

            a_e4 = rng.choice(valid_a_bytes, size=(16, spec.k_tile))
            ring_f = tmp_path / f"ring_{rate}_{tile_mode}.bin"
            a_f = tmp_path / f"a_{rate}_{tile_mode}.bin"
            w_f = tmp_path / f"w_{rate}_{tile_mode}.bin"
            c_f = tmp_path / f"c_{rate}_{tile_mode}.bin"
            striped.tofile(ring_f)
            a_e4.tofile(a_f)

            subprocess.run(
                [str(bin_path), "tile", str(rate_id), str(spec.n_atoms), str(ring_f), str(a_f), str(w_f), str(c_f)],
                env=env,
                check=True,
            )

            gpu_w = np.fromfile(w_f, dtype=np.uint8).reshape(spec.n_tile, spec.k_tile)
            gpu_c = np.fromfile(c_f, dtype=np.float32).reshape(16, spec.n_tile)

            py_w = decode_sm120_lane_ring_matrix_e4m3(striped, rate, tile_mode=tile_mode)
            assert np.array_equal(gpu_w, py_w), f"Decoded weight byte mismatch on {rate}/{tile_mode}"

            a_f32 = E4M3_F32_TABLE[a_e4]
            w_f32 = decode_sm120_lane_ring_matrix_f32(striped, rate, s0=None, tile_mode=tile_mode)
            ref_c = a_f32 @ w_f32.T
            max_abs = float(np.max(np.abs(gpu_c - ref_c)))
            assert max_abs < 1e-4, f"QMMA GEMM mismatch on {rate}/{tile_mode}: max_abs={max_abs}"
