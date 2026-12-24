#!/usr/bin/env python3
"""Distributed 8x H100 PTQ orchestrator for TrellisMX v2 (procedural NPK 2.0).

Implements the three-stage Post-Training Quantization pipeline for DeepSeek-V4.1-Flash-1214:
  - Lock Precondition: Refuses to start unless `spec/npk2_lock.json` exists and hash-matches
    `(bit_mode, M_CONST, C_CONST, layout_version)`.
  - Stage 0: Distributed EP=8 layer-streaming calibration capture over P_CAL (55/45 domain-rebalanced)
    using exact DS41-1214 forward semantics (mHC + Engram + MLA + Compressor + two-level DSA Indexer
    + chunked online-softmax sparse attention + MoE), collecting routing counts/mass, RTN-student
    ESS-clipped KL-LDLQ importance weights with cross-seed Spearman rho check, and separate 3-matrix
    sensitivity profiles (gate, up, down).
  - Stage 1: Empirical-Bayes shrunk, 5-bootstrap global cross-layer Lagrangian DP allocator across
    all decoupled `(r_gate, r_up, r_down)` units (1,152 equal-size units/layer on DS41) targeting
    `2.445 bpw` inclusive of `s0` overhead (`0.0067 bpw` at TP=2), with `--smoke-layers` support.
  - Stage 2: Distributed EP=8 layer-by-layer streaming encoding accumulating per-rank local expert
    Hessians (`H_in`, `H_down`) and stratified coupled snapshots in memory (zero TiB Hessian disk
    dump), executing the compiled `encoder.viterbi_npk2` CurveTQ `half2` tail-biting Viterbi CUDA
    kernel (`UTCVQ2-E4M3`, `U=4,096`, `L_r=12+k_step`, `trle-v1`, `N4 x K64` tiles), LLVQ Alg. 3
    Hessian-metric post-encode FP16 `s0` projection (gain absorbed directly into strictly positive
    normal FP16 `s0`), exact non-commuting rotation order matching SM120 PostFFN (`H512` on FC1
    input only; `H128`/`H64` on FC2 input + `down_svh` before `H512` on FC2 output), Parallel
    Coupled W2 with stratified 85/15 held-out margin guard (`nse_cpl < 0.98 * nse_std`), per-row
    FP16 `s0_dense`, and Step-0 zero-perturbation Rank-64 BF16 MoE residual sidecar -> writes
    verified v3 procedural-npk2 safetensors checkpoints + `trellismx_v2_manifest.json` with exact
    `achieved_bpw`, SHA-256 hashes, and `--resume` per-layer idempotence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import safe_open, save_file

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from dense_sidecar_init import (  # noqa: E402
    compute_layer_dense_scales,
    init_moe_residual_sidecar,
)
from ds41_1214_loader import (  # noqa: E402
    CANONICAL_EXPERT_PROJS,
    DS41ShardLoader,
    apply_swiglu_cap,
    compute_ds41_router,
    dequantize_packed_expert,
)
from ds41_exact_forward import (  # noqa: E402
    DS41NgramHasher,
    EngramLayout,
    SharedAttnState,
    make_identity_pre_mix,
    run_ds41_final_head,
    run_ds41_layer_post_ffn,
    run_ds41_layer_pre_ffn,
    run_ds41_moe_ep,
)
import npk2_spec  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen TrellisMX v2 (procedural NPK 2.0 / UTCVQ2-E4M3) Codec Constants
# Imported normatively from `encoder/npk2_spec.py` + `spec/npk2_lock.json`.
# ---------------------------------------------------------------------------

SCHEMA_VERSION = npk2_spec.SCHEMA_VERSION
DISPLAY_NAME = npk2_spec.DISPLAY_NAME
CODEC_LABEL = npk2_spec.CODEC_NAME
CODEC_VARIANT = npk2_spec.CODEC_VARIANT
LAYOUT_VERSION = npk2_spec.LAYOUT_VERSION  # "trle-v1"
LOCKED_MODE = npk2_spec.LOCKED_MODE  # "direct"
LOCKED_BIT_MODE = npk2_spec.BIT_MODE  # 0

TILE_ROWS, TILE_K = npk2_spec.LOGICAL_RING_BLOCK_SHAPE  # (4, 64)
TILE_WEIGHTS = npk2_spec.TILE_WEIGHTS  # 256
TILE_STEPS = npk2_spec.TILE_STEPS  # 128
VECTOR_DIM = npk2_spec.VECTOR_DIM  # 2
STATE_BITS = npk2_spec.STATE_BITS  # 12
NUM_STATES = npk2_spec.U_STATES  # 4,096 constant survivor states across all 5 rates

FP16_MIN_NORMAL = float(npk2_spec.S0_FP16_MIN_NORMAL)  # 2^-14 (strictly above FP16 subnormals)
FP16_MAX_SAFE = 65000.0

PAL_HB16: tuple[int, ...] = npk2_spec.PAL_HB16
M_CONST = npk2_spec.M_CONST  # 0x61C86A4D
C_CONST = npk2_spec.C_CONST  # 0x85EBCA6B

DEFAULT_LOCK_PATH = npk2_spec.LOCK_FILE_PATH


@dataclass(frozen=True)
class RateSpec:
    rate_id: int
    name: str
    bpw: float
    k_step: int
    window_bits: int  # L_r = 12 + k_step
    tile_bytes: int  # 16 * k_step (16B-aligned)
    sqnr_db_direct: float
    sqnr_db_monokor: float
    gain_direct: float
    gain_monokor: float

    @property
    def n_branches(self) -> int:
        return 1 << self.k_step

    @property
    def ring_bits(self) -> int:
        return TILE_STEPS * self.k_step

    @property
    def n_u32_words(self) -> int:
        return self.tile_bytes // 4

    def gain(self, bit_mode: str) -> float:
        return self.gain_monokor if bit_mode == "monokor" else self.gain_direct

    def distortion_sigma2(self, bit_mode: str) -> float:
        sqnr = self.sqnr_db_monokor if bit_mode == "monokor" else self.sqnr_db_direct
        return float(10.0 ** (-sqnr / 10.0))


# Silicon-verified 131K SQNR (M_CONST=0x61C86A4D, C_CONST=0x85EBCA6B) and npk2_spec default gains.
RATE_MENU: tuple[RateSpec, ...] = (
    RateSpec(0, "r20", 2.0, 4, 16, 64, 11.645, 11.672, npk2_spec.DEFAULT_GAIN["r20"], npk2_spec.DEFAULT_GAIN_MONOKOR["r20"]),
    RateSpec(1, "r25", 2.5, 5, 17, 80, 14.548, 14.571, npk2_spec.DEFAULT_GAIN["r25"], npk2_spec.DEFAULT_GAIN_MONOKOR["r25"]),
    RateSpec(2, "r30", 3.0, 6, 18, 96, 17.444, 17.486, npk2_spec.DEFAULT_GAIN["r30"], npk2_spec.DEFAULT_GAIN_MONOKOR["r30"]),
    RateSpec(3, "r35", 3.5, 7, 19, 112, 20.282, 20.339, npk2_spec.DEFAULT_GAIN["r35"], npk2_spec.DEFAULT_GAIN_MONOKOR["r35"]),
    RateSpec(4, "r40", 4.0, 8, 20, 128, 23.139, 23.150, npk2_spec.DEFAULT_GAIN["r40"], npk2_spec.DEFAULT_GAIN_MONOKOR["r40"]),
)
RATE_BY_NAME: dict[str, RateSpec] = {r.name: r for r in RATE_MENU}
RATE_BY_ID: dict[int, RateSpec] = {r.rate_id: r for r in RATE_MENU}


# ---------------------------------------------------------------------------
# Signed NPK2 Lock Precondition (`spec/npk2_lock.json` via `encoder/npk2_spec.py`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NPK2LockSpec:
    bit_mode: Literal["direct", "monokor"]
    bit_mode_int: int
    m_const: int
    c_const: int
    layout_version: str
    codec_variant: str
    lock_sha256: str
    lock_path: Path

    @property
    def variant(self) -> str:
        return self.codec_variant


def validate_npk2_lock(
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    *,
    expected_bit_mode: str | int | None = None,
    expected_layout_version: str = LAYOUT_VERSION,
) -> NPK2LockSpec:
    """Validate `spec/npk2_lock.json` via `npk2_spec.verify_lock_file`; raise RuntimeError on any failure."""
    p = Path(lock_path)
    if not p.is_file():
        raise RuntimeError(
            f"NPK2 lock precondition failed: required lock file not found at {p}. "
            "PTQ refuses to start until the codec mode lock is present and verified."
        )
    try:
        raw_doc = json.loads(p.read_text(encoding="utf-8"))
        body = npk2_spec.verify_lock_file(p)
    except Exception as exc:
        raise RuntimeError(f"NPK2 lock precondition failed for {p}: {exc}") from exc

    bm_int = npk2_spec.normalize_bit_mode(body["bit_mode"])
    bm_str: Literal["direct", "monokor"] = "monokor" if bm_int == npk2_spec.BIT_MODE_MONOKOR else "direct"
    layout_ver = str(body["layout_version"])

    if expected_bit_mode is not None:
        exp_int = npk2_spec.normalize_bit_mode(expected_bit_mode)
        if exp_int != bm_int:
            raise RuntimeError(
                f"NPK2 lock precondition failed: requested bit_mode={expected_bit_mode!r} "
                f"conflicts with locked bit_mode={bm_str!r} ({bm_int}) in {p}"
            )
    if layout_ver != expected_layout_version:
        raise RuntimeError(
            f"NPK2 lock precondition failed: layout_version={layout_ver!r} "
            f"does not match expected {expected_layout_version!r} in {p}"
        )

    return NPK2LockSpec(
        bit_mode=bm_str,
        bit_mode_int=bm_int,
        m_const=npk2_spec.M_CONST,
        c_const=npk2_spec.C_CONST,
        layout_version=layout_ver,
        codec_variant=str(body["codec_variant"]),
        lock_sha256=str(raw_doc["lock_sha256"]),
        lock_path=p,
    )


# ---------------------------------------------------------------------------
# Compiled CUDA Viterbi Extension Cache (`encoder.viterbi_npk2`)
# ---------------------------------------------------------------------------

_VITERBI_NPK2_MOD: Any = None
_VITERBI_CUDA_TABLES: dict[tuple[str, str, str], Any] = {}


def _get_viterbi_cuda_backend(rate: RateSpec, bit_mode: str, device: torch.device) -> tuple[Any, Any]:
    """Lazily import `encoder.viterbi_npk2` and cache its GPU `CodebookTable` per `(rate, mode, device)`."""
    global _VITERBI_NPK2_MOD
    if _VITERBI_NPK2_MOD is None:
        try:
            from . import viterbi_npk2 as _vn  # type: ignore[import-not-found]
        except ImportError:
            import viterbi_npk2 as _vn  # type: ignore[no-redef]
        _VITERBI_NPK2_MOD = _vn

    key = (rate.name, bit_mode, str(device))
    tbl = _VITERBI_CUDA_TABLES.get(key)
    if tbl is None:
        tbl = _VITERBI_NPK2_MOD.build_codebook_table(
            rate.name,
            mode=bit_mode,
            M_const=M_CONST,
            C_const=C_CONST,
            device=device,
        )
        _VITERBI_CUDA_TABLES[key] = tbl
    return _VITERBI_NPK2_MOD, tbl


# ---------------------------------------------------------------------------
# Bit-Exact UTCVQ2-E4M3 Codeword Map & `trle-v1` Time-Reversed Little-Endian Ring
# ---------------------------------------------------------------------------

_CODEBOOK_CACHE: dict[tuple[int, str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def decode_transition_words_e4m3_bytes(
    words_i64: torch.Tensor,
    bit_mode: Literal["direct", "monokor"] = LOCKED_MODE,  # type: ignore[assignment]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map `L_r`-bit transition words to exact pairs of E4M3 `uint8` bytes `(e0_u8, e1_u8)`.

    Uses locked constants `M_CONST = 0x61C86A4D`, `C_CONST = 0x85EBCA6B` from `npk2_spec`.
    """
    if bit_mode not in ("monokor", "direct"):
        raise ValueError(f"Unsupported bit_mode {bit_mode!r}; expected 'direct' or 'monokor'")
    w = words_i64.to(torch.int64)
    h = (w * M_CONST + C_CONST) & 0xFFFFFFFF
    u0 = ((h >> 16) & 0xFF).to(torch.uint8)
    u1 = ((h >> 24) & 0xFF).to(torch.uint8)
    pal = torch.tensor(PAL_HB16, dtype=torch.uint8, device=w.device)

    def _map_byte(u: torch.Tensor) -> torch.Tensor:
        if bit_mode == "monokor":
            sgn = (~u) & 0x80
            mag7 = torch.where(u < 128, 127 - u, u - 128)
            hb = pal[((mag7 >> 3) & 0x0F).to(torch.long)]
            m2 = (mag7 >> 1) & 0x03
            return (sgn | hb | m2).to(torch.uint8)
        hb = pal[((u >> 2) & 0x0F).to(torch.long)]
        return (hb | (u & 0x83)).to(torch.uint8)

    return _map_byte(u0), _map_byte(u1)


def get_utcvq2_codebook(
    rate: RateSpec,
    bit_mode: Literal["monokor", "direct"],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached `(c0_scaled, c1_scaled, c0_raw_e4m3, c1_raw_e4m3)` of shape `[B, U]`."""
    key = (rate.rate_id, bit_mode, str(device))
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached
    total_words = 1 << rate.window_bits
    words = torch.arange(total_words, dtype=torch.int64, device=device)
    e0_u8, e1_u8 = decode_transition_words_e4m3_bytes(words, bit_mode=bit_mode)
    raw0 = e0_u8.view(torch.float8_e4m3fn).to(torch.float32).reshape(rate.n_branches, NUM_STATES).contiguous()
    raw1 = e1_u8.view(torch.float8_e4m3fn).to(torch.float32).reshape(rate.n_branches, NUM_STATES).contiguous()
    g = float(rate.gain(bit_mode))
    sc0 = (raw0 * g).contiguous()
    sc1 = (raw1 * g).contiguous()
    _CODEBOOK_CACHE[key] = (sc0, sc1, raw0, raw1)
    return sc0, sc1, raw0, raw1


def pack_circular_ring_v2_le(symbols_fwd: torch.Tensor, k_step: int) -> torch.Tensor:
    """Pack closed Viterbi symbols `u_fwd[0..127]` into the `trle-v1` time-reversed little-endian ring."""
    if symbols_fwd.shape[-1] != TILE_STEPS:
        raise ValueError(f"Expected {TILE_STEPS} trellis steps, got {symbols_fwd.shape[-1]}")
    lead = symbols_fwd.shape[:-1]
    sym_rev = symbols_fwd.reshape(-1, TILE_STEPS).flip(dims=[1]).to(torch.int64)
    n_tiles = sym_rev.shape[0]
    dev = sym_rev.device
    bit_shifts = torch.arange(0, k_step, dtype=torch.int64, device=dev)
    bits = ((sym_rev.unsqueeze(-1) >> bit_shifts) & 1).reshape(n_tiles, TILE_STEPS * k_step)
    n_bytes = (TILE_STEPS * k_step) // 8
    byte_shifts = torch.arange(0, 8, dtype=torch.int64, device=dev)
    packed = (bits.reshape(n_tiles, n_bytes, 8) << byte_shifts).sum(dim=-1).to(torch.uint8)
    return packed.reshape(*lead, n_bytes).contiguous()


def unpack_circular_ring_words_v2_le(packed_bytes: torch.Tensor, rate: RateSpec) -> torch.Tensor:
    """Unpack `trle-v1` little-endian `uint32` ring `[..., tile_bytes]` uint8 into `w[t']` `[..., 128]` int64."""
    if packed_bytes.shape[-1] != rate.tile_bytes:
        raise ValueError(f"Expected {rate.tile_bytes} bytes/tile for {rate.name}, got {packed_bytes.shape[-1]}")
    lead = packed_bytes.shape[:-1]
    dev = packed_bytes.device
    pb = packed_bytes.reshape(-1, rate.tile_bytes).to(torch.int64)
    n_tiles = pb.shape[0]
    n_words = rate.n_u32_words

    w_bytes = pb.reshape(n_tiles, n_words, 4)
    u32_words = (
        w_bytes[:, :, 0]
        | (w_bytes[:, :, 1] << 8)
        | (w_bytes[:, :, 2] << 16)
        | (w_bytes[:, :, 3] << 24)
    )

    t_prime = torch.arange(TILE_STEPS, dtype=torch.int64, device=dev)
    pos = t_prime * rate.k_step
    word_idx = pos >> 5
    next_word_idx = (word_idx + 1) % n_words
    bit_off = pos & 31
    mask_l = (1 << rate.window_bits) - 1

    lo = u32_words[:, word_idx]
    hi = u32_words[:, next_word_idx]
    lo_part = lo >> bit_off.unsqueeze(0)
    hi_shift = (32 - bit_off).unsqueeze(0)
    hi_part = torch.where(bit_off.unsqueeze(0) > 0, (hi & mask_l) << hi_shift, torch.zeros_like(lo_part))
    words = (lo_part | hi_part) & mask_l
    return words.reshape(*lead, TILE_STEPS)


@torch.no_grad()
def decode_utcvq2_tiles_raw_e4m3(
    packed_bytes: torch.Tensor,
    rate: RateSpec,
    *,
    bit_mode: Literal["direct", "monokor"] = LOCKED_MODE,  # type: ignore[assignment]
) -> torch.Tensor:
    """Decode `trle-v1` packed tiles `[..., tile_bytes]` to UNSCALED raw E4M3 FP32 `[..., 256]`.

    Under the Gain Absorption Law, `W_hat_rot[n, k] = s0[n] * E4M3(byte)` directly uses this output.
    Uses the compiled `encoder.viterbi_npk2` CUDA decoder when `packed_bytes.is_cuda`.
    """
    if packed_bytes.is_cuda:
        vn, tbl = _get_viterbi_cuda_backend(rate, bit_mode, packed_bytes.device)
        flat = packed_bytes.reshape(-1, rate.tile_bytes).contiguous()
        q_raw = vn.decode_packed_tiles(flat, rate.name, gain=1.0, mode=bit_mode, table=tbl)
        return q_raw.reshape(*packed_bytes.shape[:-1], TILE_WEIGHTS)
    words = unpack_circular_ring_words_v2_le(packed_bytes, rate)
    e0_u8, e1_u8 = decode_transition_words_e4m3_bytes(words, bit_mode=bit_mode)
    w0 = e0_u8.view(torch.float8_e4m3fn).to(torch.float32)
    w1 = e1_u8.view(torch.float8_e4m3fn).to(torch.float32)
    return torch.stack((w0, w1), dim=-1).reshape(*packed_bytes.shape[:-1], TILE_WEIGHTS)


@torch.no_grad()
def decode_utcvq2_tiles(
    packed_bytes: torch.Tensor,
    rate: RateSpec,
    *,
    bit_mode: Literal["direct", "monokor"] = LOCKED_MODE,  # type: ignore[assignment]
) -> torch.Tensor:
    """Decode `trle-v1` packed tiles `[..., tile_bytes]` to gain-scaled unit-Gaussian FP32 `[..., 256]`."""
    return decode_utcvq2_tiles_raw_e4m3(packed_bytes, rate, bit_mode=bit_mode) * float(rate.gain(bit_mode))


# ---------------------------------------------------------------------------
# Explicit 2D Tile Geometry (`N4 x K64` = 256 weights/ring)
# ---------------------------------------------------------------------------

def tile_matrix_n4_k64(mat: torch.Tensor) -> torch.Tensor:
    """Reshape `[N, K]` matrix into `[N // 4, K // 64, 256]` (`N4 x K64` 2D lane circular rings)."""
    n, k = mat.shape
    if n % TILE_ROWS != 0 or k % TILE_K != 0:
        raise ValueError(f"Matrix shape {(n, k)} must be divisible by 2D tile shape ({TILE_ROWS}, {TILE_K})")
    return mat.reshape(n // TILE_ROWS, TILE_ROWS, k // TILE_K, TILE_K).transpose(1, 2).reshape(
        n // TILE_ROWS, k // TILE_K, TILE_WEIGHTS
    ).contiguous()


def untile_matrix_n4_k64(tiles: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Inverse of `tile_matrix_n4_k64`: `[N // 4, K // 64, 256]` -> `[N, K]`."""
    return (
        tiles.reshape(n // TILE_ROWS, k // TILE_K, TILE_ROWS, TILE_K)
        .transpose(1, 2)
        .reshape(n, k)
        .contiguous()
    )


# ---------------------------------------------------------------------------
# Exact Non-Commuting Coupled Hadamard Rotations (Matching SM120 PostFFN Order)
# ---------------------------------------------------------------------------

def rademacher_vector(length: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return (torch.randint(0, 2, (length,), generator=g) * 2 - 1).to(torch.float32).to(device)


def largest_pow2_divisor(n: int, cap: int) -> int:
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def select_inter_hadamard_block(inter_local: int) -> int:
    """Select intermediate Hadamard block size: H128 when `inter_local % 128 == 0` (TP1/TP2), else H64 (TP4)."""
    if inter_local % 128 == 0:
        return 128
    if inter_local % 64 == 0:
        return 64
    return largest_pow2_divisor(inter_local, 64)


def block_hadamard(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform along the last dimension in blocks of `block_size`."""
    if block_size <= 1:
        return x
    if block_size & (block_size - 1) != 0:
        raise ValueError(f"block_size={block_size} must be a power of two")
    orig_shape = x.shape
    last = orig_shape[-1]
    if last % block_size != 0:
        raise ValueError(f"Last dim {last} is not divisible by block_size={block_size}")
    y = x.to(torch.float32).reshape(-1, last // block_size, block_size)
    h = 1
    while h < block_size:
        y = y.reshape(-1, last // block_size, block_size // (2 * h), 2, h)
        a = y[:, :, :, 0, :]
        b = y[:, :, :, 1, :]
        y = torch.stack((a + b, a - b), dim=3).reshape(-1, last // block_size, block_size)
        h *= 2
    y = y * (block_size**-0.5)
    return y.reshape(orig_shape).to(x.dtype)


def rotate_fc1_w13(w: torch.Tensor, suh: torch.Tensor, *, h_hidden: int = 512) -> torch.Tensor:
    """Rotate FC1 (`gate` or `up`) `[I_local, H]` on K input axis ONLY (`H512` + `suh`).

    `H_inter` is strictly NEVER folded into W13 output rows because SwiGLU + 10.0 clamp is nonlinear.
    Forward serving invariant: `x_rot = H512(x) * suh` -> `x_rot @ W_rot^T == x @ W^T`.
    """
    hb = largest_pow2_divisor(w.shape[1], h_hidden)
    return (block_hadamard(w.to(torch.float32), hb) * suh.to(device=w.device, dtype=torch.float32).unsqueeze(0)).contiguous()


def unrotate_fc1_w13(w_rot: torch.Tensor, suh: torch.Tensor, *, h_hidden: int = 512) -> torch.Tensor:
    """Exact inverse of `rotate_fc1_w13`."""
    hb = largest_pow2_divisor(w_rot.shape[1], h_hidden)
    return block_hadamard(w_rot.to(torch.float32) * suh.to(device=w_rot.device, dtype=torch.float32).unsqueeze(0), hb).contiguous()


def rotate_fc2_w2(
    w: torch.Tensor,
    down_in_signs: torch.Tensor,
    down_svh: torch.Tensor,
    *,
    h_hidden: int = 512,
) -> torch.Tensor:
    """Rotate FC2 (`down`) `[H, I_local]` matching the exact SM120 PostFFN epilogue operation order.

    SM120 PostFFN executes:
      1. `moe_term = H512^T(moe_sum)` (where `moe_sum = a_rot @ W2_rot^T`, `a_rot = H_inter(a) * down_in_signs`)
      2. `moe_term = moe_term * down_svh`
    Therefore rows are multiplied by `down_svh` BEFORE applying `H512` along the output axis:
      `W2_rot = H512 @ diag(down_svh) @ (H_inter(W2) * down_in_signs)`
    satisfying `H512^T(W2_rot @ (H_inter(a) * down_in_signs)) * down_svh == W2 @ a`.
    """
    hb_in = select_inter_hadamard_block(w.shape[1])
    hb_out = largest_pow2_divisor(w.shape[0], h_hidden)
    y = block_hadamard(w.to(torch.float32), hb_in) * down_in_signs.to(device=w.device, dtype=torch.float32).unsqueeze(0)
    y = block_hadamard((y * down_svh.to(device=w.device, dtype=torch.float32).unsqueeze(1)).t(), hb_out).t()
    return y.contiguous()


def unrotate_fc2_w2(
    w_rot: torch.Tensor,
    down_in_signs: torch.Tensor,
    down_svh: torch.Tensor,
    *,
    h_hidden: int = 512,
) -> torch.Tensor:
    """Exact inverse of `rotate_fc2_w2`."""
    hb_in = select_inter_hadamard_block(w_rot.shape[1])
    hb_out = largest_pow2_divisor(w_rot.shape[0], h_hidden)
    y = block_hadamard(w_rot.to(torch.float32).t(), hb_out).t() * down_svh.to(device=w_rot.device, dtype=torch.float32).unsqueeze(1)
    y = block_hadamard(y * down_in_signs.to(device=w_rot.device, dtype=torch.float32).unsqueeze(0), hb_in)
    return y.contiguous()


def rotate_hessian_col(h_mat: torch.Tensor | None, signs: torch.Tensor, block_size: int) -> torch.Tensor | None:
    """Transform input Hessian `H` into rotated coordinates `H' = (diag(s) H_blk) H (diag(s) H_blk)^T`."""
    if h_mat is None:
        return None
    dev = signs.device
    hb = largest_pow2_divisor(h_mat.shape[0], block_size)
    s = signs.to(device=dev, dtype=torch.float32)
    t = block_hadamard(h_mat.to(device=dev, dtype=torch.float32), hb) * s.unsqueeze(0)
    t = block_hadamard(t.t(), hb) * s.unsqueeze(0)
    t = t.t().contiguous()
    return 0.5 * (t + t.t())


# ---------------------------------------------------------------------------
# CurveTQ half2 Tail-Biting Viterbi (CUDA `viterbi_npk2` + CPU/Beam Fallback)
# ---------------------------------------------------------------------------

def _viterbi_pass_exact(
    x_pairs: torch.Tensor,  # [N_tiles, T_steps, 2] float32
    d_pairs: torch.Tensor,  # [N_tiles, T_steps, 2] float32
    c0: torch.Tensor,  # [B, U] float32
    c1: torch.Tensor,  # [B, U] float32
    rate: RateSpec,
    *,
    arithmetic: Literal["half2", "fp32"] = "half2",
    init_states: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact U=4,096 PyTorch reference Viterbi pass (CPU fallback)."""
    n_tiles, n_steps, _ = x_pairs.shape
    dev = x_pairs.device
    b_size = rate.n_branches
    q_size = NUM_STATES // b_size

    dp_dtype = torch.float16 if arithmetic == "half2" else torch.float32
    c0_d = c0.to(dp_dtype).unsqueeze(0)
    c1_d = c1.to(dp_dtype).unsqueeze(0)

    if init_states is None:
        cost = torch.zeros((n_tiles, NUM_STATES), dtype=dp_dtype, device=dev)
    else:
        inf_val = 30000.0 if dp_dtype == torch.float16 else 1e30
        cost = torch.full((n_tiles, NUM_STATES), inf_val, dtype=dp_dtype, device=dev)
        cost.scatter_(1, init_states.to(torch.long).unsqueeze(1), 0.0)

    backptr = torch.empty((n_steps, n_tiles, NUM_STATES), dtype=torch.uint8, device=dev)

    for t in range(n_steps):
        x0 = x_pairs[:, t, 0].to(dp_dtype).view(n_tiles, 1, 1)
        x1 = x_pairs[:, t, 1].to(dp_dtype).view(n_tiles, 1, 1)
        d0 = d_pairs[:, t, 0].to(dp_dtype).view(n_tiles, 1, 1)
        d1 = d_pairs[:, t, 1].to(dp_dtype).view(n_tiles, 1, 1)

        prev_exp = cost.view(n_tiles, b_size, q_size, 1).expand(n_tiles, b_size, q_size, b_size).reshape(
            n_tiles, b_size, NUM_STATES
        )
        e0 = x0 - c0_d
        e1 = x1 - c1_d
        bm = d0 * (e0 * e0) + d1 * (e1 * e1)
        if dp_dtype == torch.float16:
            bm = bm.clamp(max=30000.0)
            cand = (prev_exp + bm).clamp(max=60000.0)
        else:
            cand = prev_exp + bm

        best_cost, best_hi = cand.min(dim=1)
        min_c = best_cost.amin(dim=1, keepdim=True)
        cost = best_cost - min_c
        backptr[t] = best_hi.to(torch.uint8)

    return cost, backptr


def _viterbi_pass_beam(
    x_pairs: torch.Tensor,
    d_pairs: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    rate: RateSpec,
    beam_width: int,
    *,
    arithmetic: Literal["half2", "fp32"] = "half2",
    init_states: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Beam-pruned Viterbi over the exact U=4,096 UTCVQ2 graph for fast CPU smoke runs."""
    n_tiles, n_steps, _ = x_pairs.shape
    dev = x_pairs.device
    b_size = rate.n_branches
    k_step = rate.k_step
    mask_u = NUM_STATES - 1
    bw = min(max(1, int(beam_width)), NUM_STATES)

    dp_dtype = torch.float16 if arithmetic == "half2" else torch.float32
    c0_flat = c0.reshape(-1).to(dp_dtype)
    c1_flat = c1.reshape(-1).to(dp_dtype)
    syms = torch.arange(b_size, dtype=torch.int64, device=dev).view(1, 1, b_size)

    if init_states is None:
        init_grid = torch.linspace(0, NUM_STATES - 1, steps=bw, device=dev).to(torch.int64)
        active_states = init_grid.unsqueeze(0).expand(n_tiles, bw).contiguous()
        active_cost = torch.zeros((n_tiles, bw), dtype=dp_dtype, device=dev)
    else:
        active_states = init_states.to(torch.int64).unsqueeze(1).expand(n_tiles, bw).contiguous()
        inf_val = 30000.0 if dp_dtype == torch.float16 else 1e30
        active_cost = torch.full((n_tiles, bw), inf_val, dtype=dp_dtype, device=dev)
        active_cost[:, 0] = 0.0

    hist_states = torch.empty((n_steps, n_tiles, bw), dtype=torch.int32, device=dev)
    hist_prev_slot = torch.empty((n_steps, n_tiles, bw), dtype=torch.int16, device=dev)

    for t in range(n_steps):
        w = (active_states.unsqueeze(-1) << k_step) | syms
        s_next = w & mask_u
        x0 = x_pairs[:, t, 0].to(dp_dtype).view(n_tiles, 1, 1)
        x1 = x_pairs[:, t, 1].to(dp_dtype).view(n_tiles, 1, 1)
        d0 = d_pairs[:, t, 0].to(dp_dtype).view(n_tiles, 1, 1)
        d1 = d_pairs[:, t, 1].to(dp_dtype).view(n_tiles, 1, 1)
        e0 = x0 - c0_flat[w]
        e1 = x1 - c1_flat[w]
        bm = d0 * (e0 * e0) + d1 * (e1 * e1)
        if dp_dtype == torch.float16:
            bm = bm.clamp(max=30000.0)
            cand = (active_cost.unsqueeze(-1) + bm).clamp(max=60000.0)
        else:
            cand = active_cost.unsqueeze(-1) + bm

        cand_flat = cand.reshape(n_tiles, bw * b_size)
        snext_flat = s_next.reshape(n_tiles, bw * b_size)
        top_vals, top_idx = torch.topk(cand_flat, k=bw, dim=1, largest=False, sorted=True)
        next_states = snext_flat.gather(1, top_idx)
        prev_slot = torch.div(top_idx, b_size, rounding_mode="floor")

        active_cost = top_vals - top_vals[:, :1]
        active_states = next_states
        hist_states[t] = next_states.to(torch.int32)
        hist_prev_slot[t] = prev_slot.to(torch.int16)

    return active_cost, hist_states, hist_prev_slot


def _backtrace_exact(end_states: torch.Tensor, backptr: torch.Tensor, rate: RateSpec) -> tuple[torch.Tensor, torch.Tensor]:
    n_steps, n_tiles, _ = backptr.shape
    dev = backptr.device
    k_step = rate.k_step
    q_size = NUM_STATES // rate.n_branches
    sym_mask = rate.n_branches - 1
    states = torch.empty((n_tiles, n_steps + 1), dtype=torch.int64, device=dev)
    symbols = torch.empty((n_tiles, n_steps), dtype=torch.int64, device=dev)
    cur = end_states.to(torch.int64)
    states[:, n_steps] = cur
    tile_idx = torch.arange(n_tiles, device=dev)
    for t in range(n_steps - 1, -1, -1):
        hi = backptr[t, tile_idx, cur].to(torch.int64)
        symbols[:, t] = cur & sym_mask
        cur = hi * q_size + (cur >> k_step)
        states[:, t] = cur
    return states, symbols


def _backtrace_beam(end_slots: torch.Tensor, hist_states: torch.Tensor, hist_prev_slot: torch.Tensor, rate: RateSpec) -> torch.Tensor:
    n_steps, n_tiles, _ = hist_states.shape
    dev = hist_states.device
    sym_mask = rate.n_branches - 1
    symbols = torch.empty((n_tiles, n_steps), dtype=torch.int64, device=dev)
    slot = end_slots.to(torch.int64)
    tile_idx = torch.arange(n_tiles, device=dev)
    for t in range(n_steps - 1, -1, -1):
        st = hist_states[t, tile_idx, slot].to(torch.int64)
        symbols[:, t] = st & sym_mask
        slot = hist_prev_slot[t, tile_idx, slot].to(torch.int64)
    return symbols


def _symbols_seam_state(symbols_fwd: torch.Tensor, k_step: int) -> torch.Tensor:
    n_tail = (STATE_BITS + k_step - 1) // k_step
    tail = symbols_fwd[:, -n_tail:]
    acc = torch.zeros((symbols_fwd.shape[0],), dtype=torch.int64, device=symbols_fwd.device)
    for j in range(n_tail):
        acc = (acc << k_step) | tail[:, j]
    return acc & (NUM_STATES - 1)


@torch.no_grad()
def encode_utcvq2_tiles(
    x_tiles: torch.Tensor,  # [N_tiles, 256] float32 (unit-variance normalized)
    rate: RateSpec,
    *,
    curvature: torch.Tensor | None = None,  # [N_tiles, 256] positive CurveTQ LDL diagonal weights
    bit_mode: Literal["direct", "monokor"] = LOCKED_MODE,  # type: ignore[assignment]
    arithmetic: Literal["half2", "fp32"] = "half2",
    halo_steps: int = 48,
    beam_width: int | None = None,
    d_clamp_range: tuple[float, float] = (0.05, 20.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode normalized `[N_tiles, 256]` tiles into `trle-v1` time-reversed little-endian circular rings.

    Dispatches directly to the compiled CUDA `encoder.viterbi_npk2` `half2` / `fp32` kernel on GPU
    when `beam_width` is unset (full `U=4,096`), and falls back to PyTorch on CPU or beam mode.
    """
    if x_tiles.ndim != 2 or x_tiles.shape[1] != TILE_WEIGHTS:
        raise ValueError(f"Expected [N_tiles, {TILE_WEIGHTS}], got {tuple(x_tiles.shape)}")
    n_tiles = x_tiles.shape[0]
    dev = x_tiles.device
    w_halo = min(max(0, int(halo_steps)), TILE_STEPS)
    use_beam = beam_width is not None and beam_width < NUM_STATES

    x_pairs_orig = x_tiles.to(torch.float32).reshape(n_tiles, TILE_STEPS, VECTOR_DIM)
    if curvature is None:
        d_pairs_orig = None
    else:
        d_raw = curvature.to(device=dev, dtype=torch.float32).reshape(n_tiles, TILE_STEPS, VECTOR_DIM).clamp_min(1e-12)
        d_norm = d_raw / d_raw.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        d_pairs_orig = d_norm.clamp(min=d_clamp_range[0], max=d_clamp_range[1])

    # Compiled sm_90a / sm_120a CUDA fast path (full U=4,096 trle-v1 circular CurveTQ Viterbi).
    if dev.type == "cuda" and not use_beam:
        vn, tbl = _get_viterbi_cuda_backend(rate, bit_mode, dev)
        d_t_cuda = d_pairs_orig.reshape(n_tiles, TILE_WEIGHTS).contiguous() if d_pairs_orig is not None else None
        fn = vn.viterbi_circular_curvetq_half2 if arithmetic == "half2" else vn.viterbi_circular_curvetq_fp32
        res = fn(
            x_tiles.to(torch.float32).contiguous(),
            rate.name,
            gain=float(rate.gain(bit_mode)),
            d_t=d_t_cuda,
            d_clamp=0.0,
            mode=bit_mode,
            table=tbl,
            w_halo=w_halo,
        )
        return res.packed.contiguous(), res.q.reshape(n_tiles, TILE_WEIGHTS).contiguous()

    # CPU / beam PyTorch fallback.
    c0_sc, c1_sc, _, _ = get_utcvq2_codebook(rate, bit_mode, dev)
    if d_pairs_orig is None:
        d_pairs_orig = torch.ones_like(x_pairs_orig)

    x_pairs = x_pairs_orig.flip(dims=[1]).contiguous()
    d_pairs = d_pairs_orig.flip(dims=[1]).contiguous()

    if w_halo > 0:
        x_wrap = torch.cat((x_pairs[:, -w_halo:, :], x_pairs, x_pairs[:, :w_halo, :]), dim=1)
        d_wrap = torch.cat((d_pairs[:, -w_halo:, :], d_pairs, d_pairs[:, :w_halo, :]), dim=1)
    else:
        x_wrap = x_pairs
        d_wrap = d_pairs

    if not use_beam:
        end_cost, backptr = _viterbi_pass_exact(x_wrap, d_wrap, c0_sc, c1_sc, rate, arithmetic=arithmetic)
        end_states = end_cost.argmin(dim=1)
        states_all, sym_all = _backtrace_exact(end_states, backptr, rate)
        sym_int = sym_all[:, w_halo : w_halo + TILE_STEPS].contiguous()
        s_start = states_all[:, w_halo]
        s_end = states_all[:, w_halo + TILE_STEPS]

        unclosed = torch.nonzero(s_start != s_end, as_tuple=False).squeeze(-1)
        if unclosed.numel() > 0:
            seam_state = _symbols_seam_state(sym_int[unclosed], rate.k_step)
            _, bp_pin = _viterbi_pass_exact(
                x_pairs[unclosed],
                d_pairs[unclosed],
                c0_sc,
                c1_sc,
                rate,
                arithmetic=arithmetic,
                init_states=seam_state,
            )
            _, sym_pin = _backtrace_exact(seam_state, bp_pin, rate)
            cand_a = pack_circular_ring_v2_le(sym_int[unclosed], rate.k_step)
            cand_b = pack_circular_ring_v2_le(sym_pin, rate.k_step)
            rec_a = decode_utcvq2_tiles(cand_a, rate, bit_mode=bit_mode)
            rec_b = decode_utcvq2_tiles(cand_b, rate, bit_mode=bit_mode)
            d_u = d_pairs_orig[unclosed].reshape(-1, TILE_WEIGHTS)
            err_a = ((x_tiles[unclosed] - rec_a).square() * d_u).sum(dim=1)
            err_b = ((x_tiles[unclosed] - rec_b).square() * d_u).sum(dim=1)
            pick_b = err_b < err_a
            sym_int[unclosed] = torch.where(pick_b.unsqueeze(1), sym_pin, sym_int[unclosed])
    else:
        end_cost, h_states, h_prev = _viterbi_pass_beam(
            x_wrap, d_wrap, c0_sc, c1_sc, rate, int(beam_width), arithmetic=arithmetic
        )
        end_slots = end_cost.argmin(dim=1)
        sym_all = _backtrace_beam(end_slots, h_states, h_prev, rate)
        sym_int = sym_all[:, w_halo : w_halo + TILE_STEPS].contiguous()

    packed = pack_circular_ring_v2_le(sym_int, rate.k_step)
    decoded_scaled = decode_utcvq2_tiles(packed, rate, bit_mode=bit_mode)
    return packed, decoded_scaled


def compute_block_ldl_curvature(
    hessian: torch.Tensor,
    *,
    block_k: int = TILE_K,
    damp_frac: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute damped block-LDL factorization of `H + damp * I = L D L^T` aligned to `block_k=64` tiles."""
    k = hessian.shape[0]
    dev = hessian.device
    h = 0.5 * (hessian.to(torch.float32) + hessian.to(torch.float32).t())
    mean_diag = float(h.diagonal().mean().clamp_min(1e-8).item())
    eye = torch.eye(k, device=dev, dtype=torch.float32)
    damp = damp_frac * mean_diag
    chol = None
    for scale in (1.0, 4.0, 16.0, 64.0, 256.0):
        chol_try, info = torch.linalg.cholesky_ex(h + (damp * scale) * eye)
        if int(info.item()) == 0:
            chol = chol_try
            break
    if chol is None:
        return eye, h.diagonal().clamp_min(mean_diag * 1e-2)
    diag_l = chol.diagonal().clamp_min(1e-8)
    d_diag = diag_l.square()
    l_unit = chol / diag_l.unsqueeze(0)
    return l_unit, d_diag


def compute_block_gptq_factors(
    hessian: torch.Tensor,
    *,
    block_k: int = TILE_K,
    damp_frac: float = 0.05,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    """Compute Exact Block-64 GPTQ curvature weights and Schur-complement feedback matrices from `H_inv = U^T U`.

    For damped inverse Hessian `H_inv = (H + damp * I)^{-1} = U^T U` (with `U` upper triangular),
    each `block_k` block `B = [c0:c1]` with remaining columns `R = [c1:]` has exact Schur-complement
    diagonal inverse curvature `curv_b = 1 / diag(U_bb)^2` and exact optimal left-to-right feedback
    matrix `fb_b = U_bb^{-1} U[c0:c1, c1:]`.
    """
    k = int(hessian.shape[0])
    if k % block_k != 0:
        raise ValueError(f"Hessian dimension {k} is not divisible by block_k={block_k}")
    n_blocks = k // block_k
    dev = hessian.device

    h = 0.5 * (hessian.to(torch.float32) + hessian.to(torch.float32).t())
    mean_diag = float(h.diagonal().mean().clamp_min(1e-8).item())
    eye = torch.eye(k, device=dev, dtype=torch.float32)

    chol_h = None
    for scale in (1.0, 2.0, 4.0, 16.0, 64.0, 256.0):
        chol_try, info = torch.linalg.cholesky_ex(h + (float(damp_frac) * scale * mean_diag) * eye)
        if int(info.item()) == 0:
            chol_h = chol_try
            break

    if chol_h is None:
        return [torch.ones((block_k,), device=dev, dtype=torch.float32) for _ in range(n_blocks)], [None] * n_blocks

    h_inv = torch.cholesky_inverse(chol_h)
    h_inv = 0.5 * (h_inv + h_inv.t())

    u_chol, info_u = torch.linalg.cholesky_ex(h_inv, upper=True)
    if int(info_u.item()) != 0:
        inv_diag = float(h_inv.diagonal().mean().clamp_min(1e-12).item())
        u_chol = None
        for jit in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            u_try, info_j = torch.linalg.cholesky_ex(h_inv + (jit * inv_diag) * eye, upper=True)
            if int(info_j.item()) == 0:
                u_chol = u_try
                break
        if u_chol is None:
            return [torch.ones((block_k,), device=dev, dtype=torch.float32) for _ in range(n_blocks)], [None] * n_blocks

    eye_b = torch.eye(block_k, device=dev, dtype=torch.float32)
    curv_blocks: list[torch.Tensor] = []
    fb_blocks: list[torch.Tensor | None] = []
    for blk in range(n_blocks):
        c0 = blk * block_k
        c1 = c0 + block_k
        u_bb = u_chol[c0:c1, c0:c1]
        # Exact diagonal of block Schur complement M = (U_bb^T U_bb)^{-1} = U_bb^{-1} U_bb^{-T}.
        u_bb_inv = torch.linalg.solve_triangular(u_bb, eye_b, upper=True)
        curv_b = u_bb_inv.square().sum(dim=1).clamp_min(1e-12).contiguous()
        curv_blocks.append(curv_b)
        if c1 < k:
            fb_b = torch.linalg.solve_triangular(u_bb, u_chol[c0:c1, c1:], upper=True).contiguous()
            fb_blocks.append(fb_b)
        else:
            fb_blocks.append(None)
    return curv_blocks, fb_blocks


def _sanitize_fp16_s0(s0_f32: torch.Tensor) -> torch.Tensor:
    """Enforce Gain Absorption FP16 `s0` hygiene: strictly positive normal FP16 (no zero/subnormal/NaN)."""
    cleaned = torch.where(torch.isfinite(s0_f32) & (s0_f32 > 0.0), s0_f32, torch.full_like(s0_f32, FP16_MIN_NORMAL))
    s0_fp16 = cleaned.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_SAFE).to(torch.float16)
    s0_check = s0_fp16.to(torch.float32)
    if bool(torch.isnan(s0_check).any() or torch.isinf(s0_check).any() or (s0_check < FP16_MIN_NORMAL).any()):
        raise RuntimeError("Invalid FP16 s0 scale detected (zero, subnormal, or non-finite)")
    return s0_fp16.contiguous()


@torch.no_grad()
def encode_matrix_curvetq_llvq(
    w_rot: torch.Tensor,  # [N, K] rotated weight matrix (N % 4 == 0, K % 64 == 0)
    rate: RateSpec,
    *,
    hessian_rot: torch.Tensor | None = None,  # [K, K] rotated activation Hessian
    gptq_factors: tuple[list[torch.Tensor], list[torch.Tensor | None]] | None = None,
    damp_frac: float = 0.05,
    bit_mode: Literal["direct", "monokor"] = LOCKED_MODE,  # type: ignore[assignment]
    arithmetic: Literal["half2", "fp32"] = "half2",
    beam_width: int | None = None,
    spherical_retraction: bool = False,
    ridge: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode rotated `[N, K]` matrix into `N4 x K64` `trle-v1` tiles + Gain-Absorbed FP16 `s0`.

    Uses Exact Block-64 GPTQ left-to-right Schur-complement error compensation (`H_inv = U^T U`)
    with CurveTQ `half2` Viterbi per `K64` block, followed by post-encode Hessian-optimal FP16 `s0`.
    """
    n, k = w_rot.shape
    if n % TILE_ROWS != 0 or k % TILE_K != 0:
        raise ValueError(f"Matrix shape {(n, k)} must be divisible by 2D tile shape ({TILE_ROWS}, {TILE_K})")
    dev = w_rot.device
    w_orig = w_rot.to(torch.float32)
    n_row_groups = n // TILE_ROWS
    n_k_blocks = k // TILE_K

    h_mat: torch.Tensor | None = None
    if hessian_rot is not None:
        h_dev = hessian_rot.to(device=dev, dtype=torch.float32)
        h_mat = 0.5 * (h_dev + h_dev.t())

    if gptq_factors is not None:
        curv_blocks, fb_blocks = gptq_factors
    elif h_mat is not None:
        curv_blocks, fb_blocks = compute_block_gptq_factors(h_mat, block_k=TILE_K, damp_frac=damp_frac)
    else:
        curv_blocks = [torch.ones((TILE_K,), device=dev, dtype=torch.float32) for _ in range(n_k_blocks)]
        fb_blocks = [None] * n_k_blocks

    s0_init = w_orig.square().mean(dim=1).sqrt().clamp_min(1e-6)
    w_work = (w_orig / s0_init.unsqueeze(1)).clone()

    packed_grid: list[torch.Tensor | None] = [None] * n_k_blocks
    g_rate = float(rate.gain(bit_mode))

    for blk in range(n_k_blocks):
        c0_idx = blk * TILE_K
        c1_idx = c0_idx + TILE_K
        x_blk = w_work[:, c0_idx:c1_idx]
        x_tiles = x_blk.reshape(n_row_groups, TILE_WEIGHTS)
        curv_tiles = curv_blocks[blk].to(device=dev, dtype=torch.float32).view(1, 1, TILE_K).expand(
            n_row_groups, TILE_ROWS, TILE_K
        ).reshape(n_row_groups, TILE_WEIGHTS)
        p_blk, q_scaled_tiles = encode_utcvq2_tiles(
            x_tiles,
            rate,
            curvature=curv_tiles,
            bit_mode=bit_mode,
            arithmetic=arithmetic,
            beam_width=beam_width,
        )
        packed_grid[blk] = p_blk
        q_scaled_blk = q_scaled_tiles.reshape(n, TILE_K)

        if spherical_retraction:
            x_norm = x_blk.norm(dim=1, keepdim=True).clamp_min(1e-8)
            q_n = q_scaled_blk.norm(dim=1, keepdim=True).clamp_min(1e-8)
            retract = (x_norm / q_n).clamp(0.85, 1.15)
            err_blk = x_blk - q_scaled_blk * retract
        else:
            err_blk = x_blk - q_scaled_blk

        fb_b = fb_blocks[blk]
        if fb_b is not None:
            w_work[:, c1_idx:] = w_work[:, c1_idx:] - err_blk @ fb_b.to(device=dev, dtype=torch.float32)

    packed_tiles = torch.stack([p for p in packed_grid if p is not None], dim=1).reshape(
        n_row_groups * n_k_blocks, rate.tile_bytes
    ).contiguous()

    q_raw_exact = untile_matrix_n4_k64(
        decode_utcvq2_tiles_raw_e4m3(packed_tiles, rate, bit_mode=bit_mode), n, k
    )
    if h_mat is not None:
        qh = q_raw_exact @ h_mat
        num = (qh * w_orig).sum(dim=1)
        den = (qh * q_raw_exact).sum(dim=1) + ridge
    else:
        num = (q_raw_exact * w_orig).sum(dim=1)
        den = q_raw_exact.square().sum(dim=1) + ridge

    fallback_s0 = s0_init * g_rate
    s0_opt = torch.where((den > ridge * 10.0) & (num > 0.0), num / den, fallback_s0)
    s0_fp16 = _sanitize_fp16_s0(s0_opt)
    w_hat_rot = q_raw_exact * s0_fp16.to(torch.float32).unsqueeze(1)
    return packed_tiles, s0_fp16, w_hat_rot


# ---------------------------------------------------------------------------
# Shared `/dev/shm` BF16 Hidden-State Stream (Zero 8x Host RAM Duplication)
# ---------------------------------------------------------------------------

class _SharedHiddenStream:
    """Single shared BF16 hidden-state mmap (+ optional FP32 `pre_mix`) across all EP ranks.

    Prefers `/dev/shm` when free space exceeds `needed_bytes + 4 GiB`, falling back automatically
    to `out_dir / "tmp_stream"`. Rank 0 initializes the stream chunk-by-chunk from `input_ids`
    (or copies legacy float activations) and unlinks temporary files cleanly on exit.
    """

    def __init__(
        self,
        *,
        out_dir: Path,
        n_win: int,
        seq_len: int,
        hidden_size: int,
        hc_mult: int,
        full_arch: bool,
        tag: str,
        is_dist: bool,
        rank: int,
    ) -> None:
        self.out_dir = out_dir
        self.n_win = n_win
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.full_arch = full_arch
        self.tag = tag
        self.is_dist = is_dist
        self.rank = rank
        self.h_shape = (n_win, seq_len, hc_mult, hidden_size) if full_arch else (n_win, seq_len, hidden_size)
        self.pm_shape = (n_win, seq_len, hc_mult) if full_arch else None
        self.h_path: Path | None = None
        self.pm_path: Path | None = None
        self._h_mm: np.memmap | None = None
        self._pm_mm: np.memmap | None = None
        self.h_tensor: torch.Tensor | None = None  # uint16 view -> bfloat16
        self.pm_tensor: torch.Tensor | None = None  # float32

    def __enter__(self) -> "_SharedHiddenStream":
        h_bytes = int(np.prod(self.h_shape)) * 2
        pm_bytes = (int(np.prod(self.pm_shape)) * 4) if self.pm_shape is not None else 0
        total_bytes = h_bytes + pm_bytes

        # Small streams (< 64 MiB) in single-process mode stay purely in RAM without touching disk.
        if not self.is_dist and total_bytes < (64 << 20):
            self.h_tensor = torch.empty(self.h_shape, dtype=torch.bfloat16)
            self.pm_tensor = torch.empty(self.pm_shape, dtype=torch.float32) if self.pm_shape is not None else None
            return self

        paths_box: list[tuple[str, str | None]] = [("", None)]
        if self.rank == 0:
            base_dir: Path | None = None
            shm_dir = Path("/dev/shm")
            if shm_dir.is_dir() and os.access(shm_dir, os.W_OK):
                try:
                    free_shm = shutil.disk_usage(shm_dir).free
                    if free_shm >= total_bytes + (4 << 30):
                        base_dir = shm_dir
                except OSError:
                    base_dir = None
            if base_dir is None:
                base_dir = self.out_dir / "tmp_stream"
                base_dir.mkdir(parents=True, exist_ok=True)
            uid = f"trellismx_v2_{self.tag}_{os.getpid()}_{int(time.time() * 1000) % 1000000}"
            hp = base_dir / f"{uid}_h.bin"
            with open(hp, "wb") as fh:
                fh.truncate(h_bytes)
            pp: Path | None = None
            if self.pm_shape is not None:
                pp = base_dir / f"{uid}_pm.bin"
                with open(pp, "wb") as fp:
                    fp.truncate(pm_bytes)
            paths_box[0] = (str(hp), str(pp) if pp is not None else None)

        if self.is_dist:
            dist.broadcast_object_list(paths_box, src=0)
            dist.barrier()

        hp_s, pp_s = paths_box[0]
        self.h_path = Path(hp_s)
        self.pm_path = Path(pp_s) if pp_s is not None else None
        self._h_mm = np.memmap(self.h_path, dtype=np.uint16, mode="r+", shape=self.h_shape)
        self.h_tensor = torch.from_numpy(self._h_mm).view(torch.bfloat16)
        if self.pm_path is not None and self.pm_shape is not None:
            self._pm_mm = np.memmap(self.pm_path, dtype=np.float32, mode="r+", shape=self.pm_shape)
            self.pm_tensor = torch.from_numpy(self._pm_mm)
        return self

    def init_from_inputs(
        self,
        calib_inputs: torch.Tensor,
        loader: DS41ShardLoader,
        *,
        is_token_ids: bool,
        chunk_windows: int,
    ) -> None:
        assert self.h_tensor is not None
        if self.rank == 0:
            if is_token_ids:
                emb = loader.load_embeddings_and_head(device="cpu")["embed"].to(torch.bfloat16)
                ids_2d = calib_inputs.to(torch.long).reshape(self.n_win, self.seq_len)
                for w0 in range(0, self.n_win, chunk_windows):
                    w1 = min(self.n_win, w0 + chunk_windows)
                    e_c = F.embedding(ids_2d[w0:w1], emb)  # [wc, S, H] bf16
                    if self.full_arch:
                        self.h_tensor[w0:w1] = e_c.unsqueeze(2).expand(-1, -1, self.hc_mult, -1)
                        assert self.pm_tensor is not None
                        self.pm_tensor[w0:w1].zero_()
                        self.pm_tensor[w0:w1, :, 0] = 1.0
                    else:
                        self.h_tensor[w0:w1] = e_c
                del emb
            else:
                acts_3d = calib_inputs.to(torch.bfloat16).reshape(self.n_win, self.seq_len, self.hidden_size)
                for w0 in range(0, self.n_win, chunk_windows):
                    w1 = min(self.n_win, w0 + chunk_windows)
                    if self.full_arch:
                        self.h_tensor[w0:w1] = acts_3d[w0:w1].unsqueeze(2).expand(-1, -1, self.hc_mult, -1)
                        assert self.pm_tensor is not None
                        self.pm_tensor[w0:w1].zero_()
                        self.pm_tensor[w0:w1, :, 0] = 1.0
                    else:
                        self.h_tensor[w0:w1] = acts_3d[w0:w1]
            if self._h_mm is not None:
                self._h_mm.flush()
            if self._pm_mm is not None:
                self._pm_mm.flush()
        if self.is_dist:
            dist.barrier()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.is_dist:
            dist.barrier()
        self.h_tensor = None
        self.pm_tensor = None
        if self._h_mm is not None:
            del self._h_mm
            self._h_mm = None
        if self._pm_mm is not None:
            del self._pm_mm
            self._pm_mm = None
        if self.rank == 0:
            for p in (self.h_path, self.pm_path):
                if p is not None and p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass


def _normalize_calib_inputs(
    calib_inputs: torch.Tensor,
    calib_domains: Sequence[str] | None,
    hidden_size: int,
    n_bootstrap_splits: int,
) -> tuple[torch.Tensor, bool, int, int, list[str], torch.Tensor]:
    """Normalize integer `input_ids [N_win, Seq]` or float activations `[N_win, Seq, H]` / `[N_tok, H]`."""
    is_ids = calib_inputs.dtype in (torch.int16, torch.int32, torch.int64, torch.uint8)
    if is_ids:
        if calib_inputs.ndim == 1:
            ids = calib_inputs.unsqueeze(0)
        elif calib_inputs.ndim == 2:
            ids = calib_inputs
        else:
            raise ValueError(f"Expected 1D/2D integer input_ids, got shape {tuple(calib_inputs.shape)}")
        n_win, seq_len = int(ids.shape[0]), int(ids.shape[1])
        norm_in = ids.to(torch.long)
    elif calib_inputs.ndim == 3:
        n_win, seq_len, h_dim = int(calib_inputs.shape[0]), int(calib_inputs.shape[1]), int(calib_inputs.shape[2])
        if h_dim != hidden_size:
            raise ValueError(f"calib_inputs hidden dim {h_dim} != schema hidden_size {hidden_size}")
        norm_in = calib_inputs
    elif calib_inputs.ndim == 2:
        n_win, seq_len, h_dim = 1, int(calib_inputs.shape[0]), int(calib_inputs.shape[1])
        if h_dim != hidden_size:
            raise ValueError(f"calib_inputs hidden dim {h_dim} != schema hidden_size {hidden_size}")
        norm_in = calib_inputs.unsqueeze(0)
    else:
        raise ValueError(f"Expected 2D/3D calib_inputs, got shape {tuple(calib_inputs.shape)}")

    n_tok = n_win * seq_len
    if calib_domains is not None and len(calib_domains) == n_win:
        tok_domains = [str(calib_domains[w]) for w in range(n_win) for _ in range(seq_len)]
    elif calib_domains is not None and len(calib_domains) == n_tok:
        tok_domains = [str(d) for d in calib_domains]
    else:
        tok_domains = ["general"] * n_tok

    if n_win > 1:
        split_ids = torch.tensor(
            [w % n_bootstrap_splits for w in range(n_win) for _ in range(seq_len)],
            dtype=torch.int64,
        )
    else:
        split_ids = torch.arange(n_tok, dtype=torch.int64) % n_bootstrap_splits
    return norm_in, is_ids, n_win, seq_len, tok_domains, split_ids


def _load_local_experts_for_ep(
    loader: DS41ShardLoader,
    layer_id: int,
    my_eids: Sequence[int],
    device: torch.device,
    *,
    world_size: int,
) -> tuple[dict[int, dict[str, Any]], bool]:
    """Load EP-local routed experts in BF16 (~3.4 GiB for 48 experts on 8x H100) or packed MXFP4 on 1 GPU."""
    use_packed = (world_size == 1) and (len(my_eids) >= 32)
    if use_packed:
        return loader.load_layer_routed_experts_packed_mxfp4(layer_id, expert_ids=my_eids, device=device), True
    out_dt = torch.bfloat16 if (device.type == "cuda" or loader.schema.num_experts >= 32) else torch.float32
    return loader.load_layer_routed_experts(layer_id, expert_ids=my_eids, device=device, out_dtype=out_dt), False


# ---------------------------------------------------------------------------
# Stage 0: EP=8 Layer-Streaming Calibration Capture (KL-LDLQ + 3-Matrix Sensitivity)
# ---------------------------------------------------------------------------

def spearman_rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 1.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if den <= 1e-18:
        return 0.0
    return float((rx * ry).sum() / den)


def ess_clip_importance_weights(
    raw_weights: torch.Tensor,
    *,
    max_clip_mult: float = 8.0,
    min_ess: float = 25600.0,
) -> tuple[torch.Tensor, float, float]:
    """Fixed-point post-clip mean-multiple clipping (`<= max_clip_mult * mean`) enforcing ESS floor."""
    w = raw_weights.to(torch.float64).clamp_min(1e-12)
    n = int(w.numel())
    if n == 0:
        return w.to(torch.float32), 0.0, max_clip_mult
    target_ess = min(float(min_ess), 0.90 * float(n))

    def _ess(vec: torch.Tensor) -> float:
        s1 = float(vec.sum().item())
        s2 = float(vec.square().sum().item())
        return (s1 * s1 / s2) if s2 > 0.0 else 0.0

    def _clip_fixed_point(vec: torch.Tensor, mult: float) -> torch.Tensor:
        cur = vec.clone()
        for _ in range(8):
            cap = mult * float(cur.mean().item())
            nxt = vec.clamp(max=cap)
            if float((nxt - cur).abs().max().item()) <= 1e-12:
                return nxt
            cur = nxt
        return cur

    clip_mult = float(max_clip_mult)
    w_clipped = _clip_fixed_point(w, clip_mult)
    for _ in range(24):
        if _ess(w_clipped) >= target_ess or clip_mult <= 1.05:
            break
        clip_mult = 1.0 + 0.65 * (clip_mult - 1.0)
        w_clipped = _clip_fixed_point(w, clip_mult)

    w_norm = w_clipped / w_clipped.mean().clamp_min(1e-12)
    return w_norm.to(torch.float32), _ess(w_norm), float(clip_mult)


def _compute_rtn_student_kl_weights(x_layer: torch.Tensor, y_clean: torch.Tensor, *, seed: int) -> torch.Tensor:
    """RTN-student perturbation sensitivity weights (strictly non-zero vs clean teacher where dKL/dy=0)."""
    y = y_clean.to(torch.float32)
    g = torch.Generator(device=y.device).manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    row_scale = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 3.5
    dither = (torch.rand(y.shape, generator=g, dtype=torch.float32, device=y.device) - 0.5) * 0.25
    y_rtn = torch.round(y / row_scale + dither).clamp(-4.0, 3.0) * row_scale
    diff2 = (y_rtn - y).square().sum(dim=-1)
    norm2 = y.square().sum(dim=-1).clamp_min(1e-6)
    x_energy = x_layer.to(torch.float32).square().mean(dim=-1).clamp_min(1e-6)
    return (diff2 / norm2 + 1e-4) * x_energy


def audit_pcal_domain_balance(
    domains: Sequence[str],
    *,
    swe_cap: float = 0.12,
    tool_agentic_cap: float = 0.13,
) -> dict[str, Any]:
    n = max(1, len(domains))
    counts: dict[str, int] = {}
    for d in domains:
        counts[d] = counts.get(d, 0) + 1
    fracs = {d: c / float(n) for d, c in sorted(counts.items())}
    swe_frac = fracs.get("swe", 0.0)
    agentic_frac = fracs.get("tool_agentic", fracs.get("agentic", 0.0))
    return {
        "n_samples": len(domains),
        "domain_counts": counts,
        "domain_fractions": fracs,
        "swe_fraction": swe_frac,
        "tool_agentic_fraction": agentic_frac,
        "swe_cap_passed": swe_frac <= swe_cap + 1e-9,
        "tool_agentic_cap_passed": agentic_frac <= tool_agentic_cap + 1e-9,
    }


@torch.no_grad()
def stage0_capture_calibration(
    loader: DS41ShardLoader,
    calib_inputs: torch.Tensor,
    out_dir: Path,
    *,
    calib_domains: Sequence[str] | None = None,
    layer_ids: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
    max_coupled_tokens: int = 512,
    kl_clip_mult: float = 8.0,
    n_bootstrap_splits: int = 5,
    chunk_windows: int = 16,
    compact_stage0: bool | None = None,
    seed: int = 20261223,
    resume: bool = True,
) -> dict[str, Any]:
    """Stage 0: EP=8 layer-streaming calibration capture over P_CAL.

    Accepts either integer `input_ids [N_win, Seq]` or float activations `[N_win, Seq, H]` / `[N_tok, H]`.
    When `compact_stage0` is enabled (automatically true when `num_experts >= 32` or
    `n_tok * hidden >= 100M`), writes compact `< 22 MiB/layer` calibration statistics + FP16
    `kl_weights` (eliminating multi-TiB Hessian dumps), and Stage 2 recomputes per-rank local
    expert Hessians on the fly during its single EP=8 streaming pass.
    """
    dev = torch.device(device)
    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    ep_pg = dist.group.WORLD if (is_dist and world_size > 1) else None

    schema = loader.schema
    lids = list(range(schema.num_layers)) if layer_ids is None else [int(l) for l in layer_ids]
    cal_dir = out_dir / "stage0_cal"
    if rank == 0:
        cal_dir.mkdir(parents=True, exist_ok=True)
    if is_dist:
        dist.barrier()

    norm_in, is_ids, n_win, seq_len, tok_domains, split_ids = _normalize_calib_inputs(
        calib_inputs, calib_domains, schema.hidden_size, n_bootstrap_splits
    )
    n_tok = n_win * seq_len
    h_dim = schema.hidden_size
    n_experts = schema.num_experts
    inter_full = schema.moe_intermediate_size
    domain_audit = audit_pcal_domain_balance(tok_domains)

    if compact_stage0 is None:
        use_compact = (n_experts >= 32) or (n_tok * h_dim >= 100_000_000)
    else:
        use_compact = bool(compact_stage0)

    c_win = max(1, min(int(chunk_windows), n_win))
    n_chunks = (n_win + c_win - 1) // c_win
    my_eids = [e for e in range(n_experts) if e % world_size == rank]
    my_eid_to_loc = {e: idx for idx, e in enumerate(my_eids)}
    dense_dt = torch.bfloat16 if (dev.type == "cuda" or n_experts >= 32) else torch.float32

    engram_layout = EngramLayout.from_schema(schema) if (schema.has_full_ds41_arch and is_ids) else None
    engram_hasher = DS41NgramHasher(loader.ckpt_dir, schema, engram_layout) if engram_layout is not None else None

    # Fast check: if resuming and every requested layer already exists, skip stream allocation entirely.
    all_cached_flag = [bool(resume and all((cal_dir / f"cal_layer_{l:03d}.pt").exists() for l in lids))]
    if is_dist:
        dist.broadcast_object_list(all_cached_flag, src=0)
    if all_cached_flag[0]:
        summary_layers = []
        if rank == 0:
            for lid in lids:
                saved = torch.load(cal_dir / f"cal_layer_{lid:03d}.pt", map_location="cpu", weights_only=False)
                summary_layers.append(saved["meta"])
            summary = {
                "schema": "trellismx.v2.stage0-calibration.v1",
                "compact_stage0": use_compact,
                "layers": summary_layers,
                "domain_audit": domain_audit,
            }
            (cal_dir / "stage0_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            return summary
        return {}

    summary_layers: list[dict[str, Any]] = []
    shared_states_cpu: list[SharedAttnState] = [SharedAttnState() for _ in range(n_chunks)]

    # Pick 1024 evenly-spaced token positions for Rank-64 BF16 sidecar calibration snapshots.
    n_sidecar_snap = min(n_tok, 1024)
    sc_global_idx = torch.linspace(0, n_tok - 1, steps=n_sidecar_snap).to(torch.long)

    with _SharedHiddenStream(
        out_dir=out_dir,
        n_win=n_win,
        seq_len=seq_len,
        hidden_size=h_dim,
        hc_mult=schema.hc_mult,
        full_arch=schema.has_full_ds41_arch,
        tag="stage0",
        is_dist=is_dist,
        rank=rank,
    ) as stream:
        stream.init_from_inputs(norm_in, loader, is_token_ids=is_ids, chunk_windows=c_win)
        assert stream.h_tensor is not None

        for idx_l, lid in enumerate(lids):
            t_l0 = time.time()
            layer_cal_path = cal_dir / f"cal_layer_{lid:03d}.pt"
            skip_box = [
                bool(resume and layer_cal_path.exists()),
                bool(any(not (cal_dir / f"cal_layer_{l:03d}.pt").exists() for l in lids[idx_l + 1 :])),
            ]
            if is_dist:
                dist.broadcast_object_list(skip_box, src=0)
            is_cached, any_future_uncached = skip_box

            if is_cached and not any_future_uncached:
                if rank == 0:
                    saved = torch.load(layer_cal_path, map_location="cpu", weights_only=False)
                    summary_layers.append(saved["meta"])
                continue

            dense_w = loader.load_layer_full_dense(lid, device=dev, out_dtype=dense_dt)
            local_experts, experts_packed = _load_local_experts_for_ep(
                loader, lid, my_eids, dev, world_size=world_size
            )

            # Fast resume forward-only pass when layer `lid` is already cached but later layers need its output.
            if is_cached:
                for c_idx in range(n_chunks):
                    w0 = c_idx * c_win
                    w1 = min(n_win, w0 + c_win)
                    h_c = stream.h_tensor[w0:w1].to(device=dev, dtype=dense_dt)
                    pm_c = stream.pm_tensor[w0:w1].to(device=dev) if stream.pm_tensor is not None else None
                    eng_h_layer = None
                    if engram_hasher is not None and lid in engram_hasher.layout.layer_ids:
                        l_idx = engram_hasher.layout.layer_ids.index(lid)
                        eng_h_layer = engram_hasher.compute_hashes(norm_in[w0:w1])[:, :, l_idx, :]
                    st_dev = shared_states_cpu[c_idx].to(dev)
                    ctx = run_ds41_layer_pre_ffn(
                        h_c,
                        pm_c,
                        lid,
                        dense_w,
                        st_dev,
                        schema,
                        loader=loader,
                        engram_hash_ids_layer=eng_h_layer,
                        ep_group=ep_pg,
                    )
                    shared_states_cpu[c_idx] = st_dev.to("cpu")

                    x_flat = ctx.x_ffn.reshape(-1, h_dim)
                    r_w, r_i = compute_ds41_router(
                        x_flat, dense_w["router.weight"], dense_w.get("router.bias"),
                        top_k=schema.top_k, route_scale=schema.route_scale, scoring_func=schema.scoring_func,
                    )
                    y_f32 = torch.zeros((x_flat.shape[0], h_dim), dtype=torch.float32, device=dev)
                    cnts = torch.bincount(r_i.reshape(-1), minlength=n_experts).tolist()
                    for e in my_eids:
                        if cnts[e] == 0:
                            continue
                        t_pos, k_pos = torch.where(r_i == e)
                        em = dequantize_packed_expert(local_experts[e], out_dtype=dense_dt) if experts_packed else local_experts[e]
                        xe = x_flat[t_pos].to(em["gate"].dtype)
                        a = apply_swiglu_cap(F.linear(xe, em["gate"]), F.linear(xe, em["up"]), swiglu_limit=schema.swiglu_limit)
                        y_f32.index_add_(0, t_pos, F.linear((a * r_w[t_pos, k_pos].unsqueeze(-1)).to(em["down"].dtype), em["down"]).float())
                    if ep_pg is not None:
                        dist.all_reduce(y_f32, op=dist.ReduceOp.SUM, group=ep_pg)
                    if all(k in dense_w for k in ("ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2")):
                        sw1, sw3, sw2 = dense_w["ffn.shared_experts.w1"], dense_w["ffn.shared_experts.w3"], dense_w["ffn.shared_experts.w2"]
                        sa = apply_swiglu_cap(F.linear(x_flat.to(sw1.dtype), sw1), F.linear(x_flat.to(sw3.dtype), sw3), swiglu_limit=schema.swiglu_limit)
                        y_f32.add_(F.linear(sa.to(sw2.dtype), sw2).float())
                    h_next, pm_next = run_ds41_layer_post_ffn(y_f32.to(dense_dt).reshape(w1 - w0, seq_len, h_dim), ctx, schema)
                    if rank == 0:
                        stream.h_tensor[w0:w1] = h_next.to(device="cpu", dtype=torch.bfloat16)
                        if stream.pm_tensor is not None and pm_next is not None:
                            stream.pm_tensor[w0:w1] = pm_next.to(device="cpu", dtype=torch.float32)
                if is_dist:
                    dist.barrier()
                if rank == 0:
                    saved = torch.load(layer_cal_path, map_location="cpu", weights_only=False)
                    summary_layers.append(saved["meta"])
                del dense_w, local_experts
                continue

            # Precompute per-local-expert per-row gate/up RMS^2 and down-projection norms once for this layer.
            w_rms2_loc: dict[int, tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]] = {}
            for e in my_eids:
                em = dequantize_packed_expert(local_experts[e], out_dtype=torch.float32) if experts_packed else local_experts[e]
                wg_row_r = em["gate"].float().square().mean(dim=1).to(device=dev, dtype=torch.float32)
                wu_row_r = em["up"].float().square().mean(dim=1).to(device=dev, dtype=torch.float32)
                wd_f = em["down"].float()
                wd_r = float(wd_f.square().mean().item())
                wd_col = wd_f.square().sum(dim=0).to(device=dev, dtype=torch.float32)
                w_rms2_loc[e] = (wg_row_r, wu_row_r, wd_r, wd_col)

            # Per-token RTN KL weights across the entire layer (4 MiB for 1M tokens).
            raw_kl_a_all = torch.empty((n_tok,), dtype=torch.float32)
            raw_kl_b_all = torch.empty((n_tok,), dtype=torch.float32)
            route_counts = torch.zeros((n_experts,), dtype=torch.int64)
            route_mass = torch.zeros((n_experts,), dtype=torch.float64)
            counts_splits = torch.zeros((n_bootstrap_splits, n_experts), dtype=torch.int64)
            h_dense_x2_sum = torch.zeros((h_dim,), dtype=torch.float64, device=dev)
            moe_y_norm2_sum = 0.0

            # Compact per-hit sensitivity buffers (CPU, ~13 MiB/rank for 1M tokens) for exact global KL weighting.
            hit_tok_chunks: list[torch.Tensor] = []
            hit_eid_chunks: list[torch.Tensor] = []
            hit_sg_chunks: list[torch.Tensor] = []
            hit_su_chunks: list[torch.Tensor] = []
            hit_sd_chunks: list[torch.Tensor] = []

            sidecar_x = torch.empty((n_sidecar_snap, h_dim), dtype=torch.float16)
            sidecar_y_ref = torch.empty((n_sidecar_snap, h_dim), dtype=torch.float16)

            # Non-compact path (tiny synthetic tests): collect full H_in, H_down, coupled_snaps as before.
            full_x_chunks: list[torch.Tensor] = []
            full_r_w_chunks: list[torch.Tensor] = []
            full_r_i_chunks: list[torch.Tensor] = []

            for c_idx in range(n_chunks):
                w0 = c_idx * c_win
                w1 = min(n_win, w0 + c_win)
                wc = w1 - w0
                t0_g = w0 * seq_len
                t1_g = w1 * seq_len

                h_c = stream.h_tensor[w0:w1].to(device=dev, dtype=dense_dt)
                pm_c = stream.pm_tensor[w0:w1].to(device=dev) if stream.pm_tensor is not None else None
                eng_h_layer = None
                if engram_hasher is not None and lid in engram_hasher.layout.layer_ids:
                    l_idx = engram_hasher.layout.layer_ids.index(lid)
                    eng_h_layer = engram_hasher.compute_hashes(norm_in[w0:w1])[:, :, l_idx, :]

                st_dev = shared_states_cpu[c_idx].to(dev)
                ctx = run_ds41_layer_pre_ffn(
                    h_c,
                    pm_c,
                    lid,
                    dense_w,
                    st_dev,
                    schema,
                    loader=loader,
                    engram_hash_ids_layer=eng_h_layer,
                    ep_group=ep_pg,
                )
                shared_states_cpu[c_idx] = st_dev.to("cpu")

                x_flat = ctx.x_ffn.reshape(-1, h_dim)  # [wc*S, H]
                x_flat_f32 = x_flat.float()
                r_w, r_i = compute_ds41_router(
                    x_flat_f32,
                    dense_w["router.weight"],
                    dense_w.get("router.bias"),
                    top_k=schema.top_k,
                    route_scale=schema.route_scale,
                    scoring_func=schema.scoring_func,
                )

                y_moe_f32 = torch.zeros((x_flat.shape[0], h_dim), dtype=torch.float32, device=dev)
                cnts = torch.bincount(r_i.reshape(-1), minlength=n_experts).tolist()
                split_c = split_ids[t0_g:t1_g].to(dev)
                x_norm2_c = x_flat_f32.square().sum(dim=-1)

                for e in my_eids:
                    if cnts[e] == 0:
                        continue
                    t_pos, k_pos = torch.where(r_i == e)
                    if t_pos.numel() == 0:
                        continue
                    em = dequantize_packed_expert(local_experts[e], out_dtype=dense_dt) if experts_packed else local_experts[e]
                    xe = x_flat[t_pos].to(em["gate"].dtype)
                    we = r_w[t_pos, k_pos]  # [n_e] fp32
                    ge = F.linear(xe, em["gate"]).float()
                    ue = F.linear(xe, em["up"]).float()
                    ae = apply_swiglu_cap(ge, ue, swiglu_limit=schema.swiglu_limit)
                    ye = F.linear((ae * we.unsqueeze(-1)).to(em["down"].dtype), em["down"]).float()
                    y_moe_f32.index_add_(0, t_pos, ye)

                    route_counts[e] += int(t_pos.numel())
                    route_mass[e] += float(we.double().sum().item())
                    sp_e = split_c[t_pos]
                    for s_idx in range(n_bootstrap_splits):
                        counts_splits[s_idx, e] += int((sp_e == s_idx).sum().item())

                    # Unweighted per-hit 3-matrix sensitivity (multiplied by exact global kl_weights after chunk loop).
                    g_c = ge.clamp(max=schema.swiglu_limit) if schema.swiglu_limit > 0 else ge
                    u_c = ue.clamp(min=-schema.swiglu_limit, max=schema.swiglu_limit) if schema.swiglu_limit > 0 else ue
                    sig_g = torch.sigmoid(g_c)
                    silu_g = g_c * sig_g
                    dsilu_dg = sig_g * (1.0 + g_c * (1.0 - sig_g))
                    if schema.swiglu_limit > 0:
                        dsilu_dg = dsilu_dg * (ge <= schema.swiglu_limit).to(torch.float32)
                        u_mask = ((ue >= -schema.swiglu_limit) & (ue <= schema.swiglu_limit)).to(torch.float32)
                    else:
                        u_mask = torch.ones_like(ue)

                    wg_row_r, wu_row_r, wd_r, wd_col = w_rms2_loc[e]
                    we2 = we.square().clamp_min(1e-12)
                    xn2 = x_norm2_c[t_pos]
                    # Exact analytical MoE output MSE per unit relative per-row weight variance sigma^2.
                    sg = we2 * xn2 * ((dsilu_dg * u_c).square() * wd_col.unsqueeze(0) * wg_row_r.unsqueeze(0)).sum(dim=-1)
                    su = we2 * xn2 * ((silu_g * u_mask).square() * wd_col.unsqueeze(0) * wu_row_r.unsqueeze(0)).sum(dim=-1)
                    sd = we2 * float(h_dim) * ae.square().sum(dim=-1) * wd_r

                    hit_tok_chunks.append((t_pos.cpu() + t0_g).to(torch.int32))
                    hit_eid_chunks.append(torch.full((t_pos.numel(),), e, dtype=torch.int16))
                    hit_sg_chunks.append(sg.cpu())
                    hit_su_chunks.append(su.cpu())
                    hit_sd_chunks.append(sd.cpu())

                if ep_pg is not None:
                    dist.all_reduce(y_moe_f32, op=dist.ReduceOp.SUM, group=ep_pg)

                if all(k in dense_w for k in ("ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2")):
                    sw1, sw3, sw2 = dense_w["ffn.shared_experts.w1"], dense_w["ffn.shared_experts.w3"], dense_w["ffn.shared_experts.w2"]
                    sa = apply_swiglu_cap(F.linear(x_flat.to(sw1.dtype), sw1), F.linear(x_flat.to(sw3.dtype), sw3), swiglu_limit=schema.swiglu_limit)
                    y_moe_f32.add_(F.linear(sa.to(sw2.dtype), sw2).float())

                moe_y_norm2_sum += float(y_moe_f32.square().sum(dim=-1).double().sum().item())

                # Exact RTN KL-LDLQ chunk sensitivity (deterministic per chunk across all ranks).
                rk_a = _compute_rtn_student_kl_weights(x_flat_f32, y_moe_f32, seed=seed + lid * 1009 + c_idx * 17 + 1)
                rk_b = _compute_rtn_student_kl_weights(x_flat_f32, y_moe_f32, seed=seed + lid * 1009 + c_idx * 17 + 2)
                raw_kl_a_all[t0_g:t1_g] = rk_a.cpu()
                raw_kl_b_all[t0_g:t1_g] = rk_b.cpu()

                rk_w_c = (0.5 * (rk_a + rk_b)) / (0.5 * (rk_a + rk_b)).mean().clamp_min(1e-12)
                h_dense_x2_sum.add_((x_flat_f32.square() * rk_w_c.unsqueeze(-1)).sum(dim=0, dtype=torch.float64))

                # Capture sidecar snapshots falling in this chunk.
                sc_mask = (sc_global_idx >= t0_g) & (sc_global_idx < t1_g)
                if bool(sc_mask.any()):
                    sc_pos = torch.nonzero(sc_mask, as_tuple=False).squeeze(-1)
                    loc_i = (sc_global_idx[sc_pos] - t0_g).to(dev)
                    sidecar_x[sc_pos] = x_flat_f32[loc_i].to(torch.float16).cpu()
                    sidecar_y_ref[sc_pos] = y_moe_f32[loc_i].to(torch.float16).cpu()

                if not use_compact:
                    full_x_chunks.append(x_flat_f32.cpu())
                    full_r_w_chunks.append(r_w.cpu())
                    full_r_i_chunks.append(r_i.cpu())

                # Advance shared stream in-place on rank 0 (strictly after ep_pg all_reduce).
                h_next, pm_next = run_ds41_layer_post_ffn(
                    y_moe_f32.to(dense_dt).reshape(wc, seq_len, h_dim), ctx, schema
                )
                if rank == 0:
                    stream.h_tensor[w0:w1] = h_next.to(device="cpu", dtype=torch.bfloat16)
                    if stream.pm_tensor is not None and pm_next is not None:
                        stream.pm_tensor[w0:w1] = pm_next.to(device="cpu", dtype=torch.float32)

            if is_dist:
                dist.barrier()

            # Compute exact layer-global ESS-clipped KL-LDLQ importance weights.
            min_ess_target = float(5 * schema.hidden_size)
            kl_w_a, ess_a, applied_clip = ess_clip_importance_weights(
                raw_kl_a_all, max_clip_mult=kl_clip_mult, min_ess=min_ess_target
            )
            kl_w_b, _, _ = ess_clip_importance_weights(
                raw_kl_b_all, max_clip_mult=kl_clip_mult, min_ess=min_ess_target
            )
            rho = spearman_rank_correlation(kl_w_a.numpy(), kl_w_b.numpy())
            kl_weights = 0.5 * (kl_w_a + kl_w_b) if rho > 0.5 else torch.ones_like(kl_w_a)

            # Weight local per-hit sensitivities by exact global kl_weights and aggregate.
            sens_3m = torch.zeros((n_experts, 3), dtype=torch.float64)
            sens_splits = torch.zeros((n_bootstrap_splits, n_experts, 3), dtype=torch.float64)
            if hit_tok_chunks:
                h_tok = torch.cat(hit_tok_chunks).to(torch.long)
                h_eid = torch.cat(hit_eid_chunks).to(torch.long)
                ke = kl_weights[h_tok].to(torch.float64)
                h_sg = torch.cat(hit_sg_chunks).to(torch.float64) * ke
                h_su = torch.cat(hit_su_chunks).to(torch.float64) * ke
                h_sd = torch.cat(hit_sd_chunks).to(torch.float64) * ke
                h_sp = split_ids[h_tok]

                sens_3m[:, 0].scatter_add_(0, h_eid, h_sg)
                sens_3m[:, 1].scatter_add_(0, h_eid, h_su)
                sens_3m[:, 2].scatter_add_(0, h_eid, h_sd)
                for s_idx in range(n_bootstrap_splits):
                    ms = h_sp == s_idx
                    if bool(ms.any()):
                        e_s = h_eid[ms]
                        sens_splits[s_idx, :, 0].scatter_add_(0, e_s, h_sg[ms])
                        sens_splits[s_idx, :, 1].scatter_add_(0, e_s, h_su[ms])
                        sens_splits[s_idx, :, 2].scatter_add_(0, e_s, h_sd[ms])

            # Tiny floor for zero-count local experts matching original behavior.
            for e in my_eids:
                if int(route_counts[e].item()) == 0:
                    wg_r, wu_r, wd_r, _ = w_rms2_loc[e]
                    sens_3m[e, 0] = wg_r * 1e-6
                    sens_3m[e, 1] = wu_r * 1e-6
                    sens_3m[e, 2] = wd_r * 1e-6

            if ep_pg is not None:
                rc_g = route_counts.to(dev)
                rm_g = route_mass.to(dev)
                s3_g = sens_3m.to(dev)
                ss_g = sens_splits.to(dev)
                cs_g = counts_splits.to(dev)
                dist.all_reduce(rc_g, op=dist.ReduceOp.SUM, group=ep_pg)
                dist.all_reduce(rm_g, op=dist.ReduceOp.SUM, group=ep_pg)
                dist.all_reduce(s3_g, op=dist.ReduceOp.SUM, group=ep_pg)
                dist.all_reduce(ss_g, op=dist.ReduceOp.SUM, group=ep_pg)
                dist.all_reduce(cs_g, op=dist.ReduceOp.SUM, group=ep_pg)
                route_counts = rc_g.cpu()
                route_mass = rm_g.cpu()
                sens_3m = s3_g.cpu()
                sens_splits = ss_g.cpu()
                counts_splits = cs_g.cpu()

            h_dense_diag = (h_dense_x2_sum / float(max(1, n_tok))).to(torch.float32).cpu()
            moe_y_norm2_mean = float(moe_y_norm2_sum / float(max(1, n_tok)))

            layer_meta = {
                "layer": lid,
                "n_tokens": n_tok,
                "compact": use_compact,
                "moe_y_norm2_mean": moe_y_norm2_mean,
                "kl_ldlq_ess": round(ess_a, 2),
                "kl_ldlq_applied_clip": round(applied_clip, 3),
                "kl_ldlq_cross_seed_rho": round(rho, 4),
                "kl_ldlq_used_weighted": bool(rho > 0.5),
                "active_experts": int((route_counts > 0).sum().item()),
                "mean_gate_sens": float(sens_3m[:, 0].mean().item()),
                "mean_up_sens": float(sens_3m[:, 1].mean().item()),
                "mean_down_sens": float(sens_3m[:, 2].mean().item()),
                "elapsed_s": round(time.time() - t_l0, 2),
            }

            if rank == 0:
                payload: dict[str, Any] = {
                    "layer": lid,
                    "compact": use_compact,
                    "moe_y_norm2_mean": moe_y_norm2_mean,
                    "kl_weights": kl_weights.to(torch.float16),
                    "H_dense_diag": h_dense_diag,
                    "route_counts": route_counts,
                    "route_mass": route_mass,
                    "sens_3m": sens_3m,
                    "sens_splits": sens_splits,
                    "counts_splits": counts_splits,
                    "sidecar_x": sidecar_x,
                    "sidecar_y_ref": sidecar_y_ref,
                    "meta": layer_meta,
                }
                if not use_compact:
                    # Non-compact path (small synthetic tests): populate full H_in, H_down, coupled_snaps.
                    x_all = torch.cat(full_x_chunks, dim=0).to(dev)
                    rw_all = torch.cat(full_r_w_chunks, dim=0).to(dev)
                    ri_all = torch.cat(full_r_i_chunks, dim=0).to(dev)
                    kl_dev = kl_weights.to(dev)
                    xw_all = x_all * kl_dev.sqrt().unsqueeze(-1)
                    h_all = (xw_all.t() @ xw_all) / float(max(1, n_tok))
                    all_experts_f32 = loader.load_layer_routed_experts(lid, device=dev, out_dtype=torch.float32)

                    h_in_all = torch.empty((n_experts, h_dim, h_dim), dtype=torch.float32)
                    h_down_all = torch.empty((n_experts, inter_full, inter_full), dtype=torch.float32)
                    coupled_snaps: dict[int, dict[str, Any]] = {}
                    rng_np = np.random.default_rng(seed + lid * 101)
                    for e in range(n_experts):
                        t_pos, k_pos = torch.where(ri_all == e)
                        cnt = int(t_pos.numel())
                        if cnt == 0:
                            h_in_all[e] = h_all.cpu()
                            h_down_all[e] = torch.eye(inter_full, dtype=torch.float32)
                            continue
                        xe = x_all[t_pos]
                        we = rw_all[t_pos, k_pos]
                        ke = kl_dev[t_pos]
                        comb_w = (we.square() * ke).clamp_min(1e-12)
                        ess_e = float(comb_w.sum().square().item() / comb_w.square().sum().clamp_min(1e-12).item())
                        blend_r = min(0.5, 0.5 * (ess_e / max(1.0, float(5 * h_dim)))) if ess_e < 5 * h_dim else 0.5
                        xe_w = xe * comb_w.sqrt().unsqueeze(-1)
                        h_routed = (xe_w.t() @ xe_w) / float(comb_w.sum().clamp_min(1e-12).item())
                        h_in_all[e] = (blend_r * h_routed + (1.0 - blend_r) * h_all).cpu()
                        ae = apply_swiglu_cap(
                            F.linear(xe, all_experts_f32[e]["gate"]),
                            F.linear(xe, all_experts_f32[e]["up"]),
                            swiglu_limit=schema.swiglu_limit,
                        )
                        ae_w = ae * comb_w.sqrt().unsqueeze(-1)
                        h_down_all[e] = ((ae_w.t() @ ae_w) / float(comb_w.sum().clamp_min(1e-12).item())).cpu()
                        n_snap = min(cnt, int(max_coupled_tokens))
                        perm = rng_np.permutation(cnt)[:n_snap]
                        perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
                        t_sel = t_pos[perm_t].cpu().tolist()
                        coupled_snaps[e] = {
                            "x0": xe[perm_t].to(torch.float16).cpu(),
                            "domains": [tok_domains[idx] for idx in t_sel],
                        }
                    payload["H_in"] = h_in_all
                    payload["H_down"] = h_down_all
                    payload["coupled_snaps"] = coupled_snaps

                tmp_p = layer_cal_path.with_suffix(".pt.tmp")
                torch.save(payload, tmp_p)
                os.replace(tmp_p, layer_cal_path)
                summary_layers.append(layer_meta)

                peak_gib = (torch.cuda.max_memory_allocated(dev) / float(1 << 30)) if dev.type == "cuda" else 0.0
                print(
                    f"[ptq-v3:stage0] layer={idx_l + 1}/{len(lids)} (id={lid}) elapsed={layer_meta['elapsed_s']:.1f}s "
                    f"active={layer_meta['active_experts']}/{n_experts} kl_ess={ess_a:.0f} rho={rho:.3f} "
                    f"compact={use_compact} peak_vram={peak_gib:.2f}GiB",
                    flush=True,
                )

            del dense_w, local_experts
            if is_dist:
                dist.barrier()

    summary: dict[str, Any] = {}
    if rank == 0:
        summary = {
            "schema": "trellismx.v2.stage0-calibration.v1",
            "compact_stage0": use_compact,
            "layers": summary_layers,
            "domain_audit": domain_audit,
        }
        (cal_dir / "stage0_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------------------
# Stage 0.5: Whole-Model Antithetic Per-Layer Downstream Final-Logit Fisher KLD
# ---------------------------------------------------------------------------

def _bcast_cpu_to_dev(
    t_cpu: torch.Tensor | None,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    ep_pg: dist.ProcessGroup | None,
    rank: int,
) -> torch.Tensor:
    """Broadcast a Rank-0 CPU tensor onto `device` across `ep_pg` (zero unpinned `non_blocking`)."""
    if ep_pg is None:
        assert t_cpu is not None
        return t_cpu.to(device=device, dtype=dtype)
    if rank == 0:
        assert t_cpu is not None
        buf = t_cpu.to(device=device, dtype=dtype).contiguous()
    else:
        buf = torch.empty(shape, dtype=dtype, device=device)
    dist.broadcast(buf, src=0, group=ep_pg)
    return buf


def _perturb_routed_expert_weights(
    em: Mapping[str, torch.Tensor],
    sigma_w: float,
    *,
    seed_val: int,
    out_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Perturb routed expert `(gate, up, down)` matrices with exact per-row relative Gaussian noise `sigma_w * row_rms`."""
    out: dict[str, torch.Tensor] = {}
    for m_i, pname in enumerate(("gate", "up", "down")):
        wf = em[pname].float()
        row_rms = wf.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        g = torch.Generator(device=wf.device).manual_seed((seed_val + m_i * 1009) & 0xFFFFFFFFFFFFFFFF)
        noise = torch.randn(wf.shape, generator=g, dtype=torch.float32, device=wf.device) * (float(sigma_w) * row_rms)
        out[pname] = (wf + noise).to(out_dtype)
    return out


@torch.no_grad()
def _run_ds41_moe_ep_routed_noisy(
    x_ffn: torch.Tensor,
    dense_weights: Mapping[str, torch.Tensor],
    local_experts: Mapping[int, Mapping[str, Any]],
    schema: DS41TensorSchema,
    *,
    experts_are_packed: bool,
    sigma_w: float,
    layer_id: int,
    seed: int,
    ep_group: dist.ProcessGroup | None,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Run exact DS41 MoE with per-row relative Gaussian noise `sigma_w` on routed expert weights ONLY."""
    if not experts_are_packed:
        noisy_experts = {
            e: _perturb_routed_expert_weights(
                em, sigma_w, seed_val=seed + layer_id * 7919 + e * 31, out_dtype=compute_dtype
            )
            for e, em in local_experts.items()
        }
        y_pert, _ = run_ds41_moe_ep(
            x_ffn,
            dense_weights,
            noisy_experts,
            schema,
            experts_are_packed=False,
            ep_group=ep_group,
            compute_dtype=compute_dtype,
        )
        del noisy_experts
        return y_pert

    # Low-VRAM path for single-GPU packed MXFP4: dequantize and perturb one expert at a time.
    bsz, seqlen, dim = x_ffn.shape
    x_flat = x_ffn.reshape(-1, dim)
    r_weights, r_indices = compute_ds41_router(
        x_flat,
        dense_weights["router.weight"],
        dense_weights.get("router.bias"),
        top_k=schema.top_k,
        route_scale=schema.route_scale,
        scoring_func=schema.scoring_func,
    )
    y_f32 = torch.zeros((x_flat.shape[0], dim), dtype=torch.float32, device=x_flat.device)
    counts = torch.bincount(r_indices.reshape(-1), minlength=schema.num_experts).tolist()
    for eid, packed_entry in local_experts.items():
        if counts[eid] == 0:
            continue
        t_pos, k_pos = torch.where(r_indices == eid)
        if t_pos.numel() == 0:
            continue
        em_clean = dequantize_packed_expert(packed_entry, out_dtype=torch.float32)
        em_noisy = _perturb_routed_expert_weights(
            em_clean, sigma_w, seed_val=seed + layer_id * 7919 + eid * 31, out_dtype=compute_dtype
        )
        xe = x_flat[t_pos].to(compute_dtype)
        we = r_weights[t_pos, k_pos].unsqueeze(-1)
        a = apply_swiglu_cap(F.linear(xe, em_noisy["gate"]), F.linear(xe, em_noisy["up"]), swiglu_limit=schema.swiglu_limit)
        y_f32.index_add_(0, t_pos, F.linear((a * we).to(compute_dtype), em_noisy["down"]).float())
    if ep_group is not None and dist.is_initialized() and dist.get_world_size(ep_group) > 1:
        dist.all_reduce(y_f32, op=dist.ReduceOp.SUM, group=ep_group)
    if all(k in dense_weights for k in ("ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2")):
        sw1, sw3, sw2 = dense_weights["ffn.shared_experts.w1"], dense_weights["ffn.shared_experts.w3"], dense_weights["ffn.shared_experts.w2"]
        sa = apply_swiglu_cap(F.linear(x_flat.to(sw1.dtype), sw1), F.linear(x_flat.to(sw3.dtype), sw3), swiglu_limit=schema.swiglu_limit)
        y_f32.add_(F.linear(sa.to(sw2.dtype), sw2).float())
    return y_f32.to(x_ffn.dtype).reshape(bsz, seqlen, dim)


@torch.no_grad()
def stage0_measure_layer_fisher_kld(
    loader: DS41ShardLoader,
    calib_inputs: torch.Tensor,
    out_dir: Path,
    *,
    layer_ids: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
    sens_windows: int = 6,
    noise_rel_std: float | None = None,
    bit_mode: Literal["direct", "monokor"] = LOCKED_MODE,  # type: ignore[assignment]
    probe_batch_size: int = 16,
    seed: int = 20261223,
    resume: bool = True,
) -> dict[str, Any]:
    """Stage 0.5: Single-pass EP=8 direct routed-weight `r25` per-layer downstream final-logit KLD probe.

    Loads every layer's weights ONCE in a single outer loop `m = 0 .. L-1`, forks one perturbed
    stream per layer by adding per-row relative Gaussian noise `sigma_w = sqrt(sigma2_r25)` ONLY to
    routed expert `(gate, up, down)` weights (zero shared-expert contamination, zero `eps_norm2`
    sink-token blowup), advances all previously forked probes in batches, and scores exact FP64
    `KL(p_teacher || p_perturbed)` at the final LM head on Rank 0 to compute exact downstream
    per-layer sensitivity `fisher_gain[l] = kl_routed_r25[l] / sigma2_r25`.
    """
    t0_all = time.time()
    dev = torch.device(device)
    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    ep_pg = dist.group.WORLD if (is_dist and world_size > 1) else None

    sigma_r25 = math.sqrt(RATE_BY_NAME["r25"].distortion_sigma2(bit_mode))
    sigma_w = float(noise_rel_std) if (noise_rel_std is not None and float(noise_rel_std) > 0.0) else sigma_r25
    sigma2_ref = float(sigma_w * sigma_w)

    schema = loader.schema
    lids = list(range(schema.num_layers)) if layer_ids is None else [int(l) for l in layer_ids]
    cal_dir = out_dir / "stage0_cal"
    out_path = cal_dir / "layer_fisher_kld.json"
    if rank == 0:
        cal_dir.mkdir(parents=True, exist_ok=True)
    if is_dist:
        dist.barrier()

    # Check resumable v2 cache on Rank 0 (rejects legacy v1 isotropic y_moe cache) and broadcast status.
    cached_ok = [False]
    cached_doc: dict[str, Any] = {}
    if resume and rank == 0 and out_path.is_file():
        try:
            cand = json.loads(out_path.read_text(encoding="utf-8"))
            if (
                isinstance(cand, dict)
                and cand.get("schema") == "trellismx.v2.layer-fisher-kld.v2"
                and isinstance(cand.get("layers"), dict)
                and all(str(lid) in cand["layers"] for lid in lids)
            ):
                cached_ok[0] = True
                cached_doc = cand
        except Exception:
            cached_ok[0] = False
    if is_dist:
        dist.broadcast_object_list(cached_ok, src=0)
    if cached_ok[0]:
        return cached_doc

    norm_in, is_ids, n_win, seq_len, _, _ = _normalize_calib_inputs(calib_inputs, None, schema.hidden_size, 5)
    has_embed_head = (schema.embed_key in loader.weight_map) and (schema.head_key in loader.weight_map)
    if (not is_ids) or (not has_embed_head) or (seq_len < 2) or (not lids):
        fallback_layers = {
            str(lid): {
                "layer": lid,
                "kl_routed_r25": 0.0,
                "sigma2_ref": sigma2_ref,
                "fisher_gain": 1.0,
                "jackknife_se_log_fisher_gain": None,
                "kl_pos": 0.0,
                "kl_neg": 0.0,
                "kl_antithetic": 0.0,
                "mean_eps_norm2": sigma2_ref,
            }
            for lid in lids
        }
        doc = {
            "schema": "trellismx.v2.layer-fisher-kld.v2",
            "probe_type": "routed_weight_r25_gaussian",
            "fallback_unit_gain": True,
            "bit_mode": bit_mode,
            "sigma_w": sigma_w,
            "sigma2_ref": sigma2_ref,
            "noise_rel_std": sigma_w,
            "n_sens_windows": 0,
            "seq_len": seq_len,
            "elapsed_s": round(time.time() - t0_all, 2),
            "layers": fallback_layers,
        }
        if rank == 0:
            tmp_p = out_path.with_suffix(".json.tmp")
            tmp_p.write_text(json.dumps(doc, indent=2) + "\n")
            os.replace(tmp_p, out_path)
        if is_dist:
            dist.barrier()
        return doc

    n_sens = min(max(1, int(sens_windows)), n_win)
    win_indices = np.linspace(0, n_win - 1, num=n_sens, dtype=np.int64).tolist()
    sel_ids = norm_in[win_indices].to(torch.long)  # [n_sens, seq_len]
    h_dim = schema.hidden_size
    n_experts = schema.num_experts
    my_eids = [e for e in range(n_experts) if e % world_size == rank]
    dense_dt = torch.bfloat16 if (dev.type == "cuda" or n_experts >= 32) else torch.float32
    store_dt = torch.bfloat16 if (dev.type == "cuda" or n_experts >= 32) else torch.float32
    full_arch = schema.has_full_ds41_arch

    engram_layout = EngramLayout.from_schema(schema) if full_arch else None
    engram_hasher = DS41NgramHasher(loader.ckpt_dir, schema, engram_layout) if engram_layout is not None else None
    eng_hashes_clean = engram_hasher.compute_hashes(sel_ids) if engram_hasher is not None else None

    # Rank 0 owns CPU stream buffers (zero 8x host RAM duplication); all ranks own compact SharedAttnState.
    h_clean_cpu: torch.Tensor | None = None
    pm_clean_cpu: torch.Tensor | None = None
    if rank == 0:
        emb = loader.load_embeddings_and_head(device="cpu")["embed"].to(store_dt)
        e0 = F.embedding(sel_ids, emb)  # [n_sens, S, H]
        if full_arch:
            h_clean_cpu = e0.unsqueeze(2).repeat(1, 1, schema.hc_mult, 1).contiguous()
            pm_clean_cpu = make_identity_pre_mix(n_sens, seq_len, schema.hc_mult, torch.device("cpu"))
        else:
            h_clean_cpu = e0.contiguous()
        del emb
    if is_dist:
        dist.barrier()

    st_clean_cpu = SharedAttnState()
    # Single routed-weight probe stream per layer `p = 0 .. L-1`.
    probe_h_cpu: dict[int, torch.Tensor] = {}
    probe_pm_cpu: dict[int, torch.Tensor] = {}
    probe_st_cpu: dict[int, SharedAttnState] = {}

    p_bs = max(1, int(probe_batch_size))
    h_unit_tail = (seq_len, schema.hc_mult, h_dim) if full_arch else (seq_len, h_dim)

    def _run_layer_batch(
        h_dev: torch.Tensor,
        pm_dev: torch.Tensor | None,
        st_dev: SharedAttnState,
        lid_cur: int,
        dense_w: Mapping[str, torch.Tensor],
        local_experts: Mapping[int, Mapping[str, Any]],
        experts_packed: bool,
        eng_h_batch: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        ctx = run_ds41_layer_pre_ffn(
            h_dev,
            pm_dev,
            lid_cur,
            dense_w,
            st_dev,
            schema,
            loader=loader,
            engram_hash_ids_layer=eng_h_batch,
            ep_group=ep_pg,
        )
        y_moe, _ = run_ds41_moe_ep(
            ctx.x_ffn,
            dense_w,
            local_experts,
            schema,
            experts_are_packed=experts_packed,
            ep_group=ep_pg,
            compute_dtype=dense_dt,
        )
        return run_ds41_layer_post_ffn(y_moe, ctx, schema)

    for m, lid in enumerate(lids):
        t_m0 = time.time()
        dense_w = loader.load_layer_full_dense(lid, device=dev, out_dtype=dense_dt)
        local_experts, experts_packed = _load_local_experts_for_ep(loader, lid, my_eids, dev, world_size=world_size)

        eng_h_layer_clean = None
        if eng_hashes_clean is not None and engram_hasher is not None and lid in engram_hasher.layout.layer_ids:
            l_idx = engram_hasher.layout.layer_ids.index(lid)
            eng_h_layer_clean = eng_hashes_clean[:, :, l_idx, :]  # [n_sens, S, n_hash_cols]

        # 1. Advance all previously forked probe streams `p = 0 .. m - 1` through clean layer `lid`.
        prev_keys = list(range(m))
        if prev_keys:
            if n_sens <= p_bs:
                streams_per_batch = max(1, p_bs // n_sens)
                for b0 in range(0, len(prev_keys), streams_per_batch):
                    b_keys = prev_keys[b0 : b0 + streams_per_batch]
                    k_st = len(b_keys)
                    b_tot = k_st * n_sens
                    st_cat = SharedAttnState.cat([probe_st_cpu[pk] for pk in b_keys]).to(dev)
                    eng_b = eng_h_layer_clean.repeat(k_st, 1, 1) if eng_h_layer_clean is not None else None
                    h_cpu_cat = torch.cat([probe_h_cpu[pk] for pk in b_keys], dim=0) if rank == 0 else None
                    pm_cpu_cat = (
                        torch.cat([probe_pm_cpu[pk] for pk in b_keys], dim=0) if (rank == 0 and full_arch) else None
                    )
                    h_b = _bcast_cpu_to_dev(h_cpu_cat, (b_tot, *h_unit_tail), dense_dt, dev, ep_pg, rank)
                    pm_b = (
                        _bcast_cpu_to_dev(pm_cpu_cat, (b_tot, seq_len, schema.hc_mult), torch.float32, dev, ep_pg, rank)
                        if full_arch
                        else None
                    )
                    h_nxt, pm_nxt = _run_layer_batch(
                        h_b, pm_b, st_cat, lid, dense_w, local_experts, experts_packed, eng_b
                    )
                    if rank == 0:
                        h_s_cpu = h_nxt.to(device="cpu", dtype=store_dt).split(n_sens, dim=0)
                        pm_s_cpu = (
                            pm_nxt.to(device="cpu", dtype=torch.float32).split(n_sens, dim=0)
                            if (full_arch and pm_nxt is not None)
                            else None
                        )
                        for j, pk in enumerate(b_keys):
                            probe_h_cpu[pk] = h_s_cpu[j].contiguous()
                            if pm_s_cpu is not None:
                                probe_pm_cpu[pk] = pm_s_cpu[j].contiguous()
                    st_splits = st_cat.to("cpu").split([n_sens] * k_st)
                    for j, pk in enumerate(b_keys):
                        probe_st_cpu[pk] = st_splits[j]
                    if ep_pg is not None:
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        dist.barrier(group=ep_pg)
            else:
                for pk in prev_keys:
                    st_chunks_out: list[SharedAttnState] = []
                    h_chunks_out: list[torch.Tensor] = []
                    pm_chunks_out: list[torch.Tensor] = []
                    sizes = [min(p_bs, n_sens - w0) for w0 in range(0, n_sens, p_bs)]
                    st_in_chunks = probe_st_cpu[pk].split(sizes)
                    pos_w = 0
                    for ci, wc in enumerate(sizes):
                        w0, w1 = pos_w, pos_w + wc
                        pos_w = w1
                        st_c = st_in_chunks[ci].to(dev)
                        eng_b = eng_h_layer_clean[w0:w1] if eng_h_layer_clean is not None else None
                        h_b = _bcast_cpu_to_dev(
                            probe_h_cpu[pk][w0:w1] if rank == 0 else None, (wc, *h_unit_tail), dense_dt, dev, ep_pg, rank
                        )
                        pm_b = (
                            _bcast_cpu_to_dev(
                                probe_pm_cpu[pk][w0:w1] if rank == 0 else None,
                                (wc, seq_len, schema.hc_mult),
                                torch.float32,
                                dev,
                                ep_pg,
                                rank,
                            )
                            if full_arch
                            else None
                        )
                        h_nxt, pm_nxt = _run_layer_batch(
                            h_b, pm_b, st_c, lid, dense_w, local_experts, experts_packed, eng_b
                        )
                        if rank == 0:
                            h_chunks_out.append(h_nxt.to(device="cpu", dtype=store_dt))
                            if full_arch and pm_nxt is not None:
                                pm_chunks_out.append(pm_nxt.to(device="cpu", dtype=torch.float32))
                        st_chunks_out.append(st_c.to("cpu"))
                        if ep_pg is not None:
                            if dev.type == "cuda":
                                torch.cuda.synchronize(dev)
                            dist.barrier(group=ep_pg)
                    probe_st_cpu[pk] = SharedAttnState.cat(st_chunks_out)
                    if rank == 0:
                        probe_h_cpu[pk] = torch.cat(h_chunks_out, dim=0)
                        if full_arch and pm_chunks_out:
                            probe_pm_cpu[pk] = torch.cat(pm_chunks_out, dim=0)

        # 2. Run clean stream through layer `lid` and fork ONE routed-weight `r25`-perturbed stream `m`.
        h_cln_chunks: list[torch.Tensor] = []
        pm_cln_chunks: list[torch.Tensor] = []
        h_prt_chunks: list[torch.Tensor] = []
        pm_prt_chunks: list[torch.Tensor] = []
        st_cln_chunks_out: list[SharedAttnState] = []

        cln_sizes = [min(p_bs, n_sens - w0) for w0 in range(0, n_sens, p_bs)]
        st_cln_in = st_clean_cpu.split(cln_sizes)
        pos_w = 0
        for ci, wc in enumerate(cln_sizes):
            w0, w1 = pos_w, pos_w + wc
            pos_w = w1
            st_c = st_cln_in[ci].to(dev)
            eng_c = eng_h_layer_clean[w0:w1] if eng_h_layer_clean is not None else None
            h_c = _bcast_cpu_to_dev(
                h_clean_cpu[w0:w1] if rank == 0 else None, (wc, *h_unit_tail), dense_dt, dev, ep_pg, rank
            )
            pm_c = (
                _bcast_cpu_to_dev(
                    pm_clean_cpu[w0:w1] if rank == 0 else None,
                    (wc, seq_len, schema.hc_mult),
                    torch.float32,
                    dev,
                    ep_pg,
                    rank,
                )
                if full_arch
                else None
            )
            ctx_c = run_ds41_layer_pre_ffn(
                h_c, pm_c, lid, dense_w, st_c, schema, loader=loader, engram_hash_ids_layer=eng_c, ep_group=ep_pg
            )
            y_cln, _ = run_ds41_moe_ep(
                ctx_c.x_ffn,
                dense_w,
                local_experts,
                schema,
                experts_are_packed=experts_packed,
                ep_group=ep_pg,
                compute_dtype=dense_dt,
            )
            y_prt = _run_ds41_moe_ep_routed_noisy(
                ctx_c.x_ffn,
                dense_w,
                local_experts,
                schema,
                experts_are_packed=experts_packed,
                sigma_w=sigma_w,
                layer_id=lid,
                seed=seed,
                ep_group=ep_pg,
                compute_dtype=dense_dt,
            )

            h_nxt_c, pm_nxt_c = run_ds41_layer_post_ffn(y_cln, ctx_c, schema)
            h_nxt_p, pm_nxt_p = run_ds41_layer_post_ffn(y_prt, ctx_c, schema)

            if rank == 0:
                h_cln_chunks.append(h_nxt_c.to(device="cpu", dtype=store_dt))
                h_prt_chunks.append(h_nxt_p.to(device="cpu", dtype=store_dt))
                if full_arch and pm_nxt_c is not None and pm_nxt_p is not None:
                    pm_cln_chunks.append(pm_nxt_c.to(device="cpu", dtype=torch.float32))
                    pm_prt_chunks.append(pm_nxt_p.to(device="cpu", dtype=torch.float32))
            st_cln_chunks_out.append(st_c.to("cpu"))
            if ep_pg is not None:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                dist.barrier(group=ep_pg)

        st_clean_cpu = SharedAttnState.cat(st_cln_chunks_out)
        probe_st_cpu[m] = st_clean_cpu.clone()
        if rank == 0:
            h_clean_cpu = torch.cat(h_cln_chunks, dim=0)
            probe_h_cpu[m] = torch.cat(h_prt_chunks, dim=0)
            if full_arch:
                pm_clean_cpu = torch.cat(pm_cln_chunks, dim=0)
                probe_pm_cpu[m] = torch.cat(pm_prt_chunks, dim=0)

        del dense_w, local_experts
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        if is_dist:
            dist.barrier()
        if rank == 0 and (m == 0 or (m + 1) % 5 == 0 or m + 1 == len(lids)):
            peak_gib = (torch.cuda.max_memory_allocated(dev) / float(1 << 30)) if dev.type == "cuda" else 0.0
            print(
                f"[ptq-v3:stage0.5] routed-r25 layer={m + 1}/{len(lids)} (id={lid}) "
                f"active_probes={m + 1} elapsed={time.time() - t_m0:.1f}s peak_vram={peak_gib:.2f}GiB",
                flush=True,
            )

    # 3. Score exact FP64 final-logit KLD on Rank 0 ONLY (zero NCCL vocab-sharding overhead/risk).
    doc: dict[str, Any] = {}
    if rank == 0:
        try:
            from .eval_kld_zerofloor import score_window_kld_fp64
        except ImportError:
            from eval_kld_zerofloor import score_window_kld_fp64  # type: ignore[no-redef]

        top = loader.load_embeddings_and_head(device=dev)
        final_norm = top.get("norm")
        if final_norm is not None:
            final_norm = final_norm.to(torch.float32)
        head_full = top["head"].to(torch.float32)
        del top

        assert h_clean_cpu is not None
        t_logits_list: list[torch.Tensor] = []
        for w_i in range(n_sens):
            hc_w = h_clean_cpu[w_i : w_i + 1].to(device=dev, dtype=dense_dt)
            pmc_w = (
                pm_clean_cpu[w_i : w_i + 1].to(device=dev, dtype=torch.float32)
                if (full_arch and pm_clean_cpu is not None)
                else None
            )
            t_logits_list.append(run_ds41_final_head(hc_w, pmc_w, final_norm, head_full, schema).squeeze(0)[:-1])

        layers_fisher: dict[str, dict[str, Any]] = {}
        kl_per_window_mat: list[list[float]] = []
        for m, lid in enumerate(lids):
            w_kls: list[float] = []
            for w_i in range(n_sens):
                hp_w = probe_h_cpu[m][w_i : w_i + 1].to(device=dev, dtype=dense_dt)
                pmp_w = (
                    probe_pm_cpu[m][w_i : w_i + 1].to(device=dev, dtype=torch.float32)
                    if full_arch
                    else None
                )
                s_log = run_ds41_final_head(hp_w, pmp_w, final_norm, head_full, schema).squeeze(0)[:-1]
                sc = score_window_kld_fp64(s_log, t_logits_list[w_i], pg=None)
                w_kls.append(float(sc["kls"].mean()))
            probe_h_cpu.pop(m, None)
            probe_pm_cpu.pop(m, None)
            probe_st_cpu.pop(m, None)

            kl_per_window_mat.append(w_kls)
            kl_routed = max(float(np.mean(w_kls)), 1e-12)
            fg = kl_routed / max(sigma2_ref, 1e-12)

            if n_sens >= 2:
                loo_log = [
                    math.log(max(float(np.mean([w_kls[w] for w in range(n_sens) if w != leave])), 1e-18))
                    for leave in range(n_sens)
                ]
                loo_arr = np.asarray(loo_log, dtype=np.float64)
                jk_se_log_fg: float | None = float(
                    math.sqrt(((n_sens - 1.0) / float(n_sens)) * float(((loo_arr - loo_arr.mean()) ** 2).sum()))
                )
            else:
                jk_se_log_fg = None

            layers_fisher[str(lid)] = {
                "layer": lid,
                "kl_routed_r25": kl_routed,
                "sigma2_ref": sigma2_ref,
                "fisher_gain": fg,
                "jackknife_se_log_fisher_gain": jk_se_log_fg,
                "kl_per_window": w_kls,
                "kl_pos": kl_routed,
                "kl_neg": kl_routed,
                "kl_antithetic": kl_routed,
                "mean_eps_norm2": sigma2_ref,
                "kl_antithetic_per_window": w_kls,
                "eps_norm2_per_window": [sigma2_ref] * n_sens,
            }

        del t_logits_list, head_full, final_norm
        doc = {
            "schema": "trellismx.v2.layer-fisher-kld.v2",
            "probe_type": "routed_weight_r25_gaussian",
            "fallback_unit_gain": False,
            "bit_mode": bit_mode,
            "sigma_w": sigma_w,
            "sigma2_ref": sigma2_ref,
            "noise_rel_std": sigma_w,
            "n_sens_windows": int(n_sens),
            "seq_len": int(seq_len),
            "layer_ids": lids,
            "kl_per_window": kl_per_window_mat,
            "elapsed_s": round(time.time() - t0_all, 2),
            "layers": layers_fisher,
        }
        tmp_p = out_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(doc, indent=2) + "\n")
        os.replace(tmp_p, out_path)
        kls_v = [v["kl_routed_r25"] for v in layers_fisher.values()]
        fgs_v = [v["fisher_gain"] for v in layers_fisher.values()]
        jks_v = [v["jackknife_se_log_fisher_gain"] for v in layers_fisher.values() if v["jackknife_se_log_fisher_gain"] is not None]
        jk_str = f" jk_se_log_fg(med/max)={float(np.median(jks_v)):.4f}/{max(jks_v):.4f}" if jks_v else ""
        print(
            f"[ptq-v3:stage0.5] DONE routed-r25 layers={len(lids)} sens_windows={n_sens} sigma_w={sigma_w:.4f} "
            f"kl_r25(min/med/max/sum)={min(kls_v):.4e}/{float(np.median(kls_v)):.4e}/{max(kls_v):.4e}/{sum(kls_v):.4e} "
            f"fisher_gain(min/max)={min(fgs_v):.4e}/{max(fgs_v):.4e}{jk_str} elapsed={doc['elapsed_s']:.1f}s",
            flush=True,
        )

    probe_h_cpu.clear()
    probe_pm_cpu.clear()
    probe_st_cpu.clear()
    if is_dist:
        dist.barrier()
    return doc


# ---------------------------------------------------------------------------
# Stage 1: Empirical-Bayes Shrunk + 5-Bootstrap Global Cross-Layer Lagrangian DP
# ---------------------------------------------------------------------------

def compute_exact_s0_overhead_bpw(
    hidden_size: int,
    moe_inter: int,
    *,
    tp_size: int = 2,
    dtype_bits: int = 16,
) -> float:
    """Exact per-row FP16 `s0` storage overhead in bpw (including replicated `down` row scales across TP)."""
    if moe_inter % tp_size != 0:
        raise ValueError(f"moe_inter={moe_inter} not divisible by tp_size={tp_size}")
    i_local = moe_inter // tp_size
    s0_bits = (2 * i_local + hidden_size) * int(dtype_bits)
    local_weights = 3 * hidden_size * i_local
    return float(s0_bits / float(local_weights))


def _empirical_bayes_shrink(
    raw_imp: np.ndarray,
    counts: np.ndarray,
    kappa: float,
    *,
    winsor_mult: float = 6.0,
) -> np.ndarray:
    """Empirical-Bayes shrinkage of winsorized per-activation severity (`sens / n_e`), preserving token frequency totals."""
    n = counts[:, :, None].astype(np.float64)
    sev = np.where(n > 0.0, raw_imp / np.maximum(n, 1.0), 0.0)
    if float(winsor_mult) > 0.0:
        for idx_l in range(sev.shape[0]):
            for m_i in range(sev.shape[2]):
                pos_mask = (counts[idx_l] > 0) & (sev[idx_l, :, m_i] > 0.0)
                if bool(np.any(pos_mask)):
                    sev_med = float(np.median(sev[idx_l, pos_mask, m_i]))
                    if sev_med > 0.0:
                        sev[idx_l, :, m_i] = np.minimum(sev[idx_l, :, m_i], float(winsor_mult) * sev_med)
    sev_bar = (n * sev).sum(axis=1, keepdims=True) / np.maximum(n.sum(axis=1, keepdims=True), 1.0)
    sev_shrunk = (n * sev + float(kappa) * sev_bar) / np.maximum(n + float(kappa), 1e-12)
    shrunk = np.where(n > 0.0, n * sev_shrunk, np.where(raw_imp > 0.0, raw_imp, 1e-6 * sev_bar))
    return np.maximum(shrunk, 1e-18)


def solve_global_lagrangian_dp_3matrix(
    importance: np.ndarray,  # [L, E, 3] positive shrunk sensitivity
    weight_counts: np.ndarray,  # [L, E, 3] int64 exact matrix parameter counts
    *,
    target_payload_bpw: float,
    bit_mode: Literal["direct", "monokor"] = LOCKED_MODE,  # type: ignore[assignment]
    max_r40_fraction: float = 0.25,
) -> tuple[np.ndarray, float, float]:
    """Global cross-layer Lagrangian DP over decoupled 3-matrix `(r_gate, r_up, r_down)` units."""
    n_layers, n_experts, n_mats = importance.shape
    assert n_mats == 3
    n_units = n_layers * n_experts * n_mats

    imp_flat = importance.reshape(n_units).astype(np.float64)
    wc_flat = weight_counts.reshape(n_units).astype(np.int64)
    total_weights = int(wc_flat.sum())
    sigmas = np.array([r.distortion_sigma2(bit_mode) for r in RATE_MENU], dtype=np.float64)
    bpws = np.array([r.bpw for r in RATE_MENU], dtype=np.float64)

    min_bpw = float(bpws[0])
    max_bpw = float(bpws[-1])
    clamped_payload = min(max(float(target_payload_bpw), min_bpw), max_bpw)

    all_equal_wc = bool(np.all(wc_flat == wc_flat[0]))
    if all_equal_wc:
        step_budget = int(math.floor((clamped_payload - min_bpw) * 2.0 * n_units + 1e-9))
        step_budget = max(0, min(step_budget, 4 * n_units))
        max_r40_units = max(0, int(math.floor(max_r40_fraction * n_units)))

        deltas = sigmas[:-1] - sigmas[1:]
        assert np.all(deltas > 0), f"Non-monotone distortion menu: {deltas}"

        gains_03 = imp_flat[:, None] * deltas[:3][None, :]
        gains_34 = imp_flat * deltas[3]
        u_ids_03 = np.repeat(np.arange(n_units, dtype=np.int64), 3)
        s_ids_03 = np.tile(np.arange(3, dtype=np.int64), n_units)
        u_ids_34 = np.arange(n_units, dtype=np.int64)
        s_ids_34 = np.full(n_units, 3, dtype=np.int64)

        all_g = np.concatenate((gains_03.reshape(-1), gains_34))
        all_u = np.concatenate((u_ids_03, u_ids_34))
        all_s = np.concatenate((s_ids_03, s_ids_34))
        order = np.argsort(-all_g, kind="mergesort")

        rates_flat = np.zeros((n_units,), dtype=np.uint8)
        used = 0
        r40_used = 0
        last_lambda = 0.0
        for idx in order:
            if used >= step_budget:
                break
            st = int(all_s[idx])
            if st == 3:
                if r40_used >= max_r40_units:
                    continue
                r40_used += 1
            rates_flat[int(all_u[idx])] += 1
            last_lambda = float(all_g[idx])
            used += 1

        achieved_payload = float((bpws[rates_flat] * wc_flat).sum() / float(total_weights))
        return rates_flat.reshape(n_layers, n_experts, n_mats), achieved_payload, last_lambda

    g_wc = int(np.gcd.reduce(wc_flat))
    q_weights = (wc_flat // g_wc).astype(np.int64)
    total_q = int(q_weights.sum())
    target_excess_q = int(math.floor((clamped_payload - min_bpw) * 2.0 * total_q + 1e-9))
    target_excess_q = max(0, min(target_excess_q, 4 * total_q))

    dp = np.full((target_excess_q + 1,), np.inf, dtype=np.float64)
    dp[0] = 0.0
    choice = np.zeros((n_units, target_excess_q + 1), dtype=np.uint8)
    for u in range(n_units):
        qu = int(q_weights[u])
        iu = float(imp_flat[u])
        new_dp = np.full_like(dp, np.inf)
        new_ch = np.zeros((target_excess_q + 1,), dtype=np.uint8)
        for r in range(5):
            cost = r * qu
            if cost > target_excess_q:
                continue
            cand = dp[: target_excess_q + 1 - cost] + iu * sigmas[r]
            better = cand < new_dp[cost:]
            new_dp[cost:] = np.where(better, cand, new_dp[cost:])
            new_ch[cost:] = np.where(better, r, new_ch[cost:])
        dp = new_dp
        choice[u] = new_ch

    best_b = int(np.argmin(dp))
    rates_flat = np.zeros((n_units,), dtype=np.uint8)
    rem = best_b
    for u in range(n_units - 1, -1, -1):
        r = int(choice[u, rem])
        rates_flat[u] = r
        rem -= r * int(q_weights[u])

    achieved_payload = float((bpws[rates_flat] * wc_flat).sum() / float(total_weights))
    return rates_flat.reshape(n_layers, n_experts, n_mats), achieved_payload, 0.0


def stage1_allocate_rates(
    stage0_dir: Path,
    out_path: Path,
    *,
    layer_ids: Sequence[int],
    hidden_size: int,
    moe_inter: int,
    target_bpw: float = 2.445,
    tp_size: int = 2,
    s0_overhead_bpw: float | None = None,
    bit_mode: Literal["direct", "monokor"] = LOCKED_MODE,  # type: ignore[assignment]
    kappa: float = 256.0,
    winsor_mult: float = 6.0,
    max_r40_fraction: float = 0.25,
    n_bootstraps: int = 5,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Stage 1: Winsorized Empirical-Bayes shrunk + layer-KLD-calibrated 5-bootstrap global Lagrangian DP."""
    lids = [int(l) for l in layer_ids]
    n_layers = len(lids)

    sens_list, cnt_list, splits_sens_list, splits_cnt_list = [], [], [], []
    for lid in lids:
        d = torch.load(stage0_dir / f"cal_layer_{lid:03d}.pt", map_location="cpu", weights_only=False)
        sens_list.append(d["sens_3m"].numpy().astype(np.float64, copy=True))
        cnt_list.append(d["route_counts"].numpy())
        splits_sens_list.append(d["sens_splits"].numpy().astype(np.float64, copy=True))
        splits_cnt_list.append(d["counts_splits"].numpy())

    sens_full = np.stack(sens_list, axis=0)
    cnt_full = np.stack(cnt_list, axis=0)
    sens_splits = np.stack(splits_sens_list, axis=1)
    cnt_splits = np.stack(splits_cnt_list, axis=1)
    n_splits = sens_splits.shape[0]
    n_experts = sens_full.shape[1]

    # Load downstream whole-model per-layer Fisher KLD calibration when Stage 0.5 artifact is present.
    fisher_path = stage0_dir / "layer_fisher_kld.json"
    layer_fisher_kld_used = False
    fisher_by_lid: dict[int, dict[str, Any]] = {}
    if fisher_path.is_file():
        try:
            fdoc = json.loads(fisher_path.read_text(encoding="utf-8"))
            flayers = fdoc.get("layers", {}) if isinstance(fdoc, dict) else {}
            if (not fdoc.get("fallback_unit_gain", False)) and all(str(lid) in flayers for lid in lids):
                for lid in lids:
                    fisher_by_lid[lid] = flayers[str(lid)]
                layer_fisher_kld_used = True
        except Exception:
            layer_fisher_kld_used = False

    def _apply_layer_fisher_calibration(local_shrunk: np.ndarray) -> np.ndarray:
        if not layer_fisher_kld_used:
            return local_shrunk
        out = local_shrunk.copy()
        for idx_l, lid in enumerate(lids):
            fg = max(float(fisher_by_lid[lid]["fisher_gain"]), 1e-18)
            layer_sum = float(out[idx_l].sum())
            if layer_sum > 1e-18:
                p_layer = out[idx_l] / layer_sum
            else:
                p_layer = np.full_like(out[idx_l], 1.0 / float(out[idx_l].size))
            out[idx_l] = np.maximum(p_layer * fg, 1e-18)
        return out

    exact_s0_bpw = compute_exact_s0_overhead_bpw(hidden_size, moe_inter, tp_size=tp_size, dtype_bits=16)
    eff_s0_bpw = exact_s0_bpw if s0_overhead_bpw is None else float(s0_overhead_bpw)
    target_payload_bpw = max(2.0, float(target_bpw) - eff_s0_bpw)

    weight_counts = np.empty((n_layers, n_experts, 3), dtype=np.int64)
    weight_counts[:, :, 0] = moe_inter * hidden_size
    weight_counts[:, :, 1] = moe_inter * hidden_size
    weight_counts[:, :, 2] = hidden_size * moe_inter

    shrunk_local = _empirical_bayes_shrink(sens_full, cnt_full, kappa=kappa, winsor_mult=winsor_mult)
    shrunk_full = _apply_layer_fisher_calibration(shrunk_local)
    rates_grid, achieved_payload_bpw, lam = solve_global_lagrangian_dp_3matrix(
        shrunk_full,
        weight_counts,
        target_payload_bpw=target_payload_bpw,
        bit_mode=bit_mode,
        max_r40_fraction=max_r40_fraction,
    )
    achieved_effective_bpw = achieved_payload_bpw + eff_s0_bpw
    sigmas_lut = np.array([r.distortion_sigma2(bit_mode) for r in RATE_MENU], dtype=np.float64)
    predicted_total_kld_nats = float((shrunk_full * sigmas_lut[rates_grid]).sum()) if layer_fisher_kld_used else None
    predicted_uniform_r25_kld_nats = (
        float((shrunk_full * sigmas_lut[RATE_BY_NAME["r25"].rate_id]).sum()) if layer_fisher_kld_used else None
    )

    rng = np.random.default_rng(seed)
    boot_rates: list[np.ndarray] = []
    for _ in range(int(n_bootstraps)):
        draw = rng.integers(0, n_splits, size=n_splits)
        b_sens = sens_splits[draw].sum(axis=0)
        b_cnt = cnt_splits[draw].sum(axis=0)
        b_shrunk_local = _empirical_bayes_shrink(b_sens, b_cnt, kappa=kappa, winsor_mult=winsor_mult)
        b_shrunk = _apply_layer_fisher_calibration(b_shrunk_local)
        b_r, _, _ = solve_global_lagrangian_dp_3matrix(
            b_shrunk,
            weight_counts,
            target_payload_bpw=target_payload_bpw,
            bit_mode=bit_mode,
            max_r40_fraction=max_r40_fraction,
        )
        boot_rates.append(b_r)

    exact_agreements = [float((b_r == rates_grid).mean()) for b_r in boot_rates]
    within1_agreements = [float((np.abs(b_r.astype(np.int32) - rates_grid.astype(np.int32)) <= 1).mean()) for b_r in boot_rates]
    mean_exact = float(np.mean(exact_agreements)) if exact_agreements else 1.0
    min_exact = float(np.min(exact_agreements)) if exact_agreements else 1.0
    mean_within1 = float(np.mean(within1_agreements)) if within1_agreements else 1.0

    rate_counts = {r.name: int((rates_grid == r.rate_id).sum()) for r in RATE_MENU}
    bpw_lut = np.array([r.bpw for r in RATE_MENU], dtype=np.float64)
    per_matrix_mean_bpw = {
        "gate": round(float(bpw_lut[rates_grid[:, :, 0]].mean()), 6),
        "up": round(float(bpw_lut[rates_grid[:, :, 1]].mean()), 6),
        "down": round(float(bpw_lut[rates_grid[:, :, 2]].mean()), 6),
    }

    layers_doc: dict[str, list[list[int]]] = {}
    layer_summaries: list[dict[str, Any]] = []
    for idx_l, lid in enumerate(lids):
        rg = rates_grid[idx_l]
        layers_doc[str(lid)] = rg.tolist()
        fentry = fisher_by_lid.get(lid)
        kl_r25_val = (
            float(fentry["kl_routed_r25"])
            if (fentry is not None and "kl_routed_r25" in fentry)
            else (float(fentry["kl_antithetic"]) if (fentry is not None and "kl_antithetic" in fentry) else None)
        )
        layer_summaries.append(
            {
                "layer": lid,
                "payload_bpw": round(float(bpw_lut[rg].mean()), 6),
                "effective_bpw": round(float(bpw_lut[rg].mean()) + eff_s0_bpw, 6),
                "gate_bpw": round(float(bpw_lut[rg[:, 0]].mean()), 6),
                "up_bpw": round(float(bpw_lut[rg[:, 1]].mean()), 6),
                "down_bpw": round(float(bpw_lut[rg[:, 2]].mean()), 6),
                "kl_routed_r25": kl_r25_val,
                "kl_antithetic": kl_r25_val,
                "fisher_gain": float(fentry["fisher_gain"]) if fentry is not None else 1.0,
                "jackknife_se_log_fg": fentry.get("jackknife_se_log_fisher_gain") if fentry is not None else None,
                "counts": {r.name: int((rg == r.rate_id).sum()) for r in RATE_MENU},
            }
        )

    doc: dict[str, Any] = {
        "schema": "trellismx.v2.allocation-3matrix.v3",
        "codec": CODEC_LABEL,
        "bit_mode": bit_mode,
        "solver": "global-cross-layer-lagrangian-dp",
        "layer_fisher_kld_used": bool(layer_fisher_kld_used),
        "winsor_mult": float(winsor_mult),
        "predicted_uniform_r25_kld_nats": (
            round(predicted_uniform_r25_kld_nats, 6) if predicted_uniform_r25_kld_nats is not None else None
        ),
        "predicted_total_kld_nats": round(predicted_total_kld_nats, 6) if predicted_total_kld_nats is not None else None,
        "target_bpw": float(target_bpw),
        "s0_overhead_bpw": round(eff_s0_bpw, 6),
        "exact_geometry_s0_bpw": round(exact_s0_bpw, 6),
        "target_payload_bpw": round(target_payload_bpw, 6),
        "achieved_payload_bpw": round(achieved_payload_bpw, 6),
        "achieved_bpw": round(achieved_effective_bpw, 6),
        "lagrange_multiplier": lam,
        "kappa": float(kappa),
        "max_r40_fraction": float(max_r40_fraction),
        "n_bootstraps": int(n_bootstraps),
        "bootstrap_agreement_mean": round(mean_exact, 6),
        "bootstrap_agreement_min": round(min_exact, 6),
        "bootstrap_within1_agreement_mean": round(mean_within1, 6),
        "bootstrap_gate_90pct_passed": bool(mean_within1 >= 0.90),
        "rate_counts": rate_counts,
        "per_matrix_mean_bpw": per_matrix_mean_bpw,
        "layer_summary": layer_summaries,
        "layers": layers_doc,
    }
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    doc["sha256"] = hashlib.sha256(canonical).hexdigest()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp_p, out_path)
    return doc


# ---------------------------------------------------------------------------
# Parallel Coupled W2 with Globally Shuffled Domain-Stratified 85/15 Guard
# ---------------------------------------------------------------------------

def _stratified_85_15_split(domains: Sequence[str], seed: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(domains)
    if n < 8:
        idx = np.arange(n, dtype=np.int64)
        cut = max(1, int(round(0.85 * n)))
        return idx[:cut], idx[cut:] if cut < n else idx[-1:]

    rng = np.random.default_rng(seed)
    by_dom: dict[str, list[int]] = {}
    for i, d in enumerate(domains):
        by_dom.setdefault(d, []).append(i)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for dom in sorted(by_dom):
        arr = np.array(by_dom[dom], dtype=np.int64)
        rng.shuffle(arr)
        n_val = max(1, int(round(0.15 * len(arr)))) if len(arr) >= 2 else 0
        if n_val > 0:
            val_idx.extend(arr[:n_val].tolist())
            train_idx.extend(arr[n_val:].tolist())
        else:
            train_idx.extend(arr.tolist())

    if not val_idx:
        val_idx.append(train_idx.pop())
    train_arr = np.array(train_idx, dtype=np.int64)
    val_arr = np.array(val_idx, dtype=np.int64)
    rng.shuffle(train_arr)
    rng.shuffle(val_arr)
    return train_arr, val_arr


@torch.no_grad()
def _solve_coupled_w2_target(
    w1_ref: torch.Tensor,
    w3_ref: torch.Tensor,
    w2_ref: torch.Tensor,
    w1_hat: torch.Tensor,
    w3_hat: torch.Tensor,
    x0: torch.Tensor,
    domains: Sequence[str],
    *,
    h_down_full: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    ridge_frac: float = 0.02,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = w2_ref.device
    x = x0.to(device=dev, dtype=torch.float32)
    tr_idx, va_idx = _stratified_85_15_split(domains, seed=seed)
    tr_t = torch.tensor(tr_idx, dtype=torch.long, device=dev)
    va_t = torch.tensor(va_idx, dtype=torch.long, device=dev)

    a_ref = apply_swiglu_cap(F.linear(x, w1_ref), F.linear(x, w3_ref), swiglu_limit=swiglu_limit)
    a_q = apply_swiglu_cap(F.linear(x, w1_hat), F.linear(x, w3_hat), swiglu_limit=swiglu_limit)
    y_ref = F.linear(a_ref, w2_ref)

    a_tr = a_q[tr_t]
    y_tr = y_ref[tr_t]
    n_tr = int(a_tr.shape[0])
    i_loc = int(w2_ref.shape[1])
    inv_n = 1.0 / float(max(1, n_tr))
    ata_mean = (a_tr.t() @ a_tr) * inv_n
    r_tr = y_tr - F.linear(a_tr, w2_ref)
    rhs_res = (a_tr.t() @ r_tr) * inv_n

    # Residual-regularized full-rank blend toward w2_ref; same metric h_blend feeds GPTQ encode.
    if h_down_full is not None:
        h_df = h_down_full.to(device=dev, dtype=torch.float32)
        h_df = 0.5 * (h_df + h_df.t())
        tr_ata = float(ata_mean.diagonal().sum().clamp_min(1e-12).item())
        tr_full = float(h_df.diagonal().sum().clamp_min(1e-12).item())
        c_scale = tr_full / tr_ata
        alpha = min(0.5, float(n_tr) / max(1.0, 2.0 * float(i_loc)))
        h_blend = (alpha * c_scale * ata_mean + (1.0 - alpha) * h_df).contiguous()
        rhs = alpha * c_scale * rhs_res
    else:
        h_blend = ata_mean.contiguous()
        rhs = rhs_res

    diag_mean = float(h_blend.diagonal().mean().clamp_min(1e-8).item())
    reg = torch.eye(i_loc, device=dev, dtype=torch.float32) * (float(ridge_frac) * diag_mean)
    dw2_t = torch.linalg.solve(h_blend + reg, rhs)
    w2_cpl = (w2_ref + dw2_t.t()).contiguous()
    return w2_cpl, h_blend, a_q[va_t], y_ref[va_t]


class _ExpertReservoir:
    """Deterministic reservoir sampler capping per-expert coupled W2 snapshots to `max_tokens`."""

    def __init__(self, max_tokens: int, hidden_size: int, seed: int) -> None:
        self.cap = max(1, int(max_tokens))
        self.buf_x0 = torch.empty((self.cap, hidden_size), dtype=torch.float16)
        self.buf_doms: list[str] = [""] * self.cap
        self.seen = 0
        self.rng = np.random.default_rng(seed)

    def add_batch(self, x_cpu_fp16: torch.Tensor, domains: Sequence[str]) -> None:
        m = int(x_cpu_fp16.shape[0])
        if m == 0:
            return
        if self.seen < self.cap:
            take = min(m, self.cap - self.seen)
            self.buf_x0[self.seen : self.seen + take] = x_cpu_fp16[:take]
            for j in range(take):
                self.buf_doms[self.seen + j] = domains[j]
            self.seen += take
            if take == m:
                return
            x_rem = x_cpu_fp16[take:]
            d_rem = domains[take:]
        else:
            x_rem = x_cpu_fp16
            d_rem = domains

        rem = int(x_rem.shape[0])
        # Vectorized Algorithm R slot draws across remaining items in this batch.
        highs = np.arange(self.seen + 1, self.seen + rem + 1, dtype=np.int64)
        draws = (self.rng.random(rem) * highs).astype(np.int64)
        self.seen += rem
        hits = np.nonzero(draws < self.cap)[0]
        for idx in hits:
            slot = int(draws[idx])
            self.buf_x0[slot] = x_rem[int(idx)]
            self.buf_doms[slot] = d_rem[int(idx)]

    def to_snap(self) -> dict[str, Any] | None:
        n = min(self.seen, self.cap)
        if n == 0:
            return None
        return {"x0": self.buf_x0[:n].clone(), "domains": list(self.buf_doms[:n])}


# ---------------------------------------------------------------------------
# Stage 2: EP=8 Streaming Encoding + v3 Checkpoint Writer + Resume
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_tensors_sha256(tensors: Mapping[str, torch.Tensor], metadata: Mapping[str, str]) -> str:
    """Deterministic SHA-256 over sorted tensor payloads and metadata (immune to safetensors HashMap order)."""
    h = hashlib.sha256()
    for k in sorted(metadata):
        h.update(f"M:{k}={metadata[k]}\n".encode("utf-8"))
    for k in sorted(tensors):
        t = tensors[k].detach().cpu().contiguous()
        h.update(f"T:{k}:{tuple(t.shape)}:{t.dtype}\n".encode("utf-8"))
        raw_u8 = t.view(torch.uint8).reshape(-1).numpy().tobytes()
        h.update(raw_u8)
    return h.hexdigest()


def _verify_layer_receipt(out_dir: Path, layer_id: int) -> dict[str, Any] | None:
    receipt_path = out_dir / "receipts" / f"layer-{layer_id:03d}.done.json"
    if not receipt_path.exists():
        return None
    try:
        rec = json.loads(receipt_path.read_text())
        for rinfo in rec.get("ranks", []):
            p = out_dir / rinfo["path"]
            if not p.exists():
                return None
            if _sha256_file(p) != rinfo["sha256"]:
                return None
        return rec
    except Exception:
        return None


def _encode_single_expert_tp(
    layer_id: int,
    tp_rank: int,
    expert_id: int,
    w1: torch.Tensor,  # [I_local, H]
    w3: torch.Tensor,  # [I_local, H]
    w2: torch.Tensor,  # [H, I_local]
    rates_e: tuple[int, int, int],
    suh: torch.Tensor,  # [H]
    d_svh: torch.Tensor,  # [H]
    h_in: torch.Tensor | None,
    h_down: torch.Tensor | None,
    coupled_snap: dict[str, Any] | None,
    *,
    swiglu_limit: float,
    bit_mode: Literal["monokor", "direct"],
    arithmetic: Literal["half2", "fp32"],
    beam_width: int | None,
    coupled_margin: float = 0.98,
    min_coupled_val: int = 4,
) -> dict[str, Any]:
    """Encode one TP-sliced expert with exact non-commuting rotation order + CurveTQ + LLVQ + Coupled W2."""
    dev = w1.device
    w1_f = w1.to(torch.float32)
    w3_f = w3.to(torch.float32)
    w2_f = w2.to(torch.float32)
    inter_local, _ = w1_f.shape
    base_seed = 0x70000000 + layer_id * 100000 + tp_rank * 50000 + expert_id * 17
    d_suh = rademacher_vector(inter_local, base_seed + 3, dev)
    h_inter_blk = select_inter_hadamard_block(inter_local)

    r_gate = RATE_BY_ID[int(rates_e[0])]
    r_up = RATE_BY_ID[int(rates_e[1])]
    r_down = RATE_BY_ID[int(rates_e[2])]

    # 1. FC1 (`gate`, `up`): H512 + suh on K input ONLY (precompute Block-64 GPTQ factors ONCE for both gate & up).
    h_in_rot = rotate_hessian_col(h_in, suh, 512)
    in_gptq_factors = compute_block_gptq_factors(h_in_rot, block_k=TILE_K, damp_frac=0.05) if h_in_rot is not None else None
    w1_rot = rotate_fc1_w13(w1_f, suh, h_hidden=512)
    p1, s0_1, w1_hat_rot = encode_matrix_curvetq_llvq(
        w1_rot,
        r_gate,
        hessian_rot=h_in_rot,
        gptq_factors=in_gptq_factors,
        damp_frac=0.05,
        bit_mode=bit_mode,
        arithmetic=arithmetic,
        beam_width=beam_width,
        spherical_retraction=False,
    )
    w1_hat = unrotate_fc1_w13(w1_hat_rot, suh, h_hidden=512)

    w3_rot = rotate_fc1_w13(w3_f, suh, h_hidden=512)
    p3, s0_3, w3_hat_rot = encode_matrix_curvetq_llvq(
        w3_rot,
        r_up,
        hessian_rot=h_in_rot,
        gptq_factors=in_gptq_factors,
        damp_frac=0.05,
        bit_mode=bit_mode,
        arithmetic=arithmetic,
        beam_width=beam_width,
        spherical_retraction=False,
    )
    w3_hat = unrotate_fc1_w13(w3_hat_rot, suh, h_hidden=512)

    # 2. FC2 (`down`): H128/H64 + d_suh on K input, down_svh BEFORE H512 on N output (matches SM120 PostFFN).
    h_down_rot = rotate_hessian_col(h_down, d_suh, h_inter_blk)
    w2_rot = rotate_fc2_w2(w2_f, d_suh, d_svh, h_hidden=512)
    p2_std, s0_2_std, w2_hat_rot_std = encode_matrix_curvetq_llvq(
        w2_rot,
        r_down,
        hessian_rot=h_down_rot,
        damp_frac=0.05,
        bit_mode=bit_mode,
        arithmetic=arithmetic,
        beam_width=beam_width,
        spherical_retraction=False,
    )
    w2_hat_std = unrotate_fc2_w2(w2_hat_rot_std, d_suh, d_svh, h_hidden=512)

    p2_win, s0_2_win, w2_hat_win = p2_std, s0_2_std, w2_hat_std
    coupled_accepted = False

    # 3. Parallel Coupled W2 with stratified 85/15 held-out margin guard (`nse_cpl < 0.98 * nse_std`).
    if coupled_snap is not None and len(coupled_snap.get("domains", ())) >= max(8, min_coupled_val * 2):
        w2_cpl_target, h_down_cpl, a_q_val, y_ref_val = _solve_coupled_w2_target(
            w1_f,
            w3_f,
            w2_f,
            w1_hat,
            w3_hat,
            coupled_snap["x0"],
            coupled_snap["domains"],
            h_down_full=h_down,
            swiglu_limit=swiglu_limit,
            seed=base_seed + 99,
        )
        if a_q_val.shape[0] >= min_coupled_val:
            h_down_cpl_rot = rotate_hessian_col(h_down_cpl, d_suh, h_inter_blk)
            w2_cpl_rot = rotate_fc2_w2(w2_cpl_target, d_suh, d_svh, h_hidden=512)
            p2_cpl, s0_2_cpl, w2_hat_rot_cpl = encode_matrix_curvetq_llvq(
                w2_cpl_rot,
                r_down,
                hessian_rot=h_down_cpl_rot,
                damp_frac=0.05,
                bit_mode=bit_mode,
                arithmetic=arithmetic,
                beam_width=beam_width,
                spherical_retraction=False,
            )
            w2_hat_cpl = unrotate_fc2_w2(w2_hat_rot_cpl, d_suh, d_svh, h_hidden=512)

            y_std_val = F.linear(a_q_val, w2_hat_std)
            y_cpl_val = F.linear(a_q_val, w2_hat_cpl)
            denom = float(y_ref_val.square().mean().clamp_min(1e-12).item())
            nse_std = float((y_std_val - y_ref_val).square().mean().item()) / denom
            nse_cpl = float((y_cpl_val - y_ref_val).square().mean().item()) / denom
            if nse_cpl < coupled_margin * nse_std:
                p2_win, s0_2_win, w2_hat_win = p2_cpl, s0_2_cpl, w2_hat_cpl
                coupled_accepted = True

    def _sqnr(ref: torch.Tensor, hat: torch.Tensor) -> float:
        sig = float(ref.square().mean().clamp_min(1e-12).item())
        err = float((ref - hat).square().mean().clamp_min(1e-12).item())
        return 10.0 * math.log10(sig / err)

    def _h_sqnr(ref: torch.Tensor, hat: torch.Tensor, h_mat: torch.Tensor | None) -> float:
        if h_mat is None:
            return _sqnr(ref, hat)
        hm = h_mat.to(device=ref.device, dtype=torch.float32)
        hm = 0.5 * (hm + hm.t())
        diff = ref - hat
        sig = float(((ref @ hm) * ref).sum().clamp_min(1e-12).item())
        err = float(((diff @ hm) * diff).sum().clamp_min(1e-12).item())
        return 10.0 * math.log10(sig / err)

    return {
        "expert_id": expert_id,
        "rates": rates_e,
        "gate_trellis": p1.cpu(),
        "gate_s0": s0_1.cpu(),
        "up_trellis": p3.cpu(),
        "up_s0": s0_3.cpu(),
        "down_trellis": p2_win.cpu(),
        "down_s0": s0_2_win.cpu(),
        "down_in_signs": d_suh.to(torch.float16).cpu(),
        "sqnr_gate": _sqnr(w1_f, w1_hat),
        "sqnr_up": _sqnr(w3_f, w3_hat),
        "sqnr_down": _sqnr(w2_f, w2_hat_win),
        "h_sqnr_gate": _h_sqnr(w1_f, w1_hat, h_in),
        "h_sqnr_up": _h_sqnr(w3_f, w3_hat, h_in),
        "h_sqnr_down": _h_sqnr(w2_f, w2_hat_win, h_down),
        "coupled_accepted": coupled_accepted,
    }


def _pack_layer_rank_safetensors(
    out_dir: Path,
    *,
    layer_id: int,
    tp_rank: int,
    tp_size: int,
    hidden_size: int,
    inter_local: int,
    n_experts: int,
    rates_layer: list[list[int]],
    suh: torch.Tensor,
    d_svh: torch.Tensor,
    encoded_experts: list[dict[str, Any]],
    dense_s0_results: Mapping[str, Any],
    sidecar_u_tp: torch.Tensor,
    sidecar_v_tp: torch.Tensor,
    lock: NPK2LockSpec,
    s0_overhead_bpw: float,
) -> dict[str, Any]:
    """Assemble and atomically write one `v3` `procedural-npk2` (`trle-v1`) TP-rank safetensors file."""
    encoded_by_e = {rec["expert_id"]: rec for rec in encoded_experts}
    rates_u8 = torch.tensor(rates_layer, dtype=torch.uint8)

    tensors: dict[str, torch.Tensor] = {
        "expert_rates_u8": rates_u8.contiguous(),
        "gate_up_suh_fp16": suh.to(torch.float16).cpu().contiguous(),
        "down_svh_fp16": d_svh.to(torch.float16).cpu().contiguous(),
        "down_in_signs_fp16": torch.stack(
            [encoded_by_e[e]["down_in_signs"] for e in range(n_experts)], dim=0
        ).contiguous(),
        "moe_sidecar.u_bf16": sidecar_u_tp.to(torch.bfloat16).cpu().contiguous(),
        "moe_sidecar.v_bf16": sidecar_v_tp.to(torch.bfloat16).cpu().contiguous(),
    }

    trellis_bytes_total = 0
    for proj_idx, proj in enumerate(CANONICAL_EXPERT_PROJS):
        for rate in RATE_MENU:
            eids = [e for e in range(n_experts) if int(rates_layer[e][proj_idx]) == rate.rate_id]
            if not eids:
                continue
            prefix = f"{rate.name}.{proj}"
            trellis_bank = torch.stack([encoded_by_e[e][f"{proj}_trellis"] for e in eids], dim=0).contiguous()
            s0_bank = torch.stack([encoded_by_e[e][f"{proj}_s0"] for e in eids], dim=0).contiguous()
            tensors[f"{prefix}.expert_ids"] = torch.tensor(eids, dtype=torch.int32)
            tensors[f"{prefix}.trellis"] = trellis_bank
            tensors[f"{prefix}.s0_fp16"] = s0_bank
            trellis_bytes_total += int(trellis_bank.numel() * trellis_bank.element_size())

    for dname, dres in sorted(dense_s0_results.items()):
        tensors[f"dense.{dname}.s0_dense_fp16"] = dres.s0_dense_fp16.cpu().contiguous()

    bpw_lut = [r.bpw for r in RATE_MENU]
    payload_layer_bpw = sum(bpw_lut[int(rates_layer[e][m])] for e in range(n_experts) for m in range(3)) / float(
        n_experts * 3
    )
    achieved_layer_bpw = payload_layer_bpw + float(s0_overhead_bpw)

    gains_map = {r.name: r.gain(lock.bit_mode) for r in RATE_MENU}
    meta = {
        "schema": SCHEMA_VERSION,
        "schema_version": SCHEMA_VERSION,
        "display_name": DISPLAY_NAME,
        "codec": CODEC_LABEL,
        "codec_name": CODEC_LABEL,
        "variant": lock.variant,
        "codec_variant": lock.variant,
        "bit_mode": lock.bit_mode,
        "bit_mode_int": str(lock.bit_mode_int),
        "m_const": f"0x{lock.m_const:08X}",
        "c_const": f"0x{lock.c_const:08X}",
        "layout_version": lock.layout_version,
        "lock_sha256": lock.lock_sha256,
        "tile_shape": f"{TILE_ROWS}x{TILE_K}",
        "s0_dtype": npk2_spec.S0_DTYPE,
        "gain_absorbed_in_s0": "true",
        "gain_law": "absorbed-in-s0-fp16",
        "gains_info_json": json.dumps(gains_map, sort_keys=True, separators=(",", ":")),
        "layer": str(layer_id),
        "rank": str(tp_rank),
        "world_size": str(tp_size),
        "hidden": str(hidden_size),
        "intermediate_per_rank": str(inter_local),
        "hadamard_inter": str(select_inter_hadamard_block(inter_local)),
        "n_experts": str(n_experts),
        "payload_bpw": f"{payload_layer_bpw:.6f}",
        "s0_overhead_bpw": f"{s0_overhead_bpw:.6f}",
        "achieved_bpw": f"{achieved_layer_bpw:.6f}",
        "activation": "silu-cap10",
        "boundary": "h512-fc1-in-hinter-fc2-in-h512-fc2-out-v3",
        "scale_storage": "s0-fp16-epilogue",
    }
    npk2_spec.validate_checkpoint_codec_metadata(meta)

    rel_path = Path("trellismx_v2") / f"tp{tp_size}" / f"layer-{layer_id:03d}-rank-{tp_rank}.safetensors"
    out_path = out_dir / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content_sha = _canonical_tensors_sha256(tensors, meta)
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp_path), metadata=meta)
    os.replace(tmp_path, out_path)

    return {
        "rank": tp_rank,
        "path": str(rel_path),
        "bytes": int(out_path.stat().st_size),
        "trellis_bytes": trellis_bytes_total,
        "sha256": _sha256_file(out_path),
        "content_sha256": content_sha,
    }


def _write_layer_receipt(out_dir: Path, layer_id: int, info: dict[str, Any]) -> None:
    receipt_dir = out_dir / "receipts"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    rec_path = receipt_dir / f"layer-{layer_id:03d}.done.json"
    tmp_rec = rec_path.with_suffix(".json.tmp")
    tmp_rec.write_text(json.dumps(info, indent=2) + "\n")
    os.replace(tmp_rec, rec_path)


@torch.no_grad()
def encode_layer_v3(
    loader: DS41ShardLoader,
    out_dir: Path,
    *,
    layer_id: int,
    rates_layer: list[list[int]],
    stage0_cal_path: Path | None,
    lock: NPK2LockSpec,
    device: torch.device,
    tp_size: int = 2,
    sidecar_rank: int = 64,
    s0_overhead_bpw: float | None = None,
    arithmetic: Literal["half2", "fp32"] = "half2",
    beam_width: int | None = None,
    expert_shard_group: dist.ProcessGroup | None = None,
) -> dict[str, Any]:
    """Encode all routed experts, dense s0_dense scales, and Rank-64 BF16 sidecar for one layer (saved-Hessian path)."""
    t0 = time.time()
    schema = loader.schema
    n_experts = schema.num_experts
    hidden = schema.hidden_size
    inter_full = schema.moe_intermediate_size
    if inter_full % tp_size != 0:
        raise ValueError(f"moe_intermediate_size={inter_full} not divisible by tp_size={tp_size}")
    inter_local = inter_full // tp_size
    eff_s0_bpw = (
        compute_exact_s0_overhead_bpw(hidden, inter_full, tp_size=tp_size)
        if s0_overhead_bpw is None
        else float(s0_overhead_bpw)
    )

    eg_rank = dist.get_rank(expert_shard_group) if expert_shard_group is not None else 0
    eg_world = dist.get_world_size(expert_shard_group) if expert_shard_group is not None else 1

    cal_doc = None
    if stage0_cal_path is not None and stage0_cal_path.exists():
        cal_doc = torch.load(stage0_cal_path, map_location="cpu", weights_only=False)

    my_eids = [e for e in range(n_experts) if e % eg_world == eg_rank]
    suh = rademacher_vector(hidden, 0x51A00001 + layer_id * 97, device)
    d_svh = rademacher_vector(hidden, 0x51A00002 + layer_id * 97, device)

    dense_s0_results = {}
    if eg_rank == 0:
        dense_recs = loader.load_layer_dense_matrices(layer_id, device=device, out_dtype=torch.float32)
        dense_weights = {k: v.weight_f32 for k, v in dense_recs.items()}
        h_diags = None
        if cal_doc is not None and "H_dense_diag" in cal_doc:
            hd = cal_doc["H_dense_diag"]
            h_diags = {k: hd for k, w in dense_weights.items() if w.shape[1] == hd.shape[0]}
        dense_s0_results = compute_layer_dense_scales(dense_weights, hessian_diags=h_diags, mxfp8_mode="1x32")

    eff_sidecar_rank = min(int(sidecar_rank), hidden)
    if eff_sidecar_rank % tp_size != 0:
        eff_sidecar_rank = (eff_sidecar_rank // tp_size) * tp_size
    sidecar = None
    if eg_rank == 0:
        cal_x = cal_doc.get("sidecar_x") if cal_doc is not None else None
        cal_y_ref = cal_doc.get("sidecar_y_ref") if cal_doc is not None else None
        sidecar = init_moe_residual_sidecar(
            hidden,
            layer_id=layer_id,
            rank=eff_sidecar_rank,
            calib_inputs=cal_x,
            calib_residuals=cal_y_ref,
            device=device,
        )

    rank_stats: list[dict[str, Any]] = []
    sqnr_g_sum, sqnr_u_sum, sqnr_d_sum = 0.0, 0.0, 0.0
    h_sqnr_g_sum, h_sqnr_u_sum, h_sqnr_d_sum = 0.0, 0.0, 0.0
    coupled_acc_total = 0

    for tp_rank in range(tp_size):
        sl_lo = tp_rank * inter_local
        sl_hi = sl_lo + inter_local
        experts_tp = loader.load_layer_routed_experts(
            layer_id,
            expert_ids=my_eids,
            device=device,
            out_dtype=torch.float32,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

        local_encoded: list[dict[str, Any]] = []
        for e in my_eids:
            h_in_e = cal_doc["H_in"][e] if (cal_doc is not None and "H_in" in cal_doc) else None
            h_down_e = (
                cal_doc["H_down"][e][sl_lo:sl_hi, sl_lo:sl_hi]
                if (cal_doc is not None and "H_down" in cal_doc)
                else None
            )
            csnap = cal_doc["coupled_snaps"].get(e) if (cal_doc is not None and "coupled_snaps" in cal_doc) else None
            rec = _encode_single_expert_tp(
                layer_id,
                tp_rank,
                e,
                experts_tp[e]["gate"],
                experts_tp[e]["up"],
                experts_tp[e]["down"],
                (int(rates_layer[e][0]), int(rates_layer[e][1]), int(rates_layer[e][2])),
                suh,
                d_svh,
                h_in_e,
                h_down_e,
                csnap,
                swiglu_limit=schema.swiglu_limit,
                bit_mode=lock.bit_mode,
                arithmetic=arithmetic,
                beam_width=beam_width,
            )
            local_encoded.append(rec)

        if expert_shard_group is not None and eg_world > 1:
            gathered: list[list[dict[str, Any]] | None] = [None] * eg_world
            dist.all_gather_object(gathered, local_encoded, group=expert_shard_group)
            all_encoded = [item for sub in gathered if sub is not None for item in sub]
        else:
            all_encoded = local_encoded

        if eg_rank == 0:
            assert sidecar is not None
            u_tp, v_tp = sidecar.shard_tp(tp_rank, tp_size)
            rstat = _pack_layer_rank_safetensors(
                out_dir,
                layer_id=layer_id,
                tp_rank=tp_rank,
                tp_size=tp_size,
                hidden_size=hidden,
                inter_local=inter_local,
                n_experts=n_experts,
                rates_layer=rates_layer,
                suh=suh,
                d_svh=d_svh,
                encoded_experts=all_encoded,
                dense_s0_results=dense_s0_results,
                sidecar_u_tp=u_tp,
                sidecar_v_tp=v_tp,
                lock=lock,
                s0_overhead_bpw=eff_s0_bpw,
            )
            rank_stats.append(rstat)
            sqnr_g_sum += sum(x["sqnr_gate"] for x in all_encoded)
            sqnr_u_sum += sum(x["sqnr_up"] for x in all_encoded)
            sqnr_d_sum += sum(x["sqnr_down"] for x in all_encoded)
            h_sqnr_g_sum += sum(x["h_sqnr_gate"] for x in all_encoded)
            h_sqnr_u_sum += sum(x["h_sqnr_up"] for x in all_encoded)
            h_sqnr_d_sum += sum(x["h_sqnr_down"] for x in all_encoded)
            coupled_acc_total += sum(1 for x in all_encoded if x["coupled_accepted"])

    denom = float(max(1, n_experts * tp_size))
    bpw_lut = [r.bpw for r in RATE_MENU]
    payload_layer_bpw = sum(bpw_lut[int(rates_layer[e][m])] for e in range(n_experts) for m in range(3)) / float(
        n_experts * 3
    )

    info = {
        "layer": layer_id,
        "payload_bpw": round(payload_layer_bpw, 6),
        "s0_overhead_bpw": round(eff_s0_bpw, 6),
        "achieved_bpw": round(payload_layer_bpw + eff_s0_bpw, 6),
        "mean_sqnr_gate_db": round(sqnr_g_sum / denom, 3),
        "mean_sqnr_up_db": round(sqnr_u_sum / denom, 3),
        "mean_sqnr_down_db": round(sqnr_d_sum / denom, 3),
        "mean_h_sqnr_gate_db": round(h_sqnr_g_sum / denom, 3),
        "mean_h_sqnr_up_db": round(h_sqnr_u_sum / denom, 3),
        "mean_h_sqnr_down_db": round(h_sqnr_d_sum / denom, 3),
        "coupled_w2_accepted_frac": round(coupled_acc_total / denom, 4),
        "elapsed_s": round(time.time() - t0, 2),
        "ranks": rank_stats,
    }
    if eg_rank == 0:
        _write_layer_receipt(out_dir, layer_id, info)
    return info


@torch.no_grad()
def _stage2_encode_streaming_ep(
    loader: DS41ShardLoader,
    alloc_doc: dict[str, Any],
    out_dir: Path,
    *,
    calib_inputs: torch.Tensor,
    calib_domains: Sequence[str] | None,
    stage0_dir: Path | None,
    layer_ids: Sequence[int],
    lock: NPK2LockSpec,
    device: torch.device,
    tp_size: int,
    sidecar_rank: int,
    s0_overhead_bpw: float,
    arithmetic: Literal["half2", "fp32"],
    beam_width: int | None,
    chunk_windows: int,
    max_coupled_tokens: int,
    resume: bool,
    seed: int = 20261223,
) -> list[dict[str, Any]]:
    """EP=8 layer-by-layer streaming Stage 2: computes local Hessians in memory (< 16 GiB/GPU) and encodes immediately."""
    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    ep_pg = dist.group.WORLD if (is_dist and world_size > 1) else None

    schema = loader.schema
    n_experts = schema.num_experts
    h_dim = schema.hidden_size
    inter_full = schema.moe_intermediate_size
    if inter_full % tp_size != 0:
        raise ValueError(f"moe_intermediate_size={inter_full} not divisible by tp_size={tp_size}")
    inter_local = inter_full // tp_size

    lids = [int(l) for l in layer_ids]
    norm_in, is_ids, n_win, seq_len, tok_domains, _ = _normalize_calib_inputs(calib_inputs, calib_domains, h_dim, 5)
    n_tok = n_win * seq_len
    c_win = max(1, min(int(chunk_windows), n_win))
    n_chunks = (n_win + c_win - 1) // c_win
    my_eids = [e for e in range(n_experts) if e % world_size == rank]
    n_loc = len(my_eids)
    dense_dt = torch.bfloat16 if (device.type == "cuda" or n_experts >= 32) else torch.float32

    engram_layout = EngramLayout.from_schema(schema) if (schema.has_full_ds41_arch and is_ids) else None
    engram_hasher = DS41NgramHasher(loader.ckpt_dir, schema, engram_layout) if engram_layout is not None else None

    # Check if every requested layer already has a verified receipt on resume.
    all_infos: list[dict[str, Any]] = []
    verified_map: dict[int, dict[str, Any]] = {}
    if rank == 0 and resume:
        for lid in lids:
            rec = _verify_layer_receipt(out_dir, lid)
            if rec is not None:
                verified_map[lid] = rec
    all_done_box = [len(verified_map) == len(lids)]
    if is_dist:
        dist.broadcast_object_list(all_done_box, src=0)
    if all_done_box[0]:
        return [verified_map[lid] for lid in sorted(verified_map)] if rank == 0 else []

    shared_states_cpu: list[SharedAttnState] = [SharedAttnState() for _ in range(n_chunks)]

    with _SharedHiddenStream(
        out_dir=out_dir,
        n_win=n_win,
        seq_len=seq_len,
        hidden_size=h_dim,
        hc_mult=schema.hc_mult,
        full_arch=schema.has_full_ds41_arch,
        tag="stage2",
        is_dist=is_dist,
        rank=rank,
    ) as stream:
        stream.init_from_inputs(norm_in, loader, is_token_ids=is_ids, chunk_windows=c_win)
        assert stream.h_tensor is not None

        for idx_l, lid in enumerate(lids):
            t_l0 = time.time()
            ctrl = [
                bool(resume and lid in verified_map),
                bool(any((not resume) or (fl not in verified_map) for fl in lids[idx_l + 1 :])),
            ]
            if is_dist:
                dist.broadcast_object_list(ctrl, src=0)
            is_done, any_future_todo = ctrl

            if is_done and not any_future_todo:
                if rank == 0:
                    all_infos.append(verified_map[lid])
                continue

            dense_w = loader.load_layer_full_dense(lid, device=device, out_dtype=dense_dt)
            local_experts, experts_packed = _load_local_experts_for_ep(
                loader, lid, my_eids, device, world_size=world_size
            )

            # Fast forward-only advance when resuming a verified layer whose output feeds later layers.
            if is_done:
                for c_idx in range(n_chunks):
                    w0 = c_idx * c_win
                    w1 = min(n_win, w0 + c_win)
                    h_c = stream.h_tensor[w0:w1].to(device=device, dtype=dense_dt)
                    pm_c = stream.pm_tensor[w0:w1].to(device=device) if stream.pm_tensor is not None else None
                    eng_h_layer = None
                    if engram_hasher is not None and lid in engram_hasher.layout.layer_ids:
                        l_idx = engram_hasher.layout.layer_ids.index(lid)
                        eng_h_layer = engram_hasher.compute_hashes(norm_in[w0:w1])[:, :, l_idx, :]
                    st_dev = shared_states_cpu[c_idx].to(device)
                    ctx = run_ds41_layer_pre_ffn(
                        h_c,
                        pm_c,
                        lid,
                        dense_w,
                        st_dev,
                        schema,
                        loader=loader,
                        engram_hash_ids_layer=eng_h_layer,
                        ep_group=ep_pg,
                    )
                    shared_states_cpu[c_idx] = st_dev.to("cpu")

                    x_flat = ctx.x_ffn.reshape(-1, h_dim)
                    r_w, r_i = compute_ds41_router(
                        x_flat.float(), dense_w["router.weight"], dense_w.get("router.bias"),
                        top_k=schema.top_k, route_scale=schema.route_scale, scoring_func=schema.scoring_func,
                    )
                    y_f32 = torch.zeros((x_flat.shape[0], h_dim), dtype=torch.float32, device=device)
                    cnts = torch.bincount(r_i.reshape(-1), minlength=n_experts).tolist()
                    for e in my_eids:
                        if cnts[e] == 0:
                            continue
                        t_pos, k_pos = torch.where(r_i == e)
                        em = dequantize_packed_expert(local_experts[e], out_dtype=dense_dt) if experts_packed else local_experts[e]
                        xe = x_flat[t_pos].to(em["gate"].dtype)
                        a = apply_swiglu_cap(F.linear(xe, em["gate"]), F.linear(xe, em["up"]), swiglu_limit=schema.swiglu_limit)
                        y_f32.index_add_(0, t_pos, F.linear((a * r_w[t_pos, k_pos].unsqueeze(-1)).to(em["down"].dtype), em["down"]).float())
                    if ep_pg is not None:
                        dist.all_reduce(y_f32, op=dist.ReduceOp.SUM, group=ep_pg)
                    if all(k in dense_w for k in ("ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2")):
                        sw1, sw3, sw2 = dense_w["ffn.shared_experts.w1"], dense_w["ffn.shared_experts.w3"], dense_w["ffn.shared_experts.w2"]
                        sa = apply_swiglu_cap(F.linear(x_flat.to(sw1.dtype), sw1), F.linear(x_flat.to(sw3.dtype), sw3), swiglu_limit=schema.swiglu_limit)
                        y_f32.add_(F.linear(sa.to(sw2.dtype), sw2).float())
                    h_next, pm_next = run_ds41_layer_post_ffn(
                        y_f32.to(dense_dt).reshape(w1 - w0, seq_len, h_dim), ctx, schema
                    )
                    if rank == 0:
                        stream.h_tensor[w0:w1] = h_next.to(device="cpu", dtype=torch.bfloat16)
                        if stream.pm_tensor is not None and pm_next is not None:
                            stream.pm_tensor[w0:w1] = pm_next.to(device="cpu", dtype=torch.float32)
                if rank == 0:
                    all_infos.append(verified_map[lid])
                del dense_w, local_experts
                if is_dist:
                    dist.barrier()
                continue

            # Load compact Stage 0 metadata + FP16 kl_weights (< 22 MiB).
            cal_p = (stage0_dir / f"cal_layer_{lid:03d}.pt") if stage0_dir is not None else None
            cal_doc = torch.load(cal_p, map_location="cpu", weights_only=False) if (cal_p is not None and cal_p.exists()) else None
            if cal_doc is not None and "kl_weights" in cal_doc:
                kl_weights_all = cal_doc["kl_weights"].to(torch.float32)
            else:
                kl_weights_all = torch.ones((n_tok,), dtype=torch.float32)

            # Place per-rank local Hessians directly on HBM3 when headroom allows, else host RAM.
            hess_bytes = n_loc * (h_dim * h_dim + inter_full * inter_full) * 4
            hess_dev = torch.device("cpu")
            if device.type == "cuda":
                free_vram, _ = torch.cuda.mem_get_info(device)
                if free_vram > max(hess_bytes * 2 + (8 << 30), 12 << 30):
                    hess_dev = device
            h_in_loc = torch.zeros((n_loc, h_dim, h_dim), dtype=torch.float32, device=hess_dev)
            h_down_loc = torch.zeros((n_loc, inter_full, inter_full), dtype=torch.float32, device=hess_dev)
            h_all = torch.zeros((h_dim, h_dim), dtype=torch.float32, device=device)
            comb_w_sum = torch.zeros((n_loc,), dtype=torch.float64)
            comb_w_sq_sum = torch.zeros((n_loc,), dtype=torch.float64)
            reservoirs = {
                e: _ExpertReservoir(max_coupled_tokens, h_dim, seed=seed + lid * 10007 + e * 31)
                for e in my_eids
            }

            # Single EP=8 pass over P_CAL microbatches: advance stream AND accumulate local Hessians + snaps.
            for c_idx in range(n_chunks):
                w0 = c_idx * c_win
                w1 = min(n_win, w0 + c_win)
                wc = w1 - w0
                t0_g = w0 * seq_len
                t1_g = w1 * seq_len

                h_c = stream.h_tensor[w0:w1].to(device=device, dtype=dense_dt)
                pm_c = stream.pm_tensor[w0:w1].to(device=device) if stream.pm_tensor is not None else None
                eng_h_layer = None
                if engram_hasher is not None and lid in engram_hasher.layout.layer_ids:
                    l_idx = engram_hasher.layout.layer_ids.index(lid)
                    eng_h_layer = engram_hasher.compute_hashes(norm_in[w0:w1])[:, :, l_idx, :]

                st_dev = shared_states_cpu[c_idx].to(device)
                ctx = run_ds41_layer_pre_ffn(
                    h_c,
                    pm_c,
                    lid,
                    dense_w,
                    st_dev,
                    schema,
                    loader=loader,
                    engram_hash_ids_layer=eng_h_layer,
                    ep_group=ep_pg,
                )
                shared_states_cpu[c_idx] = st_dev.to("cpu")

                x_flat = ctx.x_ffn.reshape(-1, h_dim)
                x_flat_f32 = x_flat.float()
                kl_c = kl_weights_all[t0_g:t1_g].to(device)
                xw_c = x_flat_f32 * kl_c.sqrt().unsqueeze(-1)
                h_all.add_(xw_c.t() @ xw_c)

                r_w, r_i = compute_ds41_router(
                    x_flat_f32, dense_w["router.weight"], dense_w.get("router.bias"),
                    top_k=schema.top_k, route_scale=schema.route_scale, scoring_func=schema.scoring_func,
                )
                y_f32 = torch.zeros((x_flat.shape[0], h_dim), dtype=torch.float32, device=device)
                cnts = torch.bincount(r_i.reshape(-1), minlength=n_experts).tolist()

                for loc_i, e in enumerate(my_eids):
                    if cnts[e] == 0:
                        continue
                    t_pos, k_pos = torch.where(r_i == e)
                    if t_pos.numel() == 0:
                        continue
                    em = dequantize_packed_expert(local_experts[e], out_dtype=dense_dt) if experts_packed else local_experts[e]
                    xe_dt = x_flat[t_pos].to(em["gate"].dtype)
                    xe_f = x_flat_f32[t_pos]
                    we = r_w[t_pos, k_pos]
                    ae = apply_swiglu_cap(F.linear(xe_dt, em["gate"]), F.linear(xe_dt, em["up"]), swiglu_limit=schema.swiglu_limit)
                    y_f32.index_add_(0, t_pos, F.linear((ae * we.unsqueeze(-1)).to(em["down"].dtype), em["down"]).float())

                    comb_w = (we.square() * kl_c[t_pos]).clamp_min(1e-12)
                    comb_w_sum[loc_i] += float(comb_w.double().sum().item())
                    comb_w_sq_sum[loc_i] += float(comb_w.double().square().sum().item())
                    sq_w = comb_w.sqrt().unsqueeze(-1)
                    xe_w = xe_f * sq_w
                    ae_w = ae * sq_w
                    h_in_c = xe_w.t() @ xe_w
                    h_dn_c = ae_w.t() @ ae_w
                    h_in_loc[loc_i].add_(h_in_c.to(hess_dev))
                    h_down_loc[loc_i].add_(h_dn_c.to(hess_dev))

                    t_glob = (t_pos.cpu() + t0_g).tolist()
                    reservoirs[e].add_batch(xe_f.to(torch.float16).cpu(), [tok_domains[idx] for idx in t_glob])

                if ep_pg is not None:
                    dist.all_reduce(y_f32, op=dist.ReduceOp.SUM, group=ep_pg)
                if all(k in dense_w for k in ("ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2")):
                    sw1, sw3, sw2 = dense_w["ffn.shared_experts.w1"], dense_w["ffn.shared_experts.w3"], dense_w["ffn.shared_experts.w2"]
                    sa = apply_swiglu_cap(F.linear(x_flat.to(sw1.dtype), sw1), F.linear(x_flat.to(sw3.dtype), sw3), swiglu_limit=schema.swiglu_limit)
                    y_f32.add_(F.linear(sa.to(sw2.dtype), sw2).float())

                h_next, pm_next = run_ds41_layer_post_ffn(
                    y_f32.to(dense_dt).reshape(wc, seq_len, h_dim), ctx, schema
                )
                if rank == 0:
                    stream.h_tensor[w0:w1] = h_next.to(device="cpu", dtype=torch.bfloat16)
                    if stream.pm_tensor is not None and pm_next is not None:
                        stream.pm_tensor[w0:w1] = pm_next.to(device="cpu", dtype=torch.float32)

            # Finalize local Hessians with exact ESS fallback ladder blend toward layer-pooled H_all.
            h_all_mean = (h_all / float(max(1, n_tok))).to(hess_dev)
            eye_inter = torch.eye(inter_full, dtype=torch.float32, device=hess_dev)
            for loc_i in range(n_loc):
                wsum = float(comb_w_sum[loc_i].item())
                if wsum <= 0.0:
                    h_in_loc[loc_i].copy_(h_all_mean)
                    h_down_loc[loc_i].copy_(eye_inter)
                else:
                    wsq = max(float(comb_w_sq_sum[loc_i].item()), 1e-18)
                    ess_e = (wsum * wsum) / wsq
                    blend_r = min(0.5, 0.5 * (ess_e / max(1.0, float(5 * h_dim)))) if ess_e < 5 * h_dim else 0.5
                    h_in_loc[loc_i].mul_(blend_r / wsum).add_(h_all_mean, alpha=(1.0 - blend_r))
                    h_down_loc[loc_i].mul_(1.0 / wsum)
            del h_all, h_all_mean, eye_inter

            # Dense s0_dense & Rank-64 BF16 sidecar on rank 0 (computed from dense_w already on GPU!).
            dense_s0_results = {}
            sidecar = None
            if rank == 0:
                dense_targets = {
                    k: dense_w[k].float()
                    for k in dense_w
                    if (k in loader.schema.dense_attn_map and k != "attn.indexer.wq_b")
                    or k.startswith("ffn.shared_experts.")
                }
                h_diags = None
                if cal_doc is not None and "H_dense_diag" in cal_doc:
                    hd = cal_doc["H_dense_diag"]
                    h_diags = {k: hd for k, w in dense_targets.items() if w.shape[1] == hd.shape[0]}
                dense_s0_results = compute_layer_dense_scales(dense_targets, hessian_diags=h_diags, mxfp8_mode="1x32")

                eff_sc_rank = min(int(sidecar_rank), h_dim)
                if eff_sc_rank % tp_size != 0:
                    eff_sc_rank = (eff_sc_rank // tp_size) * tp_size
                sidecar = init_moe_residual_sidecar(
                    h_dim,
                    layer_id=lid,
                    rank=eff_sc_rank,
                    calib_inputs=cal_doc.get("sidecar_x") if cal_doc is not None else None,
                    calib_residuals=cal_doc.get("sidecar_y_ref") if cal_doc is not None else None,
                    device=device,
                )
            del dense_w

            # Encode each rank's local experts for every TP rank using compiled CUDA viterbi_npk2.
            rates_layer = alloc_doc["layers"][str(lid)]
            suh = rademacher_vector(h_dim, 0x51A00001 + lid * 97, device)
            d_svh = rademacher_vector(h_dim, 0x51A00002 + lid * 97, device)

            rank_stats: list[dict[str, Any]] = []
            sqnr_g_sum, sqnr_u_sum, sqnr_d_sum = 0.0, 0.0, 0.0
            h_sqnr_g_sum, h_sqnr_u_sum, h_sqnr_d_sum = 0.0, 0.0, 0.0
            coupled_acc_total = 0

            for tp_rank in range(tp_size):
                sl_lo = tp_rank * inter_local
                sl_hi = sl_lo + inter_local
                local_encoded: list[dict[str, Any]] = []
                for loc_i, e in enumerate(my_eids):
                    if experts_packed:
                        em = dequantize_packed_expert(local_experts[e], out_dtype=torch.float32, tp_rank=tp_rank, tp_size=tp_size)
                        w1_tp, w3_tp, w2_tp = em["gate"], em["up"], em["down"]
                    else:
                        w1_tp = local_experts[e]["gate"][sl_lo:sl_hi].to(torch.float32)
                        w3_tp = local_experts[e]["up"][sl_lo:sl_hi].to(torch.float32)
                        w2_tp = local_experts[e]["down"][:, sl_lo:sl_hi].to(torch.float32)
                    rec = _encode_single_expert_tp(
                        lid,
                        tp_rank,
                        e,
                        w1_tp,
                        w3_tp,
                        w2_tp,
                        (int(rates_layer[e][0]), int(rates_layer[e][1]), int(rates_layer[e][2])),
                        suh,
                        d_svh,
                        h_in_loc[loc_i],
                        h_down_loc[loc_i][sl_lo:sl_hi, sl_lo:sl_hi],
                        reservoirs[e].to_snap(),
                        swiglu_limit=schema.swiglu_limit,
                        bit_mode=lock.bit_mode,
                        arithmetic=arithmetic,
                        beam_width=beam_width,
                    )
                    local_encoded.append(rec)

                if ep_pg is not None:
                    gathered: list[list[dict[str, Any]] | None] = [None] * world_size
                    dist.all_gather_object(gathered, local_encoded, group=ep_pg)
                    all_encoded = [item for sub in gathered if sub is not None for item in sub]
                else:
                    all_encoded = local_encoded

                if rank == 0:
                    assert sidecar is not None
                    u_tp, v_tp = sidecar.shard_tp(tp_rank, tp_size)
                    rstat = _pack_layer_rank_safetensors(
                        out_dir,
                        layer_id=lid,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        hidden_size=h_dim,
                        inter_local=inter_local,
                        n_experts=n_experts,
                        rates_layer=rates_layer,
                        suh=suh,
                        d_svh=d_svh,
                        encoded_experts=all_encoded,
                        dense_s0_results=dense_s0_results,
                        sidecar_u_tp=u_tp,
                        sidecar_v_tp=v_tp,
                        lock=lock,
                        s0_overhead_bpw=s0_overhead_bpw,
                    )
                    rank_stats.append(rstat)
                    sqnr_g_sum += sum(x["sqnr_gate"] for x in all_encoded)
                    sqnr_u_sum += sum(x["sqnr_up"] for x in all_encoded)
                    sqnr_d_sum += sum(x["sqnr_down"] for x in all_encoded)
                    h_sqnr_g_sum += sum(x["h_sqnr_gate"] for x in all_encoded)
                    h_sqnr_u_sum += sum(x["h_sqnr_up"] for x in all_encoded)
                    h_sqnr_d_sum += sum(x["h_sqnr_down"] for x in all_encoded)
                    coupled_acc_total += sum(1 for x in all_encoded if x["coupled_accepted"])

            del h_in_loc, h_down_loc, local_experts, reservoirs

            if rank == 0:
                denom = float(max(1, n_experts * tp_size))
                bpw_lut = [r.bpw for r in RATE_MENU]
                payload_layer_bpw = sum(bpw_lut[int(rates_layer[e][m])] for e in range(n_experts) for m in range(3)) / float(
                    n_experts * 3
                )
                elapsed_l = round(time.time() - t_l0, 2)
                info = {
                    "layer": lid,
                    "payload_bpw": round(payload_layer_bpw, 6),
                    "s0_overhead_bpw": round(s0_overhead_bpw, 6),
                    "achieved_bpw": round(payload_layer_bpw + s0_overhead_bpw, 6),
                    "mean_sqnr_gate_db": round(sqnr_g_sum / denom, 3),
                    "mean_sqnr_up_db": round(sqnr_u_sum / denom, 3),
                    "mean_sqnr_down_db": round(sqnr_d_sum / denom, 3),
                    "mean_h_sqnr_gate_db": round(h_sqnr_g_sum / denom, 3),
                    "mean_h_sqnr_up_db": round(h_sqnr_u_sum / denom, 3),
                    "mean_h_sqnr_down_db": round(h_sqnr_d_sum / denom, 3),
                    "coupled_w2_accepted_frac": round(coupled_acc_total / denom, 4),
                    "elapsed_s": elapsed_l,
                    "ranks": rank_stats,
                }
                _write_layer_receipt(out_dir, lid, info)
                all_infos.append(info)
                peak_gib = (torch.cuda.max_memory_allocated(device) / float(1 << 30)) if device.type == "cuda" else 0.0
                print(
                    f"[ptq-v3] layer={idx_l + 1}/{len(lids)} (id={lid}) elapsed={elapsed_l:.1f}s "
                    f"w_sqnr={info['mean_sqnr_gate_db']:.2f}/{info['mean_sqnr_up_db']:.2f}/{info['mean_sqnr_down_db']:.2f}dB "
                    f"H_sqnr={info['mean_h_sqnr_gate_db']:.2f}/{info['mean_h_sqnr_up_db']:.2f}/{info['mean_h_sqnr_down_db']:.2f}dB "
                    f"coupled={info['coupled_w2_accepted_frac'] * 100:.1f}% peak_vram={peak_gib:.2f}GiB",
                    flush=True,
                )

            if is_dist:
                dist.barrier()

    return sorted(all_infos, key=lambda d: d["layer"]) if rank == 0 else []


def stage2_encode_distributed(
    loader: DS41ShardLoader,
    alloc_doc: dict[str, Any],
    out_dir: Path,
    *,
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    stage0_dir: Path | None = None,
    calib_inputs: torch.Tensor | None = None,
    calib_domains: Sequence[str] | None = None,
    chunk_windows: int = 16,
    max_coupled_tokens: int = 512,
    layer_ids: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
    tp_size: int = 2,
    sidecar_rank: int = 64,
    bit_mode: Literal["monokor", "direct"] | None = None,
    arithmetic: Literal["half2", "fp32"] = "half2",
    beam_width: int | None = None,
    shard_strategy: Literal["auto", "layers", "experts"] = "auto",
    resume: bool = True,
) -> dict[str, Any]:
    """Stage 2: Distributed 8-GPU encoding enforcing `npk2_lock.json` precondition & per-layer resume."""
    t_start = time.time()
    lock = validate_npk2_lock(lock_path, expected_bit_mode=bit_mode, expected_layout_version=LAYOUT_VERSION)

    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    dev = torch.device(device)

    schema = loader.schema
    lids = list(range(schema.num_layers)) if layer_ids is None else [int(l) for l in layer_ids]
    out_dir.mkdir(parents=True, exist_ok=True)
    s0_overhead_bpw = float(
        alloc_doc.get(
            "s0_overhead_bpw",
            compute_exact_s0_overhead_bpw(schema.hidden_size, schema.moe_intermediate_size, tp_size=tp_size),
        )
    )

    # Detect whether Stage 0 saved compact metadata (requiring streaming EP=8 Hessian recomputation).
    use_streaming_ep = False
    if calib_inputs is not None and stage0_dir is not None and lids:
        probe_p = stage0_dir / f"cal_layer_{lids[0]:03d}.pt"
        if probe_p.exists():
            probe_doc = torch.load(probe_p, map_location="cpu", weights_only=False)
            use_streaming_ep = bool(probe_doc.get("compact", False) or ("H_in" not in probe_doc))
        elif schema.num_experts >= 32:
            use_streaming_ep = True
    elif calib_inputs is not None and schema.num_experts >= 32:
        use_streaming_ep = True

    if use_streaming_ep and calib_inputs is not None:
        all_infos = _stage2_encode_streaming_ep(
            loader,
            alloc_doc,
            out_dir,
            calib_inputs=calib_inputs,
            calib_domains=calib_domains,
            stage0_dir=stage0_dir,
            layer_ids=lids,
            lock=lock,
            device=dev,
            tp_size=tp_size,
            sidecar_rank=sidecar_rank,
            s0_overhead_bpw=s0_overhead_bpw,
            arithmetic=arithmetic,
            beam_width=beam_width,
            chunk_windows=chunk_windows,
            max_coupled_tokens=max_coupled_tokens,
            resume=resume,
        )
    else:
        if shard_strategy == "auto":
            effective_strategy = "experts" if (world_size > 1 and len(lids) < world_size) else "layers"
        else:
            effective_strategy = shard_strategy

        local_infos: list[dict[str, Any]] = []
        if effective_strategy == "experts" and is_dist and world_size > 1:
            world_pg = dist.group.WORLD
            for lid in lids:
                existing = _verify_layer_receipt(out_dir, lid) if (resume and rank == 0) else None
                skip_flag = [existing is not None]
                dist.broadcast_object_list(skip_flag, src=0)
                if skip_flag[0]:
                    if rank == 0 and existing is not None:
                        local_infos.append(existing)
                    continue
                cal_p = (stage0_dir / f"cal_layer_{lid:03d}.pt") if stage0_dir is not None else None
                info = encode_layer_v3(
                    loader,
                    out_dir,
                    layer_id=lid,
                    rates_layer=alloc_doc["layers"][str(lid)],
                    stage0_cal_path=cal_p,
                    lock=lock,
                    device=dev,
                    tp_size=tp_size,
                    sidecar_rank=sidecar_rank,
                    s0_overhead_bpw=s0_overhead_bpw,
                    arithmetic=arithmetic,
                    beam_width=beam_width,
                    expert_shard_group=world_pg,
                )
                if rank == 0:
                    local_infos.append(info)
            all_infos = sorted(local_infos, key=lambda d: d["layer"]) if rank == 0 else []
        else:
            my_layers = [lid for idx, lid in enumerate(lids) if idx % world_size == rank]
            for lid in my_layers:
                if resume:
                    existing = _verify_layer_receipt(out_dir, lid)
                    if existing is not None:
                        local_infos.append(existing)
                        continue
                cal_p = (stage0_dir / f"cal_layer_{lid:03d}.pt") if stage0_dir is not None else None
                info = encode_layer_v3(
                    loader,
                    out_dir,
                    layer_id=lid,
                    rates_layer=alloc_doc["layers"][str(lid)],
                    stage0_cal_path=cal_p,
                    lock=lock,
                    device=dev,
                    tp_size=tp_size,
                    sidecar_rank=sidecar_rank,
                    s0_overhead_bpw=s0_overhead_bpw,
                    arithmetic=arithmetic,
                    beam_width=beam_width,
                    expert_shard_group=None,
                )
                local_infos.append(info)

            if is_dist and world_size > 1:
                gathered: list[list[dict[str, Any]] | None] = [None] * world_size
                dist.all_gather_object(gathered, local_infos)
                all_infos = sorted([x for sub in gathered if sub is not None for x in sub], key=lambda d: d["layer"])
            else:
                all_infos = sorted(local_infos, key=lambda d: d["layer"])

    manifest: dict[str, Any] = {}
    if rank == 0:
        bytes_per_rank = [sum(linfo["ranks"][r]["bytes"] for linfo in all_infos) for r in range(tp_size)]
        trellis_bytes_per_rank = [sum(linfo["ranks"][r]["trellis_bytes"] for linfo in all_infos) for r in range(tp_size)]
        payload_bpw = float(np.mean([linfo["payload_bpw"] for linfo in all_infos])) if all_infos else 0.0
        achieved_bpw = float(np.mean([linfo["achieved_bpw"] for linfo in all_infos])) if all_infos else 0.0
        total_expert_params = len(all_infos) * schema.num_experts * 3 * schema.hidden_size * schema.moe_intermediate_size
        total_file_bytes = sum(bytes_per_rank)
        effective_file_bpw = (8.0 * total_file_bytes / float(total_expert_params)) if total_expert_params > 0 else 0.0

        manifest = {
            "schema": SCHEMA_VERSION,
            "display_name": DISPLAY_NAME,
            "codec": CODEC_LABEL,
            "variant": lock.variant,
            "bit_mode": lock.bit_mode,
            "m_const": f"0x{lock.m_const:08X}",
            "c_const": f"0x{lock.c_const:08X}",
            "layout_version": lock.layout_version,
            "lock_sha256": lock.lock_sha256,
            "tile_shape": f"{TILE_ROWS}x{TILE_K}",
            "gain_law": "absorbed-in-s0-fp16",
            "gains_info": {r.name: r.gain(lock.bit_mode) for r in RATE_MENU},
            "tp_size": tp_size,
            "n_layers": len(all_infos),
            "n_experts": schema.num_experts,
            "hidden_size": schema.hidden_size,
            "moe_intermediate_size": schema.moe_intermediate_size,
            "allocation_sha256": alloc_doc.get("sha256", ""),
            "target_bpw": alloc_doc.get("target_bpw"),
            "s0_overhead_bpw": round(s0_overhead_bpw, 6),
            "achieved_payload_bpw": round(payload_bpw, 6),
            "achieved_bpw": round(achieved_bpw, 6),
            "effective_file_bpw": round(effective_file_bpw, 6),
            "bytes_per_rank": bytes_per_rank,
            "trellis_bytes_per_rank": trellis_bytes_per_rank,
            "gib_per_rank": [round(b / float(1 << 30), 4) for b in bytes_per_rank],
            "mean_sqnr_gate_db": round(float(np.mean([x["mean_sqnr_gate_db"] for x in all_infos])), 3) if all_infos else 0.0,
            "mean_sqnr_up_db": round(float(np.mean([x["mean_sqnr_up_db"] for x in all_infos])), 3) if all_infos else 0.0,
            "mean_sqnr_down_db": round(float(np.mean([x["mean_sqnr_down_db"] for x in all_infos])), 3) if all_infos else 0.0,
            "mean_h_sqnr_gate_db": round(float(np.mean([x.get("mean_h_sqnr_gate_db", x["mean_sqnr_gate_db"]) for x in all_infos])), 3) if all_infos else 0.0,
            "mean_h_sqnr_up_db": round(float(np.mean([x.get("mean_h_sqnr_up_db", x["mean_sqnr_up_db"]) for x in all_infos])), 3) if all_infos else 0.0,
            "mean_h_sqnr_down_db": round(float(np.mean([x.get("mean_h_sqnr_down_db", x["mean_sqnr_down_db"]) for x in all_infos])), 3) if all_infos else 0.0,
            "coupled_w2_accepted_frac": round(
                float(np.mean([x["coupled_w2_accepted_frac"] for x in all_infos])), 4
            ) if all_infos else 0.0,
            "elapsed_total_s": round(time.time() - t_start, 2),
            "layers": all_infos,
        }
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
        man_path = out_dir / "trellismx_v2_manifest.json"
        tmp_m = man_path.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(tmp_m, man_path)

    if is_dist:
        dist.barrier()
    return manifest


def load_v3_layer_experts_dequant(
    safetensors_path: Path,
    *,
    device: torch.device | str = "cpu",
    expert_ids: Sequence[int] | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Read and dequantize one `v3` `procedural-npk2` (`trle-v1`, gain-absorbed `s0`) TP-rank safetensors file.

    When `expert_ids` is provided, decodes ONLY that subset of experts (returning tensors indexed
    by `0..len(expert_ids)-1` plus `"expert_ids": list[int]`), enabling low-VRAM EP=8 evaluation.
    """
    dev = torch.device(device)
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        npk2_spec.validate_checkpoint_codec_metadata(meta)
        bm_int = npk2_spec.normalize_bit_mode(meta["bit_mode"])
        bit_mode: Literal["direct", "monokor"] = "monokor" if bm_int == npk2_spec.BIT_MODE_MONOKOR else "direct"
        hidden = int(meta["hidden"])
        inter_local = int(meta["intermediate_per_rank"])
        n_experts = int(meta["n_experts"])
        rates_u8 = sf.get_tensor("expert_rates_u8")
        suh = sf.get_tensor("gate_up_suh_fp16").to(device=dev, dtype=torch.float32)
        d_svh = sf.get_tensor("down_svh_fp16").to(device=dev, dtype=torch.float32)
        down_in_signs = sf.get_tensor("down_in_signs_fp16").to(device=dev, dtype=torch.float32)
        u_bf16 = sf.get_tensor("moe_sidecar.u_bf16").to(device=dev)
        v_bf16 = sf.get_tensor("moe_sidecar.v_bf16").to(device=dev)

        sel_eids = list(range(n_experts)) if expert_ids is None else [int(e) for e in expert_ids]
        eid_to_slot = {e: i for i, e in enumerate(sel_eids)}
        n_sel = len(sel_eids)

        w_gate = torch.empty((n_sel, inter_local, hidden), dtype=out_dtype, device=dev)
        w_up = torch.empty((n_sel, inter_local, hidden), dtype=out_dtype, device=dev)
        w_down = torch.empty((n_sel, hidden, inter_local), dtype=out_dtype, device=dev)
        keys = set(sf.keys())

        for proj, dst, (rows, cols) in (
            ("gate", w_gate, (inter_local, hidden)),
            ("up", w_up, (inter_local, hidden)),
            ("down", w_down, (hidden, inter_local)),
        ):
            for rate in RATE_MENU:
                prefix = f"{rate.name}.{proj}"
                if f"{prefix}.expert_ids" not in keys:
                    continue
                eids_bank = sf.get_tensor(f"{prefix}.expert_ids").tolist()
                keep_local = [(idx_b, eid) for idx_b, eid in enumerate(eids_bank) if eid in eid_to_slot]
                if not keep_local:
                    continue
                keep_idx = [idx_b for idx_b, _ in keep_local]
                trellis_sl = sf.get_slice(f"{prefix}.trellis")[keep_idx].to(device=dev)
                s0_sl = sf.get_slice(f"{prefix}.s0_fp16")[keep_idx].to(device=dev, dtype=torch.float32)
                raw_e4m3_tiles = decode_utcvq2_tiles_raw_e4m3(trellis_sl, rate, bit_mode=bit_mode)
                for local_k, (_, eid) in enumerate(keep_local):
                    slot = eid_to_slot[eid]
                    raw_mat = untile_matrix_n4_k64(raw_e4m3_tiles[local_k], rows, cols)
                    w_rot = raw_mat * s0_sl[local_k].unsqueeze(1)
                    if proj in ("gate", "up"):
                        dst[slot] = unrotate_fc1_w13(w_rot, suh, h_hidden=512).to(out_dtype)
                    else:
                        dst[slot] = unrotate_fc2_w2(w_rot, down_in_signs[eid], d_svh, h_hidden=512).to(out_dtype)

        dense_s0 = {
            k[len("dense.") : -len(".s0_dense_fp16")]: sf.get_tensor(k).to(device=dev)
            for k in keys
            if k.startswith("dense.") and k.endswith(".s0_dense_fp16")
        }

    return {
        "metadata": meta,
        "expert_ids": sel_eids,
        "rates_u8": rates_u8,
        "gate": w_gate,
        "up": w_up,
        "down": w_down,
        "sidecar_u_bf16": u_bf16,
        "sidecar_v_bf16": v_bf16,
        "dense_s0_fp16": dense_s0,
    }


def _proportional_domains_from_shares(domain_shares: Mapping[str, float], n_windows: int) -> list[str]:
    """Deterministically materialize `n_windows` domain labels matching `domain_shares` (largest remainder)."""
    if n_windows <= 0:
        return []
    items = [(str(d), max(0.0, float(v))) for d, v in sorted(domain_shares.items()) if float(v) > 0.0]
    total = sum(v for _, v in items)
    if total <= 0.0:
        return ["general"] * n_windows
    raw = [(d, (v / total) * n_windows) for d, v in items]
    counts = {d: int(math.floor(x)) for d, x in raw}
    rem = n_windows - sum(counts.values())
    order = sorted(raw, key=lambda kv: (-(kv[1] - math.floor(kv[1])), kv[0]))
    for d, _ in order[:rem]:
        counts[d] += 1
    out: list[str] = []
    for d in sorted(counts):
        out.extend([d] * counts[d])
    return out[:n_windows]


def _discover_pcal_domains(
    pcal_path: Path,
    n_windows: int,
    *,
    st_metadata: Mapping[str, str] | None = None,
    manifest_path: Path | None = None,
    assignments_parquet: Path | None = None,
) -> list[str]:
    """Resolve per-window domain labels for a `P_CAL.safetensors` pack from metadata, manifest, or Parquet."""
    if st_metadata:
        for k in ("window_domains", "domains"):
            if k in st_metadata:
                parsed = json.loads(st_metadata[k])
                if isinstance(parsed, list) and len(parsed) == n_windows:
                    return [str(x) for x in parsed]

    cand_manifests: list[Path] = []
    if manifest_path is not None:
        cand_manifests.append(Path(manifest_path))
    cand_manifests.extend(
        [
            pcal_path.with_name(f"{pcal_path.stem}_manifest.json"),
            pcal_path.parent / "splits_manifest.json",
            pcal_path.parent.parent / "splits_manifest.json",
        ]
    )
    for mp in cand_manifests:
        if not mp.is_file():
            continue
        try:
            doc = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(doc, dict):
            wdoms = doc.get("window_domains") or doc.get("domains")
            if isinstance(wdoms, list) and len(wdoms) == n_windows:
                return [str(x) for x in wdoms]
            splits = doc.get("splits")
            if isinstance(splits, dict):
                split_entry = splits.get(pcal_path.stem) or splits.get("P_CAL")
                if isinstance(split_entry, dict):
                    sw = split_entry.get("window_domains")
                    if isinstance(sw, list) and len(sw) == n_windows:
                        return [str(x) for x in sw]
                    shares = split_entry.get("domain_shares") or split_entry.get("domain_tokens")
                    if isinstance(shares, dict) and shares:
                        return _proportional_domains_from_shares(shares, n_windows)

    cand_parquets: list[Path] = []
    if assignments_parquet is not None:
        cand_parquets.append(Path(assignments_parquet))
    cand_parquets.extend(
        [
            pcal_path.parent.parent / "split_assignments" / f"{pcal_path.stem}.parquet",
            pcal_path.parent / "split_assignments" / f"{pcal_path.stem}.parquet",
            pcal_path.with_suffix(".parquet"),
        ]
    )
    for pq_path in cand_parquets:
        if not pq_path.is_file():
            continue
        try:
            import pyarrow.parquet as pq  # type: ignore[import-untyped]

            table = pq.read_table(str(pq_path), columns=["domain"])
            dom_list = [str(x) for x in table["domain"].to_pylist()]
            if len(dom_list) == n_windows:
                return dom_list
            if dom_list:
                counts: dict[str, float] = {}
                for d in dom_list:
                    counts[d] = counts.get(d, 0.0) + 1.0
                return _proportional_domains_from_shares(counts, n_windows)
        except Exception:
            continue

    return ["general"] * n_windows


def _load_pcal_input_ids(
    pcal_path: Path,
    *,
    manifest_path: Path | None = None,
    assignments_parquet: Path | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """Load compact P_CAL `input_ids [N_win, Seq]` (never materializing a 20 GiB FP32 embedding tensor)."""
    p = Path(pcal_path)
    if p.suffix.lower() == ".json":
        doc = json.loads(p.read_text(encoding="utf-8"))
        split_entry = doc.get("splits", {}).get("P_CAL") if isinstance(doc, dict) else None
        if not isinstance(split_entry, dict) or "path" not in split_entry:
            raise KeyError(f"Expected splits.P_CAL.path in {p}")
        resolved = Path(split_entry["path"])
        if not resolved.is_absolute():
            resolved = p.parent / resolved
        return _load_pcal_input_ids(resolved, manifest_path=p, assignments_parquet=assignments_parquet)

    if p.suffix.lower() == ".safetensors":
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            st_meta = sf.metadata() or {}
            if "input_ids" in keys:
                data = sf.get_tensor("input_ids").to(torch.long)
            elif "activations" in keys:
                data = sf.get_tensor("activations").to(torch.bfloat16)
            else:
                raise KeyError(f"Expected 'input_ids' or 'activations' in {p}; found {sorted(keys)}")
        domains = _discover_pcal_domains(
            p,
            int(data.shape[0]),
            st_metadata=st_meta,
            manifest_path=manifest_path,
            assignments_parquet=assignments_parquet,
        )
        return data, domains

    payload = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        if "input_ids" in payload:
            data = torch.as_tensor(payload["input_ids"], dtype=torch.long)
        elif "activations" in payload:
            data = torch.as_tensor(payload["activations"], dtype=torch.bfloat16)
        else:
            raise KeyError(f"Expected 'input_ids' or 'activations' in {p}")
        domains = [str(d) for d in payload.get("domains", ["general"] * int(data.shape[0]))]
        return data, domains
    if isinstance(payload, torch.Tensor):
        if payload.dtype in (torch.int16, torch.int32, torch.int64):
            return payload.to(torch.long), ["general"] * int(payload.shape[0])
        return payload.to(torch.bfloat16), ["general"] * int(payload.shape[0])
    raise TypeError(f"Unsupported P_CAL payload type in {p}: {type(payload)}")


def _load_pcal(
    pcal_path: Path,
    loader: DS41ShardLoader,
    *,
    manifest_path: Path | None = None,
    assignments_parquet: Path | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """Load P_CAL calibration activations from `.safetensors` (+ companion manifest/parquet) or legacy `.pt`."""
    data, domains = _load_pcal_input_ids(
        pcal_path, manifest_path=manifest_path, assignments_parquet=assignments_parquet
    )
    if data.dtype in (torch.int16, torch.int32, torch.int64):
        emb = loader.load_embeddings_and_head(device="cpu")["embed"].to(torch.float32)
        return F.embedding(data.to(torch.long), emb), domains
    return data.to(torch.float32), domains


_load_calib_activations = _load_pcal


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Distributed 8x H100 TrellisMX v2 (procedural NPK 2.0) PTQ pipeline.")
    p.add_argument("--model-dir", required=True, help="Path to DeepSeek-V4.1-Flash-1214 safetensors checkpoint.")
    p.add_argument("--lock-file", default=str(DEFAULT_LOCK_PATH), help="Path to signed spec/npk2_lock.json (required).")
    p.add_argument(
        "--pcal-path",
        default="",
        help="Path to P_CAL calibration .safetensors pack, splits_manifest.json, or legacy .pt file.",
    )
    p.add_argument(
        "--pcal-manifest",
        default="",
        help="Optional companion splits_manifest.json for P_CAL domain labels (auto-discovered if omitted).",
    )
    p.add_argument("--out-dir", required=True, help="Output directory for stage0/stage1/stage2 artifacts and manifest.")
    p.add_argument("--target-bpw", type=float, default=2.445, help="Target effective expert bpw inclusive of s0 (default: 2.445).")
    p.add_argument("--bit-mode", choices=["monokor", "direct"], default=None, help="Optional override validated against lock file.")
    p.add_argument("--arithmetic", choices=["half2", "fp32"], default="half2")
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--sidecar-rank", type=int, default=64)
    p.add_argument("--kappa", type=float, default=256.0, help="Empirical-Bayes shrinkage prior strength.")
    p.add_argument("--max-r40-fraction", type=float, default=0.25)
    p.add_argument("--smoke-layers", type=int, default=0, help="Limit run to first N layers (e.g. 2 for preflight).")
    p.add_argument("--chunk-windows", type=int, default=16, help="Windows per microbatch during EP=8 streaming (default: 16).")
    p.add_argument("--sens-windows", type=int, default=6, help="Windows for Stage 0.5 routed-weight r25 per-layer KLD probe (default: 6).")
    p.add_argument("--sens-noise-std", type=float, default=0.0, help="Optional relative weight noise std override for Stage 0.5 probe (0 = exact r25 sqrt(sigma2_r25)).")
    p.add_argument("--skip-layer-fisher", action="store_true", help="Skip Stage 0.5 downstream per-layer Fisher KLD probe.")
    p.add_argument("--shard-strategy", choices=["auto", "layers", "experts"], default="auto")
    p.add_argument("--viterbi-beam", type=int, default=0, help="Optional beam width (<4096) for CPU smoke runs; 0=exact 4096.")
    p.add_argument("--resume", action="store_true", help="Resume from verified per-layer receipts.")
    p.add_argument("--skip-stage0", action="store_true")
    p.add_argument("--allocation-json", default="", help="Optional precomputed Stage 1 allocation JSON.")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    # Hard A1 precondition: refuse to start unless spec/npk2_lock.json exists and hash-matches.
    lock = validate_npk2_lock(args.lock_file, expected_bit_mode=args.bit_mode, expected_layout_version=LAYOUT_VERSION)

    use_dist = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", 0))) if use_dist else 0
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if use_dist:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        init_kwargs: dict[str, Any] = {"backend": backend}
        if backend == "nccl":
            init_kwargs["device_id"] = device
        dist.init_process_group(**init_kwargs)
        rank = dist.get_rank()
    else:
        rank = 0

    loader = DS41ShardLoader(args.model_dir)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if use_dist:
        dist.barrier()

    n_layers_run = args.smoke_layers if args.smoke_layers > 0 else loader.schema.num_layers
    layer_ids = list(range(min(n_layers_run, loader.schema.num_layers)))

    pcal_inputs: torch.Tensor | None = None
    pcal_domains: list[str] | None = None
    if args.pcal_path:
        pcal_man = Path(args.pcal_manifest) if args.pcal_manifest else None
        pcal_inputs, pcal_domains = _load_pcal_input_ids(Path(args.pcal_path), manifest_path=pcal_man)

    stage0_dir = out_dir / "stage0_cal"
    if not args.skip_stage0 and pcal_inputs is not None:
        # All ranks participate in EP=8 streaming Stage 0 (never rank-0-only!).
        stage0_capture_calibration(
            loader,
            pcal_inputs,
            out_dir,
            calib_domains=pcal_domains,
            layer_ids=layer_ids,
            device=device,
            chunk_windows=args.chunk_windows,
            resume=args.resume,
        )
        if use_dist:
            dist.barrier()
        if not args.skip_layer_fisher:
            stage0_measure_layer_fisher_kld(
                loader,
                pcal_inputs,
                out_dir,
                layer_ids=layer_ids,
                device=device,
                sens_windows=args.sens_windows,
                noise_rel_std=args.sens_noise_std,
                bit_mode=lock.bit_mode,
                resume=args.resume,
            )
            if use_dist:
                dist.barrier()

    alloc_path = Path(args.allocation_json) if args.allocation_json else (out_dir / "allocation_v3.json")
    if not alloc_path.exists():
        if rank == 0:
            stage1_allocate_rates(
                stage0_dir,
                alloc_path,
                layer_ids=layer_ids,
                hidden_size=loader.schema.hidden_size,
                moe_inter=loader.schema.moe_intermediate_size,
                target_bpw=args.target_bpw,
                tp_size=args.tp_size,
                bit_mode=lock.bit_mode,
                kappa=args.kappa,
                max_r40_fraction=args.max_r40_fraction,
            )
        if use_dist:
            dist.barrier()

    alloc_doc = json.loads(alloc_path.read_text())
    beam = args.viterbi_beam if args.viterbi_beam > 0 else None
    manifest = stage2_encode_distributed(
        loader,
        alloc_doc,
        out_dir,
        lock_path=args.lock_file,
        stage0_dir=stage0_dir if stage0_dir.exists() else None,
        calib_inputs=pcal_inputs,
        calib_domains=pcal_domains,
        chunk_windows=args.chunk_windows,
        layer_ids=layer_ids,
        device=device,
        tp_size=args.tp_size,
        sidecar_rank=args.sidecar_rank,
        bit_mode=lock.bit_mode,
        arithmetic=args.arithmetic,
        beam_width=beam,
        shard_strategy=args.shard_strategy,
        resume=args.resume,
    )

    if rank == 0:
        print(
            f"[ptq-v3] DONE layers={manifest['n_layers']} layout={manifest['layout_version']} "
            f"mode={manifest['bit_mode']} achieved_bpw={manifest['achieved_bpw']:.6f} "
            f"(payload={manifest['achieved_payload_bpw']:.6f} + s0={manifest['s0_overhead_bpw']:.6f}) "
            f"w_SQNR(g/u/d)={manifest['mean_sqnr_gate_db']:.2f}/{manifest['mean_sqnr_up_db']:.2f}/{manifest['mean_sqnr_down_db']:.2f} dB "
            f"H_SQNR(g/u/d)={manifest['mean_h_sqnr_gate_db']:.2f}/{manifest['mean_h_sqnr_up_db']:.2f}/{manifest['mean_h_sqnr_down_db']:.2f} dB "
            f"coupled_w2_acc={manifest['coupled_w2_accepted_frac']*100:.1f}% "
            f"sha256={manifest['manifest_sha256'][:12]}",
            flush=True,
        )

    if use_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
