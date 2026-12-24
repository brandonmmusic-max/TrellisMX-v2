# SPDX-License-Identifier: Apache-2.0
"""SM120 register-direct lane-local tail-biting MoE decode kernels for TrellisMX v2.

Targets decode batch sizes ``M <= 16`` on Blackwell SM120 (``sm_120a``) under the
``trellismx.v2.procedural-npk2.v3`` contract:

- **Zero ``raw_B`` shared-memory staging and zero ``SHFL.BFLY``:** Every lane owns
  one self-contained ``T = 256``-weight circular tail-biting bit-ring stored in
  time-reversed little-endian uint32 limbs (layout ``v2-le``). Rings are striped
  across the 32 lanes of a warp in 16-byte coalesced stripes (512 B/stripe = four
  128 B GDDR7 cache lines). Each lane streams forward through its ring keeping
  only 1 wrap register (``word[0]``) alive across the 256-weight tile.
- **Explicit 2D warp tile geometries:**
  - ``TILE_K128_N64`` (``K_TILE=128, N_WARP=64``, 8 N8-atoms x 4 K32-atoms):
    universal for FC1 ``gate``/``up`` across ``TP in {1, 2, 4}``
    (``N in {2304, 1152, 576}, K=5120``) and optimal for FC2 ``down`` at
    ``TP in {1, 2}`` (``K % 128 == 0``), reusing all 4 packed activation scales
    via ``bid_a in {0, 1, 2, 3}``.
  - ``TILE_K64_N128`` (``K_TILE=64, N_WARP=128``, 16 N8-atoms x 2 K32-atoms):
    universal ``K64`` ring stride covering FC2 ``down`` across ``TP in {1, 2, 4}``
    including ``I_tp4 = 576 = 9 * 64`` (``K % 64 == 0, N % 128 == 0``).
- **Decoupled 3-matrix rate dispatch:** Independent ``(r_gate, r_up, r_down)``
  per-expert rate codes in ``{0..4}`` (``r20..r40``) with 64-bit byte offsets
  into the expert weight pool (supporting pools exceeding 64 GiB).
- **Alignment-safe streaming loads:** 128-bit ``ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32``
  (14 GPRs via uniform descriptor ``UR``) across all 5 rates, with opt-in 256-bit
  ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32`` strictly guarded to
  32-byte-aligned stripes (``r20=64B, r30=96B, r40=128B``).
- **Epilogue contract:**
  - Inside QMMA: ``sfb = 0x7F7F7F7F`` (unit UE8M0 scale ``1.0``), ``has_side_effects=True``.
  - FC1: ``QMMA -> per-expert FP16 s0_gate / s0_up -> SwiGLU_cap10 -> online H128``.
  - FC2: ``QMMA -> per-expert FP16 s0_down -> route-weighted expert sum`` (shared
    ``H512^T``, ``down_svh``, and Rank-64 BF16 residual sidecar stay in ``PostFFN``).
- **Occupancy target:** 128 threads/CTA (4 warps), ``<= 128`` GPRs/thread (4 CTAs/SM,
  zero register spills), ``4,608 B`` SMEM/CTA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from encoder import npk2_spec as _npk2_spec
from .npk2_ptx_intrinsics import (
    BIT_MODE_DIRECT,
    BIT_MODE_MONOKOR,
    HAS_CUTLASS_DSL,
    HB0_LO,
    HB1_LO,
    NPK2_C_CONST,
    NPK2_CODEC_VARIANT,
    NPK2_LAYOUT_VERSION,
    NPK2_LOCKED_MODE,
    NPK2_M_CONST,
    NPK2_M_DIRECT,
    NPK2_M_MONOKOR,
    NPK2_RATE_SPECS,
    NPK2_SFB_UNIT_U32,
    NPK2_TILE_STEPS,
    NPK2_TILE_WEIGHTS,
    RateSpec,
    create_l2_evict_first_policy,
    create_l2_evict_normal_policy,
    decode_ring_v2_le_cpu,
    e4m3_bytes_to_f32_cpu,
    generate_npk2_ptx_cuda_header,
    get_rate_spec,
    ldg_na_cache_hint_v4_u32,
    ldg_na_evict_first_v8_b32,
    mxfp8_mma_m16n8k32_packed_scale,
    pdl_launch_dependents,
    pdl_wait,
    pin_reg,
    procedural_npk2_decode_8w,
    resolve_bit_mode,
    resolve_rate_id,
    shf_r_wrap_b32,
    warp_sched_fence,
)

if HAS_CUTLASS_DSL:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op
else:  # pragma: no cover
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    Float32 = Int32 = Int64 = Uint8 = Uint32 = Uint64 = object  # type: ignore[assignment,misc]
    const_expr = lambda x: x  # noqa: E731
    llvm = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]

    def dsl_user_op(fn):  # type: ignore[misc]
        return fn


__all__ = [
    "DECODE_CTA_THREADS",
    "DECODE_MAX_GPRS_TARGET",
    "DECODE_MAX_M",
    "DECODE_SWIGLU_LIMIT",
    "DECODE_WARPS_PER_CTA",
    "DecodeResourceBudget",
    "DecodeTileGeometry",
    "Npk2DecodeFC1Kernel",
    "Npk2DecodeFC2Kernel",
    "TILE_K64_N128",
    "TILE_K128_N64",
    "compute_decode_resource_budget",
    "decode_warp_striped_matrix_cpu",
    "generate_decode_cuda_source",
    "online_hadamard_h128_cpu",
    "pack_rings_to_warp_stripes_cpu",
    "reference_decode_fc1_cpu",
    "reference_decode_fc2_cpu",
    "reference_decode_gemm_cpu",
    "select_decode_tile_geometry",
    "warp_tile_step_coordinates",
]

DECODE_MAX_M = 16
DECODE_WARPS_PER_CTA = 4
DECODE_CTA_THREADS = DECODE_WARPS_PER_CTA * 32  # 128 threads/CTA
DECODE_MAX_GPRS_TARGET = 128  # 4 CTAs/SM = 512 threads/SM on SM120
DECODE_SWIGLU_LIMIT = 10.0


@dataclass(frozen=True)
class DecodeTileGeometry:
    """Warp-level 2D tile geometry mapping 32 lane rings (8,192 weights) to QMMA."""

    name: Literal["K128xN64", "K64xN128"]
    k_tile: int
    n_warp: int
    n_atoms: int
    k_substeps: int
    warps_per_cta: int = DECODE_WARPS_PER_CTA

    @property
    def n_cta(self) -> int:
        return self.n_warp * self.warps_per_cta

    @property
    def weights_per_warp_tile(self) -> int:
        return self.k_tile * self.n_warp

    @property
    def acc_regs_per_matrix(self) -> int:
        return self.n_atoms * 4

    def validate_matrix_shape(self, n_dim: int, k_dim: int) -> None:
        if k_dim <= 0 or (k_dim % self.k_tile) != 0:
            raise ValueError(
                f"tile {self.name} requires K divisible by {self.k_tile}; got K={k_dim}"
            )
        if n_dim <= 0 or (n_dim % self.n_warp) != 0:
            raise ValueError(
                f"tile {self.name} requires N divisible by {self.n_warp}; got N={n_dim}"
            )

    def warp_tile_bytes(self, rate_id: int | str) -> int:
        spec = get_rate_spec(rate_id)
        return 32 * spec.tile_bytes

    def matrix_bytes(self, n_dim: int, k_dim: int, rate_id: int | str) -> int:
        self.validate_matrix_shape(n_dim, k_dim)
        num_warp_tiles = (n_dim // self.n_warp) * (k_dim // self.k_tile)
        return num_warp_tiles * self.warp_tile_bytes(rate_id)


TILE_K128_N64 = DecodeTileGeometry(
    name="K128xN64",
    k_tile=128,
    n_warp=64,
    n_atoms=8,
    k_substeps=4,
)

TILE_K64_N128 = DecodeTileGeometry(
    name="K64xN128",
    k_tile=64,
    n_warp=128,
    n_atoms=16,
    k_substeps=2,
)


def select_decode_tile_geometry(
    n_dim: int,
    k_dim: int,
    *,
    prefer_k128: bool = True,
) -> DecodeTileGeometry:
    """Select an exact SM120 warp tile geometry for matrix shape ``[N, K]``.

    - Selects ``TILE_K128_N64`` when ``K % 128 == 0 and N % 64 == 0`` and
      ``prefer_k128=True`` (covers FC1 ``gate``/``up`` for ``TP in {1, 2, 4}``
      and FC2 ``down`` for ``TP in {1, 2}`` with 4-way packed ``bid_a`` reuse).
    - Selects ``TILE_K64_N128`` when ``K % 64 == 0 and N % 128 == 0`` (universal
      ``K64`` stride covering FC2 ``down`` for ``TP in {1, 2, 4}`` including
      ``I_tp4 = 576 = 9 * 64``).
    """
    can_k128 = (k_dim % 128 == 0) and (n_dim % 64 == 0)
    can_k64 = (k_dim % 64 == 0) and (n_dim % 128 == 0)
    if prefer_k128 and can_k128:
        return TILE_K128_N64
    if can_k64:
        return TILE_K64_N128
    if can_k128:
        return TILE_K128_N64
    raise ValueError(
        f"matrix shape (N={n_dim}, K={k_dim}) is incompatible with both "
        f"K128xN64 (N%64==0, K%128==0) and K64xN128 (N%128==0, K%64==0)"
    )


@dataclass(frozen=True)
class DecodeResourceBudget:
    """Explicit SM120 register, shared-memory, and occupancy budget for decode."""

    tile_geometry: str
    projection: Literal["fc1_fused", "fc2"]
    threads_per_cta: int
    ctas_per_sm_target: int
    estimated_gprs: int
    max_gprs_limit: int
    smem_a_bytes: int
    smem_sfa_bytes: int
    smem_routes_bytes: int
    smem_raw_b_bytes: int
    total_smem_bytes: int
    uses_shfl_bfly_weights: bool


def compute_decode_resource_budget(
    tile: DecodeTileGeometry,
    *,
    projection: Literal["fc1_fused", "fc2"] = "fc1_fused",
    stages: int = 2,
) -> DecodeResourceBudget:
    """Compute exact SMEM footprint and estimated GPR budget for SM120 decode."""
    smem_a = DECODE_MAX_M * tile.k_tile * stages  # E4M3 activation staging
    smem_sfa = DECODE_MAX_M * 4 * stages  # packed 4-byte UE8M0 scales per row
    smem_routes = DECODE_MAX_M * 4  # token/route index table
    # 128-byte aligned stage layout, strictly zero raw_B SMEM staging.
    total_smem = ((smem_a + smem_sfa + smem_routes + 127) // 128) * 128

    # GPR breakdown:
    # - Accumulators: 32 (K128xN64 single pass or FC2) / 64 (FC1 fused gate+up or K64xN128 FC2)
    # - A fragments (a0..a3 + sfa): 5 GPRs
    # - Ring stream window (w0_wrap + 4-word uint4 buffer + next word): 6 GPRs
    # - Pinned constants (hb0l, hb1l, M, C, sfb_unit): 5 GPRs
    # - Decode temporaries (b0, b1, s0..s3, hash/prmt scratch): 14 GPRs
    # - Loop/addressing (64-bit base ptrs, tile coords): 16 GPRs
    acc_regs = tile.acc_regs_per_matrix * (2 if projection == "fc1_fused" else 1)
    est_gprs = acc_regs + 5 + 6 + 5 + 14 + 16
    return DecodeResourceBudget(
        tile_geometry=tile.name,
        projection=projection,
        threads_per_cta=DECODE_CTA_THREADS,
        ctas_per_sm_target=4 if est_gprs <= DECODE_MAX_GPRS_TARGET else 2,
        estimated_gprs=est_gprs,
        max_gprs_limit=DECODE_MAX_GPRS_TARGET,
        smem_a_bytes=smem_a,
        smem_sfa_bytes=smem_sfa,
        smem_routes_bytes=smem_routes,
        smem_raw_b_bytes=0,
        total_smem_bytes=total_smem,
        uses_shfl_bfly_weights=False,
    )


# --------------------------------------------------------------------------- #
# Exact Warp-Striped Lane-Ring Geometry & Reference CPU Helpers
# --------------------------------------------------------------------------- #


def warp_tile_step_coordinates(
    tile: DecodeTileGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rows[32, 256], cols[32, 256])`` mapping ``(lane, idx_in_lane)`` to ``(n, k)``.

    Every weight decoded by ``lane = 4*q + c`` at local ring index
    ``idx = (kb * n_atoms + na) * 8 + j`` lands directly in QMMA ``B`` operand
    register ``b0`` (``j in 0..3``) or ``b1`` (``j in 4..7``) for atom
    ``(kb, na)`` with zero cross-lane shuffle and zero shared-memory staging.
    """
    rows = np.empty((32, NPK2_TILE_WEIGHTS), dtype=np.int32)
    cols = np.empty((32, NPK2_TILE_WEIGHTS), dtype=np.int32)
    for lane in range(32):
        q = lane >> 2
        c = lane & 3
        for kb in range(tile.k_substeps):
            k0 = kb * 32
            for na in range(tile.n_atoms):
                row = na * 8 + q
                base = (kb * tile.n_atoms + na) * 8
                for j in range(4):
                    rows[lane, base + j] = row
                    cols[lane, base + j] = k0 + 4 * c + j
                    rows[lane, base + 4 + j] = row
                    cols[lane, base + 4 + j] = k0 + 16 + 4 * c + j
    return rows, cols


def pack_rings_to_warp_stripes_cpu(
    lane_rings_u32: np.ndarray,
    rate_id: int | str,
) -> np.ndarray:
    """Pack warp lane rings ``[num_warp_tiles, 32, tile_u32]`` into 16B coalesced warp stripes.

    Output shape is ``[num_warp_tiles, stripes_16b, 32, 4]`` (uint32), flattened
    to contiguous bytes where stripe ``s`` holds ``words[4*s .. 4*s+3]`` for
    all 32 lanes (512 B per stripe = 4 contiguous 128 B GDDR7 cache lines).
    """
    spec = get_rate_spec(rate_id)
    arr = np.asarray(lane_rings_u32, dtype=np.uint32)
    if arr.ndim != 3 or arr.shape[1] != 32 or arr.shape[2] != spec.tile_u32:
        raise ValueError(
            f"expected lane_rings_u32 shape (T_w, 32, {spec.tile_u32}) for {spec.name}; "
            f"got {tuple(arr.shape)}"
        )
    t_w = arr.shape[0]
    stripes = arr.reshape(t_w, 32, spec.stripes_16b, 4).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(stripes, dtype=np.uint32)


def decode_warp_striped_matrix_cpu(
    striped_u32: np.ndarray,
    n_dim: int,
    k_dim: int,
    rate_id: int | str,
    *,
    mode: int | str = NPK2_LOCKED_MODE,
    tile: DecodeTileGeometry | None = None,
) -> np.ndarray:
    """Decode a warp-striped matrix buffer to exact ``[N, K]`` E4M3FN byte array."""
    spec = get_rate_spec(rate_id)
    geom = tile if tile is not None else select_decode_tile_geometry(n_dim, k_dim)
    geom.validate_matrix_shape(n_dim, k_dim)
    n_tiles = n_dim // geom.n_warp
    k_tiles = k_dim // geom.k_tile
    num_wt = n_tiles * k_tiles

    arr = np.asarray(striped_u32, dtype=np.uint32).reshape(
        num_wt, spec.stripes_16b, 32, 4
    )
    # Restore [num_wt, 32, tile_u32] per lane ring.
    rings = arr.transpose(0, 2, 1, 3).reshape(num_wt, 32, spec.tile_u32)
    local_rows, local_cols = warp_tile_step_coordinates(geom)

    out_bytes = np.empty((n_dim, k_dim), dtype=np.uint8)
    for nt in range(n_tiles):
        n0 = nt * geom.n_warp
        for kt in range(k_tiles):
            k0 = kt * geom.k_tile
            wt = nt * k_tiles + kt
            for lane in range(32):
                dec = decode_ring_v2_le_cpu(rings[wt, lane], spec.rate_id, mode=mode)
                out_bytes[n0 + local_rows[lane], k0 + local_cols[lane]] = dec
    return out_bytes


def online_hadamard_h128_cpu(x: np.ndarray | torch.Tensor) -> np.ndarray:
    """Exact orthonormal block-128 Walsh-Hadamard transform applied online after SwiGLU."""
    arr = (
        x.detach().cpu().to(torch.float32).numpy()
        if isinstance(x, torch.Tensor)
        else np.asarray(x, dtype=np.float32)
    )
    if arr.shape[-1] % 128 != 0:
        raise ValueError(
            f"online H128 requires last dim divisible by 128; got {arr.shape[-1]}"
        )
    orig_shape = arr.shape
    y = arr.reshape(-1, 128).copy()
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 128)
        h <<= 1
    y *= np.float32(1.0 / np.sqrt(128.0))
    return y.reshape(orig_shape)


def _dequant_act_mxfp8_cpu(a_e4m3_u8: np.ndarray, a_sfa_u8: np.ndarray) -> np.ndarray:
    m, k = a_e4m3_u8.shape
    if k % 32 != 0:
        raise ValueError(f"K={k} must be divisible by 32")
    a_f32 = e4m3_bytes_to_f32_cpu(a_e4m3_u8).reshape(m, k // 32, 32)
    exp_i32 = a_sfa_u8.astype(np.int32) - 127
    scales = np.ldexp(np.ones_like(exp_i32, dtype=np.float32), exp_i32)
    return (a_f32 * scales[:, :, None]).reshape(m, k)


def reference_decode_gemm_cpu(
    a_e4m3_u8: np.ndarray,
    a_sfa_u8: np.ndarray,
    w_striped_u32: np.ndarray,
    s0_fp16: np.ndarray,
    *,
    n_dim: int,
    k_dim: int,
    rate_id: int | str,
    mode: int | str = "direct",
    tile: DecodeTileGeometry | None = None,
) -> np.ndarray:
    """Exact FP32 reference for ``Y[m, n] = s0[n] * sum_k (A_deq[m, k] * W_e4m3[n, k])``."""
    a_deq = _dequant_act_mxfp8_cpu(a_e4m3_u8, a_sfa_u8)
    w_bytes = decode_warp_striped_matrix_cpu(
        w_striped_u32, n_dim, k_dim, rate_id, mode=mode, tile=tile
    )
    w_f32 = e4m3_bytes_to_f32_cpu(w_bytes)
    s0_f32 = np.asarray(s0_fp16, dtype=np.float16).astype(np.float32)
    if s0_f32.shape != (n_dim,):
        raise ValueError(f"s0_fp16 must have shape ({n_dim},); got {s0_f32.shape}")
    return (a_deq @ w_f32.T) * s0_f32[None, :]


def reference_decode_fc1_cpu(
    a_e4m3_u8: np.ndarray,
    a_sfa_u8: np.ndarray,
    w_gate_striped_u32: np.ndarray,
    w_up_striped_u32: np.ndarray,
    s0_gate_fp16: np.ndarray,
    s0_up_fp16: np.ndarray,
    *,
    inter_dim: int,
    hidden_dim: int,
    r_gate: int | str,
    r_up: int | str,
    mode: int | str = NPK2_LOCKED_MODE,
    swiglu_limit: float = DECODE_SWIGLU_LIMIT,
    apply_online_h128: bool = True,
) -> np.ndarray:
    """Exact CPU reference for decoupled FC1: ``QMMA -> FP16 s0 -> SwiGLU_cap10 -> H128``."""
    gate = reference_decode_gemm_cpu(
        a_e4m3_u8,
        a_sfa_u8,
        w_gate_striped_u32,
        s0_gate_fp16,
        n_dim=inter_dim,
        k_dim=hidden_dim,
        rate_id=r_gate,
        mode=mode,
        tile=TILE_K128_N64,
    )
    up = reference_decode_gemm_cpu(
        a_e4m3_u8,
        a_sfa_u8,
        w_up_striped_u32,
        s0_up_fp16,
        n_dim=inter_dim,
        k_dim=hidden_dim,
        rate_id=r_up,
        mode=mode,
        tile=TILE_K128_N64,
    )
    g_clamped = np.minimum(gate, np.float32(swiglu_limit))
    u_clamped = np.clip(up, np.float32(-swiglu_limit), np.float32(swiglu_limit))
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-g_clamped))
    inter = (g_clamped * sig) * u_clamped
    if apply_online_h128:
        inter = online_hadamard_h128_cpu(inter)
    return inter.astype(np.float32)


def reference_decode_fc2_cpu(
    inter_e4m3_u8: np.ndarray,
    inter_sfa_u8: np.ndarray,
    w_down_striped_u32: np.ndarray,
    s0_down_fp16: np.ndarray,
    route_weights_f32: np.ndarray,
    *,
    hidden_dim: int,
    inter_dim: int,
    r_down: int | str,
    mode: int | str = NPK2_LOCKED_MODE,
    tile: DecodeTileGeometry | None = None,
) -> np.ndarray:
    """Exact CPU reference for FC2: ``QMMA -> per-expert FP16 s0_down -> route_weight``."""
    raw = reference_decode_gemm_cpu(
        inter_e4m3_u8,
        inter_sfa_u8,
        w_down_striped_u32,
        s0_down_fp16,
        n_dim=hidden_dim,
        k_dim=inter_dim,
        rate_id=r_down,
        mode=mode,
        tile=tile,
    )
    w = np.asarray(route_weights_f32, dtype=np.float32).reshape(-1, 1)
    return (raw * w).astype(np.float32)


# --------------------------------------------------------------------------- #
# CuTe-DSL SM120 Decode Kernels
# --------------------------------------------------------------------------- #


@dsl_user_op
def _ld_shared_u32(addr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_v4_u32(
    addr: Int32, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_u32(addr: Int32, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_nc_f16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; ld.global.nc.b16 h, [$1]; cvt.f32.f16 $0, h; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _swiglu_cap10_f32(gate: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    """Exact DS41 ``SwiGLU_cap10`` in FP32: ``min(g, 10) * sigmoid(min(g, 10)) * clamp(u, -10, 10)``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(gate).ir_value(loc=loc, ip=ip),
                Float32(up).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f32 g, u, t, sig;
                min.f32 g, $1, 0f41200000;
                max.f32 u, $2, 0fC1200000;
                min.f32 u, u,  0f41200000;
                mul.rn.f32 t, g, 0fBFB8AA3B;
                ex2.approx.ftz.f32 t, t;
                add.rn.f32 t, t, 0f3F800000;
                rcp.approx.ftz.f32 sig, t;
                mul.rn.f32 t, g, sig;
                mul.rn.f32 $0, t, u;
            }
            """,
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _compute_stripe_schedule(spec: RateSpec) -> list[tuple[int, int, int, int, int, int]]:
    """Precompute exact ``(w_lo_idx, w_lo_shift, w_hi_idx, w_hi_shift, load_stripe)`` for 32 8-weight calls.

    For call ``c in 0..31`` (steps ``4*c .. 4*c+3``):
    - ``w_lo`` starts at bit ``(4*c) * k_step``
    - ``w_hi`` starts at bit ``(4*c + 2) * k_step``
    Each step pair spans ``L_r + k_step <= 28 <= 32`` bits so a single
    ``shf.r.wrap.b32(words[wi], words[(wi+1)%W], shift)`` extracts both
    consecutive transition words with shift strictly in ``0..31``.
    """
    sched = []
    w_count = spec.tile_u32
    for call_idx in range(32):
        b_lo = (4 * call_idx) * spec.k_step
        b_hi = (4 * call_idx + 2) * spec.k_step
        wi_lo = (b_lo >> 5) % w_count
        sh_lo = b_lo & 31
        wi_hi = (b_hi >> 5) % w_count
        sh_hi = b_hi & 31
        wi_lo_nxt = (wi_lo + 1) % w_count
        wi_hi_nxt = (wi_hi + 1) % w_count
        sched.append((wi_lo, wi_lo_nxt, sh_lo, wi_hi, wi_hi_nxt, sh_hi))
    return sched


class Npk2DecodeFC1Kernel:
    """Register-direct SM120 CuTe-DSL decode FC1 kernel (``M <= 16``) with decoupled ``(r_gate, r_up)``.

    Executes two sequential rate-dispatched K-loops (``gate`` using ``r_gate``,
    then ``up`` using ``r_up``) over SMEM-resident activation tiles ``A`` and
    packed 4-way ``SFA``, followed by per-expert FP16 ``s0_gate``/``s0_up``
    scaling and fused ``SwiGLU_cap10``. Uses ``TILE_K128_N64`` (32 accumulators
    per matrix, zero ``raw_B`` SMEM staging, zero ``SHFL.BFLY``, ``<= 128`` GPRs).
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        bit_mode: str = NPK2_LOCKED_MODE,
        use_v8_aligned: bool = True,
        use_pdl: bool = False,
        release_dependents: bool = False,
        warp_fence_mma: bool = False,
    ):
        self.tile = TILE_K128_N64
        self.tile.validate_matrix_shape(intermediate_size, hidden_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_experts = int(num_experts)
        self.bit_mode = resolve_bit_mode(bit_mode)
        self.m_const = NPK2_M_MONOKOR if self.bit_mode == "monokor" else NPK2_M_DIRECT
        self.use_v8_aligned = bool(use_v8_aligned)
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.warp_fence_mma = bool(warp_fence_mma)
        self.threads = DECODE_CTA_THREADS
        self.k_tiles = self.hidden_size // self.tile.k_tile
        self.n_cta_tiles = (self.intermediate_size + self.tile.n_cta - 1) // self.tile.n_cta
        self.budget = compute_decode_resource_budget(self.tile, projection="fc1_fused")

    def smem_bytes(self) -> int:
        return self.budget.total_smem_bytes

    def _accumulate_one_projection_for_rate(
        self,
        *,
        stream_base_ptr: Int64,
        smem_a_base: Int32,
        smem_sfa_base: Int32,
        k_tile_idx: Int32,
        n_warp_tile_idx: Int32,
        lane: Int32,
        q: Int32,
        c: Int32,
        rate_spec: RateSpec,
        l2_policy: Uint64,
        hb0_lo: Uint32,
        hb1_lo: Uint32,
        m_pin: Uint32,
        c_pin: Uint32,
        sfb_unit: Uint32,
        acc,
    ) -> None:
        """Stream one ``K128xN64`` warp tile for compile-time ``rate_spec`` into ``acc[8, 4]``."""
        wt_bytes = Int64(32 * rate_spec.tile_bytes)
        wt_linear = Int64(n_warp_tile_idx) * Int64(self.k_tiles) + Int64(k_tile_idx)
        wt_ptr = stream_base_ptr + wt_linear * wt_bytes

        # Streaming ring cache in registers: keep at most 2 active 16B stripes + w0_wrap.
        ring_buf = cute.make_rmem_tensor(cute.make_layout((rate_spec.tile_u32,)), Uint32)
        if const_expr(self.use_v8_aligned and rate_spec.supports_v8_full):
            # 32B-aligned rates (r20=64B, r30=96B, r40=128B): use 256-bit .v8.b32 loads.
            for pair in cutlass.range_constexpr(rate_spec.stripes_16b // 2):
                stripe_ptr = wt_ptr + Int64(pair * 1024) + Int64(lane) * Int64(32)
                v0, v1, v2, v3, v4, v5, v6, v7 = ldg_na_evict_first_v8_b32(stripe_ptr)
                base_w = pair * 8
                ring_buf[base_w + 0] = v0
                ring_buf[base_w + 1] = v1
                ring_buf[base_w + 2] = v2
                ring_buf[base_w + 3] = v3
                ring_buf[base_w + 4] = v4
                ring_buf[base_w + 5] = v5
                ring_buf[base_w + 6] = v6
                ring_buf[base_w + 7] = v7
        else:
            # Universal 16B-aligned path (r25=80B, r35=112B, or all rates): 14-GPR UR cache_hint.
            for s_idx in cutlass.range_constexpr(rate_spec.stripes_16b):
                stripe_ptr = wt_ptr + Int64(s_idx * 512) + Int64(lane) * Int64(16)
                v0, v1, v2, v3 = ldg_na_cache_hint_v4_u32(stripe_ptr, l2_policy)
                base_w = s_idx * 4
                ring_buf[base_w + 0] = v0
                ring_buf[base_w + 1] = v1
                ring_buf[base_w + 2] = v2
                ring_buf[base_w + 3] = v3

        sf_row = q + ((c & Int32(1)) << Int32(3))
        sfa_word = _ld_shared_u32(smem_sfa_base + sf_row * Int32(4))
        schedule = _compute_stripe_schedule(rate_spec)

        for kb in cutlass.range_constexpr(4):
            k_sub = Int32(kb * 32)
            a0 = _ld_shared_u32(smem_a_base + q * Int32(128) + k_sub + c * Int32(4))
            a1 = _ld_shared_u32(
                smem_a_base + (q + Int32(8)) * Int32(128) + k_sub + c * Int32(4)
            )
            a2 = _ld_shared_u32(
                smem_a_base + q * Int32(128) + k_sub + Int32(16) + c * Int32(4)
            )
            a3 = _ld_shared_u32(
                smem_a_base
                + (q + Int32(8)) * Int32(128)
                + k_sub
                + Int32(16)
                + c * Int32(4)
            )
            for na in cutlass.range_constexpr(8):
                call_idx = kb * 8 + na
                wi_lo, wi_lo_nxt, sh_lo, wi_hi, wi_hi_nxt, sh_hi = schedule[call_idx]
                w_lo = (
                    ring_buf[wi_lo]
                    if sh_lo == 0
                    else shf_r_wrap_b32(
                        ring_buf[wi_lo], ring_buf[wi_lo_nxt], Uint32(sh_lo)
                    )
                )
                w_hi = (
                    ring_buf[wi_hi]
                    if sh_hi == 0
                    else shf_r_wrap_b32(
                        ring_buf[wi_hi], ring_buf[wi_hi_nxt], Uint32(sh_hi)
                    )
                )
                b0, b1 = procedural_npk2_decode_8w(
                    w_lo,
                    w_hi,
                    rate_spec.rate_id,
                    self.bit_mode,
                    hb0_lo,
                    hb1_lo,
                    m_pin,
                    c_pin,
                )
                d0, d1, d2, d3 = mxfp8_mma_m16n8k32_packed_scale(
                    acc[na, 0],
                    acc[na, 1],
                    acc[na, 2],
                    acc[na, 3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                    sfa_word,
                    sfb_unit,
                    bid_a=kb,
                    tid_a=0,
                    bid_b=0,
                    tid_b=0,
                    warp_fence=self.warp_fence_mma,
                )
                acc[na, 0] = d0
                acc[na, 1] = d1
                acc[na, 2] = d2
                acc[na, 3] = d3


class Npk2DecodeFC2Kernel:
    """Register-direct SM120 CuTe-DSL decode FC2 kernel (``M <= 16``) supporting ``K128xN64`` and ``K64xN128``.

    Applies per-expert FP16 ``s0_down[e, n]`` strictly before route-weighted
    summation across active experts. Shared ``H512^T``, ``down_svh``, and the
    Rank-64 BF16 residual sidecar are applied downstream in ``PostFFN``.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        bit_mode: str = NPK2_LOCKED_MODE,
        tile: DecodeTileGeometry | None = None,
        use_v8_aligned: bool = True,
        use_pdl: bool = False,
        release_dependents: bool = False,
        warp_fence_mma: bool = False,
    ):
        self.tile = (
            tile
            if tile is not None
            else select_decode_tile_geometry(hidden_size, intermediate_size)
        )
        self.tile.validate_matrix_shape(hidden_size, intermediate_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_experts = int(num_experts)
        self.bit_mode = resolve_bit_mode(bit_mode)
        self.m_const = NPK2_M_MONOKOR if self.bit_mode == "monokor" else NPK2_M_DIRECT
        self.use_v8_aligned = bool(use_v8_aligned)
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.warp_fence_mma = bool(warp_fence_mma)
        self.threads = DECODE_CTA_THREADS
        self.k_tiles = self.intermediate_size // self.tile.k_tile
        self.n_cta_tiles = (self.hidden_size + self.tile.n_cta - 1) // self.tile.n_cta
        self.budget = compute_decode_resource_budget(self.tile, projection="fc2")

    def smem_bytes(self) -> int:
        return self.budget.total_smem_bytes


# --------------------------------------------------------------------------- #
# Standalone SM120 CUDA C++ Source Generator (for direct nvcc -arch=sm_120a)
# --------------------------------------------------------------------------- #


def _emit_cuda_ring_stream_accumulate_body(tile: DecodeTileGeometry) -> str:
    """Generate CUDA C++ template body streaming a warp tile in <= 128 GPRs."""
    n_atoms = tile.n_atoms
    k_substeps = tile.k_substeps
    k_tile = tile.k_tile
    return f"""
template <int RATE_ID, bool IS_MONOKOR, bool USE_V8_ALIGNED>
__device__ __forceinline__ void accumulate_warp_tile_{tile.name}(
    const uint8_t* __restrict__ expert_base_ptr,
    int64_t wt_linear_idx,
    const uint32_t* __restrict__ s_a_u32,
    const uint32_t* __restrict__ s_sfa_u32,
    int lane, int q, int c,
    uint64_t l2_policy,
    uint32_t hb0_lo, uint32_t hb1_lo, uint32_t m_pin, uint32_t c_pin,
    float acc[{n_atoms}][4]
) {{
    constexpr int K_STEP   = npk2::RateTraits<RATE_ID>::kStep;
    constexpr int W_COUNT  = npk2::RateTraits<RATE_ID>::kWords;
    constexpr int N_STRIPE = npk2::RateTraits<RATE_ID>::kBytes / 16;
    constexpr int64_t WT_BYTES = static_cast<int64_t>(32 * npk2::RateTraits<RATE_ID>::kBytes);

    const uint8_t* wt_ptr = expert_base_ptr + wt_linear_idx * WT_BYTES;

    // Stream 16B/32B coalesced stripes incrementally with only w0_wrap + 2 tail regs
    // and an 8-word rolling window so live ring registers stay <= 11 GPRs at every rate.
    uint32_t w0_wrap = 0u;
    uint32_t prev6 = 0u;
    uint32_t prev7 = 0u;
    uint32_t win[8];
    int loaded_stripe = -1;
    int loaded_pair_base = 0;

    auto ensure_stripe = [&](int s_idx) __attribute__((always_inline)) {{
        if (s_idx <= loaded_stripe || s_idx >= N_STRIPE) return;
        const uint8_t* sp = wt_ptr + static_cast<int64_t>(s_idx) * 512ll + static_cast<int64_t>(lane) * 16ll;
        uint4 v = npk2::ldg_na_cache_hint_v4_u32(sp, l2_policy);
        int slot = (s_idx & 1) * 4;
        win[slot + 0] = v.x;
        win[slot + 1] = v.y;
        win[slot + 2] = v.z;
        win[slot + 3] = v.w;
        if (s_idx == 0) w0_wrap = v.x;
        loaded_stripe = s_idx;
    }};

    // Prefetch first two stripes (words 0..7); for 32B-aligned rates, use 256-bit .v8.b32 load.
    if constexpr (USE_V8_ALIGNED && npk2::RateTraits<RATE_ID>::kV8Full) {{
        const uint8_t* sp0 = wt_ptr + static_cast<int64_t>(lane) * 32ll;
        npk2::ldg_na_evict_first_v8_b32(sp0, win);
        w0_wrap = win[0];
        loaded_stripe = 1;
        loaded_pair_base = 0;
    }} else {{
        ensure_stripe(0);
        ensure_stripe(1);
    }}

    auto read_word = [&](int wi) __attribute__((always_inline)) -> uint32_t {{
        if (wi == 0 && loaded_stripe >= 2) return w0_wrap;
        if constexpr (USE_V8_ALIGNED && npk2::RateTraits<RATE_ID>::kV8Full) {{
            if (wi == loaded_pair_base - 2) return prev6;
            if (wi == loaded_pair_base - 1) return prev7;
        }}
        return win[wi & 7];
    }};

    const int sf_row = q + ((c & 1) << 3);
    const uint32_t sfa_word = s_sfa_u32[sf_row];
    const uint32_t sfb_unit = npk2::kSfbUnit;

    npk2::static_for<0, {k_substeps}>([&](auto kb_tag) {{
        constexpr int kb = decltype(kb_tag)::value;
        const int a_row0 = q * ({k_tile} / 4) + kb * 8 + c;
        const int a_row1 = (q + 8) * ({k_tile} / 4) + kb * 8 + c;
        const uint32_t a0 = s_a_u32[a_row0];
        const uint32_t a1 = s_a_u32[a_row1];
        const uint32_t a2 = s_a_u32[a_row0 + 4];
        const uint32_t a3 = s_a_u32[a_row1 + 4];

        npk2::static_for<0, {n_atoms}>([&](auto na_tag) {{
            constexpr int na = decltype(na_tag)::value;
            constexpr int call_idx = kb * {n_atoms} + na;
            constexpr int b_lo = (4 * call_idx) * K_STEP;
            constexpr int b_hi = (4 * call_idx + 2) * K_STEP;
            constexpr int wi_lo = (b_lo >> 5) % W_COUNT;
            constexpr int sh_lo = b_lo & 31;
            constexpr int wi_lo_nxt = (wi_lo + 1) % W_COUNT;
            constexpr int wi_hi = (b_hi >> 5) % W_COUNT;
            constexpr int sh_hi = b_hi & 31;
            constexpr int wi_hi_nxt = (wi_hi + 1) % W_COUNT;

            constexpr int max_wi_raw = (b_hi >> 5) + ((sh_hi > 0) ? 1 : 0);
            constexpr int req_stripe = (max_wi_raw < W_COUNT) ? (max_wi_raw >> 2) : (N_STRIPE - 1);
            if constexpr (USE_V8_ALIGNED && npk2::RateTraits<RATE_ID>::kV8Full) {{
                // Load next 32B (2 stripes) when crossing an 8-word boundary, preserving words [8p-2, 8p-1].
                constexpr int pair_idx = req_stripe >> 1;
                if (pair_idx * 2 > loaded_stripe) {{
                    prev6 = win[6];
                    prev7 = win[7];
                    const uint8_t* sp_v8 = wt_ptr + static_cast<int64_t>(pair_idx) * 1024ll + static_cast<int64_t>(lane) * 32ll;
                    npk2::ldg_na_evict_first_v8_b32(sp_v8, win);
                    loaded_stripe = pair_idx * 2 + 1;
                    loaded_pair_base = pair_idx * 8;
                }}
            }} else {{
                ensure_stripe(req_stripe);
            }}

            uint32_t lo0 = read_word(wi_lo);
            uint32_t lo1 = (sh_lo == 0) ? 0u : read_word(wi_lo_nxt);
            uint32_t hi0 = read_word(wi_hi);
            uint32_t hi1 = (sh_hi == 0) ? 0u : read_word(wi_hi_nxt);
            uint32_t w_lo = (sh_lo == 0) ? lo0 : __funnelshift_r(lo0, lo1, sh_lo);
            uint32_t w_hi = (sh_hi == 0) ? hi0 : __funnelshift_r(hi0, hi1, sh_hi);

            uint2 b_reg = npk2::procedural_npk2_decode_8w<RATE_ID, IS_MONOKOR>(
                w_lo, w_hi, hb0_lo, hb1_lo, m_pin, c_pin
            );
            npk2::mxfp8_mma_m16n8k32_packed_scale<kb, 0, 0, 0, false>(
                acc[na][0], acc[na][1], acc[na][2], acc[na][3],
                a0, a1, a2, a3, b_reg.x, b_reg.y, sfa_word, sfb_unit
            );
        }});
    }});
}}
"""


def generate_decode_cuda_source(
    *,
    bit_mode: str = NPK2_LOCKED_MODE,
    use_v8_aligned: bool = False,
) -> str:
    """Generate standalone SM120 CUDA C++ source for ``nvcc -O3 -gencode arch=compute_120a,code=sm_120a`` compilation.

    Includes:
    - ``k_npk2_decode_gemm_m16_k128n64`` / ``k_npk2_decode_gemm_m16_k64n128``:
      single-matrix register-direct decode GEMM with FP16 ``s0`` epilogue.
    - ``k_npk2_decode_fc1_m16``: decoupled ``(r_gate, r_up)`` FC1 with fused
      FP16 ``s0`` + ``SwiGLU_cap10``.
    - ``k_npk2_decode_fc2_m16``: decoupled ``r_down`` FC2 with per-expert FP16
      ``s0_down`` applied strictly before route-weighted output accumulation.
    - ``k_npk2_online_h128_bf16``: online orthonormal ``H128`` FWHT applied after
      FC1 ``SwiGLU_cap10`` (never folded into ``W13`` output rows).
    """
    mode_name = resolve_bit_mode(bit_mode)
    is_mono = "true" if mode_name == "monokor" else "false"
    v8_flag = "true" if use_v8_aligned else "false"
    header = generate_npk2_ptx_cuda_header()
    k128_helper = _emit_cuda_ring_stream_accumulate_body(TILE_K128_N64)
    k64_helper = _emit_cuda_ring_stream_accumulate_body(TILE_K64_N128)

    return f"""{header}
#include <cmath>

namespace npk2_decode {{

static constexpr bool kDefaultMonoKor = {is_mono};
static constexpr bool kDefaultUseV8   = {v8_flag};

__device__ __forceinline__ float swiglu_cap10_f32(float gate, float up, float limit) {{
    float g = fminf(gate, limit);
    float u = fmaxf(-limit, fminf(up, limit));
    float sig = __frcp_rn(1.0f + __expf(-g));
    return (g * sig) * u;
}}

// Stage one M<=16 activation K-tile (K_TILE bytes/row + 4B packed SFA/row) into SMEM.
template <int K_TILE>
__device__ __forceinline__ void stage_activation_tile_m16(
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ a_sfa,
    int m_valid,
    int k_dim,
    int k_tile_idx,
    uint32_t* __restrict__ s_a_u32,
    uint32_t* __restrict__ s_sfa_u32,
    int tid
) {{
    constexpr int V4_PER_ROW = K_TILE / 16;
    constexpr int TOTAL_V4 = 16 * V4_PER_ROW;
    const int k_byte_off = k_tile_idx * K_TILE;
    const int k_blk_off = k_byte_off / 32;
    const int k_blocks = k_dim / 32;

    for (int idx = tid; idx < TOTAL_V4; idx += 128) {{
        int row = idx / V4_PER_ROW;
        int vec = idx % V4_PER_ROW;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < m_valid) {{
            const uint4* src = reinterpret_cast<const uint4*>(
                a_e4m3 + static_cast<int64_t>(row) * k_dim + k_byte_off
            );
            v = src[vec];
        }}
        reinterpret_cast<uint4*>(s_a_u32)[idx] = v;
    }}
    if (tid < 16) {{
        uint32_t sf = 0x7F7F7F7Fu;
        if (tid < m_valid) {{
            const uint8_t* sp = a_sfa + static_cast<int64_t>(tid) * k_blocks + k_blk_off;
            if constexpr (K_TILE == 128) {{
                sf = static_cast<uint32_t>(sp[0])
                   | (static_cast<uint32_t>(sp[1]) << 8)
                   | (static_cast<uint32_t>(sp[2]) << 16)
                   | (static_cast<uint32_t>(sp[3]) << 24);
            }} else {{
                sf = static_cast<uint32_t>(sp[0])
                   | (static_cast<uint32_t>(sp[1]) << 8)
                   | 0x7F7F0000u;
            }}
        }}
        s_sfa_u32[tid] = sf;
    }}
}}

{k128_helper}
{k64_helper}

// Dispatch helper across all 5 constant-U=4096 rates (r20..r40).
template <bool IS_MONOKOR, bool USE_V8_ALIGNED>
__device__ __forceinline__ void dispatch_k128n64_rate(
    int rate_id,
    const uint8_t* __restrict__ expert_base_ptr,
    int64_t wt_linear_idx,
    const uint32_t* __restrict__ s_a_u32,
    const uint32_t* __restrict__ s_sfa_u32,
    int lane, int q, int c,
    uint64_t l2_policy,
    uint32_t hb0_lo, uint32_t hb1_lo, uint32_t m_pin, uint32_t c_pin,
    float acc[8][4]
) {{
    switch (rate_id) {{
        case 0: accumulate_warp_tile_K128xN64<0, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
        case 1: accumulate_warp_tile_K128xN64<1, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
        case 2: accumulate_warp_tile_K128xN64<2, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
        case 3: accumulate_warp_tile_K128xN64<3, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
        default: accumulate_warp_tile_K128xN64<4, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
    }}
}}

template <bool IS_MONOKOR, bool USE_V8_ALIGNED>
__device__ __forceinline__ void dispatch_k64n128_rate(
    int rate_id,
    const uint8_t* __restrict__ expert_base_ptr,
    int64_t wt_linear_idx,
    const uint32_t* __restrict__ s_a_u32,
    const uint32_t* __restrict__ s_sfa_u32,
    int lane, int q, int c,
    uint64_t l2_policy,
    uint32_t hb0_lo, uint32_t hb1_lo, uint32_t m_pin, uint32_t c_pin,
    float acc[16][4]
) {{
    switch (rate_id) {{
        case 0: accumulate_warp_tile_K64xN128<0, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
        case 1: accumulate_warp_tile_K64xN128<1, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
        case 2: accumulate_warp_tile_K64xN128<2, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
        case 3: accumulate_warp_tile_K64xN128<3, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
        default: accumulate_warp_tile_K64xN128<4, IS_MONOKOR, USE_V8_ALIGNED>(expert_base_ptr, wt_linear_idx, s_a_u32, s_sfa_u32, lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
    }}
}}

// Single-matrix register-direct decode GEMM (K128xN64): 4 warps/CTA -> 256 rows/CTA.
template <bool IS_MONOKOR = kDefaultMonoKor, bool USE_V8 = kDefaultUseV8>
__global__ void __launch_bounds__(128, 4) k_npk2_decode_gemm_m16_k128n64(
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ a_sfa,
    const uint8_t* __restrict__ w_pool,
    const __half* __restrict__ s0_fp16,
    float* __restrict__ out_f32,
    int64_t expert_byte_offset,
    int rate_id,
    int m_valid,
    int n_dim,
    int k_dim
) {{
    __shared__ uint32_t s_a_u32[16 * 32];
    __shared__ uint32_t s_sfa_u32[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 2;
    const int c = lane & 3;
    const int n_warp_tile = blockIdx.x * 4 + warp;
    const int n_base = n_warp_tile * 64;
    const bool warp_active = (n_base < n_dim);

    const uint64_t l2_policy = npk2::create_l2_evict_first_policy();
    const uint32_t hb0_lo = npk2::pin_reg(npk2::kHB0Lo, lane);
    const uint32_t hb1_lo = npk2::pin_reg(npk2::kHB1Lo, lane);
    const uint32_t m_pin  = npk2::pin_reg(IS_MONOKOR ? npk2::kMMonoKor : npk2::kMDirect, lane);
    const uint32_t c_pin  = npk2::pin_reg(npk2::kCConst, lane);

    float acc[8][4];
    #pragma unroll
    for (int na = 0; na < 8; ++na) {{
        acc[na][0] = 0.0f; acc[na][1] = 0.0f; acc[na][2] = 0.0f; acc[na][3] = 0.0f;
    }}

    const uint8_t* expert_ptr = w_pool + expert_byte_offset;
    const int k_tiles = k_dim / 128;
    for (int kt = 0; kt < k_tiles; ++kt) {{
        stage_activation_tile_m16<128>(a_e4m3, a_sfa, m_valid, k_dim, kt, s_a_u32, s_sfa_u32, tid);
        __syncthreads();
        if (warp_active) {{
            const int64_t wt_idx = static_cast<int64_t>(n_warp_tile) * k_tiles + kt;
            dispatch_k128n64_rate<IS_MONOKOR, USE_V8>(
                rate_id, expert_ptr, wt_idx, s_a_u32, s_sfa_u32,
                lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc
            );
        }}
        __syncthreads();
    }}

    if (!warp_active) return;

    // Epilogue: apply per-row FP16 s0[n] in FP32.
    // QMMA D mapping: d0=(q, 2c), d1=(q, 2c+1), d2=(q+8, 2c), d3=(q+8, 2c+1).
    #pragma unroll
    for (int na = 0; na < 8; ++na) {{
        const int col0 = n_base + na * 8 + 2 * c;
        const int col1 = col0 + 1;
        const float s0 = __half2float(s0_fp16[col0]);
        const float s1 = __half2float(s0_fp16[col1]);
        if (q < m_valid) {{
            out_f32[static_cast<int64_t>(q) * n_dim + col0] = acc[na][0] * s0;
            out_f32[static_cast<int64_t>(q) * n_dim + col1] = acc[na][1] * s1;
        }}
        if (q + 8 < m_valid) {{
            out_f32[static_cast<int64_t>(q + 8) * n_dim + col0] = acc[na][2] * s0;
            out_f32[static_cast<int64_t>(q + 8) * n_dim + col1] = acc[na][3] * s1;
        }}
    }}
}}

// Single-matrix register-direct decode GEMM (K64xN128 universal TP1/2/4 stride).
template <bool IS_MONOKOR = kDefaultMonoKor, bool USE_V8 = kDefaultUseV8>
__global__ void __launch_bounds__(128, 4) k_npk2_decode_gemm_m16_k64n128(
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ a_sfa,
    const uint8_t* __restrict__ w_pool,
    const __half* __restrict__ s0_fp16,
    float* __restrict__ out_f32,
    int64_t expert_byte_offset,
    int rate_id,
    int m_valid,
    int n_dim,
    int k_dim
) {{
    __shared__ uint32_t s_a_u32[16 * 16];
    __shared__ uint32_t s_sfa_u32[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 2;
    const int c = lane & 3;
    const int n_warp_tile = blockIdx.x * 4 + warp;
    const int n_base = n_warp_tile * 128;
    const bool warp_active = (n_base < n_dim);

    const uint64_t l2_policy = npk2::create_l2_evict_first_policy();
    const uint32_t hb0_lo = npk2::pin_reg(npk2::kHB0Lo, lane);
    const uint32_t hb1_lo = npk2::pin_reg(npk2::kHB1Lo, lane);
    const uint32_t m_pin  = npk2::pin_reg(IS_MONOKOR ? npk2::kMMonoKor : npk2::kMDirect, lane);
    const uint32_t c_pin  = npk2::pin_reg(npk2::kCConst, lane);

    float acc[16][4];
    #pragma unroll
    for (int na = 0; na < 16; ++na) {{
        acc[na][0] = 0.0f; acc[na][1] = 0.0f; acc[na][2] = 0.0f; acc[na][3] = 0.0f;
    }}

    const uint8_t* expert_ptr = w_pool + expert_byte_offset;
    const int k_tiles = k_dim / 64;
    for (int kt = 0; kt < k_tiles; ++kt) {{
        stage_activation_tile_m16<64>(a_e4m3, a_sfa, m_valid, k_dim, kt, s_a_u32, s_sfa_u32, tid);
        __syncthreads();
        if (warp_active) {{
            const int64_t wt_idx = static_cast<int64_t>(n_warp_tile) * k_tiles + kt;
            dispatch_k64n128_rate<IS_MONOKOR, USE_V8>(
                rate_id, expert_ptr, wt_idx, s_a_u32, s_sfa_u32,
                lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc
            );
        }}
        __syncthreads();
    }}

    if (!warp_active) return;

    #pragma unroll
    for (int na = 0; na < 16; ++na) {{
        const int col0 = n_base + na * 8 + 2 * c;
        const int col1 = col0 + 1;
        const float s0 = __half2float(s0_fp16[col0]);
        const float s1 = __half2float(s0_fp16[col1]);
        if (q < m_valid) {{
            out_f32[static_cast<int64_t>(q) * n_dim + col0] = acc[na][0] * s0;
            out_f32[static_cast<int64_t>(q) * n_dim + col1] = acc[na][1] * s1;
        }}
        if (q + 8 < m_valid) {{
            out_f32[static_cast<int64_t>(q + 8) * n_dim + col0] = acc[na][2] * s0;
            out_f32[static_cast<int64_t>(q + 8) * n_dim + col1] = acc[na][3] * s1;
        }}
    }}
}}

// Fused decoupled FC1 decode (r_gate != r_up supported, QMMA -> FP16 s0 -> SwiGLU_cap10).
template <bool IS_MONOKOR = kDefaultMonoKor, bool USE_V8 = kDefaultUseV8>
__global__ void __launch_bounds__(128, 4) k_npk2_decode_fc1_m16(
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ a_sfa,
    const uint8_t* __restrict__ gate_pool,
    const uint8_t* __restrict__ up_pool,
    const uint8_t* __restrict__ expert_rates_u8,    // [E, 3]
    const int64_t* __restrict__ expert_offsets_i64, // [E, 3] 64-bit byte offsets
    const __half* __restrict__ s0_fc1_fp16,         // [E, 2*I] ([gate | up])
    const int32_t* __restrict__ active_experts,     // [num_slots]
    const int32_t* __restrict__ active_counts,      // [num_slots]
    float* __restrict__ inter_out_f32,              // [num_slots, 16, I]
    int inter_dim,
    int hidden_dim,
    float swiglu_limit
) {{
    __shared__ uint32_t s_a_u32[16 * 32];
    __shared__ uint32_t s_sfa_u32[16];

    const int slot = blockIdx.y;
    const int expert = active_experts[slot];
    const int m_valid = active_counts[slot];
    if (expert < 0 || m_valid <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 2;
    const int c = lane & 3;
    const int n_warp_tile = blockIdx.x * 4 + warp;
    const int n_base = n_warp_tile * 64;
    const bool warp_active = (n_base < inter_dim);

    const int r_gate = static_cast<int>(expert_rates_u8[expert * 3 + 0]);
    const int r_up   = static_cast<int>(expert_rates_u8[expert * 3 + 1]);
    const uint8_t* gate_ptr = gate_pool + expert_offsets_i64[expert * 3 + 0];
    const uint8_t* up_ptr   = up_pool   + expert_offsets_i64[expert * 3 + 1];

    const uint64_t l2_policy = npk2::create_l2_evict_first_policy();
    const uint32_t hb0_lo = npk2::pin_reg(npk2::kHB0Lo, lane);
    const uint32_t hb1_lo = npk2::pin_reg(npk2::kHB1Lo, lane);
    const uint32_t m_pin  = npk2::pin_reg(IS_MONOKOR ? npk2::kMMonoKor : npk2::kMDirect, lane);
    const uint32_t c_pin  = npk2::pin_reg(npk2::kCConst, lane);

    float acc_g[8][4];
    float acc_u[8][4];
    #pragma unroll
    for (int na = 0; na < 8; ++na) {{
        acc_g[na][0] = 0.0f; acc_g[na][1] = 0.0f; acc_g[na][2] = 0.0f; acc_g[na][3] = 0.0f;
        acc_u[na][0] = 0.0f; acc_u[na][1] = 0.0f; acc_u[na][2] = 0.0f; acc_u[na][3] = 0.0f;
    }}

    const int k_tiles = hidden_dim / 128;
    const uint8_t* a_slot = a_e4m3 + static_cast<int64_t>(slot) * 16ll * hidden_dim;
    const uint8_t* sfa_slot = a_sfa + static_cast<int64_t>(slot) * 16ll * (hidden_dim / 32);

    // Single K-sweep over SMEM activation tiles feeding decoupled r_gate and r_up decoders.
    for (int kt = 0; kt < k_tiles; ++kt) {{
        stage_activation_tile_m16<128>(a_slot, sfa_slot, m_valid, hidden_dim, kt, s_a_u32, s_sfa_u32, tid);
        __syncthreads();
        if (warp_active) {{
            const int64_t wt_idx = static_cast<int64_t>(n_warp_tile) * k_tiles + kt;
            dispatch_k128n64_rate<IS_MONOKOR, USE_V8>(
                r_gate, gate_ptr, wt_idx, s_a_u32, s_sfa_u32,
                lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc_g
            );
            dispatch_k128n64_rate<IS_MONOKOR, USE_V8>(
                r_up, up_ptr, wt_idx, s_a_u32, s_sfa_u32,
                lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc_u
            );
        }}
        __syncthreads();
    }}

    if (!warp_active) return;

    const __half* s0_g = s0_fc1_fp16 + static_cast<int64_t>(expert) * (2ll * inter_dim);
    const __half* s0_u = s0_g + inter_dim;
    float* out_slot = inter_out_f32 + static_cast<int64_t>(slot) * 16ll * inter_dim;

    #pragma unroll
    for (int na = 0; na < 8; ++na) {{
        const int col0 = n_base + na * 8 + 2 * c;
        const int col1 = col0 + 1;
        const float sg0 = __half2float(s0_g[col0]);
        const float sg1 = __half2float(s0_g[col1]);
        const float su0 = __half2float(s0_u[col0]);
        const float su1 = __half2float(s0_u[col1]);
        if (q < m_valid) {{
            out_slot[static_cast<int64_t>(q) * inter_dim + col0] =
                swiglu_cap10_f32(acc_g[na][0] * sg0, acc_u[na][0] * su0, swiglu_limit);
            out_slot[static_cast<int64_t>(q) * inter_dim + col1] =
                swiglu_cap10_f32(acc_g[na][1] * sg1, acc_u[na][1] * su1, swiglu_limit);
        }}
        if (q + 8 < m_valid) {{
            out_slot[static_cast<int64_t>(q + 8) * inter_dim + col0] =
                swiglu_cap10_f32(acc_g[na][2] * sg0, acc_u[na][2] * su0, swiglu_limit);
            out_slot[static_cast<int64_t>(q + 8) * inter_dim + col1] =
                swiglu_cap10_f32(acc_g[na][3] * sg1, acc_u[na][3] * su1, swiglu_limit);
        }}
    }}
}}

// Online orthonormal H128 FWHT applied after FC1 SwiGLU_cap10 (before W2 input quantization).
__global__ void k_npk2_online_h128_f32(
    float* __restrict__ data,
    int num_rows,
    int inter_dim
) {{
    const int blk_per_row = inter_dim / 128;
    const int blk_global = blockIdx.x;
    const int row = blk_global / blk_per_row;
    const int blk = blk_global % blk_per_row;
    if (row >= num_rows) return;

    __shared__ float smem[128];
    const int tid = threadIdx.x; // 128 threads
    float* row_ptr = data + static_cast<int64_t>(row) * inter_dim + blk * 128;
    smem[tid] = row_ptr[tid];
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 128; step <<= 1) {{
        int partner = tid ^ step;
        float a = smem[tid];
        float b = smem[partner];
        float v = (tid < partner) ? (a + b) : (b - a);
        __syncthreads();
        smem[tid] = v;
        __syncthreads();
    }}
    row_ptr[tid] = smem[tid] * 0.08838834764831845f; // 1 / sqrt(128)
}}

// Decoupled FC2 decode (per-expert FP16 s0_down applied strictly BEFORE route-weighted expert sum).
template <bool IS_MONOKOR = kDefaultMonoKor, bool USE_V8 = kDefaultUseV8, bool USE_K128 = true>
__global__ void __launch_bounds__(128, 4) k_npk2_decode_fc2_m16(
    const uint8_t* __restrict__ inter_e4m3,
    const uint8_t* __restrict__ inter_sfa,
    const uint8_t* __restrict__ down_pool,
    const uint8_t* __restrict__ expert_rates_u8,    // [E, 3]
    const int64_t* __restrict__ expert_offsets_i64, // [E, 3] 64-bit byte offsets
    const __half* __restrict__ s0_fc2_fp16,         // [E, H]
    const int32_t* __restrict__ active_experts,     // [num_slots]
    const int32_t* __restrict__ active_counts,      // [num_slots]
    const int32_t* __restrict__ slot_token_ids,     // [num_slots, 16]
    const float* __restrict__ slot_route_weights,   // [num_slots, 16]
    float* __restrict__ moe_accum_f32,              // [M, H] (shared H512^T + down_svh + sidecar follow in PostFFN)
    int hidden_dim,
    int inter_dim
) {{
    constexpr int K_TILE  = USE_K128 ? 128 : 64;
    constexpr int N_WARP  = USE_K128 ? 64 : 128;
    constexpr int N_ATOMS = USE_K128 ? 8 : 16;

    __shared__ uint32_t s_a_u32[16 * (K_TILE / 4)];
    __shared__ uint32_t s_sfa_u32[16];

    const int slot = blockIdx.y;
    const int expert = active_experts[slot];
    const int m_valid = active_counts[slot];
    if (expert < 0 || m_valid <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 2;
    const int c = lane & 3;
    const int n_warp_tile = blockIdx.x * 4 + warp;
    const int n_base = n_warp_tile * N_WARP;
    const bool warp_active = (n_base < hidden_dim);

    const int r_down = static_cast<int>(expert_rates_u8[expert * 3 + 2]);
    const uint8_t* down_ptr = down_pool + expert_offsets_i64[expert * 3 + 2];

    const uint64_t l2_policy = npk2::create_l2_evict_first_policy();
    const uint32_t hb0_lo = npk2::pin_reg(npk2::kHB0Lo, lane);
    const uint32_t hb1_lo = npk2::pin_reg(npk2::kHB1Lo, lane);
    const uint32_t m_pin  = npk2::pin_reg(IS_MONOKOR ? npk2::kMMonoKor : npk2::kMDirect, lane);
    const uint32_t c_pin  = npk2::pin_reg(npk2::kCConst, lane);

    float acc[N_ATOMS][4];
    #pragma unroll
    for (int na = 0; na < N_ATOMS; ++na) {{
        acc[na][0] = 0.0f; acc[na][1] = 0.0f; acc[na][2] = 0.0f; acc[na][3] = 0.0f;
    }}

    const int k_tiles = inter_dim / K_TILE;
    const uint8_t* a_slot = inter_e4m3 + static_cast<int64_t>(slot) * 16ll * inter_dim;
    const uint8_t* sfa_slot = inter_sfa + static_cast<int64_t>(slot) * 16ll * (inter_dim / 32);

    for (int kt = 0; kt < k_tiles; ++kt) {{
        stage_activation_tile_m16<K_TILE>(a_slot, sfa_slot, m_valid, inter_dim, kt, s_a_u32, s_sfa_u32, tid);
        __syncthreads();
        if (warp_active) {{
            const int64_t wt_idx = static_cast<int64_t>(n_warp_tile) * k_tiles + kt;
            if constexpr (USE_K128) {{
                dispatch_k128n64_rate<IS_MONOKOR, USE_V8>(
                    r_down, down_ptr, wt_idx, s_a_u32, s_sfa_u32,
                    lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc
                );
            }} else {{
                dispatch_k64n128_rate<IS_MONOKOR, USE_V8>(
                    r_down, down_ptr, wt_idx, s_a_u32, s_sfa_u32,
                    lane, q, c, l2_policy, hb0_lo, hb1_lo, m_pin, c_pin, acc
                );
            }}
        }}
        __syncthreads();
    }}

    if (!warp_active) return;

    const __half* s0_d = s0_fc2_fp16 + static_cast<int64_t>(expert) * hidden_dim;
    const int32_t* tok_slot = slot_token_ids + static_cast<int64_t>(slot) * 16ll;
    const float* w_slot = slot_route_weights + static_cast<int64_t>(slot) * 16ll;

    const int tok0 = (q < m_valid) ? tok_slot[q] : -1;
    const int tok1 = (q + 8 < m_valid) ? tok_slot[q + 8] : -1;
    const float rw0 = (tok0 >= 0) ? w_slot[q] : 0.0f;
    const float rw1 = (tok1 >= 0) ? w_slot[q + 8] : 0.0f;

    #pragma unroll
    for (int na = 0; na < N_ATOMS; ++na) {{
        const int col0 = n_base + na * 8 + 2 * c;
        const int col1 = col0 + 1;
        const float sd0 = __half2float(s0_d[col0]);
        const float sd1 = __half2float(s0_d[col1]);
        if (tok0 >= 0) {{
            atomicAdd(&moe_accum_f32[static_cast<int64_t>(tok0) * hidden_dim + col0], (acc[na][0] * sd0) * rw0);
            atomicAdd(&moe_accum_f32[static_cast<int64_t>(tok0) * hidden_dim + col1], (acc[na][1] * sd1) * rw0);
        }}
        if (tok1 >= 0) {{
            atomicAdd(&moe_accum_f32[static_cast<int64_t>(tok1) * hidden_dim + col0], (acc[na][2] * sd0) * rw1);
            atomicAdd(&moe_accum_f32[static_cast<int64_t>(tok1) * hidden_dim + col1], (acc[na][3] * sd1) * rw1);
        }}
    }}
}}

}}  // namespace npk2_decode
"""
