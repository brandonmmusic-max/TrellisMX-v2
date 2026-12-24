# SPDX-License-Identifier: Apache-2.0
"""SM120 (sm_120a) CuTe-DSL inline PTX intrinsics and CPU/CUDA references for TrellisMX v2.

Implements the frozen ``trellismx.v2.procedural-npk2.v3`` (``procedural-npk2`` /
``UTCVQ2-E4M3``) low-level SM120 primitives:

- ``mxfp8_mma_m16n8k32_packed_scale``: block-scaled ``mxf8f6f4`` warp MMA with
  explicit compile-time ``{bid_a, tid_a, bid_b, tid_b}`` selectors in ``0..3``,
  ``has_side_effects=True`` to prevent LLVM/ptxas hoisting across decode loops
  and register-spill cliffs, and an optional ``bar.warp.sync`` scheduling fence.
- Verified SM120 streaming load wrappers:
  - ``create_l2_evict_first_policy`` / ``create_l2_evict_normal_policy``
  - ``ldg_na_cache_hint_v4_u32`` (128-bit ``ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32``,
    14 GPRs via uniform descriptor ``UR``, 16-byte aligned across all 5 rates)
  - ``ldg_na_cache_hint_u32`` (32-bit streaming scalar load with L2 cache hint)
  - ``ldg_na_evict_first_v8_b32`` (256-bit ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32``,
    restricted to 32-byte-aligned addresses; 128-bit ``.L2::evict_first.v4.u32`` is
    rejected by ``ptxas 13.2`` and never emitted)
- ``pin_reg``: pins loop-invariant 32-bit constants into GPRs via
  ``lop3.b32 dst, val, lane, 0, 0xf0`` so ``ptxas`` emits zero ``MOV R, UR``
  instructions inside hot K-loops.
- ``procedural_npk2_decode_8w``: parameterized 8-weight register-direct E4M3
  decoder supporting locked primary ``direct`` (``bit_mode = 0``,
  ``utcvq2-direct-u4096``) and reference ``monokor`` (``bit_mode = 1``) with
  frozen constants ``M_CONST = 0x61C86A4D``, ``C_CONST = 0x85EBCA6B``,
  ``LAYOUT_VERSION = "trle-v1"``, and ``PAL_HB16`` across all five
  constant-``U=4096`` rates (``r20``..``r40``, ``L = 16..20``, ``k_step = 4..8``).
  Legacy direct multiplier ``0x85EBCA6B`` remains supported via explicit override.
- Time-reversed little-endian circular bit-ring (``v2-le``) extraction helpers
  using ``shf.r.wrap.b32`` with shift ``(t' * k_step) & 31`` (strictly in
  ``0..31``, eliminating shift-by-32 wrap hazards).
- Standalone CUDA C++ device header emitter and exact Python reference oracle
  functions for cross-checking every state and ring bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
import torch

try:
    import cutlass
    from cutlass import Float32, Int32, Int64, Uint32, Uint64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    HAS_CUTLASS_DSL = True
except ImportError:  # pragma: no cover - CPU-only environment fallback
    cutlass = None  # type: ignore[assignment]
    Float32 = Int32 = Int64 = Uint32 = Uint64 = object  # type: ignore[assignment,misc]
    llvm = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    HAS_CUTLASS_DSL = False

    def dsl_user_op(fn):  # type: ignore[misc]
        return fn


__all__ = [
    "BIT_MODE_DIRECT",
    "BIT_MODE_MONOKOR",
    "HAS_CUTLASS_DSL",
    "HB0_HI",
    "HB0_LO",
    "HB1_HI",
    "HB1_LO",
    "NPK2_BIT_MODE",
    "NPK2_C_CONST",
    "NPK2_CODEC_VARIANT",
    "NPK2_LAYOUT_VERSION",
    "NPK2_LOCKED_MODE",
    "NPK2_M_CONST",
    "NPK2_M_DIRECT",
    "NPK2_M_LEGACY_DIRECT",
    "NPK2_M_MONOKOR",
    "NPK2_RATE_SPECS",
    "NPK2_SCHEMA_VERSION",
    "NPK2_SFB_UNIT_U32",
    "NPK2_TILE_STEPS",
    "NPK2_TILE_WEIGHTS",
    "PAL_HB16",
    "RateSpec",
    "bar_warp_sync",
    "cp_async_bulk_wait_group_0",
    "create_l2_evict_first_policy",
    "create_l2_evict_normal_policy",
    "decode_ring_v2_le_cpu",
    "decode_word_direct_cpu",
    "decode_word_monokor_cpu",
    "decode_word_pair_cpu",
    "e4m3_byte_to_f32_table",
    "e4m3_bytes_to_f32_cpu",
    "extract_ring_windows_v2_le_cpu",
    "generate_npk2_ptx_cuda_header",
    "get_rate_spec",
    "ldg_na_cache_hint_u32",
    "ldg_na_cache_hint_v4_u32",
    "ldg_na_evict_first_v8_b32",
    "mxfp8_mma_m16n8k32_packed_scale",
    "pack_canonical_bits_to_v2_le_u32",
    "pdl_launch_dependents",
    "pdl_wait",
    "pin_reg",
    "procedural_npk2_decode_8w",
    "procedural_npk2_decode_8w_cpu",
    "resolve_bit_mode",
    "resolve_rate_id",
    "setmaxnreg_dec_aligned",
    "setmaxnreg_inc_aligned",
    "shf_r_wrap_b32",
    "warp_sched_fence",
]

# --------------------------------------------------------------------------- #
# Frozen TrellisMX v2 (procedural-npk2) codec constants (sourced from encoder/npk2_spec.py)
# --------------------------------------------------------------------------- #

try:
    from encoder import npk2_spec as _npk2_spec
except ImportError:  # pragma: no cover - standalone import outside repo root
    import pathlib as _pathlib
    import sys as _sys

    _repo_root = str(_pathlib.Path(__file__).resolve().parent.parent)
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)
    try:
        from encoder import npk2_spec as _npk2_spec
    except ImportError:  # pragma: no cover
        _npk2_spec = None  # type: ignore[assignment]

NPK2_SCHEMA_VERSION: str = (
    _npk2_spec.SCHEMA_VERSION if _npk2_spec is not None else "trellismx.v2.procedural-npk2.v3"
)
NPK2_CODEC_VARIANT: str = (
    _npk2_spec.CODEC_VARIANT if _npk2_spec is not None else "utcvq2-direct-u4096"
)
NPK2_LAYOUT_VERSION: str = (
    _npk2_spec.LAYOUT_VERSION if _npk2_spec is not None else "trle-v1"
)
NPK2_LOCKED_MODE: Literal["direct", "monokor"] = (
    _npk2_spec.LOCKED_MODE if _npk2_spec is not None else "direct"
)  # type: ignore[assignment]
NPK2_TILE_WEIGHTS: int = _npk2_spec.TILE_WEIGHTS if _npk2_spec is not None else 256
NPK2_TILE_STEPS: int = _npk2_spec.TILE_STEPS if _npk2_spec is not None else 128
NPK2_STATE_BITS: int = _npk2_spec.STATE_BITS if _npk2_spec is not None else 12
NPK2_STATE_COUNT: int = (
    _npk2_spec.U_STATES if _npk2_spec is not None else (1 << NPK2_STATE_BITS)
)  # Constant U = 4096 across all 5 rates
NPK2_SFB_UNIT_EXPONENT: int = 127
NPK2_SFB_UNIT_U32: int = 0x7F7F7F7F

# Matches spec/npk2_lock.json and encoder/npk2_spec.py: 0 = direct (locked), 1 = monokor.
BIT_MODE_DIRECT: int = _npk2_spec.BIT_MODE_DIRECT if _npk2_spec is not None else 0
BIT_MODE_MONOKOR: int = _npk2_spec.BIT_MODE_MONOKOR if _npk2_spec is not None else 1
NPK2_BIT_MODE: int = _npk2_spec.BIT_MODE if _npk2_spec is not None else BIT_MODE_DIRECT

NPK2_C_CONST: int = _npk2_spec.C_CONST if _npk2_spec is not None else 0x85EBCA6B
NPK2_M_CONST: int = _npk2_spec.M_CONST if _npk2_spec is not None else 0x61C86A4D
NPK2_M_MONOKOR: int = (
    _npk2_spec.M_CONST_MONOKOR if _npk2_spec is not None else 0x61C86A4D
)
NPK2_M_DIRECT: int = NPK2_M_CONST
NPK2_M_LEGACY_DIRECT: int = (
    _npk2_spec.M_CONST_LEGACY_DIRECT if _npk2_spec is not None else 0x85EBCA6B
)

# 16-entry inverse-CDF half-binade E4M3 palette (all entries <= 0x20 < 0x80).
PAL_HB16: tuple[int, ...] = (
    tuple(_npk2_spec.PAL_HB16)
    if _npk2_spec is not None
    else (
        0x00,
        0x04,
        0x04,
        0x08,
        0x0C,
        0x0C,
        0x10,
        0x10,
        0x14,
        0x14,
        0x18,
        0x18,
        0x18,
        0x1C,
        0x1C,
        0x20,
    )
)

# Little-endian packed 32-bit register immediates for prmt.b32 sign-extend LUT.
HB0_LO: int = _npk2_spec.HB0_LO if _npk2_spec is not None else 0x08040400
HB0_HI: int = _npk2_spec.HB0_HI if _npk2_spec is not None else 0x10100C0C
HB1_LO: int = _npk2_spec.HB1_LO if _npk2_spec is not None else 0x18181414
HB1_HI: int = _npk2_spec.HB1_HI if _npk2_spec is not None else 0x201C1C18

assert (
    HB0_LO == PAL_HB16[0] | (PAL_HB16[1] << 8) | (PAL_HB16[2] << 16) | (PAL_HB16[3] << 24)
)
assert (
    HB0_HI == PAL_HB16[4] | (PAL_HB16[5] << 8) | (PAL_HB16[6] << 16) | (PAL_HB16[7] << 24)
)
assert (
    HB1_LO == PAL_HB16[8] | (PAL_HB16[9] << 8) | (PAL_HB16[10] << 16) | (PAL_HB16[11] << 24)
)
assert (
    HB1_HI
    == PAL_HB16[12] | (PAL_HB16[13] << 8) | (PAL_HB16[14] << 16) | (PAL_HB16[15] << 24)
)


@dataclass(frozen=True)
class RateSpec:
    """Geometry of one rate in the 5-rate constant-U=4096 procedural-npk2 menu."""

    rate_id: int
    name: str
    bpw: float
    k_step: int
    window_l: int
    ring_bits: int
    tile_bytes: int
    tile_u32: int
    supports_v8_full: bool

    @property
    def mask_l(self) -> int:
        return (1 << self.window_l) - 1

    @property
    def stripes_16b(self) -> int:
        return self.tile_bytes // 16


NPK2_RATE_SPECS: tuple[RateSpec, ...] = (
    RateSpec(0, "r20", 2.0, 4, 16, 512, 64, 16, True),
    RateSpec(1, "r25", 2.5, 5, 17, 640, 80, 20, False),
    RateSpec(2, "r30", 3.0, 6, 18, 768, 96, 24, True),
    RateSpec(3, "r35", 3.5, 7, 19, 896, 112, 28, False),
    RateSpec(4, "r40", 4.0, 8, 20, 1024, 128, 32, True),
)

_RATE_BY_NAME: dict[str, RateSpec] = {s.name: s for s in NPK2_RATE_SPECS}


def resolve_rate_id(rate_id: int | str) -> int:
    """Normalize a rate identifier (``0..4`` or ``'r20'..'r40'``) to integer ``0..4``."""
    if isinstance(rate_id, str):
        key = rate_id.strip().lower()
        if key not in _RATE_BY_NAME:
            raise ValueError(f"unsupported procedural-npk2 rate {rate_id!r}")
        return _RATE_BY_NAME[key].rate_id
    if isinstance(rate_id, bool) or not isinstance(rate_id, int):
        raise TypeError(f"rate_id must be int or str; got {type(rate_id).__name__}")
    if not (0 <= rate_id < len(NPK2_RATE_SPECS)):
        raise ValueError(f"rate_id must be in 0..4; got {rate_id}")
    return rate_id


def get_rate_spec(rate_id: int | str) -> RateSpec:
    """Return the frozen ``RateSpec`` for a rate code or name."""
    return NPK2_RATE_SPECS[resolve_rate_id(rate_id)]


def resolve_bit_mode(mode: int | str) -> Literal["monokor", "direct"]:
    """Normalize byte-to-E4M3 mode to ``'monokor'`` or ``'direct'``."""
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key in ("monokor", "mono", "utcvq2-monokor"):
            return "monokor"
        if key in ("direct", "dir", "utcvq2-direct"):
            return "direct"
        raise ValueError(f"unsupported procedural-npk2 bit mode {mode!r}")
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise TypeError(f"mode must be int or str; got {type(mode).__name__}")
    if mode == BIT_MODE_MONOKOR:
        return "monokor"
    if mode == BIT_MODE_DIRECT:
        return "direct"
    raise ValueError(f"unsupported procedural-npk2 bit mode id {mode}")


def _require_cutlass_dsl() -> None:
    if not HAS_CUTLASS_DSL:  # pragma: no cover
        raise RuntimeError(
            "nvidia-cutlass-dsl is required to trace CuTe-DSL PTX intrinsics"
        )


# --------------------------------------------------------------------------- #
# CuTe-DSL SM120 PTX Intrinsics
# --------------------------------------------------------------------------- #


@dsl_user_op
def bar_warp_sync(mask: int = 0xFFFFFFFF, *, loc=None, ip=None) -> None:
    """Emit ``bar.warp.sync`` with a compile-time lane mask."""
    _require_cutlass_dsl()
    llvm.inline_asm(
        None,
        [],
        f"bar.warp.sync {int(mask) & 0xFFFFFFFF:#x};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def warp_sched_fence(*, loc=None, ip=None) -> None:
    """Scheduling barrier preventing LLVM/ptxas code motion across decode/QMMA groups."""
    _require_cutlass_dsl()
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def setmaxnreg_inc_aligned(reg_count: int, *, loc=None, ip=None) -> None:
    """Warpgroup CTA-prologue register increase (must precede any early-exit check)."""
    _require_cutlass_dsl()
    regs = int(reg_count)
    if regs < 24 or regs > 256 or (regs % 8) != 0:
        raise ValueError(
            f"SM120 setmaxnreg.inc requires multiple of 8 in [24, 256]; got {regs}"
        )
    llvm.inline_asm(
        None,
        [],
        f"setmaxnreg.inc.sync.aligned.u32 {regs};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def setmaxnreg_dec_aligned(reg_count: int, *, loc=None, ip=None) -> None:
    """Warpgroup CTA-prologue register decrease (must precede any early-exit check)."""
    _require_cutlass_dsl()
    regs = int(reg_count)
    if regs < 24 or regs > 256 or (regs % 8) != 0:
        raise ValueError(
            f"SM120 setmaxnreg.dec requires multiple of 8 in [24, 256]; got {regs}"
        )
    llvm.inline_asm(
        None,
        [],
        f"setmaxnreg.dec.sync.aligned.u32 {regs};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_bulk_wait_group_0(*, loc=None, ip=None) -> None:
    """Drain all in-flight TMA bulk transfers before launching PDL dependents."""
    _require_cutlass_dsl()
    llvm.inline_asm(
        None,
        [],
        "cp.async.bulk.wait_group 0;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pdl_wait(*, loc=None, ip=None) -> None:
    """SM120 Programmatic Dependent Launch consumer wait."""
    _require_cutlass_dsl()
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pdl_launch_dependents(*, loc=None, ip=None) -> None:
    """SM120 Programmatic Dependent Launch producer release."""
    _require_cutlass_dsl()
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mxfp8_mma_m16n8k32_packed_scale(
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    sfa: Uint32,
    sfb: Uint32,
    bid_a: int = 0,
    tid_a: int = 0,
    bid_b: int = 0,
    tid_b: int = 0,
    *,
    warp_fence: bool = False,
    loc=None,
    ip=None,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """SM120 block-scaled QMMA ``m16n8k32`` E4M3/E4M3 with packed 4-way UE8M0 selectors.

    Properties verified on SM120 silicon:
    - All 16 combinations of ``(bid_a, tid_b) in {0..3} x {0..3}`` (and general
      ``{bid_a, tid_a, bid_b, tid_b} in {0, 1, 2, 3}``) emit exact
      ``QMMA.SF.16832.F32.E4M3.E4M3.E8`` with zero mismatches.
    - ``has_side_effects=True`` is mandatory so LLVM/ptxas cannot hoist decoded
      B-operands or sink MMAs across K-loop iterations, preventing the register-spill
      cliff present when ``has_side_effects=False``.
    - Passing ``warp_fence=True`` prepends ``bar.warp.sync 0xffffffff;`` inside
      the inline PTX block to bound instruction reordering around fused decode+MMA.
    """
    _require_cutlass_dsl()
    ba = int(bid_a)
    ta = int(tid_a)
    bb = int(bid_b)
    tb = int(tid_b)
    for name, val in (
        ("bid_a", ba),
        ("tid_a", ta),
        ("bid_b", bb),
        ("tid_b", tb),
    ):
        if val not in (0, 1, 2, 3):
            raise ValueError(f"{name} must be in {{0, 1, 2, 3}}; got {val}")

    fence_prefix = "bar.warp.sync 0xffffffff;\n        " if warp_fence else ""
    asm = f"""
        {fence_prefix}mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
        {{$0, $1, $2, $3}},
        {{$4, $5, $6, $7}},
        {{$8, $9}},
        {{$0, $1, $2, $3}},
        {{$10}},
        {{{ba}, {ta}}},
        {{$11}},
        {{{bb}, {tb}}};
        """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Uint32(sfa).ir_value(loc=loc, ip=ip),
            Uint32(sfb).ir_value(loc=loc, ip=ip),
            Float32(d0).ir_value(loc=loc, ip=ip),
            Float32(d1).ir_value(loc=loc, ip=ip),
            Float32(d2).ir_value(loc=loc, ip=ip),
            Float32(d3).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=f,=f,=f,=f,r,r,r,r,r,r,r,r,0,1,2,3",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def create_l2_evict_first_policy(*, loc=None, ip=None) -> Uint64:
    """Create a 64-bit L2 evict-first cache descriptor hoisted into uniform registers (UR)."""
    _require_cutlass_dsl()
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def create_l2_evict_normal_policy(*, loc=None, ip=None) -> Uint64:
    """Create a 64-bit L2 evict-normal cache descriptor for multi-pass weight reuse."""
    _require_cutlass_dsl()
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_normal.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldg_na_cache_hint_v4_u32(
    base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """128-bit streaming global load: ``ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32``.

    Verified on SM120 (``ptxas 13.2``): lowers to ``LDG.E.NA.128.CONSTANT desc[UR]``
    using 14 GPRs (zero GPR overhead relative to ``__ldcs``) and works cleanly on
    all 16-byte-aligned tile rates including ``r25`` (80 B) and ``r35`` (112 B).
    """
    _require_cutlass_dsl()
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def ldg_na_cache_hint_u32(
    base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None
) -> Uint32:
    """32-bit streaming global load: ``ld.global.nc.L1::no_allocate.L2::cache_hint.u32``."""
    _require_cutlass_dsl()
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(base_ptr).ir_value(loc=loc, ip=ip),
                Uint64(cache_policy).ir_value(loc=loc, ip=ip),
            ],
            "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 $0, [$1], $2;",
            "=r,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldg_na_evict_first_v8_b32(
    base_ptr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    """256-bit streaming global load: ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32``.

    Caller MUST guarantee 32-byte alignment of ``base_ptr`` (valid for 32-byte-aligned
    stripes of ``r20``=64B, ``r30``=96B, ``r40``=128B, or aligned leading pairs of
    16B stripes; never use on odd 16B-aligned tiles of ``r25``=80B or ``r35``=112B).
    Lowers on SM120 to ``LDG.E.NA.EFL2.256.CONSTANT``.
    """
    _require_cutlass_dsl()
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [idx], loc=loc, ip=ip))
        for idx in range(8)
    )  # type: ignore[return-value]


@dsl_user_op
def pin_reg(value: Uint32, lane: Int32, *, loc=None, ip=None) -> Uint32:
    """Pin a 32-bit constant into a thread GPR once outside the K-loop.

    Uses ``lop3.b32 dst, val, lane, 0, 0xf0`` (identity on ``val`` with a false
    lane dependency) so ``ptxas`` materializes the constant in a GPR once in the
    prologue and emits zero ``MOV R, UR`` instructions inside the hot loop.
    """
    _require_cutlass_dsl()
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(value).ir_value(loc=loc, ip=ip),
                Int32(lane).ir_value(loc=loc, ip=ip),
            ],
            "lop3.b32 $0, $1, $2, 0, 0xf0;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shf_r_wrap_b32(
    lo: Uint32, hi: Uint32, shift: Uint32, *, loc=None, ip=None
) -> Uint32:
    """Funnel shift right ``(hi:lo) >> (shift & 31)`` for v2-le bit-ring extraction."""
    _require_cutlass_dsl()
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(lo).ir_value(loc=loc, ip=ip),
                Uint32(hi).ir_value(loc=loc, ip=ip),
                Uint32(shift).ir_value(loc=loc, ip=ip),
            ],
            "shf.r.wrap.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _build_decode_8w_ptx(
    rate_spec: RateSpec,
    mode_name: Literal["monokor", "direct"],
    *,
    pinned_constants: bool,
    m_const: int | None = None,
) -> str:
    """Build SM120 inline PTX for 8-weight ``procedural-npk2`` decode.

    Inputs:
      ``$2 = w_lo`` (contains step pair ``s0`` at bits ``[L-1:0]`` and ``s1`` at ``[L+k-1:k]``)
      ``$3 = w_hi`` (contains step pair ``s2`` at bits ``[L-1:0]`` and ``s3`` at ``[L+k-1:k]``)
      Optional pinned GPRs when ``pinned_constants=True``:
      ``$4 = hb0_lo``, ``$5 = hb1_lo``, ``$6 = m_const``, ``$7 = c_const``.
    Outputs:
      ``$0 = b0`` (4 packed E4M3 weights from ``s0, s1`` in bytes 0..3)
      ``$1 = b1`` (4 packed E4M3 weights from ``s2, s3`` in bytes 0..3)
    """
    mask_hex = f"{rate_spec.mask_l:#x}"
    k_step = rate_spec.k_step
    resolved_m = NPK2_M_CONST if m_const is None else (int(m_const) & 0xFFFFFFFF)
    m_imm = f"{resolved_m:#010x}"
    c_imm = f"{NPK2_C_CONST:#010x}"

    if pinned_constants:
        setup = ""
        hb0l_reg, hb1l_reg, m_reg, c_reg = "$4", "$5", "$6", "$7"
    else:
        setup = f"""
            .reg .b32 hb0l, hb1l, M, C;
            mov.b32 hb0l, {HB0_LO:#010x};
            mov.b32 hb1l, {HB1_LO:#010x};
            mov.b32 M, {m_imm};
            mov.b32 C, {c_imm};
        """
        hb0l_reg, hb1l_reg, m_reg, c_reg = "hb0l", "hb1l", "M", "C"

    def _map4_block(sa: str, sb: str, dst: str) -> str:
        if mode_name == "monokor":
            fold_block = """
                prmt.b32 sm, ha, hb, 0xFEBA;
                shr.u32 u1, u, 1;
                lop3.b32 x, u1, sm, 0x80808080, 0x63;
            """
        else:
            fold_block = """
                mov.b32 x, u;
            """
        return f"""
            mad.lo.u32 ha, {sa}, {m_reg}, {c_reg};
            mad.lo.u32 hb, {sb}, {m_reg}, {c_reg};
            prmt.b32 u, ha, hb, 0x7632;
            {fold_block}
            and.b32 t0, x, 0x3C3C3C3C;
            mul.hi.u32 t1, t0, 0x44000000;
            prmt.b32 sel, t1, 0, 0x4420;
            prmt.b32 p0, {hb0l_reg}, {HB0_HI:#010x}, sel;
            xor.b32 sel1, sel, 0x8888;
            prmt.b32 p1, {hb1l_reg}, {HB1_HI:#010x}, sel1;
            or.b32 mag, p0, p1;
            lop3.b32 {dst}, mag, x, 0x83838383, 0xF8;
        """

    return f"""
        {{
            .reg .b32 s0, s1, s2, s3;
            .reg .b32 ha, hb, u, u1, sm, x;
            .reg .b32 t0, t1, sel, sel1, p0, p1, mag;
            {setup}
            and.b32 s0, $2, {mask_hex};
            shr.u32 s1, $2, {k_step};
            and.b32 s1, s1, {mask_hex};
            and.b32 s2, $3, {mask_hex};
            shr.u32 s3, $3, {k_step};
            and.b32 s3, s3, {mask_hex};
            {_map4_block("s0", "s1", "$0")}
            {_map4_block("s2", "s3", "$1")}
        }}
    """


@dsl_user_op
def procedural_npk2_decode_8w(
    w_lo: Uint32,
    w_hi: Uint32,
    rate_id: int | str,
    mode: int | str = NPK2_LOCKED_MODE,
    hb0_lo: Uint32 | None = None,
    hb1_lo: Uint32 | None = None,
    m_const: Uint32 | None = None,
    c_const: Uint32 | None = None,
    *,
    m_const_imm: int | None = None,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32]:
    """Decode 8 E4M3 weights (4 trellis transitions) in native QMMA B-register format.

    Parameters
    ----------
    w_lo:
        32-bit funnel-aligned stream word carrying transition ``s0`` in bits
        ``[L_r - 1 : 0]`` and transition ``s1`` in bits ``[L_r + k_step - 1 : k_step]``.
    w_hi:
        32-bit funnel-aligned stream word carrying transitions ``s2`` and ``s3``.
    rate_id:
        Compile-time rate code ``0..4`` or name ``'r20'..'r40'`` (``L_r = 16..20``).
    mode:
        Compile-time byte-to-E4M3 mode: ``'direct'`` (locked primary,
        ``M=0x61C86A4D``) or ``'monokor'`` (reference, ``M=0x61C86A4D``).
    hb0_lo, hb1_lo, m_const, c_const:
        Optional prologue-pinned GPR constants produced via :func:`pin_reg` to
        guarantee zero ``MOV R, UR`` instructions inside hot K-loops. If omitted,
        constants are materialized as inline PTX immediates.
    m_const_imm:
        Optional compile-time multiplier override when using inline immediates
        (defaults to locked ``0x61C86A4D``; pass ``0x85EBCA6B`` for legacy direct).

    Returns
    -------
    ``(b0, b1)``:
        Two ``Uint32`` words holding 8 E4M3 bytes ready for
        :func:`mxfp8_mma_m16n8k32_packed_scale`.
    """
    _require_cutlass_dsl()
    spec = get_rate_spec(rate_id)
    mode_name = resolve_bit_mode(mode)
    pinned_args = (hb0_lo, hb1_lo, m_const, c_const)
    any_pinned = any(arg is not None for arg in pinned_args)
    all_pinned = all(arg is not None for arg in pinned_args)
    if any_pinned and not all_pinned:
        raise ValueError(
            "either provide all four pinned constants (hb0_lo, hb1_lo, m_const, c_const) "
            "or leave all four as None"
        )
    asm = _build_decode_8w_ptx(
        spec, mode_name, pinned_constants=all_pinned, m_const=m_const_imm
    )
    operands = [
        Uint32(w_lo).ir_value(loc=loc, ip=ip),
        Uint32(w_hi).ir_value(loc=loc, ip=ip),
    ]
    constraints = "=r,=r,r,r"
    if all_pinned:
        operands.extend(
            [
                Uint32(hb0_lo).ir_value(loc=loc, ip=ip),
                Uint32(hb1_lo).ir_value(loc=loc, ip=ip),
                Uint32(m_const).ir_value(loc=loc, ip=ip),
                Uint32(c_const).ir_value(loc=loc, ip=ip),
            ]
        )
        constraints = "=r,=r,r,r,r,r,r,r"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        operands,
        asm,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


# --------------------------------------------------------------------------- #
# Exact CPU Reference Implementations (Bit-Exact Oracle Parity)
# --------------------------------------------------------------------------- #


def _build_e4m3_f32_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sgn = (b >> 7) & 1
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 15 and man == 7:
            val = np.nan
        elif exp == 0:
            val = float(man) * (2.0**-9)
        else:
            val = (1.0 + float(man) / 8.0) * (2.0 ** (exp - 7))
        lut[b] = -val if sgn else val
    return lut


_E4M3_F32_LUT: np.ndarray = _build_e4m3_f32_lut()


def e4m3_byte_to_f32_table() -> np.ndarray:
    """Return a read-only 256-entry E4M3FN byte -> FP32 lookup table."""
    tbl = _E4M3_F32_LUT.copy()
    tbl.setflags(write=False)
    return tbl


def e4m3_bytes_to_f32_cpu(e4m3_bytes: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert unsigned E4M3FN byte array to FP32 values via exact IEEE/OCP table."""
    if isinstance(e4m3_bytes, torch.Tensor):
        arr = e4m3_bytes.detach().cpu().numpy().astype(np.uint8, copy=False)
    else:
        arr = np.asarray(e4m3_bytes, dtype=np.uint8)
    return _E4M3_F32_LUT[arr]


def decode_word_monokor_cpu(w: int, *, m_const: int = NPK2_M_CONST) -> tuple[int, int]:
    """Decode one ``L_r``-bit transition word to two E4M3FN bytes in ``monokor`` mode."""
    h = (int(w) * (int(m_const) & 0xFFFFFFFF) + NPK2_C_CONST) & 0xFFFFFFFF
    u0 = (h >> 16) & 0xFF
    u1 = (h >> 24) & 0xFF
    out = []
    for u in (u0, u1):
        sgn = 0x80 if u < 128 else 0x00
        mag7 = (127 - u) if u < 128 else (u - 128)
        hb = PAL_HB16[(mag7 >> 3) & 0xF]
        m2 = (mag7 >> 1) & 0x3
        out.append(sgn | hb | m2)
    return out[0], out[1]


def decode_word_direct_cpu(w: int, *, m_const: int = NPK2_M_CONST) -> tuple[int, int]:
    """Decode one ``L_r``-bit transition word to two E4M3FN bytes in ``direct`` mode."""
    h = (int(w) * (int(m_const) & 0xFFFFFFFF) + NPK2_C_CONST) & 0xFFFFFFFF
    u0 = (h >> 16) & 0xFF
    u1 = (h >> 24) & 0xFF
    e0 = PAL_HB16[(u0 >> 2) & 0xF] | (u0 & 0x83)
    e1 = PAL_HB16[(u1 >> 2) & 0xF] | (u1 & 0x83)
    return e0, e1


def decode_word_pair_cpu(
    w: int | np.ndarray,
    mode: int | str = NPK2_LOCKED_MODE,
    *,
    m_const: int = NPK2_M_CONST,
) -> tuple[int, int] | np.ndarray:
    """Decode one word or a NumPy uint32 array of words to E4M3FN byte pairs."""
    mode_name = resolve_bit_mode(mode)
    m_u32 = int(m_const) & 0xFFFFFFFF
    if isinstance(w, (int, np.integer)):
        if mode_name == "monokor":
            return decode_word_monokor_cpu(int(w), m_const=m_u32)
        return decode_word_direct_cpu(int(w), m_const=m_u32)

    arr = np.asarray(w, dtype=np.uint64)
    h = (arr * np.uint64(m_u32) + np.uint64(NPK2_C_CONST)) & np.uint64(0xFFFFFFFF)
    u0 = ((h >> np.uint64(16)) & np.uint64(0xFF)).astype(np.uint8)
    u1 = ((h >> np.uint64(24)) & np.uint64(0xFF)).astype(np.uint8)
    u = np.stack((u0, u1), axis=-1)
    pal = np.asarray(PAL_HB16, dtype=np.uint8)
    if mode_name == "monokor":
        is_neg = u < 128
        sgn = np.where(is_neg, np.uint8(0x80), np.uint8(0x00))
        mag7 = np.where(is_neg, (127 - u).astype(np.uint8), (u - 128).astype(np.uint8))
        hb = pal[(mag7 >> 3) & 0xF]
        m2 = (mag7 >> 1) & 0x3
        return (sgn | hb | m2).astype(np.uint8)
    hb = pal[(u >> 2) & 0xF]
    return (hb | (u & 0x83)).astype(np.uint8)


def _prmt_sext_u32_cpu(lo: int, hi: int, sel: int) -> int:
    table = [
        (lo >> 0) & 0xFF,
        (lo >> 8) & 0xFF,
        (lo >> 16) & 0xFF,
        (lo >> 24) & 0xFF,
        (hi >> 0) & 0xFF,
        (hi >> 8) & 0xFF,
        (hi >> 16) & 0xFF,
        (hi >> 24) & 0xFF,
    ]
    out = 0
    for i in range(4):
        nib = (sel >> (4 * i)) & 0xF
        val = table[nib & 7]
        if nib & 8:
            val = 0xFF if (val & 0x80) else 0x00
        out |= val << (8 * i)
    return out


def procedural_npk2_decode_8w_cpu(
    w_lo: int,
    w_hi: int,
    rate_id: int | str,
    mode: int | str = NPK2_LOCKED_MODE,
    *,
    m_const: int = NPK2_M_CONST,
) -> tuple[int, int]:
    """Bit-exact CPU simulation of the SM120 PTX ``procedural_npk2_decode_8w`` sequence."""
    spec = get_rate_spec(rate_id)
    mode_name = resolve_bit_mode(mode)
    mask = spec.mask_l
    k_step = spec.k_step
    m_u32 = int(m_const) & 0xFFFFFFFF

    s0 = int(w_lo) & mask
    s1 = (int(w_lo) >> k_step) & mask
    s2 = int(w_hi) & mask
    s3 = (int(w_hi) >> k_step) & mask

    def _map4(sa: int, sb: int) -> int:
        ha = (sa * m_u32 + NPK2_C_CONST) & 0xFFFFFFFF
        hb = (sb * m_u32 + NPK2_C_CONST) & 0xFFFFFFFF
        u = _prmt_sext_u32_cpu(ha, hb, 0x7632)
        if mode_name == "monokor":
            sm = _prmt_sext_u32_cpu(ha, hb, 0xFEBA)
            u1 = (u >> 1) & 0xFFFFFFFF
            # lop3 immLut 0x63: (c & ~b) | (~c & ~(a ^ b)) with c = 0x80808080
            c = 0x80808080
            x = ((c & (~sm)) | ((~c) & (~(u1 ^ sm)))) & 0xFFFFFFFF
        else:
            x = u
        t0 = x & 0x3C3C3C3C
        t1 = ((t0 * 0x44000000) >> 32) & 0xFFFFFFFF
        sel = _prmt_sext_u32_cpu(t1, 0, 0x4420)
        p0 = _prmt_sext_u32_cpu(HB0_LO, HB0_HI, sel)
        p1 = _prmt_sext_u32_cpu(HB1_LO, HB1_HI, sel ^ 0x8888)
        return ((p0 | p1) | (x & 0x83838383)) & 0xFFFFFFFF

    return _map4(s0, s1), _map4(s2, s3)


def pack_canonical_bits_to_v2_le_u32(
    canonical_bits: np.ndarray, rate_id: int | str
) -> np.ndarray:
    """Pack canonical MSB-first ring bits ``[0 .. N_bits-1]`` into ``v2-le`` uint32 limbs.

    Canonical bit ``p`` maps to little-endian limb bit ``q = N_bits - 1 - p``,
    so relabeled step ``t' = 127 - t`` reads the ``L_r`` contiguous bits starting
    at bit position ``pos = (t' * k_step) mod N_bits`` using ``shf.r.wrap.b32``
    with current word low, next word high, and shift ``pos & 31``.
    """
    spec = get_rate_spec(rate_id)
    bits = np.asarray(canonical_bits, dtype=np.uint8).reshape(-1)
    if bits.size != spec.ring_bits:
        raise ValueError(
            f"expected {spec.ring_bits} canonical bits for {spec.name}; got {bits.size}"
        )
    rev_bits = (bits[::-1] & 1).astype(np.uint32)
    words = np.zeros(spec.tile_u32, dtype=np.uint32)
    for b in range(32):
        words |= rev_bits[b::32] << np.uint32(b)
    return words


def extract_ring_windows_v2_le_cpu(
    ring_u32: np.ndarray, rate_id: int | str
) -> np.ndarray:
    """Extract all 128 ``L_r``-bit transition words ``w[t']`` from a ``v2-le`` uint32 ring."""
    spec = get_rate_spec(rate_id)
    words = np.asarray(ring_u32, dtype=np.uint32).reshape(-1)
    if words.size != spec.tile_u32:
        raise ValueError(
            f"expected {spec.tile_u32} uint32 words for {spec.name}; got {words.size}"
        )
    w_count = spec.tile_u32
    mask = np.uint32(spec.mask_l)
    out = np.empty(NPK2_TILE_STEPS, dtype=np.uint32)
    for t_prime in range(NPK2_TILE_STEPS):
        bit_pos = t_prime * spec.k_step
        word_idx = bit_pos >> 5
        shift = bit_pos & 31
        lo = int(words[word_idx])
        hi = int(words[(word_idx + 1) % w_count])
        merged = ((lo >> shift) | ((hi << (32 - shift)) if shift else 0)) & 0xFFFFFFFF
        out[t_prime] = np.uint32(merged) & mask
    return out


def decode_ring_v2_le_cpu(
    ring_u32: np.ndarray,
    rate_id: int | str,
    mode: int | str = NPK2_LOCKED_MODE,
    *,
    m_const: int = NPK2_M_CONST,
) -> np.ndarray:
    """Decode one ``trle-v1`` / ``v2-le`` uint32 circular ring to 256 E4M3FN bytes."""
    windows = extract_ring_windows_v2_le_cpu(ring_u32, rate_id)
    pairs = decode_word_pair_cpu(windows, mode=mode, m_const=m_const)
    return np.asarray(pairs, dtype=np.uint8).reshape(NPK2_TILE_WEIGHTS)


# --------------------------------------------------------------------------- #
# Standalone SM120 CUDA C++ Device Intrinsics Header Emitter
# --------------------------------------------------------------------------- #


def generate_npk2_ptx_cuda_header() -> str:
    """Return a clean-room SM120 CUDA C++ header implementing all procedural-npk2 PTX helpers."""
    return f"""// Clean-room SM120 (sm_120a) PTX Intrinsics Header for TrellisMX v2 (procedural-npk2)
// Schema: {NPK2_SCHEMA_VERSION}
#ifndef NPK2_PTX_INTRINSICS_CUH
#define NPK2_PTX_INTRINSICS_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace npk2 {{

// Compile-time constant loop helper (C++17 compatible, guarantees true constexpr indices).
template <int BEGIN, int END, typename Fn>
__device__ __forceinline__ void static_for(Fn&& fn) {{
    if constexpr (BEGIN < END) {{
        fn(std::integral_constant<int, BEGIN>{{}});
        static_for<BEGIN + 1, END>(fn);
    }}
}}

inline constexpr uint32_t kHB0Lo         = {HB0_LO:#010x}u;
inline constexpr uint32_t kHB0Hi         = {HB0_HI:#010x}u;
inline constexpr uint32_t kHB1Lo         = {HB1_LO:#010x}u;
inline constexpr uint32_t kHB1Hi         = {HB1_HI:#010x}u;
inline constexpr uint32_t kCConst        = {NPK2_C_CONST:#010x}u;
inline constexpr uint32_t kMConst        = {NPK2_M_CONST:#010x}u;
inline constexpr uint32_t kMMonoKor      = {NPK2_M_MONOKOR:#010x}u;
inline constexpr uint32_t kMDirect       = {NPK2_M_DIRECT:#010x}u;
inline constexpr uint32_t kMLegacyDirect = {NPK2_M_LEGACY_DIRECT:#010x}u;
inline constexpr uint32_t kSfbUnit       = {NPK2_SFB_UNIT_U32:#010x}u;

template <int RATE_ID> struct RateTraits;
template <> struct RateTraits<0> {{ static constexpr int kStep = 4; static constexpr int kL = 16; static constexpr int kWords = 16; static constexpr int kBytes = 64;  static constexpr bool kV8Full = true;  }};
template <> struct RateTraits<1> {{ static constexpr int kStep = 5; static constexpr int kL = 17; static constexpr int kWords = 20; static constexpr int kBytes = 80;  static constexpr bool kV8Full = false; }};
template <> struct RateTraits<2> {{ static constexpr int kStep = 6; static constexpr int kL = 18; static constexpr int kWords = 24; static constexpr int kBytes = 96;  static constexpr bool kV8Full = true;  }};
template <> struct RateTraits<3> {{ static constexpr int kStep = 7; static constexpr int kL = 19; static constexpr int kWords = 28; static constexpr int kBytes = 112; static constexpr bool kV8Full = false; }};
template <> struct RateTraits<4> {{ static constexpr int kStep = 8; static constexpr int kL = 20; static constexpr int kWords = 32; static constexpr int kBytes = 128; static constexpr bool kV8Full = true;  }};

__device__ __forceinline__ uint32_t pin_reg(uint32_t v, int lane) {{
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, 0, 0xf0;" : "=r"(out) : "r"(v), "r"(lane));
    return out;
}}

__device__ __forceinline__ uint32_t prmt_sext(uint32_t lo, uint32_t hi, uint32_t sel) {{
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(sel));
    return out;
}}

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}}

__device__ __forceinline__ uint32_t lop3_monokor_fold(uint32_t u_shr1, uint32_t sm, uint32_t sign_mask) {{
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0x63;" : "=r"(out) : "r"(u_shr1), "r"(sm), "r"(sign_mask));
    return out;
}}

__device__ __forceinline__ uint64_t create_l2_evict_first_policy() {{
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}}

__device__ __forceinline__ uint64_t create_l2_evict_normal_policy() {{
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}}

// Verified SM120 128-bit streaming load (14 GPRs via UR; valid on all 16B-aligned tiles).
__device__ __forceinline__ uint4 ldg_na_cache_hint_v4_u32(const void* ptr, uint64_t policy) {{
    uint4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {{%0, %1, %2, %3}}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr), "l"(policy)
    );
    return r;
}}

__device__ __forceinline__ uint32_t ldg_na_cache_hint_u32(const void* ptr, uint64_t policy) {{
    uint32_t r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(r)
        : "l"(ptr), "l"(policy)
    );
    return r;
}}

// Verified SM120 256-bit streaming load (caller MUST guarantee 32-byte alignment).
__device__ __forceinline__ void ldg_na_evict_first_v8_b32(const void* ptr, uint32_t out[8]) {{
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{{%0, %1, %2, %3, %4, %5, %6, %7}}, [%8];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
          "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
        : "l"(ptr)
    );
}}

__device__ __forceinline__ void warp_sched_fence() {{
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}}

__device__ __forceinline__ void cta_barrier_sync() {{
    asm volatile("bar.sync 0;" ::: "memory");
}}

__device__ __forceinline__ void cp_async_bulk_wait_group_0() {{
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}}

__device__ __forceinline__ void pdl_wait() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}}

__device__ __forceinline__ void pdl_launch_dependents() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}}

template <int REGS>
__device__ __forceinline__ void setmaxnreg_inc() {{
    static_assert(REGS >= 24 && REGS <= 256 && (REGS % 8) == 0, "invalid setmaxnreg count");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGS));
#endif
}}

template <int REGS>
__device__ __forceinline__ void setmaxnreg_dec() {{
    static_assert(REGS >= 24 && REGS <= 256 && (REGS % 8) == 0, "invalid setmaxnreg count");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(REGS));
#endif
}}

// Verified SM120 block-scaled mxf8f6f4 QMMA with explicit 4-way packed scale selectors.
// Uses asm volatile (side-effecting) to prevent hoisting/register-spill cliffs.
template <int BID_A, int TID_A, int BID_B, int TID_B, bool WARP_FENCE = false>
__device__ __forceinline__ void mxfp8_mma_m16n8k32_packed_scale(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {{
    static_assert(BID_A >= 0 && BID_A <= 3 && TID_A >= 0 && TID_A <= 3, "invalid A scale selector");
    static_assert(BID_B >= 0 && BID_B <= 3 && TID_B >= 0 && TID_B <= 3, "invalid B scale selector");
    if constexpr (WARP_FENCE) {{
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    }}
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}}, "
        "%10, {{%11, %12}}, %13, {{%14, %15}};\\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "n"(BID_A), "n"(TID_A), "r"(sfb), "n"(BID_B), "n"(TID_B)
    );
}}

// Parameterized 8-weight procedural-npk2 register decoder (monokor & direct, r20..r40).
template <int RATE_ID, bool IS_MONOKOR>
__device__ __forceinline__ uint2 procedural_npk2_decode_8w(
    uint32_t w_lo, uint32_t w_hi,
    uint32_t hb0_lo, uint32_t hb1_lo, uint32_t m_pin, uint32_t c_pin
) {{
    constexpr int L_BITS = RateTraits<RATE_ID>::kL;
    constexpr int K_STEP = RateTraits<RATE_ID>::kStep;
    constexpr uint32_t MASK = (1u << L_BITS) - 1u;

    uint32_t s0 = w_lo & MASK;
    uint32_t s1 = (w_lo >> K_STEP) & MASK;
    uint32_t s2 = w_hi & MASK;
    uint32_t s3 = (w_hi >> K_STEP) & MASK;

    auto map4 = [&](uint32_t sa, uint32_t sb) -> uint32_t {{
        uint32_t ha = sa * m_pin + c_pin;
        uint32_t hb = sb * m_pin + c_pin;
        uint32_t u  = __byte_perm(ha, hb, 0x7632u);
        uint32_t x;
        if constexpr (IS_MONOKOR) {{
            uint32_t sm = prmt_sext(ha, hb, 0xFEBAu);
            x = lop3_monokor_fold(u >> 1, sm, 0x80808080u);
        }} else {{
            x = u;
        }}
        uint32_t t0  = x & 0x3C3C3C3Cu;
        uint32_t t1  = __umulhi(t0, 0x44000000u);
        uint32_t sel = __byte_perm(t1, 0u, 0x4420u);
        uint32_t p0  = prmt_sext(hb0_lo, kHB0Hi, sel);
        uint32_t p1  = prmt_sext(hb1_lo, kHB1Hi, sel ^ 0x8888u);
        return lop3_or_and(p0 | p1, x, 0x83838383u);
    }};
    return make_uint2(map4(s0, s1), map4(s2, s3));
}}

}}  // namespace npk2
#endif  // NPK2_PTX_INTRINSICS_CUH
"""
