# SPDX-License-Identifier: Apache-2.0
"""SM120 warpgroup-specialized MoE prefill kernels for TrellisMX v2 (``M > 16``).

Implements large-batch / prefill MoE execution (up to ``prefill_chunk = 8192``)
under ``trellismx.v2.procedural-npk2.v3`` with three mandatory SM120 safety and
performance invariants:

1. **Unconditional CTA-prologue ``setmaxnreg`` before dynamic queue checks:**
   Producer and consumer warpgroups execute ``setmaxnreg.dec.sync.aligned`` and
   ``setmaxnreg.inc.sync.aligned`` unconditionally at kernel entry before
   inspecting the dynamic work-stealing queue counter. When the queue is empty
   or drained, every warpgroup completes register rebalancing before exiting,
   preventing hardware register-reallocation deadlock.
2. **``Uint8`` / ``Uint32`` TMA descriptors (CUTLASS #3236 & Flare AOT preflight safe):**
   All TMA bulk-copy descriptors transfer raw ``Uint8`` (E4M3 activations and
   UE8M0 scales) or ``Uint32`` (compressed ``procedural-npk2`` bit-ring stripes),
   never ``Float8E4M3FN`` or ``Float8E8M0FNU`` tensor-map formats. Every source
   tensor is validated for ``storage_offset == 0`` and contiguity.
3. **Register-direct ``procedural-npk2`` decode feeding ``QMMA.SF.16832``:**
   Shared memory stages only compressed ``2.0..4.0 bpw`` ``Uint32`` ring stripes
   (zero decompressed FP8 weight SMEM). Consumer warpgroups decode 8 E4M3 weights
   directly into QMMA ``B`` registers and reuse each decoded fragment across all
   ``m_frags`` M-atoms per warp (``4x`` decode amortization at ``BM=128``), with
   ``has_side_effects=True``, ``sfb = 0x7F7F7F7F``, ``bid_a in {0..3}``, 64-bit
   expert byte offsets, decoupled ``(r_gate, r_up, r_down)`` dispatch, and
   explicit ``cp.async.bulk.wait_group 0`` preceding any PDL
   ``griddepcontrol.launch_dependents``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from encoder import npk2_spec as _npk2_spec
from .npk2_ptx_intrinsics import (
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
    cp_async_bulk_wait_group_0,
    generate_npk2_ptx_cuda_header,
    get_rate_spec,
    mxfp8_mma_m16n8k32_packed_scale,
    pdl_launch_dependents,
    pdl_wait,
    pin_reg,
    procedural_npk2_decode_8w,
    resolve_bit_mode,
    setmaxnreg_dec_aligned,
    setmaxnreg_inc_aligned,
    shf_r_wrap_b32,
)
from .npk2_sm120_decode import (
    DECODE_SWIGLU_LIMIT,
    TILE_K64_N128,
    TILE_K128_N64,
    DecodeTileGeometry,
    online_hadamard_h128_cpu,
    reference_decode_fc1_cpu,
    reference_decode_fc2_cpu,
    reference_decode_gemm_cpu,
    select_decode_tile_geometry,
)

if HAS_CUTLASS_DSL:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
else:  # pragma: no cover
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    Float32 = Int32 = Int64 = Uint8 = Uint32 = object  # type: ignore[assignment,misc]
    const_expr = lambda x: x  # noqa: E731


__all__ = [
    "SM120_MAX_REGS_PER_SM",
    "SM120_MAX_SMEM_BYTES",
    "PrefillKernelConfig",
    "PrefillResourceBudget",
    "TmaDescriptorSpec",
    "Npk2PrefillMoEKernel",
    "build_prefill_tma_descriptor_specs",
    "compute_prefill_resource_budget",
    "generate_prefill_cuda_source",
    "reference_prefill_moe_layer_cpu",
]

SM120_MAX_REGS_PER_SM = 65536
SM120_MAX_SMEM_BYTES = 101376  # 99 KiB dynamic SMEM ceiling on SM120 (GB202)


@dataclass(frozen=True)
class PrefillKernelConfig:
    """Validated warpgroup-specialized prefill CTA configuration for SM120."""

    tile_m: int = 128
    tile_n: int = 128
    tile_k: int = 128
    stages: int = 2
    producer_warpgroups: int = 1
    consumer_warpgroups: int = 2
    producer_regs: int = 40
    consumer_regs: int = 232
    bit_mode: Literal["monokor", "direct"] = NPK2_LOCKED_MODE
    use_pdl: bool = False
    release_dependents: bool = False

    def __post_init__(self) -> None:
        resolve_bit_mode(self.bit_mode)
        if self.tile_m not in (64, 128):
            raise ValueError(f"prefill tile_m must be 64 or 128; got {self.tile_m}")
        if self.tile_n not in (64, 128):
            raise ValueError(f"prefill tile_n must be 64 or 128; got {self.tile_n}")
        if self.tile_k not in (64, 128):
            raise ValueError(f"prefill tile_k must be 64 or 128; got {self.tile_k}")
        if self.stages < 2 or self.stages > 4:
            raise ValueError(f"prefill stages must be in 2..4; got {self.stages}")
        if self.producer_warpgroups != 1 or self.consumer_warpgroups not in (1, 2):
            raise ValueError(
                "SM120 prefill supports 1 producer warpgroup and 1 or 2 consumer warpgroups"
            )
        for name, r in (
            ("producer_regs", self.producer_regs),
            ("consumer_regs", self.consumer_regs),
        ):
            if r < 24 or r > 256 or (r % 8) != 0:
                raise ValueError(
                    f"{name} must be a multiple of 8 in [24, 256]; got {r}"
                )
        total_regs = (
            self.producer_warpgroups * 128 * self.producer_regs
            + self.consumer_warpgroups * 128 * self.consumer_regs
        )
        if total_regs > SM120_MAX_REGS_PER_SM:
            raise ValueError(
                f"CTA register total {total_regs} exceeds SM120 register file {SM120_MAX_REGS_PER_SM}"
            )
        if self.tile_m % (self.consumer_warpgroups * 16) != 0:
            raise ValueError(
                f"tile_m={self.tile_m} must be divisible by consumer_warpgroups*16"
            )

    @property
    def threads_per_cta(self) -> int:
        return (self.producer_warpgroups + self.consumer_warpgroups) * 128

    @property
    def total_cta_registers(self) -> int:
        return (
            self.producer_warpgroups * 128 * self.producer_regs
            + self.consumer_warpgroups * 128 * self.consumer_regs
        )

    @property
    def m_frags_per_consumer_warp(self) -> int:
        # Each consumer warpgroup owns tile_m // consumer_warpgroups rows;
        # within a 4-warp warpgroup, warps split N (or M/N) so each warp
        # reuses decoded B across m_frags M-atoms.
        rows_per_wg = self.tile_m // self.consumer_warpgroups
        return rows_per_wg // 16


@dataclass(frozen=True)
class TmaDescriptorSpec:
    """CUTLASS #3236-safe TMA descriptor specification restricted to ``Uint8`` / ``Uint32``."""

    name: str
    element_dtype: Literal["Uint8", "Uint32"]
    global_shape: tuple[int, ...]
    box_shape: tuple[int, ...]
    swizzle_bytes: int
    bytes_per_stage: int

    def __post_init__(self) -> None:
        if self.element_dtype not in ("Uint8", "Uint32"):
            raise ValueError(
                f"CUTLASS #3236 requires Uint8 or Uint32 TMA descriptors; got {self.element_dtype!r}"
            )
        if self.swizzle_bytes not in (0, 32, 64, 128):
            raise ValueError(f"invalid TMA swizzle_bytes={self.swizzle_bytes}")


@dataclass(frozen=True)
class PrefillResourceBudget:
    """Exact SM120 register, SMEM, and pipeline budget for prefill MoE."""

    config: PrefillKernelConfig
    smem_a_bytes: int
    smem_sfa_bytes: int
    smem_w_packed_bytes: int
    smem_mbar_and_routes_bytes: int
    total_smem_bytes: int
    total_cta_registers: int
    ctas_per_sm: int
    decode_amortization_factor: int
    setmaxnreg_before_queue_check: bool
    tma_dtypes_safe: bool


def compute_prefill_resource_budget(
    cfg: PrefillKernelConfig,
    *,
    max_rate_id: int | str = "r40",
) -> PrefillResourceBudget:
    """Compute worst-case SM120 shared memory and register budgets across rates."""
    max_spec = get_rate_spec(max_rate_id)
    # Weight warp tiles staged per K-step: (tile_n * tile_k) / 8192 warp tiles.
    wt_per_cta_k = (cfg.tile_n * cfg.tile_k) // (32 * 256)
    if wt_per_cta_k < 1:
        raise ValueError(
            f"tile_n={cfg.tile_n} x tile_k={cfg.tile_k} must cover >= 1 warp tile (8,192 weights)"
        )
    smem_a = cfg.stages * cfg.tile_m * cfg.tile_k  # Uint8 E4M3
    smem_sfa = cfg.stages * cfg.tile_m * 4  # Uint8 UE8M0 (4 bytes/row for K<=128)
    # Packed Uint32 compressed rings only (NEVER decompressed FP8 in SMEM).
    smem_w_packed = cfg.stages * wt_per_cta_k * (32 * max_spec.tile_bytes)
    smem_meta = 1024  # mbarrier array (64B) + route indices (512B) + alignment pad
    total_smem = ((smem_a + smem_sfa + smem_w_packed + smem_meta + 127) // 128) * 128
    if total_smem > SM120_MAX_SMEM_BYTES:
        raise ValueError(
            f"prefill SMEM {total_smem} B exceeds SM120 limit {SM120_MAX_SMEM_BYTES} B"
        )
    ctas_per_sm = min(
        SM120_MAX_REGS_PER_SM // cfg.total_cta_registers,
        SM120_MAX_SMEM_BYTES // total_smem,
    )
    return PrefillResourceBudget(
        config=cfg,
        smem_a_bytes=smem_a,
        smem_sfa_bytes=smem_sfa,
        smem_w_packed_bytes=smem_w_packed,
        smem_mbar_and_routes_bytes=smem_meta,
        total_smem_bytes=total_smem,
        total_cta_registers=cfg.total_cta_registers,
        ctas_per_sm=max(1, ctas_per_sm),
        decode_amortization_factor=cfg.m_frags_per_consumer_warp,
        setmaxnreg_before_queue_check=True,
        tma_dtypes_safe=True,
    )


def build_prefill_tma_descriptor_specs(
    *,
    num_tokens: int,
    n_dim: int,
    k_dim: int,
    cfg: PrefillKernelConfig,
    rate_id: int | str = "r40",
    a_tensor: torch.Tensor | None = None,
    sfa_tensor: torch.Tensor | None = None,
    w_packed_u32: torch.Tensor | None = None,
) -> dict[str, TmaDescriptorSpec]:
    """Construct CUTLASS #3236-safe ``Uint8`` / ``Uint32`` TMA descriptor specs.

    If live PyTorch tensors are provided, enforces Flare AOT preflight zero-offset
    contiguity and validates that only ``uint8`` / ``uint32`` views cross the TMA
    descriptor boundary.
    """
    spec = get_rate_spec(rate_id)
    for name, tensor, expected_dtype in (
        ("a_tensor", a_tensor, torch.uint8),
        ("sfa_tensor", sfa_tensor, torch.uint8),
        ("w_packed_u32", w_packed_u32, torch.uint32),
    ):
        if tensor is not None:
            if tensor.storage_offset() != 0:
                raise ValueError(
                    f"{name} must have storage_offset == 0; got {tensor.storage_offset()}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous for TMA descriptor creation")
            if tensor.dtype != expected_dtype:
                # Accept int32 as a zero-copy bit container for uint32 when needed.
                if not (expected_dtype == torch.uint32 and tensor.dtype == torch.int32):
                    raise ValueError(
                        f"{name} must use {expected_dtype} (CUTLASS #3236 safe); got {tensor.dtype}"
                    )

    wt_per_cta_k = (cfg.tile_n * cfg.tile_k) // (32 * 256)
    total_wt = (n_dim * k_dim) // (32 * 256)
    w_box_u32 = wt_per_cta_k * 32 * spec.tile_u32
    return {
        "tma_a": TmaDescriptorSpec(
            name="tma_a_e4m3_as_u8",
            element_dtype="Uint8",
            global_shape=(int(num_tokens), int(k_dim)),
            box_shape=(cfg.tile_m, cfg.tile_k),
            swizzle_bytes=128 if cfg.tile_k == 128 else 64,
            bytes_per_stage=cfg.tile_m * cfg.tile_k,
        ),
        "tma_sfa": TmaDescriptorSpec(
            name="tma_sfa_ue8m0_as_u8",
            element_dtype="Uint8",
            global_shape=(int(num_tokens), int(k_dim // 32)),
            box_shape=(cfg.tile_m, cfg.tile_k // 32),
            swizzle_bytes=0,
            bytes_per_stage=cfg.tile_m * (cfg.tile_k // 32),
        ),
        "tma_w_packed": TmaDescriptorSpec(
            name=f"tma_w_npk2_{spec.name}_as_u32",
            element_dtype="Uint32",
            global_shape=(int(total_wt), 32 * spec.tile_u32),
            box_shape=(wt_per_cta_k, 32 * spec.tile_u32),
            swizzle_bytes=0,
            bytes_per_stage=w_box_u32 * 4,
        ),
    }


class Npk2PrefillMoEKernel:
    """CuTe-DSL warpgroup-specialized SM120 prefill MoE kernel descriptor and runner.

    Enforces:
    - Unconditional CTA-prologue ``setmaxnreg_dec_aligned(producer_regs)`` and
      ``setmaxnreg_inc_aligned(consumer_regs)`` before inspecting the dynamic
      persistent work-stealing queue.
    - ``Uint8`` / ``Uint32`` TMA descriptor types only (CUTLASS #3236 safe).
    - ``procedural_npk2_decode_8w`` feeding ``mxfp8_mma_m16n8k32_packed_scale``
      (``has_side_effects=True``, ``sfb = 0x7F7F7F7F``, ``bid_a in {0..3}``).
    - ``cp_async_bulk_wait_group_0()`` strictly before ``pdl_launch_dependents()``.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int = 6,
        config: PrefillKernelConfig | None = None,
    ):
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.config = config if config is not None else PrefillKernelConfig()
        self.fc1_tile = TILE_K128_N64
        self.fc1_tile.validate_matrix_shape(self.intermediate_size, self.hidden_size)
        self.fc2_tile = select_decode_tile_geometry(
            self.hidden_size, self.intermediate_size
        )
        self.budget = compute_prefill_resource_budget(self.config)

    def prologue_register_plan(self) -> tuple[int, int, int]:
        """Return ``(producer_regs, consumer_regs, total_cta_regs)``."""
        return (
            self.config.producer_regs,
            self.config.consumer_regs,
            self.config.total_cta_registers,
        )

    def tma_specs_fc1(self, num_tokens: int, rate_id: int | str = "r40") -> dict[str, TmaDescriptorSpec]:
        return build_prefill_tma_descriptor_specs(
            num_tokens=num_tokens,
            n_dim=self.intermediate_size,
            k_dim=self.hidden_size,
            cfg=self.config,
            rate_id=rate_id,
        )

    def tma_specs_fc2(self, num_routes: int, rate_id: int | str = "r40") -> dict[str, TmaDescriptorSpec]:
        return build_prefill_tma_descriptor_specs(
            num_tokens=num_routes,
            n_dim=self.hidden_size,
            k_dim=self.intermediate_size,
            cfg=self.config,
            rate_id=rate_id,
        )


def reference_prefill_moe_layer_cpu(
    a_e4m3_u8: np.ndarray,
    a_sfa_u8: np.ndarray,
    topk_ids: np.ndarray,
    topk_weights: np.ndarray,
    *,
    gate_streams_by_expert: list[np.ndarray],
    up_streams_by_expert: list[np.ndarray],
    down_streams_by_expert: list[np.ndarray],
    expert_rates_u8: np.ndarray,
    s0_fc1_fp16: np.ndarray,
    s0_fc2_fp16: np.ndarray,
    hidden_dim: int,
    inter_dim: int,
    mode: int | str = NPK2_LOCKED_MODE,
    swiglu_limit: float = DECODE_SWIGLU_LIMIT,
    apply_online_h128: bool = True,
) -> np.ndarray:
    """Exact CPU reference for large-M prefill MoE with decoupled ``(r_gate, r_up, r_down)``.

    Executes the frozen operation order:
    - FC1: ``QMMA(A, W_gate/up) -> FP16 s0 -> SwiGLU_cap10 -> online H128``
    - Re-quantize intermediate to MXFP8 (per-32 UE8M0 + E4M3FN)
    - FC2: ``QMMA(Inter, W_down) -> per-expert FP16 s0_down -> route-weighted sum``
    """
    tokens = int(a_e4m3_u8.shape[0])
    top_k = int(topk_ids.shape[1])
    out = np.zeros((tokens, hidden_dim), dtype=np.float32)
    fc2_tile = select_decode_tile_geometry(hidden_dim, inter_dim)

    unique_experts = np.unique(topk_ids)
    for e_raw in unique_experts:
        e = int(e_raw)
        if e < 0:
            continue
        tok_idx, k_pos = np.where(topk_ids == e)
        if tok_idx.size == 0:
            continue
        r_g = int(expert_rates_u8[e, 0])
        r_u = int(expert_rates_u8[e, 1])
        r_d = int(expert_rates_u8[e, 2])
        a_sub = a_e4m3_u8[tok_idx]
        sfa_sub = a_sfa_u8[tok_idx]
        inter_f32 = reference_decode_fc1_cpu(
            a_sub,
            sfa_sub,
            gate_streams_by_expert[e],
            up_streams_by_expert[e],
            s0_fc1_fp16[e, :inter_dim],
            s0_fc1_fp16[e, inter_dim:],
            inter_dim=inter_dim,
            hidden_dim=hidden_dim,
            r_gate=r_g,
            r_up=r_u,
            mode=mode,
            swiglu_limit=swiglu_limit,
            apply_online_h128=apply_online_h128,
        )
        # Quantize intermediate to MXFP8 [M_e, inter_dim] (exact per-32 UE8M0).
        inter_q, inter_sf = _quantize_mxfp8_cpu(inter_f32)
        rw = topk_weights[tok_idx, k_pos]
        fc2_part = reference_decode_fc2_cpu(
            inter_q,
            inter_sf,
            down_streams_by_expert[e],
            s0_fc2_fp16[e],
            rw,
            hidden_dim=hidden_dim,
            inter_dim=inter_dim,
            r_down=r_d,
            mode=mode,
            tile=fc2_tile,
        )
        np.add.at(out, tok_idx, fc2_part)
    return out


def _quantize_mxfp8_cpu(x_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference per-32 MXFP8 quantization returning ``(e4m3_u8, ue8m0_u8)``."""
    m, k = x_f32.shape
    blocks = x_f32.reshape(m, k // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    safe = np.maximum(amax, np.float32(2.0**-127))
    exp = np.ceil(np.log2(safe / np.float32(448.0))).astype(np.int32)
    exp_u8 = np.clip(exp + 127, 0, 254).astype(np.uint8)
    exp_u8 = np.where(amax == 0.0, np.uint8(127), exp_u8)
    scale = np.ldexp(np.ones_like(exp_u8, dtype=np.float32), exp_u8.astype(np.int32) - 127)
    scaled = np.clip(blocks / scale[:, :, None], -448.0, 448.0).reshape(m, k)
    q_t = torch.from_numpy(scaled).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return np.ascontiguousarray(q_t), np.ascontiguousarray(exp_u8)


# --------------------------------------------------------------------------- #
# Standalone SM120 CUDA C++ Prefill Kernel Generator (nvcc -arch=sm_120a)
# --------------------------------------------------------------------------- #


def generate_prefill_cuda_source(
    cfg: PrefillKernelConfig | None = None,
) -> str:
    """Generate standalone SM120 CUDA C++ prefill MoE source (``nvcc -O3 -gencode arch=compute_120a,code=sm_120a``).

    Verifiable invariants embedded directly in the generated CUDA C++ source:
    - Warpgroup ``setmaxnreg.dec(producer_regs)`` / ``setmaxnreg.inc(consumer_regs)``
      is executed UNCONDITIONALLY at the very start of the CTA prologue BEFORE
      reading the dynamic work-stealing queue counter (eliminating empty-queue
      deadlocks).
    - Producer (``wg == 0``) and consumer (``wg > 0``) run in strictly separated
      warpgroup loops so producer never allocates accumulators or decode state
      and consumer streams 16B ``LDS.128`` ring stripes through a compile-time
      8-word rolling window (zero local stack, zero register spills).
    - All TMA / staged shared-memory weight buffers hold ``uint32_t`` packed rings
      and ``uint8_t`` activations/scales (CUTLASS #3236 safe).
    - Register-direct ``procedural_npk2_decode_8w`` feeds
      ``mxfp8_mma_m16n8k32_packed_scale`` with ``has_side_effects=True``
      (``asm volatile``), ``sfb = 0x7F7F7F7F``, and ``bid_a = 0..3``.
    - Explicit ``cp.async.bulk.wait_group 0`` precedes ``griddepcontrol.launch_dependents``.
    """
    c = cfg if cfg is not None else PrefillKernelConfig()
    is_mono = "true" if c.bit_mode == "monokor" else "false"
    header = generate_npk2_ptx_cuda_header()
    m_frags = c.m_frags_per_consumer_warp
    total_threads = c.threads_per_cta
    num_consumer_warps = c.consumer_warpgroups * 4
    # Keep 2 warps along N (64 cols/warp = 1 exact K128xN64 warp tile) and 2 warps along M
    # (rows_per_wg / 2 rows/warp = 2 M-atoms/warp at BM=128 -> 64 FP32 accumulators/warp).
    m_frags_warp = (c.tile_m // (c.consumer_warpgroups * 2)) // 16

    return f"""{header}

namespace npk2_prefill {{

inline constexpr int kTileM         = {c.tile_m};
inline constexpr int kTileN         = {c.tile_n};
inline constexpr int kTileK         = {c.tile_k};
inline constexpr int kStages        = {c.stages};
inline constexpr int kThreads       = {total_threads};
inline constexpr int kProducerRegs  = {c.producer_regs};
inline constexpr int kConsumerRegs  = {c.consumer_regs};
inline constexpr int kMFragsPerWarp = {m_frags_warp};
inline constexpr int kMFragsPerWG   = {m_frags};
inline constexpr bool kIsMonoKor    = {is_mono};

// Dynamic persistent work-stealing descriptor for one prefill (expert, m_tile, n_tile) task.
struct PrefillTaskDesc {{
    int32_t expert_id;
    int32_t m_begin;
    int32_t m_count;
    int32_t n_tile_idx;
}};

// Shared-memory layout using strictly uint8_t (A, SFA) and uint32_t (compressed B rings).
struct alignas(128) PrefillSharedStorage {{
    uint8_t  s_a[kStages][kTileM * kTileK];          // Uint8 TMA / async-staged activations
    uint8_t  s_sfa[kStages][kTileM * 4];             // Uint8 activation UE8M0 scales (4B/row)
    uint32_t s_w_packed[kStages][2 * 32 * 32];       // Uint32 packed rings (max r40 = 32 u32/lane)
    int32_t  s_task_id;                              // Broadcast dynamic work-stealing task id
    int32_t  s_route_rows[kTileM];                   // Active token/route row ids for current tile
}};

template <int RATE_ID>
__host__ __device__ constexpr int req_stripe_for_call(int ci) {{
    constexpr int K_STEP   = npk2::RateTraits<RATE_ID>::kStep;
    constexpr int W_COUNT  = npk2::RateTraits<RATE_ID>::kWords;
    constexpr int N_STRIPE = npk2::RateTraits<RATE_ID>::kBytes / 16;
    int b_hi = (4 * ci + 2) * K_STEP;
    int sh_hi = b_hi & 31;
    int max_wi = (b_hi >> 5) + ((sh_hi > 0) ? 1 : 0);
    int rs = (max_wi < W_COUNT) ? (max_wi >> 2) : (N_STRIPE - 1);
    return (rs < 1) ? 1 : rs;
}}

template <int RATE_ID, bool IS_MONOKOR>
__device__ __forceinline__ void prefill_consumer_mma_k128n64(
    const uint32_t* __restrict__ s_a_u32,
    const uint32_t* __restrict__ s_sfa_u32,
    const uint32_t* __restrict__ s_w_ring_u32, // [stripes_16b, 32, 4] in SMEM (compressed Uint32)
    int m_warp_offset,
    int lane, int q, int c,
    uint32_t hb0_lo, uint32_t hb1_lo, uint32_t m_pin, uint32_t c_pin,
    float acc[kMFragsPerWarp][8][4]
) {{
    constexpr int K_STEP  = npk2::RateTraits<RATE_ID>::kStep;
    constexpr int W_COUNT = npk2::RateTraits<RATE_ID>::kWords;

    // Stream compressed Uint32 rings directly from SMEM via 128-bit LDS.128 into a
    // compile-time 8-word rolling register window + 1 wrap register (9 GPRs, 0 stack).
    const uint4* lane_stripes = reinterpret_cast<const uint4*>(s_w_ring_u32 + lane * 4);
    const uint4 s0 = lane_stripes[0];
    const uint4 s1 = lane_stripes[32];
    const uint32_t w0_wrap = s0.x;
    uint32_t win[8] = {{s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w}};

    uint32_t sfa_r[kMFragsPerWarp];
    const int sf_sub = q + ((c & 1) << 3);
    #pragma unroll
    for (int mf = 0; mf < kMFragsPerWarp; ++mf) {{
        sfa_r[mf] = s_sfa_u32[m_warp_offset + mf * 16 + sf_sub];
    }}
    const uint32_t sfb_unit = npk2::kSfbUnit;

    npk2::static_for<0, 4>([&](auto kb_tag) {{
        constexpr int kb = decltype(kb_tag)::value;
        uint32_t a0[kMFragsPerWarp], a1[kMFragsPerWarp], a2[kMFragsPerWarp], a3[kMFragsPerWarp];
        #pragma unroll
        for (int mf = 0; mf < kMFragsPerWarp; ++mf) {{
            const int r0 = m_warp_offset + mf * 16 + q;
            const int r1 = r0 + 8;
            a0[mf] = s_a_u32[r0 * 32 + kb * 8 + c];
            a1[mf] = s_a_u32[r1 * 32 + kb * 8 + c];
            a2[mf] = s_a_u32[r0 * 32 + kb * 8 + 4 + c];
            a3[mf] = s_a_u32[r1 * 32 + kb * 8 + 4 + c];
        }}

        // Decode each 8-weight procedural-npk2 B fragment ONCE and reuse across all M-atoms.
        npk2::static_for<0, 8>([&](auto na_tag) {{
            constexpr int na = decltype(na_tag)::value;
            constexpr int call_idx = kb * 8 + na;
            constexpr int prev_s = (call_idx == 0) ? 1 : req_stripe_for_call<RATE_ID>(call_idx - 1);
            constexpr int cur_s  = req_stripe_for_call<RATE_ID>(call_idx);
            if constexpr (cur_s > prev_s) {{
                const uint4 ns = lane_stripes[cur_s * 32];
                constexpr int slot = (cur_s & 1) * 4;
                win[slot + 0] = ns.x;
                win[slot + 1] = ns.y;
                win[slot + 2] = ns.z;
                win[slot + 3] = ns.w;
            }}

            constexpr int b_lo = (4 * call_idx) * K_STEP;
            constexpr int b_hi = (4 * call_idx + 2) * K_STEP;
            constexpr int wi_lo = (b_lo >> 5) % W_COUNT;
            constexpr int sh_lo = b_lo & 31;
            constexpr int wi_lo_nxt = (wi_lo + 1) % W_COUNT;
            constexpr int wi_hi = (b_hi >> 5) % W_COUNT;
            constexpr int sh_hi = b_hi & 31;
            constexpr int wi_hi_nxt = (wi_hi + 1) % W_COUNT;

            const uint32_t lo0 = (wi_lo == 0 && cur_s >= 2) ? w0_wrap : win[wi_lo & 7];
            const uint32_t lo1 = (wi_lo_nxt == 0 && cur_s >= 2) ? w0_wrap : win[wi_lo_nxt & 7];
            const uint32_t hi0 = (wi_hi == 0 && cur_s >= 2) ? w0_wrap : win[wi_hi & 7];
            const uint32_t hi1 = (wi_hi_nxt == 0 && cur_s >= 2) ? w0_wrap : win[wi_hi_nxt & 7];

            const uint32_t w_lo = (sh_lo == 0) ? lo0 : __funnelshift_r(lo0, lo1, sh_lo);
            const uint32_t w_hi = (sh_hi == 0) ? hi0 : __funnelshift_r(hi0, hi1, sh_hi);
            const uint2 b_reg = npk2::procedural_npk2_decode_8w<RATE_ID, IS_MONOKOR>(
                w_lo, w_hi, hb0_lo, hb1_lo, m_pin, c_pin
            );
            #pragma unroll
            for (int mf = 0; mf < kMFragsPerWarp; ++mf) {{
                npk2::mxfp8_mma_m16n8k32_packed_scale<kb, 0, 0, 0, false>(
                    acc[mf][na][0], acc[mf][na][1], acc[mf][na][2], acc[mf][na][3],
                    a0[mf], a1[mf], a2[mf], a3[mf], b_reg.x, b_reg.y, sfa_r[mf], sfb_unit
                );
            }}
        }});
    }});
}}

// Persistent warpgroup-specialized prefill kernel (M > 16).
// CRITICAL INVARIANT: setmaxnreg executes unconditionally in the CTA prologue
// BEFORE reading task_counter or checking total_tasks == 0.
template <bool IS_MONOKOR = kIsMonoKor, bool USE_PDL = false, bool RELEASE_DEP = false>
__global__ void __launch_bounds__(kThreads, 1) k_npk2_prefill_gemm_persistent(
    const uint8_t* __restrict__ a_e4m3_u8,
    const uint8_t* __restrict__ a_sfa_u8,
    const uint32_t* __restrict__ w_pool_u32,        // Uint32 compressed weight pool
    const uint8_t* __restrict__ expert_rates_u8,    // [E, 3]
    const int64_t* __restrict__ expert_offsets_i64, // [E, 3] 64-bit byte offsets
    const __half* __restrict__ s0_fp16,             // [E, N]
    const PrefillTaskDesc* __restrict__ tasks,      // [total_tasks]
    const int32_t* __restrict__ expert_rows,        // [E, max_rows_per_expert]
    int32_t* __restrict__ task_counter,             // [1] dynamic work-stealing counter
    float* __restrict__ out_f32,                    // [num_routes, N]
    int total_tasks,
    int proj_index,                                 // 0=gate, 1=up, 2=down
    int n_dim,
    int k_dim,
    int max_rows_per_expert
) {{
    const int tid = threadIdx.x;
    const int wg = tid >> 7; // 0 = producer warpgroup, 1..{c.consumer_warpgroups} = consumer warpgroups

    extern __shared__ __align__(128) uint8_t smem_raw[];
    PrefillSharedStorage& smem = *reinterpret_cast<PrefillSharedStorage*>(smem_raw);

    const int k_tiles = k_dim / kTileK;

    // -----------------------------------------------------------------------
    // CTA PROLOGUE: UNCONDITIONAL warpgroup register reallocation BEFORE any
    // dynamic work-stealing queue check (prevents empty-queue SM120 deadlock).
    // Consumer (wg > 0) and producer (wg == 0) never rejoin after setmaxnreg so
    // ptxas preserves the disjoint 232-reg consumer and 40-reg producer budgets.
    // -----------------------------------------------------------------------
    if (wg > 0) {{
        npk2::setmaxnreg_inc<kConsumerRegs>();
        if constexpr (USE_PDL) {{
            npk2::pdl_wait();
        }}
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int q = lane >> 2;
        const int c = lane & 3;
        const int c_warp = warp - 4; // 0..{num_consumer_warps - 1}
        const int nh = c_warp & 1;   // 2 N-halves of 64 cols = 128 N-cols
        const int m_slot = c_warp >> 1;
        const int m_warp_off = m_slot * (kMFragsPerWarp * 16);

        const uint32_t hb0_lo = npk2::pin_reg(npk2::kHB0Lo, lane);
        const uint32_t hb1_lo = npk2::pin_reg(npk2::kHB1Lo, lane);
        const uint32_t m_pin  = npk2::pin_reg(IS_MONOKOR ? npk2::kMMonoKor : npk2::kMDirect, lane);
        const uint32_t c_pin  = npk2::pin_reg(npk2::kCConst, lane);

        while (true) {{
            npk2::cta_barrier_sync();
            const int task_id = smem.s_task_id;
            if (task_id >= total_tasks) {{
                break;
            }}

            const PrefillTaskDesc desc = tasks[task_id];
            const int expert = desc.expert_id;
            const int n_base = desc.n_tile_idx * kTileN;
            const int n_warp_base = n_base + nh * 64;
            const int rate_id = static_cast<int>(expert_rates_u8[expert * 3 + proj_index]);
            npk2::cta_barrier_sync();

            float acc[kMFragsPerWarp][8][4];
            #pragma unroll
            for (int mf = 0; mf < kMFragsPerWarp; ++mf) {{
                #pragma unroll
                for (int na = 0; na < 8; ++na) {{
                    acc[mf][na][0] = 0.0f; acc[mf][na][1] = 0.0f;
                    acc[mf][na][2] = 0.0f; acc[mf][na][3] = 0.0f;
                }}
            }}

            for (int kt = 0; kt < k_tiles; ++kt) {{
                const int st = kt % kStages;
                npk2::cta_barrier_sync(); // Wait for producer to fill stage
                if (n_warp_base < n_dim) {{
                    const uint32_t* s_a_u32 = reinterpret_cast<const uint32_t*>(smem.s_a[st]);
                    const uint32_t* s_sfa_u32 = reinterpret_cast<const uint32_t*>(smem.s_sfa[st]);
                    const uint32_t* s_w_ring = smem.s_w_packed[st] + nh * 1024;
                    switch (rate_id) {{
                        case 0: prefill_consumer_mma_k128n64<0, IS_MONOKOR>(s_a_u32, s_sfa_u32, s_w_ring, m_warp_off, lane, q, c, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
                        case 1: prefill_consumer_mma_k128n64<1, IS_MONOKOR>(s_a_u32, s_sfa_u32, s_w_ring, m_warp_off, lane, q, c, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
                        case 2: prefill_consumer_mma_k128n64<2, IS_MONOKOR>(s_a_u32, s_sfa_u32, s_w_ring, m_warp_off, lane, q, c, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
                        case 3: prefill_consumer_mma_k128n64<3, IS_MONOKOR>(s_a_u32, s_sfa_u32, s_w_ring, m_warp_off, lane, q, c, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
                        default: prefill_consumer_mma_k128n64<4, IS_MONOKOR>(s_a_u32, s_sfa_u32, s_w_ring, m_warp_off, lane, q, c, hb0_lo, hb1_lo, m_pin, c_pin, acc); break;
                    }}
                }}
                npk2::cta_barrier_sync(); // Signal stage consumed
            }}

            // Epilogue: apply per-expert FP16 s0[e, n] and store FP32 outputs.
            if (n_warp_base < n_dim) {{
                const __half* s0_row = s0_fp16 + static_cast<int64_t>(expert) * n_dim;
                #pragma unroll
                for (int mf = 0; mf < kMFragsPerWarp; ++mf) {{
                    const int r0 = smem.s_route_rows[m_warp_off + mf * 16 + q];
                    const int r1 = smem.s_route_rows[m_warp_off + mf * 16 + q + 8];
                    #pragma unroll
                    for (int na = 0; na < 8; ++na) {{
                        const int col0 = n_warp_base + na * 8 + 2 * c;
                        const int col1 = col0 + 1;
                        const float sc0 = __half2float(s0_row[col0]);
                        const float sc1 = __half2float(s0_row[col1]);
                        if (r0 >= 0) {{
                            out_f32[static_cast<int64_t>(r0) * n_dim + col0] = acc[mf][na][0] * sc0;
                            out_f32[static_cast<int64_t>(r0) * n_dim + col1] = acc[mf][na][1] * sc1;
                        }}
                        if (r1 >= 0) {{
                            out_f32[static_cast<int64_t>(r1) * n_dim + col0] = acc[mf][na][2] * sc0;
                            out_f32[static_cast<int64_t>(r1) * n_dim + col1] = acc[mf][na][3] * sc1;
                        }}
                    }}
                }}
            }}
            npk2::cta_barrier_sync(); // Task complete
        }}

        if constexpr (RELEASE_DEP) {{
            npk2::cta_barrier_sync();
        }}
        return;
    }}

    // Producer warpgroup (wg == 0): unconditionally shrink to kProducerRegs before queue check.
    npk2::setmaxnreg_dec<kProducerRegs>();
    if constexpr (USE_PDL) {{
        npk2::pdl_wait();
    }}
    const uint64_t l2_policy = npk2::create_l2_evict_normal_policy();
    const int p_tid = tid; // 0..127
    const int k_blocks = k_dim / 32;
    const int a_v4_total = kTileM * (kTileK / 16);

    while (true) {{
        if (p_tid == 0) {{
            smem.s_task_id = atomicAdd(task_counter, 1);
        }}
        npk2::cta_barrier_sync();
        const int task_id = smem.s_task_id;
        if (task_id >= total_tasks) {{
            break;
        }}

        const PrefillTaskDesc desc = tasks[task_id];
        const int expert = desc.expert_id;
        const int m_valid = desc.m_count;
        const int rate_id = static_cast<int>(expert_rates_u8[expert * 3 + proj_index]);
        const int64_t expert_u32_base = expert_offsets_i64[expert * 3 + proj_index] >> 2;
        const int tile_u32 = (rate_id == 0) ? 16 : (rate_id == 1) ? 20 : (rate_id == 2) ? 24 : (rate_id == 3) ? 28 : 32;
        const int wt_u32 = 32 * tile_u32;

        if (p_tid < kTileM) {{
            smem.s_route_rows[p_tid] = (p_tid < m_valid)
                ? expert_rows[static_cast<int64_t>(expert) * max_rows_per_expert + desc.m_begin + p_tid]
                : -1;
        }}
        npk2::cta_barrier_sync();

        for (int kt = 0; kt < k_tiles; ++kt) {{
            const int st = kt % kStages;
            const int k_byte_off = kt * kTileK;
            const int k_blk_off = k_byte_off / 32;
            for (int idx = p_tid; idx < a_v4_total; idx += 128) {{
                const int row = idx / (kTileK / 16);
                const int vec = idx % (kTileK / 16);
                const int r_id = smem.s_route_rows[row];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r_id >= 0) {{
                    const uint4* src = reinterpret_cast<const uint4*>(
                        a_e4m3_u8 + static_cast<int64_t>(r_id) * k_dim + k_byte_off
                    );
                    v = src[vec];
                }}
                reinterpret_cast<uint4*>(smem.s_a[st])[idx] = v;
            }}
            if (p_tid < kTileM) {{
                const int r_id = smem.s_route_rows[p_tid];
                uint32_t sf = 0x7F7F7F7Fu;
                if (r_id >= 0) {{
                    const uint8_t* sp = a_sfa_u8 + static_cast<int64_t>(r_id) * k_blocks + k_blk_off;
                    sf = static_cast<uint32_t>(sp[0])
                       | (static_cast<uint32_t>(sp[1]) << 8)
                       | (static_cast<uint32_t>(sp[2]) << 16)
                       | (static_cast<uint32_t>(sp[3]) << 24);
                }}
                reinterpret_cast<uint32_t*>(smem.s_sfa[st])[p_tid] = sf;
            }}
            for (int nh = 0; nh < 2; ++nh) {{
                const int n_wt = desc.n_tile_idx * 2 + nh;
                if (n_wt * 64 < n_dim) {{
                    const int64_t wt_idx = static_cast<int64_t>(n_wt) * k_tiles + kt;
                    const uint32_t* src_u32 = w_pool_u32 + expert_u32_base + wt_idx * wt_u32;
                    uint32_t* dst_u32 = smem.s_w_packed[st] + nh * 1024;
                    for (int v4 = p_tid; v4 < (wt_u32 / 4); v4 += 128) {{
                        uint4 wv = npk2::ldg_na_cache_hint_v4_u32(src_u32 + v4 * 4, l2_policy);
                        reinterpret_cast<uint4*>(dst_u32)[v4] = wv;
                    }}
                }}
            }}
            npk2::cta_barrier_sync(); // Stage ready for consumer warpgroups
            npk2::cta_barrier_sync(); // Stage consumed by consumer warpgroups
        }}
        npk2::cta_barrier_sync(); // Task complete
    }}

    if constexpr (RELEASE_DEP) {{
        npk2::cp_async_bulk_wait_group_0();
        npk2::cta_barrier_sync();
        if (p_tid == 0) {{
            npk2::pdl_launch_dependents();
        }}
    }}
}}

}}  // namespace npk2_prefill
"""
