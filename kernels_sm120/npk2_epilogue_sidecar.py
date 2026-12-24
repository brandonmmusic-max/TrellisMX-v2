# SPDX-License-Identifier: Apache-2.0
"""Dense MXFP8 per-row FP16 ``s0_dense`` epilogue hook and fused Rank-64 BF16 PostFFN sidecar.

Implements the two sub-0.001-bpw TrellisMX v2 serving epilogue extensions for
DeepSeek-V4.1-Flash-1214 (``H = 5120``, 40 layers, ``TP = 2`` primary):

1. **Per-row FP16 ``s0_dense[N]`` dense MXFP8 epilogue hook (zero GEMM latency):**
   Fuses ``acc[m, n] *= float(s0_dense[n])`` directly into the dense MXFP8 MLA
   and shared-expert GEMM accumulator store before BF16/FP16 conversion,
   eliminating the UE8M0 power-of-two octave floor with zero extra HBM pass and
   zero additional kernel launch (``< 5 MB`` total across 40 layers).
2. **Fused Rank-64 BF16 Per-Layer MoE Residual Sidecar for ``PostFFN``:**
   Computes ``y += U_l @ (V_l^T @ x)`` (``5120 -> 64 -> 5120``, FP32 inner
   accumulation, BF16 weights: ``1,310,720 B = 1.25 MiB/layer``,
   ``26,214,400 B = 25.0 MiB/GPU`` at ``TP = 2`` when rank-sharded pre-AllReduce)
   fused with the ``PostFFN`` shared ``H512^T`` inverse transform, shared
   ``down_svh`` boundary vector (strictly separate from per-expert ``s0_down``),
   shared expert output, and residual stream addition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from .npk2_ptx_intrinsics import HAS_CUTLASS_DSL

if HAS_CUTLASS_DSL:
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op
else:  # pragma: no cover
    Float32 = Int32 = Int64 = Uint32 = object  # type: ignore[assignment,misc]
    llvm = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]

    def dsl_user_op(fn):  # type: ignore[misc]
        return fn


__all__ = [
    "DS41_HIDDEN_SIZE",
    "DS41_NUM_LAYERS",
    "DS41_SIDECAR_RANK",
    "S0_DENSE_MAX_TOTAL_BYTES",
    "DenseS0EpilogueHook",
    "PostFFNSidecarConfig",
    "PostFFNSidecarLedger",
    "apply_s0_dense_epilogue_f32_pair",
    "apply_s0_dense_epilogue_reference",
    "compute_postffn_sidecar_ledger",
    "generate_epilogue_sidecar_cuda_source",
    "ld_s0_dense_f16_pair_to_f32",
    "online_hadamard_h512_cpu",
    "postffn_sidecar_reference",
    "validate_s0_dense_fp16",
]

DS41_HIDDEN_SIZE = 5120
DS41_NUM_LAYERS = 40
DS41_SIDECAR_RANK = 64
S0_DENSE_MAX_TOTAL_BYTES = 5 * 1024 * 1024  # < 5 MiB ceiling across 40 layers
_FP16_MIN_NORMAL = float(2.0**-14)


# --------------------------------------------------------------------------- #
# 1. Per-Row FP16 s0_dense[N] Epilogue Scaling Hook
# --------------------------------------------------------------------------- #


def validate_s0_dense_fp16(
    s0_dense_fp16: torch.Tensor,
    *,
    expected_rows: int | None = None,
    reject_subnormal: bool = True,
) -> None:
    """Fail-closed validation of per-row FP16 ``s0_dense[N]`` epilogue scales."""
    if not isinstance(s0_dense_fp16, torch.Tensor):
        raise TypeError(
            f"s0_dense_fp16 must be a torch.Tensor; got {type(s0_dense_fp16).__name__}"
        )
    if s0_dense_fp16.ndim != 1:
        raise ValueError(
            f"s0_dense_fp16 must be 1D [N]; got shape {tuple(s0_dense_fp16.shape)}"
        )
    if s0_dense_fp16.dtype != torch.float16:
        raise ValueError(
            f"s0_dense_fp16 must have dtype torch.float16; got {s0_dense_fp16.dtype}"
        )
    if s0_dense_fp16.storage_offset() != 0:
        raise ValueError(
            f"s0_dense_fp16 must have storage_offset == 0; got {s0_dense_fp16.storage_offset()}"
        )
    if not s0_dense_fp16.is_contiguous():
        raise ValueError("s0_dense_fp16 must be contiguous")
    if expected_rows is not None and int(s0_dense_fp16.shape[0]) != int(expected_rows):
        raise ValueError(
            f"s0_dense_fp16 length {s0_dense_fp16.shape[0]} != expected N={expected_rows}"
        )
    vals = s0_dense_fp16.detach().to(torch.float32)
    if not bool(torch.isfinite(vals).all()):
        raise ValueError("s0_dense_fp16 contains NaN or Inf values")
    if bool((vals <= 0.0).any()):
        raise ValueError("s0_dense_fp16 must be strictly positive (zero/negative rejected)")
    if reject_subnormal and bool((vals < _FP16_MIN_NORMAL).any()):
        raise ValueError(
            f"s0_dense_fp16 contains FP16 subnormal entries (< {_FP16_MIN_NORMAL})"
        )


@dsl_user_op
def ld_s0_dense_f16_pair_to_f32(
    s0_base_ptr: Int64, col_even: Int32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load two adjacent FP16 ``s0_dense`` scales (``col_even, col_even + 1``) as FP32.

    Uses a single coalesced 32-bit ``ld.global.nc.b32`` + hardware ``cvt.f32.f16``
    pair matching the ``(2*c, 2*c + 1)`` column layout of SM120 QMMA accumulators.
    """
    if not HAS_CUTLASS_DSL:  # pragma: no cover
        raise RuntimeError("nvidia-cutlass-dsl is required for CuTe-DSL epilogue ops")
    addr = Int64(s0_base_ptr) + Int64(col_even) * Int64(2)
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [addr.ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 raw32;
            .reg .b16 h0, h1;
            ld.global.nc.b32 raw32, [$2];
            mov.b32 {h0, h1}, raw32;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """,
        "=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def apply_s0_dense_epilogue_f32_pair(
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    s0_base_ptr: Int64,
    col_even: Int32,
    alpha: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Float32, Float32, Float32, Float32]:
    """Scale one QMMA accumulator quad ``(d0..d3)`` by ``alpha * s0_dense[col_even..+1]``."""
    s0, s1 = ld_s0_dense_f16_pair_to_f32(s0_base_ptr, col_even, loc=loc, ip=ip)
    k0 = Float32(alpha) * s0
    k1 = Float32(alpha) * s1
    return (
        Float32(d0) * k0,
        Float32(d1) * k1,
        Float32(d2) * k0,
        Float32(d3) * k1,
    )


@dataclass(frozen=True)
class DenseS0EpilogueHook:
    """Declarative dense MXFP8 epilogue hook binding ``s0_dense[N]`` to a GEMM."""

    matrix_name: str
    out_features: int
    s0_dense_fp16: torch.Tensor
    alpha: float = 1.0
    has_residual: bool = False

    def __post_init__(self) -> None:
        validate_s0_dense_fp16(
            self.s0_dense_fp16, expected_rows=self.out_features, reject_subnormal=True
        )

    @property
    def nbytes(self) -> int:
        return int(self.s0_dense_fp16.numel() * self.s0_dense_fp16.element_size())

    def apply_reference(
        self,
        gemm_acc_f32: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        return apply_s0_dense_epilogue_reference(
            gemm_acc_f32,
            self.s0_dense_fp16,
            alpha=self.alpha,
            residual=residual if self.has_residual else None,
            out_dtype=out_dtype,
        )


def apply_s0_dense_epilogue_reference(
    gemm_acc_f32: torch.Tensor,
    s0_dense_fp16: torch.Tensor,
    *,
    alpha: float = 1.0,
    residual: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact FP32 epilogue scaling ``out = (alpha * s0_dense[n]) * acc[m, n] + residual``."""
    validate_s0_dense_fp16(s0_dense_fp16, expected_rows=int(gemm_acc_f32.shape[-1]))
    scale = s0_dense_fp16.to(device=gemm_acc_f32.device, dtype=torch.float32) * float(alpha)
    y = gemm_acc_f32.to(torch.float32) * scale.unsqueeze(0)
    if residual is not None:
        y = y + residual.to(device=gemm_acc_f32.device, dtype=torch.float32)
    return y.to(out_dtype)


# --------------------------------------------------------------------------- #
# 2. Fused Rank-64 BF16 Per-Layer MoE Residual Sidecar (PostFFN)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PostFFNSidecarConfig:
    """Configuration and TP-placement contract for the Rank-64 BF16 MoE residual sidecar."""

    hidden_size: int = DS41_HIDDEN_SIZE
    rank_full: int = DS41_SIDECAR_RANK
    tp_size: int = 2
    tp_placement: Literal[
        "pre_allreduce_rank_sharded", "post_allreduce_replicated"
    ] = "pre_allreduce_rank_sharded"
    apply_inverse_h512: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or (self.hidden_size % 512) != 0:
            raise ValueError(
                f"hidden_size must be a positive multiple of 512 (for H512); got {self.hidden_size}"
            )
        if self.rank_full <= 0 or (self.rank_full % 16) != 0:
            raise ValueError(f"rank_full must be a positive multiple of 16; got {self.rank_full}")
        if self.tp_size < 1:
            raise ValueError(f"tp_size must be >= 1; got {self.tp_size}")
        if self.tp_placement == "pre_allreduce_rank_sharded" and (
            self.rank_full % self.tp_size != 0
        ):
            raise ValueError(
                f"pre_allreduce_rank_sharded requires rank_full ({self.rank_full}) "
                f"divisible by tp_size ({self.tp_size})"
            )

    @property
    def rank_local(self) -> int:
        if self.tp_placement == "pre_allreduce_rank_sharded":
            return self.rank_full // self.tp_size
        return self.rank_full


@dataclass(frozen=True)
class PostFFNSidecarLedger:
    """Exact integer byte ledger for per-layer and per-GPU sidecar storage."""

    hidden_size: int
    rank_full: int
    rank_local: int
    num_layers: int
    tp_size: int
    tp_placement: str
    bytes_per_layer_full: int
    bytes_per_layer_gpu: int
    bytes_total_full: int
    bytes_total_gpu: int
    mib_per_layer_full: float
    mib_total_gpu: float
    effective_bpw_overhead: float


def compute_postffn_sidecar_ledger(
    cfg: PostFFNSidecarConfig,
    *,
    num_layers: int = DS41_NUM_LAYERS,
    total_routed_params: int = 40 * 384 * 3 * 5120 * 2304,
) -> PostFFNSidecarLedger:
    """Return exact integer byte and MiB counts (avoiding MB/MiB unit conflation)."""
    b_layer_full = 2 * cfg.hidden_size * cfg.rank_full * 2  # U_l + V_l in BF16
    b_layer_gpu = 2 * cfg.hidden_size * cfg.rank_local * 2
    b_total_full = b_layer_full * num_layers
    b_total_gpu = b_layer_gpu * num_layers
    bpw = (b_total_full * 8.0) / float(total_routed_params)
    return PostFFNSidecarLedger(
        hidden_size=cfg.hidden_size,
        rank_full=cfg.rank_full,
        rank_local=cfg.rank_local,
        num_layers=num_layers,
        tp_size=cfg.tp_size,
        tp_placement=cfg.tp_placement,
        bytes_per_layer_full=b_layer_full,
        bytes_per_layer_gpu=b_layer_gpu,
        bytes_total_full=b_total_full,
        bytes_total_gpu=b_total_gpu,
        mib_per_layer_full=b_layer_full / float(1 << 20),
        mib_total_gpu=b_total_gpu / float(1 << 20),
        effective_bpw_overhead=bpw,
    )


def online_hadamard_h512_cpu(x: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Exact orthonormal block-512 Walsh-Hadamard transform (self-inverse ``H512^T = H512``)."""
    t = (
        x.detach().to(torch.float32)
        if isinstance(x, torch.Tensor)
        else torch.from_numpy(np.asarray(x, dtype=np.float32))
    )
    if t.shape[-1] % 512 != 0:
        raise ValueError(f"H512 requires last dim divisible by 512; got {t.shape[-1]}")
    orig_shape = t.shape
    y = t.reshape(-1, 512).clone()
    h = 1
    while h < 512:
        y = y.reshape(-1, 512 // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 512)
        h <<= 1
    y = y * float(1.0 / np.sqrt(512.0))
    return y.reshape(orig_shape)


def postffn_sidecar_reference(
    *,
    x_input: torch.Tensor,
    moe_sum: torch.Tensor,
    u_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    down_svh: torch.Tensor | None = None,
    shared_expert: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    apply_inverse_h512: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact PostFFN reference implementing the frozen operation order.

    Order:
    1. ``moe_term = H512^T(moe_sum)`` if ``apply_inverse_h512`` else ``moe_sum``
       (per-expert ``s0_down`` was ALREADY applied before expert summation in FC2).
    2. ``moe_term = moe_term * down_svh`` (shared boundary vector, strictly distinct from ``s0_down``).
    3. ``sidecar_delta = (x_input @ V_l) @ U_l^T`` in FP32 accumulation (``U_l, V_l: [H, R] bf16``).
    4. ``y = moe_term + sidecar_delta + shared_expert + residual`` cast to ``out_dtype``.
    """
    for name, tensor in (("u_bf16", u_bf16), ("v_bf16", v_bf16)):
        if tensor.storage_offset() != 0 or not tensor.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous with storage_offset == 0 "
                f"(got offset={tensor.storage_offset()}, contiguous={tensor.is_contiguous()})"
            )
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be torch.bfloat16; got {tensor.dtype}")
    if u_bf16.shape != v_bf16.shape or u_bf16.ndim != 2:
        raise ValueError(
            f"u_bf16 and v_bf16 must share 2D shape [H, R]; got {tuple(u_bf16.shape)} vs {tuple(v_bf16.shape)}"
        )

    dev = moe_sum.device
    moe_f32 = moe_sum.to(torch.float32)
    if apply_inverse_h512:
        moe_f32 = online_hadamard_h512_cpu(moe_f32).to(dev)
    if down_svh is not None:
        moe_f32 = moe_f32 * down_svh.to(device=dev, dtype=torch.float32).unsqueeze(0)

    x_f32 = x_input.to(device=dev, dtype=torch.float32)
    v_f32 = v_bf16.to(device=dev, dtype=torch.float32)
    u_f32 = u_bf16.to(device=dev, dtype=torch.float32)
    z_f32 = torch.matmul(x_f32, v_f32)  # [M, R]
    sidecar_f32 = torch.matmul(z_f32, u_f32.t())  # [M, H]

    y = moe_f32 + sidecar_f32
    if shared_expert is not None:
        y = y + shared_expert.to(device=dev, dtype=torch.float32)
    if residual is not None:
        y = y + residual.to(device=dev, dtype=torch.float32)
    return y.to(out_dtype)


# --------------------------------------------------------------------------- #
# Standalone SM120 CUDA C++ Source Generator (nvcc -O3 -arch=sm_120a)
# --------------------------------------------------------------------------- #


def generate_epilogue_sidecar_cuda_source() -> str:
    """Generate standalone SM120 CUDA C++ kernels for ``s0_dense`` epilogue & Rank-64 PostFFN sidecar."""
    return """// Clean-room SM120 (sm_120a) Dense s0 Epilogue & Rank-64 BF16 PostFFN Residual Sidecar
#ifndef NPK2_EPILOGUE_SIDECAR_CUH
#define NPK2_EPILOGUE_SIDECAR_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace npk2_epilogue {

// ============================================================================
// 1. Zero-Latency Per-Row FP16 s0_dense[N] Dense MXFP8 GEMM Epilogue Functor
// ============================================================================
struct DenseS0EpilogueFunctor {
    const __half* __restrict__ s0_dense_fp16; // [N], strictly positive normal FP16
    float alpha;

    __device__ __forceinline__ void apply_qmma_quad(
        float& d0, float& d1, float& d2, float& d3,
        int col_even
    ) const {
        const __half2 h2 = *reinterpret_cast<const __half2*>(s0_dense_fp16 + col_even);
        const float2 sf = __half22float2(h2);
        const float k0 = alpha * sf.x;
        const float k1 = alpha * sf.y;
        d0 *= k0;
        d1 *= k1;
        d2 *= k0;
        d3 *= k1;
    }
};

// Standalone verification kernel applying per-row FP16 s0_dense[N] + optional residual.
__global__ void k_dense_mxfp8_s0_epilogue_apply(
    const float* __restrict__ gemm_acc_f32,   // [M, N]
    const __half* __restrict__ s0_dense_fp16, // [N]
    const __nv_bfloat16* __restrict__ residual_bf16, // optional [M, N] or nullptr
    __nv_bfloat16* __restrict__ out_bf16,     // [M, N]
    int m_rows,
    int n_cols,
    float alpha
) {
    const int col_pair = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int row = blockIdx.y;
    if (row >= m_rows || col_pair + 1 >= n_cols) return;

    const __half2 h2 = *reinterpret_cast<const __half2*>(s0_dense_fp16 + col_pair);
    const float2 sf = __half22float2(h2);
    const int64_t idx = static_cast<int64_t>(row) * n_cols + col_pair;
    float y0 = gemm_acc_f32[idx + 0] * (alpha * sf.x);
    float y1 = gemm_acc_f32[idx + 1] * (alpha * sf.y);
    if (residual_bf16 != nullptr) {
        const __nv_bfloat162 r2 = *reinterpret_cast<const __nv_bfloat162*>(residual_bf16 + idx);
        const float2 rf = __bfloat1622float2(r2);
        y0 += rf.x;
        y1 += rf.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx) = __float22bfloat162_rn(make_float2(y0, y1));
}

// ============================================================================
// 2. Shared Inverse H512 FWHT (in-place on [M, H], H % 512 == 0)
// ============================================================================
__global__ void k_postffn_inv_h512_f32(
    float* __restrict__ moe_sum_f32,
    int m_rows,
    int hidden_dim
) {
    const int blocks_per_row = hidden_dim / 512;
    const int blk_global = blockIdx.x;
    const int row = blk_global / blocks_per_row;
    const int blk = blk_global % blocks_per_row;
    if (row >= m_rows) return;

    __shared__ float smem[512];
    const int tid = threadIdx.x; // 256 threads, 2 elements per thread
    float* base = moe_sum_f32 + static_cast<int64_t>(row) * hidden_dim + blk * 512;
    smem[tid]       = base[tid];
    smem[tid + 256] = base[tid + 256];
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 512; step <<= 1) {
        // Each thread executes one butterfly pair (idx0, idx1) with distance = step.
        const int low_mask = step - 1;
        const int idx0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
        const int idx1 = idx0 + step;
        const float a = smem[idx0];
        const float b = smem[idx1];
        __syncthreads();
        smem[idx0] = a + b;
        smem[idx1] = a - b;
        __syncthreads();
    }
    constexpr float kInvSqrt512 = 0.04419417382415922f;
    base[tid]       = smem[tid]       * kInvSqrt512;
    base[tid + 256] = smem[tid + 256] * kInvSqrt512;
}

// ============================================================================
// 3. Fused Rank-64 (or TP-Sharded Rank-32) BF16 MoE Residual Sidecar (PostFFN)
//    Stage 1: z[m, r] = sum_{h=0}^{H-1} x[m, h] * V_l[h, r]  ([M, H] @ [H, R])
//    Stage 2: y[m, h] = down_svh[h] * moe[m, h] + shared[m, h] + residual[m, h]
//                       + sum_{r=0}^{R-1} z[m, r] * U_l[h, r]
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_postffn_sidecar_proj_v_f32(
    const __nv_bfloat16* __restrict__ x_bf16,  // [M, H]
    const __nv_bfloat16* __restrict__ v_bf16,  // [H, R] (contiguous row-major)
    float* __restrict__ z_f32,                 // [M, R]
    int m_rows,
    int hidden_dim,
    int rank
) {
    // Grid: (1, m_rows), Block: 256 threads.
    // Partition 256 threads into G = 256 / rank groups of `rank` contiguous lanes
    // (rank in {16, 32, 64}) so reads from v_bf16[h, 0..rank-1] are 100% coalesced
    // while x_bf16[m, h] broadcasts from L1 across the group.
    const int m = blockIdx.y;
    if (m >= m_rows) return;

    const int tid = threadIdx.x;
    const int r = tid % rank;
    const int grp = tid / rank;
    const int num_grps = blockDim.x / rank;

    const __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(m) * hidden_dim;
    float acc = 0.0f;
    if (grp < num_grps) {
        for (int h = grp; h < hidden_dim; h += num_grps) {
            const float xv = __bfloat162float(x_row[h]);
            const float vv = __bfloat162float(v_bf16[static_cast<int64_t>(h) * rank + r]);
            acc = fmaf(xv, vv, acc);
        }
    }

    __shared__ float s_partial[256];
    s_partial[tid] = acc;
    __syncthreads();

    if (tid < rank) {
        float sum = 0.0f;
        for (int g = 0; g < num_grps; ++g) {
            sum += s_partial[g * rank + tid];
        }
        z_f32[static_cast<int64_t>(m) * rank + tid] = sum;
    }
}

__global__ void __launch_bounds__(256, 4) k_postffn_sidecar_fuse_u_bf16(
    const float* __restrict__ moe_sum_f32,            // [M, H] (after per-expert s0_down & optional H512^T)
    const float* __restrict__ z_f32,                  // [M, R]
    const __nv_bfloat16* __restrict__ u_bf16,         // [H, R] (contiguous row-major)
    const __half* __restrict__ down_svh_fp16,         // optional [H] shared boundary scale
    const __nv_bfloat16* __restrict__ shared_bf16,    // optional [M, H]
    const __nv_bfloat16* __restrict__ residual_bf16,  // optional [M, H]
    __nv_bfloat16* __restrict__ out_bf16,             // [M, H]
    int m_rows,
    int hidden_dim,
    int rank
) {
    // Grid: (ceil(H / 256), M), Block: 256 threads (1 hidden channel per thread).
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= m_rows) return;

    // Cache z[m, 0..R-1] in SMEM once per CTA (<= 256 B for R <= 64).
    extern __shared__ float s_z[];
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_z[r] = z_f32[static_cast<int64_t>(m) * rank + r];
    }
    __syncthreads();
    if (h >= hidden_dim) return;

    const __nv_bfloat16* u_row = u_bf16 + static_cast<int64_t>(h) * rank;
    float sidecar = 0.0f;
    // Vectorized BF16x2 loads along rank (R is multiple of 16).
    const int r_pairs = rank >> 1;
    const __nv_bfloat162* u_row2 = reinterpret_cast<const __nv_bfloat162*>(u_row);
    #pragma unroll 4
    for (int rp = 0; rp < r_pairs; ++rp) {
        const float2 uf = __bfloat1622float2(u_row2[rp]);
        sidecar = fmaf(uf.x, s_z[2 * rp + 0], sidecar);
        sidecar = fmaf(uf.y, s_z[2 * rp + 1], sidecar);
    }

    const int64_t idx = static_cast<int64_t>(m) * hidden_dim + h;
    float y = moe_sum_f32[idx];
    if (down_svh_fp16 != nullptr) {
        y *= __half2float(down_svh_fp16[h]);
    }
    y += sidecar;
    if (shared_bf16 != nullptr) {
        y += __bfloat162float(shared_bf16[idx]);
    }
    if (residual_bf16 != nullptr) {
        y += __bfloat162float(residual_bf16[idx]);
    }
    out_bf16[idx] = __float2bfloat16_rn(y);
}

}  // namespace npk2_epilogue
#endif  // NPK2_EPILOGUE_SIDECAR_CUH
"""
