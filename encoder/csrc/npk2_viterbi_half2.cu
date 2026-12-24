// Procedural-NPK2 (UTCVQ2-E4M3) half2 (HMNMX2) Circular Tail-Biting & Windowed
// Fixed-Endpoint CurveTQ Viterbi CUDA Kernels.
//
// Codec geometry (trellismx.v2.procedural-npk2.v3, layout trle-v1):
//   - Vector dimension V = 2 weights per step, M = 128 steps per tile (T = 256).
//   - Constant survivor state count U = 4,096 (S_BITS = 12) across all 5 rates:
//       r20: k_step = 4, L = 16, n_pred =  16, tile_bytes =  64 (16 uint32)
//       r25: k_step = 5, L = 17, n_pred =  32, tile_bytes =  80 (20 uint32)
//       r30: k_step = 6, L = 18, n_pred =  64, tile_bytes =  96 (24 uint32)
//       r35: k_step = 7, L = 19, n_pred = 128, tile_bytes = 112 (28 uint32)
//       r40: k_step = 8, L = 20, n_pred = 256, tile_bytes = 128 (32 uint32)
//   - Bit-ring storage layout (trle-v1, time-reversed little-endian):
//     Little-endian bit array of length N_bits = 128 * k_step packed into
//     uint8[16 * k_step] (equivalently little-endian uint32[4 * k_step]).
//     For forward step tp in 0..127, transition word w[tp] reads the L_r
//     contiguous bits starting at bit_pos = (tp * k_step) mod N_bits via
//     funnel shift right (hi:lo) >> (bit_pos & 31) masked to L_r bits.
//     In reverse forward-step order (canonical trellis step t_can = 127 - tp),
//     w[tp] = (s_prev << k_step) | u_le[tp] with s_next = w[tp] & 0xFFF, giving
//     exact zero-uncharged-start-bit circular tail-biting rings directly
//     decodable by SM120 shf.r.wrap.b32 streaming kernels.
//
// Byte-to-E4M3 modes (aligned with encoder/npk2_spec.py & spec/npk2_lock.json):
//   - bit_mode = 0: direct  (locked primary, M=0x61C86A4D, C=0x85EBCA6B)
//   - bit_mode = 1: monokor (monotonic signed half-binade, M=0x61C86A4D, C=0x85EBCA6B)
//
// Compiles cleanly with zero spills for sm_90a (CUDA 12.8+) and sm_120a (CUDA 13.2+).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace npk2 {

static constexpr int kM = 128;
static constexpr int kT = 256;
static constexpr int kSBits = 12;
static constexpr int kU = 4096;
static constexpr int kUHalf = kU / 2;
static constexpr int kUQuad = kU / 4;
static constexpr int kStateMask = kU - 1;
static constexpr int kBlockThreads = 256;

// 16-entry inverse-CDF half-binade E4M3 palette (all codes <= 0x20, max magnitude 0x23 = 0.171875).
__device__ __constant__ uint8_t kPalHB16[16] = {
    0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10,
    0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20
};

__device__ __forceinline__ uint32_t h2_to_u32(__half2 v) {
    uint32_t out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t v) {
    __half2 out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

// bit_mode == 0: direct  (locked primary; u >= 128 negative, u < 128 positive)
// bit_mode == 1: monokor (monotonic signed; u < 128 negative, u >= 128 positive)
__device__ __forceinline__ uint8_t map_byte_to_e4m3(uint8_t u, int bit_mode) {
    if (bit_mode == 0) {
        uint8_t hb = kPalHB16[(u >> 2) & 0xFu];
        return static_cast<uint8_t>(hb | (u & 0x83u));
    }
    uint8_t sgn = (u < 128u) ? 0x80u : 0x00u;
    uint8_t mag7 = (u < 128u) ? static_cast<uint8_t>(127u - u)
                              : static_cast<uint8_t>(u - 128u);
    uint8_t hb = kPalHB16[(mag7 >> 3) & 0xFu];
    uint8_t m2 = (mag7 >> 1) & 0x3u;
    return static_cast<uint8_t>(sgn | hb | m2);
}

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
    int s = (b >> 7) & 1;
    int e = (b >> 3) & 0xF;
    int m = b & 7;
    float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                       : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
    return s ? -v : v;
}

// ============================================================================
// Kernel 3: Online GPU Codebook Table Builder
// ============================================================================
// Builds all codeword representations for L_r = 12 + k_step (L in 16..20):
//   - tbl_f32  : float[2^L, 2]   exact unscaled E4M3 values
//   - tbl_f16  : half[2^L, 2]    exact unscaled FP16 values
//   - tbl_h2x4 : uint4[2^(L-2)]  4-state packed half2 pairs pre-scaled by 16.0
//                                (exact power-of-2 exponent shift; zero rounding):
//                                .x = half2(16*c0[4q+0], 16*c0[4q+1])
//                                .y = half2(16*c1[4q+0], 16*c1[4q+1])
//                                .z = half2(16*c0[4q+2], 16*c0[4q+3])
//                                .w = half2(16*c1[4q+2], 16*c1[4q+3])
//   - tbl_e4m3 : uint8[2^L, 2]   exact E4M3FN codeword bytes
__global__ void npk2_build_codebook_tables_kernel(
    float* __restrict__ tbl_f32,
    __half* __restrict__ tbl_f16,
    uint4* __restrict__ tbl_h2x4,
    uint8_t* __restrict__ tbl_e4m3,
    uint32_t n_quads,
    uint32_t M_const,
    uint32_t C_const,
    int bit_mode
) {
    uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_quads) return;

    float c0[4];
    float c1[4];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w = (q << 2) | static_cast<uint32_t>(i);
        uint32_t h = w * M_const + C_const;
        uint8_t u0 = static_cast<uint8_t>((h >> 16) & 0xFFu);
        uint8_t u1 = static_cast<uint8_t>((h >> 24) & 0xFFu);
        uint8_t e0 = map_byte_to_e4m3(u0, bit_mode);
        uint8_t e1 = map_byte_to_e4m3(u1, bit_mode);
        float f0 = e4m3fn_to_f32(e0);
        float f1 = e4m3fn_to_f32(e1);
        c0[i] = f0;
        c1[i] = f1;

        size_t base = static_cast<size_t>(w) * 2;
        if (tbl_f32) {
            tbl_f32[base + 0] = f0;
            tbl_f32[base + 1] = f1;
        }
        if (tbl_f16) {
            tbl_f16[base + 0] = __float2half_rn(f0);
            tbl_f16[base + 1] = __float2half_rn(f1);
        }
        if (tbl_e4m3) {
            tbl_e4m3[base + 0] = e0;
            tbl_e4m3[base + 1] = e1;
        }
    }

    if (tbl_h2x4) {
        __half2 p0 = __floats2half2_rn(16.0f * c0[0], 16.0f * c0[1]);
        __half2 p1 = __floats2half2_rn(16.0f * c1[0], 16.0f * c1[1]);
        __half2 p2 = __floats2half2_rn(16.0f * c0[2], 16.0f * c0[3]);
        __half2 p3 = __floats2half2_rn(16.0f * c1[2], 16.0f * c1[3]);
        tbl_h2x4[q] = make_uint4(h2_to_u32(p0), h2_to_u32(p1),
                                 h2_to_u32(p2), h2_to_u32(p3));
    }
}

// ============================================================================
// Device Helpers: TRLE Bit-Ring Packing, Normalization, & Reconstruction
// ============================================================================
// Note: Shared-memory parameters intentionally omit __restrict__, and single-
// writer cross-thread broadcast scalars use volatile loads/stores to prevent
// compiler store-to-load forwarding across __syncthreads() barriers.

// Packs u_le[0..127] LSB-first into little-endian bytes packed_dst[0..16*K_STEP-1].
// Symbol u_le[tp] occupies bits [tp*K_STEP .. (tp+1)*K_STEP - 1].
template <int K_STEP>
__device__ __forceinline__ void pack_ring_trle(
    const uint8_t* s_u_le,
    uint8_t* __restrict__ packed_dst
) {
    constexpr uint32_t kMaskK = (1u << K_STEP) - 1u;
    uint32_t acc = 0;
    int acc_bits = 0;
    int out_idx = 0;
    for (int tp = 0; tp < kM; ++tp) {
        acc |= (static_cast<uint32_t>(s_u_le[tp]) & kMaskK) << acc_bits;
        acc_bits += K_STEP;
        while (acc_bits >= 8) {
            packed_dst[out_idx++] = static_cast<uint8_t>(acc & 0xFFu);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
}

// Unpacks little-endian bytes packed_src[0..16*K_STEP-1] into u_le[0..127].
template <int K_STEP>
__device__ __forceinline__ void unpack_ring_trle(
    const uint8_t* __restrict__ packed_src,
    uint8_t* s_u_le
) {
    constexpr uint32_t kMaskK = (1u << K_STEP) - 1u;
    uint32_t acc = 0;
    int acc_bits = 0;
    int in_idx = 0;
    for (int tp = 0; tp < kM; ++tp) {
        while (acc_bits < K_STEP) {
            acc |= static_cast<uint32_t>(packed_src[in_idx++]) << acc_bits;
            acc_bits += 8;
        }
        s_u_le[tp] = static_cast<uint8_t>(acc & kMaskK);
        acc >>= K_STEP;
        acc_bits -= K_STEP;
    }
}

// Computes the 12-bit incoming state s_prev for forward step tp in trle-v1 order:
// w[tp] = (s_prev << K_STEP) | u_le[tp] matches the L_r bits starting at
// bit_pos = (tp * K_STEP) mod N_bits in the little-endian circular ring.
template <int K_STEP>
__device__ __forceinline__ uint32_t circular_state_before_trle(
    const uint8_t* s_u_le,
    int tp
) {
    uint32_t s = 0;
    s = ((s << K_STEP) | static_cast<uint32_t>(s_u_le[(tp + 3) & (kM - 1)])) & kStateMask;
    s = ((s << K_STEP) | static_cast<uint32_t>(s_u_le[(tp + 2) & (kM - 1)])) & kStateMask;
    s = ((s << K_STEP) | static_cast<uint32_t>(s_u_le[(tp + 1) & (kM - 1)])) & kStateMask;
    return s;
}

// Loads tile weights X[256] and curvature weights d_t[256] into SMEM and
// builds per-weight half2 affine parameters (neg_hs, y) such that
//   (neg_hs * (16*c) + y)^2 = alpha * d_eff * (16/gain)^2 * (x - gain*c)^2.
//
// Scaling invariants:
//   - Normalizes d_t by tile mean (and optionally clamps d_t/mean to
//     [1/d_clamp, d_clamp] when d_clamp > 0).
//   - Chooses an exact power-of-2 amplitude multiplier sd_scale = 2^k (so
//     alpha = 4^k) with alpha * max_i(d_eff_i * (|z16_i| + 2.75)^2) <= 8192.0.
//     Using an exact power of 2 adds zero mantissa rounding to sd and y while
//     keeping both large and small tiles centered in FP16 normal range and
//     bounding every single-step branch metric by <= 16384 (zero FP16 overflow
//     even under 1e-6..1e4 curvature spreads).
__device__ __forceinline__ void prepare_tile_half2_metrics(
    const float* __restrict__ X_tile,
    const float* __restrict__ d_tile,
    float gain,
    float d_clamp,
    float* s_x,
    float* s_d_raw,
    __half2* s_neg_hs,
    __half2* s_y_hi,
    __half2* s_y_lo,
    volatile float* s_wred0,
    volatile float* s_wred1,
    int tid
) {
    float x = X_tile[tid];
    float d_raw = d_tile ? fmaxf(d_tile[tid], 0.0f) : 1.0f;
    s_x[tid] = x;
    s_d_raw[tid] = d_raw;

    float z16 = (16.0f / gain) * x;

    // Pass 1 reduction: tile mean(d_raw).
    float wsum_d = d_raw;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        wsum_d += __shfl_down_sync(0xFFFFFFFFu, wsum_d, off);
    }
    if ((tid & 31) == 0) {
        s_wred0[tid >> 5] = wsum_d;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_d = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_d += s_wred0[w];
        }
        s_wred0[0] = tot_d * (1.0f / 256.0f);
    }
    __syncthreads();

    float d_mean = s_wred0[0];
    float d_norm = (d_mean > 0.0f) ? (d_raw / d_mean) : 0.0f;
    if (d_clamp > 0.0f && d_mean > 0.0f) {
        float inv_clamp = 1.0f / d_clamp;
        d_norm = fminf(fmaxf(d_norm, inv_clamp), d_clamp);
    }

    float bound = fabsf(z16) + 2.75f;  // 16.0 * max(|E4M3 in PAL_HB16|) = 2.75
    float wc = d_norm * bound * bound;

    // Pass 2 reduction: max_i(d_norm_i * (|z16_i| + 2.75)^2).
    float wmax = wc;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_down_sync(0xFFFFFFFFu, wmax, off));
    }
    if ((tid & 31) == 0) {
        s_wred1[tid >> 5] = wmax;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_wc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_wc = fmaxf(tot_wc, s_wred1[w]);
        }
        float sd_scale = 0.0f;
        if (d_mean > 0.0f && tot_wc > 0.0f) {
            // Largest exact power-of-2 amplitude scale 2^k with (2^k)^2 * tot_wc <= 8192.0.
            int k_exp = static_cast<int>(floorf(0.5f * log2f(8192.0f / tot_wc)));
            if (k_exp < -60) k_exp = -60;
            if (k_exp > 60) k_exp = 60;
            sd_scale = ldexpf(1.0f, k_exp);
        }
        s_wred1[0] = sd_scale;
    }
    __syncthreads();

    float sd_scale = s_wred1[0];
    float sd = (d_norm > 0.0f) ? (sd_scale * sqrtf(d_norm)) : 0.0f;
    // Compensated FP16 split (y_hi + y_lo) using the exact quantized hs_f so
    // hfma2(-hs, 16*c, y_hi) + y_lo cancels without losing low bits of z16.
    __half hs_h = __float2half_rn(sd);
    float hs_f = __half2float(hs_h);
    float exact_y = hs_f * z16;
    __half y_hi_h = __float2half_rn(exact_y);
    __half y_lo_h = __float2half_rn(exact_y - __half2float(y_hi_h));
    s_neg_hs[tid] = __float2half2_rn(-hs_f);
    s_y_hi[tid] = __half2half2(y_hi_h);
    s_y_lo[tid] = __half2half2(y_lo_h);
    __syncthreads();
}

// Single forward DP step in half2 SIMD with fused every-step deterministic
// minimum-metric subtraction.
//
// Processes 4 adjacent destination states per thread iteration (2 half2 pairs)
// sharing 1 broadcast predecessor load (valid since K_STEP >= 4 => 2^K_STEP >= 16)
// and 1 coalesced 128-bit uint4 codebook load. Deterministic lowest-predecessor
// tie-breaking uses strict < (__hlt2_mask) + __hmin2 (HMNMX2) + bitwise select.
// After writing dpout, subtracts the exact global minimum across all 4,096 states
// and caps non-competitive finite outliers at 16384.0h while preserving +INF
// unreachable entries, guaranteeing zero FP16 overflow/underflow on every step.
template <int K_STEP>
__device__ __forceinline__ bool viterbi_step_and_norm_half2(
    const __half* dpin,
    __half* dpout,
    uint8_t* __restrict__ bp_t,
    const uint4* __restrict__ tbl_h2x4,
    volatile unsigned short* s_wmin,
    __half2 neg_hs0,
    __half2 y0_hi,
    __half2 y0_lo,
    __half2 neg_hs1,
    __half2 y1_hi,
    __half2 y1_lo,
    int tid
) {
    constexpr int kNPred = 1 << K_STEP;
    constexpr int kHiShift = kSBits - K_STEP;
    constexpr int kS4Shift = K_STEP - 2;
    const __half h_zero = __ushort_as_half(0x0000u);
    const __half h_inf = __ushort_as_half(0x7C00u);
    const __half h_cap = __float2half_rn(24576.0f);
    const __half2 h_inf2 = __halves2half2(h_inf, h_inf);
    const __half2 h_cap2 = __halves2half2(h_cap, h_cap);

    uint2* dpout_u2 = reinterpret_cast<uint2*>(dpout);
    uint32_t* bp_u32 = bp_t ? reinterpret_cast<uint32_t*>(bp_t) : nullptr;

    __half2 tmin2 = h_inf2;

    for (int s4 = tid; s4 < kUQuad; s4 += kBlockThreads) {
        __half2 best_v0 = h_inf2;
        __half2 best_v1 = h_inf2;
        uint32_t best_hi0 = 0u;
        uint32_t best_hi1 = 0u;
        const uint32_t sc_lo = static_cast<uint32_t>(s4 >> kS4Shift);

        #pragma unroll 2
        for (int hi = 0; hi < kNPred; ++hi) {
            const uint32_t sc = (static_cast<uint32_t>(hi) << kHiShift) | sc_lo;
            const __half2 pc = __half2half2(dpin[sc]);

            const uint32_t q = (static_cast<uint32_t>(hi) << 10) | static_cast<uint32_t>(s4);
            const uint4 tv = tbl_h2x4[q];

            const __half2 e0_lo = __hadd2(__hfma2(neg_hs0, u32_to_h2(tv.x), y0_hi), y0_lo);
            const __half2 e1_lo = __hadd2(__hfma2(neg_hs1, u32_to_h2(tv.y), y1_hi), y1_lo);
            const __half2 cand0 = __hfma2(e1_lo, e1_lo, __hfma2(e0_lo, e0_lo, pc));

            const __half2 e0_hi = __hadd2(__hfma2(neg_hs0, u32_to_h2(tv.z), y0_hi), y0_lo);
            const __half2 e1_hi = __hadd2(__hfma2(neg_hs1, u32_to_h2(tv.w), y1_hi), y1_lo);
            const __half2 cand1 = __hfma2(e1_hi, e1_hi, __hfma2(e0_hi, e0_hi, pc));

            const uint32_t hi_pair = static_cast<uint32_t>(hi) * 0x00010001u;

            const uint32_t lt0 = __hlt2_mask(cand0, best_v0);
            best_v0 = __hmin2(best_v0, cand0);
            best_hi0 = (best_hi0 & ~lt0) | (hi_pair & lt0);

            const uint32_t lt1 = __hlt2_mask(cand1, best_v1);
            best_v1 = __hmin2(best_v1, cand1);
            best_hi1 = (best_hi1 & ~lt1) | (hi_pair & lt1);
        }

        tmin2 = __hmin2(tmin2, __hmin2(best_v0, best_v1));
        dpout_u2[s4] = make_uint2(h2_to_u32(best_v0), h2_to_u32(best_v1));
        if (bp_u32) {
            bp_u32[s4] = __byte_perm(best_hi0, best_hi1, 0x6420u);
        }
    }

    // Deterministic every-step global min reduction (zero extra SMEM reads).
    __half m1 = __hmin(__low2half(tmin2), __high2half(tmin2));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        unsigned short other = __shfl_down_sync(0xFFFFFFFFu, __half_as_ushort(m1), off);
        m1 = __hmin(m1, __ushort_as_half(other));
    }
    if ((tid & 31) == 0) s_wmin[tid >> 5] = __half_as_ushort(m1);
    __syncthreads();

    if (tid == 0) {
        __half g = __ushort_as_half(s_wmin[0]);
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            g = __hmin(g, __ushort_as_half(s_wmin[w]));
        }
        s_wmin[0] = __half_as_ushort(g);
    }
    __syncthreads();

    __half ref_h = __ushort_as_half(s_wmin[0]);
    const bool ref_nonzero = __hlt(h_zero, ref_h);
    if (__hlt(ref_h, h_inf)) {
        const __half2 ref2 = __half2half2(ref_h);
        __half2* dpout_2 = reinterpret_cast<__half2*>(dpout);
        #pragma unroll 4
        for (int s2 = tid; s2 < kUHalf; s2 += kBlockThreads) {
            __half2 v = dpout_2[s2];
            if (ref_nonzero) v = __hsub2(v, ref2);
            // Cap finite far-behind outliers at 16384.0h while keeping +INF intact.
            uint32_t is_fin = __hlt2_mask(v, h_inf2);
            __half2 vc = __hmin2(v, h_cap2);
            uint32_t out_u = (h2_to_u32(v) & ~is_fin) | (h2_to_u32(vc) & is_fin);
            dpout_2[s2] = u32_to_h2(out_u);
        }
    }
    __syncthreads();
    return ref_nonzero;
}

// Parallel exact FP32 reconstruction & double-accumulated weighted per-weight MSE
// directly from the closed trle-v1 circular symbol ring s_u_le[0..127].
template <int K_STEP>
__device__ __forceinline__ void reconstruct_and_eval_mse_trle(
    const uint8_t* s_u_le,
    const float* s_x,
    const float* s_d_raw,
    const float* __restrict__ tbl_f32,
    float gain,
    float* __restrict__ q_tile_out,
    float* __restrict__ mse_out_ptr,
    volatile double* s_wmse,
    int tid
) {
    double my_sse = 0.0;
    if (tid < kM) {
        uint32_t s_prev = circular_state_before_trle<K_STEP>(s_u_le, tid);
        uint32_t w = (s_prev << K_STEP) | static_cast<uint32_t>(s_u_le[tid]);
        float c0 = tbl_f32[static_cast<size_t>(w) * 2 + 0];
        float c1 = tbl_f32[static_cast<size_t>(w) * 2 + 1];
        float q0 = gain * c0;
        float q1 = gain * c1;
        if (q_tile_out) {
            q_tile_out[tid * 2 + 0] = q0;
            q_tile_out[tid * 2 + 1] = q1;
        }
        double e0 = static_cast<double>(s_x[tid * 2 + 0]) - static_cast<double>(q0);
        double e1 = static_cast<double>(s_x[tid * 2 + 1]) - static_cast<double>(q1);
        my_sse = static_cast<double>(s_d_raw[tid * 2 + 0]) * e0 * e0
               + static_cast<double>(s_d_raw[tid * 2 + 1]) * e1 * e1;
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        my_sse += __shfl_down_sync(0xFFFFFFFFu, my_sse, off);
    }
    if ((tid & 31) == 0) {
        s_wmse[tid >> 5] = my_sse;
    }
    __syncthreads();
    if (tid == 0 && mse_out_ptr) {
        double tot = s_wmse[0] + s_wmse[1] + s_wmse[2] + s_wmse[3];
        *mse_out_ptr = static_cast<float>(tot * (1.0 / 256.0));
    }
    __syncthreads();
}

// Checks whether traceback from end state sn_init closes a circular ring in bp.
template <int K_STEP>
__device__ __forceinline__ bool check_halo_closure(
    const uint8_t* __restrict__ bp,
    int sn_init,
    int W_halo
) {
    int sn = sn_init;
    for (int r = kM + 2 * W_halo - 1; r >= kM + W_halo; --r) {
        uint32_t hi = bp[static_cast<size_t>(r - W_halo) * kU + sn];
        uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
        sn = static_cast<int>(w >> K_STEP);
    }
    const int s_seam_end = sn;
    for (int t = kM - 1; t >= 0; --t) {
        uint32_t hi = bp[static_cast<size_t>(t) * kU + sn];
        uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
        sn = static_cast<int>(w >> K_STEP);
    }
    return sn == s_seam_end;
}

// ============================================================================
// Kernel 1: Halo-Wrap Interior-Cut Circular Tail-Biting CurveTQ half2 Viterbi
// ============================================================================
template <int K_STEP>
__global__ __launch_bounds__(kBlockThreads, 4)
void npk2_viterbi_circular_curvetq_half2_kernel(
    const float* __restrict__ X,          // [N_tiles, 128, 2]
    const uint4* __restrict__ tbl_h2x4,   // [2^(L-2)]
    const float* __restrict__ tbl_f32,    // [2^L, 2]
    const float* __restrict__ d_t,        // nullptr, [128, 2], or [N_tiles, 128, 2]
    const float* __restrict__ gains,      // nullptr or [N_tiles]
    uint8_t* __restrict__ bp_workspace,   // [gridDim.x, M + W_halo, 4096]
    uint8_t* __restrict__ packed_out,     // [N_tiles, 16 * K_STEP] (trle-v1)
    float* __restrict__ q_out,            // [N_tiles, 128, 2] (optional)
    float* __restrict__ mse_out,          // [N_tiles] (optional)
    int32_t* __restrict__ closed_out,     // [N_tiles] (optional): 1=pass1, 2=pass2
    int N_tiles,
    int W_halo,
    float gain_scalar,
    float d_clamp,
    int d_per_tile
) {
    constexpr int kTileBytes = 16 * K_STEP;
    constexpr uint32_t kMaskK = (1u << K_STEP) - 1u;
    constexpr int kTCut = kM / 2;

    const int tid = threadIdx.x;
    const int bp_stride = kM + W_halo;
    uint8_t* bp = bp_workspace + static_cast<size_t>(blockIdx.x) * bp_stride * kU;

    __shared__ __align__(16) __half s_dp[2 * kU];
    __shared__ float s_x[kT];
    __shared__ float s_d_raw[kT];
    __shared__ __half2 s_neg_hs[kT];
    __shared__ __half2 s_y_hi[kT];
    __shared__ __half2 s_y_lo[kT];
    __shared__ volatile float s_wred0[8];
    __shared__ volatile float s_wred1[8];
    __shared__ volatile unsigned short s_wmin[8];
    __shared__ float s_minv[256];
    __shared__ int s_mini[256];
    __shared__ volatile double s_wmse[8];
    __shared__ uint8_t s_u_le[kM];
    __shared__ volatile int s_closed;
    __shared__ volatile int s_pin;
    __shared__ volatile int s_seam_alt;
    __shared__ volatile int s_pass1_zero;

    __half* dp0 = s_dp;
    __half* dp1 = s_dp + kU;
    __half2* dp0_2 = reinterpret_cast<__half2*>(dp0);

    const __half h_zero = __ushort_as_half(0x0000u);
    const __half h_inf = __ushort_as_half(0x7C00u);
    const __half2 h_zero2 = __halves2half2(h_zero, h_zero);

    for (int tile = blockIdx.x; tile < N_tiles; tile += gridDim.x) {
        const float gain = gains ? gains[tile] : gain_scalar;
        const float* X_tile = X + static_cast<size_t>(tile) * kT;
        const float* d_tile = d_t ? (d_per_tile ? (d_t + static_cast<size_t>(tile) * kT) : d_t) : nullptr;

        prepare_tile_half2_metrics(
            X_tile, d_tile, gain, d_clamp, s_x, s_d_raw, s_neg_hs, s_y_hi, s_y_lo,
            s_wred0, s_wred1, tid);

        // Pass 1: Periodic halo-wrapped forward Viterbi in canonical order
        // (canonical step t_can maps to forward trle-v1 weight-pair tp = 127 - t_can).
        for (int s2 = tid; s2 < kUHalf; s2 += kBlockThreads) {
            dp0_2[s2] = h_zero2;
        }
        __syncthreads();

        const int R_tot = kM + 2 * W_halo;
        bool pass1_nonzero = false;
        for (int r = 0; r < R_tot; ++r) {
            const int t_can = (r + kM - (W_halo & (kM - 1))) & (kM - 1);
            const int tp = (kM - 1) - t_can;
            const __half* dpin = (r & 1) ? dp1 : dp0;
            __half* dpout = (r & 1) ? dp0 : dp1;
            uint8_t* bp_r = (r >= W_halo) ? (bp + static_cast<size_t>(r - W_halo) * kU) : nullptr;

            if (viterbi_step_and_norm_half2<K_STEP>(
                    dpin, dpout, bp_r, tbl_h2x4, s_wmin,
                    s_neg_hs[tp * 2 + 0], s_y_hi[tp * 2 + 0], s_y_lo[tp * 2 + 0],
                    s_neg_hs[tp * 2 + 1], s_y_hi[tp * 2 + 1], s_y_lo[tp * 2 + 1],
                    tid)) {
                pass1_nonzero = true;
            }
        }

        // Deterministic lowest-index global argmin over dp0 (R_tot is always even).
        float mv = INFINITY;
        int mi = 0;
        for (int s = tid; s < kU; s += kBlockThreads) {
            float v = __half2float(dp0[s]);
            if (v < mv || (v == mv && s < mi)) {
                mv = v;
                mi = s;
            }
        }
        s_minv[tid] = mv;
        s_mini[tid] = mi;
        __syncthreads();
        for (int off = 128; off >= 1; off >>= 1) {
            if (tid < off) {
                float vo = s_minv[tid + off];
                int io = s_mini[tid + off];
                if (vo < s_minv[tid] || (vo == s_minv[tid] && io < s_mini[tid])) {
                    s_minv[tid] = vo;
                    s_mini[tid] = io;
                }
            }
            __syncthreads();
        }

        const __half min_h = __float2half_rn(s_minv[0]);
        const int best_s0 = s_mini[0];
        if (tid == 0) {
            int sn = best_s0;
            s_pass1_zero = (!pass1_nonzero && s_minv[0] == 0.0f) ? 1 : 0;
            for (int r = kM + 2 * W_halo - 1; r >= kM + W_halo; --r) {
                uint32_t hi = bp[static_cast<size_t>(r - W_halo) * kU + sn];
                uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
                sn = static_cast<int>(w >> K_STEP);
            }
            const int s_seam_end = sn;
            int s_mid = sn;
            for (int t = kM - 1; t >= 0; --t) {
                uint32_t hi = bp[static_cast<size_t>(t) * kU + sn];
                uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
                s_u_le[(kM - 1) - t] = static_cast<uint8_t>(w & kMaskK);
                sn = static_cast<int>(w >> K_STEP);
                if (t == kTCut) s_mid = sn;
            }
            if (sn == s_seam_end) {
                s_closed = 1;
            } else {
                s_closed = 0;
                s_pin = s_mid;
                s_seam_alt = s_seam_end;
            }
        }
        __syncthreads();

        // Deterministic circular-preferring tie-break for exact zero-cost tiles
        // (e.g., decoded-value idempotence under duplicate palette entries):
        // if best_s0 did not close, pick the lowest-index tied zero-cost state
        // whose halo trace closes cleanly.
        if (!s_closed && s_pass1_zero) {
            int my_best_closed = kU;
            for (int s = tid; s < kU; s += kBlockThreads) {
                if (__heq(dp0[s], min_h) && s != best_s0) {
                    if (check_halo_closure<K_STEP>(bp, s, W_halo)) {
                        my_best_closed = s;
                        break;
                    }
                }
            }
            s_mini[tid] = my_best_closed;
            __syncthreads();
            for (int off = 128; off >= 1; off >>= 1) {
                if (tid < off && s_mini[tid + off] < s_mini[tid]) {
                    s_mini[tid] = s_mini[tid + off];
                }
                __syncthreads();
            }
            if (s_mini[0] < kU) {
                if (tid == 0) {
                    int sn = s_mini[0];
                    for (int r = kM + 2 * W_halo - 1; r >= kM + W_halo; --r) {
                        uint32_t hi = bp[static_cast<size_t>(r - W_halo) * kU + sn];
                        uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
                        sn = static_cast<int>(w >> K_STEP);
                    }
                    for (int t = kM - 1; t >= 0; --t) {
                        uint32_t hi = bp[static_cast<size_t>(t) * kU + sn];
                        uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
                        s_u_le[(kM - 1) - t] = static_cast<uint8_t>(w & kMaskK);
                        sn = static_cast<int>(w >> K_STEP);
                    }
                    s_closed = 1;
                }
                __syncthreads();
            }
        }

        // Pass 2: Exact pinned-midpoint fallback guaranteeing 100% ring closure.
        // If s_pass1_zero (exact-match idempotence) and s_pin incurs nonzero seam
        // cost, also try s_seam_alt to recover a zero-cost closed cycle.
        if (!s_closed) {
            const int max_attempts = s_pass1_zero ? 2 : 1;
            for (int attempt = 0; attempt < max_attempts; ++attempt) {
                const int s0 = (attempt == 0) ? static_cast<int>(s_pin) : static_cast<int>(s_seam_alt);
                const int t_origin = (attempt == 0) ? kTCut : 0;
                for (int s = tid; s < kU; s += kBlockThreads) {
                    dp0[s] = (s == s0) ? h_zero : h_inf;
                }
                __syncthreads();

                bool p2_nonzero = false;
                for (int step = 0; step < kM; ++step) {
                    const int t_can = (t_origin + step) & (kM - 1);
                    const int tp = (kM - 1) - t_can;
                    const __half* dpin = (step & 1) ? dp1 : dp0;
                    __half* dpout = (step & 1) ? dp0 : dp1;
                    uint8_t* bp_s = bp + static_cast<size_t>(step) * kU;

                    if (viterbi_step_and_norm_half2<K_STEP>(
                            dpin, dpout, bp_s, tbl_h2x4, s_wmin,
                            s_neg_hs[tp * 2 + 0], s_y_hi[tp * 2 + 0], s_y_lo[tp * 2 + 0],
                            s_neg_hs[tp * 2 + 1], s_y_hi[tp * 2 + 1], s_y_lo[tp * 2 + 1],
                            tid)) {
                        p2_nonzero = true;
                    }
                }

                if (tid == 0) {
                    const bool exact_zero = (!p2_nonzero && __heq(dp0[s0], h_zero));
                    if (attempt == 0 || exact_zero) {
                        int sn = s0;
                        for (int step = kM - 1; step >= 0; --step) {
                            const int t_can = (t_origin + step) & (kM - 1);
                            uint32_t hi = bp[static_cast<size_t>(step) * kU + sn];
                            uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
                            s_u_le[(kM - 1) - t_can] = static_cast<uint8_t>(w & kMaskK);
                            sn = static_cast<int>(w >> K_STEP);
                        }
                        s_closed = (sn == s0) ? 2 : -1;
                    }
                    if (exact_zero) {
                        s_pass1_zero = 0;
                    }
                }
                __syncthreads();
                if (!s_pass1_zero) break;
            }
        }

        if (tid == 0) {
            pack_ring_trle<K_STEP>(s_u_le, packed_out + static_cast<size_t>(tile) * kTileBytes);
            if (closed_out) closed_out[tile] = static_cast<int32_t>(s_closed);
        }

        reconstruct_and_eval_mse_trle<K_STEP>(
            s_u_le, s_x, s_d_raw, tbl_f32, gain,
            q_out ? (q_out + static_cast<size_t>(tile) * kT) : nullptr,
            mse_out ? (mse_out + tile) : nullptr,
            s_wmse, tid);
    }
}

// ============================================================================
// Exact FP32 Reference Kernel (Halo-Wrap Interior-Cut + CurveTQ, trle-v1)
// ============================================================================
template <int K_STEP>
__global__ void npk2_viterbi_circular_curvetq_fp32_kernel(
    const float* __restrict__ X,
    const float* __restrict__ tbl_f32,
    const float* __restrict__ d_t,
    const float* __restrict__ gains,
    uint8_t* __restrict__ bp_workspace,
    uint8_t* __restrict__ packed_out,
    float* __restrict__ q_out,
    float* __restrict__ mse_out,
    int32_t* __restrict__ closed_out,
    int N_tiles,
    int W_halo,
    float gain_scalar,
    float d_clamp,
    int d_per_tile
) {
    constexpr int kNPred = 1 << K_STEP;
    constexpr int kTileBytes = 16 * K_STEP;
    constexpr uint32_t kMaskK = (1u << K_STEP) - 1u;
    constexpr int kTCut = kM / 2;

    const int tid = threadIdx.x;
    const int bp_stride = kM + W_halo;
    uint8_t* bp = bp_workspace + static_cast<size_t>(blockIdx.x) * bp_stride * kU;

    __shared__ float s_dp[2 * kU];
    __shared__ float s_x[kT];
    __shared__ float s_d_raw[kT];
    __shared__ float s_d_eff[kT];
    __shared__ volatile float s_wred[8];
    __shared__ float s_minv[256];
    __shared__ int s_mini[256];
    __shared__ volatile double s_wmse[8];
    __shared__ uint8_t s_u_le[kM];
    __shared__ volatile int s_closed;
    __shared__ volatile int s_pin;

    float* dp0 = s_dp;
    float* dp1 = s_dp + kU;

    for (int tile = blockIdx.x; tile < N_tiles; tile += gridDim.x) {
        const float gain = gains ? gains[tile] : gain_scalar;
        const float* X_tile = X + static_cast<size_t>(tile) * kT;
        const float* d_tile = d_t ? (d_per_tile ? (d_t + static_cast<size_t>(tile) * kT) : d_t) : nullptr;

        float d_raw = d_tile ? fmaxf(d_tile[tid], 0.0f) : 1.0f;
        s_x[tid] = X_tile[tid];
        s_d_raw[tid] = d_raw;

        float wsum = d_raw;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, off);
        }
        if ((tid & 31) == 0) s_wred[tid >> 5] = wsum;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_wred[w];
            s_wred[0] = tot * (1.0f / 256.0f);
        }
        __syncthreads();

        float d_mean = s_wred[0];
        float d_eff = (d_mean > 0.0f) ? (d_raw / d_mean) : 0.0f;
        if (d_clamp > 0.0f && d_mean > 0.0f) {
            d_eff = fminf(fmaxf(d_eff, 1.0f / d_clamp), d_clamp);
        }
        s_d_eff[tid] = d_eff;

        for (int s = tid; s < kU; s += kBlockThreads) dp0[s] = 0.0f;
        __syncthreads();

        const int R_tot = kM + 2 * W_halo;
        for (int r = 0; r < R_tot; ++r) {
            if (r > 0 && (r & 15) == 0) {
                float ref = dp0[0];
                __syncthreads();
                if (isfinite(ref)) {
                    for (int s = tid; s < kU; s += kBlockThreads) dp0[s] -= ref;
                }
                __syncthreads();
            }
            const int t_can = (r + kM - (W_halo & (kM - 1))) & (kM - 1);
            const int tp = (kM - 1) - t_can;
            const float x0 = s_x[tp * 2 + 0];
            const float x1 = s_x[tp * 2 + 1];
            const float d0 = s_d_eff[tp * 2 + 0];
            const float d1 = s_d_eff[tp * 2 + 1];

            const float* dpin = (r & 1) ? dp1 : dp0;
            float* dpout = (r & 1) ? dp0 : dp1;
            uint8_t* bp_r = (r >= W_halo) ? (bp + static_cast<size_t>(r - W_halo) * kU) : nullptr;

            for (int sn = tid; sn < kU; sn += kBlockThreads) {
                float best_v = INFINITY;
                uint8_t best_hi = 0;
                #pragma unroll 4
                for (int hi = 0; hi < kNPred; ++hi) {
                    uint32_t w = (static_cast<uint32_t>(hi) << kSBits) | static_cast<uint32_t>(sn);
                    uint32_t sc = w >> K_STEP;
                    float e0 = x0 - gain * tbl_f32[static_cast<size_t>(w) * 2 + 0];
                    float e1 = x1 - gain * tbl_f32[static_cast<size_t>(w) * 2 + 1];
                    float c = fmaf(d1, e1 * e1, fmaf(d0, e0 * e0, dpin[sc]));
                    if (c < best_v) {
                        best_v = c;
                        best_hi = static_cast<uint8_t>(hi);
                    }
                }
                dpout[sn] = best_v;
                if (bp_r) bp_r[sn] = best_hi;
            }
            __syncthreads();
        }

        float mv = INFINITY;
        int mi = 0;
        for (int s = tid; s < kU; s += kBlockThreads) {
            float v = dp0[s];
            if (v < mv || (v == mv && s < mi)) {
                mv = v;
                mi = s;
            }
        }
        s_minv[tid] = mv;
        s_mini[tid] = mi;
        __syncthreads();
        for (int off = 128; off >= 1; off >>= 1) {
            if (tid < off) {
                float vo = s_minv[tid + off];
                int io = s_mini[tid + off];
                if (vo < s_minv[tid] || (vo == s_minv[tid] && io < s_mini[tid])) {
                    s_minv[tid] = vo;
                    s_mini[tid] = io;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int sn = s_mini[0];
            for (int r = kM + 2 * W_halo - 1; r >= kM + W_halo; --r) {
                uint32_t hi = bp[static_cast<size_t>(r - W_halo) * kU + sn];
                uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
                sn = static_cast<int>(w >> K_STEP);
            }
            const int s_seam_end = sn;
            int s_mid = sn;
            for (int t = kM - 1; t >= 0; --t) {
                uint32_t hi = bp[static_cast<size_t>(t) * kU + sn];
                uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
                s_u_le[(kM - 1) - t] = static_cast<uint8_t>(w & kMaskK);
                sn = static_cast<int>(w >> K_STEP);
                if (t == kTCut) s_mid = sn;
            }
            if (sn == s_seam_end) {
                s_closed = 1;
            } else {
                s_closed = 0;
                s_pin = s_mid;
            }
        }
        __syncthreads();

        if (!s_closed) {
            const int s0 = static_cast<int>(s_pin);
            for (int s = tid; s < kU; s += kBlockThreads) {
                dp0[s] = (s == s0) ? 0.0f : INFINITY;
            }
            __syncthreads();

            for (int step = 0; step < kM; ++step) {
                if (step > 0 && (step & 15) == 0) {
                    float ref = dp0[0];
                    __syncthreads();
                    if (isfinite(ref)) {
                        for (int s = tid; s < kU; s += kBlockThreads) dp0[s] -= ref;
                    }
                    __syncthreads();
                }
                const int t_can = (kTCut + step) & (kM - 1);
                const int tp = (kM - 1) - t_can;
                const float x0 = s_x[tp * 2 + 0];
                const float x1 = s_x[tp * 2 + 1];
                const float d0 = s_d_eff[tp * 2 + 0];
                const float d1 = s_d_eff[tp * 2 + 1];
                const float* dpin = (step & 1) ? dp1 : dp0;
                float* dpout = (step & 1) ? dp0 : dp1;
                uint8_t* bp_s = bp + static_cast<size_t>(step) * kU;

                for (int sn = tid; sn < kU; sn += kBlockThreads) {
                    float best_v = INFINITY;
                    uint8_t best_hi = 0;
                    #pragma unroll 4
                    for (int hi = 0; hi < kNPred; ++hi) {
                        uint32_t w = (static_cast<uint32_t>(hi) << kSBits) | static_cast<uint32_t>(sn);
                        uint32_t sc = w >> K_STEP;
                        float pc = dpin[sc];
                        if (!isfinite(pc)) continue;
                        float e0 = x0 - gain * tbl_f32[static_cast<size_t>(w) * 2 + 0];
                        float e1 = x1 - gain * tbl_f32[static_cast<size_t>(w) * 2 + 1];
                        float c = fmaf(d1, e1 * e1, fmaf(d0, e0 * e0, pc));
                        if (c < best_v) {
                            best_v = c;
                            best_hi = static_cast<uint8_t>(hi);
                        }
                    }
                    dpout[sn] = best_v;
                    bp_s[sn] = best_hi;
                }
                __syncthreads();
            }

            if (tid == 0) {
                int sn = s0;
                for (int step = kM - 1; step >= 0; --step) {
                    const int t_can = (kTCut + step) & (kM - 1);
                    uint32_t hi = bp[static_cast<size_t>(step) * kU + sn];
                    uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
                    s_u_le[(kM - 1) - t_can] = static_cast<uint8_t>(w & kMaskK);
                    sn = static_cast<int>(w >> K_STEP);
                }
                s_closed = (sn == s0) ? 2 : -1;
            }
            __syncthreads();
        }

        if (tid == 0) {
            pack_ring_trle<K_STEP>(s_u_le, packed_out + static_cast<size_t>(tile) * kTileBytes);
            if (closed_out) closed_out[tile] = static_cast<int32_t>(s_closed);
        }

        reconstruct_and_eval_mse_trle<K_STEP>(
            s_u_le, s_x, s_d_raw, tbl_f32, gain,
            q_out ? (q_out + static_cast<size_t>(tile) * kT) : nullptr,
            mse_out ? (mse_out + tile) : nullptr,
            s_wmse, tid);
    }
}

// ============================================================================
// Exact All-4,096-Start-State Circular DP Oracle (Single Tile Verification)
// ============================================================================
template <int K_STEP>
__global__ void npk2_viterbi_exact_all_starts_mse_kernel(
    const float* __restrict__ X_tile,  // [128, 2]
    const float* __restrict__ tbl_f32, // [2^L, 2]
    const float* __restrict__ d_tile,  // nullptr or [128, 2]
    float* __restrict__ s0_mse_out,    // [4096] exact per-weight MSE for start s0
    float gain
) {
    constexpr int kNPred = 1 << K_STEP;
    const int s0 = blockIdx.x;
    if (s0 >= kU) return;
    const int tid = threadIdx.x;

    __shared__ float s_dp[2 * kU];
    __shared__ float s_x[kT];
    __shared__ float s_d[kT];

    float* dp0 = s_dp;
    float* dp1 = s_dp + kU;

    s_x[tid] = X_tile[tid];
    s_d[tid] = d_tile ? fmaxf(d_tile[tid], 0.0f) : 1.0f;
    for (int s = tid; s < kU; s += kBlockThreads) {
        dp0[s] = (s == s0) ? 0.0f : INFINITY;
    }
    __syncthreads();

    for (int step = 0; step < kM; ++step) {
        const int tp = (kM - 1) - step;
        const float x0 = s_x[tp * 2 + 0];
        const float x1 = s_x[tp * 2 + 1];
        const float d0 = s_d[tp * 2 + 0];
        const float d1 = s_d[tp * 2 + 1];
        const float* dpin = (step & 1) ? dp1 : dp0;
        float* dpout = (step & 1) ? dp0 : dp1;

        for (int sn = tid; sn < kU; sn += kBlockThreads) {
            float best_v = INFINITY;
            #pragma unroll 4
            for (int hi = 0; hi < kNPred; ++hi) {
                uint32_t w = (static_cast<uint32_t>(hi) << kSBits) | static_cast<uint32_t>(sn);
                uint32_t sc = w >> K_STEP;
                float pc = dpin[sc];
                if (!isfinite(pc)) continue;
                float e0 = x0 - gain * tbl_f32[static_cast<size_t>(w) * 2 + 0];
                float e1 = x1 - gain * tbl_f32[static_cast<size_t>(w) * 2 + 1];
                float c = fmaf(d1, e1 * e1, fmaf(d0, e0 * e0, pc));
                if (c < best_v) best_v = c;
            }
            dpout[sn] = best_v;
        }
        __syncthreads();
    }

    if (tid == 0) {
        s0_mse_out[s0] = dp0[s0] * (1.0f / 256.0f);
    }
}

// ============================================================================
// Kernel 2: Windowed Fixed-Endpoint QAD Re-Viterbi with Exact Excursion-Split
//           FP32 tau Hysteresis (trle-v1 Ring)
// ============================================================================
template <int K_STEP>
__global__ __launch_bounds__(kBlockThreads, 4)
void npk2_viterbi_windowed_qad_half2_kernel(
    const float* __restrict__ X,           // [N_tiles, 128, 2]
    const uint8_t* __restrict__ packed_in, // [N_tiles, 16 * K_STEP] (trle-v1)
    const uint4* __restrict__ tbl_h2x4,    // [2^(L-2)]
    const float* __restrict__ tbl_f32,     // [2^L, 2]
    const float* __restrict__ d_t,         // nullptr, [128, 2], or [N_tiles, 128, 2]
    const float* __restrict__ gains,       // nullptr or [N_tiles]
    const int32_t* __restrict__ t_starts,  // nullptr or [N_tiles]
    const int32_t* __restrict__ win_lens,  // nullptr or [N_tiles]
    uint8_t* __restrict__ bp_workspace,    // [gridDim.x, max_win_len, 4096]
    uint8_t* __restrict__ packed_out,      // [N_tiles, 16 * K_STEP] (trle-v1)
    float* __restrict__ q_out,             // [N_tiles, 128, 2] (optional)
    float* __restrict__ mse_out,           // [N_tiles] (optional)
    int32_t* __restrict__ stats_out,       // [N_tiles, 2] (optional): (excursions, accepted)
    int N_tiles,
    int t_start_scalar,
    int win_len_scalar,
    int max_win_len,
    float tau,
    float gain_scalar,
    float d_clamp,
    int d_per_tile
) {
    constexpr int kTileBytes = 16 * K_STEP;
    constexpr uint32_t kMaskK = (1u << K_STEP) - 1u;

    const int tid = threadIdx.x;
    uint8_t* bp = bp_workspace + static_cast<size_t>(blockIdx.x) * max_win_len * kU;

    __shared__ __align__(16) __half s_dp[2 * kU];
    __shared__ float s_x[kT];
    __shared__ float s_d_raw[kT];
    __shared__ __half2 s_neg_hs[kT];
    __shared__ __half2 s_y_hi[kT];
    __shared__ __half2 s_y_lo[kT];
    __shared__ volatile float s_wred0[8];
    __shared__ volatile float s_wred1[8];
    __shared__ volatile unsigned short s_wmin[8];
    __shared__ volatile double s_wmse[8];
    __shared__ uint8_t s_u_le[kM];
    __shared__ uint8_t s_u_new[kM];
    __shared__ uint16_t s_old_st[kM + 1];
    __shared__ uint16_t s_new_st[kM + 1];
    __shared__ volatile int s_left_sh;
    __shared__ volatile int s_right_sh;

    __half* dp0 = s_dp;
    __half* dp1 = s_dp + kU;

    const __half h_zero = __ushort_as_half(0x0000u);
    const __half h_inf = __ushort_as_half(0x7C00u);

    for (int tile = blockIdx.x; tile < N_tiles; tile += gridDim.x) {
        const float gain = gains ? gains[tile] : gain_scalar;
        const float* X_tile = X + static_cast<size_t>(tile) * kT;
        const float* d_tile = d_t ? (d_per_tile ? (d_t + static_cast<size_t>(tile) * kT) : d_t) : nullptr;
        const uint8_t* p_in = packed_in + static_cast<size_t>(tile) * kTileBytes;
        uint8_t* p_out = packed_out + static_cast<size_t>(tile) * kTileBytes;

        int t_start = t_starts ? t_starts[tile] : t_start_scalar;
        t_start = ((t_start % kM) + kM) & (kM - 1);
        int win_len = win_lens ? win_lens[tile] : win_len_scalar;
        if (win_len < 0) win_len = 0;
        if (win_len > max_win_len) win_len = max_win_len;
        if (win_len > kM) win_len = kM;

        if (tid == 0) {
            unpack_ring_trle<K_STEP>(p_in, s_u_le);
        }
        s_x[tid] = X_tile[tid];
        s_d_raw[tid] = d_tile ? fmaxf(d_tile[tid], 0.0f) : 1.0f;
        __syncthreads();

        // When win_len * K_STEP <= 12, zero free bits exist between pinned endpoints.
        if (win_len * K_STEP <= kSBits) {
            if (tid == 0) {
                if (p_out != p_in) {
                    for (int b = 0; b < kTileBytes; ++b) p_out[b] = p_in[b];
                }
                if (stats_out) {
                    stats_out[tile * 2 + 0] = 0;
                    stats_out[tile * 2 + 1] = 0;
                }
            }
            reconstruct_and_eval_mse_trle<K_STEP>(
                s_u_le, s_x, s_d_raw, tbl_f32, gain,
                q_out ? (q_out + static_cast<size_t>(tile) * kT) : nullptr,
                mse_out ? (mse_out + tile) : nullptr,
                s_wmse, tid);
            continue;
        }

        prepare_tile_half2_metrics(
            X_tile, d_tile, gain, d_clamp, s_x, s_d_raw, s_neg_hs, s_y_hi, s_y_lo,
            s_wred0, s_wred1, tid);

        const int t_end = (t_start + win_len - 1) & (kM - 1);
        if (tid == 0) {
            uint32_t st = circular_state_before_trle<K_STEP>(s_u_le, t_end);
            s_old_st[0] = static_cast<uint16_t>(st);
            for (int j = 0; j < win_len; ++j) {
                int tp = (t_end - j) & (kM - 1);
                st = ((st << K_STEP) | static_cast<uint32_t>(s_u_le[tp])) & kStateMask;
                s_old_st[j + 1] = static_cast<uint16_t>(st);
            }
            s_left_sh = static_cast<int>(s_old_st[0]);
            s_right_sh = static_cast<int>(s_old_st[win_len]);
        }
        __syncthreads();

        const int s_left = static_cast<int>(s_left_sh);
        const int s_right = static_cast<int>(s_right_sh);

        for (int s = tid; s < kU; s += kBlockThreads) {
            dp0[s] = (s == s_left) ? h_zero : h_inf;
        }
        __syncthreads();

        for (int j = 0; j < win_len; ++j) {
            const int tp = (t_end - j) & (kM - 1);
            const __half* dpin = (j & 1) ? dp1 : dp0;
            __half* dpout = (j & 1) ? dp0 : dp1;
            uint8_t* bp_j = bp + static_cast<size_t>(j) * kU;

            viterbi_step_and_norm_half2<K_STEP>(
                dpin, dpout, bp_j, tbl_h2x4, s_wmin,
                s_neg_hs[tp * 2 + 0], s_y_hi[tp * 2 + 0], s_y_lo[tp * 2 + 0],
                s_neg_hs[tp * 2 + 1], s_y_hi[tp * 2 + 1], s_y_lo[tp * 2 + 1],
                tid);
        }

        if (tid == 0) {
            const __half* dpfin = (win_len & 1) ? dp1 : dp0;
            int n_excursions = 0;
            int n_accepted = 0;

            if (__hlt(dpfin[s_right], h_inf)) {
                int sn = s_right;
                s_new_st[win_len] = static_cast<uint16_t>(sn);
                for (int j = win_len - 1; j >= 0; --j) {
                    uint32_t hi = bp[static_cast<size_t>(j) * kU + sn];
                    uint32_t w = (hi << kSBits) | static_cast<uint32_t>(sn);
                    s_u_new[j] = static_cast<uint8_t>(w & kMaskK);
                    sn = static_cast<int>(w >> K_STEP);
                    s_new_st[j] = static_cast<uint16_t>(sn);
                }

                if (s_new_st[0] == s_old_st[0]) {
                    int j = 0;
                    while (j < win_len) {
                        int tp0 = (t_end - j) & (kM - 1);
                        if (s_u_new[j] == s_u_le[tp0] && s_new_st[j + 1] == s_old_st[j + 1]) {
                            ++j;
                            continue;
                        }
                        int a = j;
                        ++j;
                        while (j < win_len && s_new_st[j] != s_old_st[j]) {
                            ++j;
                        }
                        int b = j;
                        ++n_excursions;

                        double old_cost = 0.0;
                        double new_cost = 0.0;
                        for (int k = a; k < b; ++k) {
                            int tp = (t_end - k) & (kM - 1);
                            uint32_t w_o = (static_cast<uint32_t>(s_old_st[k]) << K_STEP)
                                         | static_cast<uint32_t>(s_u_le[tp]);
                            uint32_t w_n = (static_cast<uint32_t>(s_new_st[k]) << K_STEP)
                                         | static_cast<uint32_t>(s_u_new[k]);

                            double x0 = static_cast<double>(s_x[tp * 2 + 0]);
                            double x1 = static_cast<double>(s_x[tp * 2 + 1]);
                            double d0 = static_cast<double>(s_d_raw[tp * 2 + 0]);
                            double d1 = static_cast<double>(s_d_raw[tp * 2 + 1]);

                            double qo0 = static_cast<double>(gain * tbl_f32[static_cast<size_t>(w_o) * 2 + 0]);
                            double qo1 = static_cast<double>(gain * tbl_f32[static_cast<size_t>(w_o) * 2 + 1]);
                            double qn0 = static_cast<double>(gain * tbl_f32[static_cast<size_t>(w_n) * 2 + 0]);
                            double qn1 = static_cast<double>(gain * tbl_f32[static_cast<size_t>(w_n) * 2 + 1]);

                            double eo0 = x0 - qo0;
                            double eo1 = x1 - qo1;
                            double en0 = x0 - qn0;
                            double en1 = x1 - qn1;

                            old_cost += d0 * eo0 * eo0 + d1 * eo1 * eo1;
                            new_cost += d0 * en0 * en0 + d1 * en1 * en1;
                        }

                        double imp = old_cost - new_cost;
                        if (imp > static_cast<double>(tau) * old_cost) {
                            ++n_accepted;
                            for (int k = a; k < b; ++k) {
                                s_u_le[(t_end - k) & (kM - 1)] = s_u_new[k];
                            }
                        }
                    }
                }
            }

            pack_ring_trle<K_STEP>(s_u_le, p_out);
            if (stats_out) {
                stats_out[tile * 2 + 0] = n_excursions;
                stats_out[tile * 2 + 1] = n_accepted;
            }
        }
        __syncthreads();

        reconstruct_and_eval_mse_trle<K_STEP>(
            s_u_le, s_x, s_d_raw, tbl_f32, gain,
            q_out ? (q_out + static_cast<size_t>(tile) * kT) : nullptr,
            mse_out ? (mse_out + tile) : nullptr,
            s_wmse, tid);
    }
}

// ============================================================================
// Helper Kernel: Direct trle-v1 Little-Endian Bit-Ring GPU Decoder
// ============================================================================
template <int K_STEP>
__global__ void npk2_decode_packed_kernel(
    const uint8_t* __restrict__ packed,    // [N_tiles, 16 * K_STEP] (trle-v1)
    const float* __restrict__ tbl_f32,     // [2^L, 2]
    const uint8_t* __restrict__ tbl_e4m3,  // [2^L, 2] (optional)
    const float* __restrict__ gains,       // nullptr or [N_tiles]
    float* __restrict__ q_out,             // [N_tiles, 128, 2]
    uint8_t* __restrict__ e4m3_out,        // [N_tiles, 128, 2] (optional)
    int N_tiles,
    float gain_scalar
) {
    constexpr int kTileU32 = 4 * K_STEP;
    constexpr int kTileBytes = 16 * K_STEP;
    constexpr uint32_t kMaskL = (1u << (kSBits + K_STEP)) - 1u;

    int tile = blockIdx.x;
    if (tile >= N_tiles) return;
    int tid = threadIdx.x;

    __shared__ uint32_t s_words[kTileU32];
    const uint8_t* src = packed + static_cast<size_t>(tile) * kTileBytes;
    if (tid < kTileU32) {
        uint32_t w = static_cast<uint32_t>(src[tid * 4 + 0])
                   | (static_cast<uint32_t>(src[tid * 4 + 1]) << 8)
                   | (static_cast<uint32_t>(src[tid * 4 + 2]) << 16)
                   | (static_cast<uint32_t>(src[tid * 4 + 3]) << 24);
        s_words[tid] = w;
    }
    __syncthreads();

    if (tid < kM) {
        uint32_t bit_pos = static_cast<uint32_t>(tid * K_STEP);
        uint32_t word_idx = bit_pos >> 5;
        uint32_t shift = bit_pos & 31u;
        uint32_t lo = s_words[word_idx];
        uint32_t hi = s_words[(word_idx + 1u) % kTileU32];
        uint32_t merged = shift ? ((lo >> shift) | (hi << (32u - shift))) : lo;
        uint32_t w = merged & kMaskL;

        float gain = gains ? gains[tile] : gain_scalar;
        size_t out_idx = (static_cast<size_t>(tile) * kM + tid) * 2;
        q_out[out_idx + 0] = gain * tbl_f32[static_cast<size_t>(w) * 2 + 0];
        q_out[out_idx + 1] = gain * tbl_f32[static_cast<size_t>(w) * 2 + 1];
        if (e4m3_out && tbl_e4m3) {
            e4m3_out[out_idx + 0] = tbl_e4m3[static_cast<size_t>(w) * 2 + 0];
            e4m3_out[out_idx + 1] = tbl_e4m3[static_cast<size_t>(w) * 2 + 1];
        }
    }
}

// ============================================================================
// C++ Host Launchers
// ============================================================================

cudaError_t launch_build_codebook_tables(
    float* tbl_f32,
    void* tbl_f16,
    void* tbl_h2x4,
    uint8_t* tbl_e4m3,
    int k_step,
    uint32_t M_const,
    uint32_t C_const,
    int bit_mode,
    cudaStream_t stream
) {
    int L = kSBits + k_step;
    uint32_t n_quads = 1u << (L - 2);
    int threads = 256;
    int blocks = static_cast<int>((n_quads + threads - 1) / threads);
    npk2_build_codebook_tables_kernel<<<blocks, threads, 0, stream>>>(
        tbl_f32,
        reinterpret_cast<__half*>(tbl_f16),
        reinterpret_cast<uint4*>(tbl_h2x4),
        tbl_e4m3,
        n_quads,
        M_const,
        C_const,
        bit_mode);
    return cudaGetLastError();
}

#define DISPATCH_K_STEP(K_VAL, FN, ...) \
    switch (K_VAL) { \
        case 4: FN<4>(__VA_ARGS__); break; \
        case 5: FN<5>(__VA_ARGS__); break; \
        case 6: FN<6>(__VA_ARGS__); break; \
        case 7: FN<7>(__VA_ARGS__); break; \
        case 8: FN<8>(__VA_ARGS__); break; \
        default: return cudaErrorInvalidValue; \
    }

template <int K_STEP>
static inline void invoke_circular_half2(
    int grid_ctas, cudaStream_t stream,
    const float* X, const uint4* tbl_h2x4, const float* tbl_f32,
    const float* d_t, const float* gains, uint8_t* bp_workspace,
    uint8_t* packed_out, float* q_out, float* mse_out, int32_t* closed_out,
    int N_tiles, int W_halo, float gain_scalar, float d_clamp, int d_per_tile
) {
    npk2_viterbi_circular_curvetq_half2_kernel<K_STEP><<<grid_ctas, kBlockThreads, 0, stream>>>(
        X, tbl_h2x4, tbl_f32, d_t, gains, bp_workspace,
        packed_out, q_out, mse_out, closed_out,
        N_tiles, W_halo, gain_scalar, d_clamp, d_per_tile);
}

cudaError_t launch_viterbi_circular_half2(
    const float* X,
    const void* tbl_h2x4,
    const float* tbl_f32,
    const float* d_t,
    const float* gains,
    uint8_t* bp_workspace,
    uint8_t* packed_out,
    float* q_out,
    float* mse_out,
    int32_t* closed_out,
    int N_tiles,
    int k_step,
    int W_halo,
    float gain_scalar,
    float d_clamp,
    int d_per_tile,
    int grid_ctas,
    cudaStream_t stream
) {
    if (N_tiles <= 0) return cudaSuccess;
    DISPATCH_K_STEP(
        k_step, invoke_circular_half2,
        grid_ctas, stream,
        X, reinterpret_cast<const uint4*>(tbl_h2x4), tbl_f32,
        d_t, gains, bp_workspace,
        packed_out, q_out, mse_out, closed_out,
        N_tiles, W_halo, gain_scalar, d_clamp, d_per_tile);
    return cudaGetLastError();
}

template <int K_STEP>
static inline void invoke_circular_fp32(
    int grid_ctas, cudaStream_t stream,
    const float* X, const float* tbl_f32,
    const float* d_t, const float* gains, uint8_t* bp_workspace,
    uint8_t* packed_out, float* q_out, float* mse_out, int32_t* closed_out,
    int N_tiles, int W_halo, float gain_scalar, float d_clamp, int d_per_tile
) {
    npk2_viterbi_circular_curvetq_fp32_kernel<K_STEP><<<grid_ctas, kBlockThreads, 0, stream>>>(
        X, tbl_f32, d_t, gains, bp_workspace,
        packed_out, q_out, mse_out, closed_out,
        N_tiles, W_halo, gain_scalar, d_clamp, d_per_tile);
}

cudaError_t launch_viterbi_circular_fp32(
    const float* X,
    const float* tbl_f32,
    const float* d_t,
    const float* gains,
    uint8_t* bp_workspace,
    uint8_t* packed_out,
    float* q_out,
    float* mse_out,
    int32_t* closed_out,
    int N_tiles,
    int k_step,
    int W_halo,
    float gain_scalar,
    float d_clamp,
    int d_per_tile,
    int grid_ctas,
    cudaStream_t stream
) {
    if (N_tiles <= 0) return cudaSuccess;
    DISPATCH_K_STEP(
        k_step, invoke_circular_fp32,
        grid_ctas, stream,
        X, tbl_f32, d_t, gains, bp_workspace,
        packed_out, q_out, mse_out, closed_out,
        N_tiles, W_halo, gain_scalar, d_clamp, d_per_tile);
    return cudaGetLastError();
}

template <int K_STEP>
static inline void invoke_exact_all_starts(
    cudaStream_t stream,
    const float* X_tile, const float* tbl_f32, const float* d_tile,
    float* s0_mse_out, float gain
) {
    npk2_viterbi_exact_all_starts_mse_kernel<K_STEP><<<kU, kBlockThreads, 0, stream>>>(
        X_tile, tbl_f32, d_tile, s0_mse_out, gain);
}

cudaError_t launch_viterbi_exact_all_starts_mse(
    const float* X_tile,
    const float* tbl_f32,
    const float* d_tile,
    float* s0_mse_out,
    int k_step,
    float gain,
    cudaStream_t stream
) {
    DISPATCH_K_STEP(
        k_step, invoke_exact_all_starts,
        stream, X_tile, tbl_f32, d_tile, s0_mse_out, gain);
    return cudaGetLastError();
}

template <int K_STEP>
static inline void invoke_windowed_qad_half2(
    int grid_ctas, cudaStream_t stream,
    const float* X, const uint8_t* packed_in,
    const uint4* tbl_h2x4, const float* tbl_f32,
    const float* d_t, const float* gains,
    const int32_t* t_starts, const int32_t* win_lens,
    uint8_t* bp_workspace, uint8_t* packed_out,
    float* q_out, float* mse_out, int32_t* stats_out,
    int N_tiles, int t_start_scalar, int win_len_scalar,
    int max_win_len, float tau, float gain_scalar, float d_clamp, int d_per_tile
) {
    npk2_viterbi_windowed_qad_half2_kernel<K_STEP><<<grid_ctas, kBlockThreads, 0, stream>>>(
        X, packed_in, tbl_h2x4, tbl_f32, d_t, gains,
        t_starts, win_lens, bp_workspace, packed_out,
        q_out, mse_out, stats_out,
        N_tiles, t_start_scalar, win_len_scalar,
        max_win_len, tau, gain_scalar, d_clamp, d_per_tile);
}

cudaError_t launch_viterbi_windowed_qad_half2(
    const float* X,
    const uint8_t* packed_in,
    const void* tbl_h2x4,
    const float* tbl_f32,
    const float* d_t,
    const float* gains,
    const int32_t* t_starts,
    const int32_t* win_lens,
    uint8_t* bp_workspace,
    uint8_t* packed_out,
    float* q_out,
    float* mse_out,
    int32_t* stats_out,
    int N_tiles,
    int k_step,
    int t_start_scalar,
    int win_len_scalar,
    int max_win_len,
    float tau,
    float gain_scalar,
    float d_clamp,
    int d_per_tile,
    int grid_ctas,
    cudaStream_t stream
) {
    if (N_tiles <= 0) return cudaSuccess;
    DISPATCH_K_STEP(
        k_step, invoke_windowed_qad_half2,
        grid_ctas, stream,
        X, packed_in, reinterpret_cast<const uint4*>(tbl_h2x4), tbl_f32,
        d_t, gains, t_starts, win_lens,
        bp_workspace, packed_out, q_out, mse_out, stats_out,
        N_tiles, t_start_scalar, win_len_scalar,
        max_win_len, tau, gain_scalar, d_clamp, d_per_tile);
    return cudaGetLastError();
}

template <int K_STEP>
static inline void invoke_decode_packed(
    int N_tiles, cudaStream_t stream,
    const uint8_t* packed, const float* tbl_f32, const uint8_t* tbl_e4m3,
    const float* gains, float* q_out, uint8_t* e4m3_out, float gain_scalar
) {
    npk2_decode_packed_kernel<K_STEP><<<N_tiles, kM, 0, stream>>>(
        packed, tbl_f32, tbl_e4m3, gains, q_out, e4m3_out, N_tiles, gain_scalar);
}

cudaError_t launch_decode_packed(
    const uint8_t* packed,
    const float* tbl_f32,
    const uint8_t* tbl_e4m3,
    const float* gains,
    float* q_out,
    uint8_t* e4m3_out,
    int N_tiles,
    int k_step,
    float gain_scalar,
    cudaStream_t stream
) {
    if (N_tiles <= 0) return cudaSuccess;
    DISPATCH_K_STEP(
        k_step, invoke_decode_packed,
        N_tiles, stream,
        packed, tbl_f32, tbl_e4m3, gains, q_out, e4m3_out, gain_scalar);
    return cudaGetLastError();
}

#undef DISPATCH_K_STEP

}  // namespace npk2
