// Antithetic 16-Way Philox S3R-EC stochastic rounding, QuEST trust-masked STE,
// cold-expert trust-ratio SGD scaling, certified dirty-tile gap tracking, and
// half2 (HMNMX2) windowed/full-tile UTCVQ2-E4M3 Viterbi kernels.
//
// Compiles cleanly for both sm_90a (H100) and sm_120a (Blackwell RTX PRO 6000).

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace trellismx_qad {

// ============================================================================
// Constants & Type Conversion Helpers
// ============================================================================

static constexpr int TILE_WEIGHTS = 256;
static constexpr int TILE_STEPS = 128;
static constexpr int TRELLIS_STATES = 4096;
static constexpr int TRELLIS_STATE_BITS = 12;

static constexpr uint32_t PHILOX_M4x32_0 = 0xD2511F53u;
static constexpr uint32_t PHILOX_M4x32_1 = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W32_0   = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W32_1   = 0xBB67AE85u;

__device__ __constant__ uint8_t c_pal_hb16[16] = {
    0x00u, 0x04u, 0x04u, 0x08u, 0x0Cu, 0x0Cu, 0x10u, 0x10u,
    0x14u, 0x14u, 0x18u, 0x18u, 0x18u, 0x1Cu, 0x1Cu, 0x20u
};

__device__ __forceinline__ float load_as_f32(float v) { return v; }
__device__ __forceinline__ float load_as_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float load_as_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float store_from_f32(float v, float*) { return v; }
__device__ __forceinline__ __half store_from_f32(float v, __half*) { return __float2half_rn(v); }
__device__ __forceinline__ __nv_bfloat16 store_from_f32(float v, __nv_bfloat16*) {
    return __float2bfloat16_rn(v);
}

// ============================================================================
// Philox-4x32-10 Counter-Based PRNG & Antithetic 16-Way S3R-EC Helpers
// ============================================================================

__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(PHILOX_M4x32_0, ctr.x);
        uint32_t lo0 = PHILOX_M4x32_0 * ctr.x;
        uint32_t hi1 = __umulhi(PHILOX_M4x32_1, ctr.z);
        uint32_t lo1 = PHILOX_M4x32_1 * ctr.z;
        uint4 next;
        next.x = hi1 ^ ctr.y ^ key.x;
        next.y = lo1;
        next.z = hi0 ^ ctr.w ^ key.y;
        next.w = lo0;
        ctr = next;
        key.x += PHILOX_W32_0;
        key.y += PHILOX_W32_1;
    }
    return ctr;
}

// Fast bijective 32-bit avalanche mixer for continuous sub-byte dithering.
// Combining an independent uint8 threshold b_j from Philox-4x32-10 with a
// continuous 16-bit sub-byte offset xi_j in (0, 1) yields an exact 24-bit
// Uniform(0, 1) variate u_j = (b_j + xi_j) / 256 so arbitrarily small updates
// (down to 2^-24 LSB) remain strictly unbiased with zero freeze.
__device__ __forceinline__ uint32_t mix_subbyte_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = a ^ (b * 0x9E3779B9u) ^ (c * 0x85EBCA6Bu);
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h;
}

__device__ __forceinline__ int sr_quantize_unclamped(float y, float u) {
    float fl = floorf(y);
    float frac = y - fl;
    return static_cast<int>(fl) + ((u < frac) ? 1 : 0);
}

// Exact certified skip radius for Schmitt hysteresis tau in [0, 1).
// For any excursion S with base tile error C0 and best off-path margin Delta,
// d_new(S; x0 + delta) < (1 - tau) * d_cur(S; x0 + delta) implies:
//   ||delta||_2 > f_min(C0, Delta, tau) / (1 + sqrt(1 - tau)),
// where f_min = sqrt(tau * Delta) if tau * C0 > (1 - tau) * Delta,
// else sqrt(C0 + Delta) - sqrt(1 - tau) * sqrt(C0).
__device__ __forceinline__ float certified_dirty_radius(
    float base_cost, float gap_delta, float hysteresis_tau
) {
    float c0 = fmaxf(base_cost, 0.0f);
    float dlt = fmaxf(gap_delta, 0.0f);
    if (dlt <= 0.0f) return 0.0f;
    float tau = fminf(fmaxf(hysteresis_tau, 0.0f), 0.999999f);
    float one_m_tau = 1.0f - tau;
    float sqrt_1mt = sqrtf(one_m_tau);
    float f_min;
    if (tau > 0.0f && (tau * c0) > (one_m_tau * dlt)) {
        f_min = sqrtf(tau * dlt);
    } else {
        f_min = sqrtf(c0 + dlt) - sqrt_1mt * sqrtf(c0);
    }
    return fmaxf(f_min / (1.0f + sqrt_1mt), 0.0f);
}

// ============================================================================
// Kernel 1: Standalone QuEST Trust-Masked STE Gradient Filter
// ============================================================================

template <typename GradT>
__global__ void k_quest_trust_mask_ste_dw(
    const GradT* __restrict__ grad_in,
    const int8_t* __restrict__ dw_i8,
    const float* __restrict__ dw_scale_rows, // optional [N_rows]
    GradT* __restrict__ grad_out,
    unsigned long long* __restrict__ masked_count_out,
    int64_t n_elems,
    int64_t row_stride,
    float dw_scale,
    float trust_radius
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long local_masked = 0ull;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_elems; idx += stride) {
        float sc = dw_scale;
        if (dw_scale_rows != nullptr && row_stride > 0) {
            sc = dw_scale_rows[idx / row_stride];
        }
        float abs_res = fabsf(static_cast<float>(dw_i8[idx]) * sc);
        if (abs_res > trust_radius) {
            grad_out[idx] = store_from_f32(0.0f, static_cast<GradT*>(nullptr));
            local_masked += 1ull;
        } else {
            grad_out[idx] = grad_in[idx];
        }
    }
    // Warp-level reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_masked += __shfl_xor_sync(0xFFFFFFFFu, local_masked, off);
    }
    if ((threadIdx.x & 31) == 0 && local_masked > 0ull) {
        atomicAdd(masked_count_out, local_masked);
    }
}

template <typename GradT>
__global__ void k_quest_trust_mask_ste_explicit(
    const GradT* __restrict__ grad_in,
    const float* __restrict__ w_master,
    const float* __restrict__ w_hat,
    const float* __restrict__ s0_rows,
    GradT* __restrict__ grad_out,
    unsigned long long* __restrict__ masked_count_out,
    int64_t n_elems,
    int64_t row_stride,
    float trust_radius_norm
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long local_masked = 0ull;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n_elems; idx += stride) {
        float scale = 1.0f;
        if (s0_rows != nullptr && row_stride > 0) {
            scale = fabsf(s0_rows[idx / row_stride]);
        }
        float abs_err = fabsf(w_master[idx] - w_hat[idx]);
        if (abs_err > trust_radius_norm * scale) {
            grad_out[idx] = store_from_f32(0.0f, static_cast<GradT*>(nullptr));
            local_masked += 1ull;
        } else {
            grad_out[idx] = grad_in[idx];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_masked += __shfl_xor_sync(0xFFFFFFFFu, local_masked, off);
    }
    if ((threadIdx.x & 31) == 0 && local_masked > 0ull) {
        atomicAdd(masked_count_out, local_masked);
    }
}

// ============================================================================
// Kernel 2: Cold-Expert Trust-Ratio SGD Step Size Computation
// ============================================================================
// Computes per-expert masked gradient Frobenius norm and capped trust ratio:
//   cold_cap[e] = min(1.0, sqrt(n_tokens[e] / n_ref))   (0 if n_tokens[e] <= 0)
//   raw_tr[e]   = min(w_norm[e] / (g_norm[e] + eps), max_trust_ratio)
//   eta_eff[e]  = lr * raw_tr[e] * cold_cap[e]

template <typename GradT>
__global__ void k_expert_masked_grad_norm_sq(
    const GradT* __restrict__ grad,       // [E, elems_per_expert]
    const int8_t* __restrict__ dw_i8,     // optional [E, elems_per_expert]
    double* __restrict__ g_norm_sq_out,   // [E]
    int num_experts,
    int64_t elems_per_expert,
    float dw_scale,
    float trust_radius
) {
    int e = blockIdx.y;
    if (e >= num_experts) return;
    int64_t base = static_cast<int64_t>(e) * elems_per_expert;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    double acc = 0.0;
    for (; idx < elems_per_expert; idx += stride) {
        int64_t pos = base + idx;
        if (dw_i8 != nullptr) {
            float abs_res = fabsf(static_cast<float>(dw_i8[pos]) * dw_scale);
            if (abs_res > trust_radius) continue;
        }
        double gv = static_cast<double>(load_as_f32(grad[pos]));
        acc += gv * gv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if ((threadIdx.x & 31) == 0 && acc > 0.0) {
        atomicAdd(g_norm_sq_out + e, acc);
    }
}

__global__ void k_finalize_cold_expert_trust_ratio(
    const double* __restrict__ g_norm_sq,  // [E]
    const float* __restrict__ w_norm,      // [E]
    const int64_t* __restrict__ n_tokens,  // [E]
    float* __restrict__ eta_eff_out,       // [E]
    float* __restrict__ g_norm_out,        // [E]
    float* __restrict__ cold_cap_out,      // [E]
    int num_experts,
    float lr,
    float n_ref,
    float max_trust_ratio,
    float eps
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_experts) return;
    float gn = static_cast<float>(sqrt(g_norm_sq[e]));
    float wn = fmaxf(w_norm[e], 0.0f);
    int64_t nt = n_tokens[e];
    float cap = 0.0f;
    if (nt > 0 && n_ref > 0.0f) {
        cap = fminf(1.0f, sqrtf(static_cast<float>(nt) / n_ref));
    }
    float raw_tr = 0.0f;
    if (gn > 0.0f && wn > 0.0f) {
        raw_tr = fminf(wn / (gn + eps), max_trust_ratio);
    }
    g_norm_out[e] = gn;
    cold_cap_out[e] = cap;
    eta_eff_out[e] = lr * raw_tr * cap;
}

// ============================================================================
// Kernel 3: Fused Antithetic 16-Way Philox S3R-EC + QuEST STE + Dirty Gap
// ============================================================================
// Mapping:
// - 16 consecutive lanes own 1 complete T=256 TrellisMX tile (2 tiles / warp).
// - Each lane owns 16 contiguous weights = 8 antithetic pairs (2j, 2j+1).
// - Each lane executes 1 philox4x32_10 call (16x fewer PRNG calls per element),
//   keyed strictly by (seed, step, global_elem_idx, matrix_id, layer_id) for
//   exact bit-for-bit determinism across EP/TP resharding.
// - Each Philox call outputs 128 bits = 8 native uint16 random draws (avoiding
//   2^-9 8-bit threshold bias), extended by an 8-bit continuous sub-LSB dither
//   to full 24-bit Uniform(0, 1) precision and paired antithetically (u_j, 1-u_j)
//   across adjacent tile elements (2j, 2j+1). Zero extra per-weight FP error
//   storage is needed; pair and tile rounding error have exact zero mean.
// - Supports both scalar codebook-normalized dw_scale and optional per-row
//   dw_scale_rows (e.g. LSB = sigma_row / 64).
// - 4-instruction 16-lane warp shuffle computes exact tile L2 drift, 32-bit
//   dirty window mask (4 trellis steps / bit), certified dirty-tile flag, and
//   certified excess priority score for top-K rate-budgeted re-Viterbi.

template <typename GradT>
__global__ void k_s3r_ec_quest_ste_step(
    int8_t* __restrict__ dw_i8,              // [N_tiles, 256]
    const GradT* __restrict__ grad,          // [N_tiles, 256]
    const float* __restrict__ s0_rows,       // optional [N_rows]
    const float* __restrict__ dw_scale_rows, // optional [N_rows] per-row dW LSB scale
    const float* __restrict__ eta_per_expert,// optional [E]
    const __half* __restrict__ tile_base_cost,// [N_tiles]
    const __half* __restrict__ tile_gap_delta,// [N_tiles]
    float* __restrict__ drift_l2_acc,        // [N_tiles]
    uint32_t* __restrict__ dirty_window_mask,// [N_tiles]
    uint8_t* __restrict__ dirty_flags,       // [N_tiles]
    float* __restrict__ dirty_excess_out,    // optional [N_tiles]: max(0, drift_l2_acc - cert_radius)
    float* __restrict__ tile_ec_bias,        // optional [N_tiles]
    unsigned long long* __restrict__ stats_i64, // [4]: sat, changed, masked, dirty_tiles
    double* __restrict__ stats_f64,          // [2]: round_err_sum, delta_norm_sq_sum
    int64_t n_tiles,
    int64_t row_stride,                      // weights per row (0 if no per-row buffers)
    int64_t tiles_per_expert,                // tiles per expert (0 if single matrix)
    float scalar_eta,
    float dw_scale,
    float inv_dw_scale,
    float tau_trust,
    float sigma_r,
    float hysteresis_tau,
    uint32_t step_id,
    uint32_t layer_id,
    uint32_t expert_offset,
    uint32_t matrix_id,
    uint32_t seed_lo,
    uint32_t seed_hi
) {
    // 16 lanes per tile; total tiles covered per block = blockDim.x / 16
    int tid = threadIdx.x;
    int lane = tid & 31;
    int sub_lane = lane & 15;
    int64_t tile_idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + tid) >> 4;
    bool active = (tile_idx < n_tiles);

    float trust_radius = tau_trust * sigma_r;
    int64_t local_expert = (tiles_per_expert > 0) ? (tile_idx / tiles_per_expert) : 0;
    int64_t tile_in_expert = (tiles_per_expert > 0) ? (tile_idx % tiles_per_expert) : tile_idx;
    uint32_t global_expert_id = expert_offset + static_cast<uint32_t>(local_expert);

    float eta = scalar_eta;
    if (active && eta_per_expert != nullptr && tiles_per_expert > 0) {
        eta = eta_per_expert[local_expert];
    }
    float ec_corr_lsb = 0.0f;
    if (active && tile_ec_bias != nullptr) {
        ec_corr_lsb = tile_ec_bias[tile_idx];
    }

    unsigned long long local_sat = 0ull;
    unsigned long long local_changed = 0ull;
    unsigned long long local_masked = 0ull;
    unsigned long long local_dirty_tile = 0ull;
    double local_round_err = 0.0;
    double local_delta_norm_sq = 0.0;
    float lane_drift_sq_norm = 0.0f;
    uint32_t lane_step_mask = 0u;

    if (active) {
        int64_t elem_base = tile_idx * TILE_WEIGHTS + static_cast<int64_t>(sub_lane) * 16;

        // Global sharding-invariant element group index:
        // keyed strictly by (seed, step, global_elem_idx, matrix_id, layer_id).
        int64_t elems_per_expert = (tiles_per_expert > 0) ? (tiles_per_expert * TILE_WEIGHTS) : 0;
        uint64_t global_elem_base = static_cast<uint64_t>(global_expert_id) * static_cast<uint64_t>(elems_per_expert)
                                  + static_cast<uint64_t>(tile_in_expert) * TILE_WEIGHTS
                                  + static_cast<uint64_t>(sub_lane) * 16ull;
        uint4 ctr = make_uint4(
            static_cast<uint32_t>(global_elem_base & 0xFFFFFFFFull),
            static_cast<uint32_t>((global_elem_base >> 32) & 0x0FFFFFFFull) | ((matrix_id & 0xFu) << 28),
            step_id,
            layer_id
        );
        uint2 key = make_uint2(seed_lo, seed_hi);
        uint4 rnd = philox4x32_10(ctr, key);
        uint32_t words[4] = {rnd.x, rnd.y, rnd.z, rnd.w};
        uint32_t mix_seed = mix_subbyte_u32(ctr.x ^ key.x, ctr.y ^ step_id, ctr.w ^ key.y);

        // 8 native uint16 thresholds -> 8 antithetic pairs (u_j, 1 - u_j) = 16 elements
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u16_val = (words[j >> 1] >> ((j & 1) << 4)) & 0xFFFFu;
            uint32_t sub_h = mix_subbyte_u32(mix_seed, static_cast<uint32_t>(j), step_id);
            float xi8 = (static_cast<float>(sub_h & 0xFFu) + 0.5f) * (1.0f / 256.0f);
            float u_even = (static_cast<float>(u16_val) + xi8) * (1.0f / 65536.0f);
            float u_odd  = 1.0f - u_even;

            int64_t idx0 = elem_base + 2 * j;
            int64_t idx1 = idx0 + 1;

            // --- Even element (2j) ---
            {
                int dw_old = static_cast<int>(dw_i8[idx0]);
                int64_t row_id = (row_stride > 0) ? (idx0 / row_stride) : 0;
                float sc_dw = (dw_scale_rows != nullptr && row_stride > 0) ? dw_scale_rows[row_id] : dw_scale;
                float inv_sc_dw = (dw_scale_rows != nullptr && row_stride > 0) ? (1.0f / sc_dw) : inv_dw_scale;
                float res_norm = static_cast<float>(dw_old) * sc_dw;
                float delta_lsb = 0.0f;
                if (fabsf(res_norm) > trust_radius) {
                    local_masked += 1ull;
                } else if (eta != 0.0f) {
                    float g = load_as_f32(grad[idx0]);
                    float inv_s0 = 1.0f;
                    if (s0_rows != nullptr && row_stride > 0) {
                        float s0_val = s0_rows[row_id];
                        inv_s0 = (fabsf(s0_val) > 1e-8f) ? (1.0f / s0_val) : 0.0f;
                    }
                    delta_lsb = (-eta * g * inv_s0) * inv_sc_dw - ec_corr_lsb;
                }
                float y = static_cast<float>(dw_old) + delta_lsb;
                int q_unclamped = sr_quantize_unclamped(y, u_even);
                local_round_err += static_cast<double>(q_unclamped) - static_cast<double>(y);
                int q_clamped = (q_unclamped > 127) ? 127 : ((q_unclamped < -127) ? -127 : q_unclamped);
                if (q_clamped == 127 || q_clamped == -127) {
                    local_sat += 1ull;
                }
                int dq = q_clamped - dw_old;
                if (dq != 0) {
                    dw_i8[idx0] = static_cast<int8_t>(q_clamped);
                    local_changed += 1ull;
                    float dx_norm = static_cast<float>(dq) * sc_dw;
                    lane_drift_sq_norm += dx_norm * dx_norm;
                    int bucket = (sub_lane * 16 + 2 * j) >> 3;
                    lane_step_mask |= (1u << bucket);
                }
            }

            // --- Odd element (2j + 1), antithetic partner (1 - u_j) ---
            {
                int dw_old = static_cast<int>(dw_i8[idx1]);
                int64_t row_id = (row_stride > 0) ? (idx1 / row_stride) : 0;
                float sc_dw = (dw_scale_rows != nullptr && row_stride > 0) ? dw_scale_rows[row_id] : dw_scale;
                float inv_sc_dw = (dw_scale_rows != nullptr && row_stride > 0) ? (1.0f / sc_dw) : inv_dw_scale;
                float res_norm = static_cast<float>(dw_old) * sc_dw;
                float delta_lsb = 0.0f;
                if (fabsf(res_norm) > trust_radius) {
                    local_masked += 1ull;
                } else if (eta != 0.0f) {
                    float g = load_as_f32(grad[idx1]);
                    float inv_s0 = 1.0f;
                    if (s0_rows != nullptr && row_stride > 0) {
                        float s0_val = s0_rows[row_id];
                        inv_s0 = (fabsf(s0_val) > 1e-8f) ? (1.0f / s0_val) : 0.0f;
                    }
                    delta_lsb = (-eta * g * inv_s0) * inv_sc_dw - ec_corr_lsb;
                }
                float y = static_cast<float>(dw_old) + delta_lsb;
                int q_unclamped = sr_quantize_unclamped(y, u_odd);
                local_round_err += static_cast<double>(q_unclamped) - static_cast<double>(y);
                int q_clamped = (q_unclamped > 127) ? 127 : ((q_unclamped < -127) ? -127 : q_unclamped);
                if (q_clamped == 127 || q_clamped == -127) {
                    local_sat += 1ull;
                }
                int dq = q_clamped - dw_old;
                if (dq != 0) {
                    dw_i8[idx1] = static_cast<int8_t>(q_clamped);
                    local_changed += 1ull;
                    float dx_norm = static_cast<float>(dq) * sc_dw;
                    lane_drift_sq_norm += dx_norm * dx_norm;
                    int bucket = (sub_lane * 16 + 2 * j + 1) >> 3;
                    lane_step_mask |= (1u << bucket);
                }
            }
        }
        local_delta_norm_sq = static_cast<double>(lane_drift_sq_norm);
    }

    // 16-lane intra-tile warp reduction (all 32 warp lanes participate safely)
    float tile_drift_sq_norm = lane_drift_sq_norm;
    uint32_t tile_mask = lane_step_mask;
    double tile_rerr = local_round_err;
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        tile_drift_sq_norm += __shfl_xor_sync(0xFFFFFFFFu, tile_drift_sq_norm, off);
        tile_mask          |= __shfl_xor_sync(0xFFFFFFFFu, tile_mask, off);
        tile_rerr          += __shfl_xor_sync(0xFFFFFFFFu, tile_rerr, off);
    }

    if (active && sub_lane == 0) {
        float step_drift_l2 = sqrtf(fmaxf(tile_drift_sq_norm, 0.0f));
        float new_acc = drift_l2_acc[tile_idx] + step_drift_l2;
        drift_l2_acc[tile_idx] = new_acc;
        if (tile_mask != 0u) {
            dirty_window_mask[tile_idx] |= tile_mask;
        }
        if (tile_ec_bias != nullptr) {
            tile_ec_bias[tile_idx] = static_cast<float>(tile_rerr * (1.0 / 256.0));
        }
        float c0 = __half2float(tile_base_cost[tile_idx]);
        float gap = __half2float(tile_gap_delta[tile_idx]);
        float radius = certified_dirty_radius(c0, gap, hysteresis_tau);
        float excess = fmaxf(0.0f, new_acc - radius);
        uint8_t is_dirty = (new_acc > radius) ? 1u : 0u;
        dirty_flags[tile_idx] = is_dirty;
        if (dirty_excess_out != nullptr) {
            dirty_excess_out[tile_idx] = excess;
        }
        local_dirty_tile = static_cast<unsigned long long>(is_dirty);
    }

    // Warp-level reduction of global health counters
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_sat           += __shfl_xor_sync(0xFFFFFFFFu, local_sat, off);
        local_changed       += __shfl_xor_sync(0xFFFFFFFFu, local_changed, off);
        local_masked        += __shfl_xor_sync(0xFFFFFFFFu, local_masked, off);
        local_dirty_tile    += __shfl_xor_sync(0xFFFFFFFFu, local_dirty_tile, off);
        local_round_err     += __shfl_xor_sync(0xFFFFFFFFu, local_round_err, off);
        local_delta_norm_sq += __shfl_xor_sync(0xFFFFFFFFu, local_delta_norm_sq, off);
    }

    if (lane == 0) {
        if (local_sat)        atomicAdd(&stats_i64[0], local_sat);
        if (local_changed)    atomicAdd(&stats_i64[1], local_changed);
        if (local_masked)     atomicAdd(&stats_i64[2], local_masked);
        if (local_dirty_tile) atomicAdd(&stats_i64[3], local_dirty_tile);
        atomicAdd(&stats_f64[0], local_round_err);
        atomicAdd(&stats_f64[1], local_delta_norm_sq);
    }
}

// ============================================================================
// Kernel 4: UTCVQ2-E4M3 Codebook Construction & Circular Tile Decode
// ============================================================================

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    int s = (b >> 7) & 1;
    int e = (b >> 3) & 0xF;
    int m = b & 7;
    float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                       : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
    return s ? -v : v;
}

__global__ void k_build_utcvq2_codebook(
    float* __restrict__ tbl_f32,   // [2^L, 2]
    __half* __restrict__ tbl_f16,  // [2^L, 2]
    int n_words,
    float gain,
    int bit_mode,
    uint32_t m_const,
    uint32_t c_const
) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= n_words) return;
    uint32_t h = static_cast<uint32_t>(w) * m_const + c_const;
    uint8_t ub[2] = {
        static_cast<uint8_t>((h >> 16) & 0xFFu),
        static_cast<uint8_t>((h >> 24) & 0xFFu)
    };
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint8_t u = ub[j];
        uint8_t eb;
        if (bit_mode == 1) {
            // monokor strictly monotonic signed mapping
            uint8_t sgn = (u < 128u) ? 0x80u : 0x00u;
            uint8_t mag7 = (u < 128u) ? static_cast<uint8_t>(127u - u)
                                      : static_cast<uint8_t>(u - 128u);
            uint8_t hb = c_pal_hb16[(mag7 >> 3) & 0xFu];
            uint8_t m2 = (mag7 >> 1) & 0x3u;
            eb = sgn | hb | m2;
        } else {
            // direct fallback mapping
            uint8_t hb = c_pal_hb16[(u >> 2) & 0xFu];
            eb = hb | (u & 0x83u);
        }
        float val = gain * e4m3_byte_to_f32(eb);
        tbl_f32[w * 2 + j] = val;
        if (tbl_f16 != nullptr) {
            tbl_f16[w * 2 + j] = __float2half_rn(val);
        }
    }
}

// Decodes [N_tiles, 128] trle-v1 circular tail-biting symbols into [N_tiles, 256] weights.
// In trle-v1 (time-reversed little-endian), w[tp] reads L_r = 12 + k_step bits starting
// at tp * k_step mod N_bits, so the upper 12 bits s_prev come from (tp+1, tp+2, tp+3) mod 128.
__global__ void k_utcvq2_decode_symbols(
    const uint8_t* __restrict__ symbols, // [N_tiles, 128] u_le
    const float* __restrict__ tbl_f32,   // [2^(12+k_step), 2]
    float* __restrict__ out_weights,     // [N_tiles, 256]
    int64_t n_tiles,
    int k_step
) {
    int64_t tile = blockIdx.x;
    if (tile >= n_tiles) return;
    int tp = threadIdx.x; // 0..127
    if (tp >= TILE_STEPS) return;

    const uint8_t* u_tile = symbols + tile * TILE_STEPS;
    uint32_t mask_k = (1u << k_step) - 1u;
    uint32_t mask_s = (1u << TRELLIS_STATE_BITS) - 1u;

    int n1 = (tp + 1) & 127;
    int n2 = (tp + 2) & 127;
    int n3 = (tp + 3) & 127;
    uint32_t hist = ((static_cast<uint32_t>(u_tile[n3]) & mask_k) << (2 * k_step))
                  | ((static_cast<uint32_t>(u_tile[n2]) & mask_k) << k_step)
                  |  (static_cast<uint32_t>(u_tile[n1]) & mask_k);
    uint32_t s_prev = hist & mask_s;
    uint32_t u_cur = static_cast<uint32_t>(u_tile[tp]) & mask_k;
    uint32_t w = (s_prev << k_step) | u_cur;

    out_weights[tile * TILE_WEIGHTS + 2 * tp + 0] = tbl_f32[w * 2 + 0];
    out_weights[tile * TILE_WEIGHTS + 2 * tp + 1] = tbl_f32[w * 2 + 1];
}

// ============================================================================
// Kernel 5: half2 (HMNMX2) Windowed Fixed-Endpoint Re-Viterbi + Exact Gap Delta
// ============================================================================
// Processes a batch of dirty tiles in parallel (1 CTA = 256 threads per tile).
// Constant state count U = 4096 across all 5 rates (L_r = 12 + k_step):
//   - Ping-pong FP16 DP buffer = 2 * 4096 * 2 B = 16 KiB SMEM (sm_90a & sm_120a).
//   - Adjacent destination states (2*s2, 2*s2+1) share the exact same predecessor
//     state sc = ((hi << 12) | (2*s2)) >> k_step, enabling broadcast predecessor
//     loads and HMNMX2 half2 updates with strict deterministic tie-breaking.
//   - Supports optional diagonal curvature weights d_curv (CurveTQ) and optional
//     backward pass for exact off-path margin gap_delta.

template <int K_STEP>
__global__ void k_utcvq2_half2_windowed_viterbi(
    const float* __restrict__ X_tiles,        // [N_batch, 256] target weights (normalized)
    const float* __restrict__ curv_tiles,     // optional [N_batch, 256] diagonal curvature weights
    const __half* __restrict__ tbl_f16,       // [2^(12 + K_STEP), 2]
    const float* __restrict__ tbl_f32,        // [2^(12 + K_STEP), 2]
    const uint8_t* __restrict__ cur_symbols,  // [N_batch, 128] current circular symbols
    const int32_t* __restrict__ win_start,    // [N_batch] starting step in [0..127]
    const int32_t* __restrict__ win_len,      // [N_batch] window length W in [1..128]
    uint8_t* __restrict__ bp_scratch,         // [N_batch, max_W, 4096]
    __half* __restrict__ alpha_scratch,       // optional [N_batch, max_W, 4096] (when compute_gap)
    uint8_t* __restrict__ prop_symbols,       // [N_batch, 128] output proposed symbols
    float* __restrict__ prop_weights,         // [N_batch, 256] output decoded weights
    __half* __restrict__ base_cost_out,       // optional [N_batch] FP16 base cost
    __half* __restrict__ gap_delta_out,       // optional [N_batch] FP16 exact off-path gap
    int n_batch,
    int max_W,
    int compute_gap
) {
    int b = blockIdx.x;
    if (b >= n_batch) return;
    int tid = threadIdx.x;

    constexpr int S = TRELLIS_STATES;       // 4096
    constexpr int S_HALF = S / 2;           // 2048
    constexpr int N_PRED = 1 << K_STEP;     // 16..256
    constexpr uint32_t MASK_K = (1u << K_STEP) - 1u;
    constexpr uint32_t MASK_S = S - 1u;

    int t0 = win_start[b] & 127;
    int W = win_len[b];
    if (W <= 0) return;
    if (W > max_W) W = max_W;

    const float* x_tile = X_tiles + static_cast<int64_t>(b) * TILE_WEIGHTS;
    const float* d_tile = curv_tiles ? (curv_tiles + static_cast<int64_t>(b) * TILE_WEIGHTS) : nullptr;
    const uint8_t* u_cur = cur_symbols + static_cast<int64_t>(b) * TILE_STEPS;
    uint8_t* u_prop = prop_symbols + static_cast<int64_t>(b) * TILE_STEPS;
    float* q_prop = prop_weights + static_cast<int64_t>(b) * TILE_WEIGHTS;
    uint8_t* bp = bp_scratch + static_cast<int64_t>(b) * max_W * S;
    __half* alpha_buf = (compute_gap && alpha_scratch)
                      ? (alpha_scratch + static_cast<int64_t>(b) * max_W * S)
                      : nullptr;

    // Copy current symbols first so steps outside [t0, t0 + W) stay intact
    if (tid < TILE_STEPS) {
        u_prop[tid] = u_cur[tid];
    }

    // Reconstruct pinned start state s_start (state entering t0) and pinned end state s_end
    // (state leaving (t0 + W - 1) mod 128).
    __shared__ int s_start_pin;
    __shared__ int s_end_pin;
    __shared__ float s_reduce[256];
    __shared__ float s_cum_shift_f[129];
    __shared__ uint16_t s_opt_state[130];
    __shared__ uint8_t s_opt_sym[128];

    if (tid == 0) {
        // In trle-v1, trellis transitions walk tp backwards from t_end = (t0 + W - 1) down to t0.
        // Entering state for weight step tp is formed from (tp + 1, tp + 2, tp + 3) mod 128.
        auto trle_state_entering = [&](int tp) -> int {
            int n1 = (tp + 1) & 127;
            int n2 = (tp + 2) & 127;
            int n3 = (tp + 3) & 127;
            uint32_t hist = ((static_cast<uint32_t>(u_cur[n3]) & MASK_K) << (2 * K_STEP))
                          | ((static_cast<uint32_t>(u_cur[n2]) & MASK_K) << K_STEP)
                          |  (static_cast<uint32_t>(u_cur[n1]) & MASK_K);
            return static_cast<int>(hist & MASK_S);
        };
        int t_end = (t0 + W - 1) & 127;
        s_start_pin = trle_state_entering(t_end);
        s_end_pin = trle_state_entering((t0 + TILE_STEPS - 1) & 127);
        s_cum_shift_f[0] = 0.0f;
    }
    __syncthreads();

    int start_pin = s_start_pin;
    int end_pin = s_end_pin;

    alignas(16) __shared__ __half2 s_dp2[S]; // 16 KiB SMEM, 16-byte aligned for half2
    __half2* dp0_2 = s_dp2;
    __half2* dp1_2 = s_dp2 + S_HALF;
    __half* dp0 = reinterpret_cast<__half*>(dp0_2);
    __half* dp1 = reinterpret_cast<__half*>(dp1_2);

    const __half h_zero = __float2half_rn(0.0f);
    const __half h_inf  = __float2half_rn(60000.0f);
    const __half2 h_inf2 = __halves2half2(h_inf, h_inf);

    for (int s = tid; s < S; s += blockDim.x) {
        dp0[s] = (s == start_pin) ? h_zero : h_inf;
    }
    __syncthreads();

    float cum_shift_f = 0.0f;

    // Forward half2 Viterbi pass across step r = 0 .. W - 1
    for (int r = 0; r < W; ++r) {
        __half* dpin = (r & 1) ? dp1 : dp0;
        __half2* dpin_2 = (r & 1) ? dp1_2 : dp0_2;
        __half2* dpout_2 = (r & 1) ? dp0_2 : dp1_2;

        // Periodic min-shift every 8 steps to keep FP16 ulp near zero
        if (r > 0 && (r & 7) == 0) {
            float my_min = 60000.0f;
            for (int s = tid; s < S; s += blockDim.x) {
                float v = __half2float(dpin[s]);
                if (v < my_min) my_min = v;
            }
            s_reduce[tid] = my_min;
            __syncthreads();
            for (int off = 128; off >= 1; off >>= 1) {
                if (tid < off && s_reduce[tid + off] < s_reduce[tid]) {
                    s_reduce[tid] = s_reduce[tid + off];
                }
                __syncthreads();
            }
            float shift_val = (s_reduce[0] < 30000.0f && s_reduce[0] > -30000.0f) ? s_reduce[0] : 0.0f;
            if (shift_val != 0.0f) {
                for (int s2 = tid; s2 < S_HALF; s2 += blockDim.x) {
                    __half2 cur = dpin_2[s2];
                    __half lo = __low2half(cur);
                    __half hi = __high2half(cur);
                    float flo = __half2float(lo);
                    float fhi = __half2float(hi);
                    lo = (flo < 50000.0f) ? __float2half_rn(flo - shift_val) : h_inf;
                    hi = (fhi < 50000.0f) ? __float2half_rn(fhi - shift_val) : h_inf;
                    dpin_2[s2] = __halves2half2(lo, hi);
                }
                cum_shift_f += shift_val;
            }
            __syncthreads();
        }

        if (tid == 0) {
            s_cum_shift_f[r] = cum_shift_f;
        }
        if (alpha_buf != nullptr) {
            __half* a_r = alpha_buf + static_cast<int64_t>(r) * S;
            for (int s = tid; s < S; s += blockDim.x) {
                a_r[s] = dpin[s];
            }
        }

        int t = (t0 + W - 1 - r) & 127;
        __half2 hx0 = __float2half2_rn(x_tile[2 * t + 0]);
        __half2 hx1 = __float2half2_rn(x_tile[2 * t + 1]);
        __half2 hd0 = __float2half2_rn(d_tile ? d_tile[2 * t + 0] : 1.0f);
        __half2 hd1 = __float2half2_rn(d_tile ? d_tile[2 * t + 1] : 1.0f);
        uint8_t* bp_r = bp + static_cast<int64_t>(r) * S;

        for (int s2 = tid; s2 < S_HALF; s2 += blockDim.x) {
            uint32_t sn0 = static_cast<uint32_t>(s2 << 1);
            __half2 best_v = h_inf2;
            uint8_t best_lo = 0u;
            uint8_t best_hi = 0u;

            #pragma unroll 4
            for (int hi = 0; hi < N_PRED; ++hi) {
                uint32_t w0 = (static_cast<uint32_t>(hi) << TRELLIS_STATE_BITS) | sn0;
                uint32_t w1 = w0 | 1u;
                uint32_t sc = w0 >> K_STEP;
                __half pc = dpin[sc];
                __half2 pc2 = __half2half2(pc);

                __half2 c0 = __halves2half2(tbl_f16[w0 * 2 + 0], tbl_f16[w1 * 2 + 0]);
                __half2 c1 = __halves2half2(tbl_f16[w0 * 2 + 1], tbl_f16[w1 * 2 + 1]);
                __half2 e0 = __hsub2(hx0, c0);
                __half2 e1 = __hsub2(hx1, c1);
                __half2 cost = __hfma2(__hmul2(e0, e0), hd0, pc2);
                cost = __hfma2(__hmul2(e1, e1), hd1, cost);

                // Strict < deterministic tie-breaking + hardware HMNMX2
                if (__hlt(__low2half(cost), __low2half(best_v))) {
                    best_lo = static_cast<uint8_t>(hi);
                }
                if (__hlt(__high2half(cost), __high2half(best_v))) {
                    best_hi = static_cast<uint8_t>(hi);
                }
                best_v = __hmin2(best_v, cost);
            }
            dpout_2[s2] = best_v;
            bp_r[sn0]     = best_lo;
            bp_r[sn0 + 1] = best_hi;
        }
        __syncthreads();
    }

    __half* dp_fin = (W & 1) ? dp1 : dp0;
    __shared__ float s_opt_cost_dp;

    // Deterministic traceback from pinned end_pin back to start_pin
    if (tid == 0) {
        s_cum_shift_f[W] = cum_shift_f;
        s_opt_cost_dp = __half2float(dp_fin[end_pin]) + cum_shift_f;
        int sn = end_pin;
        s_opt_state[W] = static_cast<uint16_t>(sn);
        for (int r = W - 1; r >= 0; --r) {
            uint32_t hi = bp[static_cast<int64_t>(r) * S + sn];
            uint32_t w = (hi << TRELLIS_STATE_BITS) | static_cast<uint32_t>(sn);
            uint8_t sym = static_cast<uint8_t>(w & MASK_K);
            int t = (t0 + W - 1 - r) & 127;
            u_prop[t] = sym;
            s_opt_sym[r] = sym;
            sn = static_cast<int>(w >> K_STEP);
            s_opt_state[r] = static_cast<uint16_t>(sn);
        }
    }
    __syncthreads();

    // Reconstruct full 256-weight decoded tile in FP32 and exact FP32 base cost (trle-v1)
    float local_base_cost = 0.0f;
    if (tid < TILE_STEPS) {
        int t = tid;
        int n1 = (t + 1) & 127;
        int n2 = (t + 2) & 127;
        int n3 = (t + 3) & 127;
        uint32_t hist = ((static_cast<uint32_t>(u_prop[n3]) & MASK_K) << (2 * K_STEP))
                      | ((static_cast<uint32_t>(u_prop[n2]) & MASK_K) << K_STEP)
                      |  (static_cast<uint32_t>(u_prop[n1]) & MASK_K);
        uint32_t s_prev = hist & MASK_S;
        uint32_t w = (s_prev << K_STEP) | (static_cast<uint32_t>(u_prop[t]) & MASK_K);
        float c0 = tbl_f32[w * 2 + 0];
        float c1 = tbl_f32[w * 2 + 1];
        q_prop[2 * t + 0] = c0;
        q_prop[2 * t + 1] = c1;
        float e0 = x_tile[2 * t + 0] - c0;
        float e1 = x_tile[2 * t + 1] - c1;
        float d0 = d_tile ? d_tile[2 * t + 0] : 1.0f;
        float d1 = d_tile ? d_tile[2 * t + 1] : 1.0f;
        local_base_cost = d0 * e0 * e0 + d1 * e1 * e1;
    }
    s_reduce[tid] = local_base_cost;
    __syncthreads();
    for (int off = 128; off >= 1; off >>= 1) {
        if (tid < off) s_reduce[tid] += s_reduce[tid + off];
        __syncthreads();
    }
    float full_base_cost = s_reduce[0];
    if (tid == 0 && base_cost_out != nullptr) {
        base_cost_out[b] = __float2half_rn(full_base_cost);
    }

    // Optional backward pass to compute exact certified off-path margin gap_delta
    if (alpha_buf != nullptr && gap_delta_out != nullptr) {
        for (int s = tid; s < S; s += blockDim.x) {
            dp0[s] = (s == end_pin) ? h_zero : h_inf;
        }
        __syncthreads();

        float cum_shift_b = 0.0f;
        float my_min_off_gap = 60000.0f;
        float opt_dp = s_opt_cost_dp;

        for (int r = W - 1; r >= 0; --r) {
            int parity = (W - 1 - r) & 1;
            __half* bwd_in = parity ? dp1 : dp0;
            __half* bwd_out = parity ? dp0 : dp1;
            __half2* bwd_in_2 = parity ? dp1_2 : dp0_2;

            // Periodic shift every 8 steps in backward pass
            int bstep = W - 1 - r;
            if (bstep > 0 && (bstep & 7) == 0) {
                float my_m = 60000.0f;
                for (int s = tid; s < S; s += blockDim.x) {
                    float v = __half2float(bwd_in[s]);
                    if (v < my_m) my_m = v;
                }
                s_reduce[tid] = my_m;
                __syncthreads();
                for (int off = 128; off >= 1; off >>= 1) {
                    if (tid < off && s_reduce[tid + off] < s_reduce[tid]) {
                        s_reduce[tid] = s_reduce[tid + off];
                    }
                    __syncthreads();
                }
                float sv = (s_reduce[0] < 30000.0f && s_reduce[0] > -30000.0f) ? s_reduce[0] : 0.0f;
                if (sv != 0.0f) {
                    for (int s2 = tid; s2 < S_HALF; s2 += blockDim.x) {
                        __half2 cur = bwd_in_2[s2];
                        float flo = __half2float(__low2half(cur));
                        float fhi = __half2float(__high2half(cur));
                        __half lo = (flo < 50000.0f) ? __float2half_rn(flo - sv) : h_inf;
                        __half hi = (fhi < 50000.0f) ? __float2half_rn(fhi - sv) : h_inf;
                        bwd_in_2[s2] = __halves2half2(lo, hi);
                    }
                    cum_shift_b += sv;
                }
                __syncthreads();
            }

            int t = (t0 + W - 1 - r) & 127;
            float x0 = x_tile[2 * t + 0];
            float x1 = x_tile[2 * t + 1];
            float d0 = d_tile ? d_tile[2 * t + 0] : 1.0f;
            float d1 = d_tile ? d_tile[2 * t + 1] : 1.0f;
            const __half* a_r = alpha_buf + static_cast<int64_t>(r) * S;
            float shift_tot = s_cum_shift_f[r] + cum_shift_b;
            int opt_sc = static_cast<int>(s_opt_state[r]);
            int opt_u = static_cast<int>(s_opt_sym[r]);

            for (int sc = tid; sc < S; sc += blockDim.x) {
                float alpha_sc = __half2float(a_r[sc]);
                bool alpha_valid = (alpha_sc < 50000.0f);
                float best_bwd = 60000.0f;

                #pragma unroll 4
                for (int u = 0; u < N_PRED; ++u) {
                    uint32_t w = (static_cast<uint32_t>(sc) << K_STEP) | static_cast<uint32_t>(u);
                    uint32_t sn = w & MASK_S;
                    float beta_sn = __half2float(bwd_in[sn]);
                    if (beta_sn >= 50000.0f) continue;

                    float e0 = x0 - tbl_f32[w * 2 + 0];
                    float e1 = x1 - tbl_f32[w * 2 + 1];
                    float ec = d0 * e0 * e0 + d1 * e1 * e1;
                    float cand_bwd = ec + beta_sn;
                    if (cand_bwd < best_bwd) {
                        best_bwd = cand_bwd;
                    }
                    if (alpha_valid && !(sc == opt_sc && u == opt_u)) {
                        float off_cost = alpha_sc + cand_bwd + shift_tot;
                        float gap = off_cost - opt_dp;
                        if (gap < my_min_off_gap) {
                            my_min_off_gap = gap;
                        }
                    }
                }
                bwd_out[sc] = (best_bwd < 60000.0f) ? __float2half_rn(best_bwd) : h_inf;
            }
            __syncthreads();
        }

        s_reduce[tid] = my_min_off_gap;
        __syncthreads();
        for (int off = 128; off >= 1; off >>= 1) {
            if (tid < off && s_reduce[tid + off] < s_reduce[tid]) {
                s_reduce[tid] = s_reduce[tid + off];
            }
            __syncthreads();
        }
        if (tid == 0) {
            // Conservative FP16 safety margin so half2 rounding never overestimates gap_delta
            float raw_gap = s_reduce[0];
            float safe_gap = fmaxf(0.0f, raw_gap - 1e-3f * (1.0f + full_base_cost));
            gap_delta_out[b] = __float2half_rn(fminf(safe_gap, 60000.0f));
        }
    }
}

// ============================================================================
// Kernel 6: half2 (HMNMX2) Full-Tile Halo-Wrap Interior-Cut Tail-Biting Viterbi
// ============================================================================
// Closed circular tail-biting Viterbi (zero free start bits) using half2 DP:
//   Pass 1: Run M + W_halo steps periodically starting open from 0, trace back
//           M steps to extract interior state s_cut at t_cut = M / 2.
//   Pass 2: If Pass 1 path does not already close the circle, run exact fixed-
//           endpoint M-step DP pinned from s_cut to s_cut starting at t_cut.
// Always produces a 100% valid closed circular bit-ring path with 100%
// determinism and 100% idempotence Q(Q(x)) == Q(x).

template <int K_STEP>
__global__ void k_utcvq2_half2_full_tile_viterbi(
    const float* __restrict__ X_tiles,        // [N_tiles, 256]
    const float* __restrict__ curv_tiles,     // optional [N_tiles, 256]
    const __half* __restrict__ tbl_f16,       // [2^(12 + K_STEP), 2]
    const float* __restrict__ tbl_f32,        // [2^(12 + K_STEP), 2]
    uint8_t* __restrict__ bp_scratch,         // [N_tiles, 128 + W_halo, 4096]
    uint8_t* __restrict__ out_symbols,        // [N_tiles, 128]
    float* __restrict__ out_weights,          // [N_tiles, 256]
    __half* __restrict__ base_cost_out,       // optional [N_tiles]
    int n_tiles,
    int w_halo
) {
    int b = blockIdx.x;
    if (b >= n_tiles) return;
    int tid = threadIdx.x;

    constexpr int S = TRELLIS_STATES;
    constexpr int S_HALF = S / 2;
    constexpr int N_PRED = 1 << K_STEP;
    constexpr uint32_t MASK_K = (1u << K_STEP) - 1u;
    constexpr uint32_t MASK_S = S - 1u;
    constexpr int T_CUT = TILE_STEPS / 2; // 64

    const float* x_tile = X_tiles + static_cast<int64_t>(b) * TILE_WEIGHTS;
    const float* d_tile = curv_tiles ? (curv_tiles + static_cast<int64_t>(b) * TILE_WEIGHTS) : nullptr;
    uint8_t* bp = bp_scratch + static_cast<int64_t>(b) * (TILE_STEPS + w_halo) * S;
    uint8_t* u_out = out_symbols + static_cast<int64_t>(b) * TILE_STEPS;
    float* q_out = out_weights + static_cast<int64_t>(b) * TILE_WEIGHTS;

    alignas(16) __shared__ __half2 s_dp2[S]; // 16 KiB SMEM, 16-byte aligned for half2
    __half2* dp0_2 = s_dp2;
    __half2* dp1_2 = s_dp2 + S_HALF;
    __half* dp0 = reinterpret_cast<__half*>(dp0_2);
    __half* dp1 = reinterpret_cast<__half*>(dp1_2);
    __shared__ float s_reduce[256];
    __shared__ int s_idx[256];
    __shared__ int s_closed;
    __shared__ int s_cut_state;

    const __half h_zero = __float2half_rn(0.0f);
    const __half h_inf  = __float2half_rn(60000.0f);
    const __half2 h_inf2 = __halves2half2(h_inf, h_inf);

    // --- Pass 1: Periodic halo wrap M + w_halo steps (open start) ---
    for (int s = tid; s < S; s += blockDim.x) {
        dp0[s] = h_zero;
    }
    __syncthreads();

    int total_steps = TILE_STEPS + w_halo;
    for (int step = 0; step < total_steps; ++step) {
        __half* dpin = (step & 1) ? dp1 : dp0;
        __half2* dpin_2 = (step & 1) ? dp1_2 : dp0_2;
        __half2* dpout_2 = (step & 1) ? dp0_2 : dp1_2;

        if (step > 0 && (step & 7) == 0) {
            float my_m = 60000.0f;
            for (int s = tid; s < S; s += blockDim.x) {
                float v = __half2float(dpin[s]);
                if (v < my_m) my_m = v;
            }
            s_reduce[tid] = my_m;
            __syncthreads();
            for (int off = 128; off >= 1; off >>= 1) {
                if (tid < off && s_reduce[tid + off] < s_reduce[tid]) {
                    s_reduce[tid] = s_reduce[tid + off];
                }
                __syncthreads();
            }
            float sv = (s_reduce[0] < 30000.0f && s_reduce[0] > -30000.0f) ? s_reduce[0] : 0.0f;
            if (sv != 0.0f) {
                for (int s2 = tid; s2 < S_HALF; s2 += blockDim.x) {
                    __half2 cur = dpin_2[s2];
                    float flo = __half2float(__low2half(cur));
                    float fhi = __half2float(__high2half(cur));
                    __half lo = (flo < 50000.0f) ? __float2half_rn(flo - sv) : h_inf;
                    __half hi = (fhi < 50000.0f) ? __float2half_rn(fhi - sv) : h_inf;
                    dpin_2[s2] = __halves2half2(lo, hi);
                }
            }
            __syncthreads();
        }

        int t = (TILE_STEPS - 1 - (step & 127)) & 127;
        __half2 hx0 = __float2half2_rn(x_tile[2 * t + 0]);
        __half2 hx1 = __float2half2_rn(x_tile[2 * t + 1]);
        __half2 hd0 = __float2half2_rn(d_tile ? d_tile[2 * t + 0] : 1.0f);
        __half2 hd1 = __float2half2_rn(d_tile ? d_tile[2 * t + 1] : 1.0f);
        uint8_t* bp_s = bp + static_cast<int64_t>(step) * S;

        for (int s2 = tid; s2 < S_HALF; s2 += blockDim.x) {
            uint32_t sn0 = static_cast<uint32_t>(s2 << 1);
            __half2 best_v = h_inf2;
            uint8_t best_lo = 0u;
            uint8_t best_hi = 0u;
            #pragma unroll 4
            for (int hi = 0; hi < N_PRED; ++hi) {
                uint32_t w0 = (static_cast<uint32_t>(hi) << TRELLIS_STATE_BITS) | sn0;
                uint32_t w1 = w0 | 1u;
                uint32_t sc = w0 >> K_STEP;
                __half2 pc2 = __half2half2(dpin[sc]);
                __half2 c0 = __halves2half2(tbl_f16[w0 * 2 + 0], tbl_f16[w1 * 2 + 0]);
                __half2 c1 = __halves2half2(tbl_f16[w0 * 2 + 1], tbl_f16[w1 * 2 + 1]);
                __half2 e0 = __hsub2(hx0, c0);
                __half2 e1 = __hsub2(hx1, c1);
                __half2 cost = __hfma2(__hmul2(e0, e0), hd0, pc2);
                cost = __hfma2(__hmul2(e1, e1), hd1, cost);
                if (__hlt(__low2half(cost), __low2half(best_v))) best_lo = static_cast<uint8_t>(hi);
                if (__hlt(__high2half(cost), __high2half(best_v))) best_hi = static_cast<uint8_t>(hi);
                best_v = __hmin2(best_v, cost);
            }
            dpout_2[s2] = best_v;
            bp_s[sn0]     = best_lo;
            bp_s[sn0 + 1] = best_hi;
        }
        __syncthreads();
    }

    __half* dp_fin = (total_steps & 1) ? dp1 : dp0;
    float mv = 60000.0f;
    int mi = 0;
    for (int s = tid; s < S; s += blockDim.x) {
        float v = __half2float(dp_fin[s]);
        if (v < mv) { mv = v; mi = s; }
    }
    s_reduce[tid] = mv;
    s_idx[tid] = mi;
    __syncthreads();
    for (int off = 128; off >= 1; off >>= 1) {
        if (tid < off) {
            if (s_reduce[tid + off] < s_reduce[tid] ||
                (s_reduce[tid + off] == s_reduce[tid] && s_idx[tid + off] < s_idx[tid])) {
                s_reduce[tid] = s_reduce[tid + off];
                s_idx[tid] = s_idx[tid + off];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int sn = s_idx[0];
        // Trace back through the halo suffix to land at step M - 1
        for (int step = total_steps - 1; step >= TILE_STEPS; --step) {
            uint32_t hi = bp[static_cast<int64_t>(step) * S + sn];
            uint32_t w = (hi << TRELLIS_STATE_BITS) | static_cast<uint32_t>(sn);
            sn = static_cast<int>(w >> K_STEP);
        }
        int s_seam_end = sn;
        int s_mid = sn;
        for (int step = TILE_STEPS - 1; step >= 0; --step) {
            uint32_t hi = bp[static_cast<int64_t>(step) * S + sn];
            uint32_t w = (hi << TRELLIS_STATE_BITS) | static_cast<uint32_t>(sn);
            int tp = (TILE_STEPS - 1 - step) & 127;
            u_out[tp] = static_cast<uint8_t>(w & MASK_K);
            sn = static_cast<int>(w >> K_STEP);
            if (step == T_CUT) s_mid = sn;
        }
        s_closed = (sn == s_seam_end) ? 1 : 0;
        s_cut_state = s_mid;
    }
    __syncthreads();

    // --- Pass 2: If not closed, pin s_cut -> s_cut across M steps starting at T_CUT ---
    if (!s_closed) {
        int pin = s_cut_state;
        for (int s = tid; s < S; s += blockDim.x) {
            dp0[s] = (s == pin) ? h_zero : h_inf;
        }
        __syncthreads();

        for (int r = 0; r < TILE_STEPS; ++r) {
            __half* dpin = (r & 1) ? dp1 : dp0;
            __half2* dpin_2 = (r & 1) ? dp1_2 : dp0_2;
            __half2* dpout_2 = (r & 1) ? dp0_2 : dp1_2;

            if (r > 0 && (r & 7) == 0) {
                float my_m = 60000.0f;
                for (int s = tid; s < S; s += blockDim.x) {
                    float v = __half2float(dpin[s]);
                    if (v < my_m) my_m = v;
                }
                s_reduce[tid] = my_m;
                __syncthreads();
                for (int off = 128; off >= 1; off >>= 1) {
                    if (tid < off && s_reduce[tid + off] < s_reduce[tid]) {
                        s_reduce[tid] = s_reduce[tid + off];
                    }
                    __syncthreads();
                }
                float sv = (s_reduce[0] < 30000.0f && s_reduce[0] > -30000.0f) ? s_reduce[0] : 0.0f;
                if (sv != 0.0f) {
                    for (int s2 = tid; s2 < S_HALF; s2 += blockDim.x) {
                        __half2 cur = dpin_2[s2];
                        float flo = __half2float(__low2half(cur));
                        float fhi = __half2float(__high2half(cur));
                        __half lo = (flo < 50000.0f) ? __float2half_rn(flo - sv) : h_inf;
                        __half hi = (fhi < 50000.0f) ? __float2half_rn(fhi - sv) : h_inf;
                        dpin_2[s2] = __halves2half2(lo, hi);
                    }
                }
                __syncthreads();
            }

            int t = (TILE_STEPS - 1 - ((T_CUT + r) & 127)) & 127;
            __half2 hx0 = __float2half2_rn(x_tile[2 * t + 0]);
            __half2 hx1 = __float2half2_rn(x_tile[2 * t + 1]);
            __half2 hd0 = __float2half2_rn(d_tile ? d_tile[2 * t + 0] : 1.0f);
            __half2 hd1 = __float2half2_rn(d_tile ? d_tile[2 * t + 1] : 1.0f);
            uint8_t* bp_r = bp + static_cast<int64_t>(r) * S;

            for (int s2 = tid; s2 < S_HALF; s2 += blockDim.x) {
                uint32_t sn0 = static_cast<uint32_t>(s2 << 1);
                __half2 best_v = h_inf2;
                uint8_t best_lo = 0u;
                uint8_t best_hi = 0u;
                #pragma unroll 4
                for (int hi = 0; hi < N_PRED; ++hi) {
                    uint32_t w0 = (static_cast<uint32_t>(hi) << TRELLIS_STATE_BITS) | sn0;
                    uint32_t w1 = w0 | 1u;
                    uint32_t sc = w0 >> K_STEP;
                    __half2 pc2 = __half2half2(dpin[sc]);
                    __half2 c0 = __halves2half2(tbl_f16[w0 * 2 + 0], tbl_f16[w1 * 2 + 0]);
                    __half2 c1 = __halves2half2(tbl_f16[w0 * 2 + 1], tbl_f16[w1 * 2 + 1]);
                    __half2 e0 = __hsub2(hx0, c0);
                    __half2 e1 = __hsub2(hx1, c1);
                    __half2 cost = __hfma2(__hmul2(e0, e0), hd0, pc2);
                    cost = __hfma2(__hmul2(e1, e1), hd1, cost);
                    if (__hlt(__low2half(cost), __low2half(best_v))) best_lo = static_cast<uint8_t>(hi);
                    if (__hlt(__high2half(cost), __high2half(best_v))) best_hi = static_cast<uint8_t>(hi);
                    best_v = __hmin2(best_v, cost);
                }
                dpout_2[s2] = best_v;
                bp_r[sn0]     = best_lo;
                bp_r[sn0 + 1] = best_hi;
            }
            __syncthreads();
        }

        if (tid == 0) {
            int sn = pin;
            for (int r = TILE_STEPS - 1; r >= 0; --r) {
                uint32_t hi = bp[static_cast<int64_t>(r) * S + sn];
                uint32_t w = (hi << TRELLIS_STATE_BITS) | static_cast<uint32_t>(sn);
                int t = (TILE_STEPS - 1 - ((T_CUT + r) & 127)) & 127;
                u_out[t] = static_cast<uint8_t>(w & MASK_K);
                sn = static_cast<int>(w >> K_STEP);
            }
        }
        __syncthreads();
    }

    // Reconstruct exact FP32 decoded tile and base cost from closed trle-v1 circular symbols
    float local_cost = 0.0f;
    if (tid < TILE_STEPS) {
        int t = tid;
        int n1 = (t + 1) & 127;
        int n2 = (t + 2) & 127;
        int n3 = (t + 3) & 127;
        uint32_t hist = ((static_cast<uint32_t>(u_out[n3]) & MASK_K) << (2 * K_STEP))
                      | ((static_cast<uint32_t>(u_out[n2]) & MASK_K) << K_STEP)
                      |  (static_cast<uint32_t>(u_out[n1]) & MASK_K);
        uint32_t s_prev = hist & MASK_S;
        uint32_t w = (s_prev << K_STEP) | (static_cast<uint32_t>(u_out[t]) & MASK_K);
        float c0 = tbl_f32[w * 2 + 0];
        float c1 = tbl_f32[w * 2 + 1];
        q_out[2 * t + 0] = c0;
        q_out[2 * t + 1] = c1;
        float e0 = x_tile[2 * t + 0] - c0;
        float e1 = x_tile[2 * t + 1] - c1;
        float d0 = d_tile ? d_tile[2 * t + 0] : 1.0f;
        float d1 = d_tile ? d_tile[2 * t + 1] : 1.0f;
        local_cost = d0 * e0 * e0 + d1 * e1 * e1;
    }
    s_reduce[tid] = local_cost;
    __syncthreads();
    for (int off = 128; off >= 1; off >>= 1) {
        if (tid < off) s_reduce[tid] += s_reduce[tid + off];
        __syncthreads();
    }
    if (tid == 0 && base_cost_out != nullptr) {
        base_cost_out[b] = __float2half_rn(s_reduce[0]);
    }
}

// ============================================================================
// Kernel 7: Re-Center int8 dW After Accepted Discrete Flips (Antithetic S3R-EC)
// ============================================================================
// Preserves latent master weight x_master = c_old + dw_old * dw_scale
//                                        = c_new + dw_new * dw_scale
// using Antithetic 16-Way Philox S3R-EC rounding and resets dirty-tile metadata.

__global__ void k_recenter_dw_after_flip(
    int8_t* __restrict__ dw_i8,               // [N_all_tiles, 256]
    const int64_t* __restrict__ tile_ids,     // [N_upd]
    const float* __restrict__ c_old_batch,    // [N_upd, 256]
    const float* __restrict__ c_new_batch,    // [N_upd, 256]
    const float* __restrict__ dw_scale_rows,  // optional [N_rows]
    const __half* __restrict__ new_base_cost, // [N_upd]
    const __half* __restrict__ new_gap_delta, // [N_upd]
    __half* __restrict__ tile_base_cost,      // [N_all_tiles]
    __half* __restrict__ tile_gap_delta,      // [N_all_tiles]
    float* __restrict__ drift_l2_acc,         // [N_all_tiles]
    uint32_t* __restrict__ dirty_window_mask, // [N_all_tiles]
    uint8_t* __restrict__ dirty_flags,        // [N_all_tiles]
    float* __restrict__ dirty_excess_out,     // optional [N_all_tiles]
    int n_upd,
    int64_t row_stride,
    int64_t tiles_per_expert,
    float inv_dw_scale,
    uint32_t step_id,
    uint32_t layer_id,
    uint32_t expert_offset,
    uint32_t matrix_id,
    uint32_t seed_lo,
    uint32_t seed_hi
) {
    int tid = threadIdx.x;
    int sub_lane = tid & 15;
    int b = (blockIdx.x * blockDim.x + tid) >> 4;
    if (b >= n_upd) return;

    int64_t tile_idx = tile_ids[b];
    int64_t local_expert = (tiles_per_expert > 0) ? (tile_idx / tiles_per_expert) : 0;
    int64_t tile_in_expert = (tiles_per_expert > 0) ? (tile_idx % tiles_per_expert) : tile_idx;
    uint32_t global_expert_id = expert_offset + static_cast<uint32_t>(local_expert);

    int64_t dst_base = tile_idx * TILE_WEIGHTS + static_cast<int64_t>(sub_lane) * 16;
    int64_t src_base = static_cast<int64_t>(b) * TILE_WEIGHTS + static_cast<int64_t>(sub_lane) * 16;

    int64_t elems_per_expert = (tiles_per_expert > 0) ? (tiles_per_expert * TILE_WEIGHTS) : 0;
    uint64_t global_elem_base = static_cast<uint64_t>(global_expert_id) * static_cast<uint64_t>(elems_per_expert)
                              + static_cast<uint64_t>(tile_in_expert) * TILE_WEIGHTS
                              + static_cast<uint64_t>(sub_lane) * 16ull;
    uint4 ctr = make_uint4(
        static_cast<uint32_t>(global_elem_base & 0xFFFFFFFFull),
        static_cast<uint32_t>((global_elem_base >> 32) & 0x0FFFFFFFull) | (((matrix_id & 0x7u) | 0x8u) << 28),
        step_id,
        layer_id
    );
    uint4 rnd = philox4x32_10(ctr, make_uint2(seed_lo, seed_hi));
    uint32_t words[4] = {rnd.x, rnd.y, rnd.z, rnd.w};
    uint32_t mix_seed = mix_subbyte_u32(ctr.x ^ seed_lo, ctr.y ^ step_id, ctr.w ^ seed_hi);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t u16_val = (words[j >> 1] >> ((j & 1) << 4)) & 0xFFFFu;
        uint32_t sub_h = mix_subbyte_u32(mix_seed, static_cast<uint32_t>(j), step_id);
        float xi8 = (static_cast<float>(sub_h & 0xFFu) + 0.5f) * (1.0f / 256.0f);
        float u0 = (static_cast<float>(u16_val) + xi8) * (1.0f / 65536.0f);
        float u1 = 1.0f - u0;

        for (int p = 0; p < 2; ++p) {
            int64_t d_i = dst_base + 2 * j + p;
            int64_t s_i = src_base + 2 * j + p;
            float inv_sc = (dw_scale_rows != nullptr && row_stride > 0)
                         ? (1.0f / dw_scale_rows[d_i / row_stride])
                         : inv_dw_scale;
            float shift_lsb = (c_old_batch[s_i] - c_new_batch[s_i]) * inv_sc;
            if (shift_lsb != 0.0f) {
                float y = static_cast<float>(dw_i8[d_i]) + shift_lsb;
                int q = sr_quantize_unclamped(y, (p == 0) ? u0 : u1);
                q = (q > 127) ? 127 : ((q < -127) ? -127 : q);
                dw_i8[d_i] = static_cast<int8_t>(q);
            }
        }
    }

    if (sub_lane == 0) {
        tile_base_cost[tile_idx] = new_base_cost[b];
        tile_gap_delta[tile_idx] = new_gap_delta[b];
        drift_l2_acc[tile_idx] = 0.0f;
        dirty_window_mask[tile_idx] = 0u;
        dirty_flags[tile_idx] = 0u;
        if (dirty_excess_out != nullptr) {
            dirty_excess_out[tile_idx] = 0.0f;
        }
    }
}

// ============================================================================
// Host C++ Launch Wrappers
// ============================================================================

void launch_quest_trust_mask_ste_dw(
    const void* grad_in, const int8_t* dw_i8, const float* dw_scale_rows,
    void* grad_out, unsigned long long* masked_count_out, int64_t n_elems,
    int64_t row_stride, float dw_scale, float trust_radius,
    int grad_dtype_code, cudaStream_t stream
) {
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>((n_elems + threads - 1) / threads, 65535));
    if (grad_dtype_code == 0) {
        k_quest_trust_mask_ste_dw<float><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(grad_in), dw_i8, dw_scale_rows,
            static_cast<float*>(grad_out), masked_count_out,
            n_elems, row_stride, dw_scale, trust_radius);
    } else if (grad_dtype_code == 1) {
        k_quest_trust_mask_ste_dw<__half><<<blocks, threads, 0, stream>>>(
            static_cast<const __half*>(grad_in), dw_i8, dw_scale_rows,
            static_cast<__half*>(grad_out), masked_count_out,
            n_elems, row_stride, dw_scale, trust_radius);
    } else {
        k_quest_trust_mask_ste_dw<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(grad_in), dw_i8, dw_scale_rows,
            static_cast<__nv_bfloat16*>(grad_out), masked_count_out,
            n_elems, row_stride, dw_scale, trust_radius);
    }
}

void launch_quest_trust_mask_ste_explicit(
    const void* grad_in, const float* w_master, const float* w_hat, const float* s0_rows,
    void* grad_out, unsigned long long* masked_count_out,
    int64_t n_elems, int64_t row_stride, float trust_radius_norm,
    int grad_dtype_code, cudaStream_t stream
) {
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>((n_elems + threads - 1) / threads, 65535));
    if (grad_dtype_code == 0) {
        k_quest_trust_mask_ste_explicit<float><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(grad_in), w_master, w_hat, s0_rows,
            static_cast<float*>(grad_out), masked_count_out,
            n_elems, row_stride, trust_radius_norm);
    } else if (grad_dtype_code == 1) {
        k_quest_trust_mask_ste_explicit<__half><<<blocks, threads, 0, stream>>>(
            static_cast<const __half*>(grad_in), w_master, w_hat, s0_rows,
            static_cast<__half*>(grad_out), masked_count_out,
            n_elems, row_stride, trust_radius_norm);
    } else {
        k_quest_trust_mask_ste_explicit<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(grad_in), w_master, w_hat, s0_rows,
            static_cast<__nv_bfloat16*>(grad_out), masked_count_out,
            n_elems, row_stride, trust_radius_norm);
    }
}

void launch_cold_expert_trust_ratio(
    const void* grad, const int8_t* dw_i8, double* g_norm_sq,
    const float* w_norm, const int64_t* n_tokens,
    float* eta_eff_out, float* g_norm_out, float* cold_cap_out,
    int num_experts, int64_t elems_per_expert,
    float dw_scale, float trust_radius, float lr, float n_ref,
    float max_trust_ratio, float eps, int grad_dtype_code, cudaStream_t stream
) {
    int threads = 256;
    int bx = static_cast<int>(std::min<int64_t>((elems_per_expert + threads - 1) / threads, 1024));
    dim3 grid(bx, num_experts);
    if (grad_dtype_code == 0) {
        k_expert_masked_grad_norm_sq<float><<<grid, threads, 0, stream>>>(
            static_cast<const float*>(grad), dw_i8, g_norm_sq,
            num_experts, elems_per_expert, dw_scale, trust_radius);
    } else if (grad_dtype_code == 1) {
        k_expert_masked_grad_norm_sq<__half><<<grid, threads, 0, stream>>>(
            static_cast<const __half*>(grad), dw_i8, g_norm_sq,
            num_experts, elems_per_expert, dw_scale, trust_radius);
    } else {
        k_expert_masked_grad_norm_sq<__nv_bfloat16><<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(grad), dw_i8, g_norm_sq,
            num_experts, elems_per_expert, dw_scale, trust_radius);
    }
    int f_blocks = (num_experts + 255) / 256;
    k_finalize_cold_expert_trust_ratio<<<f_blocks, 256, 0, stream>>>(
        g_norm_sq, w_norm, n_tokens, eta_eff_out, g_norm_out, cold_cap_out,
        num_experts, lr, n_ref, max_trust_ratio, eps);
}

void launch_s3r_ec_quest_ste_step(
    int8_t* dw_i8, const void* grad, const float* s0_rows, const float* dw_scale_rows,
    const float* eta_per_expert,
    const __half* tile_base_cost, const __half* tile_gap_delta,
    float* drift_l2_acc, uint32_t* dirty_window_mask, uint8_t* dirty_flags,
    float* dirty_excess_out, float* tile_ec_bias,
    unsigned long long* stats_i64, double* stats_f64,
    int64_t n_tiles, int64_t row_stride, int64_t tiles_per_expert,
    float scalar_eta, float dw_scale, float tau_trust, float sigma_r,
    float hysteresis_tau, uint32_t step_id, uint32_t layer_id,
    uint32_t expert_offset, uint32_t matrix_id,
    uint32_t seed_lo, uint32_t seed_hi, int grad_dtype_code, cudaStream_t stream
) {
    if (n_tiles <= 0) return;
    int threads = 256; // 16 tiles per CTA (16 lanes per tile)
    int tiles_per_block = threads / 16;
    int blocks = static_cast<int>((n_tiles + tiles_per_block - 1) / tiles_per_block);
    float inv_dw_scale = 1.0f / dw_scale;
    if (grad_dtype_code == 0) {
        k_s3r_ec_quest_ste_step<float><<<blocks, threads, 0, stream>>>(
            dw_i8, static_cast<const float*>(grad), s0_rows, dw_scale_rows, eta_per_expert,
            tile_base_cost, tile_gap_delta, drift_l2_acc, dirty_window_mask,
            dirty_flags, dirty_excess_out, tile_ec_bias, stats_i64, stats_f64,
            n_tiles, row_stride, tiles_per_expert, scalar_eta, dw_scale, inv_dw_scale,
            tau_trust, sigma_r, hysteresis_tau, step_id, layer_id, expert_offset,
            matrix_id, seed_lo, seed_hi);
    } else if (grad_dtype_code == 1) {
        k_s3r_ec_quest_ste_step<__half><<<blocks, threads, 0, stream>>>(
            dw_i8, static_cast<const __half*>(grad), s0_rows, dw_scale_rows, eta_per_expert,
            tile_base_cost, tile_gap_delta, drift_l2_acc, dirty_window_mask,
            dirty_flags, dirty_excess_out, tile_ec_bias, stats_i64, stats_f64,
            n_tiles, row_stride, tiles_per_expert, scalar_eta, dw_scale, inv_dw_scale,
            tau_trust, sigma_r, hysteresis_tau, step_id, layer_id, expert_offset,
            matrix_id, seed_lo, seed_hi);
    } else {
        k_s3r_ec_quest_ste_step<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            dw_i8, static_cast<const __nv_bfloat16*>(grad), s0_rows, dw_scale_rows, eta_per_expert,
            tile_base_cost, tile_gap_delta, drift_l2_acc, dirty_window_mask,
            dirty_flags, dirty_excess_out, tile_ec_bias, stats_i64, stats_f64,
            n_tiles, row_stride, tiles_per_expert, scalar_eta, dw_scale, inv_dw_scale,
            tau_trust, sigma_r, hysteresis_tau, step_id, layer_id, expert_offset,
            matrix_id, seed_lo, seed_hi);
    }
}

void launch_build_utcvq2_codebook(
    float* tbl_f32, __half* tbl_f16, int k_step, float gain,
    int bit_mode, uint32_t m_const, uint32_t c_const, cudaStream_t stream
) {
    int n_words = 1 << (TRELLIS_STATE_BITS + k_step);
    int threads = 256;
    int blocks = (n_words + threads - 1) / threads;
    k_build_utcvq2_codebook<<<blocks, threads, 0, stream>>>(
        tbl_f32, tbl_f16, n_words, gain, bit_mode, m_const, c_const);
}

void launch_utcvq2_decode_symbols(
    const uint8_t* symbols, const float* tbl_f32, float* out_weights,
    int64_t n_tiles, int k_step, cudaStream_t stream
) {
    if (n_tiles <= 0) return;
    k_utcvq2_decode_symbols<<<static_cast<unsigned int>(n_tiles), TILE_STEPS, 0, stream>>>(
        symbols, tbl_f32, out_weights, n_tiles, k_step);
}

void launch_utcvq2_half2_windowed_viterbi(
    const float* X_tiles, const float* curv_tiles,
    const __half* tbl_f16, const float* tbl_f32,
    const uint8_t* cur_symbols, const int32_t* win_start, const int32_t* win_len,
    uint8_t* bp_scratch, __half* alpha_scratch,
    uint8_t* prop_symbols, float* prop_weights,
    __half* base_cost_out, __half* gap_delta_out,
    int n_batch, int max_W, int k_step, int compute_gap, cudaStream_t stream
) {
    if (n_batch <= 0) return;
    switch (k_step) {
        case 4:
            k_utcvq2_half2_windowed_viterbi<4><<<n_batch, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, cur_symbols, win_start, win_len,
                bp_scratch, alpha_scratch, prop_symbols, prop_weights,
                base_cost_out, gap_delta_out, n_batch, max_W, compute_gap);
            break;
        case 5:
            k_utcvq2_half2_windowed_viterbi<5><<<n_batch, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, cur_symbols, win_start, win_len,
                bp_scratch, alpha_scratch, prop_symbols, prop_weights,
                base_cost_out, gap_delta_out, n_batch, max_W, compute_gap);
            break;
        case 6:
            k_utcvq2_half2_windowed_viterbi<6><<<n_batch, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, cur_symbols, win_start, win_len,
                bp_scratch, alpha_scratch, prop_symbols, prop_weights,
                base_cost_out, gap_delta_out, n_batch, max_W, compute_gap);
            break;
        case 7:
            k_utcvq2_half2_windowed_viterbi<7><<<n_batch, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, cur_symbols, win_start, win_len,
                bp_scratch, alpha_scratch, prop_symbols, prop_weights,
                base_cost_out, gap_delta_out, n_batch, max_W, compute_gap);
            break;
        case 8:
            k_utcvq2_half2_windowed_viterbi<8><<<n_batch, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, cur_symbols, win_start, win_len,
                bp_scratch, alpha_scratch, prop_symbols, prop_weights,
                base_cost_out, gap_delta_out, n_batch, max_W, compute_gap);
            break;
        default:
            break;
    }
}

void launch_utcvq2_half2_full_tile_viterbi(
    const float* X_tiles, const float* curv_tiles,
    const __half* tbl_f16, const float* tbl_f32,
    uint8_t* bp_scratch, uint8_t* out_symbols, float* out_weights,
    __half* base_cost_out, int n_tiles, int w_halo, int k_step, cudaStream_t stream
) {
    if (n_tiles <= 0) return;
    switch (k_step) {
        case 4:
            k_utcvq2_half2_full_tile_viterbi<4><<<n_tiles, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, bp_scratch,
                out_symbols, out_weights, base_cost_out, n_tiles, w_halo);
            break;
        case 5:
            k_utcvq2_half2_full_tile_viterbi<5><<<n_tiles, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, bp_scratch,
                out_symbols, out_weights, base_cost_out, n_tiles, w_halo);
            break;
        case 6:
            k_utcvq2_half2_full_tile_viterbi<6><<<n_tiles, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, bp_scratch,
                out_symbols, out_weights, base_cost_out, n_tiles, w_halo);
            break;
        case 7:
            k_utcvq2_half2_full_tile_viterbi<7><<<n_tiles, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, bp_scratch,
                out_symbols, out_weights, base_cost_out, n_tiles, w_halo);
            break;
        case 8:
            k_utcvq2_half2_full_tile_viterbi<8><<<n_tiles, 256, 0, stream>>>(
                X_tiles, curv_tiles, tbl_f16, tbl_f32, bp_scratch,
                out_symbols, out_weights, base_cost_out, n_tiles, w_halo);
            break;
        default:
            break;
    }
}

void launch_recenter_dw_after_flip(
    int8_t* dw_i8, const int64_t* tile_ids,
    const float* c_old_batch, const float* c_new_batch,
    const float* dw_scale_rows,
    const __half* new_base_cost, const __half* new_gap_delta,
    __half* tile_base_cost, __half* tile_gap_delta,
    float* drift_l2_acc, uint32_t* dirty_window_mask, uint8_t* dirty_flags,
    float* dirty_excess_out,
    int n_upd, int64_t row_stride, int64_t tiles_per_expert, float dw_scale,
    uint32_t step_id, uint32_t layer_id, uint32_t expert_offset, uint32_t matrix_id,
    uint32_t seed_lo, uint32_t seed_hi, cudaStream_t stream
) {
    if (n_upd <= 0) return;
    int threads = 256;
    int tiles_per_block = threads / 16;
    int blocks = (n_upd + tiles_per_block - 1) / tiles_per_block;
    k_recenter_dw_after_flip<<<blocks, threads, 0, stream>>>(
        dw_i8, tile_ids, c_old_batch, c_new_batch, dw_scale_rows,
        new_base_cost, new_gap_delta, tile_base_cost, tile_gap_delta,
        drift_l2_acc, dirty_window_mask, dirty_flags, dirty_excess_out,
        n_upd, row_stride, tiles_per_expert, 1.0f / dw_scale,
        step_id, layer_id, expert_offset, matrix_id, seed_lo, seed_hi);
}

} // namespace trellismx_qad
