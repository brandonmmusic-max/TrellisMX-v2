// PyTorch C++ bindings for Antithetic 16-Way Philox S3R-EC, QuEST trust-masked
// STE, cold-expert trust-ratio SGD scaling, certified dirty-tile gap tracking,
// and half2 UTCVQ2-E4M3 windowed/full-tile Viterbi kernels.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>
#include <tuple>
#include <vector>

namespace trellismx_qad {

void launch_quest_trust_mask_ste_dw(
    const void* grad_in, const int8_t* dw_i8, const float* dw_scale_rows,
    void* grad_out, unsigned long long* masked_count_out, int64_t n_elems,
    int64_t row_stride, float dw_scale, float trust_radius,
    int grad_dtype_code, cudaStream_t stream);

void launch_quest_trust_mask_ste_explicit(
    const void* grad_in, const float* w_master, const float* w_hat, const float* s0_rows,
    void* grad_out, unsigned long long* masked_count_out,
    int64_t n_elems, int64_t row_stride, float trust_radius_norm,
    int grad_dtype_code, cudaStream_t stream);

void launch_cold_expert_trust_ratio(
    const void* grad, const int8_t* dw_i8, double* g_norm_sq,
    const float* w_norm, const int64_t* n_tokens,
    float* eta_eff_out, float* g_norm_out, float* cold_cap_out,
    int num_experts, int64_t elems_per_expert,
    float dw_scale, float trust_radius, float lr, float n_ref,
    float max_trust_ratio, float eps, int grad_dtype_code, cudaStream_t stream);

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
    uint32_t seed_lo, uint32_t seed_hi, int grad_dtype_code, cudaStream_t stream);

void launch_build_utcvq2_codebook(
    float* tbl_f32, __half* tbl_f16, int k_step, float gain,
    int bit_mode, uint32_t m_const, uint32_t c_const, cudaStream_t stream);

void launch_utcvq2_decode_symbols(
    const uint8_t* symbols, const float* tbl_f32, float* out_weights,
    int64_t n_tiles, int k_step, cudaStream_t stream);

void launch_utcvq2_half2_windowed_viterbi(
    const float* X_tiles, const float* curv_tiles,
    const __half* tbl_f16, const float* tbl_f32,
    const uint8_t* cur_symbols, const int32_t* win_start, const int32_t* win_len,
    uint8_t* bp_scratch, __half* alpha_scratch,
    uint8_t* prop_symbols, float* prop_weights,
    __half* base_cost_out, __half* gap_delta_out,
    int n_batch, int max_W, int k_step, int compute_gap, cudaStream_t stream);

void launch_utcvq2_half2_full_tile_viterbi(
    const float* X_tiles, const float* curv_tiles,
    const __half* tbl_f16, const float* tbl_f32,
    uint8_t* bp_scratch, uint8_t* out_symbols, float* out_weights,
    __half* base_cost_out, int n_tiles, int w_halo, int k_step, cudaStream_t stream);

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
    uint32_t seed_lo, uint32_t seed_hi, cudaStream_t stream);

} // namespace trellismx_qad

namespace {

int grad_dtype_to_code(at::ScalarType dt) {
    if (dt == at::kFloat) return 0;
    if (dt == at::kHalf) return 1;
    if (dt == at::kBFloat16) return 2;
    TORCH_CHECK(false, "grad must have dtype float32, float16, or bfloat16");
    return -1;
}

std::tuple<torch::Tensor, int64_t> quest_trust_mask_ste_dw_op(
    torch::Tensor grad_in,
    torch::Tensor dw_i8,
    c10::optional<torch::Tensor> dw_scale_rows_opt,
    int64_t row_stride,
    double dw_scale,
    double tau_trust,
    double sigma_r
) {
    TORCH_CHECK(grad_in.is_cuda() && dw_i8.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(dw_i8.scalar_type() == at::kChar, "dw_i8 must have dtype int8");
    TORCH_CHECK(grad_in.numel() == dw_i8.numel(), "grad_in and dw_i8 numel mismatch");
    const c10::cuda::CUDAGuard device_guard(grad_in.device());

    auto g_in = grad_in.contiguous();
    auto dw = dw_i8.contiguous();
    auto g_out = torch::empty_like(g_in);
    auto masked_cnt = torch::zeros({1}, torch::dtype(torch::kInt64).device(g_in.device()));

    const float* dw_sc_ptr = nullptr;
    torch::Tensor dw_sc_c;
    if (dw_scale_rows_opt.has_value() && dw_scale_rows_opt.value().defined()) {
        dw_sc_c = dw_scale_rows_opt.value().to(at::kFloat).contiguous();
        TORCH_CHECK(dw_sc_c.is_cuda(), "dw_scale_rows must be a CUDA tensor");
        dw_sc_ptr = dw_sc_c.data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    trellismx_qad::launch_quest_trust_mask_ste_dw(
        g_in.data_ptr(),
        dw.data_ptr<int8_t>(),
        dw_sc_ptr,
        g_out.data_ptr(),
        reinterpret_cast<unsigned long long*>(masked_cnt.data_ptr<int64_t>()),
        g_in.numel(),
        row_stride,
        static_cast<float>(dw_scale),
        static_cast<float>(tau_trust * sigma_r),
        grad_dtype_to_code(g_in.scalar_type()),
        stream);
    return {g_out, masked_cnt.item<int64_t>()};
}

std::tuple<torch::Tensor, int64_t> quest_trust_mask_ste_explicit_op(
    torch::Tensor grad_in,
    torch::Tensor w_master,
    torch::Tensor w_hat,
    c10::optional<torch::Tensor> s0_rows_opt,
    int64_t row_stride,
    double tau_trust,
    double sigma_r
) {
    TORCH_CHECK(grad_in.is_cuda() && w_master.is_cuda() && w_hat.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(w_master.scalar_type() == at::kFloat && w_hat.scalar_type() == at::kFloat,
                "w_master and w_hat must be float32");
    TORCH_CHECK(grad_in.numel() == w_master.numel() && grad_in.numel() == w_hat.numel(), "numel mismatch");
    const c10::cuda::CUDAGuard device_guard(grad_in.device());

    auto g_in = grad_in.contiguous();
    auto wm = w_master.contiguous();
    auto wh = w_hat.contiguous();
    auto g_out = torch::empty_like(g_in);
    auto masked_cnt = torch::zeros({1}, torch::dtype(torch::kInt64).device(g_in.device()));

    const float* s0_ptr = nullptr;
    torch::Tensor s0_contig;
    if (s0_rows_opt.has_value() && s0_rows_opt.value().defined()) {
        s0_contig = s0_rows_opt.value().contiguous();
        TORCH_CHECK(s0_contig.is_cuda() && s0_contig.scalar_type() == at::kFloat, "s0_rows must be CUDA float32");
        s0_ptr = s0_contig.data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    trellismx_qad::launch_quest_trust_mask_ste_explicit(
        g_in.data_ptr(),
        wm.data_ptr<float>(),
        wh.data_ptr<float>(),
        s0_ptr,
        g_out.data_ptr(),
        reinterpret_cast<unsigned long long*>(masked_cnt.data_ptr<int64_t>()),
        g_in.numel(),
        row_stride,
        static_cast<float>(tau_trust * sigma_r),
        grad_dtype_to_code(g_in.scalar_type()),
        stream);
    return {g_out, masked_cnt.item<int64_t>()};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compute_cold_expert_trust_ratio_op(
    torch::Tensor grad,
    c10::optional<torch::Tensor> dw_i8_opt,
    torch::Tensor w_norm,
    torch::Tensor n_tokens,
    double dw_scale,
    double tau_trust,
    double sigma_r,
    double lr,
    double n_ref,
    double max_trust_ratio,
    double eps
) {
    TORCH_CHECK(grad.is_cuda() && w_norm.is_cuda() && n_tokens.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(grad.dim() >= 2, "grad must have shape [E, ...]");
    int num_experts = static_cast<int>(grad.size(0));
    int64_t elems_per_expert = grad.numel() / num_experts;
    TORCH_CHECK(w_norm.numel() == num_experts && n_tokens.numel() == num_experts,
                "w_norm and n_tokens must have length E");
    const c10::cuda::CUDAGuard device_guard(grad.device());

    auto g_c = grad.contiguous();
    auto wn_c = w_norm.to(at::kFloat).contiguous();
    auto nt_c = n_tokens.to(at::kLong).contiguous();
    const int8_t* dw_ptr = nullptr;
    torch::Tensor dw_c;
    if (dw_i8_opt.has_value() && dw_i8_opt.value().defined()) {
        dw_c = dw_i8_opt.value().contiguous();
        TORCH_CHECK(dw_c.is_cuda() && dw_c.scalar_type() == at::kChar && dw_c.numel() == g_c.numel(),
                    "dw_i8 must match grad numel with int8 dtype");
        dw_ptr = dw_c.data_ptr<int8_t>();
    }

    auto g_norm_sq = torch::zeros({num_experts}, torch::dtype(torch::kFloat64).device(g_c.device()));
    auto eta_eff = torch::empty({num_experts}, torch::dtype(torch::kFloat32).device(g_c.device()));
    auto g_norm = torch::empty({num_experts}, torch::dtype(torch::kFloat32).device(g_c.device()));
    auto cold_cap = torch::empty({num_experts}, torch::dtype(torch::kFloat32).device(g_c.device()));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    trellismx_qad::launch_cold_expert_trust_ratio(
        g_c.data_ptr(),
        dw_ptr,
        g_norm_sq.data_ptr<double>(),
        wn_c.data_ptr<float>(),
        nt_c.data_ptr<int64_t>(),
        eta_eff.data_ptr<float>(),
        g_norm.data_ptr<float>(),
        cold_cap.data_ptr<float>(),
        num_experts,
        elems_per_expert,
        static_cast<float>(dw_scale),
        static_cast<float>(tau_trust * sigma_r),
        static_cast<float>(lr),
        static_cast<float>(n_ref),
        static_cast<float>(max_trust_ratio),
        static_cast<float>(eps),
        grad_dtype_to_code(g_c.scalar_type()),
        stream);
    return {eta_eff, g_norm, cold_cap};
}

std::tuple<torch::Tensor, torch::Tensor> s3r_ec_quest_ste_step_op(
    torch::Tensor dw_i8,
    torch::Tensor grad,
    c10::optional<torch::Tensor> s0_rows_opt,
    c10::optional<torch::Tensor> dw_scale_rows_opt,
    c10::optional<torch::Tensor> eta_per_expert_opt,
    torch::Tensor tile_base_cost,
    torch::Tensor tile_gap_delta,
    torch::Tensor drift_l2_acc,
    torch::Tensor dirty_window_mask,
    torch::Tensor dirty_flags,
    c10::optional<torch::Tensor> dirty_excess_opt,
    c10::optional<torch::Tensor> tile_ec_bias_opt,
    int64_t row_stride,
    int64_t tiles_per_expert,
    double scalar_eta,
    double dw_scale,
    double tau_trust,
    double sigma_r,
    double hysteresis_tau,
    int64_t step_id,
    int64_t layer_id,
    int64_t expert_offset,
    int64_t matrix_id,
    int64_t seed_lo,
    int64_t seed_hi
) {
    TORCH_CHECK(dw_i8.is_cuda() && grad.is_cuda(), "dw_i8 and grad must be CUDA tensors");
    TORCH_CHECK(dw_i8.is_contiguous(), "dw_i8 must be contiguous for in-place update");
    TORCH_CHECK(dw_i8.scalar_type() == at::kChar, "dw_i8 must have dtype int8");
    TORCH_CHECK(dw_i8.numel() == grad.numel(), "dw_i8 and grad numel mismatch");
    TORCH_CHECK(dw_i8.numel() % 256 == 0, "dw_i8 numel must be divisible by tile size 256");
    int64_t n_tiles = dw_i8.numel() / 256;

    TORCH_CHECK(tile_base_cost.is_cuda() && tile_base_cost.scalar_type() == at::kHalf && tile_base_cost.numel() == n_tiles,
                "tile_base_cost must be CUDA float16 [n_tiles]");
    TORCH_CHECK(tile_gap_delta.is_cuda() && tile_gap_delta.scalar_type() == at::kHalf && tile_gap_delta.numel() == n_tiles,
                "tile_gap_delta must be CUDA float16 [n_tiles]");
    TORCH_CHECK(drift_l2_acc.is_cuda() && drift_l2_acc.is_contiguous() && drift_l2_acc.scalar_type() == at::kFloat && drift_l2_acc.numel() == n_tiles,
                "drift_l2_acc must be contiguous CUDA float32 [n_tiles]");
    TORCH_CHECK(dirty_window_mask.is_cuda() && dirty_window_mask.is_contiguous() &&
                (dirty_window_mask.scalar_type() == at::kInt || dirty_window_mask.scalar_type() == at::kUInt32) &&
                dirty_window_mask.numel() == n_tiles,
                "dirty_window_mask must be contiguous CUDA int32/uint32 [n_tiles]");
    TORCH_CHECK(dirty_flags.is_cuda() && dirty_flags.is_contiguous() && dirty_flags.scalar_type() == at::kByte && dirty_flags.numel() == n_tiles,
                "dirty_flags must be contiguous CUDA uint8 [n_tiles]");
    TORCH_CHECK(dw_scale > 0.0, "dw_scale must be positive");

    const c10::cuda::CUDAGuard device_guard(dw_i8.device());
    auto g_c = grad.contiguous();
    auto base_c = tile_base_cost.contiguous();
    auto gap_c = tile_gap_delta.contiguous();

    const float* s0_ptr = nullptr;
    torch::Tensor s0_c;
    if (s0_rows_opt.has_value() && s0_rows_opt.value().defined()) {
        s0_c = s0_rows_opt.value().contiguous();
        TORCH_CHECK(s0_c.is_cuda() && s0_c.scalar_type() == at::kFloat, "s0_rows must be CUDA float32");
        s0_ptr = s0_c.data_ptr<float>();
    }

    const float* dw_sc_ptr = nullptr;
    torch::Tensor dw_sc_c;
    if (dw_scale_rows_opt.has_value() && dw_scale_rows_opt.value().defined()) {
        dw_sc_c = dw_scale_rows_opt.value().to(at::kFloat).contiguous();
        TORCH_CHECK(dw_sc_c.is_cuda(), "dw_scale_rows must be CUDA float32");
        dw_sc_ptr = dw_sc_c.data_ptr<float>();
    }

    const float* eta_ptr = nullptr;
    torch::Tensor eta_c;
    if (eta_per_expert_opt.has_value() && eta_per_expert_opt.value().defined()) {
        eta_c = eta_per_expert_opt.value().contiguous();
        TORCH_CHECK(eta_c.is_cuda() && eta_c.scalar_type() == at::kFloat, "eta_per_expert must be CUDA float32");
        eta_ptr = eta_c.data_ptr<float>();
    }

    float* excess_ptr = nullptr;
    if (dirty_excess_opt.has_value() && dirty_excess_opt.value().defined()) {
        auto& ex_t = dirty_excess_opt.value();
        TORCH_CHECK(ex_t.is_cuda() && ex_t.is_contiguous() && ex_t.scalar_type() == at::kFloat && ex_t.numel() == n_tiles,
                    "dirty_excess must be contiguous CUDA float32 [n_tiles]");
        excess_ptr = ex_t.data_ptr<float>();
    }

    float* ec_ptr = nullptr;
    if (tile_ec_bias_opt.has_value() && tile_ec_bias_opt.value().defined()) {
        auto& ec_t = tile_ec_bias_opt.value();
        TORCH_CHECK(ec_t.is_cuda() && ec_t.is_contiguous() && ec_t.scalar_type() == at::kFloat && ec_t.numel() == n_tiles,
                    "tile_ec_bias must be contiguous CUDA float32 [n_tiles]");
        ec_ptr = ec_t.data_ptr<float>();
    }

    auto stats_i64 = torch::zeros({4}, torch::dtype(torch::kInt64).device(dw_i8.device()));
    auto stats_f64 = torch::zeros({2}, torch::dtype(torch::kFloat64).device(dw_i8.device()));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    trellismx_qad::launch_s3r_ec_quest_ste_step(
        dw_i8.data_ptr<int8_t>(),
        g_c.data_ptr(),
        s0_ptr,
        dw_sc_ptr,
        eta_ptr,
        reinterpret_cast<const __half*>(base_c.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gap_c.data_ptr<at::Half>()),
        drift_l2_acc.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(dirty_window_mask.data_ptr()),
        dirty_flags.data_ptr<uint8_t>(),
        excess_ptr,
        ec_ptr,
        reinterpret_cast<unsigned long long*>(stats_i64.data_ptr<int64_t>()),
        stats_f64.data_ptr<double>(),
        n_tiles,
        row_stride,
        tiles_per_expert,
        static_cast<float>(scalar_eta),
        static_cast<float>(dw_scale),
        static_cast<float>(tau_trust),
        static_cast<float>(sigma_r),
        static_cast<float>(hysteresis_tau),
        static_cast<uint32_t>(step_id),
        static_cast<uint32_t>(layer_id),
        static_cast<uint32_t>(expert_offset),
        static_cast<uint32_t>(matrix_id),
        static_cast<uint32_t>(seed_lo),
        static_cast<uint32_t>(seed_hi),
        grad_dtype_to_code(g_c.scalar_type()),
        stream);

    return {stats_i64, stats_f64};
}

std::tuple<torch::Tensor, torch::Tensor> utcvq2_build_codebook_op(
    int64_t k_step,
    double gain,
    int64_t bit_mode,
    int64_t m_const,
    int64_t c_const,
    torch::Device device
) {
    TORCH_CHECK(k_step >= 4 && k_step <= 8, "k_step must be in [4, 8]");
    TORCH_CHECK(device.is_cuda(), "codebook device must be CUDA");
    const c10::cuda::CUDAGuard device_guard(device);

    int64_t n_words = 1LL << (12 + k_step);
    auto tbl_f32 = torch::empty({n_words, 2}, torch::dtype(torch::kFloat32).device(device));
    auto tbl_f16 = torch::empty({n_words, 2}, torch::dtype(torch::kFloat16).device(device));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    trellismx_qad::launch_build_utcvq2_codebook(
        tbl_f32.data_ptr<float>(),
        reinterpret_cast<__half*>(tbl_f16.data_ptr<at::Half>()),
        static_cast<int>(k_step),
        static_cast<float>(gain),
        static_cast<int>(bit_mode),
        static_cast<uint32_t>(m_const),
        static_cast<uint32_t>(c_const),
        stream);
    return {tbl_f32, tbl_f16};
}

torch::Tensor utcvq2_decode_symbols_op(
    torch::Tensor symbols,
    torch::Tensor tbl_f32,
    int64_t k_step
) {
    TORCH_CHECK(symbols.is_cuda() && tbl_f32.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(symbols.scalar_type() == at::kByte && symbols.dim() == 2 && symbols.size(1) == 128,
                "symbols must be CUDA uint8 [N_tiles, 128]");
    TORCH_CHECK(tbl_f32.scalar_type() == at::kFloat, "tbl_f32 must be float32");
    TORCH_CHECK(k_step >= 4 && k_step <= 8, "k_step must be in [4, 8]");
    const c10::cuda::CUDAGuard device_guard(symbols.device());

    auto sym_c = symbols.contiguous();
    auto tbl_c = tbl_f32.contiguous();
    int64_t n_tiles = sym_c.size(0);
    auto out = torch::empty({n_tiles, 256}, torch::dtype(torch::kFloat32).device(sym_c.device()));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    trellismx_qad::launch_utcvq2_decode_symbols(
        sym_c.data_ptr<uint8_t>(),
        tbl_c.data_ptr<float>(),
        out.data_ptr<float>(),
        n_tiles,
        static_cast<int>(k_step),
        stream);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> utcvq2_half2_windowed_viterbi_op(
    torch::Tensor X_tiles,
    c10::optional<torch::Tensor> curv_tiles_opt,
    torch::Tensor tbl_f16,
    torch::Tensor tbl_f32,
    torch::Tensor cur_symbols,
    torch::Tensor win_start,
    torch::Tensor win_len,
    int64_t k_step,
    bool compute_gap
) {
    TORCH_CHECK(X_tiles.is_cuda() && tbl_f16.is_cuda() && tbl_f32.is_cuda() && cur_symbols.is_cuda(),
                "inputs must be CUDA tensors");
    TORCH_CHECK(X_tiles.dim() == 2 && X_tiles.size(1) == 256 && X_tiles.scalar_type() == at::kFloat,
                "X_tiles must be float32 [N_batch, 256]");
    TORCH_CHECK(cur_symbols.dim() == 2 && cur_symbols.size(1) == 128 && cur_symbols.scalar_type() == at::kByte,
                "cur_symbols must be uint8 [N_batch, 128]");
    TORCH_CHECK(k_step >= 4 && k_step <= 8, "k_step must be in [4, 8]");
    const c10::cuda::CUDAGuard device_guard(X_tiles.device());

    int n_batch = static_cast<int>(X_tiles.size(0));
    auto x_c = X_tiles.contiguous();
    auto t16_c = tbl_f16.contiguous();
    auto t32_c = tbl_f32.contiguous();
    auto sym_c = cur_symbols.contiguous();
    auto ws_c = win_start.to(at::kInt).contiguous();
    auto wl_c = win_len.to(at::kInt).contiguous();

    const float* curv_ptr = nullptr;
    torch::Tensor curv_c;
    if (curv_tiles_opt.has_value() && curv_tiles_opt.value().defined()) {
        curv_c = curv_tiles_opt.value().to(at::kFloat).contiguous();
        TORCH_CHECK(curv_c.is_cuda() && curv_c.numel() == x_c.numel(), "curv_tiles shape mismatch");
        curv_ptr = curv_c.data_ptr<float>();
    }

    int max_W = n_batch > 0 ? std::min<int>(128, std::max<int>(1, wl_c.max().item<int>())) : 1;
    auto bp_scratch = torch::empty({n_batch, max_W, 4096}, torch::dtype(torch::kByte).device(x_c.device()));
    torch::Tensor alpha_scratch;
    __half* alpha_ptr = nullptr;
    if (compute_gap) {
        alpha_scratch = torch::empty({n_batch, max_W, 4096}, torch::dtype(torch::kFloat16).device(x_c.device()));
        alpha_ptr = reinterpret_cast<__half*>(alpha_scratch.data_ptr<at::Half>());
    }
    auto prop_sym = torch::empty({n_batch, 128}, torch::dtype(torch::kByte).device(x_c.device()));
    auto prop_w = torch::empty({n_batch, 256}, torch::dtype(torch::kFloat32).device(x_c.device()));
    auto base_cost = torch::zeros({n_batch}, torch::dtype(torch::kFloat16).device(x_c.device()));
    auto gap_delta = torch::zeros({n_batch}, torch::dtype(torch::kFloat16).device(x_c.device()));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    trellismx_qad::launch_utcvq2_half2_windowed_viterbi(
        x_c.data_ptr<float>(),
        curv_ptr,
        reinterpret_cast<const __half*>(t16_c.data_ptr<at::Half>()),
        t32_c.data_ptr<float>(),
        sym_c.data_ptr<uint8_t>(),
        ws_c.data_ptr<int32_t>(),
        wl_c.data_ptr<int32_t>(),
        bp_scratch.data_ptr<uint8_t>(),
        alpha_ptr,
        prop_sym.data_ptr<uint8_t>(),
        prop_w.data_ptr<float>(),
        reinterpret_cast<__half*>(base_cost.data_ptr<at::Half>()),
        compute_gap ? reinterpret_cast<__half*>(gap_delta.data_ptr<at::Half>()) : nullptr,
        n_batch,
        max_W,
        static_cast<int>(k_step),
        compute_gap ? 1 : 0,
        stream);
    return {prop_sym, prop_w, base_cost, gap_delta};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> utcvq2_half2_full_tile_viterbi_op(
    torch::Tensor X_tiles,
    c10::optional<torch::Tensor> curv_tiles_opt,
    torch::Tensor tbl_f16,
    torch::Tensor tbl_f32,
    int64_t k_step,
    int64_t w_halo,
    bool compute_gap
) {
    TORCH_CHECK(X_tiles.is_cuda() && tbl_f16.is_cuda() && tbl_f32.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(X_tiles.dim() == 2 && X_tiles.size(1) == 256 && X_tiles.scalar_type() == at::kFloat,
                "X_tiles must be float32 [N_tiles, 256]");
    TORCH_CHECK(k_step >= 4 && k_step <= 8, "k_step must be in [4, 8]");
    TORCH_CHECK(w_halo >= 0 && w_halo <= 64, "w_halo must be in [0, 64]");
    const c10::cuda::CUDAGuard device_guard(X_tiles.device());

    int n_tiles = static_cast<int>(X_tiles.size(0));
    auto x_c = X_tiles.contiguous();
    auto t16_c = tbl_f16.contiguous();
    auto t32_c = tbl_f32.contiguous();

    const float* curv_ptr = nullptr;
    torch::Tensor curv_c;
    if (curv_tiles_opt.has_value() && curv_tiles_opt.value().defined()) {
        curv_c = curv_tiles_opt.value().to(at::kFloat).contiguous();
        TORCH_CHECK(curv_c.is_cuda() && curv_c.numel() == x_c.numel(), "curv_tiles shape mismatch");
        curv_ptr = curv_c.data_ptr<float>();
    }

    auto bp_scratch = torch::empty({n_tiles, 128 + w_halo, 4096}, torch::dtype(torch::kByte).device(x_c.device()));
    auto out_sym = torch::empty({n_tiles, 128}, torch::dtype(torch::kByte).device(x_c.device()));
    auto out_w = torch::empty({n_tiles, 256}, torch::dtype(torch::kFloat32).device(x_c.device()));
    auto base_cost = torch::zeros({n_tiles}, torch::dtype(torch::kFloat16).device(x_c.device()));
    auto gap_delta = torch::zeros({n_tiles}, torch::dtype(torch::kFloat16).device(x_c.device()));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    trellismx_qad::launch_utcvq2_half2_full_tile_viterbi(
        x_c.data_ptr<float>(),
        curv_ptr,
        reinterpret_cast<const __half*>(t16_c.data_ptr<at::Half>()),
        t32_c.data_ptr<float>(),
        bp_scratch.data_ptr<uint8_t>(),
        out_sym.data_ptr<uint8_t>(),
        out_w.data_ptr<float>(),
        reinterpret_cast<__half*>(base_cost.data_ptr<at::Half>()),
        n_tiles,
        static_cast<int>(w_halo),
        static_cast<int>(k_step),
        stream);

    if (compute_gap && n_tiles > 0) {
        // Compute exact closed-ring off-path margin around the encoded path
        auto ws = torch::zeros({n_tiles}, torch::dtype(torch::kInt32).device(x_c.device()));
        auto wl = torch::full({n_tiles}, 128, torch::dtype(torch::kInt32).device(x_c.device()));
        auto alpha_scratch = torch::empty({n_tiles, 128, 4096}, torch::dtype(torch::kFloat16).device(x_c.device()));
        auto bp_gap = torch::empty({n_tiles, 128, 4096}, torch::dtype(torch::kByte).device(x_c.device()));
        auto tmp_sym = torch::empty_like(out_sym);
        auto tmp_w = torch::empty_like(out_w);
        trellismx_qad::launch_utcvq2_half2_windowed_viterbi(
            x_c.data_ptr<float>(),
            curv_ptr,
            reinterpret_cast<const __half*>(t16_c.data_ptr<at::Half>()),
            t32_c.data_ptr<float>(),
            out_sym.data_ptr<uint8_t>(),
            ws.data_ptr<int32_t>(),
            wl.data_ptr<int32_t>(),
            bp_gap.data_ptr<uint8_t>(),
            reinterpret_cast<__half*>(alpha_scratch.data_ptr<at::Half>()),
            tmp_sym.data_ptr<uint8_t>(),
            tmp_w.data_ptr<float>(),
            reinterpret_cast<__half*>(base_cost.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(gap_delta.data_ptr<at::Half>()),
            n_tiles,
            128,
            static_cast<int>(k_step),
            1,
            stream);
        out_sym = tmp_sym;
        out_w = tmp_w;
    }

    return {out_sym, out_w, base_cost, gap_delta};
}

void recenter_dw_after_flip_op(
    torch::Tensor dw_i8,
    torch::Tensor tile_ids,
    torch::Tensor c_old_batch,
    torch::Tensor c_new_batch,
    c10::optional<torch::Tensor> dw_scale_rows_opt,
    torch::Tensor new_base_cost,
    torch::Tensor new_gap_delta,
    torch::Tensor tile_base_cost,
    torch::Tensor tile_gap_delta,
    torch::Tensor drift_l2_acc,
    torch::Tensor dirty_window_mask,
    torch::Tensor dirty_flags,
    c10::optional<torch::Tensor> dirty_excess_opt,
    int64_t row_stride,
    int64_t tiles_per_expert,
    double dw_scale,
    int64_t step_id,
    int64_t layer_id,
    int64_t expert_offset,
    int64_t matrix_id,
    int64_t seed_lo,
    int64_t seed_hi
) {
    TORCH_CHECK(dw_i8.is_cuda() && dw_i8.is_contiguous() && dw_i8.scalar_type() == at::kChar,
                "dw_i8 must be contiguous CUDA int8");
    int n_upd = static_cast<int>(tile_ids.numel());
    if (n_upd == 0) return;
    const c10::cuda::CUDAGuard device_guard(dw_i8.device());

    auto tid_c = tile_ids.to(at::kLong).contiguous();
    auto co_c = c_old_batch.to(at::kFloat).contiguous();
    auto cn_c = c_new_batch.to(at::kFloat).contiguous();
    auto nbc_c = new_base_cost.to(at::kHalf).contiguous();
    auto ngd_c = new_gap_delta.to(at::kHalf).contiguous();

    const float* dw_sc_ptr = nullptr;
    torch::Tensor dw_sc_c;
    if (dw_scale_rows_opt.has_value() && dw_scale_rows_opt.value().defined()) {
        dw_sc_c = dw_scale_rows_opt.value().to(at::kFloat).contiguous();
        TORCH_CHECK(dw_sc_c.is_cuda(), "dw_scale_rows must be CUDA float32");
        dw_sc_ptr = dw_sc_c.data_ptr<float>();
    }

    float* excess_ptr = nullptr;
    if (dirty_excess_opt.has_value() && dirty_excess_opt.value().defined()) {
        auto& ex_t = dirty_excess_opt.value();
        TORCH_CHECK(ex_t.is_cuda() && ex_t.is_contiguous() && ex_t.scalar_type() == at::kFloat,
                    "dirty_excess must be contiguous CUDA float32");
        excess_ptr = ex_t.data_ptr<float>();
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    trellismx_qad::launch_recenter_dw_after_flip(
        dw_i8.data_ptr<int8_t>(),
        tid_c.data_ptr<int64_t>(),
        co_c.data_ptr<float>(),
        cn_c.data_ptr<float>(),
        dw_sc_ptr,
        reinterpret_cast<const __half*>(nbc_c.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(ngd_c.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(tile_base_cost.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(tile_gap_delta.data_ptr<at::Half>()),
        drift_l2_acc.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(dirty_window_mask.data_ptr()),
        dirty_flags.data_ptr<uint8_t>(),
        excess_ptr,
        n_upd,
        row_stride,
        tiles_per_expert,
        static_cast<float>(dw_scale),
        static_cast<uint32_t>(step_id),
        static_cast<uint32_t>(layer_id),
        static_cast<uint32_t>(expert_offset),
        static_cast<uint32_t>(matrix_id),
        static_cast<uint32_t>(seed_lo),
        static_cast<uint32_t>(seed_hi),
        stream);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Antithetic 16-Way Philox S3R-EC, QuEST trust-masked STE, cold-expert trust-ratio SGD, and half2 UTCVQ2-E4M3 Viterbi kernels";
    m.def("quest_trust_mask_ste_dw", &quest_trust_mask_ste_dw_op,
          "Apply QuEST trust-masked STE using int8 dW codebook-normalized residuals");
    m.def("quest_trust_mask_ste_explicit", &quest_trust_mask_ste_explicit_op,
          "Apply QuEST trust-masked STE using explicit W_master and W_hat tensors");
    m.def("compute_cold_expert_trust_ratio", &compute_cold_expert_trust_ratio_op,
          "Compute masked gradient norms and cold-expert capped trust-ratio step sizes");
    m.def("s3r_ec_quest_ste_step", &s3r_ec_quest_ste_step_op,
          "Fused Antithetic 16-Way Philox S3R-EC int8 dW update with QuEST trust mask and certified dirty-tile gap check");
    m.def("utcvq2_build_codebook", &utcvq2_build_codebook_op,
          "Build UTCVQ2-E4M3 codebook tables (float32 and float16) for k_step in [4, 8]");
    m.def("utcvq2_decode_symbols", &utcvq2_decode_symbols_op,
          "Decode circular tail-biting UTCVQ2-E4M3 tile symbols to float32 weights");
    m.def("utcvq2_half2_windowed_viterbi", &utcvq2_half2_windowed_viterbi_op,
          "Run half2 (HMNMX2) windowed fixed-endpoint re-Viterbi with optional exact off-path gap delta");
    m.def("utcvq2_half2_full_tile_viterbi", &utcvq2_half2_full_tile_viterbi_op,
          "Run half2 (HMNMX2) full-tile Halo-Wrap Interior-Cut circular tail-biting Viterbi");
    m.def("recenter_dw_after_flip", &recenter_dw_after_flip_op,
          "Re-center int8 dW via Antithetic S3R-EC after accepted discrete flips and reset dirty-tile metadata");
}
