// PyTorch C++/CUDA bindings for procedural-npk2 half2 CurveTQ Viterbi kernels.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>

namespace npk2 {

cudaError_t launch_build_codebook_tables(
    float* tbl_f32,
    void* tbl_f16,
    void* tbl_h2x4,
    uint8_t* tbl_e4m3,
    int k_step,
    uint32_t M_const,
    uint32_t C_const,
    int bit_mode,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

cudaError_t launch_viterbi_exact_all_starts_mse(
    const float* X_tile,
    const float* tbl_f32,
    const float* d_tile,
    float* s0_mse_out,
    int k_step,
    float gain,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

}  // namespace npk2

namespace {

static constexpr int kM = 128;
static constexpr int kT = 256;
static constexpr int kU = 4096;

static int resolve_grid_ctas(int N_tiles, int max_ctas, int device_index) {
    if (N_tiles <= 0) return 0;
    int cap = max_ctas;
    if (cap <= 0) {
        int sm_count = 0;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_index);
        cap = std::max(1, sm_count * 4);
    }
    return std::min(N_tiles, cap);
}

static void check_k_step(int k_step) {
    TORCH_CHECK(k_step >= 4 && k_step <= 8,
                "k_step must be in {4, 5, 6, 7, 8}, got ", k_step);
}

static void check_cuda_f32_contiguous(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must have dtype float32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

static int validate_d_t(
    const std::optional<torch::Tensor>& d_t_opt,
    int N_tiles,
    const torch::Device& device
) {
    if (!d_t_opt.has_value()) return 0;
    const auto& d = d_t_opt.value();
    check_cuda_f32_contiguous(d, "d_t");
    TORCH_CHECK(d.device() == device, "d_t must be on the same CUDA device as X");
    if (d.numel() == kT) {
        return 0;  // broadcast [128, 2] or [256]
    }
    TORCH_CHECK(d.numel() == static_cast<int64_t>(N_tiles) * kT,
                "d_t must have 256 elements (broadcast) or N_tiles*256 elements, got ",
                d.numel());
    return 1;  // per-tile
}

static void validate_gains(
    const std::optional<torch::Tensor>& gains_opt,
    float gain_scalar,
    int N_tiles,
    const torch::Device& device
) {
    if (gains_opt.has_value()) {
        const auto& g = gains_opt.value();
        check_cuda_f32_contiguous(g, "gains");
        TORCH_CHECK(g.device() == device, "gains must be on the same CUDA device as X");
        TORCH_CHECK(g.numel() == N_tiles, "gains must have length N_tiles=", N_tiles);
    } else {
        TORCH_CHECK(gain_scalar > 0.0f && std::isfinite(gain_scalar),
                    "gain_scalar must be finite and positive, got ", gain_scalar);
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
py_build_codebook_tables(
    int k_step,
    uint32_t M_const,
    uint32_t C_const,
    int bit_mode,
    int device_index
) {
    check_k_step(k_step);
    TORCH_CHECK(bit_mode == 0 || bit_mode == 1,
                "bit_mode must be 0 (direct) or 1 (monokor), got ", bit_mode);

    const int L = 12 + k_step;
    const int64_t n_entries = int64_t{1} << L;
    const int64_t n_quads = n_entries >> 2;

    c10::cuda::CUDAGuard guard(device_index);
    auto dev = torch::Device(torch::kCUDA, device_index);

    auto tbl_f32 = torch::empty({n_entries, 2}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto tbl_f16 = torch::empty({n_entries, 2}, torch::TensorOptions().dtype(torch::kFloat16).device(dev));
    auto tbl_h2x4 = torch::empty({n_quads, 4}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    auto tbl_e4m3 = torch::empty({n_entries, 2}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);
    cudaError_t err = npk2::launch_build_codebook_tables(
        tbl_f32.data_ptr<float>(),
        tbl_f16.data_ptr(),
        tbl_h2x4.data_ptr(),
        tbl_e4m3.data_ptr<uint8_t>(),
        k_step, M_const, C_const, bit_mode, stream);
    TORCH_CHECK(err == cudaSuccess,
                "launch_build_codebook_tables failed: ", cudaGetErrorString(err));

    return std::make_tuple(tbl_f32, tbl_f16, tbl_h2x4, tbl_e4m3);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
py_viterbi_circular_half2(
    const torch::Tensor& X,
    const torch::Tensor& tbl_h2x4,
    const torch::Tensor& tbl_f32,
    std::optional<torch::Tensor> d_t_opt,
    std::optional<torch::Tensor> gains_opt,
    float gain_scalar,
    float d_clamp,
    int k_step,
    int w_halo,
    std::optional<torch::Tensor> bp_workspace_opt,
    int max_ctas
) {
    check_k_step(k_step);
    check_cuda_f32_contiguous(X, "X");
    TORCH_CHECK(X.numel() % kT == 0, "X.numel() must be a multiple of 256, got ", X.numel());
    TORCH_CHECK(w_halo >= 0 && w_halo <= 128, "w_halo must be in [0, 128], got ", w_halo);
    TORCH_CHECK(d_clamp == 0.0f || d_clamp >= 1.0f, "d_clamp must be 0 (off) or >= 1.0, got ", d_clamp);

    const int N_tiles = static_cast<int>(X.numel() / kT);
    const int L = 12 + k_step;
    const int64_t n_entries = int64_t{1} << L;
    const int64_t n_quads = n_entries >> 2;
    const int tile_bytes = 16 * k_step;

    TORCH_CHECK(tbl_h2x4.is_cuda() && tbl_h2x4.is_contiguous() && tbl_h2x4.device() == X.device(),
                "tbl_h2x4 must be a contiguous CUDA tensor on X.device()");
    TORCH_CHECK(tbl_h2x4.numel() * tbl_h2x4.element_size() == n_quads * 16,
                "tbl_h2x4 byte size mismatch for L=", L);
    check_cuda_f32_contiguous(tbl_f32, "tbl_f32");
    TORCH_CHECK(tbl_f32.device() == X.device() && tbl_f32.numel() == n_entries * 2,
                "tbl_f32 shape mismatch for L=", L);

    const int d_per_tile = validate_d_t(d_t_opt, N_tiles, X.device());
    validate_gains(gains_opt, gain_scalar, N_tiles, X.device());

    c10::cuda::CUDAGuard guard(X.device());
    const int grid_ctas = resolve_grid_ctas(N_tiles, max_ctas, X.get_device());
    const int64_t required_bp_bytes = static_cast<int64_t>(grid_ctas) * (kM + w_halo) * kU;

    torch::Tensor bp_ws;
    if (bp_workspace_opt.has_value()) {
        bp_ws = bp_workspace_opt.value();
        TORCH_CHECK(bp_ws.is_cuda() && bp_ws.is_contiguous() &&
                    bp_ws.scalar_type() == torch::kUInt8 && bp_ws.device() == X.device(),
                    "bp_workspace must be contiguous uint8 CUDA tensor on X.device()");
        TORCH_CHECK(bp_ws.numel() >= required_bp_bytes,
                    "bp_workspace too small: need ", required_bp_bytes, " bytes, got ", bp_ws.numel());
    } else if (N_tiles > 0) {
        bp_ws = torch::empty({required_bp_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(X.device()));
    }

    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(X.device());

    auto packed_out = torch::empty({N_tiles, tile_bytes}, u8_opts);
    auto q_out = torch::empty({N_tiles, kM, 2}, f32_opts);
    auto mse_out = torch::empty({N_tiles}, f32_opts);
    auto closed_out = torch::empty({N_tiles}, i32_opts);

    if (N_tiles > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(X.get_device());
        cudaError_t err = npk2::launch_viterbi_circular_half2(
            X.data_ptr<float>(),
            tbl_h2x4.data_ptr(),
            tbl_f32.data_ptr<float>(),
            d_t_opt.has_value() ? d_t_opt.value().data_ptr<float>() : nullptr,
            gains_opt.has_value() ? gains_opt.value().data_ptr<float>() : nullptr,
            bp_ws.data_ptr<uint8_t>(),
            packed_out.data_ptr<uint8_t>(),
            q_out.data_ptr<float>(),
            mse_out.data_ptr<float>(),
            closed_out.data_ptr<int32_t>(),
            N_tiles, k_step, w_halo, gain_scalar, d_clamp, d_per_tile, grid_ctas, stream);
        TORCH_CHECK(err == cudaSuccess,
                    "launch_viterbi_circular_half2 failed: ", cudaGetErrorString(err));
    }

    return std::make_tuple(packed_out, q_out, mse_out, closed_out);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
py_viterbi_circular_fp32(
    const torch::Tensor& X,
    const torch::Tensor& tbl_f32,
    std::optional<torch::Tensor> d_t_opt,
    std::optional<torch::Tensor> gains_opt,
    float gain_scalar,
    float d_clamp,
    int k_step,
    int w_halo,
    std::optional<torch::Tensor> bp_workspace_opt,
    int max_ctas
) {
    check_k_step(k_step);
    check_cuda_f32_contiguous(X, "X");
    TORCH_CHECK(X.numel() % kT == 0, "X.numel() must be a multiple of 256, got ", X.numel());
    TORCH_CHECK(w_halo >= 0 && w_halo <= 128, "w_halo must be in [0, 128], got ", w_halo);
    TORCH_CHECK(d_clamp == 0.0f || d_clamp >= 1.0f, "d_clamp must be 0 (off) or >= 1.0, got ", d_clamp);

    const int N_tiles = static_cast<int>(X.numel() / kT);
    const int L = 12 + k_step;
    const int64_t n_entries = int64_t{1} << L;
    const int tile_bytes = 16 * k_step;

    check_cuda_f32_contiguous(tbl_f32, "tbl_f32");
    TORCH_CHECK(tbl_f32.device() == X.device() && tbl_f32.numel() == n_entries * 2,
                "tbl_f32 shape mismatch for L=", L);

    const int d_per_tile = validate_d_t(d_t_opt, N_tiles, X.device());
    validate_gains(gains_opt, gain_scalar, N_tiles, X.device());

    c10::cuda::CUDAGuard guard(X.device());
    const int grid_ctas = resolve_grid_ctas(N_tiles, max_ctas, X.get_device());
    const int64_t required_bp_bytes = static_cast<int64_t>(grid_ctas) * (kM + w_halo) * kU;

    torch::Tensor bp_ws;
    if (bp_workspace_opt.has_value()) {
        bp_ws = bp_workspace_opt.value();
        TORCH_CHECK(bp_ws.is_cuda() && bp_ws.is_contiguous() &&
                    bp_ws.scalar_type() == torch::kUInt8 && bp_ws.device() == X.device(),
                    "bp_workspace must be contiguous uint8 CUDA tensor on X.device()");
        TORCH_CHECK(bp_ws.numel() >= required_bp_bytes,
                    "bp_workspace too small: need ", required_bp_bytes, " bytes, got ", bp_ws.numel());
    } else if (N_tiles > 0) {
        bp_ws = torch::empty({required_bp_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(X.device()));
    }

    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(X.device());

    auto packed_out = torch::empty({N_tiles, tile_bytes}, u8_opts);
    auto q_out = torch::empty({N_tiles, kM, 2}, f32_opts);
    auto mse_out = torch::empty({N_tiles}, f32_opts);
    auto closed_out = torch::empty({N_tiles}, i32_opts);

    if (N_tiles > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(X.get_device());
        cudaError_t err = npk2::launch_viterbi_circular_fp32(
            X.data_ptr<float>(),
            tbl_f32.data_ptr<float>(),
            d_t_opt.has_value() ? d_t_opt.value().data_ptr<float>() : nullptr,
            gains_opt.has_value() ? gains_opt.value().data_ptr<float>() : nullptr,
            bp_ws.data_ptr<uint8_t>(),
            packed_out.data_ptr<uint8_t>(),
            q_out.data_ptr<float>(),
            mse_out.data_ptr<float>(),
            closed_out.data_ptr<int32_t>(),
            N_tiles, k_step, w_halo, gain_scalar, d_clamp, d_per_tile, grid_ctas, stream);
        TORCH_CHECK(err == cudaSuccess,
                    "launch_viterbi_circular_fp32 failed: ", cudaGetErrorString(err));
    }

    return std::make_tuple(packed_out, q_out, mse_out, closed_out);
}

torch::Tensor py_viterbi_exact_all_starts_mse(
    const torch::Tensor& X_tile,
    const torch::Tensor& tbl_f32,
    std::optional<torch::Tensor> d_tile_opt,
    float gain,
    int k_step
) {
    check_k_step(k_step);
    check_cuda_f32_contiguous(X_tile, "X_tile");
    TORCH_CHECK(X_tile.numel() == kT, "X_tile must contain exactly 256 elements");
    const int L = 12 + k_step;
    const int64_t n_entries = int64_t{1} << L;
    check_cuda_f32_contiguous(tbl_f32, "tbl_f32");
    TORCH_CHECK(tbl_f32.device() == X_tile.device() && tbl_f32.numel() == n_entries * 2,
                "tbl_f32 shape mismatch for L=", L);
    if (d_tile_opt.has_value()) {
        check_cuda_f32_contiguous(d_tile_opt.value(), "d_tile");
        TORCH_CHECK(d_tile_opt.value().device() == X_tile.device() &&
                    d_tile_opt.value().numel() == kT,
                    "d_tile must have 256 elements on X_tile.device()");
    }
    TORCH_CHECK(gain > 0.0f && std::isfinite(gain), "gain must be finite and positive");

    c10::cuda::CUDAGuard guard(X_tile.device());
    auto s0_mse = torch::empty({kU}, torch::TensorOptions().dtype(torch::kFloat32).device(X_tile.device()));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(X_tile.get_device());
    cudaError_t err = npk2::launch_viterbi_exact_all_starts_mse(
        X_tile.data_ptr<float>(),
        tbl_f32.data_ptr<float>(),
        d_tile_opt.has_value() ? d_tile_opt.value().data_ptr<float>() : nullptr,
        s0_mse.data_ptr<float>(),
        k_step, gain, stream);
    TORCH_CHECK(err == cudaSuccess,
                "launch_viterbi_exact_all_starts_mse failed: ", cudaGetErrorString(err));
    return s0_mse;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
py_viterbi_windowed_qad_half2(
    const torch::Tensor& X,
    const torch::Tensor& packed_in,
    const torch::Tensor& tbl_h2x4,
    const torch::Tensor& tbl_f32,
    std::optional<torch::Tensor> d_t_opt,
    std::optional<torch::Tensor> gains_opt,
    float gain_scalar,
    float d_clamp,
    std::optional<torch::Tensor> t_starts_opt,
    std::optional<torch::Tensor> win_lens_opt,
    int t_start_scalar,
    int win_len_scalar,
    int max_win_len,
    float tau,
    int k_step,
    std::optional<torch::Tensor> bp_workspace_opt,
    int max_ctas
) {
    check_k_step(k_step);
    check_cuda_f32_contiguous(X, "X");
    TORCH_CHECK(X.numel() % kT == 0, "X.numel() must be a multiple of 256, got ", X.numel());
    TORCH_CHECK(tau >= 0.0f && std::isfinite(tau), "tau must be finite and >= 0, got ", tau);
    TORCH_CHECK(d_clamp == 0.0f || d_clamp >= 1.0f, "d_clamp must be 0 (off) or >= 1.0, got ", d_clamp);
    TORCH_CHECK(max_win_len >= 0 && max_win_len <= kM,
                "max_win_len must be in [0, 128], got ", max_win_len);

    const int N_tiles = static_cast<int>(X.numel() / kT);
    const int L = 12 + k_step;
    const int64_t n_entries = int64_t{1} << L;
    const int64_t n_quads = n_entries >> 2;
    const int tile_bytes = 16 * k_step;

    TORCH_CHECK(packed_in.is_cuda() && packed_in.is_contiguous() &&
                packed_in.scalar_type() == torch::kUInt8 && packed_in.device() == X.device(),
                "packed_in must be contiguous uint8 CUDA tensor on X.device()");
    TORCH_CHECK(packed_in.dim() == 2 && packed_in.size(0) == N_tiles && packed_in.size(1) == tile_bytes,
                "packed_in must have shape [", N_tiles, ", ", tile_bytes, "]");
    TORCH_CHECK(tbl_h2x4.is_cuda() && tbl_h2x4.is_contiguous() && tbl_h2x4.device() == X.device(),
                "tbl_h2x4 must be contiguous CUDA tensor on X.device()");
    TORCH_CHECK(tbl_h2x4.numel() * tbl_h2x4.element_size() == n_quads * 16,
                "tbl_h2x4 byte size mismatch for L=", L);
    check_cuda_f32_contiguous(tbl_f32, "tbl_f32");
    TORCH_CHECK(tbl_f32.device() == X.device() && tbl_f32.numel() == n_entries * 2,
                "tbl_f32 shape mismatch for L=", L);

    if (t_starts_opt.has_value()) {
        const auto& ts = t_starts_opt.value();
        TORCH_CHECK(ts.is_cuda() && ts.is_contiguous() && ts.scalar_type() == torch::kInt32 &&
                    ts.device() == X.device() && ts.numel() == N_tiles,
                    "t_starts must be contiguous int32 CUDA tensor of length N_tiles");
    }
    if (win_lens_opt.has_value()) {
        const auto& wl = win_lens_opt.value();
        TORCH_CHECK(wl.is_cuda() && wl.is_contiguous() && wl.scalar_type() == torch::kInt32 &&
                    wl.device() == X.device() && wl.numel() == N_tiles,
                    "win_lens must be contiguous int32 CUDA tensor of length N_tiles");
    }

    const int d_per_tile = validate_d_t(d_t_opt, N_tiles, X.device());
    validate_gains(gains_opt, gain_scalar, N_tiles, X.device());

    c10::cuda::CUDAGuard guard(X.device());
    const int grid_ctas = resolve_grid_ctas(N_tiles, max_ctas, X.get_device());
    const int eff_max_win = std::max(1, max_win_len);
    const int64_t required_bp_bytes = static_cast<int64_t>(grid_ctas) * eff_max_win * kU;

    torch::Tensor bp_ws;
    if (bp_workspace_opt.has_value()) {
        bp_ws = bp_workspace_opt.value();
        TORCH_CHECK(bp_ws.is_cuda() && bp_ws.is_contiguous() &&
                    bp_ws.scalar_type() == torch::kUInt8 && bp_ws.device() == X.device(),
                    "bp_workspace must be contiguous uint8 CUDA tensor on X.device()");
        TORCH_CHECK(bp_ws.numel() >= required_bp_bytes,
                    "bp_workspace too small: need ", required_bp_bytes, " bytes, got ", bp_ws.numel());
    } else if (N_tiles > 0) {
        bp_ws = torch::empty({required_bp_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(X.device()));
    }

    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(X.device());

    auto packed_out = torch::empty({N_tiles, tile_bytes}, u8_opts);
    auto q_out = torch::empty({N_tiles, kM, 2}, f32_opts);
    auto mse_out = torch::empty({N_tiles}, f32_opts);
    auto stats_out = torch::empty({N_tiles, 2}, i32_opts);

    if (N_tiles > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(X.get_device());
        cudaError_t err = npk2::launch_viterbi_windowed_qad_half2(
            X.data_ptr<float>(),
            packed_in.data_ptr<uint8_t>(),
            tbl_h2x4.data_ptr(),
            tbl_f32.data_ptr<float>(),
            d_t_opt.has_value() ? d_t_opt.value().data_ptr<float>() : nullptr,
            gains_opt.has_value() ? gains_opt.value().data_ptr<float>() : nullptr,
            t_starts_opt.has_value() ? t_starts_opt.value().data_ptr<int32_t>() : nullptr,
            win_lens_opt.has_value() ? win_lens_opt.value().data_ptr<int32_t>() : nullptr,
            bp_ws.data_ptr<uint8_t>(),
            packed_out.data_ptr<uint8_t>(),
            q_out.data_ptr<float>(),
            mse_out.data_ptr<float>(),
            stats_out.data_ptr<int32_t>(),
            N_tiles, k_step, t_start_scalar, win_len_scalar,
            eff_max_win, tau, gain_scalar, d_clamp, d_per_tile, grid_ctas, stream);
        TORCH_CHECK(err == cudaSuccess,
                    "launch_viterbi_windowed_qad_half2 failed: ", cudaGetErrorString(err));
    }

    return std::make_tuple(packed_out, q_out, mse_out, stats_out);
}

std::tuple<torch::Tensor, torch::Tensor>
py_decode_packed(
    const torch::Tensor& packed,
    const torch::Tensor& tbl_f32,
    std::optional<torch::Tensor> tbl_e4m3_opt,
    std::optional<torch::Tensor> gains_opt,
    float gain_scalar,
    int k_step
) {
    check_k_step(k_step);
    TORCH_CHECK(packed.is_cuda() && packed.is_contiguous() && packed.scalar_type() == torch::kUInt8,
                "packed must be a contiguous uint8 CUDA tensor");
    const int tile_bytes = 16 * k_step;
    TORCH_CHECK(packed.dim() == 2 && packed.size(1) == tile_bytes,
                "packed must have shape [N_tiles, ", tile_bytes, "]");
    const int N_tiles = static_cast<int>(packed.size(0));
    const int L = 12 + k_step;
    const int64_t n_entries = int64_t{1} << L;

    check_cuda_f32_contiguous(tbl_f32, "tbl_f32");
    TORCH_CHECK(tbl_f32.device() == packed.device() && tbl_f32.numel() == n_entries * 2,
                "tbl_f32 shape mismatch for L=", L);
    if (tbl_e4m3_opt.has_value()) {
        const auto& te = tbl_e4m3_opt.value();
        TORCH_CHECK(te.is_cuda() && te.is_contiguous() && te.scalar_type() == torch::kUInt8 &&
                    te.device() == packed.device() && te.numel() == n_entries * 2,
                    "tbl_e4m3 shape/dtype mismatch for L=", L);
    }
    validate_gains(gains_opt, gain_scalar, N_tiles, packed.device());

    c10::cuda::CUDAGuard guard(packed.device());
    auto q_out = torch::empty({N_tiles, kM, 2},
                              torch::TensorOptions().dtype(torch::kFloat32).device(packed.device()));
    torch::Tensor e4m3_out;
    if (tbl_e4m3_opt.has_value()) {
        e4m3_out = torch::empty({N_tiles, kM, 2},
                                torch::TensorOptions().dtype(torch::kUInt8).device(packed.device()));
    } else {
        e4m3_out = torch::empty({0}, torch::TensorOptions().dtype(torch::kUInt8).device(packed.device()));
    }

    if (N_tiles > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(packed.get_device());
        cudaError_t err = npk2::launch_decode_packed(
            packed.data_ptr<uint8_t>(),
            tbl_f32.data_ptr<float>(),
            tbl_e4m3_opt.has_value() ? tbl_e4m3_opt.value().data_ptr<uint8_t>() : nullptr,
            gains_opt.has_value() ? gains_opt.value().data_ptr<float>() : nullptr,
            q_out.data_ptr<float>(),
            tbl_e4m3_opt.has_value() ? e4m3_out.data_ptr<uint8_t>() : nullptr,
            N_tiles, k_step, gain_scalar, stream);
        TORCH_CHECK(err == cudaSuccess,
                    "launch_decode_packed failed: ", cudaGetErrorString(err));
    }

    return std::make_tuple(q_out, e4m3_out);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Procedural-NPK2 (v2-le) half2 CurveTQ circular and windowed Viterbi CUDA kernels";
    m.def("build_codebook_tables", &py_build_codebook_tables,
          "Build procedural-npk2 GPU codeword tables (FP32, FP16, packed half2x4, E4M3)");
    m.def("viterbi_circular_half2", &py_viterbi_circular_half2,
          "Halo-Wrap Interior-Cut exact circular tail-biting CurveTQ half2 Viterbi (v2-le)");
    m.def("viterbi_circular_fp32", &py_viterbi_circular_fp32,
          "Exact FP32 reference Halo-Wrap Interior-Cut circular CurveTQ Viterbi (v2-le)");
    m.def("viterbi_exact_all_starts_mse", &py_viterbi_exact_all_starts_mse,
          "Exact all-4096-start-state circular DP per-start MSE oracle for one tile");
    m.def("viterbi_windowed_qad_half2", &py_viterbi_windowed_qad_half2,
          "Fixed-endpoint circular windowed QAD half2 re-Viterbi with excursion-split FP32 tau hysteresis");
    m.def("decode_packed", &py_decode_packed,
          "Decode v2-le circular bit-ring packed tiles to exact FP32 weights and optional E4M3 bytes");
}
