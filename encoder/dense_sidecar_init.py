"""Dense MXFP8 per-row FP16 `s0_dense` scale initialization and Rank-64 BF16 MoE residual sidecar.

Implements two sub-0.001-bpw TrellisMX v2 architecture extensions:
1. Per-row FP16 `s0_dense[N]` scales on un-rotated dense MXFP8 MLA and shared-expert matrices
   (< 5 MiB total across 40 layers of DeepSeek-V4.1-Flash-1214), removing the UE8M0 power-of-two
   octave floor in the epilogue alpha.
2. Per-layer Rank-64 BF16 MoE Residual Sidecar `delta_y(x) = (x @ V_l) @ U_l^T` with `U_l [H, R]`
   initialized identically to zero and `V_l [H, R]` initialized as an orthonormal SVD/PCA basis from
   layer residual calibration so Step-0 perturbation is strictly 0.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import torch

try:
    from .ds41_1214_loader import dequantize_mxfp8, quantize_mxfp8_reference
except ImportError:  # pragma: no cover - direct script execution fallback
    from ds41_1214_loader import dequantize_mxfp8, quantize_mxfp8_reference  # type: ignore[no-redef]


@dataclass
class DenseScaleResult:
    """Optimized per-row FP16 `s0_dense[N]` scale and matching MXFP8 quantization buffers."""

    s0_dense_fp16: torch.Tensor  # [N] float16
    q_e4m3: torch.Tensor  # [N, K] float8_e4m3fn
    scale_e8m0: torch.Tensor  # [N, K//32] or [N//32, K//32] float8_e8m0fnu
    baseline_mse: float
    optimized_mse: float
    octave_gain_ratio: float  # baseline_mse / max(optimized_mse, 1e-30)


@dataclass
class MoEResidualSidecar:
    """Rank-R BF16 MoE residual sidecar `delta_y(x) = (x @ V_l) @ U_l^T`."""

    u_bf16: torch.Tensor  # [H, R] bfloat16 (all zeros at Step-0)
    v_bf16: torch.Tensor  # [H, R] bfloat16 (orthonormal calibration basis)
    layer_id: int
    rank: int
    hidden_size: int
    init_source: str  # "residual_svd", "input_svd", or "seeded_orthogonal"
    explained_variance_ratio: float

    @property
    def nbytes(self) -> int:
        return int(self.u_bf16.numel() * self.u_bf16.element_size() + self.v_bf16.numel() * self.v_bf16.element_size())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply `U_l (V_l^T x)` in BF16/FP32 accumulation matching PostFFN epilogue."""
        orig_dtype = x.dtype
        proj = torch.matmul(x.to(torch.float32), self.v_bf16.to(device=x.device, dtype=torch.float32))
        out = torch.matmul(proj, self.u_bf16.to(device=x.device, dtype=torch.float32).t())
        return out.to(orig_dtype)

    def shard_tp(self, tp_rank: int, tp_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Partition the rank dimension cleanly across TP ranks so AllReduce sums `U_r (V_r^T x)`."""
        if tp_size < 1 or not (0 <= tp_rank < tp_size):
            raise ValueError(f"Invalid TP rank {tp_rank} for tp_size={tp_size}")
        if self.rank % tp_size != 0:
            raise ValueError(f"Sidecar rank {self.rank} not divisible by tp_size={tp_size}")
        r_local = self.rank // tp_size
        lo = tp_rank * r_local
        hi = lo + r_local
        return self.u_bf16[:, lo:hi].contiguous(), self.v_bf16[:, lo:hi].contiguous()


def _weighted_row_mse(err: torch.Tensor, h_diag: torch.Tensor | None) -> torch.Tensor:
    if h_diag is None:
        return err.square().mean(dim=1)
    w = h_diag.to(device=err.device, dtype=torch.float32)
    return (err.square() * w.unsqueeze(0)).sum(dim=1) / w.sum().clamp_min(1e-12)


@torch.no_grad()
def compute_optimal_s0_dense(
    weight_f32: torch.Tensor,
    *,
    h_diag: torch.Tensor | None = None,
    mxfp8_mode: Literal["1x32", "32x32"] = "1x32",
    n_grid: int = 32,
    ridge: float = 1e-12,
    preserve_exact_identity: bool = True,
) -> DenseScaleResult:
    """Compute optimal per-row FP16 `s0_dense[N]` scales for an un-rotated dense MXFP8 matrix.

    Represents `W_hat[n, k] = s0_dense[n] * Q_mxfp8(W[n, k] / s0_dense[n])`, where `s0_dense[n]`
    removes the UE8M0 power-of-two octave floor by aligning each row's dominant block maxima to the
    E4M3 full-scale ceiling (448.0), followed by a closed-form Hessian-weighted scale projection.

    For `mxfp8_mode="1x32"`, `s0_dense[n]` is searched across a full power-of-two octave `[0.5, 1.0]`
    (keeping `s0_dense` well inside FP16's full-precision mantissa band with zero exponent underflow).
    For `mxfp8_mode="32x32"`, per-row RMS normalization is first factored out into `s0_dense[n]` to
    eliminate cross-row dynamic range collapse inside 32-row UE8M0 tiles before the octave search.
    """
    if weight_f32.ndim != 2:
        raise ValueError(f"Expected 2D dense weight, got {tuple(weight_f32.shape)}")
    n, k = weight_f32.shape
    block_shape = (1, 32) if mxfp8_mode == "1x32" else (32, 32)
    if k % 32 != 0:
        raise ValueError(f"K={k} must be divisible by 32")
    if mxfp8_mode == "32x32" and n % 32 != 0:
        raise ValueError(f"N={n} must be divisible by 32 for 32x32 mode")

    w = weight_f32.to(torch.float32)
    device = w.device
    hw = h_diag.to(device=device, dtype=torch.float32) if h_diag is not None else None

    # Baseline with unit s0_dense = 1.0.
    q_base, s_base, deq_base = quantize_mxfp8_reference(w, block_shape=block_shape)
    best_mse = _weighted_row_mse(w - deq_base, hw)  # [N]
    baseline_mse = float(best_mse.mean().item())
    best_s0 = torch.ones((n,), dtype=torch.float32, device=device)

    if preserve_exact_identity and baseline_mse == 0.0:
        return DenseScaleResult(
            s0_dense_fp16=best_s0.to(torch.float16),
            q_e4m3=q_base,
            scale_e8m0=s_base,
            baseline_mse=0.0,
            optimized_mse=0.0,
            octave_gain_ratio=1.0,
        )

    # For 32x32 mode, factor out relative per-row scale inside each 32-row tile so quiet rows
    # are not starved by a single large row sharing the same [32, 32] UE8M0 exponent block.
    if mxfp8_mode == "32x32":
        row_amax = w.abs().amax(dim=1)  # [N]
        tile_amax = row_amax.reshape(n // 32, 32).amax(dim=1, keepdim=True).expand(n // 32, 32).reshape(n)
        rel_row = torch.where(tile_amax > 0.0, (row_amax / tile_amax.clamp_min(1e-30)).clamp(min=2.0**-10, max=1.0), torch.ones_like(row_amax))
        base_factor = rel_row
    else:
        base_factor = torch.ones((n,), dtype=torch.float32, device=device)

    # Candidate grid across one power-of-two octave [0.5, 1.0] in log2 space, plus row-amax alignment.
    log_steps = torch.linspace(-1.0, 0.0, steps=max(2, int(n_grid)), device=device, dtype=torch.float32)
    octave_grid = torch.pow(2.0, log_steps)  # [G]

    # Exact row-amax octave alignment candidate: shifts the row's largest block right to E4M3_MAX=448.
    row_max = w.abs().amax(dim=1).clamp_min(1e-30)
    exact_mantissa = row_max / torch.pow(2.0, torch.ceil(torch.log2(row_max / 448.0))) / 448.0  # in (0.5, 1.0]

    candidates: list[torch.Tensor] = [base_factor * exact_mantissa]
    for c in octave_grid:
        candidates.append(base_factor * c)

    for cand_s0 in candidates:
        cand_fp16 = cand_s0.clamp(min=2.0**-10, max=2.0**10).to(torch.float16)
        cand_f32 = cand_fp16.to(torch.float32)
        w_scaled = w / cand_f32.unsqueeze(1)
        _, _, q_deq = quantize_mxfp8_reference(w_scaled, block_shape=block_shape)

        # Closed-form Hessian-weighted projection of continuous row scale s0_n* = (q^T H w) / (q^T H q + ridge).
        if hw is not None:
            num = (q_deq * w * hw.unsqueeze(0)).sum(dim=1)
            den = (q_deq.square() * hw.unsqueeze(0)).sum(dim=1) + ridge
        else:
            num = (q_deq * w).sum(dim=1)
            den = q_deq.square().sum(dim=1) + ridge
        proj_s0 = torch.where(den > ridge * 10.0, num / den, cand_f32)
        proj_fp16 = proj_s0.clamp(min=2.0**-10, max=2.0**10).to(torch.float16)
        proj_f32 = proj_fp16.to(torch.float32)

        # Evaluate both direct and projected FP16 scales with the exact quantized grid `q_deq`.
        for trial_f32 in (cand_f32, proj_f32):
            rec = q_deq * trial_f32.unsqueeze(1)
            mse = _weighted_row_mse(w - rec, hw)
            improved = mse < best_mse
            best_mse = torch.where(improved, mse, best_mse)
            best_s0 = torch.where(improved, trial_f32, best_s0)

    # Final bit-exact materialization with the winning FP16 `s0_dense`.
    s0_fp16 = best_s0.to(torch.float16)
    s0_f32 = s0_fp16.to(torch.float32)
    q_final, scale_final, deq_unscaled = quantize_mxfp8_reference(w / s0_f32.unsqueeze(1), block_shape=block_shape)

    # Verify monotonicity row-by-row after final re-quantization (relevant in 32x32 mode where rows couple).
    final_rec = deq_unscaled * s0_f32.unsqueeze(1)
    final_row_mse = _weighted_row_mse(w - final_rec, hw)
    final_mse = float(final_row_mse.mean().item())
    if final_mse > baseline_mse:
        s0_fp16 = torch.ones((n,), dtype=torch.float16, device=device)
        q_final, scale_final = q_base, s_base
        final_mse = baseline_mse

    gain = baseline_mse / max(final_mse, 1e-30) if baseline_mse > 0.0 else 1.0
    return DenseScaleResult(
        s0_dense_fp16=s0_fp16.contiguous(),
        q_e4m3=q_final.contiguous(),
        scale_e8m0=scale_final.contiguous(),
        baseline_mse=baseline_mse,
        optimized_mse=final_mse,
        octave_gain_ratio=float(gain),
    )


@torch.no_grad()
def compute_layer_dense_scales(
    dense_weights: Mapping[str, torch.Tensor],
    *,
    hessian_diags: Mapping[str, torch.Tensor] | None = None,
    mxfp8_mode: Literal["1x32", "32x32"] = "1x32",
    n_grid: int = 32,
) -> dict[str, DenseScaleResult]:
    """Compute optimal per-row FP16 `s0_dense[N]` for all dense MLA and shared-expert matrices in a layer."""
    results: dict[str, DenseScaleResult] = {}
    for name, w in dense_weights.items():
        h_diag = hessian_diags.get(name) if hessian_diags is not None else None
        results[name] = compute_optimal_s0_dense(
            w,
            h_diag=h_diag,
            mxfp8_mode=mxfp8_mode,
            n_grid=n_grid,
        )
    return results


@torch.no_grad()
def init_moe_residual_sidecar(
    hidden_size: int,
    *,
    layer_id: int,
    rank: int = 64,
    calib_inputs: torch.Tensor | None = None,
    calib_residuals: torch.Tensor | None = None,
    input_cov: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    seed: int | None = None,
) -> MoEResidualSidecar:
    """Initialize per-layer Rank-R BF16 MoE residual sidecar (`U_l = 0`, orthonormal SVD `V_l`).

    Because `U_l` is strictly zero at initialization, `(x @ V_l) @ U_l^T == 0.0` identically across
    all inputs, guaranteeing exact 0.0 Step-0 perturbation while giving QAD a pre-aligned orthonormal
    subspace `V_l` spanning the dominant directions of the MoE quantization residual operator.
    """
    if rank <= 0 or rank > hidden_size:
        raise ValueError(f"Invalid sidecar rank={rank} for hidden_size={hidden_size}")
    dev = torch.device(device)
    u_bf16 = torch.zeros((hidden_size, rank), dtype=torch.bfloat16, device=dev)

    explained = 0.0
    if calib_inputs is not None and calib_residuals is not None:
        x = calib_inputs.to(device=dev, dtype=torch.float32).reshape(-1, hidden_size)
        r = calib_residuals.to(device=dev, dtype=torch.float32).reshape(-1, hidden_size)
        if x.shape[0] != r.shape[0]:
            raise ValueError(f"Mismatched calibration rows: inputs {x.shape[0]} vs residuals {r.shape[0]}")
        # Exact ridge-whitened reduced-rank regression operator B = (X^T X + reg I)^{-1} (X^T R),
        # so R ≈ X @ B. The top-R left singular vectors of B (eigenvectors of B @ B^T) recover the
        # true input subspace of the MoE residual operator without finite-sample X^T X anisotropy bias.
        m = max(1, x.shape[0])
        xtx = (x.t() @ x) / float(m)
        xtr = (x.t() @ r) / float(m)
        diag_mean = float(xtx.diagonal().mean().clamp_min(1e-12).item())
        reg = torch.eye(hidden_size, device=dev, dtype=torch.float32) * (1e-3 * diag_mean)
        b_op = torch.linalg.solve(xtx + reg, xtr)  # [H, H]
        gram = b_op @ b_op.t()
        gram = 0.5 * (gram + gram.t())
        eigvals, eigvecs = torch.linalg.eigh(gram)
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[order].clamp_min(0.0)
        v_f32 = eigvecs[:, order[:rank]]
        total_var = float(eigvals.sum().item())
        explained = float(eigvals[:rank].sum().item() / total_var) if total_var > 0.0 else 0.0
        init_source = "residual_svd"
    elif input_cov is not None:
        cov = input_cov.to(device=dev, dtype=torch.float32)
        if cov.shape != (hidden_size, hidden_size):
            raise ValueError(f"Expected input_cov shape {(hidden_size, hidden_size)}, got {tuple(cov.shape)}")
        sym = 0.5 * (cov + cov.t())
        eigvals, eigvecs = torch.linalg.eigh(sym)
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[order].clamp_min(0.0)
        v_f32 = eigvecs[:, order[:rank]]
        total_var = float(eigvals.sum().item())
        explained = float(eigvals[:rank].sum().item() / total_var) if total_var > 0.0 else 0.0
        init_source = "input_svd"
    elif calib_inputs is not None:
        x = calib_inputs.to(device=dev, dtype=torch.float32).reshape(-1, hidden_size)
        cov = (x.t() @ x) / float(max(1, x.shape[0]))
        eigvals, eigvecs = torch.linalg.eigh(cov)
        order = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[order].clamp_min(0.0)
        v_f32 = eigvecs[:, order[:rank]]
        total_var = float(eigvals.sum().item())
        explained = float(eigvals[:rank].sum().item() / total_var) if total_var > 0.0 else 0.0
        init_source = "input_svd"
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed if seed is not None else 0x51DC0000 + layer_id * 131))
        rand = torch.randn((hidden_size, rank), generator=gen, dtype=torch.float32).to(dev)
        v_f32, _ = torch.linalg.qr(rand, mode="reduced")
        init_source = "seeded_orthogonal"

    # Re-orthonormalize via reduced QR and canonicalize column signs for cross-run determinism.
    v_orth, _ = torch.linalg.qr(v_f32, mode="reduced")
    max_idx = v_orth.abs().argmax(dim=0)
    col_signs = torch.where(v_orth[max_idx, torch.arange(rank, device=dev)] < 0.0, -1.0, 1.0)
    v_orth = v_orth * col_signs.unsqueeze(0)
    v_bf16 = v_orth.to(torch.bfloat16).contiguous()

    return MoEResidualSidecar(
        u_bf16=u_bf16,
        v_bf16=v_bf16,
        layer_id=int(layer_id),
        rank=int(rank),
        hidden_size=int(hidden_size),
        init_source=init_source,
        explained_variance_ratio=explained,
    )


@torch.no_grad()
def fit_moe_residual_sidecar_ridge(
    sidecar: MoEResidualSidecar,
    calib_inputs: torch.Tensor,
    calib_residuals: torch.Tensor,
    *,
    ridge: float = 1e-4,
) -> tuple[torch.Tensor, float, float]:
    """Solve closed-form ridge-optimal `U_l` for fixed `V_l` (diagnostic or warm-start).

    Returns `(u_opt_bf16, mse_before, mse_after)` without mutating the Step-0 zero `sidecar`.
    """
    dev = sidecar.v_bf16.device
    x = calib_inputs.to(device=dev, dtype=torch.float32).reshape(-1, sidecar.hidden_size)
    r = calib_residuals.to(device=dev, dtype=torch.float32).reshape(-1, sidecar.hidden_size)
    v = sidecar.v_bf16.to(torch.float32)

    z = x @ v  # [M, R]
    ztz = z.t() @ z
    diag_mean = float(ztz.diagonal().mean().clamp_min(1e-12).item())
    reg = torch.eye(sidecar.rank, device=dev, dtype=torch.float32) * (ridge * diag_mean)
    # Solve (Z^T Z + reg) U^T = Z^T R  =>  U = (solve)^T  [H, R]
    u_t = torch.linalg.solve(ztz + reg, z.t() @ r)  # [R, H]
    u_bf16 = u_t.t().to(torch.bfloat16).contiguous()

    mse_before = float(r.square().mean().item())
    pred = (x @ v) @ u_bf16.to(torch.float32).t()
    mse_after = float((r - pred).square().mean().item())
    return u_bf16, mse_before, mse_after


def compute_ds41_dense_and_sidecar_byte_ledger(
    *,
    num_layers: int = 40,
    hidden_size: int = 5120,
    moe_inter: int = 2304,
    q_lora_rank: int = 1280,
    n_heads: int = 64,
    head_dim: int = 512,
    o_groups: int = 8,
    o_lora_rank: int = 1024,
    sidecar_rank: int = 64,
    tp_size: int = 2,
) -> dict[str, int | float]:
    """Exact integer byte ledger for `s0_dense` and Rank-64 BF16 sidecar on DeepSeek-V4.1-Flash-1214."""
    dense_rows_per_layer = (
        q_lora_rank  # attn.wq_a
        + (n_heads * head_dim)  # attn.wq_b
        + head_dim  # attn.wkv
        + (o_groups * o_lora_rank)  # attn.wo_a
        + hidden_size  # attn.wo_b
        + moe_inter  # shared_experts.w1
        + moe_inter  # shared_experts.w3
        + hidden_size  # shared_experts.w2
    )
    s0_dense_bytes_per_layer = dense_rows_per_layer * 2  # FP16
    s0_dense_total_bytes = s0_dense_bytes_per_layer * num_layers

    sidecar_bytes_per_layer = 2 * hidden_size * sidecar_rank * 2  # U_l + V_l in BF16
    sidecar_total_bytes = sidecar_bytes_per_layer * num_layers
    sidecar_bytes_per_gpu = sidecar_total_bytes // tp_size

    return {
        "dense_rows_per_layer": dense_rows_per_layer,
        "s0_dense_bytes_per_layer": s0_dense_bytes_per_layer,
        "s0_dense_total_bytes": s0_dense_total_bytes,
        "s0_dense_total_mib": round(s0_dense_total_bytes / float(1 << 20), 4),
        "sidecar_bytes_per_layer": sidecar_bytes_per_layer,
        "sidecar_total_bytes": sidecar_total_bytes,
        "sidecar_bytes_per_gpu_tp": sidecar_bytes_per_gpu,
        "sidecar_mib_per_gpu_tp": round(sidecar_bytes_per_gpu / float(1 << 20), 4),
    }


def apply_dense_s0_dequant(
    q_e4m3: torch.Tensor,
    scale_e8m0: torch.Tensor,
    s0_dense_fp16: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct dense matrix `s0_dense[:, None] * dequant_mxfp8(q_e4m3, scale_e8m0)`."""
    base = dequantize_mxfp8(q_e4m3, scale_e8m0, out_dtype=torch.float32)
    out = base * s0_dense_fp16.to(device=base.device, dtype=torch.float32).unsqueeze(1)
    return out.to(out_dtype) if out_dtype != torch.float32 else out
