"""Coupled Hadamard transforms, ESS-gated KL-LDLQ Hessian capture, and block LDL.

Implements three components of the TrellisMX v2 (procedural NPK 2.0) PTQ stack:
1. Coupled H512 (hidden dimension) and H128/H64 (intermediate dimension) fast
   Walsh-Hadamard transforms with deterministic Rademacher sign vectors,
   preserving exact non-commutativity with per-row scales.
2. ESS-gated, gradient-clipped KL-LDLQ Hessian construction using either an
   RTN-quantized student or rollout completion Fisher scores (rejecting clean
   teacher self-KL where dKL/dy is identically zero), with automatic damping
   widening/fallback when ESS < 5 * in_dim and cross-seed correlation checks.
3. Regularized scalar and block LDL^T factorization returning unit
   lower-triangular feedback factors L / L_block and exact positive diagonal
   curvature weights D for CurveTQ Viterbi branch-metric weighting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal

import torch
import torch.nn.functional as F

ImportanceSource = Literal["rtn_student", "rollout_fisher"]


@dataclass(frozen=True)
class ClippedWeightsResult:
    """Importance weights after iterative fixed-point ESS-gated clipping."""

    weights: torch.Tensor
    raw_weights: torch.Tensor
    raw_ess: float
    clipped_ess: float
    raw_ess_ratio: float
    clipped_ess_ratio: float
    clip_cap: float
    post_clip_mean: float
    max_to_post_mean_ratio: float
    clipped_fraction: float
    iterations: int


@dataclass(frozen=True)
class CrossSeedCheckResult:
    """Cross-seed importance/Hessian agreement diagnostic."""

    pearson_rho: float
    spearman_rho: float
    threshold: float
    passed: bool


@dataclass(frozen=True)
class HessianCaptureResult:
    """Captured Hessian matrix with ESS gating and 3-rung fallback ladder diagnostics."""

    hessian: torch.Tensor
    weights_used: torch.Tensor
    raw_ess: float
    clipped_ess: float
    ess_threshold: float
    damp_rel_used: float
    fallback_triggered: bool
    fallback_mode: str
    fallback_rung: int
    blend_alpha: float
    pool_shrink_alpha: float
    in_dim: int
    num_tokens: int


@dataclass(frozen=True)
class LDLFactorization:
    """Regularized LDL^T factorization with exact diagonal curvature D."""

    L: torch.Tensor
    D: torch.Tensor
    L_block: torch.Tensor
    D_block_diag: torch.Tensor
    block_size: int
    damp_applied: float
    reconstruction_rel_err: float


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fast_walsh_hadamard(
    values: torch.Tensor,
    *,
    block_size: int,
    dim: int = -1,
) -> torch.Tensor:
    """Apply normalized Sylvester block Walsh-Hadamard transform (H @ H = I).

    Args:
        values: Input tensor whose ``dim`` size is a multiple of ``block_size``.
        block_size: Power-of-two transform block width (e.g. 512, 128, or 64).
        dim: Axis along which to apply the block transform.

    Returns:
        Float32 tensor of identical shape after exact orthogonal block WHT.
    """
    if not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a positive power of two, got {block_size}")
    axis = dim % values.ndim
    width_total = values.shape[axis]
    if width_total % block_size != 0:
        raise ValueError(
            f"dimension {axis} has size {width_total}, which is not divisible by block_size={block_size}"
        )

    out = values.to(torch.float32).movedim(axis, -1).contiguous()
    orig_shape = out.shape
    out = out.reshape(*orig_shape[:-1], width_total // block_size, block_size)

    stride = 1
    while stride < block_size:
        paired = out.reshape(*out.shape[:-1], -1, 2, stride)
        left = paired[..., 0, :]
        right = paired[..., 1, :]
        out = torch.stack((left + right, left - right), dim=-2).reshape(*out.shape)
        stride *= 2

    scale = block_size ** -0.5
    return (out * scale).reshape(orig_shape).movedim(-1, axis).contiguous()


def rademacher_signs(
    length: int,
    *,
    seed: int = 0x20261223,
    salt: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate deterministic {-1, +1} Rademacher signs portable across CPU/GPU."""
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    mixed = ((int(seed) * 0x6A09E667F3BCC909) ^ (int(salt) * 0xBB67AE8584CAA73B)) & ((1 << 63) - 1)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(mixed)
    bits = torch.randint(0, 2, (length,), generator=gen, dtype=torch.int8)
    signs = bits.mul(2).sub(1).to(dtype=dtype)
    return signs.to(device=device).contiguous()


def select_intermediate_hadamard_block(
    local_intermediate_size: int,
    *,
    preferred_block: int = 128,
) -> int:
    """Select intermediate Hadamard block size respecting TP divisibility.

    H128 is permitted only when ``local_intermediate_size % 128 == 0`` (e.g.,
    TP=1 with 2304 or TP=2 with 1152). For TP=4 (576 = 9 * 64), falls back to
    H64. Raises if ``preferred_block`` is explicitly incompatible and cannot
    fall back to 64.
    """
    if local_intermediate_size <= 0:
        raise ValueError(f"local_intermediate_size must be positive, got {local_intermediate_size}")
    if preferred_block == 128 and local_intermediate_size % 128 == 0:
        return 128
    if preferred_block == 64 and local_intermediate_size % 64 == 0:
        return 64
    if preferred_block == 128 and local_intermediate_size % 64 == 0:
        return 64
    if _is_power_of_two(preferred_block) and local_intermediate_size % preferred_block == 0:
        return preferred_block
    raise ValueError(
        f"local_intermediate_size={local_intermediate_size} is incompatible with "
        f"preferred_block={preferred_block} (not divisible by 128 or 64)"
    )


@dataclass(frozen=True)
class CoupledHadamardConfig:
    """Algebraic specification for coupled H512/H128(H64) expert transforms.

    Algebraic conventions (strictly preserving non-commutativity of Hadamard
    operators and per-row diagonal scales):
    - FC1 input transform: ``x_rot = H_h(x * suh)``, so ``W1_rot = H_h(W1 / suh, dim=1)``.
      Per-row epilogue scale ``s0_gate`` / ``s0_up`` acts in the unrotated
      intermediate row basis: ``W1_hat = diag(s0) @ Q1 @ H_h @ diag(suh)``.
    - FC2 input transform: ``a_rot = H_i(a * down_in_signs)`` where ``H_i`` is
      H128 when ``local_I % 128 == 0`` or H64 when ``local_I % 64 == 0``.
    - FC2 output transform (shared across experts in PostFFN):
      ``y = H_h(y_rot) * down_svh``, so the rotated target weight is
      ``W2_rot = H_i(H_h(W2 / down_svh[:, None], dim=0) / down_in_signs[None, :], dim=1)``.
      Per-row FC2 epilogue scale ``s0_down`` acts BEFORE PostFFN, so the exact
      reconstructed logical weight is:
      ``W2_hat = diag(down_svh) @ H_h @ diag(s0_down) @ Q2 @ H_i @ diag(down_in_signs)``.
      ``diag(s0_down)`` is never commuted across ``H_h``.
    """

    hidden_block: int = 512
    inter_block: int = 128
    strict_inter_block: bool = True

    def validate_shapes(self, hidden_size: int, local_intermediate_size: int) -> None:
        if not _is_power_of_two(self.hidden_block) or hidden_size % self.hidden_block != 0:
            raise ValueError(
                f"hidden_size={hidden_size} must be divisible by power-of-two hidden_block={self.hidden_block}"
            )
        if not _is_power_of_two(self.inter_block):
            raise ValueError(f"inter_block must be a power of two, got {self.inter_block}")
        if local_intermediate_size % self.inter_block != 0:
            raise ValueError(
                f"local_intermediate_size={local_intermediate_size} is not divisible by "
                f"inter_block={self.inter_block}; guard H128 to K % 128 == 0 or use H64"
            )


def rotate_fc1_input(x: torch.Tensor, suh: torch.Tensor, *, hidden_block: int = 512) -> torch.Tensor:
    """Apply PreFFN input rotation ``x_rot = H512(x * suh)`` along the last axis."""
    suh_f = suh.to(device=x.device, dtype=torch.float32)
    return fast_walsh_hadamard(x.to(torch.float32) * suh_f, block_size=hidden_block, dim=-1)


def rotate_fc1_weight(w: torch.Tensor, suh: torch.Tensor, *, hidden_block: int = 512) -> torch.Tensor:
    """Transform logical FC1 weight ``[I, H]`` into rotated basis ``H512(W / suh, dim=1)``."""
    suh_f = suh.to(device=w.device, dtype=torch.float32)
    if torch.any(suh_f == 0):
        raise ValueError("suh must be strictly nonzero")
    return fast_walsh_hadamard(w.to(torch.float32) / suh_f[None, :], block_size=hidden_block, dim=1)


def invert_fc1_weight(
    w_rot: torch.Tensor,
    suh: torch.Tensor,
    *,
    s0_row: torch.Tensor | None = None,
    hidden_block: int = 512,
) -> torch.Tensor:
    """Map rotated FC1 weight ``[I, H]`` (with optional per-row epilogue ``s0_row``) to logical space."""
    mat = w_rot.to(torch.float32)
    if s0_row is not None:
        mat = mat * s0_row.to(device=mat.device, dtype=torch.float32)[:, None]
    suh_f = suh.to(device=mat.device, dtype=torch.float32)
    return fast_walsh_hadamard(mat, block_size=hidden_block, dim=1) * suh_f[None, :]


def rotate_fc2_input(
    a: torch.Tensor,
    down_in_signs: torch.Tensor,
    *,
    inter_block: int = 128,
) -> torch.Tensor:
    """Apply intermediate rotation ``a_rot = H128(a * down_in_signs)`` along the last axis."""
    signs_f = down_in_signs.to(device=a.device, dtype=torch.float32)
    return fast_walsh_hadamard(a.to(torch.float32) * signs_f, block_size=inter_block, dim=-1)


def rotate_fc2_weight(
    w_down: torch.Tensor,
    *,
    down_svh: torch.Tensor,
    down_in_signs: torch.Tensor,
    hidden_block: int = 512,
    inter_block: int = 128,
) -> torch.Tensor:
    """Transform logical FC2 weight ``[H, I]`` into coupled H512/H128 rotated basis.

    Applies row transform ``H512(W / down_svh[:, None], dim=0)`` and column
    transform ``H_inter(... / down_in_signs[None, :], dim=1)``.
    """
    svh_f = down_svh.to(device=w_down.device, dtype=torch.float32)
    in_f = down_in_signs.to(device=w_down.device, dtype=torch.float32)
    if torch.any(svh_f == 0) or torch.any(in_f == 0):
        raise ValueError("down_svh and down_in_signs must be strictly nonzero")
    row_rot = fast_walsh_hadamard(w_down.to(torch.float32) / svh_f[:, None], block_size=hidden_block, dim=0)
    return fast_walsh_hadamard(row_rot / in_f[None, :], block_size=inter_block, dim=1)


def invert_fc2_weight(
    w_down_rot: torch.Tensor,
    *,
    down_svh: torch.Tensor,
    down_in_signs: torch.Tensor,
    s0_row: torch.Tensor | None = None,
    hidden_block: int = 512,
    inter_block: int = 128,
) -> torch.Tensor:
    """Invert rotated FC2 weight ``[H, I]`` to logical space without commuting ``s0_row`` past ``H512``.

    Computes ``diag(down_svh) @ H512 @ (diag(s0_row) @ W_rot) @ H_inter @ diag(down_in_signs)``.
    """
    mat = w_down_rot.to(torch.float32)
    if s0_row is not None:
        # s0_row acts in the FC2 epilogue BEFORE PostFFN's H512 and down_svh.
        mat = mat * s0_row.to(device=mat.device, dtype=torch.float32)[:, None]
    svh_f = down_svh.to(device=mat.device, dtype=torch.float32)
    in_f = down_in_signs.to(device=mat.device, dtype=torch.float32)
    col_inv = fast_walsh_hadamard(mat, block_size=inter_block, dim=1) * in_f[None, :]
    return fast_walsh_hadamard(col_inv, block_size=hidden_block, dim=0) * svh_f[:, None]


def rotate_hessian(
    H: torch.Tensor,
    signs: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor:
    """Transform input Hessian ``H = E[x x^T]`` into ``Q H Q^T`` for ``Q = H_b @ diag(signs)``."""
    H_f = H.to(torch.float64)
    s_f = signs.to(device=H.device, dtype=torch.float64)
    scaled = H_f * s_f[:, None] * s_f[None, :]
    # Apply block WHT in float64 for Hessian precision via float32/float64 butterfly.
    out = _fast_walsh_hadamard_f64(scaled, block_size=block_size, dim=0)
    out = _fast_walsh_hadamard_f64(out, block_size=block_size, dim=1)
    return 0.5 * (out + out.T)


def _fast_walsh_hadamard_f64(values: torch.Tensor, *, block_size: int, dim: int = -1) -> torch.Tensor:
    if not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a positive power of two, got {block_size}")
    axis = dim % values.ndim
    width_total = values.shape[axis]
    if width_total % block_size != 0:
        raise ValueError(f"axis size {width_total} not divisible by block_size={block_size}")
    out = values.to(torch.float64).movedim(axis, -1).contiguous()
    orig_shape = out.shape
    out = out.reshape(*orig_shape[:-1], width_total // block_size, block_size)
    stride = 1
    while stride < block_size:
        paired = out.reshape(*out.shape[:-1], -1, 2, stride)
        left = paired[..., 0, :]
        right = paired[..., 1, :]
        out = torch.stack((left + right, left - right), dim=-2).reshape(*out.shape)
        stride *= 2
    return (out * (block_size ** -0.5)).reshape(orig_shape).movedim(-1, axis).contiguous()


def verify_hadamard_scale_non_commutativity(
    w_down_rot: torch.Tensor,
    s0_row: torch.Tensor,
    down_svh: torch.Tensor,
    down_in_signs: torch.Tensor,
    *,
    hidden_block: int = 512,
    inter_block: int = 128,
) -> float:
    """Measure the exact Frobenius discrepancy between correct ordering and invalid commuting.

    Returns ``||W_correct - W_commuted||_F / (||W_correct||_F + 1e-12)``.
    For non-constant ``s0_row`` within a Hadamard block, this discrepancy is strictly > 0.
    """
    w_correct = invert_fc2_weight(
        w_down_rot,
        down_svh=down_svh,
        down_in_signs=down_in_signs,
        s0_row=s0_row,
        hidden_block=hidden_block,
        inter_block=inter_block,
    )
    # Invalid ordering: commuting s0_row outside H512.
    w_unscaled = invert_fc2_weight(
        w_down_rot,
        down_svh=down_svh,
        down_in_signs=down_in_signs,
        s0_row=None,
        hidden_block=hidden_block,
        inter_block=inter_block,
    )
    w_commuted = w_unscaled * s0_row.to(device=w_unscaled.device, dtype=torch.float32)[:, None]
    diff = torch.linalg.norm(w_correct - w_commuted).item()
    base = torch.linalg.norm(w_correct).item()
    return float(diff / (base + 1e-12))


def rtn_quantize_tensor(w: torch.Tensor, *, bits: int = 3, group_size: int = 32) -> torch.Tensor:
    """Symmetric per-group round-to-nearest fake quantization for student gradient probing."""
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    orig_shape = w.shape
    flat = w.to(torch.float32).reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad:
        flat = F.pad(flat, (0, pad))
    groups = flat.reshape(-1, group_size)
    qmax = float((1 << (bits - 1)) - 1)
    amax = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / qmax
    q = torch.round(groups / scale).clamp(-qmax, qmax) * scale
    out = q.reshape(-1)
    if pad:
        out = out[: math.prod(orig_shape)]
    return out.reshape(orig_shape)


def compute_kl_importance_weights(
    *,
    source_mode: str,
    grad_y: torch.Tensor | None = None,
    teacher_logits: torch.Tensor | None = None,
    student_logits: torch.Tensor | None = None,
    completion_ids: torch.Tensor | None = None,
    layer_output: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute per-token KL-LDLQ importance weights ``g_{l,t} >= 0``.

    Rejects clean-teacher self-KL (``source_mode == 'clean_teacher'`` or
    identical ``student_logits == teacher_logits``), where ``dKL(p_T || p_T)/dy``
    is identically zero.

    Supported modes:
    - ``"rtn_student"``: Uses either precomputed ``grad_y`` from backpropagating
      ``KL(p_teacher || p_student_rtn)`` to layer output ``y_{l,t}``, or
      computes ``dKL(p_T || p_S_rtn)/dy`` directly via autograd when
      ``layer_output``, ``teacher_logits``, and ``student_logits`` are provided,
      or uses logit-space score norm ``||p_S_rtn - p_T||_2^2`` when only
      ``teacher_logits`` and ``student_logits`` are provided.
    - ``"rollout_fisher"``: Uses either precomputed completion-NLL ``grad_y``,
      or computes exact empirical Fisher weight ``||d(-log p_T(y_t|x))/dy||_2^2``
      from ``teacher_logits`` and ``completion_ids`` (nonzero on rollout
      completions even under the clean teacher model).
    """
    if source_mode == "clean_teacher":
        raise ValueError(
            "clean_teacher KL-LDLQ is invalid: dKL(p_T || p_T)/dy == 0 identically; "
            "use source_mode='rtn_student' or source_mode='rollout_fisher'"
        )
    if source_mode not in ("rtn_student", "rollout_fisher"):
        raise ValueError(f"unsupported source_mode={source_mode!r}; expected 'rtn_student' or 'rollout_fisher'")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    if source_mode == "rtn_student":
        if teacher_logits is not None and student_logits is not None:
            if teacher_logits.shape != student_logits.shape:
                raise ValueError(
                    f"teacher_logits shape {tuple(teacher_logits.shape)} != "
                    f"student_logits shape {tuple(student_logits.shape)}"
                )
            if torch.allclose(
                teacher_logits.detach().float(),
                student_logits.detach().float(),
                atol=1e-7,
                rtol=1e-7,
            ):
                raise ValueError(
                    "student_logits are identical to teacher_logits (clean teacher detected, dKL/dy == 0); "
                    "pass logits from an RTN-quantized student"
                )
        if grad_y is not None:
            g = grad_y.detach().to(torch.float64).square().sum(dim=-1)
            if float(g.sum().item()) <= 1e-24:
                raise ValueError("grad_y is identically zero; verify RTN student perturbation is active")
            return g.to(torch.float32)

        if teacher_logits is None or student_logits is None:
            raise ValueError("rtn_student mode requires either grad_y or both teacher_logits and student_logits")

        t_probs = F.softmax(teacher_logits.detach().float() / temperature, dim=-1)
        if layer_output is not None and layer_output.requires_grad and student_logits.requires_grad:
            s_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
            kl_sum = (t_probs * (torch.log(t_probs.clamp_min(1e-30)) - s_log_probs)).sum()
            (dy,) = torch.autograd.grad(kl_sum, layer_output, retain_graph=False, create_graph=False)
            g = dy.detach().to(torch.float64).square().sum(dim=-1)
        else:
            # Exact logit-space gradient of KL(p_T || p_S) w.r.t. student logits z_S: (p_S - p_T) / T
            s_probs = F.softmax(student_logits.detach().float() / temperature, dim=-1)
            g = ((s_probs - t_probs) / temperature).to(torch.float64).square().sum(dim=-1)

        if float(g.sum().item()) <= 1e-24:
            raise ValueError("computed RTN student importance weights are zero")
        return g.to(torch.float32)

    # rollout_fisher mode
    if grad_y is not None:
        g = grad_y.detach().to(torch.float64).square().sum(dim=-1)
        if float(g.sum().item()) <= 1e-24:
            raise ValueError("rollout_fisher grad_y is identically zero")
        return g.to(torch.float32)

    if teacher_logits is None or completion_ids is None:
        raise ValueError("rollout_fisher mode requires grad_y or both teacher_logits and completion_ids")
    if teacher_logits.ndim != 2:
        raise ValueError(f"teacher_logits must be 2D [N_tok, V], got {tuple(teacher_logits.shape)}")
    if completion_ids.shape != (teacher_logits.shape[0],):
        raise ValueError(
            f"completion_ids shape {tuple(completion_ids.shape)} != ({teacher_logits.shape[0]},)"
        )

    if layer_output is not None and layer_output.requires_grad and teacher_logits.requires_grad:
        nll_sum = F.cross_entropy(
            teacher_logits.float() / temperature,
            completion_ids.to(torch.long),
            reduction="sum",
        )
        (dy,) = torch.autograd.grad(nll_sum, layer_output, retain_graph=False, create_graph=False)
        g = dy.detach().to(torch.float64).square().sum(dim=-1)
    else:
        # Exact Fisher score norm in logit space: ||p_T - e_{y_t}||_2^2 / T^2
        # = ||p_T||_2^2 - 2 * p_T[y_t] + 1
        probs = F.softmax(teacher_logits.detach().float() / temperature, dim=-1).to(torch.float64)
        p_y = probs.gather(1, completion_ids.to(torch.long).unsqueeze(1)).squeeze(1)
        g = (probs.square().sum(dim=-1) - 2.0 * p_y + 1.0).clamp_min(0.0) / (temperature * temperature)
    if float(g.sum().item()) <= 1e-24:
        raise ValueError("computed rollout_fisher weights are zero")
    return g.to(torch.float32)


def compute_rtn_student_layer_importance(
    x: torch.Tensor,
    layer_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    rtn_bits: int = 3,
    rtn_group_size: int = 32,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute exact per-token RTN-student KL-LDLQ weights ``||dKL/dy_{l,t}||_2^2`` via autograd."""
    w_clean = layer_weight.detach().to(torch.float32)
    w_rtn = rtn_quantize_tensor(w_clean, bits=rtn_bits, group_size=rtn_group_size)
    head = lm_head_weight.detach().to(torch.float32)
    x_f = x.detach().to(torch.float32)

    with torch.no_grad():
        teacher_logits = (x_f @ w_clean.T) @ head.T

    y_student = (x_f @ w_rtn.T).detach().requires_grad_(True)
    student_logits = y_student @ head.T
    return compute_kl_importance_weights(
        source_mode="rtn_student",
        teacher_logits=teacher_logits,
        student_logits=student_logits,
        layer_output=y_student,
        temperature=temperature,
    )


def compute_ess(weights: torch.Tensor) -> float:
    """Return exact Effective Sample Size ``(sum g)^2 / sum(g^2)`` in float64."""
    w = weights.detach().to(torch.float64).reshape(-1)
    if w.numel() == 0:
        raise ValueError("weights must be non-empty")
    if not torch.all(torch.isfinite(w)):
        raise ValueError("weights contain non-finite values")
    if torch.any(w < 0):
        raise ValueError("weights must be non-negative")
    denom = float(w.square().sum().item())
    if denom <= 0.0:
        return 0.0
    num = float(w.sum().item())
    return (num * num) / denom


def fold_rmsnorm_gamma_consistently(
    gamma: torch.Tensor,
    consumer_weights: dict[str, torch.Tensor],
    *,
    required_consumers: tuple[str, ...] = ("router",),
) -> dict[str, torch.Tensor]:
    """Fold RMSNorm scale vector ``gamma`` consistently across all downstream consumers.

    Ensures router logits remain algebraically identical when folding RMSNorm
    ``gamma`` into residual-stream projections prior to H512 rotation. Raises if
    any required consumer (such as ``"router"``) is omitted.
    """
    missing = [name for name in required_consumers if name not in consumer_weights]
    if missing:
        raise ValueError(
            f"consistent RMSNorm gamma folding requires all residual consumers {required_consumers}; "
            f"missing {missing}"
        )
    g = gamma.detach().to(torch.float32).reshape(-1)
    if not torch.all(torch.isfinite(g)):
        raise ValueError("RMSNorm gamma must be finite")
    folded: dict[str, torch.Tensor] = {}
    for name, w in consumer_weights.items():
        if w.ndim != 2 or w.shape[1] != g.numel():
            raise ValueError(
                f"consumer {name!r} weight shape {tuple(w.shape)} incompatible with gamma length {g.numel()}"
            )
        folded[name] = (w.detach().to(torch.float32) * g[None, :].to(w.device)).contiguous()
    return folded


def matrix_ess_floor(
    matrix_name: str,
    *,
    hidden_size: int = 5120,
    intermediate_size: int = 2304,
    ess_dim_mult: float = 5.0,
) -> float:
    """Return matrix-specific ESS floor ``5 * K`` (25,600 for gate/up, 11,520 for full down)."""
    if matrix_name in ("gate", "up"):
        return float(ess_dim_mult * hidden_size)
    if matrix_name == "down":
        return float(ess_dim_mult * intermediate_size)
    raise ValueError(f"unknown matrix_name {matrix_name!r}; expected 'gate', 'up', or 'down'")


def clip_importance_weights(
    raw_weights: torch.Tensor,
    *,
    clip_mult: float = 8.0,
    max_iters: int = 64,
    tol: float = 1e-9,
) -> ClippedWeightsResult:
    """Iteratively clip importance weights to the fixed point ``g_i <= clip_mult * post_clip_mean``.

    Single-pass clipping against the pre-clip mean fails when extreme outliers
    inflate the pre-clip mean; fixed-point iteration guarantees every retained
    weight satisfies ``g_clipped.max() <= clip_mult * mean(g_clipped)``.
    """
    if clip_mult <= 1.0 or not math.isfinite(clip_mult):
        raise ValueError(f"clip_mult must be finite and > 1.0, got {clip_mult}")
    g = raw_weights.detach().to(torch.float64).reshape(-1)
    if g.numel() == 0:
        raise ValueError("raw_weights must be non-empty")
    if not torch.all(torch.isfinite(g)):
        raise ValueError("raw_weights contain non-finite values")
    if torch.any(g < 0):
        raise ValueError("raw_weights must be non-negative")
    mean_raw = float(g.mean().item())
    if mean_raw <= 0.0:
        raise ValueError("raw_weights have zero mean; cannot build weighted Hessian")

    n = g.numel()
    raw_ess = compute_ess(g)
    clipped = g.clone()
    cap = clip_mult * mean_raw
    iters = 0
    for it in range(1, max_iters + 1):
        cur_mean = float(clipped.mean().item())
        cap = clip_mult * cur_mean
        iters = it
        if float(clipped.max().item()) <= cap * (1.0 + tol):
            break
        clipped = torch.clamp(clipped, min=0.0, max=cap)

    post_mean = float(clipped.mean().item())
    max_ratio = float(clipped.max().item()) / max(post_mean, 1e-30)
    clipped_ess = compute_ess(clipped)
    clipped_frac = float((g > cap).to(torch.float64).mean().item())
    norm_weights = clipped * (n / float(clipped.sum().item()))

    return ClippedWeightsResult(
        weights=norm_weights.to(torch.float32),
        raw_weights=g.to(torch.float32),
        raw_ess=raw_ess,
        clipped_ess=clipped_ess,
        raw_ess_ratio=raw_ess / n,
        clipped_ess_ratio=clipped_ess / n,
        clip_cap=cap,
        post_clip_mean=post_mean,
        max_to_post_mean_ratio=max_ratio,
        clipped_fraction=clipped_frac,
        iterations=iters,
    )


def _rank_1d(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x)
    ranks = torch.empty_like(x, dtype=torch.float64)
    ranks[order] = torch.arange(x.numel(), dtype=torch.float64, device=x.device)
    return ranks


def _pearson_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    if af.numel() != bf.numel() or af.numel() < 2:
        raise ValueError("inputs must have identical length >= 2")
    ac = af - af.mean()
    bc = bf - bf.mean()
    denom = float(torch.linalg.norm(ac).item() * torch.linalg.norm(bc).item())
    if denom <= 1e-30:
        return 0.0
    return float((ac @ bc).item() / denom)


def check_cross_seed_correlation(
    values_seed_a: torch.Tensor,
    values_seed_b: torch.Tensor,
    *,
    min_rho: float = 0.5,
) -> CrossSeedCheckResult:
    """Check cross-seed agreement ``rho > min_rho`` (default ``0.5``) on weights or Hessians."""
    a = values_seed_a.detach().to(torch.float64)
    b = values_seed_b.detach().to(torch.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.ndim == 2 and a.shape[0] == a.shape[1]:
        # Compare upper triangle (including diagonal) of symmetric Hessians.
        idx = torch.triu_indices(a.shape[0], a.shape[1], device=a.device)
        vec_a = a[idx[0], idx[1]]
        vec_b = b[idx[0], idx[1]]
    else:
        vec_a = a.reshape(-1)
        vec_b = b.reshape(-1)

    pearson = _pearson_1d(vec_a, vec_b)
    spearman = _pearson_1d(_rank_1d(vec_a), _rank_1d(vec_b))
    return CrossSeedCheckResult(
        pearson_rho=pearson,
        spearman_rho=spearman,
        threshold=float(min_rho),
        passed=bool(pearson > min_rho),
    )


def build_kl_ldlq_hessian(
    activations: torch.Tensor,
    raw_importance: torch.Tensor | None = None,
    *,
    clip_mult: float = 8.0,
    ess_dim_mult: float = 5.0,
    base_damp_rel: float = 0.01,
    max_damp_rel: float = 0.25,
    layer_pooled_hessian: torch.Tensor | None = None,
    pool_shrink_kappa: float | None = None,
) -> HessianCaptureResult:
    """Build ESS-gated, fixed-point clipped KL-LDLQ Hessian with a 3-rung fallback ladder.

    Matrix-specific ESS floor is ``ess_threshold = ess_dim_mult * K`` where
    ``K = activations.shape[1]`` (25,600 for gate/up at K=5120, 11,520 for full
    down at K=2304, 5,760 for TP2 local down at K=1152).

    Fallback ladder:
    - Rung 0 (``kl_ldlq_ok``): ``clipped_ess >= 5 * K`` -> use fixed-point
      clipped KL-LDLQ weights at ``base_damp_rel``.
    - Rung 1 (``unweighted_h``): ``clipped_ess < 5 * K`` but ``num_tokens >= 5 * K``
      -> fall back to unweighted ``H = X^T X / N`` (where ESS == N >= 5 * K),
      widening relative damping mildly if needed.
    - Rung 2 (``layer_pooled_shrink`` / ``unweighted_widened_damp``):
      ``num_tokens < 5 * K`` (Zipf-tail rare expert) -> compute unweighted
      ``H_expert``, widen damping ``base_damp_rel * (5*K / N)`` (capped at
      ``max_damp_rel``), and shrink toward ``layer_pooled_hessian`` when supplied:
      ``H = alpha * H_expert + (1 - alpha) * H_layer_pooled`` with
      ``alpha = N / (N + pool_shrink_kappa)``.
    """
    if activations.ndim != 2:
        raise ValueError(f"activations must be 2D [N_tok, in_dim], got {tuple(activations.shape)}")
    num_tokens, in_dim = activations.shape
    if num_tokens == 0 or in_dim == 0:
        raise ValueError("activations must be non-empty")

    ess_threshold = float(ess_dim_mult * in_dim)
    x64 = activations.detach().to(torch.float64)
    kappa_pool = float(in_dim) if pool_shrink_kappa is None else float(pool_shrink_kappa)
    if kappa_pool < 0.0:
        raise ValueError(f"pool_shrink_kappa must be non-negative, got {kappa_pool}")

    if raw_importance is None:
        raw_ess = float(num_tokens)
        clipped_ess = float(num_tokens)
        w = torch.ones(num_tokens, dtype=torch.float64, device=x64.device)
        if num_tokens >= ess_threshold:
            fallback_rung = 0
            fallback_triggered = False
            fallback_mode = "unweighted_ok"
            damp_used = base_damp_rel
            blend_alpha = 0.0
        else:
            fallback_rung = 2
            fallback_triggered = True
            scale = ess_threshold / max(float(num_tokens), 1.0)
            damp_used = min(max_damp_rel, base_damp_rel * scale)
            blend_alpha = 0.0
            fallback_mode = "layer_pooled_shrink" if layer_pooled_hessian is not None else "unweighted_widened_damp"
    else:
        if raw_importance.reshape(-1).numel() != num_tokens:
            raise ValueError(
                f"raw_importance length {raw_importance.numel()} != num_tokens {num_tokens}"
            )
        clip_res = clip_importance_weights(raw_importance, clip_mult=clip_mult)
        raw_ess = clip_res.raw_ess
        clipped_ess = clip_res.clipped_ess
        w_clip = clip_res.weights.to(device=x64.device, dtype=torch.float64)

        if clipped_ess >= ess_threshold:
            # Rung 0: healthy fixed-point clipped KL-LDLQ.
            w = w_clip
            damp_used = base_damp_rel
            fallback_triggered = False
            fallback_rung = 0
            fallback_mode = "kl_ldlq_ok"
            blend_alpha = 1.0
        elif num_tokens >= ess_threshold:
            # Rung 1: clipped KL-LDLQ collapsed below 5*K, but unweighted token count meets 5*K.
            w = torch.ones(num_tokens, dtype=torch.float64, device=x64.device)
            scale = ess_threshold / max(clipped_ess, 1.0)
            damp_used = min(max_damp_rel, base_damp_rel * math.sqrt(scale))
            fallback_triggered = True
            fallback_rung = 1
            fallback_mode = "unweighted_h"
            blend_alpha = 0.0
        else:
            # Rung 2: rare Zipf-tail expert (num_tokens < 5*K); unweighted + widened damp + layer-pooled shrink.
            w = torch.ones(num_tokens, dtype=torch.float64, device=x64.device)
            scale = ess_threshold / max(float(num_tokens), 1.0)
            damp_used = min(max_damp_rel, base_damp_rel * scale)
            fallback_triggered = True
            fallback_rung = 2
            blend_alpha = 0.0
            fallback_mode = "layer_pooled_shrink" if layer_pooled_hessian is not None else "unweighted_widened_damp"

    w_sum = float(w.sum().item())
    xw = x64 * w[:, None]
    H_expert = (xw.T @ x64) / w_sum
    H_expert = 0.5 * (H_expert + H_expert.T)

    pool_alpha = 1.0
    if fallback_rung == 2 and layer_pooled_hessian is not None:
        H_pool = layer_pooled_hessian.detach().to(device=x64.device, dtype=torch.float64)
        if tuple(H_pool.shape) != (in_dim, in_dim):
            raise ValueError(f"layer_pooled_hessian shape {tuple(H_pool.shape)} != {(in_dim, in_dim)}")
        H_pool = 0.5 * (H_pool + H_pool.T)
        pool_alpha = float(num_tokens) / max(float(num_tokens) + kappa_pool, 1e-12)
        H = pool_alpha * H_expert + (1.0 - pool_alpha) * H_pool
        H = 0.5 * (H + H.T)
    else:
        H = H_expert

    return HessianCaptureResult(
        hessian=H,
        weights_used=w.to(torch.float32),
        raw_ess=raw_ess,
        clipped_ess=clipped_ess,
        ess_threshold=ess_threshold,
        damp_rel_used=float(damp_used),
        fallback_triggered=fallback_triggered,
        fallback_mode=fallback_mode,
        fallback_rung=fallback_rung,
        blend_alpha=float(blend_alpha),
        pool_shrink_alpha=float(pool_alpha),
        in_dim=in_dim,
        num_tokens=num_tokens,
    )


def block_ldl_factorize(
    hessian: torch.Tensor,
    *,
    block_size: int = 1,
    damp_rel: float = 0.01,
    eps: float = 1e-8,
    max_retries: int = 8,
) -> LDLFactorization:
    """Compute regularized LDL^T factorization returning feedback ``L`` and curvature ``D``.

    Regularizes ``H_reg = 0.5*(H + H^T) + damp * I`` with ``damp = damp_rel * max(mean(diag(H)), eps)``
    (doubling ``damp`` on non-PD Cholesky failure up to ``max_retries``) and
    computes:
    - Exact unit lower-triangular ``L`` and strictly positive diagonal ``D``
      satisfying ``L @ diag(D) @ L^T == H_reg`` to float64 precision.
    - Exact block feedback factor ``L_block`` (unit block-lower-triangular with
      identity diagonal blocks of width ``block_size``) and block diagonal
      curvature ``D_block_diag`` matching ``L_block[c, b] = L[c, b] @ inv(L[b, b])``
      for right-to-left block LDLQ error feedback.
    """
    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError(f"hessian must be square 2D, got {tuple(hessian.shape)}")
    dim = hessian.shape[0]
    if block_size <= 0 or dim % block_size != 0:
        raise ValueError(f"block_size={block_size} must evenly divide dim={dim}")
    if damp_rel < 0.0:
        raise ValueError(f"damp_rel must be non-negative, got {damp_rel}")

    H64 = 0.5 * (hessian.detach().to(torch.float64) + hessian.detach().to(torch.float64).T)
    diag_mean = float(torch.diagonal(H64).mean().item())
    scale_ref = max(abs(diag_mean), eps)
    damp = damp_rel * scale_ref
    eye = torch.eye(dim, dtype=torch.float64, device=H64.device)

    chol = None
    H_reg = H64
    for attempt in range(max_retries + 1):
        H_reg = H64 + damp * eye
        chol_cand, info = torch.linalg.cholesky_ex(H_reg)
        if int(info.item()) == 0 and torch.all(torch.isfinite(chol_cand)):
            chol = chol_cand
            break
        damp = max(damp * 2.0, eps * (2.0 ** attempt))

    if chol is None:
        raise RuntimeError("block_ldl_factorize failed to produce a positive-definite Hessian after retries")

    r_diag = torch.diagonal(chol)
    D = r_diag.square().clamp_min(1e-30)
    L = chol / r_diag[None, :]
    # Enforce exact unit diagonal numerically.
    L.fill_diagonal_(1.0)

    recon = (L * D[None, :]) @ L.T
    recon_err = float(torch.linalg.norm(recon - H_reg).item() / (torch.linalg.norm(H_reg).item() + 1e-30))

    if block_size == 1:
        L_block = L.clone()
        D_block_diag = D.clone()
    else:
        n_blocks = dim // block_size
        L_block = torch.zeros_like(L)
        D_block_diag = torch.empty(dim, dtype=torch.float64, device=H64.device)
        eye_b = torch.eye(block_size, dtype=torch.float64, device=H64.device)
        for b in range(n_blocks):
            j0 = b * block_size
            j1 = j0 + block_size
            L_bb = L[j0:j1, j0:j1]
            D_b = D[j0:j1]
            # Schur block S_b = L_bb @ diag(D_b) @ L_bb^T -> diag(S_b) = sum_k L_bb[:, k]^2 * D_b[k]
            D_block_diag[j0:j1] = (L_bb.square() * D_b[None, :]).sum(dim=1)
            L_block[j0:j1, j0:j1] = eye_b
            if j1 < dim:
                # Solve L_block[j1:, j0:j1] @ L_bb = L[j1:, j0:j1] via triangular solve on transposes:
                # L_bb^T @ X^T = L[j1:, j0:j1]^T
                rhs = L[j1:, j0:j1].T
                sol_t = torch.linalg.solve_triangular(L_bb.T, rhs, upper=True, unitriangular=True)
                L_block[j1:, j0:j1] = sol_t.T

    return LDLFactorization(
        L=L,
        D=D,
        L_block=L_block,
        D_block_diag=D_block_diag,
        block_size=block_size,
        damp_applied=float(damp),
        reconstruction_rel_err=recon_err,
    )
