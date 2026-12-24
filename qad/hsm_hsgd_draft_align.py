"""Post-QAD draft alignment with Hidden State Mixing (HSM) and Hidden State Gradient Detach (HSGD).

Implements post-QAD speculative draft alignment (Galron et al., Nov 2026) over frozen TrellisMX v2
(``procedural-npk2``) quantized target hidden states and LocalSpark v4 / MTP-7 step-indexed
``MTP-D`` adapters using the disjoint ``P_DRAFT`` split (15% of corpus, ~60M tokens).

Core components:
1. Strict post-QAD frozen-target guard and ``P_DRAFT`` split enforcement.
2. Hidden State Mixing (``HSM``): mixes clean frozen backbone hidden states ``h^(0)_t`` with cached
   recurrent prior-step draft hidden states ``h_hat^(d-1)_t`` mapped to the identical target
   position ``t``, avoiding multi-step EAGLE-3 TTT backpropagation-through-time activation growth
   (~48% lower peak training activation VRAM) with zero inference overhead.
3. Hidden State Gradient Detach (``HSGD``): stochastically blocks gradients through hidden-state
   and/or token-embedding pathways with probability ``p_detach`` while preserving bit-exact forward
   outputs, improving early draft position acceptance (``d = 1..2``) while ``HSM`` lifts tail
   positions (``d = 3..7``).
4. Direct ``T = 1.0`` Total-Variation acceptance loss paired with auxiliary forward KL
   stabilization:
       L_TV = sum_{d=1}^K gamma^{d-1} * 0.5 * ||p_{quant, T=1}^(d) - q^(d)||_1
   Directly maximizes expected speculative acceptance length ``E[tau]`` at production ``T = 1.0``.
5. Built-in ``T = 1.0`` multi-step acceptance length evaluator reporting per-position acceptance
   ``alpha_1 .. alpha_7``, chain survival probabilities, analytical ``E[tau]``, and optional
   Monte Carlo Leviathan rejection-sampling verification (target ``E[tau]``: ``3.45 - 3.80``).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from qad.mtp_d_adapters import (
        DEFAULT_NUM_DRAFT_STEPS,
        DSV41_HIDDEN_SIZE,
        TRELLISMX_V2_CODEC_LABEL,
        TRELLISMX_V2_SCHEMA_VERSION,
        MTPDAdapterBank,
        MTPDAdapterConfig,
        validate_sha256_hex,
    )
except ImportError:  # pragma: no cover
    from mtp_d_adapters import (
        DEFAULT_NUM_DRAFT_STEPS,
        DSV41_HIDDEN_SIZE,
        TRELLISMX_V2_CODEC_LABEL,
        TRELLISMX_V2_SCHEMA_VERSION,
        MTPDAdapterBank,
        MTPDAdapterConfig,
        validate_sha256_hex,
    )

__all__ = [
    "REQUIRED_DRAFT_SPLIT",
    "PRODUCTION_TEMPERATURE",
    "TARGET_TAU_MIN",
    "TARGET_TAU_MAX",
    "DEFAULT_DRAFT_TAIL_THRESHOLD",
    "SamplerTransform",
    "TVKLScheduleState",
    "HSMHSGDConfig",
    "HSMMixOutput",
    "DraftLossOutput",
    "AcceptanceEvalResult",
    "DraftTrainStepMetrics",
    "assert_target_frozen",
    "assert_draft_split",
    "assert_production_temperature",
    "make_serving_sampler_transform",
    "anneal_tv_kl_schedule",
    "stochastic_gradient_detach",
    "HiddenStateGradientDetach",
    "HiddenStateMixer",
    "estimate_hsm_vs_ttt_activation_bytes",
    "compute_t1_tv_kl_loss",
    "evaluate_t1_multistep_acceptance",
    "LocalSparkMTPDraftModule",
    "HSMHSGDDraftAligner",
]

REQUIRED_DRAFT_SPLIT = "P_DRAFT"
PRODUCTION_TEMPERATURE = 1.0
TARGET_TAU_MIN = 3.45
TARGET_TAU_MAX = 3.80
DEFAULT_DRAFT_TAIL_THRESHOLD = 1e-4

SamplerTransform = Callable[[torch.Tensor], torch.Tensor]


def assert_target_frozen(target_module: nn.Module, *, name: str = "quantized_target") -> None:
    """Assert that every parameter of the post-QAD quantized target model is strictly frozen."""
    unfrozen = [k for k, p in target_module.named_parameters() if p.requires_grad]
    if unfrozen:
        sample = ", ".join(unfrozen[:5])
        raise RuntimeError(
            f"Post-QAD draft alignment requires frozen {name} weights, "
            f"but found {len(unfrozen)} trainable parameters (e.g. {sample})"
        )


def assert_draft_split(split_name: str | None) -> None:
    """Enforce that draft alignment consumes only the disjoint ``P_DRAFT`` data split."""
    if split_name is None:
        return
    if split_name != REQUIRED_DRAFT_SPLIT:
        raise ValueError(
            f"Post-QAD draft alignment must train strictly on {REQUIRED_DRAFT_SPLIT!r}, got {split_name!r}"
        )


def assert_production_temperature(temperature: float) -> float:
    """Enforce production ``T = 1.0`` sampling parity (temperature-0 is disallowed)."""
    if isinstance(temperature, bool):
        raise TypeError("temperature must be a float, got bool")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be strictly positive (production T=1.0), got {temp}")
    if not math.isclose(temp, PRODUCTION_TEMPERATURE, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Post-QAD draft alignment and evaluation require production temperature T=1.0, got T={temp}"
        )
    return temp


def make_serving_sampler_transform(
    *,
    temperature: float = PRODUCTION_TEMPERATURE,
    top_p: float = 1.0,
    top_k: int = 0,
) -> SamplerTransform:
    """Build a serving-matched logit-to-probability transform at production ``T = 1.0``.

    Defaults to unmodified FP32 ``softmax(logits, dim=-1)`` at ``T = 1.0``. When ``top_p < 1.0``
    and/or ``top_k > 0``, applies exact nucleus/top-k truncation on the serving support (retaining
    the smallest prefix reaching cumulative probability ``top_p``, always keeping at least one
    token) and renormalizes via masked FP32 softmax so autograd remains finite and exact over the
    active serving support.
    """
    assert_production_temperature(temperature)
    if not (0.0 < float(top_p) <= 1.0):
        raise ValueError(f"top_p must lie in (0.0, 1.0], got {top_p}")
    if int(top_k) < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")

    eff_top_p = float(top_p)
    eff_top_k = int(top_k)

    def _transform(logits: torch.Tensor) -> torch.Tensor:
        x = logits.float()
        if eff_top_p >= 1.0 and eff_top_k == 0:
            return F.softmax(x, dim=-1)

        vocab = int(x.shape[-1])
        keep_mask = torch.ones_like(x, dtype=torch.bool)
        if eff_top_k > 0 and eff_top_k < vocab:
            kth_vals = torch.topk(x, k=eff_top_k, dim=-1).values[..., -1:]
            keep_mask = keep_mask & (x >= kth_vals)

        if eff_top_p < 1.0:
            masked_for_p = torch.where(keep_mask, x, torch.full_like(x, float("-inf")))
            sorted_logits, sorted_idx = torch.sort(masked_for_p, dim=-1, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            # Keep tokens strictly before cumulative mass crosses top_p, plus the crossing token itself.
            sorted_keep = (cum_probs - sorted_probs) < eff_top_p
            sorted_keep[..., 0] = True
            p_mask = torch.zeros_like(keep_mask)
            p_mask.scatter_(-1, sorted_idx, sorted_keep)
            keep_mask = keep_mask & p_mask

        masked_logits = torch.where(keep_mask, x, torch.full_like(x, float("-inf")))
        return F.softmax(masked_logits, dim=-1)

    return _transform


@dataclass(frozen=True)
class TVKLScheduleState:
    """Annealed KL warm-start and smoothed FP32 TV epsilon schedule values for a training step."""

    step: int
    tv_weight: float
    kl_weight: float
    tv_smooth_eps: float


def anneal_tv_kl_schedule(
    step: int,
    *,
    kl_warmup_steps: int = 0,
    kl_warmup_weight: float = 1.0,
    kl_final_weight: float = 0.1,
    tv_smooth_eps_start: float = 1e-4,
    tv_smooth_eps_end: float = 1e-6,
    tv_eps_anneal_steps: int = 0,
) -> TVKLScheduleState:
    """Compute annealed forward-KL warm-start weights and smoothed FP32 TV epsilon.

    During ``step < kl_warmup_steps``, smoothly ramps ``tv_weight`` from ``0.0`` to ``1.0`` while
    annealing ``kl_weight`` from ``kl_warmup_weight`` to ``kl_final_weight`` so forward KL
    recovers dropped draft modes before pure TV takes over. When ``tv_eps_anneal_steps > 0``,
    log-linearly anneals ``tv_smooth_eps`` from ``tv_smooth_eps_start`` down to
    ``tv_smooth_eps_end`` to suppress sign-flip noise near ``q_i == p_i``.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if kl_warmup_steps < 0 or tv_eps_anneal_steps < 0:
        raise ValueError("warmup and anneal step counts must be >= 0")
    if tv_smooth_eps_start < 0.0 or tv_smooth_eps_end < 0.0:
        raise ValueError("tv_smooth_eps values must be >= 0.0")

    if kl_warmup_steps <= 0:
        tv_w = 1.0
        kl_w = float(kl_final_weight)
    else:
        prog = min(1.0, float(step) / float(kl_warmup_steps))
        # Smooth cosine transition from pure KL warm-start to full TV + residual KL.
        alpha = 0.5 * (1.0 - math.cos(math.pi * prog))
        tv_w = alpha
        kl_w = (1.0 - alpha) * float(kl_warmup_weight) + alpha * float(kl_final_weight)

    if tv_eps_anneal_steps <= 0:
        eps = float(tv_smooth_eps_end)
    else:
        prog_e = min(1.0, float(step) / float(tv_eps_anneal_steps))
        if tv_smooth_eps_start > 0.0 and tv_smooth_eps_end > 0.0:
            log_s = math.log(tv_smooth_eps_start)
            log_e = math.log(tv_smooth_eps_end)
            eps = math.exp(log_s + prog_e * (log_e - log_s))
        else:
            eps = (1.0 - prog_e) * float(tv_smooth_eps_start) + prog_e * float(tv_smooth_eps_end)

    return TVKLScheduleState(step=step, tv_weight=tv_w, kl_weight=kl_w, tv_smooth_eps=eps)


class _StochasticGradDetachFn(torch.autograd.Function):
    """Bit-exact forward identity with masked backward gradient blocking."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(keep_mask)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (keep_mask,) = ctx.saved_tensors
        return grad_output * keep_mask.to(device=grad_output.device, dtype=grad_output.dtype), None


def stochastic_gradient_detach(
    x: torch.Tensor,
    p_detach: float,
    *,
    training: bool = True,
    detach_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Hidden State Gradient Detach (HSGD) to ``x`` without altering forward values.

    Args:
        x: Activation tensor of shape ``[B, L, H]`` (or any tensor with trailing feature dim).
        p_detach: Probability in ``[0.0, 1.0]`` of zeroing the backward gradient per token.
        training: When False, disables stochastic detaching (keeps full gradients / identity).
        detach_mask: Optional explicit boolean mask of shape ``[*x.shape[:-1], 1]`` where ``True``
            marks tokens whose backward gradient is zeroed.
        generator: Optional ``torch.Generator`` for deterministic mask draws.

    Returns:
        ``(y, detach_mask_bool)`` where ``y`` is bit-for-bit identical to ``x`` in forward pass and
        backward gradients are zeroed wherever ``detach_mask_bool`` is ``True``.
    """
    if p_detach < 0.0 or p_detach > 1.0:
        raise ValueError(f"p_detach must lie in [0.0, 1.0], got {p_detach}")
    mask_shape = (*x.shape[:-1], 1)

    if detach_mask is not None:
        if detach_mask.dtype != torch.bool:
            raise TypeError(f"detach_mask must be torch.bool, got {detach_mask.dtype}")
        if tuple(detach_mask.shape) == tuple(x.shape[:-1]):
            detach_bool = detach_mask.unsqueeze(-1).to(device=x.device)
        elif tuple(detach_mask.shape) == mask_shape:
            detach_bool = detach_mask.to(device=x.device)
        else:
            raise ValueError(
                f"detach_mask shape {tuple(detach_mask.shape)} incompatible with input shape {tuple(x.shape)}"
            )
    elif (not training) or p_detach == 0.0:
        detach_bool = torch.zeros(mask_shape, dtype=torch.bool, device=x.device)
    elif p_detach == 1.0:
        detach_bool = torch.ones(mask_shape, dtype=torch.bool, device=x.device)
    else:
        u = torch.rand(mask_shape, dtype=torch.float32, device=x.device, generator=generator)
        detach_bool = u < float(p_detach)

    keep_mask = (~detach_bool).to(dtype=x.dtype)
    y = _StochasticGradDetachFn.apply(x, keep_mask)
    return y, detach_bool


class HiddenStateGradientDetach(nn.Module):
    """Configurable HSGD module for hidden-state and token-embedding pathways across draft depths."""

    def __init__(
        self,
        p_detach_hidden: float = 0.5,
        p_detach_embed: float = 0.25,
        *,
        early_depth_boost: float = 0.0,
        early_depth_cutoff: int = 2,
    ) -> None:
        super().__init__()
        for name, val in (
            ("p_detach_hidden", p_detach_hidden),
            ("p_detach_embed", p_detach_embed),
            ("early_depth_boost", early_depth_boost),
        ):
            if val < 0.0 or val > 1.0:
                raise ValueError(f"{name} must lie in [0.0, 1.0], got {val}")
        self.p_detach_hidden = float(p_detach_hidden)
        self.p_detach_embed = float(p_detach_embed)
        self.early_depth_boost = float(early_depth_boost)
        self.early_depth_cutoff = int(early_depth_cutoff)

    def effective_p_detach(self, depth: int, *, pathway: str) -> float:
        base = self.p_detach_hidden if pathway == "hidden" else self.p_detach_embed
        if depth <= self.early_depth_cutoff and self.early_depth_boost > 0.0:
            return min(1.0, base + self.early_depth_boost)
        return base

    def forward(
        self,
        hidden: torch.Tensor,
        embed: torch.Tensor | None = None,
        *,
        depth: int = 1,
        hidden_detach_mask: torch.Tensor | None = None,
        embed_detach_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        p_h = self.effective_p_detach(depth, pathway="hidden")
        h_out, h_mask = stochastic_gradient_detach(
            hidden,
            p_h,
            training=self.training,
            detach_mask=hidden_detach_mask,
            generator=generator,
        )
        if embed is None:
            return h_out, None, h_mask, None
        p_e = self.effective_p_detach(depth, pathway="embed")
        e_out, e_mask = stochastic_gradient_detach(
            embed,
            p_e,
            training=self.training,
            detach_mask=embed_detach_mask,
            generator=generator,
        )
        return h_out, e_out, h_mask, e_mask


@dataclass
class HSMMixOutput:
    """Output of Hidden State Mixing for one draft depth ``d``."""

    mixed_hidden: torch.Tensor
    mix_mask: torch.Tensor
    draft_fraction: float
    depth: int


class HiddenStateMixer(nn.Module):
    """Hidden State Mixing (HSM) between clean target states ``h^(0)_t`` and prior draft states ``h_hat^(d-1)_t``.

    At draft depth ``d = 1``, only clean frozen backbone states ``h^(0)`` exist, so ``mix_mask`` is
    identically zero. For ``d >= 2``, given clean target states ``h^(0)_t`` and cached recurrent
    prior-step draft states ``h_hat^(d-1)_t`` aligned to the identical target position ``t``,
    samples a per-token mixing mask ``m^(d)_t`` of shape ``[B, L_d, 1]`` and outputs:

        h_in^(d)_t = m^(d)_t * h_hat^(d-1)_t + (1 - m^(d)_t) * h^(0)_t

    By default ``detach_cached_prior=True`` so prior draft states are read from a lightweight
    single-hop cache rather than maintaining a full K-step BPTT activation graph (saving ~48% peak
    training VRAM versus full EAGLE-3 TTT while incurring zero inference overhead).
    """

    def __init__(
        self,
        num_steps: int = DEFAULT_NUM_DRAFT_STEPS,
        *,
        p_mix_min: float = 0.25,
        p_mix_max: float = 0.75,
        soft_mix: bool = False,
        detach_cached_prior: bool = True,
    ) -> None:
        super().__init__()
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if not (0.0 <= p_mix_min <= p_mix_max <= 1.0):
            raise ValueError(f"Expected 0 <= p_mix_min <= p_mix_max <= 1, got ({p_mix_min}, {p_mix_max})")
        self.num_steps = int(num_steps)
        self.p_mix_min = float(p_mix_min)
        self.p_mix_max = float(p_mix_max)
        self.soft_mix = bool(soft_mix)
        self.detach_cached_prior = bool(detach_cached_prior)

    def mix_probability(self, depth: int) -> float:
        """Return HSM recurrent-state mixing probability for 1-indexed draft depth ``depth``."""
        if depth < 1 or depth > self.num_steps:
            raise ValueError(f"depth must lie in [1, {self.num_steps}], got {depth}")
        if depth == 1:
            return 0.0
        if self.num_steps <= 2:
            return self.p_mix_max
        frac = float(depth - 2) / float(self.num_steps - 2)
        return self.p_mix_min + frac * (self.p_mix_max - self.p_mix_min)

    def forward(
        self,
        clean_hidden: torch.Tensor,
        prior_draft_hidden: torch.Tensor | None,
        *,
        depth: int,
        mix_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> HSMMixOutput:
        if clean_hidden.ndim != 3:
            raise ValueError(f"clean_hidden must have shape [B, L, H], got {tuple(clean_hidden.shape)}")
        bsz, seq_len, _ = clean_hidden.shape
        mask_shape = (bsz, seq_len, 1)

        if depth == 1 or prior_draft_hidden is None:
            zeros = torch.zeros(mask_shape, dtype=torch.float32, device=clean_hidden.device)
            return HSMMixOutput(
                mixed_hidden=clean_hidden,
                mix_mask=zeros,
                draft_fraction=0.0,
                depth=depth,
            )

        if tuple(prior_draft_hidden.shape) != tuple(clean_hidden.shape):
            raise ValueError(
                f"prior_draft_hidden shape {tuple(prior_draft_hidden.shape)} must match "
                f"aligned clean_hidden shape {tuple(clean_hidden.shape)} at depth {depth}"
            )

        prior = prior_draft_hidden.detach() if self.detach_cached_prior else prior_draft_hidden
        prior = prior.to(device=clean_hidden.device, dtype=clean_hidden.dtype)

        if mix_mask is not None:
            if tuple(mix_mask.shape) == (bsz, seq_len):
                m = mix_mask.unsqueeze(-1).to(device=clean_hidden.device, dtype=torch.float32)
            elif tuple(mix_mask.shape) == mask_shape:
                m = mix_mask.to(device=clean_hidden.device, dtype=torch.float32)
            else:
                raise ValueError(
                    f"mix_mask shape {tuple(mix_mask.shape)} incompatible with clean_hidden shape {tuple(clean_hidden.shape)}"
                )
        elif not self.training:
            # At inference, the drafter runs autoregressively purely on prior draft states (zero HSM overhead).
            m = torch.ones(mask_shape, dtype=torch.float32, device=clean_hidden.device)
        else:
            p_mix = self.mix_probability(depth)
            if p_mix <= 0.0:
                m = torch.zeros(mask_shape, dtype=torch.float32, device=clean_hidden.device)
            elif p_mix >= 1.0:
                m = torch.ones(mask_shape, dtype=torch.float32, device=clean_hidden.device)
            elif self.soft_mix:
                m = torch.rand(mask_shape, dtype=torch.float32, device=clean_hidden.device, generator=generator) * p_mix
            else:
                u = torch.rand(mask_shape, dtype=torch.float32, device=clean_hidden.device, generator=generator)
                m = (u < p_mix).to(dtype=torch.float32)

        m_cast = m.to(dtype=clean_hidden.dtype)
        mixed = m_cast * prior + (1.0 - m_cast) * clean_hidden
        draft_frac = float(m.mean().item()) if m.numel() > 0 else 0.0
        return HSMMixOutput(
            mixed_hidden=mixed,
            mix_mask=m,
            draft_fraction=draft_frac,
            depth=depth,
        )


def estimate_hsm_vs_ttt_activation_bytes(
    *,
    batch_size: int,
    seq_len: int,
    hidden_size: int = DSV41_HIDDEN_SIZE,
    num_steps: int = DEFAULT_NUM_DRAFT_STEPS,
    n_mtp_layers: int = 3,
    act_checkpoint_multiplier: float = 6.0,
    bytes_per_elem: int = 2,
) -> dict[str, float]:
    """Analytical activation memory comparison between full K-step EAGLE-3 TTT and HSM.

    Full K-step EAGLE-3 TTT retains K unrolled autograd graphs simultaneously across all MTP
    layers (``K * layer_act``), whereas HSM stores only a single step's autograd activation graph
    plus ``1`` cached detached state tensor ``[B, L, H]`` reused across depths.
    """
    state_bytes = float(batch_size * seq_len * hidden_size * bytes_per_elem)
    single_step_graph_bytes = state_bytes * float(n_mtp_layers) * float(act_checkpoint_multiplier)
    # Full TTT retains K unrolled step graphs concurrently across backward-through-time.
    ttt_peak_bytes = float(num_steps) * single_step_graph_bytes
    # HSM keeps at most 1 active step graph + 1 cached prior hidden state + 1 clean hidden state.
    hsm_peak_bytes = single_step_graph_bytes + 2.0 * state_bytes
    reduction_frac = 1.0 - (hsm_peak_bytes / max(ttt_peak_bytes, 1.0))
    return {
        "ttt_peak_mib": ttt_peak_bytes / float(1024 * 1024),
        "hsm_peak_mib": hsm_peak_bytes / float(1024 * 1024),
        "vram_reduction_fraction": reduction_frac,
        "vram_reduction_percent": 100.0 * reduction_frac,
    }


@dataclass
class DraftLossOutput:
    """Loss breakdown for ``T = 1.0`` smoothed/exact Total-Variation + auxiliary forward KL."""

    total_loss: torch.Tensor
    tv_loss: torch.Tensor
    exact_tv_loss: torch.Tensor
    kl_loss: torch.Tensor
    per_depth_tv: list[float]
    per_depth_exact_tv: list[float]
    per_depth_kl: list[float]
    per_depth_alpha: list[float]
    per_depth_weights: list[float]
    per_depth_target_mass_on_draft_tail: list[float]
    mean_target_mass_on_draft_tail: float
    expected_tokens_per_step: float


def compute_t1_tv_kl_loss(
    draft_logits_by_depth: Sequence[torch.Tensor],
    target_logits_by_depth: Sequence[torch.Tensor],
    *,
    gamma: float = 0.85,
    tv_weight: float = 1.0,
    kl_weight: float = 0.1,
    tv_smooth_eps: float = 0.0,
    use_survival_weighting: bool = True,
    temperature: float = PRODUCTION_TEMPERATURE,
    sampler_transform: SamplerTransform | None = None,
    draft_tail_threshold: float = DEFAULT_DRAFT_TAIL_THRESHOLD,
    valid_masks_by_depth: Sequence[torch.Tensor | None] | None = None,
    normalize_depth_weights: bool = False,
) -> DraftLossOutput:
    """Compute serving-matched ``T = 1.0`` smoothed/exact TV acceptance loss + auxiliary forward KL.

    Depth weighting:
    - Base geometric factor ``gamma^{d-1}``.
    - When ``use_survival_weighting=True`` (default), multiplies depth ``d`` by the stop-gradient
      cumulative prefix survival probability ``prod_{j < d} alpha_j`` computed from exact
      unsmoothed ``T = 1.0`` acceptance ``alpha_j = 1 - TV_exact_j``.

    TV surrogate vs. exact telemetry:
    - When ``tv_smooth_eps > 0``, optimizes the Charbonnier-smoothed FP32 TV surrogate
      ``0.5 * sum_v (sqrt((q_v - p_v)^2 + eps^2) - eps)`` to remove sign-flip noise near
      ``q_v == p_v`` while always logging exact unsmoothed ``T = 1.0`` TV
      ``0.5 * ||p - q||_1`` and ``target_mass_on_draft_tail = sum_{q_v < threshold} p_v``.
    - Target logits ``p_{quant, T=1}`` are strictly detached so gradients flow exclusively into
      draft parameters.
    """
    assert_production_temperature(temperature)
    if gamma <= 0.0 or gamma > 1.0:
        raise ValueError(f"gamma must lie in (0.0, 1.0], got {gamma}")
    if tv_weight < 0.0:
        raise ValueError(f"tv_weight must be >= 0.0, got {tv_weight}")
    if kl_weight < 0.0:
        raise ValueError(f"kl_weight must be >= 0.0, got {kl_weight}")
    if tv_smooth_eps < 0.0:
        raise ValueError(f"tv_smooth_eps must be >= 0.0, got {tv_smooth_eps}")
    if draft_tail_threshold <= 0.0 or draft_tail_threshold >= 1.0:
        raise ValueError(f"draft_tail_threshold must lie in (0, 1), got {draft_tail_threshold}")
    num_depths = len(draft_logits_by_depth)
    if num_depths == 0 or num_depths != len(target_logits_by_depth):
        raise ValueError(
            f"Expected non-empty equal-length logit lists, got {num_depths} and {len(target_logits_by_depth)}"
        )

    device = draft_logits_by_depth[0].device
    tv_acc = torch.zeros((), dtype=torch.float32, device=device)
    exact_tv_acc = torch.zeros((), dtype=torch.float32, device=device)
    kl_acc = torch.zeros((), dtype=torch.float32, device=device)
    weight_sum = 0.0
    prefix_survival = 1.0
    per_depth_tv: list[float] = []
    per_depth_exact_tv: list[float] = []
    per_depth_kl: list[float] = []
    per_depth_alpha: list[float] = []
    per_depth_weights: list[float] = []
    per_depth_tail_mass: list[float] = []

    for d_idx, (q_logits, p_logits) in enumerate(zip(draft_logits_by_depth, target_logits_by_depth)):
        if tuple(q_logits.shape) != tuple(p_logits.shape):
            raise ValueError(
                f"Logit shape mismatch at depth {d_idx + 1}: draft {tuple(q_logits.shape)} vs "
                f"target {tuple(p_logits.shape)}"
            )
        if q_logits.ndim != 3:
            raise ValueError(f"Expected 3D logits [B, L, V] at depth {d_idx + 1}, got {tuple(q_logits.shape)}")

        q_fp32 = q_logits.float()
        p_fp32 = p_logits.detach().float()

        log_q_full = F.log_softmax(q_fp32, dim=-1)
        if sampler_transform is None:
            log_p_full = F.log_softmax(p_fp32, dim=-1)
            q_prob = log_q_full.exp()
            p_prob = log_p_full.exp()
            kl_tok = (p_prob * (log_p_full - log_q_full)).sum(dim=-1).clamp_min(0.0)
        else:
            q_prob = sampler_transform(q_fp32).float()
            p_prob = sampler_transform(p_fp32).detach().float()
            log_p_safe = torch.where(p_prob > 0.0, p_prob.clamp_min(1e-30).log(), torch.zeros_like(p_prob))
            # Use full log_softmax(q) for KL so modes truncated out of q still receive finite recovery gradients.
            kl_tok = torch.where(
                p_prob > 0.0,
                p_prob * (log_p_safe - log_q_full),
                torch.zeros_like(p_prob),
            ).sum(dim=-1).clamp_min(0.0)

        diff = q_prob - p_prob
        # Exact unsmoothed T=1.0 TV distance: 0.5 * ||p - q||_1 in [0, 1].
        exact_tv_tok = 0.5 * diff.abs().sum(dim=-1)
        if tv_smooth_eps > 0.0:
            eps_f = float(tv_smooth_eps)
            smooth_tv_tok = 0.5 * (torch.sqrt(diff * diff + eps_f * eps_f) - eps_f).sum(dim=-1)
        else:
            smooth_tv_tok = exact_tv_tok

        # Target probability mass placed on tokens where draft assigns negligible probability (< threshold).
        tail_mask = (q_prob.detach() < float(draft_tail_threshold)).to(dtype=torch.float32)
        tail_mass_tok = (p_prob * tail_mask).sum(dim=-1)

        mask = None if valid_masks_by_depth is None else valid_masks_by_depth[d_idx]
        if mask is not None:
            m_f = mask.to(device=device, dtype=torch.float32)
            denom = m_f.sum().clamp_min(1.0)
            tv_d = (smooth_tv_tok * m_f).sum() / denom
            exact_tv_d = (exact_tv_tok * m_f).sum() / denom
            kl_d = (kl_tok * m_f).sum() / denom
            tail_d = float(((tail_mass_tok * m_f).sum() / denom).detach().item())
        else:
            tv_d = smooth_tv_tok.mean()
            exact_tv_d = exact_tv_tok.mean()
            kl_d = kl_tok.mean()
            tail_d = float(tail_mass_tok.mean().detach().item())

        exact_tv_val = float(exact_tv_d.detach().item())
        alpha_d = max(0.0, min(1.0, 1.0 - exact_tv_val))

        w_d = float(gamma**d_idx) * (prefix_survival if use_survival_weighting else 1.0)
        weight_sum += w_d
        prefix_survival *= alpha_d

        tv_acc = tv_acc + w_d * tv_d
        exact_tv_acc = exact_tv_acc + w_d * exact_tv_d
        kl_acc = kl_acc + w_d * kl_d

        per_depth_tv.append(float(tv_d.detach().item()))
        per_depth_exact_tv.append(exact_tv_val)
        per_depth_kl.append(float(kl_d.detach().item()))
        per_depth_alpha.append(alpha_d)
        per_depth_weights.append(w_d)
        per_depth_tail_mass.append(tail_d)

    if normalize_depth_weights and weight_sum > 0.0:
        tv_loss = tv_acc / weight_sum
        exact_tv_loss = exact_tv_acc / weight_sum
        kl_loss = kl_acc / weight_sum
    else:
        tv_loss = tv_acc
        exact_tv_loss = exact_tv_acc
        kl_loss = kl_acc

    total_loss = float(tv_weight) * tv_loss + float(kl_weight) * kl_loss

    surv = 1.0
    exp_accepted_draft = 0.0
    for a in per_depth_alpha:
        surv *= a
        exp_accepted_draft += surv
    exp_tokens = 1.0 + exp_accepted_draft

    return DraftLossOutput(
        total_loss=total_loss,
        tv_loss=tv_loss,
        exact_tv_loss=exact_tv_loss,
        kl_loss=kl_loss,
        per_depth_tv=per_depth_tv,
        per_depth_exact_tv=per_depth_exact_tv,
        per_depth_kl=per_depth_kl,
        per_depth_alpha=per_depth_alpha,
        per_depth_weights=per_depth_weights,
        per_depth_target_mass_on_draft_tail=per_depth_tail_mass,
        mean_target_mass_on_draft_tail=float(sum(per_depth_tail_mass) / max(len(per_depth_tail_mass), 1)),
        expected_tokens_per_step=exp_tokens,
    )


@dataclass
class AcceptanceEvalResult:
    """Multi-step ``T = 1.0`` speculative acceptance evaluation summary."""

    temperature: float
    num_steps: int
    per_position_alpha: dict[str, float]
    per_position_exact_tv: dict[str, float]
    per_position_target_mass_on_draft_tail: dict[str, float]
    mean_target_mass_on_draft_tail: float
    survival_probs: list[float]
    mean_accepted_draft_tokens: float
    mean_tokens_per_step: float
    mc_mean_tokens_per_step: float | None
    target_tau_range: tuple[float, float] = (TARGET_TAU_MIN, TARGET_TAU_MAX)
    meets_target_floor: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def evaluate_t1_multistep_acceptance(
    draft_logits_by_depth: Sequence[torch.Tensor],
    target_logits_by_depth: Sequence[torch.Tensor],
    *,
    temperature: float = PRODUCTION_TEMPERATURE,
    sampler_transform: SamplerTransform | None = None,
    draft_tail_threshold: float = DEFAULT_DRAFT_TAIL_THRESHOLD,
    valid_masks_by_depth: Sequence[torch.Tensor | None] | None = None,
    mc_trials: int = 0,
    mc_seed: int = 20261223,
    target_tau_range: tuple[float, float] = (TARGET_TAU_MIN, TARGET_TAU_MAX),
) -> AcceptanceEvalResult:
    """Evaluate exact ``T = 1.0`` per-position acceptance ``alpha_1..alpha_K`` and ``E[tau]``.

    Computes:
    - Exact analytical per-position acceptance ``alpha_d = E[sum_v min(p(v), q(v))] = 1 - E[TV(p, q)]``
      for ``d = 1..K`` on the serving distribution (optionally transformed by ``sampler_transform``).
    - Exact per-position unsmoothed TV and ``target_mass_on_draft_tail``.
    - Chain survival ``S_k = prod_{d=1}^k alpha_d`` and exact expected mean accepted tokens per
      verify step ``E[tau] = 1 + sum_{k=1}^K S_k``.
    - Optional Monte Carlo Leviathan rejection-sampling check (when ``mc_trials > 0``) at ``T = 1.0``.
    """
    assert_production_temperature(temperature)
    num_steps = len(draft_logits_by_depth)
    if num_steps == 0 or num_steps != len(target_logits_by_depth):
        raise ValueError(
            f"Expected non-empty equal-length logit lists, got {num_steps} and {len(target_logits_by_depth)}"
        )

    alpha_list: list[float] = []
    per_pos_alpha: dict[str, float] = {}
    per_pos_exact_tv: dict[str, float] = {}
    per_pos_tail: dict[str, float] = {}
    q_probs_flat: list[torch.Tensor] = []
    p_probs_flat: list[torch.Tensor] = []

    for d_idx, (q_logits, p_logits) in enumerate(zip(draft_logits_by_depth, target_logits_by_depth)):
        if tuple(q_logits.shape) != tuple(p_logits.shape):
            raise ValueError(
                f"Shape mismatch at depth {d_idx + 1}: {tuple(q_logits.shape)} vs {tuple(p_logits.shape)}"
            )
        if sampler_transform is None:
            q_prob = F.softmax(q_logits.float(), dim=-1)
            p_prob = F.softmax(p_logits.float(), dim=-1)
        else:
            q_prob = sampler_transform(q_logits.float()).float()
            p_prob = sampler_transform(p_logits.float()).float()

        # Exact identity: sum_v min(p, q) == 1 - 0.5 * ||p - q||_1.
        accept_tok = torch.minimum(p_prob, q_prob).sum(dim=-1).clamp(0.0, 1.0)
        exact_tv_tok = 0.5 * (p_prob - q_prob).abs().sum(dim=-1)
        tail_mass_tok = (p_prob * (q_prob < float(draft_tail_threshold)).to(dtype=torch.float32)).sum(dim=-1)

        mask = None if valid_masks_by_depth is None else valid_masks_by_depth[d_idx]
        if mask is not None:
            m_f = mask.to(device=accept_tok.device, dtype=torch.float32)
            denom = m_f.sum().clamp_min(1.0)
            alpha_d = float(((accept_tok * m_f).sum() / denom).item())
            exact_tv_d = float(((exact_tv_tok * m_f).sum() / denom).item())
            tail_d = float(((tail_mass_tok * m_f).sum() / denom).item())
            if mc_trials > 0:
                valid_bool = mask.to(device=q_prob.device, dtype=torch.bool)
                q_probs_flat.append(q_prob[valid_bool])
                p_probs_flat.append(p_prob[valid_bool])
        else:
            alpha_d = float(accept_tok.mean().item())
            exact_tv_d = float(exact_tv_tok.mean().item())
            tail_d = float(tail_mass_tok.mean().item())
            if mc_trials > 0:
                q_probs_flat.append(q_prob.reshape(-1, q_prob.shape[-1]))
                p_probs_flat.append(p_prob.reshape(-1, p_prob.shape[-1]))

        alpha_list.append(alpha_d)
        per_pos_alpha[f"alpha_{d_idx + 1}"] = alpha_d
        per_pos_exact_tv[f"tv_{d_idx + 1}"] = exact_tv_d
        per_pos_tail[f"tail_mass_{d_idx + 1}"] = tail_d

    survival: list[float] = []
    prod = 1.0
    for a in alpha_list:
        prod *= a
        survival.append(prod)
    mean_accepted_draft = float(sum(survival))
    mean_tokens_per_step = 1.0 + mean_accepted_draft

    mc_mean_tau: float | None = None
    if mc_trials > 0:
        min_rows = min(int(t.shape[0]) for t in q_probs_flat)
        if min_rows > 0:
            dev = q_probs_flat[0].device
            gen = torch.Generator(device=dev).manual_seed(int(mc_seed))
            total_committed = 0.0
            for _ in range(int(mc_trials)):
                alive = torch.ones((min_rows,), dtype=torch.bool, device=dev)
                accepted = torch.zeros((min_rows,), dtype=torch.float32, device=dev)
                for d_idx in range(num_steps):
                    qd = q_probs_flat[d_idx][:min_rows]
                    pd = p_probs_flat[d_idx][:min_rows]
                    sampled = torch.multinomial(qd, num_samples=1, generator=gen).squeeze(-1)
                    q_s = qd.gather(1, sampled.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
                    p_s = pd.gather(1, sampled.unsqueeze(-1)).squeeze(-1)
                    accept_ratio = (p_s / q_s).clamp(0.0, 1.0)
                    u = torch.rand((min_rows,), dtype=torch.float32, device=dev, generator=gen)
                    step_ok = alive & (u <= accept_ratio)
                    accepted = accepted + step_ok.to(dtype=torch.float32)
                    alive = step_ok
                total_committed += float((1.0 + accepted).mean().item())
            mc_mean_tau = total_committed / float(mc_trials)

    return AcceptanceEvalResult(
        temperature=PRODUCTION_TEMPERATURE,
        num_steps=num_steps,
        per_position_alpha=per_pos_alpha,
        per_position_exact_tv=per_pos_exact_tv,
        per_position_target_mass_on_draft_tail=per_pos_tail,
        mean_target_mass_on_draft_tail=float(sum(per_pos_tail.values()) / max(len(per_pos_tail), 1)),
        survival_probs=survival,
        mean_accepted_draft_tokens=mean_accepted_draft,
        mean_tokens_per_step=mean_tokens_per_step,
        mc_mean_tokens_per_step=mc_mean_tau,
        target_tau_range=target_tau_range,
        meets_target_floor=mean_tokens_per_step >= float(target_tau_range[0]),
    )


class LocalSparkMTPDraftModule(nn.Module):
    """Composable MTP-7 draft module combining optional frozen/base MTP core with ``MTPDAdapterBank``.

    Wraps an arbitrary native DS41 MTP transition callable (or lightweight built-in residual
    transition for standalone / synthetic tests), applies ``MTPDAdapterBank.apply_pre_mtp0`` at the
    ``pre_mtp0`` GlobalKVTap placement, runs the MTP transition, applies step-indexed
    ``MTPDAdapterBank.apply_mtp_hidden``, and projects to vocabulary logits through the frozen
    quantized target LM head.
    """

    def __init__(
        self,
        adapter_bank: MTPDAdapterBank,
        frozen_lm_head: nn.Module,
        *,
        mtp_core: Callable[[torch.Tensor, torch.Tensor | None, int], torch.Tensor] | None = None,
        embed_fusion: nn.Module | None = None,
    ) -> None:
        super().__init__()
        assert_target_frozen(frozen_lm_head, name="frozen_lm_head")
        self.adapter_bank = adapter_bank
        self.frozen_lm_head = frozen_lm_head
        self.mtp_core = mtp_core
        self.embed_fusion = embed_fusion

    def step_forward(
        self,
        h_in: torch.Tensor,
        step: int,
        *,
        token_embeds: torch.Tensor | None = None,
        tap_delta: torch.Tensor | None = None,
        base_norm_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one draft step ``d`` and return ``(next_draft_hidden, draft_logits)``."""
        h_pre = self.adapter_bank.apply_pre_mtp0(h_in, step, tap_delta=tap_delta)
        if self.mtp_core is not None:
            h_core = self.mtp_core(h_pre, token_embeds, step)
        elif self.embed_fusion is not None and token_embeds is not None:
            h_core = h_pre + self.embed_fusion(token_embeds)
        elif token_embeds is not None:
            h_core = h_pre + token_embeds.to(dtype=h_pre.dtype)
        else:
            h_core = h_pre

        h_draft = self.adapter_bank.apply_mtp_hidden(h_core, step, base_norm_weight=base_norm_weight)
        logits = self.frozen_lm_head(h_draft)
        return h_draft, logits


@dataclass
class HSMHSGDConfig:
    """Hyperparameters and invariants for Post-QAD HSM + HSGD + MTP-D draft alignment."""

    num_steps: int = DEFAULT_NUM_DRAFT_STEPS
    gamma: float = 0.85
    kl_weight: float = 0.1
    kl_warmup_steps: int = 0
    kl_warmup_weight: float = 1.0
    tv_smooth_eps_start: float = 1e-4
    tv_smooth_eps_end: float = 1e-6
    tv_eps_anneal_steps: int = 0
    use_survival_weighting: bool = True
    normalize_depth_weights: bool = False
    temperature: float = PRODUCTION_TEMPERATURE
    top_p: float = 1.0
    top_k: int = 0
    draft_tail_threshold: float = DEFAULT_DRAFT_TAIL_THRESHOLD
    data_split: str = REQUIRED_DRAFT_SPLIT
    hsm_p_mix_min: float = 0.25
    hsm_p_mix_max: float = 0.75
    hsm_soft_mix: bool = False
    hsm_detach_cached_prior: bool = True
    hsgd_p_detach_hidden: float = 0.5
    hsgd_p_detach_embed: float = 0.25
    hsgd_early_depth_boost: float = 0.15
    hsgd_early_depth_cutoff: int = 2
    lr: float = 5e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip_norm: float = 1.0
    max_vram_mib: float = 15.0
    target_tau_range: tuple[float, float] = (TARGET_TAU_MIN, TARGET_TAU_MAX)
    student_artifact_sha256: str | None = None
    codec_lock_sha256: str | None = None

    def __post_init__(self) -> None:
        assert_production_temperature(self.temperature)
        assert_draft_split(self.data_split)
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must lie in (0, 1], got {self.gamma}")
        if self.kl_weight < 0.0 or self.kl_warmup_weight < 0.0:
            raise ValueError("kl weights must be >= 0")
        if self.kl_warmup_steps < 0 or self.tv_eps_anneal_steps < 0:
            raise ValueError("kl_warmup_steps and tv_eps_anneal_steps must be >= 0")
        if self.tv_smooth_eps_start < 0.0 or self.tv_smooth_eps_end < 0.0:
            raise ValueError("tv_smooth_eps bounds must be >= 0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must lie in (0, 1], got {self.top_p}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.grad_clip_norm <= 0.0:
            raise ValueError(f"grad_clip_norm must be > 0, got {self.grad_clip_norm}")
        if self.student_artifact_sha256 is not None:
            validate_sha256_hex(self.student_artifact_sha256, field_name="student_artifact_sha256")
        if self.codec_lock_sha256 is not None:
            validate_sha256_hex(self.codec_lock_sha256, field_name="codec_lock_sha256")


@dataclass
class DraftTrainStepMetrics:
    """Per-step training diagnostics from ``HSMHSGDDraftAligner.train_step``."""

    step: int
    total_loss: float
    tv_loss: float
    exact_tv_loss: float
    kl_loss: float
    scheduled_tv_weight: float
    scheduled_kl_weight: float
    scheduled_tv_smooth_eps: float
    grad_norm: float
    expected_tokens_per_step: float
    mean_target_mass_on_draft_tail: float
    per_depth_alpha: list[float]
    per_depth_tv: list[float]
    per_depth_exact_tv: list[float]
    per_depth_weights: list[float]
    per_depth_target_mass_on_draft_tail: list[float]
    per_depth_hsm_fraction: list[float]
    per_depth_hsgd_hidden_fraction: list[float]
    adapter_vram_mib: float


class HSMHSGDDraftAligner:
    """Post-QAD LocalSpark v4 / MTP-7 draft alignment trainer using HSM + HSGD + MTP-D.

    Operates strictly after final target QAD on frozen quantized target hidden states and target
    logits drawn from ``P_DRAFT``. Unrolls draft depths ``d = 1..K`` (default ``K = 7``):
    - Aligns clean backbone states ``h^(0)_t`` and prior-step cached draft states ``h_hat^(d-1)_t``
      to the exact same target position ``t`` via ``HiddenStateMixer``.
    - Applies ``HiddenStateGradientDetach`` to hidden and embedding pathways without altering
      forward outputs.
    - Minimizes KL warm-start -> smoothed FP32 ``T = 1.0`` Total-Variation acceptance loss with
      cumulative prefix survival weighting and optional serving sampler matching (``top_p``/``top_k``),
      while always logging exact unsmoothed ``T = 1.0`` TV and target mass on draft-tail tokens.
    """

    def __init__(
        self,
        draft_module: LocalSparkMTPDraftModule,
        cfg: HSMHSGDConfig | None = None,
        *,
        frozen_target_backbone: nn.Module | None = None,
        sampler_transform: SamplerTransform | None = None,
        extra_trainable_params: Sequence[nn.Parameter] = (),
    ) -> None:
        self.cfg = cfg if cfg is not None else HSMHSGDConfig()
        assert_production_temperature(self.cfg.temperature)
        assert_draft_split(self.cfg.data_split)
        assert_target_frozen(draft_module.frozen_lm_head, name="frozen_lm_head")
        if frozen_target_backbone is not None:
            assert_target_frozen(frozen_target_backbone, name="frozen_target_backbone")

        self.draft_module = draft_module
        self.frozen_target_backbone = frozen_target_backbone
        self.adapter_vram_mib = self.draft_module.adapter_bank.assert_vram_budget(self.cfg.max_vram_mib)

        if sampler_transform is not None:
            self.sampler_transform: SamplerTransform | None = sampler_transform
        elif self.cfg.top_p < 1.0 or self.cfg.top_k > 0:
            self.sampler_transform = make_serving_sampler_transform(
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                top_k=self.cfg.top_k,
            )
        else:
            self.sampler_transform = None

        self.hsm = HiddenStateMixer(
            num_steps=self.cfg.num_steps,
            p_mix_min=self.cfg.hsm_p_mix_min,
            p_mix_max=self.cfg.hsm_p_mix_max,
            soft_mix=self.cfg.hsm_soft_mix,
            detach_cached_prior=self.cfg.hsm_detach_cached_prior,
        )
        self.hsgd = HiddenStateGradientDetach(
            p_detach_hidden=self.cfg.hsgd_p_detach_hidden,
            p_detach_embed=self.cfg.hsgd_p_detach_embed,
            early_depth_boost=self.cfg.hsgd_early_depth_boost,
            early_depth_cutoff=self.cfg.hsgd_early_depth_cutoff,
        )

        trainable: list[nn.Parameter] = [p for p in self.draft_module.adapter_bank.parameters() if p.requires_grad]
        for p in extra_trainable_params:
            if p.requires_grad and all(p is not q for q in trainable):
                trainable.append(p)
        if not trainable:
            raise ValueError("HSMHSGDDraftAligner requires at least one trainable draft parameter")
        self.trainable_params = trainable

        self.optimizer = torch.optim.AdamW(
            self.trainable_params,
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            betas=self.cfg.betas,
        )
        self.global_step = 0

    def unroll_multistep(
        self,
        clean_target_hidden: torch.Tensor,
        *,
        token_embeds: torch.Tensor | None = None,
        tap_deltas: torch.Tensor | None = None,
        training: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Unroll ``d = 1..K`` with aligned HSM mixing and HSGD gradient detaching.

        Position alignment invariant for sequence length ``S`` (with ``S > K``):
        - Depth ``d = 1`` reads clean target state ``h^(0)`` at positions ``0 .. S - 2`` and next-token
          embeddings ``e`` at positions ``1 .. S - 1``, outputting draft state ``h_hat^(1)`` and draft
          logits aligned to target positions ``1 .. S - 1``.
        - Depth ``d >= 2`` reads input hidden states at positions ``d - 1 .. S - 2``:
          ``clean_slice = h^(0)[:, d - 1 : S - 1]`` and ``prior_slice = h_hat^(d - 1)[:, :-1]``, both
          representing target positions ``d - 1 .. S - 2`` identically. Pairing with embeddings
          ``e[:, d : S]`` advances to output draft state ``h_hat^(d)`` aligned to target positions
          ``d .. S - 1``.
        """
        if clean_target_hidden.ndim != 3:
            raise ValueError(
                f"clean_target_hidden must have shape [B, S, H], got {tuple(clean_target_hidden.shape)}"
            )
        bsz, seq_len, hidden = clean_target_hidden.shape
        k_steps = self.cfg.num_steps
        if seq_len <= k_steps:
            raise ValueError(f"Sequence length S={seq_len} must exceed num_steps={k_steps}")
        if token_embeds is not None and tuple(token_embeds.shape) != (bsz, seq_len, hidden):
            raise ValueError(
                f"token_embeds shape {tuple(token_embeds.shape)} must match clean_target_hidden {(bsz, seq_len, hidden)}"
            )
        if tap_deltas is not None and tuple(tap_deltas.shape) != (bsz, seq_len, hidden):
            raise ValueError(
                f"tap_deltas shape {tuple(tap_deltas.shape)} must match clean_target_hidden {(bsz, seq_len, hidden)}"
            )

        self.hsm.train(training)
        self.hsgd.train(training)

        draft_logits_by_depth: list[torch.Tensor] = []
        draft_hiddens_by_depth: list[torch.Tensor] = []
        hsm_masks: list[torch.Tensor] = []
        hsm_fractions: list[float] = []
        hsgd_hidden_masks: list[torch.Tensor] = []
        hsgd_hidden_fractions: list[float] = []

        prior_draft_aligned: torch.Tensor | None = None
        for d in range(1, k_steps + 1):
            # Input hidden states sit at positions [d - 1 .. S - 2]; embeddings and output targets
            # sit at positions [d .. S - 1] (length S - d).
            in_start = d - 1
            in_end = seq_len - 1
            out_start = d
            clean_slice = clean_target_hidden[:, in_start:in_end, :]
            prior_slice = None if prior_draft_aligned is None else prior_draft_aligned[:, :-1, :]

            mix_out = self.hsm(
                clean_slice,
                prior_slice,
                depth=d,
                generator=generator,
            )
            emb_slice = None if token_embeds is None else token_embeds[:, out_start:seq_len, :]
            tap_slice = None if tap_deltas is None else tap_deltas[:, in_start:in_end, :]

            h_gated, emb_gated, h_detach_mask, _ = self.hsgd(
                mix_out.mixed_hidden,
                emb_slice,
                depth=d,
                generator=generator,
            )

            h_draft, logits_d = self.draft_module.step_forward(
                h_gated,
                step=d,
                token_embeds=emb_gated,
                tap_delta=tap_slice,
            )
            draft_logits_by_depth.append(logits_d)
            draft_hiddens_by_depth.append(h_draft)
            hsm_masks.append(mix_out.mix_mask)
            hsm_fractions.append(mix_out.draft_fraction)
            hsgd_hidden_masks.append(h_detach_mask)
            hsgd_hidden_fractions.append(float(h_detach_mask.float().mean().item()))

            # h_draft sits at target positions [d .. S - 1]. For next step d+1 (inputs [d .. S - 2]),
            # prior_draft_aligned[:, :-1, :] aligns one-to-one with clean_target_hidden[:, d : S - 1].
            prior_draft_aligned = h_draft.detach() if self.cfg.hsm_detach_cached_prior else h_draft

        return {
            "draft_logits_by_depth": draft_logits_by_depth,
            "draft_hiddens_by_depth": draft_hiddens_by_depth,
            "hsm_masks": hsm_masks,
            "hsm_fractions": hsm_fractions,
            "hsgd_hidden_masks": hsgd_hidden_masks,
            "hsgd_hidden_fractions": hsgd_hidden_fractions,
        }

    def align_target_logits(self, full_target_logits: torch.Tensor) -> list[torch.Tensor]:
        """Slice frozen quantized target logits ``[B, S, V]`` to align with depths ``d = 1..K``."""
        if full_target_logits.ndim != 3:
            raise ValueError(f"Expected 3D full_target_logits [B, S, V], got {tuple(full_target_logits.shape)}")
        seq_len = int(full_target_logits.shape[1])
        k_steps = self.cfg.num_steps
        if seq_len <= k_steps:
            raise ValueError(f"Sequence length S={seq_len} must exceed num_steps={k_steps}")
        # Depth d outputs draft state at positions [d .. S - 1], matching target logits at [d .. S - 1].
        return [full_target_logits[:, d:seq_len, :].detach() for d in range(1, k_steps + 1)]

    def train_step(
        self,
        clean_target_hidden: torch.Tensor,
        target_logits: torch.Tensor | Sequence[torch.Tensor],
        *,
        token_embeds: torch.Tensor | None = None,
        tap_deltas: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        split_name: str = REQUIRED_DRAFT_SPLIT,
        generator: torch.Generator | None = None,
    ) -> DraftTrainStepMetrics:
        """Execute one post-QAD HSM + HSGD + MTP-D optimization step at ``T = 1.0``."""
        assert_draft_split(split_name)
        assert_target_frozen(self.draft_module.frozen_lm_head, name="frozen_lm_head")
        if self.frozen_target_backbone is not None:
            assert_target_frozen(self.frozen_target_backbone, name="frozen_target_backbone")

        self.draft_module.adapter_bank.train()
        self.optimizer.zero_grad(set_to_none=True)

        unroll = self.unroll_multistep(
            clean_target_hidden.detach(),
            token_embeds=None if token_embeds is None else token_embeds.detach(),
            tap_deltas=None if tap_deltas is None else tap_deltas.detach(),
            training=True,
            generator=generator,
        )

        if isinstance(target_logits, torch.Tensor):
            aligned_targets = self.align_target_logits(target_logits)
        else:
            aligned_targets = [t.detach() for t in target_logits]

        aligned_masks: list[torch.Tensor | None] | None = None
        if valid_mask is not None:
            seq_len = int(clean_target_hidden.shape[1])
            aligned_masks = [valid_mask[:, d:seq_len] for d in range(1, self.cfg.num_steps + 1)]

        sched = anneal_tv_kl_schedule(
            self.global_step,
            kl_warmup_steps=self.cfg.kl_warmup_steps,
            kl_warmup_weight=self.cfg.kl_warmup_weight,
            kl_final_weight=self.cfg.kl_weight,
            tv_smooth_eps_start=self.cfg.tv_smooth_eps_start,
            tv_smooth_eps_end=self.cfg.tv_smooth_eps_end,
            tv_eps_anneal_steps=self.cfg.tv_eps_anneal_steps,
        )

        loss_out = compute_t1_tv_kl_loss(
            unroll["draft_logits_by_depth"],
            aligned_targets,
            gamma=self.cfg.gamma,
            tv_weight=sched.tv_weight,
            kl_weight=sched.kl_weight,
            tv_smooth_eps=sched.tv_smooth_eps,
            use_survival_weighting=self.cfg.use_survival_weighting,
            temperature=self.cfg.temperature,
            sampler_transform=self.sampler_transform,
            draft_tail_threshold=self.cfg.draft_tail_threshold,
            valid_masks_by_depth=aligned_masks,
            normalize_depth_weights=self.cfg.normalize_depth_weights,
        )

        loss_out.total_loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.trainable_params, max_norm=self.cfg.grad_clip_norm).item()
        )
        self.optimizer.step()
        self.global_step += 1

        return DraftTrainStepMetrics(
            step=self.global_step,
            total_loss=float(loss_out.total_loss.detach().item()),
            tv_loss=float(loss_out.tv_loss.detach().item()),
            exact_tv_loss=float(loss_out.exact_tv_loss.detach().item()),
            kl_loss=float(loss_out.kl_loss.detach().item()),
            scheduled_tv_weight=sched.tv_weight,
            scheduled_kl_weight=sched.kl_weight,
            scheduled_tv_smooth_eps=sched.tv_smooth_eps,
            grad_norm=grad_norm,
            expected_tokens_per_step=loss_out.expected_tokens_per_step,
            mean_target_mass_on_draft_tail=loss_out.mean_target_mass_on_draft_tail,
            per_depth_alpha=loss_out.per_depth_alpha,
            per_depth_tv=loss_out.per_depth_tv,
            per_depth_exact_tv=loss_out.per_depth_exact_tv,
            per_depth_weights=loss_out.per_depth_weights,
            per_depth_target_mass_on_draft_tail=loss_out.per_depth_target_mass_on_draft_tail,
            per_depth_hsm_fraction=unroll["hsm_fractions"],
            per_depth_hsgd_hidden_fraction=unroll["hsgd_hidden_fractions"],
            adapter_vram_mib=self.draft_module.adapter_bank.vram_mib(),
        )

    @torch.no_grad()
    def evaluate(
        self,
        clean_target_hidden: torch.Tensor,
        target_logits: torch.Tensor | Sequence[torch.Tensor],
        *,
        token_embeds: torch.Tensor | None = None,
        tap_deltas: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        mc_trials: int = 0,
        mc_seed: int = 20261223,
    ) -> AcceptanceEvalResult:
        """Evaluate autoregressive ``d = 1..K`` multi-step acceptance at production ``T = 1.0``."""
        self.draft_module.adapter_bank.eval()
        unroll = self.unroll_multistep(
            clean_target_hidden,
            token_embeds=token_embeds,
            tap_deltas=tap_deltas,
            training=False,
        )
        if isinstance(target_logits, torch.Tensor):
            aligned_targets = self.align_target_logits(target_logits)
        else:
            aligned_targets = list(target_logits)

        aligned_masks: list[torch.Tensor | None] | None = None
        if valid_mask is not None:
            seq_len = int(clean_target_hidden.shape[1])
            aligned_masks = [valid_mask[:, d:seq_len] for d in range(1, self.cfg.num_steps + 1)]

        return evaluate_t1_multistep_acceptance(
            unroll["draft_logits_by_depth"],
            aligned_targets,
            temperature=self.cfg.temperature,
            sampler_transform=self.sampler_transform,
            draft_tail_threshold=self.cfg.draft_tail_threshold,
            valid_masks_by_depth=aligned_masks,
            mc_trials=mc_trials,
            mc_seed=mc_seed,
            target_tau_range=self.cfg.target_tau_range,
        )

    def save_checkpoint(
        self,
        output_dir: str | Path,
        *,
        student_artifact_sha256: str | None = None,
        codec_lock_sha256: str | None = None,
        global_kv_tap_state: Mapping[str, torch.Tensor] | None = None,
        extra_heads_state: Mapping[str, torch.Tensor] | None = None,
        eval_result: AcceptanceEvalResult | None = None,
    ) -> dict[str, Any]:
        """Export LocalSpark v4 compatible adapters with mandatory student/codec hash bindings."""
        eff_student_sha = (
            student_artifact_sha256 if student_artifact_sha256 is not None else self.cfg.student_artifact_sha256
        )
        eff_codec_sha = codec_lock_sha256 if codec_lock_sha256 is not None else self.cfg.codec_lock_sha256
        if eff_student_sha is None or eff_codec_sha is None:
            raise ValueError(
                "save_checkpoint requires student_artifact_sha256 and codec_lock_sha256 "
                "(pass explicitly or configure on HSMHSGDConfig)"
            )
        eff_student_sha = validate_sha256_hex(eff_student_sha, field_name="student_artifact_sha256")
        eff_codec_sha = validate_sha256_hex(eff_codec_sha, field_name="codec_lock_sha256")

        out_path = Path(output_dir)
        manifest = self.draft_module.adapter_bank.export_localspark_v4_checkpoint(
            out_path,
            student_artifact_sha256=eff_student_sha,
            codec_lock_sha256=eff_codec_sha,
            global_kv_tap_state=global_kv_tap_state,
            extra_heads_state=extra_heads_state,
            metadata={
                "alignment_method": "hsm_hsgd_mtp_d",
                "data_split": self.cfg.data_split,
                "temperature": f"{self.cfg.temperature:.1f}",
                "global_step": str(self.global_step),
            },
        )
        train_state: dict[str, Any] = {
            "schema_version": TRELLISMX_V2_SCHEMA_VERSION,
            "codec": TRELLISMX_V2_CODEC_LABEL,
            "student_artifact_sha256": eff_student_sha,
            "codec_lock_sha256": eff_codec_sha,
            "step": self.global_step,
            "data_split": self.cfg.data_split,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "top_k": self.cfg.top_k,
            "tap_placement": self.draft_module.adapter_bank.cfg.tap_placement,
            "tap_stage_idx": self.draft_module.adapter_bank.cfg.tap_stage_idx,
            "adapter_vram_mib": self.draft_module.adapter_bank.vram_mib(),
            "config": asdict(self.cfg),
            "eval_result": None if eval_result is None else eval_result.to_dict(),
        }
        (out_path / "train_state.json").write_text(json.dumps(train_state, indent=2) + "\n", encoding="utf-8")
        return manifest
