# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Quantitative simulator and decision table for marginal-cost speculative
verification length scheduling on ``procedural-npk2`` (2.445 bpw, TP=2 SM120).

Models expected distinct routed expert activations across ``E=384, top_k=6``,
per-round latency across concurrency ``C in {1, 2, 4, 8, 16, 32}`` and
per-token acceptance rates ``p in [0.60, 0.85]``, and compares dynamic
marginal-cost width selection ``k* in [1..7]`` against static ``k=7`` and
Hybrid ``DCP=2`` low-concurrency mirroring (``C <= 2``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math


CONCURRENCY_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
ACCEPT_RATE_GRID: tuple[float, ...] = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
VERIFY_K_GRID: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)


@dataclass(frozen=True, slots=True)
class HardwareVerifyProfile:
    """Calibrated TP=2 RTX PRO 6000 Blackwell (SM120) verification timing model.

    Default constants reflect DeepSeek-V4.1-Flash-1214 (40 layers, 384 routed experts,
    top_k=6, H=5120, I_tp2=1152) at 2.445 bpw ``procedural-npk2`` on 2x 96 GB SM120
    (effective GDDR7 bandwidth ~1,550 GB/s/GPU, ~5.16 MiB/expert/GPU + s0 epilogue).
    """

    num_layers: int = 40
    num_experts: int = 384
    top_k: int = 6
    expert_bytes_per_gpu: int = 5_408_119  # 17,694,720 * 2.445 / 8 + 7,424 * 2 B (s0)
    effective_gddr7_gbps: float = 1550.0
    # Fixed per-round base latency (ms): dense MLA + shared expert + norms + TP2 PCIe AR + launch.
    base_fixed_ms: float = 4.10
    # Additional cross-rank DCP=2 attention LSE sync penalty when pages are distributed.
    dcp2_sync_penalty_ms: float = 1.35
    # Incremental per-token compute/activation/router/dense cost (ms / token).
    per_token_compute_ms: float = 0.024
    # Incremental per-request KV attention scan cost (ms / active request at moderate context).
    per_request_kv_ms: float = 0.085
    # MTP-7 / LocalSpark v4 sequential draft emission cost per draft step (base + per-request slope).
    draft_step_base_ms: float = 0.22
    draft_step_per_req_ms: float = 0.028
    # Hybrid DCP=2 mirroring threshold: C <= threshold mirrors active session KV across ranks.
    hybrid_dcp2_mirror_max_c: int = 2
    # Zipf exponent for optional skewed routing (0.0 = uniform routing).
    zipf_alpha: float = 0.0

    @property
    def ms_per_new_expert_row(self) -> float:
        """GDDR7 read latency (ms) per newly activated distinct expert across all layers."""
        bytes_per_sec = self.effective_gddr7_gbps * 1e9
        total_bytes = self.num_layers * self.expert_bytes_per_gpu
        return (total_bytes / bytes_per_sec) * 1000.0


def expected_unique_experts(
    total_tokens: int,
    *,
    num_experts: int = 384,
    top_k: int = 6,
    zipf_alpha: float = 0.0,
) -> float:
    """Expected distinct routed experts activated in one layer by ``total_tokens`` rows."""
    if total_tokens <= 0:
        return 0.0
    if zipf_alpha <= 0.0:
        # Each token selects top_k distinct experts uniformly without replacement.
        miss_one = (num_experts - top_k) / num_experts
        return num_experts * (1.0 - (miss_one ** total_tokens))
    # Zipf-skewed per-expert marginal selection probability, clamped to <= 1.
    weights = [(rank + 1.0) ** (-zipf_alpha) for rank in range(num_experts)]
    z = sum(weights)
    probs = [min(1.0, top_k * w / z) for w in weights]
    return sum(1.0 - ((1.0 - p) ** total_tokens) for p in probs)


def expected_accepted_tokens(k: int, p_or_curve: float | Sequence[float]) -> float:
    """Expected committed tokens per request for verify width ``k`` drafts (``k + 1`` rows).

    Includes the guaranteed target token plus cumulative survival across ``k`` drafts.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0; got {k}")
    if isinstance(p_or_curve, (int, float)):
        p = float(p_or_curve)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"accept rate p must lie in [0, 1]; got {p}")
        total = 1.0
        surv = 1.0
        for _ in range(k):
            surv *= p
            total += surv
        return total
    curve = tuple(float(v) for v in p_or_curve)
    if len(curve) < k:
        raise ValueError(f"survival curve length ({len(curve)}) < k ({k})")
    return 1.0 + sum(curve[:k])


def survival_at_step(k: int, p_or_curve: float | Sequence[float]) -> float:
    """Marginal expected token gain Delta_G(k) = P_surv(k) of adding the k-th draft token."""
    if k <= 0:
        return 1.0
    if isinstance(p_or_curve, (int, float)):
        return float(p_or_curve) ** k
    return float(p_or_curve[k - 1])


def round_latency_breakdown(
    concurrency: int,
    k: int,
    profile: HardwareVerifyProfile,
    *,
    hybrid_dcp2_mirror: bool = True,
) -> tuple[float, float, float, float, float]:
    """Return ``(total_ms, expert_ms, fixed_plus_kv_ms, draft_ms, unique_experts)``."""
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1; got {concurrency}")
    if k < 0:
        raise ValueError(f"k must be >= 0; got {k}")
    total_tokens = concurrency * (k + 1)
    u_experts = expected_unique_experts(
        total_tokens,
        num_experts=profile.num_experts,
        top_k=profile.top_k,
        zipf_alpha=profile.zipf_alpha,
    )
    expert_ms = u_experts * profile.ms_per_new_expert_row
    mirrored = hybrid_dcp2_mirror and concurrency <= profile.hybrid_dcp2_mirror_max_c
    dcp_penalty = 0.0 if mirrored else profile.dcp2_sync_penalty_ms
    fixed_plus_kv_ms = (
        profile.base_fixed_ms
        + dcp_penalty
        + profile.per_request_kv_ms * concurrency
        + profile.per_token_compute_ms * total_tokens
    )
    draft_ms = (
        0.0
        if k == 0
        else k * (profile.draft_step_base_ms + profile.draft_step_per_req_ms * concurrency)
    )
    total_ms = fixed_plus_kv_ms + expert_ms + draft_ms
    return total_ms, expert_ms, fixed_plus_kv_ms, draft_ms, u_experts


@dataclass(frozen=True, slots=True)
class WidthEvaluation:
    """Simulated metrics for one ``(C, p, k)`` operating point."""

    concurrency: int
    k: int
    expected_tokens: float
    round_ms: float
    expert_ms: float
    draft_ms: float
    unique_experts: float
    delta_unique_experts: float
    marginal_gain_tokens: float
    marginal_cost_ms: float
    marginal_rate_tok_per_ms: float
    user_tps: float
    system_tps: float
    mirrored_dcp2: bool


@dataclass(frozen=True, slots=True)
class DecisionRow:
    """Optimal marginal-cost verification choice for one ``(C, p)`` cell."""

    concurrency: int
    accept_rate: float
    optimal_k: int
    marginal_rule_k: int
    expected_tokens: float
    round_ms: float
    user_tps: float
    system_tps: float
    static_k7_user_tps: float
    static_k7_system_tps: float
    speedup_vs_static_k7: float
    ms_per_new_expert_row: float
    delta_unique_experts_at_k: float
    mirrored_dcp2: bool


def evaluate_width_sweep(
    concurrency: int,
    p_or_curve: float | Sequence[float],
    profile: HardwareVerifyProfile = HardwareVerifyProfile(),
    *,
    k_values: Sequence[int] = VERIFY_K_GRID,
    hybrid_dcp2_mirror: bool = True,
) -> tuple[WidthEvaluation, ...]:
    """Evaluate all candidate verification widths ``k`` for ``(concurrency, p_or_curve)``."""
    results: list[WidthEvaluation] = []
    mirrored = hybrid_dcp2_mirror and concurrency <= profile.hybrid_dcp2_mirror_max_c
    prev_ms, _, _, _, prev_u = round_latency_breakdown(
        concurrency, 0, profile, hybrid_dcp2_mirror=hybrid_dcp2_mirror
    )
    for k in sorted(k_values):
        total_ms, expert_ms, _, draft_ms, u_exp = round_latency_breakdown(
            concurrency, k, profile, hybrid_dcp2_mirror=hybrid_dcp2_mirror
        )
        e_tok = expected_accepted_tokens(k, p_or_curve)
        m_gain = survival_at_step(k, p_or_curve)
        if k == 0:
            m_cost = total_ms
            d_u = u_exp
        else:
            prev_k_ms, _, _, _, prev_k_u = round_latency_breakdown(
                concurrency, k - 1, profile, hybrid_dcp2_mirror=hybrid_dcp2_mirror
            )
            m_cost = total_ms - prev_k_ms
            d_u = u_exp - prev_k_u
        m_rate = m_gain / m_cost if m_cost > 0.0 else math.inf
        user_tps = e_tok / (total_ms / 1000.0)
        system_tps = concurrency * user_tps
        results.append(
            WidthEvaluation(
                concurrency=concurrency,
                k=k,
                expected_tokens=e_tok,
                round_ms=total_ms,
                expert_ms=expert_ms,
                draft_ms=draft_ms,
                unique_experts=u_exp,
                delta_unique_experts=d_u,
                marginal_gain_tokens=m_gain,
                marginal_cost_ms=m_cost,
                marginal_rate_tok_per_ms=m_rate,
                user_tps=user_tps,
                system_tps=system_tps,
                mirrored_dcp2=mirrored,
            )
        )
        prev_ms, prev_u = total_ms, u_exp
    _ = (prev_ms, prev_u)
    return tuple(results)


def select_marginal_verify_width(
    concurrency: int,
    p_or_curve: float | Sequence[float],
    profile: HardwareVerifyProfile = HardwareVerifyProfile(),
    *,
    k_values: Sequence[int] = VERIFY_K_GRID,
    hybrid_dcp2_mirror: bool = True,
) -> tuple[int, int, tuple[WidthEvaluation, ...]]:
    """Return ``(exhaustive_optimal_k, marginal_stopping_k, sweep)``.

    Selection is restricted strictly to the AOT-compiled ``k_values`` buckets and uses
    only pre-sampling historical acceptance statistics (never current-round sampled
    draft token values or confidences) so ``T > 0`` rejection sampling remains unbiased
    and rank 0 can broadcast one agreed ``k`` across all TP ranks before launch.

    The marginal-cost rule advances across sorted compiled buckets whenever the marginal
    expected acceptance per incremental millisecond beats the active round's average
    token rate: ``Delta_G(k) / Delta_T(C, k) > E_tok(k_prev) / T(C, k_prev)``.
    """
    if not k_values or any(type(k) is not int or k < 1 for k in k_values):
        raise ValueError("k_values must be a non-empty sequence of positive AOT-compiled buckets")
    sweep = evaluate_width_sweep(
        concurrency,
        p_or_curve,
        profile,
        k_values=k_values,
        hybrid_dcp2_mirror=hybrid_dcp2_mirror,
    )
    by_k = {item.k: item for item in sweep}
    ordered_k = sorted(by_k)

    # Exact global maximum over k_values.
    best = max(sweep, key=lambda item: (item.system_tps, -item.k))

    # Online marginal-cost stepping rule starting from the smallest candidate k.
    chosen_k = ordered_k[0]
    for k in ordered_k[1:]:
        prev_item = by_k[chosen_k]
        cur_item = by_k[k]
        delta_gain = cur_item.expected_tokens - prev_item.expected_tokens
        delta_ms = cur_item.round_ms - prev_item.round_ms
        current_rate = prev_item.expected_tokens / prev_item.round_ms
        if delta_ms <= 0.0 or (delta_gain / delta_ms) > current_rate:
            chosen_k = k
        else:
            break

    return best.k, chosen_k, sweep


def build_decision_table(
    profile: HardwareVerifyProfile = HardwareVerifyProfile(),
    *,
    concurrencies: Sequence[int] = CONCURRENCY_GRID,
    accept_rates: Sequence[float] = ACCEPT_RATE_GRID,
    hybrid_dcp2_mirror: bool = True,
) -> tuple[DecisionRow, ...]:
    """Generate the full ``C x p`` marginal-cost verify-width decision table."""
    rows: list[DecisionRow] = []
    for c in concurrencies:
        for p in accept_rates:
            opt_k, marg_k, sweep = select_marginal_verify_width(
                c, p, profile, hybrid_dcp2_mirror=hybrid_dcp2_mirror
            )
            by_k = {item.k: item for item in sweep}
            chosen = by_k[opt_k]
            k7 = by_k[7]
            rows.append(
                DecisionRow(
                    concurrency=c,
                    accept_rate=p,
                    optimal_k=opt_k,
                    marginal_rule_k=marg_k,
                    expected_tokens=chosen.expected_tokens,
                    round_ms=chosen.round_ms,
                    user_tps=chosen.user_tps,
                    system_tps=chosen.system_tps,
                    static_k7_user_tps=k7.user_tps,
                    static_k7_system_tps=k7.system_tps,
                    speedup_vs_static_k7=chosen.system_tps / k7.system_tps,
                    ms_per_new_expert_row=profile.ms_per_new_expert_row,
                    delta_unique_experts_at_k=chosen.delta_unique_experts,
                    mirrored_dcp2=chosen.mirrored_dcp2,
                )
            )
    return tuple(rows)


def format_decision_table(rows: Sequence[DecisionRow]) -> str:
    """Format the ``C x p`` decision table as aligned plain-text columns."""
    header = (
        f"{'C':>3} | {'p':>4} | {'DCP2':>6} | {'k*':>2} | {'E[tok]':>6} | "
        f"{'T(ms)':>6} | {'tok/s/u':>7} | {'sys tok/s':>9} | {'vs k=7':>7} | {'dE_new':>6}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for row in rows:
        mode = "mirror" if row.mirrored_dcp2 else "dist"
        lines.append(
            f"{row.concurrency:>3} | {row.accept_rate:>4.2f} | {mode:>6} | {row.optimal_k:>2} | "
            f"{row.expected_tokens:>6.2f} | {row.round_ms:>6.2f} | {row.user_tps:>7.1f} | "
            f"{row.system_tps:>9.1f} | {row.speedup_vs_static_k7:>6.3f}x | "
            f"{row.delta_unique_experts_at_k:>6.1f}"
        )
    return "\n".join(lines)


def main() -> None:
    profile = HardwareVerifyProfile()
    print(
        f"TrellisMX v2 (procedural-npk2, 2.445 bpw) TP=2 SM120 Marginal-Cost Verify Simulator\n"
        f"ms_per_new_expert_row = {profile.ms_per_new_expert_row:.4f} ms/expert "
        f"({profile.num_layers} layers x {profile.expert_bytes_per_gpu / (1 << 20):.3f} MiB @ "
        f"{profile.effective_gddr7_gbps:.0f} GB/s)\n"
    )
    rows = build_decision_table(profile, hybrid_dcp2_mirror=True)
    print(format_decision_table(rows))
    print("\nSingle-stream (C=1, p=0.75) Hybrid DCP=2 Mirror vs Distributed DCP=2:")
    for mirrored in (False, True):
        opt_k, _, sweep = select_marginal_verify_width(1, 0.75, profile, hybrid_dcp2_mirror=mirrored)
        best = next(item for item in sweep if item.k == opt_k)
        label = "Hybrid DCP=2 mirrored" if mirrored else "Distributed DCP=2    "
        print(
            f"  {label}: k*={best.k}, E[tok]={best.expected_tokens:.2f}, "
            f"T={best.round_ms:.2f} ms, speed={best.user_tps:.1f} tok/s"
        )


if __name__ == "__main__":
    main()
