"""Decoupled 3-matrix exact multiple-choice DP bit allocator for TrellisMX v2.

Allocates independent rates ``(r_gate, r_up, r_down)`` from
``{r20, r25, r30, r35, r40}`` across ``3 * num_experts`` allocation units per
layer (1,152 units/layer for 384 experts) under an exact effective bpw target
including per-row ``s0`` overhead (default ``2.445 bpw`` effective with
``0.004 bpw`` ``s0`` overhead -> ``2.441 bpw`` payload budget).

Key invariants:
- Explicit matrix weight-count scaling on both distortion reduction ``dg`` and
  bit cost so matrices of differing sizes (e.g., fused W13 vs W2 or rectangular
  projections) have zero unit-scaling bias.
- Empirical-Bayes shrinkage ``imp_e = (n_e * I_e + kappa * I_bar) / (n_e + kappa)``
  suppressing Zipf-tail winner's curse on rarely routed experts.
- 5-bootstrap stability verification enforcing >= 90% per-unit rate agreement.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping, Sequence

import numpy as np

RATES_V2: tuple[str, ...] = ("r20", "r25", "r30", "r35", "r40")
RATE_CODE_V2: dict[str, int] = {r: idx for idx, r in enumerate(RATES_V2)}
RATE_NAME_V2: dict[int, str] = {idx: r for idx, r in enumerate(RATES_V2)}
RATE_FRACTION_V2: dict[str, Fraction] = {
    "r20": Fraction(2),
    "r25": Fraction(5, 2),
    "r30": Fraction(3),
    "r35": Fraction(7, 2),
    "r40": Fraction(4),
}
MATRIX_NAMES: tuple[str, str, str] = ("gate", "up", "down")

# Silicon-verified UTCVQ2-E4M3 (ConstU4096 MonoKor, exact circular tail-biting)
# normalized Gaussian MSE across r20..r40.
EMPIRICAL_MSE_MONOKOR: dict[str, float] = {
    "r20": 0.068090,
    "r25": 0.034875,
    "r30": 0.017825,
    "r35": 0.009284,
    "r40": 0.004832,
}

EMPIRICAL_MSE_DIRECT: dict[str, float] = {
    "r20": 0.068876,
    "r25": 0.035049,
    "r30": 0.017908,
    "r35": 0.009319,
    "r40": 0.004875,
}

DEFAULT_S0_OVERHEAD_BPW_TP1: float = 0.004
DEFAULT_S0_OVERHEAD_BPW_TP2: float = (
    (2 * 1152 + 5120) * 16.0 / (3.0 * 5120 * 1152)
)  # 0.00671296... bpw including replicated down_proj s0 across TP2 ranks
DEFAULT_S0_OVERHEAD_BPW: float = DEFAULT_S0_OVERHEAD_BPW_TP2
DEFAULT_TARGET_EFFECTIVE_BPW: float = 2.445
ALLOCATION_SCHEMA_V3: str = "trellismx.v2.procedural-npk2.allocation-3matrix.v3"
GLOBAL_ALLOCATION_SCHEMA_V3: str = "trellismx.v2.procedural-npk2.global-allocation-3matrix.v3"


@dataclass(frozen=True)
class AllocationUnit:
    """One independently rate-assigned matrix unit ``(layer, expert, matrix)``."""

    layer: int
    expert: int
    matrix: str
    weight_count: int
    damages_by_rate: tuple[float, ...]


@dataclass(frozen=True)
class LayerAllocationResult:
    """Exact 3-matrix rate assignment for one MoE layer."""

    layer: int
    num_experts: int
    rates_gate: tuple[str, ...]
    rates_up: tuple[str, ...]
    rates_down: tuple[str, ...]
    counts_total: dict[str, int]
    counts_by_matrix: dict[str, dict[str, int]]
    target_effective_bpw: float
    s0_overhead_bpw: float
    achieved_payload_bpw: float
    achieved_effective_bpw: float
    predicted_damage: float
    solver_used: str
    assignment_sha256: str

    def rates_for_matrix(self, matrix: str) -> tuple[str, ...]:
        if matrix == "gate":
            return self.rates_gate
        if matrix == "up":
            return self.rates_up
        if matrix == "down":
            return self.rates_down
        raise ValueError(f"unknown matrix {matrix!r}")


@dataclass(frozen=True)
class BootstrapStabilityResult:
    """5-bootstrap stability summary for 3-matrix rate allocation."""

    n_bootstraps: int
    agreement_gate: float
    gate_metric: str
    mean_ref_agreement: float
    min_ref_agreement: float
    mean_within_1step_agreement: float
    min_within_1step_agreement: float
    mean_spearman_rank_agreement: float
    mean_pairwise_agreement: float
    unanimous_fraction: float
    mean_l1_drift_bpw: float
    per_bootstrap_ref_agreement: tuple[float, ...]
    per_bootstrap_within_1step: tuple[float, ...]
    per_matrix_ref_agreement: dict[str, float]
    passed: bool


@dataclass(frozen=True)
class GlobalAllocationResult:
    """Global cross-layer Lagrangian DP allocation over all layers and 3 matrices/expert."""

    layers: dict[int, LayerAllocationResult]
    per_layer_payload_bpw: dict[int, float]
    per_layer_effective_bpw: dict[int, float]
    target_effective_bpw: float
    s0_overhead_bpw: float
    achieved_payload_bpw: float
    achieved_effective_bpw: float
    total_predicted_damage: float
    lambda_star: float
    solver_used: str
    global_sha256: str


def default_ds41_weight_counts(
    hidden_size: int = 5120,
    intermediate_size: int = 2304,
) -> dict[str, int]:
    """Return exact per-matrix weight counts for ``(gate, up, down)``."""
    return {
        "gate": int(intermediate_size) * int(hidden_size),
        "up": int(intermediate_size) * int(hidden_size),
        "down": int(hidden_size) * int(intermediate_size),
    }


def compute_exact_s0_overhead_bpw(
    hidden_size: int = 5120,
    intermediate_size: int = 2304,
    *,
    tp_size: int = 1,
    dtype_bits: int = 16,
) -> float:
    """Compute exact per-row ``s0`` scale storage overhead in bits per weight.

    At TP=1 (5120, 2304): ``(2 * 2304 + 5120) * 16 / (3 * 5120 * 2304) = 0.004398 bpw``.
    At TP=2 (5120, 1152 local): ``(2 * 1152 + 5120) * 16 / (3 * 5120 * 1152) = 0.006713 bpw``.
    """
    if intermediate_size % tp_size != 0:
        raise ValueError(f"intermediate_size={intermediate_size} not divisible by tp_size={tp_size}")
    local_i = intermediate_size // tp_size
    s0_bits = (2 * local_i + hidden_size) * dtype_bits
    local_weights = 3 * hidden_size * local_i
    return float(s0_bits / local_weights)


def empirical_bayes_shrink(
    raw_importance: np.ndarray | Sequence[float],
    token_counts: np.ndarray | Sequence[float],
    *,
    kappa: float = 200.0,
    prior_mode: str = "unweighted",
) -> np.ndarray:
    """Shrink noisy per-expert importance estimates toward the layer prior mean.

    Applies ``imp_e = (n_e * I_e + kappa * I_bar) / (n_e + kappa)`` elementwise
    per matrix column (supporting 1D ``[E]`` or 2D ``[E, M]`` arrays).

    Args:
        raw_importance: Observed importance ``I_e`` (shape ``[E]`` or ``[E, M]``).
        token_counts: Observed calibration token counts ``n_e >= 0`` (shape ``[E]``).
        kappa: Prior pseudo-count strength (``kappa >= 0``). Higher values shrink
            low-count Zipf-tail experts more strongly toward ``I_bar``.
        prior_mode: ``"unweighted"`` (mean over experts with ``n_e > 0``, or all
            if all zero) or ``"token_weighted"`` (``sum(n_e * I_e) / sum(n_e)``).

    Returns:
        Float64 array matching ``raw_importance.shape``.
    """
    if kappa < 0.0 or not math.isfinite(kappa):
        raise ValueError(f"kappa must be finite and non-negative, got {kappa}")
    imp = np.asarray(raw_importance, dtype=np.float64)
    counts = np.asarray(token_counts, dtype=np.float64).reshape(-1)
    if imp.ndim not in (1, 2):
        raise ValueError(f"raw_importance must be 1D or 2D, got shape {imp.shape}")
    if imp.shape[0] != counts.shape[0]:
        raise ValueError(f"expert count mismatch: {imp.shape[0]} vs {counts.shape[0]}")
    if np.any(~np.isfinite(imp)) or np.any(imp < 0.0):
        raise ValueError("raw_importance must be finite and non-negative")
    if np.any(~np.isfinite(counts)) or np.any(counts < 0.0):
        raise ValueError("token_counts must be finite and non-negative")

    was_1d = imp.ndim == 1
    imp2 = imp[:, None] if was_1d else imp
    total_n = float(counts.sum())

    if prior_mode == "token_weighted" and total_n > 0.0:
        i_bar = (counts[:, None] * imp2).sum(axis=0) / total_n
    elif prior_mode == "unweighted":
        observed = counts > 0.0
        if np.any(observed):
            i_bar = imp2[observed].mean(axis=0)
        else:
            i_bar = imp2.mean(axis=0)
    else:
        raise ValueError(f"prior_mode must be 'unweighted' or 'token_weighted', got {prior_mode!r}")

    denom = counts[:, None] + kappa
    # Handle kappa == 0 and n_e == 0 cleanly without 0/0.
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    shrunk = np.where(
        denom > 0.0,
        (counts[:, None] * imp2 + kappa * i_bar[None, :]) / safe_denom,
        i_bar[None, :],
    )
    return shrunk[:, 0] if was_1d else shrunk


def _is_convex_curve(costs: Sequence[int], damages: Sequence[float]) -> bool:
    pts = sorted(
        ((c, d) for c, d in zip(costs, damages, strict=True) if math.isfinite(d)),
        key=lambda x: x[0],
    )
    if len(pts) <= 2:
        return True
    prev_slope = math.inf
    for i in range(len(pts) - 1):
        dc = pts[i + 1][0] - pts[i][0]
        if dc <= 0:
            return False
        dd = pts[i][1] - pts[i + 1][1]
        if dd < -1e-12 * max(1.0, abs(pts[i][1])):
            return False
        slope = dd / dc
        if slope > prev_slope + 1e-12 * max(1.0, abs(prev_slope)):
            return False
        prev_slope = slope
    return True


def _solve_convex_unit_step(
    units: Sequence[AllocationUnit],
    half_bit_costs: Sequence[int],
    rates: Sequence[str],
    budget_cost_units: int,
) -> tuple[list[str], float]:
    """O(N log N) exact solver when all units have equal weight scale and convex RD curves."""
    n = len(units)
    order = sorted(range(len(rates)), key=lambda i: half_bit_costs[i])
    item_opts: list[list[tuple[int, int, float]]] = []
    cur_pos = [0] * n
    used = 0
    total_damage = 0.0

    heap: list[tuple[float, int, int, int]] = []
    for i, u in enumerate(units):
        opts = [
            (r_idx, half_bit_costs[r_idx], float(u.damages_by_rate[r_idx]))
            for r_idx in order
            if math.isfinite(u.damages_by_rate[r_idx])
        ]
        if not opts:
            raise ValueError(f"unit {u} has no finite rate option")
        item_opts.append(opts)
        used += opts[0][1]
        total_damage += opts[0][2]
        if len(opts) > 1:
            dc = opts[1][1] - opts[0][1]
            dd = opts[0][2] - opts[1][2]
            if dd > 0.0:
                heapq.heappush(heap, (-(dd / dc), -dc, i, 1))

    if used > budget_cost_units:
        raise ValueError("budget is below minimum feasible rate")

    remaining = budget_cost_units - used
    skipped_step2: list[tuple[float, int, int]] = []
    taken_step1: list[tuple[float, int, int]] = []

    while heap and remaining > 0:
        _neg_slope, _neg_dc, idx, next_pos = heapq.heappop(heap)
        if cur_pos[idx] + 1 != next_pos:
            continue
        opts = item_opts[idx]
        dc = opts[next_pos][1] - opts[next_pos - 1][1]
        dd = opts[next_pos - 1][2] - opts[next_pos][2]
        if dc <= remaining:
            cur_pos[idx] = next_pos
            remaining -= dc
            total_damage -= dd
            if dc == 1:
                taken_step1.append((dd, idx, next_pos - 1))
            if next_pos + 1 < len(opts):
                ndc = opts[next_pos + 1][1] - opts[next_pos][1]
                ndd = opts[next_pos][2] - opts[next_pos + 1][2]
                if ndd > 0.0:
                    heapq.heappush(heap, (-(ndd / ndc), -ndc, idx, next_pos + 1))
        elif dc == 2 and remaining == 1:
            skipped_step2.append((dd, idx, next_pos))

    if skipped_step2:
        active_step1 = [
            (dd1, idx1, prev_p1)
            for (dd1, idx1, prev_p1) in taken_step1
            if cur_pos[idx1] == prev_p1 + 1
        ]
        active_step1.sort(key=lambda x: x[0])
        best_dd2, best_idx2, best_pos2 = max(skipped_step2, key=lambda x: x[0])
        other_step1 = [x for x in active_step1 if x[1] != best_idx2]
        if remaining == 1 and len(other_step1) >= 1:
            dd1, idx1, prev_p1 = other_step1[0]
            if best_dd2 > dd1:
                cur_pos[idx1] = prev_p1
                cur_pos[best_idx2] = best_pos2
                total_damage = total_damage + dd1 - best_dd2
        elif remaining == 0 and len(other_step1) >= 2:
            dd1a, idx1a, prev_p1a = other_step1[0]
            dd1b, idx1b, prev_p1b = other_step1[1]
            if idx1a != idx1b and best_dd2 > (dd1a + dd1b):
                cur_pos[idx1a] = prev_p1a
                cur_pos[idx1b] = prev_p1b
                cur_pos[best_idx2] = best_pos2
                total_damage = total_damage + dd1a + dd1b - best_dd2

    chosen = [rates[item_opts[i][cur_pos[i]][0]] for i in range(n)]
    return chosen, float(total_damage)


def _solve_exact_numpy_dp(
    units: Sequence[AllocationUnit],
    unit_cost_scales: Sequence[int],
    half_bit_costs: Sequence[int],
    rates: Sequence[str],
    budget_cost_units: int,
) -> tuple[list[str], float]:
    """Exact multiple-choice knapsack DP supporting arbitrary weights and non-convex curves."""
    n = len(units)
    min_hb = min(half_bit_costs)
    suffix_min = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        scale = unit_cost_scales[i]
        u_min = min(
            scale * half_bit_costs[r_idx]
            for r_idx, d_val in enumerate(units[i].damages_by_rate)
            if math.isfinite(d_val)
        )
        suffix_min[i] = suffix_min[i + 1] + u_min

    if budget_cost_units < suffix_min[0]:
        raise ValueError("budget is below minimum feasible cost across allocation units")

    width = budget_cost_units + 1
    dp = np.full(width, np.inf, dtype=np.float64)
    dp[0] = 0.0
    parent_rate = np.full((n, width), 255, dtype=np.uint8)

    prefix_max = 0
    for idx, u in enumerate(units):
        scale = unit_cost_scales[idx]
        max_usable = min(budget_cost_units, budget_cost_units - suffix_min[idx + 1])
        next_dp = np.full(width, np.inf, dtype=np.float64)
        cur_max_step = 0
        for r_idx, (hb, d_val) in enumerate(zip(half_bit_costs, u.damages_by_rate, strict=True)):
            if not math.isfinite(d_val):
                continue
            cost = scale * hb
            if cost > max_usable:
                continue
            src_end = min(prefix_max + 1, max_usable + 1 - cost)
            if src_end <= 0:
                continue
            cand = dp[:src_end] + float(d_val)
            dst_slice = slice(cost, cost + src_end)
            target = next_dp[dst_slice]
            better = cand < target
            target[better] = cand[better]
            parent_rate[idx, dst_slice][better] = r_idx
            if cost + src_end - 1 > cur_max_step:
                cur_max_step = cost + src_end - 1
        dp = next_dp
        prefix_max = min(max_usable, cur_max_step)

    final_used = int(np.argmin(dp))
    total_damage = float(dp[final_used])
    if not math.isfinite(total_damage):
        raise ValueError("no feasible allocation found under given budget")

    chosen: list[str] = [""] * n
    used = final_used
    for idx in range(n - 1, -1, -1):
        r_idx = int(parent_rate[idx, used])
        chosen[idx] = rates[r_idx]
        used -= unit_cost_scales[idx] * half_bit_costs[r_idx]
    return chosen, total_damage


def solve_3matrix_exact_dp(
    units: Sequence[AllocationUnit],
    *,
    rates: Sequence[str] = RATES_V2,
    payload_budget_bpw: float | Fraction,
    force_numpy_dp: bool = False,
) -> tuple[list[str], float, float, str]:
    """Solve exact multiple-choice rate assignment across arbitrary matrix units.

    Budget accounting uses exact integer weight-scaled half-bit units:
    ``total_bits = sum_u weight_count[u] * RATE_FRACTION_V2[r_u] <= payload_budget_bpw * sum_u weight_count[u]``.

    Returns:
        ``(chosen_rates, total_damage, achieved_payload_bpw, solver_name)``.
    """
    if not units:
        raise ValueError("units must be non-empty")
    if not rates or len(set(rates)) != len(rates) or any(r not in RATE_FRACTION_V2 for r in rates):
        raise ValueError(f"rates must be unique subset of {RATES_V2}, got {rates}")

    budget_frac = payload_budget_bpw if isinstance(payload_budget_bpw, Fraction) else Fraction(str(payload_budget_bpw))
    if budget_frac <= 0:
        raise ValueError(f"payload_budget_bpw must be positive, got {payload_budget_bpw}")

    half_bit_costs = [int(RATE_FRACTION_V2[r] * 2) for r in rates]
    weights = [int(u.weight_count) for u in units]
    if any(w <= 0 for w in weights):
        raise ValueError("all unit weight_count values must be positive integers")

    gcd_w = math.gcd(*weights)
    unit_scales = [w // gcd_w for w in weights]
    total_scale = sum(unit_scales)
    # Exact floor in gcd-normalized half-bit units so total payload bits NEVER exceed budget.
    budget_cost_units = int((budget_frac * 2 * total_scale) // 1)

    for u in units:
        if len(u.damages_by_rate) != len(rates):
            raise ValueError(f"unit {u} damages length {len(u.damages_by_rate)} != {len(rates)}")
        if any(math.isnan(d) or d == -math.inf for d in u.damages_by_rate):
            raise ValueError(f"unit {u} contains invalid NaN or -inf damage")
        if not any(math.isfinite(d) for d in u.damages_by_rate):
            raise ValueError(f"unit {u} has no finite rate option")

    uniform_scale = all(s == 1 for s in unit_scales)
    all_steps_le2 = True
    sorted_hb = sorted(half_bit_costs)
    for i in range(len(sorted_hb) - 1):
        if sorted_hb[i + 1] - sorted_hb[i] > 2:
            all_steps_le2 = False

    can_use_fast = (
        not force_numpy_dp
        and uniform_scale
        and all_steps_le2
        and all(_is_convex_curve(half_bit_costs, u.damages_by_rate) for u in units)
    )

    if can_use_fast:
        chosen, total_damage = _solve_convex_unit_step(units, half_bit_costs, rates, budget_cost_units)
        solver_name = "convex_exact_fast"
    else:
        chosen, total_damage = _solve_exact_numpy_dp(units, unit_scales, half_bit_costs, rates, budget_cost_units)
        solver_name = "numpy_exact_dp"

    used_half_bits = sum(
        scale * int(RATE_FRACTION_V2[r] * 2)
        for scale, r in zip(unit_scales, chosen, strict=True)
    )
    achieved_payload_bpw = float(Fraction(used_half_bits, 2 * total_scale))
    return chosen, total_damage, achieved_payload_bpw, solver_name


def canonical_3matrix_assignment_sha256(
    *,
    layer: int,
    rates_gate: Sequence[str],
    rates_up: Sequence[str],
    rates_down: Sequence[str],
    target_effective_bpw: float,
    s0_overhead_bpw: float,
) -> str:
    """Compute canonical SHA-256 digest of one layer's 3-matrix rate assignment."""
    payload = {
        "schema": ALLOCATION_SCHEMA_V3,
        "layer": int(layer),
        "target_effective_bpw": round(float(target_effective_bpw), 9),
        "s0_overhead_bpw": round(float(s0_overhead_bpw), 9),
        "gate": list(rates_gate),
        "up": list(rates_up),
        "down": list(rates_down),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def allocate_layer_3matrix(
    *,
    layer: int,
    importance_by_matrix: Mapping[str, Sequence[float]] | np.ndarray,
    token_counts: Sequence[float] | np.ndarray | None = None,
    route_mass: Sequence[float] | np.ndarray | None = None,
    matrix_weight_counts: Mapping[str, int] | None = None,
    rd_mse_by_rate: Mapping[str, float] = EMPIRICAL_MSE_MONOKOR,
    custom_unit_mse: Mapping[tuple[int, str], Mapping[str, float]] | None = None,
    rates: Sequence[str] = RATES_V2,
    target_effective_bpw: float = DEFAULT_TARGET_EFFECTIVE_BPW,
    s0_overhead_bpw: float = DEFAULT_S0_OVERHEAD_BPW,
    kappa: float = 200.0,
    prior_mode: str = "unweighted",
    force_numpy_dp: bool = False,
) -> LayerAllocationResult:
    """Allocate decoupled ``(r_gate, r_up, r_down)`` for all experts in one layer.

    Distortion for unit ``(e, m)`` at rate ``r`` is explicitly scaled by the
    matrix's exact weight count ``W_cnt[m]``:
    ``damage(e, m, r) = weight_factor[m] * imp_shrunk[e, m] * mse(e, m, r)``
    where ``weight_factor[m] = W_cnt[m] / mean(W_cnt)``, guaranteeing that
    marginal distortion reduction per bit ``dg / dbits`` is invariant to
    matrix size (zero 2x W13-vs-W2 bias).

    Args:
        layer: Layer index.
        importance_by_matrix: Either a mapping ``{"gate": [E], "up": [E], "down": [E]}``
            or a 2D array of shape ``[E, 3]`` in ``(gate, up, down)`` order.
        token_counts: Optional observed calibration token counts ``[E]`` for
            empirical-Bayes shrinkage. If ``None`` or ``kappa == 0``, no shrinkage
            is applied.
        route_mass: Optional expert routing probabilities ``[E]`` multiplying the
            shrunk per-token sensitivity (omit if ``importance_by_matrix`` already
            includes routing mass).
        matrix_weight_counts: Exact integer weight counts for ``("gate", "up", "down")``.
            Defaults to DeepSeek-V4.1-Flash-1214 ``5120 * 2304 = 11,796,480`` each.
        rd_mse_by_rate: Per-weight normalized RD distortion curve by rate name.
        custom_unit_mse: Optional per-unit measured RD MSE overrides keyed by ``(expert, matrix)``.
        rates: Allowed rate subset of ``RATES_V2``.
        target_effective_bpw: Total effective bitrate including ``s0`` overhead (default ``2.445``).
        s0_overhead_bpw: Per-row ``s0`` overhead in bpw (default ``0.004``).
        kappa: Empirical-Bayes shrinkage strength.
        prior_mode: ``"unweighted"`` or ``"token_weighted"``.
        force_numpy_dp: Force exact NumPy DP instead of fast convex solver.
    """
    if isinstance(importance_by_matrix, Mapping):
        for m in MATRIX_NAMES:
            if m not in importance_by_matrix:
                raise ValueError(f"importance_by_matrix missing required key {m!r}")
        imp_mat = np.stack(
            [np.asarray(importance_by_matrix[m], dtype=np.float64).reshape(-1) for m in MATRIX_NAMES],
            axis=1,
        )
    else:
        imp_mat = np.asarray(importance_by_matrix, dtype=np.float64)
        if imp_mat.ndim != 2 or imp_mat.shape[1] != 3:
            raise ValueError(f"importance_by_matrix array must have shape [E, 3], got {imp_mat.shape}")

    num_experts = int(imp_mat.shape[0])
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")

    if token_counts is not None and kappa > 0.0:
        imp_shrunk = empirical_bayes_shrink(imp_mat, token_counts, kappa=kappa, prior_mode=prior_mode)
    else:
        imp_shrunk = imp_mat.copy()

    if route_mass is not None:
        rm = np.asarray(route_mass, dtype=np.float64).reshape(-1)
        if rm.shape[0] != num_experts or np.any(rm < 0.0) or np.any(~np.isfinite(rm)):
            raise ValueError("route_mass must be finite, non-negative, and length num_experts")
        rm_sum = float(rm.sum())
        if rm_sum > 0.0:
            rm = rm / rm_sum
        imp_shrunk = imp_shrunk * rm[:, None]

    w_counts = dict(default_ds41_weight_counts()) if matrix_weight_counts is None else {
        m: int(matrix_weight_counts[m]) for m in MATRIX_NAMES
    }
    mean_w_count = float(sum(w_counts[m] for m in MATRIX_NAMES)) / 3.0

    payload_target = Fraction(str(target_effective_bpw)) - Fraction(str(s0_overhead_bpw))
    if payload_target <= 0:
        raise ValueError(
            f"target_effective_bpw ({target_effective_bpw}) must exceed s0_overhead_bpw ({s0_overhead_bpw})"
        )

    units: list[AllocationUnit] = []
    for e in range(num_experts):
        for m_idx, m_name in enumerate(MATRIX_NAMES):
            w_cnt = w_counts[m_name]
            # Explicit weight-count scaling of distortion reduction dg.
            w_scale = float(w_cnt) / mean_w_count
            imp_em = float(imp_shrunk[e, m_idx]) * w_scale
            unit_rd = custom_unit_mse.get((e, m_name), rd_mse_by_rate) if custom_unit_mse else rd_mse_by_rate
            damages = tuple(imp_em * float(unit_rd[r]) for r in rates)
            units.append(
                AllocationUnit(
                    layer=int(layer),
                    expert=e,
                    matrix=m_name,
                    weight_count=w_cnt,
                    damages_by_rate=damages,
                )
            )

    chosen, pred_damage, achieved_payload, solver_name = solve_3matrix_exact_dp(
        units,
        rates=rates,
        payload_budget_bpw=payload_target,
        force_numpy_dp=force_numpy_dp,
    )

    rates_gate: list[str] = [""] * num_experts
    rates_up: list[str] = [""] * num_experts
    rates_down: list[str] = [""] * num_experts
    counts_total = {r: 0 for r in RATES_V2}
    counts_by_matrix = {m: {r: 0 for r in RATES_V2} for m in MATRIX_NAMES}

    for u, r in zip(units, chosen, strict=True):
        counts_total[r] += 1
        counts_by_matrix[u.matrix][r] += 1
        if u.matrix == "gate":
            rates_gate[u.expert] = r
        elif u.matrix == "up":
            rates_up[u.expert] = r
        else:
            rates_down[u.expert] = r

    achieved_effective = achieved_payload + float(s0_overhead_bpw)
    digest = canonical_3matrix_assignment_sha256(
        layer=layer,
        rates_gate=rates_gate,
        rates_up=rates_up,
        rates_down=rates_down,
        target_effective_bpw=target_effective_bpw,
        s0_overhead_bpw=s0_overhead_bpw,
    )

    return LayerAllocationResult(
        layer=int(layer),
        num_experts=num_experts,
        rates_gate=tuple(rates_gate),
        rates_up=tuple(rates_up),
        rates_down=tuple(rates_down),
        counts_total=counts_total,
        counts_by_matrix=counts_by_matrix,
        target_effective_bpw=float(target_effective_bpw),
        s0_overhead_bpw=float(s0_overhead_bpw),
        achieved_payload_bpw=achieved_payload,
        achieved_effective_bpw=achieved_effective,
        predicted_damage=pred_damage,
        solver_used=solver_name,
        assignment_sha256=digest,
    )


def _spearman_corr_np(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    if af.size < 2:
        return 1.0
    ra = np.argsort(np.argsort(af)).astype(np.float64)
    rb = np.argsort(np.argsort(bf)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    if denom <= 1e-30:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float((ra @ rb) / denom)


def allocate_global_3matrix_lagrangian(
    *,
    layer_importance_by_matrix: Mapping[int, Mapping[str, Sequence[float]] | np.ndarray],
    layer_sensitivity: Mapping[int, float] | None = None,
    layer_token_counts: Mapping[int, Sequence[float] | np.ndarray] | None = None,
    layer_route_mass: Mapping[int, Sequence[float] | np.ndarray] | None = None,
    matrix_weight_counts: Mapping[str, int] | None = None,
    rd_mse_by_rate: Mapping[str, float] = EMPIRICAL_MSE_MONOKOR,
    rates: Sequence[str] = RATES_V2,
    target_effective_bpw: float = DEFAULT_TARGET_EFFECTIVE_BPW,
    s0_overhead_bpw: float = DEFAULT_S0_OVERHEAD_BPW,
    kappa: float = 200.0,
    prior_mode: str = "unweighted",
    force_numpy_dp: bool = False,
) -> GlobalAllocationResult:
    """Solve global cross-layer 3-matrix allocation via Lagrangian duality + exact DP.

    Pools all ``L * 3 * E`` allocation units across layers so high-sensitivity
    layers (such as peak middle layers) receive higher bitrates than low-sensitivity
    layers while matching the exact global effective bpw target inclusive of
    ``s0_overhead_bpw`` (default TP2 ``0.006713 bpw``).
    """
    if not layer_importance_by_matrix:
        raise ValueError("layer_importance_by_matrix must be non-empty")

    layer_ids = sorted(int(k) for k in layer_importance_by_matrix.keys())
    w_counts = dict(default_ds41_weight_counts()) if matrix_weight_counts is None else {
        m: int(matrix_weight_counts[m]) for m in MATRIX_NAMES
    }
    mean_w_count = float(sum(w_counts[m] for m in MATRIX_NAMES)) / 3.0

    if layer_sensitivity is None:
        l_sens = {lid: 1.0 for lid in layer_ids}
    else:
        raw_ls = {lid: float(layer_sensitivity[lid]) for lid in layer_ids}
        if any(v <= 0.0 or not math.isfinite(v) for v in raw_ls.values()):
            raise ValueError("layer_sensitivity scalars must be finite and positive")
        mean_ls = sum(raw_ls.values()) / len(raw_ls)
        l_sens = {lid: v / mean_ls for lid, v in raw_ls.items()}

    payload_target = Fraction(str(target_effective_bpw)) - Fraction(str(s0_overhead_bpw))
    if payload_target <= 0:
        raise ValueError(
            f"target_effective_bpw ({target_effective_bpw}) must exceed s0_overhead_bpw ({s0_overhead_bpw})"
        )

    all_units: list[AllocationUnit] = []
    num_experts_by_layer: dict[int, int] = {}

    for lid in layer_ids:
        raw_l = layer_importance_by_matrix[lid]
        if isinstance(raw_l, Mapping):
            imp_mat = np.stack(
                [np.asarray(raw_l[m], dtype=np.float64).reshape(-1) for m in MATRIX_NAMES],
                axis=1,
            )
        else:
            imp_mat = np.asarray(raw_l, dtype=np.float64)
            if imp_mat.ndim != 2 or imp_mat.shape[1] != 3:
                raise ValueError(f"layer {lid} importance must have shape [E, 3], got {imp_mat.shape}")
        n_e = int(imp_mat.shape[0])
        num_experts_by_layer[lid] = n_e

        tc = layer_token_counts.get(lid) if layer_token_counts is not None else None
        if tc is not None and kappa > 0.0:
            imp_shrunk = empirical_bayes_shrink(imp_mat, tc, kappa=kappa, prior_mode=prior_mode)
        else:
            imp_shrunk = imp_mat.copy()

        if layer_route_mass is not None and lid in layer_route_mass:
            rm = np.asarray(layer_route_mass[lid], dtype=np.float64).reshape(-1)
            rm_sum = float(rm.sum())
            if rm_sum > 0.0:
                rm = rm / rm_sum
            imp_shrunk = imp_shrunk * rm[:, None]

        sens_l = l_sens[lid]
        for e in range(n_e):
            for m_idx, m_name in enumerate(MATRIX_NAMES):
                w_cnt = w_counts[m_name]
                w_scale = float(w_cnt) / mean_w_count
                imp_em = sens_l * float(imp_shrunk[e, m_idx]) * w_scale
                damages = tuple(imp_em * float(rd_mse_by_rate[r]) for r in rates)
                all_units.append(
                    AllocationUnit(
                        layer=lid,
                        expert=e,
                        matrix=m_name,
                        weight_count=w_cnt,
                        damages_by_rate=damages,
                    )
                )

    # Dual Lagrangian shadow price lambda_star (marginal distortion reduction per half-bit at boundary).
    half_bits = np.array([int(RATE_FRACTION_V2[r] * 2) for r in rates], dtype=np.float64)
    dmg_table = np.array([u.damages_by_rate for u in all_units], dtype=np.float64)  # [N_tot, R]
    w_vec = np.array([u.weight_count for u in all_units], dtype=np.float64)
    w_norm = w_vec / mean_w_count
    cost_table = w_norm[:, None] * half_bits[None, :]
    target_cost_sum = float(payload_target) * 2.0 * float(w_norm.sum())

    lo_lam = 0.0
    hi_lam = float(np.max(dmg_table) + 1.0)
    for _ in range(60):
        mid = 0.5 * (lo_lam + hi_lam)
        pick = np.argmin(dmg_table + mid * cost_table, axis=1)
        used = float(cost_table[np.arange(len(all_units)), pick].sum())
        if used > target_cost_sum:
            lo_lam = mid
        else:
            hi_lam = mid
    lambda_star = 0.5 * (lo_lam + hi_lam)

    # Exact global multiple-choice DP across all L * 3 * E units.
    chosen, total_damage, achieved_payload, solver_name = solve_3matrix_exact_dp(
        all_units,
        rates=rates,
        payload_budget_bpw=payload_target,
        force_numpy_dp=force_numpy_dp,
    )

    # Partition global solution back into per-layer LayerAllocationResult objects.
    per_layer_rates: dict[int, dict[str, list[str]]] = {
        lid: {m: [""] * num_experts_by_layer[lid] for m in MATRIX_NAMES}
        for lid in layer_ids
    }
    per_layer_dmg: dict[int, float] = {lid: 0.0 for lid in layer_ids}
    per_layer_bits: dict[int, Fraction] = {lid: Fraction(0) for lid in layer_ids}
    per_layer_weights: dict[int, int] = {lid: 0 for lid in layer_ids}

    rate_to_idx = {r: i for i, r in enumerate(rates)}
    for u, r in zip(all_units, chosen, strict=True):
        per_layer_rates[u.layer][u.matrix][u.expert] = r
        per_layer_dmg[u.layer] += float(u.damages_by_rate[rate_to_idx[r]])
        per_layer_bits[u.layer] += RATE_FRACTION_V2[r] * u.weight_count
        per_layer_weights[u.layer] += u.weight_count

    layers_out: dict[int, LayerAllocationResult] = {}
    per_layer_payload_bpw: dict[int, float] = {}
    per_layer_effective_bpw: dict[int, float] = {}

    for lid in layer_ids:
        rg = per_layer_rates[lid]["gate"]
        ru = per_layer_rates[lid]["up"]
        rd = per_layer_rates[lid]["down"]
        counts_total = {r: 0 for r in RATES_V2}
        counts_by_m = {m: {r: 0 for r in RATES_V2} for m in MATRIX_NAMES}
        for m_name, rlist in (("gate", rg), ("up", ru), ("down", rd)):
            for r in rlist:
                counts_total[r] += 1
                counts_by_m[m_name][r] += 1
        lp_bpw = float(per_layer_bits[lid] / per_layer_weights[lid])
        le_bpw = lp_bpw + float(s0_overhead_bpw)
        per_layer_payload_bpw[lid] = lp_bpw
        per_layer_effective_bpw[lid] = le_bpw
        digest_l = canonical_3matrix_assignment_sha256(
            layer=lid,
            rates_gate=rg,
            rates_up=ru,
            rates_down=rd,
            target_effective_bpw=le_bpw,
            s0_overhead_bpw=s0_overhead_bpw,
        )
        layers_out[lid] = LayerAllocationResult(
            layer=lid,
            num_experts=num_experts_by_layer[lid],
            rates_gate=tuple(rg),
            rates_up=tuple(ru),
            rates_down=tuple(rd),
            counts_total=counts_total,
            counts_by_matrix=counts_by_m,
            target_effective_bpw=float(target_effective_bpw),
            s0_overhead_bpw=float(s0_overhead_bpw),
            achieved_payload_bpw=lp_bpw,
            achieved_effective_bpw=le_bpw,
            predicted_damage=per_layer_dmg[lid],
            solver_used=f"global_lagrangian+{solver_name}",
            assignment_sha256=digest_l,
        )

    global_payload = {
        "schema": GLOBAL_ALLOCATION_SCHEMA_V3,
        "target_effective_bpw": round(float(target_effective_bpw), 9),
        "s0_overhead_bpw": round(float(s0_overhead_bpw), 9),
        "layers": {str(lid): layers_out[lid].assignment_sha256 for lid in layer_ids},
    }
    global_sha = hashlib.sha256(
        json.dumps(global_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()

    return GlobalAllocationResult(
        layers=layers_out,
        per_layer_payload_bpw=per_layer_payload_bpw,
        per_layer_effective_bpw=per_layer_effective_bpw,
        target_effective_bpw=float(target_effective_bpw),
        s0_overhead_bpw=float(s0_overhead_bpw),
        achieved_payload_bpw=achieved_payload,
        achieved_effective_bpw=achieved_payload + float(s0_overhead_bpw),
        total_predicted_damage=total_damage,
        lambda_star=lambda_star,
        solver_used=f"global_lagrangian+{solver_name}",
        global_sha256=global_sha,
    )


def bootstrap_allocation_stability(
    *,
    layer: int,
    fold_importance: np.ndarray,
    fold_token_counts: np.ndarray,
    n_bootstraps: int = 5,
    agreement_gate: float = 0.90,
    gate_metric: str = "within_1step",
    seed: int = 20261223,
    matrix_weight_counts: Mapping[str, int] | None = None,
    rd_mse_by_rate: Mapping[str, float] = EMPIRICAL_MSE_MONOKOR,
    rates: Sequence[str] = RATES_V2,
    target_effective_bpw: float = DEFAULT_TARGET_EFFECTIVE_BPW,
    s0_overhead_bpw: float = DEFAULT_S0_OVERHEAD_BPW,
    kappa: float = 200.0,
    prior_mode: str = "unweighted",
) -> BootstrapStabilityResult:
    """Run ``n_bootstraps`` (default 5) resampled allocations to verify rate stability.

    Supports ``gate_metric`` in ``("within_1step", "exact", "rank")`` (default
    ``"within_1step"``, measuring fraction of units within ``±1`` rate step /
    ``0.5 bpw`` of the full-sample reference alongside exact match and Spearman
    rank correlation).
    """
    if gate_metric not in ("within_1step", "exact", "rank"):
        raise ValueError(f"gate_metric must be 'within_1step', 'exact', or 'rank', got {gate_metric!r}")
    f_imp = np.asarray(fold_importance, dtype=np.float64)
    f_cnt = np.asarray(fold_token_counts, dtype=np.float64)
    if f_imp.ndim != 3 or f_imp.shape[2] != 3:
        raise ValueError(f"fold_importance must have shape [N_folds, E, 3], got {f_imp.shape}")
    if f_cnt.ndim != 2 or f_cnt.shape != f_imp.shape[:2]:
        raise ValueError(f"fold_token_counts shape {f_cnt.shape} != {f_imp.shape[:2]}")
    if n_bootstraps < 2:
        raise ValueError(f"n_bootstraps must be >= 2, got {n_bootstraps}")
    n_folds, _num_experts, _ = f_imp.shape
    if n_folds < 2:
        raise ValueError(f"need at least 2 folds for bootstrap stability, got {n_folds}")

    def _aggregate_and_solve(indices: np.ndarray) -> LayerAllocationResult:
        sub_cnt = f_cnt[indices]
        sub_imp = f_imp[indices]
        tot_cnt = sub_cnt.sum(axis=0)
        weighted_sum = (sub_imp * sub_cnt[:, :, None]).sum(axis=0)
        mean_imp = np.where(tot_cnt[:, None] > 0.0, weighted_sum / np.maximum(tot_cnt[:, None], 1.0), 0.0)
        return allocate_layer_3matrix(
            layer=layer,
            importance_by_matrix=mean_imp,
            token_counts=tot_cnt,
            matrix_weight_counts=matrix_weight_counts,
            rd_mse_by_rate=rd_mse_by_rate,
            rates=rates,
            target_effective_bpw=target_effective_bpw,
            s0_overhead_bpw=s0_overhead_bpw,
            kappa=kappa,
            prior_mode=prior_mode,
        )

    ref_alloc = _aggregate_and_solve(np.arange(n_folds))
    ref_codes = np.stack(
        [
            np.array([RATE_CODE_V2[r] for r in ref_alloc.rates_gate], dtype=np.int32),
            np.array([RATE_CODE_V2[r] for r in ref_alloc.rates_up], dtype=np.int32),
            np.array([RATE_CODE_V2[r] for r in ref_alloc.rates_down], dtype=np.int32),
        ],
        axis=1,
    )
    ref_bpw = np.stack(
        [
            np.array([float(RATE_FRACTION_V2[r]) for r in ref_alloc.rates_gate], dtype=np.float64),
            np.array([float(RATE_FRACTION_V2[r]) for r in ref_alloc.rates_up], dtype=np.float64),
            np.array([float(RATE_FRACTION_V2[r]) for r in ref_alloc.rates_down], dtype=np.float64),
        ],
        axis=1,
    )

    rng = np.random.default_rng(seed)
    boot_codes: list[np.ndarray] = []
    boot_ref_agreements: list[float] = []
    boot_within1_agreements: list[float] = []
    boot_rank_agreements: list[float] = []
    boot_l1_drifts: list[float] = []
    mat_agree_acc = np.zeros(3, dtype=np.float64)

    for _ in range(n_bootstraps):
        idx = rng.integers(0, n_folds, size=n_folds)
        alloc = _aggregate_and_solve(idx)
        codes = np.stack(
            [
                np.array([RATE_CODE_V2[r] for r in alloc.rates_gate], dtype=np.int32),
                np.array([RATE_CODE_V2[r] for r in alloc.rates_up], dtype=np.int32),
                np.array([RATE_CODE_V2[r] for r in alloc.rates_down], dtype=np.int32),
            ],
            axis=1,
        )
        bpw = np.stack(
            [
                np.array([float(RATE_FRACTION_V2[r]) for r in alloc.rates_gate], dtype=np.float64),
                np.array([float(RATE_FRACTION_V2[r]) for r in alloc.rates_up], dtype=np.float64),
                np.array([float(RATE_FRACTION_V2[r]) for r in alloc.rates_down], dtype=np.float64),
            ],
            axis=1,
        )
        boot_codes.append(codes)
        matches = codes == ref_codes
        within1 = np.abs(codes - ref_codes) <= 1
        boot_ref_agreements.append(float(matches.mean()))
        boot_within1_agreements.append(float(within1.mean()))
        boot_rank_agreements.append(_spearman_corr_np(codes, ref_codes))
        mat_agree_acc += matches.mean(axis=0)
        boot_l1_drifts.append(float(np.abs(bpw - ref_bpw).mean()))

    stacked = np.stack(boot_codes, axis=0)  # [B, E, 3]
    unanimous = np.all(stacked == stacked[0:1], axis=0)

    pair_agrees: list[float] = []
    for i in range(n_bootstraps):
        for j in range(i + 1, n_bootstraps):
            pair_agrees.append(float((boot_codes[i] == boot_codes[j]).mean()))

    mean_ref = float(np.mean(boot_ref_agreements))
    min_ref = float(np.min(boot_ref_agreements))
    mean_w1 = float(np.mean(boot_within1_agreements))
    min_w1 = float(np.min(boot_within1_agreements))
    mean_rank = float(np.mean(boot_rank_agreements))
    mean_pair = float(np.mean(pair_agrees))
    per_mat = {
        MATRIX_NAMES[m]: float(mat_agree_acc[m] / n_bootstraps)
        for m in range(3)
    }

    if gate_metric == "within_1step":
        gate_val = mean_w1
    elif gate_metric == "exact":
        gate_val = mean_ref
    else:
        gate_val = mean_rank

    return BootstrapStabilityResult(
        n_bootstraps=n_bootstraps,
        agreement_gate=float(agreement_gate),
        gate_metric=gate_metric,
        mean_ref_agreement=mean_ref,
        min_ref_agreement=min_ref,
        mean_within_1step_agreement=mean_w1,
        min_within_1step_agreement=min_w1,
        mean_spearman_rank_agreement=mean_rank,
        mean_pairwise_agreement=mean_pair,
        unanimous_fraction=float(unanimous.mean()),
        mean_l1_drift_bpw=float(np.mean(boot_l1_drifts)),
        per_bootstrap_ref_agreement=tuple(boot_ref_agreements),
        per_bootstrap_within_1step=tuple(boot_within1_agreements),
        per_matrix_ref_agreement=per_mat,
        passed=bool(gate_val >= agreement_gate),
    )
