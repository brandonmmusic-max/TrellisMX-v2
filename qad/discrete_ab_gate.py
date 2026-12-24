"""Equal-GPU-hour 64-step and 192-step A/B gate for windowed discrete QAD.

Compares Arm A (continuous-only Wave-1 QAD) against Arm B (continuous +
windowed discrete flips) on held-out P_VAL splits (2K and OOD) at matched
wall-clock GPU-hours. Emits a machine-readable PASS / HOLD decision requiring:
  1. >= 3.0% extra held-out KLD drop from Arm B over Arm A on BOTH 2K and OOD.
  2. Paired bootstrap 95% CI and >= 2.0 SE significance when per-sample/shard
     KLD vectors are supplied.
  3. Matched GPU-hour budget (Arm B GPU-hours must not exceed Arm A beyond
     tolerance).
  4. Healthy discrete QAD canaries (+/-127 saturation < 0.1%, 4-step reversal
     rate < 1.0%, active non-zero flip rate, finite KLD values).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


SCHEMA_VERSION = "trellismx.v2.discrete_ab_gate.v1"


@dataclass(frozen=True)
class GateThresholds:
    """Acceptance thresholds for enabling windowed discrete QAD flips."""

    min_extra_kld_drop: float = 0.03       # >= 3.0% extra held-out KLD drop on BOTH 2K and OOD
    max_gpu_hour_skew: float = 0.02        # <= 2.0% wall-clock GPU-hour budget mismatch
    max_sat_frac: float = 0.001            # < 0.1% +/-127 saturation canary
    max_reversal_rate_4step: float = 0.01  # < 1.0% 4-step reversal rate canary
    min_sigma: float = 2.0                 # > 2 SE paired improvement above noise floor
    bootstrap_resamples: int = 2000
    bootstrap_alpha: float = 0.05          # 95% confidence interval
    require_ci_positive: bool = True       # Lower CI bound of relative drop must exceed 0
    bootstrap_seed: int = 20261223

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_extra_kld_drop": self.min_extra_kld_drop,
            "max_gpu_hour_skew": self.max_gpu_hour_skew,
            "max_sat_frac": self.max_sat_frac,
            "max_reversal_rate_4step": self.max_reversal_rate_4step,
            "min_sigma": self.min_sigma,
            "bootstrap_resamples": self.bootstrap_resamples,
            "bootstrap_alpha": self.bootstrap_alpha,
            "require_ci_positive": self.require_ci_positive,
            "bootstrap_seed": self.bootstrap_seed,
        }


@dataclass(frozen=True)
class ArmEvaluation:
    """Held-out P_VAL evaluation record for one arm at one gate checkpoint."""

    arm_name: str
    checkpoint_step: int
    gpu_hours: float
    kld_2k: float
    kld_ood: float
    kld_2k_samples: Optional[Sequence[float]] = None
    kld_ood_samples: Optional[Sequence[float]] = None
    # Discrete arm health canaries (optional for continuous-only Arm A)
    sat_frac: float = 0.0
    reversal_rate_4step: float = 0.0
    viterbi_sec_per_step: float = 0.0
    flip_rate_by_rate: Dict[str, float] = field(default_factory=dict)
    dw_snr_vs_sqrt_steps_lsb: Optional[float] = None


def _is_finite_positive(val: float) -> bool:
    return math.isfinite(val) and val > 0.0


def _paired_bootstrap_rel_drop(
    samples_a: Sequence[float],
    samples_b: Sequence[float],
    *,
    n_boot: int,
    alpha: float,
    seed: int,
) -> Dict[str, float]:
    """Compute paired mean diff, SE, z-score, and percentile bootstrap CI on relative KLD drop."""
    n = len(samples_a)
    if n != len(samples_b):
        raise ValueError(f"Paired sample length mismatch: len(A)={n} != len(B)={len(samples_b)}")
    if n < 2:
        mean_a = float(samples_a[0]) if n == 1 else 0.0
        mean_b = float(samples_b[0]) if n == 1 else 0.0
        rel = (mean_a - mean_b) / mean_a if mean_a > 0.0 else 0.0
        return {
            "n_samples": float(n),
            "mean_diff": mean_a - mean_b,
            "paired_se": 0.0,
            "z_score": float("inf") if (mean_a - mean_b) > 0.0 else 0.0,
            "rel_drop_ci_lo": rel,
            "rel_drop_ci_hi": rel,
        }

    diffs = [float(a) - float(b) for a, b in zip(samples_a, samples_b)]
    mean_diff = sum(diffs) / n
    var_diff = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(max(var_diff, 0.0) / n)
    z_score = (mean_diff / se) if se > 0.0 else (float("inf") if mean_diff > 0.0 else 0.0)

    rng = random.Random(seed)
    boot_rels: List[float] = []
    for _ in range(n_boot):
        sum_a = 0.0
        sum_b = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            sum_a += float(samples_a[idx])
            sum_b += float(samples_b[idx])
        boot_rels.append((sum_a - sum_b) / sum_a if sum_a > 0.0 else 0.0)

    boot_rels.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))

    return {
        "n_samples": float(n),
        "mean_diff": mean_diff,
        "paired_se": se,
        "z_score": z_score,
        "rel_drop_ci_lo": boot_rels[lo_idx],
        "rel_drop_ci_hi": boot_rels[hi_idx],
    }


def _evaluate_split(
    split_name: str,
    kld_step0: Optional[float],
    kld_a: float,
    kld_b: float,
    samples_a: Optional[Sequence[float]],
    samples_b: Optional[Sequence[float]],
    thresholds: GateThresholds,
    seed_offset: int,
) -> Tuple[Dict[str, Any], List[str]]:
    failures: List[str] = []
    if not (_is_finite_positive(kld_a) and _is_finite_positive(kld_b)):
        failures.append(f"{split_name}_non_finite_or_non_positive_kld")
        return {
            "split": split_name,
            "kld_step0": kld_step0,
            "kld_continuous": kld_a,
            "kld_discrete": kld_b,
            "extra_kld_drop_rel": float("nan"),
            "passed": False,
        }, failures

    # Extra held-out KLD drop of Arm B relative to Arm A (continuous-only baseline)
    extra_drop_rel = (kld_a - kld_b) / kld_a
    extra_drop_abs = kld_a - kld_b
    extra_drop_vs_step0 = (
        (kld_a - kld_b) / kld_step0 if (kld_step0 is not None and kld_step0 > 0.0) else None
    )

    if extra_drop_rel < thresholds.min_extra_kld_drop:
        failures.append(
            f"{split_name}_extra_kld_drop_below_threshold:"
            f"{extra_drop_rel:.4f}<{thresholds.min_extra_kld_drop:.4f}"
        )

    paired_stats: Optional[Dict[str, float]] = None
    if samples_a is not None and samples_b is not None:
        paired_stats = _paired_bootstrap_rel_drop(
            samples_a,
            samples_b,
            n_boot=thresholds.bootstrap_resamples,
            alpha=thresholds.bootstrap_alpha,
            seed=thresholds.bootstrap_seed + seed_offset,
        )
        if paired_stats["z_score"] < thresholds.min_sigma:
            failures.append(
                f"{split_name}_paired_sigma_below_noise_floor:"
                f"{paired_stats['z_score']:.2f}<{thresholds.min_sigma:.2f}"
            )
        if thresholds.require_ci_positive and paired_stats["rel_drop_ci_lo"] <= 0.0:
            failures.append(
                f"{split_name}_bootstrap_ci_crosses_zero:"
                f"lo={paired_stats['rel_drop_ci_lo']:.4f}"
            )

    metrics = {
        "split": split_name,
        "kld_step0": kld_step0,
        "kld_continuous": kld_a,
        "kld_discrete": kld_b,
        "extra_kld_drop_abs": extra_drop_abs,
        "extra_kld_drop_rel": extra_drop_rel,
        "extra_kld_drop_vs_step0": extra_drop_vs_step0,
        "paired_bootstrap": paired_stats,
        "passed": len(failures) == 0,
    }
    return metrics, failures


def evaluate_checkpoint_ab(
    arm_a: ArmEvaluation,
    arm_b: ArmEvaluation,
    *,
    kld_step0_2k: Optional[float] = None,
    kld_step0_ood: Optional[float] = None,
    thresholds: GateThresholds = GateThresholds(),
) -> Dict[str, Any]:
    """Evaluate a single matched-GPU-hour checkpoint (step 64 or step 192)."""
    failures: List[str] = []

    # 1. Equal-GPU-hour budget check
    if not (_is_finite_positive(arm_a.gpu_hours) and _is_finite_positive(arm_b.gpu_hours)):
        failures.append("invalid_gpu_hours")
        gpu_hour_skew = float("nan")
        gpu_hour_ratio = float("nan")
    else:
        gpu_hour_ratio = arm_b.gpu_hours / arm_a.gpu_hours
        gpu_hour_skew = abs(arm_b.gpu_hours - arm_a.gpu_hours) / arm_a.gpu_hours
        if arm_b.gpu_hours > arm_a.gpu_hours * (1.0 + thresholds.max_gpu_hour_skew):
            failures.append(
                f"equal_gpu_hour_violation:arm_b={arm_b.gpu_hours:.4f}>"
                f"arm_a={arm_a.gpu_hours:.4f}*(1+{thresholds.max_gpu_hour_skew:.3f})"
            )
        elif gpu_hour_skew > thresholds.max_gpu_hour_skew:
            failures.append(
                f"gpu_hour_mismatch_exceeds_tolerance:{gpu_hour_skew:.4f}>{thresholds.max_gpu_hour_skew:.4f}"
            )

    # 2. Held-out P_VAL 2K and OOD evaluation
    metrics_2k, fail_2k = _evaluate_split(
        "p_val_2k",
        kld_step0_2k,
        arm_a.kld_2k,
        arm_b.kld_2k,
        arm_a.kld_2k_samples,
        arm_b.kld_2k_samples,
        thresholds,
        seed_offset=arm_b.checkpoint_step * 17 + 1,
    )
    metrics_ood, fail_ood = _evaluate_split(
        "p_val_ood",
        kld_step0_ood,
        arm_a.kld_ood,
        arm_b.kld_ood,
        arm_a.kld_ood_samples,
        arm_b.kld_ood_samples,
        thresholds,
        seed_offset=arm_b.checkpoint_step * 17 + 2,
    )
    failures.extend(fail_2k)
    failures.extend(fail_ood)

    # 3. Discrete health canaries
    if not math.isfinite(arm_b.sat_frac) or arm_b.sat_frac >= thresholds.max_sat_frac:
        failures.append(
            f"sat_frac_canary_failed:{arm_b.sat_frac:.6f}>={thresholds.max_sat_frac:.6f}"
        )
    if (
        not math.isfinite(arm_b.reversal_rate_4step)
        or arm_b.reversal_rate_4step >= thresholds.max_reversal_rate_4step
    ):
        failures.append(
            f"reversal_rate_4step_canary_failed:{arm_b.reversal_rate_4step:.6f}>="
            f"{thresholds.max_reversal_rate_4step:.6f}"
        )

    # Verify discrete flips were active when flip_rate_by_rate is reported
    flips_active = True
    if arm_b.flip_rate_by_rate:
        max_rate_flip = max(arm_b.flip_rate_by_rate.values())
        if max_rate_flip <= 0.0:
            flips_active = False
            failures.append("discrete_flips_inactive_zero_flip_rate")

    decision = "PASS" if len(failures) == 0 else "HOLD"
    return {
        "checkpoint_step": int(arm_b.checkpoint_step),
        "decision": decision,
        "gpu_hours": {
            "continuous_only": arm_a.gpu_hours,
            "continuous_plus_discrete": arm_b.gpu_hours,
            "ratio_b_over_a": gpu_hour_ratio,
            "relative_skew": gpu_hour_skew,
        },
        "metrics_2k": metrics_2k,
        "metrics_ood": metrics_ood,
        "health_canaries": {
            "sat_frac": arm_b.sat_frac,
            "sat_canary_pass": arm_b.sat_frac < thresholds.max_sat_frac,
            "reversal_rate_4step": arm_b.reversal_rate_4step,
            "reversal_canary_pass": arm_b.reversal_rate_4step < thresholds.max_reversal_rate_4step,
            "viterbi_sec_per_step": arm_b.viterbi_sec_per_step,
            "flip_rate_by_rate": dict(arm_b.flip_rate_by_rate),
            "flips_active": flips_active,
            "dw_snr_vs_sqrt_steps_lsb": arm_b.dw_snr_vs_sqrt_steps_lsb,
        },
        "failure_reasons": failures,
    }


def evaluate_discrete_ab_gate(
    checkpoints: Mapping[int, Tuple[ArmEvaluation, ArmEvaluation]],
    *,
    kld_step0_2k: Optional[float] = None,
    kld_step0_ood: Optional[float] = None,
    thresholds: GateThresholds = GateThresholds(),
) -> Dict[str, Any]:
    """Evaluate mandatory 64-step and 192-step equal-GPU-hour A/B gate.

    Policy:
      - Evaluates every supplied checkpoint (typically {64} or {64, 192}).
      - If checkpoint 192 is present, the final decision is governed by checkpoint 192
        (supporting delayed-crossover detection where step 64 holds and step 192 passes,
        or catching late degradation where step 64 passed and step 192 regressed).
      - If only checkpoint 64 is present, returns step 64's decision (with a flag
        indicating whether the 192-step confirmation checkpoint is still pending).
    """
    if not checkpoints:
        raise ValueError("checkpoints mapping must contain at least one gate checkpoint (64 or 192)")

    ckpt_results: Dict[str, Dict[str, Any]] = {}
    for step in sorted(checkpoints):
        arm_a, arm_b = checkpoints[step]
        ckpt_results[str(step)] = evaluate_checkpoint_ab(
            arm_a,
            arm_b,
            kld_step0_2k=kld_step0_2k,
            kld_step0_ood=kld_step0_ood,
            thresholds=thresholds,
        )

    steps_sorted = sorted(checkpoints)
    has_64 = 64 in checkpoints
    has_192 = 192 in checkpoints
    governing_step = 192 if has_192 else steps_sorted[-1]
    governing_res = ckpt_results[str(governing_step)]
    decision = governing_res["decision"]

    delayed_crossover = bool(
        has_64
        and has_192
        and ckpt_results["64"]["decision"] == "HOLD"
        and ckpt_results["192"]["decision"] == "PASS"
    )
    recommended_action = (
        "ENABLE_DISCRETE_FLIPS" if decision == "PASS" else "KEEP_CONTINUOUS_ONLY"
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "decision": decision,
        "recommended_action": recommended_action,
        "governing_checkpoint_step": governing_step,
        "evaluated_steps": steps_sorted,
        "step_192_pending": not has_192,
        "delayed_crossover_detected": delayed_crossover,
        "thresholds": thresholds.to_dict(),
        "checkpoint_decisions": ckpt_results,
        "failure_reasons": governing_res["failure_reasons"],
    }


def _arm_from_dict(data: Mapping[str, Any], default_name: str, step: int) -> ArmEvaluation:
    return ArmEvaluation(
        arm_name=str(data.get("arm_name", default_name)),
        checkpoint_step=int(data.get("checkpoint_step", step)),
        gpu_hours=float(data["gpu_hours"]),
        kld_2k=float(data["kld_2k"]),
        kld_ood=float(data["kld_ood"]),
        kld_2k_samples=data.get("kld_2k_samples"),
        kld_ood_samples=data.get("kld_ood_samples"),
        sat_frac=float(data.get("sat_frac", 0.0)),
        reversal_rate_4step=float(data.get("reversal_rate_4step", 0.0)),
        viterbi_sec_per_step=float(data.get("viterbi_sec_per_step", 0.0)),
        flip_rate_by_rate=dict(data.get("flip_rate_by_rate", {})),
        dw_snr_vs_sqrt_steps_lsb=(
            float(data["dw_snr_vs_sqrt_steps_lsb"])
            if data.get("dw_snr_vs_sqrt_steps_lsb") is not None
            else None
        ),
    )


def evaluate_from_json_payload(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Parse a JSON gate input payload and return the machine-readable gate verdict."""
    th_raw = payload.get("thresholds", {})
    thresholds = GateThresholds(
        min_extra_kld_drop=float(th_raw.get("min_extra_kld_drop", 0.03)),
        max_gpu_hour_skew=float(th_raw.get("max_gpu_hour_skew", 0.02)),
        max_sat_frac=float(th_raw.get("max_sat_frac", 0.001)),
        max_reversal_rate_4step=float(th_raw.get("max_reversal_rate_4step", 0.01)),
        min_sigma=float(th_raw.get("min_sigma", 2.0)),
        bootstrap_resamples=int(th_raw.get("bootstrap_resamples", 2000)),
        bootstrap_alpha=float(th_raw.get("bootstrap_alpha", 0.05)),
        require_ci_positive=bool(th_raw.get("require_ci_positive", True)),
        bootstrap_seed=int(th_raw.get("bootstrap_seed", 20261223)),
    )
    checkpoints: Dict[int, Tuple[ArmEvaluation, ArmEvaluation]] = {}
    for step_key, pair in payload["checkpoints"].items():
        step_int = int(step_key)
        arm_a = _arm_from_dict(pair["continuous_only"], "continuous_only", step_int)
        arm_b = _arm_from_dict(pair["continuous_plus_discrete"], "continuous_plus_discrete", step_int)
        checkpoints[step_int] = (arm_a, arm_b)

    return evaluate_discrete_ab_gate(
        checkpoints,
        kld_step0_2k=(
            float(payload["kld_step0_2k"]) if payload.get("kld_step0_2k") is not None else None
        ),
        kld_step0_ood=(
            float(payload["kld_step0_ood"]) if payload.get("kld_step0_ood") is not None else None
        ),
        thresholds=thresholds,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate equal-GPU-hour 64-step & 192-step discrete QAD A/B gate."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input JSON with A/B checkpoint metrics")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path for decision")
    args = parser.parse_args(argv)

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = evaluate_from_json_payload(payload)
    encoded = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SCHEMA_VERSION",
    "GateThresholds",
    "ArmEvaluation",
    "evaluate_checkpoint_ab",
    "evaluate_discrete_ab_gate",
    "evaluate_from_json_payload",
]
