#!/usr/bin/env python3
"""Refresh TrellisMX v2 release summary JSON and re-render publication charts.

Ingests post-QAD zero-floor evaluation JSONs (`post_qad_equal11_2k.json`,
`post_qad_equal11_8k.json`, `post_qad_ood15_2k.json`, `post_qad_longctx_32k.json`),
post-QAD LIL cross-yardstick JSON (`post_qad_lil_yardstick.json`), updated
`wave1_live_progress.json` (or JSONL step logs), and optional live SM120 Flare
benchmark JSON into `results/trellismx_v2_release_summary.json`, then invokes
`assets/render_charts.py`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_PATH = REPO_ROOT / "results" / "trellismx_v2_release_summary.json"
DEFAULT_ASSETS_DIR = REPO_ROOT / "assets"
DEFAULT_RENDER_SCRIPT = DEFAULT_ASSETS_DIR / "render_charts.py"

ZEROFLOOR_SUITE_SPECS: tuple[tuple[str, str], ...] = (
    ("equal11_2k", "post_qad_equal11_2k.json"),
    ("equal11_8k", "post_qad_equal11_8k.json"),
    ("ood15_2k", "post_qad_ood15_2k.json"),
    ("longctx_32k", "post_qad_longctx_32k.json"),
)

ZEROFLOOR_SUMMARY_KEYS: tuple[str, ...] = (
    "suite",
    "windows",
    "positions",
    "equal_domain_mean_kld",
    "unweighted_bca_ci95",
    "median_kld",
    "p90_kld",
    "p99_kld",
    "max_kld",
    "top1_agreement_pct",
    "perplexity_ratio",
    "teacher_mean_ppl",
    "student_mean_ppl",
    "by_domain_mean_kld",
    "by_domain_window_counts",
)

LIL_SUITE_KEYS: tuple[str, ...] = (
    "2k_prefill_s16",
    "8k_prefill_s64",
    "ood_raw_text",
)

VALID_STATUS_VALUES: frozenset[str] = frozenset({
    "qualified",
    "implemented",
    "in-progress",
    "pending",
})


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def normalize_zerofloor_suite(raw: dict[str, Any], default_suite: str) -> dict[str, Any]:
    """Extract the canonical release-summary fields from a zero-floor eval JSON."""
    out: dict[str, Any] = {}
    for key in ZEROFLOOR_SUMMARY_KEYS:
        if key in raw:
            out[key] = raw[key]
    out.setdefault("suite", default_suite)
    if "secondary_diagnostics" in raw and isinstance(raw["secondary_diagnostics"], dict):
        diag = raw["secondary_diagnostics"]
        compact_diag: dict[str, Any] = {}
        for dkey in (
            "dsa_indexer_recall_all",
            "dsa_indexer_recall_pos_gt_1024",
            "dsa_recall_gate_gt_095_passed",
            "router_top6_mean_jaccard",
            "router_top6_drift_pp",
        ):
            if dkey in diag and diag[dkey] is not None:
                compact_diag[dkey] = diag[dkey]
        if compact_diag:
            out["secondary_diagnostics"] = compact_diag
    return out


def normalize_lil_yardstick(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw or pre-summarized LIL yardstick JSON to the release-summary schema."""
    raw_suites = raw.get("suites", raw)
    normalized_suites: dict[str, Any] = {}
    if isinstance(raw_suites, dict):
        for suite_key, suite_val in raw_suites.items():
            if not isinstance(suite_val, dict):
                continue
            if "summary" in suite_val and isinstance(suite_val["summary"], dict):
                summary_obj = copy.deepcopy(suite_val["summary"])
                summary_obj.pop("easy_subset", None)
                summary_obj.pop("hard_subset", None)
                normalized_suites[suite_key] = summary_obj
            elif suite_key in LIL_SUITE_KEYS or "same_engine_top128_lumped" in suite_val:
                normalized_suites[suite_key] = copy.deepcopy(suite_val)

    out: dict[str, Any] = {}
    if "elapsed_total_s" in raw:
        out["elapsed_total_s"] = raw["elapsed_total_s"]
    if "n_unique_docs" in raw:
        out["n_unique_docs"] = raw["n_unique_docs"]
    out["suites"] = normalized_suites
    return out


def load_wave1_progress(path: Path) -> dict[str, Any]:
    """Load Wave-1 live progress from either JSON or newline-delimited JSONL."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty Wave-1 progress file: {path}")
    if path.suffix == ".jsonl" or (not text.startswith("{") and "\n" in text):
        steps = [json.loads(line) for line in text.splitlines() if line.strip()]
        status = "in_progress"
        if steps:
            last = steps[-1]
            if (
                isinstance(last.get("step"), int)
                and isinstance(last.get("total_steps"), int)
                and last["step"] >= last["total_steps"]
            ):
                status = "completed"
        return {"status": status, "steps": steps}
    doc = json.loads(text)
    if "steps" not in doc or not isinstance(doc["steps"], list):
        raise ValueError(f"Wave-1 progress JSON missing 'steps' list: {path}")
    return {
        "status": str(doc.get("status", "in_progress")),
        "steps": doc["steps"],
    }


def _resolve_input_path(explicit: Path | None, directory: Path | None, filename: str) -> Path | None:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Specified input file not found: {explicit}")
        return explicit
    if directory is not None:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ingest post-QAD zero-floor/LIL evaluations, Wave-1 progress, and optional "
            "SM120 Flare benchmarks into trellismx_v2_release_summary.json and render charts."
        )
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Path to results/trellismx_v2_release_summary.json",
    )
    parser.add_argument(
        "--post-qad-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing post_qad_equal11_2k.json, post_qad_equal11_8k.json, "
            "post_qad_ood15_2k.json, post_qad_longctx_32k.json, and post_qad_lil_yardstick.json"
        ),
    )
    parser.add_argument("--post-qad-equal11-2k", type=Path, default=None)
    parser.add_argument("--post-qad-equal11-8k", type=Path, default=None)
    parser.add_argument("--post-qad-ood15-2k", type=Path, default=None)
    parser.add_argument("--post-qad-longctx-32k", type=Path, default=None)
    parser.add_argument("--post-qad-lil-yardstick", type=Path, default=None)
    parser.add_argument(
        "--wave1-progress",
        type=Path,
        default=None,
        help="Updated wave1_live_progress.json (or step4_wave1_qad_metrics.jsonl)",
    )
    parser.add_argument(
        "--sm120-flare-bench",
        type=Path,
        default=None,
        help="Optional live SM120 Flare benchmark summary JSON",
    )
    parser.add_argument(
        "--set-status",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Explicit status override (e.g. --set-status qad_wave1_wave2=qualified)",
    )
    parser.add_argument(
        "--render-script",
        type=Path,
        default=DEFAULT_RENDER_SCRIPT,
        help="Path to assets/render_charts.py",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=DEFAULT_ASSETS_DIR,
        help="Output directory passed to assets/render_charts.py --out-dir",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Update the summary JSON without invoking assets/render_charts.py",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print planned updates without writing files or rendering charts",
    )
    return parser.parse_args(argv)


def refresh_summary(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if not args.summary.is_file():
        raise FileNotFoundError(f"Release summary JSON not found: {args.summary}")

    summary = _load_json(args.summary)
    changes: list[str] = []

    # 1. Ingest post-QAD zero-floor evaluation suites
    explicit_zf = {
        "equal11_2k": args.post_qad_equal11_2k,
        "equal11_8k": args.post_qad_equal11_8k,
        "ood15_2k": args.post_qad_ood15_2k,
        "longctx_32k": args.post_qad_longctx_32k,
    }
    zf_updates: dict[str, Any] = {}
    for suite_key, default_name in ZEROFLOOR_SUITE_SPECS:
        src = _resolve_input_path(explicit_zf[suite_key], args.post_qad_dir, default_name)
        if src is not None:
            zf_updates[suite_key] = normalize_zerofloor_suite(_load_json(src), suite_key)
            changes.append(f"post_qad_zerofloor.{suite_key} <- {src}")

    if zf_updates:
        existing_zf = summary.get("post_qad_zerofloor")
        merged_zf = copy.deepcopy(existing_zf) if isinstance(existing_zf, dict) else {}
        merged_zf.update(zf_updates)
        summary["post_qad_zerofloor"] = merged_zf

    # 2. Ingest post-QAD LIL cross-yardstick evaluation JSON
    lil_src = _resolve_input_path(
        args.post_qad_lil_yardstick,
        args.post_qad_dir,
        "post_qad_lil_yardstick.json",
    )
    if lil_src is not None:
        summary["post_qad_lil_yardstick"] = normalize_lil_yardstick(_load_json(lil_src))
        changes.append(f"post_qad_lil_yardstick <- {lil_src}")

    # 3. Ingest updated Wave-1 QAD progress
    if args.wave1_progress is not None:
        if not args.wave1_progress.is_file():
            raise FileNotFoundError(f"Wave-1 progress file not found: {args.wave1_progress}")
        w1 = load_wave1_progress(args.wave1_progress)
        summary["qad_live_progress"] = w1
        changes.append(
            f"qad_live_progress <- {args.wave1_progress} "
            f"(status={w1['status']}, steps={len(w1['steps'])})"
        )

    # 4. Ingest optional SM120 Flare benchmark summary
    if args.sm120_flare_bench is not None:
        if not args.sm120_flare_bench.is_file():
            raise FileNotFoundError(f"SM120 Flare benchmark file not found: {args.sm120_flare_bench}")
        summary["sm120_flare_benchmarks"] = _load_json(args.sm120_flare_bench)
        changes.append(f"sm120_flare_benchmarks <- {args.sm120_flare_bench}")

    # 5. Update status flags cleanly when verified artifacts arrive
    status = summary.setdefault("status", {})
    if summary.get("post_qad_zerofloor") and summary.get("post_qad_lil_yardstick"):
        if status.get("qad_wave1_wave2") != "qualified":
            status["qad_wave1_wave2"] = "qualified"
            changes.append("status.qad_wave1_wave2 -> qualified")
    elif isinstance(summary.get("qad_live_progress"), dict):
        if summary["qad_live_progress"].get("status") == "completed":
            if status.get("qad_wave1_wave2") != "qualified":
                status["qad_wave1_wave2"] = "qualified"
                changes.append("status.qad_wave1_wave2 -> qualified")

    if summary.get("sm120_flare_benchmarks") is not None:
        if status.get("sm120_flare_serving") != "qualified":
            status["sm120_flare_serving"] = "qualified"
            changes.append("status.sm120_flare_serving -> qualified")

    for spec in args.set_status:
        if "=" not in spec:
            raise ValueError(f"Invalid --set-status argument (expected KEY=VALUE): {spec!r}")
        k, v = spec.split("=", 1)
        k = k.strip()
        v = v.strip()
        if v not in VALID_STATUS_VALUES:
            raise ValueError(
                f"Invalid status value {v!r} for {k!r}; allowed: {sorted(VALID_STATUS_VALUES)}"
            )
        status[k] = v
        changes.append(f"status.{k} -> {v}")

    return summary, changes


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary, changes = refresh_summary(args)

    if not changes:
        print(f"[refresh] No input updates supplied for {args.summary}; summary unchanged.")
    else:
        print(f"[refresh] Planned updates for {args.summary}:")
        for item in changes:
            print(f"  - {item}")

    if args.dry_run:
        print("[refresh] Dry-run enabled: skipping JSON write and chart rendering.")
        return 0

    if changes:
        _write_json_atomic(args.summary, summary)
        print(f"[refresh] Wrote updated summary atomically to {args.summary}")

    if not args.no_render:
        if not args.render_script.is_file():
            raise FileNotFoundError(f"Chart render script not found: {args.render_script}")
        cmd = [
            sys.executable,
            str(args.render_script),
            "--summary",
            str(args.summary),
            "--out-dir",
            str(args.assets_dir),
        ]
        print(f"[refresh] Running chart renderer: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
