#!/usr/bin/env python3
"""Fail-closed zero-leakage and balance verifier for TrellisMX v2 data splits and eval packs.

Verifies every data contract invariant directly from persisted Parquet assignments,
`.safetensors` window tensors, and sealed manifests:

1. Zero shared `cluster_id` across all pairs of `{P_VAL, P_CAL, P_DRAFT, P_QAD}`.
2. Zero shared `source_id_stem` and zero shared `first_user_turn_sha256` across splits.
3. `<= 1.0%` 13-gram token overlap between every window in `{P_CAL, P_DRAFT, P_QAD}` and the
   combined 13-gram index reconstructed directly from `{P_VAL, Equal-11, OOD-15, LongCtx-32K}`.
4. Domain-share caps: `swe <= 12.0%` and `tool_agentic <= 13.0%` in both `P_CAL` and `P_QAD`.
5. `55/45` QAD blend (`55%` rollouts + `45%` clean raw Equal-11 complement) and exact `25%`
   `8K-16K` / `75%` `2K-4K` window-length token share verified from actual tensor shapes.
6. Sealed `Equal-11` (`2K` and `8K`) strictly equal token and window counts across all 11
   canonical domains (`1/11` weight each), `OOD-15` cross-disjointness (`<= 1.0%`), `32K`
   needle span validity, SHA-256 seal integrity, and DS41 vocabulary bounds `[0, 129280)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
from safetensors.numpy import load_file as load_safetensors_np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.build_disjoint_splits import (
    ALL_POSSIBLE_SPLITS,
    DEFAULT_BOILERPLATE_MAX_HASHES,
    DEFAULT_BOILERPLATE_MAX_PVAL_FRAC,
    DEFAULT_MAX_CLUSTER_FRACTION,
    DEFAULT_MAX_UPSAMPLE_MULTIPLICITY,
    DOMAIN_SHARE_CAPS,
    DS41_VOCAB_SIZE,
    QAD_LONG_WINDOW_SHARE,
    QAD_RAW_COMPLEMENT_SHARES,
    QAD_ROLLOUT_SHARE,
    SPLIT_ORDER,
    hash_13grams,
    merge_13gram_arrays,
    passes_13gram_screen,
)
from data.build_equal11_eval import EQUAL11_DOMAINS, OOD15_DOMAINS


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_tensor_13grams(path: Path) -> tuple[np.ndarray, tuple[int, ...], int, int]:
    """Load `input_ids` from a `.safetensors` file and compute all per-window 13-grams."""
    data = load_safetensors_np(str(path))
    if "input_ids" not in data:
        raise KeyError(f"Missing 'input_ids' tensor in {path}")
    arr = data["input_ids"]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [N, L] input_ids in {path}, got shape {arr.shape}")
    min_id = int(arr.min()) if arr.size > 0 else 0
    max_id = int(arr.max()) if arr.size > 0 else 0
    chunks = [hash_13grams(row) for row in arr]
    return merge_13gram_arrays(chunks), tuple(int(x) for x in arr.shape), min_id, max_id


def _contains_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> bool:
    if not needle:
        return True
    m = len(needle)
    for i in range(len(haystack) - m + 1):
        if list(haystack[i : i + m]) == list(needle):
            return True
    return False


def verify_split_assignments(splits_dir: Path) -> tuple[list[str], dict[str, Any]]:
    """Check zero shared cluster_id, source_id_stem, and first_user_turn_sha256 across splits."""
    errors: list[str] = []
    assign_dir = splits_dir / "split_assignments"
    if not assign_dir.is_dir():
        return [f"Missing split_assignments directory: {assign_dir}"], {}

    clusters_by_split: dict[str, set[str]] = {}
    stems_by_split: dict[str, set[str]] = {}
    turns_by_split: dict[str, set[str]] = {}
    row_counts: dict[str, int] = {}
    cal_w2_shared_clusters = 0

    dropped_high_df_turns: set[str] = set()
    manifest_p = splits_dir / "splits_manifest.json"
    if manifest_p.is_file():
        m_doc = json.loads(manifest_p.read_text(encoding="utf-8"))
        dropped_high_df_turns = set(
            m_doc.get("clustering", {}).get("dropped_high_df_turn_keys", {}).keys()
        )
        max_up = int(m_doc.get("max_upsample_multiplicity", 1))
        if max_up > DEFAULT_MAX_UPSAMPLE_MULTIPLICITY:
            errors.append(
                f"Upsampling multiplicity {max_up}x exceeds cap <= {DEFAULT_MAX_UPSAMPLE_MULTIPLICITY}x"
            )
        tot_r = int(m_doc.get("clustering", {}).get("total_rows", 0))
        l_frac = float(m_doc.get("clustering", {}).get("largest_cluster_fraction", 0.0))
        if tot_r >= 1000 and l_frac > DEFAULT_MAX_CLUSTER_FRACTION:
            errors.append(
                f"Giant-component violation: largest cluster fraction {l_frac*100:.3f}% > "
                f"{DEFAULT_MAX_CLUSTER_FRACTION*100:.3f}%"
            )

    for s in ALL_POSSIBLE_SPLITS:
        p = assign_dir / f"{s}.parquet"
        if not p.is_file():
            if s in SPLIT_ORDER:
                errors.append(f"Missing split assignment file: {p}")
            continue
        pf = pq.ParquetFile(str(p))
        cols = ["cluster_id", "source_id_stem", "first_user_turn_sha256", "split"]
        has_w2 = "cal_w2_fold" in set(pf.schema_arrow.names)
        if has_w2:
            cols.append("cal_w2_fold")
        t = pq.read_table(str(p), columns=cols)
        row_counts[s] = t.num_rows
        declared_splits = set(t["split"].to_pylist())
        if declared_splits and declared_splits != {s}:
            errors.append(f"Split column mismatch in {p}: found {sorted(declared_splits)}")
        cids = t["cluster_id"].to_pylist()
        clusters_by_split[s] = set(cids)
        stems_by_split[s] = set(t["source_id_stem"].to_pylist())
        turns_by_split[s] = {
            th for th in t["first_user_turn_sha256"].to_pylist() if th not in dropped_high_df_turns
        }
        if s == "P_CAL" and has_w2:
            folds = t["cal_w2_fold"].to_pylist()
            tr_c = {c for c, f in zip(cids, folds) if f == "train_85"}
            gd_c = {c for c, f in zip(cids, folds) if f == "guard_15"}
            cal_w2_shared_clusters = len(tr_c & gd_c)
            if cal_w2_shared_clusters > 0:
                errors.append(
                    f"P_CAL W2 guard fold leakage: {cal_w2_shared_clusters} shared cluster_id(s) "
                    f"between train_85 and guard_15"
                )

    pair_overlaps: dict[str, dict[str, int]] = {}
    present = [s for s in ALL_POSSIBLE_SPLITS if s in clusters_by_split]
    for i, s1 in enumerate(present):
        for s2 in present[i + 1 :]:
            c_ov = len(clusters_by_split[s1] & clusters_by_split[s2])
            st_ov = len(stems_by_split[s1] & stems_by_split[s2])
            tr_ov = len(turns_by_split[s1] & turns_by_split[s2])
            pair_overlaps[f"{s1}_vs_{s2}"] = {
                "shared_clusters": c_ov,
                "shared_source_id_stems": st_ov,
                "shared_first_user_turn_sha256": tr_ov,
            }
            if c_ov > 0:
                errors.append(f"Leakage: {c_ov} shared cluster_id(s) between {s1} and {s2}")
            if st_ov > 0:
                errors.append(f"Leakage: {st_ov} shared source_id_stem(s) between {s1} and {s2}")
            if tr_ov > 0:
                errors.append(
                    f"Leakage: {tr_ov} shared first_user_turn_sha256(s) between {s1} and {s2}"
                )

    return errors, {
        "row_counts": row_counts,
        "cluster_counts": {s: len(v) for s, v in clusters_by_split.items()},
        "cal_w2_shared_clusters": cal_w2_shared_clusters,
        "pair_overlaps": pair_overlaps,
    }


def verify_sealed_eval_suite(
    eval_dir: Path,
    *,
    max_overlap: float = 0.01,
) -> tuple[list[str], dict[str, Any], np.ndarray]:
    """Verify Equal-11 (2K & 8K), OOD-15, and 32K seals directly from `.safetensors` files."""
    errors: list[str] = []
    seal_path = eval_dir / "eval_seal.json"
    if not seal_path.is_file():
        return [f"Missing eval_seal.json in {eval_dir}"], {}, np.empty(0, dtype=np.uint64)

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    e11_meta = seal.get("equal11", {})
    ood_meta = seal.get("ood15", {})
    lc_meta = seal.get("longctx_32k", {})

    # 1. Verify Equal-11 strict equal-domain counts (>= 2 per domain), token counts, SHA-256 seals, and vocab bounds.
    e11_grams_chunks: list[np.ndarray] = []
    e11_summary: dict[str, Any] = {}
    suites_present = e11_meta.get("suites", {})
    length_specs = [
        ("equal11_2k", 2048, True),
        ("equal11_8k", 8192, True),
        ("equal11_16k", 16384, False),
        ("equal11_32k", 32768, False),
    ]
    for suite_key, expected_len, required in length_specs:
        suite = suites_present.get(suite_key)
        if not suite:
            if required:
                errors.append(f"Missing Equal-11 suite '{suite_key}' in eval_seal.json")
            continue
        domains_dict = suite.get("domains", {})
        present_domains = set(domains_dict.keys())
        expected_domains = set(EQUAL11_DOMAINS)
        if present_domains != expected_domains:
            errors.append(
                f"Equal-11 suite '{suite_key}' domain set mismatch: "
                f"missing={sorted(expected_domains - present_domains)}, "
                f"extra={sorted(present_domains - expected_domains)}"
            )
            continue

        per_dom_tokens: dict[str, int] = {}
        per_dom_windows: dict[str, int] = {}
        for dom in EQUAL11_DOMAINS:
            info = domains_dict[dom]
            fpath = Path(info["path"])
            if not fpath.is_file():
                errors.append(f"Missing Equal-11 file for {suite_key}/{dom}: {fpath}")
                continue
            actual_sha = _sha256_file(fpath)
            if actual_sha != info.get("sha256"):
                errors.append(f"SHA-256 mismatch for {fpath}")
            grams, shape, min_id, max_id = _extract_tensor_13grams(fpath)
            e11_grams_chunks.append(grams)
            if shape[1] != expected_len:
                errors.append(f"{suite_key}/{dom}: expected seq_len={expected_len}, got {shape[1]}")
            if min_id < 0 or max_id >= DS41_VOCAB_SIZE:
                errors.append(
                    f"{suite_key}/{dom}: token IDs [{min_id}, {max_id}] outside [0, {DS41_VOCAB_SIZE})"
                )
            if abs(float(info.get("weight", 0.0)) - 1.0 / 11.0) > 1e-12:
                errors.append(
                    f"{suite_key}/{dom}: domain weight {info.get('weight')} != exact 1/11"
                )
            per_dom_windows[dom] = shape[0]
            per_dom_tokens[dom] = shape[0] * shape[1]

        if len(set(per_dom_windows.values())) != 1:
            errors.append(
                f"Equal-11 HARD 12-07 violation in {suite_key}: unequal window counts {per_dom_windows}"
            )
        if per_dom_windows and min(per_dom_windows.values()) < 2:
            errors.append(
                f"Equal-11 paired bootstrap violation in {suite_key}: "
                f"min windows per domain is {min(per_dom_windows.values())} (< 2; need >= 22 total)"
            )
        if len(set(per_dom_tokens.values())) != 1:
            errors.append(
                f"Equal-11 HARD 12-07 violation in {suite_key}: unequal token counts {per_dom_tokens}"
            )
        comb_path = Path(suite["combined_path"])
        if not comb_path.is_file():
            errors.append(f"Missing combined Equal-11 file: {comb_path}")
        elif _sha256_file(comb_path) != suite.get("combined_sha256"):
            errors.append(f"SHA-256 mismatch for combined file {comb_path}")
        e11_summary[suite_key] = {
            "per_domain_windows": per_dom_windows,
            "per_domain_tokens": per_dom_tokens,
        }

    e11_grams = merge_13gram_arrays(e11_grams_chunks)

    # 2. Verify OOD-15 integrity and <= 1.0% cross-overlap against Equal-11.
    ood_grams_chunks: list[np.ndarray] = []
    ood_max_e11_overlap = 0.0
    ood_domains_dict = ood_meta.get("domains", {})
    if set(ood_domains_dict.keys()) != set(OOD15_DOMAINS):
        errors.append(
            f"OOD-15 domain mismatch: missing={sorted(set(OOD15_DOMAINS) - set(ood_domains_dict.keys()))}"
        )
    else:
        for dom in OOD15_DOMAINS:
            info = ood_domains_dict[dom]
            fpath = Path(info["path"])
            if not fpath.is_file():
                errors.append(f"Missing OOD-15 file for {dom}: {fpath}")
                continue
            if _sha256_file(fpath) != info.get("sha256"):
                errors.append(f"SHA-256 mismatch for OOD-15 file {fpath}")
            arr = load_safetensors_np(str(fpath))["input_ids"]
            for w_idx, row in enumerate(arr):
                ok_ood, _h, _t, frac = passes_13gram_screen(row, e11_grams, max_overlap=max_overlap)
                if frac > ood_max_e11_overlap:
                    ood_max_e11_overlap = frac
                if not ok_ood:
                    errors.append(
                        f"OOD-15 '{dom}' window {w_idx} exceeds {max_overlap*100:.2f}% overlap "
                        f"with Equal-11 ({frac*100:.3f}%)"
                    )
                ood_grams_chunks.append(hash_13grams(row))
    ood_grams = merge_13gram_arrays(ood_grams_chunks)

    # 3. Verify 32K LongCtx DSA recall / needle windows.
    lc_grams = np.empty(0, dtype=np.uint64)
    lc_path = Path(lc_meta.get("path", ""))
    if not lc_path.is_file():
        errors.append(f"Missing LongCtx-32K file: {lc_path}")
    else:
        if _sha256_file(lc_path) != lc_meta.get("sha256"):
            errors.append(f"SHA-256 mismatch for LongCtx-32K file {lc_path}")
        lc_arr = load_safetensors_np(str(lc_path))["input_ids"]
        expected_lc_len = int(lc_meta.get("seq_len", 32768))
        if lc_arr.ndim != 2 or lc_arr.shape[1] != expected_lc_len:
            errors.append(
                f"LongCtx-32K shape mismatch: got {lc_arr.shape}, expected seq_len={expected_lc_len}"
            )
        if lc_arr.size > 0 and (int(lc_arr.min()) < 0 or int(lc_arr.max()) >= DS41_VOCAB_SIZE):
            errors.append("LongCtx-32K token IDs outside DS41 vocab bounds")
        lc_chunks: list[np.ndarray] = []
        for w_meta in lc_meta.get("windows", []):
            w_idx = int(w_meta["window_idx"])
            row = lc_arr[w_idx]
            lc_chunks.append(hash_13grams(row))
            ns = int(w_meta["needle_token_start"])
            ne = int(w_meta["needle_token_end"])
            qs = int(w_meta["query_token_start"])
            qe = int(w_meta["query_token_end"])
            ans_ids = [int(x) for x in w_meta["expected_answer_ids"]]
            if not (0 <= ns < ne <= qs < qe <= lc_arr.shape[1]):
                errors.append(f"LongCtx-32K window {w_idx} has invalid needle/query span bounds")
                continue
            if not _contains_subsequence(row[ns:ne].tolist(), ans_ids):
                errors.append(
                    f"LongCtx-32K window {w_idx} needle span [{ns}:{ne}] missing expected_answer_ids"
                )
            if not _contains_subsequence(row[qs:qe].tolist(), ans_ids):
                errors.append(
                    f"LongCtx-32K window {w_idx} query span [{qs}:{qe}] missing expected_answer_ids"
                )
        lc_grams = merge_13gram_arrays(lc_chunks)

    all_eval_grams = merge_13gram_arrays([e11_grams, ood_grams, lc_grams])
    summary = {
        "equal11": e11_summary,
        "ood15_max_overlap_vs_equal11": ood_max_e11_overlap,
        "longctx_32k_windows": len(lc_meta.get("windows", [])),
        "total_eval_unique_13grams": int(all_eval_grams.size),
    }
    return errors, summary, all_eval_grams


def verify_all(
    *,
    splits_dir: Path,
    eval_dir: Path | None = None,
    max_overlap: float = 0.01,
    blend_share_tol: float = 0.005,
    long_share_tol: float = 1e-6,
) -> dict[str, Any]:
    """Run all fail-closed leakage, domain-cap, blend, and eval-seal verifications."""
    errors: list[str] = []

    # 1. Split cluster / stem / first_user_turn disjointness.
    assign_errors, assign_report = verify_split_assignments(splits_dir)
    errors.extend(assign_errors)

    # 2. Sealed eval suite verification (if provided).
    eval_grams = np.empty(0, dtype=np.uint64)
    eval_report: dict[str, Any] = {}
    if eval_dir is not None:
        e_errs, eval_report, eval_grams = verify_sealed_eval_suite(eval_dir, max_overlap=max_overlap)
        errors.extend(e_errs)

    # 3. Manifest & tensor-level 13-gram overlap + domain caps + 55/45 + 25% 8K-16K check.
    manifest_path = splits_dir / "splits_manifest.json"
    if not manifest_path.is_file():
        errors.append(f"Missing splits_manifest.json in {splits_dir}")
        return {
            "passed": False,
            "error_count": len(errors),
            "errors": errors,
            "assignments": assign_report,
            "eval": eval_report,
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits_m = manifest.get("splits", {})

    # Reconstruct P_VAL 13-grams directly from P_VAL.safetensors.
    pval_path = Path(splits_m.get("P_VAL", {}).get("path", ""))
    if not pval_path.is_file():
        errors.append(f"Missing P_VAL pack: {pval_path}")
        pval_grams = np.empty(0, dtype=np.uint64)
    else:
        pval_grams, pval_shape, pval_min, pval_max = _extract_tensor_13grams(pval_path)
        if pval_min < 0 or pval_max >= DS41_VOCAB_SIZE:
            errors.append(f"P_VAL token IDs outside [0, {DS41_VOCAB_SIZE})")

    # Load and strictly bound optional rollout-template boilerplate exclusions (applied ONLY to P_VAL,
    # NEVER to external Equal-11 / OOD-15 / LongCtx-32K eval suites!).
    bp_meta = manifest.get("boilerplate_13grams", {})
    bp_path = Path(bp_meta.get("path", "")) if bp_meta.get("path") else None
    boilerplate_grams = np.empty(0, dtype=np.uint64)
    if bp_path is not None and bp_path.is_file():
        boilerplate_grams = np.unique(np.load(str(bp_path)).astype(np.uint64, copy=False).ravel())
        if boilerplate_grams.size > DEFAULT_BOILERPLATE_MAX_HASHES:
            errors.append(
                f"boilerplate_13grams count {boilerplate_grams.size:,} exceeds cap "
                f"{DEFAULT_BOILERPLATE_MAX_HASHES:,}"
            )
        if pval_grams.size > 0 and (boilerplate_grams.size / pval_grams.size) > DEFAULT_BOILERPLATE_MAX_PVAL_FRAC + 1e-9:
            errors.append(
                f"boilerplate_13grams excludes {100.0 * boilerplate_grams.size / pval_grams.size:.2f}% "
                f"of P_VAL 13-grams (> {DEFAULT_BOILERPLATE_MAX_PVAL_FRAC*100:.1f}% cap)"
            )

    pval_grams_effective = (
        np.setdiff1d(pval_grams, boilerplate_grams, assume_unique=True)
        if boilerplate_grams.size > 0 and pval_grams.size > 0
        else pval_grams
    )
    # External eval_grams are NEVER filtered by boilerplate exclusions!
    forbidden_for_train = merge_13gram_arrays([eval_grams, pval_grams_effective])

    # Check P_VAL itself against external eval suites.
    pval_max_eval_overlap = 0.0
    if pval_path.is_file() and eval_grams.size > 0:
        arr = load_safetensors_np(str(pval_path))["input_ids"]
        for idx, row in enumerate(arr):
            ok_val, _h, _t, frac = passes_13gram_screen(row, eval_grams, max_overlap=max_overlap)
            if frac > pval_max_eval_overlap:
                pval_max_eval_overlap = frac
            if not ok_val:
                errors.append(
                    f"P_VAL window {idx} exceeds {max_overlap*100:.2f}% 13-gram overlap vs eval "
                    f"({frac*100:.3f}%)"
                )

    # Check every training/calibration/draft pack window against {P_VAL, Equal-11, OOD-15, 32K}.
    pack_overlap_stats: dict[str, dict[str, Any]] = {}
    packs_to_check: list[tuple[str, Path]] = []
    for split_key in ("P_CAL", "P_DRAFT"):
        p_str = splits_m.get(split_key, {}).get("path", "")
        if not p_str or not Path(p_str).is_file():
            errors.append(f"Missing {split_key} pack: {p_str}")
        else:
            packs_to_check.append((split_key, Path(p_str)))

    qad_m = splits_m.get("P_QAD", {})
    qad_pack_files = qad_m.get("pack_files", {})
    if not qad_pack_files:
        errors.append("Missing P_QAD pack_files in splits_manifest.json")

    actual_qad_long_tokens = 0
    actual_qad_short_tokens = 0
    for fname, pinfo in sorted(qad_pack_files.items()):
        fpath = Path(pinfo["path"])
        if not fpath.is_file():
            errors.append(f"Missing P_QAD pack file: {fpath}")
            continue
        if "sha256" in pinfo and _sha256_file(fpath) != pinfo["sha256"]:
            errors.append(f"SHA-256 mismatch for P_QAD pack {fpath}")
        packs_to_check.append((f"P_QAD/{fname}", fpath))
        arr = load_safetensors_np(str(fpath))["input_ids"]
        if arr.ndim != 2:
            errors.append(f"P_QAD pack {fname} is not 2D: {arr.shape}")
            continue
        seq_len = int(arr.shape[1])
        toks = int(arr.size)
        if 8192 <= seq_len <= 16384:
            actual_qad_long_tokens += toks
        elif 2048 <= seq_len <= 4096:
            actual_qad_short_tokens += toks
        else:
            errors.append(
                f"P_QAD pack {fname} seq_len={seq_len} outside expected 2K-4K or 8K-16K buckets"
            )

    for label, fpath in packs_to_check:
        arr = load_safetensors_np(str(fpath))["input_ids"]
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= DS41_VOCAB_SIZE):
            errors.append(f"{label}: token IDs outside [0, {DS41_VOCAB_SIZE})")
        max_frac = 0.0
        violations = 0
        for idx, row in enumerate(arr):
            ok_row, _h, _t, frac = passes_13gram_screen(
                row, forbidden_for_train, max_overlap=max_overlap
            )
            if frac > max_frac:
                max_frac = frac
            if not ok_row:
                violations += 1
        pack_overlap_stats[label] = {
            "windows": int(arr.shape[0]),
            "seq_len": int(arr.shape[1]),
            "max_13gram_overlap": max_frac,
            "violating_windows": violations,
        }
        if violations > 0:
            errors.append(
                f"13-gram leakage in {label}: {violations} window(s) exceed "
                f"{max_overlap*100:.2f}% (max={max_frac*100:.3f}%)"
            )

    # 4. Domain-share caps on P_CAL and P_QAD strictly by TOKEN SHARE (swe <= 12%, tool_agentic <= 13%).
    cap_checks: dict[str, dict[str, float]] = {}
    for split_key, dom_key in (("P_CAL", "domain_tokens"), ("P_QAD", "combined_domain_tokens")):
        sm = splits_m.get(split_key, {})
        dom_toks = sm.get(dom_key, {})
        tok_denom = int(sum(int(v) for v in dom_toks.values()))
        recomputed_swe = int(dom_toks.get("swe", 0)) / tok_denom if tok_denom > 0 else 0.0
        recomputed_ta = int(dom_toks.get("tool_agentic", 0)) / tok_denom if tok_denom > 0 else 0.0
        swe_sh = max(float(sm.get("swe_share", 0.0)), recomputed_swe)
        ta_sh = max(float(sm.get("tool_agentic_share", 0.0)), recomputed_ta)
        cap_checks[split_key] = {
            "swe_token_share": swe_sh,
            "tool_agentic_token_share": ta_sh,
            "token_denominator": tok_denom,
        }
        if swe_sh > DOMAIN_SHARE_CAPS["swe"] + 1e-9:
            errors.append(
                f"{split_key} swe_share={swe_sh*100:.3f}% (token share) exceeds cap "
                f"{DOMAIN_SHARE_CAPS['swe']*100:.1f}%"
            )
        if ta_sh > DOMAIN_SHARE_CAPS["tool_agentic"] + 1e-9:
            errors.append(
                f"{split_key} tool_agentic_share={ta_sh*100:.3f}% (token share) exceeds cap "
                f"{DOMAIN_SHARE_CAPS['tool_agentic']*100:.1f}%"
            )

    # 5. Exact 25% 8K-16K share and 55/45 Equal-11 rebalance checks on P_QAD.
    actual_qad_total = actual_qad_long_tokens + actual_qad_short_tokens
    actual_long_share = actual_qad_long_tokens / actual_qad_total if actual_qad_total > 0 else 0.0
    actual_short_share = actual_qad_short_tokens / actual_qad_total if actual_qad_total > 0 else 0.0
    if actual_qad_total == 0:
        errors.append("P_QAD has 0 total tokens across pack files")
    elif abs(actual_long_share - QAD_LONG_WINDOW_SHARE) > long_share_tol:
        errors.append(
            f"P_QAD 8K-16K token share is {actual_long_share*100:.4f}%, "
            f"expected exact {QAD_LONG_WINDOW_SHARE*100:.1f}% (tol={long_share_tol})"
        )

    rollout_share = float(qad_m.get("rollout_share", 0.0))
    raw_share = float(qad_m.get("raw_complement_share", 0.0))
    if abs(rollout_share - QAD_ROLLOUT_SHARE) > blend_share_tol:
        errors.append(
            f"P_QAD rollout_share={rollout_share*100:.3f}% deviates from "
            f"{QAD_ROLLOUT_SHARE*100:.1f}% (tol={blend_share_tol*100:.2f}%)"
        )
    if abs(raw_share - (1.0 - QAD_ROLLOUT_SHARE)) > blend_share_tol:
        errors.append(
            f"P_QAD raw_complement_share={raw_share*100:.3f}% deviates from 45.0%"
        )

    raw_dom_shares = qad_m.get("raw_complement_domain_shares", {})
    for dom, target_sh in QAD_RAW_COMPLEMENT_SHARES.items():
        actual_sh = float(raw_dom_shares.get(dom, 0.0))
        if abs(actual_sh - target_sh) > blend_share_tol:
            errors.append(
                f"P_QAD raw complement domain '{dom}' share={actual_sh*100:.3f}% deviates from "
                f"target {target_sh*100:.2f}%"
            )

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "share_alike_flagged": bool(manifest.get("share_alike_flagged", False)),
        "license_audit": manifest.get("license_audit", {}),
        "assignments": assign_report,
        "eval": eval_report,
        "pval_max_overlap_vs_eval": pval_max_eval_overlap,
        "pack_13gram_checks": pack_overlap_stats,
        "domain_cap_checks": cap_checks,
        "qad_balance": {
            "actual_qad_total_tokens": actual_qad_total,
            "actual_long_8k_16k_tokens": actual_qad_long_tokens,
            "actual_long_8k_16k_share": actual_long_share,
            "actual_short_2k_4k_tokens": actual_qad_short_tokens,
            "actual_short_2k_4k_share": actual_short_share,
            "rollout_share": rollout_share,
            "raw_complement_share": raw_share,
            "raw_complement_domain_shares": raw_dom_shares,
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fail-closed zero-leakage and balance verifier for TrellisMX v2 datasets."
    )
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--max-overlap", type=float, default=0.01)
    parser.add_argument("--blend-share-tol", type=float, default=0.005)
    parser.add_argument("--long-share-tol", type=float, default=1e-6)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = verify_all(
        splits_dir=args.splits_dir,
        eval_dir=args.eval_dir,
        max_overlap=args.max_overlap,
        blend_share_tol=args.blend_share_tol,
        long_share_tol=args.long_share_tol,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
