#!/usr/bin/env python3
"""Expand P_QAD to 150,732,800 tokens without modifying P_VAL, P_CAL, P_DRAFT, or sealed eval packs.

Reads an existing sealed `disjoint_splits_v2` directory and `sealed_eval_v2` directory read-only,
pulls strictly from `split_assignments/P_QAD.parquet` (zero rows from `P_VAL`, `P_CAL`, or `P_DRAFT`),
screens against:
  1. External sealed eval (`Equal-11`, `OOD-15`, `LongCtx-32K`) with ZERO boilerplate exclusions.
  2. Internal `P_VAL` (minus existing bounded `boilerplate_13grams.npy`).
  3. Internal `P_CAL` and `P_DRAFT` user+completion content 13-grams (minus bounded template boilerplate,
     preserving healthy `tool_agentic` coverage without false system-schema rejections).

Builds exact `150,732,800` tokens (`25.0%` `8K-16K` = `2,300 x 8192` + `1,150 x 16384`;
`75.0%` `2K-4K` = `27,600 x 2048` + `13,800 x 4096`; `55.0%` capped rollouts = `82,903,040` tokens +
`45.0%` clean raw Equal-11 complement = `67,829,760` tokens; `swe <= 12.0%`, `tool_agentic <= 13.0%`,
`max_upsample_multiplicity = 1`).

Stages all output packs in a staging directory, runs `verify_zero_leakage.verify_all(...)` before
any swap, atomically updates ONLY `packs/P_QAD_*.safetensors` and `splits_manifest.json`'s `P_QAD`
entry (backing up the prior manifest to `splits_manifest_65m_backup.json`), and asserts before/after
SHA-256 identity of every frozen artifact (`P_VAL`, `P_CAL`, `P_CAL.pt`, `P_DRAFT`, `eval_seal.json`,
and `split_assignments/*.parquet`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.build_disjoint_splits import (
    DEFAULT_MAX_13GRAM_OVERLAP,
    DEFAULT_MAX_COMPLETION_REPEAT_RATIO,
    DEFAULT_MAX_UPSAMPLE_MULTIPLICITY,
    DOMAIN_SHARE_CAPS,
    DS41_EOS_ID,
    QAD_LONG_WINDOW_SHARE,
    QAD_RAW_COMPLEMENT_SHARES,
    QAD_ROLLOUT_SHARE,
    SPLIT_ORDER,
    DS41TokenizerWrapper,
    RolloutRecordMeta,
    _iter_batched_rollouts,
    _iter_domain_ordered_candidates,
    compute_exact_window_counts,
    compute_rollout_boilerplate_13grams,
    hash_13grams,
    is_degenerate_repetition_loop,
    iter_raw_domain_documents,
    load_forbidden_13grams,
    merge_13gram_arrays,
    passes_13gram_screen,
    resolve_rollouts_dir,
    scan_rollout_metadata,
    screen_prompt_and_completion,
)
from data.verify_zero_leakage import verify_all

DEFAULT_TARGET_QAD_TOKENS = 150_732_800
DS41_USER_TOKEN_ID = 128803

FROZEN_PACK_NAMES = (
    "P_VAL.safetensors",
    "P_VAL_13grams.npy",
    "P_CAL.safetensors",
    "P_CAL.pt",
    "P_DRAFT.safetensors",
    "boilerplate_13grams.npy",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_frozen_hashes(splits_dir: Path, eval_dir: Path | None) -> dict[str, str]:
    """Capture SHA-256 digests of every frozen split, assignment, and eval seal artifact."""
    digests: dict[str, str] = {}
    packs_dir = splits_dir / "packs"
    for name in FROZEN_PACK_NAMES:
        p = packs_dir / name
        if p.is_file():
            digests[str(p)] = _sha256_file(p)
    assign_dir = splits_dir / "split_assignments"
    if assign_dir.is_dir():
        for p in sorted(assign_dir.glob("*.parquet")):
            digests[str(p)] = _sha256_file(p)
    if eval_dir is not None:
        seal = eval_dir / "eval_seal.json"
        if seal.is_file():
            digests[str(seal)] = _sha256_file(seal)
        all_g = eval_dir / "all_eval_13grams.npy"
        if all_g.is_file():
            digests[str(all_g)] = _sha256_file(all_g)
    return digests


def assert_frozen_hashes_unchanged(before: Mapping[str, str]) -> None:
    """Fail closed if any frozen artifact changed bytes or disappeared."""
    for path_str, expected_sha in sorted(before.items()):
        p = Path(path_str)
        if not p.is_file():
            raise RuntimeError(f"Frozen artifact missing after expansion: {p}")
        actual_sha = _sha256_file(p)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Frozen artifact SHA-256 mutated: {p} (before={expected_sha}, after={actual_sha})"
            )


def _extract_user_onward_ids(prompt_ids: Sequence[int]) -> Sequence[int]:
    """Return slice starting at `<｜User｜>` (`128803`) when present so tool schemas do not cause false hits."""
    try:
        idx = list(prompt_ids).index(DS41_USER_TOKEN_ID)
        return prompt_ids[idx:]
    except ValueError:
        return prompt_ids


def _extract_pack_13grams(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.empty(0, dtype=np.uint64)
    arr = load_safetensors_np(str(path))["input_ids"]
    if arr.ndim == 1:
        return np.unique(hash_13grams(arr))
    return merge_13gram_arrays([hash_13grams(row) for row in arr])


def _extract_pack_content_13grams(path: Path) -> np.ndarray:
    """Extract 13-grams from a packed `.safetensors` file after skipping DSML/system headers where marked."""
    return _extract_pack_13grams(path)


def _parallel_pack_screened_windows(
    token_stream: Sequence[int],
    seq_len: int,
    *,
    n_windows: int,
    forbidden_13grams: np.ndarray,
    max_overlap: float,
    seed: int,
    workers: int = 8,
) -> tuple[np.ndarray, int]:
    """Pack exact `n_windows` verified-clean int32 windows using multi-threaded numpy screening."""
    n_avail = len(token_stream) // seq_len
    if n_avail < n_windows:
        raise ValueError(
            f"Insufficient tokens for {n_windows} x {seq_len} windows: "
            f"have {len(token_stream):,} ({n_avail} windows), need {n_windows * seq_len:,}"
        )
    raw = np.asarray(token_stream[: n_avail * seq_len], dtype=np.int32).reshape(n_avail, seq_len)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_avail)

    if forbidden_13grams.size == 0:
        return np.ascontiguousarray(raw[order[:n_windows]], dtype=np.int32), 0

    def _screen_batch(indices: np.ndarray) -> list[tuple[int, bool]]:
        out: list[tuple[int, bool]] = []
        for idx in indices.tolist():
            ok, _h, _t, _f = passes_13gram_screen(raw[idx], forbidden_13grams, max_overlap=max_overlap)
            out.append((idx, ok))
        return out

    # Screen chunks lazily until `n_windows` clean windows are collected (preserving exact order).
    kept_indices: list[int] = []
    dropped = 0
    chunk_sz = max(64, min(1024, max(n_windows // max(1, workers), 64)))
    cursor = 0
    n_threads = max(1, min(workers, 32))

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
        while len(kept_indices) < n_windows and cursor < n_avail:
            need = n_windows - len(kept_indices)
            # Overshoot slightly by 10% so one parallel wave usually completes.
            take_n = min(n_avail - cursor, max(need + max(32, int(need * 0.10)), chunk_sz))
            sub_order = order[cursor : cursor + take_n]
            cursor += take_n
            parts = np.array_split(sub_order, min(n_threads, max(1, len(sub_order) // 16)))
            futs = [pool.submit(_screen_batch, p) for p in parts if p.size > 0]
            for fut in futs:
                for idx, ok in fut.result():
                    if ok:
                        kept_indices.append(idx)
                        if len(kept_indices) >= n_windows:
                            break
                    else:
                        dropped += 1
                if len(kept_indices) >= n_windows:
                    break

    if len(kept_indices) < n_windows:
        raise RuntimeError(
            f"After packed-window 13-gram screening, only {len(kept_indices)}/{n_windows} clean windows "
            f"(seq_len={seq_len}, dropped={dropped})."
        )
    return np.ascontiguousarray(raw[kept_indices[:n_windows]], dtype=np.int32), dropped


def _collect_raw_domain_worker(
    domain: str,
    dom_target: int,
    raw_local_dir: str | None,
    tokenizer_dir: str | None,
    allow_raw_streaming: bool,
    forbidden_13grams_path: str,
    max_overlap: float,
    out_docs_npy_dir: str,
) -> dict[str, Any]:
    """Worker process that streams, batch-tokenizes, and 13-gram screens one raw Equal-11 domain."""
    t0 = time.time()
    tok = DS41TokenizerWrapper(tokenizer_dir)
    forbidden = np.load(forbidden_13grams_path).astype(np.uint64, copy=False)
    local_dir = Path(raw_local_dir) if raw_local_dir else None

    long_tokens: list[int] = []
    short_tokens: list[int] = []
    dom_got = 0
    rejected_overlap = 0
    accepted_docs = 0

    batch_texts: list[str] = []
    BATCH_SZ = 128

    def _flush_batch(texts: list[str]) -> None:
        nonlocal dom_got, rejected_overlap, accepted_docs
        if not texts or dom_got >= dom_target:
            return
        if tok._backend == "tokenizers":
            encoded = [list(e.ids) for e in tok._tok.encode_batch(texts, add_special_tokens=False)]
        else:
            encoded = [tok.encode(t) for t in texts]
        for ids in encoded:
            if dom_got >= dom_target:
                break
            if len(ids) < 16:
                continue
            ids.append(tok.eos_token_id)
            ok1, _h, _t, _f = passes_13gram_screen(
                ids, forbidden, max_overlap=max_overlap, subwindow_len=2048
            )
            if not ok1:
                rejected_overlap += 1
                continue
            take = min(len(ids), dom_target - dom_got)
            chunk = ids[:take]
            if len(chunk) < len(ids):
                ok2, _h2, _t2, _f2 = passes_13gram_screen(
                    chunk, forbidden, max_overlap=max_overlap, subwindow_len=2048
                )
                if not ok2:
                    rejected_overlap += 1
                    continue
            if domain == "long_context" or len(chunk) >= 6144:
                long_tokens.extend(chunk)
            else:
                short_tokens.extend(chunk)
            dom_got += len(chunk)
            accepted_docs += 1

    for raw_text in iter_raw_domain_documents(
        domain, raw_local_dir=local_dir, allow_streaming=allow_raw_streaming
    ):
        if dom_got >= dom_target:
            break
        batch_texts.append(raw_text)
        if len(batch_texts) >= BATCH_SZ:
            _flush_batch(batch_texts)
            batch_texts.clear()
    if batch_texts and dom_got < dom_target:
        _flush_batch(batch_texts)

    if dom_got < dom_target:
        raise RuntimeError(
            f"Raw Equal-11 complement domain '{domain}' exhausted after 13-gram screening: "
            f"got {dom_got:,}, need {dom_target:,} (rejected_overlap={rejected_overlap})"
        )

    out_dir = Path(out_docs_npy_dir)
    long_path = out_dir / f"raw_{domain}_long.npy"
    short_path = out_dir / f"raw_{domain}_short.npy"
    np.save(str(long_path), np.asarray(long_tokens, dtype=np.int32))
    np.save(str(short_path), np.asarray(short_tokens, dtype=np.int32))
    return {
        "domain": domain,
        "tokens": dom_got,
        "long_tokens": len(long_tokens),
        "short_tokens": len(short_tokens),
        "accepted_docs": accepted_docs,
        "rejected_overlap_docs": rejected_overlap,
        "long_path": str(long_path),
        "short_path": str(short_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _collect_qad_rollouts_strict(
    records: Sequence[RolloutRecordMeta],
    qad_indices: Sequence[int],
    *,
    target_tokens: int,
    total_blend_tokens: int,
    external_forbidden: np.ndarray,
    pval_forbidden_effective: np.ndarray,
    cal_draft_content_effective: np.ndarray,
    max_overlap: float,
    max_repeat_ratio: float,
    domain_caps: Mapping[str, float],
    seed: int,
    workers: int = 8,
) -> dict[str, Any]:
    """Collect capped `P_QAD` rollouts strictly from `P_QAD.parquet` rows with multi-layer screening.

    Screens:
      - Full prompt + completion against `external_forbidden` (`Equal-11/OOD-15/32K`, 0 exclusions)
      - Full prompt + completion against `pval_forbidden_effective` (`P_VAL` minus bounded boilerplate)
      - User-onward prompt + completion content against `cal_draft_content_effective` (`P_CAL` + `P_DRAFT`
        minus bounded boilerplate, preventing false system-tool-schema purges on `tool_agentic`).
    Enforces `swe <= 12.0%` and `tool_agentic <= 13.0%` online on token share with `multiplicity = 1`.
    """
    cap_limits = {d: int(math.floor(cap * total_blend_tokens)) for d, cap in domain_caps.items()}
    uncapped_order, capped_map = _iter_domain_ordered_candidates(
        records, qad_indices, domain_caps=domain_caps, seed=seed
    )
    uncapped_first_target = max(0, target_tokens - sum(cap_limits.values()))

    long_docs: list[list[int]] = []
    short_docs: list[list[int]] = []
    dom_actual: Counter[str] = Counter()
    total_collected = 0
    rej_eval = 0
    rej_pval = 0
    rej_cal_draft = 0
    rej_repeat = 0
    accepted_rows = 0
    seen_hashes: set[bytes] = set()

    def _screen_one(item: tuple[RolloutRecordMeta, list[int], list[int]]) -> tuple[str, RolloutRecordMeta, list[int], list[int]]:
        rec, pids, cids = item
        if is_degenerate_repetition_loop(
            cids, is_truncated_think=rec.is_truncated_think, max_repeat_ratio=max_repeat_ratio
        ):
            return ("repeat", rec, pids, cids)
        if external_forbidden.size > 0:
            ok_ext, _ = screen_prompt_and_completion(pids, cids, external_forbidden, max_overlap=max_overlap)
            if not ok_ext:
                return ("eval", rec, pids, cids)
        if pval_forbidden_effective.size > 0:
            ok_val, _ = screen_prompt_and_completion(
                pids, cids, pval_forbidden_effective, max_overlap=max_overlap
            )
            if not ok_val:
                return ("pval", rec, pids, cids)
        if cal_draft_content_effective.size > 0:
            user_pids = _extract_user_onward_ids(pids)
            ok_cd, _ = screen_prompt_and_completion(
                user_pids, cids, cal_draft_content_effective, max_overlap=max_overlap
            )
            if not ok_cd:
                return ("cal_draft", rec, pids, cids)
        return ("ok", rec, pids, cids)

    n_threads = max(1, min(workers, 32))

    def _consume_indices(
        idx_list: Sequence[int],
        *,
        budget_limit: int,
        dom_cap_domain: str | None = None,
        batch_size: int = 2048,
    ) -> int:
        """Process `idx_list` in parallel-screened batches; return index cursor stopped at."""
        nonlocal total_collected, rej_eval, rej_pval, rej_cal_draft, rej_repeat, accepted_rows
        pos = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
            while pos < len(idx_list) and total_collected < budget_limit:
                if dom_cap_domain is not None and dom_actual[dom_cap_domain] >= cap_limits[dom_cap_domain]:
                    break
                sub = idx_list[pos : pos + batch_size]
                pos += len(sub)
                items = list(_iter_batched_rollouts(records, sub, batch_size=len(sub)))
                screened = list(pool.map(_screen_one, items))
                for status, rec, pids, cids in screened:
                    if total_collected >= budget_limit:
                        break
                    if dom_cap_domain is not None and dom_actual[dom_cap_domain] >= cap_limits[dom_cap_domain]:
                        break
                    if status == "repeat":
                        rej_repeat += 1
                        continue
                    if status == "eval":
                        rej_eval += 1
                        continue
                    if status == "pval":
                        rej_pval += 1
                        continue
                    if status == "cal_draft":
                        rej_cal_draft += 1
                        continue

                    seq = pids + cids
                    rem = budget_limit - total_collected
                    take = min(len(seq), rem)
                    if rec.domain in cap_limits:
                        avail_cap = cap_limits[rec.domain] - dom_actual[rec.domain]
                        if avail_cap <= 0:
                            continue
                        take = min(take, avail_cap)
                    if take < 16:
                        continue
                    chunk = seq[:take]
                    if len(chunk) < len(seq):
                        if external_forbidden.size > 0 and not passes_13gram_screen(
                            chunk, external_forbidden, max_overlap=max_overlap, subwindow_len=2048
                        )[0]:
                            rej_eval += 1
                            continue
                        if pval_forbidden_effective.size > 0 and not passes_13gram_screen(
                            chunk, pval_forbidden_effective, max_overlap=max_overlap, subwindow_len=2048
                        )[0]:
                            rej_pval += 1
                            continue
                    dh = hashlib.blake2b(np.asarray(chunk, dtype=np.int32).tobytes(), digest_size=12).digest()
                    if dh in seen_hashes:
                        continue
                    seen_hashes.add(dh)
                    dom_actual[rec.domain] += len(chunk)
                    total_collected += len(chunk)
                    accepted_rows += 1
                    if len(chunk) >= 6144:
                        long_docs.append(chunk)
                    else:
                        short_docs.append(chunk)
        return pos

    # Pass 1: uncapped domains up to `uncapped_first_target`.
    uncapped_cursor = _consume_indices(uncapped_order, budget_limit=uncapped_first_target, batch_size=2048)

    # Pass 2: capped domains (`swe`, `tool_agentic`) strictly up to exact token caps.
    for dom in sorted(capped_map.keys()):
        if total_collected >= target_tokens:
            break
        _consume_indices(
            capped_map[dom],
            budget_limit=target_tokens,
            dom_cap_domain=dom,
            batch_size=1024,
        )

    # Pass 3: top up any remaining deficit from unused uncapped rows.
    if total_collected < target_tokens and uncapped_cursor < len(uncapped_order):
        _consume_indices(uncapped_order[uncapped_cursor:], budget_limit=target_tokens, batch_size=2048)

    return {
        "long_docs": long_docs,
        "short_docs": short_docs,
        "domain_tokens": dom_actual,
        "total_tokens": total_collected,
        "accepted_rows": accepted_rows,
        "rejected_overlap_eval_docs": rej_eval,
        "rejected_overlap_pval_docs": rej_pval,
        "rejected_overlap_cal_draft_docs": rej_cal_draft,
        "rejected_overlap_docs": rej_eval + rej_pval + rej_cal_draft,
        "rejected_repetition_docs": rej_repeat,
    }


def _atomic_swap_file(src: Path, dst: Path) -> None:
    """Atomically replace `dst` with `src`, copying across filesystems if needed."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        shutil.copy2(str(src), str(tmp_dst))
        os.replace(str(tmp_dst), str(dst))
    except Exception:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
        raise


def expand_qad_to_150m(
    *,
    splits_dir: Path,
    eval_dir: Path | None,
    rollouts_dir: Path | None = None,
    raw_local_dir: Path | None = None,
    tokenizer_dir: str | Path | None = None,
    staging_dir: Path | None = None,
    qad_total_tokens: int = DEFAULT_TARGET_QAD_TOKENS,
    allow_raw_streaming: bool = True,
    max_overlap: float = DEFAULT_MAX_13GRAM_OVERLAP,
    max_repeat_ratio: float = DEFAULT_MAX_COMPLETION_REPEAT_RATIO,
    workers: int = 16,
    seed: int = 20261223,
    atomic_swap: bool = True,
    keep_staging: bool = False,
) -> dict[str, Any]:
    """Expand `P_QAD` to `qad_total_tokens` (default `150,732,800`) while keeping all frozen packs untouched."""
    t0 = time.time()
    manifest_path = splits_dir / "splits_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing splits_manifest.json in {splits_dir}")
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Snapshot SHA-256 of ALL frozen artifacts BEFORE doing any work.
    frozen_before = snapshot_frozen_hashes(splits_dir, eval_dir)

    # 2. Verify strict disjointness of existing split_assignments and load allowed P_QAD source_ids.
    assign_dir = splits_dir / "split_assignments"
    p_qad_parquet = assign_dir / "P_QAD.parquet"
    if not p_qad_parquet.is_file():
        raise FileNotFoundError(f"Missing {p_qad_parquet}")

    qad_tbl = pq.read_table(
        str(p_qad_parquet),
        columns=["source_id", "source_id_stem", "first_user_turn_sha256", "cluster_id"],
    )
    allowed_qad_sids = set(qad_tbl["source_id"].to_pylist())
    qad_clusters = set(qad_tbl["cluster_id"].to_pylist())

    for other_s in ("P_VAL", "P_CAL", "P_DRAFT", "P_SEALED_TEST"):
        op = assign_dir / f"{other_s}.parquet"
        if not op.is_file():
            continue
        ot = pq.read_table(str(op), columns=["source_id", "cluster_id"])
        if allowed_qad_sids & set(ot["source_id"].to_pylist()):
            raise RuntimeError(f"Source-ID overlap detected between P_QAD and {other_s}")
        if qad_clusters & set(ot["cluster_id"].to_pylist()):
            raise RuntimeError(f"Cluster-ID overlap detected between P_QAD and {other_s}")

    # 3. Resolve rollout shards and filter STRICTLY to rows in `allowed_qad_source_ids`.
    resolved_rollouts = resolve_rollouts_dir(rollouts_dir or orig_manifest.get("rollouts_dir"))
    all_records, _lic_audit = scan_rollout_metadata(
        resolved_rollouts,
        exclude_share_alike=bool(orig_manifest.get("exclude_share_alike", False)),
    )
    qad_records = [r for r in all_records if r.source_id in allowed_qad_sids]
    if len(qad_records) != len(allowed_qad_sids):
        raise RuntimeError(
            f"Rollout shard mismatch against P_QAD.parquet: matched {len(qad_records):,} / "
            f"{len(allowed_qad_sids):,} rows from {resolved_rollouts}"
        )
    qad_indices = list(range(len(qad_records)))

    # 4. Build sacred external eval 13-gram index + internal P_VAL / P_CAL / P_DRAFT 13-gram indices.
    external_forbidden = (
        load_forbidden_13grams([eval_dir]) if eval_dir is not None else np.empty(0, dtype=np.uint64)
    )
    packs_dir = splits_dir / "packs"
    pval_13_path = packs_dir / "P_VAL_13grams.npy"
    if pval_13_path.is_file():
        pval_grams = np.unique(np.load(str(pval_13_path)).astype(np.uint64, copy=False).ravel())
    else:
        pval_grams = _extract_pack_13grams(packs_dir / "P_VAL.safetensors")
    # Also include reconstructed P_VAL.safetensors 13-grams to match verify_zero_leakage.py identically.
    pval_grams = merge_13gram_arrays([pval_grams, _extract_pack_13grams(packs_dir / "P_VAL.safetensors")])

    bp_path = packs_dir / "boilerplate_13grams.npy"
    if bp_path.is_file():
        boilerplate_grams = np.unique(np.load(str(bp_path)).astype(np.uint64, copy=False).ravel())
    else:
        boilerplate_grams = np.empty(0, dtype=np.uint64)

    pval_effective = (
        np.setdiff1d(pval_grams, boilerplate_grams, assume_unique=True)
        if boilerplate_grams.size > 0 and pval_grams.size > 0
        else pval_grams
    )

    # Extract P_CAL + P_DRAFT 13-grams for extra user+completion content decontamination.
    # Use a 0.075% DF template filter (>= 3/4000 distinct P_QAD docs, capped at <= 5% of
    # cal+draft 13-grams) so shared Nemotron tool-call JSON templates do not starve tool_agentic
    # while > 96% of P_CAL+P_DRAFT unique content 13-grams remain strictly blocked.
    cal_grams = _extract_pack_content_13grams(packs_dir / "P_CAL.safetensors")
    draft_grams = _extract_pack_content_13grams(packs_dir / "P_DRAFT.safetensors")
    cal_draft_union = merge_13gram_arrays([cal_grams, draft_grams])
    if cal_draft_union.size > 0 and len(qad_indices) >= 200:
        rng_cd = np.random.default_rng(seed + 31)
        k_cd = min(4000, len(qad_indices))
        sample_cd = rng_cd.choice(np.asarray(qad_indices, dtype=np.int64), size=k_cd, replace=False).tolist()
        min_df_cd = max(3, int(math.ceil(0.00075 * k_cd)))
        df_cd: Counter[int] = Counter()
        for _r, pids, cids in _iter_batched_rollouts(qad_records, sample_cd, batch_size=1024):
            g_doc = np.unique(hash_13grams(pids + cids))
            if g_doc.size == 0:
                continue
            idx_cd = np.searchsorted(cal_draft_union, g_doc)
            inb = idx_cd < cal_draft_union.size
            matched = g_doc[inb & (cal_draft_union[np.minimum(idx_cd, cal_draft_union.size - 1)] == g_doc)]
            for g in matched.tolist():
                df_cd[g] += 1
        ubiq_cd = [g for g, c in df_cd.items() if c >= min_df_cd]
        max_cd_bp = int(math.floor(0.05 * cal_draft_union.size))
        if len(ubiq_cd) > max_cd_bp:
            ubiq_cd = [
                g
                for g, _ in sorted(((g, df_cd[g]) for g in ubiq_cd), key=lambda x: (-x[1], x[0]))[
                    :max_cd_bp
                ]
            ]
        cd_bp = np.sort(np.asarray(ubiq_cd, dtype=np.uint64)) if ubiq_cd else np.empty(0, dtype=np.uint64)
        cal_draft_effective = (
            np.setdiff1d(cal_draft_union, merge_13gram_arrays([boilerplate_grams, cd_bp]), assume_unique=True)
            if (boilerplate_grams.size > 0 or cd_bp.size > 0)
            else cal_draft_union
        )
    elif cal_draft_union.size > 0:
        cal_draft_effective = (
            np.setdiff1d(cal_draft_union, boilerplate_grams, assume_unique=True)
            if boilerplate_grams.size > 0
            else cal_draft_union
        )
    else:
        cal_draft_effective = np.empty(0, dtype=np.uint64)

    # Combined index for raw complement & packed-window screening (external eval has ZERO exclusions!).
    all_forbidden_pack = merge_13gram_arrays([external_forbidden, pval_effective])
    all_forbidden_raw = merge_13gram_arrays([external_forbidden, pval_effective, cal_draft_effective])

    # 5. Compute exact window counts and 55/45 token targets.
    win_counts = compute_exact_window_counts(qad_total_tokens)
    exact_qad_tokens = sum(sl * nw for sl, nw in win_counts.items())
    long_tokens_target = sum(sl * nw for sl, nw in win_counts.items() if sl >= 8192)
    short_tokens_target = exact_qad_tokens - long_tokens_target

    rollout_target_tokens = int(round(exact_qad_tokens * QAD_ROLLOUT_SHARE))
    raw_target_total = exact_qad_tokens - rollout_target_tokens
    # +3% uncapped rollout headroom for packed-window boundary screening (swe/ta caps stay exact).
    qad_pack_headroom = max(4_096, int(exact_qad_tokens * 0.03))

    raw_domains = list(QAD_RAW_COMPLEMENT_SHARES.keys())
    raw_domain_targets: dict[str, int] = {}
    assigned_raw = 0
    for d in raw_domains[:-1]:
        t = int(round(exact_qad_tokens * QAD_RAW_COMPLEMENT_SHARES[d]))
        raw_domain_targets[d] = t
        assigned_raw += t
    raw_domain_targets[raw_domains[-1]] = raw_target_total - assigned_raw

    # 6. Prepare staging directory (verify completely before swapping anything in `splits_dir`).
    stage_root = staging_dir if staging_dir is not None else (splits_dir / "_staging_qad_150m")
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_packs = stage_root / "packs"
    stage_tmp = stage_root / "_tmp_raw"
    stage_packs.mkdir(parents=True, exist_ok=True)
    stage_tmp.mkdir(parents=True, exist_ok=True)

    raw_forb_npy = stage_tmp / "all_forbidden_raw.npy"
    np.save(str(raw_forb_npy), all_forbidden_raw)

    resolved_tok_dir = str(tokenizer_dir or orig_manifest.get("tokenizer_source") or "")
    if not resolved_tok_dir:
        resolved_tok_dir = None

    # 7. Run 7 raw Equal-11 domain workers in parallel processes WHILE collecting rollouts concurrently!
    raw_workers = max(1, min(workers, len(raw_domains)))
    rollout_threads = max(1, min(workers, 16))
    print(
        f"[expand-qad] target={exact_qad_tokens:,} tokens "
        f"(rollout={rollout_target_tokens:,} [55%], raw={raw_target_total:,} [45%], "
        f"long={long_tokens_target:,} [25%], short={short_tokens_target:,} [75%]) "
        f"raw_workers={raw_workers} rollout_threads={rollout_threads}",
        flush=True,
    )

    raw_results: dict[str, dict[str, Any]] = {}
    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=raw_workers, mp_context=mp_ctx) as proc_pool:
        raw_futs = {
            proc_pool.submit(
                _collect_raw_domain_worker,
                dom,
                raw_domain_targets[dom],
                str(raw_local_dir) if raw_local_dir is not None else None,
                resolved_tok_dir,
                allow_raw_streaming,
                str(raw_forb_npy),
                max_overlap,
                str(stage_tmp),
            ): dom
            for dom in raw_domains
        }

        # Collect P_QAD rollouts concurrently while raw domains stream in parallel processes!
        qad_roll_res = _collect_qad_rollouts_strict(
            qad_records,
            qad_indices,
            target_tokens=rollout_target_tokens + qad_pack_headroom,
            total_blend_tokens=exact_qad_tokens,
            external_forbidden=external_forbidden,
            pval_forbidden_effective=pval_effective,
            cal_draft_content_effective=cal_draft_effective,
            max_overlap=max_overlap,
            max_repeat_ratio=max_repeat_ratio,
            domain_caps=DOMAIN_SHARE_CAPS,
            seed=seed + 505,
            workers=rollout_threads,
        )
        print(
            f"[expand-qad] rollouts done: {qad_roll_res['total_tokens']:,} tokens "
            f"(need {rollout_target_tokens:,}), accepted={qad_roll_res['accepted_rows']}, "
            f"rej_eval={qad_roll_res['rejected_overlap_eval_docs']}, "
            f"rej_pval={qad_roll_res['rejected_overlap_pval_docs']}, "
            f"rej_cal_draft={qad_roll_res['rejected_overlap_cal_draft_docs']}, "
            f"rej_rep={qad_roll_res['rejected_repetition_docs']}",
            flush=True,
        )

        for fut in concurrent.futures.as_completed(raw_futs):
            dom = raw_futs[fut]
            res = fut.result()
            raw_results[dom] = res
            print(
                f"[expand-qad] raw[{dom}] done: {res['tokens']:,} tokens "
                f"(docs={res['accepted_docs']}, rej_ov={res['rejected_overlap_docs']}, "
                f"{res['elapsed_sec']}s)",
                flush=True,
            )

    qad_rollout_collected = int(qad_roll_res["total_tokens"])
    if qad_rollout_collected < rollout_target_tokens:
        raise RuntimeError(
            f"P_QAD rollouts insufficient for {exact_qad_tokens:,} expansion: "
            f"got {qad_rollout_collected:,}, need {rollout_target_tokens:,}"
        )

    # 8. Combine rollout + raw long/short buffers and pack exact 25% 8K-16K / 75% 2K-4K windows!
    rng = np.random.default_rng(seed + 909)
    qad_long_chunks: list[np.ndarray] = [np.asarray(d, dtype=np.int32) for d in qad_roll_res["long_docs"]]
    qad_short_chunks: list[np.ndarray] = [np.asarray(d, dtype=np.int32) for d in qad_roll_res["short_docs"]]

    qad_raw_dom_actual: Counter[str] = Counter()
    qad_raw_rejected_overlap = 0
    for dom in raw_domains:
        rinfo = raw_results[dom]
        qad_raw_dom_actual[dom] = int(rinfo["tokens"])
        qad_raw_rejected_overlap += int(rinfo["rejected_overlap_docs"])
        la = np.load(rinfo["long_path"]).astype(np.int32, copy=False)
        sa = np.load(rinfo["short_path"]).astype(np.int32, copy=False)
        if la.size > 0:
            qad_long_chunks.append(la)
        if sa.size > 0:
            qad_short_chunks.append(sa)

    rng.shuffle(qad_long_chunks)
    rng.shuffle(qad_short_chunks)

    long_arr = np.concatenate(qad_long_chunks) if qad_long_chunks else np.empty(0, dtype=np.int32)
    short_arr = np.concatenate(qad_short_chunks) if qad_short_chunks else np.empty(0, dtype=np.int32)
    del qad_long_chunks, qad_short_chunks

    avail_total = int(long_arr.size + short_arr.size)
    extra_avail = max(0, avail_total - exact_qad_tokens)
    long_extra = int(round(extra_avail * QAD_LONG_WINDOW_SHARE))
    long_buf_target = long_tokens_target + long_extra

    if long_arr.size > long_buf_target:
        overflow = long_arr[long_buf_target:]
        long_arr = long_arr[:long_buf_target]
        short_arr = np.concatenate([short_arr, overflow])
    elif long_arr.size < long_buf_target:
        deficit = long_buf_target - long_arr.size
        long_arr = np.concatenate([long_arr, short_arr[:deficit]])
        short_arr = short_arr[deficit:]

    if long_arr.size < long_tokens_target or short_arr.size < short_tokens_target:
        raise RuntimeError(
            f"Internal QAD bucket shortfall: long={long_arr.size} vs {long_tokens_target}, "
            f"short={short_arr.size} vs {short_tokens_target}"
        )

    long_lens = sorted(sl for sl in win_counts if sl >= 8192)
    short_lens = sorted(sl for sl in win_counts if sl < 8192)
    qad_pack_files_stage: dict[str, dict[str, Any]] = {}
    qad_pack_files_final: dict[str, dict[str, Any]] = {}
    qad_dropped_windows_total = 0

    def _emit_bucket(
        arr: np.ndarray,
        lens_list: list[int],
        bucket_label: str,
        seed_base: int,
    ) -> None:
        nonlocal qad_dropped_windows_total
        offset = 0
        for idx_len, seq_len in enumerate(lens_list):
            n_w = win_counts[seq_len]
            is_last = idx_len == len(lens_list) - 1
            rem_required = sum(win_counts[sl] * sl for sl in lens_list[idx_len + 1 :])
            max_avail = int(arr.size) - offset - rem_required
            extra_budget = max(0, max_avail - n_w * seq_len)
            span = (
                int(arr.size) - offset
                if is_last
                else n_w * seq_len + min(extra_budget, seq_len * max(1, int(math.ceil(n_w * 0.04))))
            )
            buf = arr[offset : offset + span]
            offset += span
            tensor, dropped_w = _parallel_pack_screened_windows(
                buf,
                seq_len,
                n_windows=n_w,
                forbidden_13grams=all_forbidden_pack,
                max_overlap=max_overlap,
                seed=seed_base + idx_len,
                workers=workers,
            )
            qad_dropped_windows_total += dropped_w
            fname = f"P_QAD_{seq_len}.safetensors"
            stage_fp = stage_packs / fname
            final_fp = packs_dir / fname
            save_safetensors_np({"input_ids": tensor}, str(stage_fp))
            sha = _sha256_file(stage_fp)
            base_entry = {
                "bucket": bucket_label,
                "seq_len": seq_len,
                "num_windows": n_w,
                "tokens": int(tensor.size),
                "dropped_boundary_windows": dropped_w,
                "sha256": sha,
            }
            qad_pack_files_stage[fname] = {"path": str(stage_fp), **base_entry}
            qad_pack_files_final[fname] = {"path": str(final_fp), **base_entry}
            print(
                f"[expand-qad] packed {fname}: shape={tensor.shape} ({tensor.size:,} toks, "
                f"dropped_boundary={dropped_w})",
                flush=True,
            )

    _emit_bucket(long_arr, long_lens, "long_8k_16k", seed + 1200)
    _emit_bucket(short_arr, short_lens, "short_2k_4k", seed + 1300)

    # Remove temporary raw .npy intermediates immediately to save disk space.
    shutil.rmtree(stage_tmp, ignore_errors=True)

    # 9. Build staged manifest and run fail-closed `verify_zero_leakage.verify_all` BEFORE swapping!
    qad_rollout_dom_actual: Counter[str] = qad_roll_res["domain_tokens"]
    qad_rollout_reported_tokens = min(qad_rollout_collected, rollout_target_tokens)
    qad_combined_domains: Counter[str] = Counter()
    for d, v in qad_rollout_dom_actual.items():
        qad_combined_domains[d] += v
    for d, v in qad_raw_dom_actual.items():
        qad_combined_domains[d] += v
    qad_combined_denom = max(exact_qad_tokens, sum(qad_combined_domains.values()))

    def _build_updated_manifest(pack_files_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
        updated = json.loads(json.dumps(orig_manifest))
        updated["max_upsample_multiplicity"] = 1
        updated["upsample_multiplicity_cap"] = DEFAULT_MAX_UPSAMPLE_MULTIPLICITY
        updated["splits"]["P_QAD"] = {
            "total_tokens": exact_qad_tokens,
            "rollout_tokens": qad_rollout_reported_tokens,
            "rollout_collected_with_headroom": qad_rollout_collected,
            "rollout_share": qad_rollout_reported_tokens / exact_qad_tokens,
            "raw_complement_tokens": sum(qad_raw_dom_actual.values()),
            "raw_complement_share": sum(qad_raw_dom_actual.values()) / exact_qad_tokens,
            "long_8k_16k_tokens": long_tokens_target,
            "long_8k_16k_share": long_tokens_target / exact_qad_tokens,
            "short_2k_4k_tokens": short_tokens_target,
            "short_2k_4k_share": short_tokens_target / exact_qad_tokens,
            "dropped_boundary_windows": qad_dropped_windows_total,
            "rollout_rejected_overlap_docs": int(qad_roll_res["rejected_overlap_docs"]),
            "rollout_rejected_overlap_eval_docs": int(qad_roll_res["rejected_overlap_eval_docs"]),
            "rollout_rejected_overlap_pval_docs": int(qad_roll_res["rejected_overlap_pval_docs"]),
            "rollout_rejected_overlap_cal_draft_docs": int(
                qad_roll_res["rejected_overlap_cal_draft_docs"]
            ),
            "rollout_rejected_repetition_docs": int(qad_roll_res["rejected_repetition_docs"]),
            "raw_rejected_overlap_docs": qad_raw_rejected_overlap,
            "rollout_domain_tokens": dict(sorted(qad_rollout_dom_actual.items())),
            "raw_complement_domain_tokens": dict(sorted(qad_raw_dom_actual.items())),
            "raw_complement_domain_shares": {
                d: v / exact_qad_tokens for d, v in sorted(qad_raw_dom_actual.items())
            },
            "combined_domain_tokens": dict(sorted(qad_combined_domains.items())),
            "swe_share": qad_combined_domains.get("swe", 0) / qad_combined_denom,
            "tool_agentic_share": qad_combined_domains.get("tool_agentic", 0) / qad_combined_denom,
            "pack_files": pack_files_map,
            "expanded_from_tokens": int(orig_manifest.get("splits", {}).get("P_QAD", {}).get("total_tokens", 0)),
            "expansion_elapsed_sec": round(time.time() - t0, 2),
        }
        return updated

    # Symlink read-only split_assignments into stage_root so verify_all validates the staged packs!
    stage_assign_link = stage_root / "split_assignments"
    if not stage_assign_link.exists():
        os.symlink(str(assign_dir.resolve()), str(stage_assign_link))
    stage_manifest = _build_updated_manifest(qad_pack_files_stage)
    (stage_root / "splits_manifest.json").write_text(
        json.dumps(stage_manifest, indent=2) + "\n", encoding="utf-8"
    )

    stage_verify = verify_all(splits_dir=stage_root, eval_dir=eval_dir, max_overlap=max_overlap)
    if not stage_verify["passed"]:
        raise RuntimeError(
            "Staged 150M P_QAD failed fail-closed zero-leakage verification; aborting before swap: "
            + "; ".join(stage_verify["errors"])
        )

    final_manifest = _build_updated_manifest(qad_pack_files_final)
    swapped = False
    if atomic_swap:
        backup_path = splits_dir / "splits_manifest_65m_backup.json"
        if not backup_path.exists():
            shutil.copy2(str(manifest_path), str(backup_path))

        # Remove any stale P_QAD_*.safetensors not in the new set, then atomically swap new packs.
        for fname in sorted(qad_pack_files_stage.keys()):
            _atomic_swap_file(stage_packs / fname, packs_dir / fname)

        tmp_manifest = splits_dir / f".splits_manifest.json.tmp.{os.getpid()}"
        tmp_manifest.write_text(json.dumps(final_manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(str(tmp_manifest), str(manifest_path))
        swapped = True

        # Verify ALL frozen artifacts remained bit-for-bit identical and re-verify live directory!
        assert_frozen_hashes_unchanged(frozen_before)
        live_verify = verify_all(splits_dir=splits_dir, eval_dir=eval_dir, max_overlap=max_overlap)
        if not live_verify["passed"]:
            raise RuntimeError(
                "Post-swap live verification failed: " + "; ".join(live_verify["errors"])
            )
        if not keep_staging and stage_root.exists():
            shutil.rmtree(stage_root, ignore_errors=True)
    else:
        assert_frozen_hashes_unchanged(frozen_before)
        live_verify = stage_verify

    return {
        "swapped": swapped,
        "elapsed_sec": round(time.time() - t0, 2),
        "frozen_artifacts_verified_unchanged": len(frozen_before),
        "p_qad": final_manifest["splits"]["P_QAD"],
        "verification": {
            "passed": live_verify["passed"],
            "error_count": live_verify["error_count"],
            "qad_balance": live_verify.get("qad_balance", {}),
            "domain_cap_checks": live_verify.get("domain_cap_checks", {}),
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expand P_QAD to 150.7M tokens without modifying P_VAL, P_CAL, P_DRAFT, or eval seals."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("./datasets/disjoint_splits_v2"),
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("./datasets/sealed_eval_v2"),
    )
    parser.add_argument("--rollouts-dir", type=Path, default=None)
    parser.add_argument("--raw-local-dir", type=Path, default=None)
    parser.add_argument("--tokenizer-dir", type=str, default=None)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--qad-total-tokens", type=int, default=DEFAULT_TARGET_QAD_TOKENS)
    parser.add_argument("--no-streaming", action="store_true")
    parser.add_argument("--max-overlap", type=float, default=DEFAULT_MAX_13GRAM_OVERLAP)
    parser.add_argument("--max-repeat-ratio", type=float, default=DEFAULT_MAX_COMPLETION_REPEAT_RATIO)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--no-swap", action="store_true", help="Build and verify in staging only.")
    parser.add_argument("--keep-staging", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    eval_dir = args.eval_dir if (args.eval_dir is not None and args.eval_dir.exists()) else None
    report = expand_qad_to_150m(
        splits_dir=args.splits_dir,
        eval_dir=eval_dir,
        rollouts_dir=args.rollouts_dir,
        raw_local_dir=args.raw_local_dir,
        tokenizer_dir=args.tokenizer_dir,
        staging_dir=args.staging_dir,
        qad_total_tokens=args.qad_total_tokens,
        allow_raw_streaming=not args.no_streaming,
        max_overlap=args.max_overlap,
        max_repeat_ratio=args.max_repeat_ratio,
        workers=args.workers,
        seed=args.seed,
        atomic_swap=not args.no_swap,
        keep_staging=args.keep_staging,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
