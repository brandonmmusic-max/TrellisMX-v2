#!/usr/bin/env python3
"""Build strictly disjoint Union-Find clustered splits and 55/45 Equal-11 rebalanced packs.

Processes `brandonmusic/DeepSeek-V4.1-Flash-1214-OnPolicy-T1-Rollouts` Parquet shards
(local workstation or remote training node) and clean public/local raw Equal-11 corpora:

1. Extracts canonical `(source_id_stem, first_user_turn_sha256)` keys for every rollout row
   and groups connected components via Union-Find before any split assignment so no
   near-duplicate or multi-turn trajectory family crosses split boundaries.
2. Screens candidate training/calibration documents via a 13-gram token hash check
   (`<= 1.0%` overlap) against sealed `Equal-11`, `OOD-15`, `LongCtx-32K`, and `P_VAL`.
3. Partitions clusters deterministically and domain-stratified into four strictly disjoint
   sets:
     - `P_VAL`   (1.5%): held-out validation monitor
     - `P_CAL`   (1.5%): PTQ Hessian / KL-LDLQ / allocator calibration (`swe <= 12%`, `tool_agentic <= 13%`)
     - `P_DRAFT` (15.0%): post-QAD speculative drafter (`HSM+HSGD` MTP-7) alignment
     - `P_QAD`   (82.0%): QAD rollout bank
4. Rebalances `P_QAD` into a `55%` capped rollout + `45%` clean raw Equal-11 complement
   blend (`14%` pretraining, `7%` raw code, `7%` multilingual, `6%` legal, `11%`
   safety/science/long_context) with `swe <= 12%`, `tool_agentic <= 13%`, `25%` of QAD
   tokens packed into `8K-16K` windows (`8192` / `16384`), and `75%` into `2K-4K` windows
   (`2048` / `4096`).
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.numpy import save_file as save_safetensors_np

SCHEMA_VERSION = "trellismx.v2.disjoint-splits.v1"
DS41_VOCAB_SIZE = 129280
DS41_BOS_ID = 0
DS41_EOS_ID = 1

USER_MARKER = "<｜User｜>"
ASSISTANT_MARKER = "<｜Assistant｜>"
SYSTEM_MARKER = "<｜System｜>"
EOS_MARKER = "<｜end▁of▁sentence｜>"
DSML_PREFIX = "<｜DSML｜"

DEFAULT_ROLLOUT_SEARCH_DIRS = (
    "./datasets/dsv41_opd_t1_rollouts/data",
)

DEFAULT_TOKENIZER_SEARCH_DIRS = (
    "./models/DeepSeek-V4.1-Flash-1214",
)

SPLIT_ORDER = ("P_VAL", "P_CAL", "P_DRAFT", "P_QAD")
ALL_POSSIBLE_SPLITS = ("P_VAL", "P_CAL", "P_DRAFT", "P_QAD", "P_SEALED_TEST")
SPLIT_FRACTIONS: dict[str, float] = {
    "P_VAL": 0.015,
    "P_CAL": 0.015,
    "P_DRAFT": 0.150,
    "P_QAD": 0.820,
}

# Union-Find giant-component guardrails (Audit A1/A2).
DEFAULT_MAX_UNION_KEY_DF = 50       # Drop turn keys shared across > 50 distinct source_id stems.
DEFAULT_MAX_CLUSTER_FRACTION = 0.005  # Fail closed if largest cluster > 0.5% of dataset (N >= 1000).
DEFAULT_MAX_UPSAMPLE_MULTIPLICITY = 3
DEFAULT_MAX_COMPLETION_REPEAT_RATIO = 0.35  # 8-gram repetition loop filter (Audit A10).
DEFAULT_BOILERPLATE_DF_FRACTION = 0.005     # Exclude template 13-grams appearing in >= 0.5% of rollout docs.
DEFAULT_BOILERPLATE_MAX_HASHES = 50_000     # Hard upper bound on excluded boilerplate 13-grams.
DEFAULT_BOILERPLATE_MAX_PVAL_FRAC = 0.05    # Boilerplate exclusion may never exceed 5% of P_VAL 13-grams.

# Domain caps enforced on P_CAL and blended P_QAD.
DOMAIN_SHARE_CAPS: dict[str, float] = {
    "swe": 0.12,
    "tool_agentic": 0.13,
}

# 55/45 QAD corpus blend specification (sum = 1.00).
QAD_ROLLOUT_SHARE = 0.55
QAD_RAW_COMPLEMENT_SHARES: dict[str, float] = {
    "pretraining": 0.14,
    "code": 0.07,
    "multilingual": 0.07,
    "legal": 0.06,
    # 11% split across safety, science, long_context (exact sum = 0.11).
    "safety": 0.0367,
    "science": 0.0367,
    "long_context": 0.0366,
}

QAD_LONG_WINDOW_SHARE = 0.25   # 8K-16K windows
QAD_SHORT_WINDOW_SHARE = 0.75  # 2K-4K windows

DEFAULT_MAX_13GRAM_OVERLAP = 0.01  # <= 1.0%

# Live-verified public, unauthenticated, script-free Parquet HF streaming sources per raw Equal-11 domain.
PUBLIC_RAW_SOURCES: dict[str, tuple[dict[str, Any], ...]] = {
    "pretraining": (
        {"repo_id": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "split": "train", "text_field": "text"},
        {"repo_id": "wikimedia/wikipedia", "name": "20231101.en", "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/news", "name": None, "split": "train", "text_field": "text"},
    ),
    "code": (
        {"repo_id": "codeparrot/codeparrot-clean", "name": None, "split": "train", "text_field": "content"},
        {"repo_id": "common-pile/github_archive", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "flytech/python-codes-25k", "name": None, "split": "train", "text_field": ("instruction", "output")},
    ),
    "multilingual": (
        {"repo_id": "HuggingFaceFW/fineweb-2", "name": "cmn_Hani", "split": "train", "text_field": "text"},
        {"repo_id": "HuggingFaceFW/fineweb-2", "name": "spa_Latn", "split": "train", "text_field": "text"},
        {"repo_id": "HuggingFaceFW/fineweb-2", "name": "fra_Latn", "split": "train", "text_field": "text"},
        {"repo_id": "wikimedia/wikipedia", "name": "20231101.zh", "split": "train", "text_field": "text"},
    ),
    "legal": (
        {"repo_id": "common-pile/caselaw_access_project", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "FiscalNote/billsum", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "coastalcph/lex_glue", "name": "ecthr_a", "split": "train", "text_field": "text"},
    ),
    "safety": (
        {"repo_id": "PKU-Alignment/PKU-SafeRLHF", "name": "default", "split": "train", "text_field": ("prompt", "response_0")},
        {"repo_id": "nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "name": None, "split": "train", "text_field": ("prompt", "response")},
    ),
    "science": (
        {"repo_id": "common-pile/peS2o", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/arxiv_papers", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "ccdv/arxiv-summarization", "name": "section", "split": "train", "text_field": "article"},
    ),
    "long_context": (
        {"repo_id": "common-pile/project_gutenberg", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "ccdv/govreport-summarization", "name": "document", "split": "train", "text_field": "report"},
        {"repo_id": "common-pile/arxiv_papers", "name": None, "split": "train", "text_field": "text"},
    ),
}

_TRAILING_HEX_RE = re.compile(r"^[0-9a-fA-F]{8,64}$")
_TRAILING_TURN_RE = re.compile(
    r"(?:[:_#/.\-]turn\d+|[:_#/.\-]step\d+|[:_#/.\-]attempt\d+)$",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")
_ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


class DS41TokenizerWrapper:
    """Fast wrapper around the exact DeepSeek-V4.1-Flash-1214 tokenizer (`vocab = 129280`)."""

    def __init__(self, tokenizer_dir: str | Path | None = None) -> None:
        resolved = resolve_tokenizer_dir(tokenizer_dir)
        self.source = str(resolved)
        tok_json = Path(resolved) / "tokenizer.json" if Path(resolved).is_dir() else Path(resolved)
        if tok_json.is_file() and tok_json.name == "tokenizer.json":
            from tokenizers import Tokenizer

            self._backend = "tokenizers"
            self._tok = Tokenizer.from_file(str(tok_json))
            self.vocab_size = int(self._tok.get_vocab_size())
            eos = self._tok.token_to_id(EOS_MARKER)
            bos = self._tok.token_to_id("<｜begin▁of▁sentence｜>")
            self.eos_token_id = int(eos) if eos is not None else DS41_EOS_ID
            self.bos_token_id = int(bos) if bos is not None else DS41_BOS_ID
        else:
            from transformers import AutoTokenizer

            self._backend = "transformers"
            self._tok = AutoTokenizer.from_pretrained(str(resolved), trust_remote_code=True)
            self.vocab_size = int(len(self._tok))
            self.eos_token_id = (
                int(self._tok.eos_token_id) if self._tok.eos_token_id is not None else DS41_EOS_ID
            )
            self.bos_token_id = (
                int(self._tok.bos_token_id) if self._tok.bos_token_id is not None else DS41_BOS_ID
            )
        if self.vocab_size != DS41_VOCAB_SIZE:
            raise ValueError(
                f"Expected DeepSeek-V4.1-Flash-1214 vocab_size={DS41_VOCAB_SIZE}, "
                f"got {self.vocab_size} from {self.source}"
            )

    def encode(self, text: str) -> list[int]:
        if self._backend == "tokenizers":
            return list(self._tok.encode(text, add_special_tokens=False).ids)
        return list(self._tok.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        if self._backend == "tokenizers":
            return str(self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens))
        return str(self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens))


def resolve_rollouts_dir(rollouts_dir: str | Path | None = None) -> Path:
    """Resolve rollout Parquet shard directory across local workstation and Lambda nodes."""
    if rollouts_dir is not None:
        p = Path(rollouts_dir)
        if p.is_dir() and list(p.glob("*.parquet")):
            return p
        if (p / "data").is_dir() and list((p / "data").glob("*.parquet")):
            return p / "data"
        raise FileNotFoundError(f"No .parquet shards found under {p}")
    for candidate in DEFAULT_ROLLOUT_SEARCH_DIRS:
        p = Path(candidate)
        if p.is_dir() and list(p.glob("*.parquet")):
            return p
    raise FileNotFoundError(
        "Could not locate rollout Parquet shards in any default path: "
        + ", ".join(DEFAULT_ROLLOUT_SEARCH_DIRS)
    )


def resolve_tokenizer_dir(tokenizer_dir: str | Path | None = None) -> Path | str:
    """Resolve DeepSeek-V4.1-Flash-1214 tokenizer directory."""
    if tokenizer_dir is not None:
        p = Path(tokenizer_dir)
        if p.exists():
            return p
        return str(tokenizer_dir)
    for candidate in DEFAULT_TOKENIZER_SEARCH_DIRS:
        p = Path(candidate)
        if (p / "tokenizer.json").is_file():
            return p
    return "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def extract_source_id_stem(source_id: str) -> str:
    """Strip trailing content hash and turn/step suffixes to obtain canonical source_id stem."""
    s = source_id.strip()
    if ":" in s:
        head, tail = s.rsplit(":", 1)
        if _TRAILING_HEX_RE.fullmatch(tail):
            s = head
    while True:
        updated = _TRAILING_TURN_RE.sub("", s)
        if updated == s:
            break
        s = updated
    return s


def extract_first_user_turn(prompt_text: str) -> str:
    """Extract canonicalized first user turn (NFKC, volatile timestamps/UUIDs stripped).

    Extracts strictly between `<｜User｜>` and the next turn/DSML marker so volatile
    system prompt or tool-schema ordering cannot alter the user-turn fingerprint.
    """
    idx = prompt_text.find(USER_MARKER)
    if idx != -1:
        rest = prompt_text[idx + len(USER_MARKER) :]
    else:
        rest = prompt_text
    cut = len(rest)
    for marker in (ASSISTANT_MARKER, USER_MARKER, SYSTEM_MARKER, EOS_MARKER, DSML_PREFIX):
        pos = rest.find(marker)
        if pos != -1 and pos < cut:
            cut = pos
    raw_turn = rest[:cut]
    if not raw_turn.strip():
        raw_turn = prompt_text
    norm = unicodedata.normalize("NFKC", raw_turn)
    norm = _ISO_TIMESTAMP_RE.sub("<TS>", norm)
    norm = _UUID_RE.sub("<UUID>", norm)
    return _WHITESPACE_RE.sub(" ", norm).strip()


def compute_first_user_turn_sha256(prompt_text: str) -> str:
    """Compute SHA-256 hex digest of the canonicalized first user turn."""
    turn = extract_first_user_turn(prompt_text)
    return hashlib.sha256(turn.encode("utf-8")).hexdigest()


def compute_repetition_ratio(token_ids: Sequence[int] | np.ndarray, ngram: int = 8) -> float:
    """Return fraction of repeated n-grams (`1 - unique / total`) for runaway-loop detection."""
    arr = np.asarray(token_ids, dtype=np.uint64)
    n = int(arr.shape[0])
    if n < ngram + 16:
        return 0.0
    h = np.zeros(n - ngram + 1, dtype=np.uint64)
    base = np.uint64(1315423911)
    salt = np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        for k in range(ngram):
            h = h * base + arr[k : n - ngram + 1 + k] + salt
    total = int(h.size)
    uniq = int(np.unique(h).size)
    return 1.0 - (uniq / total)


def is_degenerate_repetition_loop(
    completion_ids: Sequence[int] | np.ndarray,
    *,
    is_truncated_think: bool = False,
    max_repeat_ratio: float = DEFAULT_MAX_COMPLETION_REPEAT_RATIO,
) -> bool:
    """Flag degenerate repetition loops or runaway truncated-thinking completions (Audit A10)."""
    n = len(completion_ids)
    if n < 128:
        return False
    rep = compute_repetition_ratio(completion_ids, ngram=8)
    if is_truncated_think and rep > min(0.25, max_repeat_ratio):
        return True
    return rep > max_repeat_ratio


def build_boilerplate_13gram_exclusions(
    token_sequences: Sequence[Sequence[int] | np.ndarray],
    *,
    max_df_fraction: float = 0.05,
    min_docs: int = 20,
) -> np.ndarray:
    """Identify ubiquitous boilerplate 13-grams appearing in `> max_df_fraction` of documents."""
    n_docs = len(token_sequences)
    if n_docs < min_docs:
        return np.empty(0, dtype=np.uint64)
    df_counts: Counter[int] = Counter()
    for seq in token_sequences:
        grams = np.unique(hash_13grams(seq))
        for g in grams.tolist():
            df_counts[g] += 1
    limit = max(2, int(math.ceil(max_df_fraction * n_docs)))
    ubiq = [g for g, cnt in df_counts.items() if cnt > limit]
    if not ubiq:
        return np.empty(0, dtype=np.uint64)
    return np.sort(np.asarray(ubiq, dtype=np.uint64))


def compute_rollout_boilerplate_13grams(
    records: Sequence[RolloutRecordMeta],
    qad_indices: Sequence[int],
    pval_13grams: np.ndarray,
    *,
    df_fraction: float = DEFAULT_BOILERPLATE_DF_FRACTION,
    sample_size: int = 4000,
    min_docs_required: int = 200,
    max_hashes: int = DEFAULT_BOILERPLATE_MAX_HASHES,
    seed: int = 20261223,
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Identify ubiquitous rollout template 13-grams (e.g. DeepSeek `<｜System｜>`/`<｜DSML｜>` headers).

    Computes document frequency strictly against `pval_13grams` over a deterministic sample of
    `P_QAD` documents. Applied ONLY to internal `P_VAL` screening (NEVER to external `Equal-11`,
    `OOD-15`, or `LongCtx-32K` eval suites).
    """
    n_avail = len(qad_indices)
    if pval_13grams.size == 0 or n_avail < min_docs_required:
        return np.empty(0, dtype=np.uint64), {
            "sample_size": 0,
            "min_df": 0,
            "boilerplate_13gram_count": 0,
            "pval_fraction_excluded": 0.0,
        }

    k = min(sample_size, n_avail)
    rng = np.random.default_rng(seed + 777)
    chosen = rng.choice(np.asarray(qad_indices, dtype=np.int64), size=k, replace=False).tolist()
    min_df = max(10, int(math.ceil(df_fraction * k)))

    df_counts: Counter[int] = Counter()
    for _rec, pids, cids in iter_rollout_token_sequences(records, chosen):
        grams = np.unique(hash_13grams(pids + cids))
        if grams.size == 0:
            continue
        idx = np.searchsorted(pval_13grams, grams)
        inb = idx < pval_13grams.size
        matched = grams[inb & (pval_13grams[np.minimum(idx, pval_13grams.size - 1)] == grams)]
        for g in matched.tolist():
            df_counts[g] += 1

    ubiq = [g for g, cnt in df_counts.items() if cnt >= min_df]
    if len(ubiq) > max_hashes:
        # Keep only the highest-DF template 13-grams within the strict upper cap.
        ubiq = [g for g, _ in sorted(((g, df_counts[g]) for g in ubiq), key=lambda x: (-x[1], x[0]))[:max_hashes]]
    max_by_pval = int(math.floor(DEFAULT_BOILERPLATE_MAX_PVAL_FRAC * pval_13grams.size))
    if len(ubiq) > max_by_pval:
        ubiq = [g for g, _ in sorted(((g, df_counts[g]) for g in ubiq), key=lambda x: (-x[1], x[0]))[:max_by_pval]]

    arr = np.sort(np.asarray(ubiq, dtype=np.uint64)) if ubiq else np.empty(0, dtype=np.uint64)
    return arr, {
        "sample_size": k,
        "min_df": min_df,
        "boilerplate_13gram_count": int(arr.size),
        "pval_fraction_excluded": float(arr.size / pval_13grams.size) if pval_13grams.size else 0.0,
    }


def _iter_domain_ordered_candidates(
    records: Sequence[RolloutRecordMeta],
    split_indices: Sequence[int],
    *,
    domain_caps: Mapping[str, float],
    seed: int,
) -> tuple[list[int], dict[str, list[int]]]:
    """Return `(uncapped_interleaved_indices, capped_domain_indices)` covering ALL split rows."""
    by_dom: dict[str, list[int]] = defaultdict(list)
    for idx in split_indices:
        by_dom[records[idx].domain].append(idx)

    for dom in by_dom:
        by_dom[dom].sort(
            key=lambda idx: hashlib.sha256(f"{seed}:{records[idx].source_id}".encode("utf-8")).hexdigest()
        )

    uncapped_doms = sorted(d for d in by_dom if d not in domain_caps)
    capped_map = {d: by_dom[d] for d in sorted(domain_caps.keys()) if d in by_dom}

    # Interleave uncapped domains proportionally in deterministic round-robin across ALL rows.
    uncapped_order: list[int] = []
    cursors = {d: 0 for d in uncapped_doms}
    remaining = sum(len(by_dom[d]) for d in uncapped_doms)
    while remaining > 0:
        for d in uncapped_doms:
            cur = cursors[d]
            if cur < len(by_dom[d]):
                uncapped_order.append(by_dom[d][cur])
                cursors[d] = cur + 1
                remaining -= 1
    return uncapped_order, capped_map


def _iter_batched_rollouts(
    records: Sequence[RolloutRecordMeta],
    ordered_indices: Sequence[int],
    *,
    batch_size: int = 2048,
    eos_token_id: int = DS41_EOS_ID,
) -> Iterator[tuple[RolloutRecordMeta, list[int], list[int]]]:
    """Stream rollouts lazily in shard-grouped batches so early stopping avoids reading unused rows."""
    for start in range(0, len(ordered_indices), batch_size):
        chunk_idx = ordered_indices[start : start + batch_size]
        yield from iter_rollout_token_sequences(records, chunk_idx, eos_token_id=eos_token_id)


def _collect_capped_rollout_pool(
    records: Sequence[RolloutRecordMeta],
    split_indices: Sequence[int],
    *,
    target_tokens: int,
    total_blend_tokens: int,
    external_forbidden: np.ndarray,
    pval_forbidden_effective: np.ndarray,
    max_overlap: float,
    max_repeat_ratio: float,
    domain_caps: Mapping[str, float],
    seed: int,
    split_into_long_short: bool = False,
) -> dict[str, Any]:
    """Collect up to `target_tokens` rollouts online AFTER repetition & 13-gram screening.

    Streams across ALL available rows in the split (never pre-truncating before screening) while
    strictly enforcing `domain_tokens[d] <= floor(cap * total_blend_tokens)` for every capped domain.
    """
    cap_limits = {
        d: int(math.floor(cap * total_blend_tokens)) for d, cap in domain_caps.items()
    }
    uncapped_order, capped_map = _iter_domain_ordered_candidates(
        records, split_indices, domain_caps=domain_caps, seed=seed
    )

    # Reserve exact room for capped domains first, then fill uncapped, then capped, then top up uncapped.
    uncapped_first_target = max(0, target_tokens - sum(cap_limits.values()))

    collected_docs: list[list[int]] = []
    long_docs: list[list[int]] = []
    short_docs: list[list[int]] = []
    dom_actual: Counter[str] = Counter()
    total_collected = 0
    rej_overlap_eval = 0
    rej_overlap_pval = 0
    rej_repeat = 0
    accepted_rows = 0
    seen_hashes: set[bytes] = set()

    def _try_accept(rec: RolloutRecordMeta, pids: list[int], cids: list[int], budget_limit: int) -> bool:
        nonlocal total_collected, rej_overlap_eval, rej_overlap_pval, rej_repeat, accepted_rows
        if total_collected >= budget_limit:
            return False
        if is_degenerate_repetition_loop(
            cids, is_truncated_think=rec.is_truncated_think, max_repeat_ratio=max_repeat_ratio
        ):
            rej_repeat += 1
            return False
        # Screen strictly against external eval (ZERO boilerplate exclusions!).
        if external_forbidden.size > 0:
            ok_ext, _ = screen_prompt_and_completion(
                pids, cids, external_forbidden, max_overlap=max_overlap
            )
            if not ok_ext:
                rej_overlap_eval += 1
                return False
        # Screen against internal P_VAL (minus bounded ubiquitous DeepSeek template 13-grams).
        if pval_forbidden_effective.size > 0:
            ok_val, _ = screen_prompt_and_completion(
                pids, cids, pval_forbidden_effective, max_overlap=max_overlap
            )
            if not ok_val:
                rej_overlap_pval += 1
                return False

        seq = pids + cids
        rem = budget_limit - total_collected
        take = min(len(seq), rem)
        if rec.domain in cap_limits:
            avail_cap = cap_limits[rec.domain] - dom_actual[rec.domain]
            if avail_cap <= 0:
                return False
            take = min(take, avail_cap)
        if take < 16:
            return False
        chunk = seq[:take]
        if len(chunk) < len(seq):
            if external_forbidden.size > 0:
                ok_c1, _, _, _ = passes_13gram_screen(chunk, external_forbidden, max_overlap=max_overlap)
                if not ok_c1:
                    rej_overlap_eval += 1
                    return False
            if pval_forbidden_effective.size > 0:
                ok_c2, _, _, _ = passes_13gram_screen(
                    chunk, pval_forbidden_effective, max_overlap=max_overlap
                )
                if not ok_c2:
                    rej_overlap_pval += 1
                    return False

        dh = hashlib.blake2b(np.asarray(chunk, dtype=np.int32).tobytes(), digest_size=12).digest()
        if dh in seen_hashes:
            return False
        seen_hashes.add(dh)

        dom_actual[rec.domain] += len(chunk)
        total_collected += len(chunk)
        accepted_rows += 1
        if split_into_long_short:
            if len(chunk) >= 6144:
                long_docs.append(chunk)
            else:
                short_docs.append(chunk)
        else:
            collected_docs.append(chunk)
        return True

    # Pass 1: stream uncapped domains up to `uncapped_first_target` (preserving remaining cursor).
    uncapped_iter = _iter_batched_rollouts(records, uncapped_order, batch_size=2048)
    for rec, pids, cids in uncapped_iter:
        if total_collected >= uncapped_first_target:
            break
        _try_accept(rec, pids, cids, uncapped_first_target)

    # Pass 2: stream each capped domain up to its exact online token cap (streaming ALL rows if needed).
    for dom in sorted(capped_map.keys()):
        cap_lim = cap_limits[dom]
        if dom_actual[dom] >= cap_lim or total_collected >= target_tokens:
            continue
        for rec, pids, cids in _iter_batched_rollouts(records, capped_map[dom], batch_size=1024):
            if dom_actual[dom] >= cap_lim or total_collected >= target_tokens:
                break
            _try_accept(rec, pids, cids, target_tokens)

    # Pass 3: top up any remaining deficit from unused uncapped rows.
    if total_collected < target_tokens:
        for rec, pids, cids in uncapped_iter:
            if total_collected >= target_tokens:
                break
            _try_accept(rec, pids, cids, target_tokens)

    return {
        "collected_docs": collected_docs,
        "long_docs": long_docs,
        "short_docs": short_docs,
        "domain_tokens": dom_actual,
        "total_tokens": total_collected,
        "accepted_rows": accepted_rows,
        "rejected_overlap_eval_docs": rej_overlap_eval,
        "rejected_overlap_pval_docs": rej_overlap_pval,
        "rejected_overlap_docs": rej_overlap_eval + rej_overlap_pval,
        "rejected_repetition_docs": rej_repeat,
    }


def screen_prompt_and_completion(
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    forbidden_13grams: np.ndarray,
    *,
    max_overlap: float = DEFAULT_MAX_13GRAM_OVERLAP,
    boilerplate_exclusions: np.ndarray | None = None,
    subwindow_len: int | None = 2048,
) -> tuple[bool, float]:
    """Screen BOTH prompt and completion independently AND concatenated against forbidden 13-grams.

    Prevents a long clean prompt from diluting a contaminated completion (or vice versa), and
    checks contiguous `subwindow_len` slices so packed 2K/4K/8K/16K windows stay strictly clean.
    Returns `(passed, worst_overlap_fraction)`.
    """
    eff_forbidden = forbidden_13grams
    if boilerplate_exclusions is not None and boilerplate_exclusions.size > 0 and eff_forbidden.size > 0:
        eff_forbidden = np.setdiff1d(eff_forbidden, boilerplate_exclusions, assume_unique=True)

    full = list(prompt_ids) + list(completion_ids)
    worst = 0.0
    for part in (prompt_ids, completion_ids, full):
        if len(part) < 13:
            continue
        ok, _h, _t, frac = passes_13gram_screen(
            part, eff_forbidden, max_overlap=max_overlap, subwindow_len=subwindow_len
        )
        if frac > worst:
            worst = frac
        if not ok:
            return False, worst
    return True, worst


def hash_13grams(token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
    """Compute deterministic 64-bit polynomial hashes for all contiguous 13-token spans."""
    arr = np.asarray(token_ids, dtype=np.uint64)
    n = int(arr.shape[0])
    if n < 13:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(n - 12, dtype=np.uint64)
    base = np.uint64(1315423911)
    salt = np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        for k in range(13):
            h = h * base + arr[k : n - 12 + k] + salt
    return h


def compute_13gram_overlap(
    token_ids: Sequence[int] | np.ndarray,
    forbidden_13grams: set[int] | np.ndarray,
) -> tuple[int, int, float]:
    """Return `(hits, total_13grams, overlap_fraction)` against a forbidden 13-gram index.

    `forbidden_13grams` may be either a Python `set[int]` or a sorted `np.ndarray[uint64]`.
    """
    grams = hash_13grams(token_ids)
    total = int(grams.size)
    if total == 0:
        return 0, 0, 0.0
    if isinstance(forbidden_13grams, np.ndarray):
        if forbidden_13grams.size == 0:
            return 0, total, 0.0
        idx = np.searchsorted(forbidden_13grams, grams)
        in_bounds = idx < forbidden_13grams.size
        hits = int(np.count_nonzero(in_bounds & (forbidden_13grams[np.minimum(idx, forbidden_13grams.size - 1)] == grams)))
        return hits, total, hits / total
    if not forbidden_13grams:
        return 0, total, 0.0
    hits = sum(1 for g in grams.tolist() if g in forbidden_13grams)
    return hits, total, hits / total


def max_allowed_13gram_hits(n_13grams: int, max_overlap: float = DEFAULT_MAX_13GRAM_OVERLAP) -> int:
    """Exact candidate-denominator integer bound: `floor(max_overlap * N_13)`.

    For candidate length `L`, `N_13 = max(0, L - 12)`:
    - `2048`  -> `N_13 = 2036`,  `max_hits = 20`  (`0.9823% <= 1%`; `21 = 1.0314% > 1%`)
    - `8192`  -> `N_13 = 8180`,  `max_hits = 81`  (`0.9902% <= 1%`; `82 = 1.0024% > 1%`)
    - `16384` -> `N_13 = 16372`, `max_hits = 163` (`0.9956% <= 1%`; `164 = 1.0017% > 1%`)
    - `32768` -> `N_13 = 32756`, `max_hits = 327` (`0.9983% <= 1%`; `328 = 1.0013% > 1%`)
    """
    if n_13grams <= 0:
        return 0
    return int(math.floor(max_overlap * n_13grams + 1e-12))


def passes_13gram_screen(
    token_ids: Sequence[int] | np.ndarray,
    forbidden_13grams: set[int] | np.ndarray,
    *,
    max_overlap: float = DEFAULT_MAX_13GRAM_OVERLAP,
    subwindow_len: int | None = None,
) -> tuple[bool, int, int, float]:
    """Return `(passed, hits, total_13grams, overlap_fraction)` under exact integer candidate bound.

    When `subwindow_len` is provided (e.g. `2048`) and `len(token_ids) > subwindow_len`, also
    checks that NO contiguous `subwindow_len`-token slice exceeds `floor(max_overlap * (subwindow_len - 12))`
    hits, preventing concentrated header matches inside long documents from tripping downstream
    packed-window verification.
    """
    grams = hash_13grams(token_ids)
    total = int(grams.size)
    if total == 0:
        return True, 0, 0, 0.0
    if isinstance(forbidden_13grams, np.ndarray):
        if forbidden_13grams.size == 0:
            return True, 0, total, 0.0
        idx = np.searchsorted(forbidden_13grams, grams)
        in_bounds = idx < forbidden_13grams.size
        mask = in_bounds & (forbidden_13grams[np.minimum(idx, forbidden_13grams.size - 1)] == grams)
        hits = int(np.count_nonzero(mask))
    else:
        if not forbidden_13grams:
            return True, 0, total, 0.0
        mask = np.fromiter((g in forbidden_13grams for g in grams.tolist()), dtype=np.bool_, count=total)
        hits = int(np.count_nonzero(mask))

    allowed = max_allowed_13gram_hits(total, max_overlap)
    frac = hits / total
    if hits > allowed:
        return False, hits, total, frac

    if subwindow_len is not None and subwindow_len >= 13:
        w_grams = subwindow_len - 12
        if total > w_grams and hits > 0:
            w_allowed = max_allowed_13gram_hits(w_grams, max_overlap)
            if hits > w_allowed:
                csum = np.empty(total + 1, dtype=np.int32)
                csum[0] = 0
                np.cumsum(mask, out=csum[1:])
                win_hits = csum[w_grams:] - csum[:-w_grams]
                max_win_hits = int(win_hits.max())
                if max_win_hits > w_allowed:
                    return False, max_win_hits, w_grams, max_win_hits / w_grams

    return True, hits, total, frac


def is_share_alike_license(license_str: str) -> bool:
    """Return True when an upstream prompt license carries a share-alike clause (e.g., CC-BY-SA)."""
    low = (license_str or "").lower()
    return "by-sa" in low or "share-alike" in low or "-sa-" in low or low.endswith("-sa")


def merge_13gram_arrays(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """Merge multiple uint64 13-gram hash arrays into one sorted unique uint64 array."""
    non_empty = [np.asarray(a, dtype=np.uint64) for a in arrays if a is not None and len(a) > 0]
    if not non_empty:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(non_empty))


def load_forbidden_13grams(eval_dirs_or_files: Sequence[str | Path]) -> np.ndarray:
    """Load and merge sealed 13-gram uint64 hash indices from `.npy` files or `.safetensors`."""
    from safetensors.numpy import load_file as load_safetensors_np

    chunks: list[np.ndarray] = []
    for raw_path in eval_dirs_or_files:
        p = Path(raw_path)
        if not p.exists():
            raise FileNotFoundError(f"Eval screening path does not exist: {p}")
        if p.is_file():
            if p.suffix == ".npy":
                chunks.append(np.load(str(p)).astype(np.uint64, copy=False).ravel())
            elif p.suffix == ".safetensors":
                data = load_safetensors_np(str(p))
                ids = data["input_ids"]
                if ids.ndim == 1:
                    chunks.append(hash_13grams(ids))
                else:
                    for row in ids:
                        chunks.append(hash_13grams(row))
            else:
                raise ValueError(f"Unsupported screening file format: {p}")
        else:
            npy_files = sorted(p.rglob("*13gram*.npy"))
            if npy_files:
                for nf in npy_files:
                    chunks.append(np.load(str(nf)).astype(np.uint64, copy=False).ravel())
            else:
                st_files = sorted(p.rglob("*.safetensors"))
                if not st_files:
                    raise FileNotFoundError(f"No 13-gram .npy or .safetensors files in {p}")
                for sf in st_files:
                    data = load_safetensors_np(str(sf))
                    if "input_ids" not in data:
                        continue
                    ids = data["input_ids"]
                    if ids.ndim == 1:
                        chunks.append(hash_13grams(ids))
                    else:
                        for row in ids:
                            chunks.append(hash_13grams(row))
    return merge_13gram_arrays(chunks)


class UnionFind:
    """Disjoint-set structure with path halving and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


@dataclasses.dataclass(slots=True)
class RolloutRecordMeta:
    """Lightweight metadata for one rollout row used during clustering and split planning."""

    row_global_idx: int
    shard_path: str
    shard_row_idx: int
    source_id: str
    source_id_stem: str
    first_user_turn_sha256: str
    domain: str
    tier: str
    source_pool: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_source_license: str
    is_truncated_think: bool = False
    cluster_id: str = ""
    split: str = ""
    cal_w2_fold: str = ""


def scan_rollout_metadata(
    rollouts_dir: Path,
    exclude_share_alike: bool = False,
) -> tuple[list[RolloutRecordMeta], dict[str, int]]:
    """Read metadata columns across all rollout Parquet shards without materializing token arrays.

    Returns `(records, license_audit)` explicitly flagging Share-Alike (`SA`) row/token counts.
    """
    shard_paths = sorted(rollouts_dir.glob("*.parquet"))
    if not shard_paths:
        raise FileNotFoundError(f"No .parquet shards found in {rollouts_dir}")

    cols = [
        "source_id",
        "source_pool",
        "domain",
        "tier",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_text",
        "prompt_source_license",
    ]
    records: list[RolloutRecordMeta] = []
    sa_seen_rows = 0
    sa_seen_tokens = 0
    sa_excluded_rows = 0
    sa_excluded_tokens = 0
    global_idx = 0
    for sp in shard_paths:
        pf = pq.ParquetFile(str(sp))
        avail_cols = set(pf.schema_arrow.names)
        read_cols = list(cols)
        has_trunc = "is_truncated_think" in avail_cols
        if has_trunc:
            read_cols.append("is_truncated_think")
        table = pq.read_table(str(sp), columns=read_cols)
        n = table.num_rows
        sids = table["source_id"].to_pylist()
        pools = table["source_pool"].to_pylist()
        doms = table["domain"].to_pylist()
        tiers = table["tier"].to_pylist()
        ptoks = table["prompt_tokens"].to_pylist()
        ctoks = table["completion_tokens"].to_pylist()
        ttoks = table["total_tokens"].to_pylist()
        ptexts = table["prompt_text"].to_pylist()
        lics = table["prompt_source_license"].to_pylist()
        truncs = table["is_truncated_think"].to_pylist() if has_trunc else [False] * n
        sp_str = str(sp)
        for local_i in range(n):
            lic = str(lics[local_i] or "")
            tt = int(ttoks[local_i])
            if is_share_alike_license(lic):
                sa_seen_rows += 1
                sa_seen_tokens += tt
                if exclude_share_alike:
                    sa_excluded_rows += 1
                    sa_excluded_tokens += tt
                    continue
            sid = str(sids[local_i])
            stem = extract_source_id_stem(sid)
            turn_hash = compute_first_user_turn_sha256(str(ptexts[local_i] or ""))
            records.append(
                RolloutRecordMeta(
                    row_global_idx=global_idx,
                    shard_path=sp_str,
                    shard_row_idx=local_i,
                    source_id=sid,
                    source_id_stem=stem,
                    first_user_turn_sha256=turn_hash,
                    domain=str(doms[local_i]),
                    tier=str(tiers[local_i]),
                    source_pool=str(pools[local_i]),
                    prompt_tokens=int(ptoks[local_i]),
                    completion_tokens=int(ctoks[local_i]),
                    total_tokens=tt,
                    prompt_source_license=lic,
                    is_truncated_think=bool(truncs[local_i]),
                )
            )
            global_idx += 1
    license_audit = {
        "share_alike_rows_in_source": sa_seen_rows,
        "share_alike_tokens_in_source": sa_seen_tokens,
        "share_alike_rows_excluded": sa_excluded_rows,
        "share_alike_tokens_excluded": sa_excluded_tokens,
        "share_alike_rows_retained": sa_seen_rows - sa_excluded_rows,
        "share_alike_tokens_retained": sa_seen_tokens - sa_excluded_tokens,
    }
    return records, license_audit


def cluster_rollouts_union_find(
    records: list[RolloutRecordMeta],
    *,
    max_key_df: int = DEFAULT_MAX_UNION_KEY_DF,
    max_cluster_fraction: float = DEFAULT_MAX_CLUSTER_FRACTION,
    enforce_giant_component_guard: bool = True,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Cluster rows by Union-Find over `(source_id_stem, first_user_turn_sha256)` with giant-component guards.

    1. Drops any `first_user_turn_sha256` union key whose document frequency exceeds `max_key_df`
       distinct `source_id_stem`s (preventing generic kickoff turns from collapsing unrelated rows).
    2. Assigns order-invariant `cluster_id = sha256(min(source_id))[:16]`.
    3. Logs `top_20_cluster_sizes` and fails closed if `len(records) >= 1000` and the largest
       cluster exceeds `max_cluster_fraction` (`0.5%`) of the dataset.
    """
    n = len(records)
    uf = UnionFind(n)

    # Count distinct source_id_stems per first_user_turn_sha256 before unioning.
    turn_to_stems: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        turn_to_stems[rec.first_user_turn_sha256].add(rec.source_id_stem)
    dropped_turn_keys = {
        th: len(stems) for th, stems in turn_to_stems.items() if len(stems) > max_key_df
    }

    stem_first: dict[str, int] = {}
    turn_first: dict[str, int] = {}

    for i, rec in enumerate(records):
        prev_s = stem_first.get(rec.source_id_stem)
        if prev_s is not None:
            uf.union(i, prev_s)
        else:
            stem_first[rec.source_id_stem] = i

        if rec.first_user_turn_sha256 not in dropped_turn_keys:
            prev_t = turn_first.get(rec.first_user_turn_sha256)
            if prev_t is not None:
                uf.union(i, prev_t)
            else:
                turn_first[rec.first_user_turn_sha256] = i

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)

    clusters: dict[str, list[int]] = {}
    for member_indices in comps.values():
        min_sid = min(records[idx].source_id for idx in member_indices)
        cid = hashlib.sha256(min_sid.encode("utf-8")).hexdigest()[:16]
        if cid in clusters:
            cid = hashlib.sha256(min_sid.encode("utf-8")).hexdigest()[:32]
        member_indices.sort(key=lambda idx: records[idx].source_id)
        for idx in member_indices:
            records[idx].cluster_id = cid
        clusters[cid] = member_indices

    sizes_desc = sorted((len(v) for v in clusters.values()), reverse=True)
    max_sz = sizes_desc[0] if sizes_desc else 0
    largest_frac = (max_sz / n) if n > 0 else 0.0
    if enforce_giant_component_guard and n >= 1000 and largest_frac > max_cluster_fraction:
        raise RuntimeError(
            f"Union-Find giant-component guard tripped: largest cluster has {max_sz}/{n} rows "
            f"({largest_frac*100:.3f}% > {max_cluster_fraction*100:.3f}% limit)."
        )

    cluster_audit = {
        "unique_clusters": len(clusters),
        "multi_row_clusters": sum(1 for v in clusters.values() if len(v) > 1),
        "rows_in_multi_clusters": sum(len(v) for v in clusters.values() if len(v) > 1),
        "max_cluster_size": max_sz,
        "largest_cluster_fraction": largest_frac,
        "top_20_cluster_sizes": sizes_desc[:20],
        "max_key_df": max_key_df,
        "dropped_high_df_turn_keys_count": len(dropped_turn_keys),
        "dropped_high_df_turn_keys": dict(
            sorted(dropped_turn_keys.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
        ),
    }
    return clusters, cluster_audit


def _salted_unit_hash(salt: str, key: str) -> float:
    """Map `(salt, key)` via SHA-256 uniformly into `[0.0, 1.0)` (strictly order-independent)."""
    digest = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def assign_disjoint_splits(
    records: list[RolloutRecordMeta],
    clusters: Mapping[str, list[int]],
    *,
    split_fractions: Mapping[str, float] = SPLIT_FRACTIONS,
    sealed_test_fraction: float = 0.0,
    seed: int = 20261223,
) -> dict[str, list[int]]:
    """Order-independent salted-SHA256 cluster assignment into strictly disjoint splits.

    Each cluster is assigned strictly from `sha256(f"split:{seed}:{cluster_id}")` mapped onto
    contiguous `[0, 1)` intervals (`P_VAL`, `P_CAL`, `P_DRAFT`, optional `P_SEALED_TEST`, `P_QAD`).
    Adding or removing unrelated clusters NEVER shifts any other cluster's split assignment.
    For `P_CAL`, also assigns a cluster-grouped `cal_w2_fold` (`train_85` vs `guard_15`) via
    `sha256(f"cal_w2:{seed}:{cluster_id}")` so coupled-W2 guard and bootstrap resamples stay
    strictly cluster-grouped.
    """
    if sealed_test_fraction < 0.0 or sealed_test_fraction >= 0.20:
        raise ValueError(f"sealed_test_fraction must lie in [0.0, 0.20), got {sealed_test_fraction}")

    eff_fracs: dict[str, float] = {s: float(split_fractions[s]) for s in SPLIT_ORDER}
    if sealed_test_fraction > 0.0:
        eff_fracs["P_QAD"] = eff_fracs["P_QAD"] - sealed_test_fraction
        eff_fracs["P_SEALED_TEST"] = sealed_test_fraction
    frac_sum = sum(eff_fracs.values())
    if abs(frac_sum - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1.0, got {frac_sum}")

    active_splits = tuple(
        s for s in ("P_VAL", "P_CAL", "P_DRAFT", "P_SEALED_TEST", "P_QAD") if s in eff_fracs
    )
    cum_cuts: list[tuple[str, float]] = []
    acc = 0.0
    for s in active_splits:
        acc += eff_fracs[s]
        cum_cuts.append((s, acc))

    split_rows: dict[str, list[int]] = {s: [] for s in active_splits}
    salt = f"trellismx-v2-split-{seed}"
    w2_salt = f"trellismx-v2-cal-w2-{seed}"

    for cid in sorted(clusters.keys()):
        u = _salted_unit_hash(salt, cid)
        chosen = active_splits[-1]
        for s_name, cut in cum_cuts:
            if u < cut:
                chosen = s_name
                break
        w2_fold = ""
        if chosen == "P_CAL":
            w2_fold = "guard_15" if _salted_unit_hash(w2_salt, cid) < 0.15 else "train_85"
        for idx in clusters[cid]:
            records[idx].split = chosen
            records[idx].cal_w2_fold = w2_fold
            split_rows[chosen].append(idx)

    return split_rows


def select_capped_rollout_indices(
    records: Sequence[RolloutRecordMeta],
    split_indices: Sequence[int],
    *,
    target_tokens: int,
    total_blend_tokens: int,
    domain_caps: Mapping[str, float] = DOMAIN_SHARE_CAPS,
    seed: int = 20261223,
) -> tuple[list[int], dict[str, int]]:
    """Select rollout rows from a split up to `target_tokens` respecting domain-share caps.

    Each capped domain `d` is strictly bounded by `floor(domain_caps[d] * total_blend_tokens)`.
    Selection order within each domain is deterministic by `sha256(f"{seed}:{source_id}")`.
    """
    by_dom: dict[str, list[int]] = defaultdict(list)
    for idx in split_indices:
        by_dom[records[idx].domain].append(idx)

    for dom in by_dom:
        by_dom[dom].sort(
            key=lambda idx: hashlib.sha256(f"{seed}:{records[idx].source_id}".encode("utf-8")).hexdigest()
        )

    cap_budgets: dict[str, int] = {
        dom: int(math.floor(cap * total_blend_tokens)) for dom, cap in domain_caps.items()
    }
    dom_selected_tokens: Counter[str] = Counter()
    selected: list[int] = []
    total_sel = 0

    # Round 1: allocate uncapped domains first so non-swe/non-agentic diversity is maximized.
    uncapped_doms = sorted(d for d in by_dom if d not in cap_budgets)
    capped_doms = sorted(d for d in by_dom if d in cap_budgets)

    # Interleave uncapped domains proportionally by available token mass so no single uncapped
    # domain monopolizes small target budgets (such as P_CAL).
    uncapped_avail = {d: sum(records[i].total_tokens for i in by_dom[d]) for d in uncapped_doms}
    total_uncapped_avail = sum(uncapped_avail.values())
    capped_max_total = sum(
        min(cap_budgets[d], sum(records[i].total_tokens for i in by_dom[d])) for d in capped_doms
    )
    uncapped_target = max(0, target_tokens - capped_max_total)
    # Allow uncapped domains to supply as much as possible up to target_tokens when capped
    # domains don't consume their full cap, compute per-domain soft quota first.
    if total_uncapped_avail > 0:
        # Take uncapped rows in deterministic domain-stratified round-robin until either
        # uncapped_target is met (leaving exact room for capped domains) or uncapped pool ends.
        cursors = {d: 0 for d in uncapped_doms}
        dom_soft = {
            d: max(1, int(math.floor(max(uncapped_target, target_tokens - capped_max_total) * (uncapped_avail[d] / total_uncapped_avail))))
            for d in uncapped_doms
        }
        progressed = True
        while total_sel < target_tokens and progressed:
            progressed = False
            for d in uncapped_doms:
                if total_sel >= target_tokens:
                    break
                cur = cursors[d]
                if cur >= len(by_dom[d]):
                    continue
                if dom_selected_tokens[d] >= dom_soft[d] and any(
                    cursors[od] < len(by_dom[od]) and dom_selected_tokens[od] < dom_soft[od]
                    for od in uncapped_doms
                ):
                    continue
                idx = by_dom[d][cur]
                toks = records[idx].total_tokens
                cursors[d] += 1
                selected.append(idx)
                dom_selected_tokens[d] += toks
                total_sel += toks
                progressed = True
                if total_sel >= uncapped_target and capped_max_total > 0:
                    # Pause uncapped allocation once uncapped_target is reached; fill capped next.
                    progressed = False
                    break
            if total_sel >= uncapped_target and capped_max_total > 0:
                break

        # Fill capped domains strictly within their cap budgets.
        for d in capped_doms:
            cap_lim = cap_budgets[d]
            for idx in by_dom[d]:
                if total_sel >= target_tokens:
                    break
                toks = records[idx].total_tokens
                if dom_selected_tokens[d] + toks > cap_lim:
                    continue
                selected.append(idx)
                dom_selected_tokens[d] += toks
                total_sel += toks

        # Top up any remaining gap with unused uncapped rows.
        if total_sel < target_tokens:
            progressed = True
            while total_sel < target_tokens and progressed:
                progressed = False
                for d in uncapped_doms:
                    if total_sel >= target_tokens:
                        break
                    cur = cursors[d]
                    if cur >= len(by_dom[d]):
                        continue
                    idx = by_dom[d][cur]
                    cursors[d] += 1
                    selected.append(idx)
                    dom_selected_tokens[d] += records[idx].total_tokens
                    total_sel += records[idx].total_tokens
                    progressed = True
    else:
        for d in capped_doms:
            cap_lim = cap_budgets[d]
            for idx in by_dom[d]:
                if total_sel >= target_tokens:
                    break
                toks = records[idx].total_tokens
                if dom_selected_tokens[d] + toks > cap_lim:
                    continue
                selected.append(idx)
                dom_selected_tokens[d] += toks
                total_sel += toks

    # Strict post-selection exact-denominator guard: when capping a standalone pool
    # (`total_blend_tokens == target_tokens`), whole-row quantization can leave `total_sel`
    # slightly below `total_blend_tokens`, nudging another capped domain above its cap.
    # Trim trailing rows from any domain exceeding `cap * actual_denom` until exact.
    if total_blend_tokens <= target_tokens and selected:
        while total_sel > 0:
            violating = [
                d
                for d, cap in domain_caps.items()
                if dom_selected_tokens[d] > int(math.floor(cap * total_sel))
            ]
            if not violating:
                break
            for d in violating:
                # Pop the last selected row belonging to domain `d`.
                for pos in range(len(selected) - 1, -1, -1):
                    idx = selected[pos]
                    if records[idx].domain == d:
                        toks = records[idx].total_tokens
                        selected.pop(pos)
                        dom_selected_tokens[d] -= toks
                        total_sel -= toks
                        break

    return selected, dict(dom_selected_tokens)


def iter_rollout_token_sequences(
    records: Sequence[RolloutRecordMeta],
    selected_indices: Sequence[int],
    *,
    eos_token_id: int = DS41_EOS_ID,
) -> Iterator[tuple[RolloutRecordMeta, list[int], list[int]]]:
    """Stream `(meta, prompt_ids, completion_ids)` for selected rollout rows grouped by shard."""
    by_shard: dict[str, list[tuple[int, RolloutRecordMeta]]] = defaultdict(list)
    for idx in selected_indices:
        rec = records[idx]
        by_shard[rec.shard_path].append((rec.shard_row_idx, rec))

    for shard_path in sorted(by_shard.keys()):
        wanted = sorted(by_shard[shard_path], key=lambda x: x[0])
        wanted_rows = [w[0] for w in wanted]
        table = pq.read_table(shard_path, columns=["prompt_ids", "completion_ids"])
        sub = table.take(pa.array(wanted_rows, type=pa.int64()))
        pids_col = sub["prompt_ids"].to_pylist()
        cids_col = sub["completion_ids"].to_pylist()
        for (_, rec), pids, cids in zip(wanted, pids_col, cids_col):
            p_seq = [int(t) for t in pids]
            c_seq = [int(t) for t in cids]
            if not c_seq or c_seq[-1] != eos_token_id:
                c_seq.append(eos_token_id)
            yield rec, p_seq, c_seq


def _iter_local_raw_texts(domain_dir: Path) -> Iterator[str]:
    """Yield raw text documents from local `.jsonl`, `.jsonl.gz`, `.parquet`, or `.txt` files."""
    files = sorted(
        p
        for p in domain_dir.rglob("*")
        if p.is_file() and (p.suffix in (".jsonl", ".txt", ".parquet") or p.name.endswith(".jsonl.gz"))
    )
    for p in files:
        if p.name.endswith(".jsonl.gz"):
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("content") or obj.get("prompt") or ""
                    if isinstance(txt, str) and len(txt) >= 32:
                        yield txt
        elif p.suffix == ".jsonl":
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("content") or obj.get("prompt") or ""
                    if isinstance(txt, str) and len(txt) >= 32:
                        yield txt
        elif p.suffix == ".parquet":
            pf = pq.ParquetFile(str(p))
            schema_names = set(pf.schema_arrow.names)
            field = next((c for c in ("text", "content", "article", "context", "prompt") if c in schema_names), None)
            if field is None:
                continue
            for batch in pf.iter_batches(batch_size=256, columns=[field]):
                for val in batch.column(0).to_pylist():
                    if isinstance(val, str) and len(val) >= 32:
                        yield val
        elif p.suffix == ".txt":
            txt = p.read_text(encoding="utf-8")
            if len(txt) >= 32:
                yield txt


def extract_hf_row_text(row: Mapping[str, Any], text_field: str | Sequence[str]) -> str:
    """Extract clean UTF-8 text from string, list-of-strings, chat/ShareGPT list, or multi-field rows."""
    if isinstance(text_field, (tuple, list)):
        parts: list[str] = []
        for fld in text_field:
            seg = extract_hf_row_text(row, fld)
            if seg:
                parts.append(seg)
        return "\n\n".join(parts)

    val = row.get(text_field)
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, dict):
                role = str(item.get("role") or item.get("from") or "")
                content = str(item.get("content") or item.get("value") or "")
                if content:
                    parts.append(f"{role}: {content}".strip() if role else content)
            elif isinstance(item, str):
                if item:
                    parts.append(item)
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return ""


def iter_raw_domain_documents(
    domain: str,
    *,
    raw_local_dir: Path | None = None,
    allow_streaming: bool = True,
) -> Iterator[str]:
    """Yield clean raw text documents for one Equal-11 complement domain.

    Checks `raw_local_dir/<domain>` first; falls back to live-verified public Parquet
    Hugging Face streaming sources when `allow_streaming=True`. Continues seamlessly to
    backup sources if an earlier source exhausts. Raises `RuntimeError` if zero docs yield.
    """
    yielded = 0
    if raw_local_dir is not None:
        dom_dir = raw_local_dir / domain
        if dom_dir.is_dir():
            for doc in _iter_local_raw_texts(dom_dir):
                yielded += 1
                yield doc
            if yielded > 0:
                return

    if not allow_streaming:
        raise RuntimeError(
            f"No local raw corpus found for domain '{domain}' under {raw_local_dir} "
            f"and streaming is disabled."
        )

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            f"Domain '{domain}' requires Hugging Face streaming (`datasets` package), "
            f"which is not installed. Supply `--raw-local-dir` for offline execution."
        ) from exc

    sources = PUBLIC_RAW_SOURCES.get(domain, ())
    errors: list[str] = []
    for src in sources:
        try:
            ds = load_dataset(
                src["repo_id"],
                name=src["name"],
                split=src["split"],
                streaming=True,
            )
            field = src["text_field"]
            for row in ds:
                txt = extract_hf_row_text(row, field)
                if len(txt) >= 32:
                    yielded += 1
                    yield txt
        except Exception as exc:
            errors.append(f"{src['repo_id']}({src['name']}/{src['split']}): {exc}")
            continue
    if yielded == 0:
        raise RuntimeError(
            f"Failed to stream any clean documents for raw domain '{domain}': {'; '.join(errors)}"
        )


def pack_screened_windows(
    token_stream: Sequence[int],
    seq_len: int,
    *,
    n_windows: int,
    forbidden_13grams: np.ndarray,
    max_overlap: float,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Pack exactly `n_windows` int32 windows verified individually to `<= max_overlap` 13-grams.

    Skips any window whose boundary concatenation of individually clean documents accumulates
    `> floor(max_overlap * (seq_len - 12))` forbidden 13-grams. Returns `(windows, dropped_windows)`.
    """
    n_avail = len(token_stream) // seq_len
    if n_avail < n_windows:
        raise ValueError(
            f"Insufficient tokens for {n_windows} x {seq_len} windows: "
            f"have {len(token_stream):,} ({n_avail} windows), need {n_windows * seq_len:,}"
        )
    raw = np.asarray(token_stream[: n_avail * seq_len], dtype=np.int32).reshape(n_avail, seq_len)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_avail)

    kept: list[np.ndarray] = []
    dropped = 0
    for idx in order:
        row = raw[idx]
        if forbidden_13grams.size > 0:
            ok, _h, _t, _f = passes_13gram_screen(row, forbidden_13grams, max_overlap=max_overlap)
            if not ok:
                dropped += 1
                continue
        kept.append(row)
        if len(kept) >= n_windows:
            break

    if len(kept) < n_windows:
        raise RuntimeError(
            f"After packed-window 13-gram screening, only {len(kept)}/{n_windows} clean windows "
            f"(seq_len={seq_len}, dropped={dropped})."
        )
    return np.ascontiguousarray(np.stack(kept, axis=0), dtype=np.int32), dropped


def pack_token_stream_exact(
    token_stream: Sequence[int],
    seq_len: int,
    *,
    n_windows: int,
    seed: int,
) -> np.ndarray:
    """Pack a flat token sequence into `[n_windows, seq_len]` int32 windows deterministically."""
    needed = n_windows * seq_len
    if len(token_stream) < needed:
        raise ValueError(
            f"Insufficient tokens for {n_windows} x {seq_len} windows: "
            f"have {len(token_stream):,}, need {needed:,}"
        )
    arr = np.asarray(token_stream[:needed], dtype=np.int32).reshape(n_windows, seq_len)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_windows)
    return np.ascontiguousarray(arr[perm])


def _allocate_domain_tokens_with_screening(
    doc_iter: Iterator[tuple[str, list[int]]],
    forbidden_13grams: np.ndarray,
    *,
    target_tokens: int,
    max_overlap: float,
    seen_doc_hashes: set[bytes],
    eos_token_id: int,
) -> tuple[list[int], list[list[int]], dict[str, int]]:
    """Screen token sequences to `<= max_overlap` 13-gram overlap and collect `target_tokens`.

    Returns `(flat_tokens, per_doc_sequences, stats)`.
    """
    collected_docs: list[list[int]] = []
    flat: list[int] = []
    rejected_overlap = 0
    rejected_dup = 0
    accepted = 0

    for _doc_id, seq in doc_iter:
        if len(flat) >= target_tokens:
            break
        if len(seq) < 16:
            continue
        doc_bytes = np.asarray(seq, dtype=np.int32).tobytes()
        dh = hashlib.blake2b(doc_bytes, digest_size=12).digest()
        if dh in seen_doc_hashes:
            rejected_dup += 1
            continue
        ok, _hits, _tot, _frac = passes_13gram_screen(seq, forbidden_13grams, max_overlap=max_overlap)
        if not ok:
            rejected_overlap += 1
            continue
        seen_doc_hashes.add(dh)
        if seq[-1] != eos_token_id:
            seq = list(seq) + [eos_token_id]
        collected_docs.append(seq)
        flat.extend(seq)
        accepted += 1

    return flat, collected_docs, {
        "accepted_docs": accepted,
        "rejected_overlap_docs": rejected_overlap,
        "rejected_duplicate_docs": rejected_dup,
        "collected_tokens": len(flat),
    }


def compute_exact_window_counts(
    total_tokens: int,
    *,
    short_seq_lens: tuple[int, int] = (2048, 4096),
    long_seq_lens: tuple[int, int] = (8192, 16384),
    long_share: float = QAD_LONG_WINDOW_SHARE,
) -> dict[int, int]:
    """Compute exact per-length window counts achieving exact `25%` 8K-16K and `75%` 2K-4K share.

    Aligns `total_tokens` down to a multiple of `lcm(max(long_seq_lens) * 4, ...)` so the
    `25% / 75%` ratio holds exactly without rounding drift.
    """
    s_lo, s_hi = short_seq_lens
    l_lo, l_hi = long_seq_lens
    long_tokens_raw = int(round(total_tokens * long_share))
    short_tokens_raw = total_tokens - long_tokens_raw

    # Half of long tokens in 8K, half in 16K (when large enough); otherwise all in 8K.
    if long_tokens_raw >= l_hi + l_lo:
        n_l_hi = (long_tokens_raw // 2) // l_hi
        rem_long = long_tokens_raw - n_l_hi * l_hi
        n_l_lo = rem_long // l_lo
    else:
        n_l_hi = 0
        n_l_lo = long_tokens_raw // l_lo

    actual_long = n_l_lo * l_lo + n_l_hi * l_hi
    if actual_long == 0:
        raise ValueError(
            f"total_tokens={total_tokens} is too small to allocate at least one {l_lo}-token long window."
        )
    # Match short tokens strictly to exact (1 - long_share) / long_share ratio of actual_long.
    desired_short = int(round(actual_long * (1.0 - long_share) / long_share))
    n_s_hi = (desired_short // 2) // s_hi
    rem_short = desired_short - n_s_hi * s_hi
    n_s_lo = rem_short // s_lo

    counts: dict[int, int] = {}
    if n_s_lo > 0:
        counts[s_lo] = n_s_lo
    if n_s_hi > 0:
        counts[s_hi] = n_s_hi
    if n_l_lo > 0:
        counts[l_lo] = n_l_lo
    if n_l_hi > 0:
        counts[l_hi] = n_l_hi
    return counts


def run_dry_run_audit(
    rollouts_dir: Path,
    *,
    seed: int = 20261223,
    exclude_share_alike: bool = False,
    sealed_test_fraction: float = 0.0,
    max_key_df: int = DEFAULT_MAX_UNION_KEY_DF,
    max_cluster_fraction: float = DEFAULT_MAX_CLUSTER_FRACTION,
) -> dict[str, Any]:
    """Run real Union-Find clustering and disjoint split audit on rollout Parquet shards."""
    t0 = time.time()
    records, license_audit = scan_rollout_metadata(
        rollouts_dir, exclude_share_alike=exclude_share_alike
    )
    clusters, cluster_audit = cluster_rollouts_union_find(
        records,
        max_key_df=max_key_df,
        max_cluster_fraction=max_cluster_fraction,
    )
    split_rows = assign_disjoint_splits(
        records,
        clusters,
        sealed_test_fraction=sealed_test_fraction,
        seed=seed,
    )

    # Verify zero cross-split overlap on clusters, source_id stems, and first_user_turn hashes.
    active_splits = tuple(split_rows.keys())
    dropped_turns = set(cluster_audit["dropped_high_df_turn_keys"].keys())
    split_clusters: dict[str, set[str]] = {}
    split_stems: dict[str, set[str]] = {}
    split_turns: dict[str, set[str]] = {}
    split_stats: dict[str, dict[str, Any]] = {}

    total_tokens = sum(r.total_tokens for r in records)
    raw_dom_rows: Counter[str] = Counter()
    raw_dom_toks: Counter[str] = Counter()
    for r in records:
        raw_dom_rows[r.domain] += 1
        raw_dom_toks[r.domain] += r.total_tokens

    for s in active_splits:
        idxs = split_rows[s]
        cset = {records[i].cluster_id for i in idxs}
        sset = {records[i].source_id_stem for i in idxs}
        tset = {
            records[i].first_user_turn_sha256
            for i in idxs
            if records[i].first_user_turn_sha256 not in dropped_turns
        }
        split_clusters[s] = cset
        split_stems[s] = sset
        split_turns[s] = tset
        dom_toks: Counter[str] = Counter()
        dom_rows: Counter[str] = Counter()
        p_toks = 0
        c_toks = 0
        for i in idxs:
            r = records[i]
            dom_toks[r.domain] += r.total_tokens
            dom_rows[r.domain] += 1
            p_toks += r.prompt_tokens
            c_toks += r.completion_tokens
        s_toks = p_toks + c_toks
        split_stats[s] = {
            "rows": len(idxs),
            "clusters": len(cset),
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": s_toks,
            "token_share": s_toks / total_tokens if total_tokens else 0.0,
            "domain_rows": dict(sorted(dom_rows.items())),
            "domain_tokens": dict(sorted(dom_toks.items())),
        }

    shared_clusters = 0
    shared_stems = 0
    shared_turns = 0
    for i, s1 in enumerate(active_splits):
        for s2 in active_splits[i + 1 :]:
            shared_clusters += len(split_clusters[s1] & split_clusters[s2])
            shared_stems += len(split_stems[s1] & split_stems[s2])
            shared_turns += len(split_turns[s1] & split_turns[s2])

    # Verify cluster-grouped 85/15 coupled-W2 fold balance inside P_CAL.
    pcal_train85_clusters = {
        records[i].cluster_id for i in split_rows["P_CAL"] if records[i].cal_w2_fold == "train_85"
    }
    pcal_guard15_clusters = {
        records[i].cluster_id for i in split_rows["P_CAL"] if records[i].cal_w2_fold == "guard_15"
    }

    # Compute P_CAL capped token budget and P_QAD 55/45 maximum feasible token budget (by TOKEN share).
    pcal_dom_toks = split_stats["P_CAL"]["domain_tokens"]
    pcal_uncapped = sum(v for k, v in pcal_dom_toks.items() if k not in DOMAIN_SHARE_CAPS)
    pcal_max_capped_total = int(pcal_uncapped / (1.0 - sum(DOMAIN_SHARE_CAPS.values())))
    pcal_sel_idx, pcal_sel_doms = select_capped_rollout_indices(
        records,
        split_rows["P_CAL"],
        target_tokens=pcal_max_capped_total,
        total_blend_tokens=pcal_max_capped_total,
        seed=seed + 11,
    )
    pcal_sel_total = sum(pcal_sel_doms.values())
    pcal_sel_rows_by_dom = Counter(records[i].domain for i in pcal_sel_idx)

    pqad_dom_toks = split_stats["P_QAD"]["domain_tokens"]
    pqad_uncapped = sum(v for k, v in pqad_dom_toks.items() if k not in DOMAIN_SHARE_CAPS)
    uncapped_qad_share = QAD_ROLLOUT_SHARE - sum(DOMAIN_SHARE_CAPS.values())
    pqad_max_blend_tokens = int(pqad_uncapped / uncapped_qad_share)
    pqad_rollout_budget = int(round(pqad_max_blend_tokens * QAD_ROLLOUT_SHARE))
    pqad_sel_idx, pqad_sel_doms = select_capped_rollout_indices(
        records,
        split_rows["P_QAD"],
        target_tokens=pqad_rollout_budget,
        total_blend_tokens=pqad_max_blend_tokens,
        seed=seed + 23,
    )
    pqad_sel_total = sum(pqad_sel_doms.values())
    pqad_sel_rows_by_dom = Counter(records[i].domain for i in pqad_sel_idx)

    return {
        "schema_version": SCHEMA_VERSION,
        "rollouts_dir": str(rollouts_dir),
        "seed": seed,
        "exclude_share_alike": exclude_share_alike,
        "sealed_test_fraction": sealed_test_fraction,
        "share_alike_flagged": license_audit["share_alike_rows_retained"] > 0,
        "license_audit": license_audit,
        "elapsed_sec": round(time.time() - t0, 3),
        "total_rows": len(records),
        "total_tokens": total_tokens,
        "raw_source_domain_shares": {
            "swe_row_share": raw_dom_rows["swe"] / len(records) if records else 0.0,
            "swe_token_share": raw_dom_toks["swe"] / total_tokens if total_tokens else 0.0,
            "tool_agentic_row_share": raw_dom_rows["tool_agentic"] / len(records) if records else 0.0,
            "tool_agentic_token_share": raw_dom_toks["tool_agentic"] / total_tokens if total_tokens else 0.0,
        },
        "unique_clusters": cluster_audit["unique_clusters"],
        "multi_row_clusters": cluster_audit["multi_row_clusters"],
        "rows_in_multi_clusters": cluster_audit["rows_in_multi_clusters"],
        "max_cluster_size": cluster_audit["max_cluster_size"],
        "cluster_audit": cluster_audit,
        "cross_split_overlap": {
            "shared_clusters": shared_clusters,
            "shared_source_id_stems": shared_stems,
            "shared_first_user_turn_sha256": shared_turns,
        },
        "p_cal_w2_guard_folds": {
            "train_85_clusters": len(pcal_train85_clusters),
            "guard_15_clusters": len(pcal_guard15_clusters),
            "shared_clusters_across_w2_folds": len(pcal_train85_clusters & pcal_guard15_clusters),
        },
        "splits": split_stats,
        "p_cal_capped_audit": {
            "cap_enforcement_basis": "token_share",
            "selected_rows": len(pcal_sel_idx),
            "selected_tokens": pcal_sel_total,
            "swe_token_share": pcal_sel_doms.get("swe", 0) / pcal_sel_total if pcal_sel_total else 0.0,
            "tool_agentic_token_share": (
                pcal_sel_doms.get("tool_agentic", 0) / pcal_sel_total if pcal_sel_total else 0.0
            ),
            "swe_row_share": pcal_sel_rows_by_dom["swe"] / len(pcal_sel_idx) if pcal_sel_idx else 0.0,
            "tool_agentic_row_share": (
                pcal_sel_rows_by_dom["tool_agentic"] / len(pcal_sel_idx) if pcal_sel_idx else 0.0
            ),
            "swe_share": pcal_sel_doms.get("swe", 0) / pcal_sel_total if pcal_sel_total else 0.0,
            "tool_agentic_share": (
                pcal_sel_doms.get("tool_agentic", 0) / pcal_sel_total if pcal_sel_total else 0.0
            ),
            "domain_tokens": dict(sorted(pcal_sel_doms.items())),
        },
        "p_qad_55_45_audit": {
            "cap_enforcement_basis": "token_share",
            "max_feasible_blend_tokens": pqad_max_blend_tokens,
            "rollout_target_tokens": pqad_rollout_budget,
            "raw_complement_target_tokens": pqad_max_blend_tokens - pqad_rollout_budget,
            "selected_rollout_rows": len(pqad_sel_idx),
            "selected_rollout_tokens": pqad_sel_total,
            "swe_blend_share": pqad_sel_doms.get("swe", 0) / pqad_max_blend_tokens if pqad_max_blend_tokens else 0.0,
            "tool_agentic_blend_share": (
                pqad_sel_doms.get("tool_agentic", 0) / pqad_max_blend_tokens if pqad_max_blend_tokens else 0.0
            ),
            "swe_rollout_row_share": (
                pqad_sel_rows_by_dom["swe"] / len(pqad_sel_idx) if pqad_sel_idx else 0.0
            ),
            "tool_agentic_rollout_row_share": (
                pqad_sel_rows_by_dom["tool_agentic"] / len(pqad_sel_idx) if pqad_sel_idx else 0.0
            ),
            "rollout_domain_tokens": dict(sorted(pqad_sel_doms.items())),
        },
    }


def _write_cluster_assignment_parquet(
    out_path: Path,
    records: Sequence[RolloutRecordMeta],
    indices: Sequence[int],
) -> None:
    """Write per-split cluster membership metadata Parquet for fail-closed leakage auditing."""
    table = pa.table(
        {
            "source_id": [records[i].source_id for i in indices],
            "source_id_stem": [records[i].source_id_stem for i in indices],
            "first_user_turn_sha256": [records[i].first_user_turn_sha256 for i in indices],
            "cluster_id": [records[i].cluster_id for i in indices],
            "split": [records[i].split for i in indices],
            "cal_w2_fold": [records[i].cal_w2_fold for i in indices],
            "domain": [records[i].domain for i in indices],
            "tier": [records[i].tier for i in indices],
            "total_tokens": pa.array([records[i].total_tokens for i in indices], type=pa.int32()),
        }
    )
    pq.write_table(table, str(out_path), compression="zstd")


def build_disjoint_splits_pipeline(
    *,
    rollouts_dir: Path,
    out_dir: Path,
    eval_screen_paths: Sequence[str | Path] = (),
    raw_local_dir: Path | None = None,
    tokenizer_dir: str | Path | None = None,
    allow_raw_streaming: bool = True,
    qad_total_tokens: int = 65_536_000,
    cal_total_tokens: int = 1_048_576,
    val_total_tokens: int = 524_288,
    draft_total_tokens: int = 4_194_304,
    cal_seq_len: int = 2048,
    val_seq_len: int = 2048,
    draft_seq_len: int = 4096,
    max_overlap: float = DEFAULT_MAX_13GRAM_OVERLAP,
    max_repeat_ratio: float = DEFAULT_MAX_COMPLETION_REPEAT_RATIO,
    max_key_df: int = DEFAULT_MAX_UNION_KEY_DF,
    max_cluster_fraction: float = DEFAULT_MAX_CLUSTER_FRACTION,
    sealed_test_fraction: float = 0.0,
    exclude_share_alike: bool = False,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Execute strict pipeline: canonicalize -> cluster -> screen -> salted-hash split -> rebalance."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_meta_dir = out_dir / "split_assignments"
    packs_dir = out_dir / "packs"
    splits_meta_dir.mkdir(parents=True, exist_ok=True)
    packs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load external sealed eval 13-gram index (Equal-11 + OOD-15 + LongCtx-32K).
    external_forbidden = (
        load_forbidden_13grams(eval_screen_paths) if eval_screen_paths else np.empty(0, dtype=np.uint64)
    )

    # 2. Canonicalize & Union-Find cluster with giant-component guard, then salted-hash split.
    records, license_audit = scan_rollout_metadata(
        rollouts_dir, exclude_share_alike=exclude_share_alike
    )
    clusters, cluster_audit = cluster_rollouts_union_find(
        records,
        max_key_df=max_key_df,
        max_cluster_fraction=max_cluster_fraction,
    )
    split_rows = assign_disjoint_splits(
        records,
        clusters,
        sealed_test_fraction=sealed_test_fraction,
        seed=seed,
    )

    # Write strict per-split membership ledgers before any downstream packing.
    for s, idxs in split_rows.items():
        _write_cluster_assignment_parquet(splits_meta_dir / f"{s}.parquet", records, idxs)

    # 3. Materialize P_VAL first, seal its 13-gram index, and add P_VAL 13-grams to forbidden set!
    seen_doc_hashes: set[bytes] = set()
    p_val_docs: list[list[int]] = []
    p_val_flat: list[int] = []
    p_val_rej_overlap = 0
    for rec, pids, cids in iter_rollout_token_sequences(records, split_rows["P_VAL"]):
        if len(p_val_flat) >= val_total_tokens:
            break
        ok, _ = screen_prompt_and_completion(pids, cids, external_forbidden, max_overlap=max_overlap)
        if not ok:
            p_val_rej_overlap += 1
            continue
        seq = pids + cids
        dh = hashlib.blake2b(np.asarray(seq, dtype=np.int32).tobytes(), digest_size=12).digest()
        if dh in seen_doc_hashes:
            continue
        seen_doc_hashes.add(dh)
        p_val_docs.append(seq)
        p_val_flat.extend(seq)

    n_val_win = len(p_val_flat) // val_seq_len
    if n_val_win < 1:
        raise RuntimeError(
            f"P_VAL collected only {len(p_val_flat)} tokens; need at least {val_seq_len}."
        )
    p_val_tensor = pack_token_stream_exact(p_val_flat, val_seq_len, n_windows=n_val_win, seed=seed + 1)
    save_safetensors_np({"input_ids": p_val_tensor}, str(packs_dir / "P_VAL.safetensors"))

    p_val_13gram_chunks = [hash_13grams(doc) for doc in p_val_docs]
    for row in p_val_tensor:
        p_val_13gram_chunks.append(hash_13grams(row))
    p_val_13grams = merge_13gram_arrays(p_val_13gram_chunks)
    np.save(str(packs_dir / "P_VAL_13grams.npy"), p_val_13grams)

    # Identify ubiquitous rollout template 13-grams (DF >= 0.5% in P_QAD) for internal P_VAL
    # screening ONLY; external eval (Equal-11, OOD-15, LongCtx-32K) uses ZERO boilerplate exclusions!
    boilerplate_13grams, boilerplate_audit = compute_rollout_boilerplate_13grams(
        records, split_rows["P_QAD"], p_val_13grams, seed=seed
    )
    np.save(str(packs_dir / "boilerplate_13grams.npy"), boilerplate_13grams)
    pval_forbidden_effective = (
        np.setdiff1d(p_val_13grams, boilerplate_13grams, assume_unique=True)
        if boilerplate_13grams.size > 0
        else p_val_13grams
    )

    # Every training/calibration/draft split is screened strictly against raw external_forbidden
    # (Equal-11 + OOD-15 + 32K) AND pval_forbidden_effective.
    all_forbidden_raw = merge_13gram_arrays([external_forbidden, pval_forbidden_effective])

    # 4. Build P_CAL (strictly enforcing swe <= 12% and tool_agentic <= 13% ONLINE after screening).
    # Collect small uncapped oversupply (+5% capped at cal_seq_len*4 minimum) so packed-window
    # boundary screening always yields exact target windows with 0 violations while keeping
    # swe <= 12% and tool_agentic <= 13% of `cal_total_tokens`.
    cal_target_wins = max(1, cal_total_tokens // cal_seq_len)
    cal_exact_tokens = cal_target_wins * cal_seq_len
    cal_oversupply = cal_exact_tokens + max(cal_seq_len * 2, int(cal_exact_tokens * 0.05))
    p_cal_res = _collect_capped_rollout_pool(
        records,
        split_rows["P_CAL"],
        target_tokens=cal_oversupply,
        total_blend_tokens=cal_exact_tokens,
        external_forbidden=external_forbidden,
        pval_forbidden_effective=pval_forbidden_effective,
        max_overlap=max_overlap,
        max_repeat_ratio=max_repeat_ratio,
        domain_caps=DOMAIN_SHARE_CAPS,
        seed=seed + 2,
        split_into_long_short=False,
    )
    p_cal_flat: list[int] = [t for doc in p_cal_res["collected_docs"] for t in doc]
    p_cal_domain_actual: Counter[str] = p_cal_res["domain_tokens"]
    p_cal_rejected_overlap = int(p_cal_res["rejected_overlap_docs"])
    p_cal_rejected_repeat = int(p_cal_res["rejected_repetition_docs"])

    n_cal_win = min(cal_target_wins, len(p_cal_flat) // cal_seq_len)
    if n_cal_win < 1:
        raise RuntimeError(f"P_CAL produced 0 windows (collected {len(p_cal_flat)} tokens)")
    p_cal_tensor, p_cal_dropped_wins = pack_screened_windows(
        p_cal_flat,
        cal_seq_len,
        n_windows=n_cal_win,
        forbidden_13grams=all_forbidden_raw,
        max_overlap=max_overlap,
        seed=seed + 3,
    )
    p_cal_used_tokens = int(p_cal_tensor.size)
    save_safetensors_np({"input_ids": p_cal_tensor}, str(packs_dir / "P_CAL.safetensors"))

    # 5. Build P_DRAFT (post-QAD LocalSpark v4 / HSM+HSGD MTP-7 alignment; repetition & 13-gram screened).
    draft_target_wins = max(1, draft_total_tokens // draft_seq_len)
    draft_exact_tokens = draft_target_wins * draft_seq_len
    draft_oversupply = draft_exact_tokens + max(draft_seq_len * 2, int(draft_exact_tokens * 0.05))
    p_draft_flat: list[int] = []
    p_draft_accepted = 0
    p_draft_rej_overlap = 0
    p_draft_rej_repeat = 0
    for rec, pids, cids in _iter_batched_rollouts(records, split_rows["P_DRAFT"], batch_size=2048):
        if len(p_draft_flat) >= draft_oversupply:
            break
        if is_degenerate_repetition_loop(
            cids, is_truncated_think=rec.is_truncated_think, max_repeat_ratio=max_repeat_ratio
        ):
            p_draft_rej_repeat += 1
            continue
        if external_forbidden.size > 0:
            ok_ext, _ = screen_prompt_and_completion(
                pids, cids, external_forbidden, max_overlap=max_overlap
            )
            if not ok_ext:
                p_draft_rej_overlap += 1
                continue
        if pval_forbidden_effective.size > 0:
            ok_val, _ = screen_prompt_and_completion(
                pids, cids, pval_forbidden_effective, max_overlap=max_overlap
            )
            if not ok_val:
                p_draft_rej_overlap += 1
                continue
        seq = pids + cids
        dh = hashlib.blake2b(np.asarray(seq, dtype=np.int32).tobytes(), digest_size=12).digest()
        if dh in seen_doc_hashes:
            continue
        seen_doc_hashes.add(dh)
        p_draft_flat.extend(seq)
        p_draft_accepted += 1

    n_draft_win = min(draft_target_wins, len(p_draft_flat) // draft_seq_len)
    if n_draft_win < 1:
        raise RuntimeError(f"P_DRAFT produced 0 windows (collected {len(p_draft_flat)} tokens)")
    p_draft_tensor, p_draft_dropped_wins = pack_screened_windows(
        p_draft_flat,
        draft_seq_len,
        n_windows=n_draft_win,
        forbidden_13grams=all_forbidden_raw,
        max_overlap=max_overlap,
        seed=seed + 4,
    )
    save_safetensors_np({"input_ids": p_draft_tensor}, str(packs_dir / "P_DRAFT.safetensors"))

    # 6. Build P_QAD: 55% capped rollouts + 45% clean raw Equal-11 complement,
    #    exact 25% 8K-16K windows and 75% 2K-4K windows, repetition-filtered, multiplicity <= 1x!
    win_counts = compute_exact_window_counts(qad_total_tokens)
    exact_qad_tokens = sum(seq_len * n_w for seq_len, n_w in win_counts.items())
    long_tokens_target = sum(seq_len * n_w for seq_len, n_w in win_counts.items() if seq_len >= 8192)
    short_tokens_target = exact_qad_tokens - long_tokens_target

    rollout_target_tokens = int(round(exact_qad_tokens * QAD_ROLLOUT_SHARE))
    raw_target_total = exact_qad_tokens - rollout_target_tokens
    # Reserve +4% oversupply for packed-window boundary screening (uncapped rollout headroom only,
    # keeping swe <= 12% and tool_agentic <= 13% of exact_qad_tokens strictly enforced).
    qad_pack_headroom = max(4_096, int(exact_qad_tokens * 0.04))

    raw_domain_targets: dict[str, int] = {}
    raw_domains = list(QAD_RAW_COMPLEMENT_SHARES.keys())
    assigned_raw = 0
    for d in raw_domains[:-1]:
        t = int(round(exact_qad_tokens * QAD_RAW_COMPLEMENT_SHARES[d]))
        raw_domain_targets[d] = t
        assigned_raw += t
    raw_domain_targets[raw_domains[-1]] = raw_target_total - assigned_raw

    qad_roll_res = _collect_capped_rollout_pool(
        records,
        split_rows["P_QAD"],
        target_tokens=rollout_target_tokens + qad_pack_headroom,
        total_blend_tokens=exact_qad_tokens,
        external_forbidden=external_forbidden,
        pval_forbidden_effective=pval_forbidden_effective,
        max_overlap=max_overlap,
        max_repeat_ratio=max_repeat_ratio,
        domain_caps=DOMAIN_SHARE_CAPS,
        seed=seed + 5,
        split_into_long_short=True,
    )
    qad_long_docs: list[list[int]] = qad_roll_res["long_docs"]
    qad_short_docs: list[list[int]] = qad_roll_res["short_docs"]
    qad_rollout_dom_actual: Counter[str] = qad_roll_res["domain_tokens"]
    qad_rollout_collected = int(qad_roll_res["total_tokens"])
    qad_rollout_rejected_overlap = int(qad_roll_res["rejected_overlap_docs"])
    qad_rollout_rejected_repeat = int(qad_roll_res["rejected_repetition_docs"])

    if qad_rollout_collected < rollout_target_tokens:
        raise RuntimeError(
            f"P_QAD rollouts insufficient after 13-gram screening and domain caps: "
            f"got {qad_rollout_collected:,}, need {rollout_target_tokens:,} "
            f"(rej_eval={qad_roll_res['rejected_overlap_eval_docs']}, "
            f"rej_pval={qad_roll_res['rejected_overlap_pval_docs']}, "
            f"rej_repeat={qad_rollout_rejected_repeat}, "
            f"domains={dict(qad_rollout_dom_actual)})"
        )

    # Collect 45% clean raw Equal-11 complement using exact DS41-1214 tokenizer + 13-gram screen.
    tok = DS41TokenizerWrapper(tokenizer_dir)
    qad_raw_dom_actual: Counter[str] = Counter()
    qad_raw_rejected_overlap = 0

    for dom in raw_domains:
        dom_target = raw_domain_targets[dom]
        dom_got = 0
        for raw_text in iter_raw_domain_documents(
            dom, raw_local_dir=raw_local_dir, allow_streaming=allow_raw_streaming
        ):
            if dom_got >= dom_target:
                break
            ids = tok.encode(raw_text)
            if len(ids) < 16:
                continue
            ids.append(tok.eos_token_id)
            ok1, _hits, _tot, _frac = passes_13gram_screen(
                ids, all_forbidden_raw, max_overlap=max_overlap, subwindow_len=2048
            )
            if not ok1:
                qad_raw_rejected_overlap += 1
                continue
            take = min(len(ids), dom_target - dom_got)
            chunk = ids[:take]
            if len(chunk) < len(ids):
                ok2, _h2, _t2, _frac2 = passes_13gram_screen(
                    chunk, all_forbidden_raw, max_overlap=max_overlap, subwindow_len=2048
                )
                if not ok2:
                    qad_raw_rejected_overlap += 1
                    continue
            if dom == "long_context" or len(chunk) >= 6144:
                qad_long_docs.append(chunk)
            else:
                qad_short_docs.append(chunk)
            dom_got += len(chunk)
            qad_raw_dom_actual[dom] += len(chunk)
        if dom_got < dom_target:
            raise RuntimeError(
                f"Raw Equal-11 complement domain '{dom}' exhausted after 13-gram screening: "
                f"got {dom_got:,}, need {dom_target:,}"
            )

    rng = np.random.default_rng(seed + 99)
    rng.shuffle(qad_long_docs)
    rng.shuffle(qad_short_docs)

    long_flat: list[int] = [t for doc in qad_long_docs for t in doc]
    short_flat: list[int] = [t for doc in qad_short_docs for t in doc]

    # Distribute headroom across long and short buckets proportionally (25% / 75%) so both buckets
    # can drop any rare boundary-accumulated window and still pack exact window totals.
    avail_total = len(long_flat) + len(short_flat)
    extra_avail = max(0, avail_total - exact_qad_tokens)
    long_extra = int(round(extra_avail * QAD_LONG_WINDOW_SHARE))
    short_extra = extra_avail - long_extra
    long_buf_target = long_tokens_target + long_extra
    short_buf_target = short_tokens_target + short_extra

    if len(long_flat) > long_buf_target:
        overflow = long_flat[long_buf_target:]
        long_flat = long_flat[:long_buf_target]
        short_flat.extend(overflow)
    elif len(long_flat) < long_buf_target:
        deficit = long_buf_target - len(long_flat)
        long_flat.extend(short_flat[:deficit])
        short_flat = short_flat[deficit:]

    if len(long_flat) < long_tokens_target or len(short_flat) < short_tokens_target:
        raise RuntimeError(
            f"Internal QAD bucket size shortfall: long={len(long_flat)} vs {long_tokens_target}, "
            f"short={len(short_flat)} vs {short_tokens_target}"
        )

    qad_pack_files: dict[str, dict[str, Any]] = {}
    qad_dropped_windows_total = 0
    long_lens = sorted(sl for sl in win_counts if sl >= 8192)
    short_lens = sorted(sl for sl in win_counts if sl < 8192)

    long_offset = 0
    for idx_len, seq_len in enumerate(long_lens):
        n_w = win_counts[seq_len]
        is_last = idx_len == len(long_lens) - 1
        rem_required = sum(win_counts[sl] * sl for sl in long_lens[idx_len + 1 :])
        max_avail = len(long_flat) - long_offset - rem_required
        extra_budget = max(0, max_avail - n_w * seq_len)
        span = (
            len(long_flat) - long_offset
            if is_last
            else n_w * seq_len + min(extra_budget, seq_len * max(1, int(math.ceil(n_w * 0.04))))
        )
        buf = long_flat[long_offset : long_offset + span]
        long_offset += span
        tensor, dropped_w = pack_screened_windows(
            buf,
            seq_len,
            n_windows=n_w,
            forbidden_13grams=all_forbidden_raw,
            max_overlap=max_overlap,
            seed=seed + 200 + idx_len,
        )
        qad_dropped_windows_total += dropped_w
        fname = f"P_QAD_{seq_len}.safetensors"
        fpath = packs_dir / fname
        save_safetensors_np({"input_ids": tensor}, str(fpath))
        qad_pack_files[fname] = {
            "path": str(fpath),
            "bucket": "long_8k_16k",
            "seq_len": seq_len,
            "num_windows": n_w,
            "tokens": int(tensor.size),
            "dropped_boundary_windows": dropped_w,
            "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
        }

    short_offset = 0
    for idx_len, seq_len in enumerate(short_lens):
        n_w = win_counts[seq_len]
        is_last = idx_len == len(short_lens) - 1
        rem_required = sum(win_counts[sl] * sl for sl in short_lens[idx_len + 1 :])
        max_avail = len(short_flat) - short_offset - rem_required
        extra_budget = max(0, max_avail - n_w * seq_len)
        span = (
            len(short_flat) - short_offset
            if is_last
            else n_w * seq_len + min(extra_budget, seq_len * max(1, int(math.ceil(n_w * 0.04))))
        )
        buf = short_flat[short_offset : short_offset + span]
        short_offset += span
        tensor, dropped_w = pack_screened_windows(
            buf,
            seq_len,
            n_windows=n_w,
            forbidden_13grams=all_forbidden_raw,
            max_overlap=max_overlap,
            seed=seed + 300 + idx_len,
        )
        qad_dropped_windows_total += dropped_w
        fname = f"P_QAD_{seq_len}.safetensors"
        fpath = packs_dir / fname
        save_safetensors_np({"input_ids": tensor}, str(fpath))
        qad_pack_files[fname] = {
            "path": str(fpath),
            "bucket": "short_2k_4k",
            "seq_len": seq_len,
            "num_windows": n_w,
            "tokens": int(tensor.size),
            "dropped_boundary_windows": dropped_w,
            "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
        }

    # Normalize rollout domain ledger to exact `rollout_target_tokens` (since uncapped headroom
    # tokens beyond `rollout_target_tokens` are only for dropped boundary windows).
    qad_rollout_reported_tokens = min(qad_rollout_collected, rollout_target_tokens)
    qad_combined_domains: Counter[str] = Counter()
    for d, v in qad_rollout_dom_actual.items():
        qad_combined_domains[d] += v
    for d, v in qad_raw_dom_actual.items():
        qad_combined_domains[d] += v

    p_cal_actual_total = sum(p_cal_domain_actual.values())
    qad_combined_denom = max(exact_qad_tokens, sum(qad_combined_domains.values()))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "rollouts_dir": str(rollouts_dir),
        "tokenizer_source": tok.source,
        "seed": seed,
        "max_13gram_overlap": max_overlap,
        "max_completion_repeat_ratio": max_repeat_ratio,
        "max_upsample_multiplicity": 1,
        "upsample_multiplicity_cap": DEFAULT_MAX_UPSAMPLE_MULTIPLICITY,
        "sealed_test_fraction": sealed_test_fraction,
        "exclude_share_alike": exclude_share_alike,
        "share_alike_flagged": license_audit["share_alike_rows_retained"] > 0,
        "license_audit": license_audit,
        "cap_enforcement_basis": "token_share",
        "elapsed_sec": round(time.time() - t0, 3),
        "clustering": {
            "total_rows": len(records),
            **cluster_audit,
        },
        "boilerplate_13grams": {
            "path": str(packs_dir / "boilerplate_13grams.npy"),
            **boilerplate_audit,
        },
        "split_assignments_dir": str(splits_meta_dir),
        "packs_dir": str(packs_dir),
        "splits": {
            "P_VAL": {
                "path": str(packs_dir / "P_VAL.safetensors"),
                "13gram_index_path": str(packs_dir / "P_VAL_13grams.npy"),
                "seq_len": val_seq_len,
                "num_windows": n_val_win,
                "tokens": int(p_val_tensor.size),
                "rejected_overlap_docs": p_val_rej_overlap,
            },
            "P_CAL": {
                "path": str(packs_dir / "P_CAL.safetensors"),
                "seq_len": cal_seq_len,
                "num_windows": n_cal_win,
                "tokens": p_cal_used_tokens,
                "dropped_boundary_windows": p_cal_dropped_wins,
                "rejected_overlap_docs": p_cal_rejected_overlap,
                "rejected_repetition_docs": p_cal_rejected_repeat,
                "w2_guard_folds": {
                    "train_85_clusters": len(
                        {
                            records[i].cluster_id
                            for i in split_rows["P_CAL"]
                            if records[i].cal_w2_fold == "train_85"
                        }
                    ),
                    "guard_15_clusters": len(
                        {
                            records[i].cluster_id
                            for i in split_rows["P_CAL"]
                            if records[i].cal_w2_fold == "guard_15"
                        }
                    ),
                },
                "domain_tokens": dict(sorted(p_cal_domain_actual.items())),
                "domain_shares": {
                    d: v / p_cal_actual_total for d, v in sorted(p_cal_domain_actual.items())
                },
                "swe_share": p_cal_domain_actual.get("swe", 0) / p_cal_actual_total,
                "tool_agentic_share": (
                    p_cal_domain_actual.get("tool_agentic", 0) / p_cal_actual_total
                ),
            },
            "P_DRAFT": {
                "path": str(packs_dir / "P_DRAFT.safetensors"),
                "seq_len": draft_seq_len,
                "num_windows": n_draft_win,
                "tokens": int(p_draft_tensor.size),
                "dropped_boundary_windows": p_draft_dropped_wins,
                "accepted_docs": p_draft_accepted,
                "rejected_overlap_docs": p_draft_rej_overlap,
                "rejected_repetition_docs": p_draft_rej_repeat,
            },
            "P_QAD": {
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
                "rollout_rejected_overlap_docs": qad_rollout_rejected_overlap,
                "rollout_rejected_overlap_eval_docs": int(qad_roll_res["rejected_overlap_eval_docs"]),
                "rollout_rejected_overlap_pval_docs": int(qad_roll_res["rejected_overlap_pval_docs"]),
                "rollout_rejected_repetition_docs": qad_rollout_rejected_repeat,
                "raw_rejected_overlap_docs": qad_raw_rejected_overlap,
                "rollout_domain_tokens": dict(sorted(qad_rollout_dom_actual.items())),
                "raw_complement_domain_tokens": dict(sorted(qad_raw_dom_actual.items())),
                "raw_complement_domain_shares": {
                    d: v / exact_qad_tokens for d, v in sorted(qad_raw_dom_actual.items())
                },
                "combined_domain_tokens": dict(sorted(qad_combined_domains.items())),
                "swe_share": qad_combined_domains.get("swe", 0) / qad_combined_denom,
                "tool_agentic_share": qad_combined_domains.get("tool_agentic", 0) / qad_combined_denom,
                "pack_files": qad_pack_files,
            },
        },
    }
    manifest_path = out_dir / "splits_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Union-Find deduplicated disjoint splits and 55/45 Equal-11 QAD packs."
    )
    parser.add_argument("--rollouts-dir", type=Path, default=None, help="Parquet shard directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("./out_disjoint_splits"))
    parser.add_argument(
        "--eval-screen-path",
        action="append",
        default=[],
        help="Path to sealed Equal-11 / OOD-15 / 32K eval dir or .npy/.safetensors index.",
    )
    parser.add_argument(
        "--raw-local-dir",
        type=Path,
        default=None,
        help="Local directory with <domain>/*.{jsonl,parquet,txt} for offline raw Equal-11 complement.",
    )
    parser.add_argument("--tokenizer-dir", type=str, default=None)
    parser.add_argument("--no-streaming", action="store_true", help="Disable HF streaming for raw domains.")
    parser.add_argument("--qad-total-tokens", type=int, default=65_536_000)
    parser.add_argument("--cal-total-tokens", type=int, default=1_048_576)
    parser.add_argument("--val-total-tokens", type=int, default=524_288)
    parser.add_argument("--draft-total-tokens", type=int, default=4_194_304)
    parser.add_argument("--max-overlap", type=float, default=DEFAULT_MAX_13GRAM_OVERLAP)
    parser.add_argument("--max-repeat-ratio", type=float, default=DEFAULT_MAX_COMPLETION_REPEAT_RATIO)
    parser.add_argument("--max-key-df", type=int, default=DEFAULT_MAX_UNION_KEY_DF)
    parser.add_argument("--max-cluster-fraction", type=float, default=DEFAULT_MAX_CLUSTER_FRACTION)
    parser.add_argument("--sealed-test-fraction", type=float, default=0.0)
    parser.add_argument("--exclude-share-alike", action="store_true")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument(
        "--dry-run-audit",
        action="store_true",
        help="Run real Union-Find clustering and split audit only (no packing or downloads).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rollouts_dir = resolve_rollouts_dir(args.rollouts_dir)
    if args.dry_run_audit:
        report = run_dry_run_audit(
            rollouts_dir,
            seed=args.seed,
            exclude_share_alike=args.exclude_share_alike,
            sealed_test_fraction=args.sealed_test_fraction,
            max_key_df=args.max_key_df,
            max_cluster_fraction=args.max_cluster_fraction,
        )
        print(json.dumps(report, indent=2))
        return 0

    manifest = build_disjoint_splits_pipeline(
        rollouts_dir=rollouts_dir,
        out_dir=args.out_dir,
        eval_screen_paths=args.eval_screen_path,
        raw_local_dir=args.raw_local_dir,
        tokenizer_dir=args.tokenizer_dir,
        allow_raw_streaming=not args.no_streaming,
        qad_total_tokens=args.qad_total_tokens,
        cal_total_tokens=args.cal_total_tokens,
        val_total_tokens=args.val_total_tokens,
        draft_total_tokens=args.draft_total_tokens,
        max_overlap=args.max_overlap,
        max_repeat_ratio=args.max_repeat_ratio,
        max_key_df=args.max_key_df,
        max_cluster_fraction=args.max_cluster_fraction,
        sealed_test_fraction=args.sealed_test_fraction,
        exclude_share_alike=args.exclude_share_alike,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
