#!/usr/bin/env python3
"""Build and seal strictly disjoint Equal-11 (2K & 8K), OOD-15, and 32K DSA recall/needle packs.

Enforces strictly equal weighting (`1/11` per domain, identical window count and token count
per domain) across all 11 canonical domains:
    agentic, chat, code, legal, long_context, math, multilingual,
    pretraining, safety, science, swe.

Outputs sealed `.safetensors` window tensors tokenized with the exact
`deepseek-ai/DeepSeek-V4.1-Flash-1214` tokenizer (`vocab_size = 129280`), sorted `uint64`
13-gram hash indices for downstream training decontamination, and SHA-256 manifest seals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from safetensors.numpy import save_file as save_safetensors_np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.build_disjoint_splits import (
    DS41_EOS_ID,
    DS41_VOCAB_SIZE,
    DS41TokenizerWrapper,
    _iter_local_raw_texts,
    extract_hf_row_text,
    hash_13grams,
    max_allowed_13gram_hits,
    merge_13gram_arrays,
    passes_13gram_screen,
)

EVAL_SCHEMA_VERSION = "trellismx.v2.equal11-eval-seal.v1"

# Canonical Equal-11 evaluation domains (strictly equal weight 1/11 each).
EQUAL11_DOMAINS: tuple[str, ...] = (
    "agentic",
    "chat",
    "code",
    "legal",
    "long_context",
    "math",
    "multilingual",
    "pretraining",
    "safety",
    "science",
    "swe",
)

# Canonical OOD-15 out-of-domain raw text evaluation domains (strictly equal weight 1/15 each).
OOD15_DOMAINS: tuple[str, ...] = (
    "agriculture_ecology",
    "astronomy_astrophysics",
    "biomedical_clinical",
    "classical_literature",
    "earth_climate_science",
    "economics_policy",
    "electrical_engineering",
    "financial_filings",
    "historical_archives",
    "linguistics_grammar",
    "materials_chemistry",
    "mechanical_aerospace",
    "music_art_theory",
    "patents_ip",
    "philosophy_ethics",
)

DEFAULT_NEEDLE_DEPTHS: tuple[float, ...] = (
    0.05,
    0.15,
    0.25,
    0.35,
    0.50,
    0.65,
    0.75,
    0.85,
    0.92,
    0.97,
)

# Live-verified public, unauthenticated, script-free Parquet HF streaming sources for Equal-11.
EQUAL11_PUBLIC_SOURCES: dict[str, tuple[dict[str, Any], ...]] = {
    "agentic": (
        {"repo_id": "HuggingFaceTB/smoltalk", "name": "apigen-80k", "split": "test", "text_field": "messages"},
        {"repo_id": "NousResearch/hermes-function-calling-v1", "name": "func_calling", "split": "train", "text_field": ("tools", "conversations")},
        {"repo_id": "glaiveai/glaive-function-calling-v2", "name": None, "split": "train", "text_field": ("system", "chat")},
    ),
    "chat": (
        {"repo_id": "HuggingFaceH4/ultrachat_200k", "name": None, "split": "test_sft", "text_field": "messages"},
        {"repo_id": "HuggingFaceH4/no_robots", "name": None, "split": "test", "text_field": "messages"},
        {"repo_id": "HuggingFaceTB/smoltalk", "name": "everyday-conversations", "split": "test", "text_field": "messages"},
    ),
    "code": (
        {"repo_id": "common-pile/python_enhancement_proposals", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "m-a-p/CodeFeedback-Filtered-Instruction", "name": None, "split": "train", "text_field": ("query", "answer")},
        {"repo_id": "codeparrot/codeparrot-clean", "name": None, "split": "train", "text_field": "content"},
    ),
    "legal": (
        {"repo_id": "FiscalNote/billsum", "name": None, "split": "test", "text_field": "text"},
        {"repo_id": "coastalcph/lex_glue", "name": "ecthr_a", "split": "test", "text_field": "text"},
        {"repo_id": "jonathanli/law-stack-exchange", "name": None, "split": "test", "text_field": ("title", "body")},
    ),
    "long_context": (
        {"repo_id": "emozilla/pg19", "name": None, "split": "validation", "text_field": "text"},
        {"repo_id": "ccdv/govreport-summarization", "name": "document", "split": "test", "text_field": "report"},
        {"repo_id": "emozilla/pg19", "name": None, "split": "test", "text_field": "text"},
        {"repo_id": "common-pile/project_gutenberg", "name": None, "split": "train", "text_field": "text"},
    ),
    "math": (
        {"repo_id": "EleutherAI/hendrycks_math", "name": "algebra", "split": "test", "text_field": ("problem", "solution")},
        {"repo_id": "EleutherAI/hendrycks_math", "name": "number_theory", "split": "test", "text_field": ("problem", "solution")},
        {"repo_id": "HuggingFaceTB/finemath", "name": "finemath-4plus", "split": "train", "text_field": "text"},
    ),
    "multilingual": (
        {"repo_id": "HuggingFaceFW/fineweb-2", "name": "cmn_Hani", "split": "test", "text_field": "text"},
        {"repo_id": "HuggingFaceFW/fineweb-2", "name": "spa_Latn", "split": "test", "text_field": "text"},
        {"repo_id": "wikimedia/wikipedia", "name": "20231101.ja", "split": "train", "text_field": "text"},
    ),
    "pretraining": (
        {"repo_id": "HuggingFaceFW/finepdfs", "name": "eng_Latn", "split": "test", "text_field": "text"},
        {"repo_id": "common-pile/news", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "split": "train", "text_field": "text"},
    ),
    "safety": (
        {"repo_id": "PKU-Alignment/PKU-SafeRLHF", "name": "default", "split": "test", "text_field": ("prompt", "response_0")},
        {"repo_id": "nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "name": None, "split": "test", "text_field": ("prompt", "response")},
        {"repo_id": "nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "name": None, "split": "validation", "text_field": ("prompt", "response")},
    ),
    "science": (
        {"repo_id": "ccdv/arxiv-summarization", "name": "section", "split": "test", "text_field": "article"},
        {"repo_id": "ccdv/pubmed-summarization", "name": "section", "split": "test", "text_field": "article"},
        {"repo_id": "allenai/sciq", "name": None, "split": "test", "text_field": ("question", "support")},
    ),
    "swe": (
        {"repo_id": "princeton-nlp/SWE-bench_Verified", "name": None, "split": "test", "text_field": ("problem_statement", "patch")},
        {"repo_id": "princeton-nlp/SWE-bench_Lite", "name": None, "split": "test", "text_field": ("problem_statement", "patch")},
        {"repo_id": "nvidia/Open-SWE-Traces", "name": "v2.0", "split": "openhands", "text_field": "messages"},
    ),
}

# Live-verified public, unauthenticated, script-free Parquet HF streaming sources for all 15 OOD-15 domains.
OOD15_PUBLIC_SOURCES: dict[str, tuple[dict[str, Any], ...]] = {
    "agriculture_ecology": (
        {"repo_id": "common-pile/biodiversity_heritage_library", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/foodista", "name": None, "split": "train", "text_field": "text"},
    ),
    "astronomy_astrophysics": (
        {"repo_id": "common-pile/arxiv_abstracts", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/arxiv_papers", "name": None, "split": "train", "text_field": "text"},
    ),
    "biomedical_clinical": (
        {"repo_id": "common-pile/pubmed", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "ccdv/pubmed-summarization", "name": "document", "split": "validation", "text_field": "article"},
    ),
    "classical_literature": (
        {"repo_id": "manu/project_gutenberg", "name": None, "split": "en", "text_field": "text"},
        {"repo_id": "common-pile/project_gutenberg", "name": None, "split": "train", "text_field": "text"},
    ),
    "earth_climate_science": (
        {"repo_id": "common-pile/usgpo", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/libretexts", "name": None, "split": "train", "text_field": "text"},
    ),
    "economics_policy": (
        {"repo_id": "common-pile/uk_hansard", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/regulations", "name": None, "split": "train", "text_field": "text"},
    ),
    "electrical_engineering": (
        {"repo_id": "common-pile/pressbooks", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/oercommons", "name": None, "split": "train", "text_field": "text"},
    ),
    "financial_filings": (
        {"repo_id": "virattt/financial-qa-10K", "name": None, "split": "train", "text_field": ("context", "question", "answer")},
        {"repo_id": "sujet-ai/Sujet-Finance-Instruct-177k", "name": None, "split": "train", "text_field": ("inputs", "answer")},
    ),
    "historical_archives": (
        {"repo_id": "common-pile/library_of_congress", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/public_domain_review", "name": None, "split": "train", "text_field": "text"},
    ),
    "linguistics_grammar": (
        {"repo_id": "common-pile/wikimedia", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/stackexchange", "name": None, "split": "train", "text_field": "text"},
    ),
    "materials_chemistry": (
        {"repo_id": "common-pile/doab", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "allenai/openbookqa", "name": "main", "split": "test", "text_field": "question_stem"},
    ),
    "mechanical_aerospace": (
        {"repo_id": "HuggingFaceTB/cosmopedia", "name": "openstax", "split": "train", "text_field": "text"},
        {"repo_id": "HuggingFaceTB/cosmopedia", "name": "stanford", "split": "train", "text_field": "text"},
    ),
    "music_art_theory": (
        {"repo_id": "common-pile/public_domain_review", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "common-pile/youtube", "name": None, "split": "train", "text_field": "text"},
    ),
    "patents_ip": (
        {"repo_id": "common-pile/uspto", "name": None, "split": "train", "text_field": "text"},
        {"repo_id": "ccdv/patent-classification", "name": "patent", "split": "test", "text_field": "text"},
    ),
    "philosophy_ethics": (
        {"repo_id": "sayhan/strix-philosophy-qa", "name": None, "split": "train", "text_field": ("question", "answer")},
        {"repo_id": "stanfordnlp/SHP", "name": None, "split": "test", "text_field": ("history", "human_ref_A")},
    ),
}


def equal11_aggregate(per_domain_scores: Mapping[str, float]) -> float:
    """Compute exact equal-weight (`1/11` per domain) aggregate over all 11 canonical domains.

    Fails closed if any canonical domain is missing, extra, or non-finite.
    """
    keys = set(per_domain_scores.keys())
    expected = set(EQUAL11_DOMAINS)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise ValueError(
            f"Equal-11 aggregation requires exact 11 canonical domains; "
            f"missing={missing}, extra={extra}"
        )
    vals: list[float] = []
    for d in EQUAL11_DOMAINS:
        v = float(per_domain_scores[d])
        if not np.isfinite(v):
            raise ValueError(f"Non-finite score for domain '{d}': {v}")
        vals.append(v)
    return float(sum(vals) / len(EQUAL11_DOMAINS))


def equal11_aggregate_from_windows(
    per_domain_window_scores: Mapping[str, Sequence[float]],
    *,
    require_bootstrap_min: bool = True,
) -> dict[str, Any]:
    """Compute Equal-11 strictly as `(1/11) * sum_d mean_w(score_{d,w})` over all 11 domains.

    Fails closed if any canonical domain is missing, extra, non-finite, or has `< 2` windows
    when `require_bootstrap_min=True` (preventing degenerate per-domain paired bootstrap CIs).
    """
    keys = set(per_domain_window_scores.keys())
    expected = set(EQUAL11_DOMAINS)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise ValueError(
            f"Equal-11 aggregation requires exact 11 canonical domains; "
            f"missing={missing}, extra={extra}"
        )
    domain_means: dict[str, float] = {}
    domain_counts: dict[str, int] = {}
    for d in EQUAL11_DOMAINS:
        arr = np.asarray(per_domain_window_scores[d], dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"Domain '{d}' must be a non-empty 1D sequence of window scores")
        if require_bootstrap_min and arr.size < 2:
            raise ValueError(
                f"Domain '{d}' has {arr.size} window(s); require >= 2 per domain "
                f"(>= 22 total) for non-degenerate paired bootstrap CIs"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite window score in domain '{d}'")
        domain_means[d] = float(arr.mean())
        domain_counts[d] = int(arr.size)
    return {
        "equal11_mean": equal11_aggregate(domain_means),
        "domain_weight": 1.0 / len(EQUAL11_DOMAINS),
        "domain_means": domain_means,
        "domain_window_counts": domain_counts,
        "total_windows": int(sum(domain_counts.values())),
    }


def equal_domain_paired_bootstrap_ci(
    per_domain_a: Mapping[str, Sequence[float]],
    per_domain_b: Mapping[str, Sequence[float]],
    *,
    domains: Sequence[str] = EQUAL11_DOMAINS,
    resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Stratified paired bootstrap CI preserving exact `1/len(domains)` equal domain weight.

    Resamples paired window indices within each domain independently and computes the equal-weight
    mean of domain-level paired differences `(a - b)` on every bootstrap replicate.
    """
    expected = tuple(domains)
    if set(per_domain_a.keys()) != set(expected) or set(per_domain_b.keys()) != set(expected):
        raise ValueError("Paired bootstrap inputs must cover the exact required domain set.")

    rng = np.random.default_rng(seed)
    diffs_by_dom: dict[str, np.ndarray] = {}
    domain_means: dict[str, float] = {}
    for d in expected:
        a = np.asarray(per_domain_a[d], dtype=np.float64)
        b = np.asarray(per_domain_b[d], dtype=np.float64)
        if a.shape != b.shape or a.ndim != 1 or a.size < 2:
            raise ValueError(
                f"Domain '{d}' requires >= 2 paired observations with matching 1D shapes; "
                f"got {a.shape} vs {b.shape}"
            )
        diff = a - b
        diffs_by_dom[d] = diff
        domain_means[d] = float(diff.mean())

    boot_agg = np.zeros(resamples, dtype=np.float64)
    per_domain_ci: dict[str, tuple[float, float]] = {}
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    for d in expected:
        diff = diffs_by_dom[d]
        idx = rng.integers(0, diff.size, size=(resamples, diff.size))
        dom_boots = diff[idx].mean(axis=1)
        boot_agg += dom_boots
        per_domain_ci[d] = (
            float(np.percentile(dom_boots, lo_q)),
            float(np.percentile(dom_boots, hi_q)),
        )

    boot_agg /= float(len(expected))
    obs_agg = float(sum(domain_means.values()) / len(expected))
    return {
        "observed_equal_weight_diff": obs_agg,
        "ci_low": float(np.percentile(boot_agg, lo_q)),
        "ci_high": float(np.percentile(boot_agg, hi_q)),
        "resamples": resamples,
        "alpha": alpha,
        "per_domain_mean_diff": domain_means,
        "per_domain_ci": per_domain_ci,
    }


def _extract_row_text(row: Mapping[str, Any], text_field: str | Sequence[str]) -> str:
    return extract_hf_row_text(row, text_field)


def _iter_domain_eval_texts(
    domain: str,
    *,
    local_dir: Path | None,
    public_sources: Mapping[str, tuple[dict[str, Any], ...]],
    allow_streaming: bool,
) -> Iterator[str]:
    yielded = 0
    if local_dir is not None:
        dom_dir = local_dir / domain
        if dom_dir.is_dir():
            for txt in _iter_local_raw_texts(dom_dir):
                yielded += 1
                yield txt
            if yielded > 0:
                return
    if not allow_streaming:
        raise RuntimeError(
            f"No local evaluation corpus for domain '{domain}' under {local_dir} "
            f"and streaming is disabled."
        )
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            f"Streaming domain '{domain}' requires `datasets`, which is not installed."
        ) from exc

    errors: list[str] = []
    for src in public_sources.get(domain, ()):
        try:
            ds = load_dataset(
                src["repo_id"],
                name=src["name"],
                split=src["split"],
                streaming=True,
            )
            field = src["text_field"]
            for row in ds:
                txt = _extract_row_text(row, field)
                if len(txt) >= 32:
                    yielded += 1
                    yield txt
        except Exception as exc:
            errors.append(f"{src['repo_id']}({src['name']}/{src['split']}): {exc}")
    if yielded == 0:
        raise RuntimeError(
            f"Could not obtain evaluation texts for domain '{domain}': {'; '.join(errors)}"
        )


def _collect_disjoint_windows_for_domain(
    text_iter: Iterator[str],
    tok: DS41TokenizerWrapper,
    *,
    seq_len: int,
    n_windows: int,
    forbidden_13grams: np.ndarray,
    max_overlap: float,
    seen_doc_hashes: set[bytes],
    domain_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize and pack exact `n_windows x seq_len` clean windows for one domain.

    Screens every document and every finalized window against `forbidden_13grams` (`<= max_overlap`).
    Returns `(windows_int32[n_windows, seq_len], new_13grams_uint64)`.
    """
    needed = n_windows * seq_len
    buf: list[int] = []
    windows: list[np.ndarray] = []
    new_grams: list[np.ndarray] = []

    for txt in text_iter:
        if len(windows) >= n_windows:
            break
        dh = hashlib.blake2b(txt.encode("utf-8"), digest_size=12).digest()
        if dh in seen_doc_hashes:
            continue
        ids = tok.encode(txt)
        if len(ids) < 16:
            continue
        ids.append(tok.eos_token_id)
        ok_doc, _h, _t, _frac = passes_13gram_screen(ids, forbidden_13grams, max_overlap=max_overlap)
        if not ok_doc:
            continue
        seen_doc_hashes.add(dh)
        buf.extend(ids)
        while len(buf) >= seq_len and len(windows) < n_windows:
            win = np.asarray(buf[:seq_len], dtype=np.int32)
            buf = buf[seq_len:]
            ok_win, _wh, _wt, _wfrac = passes_13gram_screen(
                win, forbidden_13grams, max_overlap=max_overlap
            )
            if not ok_win:
                continue
            if int(win.min()) < 0 or int(win.max()) >= DS41_VOCAB_SIZE:
                raise ValueError(f"Token ID out of DS41 vocab bounds [0, {DS41_VOCAB_SIZE})")
            windows.append(win)
            new_grams.append(hash_13grams(win))

    if len(windows) < n_windows:
        raise RuntimeError(
            f"Domain '{domain_name}' produced only {len(windows)}/{n_windows} clean windows "
            f"(seq_len={seq_len}, needed={needed:,} tokens)."
        )
    stacked = np.ascontiguousarray(np.stack(windows, axis=0), dtype=np.int32)
    return stacked, merge_13gram_arrays(new_grams)


def build_equal11_suite(
    *,
    out_dir: Path,
    tok: DS41TokenizerWrapper,
    local_sources_dir: Path | None,
    allow_streaming: bool,
    windows_per_domain_2k: int = 8,
    windows_per_domain_8k: int = 4,
    windows_per_domain_16k: int = 0,
    windows_per_domain_32k: int = 0,
    max_overlap: float = 0.01,
    prior_forbidden_13grams: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build and seal Equal-11 `2K`, `8K`, and optional `16K`/`32K` evaluation suites.

    Every enabled length enforces `>= 2` windows per domain (`>= 22` windows total) so
    per-domain paired bootstrap 95% CIs are never degenerate, with strictly equal window
    and token counts across all 11 canonical domains.
    """
    if windows_per_domain_2k < 2 or windows_per_domain_8k < 2:
        raise ValueError(
            "Both windows_per_domain_2k and windows_per_domain_8k must be >= 2 "
            "(>= 22 total windows per length) for non-degenerate paired bootstrap CIs."
        )
    if windows_per_domain_16k != 0 and windows_per_domain_16k < 2:
        raise ValueError("windows_per_domain_16k must be 0 (disabled) or >= 2 (>= 22 total).")
    if windows_per_domain_32k != 0 and windows_per_domain_32k < 2:
        raise ValueError("windows_per_domain_32k must be 0 (disabled) or >= 2 (>= 22 total).")

    e11_dir = out_dir / "equal11"
    e11_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[bytes] = set()
    running_forbidden = (
        prior_forbidden_13grams.copy()
        if prior_forbidden_13grams is not None
        else np.empty(0, dtype=np.uint64)
    )
    all_e11_grams: list[np.ndarray] = []

    length_plan: list[tuple[str, int, int]] = [
        ("equal11_2k", 2048, windows_per_domain_2k),
        ("equal11_8k", 8192, windows_per_domain_8k),
    ]
    if windows_per_domain_16k >= 2:
        length_plan.append(("equal11_16k", 16384, windows_per_domain_16k))
    if windows_per_domain_32k >= 2:
        length_plan.append(("equal11_32k", 32768, windows_per_domain_32k))

    suites_meta: dict[str, dict[str, Any]] = {}
    for label, seq_len, n_per_dom in length_plan:
        domain_files: dict[str, dict[str, Any]] = {}
        all_windows: list[np.ndarray] = []
        window_domains: list[str] = []
        for dom in EQUAL11_DOMAINS:
            text_iter = _iter_domain_eval_texts(
                dom,
                local_dir=local_sources_dir,
                public_sources=EQUAL11_PUBLIC_SOURCES,
                allow_streaming=allow_streaming,
            )
            arr, grams = _collect_disjoint_windows_for_domain(
                text_iter,
                tok,
                seq_len=seq_len,
                n_windows=n_per_dom,
                forbidden_13grams=running_forbidden,
                max_overlap=max_overlap,
                seen_doc_hashes=seen_hashes,
                domain_name=f"{label}:{dom}",
            )
            running_forbidden = merge_13gram_arrays([running_forbidden, grams])
            all_e11_grams.append(grams)
            dom_path = e11_dir / f"{label}_{dom}.safetensors"
            save_safetensors_np({"input_ids": arr}, str(dom_path))
            domain_files[dom] = {
                "path": str(dom_path),
                "domain": dom,
                "weight": 1.0 / len(EQUAL11_DOMAINS),
                "seq_len": seq_len,
                "num_windows": int(arr.shape[0]),
                "tokens": int(arr.size),
                "sha256": hashlib.sha256(dom_path.read_bytes()).hexdigest(),
            }
            all_windows.append(arr)
            window_domains.extend([dom] * int(arr.shape[0]))

        combined = np.ascontiguousarray(np.concatenate(all_windows, axis=0), dtype=np.int32)
        comb_path = e11_dir / f"{label}_all.safetensors"
        save_safetensors_np({"input_ids": combined}, str(comb_path))
        suites_meta[label] = {
            "combined_path": str(comb_path),
            "combined_sha256": hashlib.sha256(comb_path.read_bytes()).hexdigest(),
            "seq_len": seq_len,
            "max_allowed_13gram_hits": max_allowed_13gram_hits(seq_len - 12, max_overlap),
            "num_domains": len(EQUAL11_DOMAINS),
            "domain_weight": 1.0 / len(EQUAL11_DOMAINS),
            "windows_per_domain": n_per_dom,
            "tokens_per_domain": n_per_dom * seq_len,
            "total_windows": int(combined.shape[0]),
            "total_tokens": int(combined.size),
            "window_domains": window_domains,
            "domains": domain_files,
        }

    e11_grams_merged = merge_13gram_arrays(all_e11_grams)
    np.save(str(e11_dir / "equal11_13grams.npy"), e11_grams_merged)
    meta = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "equal_domain_weight": 1.0 / len(EQUAL11_DOMAINS),
        "domains_canonical": list(EQUAL11_DOMAINS),
        "13gram_index_path": str(e11_dir / "equal11_13grams.npy"),
        "unique_13grams": int(e11_grams_merged.size),
        "suites": suites_meta,
    }
    (e11_dir / "equal11_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta, e11_grams_merged


def build_ood15_suite(
    *,
    out_dir: Path,
    tok: DS41TokenizerWrapper,
    local_ood_dir: Path | None,
    allow_streaming: bool,
    windows_per_domain: int = 2,
    seq_len: int = 2048,
    max_overlap: float = 0.01,
    forbidden_13grams: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build and seal strictly disjoint OOD-15 raw text evaluation windows."""
    if windows_per_domain < 2:
        raise ValueError("OOD-15 windows_per_domain must be >= 2.")
    ood_dir = out_dir / "ood15"
    ood_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[bytes] = set()
    running_forbidden = forbidden_13grams.copy()
    ood_grams_list: list[np.ndarray] = []
    domain_files: dict[str, dict[str, Any]] = {}
    all_windows: list[np.ndarray] = []
    window_domains: list[str] = []

    for dom in OOD15_DOMAINS:
        text_iter = _iter_domain_eval_texts(
            dom,
            local_dir=local_ood_dir,
            public_sources=OOD15_PUBLIC_SOURCES,
            allow_streaming=allow_streaming,
        )
        arr, grams = _collect_disjoint_windows_for_domain(
            text_iter,
            tok,
            seq_len=seq_len,
            n_windows=windows_per_domain,
            forbidden_13grams=running_forbidden,
            max_overlap=max_overlap,
            seen_doc_hashes=seen_hashes,
            domain_name=f"ood15:{dom}",
        )
        running_forbidden = merge_13gram_arrays([running_forbidden, grams])
        ood_grams_list.append(grams)
        dom_path = ood_dir / f"ood15_{dom}.safetensors"
        save_safetensors_np({"input_ids": arr}, str(dom_path))
        domain_files[dom] = {
            "path": str(dom_path),
            "domain": dom,
            "weight": 1.0 / len(OOD15_DOMAINS),
            "seq_len": seq_len,
            "num_windows": int(arr.shape[0]),
            "tokens": int(arr.size),
            "sha256": hashlib.sha256(dom_path.read_bytes()).hexdigest(),
        }
        all_windows.append(arr)
        window_domains.extend([dom] * int(arr.shape[0]))

    combined = np.ascontiguousarray(np.concatenate(all_windows, axis=0), dtype=np.int32)
    comb_path = ood_dir / "ood15_all.safetensors"
    save_safetensors_np({"input_ids": combined}, str(comb_path))
    ood_grams_merged = merge_13gram_arrays(ood_grams_list)
    np.save(str(ood_dir / "ood15_13grams.npy"), ood_grams_merged)

    meta = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "equal_domain_weight": 1.0 / len(OOD15_DOMAINS),
        "domains_canonical": list(OOD15_DOMAINS),
        "combined_path": str(comb_path),
        "combined_sha256": hashlib.sha256(comb_path.read_bytes()).hexdigest(),
        "seq_len": seq_len,
        "windows_per_domain": windows_per_domain,
        "tokens_per_domain": windows_per_domain * seq_len,
        "total_windows": int(combined.shape[0]),
        "total_tokens": int(combined.size),
        "window_domains": window_domains,
        "domains": domain_files,
        "13gram_index_path": str(ood_dir / "ood15_13grams.npy"),
        "unique_13grams": int(ood_grams_merged.size),
    }
    (ood_dir / "ood15_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta, ood_grams_merged


def build_longctx_32k_needle_suite(
    *,
    out_dir: Path,
    tok: DS41TokenizerWrapper,
    haystack_local_dir: Path | None,
    allow_streaming: bool,
    seq_len: int = 32768,
    depths: Sequence[float] = DEFAULT_NEEDLE_DEPTHS,
    max_overlap: float = 0.01,
    forbidden_13grams: np.ndarray,
    seed: int = 20261223,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build sealed `32K` long-context DSA indexer recall + needle retrieval windows.

    Plants deterministic unique key/value facts at controlled fractional depths across each
    `32,768`-token haystack window and records exact token offsets for DSA top-K recall
    verification (`> 0.95` gate) and exact passkey retrieval.
    """
    lc_dir = out_dir / "longctx_32k"
    lc_dir.mkdir(parents=True, exist_ok=True)

    # Pull clean haystack tokens disjoint from Equal-11 and OOD-15.
    text_iter = _iter_domain_eval_texts(
        "long_context",
        local_dir=haystack_local_dir,
        public_sources=EQUAL11_PUBLIC_SOURCES,
        allow_streaming=allow_streaming,
    )
    haystack_tokens: list[int] = []
    seen_hashes: set[bytes] = set()
    need_total = len(depths) * seq_len
    for txt in text_iter:
        if len(haystack_tokens) >= need_total:
            break
        dh = hashlib.blake2b(txt.encode("utf-8"), digest_size=12).digest()
        if dh in seen_hashes:
            continue
        ids = tok.encode(txt)
        if len(ids) < 64:
            continue
        ids.append(tok.eos_token_id)
        ok_hay, _h, _t, _frac = passes_13gram_screen(ids, forbidden_13grams, max_overlap=max_overlap)
        if not ok_hay:
            continue
        seen_hashes.add(dh)
        haystack_tokens.extend(ids)

    if len(haystack_tokens) < need_total:
        raise RuntimeError(
            f"LongCtx-32K haystack insufficient after screening: "
            f"have {len(haystack_tokens):,}, need {need_total:,} tokens."
        )

    windows: list[np.ndarray] = []
    records_meta: list[dict[str, Any]] = []
    grams_list: list[np.ndarray] = []

    cursor = 0
    for idx, depth in enumerate(depths):
        if not (0.0 < depth < 1.0):
            raise ValueError(f"Needle depth must lie strictly in (0, 1), got {depth}")
        digest = hashlib.sha256(f"{seed}:needle:{idx}:{depth:.4f}".encode("utf-8")).hexdigest()
        needle_key = f"SECTOR-{digest[:6].upper()}"
        needle_val = f"{int(digest[6:14], 16) % 90000000 + 10000000}"

        needle_text = (
            f"\n[ARCHIVAL RECORD {needle_key}] The verified calibration code for "
            f"{needle_key} is {needle_val}.\n"
        )
        query_text = (
            f"\nQuestion: What is the verified calibration code for {needle_key}?\n"
            f"Answer: {needle_val}"
        )

        needle_ids = tok.encode(needle_text)
        query_ids = tok.encode(query_text)
        answer_ids = tok.encode(needle_val)

        body_budget = seq_len - len(needle_ids) - len(query_ids)
        if body_budget <= 1024:
            raise ValueError(f"seq_len={seq_len} too small for needle + query")

        prefix_len = int(round(body_budget * depth))
        prefix_len = max(128, min(body_budget - 128, prefix_len))
        suffix_len = body_budget - prefix_len

        prefix_ids = haystack_tokens[cursor : cursor + prefix_len]
        cursor += prefix_len
        suffix_ids = haystack_tokens[cursor : cursor + suffix_len]
        cursor += suffix_len

        full_ids = prefix_ids + needle_ids + suffix_ids + query_ids
        if len(full_ids) != seq_len:
            raise RuntimeError(f"Constructed window length {len(full_ids)} != {seq_len}")
        win = np.asarray(full_ids, dtype=np.int32)
        if int(win.min()) < 0 or int(win.max()) >= DS41_VOCAB_SIZE:
            raise ValueError("Needle window token ID out of vocab bounds")

        needle_start = prefix_len
        needle_end = prefix_len + len(needle_ids)
        query_start = prefix_len + len(needle_ids) + suffix_len

        windows.append(win)
        grams_list.append(hash_13grams(win))
        records_meta.append(
            {
                "window_idx": idx,
                "seq_len": seq_len,
                "target_depth": float(depth),
                "actual_depth": needle_start / seq_len,
                "needle_key": needle_key,
                "needle_value": needle_val,
                "needle_token_start": needle_start,
                "needle_token_end": needle_end,
                "query_token_start": query_start,
                "query_token_end": seq_len,
                "expected_answer_ids": answer_ids,
                "dsa_recall_target": 0.95,
            }
        )

    stacked = np.ascontiguousarray(np.stack(windows, axis=0), dtype=np.int32)
    out_st = lc_dir / "longctx_32k_needles.safetensors"
    save_safetensors_np({"input_ids": stacked}, str(out_st))
    lc_grams = merge_13gram_arrays(grams_list)
    np.save(str(lc_dir / "longctx_32k_13grams.npy"), lc_grams)

    meta = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "path": str(out_st),
        "sha256": hashlib.sha256(out_st.read_bytes()).hexdigest(),
        "seq_len": seq_len,
        "num_windows": int(stacked.shape[0]),
        "total_tokens": int(stacked.size),
        "dsa_recall_gate": 0.95,
        "windows": records_meta,
        "13gram_index_path": str(lc_dir / "longctx_32k_13grams.npy"),
        "unique_13grams": int(lc_grams.size),
    }
    (lc_dir / "longctx_32k_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta, lc_grams


def build_all_sealed_eval_suites(
    *,
    out_dir: Path,
    tokenizer_dir: str | Path | None = None,
    equal11_local_dir: Path | None = None,
    ood15_local_dir: Path | None = None,
    longctx_local_dir: Path | None = None,
    allow_streaming: bool = True,
    windows_per_domain_2k: int = 8,
    windows_per_domain_8k: int = 4,
    windows_per_domain_16k: int = 0,
    windows_per_domain_32k: int = 0,
    ood15_windows_per_domain: int = 2,
    ood15_seq_len: int = 2048,
    longctx_seq_len: int = 32768,
    needle_depths: Sequence[float] = DEFAULT_NEEDLE_DEPTHS,
    max_overlap: float = 0.01,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Build and seal Equal-11 (2K & 8K), OOD-15, and 32K needle packs with one unified seal."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = DS41TokenizerWrapper(tokenizer_dir)

    e11_meta, e11_grams = build_equal11_suite(
        out_dir=out_dir,
        tok=tok,
        local_sources_dir=equal11_local_dir,
        allow_streaming=allow_streaming,
        windows_per_domain_2k=windows_per_domain_2k,
        windows_per_domain_8k=windows_per_domain_8k,
        windows_per_domain_16k=windows_per_domain_16k,
        windows_per_domain_32k=windows_per_domain_32k,
        max_overlap=max_overlap,
    )

    ood_meta, ood_grams = build_ood15_suite(
        out_dir=out_dir,
        tok=tok,
        local_ood_dir=ood15_local_dir,
        allow_streaming=allow_streaming,
        windows_per_domain=ood15_windows_per_domain,
        seq_len=ood15_seq_len,
        max_overlap=max_overlap,
        forbidden_13grams=e11_grams,
    )

    e11_plus_ood_grams = merge_13gram_arrays([e11_grams, ood_grams])
    lc_meta, lc_grams = build_longctx_32k_needle_suite(
        out_dir=out_dir,
        tok=tok,
        haystack_local_dir=longctx_local_dir or equal11_local_dir,
        allow_streaming=allow_streaming,
        seq_len=longctx_seq_len,
        depths=needle_depths,
        max_overlap=max_overlap,
        forbidden_13grams=e11_plus_ood_grams,
        seed=seed,
    )

    all_eval_grams = merge_13gram_arrays([e11_grams, ood_grams, lc_grams])
    all_grams_path = out_dir / "all_eval_13grams.npy"
    np.save(str(all_grams_path), all_eval_grams)

    seal = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "tokenizer_source": tok.source,
        "vocab_size": tok.vocab_size,
        "eos_token_id": tok.eos_token_id,
        "max_13gram_overlap": max_overlap,
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 3),
        "all_eval_13grams_path": str(all_grams_path),
        "all_eval_unique_13grams": int(all_eval_grams.size),
        "equal11": e11_meta,
        "ood15": ood_meta,
        "longctx_32k": lc_meta,
    }
    seal_path = out_dir / "eval_seal.json"
    seal_path.write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return seal


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and seal Equal-11 (2K/8K), OOD-15, and 32K DSA recall/needle packs."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("./out_sealed_eval"))
    parser.add_argument("--tokenizer-dir", type=str, default=None)
    parser.add_argument("--equal11-local-dir", type=Path, default=None)
    parser.add_argument("--ood15-local-dir", type=Path, default=None)
    parser.add_argument("--longctx-local-dir", type=Path, default=None)
    parser.add_argument("--no-streaming", action="store_true")
    parser.add_argument("--windows-per-domain-2k", type=int, default=8)
    parser.add_argument("--windows-per-domain-8k", type=int, default=4)
    parser.add_argument("--windows-per-domain-16k", type=int, default=0)
    parser.add_argument("--windows-per-domain-32k", type=int, default=0)
    parser.add_argument("--ood15-windows-per-domain", type=int, default=2)
    parser.add_argument("--ood15-seq-len", type=int, default=2048)
    parser.add_argument("--longctx-seq-len", type=int, default=32768)
    parser.add_argument("--max-overlap", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261223)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    seal = build_all_sealed_eval_suites(
        out_dir=args.out_dir,
        tokenizer_dir=args.tokenizer_dir,
        equal11_local_dir=args.equal11_local_dir,
        ood15_local_dir=args.ood15_local_dir,
        longctx_local_dir=args.longctx_local_dir,
        allow_streaming=not args.no_streaming,
        windows_per_domain_2k=args.windows_per_domain_2k,
        windows_per_domain_8k=args.windows_per_domain_8k,
        windows_per_domain_16k=args.windows_per_domain_16k,
        windows_per_domain_32k=args.windows_per_domain_32k,
        ood15_windows_per_domain=args.ood15_windows_per_domain,
        ood15_seq_len=args.ood15_seq_len,
        longctx_seq_len=args.longctx_seq_len,
        max_overlap=args.max_overlap,
        seed=args.seed,
    )
    print(json.dumps(seal, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
