#!/usr/bin/env python3
"""Pytest suite for TrellisMX v2 Union-Find dedup, 55/45 Equal-11 rebalancer, eval seal, and verifier."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.build_disjoint_splits import (
    DOMAIN_SHARE_CAPS,
    DS41_EOS_ID,
    DS41_VOCAB_SIZE,
    QAD_RAW_COMPLEMENT_SHARES,
    SPLIT_ORDER,
    DS41TokenizerWrapper,
    RolloutRecordMeta,
    assign_disjoint_splits,
    build_boilerplate_13gram_exclusions,
    build_disjoint_splits_pipeline,
    cluster_rollouts_union_find,
    compute_13gram_overlap,
    compute_exact_window_counts,
    compute_first_user_turn_sha256,
    extract_source_id_stem,
    hash_13grams,
    is_degenerate_repetition_loop,
    max_allowed_13gram_hits,
    passes_13gram_screen,
    run_dry_run_audit,
    screen_prompt_and_completion,
)
from data.build_equal11_eval import (
    EQUAL11_DOMAINS,
    OOD15_DOMAINS,
    build_all_sealed_eval_suites,
    equal11_aggregate,
    equal11_aggregate_from_windows,
    equal_domain_paired_bootstrap_ci,
)
from data.expand_qad_150m import (
    DEFAULT_TARGET_QAD_TOKENS,
    expand_qad_to_150m,
    snapshot_frozen_hashes,
)
from data.verify_zero_leakage import verify_all

LOCAL_ROLLOUTS_DIR = Path(
    os.environ.get("TRELLISMX_ROLLOUTS_DIR", "/nonexistent/trellismx_rollouts_v1")
)
LOCAL_ROLLOUTS_V2_DIR = Path(
    os.environ.get("TRELLISMX_ROLLOUTS_V2_DIR", "/nonexistent/trellismx_rollouts_v2")
)
LOCAL_TOKENIZER_DIR = Path(
    os.environ.get("TRELLISMX_MODEL_DIR", "/nonexistent/trellismx_ds41_meta")
)


def _make_synthetic_text(seed_tag: str, n_sentences: int = 80) -> str:
    """Generate deterministic high-entropy text with unique 13-grams per (seed_tag, sentence)."""
    lines: list[str] = []
    for i in range(n_sentences):
        h = hashlib.sha256(f"{seed_tag}:{i}".encode("utf-8")).hexdigest()
        # Use unique alphanumerics and varied vocabulary so zero accidental 13-gram collisions occur.
        words = [
            f"tok{seed_tag.replace('_', '')[:6]}{i:03d}",
            f"alpha_{h[0:6]}",
            f"beta_{h[6:12]}",
            f"gamma_{h[12:18]}",
            f"delta_{h[18:24]}",
            f"eps_{h[24:30]}",
            f"zeta_{h[30:36]}",
            f"eta_{h[36:42]}",
            f"theta_{h[42:48]}",
            f"iota_{h[48:54]}",
            f"kappa_{h[54:60]}",
        ]
        lines.append(" ".join(words) + ".")
    return "\n".join(lines)


def _write_local_corpus_tree(base_dir: Path, domains: tuple[str, ...], docs_per_dom: int, sentences_per_doc: int, prefix: str) -> None:
    for dom in domains:
        ddir = base_dir / dom
        ddir.mkdir(parents=True, exist_ok=True)
        out = ddir / "corpus.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for d_idx in range(docs_per_dom):
                txt = _make_synthetic_text(f"{prefix}_{dom}_{d_idx}", n_sentences=sentences_per_doc)
                f.write(json.dumps({"text": txt}) + "\n")


def _write_synthetic_rollout_parquet(
    rollouts_dir: Path,
    tok: DS41TokenizerWrapper,
    *,
    eval_leak_tokens: list[int] | None = None,
) -> None:
    """Write realistic multi-domain rollout Parquet shards including near-dup clusters and a leak row."""
    rollouts_dir.mkdir(parents=True, exist_ok=True)
    domains = [
        ("swe", 80),
        ("tool_agentic", 80),
        ("math", 50),
        ("chat", 50),
        ("code", 50),
        ("stem", 50),
        ("rl_mixed", 50),
    ]
    rows: list[dict] = []
    idx = 0
    for dom, count in domains:
        for k in range(count):
            # Inject controlled near-duplicate clusters in swe and tool_agentic.
            if dom == "swe" and k in (1, 2):
                stem = "pool_a:swe_shared_issue#10"
                user_turn = _make_synthetic_text("shared_swe_issue_10", n_sentences=4)
            elif dom == "tool_agentic" and k in (3, 4):
                stem = f"pool_b:agentic_row#{k}"
                user_turn = _make_synthetic_text("shared_agentic_first_turn", n_sentences=4)
            else:
                stem = f"pool_{dom}:row#{k}"
                user_turn = _make_synthetic_text(f"roll_{dom}_{k}_u", n_sentences=8)

            h_suffix = hashlib.sha256(f"{dom}:{k}".encode("utf-8")).hexdigest()[:16]
            source_id = f"{stem}:{h_suffix}"
            prompt_text = f"<｜begin▁of▁sentence｜><｜System｜>Test<｜User｜>{user_turn}<｜Assistant｜><think>"
            comp_text = _make_synthetic_text(f"roll_{dom}_{k}_c", n_sentences=18)

            pids = tok.encode(prompt_text)
            cids = tok.encode(comp_text) + [DS41_EOS_ID]

            # Optionally inject one contaminated row matching > 50% of an eval window.
            if eval_leak_tokens is not None and dom == "math" and k == 0:
                cids = list(eval_leak_tokens[:1200]) + [DS41_EOS_ID]

            rows.append(
                {
                    "source_id": source_id,
                    "source_pool": f"pool_{dom}",
                    "domain": dom,
                    "tier": "long_16k_64k" if dom == "swe" else "short_mid",
                    "prompt_tokens": len(pids),
                    "completion_tokens": len(cids),
                    "total_tokens": len(pids) + len(cids),
                    "prompt_ids": pids,
                    "completion_ids": cids,
                    "prompt_text": prompt_text,
                    "prompt_source_license": "cc-by-4.0",
                }
            )
            idx += 1

    table = pa.table(
        {
            "source_id": [r["source_id"] for r in rows],
            "source_pool": [r["source_pool"] for r in rows],
            "domain": [r["domain"] for r in rows],
            "tier": [r["tier"] for r in rows],
            "prompt_tokens": pa.array([r["prompt_tokens"] for r in rows], type=pa.int32()),
            "completion_tokens": pa.array([r["completion_tokens"] for r in rows], type=pa.int32()),
            "total_tokens": pa.array([r["total_tokens"] for r in rows], type=pa.int32()),
            "prompt_ids": pa.array([r["prompt_ids"] for r in rows], type=pa.list_(pa.int32())),
            "completion_ids": pa.array([r["completion_ids"] for r in rows], type=pa.list_(pa.int32())),
            "prompt_text": [r["prompt_text"] for r in rows],
            "prompt_source_license": [r["prompt_source_license"] for r in rows],
        }
    )
    pq.write_table(table, str(rollouts_dir / "synthetic-00000-of-00001.parquet"), compression="zstd")


def test_union_find_transitive_clustering_and_order_invariance() -> None:
    """Transitive chains via (source_id_stem, first_user_turn_sha256) merge deterministically."""
    # Row 0 and Row 1 share source_id_stem; Row 1 and Row 2 share first_user_turn_sha256
    # even with NFKC + volatile timestamp + extra whitespace differences.
    def _mk_rec(i: int, sid: str, turn: str, dom: str = "math", toks: int = 1000) -> RolloutRecordMeta:
        prompt = f"<｜System｜>S<｜User｜>{turn}<｜Assistant｜>"
        return RolloutRecordMeta(
            row_global_idx=i,
            shard_path="s.parquet",
            shard_row_idx=i,
            source_id=sid,
            source_id_stem=extract_source_id_stem(sid),
            first_user_turn_sha256=compute_first_user_turn_sha256(prompt),
            domain=dom,
            tier="short_mid",
            source_pool="p",
            prompt_tokens=toks // 2,
            completion_tokens=toks - toks // 2,
            total_tokens=toks,
            prompt_source_license="mit",
        )

    prompts = [
        "Solve x^2 = 4",
        "Find roots of x^2 - 9 = 0 at 2026-12-23T10:15:00Z",
        "  Find   roots of x^2 - 9 = 0 at 2026-12-24T19:45:12Z  ",
        "Completely unrelated prompt",
    ]
    base_records = [
        _mk_rec(0, "pool:item#42:1111111111111111", prompts[0]),
        _mk_rec(1, "pool:item#42:2222222222222222", prompts[1]),
        _mk_rec(2, "other:item#99:3333333333333333", prompts[2]),
        _mk_rec(3, "other:item#100:4444444444444444", prompts[3]),
    ]
    clusters_a, audit_a = cluster_rollouts_union_find(base_records)
    assert len(clusters_a) == 2
    assert audit_a["max_cluster_size"] == 3
    assert base_records[0].cluster_id == base_records[1].cluster_id == base_records[2].cluster_id
    assert base_records[3].cluster_id != base_records[0].cluster_id

    # Reverse input order and confirm exact order invariance of cluster_id and salted-hash split.
    rev_records = [
        _mk_rec(i, base_records[3 - i].source_id, prompts[3 - i])
        for i in range(4)
    ]
    clusters_b, _ = cluster_rollouts_union_find(rev_records)
    assert set(clusters_a.keys()) == set(clusters_b.keys())

    # Salted-hash split invariance: adding 200 extra unrelated rows MUST NOT change split of clusters_a.
    split_a = assign_disjoint_splits(base_records, clusters_a, seed=42)
    orig_split_map = {r.source_id: r.split for r in base_records}

    big_recs = [
        _mk_rec(i, base_records[i].source_id, prompts[i]) for i in range(4)
    ]
    for j in range(4, 200):
        big_recs.append(_mk_rec(j, f"pool:uniq#{j}:{j:016x}", f"unique prompt number {j}"))
    big_clusters, _ = cluster_rollouts_union_find(big_recs)
    split_rows = assign_disjoint_splits(big_recs, big_clusters, seed=42)
    for i in range(4):
        assert big_recs[i].split == orig_split_map[big_recs[i].source_id]
    assert big_recs[0].split == big_recs[1].split == big_recs[2].split
    for i, s1 in enumerate(SPLIT_ORDER):
        c1 = {big_recs[idx].cluster_id for idx in split_rows[s1]}
        for s2 in SPLIT_ORDER[i + 1 :]:
            c2 = {big_recs[idx].cluster_id for idx in split_rows[s2]}
            assert c1.isdisjoint(c2)


def test_giant_component_guard_and_df_cap_and_repetition_filter() -> None:
    """Verify high-DF union key drop, giant-component fail-closed guard, and loop filter (A1/A2/A10)."""
    # 1. Generic "hi" prompt across 60 distinct stems must be dropped by max_key_df=50 instead of collapsing.
    hi_recs = []
    for i in range(60):
        prompt = "<｜System｜>S<｜User｜>hi<｜Assistant｜>"
        hi_recs.append(
            RolloutRecordMeta(
                row_global_idx=i,
                shard_path="s.parquet",
                shard_row_idx=i,
                source_id=f"pool:stem#{i}:{i:016x}",
                source_id_stem=f"pool:stem#{i}",
                first_user_turn_sha256=compute_first_user_turn_sha256(prompt),
                domain="chat",
                tier="short_mid",
                source_pool="p",
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
                prompt_source_license="mit",
            )
        )
    clusters_hi, audit_hi = cluster_rollouts_union_find(hi_recs, max_key_df=50)
    assert len(clusters_hi) == 60
    assert audit_hi["dropped_high_df_turn_keys_count"] == 1
    assert audit_hi["max_cluster_size"] == 1

    # 2. Giant-component guard fails closed if > 0.5% of >= 1000 rows share one stem.
    giant_recs = []
    for i in range(1000):
        stem = "pool:giant_stem" if i < 10 else f"pool:u#{i}"
        giant_recs.append(
            RolloutRecordMeta(
                row_global_idx=i,
                shard_path="s.parquet",
                shard_row_idx=i,
                source_id=f"{stem}:{i:016x}",
                source_id_stem=stem,
                first_user_turn_sha256=hashlib.sha256(f"u{i}".encode()).hexdigest(),
                domain="chat",
                tier="short_mid",
                source_pool="p",
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
                prompt_source_license="mit",
            )
        )
    with pytest.raises(RuntimeError, match="giant-component guard"):
        cluster_rollouts_union_find(giant_recs, max_cluster_fraction=0.005)

    # 3. Independent prompt/completion 13-gram screen catches contaminated completion despite long clean prompt.
    clean_prompt = list(range(1000, 3500))
    leaked_comp = list(range(9000, 9100))
    forb = np.unique(hash_13grams(leaked_comp))
    ok_both, _ = screen_prompt_and_completion(clean_prompt, leaked_comp, forb, max_overlap=0.01)
    assert ok_both is False

    # Boilerplate DF exclusion allows ubiquitous preamble 13-grams when explicitly identified.
    docs = [leaked_comp + list(range(20000 + i * 200, 20000 + i * 200 + 50)) for i in range(25)]
    ubiq = build_boilerplate_13gram_exclusions(docs, max_df_fraction=0.05)
    assert ubiq.size == forb.size
    ok_after_bp, _ = screen_prompt_and_completion(
        clean_prompt, leaked_comp, forb, max_overlap=0.01, boilerplate_exclusions=ubiq
    )
    assert ok_after_bp is True

    # 4. Degenerate repetition loop filter flags repeated 8-gram loop and passes diverse completion.
    loop_ids = [10, 20, 30, 40, 50, 60, 70, 80] * 30
    diverse_ids = list(range(500, 800))
    assert is_degenerate_repetition_loop(loop_ids) is True
    assert is_degenerate_repetition_loop(diverse_ids) is False


def test_13gram_exact_boundary_arithmetic() -> None:
    """Verify exact candidate-denominator <= floor(0.01 * (L - 12)) across 2K, 8K, 16K, 32K."""
    for seq_len, expected_n13, expected_max_hits in (
        (2048, 2036, 20),
        (8192, 8180, 81),
        (16384, 16372, 163),
        (32768, 32756, 327),
    ):
        seq = np.arange(100, 100 + seq_len, dtype=np.int32)
        grams = hash_13grams(seq)
        assert grams.size == expected_n13
        assert max_allowed_13gram_hits(expected_n13, 0.01) == expected_max_hits

        ok_pass, hits_p, tot_p, frac_p = passes_13gram_screen(seq, np.unique(grams[:expected_max_hits]))
        assert ok_pass is True
        assert (hits_p, tot_p) == (expected_max_hits, expected_n13)
        assert frac_p <= 0.01

        ok_fail, hits_f, tot_f, frac_f = passes_13gram_screen(
            seq, np.unique(grams[: expected_max_hits + 1])
        )
        assert ok_fail is False
        assert (hits_f, tot_f) == (expected_max_hits + 1, expected_n13)
        assert frac_f > 0.01


def test_equal11_strict_equal_weight_and_bootstrap() -> None:
    """Enforce HARD 12-07 equal 1/11 aggregation and >= 2 windows/domain bootstrap minimum."""
    scores = {d: float(i + 1) for i, d in enumerate(EQUAL11_DOMAINS)}
    assert abs(equal11_aggregate(scores) - 6.0) < 1e-12

    incomplete = dict(scores)
    incomplete.pop("legal")
    with pytest.raises(ValueError, match="missing"):
        equal11_aggregate(incomplete)

    # Window-level Equal-11 aggregation: (1/11) * sum_d mean_w(score_{d,w}) with >= 2 windows/domain.
    per_dom_win = {d: [float(i + 1) - 0.5, float(i + 1) + 0.5] for i, d in enumerate(EQUAL11_DOMAINS)}
    agg = equal11_aggregate_from_windows(per_dom_win, require_bootstrap_min=True)
    assert abs(agg["equal11_mean"] - 6.0) < 1e-12
    assert agg["total_windows"] == 22

    # Single-window domain must fail closed for paired bootstrap minimum (>= 2 per domain).
    degen_win = dict(per_dom_win)
    degen_win["legal"] = [4.0]
    with pytest.raises(ValueError, match=">= 2 per domain"):
        equal11_aggregate_from_windows(degen_win, require_bootstrap_min=True)

    per_dom_a = {d: [0.04, 0.05, 0.06] for d in EQUAL11_DOMAINS}
    per_dom_b = {d: [0.06, 0.07, 0.08] for d in EQUAL11_DOMAINS}
    ci = equal_domain_paired_bootstrap_ci(per_dom_a, per_dom_b, resamples=1000, seed=7)
    assert abs(ci["observed_equal_weight_diff"] - (-0.02)) < 1e-12
    assert ci["ci_low"] <= ci["observed_equal_weight_diff"] <= ci["ci_high"]


def test_exact_25_percent_8k_16k_window_counts() -> None:
    """Confirm window count planner achieves exact 25.0% 8K-16K and 75.0% 2K-4K tokens."""
    for total_toks in (65_536, 131_072, 1_048_576, 65_536_000):
        counts = compute_exact_window_counts(total_toks)
        long_t = sum(k * v for k, v in counts.items() if k >= 8192)
        short_t = sum(k * v for k, v in counts.items() if k <= 4096)
        tot = long_t + short_t
        assert long_t > 0 and short_t > 0
        assert abs(long_t / tot - 0.25) < 1e-12
        assert abs(short_t / tot - 0.75) < 1e-12


@pytest.mark.skipif(
    not LOCAL_ROLLOUTS_DIR.is_dir(),
    reason="Local hf_dataset_dsv41_opd_t1 Parquet shards not present on this host",
)
def test_real_local_rollouts_union_find_dry_run_audit() -> None:
    """Run real Union-Find cluster & split audit on all 17 local OPD-T1 Parquet shards (66,925 rows)."""
    report = run_dry_run_audit(LOCAL_ROLLOUTS_DIR, seed=20261223)
    assert report["total_rows"] == 66925
    assert report["total_tokens"] == 399179895
    assert report["unique_clusters"] < report["total_rows"]
    assert report["multi_row_clusters"] > 0

    ov = report["cross_split_overlap"]
    assert ov["shared_clusters"] == 0
    assert ov["shared_source_id_stems"] == 0
    assert ov["shared_first_user_turn_sha256"] == 0

    # Verify split token shares track 1.5% / 1.5% / 15.0% / 82.0% closely.
    assert 0.010 <= report["splits"]["P_VAL"]["token_share"] <= 0.020
    assert 0.010 <= report["splits"]["P_CAL"]["token_share"] <= 0.020
    assert 0.140 <= report["splits"]["P_DRAFT"]["token_share"] <= 0.160
    assert 0.810 <= report["splits"]["P_QAD"]["token_share"] <= 0.830

    # Verify raw source swe row share (~10.8%) vs token share (~47.3%) and SA flagging.
    assert report["raw_source_domain_shares"]["swe_row_share"] < 0.12
    assert report["raw_source_domain_shares"]["swe_token_share"] > 0.45
    assert report["share_alike_flagged"] is True
    assert report["license_audit"]["share_alike_rows_in_source"] == 2338

    # Verify domain-share caps hold strictly on TOKEN SHARE for both P_CAL and P_QAD 55/45 plan.
    assert report["p_cal_capped_audit"]["cap_enforcement_basis"] == "token_share"
    assert report["p_cal_capped_audit"]["swe_token_share"] <= DOMAIN_SHARE_CAPS["swe"] + 1e-9
    assert (
        report["p_cal_capped_audit"]["tool_agentic_token_share"]
        <= DOMAIN_SHARE_CAPS["tool_agentic"] + 1e-9
    )
    assert report["p_qad_55_45_audit"]["swe_blend_share"] <= DOMAIN_SHARE_CAPS["swe"] + 1e-9
    assert (
        report["p_qad_55_45_audit"]["tool_agentic_blend_share"]
        <= DOMAIN_SHARE_CAPS["tool_agentic"] + 1e-9
    )

    # Also verify clean non-SA v2 shards (64,587 rows, zero SA rows) if present.
    if LOCAL_ROLLOUTS_V2_DIR.is_dir():
        rep_v2 = run_dry_run_audit(LOCAL_ROLLOUTS_V2_DIR, seed=20261223)
        assert rep_v2["total_rows"] == 64587
        assert rep_v2["total_tokens"] == 388476466
        assert rep_v2["share_alike_flagged"] is False
        assert rep_v2["license_audit"]["share_alike_rows_retained"] == 0
        assert rep_v2["cross_split_overlap"] == {
            "shared_clusters": 0,
            "shared_source_id_stems": 0,
            "shared_first_user_turn_sha256": 0,
        }
        assert rep_v2["p_cal_capped_audit"]["swe_token_share"] <= DOMAIN_SHARE_CAPS["swe"] + 1e-9
        assert (
            rep_v2["p_cal_capped_audit"]["tool_agentic_token_share"]
            <= DOMAIN_SHARE_CAPS["tool_agentic"] + 1e-9
        )


@pytest.mark.skipif(
    not LOCAL_TOKENIZER_DIR.is_dir(),
    reason="Local DS41-1214 tokenizer (dsv41_meta) not present on this host",
)
def test_end_to_end_pipeline_and_fail_closed_verifier(tmp_path: Path) -> None:
    """Full end-to-end sealed eval + 55/45 split build + verifier pass and fault-injection tests."""
    tok = DS41TokenizerWrapper(LOCAL_TOKENIZER_DIR)
    assert tok.vocab_size == DS41_VOCAB_SIZE

    # 1. Build clean local fixtures for Equal-11, OOD-15, LongCtx-32K, and raw 45% complement.
    e11_src = tmp_path / "src_equal11"
    ood_src = tmp_path / "src_ood15"
    lc_src = tmp_path / "src_longctx"
    raw_src = tmp_path / "src_raw_complement"
    _write_local_corpus_tree(e11_src, EQUAL11_DOMAINS, docs_per_dom=16, sentences_per_doc=35, prefix="e11")
    _write_local_corpus_tree(ood_src, OOD15_DOMAINS, docs_per_dom=8, sentences_per_doc=25, prefix="ood")
    _write_local_corpus_tree(lc_src, ("long_context",), docs_per_dom=30, sentences_per_doc=80, prefix="lc32k")
    _write_local_corpus_tree(
        raw_src, tuple(QAD_RAW_COMPLEMENT_SHARES.keys()), docs_per_dom=12, sentences_per_doc=35, prefix="rawqad"
    )

    eval_out = tmp_path / "sealed_eval"
    seal = build_all_sealed_eval_suites(
        out_dir=eval_out,
        tokenizer_dir=LOCAL_TOKENIZER_DIR,
        equal11_local_dir=e11_src,
        ood15_local_dir=ood_src,
        longctx_local_dir=lc_src,
        allow_streaming=False,
        windows_per_domain_2k=2,
        windows_per_domain_8k=2,
        ood15_windows_per_domain=2,
        ood15_seq_len=2048,
        longctx_seq_len=32768,
        needle_depths=(0.15, 0.50, 0.85),
        seed=20261223,
    )
    assert seal["equal11"]["suites"]["equal11_2k"]["total_windows"] == 22
    assert seal["equal11"]["suites"]["equal11_8k"]["total_windows"] == 22
    assert seal["ood15"]["total_windows"] == 30
    assert seal["longctx_32k"]["num_windows"] == 3

    # Extract one sealed Equal-11 2K window to test contamination rejection during rollout build.
    e11_sample_win = load_safetensors_np(seal["equal11"]["suites"]["equal11_2k"]["combined_path"])[
        "input_ids"
    ][0].tolist()

    # 2. Create synthetic rollout Parquet shards with near-duplicates AND one contaminated row.
    rollouts_dir = tmp_path / "rollouts"
    _write_synthetic_rollout_parquet(rollouts_dir, tok, eval_leak_tokens=e11_sample_win)

    # 3. Run full disjoint splits + 55/45 rebalancer pipeline.
    splits_out = tmp_path / "disjoint_splits"
    manifest = build_disjoint_splits_pipeline(
        rollouts_dir=rollouts_dir,
        out_dir=splits_out,
        eval_screen_paths=[eval_out],
        raw_local_dir=raw_src,
        tokenizer_dir=LOCAL_TOKENIZER_DIR,
        allow_raw_streaming=False,
        qad_total_tokens=131_072,   # 32K long (25%) + 98,304 short (75%)
        cal_total_tokens=8_192,
        val_total_tokens=4_096,
        draft_total_tokens=16_384,
        cal_seq_len=2048,
        val_seq_len=2048,
        draft_seq_len=4096,
        max_overlap=0.01,
        seed=20261223,
    )
    assert abs(manifest["splits"]["P_QAD"]["long_8k_16k_share"] - 0.25) < 1e-12
    assert manifest["splits"]["P_QAD"]["swe_share"] <= 0.12 + 1e-9
    assert manifest["splits"]["P_QAD"]["tool_agentic_share"] <= 0.13 + 1e-9

    # 4. Run fail-closed verifier — must PASS cleanly!
    rep_ok = verify_all(splits_dir=splits_out, eval_dir=eval_out)
    assert rep_ok["passed"], f"Expected clean pass, got errors: {rep_ok['errors']}"

    # 5. Fault-injection tests: confirm verifier FAILS CLOSED on every single violation class.
    # Fault A: Inject shared cluster_id between P_VAL and P_QAD.
    pval_pq = splits_out / "split_assignments" / "P_VAL.parquet"
    pqad_pq = splits_out / "split_assignments" / "P_QAD.parquet"
    orig_pval_bytes = pval_pq.read_bytes()
    t_val = pq.read_table(str(pval_pq))
    t_qad = pq.read_table(str(pqad_pq))
    leaked_cid = t_qad["cluster_id"].to_pylist()[0]
    mod_cids = t_val["cluster_id"].to_pylist()
    mod_cids[0] = leaked_cid
    t_val_bad = t_val.set_column(t_val.schema.get_field_index("cluster_id"), "cluster_id", [mod_cids])
    pq.write_table(t_val_bad, str(pval_pq))
    rep_fault_a = verify_all(splits_dir=splits_out, eval_dir=eval_out)
    assert not rep_fault_a["passed"]
    assert any("shared cluster_id" in e for e in rep_fault_a["errors"])
    pval_pq.write_bytes(orig_pval_bytes)

    # Fault B: Inject > 1% 13-gram eval leakage into P_CAL.safetensors.
    pcal_st = splits_out / "packs" / "P_CAL.safetensors"
    orig_pcal_bytes = pcal_st.read_bytes()
    pcal_arr = load_safetensors_np(str(pcal_st))["input_ids"].copy()
    pcal_arr[0, :300] = np.asarray(e11_sample_win[:300], dtype=np.int32)
    save_safetensors_np({"input_ids": pcal_arr}, str(pcal_st))
    rep_fault_b = verify_all(splits_dir=splits_out, eval_dir=eval_out)
    assert not rep_fault_b["passed"]
    assert any("13-gram leakage in P_CAL" in e for e in rep_fault_b["errors"])
    pcal_st.write_bytes(orig_pcal_bytes)

    # Fault C: Violate swe <= 12% cap in manifest.
    m_path = splits_out / "splits_manifest.json"
    orig_m_text = m_path.read_text(encoding="utf-8")
    m_bad = json.loads(orig_m_text)
    m_bad["splits"]["P_CAL"]["swe_share"] = 0.145
    m_path.write_text(json.dumps(m_bad, indent=2), encoding="utf-8")
    rep_fault_c = verify_all(splits_dir=splits_out, eval_dir=eval_out)
    assert not rep_fault_c["passed"]
    assert any("swe_share" in e for e in rep_fault_c["errors"])
    m_path.write_text(orig_m_text, encoding="utf-8")

    # Fault D: Break Equal-11 equal token count invariant (truncate one domain window).
    e11_legal_st = eval_out / "equal11" / "equal11_2k_legal.safetensors"
    orig_legal_bytes = e11_legal_st.read_bytes()
    legal_arr = load_safetensors_np(str(e11_legal_st))["input_ids"][:1].copy()
    save_safetensors_np({"input_ids": legal_arr}, str(e11_legal_st))
    rep_fault_d = verify_all(splits_dir=splits_out, eval_dir=eval_out)
    assert not rep_fault_d["passed"]
    assert any("unequal window counts" in e or "SHA-256 mismatch" in e for e in rep_fault_d["errors"])
    e11_legal_st.write_bytes(orig_legal_bytes)

    # Confirm clean state passes again after restoring fixtures.
    assert verify_all(splits_dir=splits_out, eval_dir=eval_out)["passed"]


@pytest.mark.skipif(
    not LOCAL_TOKENIZER_DIR.is_dir(),
    reason="Local DS41-1214 tokenizer (dsv41_meta) not present on this host",
)
def test_expand_qad_150m_preserves_frozen_splits_and_passes_verifier(tmp_path: Path) -> None:
    """Verify expand_qad_150m expands P_QAD atomically while keeping P_VAL/P_CAL/P_DRAFT/eval SHA-256 identical."""
    # 1. Exact 150,732,800 window-count arithmetic check (25% 8K-16K, 75% 2K-4K).
    wc_150m = compute_exact_window_counts(DEFAULT_TARGET_QAD_TOKENS)
    assert wc_150m == {2048: 27600, 4096: 13800, 8192: 2300, 16384: 1150}
    assert sum(k * v for k, v in wc_150m.items()) == 150_732_800
    assert sum(k * v for k, v in wc_150m.items() if k >= 8192) == 37_683_200
    assert sum(k * v for k, v in wc_150m.items() if k <= 4096) == 113_049_600

    # 2. Build an initial smaller split directory + sealed eval suite.
    tok = DS41TokenizerWrapper(LOCAL_TOKENIZER_DIR)
    e11_src = tmp_path / "src_equal11"
    ood_src = tmp_path / "src_ood15"
    lc_src = tmp_path / "src_longctx"
    raw_src = tmp_path / "src_raw_complement"
    _write_local_corpus_tree(e11_src, EQUAL11_DOMAINS, docs_per_dom=16, sentences_per_doc=35, prefix="ex_e11")
    _write_local_corpus_tree(ood_src, OOD15_DOMAINS, docs_per_dom=8, sentences_per_doc=25, prefix="ex_ood")
    _write_local_corpus_tree(lc_src, ("long_context",), docs_per_dom=30, sentences_per_doc=80, prefix="ex_lc")
    _write_local_corpus_tree(
        raw_src, tuple(QAD_RAW_COMPLEMENT_SHARES.keys()), docs_per_dom=20, sentences_per_doc=40, prefix="ex_raw"
    )

    eval_out = tmp_path / "sealed_eval"
    build_all_sealed_eval_suites(
        out_dir=eval_out,
        tokenizer_dir=LOCAL_TOKENIZER_DIR,
        equal11_local_dir=e11_src,
        ood15_local_dir=ood_src,
        longctx_local_dir=lc_src,
        allow_streaming=False,
        windows_per_domain_2k=2,
        windows_per_domain_8k=2,
        ood15_windows_per_domain=2,
        ood15_seq_len=2048,
        longctx_seq_len=32768,
        needle_depths=(0.20, 0.80),
        seed=20261223,
    )

    rollouts_dir = tmp_path / "rollouts"
    _write_synthetic_rollout_parquet(rollouts_dir, tok, eval_leak_tokens=None)

    splits_out = tmp_path / "disjoint_splits"
    build_disjoint_splits_pipeline(
        rollouts_dir=rollouts_dir,
        out_dir=splits_out,
        eval_screen_paths=[eval_out],
        raw_local_dir=raw_src,
        tokenizer_dir=LOCAL_TOKENIZER_DIR,
        allow_raw_streaming=False,
        qad_total_tokens=131_072,
        cal_total_tokens=8_192,
        val_total_tokens=4_096,
        draft_total_tokens=16_384,
        cal_seq_len=2048,
        val_seq_len=2048,
        draft_seq_len=4096,
        max_overlap=0.01,
        seed=20261223,
    )
    # Create a dummy P_CAL.pt alongside P_CAL.safetensors to verify it is also untouched.
    (splits_out / "packs" / "P_CAL.pt").write_bytes(b"frozen-pcal-pt-canary")
    frozen_before = snapshot_frozen_hashes(splits_out, eval_out)
    assert str(splits_out / "packs" / "P_CAL.pt") in frozen_before

    # 3. Expand P_QAD from 131,072 -> 262,144 tokens (2x) via expand_qad_to_150m.
    rep = expand_qad_to_150m(
        splits_dir=splits_out,
        eval_dir=eval_out,
        rollouts_dir=rollouts_dir,
        raw_local_dir=raw_src,
        tokenizer_dir=LOCAL_TOKENIZER_DIR,
        qad_total_tokens=262_144,
        allow_raw_streaming=False,
        workers=2,
        seed=20261223,
        atomic_swap=True,
    )
    assert rep["swapped"] is True
    assert rep["verification"]["passed"] is True
    assert rep["p_qad"]["total_tokens"] == 262_144
    assert abs(rep["p_qad"]["long_8k_16k_share"] - 0.25) < 1e-12
    assert abs(rep["p_qad"]["rollout_share"] - 0.55) < 0.005
    assert rep["p_qad"]["swe_share"] <= 0.12 + 1e-9
    assert rep["p_qad"]["tool_agentic_share"] <= 0.13 + 1e-9
    assert (splits_out / "splits_manifest_65m_backup.json").is_file()

    # 4. Confirm EVERY frozen file SHA-256 is 100% bit-for-bit unchanged and verifier passes!
    frozen_after = snapshot_frozen_hashes(splits_out, eval_out)
    assert frozen_before == frozen_after
    assert verify_all(splits_dir=splits_out, eval_dir=eval_out)["passed"]
