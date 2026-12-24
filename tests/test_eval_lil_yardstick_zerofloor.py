"""Tests for `encoder/eval_lil_yardstick_zerofloor.py` (LIL yardstick zero-floor evaluator)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import safe_open, save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
ENCODER_DIR = REPO_ROOT / "encoder"
YARDSTICK_DIR = REPO_ROOT / "eval_lil_yardstick"
for p in (str(ENCODER_DIR), str(REPO_ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ds41_1214_loader import DS41ShardLoader, quantize_mxfp8_reference  # noqa: E402
from eval_kld_zerofloor import MatchedDS41StreamingEngine  # noqa: E402
from eval_lil_yardstick_zerofloor import (  # noqa: E402
    DEFAULT_NATIVE_REF,
    DEFAULT_OOD_PACK,
    DEFAULT_REF_PACK,
    compute_lumped_tail_metrics_from_logprobs,
    compute_lumped_tail_metrics_vs_pack_teacher,
    evaluate_lil_suite_with_engines,
    evaluate_lil_suites_streaming,
    load_lil_packs,
    score_positions_full_vocab_fp64,
    validate_doc_position_alignment,
)
from run_8xh100_ptq import (  # noqa: E402
    DEFAULT_LOCK_PATH,
    LOCKED_MODE,
    stage0_capture_calibration,
    stage1_allocate_rates,
    stage2_encode_distributed,
)
from test_ds41_ptq_orchestrator import _build_full_arch_synthetic_ds41_checkpoint  # noqa: E402


def _load_lil_eval_kld_module() -> Any:
    spec = importlib.util.spec_from_file_location("lil_eval_kld_ref", YARDSTICK_DIR / "eval_kld.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_lil_pack_from_engine(
    engine: MatchedDS41StreamingEngine,
    *,
    n_docs: int = 3,
    seq_len: int = 32,
    positions_list: list[int] | None = None,
    k_sup: int = 32,
    domains: list[str] | None = None,
    seed: int = 1234,
) -> list[dict[str, Any]]:
    """Build a synthetic LIL-format pack whose embedded teacher probs come from `engine`."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vocab = engine.schema.vocab_size
    pos_vals = positions_list if positions_list is not None else [7, 15, 23, 30]
    docs: list[dict[str, Any]] = []

    for d_idx in range(n_docs):
        ids = torch.randint(0, vocab, (seq_len,), generator=gen, dtype=torch.int32)
        pos = torch.tensor(pos_vals, dtype=torch.int32)
        gt = ids[pos.long() + 1].to(torch.int32)

        logits = engine.forward_window(ids.long())["logits"].detach().cpu()  # [S, V]
        logp_full = F.log_softmax(logits.double(), dim=-1)
        prob_full = logp_full.exp()

        # Verify causal equivalence: logits[pos] from full forward == logits[-1] from truncated prefix ids[:pos+1]!
        if d_idx == 0:
            p0 = int(pos_vals[0])
            trunc_logits = engine.forward_window(ids[: p0 + 1].long())["logits"].detach().cpu()[-1]
            assert float((logits[p0] - trunc_logits).abs().max().item()) < 1e-4

        logp_pos = logp_full[pos.long()]  # [N_pos, V]
        prob_pos = prob_full[pos.long()]
        top_vals, top_idx = torch.topk(logp_pos, k=k_sup, dim=-1)
        top_p = prob_pos.gather(-1, top_idx)
        p_tail = (1.0 - top_p.sum(dim=-1)).clamp_min(1e-15)
        teacher_top1 = logp_pos.argmax(dim=-1).to(torch.int32)
        teacher_nll = -logp_pos.gather(-1, gt.long().unsqueeze(-1)).squeeze(-1)

        m_nuc = min(64, k_sup)
        nuc_mask = torch.zeros((len(pos_vals), m_nuc), dtype=torch.bool)
        for i in range(len(pos_vals)):
            ps = top_p[i, :m_nuc]
            nuc_mask[i] = (torch.cumsum(ps, dim=-1) - ps) < 0.95

        full_nll = float((-logp_full[:-1].gather(-1, ids[1:].long().unsqueeze(-1)).squeeze(-1)).mean().item())
        doc: dict[str, Any] = {
            "doc_name": f"synth-doc-{d_idx:03d}",
            "input_ids": ids,
            "positions": pos,
            "gt_next": gt,
            "teacher_top1": teacher_top1,
            "top_ids": top_idx.to(torch.int32),
            "top_log_p": top_vals.to(torch.float32),
            "top_p": top_p.to(torch.float32),
            "p_tail": p_tail.to(torch.float64),
            "teacher_nll": teacher_nll.to(torch.float64),
            "nuc95_mask64": nuc_mask,
            "full_doc_nll": full_nll,
            "full_doc_ppl": math.exp(full_nll),
        }
        if domains is not None:
            doc["domain"] = domains[d_idx % len(domains)]
        docs.append(doc)
    return docs


# ---------------------------------------------------------------------------
# 1. Exact Position Indexing & Off-by-One Guard Against Real LIL Packs
# ---------------------------------------------------------------------------

def test_exact_position_indexing_on_real_lil_packs_and_off_by_one_rejection() -> None:
    """Verify real LIL packs satisfy `input_ids[positions + 1] == gt_next` and fail-closed on shift."""
    if DEFAULT_REF_PACK.is_file():
        ref_suites = load_lil_packs([DEFAULT_REF_PACK], all_suites=True)
        assert {"2k_prefill_s16", "8k_prefill_s64", "2k_decode1_exact", "8k_decode1_exact"}.issubset(ref_suites)
        for sname, docs in ref_suites.items():
            for doc in docs:
                ids, pos, gt, top_ids = validate_doc_position_alignment(doc)
                assert torch.equal(ids[pos + 1], gt), f"{sname}/{doc['doc_name']} failed input_ids[pos+1]==gt_next"
                assert top_ids.shape == (len(pos), 128)

        # Default prefill selection selects exactly 2k_prefill_s16 and 8k_prefill_s64.
        def_suites = load_lil_packs([DEFAULT_REF_PACK], all_suites=False)
        assert set(def_suites.keys()) == {"2k_prefill_s16", "8k_prefill_s64"}

    if DEFAULT_OOD_PACK.is_file():
        ood_suites = load_lil_packs([DEFAULT_OOD_PACK], all_suites=False)
        assert set(ood_suites.keys()) == {"ood_raw_text"}
        for doc in ood_suites["ood_raw_text"]:
            ids, pos, gt, top_ids = validate_doc_position_alignment(doc)
            assert torch.equal(ids[pos + 1], gt)
            assert top_ids.shape == (len(pos), 128)

        # Mutating positions by -1 must fail closed immediately!
        bad_doc = dict(ood_suites["ood_raw_text"][0])
        bad_doc["positions"] = bad_doc["positions"] - 1
        with pytest.raises(ValueError, match="Off-by-one position mismatch"):
            validate_doc_position_alignment(bad_doc)


# ---------------------------------------------------------------------------
# 2. Exact Lumped-Tail KL Formula Parity with `eval_lil_yardstick/eval_kld.py`
# ---------------------------------------------------------------------------

def test_lumped_tail_kl_exact_parity_with_lil_eval_kld() -> None:
    """Verify bit-exact numerical parity against `eval_lil_yardstick/eval_kld.py:compute_kl_vs_saved_ref`."""
    lil_mod = _load_lil_eval_kld_module()
    rng = np.random.default_rng(20261224)

    n_pos, k_sup = 64, 128
    # Generate realistic normalized log-probabilities with ~98.8% mass on top-128.
    logits_p = rng.normal(size=(n_pos, 256)) * 2.5
    logits_q = logits_p + rng.normal(size=(n_pos, 256)) * 0.25
    lp_full = logits_p - np.log(np.exp(logits_p).sum(axis=-1, keepdims=True))
    lq_full = logits_q - np.log(np.exp(logits_q).sum(axis=-1, keepdims=True))
    top_idx = np.argsort(-lp_full, axis=-1)[:, :k_sup]
    rows = np.arange(n_pos)[:, None]
    log_p = lp_full[rows, top_idx].astype(np.float32)
    log_q = lq_full[rows, top_idx].astype(np.float32)
    ref_top1 = np.argmax(lp_full, axis=-1).astype(np.int32)
    stu_top1 = np.argmax(lq_full, axis=-1).astype(np.int32)

    pack_docs = [{"doc_name": "d0", "full_doc_ppl": 5.0}]
    ref_suite = {"d0": {"log_q": torch.from_numpy(log_p), "best_id": torch.from_numpy(ref_top1)}}
    stu_suite = {"d0": {"log_q": torch.from_numpy(log_q), "best_id": torch.from_numpy(stu_top1)}}

    lil_res = lil_mod.compute_kl_vs_saved_ref(pack_docs, ref_suite, stu_suite)
    ours = compute_lumped_tail_metrics_from_logprobs(
        log_p.astype(np.float64), log_q.astype(np.float64), ref_top1, stu_top1
    )

    assert math.isclose(ours["kl_lumped"], lil_res["kl_lumped"], rel_tol=1e-12, abs_tol=1e-14)
    assert math.isclose(ours["top1_pct"], lil_res["top1_pct"], rel_tol=1e-12, abs_tol=1e-14)
    assert math.isclose(ours["tv95"], lil_res["tv95"], rel_tol=1e-12, abs_tol=1e-14)

    # Identical distributions must give exact 0.0 KL and 0.0 TV95 and 100.0% Top-1.
    ours_zero = compute_lumped_tail_metrics_from_logprobs(
        log_p.astype(np.float64), log_p.astype(np.float64), ref_top1, ref_top1
    )
    assert ours_zero["kl_lumped"] == 0.0
    assert ours_zero["tv95"] == 0.0
    assert ours_zero["top1_pct"] == 100.0

    # Also verify exact parity of `compute_lumped_tail_metrics_vs_pack_teacher` against literal `eval_kld.py`
    # formula on real `native_1214_mxfp4_flare_tp4.logq.pt` + `ref_1214_eval_pack.pt` if present.
    if DEFAULT_REF_PACK.is_file() and DEFAULT_NATIVE_REF.is_file():
        ref_pack = torch.load(DEFAULT_REF_PACK, map_location="cpu", weights_only=False)
        nat_logq = torch.load(DEFAULT_NATIVE_REF, map_location="cpu", weights_only=False)
        doc0 = ref_pack["2k_prefill_s16"][0]
        dname = doc0["doc_name"]
        entry = nat_logq["2k_prefill_s16"][dname]
        lq_nat = entry["log_q"].double().numpy()
        best_nat = entry["best_id"].numpy()
        gt = doc0["gt_next"].numpy()
        tids = doc0["top_ids"].numpy()
        nll_nat = np.zeros((len(gt),), dtype=np.float64)
        for i in range(len(gt)):
            hits = np.where(tids[i] == gt[i])[0]
            nll_nat[i] = -float(lq_nat[i, hits[0]]) if len(hits) else 30.0
        vs_b200 = compute_lumped_tail_metrics_vs_pack_teacher(doc0, lq_nat, best_nat, nll_nat)

        # Literal `eval_kld.py:eval_doc_explicit_ids` reference calculation.
        p_ref = doc0["top_p"].double().numpy()
        lp_ref = doc0["top_log_p"].double().numpy()
        pt_ref = np.maximum(doc0["p_tail"].double().numpy(), 1e-15)
        lq_c = np.clip(lq_nat, -50.0, 0.0)
        q_c = np.exp(lq_c)
        qt_c = np.maximum(1.0 - q_c.sum(axis=-1), 1e-15)
        ref_kl = float(np.maximum((p_ref * (lp_ref - lq_c)).sum(axis=-1) + pt_ref * (np.log(pt_ref) - np.log(qt_c)), 0.0).mean())
        assert math.isclose(vs_b200["kl_lumped"], ref_kl, rel_tol=1e-12, abs_tol=1e-14)
        assert math.isfinite(vs_b200["kl_lumped"]) and 0.0 <= vs_b200["kl_lumped"] < 0.5
        assert vs_b200["top1_pct"] > 75.0


# ---------------------------------------------------------------------------
# 3. Zero-Floor Identity (Teacher == Student -> Exact 0.0 KL & 100% Top-1)
#    + Streaming vs Window Engine Parity + Post-QAD `qad.dense.*` Overrides
# ---------------------------------------------------------------------------

def test_zero_floor_identity_engine_parity_and_qad_dense_overrides(tmp_path: Path) -> None:
    """Verify exact 0.0 zero-floor KL, streaming==window parity, and post-QAD `qad.dense.*` override loading."""
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    beam_opt = None if torch.cuda.is_available() else 16

    ckpt_dir = _build_full_arch_synthetic_ds41_checkpoint(tmp_path / "ds41_lil_ckpt", seed=6161)
    teacher_eng = MatchedDS41StreamingEngine(ckpt_dir, v3_dir=None, layer_ids=[0, 1, 2, 3], device=dev, tp_size=2)

    docs_prefill = _make_synthetic_lil_pack_from_engine(
        teacher_eng, n_docs=3, seq_len=32, positions_list=[7, 15, 23, 30], k_sup=32, seed=101
    )
    docs_ood = _make_synthetic_lil_pack_from_engine(
        teacher_eng,
        n_docs=4,
        seq_len=32,
        positions_list=[5, 11, 17, 25],
        k_sup=32,
        domains=["prose_paper", "code_python"],
        seed=202,
    )
    # Build synthetic native FLARE TP4 ref matching teacher logprobs (plus slight noise).
    gen = torch.Generator(device="cpu").manual_seed(303)
    native_ref: dict[str, dict[str, dict[str, torch.Tensor]]] = {"2k_prefill_s16": {}}
    for d in docs_prefill:
        native_ref["2k_prefill_s16"][d["doc_name"]] = {
            "log_q": (d["top_log_p"] - 0.01).to(torch.float32),
            "best_id": d["teacher_top1"].to(torch.int32),
        }

    # A. Zero-floor identity check (v3_dir=None) via streaming engine across both suites simultaneously.
    res_zf, stu_lq_zf, tea_lq_zf = evaluate_lil_suites_streaming(
        ckpt_dir,
        {"2k_prefill_s16": docs_prefill, "ood_raw_text": docs_ood},
        v3_dir=None,
        native_ref=native_ref,
        layer_ids=[0, 1, 2, 3],
        device=dev,
        tp_size=2,
        bootstrap_resamples=200,
        seed=42,
    )
    for sname in ("2k_prefill_s16", "ood_raw_text"):
        summ = res_zf["suites"][sname]["summary"]
        assert summ["same_engine_full_vocab"]["kl"] == 0.0
        assert summ["same_engine_full_vocab"]["tv95"] == 0.0
        assert summ["same_engine_full_vocab"]["top1_pct"] == 100.0
        assert summ["same_engine_top128_lumped"]["kl_lumped"] == 0.0
        assert summ["same_engine_top128_lumped"]["tv95"] == 0.0
        assert summ["same_engine_top128_lumped"]["top1_pct"] == 100.0
        # Same-engine teacher vs packed B200 (built from this exact teacher) must be near-zero (< 1e-6)!
        assert summ["teacher_vs_packed_b200_sanity"]["kl_lumped"] < 1e-6
        assert summ["teacher_vs_packed_b200_sanity"]["top1_pct"] == 100.0
    assert "by_domain" in res_zf["suites"]["ood_raw_text"]["summary"]
    assert set(res_zf["suites"]["ood_raw_text"]["summary"]["by_domain"].keys()) == {"code_python", "prose_paper"}
    assert "vs_native_flare_tp4" in res_zf["suites"]["2k_prefill_s16"]["summary"]
    assert torch.equal(
        stu_lq_zf["2k_prefill_s16"][docs_prefill[0]["doc_name"]]["log_q"],
        tea_lq_zf["2k_prefill_s16"][docs_prefill[0]["doc_name"]]["log_q"],
    )

    # B. Build a real v3 PTQ checkpoint, verify streaming == window-engine parity!
    loader = DS41ShardLoader(ckpt_dir)
    ptq_dir = tmp_path / "ptq_v3"
    pcal_ids = torch.randint(0, 256, (6, 24), generator=gen, dtype=torch.int32)
    stage0_capture_calibration(
        loader,
        pcal_ids,
        ptq_dir,
        calib_domains=["code", "math", "chat", "pretrain", "legal", "swe"],
        layer_ids=[0, 1, 2, 3],
        device=dev,
        chunk_windows=2,
        compact_stage0=True,
        resume=False,
    )
    alloc_doc = stage1_allocate_rates(
        ptq_dir / "stage0_cal",
        ptq_dir / "allocation_v3.json",
        layer_ids=[0, 1, 2, 3],
        hidden_size=128,
        moe_inter=128,
        target_bpw=2.445,
        tp_size=2,
        s0_overhead_bpw=0.006713,
        bit_mode=LOCKED_MODE,
    )
    stage2_encode_distributed(
        loader,
        alloc_doc,
        ptq_dir,
        lock_path=DEFAULT_LOCK_PATH,
        stage0_dir=ptq_dir / "stage0_cal",
        calib_inputs=pcal_ids,
        calib_domains=["code", "math", "chat", "pretrain", "legal", "swe"],
        chunk_windows=2,
        layer_ids=[0, 1, 2, 3],
        device=dev,
        tp_size=2,
        sidecar_rank=16,
        bit_mode=LOCKED_MODE,
        arithmetic="half2",
        beam_width=beam_opt,
        resume=False,
    )

    res_ptq_stream, _, _ = evaluate_lil_suites_streaming(
        ckpt_dir,
        {"2k_prefill_s16": docs_prefill},
        v3_dir=ptq_dir,
        native_ref=native_ref,
        layer_ids=[0, 1, 2, 3],
        device=dev,
        tp_size=2,
        bootstrap_resamples=200,
        seed=42,
    )
    student_eng_ptq = MatchedDS41StreamingEngine(ckpt_dir, v3_dir=ptq_dir, layer_ids=[0, 1, 2, 3], device=dev, tp_size=2)
    summ_ptq_win, _, _, _ = evaluate_lil_suite_with_engines(
        teacher_eng,
        student_eng_ptq,
        docs_prefill,
        suite_name="2k_prefill_s16",
        native_ref_suite=native_ref["2k_prefill_s16"],
        bootstrap_resamples=200,
        seed=42,
    )
    summ_ptq_st = res_ptq_stream["suites"]["2k_prefill_s16"]["summary"]
    assert summ_ptq_st["qad_override_layers"] == 0
    assert math.isclose(
        summ_ptq_st["same_engine_full_vocab"]["kl"],
        summ_ptq_win["same_engine_full_vocab"]["kl"],
        rel_tol=1e-5,
        abs_tol=1e-6,
    )
    assert math.isclose(
        summ_ptq_st["same_engine_top128_lumped"]["kl_lumped"],
        summ_ptq_win["same_engine_top128_lumped"]["kl_lumped"],
        rel_tol=1e-5,
        abs_tol=1e-6,
    )

    # C. Inject post-QAD `qad.dense.attn.wo_b.*` and `qad.param.final_norm.weight` overrides into layer-003-rank-0,
    #    confirming the evaluator loads them and changes student logits while leaving teacher untouched.
    r0_last = ptq_dir / "trellismx_v2" / "tp2" / "layer-003-rank-0.safetensors"
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(r0_last), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        for k in sf.keys():
            tensors[k] = sf.get_tensor(k)

    # Perturb attn.wo_b via exact [1, 32] MXFP8 `qad.dense.attn.wo_b.{weight_fp8,scale_e8m0}` + final_norm.
    l3_dense = loader.load_layer_full_dense(3, device="cpu", out_dtype=torch.float32)
    w_ob_perturbed = l3_dense["attn.wo_b"] * 1.35 + 0.05
    q8_ob, s8_ob, _ = quantize_mxfp8_reference(w_ob_perturbed, block_shape=(1, 32))
    tensors["qad.dense.attn.wo_b.weight_fp8"] = q8_ob
    tensors["qad.dense.attn.wo_b.scale_e8m0"] = s8_ob
    tensors["qad.param.final_norm.weight"] = torch.full((128,), 1.25, dtype=torch.float32)
    save_file(tensors, str(r0_last), metadata=meta)

    res_qad_stream, _, _ = evaluate_lil_suites_streaming(
        ckpt_dir,
        {"2k_prefill_s16": docs_prefill},
        v3_dir=ptq_dir,
        native_ref=native_ref,
        layer_ids=[0, 1, 2, 3],
        device=dev,
        tp_size=2,
        bootstrap_resamples=200,
        seed=42,
    )
    summ_qad_st = res_qad_stream["suites"]["2k_prefill_s16"]["summary"]
    assert summ_qad_st["qad_override_layers"] == 1
    assert summ_qad_st["final_norm_overridden"] is True
    # Teacher PPL must remain identical; student KL must measurably reflect the QAD dense + final_norm overrides.
    assert math.isclose(
        summ_qad_st["same_engine_full_vocab"]["teacher_ppl"],
        summ_ptq_st["same_engine_full_vocab"]["teacher_ppl"],
        rel_tol=1e-6,
    )
    assert not math.isclose(
        summ_qad_st["same_engine_full_vocab"]["kl"],
        summ_ptq_st["same_engine_full_vocab"]["kl"],
        rel_tol=1e-4,
        abs_tol=1e-5,
    )

    # Window-mode `MatchedDS41StreamingEngine` must match streaming mode on the post-QAD checkpoint too!
    student_eng_qad = MatchedDS41StreamingEngine(ckpt_dir, v3_dir=ptq_dir, layer_ids=[0, 1, 2, 3], device=dev, tp_size=2)
    summ_qad_win, _, _, _ = evaluate_lil_suite_with_engines(
        teacher_eng,
        student_eng_qad,
        docs_prefill,
        suite_name="2k_prefill_s16",
        native_ref_suite=native_ref["2k_prefill_s16"],
        bootstrap_resamples=200,
        seed=42,
    )
    assert math.isclose(
        summ_qad_st["same_engine_full_vocab"]["kl"],
        summ_qad_win["same_engine_full_vocab"]["kl"],
        rel_tol=1e-5,
        abs_tol=1e-6,
    )
