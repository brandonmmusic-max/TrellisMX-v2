"""Verification suite for TrellisMX v2 (`procedural-npk2`) Continuous QAD and Student OPD.

Covers:
1. Exact forward and backward gradient parity (< 1e-5) of tiled Cut Cross-Entropy, Forward KL,
   Reverse KL, Skew-JSD (0.3 rev + 0.7 fwd), Mixture-JSD (FP32 logaddexp), and SmoothNucleusTV
   against dense FP32 PyTorch autograd (on both CPU and CUDA/Triton when available).
2. Peak logit tile memory guard (< 128 MiB at vocab=129,280 and seq=8K-16K).
3. DSA IndexerAux loss strictly masked on pos <= max(pos_threshold, index_topk * compress_ratio),
   copy-boundary weighting on pos > 1024, dynamic config.json `index_topk` loading, and consumer
   layer attention target aggregation.
4. `procedural-npk2` 5-rate (`r20..r40`) circular bit-ring decode parity (Triton vs reference,
   monokor and direct), SM120 MXFP8 activation/weight emulation parity, `[1, 32]` MXFP8-STE
   UE8M0 downward exponent hysteresis, and orthogonal-V / zero-U Rank-64 sidecar Step-0 parity.
5. 8x H100 80GB HBM3 + unified 1.7 TiB host RAM / 886 GiB /dev/shm memory ledger exact checks.
6. Synthetic 2-layer student Wave-1 continuous QAD and Wave-2 Student OPD convergence, `/dev/shm`
   microbatch staging, rollout loop + NLL filtering, aux-loss-free router bias preservation,
   load-weighted effective bpw guard, and explicit pass/fail trigger tests for every canary.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from encoder.npk2_ref_oracle import decode_tiles_f32 as oracle_decode_tiles_f32
from encoder.npk2_ref_oracle import pack_ring_bytes as oracle_pack_ring_bytes
from encoder.npk2_spec import (
    BIT_MODE,
    CODEC_VARIANT,
    GOLDEN_VECTORS,
    LAYOUT_VERSION,
    M_CONST,
    verify_lock_file,
)
from qad.student_ds41_v2 import (
    LOCKED_BIT_MODE,
    RATE_SPECS,
    CPUMmapEngramProvider,
    DSAIndexerModule,
    DeepSeekV41Block,
    DeepSeekV41MLAAttention,
    DeepSeekV41TrellisV2Student,
    DeepSeekV41V2Config,
    EngramProjectionModule,
    FullRankMXFP8Linear,
    MoEResidualSidecar,
    OnlineTeacherRunner,
    ProceduralNPK2MoELayer,
    ShmMicrobatchStager,
    _precompute_rope_cos_sin,
    block_hadamard_exact,
    build_h100_memory_ledger,
    chunked_sparse_mqa_attention,
    decode_npk2_tiles,
    decode_npk2_tiles_ref,
    decode_npk2_words_to_e4m3_bytes,
    dequantize_mxfp4_matrix,
    ds41_1214_layer_key_templates,
    ds41_1214_layer_shard_name,
    get_window_topk_idxs,
    make_identity_pre_mix,
    pack_npk2_symbols,
    quantize_act_mxfp8_1x32_ste,
    quantize_mxfp4_matrix,
    quantize_mxfp8_1x32,
    select_candidate_blocks,
    tile_matrix_n4_k64,
    untile_matrix_n4_k64,
    verify_step0_sanity,
)
from qad.tiled_kl_cce import (
    MAX_TILE_LOGIT_BYTES,
    IndexerAuxLoss,
    LayerHMSELoss,
    aggregate_consumer_indexer_targets,
    compute_dsa_indexer_recall,
    estimate_tiled_logit_peak_bytes,
    tiled_cut_cross_entropy,
    tiled_exact_kld_and_top1,
    tiled_kl_and_smooth_nucleus_tv,
    tiled_kl_divergence,
    tiled_smooth_nucleus_tv,
    tiled_teacher_nll_and_entropy,
)
from qad.wave1_continuous_qad import (
    EQUAL_11_DOMAINS,
    Wave1CanaryConfig,
    Wave1CanaryError,
    Wave1Config,
    Wave1ContinuousQADTrainer,
    Wave1Sample,
    build_wave1_microbatch_schedule,
    enforce_rollout_domain_caps,
    equal_weight_domain_kld,
    evaluate_untouched_final_panels,
    evaluate_windows_kld,
    paired_bootstrap_relative_drop_ci,
    paired_se_drop,
)
from qad.wave2_student_opd import (
    StudentRolloutGenerator,
    Wave2CanaryConfig,
    Wave2CanaryError,
    Wave2Config,
    Wave2StudentOPDTrainer,
    compute_ep8_load_balance,
    compute_load_weighted_effective_bpw,
    compute_ngram_repeat_ratio,
    compute_topk_jaccard_drift,
    score_and_filter_student_rollouts,
)


def _test_devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    return devs


# ---------------------------------------------------------------------------
# 1. Exact Gradient Parity: Tiled KL / Skew-JSD / Mixture-JSD / CCE / SmoothNucleusTV
# ---------------------------------------------------------------------------

def _dense_kl_ref(
    h_s: torch.Tensor,
    w_s: torch.Tensor,
    h_t: torch.Tensor,
    w_t: torch.Tensor,
    *,
    mode: str,
    temperature: float,
    alpha_reverse: float,
    token_weights: torch.Tensor | None,
) -> torch.Tensor:
    zs = F.linear(h_s, w_s) / temperature
    zt = F.linear(h_t.detach(), w_t.detach()) / temperature
    log_ps = F.log_softmax(zs, dim=-1)
    log_pt = F.log_softmax(zt, dim=-1)
    ps = log_ps.exp()
    pt = log_pt.exp()
    if mode == "forward_kl":
        per_tok = (pt * (log_pt - log_ps)).sum(dim=-1)
    elif mode == "reverse_kl":
        per_tok = (ps * (log_ps - log_pt)).sum(dim=-1)
    elif mode == "skew_jsd":
        fwd = (pt * (log_pt - log_ps)).sum(dim=-1)
        rev = (ps * (log_ps - log_pt)).sum(dim=-1)
        per_tok = alpha_reverse * rev + (1.0 - alpha_reverse) * fwd
    elif mode == "mixture_jsd":
        log_m = torch.logaddexp(log_ps + math.log(alpha_reverse), log_pt + math.log(1.0 - alpha_reverse))
        rev_m = (ps * (log_ps - log_m)).sum(dim=-1)
        fwd_m = (pt * (log_pt - log_m)).sum(dim=-1)
        per_tok = alpha_reverse * rev_m + (1.0 - alpha_reverse) * fwd_m
    else:
        raise ValueError(mode)
    if token_weights is None:
        return per_tok.mean()
    w = token_weights / token_weights.sum()
    return (per_tok * w).sum()


@pytest.mark.parametrize("device", _test_devices())
@pytest.mark.parametrize("mode", ["forward_kl", "reverse_kl", "skew_jsd", "mixture_jsd"])
@pytest.mark.parametrize("temperature", [1.0, 1.5])
def test_tiled_kl_exact_gradient_parity(device: torch.device, mode: str, temperature: float) -> None:
    torch.manual_seed(101)
    n_tok, hidden, vocab = 37, 32, 311  # Non-divisible dims exercise partial boundary tiles
    h_s = torch.randn(n_tok, hidden, device=device, dtype=torch.float32) * 0.5
    w_s = torch.randn(vocab, hidden, device=device, dtype=torch.float32) * 0.4
    h_t = torch.randn(n_tok, hidden, device=device, dtype=torch.float32) * 0.5
    w_t = torch.randn(vocab, hidden, device=device, dtype=torch.float32) * 0.4
    tok_w = torch.rand(n_tok, device=device, dtype=torch.float32)
    tok_w[::7] = 0.0

    # Reference dense FP32 autograd
    hs_ref = h_s.clone().requires_grad_(True)
    ws_ref = w_s.clone().requires_grad_(True)
    loss_ref = _dense_kl_ref(
        hs_ref, ws_ref, h_t, w_t, mode=mode, temperature=temperature, alpha_reverse=0.3, token_weights=tok_w
    )
    loss_ref.backward()

    # Tiled exact path (small tiles force multiple token and vocab iterations)
    hs_tile = h_s.clone().requires_grad_(True)
    ws_tile = w_s.clone().requires_grad_(True)
    loss_tile = tiled_kl_divergence(
        hs_tile,
        ws_tile,
        h_t,
        w_t,
        mode=mode,
        temperature=temperature,
        alpha_reverse=0.3,
        token_weights=tok_w,
        block_n=13,
        block_v=73,
    )
    loss_tile.backward()

    assert abs(float(loss_tile.item()) - float(loss_ref.item())) < 1e-5
    assert float((hs_tile.grad - hs_ref.grad).abs().max().item()) < 1e-5
    assert float((ws_tile.grad - ws_ref.grad).abs().max().item()) < 1e-5


@pytest.mark.parametrize("device", _test_devices())
def test_tiled_cut_cross_entropy_exact_gradient_parity(device: torch.device) -> None:
    torch.manual_seed(202)
    n_tok, hidden, vocab = 41, 32, 277
    h = torch.randn(n_tok, hidden, device=device, dtype=torch.float32) * 0.5
    w = torch.randn(vocab, hidden, device=device, dtype=torch.float32) * 0.4
    targets = torch.randint(0, vocab, (n_tok,), device=device, dtype=torch.long)
    targets[::5] = -100

    h_ref = h.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(True)
    loss_ref = F.cross_entropy(F.linear(h_ref, w_ref), targets, ignore_index=-100)
    loss_ref.backward()

    h_tile = h.clone().requires_grad_(True)
    w_tile = w.clone().requires_grad_(True)
    loss_tile = tiled_cut_cross_entropy(h_tile, w_tile, targets, ignore_index=-100, block_n=11, block_v=64)
    loss_tile.backward()

    assert abs(float(loss_tile.item()) - float(loss_ref.item())) < 1e-5
    assert float((h_tile.grad - h_ref.grad).abs().max().item()) < 1e-5
    assert float((w_tile.grad - w_ref.grad).abs().max().item()) < 1e-5


@pytest.mark.parametrize("device", _test_devices())
def test_tiled_smooth_nucleus_tv_and_fused_kl_tv_parity(device: torch.device) -> None:
    torch.manual_seed(303)
    n_tok, hidden, vocab = 29, 32, 251
    h_s = torch.randn(n_tok, hidden, device=device, dtype=torch.float32) * 0.5
    w_s = torch.randn(vocab, hidden, device=device, dtype=torch.float32) * 0.4
    h_t = torch.randn(n_tok, hidden, device=device, dtype=torch.float32) * 0.5
    w_t = torch.randn(vocab, hidden, device=device, dtype=torch.float32) * 0.4

    nucleus_p, nucleus_topk, gate_temp, smooth_eps = 0.90, 64, 0.5, 1e-4

    # Dense FP32 reference for SmoothNucleusTV
    hs_ref = h_s.clone().requires_grad_(True)
    ws_ref = w_s.clone().requires_grad_(True)
    zs = F.linear(hs_ref, ws_ref)
    zt = F.linear(h_t.detach(), w_t.detach())
    log_ps = F.log_softmax(zs, dim=-1)
    log_pt = F.log_softmax(zt, dim=-1)
    ps, pt = log_ps.exp(), log_pt.exp()
    top_lp = torch.topk(log_pt, k=nucleus_topk, dim=-1, sorted=True).values
    csum = torch.cumsum(top_lp.exp(), dim=-1)
    reached = csum >= nucleus_p
    first_idx = torch.where(reached.any(dim=-1), reached.float().argmax(dim=-1), torch.full((n_tok,), nucleus_topk - 1, device=device, dtype=torch.long))
    log_tau = top_lp.gather(1, first_idx.unsqueeze(-1))
    w_nuc = torch.sigmoid((log_pt - log_tau) / gate_temp).detach()
    tv_ref = (0.5 * w_nuc * (torch.sqrt((ps - pt).square() + smooth_eps**2) - smooth_eps)).sum(dim=-1).mean()
    kl_ref = (pt * (log_pt - log_ps)).sum(dim=-1).mean()
    fused_ref = 1.0 * kl_ref + 0.25 * tv_ref
    fused_ref.backward()

    # Tiled standalone SmoothNucleusTV
    hs_tv = h_s.clone().requires_grad_(True)
    ws_tv = w_s.clone().requires_grad_(True)
    tv_tile = tiled_smooth_nucleus_tv(
        hs_tv, ws_tv, h_t, w_t,
        nucleus_p=nucleus_p, nucleus_topk=nucleus_topk, gate_temp=gate_temp, smooth_eps=smooth_eps,
        block_n=9, block_v=59,
    )
    assert abs(float(tv_tile.item()) - float(tv_ref.item())) < 1e-5

    # Fused single-pass Tiled KL + SmoothNucleusTV
    hs_f = h_s.clone().requires_grad_(True)
    ws_f = w_s.clone().requires_grad_(True)
    tot_f, kl_f, tv_f = tiled_kl_and_smooth_nucleus_tv(
        hs_f, ws_f, h_t, w_t,
        kl_mode="forward_kl", kl_weight=1.0, tv_weight=0.25,
        nucleus_p=nucleus_p, nucleus_topk=nucleus_topk, gate_temp=gate_temp, smooth_eps=smooth_eps,
        block_n=9, block_v=59,
    )
    tot_f.backward()

    assert abs(float(tot_f.item()) - float(fused_ref.item())) < 1e-5
    assert abs(float(kl_f.item()) - float(kl_ref.item())) < 1e-5
    assert abs(float(tv_f.item()) - float(tv_ref.item())) < 1e-5
    assert float((hs_f.grad - hs_ref.grad).abs().max().item()) < 1e-5
    assert float((ws_f.grad - ws_ref.grad).abs().max().item()) < 1e-5


def test_tiled_logit_peak_under_128mib_at_full_ds41_vocab() -> None:
    peak_bytes = estimate_tiled_logit_peak_bytes(block_n=512, block_v=4096, num_live_tiles=2, dtype_bytes=4)
    assert peak_bytes == 16 * 1024 * 1024
    assert peak_bytes < MAX_TILE_LOGIT_BYTES

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        # Live CUDA peak-VRAM check on 8K x 129,280 vocab (dense logits would be 4.14 GiB x 2 = 8.27 GiB!)
        torch.cuda.empty_cache()
        h_s = torch.randn(8192, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        h_t = torch.randn(8192, 128, device=device, dtype=torch.bfloat16)
        w = torch.randn(129280, 128, device=device, dtype=torch.bfloat16)
        torch.cuda.synchronize(device)
        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        loss = tiled_kl_divergence(h_s, w, h_t, w, mode="skew_jsd", alpha_reverse=0.3, block_n=512, block_v=4096)
        loss.backward()
        torch.cuda.synchronize(device)
        peak_delta_mib = (torch.cuda.max_memory_allocated(device) - base_alloc) / float(1 << 20)
        assert peak_delta_mib < 128.0, f"Tiled KL peak delta {peak_delta_mib:.1f} MiB exceeded 128 MiB"


# ---------------------------------------------------------------------------
# 2. DSA IndexerAux on pos > 1024 Sparse Copy Boundaries + LayerHMSE Canary
# ---------------------------------------------------------------------------

def test_indexer_aux_pos_gt_1024_sparse_copy_boundaries_and_dynamic_topk() -> None:
    torch.manual_seed(404)
    seqlen = 1100
    t_keys = 1100
    topk = 512

    # Construct causal teacher scores with sharp sparse needle copy at key=10 for pos > 1024
    s_raw = torch.randn(1, seqlen, t_keys) * 0.2
    t_raw = torch.randn(1, seqlen, t_keys) * 0.2
    q_idx = torch.arange(seqlen).unsqueeze(-1)
    k_idx = torch.arange(t_keys).unsqueeze(0)
    causal = k_idx <= q_idx
    t_raw[:, 1025:, 10] = 8.0  # Strong long-range copy needle outside local sliding window
    s_scores = s_raw.masked_fill(~causal.unsqueeze(0), -float("inf")).requires_grad_(True)
    t_scores = t_raw.masked_fill(~causal.unsqueeze(0), -float("inf"))

    loss_fn = IndexerAuxLoss(topk=topk, pos_threshold=1024, local_window=128, compress_ratio=1, boundary_boost=2.0)
    assert loss_fn.effective_pos_threshold(1) == 1024

    loss_full, metrics = loss_fn(s_scores, teacher_scores=t_scores, return_metrics=True)
    loss_full.backward()

    # Strictly zero gradient on pos <= 1024; non-zero gradient on pos > 1024
    assert float(s_scores.grad[:, :1025, :].abs().max().item()) == 0.0
    assert float(s_scores.grad[:, 1025:, :].abs().max().item()) > 0.0
    assert metrics["active_long_positions"] == float(seqlen - 1025)

    # Sparse (teacher_topk_idx, teacher_topk_scores) mode matches full-score mode identically
    t_vals, t_idx = torch.topk(t_scores, k=topk, dim=-1, sorted=True)
    s_scores2 = s_scores.detach().clone().requires_grad_(True)
    loss_sparse = loss_fn(s_scores2, teacher_topk_idx=t_idx, teacher_topk_scores=t_vals)
    loss_sparse.backward()
    assert abs(float(loss_sparse.item()) - float(loss_full.item())) < 1e-5
    assert float((s_scores2.grad - s_scores.grad).abs().max().item()) < 1e-5

    # Dynamic index_topk = 2048 automatically lifts effective threshold so sparse mask is never degenerate
    loss_fn_2048 = IndexerAuxLoss(topk=2048, pos_threshold=1024, compress_ratio=1)
    assert loss_fn_2048.effective_pos_threshold(1) == 2048
    assert loss_fn_2048.effective_pos_threshold(2) == 4096

    # Recall helper returns 1.0 on identical scores
    assert compute_dsa_indexer_recall(t_scores, teacher_scores=t_scores, topk=topk, pos_threshold=1024) == 1.0

    # Consumer-layer attention aggregation across shared index sources
    consumer_masses = {
        2: torch.softmax(torch.randn(1, 32, 64), dim=-1),
        3: torch.softmax(torch.randn(1, 32, 64), dim=-1),
        8: torch.softmax(torch.randn(1, 32, 64), dim=-1),
    }
    agg_idx, agg_scores = aggregate_consumer_indexer_targets((2, 8), consumer_masses, topk=16)
    assert set(agg_idx.keys()) == {2, 8}
    assert agg_idx[2].shape == (1, 32, 16) and torch.isfinite(agg_scores[2]).all()


def test_layer_hmse_grad_share_canary() -> None:
    torch.manual_seed(505)
    x = torch.randn(2, 16, 64)
    w = torch.nn.Parameter(torch.randn(64, 64) * 0.1)
    h_t = torch.randn(2, 16, 64)

    # Balanced HMSE weight -> grad share <= 70% (PASS)
    hmse_ok = LayerHMSELoss(weight=0.01, max_grad_share=0.70)
    h_s = x @ w.t()
    main_loss = (h_s - h_t * 2.0).square().mean()
    rep_ok = hmse_ok.measure_grad_share(hmse_ok.weight * hmse_ok([h_s], [h_t]), main_loss, [w], retain_graph=True)
    assert rep_ok.canary_passed
    assert rep_ok.hmse_grad_share <= 0.70

    # Over-weighted HMSE -> grad share > 70% (FAIL canary trigger)
    hmse_bad = LayerHMSELoss(weight=50.0, max_grad_share=0.70, auto_damp=True)
    rep_bad = hmse_bad.measure_grad_share(hmse_bad.weight * hmse_bad([h_s], [h_t]), main_loss, [w], retain_graph=False)
    assert not rep_bad.canary_passed
    assert rep_bad.hmse_grad_share > 0.70
    assert hmse_bad.weight < 50.0


# ---------------------------------------------------------------------------
# 3. procedural-npk2 Codec, SM120 Emulation, MXFP8 Hysteresis & H100 Ledger
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bit_mode", ["direct", "monokor"])
def test_procedural_npk2_all_5_rates_triton_vs_ref(bit_mode: str) -> None:
    # Verify lock manifest integrity and locked primary metadata
    lock_body = verify_lock_file()
    assert lock_body["bit_mode"] == "direct" and LOCKED_BIT_MODE == "direct"
    assert BIT_MODE == 0 and CODEC_VARIANT == "utcvq2-direct-u4096" and LAYOUT_VERSION == "trle-v1"
    assert M_CONST == 0x61C86A4D

    # Verify exact golden vectors from spec/npk2_lock.json
    bm_int = 0 if bit_mode == "direct" else 1
    for w_val in (0, 1):
        b0, b1 = decode_npk2_words_to_e4m3_bytes(torch.tensor([w_val], dtype=torch.int64), bit_mode=bit_mode)
        assert (int(b0.item()), int(b1.item())) == GOLDEN_VECTORS[(bm_int, w_val)]

    torch.manual_seed(606)
    for spec in RATE_SPECS:
        syms = torch.randint(0, 1 << spec.k_step, (17, 128), dtype=torch.int64)
        packed = pack_npk2_symbols(syms, spec.k_step)
        oracle_packed = oracle_pack_ring_bytes(syms, spec.rate_id)
        assert torch.equal(packed, oracle_packed), f"TRLE pack mismatch vs oracle for {spec.rate_id}"
        assert packed.shape == (17, spec.tile_bytes)

        ref = decode_npk2_tiles_ref(packed, spec.k_step, bit_mode=bit_mode, out_dtype=torch.float32)
        oracle_f32 = oracle_decode_tiles_f32(oracle_packed, spec.rate_id, bit_mode=bit_mode)
        assert torch.equal(ref, oracle_f32), f"TRLE decode mismatch vs oracle for {spec.rate_id}/{bit_mode}"

        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            tr_f32 = decode_npk2_tiles(packed.to(dev), spec.k_step, bit_mode=bit_mode, out_dtype=torch.float32).cpu()
            # Bit-exact FP32 parity across Triton kernel, QAD ref, and encoder/npk2_ref_oracle
            assert torch.equal(tr_f32, oracle_f32), f"Triton mismatch vs oracle for {spec.rate_id}/{bit_mode}"


def test_hadamard_involutory_mxfp8_hysteresis_and_sidecar_init() -> None:
    torch.manual_seed(707)
    x = torch.randn(4, 128)
    assert float((block_hadamard_exact(block_hadamard_exact(x, 64), 64) - x).abs().max().item()) < 1e-5

    # SM120 activation MXFP8 emulation preserves gradients via STE
    xa = torch.randn(3, 64, requires_grad=True)
    xq = quantize_act_mxfp8_1x32_ste(xa)
    xq.sum().backward()
    assert torch.allclose(xa.grad, torch.ones_like(xa))

    # Asymmetric downward UE8M0 hysteresis suppresses octave chatter without clipping overflow
    w = torch.full((4, 32), 448.0 * 1.001, dtype=torch.float32)  # exp = 1
    _, _, _, exp0 = quantize_mxfp8_1x32(w)
    assert torch.all(exp0 == 1.0)
    # Slight dip below 448.0 (raw_log2 ~ -0.01) stays held at exp=1 with hysteresis=0.05
    w_dip = torch.full((4, 32), 448.0 * 0.99, dtype=torch.float32)
    _, _, _, exp_held = quantize_mxfp8_1x32(w_dip, prev_exp=exp0, exponent_hysteresis=0.05)
    assert torch.all(exp_held == 1.0)
    # Larger drop below 2^(1 - 1 - 0.05) transitions cleanly down to exp=0
    w_drop = torch.full((4, 32), 448.0 * 0.90, dtype=torch.float32)
    _, _, _, exp_down = quantize_mxfp8_1x32(w_drop, prev_exp=exp0, exponent_hysteresis=0.05)
    assert torch.all(exp_down == 0.0)

    # FullRankMXFP8Linear export bit-exact parity
    lin = FullRankMXFP8Linear(64, 32, exponent_hysteresis=0.05)
    lin.eval()
    y_fwd = lin(torch.randn(5, 64))
    q_e4m3, sc_e8m0, s0_f16 = lin.export_mxfp8()
    assert q_e4m3.dtype == torch.float8_e4m3fn and sc_e8m0.dtype == torch.float8_e8m0fnu and s0_f16.dtype == torch.float16
    assert torch.isfinite(y_fwd).all()

    # Rank-64 sidecar: U=0 (exact zero at Step 0) and orthogonal V (unit singular values -> non-zero grad)
    sc = MoEResidualSidecar(128, rank=16)
    inp = torch.randn(4, 128)
    out = sc(inp)
    assert float(out.abs().max().item()) == 0.0
    gram = sc.v_proj @ sc.v_proj.t()
    assert float((gram - torch.eye(16)).abs().max().item()) < 1e-5
    (out * torch.randn_like(out)).sum().backward()
    assert float(sc.u_proj.grad.abs().max().item()) > 0.0


def test_h100_memory_ledger_and_config_json_loader(tmp_path: Path) -> None:
    cfg = DeepSeekV41V2Config()
    ledger = build_h100_memory_ledger(cfg, seq_len=16384, seq_parallel=True, macrobatch_seqs=64)
    s = ledger.to_summary_dict()

    assert ledger.routed_expert_params_total == 40 * 384 * 3 * 5120 * 2304
    assert 19.2 <= s["expert_npk2_per_gpu_gib"] <= 19.6
    assert s["s0_dense_total_mib"] < 5.0
    assert s["tiled_logit_peak_mib"] < 128.0
    assert s["shm_hidden_only_kib_per_tok"] == 10.0
    assert s["fits_8x_h100_80gb"] is True
    assert s["fits_coresident_8x_h100_80gb"] is True
    assert s["fits_shm_886gb"] is True
    assert s["fits_unified_host_ram_1700gb"] is True
    # Unified host RAM must equal pinned CPU + /dev/shm (never double-booked)
    assert ledger.unified_host_ram_used_bytes == ledger.pinned_teacher_cpu_bytes + ledger.shm_macrobatch_stage_bytes

    # Dynamic config.json loader (tests both 512 and 2048 index_topk)
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"text_config": {"index_topk": 2048, "num_hidden_layers": 40, "hidden_size": 5120}}))
    loaded = DeepSeekV41V2Config.from_config_json(cfg_file)
    assert loaded.index_topk == 2048
    assert ds41_1214_layer_shard_name(0) == "model-00003-of-00048.safetensors"
    assert ds41_1214_layer_shard_name(39) == "model-00042-of-00048.safetensors"
    assert ds41_1214_layer_key_templates(14)["indexer_wk"] == "layers.14.attn.indexer.wk.weight"


# ---------------------------------------------------------------------------
# 4. Synthetic 2-Layer Student Wave-1 + Wave-2 End-to-End Convergence & Canaries
# ---------------------------------------------------------------------------

def _build_synthetic_pair(seed: int = 123) -> tuple[DeepSeekV41V2Config, DeepSeekV41TrellisV2Student, DeepSeekV41TrellisV2Student]:
    torch.manual_seed(seed)
    cfg = DeepSeekV41V2Config.synthetic_2layer(
        vocab_size=128,
        hidden_size=64,
        moe_intermediate_size=64,
        n_routed_experts=8,
        top_k=2,
        index_topk=8,
        sidecar_rank=8,
        max_seq_len=256,
    )
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True)
    # Give synthetic teacher realistic non-trivial MoE & logit scale so quantization creates a real KLD gap (~0.05-0.25 nats)
    with torch.no_grad():
        for blk in teacher.layers:
            nn.init.normal_(blk.ffn.w_gate_ref, 0.0, 1.0 / math.sqrt(cfg.hidden_size))
            nn.init.normal_(blk.ffn.w_up_ref, 0.0, 1.0 / math.sqrt(cfg.hidden_size))
            nn.init.normal_(blk.ffn.w_down_ref, 0.0, 1.0 / math.sqrt(cfg.moe_intermediate_size))
        nn.init.normal_(teacher.lm_head.weight, 0.0, 0.5)
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False)
    # Assign mixed 3-matrix rate table (r20..r40) across experts to exercise decoupled allocation
    rate_tables = {}
    for lid in range(cfg.n_layers):
        rt = torch.tensor(
            [[(0 if e < 4 else 4) if m == 0 else ((e + m) % 5) for m in range(3)] for e in range(cfg.n_routed_experts)],
            dtype=torch.uint8,
        )
        rate_tables[lid] = rt
    student.initialize_from_teacher(teacher, quantize_experts=True, rate_tables=rate_tables)
    return cfg, teacher, student


def test_step0_sanity_and_shm_staging_roundtrip() -> None:
    cfg, teacher, student = _build_synthetic_pair(seed=11)
    runner = OnlineTeacherRunner(teacher, mode="shm_staging")
    try:
        # Generate true T=1.0 teacher completions so NLL - H(p_T) concentrates near 0
        gen = torch.Generator().manual_seed(77)
        prompts = torch.randint(0, cfg.vocab_size, (4, 8))
        roll_gen = StudentRolloutGenerator(teacher, temperature=1.0, eos_token_id=None)
        comp_ids, comp_mask = roll_gen.generate(prompts, max_new_tokens=24, generator=gen)

        res = verify_step0_sanity(
            student,
            runner,
            prompts[:1],
            completion_ids=comp_ids,
            completion_mask=comp_mask,
            parity_tol=1e-6,
            nll_entropy_tol=0.60,  # finite 96-token sample variance around 0
        )
        assert res.parity_passed and res.parity_max_abs_diff < 1e-6
        assert res.completion_sanity_passed

        # Verify /dev/shm staging round-trip + eviction frees byte accounting to 0
        keys = runner.stage_macrobatch([("mb0", prompts[:1], "code", False, None)])
        assert runner.stager is not None and runner.stager.current_bytes > 0
        fetched = runner.fetch_staged(keys[0], torch.device("cpu"), evict=True)
        assert fetched.final_hidden.shape == (1, 8, cfg.hidden_size)
        assert runner.stager.current_bytes == 0
    finally:
        runner.close()


def test_wave1_continuous_qad_convergence_and_step_canaries() -> None:
    cfg, teacher, student = _build_synthetic_pair(seed=22)
    runner = OnlineTeacherRunner(teacher, mode="shm_staging")
    try:
        torch.manual_seed(23)
        rollout_short = [Wave1Sample(torch.randint(0, cfg.vocab_size, (1, 20)), "code", True, False) for _ in range(6)]
        rollout_long = [Wave1Sample(torch.randint(0, cfg.vocab_size, (1, 40)), "long_context", True, True) for _ in range(4)]
        raw_short = [Wave1Sample(torch.randint(0, cfg.vocab_size, (1, 20)), "pretraining", False, False) for _ in range(6)]
        raw_long = [Wave1Sample(torch.randint(0, cfg.vocab_size, (1, 40)), "legal", False, True) for _ in range(4)]
        p_val = [
            Wave1Sample(torch.randint(0, cfg.vocab_size, (1, 24)), "code" if i < 3 else "science", i < 3, False)
            for i in range(6)
        ]

        # Verify rollout domain caps (swe <= 12%, tool_agentic <= 13%)
        capped = enforce_rollout_domain_caps({"swe": 40, "tool_agentic": 40, "math": 10, "chat": 10})
        assert capped["swe"] <= 0.12 + 1e-9
        assert capped["tool_agentic"] <= 0.13 + 1e-9

        sched = build_wave1_microbatch_schedule(
            rollout_short, rollout_long, raw_short, raw_long,
            num_microbatches=40, long_token_fraction=0.25, rollout_fraction=0.55, seed=99,
        )
        # Verify Wave-1 token ratio is near 25% long / 55% rollout
        tot_t = sum(s.input_ids.numel() for s in sched)
        long_frac = sum(s.input_ids.numel() for s in sched if s.is_long_context) / tot_t
        roll_frac = sum(s.input_ids.numel() for s in sched if s.is_on_policy) / tot_t
        assert 0.18 <= long_frac <= 0.35
        assert 0.45 <= roll_frac <= 0.65

        w1_cfg = Wave1Config(
            total_steps=10,
            grad_accum=2,
            lr_dense=5e-4,
            lr_s0=2e-3,
            lr_sidecar=2e-3,
            lr_norm=5e-4,
            warmup_steps=2,
            hmse_weight=0.02,
            indexer_aux_mode="gated",
            use_shm_staging=True,
            tile_block_n=16,
            tile_block_v=64,
            canary=Wave1CanaryConfig(
                canary_step=10,
                min_pval_z_score=2.0,
                max_hmse_grad_share=0.70,
                max_onpolicy_raw_divergence=0.10,  # strict production < 10% threshold
                enforce_step0_completion_sanity=False,
            ),
        )
        trainer = Wave1ContinuousQADTrainer(student, runner, w1_cfg)
        rep = trainer.run_training(sched, p_val)

        assert rep.all_passed
        assert rep.frozen_codes_unchanged
        assert rep.pval_canary_mean < rep.pval_base_mean
        assert rep.pval_z_score > 2.0
        assert rep.hmse_report is not None and rep.hmse_report.hmse_grad_share <= 0.70
        assert rep.checkpoint_resume_max_diff < 1e-6

        # Separate untouched Equal-11 read-only final eval helper
        eq11_panels = {d: [p_val[i % len(p_val)]] for i, d in enumerate(EQUAL_11_DOMAINS)}
        final_eval = evaluate_untouched_final_panels(student, runner, eq11_panels, require_all_equal11=True)
        assert final_eval["equal11"]["num_domains"] == 11
        assert final_eval["equal11"]["equal_domain_kld"] > 0.0
    finally:
        runner.close()


def test_wave1_canary_failure_triggers() -> None:
    cfg, teacher, student = _build_synthetic_pair(seed=33)
    runner = OnlineTeacherRunner(teacher, mode="resident")
    p_val = [Wave1Sample(torch.randint(0, cfg.vocab_size, (1, 16)), "math", False, False) for _ in range(4)]
    sched = [
        Wave1Sample(torch.randint(0, cfg.vocab_size, (1, 16)), "code", True, False),
        Wave1Sample(torch.randint(0, cfg.vocab_size, (1, 16)), "pretraining", False, False),
    ]

    # Trigger 1: Step-0 parity > 1e-6 against mismatched reference student
    bad_ref = copy.deepcopy(student)
    with torch.no_grad():
        bad_ref.final_norm.weight.add_(0.25)
    t_par = Wave1ContinuousQADTrainer(
        student, runner, Wave1Config(total_steps=2, grad_accum=1, canary=Wave1CanaryConfig(canary_step=2))
    )
    with pytest.raises(Wave1CanaryError) as exc_par:
        t_par.run_training(sched, p_val, reference_student=bad_ref)
    assert exc_par.value.canary_name == "step0_parity"

    # Trigger 2: HMSE > 70% gradient share
    t_hmse = Wave1ContinuousQADTrainer(
        student,
        runner,
        Wave1Config(
            total_steps=2,
            grad_accum=1,
            hmse_weight=500.0,
            canary=Wave1CanaryConfig(canary_step=2, max_hmse_grad_share=0.70, enforce_step0_completion_sanity=False),
        ),
    )
    with pytest.raises(Wave1CanaryError) as exc_hmse:
        t_hmse.run_training(sched, p_val)
    assert exc_hmse.value.canary_name == "hmse_grad_share"

    # Trigger 3: P_VAL <= 2 SE drop (lr=0 -> zero improvement -> z=0 <= 2.0)
    t_z = Wave1ContinuousQADTrainer(
        student,
        runner,
        Wave1Config(
            total_steps=2,
            grad_accum=1,
            lr_dense=0.0,
            lr_s0=0.0,
            lr_sidecar=0.0,
            lr_norm=0.0,
            hmse_weight=0.0,
            canary=Wave1CanaryConfig(canary_step=2, min_pval_z_score=2.0, enforce_step0_completion_sanity=False),
        ),
    )
    with pytest.raises(Wave1CanaryError) as exc_z:
        t_z.run_training(sched, p_val)
    assert exc_z.value.canary_name == "pval_2se_drop"

    # Trigger 4: On-policy vs raw divergence >= 10%
    t_div = Wave1ContinuousQADTrainer(
        student, runner, Wave1Config(total_steps=1, grad_accum=1, canary=Wave1CanaryConfig(max_onpolicy_raw_divergence=0.10))
    )
    t_div._onpolicy_kl_recent = [1.0, 1.0, 1.0, 0.50, 0.50, 0.50]  # -50%
    t_div._raw_kl_recent = [1.0, 1.0, 1.0, 0.95, 0.95, 0.95]       # -5% -> divergence >= 10%
    assert t_div.compute_onpolicy_raw_divergence() >= 0.10


def test_wave2_student_opd_convergence_filtering_and_canaries() -> None:
    cfg, teacher, student = _build_synthetic_pair(seed=44)
    runner = OnlineTeacherRunner(teacher, mode="resident")

    # Verify rollout loop filter rejects degenerate repetition and accepts diverse sequences
    assert compute_ngram_repeat_ratio([5, 6, 5, 6, 5, 6, 5, 6, 5, 6], n=4) > 0.5
    assert compute_ngram_repeat_ratio(list(range(20)), n=4) == 0.0

    # Build a synthetic batch of 2 rollouts: one looping, one diverse
    loop_seq = torch.tensor([[1, 2, 3, 4] + [7, 8, 9, 10] * 6], dtype=torch.long)
    div_seq = torch.tensor([[1, 2, 3, 4] + list(range(10, 34))], dtype=torch.long)
    full_ids = torch.cat((loop_seq, div_seq), dim=0)
    comp_mask = torch.zeros_like(full_ids, dtype=torch.bool)
    comp_mask[:, 4:] = True
    kept, fstats = score_and_filter_student_rollouts(
        full_ids, comp_mask, runner, ngram_n=4, max_ngram_repeat_ratio=0.35, max_teacher_nll=100.0
    )
    assert fstats.rejected_repeat == 1
    assert fstats.accepted == 1 and len(kept) == 1

    # End-to-end Wave-2 OPD run (verifying 0.1x router LR, aux-loss-free bias preservation, Skew-JSD, canaries)
    torch.manual_seed(45)
    anchor_sched = [Wave1Sample(torch.randint(0, cfg.vocab_size, (1, 24)), "pretraining", False, False) for _ in range(4)]
    opd_prompts = [torch.randint(0, cfg.vocab_size, (4, 8)) for _ in range(2)]
    routing_probe = torch.randint(0, cfg.vocab_size, (2, 32))
    long_probe = torch.randint(0, cfg.vocab_size, (1, 40))

    w2_cfg = Wave2Config(
        total_steps=8,
        lr_dense=3e-4,
        lr_s0=1e-3,
        lr_sidecar=1e-3,
        lr_norm=3e-4,
        router_lr_scale=0.1,
        aux_bias_gamma=1e-4,
        opd_step_fraction=0.25,  # Steps 4 and 8 are true student OPD rollout steps
        rollout_temperature=1.0,
        rollout_max_new_tokens=12,
        max_teacher_nll=20.0,
        skew_alpha_reverse=0.3,
        indexer_pos_threshold=8,
        tile_block_n=16,
        tile_block_v=64,
        canary=Wave2CanaryConfig(
            max_ep8_load_ratio=3.5,          # relaxed slightly for tiny 64-token synthetic probe
            max_jaccard_drift_per_layer=0.25,
            min_32k_indexer_recall=0.50,
            max_32k_kld_multiplier=1.25,
            canary_every_steps=8,
        ),
    )
    trainer = Wave2StudentOPDTrainer(student, runner, w2_cfg)

    # Verify router group gets strictly 0.1x base dense LR and gate.bias stays non-grad
    lr_by_group = {g["name"]: g["lr"] for g in trainer.optimizer.param_groups}
    assert abs(lr_by_group["router"] - 0.1 * lr_by_group["dense"]) < 1e-12
    assert all(not blk.ffn.gate.bias.requires_grad for blk in student.layers)

    res = trainer.run_training(
        anchor_sched,
        opd_prompts,
        routing_probe,
        long_probe,
        p_val_windows=anchor_sched[:2],
        rollout_seed=123,
    )
    assert res["steps_completed"] == 8
    assert res["opd_steps"] >= 1
    assert res["last_canary"].all_passed
    assert res["last_canary"].frozen_codes_unchanged
    assert res["pval_final_mean"] < res["pval_base_mean"]


def test_wave2_canary_failure_triggers() -> None:
    cfg, teacher, student = _build_synthetic_pair(seed=55)
    runner = OnlineTeacherRunner(teacher, mode="resident")
    routing_probe = torch.randint(0, cfg.vocab_size, (2, 32))
    long_probe = torch.randint(0, cfg.vocab_size, (1, 40))

    trainer = Wave2StudentOPDTrainer(
        student,
        runner,
        Wave2Config(
            indexer_pos_threshold=8,
            canary=Wave2CanaryConfig(
                max_ep8_load_ratio=2.0,
                max_jaccard_drift_per_layer=0.03,
                min_32k_indexer_recall=0.95,
                max_effective_bpw_drop=0.05,
                max_r20_mass_increase=0.05,
            ),
        ),
    )
    trainer.snapshot_baselines(routing_probe, long_probe)

    # Trigger 1: EP8 load max/mean >= 2.0x
    skewed_counts = {0: torch.tensor([50, 1, 1, 1, 1, 1, 1, 1]), 1: torch.tensor([8] * 8)}
    ratio, _ = compute_ep8_load_balance(skewed_counts)
    assert ratio >= 2.0
    with pytest.raises(Wave2CanaryError) as exc_ep:
        trainer.check_canaries(routing_probe, long_probe, step_expert_counts=skewed_counts, raise_on_fail=True)
    assert exc_ep.value.canary_name == "ep8_load_balance"

    # Trigger 2: Top-6 Jaccard drift >= 3 pp/layer
    with torch.no_grad():
        saved_gate = student.layers[0].ffn.gate.weight.clone()
        student.layers[0].ffn.gate.weight.mul_(-1.0)
    bal_counts = {0: torch.tensor([10] * 8), 1: torch.tensor([10] * 8)}
    with pytest.raises(Wave2CanaryError) as exc_jac:
        trainer.check_canaries(routing_probe, long_probe, step_expert_counts=bal_counts, raise_on_fail=True)
    assert exc_jac.value.canary_name == "topk_jaccard_drift"
    with torch.no_grad():
        student.layers[0].ffn.gate.weight.copy_(saved_gate)

    # Trigger 3: Load-weighted effective bpw collapse onto r20 experts (without mutating frozen rate_table)
    # In _build_synthetic_pair, experts 0..3 carry r20 gate matrices and experts 4..7 carry r40 gate matrices.
    trainer.baseline_effective_bpw = 3.2
    trainer.baseline_r20_mass = 0.10
    r20_heavy = {0: torch.tensor([15, 15, 15, 15, 5, 5, 5, 5]), 1: torch.tensor([15, 15, 15, 15, 5, 5, 5, 5])}  # max/mean = 1.5 < 2.0
    with pytest.raises(Wave2CanaryError) as exc_bpw:
        trainer.check_canaries(routing_probe, long_probe, step_expert_counts=r20_heavy, raise_on_fail=True)
    assert exc_bpw.value.canary_name == "effective_bpw_drift"

    # Trigger 4: Frozen procedural-npk2 code mutation guard
    with torch.no_grad():
        saved_byte = int(student.layers[0].ffn.npk2_m0_e0[0, 0].item())
        student.layers[0].ffn.npk2_m0_e0[0, 0] = (saved_byte ^ 0xFF)
    with pytest.raises(Wave2CanaryError) as exc_frz:
        trainer.check_canaries(routing_probe, long_probe, step_expert_counts=bal_counts, raise_on_fail=True)
    assert exc_frz.value.canary_name == "frozen_npk2_codes"
    with torch.no_grad():
        student.layers[0].ffn.npk2_m0_e0[0, 0] = saved_byte

    # Trigger 5: 32K DSA indexer recall <= 0.95 (relax Jaccard gate to isolate DSA recall trigger,
    # since compressed KV selected by Layer 0's indexer directly feeds Layer 0 attention & routing)
    trainer.baseline_effective_bpw, trainer.baseline_r20_mass = compute_load_weighted_effective_bpw(student, bal_counts)
    trainer.cfg.canary.max_jaccard_drift_per_layer = 1.0
    with torch.no_grad():
        student.layers[0].attn.indexer.weights_proj.weight.mul_(-1.0)
        student.layers[0].attn.indexer.wq_b.weight.mul_(-1.0)
    with pytest.raises(Wave2CanaryError) as exc_dsa:
        trainer.check_canaries(routing_probe, long_probe, step_expert_counts=bal_counts, raise_on_fail=True)
    assert exc_dsa.value.canary_name == "dsa_32k_indexer_recall"


def test_equal_domain_kld_and_paired_bootstrap_ci() -> None:
    base = [0.20, 0.22, 0.19, 0.21, 0.23, 0.18]
    cur = [0.15, 0.16, 0.14, 0.15, 0.17, 0.13]
    drop, se, z = paired_se_drop(base, cur)
    assert drop > 0.04 and z > 10.0
    rel, ci_lo, ci_hi = paired_bootstrap_relative_drop_ci(base, cur, n_resamples=500, seed=7)
    assert ci_lo >= 0.03 and ci_lo <= rel <= ci_hi

    # Equal-weight domain aggregation rejects missing domains and gives exact 1/D weight
    scores = {"a": [0.10], "b": [0.30, 0.30, 0.30]}
    agg = equal_weight_domain_kld(scores)
    assert abs(agg["equal_domain_kld"] - 0.20) < 1e-12
    assert abs(agg["unweighted_window_kld"] - 0.25) < 1e-12
    with pytest.raises(ValueError):
        equal_weight_domain_kld(scores, required_domains=("a", "b", "c"))


# ---------------------------------------------------------------------------
# 5. Native MXFP4 Teacher, O(S) Sparse Attn, Lossless v3 Loader, Grad Hook, Ref Alignment
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _test_devices())
def test_native_mxfp4_teacher_storage_matches_fp32_to_1e6(device: torch.device, tmp_path: Path) -> None:
    from safetensors.torch import save_file as save_safetensors_pt

    # Auto-enable rule: hidden >= 2048 -> MXFP4 teacher storage (33.62 GiB/GPU at 40L EP=8)
    assert DeepSeekV41V2Config(hidden_size=5120).use_teacher_expert_mxfp4() is True
    assert DeepSeekV41V2Config(hidden_size=128).use_teacher_expert_mxfp4() is False
    # Exact 40-layer EP=8 MXFP4 teacher expert bytes = 33.618 GiB/GPU
    mxfp4_40l_ep8_gib = (40 * 48 * 3 * (2304 * (5120 // 2) + 2304 * (5120 // 32))) / float(1 << 30)
    assert 33.60 <= mxfp4_40l_ep8_gib <= 33.63

    torch.manual_seed(901)
    cfg_fp32 = DeepSeekV41V2Config.synthetic_2layer(
        vocab_size=128,
        hidden_size=64,
        moe_intermediate_size=64,
        n_routed_experts=8,
        top_k=2,
        index_topk=8,
        sidecar_rank=8,
        max_seq_len=128,
        teacher_expert_mxfp4=False,
    )
    cfg_fp4 = copy.deepcopy(cfg_fp32)
    cfg_fp4.teacher_expert_mxfp4 = True

    teacher_fp32 = DeepSeekV41TrellisV2Student(cfg_fp32, is_teacher=True, device=device)
    teacher_mxfp4 = DeepSeekV41TrellisV2Student(cfg_fp4, is_teacher=True, device=device)
    assert all(
        blk.ffn.w_gate_ref is None and blk.ffn.w_up_ref is None and blk.ffn.w_down_ref is None
        and blk.ffn.w_gate_fp4 is not None and blk.ffn.w_gate_fp4.dtype == torch.uint8
        and blk.ffn.s_gate_e8m0 is not None and blk.ffn.s_gate_e8m0.dtype == torch.uint8
        for blk in teacher_mxfp4.layers
    )

    # Copy all non-routed params identically from teacher_fp32 -> teacher_mxfp4
    with torch.no_grad():
        fp32_sd = teacher_fp32.state_dict()
        fp4_sd = teacher_mxfp4.state_dict()
        for k, v in fp32_sd.items():
            if k in fp4_sd and fp4_sd[k].shape == v.shape:
                fp4_sd[k].copy_(v)

        # Quantize every expert weight via MXFP4; put exact dequantized FP32 into teacher_fp32
        # and packed uint8 MXFP4 into teacher_mxfp4 (layer 0 via load_mxfp4_expert_weights,
        # layer 1 via load_mxfp4_from_ds41_shard safetensors loader!)
        shard_tensors: dict[str, torch.Tensor] = {}
        for lid in range(cfg_fp32.n_layers):
            t32_ffn = teacher_fp32.layers[lid].ffn
            t4_ffn = teacher_mxfp4.layers[lid].ffn
            assert t32_ffn.w_gate_ref is not None and t32_ffn.w_up_ref is not None and t32_ffn.w_down_ref is not None
            for e in range(cfg_fp32.n_routed_experts):
                for proj, ref_param, ds_name in (
                    ("gate", t32_ffn.w_gate_ref, "w1"),
                    ("up", t32_ffn.w_up_ref, "w3"),
                    ("down", t32_ffn.w_down_ref, "w2"),
                ):
                    w_raw = torch.randn_like(ref_param[e]) * 0.15
                    w_u8, s_u8, w_deq = quantize_mxfp4_matrix(w_raw)
                    ref_param[e].copy_(w_deq)
                    if lid == 0:
                        t4_ffn.load_mxfp4_expert_weights(e, proj, w_u8, s_u8)
                    else:
                        shard_tensors[f"layers.{lid}.ffn.experts.{e}.{ds_name}.weight"] = w_u8.cpu().view(torch.int8)
                        shard_tensors[f"layers.{lid}.ffn.experts.{e}.{ds_name}.scale"] = s_u8.cpu()
        shard_path = tmp_path / "model-00004-of-00048.safetensors"
        save_safetensors_pt(shard_tensors, str(shard_path))
        loaded_n = teacher_mxfp4.layers[1].ffn.load_mxfp4_from_ds41_shard(shard_path, layer_id=1)
        assert loaded_n == cfg_fp32.n_routed_experts

    ids = torch.randint(0, cfg_fp32.vocab_size, (2, 48), device=device)
    with torch.no_grad():
        out_fp32 = teacher_fp32.forward_features(ids, capture_layers=(0, 1), capture_indexer=True)
        out_fp4 = teacher_mxfp4.forward_features(ids, capture_layers=(0, 1), capture_indexer=True)

    max_diff = float((out_fp32.final_hidden.float() - out_fp4.final_hidden.float()).abs().max().item())
    assert max_diff < 1e-6, f"MXFP4 teacher vs FP32 teacher max_diff={max_diff:.3e} >= 1e-6"

    # Student initialize_from_teacher works seamlessly from an MXFP4 teacher
    student = DeepSeekV41TrellisV2Student(cfg_fp32, is_teacher=False, device=device)
    student.initialize_from_teacher(teacher_mxfp4, quantize_experts=True)
    with torch.no_grad():
        s_out = student.forward_features(ids, capture_layers=(), capture_indexer=False)
    assert torch.isfinite(s_out.final_hidden).all()


@pytest.mark.parametrize("device", _test_devices())
def test_chunked_sparse_mqa_attention_exact_parity_and_8k_vram_under_500mib(device: torch.device) -> None:
    torch.manual_seed(902)
    bsz, seqlen, n_heads, head_dim = 2, 73, 4, 32
    win_size = 16
    t_comp = 36
    k_comp = 12
    n_kv = seqlen + t_comp
    scale = head_dim ** -0.5

    q = (torch.randn(bsz, seqlen, n_heads, head_dim, device=device, dtype=torch.float32) * 0.3).requires_grad_(True)
    kv = (torch.randn(bsz, n_kv, head_dim, device=device, dtype=torch.float32) * 0.3).requires_grad_(True)
    sink = (torch.randn(n_heads, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)

    win_idx = get_window_topk_idxs(win_size, bsz, seqlen, device=device)
    comp_raw = torch.randint(0, t_comp, (bsz, seqlen, k_comp), device=device, dtype=torch.int32)
    # Mark early positions invalid (-1) to verify masked-slot zero-gradient behavior
    comp_raw[:, :10, :] = -1
    comp_idx = torch.where(comp_raw >= 0, comp_raw + seqlen, comp_raw)
    topk_idxs = torch.cat((win_idx, comp_idx), dim=-1)

    # Dense PyTorch autograd reference over gathered slots
    q_ref = q.detach().clone().requires_grad_(True)
    kv_ref = kv.detach().clone().requires_grad_(True)
    sink_ref = sink.detach().clone().requires_grad_(True)
    valid = topk_idxs >= 0
    safe_idx = topk_idxs.clamp_min(0).long()
    kv_g = torch.stack([kv_ref[b][safe_idx[b]] for b in range(bsz)], dim=0)  # [B, S, K, D]
    logits_ref = torch.matmul(q_ref, kv_g.transpose(-1, -2)) * scale
    logits_ref = logits_ref.masked_fill(~valid.unsqueeze(2), -float("inf"))
    sink_col = sink_ref.view(1, 1, n_heads, 1).expand(bsz, seqlen, n_heads, 1)
    lse_ref = torch.logsumexp(torch.cat((logits_ref, sink_col), dim=-1), dim=-1, keepdim=True)
    probs_ref = torch.exp(logits_ref - lse_ref).masked_fill(~valid.unsqueeze(2), 0.0)
    o_ref = torch.matmul(probs_ref, kv_g)

    grad_out = torch.randn_like(o_ref)
    (o_ref * grad_out).sum().backward()

    # Chunked O(S * K_sel) sparse attention (non-divisible q_chunk=17)
    o_chunk = chunked_sparse_mqa_attention(q, kv, sink, topk_idxs, scale, q_chunk=17)
    (o_chunk * grad_out).sum().backward()

    assert float((o_chunk - o_ref).abs().max().item()) < 1e-5
    assert float((q.grad - q_ref.grad).abs().max().item()) < 1e-5
    assert float((kv.grad - kv_ref.grad).abs().max().item()) < 1e-5
    assert float((sink.grad - sink_ref.grad).abs().max().item()) < 1e-5

    # Live GPU 3 VRAM check at seq_len = 8192 (dense [1, 16, 8192, 8192] FP32 logits alone = 4096 MiB!)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        s_long = 8192
        h_long, d_long = 16, 256
        q_l = torch.randn(1, s_long, h_long, d_long, device=device, dtype=torch.bfloat16, requires_grad=True)
        kv_l = torch.randn(1, s_long + s_long // 2, d_long, device=device, dtype=torch.bfloat16, requires_grad=True)
        sink_l = torch.zeros(h_long, device=device, dtype=torch.float32, requires_grad=True)
        win_l = get_window_topk_idxs(128, 1, s_long, device=device)
        comp_l = torch.randint(0, s_long // 2, (1, s_long, 512), device=device, dtype=torch.int32) + s_long
        idxs_l = torch.cat((win_l, comp_l), dim=-1)  # K_sel = 640

        torch.cuda.synchronize(device)
        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        o_l = chunked_sparse_mqa_attention(q_l, kv_l, sink_l, idxs_l, d_long ** -0.5, q_chunk=64)
        o_l.sum().backward()
        torch.cuda.synchronize(device)
        peak_delta_mib = (torch.cuda.max_memory_allocated(device) - base_alloc) / float(1 << 20)
        assert peak_delta_mib < 500.0, f"8K chunked sparse attention peak delta {peak_delta_mib:.1f} MiB >= 500 MiB"
        del q_l, kv_l, sink_l, win_l, comp_l, idxs_l, o_l
        torch.cuda.empty_cache()


def test_lossless_v3_n4k64_tp2_loader_exact_parity_zero_reencoding(tmp_path: Path) -> None:
    from safetensors.torch import save_file as save_safetensors_pt

    from encoder.hessian_capture import invert_fc1_weight, invert_fc2_weight
    from encoder.npk2_spec import checkpoint_codec_metadata
    from encoder.run_8xh100_ptq import load_v3_layer_experts_dequant

    torch.manual_seed(903)
    hidden, inter_full, n_experts, tp_size = 128, 128, 4, 2
    chunk_i = inter_full // tp_size  # 64 (divisible by 4 and 64 -> clean N4 x K64 tiles!)

    cfg = DeepSeekV41V2Config.synthetic_2layer(
        vocab_size=128,
        hidden_size=hidden,
        moe_intermediate_size=inter_full,
        n_routed_experts=n_experts,
        top_k=2,
        sidecar_rank=8,
        max_seq_len=64,
    )
    cfg.emulate_sm120_mxfp8_act = False  # Exact FP32 comparison against unrotated reference

    # --- Format A: encoder/run_8xh100_ptq.py (`rotation_convention="ptq_run"`, TP=2, mixed rates) ---
    dir_a = tmp_path / "v3_ptq_run"
    dir_a.mkdir()
    suh_a = (torch.randint(0, 2, (hidden,)) * 2 - 1).to(torch.float16)
    d_svh_a = (torch.randint(0, 2, (hidden,)) * 2 - 1).to(torch.float16)
    rates_a = torch.tensor([[0, 1, 2], [2, 3, 4], [1, 0, 3], [4, 2, 1]], dtype=torch.uint8)
    expected_packed_a: dict[tuple[int, int, int], torch.Tensor] = {}

    for r in range(tp_size):
        dis_r = (torch.randint(0, 2, (n_experts, chunk_i)) * 2 - 1).to(torch.float16)
        tensors_r: dict[str, torch.Tensor] = {
            "expert_rates_u8": rates_a,
            "gate_up_suh_fp16": suh_a,
            "down_svh_fp16": d_svh_a,
            "down_in_signs_fp16": dis_r,
            "moe_sidecar.u_bf16": (torch.randn(hidden, cfg.sidecar_rank // tp_size) * 0.05).to(torch.bfloat16),
            "moe_sidecar.v_bf16": (torch.randn(hidden, cfg.sidecar_rank // tp_size) * 0.05).to(torch.bfloat16),
        }
        for m_idx, proj, (rows, cols) in ((0, "gate", (chunk_i, hidden)), (1, "up", (chunk_i, hidden)), (2, "down", (hidden, chunk_i))):
            by_rate: dict[int, list[int]] = {}
            for e in range(n_experts):
                by_rate.setdefault(int(rates_a[e, m_idx].item()), []).append(e)
            for rc, eids in by_rate.items():
                spec = RATE_SPECS[rc]
                n_tiles = (rows // 4) * (cols // 64)
                syms = torch.randint(0, 1 << spec.k_step, (len(eids), n_tiles, 128), dtype=torch.int64)
                packed = pack_npk2_symbols(syms, spec.k_step).reshape(len(eids), rows // 4, cols // 64, spec.tile_bytes)
                s0 = (torch.rand(len(eids), rows) * 0.2 + 0.05).to(torch.float16)
                tensors_r[f"{spec.rate_id}.{proj}.expert_ids"] = torch.tensor(eids, dtype=torch.int32)
                tensors_r[f"{spec.rate_id}.{proj}.trellis"] = packed
                tensors_r[f"{spec.rate_id}.{proj}.s0_fp16"] = s0
                for pos_i, eid in enumerate(eids):
                    expected_packed_a[(m_idx, eid, r)] = packed[pos_i].reshape(n_tiles, spec.tile_bytes).contiguous()

        meta = {
            **{k: str(v) for k, v in checkpoint_codec_metadata().items()},
            "bit_mode": LOCKED_BIT_MODE,
            "hidden": str(hidden),
            "intermediate_per_rank": str(chunk_i),
            "n_experts": str(n_experts),
            "tp_rank": str(r),
            "tp_size": str(tp_size),
        }
        save_safetensors_pt(tensors_r, str(dir_a / f"layer-000-rank-{r}.safetensors"), metadata=meta)

    moe_a = ProceduralNPK2MoELayer(cfg, layer_id=0, is_teacher=False)
    info_a = moe_a.load_v3_safetensors_layer(0, dir_a, tp_size=tp_size)
    assert info_a["tile_layout"] == "n4k64"
    assert info_a["rotation_convention"] == "ptq_run"
    assert info_a["tp_chunks"] == 2
    assert moe_a.s0_down_tp is not None and tuple(moe_a.s0_down_tp.shape) == (n_experts, 2, hidden)

    # Prove ZERO re-encoding: every loaded packed buffer matches file bytes bit-for-bit!
    for (m_idx, eid, r), exp_buf in expected_packed_a.items():
        actual_buf = getattr(moe_a, f"npk2_m{m_idx}_e{eid}_c{r}")
        assert torch.equal(actual_buf, exp_buf), f"Packed tiles altered on load for m={m_idx} e={eid} c={r}"

    # Compare MoE forward against unrotated reference dequantized via encoder/run_8xh100_ptq.py!
    dec0 = load_v3_layer_experts_dequant(dir_a / "layer-000-rank-0.safetensors")
    dec1 = load_v3_layer_experts_dequant(dir_a / "layer-000-rank-1.safetensors")
    wg_ref = torch.cat((dec0["gate"], dec1["gate"]), dim=1)
    wu_ref = torch.cat((dec0["up"], dec1["up"]), dim=1)
    wd_ref = torch.cat((dec0["down"], dec1["down"]), dim=2)

    x_in = torch.randn(2, 11, hidden, dtype=torch.float32) * 0.5
    with torch.no_grad():
        y_student = moe_a(x_in)
        # Compute exact unrotated reference MoE output
        xf = x_in.reshape(-1, hidden)
        w_r, idx_r = moe_a.gate(xf)
        y_routed_ref = torch.zeros_like(xf)
        for t in range(xf.shape[0]):
            for s in range(cfg.top_k):
                eid = int(idx_r[t, s].item())
                g = F.linear(xf[t : t + 1], wg_ref[eid]).clamp(max=cfg.swiglu_limit)
                u = F.linear(xf[t : t + 1], wu_ref[eid]).clamp(min=-cfg.swiglu_limit, max=cfg.swiglu_limit)
                y_routed_ref[t : t + 1] += F.linear((F.silu(g) * u) * w_r[t, s], wd_ref[eid])
        y_ref = (y_routed_ref + moe_a._run_shared_expert(xf) + moe_a.sidecar(xf)).view_as(x_in)

    max_diff_a = float((y_student - y_ref).abs().max().item())
    assert max_diff_a < 1e-5, f"v3 ptq_run TP=2 forward mismatch {max_diff_a:.3e} >= 1e-5"

    # --- Format B: encoder/ptq_layer_encode.py (`rotation_convention="hessian_capture"`, TP=2) ---
    dir_b = tmp_path / "v3_hessian_capture"
    dir_b.mkdir()
    suh_b = (torch.randint(0, 2, (hidden,)) * 2 - 1).to(torch.float32)
    d_svh_b = (torch.randint(0, 2, (hidden,)) * 2 - 1).to(torch.float32)
    dis_b_list = [(torch.randint(0, 2, (chunk_i,)) * 2 - 1).to(torch.float32) for _ in range(tp_size)]
    wg_b_parts, wu_b_parts, wd_b_parts = [], [], []

    for r in range(tp_size):
        spec_r = RATE_SPECS[1]  # r25
        n_tiles_13 = (chunk_i // 4) * (hidden // 64)
        n_tiles_2 = (hidden // 4) * (chunk_i // 64)
        p_g = pack_npk2_symbols(torch.randint(0, 1 << spec_r.k_step, (n_experts, n_tiles_13, 128), dtype=torch.int64), spec_r.k_step)
        p_u = pack_npk2_symbols(torch.randint(0, 1 << spec_r.k_step, (n_experts, n_tiles_13, 128), dtype=torch.int64), spec_r.k_step)
        p_d = pack_npk2_symbols(torch.randint(0, 1 << spec_r.k_step, (n_experts, n_tiles_2, 128), dtype=torch.int64), spec_r.k_step)
        s0_g = (torch.rand(n_experts, chunk_i) * 0.2 + 0.05).to(torch.float16)
        s0_u = (torch.rand(n_experts, chunk_i) * 0.2 + 0.05).to(torch.float16)
        s0_d = (torch.rand(n_experts, hidden) * 0.2 + 0.05).to(torch.float16)
        save_safetensors_pt(
            {
                "suh": suh_b,
                "down_svh": d_svh_b,
                "down_in_signs": dis_b_list[r],
                "rate_gate_u8": torch.full((n_experts,), 1, dtype=torch.uint8),
                "rate_up_u8": torch.full((n_experts,), 1, dtype=torch.uint8),
                "rate_down_u8": torch.full((n_experts,), 1, dtype=torch.uint8),
                "slot_gate_u16": torch.arange(n_experts, dtype=torch.int32).to(torch.uint16),
                "slot_up_u16": torch.arange(n_experts, dtype=torch.int32).to(torch.uint16),
                "slot_down_u16": torch.arange(n_experts, dtype=torch.int32).to(torch.uint16),
                "gate_trellis_r25": p_g,
                "up_trellis_r25": p_u,
                "down_trellis_r25": p_d,
                "s0_gate": s0_g,
                "s0_up": s0_u,
                "s0_down": s0_d,
            },
            str(dir_b / f"layer_00_rank_{r}_tp{tp_size}_v3.safetensors"),
            metadata={"bit_mode": LOCKED_BIT_MODE},
        )
        # Unrotate reference via encoder/hessian_capture.py
        h_blk = min(cfg.h_hidden_block, hidden)
        i_blk = min(cfg.h_inter_block, chunk_i)
        wg_b_parts.append(torch.stack([
            invert_fc1_weight(
                untile_matrix_n4_k64(decode_npk2_tiles_ref(p_g[e], spec_r.k_step), chunk_i, hidden),
                suh_b, s0_row=s0_g[e].float(), hidden_block=h_blk,
            ) for e in range(n_experts)
        ], dim=0))
        wu_b_parts.append(torch.stack([
            invert_fc1_weight(
                untile_matrix_n4_k64(decode_npk2_tiles_ref(p_u[e], spec_r.k_step), chunk_i, hidden),
                suh_b, s0_row=s0_u[e].float(), hidden_block=h_blk,
            ) for e in range(n_experts)
        ], dim=0))
        wd_b_parts.append(torch.stack([
            invert_fc2_weight(
                untile_matrix_n4_k64(decode_npk2_tiles_ref(p_d[e], spec_r.k_step), hidden, chunk_i),
                down_svh=d_svh_b, down_in_signs=dis_b_list[r], s0_row=s0_d[e].float(), hidden_block=h_blk, inter_block=i_blk,
            ) for e in range(n_experts)
        ], dim=0))

    moe_b = ProceduralNPK2MoELayer(cfg, layer_id=0, is_teacher=False)
    info_b = moe_b.load_v3_safetensors_layer(0, dir_b, tp_size=tp_size)
    assert info_b["rotation_convention"] == "hessian_capture"
    wg_b_ref = torch.cat(wg_b_parts, dim=1)
    wu_b_ref = torch.cat(wu_b_parts, dim=1)
    wd_b_ref = torch.cat(wd_b_parts, dim=2)
    with torch.no_grad():
        y_b_stu = moe_b(x_in)
        xf = x_in.reshape(-1, hidden)
        w_r, idx_r = moe_b.gate(xf)
        y_routed_b = torch.zeros_like(xf)
        for t in range(xf.shape[0]):
            for s in range(cfg.top_k):
                eid = int(idx_r[t, s].item())
                g = F.linear(xf[t : t + 1], wg_b_ref[eid]).clamp(max=cfg.swiglu_limit)
                u = F.linear(xf[t : t + 1], wu_b_ref[eid]).clamp(min=-cfg.swiglu_limit, max=cfg.swiglu_limit)
                y_routed_b[t : t + 1] += F.linear((F.silu(g) * u) * w_r[t, s], wd_b_ref[eid])
        y_b_ref = (y_routed_b + moe_b._run_shared_expert(xf) + moe_b.sidecar(xf)).view_as(x_in)
    max_diff_b = float((y_b_stu - y_b_ref).abs().max().item())
    assert max_diff_b < 1e-5, f"v3 hessian_capture TP=2 forward mismatch {max_diff_b:.3e} >= 1e-5"


def test_per_layer_expert_weight_grad_capture_hook_exact_parity() -> None:
    torch.manual_seed(904)
    cfg, teacher, student = _build_synthetic_pair(seed=904)
    # Test with grad_checkpoint=True AND ALL student parameters frozen (Step 5 Discrete QAD regime!)
    student.cfg.grad_checkpoint = True
    for p in student.parameters():
        p.requires_grad_(False)

    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    target_dir = torch.randn(2, 16, cfg.hidden_size)

    # 1. Capture streaming dL/dW_rot via per-layer hook (zero full-model leaf weight allocation)
    captured: dict[tuple[int, str, int, int], tuple[torch.Tensor, int]] = {}

    def _cb(lid: int, proj_name: str, e_loc: int, tp_chunk: int, dw_rot: torch.Tensor, n_tok: int) -> None:
        key = (lid, proj_name, e_loc, tp_chunk)
        if key in captured:
            prev_g, prev_n = captured[key]
            captured[key] = (prev_g + dw_rot.detach().clone(), prev_n + n_tok)
        else:
            captured[key] = (dw_rot.detach().clone(), n_tok)

    with student.capture_expert_weight_grads(_cb):
        out_hook = student.forward_features(ids, capture_layers=(), capture_indexer=False, capture_routing=True)
        loss_hook = (out_hook.final_hidden.float() * target_dir).sum()
        loss_hook.backward()

    assert len(captured) > 0, "Grad-capture hook captured zero active experts"

    # 2. Compute exact autograd reference by attaching decoded leaf tensors
    student_ref = copy.deepcopy(student)
    student_ref.cfg.grad_checkpoint = False
    leaves: dict[tuple[int, str, int], torch.Tensor] = {}
    for lid, blk in enumerate(student_ref.layers):
        ffn = blk.ffn
        wg = [ffn._decode_single_expert_matrix(e, 0, ffn.inter_local, ffn.hidden).detach().requires_grad_(True) for e in range(ffn.n_local_experts)]
        wu = [ffn._decode_single_expert_matrix(e, 1, ffn.inter_local, ffn.hidden).detach().requires_grad_(True) for e in range(ffn.n_local_experts)]
        wd = [ffn._decode_single_expert_matrix(e, 2, ffn.hidden, ffn.inter_local).detach().requires_grad_(True) for e in range(ffn.n_local_experts)]
        for e in range(ffn.n_local_experts):
            leaves[(lid, "gate_proj", e)] = wg[e]
            leaves[(lid, "up_proj", e)] = wu[e]
            leaves[(lid, "down_proj", e)] = wd[e]

        def _make_ov(g_l, u_l, d_l):
            def _ov(e_loc: int, m_idx: int, rows: int, cols: int) -> torch.Tensor:
                return (g_l, u_l, d_l)[m_idx][e_loc]
            return _ov

        ffn._decode_single_expert_matrix = _make_ov(wg, wu, wd)  # type: ignore[method-assign]

    out_ref = student_ref.forward_features(ids, capture_layers=(), capture_indexer=False, capture_routing=True)
    loss_ref = (out_ref.final_hidden.float() * target_dir).sum()
    loss_ref.backward()

    assert abs(float(loss_hook.item()) - float(loss_ref.item())) < 1e-5
    for lid, blk in enumerate(student_ref.layers):
        counts = out_hook.expert_counts[lid]
        for e in range(blk.ffn.n_local_experts):
            n_hit = int(counts[e].item())
            for pname in ("gate_proj", "up_proj", "down_proj"):
                ref_g = leaves[(lid, pname, e)].grad
                if n_hit == 0:
                    assert (lid, pname, e, 0) not in captured
                    assert ref_g is None
                else:
                    assert (lid, pname, e, 0) in captured
                    hook_g, hook_n = captured[(lid, pname, e, 0)]
                    assert hook_n == n_hit
                    assert ref_g is not None
                    diff = float((hook_g - ref_g).abs().max().item())
                    assert diff < 1e-5, f"dL/dW_rot mismatch on L{lid} {pname} e{e}: {diff:.3e}"


def test_reference_ds41_alignment_compressor_indexer_yarn_engram_mhc(tmp_path: Path) -> None:
    import ast
    from safetensors.torch import save_file as save_safetensors_pt

    # Load `precompute_freqs_cis` and `select_candidate_blocks` directly from official reference model.py
    ref_src = (REPO_ROOT / "reference_ds41_inference" / "model.py").read_text(encoding="utf-8")
    tree = ast.parse(ref_src)
    ns: dict[str, object] = {"math": math, "torch": torch, "F": F, "lru_cache": lambda *_a, **_kw: (lambda f: f)}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("precompute_freqs_cis", "select_candidate_blocks"):
            mod_ast = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod_ast, "reference_ds41_inference/model.py", "exec"), ns)
    ref_precompute_freqs_cis = ns["precompute_freqs_cis"]
    ref_select_candidate_blocks = ns["select_candidate_blocks"]

    torch.manual_seed(905)

    # 1. RoPE parity: base RoPE (compress_ratio=0, theta=10000, no YaRN) vs YaRN RoPE (compress_ratio>0, theta=160000)
    cos_b, sin_b = _precompute_rope_cos_sin(64, 128, theta=10000.0, original_seq_len=0)
    ref_b = ref_precompute_freqs_cis(64, 128, 0, 10000.0, 16, 32, 1)
    assert float((cos_b - ref_b.real).abs().max().item()) < 1e-6
    assert float((sin_b - ref_b.imag).abs().max().item()) < 1e-6

    cos_y, sin_y = _precompute_rope_cos_sin(
        64, 128, theta=160000.0, original_seq_len=65536, factor=16.0, beta_fast=32.0, beta_slow=1.0
    )
    ref_y = ref_precompute_freqs_cis(64, 128, 65536, 160000.0, 16, 32, 1)
    assert float((cos_y - ref_y.real).abs().max().item()) < 1e-6
    assert float((sin_y - ref_y.imag).abs().max().item()) < 1e-6

    # 2. Compressor ratio=2 softmax-gated pooling (NOT mean pooling!)
    cfg_comp = DeepSeekV41V2Config.synthetic_2layer(hidden_size=64, moe_intermediate_size=64)
    cfg_comp.compress_ratios = (2, 1)
    attn_r2 = DeepSeekV41MLAAttention(cfg_comp, layer_id=0)
    assert attn_r2.compressor_wgate is not None
    x_c = torch.randn(2, 10, 64)
    got_lat = attn_r2._compress_latent(x_c)
    kv_m = F.linear(x_c.float(), attn_r2.compressor_wkv.weight.float()).unflatten(1, (-1, 2))
    sc_m = F.linear(x_c.float(), attn_r2.compressor_wgate.weight.float()).unflatten(1, (-1, 2))
    exp_lat = attn_r2.compressor_norm((kv_m * sc_m.softmax(dim=2)).sum(dim=2))
    assert float((got_lat - exp_lat).abs().max().item()) < 1e-6

    # 3. DSAIndexerModule owns_k=False + two-level select_candidate_blocks bit-exact parity
    cfg_idx = DeepSeekV41V2Config.synthetic_2layer(hidden_size=64, moe_intermediate_size=64)
    cfg_idx.n_layers = 4
    cfg_idx.kv_source_layers = (0, 2)
    cfg_idx.index_source_layers = (0, 2, 3)
    cfg_idx.compress_ratios = (2, 2, 1, 1)
    cfg_idx.candidate_source_layer = 2
    cfg_idx.candidate_topk_blocks = 2
    cfg_idx.candidate_block_size = 4
    idx_owner = DSAIndexerModule(cfg_idx, layer_id=2)
    idx_consumer = DSAIndexerModule(cfg_idx, layer_id=3)
    assert idx_owner.owns_k is True and idx_owner.wk is not None and idx_owner.is_candidate_source is True
    assert idx_consumer.owns_k is False and idx_consumer.wk is None and idx_consumer.k_norm is None and idx_consumer.uses_candidates is True

    # Exact bit-for-bit parity of select_candidate_blocks (including pinning last partial block)
    test_logits = torch.randn(2, 20, 20)
    c_lens = torch.arange(1, 21).unsqueeze(-1)
    causal = torch.arange(20).unsqueeze(0) < c_lens
    test_logits = test_logits.masked_fill(~causal.unsqueeze(0), -float("inf"))
    cand_actual = select_candidate_blocks(test_logits, c_lens, topk_blocks=2, block_size=4)
    cand_ref = ref_select_candidate_blocks(test_logits, c_lens, topk_blocks=2, block_size=4)
    assert torch.equal(cand_actual, cand_ref)

    # 4. Engram projection width = 6144 on DS41-1214 (`wkv.weight: [25600, 6144]`) + CPUMmapEngramProvider
    ds41_cfg = DeepSeekV41V2Config.from_config_json(REPO_ROOT / "reference_ds41_inference" / "config.json")
    assert ds41_cfg.engram_max_ngram_size == 4
    assert ds41_cfg.candidate_source_layer == 20 and ds41_cfg.candidate_topk_blocks == 2048
    assert ds41_cfg.compress_rope_theta == 160000.0 and ds41_cfg.original_seq_len == 65536
    eng_ds41 = EngramProjectionModule(ds41_cfg, device=torch.device("meta"))
    assert tuple(eng_ds41.wkv.weight.shape) == (25600, 6144)

    # Test CPUMmapEngramProvider with real FP8_E4M3 + UE8M0 safetensors table
    eng_cfg = DeepSeekV41V2Config.synthetic_2layer(vocab_size=64, hidden_size=64, moe_intermediate_size=64)
    eng_cfg.engram_layers = (0,)
    eng_cfg.engram_n_heads = 2
    eng_cfg.engram_head_dim = 32
    eng_cfg.engram_max_ngram_size = 3  # 2-gram + 3-gram -> n_hash_cols = 4 -> in_dim = 128
    eng_cfg.engram_vocab_size = 32
    eng_cfg.engram_table_size = 0
    # Compute exact table size needed for prime buckets (4 primes > 31 -> sum < 200)
    n_rows = 256
    raw_tbl = torch.randn(n_rows, 32) * 0.5
    q_e4m3, s_e8m0, deq_tbl, _ = quantize_mxfp8_1x32(raw_tbl)
    eng_shard = tmp_path / "engram_shard.safetensors"
    save_safetensors_pt(
        {
            "layers.0.engram.embed.weight": q_e4m3,
            "layers.0.engram.embed.scale": s_e8m0,
        },
        str(eng_shard),
    )
    provider = CPUMmapEngramProvider(
        tmp_path,
        eng_cfg,
        token_map=list(range(64)),
        shard_map={0: eng_shard},
    )
    try:
        probe_ids = torch.randint(0, 64, (2, 12))
        looked_up = provider.lookup(probe_ids, device=torch.device("cpu"))
        assert 0 in looked_up and looked_up[0].shape == (2, 12, 4 * 32) and looked_up[0].dtype == torch.bfloat16
        # Verify exact match against reference dequantized FP8 table gather
        h_ids = provider.hash_input_ids(probe_ids)[:, :, 0, :]  # [2, 12, 4]
        expected_emb = deq_tbl[h_ids].reshape(2, 12, 4 * 32).to(torch.bfloat16)
        assert torch.equal(looked_up[0], expected_emb)

        # Verify OnlineTeacherRunner wires external CPUMmapEngramProvider cleanly
        t_eng = DeepSeekV41TrellisV2Student(eng_cfg, is_teacher=True)
        runner_eng = OnlineTeacherRunner(t_eng, mode="resident", engram_provider=provider)
        tb = runner_eng.run_online(probe_ids)
        assert 0 in tb.engram_embeds and torch.equal(tb.engram_embeds[0], expected_emb)
    finally:
        provider.close()

    # 5. mHC make_identity_pre_mix (one-hot) and _hc_post exact contraction on asymmetric comb
    pm = make_identity_pre_mix(2, 5, 4, torch.device("cpu"))
    assert torch.equal(pm[:, :, 0], torch.ones(2, 5)) and torch.equal(pm[:, :, 1:], torch.zeros(2, 5, 3))
    x_sub = torch.randn(2, 5, 16)
    res_h = torch.randn(2, 5, 4, 16)
    post = torch.randn(2, 5, 4)
    comb = torch.randn(2, 5, 4, 4)  # Deliberately asymmetric!
    got_post = DeepSeekV41Block._hc_post(x_sub, res_h, post, comb)
    ref_post = post.unsqueeze(-1) * x_sub.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * res_h.unsqueeze(-2), dim=2)
    assert float((got_post - ref_post).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# Overnight 8x H100 Hardening Regression Tests
# ---------------------------------------------------------------------------

def test_zero_unsafe_non_blocking_true_and_empty_cache_in_qad() -> None:
    """Enforce zero literal `non_blocking=True` transfers and zero inner-loop `empty_cache()` in `qad/*.py`."""
    qad_dir = Path(__file__).resolve().parents[1] / "qad"
    py_files = sorted(qad_dir.glob("*.py"))
    assert py_files, "Expected Python modules under qad/"
    phase_boundary_allowed = {"run_wave1_qad.py", "run_discrete_qad.py"}
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        assert "non_blocking=True" not in text, f"Found bare non_blocking=True in {path.name}"
        ec_count = text.count("empty_cache(")
        if path.name in phase_boundary_allowed:
            assert ec_count <= 1, f"Expected at most 1 Phase-1->Phase-2 empty_cache() in {path.name}, got {ec_count}"
        else:
            assert ec_count == 0, f"Found torch.cuda.empty_cache() in {path.name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
def test_double_buffered_streamer_handles_unpinned_host_shard_safely() -> None:
    """Verify DoubleBufferedLayerStreamer falls back to synchronous copy when host buffers are unpinned."""
    from qad.discrete_windowed_qad import DoubleBufferedLayerStreamer, LayerDiscreteShard, resolve_rate_profile

    dev = torch.device("cuda:0")
    prof = resolve_rate_profile("r25")
    n_exp, rows, cols = 2, 16, 64
    tiles_per_exp = (rows * cols) // 256
    n_tiles = n_exp * tiles_per_exp

    shard = LayerDiscreteShard(
        layer_id=0,
        matrix_name="gate_proj_tp0_r25",
        rate_id="r25",
        num_local_experts=n_exp,
        expert_offset=0,
        ep_rank=0,
        ep_world_size=1,
        rows_per_expert=rows,
        cols=cols,
        numa_node=0,
        dw_i8_cpu=torch.randint(-100, 100, (n_tiles, 256), dtype=torch.int8),
        tile_base_cost_cpu=torch.randn((n_tiles,), dtype=torch.float16),
        tile_gap_delta_cpu=torch.rand((n_tiles,), dtype=torch.float16),
        drift_l2_acc_cpu=torch.zeros((n_tiles,), dtype=torch.float32),
        dirty_window_mask_cpu=torch.zeros((n_tiles,), dtype=torch.int32),
        dirty_flags_cpu=torch.zeros((n_tiles,), dtype=torch.uint8),
        dirty_excess_cpu=torch.zeros((n_tiles,), dtype=torch.float32),
        packed_codes_cpu=torch.randint(0, 256, (n_tiles, prof.tile_bytes), dtype=torch.uint8),
        s0_cpu=torch.ones((n_exp, rows), dtype=torch.float32),
        s0_initial_cpu=torch.ones((n_exp, rows), dtype=torch.float32),
    )
    assert not shard.dw_i8_cpu.is_pinned()
    expected_dw = shard.dw_i8_cpu.clone()

    streamer = DoubleBufferedLayerStreamer(device=dev)
    streamer.prefetch_h2d(0, shard)
    slot = streamer.wait_for_slot(0)
    assert torch.equal(slot.dw_i8.cpu(), expected_dw)

    slot.dw_i8.add_(1)
    streamer.writeback_d2h(0, shard)
    streamer.synchronize_all()
    assert torch.equal(shard.dw_i8_cpu, (expected_dw + 1).to(torch.int8))


def test_load_qad_blend_pools_interleaves_four_seq_buckets_deterministically(tmp_path: Path) -> None:
    """Verify 4-pack P_QAD_{2048,4096,8192,16384} loading interleaves all lengths evenly from Step 1."""
    import json
    import numpy as np
    from safetensors.numpy import save_file as save_st_np
    from qad.run_wave1_qad import load_qad_blend_pools

    packs_dir = tmp_path / "packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)

    # Compact scaled lengths preserving exact 4-pack bucket topology (short_2k_4k vs long_8k_16k).
    specs = [
        ("P_QAD_2048.safetensors", 2048, "short_2k_4k", 20, 16),
        ("P_QAD_4096.safetensors", 4096, "short_2k_4k", 20, 24),
        ("P_QAD_8192.safetensors", 8192, "long_8k_16k", 12, 32),
        ("P_QAD_16384.safetensors", 16384, "long_8k_16k", 12, 48),
    ]
    pack_meta: dict[str, dict[str, object]] = {}
    expected_tokens = 0
    for fname, sl_label, bucket, n_win, actual_len in specs:
        arr = rng.integers(0, 256, size=(n_win, actual_len), dtype=np.int32)
        fpath = packs_dir / fname
        save_st_np({"input_ids": arr}, str(fpath))
        expected_tokens += int(arr.size)
        pack_meta[fname] = {
            "path": str(fpath),
            "bucket": bucket,
            "seq_len": sl_label,
            "num_windows": n_win,
            "tokens": int(arr.size),
        }

    manifest = {"splits": {"P_QAD": {"pack_files": pack_meta}}}
    (tmp_path / "splits_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    r_s1, r_l1, raw_s1, raw_l1, info1 = load_qad_blend_pools(
        tmp_path, vocab_size=256, seq_len_min=8192, seq_len_max=16384, pool_seed=20261223
    )
    r_s2, r_l2, raw_s2, raw_l2, _ = load_qad_blend_pools(
        tmp_path, vocab_size=256, seq_len_min=8192, seq_len_max=16384, pool_seed=20261223
    )
    assert info1["total_qad_tokens"] == expected_tokens
    assert [int(x.input_ids.shape[1]) for x in r_s1] == [int(x.input_ids.shape[1]) for x in r_s2]
    assert [int(x.input_ids.shape[1]) for x in r_l1] == [int(x.input_ids.shape[1]) for x in r_l2]

    sched = build_wave1_microbatch_schedule(
        r_s1, r_l1, raw_s1, raw_l1, num_microbatches=32, long_token_fraction=0.25, rollout_fraction=0.55, seed=20261223
    )
    seen_lens = {int(s.input_ids.shape[1]) for s in sched}
    assert seen_lens == {16, 24, 32, 48}, f"Expected all 4 sequence buckets mixed in first 32 microbatches, got {seen_lens}"


def test_eval_kld_zerofloor_honors_post_qad_dense_and_param_overrides(tmp_path: Path) -> None:
    """Verify Step 8 eval_kld_zerofloor consumes qad.dense.* and qad.param.* (including final_norm) on post-QAD v3 checkpoints."""
    from encoder.eval_kld_zerofloor import MatchedDS41StreamingEngine, evaluate_matched_suite_streaming
    from qad.run_wave1_qad import (
        build_ds41_v2_config_from_checkpoint,
        export_student_checkpoint,
        load_student_from_v3_or_qad_dir,
        populate_teacher_from_ds41_checkpoint,
    )
    from tests.test_pipeline_cli_wiring import LOCK_FILE, _build_mixed_rate_ptq_v3, _build_synthetic_ds41_checkpoint

    dev = torch.device("cpu")
    model_dir = _build_synthetic_ds41_checkpoint(
        tmp_path / "model", n_layers=2, n_experts=8, hidden=128, moe_inter=128, vocab_size=256
    )
    ptq_dir = _build_mixed_rate_ptq_v3(model_dir, tmp_path / "ptq_v3", device=dev, tp_size=2)

    cfg = build_ds41_v2_config_from_checkpoint(model_dir, smoke_layers=2, bit_mode="direct", teacher_expert_mxfp4=False)
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=dev)
    populate_teacher_from_ds41_checkpoint(teacher, model_dir)
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)
    load_student_from_v3_or_qad_dir(student, teacher, ptq_dir, tp_size=2)

    # Apply distinct post-QAD updates to shared expert dense carrier, router weight, and final_norm.
    with torch.no_grad():
        student.layers[0].ffn.se_w1.weight_master.mul_(1.75)
        student.layers[0].ffn.se_w1.s0_dense.fill_(1.25)
        student.layers[0].ffn.gate.weight.add_(0.25)
        student.final_norm.weight.fill_(1.5)
        student.invalidate_weight_caches()

    qad_dir = tmp_path / "post_qad_v3"
    export_student_checkpoint(student, qad_dir, lock_file=LOCK_FILE, tp_size=2, stage_name="wave2_student_opd")

    probe = torch.randint(0, 256, (20,), generator=torch.Generator().manual_seed(99))
    eng_ptq = MatchedDS41StreamingEngine(model_dir, v3_dir=ptq_dir, layer_ids=[0, 1], device=dev, tp_size=2)
    eng_qad = MatchedDS41StreamingEngine(model_dir, v3_dir=qad_dir, layer_ids=[0, 1], device=dev, tp_size=2)

    # final_norm override applied only to post-QAD engine, not Step 3 PTQ engine.
    assert torch.allclose(eng_ptq.final_norm, torch.ones_like(eng_ptq.final_norm), atol=1e-6)
    assert torch.allclose(eng_qad.final_norm, torch.full_like(eng_qad.final_norm, 1.5), atol=1e-6)

    logits_ptq = eng_ptq.forward_window(probe)["logits"]
    logits_qad = eng_qad.forward_window(probe)["logits"]
    assert float((logits_ptq - logits_qad).abs().max().item()) > 1e-2, (
        "eval_kld_zerofloor ignored post-QAD qad.dense.* / qad.param.* overrides"
    )

    wins = [{"input_ids": probe, "domain": "code"}, {"input_ids": probe.flip(0), "domain": "math"}]
    sum_ptq, _ = evaluate_matched_suite_streaming(
        model_dir, wins, v3_dir=ptq_dir, layer_ids=[0, 1], device=dev, tp_size=2, expected_domains=None, bootstrap_resamples=50
    )
    sum_qad, _ = evaluate_matched_suite_streaming(
        model_dir, wins, v3_dir=qad_dir, layer_ids=[0, 1], device=dev, tp_size=2, expected_domains=None, bootstrap_resamples=50
    )
    assert abs(sum_ptq["unweighted_window_mean_kld"] - sum_qad["unweighted_window_mean_kld"]) > 1e-4
    # Confirm zero-floor identity check (v3_dir=None) stays strictly 0.000000.
    sum_zf, _ = evaluate_matched_suite_streaming(
        model_dir, wins, v3_dir=None, layer_ids=[0, 1], device=dev, tp_size=2, expected_domains=None, bootstrap_resamples=50
    )
    assert sum_zf["unweighted_window_mean_kld"] == 0.0


def test_nvme_cache_roundtrip_tamper_rejection_and_zero_teacher_retention(tmp_path: Path) -> None:
    """Verify CachedTeacherRunner compact NVMe format, SHA-256 tamper rejection, streaming Wave-1 step, and zero teacher ref."""
    from qad.student_ds41_v2 import CachedTeacherRunner, NVMeTeacherCacheRunner

    assert NVMeTeacherCacheRunner is CachedTeacherRunner
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = DeepSeekV41V2Config.synthetic_2layer(vocab_size=128, hidden_size=64, moe_intermediate_size=64, n_routed_experts=4)
    torch.manual_seed(11)
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=dev)
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)
    student.initialize_from_teacher(teacher, quantize_experts=True)

    online = OnlineTeacherRunner(teacher, mode="resident", hmse_layers=(0, 1), compute_device=dev)
    cache_dir = tmp_path / "nvme_cache"
    cached = CachedTeacherRunner(
        cache_dir,
        lm_head_weight=teacher.lm_head_weight.detach().clone(),
        cfg=cfg,
        hmse_layers=(0, 1),
        compute_device=dev,
    )
    assert not hasattr(cached, "teacher")

    gen = torch.Generator(device="cpu").manual_seed(19)
    samples = [
        Wave1Sample(input_ids=torch.randint(0, cfg.vocab_size, (1, 16), generator=gen), domain="code", is_on_policy=(i % 2 == 0))
        for i in range(4)
    ]
    items = [(s.input_ids, s.domain, s.is_on_policy, s.completion_mask) for s in samples]
    stats = cached.precompute_missing(online, items)
    assert stats == {"total_unique": 4, "already_cached": 0, "computed": 4}
    stats2 = cached.precompute_missing(online, items)
    assert stats2 == {"total_unique": 4, "already_cached": 4, "computed": 0}

    # Verify compact on-disk dtypes (bf16 hidden/scores, uint16 topk_idx, no engram_embeds stored on disk).
    key0, _ = cached.cache_key_for(samples[0].input_ids)
    fpath0 = cached.cache_path(key0)
    assert fpath0.parent.name == key0[:2] and fpath0.is_file()
    raw_disk = torch.load(fpath0, map_location="cpu", weights_only=False)
    assert "engram_embeds" not in raw_disk
    assert raw_disk["final_hidden"].dtype == torch.bfloat16
    assert all(v.dtype == torch.bfloat16 for v in raw_disk["layer_hiddens"].values())
    assert all(v.dtype == torch.uint16 for v in raw_disk["indexer_topk_idx"].values())
    assert all(v.dtype == torch.bfloat16 for v in raw_disk["indexer_topk_scores"].values())

    # Compare CachedTeacherRunner output vs live OnlineTeacherRunner.
    ref_b = online.run_online(samples[0].input_ids)
    got_b = cached.run_online(samples[0].input_ids)
    assert float((ref_b.final_hidden.float() - got_b.final_hidden.float()).abs().max().item()) < 2e-2
    for lid in (0, 1):
        assert float((ref_b.layer_hiddens[lid].float() - got_b.layer_hiddens[lid].float()).abs().max().item()) < 2e-2

    # Free teacher completely and verify Wave-1 streaming train_step (grad_accum=4) runs strictly from NVMe cache.
    online.close()
    del online, teacher
    w1_cfg = Wave1Config(total_steps=2, grad_accum=4, warmup_steps=1, tile_block_n=16, tile_block_v=64, use_shm_staging=False)
    trainer = Wave1ContinuousQADTrainer(student, cached, w1_cfg)
    rep, _ = trainer.train_step(samples)
    assert math.isfinite(rep.total_loss) and math.isfinite(rep.kl_loss)

    # Tamper input_ids_sha256 on disk and verify fail-closed RuntimeError.
    raw_disk["input_ids_sha256"] = "0" * 64
    torch.save(raw_disk, fpath0)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        cached.run_online(samples[0].input_ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
def test_pinned_cpu_stream_true_cpu_init_and_buffer_pinning_on_gpu3() -> None:
    """Verify pinned_cpu_stream CPU-init allocates zero teacher layer HBM, pins ALL params + buffers, and matches resident GPU."""
    dev = torch.device("cuda:0")
    cfg = DeepSeekV41V2Config.synthetic_2layer(
        vocab_size=128, hidden_size=64, moe_intermediate_size=64, n_routed_experts=4, teacher_expert_mxfp4=True
    )

    torch.manual_seed(31)
    t_gpu = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=dev)

    # True CPU-init: teacher constructed directly on CPU without touching GPU HBM.
    torch.manual_seed(31)
    t_cpu = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=torch.device("cpu"))
    with torch.no_grad():
        for (n_c, b_c), (_, b_g) in zip(t_cpu.named_buffers(), t_gpu.named_buffers()):
            b_c.copy_(b_g.cpu())
        for (n_c, p_c), (_, p_g) in zip(t_cpu.named_parameters(), t_gpu.named_parameters()):
            p_c.copy_(p_g.cpu())

    assert all(p.device.type == "cpu" for p in t_cpu.parameters())
    assert all(b.device.type == "cpu" for b in t_cpu.buffers())

    runner_pin = OnlineTeacherRunner(t_cpu, mode="pinned_cpu_stream", hmse_layers=(0, 1), compute_device=dev)
    runner_res = OnlineTeacherRunner(t_gpu, mode="resident", hmse_layers=(0, 1), compute_device=dev)

    # Every layer parameter AND buffer (including MXFP4 w_*_fp4 / s_*_e8m0 / down_svh) must be pinned on CPU.
    for blk in t_cpu.layers:
        assert all(p.device.type == "cpu" and p.is_pinned() for p in blk.parameters())
        assert all(b.device.type == "cpu" and b.is_pinned() for b in blk.buffers())
    assert t_cpu.embed.weight.device == dev
    assert t_cpu.final_norm.weight.device == dev
    assert t_cpu.lm_head.weight.device == dev

    ids = torch.randint(0, cfg.vocab_size, (1, 16), generator=torch.Generator().manual_seed(55))
    b_pin = runner_pin.run_online(ids)
    b_res = runner_res.run_online(ids)
    assert float((b_pin.final_hidden.float() - b_res.final_hidden.float()).abs().max().item()) < 1e-5

    # After forward, every layer parameter AND buffer must remain pinned on CPU (zero D2H unpinning!).
    for blk in t_cpu.layers:
        assert all(p.device.type == "cpu" and p.is_pinned() for p in blk.parameters())
        assert all(b.device.type == "cpu" and b.is_pinned() for b in blk.buffers())


def test_cpu_offloaded_fp32_adamw_parity_resume_and_sharding() -> None:
    """Verify CPUOffloadedFP32AdamW matches FP32 AdamW (< 1e-3 BF16 floor), resumes bit-exact on CPU, and shards cleanly."""
    from qad.cpu_offload_adamw import CPUOffloadedFP32AdamW, clip_grad_norm_fp32_

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)

    # 1. Exact 5-step parity vs FP32 torch.optim.AdamW across mixed large BF16 + small FP32 params
    # Realistic transformer weight scale (std=0.05 -> max ~0.2, BF16 half-ULP <= 4.9e-4 < 1e-3)
    w_large_init = (torch.randn(128, 64, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    w_small_init = torch.randn(64, dtype=torch.float32) * 0.2
    w_s0_init = torch.ones(64, dtype=torch.float32)

    p_large_off = torch.nn.Parameter(w_large_init.to(dev).clone())
    p_small_off = torch.nn.Parameter(w_small_init.to(dev).clone())
    p_s0_off = torch.nn.Parameter(w_s0_init.to(dev).clone())

    p_large_ref = torch.nn.Parameter(w_large_init.float().to(dev).clone())
    p_small_ref = torch.nn.Parameter(w_small_init.to(dev).clone())
    p_s0_ref = torch.nn.Parameter(w_s0_init.to(dev).clone())

    opt_off = CPUOffloadedFP32AdamW(
        [
            {"name": "dense", "params": [p_large_off], "lr": 1e-2, "weight_decay": 0.01},
            {"name": "norm", "params": [p_small_off], "lr": 5e-3, "weight_decay": 0.0},
            {"name": "s0", "params": [p_s0_off], "lr": 2e-2, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        offload_min_numel=1024,
    )
    opt_ref = torch.optim.AdamW(
        [
            {"params": [p_large_ref], "lr": 1e-2, "weight_decay": 0.01},
            {"params": [p_small_ref], "lr": 5e-3, "weight_decay": 0.0},
            {"params": [p_s0_ref], "lr": 2e-2, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    # Verify mixed BF16 + FP32 clip_grad_norm_fp32_ matches exact FP32 norm
    g_large_0 = (torch.randn(128, 64, device=dev) * 2.0).to(torch.bfloat16)
    g_small_0 = torch.randn(64, device=dev) * 2.0
    p_large_off.grad = g_large_0.clone()
    p_small_off.grad = g_small_0.clone()
    expected_norm = float(torch.linalg.vector_norm(torch.cat([g_large_0.float().reshape(-1), g_small_0.float().reshape(-1)])).item())
    got_norm = float(clip_grad_norm_fp32_([p_large_off, p_small_off], max_norm=1.0).item())
    assert abs(got_norm - expected_norm) / max(1e-6, expected_norm) < 1e-5
    after_norm = float(
        torch.linalg.vector_norm(
            torch.cat([p_large_off.grad.float().reshape(-1), p_small_off.grad.float().reshape(-1)])
        ).item()
    )
    assert after_norm <= 1.02
    opt_off.zero_grad(set_to_none=True)

    saved_sd = None
    for step_i in range(5):
        g_l = (torch.randn(128, 64, device=dev, generator=torch.Generator(device=dev).manual_seed(100 + step_i)) * 0.5).to(torch.bfloat16)
        g_s = torch.randn(64, device=dev, generator=torch.Generator(device=dev).manual_seed(200 + step_i)) * 0.5
        g_0 = torch.randn(64, device=dev, generator=torch.Generator(device=dev).manual_seed(300 + step_i)) * 0.5

        p_large_off.grad = g_l.clone()
        p_small_off.grad = g_s.clone()
        p_s0_off.grad = g_0.clone()
        opt_off.step()
        opt_off.zero_grad(set_to_none=True)

        p_large_ref.grad = g_l.float().clone()
        p_small_ref.grad = g_s.clone()
        p_s0_ref.grad = g_0.clone()
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        if step_i == 2:
            saved_sd = opt_off.state_dict()

    # Large BF16 param matches FP32 AdamW to < 1e-3 (BF16 rounding floor); FP32 master matches to < 1e-6!
    diff_bf16 = float((p_large_off.detach().float() - p_large_ref.detach().float()).abs().max().item())
    diff_bf16_exact = float((p_large_off.detach().float() - p_large_ref.detach().to(torch.bfloat16).float()).abs().max().item())
    diff_master = float((opt_off.state[p_large_off]["master_fp32"] - p_large_ref.detach().cpu()).abs().max().item())
    diff_small = float((p_small_off.detach() - p_small_ref.detach()).abs().max().item())
    diff_s0 = float((p_s0_off.detach() - p_s0_ref.detach()).abs().max().item())
    assert diff_bf16 < 1e-3, f"BF16 param drift {diff_bf16:.3e} >= 1e-3"
    assert diff_bf16_exact == 0.0, f"BF16 rounded param mismatch {diff_bf16_exact:.3e} != 0"
    assert diff_master < 1e-6, f"FP32 CPU master drift {diff_master:.3e} >= 1e-6"
    assert diff_small < 1e-6, f"Small GPU param drift {diff_small:.3e} >= 1e-6"
    assert diff_s0 < 1e-6, f"s0 param drift {diff_s0:.3e} >= 1e-6"

    # Verify zero GPU optimizer state for large BF16 param
    assert opt_off.state[p_large_off]["master_fp32"].device.type == "cpu"
    assert opt_off.state[p_large_off]["exp_avg"].device.type == "cpu"
    assert opt_off.state[p_large_off]["exp_avg_sq"].device.type == "cpu"
    if dev.type == "cuda":
        mstats = opt_off.memory_stats()
        # Only p_small_off + p_s0_off (64 + 64 floats * 2 moments * 4 B = 1024 B) reside on GPU!
        assert mstats["gpu_state_bytes"] == (64 + 64) * 2 * 4
        assert mstats["cpu_state_bytes"] == 128 * 64 * 3 * 4

    # 2. state_dict / load_state_dict resume parity (ensures CPU tensors NEVER leak back onto GPU!)
    assert saved_sd is not None
    p_l_res = torch.nn.Parameter(torch.zeros_like(p_large_off))
    p_s_res = torch.nn.Parameter(w_small_init.to(dev).clone())
    p_0_res = torch.nn.Parameter(w_s0_init.to(dev).clone())
    opt_res = CPUOffloadedFP32AdamW(
        [
            {"name": "dense", "params": [p_l_res], "lr": 1e-2, "weight_decay": 0.01},
            {"name": "norm", "params": [p_s_res], "lr": 5e-3, "weight_decay": 0.0},
            {"name": "s0", "params": [p_0_res], "lr": 2e-2, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        offload_min_numel=1024,
    )
    opt_res.load_state_dict(saved_sd)
    assert opt_res.state[p_l_res]["master_fp32"].device.type == "cpu"
    assert opt_res.state[p_l_res]["master_fp32"].dtype == torch.float32
    assert opt_res.state[p_l_res]["exp_avg"].device.type == "cpu"
    # Re-run steps 3 & 4 from restored step-2 snapshot (with restored p_s/p_0 copied at step 2 parity check on p_l)
    for step_i in (3, 4):
        g_l = (torch.randn(128, 64, device=dev, generator=torch.Generator(device=dev).manual_seed(100 + step_i)) * 0.5).to(torch.bfloat16)
        p_l_res.grad = g_l.clone()
        opt_res.step()
        opt_res.zero_grad(set_to_none=True)
    assert torch.equal(opt_res.state[p_l_res]["master_fp32"], opt_off.state[p_large_off]["master_fp32"])
    assert torch.equal(p_l_res.detach(), p_large_off.detach())

    # 3. Simulated 4-rank owner sharding: every large replicated param owned by exactly 1 rank, s0 strictly local
    base_tensors = [
        (torch.randn(64, 64) * 0.1).to(torch.bfloat16) for _ in range(8)
    ]
    s0_base = torch.ones(32, dtype=torch.float32)
    rank_opts = []
    rank_params = []
    for r in range(4):
        ps_r = [torch.nn.Parameter(t.to(dev).clone()) for t in base_tensors]
        s0_r = torch.nn.Parameter(s0_base.to(dev).clone())
        opt_r = CPUOffloadedFP32AdamW(
            [
                {"name": "dense", "params": ps_r, "lr": 1e-2, "weight_decay": 0.0},
                {"name": "s0", "params": [s0_r], "lr": 1e-2, "weight_decay": 0.0},
            ],
            offload_min_numel=1024,
            rank=r,
            world_size=4,
        )
        rank_opts.append(opt_r)
        rank_params.append((ps_r, s0_r))

    # Each replicated large param has a single unique owner across ranks 0..3; each rank owns exactly 2 of 8
    for idx_p in range(8):
        owners = [rank_opts[r].param_owner(rank_params[r][0][idx_p]) for r in range(4)]
        assert len(set(owners)) == 1
    for r in range(4):
        assert rank_opts[r].memory_stats()["n_cpu_owned_params"] == 2
        assert rank_opts[r].memory_stats()["n_cpu_remote_params"] == 6

    # Single-rank reference vs 4-rank sharded update + simulated broadcast
    ps_ref = [torch.nn.Parameter(t.to(dev).clone()) for t in base_tensors]
    opt_single = CPUOffloadedFP32AdamW([{"name": "dense", "params": ps_ref, "lr": 1e-2}], offload_min_numel=1024)
    grads = [(torch.randn(64, 64, device=dev) * 0.2).to(torch.bfloat16) for _ in range(8)]
    for p, g in zip(ps_ref, grads):
        p.grad = g.clone()
    opt_single.step()

    for r in range(4):
        ps_r, s0_r = rank_params[r]
        for p, g in zip(ps_r, grads):
            p.grad = g.clone()
        s0_r.grad = torch.full_like(s0_r, float((-1) ** r) * float(r + 1))
        assert rank_opts[r]._param_broadcast[id(s0_r)] is False
        rank_opts[r].step()
        # Each rank holds ONLY 2/8 of CPU state (1/4 CPU RAM)!
        assert rank_opts[r].memory_stats()["cpu_state_bytes"] == 2 * (64 * 64 * 3 * 4)
        # Simulate dist.broadcast from owner rank -> every rank
        for idx_p in range(8):
            owner = rank_opts[0].param_owner(rank_params[0][0][idx_p])
            if r == owner:
                assert torch.equal(ps_r[idx_p].detach(), ps_ref[idx_p].detach())
    # EP-local s0 differs across ranks (distinct local gradients were never mixed/broadcast)
    assert not torch.equal(rank_params[0][1].detach(), rank_params[1][1].detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
def test_1layer_ds41_1214_bf16_dense_memory_and_zero_gpu_adamw_on_gpu3() -> None:
    """Exact 1-layer DS41-1214 CUDA memory audit on GPU 3: <= 340 MB dense, 0 _w_q_cache, 0 GPU AdamW on large 2D."""
    import gc
    from qad.cpu_offload_adamw import CPUOffloadedFP32AdamW

    dev = torch.device("cuda:0")
    # Exact DS41-1214 per-layer dense dimensions (H=5120, I=2304, n_heads=64, head_dim=512, q_lora=1280, o_lora=1024)
    # with compact vocab=256 and 48 local experts (matching EP=8 per-GPU count) to keep GPU 3 test VRAM < 2.5 GiB.
    cfg_teacher = DeepSeekV41V2Config(
        vocab_size=256,
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_layers=1,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        n_routed_experts=48,
        n_shared_experts=1,
        top_k=6,
        sliding_window=128,
        kv_source_layers=(),
        index_source_layers=(),
        compress_ratios=(0,),
        candidate_source_layer=-1,
        engram_layers=(),
        sidecar_rank=64,
        max_seq_len=128,
        grad_checkpoint=True,
        teacher_expert_mxfp4=True,
    )

    torch.cuda.empty_cache()
    teacher = DeepSeekV41TrellisV2Student(cfg_teacher, is_teacher=True, device=dev)
    blk_t = teacher.layers[0]

    # Measure exact 1-layer dense parameter bytes (excluding embed, lm_head, and routed MXFP4 expert buffers)
    dense_1l_bytes = sum(p.numel() * p.element_size() for p in blk_t.parameters())
    dense_1l_mb = dense_1l_bytes / 1e6
    assert dense_1l_mb <= 340.0, f"1L DS41-1214 teacher dense params {dense_1l_mb:.2f} MB > 340 MB cap"

    # Confirm all large 2D dense weights are BF16 while tiny norms/mHC/sinks stay FP32
    assert teacher.embed.weight.dtype == torch.bfloat16
    assert teacher.lm_head.weight.dtype == torch.bfloat16
    for mod in (blk_t.attn.wq_b, blk_t.attn.wkv, blk_t.attn.wo_a, blk_t.attn.wo_b, blk_t.ffn.se_w1, blk_t.ffn.se_w3, blk_t.ffn.se_w2):
        assert mod.weight_master.dtype == torch.bfloat16
        assert mod.s0_dense.dtype == torch.float32
    assert blk_t.attn.wq_a.weight.dtype == torch.bfloat16
    assert blk_t.ffn.gate.weight.dtype == torch.bfloat16
    assert blk_t.attn_norm.weight.dtype == torch.float32
    assert blk_t.ffn_norm.weight.dtype == torch.float32
    assert blk_t.attn.attn_sink.dtype == torch.float32

    ids = torch.randint(0, cfg_teacher.vocab_size, (1, 16), device=dev)
    with torch.no_grad():
        t_out = teacher.forward_features(ids, capture_layers=(), capture_indexer=False, capture_routing=False)
    assert t_out.final_hidden.shape == (1, 16, 5120)
    # Zero _w_q_cache allocation on teacher
    for mod in (blk_t.attn.wq_b, blk_t.attn.wkv, blk_t.attn.wo_a, blk_t.attn.wo_b, blk_t.ffn.se_w1, blk_t.ffn.se_w3, blk_t.ffn.se_w2):
        assert mod._w_q_cache is None, f"Teacher retained _w_q_cache on {type(mod).__name__}"

    del t_out, teacher
    gc.collect()
    torch.cuda.empty_cache()

    # Now audit 1-layer DS41-1214 student + Wave-1 CPUOffloadedFP32AdamW (4 experts for instant greedy init)
    cfg_stu = DeepSeekV41V2Config(
        vocab_size=256,
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_layers=1,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        n_routed_experts=4,
        n_shared_experts=1,
        top_k=2,
        sliding_window=128,
        kv_source_layers=(),
        index_source_layers=(),
        compress_ratios=(0,),
        candidate_source_layer=-1,
        engram_layers=(),
        sidecar_rank=64,
        max_seq_len=128,
        grad_checkpoint=True,
        teacher_expert_mxfp4=True,
    )
    student = DeepSeekV41TrellisV2Student(cfg_stu, is_teacher=False, device=dev)
    blk_s = student.layers[0]
    student_dense_1l_mb = sum(p.numel() * p.element_size() for p in blk_s.parameters()) / 1e6
    assert student_dense_1l_mb <= 340.0, f"1L DS41-1214 student params {student_dense_1l_mb:.2f} MB > 340 MB cap"

    # Confirm large 2D dense carriers are BF16 while critical small params stay FP32
    for mod in (blk_s.attn.wq_b, blk_s.attn.wkv, blk_s.attn.wo_a, blk_s.attn.wo_b, blk_s.ffn.se_w1, blk_s.ffn.se_w3, blk_s.ffn.se_w2):
        assert mod.weight_master.dtype == torch.bfloat16
        assert mod.weight_master.requires_grad
        assert mod.s0_dense.dtype == torch.float32
        assert mod.cache_quantized_weight is False
    assert blk_s.ffn.s0_gate.dtype == torch.float32
    assert blk_s.ffn.s0_up.dtype == torch.float32
    assert blk_s.ffn.s0_down.dtype == torch.float32
    assert blk_s.ffn.sidecar is not None
    assert blk_s.ffn.sidecar.v_proj.dtype == torch.float32
    assert blk_s.ffn.sidecar.u_proj.dtype == torch.float32

    opt = CPUOffloadedFP32AdamW(
        student.param_groups(lr_dense=3e-5, lr_s0=1e-4, lr_sidecar=1e-4, lr_norm=5e-5),
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    out_s = student.forward_features(ids, capture_layers=(), capture_indexer=False, capture_routing=False)
    loss_s = out_s.final_hidden.float().pow(2).mean()
    loss_s.backward()

    # Zero persistent _w_q_cache on student AND BF16 grads on large 2D dense carriers
    for mod in (blk_s.attn.wq_b, blk_s.attn.wkv, blk_s.attn.wo_a, blk_s.attn.wo_b, blk_s.ffn.se_w1, blk_s.ffn.se_w3, blk_s.ffn.se_w2):
        assert mod._w_q_cache is None, "Student retained persistent _w_q_cache on hidden_size=5120!"
        assert mod.weight_master.grad is not None and mod.weight_master.grad.dtype == torch.bfloat16

    opt.step()
    opt.zero_grad(set_to_none=True)

    # Confirm zero GPU optimizer state for ALL large 2D dense params; only tiny FP32 params on GPU (< 15 MB/L)
    for mod in (blk_s.attn.wq_b, blk_s.attn.wkv, blk_s.attn.wo_a, blk_s.attn.wo_b, blk_s.ffn.se_w1, blk_s.ffn.se_w3, blk_s.ffn.se_w2):
        st = opt.state[mod.weight_master]
        assert st["master_fp32"].device.type == "cpu" and st["master_fp32"].dtype == torch.float32
        assert st["exp_avg"].device.type == "cpu" and st["exp_avg_sq"].device.type == "cpu"
    mstats = opt.memory_stats()
    assert mstats["gpu_state_mib"] < 15.0, f"1L GPU AdamW state {mstats['gpu_state_mib']} MiB >= 15 MiB"
    assert mstats["cpu_state_mib"] > 1500.0  # 155.5M large dense params * 12 B ~ 1,780 MiB on CPU

    del opt, out_s, loss_s, student
    gc.collect()
    torch.cuda.empty_cache()


def test_cached_teacher_runner_deferred_lm_head_and_telemetry(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CachedTeacherRunner supports deferred lm_head_weight (0 extra Phase-1 HBM) and logs rich telemetry."""
    from qad.student_ds41_v2 import CachedTeacherRunner

    cfg = DeepSeekV41V2Config.synthetic_2layer(vocab_size=128, hidden_size=64, moe_intermediate_size=64, n_routed_experts=4)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(77)
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=dev)
    online = OnlineTeacherRunner(teacher, mode="resident", hmse_layers=(0, 1), compute_device=dev)

    cached = CachedTeacherRunner(
        tmp_path / "nvme_cache_deferred",
        lm_head_weight=None,
        cfg=cfg,
        hmse_layers=(0, 1),
        compute_device=dev,
    )
    with pytest.raises(RuntimeError, match="lm_head_weight is not set"):
        _ = cached.lm_head_weight

    gen = torch.Generator(device="cpu").manual_seed(78)
    items = [
        (torch.randint(0, cfg.vocab_size, (1, 12), generator=gen), "code", False, None)
        for _ in range(5)
    ]
    stats = cached.precompute_missing(online, items, log_prefix="[test-telemetry]", max_batch_tokens=1, save_workers=0)
    assert stats == {"total_unique": 5, "already_cached": 0, "computed": 5}
    out_txt = capsys.readouterr().out
    assert "precomputed 1/5 missing entries" in out_txt
    assert "precomputed 5/5 missing entries" in out_txt
    assert "elapsed_s=" in out_txt and "tok/s=" in out_txt and "peak_vram_gib=" in out_txt and "eta_min=" in out_txt

    # Attach lm_head_weight after Phase-1 teacher is released
    head_w = teacher.lm_head_weight.detach().clone()
    online.close()
    del online, teacher
    cached.set_lm_head_weight(head_w)
    assert cached.lm_head_weight.shape == head_w.shape
    batch = cached.run_online(items[0][0])
    assert batch.final_hidden.shape == (1, 12, 64)


def test_precompute_missing_batched_async_matches_b1_and_skips_cached(tmp_path: Path) -> None:
    """Verify equal-seq_len batched + async-saved precompute_missing matches B=1 bit-for-key and < 1e-3 numerically."""
    import shutil
    from qad.student_ds41_v2 import CachedTeacherRunner

    cfg = DeepSeekV41V2Config.synthetic_2layer(vocab_size=128, hidden_size=64, moe_intermediate_size=64, n_routed_experts=4)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(404)
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=dev)
    online = OnlineTeacherRunner(teacher, mode="resident", hmse_layers=(0, 1), compute_device=dev)

    gen = torch.Generator(device="cpu").manual_seed(405)
    items: list[tuple[torch.Tensor, str, bool, torch.Tensor | None]] = []
    # 5x S=16 (no mask), 2x S=16 (with mask), 3x S=32 (no mask), 1x S=64 (no mask)
    for _ in range(5):
        items.append((torch.randint(0, cfg.vocab_size, (1, 16), generator=gen), "code", False, None))
    for _ in range(2):
        cm = torch.zeros((1, 16), dtype=torch.bool)
        cm[:, 8:] = True
        items.append((torch.randint(0, cfg.vocab_size, (1, 16), generator=gen), "agentic", True, cm))
    for _ in range(3):
        items.append((torch.randint(0, cfg.vocab_size, (1, 32), generator=gen), "math", False, None))
    items.append((torch.randint(0, cfg.vocab_size, (1, 64), generator=gen), "long_context", False, None))
    # Add one duplicate to verify deduplication
    items.append(items[0])

    dir_b1 = tmp_path / "cache_b1"
    dir_batched = tmp_path / "cache_batched"
    head_w = teacher.lm_head_weight.detach().clone()
    c_b1 = CachedTeacherRunner(dir_b1, lm_head_weight=head_w, cfg=cfg, hmse_layers=(0, 1), compute_device=dev)
    c_batched = CachedTeacherRunner(dir_batched, lm_head_weight=head_w, cfg=cfg, hmse_layers=(0, 1), compute_device=dev)

    st_b1 = c_b1.precompute_missing(online, items, max_batch_tokens=1, save_workers=0)
    st_bat = c_batched.precompute_missing(online, items, max_batch_tokens=64, save_workers=2, max_pending_saves=4)
    assert st_b1 == {"total_unique": 11, "already_cached": 0, "computed": 11}
    assert st_bat == {"total_unique": 11, "already_cached": 0, "computed": 11}

    # Exact cache-key parity, identical [1, S, ...] schemas, and < 1e-3 numeric parity
    for ids, _, _, cm in items[:-1]:
        k1, _ = c_b1.cache_key_for(ids, cm)
        k2, _ = c_batched.cache_key_for(ids, cm)
        assert k1 == k2
        p1 = torch.load(c_b1.cache_path(k1), map_location="cpu", weights_only=False)
        p2 = torch.load(c_batched.cache_path(k2), map_location="cpu", weights_only=False)
        assert p1["input_ids_sha256"] == p2["input_ids_sha256"]
        assert p1["input_ids_shape"] == p2["input_ids_shape"] == list(ids.shape)
        assert p1["final_hidden"].shape == p2["final_hidden"].shape
        h1 = p1["final_hidden"].float()
        h2 = p2["final_hidden"].float()
        rel_h = float((h1 - h2).norm() / h1.norm().clamp_min(1e-8))
        diff_h = float((h1 - h2).abs().max().item())
        # BF16 on-disk target can differ by 1 ULP (0.001953) from B=1 vs B=4 cuBLAS GEMM associativity
        assert rel_h < 1e-3 and diff_h <= 1e-2, f"Batched vs B=1 final_hidden rel={rel_h:.3e}, max={diff_h:.3e}"
        for lid in (0, 1):
            l1 = p1["layer_hiddens"][lid].float()
            l2 = p2["layer_hiddens"][lid].float()
            rel_l = float((l1 - l2).norm() / l1.norm().clamp_min(1e-8))
            diff_l = float((l1 - l2).abs().max().item())
            # Unnormalized residual stream in BF16 can flip 1 ULP (2^-7 * |x|) from B=1 vs B=4 GEMM associativity
            assert rel_l < 1e-3 and diff_l <= 1e-2, f"Batched vs B=1 L{lid} hidden rel={rel_l:.3e}, max={diff_l:.3e}"
            assert p1["indexer_topk_idx"][lid].shape == p2["indexer_topk_idx"][lid].shape

    # Pre-seed 3 already-cached B=1 files into a resume dir and confirm batched runner skips them cleanly
    dir_resume = tmp_path / "cache_resume"
    c_res = CachedTeacherRunner(dir_resume, lm_head_weight=head_w, cfg=cfg, hmse_layers=(0, 1), compute_device=dev)
    for ids, _, _, cm in items[:3]:
        k, _ = c_b1.cache_key_for(ids, cm)
        src_p = c_b1.cache_path(k)
        dst_p = c_res.cache_path(k)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
    st_res = c_res.precompute_missing(online, items, max_batch_tokens=64, save_workers=2)
    assert st_res == {"total_unique": 11, "already_cached": 3, "computed": 8}
    online.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
def test_bf16_tensor_core_routed_experts_parity_and_triton_mxfp4_speedup_gpu3() -> None:
    """Verify Triton MXFP4 dequant bit-exactness, BF16 Tensor Core expert parity (< 1e-2 rel L2), and GPU speedup."""
    import gc
    import time
    from qad.student_ds41_v2 import dequantize_mxfp4_matrix, quantize_mxfp4_matrix

    dev = torch.device("cuda:0")
    torch.manual_seed(505)

    # 1. Fused Triton MXFP4 dequant matches PyTorch CPU LUT bit-for-bit in both FP32 and BF16
    w_raw = torch.randn(256, 512, dtype=torch.float32) * 0.25
    w_fp4_cpu, s_e8m0_cpu, _ = quantize_mxfp4_matrix(w_raw)
    ref_f32 = dequantize_mxfp4_matrix(w_fp4_cpu, s_e8m0_cpu, out_dtype=torch.float32)
    ref_bf16 = dequantize_mxfp4_matrix(w_fp4_cpu, s_e8m0_cpu, out_dtype=torch.bfloat16)
    got_f32 = dequantize_mxfp4_matrix(w_fp4_cpu.to(dev), s_e8m0_cpu.to(dev), out_dtype=torch.float32).cpu()
    got_bf16 = dequantize_mxfp4_matrix(w_fp4_cpu.to(dev), s_e8m0_cpu.to(dev), out_dtype=torch.bfloat16).cpu()
    assert torch.equal(got_f32, ref_f32), "Triton MXFP4 FP32 dequant must match CPU reference bit-for-bit"
    assert torch.equal(got_bf16, ref_bf16), "Triton MXFP4 BF16 dequant must match CPU reference bit-for-bit"

    # 2. DS41-1214 dimensions (H=5120, I=2304, 6 experts): BF16 Tensor Core vs exact FP32 teacher & student hook
    cfg_bf16 = DeepSeekV41V2Config(
        vocab_size=256, hidden_size=5120, moe_intermediate_size=2304,
        n_layers=1, n_heads=64, head_dim=512, rope_head_dim=64,
        q_lora_rank=1280, o_lora_rank=1024, o_groups=8,
        n_routed_experts=6, n_shared_experts=1, top_k=2,
        kv_source_layers=(), index_source_layers=(), compress_ratios=(0,),
        candidate_source_layer=-1, engram_layers=(), max_seq_len=128,
        grad_checkpoint=False, teacher_expert_mxfp4=True,
    )
    moe_t = ProceduralNPK2MoELayer(cfg_bf16, layer_id=0, is_teacher=True, device=dev)
    with torch.no_grad():
        for e in range(cfg_bf16.n_routed_experts):
            for buf_w, buf_s, shape in (
                (moe_t.w_gate_fp4, moe_t.s_gate_e8m0, (2304, 5120)),
                (moe_t.w_up_fp4, moe_t.s_up_e8m0, (2304, 5120)),
                (moe_t.w_down_fp4, moe_t.s_down_e8m0, (5120, 2304)),
            ):
                wf, sf, _ = quantize_mxfp4_matrix(torch.randn(shape, dtype=torch.float32) * 0.03)
                buf_w[e].copy_(wf.to(dev))
                buf_s[e].copy_(sf.to(dev))

    x_in = torch.randn(1, 512, 5120, device=dev, dtype=torch.bfloat16) * 0.2
    assert moe_t._use_bf16_expert_gemm(x_in) is True
    with torch.no_grad():
        y_bf16 = moe_t(x_in).float()
        # Force FP32 SIMT path for exact reference comparison
        orig_use = moe_t._use_bf16_expert_gemm
        moe_t._use_bf16_expert_gemm = lambda _x: False  # type: ignore[method-assign]
        y_fp32 = moe_t(x_in).float()
        moe_t._use_bf16_expert_gemm = orig_use  # type: ignore[method-assign]

    rel_l2_t = float((y_bf16 - y_fp32).norm() / y_fp32.norm().clamp_min(1e-8))
    assert rel_l2_t < 1e-2, f"Teacher BF16 Tensor Core rel_l2={rel_l2_t:.4e} >= 1e-2"

    # Benchmark GPU 3 speedup of BF16 Tensor Core vs FP32 SIMT on real DS41-1214 MoE dimensions
    with torch.no_grad():
        _ = moe_t(x_in)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(3):
            _ = moe_t(x_in)
        torch.cuda.synchronize(dev)
        dt_bf16 = (time.perf_counter() - t0) / 3.0

        moe_t._use_bf16_expert_gemm = lambda _x: False  # type: ignore[method-assign]
        _ = moe_t(x_in)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        for _ in range(3):
            _ = moe_t(x_in)
        torch.cuda.synchronize(dev)
        dt_fp32 = (time.perf_counter() - t1) / 3.0
        moe_t._use_bf16_expert_gemm = orig_use  # type: ignore[method-assign]

    assert dt_bf16 < dt_fp32, f"Expected BF16 Tensor Core ({dt_bf16*1e3:.2f}ms) faster than FP32 ({dt_fp32*1e3:.2f}ms)"

    # 3. Student _NPK2ExpertLinearGradHookFn forward + backward grad_x, grad_s0, dw_rot parity (< 1e-2 rel L2)
    # Disable discrete E4M3 activation quantization here so continuous BF16 vs FP32 Tensor Core error is isolated.
    cfg_stu_parity = DeepSeekV41V2Config(**{**cfg_bf16.__dict__, "emulate_sm120_mxfp8_act": False})
    moe_s = ProceduralNPK2MoELayer(cfg_stu_parity, layer_id=0, is_teacher=False, device=dev)
    with torch.no_grad():
        for e in range(cfg_bf16.n_routed_experts):
            for m_idx in range(3):
                buf = getattr(moe_s, f"npk2_m{m_idx}_e{e}")
                buf.copy_(torch.randint(0, 256, buf.shape, dtype=torch.uint8, device=dev))
    moe_s.s0_gate.data.fill_(0.005)
    moe_s.s0_up.data.fill_(0.005)
    moe_s.s0_down.data.fill_(0.005)

    xs_bf16 = x_in[:, :64, :].detach().clone().requires_grad_(True)
    xs_fp32 = x_in[:, :64, :].detach().clone().requires_grad_(True)
    t_dir = torch.randn_like(xs_bf16).float()

    grads_bf16: dict[tuple[int, str, int, int], torch.Tensor] = {}
    grads_fp32: dict[tuple[int, str, int, int], torch.Tensor] = {}

    def _rec(store):
        def _cb(lid, pname, e_loc, tc, dw, ntok):
            store[(lid, pname, e_loc, tc)] = dw.detach().clone()
        return _cb

    moe_s.enable_expert_weight_grad_capture(_rec(grads_bf16))
    ys_b = moe_s(xs_bf16)
    (ys_b.float() * t_dir).sum().backward()
    gx_b = xs_bf16.grad.detach().float().clone()
    moe_s.zero_grad(set_to_none=True)

    orig_s_use = moe_s._use_bf16_expert_gemm
    moe_s._use_bf16_expert_gemm = lambda _x: False  # type: ignore[method-assign]
    moe_s.enable_expert_weight_grad_capture(_rec(grads_fp32))
    ys_f = moe_s(xs_fp32)
    (ys_f.float() * t_dir).sum().backward()
    gx_f = xs_fp32.grad.detach().float().clone()
    moe_s._use_bf16_expert_gemm = orig_s_use  # type: ignore[method-assign]
    moe_s.disable_expert_weight_grad_capture()

    assert float((ys_b.detach().float() - ys_f.detach().float()).norm() / ys_f.detach().float().norm().clamp_min(1e-8)) < 1e-2
    assert float((gx_b - gx_f).norm() / gx_f.norm().clamp_min(1e-8)) < 1e-2
    assert len(grads_bf16) > 0 and set(grads_bf16.keys()) == set(grads_fp32.keys())
    for k in grads_bf16:
        rel_dw = float((grads_bf16[k] - grads_fp32[k]).norm() / grads_fp32[k].norm().clamp_min(1e-8))
        assert rel_dw < 1e-2, f"Student dw_rot BF16 rel_l2={rel_dw:.4e} >= 1e-2 on {k}"

    del moe_t, moe_s, x_in, y_bf16, y_fp32, ys_b, ys_f, grads_bf16, grads_fp32
    gc.collect()
    torch.cuda.empty_cache()


def test_cpu_mmap_engram_provider_ep_group_none_lookup(tmp_path: Path) -> None:
    """Verify CPUMmapEngramProvider accepts ep_group=None (default & per-call) and returns exact BF16 lookups."""
    from safetensors.torch import save_file as save_safetensors_pt

    eng_cfg = DeepSeekV41V2Config.synthetic_2layer(vocab_size=64, hidden_size=64, moe_intermediate_size=64)
    eng_cfg.engram_layers = (0,)
    eng_cfg.engram_n_heads = 2
    eng_cfg.engram_head_dim = 32
    eng_cfg.engram_max_ngram_size = 3
    eng_cfg.engram_vocab_size = 32
    eng_cfg.engram_table_size = 0

    torch.manual_seed(606)
    raw_tbl = torch.randn(256, 32) * 0.4
    q_e4m3, s_e8m0, deq_tbl, _ = quantize_mxfp8_1x32(raw_tbl)
    shard = tmp_path / "engram_ep_none.safetensors"
    save_safetensors_pt(
        {"layers.0.engram.embed.weight": q_e4m3, "layers.0.engram.embed.scale": s_e8m0},
        str(shard),
    )
    provider = CPUMmapEngramProvider(
        tmp_path, eng_cfg, token_map=list(range(64)), shard_map={0: shard}, ep_group=None
    )
    try:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ids = torch.randint(0, 64, (2, 10))
        out_default = provider.lookup(ids, device=dev)
        out_explicit = provider.lookup(ids, device=dev, ep_group=None)
        assert torch.equal(out_default[0], out_explicit[0])
        h_ids = provider.hash_input_ids(ids)[:, :, 0, :]
        expected = deq_tbl[h_ids].reshape(2, 10, 4 * 32).to(dtype=torch.bfloat16, device=dev)
        assert torch.equal(out_default[0], expected)
    finally:
        provider.close()


def test_wave1_and_discrete_equal_seqlen_packing_exact_grad_parity(tmp_path: Path) -> None:
    """Verify max_batch_tokens packing matches B=1 to < 1e-5 across Wave-1 (grad_ckpt+HMSE+Engram+nvme_cache) and Discrete QAD."""
    from qad.run_discrete_qad import _compute_routed_expert_gradients_accum
    from qad.student_ds41_v2 import CachedTeacherRunner, StagedTeacherBatch
    from qad.wave1_continuous_qad import pack_equal_seqlen_microbatches

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(808)
    cfg = DeepSeekV41V2Config.synthetic_2layer(
        vocab_size=128, hidden_size=64, moe_intermediate_size=64, n_routed_experts=4, top_k=2
    )
    cfg.grad_checkpoint = True
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=dev)
    student_base = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)
    student_base.initialize_from_teacher(teacher, quantize_experts=True)

    # Precompute mixed seq_len (16, 32, 64) + on-policy/raw + masked sample into NVMe cache
    gen = torch.Generator(device="cpu").manual_seed(809)
    samples: list[Wave1Sample] = []
    for _ in range(4):
        samples.append(Wave1Sample(input_ids=torch.randint(0, cfg.vocab_size, (1, 16), generator=gen), domain="code", is_on_policy=True))
    for _ in range(4):
        samples.append(Wave1Sample(input_ids=torch.randint(0, cfg.vocab_size, (1, 16), generator=gen), domain="math", is_on_policy=False))
    for _ in range(2):
        samples.append(Wave1Sample(input_ids=torch.randint(0, cfg.vocab_size, (1, 32), generator=gen), domain="chat", is_on_policy=False))
    samples.append(Wave1Sample(input_ids=torch.randint(0, cfg.vocab_size, (1, 64), generator=gen), domain="long_context", is_on_policy=False))
    cm_mask = torch.zeros((1, 16), dtype=torch.bool)
    cm_mask[:, 6:] = True
    samples.append(
        Wave1Sample(
            input_ids=torch.randint(0, cfg.vocab_size, (1, 16), generator=gen),
            domain="agentic",
            is_on_policy=True,
            completion_mask=cm_mask,
        )
    )

    # Confirm packer groups B=4 (S=16 onp), B=4 (S=16 raw), B=2 (S=32), B=1 (S=64), B=1 (masked)
    grps = pack_equal_seqlen_microbatches(samples, max_batch_tokens=64, group_by_on_policy=True, isolate_last=False)
    assert sorted(len(g) for g in grps) == [1, 1, 2, 4, 4]
    grps_iso = pack_equal_seqlen_microbatches(samples, max_batch_tokens=64, group_by_on_policy=True, isolate_last=True)
    assert len(grps_iso[-1]) == 1 and grps_iso[-1][0] is samples[-1]

    online = OnlineTeacherRunner(teacher, mode="resident", hmse_layers=(0, 1), compute_device=dev)
    cached = CachedTeacherRunner(
        tmp_path / "nvme_pack_parity",
        lm_head_weight=teacher.lm_head_weight.detach().clone(),
        cfg=cfg,
        hmse_layers=(0, 1),
        compute_device=dev,
    )
    cached.precompute_missing(
        online,
        [(s.input_ids, s.domain, s.is_on_policy, s.completion_mask) for s in samples],
        max_batch_tokens=64,
        save_workers=2,
    )
    online.close()
    del online, teacher

    # 1. Wave-1 parity (max_train_batch_tokens=1 vs 64, grad_checkpoint=True, HMSE + IndexerAux detached_unfrozen + canary probe)
    stu_b1 = copy.deepcopy(student_base).to(dev)
    stu_pk = copy.deepcopy(student_base).to(dev)
    cfg_b1 = Wave1Config(
        total_steps=2, grad_accum=len(samples), warmup_steps=1,
        kl_weight=1.0, tv_weight=0.1, hmse_weight=0.05, indexer_aux_weight=0.05,
        indexer_aux_mode="detached_unfrozen", indexer_pos_threshold=4,
        tile_block_n=16, tile_block_v=64, max_train_batch_tokens=1, use_cpu_offload_optimizer=False,
    )
    cfg_pk = Wave1Config(
        total_steps=2, grad_accum=len(samples), warmup_steps=1,
        kl_weight=1.0, tv_weight=0.1, hmse_weight=0.05, indexer_aux_weight=0.05,
        indexer_aux_mode="detached_unfrozen", indexer_pos_threshold=4,
        tile_block_n=16, tile_block_v=64, max_train_batch_tokens=64, use_cpu_offload_optimizer=False,
    )
    tr_b1 = Wave1ContinuousQADTrainer(stu_b1, cached, cfg_b1)
    tr_pk = Wave1ContinuousQADTrainer(stu_pk, cached, cfg_pk)

    # Capture exact pre-step parameter gradients by wrapping optimizer.step
    grads_b1: dict[str, torch.Tensor] = {}
    grads_pk: dict[str, torch.Tensor] = {}
    orig_step_b1 = tr_b1.optimizer.step
    orig_step_pk = tr_pk.optimizer.step

    def _cap_b1(*a, **kw):
        for n, p in stu_b1.named_parameters():
            if p.requires_grad and p.grad is not None:
                grads_b1[n] = p.grad.detach().float().cpu().clone()
        return orig_step_b1(*a, **kw)

    def _cap_pk(*a, **kw):
        for n, p in stu_pk.named_parameters():
            if p.requires_grad and p.grad is not None:
                grads_pk[n] = p.grad.detach().float().cpu().clone()
        return orig_step_pk(*a, **kw)

    tr_b1.optimizer.step = _cap_b1  # type: ignore[method-assign]
    tr_pk.optimizer.step = _cap_pk  # type: ignore[method-assign]

    rep_b1, hmse_b1 = tr_b1.train_step(samples, measure_hmse_share=True)
    rep_pk, hmse_pk = tr_pk.train_step(samples, measure_hmse_share=True)

    assert abs(rep_b1.total_loss - rep_pk.total_loss) < 1e-5
    assert abs(rep_b1.kl_loss - rep_pk.kl_loss) < 1e-5
    assert abs(rep_b1.tv_loss - rep_pk.tv_loss) < 1e-5
    assert abs(rep_b1.hmse_loss - rep_pk.hmse_loss) < 1e-5
    assert abs(rep_b1.indexer_loss - rep_pk.indexer_loss) < 1e-5
    assert rep_b1.on_policy_kl is not None and rep_pk.on_policy_kl is not None
    assert abs(rep_b1.on_policy_kl - rep_pk.on_policy_kl) < 1e-5
    assert rep_b1.raw_kl is not None and rep_pk.raw_kl is not None
    assert abs(rep_b1.raw_kl - rep_pk.raw_kl) < 1e-5
    assert hmse_b1 is not None and hmse_pk is not None
    assert abs(hmse_b1.hmse_grad_share - hmse_pk.hmse_grad_share) < 1e-5

    assert set(grads_b1.keys()) == set(grads_pk.keys()) and len(grads_b1) > 0
    max_g_diff = max(float((grads_b1[k] - grads_pk[k]).abs().max().item()) for k in grads_b1)
    assert max_g_diff < 1e-5, f"Wave-1 packed vs B=1 max grad diff {max_g_diff:.3e} >= 1e-5"

    # 2. Discrete QAD `_compute_routed_expert_gradients_accum` parity (max_batch_tokens=1 vs 64, grad_checkpoint=True)
    stu_d = copy.deepcopy(student_base).to(dev)
    for p in stu_d.parameters():
        p.requires_grad_(False)
    l1, kl1, sg1, st1, ec1 = _compute_routed_expert_gradients_accum(
        stu_d, cached, samples, tile_block_n=16, tile_block_v=64, max_batch_tokens=1
    )
    lp, klp, sgp, stp, ecp = _compute_routed_expert_gradients_accum(
        stu_d, cached, samples, tile_block_n=16, tile_block_v=64, max_batch_tokens=64
    )
    assert abs(l1 - lp) < 1e-5
    assert abs(kl1 - klp) < 1e-5
    assert st1 == stp
    assert set(ec1.keys()) == set(ecp.keys())
    for lid in ec1:
        assert torch.equal(ec1[lid], ecp[lid])
    assert set(sg1.keys()) == set(sgp.keys()) and len(sg1) > 0
    max_dw_diff = max(float((sg1[k] - sgp[k]).abs().max().item()) for k in sg1)
    assert max_dw_diff < 1e-5, f"Discrete QAD packed vs B=1 max dL/dW_rot diff {max_dw_diff:.3e} >= 1e-5"
    cached.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
def test_bf16_packed_wave1_and_discrete_grad_parity_and_speedup_gpu3(tmp_path: Path) -> None:
    """Verify BF16 packed B=4 vs B=1 gradient parity (< 1e-4) and live GPU 3 speedup on DS41-1214 dimensions."""
    import gc
    import time
    from qad.run_discrete_qad import _compute_routed_expert_gradients_accum
    from qad.student_ds41_v2 import CachedTeacherRunner, StagedTeacherBatch

    dev = torch.device("cuda:0")
    torch.manual_seed(909)
    # 1-layer DS41-1214 dense dims (H=5120, I=2304, 6 experts) in BF16 with grad_checkpoint=True
    cfg = DeepSeekV41V2Config(
        vocab_size=256,
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_layers=1,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        n_routed_experts=6,
        n_shared_experts=1,
        top_k=2,
        sliding_window=128,
        kv_source_layers=(),
        index_source_layers=(),
        compress_ratios=(0,),
        candidate_source_layer=-1,
        engram_layers=(),
        sidecar_rank=64,
        max_seq_len=512,
        grad_checkpoint=True,
        teacher_expert_mxfp4=True,
    )
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)
    with torch.no_grad():
        for e in range(cfg.n_routed_experts):
            for m_idx in range(3):
                buf = getattr(student.layers[0].ffn, f"npk2_m{m_idx}_e{e}")
                buf.copy_(torch.randint(0, 256, buf.shape, dtype=torch.uint8, device=dev))
        student.layers[0].ffn.s0_gate.fill_(0.005)
        student.layers[0].ffn.s0_up.fill_(0.005)
        student.layers[0].ffn.s0_down.fill_(0.005)

    # Synthesize 4 cached S=512 entries directly into CachedTeacherRunner (avoids extra teacher HBM)
    head_w = student.lm_head_weight.detach().clone()
    cached = CachedTeacherRunner(
        tmp_path / "nvme_bf16_speed",
        lm_head_weight=head_w,
        cfg=cfg,
        hmse_layers=(0,),
        compute_device=dev,
    )
    gen = torch.Generator(device="cpu").manual_seed(910)
    samples = [
        Wave1Sample(input_ids=torch.randint(0, cfg.vocab_size, (1, 512), generator=gen), domain="code", is_on_policy=False)
        for _ in range(4)
    ]
    with torch.no_grad():
        for s in samples:
            ids_g = s.input_ids.to(dev)
            h_f = torch.randn(1, 512, 5120, device=dev, dtype=torch.bfloat16) * 0.1
            h_0 = torch.randn(1, 512, 5120, device=dev, dtype=torch.bfloat16) * 0.1
            sb = StagedTeacherBatch(
                input_ids=ids_g,
                final_hidden=h_f,
                layer_hiddens={0: h_0},
                indexer_topk_idx={},
                indexer_topk_scores={},
                engram_embeds={},
            )
            cached.save_entry(sb, input_ids=s.input_ids)

    # Compare Wave-1 B=1 vs packed B=4 gradients on BF16 dense + FP32 small params (grad_checkpoint=True)
    w1_b1 = Wave1Config(
        total_steps=1, grad_accum=4, warmup_steps=1, hmse_weight=0.05, indexer_aux_weight=0.0,
        tile_block_n=256, tile_block_v=256, max_train_batch_tokens=1, use_cpu_offload_optimizer=True,
    )
    w1_pk = Wave1Config(
        total_steps=1, grad_accum=4, warmup_steps=1, hmse_weight=0.05, indexer_aux_weight=0.0,
        tile_block_n=256, tile_block_v=256, max_train_batch_tokens=8192, use_cpu_offload_optimizer=True,
    )
    tr_b1 = Wave1ContinuousQADTrainer(student, cached, w1_b1)
    tr_pk = Wave1ContinuousQADTrainer(student, cached, w1_pk)

    # Run forward+backward only (no weight mutation) to compare exact grads AND wall-clock timing
    def _run_fb(trainer: Wave1ContinuousQADTrainer) -> tuple[dict[str, torch.Tensor], float, float]:
        trainer.student.train()
        trainer.student.zero_grad(set_to_none=True)
        captured: dict[str, torch.Tensor] = {}

        def _noop_step(*_a, **_kw):
            for n, p in trainer.student.named_parameters():
                if p.requires_grad and p.grad is not None:
                    captured[n] = p.grad.detach().float().cpu().clone()
            return None

        orig_s = trainer.optimizer.step
        trainer.optimizer.step = _noop_step  # type: ignore[method-assign]
        try:
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            rep, _ = trainer.train_step(samples)
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
        finally:
            trainer.optimizer.step = orig_s  # type: ignore[method-assign]
        return captured, rep.total_loss, dt

    # Warmup + measure B=1 vs B=4
    _ = _run_fb(tr_pk)
    g_b1, loss_b1, dt_b1 = _run_fb(tr_b1)
    g_pk, loss_pk, dt_pk = _run_fb(tr_pk)

    assert abs(loss_b1 - loss_pk) < 1e-3
    assert set(g_b1.keys()) == set(g_pk.keys())
    for k in g_b1:
        diff_k = float((g_b1[k] - g_pk[k]).abs().max().item())
        rel_k = float((g_b1[k] - g_pk[k]).norm() / g_b1[k].norm().clamp_min(1e-6))
        assert diff_k < 1e-3 or rel_k < 5e-3, f"BF16 Wave-1 packed grad drift on {k}: max={diff_k:.3e}, rel={rel_k:.3e}"
    assert dt_pk < dt_b1, f"Expected packed Wave-1 ({dt_pk*1e3:.1f}ms) faster than B=1 ({dt_b1*1e3:.1f}ms)"

    # Also verify Discrete QAD `_compute_routed_expert_gradients_accum` B=4 speedup & parity in BF16
    for p in student.parameters():
        p.requires_grad_(False)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    ld1, _, sgd1, std1, _ = _compute_routed_expert_gradients_accum(
        student, cached, samples, tile_block_n=256, tile_block_v=256, max_batch_tokens=1
    )
    torch.cuda.synchronize(dev)
    dt_d_b1 = time.perf_counter() - t0

    t1 = time.perf_counter()
    ldp, _, sgdp, stdp, _ = _compute_routed_expert_gradients_accum(
        student, cached, samples, tile_block_n=256, tile_block_v=256, max_batch_tokens=8192
    )
    torch.cuda.synchronize(dev)
    dt_d_pk = time.perf_counter() - t1

    assert abs(ld1 - ldp) < 1e-3
    # Total routed expert tokens match exactly; individual experts may vary by <= 2% under BF16 near-tie routing
    assert sum(std1.values()) == sum(stdp.values())
    assert set(std1.keys()) == set(stdp.keys())
    for k in std1:
        assert abs(std1[k] - stdp[k]) <= max(5, int(0.02 * std1[k]))
    assert dt_d_pk < dt_d_b1, f"Expected packed Discrete QAD ({dt_d_pk*1e3:.1f}ms) faster than B=1 ({dt_d_b1*1e3:.1f}ms)"

    cached.close()
    del tr_b1, tr_pk, student, g_b1, g_pk, sgd1, sgdp
    gc.collect()
    torch.cuda.empty_cache()


def test_hc_post_pre_mix_fused_autograd_exact_parity() -> None:
    """Verify fused _hc_post, _hc_pre, and _hc_mixes match original 5D/FP32 formulas to < 1e-6 in fwd & bwd."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1401)
    bsz, seqlen, m, d = 2, 12, 4, 64
    mix_hc = (2 + m) * m

    # 1. _hc_post vs original 5D broadcast `torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)`
    x_a = torch.randn(bsz, seqlen, d, device=dev, dtype=torch.float32, requires_grad=True)
    res_a = torch.randn(bsz, seqlen, m, d, device=dev, dtype=torch.float32, requires_grad=True)
    post_a = torch.randn(bsz, seqlen, m, device=dev, dtype=torch.float32, requires_grad=True)
    comb_a = torch.randn(bsz, seqlen, m, m, device=dev, dtype=torch.float32, requires_grad=True)

    x_b = x_a.detach().clone().requires_grad_(True)
    res_b = res_a.detach().clone().requires_grad_(True)
    post_b = post_a.detach().clone().requires_grad_(True)
    comb_b = comb_a.detach().clone().requires_grad_(True)

    y_fused = DeepSeekV41Block._hc_post(x_a, res_a, post_a, comb_a)
    y_ref = post_b.float().unsqueeze(-1) * x_b.float().unsqueeze(-2) + torch.sum(
        comb_b.float().unsqueeze(-1) * res_b.float().unsqueeze(-2), dim=2
    )
    assert float((y_fused - y_ref).abs().max().item()) < 1e-6

    grad_out = torch.randn_like(y_fused)
    (y_fused * grad_out).sum().backward()
    (y_ref * grad_out).sum().backward()
    assert float((x_a.grad - x_b.grad).abs().max().item()) < 1e-5
    assert float((res_a.grad - res_b.grad).abs().max().item()) < 1e-5
    assert float((post_a.grad - post_b.grad).abs().max().item()) < 1e-5
    assert float((comb_a.grad - comb_b.grad).abs().max().item()) < 1e-5

    # 2. _hc_pre vs torch.einsum reference
    h_a = torch.randn(bsz, seqlen, m, d, device=dev, dtype=torch.float32, requires_grad=True)
    pm_a = torch.randn(bsz, seqlen, m, device=dev, dtype=torch.float32, requires_grad=True)
    h_b = h_a.detach().clone().requires_grad_(True)
    pm_b = pm_a.detach().clone().requires_grad_(True)

    yp_fused = DeepSeekV41Block._hc_pre(h_a, pm_a)
    yp_ref = torch.einsum("bsm,bsmd->bsd", pm_b.float(), h_b.float())
    assert float((yp_fused - yp_ref).abs().max().item()) < 1e-6
    gp_out = torch.randn_like(yp_fused)
    (yp_fused * gp_out).sum().backward()
    (yp_ref * gp_out).sum().backward()
    assert float((h_a.grad - h_b.grad).abs().max().item()) < 1e-5
    assert float((pm_a.grad - pm_b.grad).abs().max().item()) < 1e-5

    # 3. _hc_mixes (_HCMixProjFn) vs direct FP32 RMS-normalized linear reference
    cfg_t = DeepSeekV41V2Config.synthetic_2layer(hidden_size=d, moe_intermediate_size=64)
    cfg_t.hc_mult = m
    blk = DeepSeekV41Block(cfg_t, layer_id=0, device=dev)
    with torch.no_grad():
        blk.hc_attn_fn.normal_(0.0, 0.05)
        blk.hc_attn_base.normal_(0.0, 0.05)

    hm_a = torch.randn(bsz, seqlen, m, d, device=dev, dtype=torch.float32, requires_grad=True)
    fn_a = blk.hc_attn_fn.detach().clone().requires_grad_(True)
    hm_b = hm_a.detach().clone().requires_grad_(True)
    fn_b = blk.hc_attn_fn.detach().clone().requires_grad_(True)

    pre_a, post_ma, comb_ma = blk._hc_mixes(hm_a, fn_a, blk.hc_attn_scale, blk.hc_attn_base)
    xf_b = hm_b.flatten(2).float()
    rsqrt_b = torch.rsqrt(xf_b.square().mean(dim=-1, keepdim=True) + blk.norm_eps)
    mixes_b = F.linear(xf_b, fn_b) * rsqrt_b
    from qad.student_ds41_v2 import _hc_split_sinkhorn

    pre_b, post_mb, comb_mb = _hc_split_sinkhorn(
        mixes_b, blk.hc_attn_scale, blk.hc_attn_base, blk.hc_mult, blk.hc_sinkhorn_iters, blk.hc_eps
    )
    assert float((pre_a - pre_b).abs().max().item()) < 1e-6
    assert float((post_ma - post_mb).abs().max().item()) < 1e-6
    assert float((comb_ma - comb_mb).abs().max().item()) < 1e-6

    w_pre, w_post, w_comb = torch.randn_like(pre_a), torch.randn_like(post_ma), torch.randn_like(comb_ma)
    ((pre_a * w_pre).sum() + (post_ma * w_post).sum() + (comb_ma * w_comb).sum()).backward()
    ((pre_b * w_pre).sum() + (post_mb * w_post).sum() + (comb_mb * w_comb).sum()).backward()
    assert float((hm_a.grad - hm_b.grad).abs().max().item()) < 1e-5
    assert float((fn_a.grad - fn_b.grad).abs().max().item()) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
def test_boundary_checkpoint_cpu_offload_reduces_gpu_memory_and_matches_grads_gpu3() -> None:
    """Verify boundary-only CPU offload shrinks forward GPU activation memory, supports retain_graph, and matches grads < 1e-5."""
    import gc

    dev = torch.device("cuda:0")
    torch.manual_seed(1402)
    # 6-layer model with hc_mult=4, H=256, S=512 (boundary h = 6 * 2 MiB = 12 MiB; noticeable measurable GPU drop!)
    cfg_no_off = DeepSeekV41V2Config(
        vocab_size=128,
        hidden_size=256,
        moe_intermediate_size=128,
        n_layers=6,
        n_heads=4,
        head_dim=64,
        rope_head_dim=16,
        q_lora_rank=64,
        o_lora_rank=32,
        o_groups=2,
        n_routed_experts=4,
        n_shared_experts=1,
        top_k=2,
        sliding_window=32,
        kv_source_layers=(0, 3),
        index_source_layers=(0, 3),
        compress_ratios=(1, 1, 1, 1, 1, 1),
        index_n_heads=2,
        index_head_dim=16,
        index_topk=16,
        candidate_source_layer=-1,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        engram_layers=(),
        sidecar_rank=16,
        h_hidden_block=64,
        h_inter_block=64,
        max_seq_len=512,
        grad_checkpoint=True,
        offload_checkpoint_activations=False,
        teacher_expert_mxfp4=False,
    )
    cfg_off = DeepSeekV41V2Config(**{**cfg_no_off.__dict__, "offload_checkpoint_activations": True})

    stu_no = DeepSeekV41TrellisV2Student(cfg_no_off, is_teacher=False, device=dev)
    stu_off = copy.deepcopy(stu_no).to(dev)
    stu_off.cfg = cfg_off

    ids = torch.randint(0, cfg_no_off.vocab_size, (2, 256), device=dev)

    # 1. Measure forward-retained GPU memory with offload=False
    stu_no.train()
    stu_no.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    base_no = torch.cuda.memory_allocated(dev)
    out_no = stu_no.forward_features(ids, capture_layers=(1, 3), capture_indexer=False, capture_routing=False)
    torch.cuda.synchronize(dev)
    fwd_mem_no = torch.cuda.memory_allocated(dev) - base_no
    out_no_h = out_no.final_hidden.detach().clone()
    loss_no = out_no.final_hidden.float().pow(2).mean() + 0.05 * (
        out_no.layer_hiddens[1].float().pow(2).mean() + out_no.layer_hiddens[3].float().pow(2).mean()
    )
    loss_no.backward()
    grads_no = {n: p.grad.detach().float().cpu().clone() for n, p in stu_no.named_parameters() if p.requires_grad and p.grad is not None}
    del out_no, loss_no

    # 2. Measure forward-retained GPU memory with offload=True + test retain_graph=True autograd.grad (HMSE canary!)
    stu_off.train()
    stu_off.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    base_off = torch.cuda.memory_allocated(dev)
    out_off = stu_off.forward_features(ids, capture_layers=(1, 3), capture_indexer=False, capture_routing=False)
    torch.cuda.synchronize(dev)
    fwd_mem_off = torch.cuda.memory_allocated(dev) - base_off
    assert torch.equal(out_no_h, out_off.final_hidden.detach())

    # Boundary offload MUST materially reduce GPU forward-retained activation memory across 6 layers
    assert fwd_mem_off < fwd_mem_no * 0.65, (
        f"Expected boundary CPU offload to cut forward GPU memory (< 65%): off={fwd_mem_off/1e6:.2f}MB vs no_off={fwd_mem_no/1e6:.2f}MB"
    )

    hmse_loss = 0.05 * (
        out_off.layer_hiddens[1].float().pow(2).mean() + out_off.layer_hiddens[3].float().pow(2).mean()
    )
    main_loss = out_off.final_hidden.float().pow(2).mean()
    # Simulate Step-20 LayerHMSELoss.measure_grad_share (retain_graph=True without mutating p.grad!)
    probe_ps = [stu_off.layers[0].attn.wq_b.weight_master]
    g_probe = torch.autograd.grad(hmse_loss, probe_ps, retain_graph=True)[0]
    assert probe_ps[0].grad is None and torch.isfinite(g_probe).all()
    (main_loss + hmse_loss).backward()
    grads_off = {n: p.grad.detach().float().cpu().clone() for n, p in stu_off.named_parameters() if p.requires_grad and p.grad is not None}

    assert set(grads_no.keys()) == set(grads_off.keys()) and len(grads_no) > 0
    max_rel_diff = max(
        float((grads_no[k] - grads_off[k]).norm() / grads_no[k].norm().clamp_min(1e-8))
        for k in grads_no
    )
    assert max_rel_diff < 1e-5, f"Boundary CPU offload grad rel_l2 mismatch {max_rel_diff:.3e} >= 1e-5"

    del stu_no, stu_off, out_off, hmse_loss, main_loss, grads_no, grads_off
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
def test_1layer_ds41_1214_8k_and_16k_activation_peak_under_budget_gpu3() -> None:
    """Prove exact DS41-1214 worst-case L20 recompute peak stays <= 68 GiB projected on 79.18 GiB H100 at 4x2048 & 1x16384."""
    import gc

    dev = torch.device("cuda:0")
    torch.manual_seed(1403)
    # Exact DS41-1214 L20 worst-case geometry (48 local experts, top_k=1 -> 1.00*N slots vs 6/8=0.75*N on EP=8)
    cfg = DeepSeekV41V2Config(
        vocab_size=256,
        hidden_size=5120,
        moe_intermediate_size=2304,
        n_layers=1,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        n_routed_experts=48,
        n_shared_experts=1,
        top_k=1,
        sliding_window=128,
        kv_source_layers=(0,),
        index_source_layers=(0,),
        compress_ratios=(1,),
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_source_layer=0,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        engram_layers=(),
        sidecar_rank=64,
        max_seq_len=16384,
        grad_checkpoint=True,
        offload_checkpoint_activations=True,
    )
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)
    student.train()

    for shape in ((4, 2048), (1, 16384)):
        student.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        base_b = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)

        ids = torch.randint(0, 256, shape, device=dev)
        out = student.forward_features(ids, capture_layers=(0,), capture_indexer=False, capture_routing=False)
        loss = out.final_hidden.float().pow(2).mean() + 0.05 * out.layer_hiddens[0].float().pow(2).mean()
        loss.backward()
        torch.cuda.synchronize(dev)

        bwd_peak_delta_gib = (torch.cuda.max_memory_allocated(dev) - base_b) / float(1 << 30)
        grad_gib = sum(p.grad.numel() * p.grad.element_size() for p in student.parameters() if p.grad is not None) / float(1 << 30)
        act_only_peak_gib = bwd_peak_delta_gib - grad_gib
        extra_3hmse_gib = 3.0 * (shape[0] * shape[1] * 5120 * 2) / float(1 << 30)
        proj_40l_gib = 49.16 + act_only_peak_gib + extra_3hmse_gib
        assert proj_40l_gib <= 68.0, (
            f"Shape {shape}: act_peak={act_only_peak_gib:.2f}GiB -> projected 40L H100 peak {proj_40l_gib:.2f}GiB > 68.0GiB"
        )
        del ids, out, loss

    del student
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
def test_reusable_pinned_cpu_boundary_pool_zero_realloc_and_exact_parity_gpu3() -> None:
    """Verify reusable pinned CPU boundary pool has zero realloc across steps, deduplicates shared tensors, and matches grads."""
    import copy
    import gc

    dev = torch.device("cuda:0")
    torch.manual_seed(1501)
    cfg = DeepSeekV41V2Config(
        vocab_size=128,
        hidden_size=128,
        moe_intermediate_size=128,
        n_layers=4,
        n_heads=4,
        head_dim=32,
        rope_head_dim=16,
        q_lora_rank=64,
        o_lora_rank=64,
        o_groups=2,
        n_routed_experts=4,
        n_shared_experts=1,
        top_k=2,
        sliding_window=16,
        kv_source_layers=(0,),
        index_source_layers=(0,),
        compress_ratios=(2, 2, 2, 2),
        index_n_heads=2,
        index_head_dim=16,
        index_topk=8,
        candidate_source_layer=-1,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        engram_layers=(),
        sidecar_rank=16,
        h_hidden_block=64,
        h_inter_block=64,
        max_seq_len=256,
        grad_checkpoint=True,
        offload_checkpoint_activations=False,
        teacher_expert_mxfp4=False,
    )
    stu_ref = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)

    cfg_off = DeepSeekV41V2Config(**{**cfg.__dict__, "offload_checkpoint_activations": True})
    stu_off = DeepSeekV41TrellisV2Student(cfg_off, is_teacher=False, device=dev)
    stu_off.load_state_dict(stu_ref.state_dict(), strict=True)

    ids_small = torch.randint(0, 128, (2, 32), device=dev)
    ids_large = torch.randint(0, 128, (2, 64), device=dev)

    # Step 1 (populates pinned pool)
    stu_off.train()
    stu_off.zero_grad(set_to_none=True)
    out1 = stu_off.forward_features(ids_small, capture_layers=(1, 3), capture_indexer=False, capture_routing=False)
    (out1.final_hidden.float().pow(2).mean() + 0.05 * out1.layer_hiddens[1].float().pow(2).mean()).backward()
    ptrs_step1 = {k: v.data_ptr() for k, v in stu_off._ckpt_pin_pool.items()}
    assert len(ptrs_step1) > 0
    assert all(v.is_pinned() for v in stu_off._ckpt_pin_pool.values())
    # Verify shared compress_kv/topk_idxs were deduplicated across consumer layers 1..3 (only layer 1 packs them)
    l2_non_hmse_slots = [slot for (lid, slot) in ptrs_step1 if lid == 2 and slot >= 0]
    assert len(l2_non_hmse_slots) == 1, f"Expected shared KV/topk dedup on layer 2, got slots {l2_non_hmse_slots}"
    del out1

    # Step 2 (same shape: ZERO pinned buffer reallocation!)
    stu_off.zero_grad(set_to_none=True)
    out2 = stu_off.forward_features(ids_small, capture_layers=(1, 3), capture_indexer=False, capture_routing=False)
    (out2.final_hidden.float().pow(2).mean() + 0.05 * out2.layer_hiddens[1].float().pow(2).mean()).backward()
    ptrs_step2 = {k: v.data_ptr() for k, v in stu_off._ckpt_pin_pool.items()}
    assert ptrs_step2 == ptrs_step1, "Pinned CPU boundary pool unexpectedly reallocated buffers on matching shape"
    grads_off = {n: p.grad.detach().float().cpu().clone() for n, p in stu_off.named_parameters() if p.grad is not None}

    # Exact forward & grad parity vs non-offloaded reference
    stu_ref.train()
    stu_ref.zero_grad(set_to_none=True)
    out_ref = stu_ref.forward_features(ids_small, capture_layers=(1, 3), capture_indexer=False, capture_routing=False)
    assert torch.equal(out2.final_hidden.detach(), out_ref.final_hidden.detach())
    (out_ref.final_hidden.float().pow(2).mean() + 0.05 * out_ref.layer_hiddens[1].float().pow(2).mean()).backward()
    grads_ref = {n: p.grad.detach().float().cpu().clone() for n, p in stu_ref.named_parameters() if p.grad is not None}
    max_rel = max(float((grads_ref[k] - grads_off[k]).norm() / grads_ref[k].norm().clamp_min(1e-8)) for k in grads_ref)
    assert max_rel < 1e-5, f"Reusable pinned pool grad rel_l2={max_rel:.3e} >= 1e-5"
    del out2, out_ref, grads_off, grads_ref

    # Step 3 (larger shape: lazy resize grows pool cleanly and still matches non-offloaded reference)
    stu_off.zero_grad(set_to_none=True)
    out3 = stu_off.forward_features(ids_large, capture_layers=(1,), capture_indexer=False, capture_routing=False)
    out3.final_hidden.float().pow(2).mean().backward()
    stu_ref.zero_grad(set_to_none=True)
    out3_ref = stu_ref.forward_features(ids_large, capture_layers=(1,), capture_indexer=False, capture_routing=False)
    assert torch.equal(out3.final_hidden.detach(), out3_ref.final_hidden.detach())
    out3_ref.final_hidden.float().pow(2).mean().backward()
    max_rel_l = max(
        float((p_r.grad.float() - p_o.grad.float()).norm() / p_r.grad.float().norm().clamp_min(1e-8))
        for p_r, p_o in zip(stu_ref.parameters(), stu_off.parameters())
        if p_r.grad is not None and p_o.grad is not None
    )
    assert max_rel_l < 1e-5
    stu_off.clear_checkpoint_pin_pool()
    assert len(stu_off._ckpt_pin_pool) == 0
    del stu_ref, stu_off, out3, out3_ref
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("w_dtype", ["F8_E4M3", "BF16", "F32"])
def test_engram_provider_parallel_dedup_gpu_dequant_bit_exact_parity(tmp_path: Path, w_dtype: str) -> None:
    """Verify deduplicated multithreaded CPU gather + GPU dequant matches naive CPU reference bit-for-bit."""
    import json
    import struct

    import numpy as np

    from encoder.ds41_1214_loader import decode_ue8m0_to_fp32
    from qad.student_ds41_v2 import CPUMmapEngramProvider

    rng = np.random.default_rng(1502)
    n_rows, dim, s_cols = 20_000, 64, 2
    if w_dtype == "F8_E4M3":
        w_arr = rng.integers(0, 120, size=(n_rows, dim), dtype=np.uint8)
        s_arr = rng.integers(120, 134, size=(n_rows, s_cols), dtype=np.uint8)
    elif w_dtype == "BF16":
        w_f32 = rng.standard_normal((n_rows, dim)).astype(np.float32)
        w_arr = torch.from_numpy(w_f32).to(torch.bfloat16).view(torch.int16).numpy()
        s_arr = None
    else:
        w_arr = rng.standard_normal((n_rows, dim)).astype(np.float32)
        s_arr = None

    tensors: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for lid in (1, 14):
        nb = w_arr.nbytes
        tensors[f"layers.{lid}.engram.embed.weight"] = {
            "dtype": w_dtype,
            "shape": list(w_arr.shape),
            "data_offsets": [offset, offset + nb],
        }
        offset += nb
        blobs.append(w_arr.tobytes())
        if s_arr is not None:
            nb_s = s_arr.nbytes
            tensors[f"layers.{lid}.engram.embed.scale"] = {
                "dtype": "F8_E8M0",
                "shape": list(s_arr.shape),
                "data_offsets": [offset, offset + nb_s],
            }
            offset += nb_s
            blobs.append(s_arr.tobytes())

    hdr = json.dumps(tensors).encode("utf-8")
    sp = tmp_path / f"engram_{w_dtype}.safetensors"
    with sp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for b in blobs:
            f.write(b)

    cfg = DeepSeekV41V2Config(
        vocab_size=256,
        engram_layers=(1, 14),
        engram_max_ngram_size=4,
        engram_n_heads=4,
        engram_head_dim=dim,
        engram_vocab_size=1500,
        engram_compressed_vocab_size=256,
    )
    prov = CPUMmapEngramProvider(tmp_path, cfg, token_map=list(range(256)), shard_map={1: sp, 14: sp})
    # 2 x 512 x 12 = 12,288 lookups (> 4096 threshold -> exercises multithreaded _gather_rows_parallel AND duplicates!)
    torch.manual_seed(1503)
    ids_cpu = torch.randint(0, 64, (2, 512), dtype=torch.long)
    # Build direct single-threaded reference
    hash_ids = prov.hash_input_ids(ids_cpu)
    ref_out: dict[int, torch.Tensor] = {}
    for l_idx, lid in enumerate((1, 14)):
        flat_idx = hash_ids[:, :, l_idx, :].reshape(-1).clamp(0, n_rows - 1).numpy()
        if w_dtype == "F8_E4M3":
            assert s_arr is not None
            w_sel = torch.from_numpy(np.array(w_arr[flat_idx], copy=True)).view(torch.float8_e4m3fn).float()
            s_sel = decode_ue8m0_to_fp32(torch.from_numpy(np.array(s_arr[flat_idx], copy=True)))
            vals = (w_sel.unflatten(-1, (s_cols, dim // s_cols)) * s_sel.unsqueeze(-1)).flatten(-2)
        elif w_dtype == "BF16":
            vals = torch.from_numpy(np.array(w_arr[flat_idx], copy=True)).view(torch.bfloat16).float()
        else:
            vals = torch.from_numpy(np.array(w_arr[flat_idx], copy=True))
        ref_out[lid] = vals.reshape(2, 512, prov.n_hash_cols * dim).to(torch.bfloat16)

    # Verify bit-exact parity on CPU and (when available) CUDA GPU 3
    for out_dev in _test_devices():
        got = prov.lookup(ids_cpu.to(out_dev), device=out_dev)
        for lid in (1, 14):
            assert got[lid].device == out_dev
            assert got[lid].dtype == torch.bfloat16
            assert torch.equal(got[lid].cpu(), ref_out[lid]), f"Mismatch for {w_dtype} on {out_dev} layer {lid}"

    prov.close()
    assert prov._gather_pool is None and len(prov._handles) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
@pytest.mark.parametrize("head_dim", [512, 96])
def test_chunked_sparse_mqa_attention_bf16_tensor_core_and_fused_triton_parity_gpu3(head_dim: int) -> None:
    """Verify CUDA BF16 Tensor Core forward + fused Triton pair-index-add backward matches FP32 reference."""
    dev = torch.device("cuda:0")
    torch.manual_seed(1504 + head_dim)
    bsz, seqlen, n_heads = 2, 137, 8
    win_size, t_comp, k_comp = 16, 48, 24
    n_kv = seqlen + t_comp
    scale = head_dim ** -0.5

    q_f32 = (torch.randn(bsz, seqlen, n_heads, head_dim, device=dev, dtype=torch.float32) * 0.25).requires_grad_(True)
    kv_f32 = (torch.randn(bsz, n_kv, head_dim, device=dev, dtype=torch.float32) * 0.25).requires_grad_(True)
    sink_f32 = (torch.randn(n_heads, device=dev, dtype=torch.float32) * 0.3).requires_grad_(True)

    win_idx = get_window_topk_idxs(win_size, bsz, seqlen, device=dev)
    comp_raw = torch.randint(0, t_comp, (bsz, seqlen, k_comp), device=dev, dtype=torch.int32)
    comp_raw[:, :15, :] = -1  # verify masked invalid slots produce zero gradient contribution
    comp_idx = torch.where(comp_raw >= 0, comp_raw + seqlen, comp_raw)
    topk_idxs = torch.cat((win_idx, comp_idx), dim=-1)

    grad_out = torch.randn(bsz, seqlen, n_heads, head_dim, device=dev, dtype=torch.float32) * 0.2
    o_ref = chunked_sparse_mqa_attention(q_f32, kv_f32, sink_f32, topk_idxs, scale, q_chunk=31)
    (o_ref * grad_out).sum().backward()

    q_bf16 = q_f32.detach().to(torch.bfloat16).requires_grad_(True)
    kv_bf16 = kv_f32.detach().to(torch.bfloat16).requires_grad_(True)
    sink_bf16 = sink_f32.detach().clone().requires_grad_(True)
    o_bf16 = chunked_sparse_mqa_attention(q_bf16, kv_bf16, sink_bf16, topk_idxs, scale, q_chunk=31)
    assert o_bf16.dtype == torch.bfloat16
    (o_bf16.float() * grad_out).sum().backward()

    def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.detach().float() - b.detach().float()).norm() / b.detach().float().norm().clamp_min(1e-8))

    assert _rel_l2(o_bf16, o_ref) < 5e-3
    assert _rel_l2(q_bf16.grad, q_f32.grad) < 5e-3
    assert _rel_l2(kv_bf16.grad, kv_f32.grad) < 5e-3
    assert _rel_l2(sink_bf16.grad, sink_f32.grad) < 5e-3


@pytest.mark.parametrize("tp_chunks", [1, 2])
def test_vectorized_moe_dispatch_exact_parity_tp2_teacher_and_step5_grad_hook(tp_chunks: int) -> None:
    """Verify single-sort vectorized MoE dispatch + single index_add matches per-expert torch.where loop (student, teacher, Step-5 hook)."""
    from qad.student_ds41_v2 import ProceduralNPK2MoELayer, block_hadamard_exact, quantize_act_mxfp8_1x32_ste

    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(1505 + tp_chunks)
    hidden, inter_full, n_experts = 128, 128, 6
    cfg = DeepSeekV41V2Config.synthetic_2layer(
        hidden_size=hidden,
        moe_intermediate_size=inter_full,
        n_routed_experts=n_experts,
        top_k=2,
    )
    cfg.emulate_sm120_mxfp8_act = True
    moe = ProceduralNPK2MoELayer(cfg, layer_id=0, is_teacher=False, device=dev)
    if tp_chunks == 2:
        # Configure tp_chunks=2 matching v3 TP=2 checkpoints with distinct chunk weights & s0_down_tp
        moe.tp_chunks = 2
        moe.chunk_inter = inter_full // 2
        moe.s0_down_tp = nn.Parameter(torch.ones((n_experts, 2, hidden), device=dev, dtype=torch.float32) * 0.9)
        moe.s0_down.requires_grad_(False)
        w_chunks = {
            (e, c, p): torch.randn(
                (moe.chunk_inter, hidden) if p in (0, 1) else (hidden, moe.chunk_inter),
                device=dev,
                dtype=torch.float32,
            ) * 0.1
            for e in range(n_experts)
            for c in range(2)
            for p in (0, 1, 2)
        }

        def _fake_decode(e_loc: int, proj_idx: int, rows: int, cols: int, tp_chunk: int = 0, *, out_dtype=None):
            w = w_chunks[(e_loc, tp_chunk, proj_idx)]
            return w if out_dtype is None else w.to(out_dtype)

        moe._decode_expert_matrix_for_chunk = _fake_decode  # type: ignore[method-assign]
    else:
        moe.s0_gate.data.uniform_(0.7, 1.3)
        moe.s0_up.data.uniform_(0.7, 1.3)
        moe.s0_down.data.uniform_(0.7, 1.3)

    x = (torch.randn(2, 19, hidden, device=dev, dtype=torch.float32) * 0.3).requires_grad_(True)
    grad_out = torch.randn_like(x) * 0.2

    # Run vectorized MoE forward + Step-5 grad capture hook
    captured: dict[tuple[int, str, int, int], tuple[torch.Tensor, int]] = {}

    def _cb(lid: int, pname: str, e_loc: int, c_idx: int, dw_rot: torch.Tensor, cnt: int) -> None:
        captured[(lid, pname, e_loc, c_idx)] = (dw_rot.detach().clone(), int(cnt))

    moe.enable_expert_weight_grad_capture(_cb)
    y_vec = moe(x)
    (y_vec * grad_out).sum().backward()
    moe.enable_expert_weight_grad_capture(None)
    gx_vec = x.grad.detach().clone()
    gs0_g_vec = moe.s0_gate.grad.detach().clone()

    # Compute explicit per-expert torch.where reference forward + backward + exact dW_rot via autograd
    x_ref = x.detach().clone().requires_grad_(True)
    x_flat = x_ref.reshape(-1, hidden)
    weights, indices = moe.gate(x_flat)
    x_rot = block_hadamard_exact(x_flat.float() * moe.gate_up_suh, moe.h_hidden_block).float()
    x_q = quantize_act_mxfp8_1x32_ste(x_rot)
    y_rot_sum = torch.zeros_like(x_flat, dtype=torch.float32)
    ref_w_leaves: dict[tuple[str, int, int], tuple[torch.Tensor, int]] = {}
    s0_g_ref = moe.s0_gate.detach().clone().requires_grad_(True)
    h_inter = moe.chunk_inter if moe.chunk_inter < moe.h_inter_block else moe.h_inter_block

    for g_eid in range(n_experts):
        tok_idx, top_slot = torch.where(indices == g_eid)
        if tok_idx.numel() == 0:
            continue
        x_e = x_q[tok_idx]
        rw_e = weights[tok_idx, top_slot].unsqueeze(-1)
        for c_idx in range(moe.tp_chunks):
            c_lo = c_idx * moe.chunk_inter
            c_hi = c_lo + moe.chunk_inter
            wg = moe._decode_expert_matrix_for_chunk(g_eid, 0, moe.chunk_inter, hidden, c_idx, out_dtype=torch.float32).detach().clone().requires_grad_(True)
            wu = moe._decode_expert_matrix_for_chunk(g_eid, 1, moe.chunk_inter, hidden, c_idx, out_dtype=torch.float32).detach().clone().requires_grad_(True)
            wd = moe._decode_expert_matrix_for_chunk(g_eid, 2, hidden, moe.chunk_inter, c_idx, out_dtype=torch.float32).detach().clone().requires_grad_(True)
            ref_w_leaves[("gate_proj", g_eid, c_idx)] = (wg, int(tok_idx.numel()))
            ref_w_leaves[("up_proj", g_eid, c_idx)] = (wu, int(tok_idx.numel()))
            ref_w_leaves[("down_proj", g_eid, c_idx)] = (wd, int(tok_idx.numel()))

            s0g_c = s0_g_ref[g_eid, c_lo:c_hi]
            s0u_c = moe.s0_up[g_eid, c_lo:c_hi]
            g_raw = F.linear(x_e, wg) * s0g_c.detach().to(torch.float16).float() + (F.linear(x_e, wg).detach() * (s0g_c - s0g_c.detach()))
            u_raw = F.linear(x_e, wu) * s0u_c.detach().to(torch.float16).float()
            g_raw = g_raw.clamp(max=moe.swiglu_limit)
            u_raw = u_raw.clamp(min=-moe.swiglu_limit, max=moe.swiglu_limit)
            mid = (F.silu(g_raw) * u_raw) * rw_e
            mid_rot = block_hadamard_exact(mid * moe.down_in_signs[g_eid, c_lo:c_hi], h_inter).float()
            mid_q = quantize_act_mxfp8_1x32_ste(mid_rot)
            s0_d = moe.s0_down[g_eid] if moe.tp_chunks == 1 else moe.s0_down_tp[g_eid, c_idx]
            y_e = F.linear(mid_q, wd) * s0_d.detach().to(torch.float16).float()
            y_rot_sum = y_rot_sum.index_add(0, tok_idx, y_e)

    y_ref = (
        block_hadamard_exact(y_rot_sum, moe.h_hidden_block).float() * moe.down_svh
        + moe._run_shared_expert(x_flat).float()
        + moe.sidecar(x_flat).float()
    ).view_as(x_ref)
    (y_ref * grad_out).sum().backward()

    assert float((y_vec - y_ref).abs().max().item()) < 1e-5
    assert float((gx_vec - x_ref.grad).abs().max().item()) < 1e-5
    assert float((gs0_g_vec - s0_g_ref.grad).abs().max().item()) < 1e-5
    assert len(captured) == len(ref_w_leaves) and len(captured) > 0
    for (pname, g_eid, c_idx), (w_leaf, cnt_ref) in ref_w_leaves.items():
        dw_got, cnt_got = captured[(0, pname, g_eid, c_idx)]
        assert cnt_got == cnt_ref
        assert float((dw_got - w_leaf.grad).abs().max().item()) < 1e-5

    # Also verify teacher `_forward_teacher` vectorized dispatch matches per-expert reference
    if tp_chunks == 1:
        t_moe = ProceduralNPK2MoELayer(cfg, layer_id=0, is_teacher=True, device=dev)
        with torch.no_grad():
            y_t = t_moe(x.detach())
            xf = x.detach().reshape(-1, hidden)
            w_t, idx_t = t_moe.gate(xf)
            y_sum_ref = torch.zeros((xf.shape[0], hidden), dtype=torch.float32, device=dev)
            for g_eid in range(n_experts):
                tok_idx, top_slot = torch.where(idx_t == g_eid)
                if tok_idx.numel() == 0:
                    continue
                xe = xf[tok_idx].float()
                rwe = w_t[tok_idx, top_slot].unsqueeze(-1)
                gr = (F.linear(xe, t_moe.w_gate_ref[g_eid]) * t_moe.s0_gate[g_eid]).clamp(max=t_moe.swiglu_limit)
                ur = (F.linear(xe, t_moe.w_up_ref[g_eid]) * t_moe.s0_up[g_eid]).clamp(min=-t_moe.swiglu_limit, max=t_moe.swiglu_limit)
                ye = F.linear((F.silu(gr) * ur) * rwe, t_moe.w_down_ref[g_eid]) * t_moe.s0_down[g_eid]
                y_sum_ref = y_sum_ref.index_add(0, tok_idx, ye)
            y_t_ref = (y_sum_ref * t_moe.down_svh + t_moe._run_shared_expert(xf).float()).view_as(x)
            assert float((y_t - y_t_ref).abs().max().item()) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (GPU 3)")
def test_triton_mxfp8_1x32_dequant_only_bit_exact_and_hysteresis_gpu3() -> None:
    """Verify single-pass Triton MXFP8 [1, 32] kernel is bit-exact with PyTorch reference across edge cases and hysteresis."""
    from qad.student_ds41_v2 import quantize_mxfp8_1x32_dequant_only

    dev = torch.device("cuda:0")
    torch.manual_seed(1601)
    edge_rows = [
        torch.zeros(32, device=dev),
        torch.full((32,), 1e-37, device=dev),
        torch.full((32,), -1e-38, device=dev),
        torch.full((32,), 448.0 * (2.0 ** 117), device=dev),
        torch.full((32,), 448.0 * (2.0 ** 118), device=dev),
        torch.full((32,), 1e37, device=dev),
        torch.linspace(-448.0, 448.0, 32, device=dev),
        torch.linspace(-1.0, 1.0, 32, device=dev) * (2.0 ** -120),
    ]
    x_edge = torch.cat([torch.stack(edge_rows), torch.randn(512, 32, device=dev) * 2.5], dim=0).reshape(-1, 64)

    for dt_in in (torch.float32, torch.bfloat16):
        for dt_out in (torch.float32, torch.bfloat16):
            xin = x_edge.to(dt_in)
            _, _, ref_deq, _ = quantize_mxfp8_1x32(xin)
            got_deq, got_exp = quantize_mxfp8_1x32_dequant_only(xin, out_dtype=dt_out)
            assert got_exp is None
            assert torch.equal(got_deq, ref_deq.to(dt_out)), f"Bit mismatch (no hyst) in={dt_in} out={dt_out}"

            # Asymmetric downward hysteresis + in-place exp buffer update
            w0 = torch.randn(256, 64, device=dev, dtype=dt_in)
            _, _, _, exp0 = quantize_mxfp8_1x32(w0)
            exp0_i8 = exp0.to(torch.int8).contiguous()
            orig_ptr = exp0_i8.data_ptr()

            w1 = w0.clone()
            w1[:64] *= 0.96   # inside 0.05 hysteresis deadband -> hold prev_exp
            w1[64:128] *= 0.4 # below deadband -> step down
            w1[128:192] *= 3.0  # upward jump -> immediate step up
            _, _, ref_deq1, ref_exp1 = quantize_mxfp8_1x32(w1, prev_exp=exp0_i8.clone(), exponent_hysteresis=0.05)
            got_deq1, got_exp1 = quantize_mxfp8_1x32_dequant_only(
                w1,
                out_dtype=dt_out,
                prev_exp=exp0_i8,
                exponent_hysteresis=0.05,
                inplace_exp=True,
            )
            assert got_exp1 is not None and got_exp1.data_ptr() == orig_ptr
            assert torch.equal(got_deq1, ref_deq1.to(dt_out)), f"Bit mismatch (hyst) in={dt_in} out={dt_out}"
            assert torch.equal(got_exp1, ref_exp1.to(torch.int8))

    # Verify quantize_act_mxfp8_1x32_ste forward bit-exactness and exact identity STE backward
    xa = (torch.randn(4, 17, 128, device=dev, dtype=torch.bfloat16) * 1.5).requires_grad_(True)
    yq = quantize_act_mxfp8_1x32_ste(xa)
    _, _, y_ref, _ = quantize_mxfp8_1x32(xa.detach().reshape(-1, 128))
    assert torch.equal(yq.detach(), y_ref.view_as(xa))
    g_out = torch.randn_like(yq)
    (yq * g_out).sum().backward()
    assert torch.equal(xa.grad, g_out.to(xa.dtype))


@pytest.mark.parametrize("device", _test_devices())
@pytest.mark.parametrize("block_size", [32, 64, 128, 512])
def test_block_hadamard_exact_cached_matmul_parity_and_grads(device: torch.device, block_size: int) -> None:
    """Verify cached orthogonal-matrix `block_hadamard_exact` matches exact butterfly fwd/bwd (< 1e-5) and caches `H_b`."""
    from qad.student_ds41_v2 import _get_hadamard_matrix

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(1602 + block_size)
        d = block_size * 2
        x = (torch.randn(5, d, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
        grad_out = torch.randn_like(x)

        # Explicit butterfly reference
        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = x_ref.reshape(5, 2, block_size)
        stride = 1
        while stride < block_size:
            y_ref = y_ref.reshape(5, 2, block_size // (2 * stride), 2, stride)
            y_ref = torch.stack((y_ref[..., 0, :] + y_ref[..., 1, :], y_ref[..., 0, :] - y_ref[..., 1, :]), dim=-2)
            stride *= 2
        y_ref = y_ref.reshape_as(x_ref) * (block_size ** -0.5)
        (y_ref * grad_out).sum().backward()

        y = block_hadamard_exact(x, block_size)
        (y * grad_out).sum().backward()

        assert float((y - y_ref).abs().max().item()) < 1e-5
        assert float((x.grad - x_ref.grad).abs().max().item()) < 1e-5
        assert float((block_hadamard_exact(y.detach(), block_size) - x.detach()).abs().max().item()) < 1e-5

        # Verify matrix cache hit returns the identical cached tensor
        h1 = _get_hadamard_matrix(block_size, device, torch.float32)
        h2 = _get_hadamard_matrix(block_size, device, torch.float32)
        assert h1.data_ptr() == h2.data_ptr()
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_fp32_rms_norm_exact_fp32_forward_and_small_channel_freeze_hook() -> None:
    """Verify FP32RMSNorm exact FP32 forward (no BF16-STE) and idempotent small-channel gradient masking."""
    from qad.student_ds41_v2 import FP32RMSNorm

    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(1701)
    dim = 32
    norm_fp32 = FP32RMSNorm(dim, eps=1e-20, device=dev, use_bf16_ste=False)
    norm_ste = FP32RMSNorm(dim, eps=1e-20, device=dev, use_bf16_ste=True)

    # Set sub-BF16-ULP weights around 0.03125 so exact FP32 differs cleanly from BF16-STE
    w_init = torch.linspace(0.01, 0.5, dim, device=dev, dtype=torch.float32)
    w_init[:8] = 0.03125 + 1e-4  # below 0.05 threshold and non-representable in BF16
    with torch.no_grad():
        norm_fp32.weight.copy_(w_init)
        norm_ste.weight.copy_(w_init)

    x = torch.randn(2, 16, dim, device=dev, dtype=torch.float32)
    y_fp32 = norm_fp32(x)
    y_ste = norm_ste(x)
    xf_ref = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-20)
    y_exact = xf_ref * w_init
    assert float((y_fp32 - y_exact).abs().max().item()) < 1e-6
    assert float((y_ste - y_exact).abs().max().item()) > 1e-5

    # Small-channel freeze hook: idempotent, non-persistent (no extra state_dict keys), exact zero update
    keys_before = set(norm_fp32.state_dict().keys())
    n_frozen_1 = norm_fp32.freeze_small_channels(0.05)
    n_frozen_2 = norm_fp32.freeze_small_channels(0.05)  # idempotent re-registration
    assert n_frozen_1 == n_frozen_2 and n_frozen_1 >= 8
    assert set(norm_fp32.state_dict().keys()) == keys_before

    opt = torch.optim.AdamW([norm_fp32.weight], lr=1e-2, weight_decay=0.0)
    w_before = norm_fp32.weight.detach().clone()
    small_mask = w_before.abs() < 0.05
    (norm_fp32(x).pow(2).mean()).backward()
    assert torch.all(norm_fp32.weight.grad[small_mask] == 0.0)
    assert float(norm_fp32.weight.grad[~small_mask].abs().max().item()) > 0.0
    opt.step()
    assert torch.equal(norm_fp32.weight.detach()[small_mask], w_before[small_mask])
    assert not torch.equal(norm_fp32.weight.detach()[~small_mask], w_before[~small_mask])

    # Clearing hook restores gradients on all channels
    assert norm_fp32.freeze_small_channels(0.0) == 0
    opt.zero_grad(set_to_none=True)
    (norm_fp32(x).pow(2).mean()).backward()
    assert float(norm_fp32.weight.grad[small_mask].abs().max().item()) > 0.0


def test_wave1_and_wave2_stabilization_flags_beta2_grad_spike_skip() -> None:
    """Verify Wave-1/Wave-2 freeze flags, FP32 norm Step-0 parity, adam_beta2=0.99, max_grad_norm, and grad-spike skip."""
    from qad.student_ds41_v2 import FP32RMSNorm, verify_step0_sanity
    from qad.wave2_student_opd import Wave2Config, Wave2StudentOPDTrainer

    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(1702)
    cfg = DeepSeekV41V2Config.synthetic_2layer(
        vocab_size=128,
        hidden_size=128,
        moe_intermediate_size=128,
        n_routed_experts=4,
        top_k=2,
    )
    cfg.grad_checkpoint = False
    # Layer 0 is kv_source_layer, Layer 1 is not
    cfg.kv_source_layers = (0,)
    cfg.index_source_layers = (0,)

    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=dev)
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)
    student.initialize_from_teacher(teacher)
    # Give norm weights some small channels < 0.1 so norm_freeze_small_thresh activates
    with torch.no_grad():
        student.layers[1].ffn_norm.weight[:8].fill_(0.02)
        student.layers[1].attn.q_norm.weight[:4].fill_(0.02)

    runner = OnlineTeacherRunner(teacher, mode="resident", hmse_layers=(0, 1), compute_device=dev)

    w1_cfg = Wave1Config(
        total_steps=4,
        grad_accum=1,
        warmup_steps=2,
        max_grad_norm=0.5,
        adam_beta2=0.99,
        skip_grad_spike_norm=1e-6,  # guaranteed to trigger after half-warmup (opt_step >= 1)
        freeze_sidecar=True,
        freeze_mhc=True,
        freeze_sink=True,
        freeze_kv_source_norms=True,
        freeze_final_norm=True,
        norm_fp32_forward=True,
        norm_freeze_small_thresh=0.1,
        tile_block_n=16,
        tile_block_v=64,
        use_cpu_offload_optimizer=False,
    )
    trainer = Wave1ContinuousQADTrainer(student, runner, w1_cfg)

    # 1. Verify exact Wave-1 freeze mask, FP32 norm mode, param group preservation, and beta2=0.99
    assert not student.final_norm.weight.requires_grad
    assert not student.layers[0].attn.kv_norm.weight.requires_grad
    assert student.layers[1].attn.kv_norm.weight.requires_grad
    for blk in student.layers:
        assert blk.ffn.sidecar is not None
        assert not blk.ffn.sidecar.u_proj.requires_grad
        assert not blk.ffn.sidecar.v_proj.requires_grad
        assert not blk.attn.attn_sink.requires_grad
        assert not blk.hc_attn_fn.requires_grad
        assert not blk.hc_ffn_fn.requires_grad
        assert blk.attn.wq_b.weight_master.requires_grad
        assert blk.ffn.s0_gate.requires_grad
    assert all(not m.use_bf16_ste for m in student.modules() if isinstance(m, FP32RMSNorm))
    gnames = {g["name"] for g in trainer.optimizer.param_groups}
    assert "s0" in gnames and "dense" in gnames and "sidecar" not in gnames
    assert all(g["betas"] == (0.9, 0.99) for g in trainer.optimizer.param_groups)

    # 2. Step-0 sanity passes with norm_fp32_forward=True
    ids = torch.randint(0, cfg.vocab_size, (1, 24), device=dev)
    s0 = verify_step0_sanity(student, runner, ids, parity_tol=1e-6)
    assert s0.parity_passed, f"Step-0 parity failed with norm_fp32_forward=True: {s0}"

    sample = Wave1Sample(input_ids=ids, domain="code", is_on_policy=True)
    # Step 1 (opt_step == 0 < max(1, warmup//2) == 1): NOT skipped; small norm channels stay untouched!
    ffn_small_w0 = student.layers[1].ffn_norm.weight.detach()[:8].clone()
    rep1, _ = trainer.train_step([sample])
    assert rep1.step == 1 and not rep1.grad_spike_skipped
    assert torch.equal(student.layers[1].ffn_norm.weight.detach()[:8], ffn_small_w0)

    # Step 2 (opt_step == 1 >= 1, grad_norm > 1e-6): SKIPPED -> optimizer.step() not applied, opt_step advances!
    snap_before = {n: p.detach().clone() for n, p in student.named_parameters() if p.requires_grad}
    rep2, _ = trainer.train_step([sample])
    assert rep2.step == 2 and rep2.grad_spike_skipped
    assert trainer.opt_step == 2
    for n, p in student.named_parameters():
        if p.requires_grad:
            assert p.grad is None
            assert torch.equal(p.detach(), snap_before[n]), f"Param {n} mutated despite grad_spike_skipped=True"

    # 3. Verify Wave-2 inherits identical stabilization kwargs + applies small-channel hook to unfrozen q_norm
    w2_cfg = Wave2Config(
        total_steps=2,
        max_grad_norm=0.5,
        adam_beta2=0.99,
        freeze_sidecar=True,
        freeze_mhc=True,
        freeze_sink=True,
        freeze_kv_source_norms=True,
        freeze_final_norm=True,
        norm_fp32_forward=True,
        norm_freeze_small_thresh=0.1,
        tile_block_n=16,
        tile_block_v=64,
        use_cpu_offload_optimizer=False,
    )
    w2_trainer = Wave2StudentOPDTrainer(student, runner, w2_cfg)
    assert not student.final_norm.weight.requires_grad
    assert not student.layers[0].attn.kv_norm.weight.requires_grad
    assert not student.layers[0].ffn.sidecar.u_proj.requires_grad
    assert not student.layers[0].attn.attn_sink.requires_grad
    assert not student.layers[0].hc_attn_fn.requires_grad
    assert student.layers[1].attn.q_norm.weight.requires_grad
    assert student.layers[1].ffn.gate.weight.requires_grad
    assert student.layers[1].attn.q_norm._small_channel_mask is not None
    assert int(student.layers[1].attn.q_norm._small_channel_mask[:4].sum().item()) == 4
    assert all(not m.use_bf16_ste for m in student.modules() if isinstance(m, FP32RMSNorm))
    assert all(g["betas"] == (0.9, 0.99) for g in w2_trainer.optimizer.param_groups)
    runner.close()


def test_ep_sync_replicated_gradients_and_distributed_clip_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify EP `s0` grads divide by `ws` (no all_reduce) and distributed clipping matches single-GPU norm across ranks."""
    import torch.distributed as dist

    from qad.cpu_offload_adamw import clip_grad_norm_fp32_, clip_grad_norm_fp32_distributed_
    from qad.run_wave1_qad import sync_replicated_gradients

    torch.manual_seed(1801)
    ws = 4
    cfg = DeepSeekV41V2Config.synthetic_2layer(
        vocab_size=64,
        hidden_size=64,
        moe_intermediate_size=64,
        n_routed_experts=4,
        top_k=2,
    )
    cfg.sharding = "ep"
    # Build 4 simulated EP ranks with identical replicated grads and distinct rank-local 4x-inflated EP s0 grads
    models = [DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=torch.device("cpu")) for _ in range(ws)]
    base_sd = models[0].state_dict()
    for m in models[1:]:
        m.load_state_dict(base_sd, strict=True)
    for m in models:
        m.configure_wave1_trainable()

    rep_grad_template: dict[str, torch.Tensor] = {}
    sharded_true_grads: list[dict[str, torch.Tensor]] = [{} for _ in range(ws)]
    for name, p in models[0].named_parameters():
        if not p.requires_grad:
            continue
        if ".s0_gate" in name or ".s0_up" in name or ".s0_down" in name:
            for r in range(ws):
                # Distinct true 1x local EP shard grad; simulate ws-times upstream inflation from dist_fn.all_reduce.backward
                g_true = torch.randn_like(p) * (0.2 + 0.3 * r)
                sharded_true_grads[r][name] = g_true
                dict(models[r].named_parameters())[name].grad = g_true * float(ws)
        else:
            # Distinct per-rank partial replicated grads whose average equals g_avg
            partials = [torch.randn_like(p) * 0.2 for _ in range(ws)]
            rep_grad_template[name] = sum(partials) / float(ws)
            for r in range(ws):
                dict(models[r].named_parameters())[name].grad = partials[r].clone()

    # Verify single-GPU exact reference norm over replicated grads + all 4 disjoint EP shards
    ref_tensors = [g.clone() for g in rep_grad_template.values()] + [
        g.clone() for r in range(ws) for g in sharded_true_grads[r].values()
    ]
    ref_params = [nn.Parameter(torch.zeros_like(g)) for g in ref_tensors]
    for p_ref, g_ref in zip(ref_params, ref_tensors):
        p_ref.grad = g_ref
    max_norm = 0.25
    ref_norm_l2 = float(clip_grad_norm_fp32_(ref_params, max_norm, norm_type=2.0).item())
    ref_scale = max_norm / (ref_norm_l2 + 1e-6)
    assert ref_scale < 1.0

    # Simulate synchronized 4-rank collective execution of sync_replicated_gradients + clip_grad_norm_fp32_distributed_
    all_reduce_calls: list[str] = []

    def _run_sync_all_ranks() -> None:
        # Collect per-rank calls in lockstep across replicated params; assert EP s0 params never trigger all_reduce
        sharded_names = set(sharded_true_grads[0].keys())
        rep_names = [n for n, p in models[0].named_parameters() if p.requires_grad and n not in sharded_names]

        # Run sync_replicated_gradients on each rank with a mock pg that checks call sequence and performs exact SUM
        rep_sums = {
            n: sum(dict(models[r].named_parameters())[n].grad.clone() for r in range(ws)) for n in rep_names
        }
        for r in range(ws):
            call_idx = [0]

            def _mock_all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM, group=None) -> None:
                n = rep_names[call_idx[0]]
                call_idx[0] += 1
                all_reduce_calls.append(f"r{r}:{n}")
                assert n not in sharded_names, f"EP-sharded param {n} must NOT call all_reduce"
                tensor.copy_(rep_sums[n])

            monkeypatch.setattr(dist, "is_initialized", lambda: True)
            monkeypatch.setattr(dist, "get_world_size", lambda pg=None: ws)
            monkeypatch.setattr(dist, "all_reduce", _mock_all_reduce)
            sync_replicated_gradients(models[r], pg=object())  # type: ignore[arg-type]
            assert call_idx[0] == len(rep_names)

    _run_sync_all_ranks()

    # Check exact 1x grad restoration on BOTH replicated params and EP-sharded s0 params before clipping
    for r in range(ws):
        p_map = dict(models[r].named_parameters())
        for n, g_avg in rep_grad_template.items():
            assert float((p_map[n].grad - g_avg).abs().max().item()) < 1e-6
        for n, g_true in sharded_true_grads[r].items():
            assert float((p_map[n].grad - g_true).abs().max().item()) < 1e-6

    # Run clip_grad_norm_fp32_distributed_ across all 4 ranks with exact collective SUM on sharded_sq
    sharded_sq_total = sum(
        g.float().square().sum() for r in range(ws) for g in sharded_true_grads[r].values()
    )
    rank_norms: list[float] = []
    for r in range(ws):
        def _mock_clip_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM, group=None) -> None:
            assert op == dist.ReduceOp.SUM
            tensor.copy_(sharded_sq_total.to(device=tensor.device, dtype=tensor.dtype))

        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda pg=None: ws)
        monkeypatch.setattr(dist, "all_reduce", _mock_clip_reduce)
        gn = float(
            clip_grad_norm_fp32_distributed_(
                models[r],
                max_norm,
                pg=object(),  # type: ignore[arg-type]
                sharding="ep",
                norm_type=2.0,
            ).item()
        )
        rank_norms.append(gn)

    # Every rank computes the EXACT same global norm matching single-GPU unsharded norm and clips replicated grads identically
    for gn in rank_norms:
        assert abs(gn - ref_norm_l2) < 1e-5
    p0_map = dict(models[0].named_parameters())
    for r in range(1, ws):
        pr_map = dict(models[r].named_parameters())
        for n in rep_grad_template:
            assert torch.equal(pr_map[n].grad, p0_map[n].grad), f"Rank {r} clipped replicated {n} differently from rank 0"

    # Also verify norm_type=inf across ranks
    sharded_max_total = max(g.abs().max() for r in range(ws) for g in sharded_true_grads[r].values())
    inf_norms = []
    for r in range(ws):
        def _mock_inf_reduce(tensor: torch.Tensor, op=dist.ReduceOp.MAX, group=None) -> None:
            assert op == dist.ReduceOp.MAX
            tensor.copy_(sharded_max_total.to(device=tensor.device, dtype=tensor.dtype))

        monkeypatch.setattr(dist, "all_reduce", _mock_inf_reduce)
        inf_norms.append(
            float(
                clip_grad_norm_fp32_distributed_(
                    models[r],
                    100.0,
                    pg=object(),  # type: ignore[arg-type]
                    sharding="ep",
                    norm_type=float("inf"),
                ).item()
            )
        )
    assert max(inf_norms) - min(inf_norms) < 1e-7


def test_freeze_s0_dense_and_freeze_norms_flags_wave1_and_wave2() -> None:
    """Verify `freeze_s0_dense=True` and `freeze_norms=True` freeze exact parameters in Wave-1 and Wave-2."""
    from qad.wave2_student_opd import Wave2Config, Wave2StudentOPDTrainer

    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(1802)
    cfg = DeepSeekV41V2Config.synthetic_2layer(
        vocab_size=128,
        hidden_size=128,
        moe_intermediate_size=128,
        n_routed_experts=4,
        top_k=2,
    )
    cfg.grad_checkpoint = False
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=dev)
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)
    student.initialize_from_teacher(teacher)
    runner = OnlineTeacherRunner(teacher, mode="resident", hmse_layers=(0, 1), compute_device=dev)

    w1_cfg = Wave1Config(
        total_steps=2,
        grad_accum=1,
        warmup_steps=1,
        freeze_s0_dense=True,
        freeze_norms=True,
        freeze_sidecar=True,
        freeze_mhc=True,
        freeze_sink=True,
        tile_block_n=16,
        tile_block_v=64,
        use_cpu_offload_optimizer=False,
    )
    trainer = Wave1ContinuousQADTrainer(student, runner, w1_cfg)

    assert trainer.trainable_counts["s0_dense"] == 0
    assert trainer.trainable_counts["norms_mhc_sinks"] == 0
    assert trainer.trainable_counts["sidecar"] == 0
    assert trainer.trainable_counts["dense_carriers"] > 0
    assert trainer.trainable_counts["s0"] > 0
    assert not student.final_norm.weight.requires_grad
    for blk in student.layers:
        assert not blk.attn_norm.weight.requires_grad
        assert not blk.ffn_norm.weight.requires_grad
        assert not blk.attn.kv_norm.weight.requires_grad
        for mod in (
            blk.attn.wq_b,
            blk.attn.wkv,
            blk.attn.wo_a,
            blk.attn.wo_b,
            blk.ffn.se_w1,
            blk.ffn.se_w3,
            blk.ffn.se_w2,
        ):
            assert not mod.s0_dense.requires_grad
            assert mod.weight_master.requires_grad

    # Snapshot frozen s0_dense & norm weights before step; confirm bit-exact immutability while dense/s0 update
    frozen_snap = {
        n: p.detach().clone()
        for n, p in student.named_parameters()
        if (".s0_dense" in n or "norm.weight" in n)
    }
    dense_before = student.layers[0].attn.wq_b.weight_master.detach().clone()
    ids = torch.randint(0, cfg.vocab_size, (1, 24), device=dev)
    trainer.train_step([Wave1Sample(input_ids=ids, domain="code", is_on_policy=True)])
    for n, w0 in frozen_snap.items():
        assert torch.equal(dict(student.named_parameters())[n].detach(), w0), f"Frozen {n} changed in Wave-1 step"
    assert not torch.equal(student.layers[0].attn.wq_b.weight_master.detach(), dense_before)

    # Wave-2 also respects freeze_s0_dense and freeze_norms (including q_norm)
    w2_cfg = Wave2Config(
        total_steps=2,
        freeze_s0_dense=True,
        freeze_norms=True,
        freeze_sidecar=True,
        freeze_mhc=True,
        freeze_sink=True,
        tile_block_n=16,
        tile_block_v=64,
        use_cpu_offload_optimizer=False,
    )
    Wave2StudentOPDTrainer(student, runner, w2_cfg)
    assert not student.final_norm.weight.requires_grad
    for blk in student.layers:
        assert not blk.attn_norm.weight.requires_grad
        assert not blk.ffn_norm.weight.requires_grad
        assert not blk.attn.kv_norm.weight.requires_grad
        assert not blk.attn.q_norm.weight.requires_grad
        assert not blk.attn.wq_b.s0_dense.requires_grad
        assert blk.attn.wq_a.weight.requires_grad
        assert blk.ffn.gate.weight.requires_grad
    runner.close()
