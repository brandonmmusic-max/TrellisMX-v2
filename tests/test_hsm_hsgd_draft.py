"""Unit and integration tests for post-QAD HSM + HSGD + MTP-D draft alignment."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, safe_open

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qad.hsm_hsgd_draft_align import (  # noqa: E402
    PRODUCTION_TEMPERATURE,
    REQUIRED_DRAFT_SPLIT,
    HSMHSGDConfig,
    HSMHSGDDraftAligner,
    HiddenStateGradientDetach,
    HiddenStateMixer,
    LocalSparkMTPDraftModule,
    anneal_tv_kl_schedule,
    assert_draft_split,
    assert_production_temperature,
    assert_target_frozen,
    compute_t1_tv_kl_loss,
    estimate_hsm_vs_ttt_activation_bytes,
    evaluate_t1_multistep_acceptance,
    make_serving_sampler_transform,
    stochastic_gradient_detach,
)
from qad.mtp_d_adapters import (  # noqa: E402
    DSV41_HIDDEN_SIZE,
    MAX_ADAPTER_VRAM_MIB,
    REQUIRED_GLOBAL_KV_TAP_SUFFIXES,
    TRELLISMX_V2_CODEC_LABEL,
    TRELLISMX_V2_SCHEMA_VERSION,
    MTPDAdapterBank,
    MTPDAdapterConfig,
    StepIndexedLoRA,
    StepIndexedRMSNorm,
    fold_global_kv_tap_state_dict,
    verify_draft_artifact_binding,
)


# ---------------------------------------------------------------------------
# 1. MTP-D Adapter VRAM Budget, Zero-Init Identity, and Mergeability
# ---------------------------------------------------------------------------


def test_mtp_d_full_ds41_vram_budget_under_15_mib() -> None:
    """Full DS41 H=5120, K=7 MTP-D adapter bank must remain strictly below 15 MiB."""
    cfg_bf16 = MTPDAdapterConfig(
        hidden_size=DSV41_HIDDEN_SIZE,
        num_steps=7,
        hidden_lora_rank=32,
        tap_lora_rank=16,
        enable_pre_mtp0_tap_adapter=True,
        tap_placement="pre_mtp0",
        dtype="bfloat16",
    )
    bank_bf16 = MTPDAdapterBank(cfg_bf16)
    mib_bf16 = bank_bf16.assert_vram_budget(MAX_ADAPTER_VRAM_MIB)
    summary = bank_bf16.parameter_summary()

    # Exact parameter count:
    #   hidden_lora: 7 * (32*5120 + 5120*32) = 2,293,760
    #   tap_lora:    7 * (16*5120 + 5120*16) = 1,146,880
    #   2x norms:    2 * 7 * 5120            =    71,680
    #   total                                = 3,512,320
    assert summary["total_parameters"] == 3_512_320
    assert summary["vram_bytes"] == 3_512_320 * 2
    assert math.isclose(mib_bf16, (3_512_320 * 2) / (1024 * 1024), rel_tol=0.0, abs_tol=1e-9)
    assert mib_bf16 < 15.0
    assert summary["vram_mib_fp32"] < 15.0
    assert summary["within_budget"] is True

    # Oversized configuration must fail the budget check explicitly.
    cfg_oversized = MTPDAdapterConfig(
        hidden_size=DSV41_HIDDEN_SIZE,
        num_steps=7,
        hidden_lora_rank=128,
        tap_lora_rank=64,
        dtype="bfloat16",
        max_vram_mib=15.0,
    )
    bank_big = MTPDAdapterBank(cfg_oversized)
    with pytest.raises(ValueError, match="exceeds budget"):
        bank_big.assert_vram_budget(15.0)


def test_mtp_d_step0_zero_init_preserves_base_behavior() -> None:
    """At Step-0, all MTP-D LoRA and RMSNorm deltas are exact zero across depths d=1..7."""
    torch.manual_seed(42)
    cfg = MTPDAdapterConfig(
        hidden_size=64,
        num_steps=7,
        hidden_lora_rank=8,
        tap_lora_rank=4,
        dtype="float32",
    )
    bank = MTPDAdapterBank(cfg)
    assert bank.is_zero_initialized()

    x = torch.randn(3, 11, 64)
    tap_delta = torch.randn(3, 11, 64) * 0.1
    base_norm_w = torch.linspace(0.8, 1.2, 64)

    for d in range(1, 8):
        out_pre = bank.apply_pre_mtp0(x, step=d, tap_delta=tap_delta)
        assert torch.equal(out_pre, x + tap_delta)

        out_hid = bank.apply_mtp_hidden(x, step=d, base_norm_weight=base_norm_w)
        assert torch.equal(out_hid, x)

        delta_w = bank.mtp_hidden_lora.delta_weight(d)
        assert torch.equal(delta_w, torch.zeros(64, 64))

    # Vectorized mixed-step call also preserves exact identity at Step-0.
    steps_tensor = torch.randint(1, 8, (3, 11))
    assert torch.equal(bank.apply_pre_mtp0(x, steps_tensor, tap_delta=tap_delta), x + tap_delta)
    assert torch.equal(bank.apply_mtp_hidden(x, steps_tensor), x)


def test_mtp_d_mergeable_lora_and_rmsnorm_exact_equivalence() -> None:
    """Merged per-step LoRA and RMSNorm weights match unmerged forward execution."""
    torch.manual_seed(7)
    dim = 48
    lora = StepIndexedLoRA(dim, dim, rank=6, num_steps=7, alpha=12.0, dtype=torch.float32)
    norm = StepIndexedRMSNorm(dim, num_steps=7, eps=1e-6, dtype=torch.float32)

    with torch.no_grad():
        lora.lora_B.normal_(std=0.05)
        norm.delta_weight.normal_(std=0.05)

    base_w = torch.randn(dim, dim) * 0.2
    base_norm_w = torch.ones(dim) + torch.randn(dim) * 0.1
    x = torch.randn(2, 5, dim)

    for d in range(1, 8):
        unmerged_lin = F.linear(x, base_w) + lora(x, step=d)
        merged_w = lora.merge_into_weight(base_w, step=d)
        merged_lin = F.linear(x, merged_w)
        assert torch.allclose(unmerged_lin, merged_lin, atol=1e-5, rtol=1e-5)

        unmerged_norm = norm(x, step=d, base_weight=base_norm_w)
        merged_norm_w = norm.merge_into_base_weight(base_norm_w, step=d)
        x_rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
        merged_norm = x_rms * merged_norm_w
        assert torch.allclose(unmerged_norm, merged_norm, atol=1e-6, rtol=1e-6)

    # Vectorized mixed-step path matches per-step scalar execution.
    step_map = torch.tensor([[1, 2, 3, 4, 5], [7, 6, 5, 2, 1]], dtype=torch.long)
    vec_out = lora(x, step_map)
    for b in range(2):
        for t in range(5):
            ref = lora(x[b : b + 1, t : t + 1, :], step=int(step_map[b, t].item()))
            assert torch.allclose(vec_out[b : b + 1, t : t + 1, :], ref, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 2. HSM Mixing Mask Shapes, Alignment, and Peak VRAM Reduction
# ---------------------------------------------------------------------------


def test_hsm_mixing_mask_shapes_and_alignment() -> None:
    """HSM enforces exact mask shapes [B, L_d, 1], depth-1 clean invariant, and exact mixing math."""
    torch.manual_seed(11)
    bsz, seq_len, hidden = 4, 15, 32
    mixer = HiddenStateMixer(num_steps=7, p_mix_min=0.25, p_mix_max=0.75, soft_mix=False, detach_cached_prior=True)
    mixer.train()

    clean = torch.randn(bsz, seq_len, hidden)
    prior = torch.randn(bsz, seq_len, hidden, requires_grad=True)

    # Depth 1 must be 100% clean h^(0).
    out1 = mixer(clean, prior, depth=1)
    assert out1.mix_mask.shape == (bsz, seq_len, 1)
    assert out1.draft_fraction == 0.0
    assert torch.equal(out1.mixed_hidden, clean)

    # Depth probabilities ramp monotonically across d = 2..7.
    probs = [mixer.mix_probability(d) for d in range(1, 8)]
    assert probs[0] == 0.0
    assert probs[1] == pytest.approx(0.25)
    assert probs[-1] == pytest.approx(0.75)
    assert all(probs[i] <= probs[i + 1] for i in range(len(probs) - 1))

    # Explicit binary mask selects prior where mask==1 and clean where mask==0.
    explicit_mask = torch.zeros(bsz, seq_len, 1)
    explicit_mask[:, ::2, :] = 1.0
    out3 = mixer(clean, prior, depth=3, mix_mask=explicit_mask)
    assert out3.mix_mask.shape == (bsz, seq_len, 1)
    assert torch.allclose(out3.mixed_hidden[:, ::2, :], prior.detach()[:, ::2, :])
    assert torch.allclose(out3.mixed_hidden[:, 1::2, :], clean[:, 1::2, :])
    # Detached prior prevents multi-step BPTT gradient flow into cached prior tensor.
    assert out3.mixed_hidden.requires_grad is False

    clean_req = clean.clone().requires_grad_(True)
    out3_grad = mixer(clean_req, prior, depth=3, mix_mask=explicit_mask)
    out3_grad.mixed_hidden.sum().backward()
    assert prior.grad is None
    assert clean_req.grad is not None
    assert torch.equal(clean_req.grad[:, ::2, :], torch.zeros_like(clean_req[:, ::2, :]))
    assert torch.equal(clean_req.grad[:, 1::2, :], torch.ones_like(clean_req[:, 1::2, :]))

    # Eval mode uses 100% recurrent prior states (zero inference mixing overhead).
    mixer.eval()
    out_eval = mixer(clean, prior, depth=4)
    assert out_eval.draft_fraction == 1.0
    assert torch.allclose(out_eval.mixed_hidden, prior.detach())

    # Analytical peak activation savings vs full 7-step EAGLE-3 TTT exceeds 48%.
    vram_cmp = estimate_hsm_vs_ttt_activation_bytes(batch_size=8, seq_len=4096, hidden_size=5120, num_steps=7)
    assert vram_cmp["vram_reduction_percent"] >= 48.0
    assert vram_cmp["hsm_peak_mib"] < vram_cmp["ttt_peak_mib"]


# ---------------------------------------------------------------------------
# 3. HSGD Gradient Blocking with Bit-Exact Forward Outputs
# ---------------------------------------------------------------------------


def test_hsgd_blocks_gradients_while_preserving_exact_forward_output() -> None:
    """HSGD preserves bit-exact forward outputs while zeroing gradients on detached tokens."""
    torch.manual_seed(19)
    x_data = torch.randn(3, 8, 16)
    weight = torch.randn(16, 16)

    # p_detach = 0.0: reference forward and gradient.
    x0 = x_data.clone().requires_grad_(True)
    y0, mask0 = stochastic_gradient_detach(x0, p_detach=0.0, training=True)
    assert torch.equal(y0, x_data)
    assert not bool(mask0.any().item())
    (y0 @ weight).pow(2).sum().backward()
    ref_grad = x0.grad.clone()

    # p_detach = 1.0: bit-exact forward, identically zero gradient.
    x1 = x_data.clone().requires_grad_(True)
    y1, mask1 = stochastic_gradient_detach(x1, p_detach=1.0, training=True)
    assert torch.equal(y1, y0)
    assert bool(mask1.all().item())
    (y1 @ weight).pow(2).sum().backward()
    assert torch.equal(x1.grad, torch.zeros_like(x1))

    # Partial explicit detach_mask: bit-exact forward, zero gradient on masked tokens, exact grad elsewhere.
    custom_mask = torch.zeros(3, 8, 1, dtype=torch.bool)
    custom_mask[:, :4, :] = True
    xp = x_data.clone().requires_grad_(True)
    yp, maskp = stochastic_gradient_detach(xp, p_detach=0.5, training=True, detach_mask=custom_mask)
    assert torch.equal(yp, y0)
    assert torch.equal(maskp, custom_mask)
    (yp @ weight).pow(2).sum().backward()
    assert torch.equal(xp.grad[:, :4, :], torch.zeros_like(xp[:, :4, :]))
    assert torch.allclose(xp.grad[:, 4:, :], ref_grad[:, 4:, :], atol=1e-6, rtol=1e-6)

    # Dual-pathway HiddenStateGradientDetach module checks both hidden and embed pathways.
    hsgd = HiddenStateGradientDetach(p_detach_hidden=1.0, p_detach_embed=0.0)
    hsgd.train()
    h_in = torch.randn(2, 6, 16, requires_grad=True)
    e_in = torch.randn(2, 6, 16, requires_grad=True)
    h_out, e_out, h_m, e_m = hsgd(h_in, e_in, depth=1)
    assert torch.equal(h_out, h_in)
    assert e_out is not None and torch.equal(e_out, e_in)
    assert bool(h_m.all().item()) and e_m is not None and not bool(e_m.any().item())
    (h_out + e_out).pow(2).sum().backward()
    assert torch.equal(h_in.grad, torch.zeros_like(h_in))
    assert float(e_in.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# 4. Exact T=1.0 TV Loss, Safety Guards, and Synthetic Alignment Convergence
# ---------------------------------------------------------------------------


def test_post_qad_guards_frozen_target_split_and_t1_only() -> None:
    """Strict guards enforce frozen target weights, P_DRAFT split, and production T=1.0."""
    trainable_head = nn.Linear(16, 32, bias=False)
    with pytest.raises(RuntimeError, match="frozen"):
        assert_target_frozen(trainable_head)
    for p in trainable_head.parameters():
        p.requires_grad_(False)
    assert_target_frozen(trainable_head)

    assert_draft_split(REQUIRED_DRAFT_SPLIT)
    for forbidden_split in ("P_QAD", "P_VAL", "P_CAL"):
        with pytest.raises(ValueError, match="P_DRAFT"):
            assert_draft_split(forbidden_split)

    assert assert_production_temperature(PRODUCTION_TEMPERATURE) == 1.0
    for forbidden_temp in (0.0, -1.0, 0.7, 1.2):
        with pytest.raises(ValueError, match="T=1.0"):
            assert_production_temperature(forbidden_temp)


def test_t1_tv_loss_and_multistep_acceptance_math() -> None:
    """Verify exact TV = 0.5 * ||p - q||_1, alpha = 1 - TV, E[tau], and Monte Carlo parity."""
    torch.manual_seed(23)
    vocab = 32
    q_list = [torch.randn(4, 10, vocab) for _ in range(7)]
    p_list = [q + 0.35 * torch.randn_like(q) for q in q_list]

    loss_out = compute_t1_tv_kl_loss(
        q_list,
        p_list,
        gamma=0.85,
        kl_weight=0.1,
        use_survival_weighting=False,
        temperature=1.0,
    )
    eval_out = evaluate_t1_multistep_acceptance(q_list, p_list, temperature=1.0, mc_trials=128, mc_seed=123)

    # Manually check exact weighted TV sum and alpha = 1 - TV identity.
    expected_tv = 0.0
    expected_surv = 1.0
    expected_draft = 0.0
    for d_idx, (q_l, p_l) in enumerate(zip(q_list, p_list)):
        q_p = F.softmax(q_l.float(), dim=-1)
        p_p = F.softmax(p_l.float(), dim=-1)
        tv_d = float((0.5 * (p_p - q_p).abs().sum(dim=-1)).mean().item())
        alpha_d = float(torch.minimum(p_p, q_p).sum(dim=-1).mean().item())
        assert alpha_d == pytest.approx(1.0 - tv_d, abs=1e-6)
        assert eval_out.per_position_alpha[f"alpha_{d_idx + 1}"] == pytest.approx(alpha_d, abs=1e-6)
        expected_tv += (0.85**d_idx) * tv_d
        expected_surv *= alpha_d
        expected_draft += expected_surv

    assert float(loss_out.tv_loss.item()) == pytest.approx(expected_tv, abs=1e-5)
    assert eval_out.mean_tokens_per_step == pytest.approx(1.0 + expected_draft, abs=1e-6)
    assert eval_out.mc_mean_tokens_per_step is not None
    # Monte Carlo Leviathan rejection sampling converges tightly to analytical E[tau] at T=1.0.
    assert abs(eval_out.mc_mean_tokens_per_step - eval_out.mean_tokens_per_step) < 0.12

    # Identical distributions achieve TV == 0, alpha_d == 1.0, and E[tau] == 8.0 (1 bonus + 7 drafts).
    perfect_eval = evaluate_t1_multistep_acceptance(p_list, p_list, temperature=1.0)
    assert all(math.isclose(v, 1.0, abs_tol=1e-6) for v in perfect_eval.per_position_alpha.values())
    assert perfect_eval.mean_tokens_per_step == pytest.approx(8.0, abs=1e-6)


def test_hsm_hsgd_training_reduces_t1_tv_loss_and_lifts_acceptance() -> None:
    """Synthetic post-QAD HSM + HSGD + MTP-D loop reduces T=1.0 TV loss and lifts E[tau]."""
    torch.manual_seed(2026)
    bsz, seq_len, hidden, vocab = 8, 16, 48, 64

    # Frozen quantized target LM head.
    frozen_head = nn.Linear(hidden, vocab, bias=False)
    for p in frozen_head.parameters():
        p.requires_grad_(False)
    head_snapshot = frozen_head.weight.detach().clone()

    # Construct a deterministic causal synthetic quantized target hidden trajectory:
    # h_t = h_{t-1} + e_t + low-rank shift(h_{t-1} + e_t), matching the exact causal MTP-7
    # transition from position t - 1 with token embedding e_t to target position t.
    token_embeds = torch.randn(bsz, seq_len, hidden) * 0.25
    u_true = torch.randn(hidden, 6) * 0.45
    v_true = torch.randn(6, hidden) * 0.45
    shift_matrix = u_true @ v_true

    h_steps = [torch.randn(bsz, hidden) * 0.5]
    for t in range(1, seq_len):
        h_base = h_steps[-1] + token_embeds[:, t, :]
        h_next = h_base + F.linear(F.normalize(h_base, dim=-1), shift_matrix)
        h_steps.append(h_next)
    clean_hidden = torch.stack(h_steps, dim=1)
    with torch.no_grad():
        target_logits = frozen_head(clean_hidden) * 2.5

    adapter_cfg = MTPDAdapterConfig(
        hidden_size=hidden,
        num_steps=7,
        hidden_lora_rank=12,
        hidden_lora_alpha=24.0,
        tap_lora_rank=8,
        tap_lora_alpha=16.0,
        enable_pre_mtp0_tap_adapter=True,
        tap_placement="pre_mtp0",
        dtype="float32",
    )
    bank = MTPDAdapterBank(adapter_cfg)
    draft_mod = LocalSparkMTPDraftModule(bank, frozen_head)

    train_cfg = HSMHSGDConfig(
        num_steps=7,
        gamma=0.85,
        kl_weight=0.1,
        kl_warmup_steps=10,
        kl_warmup_weight=1.0,
        tv_smooth_eps_start=1e-4,
        tv_smooth_eps_end=1e-6,
        tv_eps_anneal_steps=30,
        use_survival_weighting=True,
        temperature=1.0,
        data_split="P_DRAFT",
        hsm_p_mix_min=0.25,
        hsm_p_mix_max=0.65,
        hsgd_p_detach_hidden=0.35,
        hsgd_p_detach_embed=0.2,
        lr=1e-2,
        weight_decay=0.0,
    )
    aligner = HSMHSGDDraftAligner(draft_mod, train_cfg)

    # Verify Step-0 evaluation baseline before any gradient updates.
    eval_before = aligner.evaluate(clean_hidden, target_logits, token_embeds=token_embeds)
    gen = torch.Generator().manual_seed(99)

    first_metrics = None
    last_metrics = None
    for _ in range(60):
        m = aligner.train_step(
            clean_hidden,
            target_logits,
            token_embeds=token_embeds,
            split_name="P_DRAFT",
            generator=gen,
        )
        if first_metrics is None:
            first_metrics = m
        last_metrics = m

    assert first_metrics is not None and last_metrics is not None
    eval_after = aligner.evaluate(clean_hidden, target_logits, token_embeds=token_embeds)

    # KL warm-start starts at pure KL (tv_weight=0) and anneals smoothly to full TV (tv_weight=1).
    assert first_metrics.scheduled_tv_weight == pytest.approx(0.0, abs=1e-9)
    assert first_metrics.scheduled_kl_weight == pytest.approx(1.0, abs=1e-9)
    assert last_metrics.scheduled_tv_weight == pytest.approx(1.0, abs=1e-9)
    assert last_metrics.scheduled_kl_weight == pytest.approx(0.1, abs=1e-9)
    assert last_metrics.scheduled_tv_smooth_eps == pytest.approx(1e-6, rel=1e-5)

    # Exact unsmoothed T=1.0 TV loss must drop substantially, and E[tau] must increase cleanly.
    assert last_metrics.exact_tv_loss < first_metrics.exact_tv_loss * 0.50
    assert eval_after.mean_tokens_per_step > eval_before.mean_tokens_per_step + 1.0
    assert eval_after.per_position_alpha["alpha_1"] > eval_before.per_position_alpha["alpha_1"]
    assert eval_after.per_position_alpha["alpha_7"] > eval_before.per_position_alpha["alpha_7"]
    assert 0.0 <= last_metrics.mean_target_mass_on_draft_tail <= 1.0

    # Frozen target LM head must remain bit-for-bit untouched after alignment.
    assert torch.equal(frozen_head.weight, head_snapshot)


# ---------------------------------------------------------------------------
# 5. LocalSpark v4 Checkpoint Export & GlobalKVTap Folding Compatibility
# ---------------------------------------------------------------------------


def test_localspark_v4_checkpoint_export_and_reload(tmp_path: Path) -> None:
    """Exported checkpoint matches LocalSpark v4 layout, folds GlobalKVTap gates, and reloads exactly."""
    torch.manual_seed(31)
    hidden = 64
    num_heads = 4
    head_dim = 16
    tap_rank = 8

    cfg = MTPDAdapterConfig(
        hidden_size=hidden,
        num_steps=7,
        hidden_lora_rank=8,
        hidden_lora_alpha=16.0,
        tap_lora_rank=4,
        tap_lora_alpha=8.0,
        enable_pre_mtp0_tap_adapter=True,
        tap_placement="pre_mtp0",
        tap_stage_idx=0,
        dtype="bfloat16",
    )
    bank = MTPDAdapterBank(cfg)
    with torch.no_grad():
        bank.mtp_hidden_lora.lora_B.normal_(std=0.02)
        bank.mtp_hidden_norm.delta_weight.normal_(std=0.01)
        assert bank.pre_mtp0_tap is not None
        bank.pre_mtp0_tap.lora.lora_B.normal_(std=0.02)

    frozen_head = nn.Linear(hidden, 32, bias=False)
    for p in frozen_head.parameters():
        p.requires_grad_(False)
    draft_mod = LocalSparkMTPDraftModule(bank, frozen_head)
    aligner = HSMHSGDDraftAligner(draft_mod, HSMHSGDConfig(num_steps=7, temperature=1.0))

    # Build a synthetic GlobalKVTap state dict including foldable training gates.
    raw_o_down = torch.randn(tap_rank, num_heads * head_dim)
    raw_o_up = torch.randn(hidden, tap_rank)
    head_gate = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
    tap_gate_alpha = torch.tensor([0.5], dtype=torch.float32)
    tap_state = {
        "mtp.0.global_kv_tap.in_norm.weight": torch.ones(hidden),
        "mtp.0.global_kv_tap.q_down.weight": torch.randn(tap_rank, hidden),
        "mtp.0.global_kv_tap.q_norm.weight": torch.ones(tap_rank),
        "mtp.0.global_kv_tap.q_up.weight": torch.randn(num_heads * head_dim, tap_rank),
        "mtp.0.global_kv_tap.attn_sink": torch.full((num_heads,), 2.5),
        "mtp.0.global_kv_tap.o_down.weight": raw_o_down,
        "mtp.0.global_kv_tap.o_up.weight": raw_o_up,
        "mtp.0.global_kv_tap.head_gate": head_gate,
        "mtp.0.global_kv_tap.tap_gate_alpha": tap_gate_alpha,
    }

    student_sha = "a" * 64
    codec_sha = "b" * 64
    ckpt_dir = tmp_path / "localspark_v4_export"
    manifest = bank.export_localspark_v4_checkpoint(
        ckpt_dir,
        student_artifact_sha256=student_sha,
        codec_lock_sha256=codec_sha,
        global_kv_tap_state=tap_state,
        global_kv_tap_num_heads=num_heads,
        global_kv_tap_head_dim=head_dim,
    )
    # Also verify aligner save_checkpoint requires hashes and emits train_state.json cleanly.
    with pytest.raises(ValueError, match="student_artifact_sha256"):
        aligner.save_checkpoint(tmp_path / "missing_hashes_ckpt")
    aligner.save_checkpoint(
        tmp_path / "aligner_ckpt",
        student_artifact_sha256=student_sha,
        codec_lock_sha256=codec_sha,
        global_kv_tap_state=None,
    )

    assert (ckpt_dir / "mtp_d_adapters.safetensors").is_file()
    assert (ckpt_dir / "adapter_model.safetensors").is_file()
    assert (ckpt_dir / "adapter_config.json").is_file()
    assert (ckpt_dir / "stage1_heads.safetensors").is_file()
    assert (ckpt_dir / "mtp_d_manifest.json").is_file()
    assert (tmp_path / "aligner_ckpt" / "train_state.json").is_file()

    # Check safetensors metadata header & schema + artifact hash binding compliance.
    with safe_open(str(ckpt_dir / "mtp_d_adapters.safetensors"), framework="pt", device="cpu") as f:
        meta = f.metadata()
        assert meta["schema_version"] == TRELLISMX_V2_SCHEMA_VERSION
        assert meta["codec"] == TRELLISMX_V2_CODEC_LABEL
        assert meta["tap_placement"] == "pre_mtp0"
        assert meta["num_steps"] == "7"
        assert meta["student_artifact_sha256"] == student_sha
        assert meta["codec_lock_sha256"] == codec_sha

    # Check LocalSpark v4 PEFT adapter_config.json fields.
    adapter_cfg = json.loads((ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_cfg["peft_type"] == "LORA"
    assert adapter_cfg["mtp_d_num_steps"] == 7
    assert adapter_cfg["tap_placement"] == "pre_mtp0"
    assert adapter_cfg["codec"] == TRELLISMX_V2_CODEC_LABEL
    assert adapter_cfg["student_artifact_sha256"] == student_sha
    assert adapter_cfg["codec_lock_sha256"] == codec_sha

    # Check manifest embeds both hashes and detects stale drafts automatically.
    assert manifest["student_artifact_sha256"] == student_sha
    assert manifest["codec_lock_sha256"] == codec_sha
    assert verify_draft_artifact_binding(
        ckpt_dir, student_artifact_sha256=student_sha, codec_lock_sha256=codec_sha
    )
    with pytest.raises(ValueError, match="student_artifact_sha256 mismatch"):
        MTPDAdapterBank.load_localspark_v4_checkpoint(
            ckpt_dir,
            expected_student_artifact_sha256="c" * 64,
            expected_codec_lock_sha256=codec_sha,
        )
    with pytest.raises(ValueError, match="codec_lock_sha256 mismatch"):
        verify_draft_artifact_binding(
            ckpt_dir, student_artifact_sha256=student_sha, codec_lock_sha256="d" * 64
        )

    # Check folded GlobalKVTap keys in stage1_heads.safetensors (exact 7 canonical keys, zero raw gates).
    heads = load_file(str(ckpt_dir / "stage1_heads.safetensors"))
    expected_keys = {f"mtp.0.global_kv_tap.{s}" for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES}
    assert set(heads.keys()) == expected_keys

    expected_o_down = (
        raw_o_down.view(tap_rank, num_heads, head_dim) * head_gate.view(1, num_heads, 1)
    ).reshape_as(raw_o_down).to(torch.bfloat16)
    expected_o_up = (raw_o_up * torch.tanh(tap_gate_alpha)).to(torch.bfloat16)
    assert torch.equal(heads["mtp.0.global_kv_tap.o_down.weight"], expected_o_down)
    assert torch.equal(heads["mtp.0.global_kv_tap.o_up.weight"], expected_o_up)

    # Check bit-exact round-trip reload of MTPDAdapterBank with verified bindings.
    reloaded = MTPDAdapterBank.load_localspark_v4_checkpoint(
        ckpt_dir,
        expected_student_artifact_sha256=student_sha,
        expected_codec_lock_sha256=codec_sha,
    )
    for k, v in bank.state_dict().items():
        assert torch.equal(reloaded.state_dict()[k], v)
    assert manifest["summary"]["within_budget"] is True
    assert fold_global_kv_tap_state_dict(tap_state, num_heads=num_heads, head_dim=head_dim).keys() == expected_keys


# ---------------------------------------------------------------------------
# 6. Audit Polish: KL Warm-Start, Smoothed TV, Survival Weights & Sampler Hook
# ---------------------------------------------------------------------------


def test_kl_warmstart_smoothed_tv_draft_tail_and_survival_weights() -> None:
    """Verify KL->smooth TV annealing, exact TV + draft-tail logging, and survival depth weights."""
    # Schedule checks: step 0 is pure KL warm-start, midpoint blends, final hits full TV + eps_end.
    s0 = anneal_tv_kl_schedule(
        0,
        kl_warmup_steps=100,
        kl_warmup_weight=1.0,
        kl_final_weight=0.1,
        tv_smooth_eps_start=1e-3,
        tv_smooth_eps_end=1e-6,
        tv_eps_anneal_steps=100,
    )
    s50 = anneal_tv_kl_schedule(
        50,
        kl_warmup_steps=100,
        kl_warmup_weight=1.0,
        kl_final_weight=0.1,
        tv_smooth_eps_start=1e-3,
        tv_smooth_eps_end=1e-6,
        tv_eps_anneal_steps=100,
    )
    s100 = anneal_tv_kl_schedule(
        100,
        kl_warmup_steps=100,
        kl_warmup_weight=1.0,
        kl_final_weight=0.1,
        tv_smooth_eps_start=1e-3,
        tv_smooth_eps_end=1e-6,
        tv_eps_anneal_steps=100,
    )
    assert s0.tv_weight == pytest.approx(0.0) and s0.kl_weight == pytest.approx(1.0)
    assert s50.tv_weight == pytest.approx(0.5) and s50.kl_weight == pytest.approx(0.55)
    assert s100.tv_weight == pytest.approx(1.0) and s100.kl_weight == pytest.approx(0.1)
    assert s0.tv_smooth_eps > s50.tv_smooth_eps > s100.tv_smooth_eps
    assert s100.tv_smooth_eps == pytest.approx(1e-6, rel=1e-6)

    # Dropped-mode test: target puts ~0.5 mass on token 0 and ~0.5 on token 1;
    # draft puts almost all mass on token 0 (q(1) < 1e-4). Verify draft-tail telemetry catches ~0.5!
    p_logits = torch.full((1, 2, 8), -20.0)
    p_logits[..., 0] = 0.0
    p_logits[..., 1] = 0.0
    q_logits = torch.full((1, 2, 8), -20.0)
    q_logits[..., 0] = 0.0
    q_logits.requires_grad_(True)

    out_surv = compute_t1_tv_kl_loss(
        [q_logits, q_logits, q_logits],
        [p_logits, p_logits, p_logits],
        gamma=0.85,
        tv_weight=1.0,
        kl_weight=0.1,
        tv_smooth_eps=1e-3,
        use_survival_weighting=True,
        temperature=1.0,
        draft_tail_threshold=1e-4,
    )
    # Exact unsmoothed TV for each depth is ~0.5, alpha_d ~ 0.5, target mass on draft-tail ~ 0.5.
    assert all(tv == pytest.approx(0.5, abs=1e-3) for tv in out_surv.per_depth_exact_tv)
    assert out_surv.mean_target_mass_on_draft_tail == pytest.approx(0.5, abs=1e-3)
    # Smoothed TV is strictly positive and closely tracks exact TV while remaining smooth near 0.
    assert out_surv.per_depth_tv[0] <= out_surv.per_depth_exact_tv[0]
    assert out_surv.per_depth_tv[0] == pytest.approx(out_surv.per_depth_exact_tv[0], abs=5e-3)
    # Survival-weighted depth weights equal gamma^{d-1} * prod_{j < d} alpha_j.
    a1 = out_surv.per_depth_alpha[0]
    a2 = out_surv.per_depth_alpha[1]
    assert out_surv.per_depth_weights[0] == pytest.approx(1.0, abs=1e-6)
    assert out_surv.per_depth_weights[1] == pytest.approx(0.85 * a1, abs=1e-6)
    assert out_surv.per_depth_weights[2] == pytest.approx((0.85**2) * a1 * a2, abs=1e-6)

    out_surv.total_loss.backward()
    assert q_logits.grad is not None and torch.isfinite(q_logits.grad).all()


def test_sampler_matched_distribution_hook_top_p_and_top_k() -> None:
    """Sampler transform computes TV and acceptance on exact serving top-p / top-k distributions."""
    torch.manual_seed(77)
    # Construct logits with 2 dominant tokens (~92% mass) and 6 tail tokens (~8% mass).
    base_logits = torch.tensor([[[4.0, 3.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]]])
    q_logits = base_logits.clone()
    # Perturb only tail tokens (indices 2..7): under top_p=0.90 (keeping top 2 tokens),
    # serving distributions of p and q should match much more closely than unmodified full softmax!
    q_logits[..., 2:] = -5.0
    q_logits.requires_grad_(True)

    top_p_fn = make_serving_sampler_transform(temperature=1.0, top_p=0.90)
    probs_p = top_p_fn(base_logits)
    assert probs_p.sum(dim=-1).item() == pytest.approx(1.0, abs=1e-6)
    assert (probs_p[..., 2:] == 0.0).all()

    loss_full = compute_t1_tv_kl_loss([q_logits], [base_logits], use_survival_weighting=False, temperature=1.0)
    loss_top_p = compute_t1_tv_kl_loss(
        [q_logits],
        [base_logits],
        use_survival_weighting=False,
        temperature=1.0,
        sampler_transform=top_p_fn,
    )
    # Under top_p=0.90, p and q agree exactly on the surviving 2-token nucleus => TV ~ 0!
    assert loss_top_p.per_depth_exact_tv[0] < 1e-5
    assert loss_full.per_depth_exact_tv[0] > 0.04

    loss_top_p.total_loss.backward()
    assert q_logits.grad is not None and torch.isfinite(q_logits.grad).all()

    eval_top_p = evaluate_t1_multistep_acceptance(
        [q_logits.detach()],
        [base_logits],
        temperature=1.0,
        sampler_transform=top_p_fn,
        mc_trials=64,
    )
    assert eval_top_p.per_position_alpha["alpha_1"] == pytest.approx(1.0, abs=1e-5)
    assert eval_top_p.mean_tokens_per_step == pytest.approx(2.0, abs=1e-5)
    assert eval_top_p.mc_mean_tokens_per_step == pytest.approx(2.0, abs=1e-5)

    # Top-k=2 matches the same 2-token support.
    top_k_fn = make_serving_sampler_transform(temperature=1.0, top_k=2)
    probs_k = top_k_fn(base_logits)
    assert torch.allclose(probs_k, probs_p, atol=1e-6)
