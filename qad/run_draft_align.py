#!/usr/bin/env python3
"""Distributed 8x H100 CLI entrypoint for post-QAD HSM + HSGD MTP-7 draft alignment.

Verifies `spec/npk2_lock.json`, enforces the disjoint `P_DRAFT` split and production `T = 1.0`
sampling parity, loads the strictly frozen post-QAD TrellisMX v2 target student checkpoint,
trains step-indexed `MTPDAdapterBank` LoRA + RMSNorm adapters (< 15 MiB VRAM budget) using
`HSMHSGDDraftAligner` (`qad/hsm_hsgd_draft_align.py`), evaluates multi-step `T = 1.0`
speculative acceptance (`alpha_1..alpha_7`, survival probabilities, analytical and Monte Carlo
`E[tau]`), streams structured JSONL step metrics, supports `--resume` and `--smoke-layers N`,
and exports LocalSpark v4 / Hyperflare safetensors checkpoints cryptographically bound to
`(student_artifact_sha256, codec_lock_sha256)`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_pt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from encoder import npk2_spec
from qad.hsm_hsgd_draft_align import (
    HSMHSGDConfig,
    HSMHSGDDraftAligner,
    LocalSparkMTPDraftModule,
    PRODUCTION_TEMPERATURE,
    REQUIRED_DRAFT_SPLIT,
    assert_draft_split,
    assert_production_temperature,
    assert_target_frozen,
)
from qad.mtp_d_adapters import (
    MTPDAdapterBank,
    MTPDAdapterConfig,
    verify_draft_artifact_binding,
)
from qad.run_wave1_qad import (
    append_metrics_jsonl,
    atomic_write_json,
    build_ds41_v2_config_from_checkpoint,
    compute_student_artifact_sha256,
    destroy_distributed_context,
    init_distributed_context,
    load_split_windows,
    load_student_from_v3_or_qad_dir,
    maybe_create_engram_provider,
    utc_now_iso,
    verify_and_load_lock,
)
from qad.student_ds41_v2 import CPUMmapEngramProvider, DeepSeekV41TrellisV2Student


class _FrozenLinearHead(nn.Module):
    """Frozen wrapper around the post-QAD target LM head weight."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight", weight.detach().clone())

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h.to(dtype=self.weight.dtype), self.weight)


def _sync_adapter_params(aligner: HSMHSGDDraftAligner, pg: dist.ProcessGroup | None) -> None:
    """Average adapter parameter tensors across distributed ranks after each step for exact parity."""
    if pg is None or not dist.is_initialized():
        return
    ws = dist.get_world_size(pg)
    if ws <= 1:
        return
    with torch.no_grad():
        for p in aligner.trainable_params:
            dist.all_reduce(p.data, op=dist.ReduceOp.SUM, group=pg)
            p.data.div_(float(ws))


@torch.no_grad()
def _extract_frozen_target_states(
    target_model: DeepSeekV41TrellisV2Student,
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    engram_provider: CPUMmapEngramProvider | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen post-QAD target forward returning `(clean_hidden, token_embeds, target_logits)`."""
    ids = input_ids.to(device=device, dtype=torch.long)
    eng_embeds = engram_provider.lookup(ids, device=device) if engram_provider is not None else None
    out = target_model.forward_features(
        ids,
        engram_embeds=eng_embeds,
        capture_layers=(),
        capture_indexer=False,
        capture_routing=False,
    )
    clean_hidden = out.final_hidden.detach()
    token_embeds = target_model.embed(ids).detach()
    target_logits = F.linear(clean_hidden.to(dtype=target_model.lm_head_weight.dtype), target_model.lm_head_weight).detach()
    return clean_hidden, token_embeds, target_logits


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Distributed 8x H100 post-QAD HSM + HSGD MTP-7 draft alignment trainer for TrellisMX v2."
    )
    p.add_argument("--target-dir", required=True, help="Path to frozen post-QAD TrellisMX v2 target student directory.")
    p.add_argument("--base-model-dir", required=True, help="Path to native DeepSeek-V4.1-Flash-1214 base model directory.")
    p.add_argument(
        "--lock-file",
        default=str(npk2_spec.LOCK_FILE_PATH),
        help="Path to signed spec/npk2_lock.json (verified fail-closed and bound into draft manifest).",
    )
    p.add_argument("--splits-dir", required=True, help="Path to Step 1 disjoint splits directory containing P_DRAFT.")
    p.add_argument(
        "--split",
        default=REQUIRED_DRAFT_SPLIT,
        help="Disjoint split name (strictly enforced to P_DRAFT).",
    )
    p.add_argument("--out-dir", required=True, help="Output directory for LocalSpark v4 / MTP-D draft artifacts.")
    p.add_argument(
        "--temperature",
        type=float,
        default=PRODUCTION_TEMPERATURE,
        help="Production sampling temperature (strictly enforced to T=1.0).",
    )
    p.add_argument("--top-p", type=float, default=1.0, help="Optional serving nucleus top-p transform (default: 1.0).")
    p.add_argument("--top-k", type=int, default=0, help="Optional serving top-k transform (default: 0).")
    p.add_argument("--steps", type=int, default=500, help="Total post-QAD HSM+HSGD optimization steps.")
    p.add_argument("--num-draft-steps", type=int, default=7, help="Number of MTP draft steps K (default: 7).")
    p.add_argument("--gamma", type=float, default=0.85, help="Depth geometric decay factor gamma.")
    p.add_argument("--kl-weight", type=float, default=0.1, help="Auxiliary forward-KL weight.")
    p.add_argument("--kl-warmup-steps", type=int, default=50, help="KL warm-start ramp steps.")
    p.add_argument("--lr", type=float, default=5e-4, help="AdamW learning rate for MTP-D adapters.")
    p.add_argument("--hidden-lora-rank", type=int, default=32, help="Step-indexed MTP hidden LoRA rank.")
    p.add_argument("--tap-lora-rank", type=int, default=16, help="Step-indexed pre_mtp0 GlobalKVTap LoRA rank.")
    p.add_argument(
        "--tap-placement",
        choices=["pre_mtp0", "pre_mtp1_ffn", "pre_mtp2_ffn", "post_mtp2"],
        default="pre_mtp0",
        help="LocalSpark v4 GlobalKVTap adapter placement.",
    )
    p.add_argument("--hsm-p-mix-min", type=float, default=0.25, help="HSM minimum recurrent-state mix probability.")
    p.add_argument("--hsm-p-mix-max", type=float, default=0.75, help="HSM maximum recurrent-state mix probability.")
    p.add_argument("--hsgd-p-detach-hidden", type=float, default=0.5, help="HSGD hidden-state detach probability.")
    p.add_argument("--hsgd-p-detach-embed", type=float, default=0.25, help="HSGD token-embedding detach probability.")
    p.add_argument("--mc-trials", type=int, default=4, help="Monte Carlo Leviathan T=1.0 acceptance verification trials.")
    p.add_argument("--max-tokens-per-sample", type=int, default=512, help="Token window length per draft batch.")
    p.add_argument("--tp-size", type=int, default=2, help="TP degree of input post-QAD student checkpoint.")
    p.add_argument("--smoke-layers", type=int, default=0, help="Limit target model to first N layers (e.g. 2 for smoke tests).")
    p.add_argument("--metrics-jsonl", default="", help="Output JSONL path for live draft alignment step metrics.")
    p.add_argument("--eval-out-json", default="", help="Output JSON path for T=1.0 multi-step acceptance evaluation.")
    p.add_argument("--resume", action="store_true", help="Resume cleanly from existing draft checkpoint if present.")
    p.add_argument("--seed", type=int, default=20261223, help="Deterministic RNG seed.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # Hard preconditions: locked codec manifest, disjoint P_DRAFT split, and production T=1.0
    lock_body, lock_sha = verify_and_load_lock(args.lock_file)
    assert_draft_split(args.split)
    assert_production_temperature(args.temperature)
    bit_mode: Literal["direct", "monokor"] = "monokor" if npk2_spec.normalize_bit_mode(lock_body["bit_mode"]) == npk2_spec.BIT_MODE_MONOKOR else "direct"

    use_dist, rank, world_size, _, device, pg = init_distributed_context()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_state_path = out_dir / "draft_resume_state.pt"
    done_marker = out_dir / "draft_align_complete.json"

    try:
        student_sha = compute_student_artifact_sha256(args.target_dir)
        if args.resume and done_marker.is_file() and (out_dir / "mtp_d_manifest.json").is_file():
            if verify_draft_artifact_binding(out_dir, student_artifact_sha256=student_sha, codec_lock_sha256=lock_sha, strict=False):
                if rank == 0:
                    print(f"[draft-align] Resume found verified bound draft checkpoint at {out_dir}; skipping.", flush=True)
                return 0

        torch.manual_seed(int(args.seed))
        cfg = build_ds41_v2_config_from_checkpoint(
            args.base_model_dir,
            smoke_layers=args.smoke_layers,
            bit_mode=bit_mode,
            sharding="ep",
            world_size=world_size,
        )

        # Load frozen post-QAD target directly from base dense shards + v3/QAD checkpoint (zero 33.6 GiB teacher alloc!)
        torch.manual_seed(int(args.seed))
        target_student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, pg=pg, device=device)
        load_student_from_v3_or_qad_dir(
            target_student,
            None,
            args.target_dir,
            tp_size=args.tp_size,
            base_model_dir=args.base_model_dir,
        )

        # Strictly freeze every parameter of the post-QAD quantized target
        target_student.eval()
        for p in target_student.parameters():
            p.requires_grad_(False)
        assert_target_frozen(target_student, name="post_qad_target_student")

        engram_provider = maybe_create_engram_provider(args.base_model_dir, cfg, ep_group=pg)
        try:
            # Load disjoint P_DRAFT split windows
            p_draft_ids, _ = load_split_windows(
                args.splits_dir,
                args.split,
                vocab_size=cfg.vocab_size,
                max_tokens_per_sample=max(int(args.num_draft_steps) + 4, int(args.max_tokens_per_sample)),
            )
            if p_draft_ids.shape[1] <= int(args.num_draft_steps):
                raise ValueError(
                    f"P_DRAFT sequence length {p_draft_ids.shape[1]} must exceed num_draft_steps={args.num_draft_steps}"
                )
            n_total = int(p_draft_ids.shape[0])
            if n_total >= 2:
                eval_ids = p_draft_ids[-max(1, min(4, n_total // 4)) :]
                train_ids = p_draft_ids[: max(1, n_total - eval_ids.shape[0])]
            else:
                train_ids = p_draft_ids
                eval_ids = p_draft_ids

            # Build MTP-D step-indexed adapter bank (< 15 MiB budget) + HSM+HSGD aligner
            adapter_dtype = "bfloat16" if device.type == "cuda" else "float32"
            eff_hidden_rank = min(int(args.hidden_lora_rank), max(4, cfg.hidden_size // 4))
            eff_tap_rank = min(int(args.tap_lora_rank), max(4, cfg.hidden_size // 8))
            adapter_cfg = MTPDAdapterConfig(
                hidden_size=cfg.hidden_size,
                num_steps=int(args.num_draft_steps),
                hidden_lora_rank=eff_hidden_rank,
                hidden_lora_alpha=float(2 * eff_hidden_rank),
                tap_lora_rank=eff_tap_rank,
                tap_lora_alpha=float(2 * eff_tap_rank),
                enable_pre_mtp0_tap_adapter=True,
                tap_placement=args.tap_placement,
                dtype=adapter_dtype,
                max_vram_mib=15.0,
            )
            adapter_bank = MTPDAdapterBank(adapter_cfg, device=device)
            frozen_head = _FrozenLinearHead(target_student.lm_head_weight).to(device)
            draft_module = LocalSparkMTPDraftModule(adapter_bank, frozen_head)

            hsm_cfg = HSMHSGDConfig(
                num_steps=int(args.num_draft_steps),
                gamma=float(args.gamma),
                kl_weight=float(args.kl_weight),
                kl_warmup_steps=min(int(args.kl_warmup_steps), max(0, int(args.steps) // 2)),
                temperature=float(args.temperature),
                top_p=float(args.top_p),
                top_k=int(args.top_k),
                data_split=args.split,
                hsm_p_mix_min=float(args.hsm_p_mix_min),
                hsm_p_mix_max=float(args.hsm_p_mix_max),
                hsgd_p_detach_hidden=float(args.hsgd_p_detach_hidden),
                hsgd_p_detach_embed=float(args.hsgd_p_detach_embed),
                lr=float(args.lr),
                student_artifact_sha256=student_sha,
                codec_lock_sha256=lock_sha,
            )
            aligner = HSMHSGDDraftAligner(
                draft_module,
                hsm_cfg,
                frozen_target_backbone=target_student,
            )

            if rank == 0:
                print(
                    f"[draft-align] lock={lock_sha[:12]} student={student_sha[:12]} split={args.split} "
                    f"T={args.temperature:.1f} K={args.num_draft_steps} steps={args.steps} "
                    f"adapter_vram={adapter_bank.vram_mib():.3f}MiB (<15MiB) "
                    f"engram_mmap={engram_provider is not None} device={device}",
                    flush=True,
                )

            if args.resume and resume_state_path.is_file():
                rstate = torch.load(resume_state_path, map_location=device, weights_only=False)
                adapter_bank.load_state_dict(rstate["adapter_state"])
                aligner.optimizer.load_state_dict(rstate["optimizer_state"])
                aligner.global_step = int(rstate.get("global_step", 0))
                if rank == 0:
                    print(f"[draft-align] Resumed from {resume_state_path} at step={aligner.global_step}", flush=True)

            # All EP ranks must process identical input_ids so target_student EP all_reduce sums matched sequences.
            gen = torch.Generator(device=device).manual_seed(int(args.seed))
            metrics_path = args.metrics_jsonl or str(out_dir / "draft_align_metrics.jsonl")
            save_every = max(1, min(50, int(args.steps)))

            for step_idx in range(aligner.global_step + 1, int(args.steps) + 1):
                t0 = time.perf_counter()
                row_idx = (step_idx - 1) % int(train_ids.shape[0])
                batch_ids = train_ids[row_idx : row_idx + 1]
                clean_h, tok_emb, tgt_logits = _extract_frozen_target_states(
                    target_student, batch_ids, device, engram_provider=engram_provider
                )
                step_m = aligner.train_step(
                    clean_h,
                    tgt_logits,
                    token_embeds=tok_emb,
                    split_name=args.split,
                    generator=gen,
                )
                _sync_adapter_params(aligner, pg)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                if rank == 0:
                    append_metrics_jsonl(
                        metrics_path,
                        {
                            "timestamp_utc": utc_now_iso(),
                            "stage": "hsm_hsgd_draft_align",
                            "step": step_m.step,
                            "loss": step_m.total_loss,
                            "tv_loss": step_m.tv_loss,
                            "exact_tv_loss": step_m.exact_tv_loss,
                            "kl_loss": step_m.kl_loss,
                            "e_tau": step_m.expected_tokens_per_step,
                            "alpha_1": step_m.per_depth_alpha[0] if step_m.per_depth_alpha else 0.0,
                            "alpha_last": step_m.per_depth_alpha[-1] if step_m.per_depth_alpha else 0.0,
                            "grad_norm": step_m.grad_norm,
                            "adapter_vram_mib": step_m.adapter_vram_mib,
                            "step_ms": round(dt_ms, 2),
                        },
                    )
                    if step_idx % save_every == 0:
                        tmp_r = resume_state_path.with_suffix(".pt.tmp")
                        torch.save(
                            {
                                "adapter_state": adapter_bank.state_dict(),
                                "optimizer_state": aligner.optimizer.state_dict(),
                                "global_step": aligner.global_step,
                            },
                            tmp_r,
                        )
                        os.replace(tmp_r, resume_state_path)

            # Run collective frozen target forward on all ranks so EP all_reduce never deadlocks; evaluate on rank 0
            eval_clean_h, eval_tok_emb, eval_tgt_logits = _extract_frozen_target_states(
                target_student, eval_ids[:1], device, engram_provider=engram_provider
            )
            if rank == 0:
                eval_res = aligner.evaluate(
                    eval_clean_h,
                    eval_tgt_logits,
                    token_embeds=eval_tok_emb,
                    mc_trials=int(args.mc_trials),
                    mc_seed=int(args.seed),
                )
                manifest = aligner.save_checkpoint(
                    out_dir,
                    student_artifact_sha256=student_sha,
                    codec_lock_sha256=lock_sha,
                    eval_result=eval_res,
                )
                verify_draft_artifact_binding(
                    out_dir,
                    student_artifact_sha256=student_sha,
                    codec_lock_sha256=lock_sha,
                    strict=True,
                )

                eval_payload = {
                    "schema_version": "trellismx.v2.draft_acceptance_eval.v1",
                    "timestamp_utc": utc_now_iso(),
                    "student_artifact_sha256": student_sha,
                    "codec_lock_sha256": lock_sha,
                    "split": args.split,
                    "steps_completed": aligner.global_step,
                    "adapter_vram_mib": adapter_bank.vram_mib(),
                    "engram_provider_active": engram_provider is not None,
                    "acceptance": eval_res.to_dict(),
                    "manifest": manifest,
                }
                if args.eval_out_json:
                    atomic_write_json(args.eval_out_json, eval_payload)
                atomic_write_json(done_marker, eval_payload)
                print(
                    f"[draft-align] DONE steps={aligner.global_step} T={eval_res.temperature:.1f} "
                    f"E[tau]={eval_res.mean_tokens_per_step:.3f} mc={eval_res.mc_mean_tokens_per_step} "
                    f"vram={adapter_bank.vram_mib():.3f}MiB bound=OK",
                    flush=True,
                )
        finally:
            if engram_provider is not None:
                engram_provider.close()
    finally:
        destroy_distributed_context(use_dist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
