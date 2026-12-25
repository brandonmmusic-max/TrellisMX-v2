#!/usr/bin/env python3
"""Distributed 8x H100 CLI entrypoint for Wave-2 Student-OPD on TrellisMX v2 (procedural NPK 2.0).

Verifies `spec/npk2_lock.json`, enforces positive sampling temperature (`T = 1.0`, never `T = 0`),
loads the native DeepSeek-V4.1-Flash-1214 online teacher and post-Step-5 TrellisMX v2 student
checkpoint, reads sealed `P_QAD`, `P_VAL`, and `32K` long-context evaluation probes, runs
`Wave2StudentOPDTrainer` (selective unfreezing of `wq_a`, 0.1x-LR routers with aux-loss-free bias,
DSA indexer, and Engram projections; batched `T = 1.0` student rollouts under Skew-JSD; EP8 load,
Top-6 Jaccard drift < 3 pp, 32K DSA indexer recall > 0.95, and load-weighted bpw canaries),
streams structured JSONL telemetry, supports `--resume` and `--smoke-layers N`, and exports updated
trainable + verified `v3` safetensors checkpoints ready for Step 7 draft alignment and Step 8
zero-floor evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal, Sequence

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from encoder import npk2_spec
from qad.cpu_offload_adamw import CPUOffloadedFP32AdamW, clip_grad_norm_fp32_distributed_
from qad.run_wave1_qad import (
    append_metrics_jsonl,
    atomic_write_json,
    build_ds41_v2_config_from_checkpoint,
    destroy_distributed_context,
    export_student_checkpoint,
    init_distributed_context,
    load_eval_panel_samples,
    load_qad_blend_pools,
    load_split_windows,
    load_student_from_v3_or_qad_dir,
    maybe_create_engram_provider,
    populate_teacher_from_ds41_checkpoint,
    sync_replicated_gradients,
    utc_now_iso,
    verify_and_load_lock,
)
from qad.student_ds41_v2 import (
    DeepSeekV41TrellisV2Student,
    OnlineTeacherRunner,
    build_h100_memory_ledger,
)
from qad.wave1_continuous_qad import Wave1Sample, build_wave1_microbatch_schedule
from qad.wave2_student_opd import (
    Wave2CanaryConfig,
    Wave2CanaryReport,
    Wave2Config,
    Wave2StepReport,
    Wave2StudentOPDTrainer,
)


class _StreamingWave2Trainer(Wave2StudentOPDTrainer):
    """Wraps `Wave2StudentOPDTrainer` with distributed grad sync, live JSONL logging, and resume saves."""

    def __init__(
        self,
        student: DeepSeekV41TrellisV2Student,
        teacher_runner: OnlineTeacherRunner,
        cfg: Wave2Config,
        *,
        ep_pg: dist.ProcessGroup | None,
        rank: int,
        metrics_jsonl: str | Path | None,
        resume_ckpt_path: Path | None,
        save_every_steps: int = 10,
    ) -> None:
        super().__init__(student, teacher_runner, cfg, ep_pg=ep_pg)
        self.rank = rank
        self.metrics_jsonl = Path(metrics_jsonl) if metrics_jsonl else None
        self.resume_ckpt_path = resume_ckpt_path
        self.save_every_steps = max(1, int(save_every_steps))

    def _sync_and_clip_grads(self, trainable_params: list[torch.nn.Parameter]) -> float:
        del trainable_params
        if self.ep_pg is not None and dist.is_initialized() and dist.get_world_size(self.ep_pg) > 1:
            sync_replicated_gradients(self.student, self.ep_pg)
        return float(
            clip_grad_norm_fp32_distributed_(
                self.student,
                self.cfg.max_grad_norm,
                pg=self.ep_pg,
                sharding=self.student.cfg.sharding,
            ).item()
        )

    def train_step(
        self,
        anchor_microbatches: Sequence[Wave1Sample],
        opd_prompts: torch.Tensor | None = None,
        *,
        force_opd: bool | None = None,
        rollout_generator: torch.Generator | None = None,
    ) -> tuple[Wave2StepReport, dict[int, torch.Tensor]]:
        t0 = time.perf_counter()
        rep, counts = super().train_step(
            anchor_microbatches,
            opd_prompts=opd_prompts,
            force_opd=force_opd,
            rollout_generator=rollout_generator,
        )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if self.rank == 0:
            rec: dict[str, Any] = {
                "timestamp_utc": utc_now_iso(),
                "stage": "wave2_student_opd",
                "step": rep.step,
                "is_opd_step": rep.is_opd_step,
                "loss": rep.total_loss,
                "kld": rep.skew_jsd_loss,
                "skew_jsd_loss": rep.skew_jsd_loss,
                "tv_loss": rep.tv_loss,
                "hmse_loss": rep.hmse_loss,
                "indexer_loss": rep.indexer_loss,
                "grad_norm": rep.grad_norm,
                "lr": rep.lr_dense,
                "lr_router": rep.lr_router,
                "step_ms": round(dt_ms, 2),
            }
            if rep.rollout_filter_stats is not None:
                rec["rollout_accepted"] = rep.rollout_filter_stats.accepted
                rec["rollout_rejected_repeat"] = rep.rollout_filter_stats.rejected_repeat
                rec["rollout_rejected_high_nll"] = rep.rollout_filter_stats.rejected_high_nll
            append_metrics_jsonl(self.metrics_jsonl, rec)
        if self.resume_ckpt_path is not None and (rep.step % self.save_every_steps == 0):
            self.student.save_trainable_checkpoint(
                self.resume_ckpt_path,
                optimizer=self.optimizer,
                extra={"opt_step": self.opt_step, "stage": "wave2_student_opd"},
            )
        return rep, counts

    @torch.no_grad()
    def check_canaries(
        self,
        routing_probe_ids: torch.Tensor,
        long_32k_probe_ids: torch.Tensor,
        *,
        step_expert_counts: dict[int, torch.Tensor] | None = None,
        raise_on_fail: bool = True,
    ) -> Wave2CanaryReport:
        rep = super().check_canaries(
            routing_probe_ids,
            long_32k_probe_ids,
            step_expert_counts=step_expert_counts,
            raise_on_fail=raise_on_fail,
        )
        if self.rank == 0:
            append_metrics_jsonl(
                self.metrics_jsonl,
                {
                    "timestamp_utc": utc_now_iso(),
                    "stage": "wave2_student_opd_canary",
                    "step": rep.step,
                    "recall_32k": rep.dsa_32k_mean_recall,
                    "kld_32k": rep.kld_32k_current,
                    "jaccard_drift_pp": rep.max_jaccard_drift * 100.0,
                    "ep8_max_over_mean": rep.ep8_max_over_mean,
                    "effective_bpw": rep.effective_bpw_current,
                    "r20_mass": rep.r20_mass_current,
                    "all_passed": rep.all_passed,
                },
            )
        return rep


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Distributed 8x H100 Wave-2 Student-OPD trainer & 32K recall canary for TrellisMX v2."
    )
    p.add_argument("--teacher-dir", required=True, help="Path to native DeepSeek-V4.1-Flash-1214 teacher checkpoint.")
    p.add_argument("--student-dir", required=True, help="Path to post-Step-5 TrellisMX v2 student checkpoint.")
    p.add_argument(
        "--lock-file",
        default=str(npk2_spec.LOCK_FILE_PATH),
        help="Path to signed spec/npk2_lock.json (verified fail-closed).",
    )
    p.add_argument("--splits-dir", required=True, help="Path to Step 1 disjoint splits directory (P_QAD, P_VAL).")
    p.add_argument("--eval-dir", default="", help="Optional path to sealed Step 1 eval directory (LongCtx-32K).")
    p.add_argument("--out-dir", required=True, help="Output directory for Wave-2 final student checkpoint.")
    p.add_argument("--total-steps", type=int, default=100, help="Total Wave-2 optimization steps.")
    p.add_argument(
        "--student-rollout-frac",
        type=float,
        default=0.25,
        help="Fraction of Wave-2 steps executing true on-policy student rollouts (default: 0.25).",
    )
    p.add_argument(
        "--rollout-seq-len",
        type=int,
        default=8192,
        help="Maximum generated completion length per student OPD rollout (default: 8192).",
    )
    p.add_argument("--rollout-concurrency", type=int, default=16, help="Batched rollout concurrency C (default: 16).")
    p.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Student rollout sampling temperature (strictly positive; production default: 1.0).",
    )
    p.add_argument(
        "--router-lr-scale",
        type=float,
        default=0.1,
        help="Router LR multiplier relative to --lr-dense (default: 0.1).",
    )
    p.add_argument("--lr-dense", type=float, default=1.5e-5, help="Base LR for full-rank MXFP8 dense carriers.")
    p.add_argument("--lr-s0", type=float, default=5e-5, help="Learning rate for s0 and s0_dense.")
    p.add_argument("--lr-sidecar", type=float, default=5e-5, help="Learning rate for Rank-64 BF16 residual sidecar.")
    p.add_argument("--lr-norm", type=float, default=2.5e-5, help="Learning rate for norms, mHC, and attention sinks.")
    p.add_argument("--adam-beta2", type=float, default=0.95, help="AdamW beta2 moment decay factor (default: 0.95).")
    p.add_argument("--max-grad-norm", type=float, default=1.0, help="Global FP32 gradient norm clipping ceiling (default: 1.0).")
    p.add_argument("--freeze-sidecar", action="store_true", help="Keep Rank-64 MoE residual sidecar frozen during Wave-2.")
    p.add_argument("--freeze-mhc", action="store_true", help="Keep mHC hyper-connection parameters frozen during Wave-2.")
    p.add_argument("--freeze-sink", action="store_true", help="Keep attention sink parameters frozen during Wave-2.")
    p.add_argument(
        "--freeze-kv-source-norms",
        action="store_true",
        help="Keep attn.kv_norm frozen on KV-source layers during Wave-2.",
    )
    p.add_argument("--freeze-final-norm", action="store_true", help="Keep final RMSNorm frozen during Wave-2.")
    p.add_argument(
        "--freeze-s0-dense",
        action="store_true",
        help="Keep per-row s0_dense scales on dense MXFP8 carriers frozen during Wave-2.",
    )
    p.add_argument(
        "--freeze-norms",
        action="store_true",
        help="Keep all RMSNorm weights (attn_norm, ffn_norm, kv_norm, q_norm, final_norm) frozen during Wave-2.",
    )
    p.add_argument(
        "--norm-fp32-forward",
        action="store_true",
        help="Execute FP32RMSNorm forward in exact FP32 without BF16-STE weight rounding.",
    )
    p.add_argument(
        "--norm-freeze-small-thresh",
        type=float,
        default=0.0,
        help="Mask gradients to zero on trainable RMSNorm channels with initial |w0| < threshold (0 disables).",
    )
    p.add_argument("--aux-bias-gamma", type=float, default=1e-3, help="Aux-loss-free router bias update step size.")
    p.add_argument("--skew-alpha-reverse", type=float, default=0.3, help="Reverse-KL mixing weight in Skew-JSD.")
    p.add_argument("--max-teacher-nll", type=float, default=8.0, help="Maximum completion teacher NLL rollout filter.")
    p.add_argument("--min-recall-32k", type=float, default=0.95, help="Minimum 32K DSA sparse indexer recall gate.")
    p.add_argument(
        "--max-jaccard-drift-pp",
        type=float,
        default=3.0,
        help="Maximum per-layer Top-6 router Jaccard drift in percentage points (default: 3.0).",
    )
    p.add_argument("--max-ep8-load-ratio", type=float, default=2.0, help="Maximum EP8 expert load max/mean ratio.")
    p.add_argument("--max-32k-kld-multiplier", type=float, default=1.05, help="32K KLD non-regression ceiling multiplier.")
    p.add_argument("--canary-every-steps", type=int, default=10, help="Wave-2 canary evaluation cadence (steps).")
    p.add_argument("--indexer-pos-threshold", type=int, default=1024, help="DSA indexer recall/aux position threshold.")
    p.add_argument("--canary-out-json", default="", help="Output JSON path for Wave-2 32K recall & router drift canary.")
    p.add_argument("--metrics-jsonl", default="", help="Output JSONL path for live per-step metrics.")
    p.add_argument(
        "--teacher-mode",
        choices=["resident", "shm_staging", "pinned_cpu_stream"],
        default="shm_staging",
        help="Online teacher execution and staging mode.",
    )
    p.add_argument("--sharding", choices=["ep", "tp"], default="ep", help="Routed expert sharding mode.")
    p.add_argument("--tp-size", type=int, default=2, help="Target TP degree for exported v3 safetensors.")
    p.add_argument("--smoke-layers", type=int, default=0, help="Limit model to first N layers (e.g. 2 for smoke tests).")
    p.add_argument("--max-tokens-per-sample", type=int, default=0, help="Optional per-sample token cap for smoke runs.")
    p.add_argument("--max-prompt-tokens", type=int, default=256, help="Prompt prefix length for student OPD rollouts.")
    p.add_argument("--tile-block-n", type=int, default=512, help="Tiled Cut-KL token block size.")
    p.add_argument("--tile-block-v", type=int, default=4096, help="Tiled Cut-KL vocab block size.")
    p.add_argument(
        "--schedule-offset",
        type=int,
        default=0,
        help="Deterministic microbatch offset into the shuffled P_QAD stream for disjoint multi-stage slices.",
    )
    p.add_argument("--resume", action="store_true", help="Resume cleanly from existing Wave-2 checkpoint if present.")
    p.add_argument("--seed", type=int, default=20261223, help="Deterministic RNG seed.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if float(args.temperature) <= 0.0:
        raise ValueError(f"Wave-2 Student-OPD requires positive sampling temperature (T=1.0), got {args.temperature}")

    lock_body, lock_sha = verify_and_load_lock(args.lock_file)
    bit_mode: Literal["direct", "monokor"] = "monokor" if npk2_spec.normalize_bit_mode(lock_body["bit_mode"]) == npk2_spec.BIT_MODE_MONOKOR else "direct"

    use_dist, rank, world_size, _, device, pg = init_distributed_context()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "wave2_complete.json"
    resume_ckpt = out_dir / (f"wave2_resume_state_rank{rank}.pt" if world_size > 1 else "wave2_resume_state.pt")

    try:
        if args.resume and done_marker.is_file() and (out_dir / "student_trainable.pt").is_file():
            if rank == 0:
                print(f"[wave2-opd] Resume found completed Wave-2 artifact at {done_marker}; skipping.", flush=True)
            return 0

        torch.manual_seed(int(args.seed))
        cfg = build_ds41_v2_config_from_checkpoint(
            args.teacher_dir,
            smoke_layers=args.smoke_layers,
            bit_mode=bit_mode,
            sharding=args.sharding,
            max_seq_len=max(
                int(args.rollout_seq_len) + int(args.max_prompt_tokens),
                32768 if int(args.smoke_layers) == 0 else 2048,
            ),
            world_size=world_size,
        )

        teacher_mode = args.teacher_mode
        if device.type == "cpu" and teacher_mode == "pinned_cpu_stream":
            teacher_mode = "resident"
        hmse_layers = cfg.index_source_layers if cfg.index_source_layers else tuple(range(cfg.n_layers))

        if rank == 0:
            ledger = build_h100_memory_ledger(cfg, num_gpus=max(1, world_size))
            print(
                f"[wave2-opd] lock={lock_sha[:12]} mode={bit_mode} layers={cfg.n_layers} "
                f"steps={args.total_steps} opd_frac={args.student_rollout_frac} T={args.temperature} "
                f"teacher_mode={teacher_mode} schedule_offset={args.schedule_offset} "
                f"router_lr_scale={args.router_lr_scale} min_recall_32k={args.min_recall_32k} "
                f"teacher_mxfp4={cfg.use_teacher_expert_mxfp4()} "
                f"student_hbm_est={ledger.to_summary_dict()['total_student_hbm_per_gpu_gib']:.2f}GiB",
                flush=True,
            )

        # True CPU-init when teacher_mode == pinned_cpu_stream (0 GiB teacher HBM during init).
        teacher_init_dev = (
            torch.device("cpu")
            if (teacher_mode == "pinned_cpu_stream" and device.type == "cuda")
            else device
        )
        torch.manual_seed(int(args.seed))
        teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, pg=pg, device=teacher_init_dev)
        teacher_loader = populate_teacher_from_ds41_checkpoint(teacher, args.teacher_dir)

        engram_provider = maybe_create_engram_provider(args.teacher_dir, cfg, loader=teacher_loader, ep_group=pg)
        runner: OnlineTeacherRunner | None = None

        try:
            runner = OnlineTeacherRunner(
                teacher,
                mode=teacher_mode,
                hmse_layers=hmse_layers,
                compute_device=device,
                engram_provider=engram_provider,
            )

            torch.manual_seed(int(args.seed))
            student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, pg=pg, device=device)
            if cfg.n_layers >= 8:
                student._ckpt_pin_memory = False
            load_info = load_student_from_v3_or_qad_dir(student, teacher, args.student_dir, tp_size=args.tp_size)

            rollout_short, rollout_long, raw_short, raw_long, qad_info = load_qad_blend_pools(
                args.splits_dir,
                vocab_size=cfg.vocab_size,
                max_tokens_per_sample=args.max_tokens_per_sample,
                pool_seed=int(args.seed),
            )
            if rank == 0:
                print(
                    f"[wave2-opd] Loaded P_QAD pools: total_tokens={qad_info['total_qad_tokens']:,} "
                    f"packs={qad_info['pack_tokens']}",
                    flush=True,
                )
            anchor_schedule = build_wave1_microbatch_schedule(
                rollout_short,
                rollout_long,
                raw_short,
                raw_long,
                num_microbatches=max(int(args.total_steps), 4),
                long_token_fraction=0.25,
                rollout_fraction=0.55,
                # All EP ranks must process identical input_ids so MoE all_reduce sums matched activations.
                seed=int(args.seed),
                schedule_offset=int(args.schedule_offset),
            )

            p_val_ids, _ = load_split_windows(
                args.splits_dir,
                "P_VAL",
                vocab_size=cfg.vocab_size,
                max_tokens_per_sample=args.max_tokens_per_sample,
                max_windows=8,
            )
            p_val_windows = [
                Wave1Sample(input_ids=p_val_ids[i : i + 1], domain="p_val", is_on_policy=False, is_long_context=False)
                for i in range(int(p_val_ids.shape[0]))
            ]

            # Build full-concurrency batched prompt slices directly from shuffled P_QAD pools
            # offset by --schedule-offset so OPD prompts are disjoint from Wave-1 / Step 5 windows.
            prompt_pool = list(rollout_short) + list(rollout_long)
            if not prompt_pool:
                prompt_pool = list(anchor_schedule)
            conc = max(1, min(int(args.rollout_concurrency), len(prompt_pool)))
            n_opd_target = max(4, int(math.ceil(int(args.total_steps) * float(args.student_rollout_frac))) + 2)
            opd_prompt_batches: list[torch.Tensor] = []
            prompt_base = max(0, int(args.schedule_offset)) % len(prompt_pool)
            for b_idx in range(n_opd_target):
                start = (prompt_base + b_idx * conc) % len(prompt_pool)
                chunk = [prompt_pool[(start + j) % len(prompt_pool)] for j in range(conc)]
                min_len = min(int(s.input_ids.shape[1]) for s in chunk)
                prompt_len = min(int(args.max_prompt_tokens), max(4, min_len // 2), min_len)
                batch_p = torch.cat([s.input_ids[:, :prompt_len] for s in chunk], dim=0)
                opd_prompt_batches.append(batch_p)

            routing_probe_ids = p_val_ids[: min(4, int(p_val_ids.shape[0]))]

            # Load 32K DSA recall probe from sealed eval_dir (or fall back to longest available pack)
            long_32k_probe_ids: torch.Tensor | None = None
            if args.eval_dir:
                lc_map = load_eval_panel_samples(
                    args.eval_dir,
                    "longctx_32k",
                    vocab_size=cfg.vocab_size,
                    max_tokens_per_sample=args.max_tokens_per_sample,
                    max_windows_per_domain=1,
                )
                if lc_map.get("long_context"):
                    long_32k_probe_ids = lc_map["long_context"][0].input_ids
            if long_32k_probe_ids is None:
                long_pool = rollout_long or raw_long or anchor_schedule
                long_32k_probe_ids = long_pool[0].input_ids

            eff_pos_thresh = min(int(args.indexer_pos_threshold), max(2, int(long_32k_probe_ids.shape[1]) // 2))
            tile_n = min(int(args.tile_block_n), max(8, int(p_val_ids.shape[1])))
            tile_v = min(int(args.tile_block_v), cfg.vocab_size)

            w2_cfg = Wave2Config(
                total_steps=max(1, int(args.total_steps)),
                lr_dense=float(args.lr_dense),
                lr_s0=float(args.lr_s0),
                lr_sidecar=float(args.lr_sidecar),
                lr_norm=float(args.lr_norm),
                router_lr_scale=float(args.router_lr_scale),
                max_grad_norm=float(args.max_grad_norm),
                adam_beta2=float(args.adam_beta2),
                freeze_sidecar=bool(args.freeze_sidecar),
                freeze_mhc=bool(args.freeze_mhc),
                freeze_sink=bool(args.freeze_sink),
                freeze_kv_source_norms=bool(args.freeze_kv_source_norms),
                freeze_final_norm=bool(args.freeze_final_norm),
                freeze_s0_dense=bool(args.freeze_s0_dense),
                freeze_norms=bool(args.freeze_norms),
                norm_fp32_forward=bool(args.norm_fp32_forward),
                norm_freeze_small_thresh=float(args.norm_freeze_small_thresh),
                aux_bias_gamma=float(args.aux_bias_gamma),
                opd_step_fraction=float(args.student_rollout_frac),
                rollout_temperature=float(args.temperature),
                rollout_concurrency=conc,
                rollout_max_new_tokens=max(4, int(args.rollout_seq_len)),
                max_teacher_nll=float(args.max_teacher_nll),
                skew_alpha_reverse=float(args.skew_alpha_reverse),
                indexer_pos_threshold=eff_pos_thresh,
                tile_block_n=tile_n,
                tile_block_v=tile_v,
                canary=Wave2CanaryConfig(
                    max_ep8_load_ratio=float(args.max_ep8_load_ratio),
                    max_jaccard_drift_per_layer=float(args.max_jaccard_drift_pp) / 100.0,
                    min_32k_indexer_recall=float(args.min_recall_32k),
                    max_32k_kld_multiplier=float(args.max_32k_kld_multiplier),
                    canary_every_steps=max(1, min(int(args.canary_every_steps), max(1, int(args.total_steps)))),
                ),
            )

            trainer = _StreamingWave2Trainer(
                student,
                runner,
                w2_cfg,
                ep_pg=pg,
                rank=rank,
                metrics_jsonl=args.metrics_jsonl or (out_dir / "wave2_opd_metrics.jsonl"),
                resume_ckpt_path=resume_ckpt,
                save_every_steps=w2_cfg.canary.canary_every_steps,
            )

            resumed_step = 0
            if args.resume and resume_ckpt.is_file():
                meta_res = student.load_trainable_checkpoint(resume_ckpt, optimizer=trainer.optimizer)
                resumed_step = int(meta_res.get("opt_step", 0))
                trainer.opt_step = resumed_step
                if rank == 0:
                    print(
                        f"[wave2-opd] Resumed from {resume_ckpt} at opt_step={resumed_step} "
                        f"(remaining={max(0, int(args.total_steps) - resumed_step)})",
                        flush=True,
                    )

            run_res = trainer.run_training(
                anchor_schedule,
                opd_prompt_batches,
                routing_probe_ids,
                long_32k_probe_ids,
                p_val_windows=p_val_windows if len(p_val_windows) >= 2 else None,
                # All EP ranks use identical rollout_seed (and rank-0 broadcast inside StudentRolloutGenerator).
                rollout_seed=int(args.seed),
                start_step=resumed_step,
            )

            last_canary: Wave2CanaryReport | None = run_res.get("last_canary")
            export_opt = (
                None
                if (isinstance(trainer.optimizer, CPUOffloadedFP32AdamW) and trainer.optimizer.world_size > 1)
                else trainer.optimizer
            )
            manifest = export_student_checkpoint(
                student,
                out_dir,
                lock_file=args.lock_file,
                source_v3_dir=args.student_dir,
                tp_size=args.tp_size,
                optimizer=export_opt,
                extra={
                    "stage": "wave2_student_opd",
                    "opt_step": trainer.opt_step,
                    "lock_sha256": lock_sha,
                    "canary_all_passed": bool(last_canary.all_passed) if last_canary is not None else True,
                },
                stage_name="wave2_student_opd",
                pg=pg,
                rank=rank,
            )

            if rank == 0:
                canary_payload = {
                    "schema_version": "trellismx.v2.wave2_canary.v1",
                    "timestamp_utc": utc_now_iso(),
                    "lock_sha256": lock_sha,
                    "bit_mode": bit_mode,
                    "engram_provider_active": engram_provider is not None,
                    "teacher_expert_mxfp4": cfg.use_teacher_expert_mxfp4(),
                    "student_load": load_info,
                    "steps_completed": int(run_res["steps_completed"]),
                    "opd_steps": int(run_res["opd_steps"]),
                    "pval_base_mean": run_res.get("pval_base_mean"),
                    "pval_final_mean": run_res.get("pval_final_mean"),
                    "pval_rel_drop_ci95": run_res.get("pval_rel_drop_ci95"),
                    "canary_report": asdict(last_canary) if last_canary is not None else None,
                    "manifest_sha256": manifest.get("manifest_sha256", ""),
                }
                if args.canary_out_json:
                    atomic_write_json(args.canary_out_json, canary_payload)
                atomic_write_json(done_marker, canary_payload)
                rec_s = f"{last_canary.dsa_32k_mean_recall:.4f}" if last_canary else "N/A"
                jac_s = f"{last_canary.max_jaccard_drift * 100:.2f}pp" if last_canary else "N/A"
                print(
                    f"[wave2-opd] DONE steps={run_res['steps_completed']} opd_steps={run_res['opd_steps']} "
                    f"recall_32k={rec_s} jaccard_drift={jac_s} "
                    f"manifest_sha256={manifest.get('manifest_sha256', '')[:12]}",
                    flush=True,
                )
        finally:
            if runner is not None:
                runner.close()
            elif engram_provider is not None:
                engram_provider.close()
    finally:
        destroy_distributed_context(use_dist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
