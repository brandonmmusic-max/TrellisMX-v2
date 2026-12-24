#!/usr/bin/env python3
"""Distributed 8x H100 CLI entrypoint for Wave-1 continuous QAD on TrellisMX v2 (procedural NPK 2.0).

Loads and verifies `spec/npk2_lock.json`, reads sealed Step 1 `P_QAD` and `P_VAL` `.safetensors`
packs (and optional untouched Equal-11 / OOD-15 evaluation packs), loads the native
DeepSeek-V4.1-Flash-1214 teacher alongside the TrellisMX v2 `v3` student checkpoint, runs
`Wave1ContinuousQADTrainer` with Step-0 and Step-20 canary gates, streams structured JSONL step
telemetry, supports idempotent `--resume` and `--smoke-layers N`, and exports updated trainable
and `v3` procedural-npk2 checkpoint artifacts.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Literal, Mapping, Sequence

import torch
import torch.distributed as dist
from safetensors.torch import load_file as load_safetensors_pt
from safetensors.torch import safe_open, save_file as save_safetensors_pt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from encoder import npk2_spec
from encoder.ds41_1214_loader import DS41ShardLoader, dequantize_mxfp8
from encoder.run_8xh100_ptq import (
    FP16_MIN_NORMAL,
    FP16_MAX_SAFE,
    RATE_BY_ID as PTQ_RATE_BY_ID,
    RATE_MENU as PTQ_RATE_MENU,
    encode_matrix_curvetq_llvq,
    rotate_fc1_w13,
    rotate_fc2_w2,
    select_inter_hadamard_block,
    validate_npk2_lock,
)
from qad.cpu_offload_adamw import (
    CPUOffloadedFP32AdamW,
    clip_grad_norm_fp32_distributed_,
    is_ep_sharded_param_name,
)
from qad.student_ds41_v2 import (
    CPUMmapEngramProvider,
    CachedTeacherRunner,
    RATE_BY_CODE,
    DeepSeekV41TrellisV2Student,
    DeepSeekV41V2Config,
    OnlineTeacherRunner,
    block_hadamard_exact,
    build_h100_memory_ledger,
    decode_npk2_tiles_ref,
    quantize_mxfp8_1x32,
)
from qad.wave1_continuous_qad import (
    EQUAL_11_DOMAINS,
    Wave1CanaryConfig,
    Wave1Config,
    Wave1ContinuousQADTrainer,
    Wave1Sample,
    Wave1StepReport,
    build_wave1_microbatch_schedule,
    enforce_rollout_domain_caps,
    evaluate_untouched_final_panels,
)


# ---------------------------------------------------------------------------
# Shared Distributed, Lock, JSONL, and Atomic JSON Helpers
# ---------------------------------------------------------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def init_distributed_context() -> tuple[bool, int, int, int, torch.device, dist.ProcessGroup | None]:
    """Initialize torch.distributed when launched via torchrun; fall back cleanly to single rank."""
    use_dist = (
        "RANK" in os.environ
        and "WORLD_SIZE" in os.environ
        and int(os.environ.get("WORLD_SIZE", "1")) > 1
    )
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))) if use_dist else 0
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if use_dist:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            init_kwargs: dict[str, Any] = {"backend": backend}
            if backend == "nccl":
                init_kwargs["device_id"] = device
            dist.init_process_group(**init_kwargs)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        pg = dist.group.WORLD
    else:
        rank = 0
        world_size = 1
        pg = None

    return use_dist, rank, world_size, local_rank, device, pg


def destroy_distributed_context(use_dist: bool) -> None:
    if use_dist and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def verify_and_load_lock(lock_file: str | Path) -> tuple[dict[str, Any], str]:
    """Verify `spec/npk2_lock.json` integrity and return `(lock_body, lock_sha256)`."""
    p = Path(lock_file)
    if not p.is_file():
        raise FileNotFoundError(f"Required NPK2 codec lock file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    body = npk2_spec.verify_lock_file(p)
    lock_sha = str(raw["lock_sha256"]).strip().lower()
    return body, lock_sha


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def append_metrics_jsonl(path: str | Path | None, record: Mapping[str, Any]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), default=_json_default) + "\n"
    with p.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_student_artifact_sha256(ckpt_dir: str | Path) -> str:
    """Compute a deterministic 64-char SHA-256 digest binding a student checkpoint directory."""
    root = Path(ckpt_dir)
    man_path = root / "trellismx_v2_manifest.json"
    if man_path.is_file():
        try:
            doc = json.loads(man_path.read_text(encoding="utf-8"))
            ms = str(doc.get("manifest_sha256", "")).strip().lower()
            if len(ms) == 64 and all(c in "0123456789abcdef" for c in ms):
                return ms
        except Exception:
            pass
        return sha256_file(man_path)

    trainable_path = root / "student_trainable.pt"
    if trainable_path.is_file():
        return sha256_file(trainable_path)

    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No checkpoint artifacts found under {root}")
    for fp in files:
        rel = fp.relative_to(root).as_posix()
        h.update(f"{rel}:{sha256_file(fp)}\n".encode("utf-8"))
    return h.hexdigest()


def sync_replicated_gradients(
    model: DeepSeekV41TrellisV2Student,
    pg: dist.ProcessGroup | None,
) -> None:
    """Average gradients across ranks for replicated params and unscale EP-sharded `s0` grads by `1/ws`.

    In `ProceduralNPK2MoELayer`, `dist_fn.all_reduce(y_rot_sum)` sums identical upstream gradients
    across all `ws` ranks in backward, multiplying local EP-sharded `s0_gate/s0_up/s0_down` grads
    by `ws`. Dividing those sharded local grads in-place by `float(ws)` (with no all_reduce)
    restores exact 1x gradient magnitude matching single-GPU math.
    """
    if pg is None or not dist.is_initialized():
        return
    ws = dist.get_world_size(pg)
    if ws <= 1:
        return
    sharding = model.cfg.sharding
    inv_ws = 1.0 / float(ws)
    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        if is_ep_sharded_param_name(name, sharding):
            param.grad.mul_(inv_ws)
            continue
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=pg)
        param.grad.mul_(inv_ws)


# ---------------------------------------------------------------------------
# Checkpoint Config Inference & Native Teacher / TrellisMX v2 Student Loading
# ---------------------------------------------------------------------------

def _largest_pow2_divisor(n: int, cap: int) -> int:
    b = 1
    while b * 2 <= cap and (n % (b * 2) == 0):
        b *= 2
    return b


def build_ds41_v2_config_from_checkpoint(
    model_dir: str | Path,
    *,
    smoke_layers: int = 0,
    bit_mode: Literal["direct", "monokor"] = "direct",
    sharding: Literal["ep", "tp"] = "ep",
    sidecar_rank: int = 64,
    max_seq_len: int = 16384,
    world_size: int = 1,
    teacher_expert_mxfp4: bool | None = None,
) -> DeepSeekV41V2Config:
    """Construct an exact `DeepSeekV41V2Config` matching full DS41-1214 or compact smoke checkpoints."""
    ckpt_path = Path(model_dir)
    loader = DS41ShardLoader(ckpt_path)
    schema = loader.schema

    cfg_path = None
    for rel in ("config.json", "inference/config.json"):
        cand = ckpt_path / rel
        if cand.is_file():
            cfg_path = cand
            break

    n_layers_full = int(schema.num_layers)
    n_layers = min(int(smoke_layers), n_layers_full) if smoke_layers > 0 else n_layers_full
    n_layers = max(1, n_layers)

    hidden = int(schema.hidden_size)
    moe_inter = int(schema.moe_intermediate_size)
    n_experts = int(schema.num_experts)

    # Ensure sharding divides checkpoint geometry cleanly
    eff_sharding: Literal["ep", "tp"] = sharding
    if eff_sharding == "ep" and world_size > 1 and (n_experts % world_size != 0):
        eff_sharding = "tp"

    if hidden >= 2048 and cfg_path is not None:
        base = DeepSeekV41V2Config.from_config_json(
            cfg_path,
            n_layers=n_layers,
            bit_mode=bit_mode,
            sharding=eff_sharding,
            sidecar_rank=min(int(sidecar_rank), hidden),
            max_seq_len=max(int(max_seq_len), 2048),
            teacher_expert_mxfp4=teacher_expert_mxfp4,
        )
        kv_src = tuple(l for l in base.kv_source_layers if l < n_layers)
        idx_src = tuple(l for l in base.index_source_layers if l < n_layers)
        eng_layers = tuple(l for l in base.engram_layers if l < n_layers)
        comp = tuple(base.compress_ratios[:n_layers])
        if len(comp) < n_layers:
            comp = comp + (1,) * (n_layers - len(comp))
        base.kv_source_layers = kv_src
        base.index_source_layers = idx_src
        base.engram_layers = eng_layers
        base.compress_ratios = comp
        if base.candidate_source_layer >= n_layers:
            base.candidate_source_layer = -1
        base.h_hidden_block = _largest_pow2_divisor(hidden, 512)
        base.h_inter_block = _largest_pow2_divisor(moe_inter, 128)
        return base

    # Compact / synthetic checkpoint geometry (e.g., hidden=128, moe_inter=128, n_layers=2)
    dense0 = loader.load_layer_dense_matrices(0, device="cpu", out_dtype=torch.float32)
    q_lora_rank = int(dense0["attn.wq_a"].weight_f32.shape[0]) if "attn.wq_a" in dense0 else max(32, hidden // 2)
    head_dim = int(dense0["attn.wkv"].weight_f32.shape[0]) if "attn.wkv" in dense0 else max(32, hidden // 2)
    if q_lora_rank % 32 != 0:
        q_lora_rank = max(32, (q_lora_rank // 32) * 32)
    if head_dim % 32 != 0:
        head_dim = max(32, (head_dim // 32) * 32)

    n_heads = 4
    o_groups = 2
    # Guarantee (n_heads * head_dim) // o_groups % 32 == 0 and o_groups * o_lora_rank % 32 == 0
    if "attn.wo_b" in dense0 and dense0["attn.wo_b"].weight_f32.shape[1] % (o_groups * 32) == 0:
        o_lora_rank = int(dense0["attn.wo_b"].weight_f32.shape[1]) // o_groups
    else:
        o_lora_rank = max(32, (hidden // o_groups // 32) * 32)
    if o_lora_rank < 32:
        o_groups = 1
        o_lora_rank = max(32, (hidden // 32) * 32)

    rope_head_dim = min(16, max(8, head_dim // 4))
    if rope_head_dim % 2 != 0:
        rope_head_dim += 1
    index_head_dim = min(32, head_dim)
    if index_head_dim < rope_head_dim:
        index_head_dim = rope_head_dim

    return DeepSeekV41V2Config(
        vocab_size=int(schema.vocab_size),
        hidden_size=hidden,
        moe_intermediate_size=moe_inter,
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        q_lora_rank=q_lora_rank,
        o_lora_rank=o_lora_rank,
        o_groups=o_groups,
        n_routed_experts=n_experts,
        n_shared_experts=1,
        top_k=int(schema.top_k),
        route_scale=float(schema.route_scale),
        norm_topk_prob=True,
        swiglu_limit=float(schema.swiglu_limit),
        norm_eps=float(schema.norm_eps),
        sliding_window=min(32, max(16, hidden // 4)),
        kv_source_layers=tuple(range(n_layers)),
        index_source_layers=tuple(range(n_layers)),
        compress_ratios=(1,) * n_layers,
        index_n_heads=2,
        index_head_dim=index_head_dim,
        index_topk=min(16, max(4, head_dim // 4)),
        candidate_source_layer=-1,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        hc_eps=1e-6,
        engram_layers=(0,),
        engram_n_heads=2,
        engram_head_dim=16,
        engram_table_size=256,
        sidecar_rank=min(16, int(sidecar_rank), hidden),
        bit_mode=bit_mode,
        h_hidden_block=_largest_pow2_divisor(hidden, 512),
        h_inter_block=_largest_pow2_divisor(moe_inter, 128),
        sharding=eff_sharding,
        max_seq_len=max(int(max_seq_len), 2048),
        grad_checkpoint=False,
        teacher_expert_mxfp4=teacher_expert_mxfp4,
    )


def _copy_if_shape_matches(dst: torch.Tensor, src: torch.Tensor) -> bool:
    if tuple(dst.shape) == tuple(src.shape):
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        return True
    return False


def maybe_create_engram_provider(
    model_dir: str | Path,
    cfg: DeepSeekV41V2Config,
    *,
    loader: DS41ShardLoader | None = None,
    ep_group: dist.ProcessGroup | None = None,
) -> CPUMmapEngramProvider | None:
    """Instantiate `CPUMmapEngramProvider` when external Engram shards and `tokenizer.json` exist."""
    if not cfg.engram_layers:
        return None
    mdir = Path(model_dir)
    tok_json = mdir / "tokenizer.json"
    if not tok_json.is_file():
        return None
    ldr = loader if loader is not None else DS41ShardLoader(mdir)
    if not all(ldr.has_engram_embed(int(lid)) for lid in cfg.engram_layers):
        return None
    return CPUMmapEngramProvider(mdir, cfg, tokenizer_json=tok_json, ep_group=ep_group)


@torch.no_grad()
def load_lm_head_weight_from_ds41_checkpoint(
    model_dir: str | Path,
    device: torch.device,
) -> torch.Tensor:
    """Load ONLY the output `head.weight` (`~1.3 GiB`) onto `device` without instantiating full teacher or `embed`."""
    loader = DS41ShardLoader(model_dir)
    if loader.schema.head_key in loader.weight_map:
        raw = loader._read_keys((loader.schema.head_key,))
        head_t = raw[loader.schema.head_key]
    else:
        top = loader.load_embeddings_and_head(device="cpu")
        if "head" not in top:
            raise KeyError(f"Missing LM head weight in {model_dir}")
        head_t = top["head"]
    head_w = head_t.detach().to(device=device, dtype=torch.bfloat16, non_blocking=False).contiguous()
    del head_t
    return head_w


def select_hmse_layers(cfg: DeepSeekV41V2Config, *, teacher_mode: str) -> tuple[int, ...]:
    """Select representative HMSE layers (`L2, L8, L14, L20` = 40 KiB/tok in `nvme_cache` mode)."""
    if teacher_mode == "nvme_cache" and cfg.kv_source_layers:
        return tuple(int(i) for i in cfg.kv_source_layers)
    if cfg.index_source_layers:
        return tuple(int(i) for i in cfg.index_source_layers)
    return tuple(range(cfg.n_layers))


@torch.no_grad()
def _populate_dense_and_meta_from_ds41_checkpoint(
    model: DeepSeekV41TrellisV2Student,
    loader: DS41ShardLoader,
) -> None:
    """Load embeddings, LM head, norms, mHC, MLA, compressor, indexer, Engram projections, router, and shared experts."""
    dev = next(model.parameters()).device
    dense_out_dtype = model.cfg.resolve_dense_param_dtype(dev)

    top = loader.load_embeddings_and_head(device="cpu")
    if "embed" in top:
        _copy_if_shape_matches(model.embed.weight, top["embed"])
    if "norm" in top:
        _copy_if_shape_matches(model.final_norm.weight, top["norm"])
    if "head" in top:
        _copy_if_shape_matches(model.lm_head.weight, top["head"])
    del top

    for lid, blk in enumerate(model.layers):
        dense = loader.load_layer_full_dense(lid, device=dev, out_dtype=dense_out_dtype)

        # Layer norms, router, attention norms/sink, and mHC hyper-connections
        if "attn_norm" in dense:
            _copy_if_shape_matches(blk.attn_norm.weight, dense["attn_norm"])
        if "ffn_norm" in dense:
            _copy_if_shape_matches(blk.ffn_norm.weight, dense["ffn_norm"])
        if "router.weight" in dense:
            _copy_if_shape_matches(blk.ffn.gate.weight, dense["router.weight"])
        if "router.bias" in dense:
            _copy_if_shape_matches(blk.ffn.gate.bias, dense["router.bias"])
        if "attn.q_norm" in dense:
            _copy_if_shape_matches(blk.attn.q_norm.weight, dense["attn.q_norm"])
        if "attn.kv_norm" in dense:
            _copy_if_shape_matches(blk.attn.kv_norm.weight, dense["attn.kv_norm"])
        if "attn.attn_sink" in dense:
            _copy_if_shape_matches(blk.attn.attn_sink, dense["attn.attn_sink"])
        for hc_name in ("hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"):
            if hc_name in dense:
                _copy_if_shape_matches(getattr(blk, hc_name), dense[hc_name])

        # MLA projections
        if "attn.wq_a" in dense:
            _copy_if_shape_matches(blk.attn.wq_a.weight, dense["attn.wq_a"])
        if "attn.wq_b" in dense:
            _copy_if_shape_matches(blk.attn.wq_b.weight_master, dense["attn.wq_b"])
            blk.attn.wq_b.invalidate_cache()
        if "attn.wkv" in dense:
            _copy_if_shape_matches(blk.attn.wkv.weight_master, dense["attn.wkv"])
            blk.attn.wkv.invalidate_cache()
        if "attn.wo_a" in dense:
            wo_a_w = dense["attn.wo_a"]
            if wo_a_w.numel() == blk.attn.wo_a.weight_master.numel():
                blk.attn.wo_a.weight_master.copy_(
                    wo_a_w.reshape_as(blk.attn.wo_a.weight_master).to(device=dev, dtype=blk.attn.wo_a.weight_master.dtype)
                )
                blk.attn.wo_a.invalidate_cache()
        if "attn.wo_b" in dense:
            _copy_if_shape_matches(blk.attn.wo_b.weight_master, dense["attn.wo_b"])
            blk.attn.wo_b.invalidate_cache()

        # Compressor projections (KV-source layers: 2, 8, 14, 20 on DS41-1214)
        if blk.attn.compressor_wkv is not None and "attn.compressor.wkv" in dense:
            _copy_if_shape_matches(blk.attn.compressor_wkv.weight, dense["attn.compressor.wkv"])
        if blk.attn.compressor_wgate is not None and "attn.compressor.wgate" in dense:
            _copy_if_shape_matches(blk.attn.compressor_wgate.weight, dense["attn.compressor.wgate"])
        if blk.attn.compressor_norm is not None and "attn.compressor.norm" in dense:
            _copy_if_shape_matches(blk.attn.compressor_norm.weight, dense["attn.compressor.norm"])

        # Two-level DSA Indexer projections (layers 2, 8, 14, 20, 24, 28, 32, 36 on DS41-1214)
        if blk.attn.indexer is not None:
            if "attn.indexer.wq_b" in dense:
                _copy_if_shape_matches(blk.attn.indexer.wq_b.weight, dense["attn.indexer.wq_b"])
            if "attn.indexer.weights_proj" in dense:
                _copy_if_shape_matches(blk.attn.indexer.weights_proj.weight, dense["attn.indexer.weights_proj"])
            if blk.attn.indexer.wk is not None and "attn.indexer.wk" in dense:
                _copy_if_shape_matches(blk.attn.indexer.wk.weight, dense["attn.indexer.wk"])
            if blk.attn.indexer.k_norm is not None and "attn.indexer.k_norm" in dense:
                _copy_if_shape_matches(blk.attn.indexer.k_norm.weight, dense["attn.indexer.k_norm"])

        # Engram gating projections (layers 1, 14 on DS41-1214; embed tables stay CPU-mmap)
        if blk.engram is not None:
            if "engram.wkv" in dense:
                _copy_if_shape_matches(blk.engram.wkv.weight, dense["engram.wkv"])
            if "engram.q_weight" in dense:
                _copy_if_shape_matches(blk.engram.q_weight, dense["engram.q_weight"])
            if "engram.k_weight" in dense:
                _copy_if_shape_matches(blk.engram.k_weight, dense["engram.k_weight"])

        # Shared expert carriers
        for key_name, mod in (
            ("ffn.shared_experts.w1", blk.ffn.se_w1),
            ("ffn.shared_experts.w3", blk.ffn.se_w3),
            ("ffn.shared_experts.w2", blk.ffn.se_w2),
        ):
            if key_name in dense:
                _copy_if_shape_matches(mod.weight_master, dense[key_name])
                mod.invalidate_cache()
        del dense

    model.invalidate_weight_caches()


@torch.no_grad()
def populate_student_base_from_ds41_checkpoint(
    student: DeepSeekV41TrellisV2Student,
    model_dir: str | Path,
) -> DS41ShardLoader:
    """Populate non-routed base weights directly into a student without allocating teacher MXFP4 experts."""
    loader = DS41ShardLoader(model_dir)
    _populate_dense_and_meta_from_ds41_checkpoint(student, loader)
    return loader


@torch.no_grad()
def populate_teacher_from_ds41_checkpoint(
    teacher: DeepSeekV41TrellisV2Student,
    model_dir: str | Path,
) -> DS41ShardLoader:
    """Populate a `DeepSeekV41TrellisV2Student(..., is_teacher=True)` from DS41 safetensors shards.

    Uses zero-OOM native MXFP4 shard streaming (`blk.ffn.load_mxfp4_from_ds41_shard`) whenever
    `teacher.cfg.use_teacher_expert_mxfp4()` is True (all real DS41-1214 runs), avoiding 272 GiB
    FP32 expert materialization; retains the FP32 reference copy path only for tiny synthetic tests.
    """
    loader = DS41ShardLoader(model_dir)
    dev = next(teacher.parameters()).device
    _populate_dense_and_meta_from_ds41_checkpoint(teacher, loader)

    use_mxfp4 = teacher.cfg.use_teacher_expert_mxfp4()
    for lid, blk in enumerate(teacher.layers):
        if blk.ffn.sharding == "ep":
            eids = list(range(blk.ffn.expert_start, blk.ffn.expert_start + blk.ffn.n_local_experts))
        else:
            eids = list(range(blk.ffn.n_experts))

        if use_mxfp4:
            # Resolve shard path(s) via loader.weight_map and stream native MXFP4 directly (zero FP32!)
            shard_names = {
                loader.weight_map.get(loader.schema.expert_weight_key(lid, g_eid, proj))
                for g_eid in eids
                for proj in ("gate", "up", "down")
            }
            if len(shard_names) == 1 and None not in shard_names:
                shard_path = loader.ckpt_dir / next(iter(shard_names))
                blk.ffn.load_mxfp4_from_ds41_shard(
                    shard_path,
                    layer_id=lid,
                    tp_rank=blk.ffn.rank if blk.ffn.sharding == "tp" else 0,
                    tp_size=blk.ffn.world_size if blk.ffn.sharding == "tp" else 1,
                )
            else:
                packed_map = loader.load_layer_routed_experts_packed_mxfp4(lid, expert_ids=eids, device="cpu")
                eff_tp_size = blk.ffn.world_size if blk.ffn.sharding == "tp" else 1
                eff_tp_rank = blk.ffn.rank if blk.ffn.sharding == "tp" else 0
                for loc_i, g_eid in enumerate(eids):
                    entry = packed_map[g_eid]
                    for proj in ("gate", "up", "down"):
                        w_raw = entry[f"{proj}_w"]
                        s_raw = entry[f"{proj}_s"]
                        assert w_raw is not None and s_raw is not None, (
                            f"Native MXFP4 teacher requires packed weight + scale for layer {lid} expert {g_eid} {proj}"
                        )
                        if eff_tp_size > 1:
                            if proj in ("gate", "up"):
                                r0 = eff_tp_rank * blk.ffn.inter_local
                                r1 = r0 + blk.ffn.inter_local
                                w_raw = w_raw[r0:r1, :]
                                s_raw = s_raw[r0:r1, :]
                            else:
                                c0 = eff_tp_rank * blk.ffn.inter_local
                                c1 = c0 + blk.ffn.inter_local
                                w_raw = w_raw[:, c0 // 2 : c1 // 2]
                                s_raw = s_raw[:, c0 // 32 : c1 // 32]
                        blk.ffn.load_mxfp4_expert_weights(loc_i, proj, w_raw, s_raw)
                del packed_map
        else:
            # Compact synthetic test checkpoint fallback (dense FP32 expert reference storage)
            if blk.ffn.sharding == "ep":
                exps = loader.load_layer_routed_experts(lid, expert_ids=eids, device=dev, out_dtype=torch.float32)
            else:
                exps = loader.load_layer_routed_experts(
                    lid,
                    expert_ids=eids,
                    device=dev,
                    out_dtype=torch.float32,
                    tp_rank=blk.ffn.rank,
                    tp_size=blk.ffn.world_size,
                )
            assert blk.ffn.w_gate_ref is not None and blk.ffn.w_up_ref is not None and blk.ffn.w_down_ref is not None
            for loc_i, g_eid in enumerate(eids):
                blk.ffn.w_gate_ref[loc_i].copy_(exps[g_eid]["gate"])
                blk.ffn.w_up_ref[loc_i].copy_(exps[g_eid]["up"])
                blk.ffn.w_down_ref[loc_i].copy_(exps[g_eid]["down"])
            del exps

    teacher.invalidate_weight_caches()
    return loader


def _find_v3_tp_dir(student_dir: Path, tp_size: int) -> tuple[Path | None, int]:
    """Locate `trellismx_v2/tp{k}` (or direct layer safetensors dir) under `student_dir`."""
    def _has_layer_files(d: Path) -> bool:
        return bool(list(d.glob("layer-*-rank-*.safetensors")) or list(d.glob("layer_*_rank_*_v3.safetensors")))

    v3_root = student_dir / "trellismx_v2"
    if v3_root.is_dir():
        pref = v3_root / f"tp{tp_size}"
        if pref.is_dir() and _has_layer_files(pref):
            return pref, tp_size
        for cand in sorted(v3_root.glob("tp*")):
            if cand.is_dir() and _has_layer_files(cand):
                try:
                    return cand, int(cand.name[2:])
                except ValueError:
                    continue
    if student_dir.is_dir() and _has_layer_files(student_dir):
        return student_dir, tp_size
    return None, tp_size


@torch.no_grad()
def _restore_v3_qad_dense_and_param_tensors(
    student: DeepSeekV41TrellisV2Student,
    tp_dir: Path,
) -> bool:
    """Restore optional QAD-trained dense MXFP8 weights and norms/mHC/router/indexer/engram from rank-0 v3 files."""
    restored_any = False
    dev = next(student.parameters()).device
    for lid, blk in enumerate(student.layers):
        r0_path = tp_dir / f"layer-{lid:03d}-rank-0.safetensors"
        if not r0_path.is_file():
            continue
        with safe_open(str(r0_path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            if not any(k.startswith("qad.") for k in keys):
                continue
            restored_any = True

            dense_targets = (
                ("attn.wq_b", blk.attn.wq_b),
                ("attn.wkv", blk.attn.wkv),
                ("attn.wo_a", blk.attn.wo_a),
                ("attn.wo_b", blk.attn.wo_b),
                ("ffn.shared_experts.w1", blk.ffn.se_w1),
                ("ffn.shared_experts.w3", blk.ffn.se_w3),
                ("ffn.shared_experts.w2", blk.ffn.se_w2),
            )
            for dname, mod in dense_targets:
                wk = f"qad.dense.{dname}.weight_fp8"
                sk = f"qad.dense.{dname}.scale_e8m0"
                if wk in keys and sk in keys:
                    w_fp8 = sf.get_tensor(wk).to(device=dev)
                    s_u8 = sf.get_tensor(sk).to(device=dev)
                    deq = dequantize_mxfp8(w_fp8, s_u8, block_shape=(1, 32), out_dtype=torch.float32)
                    if deq.numel() == mod.weight_master.numel():
                        mod.weight_master.copy_(deq.reshape_as(mod.weight_master))
                        mod.invalidate_cache()

            param_targets: list[tuple[str, torch.Tensor]] = [
                ("attn_norm.weight", blk.attn_norm.weight),
                ("ffn_norm.weight", blk.ffn_norm.weight),
                ("attn.q_norm.weight", blk.attn.q_norm.weight),
                ("attn.kv_norm.weight", blk.attn.kv_norm.weight),
                ("attn.attn_sink", blk.attn.attn_sink),
                ("attn.wq_a.weight", blk.attn.wq_a.weight),
                ("hc_attn_fn", blk.hc_attn_fn),
                ("hc_attn_base", blk.hc_attn_base),
                ("hc_attn_scale", blk.hc_attn_scale),
                ("hc_ffn_fn", blk.hc_ffn_fn),
                ("hc_ffn_base", blk.hc_ffn_base),
                ("hc_ffn_scale", blk.hc_ffn_scale),
                ("ffn.gate.weight", blk.ffn.gate.weight),
                ("ffn.gate.bias", blk.ffn.gate.bias),
            ]
            if blk.attn.indexer is not None:
                param_targets.extend(
                    [
                        ("attn.indexer.wq_b.weight", blk.attn.indexer.wq_b.weight),
                        ("attn.indexer.weights_proj.weight", blk.attn.indexer.weights_proj.weight),
                    ]
                )
                if blk.attn.indexer.wk is not None:
                    param_targets.append(("attn.indexer.wk.weight", blk.attn.indexer.wk.weight))
                if blk.attn.indexer.k_norm is not None:
                    param_targets.append(("attn.indexer.k_norm.weight", blk.attn.indexer.k_norm.weight))
            if blk.engram is not None:
                param_targets.extend(
                    [
                        ("engram.wkv.weight", blk.engram.wkv.weight),
                        ("engram.q_weight", blk.engram.q_weight),
                        ("engram.k_weight", blk.engram.k_weight),
                    ]
                )
            for pname, dst in param_targets:
                tk = f"qad.param.{pname}"
                if tk in keys:
                    _copy_if_shape_matches(dst, sf.get_tensor(tk))
            if "qad.param.final_norm.weight" in keys:
                _copy_if_shape_matches(student.final_norm.weight, sf.get_tensor("qad.param.final_norm.weight"))
    return restored_any


@torch.no_grad()
def _restore_npk2_buffers_payload(
    student: DeepSeekV41TrellisV2Student,
    payload: Mapping[str, Any],
) -> None:
    """Restore lossless `student_npk2_buffers.pt` (linear or `N4 x K64` multi-chunk TP) bit-for-bit."""
    dev = next(student.parameters()).device
    for lid, blk in enumerate(student.layers):
        lkey = str(lid)
        if lkey not in payload["layers"]:
            raise KeyError(f"Layer {lid} missing from student_npk2_buffers.pt")
        lrec = payload["layers"][lkey]
        ffn = blk.ffn
        e_start = ffn.expert_start
        e_end = e_start + ffn.n_local_experts

        tile_layout = str(lrec.get("tile_layout", "linear"))
        rotation_conv = str(lrec.get("rotation_convention", "ptq_run"))
        saved_tp_chunks = int(lrec.get("tp_chunks", 1))
        bit_mode = str(lrec.get("bit_mode", ffn.bit_mode))
        ffn.tile_layout = tile_layout  # type: ignore[assignment]
        ffn.rotation_convention = rotation_conv  # type: ignore[assignment]
        ffn.bit_mode = bit_mode  # type: ignore[assignment]
        if "h_hidden_block" in lrec:
            ffn.h_hidden_block = int(lrec["h_hidden_block"])
        if "h_inter_block" in lrec:
            ffn.h_inter_block = int(lrec["h_inter_block"])

        if "gate_up_suh" in lrec:
            ffn.gate_up_suh.copy_(lrec["gate_up_suh"].to(device=dev, dtype=torch.float32))
        else:
            ffn.gate_up_suh.fill_(1.0)
        ffn.down_svh.copy_(lrec["down_svh"].to(device=dev, dtype=torch.float32))

        if ffn.sharding == "tp" and ffn.world_size > 1:
            if saved_tp_chunks != ffn.world_size:
                raise ValueError(
                    f"Layer {lid}: saved tp_chunks={saved_tp_chunks} != TP world_size={ffn.world_size}"
                )
            r_chunk = ffn.rank
            il = ffn.inter_local
            c_lo = r_chunk * il
            c_hi = c_lo + il
            ffn.tp_chunks = 1
            ffn.chunk_inter = il
            ffn.rate_table_tp = None
            ffn.s0_down_tp = None
            if "down_in_signs" in lrec:
                ffn.down_in_signs.copy_(lrec["down_in_signs"][:, c_lo:c_hi].to(device=dev, dtype=torch.float32))
            else:
                ffn.down_in_signs.fill_(1.0)
            if lrec.get("rate_table_tp") is not None:
                ffn.rate_table.copy_(lrec["rate_table_tp"][:, r_chunk, :].to(device=dev, dtype=torch.uint8))
            else:
                ffn.rate_table.copy_(lrec["rate_table"].to(device=dev, dtype=torch.uint8))
            ffn.s0_gate.copy_(lrec["s0_gate"][:, c_lo:c_hi].to(device=dev, dtype=torch.float32))
            ffn.s0_up.copy_(lrec["s0_up"][:, c_lo:c_hi].to(device=dev, dtype=torch.float32))
            if lrec.get("s0_down_tp") is not None:
                ffn.s0_down.copy_(lrec["s0_down_tp"][:, r_chunk, :].to(device=dev, dtype=torch.float32))
            else:
                ffn.s0_down.copy_(lrec["s0_down"].to(device=dev, dtype=torch.float32))

            ffn._clear_packed_npk2_buffers()
            ffn._packed_gate = []
            ffn._packed_up = []
            ffn._packed_down = []
            for e_loc in range(ffn.n_local_experts):
                for m_idx, slist in ((0, ffn._packed_gate), (1, ffn._packed_up), (2, ffn._packed_down)):
                    if f"npk2_m{m_idx}_tp" in lrec:
                        packed_t = lrec[f"npk2_m{m_idx}_tp"][e_loc][r_chunk].to(device=dev, dtype=torch.uint8).contiguous()
                    else:
                        packed_t = lrec[f"npk2_m{m_idx}"][e_loc].to(device=dev, dtype=torch.uint8).contiguous()
                    buf_name = f"npk2_m{m_idx}_e{e_loc}"
                    ffn.register_buffer(buf_name, packed_t, persistent=True)
                    slist.append(getattr(ffn, buf_name))
            continue

        # EP sharding or single-rank student (holds full inter_local, split across saved_tp_chunks)
        ffn.tp_chunks = saved_tp_chunks
        ffn.chunk_inter = int(lrec.get("chunk_inter", ffn.inter_local // saved_tp_chunks))
        if "down_in_signs" in lrec:
            ffn.down_in_signs.copy_(lrec["down_in_signs"][e_start:e_end].to(device=dev, dtype=torch.float32))
        else:
            ffn.down_in_signs.fill_(1.0)
        ffn.rate_table.copy_(lrec["rate_table"][e_start:e_end].to(device=dev, dtype=torch.uint8))
        ffn.s0_gate.copy_(lrec["s0_gate"][e_start:e_end].to(device=dev, dtype=torch.float32))
        ffn.s0_up.copy_(lrec["s0_up"][e_start:e_end].to(device=dev, dtype=torch.float32))
        ffn.s0_down.copy_(lrec["s0_down"][e_start:e_end].to(device=dev, dtype=torch.float32))

        ffn._clear_packed_npk2_buffers()
        ffn._packed_gate = []
        ffn._packed_up = []
        ffn._packed_down = []

        if saved_tp_chunks > 1:
            rt_tp = lrec["rate_table_tp"][e_start:e_end].to(device=dev, dtype=torch.uint8).contiguous()
            ffn.register_buffer("rate_table_tp", rt_tp, persistent=True)
            s0_d_tp = lrec["s0_down_tp"][e_start:e_end].to(device=dev, dtype=torch.float32).contiguous()
            ffn.s0_down_tp = torch.nn.Parameter(s0_d_tp)
            ffn.s0_down.requires_grad_(False)
            for e_loc in range(ffn.n_local_experts):
                g_eid = e_start + e_loc
                for c_idx in range(saved_tp_chunks):
                    for m_idx in (0, 1, 2):
                        packed_t = lrec[f"npk2_m{m_idx}_tp"][g_eid][c_idx].to(device=dev, dtype=torch.uint8).contiguous()
                        ffn.register_buffer(f"npk2_m{m_idx}_e{e_loc}_c{c_idx}", packed_t, persistent=True)
        else:
            ffn.rate_table_tp = None
            ffn.s0_down_tp = None
            for e_loc in range(ffn.n_local_experts):
                g_eid = e_start + e_loc
                for m_idx, slist in ((0, ffn._packed_gate), (1, ffn._packed_up), (2, ffn._packed_down)):
                    packed_t = lrec[f"npk2_m{m_idx}"][g_eid].to(device=dev, dtype=torch.uint8).contiguous()
                    buf_name = f"npk2_m{m_idx}_e{e_loc}"
                    ffn.register_buffer(buf_name, packed_t, persistent=True)
                    slist.append(getattr(ffn, buf_name))

    if not student.is_teacher:
        student.configure_wave1_trainable()


@torch.no_grad()
def _load_trainable_preserving_ep_s0(
    student: DeepSeekV41TrellisV2Student,
    trainable_path: Path,
    *,
    preserve_local_s0: bool,
) -> dict[str, Any]:
    """Load `student_trainable.pt` without letting rank-0's EP-sharded `s0` overwrite ranks 1..7."""
    if not preserve_local_s0:
        return student.load_trainable_checkpoint(trainable_path, optimizer=None)
    payload = torch.load(trainable_path, map_location="cpu", weights_only=False)
    if "codec_metadata" in payload:
        npk2_spec.validate_checkpoint_codec_metadata(payload["codec_metadata"])
    pmap = dict(student.named_parameters())
    for name, val in payload["trainable_params"].items():
        if ".ffn.s0_gate" in name or ".ffn.s0_up" in name or ".ffn.s0_down" in name:
            # Already restored per-rank from full gathered `student_npk2_buffers.pt` or `v3` safetensors
            continue
        if name not in pmap:
            raise KeyError(f"checkpoint parameter {name!r} not found in student model")
        pmap[name].copy_(val.to(device=pmap[name].device, dtype=pmap[name].dtype))
    for lid, bias_t in payload.get("router_biases", {}).items():
        blk = student.layers[int(lid)]
        blk.ffn.gate.bias.copy_(bias_t.to(device=blk.ffn.gate.bias.device, dtype=blk.ffn.gate.bias.dtype))
    student.invalidate_weight_caches()
    return payload.get("extra", {})


@torch.no_grad()
def load_student_from_v3_or_qad_dir(
    student: DeepSeekV41TrellisV2Student,
    teacher: DeepSeekV41TrellisV2Student | None,
    student_dir: str | Path,
    *,
    tp_size: int = 2,
    base_model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Initialize student from base weights + lossless `v3` `N4 x K64` safetensors or QAD checkpoint.

    ZERO greedy re-encoding: calls `student.load_v3_safetensors_dir(tp_dir, tp_size=found_tp)`
    directly when loading a `v3` PTQ directory, preserving CurveTQ Viterbi packed bit-rings,
    coupled rotation signs, per-chunk `s0_down_tp`, and mixed rates bit-for-bit.
    """
    sdir = Path(student_dir)

    # Copy exact non-routed base weights from teacher or directly from base DS41 shards (zero teacher OOM)
    if teacher is not None:
        student.initialize_from_teacher(teacher, quantize_experts=False)
    elif base_model_dir is not None:
        populate_student_base_from_ds41_checkpoint(student, base_model_dir)
    else:
        raise ValueError("load_student_from_v3_or_qad_dir requires either `teacher` or `base_model_dir`")

    info: dict[str, Any] = {
        "student_dir": str(sdir),
        "loaded_npk2_buffers": False,
        "loaded_v3_safetensors": False,
        "loaded_v3_qad_dense": False,
        "loaded_trainable_pt": False,
        "tile_layout": "linear",
        "tp_chunks": 1,
    }

    # Fast exact path: restore serialized ProceduralNPK2MoELayer buffers when present (QAD stage -> stage)
    npk2_buf_path = sdir / "student_npk2_buffers.pt"
    if npk2_buf_path.is_file():
        payload = torch.load(npk2_buf_path, map_location="cpu", weights_only=False)
        if "codec_metadata" in payload:
            npk2_spec.validate_checkpoint_codec_metadata(payload["codec_metadata"])
        _restore_npk2_buffers_payload(student, payload)
        info["loaded_npk2_buffers"] = True
    else:
        # Lossless direct `v3` N4 x K64 load (ZERO dequantization, ZERO greedy re-encoding!)
        tp_dir, found_tp = _find_v3_tp_dir(sdir, tp_size)
        if tp_dir is not None:
            student.load_v3_safetensors_dir(tp_dir, tp_size=found_tp)
            info["loaded_v3_safetensors"] = True
            info["v3_tp_dir"] = str(tp_dir)
            info["v3_tp_size"] = int(found_tp)
            if not (sdir / "student_trainable.pt").is_file():
                info["loaded_v3_qad_dense"] = _restore_v3_qad_dense_and_param_tensors(student, tp_dir)
        elif teacher is not None:
            # No prior v3 artifacts present; initialize routed experts from teacher directly
            student.initialize_from_teacher(teacher, quantize_experts=True)
        else:
            raise FileNotFoundError(f"No student_npk2_buffers.pt or v3 safetensors found under {sdir}")

    # Restore trainable QAD state (dense carriers, s0, sidecar, norms/mHC, Wave-2 routers/indexer/engram)
    trainable_path = sdir / "student_trainable.pt"
    if trainable_path.is_file():
        ffn0 = student.layers[0].ffn
        preserve_ep_s0 = (
            ffn0.sharding == "ep"
            and ffn0.world_size > 1
            and (info["loaded_npk2_buffers"] or info["loaded_v3_safetensors"])
        )
        _load_trainable_preserving_ep_s0(student, trainable_path, preserve_local_s0=preserve_ep_s0)
        info["loaded_trainable_pt"] = True

    if student.layers:
        info["tile_layout"] = str(student.layers[0].ffn.tile_layout)
        info["tp_chunks"] = int(student.layers[0].ffn.tp_chunks)

    student.invalidate_weight_caches()
    return info


def _sanitize_fp16_s0_pos(s0_f32: torch.Tensor) -> torch.Tensor:
    cleaned = torch.where(
        torch.isfinite(s0_f32) & (s0_f32 > 0.0),
        s0_f32,
        torch.full_like(s0_f32, FP16_MIN_NORMAL),
    )
    return cleaned.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_SAFE).to(torch.float16).contiguous()


@torch.no_grad()
def _collect_layer_qad_dense_and_param_tensors(
    blk: Any,
    *,
    final_norm_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Export trained dense MXFP8 weights and non-MXFP8 params (norms, mHC, router, indexer, Engram) for v3."""
    out: dict[str, torch.Tensor] = {}

    for dname, mod in (
        ("attn.wq_b", blk.attn.wq_b),
        ("attn.wkv", blk.attn.wkv),
        ("attn.wo_b", blk.attn.wo_b),
        ("ffn.shared_experts.w1", blk.ffn.se_w1),
        ("ffn.shared_experts.w3", blk.ffn.se_w3),
        ("ffn.shared_experts.w2", blk.ffn.se_w2),
    ):
        q_fp8, sc_e8m0, _ = mod.export_mxfp8()
        out[f"qad.dense.{dname}.weight_fp8"] = q_fp8.detach().cpu().contiguous()
        out[f"qad.dense.{dname}.scale_e8m0"] = sc_e8m0.detach().cpu().contiguous().view(torch.uint8)

    # FullRankMXFP8GroupedWoA
    wo_a = blk.attn.wo_a
    wo_a_2d = wo_a.weight_master.detach().reshape(wo_a.n_groups * wo_a.o_lora_rank, wo_a.group_in_dim)
    q_woa, sc_woa, _, _ = quantize_mxfp8_1x32(
        wo_a_2d,
        prev_exp=wo_a._prev_exp,
        exponent_hysteresis=wo_a.exponent_hysteresis,
    )
    out["qad.dense.attn.wo_a.weight_fp8"] = q_woa.detach().cpu().contiguous()
    out["qad.dense.attn.wo_a.scale_e8m0"] = sc_woa.detach().cpu().contiguous().view(torch.uint8)

    # Norms, mHC, sinks, wq_a, router + aux bias, indexer, Engram projections
    out["qad.param.attn_norm.weight"] = blk.attn_norm.weight.detach().cpu().to(torch.float32).contiguous()
    out["qad.param.ffn_norm.weight"] = blk.ffn_norm.weight.detach().cpu().to(torch.float32).contiguous()
    out["qad.param.attn.q_norm.weight"] = blk.attn.q_norm.weight.detach().cpu().to(torch.float32).contiguous()
    out["qad.param.attn.kv_norm.weight"] = blk.attn.kv_norm.weight.detach().cpu().to(torch.float32).contiguous()
    out["qad.param.attn.attn_sink"] = blk.attn.attn_sink.detach().cpu().to(torch.float32).contiguous()
    out["qad.param.attn.wq_a.weight"] = blk.attn.wq_a.weight.detach().cpu().to(torch.bfloat16).contiguous()
    for hc_name in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
        out[f"qad.param.{hc_name}"] = getattr(blk, hc_name).detach().cpu().to(torch.float32).contiguous()
    out["qad.param.ffn.gate.weight"] = blk.ffn.gate.weight.detach().cpu().to(torch.bfloat16).contiguous()
    out["qad.param.ffn.gate.bias"] = blk.ffn.gate.bias.detach().cpu().to(torch.float32).contiguous()

    if blk.attn.indexer is not None:
        out["qad.param.attn.indexer.wq_b.weight"] = blk.attn.indexer.wq_b.weight.detach().cpu().to(torch.bfloat16).contiguous()
        out["qad.param.attn.indexer.weights_proj.weight"] = (
            blk.attn.indexer.weights_proj.weight.detach().cpu().to(torch.bfloat16).contiguous()
        )
        if blk.attn.indexer.wk is not None:
            out["qad.param.attn.indexer.wk.weight"] = blk.attn.indexer.wk.weight.detach().cpu().to(torch.bfloat16).contiguous()
        if blk.attn.indexer.k_norm is not None:
            out["qad.param.attn.indexer.k_norm.weight"] = (
                blk.attn.indexer.k_norm.weight.detach().cpu().to(torch.float32).contiguous()
            )
    if blk.engram is not None:
        out["qad.param.engram.wkv.weight"] = blk.engram.wkv.weight.detach().cpu().to(torch.bfloat16).contiguous()
        out["qad.param.engram.q_weight"] = blk.engram.q_weight.detach().cpu().to(torch.float32).contiguous()
        out["qad.param.engram.k_weight"] = blk.engram.k_weight.detach().cpu().to(torch.float32).contiguous()
    if final_norm_weight is not None:
        out["qad.param.final_norm.weight"] = final_norm_weight.detach().cpu().to(torch.float32).contiguous()
    return out


@torch.no_grad()
def _gather_layer_npk2_buffers(
    blk: Any,
    pg: dist.ProcessGroup | None,
    *,
    rank0_only: bool = True,
) -> dict[str, Any] | None:
    """Gather lossless layer NPK2 buffers (including `N4 x K64`, `tp_chunks`, signs, and `s0_down_tp`).

    When `rank0_only=True` under multi-rank distributed execution, gathers metadata/scales first and
    then each `(matrix, tp_chunk)` packed trellis list individually onto rank 0 via `dist.gather_object`
    so peak NCCL staging stays < 1 GiB/call and non-zero ranks hold zero gathered copies.
    """
    ffn = blk.ffn
    tp_chunks = int(ffn.tp_chunks)
    meta_rec: dict[str, Any] = {
        "sharding": str(ffn.sharding),
        "rank": int(ffn.rank),
        "expert_start": int(ffn.expert_start),
        "n_local_experts": int(ffn.n_local_experts),
        "tile_layout": str(ffn.tile_layout),
        "rotation_convention": str(ffn.rotation_convention),
        "h_hidden_block": int(ffn.h_hidden_block),
        "h_inter_block": int(ffn.h_inter_block),
        "tp_chunks": tp_chunks,
        "chunk_inter": int(ffn.chunk_inter),
        "bit_mode": str(ffn.bit_mode),
        "rate_table": ffn.rate_table.detach().cpu(),
        "rate_table_tp": None if ffn.rate_table_tp is None else ffn.rate_table_tp.detach().cpu(),
        "s0_gate": ffn.s0_gate.detach().cpu(),
        "s0_up": ffn.s0_up.detach().cpu(),
        "s0_down": ffn.s0_down.detach().cpu(),
        "s0_down_tp": None if ffn.s0_down_tp is None else ffn.s0_down_tp.detach().cpu(),
        "gate_up_suh": ffn.gate_up_suh.detach().cpu(),
        "down_in_signs": ffn.down_in_signs.detach().cpu(),
        "down_svh": ffn.down_svh.detach().cpu(),
    }

    if pg is None or not dist.is_initialized() or dist.get_world_size(pg) == 1:
        out = {k: v for k, v in meta_rec.items() if k not in ("sharding", "rank", "expert_start", "n_local_experts")}
        if tp_chunks > 1:
            for m_idx in (0, 1, 2):
                out[f"npk2_m{m_idx}_tp"] = [
                    [getattr(ffn, f"npk2_m{m_idx}_e{e}_c{c}").detach().cpu() for c in range(tp_chunks)]
                    for e in range(ffn.n_local_experts)
                ]
        else:
            for m_idx in (0, 1, 2):
                out[f"npk2_m{m_idx}"] = [
                    getattr(ffn, f"npk2_m{m_idx}_e{e}").detach().cpu() for e in range(ffn.n_local_experts)
                ]
        return out

    ws = dist.get_world_size(pg)
    my_rank = dist.get_rank(pg)
    is_dst = (my_rank == 0) or (not rank0_only)

    def _gather_obj(obj: Any) -> list[Any] | None:
        if rank0_only:
            buf: list[Any] | None = ([None] * ws) if my_rank == 0 else None
            dist.gather_object(obj, buf, dst=0, group=pg)
            return buf
        buf_all: list[Any] = [None] * ws
        dist.all_gather_object(buf_all, obj, group=pg)
        return buf_all

    gathered_meta = _gather_obj(meta_rec)

    if str(ffn.sharding) == "tp":
        order_idx: list[int] = []
        out_tp: dict[str, Any] | None = None
        if is_dst:
            assert gathered_meta is not None
            order_idx = sorted(range(ws), key=lambda i: int(gathered_meta[i]["rank"]))
            valid = [gathered_meta[i] for i in order_idx]
            n_exp = int(valid[0]["rate_table"].shape[0])
            out_tp = {
                "tile_layout": valid[0]["tile_layout"],
                "rotation_convention": valid[0]["rotation_convention"],
                "h_hidden_block": valid[0]["h_hidden_block"],
                "h_inter_block": valid[0]["h_inter_block"],
                "tp_chunks": ws,
                "chunk_inter": valid[0]["chunk_inter"],
                "bit_mode": valid[0]["bit_mode"],
                "rate_table": valid[0]["rate_table"],
                "rate_table_tp": torch.stack([g["rate_table"] for g in valid], dim=1),
                "s0_gate": torch.cat([g["s0_gate"] for g in valid], dim=1),
                "s0_up": torch.cat([g["s0_up"] for g in valid], dim=1),
                "s0_down": valid[0]["s0_down"],
                "s0_down_tp": torch.stack([g["s0_down"] for g in valid], dim=1),
                "gate_up_suh": valid[0]["gate_up_suh"],
                "down_in_signs": torch.cat([g["down_in_signs"] for g in valid], dim=1),
                "down_svh": valid[0]["down_svh"],
            }
        for m_idx in (0, 1, 2):
            local_m = [getattr(ffn, f"npk2_m{m_idx}_e{e}").detach().cpu() for e in range(ffn.n_local_experts)]
            g_m = _gather_obj(local_m)
            if is_dst and out_tp is not None:
                assert g_m is not None
                ordered_m = [g_m[i] for i in order_idx]
                n_exp = int(out_tp["rate_table"].shape[0])
                out_tp[f"npk2_m{m_idx}_tp"] = [[sub[e] for sub in ordered_m] for e in range(n_exp)]
            del local_m, g_m
        return out_tp

    order_idx_ep: list[int] = []
    out_ep: dict[str, Any] | None = None
    if is_dst:
        assert gathered_meta is not None
        order_idx_ep = sorted(range(ws), key=lambda i: int(gathered_meta[i]["expert_start"]))
        valid = [gathered_meta[i] for i in order_idx_ep]
        out_ep = {
            "tile_layout": valid[0]["tile_layout"],
            "rotation_convention": valid[0]["rotation_convention"],
            "h_hidden_block": valid[0]["h_hidden_block"],
            "h_inter_block": valid[0]["h_inter_block"],
            "tp_chunks": tp_chunks,
            "chunk_inter": valid[0]["chunk_inter"],
            "bit_mode": valid[0]["bit_mode"],
            "rate_table": torch.cat([g["rate_table"] for g in valid], dim=0),
            "rate_table_tp": (
                torch.cat([g["rate_table_tp"] for g in valid], dim=0)
                if valid[0]["rate_table_tp"] is not None
                else None
            ),
            "s0_gate": torch.cat([g["s0_gate"] for g in valid], dim=0),
            "s0_up": torch.cat([g["s0_up"] for g in valid], dim=0),
            "s0_down": torch.cat([g["s0_down"] for g in valid], dim=0),
            "s0_down_tp": (
                torch.cat([g["s0_down_tp"] for g in valid], dim=0)
                if valid[0]["s0_down_tp"] is not None
                else None
            ),
            "gate_up_suh": valid[0]["gate_up_suh"],
            "down_in_signs": torch.cat([g["down_in_signs"] for g in valid], dim=0),
            "down_svh": valid[0]["down_svh"],
        }

    if tp_chunks > 1:
        for m_idx in (0, 1, 2):
            per_chunk_lists: list[list[torch.Tensor]] = []
            for c_idx in range(tp_chunks):
                local_mc = [
                    getattr(ffn, f"npk2_m{m_idx}_e{e}_c{c_idx}").detach().cpu()
                    for e in range(ffn.n_local_experts)
                ]
                g_mc = _gather_obj(local_mc)
                if is_dst and out_ep is not None:
                    assert g_mc is not None
                    per_chunk_lists.append([t for i in order_idx_ep for t in g_mc[i]])
                del local_mc, g_mc
            if is_dst and out_ep is not None:
                n_exp_tot = len(per_chunk_lists[0])
                out_ep[f"npk2_m{m_idx}_tp"] = [
                    [per_chunk_lists[c_idx][e] for c_idx in range(tp_chunks)] for e in range(n_exp_tot)
                ]
            del per_chunk_lists
    else:
        for m_idx in (0, 1, 2):
            local_m = [getattr(ffn, f"npk2_m{m_idx}_e{e}").detach().cpu() for e in range(ffn.n_local_experts)]
            g_m = _gather_obj(local_m)
            if is_dst and out_ep is not None:
                assert g_m is not None
                out_ep[f"npk2_m{m_idx}"] = [t for i in order_idx_ep for t in g_m[i]]
            del local_m, g_m

    return out_ep


@torch.no_grad()
def export_student_checkpoint(
    student: DeepSeekV41TrellisV2Student,
    out_dir: str | Path,
    *,
    lock_file: str | Path,
    source_v3_dir: str | Path | None = None,
    tp_size: int = 2,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
    stage_name: str = "qad",
    pg: dist.ProcessGroup | None = None,
    rank: int = 0,
    export_v3_safetensors: bool = True,
) -> dict[str, Any]:
    """Save trainable checkpoint and verified lossless `v3` safetensors + manifest layer-by-layer.

    Streams one layer at a time to rank 0 (< 4.5 GiB peak host RAM on 40L 543.6B DS41-1214 instead
    of materializing all 40 layers across 8 ranks). On compact smoke models (`hidden_size < 2048`)
    or when `export_v3_safetensors=False`, also writes `student_npk2_buffers.pt`; on full-scale
    DS41-1214 (`hidden_size >= 2048` with `export_v3_safetensors=True`), the lossless `N4 x K64`
    `v3` safetensors + `student_trainable.pt` are the sole bit-exact canonical artifact.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lock = validate_npk2_lock(lock_file)

    cfg = student.cfg
    write_npk2_buffers_pt = (not export_v3_safetensors) or (int(cfg.hidden_size) < 2048)
    gathered_layers: dict[str, dict[str, Any]] = {}
    layers_info: list[dict[str, Any]] = []
    gains_map = {r.name: r.gain(lock.bit_mode) for r in PTQ_RATE_MENU}
    n_layers_tot = len(student.layers)

    if rank == 0:
        # 1. Trainable checkpoint (bit-exact resume & downstream QAD chaining)
        student.save_trainable_checkpoint(
            out / "student_trainable.pt",
            optimizer=optimizer,
            extra=extra or {"stage": stage_name},
        )

    # 2. Stream layer-by-layer gather onto rank 0 and immediately write lossless v3 safetensors
    for lid, blk in enumerate(student.layers):
        lbuf = _gather_layer_npk2_buffers(blk, pg, rank0_only=True)
        if rank != 0:
            continue
        assert lbuf is not None
        if write_npk2_buffers_pt:
            gathered_layers[str(lid)] = lbuf

        if export_v3_safetensors:
            is_n4k64 = str(lbuf.get("tile_layout", "linear")) == "n4k64"
            if is_n4k64:
                eff_tp = int(lbuf.get("tp_chunks", 1))
                inter_local = int(lbuf.get("chunk_inter", cfg.moe_intermediate_size // eff_tp))
            else:
                eff_tp = (
                    tp_size
                    if (cfg.moe_intermediate_size % tp_size == 0 and (cfg.moe_intermediate_size // tp_size) % 64 == 0)
                    else 1
                )
                inter_local = cfg.moe_intermediate_size // eff_tp

            n_experts = int(lbuf["rate_table"].shape[0])

            # Gather sidecar tensors [H, R] and [H, R] (transposed v_proj)
            if blk.ffn.sidecar is not None:
                sc_u_full = blk.ffn.sidecar.u_proj.detach().cpu().to(torch.bfloat16)  # [H, R]
                sc_v_full = blk.ffn.sidecar.v_proj.detach().cpu().t().to(torch.bfloat16)  # [H, R]
            else:
                r_sc = max(eff_tp, cfg.sidecar_rank)
                sc_u_full = torch.zeros((cfg.hidden_size, r_sc), dtype=torch.bfloat16)
                sc_v_full = torch.zeros((cfg.hidden_size, r_sc), dtype=torch.bfloat16)
            sc_rank_full = int(sc_u_full.shape[1])
            sc_rank_local = max(1, sc_rank_full // eff_tp)

            dense_s0_export = {
                "dense.attn.wq_b.s0_dense_fp16": _sanitize_fp16_s0_pos(blk.attn.wq_b.s0_dense.detach().cpu()),
                "dense.attn.wkv.s0_dense_fp16": _sanitize_fp16_s0_pos(blk.attn.wkv.s0_dense.detach().cpu()),
                "dense.attn.wo_a.s0_dense_fp16": _sanitize_fp16_s0_pos(blk.attn.wo_a.s0_dense.detach().cpu().reshape(-1)),
                "dense.attn.wo_b.s0_dense_fp16": _sanitize_fp16_s0_pos(blk.attn.wo_b.s0_dense.detach().cpu()),
                "dense.ffn.shared_experts.w1.s0_dense_fp16": _sanitize_fp16_s0_pos(blk.ffn.se_w1.s0_dense.detach().cpu()),
                "dense.ffn.shared_experts.w3.s0_dense_fp16": _sanitize_fp16_s0_pos(blk.ffn.se_w3.s0_dense.detach().cpu()),
                "dense.ffn.shared_experts.w2.s0_dense_fp16": _sanitize_fp16_s0_pos(blk.ffn.se_w2.s0_dense.detach().cpu()),
            }
            qad_extra_r0 = _collect_layer_qad_dense_and_param_tensors(
                blk,
                final_norm_weight=(student.final_norm.weight if lid == n_layers_tot - 1 else None),
            )

            rank_entries: list[dict[str, Any]] = []
            for tp_rank in range(eff_tp):
                rel_path = Path("trellismx_v2") / f"tp{eff_tp}" / f"layer-{lid:03d}-rank-{tp_rank}.safetensors"
                out_st = out / rel_path
                out_st.parent.mkdir(parents=True, exist_ok=True)
                u_tp = sc_u_full[:, tp_rank * sc_rank_local : (tp_rank + 1) * sc_rank_local].contiguous()
                v_tp = sc_v_full[:, tp_rank * sc_rank_local : (tp_rank + 1) * sc_rank_local].contiguous()
                sl_lo = tp_rank * inter_local
                sl_hi = sl_lo + inter_local

                if is_n4k64:
                    # DIRECT ZERO-REENCODE EXPORT: writes exact N4 x K64 packed bit-rings + updated s0!
                    rates_tp = (
                        lbuf["rate_table_tp"][:, tp_rank, :].to(torch.uint8).contiguous()
                        if lbuf.get("rate_table_tp") is not None
                        else lbuf["rate_table"].to(torch.uint8).contiguous()
                    )
                    suh_fp16 = lbuf["gate_up_suh"].to(torch.float16).contiguous()
                    d_svh_fp16 = lbuf["down_svh"].to(torch.float16).contiguous()
                    d_in_signs_fp16 = lbuf["down_in_signs"][:, sl_lo:sl_hi].to(torch.float16).contiguous()

                    tensors: dict[str, torch.Tensor] = {
                        "expert_rates_u8": rates_tp,
                        "gate_up_suh_fp16": suh_fp16,
                        "down_svh_fp16": d_svh_fp16,
                        "down_in_signs_fp16": d_in_signs_fp16,
                        "moe_sidecar.u_bf16": u_tp,
                        "moe_sidecar.v_bf16": v_tp,
                        **dense_s0_export,
                    }
                    if tp_rank == 0:
                        tensors.update(qad_extra_r0)

                    use_tp_lists = eff_tp > 1 and "npk2_m0_tp" in lbuf
                    for p_idx, pname in enumerate(("gate", "up", "down")):
                        for rate in PTQ_RATE_MENU:
                            eids = [e for e in range(n_experts) if int(rates_tp[e, p_idx].item()) == rate.rate_id]
                            if not eids:
                                continue
                            pref = f"{rate.name}.{pname}"
                            if use_tp_lists:
                                trellis_list = [lbuf[f"npk2_m{p_idx}_tp"][e][tp_rank] for e in eids]
                            else:
                                trellis_list = [lbuf[f"npk2_m{p_idx}"][e] for e in eids]
                            if p_idx == 0:
                                s0_src = lbuf["s0_gate"][eids, sl_lo:sl_hi]
                            elif p_idx == 1:
                                s0_src = lbuf["s0_up"][eids, sl_lo:sl_hi]
                            else:
                                if lbuf.get("s0_down_tp") is not None and eff_tp > 1:
                                    s0_src = lbuf["s0_down_tp"][eids, tp_rank, :]
                                else:
                                    s0_src = lbuf["s0_down"][eids, :]
                            tensors[f"{pref}.expert_ids"] = torch.tensor(eids, dtype=torch.int32)
                            tensors[f"{pref}.trellis"] = torch.stack(trellis_list, dim=0).to(torch.uint8).contiguous()
                            tensors[f"{pref}.s0_fp16"] = _sanitize_fp16_s0_pos(s0_src)
                    hadamard_hidden_val = int(lbuf.get("h_hidden_block", _largest_pow2_divisor(cfg.hidden_size, 512)))
                    hadamard_inter_val = int(lbuf.get("h_inter_block", select_inter_hadamard_block(inter_local)))
                else:
                    # Linear-layout fallback (only when student was initialized from teacher without v3)
                    rates_u8 = lbuf["rate_table"].to(torch.uint8).contiguous()
                    suh = lbuf["gate_up_suh"].to(torch.float32)
                    d_svh = lbuf["down_svh"].to(torch.float32)
                    d_in_signs = lbuf["down_in_signs"][:, sl_lo:sl_hi].to(torch.float16).contiguous()
                    tensors = {
                        "expert_rates_u8": rates_u8,
                        "gate_up_suh_fp16": suh.to(torch.float16),
                        "down_svh_fp16": d_svh.to(torch.float16),
                        "down_in_signs_fp16": d_in_signs,
                        "moe_sidecar.u_bf16": u_tp,
                        "moe_sidecar.v_bf16": v_tp,
                        **dense_s0_export,
                    }
                    if tp_rank == 0:
                        tensors.update(qad_extra_r0)
                    enc_by_proj: dict[tuple[int, int], list[tuple[int, torch.Tensor, torch.Tensor]]] = {}
                    for e in range(n_experts):
                        for p_idx, (m_key, rows_full, cols_full) in enumerate(
                            (
                                ("npk2_m0", cfg.moe_intermediate_size, cfg.hidden_size),
                                ("npk2_m1", cfg.moe_intermediate_size, cfg.hidden_size),
                                ("npk2_m2", cfg.hidden_size, cfg.moe_intermediate_size),
                            )
                        ):
                            r_id = int(rates_u8[e, p_idx].item())
                            spec = RATE_BY_CODE[r_id]
                            ptq_rate = PTQ_RATE_BY_ID[r_id]
                            raw_dec = decode_npk2_tiles_ref(
                                lbuf[m_key][e], spec.k_step, bit_mode=lock.bit_mode, out_dtype=torch.float32
                            ).view(rows_full, cols_full)
                            s0_key = ("s0_gate", "s0_up", "s0_down")[p_idx]
                            w_rot_full = raw_dec * lbuf[s0_key][e].unsqueeze(1)
                            if p_idx in (0, 1):
                                w_unrot = block_hadamard_exact(w_rot_full, cfg.h_hidden_block)[sl_lo:sl_hi, :]
                                w_re = rotate_fc1_w13(w_unrot, suh, h_hidden=512)
                            else:
                                w_unrot = block_hadamard_exact(
                                    block_hadamard_exact(w_rot_full.t(), cfg.h_hidden_block).t(), cfg.h_inter_block
                                )[:, sl_lo:sl_hi]
                                w_re = rotate_fc2_w2(
                                    w_unrot, torch.ones((inter_local,), dtype=torch.float32), d_svh, h_hidden=512
                                )
                            packed_n4, s0_fp16, _ = encode_matrix_curvetq_llvq(
                                w_re,
                                ptq_rate,
                                hessian_rot=None,
                                bit_mode=lock.bit_mode,
                                arithmetic="half2",
                                beam_width=16 if not torch.cuda.is_available() else 64,
                            )
                            enc_by_proj.setdefault((p_idx, r_id), []).append((e, packed_n4.cpu(), s0_fp16.cpu()))

                    for p_idx, pname in enumerate(("gate", "up", "down")):
                        for rate in PTQ_RATE_MENU:
                            items = enc_by_proj.get((p_idx, rate.rate_id), [])
                            if not items:
                                continue
                            pref = f"{rate.name}.{pname}"
                            tensors[f"{pref}.expert_ids"] = torch.tensor([x[0] for x in items], dtype=torch.int32)
                            tensors[f"{pref}.trellis"] = torch.stack([x[1] for x in items], dim=0).contiguous()
                            tensors[f"{pref}.s0_fp16"] = torch.stack([x[2] for x in items], dim=0).contiguous()
                    hadamard_hidden_val = _largest_pow2_divisor(cfg.hidden_size, 512)
                    hadamard_inter_val = select_inter_hadamard_block(inter_local)

                meta = {
                    "schema": npk2_spec.SCHEMA_VERSION,
                    "schema_version": npk2_spec.SCHEMA_VERSION,
                    "display_name": npk2_spec.DISPLAY_NAME,
                    "codec": npk2_spec.CODEC_NAME,
                    "codec_name": npk2_spec.CODEC_NAME,
                    "variant": lock.variant,
                    "codec_variant": lock.variant,
                    "bit_mode": lock.bit_mode,
                    "bit_mode_int": str(lock.bit_mode_int),
                    "m_const": f"0x{lock.m_const:08X}",
                    "c_const": f"0x{lock.c_const:08X}",
                    "layout_version": lock.layout_version,
                    "lock_sha256": lock.lock_sha256,
                    "tile_shape": "4x64",
                    "s0_dtype": npk2_spec.S0_DTYPE,
                    "gain_absorbed_in_s0": "true",
                    "gain_law": "absorbed-in-s0-fp16",
                    "gains_info_json": json.dumps(gains_map, sort_keys=True, separators=(",", ":")),
                    "layer": str(lid),
                    "rank": str(tp_rank),
                    "world_size": str(eff_tp),
                    "hidden": str(cfg.hidden_size),
                    "intermediate_per_rank": str(inter_local),
                    "hadamard_hidden": str(hadamard_hidden_val),
                    "hadamard_inter": str(hadamard_inter_val),
                    "n_experts": str(n_experts),
                    "qad_stage": stage_name,
                    "zero_reencode_export": "true" if is_n4k64 else "false",
                }
                npk2_spec.validate_checkpoint_codec_metadata(meta)

                tmp_st = out_st.with_suffix(".safetensors.tmp")
                save_safetensors_pt(tensors, str(tmp_st), metadata=meta)
                os.replace(tmp_st, out_st)
                rank_entries.append(
                    {
                        "rank": tp_rank,
                        "path": str(rel_path),
                        "bytes": int(out_st.stat().st_size),
                        "sha256": sha256_file(out_st),
                    }
                )
            layers_info.append({"layer": lid, "ranks": rank_entries})
        del lbuf

    manifest: dict[str, Any] = {}
    if rank == 0:
        if write_npk2_buffers_pt:
            buf_tmp = out / "student_npk2_buffers.pt.tmp"
            torch.save(
                {
                    "codec_metadata": npk2_spec.checkpoint_codec_metadata(),
                    "lock_sha256": lock.lock_sha256,
                    "stage": stage_name,
                    "n_layers": len(student.layers),
                    "layers": gathered_layers,
                },
                buf_tmp,
            )
            os.replace(buf_tmp, out / "student_npk2_buffers.pt")
        gathered_layers.clear()

        manifest = {
            "schema": npk2_spec.SCHEMA_VERSION,
            "display_name": npk2_spec.DISPLAY_NAME,
            "codec": npk2_spec.CODEC_NAME,
            "variant": lock.variant,
            "bit_mode": lock.bit_mode,
            "m_const": f"0x{lock.m_const:08X}",
            "c_const": f"0x{lock.c_const:08X}",
            "layout_version": lock.layout_version,
            "lock_sha256": lock.lock_sha256,
            "stage": stage_name,
            "n_layers": len(student.layers),
            "n_experts": student.cfg.n_routed_experts,
            "hidden_size": student.cfg.hidden_size,
            "moe_intermediate_size": student.cfg.moe_intermediate_size,
            "trainable_checkpoint": "student_trainable.pt",
            "npk2_buffers": "student_npk2_buffers.pt" if write_npk2_buffers_pt else None,
            "layers": layers_info,
        }
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
        atomic_write_json(out / "trellismx_v2_manifest.json", manifest)

    if pg is not None and dist.is_initialized():
        dist.barrier()
    return manifest


# ---------------------------------------------------------------------------
# Sealed Step 1 Split & Evaluation Pack Loaders (.safetensors and .pt)
# ---------------------------------------------------------------------------

def _load_input_ids_tensor(path: Path) -> torch.Tensor:
    if path.suffix == ".safetensors":
        data = load_safetensors_pt(str(path))
        if "input_ids" not in data:
            raise KeyError(f"Missing 'input_ids' tensor in {path}")
        t = data["input_ids"]
    else:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "input_ids" in payload:
            t = payload["input_ids"]
        elif isinstance(payload, torch.Tensor):
            t = payload
        elif isinstance(payload, list) and payload and isinstance(payload[0], dict):
            t = torch.stack([torch.as_tensor(w["input_ids"], dtype=torch.long).reshape(-1) for w in payload], dim=0)
        else:
            raise TypeError(f"Unsupported token pack format in {path}: {type(payload)}")
    t = t.to(torch.long)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    return t.contiguous()


def _clamp_seq_and_vocab(ids: torch.Tensor, vocab_size: int, max_tokens: int) -> torch.Tensor:
    out = ids
    if max_tokens > 0 and out.shape[-1] > max_tokens:
        out = out[..., :max_tokens]
    if out.numel() > 0 and int(out.max().item()) >= vocab_size:
        out = out.remainder(vocab_size)
    return out.contiguous()


def load_split_windows(
    splits_dir: str | Path,
    split_name: str,
    *,
    vocab_size: int,
    max_tokens_per_sample: int = 0,
    max_windows: int = 0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load `P_VAL`, `P_CAL`, or `P_DRAFT` `[N, L]` int64 token windows from Step 1 outputs."""
    sdir = Path(splits_dir)
    manifest: dict[str, Any] = {}
    man_path = sdir / "splits_manifest.json"
    if man_path.is_file():
        manifest = json.loads(man_path.read_text(encoding="utf-8"))

    candidates: list[Path] = []
    if manifest and split_name in manifest.get("splits", {}):
        mp = manifest["splits"][split_name].get("path")
        if mp:
            p_m = Path(mp)
            candidates.append(p_m)
            candidates.append(sdir / "packs" / p_m.name)
    candidates.extend(
        [
            sdir / "packs" / f"{split_name}.safetensors",
            sdir / f"{split_name}.safetensors",
            sdir / "packs" / f"{split_name}.pt",
            sdir / f"{split_name}.pt",
            sdir / f"{split_name.lower()}.pt",
        ]
    )

    chosen = next((c for c in candidates if c.is_file()), None)
    if chosen is None:
        raise FileNotFoundError(
            f"Could not locate split {split_name!r} under {sdir}; tried {[str(c) for c in candidates[:4]]}"
        )

    ids = _load_input_ids_tensor(chosen)
    if max_windows > 0 and ids.shape[0] > max_windows:
        ids = ids[:max_windows]
    ids = _clamp_seq_and_vocab(ids, vocab_size=vocab_size, max_tokens=max_tokens_per_sample)
    return ids, manifest


def load_qad_blend_pools(
    splits_dir: str | Path,
    *,
    vocab_size: int,
    seq_len_min: int = 2048,
    seq_len_max: int = 16384,
    max_tokens_per_sample: int = 0,
    max_windows_per_pack: int = 0,
    pool_seed: int = 20261223,
) -> tuple[list[Wave1Sample], list[Wave1Sample], list[Wave1Sample], list[Wave1Sample], dict[str, Any]]:
    """Load Step 1 `P_QAD` packs into `(rollout_short, rollout_long, raw_short, raw_long)` pools."""
    sdir = Path(splits_dir)
    man_path = sdir / "splits_manifest.json"
    manifest: dict[str, Any] = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else {}
    qad_meta = manifest.get("splits", {}).get("P_QAD", {})
    pack_files_meta = qad_meta.get("pack_files", {})

    pack_entries: list[tuple[Path, int, str]] = []
    if pack_files_meta:
        for fname, info in sorted(pack_files_meta.items()):
            p = Path(info["path"])
            if not p.is_file():
                p = sdir / "packs" / fname
            if p.is_file():
                pack_entries.append((p, int(info.get("seq_len", 2048)), str(info.get("bucket", ""))))
    else:
        for p in sorted((sdir / "packs").glob("P_QAD_*.safetensors")) + sorted(sdir.glob("P_QAD_*.safetensors")):
            stem = p.stem
            try:
                sl = int(stem.rsplit("_", 1)[1])
            except ValueError:
                sl = 2048
            pack_entries.append((p, sl, "long_8k_16k" if sl >= 8192 else "short_2k_4k"))

    if not pack_entries:
        raise FileNotFoundError(f"No P_QAD_*.safetensors packs found under {sdir}")

    # Audit rollout domain caps from manifest when available
    rollout_dom_counts = qad_meta.get("rollout_domain_tokens", {})
    capped_weights = enforce_rollout_domain_caps(rollout_dom_counts) if rollout_dom_counts else {}
    rollout_domains = list(capped_weights.keys()) or ["chat", "code", "math", "reasoning", "swe", "tool_agentic"]
    raw_domains = list(qad_meta.get("raw_complement_domain_tokens", {}).keys()) or [
        "pretraining", "code", "multilingual", "legal", "safety", "science", "long_context",
    ]

    rollout_short: list[Wave1Sample] = []
    rollout_long: list[Wave1Sample] = []
    raw_short: list[Wave1Sample] = []
    raw_long: list[Wave1Sample] = []

    pack_token_summary: dict[str, int] = {}
    for fpath, sl, bucket in pack_entries:
        ids = _load_input_ids_tensor(fpath)
        if max_windows_per_pack > 0 and ids.shape[0] > max_windows_per_pack:
            ids = ids[:max_windows_per_pack]
        eff_max = max_tokens_per_sample if max_tokens_per_sample > 0 else seq_len_max
        ids = _clamp_seq_and_vocab(ids, vocab_size=vocab_size, max_tokens=eff_max)
        pack_token_summary[fpath.name] = int(ids.numel())
        is_long = (sl >= max(8192, seq_len_min)) or ("long" in bucket)
        n_w = int(ids.shape[0])
        n_roll = max(1, int(round(0.55 * n_w))) if n_w > 1 else 1
        for i in range(n_w):
            is_onp = i < n_roll
            dom = rollout_domains[i % len(rollout_domains)] if is_onp else raw_domains[i % len(raw_domains)]
            sample = Wave1Sample(
                input_ids=ids[i : i + 1],
                domain=dom,
                is_on_policy=is_onp,
                is_long_context=is_long,
            )
            if is_onp and is_long:
                rollout_long.append(sample)
            elif is_onp and not is_long:
                rollout_short.append(sample)
            elif not is_onp and is_long:
                raw_long.append(sample)
            else:
                raw_short.append(sample)

    # Deterministically shuffle each pool so 2048/4096 short packs and 8192/16384 long packs
    # interleave evenly from Step 1 onward (identical order across all EP ranks).
    pool_rng = random.Random(int(pool_seed))
    for pool in (rollout_short, rollout_long, raw_short, raw_long):
        if len(pool) > 1:
            pool_rng.shuffle(pool)

    total_loaded_tokens = sum(pack_token_summary.values())
    return (
        rollout_short,
        rollout_long,
        raw_short,
        raw_long,
        {
            "manifest": manifest,
            "capped_rollout_weights": capped_weights,
            "pack_tokens": pack_token_summary,
            "total_qad_tokens": total_loaded_tokens,
        },
    )


def load_eval_panel_samples(
    eval_dir: str | Path,
    suite_name: Literal["equal11_2k", "equal11_8k", "ood15", "longctx_32k"],
    *,
    vocab_size: int,
    max_tokens_per_sample: int = 0,
    max_windows_per_domain: int = 0,
) -> dict[str, list[Wave1Sample]]:
    """Load sealed Step 1 evaluation panels (Equal-11, OOD-15, or 32K needles) from `.safetensors` or `.pt`."""
    edir = Path(eval_dir)
    if suite_name in ("equal11_2k", "equal11_8k"):
        man_path = edir / "equal11" / "equal11_manifest.json"
        if man_path.is_file():
            meta = json.loads(man_path.read_text(encoding="utf-8"))
            suite = meta.get("suites", {}).get(suite_name)
            if suite:
                comb_p = Path(suite["combined_path"])
                if not comb_p.is_file():
                    comb_p = edir / "equal11" / f"{suite_name}_all.safetensors"
                ids = _clamp_seq_and_vocab(_load_input_ids_tensor(comb_p), vocab_size, max_tokens_per_sample)
                doms = list(suite["window_domains"])
                by_dom: dict[str, list[Wave1Sample]] = {}
                for i, d in enumerate(doms[: ids.shape[0]]):
                    canon_d = "software_engineering" if d == "swe" else d
                    lst = by_dom.setdefault(canon_d, [])
                    if max_windows_per_domain <= 0 or len(lst) < max_windows_per_domain:
                        lst.append(
                            Wave1Sample(
                                input_ids=ids[i : i + 1],
                                domain=canon_d,
                                is_on_policy=False,
                                is_long_context=(suite_name == "equal11_8k"),
                            )
                        )
                return by_dom
        pt_fallback = edir / f"{suite_name}_windows.pt"
        if pt_fallback.is_file():
            wins = torch.load(pt_fallback, map_location="cpu", weights_only=False)
            by_dom = {}
            for w in wins:
                d = str(w["domain"])
                canon_d = "software_engineering" if d == "swe" else ("long_context" if d == "longctx" else ("pretraining" if d == "pretrain" else d))
                ids_1 = _clamp_seq_and_vocab(torch.as_tensor(w["input_ids"], dtype=torch.long).reshape(1, -1), vocab_size, max_tokens_per_sample)
                lst = by_dom.setdefault(canon_d, [])
                if max_windows_per_domain <= 0 or len(lst) < max_windows_per_domain:
                    lst.append(Wave1Sample(input_ids=ids_1, domain=canon_d, is_on_policy=False, is_long_context=(suite_name == "equal11_8k")))
            return by_dom

    if suite_name == "ood15":
        man_path = edir / "ood15" / "ood15_manifest.json"
        if man_path.is_file():
            meta = json.loads(man_path.read_text(encoding="utf-8"))
            comb_p = Path(meta.get("combined_path", ""))
            if not comb_p.is_file():
                comb_p = edir / "ood15" / "ood15_all.safetensors"
            ids = _clamp_seq_and_vocab(_load_input_ids_tensor(comb_p), vocab_size, max_tokens_per_sample)
            doms = list(meta["window_domains"])
            by_dom = {}
            for i, d in enumerate(doms[: ids.shape[0]]):
                lst = by_dom.setdefault(d, [])
                if max_windows_per_domain <= 0 or len(lst) < max_windows_per_domain:
                    lst.append(Wave1Sample(input_ids=ids[i : i + 1], domain=d, is_on_policy=False, is_long_context=False))
            return by_dom
        pt_fallback = edir / "ood15_2k_windows.pt"
        if pt_fallback.is_file():
            wins = torch.load(pt_fallback, map_location="cpu", weights_only=False)
            by_dom = {}
            for w in wins:
                d = str(w["domain"])
                ids_1 = _clamp_seq_and_vocab(torch.as_tensor(w["input_ids"], dtype=torch.long).reshape(1, -1), vocab_size, max_tokens_per_sample)
                lst = by_dom.setdefault(d, [])
                if max_windows_per_domain <= 0 or len(lst) < max_windows_per_domain:
                    lst.append(Wave1Sample(input_ids=ids_1, domain=d, is_on_policy=False, is_long_context=False))
            return by_dom

    if suite_name == "longctx_32k":
        st_path = edir / "longctx_32k" / "longctx_32k_needles.safetensors"
        if st_path.is_file():
            ids = _clamp_seq_and_vocab(_load_input_ids_tensor(st_path), vocab_size, max_tokens_per_sample)
            limit = max_windows_per_domain if max_windows_per_domain > 0 else int(ids.shape[0])
            return {
                "long_context": [
                    Wave1Sample(input_ids=ids[i : i + 1], domain="long_context", is_on_policy=False, is_long_context=True)
                    for i in range(min(limit, int(ids.shape[0])))
                ]
            }
        pt_fallback = edir / "longctx_32k_windows.pt"
        if pt_fallback.is_file():
            wins = torch.load(pt_fallback, map_location="cpu", weights_only=False)
            limit = max_windows_per_domain if max_windows_per_domain > 0 else len(wins)
            return {
                "long_context": [
                    Wave1Sample(
                        input_ids=_clamp_seq_and_vocab(torch.as_tensor(w["input_ids"], dtype=torch.long).reshape(1, -1), vocab_size, max_tokens_per_sample),
                        domain="long_context",
                        is_on_policy=False,
                        is_long_context=True,
                    )
                    for w in wins[:limit]
                ]
            }

    return {}


# ---------------------------------------------------------------------------
# Streaming JSONL & Distributed-Synced Wave-1 Trainer Wrapper
# ---------------------------------------------------------------------------

class _StreamingWave1Trainer(Wave1ContinuousQADTrainer):
    """Wraps `Wave1ContinuousQADTrainer` with distributed grad sync and live JSONL telemetry."""

    def __init__(
        self,
        student: DeepSeekV41TrellisV2Student,
        teacher_runner: OnlineTeacherRunner,
        cfg: Wave1Config,
        *,
        pg: dist.ProcessGroup | None,
        rank: int,
        metrics_jsonl: str | Path | None,
        resume_ckpt_path: Path | None,
        save_every_steps: int = 20,
    ) -> None:
        super().__init__(student, teacher_runner, cfg, pg=pg)
        self.pg = pg
        self.rank = rank
        self.metrics_jsonl = Path(metrics_jsonl) if metrics_jsonl else None
        self.resume_ckpt_path = resume_ckpt_path
        self.save_every_steps = max(1, int(save_every_steps))

    def _sync_and_clip_grads(self, trainable_params: list[torch.nn.Parameter]) -> float:
        del trainable_params
        if self.pg is not None and dist.is_initialized() and dist.get_world_size(self.pg) > 1:
            sync_replicated_gradients(self.student, self.pg)
        return float(
            clip_grad_norm_fp32_distributed_(
                self.student,
                self.cfg.max_grad_norm,
                pg=self.pg,
                sharding=self.student.cfg.sharding,
            ).item()
        )

    def train_step(
        self,
        microbatches: Sequence[Wave1Sample],
        *,
        measure_hmse_share: bool = False,
    ) -> tuple[Wave1StepReport, Any]:
        t0 = time.perf_counter()
        rep, hmse_rep = super().train_step(microbatches, measure_hmse_share=measure_hmse_share)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram_gib = (
            float(torch.cuda.max_memory_allocated(self.device)) / float(1 << 30)
            if self.device.type == "cuda" and torch.cuda.is_available()
            else 0.0
        )
        if self.rank == 0:
            append_metrics_jsonl(
                self.metrics_jsonl,
                {
                    "timestamp_utc": utc_now_iso(),
                    "stage": "wave1_continuous_qad",
                    "step": rep.step,
                    "loss": rep.total_loss,
                    "kld": rep.kl_loss,
                    "kl_loss": rep.kl_loss,
                    "tv_loss": rep.tv_loss,
                    "hmse_loss": rep.hmse_loss,
                    "indexer_loss": rep.indexer_loss,
                    "on_policy_kl": rep.on_policy_kl,
                    "raw_kl": rep.raw_kl,
                    "grad_norm": rep.grad_norm,
                    "grad_spike_skipped": rep.grad_spike_skipped,
                    "lr": rep.lr_dense,
                    "hmse_grad_share": rep.hmse_grad_share,
                    "step_ms": round(dt_ms, 2),
                    "peak_vram_gib": round(peak_vram_gib, 3),
                },
            )
            spike_suffix = " [SPIKE_SKIPPED]" if rep.grad_spike_skipped else ""
            print(
                f"[wave1-qad] step={rep.step}/{self.cfg.total_steps} "
                f"kl={rep.kl_loss:.5f} tv={rep.tv_loss:.5f} hmse={rep.hmse_loss:.5f} "
                f"gn={rep.grad_norm:.4f} lr={rep.lr_dense:.2e} "
                f"step_s={dt_ms / 1000.0:.1f} peak_vram_gib={peak_vram_gib:.2f}{spike_suffix}",
                flush=True,
            )
        if self.resume_ckpt_path is not None and (rep.step % self.save_every_steps == 0):
            self.student.save_trainable_checkpoint(
                self.resume_ckpt_path,
                optimizer=self.optimizer,
                extra={"opt_step": self.opt_step, "stage": "wave1_continuous_qad"},
            )
        return rep, hmse_rep


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Distributed 8x H100 Wave-1 continuous QAD trainer for TrellisMX v2 (procedural NPK 2.0)."
    )
    p.add_argument("--teacher-dir", required=True, help="Path to native DeepSeek-V4.1-Flash-1214 teacher checkpoint.")
    p.add_argument("--student-dir", required=True, help="Path to Step 3 TrellisMX v2 v3 student checkpoint directory.")
    p.add_argument(
        "--lock-file",
        default=str(npk2_spec.LOCK_FILE_PATH),
        help="Path to signed spec/npk2_lock.json (verified fail-closed before training).",
    )
    p.add_argument("--splits-dir", required=True, help="Path to Step 1 disjoint splits directory (P_QAD, P_VAL).")
    p.add_argument("--eval-dir", default="", help="Optional path to sealed Step 1 eval directory (Equal-11, OOD-15).")
    p.add_argument("--out-dir", required=True, help="Output directory for Wave-1 checkpoints and v3 manifest.")
    p.add_argument("--seq-len-min", type=int, default=8192, help="Long-context bucket minimum sequence length.")
    p.add_argument("--seq-len-max", type=int, default=16384, help="Maximum sequence length per sample.")
    p.add_argument("--total-steps", type=int, default=200, help="Total Wave-1 optimizer steps.")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation microbatches per optimizer step.")
    p.add_argument("--warmup-steps", type=int, default=10, help="Linear LR warmup steps.")
    p.add_argument("--lr-dense", type=float, default=3e-5, help="Learning rate for full-rank MXFP8 dense carriers.")
    p.add_argument("--lr-s0", type=float, default=1e-4, help="Learning rate for per-row s0 and s0_dense scales.")
    p.add_argument("--lr-sidecar", type=float, default=1e-4, help="Learning rate for Rank-64 BF16 MoE residual sidecar.")
    p.add_argument("--lr-norm", type=float, default=5e-5, help="Learning rate for norms, mHC, and attention sinks.")
    p.add_argument("--adam-beta2", type=float, default=0.95, help="AdamW beta2 moment decay factor (default: 0.95).")
    p.add_argument("--max-grad-norm", type=float, default=1.0, help="Global FP32 gradient norm clipping ceiling (default: 1.0).")
    p.add_argument(
        "--skip-grad-spike-norm",
        type=float,
        default=0.0,
        help="Skip optimizer.step() after half-warmup if pre-clip FP32 grad norm exceeds this threshold (0 disables).",
    )
    p.add_argument("--freeze-sidecar", action="store_true", help="Keep Rank-64 MoE residual sidecar frozen during Wave-1.")
    p.add_argument("--freeze-mhc", action="store_true", help="Keep mHC hyper-connection parameters frozen during Wave-1.")
    p.add_argument("--freeze-sink", action="store_true", help="Keep attention sink parameters frozen during Wave-1.")
    p.add_argument(
        "--freeze-kv-source-norms",
        action="store_true",
        help="Keep attn.kv_norm frozen on KV-source layers during Wave-1.",
    )
    p.add_argument("--freeze-final-norm", action="store_true", help="Keep final RMSNorm frozen during Wave-1.")
    p.add_argument(
        "--freeze-s0-dense",
        action="store_true",
        help="Keep per-row s0_dense scales on dense MXFP8 carriers frozen during Wave-1.",
    )
    p.add_argument(
        "--freeze-norms",
        action="store_true",
        help="Keep all Wave-1 RMSNorm weights (attn_norm, ffn_norm, kv_norm, final_norm) frozen.",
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
    p.add_argument("--kl-weight", type=float, default=1.0, help="Forward-KL objective weight.")
    p.add_argument("--tv-weight", type=float, default=0.1, help="SmoothNucleusTV objective weight.")
    p.add_argument("--hmse-weight", type=float, default=0.05, help="Representative-layer HMSE weight.")
    p.add_argument("--indexer-aux-weight", type=float, default=0.05, help="DSA IndexerAux objective weight.")
    p.add_argument(
        "--indexer-aux-mode",
        choices=["gated", "detached_unfrozen"],
        default="gated",
        help="DSA IndexerAux gradient policy in Wave-1.",
    )
    p.add_argument("--tile-block-n", type=int, default=512, help="Tiled Cut-KL token block size.")
    p.add_argument("--tile-block-v", type=int, default=4096, help="Tiled Cut-KL vocabulary block size.")
    p.add_argument("--canary-step", type=int, default=20, help="Step index for mandatory Wave-1 canary suite.")
    p.add_argument("--min-pval-z-score", type=float, default=2.0, help="Minimum paired SE z-score on P_VAL at canary.")
    p.add_argument("--max-hmse-grad-share", type=float, default=0.70, help="Maximum allowed HMSE gradient share.")
    p.add_argument(
        "--max-onpolicy-raw-divergence",
        type=float,
        default=0.10,
        help="Maximum allowed relative KL trajectory divergence between on-policy and raw Equal-11 streams.",
    )
    p.add_argument(
        "--no-step0-completion-sanity",
        action="store_true",
        help="Disable Step-0 teacher completion NLL-entropy gate (for synthetic token smoke tests).",
    )
    p.add_argument("--canary-out-json", default="", help="Output JSON path for Step-20 canary report.")
    p.add_argument("--metrics-jsonl", default="", help="Output JSONL path for live per-step training metrics.")
    p.add_argument(
        "--teacher-mode",
        choices=["resident", "shm_staging", "pinned_cpu_stream", "nvme_cache"],
        default="shm_staging",
        help="Online teacher execution and staging mode (`nvme_cache` runs two-phase precompute then frees teacher).",
    )
    p.add_argument(
        "--teacher-cache-dir",
        default="",
        help="NVMe directory for `--teacher-mode nvme_cache` target cache (defaults to `<out-dir>/teacher_cache`).",
    )
    p.add_argument(
        "--schedule-offset",
        type=int,
        default=0,
        help="Deterministic microbatch offset into the shuffled P_QAD stream for disjoint multi-stage slices.",
    )
    p.add_argument("--sharding", choices=["ep", "tp"], default="ep", help="Routed expert sharding mode across GPUs.")
    p.add_argument("--tp-size", type=int, default=2, help="Target TP degree for exported v3 safetensors.")
    p.add_argument("--smoke-layers", type=int, default=0, help="Limit model to first N layers (e.g. 2 for smoke tests).")
    p.add_argument(
        "--max-tokens-per-sample",
        type=int,
        default=0,
        help="Optional per-sample token cap (0 uses pack sequence length up to --seq-len-max).",
    )
    p.add_argument("--max-pval-windows", type=int, default=16, help="Maximum P_VAL windows evaluated at canary.")
    p.add_argument("--run-final-eval", action="store_true", help="Run read-only final Equal-11 / OOD-15 evaluation.")
    p.add_argument("--resume", action="store_true", help="Resume cleanly from existing Wave-1 checkpoint if present.")
    p.add_argument("--seed", type=int, default=20261223, help="Deterministic RNG seed.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    lock_body, lock_sha = verify_and_load_lock(args.lock_file)
    bit_mode: Literal["direct", "monokor"] = "monokor" if npk2_spec.normalize_bit_mode(lock_body["bit_mode"]) == npk2_spec.BIT_MODE_MONOKOR else "direct"

    use_dist, rank, world_size, _, device, pg = init_distributed_context()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "wave1_complete.json"
    resume_ckpt = out_dir / (f"wave1_resume_state_rank{rank}.pt" if world_size > 1 else "wave1_resume_state.pt")

    try:
        if args.resume and done_marker.is_file() and (out_dir / "student_trainable.pt").is_file():
            if rank == 0:
                print(f"[wave1-qad] Resume found completed Wave-1 artifact at {done_marker}; skipping.", flush=True)
            return 0

        torch.manual_seed(int(args.seed))
        cfg = build_ds41_v2_config_from_checkpoint(
            args.teacher_dir,
            smoke_layers=args.smoke_layers,
            bit_mode=bit_mode,
            sharding=args.sharding,
            max_seq_len=max(args.seq_len_max, 2048),
            world_size=world_size,
        )

        teacher_mode = args.teacher_mode
        if device.type == "cpu" and teacher_mode == "pinned_cpu_stream":
            teacher_mode = "resident"
        hmse_layers = select_hmse_layers(cfg, teacher_mode=teacher_mode)

        if rank == 0:
            ledger = build_h100_memory_ledger(cfg, num_gpus=max(1, world_size), seq_len=min(args.seq_len_max, 16384))
            print(
                f"[wave1-qad] lock={lock_sha[:12]} mode={bit_mode} layers={cfg.n_layers} "
                f"experts={cfg.n_routed_experts} sharding={cfg.sharding} world={world_size} "
                f"teacher_mode={teacher_mode} hmse_layers={hmse_layers} "
                f"schedule_offset={args.schedule_offset} "
                f"teacher_mxfp4={cfg.use_teacher_expert_mxfp4()} device={device} "
                f"student_hbm_est={ledger.to_summary_dict()['total_student_hbm_per_gpu_gib']:.2f}GiB",
                flush=True,
            )

        # Build schedules and evaluation windows BEFORE GPU allocation so nvme_cache can precompute cleanly.
        rollout_short, rollout_long, raw_short, raw_long, qad_info = load_qad_blend_pools(
            args.splits_dir,
            vocab_size=cfg.vocab_size,
            seq_len_min=args.seq_len_min,
            seq_len_max=args.seq_len_max,
            max_tokens_per_sample=args.max_tokens_per_sample,
            pool_seed=int(args.seed),
        )
        if rank == 0:
            print(
                f"[wave1-qad] Loaded P_QAD pools: total_tokens={qad_info['total_qad_tokens']:,} "
                f"windows=(roll_short={len(rollout_short)}, roll_long={len(rollout_long)}, "
                f"raw_short={len(raw_short)}, raw_long={len(raw_long)}) "
                f"packs={qad_info['pack_tokens']}",
                flush=True,
            )
        p_val_ids, _ = load_split_windows(
            args.splits_dir,
            "P_VAL",
            vocab_size=cfg.vocab_size,
            max_tokens_per_sample=args.max_tokens_per_sample,
            max_windows=max(2, args.max_pval_windows),
        )
        if p_val_ids.shape[0] < 2:
            raise RuntimeError(f"P_VAL requires >= 2 windows for paired SE canary, got {p_val_ids.shape[0]}")

        n_pv = int(p_val_ids.shape[0])
        p_val_windows = [
            Wave1Sample(
                input_ids=p_val_ids[i : i + 1],
                domain="p_val",
                is_on_policy=(i < max(1, n_pv // 2)),
                is_long_context=False,
            )
            for i in range(n_pv)
        ]

        eff_total_steps = max(1, int(args.total_steps))
        eff_grad_accum = max(1, int(args.grad_accum))
        eff_canary_step = min(int(args.canary_step), eff_total_steps)
        tile_n = min(int(args.tile_block_n), max(8, int(p_val_ids.shape[1])))
        tile_v = min(int(args.tile_block_v), cfg.vocab_size)

        schedule = build_wave1_microbatch_schedule(
            rollout_short,
            rollout_long,
            raw_short,
            raw_long,
            num_microbatches=max(eff_total_steps * eff_grad_accum, 4),
            long_token_fraction=0.25,
            rollout_fraction=0.55,
            # All EP ranks must process identical input_ids so MoE all_reduce sums matched activations.
            seed=int(args.seed),
            schedule_offset=int(args.schedule_offset),
        )

        eq11_panels: dict[str, list[Wave1Sample]] = {}
        ood15_panels: dict[str, list[Wave1Sample]] = {}
        if args.run_final_eval and args.eval_dir:
            eq11_panels = load_eval_panel_samples(
                args.eval_dir,
                "equal11_2k",
                vocab_size=cfg.vocab_size,
                max_tokens_per_sample=args.max_tokens_per_sample,
            )
            ood15_panels = load_eval_panel_samples(
                args.eval_dir,
                "ood15",
                vocab_size=cfg.vocab_size,
                max_tokens_per_sample=args.max_tokens_per_sample,
            )

        engram_provider = maybe_create_engram_provider(args.teacher_dir, cfg, ep_group=pg)
        runner: OnlineTeacherRunner | CachedTeacherRunner | None = None
        teacher: DeepSeekV41TrellisV2Student | None = None
        try:
            if teacher_mode == "nvme_cache":
                cache_dir = Path(args.teacher_cache_dir) if args.teacher_cache_dir else (out_dir / "teacher_cache")
                # Defer loading standalone lm_head_w (~1.32 GB) until AFTER Phase-1 teacher is freed!
                cached_runner = CachedTeacherRunner(
                    cache_dir,
                    lm_head_weight=None,
                    cfg=cfg,
                    hmse_layers=hmse_layers,
                    compute_device=device,
                    engram_provider=engram_provider,
                )
                precompute_items: list[tuple[torch.Tensor, str, bool, torch.Tensor | None]] = [
                    (s.input_ids, s.domain, s.is_on_policy, s.completion_mask) for s in schedule
                ]
                precompute_items.extend(
                    (w.input_ids, w.domain, w.is_on_policy, w.completion_mask) for w in p_val_windows
                )
                for panel in (eq11_panels, ood15_panels):
                    for dom_wins in panel.values():
                        precompute_items.extend(
                            (w.input_ids, w.domain, w.is_on_policy, w.completion_mask) for w in dom_wins
                        )

                missing_items = cached_runner.find_missing_items(precompute_items)
                if missing_items:
                    if rank == 0:
                        print(
                            f"[wave1-qad] Stage 1 nvme_cache: loading teacher on {device} to precompute "
                            f"{len(missing_items)} missing unique microbatches into {cache_dir}",
                            flush=True,
                        )
                    torch.manual_seed(int(args.seed))
                    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, pg=pg, device=device)
                    populate_teacher_from_ds41_checkpoint(teacher, args.teacher_dir)
                    pre_runner = OnlineTeacherRunner(
                        teacher,
                        mode="resident",
                        hmse_layers=hmse_layers,
                        compute_device=device,
                        engram_provider=engram_provider,
                    )
                    try:
                        stats = cached_runner.precompute_missing(
                            pre_runner,
                            precompute_items,
                            pg=pg,
                            rank=rank,
                            log_prefix="[wave1-qad:nvme-cache]",
                        )
                        if rank == 0:
                            print(f"[wave1-qad] Stage 1 nvme_cache complete: {stats}", flush=True)
                    finally:
                        pre_runner.engram_provider = None
                        pre_runner.close()
                    # Stage 2 boundary: completely release teacher HBM before loading lm_head_w and student.
                    del pre_runner, teacher
                    teacher = None
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                elif rank == 0:
                    print(
                        f"[wave1-qad] Stage 1 nvme_cache: 100% cache hit in {cache_dir} (0 teacher HBM allocated).",
                        flush=True,
                    )

                lm_head_w = load_lm_head_weight_from_ds41_checkpoint(args.teacher_dir, device)
                cached_runner.set_lm_head_weight(lm_head_w)
                del lm_head_w

                torch.manual_seed(int(args.seed))
                student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, pg=pg, device=device)
                load_info = load_student_from_v3_or_qad_dir(
                    student,
                    None,
                    args.student_dir,
                    tp_size=args.tp_size,
                    base_model_dir=args.teacher_dir,
                )
                runner = cached_runner
            else:
                teacher_init_dev = (
                    torch.device("cpu")
                    if (teacher_mode == "pinned_cpu_stream" and device.type == "cuda")
                    else device
                )
                torch.manual_seed(int(args.seed))
                teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, pg=pg, device=teacher_init_dev)
                populate_teacher_from_ds41_checkpoint(teacher, args.teacher_dir)

                runner = OnlineTeacherRunner(
                    teacher,
                    mode=teacher_mode,
                    hmse_layers=hmse_layers,
                    compute_device=device,
                    engram_provider=engram_provider,
                )

                torch.manual_seed(int(args.seed))
                student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, pg=pg, device=device)
                load_info = load_student_from_v3_or_qad_dir(student, teacher, args.student_dir, tp_size=args.tp_size)

            w1_cfg = Wave1Config(
                total_steps=eff_total_steps,
                grad_accum=eff_grad_accum,
                lr_dense=float(args.lr_dense),
                lr_s0=float(args.lr_s0),
                lr_sidecar=float(args.lr_sidecar),
                lr_norm=float(args.lr_norm),
                warmup_steps=min(int(args.warmup_steps), max(1, eff_total_steps // 2)),
                max_grad_norm=float(args.max_grad_norm),
                adam_beta2=float(args.adam_beta2),
                skip_grad_spike_norm=float(args.skip_grad_spike_norm),
                freeze_sidecar=bool(args.freeze_sidecar),
                freeze_mhc=bool(args.freeze_mhc),
                freeze_sink=bool(args.freeze_sink),
                freeze_kv_source_norms=bool(args.freeze_kv_source_norms),
                freeze_final_norm=bool(args.freeze_final_norm),
                freeze_s0_dense=bool(args.freeze_s0_dense),
                freeze_norms=bool(args.freeze_norms),
                norm_fp32_forward=bool(args.norm_fp32_forward),
                norm_freeze_small_thresh=float(args.norm_freeze_small_thresh),
                kl_weight=float(args.kl_weight),
                tv_weight=float(args.tv_weight),
                hmse_weight=float(args.hmse_weight),
                indexer_aux_weight=float(args.indexer_aux_weight),
                indexer_aux_mode=args.indexer_aux_mode,
                tile_block_n=tile_n,
                tile_block_v=tile_v,
                use_shm_staging=(teacher_mode == "shm_staging"),
                checkpoint_dir=str(out_dir / (f"canary_ckpts_rank{rank}" if world_size > 1 else "canary_ckpts")),
                canary=Wave1CanaryConfig(
                    canary_step=eff_canary_step,
                    min_pval_z_score=float(args.min_pval_z_score),
                    max_hmse_grad_share=float(args.max_hmse_grad_share),
                    max_onpolicy_raw_divergence=float(args.max_onpolicy_raw_divergence),
                    enforce_step0_completion_sanity=not args.no_step0_completion_sanity,
                ),
            )

            trainer = _StreamingWave1Trainer(
                student,
                runner,
                w1_cfg,
                pg=pg,
                rank=rank,
                metrics_jsonl=args.metrics_jsonl or (out_dir / "wave1_metrics.jsonl"),
                resume_ckpt_path=resume_ckpt,
                save_every_steps=max(1, eff_canary_step),
            )

            resumed_step = 0
            if args.resume and resume_ckpt.is_file():
                meta_res = student.load_trainable_checkpoint(resume_ckpt, optimizer=trainer.optimizer)
                resumed_step = int(meta_res.get("opt_step", 0))
                trainer.opt_step = resumed_step
                if rank == 0:
                    print(
                        f"[wave1-qad] Resumed from {resume_ckpt} at opt_step={resumed_step} "
                        f"(remaining={max(0, eff_total_steps - resumed_step)})",
                        flush=True,
                    )

            canary_rep = trainer.run_training(schedule, p_val_windows, start_step=resumed_step)

            final_eval_report: dict[str, Any] | None = None
            if eq11_panels:
                req_all = all(d in eq11_panels for d in EQUAL_11_DOMAINS)
                final_eval_report = evaluate_untouched_final_panels(
                    student,
                    runner,
                    eq11_panels,
                    ood15_panels or None,
                    require_all_equal11=req_all,
                )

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
                    "stage": "wave1_continuous_qad",
                    "opt_step": trainer.opt_step,
                    "lock_sha256": lock_sha,
                    "canary_all_passed": canary_rep.all_passed,
                },
                stage_name="wave1_continuous_qad",
                pg=pg,
                rank=rank,
            )

            if rank == 0:
                canary_payload = {
                    "schema_version": "trellismx.v2.wave1_canary.v1",
                    "timestamp_utc": utc_now_iso(),
                    "lock_sha256": lock_sha,
                    "bit_mode": bit_mode,
                    "engram_provider_active": engram_provider is not None,
                    "teacher_expert_mxfp4": cfg.use_teacher_expert_mxfp4(),
                    "student_load": load_info,
                    "steps_completed": trainer.opt_step,
                    "canary_report": asdict(canary_rep),
                    "final_eval": final_eval_report,
                    "manifest_sha256": manifest.get("manifest_sha256", ""),
                    "capped_rollout_weights": qad_info.get("capped_rollout_weights", {}),
                }
                if args.canary_out_json:
                    atomic_write_json(args.canary_out_json, canary_payload)
                atomic_write_json(done_marker, canary_payload)
                print(
                    f"[wave1-qad] DONE steps={trainer.opt_step} pval_kld={canary_rep.pval_base_mean:.5f}->"
                    f"{canary_rep.pval_canary_mean:.5f} z={canary_rep.pval_z_score:.2f} "
                    f"frozen_ok={canary_rep.frozen_codes_unchanged} all_passed={canary_rep.all_passed}",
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
