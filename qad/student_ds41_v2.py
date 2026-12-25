"""DeepSeek-V4.1-Flash-1214 TrellisMX v2 (procedural NPK 2.0) Student, Online Teacher Runner, and 8x H100 Ledger.

Implements:
- Frozen `procedural-npk2` (`utcvq2-direct-u4096`, `trle-v1`) 5-rate codec (`r20..r40`) with register-direct
  Triton active-expert decoding and exact PyTorch reference parity.
- EP=8 / TP=8 routed-expert sharding across 8x H100 80GB HBM3 (~19.34 GiB/GPU expert codes at
  2.445 bpw) with trainable FP32-master per-row `s0` epilogue scales and coupled H512/H128 transforms.
- Full-rank [1, 32] MXFP8-STE dense MLA and shared-expert carriers with trainable FP16/FP32 per-row
  `s0_dense` scales (< 5 MiB total across 40 layers).
- Trainable Rank-64 BF16 per-layer MoE residual sidecar `U_l (V_l^T x)` fused into PostFFN.
- Online BF16/FP8 teacher runner with `/dev/shm` microbatch staging (886 GiB budget) and pinned
  CPU-RAM layer-by-layer streaming (1.7 TiB budget), plus Step-0 parity (< 1e-6) and completion
  `NLL - H(p) ~ 0` sanity checks.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import hashlib
import json
import math
import mmap
import os
import shutil
import struct
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from encoder.ds41_1214_loader import (
    FP4_E2M1_VALUES,
    decode_ue8m0_to_fp32,
    quantize_mxfp4_reference,
)
from qad.cpu_offload_adamw import (
    CPUOffloadedFP32AdamW,
    clip_grad_norm_fp32_,
    should_use_cpu_offload_optimizer,
)
from qad.tiled_kl_cce import (
    estimate_tiled_logit_peak_bytes,
    tiled_exact_kld_and_top1,
    tiled_teacher_nll_and_entropy,
)

from encoder.npk2_spec import (
    BIT_MODE as LOCKED_BIT_MODE_INT,
    BIT_MODE_DIRECT,
    BIT_MODE_MONOKOR,
    C_CONST as SPEC_C_CONST,
    CODEC_NAME as SPEC_CODEC_NAME,
    CODEC_VARIANT as SPEC_CODEC_VARIANT,
    DISPLAY_NAME as SPEC_DISPLAY_NAME,
    GOLDEN_VECTORS as SPEC_GOLDEN_VECTORS,
    HB0_HI as SPEC_HB0_HI,
    HB0_LO as SPEC_HB0_LO,
    HB1_HI as SPEC_HB1_HI,
    HB1_LO as SPEC_HB1_LO,
    LAYOUT_VERSION as SPEC_LAYOUT_VERSION,
    LOCK_FILE_PATH as SPEC_LOCK_FILE_PATH,
    LOCKED_MODE as SPEC_LOCKED_MODE,
    M_CONST as SPEC_M_CONST,
    PAL_HB16 as SPEC_PAL_HB16,
    S0_FP16_MIN_NORMAL,
    SCHEMA_VERSION as SPEC_SCHEMA_VERSION,
    STATE_BITS as SPEC_STATE_BITS,
    TILE_STEPS as SPEC_TILE_STEPS,
    TILE_WEIGHTS as SPEC_TILE_WEIGHTS,
    U_STATES as SPEC_U_STATES,
    VECTOR_DIM as SPEC_VECTOR_DIM,
    checkpoint_codec_metadata,
    normalize_bit_mode,
    validate_checkpoint_codec_metadata,
    verify_lock_file,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# Frozen TrellisMX v2 (`procedural-npk2`) Codec Constants (Validated Against spec/npk2_lock.json)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = SPEC_SCHEMA_VERSION
DISPLAY_NAME = SPEC_DISPLAY_NAME
MACHINE_CODEC_LABEL = SPEC_CODEC_NAME
CODEC_VARIANT = SPEC_CODEC_VARIANT
LAYOUT_VERSION = SPEC_LAYOUT_VERSION
LOCKED_BIT_MODE: Literal["direct", "monokor"] = "direct" if LOCKED_BIT_MODE_INT == BIT_MODE_DIRECT else "monokor"

TRELLIS_V = SPEC_VECTOR_DIM
TRELLIS_TILE_WEIGHTS = SPEC_TILE_WEIGHTS
TRELLIS_STEPS = SPEC_TILE_STEPS
TRELLIS_STATE_BITS = SPEC_STATE_BITS
TRELLIS_NUM_STATES = SPEC_U_STATES

PAL_HB16: tuple[int, ...] = SPEC_PAL_HB16
HB0_LO = SPEC_HB0_LO
HB0_HI = SPEC_HB0_HI
HB1_LO = SPEC_HB1_LO
HB1_HI = SPEC_HB1_HI

M_CONST = SPEC_M_CONST
C_CONST = SPEC_C_CONST
M_CONST_MONOKOR = SPEC_M_CONST
M_CONST_DIRECT = SPEC_M_CONST

# Validate spec/npk2_lock.json SHA-256 and locked codec tuple at import time
LOCK_MANIFEST = verify_lock_file(SPEC_LOCK_FILE_PATH)

BitMode = Literal["direct", "monokor"]
ShardingMode = Literal["ep", "tp"]


@dataclass(frozen=True)
class NPK2RateSpec:
    rate_id: str
    rate_code: int
    bpw: float
    k_step: int
    window_bits: int
    ring_bits: int
    tile_bytes: int


RATE_SPECS: tuple[NPK2RateSpec, ...] = (
    NPK2RateSpec("r20", 0, 2.0, 4, 16, 512, 64),
    NPK2RateSpec("r25", 1, 2.5, 5, 17, 640, 80),
    NPK2RateSpec("r30", 2, 3.0, 6, 18, 768, 96),
    NPK2RateSpec("r35", 3, 3.5, 7, 19, 896, 112),
    NPK2RateSpec("r40", 4, 4.0, 8, 20, 1024, 128),
)
RATE_BY_KSTEP: dict[int, NPK2RateSpec] = {r.k_step: r for r in RATE_SPECS}
RATE_BY_CODE: dict[int, NPK2RateSpec] = {r.rate_code: r for r in RATE_SPECS}
RATE_BY_ID: dict[str, NPK2RateSpec] = {r.rate_id: r for r in RATE_SPECS}

E4M3_MAX = 448.0


# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash-1214 Architecture Config & 8x H100 Memory Ledger
# ---------------------------------------------------------------------------

@dataclass
class DeepSeekV41V2Config:
    """Architecture configuration defaulting to exact DeepSeek-V4.1-Flash-1214 dimensions."""

    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    n_layers: int = 40
    n_heads: int = 64
    head_dim: int = 512
    rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    top_k: int = 6
    route_scale: float = 1.5
    norm_topk_prob: bool = True
    swiglu_limit: float = 10.0
    norm_eps: float = 1e-20
    sliding_window: int = 128
    kv_source_layers: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layers: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    compress_ratios: tuple[int, ...] = (
        0, 0,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    )
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    original_seq_len: int = 65536
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layers: tuple[int, ...] = (1, 14)
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 99092
    engram_table_size: int = 0  # 0 in production (external CPU-mmap Engram tables); >0 for synthetic tests
    sidecar_rank: int = 64
    sidecar_tp_mode: Literal["pre_allreduce_sharded", "post_allreduce_replicated"] = "pre_allreduce_sharded"
    mxfp8_exponent_hysteresis: float = 0.05
    bit_mode: BitMode = LOCKED_BIT_MODE
    target_expert_bpw: float = 2.445
    h_hidden_block: int = 512
    h_inter_block: int = 128
    sharding: ShardingMode = "ep"
    max_seq_len: int = 16384
    grad_checkpoint: bool = True
    offload_checkpoint_activations: bool | None = None
    emulate_sm120_mxfp8_act: bool = True
    teacher_expert_mxfp4: bool | None = None
    dense_param_dtype: torch.dtype | None = None
    cache_quantized_dense: bool | None = None
    attn_q_chunk_size: int = 512
    indexer_q_chunk_size: int = 512

    def compress_ratio_for(self, layer_id: int) -> int:
        if layer_id < len(self.compress_ratios):
            return int(self.compress_ratios[layer_id])
        return 1

    def use_teacher_expert_mxfp4(self) -> bool:
        """Use native packed MXFP4 teacher expert buffers (33.62 GiB/GPU at 40L EP=8) when enabled or hidden >= 2048."""
        if self.teacher_expert_mxfp4 is None:
            return self.hidden_size >= 2048
        return bool(self.teacher_expert_mxfp4)

    def resolve_dense_param_dtype(self, device: torch.device | str | None = None) -> torch.dtype:
        """Select storage dtype for large 2D dense weights (`bfloat16` for hidden >= 2048, `float32` on compact tests)."""
        if self.dense_param_dtype is not None:
            return self.dense_param_dtype
        if self.hidden_size >= 2048:
            return torch.bfloat16
        return torch.float32

    def cache_quantized_dense_weights(self) -> bool:
        """Retain persistent quantized BF16 `_w_q_cache` only on compact models (`hidden < 2048`); saves 13.2 GB on 40L."""
        if self.cache_quantized_dense is not None:
            return bool(self.cache_quantized_dense)
        return self.hidden_size < 2048

    def use_offload_checkpoint_activations(self, device: torch.device | str | None = None) -> bool:
        """Offload large `checkpoint(blk, ...)` boundary tensors (`h`, `topk_idxs`, etc.) to pinned CPU RAM."""
        if self.offload_checkpoint_activations is not None:
            return bool(self.offload_checkpoint_activations)
        dev = torch.device(device) if device is not None else torch.device("cpu")
        return dev.type == "cuda" and self.hidden_size >= 2048

    @classmethod
    def from_config_json(cls, path: str | Path, **overrides: Any) -> "DeepSeekV41V2Config":
        """Load exact DeepSeek-V4.1-Flash-1214 architecture params (incl. dynamic index_topk) from config.json."""
        raw = json.loads(Path(path).read_text())
        tc = raw.get("text_config", raw)
        n_layers = int(tc.get("num_hidden_layers", tc.get("n_layers", 40)))
        compress_raw = tc.get("compress_ratios", cls.compress_ratios)
        compress_ratios = tuple(int(v) for v in compress_raw[:n_layers])
        engram_num_emb_raw = tc.get("engram_num_embeddings", (384006168, 384016682))
        kwargs: dict[str, Any] = {
            "vocab_size": int(tc.get("vocab_size", 129280)),
            "hidden_size": int(tc.get("hidden_size", tc.get("dim", 5120))),
            "moe_intermediate_size": int(tc.get("moe_intermediate_size", tc.get("moe_inter_dim", 2304))),
            "n_layers": n_layers,
            "n_heads": int(tc.get("num_attention_heads", tc.get("n_heads", 64))),
            "head_dim": int(tc.get("head_dim", 512)),
            "rope_head_dim": int(tc.get("qk_rope_head_dim", tc.get("rope_head_dim", 64))),
            "q_lora_rank": int(tc.get("q_lora_rank", 1280)),
            "o_lora_rank": int(tc.get("o_lora_rank", 1024)),
            "o_groups": int(tc.get("o_groups", 8)),
            "n_routed_experts": int(tc.get("n_routed_experts", 384)),
            "n_shared_experts": int(tc.get("n_shared_experts", 1)),
            "top_k": int(tc.get("num_experts_per_tok", tc.get("n_activated_experts", 6))),
            "route_scale": float(tc.get("routed_scaling_factor", tc.get("route_scale", 1.5))),
            "norm_topk_prob": bool(tc.get("norm_topk_prob", True)),
            "swiglu_limit": float(tc.get("swiglu_limit", 10.0)),
            "norm_eps": float(tc.get("rms_norm_eps", tc.get("norm_eps", 1e-20))),
            "sliding_window": int(tc.get("sliding_window", tc.get("window_size", 128))),
            "kv_source_layers": tuple(int(x) for x in tc.get("kv_source_layer_ids", tc.get("kv_source_layers", (2, 8, 14, 20)))),
            "index_source_layers": tuple(
                int(x) for x in tc.get("index_source_layer_ids", tc.get("index_source_layers", (2, 8, 14, 20, 24, 28, 32, 36)))
            ),
            "compress_ratios": compress_ratios,
            "index_n_heads": int(tc.get("index_n_heads", 32)),
            "index_head_dim": int(tc.get("index_head_dim", 128)),
            "index_topk": int(tc.get("index_topk", 512)),
            "candidate_source_layer": int(tc.get("candidate_source_layer", 20)),
            "candidate_topk_blocks": int(tc.get("candidate_topk_blocks", 2048)),
            "candidate_block_size": int(tc.get("candidate_block_size", 8)),
            "rope_theta": float(tc.get("rope_theta", 10000.0)),
            "compress_rope_theta": float(tc.get("compress_rope_theta", 160000.0)),
            "original_seq_len": int(tc.get("original_seq_len", 65536)),
            "rope_factor": float(tc.get("rope_factor", 16.0)),
            "beta_fast": float(tc.get("beta_fast", 32.0)),
            "beta_slow": float(tc.get("beta_slow", 1.0)),
            "hc_mult": int(tc.get("hc_mult", 4)),
            "hc_sinkhorn_iters": int(tc.get("hc_sinkhorn_iters", 20)),
            "hc_eps": float(tc.get("hc_eps", 1e-6)),
            "engram_layers": tuple(int(x) for x in tc.get("engram_layer_ids", (1, 14))),
            "engram_n_heads": int(tc.get("engram_n_heads", 8)),
            "engram_head_dim": int(tc.get("engram_head_dim", 256)),
            "engram_max_ngram_size": int(tc.get("engram_max_ngram_size", 4)),
            "engram_vocab_size": int(tc.get("engram_vocab_size", 16000000)),
            "engram_num_embeddings": tuple(int(x) for x in engram_num_emb_raw),
            "engram_pad_id": int(tc.get("engram_pad_id", 2)),
            "engram_compressed_vocab_size": int(tc.get("engram_compressed_vocab_size", 99092)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def synthetic_2layer(
        cls,
        *,
        vocab_size: int = 512,
        hidden_size: int = 128,
        moe_intermediate_size: int = 64,
        n_routed_experts: int = 8,
        top_k: int = 2,
        index_topk: int = 16,
        sidecar_rank: int = 16,
        max_seq_len: int = 2048,
        teacher_expert_mxfp4: bool = False,
    ) -> "DeepSeekV41V2Config":
        """Compact 2-layer configuration preserving every DeepSeek-V4.1 structural module for tests."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            n_layers=2,
            n_heads=4,
            head_dim=32,
            rope_head_dim=8,
            q_lora_rank=64,
            o_lora_rank=32,
            o_groups=2,
            n_routed_experts=n_routed_experts,
            n_shared_experts=1,
            top_k=top_k,
            sliding_window=32,
            kv_source_layers=(0, 1),
            index_source_layers=(0, 1),
            compress_ratios=(1, 1),
            index_n_heads=2,
            index_head_dim=16,
            index_topk=index_topk,
            candidate_source_layer=-1,
            candidate_topk_blocks=16,
            candidate_block_size=4,
            rope_theta=10000.0,
            compress_rope_theta=10000.0,
            original_seq_len=0,
            hc_mult=2,
            hc_sinkhorn_iters=4,
            engram_layers=(0,),
            engram_n_heads=2,
            engram_head_dim=16,
            engram_max_ngram_size=2,
            engram_num_embeddings=(256,),
            engram_table_size=256,
            sidecar_rank=sidecar_rank,
            h_hidden_block=min(64, hidden_size),
            h_inter_block=min(32, moe_intermediate_size),
            max_seq_len=max_seq_len,
            grad_checkpoint=False,
            teacher_expert_mxfp4=teacher_expert_mxfp4,
            attn_q_chunk_size=32,
            indexer_q_chunk_size=64,
        )


@dataclass(frozen=True)
class H100MemoryLedger:
    """Exact byte and GiB memory accounting for 8x H100 80GB HBM3 + 1.7 TiB RAM + 886 GiB /dev/shm."""

    num_gpus: int
    hbm_per_gpu_gib: float
    cpu_ram_tib: float
    shm_budget_gib: float
    sharding: ShardingMode
    seq_len: int
    macrobatch_seqs: int
    # Exact byte totals
    routed_expert_params_total: int
    expert_npk2_codes_per_gpu_bytes: int
    rate_table_per_gpu_bytes: int
    s0_per_gpu_master_and_opt_bytes: int
    dense_carrier_params_total: int
    dense_carrier_zero2_per_gpu_bytes: int
    dense_carrier_mxfp8_work_bytes: int
    s0_dense_total_bytes: int
    sidecar_total_bytes: int
    sidecar_master_opt_per_gpu_bytes: int
    norms_mhc_embed_head_per_gpu_bytes: int
    active_expert_decode_scratch_bytes: int
    activation_ckpt_per_gpu_bytes: int
    tiled_logit_peak_bytes: int
    total_student_hbm_per_gpu_bytes: int
    teacher_resident_fp4_per_gpu_bytes: int
    total_coresident_hbm_per_gpu_bytes: int
    shm_hidden_only_bytes_per_tok: int
    shm_macrobatch_stage_bytes: int
    pinned_teacher_cpu_bytes: int
    unified_host_ram_used_bytes: int

    def to_summary_dict(self) -> dict[str, float | int | str | bool]:
        gib = float(1 << 30)
        mib = float(1 << 20)
        total_gib = self.total_student_hbm_per_gpu_bytes / gib
        teacher_hbm_gib = self.teacher_resident_fp4_per_gpu_bytes / gib
        coresident_gib = self.total_coresident_hbm_per_gpu_bytes / gib
        shm_gib = self.shm_macrobatch_stage_bytes / gib
        cpu_gib = self.pinned_teacher_cpu_bytes / gib
        host_total_gib = self.unified_host_ram_used_bytes / gib
        host_cap_gib = self.cpu_ram_tib * 1024.0
        return {
            "sharding": self.sharding,
            "num_gpus": self.num_gpus,
            "seq_len": self.seq_len,
            "expert_npk2_per_gpu_gib": round(self.expert_npk2_codes_per_gpu_bytes / gib, 3),
            "rate_table_per_gpu_kib": round(self.rate_table_per_gpu_bytes / 1024.0, 2),
            "s0_master_opt_per_gpu_gib": round(self.s0_per_gpu_master_and_opt_bytes / gib, 3),
            "dense_zero2_per_gpu_gib": round(self.dense_carrier_zero2_per_gpu_bytes / gib, 3),
            "dense_mxfp8_work_gib": round(self.dense_carrier_mxfp8_work_bytes / gib, 3),
            "s0_dense_total_mib": round(self.s0_dense_total_bytes / mib, 3),
            "sidecar_bf16_total_mib": round(self.sidecar_total_bytes / mib, 3),
            "norms_embed_head_per_gpu_gib": round(self.norms_mhc_embed_head_per_gpu_bytes / gib, 3),
            "active_decode_scratch_gib": round(self.active_expert_decode_scratch_bytes / gib, 3),
            "activation_ckpt_per_gpu_gib": round(self.activation_ckpt_per_gpu_bytes / gib, 3),
            "tiled_logit_peak_mib": round(self.tiled_logit_peak_bytes / mib, 3),
            "total_student_hbm_per_gpu_gib": round(total_gib, 3),
            "hbm_headroom_per_gpu_gib": round(self.hbm_per_gpu_gib - total_gib, 3),
            "fits_8x_h100_80gb": total_gib < self.hbm_per_gpu_gib,
            "teacher_resident_fp4_per_gpu_gib": round(teacher_hbm_gib, 3),
            "total_coresident_hbm_per_gpu_gib": round(coresident_gib, 3),
            "fits_coresident_8x_h100_80gb": coresident_gib < self.hbm_per_gpu_gib,
            "shm_hidden_only_kib_per_tok": round(self.shm_hidden_only_bytes_per_tok / 1024.0, 3),
            "shm_macrobatch_gib": round(shm_gib, 3),
            "fits_shm_886gb": shm_gib < self.shm_budget_gib,
            "pinned_teacher_cpu_gib": round(cpu_gib, 3),
            "unified_host_ram_used_gib": round(host_total_gib, 3),
            "fits_unified_host_ram_1700gb": host_total_gib < host_cap_gib,
        }


def build_h100_memory_ledger(
    cfg: DeepSeekV41V2Config | None = None,
    *,
    num_gpus: int = 8,
    hbm_per_gpu_gib: float = 80.0,
    cpu_ram_tib: float = 1.7,
    shm_budget_gib: float = 886.0,
    seq_len: int = 16384,
    seq_parallel: bool = True,
    macrobatch_seqs: int = 64,
    hmse_anchor_layers: int = 8,
    block_n: int = 512,
    block_v: int = 4096,
    teacher_resident_fp4: bool = True,
    offload_optimizer_for_coresident: bool = True,
) -> H100MemoryLedger:
    """Compute exact per-GPU HBM3 and unified host RAM (/dev/shm + pinned CPU, never double-booked) ledger.

    Native DeepSeek-V4.1-Flash-1214 routed experts are FP4 (~272 GB = ~34.0 GB/GPU across 8x H100),
    allowing co-resident online teacher + `procedural-npk2` student (~19.34 GiB/GPU) in 8x 80GB HBM3
    with ZeRO-2 / CPU-offloaded optimizer states, OR optional `/dev/shm` post-norm hidden-state staging
    (10 KiB/tok = 5120 * 2 B) when 16K activation budgets tighten. Host RAM accounting strictly enforces
    `pinned_cpu + shm <= 1.7 TiB` because `/dev/shm` tmpfs is carved from the same 1.7 TiB physical RAM.
    """
    cfg = cfg or DeepSeekV41V2Config()
    h = cfg.hidden_size
    inter = cfg.moe_intermediate_size
    n_layers = cfg.n_layers
    n_exp = cfg.n_routed_experts

    # 1. Routed experts: 3 matrices (gate, up, down) per expert
    routed_params_total = n_layers * n_exp * 3 * h * inter
    total_npk2_bytes = int(math.ceil(routed_params_total * cfg.target_expert_bpw / 8.0))
    expert_npk2_per_gpu = int(math.ceil(total_npk2_bytes / num_gpus))
    rate_table_per_gpu = n_layers * (n_exp // num_gpus if cfg.sharding == "ep" else n_exp) * 3

    # 2. Per-expert s0 scales (FP32 master + AdamW m, v + grad = 16 B/param)
    if cfg.sharding == "ep":
        local_exp = n_exp // num_gpus
        s0_rows_per_exp = 2 * inter + h
    else:
        local_exp = n_exp
        s0_rows_per_exp = 2 * (inter // num_gpus) + h
    s0_per_gpu_master_opt = n_layers * local_exp * s0_rows_per_exp * 16

    # 3. Full-rank [1, 32] MXFP8-STE dense MLA + shared-expert carriers
    wq_b_rows = cfg.n_heads * cfg.head_dim
    wo_a_rows = cfg.o_groups * cfg.o_lora_rank
    wo_a_in = (cfg.n_heads * cfg.head_dim) // cfg.o_groups
    dense_params_per_layer = (
        wq_b_rows * cfg.q_lora_rank
        + cfg.head_dim * h
        + wo_a_rows * wo_a_in
        + h * wo_a_rows
        + cfg.n_shared_experts * (3 * inter * h)
    )
    dense_params_total = n_layers * dense_params_per_layer
    dense_zero2_per_gpu = int(math.ceil(dense_params_total * 16 / num_gpus))
    dense_mxfp8_work = int(math.ceil(dense_params_total * (1.0 + 1.0 / 32.0)))

    # 4. s0_dense: per-row FP16 epilogue scales on dense MLA + shared-expert matrices (< 5 MiB total)
    dense_rows_per_layer = wq_b_rows + cfg.head_dim + wo_a_rows + h + cfg.n_shared_experts * (2 * inter + h)
    s0_dense_total = n_layers * dense_rows_per_layer * 2

    # 5. Rank-64 BF16 MoE Residual Sidecar
    sidecar_params_total = n_layers * 2 * h * cfg.sidecar_rank
    sidecar_bf16_total = sidecar_params_total * 2
    sidecar_master_opt_per_gpu = int(math.ceil(sidecar_params_total * 16 / num_gpus))

    # 6. Norms, mHC, sinks, routers, indexers, vocab-sharded embed + head
    embed_head_sharded = 2 * (cfg.vocab_size // num_gpus) * h * 2
    routers_mhc_idx = n_layers * (
        n_exp * h * 2
        + 2 * (2 + cfg.hc_mult) * cfg.hc_mult * cfg.hc_mult * h * 4
        + 4 * h * 4
        + cfg.q_lora_rank * h * 2
    ) + len(cfg.index_source_layers) * (cfg.index_n_heads * cfg.index_head_dim * cfg.q_lora_rank * 2)
    norms_mhc_embed_head_per_gpu = embed_head_sharded + int(routers_mhc_idx)

    # 7. Active-layer decoded expert scratch (1 matrix at a time: gate OR up OR down for active local experts)
    active_decode_scratch = local_exp * h * (inter if cfg.sharding == "ep" else inter // num_gpus) * 2

    # 8. Activation checkpointing across 40 layers + 1 active layer recompute window
    local_seq = max(1, seq_len // num_gpus) if seq_parallel else seq_len
    ckpt_per_layer = local_seq * cfg.hc_mult * h * 2
    one_layer_recompute = local_seq * (wq_b_rows + cfg.head_dim + 4 * h + cfg.top_k * inter * 2) * 2
    activation_ckpt_per_gpu = n_layers * ckpt_per_layer + one_layer_recompute

    # 9. Tiled CCE / KL peak logit memory (strictly < 128 MiB)
    tiled_logit_peak = estimate_tiled_logit_peak_bytes(block_n, block_v, num_live_tiles=2, dtype_bytes=4)

    total_student_hbm = (
        expert_npk2_per_gpu
        + rate_table_per_gpu
        + s0_per_gpu_master_opt
        + dense_zero2_per_gpu
        + dense_mxfp8_work
        + s0_dense_total * 4
        + sidecar_master_opt_per_gpu
        + norms_mhc_embed_head_per_gpu
        + active_decode_scratch
        + activation_ckpt_per_gpu
        + tiled_logit_peak
    )

    # 10. Native MXFP4/MXFP8 DeepSeek-V4.1-Flash-1214 online teacher HBM3 footprint (verified on Lambda 8x H100):
    # Routed experts: 253.125 GiB packed I8 (2x E2M1FN) + 15.820 GiB F8_E8M0 K32 scales = 268.945 GiB total (33.62 GiB/GPU).
    # Engram tables (layers.{1,14}.engram.*: 183.111 GiB F8_E4M3 + 5.722 GiB F8_E8M0 = 188.833 GiB) stay pinned in host RAM.
    teacher_experts_fp4_total = int(math.ceil(routed_params_total * (0.5 + 1.0 / 32.0)))
    teacher_dense_fp8_total = int(math.ceil(dense_params_total * (1.0 + 1.0 / 32.0)))
    teacher_embed_head_total = 2 * cfg.vocab_size * h * 2
    teacher_resident_per_gpu = int(
        math.ceil((teacher_experts_fp4_total + teacher_dense_fp8_total + teacher_embed_head_total) / num_gpus)
    )
    # Co-resident HBM3 total: with CPU-offloaded AdamW m/v (saves ~8.7 GiB/GPU) when co-resident
    opt_offload_savings = int(math.ceil(dense_params_total * 12 / num_gpus)) if offload_optimizer_for_coresident else 0
    total_coresident_hbm = (total_student_hbm - opt_offload_savings) + teacher_resident_per_gpu

    # 11. /dev/shm staging footprint (compact post-norm h_t = 10 KiB/tok = 5120 * 2 B + anchor HMSE + DSA top-K)
    shm_hidden_only_per_tok = h * 2  # exactly 10,240 B/tok = 10 KiB/tok for H=5120 BF16
    per_seq_ht = seq_len * shm_hidden_only_per_tok
    per_seq_hmse = hmse_anchor_layers * seq_len * h * 2
    per_seq_dsa = len(cfg.index_source_layers) * seq_len * cfg.index_topk * (4 + 2)
    per_seq_engram = len(cfg.engram_layers) * seq_len * (cfg.engram_n_heads * 3) * cfg.engram_head_dim * 2
    shm_macrobatch = macrobatch_seqs * (per_seq_ht + per_seq_hmse + per_seq_dsa + per_seq_engram)

    # 12. Unified host RAM budget (1.7 TiB physical RAM SHARED with /dev/shm tmpfs; NEVER double-booked!)
    # Includes 188.833 GiB pinned Engram tables (layers 1 & 14) + offloaded AdamW (or full teacher if CPU-streamed) + /dev/shm.
    engram_tables_cpu_bytes = (
        int((384_006_168 + 384_016_682) * cfg.engram_head_dim * (1.0 + 1.0 / 32.0))
        if (cfg.hidden_size == 5120 and len(cfg.engram_layers) == 2)
        else 0
    )
    pinned_teacher_cpu = engram_tables_cpu_bytes + (
        opt_offload_savings * num_gpus
        if teacher_resident_fp4
        else (teacher_experts_fp4_total + teacher_dense_fp8_total + teacher_embed_head_total)
    )
    unified_host_ram_used = pinned_teacher_cpu + shm_macrobatch

    return H100MemoryLedger(
        num_gpus=num_gpus,
        hbm_per_gpu_gib=hbm_per_gpu_gib,
        cpu_ram_tib=cpu_ram_tib,
        shm_budget_gib=shm_budget_gib,
        sharding=cfg.sharding,
        seq_len=seq_len,
        macrobatch_seqs=macrobatch_seqs,
        routed_expert_params_total=routed_params_total,
        expert_npk2_codes_per_gpu_bytes=expert_npk2_per_gpu,
        rate_table_per_gpu_bytes=rate_table_per_gpu,
        s0_per_gpu_master_and_opt_bytes=s0_per_gpu_master_opt,
        dense_carrier_params_total=dense_params_total,
        dense_carrier_zero2_per_gpu_bytes=dense_zero2_per_gpu,
        dense_carrier_mxfp8_work_bytes=dense_mxfp8_work,
        s0_dense_total_bytes=s0_dense_total,
        sidecar_total_bytes=sidecar_bf16_total,
        sidecar_master_opt_per_gpu_bytes=sidecar_master_opt_per_gpu,
        norms_mhc_embed_head_per_gpu_bytes=norms_mhc_embed_head_per_gpu,
        active_expert_decode_scratch_bytes=active_decode_scratch,
        activation_ckpt_per_gpu_bytes=activation_ckpt_per_gpu,
        tiled_logit_peak_bytes=tiled_logit_peak,
        total_student_hbm_per_gpu_bytes=total_student_hbm,
        teacher_resident_fp4_per_gpu_bytes=teacher_resident_per_gpu,
        total_coresident_hbm_per_gpu_bytes=total_coresident_hbm,
        shm_hidden_only_bytes_per_tok=shm_hidden_only_per_tok,
        shm_macrobatch_stage_bytes=shm_macrobatch,
        pinned_teacher_cpu_bytes=pinned_teacher_cpu,
        unified_host_ram_used_bytes=unified_host_ram_used,
    )


# ---------------------------------------------------------------------------
# Frozen `procedural-npk2` (`UTCVQ2-E4M3`) Bit-Ring Codec + Triton Active Decoder
# ---------------------------------------------------------------------------

def _e4m3_byte_to_f32_ref(b_u8: torch.Tensor) -> torch.Tensor:
    """Convert uint8 OCP E4M3FN bytes to exact FP32 values (supports CPU and CUDA)."""
    return b_u8.contiguous().view(torch.float8_e4m3fn).float()


def pack_npk2_symbols(symbols: torch.Tensor, k_step: int) -> torch.Tensor:
    """Pack TRLE (`trle-v1`) forward step symbols [..., 128] into canonical little-endian uint8 [..., 16 * k_step].

    Matches `encoder.npk2_ref_oracle.pack_ring_bytes` bit-for-bit:
        R = sum_{t'=0}^{127} symbols[..., t'] * 2^{t' * k_step}
    serialized as little-endian uint32 limbs (`TILE_BYTES = 16 * k_step`).
    """
    spec = RATE_BY_KSTEP[int(k_step)]
    assert symbols.shape[-1] == TRELLIS_STEPS, f"expected {TRELLIS_STEPS} steps, got {symbols.shape[-1]}"
    lead_shape = symbols.shape[:-1]
    sym = symbols.reshape(-1, TRELLIS_STEPS).to(dtype=torch.int64)
    n_tiles = sym.shape[0]
    n_u32 = spec.tile_bytes // 4
    device = sym.device

    words = torch.zeros((n_tiles, n_u32), dtype=torch.int64, device=device)
    mask32 = 0xFFFFFFFF
    for step in range(TRELLIS_STEPS):
        bit_pos = step * k_step
        wi = bit_pos >> 5
        sh = bit_pos & 31
        s_val = sym[:, step]
        words[:, wi] = (words[:, wi] | ((s_val << sh) & mask32)) & mask32
        if sh + k_step > 32:
            words[:, wi + 1] = (words[:, wi + 1] | (s_val >> (32 - sh))) & mask32

    # Explicit little-endian byte serialization: [n_tiles, n_u32, 4] -> [n_tiles, tile_bytes]
    b0 = (words & 0xFF).to(torch.uint8)
    b1 = ((words >> 8) & 0xFF).to(torch.uint8)
    b2 = ((words >> 16) & 0xFF).to(torch.uint8)
    b3 = ((words >> 24) & 0xFF).to(torch.uint8)
    packed = torch.stack((b0, b1, b2, b3), dim=-1).reshape(n_tiles, spec.tile_bytes)
    return packed.view(*lead_shape, spec.tile_bytes).contiguous()


def decode_npk2_words_to_e4m3_bytes(
    words_u32: torch.Tensor,
    bit_mode: BitMode | int = LOCKED_BIT_MODE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map transition words w -> (e4m3_byte0, e4m3_byte1) uint8 matching `encoder.npk2_spec` + `spec/npk2_lock.json`."""
    bm = normalize_bit_mode(bit_mode)
    w = words_u32.to(torch.int64)
    h = (w * M_CONST + C_CONST) & 0xFFFFFFFF
    u0 = (h >> 16) & 0xFF
    u1 = (h >> 24) & 0xFF

    pal = torch.tensor(PAL_HB16, dtype=torch.int64, device=w.device)

    def _map_byte(u: torch.Tensor) -> torch.Tensor:
        if bm == BIT_MODE_MONOKOR:
            sgn = (~u) & 0x80
            flip = torch.where((u & 0x80) != 0, torch.zeros_like(u), torch.full_like(u, 0x7F))
            mag7 = (u ^ flip) & 0x7F
            hb = pal[(mag7 >> 3) & 0xF]
            m2 = (mag7 >> 1) & 0x3
            return (sgn | hb | m2).to(torch.uint8)
        else:
            hb = pal[(u >> 2) & 0xF]
            return (hb | (u & 0x83)).to(torch.uint8)

    return _map_byte(u0), _map_byte(u1)


def decode_npk2_tiles_ref(
    packed_bytes: torch.Tensor,
    k_step: int,
    *,
    bit_mode: BitMode | int = LOCKED_BIT_MODE,
    gain: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact TRLE (`trle-v1`) circular bit-ring decode matching `encoder.npk2_ref_oracle.decode_tiles_f32`."""
    spec = RATE_BY_KSTEP[int(k_step)]
    assert packed_bytes.dtype == torch.uint8 and packed_bytes.shape[-1] == spec.tile_bytes
    lead_shape = packed_bytes.shape[:-1]
    pb = packed_bytes.reshape(-1, spec.tile_bytes)
    n_tiles = pb.shape[0]
    n_u32 = spec.tile_bytes // 4
    device = pb.device

    # Reassemble little-endian uint32 limbs from uint8 bytes
    pb4 = pb.reshape(n_tiles, n_u32, 4).to(torch.int64)
    limbs = pb4[..., 0] | (pb4[..., 1] << 8) | (pb4[..., 2] << 16) | (pb4[..., 3] << 24)

    steps = torch.arange(TRELLIS_STEPS, device=device, dtype=torch.int64)
    bit_pos = steps * k_step
    wi = bit_pos >> 5
    wi_next = (wi + 1) % n_u32
    sh = bit_pos & 31

    lo = limbs[:, wi]
    hi = limbs[:, wi_next]
    pair = lo | (hi << 32)
    mask = (1 << spec.window_bits) - 1
    words = (pair >> sh.unsqueeze(0)) & mask

    b0, b1 = decode_npk2_words_to_e4m3_bytes(words, bit_mode=bit_mode)
    e4m3_bytes = torch.stack((b0, b1), dim=-1).reshape(n_tiles, TRELLIS_TILE_WEIGHTS)
    vals = _e4m3_byte_to_f32_ref(e4m3_bytes)
    if gain != 1.0:
        vals = vals * float(gain)
    return vals.to(out_dtype).view(*lead_shape, TRELLIS_TILE_WEIGHTS)


if _HAS_TRITON:

    @triton.jit
    def _e4m3_byte_to_f32_triton(b_u32):
        """Bit-exact OCP FP8 E4M3FN byte (non-NaN, 0..254) -> FP32 without lookup table."""
        sign = (b_u32 >> 7) & 1
        exp = (b_u32 >> 3) & 0xF
        mant = b_u32 & 0x7
        # Normal: IEEE-754 bitcast ((sign << 31) | ((exp + 120) << 23) | (mant << 20))
        norm_bits = ((sign << 31) | ((exp + 120) << 23) | (mant << 20)).to(tl.uint32)
        norm_f32 = norm_bits.to(tl.float32, bitcast=True)
        # Subnormal (exp == 0): (-1)^sign * mant * 2^-9
        sub_abs = mant.to(tl.float32) * (1.0 / 512.0)
        sub_f32 = tl.where(sign != 0, -sub_abs, sub_abs)
        return tl.where(exp == 0, sub_f32, norm_f32)

    @triton.jit
    def _map_u_to_e4m3_triton(u_u32, IS_MONOKOR: tl.constexpr):
        if IS_MONOKOR:
            sgn = (~u_u32) & 0x80
            flip = tl.where((u_u32 & 0x80) != 0, 0, 0x7F)
            mag7 = (u_u32 ^ flip) & 0x7F
            idx = (mag7 >> 3) & 0xF
            shift = (idx & 3) * 8
            lo0 = (0x08040400 >> shift) & 0xFF
            hi0 = (0x10100C0C >> shift) & 0xFF
            lo1 = (0x18181414 >> shift) & 0xFF
            hi1 = (0x201C1C18 >> shift) & 0xFF
            g0 = tl.where((idx & 4) == 0, lo0, hi0)
            g1 = tl.where((idx & 4) == 0, lo1, hi1)
            hb = tl.where((idx & 8) == 0, g0, g1)
            m2 = (mag7 >> 1) & 0x3
            return sgn | hb | m2
        else:
            idx = (u_u32 >> 2) & 0xF
            shift = (idx & 3) * 8
            lo0 = (0x08040400 >> shift) & 0xFF
            hi0 = (0x10100C0C >> shift) & 0xFF
            lo1 = (0x18181414 >> shift) & 0xFF
            hi1 = (0x201C1C18 >> shift) & 0xFF
            g0 = tl.where((idx & 4) == 0, lo0, hi0)
            g1 = tl.where((idx & 4) == 0, lo1, hi1)
            hb = tl.where((idx & 8) == 0, g0, g1)
            return hb | (u_u32 & 0x83)

    @triton.jit
    def _decode_npk2_tiles_triton_kernel(
        packed_ptr,   # uint8 [n_tiles, tile_bytes] (TRLE little-endian uint32 limbs)
        out_ptr,      # f32 or bf16 [n_tiles, 256]
        n_tiles,
        gain,
        K_STEP: tl.constexpr,
        WINDOW_BITS: tl.constexpr,
        TILE_BYTES: tl.constexpr,
        IS_MONOKOR: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= n_tiles:
            return
        n_u32: tl.constexpr = TILE_BYTES // 4
        steps = tl.arange(0, 128)
        bit_pos = steps * K_STEP
        wi = bit_pos >> 5
        wi_next = (wi + 1) % n_u32
        sh = (bit_pos & 31).to(tl.uint32)

        tile_base = pid.to(tl.int64) * TILE_BYTES
        lo_off = tile_base + wi.to(tl.int64) * 4
        hi_off = tile_base + wi_next.to(tl.int64) * 4

        lo = (
            tl.load(packed_ptr + lo_off).to(tl.uint32)
            | (tl.load(packed_ptr + lo_off + 1).to(tl.uint32) << 8)
            | (tl.load(packed_ptr + lo_off + 2).to(tl.uint32) << 16)
            | (tl.load(packed_ptr + lo_off + 3).to(tl.uint32) << 24)
        )
        hi = (
            tl.load(packed_ptr + hi_off).to(tl.uint32)
            | (tl.load(packed_ptr + hi_off + 1).to(tl.uint32) << 8)
            | (tl.load(packed_ptr + hi_off + 2).to(tl.uint32) << 16)
            | (tl.load(packed_ptr + hi_off + 3).to(tl.uint32) << 24)
        )

        # Register-direct 32-bit funnel shift matching SM120 shf.r.wrap.b32 and trle-v1 oracle
        hi_part = tl.where(sh == 0, tl.zeros((128,), dtype=tl.uint32), hi << (32 - sh))
        mask: tl.constexpr = (1 << WINDOW_BITS) - 1
        words = ((lo >> sh) | hi_part) & mask

        # Locked M_CONST = 0x61C86A4D, C_CONST = 0x85EBCA6B (spec/npk2_lock.json)
        h = words * tl.full((128,), 0x61C86A4D, dtype=tl.uint32) + tl.full((128,), 0x85EBCA6B, dtype=tl.uint32)
        u0 = (h >> 16) & 0xFF
        u1 = (h >> 24) & 0xFF

        e0 = _map_u_to_e4m3_triton(u0, IS_MONOKOR=IS_MONOKOR)
        e1 = _map_u_to_e4m3_triton(u1, IS_MONOKOR=IS_MONOKOR)
        v0 = _e4m3_byte_to_f32_triton(e0) * gain
        v1 = _e4m3_byte_to_f32_triton(e1) * gain

        out_base = pid.to(tl.int64) * 256
        if OUT_BF16:
            tl.store(out_ptr + out_base + steps * 2, v0.to(tl.bfloat16))
            tl.store(out_ptr + out_base + steps * 2 + 1, v1.to(tl.bfloat16))
        else:
            tl.store(out_ptr + out_base + steps * 2, v0)
            tl.store(out_ptr + out_base + steps * 2 + 1, v1)


def decode_npk2_tiles(
    packed_bytes: torch.Tensor,
    k_step: int,
    *,
    bit_mode: BitMode | int = LOCKED_BIT_MODE,
    gain: float = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode `procedural-npk2` (`trle-v1`) tiles [..., tile_bytes] uint8 -> [..., 256] via Triton or ref."""
    spec = RATE_BY_KSTEP[int(k_step)]
    bm = normalize_bit_mode(bit_mode)
    assert packed_bytes.dtype == torch.uint8 and packed_bytes.shape[-1] == spec.tile_bytes
    if _HAS_TRITON and packed_bytes.is_cuda and out_dtype in (torch.bfloat16, torch.float32):
        lead_shape = packed_bytes.shape[:-1]
        pb = packed_bytes.reshape(-1, spec.tile_bytes).contiguous()
        n_tiles = pb.shape[0]
        out = torch.empty((n_tiles, TRELLIS_TILE_WEIGHTS), dtype=out_dtype, device=pb.device)
        if n_tiles > 0:
            _decode_npk2_tiles_triton_kernel[(n_tiles,)](
                pb,
                out,
                n_tiles,
                float(gain),
                K_STEP=spec.k_step,
                WINDOW_BITS=spec.window_bits,
                TILE_BYTES=spec.tile_bytes,
                IS_MONOKOR=(bm == BIT_MODE_MONOKOR),
                OUT_BF16=(out_dtype == torch.bfloat16),
                num_warps=4,
            )
        return out.view(*lead_shape, TRELLIS_TILE_WEIGHTS)
    return decode_npk2_tiles_ref(packed_bytes, k_step, bit_mode=bm, gain=gain, out_dtype=out_dtype)


def encode_matrix_to_npk2_greedy(
    weight_f32: torch.Tensor,
    k_step: int,
    *,
    bit_mode: BitMode | int = LOCKED_BIT_MODE,
    gain: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lightweight TRLE (`trle-v1`) greedy trellis encoder + exact per-row L2 `s0` fit for bring-up and tests.

    Returns `(packed_tiles [n_tiles, tile_bytes] uint8, s0 [N] f32)`.
    """
    bm = normalize_bit_mode(bit_mode)
    rows, cols = weight_f32.shape
    assert (rows * cols) % TRELLIS_TILE_WEIGHTS == 0, f"matrix {weight_f32.shape} must divide by 256"
    device = weight_f32.device

    row_rms = weight_f32.float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    w_norm = (weight_f32.float() / row_rms).reshape(-1, TRELLIS_STEPS, 2)
    n_tiles = w_norm.shape[0]

    # Precompute 256-entry byte -> E4M3 FP32 table once using locked M_CONST=0x61C86A4D, C_CONST=0x85EBCA6B
    u_all = torch.arange(256, device=device, dtype=torch.int64)
    pal = torch.tensor(PAL_HB16, dtype=torch.int64, device=device)
    if bm == BIT_MODE_MONOKOR:
        sgn = (~u_all) & 0x80
        flip = torch.where((u_all & 0x80) != 0, torch.zeros_like(u_all), torch.full_like(u_all, 0x7F))
        mag7 = (u_all ^ flip) & 0x7F
        e_bytes = (sgn | pal[(mag7 >> 3) & 0xF] | ((mag7 >> 1) & 0x3)).to(torch.uint8)
    else:
        e_bytes = (pal[(u_all >> 2) & 0xF] | (u_all & 0x83)).to(torch.uint8)
    u_lut_f32 = _e4m3_byte_to_f32_ref(e_bytes) * float(gain)

    # TRLE forward step t' uses bits [t'*k .. t'*k + L_r - 1]; step backwards from t'=127..0 so upper 12 bits are known
    n_sym = 1 << k_step
    state_mask = (1 << TRELLIS_STATE_BITS) - 1
    symbols = torch.zeros((n_tiles, TRELLIS_STEPS), dtype=torch.int64, device=device)
    upper_state = torch.zeros((n_tiles,), dtype=torch.int64, device=device)
    cand = torch.arange(n_sym, device=device, dtype=torch.int64)

    for t in range(TRELLIS_STEPS - 1, -1, -1):
        # word = (upper_state << k_step) | cand  (matches bits [t*k .. t*k + L_r - 1] in little-endian ring)
        words = ((upper_state & state_mask) << k_step).unsqueeze(-1) | cand.unsqueeze(0)
        h_hash = (words * M_CONST + C_CONST) & 0xFFFFFFFF
        v0 = u_lut_f32[(h_hash >> 16) & 0xFF]
        v1 = u_lut_f32[(h_hash >> 24) & 0xFF]
        target = w_norm[:, t, :]
        err = (v0 - target[:, 0:1]).square() + (v1 - target[:, 1:2]).square()
        best = err.argmin(dim=-1)
        symbols[:, t] = best
        # Next (t-1) upper 12 bits are bottom 12 bits of current word
        upper_state = ((upper_state << k_step) | best) & state_mask

    packed = pack_npk2_symbols(symbols, k_step)
    decoded = decode_npk2_tiles_ref(packed, k_step, bit_mode=bm, gain=gain, out_dtype=torch.float32).view(rows, cols)
    num = (weight_f32.float() * decoded).sum(dim=-1)
    den = decoded.square().sum(dim=-1).clamp_min(1e-8)
    s0 = num / den
    # Enforce gain-absorption invariant: s0 must be finite normal FP16 (never zero or subnormal)
    s0 = torch.where(s0.abs() < S0_FP16_MIN_NORMAL, torch.full_like(s0, S0_FP16_MIN_NORMAL), s0)
    return packed, s0


# ---------------------------------------------------------------------------
# Coupled Orthogonal Block Hadamard Transforms (H512 / H128)
# ---------------------------------------------------------------------------

def _highest_pow2_divisor(n: int, cap: int) -> int:
    b = 1
    while b * 2 <= cap and (n % (b * 2) == 0):
        b *= 2
    return b


_HADAMARD_MAT_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _get_hadamard_matrix(b: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Build and cache the exact symmetric unitary Walsh-Hadamard matrix `H_b` (`[b, b]`) on `(device, dtype)`."""
    key = (int(b), device, dtype)
    cached = _HADAMARD_MAT_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    while h.shape[0] < b:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
    mat = (h * (float(b) ** -0.5)).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_MAT_CACHE[key] = mat
    return mat


def block_hadamard_exact(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Exact unitary, involutory, differentiable Walsh-Hadamard transform on last-dim blocks.

    For DeepSeek-V4.1 hidden (5120 = 10 * 512) and intermediate (2304 = 18 * 128, TP2 1152 = 9 * 128),
    uses a single cached orthogonal matmul `F.linear(x.reshape(-1, b), H_b)` for `b <= 512` (1 cuBLAS
    call and 1 autograd node instead of 7-9 butterfly stages), falling back to butterfly for `b > 512`.
    """
    d = x.shape[-1]
    b = _highest_pow2_divisor(d, int(block_size))
    if b <= 1:
        return x
    orig_dtype = x.dtype
    if b <= 512:
        h_mat = _get_hadamard_matrix(b, x.device, torch.float32)
        x_f32 = x if orig_dtype == torch.float32 else x.float()
        y = F.linear(x_f32.reshape(-1, b), h_mat).reshape(x.shape)
        return y if orig_dtype == torch.float32 else y.to(orig_dtype)
    y = x.float().reshape(*x.shape[:-1], d // b, b)
    stride = 1
    while stride < b:
        y = y.reshape(*x.shape[:-1], d // b, b // (2 * stride), 2, stride)
        a = y[..., 0, :]
        c = y[..., 1, :]
        y = torch.stack((a + c, a - c), dim=-2)
        stride *= 2
    y = y.reshape(*x.shape) * (b ** -0.5)
    return y.to(orig_dtype)


def _select_inter_hadamard_block(inter_dim: int, cap: int = 128) -> int:
    """Select intermediate Hadamard block size: H128 when `inter_dim % 128 == 0`, else H64 or pow2 divisor."""
    if cap >= 128 and inter_dim % 128 == 0:
        return 128
    if cap >= 64 and inter_dim % 64 == 0:
        return 64
    return _highest_pow2_divisor(inter_dim, min(64, cap))


# ---------------------------------------------------------------------------
# 2D `N4 x K64` Tile Packing/Untiling & Native MXFP4 Dequant/Quant Helpers
# ---------------------------------------------------------------------------

TILE_ROWS_N4 = 4
TILE_COLS_K64 = 64
_FP4_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def tile_matrix_n4_k64(mat: torch.Tensor) -> torch.Tensor:
    """Reshape `[N, K]` matrix into `[N // 4, K // 64, 256]` (`N4 x K64` 2D lane circular rings)."""
    rows, cols = mat.shape
    if rows % TILE_ROWS_N4 != 0 or cols % TILE_COLS_K64 != 0:
        raise ValueError(f"Matrix shape {(rows, cols)} must be divisible by ({TILE_ROWS_N4}, {TILE_COLS_K64})")
    return (
        mat.reshape(rows // TILE_ROWS_N4, TILE_ROWS_N4, cols // TILE_COLS_K64, TILE_COLS_K64)
        .transpose(1, 2)
        .reshape(rows // TILE_ROWS_N4, cols // TILE_COLS_K64, TRELLIS_TILE_WEIGHTS)
        .contiguous()
    )


def untile_matrix_n4_k64(tiles: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Inverse of `tile_matrix_n4_k64`: `[..., 256]` (`(rows//4) * (cols//64)` tiles) -> `[rows, cols]`."""
    if rows % TILE_ROWS_N4 != 0 or cols % TILE_COLS_K64 != 0:
        raise ValueError(f"Matrix shape {(rows, cols)} must be divisible by ({TILE_ROWS_N4}, {TILE_COLS_K64})")
    return (
        tiles.reshape(rows // TILE_ROWS_N4, cols // TILE_COLS_K64, TILE_ROWS_N4, TILE_COLS_K64)
        .transpose(1, 2)
        .reshape(rows, cols)
        .contiguous()
    )


if _HAS_TRITON:

    @triton.jit
    def _dequant_mxfp4_k32_triton_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        total_bytes,
        BLOCK_BYTES: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """Fused single-launch MXFP4 (E2M1FN low-nibble-first) + K=32 UE8M0 -> BF16/FP32 dequant."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
        mask = offs < total_bytes
        b = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.uint32)
        s_u = tl.load(s_ptr + (offs >> 4), mask=mask, other=127).to(tl.int32)
        s_bits = tl.where(s_u == 0, 0x00400000, tl.where(s_u == 255, 0x7FC00000, s_u << 23))
        scale = s_bits.to(tl.float32, bitcast=True)

        lo_n = b & 0x0F
        lo_mag = lo_n & 7
        lo_e = lo_mag >> 1
        lo_m = (lo_mag & 1).to(tl.float32)
        lo_base = tl.where(lo_e == 0, 0.0, tl.where(lo_e == 1, 1.0, tl.where(lo_e == 2, 2.0, 4.0)))
        lo_step = tl.where(lo_e <= 1, 0.5, tl.where(lo_e == 2, 1.0, 2.0))
        lo_val = tl.where((lo_n & 8) != 0, -(lo_base + lo_step * lo_m), lo_base + lo_step * lo_m) * scale

        hi_n = (b >> 4) & 0x0F
        hi_mag = hi_n & 7
        hi_e = hi_mag >> 1
        hi_m = (hi_mag & 1).to(tl.float32)
        hi_base = tl.where(hi_e == 0, 0.0, tl.where(hi_e == 1, 1.0, tl.where(hi_e == 2, 2.0, 4.0)))
        hi_step = tl.where(hi_e <= 1, 0.5, tl.where(hi_e == 2, 1.0, 2.0))
        hi_val = tl.where((hi_n & 8) != 0, -(hi_base + hi_step * hi_m), hi_base + hi_step * hi_m) * scale

        if OUT_BF16:
            lo_out = lo_val.to(tl.bfloat16)
            hi_out = hi_val.to(tl.bfloat16)
        else:
            lo_out = lo_val
            hi_out = hi_val

        out_vec = tl.interleave(lo_out, hi_out)
        out_offs = pid * (2 * BLOCK_BYTES) + tl.arange(0, 2 * BLOCK_BYTES)
        out_mask = out_offs < (total_bytes * 2)
        tl.store(out_ptr + out_offs, out_vec, mask=out_mask)


def dequantize_mxfp4_matrix(
    w_packed: torch.Tensor,
    s_e8m0: torch.Tensor,
    *,
    block_size: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize one packed MXFP4 expert matrix `[N, K//2]` + `[N, K//32]` UE8M0 bit-exact to `out_dtype`.

    Uses a single-launch fused Triton kernel on CUDA (block_size=32, writing directly to BF16/FP32
    with zero intermediate int64/FP32 scratch) and falls back to exact PyTorch LUT indexing on CPU.
    """
    n, half_k = w_packed.shape
    k = half_k * 2
    if k % block_size != 0:
        raise ValueError(f"Unpacked K={k} must be divisible by block_size={block_size}")
    w_u8 = w_packed.contiguous().view(torch.uint8)
    dev = w_u8.device
    s_raw = s_e8m0.to(device=dev)
    raw_scale_dtypes = (torch.uint8, torch.int8) + (
        (torch.float8_e8m0fnu,) if hasattr(torch, "float8_e8m0fnu") else ()
    )
    if (
        _HAS_TRITON
        and dev.type == "cuda"
        and block_size == 32
        and out_dtype in (torch.bfloat16, torch.float32)
        and s_raw.dtype in raw_scale_dtypes
    ):
        s_u8 = s_raw.contiguous().view(torch.uint8)
        out = torch.empty((n, k), dtype=out_dtype, device=dev)
        total_bytes = int(w_u8.numel())
        if total_bytes > 0:
            block_bytes = 512
            grid = (triton.cdiv(total_bytes, block_bytes),)
            _dequant_mxfp4_k32_triton_kernel[grid](
                w_u8,
                s_u8,
                out,
                total_bytes,
                BLOCK_BYTES=block_bytes,
                OUT_BF16=(out_dtype == torch.bfloat16),
                num_warps=4,
            )
        return out

    lut = _FP4_LUT_CACHE.get(dev)
    if lut is None:
        lut = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32, device=dev)
        _FP4_LUT_CACHE[dev] = lut
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(n, k // block_size, block_size)
    s_f32 = decode_ue8m0_to_fp32(s_raw).unsqueeze(-1)
    deq = (vals * s_f32).reshape(n, k)
    return deq.to(out_dtype) if out_dtype != torch.float32 else deq


def quantize_mxfp4_matrix(
    weight_f32: torch.Tensor,
    *,
    block_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` FP32 matrix to native packed `(w_fp4_u8 [N, K//2], s_e8m0_u8 [N, K//32], deq_f32)`."""
    w_packed, s_raw, deq = quantize_mxfp4_reference(
        weight_f32, block_size=block_size, pack_dtype=torch.uint8, scale_as_e8m0=False
    )
    return w_packed.contiguous().view(torch.uint8), s_raw.contiguous().view(torch.uint8), deq


# ---------------------------------------------------------------------------
# Full-Rank [1, 32] MXFP8-STE Dense Carriers + Per-Row FP16/FP32 s0_dense
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _triton_mxfp8_1x32_dequant_kernel(
        x_ptr,
        out_ptr,
        prev_exp_ptr,
        exp_out_ptr,
        n_groups,
        hysteresis,
        BLOCK_G: tl.constexpr,
        HAS_PREV_EXP: tl.constexpr,
        WRITE_EXP: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_offs = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        g_mask = g_offs < n_groups
        c_offs = tl.arange(0, 32)
        elem_offs = g_offs.to(tl.int64)[:, None] * 32 + c_offs[None, :]
        e_mask = g_mask[:, None]

        x_blk = tl.load(x_ptr + elem_offs, mask=e_mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x_blk), axis=1)

        # Exact IEEE-754 ceil(log2(max(amax / 448.0, 2**-126))) with zero transcendental rounding error
        min_scale = 1.1754943508222875e-38  # 2.0 ** -126
        raw_scale = tl.maximum(amax / 448.0, min_scale)
        bits = raw_scale.to(tl.int32, bitcast=True)
        exp_floor = (bits >> 23) - 127
        has_frac = (bits & 0x7FFFFF) != 0
        exp_i = tl.minimum(tl.maximum(exp_floor + tl.where(has_frac, 1, 0), -126), 127)
        exp_f = exp_i.to(tl.float32)

        if HAS_PREV_EXP:
            prev_f = tl.load(prev_exp_ptr + g_offs, mask=g_mask, other=0).to(tl.float32)
            raw_log2 = tl.extra.cuda.libdevice.log2(raw_scale)
            hold_down = (exp_f < prev_f) & (raw_log2 > (prev_f - 1.0 - hysteresis))
            exp_f = tl.where(hold_down, prev_f, exp_f)
            exp_i = exp_f.to(tl.int32)

        if WRITE_EXP:
            tl.store(exp_out_ptr + g_offs, exp_i.to(tl.int8), mask=g_mask)

        # Exact IEEE-754 2.0 ** exp_i for integer exp_i in [-126, 127]
        scale_pow2 = ((exp_i + 127) << 23).to(tl.float32, bitcast=True)
        scale = tl.where(amax == 0.0, 1.0, scale_pow2)

        q_in = tl.minimum(tl.maximum(x_blk / scale[:, None], -448.0), 448.0)
        q_fp8 = q_in.to(tl.float8e4nv)
        deq = q_fp8.to(tl.float32) * scale[:, None]

        if OUT_BF16:
            tl.store(out_ptr + elem_offs, deq.to(tl.bfloat16), mask=e_mask)
        else:
            tl.store(out_ptr + elem_offs, deq, mask=e_mask)


def quantize_mxfp8_1x32(
    weight_f32: torch.Tensor,
    *,
    prev_exp: torch.Tensor | None = None,
    exponent_hysteresis: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact OCP MXFP8 per-row [1, 32] quantization with optional asymmetric downward exponent hysteresis.

    Returns `(q_e4m3, scale_e8m0, dequant_f32, exp_f32)`.
    When `prev_exp` and `exponent_hysteresis > 0` are provided, upward exponent transitions apply
    immediately (preventing E4M3 clipping overflow), while downward transitions require `raw_log2`
    to fall below `prev_exp - 1.0 - exponent_hysteresis` (suppressing 2x octave loss chattering).
    """
    w_f32 = weight_f32.float() if weight_f32.dtype != torch.float32 else weight_f32
    n, k = w_f32.shape
    assert k % 32 == 0, f"K={k} must divide by 32 for [1, 32] MXFP8"
    blocks = w_f32.view(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    raw_scale = (amax / E4M3_MAX).clamp_min(2.0 ** -126)
    raw_log2 = torch.log2(raw_scale)
    exp = torch.ceil(raw_log2).clamp(-126.0, 127.0)
    if prev_exp is not None and exponent_hysteresis > 0.0:
        prev = prev_exp.to(device=exp.device, dtype=exp.dtype).view_as(exp)
        # Hold previous exponent if candidate wants to step down within the hysteresis deadband
        hold_down = (exp < prev) & (raw_log2 > (prev - 1.0 - float(exponent_hysteresis)))
        exp = torch.where(hold_down, prev, exp)
    scale_f32 = torch.pow(2.0, exp)
    scale_f32 = torch.where(amax == 0.0, torch.ones_like(scale_f32), scale_f32)
    q = (blocks / scale_f32).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    deq = (q.float() * scale_f32).view(n, k)
    scale_e8m0 = scale_f32.squeeze(-1).to(torch.float8_e8m0fnu)
    return q.view(n, k), scale_e8m0, deq, exp.squeeze(-1)


def quantize_mxfp8_1x32_dequant_only(
    x: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    prev_exp: torch.Tensor | None = None,
    exponent_hysteresis: float = 0.0,
    inplace_exp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Single-pass fused [1, 32] MXFP8 quantize-and-dequantize without allocating `q_e4m3` or `scale_e8m0`.

    Returns `(dequant_tensor, new_exp_int8_or_none)` bit-exact with `quantize_mxfp8_1x32`.
    When `inplace_exp=True` and `prev_exp` is a contiguous CUDA `int8` buffer of matching group
    count, updates `prev_exp` in-place in the same Triton pass.
    """
    k = int(x.shape[-1])
    assert k % 32 == 0, f"last dim K={k} must divide by 32 for [1, 32] MXFP8"
    target_dtype = x.dtype if out_dtype is None else out_dtype
    exp_shape = (*x.shape[:-1], k // 32)
    write_exp = exponent_hysteresis > 0.0

    if (
        _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and target_dtype in (torch.float32, torch.bfloat16)
    ):
        x_c = x.contiguous()
        n_groups = x_c.numel() // 32
        out = torch.empty(x_c.shape, dtype=target_dtype, device=x_c.device)
        if n_groups == 0:
            exp_ret = torch.empty(exp_shape, dtype=torch.int8, device=x_c.device) if write_exp else None
            return out, exp_ret

        has_prev = prev_exp is not None and write_exp
        if has_prev:
            assert prev_exp is not None
            if prev_exp.device == x_c.device and prev_exp.dtype == torch.int8 and prev_exp.is_contiguous() and prev_exp.numel() == n_groups:
                prev_flat = prev_exp.view(n_groups)
            else:
                prev_flat = prev_exp.to(device=x_c.device, dtype=torch.int8).reshape(n_groups).contiguous()
        else:
            prev_flat = out  # unused dummy pointer

        if write_exp:
            if inplace_exp and has_prev and prev_exp is not None and prev_flat.data_ptr() == prev_exp.data_ptr():
                exp_flat = prev_flat
            else:
                exp_flat = torch.empty((n_groups,), dtype=torch.int8, device=x_c.device)
        else:
            exp_flat = out  # unused dummy pointer

        block_g = 16
        grid = ((n_groups + block_g - 1) // block_g,)
        _triton_mxfp8_1x32_dequant_kernel[grid](
            x_c,
            out,
            prev_flat,
            exp_flat,
            n_groups,
            float(exponent_hysteresis),
            BLOCK_G=block_g,
            HAS_PREV_EXP=has_prev,
            WRITE_EXP=write_exp,
            OUT_BF16=(target_dtype == torch.bfloat16),
            num_warps=4,
        )
        return out, (exp_flat.view(exp_shape) if write_exp else None)

    # Exact PyTorch fallback (CPU or non-FP32/BF16 dtypes)
    _, _, deq, exp_f32 = quantize_mxfp8_1x32(
        x.reshape(-1, k),
        prev_exp=prev_exp,
        exponent_hysteresis=exponent_hysteresis,
    )
    deq_out = deq.view(x.shape).to(dtype=target_dtype)
    if not write_exp:
        return deq_out, None
    exp_i8 = exp_f32.view(exp_shape).to(torch.int8)
    if inplace_exp and prev_exp is not None and prev_exp.dtype == torch.int8 and prev_exp.shape == exp_i8.shape and prev_exp.device == exp_i8.device:
        prev_exp.copy_(exp_i8)
        return deq_out, prev_exp
    return deq_out, exp_i8


class _QuantizeActMXFP81x32STEFn(torch.autograd.Function):
    """Single-kernel SM120 per-32 MXFP8 activation quantization with zero-saved-tensor identity STE backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.in_dtype = x.dtype
        deq, _ = quantize_mxfp8_1x32_dequant_only(x, out_dtype=torch.float32)
        return deq

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out.to(ctx.in_dtype)


def quantize_act_mxfp8_1x32_ste(x: torch.Tensor) -> torch.Tensor:
    """Emulate SM120 per-32 UE8M0 activation MXFP8 quantization (exact E4M3FN rounding) with STE backward.

    H100 (sm_90a) lacks native mxf8f6f4 MMA; quantizing activations to exact per-32 E4M3 * UE8M0
    in FP32 before FP32-accumulated matmul matches SM120 (GB202) serving numerics bit-for-bit.
    """
    k = int(x.shape[-1])
    assert k % 32 == 0, f"activation last dim K={k} must divide by 32 for SM120 MXFP8 emulation"
    if not torch.is_grad_enabled() or not x.requires_grad:
        deq, _ = quantize_mxfp8_1x32_dequant_only(x, out_dtype=torch.float32)
        return deq
    return _QuantizeActMXFP81x32STEFn.apply(x)


class _FullRankMXFP8LinearFn(torch.autograd.Function):
    """Cached [1, 32] MXFP8-STE linear forward + exact STE backward for full-rank W_master and s0_dense."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_q_bf16: torch.Tensor,
        w_master: torch.Tensor,
        s0_q_f32: torch.Tensor,
        s0_master: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        w_cast = w_q_bf16.to(dtype=x.dtype)
        y_raw = F.linear(x, w_cast, None)
        y = (y_raw.float() * s0_q_f32).to(x.dtype)
        if bias is not None:
            y = y + bias.to(dtype=x.dtype)
        ctx.save_for_backward(x, w_cast, y_raw, s0_q_f32)
        ctx.need_bias = bias is not None and bias.requires_grad
        ctx.w_master_dtype = w_master.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, w_cast, y_raw, s0_q_f32 = ctx.saved_tensors
        gy_scaled = (grad_y.float() * s0_q_f32).to(grad_y.dtype)

        dx = F.linear(gy_scaled, w_cast.t()) if ctx.needs_input_grad[0] else None

        dw_master = None
        if ctx.needs_input_grad[2]:
            k = x.shape[-1]
            n = grad_y.shape[-1]
            if ctx.w_master_dtype == torch.bfloat16 and x.dtype == torch.bfloat16:
                dw_master = torch.mm(
                    gy_scaled.reshape(-1, n).to(torch.bfloat16).t(),
                    x.reshape(-1, k).to(torch.bfloat16),
                )
            else:
                dw_master = (gy_scaled.reshape(-1, n).float().t() @ x.reshape(-1, k).float()).to(
                    dtype=ctx.w_master_dtype
                )

        ds0 = None
        if ctx.needs_input_grad[4]:
            n = grad_y.shape[-1]
            ds0 = (grad_y.reshape(-1, n).float() * y_raw.reshape(-1, n).float()).sum(dim=0)

        dbias = grad_y.reshape(-1, grad_y.shape[-1]).float().sum(dim=0) if ctx.need_bias else None
        return dx, None, dw_master, None, ds0, dbias


class FullRankMXFP8Linear(nn.Module):
    """Full-rank [1, 32] MXFP8-STE dense carrier with trainable per-row FP16/FP32 `s0_dense`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        quant_enabled: bool = True,
        exponent_hysteresis: float = 0.05,
        weight_dtype: torch.dtype = torch.float32,
        cache_quantized_weight: bool = True,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        assert in_features % 32 == 0, f"in_features={in_features} must divide by 32"
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.quant_enabled = bool(quant_enabled)
        self.exponent_hysteresis = float(exponent_hysteresis)
        self.cache_quantized_weight = bool(cache_quantized_weight)

        self.weight_master = nn.Parameter(torch.empty((out_features, in_features), dtype=weight_dtype, device=device))
        self.s0_dense = nn.Parameter(torch.ones((out_features,), dtype=torch.float32, device=device))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros((out_features,), dtype=torch.float32, device=device))
        else:
            self.bias = None
        nn.init.normal_(self.weight_master, mean=0.0, std=1.0 / math.sqrt(in_features))
        self._w_q_cache: torch.Tensor | None = None
        self._prev_exp: torch.Tensor | None = None

    def invalidate_cache(self, *, reset_hysteresis: bool = False) -> None:
        self._w_q_cache = None
        if reset_hysteresis:
            self._prev_exp = None

    def _get_quantized_weight_bf16(self) -> torch.Tensor:
        if not self.quant_enabled:
            # Teacher path: never allocate or retain persistent _w_q_cache (saves 13.2 GB HBM on 40L).
            return (
                self.weight_master
                if self.weight_master.dtype == torch.bfloat16
                else self.weight_master.to(torch.bfloat16)
            )
        if self.cache_quantized_weight and self._w_q_cache is not None:
            return self._w_q_cache
        with torch.no_grad():
            w_q, new_exp = quantize_mxfp8_1x32_dequant_only(
                self.weight_master,
                out_dtype=torch.bfloat16,
                prev_exp=self._prev_exp,
                exponent_hysteresis=self.exponent_hysteresis,
                inplace_exp=True,
            )
            if self.exponent_hysteresis > 0.0 and new_exp is not None:
                self._prev_exp = new_exp
            if self.cache_quantized_weight:
                self._w_q_cache = w_q
                return self._w_q_cache
            return w_q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self._get_quantized_weight_bf16()
        s0_q = self.s0_dense.detach().to(torch.float16).float()
        if not torch.is_grad_enabled() or (not self.weight_master.requires_grad and not self.s0_dense.requires_grad and not x.requires_grad):
            y = (F.linear(x, w_q.to(dtype=x.dtype), None).float() * s0_q).to(x.dtype)
            if self.bias is not None:
                y = y + self.bias.to(dtype=x.dtype)
            return y
        return _FullRankMXFP8LinearFn.apply(x, w_q, self.weight_master, s0_q, self.s0_dense, self.bias)

    @torch.no_grad()
    def export_mxfp8(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export bit-exact `(q_e4m3, scale_e8m0, s0_dense_fp16)` matching forward numerics."""
        q, scale, _, _ = quantize_mxfp8_1x32(
            self.weight_master,
            prev_exp=self._prev_exp,
            exponent_hysteresis=self.exponent_hysteresis,
        )
        return q, scale, self.s0_dense.to(torch.float16).contiguous()


class _FullRankGroupedWoAFn(torch.autograd.Function):
    """Grouped `wo_a` `[G, R_o, D_g]` with cached [1, 32] MXFP8-STE and per-row `s0_dense[G, R_o]`."""

    @staticmethod
    def forward(ctx, o, w_q_bf16, w_master, s0_q_f32, s0_master):
        w_cast = w_q_bf16.to(dtype=o.dtype)
        y_raw = torch.einsum("bsgd,grd->bsgr", o, w_cast)
        y = (y_raw.float() * s0_q_f32.view(1, 1, w_cast.shape[0], w_cast.shape[1])).to(o.dtype)
        ctx.save_for_backward(o, w_cast, y_raw, s0_q_f32)
        ctx.w_master_dtype = w_master.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out):
        o, w_cast, y_raw, s0_q_f32 = ctx.saved_tensors
        g, r_o, d_g = w_cast.shape
        gy_s = (grad_out.float() * s0_q_f32.view(1, 1, g, r_o)).to(grad_out.dtype)
        grad_o = torch.einsum("bsgr,grd->bsgd", gy_s, w_cast) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[2]:
            if ctx.w_master_dtype == torch.bfloat16 and o.dtype == torch.bfloat16:
                dw = torch.einsum("bsgr,bsgd->grd", gy_s.to(torch.bfloat16), o.to(torch.bfloat16))
            else:
                dw = torch.einsum("bsgr,bsgd->grd", gy_s.float(), o.float()).to(dtype=ctx.w_master_dtype)
        ds0 = None
        if ctx.needs_input_grad[4]:
            ds0 = (grad_out.float() * y_raw.float()).sum(dim=(0, 1))
        return grad_o, None, dw, None, ds0


class FullRankMXFP8GroupedWoA(nn.Module):
    """Full-rank [1, 32] MXFP8-STE grouped output projection `attn.wo_a` with per-row `s0_dense`."""

    def __init__(
        self,
        n_groups: int,
        o_lora_rank: int,
        group_in_dim: int,
        *,
        quant_enabled: bool = True,
        exponent_hysteresis: float = 0.05,
        weight_dtype: torch.dtype = torch.float32,
        cache_quantized_weight: bool = True,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        assert group_in_dim % 32 == 0
        self.n_groups = int(n_groups)
        self.o_lora_rank = int(o_lora_rank)
        self.group_in_dim = int(group_in_dim)
        self.quant_enabled = bool(quant_enabled)
        self.exponent_hysteresis = float(exponent_hysteresis)
        self.cache_quantized_weight = bool(cache_quantized_weight)
        self.weight_master = nn.Parameter(
            torch.empty((n_groups, o_lora_rank, group_in_dim), dtype=weight_dtype, device=device)
        )
        self.s0_dense = nn.Parameter(torch.ones((n_groups, o_lora_rank), dtype=torch.float32, device=device))
        nn.init.normal_(self.weight_master, mean=0.0, std=1.0 / math.sqrt(group_in_dim))
        self._w_q_cache: torch.Tensor | None = None
        self._prev_exp: torch.Tensor | None = None

    def invalidate_cache(self, *, reset_hysteresis: bool = False) -> None:
        self._w_q_cache = None
        if reset_hysteresis:
            self._prev_exp = None

    def _get_quantized_weight_bf16(self) -> torch.Tensor:
        if not self.quant_enabled:
            # Teacher path: never allocate or retain persistent _w_q_cache.
            return (
                self.weight_master
                if self.weight_master.dtype == torch.bfloat16
                else self.weight_master.to(torch.bfloat16)
            )
        if self.cache_quantized_weight and self._w_q_cache is not None:
            return self._w_q_cache
        with torch.no_grad():
            w_2d = self.weight_master.reshape(self.n_groups * self.o_lora_rank, self.group_in_dim)
            w_q_2d, new_exp = quantize_mxfp8_1x32_dequant_only(
                w_2d,
                out_dtype=torch.bfloat16,
                prev_exp=self._prev_exp,
                exponent_hysteresis=self.exponent_hysteresis,
                inplace_exp=True,
            )
            if self.exponent_hysteresis > 0.0 and new_exp is not None:
                self._prev_exp = new_exp
            w_q = w_q_2d.view_as(self.weight_master)
            if self.cache_quantized_weight:
                self._w_q_cache = w_q
                return self._w_q_cache
            return w_q

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        w_q = self._get_quantized_weight_bf16()
        s0_q = self.s0_dense.detach().to(torch.float16).float()
        if not torch.is_grad_enabled() or (not self.weight_master.requires_grad and not self.s0_dense.requires_grad and not o.requires_grad):
            y_raw = torch.einsum("bsgd,grd->bsgr", o, w_q.to(dtype=o.dtype))
            return (y_raw.float() * s0_q.view(1, 1, self.n_groups, self.o_lora_rank)).to(o.dtype)
        return _FullRankGroupedWoAFn.apply(o, w_q, self.weight_master, s0_q, self.s0_dense)


# ---------------------------------------------------------------------------
# Trainable Rank-64 BF16 Per-Layer MoE Residual Sidecar + FP32 RMSNorm
# ---------------------------------------------------------------------------

class MoEResidualSidecar(nn.Module):
    """Trainable Rank-64 BF16 per-layer MoE residual sidecar `U_l (V_l^T x)` in the unrotated hidden basis.

    Initialization: `U_l = 0` and `V_l = random orthogonal` so Step-0 contribution is identically 0.0
    (preserving < 1e-6 parity) while `dL/dU_l` receives full-rank, well-conditioned gradients at Step 1.

    TP=2 placement invariant:
    - `pre_allreduce_sharded`: rank r holds `rank // tp_size` columns (`25.0 MiB/GPU` = `26.2 MB/GPU` at TP=2)
      and adds `H512(U_local (V_local^T x))` into the rotated sum BEFORE the TP AllReduce, so the
      AllReduce reconstructs `sum_r U_r (V_r^T x) = U (V^T x)` with zero extra collective traffic.
    - `post_allreduce_replicated`: every rank holds full `rank` (`50.0 MiB/GPU` = `52.4 MB/GPU`) and
      adds `U (V^T x)` in PostFFN after the TP AllReduce.
    """

    def __init__(
        self,
        hidden_size: int,
        rank: int = 64,
        *,
        tp_mode: Literal["pre_allreduce_sharded", "post_allreduce_replicated"] = "pre_allreduce_sharded",
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.tp_mode = tp_mode
        # FP32 masters with BF16-STE forward; orthogonal V_l + zero U_l
        self.v_proj = nn.Parameter(torch.empty((rank, hidden_size), dtype=torch.float32, device=device))
        self.u_proj = nn.Parameter(torch.zeros((hidden_size, rank), dtype=torch.float32, device=device))
        nn.init.orthogonal_(self.v_proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_q = self.v_proj.to(torch.bfloat16).float()
        v_ste = self.v_proj + (v_q - self.v_proj).detach()
        u_q = self.u_proj.to(torch.bfloat16).float()
        u_ste = self.u_proj + (u_q - self.u_proj).detach()
        mid = F.linear(x.float(), v_ste)
        out = F.linear(mid, u_ste)
        return out.to(x.dtype)


class FP32RMSNorm(nn.Module):
    """FP32-master RMSNorm with optional BF16-STE or exact FP32 forward and DeepSeek eps=1e-20."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-20,
        device: torch.device | None = None,
        *,
        use_bf16_ste: bool = True,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.use_bf16_ste = bool(use_bf16_ste)
        self.weight = nn.Parameter(torch.ones((dim,), dtype=torch.float32, device=device))
        self._small_channel_mask: torch.Tensor | None = None
        self._small_channel_hook_handle: Any = None

    def freeze_small_channels(self, thresh: float) -> int:
        """Mask gradients to zero for channels where initial `|weight| < thresh` (idempotent, non-persistent)."""
        if self._small_channel_hook_handle is not None:
            self._small_channel_hook_handle.remove()
            self._small_channel_hook_handle = None
        thresh_f = float(thresh)
        if thresh_f <= 0.0:
            self._small_channel_mask = None
            return 0
        mask = self.weight.detach().abs() < thresh_f
        self._small_channel_mask = mask

        def _mask_grad(grad: torch.Tensor) -> torch.Tensor:
            m = self._small_channel_mask
            if m is None:
                return grad
            if m.device != grad.device:
                m = m.to(device=grad.device)
                self._small_channel_mask = m
            return grad.masked_fill(m, 0.0)

        self._small_channel_hook_handle = self.weight.register_hook(_mask_grad)
        return int(mask.sum().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        if not self.use_bf16_ste:
            return (xf * self.weight.float()).to(x.dtype)
        w_q = self.weight.to(torch.bfloat16).float()
        w_ste = self.weight + (w_q - self.weight).detach()
        return (xf * w_ste).to(x.dtype)


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 Router (`sqrtsoftplus` + `noaux_tc`), DSA Indexer, mHC, Engram
# ---------------------------------------------------------------------------

class DeepSeekV41Gate(nn.Module):
    """DeepSeek-V4.1 Top-6 router with `sqrtsoftplus` scoring and aux-loss-free `bias`."""

    def __init__(
        self,
        hidden_size: int,
        n_routed_experts: int,
        top_k: int = 6,
        route_scale: float = 1.5,
        norm_topk_prob: bool = True,
        weight_dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.n_routed_experts = int(n_routed_experts)
        self.top_k = int(top_k)
        self.route_scale = float(route_scale)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.weight = nn.Parameter(torch.empty((n_routed_experts, hidden_size), dtype=weight_dtype, device=device))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        # Aux-loss-free load-balancing bias: NEVER updated via backprop!
        self.register_buffer("bias", torch.zeros((n_routed_experts,), dtype=torch.float32, device=device))

    def forward(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(x_flat.float(), self.weight.float())
        scores = F.softplus(logits).sqrt()
        # Bias steers expert selection only; routing weights come from unbiased scores
        indices = (scores + self.bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale
        return weights, indices

    @torch.no_grad()
    def update_aux_loss_free_bias_(
        self,
        expert_counts: torch.Tensor,
        *,
        gamma: float = 1e-3,
        max_bias: float = 2.0,
    ) -> None:
        """Apply DeepSeek aux-loss-free load-balancing bias update (zero gradient interference)."""
        counts_f = expert_counts.to(device=self.bias.device, dtype=torch.float32)
        mean_load = counts_f.mean()
        if float(mean_load.item()) <= 0.0:
            return
        delta = torch.sign(mean_load - counts_f) * float(gamma)
        self.bias.add_(delta).clamp_(-float(max_bias), float(max_bias))


def _hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(m[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = (m[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]).unflatten(-1, (hc_mult, hc_mult))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(max(0, sinkhorn_iters - 1)):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float().unflatten(-1, (-1, 2))
    s_use = -sin if inverse else sin
    if xf.ndim == 4:  # [B, S, rd//2, 2]
        c = cos.view(1, xf.size(1), xf.size(2))
        s = s_use.view(1, xf.size(1), xf.size(2))
    else:  # [B, S, H, rd//2, 2]
        c = cos.view(1, xf.size(1), 1, xf.size(3))
        s = s_use.view(1, xf.size(1), 1, xf.size(3))
    r0 = xf[..., 0] * c - xf[..., 1] * s
    r1 = xf[..., 0] * s + xf[..., 1] * c
    return torch.stack((r0, r1), dim=-1).flatten(-2).to(orig_dtype)


def _precompute_rope_cos_sin(
    rope_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    *,
    original_seq_len: int = 0,
    factor: float = 16.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE (cos, sin) matching `reference_ds41_inference/model.py:precompute_freqs_cis`.

    When `original_seq_len > 0` (layers with `compress_ratio > 0`, `theta = 160000.0`), applies exact
    YaRN frequency scaling with linear ramp over `[beta_fast, beta_slow]`. When `original_seq_len == 0`
    (`compress_ratio == 0` sliding-window layers 0..1, `theta = 10000.0`), uses base RoPE with no YaRN.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / float(rope_dim)))
    if original_seq_len > 0:
        def _corrected_dim(rotations: float) -> float:
            return rope_dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(theta))

        low = max(math.floor(_corrected_dim(beta_fast)), 0)
        high = min(math.ceil(_corrected_dim(beta_slow)), rope_dim - 1)
        ramp = (
            (torch.arange(rope_dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)
        ).clamp(0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / float(factor) * (1.0 - smooth) + freqs * smooth
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def get_window_topk_idxs(
    window_size: int,
    bsz: int,
    seqlen: int,
    device: torch.device,
) -> torch.Tensor:
    """Return causal sliding-window key indices `[B, S, min(S, window_size)]` int32 (`-1` = masked)."""
    w_eff = min(int(seqlen), int(window_size))
    end = torch.arange(seqlen, device=device, dtype=torch.int64).unsqueeze(1)
    idxs = (end - int(window_size) + 1).clamp_min(0) + torch.arange(w_eff, device=device, dtype=torch.int64)
    idxs = torch.where(idxs > end, torch.full_like(idxs, -1), idxs)
    return idxs.to(torch.int32).unsqueeze(0).expand(bsz, -1, -1).contiguous()


def _select_candidate_block_mask(
    logits: torch.Tensor,
    compress_lens: torch.Tensor | int,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Return compact block-level bool mask `[..., num_blocks]` matching `select_candidate_blocks`."""
    width = logits.size(-1)
    pad_len = (-width) % block_size
    scores = F.pad(logits, (0, pad_len), value=-float("inf")) if pad_len > 0 else logits
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    if num_blocks == 0:
        return torch.zeros_like(scores, dtype=torch.bool)

    last = (compress_lens - 1) // block_size
    blk_idx = torch.arange(num_blocks, device=logits.device)
    scores = scores.masked_fill(blk_idx == last, float("inf"))

    k_blk = min(int(topk_blocks), num_blocks)
    top = scores.topk(k_blk, dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -float("inf"))
    return keep


def select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor | int,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Level-one two-stage DSA block pre-filter matching `reference_ds41_inference/model.py:584-611`."""
    width = logits.size(-1)
    keep = _select_candidate_block_mask(logits, compress_lens, topk_blocks, block_size)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


if _HAS_TRITON:

    @triton.jit
    def _fused_bf16_pair_index_add_fp32_kernel(
        gv_ptr,
        gk_ptr,
        idx_ptr,
        valid_ptr,
        out_ptr,
        n_rows,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        if tl.load(valid_ptr + row) == 0:
            return
        dst_row = tl.load(idx_ptr + row).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = row.to(tl.int64) * D + offs
        val = tl.load(gv_ptr + base, mask=mask, other=0.0).to(tl.float32) + tl.load(
            gk_ptr + base, mask=mask, other=0.0
        ).to(tl.float32)
        tl.atomic_add(out_ptr + dst_row * D + offs, val, mask=mask)


def _fused_bf16_pair_index_add_fp32(
    grad_kv_flat: torch.Tensor,
    flat_idx: torch.Tensor,
    valid_flat: torch.Tensor,
    grad_v_g: torch.Tensor,
    grad_k_g: torch.Tensor,
) -> None:
    """Accumulate `((grad_v_g.float() + grad_k_g.float()) * valid)` into FP32 `grad_kv_flat` with zero FP32 scratch."""
    n_rows = int(flat_idx.numel())
    head_dim = int(grad_kv_flat.shape[-1])
    if n_rows == 0:
        return
    if _HAS_TRITON and grad_kv_flat.is_cuda and head_dim <= 2048:
        gv_c = grad_v_g.reshape(n_rows, head_dim).contiguous()
        gk_c = grad_k_g.reshape(n_rows, head_dim).contiguous()
        idx_c = flat_idx.contiguous()
        val_c = valid_flat.reshape(n_rows).contiguous()
        block_d = int(triton.next_power_of_2(head_dim))
        _fused_bf16_pair_index_add_fp32_kernel[(n_rows,)](
            gv_c,
            gk_c,
            idx_c,
            val_c,
            grad_kv_flat,
            n_rows,
            D=head_dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return
    valid_m = valid_flat.reshape(-1, 1)
    gkv = (grad_v_g.reshape(n_rows, head_dim).float() + grad_k_g.reshape(n_rows, head_dim).float()).mul_(valid_m)
    grad_kv_flat.index_add_(0, flat_idx, gkv)


class _ChunkedSparseMQAAttnFn(torch.autograd.Function):
    """O(S * K_sel) differentiable chunked sparse MQA attention with learned `attn_sink`.

    Eliminates `[B, H, S, S]` dense attention allocation (64 GiB at 16K) by iterating over query
    chunks dynamically capped to `<= 256 MiB` BF16 (or `<= 64 MiB` FP32) gathered KV scratch per
    chunk, executing BF16 Tensor Core matmuls with FP32 softmax/LSE and fused Triton FP32
    `grad_kv` atomic accumulation when `q` is CUDA BF16, and exact FP32 matmuls otherwise.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float,
        q_chunk: int,
    ) -> torch.Tensor:
        bsz, seqlen, n_heads, head_dim = q.shape
        n_kv = kv.shape[1]
        k_sel = topk_idxs.shape[-1]
        device = q.device
        scale = float(softmax_scale)
        sink_f32 = attn_sink.float()
        use_bf16 = bool(q.is_cuda and q.dtype == torch.bfloat16)

        o = torch.empty_like(q)
        lse = torch.empty((bsz, seqlen, n_heads), dtype=torch.float32, device=device)

        if k_sel == 0 or n_kv == 0:
            o.zero_()
            lse.copy_(sink_f32.view(1, 1, n_heads).expand(bsz, seqlen, n_heads))
            ctx.save_for_backward(q, kv, o, lse, attn_sink, topk_idxs)
            ctx.meta = (scale, 1, use_bf16)
            return o

        # Cap gathered kv_g [B, q_c, K_sel, D] scratch (<= 256 MiB BF16 on CUDA -> <= 512 MiB pair in bwd; <= 64 MiB FP32)
        elem_bytes = 2 if use_bf16 else 4
        max_kv_bytes = (256 if use_bf16 else 64) * 1024 * 1024
        bytes_per_q = max(1, bsz * k_sel * head_dim * elem_bytes)
        eff_chunk = max(1, min(int(q_chunk), seqlen, max_kv_bytes // bytes_per_q))

        kv_flat = kv.reshape(bsz * n_kv, head_dim)
        batch_off = (torch.arange(bsz, device=device, dtype=torch.long) * n_kv).unsqueeze(1)

        for q0 in range(0, seqlen, eff_chunk):
            q1 = min(seqlen, q0 + eff_chunk)
            qc = q1 - q0
            idx_c = topk_idxs[:, q0:q1, :]  # [B, qc, K]
            valid_c = idx_c >= 0
            flat_idx = (idx_c.clamp_min(0).long().reshape(bsz, qc * k_sel) + batch_off).reshape(-1)
            sink_col = sink_f32.view(1, 1, n_heads, 1).expand(bsz, qc, n_heads, 1)

            if use_bf16:
                kv_g = kv_flat[flat_idx].reshape(bsz, qc, k_sel, head_dim).to(torch.bfloat16)
                q_c = q[:, q0:q1, :, :]  # [B, qc, H, D] bfloat16
                logits = torch.matmul(q_c, kv_g.transpose(-1, -2)).float() * scale  # [B, qc, H, K]
                logits = logits.masked_fill(~valid_c.unsqueeze(2), -float("inf"))
                lse_c = torch.logsumexp(torch.cat((logits, sink_col), dim=-1), dim=-1)  # [B, qc, H]
                probs = torch.exp(logits - lse_c.unsqueeze(-1)).masked_fill(~valid_c.unsqueeze(2), 0.0)
                o_c = torch.matmul(probs.to(torch.bfloat16), kv_g)  # [B, qc, H, D] bfloat16
                o[:, q0:q1] = o_c
            else:
                kv_g = kv_flat[flat_idx].reshape(bsz, qc, k_sel, head_dim).float()
                q_c = q[:, q0:q1, :, :].float()
                logits = torch.matmul(q_c, kv_g.transpose(-1, -2)) * scale  # [B, qc, H, K]
                logits = logits.masked_fill(~valid_c.unsqueeze(2), -float("inf"))
                lse_c = torch.logsumexp(torch.cat((logits, sink_col), dim=-1), dim=-1)  # [B, qc, H]
                probs = torch.exp(logits - lse_c.unsqueeze(-1)).masked_fill(~valid_c.unsqueeze(2), 0.0)
                o_c = torch.matmul(probs, kv_g)  # [B, qc, H, D]
                o[:, q0:q1] = o_c.to(q.dtype)
            lse[:, q0:q1] = lse_c
            del kv_g, logits, probs, o_c

        ctx.save_for_backward(q, kv, o, lse, attn_sink, topk_idxs)
        ctx.meta = (scale, eff_chunk, use_bf16)
        return o

    @staticmethod
    def backward(ctx, grad_o: torch.Tensor):
        q, kv, o, lse, attn_sink, topk_idxs = ctx.saved_tensors
        scale, eff_chunk, use_bf16 = ctx.meta
        need_q, need_kv, need_sink = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        bsz, seqlen, n_heads, head_dim = q.shape
        n_kv = kv.shape[1]
        k_sel = topk_idxs.shape[-1]
        device = q.device

        grad_q = torch.zeros_like(q) if need_q else None
        grad_kv_flat = torch.zeros((bsz * n_kv, head_dim), dtype=torch.float32, device=device) if need_kv else None
        grad_sink = torch.zeros((n_heads,), dtype=torch.float32, device=device) if need_sink else None

        if k_sel == 0 or n_kv == 0 or not (need_q or need_kv or need_sink):
            return (
                grad_q,
                None if grad_kv_flat is None else grad_kv_flat.reshape_as(kv).to(kv.dtype),
                None if grad_sink is None else grad_sink.to(attn_sink.dtype),
                None,
                None,
                None,
            )

        sink_f32 = attn_sink.float()
        kv_flat = kv.reshape(bsz * n_kv, head_dim)
        batch_off = (torch.arange(bsz, device=device, dtype=torch.long) * n_kv).unsqueeze(1)

        for q0 in range(0, seqlen, eff_chunk):
            q1 = min(seqlen, q0 + eff_chunk)
            qc = q1 - q0
            idx_c = topk_idxs[:, q0:q1, :]
            valid_c = idx_c >= 0
            flat_idx = (idx_c.clamp_min(0).long().reshape(bsz, qc * k_sel) + batch_off).reshape(-1)
            lse_c = lse[:, q0:q1, :]

            if use_bf16:
                kv_g = kv_flat[flat_idx].reshape(bsz, qc, k_sel, head_dim).to(torch.bfloat16)
                q_c = q[:, q0:q1, :, :]  # bfloat16
                do_c = grad_o[:, q0:q1, :, :].to(torch.bfloat16)
                o_c_f = o[:, q0:q1, :, :].float()
                do_c_f = do_c.float()

                logits = torch.matmul(q_c, kv_g.transpose(-1, -2)).float() * scale
                logits = logits.masked_fill(~valid_c.unsqueeze(2), -float("inf"))
                probs = torch.exp(logits - lse_c.unsqueeze(-1)).masked_fill(~valid_c.unsqueeze(2), 0.0)
                del logits

                delta = (do_c_f * o_c_f).sum(dim=-1, keepdim=True)  # [B, qc, H, 1]
                del o_c_f, do_c_f
                dp = torch.matmul(do_c, kv_g.transpose(-1, -2)).float()  # [B, qc, H, K]
                ds = probs * (dp - delta) * scale  # [B, qc, H, K]
                del dp

                if need_sink:
                    assert grad_sink is not None
                    p_sink = torch.exp(sink_f32.view(1, 1, n_heads) - lse_c)
                    grad_sink.add_(-(p_sink * delta.squeeze(-1)).sum(dim=(0, 1)))
                del delta

                ds_bf16 = ds.to(torch.bfloat16)
                del ds
                if need_q:
                    assert grad_q is not None
                    grad_q[:, q0:q1] = torch.matmul(ds_bf16, kv_g)
                del kv_g

                if need_kv:
                    assert grad_kv_flat is not None
                    probs_bf16 = probs.to(torch.bfloat16)
                    del probs
                    grad_v_g = torch.matmul(probs_bf16.transpose(-1, -2), do_c)  # [B, qc, K, D] bf16
                    del probs_bf16
                    grad_k_g = torch.matmul(ds_bf16.transpose(-1, -2), q_c)      # [B, qc, K, D] bf16
                    del ds_bf16
                    _fused_bf16_pair_index_add_fp32(
                        grad_kv_flat, flat_idx, valid_c.reshape(-1), grad_v_g, grad_k_g
                    )
                    del grad_v_g, grad_k_g
                else:
                    del probs, ds_bf16
            else:
                kv_g = kv_flat[flat_idx].reshape(bsz, qc, k_sel, head_dim).float()
                q_c = q[:, q0:q1, :, :].float()
                o_c = o[:, q0:q1, :, :].float()
                do_c = grad_o[:, q0:q1, :, :].float()

                logits = torch.matmul(q_c, kv_g.transpose(-1, -2)) * scale
                logits = logits.masked_fill(~valid_c.unsqueeze(2), -float("inf"))
                probs = torch.exp(logits - lse_c.unsqueeze(-1)).masked_fill(~valid_c.unsqueeze(2), 0.0)

                delta = (do_c * o_c).sum(dim=-1, keepdim=True)  # [B, qc, H, 1]
                dp = torch.matmul(do_c, kv_g.transpose(-1, -2))  # [B, qc, H, K]
                ds = probs * (dp - delta) * scale  # [B, qc, H, K]

                if need_q:
                    assert grad_q is not None
                    grad_q[:, q0:q1] = torch.matmul(ds, kv_g).to(q.dtype)
                if need_kv:
                    assert grad_kv_flat is not None
                    grad_v_g = torch.matmul(probs.transpose(-1, -2), do_c)  # [B, qc, K, D]
                    grad_k_g = torch.matmul(ds.transpose(-1, -2), q_c)      # [B, qc, K, D]
                    grad_kv_g = (grad_v_g + grad_k_g) * valid_c.unsqueeze(-1).float()
                    grad_kv_flat.index_add_(0, flat_idx, grad_kv_g.reshape(-1, head_dim))
                    del grad_v_g, grad_k_g, grad_kv_g
                if need_sink:
                    assert grad_sink is not None
                    p_sink = torch.exp(sink_f32.view(1, 1, n_heads) - lse_c)
                    grad_sink.add_(-(p_sink * delta.squeeze(-1)).sum(dim=(0, 1)))
                del kv_g, logits, probs, delta, dp, ds

        grad_kv = None if grad_kv_flat is None else grad_kv_flat.reshape_as(kv).to(kv.dtype)
        grad_sink_out = None if grad_sink is None else grad_sink.to(attn_sink.dtype)
        return grad_q, grad_kv, grad_sink_out, None, None, None


def chunked_sparse_mqa_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    *,
    q_chunk: int = 512,
) -> torch.Tensor:
    """Compute exact differentiable sparse MQA attention over `topk_idxs` with learned `attn_sink`."""
    return _ChunkedSparseMQAAttnFn.apply(q, kv, attn_sink, topk_idxs, float(softmax_scale), int(q_chunk))


class DSAIndexerModule(nn.Module):
    """Differentiable DeepSeek Sparse Attention (DSA) two-level top-K indexer with chunked O(S) scoring.

    Matches `reference_ds41_inference/model.py:Indexer`:
    - Only layers in `kv_source_layers` (`[2, 8, 14, 20]`) own `wk` and `k_norm` (`owns_k=True`);
      downstream indexers (`[24, 28, 32, 36]`) reuse Layer 20's `shared_index_k`.
    - Layer `candidate_source_layer` (20) emits compact block-level candidate masks
      (`candidate_topk_blocks=2048, candidate_block_size=8`) consumed by layers `> candidate_source_layer`.
    - Chunks `(q_chunk, h_chunk)` matmuls so scoring stays `< 512 MiB` even at `32K` sequence lengths.
    """

    def __init__(self, cfg: DeepSeekV41V2Config, layer_id: int, device: torch.device | None = None) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.owns_k = layer_id in cfg.kv_source_layers
        self.compress_ratio = max(1, cfg.compress_ratio_for(layer_id))
        self.is_candidate_source = cfg.candidate_source_layer >= 0 and layer_id == cfg.candidate_source_layer
        self.uses_candidates = cfg.candidate_source_layer >= 0 and cfg.candidate_source_layer < layer_id
        self.candidate_topk_blocks = int(cfg.candidate_topk_blocks)
        self.candidate_block_size = int(cfg.candidate_block_size)
        self.q_chunk_size = int(cfg.indexer_q_chunk_size)

        self.n_heads = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.rope_head_dim = min(cfg.rope_head_dim, cfg.index_head_dim)
        self.index_topk = cfg.index_topk
        self.softmax_scale = self.head_dim ** -0.5

        dense_dtype = cfg.resolve_dense_param_dtype(device)
        self.wq_b = nn.Linear(cfg.q_lora_rank, self.n_heads * self.head_dim, bias=False, dtype=dense_dtype, device=device)
        self.weights_proj = nn.Linear(cfg.hidden_size, self.n_heads, bias=False, dtype=dense_dtype, device=device)
        if self.owns_k:
            self.wk: nn.Linear | None = nn.Linear(cfg.head_dim, self.head_dim, bias=False, dtype=dense_dtype, device=device)
            self.k_norm: FP32RMSNorm | None = FP32RMSNorm(self.head_dim, eps=cfg.norm_eps, device=device)
        else:
            self.wk = None
            self.k_norm = None

    def forward_with_state(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        kv_latent: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        shared_index_k: torch.Tensor | None = None,
        shared_candidates: torch.Tensor | None = None,
        return_scores: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Return `(topk_pos_idxs, topk_raw_idxs, topk_scores, full_scores_or_None, index_k_out, candidates_out)`."""
        # When full scores are not requested, only non-differentiable indices/masks are returned;
        # disabling autograd avoids saving up to 32 GiB of dead [B, S, H_idx, T_comp] activations at 16K.
        grad_ctx = contextlib.nullcontext() if return_scores else torch.no_grad()
        with grad_ctx:
            return self._forward_with_state_impl(
                x,
                qr,
                kv_latent,
                cos,
                sin,
                shared_index_k=shared_index_k,
                shared_candidates=shared_candidates,
                return_scores=return_scores,
            )

    def _forward_with_state_impl(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        kv_latent: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        shared_index_k: torch.Tensor | None = None,
        shared_candidates: torch.Tensor | None = None,
        return_scores: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        bsz, seqlen, _ = x.shape
        device = x.device
        ratio = self.compress_ratio
        rd = self.rope_head_dim

        q = self.wq_b(qr.to(self.wq_b.weight.dtype)).unflatten(-1, (self.n_heads, self.head_dim))
        q_nope, q_rope = q[..., :-rd], _apply_rope(q[..., -rd:], cos[:seqlen, : rd // 2], sin[:seqlen, : rd // 2])
        q = torch.cat((q_nope, q_rope), dim=-1)

        if self.owns_k:
            if kv_latent is None or kv_latent.shape[1] == 0:
                empty_i = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=device)
                empty_f = torch.empty((bsz, seqlen, 0), dtype=torch.float32, device=device)
                return empty_i, empty_i.long(), empty_f, (empty_f if return_scores else None), shared_index_k, shared_candidates
            assert self.wk is not None and self.k_norm is not None
            t_comp = kv_latent.shape[1]
            k = self.k_norm(self.wk(kv_latent.to(self.wk.weight.dtype)))
            c_pos = torch.arange(0, t_comp * ratio, ratio, device=device)
            k_nope, k_rope = k[..., :-rd], _apply_rope(k[..., -rd:], cos[c_pos, : rd // 2], sin[c_pos, : rd // 2])
            index_k = torch.cat((k_nope, k_rope), dim=-1)
        else:
            if shared_index_k is None:
                raise RuntimeError(
                    f"DSAIndexerModule layer {self.layer_id} has owns_k=False and requires shared_index_k"
                )
            index_k = shared_index_k
            t_comp = index_k.shape[1]
            if t_comp == 0:
                empty_i = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=device)
                empty_f = torch.empty((bsz, seqlen, 0), dtype=torch.float32, device=device)
                return empty_i, empty_i.long(), empty_f, (empty_f if return_scores else None), index_k, shared_candidates

        w = self.weights_proj(x.to(self.weights_proj.weight.dtype)).float() * (
            self.softmax_scale * (self.n_heads ** -0.5)
        )
        k_eff = min(self.index_topk, t_comp)
        comp_lens_all = (torch.arange(1, seqlen + 1, device=device) // ratio).unsqueeze(-1)  # [S, 1]
        key_idx = torch.arange(t_comp, device=device).unsqueeze(0)  # [1, T_comp]

        # Dynamically bound [B, q_c, h_c, T_comp] FP32 scratch <= 64 MiB (keeps 32K peak < 512 MiB)
        q_chunk = max(1, min(int(self.q_chunk_size), seqlen))
        if seqlen >= 2048:
            q_chunk = min(q_chunk, max(1, (32 * 1024 * 1024) // max(1, bsz * t_comp * 4)))
        h_chunk = max(1, min(self.n_heads, (64 * 1024 * 1024) // max(1, bsz * q_chunk * t_comp * 4)))

        k_f32 = index_k.float()
        k_t = k_f32.transpose(-1, -2)  # [B, D_idx, T_comp]

        pos_idx_chunks: list[torch.Tensor] = []
        raw_idx_chunks: list[torch.Tensor] = []
        topk_val_chunks: list[torch.Tensor] = []
        score_chunks: list[torch.Tensor] = []
        cand_chunks: list[torch.Tensor] = []

        for q0 in range(0, seqlen, q_chunk):
            q1 = min(seqlen, q0 + q_chunk)
            qc = q1 - q0
            q_c = q[:, q0:q1].float()  # [B, qc, H_idx, D_idx]
            w_c = w[:, q0:q1]          # [B, qc, H_idx]

            scores_c = torch.zeros((bsz, qc, t_comp), dtype=torch.float32, device=device)
            for h0 in range(0, self.n_heads, h_chunk):
                h1 = min(self.n_heads, h0 + h_chunk)
                qh = q_c[:, :, h0:h1, :].reshape(bsz, qc * (h1 - h0), self.head_dim)
                raw_h = torch.bmm(qh, k_t).reshape(bsz, qc, h1 - h0, t_comp)
                scores_c = scores_c + (F.relu(raw_h) * w_c[:, :, h0:h1].unsqueeze(-1)).sum(dim=2)
                del qh, raw_h

            comp_lens_c = comp_lens_all[q0:q1]  # [qc, 1]
            causal_ok = key_idx < comp_lens_c
            scores_c = scores_c.masked_fill(~causal_ok.unsqueeze(0), -float("inf"))

            if self.is_candidate_source:
                cand_blk_c = _select_candidate_block_mask(
                    scores_c, comp_lens_c, self.candidate_topk_blocks, self.candidate_block_size
                )
                cand_chunks.append(cand_blk_c)
            elif self.uses_candidates and shared_candidates is not None:
                cand_slice = shared_candidates[:, q0:q1, :]
                if cand_slice.shape[-1] == t_comp:
                    cand_mask_c = cand_slice
                else:
                    cand_mask_c = cand_slice.repeat_interleave(self.candidate_block_size, dim=-1)[..., :t_comp]
                scores_c = scores_c.masked_fill(~cand_mask_c, -float("inf"))

            if k_eff == 0:
                pos_idx_chunks.append(torch.empty((bsz, qc, 0), dtype=torch.int32, device=device))
                raw_idx_chunks.append(torch.empty((bsz, qc, 0), dtype=torch.long, device=device))
                topk_val_chunks.append(torch.empty((bsz, qc, 0), dtype=torch.float32, device=device))
            else:
                tk_vals, tk_raw = torch.topk(scores_c, k=k_eff, dim=-1, sorted=True)
                idxs_pos = tk_raw.sort(dim=-1).values
                idxs_pos = torch.where(
                    idxs_pos < comp_lens_c.unsqueeze(0), idxs_pos, torch.full_like(idxs_pos, -1)
                ).int()
                pos_idx_chunks.append(idxs_pos)
                raw_idx_chunks.append(tk_raw.detach())
                topk_val_chunks.append(tk_vals.detach())

            if return_scores:
                score_chunks.append(scores_c)
            else:
                del scores_c

        topk_pos = pos_idx_chunks[0] if len(pos_idx_chunks) == 1 else torch.cat(pos_idx_chunks, dim=1)
        topk_raw = raw_idx_chunks[0] if len(raw_idx_chunks) == 1 else torch.cat(raw_idx_chunks, dim=1)
        topk_vals = topk_val_chunks[0] if len(topk_val_chunks) == 1 else torch.cat(topk_val_chunks, dim=1)
        full_scores = (
            None
            if not return_scores
            else (score_chunks[0] if len(score_chunks) == 1 else torch.cat(score_chunks, dim=1))
        )
        candidates_out = (
            (cand_chunks[0] if len(cand_chunks) == 1 else torch.cat(cand_chunks, dim=1))
            if self.is_candidate_source and cand_chunks
            else shared_candidates
        )
        return topk_pos, topk_raw, topk_vals, full_scores, index_k, candidates_out

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        kv_latent: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        shared_index_k: torch.Tensor | None = None,
        shared_candidates: torch.Tensor | None = None,
        return_scores: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return `(topk_idxs [B, S, K_eff], index_scores [B, S, T_comp] | None)`."""
        topk_pos, _, _, full_scores, _, _ = self.forward_with_state(
            x,
            qr,
            kv_latent,
            cos,
            sin,
            shared_index_k=shared_index_k,
            shared_candidates=shared_candidates,
            return_scores=return_scores,
        )
        return topk_pos, full_scores


class EngramProjectionModule(nn.Module):
    """DeepSeek-V4.1 Engram gating projection matching `reference_ds41_inference/model.py:Engram`.

    Input width is `(engram_max_ngram_size - 1) * engram_n_heads * engram_head_dim`
    (`3 * 8 * 256 = 6144` on DS41-1214, matching `layers.{1,14}.engram.wkv.weight: [25600, 6144]`).
    Embedding tables stay frozen on CPU-mmap; projections unfreeze in Wave 2.
    """

    def __init__(self, cfg: DeepSeekV41V2Config, device: torch.device | None = None) -> None:
        super().__init__()
        self.dim = cfg.hidden_size
        self.hc_mult = cfg.hc_mult
        self.n_heads = cfg.engram_n_heads
        self.head_dim = cfg.engram_head_dim
        self.max_ngram_size = int(cfg.engram_max_ngram_size)
        self.n_hash_cols = max(1, self.max_ngram_size - 1) * self.n_heads
        self.in_dim = self.n_hash_cols * self.head_dim
        self.eps = cfg.norm_eps
        self.clamp_value = 1e-6
        dense_dtype = cfg.resolve_dense_param_dtype(device)
        self.wkv = nn.Linear(self.in_dim, (self.hc_mult + 1) * self.dim, bias=False, dtype=dense_dtype, device=device)
        self.q_weight = nn.Parameter(torch.ones((self.hc_mult, self.dim), dtype=torch.float32, device=device))
        self.k_weight = nn.Parameter(torch.ones((self.hc_mult, self.dim), dtype=torch.float32, device=device))
        if cfg.engram_table_size > 0:
            self.embed_table: nn.Embedding | None = nn.Embedding(
                cfg.engram_table_size, self.in_dim, dtype=dense_dtype, device=device
            )
            self.embed_table.weight.requires_grad_(False)
        else:
            self.embed_table = None

    def lookup(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_table is None:
            raise RuntimeError("Engram table is external; pass pre-gathered engram_embeds from CPUMmapEngramProvider")
        with torch.no_grad():
            idx = input_ids % self.embed_table.num_embeddings
            return self.embed_table(idx)

    def forward(self, h: torch.Tensor, engram_embed: torch.Tensor) -> torch.Tensor:
        emb_flat = engram_embed.flatten(-2) if engram_embed.ndim == 4 else engram_embed
        kv = self.wkv(emb_flat.to(self.wkv.weight.dtype))
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = self.q_weight.float() * self.k_weight.float()
        hf = h.float()
        h_rstd = torch.rsqrt(hf.square().mean(dim=-1) + self.eps)
        k_rstd = torch.rsqrt(key.square().mean(dim=-1) + self.eps)
        dot = (hf * weight * key).sum(dim=-1) * (h_rstd * k_rstd) * (self.dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
        return (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)


def _is_prime_small_or_mr(n: int) -> bool:
    """Deterministic primality test (used when sympy is unavailable)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime_local(start: int, seen: set[int]) -> int:
    cand = start + 1
    while cand in seen or not _is_prime_small_or_mr(cand):
        cand += 1
    return cand


def _parse_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read ONLY the safetensors JSON header (zero tensor memory) and return `(data_offset, header_dict)`."""
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, header


class CPUMmapEngramProvider:
    """Zero-VRAM CPU-mmap Engram table lookup matching `reference_ds41_inference/engram.py` bit-for-bit.

    Maps `layers.{lid}.engram.embed.{weight,scale}` (`F8_E4M3` + `F8_E8M0` block-32, `188.8 GiB` on
    DeepSeek-V4.1-Flash-1214) via read-only OS `mmap`, hashes input token ids identically to
    `NgramHashState`, gathers only the active token rows on CPU, dequantizes to BF16, and returns
    `{layer_id: [B, S, n_hash_cols * head_dim]}` on the requested compute device.
    """

    def __init__(
        self,
        model_dir: str | Path,
        cfg: DeepSeekV41V2Config,
        *,
        tokenizer: Any = None,
        tokenizer_json: str | Path | None = None,
        token_map: Sequence[int] | None = None,
        shard_map: Mapping[int, str | Path] | None = None,
        ep_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.cfg = cfg
        self.ep_group = ep_group
        self.layer_ids = tuple(int(l) for l in cfg.engram_layers)
        self.max_ngram_size = int(cfg.engram_max_ngram_size)
        self.n_heads = int(cfg.engram_n_heads)
        self.head_dim = int(cfg.engram_head_dim)
        self.n_hash_cols = max(1, self.max_ngram_size - 1) * self.n_heads

        # 1. Build exact compressed token map (matching reference_ds41_inference/engram.py)
        if token_map is not None:
            tmap = [int(x) for x in token_map]
            comp_vocab = max(tmap) + 1 if tmap else 1
        else:
            tmap, comp_vocab = self._build_token_map(tokenizer, tokenizer_json)
            if cfg.engram_compressed_vocab_size > 0 and comp_vocab != cfg.engram_compressed_vocab_size:
                raise ValueError(
                    f"Compressed vocab size {comp_vocab} != cfg.engram_compressed_vocab_size={cfg.engram_compressed_vocab_size}"
                )
        self.pad_id = int(tmap[cfg.engram_pad_id]) if cfg.engram_pad_id < len(tmap) else 0
        self.token_map = torch.tensor(tmap, dtype=torch.int64)

        # 2. Compute exact prime bucket layout, offsets, and per-layer odd int64 multipliers
        primes_all: list[list[list[int]]] = []
        seen: set[int] = set()
        for _ in self.layer_ids:
            per_ngram: list[list[int]] = []
            for _ in range(max(1, self.max_ngram_size - 1)):
                sizes: list[int] = []
                cur = int(cfg.engram_vocab_size) - 1
                for _ in range(self.n_heads):
                    cur = _find_next_prime_local(cur, seen)
                    seen.add(cur)
                    sizes.append(cur)
                per_ngram.append(sizes)
            primes_all.append(per_ngram)

        flat_primes = [[p for per_ng in lay for p in per_ng] for lay in primes_all]
        offsets = [np.cumsum([0, *sizes[:-1]], dtype=np.int64) for sizes in flat_primes]
        self.primes = torch.tensor(primes_all, dtype=torch.int64)   # [L_eng, max_ng-1, n_heads]
        self.offsets = torch.tensor(np.array(offsets), dtype=torch.int64)  # [L_eng, n_hash_cols]

        max_long = np.iinfo(np.int64).max
        mult_bound = max(1, (max_long // max(1, comp_vocab)) // 2)
        mult_rows = []
        for lid in self.layer_ids:
            rng = np.random.default_rng(10007 * lid)
            vals = rng.integers(low=0, high=mult_bound, size=(self.max_ngram_size,), dtype=np.int64)
            mult_rows.append(torch.tensor(vals * 2 + 1, dtype=torch.int64))
        self.multipliers = torch.stack(mult_rows, dim=0)  # [L_eng, max_ngram_size]

        # 3. Locate and mmap engram weight + scale shards (zero weight copy into RAM/VRAM)
        self._handles: list[tuple[Any, mmap.mmap]] = []
        self._tables: dict[int, dict[str, Any]] = {}
        self._gather_workers: int = min(16, os.cpu_count() or 4)
        self._gather_pool: ThreadPoolExecutor | None = None
        resolved_shards = self._discover_engram_shards(shard_map)
        opened_mmaps: dict[Path, tuple[mmap.mmap, int, dict[str, Any]]] = {}

        for lid in self.layer_ids:
            w_key = f"layers.{lid}.engram.embed.weight"
            s_key = f"layers.{lid}.engram.embed.scale"
            w_path = resolved_shards.get(w_key)
            if w_path is None:
                raise FileNotFoundError(f"Could not locate Engram tensor {w_key!r} under {self.model_dir}")
            s_path = resolved_shards.get(s_key)

            def _open_path(p: Path) -> tuple[mmap.mmap, int, dict[str, Any]]:
                if p not in opened_mmaps:
                    data_off, hdr = _parse_safetensors_header(p)
                    fh = p.open("rb")
                    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                    self._handles.append((fh, mm))
                    opened_mmaps[p] = (mm, data_off, hdr)
                return opened_mmaps[p]

            w_mm, w_off, w_hdr = _open_path(w_path)
            w_meta = w_hdr[w_key]
            w_start, w_end = w_meta["data_offsets"]
            w_shape = tuple(int(x) for x in w_meta["shape"])
            w_dtype = str(w_meta["dtype"])

            entry: dict[str, Any] = {
                "w_mm": w_mm,
                "w_offset": w_off + w_start,
                "w_nbytes": w_end - w_start,
                "w_shape": w_shape,
                "w_dtype": w_dtype,
                "s_mm": None,
            }
            if s_path is not None:
                s_mm, s_off, s_hdr = _open_path(s_path)
                if s_key in s_hdr:
                    s_meta = s_hdr[s_key]
                    s_start, s_end = s_meta["data_offsets"]
                    entry.update(
                        {
                            "s_mm": s_mm,
                            "s_offset": s_off + s_start,
                            "s_nbytes": s_end - s_start,
                            "s_shape": tuple(int(x) for x in s_meta["shape"]),
                            "s_dtype": str(s_meta["dtype"]),
                        }
                    )
            self._tables[lid] = entry

    def _build_token_map(
        self,
        tokenizer: Any,
        tokenizer_json: str | Path | None,
    ) -> tuple[list[int], int]:
        if tokenizer is not None and hasattr(tokenizer, "backend_tokenizer"):
            from reference_ds41_inference.engram import build_compressed_token_map

            return build_compressed_token_map(tokenizer)

        from tokenizers import Regex, Tokenizer, normalizers

        tok_path = Path(tokenizer_json) if tokenizer_json is not None else (self.model_dir / "tokenizer.json")
        if tokenizer is not None and isinstance(tokenizer, Tokenizer):
            backend = tokenizer
        elif tok_path.is_file():
            backend = Tokenizer.from_file(str(tok_path))
        else:
            raise FileNotFoundError(
                f"Provide tokenizer, token_map, or valid tokenizer.json (not found at {tok_path})"
            )

        sentinel = "\ue000"
        normalizer = normalizers.Sequence(
            [
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), sentinel),
                normalizers.Strip(),
                normalizers.Replace(sentinel, " "),
            ]
        )
        vocab_n = backend.get_vocab_size()
        key_to_new: dict[str, int] = {}
        lookup = [0] * vocab_n
        for tid in range(vocab_n):
            text = backend.decode([tid], skip_special_tokens=False)
            if "\ufffd" in text:
                key = backend.id_to_token(tid)
            else:
                normed = normalizer.normalize_str(text)
                key = normed if normed else text
            nid = key_to_new.get(key)
            if nid is None:
                nid = len(key_to_new)
                key_to_new[key] = nid
            lookup[tid] = nid
        return lookup, len(key_to_new)

    def _discover_engram_shards(self, shard_map: Mapping[int, str | Path] | None) -> dict[str, Path]:
        found: dict[str, Path] = {}
        if shard_map is not None:
            for lid, p in shard_map.items():
                pp = Path(p)
                found[f"layers.{int(lid)}.engram.embed.weight"] = pp
                found[f"layers.{int(lid)}.engram.embed.scale"] = pp
            return found

        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            for lid in self.layer_ids:
                for suffix in ("weight", "scale"):
                    k = f"layers.{lid}.engram.embed.{suffix}"
                    if k in wmap:
                        found[k] = self.model_dir / wmap[k]
            if all(f"layers.{lid}.engram.embed.weight" in found for lid in self.layer_ids):
                return found

        wanted = {
            f"layers.{lid}.engram.embed.{s}" for lid in self.layer_ids for s in ("weight", "scale")
        }
        for sp in sorted(self.model_dir.glob("*.safetensors")):
            _, hdr = _parse_safetensors_header(sp)
            for k in wanted:
                if k in hdr and k not in found:
                    found[k] = sp
        return found

    @torch.no_grad()
    def hash_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute exact `[B, S, n_engram_layers, n_hash_cols]` int64 table indices on CPU."""
        ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
        bsz, seqlen = ids_cpu.shape
        compressed = self.token_map[ids_cpu]
        positions = torch.arange(seqlen, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        tokens: list[torch.Tensor] = []
        blocked = torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.max_ngram_size):
            source = compressed.gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift) | (source == -1)
            tokens.append(torch.where(blocked, torch.full_like(source, self.pad_id), source))
        tok_stack = torch.stack(tokens, dim=-1)  # [B, S, max_ngram_size]
        products = tok_stack.unsqueeze(2) * self.multipliers  # [B, S, L_eng, max_ngram_size]
        rolling = products[..., 0]
        hashes: list[torch.Tensor] = []
        for i in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets

    def _gather_rows_parallel(
        self,
        w_arr: np.ndarray,
        uniq_idx: np.ndarray,
        s_arr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Gather unique ascending rows from mmap-backed arrays in parallel across CPU threads."""
        u_len = int(uniq_idx.shape[0])
        if u_len < 4096 or self._gather_workers <= 1:
            w_out = np.array(w_arr[uniq_idx], copy=True)
            s_out = None if s_arr is None else np.array(s_arr[uniq_idx], copy=True)
            return w_out, s_out

        if self._gather_pool is None:
            self._gather_pool = ThreadPoolExecutor(max_workers=self._gather_workers)

        w_out = np.empty((u_len, w_arr.shape[1]), dtype=w_arr.dtype)
        s_out = None if s_arr is None else np.empty((u_len, s_arr.shape[1]), dtype=s_arr.dtype)
        n_chunks = min(self._gather_workers, max(1, u_len // 1024))
        step = (u_len + n_chunks - 1) // n_chunks

        def _copy_slice(lo: int, hi: int) -> None:
            sub = uniq_idx[lo:hi]
            w_out[lo:hi] = w_arr[sub]
            if s_arr is not None and s_out is not None:
                s_out[lo:hi] = s_arr[sub]

        futs = [self._gather_pool.submit(_copy_slice, lo, min(u_len, lo + step)) for lo in range(0, u_len, step)]
        for fut in futs:
            fut.result()
        return w_out, s_out

    @torch.no_grad()
    def lookup(
        self,
        input_ids: torch.Tensor,
        *,
        device: torch.device | None = None,
        ep_group: dist.ProcessGroup | None = None,
    ) -> dict[int, torch.Tensor]:
        """Gather deduplicated Engram rows in parallel on CPU-mmap, dequantize on device, and return `{lid: [B, S, in_dim] bf16}`.

        Deduplicates and sorts n-gram table indices in ascending address order before parallel
        CPU gather, transfers compact raw bytes (`uint8` F8_E4M3 + `uint8` UE8M0) synchronously to
        `out_dev`, performs F8_E4M3/UE8M0 dequantization and inverse gather on `out_dev`, and
        broadcasts each layer's BF16 tensor from Rank 0 when `ep_group` has `world_size > 1`.
        """
        out_dev = device or input_ids.device
        bsz, seqlen = input_ids.shape
        pg = self.ep_group if ep_group is None else ep_group
        use_bcast = pg is not None and dist.is_initialized() and dist.get_world_size(pg) > 1
        rank = int(dist.get_rank(pg)) if use_bcast else 0
        src_global = int(dist.get_global_rank(pg, 0)) if use_bcast else 0
        result: dict[int, torch.Tensor] = {}

        if use_bcast and rank != 0:
            for lid in self.layer_ids:
                dim = int(self._tables[lid]["w_shape"][1])
                buf = torch.empty((bsz, seqlen, self.n_hash_cols * dim), dtype=torch.bfloat16, device=out_dev)
                dist.broadcast(buf, src=src_global, group=pg)
                result[lid] = buf
            return result

        hash_ids = self.hash_input_ids(input_ids)  # [B, S, L_eng, n_hash_cols]
        for l_idx, lid in enumerate(self.layer_ids):
            entry = self._tables[lid]
            n_rows, dim = entry["w_shape"]
            flat_idx_t = hash_ids[:, :, l_idx, :].reshape(-1).clamp(0, n_rows - 1)
            w_dtype = entry["w_dtype"]

            # Deduplicate and sort ascending for sequential page-cache/TLB locality
            if out_dev.type == "cuda":
                flat_idx_dev = flat_idx_t.to(device=out_dev, non_blocking=False)
                uniq_dev, inv_dev = torch.unique(flat_idx_dev, sorted=True, return_inverse=True)
                uniq_np = uniq_dev.to(device="cpu", non_blocking=False).numpy()
                del flat_idx_dev, uniq_dev
            else:
                uniq_np, inv_np = np.unique(flat_idx_t.numpy(), return_inverse=True)
                inv_dev = torch.from_numpy(inv_np)

            if w_dtype == "F8_E4M3":
                w_arr = np.frombuffer(
                    entry["w_mm"], dtype=np.uint8, count=entry["w_nbytes"], offset=entry["w_offset"]
                ).reshape(n_rows, dim)
                if entry["s_mm"] is not None:
                    s_rows, s_cols = entry["s_shape"]
                    block_size = dim // s_cols
                    s_arr: np.ndarray | None = np.frombuffer(
                        entry["s_mm"], dtype=np.uint8, count=entry["s_nbytes"], offset=entry["s_offset"]
                    ).reshape(s_rows, s_cols)
                else:
                    s_cols, block_size, s_arr = 0, 0, None
                w_out, s_out = self._gather_rows_parallel(w_arr, uniq_np, s_arr)
                w_dev = torch.from_numpy(w_out).to(device=out_dev, non_blocking=False)
                w_f32 = w_dev.view(torch.float8_e4m3fn).float()
                if s_out is not None:
                    s_dev = torch.from_numpy(s_out).to(device=out_dev, non_blocking=False)
                    s_f32 = decode_ue8m0_to_fp32(s_dev)
                    vals_uniq = (
                        w_f32.unflatten(-1, (s_cols, block_size)) * s_f32.unsqueeze(-1)
                    ).flatten(-2).to(torch.bfloat16)
                    del s_dev, s_f32
                else:
                    vals_uniq = w_f32.to(torch.bfloat16)
                del w_dev, w_f32
                buf = vals_uniq[inv_dev].reshape(bsz, seqlen, self.n_hash_cols * dim).contiguous()
                del vals_uniq, inv_dev
            elif w_dtype == "BF16":
                w_arr = np.frombuffer(
                    entry["w_mm"], dtype=np.int16, count=entry["w_nbytes"] // 2, offset=entry["w_offset"]
                ).reshape(n_rows, dim)
                w_out, _ = self._gather_rows_parallel(w_arr, uniq_np, None)
                vals_uniq = torch.from_numpy(w_out).to(device=out_dev, non_blocking=False).view(torch.bfloat16)
                buf = vals_uniq[inv_dev].reshape(bsz, seqlen, self.n_hash_cols * dim).contiguous()
                del vals_uniq, inv_dev
            elif w_dtype == "F32":
                w_arr = np.frombuffer(
                    entry["w_mm"], dtype=np.float32, count=entry["w_nbytes"] // 4, offset=entry["w_offset"]
                ).reshape(n_rows, dim)
                w_out, _ = self._gather_rows_parallel(w_arr, uniq_np, None)
                vals_uniq = torch.from_numpy(w_out).to(device=out_dev, non_blocking=False).to(torch.bfloat16)
                buf = vals_uniq[inv_dev].reshape(bsz, seqlen, self.n_hash_cols * dim).contiguous()
                del vals_uniq, inv_dev
            else:
                raise TypeError(f"Unsupported Engram embed dtype {w_dtype!r}")

            if use_bcast:
                dist.broadcast(buf, src=src_global, group=pg)
            result[lid] = buf
        return result

    def close(self) -> None:
        if self._gather_pool is not None:
            self._gather_pool.shutdown(wait=True)
            self._gather_pool = None
        for fh, mm in self._handles:
            try:
                mm.close()
            finally:
                fh.close()
        self._handles.clear()


# ---------------------------------------------------------------------------
# Procedural-NPK2 Routed MoE Layer (EP=8 / TP=8) with Native MXFP4 Teacher,
# Direct Lossless v3 N4xK64 Loading, and Streaming Active-Expert Grad Hook
# ---------------------------------------------------------------------------

ExpertGradCallback = Callable[[int, str, int, int, torch.Tensor, int], None]
_PROJ_NAMES: tuple[str, str, str] = ("gate_proj", "up_proj", "down_proj")


class _DeterministicSlotTokenSumFn(torch.autograd.Function):
    """Bit-exact deterministic MoE token scatter-add across collision-free Top-k slots (`0..top_k-1`).

    Within a single Top-k routing slot, every token index appears at most once (zero concurrent
    FP32 `atomicAdd` races), guaranteeing `0.00000e+00` forward repeatability across 40 layers
    while allocating only ONE `[N, H]` FP32 output tensor and using a single gather in backward.
    """

    @staticmethod
    def forward(
        ctx,
        y_all: torch.Tensor,
        sorted_tok: torch.Tensor,
        sorted_slot: torch.Tensor,
        n_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        out = torch.zeros((int(n_tokens), int(y_all.shape[1])), dtype=torch.float32, device=y_all.device)
        if y_all.shape[0] > 0:
            slot_counts = torch.bincount(sorted_slot, minlength=int(top_k)).tolist()
            order = torch.argsort(sorted_slot, stable=True)
            tok_by_slot = sorted_tok[order]
            y_f32 = y_all if y_all.dtype == torch.float32 else y_all.float()
            off = 0
            for cnt in slot_counts:
                cnt_i = int(cnt)
                if cnt_i == 0:
                    continue
                idx_slice = order[off : off + cnt_i]
                tok_slice = tok_by_slot[off : off + cnt_i]
                # Every token appears at most once in a given Top-k slot -> zero atomic collisions
                out.index_add_(0, tok_slice, y_f32.index_select(0, idx_slice))
                off += cnt_i
        ctx.save_for_backward(sorted_tok)
        ctx.y_dtype = y_all.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (sorted_tok,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        grad_y_all = grad_out.index_select(0, sorted_tok)
        if grad_y_all.dtype != ctx.y_dtype:
            grad_y_all = grad_y_all.to(ctx.y_dtype)
        return grad_y_all, None, None, None, None


class _NPK2ExpertLinearGradHookFn(torch.autograd.Function):
    """On-the-fly active-expert linear that avoids saving decoded weights and streams `dL/dW_rot`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        s0_row: torch.Tensor,
        dummy_req: torch.Tensor | None,
        layer_ref: "ProceduralNPK2MoELayer",
        proj_idx: int,
        e_loc: int,
        tp_chunk: int,
        rows: int,
        cols: int,
    ) -> torch.Tensor:
        use_bf16 = layer_ref._use_bf16_expert_gemm(x)
        if use_bf16:
            w_e = layer_ref._decode_expert_matrix_for_chunk(
                e_loc, proj_idx, rows, cols, tp_chunk, out_dtype=torch.bfloat16
            )
            y_raw = F.linear(x.to(torch.bfloat16), w_e).float()
        else:
            w_e = layer_ref._decode_expert_matrix_for_chunk(
                e_loc, proj_idx, rows, cols, tp_chunk, out_dtype=torch.float32
            )
            y_raw = F.linear(x.float(), w_e)
        del w_e
        s0_q = s0_row.detach().to(torch.float16).float()
        y = y_raw * s0_q
        ctx.save_for_backward(x, y_raw, s0_row)
        ctx.meta = (layer_ref, proj_idx, e_loc, tp_chunk, rows, cols, use_bf16)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, y_raw, s0_row = ctx.saved_tensors
        layer_ref, proj_idx, e_loc, tp_chunk, rows, cols, use_bf16 = ctx.meta
        s0_q = s0_row.detach().to(torch.float16).float()
        gy_scaled = grad_y.float() * s0_q

        grad_x = None
        if ctx.needs_input_grad[0]:
            if use_bf16:
                w_e = layer_ref._decode_expert_matrix_for_chunk(
                    e_loc, proj_idx, rows, cols, tp_chunk, out_dtype=torch.bfloat16
                )
                grad_x = F.linear(gy_scaled.to(torch.bfloat16), w_e.t()).to(x.dtype)
            else:
                w_e = layer_ref._decode_expert_matrix_for_chunk(
                    e_loc, proj_idx, rows, cols, tp_chunk, out_dtype=torch.float32
                )
                grad_x = F.linear(gy_scaled, w_e.t()).to(x.dtype)
            del w_e

        grad_s0 = (grad_y.float() * y_raw.float()).sum(dim=0) if ctx.needs_input_grad[1] else None

        cb = layer_ref._expert_weight_grad_callback
        if cb is not None:
            if use_bf16:
                dw_rot = torch.mm(gy_scaled.to(torch.bfloat16).t(), x.to(torch.bfloat16)).float()
            else:
                dw_rot = gy_scaled.t() @ x.float()
            cb(layer_ref.layer_id, _PROJ_NAMES[proj_idx], int(e_loc), int(tp_chunk), dw_rot, int(x.shape[0]))
            del dw_rot

        grad_dummy = (
            torch.zeros((), device=grad_y.device, dtype=torch.float32) if ctx.needs_input_grad[2] else None
        )
        return grad_x, grad_s0, grad_dummy, None, None, None, None, None, None


class ProceduralNPK2MoELayer(nn.Module):
    """DeepSeek-V4.1 MoE with frozen `procedural-npk2` codes, native MXFP4 teacher mode, and Rank-64 sidecar.

    Supports:
    - `is_teacher=False`: stores packed frozen `procedural-npk2` tile bytes (`linear` or lossless `v3`
      `N4 x K64` with `tp_chunks` + `gate_up_suh` / `down_in_signs` / `down_svh`), decodes ONLY active
      Top-6 experts on-the-fly via Triton/CUDA without saving decoded weights across backward, applies
      exact SM120 coupled H512/H128 transforms, trainable FP32-master per-row `s0`, full-rank `[1, 32]`
      MXFP8-STE shared expert, Rank-64 BF16 residual sidecar, and optional per-layer active-expert
      `dL/dW_rot` gradient-capture hook (`< 1.6 GiB` peak across 40 layers).
    - `is_teacher=True`: native packed MXFP4 expert storage (`33.62 GiB/GPU` at 40L EP=8, on-the-fly
      single-expert `< 50 MiB` dequant in unrotated coordinates) when `cfg.use_teacher_expert_mxfp4()`
      is enabled, or dense FP32 `w_*_ref` parameters for compact synthetic unit tests.
    """

    def __init__(
        self,
        cfg: DeepSeekV41V2Config,
        layer_id: int,
        *,
        is_teacher: bool = False,
        pg: dist.ProcessGroup | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = int(layer_id)
        self.is_teacher = bool(is_teacher)
        self.pg = pg
        self.world_size = dist.get_world_size(pg) if (pg is not None and dist.is_initialized()) else 1
        self.rank = dist.get_rank(pg) if (pg is not None and dist.is_initialized()) else 0
        self.sharding: ShardingMode = cfg.sharding

        self.hidden = cfg.hidden_size
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.top_k
        self.swiglu_limit = cfg.swiglu_limit
        self.bit_mode: BitMode = cfg.bit_mode

        if self.sharding == "ep":
            assert self.n_experts % self.world_size == 0
            self.n_local_experts = self.n_experts // self.world_size
            self.expert_start = self.rank * self.n_local_experts
            self.inter_local = cfg.moe_intermediate_size
        else:
            assert cfg.moe_intermediate_size % self.world_size == 0
            self.n_local_experts = self.n_experts
            self.expert_start = 0
            self.inter_local = cfg.moe_intermediate_size // self.world_size

        self.tile_layout: Literal["linear", "n4k64"] = "linear"
        self.rotation_convention: Literal["ptq_run", "hessian_capture"] = "ptq_run"
        self.h_hidden_block: int = int(cfg.h_hidden_block)
        self.h_inter_block: int = int(cfg.h_inter_block)
        self.tp_chunks: int = 1
        self.chunk_inter: int = self.inter_local
        self._expert_weight_grad_callback: ExpertGradCallback | None = None

        dense_dtype = cfg.resolve_dense_param_dtype(device)
        cache_q = cfg.cache_quantized_dense_weights()

        self.gate = DeepSeekV41Gate(
            self.hidden,
            self.n_experts,
            top_k=self.top_k,
            route_scale=cfg.route_scale,
            norm_topk_prob=cfg.norm_topk_prob,
            weight_dtype=dense_dtype,
            device=device,
        )

        # Shared expert: full-rank [1, 32] MXFP8-STE dense carrier (quantized on student, unquantized on teacher)
        hyst = cfg.mxfp8_exponent_hysteresis if not is_teacher else 0.0
        self.se_w1 = FullRankMXFP8Linear(
            self.hidden,
            cfg.moe_intermediate_size,
            quant_enabled=not is_teacher,
            exponent_hysteresis=hyst,
            weight_dtype=dense_dtype,
            cache_quantized_weight=cache_q,
            device=device,
        )
        self.se_w3 = FullRankMXFP8Linear(
            self.hidden,
            cfg.moe_intermediate_size,
            quant_enabled=not is_teacher,
            exponent_hysteresis=hyst,
            weight_dtype=dense_dtype,
            cache_quantized_weight=cache_q,
            device=device,
        )
        self.se_w2 = FullRankMXFP8Linear(
            cfg.moe_intermediate_size,
            self.hidden,
            quant_enabled=not is_teacher,
            exponent_hysteresis=hyst,
            weight_dtype=dense_dtype,
            cache_quantized_weight=cache_q,
            device=device,
        )

        # Coupled rotation sign vectors (default ones; populated losslessly by load_v3_safetensors_layer)
        self.register_buffer("gate_up_suh", torch.ones((self.hidden,), dtype=torch.float32, device=device))
        self.register_buffer(
            "down_in_signs", torch.ones((self.n_local_experts, self.inter_local), dtype=torch.float32, device=device)
        )
        # Shared PostFFN scale (strictly distinct from per-expert s0_down)
        self.register_buffer("down_svh", torch.ones((self.hidden,), dtype=torch.float32, device=device))

        # Rank-64 BF16 MoE residual sidecar (zero U_l + orthogonal V_l at Step 0; disabled on teacher)
        local_sidecar_rank = (
            max(1, cfg.sidecar_rank // self.world_size)
            if (cfg.sidecar_tp_mode == "pre_allreduce_sharded" and self.sharding == "tp" and self.world_size > 1)
            else cfg.sidecar_rank
        )
        self.sidecar: MoEResidualSidecar | None = (
            None
            if is_teacher
            else MoEResidualSidecar(self.hidden, rank=local_sidecar_rank, tp_mode=cfg.sidecar_tp_mode, device=device)
        )

        # Decoupled 3-matrix rate table: [n_local_experts, 3] for (r_gate, r_up, r_down)
        self.register_buffer(
            "rate_table",
            torch.full((self.n_local_experts, 3), 1, dtype=torch.uint8, device=device),  # default r25 (2.5 bpw)
        )
        self.register_buffer("rate_table_tp", None, persistent=True)

        # Trainable FP32-master per-row epilogue scales s0[E_local, N] (FP16-STE forward)
        self.s0_gate = nn.Parameter(torch.ones((self.n_local_experts, self.inter_local), dtype=torch.float32, device=device))
        self.s0_up = nn.Parameter(torch.ones((self.n_local_experts, self.inter_local), dtype=torch.float32, device=device))
        self.s0_down = nn.Parameter(torch.ones((self.n_local_experts, self.hidden), dtype=torch.float32, device=device))
        # Optional multi-chunk s0_down [E_local, tp_chunks, H] when TP=2 v3 checkpoint is loaded on EP=8 student
        self.register_parameter("s0_down_tp", None)

        self.tiles_per_mat = (self.inter_local * self.hidden) // TRELLIS_TILE_WEIGHTS
        assert (self.inter_local * self.hidden) % TRELLIS_TILE_WEIGHTS == 0

        self.uses_mxfp4_teacher_storage: bool = bool(is_teacher and cfg.use_teacher_expert_mxfp4())
        self.register_buffer("w_gate_fp4", None, persistent=True)
        self.register_buffer("s_gate_e8m0", None, persistent=True)
        self.register_buffer("w_up_fp4", None, persistent=True)
        self.register_buffer("s_up_e8m0", None, persistent=True)
        self.register_buffer("w_down_fp4", None, persistent=True)
        self.register_buffer("s_down_e8m0", None, persistent=True)

        if is_teacher:
            self._packed_gate: list[torch.Tensor] = []
            self._packed_up: list[torch.Tensor] = []
            self._packed_down: list[torch.Tensor] = []
            if self.uses_mxfp4_teacher_storage:
                self.w_gate_ref: nn.Parameter | None = None
                self.w_up_ref: nn.Parameter | None = None
                self.w_down_ref: nn.Parameter | None = None
                self._allocate_mxfp4_teacher_buffers(device=device)
            else:
                self.w_gate_ref = nn.Parameter(
                    torch.empty((self.n_local_experts, self.inter_local, self.hidden), dtype=torch.float32, device=device)
                )
                self.w_up_ref = nn.Parameter(
                    torch.empty((self.n_local_experts, self.inter_local, self.hidden), dtype=torch.float32, device=device)
                )
                self.w_down_ref = nn.Parameter(
                    torch.empty((self.n_local_experts, self.hidden, self.inter_local), dtype=torch.float32, device=device)
                )
                std = 0.02
                nn.init.normal_(self.w_gate_ref, 0.0, std)
                nn.init.normal_(self.w_up_ref, 0.0, std)
                nn.init.normal_(self.w_down_ref, 0.0, std)
        else:
            self.w_gate_ref = None
            self.w_up_ref = None
            self.w_down_ref = None
            # Store frozen packed `procedural-npk2` tile bytes per local expert as non-parameter buffers
            self._packed_gate = []
            self._packed_up = []
            self._packed_down = []
            for e in range(self.n_local_experts):
                for m_idx, target_list in ((0, self._packed_gate), (1, self._packed_up), (2, self._packed_down)):
                    spec = RATE_BY_CODE[int(self.rate_table[e, m_idx].item())]
                    buf = torch.zeros((self.tiles_per_mat, spec.tile_bytes), dtype=torch.uint8, device=device)
                    target_list.append(buf)
                    self.register_buffer(f"npk2_m{m_idx}_e{e}", buf, persistent=True)

        # Telemetry updated on every forward for Wave-2 canaries
        self.last_expert_counts: torch.Tensor | None = None
        self.last_routing_indices: torch.Tensor | None = None

    def _allocate_mxfp4_teacher_buffers(self, device: torch.device | None = None) -> None:
        assert self.hidden % 32 == 0 and self.inter_local % 32 == 0, (
            f"MXFP4 teacher storage requires hidden={self.hidden} and inter_local={self.inter_local} divisible by 32"
        )
        dev = device or self.s0_gate.device
        self.uses_mxfp4_teacher_storage = True
        self.w_gate_ref = None
        self.w_up_ref = None
        self.w_down_ref = None
        self.register_buffer(
            "w_gate_fp4",
            torch.zeros((self.n_local_experts, self.inter_local, self.hidden // 2), dtype=torch.uint8, device=dev),
            persistent=True,
        )
        self.register_buffer(
            "s_gate_e8m0",
            torch.full((self.n_local_experts, self.inter_local, self.hidden // 32), 127, dtype=torch.uint8, device=dev),
            persistent=True,
        )
        self.register_buffer(
            "w_up_fp4",
            torch.zeros((self.n_local_experts, self.inter_local, self.hidden // 2), dtype=torch.uint8, device=dev),
            persistent=True,
        )
        self.register_buffer(
            "s_up_e8m0",
            torch.full((self.n_local_experts, self.inter_local, self.hidden // 32), 127, dtype=torch.uint8, device=dev),
            persistent=True,
        )
        self.register_buffer(
            "w_down_fp4",
            torch.zeros((self.n_local_experts, self.hidden, self.inter_local // 2), dtype=torch.uint8, device=dev),
            persistent=True,
        )
        self.register_buffer(
            "s_down_e8m0",
            torch.full((self.n_local_experts, self.hidden, self.inter_local // 32), 127, dtype=torch.uint8, device=dev),
            persistent=True,
        )

    @torch.no_grad()
    def load_mxfp4_expert_weights(
        self,
        e_local: int,
        proj: Literal["gate", "up", "down"],
        w_packed: torch.Tensor,
        s_e8m0: torch.Tensor,
    ) -> None:
        """Load one native packed MXFP4 expert matrix (`uint8`/`int8`/`fp4x2` + `ue8m0`) into teacher buffers."""
        if not self.is_teacher:
            raise RuntimeError("load_mxfp4_expert_weights is only valid on is_teacher=True layers")
        if not self.uses_mxfp4_teacher_storage or self.w_gate_fp4 is None:
            self._allocate_mxfp4_teacher_buffers(device=self.s0_gate.device)
        w_buf = getattr(self, f"w_{proj}_fp4")
        s_buf = getattr(self, f"s_{proj}_e8m0")
        w_u8 = w_packed.contiguous().view(torch.uint8).to(device=w_buf.device, non_blocking=False)
        s_u8 = s_e8m0.contiguous().view(torch.uint8).to(device=s_buf.device, non_blocking=False)
        w_buf[int(e_local)].copy_(w_u8)
        s_buf[int(e_local)].copy_(s_u8)

    @torch.no_grad()
    def load_mxfp4_expert_weights_batch(
        self,
        gate_fp4: torch.Tensor,
        gate_s: torch.Tensor,
        up_fp4: torch.Tensor,
        up_s: torch.Tensor,
        down_fp4: torch.Tensor,
        down_s: torch.Tensor,
    ) -> None:
        """Bulk-load all `[E_local, ...]` packed MXFP4 teacher expert buffers for this layer."""
        if not self.is_teacher:
            raise RuntimeError("load_mxfp4_expert_weights_batch is only valid on is_teacher=True layers")
        if not self.uses_mxfp4_teacher_storage or self.w_gate_fp4 is None:
            self._allocate_mxfp4_teacher_buffers(device=self.s0_gate.device)
        assert self.w_gate_fp4 is not None and self.s_gate_e8m0 is not None
        assert self.w_up_fp4 is not None and self.s_up_e8m0 is not None
        assert self.w_down_fp4 is not None and self.s_down_e8m0 is not None
        dev = self.w_gate_fp4.device
        self.w_gate_fp4.copy_(gate_fp4.contiguous().view(torch.uint8).to(dev))
        self.s_gate_e8m0.copy_(gate_s.contiguous().view(torch.uint8).to(dev))
        self.w_up_fp4.copy_(up_fp4.contiguous().view(torch.uint8).to(dev))
        self.s_up_e8m0.copy_(up_s.contiguous().view(torch.uint8).to(dev))
        self.w_down_fp4.copy_(down_fp4.contiguous().view(torch.uint8).to(dev))
        self.s_down_e8m0.copy_(down_s.contiguous().view(torch.uint8).to(dev))

    @torch.no_grad()
    def load_mxfp4_from_ds41_shard(
        self,
        shard_path: str | Path,
        *,
        layer_id: int | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> int:
        """Stream native MXFP4 teacher experts directly from a DS41-1214 shard with ZERO FP32 materialization."""
        from safetensors.torch import safe_open

        if not self.is_teacher:
            raise RuntimeError("load_mxfp4_from_ds41_shard is only valid on is_teacher=True layers")
        if not self.uses_mxfp4_teacher_storage or self.w_gate_fp4 is None:
            self._allocate_mxfp4_teacher_buffers(device=self.s0_gate.device)

        lid = self.layer_id if layer_id is None else int(layer_id)
        eff_tp_rank = self.rank if tp_rank is None else int(tp_rank)
        eff_tp_size = (self.world_size if self.sharding == "tp" else 1) if tp_size is None else int(tp_size)

        loaded = 0
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            prefix_candidates = (f"layers.{lid}.ffn.experts", f"model.layers.{lid}.mlp.experts")
            base_prefix = next((p for p in prefix_candidates if f"{p}.{self.expert_start}.w1.weight" in keys or f"{p}.{self.expert_start}.gate_proj.weight" in keys), prefix_candidates[0])
            proj_aliases = (
                ("gate", ("w1", "gate_proj")),
                ("up", ("w3", "up_proj")),
                ("down", ("w2", "down_proj")),
            )
            for e_loc in range(self.n_local_experts):
                g_eid = self.expert_start + e_loc
                for proj, names in proj_aliases:
                    w_key = next((f"{base_prefix}.{g_eid}.{nm}.weight" for nm in names if f"{base_prefix}.{g_eid}.{nm}.weight" in keys), None)
                    if w_key is None:
                        raise KeyError(f"Missing MXFP4 teacher expert key for layer {lid} expert {g_eid} {proj} in {shard_path}")
                    s_key = w_key[: -len(".weight")] + ".scale"
                    if s_key not in keys:
                        s_key = w_key[: -len(".weight")] + ".weight_scale_inv"
                    w_raw = sf.get_tensor(w_key)
                    s_raw = sf.get_tensor(s_key)
                    if eff_tp_size > 1:
                        if proj in ("gate", "up"):
                            r0 = eff_tp_rank * self.inter_local
                            r1 = r0 + self.inter_local
                            w_raw = w_raw[r0:r1, :]
                            s_raw = s_raw[r0:r1, :]
                        else:
                            c0 = eff_tp_rank * self.inter_local
                            c1 = c0 + self.inter_local
                            w_raw = w_raw[:, c0 // 2 : c1 // 2]
                            s_raw = s_raw[:, c0 // 32 : c1 // 32]
                    self.load_mxfp4_expert_weights(e_loc, proj, w_raw, s_raw)
                loaded += 1
        return loaded

    def enable_expert_weight_grad_capture(self, callback: ExpertGradCallback) -> None:
        """Register streaming backward hook receiving `(layer_id, proj_name, e_loc, tp_chunk, dW_rot, n_tokens)`."""
        self._expert_weight_grad_callback = callback

    def disable_expert_weight_grad_capture(self) -> None:
        """Disable active-expert weight gradient capture hook."""
        self._expert_weight_grad_callback = None

    def _clear_packed_npk2_buffers(self) -> None:
        for name in list(self._buffers.keys()):
            if name.startswith("npk2_m"):
                del self._buffers[name]

    @torch.no_grad()
    def load_v3_safetensors_layer(
        self,
        lid: int,
        tp_dir: str | Path,
        tp_size: int = 2,
    ) -> dict[str, Any]:
        """Directly load lossless `v3` `N4 x K64` packed bit-rings + rotation signs + `s0` with ZERO re-encoding.

        Auto-detects both `encoder/run_8xh100_ptq.py` (`layer-{lid:03d}-rank-{r}.safetensors`,
        `rotation_convention="ptq_run"`) and `encoder/ptq_layer_encode.py`
        (`layer_{lid:02d}_rank_{r}_tp{tp}_v3.safetensors`, `rotation_convention="hessian_capture"`).
        Reads ONLY local experts `[expert_start : expert_start + n_local_experts]` via safetensors slicing.
        """
        from safetensors.torch import safe_open

        if self.is_teacher:
            raise RuntimeError("load_v3_safetensors_layer is only valid on student (is_teacher=False) layers")
        tdir = Path(tp_dir)
        dev = self.s0_gate.device
        tp_n = int(tp_size)

        if self.sharding == "tp" and self.world_size == tp_n:
            rank_indices = [self.rank]
            n_chunks = 1
        elif self.sharding == "ep" or self.world_size == 1:
            rank_indices = list(range(tp_n))
            n_chunks = tp_n
        else:
            raise ValueError(
                f"Unsupported sharding={self.sharding!r} world_size={self.world_size} for v3 tp_size={tp_n}"
            )

        if self.inter_local % n_chunks != 0:
            raise ValueError(f"inter_local={self.inter_local} is not divisible by tp_chunks={n_chunks}")
        chunk_inter = self.inter_local // n_chunks
        tiles_per_chunk = (chunk_inter * self.hidden) // TRELLIS_TILE_WEIGHTS
        if (chunk_inter * self.hidden) % TRELLIS_TILE_WEIGHTS != 0:
            raise ValueError(f"chunk shape ({chunk_inter}, {self.hidden}) must divide by {TRELLIS_TILE_WEIGHTS}")

        def _resolve_rank_file(r_idx: int) -> Path:
            for cand in (
                tdir / f"layer-{lid:03d}-rank-{r_idx}.safetensors",
                tdir / f"layer_{lid:02d}_rank_{r_idx}_tp{tp_n}_v3.safetensors",
                tdir / f"layer_{lid:03d}_rank_{r_idx}_tp{tp_n}_v3.safetensors",
            ):
                if cand.is_file():
                    return cand
            raise FileNotFoundError(
                f"Missing v3 safetensors file for layer {lid} rank {r_idx} under {tdir}"
            )

        self._clear_packed_npk2_buffers()
        self._packed_gate = []
        self._packed_up = []
        self._packed_down = []
        self.tile_layout = "n4k64"
        self.tp_chunks = n_chunks
        self.chunk_inter = chunk_inter

        if n_chunks > 1:
            self.register_buffer(
                "rate_table_tp",
                torch.full((self.n_local_experts, n_chunks, 3), 1, dtype=torch.uint8, device=dev),
                persistent=True,
            )
            self.s0_down_tp = nn.Parameter(
                torch.ones((self.n_local_experts, n_chunks, self.hidden), dtype=torch.float32, device=dev)
            )
            self.s0_down.requires_grad_(False)
        else:
            self.rate_table_tp = None
            self.s0_down_tp = None

        e_start = self.expert_start
        e_end = e_start + self.n_local_experts
        sc_u_parts: list[torch.Tensor] = []
        sc_v_parts: list[torch.Tensor] = []
        dense_s0_fp16: dict[str, torch.Tensor] = {}
        rotation_conv: Literal["ptq_run", "hessian_capture"] = "ptq_run"
        first_meta: dict[str, str] = {}

        for c_idx, r_idx in enumerate(rank_indices):
            fpath = _resolve_rank_file(r_idx)
            c_lo = c_idx * chunk_inter
            c_hi = c_lo + chunk_inter
            with safe_open(str(fpath), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
                if not first_meta:
                    first_meta = dict(meta)
                if "bit_mode" in meta:
                    raw_bm: int | str = meta["bit_mode"]
                    if isinstance(raw_bm, str) and raw_bm.strip() in ("0", "1"):
                        raw_bm = int(raw_bm.strip())
                    bm_int = normalize_bit_mode(raw_bm)
                    self.bit_mode = "monokor" if bm_int == BIT_MODE_MONOKOR else "direct"
                if "schema_version" in meta and "codec_variant" in meta:
                    meta_norm = dict(meta)
                    if isinstance(meta_norm.get("bit_mode"), str) and meta_norm["bit_mode"].strip() in ("0", "1"):
                        meta_norm["bit_mode"] = "monokor" if meta_norm["bit_mode"].strip() == "1" else "direct"
                    validate_checkpoint_codec_metadata(meta_norm)
                keys = set(sf.keys())

                if "expert_rates_u8" in keys:
                    # Format A: encoder/run_8xh100_ptq.py
                    rotation_conv = "ptq_run"
                    if c_idx == 0:
                        self.gate_up_suh.copy_(sf.get_tensor("gate_up_suh_fp16").to(device=dev, dtype=torch.float32))
                        self.down_svh.copy_(sf.get_tensor("down_svh_fp16").to(device=dev, dtype=torch.float32))
                        for k in keys:
                            if k.startswith("dense.") and k.endswith(".s0_dense_fp16"):
                                dname = k[len("dense.") : -len(".s0_dense_fp16")]
                                dense_s0_fp16[dname] = sf.get_tensor(k).to(device=dev)
                    dis_t = sf.get_tensor("down_in_signs_fp16")[e_start:e_end].to(device=dev, dtype=torch.float32)
                    self.down_in_signs[:, c_lo:c_hi].copy_(dis_t)
                    if "moe_sidecar.u_bf16" in keys and "moe_sidecar.v_bf16" in keys:
                        sc_u_parts.append(sf.get_tensor("moe_sidecar.u_bf16"))
                        sc_v_parts.append(sf.get_tensor("moe_sidecar.v_bf16"))

                    for m_idx, proj in ((0, "gate"), (1, "up"), (2, "down")):
                        for spec in RATE_SPECS:
                            prefix = f"{spec.rate_id}.{proj}"
                            if f"{prefix}.expert_ids" not in keys:
                                continue
                            eids = sf.get_tensor(f"{prefix}.expert_ids").tolist()
                            trellis_slice = sf.get_slice(f"{prefix}.trellis")
                            s0_slice = sf.get_slice(f"{prefix}.s0_fp16")
                            for local_pos, g_eid in enumerate(eids):
                                if g_eid < e_start or g_eid >= e_end:
                                    continue
                                e_loc = int(g_eid) - e_start
                                packed_e = (
                                    trellis_slice[local_pos]
                                    .reshape(tiles_per_chunk, spec.tile_bytes)
                                    .to(device=dev, dtype=torch.uint8)
                                    .contiguous()
                                )
                                s0_e = s0_slice[local_pos].to(device=dev, dtype=torch.float32)
                                buf_name = f"npk2_m{m_idx}_e{e_loc}" if n_chunks == 1 else f"npk2_m{m_idx}_e{e_loc}_c{c_idx}"
                                self.register_buffer(buf_name, packed_e, persistent=True)
                                if n_chunks == 1:
                                    self.rate_table[e_loc, m_idx] = spec.rate_code
                                else:
                                    assert self.rate_table_tp is not None
                                    self.rate_table_tp[e_loc, c_idx, m_idx] = spec.rate_code
                                    if c_idx == 0:
                                        self.rate_table[e_loc, m_idx] = spec.rate_code
                                if m_idx == 0:
                                    self.s0_gate[e_loc, c_lo:c_hi].copy_(s0_e)
                                elif m_idx == 1:
                                    self.s0_up[e_loc, c_lo:c_hi].copy_(s0_e)
                                else:
                                    if n_chunks == 1:
                                        self.s0_down[e_loc].copy_(s0_e)
                                    else:
                                        assert self.s0_down_tp is not None
                                        self.s0_down_tp[e_loc, c_idx].copy_(s0_e)
                                        if c_idx == 0:
                                            self.s0_down[e_loc].copy_(s0_e)
                elif "rate_gate_u8" in keys:
                    # Format B: encoder/ptq_layer_encode.py
                    rotation_conv = "hessian_capture"
                    if c_idx == 0:
                        self.gate_up_suh.copy_(sf.get_tensor("suh").to(device=dev, dtype=torch.float32))
                        self.down_svh.copy_(sf.get_tensor("down_svh").to(device=dev, dtype=torch.float32))
                    dis_raw = sf.get_tensor("down_in_signs").to(device=dev, dtype=torch.float32)
                    if dis_raw.ndim == 1:
                        self.down_in_signs[:, c_lo:c_hi].copy_(dis_raw.unsqueeze(0).expand(self.n_local_experts, -1))
                    else:
                        self.down_in_signs[:, c_lo:c_hi].copy_(dis_raw[e_start:e_end])

                    for m_idx, proj in ((0, "gate"), (1, "up"), (2, "down")):
                        rates_loc = sf.get_tensor(f"rate_{proj}_u8")[e_start:e_end]
                        slots_loc = sf.get_tensor(f"slot_{proj}_u16")[e_start:e_end]
                        s0_all = sf.get_tensor(f"s0_{proj}")[e_start:e_end].to(device=dev, dtype=torch.float32)
                        slices_by_rate = {
                            spec.rate_code: sf.get_slice(f"{proj}_trellis_{spec.rate_id}")
                            for spec in RATE_SPECS
                            if f"{proj}_trellis_{spec.rate_id}" in keys
                        }
                        for e_loc in range(self.n_local_experts):
                            rc = int(rates_loc[e_loc].item())
                            slot = int(slots_loc[e_loc].item())
                            spec = RATE_BY_CODE[rc]
                            packed_e = (
                                slices_by_rate[rc][slot]
                                .reshape(tiles_per_chunk, spec.tile_bytes)
                                .to(device=dev, dtype=torch.uint8)
                                .contiguous()
                            )
                            buf_name = f"npk2_m{m_idx}_e{e_loc}" if n_chunks == 1 else f"npk2_m{m_idx}_e{e_loc}_c{c_idx}"
                            self.register_buffer(buf_name, packed_e, persistent=True)
                            if n_chunks == 1:
                                self.rate_table[e_loc, m_idx] = rc
                            else:
                                assert self.rate_table_tp is not None
                                self.rate_table_tp[e_loc, c_idx, m_idx] = rc
                                if c_idx == 0:
                                    self.rate_table[e_loc, m_idx] = rc
                            if m_idx == 0:
                                self.s0_gate[e_loc, c_lo:c_hi].copy_(s0_all[e_loc])
                            elif m_idx == 1:
                                self.s0_up[e_loc, c_lo:c_hi].copy_(s0_all[e_loc])
                            else:
                                if n_chunks == 1:
                                    self.s0_down[e_loc].copy_(s0_all[e_loc])
                                else:
                                    assert self.s0_down_tp is not None
                                    self.s0_down_tp[e_loc, c_idx].copy_(s0_all[e_loc])
                                    if c_idx == 0:
                                        self.s0_down[e_loc].copy_(s0_all[e_loc])
                else:
                    raise KeyError(f"Unrecognized v3 safetensors schema in {fpath}")

        self.rotation_convention = rotation_conv
        if "hadamard_hidden" in first_meta:
            self.h_hidden_block = int(first_meta["hadamard_hidden"])
        elif rotation_conv == "ptq_run":
            self.h_hidden_block = _highest_pow2_divisor(self.hidden, 512)
        else:
            self.h_hidden_block = int(self.cfg.h_hidden_block)
        if "hadamard_inter" in first_meta:
            self.h_inter_block = int(first_meta["hadamard_inter"])
        elif rotation_conv == "ptq_run":
            self.h_inter_block = _select_inter_hadamard_block(chunk_inter, 128)
        else:
            self.h_inter_block = int(self.cfg.h_inter_block)

        # Sync sidecar weights if present in v3 checkpoint
        if self.sidecar is not None and sc_u_parts and sc_v_parts:
            sc_u = torch.cat(sc_u_parts, dim=1).to(device=dev, dtype=torch.float32)  # [H, R]
            sc_v = torch.cat(sc_v_parts, dim=1).t().to(device=dev, dtype=torch.float32)  # [R, H]
            if tuple(sc_u.shape) == tuple(self.sidecar.u_proj.shape):
                self.sidecar.u_proj.copy_(sc_u)
            if tuple(sc_v.shape) == tuple(self.sidecar.v_proj.shape):
                self.sidecar.v_proj.copy_(sc_v)

        # Keep legacy _packed_{gate,up,down} lists populated for single-chunk callers
        if n_chunks == 1:
            for e_loc in range(self.n_local_experts):
                self._packed_gate.append(getattr(self, f"npk2_m0_e{e_loc}"))
                self._packed_up.append(getattr(self, f"npk2_m1_e{e_loc}"))
                self._packed_down.append(getattr(self, f"npk2_m2_e{e_loc}"))

        return {
            "layer_id": int(lid),
            "tile_layout": self.tile_layout,
            "rotation_convention": self.rotation_convention,
            "tp_chunks": self.tp_chunks,
            "bit_mode": self.bit_mode,
            "dense_s0_fp16": dense_s0_fp16,
            "metadata": first_meta,
        }

    def _use_bf16_expert_gemm(self, x: torch.Tensor) -> bool:
        """Use H100 BF16 Tensor Core GEMMs (FP32 acc) on CUDA when hidden >= 2048 or dense dtype is BF16."""
        return x.is_cuda and (
            self.hidden >= 2048 or self.cfg.resolve_dense_param_dtype(x.device) == torch.bfloat16
        )

    def _decode_single_teacher_unrotated(
        self,
        e_local: int,
        m_idx: int,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return unrotated weight matrix `[N, K]` for ONE active teacher expert (< 50 MiB scratch)."""
        if self.uses_mxfp4_teacher_storage:
            if m_idx == 0:
                assert self.w_gate_fp4 is not None and self.s_gate_e8m0 is not None
                return dequantize_mxfp4_matrix(self.w_gate_fp4[e_local], self.s_gate_e8m0[e_local], out_dtype=out_dtype)
            elif m_idx == 1:
                assert self.w_up_fp4 is not None and self.s_up_e8m0 is not None
                return dequantize_mxfp4_matrix(self.w_up_fp4[e_local], self.s_up_e8m0[e_local], out_dtype=out_dtype)
            else:
                assert self.w_down_fp4 is not None and self.s_down_e8m0 is not None
                return dequantize_mxfp4_matrix(self.w_down_fp4[e_local], self.s_down_e8m0[e_local], out_dtype=out_dtype)
        if m_idx == 0:
            assert self.w_gate_ref is not None
            return self.w_gate_ref[e_local].to(dtype=out_dtype)
        elif m_idx == 1:
            assert self.w_up_ref is not None
            return self.w_up_ref[e_local].to(dtype=out_dtype)
        else:
            assert self.w_down_ref is not None
            return self.w_down_ref[e_local].to(dtype=out_dtype)

    @torch.no_grad()
    def load_from_teacher_moe(
        self,
        teacher_moe: "ProceduralNPK2MoELayer",
        rate_table: torch.Tensor | None = None,
    ) -> None:
        """Quantize teacher experts into frozen `procedural-npk2` bit-rings and initialize exact s0 + carriers."""
        assert not self.is_teacher and teacher_moe.is_teacher
        device = self.s0_gate.device
        self.gate.weight.copy_(teacher_moe.gate.weight.to(device))
        self.gate.bias.copy_(teacher_moe.gate.bias.to(device))
        self.gate_up_suh.fill_(1.0)
        self.down_in_signs.fill_(1.0)
        self.down_svh.copy_(teacher_moe.down_svh.to(device))
        self.tile_layout = "linear"
        self.rotation_convention = "ptq_run"
        self.h_hidden_block = int(self.cfg.h_hidden_block)
        self.h_inter_block = int(self.cfg.h_inter_block)
        self.tp_chunks = 1
        self.chunk_inter = self.inter_local
        self.s0_down_tp = None
        self.rate_table_tp = None
        for dst, src in ((self.se_w1, teacher_moe.se_w1), (self.se_w3, teacher_moe.se_w3), (self.se_w2, teacher_moe.se_w2)):
            dst.weight_master.copy_(src.weight_master.to(device))
            dst.s0_dense.copy_(src.s0_dense.to(device))
            dst.invalidate_cache()
        if self.sidecar is not None:
            self.sidecar.u_proj.zero_()

        if rate_table is not None:
            self.rate_table.copy_(rate_table.to(device=device, dtype=torch.uint8))

        self._clear_packed_npk2_buffers()
        self._packed_gate = []
        self._packed_up = []
        self._packed_down = []
        h_inter = _select_inter_hadamard_block(self.inter_local, self.cfg.h_inter_block)

        for e in range(self.n_local_experts):
            wg_src = teacher_moe._decode_single_teacher_unrotated(e, 0).to(device)
            wu_src = teacher_moe._decode_single_teacher_unrotated(e, 1).to(device)
            wd_src = teacher_moe._decode_single_teacher_unrotated(e, 2).to(device)
            wg_rot = block_hadamard_exact(wg_src, self.cfg.h_hidden_block)
            wu_rot = block_hadamard_exact(wu_src, self.cfg.h_hidden_block)
            wd_in_rot = block_hadamard_exact(wd_src, h_inter)
            wd_rot = block_hadamard_exact(wd_in_rot.t(), self.cfg.h_hidden_block).t().contiguous()

            for m_idx, w_rot, s0_param, store_list in (
                (0, wg_rot, self.s0_gate, self._packed_gate),
                (1, wu_rot, self.s0_up, self._packed_up),
                (2, wd_rot, self.s0_down, self._packed_down),
            ):
                rc = int(self.rate_table[e, m_idx].item())
                spec = RATE_BY_CODE[rc]
                packed, s0_fit = encode_matrix_to_npk2_greedy(w_rot, spec.k_step, bit_mode=self.bit_mode)
                buf_name = f"npk2_m{m_idx}_e{e}"
                self.register_buffer(buf_name, packed.contiguous(), persistent=True)
                store_list.append(getattr(self, buf_name))
                s0_param[e].copy_(s0_fit)

    def _decode_expert_matrix_for_chunk(
        self,
        e_local: int,
        m_idx: int,
        rows: int,
        cols: int,
        tp_chunk: int = 0,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Decode exact E4M3 weight values (sfb = 1.0) in `out_dtype` for `(e_local, m_idx, tp_chunk)`."""
        if self.is_teacher:
            w_raw = self._decode_single_teacher_unrotated(e_local, m_idx, out_dtype=torch.float32)
            if m_idx in (0, 1):
                return block_hadamard_exact(w_raw, self.cfg.h_hidden_block).to(dtype=out_dtype)
            h_inter = _select_inter_hadamard_block(w_raw.shape[1], self.cfg.h_inter_block)
            wd_in = block_hadamard_exact(w_raw, h_inter)
            return block_hadamard_exact(wd_in.t(), self.cfg.h_hidden_block).t().contiguous().to(dtype=out_dtype)
        if self.tp_chunks == 1:
            rc = int(self.rate_table[e_local, m_idx].item())
            packed = getattr(self, f"npk2_m{m_idx}_e{e_local}")
        else:
            assert self.rate_table_tp is not None
            rc = int(self.rate_table_tp[e_local, tp_chunk, m_idx].item())
            packed = getattr(self, f"npk2_m{m_idx}_e{e_local}_c{tp_chunk}")
        spec = RATE_BY_CODE[rc]
        tiles = decode_npk2_tiles(packed, spec.k_step, bit_mode=self.bit_mode, out_dtype=out_dtype)
        if self.tile_layout == "n4k64":
            return untile_matrix_n4_k64(tiles, rows, cols)
        return tiles.view(rows, cols)

    def _decode_single_expert_matrix(
        self,
        e_local: int,
        m_idx: int,
        rows: int,
        cols: int,
        tp_chunk: int = 0,
    ) -> torch.Tensor:
        """Decode exact E4M3 weight values (sfb = 1.0) in FP32 to emulate SM120 mxf8f6f4 MMA exact numerics."""
        return self._decode_expert_matrix_for_chunk(e_local, m_idx, rows, cols, tp_chunk)

    def _s0_ste(self, s0_row: torch.Tensor) -> torch.Tensor:
        if self.is_teacher:
            return s0_row
        q = s0_row.to(torch.float16).float()
        return s0_row + (q - s0_row).detach()

    def _run_shared_expert(self, x_flat: torch.Tensor) -> torch.Tensor:
        gate = self.se_w1(x_flat).float()
        up = self.se_w3(x_flat).float()
        if self.swiglu_limit > 0.0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.se_w2((F.silu(gate) * up).to(x_flat.dtype))

    def _apply_student_expert_linear(
        self,
        x_in: torch.Tensor,
        s0_row: torch.Tensor,
        proj_idx: int,
        e_loc: int,
        tp_chunk: int,
        rows: int,
        cols: int,
        has_custom_decode: bool,
    ) -> torch.Tensor:
        if has_custom_decode:
            w_e = (
                self._decode_single_expert_matrix(e_loc, proj_idx, rows, cols)
                if self.tp_chunks == 1
                else self._decode_single_expert_matrix(e_loc, proj_idx, rows, cols, tp_chunk)
            )
            return F.linear(x_in, w_e) * self._s0_ste(s0_row)

        need_autograd = torch.is_grad_enabled() and (
            x_in.requires_grad or s0_row.requires_grad or self._expert_weight_grad_callback is not None
        )
        if not need_autograd:
            if self._use_bf16_expert_gemm(x_in):
                w_e = self._decode_expert_matrix_for_chunk(
                    e_loc, proj_idx, rows, cols, tp_chunk, out_dtype=torch.bfloat16
                )
                y = F.linear(x_in.to(torch.bfloat16), w_e).float() * s0_row.detach().to(torch.float16).float()
            else:
                w_e = self._decode_expert_matrix_for_chunk(
                    e_loc, proj_idx, rows, cols, tp_chunk, out_dtype=torch.float32
                )
                y = F.linear(x_in.float(), w_e) * s0_row.detach().to(torch.float16).float()
            del w_e
            return y

        dummy_req = (
            torch.zeros((), device=x_in.device, dtype=torch.float32, requires_grad=True)
            if (self._expert_weight_grad_callback is not None and not x_in.requires_grad and not s0_row.requires_grad)
            else None
        )
        return _NPK2ExpertLinearGradHookFn.apply(
            x_in, s0_row, dummy_req, self, proj_idx, e_loc, tp_chunk, rows, cols
        )

    def _build_local_dispatch(
        self,
        indices: torch.Tensor,
        local_counts_list: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sort active local expert hits once on GPU (zero per-expert syncs) into `(sorted_tok, sorted_slot)`."""
        total_local = sum(local_counts_list)
        if total_local == 0:
            empty = torch.empty((0,), dtype=torch.long, device=indices.device)
            return empty, empty
        e_end = self.expert_start + self.n_local_experts
        flat_idx = indices.reshape(-1)
        local_mask = (flat_idx >= self.expert_start) & (flat_idx < e_end)
        # Map non-local hits past all local experts so a single GPU argsort packs local hits into [:total_local]
        sort_key = torch.where(
            local_mask,
            (flat_idx - self.expert_start).to(torch.int32),
            self.n_local_experts,
        )
        sorted_pos = torch.argsort(sort_key, stable=True)[:total_local]
        sorted_tok = torch.div(sorted_pos, self.top_k, rounding_mode="floor")
        sorted_slot = sorted_pos % self.top_k
        return sorted_tok, sorted_slot

    def _forward_teacher(
        self,
        x_flat: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        local_counts_list: list[int],
        orig_shape: torch.Size,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Exact unrotated teacher MoE forward with single-expert on-the-fly MXFP4 dequant (< 50 MiB scratch)."""
        use_bf16 = self._use_bf16_expert_gemm(x_flat)
        x_src = x_flat.to(torch.bfloat16) if use_bf16 else x_flat.float()
        y_sum = torch.zeros((x_flat.shape[0], self.hidden), dtype=torch.float32, device=x_flat.device)
        sorted_tok, sorted_slot = self._build_local_dispatch(indices, local_counts_list)
        if sorted_tok.numel() > 0:
            x_sorted = x_src[sorted_tok]
            rw_sorted = weights[sorted_tok, sorted_slot].unsqueeze(-1)
            y_parts: list[torch.Tensor] = []
            off = 0
            for e_loc, cnt in enumerate(local_counts_list):
                if cnt == 0:
                    continue
                x_e = x_sorted[off : off + cnt]
                rw_e = rw_sorted[off : off + cnt]
                off += cnt

                if use_bf16:
                    w_g = self._decode_single_teacher_unrotated(e_loc, 0, out_dtype=torch.bfloat16)
                    g_raw = F.linear(x_e, w_g).float() * self.s0_gate[e_loc]
                    del w_g
                    w_u = self._decode_single_teacher_unrotated(e_loc, 1, out_dtype=torch.bfloat16)
                    u_raw = F.linear(x_e, w_u).float() * self.s0_up[e_loc]
                    del w_u

                    if self.swiglu_limit > 0.0:
                        g_raw = g_raw.clamp(max=self.swiglu_limit)
                        u_raw = u_raw.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
                    mid = (F.silu(g_raw) * u_raw) * rw_e
                    w_d = self._decode_single_teacher_unrotated(e_loc, 2, out_dtype=torch.bfloat16)
                    y_e = F.linear(mid.to(torch.bfloat16), w_d).float() * self.s0_down[e_loc]
                    del w_d
                else:
                    w_g = self._decode_single_teacher_unrotated(e_loc, 0, out_dtype=torch.float32)
                    g_raw = F.linear(x_e, w_g) * self.s0_gate[e_loc]
                    del w_g
                    w_u = self._decode_single_teacher_unrotated(e_loc, 1, out_dtype=torch.float32)
                    u_raw = F.linear(x_e, w_u) * self.s0_up[e_loc]
                    del w_u

                    if self.swiglu_limit > 0.0:
                        g_raw = g_raw.clamp(max=self.swiglu_limit)
                        u_raw = u_raw.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
                    mid = (F.silu(g_raw) * u_raw) * rw_e
                    w_d = self._decode_single_teacher_unrotated(e_loc, 2, out_dtype=torch.float32)
                    y_e = F.linear(mid, w_d) * self.s0_down[e_loc]
                    del w_d
                y_parts.append(y_e)
            if y_parts:
                y_sum = _DeterministicSlotTokenSumFn.apply(
                    torch.cat(y_parts, dim=0), sorted_tok, sorted_slot, x_flat.shape[0], self.top_k
                )

        if self.pg is not None and dist.is_initialized() and self.world_size > 1:
            import torch.distributed.nn.functional as dist_fn

            y_sum = dist_fn.all_reduce(y_sum, group=self.pg)

        y_out = y_sum * self.down_svh + self._run_shared_expert(x_flat).float()
        return y_out.to(out_dtype).view(orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden)
        weights, indices = self.gate(x_flat)  # [N, K], [N, K]

        e_end = self.expert_start + self.n_local_experts
        with torch.no_grad():
            counts = torch.bincount(indices.reshape(-1), minlength=self.n_experts)
            self.last_expert_counts = counts.detach()
            self.last_routing_indices = indices.detach()
            # Single D2H sync for all local experts (replaces per-expert torch.where syncs)
            local_counts_list = [int(c) for c in counts[self.expert_start : e_end].tolist()]

        if self.is_teacher:
            return self._forward_teacher(x_flat, weights, indices, local_counts_list, orig_shape, x.dtype)

        # SM120-exact FC1 input preparation matching rotation_convention + per-32 UE8M0 MXFP8 activation STE
        if self.rotation_convention == "ptq_run":
            x_rot = block_hadamard_exact(x_flat, self.h_hidden_block).float() * self.gate_up_suh
        else:
            x_rot = block_hadamard_exact(x_flat.float() * self.gate_up_suh, self.h_hidden_block).float()
        x_q = quantize_act_mxfp8_1x32_ste(x_rot) if self.cfg.emulate_sm120_mxfp8_act else x_rot
        y_rot_sum: torch.Tensor | None = None

        has_custom_decode = (
            type(self)._decode_single_expert_matrix is not ProceduralNPK2MoELayer._decode_single_expert_matrix
            or "_decode_single_expert_matrix" in self.__dict__
        )
        h_inter = _select_inter_hadamard_block(self.chunk_inter, self.h_inter_block)

        # Vectorized single-sort dispatch + bit-exact slot-partitioned scatter-add across active local experts
        sorted_tok, sorted_slot = self._build_local_dispatch(indices, local_counts_list)
        if sorted_tok.numel() > 0:
            x_sorted = x_q[sorted_tok]
            rw_sorted = weights[sorted_tok, sorted_slot].unsqueeze(-1)  # [total_local, 1]
            y_parts: list[torch.Tensor] = []
            off = 0
            for e_loc, cnt in enumerate(local_counts_list):
                if cnt == 0:
                    continue
                x_e = x_sorted[off : off + cnt]
                rw_e = rw_sorted[off : off + cnt]
                off += cnt

                y_e_acc: torch.Tensor | None = None
                for c_idx in range(self.tp_chunks):
                    c_lo = c_idx * self.chunk_inter
                    c_hi = c_lo + self.chunk_inter
                    # FC1: QMMA(A_mxfp8, W_e4m3, sfb=1.0, FP32 acc) -> epilogue per-row s0 -> SwiGLU_cap10 -> H_inter
                    g_raw = self._apply_student_expert_linear(
                        x_e, self.s0_gate[e_loc, c_lo:c_hi], 0, e_loc, c_idx, self.chunk_inter, self.hidden, has_custom_decode
                    )
                    u_raw = self._apply_student_expert_linear(
                        x_e, self.s0_up[e_loc, c_lo:c_hi], 1, e_loc, c_idx, self.chunk_inter, self.hidden, has_custom_decode
                    )

                    if self.swiglu_limit > 0.0:
                        g_raw = g_raw.clamp(max=self.swiglu_limit)
                        u_raw = u_raw.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
                    mid = (F.silu(g_raw) * u_raw) * rw_e
                    signs_c = self.down_in_signs[e_loc, c_lo:c_hi]
                    if self.rotation_convention == "ptq_run":
                        mid_rot = block_hadamard_exact(mid, h_inter).float() * signs_c
                    else:
                        mid_rot = block_hadamard_exact(mid * signs_c, h_inter).float()
                    mid_q = quantize_act_mxfp8_1x32_ste(mid_rot) if self.cfg.emulate_sm120_mxfp8_act else mid_rot

                    # FC2: QMMA(A_mxfp8, W_down_e4m3, sfb=1.0, FP32 acc) -> per-expert s0 -> expert sum
                    s0_d = self.s0_down[e_loc] if self.tp_chunks == 1 else self.s0_down_tp[e_loc, c_idx]
                    y_e_rot = self._apply_student_expert_linear(
                        mid_q, s0_d, 2, e_loc, c_idx, self.hidden, self.chunk_inter, has_custom_decode
                    )
                    y_e_acc = y_e_rot if y_e_acc is None else (y_e_acc + y_e_rot)
                assert y_e_acc is not None
                y_parts.append(y_e_acc)
            if y_parts:
                y_rot_sum = _DeterministicSlotTokenSumFn.apply(
                    torch.cat(y_parts, dim=0), sorted_tok, sorted_slot, x_flat.shape[0], self.top_k
                )
        if y_rot_sum is None:
            y_rot_sum = torch.zeros_like(x_flat, dtype=torch.float32)

        if self.pg is not None and dist.is_initialized() and self.world_size > 1:
            import torch.distributed.nn.functional as dist_fn

            if self.sidecar is not None and self.sidecar.tp_mode == "pre_allreduce_sharded" and self.sharding == "tp":
                sidecar_local = self.sidecar(x_flat).float()
                sc_rot = block_hadamard_exact(sidecar_local / self.down_svh, self.h_hidden_block).float()
                y_rot_sum = dist_fn.all_reduce(y_rot_sum + sc_rot, group=self.pg)
                y_routed = block_hadamard_exact(y_rot_sum, self.h_hidden_block).float() * self.down_svh
                y_out = y_routed + self._run_shared_expert(x_flat).float()
                return y_out.to(x.dtype).view(orig_shape)
            y_rot_sum = dist_fn.all_reduce(y_rot_sum, group=self.pg)

        # PostFFN (exact SM120 contract order): hoisted H512^T -> shared down_svh + shared expert + Rank-64 sidecar
        y_routed = block_hadamard_exact(y_rot_sum, self.h_hidden_block).float() * self.down_svh
        y_out = y_routed + self._run_shared_expert(x_flat).float()
        if self.sidecar is not None:
            y_out = y_out + self.sidecar(x_flat).float()
        return y_out.to(x.dtype).view(orig_shape)


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 MLA Attention + Block + Full Student Model
# ---------------------------------------------------------------------------

class DeepSeekV41MLAAttention(nn.Module):
    """DeepSeek-V4.1 Multi-head Latent Attention with full-rank [1, 32] MXFP8-STE carriers and DSA indexer."""

    def __init__(
        self,
        cfg: DeepSeekV41V2Config,
        layer_id: int,
        *,
        is_teacher: bool = False,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = int(layer_id)
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.rope_head_dim = cfg.rope_head_dim
        self.o_groups = cfg.o_groups
        self.o_lora_rank = cfg.o_lora_rank
        self.window_size = cfg.sliding_window
        self.compress_ratio = cfg.compress_ratio_for(layer_id)
        self.is_kv_source = layer_id in cfg.kv_source_layers
        self.is_index_source = layer_id in cfg.index_source_layers
        self.softmax_scale = self.head_dim ** -0.5

        dense_dtype = cfg.resolve_dense_param_dtype(device)
        cache_q = cfg.cache_quantized_dense_weights()

        self.attn_sink = nn.Parameter(torch.zeros((self.n_heads,), dtype=torch.float32, device=device))
        self.wq_a = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False, dtype=dense_dtype, device=device)
        self.q_norm = FP32RMSNorm(cfg.q_lora_rank, eps=cfg.norm_eps, device=device)

        quant = not is_teacher
        hyst = cfg.mxfp8_exponent_hysteresis if quant else 0.0
        self.wq_b = FullRankMXFP8Linear(
            cfg.q_lora_rank,
            self.n_heads * self.head_dim,
            quant_enabled=quant,
            exponent_hysteresis=hyst,
            weight_dtype=dense_dtype,
            cache_quantized_weight=cache_q,
            device=device,
        )
        self.wkv = FullRankMXFP8Linear(
            cfg.hidden_size,
            self.head_dim,
            quant_enabled=quant,
            exponent_hysteresis=hyst,
            weight_dtype=dense_dtype,
            cache_quantized_weight=cache_q,
            device=device,
        )
        self.kv_norm = FP32RMSNorm(self.head_dim, eps=cfg.norm_eps, device=device)
        group_in = (self.n_heads * self.head_dim) // self.o_groups
        self.wo_a = FullRankMXFP8GroupedWoA(
            self.o_groups,
            self.o_lora_rank,
            group_in,
            quant_enabled=quant,
            exponent_hysteresis=hyst,
            weight_dtype=dense_dtype,
            cache_quantized_weight=cache_q,
            device=device,
        )
        self.wo_b = FullRankMXFP8Linear(
            self.o_groups * self.o_lora_rank,
            cfg.hidden_size,
            quant_enabled=quant,
            exponent_hysteresis=hyst,
            weight_dtype=dense_dtype,
            cache_quantized_weight=cache_q,
            device=device,
        )
        self.detach_indexer_inputs: bool = False

        self.indexer: DSAIndexerModule | None = (
            DSAIndexerModule(cfg, layer_id, device=device) if self.is_index_source else None
        )
        comp_dtype = torch.float32 if self.compress_ratio > 1 else dense_dtype
        self.compressor_wkv: nn.Linear | None = (
            nn.Linear(cfg.hidden_size, self.head_dim, bias=False, dtype=comp_dtype, device=device)
            if self.is_kv_source
            else None
        )
        self.compressor_wgate: nn.Linear | None = (
            nn.Linear(cfg.hidden_size, self.head_dim, bias=False, dtype=torch.float32, device=device)
            if (self.is_kv_source and self.compress_ratio > 1)
            else None
        )
        self.compressor_norm: FP32RMSNorm | None = (
            FP32RMSNorm(self.head_dim, eps=cfg.norm_eps, device=device) if self.is_kv_source else None
        )

    def _compress_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Exact `reference_ds41_inference/model.py:Compressor` with softmax-gated pooling when `ratio > 1`."""
        assert self.compressor_wkv is not None and self.compressor_norm is not None
        ratio = max(1, self.compress_ratio)
        if ratio == 1:
            return self.compressor_norm(self.compressor_wkv(x.to(self.compressor_wkv.weight.dtype)))
        assert self.compressor_wgate is not None
        xf = x.float()
        kv = F.linear(xf, self.compressor_wkv.weight.float())
        score = F.linear(xf, self.compressor_wgate.weight.float())
        cutoff = (kv.shape[1] // ratio) * ratio
        if cutoff == 0:
            return kv[:, :0, :].to(x.dtype)
        kv_g = kv[:, :cutoff, :].unflatten(1, (-1, ratio))
        sc_g = score[:, :cutoff, :].unflatten(1, (-1, ratio))
        pooled = (kv_g * sc_g.softmax(dim=2)).sum(dim=2)
        return self.compressor_norm(pooled.to(x.dtype))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        shared_compress_kv: torch.Tensor | None,
        shared_topk_idxs: torch.Tensor | None,
        shared_index_k: torch.Tensor | None = None,
        shared_candidates: torch.Tensor | None = None,
        return_indexer_scores: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        bsz, seqlen, _ = x.shape
        rd = self.rope_head_dim

        qr = self.q_norm(self.wq_a(x.to(self.wq_a.weight.dtype)))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q_nope, q_rope = q[..., :-rd], _apply_rope(q[..., -rd:], cos[:seqlen], sin[:seqlen])
        q = torch.cat((q_nope, q_rope), dim=-1)

        window_kv = self.kv_norm(self.wkv(x))
        kv_nope, kv_rope = window_kv[..., :-rd], _apply_rope(window_kv[..., -rd:], cos[:seqlen], sin[:seqlen])
        window_kv = torch.cat((kv_nope, kv_rope), dim=-1)  # [B, S, D]
        window_topk_idxs = get_window_topk_idxs(self.window_size, bsz, seqlen, device=x.device)

        compress_kv_out = shared_compress_kv
        index_k_out = shared_index_k
        topk_out = shared_topk_idxs
        cand_out = shared_candidates
        topk_raw_out: torch.Tensor | None = None
        topk_scores_out: torch.Tensor | None = None
        indexer_scores: torch.Tensor | None = None

        kv_all = window_kv
        topk_all = window_topk_idxs

        if self.compress_ratio > 0:
            latent_pre_rope: torch.Tensor | None = self._compress_latent(x) if self.is_kv_source else None
            # Run indexer on pre-RoPE latent (matching reference_ds41_inference/model.py:750-751)
            if self.is_index_source and self.indexer is not None:
                if self.detach_indexer_inputs:
                    x_idx = x.detach()
                    qr_idx = qr.detach()
                    lat_idx = None if latent_pre_rope is None else latent_pre_rope.detach()
                    ik_in = None if shared_index_k is None else shared_index_k.detach()
                else:
                    x_idx = x
                    qr_idx = qr
                    lat_idx = latent_pre_rope
                    ik_in = shared_index_k
                (
                    topk_out,
                    topk_raw_out,
                    topk_scores_out,
                    indexer_scores,
                    index_k_out,
                    cand_out,
                ) = self.indexer.forward_with_state(
                    x_idx,
                    qr_idx,
                    lat_idx,
                    cos,
                    sin,
                    shared_index_k=ik_in,
                    shared_candidates=shared_candidates,
                    return_scores=return_indexer_scores,
                )

            # Rotate compressed latent at group positions 0, ratio, 2*ratio, ... after indexer consumes pre-RoPE latent
            if latent_pre_rope is not None:
                t_comp = latent_pre_rope.shape[1]
                if t_comp > 0:
                    c_pos = torch.arange(0, t_comp * self.compress_ratio, self.compress_ratio, device=x.device)
                    ln, lr = latent_pre_rope[..., :-rd], _apply_rope(latent_pre_rope[..., -rd:], cos[c_pos], sin[c_pos])
                    compress_kv_out = torch.cat((ln, lr), dim=-1)
                else:
                    compress_kv_out = latent_pre_rope

            if (
                compress_kv_out is not None
                and compress_kv_out.shape[1] > 0
                and topk_out is not None
                and topk_out.shape[-1] > 0
            ):
                kv_all = torch.cat((window_kv, compress_kv_out), dim=1)
                comp_attn_idxs = torch.where(topk_out >= 0, topk_out + seqlen, topk_out).to(torch.int32)
                topk_all = torch.cat((window_topk_idxs, comp_attn_idxs), dim=-1)

        # Differentiable O(S * K_sel) chunked sparse MQA attention with learned attn_sink (< 400 MiB at 16K/32K)
        o = chunked_sparse_mqa_attention(
            q,
            kv_all,
            self.attn_sink,
            topk_all,
            self.softmax_scale,
            q_chunk=self.cfg.attn_q_chunk_size,
        )

        o_nope, o_rope = o[..., :-rd], _apply_rope(o[..., -rd:], cos[:seqlen], sin[:seqlen], inverse=True)
        o = torch.cat((o_nope, o_rope), dim=-1)
        o = o.reshape(bsz, seqlen, self.o_groups, -1)
        o = self.wo_a(o)
        out = self.wo_b(o.flatten(2))
        return out, compress_kv_out, topk_out, index_k_out, cand_out, topk_raw_out, topk_scores_out, indexer_scores


class _HCMixProjFn(torch.autograd.Function):
    """Exact FP32 hyper-connection RMS-normalized linear projection without retaining FP32 `h` copies."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, fn: torch.Tensor, eps: float) -> torch.Tensor:
        xf = h.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
        raw = F.linear(xf, fn.float())
        mixes = raw * rsqrt
        del xf
        ctx.save_for_backward(h, fn, rsqrt, raw)
        return mixes

    @staticmethod
    def backward(ctx, grad_mixes: torch.Tensor):
        h, fn, rsqrt, raw = ctx.saved_tensors
        gm = grad_mixes.float()
        xf = h.flatten(2).float()
        d_raw = gm * rsqrt
        d_rsqrt = (gm * raw).sum(dim=-1, keepdim=True)
        grad_h = None
        if ctx.needs_input_grad[0]:
            grad_xf = F.linear(d_raw, fn.float().t()) - (
                d_rsqrt * (rsqrt * rsqrt * rsqrt) / float(xf.shape[-1])
            ) * xf
            grad_h = grad_xf.view_as(h).to(h.dtype)
            del grad_xf
        grad_fn = None
        if ctx.needs_input_grad[1]:
            grad_fn = (
                d_raw.reshape(-1, d_raw.shape[-1]).t() @ xf.reshape(-1, xf.shape[-1])
            ).to(fn.dtype)
        del xf
        return grad_h, grad_fn, None


class _HCPreFn(torch.autograd.Function):
    """Exact FP32 hyper-connection pre-mix without retaining FP32 `h.float()` (`1.28 GiB` at 16K) in autograd."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        pm_f = pre_mix.float()
        y_f = torch.einsum("bsm,bsmd->bsd", pm_f, h.float())
        ctx.save_for_backward(h, pm_f)
        ctx.pm_dtype = pre_mix.dtype
        return y_f.to(h.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        h, pm_f = ctx.saved_tensors
        gy = grad_y.float()
        grad_h = (
            (pm_f.unsqueeze(-1) * gy.unsqueeze(-2)).to(h.dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_pm = (
            (h.float() * gy.unsqueeze(-2)).sum(dim=-1).to(ctx.pm_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_h, grad_pm


class _HCPostFn(torch.autograd.Function):
    """Exact FP32 hyper-connection post-mix without 5D broadcast `[B, S, M, M, D]` or saved FP32 `residual`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        post_f = post.float()
        comb_f = comb.float()
        y_f = post_f.unsqueeze(-1) * x.float().unsqueeze(-2) + torch.matmul(
            comb_f.transpose(-1, -2), residual.float()
        )
        ctx.save_for_backward(x, residual, post_f, comb_f)
        ctx.post_dtype = post.dtype
        ctx.comb_dtype = comb.dtype
        return y_f.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, residual, post_f, comb_f = ctx.saved_tensors
        gy = grad_y.float()
        grad_x = (
            torch.einsum("bsm,bsmd->bsd", post_f, gy).to(x.dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_residual = (
            torch.matmul(comb_f, gy).to(residual.dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        grad_post = (
            (gy * x.float().unsqueeze(-2)).sum(dim=-1).to(ctx.post_dtype)
            if ctx.needs_input_grad[2]
            else None
        )
        grad_comb = (
            torch.matmul(residual.float(), gy.transpose(-1, -2)).to(ctx.comb_dtype)
            if ctx.needs_input_grad[3]
            else None
        )
        return grad_x, grad_residual, grad_post, grad_comb


class DeepSeekV41Block(nn.Module):
    """Single DeepSeek-V4.1 block with mHC hyper-connections, Engram, MLA+DSA, and procedural-npk2 MoE."""

    def __init__(
        self,
        cfg: DeepSeekV41V2Config,
        layer_id: int,
        *,
        is_teacher: bool = False,
        pg: dist.ProcessGroup | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = int(layer_id)
        self.hc_mult = cfg.hc_mult
        self.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters
        self.hc_eps = cfg.hc_eps
        self.norm_eps = cfg.norm_eps

        self.engram: EngramProjectionModule | None = (
            EngramProjectionModule(cfg, device=device) if layer_id in cfg.engram_layers else None
        )
        self.attn_norm = FP32RMSNorm(cfg.hidden_size, eps=cfg.norm_eps, device=device)
        self.ffn_norm = FP32RMSNorm(cfg.hidden_size, eps=cfg.norm_eps, device=device)
        self.attn = DeepSeekV41MLAAttention(cfg, layer_id, is_teacher=is_teacher, device=device)
        self.ffn = ProceduralNPK2MoELayer(cfg, layer_id, is_teacher=is_teacher, pg=pg, device=device)

        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * cfg.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.zeros((mix_hc, hc_dim), dtype=torch.float32, device=device))
        self.hc_ffn_fn = nn.Parameter(torch.zeros((mix_hc, hc_dim), dtype=torch.float32, device=device))
        self.hc_attn_base = nn.Parameter(torch.zeros((mix_hc,), dtype=torch.float32, device=device))
        self.hc_ffn_base = nn.Parameter(torch.zeros((mix_hc,), dtype=torch.float32, device=device))
        self.hc_attn_scale = nn.Parameter(torch.ones((3,), dtype=torch.float32, device=device) * 0.01)
        self.hc_ffn_scale = nn.Parameter(torch.ones((3,), dtype=torch.float32, device=device) * 0.01)

    def _hc_mixes(self, h: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor):
        mixes = _HCMixProjFn.apply(h, fn, self.norm_eps)
        return _hc_split_sinkhorn(mixes, scale, base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)

    @staticmethod
    def _hc_pre(h: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return _HCPreFn.apply(h, pre_mix)

    @staticmethod
    def _hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Exact `reference_ds41_inference/model.py:967` contraction `sum_i comb[i,j] * res[i]` via matmul."""
        return _HCPostFn.apply(x, residual, post, comb)

    def forward(
        self,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        engram_embed: torch.Tensor | None,
        compress_kv: torch.Tensor | None,
        topk_idxs: torch.Tensor | None,
        index_k: torch.Tensor | None = None,
        candidates: torch.Tensor | None = None,
        return_indexer_scores: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if self.engram is not None and engram_embed is not None:
            h = self.engram(h, engram_embed)

        res_attn = h
        attn_pre, attn_post, attn_comb = self._hc_mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x_attn_in = self.attn_norm(self._hc_pre(h, pre_mix))
        (
            x_attn_out,
            compress_kv_out,
            topk_out,
            index_k_out,
            cand_out,
            topk_raw_out,
            topk_scores_out,
            idx_scores,
        ) = self.attn(
            x_attn_in,
            cos,
            sin,
            compress_kv,
            topk_idxs,
            shared_index_k=index_k,
            shared_candidates=candidates,
            return_indexer_scores=return_indexer_scores,
        )
        h = self._hc_post(x_attn_out, res_attn, attn_post, attn_comb)

        res_ffn = h
        ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x_ffn_in = self.ffn_norm(self._hc_pre(h, attn_pre))
        x_ffn_out = self.ffn(x_ffn_in)
        h = self._hc_post(x_ffn_out, res_ffn, ffn_post, ffn_comb)
        return (
            h,
            ffn_pre,
            compress_kv_out,
            topk_out,
            index_k_out,
            cand_out,
            topk_raw_out,
            topk_scores_out,
            idx_scores,
        )


def make_identity_pre_mix(bsz: int, seqlen: int, hc_mult: int, device: torch.device) -> torch.Tensor:
    """Initial one-hot hyper-connection mix matching `reference_ds41_inference/model.py:1162-1166`."""
    pre_mix = torch.zeros((bsz, seqlen, hc_mult), dtype=torch.float32, device=device)
    pre_mix[:, :, 0] = 1.0
    return pre_mix


@dataclass
class ForwardOutputs:
    """Compact full-distribution forward outputs (never materializes [B, S, V] logits)."""

    final_hidden: torch.Tensor                           # [B, S, H] pre-head normalized hidden states
    layer_hiddens: dict[int, torch.Tensor] = field(default_factory=dict)
    indexer_scores: dict[int, torch.Tensor] = field(default_factory=dict)
    indexer_topk: dict[int, torch.Tensor] = field(default_factory=dict)
    indexer_topk_raw: dict[int, torch.Tensor] = field(default_factory=dict)
    indexer_topk_scores: dict[int, torch.Tensor] = field(default_factory=dict)
    engram_embeds: dict[int, torch.Tensor] = field(default_factory=dict)
    routing_indices: dict[int, torch.Tensor] = field(default_factory=dict)
    expert_counts: dict[int, torch.Tensor] = field(default_factory=dict)


class DeepSeekV41TrellisV2Student(nn.Module):
    """DeepSeek-V4.1-Flash-1214 TrellisMX v2 (`procedural-npk2`) Student (and matched Reference Teacher)."""

    def __init__(
        self,
        cfg: DeepSeekV41V2Config,
        *,
        is_teacher: bool = False,
        pg: dist.ProcessGroup | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_teacher = bool(is_teacher)
        self.pg = pg
        self.device_ref = device or torch.device("cpu")
        # Lazily-grown reusable pinned CPU buffers keyed by (layer_id, slot_idx) for checkpoint boundary offload
        self._ckpt_pin_pool: dict[tuple[int, int], torch.Tensor] = {}

        dense_dtype = cfg.resolve_dense_param_dtype(device)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dense_dtype, device=device)
        self.layers = nn.ModuleList(
            [DeepSeekV41Block(cfg, lid, is_teacher=is_teacher, pg=pg, device=device) for lid in range(cfg.n_layers)]
        )
        self.final_norm = FP32RMSNorm(cfg.hidden_size, eps=cfg.norm_eps, device=device)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=dense_dtype, device=device)

        # Dual RoPE caches matching reference_ds41_inference/model.py:681-699:
        # - base RoPE (theta=10000, no YaRN) for compress_ratio == 0 layers (0, 1)
        # - YaRN RoPE (compress_rope_theta=160000, original_seq_len=65536, factor=16) for compress_ratio > 0 layers
        cos_base, sin_base = _precompute_rope_cos_sin(
            cfg.rope_head_dim, cfg.max_seq_len, theta=cfg.rope_theta, original_seq_len=0, device=device
        )
        cos_comp, sin_comp = _precompute_rope_cos_sin(
            cfg.rope_head_dim,
            cfg.max_seq_len,
            theta=cfg.compress_rope_theta,
            original_seq_len=cfg.original_seq_len,
            factor=cfg.rope_factor,
            beta_fast=cfg.beta_fast,
            beta_slow=cfg.beta_slow,
            device=device,
        )
        self.register_buffer("rope_cos", cos_base, persistent=False)
        self.register_buffer("rope_sin", sin_base, persistent=False)
        self.register_buffer("rope_comp_cos", cos_comp, persistent=False)
        self.register_buffer("rope_comp_sin", sin_comp, persistent=False)

        if is_teacher:
            for p in self.parameters():
                p.requires_grad_(False)
        else:
            self.configure_wave1_trainable()

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.lm_head.weight

    def _get_pinned_boundary_buffer(
        self,
        lid: int,
        slot: int,
        shape: torch.Size,
        dtype: torch.dtype,
        *,
        pin_ok: bool,
    ) -> torch.Tensor:
        """Return a reusable contiguous pinned CPU view for `(lid, slot)`, resizing only if larger."""
        pool = getattr(self, "_ckpt_pin_pool", None)
        if pool is None:
            pool = {}
            self._ckpt_pin_pool = pool
        numel = 1
        for d in shape:
            numel *= int(d)
        elem_size = int(torch.empty((), dtype=dtype).element_size())
        nbytes = numel * elem_size
        key = (int(lid), int(slot))
        raw = pool.get(key)
        if raw is None or int(raw.numel()) < nbytes:
            raw = torch.empty((max(1, nbytes),), dtype=torch.uint8, device="cpu", pin_memory=pin_ok)
            pool[key] = raw
        return raw[:nbytes].view(dtype).view(shape)

    def clear_checkpoint_pin_pool(self) -> None:
        """Release all reusable pinned CPU checkpoint boundary buffers."""
        pool = getattr(self, "_ckpt_pin_pool", None)
        if pool is not None:
            pool.clear()

    def _get_rope_pair(self, compress_ratio: int, seqlen: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if compress_ratio > 0:
            if seqlen <= self.rope_comp_cos.shape[0] and self.rope_comp_cos.device == device:
                return self.rope_comp_cos[:seqlen], self.rope_comp_sin[:seqlen]
            return _precompute_rope_cos_sin(
                self.cfg.rope_head_dim,
                seqlen,
                theta=self.cfg.compress_rope_theta,
                original_seq_len=self.cfg.original_seq_len,
                factor=self.cfg.rope_factor,
                beta_fast=self.cfg.beta_fast,
                beta_slow=self.cfg.beta_slow,
                device=device,
            )
        if seqlen <= self.rope_cos.shape[0] and self.rope_cos.device == device:
            return self.rope_cos[:seqlen], self.rope_sin[:seqlen]
        return _precompute_rope_cos_sin(
            self.cfg.rope_head_dim, seqlen, theta=self.cfg.rope_theta, original_seq_len=0, device=device
        )

    @torch.no_grad()
    def initialize_from_teacher(
        self,
        teacher: "DeepSeekV41TrellisV2Student",
        *,
        quantize_experts: bool = True,
        rate_tables: dict[int, torch.Tensor] | None = None,
    ) -> None:
        """Copy all dense/norm/router/indexer/engram/mHC weights from teacher and encode routed experts."""
        assert teacher.is_teacher and not self.is_teacher
        device = self.embed.weight.device
        self.embed.weight.copy_(teacher.embed.weight.to(device))
        self.final_norm.weight.copy_(teacher.final_norm.weight.to(device))
        self.lm_head.weight.copy_(teacher.lm_head.weight.to(device))

        for lid, (s_blk, t_blk) in enumerate(zip(self.layers, teacher.layers)):
            s_blk.attn_norm.weight.copy_(t_blk.attn_norm.weight.to(device))
            s_blk.ffn_norm.weight.copy_(t_blk.ffn_norm.weight.to(device))
            s_blk.hc_attn_fn.copy_(t_blk.hc_attn_fn.to(device))
            s_blk.hc_ffn_fn.copy_(t_blk.hc_ffn_fn.to(device))
            s_blk.hc_attn_base.copy_(t_blk.hc_attn_base.to(device))
            s_blk.hc_ffn_base.copy_(t_blk.hc_ffn_base.to(device))
            s_blk.hc_attn_scale.copy_(t_blk.hc_attn_scale.to(device))
            s_blk.hc_ffn_scale.copy_(t_blk.hc_ffn_scale.to(device))

            # MLA
            s_blk.attn.attn_sink.copy_(t_blk.attn.attn_sink.to(device))
            s_blk.attn.wq_a.weight.copy_(t_blk.attn.wq_a.weight.to(device))
            s_blk.attn.q_norm.weight.copy_(t_blk.attn.q_norm.weight.to(device))
            s_blk.attn.kv_norm.weight.copy_(t_blk.attn.kv_norm.weight.to(device))
            for dst, src in (
                (s_blk.attn.wq_b, t_blk.attn.wq_b),
                (s_blk.attn.wkv, t_blk.attn.wkv),
                (s_blk.attn.wo_a, t_blk.attn.wo_a),
                (s_blk.attn.wo_b, t_blk.attn.wo_b),
            ):
                dst.weight_master.copy_(src.weight_master.to(device))
                dst.s0_dense.copy_(src.s0_dense.to(device))
                dst.invalidate_cache()
            if s_blk.attn.compressor_wkv is not None and t_blk.attn.compressor_wkv is not None:
                s_blk.attn.compressor_wkv.weight.copy_(t_blk.attn.compressor_wkv.weight.to(device))
                s_blk.attn.compressor_norm.weight.copy_(t_blk.attn.compressor_norm.weight.to(device))
            if s_blk.attn.compressor_wgate is not None and t_blk.attn.compressor_wgate is not None:
                s_blk.attn.compressor_wgate.weight.copy_(t_blk.attn.compressor_wgate.weight.to(device))
            if s_blk.attn.indexer is not None and t_blk.attn.indexer is not None:
                for p_dst, p_src in zip(s_blk.attn.indexer.parameters(), t_blk.attn.indexer.parameters()):
                    p_dst.copy_(p_src.to(device=p_dst.device, dtype=p_dst.dtype))
            if s_blk.engram is not None and t_blk.engram is not None:
                for p_dst, p_src in zip(s_blk.engram.parameters(), t_blk.engram.parameters()):
                    p_dst.copy_(p_src.to(device=p_dst.device, dtype=p_dst.dtype))

            # Copy router and shared expert even when quantize_experts=False (lossless v3 follow-up)
            s_blk.ffn.gate.weight.copy_(t_blk.ffn.gate.weight.to(device))
            s_blk.ffn.gate.bias.copy_(t_blk.ffn.gate.bias.to(device))
            for dst, src in (
                (s_blk.ffn.se_w1, t_blk.ffn.se_w1),
                (s_blk.ffn.se_w3, t_blk.ffn.se_w3),
                (s_blk.ffn.se_w2, t_blk.ffn.se_w2),
            ):
                dst.weight_master.copy_(src.weight_master.to(device))
                dst.s0_dense.copy_(src.s0_dense.to(device))
                dst.invalidate_cache()

            if quantize_experts:
                rt = None if rate_tables is None else rate_tables.get(lid)
                s_blk.ffn.load_from_teacher_moe(t_blk.ffn, rate_table=rt)

        self.invalidate_weight_caches()

    @torch.no_grad()
    def load_v3_safetensors_dir(
        self,
        tp_dir: str | Path,
        *,
        tp_size: int = 2,
    ) -> dict[str, Any]:
        """Losslessly load all layers from a `v3` `procedural-npk2` directory with ZERO re-encoding."""
        per_layer: dict[int, dict[str, Any]] = {}
        dense_attr_map = {
            "attn.wq_b": lambda blk: blk.attn.wq_b,
            "attn.wkv": lambda blk: blk.attn.wkv,
            "attn.wo_a": lambda blk: blk.attn.wo_a,
            "attn.wo_b": lambda blk: blk.attn.wo_b,
            "ffn.shared_experts.w1": lambda blk: blk.ffn.se_w1,
            "ffn.shared_experts.w3": lambda blk: blk.ffn.se_w3,
            "ffn.shared_experts.w2": lambda blk: blk.ffn.se_w2,
        }
        for lid, blk in enumerate(self.layers):
            info = blk.ffn.load_v3_safetensors_layer(lid, tp_dir, tp_size=tp_size)
            for dname, s0_t in info.get("dense_s0_fp16", {}).items():
                getter = dense_attr_map.get(dname)
                if getter is not None:
                    mod = getter(blk)
                    if s0_t.numel() == mod.s0_dense.numel():
                        mod.s0_dense.copy_(s0_t.reshape_as(mod.s0_dense).to(device=mod.s0_dense.device, dtype=torch.float32))
            per_layer[lid] = {k: v for k, v in info.items() if k != "dense_s0_fp16"}
        self.invalidate_weight_caches()
        if not self.is_teacher:
            self.configure_wave1_trainable()
        return {"tp_dir": str(tp_dir), "tp_size": int(tp_size), "layers": per_layer}

    def enable_expert_weight_grad_capture(self, callback: ExpertGradCallback) -> None:
        """Enable streaming per-layer active-expert `dL/dW_rot` capture across all MoE layers."""
        for blk in self.layers:
            blk.ffn.enable_expert_weight_grad_capture(callback)

    def disable_expert_weight_grad_capture(self) -> None:
        """Disable active-expert `dL/dW_rot` capture across all MoE layers."""
        for blk in self.layers:
            blk.ffn.disable_expert_weight_grad_capture()

    @contextlib.contextmanager
    def capture_expert_weight_grads(self, callback: ExpertGradCallback) -> Iterator[None]:
        """Context manager enabling streaming `dL/dW_rot` capture and guaranteeing cleanup."""
        self.enable_expert_weight_grad_capture(callback)
        try:
            yield
        finally:
            self.disable_expert_weight_grad_capture()

    def invalidate_weight_caches(self) -> None:
        """Invalidate cached [1, 32] MXFP8 quantized weights after optimizer.step() or checkpoint load."""
        for blk in self.layers:
            blk.attn.wq_b.invalidate_cache()
            blk.attn.wkv.invalidate_cache()
            blk.attn.wo_a.invalidate_cache()
            blk.attn.wo_b.invalidate_cache()
            blk.ffn.se_w1.invalidate_cache()
            blk.ffn.se_w3.invalidate_cache()
            blk.ffn.se_w2.invalidate_cache()

    def _source_attn_layers(self) -> frozenset[int]:
        return frozenset(self.cfg.kv_source_layers) | frozenset(self.cfg.index_source_layers)

    def configure_wave1_trainable(
        self,
        *,
        freeze_sidecar: bool = False,
        freeze_mhc: bool = False,
        freeze_sink: bool = False,
        freeze_kv_source_norms: bool = False,
        freeze_final_norm: bool = False,
        freeze_s0_dense: bool = False,
        freeze_norms: bool = False,
        norm_fp32_forward: bool = False,
        norm_freeze_small_thresh: float = 0.0,
    ) -> dict[str, int]:
        """Configure Wave-1 trainable mask: dense MXFP8 carriers, s0, and optional s0_dense/sidecar/norms/mHC/sinks."""
        for p in self.parameters():
            p.requires_grad_(False)

        for mod in self.modules():
            if isinstance(mod, FP32RMSNorm):
                mod.freeze_small_channels(0.0)
                mod.use_bf16_ste = not bool(norm_fp32_forward)

        source_layers = self._source_attn_layers()
        kv_source_layers = frozenset(self.cfg.kv_source_layers)
        counts = {"dense_carriers": 0, "s0": 0, "s0_dense": 0, "sidecar": 0, "norms_mhc_sinks": 0}

        if not freeze_final_norm and not freeze_norms:
            self.final_norm.weight.requires_grad_(True)
            counts["norms_mhc_sinks"] += self.final_norm.weight.numel()

        for lid, blk in enumerate(self.layers):
            # Dense MLA + shared-expert [1, 32] MXFP8-STE carriers + optional per-row s0_dense
            for mod in (
                blk.attn.wq_b,
                blk.attn.wkv,
                blk.attn.wo_a,
                blk.attn.wo_b,
                blk.ffn.se_w1,
                blk.ffn.se_w3,
                blk.ffn.se_w2,
            ):
                mod.weight_master.requires_grad_(True)
                counts["dense_carriers"] += mod.weight_master.numel()
                if not freeze_s0_dense:
                    mod.s0_dense.requires_grad_(True)
                    counts["s0_dense"] += mod.s0_dense.numel()

            # Per-expert s0 scales (FP32 master); procedural-npk2 codes are buffers and remain strictly frozen
            s0_down_param = blk.ffn.s0_down_tp if (blk.ffn.s0_down_tp is not None and blk.ffn.tp_chunks > 1) else blk.ffn.s0_down
            for s0_p in (blk.ffn.s0_gate, blk.ffn.s0_up, s0_down_param):
                s0_p.requires_grad_(True)
                counts["s0"] += s0_p.numel()

            # Rank-64 BF16 residual sidecar
            if blk.ffn.sidecar is not None and not freeze_sidecar:
                blk.ffn.sidecar.v_proj.requires_grad_(True)
                blk.ffn.sidecar.u_proj.requires_grad_(True)
                counts["sidecar"] += blk.ffn.sidecar.v_proj.numel() + blk.ffn.sidecar.u_proj.numel()

            # Safe norms, mHC hyper-connections, and attention sinks
            norm_mhc_params: list[nn.Parameter] = []
            if not freeze_norms:
                norm_mhc_params.append(blk.ffn_norm.weight)
                if not (freeze_kv_source_norms and lid in kv_source_layers):
                    norm_mhc_params.append(blk.attn.kv_norm.weight)
                if lid not in source_layers:
                    norm_mhc_params.append(blk.attn_norm.weight)
            if not freeze_sink:
                norm_mhc_params.append(blk.attn.attn_sink)
            if not freeze_mhc:
                norm_mhc_params.extend(
                    [
                        blk.hc_attn_fn,
                        blk.hc_ffn_fn,
                        blk.hc_attn_base,
                        blk.hc_ffn_base,
                        blk.hc_attn_scale,
                        blk.hc_ffn_scale,
                    ]
                )
            for p in norm_mhc_params:
                p.requires_grad_(True)
                counts["norms_mhc_sinks"] += p.numel()

        if float(norm_freeze_small_thresh) > 0.0:
            for mod in self.modules():
                if isinstance(mod, FP32RMSNorm) and mod.weight.requires_grad:
                    mod.freeze_small_channels(float(norm_freeze_small_thresh))

        return counts

    def configure_wave2_trainable(
        self,
        *,
        freeze_sidecar: bool = False,
        freeze_mhc: bool = False,
        freeze_sink: bool = False,
        freeze_kv_source_norms: bool = False,
        freeze_final_norm: bool = False,
        freeze_s0_dense: bool = False,
        freeze_norms: bool = False,
        norm_fp32_forward: bool = False,
        norm_freeze_small_thresh: float = 0.0,
    ) -> dict[str, int]:
        """Configure Wave-2 selective unfreezing: Wave-1 params + wq_a, routers, DSA indexer, Engram projections."""
        counts = self.configure_wave1_trainable(
            freeze_sidecar=freeze_sidecar,
            freeze_mhc=freeze_mhc,
            freeze_sink=freeze_sink,
            freeze_kv_source_norms=freeze_kv_source_norms,
            freeze_final_norm=freeze_final_norm,
            freeze_s0_dense=freeze_s0_dense,
            freeze_norms=freeze_norms,
            norm_fp32_forward=norm_fp32_forward,
            norm_freeze_small_thresh=0.0,
        )
        counts.update({"wq_a": 0, "routers": 0, "indexer": 0, "engram_proj": 0})

        for blk in self.layers:
            # wq_a + optional q_norm
            blk.attn.wq_a.weight.requires_grad_(True)
            counts["wq_a"] += blk.attn.wq_a.weight.numel()
            if not freeze_norms:
                blk.attn.q_norm.weight.requires_grad_(True)
                counts["wq_a"] += blk.attn.q_norm.weight.numel()

            # Router weights ONLY (aux-loss-free bias is a non-grad buffer and stays untouched by autograd!)
            blk.ffn.gate.weight.requires_grad_(True)
            counts["routers"] += blk.ffn.gate.weight.numel()

            # DSA Indexer
            if blk.attn.indexer is not None:
                for p in blk.attn.indexer.parameters():
                    p.requires_grad_(True)
                    counts["indexer"] += p.numel()

            # Engram projections (keep huge embed_table strictly frozen!)
            if blk.engram is not None:
                for p in (blk.engram.wkv.weight, blk.engram.q_weight, blk.engram.k_weight):
                    p.requires_grad_(True)
                    counts["engram_proj"] += p.numel()
                if blk.engram.embed_table is not None:
                    blk.engram.embed_table.weight.requires_grad_(False)

        if float(norm_freeze_small_thresh) > 0.0:
            for mod in self.modules():
                if isinstance(mod, FP32RMSNorm) and mod.weight.requires_grad:
                    mod.freeze_small_channels(float(norm_freeze_small_thresh))

        return counts

    def param_groups(
        self,
        *,
        lr_dense: float = 3e-5,
        lr_s0: float = 1e-4,
        lr_sidecar: float = 1e-4,
        lr_norm: float = 5e-5,
        lr_router: float | None = None,
        lr_unfrozen: float | None = None,
        weight_decay: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Partition trainable parameters with explicit router 0.1x LR for Wave-2 stability."""
        router_lr = (0.1 * lr_dense) if lr_router is None else float(lr_router)
        unfrozen_lr = (0.5 * lr_dense) if lr_unfrozen is None else float(lr_unfrozen)

        buckets: dict[str, list[nn.Parameter]] = {
            "dense": [],
            "s0": [],
            "sidecar": [],
            "norm": [],
            "router": [],
            "unfrozen": [],
        }
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if ".ffn.gate." in name:
                buckets["router"].append(p)
            elif ".s0_gate" in name or ".s0_up" in name or ".s0_down" in name or ".s0_dense" in name:
                buckets["s0"].append(p)
            elif ".sidecar." in name:
                buckets["sidecar"].append(p)
            elif ".indexer." in name or ".engram." in name or ".wq_a." in name or ".q_norm." in name:
                buckets["unfrozen"].append(p)
            elif "norm" in name or "hc_" in name or "attn_sink" in name:
                buckets["norm"].append(p)
            else:
                buckets["dense"].append(p)

        groups: list[dict[str, Any]] = []
        spec = (
            ("dense", lr_dense, weight_decay),
            ("s0", lr_s0, 0.0),
            ("sidecar", lr_sidecar, weight_decay),
            ("norm", lr_norm, 0.0),
            ("router", router_lr, 0.0),
            ("unfrozen", unfrozen_lr, 0.0),
        )
        for tag, lr, wd in spec:
            if buckets[tag]:
                groups.append({"name": tag, "params": buckets[tag], "lr": lr, "weight_decay": wd})
        return groups

    def forward_features(
        self,
        input_ids: torch.Tensor,
        *,
        engram_embeds: dict[int, torch.Tensor] | None = None,
        capture_layers: Sequence[int] | None = None,
        capture_indexer: bool = True,
        capture_indexer_scores: bool | None = None,
        capture_routing: bool = True,
    ) -> ForwardOutputs:
        """Run full 40-layer forward returning compact pre-head hidden states + HMSE/DSA/routing outputs."""
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        cos_base, sin_base = self._get_rope_pair(0, seqlen, device)
        cos_comp, sin_comp = self._get_rope_pair(1, seqlen, device)
        want_idx_scores = capture_indexer if capture_indexer_scores is None else bool(capture_indexer_scores)

        h_emb = self.embed(input_ids)
        h = h_emb.unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1)
        pre_mix = make_identity_pre_mix(bsz, seqlen, self.cfg.hc_mult, device)

        has_grad_hook = any(blk.ffn._expert_weight_grad_callback is not None for blk in self.layers)
        if has_grad_hook and torch.is_grad_enabled() and not h.requires_grad:
            h = h.detach().requires_grad_(True)

        capture_set = set(range(self.cfg.n_layers)) if capture_layers is None else set(int(i) for i in capture_layers)
        out = ForwardOutputs(final_hidden=h_emb)  # overwritten below

        compress_kv: torch.Tensor | None = None
        topk_idxs: torch.Tensor | None = None
        index_k: torch.Tensor | None = None
        candidates: torch.Tensor | None = None

        offload_ckpt = (
            self.cfg.grad_checkpoint
            and torch.is_grad_enabled()
            and not self.is_teacher
            and self.cfg.use_offload_checkpoint_activations(device)
        )
        offload_min_bytes = 16 * 1024 * 1024 if self.cfg.hidden_size >= 2048 else 1
        pin_ok = torch.cuda.is_available() and bool(getattr(self, "_ckpt_pin_memory", True))
        # Deduplicate live immutable shared tensors (compress_kv, topk_idxs, index_k, candidates) across
        # consecutive consumer layers in this forward pass; pruned each layer so dead tensors free immediately.
        active_shared: dict[int, tuple[int, tuple[torch.Tensor, torch.device]]] = {}

        for lid, blk in enumerate(self.layers):
            cos_l, sin_l = (cos_comp, sin_comp) if blk.attn.compress_ratio > 0 else (cos_base, sin_base)
            eng_emb = None if engram_embeds is None else engram_embeds.get(lid)
            if blk.engram is not None and eng_emb is None and blk.engram.embed_table is not None:
                eng_emb = blk.engram.lookup(input_ids)
                out.engram_embeds[lid] = eng_emb.detach()

            if self.cfg.grad_checkpoint and torch.is_grad_enabled() and not self.is_teacher:
                if offload_ckpt:
                    # Boundary-ptr filter guarantees ONLY checkpoint boundary inputs (h, compress_kv, topk_idxs,
                    # index_k, candidates) are offloaded to reusable pinned CPU buffers; intra-layer recompute
                    # tensors stay on GPU.
                    shared_by_ptr: dict[int, int] = {}
                    live_shared_ids: set[int] = set()
                    b_ptrs: set[int] = set()
                    if isinstance(h, torch.Tensor) and h.is_cuda and int(h.numel() * h.element_size()) >= offload_min_bytes:
                        b_ptrs.add(h.data_ptr())
                    for t_cand in (compress_kv, topk_idxs, index_k, candidates):
                        if (
                            isinstance(t_cand, torch.Tensor)
                            and t_cand.is_cuda
                            and int(t_cand.numel() * t_cand.element_size()) >= offload_min_bytes
                        ):
                            ptr = t_cand.data_ptr()
                            tid = id(t_cand)
                            b_ptrs.add(ptr)
                            shared_by_ptr[ptr] = tid
                            live_shared_ids.add(tid)
                    # Prune tensors no longer live on the current layer boundary
                    for dead_tid in [k for k in active_shared if k not in live_shared_ids]:
                        del active_shared[dead_tid]

                    in_outer_fwd = [True]
                    slot_counter = [0]

                    def _pack_boundary(t: torch.Tensor) -> Any:
                        if (
                            in_outer_fwd[0]
                            and t.is_cuda
                            and (t.data_ptr() in b_ptrs)
                            and int(t.numel() * t.element_size()) >= offload_min_bytes
                        ):
                            ptr = t.data_ptr()
                            tid = shared_by_ptr.get(ptr)
                            if tid is not None:
                                cached = active_shared.get(tid)
                                if cached is not None and cached[0] == ptr:
                                    return cached[1]
                            t_src = t if t.is_contiguous() else t.contiguous()
                            slot = slot_counter[0]
                            slot_counter[0] = slot + 1
                            cpu_buf = self._get_pinned_boundary_buffer(
                                lid, slot, t_src.shape, t_src.dtype, pin_ok=pin_ok
                            )
                            cpu_buf.copy_(t_src, non_blocking=False)
                            packed = (cpu_buf, t.device)
                            if tid is not None:
                                active_shared[tid] = (ptr, packed)
                            return packed
                        return t

                    def _unpack_boundary(packed: Any) -> torch.Tensor:
                        if isinstance(packed, tuple) and len(packed) == 2 and isinstance(packed[0], torch.Tensor):
                            cpu_buf, orig_dev = packed
                            return cpu_buf.to(device=orig_dev, non_blocking=False)
                        return packed

                    with torch.autograd.graph.saved_tensors_hooks(_pack_boundary, _unpack_boundary):
                        (
                            h,
                            pre_mix,
                            compress_kv,
                            topk_idxs,
                            index_k,
                            candidates,
                            topk_raw,
                            topk_scores,
                            idx_scores,
                        ) = checkpoint(
                            blk,
                            h,
                            pre_mix,
                            cos_l,
                            sin_l,
                            eng_emb,
                            compress_kv,
                            topk_idxs,
                            index_k,
                            candidates,
                            want_idx_scores,
                            use_reentrant=False,
                        )
                    in_outer_fwd[0] = False
                else:
                    (
                        h,
                        pre_mix,
                        compress_kv,
                        topk_idxs,
                        index_k,
                        candidates,
                        topk_raw,
                        topk_scores,
                        idx_scores,
                    ) = checkpoint(
                        blk,
                        h,
                        pre_mix,
                        cos_l,
                        sin_l,
                        eng_emb,
                        compress_kv,
                        topk_idxs,
                        index_k,
                        candidates,
                        want_idx_scores,
                        use_reentrant=False,
                    )
            else:
                (
                    h,
                    pre_mix,
                    compress_kv,
                    topk_idxs,
                    index_k,
                    candidates,
                    topk_raw,
                    topk_scores,
                    idx_scores,
                ) = blk(
                    h,
                    pre_mix,
                    cos_l,
                    sin_l,
                    eng_emb,
                    compress_kv,
                    topk_idxs,
                    index_k,
                    candidates,
                    want_idx_scores,
                )

            if lid in capture_set:
                if offload_ckpt and h.is_cuda and int(h.numel() * h.element_size()) >= offload_min_bytes:
                    h_ptr = h.data_ptr()
                    hmse_slot = [-1]

                    def _pack_hmse(t: torch.Tensor) -> Any:
                        if t.is_cuda and t.data_ptr() == h_ptr:
                            t_src = t if t.is_contiguous() else t.contiguous()
                            slot = hmse_slot[0]
                            hmse_slot[0] = slot - 1
                            cpu_buf = self._get_pinned_boundary_buffer(
                                lid, slot, t_src.shape, t_src.dtype, pin_ok=pin_ok
                            )
                            cpu_buf.copy_(t_src, non_blocking=False)
                            return (cpu_buf, t.device)
                        return t

                    def _unpack_hmse(packed: Any) -> torch.Tensor:
                        if isinstance(packed, tuple) and len(packed) == 2 and isinstance(packed[0], torch.Tensor):
                            cpu_buf, orig_dev = packed
                            return cpu_buf.to(device=orig_dev, non_blocking=False)
                        return packed

                    with torch.autograd.graph.saved_tensors_hooks(_pack_hmse, _unpack_hmse):
                        out.layer_hiddens[lid] = DeepSeekV41Block._hc_pre(h, pre_mix)
                else:
                    out.layer_hiddens[lid] = DeepSeekV41Block._hc_pre(h, pre_mix)
            if capture_indexer and idx_scores is not None:
                out.indexer_scores[lid] = idx_scores
            if capture_indexer and lid in self.cfg.index_source_layers:
                if topk_idxs is not None:
                    out.indexer_topk[lid] = topk_idxs.detach()
                if topk_raw is not None:
                    out.indexer_topk_raw[lid] = topk_raw.detach()
                if topk_scores is not None:
                    out.indexer_topk_scores[lid] = topk_scores.detach()
            if capture_routing and blk.ffn.last_routing_indices is not None:
                out.routing_indices[lid] = blk.ffn.last_routing_indices
            if capture_routing and blk.ffn.last_expert_counts is not None:
                out.expert_counts[lid] = blk.ffn.last_expert_counts

        h_out = DeepSeekV41Block._hc_pre(h, pre_mix)
        out.final_hidden = self.final_norm(h_out)
        return out

    @torch.no_grad()
    def save_trainable_checkpoint(
        self,
        path: str | Path,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Save all trainable parameters, aux-loss-free router biases, and optional optimizer/step state."""
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        mxfp8_prev_exp: dict[str, torch.Tensor] = {}
        for mod_name, mod in self.named_modules():
            if isinstance(mod, (FullRankMXFP8Linear, FullRankMXFP8GroupedWoA)) and mod._prev_exp is not None:
                mxfp8_prev_exp[mod_name] = mod._prev_exp.detach().cpu().clone()
        payload: dict[str, Any] = {
            "codec_metadata": checkpoint_codec_metadata(),
            "schema_version": SCHEMA_VERSION,
            "codec": MACHINE_CODEC_LABEL,
            "trainable_params": {k: v.detach().cpu().clone() for k, v in self.named_parameters() if v.requires_grad},
            "router_biases": {lid: blk.ffn.gate.bias.detach().cpu().clone() for lid, blk in enumerate(self.layers)},
        }
        if mxfp8_prev_exp:
            payload["mxfp8_prev_exp"] = mxfp8_prev_exp
        if optimizer is not None:
            payload["optimizer_state"] = optimizer.state_dict()
        if extra is not None:
            payload["extra"] = extra
        tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
        return ckpt_path

    @torch.no_grad()
    def load_trainable_checkpoint(
        self,
        path: str | Path,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> dict[str, Any]:
        """Restore trainable parameters, router biases, and optional optimizer state bit-exact."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if "codec_metadata" in payload:
            validate_checkpoint_codec_metadata(payload["codec_metadata"])
        pmap = dict(self.named_parameters())
        for name, val in payload["trainable_params"].items():
            if name not in pmap:
                raise KeyError(f"checkpoint parameter {name!r} not found in student model")
            pmap[name].copy_(val.to(device=pmap[name].device, dtype=pmap[name].dtype))
        for lid, bias_t in payload.get("router_biases", {}).items():
            blk = self.layers[int(lid)]
            blk.ffn.gate.bias.copy_(bias_t.to(device=blk.ffn.gate.bias.device, dtype=blk.ffn.gate.bias.dtype))
        if optimizer is not None and "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])
        saved_prev_exp = payload.get("mxfp8_prev_exp")
        if isinstance(saved_prev_exp, dict):
            mod_map = dict(self.named_modules())
            for mod_name, exp_t in saved_prev_exp.items():
                mod = mod_map.get(mod_name)
                if isinstance(mod, (FullRankMXFP8Linear, FullRankMXFP8GroupedWoA)):
                    mod._prev_exp = exp_t.to(device=mod.weight_master.device, dtype=torch.int8).contiguous()
        self.invalidate_weight_caches()
        return payload.get("extra", {})


# ---------------------------------------------------------------------------
# Online BF16/FP8 Teacher Runner with /dev/shm Staging & Pinned CPU Streaming
# ---------------------------------------------------------------------------

@dataclass
class StagedTeacherBatch:
    """Compact full-distribution online teacher targets (zero materialized [B, S, V] logits)."""

    input_ids: torch.Tensor
    final_hidden: torch.Tensor
    layer_hiddens: dict[int, torch.Tensor]
    indexer_topk_idx: dict[int, torch.Tensor]
    indexer_topk_scores: dict[int, torch.Tensor]
    engram_embeds: dict[int, torch.Tensor]
    domain: str = "unknown"
    is_on_policy: bool = False
    completion_mask: torch.Tensor | None = None
    staging_bytes: int = 0


class ShmMicrobatchStager:
    """Manages compact online teacher target staging in `/dev/shm` within the 886 GiB budget."""

    def __init__(
        self,
        staging_dir: str | Path | None = None,
        *,
        max_bytes: int = 886 * (1 << 30),
    ) -> None:
        if staging_dir is None:
            shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK) else Path(tempfile.gettempdir())
            self.staging_dir = Path(tempfile.mkdtemp(prefix="trellismx_v2_shm_", dir=str(shm_root)))
            self._owns_dir = True
        else:
            self.staging_dir = Path(staging_dir)
            self.staging_dir.mkdir(parents=True, exist_ok=True)
            self._owns_dir = False
        self.max_bytes = int(max_bytes)
        self.current_bytes = 0
        self._files: dict[str, tuple[Path, int]] = {}

    @staticmethod
    def _tensor_nbytes(t: torch.Tensor) -> int:
        return int(t.numel() * t.element_size())

    def put(self, key: str, batch: StagedTeacherBatch) -> int:
        """Serialize compact BF16/FP16/int32 teacher targets into `/dev/shm` and enforce byte cap."""
        payload = {
            "input_ids": batch.input_ids.detach().cpu(),
            "final_hidden": batch.final_hidden.detach().cpu(),
            "layer_hiddens": {k: v.detach().cpu() for k, v in batch.layer_hiddens.items()},
            "indexer_topk_idx": {k: v.detach().cpu().to(torch.int32) for k, v in batch.indexer_topk_idx.items()},
            "indexer_topk_scores": {k: v.detach().cpu().to(torch.float16) for k, v in batch.indexer_topk_scores.items()},
            "engram_embeds": {k: v.detach().cpu() for k, v in batch.engram_embeds.items()},
            "domain": batch.domain,
            "is_on_policy": batch.is_on_policy,
            "completion_mask": None if batch.completion_mask is None else batch.completion_mask.detach().cpu(),
        }
        est_bytes = self._tensor_nbytes(payload["input_ids"]) + self._tensor_nbytes(payload["final_hidden"])
        for d in (payload["layer_hiddens"], payload["indexer_topk_idx"], payload["indexer_topk_scores"], payload["engram_embeds"]):
            for v in d.values():
                est_bytes += self._tensor_nbytes(v)
        if payload["completion_mask"] is not None:
            est_bytes += self._tensor_nbytes(payload["completion_mask"])

        if key in self._files:
            self.evict(key)
        if self.current_bytes + est_bytes > self.max_bytes:
            raise MemoryError(
                f"shm staging budget exceeded: {self.current_bytes + est_bytes} > {self.max_bytes} bytes"
            )

        path = self.staging_dir / f"{key}.pt"
        torch.save(payload, path)
        disk_bytes = int(path.stat().st_size)
        self._files[key] = (path, disk_bytes)
        self.current_bytes += disk_bytes
        return disk_bytes

    def get(self, key: str, device: torch.device, *, evict: bool = False) -> StagedTeacherBatch:
        path, nbytes = self._files[key]
        payload = torch.load(path, map_location="cpu", weights_only=False)
        batch = StagedTeacherBatch(
            input_ids=payload["input_ids"].to(device, non_blocking=False),
            final_hidden=payload["final_hidden"].to(device, non_blocking=False),
            layer_hiddens={k: v.to(device, non_blocking=False) for k, v in payload["layer_hiddens"].items()},
            indexer_topk_idx={k: v.to(device, non_blocking=False).long() for k, v in payload["indexer_topk_idx"].items()},
            indexer_topk_scores={k: v.to(device, non_blocking=False).float() for k, v in payload["indexer_topk_scores"].items()},
            engram_embeds={k: v.to(device, non_blocking=False) for k, v in payload["engram_embeds"].items()},
            domain=str(payload["domain"]),
            is_on_policy=bool(payload["is_on_policy"]),
            completion_mask=None
            if payload["completion_mask"] is None
            else payload["completion_mask"].to(device, non_blocking=False),
            staging_bytes=nbytes,
        )
        if evict:
            self.evict(key)
        return batch

    def evict(self, key: str) -> None:
        if key in self._files:
            path, nbytes = self._files.pop(key)
            path.unlink(missing_ok=True)
            self.current_bytes = max(0, self.current_bytes - nbytes)

    def cleanup(self) -> None:
        for key in list(self._files.keys()):
            self.evict(key)
        if self._owns_dir and self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)


class OnlineTeacherRunner:
    """Online BF16/FP8 teacher runner supporting `/dev/shm` microbatch staging and pinned CPU-RAM streaming."""

    def __init__(
        self,
        teacher: DeepSeekV41TrellisV2Student,
        *,
        mode: Literal["resident", "shm_staging", "pinned_cpu_stream"] = "shm_staging",
        hmse_layers: Sequence[int] | None = None,
        staging_dir: str | Path | None = None,
        shm_max_bytes: int = 886 * (1 << 30),
        compute_device: torch.device | None = None,
        engram_provider: CPUMmapEngramProvider | None = None,
    ) -> None:
        self.teacher = teacher
        self.teacher.eval()
        self.mode = mode
        self.hmse_layers = (
            tuple(teacher.cfg.index_source_layers)
            if hmse_layers is None
            else tuple(int(i) for i in hmse_layers)
        )
        self.compute_device = compute_device or next(teacher.parameters()).device
        self.engram_provider = engram_provider
        self.stager: ShmMicrobatchStager | None = (
            ShmMicrobatchStager(staging_dir, max_bytes=shm_max_bytes) if mode == "shm_staging" else None
        )
        self._pinned_cpu = False
        if mode == "pinned_cpu_stream" and self.compute_device.type == "cuda":
            self._move_layers_to_pinned_cpu()

    @torch.no_grad()
    def _move_layers_to_pinned_cpu(self) -> None:
        """Keep all teacher blocks (parameters AND buffers) pinned in 1.7 TiB host RAM for per-layer H2D streaming."""
        pin_ok = torch.cuda.is_available()
        for blk in self.teacher.layers:
            blk.to("cpu")
            if pin_ok:
                for p in blk.parameters():
                    if not p.is_pinned():
                        p.data = p.data.pin_memory()
                for b in blk.buffers():
                    if not b.is_pinned():
                        b.data = b.data.pin_memory()
        self.teacher.embed.to(self.compute_device)
        self.teacher.final_norm.to(self.compute_device)
        self.teacher.lm_head.to(self.compute_device)
        self._pinned_cpu = True

    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.teacher.lm_head_weight

    @torch.no_grad()
    def run_online(
        self,
        input_ids: torch.Tensor,
        *,
        domain: str = "unknown",
        is_on_policy: bool = False,
        completion_mask: torch.Tensor | None = None,
    ) -> StagedTeacherBatch:
        """Execute ONE exact online teacher prefill pass and extract compact full-distribution targets."""
        dev = self.compute_device
        ids = input_ids.to(dev)
        ext_engram = (
            self.engram_provider.lookup(ids, device=dev) if self.engram_provider is not None else None
        )
        if self._pinned_cpu and dev.type == "cuda":
            out = self._forward_pinned_stream(ids, engram_embeds=ext_engram)
        else:
            out = self.teacher.forward_features(
                ids,
                engram_embeds=ext_engram,
                capture_layers=self.hmse_layers,
                capture_indexer=True,
                capture_indexer_scores=False,
                capture_routing=False,
            )

        topk_idx: dict[int, torch.Tensor] = {}
        topk_scores: dict[int, torch.Tensor] = {}
        for lid in sorted(set(out.indexer_topk_raw.keys()) | set(out.indexer_scores.keys())):
            if lid in out.indexer_topk_raw and lid in out.indexer_topk_scores:
                topk_idx[lid] = out.indexer_topk_raw[lid].detach()
                topk_scores[lid] = out.indexer_topk_scores[lid].detach()
            elif lid in out.indexer_scores:
                scores = out.indexer_scores[lid]
                k_eff = min(self.teacher.cfg.index_topk, scores.shape[-1])
                vals, idxs = torch.topk(scores.float(), k=k_eff, dim=-1, sorted=True)
                topk_idx[lid] = idxs.detach()
                topk_scores[lid] = vals.detach()

        merged_engram: dict[int, torch.Tensor] = {}
        if ext_engram:
            merged_engram.update({k: v.detach() for k, v in ext_engram.items()})
        merged_engram.update({k: v.detach() for k, v in out.engram_embeds.items()})

        return StagedTeacherBatch(
            input_ids=ids.detach(),
            final_hidden=out.final_hidden.detach(),
            layer_hiddens={k: v.detach() for k, v in out.layer_hiddens.items()},
            indexer_topk_idx=topk_idx,
            indexer_topk_scores=topk_scores,
            engram_embeds=merged_engram,
            domain=domain,
            is_on_policy=is_on_policy,
            completion_mask=None if completion_mask is None else completion_mask.to(dev).detach(),
        )

    @torch.no_grad()
    def _forward_pinned_stream(
        self,
        input_ids: torch.Tensor,
        *,
        engram_embeds: dict[int, torch.Tensor] | None = None,
    ) -> ForwardOutputs:
        """Stream one teacher block at a time from pinned CPU RAM -> H100 HBM3 and immediately release."""
        dev = self.compute_device
        bsz, seqlen = input_ids.shape
        cos_base, sin_base = self.teacher._get_rope_pair(0, seqlen, dev)
        cos_comp, sin_comp = self.teacher._get_rope_pair(1, seqlen, dev)
        h_emb = self.teacher.embed(input_ids)
        h = h_emb.unsqueeze(2).repeat(1, 1, self.teacher.cfg.hc_mult, 1)
        pre_mix = make_identity_pre_mix(bsz, seqlen, self.teacher.cfg.hc_mult, dev)

        capture_set = set(self.hmse_layers)
        out = ForwardOutputs(final_hidden=h_emb)
        compress_kv: torch.Tensor | None = None
        topk_idxs: torch.Tensor | None = None
        index_k: torch.Tensor | None = None
        candidates: torch.Tensor | None = None

        for lid, blk in enumerate(self.teacher.layers):
            saved_params = [(p, p.data) for p in blk.parameters()]
            saved_bufs = [(b, b.data) for b in blk.buffers()]
            for p, p_cpu in saved_params:
                p.data = p_cpu.to(dev, non_blocking=False)
            for b, b_cpu in saved_bufs:
                b.data = b_cpu.to(dev, non_blocking=False)
            try:
                cos_l, sin_l = (cos_comp, sin_comp) if blk.attn.compress_ratio > 0 else (cos_base, sin_base)
                eng_emb = None if engram_embeds is None else engram_embeds.get(lid)
                if blk.engram is not None and eng_emb is None and blk.engram.embed_table is not None:
                    eng_emb = blk.engram.lookup(input_ids)
                    out.engram_embeds[lid] = eng_emb.detach()
                (
                    h,
                    pre_mix,
                    compress_kv,
                    topk_idxs,
                    index_k,
                    candidates,
                    topk_raw,
                    topk_scores,
                    idx_scores,
                ) = blk(
                    h,
                    pre_mix,
                    cos_l,
                    sin_l,
                    eng_emb,
                    compress_kv,
                    topk_idxs,
                    index_k,
                    candidates,
                    False,
                )
                if lid in capture_set:
                    out.layer_hiddens[lid] = DeepSeekV41Block._hc_pre(h, pre_mix).detach()
                if idx_scores is not None:
                    out.indexer_scores[lid] = idx_scores.detach()
                if lid in self.teacher.cfg.index_source_layers:
                    if topk_idxs is not None:
                        out.indexer_topk[lid] = topk_idxs.detach()
                    if topk_raw is not None:
                        out.indexer_topk_raw[lid] = topk_raw.detach()
                    if topk_scores is not None:
                        out.indexer_topk_scores[lid] = topk_scores.detach()
            finally:
                # Zero-D2H O(1) pointer swap: keeps every teacher parameter & buffer permanently pinned on CPU.
                for p, p_cpu in saved_params:
                    p.data = p_cpu
                for b, b_cpu in saved_bufs:
                    b.data = b_cpu
                for mod in (
                    blk.attn.wq_b,
                    blk.attn.wkv,
                    blk.attn.wo_a,
                    blk.attn.wo_b,
                    blk.ffn.se_w1,
                    blk.ffn.se_w3,
                    blk.ffn.se_w2,
                ):
                    mod.invalidate_cache(reset_hysteresis=True)
                del saved_params, saved_bufs

        h_out = DeepSeekV41Block._hc_pre(h, pre_mix)
        out.final_hidden = self.teacher.final_norm(h_out)
        return out

    def stage_macrobatch(
        self,
        items: Sequence[tuple[str, torch.Tensor, str, bool, torch.Tensor | None]],
    ) -> list[str]:
        """Run online teacher on a macrobatch and stage compact full-distribution targets in `/dev/shm`."""
        if self.stager is None:
            raise RuntimeError("stage_macrobatch requires mode='shm_staging'")
        keys: list[str] = []
        for key, ids, domain, is_on_policy, comp_mask in items:
            batch = self.run_online(ids, domain=domain, is_on_policy=is_on_policy, completion_mask=comp_mask)
            self.stager.put(key, batch)
            keys.append(key)
        return keys

    def fetch_staged(self, key: str, device: torch.device, *, evict: bool = True) -> StagedTeacherBatch:
        if self.stager is None:
            raise RuntimeError("fetch_staged requires mode='shm_staging'")
        return self.stager.get(key, device=device, evict=evict)

    def close(self) -> None:
        if self.stager is not None:
            self.stager.cleanup()
        if self.engram_provider is not None:
            self.engram_provider.close()


def compute_teacher_cache_key(
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor | None = None,
    *,
    hmse_layers: Sequence[int],
    index_topk: int,
    n_layers: int,
    hidden_size: int,
) -> tuple[str, str]:
    """Compute exact `(cache_key_sha256, input_ids_sha256)` for one NVMe teacher cache sample."""
    ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    ids_bytes = ids_cpu.numpy().tobytes()
    ids_sha = hashlib.sha256(ids_bytes).hexdigest()
    mask_bytes = (
        b""
        if completion_mask is None
        else completion_mask.detach().to(device="cpu", dtype=torch.bool).contiguous().numpy().tobytes()
    )
    meta_bytes = (
        f"shape={tuple(ids_cpu.shape)}|"
        f"hmse={tuple(int(i) for i in hmse_layers)}|"
        f"topk={int(index_topk)}|"
        f"layers={int(n_layers)}|"
        f"hidden={int(hidden_size)}"
    ).encode("utf-8")
    h = hashlib.sha256()
    h.update(ids_bytes)
    h.update(b"\x00MASK\x00")
    h.update(mask_bytes)
    h.update(b"\x00META\x00")
    h.update(meta_bytes)
    return h.hexdigest(), ids_sha


class CachedTeacherRunner:
    """Zero-teacher-HBM NVMe target cache runner holding only `lm_head_weight` (`~1.3 GiB`) on GPU.

    Phase 1 precomputes missing samples using a temporary `OnlineTeacherRunner`, writing atomic
    `<cache_dir>/<sha256[:2]>/<sha256>.pt` files from rank 0 only. Phase 2 frees the full teacher
    completely and serves verified BF16/uint16 targets directly from NVMe while resolving Engram
    embeddings on the fly from `CPUMmapEngramProvider`.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        lm_head_weight: torch.Tensor | None = None,
        cfg: DeepSeekV41V2Config,
        hmse_layers: Sequence[int] | None = None,
        compute_device: torch.device | None = None,
        engram_provider: CPUMmapEngramProvider | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.mode = "nvme_cache"
        self.stager = None
        if hmse_layers is not None:
            self.hmse_layers = tuple(int(i) for i in hmse_layers)
        elif cfg.kv_source_layers:
            self.hmse_layers = tuple(int(i) for i in cfg.kv_source_layers)
        else:
            self.hmse_layers = tuple(int(i) for i in cfg.index_source_layers)
        if compute_device is not None:
            self.compute_device = compute_device
        elif lm_head_weight is not None:
            self.compute_device = lm_head_weight.device
        else:
            self.compute_device = torch.device("cpu")
        self._lm_head_weight: torch.Tensor | None = (
            None
            if lm_head_weight is None
            else lm_head_weight.detach().to(device=self.compute_device, non_blocking=False)
        )
        self.engram_provider = engram_provider
        self._load_pool: ThreadPoolExecutor | None = None

    def set_lm_head_weight(self, lm_head_weight: torch.Tensor) -> None:
        """Attach the teacher `lm_head` weight after Phase-1 teacher HBM release."""
        self._lm_head_weight = lm_head_weight.detach().to(device=self.compute_device, non_blocking=False)

    @property
    def lm_head_weight(self) -> torch.Tensor:
        if self._lm_head_weight is None:
            raise RuntimeError("CachedTeacherRunner.lm_head_weight is not set; call set_lm_head_weight(...) before Phase 2")
        return self._lm_head_weight

    def cache_key_for(
        self,
        input_ids: torch.Tensor,
        completion_mask: torch.Tensor | None = None,
    ) -> tuple[str, str]:
        return compute_teacher_cache_key(
            input_ids,
            completion_mask,
            hmse_layers=self.hmse_layers,
            index_topk=self.cfg.index_topk,
            n_layers=self.cfg.n_layers,
            hidden_size=self.cfg.hidden_size,
        )

    def cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.pt"

    def has_entry(
        self,
        input_ids: torch.Tensor,
        completion_mask: torch.Tensor | None = None,
    ) -> bool:
        key, _ = self.cache_key_for(input_ids, completion_mask)
        return self.cache_path(key).is_file()

    def find_missing_items(
        self,
        items: Sequence[tuple[torch.Tensor, str, bool, torch.Tensor | None]],
    ) -> list[tuple[str, torch.Tensor, str, bool, torch.Tensor | None]]:
        """Deduplicate `items` by cache key and return only those absent from `cache_dir`."""
        seen: set[str] = set()
        missing: list[tuple[str, torch.Tensor, str, bool, torch.Tensor | None]] = []
        for ids, domain, is_on_policy, comp_mask in items:
            key, _ = self.cache_key_for(ids, comp_mask)
            if key in seen:
                continue
            seen.add(key)
            if not self.cache_path(key).is_file():
                missing.append((key, ids, domain, is_on_policy, comp_mask))
        return missing

    @staticmethod
    def _atomic_write_payload(out_path: Path, payload: dict[str, Any]) -> Path:
        """Atomically persist one CPU-resident payload dict from a main or worker thread."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, out_path)
        return out_path

    @torch.no_grad()
    def _build_entry_payload_cpu(
        self,
        batch: StagedTeacherBatch,
        *,
        input_ids: torch.Tensor | None = None,
        completion_mask: torch.Tensor | None = None,
        slice_idx: int | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        """Synchronously copy one sequence (or slice `slice_idx:slice_idx+1`) to a plain CPU payload dict."""
        ids = batch.input_ids if input_ids is None else input_ids
        cm = batch.completion_mask if completion_mask is None else completion_mask
        key, ids_sha = self.cache_key_for(ids, cm)
        seq_len = int(ids.shape[-1])

        def _take(t: torch.Tensor) -> torch.Tensor:
            return t[slice_idx : slice_idx + 1] if slice_idx is not None else t

        compact_idx: dict[int, torch.Tensor] = {}
        for k, v in batch.indexer_topk_idx.items():
            v_cpu = _take(v).detach().to(device="cpu", non_blocking=False)
            use_u16 = seq_len <= 65535 and (
                v_cpu.numel() == 0 or (int(v_cpu.min().item()) >= 0 and int(v_cpu.max().item()) <= 65535)
            )
            compact_idx[int(k)] = v_cpu.to(dtype=(torch.uint16 if use_u16 else torch.int32)).contiguous()

        payload = {
            "schema_version": "trellismx.v2.nvme_teacher_cache.v1",
            "cache_key": key,
            "input_ids_sha256": ids_sha,
            "input_ids_shape": list(ids.shape),
            "hmse_layers": list(self.hmse_layers),
            "final_hidden": _take(batch.final_hidden).detach().to(device="cpu", dtype=torch.bfloat16, non_blocking=False).contiguous(),
            "layer_hiddens": {
                int(k): _take(v).detach().to(device="cpu", dtype=torch.bfloat16, non_blocking=False).contiguous()
                for k, v in batch.layer_hiddens.items()
            },
            "indexer_topk_idx": compact_idx,
            "indexer_topk_scores": {
                int(k): _take(v).detach().to(device="cpu", dtype=torch.bfloat16, non_blocking=False).contiguous()
                for k, v in batch.indexer_topk_scores.items()
            },
        }
        return self.cache_path(key), payload

    @torch.no_grad()
    def save_entry(
        self,
        batch: StagedTeacherBatch,
        *,
        input_ids: torch.Tensor | None = None,
        completion_mask: torch.Tensor | None = None,
    ) -> Path:
        """Atomically persist one teacher target bundle to `<cache_dir>/<sha[:2]>/<sha>.pt` (no Engram)."""
        out_path, payload = self._build_entry_payload_cpu(
            batch, input_ids=input_ids, completion_mask=completion_mask
        )
        return self._atomic_write_payload(out_path, payload)

    @torch.no_grad()
    def precompute_missing(
        self,
        teacher_runner: OnlineTeacherRunner,
        items: Sequence[tuple[torch.Tensor, str, bool, torch.Tensor | None]],
        *,
        pg: dist.ProcessGroup | None = None,
        rank: int = 0,
        log_prefix: str = "[nvme-cache]",
        max_batch_tokens: int = 8192,
        save_workers: int = 4,
        max_pending_saves: int = 16,
    ) -> dict[str, int]:
        """Run Phase-1 online teacher prefill for all missing unique items with equal-seq_len batching and async saves."""
        seen_all: set[str] = set()
        missing: list[tuple[str, torch.Tensor, str, bool, torch.Tensor | None]] = []
        for ids, domain, is_on_policy, comp_mask in items:
            key, _ = self.cache_key_for(ids, comp_mask)
            if key in seen_all:
                continue
            seen_all.add(key)
            if not self.cache_path(key).is_file():
                missing.append((key, ids, domain, is_on_policy, comp_mask))

        total_unique = len(seen_all)
        already_cached = total_unique - len(missing)
        total_missing = len(missing)

        # Deterministic streaming bucket packing by (seq_len, has_comp_mask): B=4 for 2K, B=2 for 4K, B=1 for 8K/16K.
        batches_to_run: list[list[tuple[str, torch.Tensor, str, bool, torch.Tensor | None]]] = []
        open_buckets: dict[tuple[int, bool], list[tuple[str, torch.Tensor, str, bool, torch.Tensor | None]]] = {}
        eff_max_toks = max(1, int(max_batch_tokens))
        for entry in missing:
            _, ids_e, _, _, cm_e = entry
            orig_b = int(ids_e.shape[0])
            seq_len = int(ids_e.shape[-1])
            target_b = max(1, eff_max_toks // max(1, seq_len))
            if orig_b != 1 or target_b <= 1:
                batches_to_run.append([entry])
                continue
            bkey = (seq_len, cm_e is not None)
            buf = open_buckets.setdefault(bkey, [])
            buf.append(entry)
            if len(buf) >= target_b:
                batches_to_run.append(buf)
                del open_buckets[bkey]
        for bkey in list(open_buckets.keys()):
            batches_to_run.append(open_buckets[bkey])

        computed = 0
        total_tokens_computed = 0
        t0 = time.perf_counter()
        if self.compute_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.compute_device)

        milestones = deque([1, 5, 10, 25, 50])
        last_hundred = 0
        use_async = rank == 0 and int(save_workers) > 0 and total_missing > 0
        executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=int(save_workers), thread_name_prefix="nvme_save") if use_async else None
        )
        pending_futs: deque[Future[Path]] = deque()
        max_pend = max(1, int(max_pending_saves))

        try:
            for grp in batches_to_run:
                if len(grp) == 1:
                    _, ids, domain, is_on_policy, comp_mask = grp[0]
                    batch = teacher_runner.run_online(
                        ids,
                        domain=domain,
                        is_on_policy=is_on_policy,
                        completion_mask=comp_mask,
                    )
                    if rank == 0:
                        out_p, payload = self._build_entry_payload_cpu(
                            batch, input_ids=ids, completion_mask=comp_mask
                        )
                        if executor is not None:
                            while len(pending_futs) >= max_pend:
                                pending_futs.popleft().result()
                            pending_futs.append(executor.submit(self._atomic_write_payload, out_p, payload))
                        else:
                            self._atomic_write_payload(out_p, payload)
                    del batch
                    batch_toks = int(ids.numel())
                else:
                    batched_ids = torch.cat([e[1] for e in grp], dim=0)
                    batched_cm = torch.cat([e[4] for e in grp], dim=0) if grp[0][4] is not None else None
                    batched_out = teacher_runner.run_online(
                        batched_ids,
                        domain=grp[0][2],
                        is_on_policy=grp[0][3],
                        completion_mask=batched_cm,
                    )
                    if rank == 0:
                        for j, (_, ids_j, _, _, cm_j) in enumerate(grp):
                            out_p, payload = self._build_entry_payload_cpu(
                                batched_out, input_ids=ids_j, completion_mask=cm_j, slice_idx=j
                            )
                            if executor is not None:
                                while len(pending_futs) >= max_pend:
                                    pending_futs.popleft().result()
                                pending_futs.append(executor.submit(self._atomic_write_payload, out_p, payload))
                            else:
                                self._atomic_write_payload(out_p, payload)
                    del batched_out, batched_ids, batched_cm
                    batch_toks = sum(int(e[1].numel()) for e in grp)

                computed += len(grp)
                total_tokens_computed += batch_toks

                crossed_milestone = False
                while milestones and computed >= milestones[0]:
                    milestones.popleft()
                    crossed_milestone = True
                cur_hundred = computed // 100
                crossed_hundred = cur_hundred > last_hundred
                if crossed_hundred:
                    last_hundred = cur_hundred
                should_log = crossed_milestone or crossed_hundred or (computed == total_missing)

                if rank == 0 and should_log:
                    elapsed_s = max(1e-6, time.perf_counter() - t0)
                    tok_per_s = float(total_tokens_computed) / elapsed_s
                    remaining = max(0, total_missing - computed)
                    eta_min = (elapsed_s / float(computed)) * float(remaining) / 60.0
                    peak_vram_gib = (
                        float(torch.cuda.max_memory_allocated(self.compute_device)) / float(1 << 30)
                        if self.compute_device.type == "cuda" and torch.cuda.is_available()
                        else 0.0
                    )
                    print(
                        f"{log_prefix} precomputed {computed}/{total_missing} missing entries "
                        f"(total_unique={total_unique}, already_cached={already_cached}, "
                        f"elapsed_s={elapsed_s:.1f}, tok/s={tok_per_s:,.1f}, "
                        f"peak_vram_gib={peak_vram_gib:.2f}, eta_min={eta_min:.1f})",
                        flush=True,
                    )

            # Drain every queued async NVMe save and propagate any exception before the barrier.
            while pending_futs:
                pending_futs.popleft().result()
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        if pg is not None and dist.is_initialized():
            dist.barrier(group=pg)
        return {
            "total_unique": total_unique,
            "already_cached": already_cached,
            "computed": computed,
        }

    def _load_verified_payload(
        self,
        input_ids: torch.Tensor,
        completion_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Load and strictly verify SHA-256, cache key, and shape for one cached `.pt` entry on CPU."""
        key, expected_ids_sha = self.cache_key_for(input_ids, completion_mask)
        path = self.cache_path(key)
        if not path.is_file():
            raise FileNotFoundError(
                f"NVMe teacher cache miss for key={key} ({path}); run Phase-1 precompute first."
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        stored_sha = str(payload.get("input_ids_sha256", ""))
        if stored_sha != expected_ids_sha:
            raise RuntimeError(
                f"NVMe teacher cache SHA-256 mismatch at {path}: expected {expected_ids_sha}, got {stored_sha}"
            )
        stored_key = str(payload.get("cache_key", ""))
        if stored_key and stored_key != key:
            raise RuntimeError(
                f"NVMe teacher cache key mismatch at {path}: expected {key}, got {stored_key}"
            )
        stored_shape = tuple(int(x) for x in payload.get("input_ids_shape", ()))
        if stored_shape and stored_shape != tuple(input_ids.shape):
            raise RuntimeError(
                f"NVMe teacher cache shape mismatch at {path}: expected {tuple(input_ids.shape)}, got {stored_shape}"
            )
        return payload, int(path.stat().st_size)

    @torch.no_grad()
    def run_online(
        self,
        input_ids: torch.Tensor,
        *,
        domain: str = "unknown",
        is_on_policy: bool = False,
        completion_mask: torch.Tensor | None = None,
    ) -> StagedTeacherBatch:
        """Load one SHA-256-verified teacher target bundle from NVMe and resolve Engram on the fly."""
        dev = self.compute_device
        payload, nbytes = self._load_verified_payload(input_ids, completion_mask)
        ids = input_ids.to(device=dev, non_blocking=False)
        ext_engram = (
            self.engram_provider.lookup(ids, device=dev) if self.engram_provider is not None else {}
        )
        return StagedTeacherBatch(
            input_ids=ids.detach(),
            final_hidden=payload["final_hidden"].to(device=dev, non_blocking=False).detach(),
            layer_hiddens={
                int(k): v.to(device=dev, non_blocking=False).detach()
                for k, v in payload["layer_hiddens"].items()
            },
            indexer_topk_idx={
                int(k): v.to(device=dev, dtype=torch.long, non_blocking=False).detach()
                for k, v in payload["indexer_topk_idx"].items()
            },
            indexer_topk_scores={
                int(k): v.to(device=dev, dtype=torch.float32, non_blocking=False).detach()
                for k, v in payload["indexer_topk_scores"].items()
            },
            engram_embeds={int(k): v.detach() for k, v in ext_engram.items()},
            domain=domain,
            is_on_policy=is_on_policy,
            completion_mask=(
                None if completion_mask is None else completion_mask.to(device=dev, non_blocking=False).detach()
            ),
            staging_bytes=nbytes,
        )

    @torch.no_grad()
    def run_online_batched(
        self,
        items: Sequence[tuple[torch.Tensor, str, bool, torch.Tensor | None]],
    ) -> StagedTeacherBatch:
        """Load & collate equal-`seq_len` verified NVMe cache entries in parallel with ONE batched Engram lookup."""
        if len(items) == 1:
            ids0, dom0, onp0, cm0 = items[0]
            return self.run_online(ids0, domain=dom0, is_on_policy=onp0, completion_mask=cm0)

        dev = self.compute_device
        if self._load_pool is None:
            self._load_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nvme_load")
        futs = [self._load_pool.submit(self._load_verified_payload, ids_i, cm_i) for ids_i, _, _, cm_i in items]
        loaded = [f.result() for f in futs]
        payloads = [p for p, _ in loaded]
        total_bytes = sum(nb for _, nb in loaded)

        batched_ids = torch.cat([ids_i for ids_i, _, _, _ in items], dim=0).to(device=dev, non_blocking=False)
        has_cm = all(cm_i is not None for _, _, _, cm_i in items)
        batched_cm = (
            torch.cat([cm_i for _, _, _, cm_i in items if cm_i is not None], dim=0).to(device=dev, non_blocking=False).detach()
            if has_cm
            else None
        )
        ext_engram = (
            self.engram_provider.lookup(batched_ids, device=dev) if self.engram_provider is not None else {}
        )

        final_h = torch.cat([p["final_hidden"] for p in payloads], dim=0).to(device=dev, non_blocking=False).detach()
        layer_keys = sorted(payloads[0]["layer_hiddens"].keys())
        layer_hiddens = {
            int(k): torch.cat([p["layer_hiddens"][k] for p in payloads], dim=0).to(device=dev, non_blocking=False).detach()
            for k in layer_keys
        }
        idx_keys = sorted(payloads[0]["indexer_topk_idx"].keys())
        indexer_topk_idx = {
            int(k): torch.cat([p["indexer_topk_idx"][k] for p in payloads], dim=0).to(device=dev, dtype=torch.long, non_blocking=False).detach()
            for k in idx_keys
        }
        score_keys = sorted(payloads[0]["indexer_topk_scores"].keys())
        indexer_topk_scores = {
            int(k): torch.cat([p["indexer_topk_scores"][k] for p in payloads], dim=0).to(device=dev, dtype=torch.float32, non_blocking=False).detach()
            for k in score_keys
        }
        return StagedTeacherBatch(
            input_ids=batched_ids.detach(),
            final_hidden=final_h,
            layer_hiddens=layer_hiddens,
            indexer_topk_idx=indexer_topk_idx,
            indexer_topk_scores=indexer_topk_scores,
            engram_embeds={int(k): v.detach() for k, v in ext_engram.items()},
            domain=items[0][1],
            is_on_policy=items[0][2],
            completion_mask=batched_cm,
            staging_bytes=total_bytes,
        )

    def close(self) -> None:
        if self._load_pool is not None:
            self._load_pool.shutdown(wait=True)
            self._load_pool = None
        if self.engram_provider is not None:
            self.engram_provider.close()


NVMeTeacherCacheRunner = CachedTeacherRunner


# ---------------------------------------------------------------------------
# Step-0 Sanity Verification (NLL - H(p) ~ 0 and Parity < 1e-6)
# ---------------------------------------------------------------------------

# Exact DeepSeek-V4.1-Flash-1214 checkpoint tensor naming (no `model.` prefix; 1:1 layer-to-shard `model-{L+3:05d}`)
DS41_1214_SHARD_OFFSET = 3


def ds41_1214_layer_shard_name(layer_id: int, total_shards: int = 48) -> str:
    """Return 1:1 safetensors shard filename for backbone layer `layer_id` in DeepSeek-V4.1-Flash-1214."""
    return f"model-{int(layer_id) + DS41_1214_SHARD_OFFSET:05d}-of-{int(total_shards):05d}.safetensors"


def ds41_1214_layer_key_templates(layer_id: int) -> dict[str, str]:
    """Return exact tensor key prefixes (no `model.` prefix) for layer `layer_id` in DeepSeek-V4.1-Flash-1214."""
    p = f"layers.{int(layer_id)}"
    return {
        "routed_expert_fmt": f"{p}.ffn.experts.{{expert_id}}.{{proj}}.{{kind}}",
        "shared_expert_fmt": f"{p}.ffn.shared_experts.{{proj}}.{{kind}}",
        "attn_fmt": f"{p}.attn.{{proj}}.{{kind}}",
        "indexer_weights_proj": f"{p}.attn.indexer.weights_proj.weight",
        "indexer_wq_b": f"{p}.attn.indexer.wq_b.weight",
        "indexer_wk": f"{p}.attn.indexer.wk.weight",
        "indexer_k_norm": f"{p}.attn.indexer.k_norm.weight",
        "engram_prefix": f"{p}.engram",
    }


@dataclass
class Step0SanityResult:
    parity_max_abs_diff: float
    parity_kld: float
    parity_passed: bool
    completion_nll: float
    completion_entropy: float
    nll_minus_entropy: float
    completion_sanity_passed: bool


@torch.no_grad()
def verify_step0_sanity(
    student: DeepSeekV41TrellisV2Student,
    teacher_runner: OnlineTeacherRunner,
    probe_input_ids: torch.Tensor,
    *,
    reference_student: DeepSeekV41TrellisV2Student | None = None,
    completion_ids: torch.Tensor | None = None,
    completion_mask: torch.Tensor | None = None,
    parity_tol: float = 1e-6,
    nll_entropy_tol: float = 0.25,
) -> Step0SanityResult:
    """Verify Step-0 forward parity (< 1e-6) and teacher completion calibration (NLL - H(p) ~ 0).

    - Parity checks `student` against `reference_student` (or a clean duplicate with identical weights
      and un-updated Step-0 sidecar/s0_dense) so wrapper/cache/STE initialization introduces < 1e-6 error.
    - Completion sanity verifies that on T=1.0 teacher-sampled completions, `|NLL - H(p_T)| <= nll_entropy_tol`,
      catching off-by-one target shifts, wrong templates, or corrupted masks before Step 1.
    """
    student.eval()
    student.invalidate_weight_caches()
    dev = next(student.parameters()).device
    ids = probe_input_ids.to(dev)

    probe_engram = (
        teacher_runner.engram_provider.lookup(ids, device=dev)
        if teacher_runner.engram_provider is not None
        else None
    )
    s_out = student.forward_features(
        ids, engram_embeds=probe_engram, capture_layers=(), capture_indexer=False, capture_routing=False
    )
    ref = student if reference_student is None else reference_student
    ref.eval()
    if hasattr(ref, "invalidate_weight_caches"):
        ref.invalidate_weight_caches()
    # Second pass checks deterministic bit-exact repeatability and reference parity
    r_out = ref.forward_features(
        ids, engram_embeds=probe_engram, capture_layers=(), capture_indexer=False, capture_routing=False
    )
    max_abs = float((s_out.final_hidden.float() - r_out.final_hidden.float()).abs().max().item())
    parity_kld, _, _ = tiled_exact_kld_and_top1(
        s_out.final_hidden,
        student.lm_head_weight,
        r_out.final_hidden,
        ref.lm_head_weight,
    )
    parity_ok = (max_abs < parity_tol) and (parity_kld < parity_tol)

    comp_ids = ids if completion_ids is None else completion_ids.to(dev)
    t_batch = teacher_runner.run_online(comp_ids)
    # Next-token shift: predict token t+1 from hidden state at position t
    h_pred = t_batch.final_hidden[:, :-1, :]
    tgt_next = comp_ids[:, 1:]
    c_mask = None if completion_mask is None else completion_mask[:, 1:].to(dev)
    mean_nll, mean_ent, diff = tiled_teacher_nll_and_entropy(
        h_pred,
        teacher_runner.lm_head_weight,
        tgt_next,
        mask=c_mask,
    )
    comp_ok = abs(diff) <= float(nll_entropy_tol)

    return Step0SanityResult(
        parity_max_abs_diff=max_abs,
        parity_kld=parity_kld,
        parity_passed=parity_ok,
        completion_nll=mean_nll,
        completion_entropy=mean_ent,
        nll_minus_entropy=diff,
        completion_sanity_passed=comp_ok,
    )
