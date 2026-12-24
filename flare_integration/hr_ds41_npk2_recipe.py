# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash-1214 TrellisMX v2 (procedural NPK 2.0) export recipe and runtime modules.

Implements the frozen ``trellismx.v2.procedural-npk2.v3`` contract for ``hyperflare-recipes``:
- Decoupled 3-matrix routed MoE layers (independent ``r_gate``, ``r_up``, ``r_down`` rates in
  ``{r20, r25, r30, r35, r40}``) with constant ``sfb = 127`` inside QMMA, per-expert per-row
  FP16 epilogue scales ``s0`` (``228,065,280 B = 217.50 MiB/GPU`` at ``TP=2``, distinct from
  shared ``down_svh`` applied in ``PostFFN``), and 64-bit per-rank byte offsets
  ``expert_byte_offsets_i64[E, 3]``.
- Coupled block Hadamard transforms (``H512`` on hidden dimension and ``H128`` on local
  intermediate dimension guarded to ``local_intermediate % 128 == 0``; ``TP=4`` with
  ``I_tp4 = 576`` requires ``H64`` alongside ``K64`` ring stride).
- Per-row FP16 ``s0_dense`` scales on un-rotated dense MXFP8 MLA and shared-expert projections
  (``4,613,120 B = 4.40 MiB`` total, ``< 5 MiB``) with zero-copy ``uint8`` views for
  ``float8_e8m0fnu`` tensors crossing mutable custom ops.
- Rank-64 BF16 per-layer MoE residual sidecar ``U_l (V_l^T x)`` in the unrotated pre-FFN
  hidden basis: either ``pre_allreduce_sharded`` (``26,214,400 B = 25.00 MiB/GPU`` at ``TP=2``,
  split ``r=32`` per rank strictly before MLP Push-v2 AllReduce) or
  ``post_allreduce_replicated`` (``52,428,800 B = 50.00 MiB/GPU`` if applied after AllReduce).
- LocalSpark v4 ``pre_mtp0`` ``GlobalKVTap`` and ``MTP-D`` step-indexed draft adapters
  (``< 15 MiB`` total).
- Fail-closed export gate enforcing ``--mtp-only``, hard zero host experts (no silent offload
  fallback), ``prefill_chunk >= 8192`` with explicit ``480 MiB`` FC2 scratch accounting,
  ``>= 14.5M`` pure-VRAM ``DCP=2`` KV capacity, VA reservation bounds, 4-mount disk isolation,
  zero-offset owned rank storage, static TorchDynamo guards without Python-value rate branches,
  and silicon/codec cache keys ``(major, minor, active_sm_count, codec_lock_sha256, tp_size, ...)``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ALLOWED_GLOBAL_KV_TAP_PLACEMENTS",
    "ALLOWED_SIDECAR_PLACEMENTS",
    "BIT_MODE_CONSTANTS",
    "C_CONST",
    "CODEC_LABEL",
    "CODEC_VARIANT",
    "CORE_STORAGE_RESERVATION_BYTES",
    "CORE_STORAGE_VA_HALF_CEILING_BYTES",
    "DISPLAY_NAME",
    "DS41_ALL8_INDEX_KV_PAGE_BYTES",
    "DS41_ENGRAM_LAYERS",
    "DS41_EXTRA_4_INDEX_PAGE_BYTES",
    "DS41_FC2_CHUNK8192_SCRATCH_BYTES",
    "DS41_HIDDEN_SIZE",
    "DS41_INDEX_SOURCE_LAYERS",
    "DS41_INTERMEDIATE_FULL",
    "DS41_INTERMEDIATE_TP2",
    "DS41_INTERMEDIATE_TP4",
    "DS41_KV_PAGE_BYTES",
    "DS41_KV_PAGE_TOKENS",
    "DS41_KV_SOURCE_LAYERS",
    "DS41_NUM_EXPERTS",
    "DS41_NUM_LAYERS",
    "DS41_ROUTED_PARAMS_TOTAL",
    "DS41_STATE_ROW_BYTES_SPEC",
    "DS41_SUPPORTED_WORLD_SIZES",
    "DS41_SWIGLU_LIMIT",
    "DS41_TOP_K",
    "DS41_VOCAB_SIZE",
    "HB0_HI",
    "HB0_LO",
    "HB1_HI",
    "HB1_LO",
    "INFERENCE_SCHEMA_CODEC",
    "MAX_MTP_D_BYTES",
    "MAX_S0_DENSE_BYTES",
    "MIN_DCP2_KV_TOKENS",
    "NPK2_DEFAULT_GAINS",
    "NPK2_RATE_BY_CODE",
    "NPK2_RATE_SPECS",
    "PAL_HB16",
    "QMMA_SFB_UNITY",
    "S0_FROZEN_DTYPE",
    "SCHEMA_VERSION",
    "TARGET_MODEL_REPO",
    "TRELLIS_M",
    "TRELLIS_S_BITS",
    "TRELLIS_T",
    "TRELLIS_U",
    "TRELLIS_V",
    "DenseMXFP8Projection",
    "DiskIsolationReport",
    "EngramResidualTable",
    "ExportGateError",
    "KVIndexSourceHook",
    "LocalSparkV4DraftModule",
    "MTPDStepAdapters",
    "NPK2ExpertLayerPayload",
    "NPK2MoELayer",
    "NPK2RateSpec",
    "PreMTP0GlobalKVTap",
    "Rank64ResidualSidecar",
    "SiliconDeviceSpec",
    "SyntheticDS41NPK2Model",
    "TrellisMXv2ExportConfig",
    "VRAMBudgetReport",
    "ZeroAddendDeduplicator",
    "as_uint8_custom_op_view",
    "audit_static_dynamo_guards",
    "block_hadamard_transform",
    "build_npk2_manifest",
    "build_synthetic_2layer_npk2_model",
    "build_synthetic_npk2_payload_tp2",
    "check_four_mount_disk_isolation",
    "check_mixed_silicon_compatibility",
    "codec_lock_digest",
    "compute_expert_byte_offsets_i64",
    "compute_vram_kv_budget",
    "decode_payload_expert_weights",
    "decode_utcvq2_bit_ring",
    "encode_utcvq2_canonical_words",
    "evaluate_export_gate",
    "materialize_rank_slice",
    "pack_ring_words_to_bytes",
    "reshard_npk2_layer_payload",
    "sm_silicon_cache_key",
    "validate_hadamard_and_ring_alignment",
    "validate_ring_stride_alignment",
    "verify_distinct_owned_storage",
    "verify_zero_offset_state",
]

# ---------------------------------------------------------------------------
# Frozen TrellisMX v2 (procedural NPK 2.0) contract constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "trellismx.v2.procedural-npk2.v3"
DISPLAY_NAME = "TrellisMX v2 (procedural NPK 2.0)"
CODEC_LABEL = "procedural-npk2"
INFERENCE_SCHEMA_CODEC = "procedural_utcvq2"
CODEC_VARIANT = "utcvq2-direct-u4096"
TARGET_MODEL_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
S0_FROZEN_DTYPE = "float16"

DS41_NUM_LAYERS = 40
DS41_NUM_EXPERTS = 384
DS41_HIDDEN_SIZE = 5120
DS41_INTERMEDIATE_FULL = 2304
DS41_INTERMEDIATE_TP2 = 1152
DS41_INTERMEDIATE_TP4 = 576
DS41_TOP_K = 6
DS41_VOCAB_SIZE = 129280
DS41_ENGRAM_LAYERS: tuple[int, ...] = (1, 14)
DS41_KV_SOURCE_LAYERS: tuple[int, ...] = (2, 8, 14, 20)
DS41_INDEX_SOURCE_LAYERS: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
DS41_SWIGLU_LIMIT = 10.0
DS41_SUPPORTED_WORLD_SIZES: tuple[int, ...] = (1, 2, 3, 4, 6)

# Exact routed expert parameter count: 40 * 384 * 3 * 5120 * 2304 = 543,581,798,400.
DS41_ROUTED_PARAMS_TOTAL = (
    DS41_NUM_LAYERS * DS41_NUM_EXPERTS * 3 * DS41_HIDDEN_SIZE * DS41_INTERMEDIATE_FULL
)

# Exact DeepSeek-V4.1 KV page geometry from pool.py / recipe.py:
#   kv_source_layers = [2, 8, 14, 20], compress_ratios = [2, 2, 2, 1]
#   records per 128-token page = 64 + 64 + 64 + 128 = 320
#   record bytes = 288 (compressed latent) + 68 (index) = 356 B
#   page_bytes (4 KV+index source layers) = 320 * 356 = 113,920 B per 128 tokens (890 B/token).
#   Additional 4 index-only source layers [24, 28, 32, 36] at ratio=1:
#   4 * 128 * 68 = 34,816 B per 128 tokens -> 148,736 B per 128 tokens (1,162 B/token) total.
DS41_KV_PAGE_TOKENS = 128
DS41_KV_PAGE_BYTES = 113_920
DS41_EXTRA_4_INDEX_PAGE_BYTES = 4 * DS41_KV_PAGE_TOKENS * 68
DS41_ALL8_INDEX_KV_PAGE_BYTES = DS41_KV_PAGE_BYTES + DS41_EXTRA_4_INDEX_PAGE_BYTES
DS41_STATE_ROW_BYTES_SPEC = 3_043_840

# Exact BF16 per-route FC2 materialization scratch at prefill_chunk=8192, top_k=6, H=5120:
#   8192 * 6 * 5120 * 2 B = 503,316,480 B = 480.00 MiB.
DS41_FC2_CHUNK8192_SCRATCH_BYTES = 8192 * DS41_TOP_K * DS41_HIDDEN_SIZE * 2

# Hardware and reservation constants.
CORE_STORAGE_RESERVATION_BYTES = 1 << 40  # 1 TiB virtual reservation per rank
CORE_STORAGE_VA_HALF_CEILING_BYTES = CORE_STORAGE_RESERVATION_BYTES // 2  # 512 GiB
RTX_PRO_6000_USABLE_VRAM_BYTES = 97_288 * (1 << 20)  # 97,288 MiB per RTX PRO 6000 Blackwell

# Export gate caps and floors.
MIN_DCP2_KV_TOKENS = 14_500_000
MAX_S0_DENSE_BYTES = 5 * (1 << 20)  # < 5 MiB total
MAX_MTP_D_BYTES = 15 * (1 << 20)  # < 15 MiB total
REQUIRED_PREFILL_CHUNK = 8192

# Frozen UTCVQ2-E4M3 trellis codec constants.
TRELLIS_V = 2
TRELLIS_T = 256
TRELLIS_M = 128
TRELLIS_U = 4096
TRELLIS_S_BITS = 12
QMMA_SFB_UNITY = 127

PAL_HB16: tuple[int, ...] = (
    0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10,
    0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20,
)
HB0_LO = 0x08040400
HB0_HI = 0x10100C0C
HB1_LO = 0x18181414
HB1_HI = 0x201C1C18

C_CONST = 0x85EBCA6B
BIT_MODE_CONSTANTS: Mapping[str, int] = {
    "direct": 0x61C86A4D,
    "monokor": 0x61C86A4D,
}

ALLOWED_GLOBAL_KV_TAP_PLACEMENTS = frozenset({
    "pre_mtp0",
    "pre_mtp1_ffn",
    "pre_mtp2_ffn",
    "post_mtp2",
})
ALLOWED_SIDECAR_PLACEMENTS = frozenset({
    "pre_allreduce_sharded",
    "post_allreduce_replicated",
})


@dataclass(frozen=True)
class NPK2RateSpec:
    """Rate specification in the 5-rate UTCVQ2-E4M3 menu."""

    name: str
    code: int
    bpw: float
    k_step: int
    window_bits: int
    states: int
    ring_bits: int
    tile_bytes: int


NPK2_RATE_SPECS: Mapping[str, NPK2RateSpec] = {
    "r20": NPK2RateSpec("r20", 0, 2.0, 4, 16, 4096, 512, 64),
    "r25": NPK2RateSpec("r25", 1, 2.5, 5, 17, 4096, 640, 80),
    "r30": NPK2RateSpec("r30", 2, 3.0, 6, 18, 4096, 768, 96),
    "r35": NPK2RateSpec("r35", 3, 3.5, 7, 19, 4096, 896, 112),
    "r40": NPK2RateSpec("r40", 4, 4.0, 8, 20, 4096, 1024, 128),
}
NPK2_RATE_BY_CODE: Mapping[int, NPK2RateSpec] = {spec.code: spec for spec in NPK2_RATE_SPECS.values()}
NPK2_DEFAULT_GAINS: Mapping[str, float] = {
    "r20": 1.0,
    "r25": 1.0,
    "r30": 1.0,
    "r35": 1.0,
    "r40": 1.0,
}

# Exact per-layer dense MXFP8 output rows for DeepSeek-V4.1-Flash-1214 (TEXT_GEOMETRY):
#   wq_a (1280) + wq_b (64*512=32768) + wkv (512+64=576) + wo_a (8*1024=8192)
#   + wo_b (5120) + shared_w1 (2304) + shared_w3 (2304) + shared_w2 (5120) = 57,664 rows.
DS41_DENSE_S0_FULL_ROWS_PER_LAYER = 1280 + 32768 + 576 + 8192 + 5120 + 2304 + 2304 + 5120
DS41_DENSE_S0_TP2_ROWS_PER_LAYER = 1280 + 16384 + 576 + 4096 + 5120 + 1152 + 1152 + 5120


class ExportGateError(ValueError):
    """Raised when a TrellisMX v2 export configuration violates a fail-closed gate."""


# ---------------------------------------------------------------------------
# Custom ops with uint8 view for float8_e8m0fnu scales (Inductor safe)
# ---------------------------------------------------------------------------

def as_uint8_custom_op_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy ``uint8`` view for ``float8_e8m0fnu`` tensors crossing mutable custom ops.

    TorchInductor ``pattern_matcher`` excludes ``torch.float8_e8m0fnu`` from
    ``SUPPORTED_DTYPES``, leaving ``auto_functionalized_v2`` nodes unremoved if passed directly.
    Viewing as ``torch.uint8`` preserves identical storage and ``data_ptr()`` with zero copies.
    """
    if hasattr(torch, "float8_e8m0fnu") and tensor.dtype == torch.float8_e8m0fnu:
        return tensor.view(torch.uint8)
    return tensor


@torch.library.custom_op(
    "trellismx_v2::npk2_dense_epilogue_u8",
    mutates_args=("out",),
)
def _npk2_dense_epilogue_u8(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale_u8: torch.Tensor,
    s0_dense: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Apply block-32 UE8M0 weight scale (passed as ``uint8`` view) and FP16 ``s0_dense`` epilogue."""
    if w_scale_u8.dtype != torch.uint8:
        raise TypeError(f"w_scale_u8 must be torch.uint8, got {w_scale_u8.dtype}")
    out_features, in_features = w_q.shape
    block = in_features // w_scale_u8.shape[-1]
    exp_unbiased = w_scale_u8.to(torch.int32) - 127
    scale_f32 = torch.ldexp(
        torch.ones(w_scale_u8.shape, dtype=torch.float32, device=w_q.device),
        exp_unbiased,
    )
    w_deq = (
        w_q.to(torch.float32).reshape(out_features, w_scale_u8.shape[-1], block)
        * scale_f32.unsqueeze(-1)
    ).reshape(out_features, in_features)
    y = F.linear(x.to(torch.float32), w_deq)
    y = y * s0_dense.to(torch.float32)
    out.copy_(y.to(out.dtype))


@_npk2_dense_epilogue_u8.register_fake
def _fake_npk2_dense_epilogue_u8(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale_u8: torch.Tensor,
    s0_dense: torch.Tensor,
    out: torch.Tensor,
) -> None:
    return None


@torch.library.custom_op(
    "trellismx_v2::npk2_post_ffn_sidecar_fuse",
    mutates_args=("combined_out",),
)
def _npk2_post_ffn_sidecar_fuse(
    routed_out: torch.Tensor,
    shared_out: torch.Tensor,
    x_norm: torch.Tensor,
    sidecar_v: torch.Tensor,
    sidecar_u: torch.Tensor,
    down_svh: torch.Tensor,
    combined_out: torch.Tensor,
) -> None:
    """Fuse routed output, ``down_svh`` boundary vector, shared output, and Rank-64 BF16 sidecar.

    ``x_norm`` is in the unrotated hidden basis. When ``sidecar_placement == "pre_allreduce_sharded"``,
    each TP rank passes its zero-offset ``r_local = 64 // TP`` slice so the subsequent MLP
    Push-v2 AllReduce sums ``sum_r U_r (V_r^T x_norm) == U (V^T x_norm)`` across ranks.
    """
    routed_scaled = routed_out.to(torch.float32) * down_svh.to(torch.float32)
    low = F.linear(x_norm.to(torch.float32), sidecar_v.to(torch.float32))
    sidecar_term = F.linear(low, sidecar_u.to(torch.float32))
    total = routed_scaled + shared_out.to(torch.float32) + sidecar_term
    combined_out.copy_(total.to(combined_out.dtype))


@_npk2_post_ffn_sidecar_fuse.register_fake
def _fake_npk2_post_ffn_sidecar_fuse(
    routed_out: torch.Tensor,
    shared_out: torch.Tensor,
    x_norm: torch.Tensor,
    sidecar_v: torch.Tensor,
    sidecar_u: torch.Tensor,
    down_svh: torch.Tensor,
    combined_out: torch.Tensor,
) -> None:
    return None


# ---------------------------------------------------------------------------
# AOT preflight helpers: zero-offset owned rank materialization, silicon/codec
# cache key, buffer deduplication, disk isolation, and static AST guard audit
# ---------------------------------------------------------------------------

def materialize_rank_slice(tensor: torch.Tensor, *, use_persistent_storage: bool = True) -> torch.Tensor:
    """Materialize a rank-sliced tensor as a contiguous, independently owned zero-offset buffer.

    Uses ``ignition.preparation.persistent.persistent_copy`` when an active CoreStorage arena is
    present and ``use_persistent_storage=True``; otherwise clones into a freshly allocated
    contiguous storage. Every returned tensor satisfies ``is_contiguous() and storage_offset() == 0``
    and never aliases its source storage.
    """
    contig = tensor.contiguous()
    if use_persistent_storage and contig.is_cuda:
        try:
            from ignition.preparation.core_storage import active_core_storage
            from ignition.preparation.persistent import persistent_copy

            if active_core_storage() is not None:
                out = persistent_copy(contig)
                if out.storage_offset() != 0 or not out.is_contiguous():
                    raise RuntimeError(
                        f"persistent_copy returned non-zero offset ({out.storage_offset()}) or non-contiguous tensor"
                    )
                return out
        except ImportError:
            pass
    # Always clone when sharing underlying storage with the caller's view so Rank 1 owns storage.
    if (
        contig.storage_offset() != 0
        or contig.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
    ):
        contig = contig.clone()
    if contig.storage_offset() != 0 or not contig.is_contiguous():
        raise RuntimeError(
            f"materialize_rank_slice failed zero-offset invariant: offset={contig.storage_offset()}"
        )
    return contig


def verify_zero_offset_state(tensors: Mapping[str, torch.Tensor]) -> list[str]:
    """Return any tensor names violating ``storage_offset() == 0`` or contiguity."""
    violations: list[str] = []
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.storage_offset() != 0 or not tensor.is_contiguous():
            violations.append(
                f"{name}: storage_offset={tensor.storage_offset()}, contiguous={tensor.is_contiguous()}"
            )
    return violations


def verify_distinct_owned_storage(
    rank0_tensors: Mapping[str, torch.Tensor],
    rank1_tensors: Mapping[str, torch.Tensor],
) -> list[str]:
    """Verify Rank 0 and Rank 1 tensors do not share underlying ``UntypedStorage`` pointers."""
    violations: list[str] = []
    r0_ptrs = {
        t.untyped_storage().data_ptr(): name
        for name, t in rank0_tensors.items()
        if isinstance(t, torch.Tensor) and t.numel() > 0
    }
    for name, t in rank1_tensors.items():
        if not isinstance(t, torch.Tensor) or t.numel() == 0:
            continue
        ptr = t.untyped_storage().data_ptr()
        if ptr in r0_ptrs:
            violations.append(f"rank1.{name} aliases rank0.{r0_ptrs[ptr]} untyped_storage ptr={ptr:#x}")
    return violations


@dataclass(frozen=True)
class SiliconDeviceSpec:
    """Hardware identity tuple separating silicon properties from product marketing strings."""

    name: str
    major: int
    minor: int
    multi_processor_count: int
    total_memory_bytes: int = RTX_PRO_6000_USABLE_VRAM_BYTES
    active_sm_count: int | None = None

    @property
    def effective_sm_count(self) -> int:
        """Active SM count accounting for Green Context partitioning (e.g. 184 vs 188 physical SMs)."""
        return int(self.multi_processor_count if self.active_sm_count is None else self.active_sm_count)

    @classmethod
    def from_cuda_device(
        cls,
        device: torch.device | int = 0,
        *,
        active_sm_count: int | None = None,
    ) -> "SiliconDeviceSpec":
        props = torch.cuda.get_device_properties(device)
        return cls(
            name=str(props.name),
            major=int(props.major),
            minor=int(props.minor),
            multi_processor_count=int(props.multi_processor_count),
            total_memory_bytes=int(props.total_memory),
            active_sm_count=active_sm_count,
        )


def codec_lock_digest(
    *,
    bit_mode: str = "direct",
    gains: Mapping[str, float] = NPK2_DEFAULT_GAINS,
    s0_dtype: str = S0_FROZEN_DTYPE,
    ring_stride: int = 64,
    hadamard_i: int = 128,
) -> str:
    """Return a compile-time SHA-256 identity locking codec mode, constants, gains, and layout."""
    if bit_mode not in BIT_MODE_CONSTANTS:
        raise ValueError(f"unsupported bit_mode {bit_mode!r}")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "codec": CODEC_LABEL,
        "bit_mode": bit_mode,
        "M_CONST": BIT_MODE_CONSTANTS[bit_mode],
        "C_CONST": C_CONST,
        "pal_hb16": list(PAL_HB16),
        "sfb_unity": QMMA_SFB_UNITY,
        "s0_dtype": s0_dtype,
        "ring_stride": int(ring_stride),
        "hadamard_i": int(hadamard_i),
        "gain": {k: float(gains[k]) for k in sorted(NPK2_RATE_SPECS)},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def sm_silicon_cache_key(
    spec: SiliconDeviceSpec,
    *,
    namespace: str = SCHEMA_VERSION,
    codec_lock_sha256: str | None = None,
    tp_size: int = 2,
    rate_set: Sequence[str] = ("r20", "r25", "r30", "r35", "r40"),
    local_shapes: Mapping[str, int] | None = None,
    toolchain_version: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic AOT cache key from silicon, active SM count, codec lock, and TP geometry.

    Excludes ``spec.name`` so identical-silicon Max-Q and Workstation Blackwell cards with the same
    ``(major, minor, active_sm_count)`` share compiled AOT forwards, while distinguishing 184-SM
    Green Context partitions from 188-SM unpartitioned runs and rejecting codec/shape drift.
    """
    lock = codec_lock_sha256 if codec_lock_sha256 is not None else codec_lock_digest()
    payload = {
        "namespace": namespace,
        "silicon": [int(spec.major), int(spec.minor), int(spec.effective_sm_count)],
        "codec_lock_sha256": lock,
        "tp_size": int(tp_size),
        "rate_set": sorted(str(r) for r in rate_set),
        "local_shapes": dict(sorted((local_shapes or {}).items())),
        "toolchain_version": str(toolchain_version or torch.__version__),
        "options": dict(sorted((options or {}).items())),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def check_mixed_silicon_compatibility(devices: Sequence[SiliconDeviceSpec]) -> tuple[bool, str]:
    """Verify all ranks share identical ``(major, minor, effective_sm_count)`` silicon."""
    if not devices:
        return False, "no target devices provided"
    ref = (devices[0].major, devices[0].minor, devices[0].effective_sm_count)
    for idx, dev in enumerate(devices[1:], start=1):
        sig = (dev.major, dev.minor, dev.effective_sm_count)
        if sig != ref:
            return (
                False,
                f"rank {idx} ({dev.name}) silicon {sig} does not match rank 0 ({devices[0].name}) silicon {ref}",
            )
    names = sorted({d.name for d in devices})
    return True, f"compatible silicon {ref} across {len(devices)} rank(s): {names}"


class ZeroAddendDeduplicator:
    """Deduplicate read-only all-reduce zero addend buffers by ``(shape, stride, dtype, device)``."""

    def __init__(self) -> None:
        self._cache: dict[tuple[tuple[int, ...], tuple[int, ...], torch.dtype, str], torch.Tensor] = {}

    def get(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        dummy_stride = _contiguous_stride(shape)
        key = (tuple(shape), dummy_stride, dtype, str(device))
        buf = self._cache.get(key)
        if buf is None:
            buf = materialize_rank_slice(torch.zeros(shape, dtype=dtype, device=device))
            self._cache[key] = buf
        return buf

    @property
    def num_buffers(self) -> int:
        return len(self._cache)


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


@dataclass(frozen=True)
class DiskIsolationReport:
    """Free-space audit across the four Flare export staging paths."""

    ok: bool
    path_mounts: dict[str, int]
    mount_free_bytes: dict[int, int]
    mount_required_bytes: dict[int, int]
    errors: tuple[str, ...]


def check_four_mount_disk_isolation(
    *,
    extents: str | Path,
    kc: str | Path,
    assembly: str | Path,
    core_cache: str | Path,
    required_bytes_by_role: Mapping[str, int] | None = None,
) -> DiskIsolationReport:
    """Verify free space across ``extents``, ``kc``, ``assembly``, and ``core_cache`` mounts.

    Paths sharing a single filesystem device have their required byte budgets summed against that
    filesystem's available space so shared-mount overflows fail closed before compilation starts.
    """
    defaults = {
        "extents": 20 << 30,
        "kc": 16 << 30,
        "assembly": 180 << 30,
        "core_cache": 32 << 30,
    }
    reqs = dict(defaults)
    if required_bytes_by_role is not None:
        reqs.update({str(k): int(v) for k, v in required_bytes_by_role.items()})

    roles = {
        "extents": Path(extents),
        "kc": Path(kc),
        "assembly": Path(assembly),
        "core_cache": Path(core_cache),
    }
    path_mounts: dict[str, int] = {}
    mount_free: dict[int, int] = {}
    mount_required: dict[int, int] = {}
    errors: list[str] = []

    for role, raw_path in roles.items():
        probe = raw_path.expanduser()
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if not probe.exists():
            errors.append(f"{role} path {raw_path} has no existing parent directory")
            continue
        dev_id = os.stat(probe).st_dev
        usage = shutil.disk_usage(probe)
        path_mounts[role] = dev_id
        mount_free[dev_id] = int(usage.free)
        mount_required[dev_id] = mount_required.get(dev_id, 0) + int(reqs[role])

    for dev_id, needed in mount_required.items():
        free = mount_free.get(dev_id, 0)
        if free < needed:
            sharing = sorted(r for r, d in path_mounts.items() if d == dev_id)
            errors.append(
                f"filesystem st_dev={dev_id} serving {sharing} has {free / (1 << 30):.2f} GiB free, "
                f"requires {needed / (1 << 30):.2f} GiB"
            )

    return DiskIsolationReport(
        ok=not errors,
        path_mounts=path_mounts,
        mount_free_bytes=mount_free,
        mount_required_bytes=mount_required,
        errors=tuple(errors),
    )


_FORBIDDEN_TRACED_METHODS = frozenset({
    "forward",
    "prefill_forward",
    "decode_verify_forward",
    "draft_step",
    "verify",
    "prefetch",
})


def audit_static_dynamo_guards(source_path: str | Path) -> list[str]:
    """AST-audit traced execution methods for forbidden dynamic Dynamo guard patterns.

    Rejects ``inspect.signature``, ``callable(...)``, and branching on ``stream_handle`` inside
    methods named in ``_FORBIDDEN_TRACED_METHODS``.
    """
    tree = ast.parse(Path(source_path).read_text(encoding="utf-8"), filename=str(source_path))
    violations: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name not in _FORBIDDEN_TRACED_METHODS:
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name) and sub.func.id == "callable":
                    violations.append(f"{node.name}:{sub.lineno}: forbidden callable() in traced method")
                elif (
                    isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "signature"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "inspect"
                ):
                    violations.append(f"{node.name}:{sub.lineno}: forbidden inspect.signature() in traced method")
            elif isinstance(sub, (ast.If, ast.IfExp)):
                for cond_node in ast.walk(sub.test):
                    if (isinstance(cond_node, ast.Name) and "stream_handle" in cond_node.id) or (
                        isinstance(cond_node, ast.Attribute) and "stream_handle" in cond_node.attr
                    ):
                        violations.append(
                            f"{node.name}:{sub.lineno}: forbidden branch on dynamic stream_handle"
                        )
                        break
    return violations


# ---------------------------------------------------------------------------
# Frozen UTCVQ2-E4M3 bit-ring codec & coupled Hadamard transforms
# ---------------------------------------------------------------------------

def validate_ring_stride_alignment(local_intermediate: int, ring_stride: int) -> None:
    """Validate K64 universal ring stride or guarded K128 specialization."""
    if ring_stride not in (64, 128):
        raise ValueError(f"ring_stride must be 64 or 128, got {ring_stride}")
    if local_intermediate % ring_stride != 0:
        raise ValueError(
            f"local_intermediate={local_intermediate} is not divisible by ring_stride={ring_stride}; "
            f"use K64 for TP in {{1, 2, 4}} (I_tp4=576=9*64) or guard K128 to K % 128 == 0"
        )


def validate_hadamard_and_ring_alignment(
    local_intermediate: int,
    *,
    ring_stride: int = 64,
    hadamard_i: int = 128,
) -> None:
    """Validate both lane-ring stride and intermediate Hadamard block alignment against TP splits.

    ``H128`` requires ``local_intermediate % 128 == 0`` (satisfied by ``TP in {1, 2, 3, 6}`` for
    ``I_full = 2304``). ``TP=4`` (``I_tp4 = 576 = 4.5 * 128``) straddles an ``H128`` block boundary
    and requires ``hadamard_i = 64`` (``H64``) alongside ``ring_stride = 64`` (``K64``).
    """
    validate_ring_stride_alignment(local_intermediate, ring_stride)
    if hadamard_i not in (64, 128):
        raise ValueError(f"hadamard_i must be 64 or 128, got {hadamard_i}")
    if local_intermediate % hadamard_i != 0:
        raise ValueError(
            f"local_intermediate={local_intermediate} is not divisible by hadamard_i={hadamard_i}; "
            f"H128 requires local_intermediate % 128 == 0 (TP in {{1, 2, 3, 6}}); use H64 for TP=4 (I_tp4=576)"
        )


def _e4m3_byte_to_float_lut(device: torch.device) -> torch.Tensor:
    """Return 256-entry FP32 lookup table for IEEE/OCP E4M3FN byte codes."""
    raw = torch.arange(256, dtype=torch.uint8, device=device)
    if hasattr(torch, "float8_e4m3fn"):
        vals = raw.view(torch.float8_e4m3fn).to(torch.float32)
        vals = torch.nan_to_num(vals, nan=0.0, posinf=448.0, neginf=-448.0)
        return vals
    sign = torch.where((raw & 0x80) != 0, -1.0, 1.0)
    exp = ((raw >> 3) & 0x0F).to(torch.int32)
    mant = (raw & 0x07).to(torch.float32)
    normal = torch.ldexp(1.0 + mant / 8.0, exp - 7)
    subnormal = torch.ldexp(mant / 8.0, torch.full_like(exp, -6))
    return sign * torch.where(exp == 0, subnormal, normal)


def _hash_words_to_e4m3_bytes(words: torch.Tensor, *, bit_mode: str = "direct") -> tuple[torch.Tensor, torch.Tensor]:
    """Map uint32/int64 transition words ``w[t]`` to pairs of E4M3 bytes via ``UTCVQ2-E4M3``."""
    if bit_mode not in BIT_MODE_CONSTANTS:
        raise ValueError(f"unsupported bit_mode {bit_mode!r}; expected one of {tuple(BIT_MODE_CONSTANTS)}")
    m_const = BIT_MODE_CONSTANTS[bit_mode]
    w64 = words.to(torch.int64)
    h = (w64 * m_const + C_CONST) & 0xFFFFFFFF
    u0 = ((h >> 16) & 0xFF).to(torch.int64)
    u1 = ((h >> 24) & 0xFF).to(torch.int64)
    pal = torch.tensor(PAL_HB16, dtype=torch.int64, device=words.device)

    def _map_byte(u: torch.Tensor) -> torch.Tensor:
        if bit_mode == "monokor":
            sgn = torch.where(u < 128, 0x80, 0x00)
            mag7 = torch.where(u < 128, 127 - u, u - 128)
            hb = pal[(mag7 >> 3) & 0xF]
            m2 = (mag7 >> 1) & 0x3
            return (sgn | hb | m2).to(torch.uint8)
        hb = pal[(u >> 2) & 0xF]
        return (hb | (u & 0x83)).to(torch.uint8)

    return _map_byte(u0), _map_byte(u1)


def encode_utcvq2_canonical_words(step_symbols: torch.Tensor, rate: str) -> torch.Tensor:
    """Compute circular tail-biting transition words ``w[0..127]`` from step symbols ``u[0..127]``."""
    spec = NPK2_RATE_SPECS[rate]
    k_step = spec.k_step
    l_bits = spec.window_bits
    n_bits = spec.ring_bits
    if step_symbols.shape[-1] != TRELLIS_M:
        raise ValueError(f"step_symbols trailing dim must be {TRELLIS_M}, got {step_symbols.shape[-1]}")

    lead_shape = step_symbols.shape[:-1]
    u = step_symbols.to(torch.int64).reshape(-1, TRELLIS_M)
    shifts = torch.arange(k_step - 1, -1, -1, dtype=torch.int64, device=step_symbols.device)
    bits = ((u.unsqueeze(-1) >> shifts) & 1).reshape(-1, n_bits)

    t_idx = torch.arange(TRELLIS_M, dtype=torch.int64, device=step_symbols.device)
    b_idx = torch.arange(l_bits, dtype=torch.int64, device=step_symbols.device)
    bit_pos = ((t_idx[:, None] + 1) * k_step - l_bits + b_idx[None, :]) % n_bits
    gathered = bits[:, bit_pos]
    w_shifts = torch.arange(l_bits - 1, -1, -1, dtype=torch.int64, device=step_symbols.device)
    words = (gathered << w_shifts).sum(dim=-1)
    return words.reshape(*lead_shape, TRELLIS_M)


def pack_ring_words_to_bytes(step_symbols: torch.Tensor, rate: str) -> torch.Tensor:
    """Pack MSB-first circular bit-ring symbols into 16B-aligned tile bytes ``[..., tile_bytes]``."""
    spec = NPK2_RATE_SPECS[rate]
    k_step = spec.k_step
    n_bits = spec.ring_bits
    lead_shape = step_symbols.shape[:-1]
    u = step_symbols.to(torch.int64).reshape(-1, TRELLIS_M)
    shifts = torch.arange(k_step - 1, -1, -1, dtype=torch.int64, device=step_symbols.device)
    bits = ((u.unsqueeze(-1) >> shifts) & 1).reshape(-1, n_bits // 8, 8)
    byte_shifts = torch.arange(7, -1, -1, dtype=torch.int64, device=step_symbols.device)
    packed = (bits << byte_shifts).sum(dim=-1).to(torch.uint8)
    return packed.reshape(*lead_shape, spec.tile_bytes).contiguous()


def decode_utcvq2_bit_ring(
    tile_bytes: torch.Tensor,
    rate: str,
    *,
    bit_mode: str = "direct",
    gain: float = 1.0,
) -> torch.Tensor:
    """Decode packed 16B-aligned UTCVQ2-E4M3 bit-ring tiles into FP32 weights ``[..., 256]``."""
    spec = NPK2_RATE_SPECS[rate]
    if tile_bytes.dtype != torch.uint8 or tile_bytes.shape[-1] != spec.tile_bytes:
        raise ValueError(
            f"rate {rate} expects uint8 [..., {spec.tile_bytes}], got {tile_bytes.dtype} {tuple(tile_bytes.shape)}"
        )
    lead_shape = tile_bytes.shape[:-1]
    raw = tile_bytes.to(torch.int64).reshape(-1, spec.tile_bytes)
    byte_shifts = torch.arange(7, -1, -1, dtype=torch.int64, device=tile_bytes.device)
    bits = ((raw.unsqueeze(-1) >> byte_shifts) & 1).reshape(-1, spec.ring_bits)

    k_step = spec.k_step
    l_bits = spec.window_bits
    t_idx = torch.arange(TRELLIS_M, dtype=torch.int64, device=tile_bytes.device)
    b_idx = torch.arange(l_bits, dtype=torch.int64, device=tile_bytes.device)
    bit_pos = ((t_idx[:, None] + 1) * k_step - l_bits + b_idx[None, :]) % spec.ring_bits
    gathered = bits[:, bit_pos]
    w_shifts = torch.arange(l_bits - 1, -1, -1, dtype=torch.int64, device=tile_bytes.device)
    words = (gathered << w_shifts).sum(dim=-1)

    b0, b1 = _hash_words_to_e4m3_bytes(words, bit_mode=bit_mode)
    lut = _e4m3_byte_to_float_lut(tile_bytes.device)
    w0 = lut[b0.to(torch.int64)]
    w1 = lut[b1.to(torch.int64)]
    weights = torch.stack((w0, w1), dim=-1).reshape(*lead_shape, TRELLIS_T)
    if gain != 1.0:
        weights = weights * float(gain)
    return weights


def _hadamard_matrix(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build normalized Walsh-Hadamard orthogonal matrix of power-of-two order ``block_size``."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"Hadamard block_size must be a positive power of two, got {block_size}")
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < block_size:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
    h = h / math.sqrt(float(block_size))
    return h.to(dtype=dtype).contiguous()


def block_hadamard_transform(x: torch.Tensor, h_mat: torch.Tensor) -> torch.Tensor:
    """Apply normalized block Walsh-Hadamard transform along the last dimension."""
    block = int(h_mat.shape[0])
    if x.shape[-1] % block != 0:
        raise ValueError(f"input last dim {x.shape[-1]} not divisible by Hadamard block {block}")
    reshaped = x.reshape(*x.shape[:-1], x.shape[-1] // block, block)
    out = torch.matmul(reshaped, h_mat)
    return out.reshape_as(x)


# ---------------------------------------------------------------------------
# Decoupled 3-matrix NPK2 MoE payload, 64-bit offsets, resharding, and layer
# ---------------------------------------------------------------------------

def compute_expert_byte_offsets_i64(
    expert_rates_u8: torch.Tensor,
    *,
    tiles_per_matrix: int,
) -> torch.Tensor:
    """Compute rebased 64-bit per-expert byte offsets ``[E, 3]`` (``torch.int64``) for one rank bank.

    Using 64-bit offsets prevents 32-bit overflow across banks exceeding 4 GiB and rebases each
    rank's weight slab at byte offset 0.
    """
    rates = expert_rates_u8.detach().cpu().tolist()
    offsets = torch.zeros((len(rates), 3), dtype=torch.int64)
    cursor = 0
    for ei, row in enumerate(rates):
        for mi in range(3):
            spec = NPK2_RATE_BY_CODE[int(row[mi])]
            offsets[ei, mi] = cursor
            cursor += int(tiles_per_matrix) * int(spec.tile_bytes)
    return materialize_rank_slice(offsets.to(device=expert_rates_u8.device), use_persistent_storage=False)


@dataclass(frozen=True)
class NPK2ExpertLayerPayload:
    """Per-rank TrellisMX v2 (procedural NPK 2.0) MoE layer payload.

    Stores decoupled 3-matrix rate assignments ``expert_rates_u8[E, 3]`` (``gate, up, down``),
    rebased 64-bit byte offsets ``expert_byte_offsets_i64[E, 3]``, per-expert per-row FP16
    epilogue scales ``s0_{gate,up,down}`` (distinct from shared ``down_svh``), unity QMMA scale
    ``sfb = 127``, and independently owned zero-offset bit-ring tile banks.
    """

    layer_idx: int
    rank: int
    world_size: int
    num_experts: int
    hidden_size: int
    local_intermediate_size: int
    ring_stride: int
    bit_mode: str
    expert_rates_u8: torch.Tensor  # [E, 3] uint8: cols = (r_gate, r_up, r_down)
    expert_byte_offsets_i64: torch.Tensor  # [E, 3] int64: rebased per-rank 64-bit byte offsets
    s0_gate: torch.Tensor  # [E, I_local] float16
    s0_up: torch.Tensor  # [E, I_local] float16
    s0_down: torch.Tensor  # [E, H] float16
    down_svh: torch.Tensor  # [H] float16 (shared PostFFN boundary vector, separate from s0)
    gate_tiles_u8: dict[int, torch.Tensor]
    up_tiles_u8: dict[int, torch.Tensor]
    down_tiles_u8: dict[int, torch.Tensor]
    gate_slot_u16: torch.Tensor
    up_slot_u16: torch.Tensor
    down_slot_u16: torch.Tensor
    sfb_unity: int = QMMA_SFB_UNITY

    def tensor_map(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "expert_rates_u8": self.expert_rates_u8,
            "expert_byte_offsets_i64": self.expert_byte_offsets_i64,
            "s0_gate": self.s0_gate,
            "s0_up": self.s0_up,
            "s0_down": self.s0_down,
            "down_svh": self.down_svh,
            "gate_slot_u16": self.gate_slot_u16,
            "up_slot_u16": self.up_slot_u16,
            "down_slot_u16": self.down_slot_u16,
        }
        for code, t in self.gate_tiles_u8.items():
            out[f"gate_tiles_r{code}"] = t
        for code, t in self.up_tiles_u8.items():
            out[f"up_tiles_r{code}"] = t
        for code, t in self.down_tiles_u8.items():
            out[f"down_tiles_r{code}"] = t
        return out


def _assemble_full_rate_bank(
    tiles_0: Mapping[int, torch.Tensor],
    tiles_1: Mapping[int, torch.Tensor],
    *,
    num_rows_per_rank: int,
    cols: int,
    split_on_rows: bool,
    target_world_size: int,
    target_rank: int,
) -> dict[int, torch.Tensor]:
    """Losslessly reshard canonical TP=2 bit-ring tile banks to ``(target_world_size, target_rank)``."""
    global_inter = 2 * num_rows_per_rank if split_on_rows else 2 * cols
    local_inter = global_inter // target_world_size
    start = target_rank * local_inter
    end = start + local_inter
    out: dict[int, torch.Tensor] = {}

    for code in sorted(set(tiles_0.keys()) | set(tiles_1.keys())):
        a = tiles_0[code]
        b = tiles_1[code]
        spec = NPK2_RATE_BY_CODE[code]
        count = int(a.shape[0])
        if split_on_rows:
            tiles_k = cols // TRELLIS_T
            a_view = a.reshape(count, num_rows_per_rank, tiles_k, spec.tile_bytes)
            b_view = b.reshape(count, num_rows_per_rank, tiles_k, spec.tile_bytes)
            merged = torch.cat((a_view, b_view), dim=1)
            sliced = merged[:, start:end, :, :].reshape(count, local_inter * tiles_k, spec.tile_bytes)
        else:
            rows_h = num_rows_per_rank
            tiles_per_4rows_a = (4 * cols) // TRELLIS_T
            tiles_per_4rows_b = (4 * cols) // TRELLIS_T
            a_view = a.reshape(count, rows_h // 4, tiles_per_4rows_a, spec.tile_bytes)
            b_view = b.reshape(count, rows_h // 4, tiles_per_4rows_b, spec.tile_bytes)
            merged = torch.cat((a_view, b_view), dim=2)
            t_start = (4 * start) // TRELLIS_T
            t_end = (4 * end) // TRELLIS_T
            sliced = merged[:, :, t_start:t_end, :].reshape(
                count, (rows_h * local_inter) // TRELLIS_T, spec.tile_bytes
            )
        out[code] = materialize_rank_slice(sliced, use_persistent_storage=False)
    return out


def reshard_npk2_layer_payload(
    rank0: NPK2ExpertLayerPayload,
    rank1: NPK2ExpertLayerPayload,
    *,
    target_world_size: int,
    target_rank: int,
    ring_stride: int = 64,
) -> NPK2ExpertLayerPayload:
    """Losslessly reshard a canonical TP=2 NPK2 payload pair to any ``W in {1, 2, 3, 4, 6}``.

    Materializes every output tensor with ``storage_offset() == 0`` and rebased 64-bit byte offsets.
    """
    if rank0.world_size != 2 or rank1.world_size != 2 or rank0.rank != 0 or rank1.rank != 1:
        raise ValueError("reshard_npk2_layer_payload requires canonical TP=2 (rank 0, rank 1) inputs")
    if target_world_size not in DS41_SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"unsupported target_world_size={target_world_size}; supported: {DS41_SUPPORTED_WORLD_SIZES}"
        )
    if not 0 <= target_rank < target_world_size:
        raise ValueError(f"target_rank={target_rank} out of range for world_size={target_world_size}")
    if not torch.equal(rank0.expert_rates_u8, rank1.expert_rates_u8):
        raise ValueError("expert_rates_u8 differs across canonical TP=2 ranks")
    if not torch.equal(rank0.s0_down, rank1.s0_down):
        raise ValueError("replicated s0_down differs across canonical TP=2 ranks")
    if not torch.equal(rank0.down_svh, rank1.down_svh):
        raise ValueError("replicated down_svh differs across canonical TP=2 ranks")

    global_inter = 2 * rank0.local_intermediate_size
    if global_inter % target_world_size != 0:
        raise ValueError(f"global_inter={global_inter} not divisible by target_world_size={target_world_size}")
    local_target = global_inter // target_world_size
    validate_ring_stride_alignment(local_target, ring_stride)

    start = target_rank * local_target
    end = start + local_target

    s0_gate_full = torch.cat((rank0.s0_gate, rank1.s0_gate), dim=1)
    s0_up_full = torch.cat((rank0.s0_up, rank1.s0_up), dim=1)
    s0_gate = materialize_rank_slice(s0_gate_full[:, start:end], use_persistent_storage=False)
    s0_up = materialize_rank_slice(s0_up_full[:, start:end], use_persistent_storage=False)
    s0_down = materialize_rank_slice(rank0.s0_down, use_persistent_storage=False)
    down_svh = materialize_rank_slice(rank0.down_svh, use_persistent_storage=False)

    gate_tiles = _assemble_full_rate_bank(
        rank0.gate_tiles_u8,
        rank1.gate_tiles_u8,
        num_rows_per_rank=rank0.local_intermediate_size,
        cols=rank0.hidden_size,
        split_on_rows=True,
        target_world_size=target_world_size,
        target_rank=target_rank,
    )
    up_tiles = _assemble_full_rate_bank(
        rank0.up_tiles_u8,
        rank1.up_tiles_u8,
        num_rows_per_rank=rank0.local_intermediate_size,
        cols=rank0.hidden_size,
        split_on_rows=True,
        target_world_size=target_world_size,
        target_rank=target_rank,
    )
    down_tiles = _assemble_full_rate_bank(
        rank0.down_tiles_u8,
        rank1.down_tiles_u8,
        num_rows_per_rank=rank0.hidden_size,
        cols=rank0.local_intermediate_size,
        split_on_rows=False,
        target_world_size=target_world_size,
        target_rank=target_rank,
    )

    rates_owned = materialize_rank_slice(rank0.expert_rates_u8, use_persistent_storage=False)
    tiles_per_mat = (local_target * rank0.hidden_size) // TRELLIS_T
    offsets_i64 = compute_expert_byte_offsets_i64(rates_owned, tiles_per_matrix=tiles_per_mat)

    return NPK2ExpertLayerPayload(
        layer_idx=rank0.layer_idx,
        rank=target_rank,
        world_size=target_world_size,
        num_experts=rank0.num_experts,
        hidden_size=rank0.hidden_size,
        local_intermediate_size=local_target,
        ring_stride=ring_stride,
        bit_mode=rank0.bit_mode,
        expert_rates_u8=rates_owned,
        expert_byte_offsets_i64=offsets_i64,
        s0_gate=s0_gate,
        s0_up=s0_up,
        s0_down=s0_down,
        down_svh=down_svh,
        gate_tiles_u8=gate_tiles,
        up_tiles_u8=up_tiles,
        down_tiles_u8=down_tiles,
        gate_slot_u16=materialize_rank_slice(rank0.gate_slot_u16, use_persistent_storage=False),
        up_slot_u16=materialize_rank_slice(rank0.up_slot_u16, use_persistent_storage=False),
        down_slot_u16=materialize_rank_slice(rank0.down_slot_u16, use_persistent_storage=False),
        sfb_unity=QMMA_SFB_UNITY,
    )


def decode_payload_expert_weights(
    payload: NPK2ExpertLayerPayload,
    *,
    gains: Mapping[str, float] = NPK2_DEFAULT_GAINS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode all experts in ``payload`` to dense FP32 reference matrices ``(W_gate, W_up, W_down)``."""
    e = payload.num_experts
    h = payload.hidden_size
    i_loc = payload.local_intermediate_size
    dev = payload.expert_rates_u8.device

    w_gate = torch.empty((e, i_loc, h), dtype=torch.float32, device=dev)
    w_up = torch.empty((e, i_loc, h), dtype=torch.float32, device=dev)
    w_down = torch.empty((e, h, i_loc), dtype=torch.float32, device=dev)

    rates = payload.expert_rates_u8.detach().cpu().tolist()
    g_slots = payload.gate_slot_u16.detach().cpu().tolist()
    u_slots = payload.up_slot_u16.detach().cpu().tolist()
    d_slots = payload.down_slot_u16.detach().cpu().tolist()

    for ei in range(e):
        rg, ru, rd = int(rates[ei][0]), int(rates[ei][1]), int(rates[ei][2])
        ng = NPK2_RATE_BY_CODE[rg].name
        nu = NPK2_RATE_BY_CODE[ru].name
        nd = NPK2_RATE_BY_CODE[rd].name

        gt = payload.gate_tiles_u8[rg][g_slots[ei]]
        ut = payload.up_tiles_u8[ru][u_slots[ei]]
        dt = payload.down_tiles_u8[rd][d_slots[ei]]

        w_gate[ei] = decode_utcvq2_bit_ring(
            gt, ng, bit_mode=payload.bit_mode, gain=gains.get(ng, 1.0)
        ).reshape(i_loc, h)
        w_up[ei] = decode_utcvq2_bit_ring(
            ut, nu, bit_mode=payload.bit_mode, gain=gains.get(nu, 1.0)
        ).reshape(i_loc, h)
        tiles_per_4rows = (4 * i_loc) // TRELLIS_T
        dt_dec = decode_utcvq2_bit_ring(
            dt, nd, bit_mode=payload.bit_mode, gain=gains.get(nd, 1.0)
        ).reshape(h // 4, tiles_per_4rows, 4, TRELLIS_T // 4)
        w_down[ei] = dt_dec.permute(0, 2, 1, 3).reshape(h, i_loc)

    return w_gate, w_up, w_down


class DenseMXFP8Projection(nn.Module):
    """Un-rotated dense MXFP8 projection carrying per-row FP16 ``s0_dense[N]`` fused into epilogue."""

    def __init__(
        self,
        weight_q: torch.Tensor,
        weight_scale_ue8m0: torch.Tensor,
        s0_dense: torch.Tensor,
    ) -> None:
        super().__init__()
        w_q = materialize_rank_slice(weight_q)
        w_s = materialize_rank_slice(weight_scale_ue8m0)
        s0 = materialize_rank_slice(s0_dense.to(torch.float16))
        if s0.ndim != 1 or int(s0.shape[0]) != int(w_q.shape[0]):
            raise ValueError(f"s0_dense must have shape ({w_q.shape[0]},), got {tuple(s0.shape)}")
        self.register_buffer("weight_q", w_q)
        self.register_buffer("weight_scale", w_s)
        self.register_buffer("s0_dense", s0)
        self._out_features = int(w_q.shape[0])

    @property
    def s0_dense_nbytes(self) -> int:
        return int(self.s0_dense.numel() * self.s0_dense.element_size())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((*x.shape[:-1], self._out_features), dtype=x.dtype, device=x.device)
        scale_u8 = as_uint8_custom_op_view(self.weight_scale)
        _npk2_dense_epilogue_u8(x, self.weight_q, scale_u8, self.s0_dense, out)
        return out


class Rank64ResidualSidecar(nn.Module):
    """Rank-64 BF16 per-layer MoE residual sidecar ``U_l (V_l^T x)`` in the unrotated hidden basis.

    Supports two TP placement modes:
    - ``pre_allreduce_sharded`` (default): each rank owns ``r_local = 64 // TP`` (``25.00 MiB/GPU``
      at ``TP=2``) and adds its partial term strictly BEFORE the MLP Push-v2 AllReduce so the
      existing AllReduce sums ``sum_r U_r (V_r^T x) == U (V^T x)`` with zero extra collectives.
    - ``post_allreduce_replicated``: each rank replicates full ``r = 64`` (``50.00 MiB/GPU``) when
      applied in ``PostFFN`` after the MLP AllReduce, preventing rank hidden-state divergence.
    """

    def __init__(
        self,
        u_mat: torch.Tensor,
        v_mat: torch.Tensor,
        *,
        placement: str = "pre_allreduce_sharded",
    ) -> None:
        super().__init__()
        if placement not in ALLOWED_SIDECAR_PLACEMENTS:
            raise ValueError(f"unsupported sidecar placement {placement!r}; allowed: {sorted(ALLOWED_SIDECAR_PLACEMENTS)}")
        if u_mat.dtype != torch.bfloat16 or v_mat.dtype != torch.bfloat16:
            raise TypeError(f"Rank64ResidualSidecar requires bfloat16 weights, got {u_mat.dtype}, {v_mat.dtype}")
        if u_mat.ndim != 2 or v_mat.ndim != 2 or u_mat.shape[1] != v_mat.shape[0] or u_mat.shape[0] != v_mat.shape[1]:
            raise ValueError(f"incompatible sidecar shapes U={tuple(u_mat.shape)}, V={tuple(v_mat.shape)}")
        self.register_buffer("u_mat", materialize_rank_slice(u_mat))
        self.register_buffer("v_mat", materialize_rank_slice(v_mat))
        self._rank_local = int(u_mat.shape[1])
        self._placement = str(placement)
        self._is_pre_allreduce = self._placement == "pre_allreduce_sharded"

    @property
    def nbytes(self) -> int:
        return int(
            self.u_mat.numel() * self.u_mat.element_size()
            + self.v_mat.numel() * self.v_mat.element_size()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = F.linear(x.to(torch.float32), self.v_mat.to(torch.float32))
        return F.linear(low, self.u_mat.to(torch.float32)).to(x.dtype)


class EngramResidualTable(nn.Module):
    """Static-guard Engram residual projection for Engram-bearing decoder layers (e.g. layers 1, 14)."""

    def __init__(self, *, hidden_size: int, engram_dim: int, table_size: int, device: torch.device, seed: int) -> None:
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self._table_size = int(table_size)
        self.register_buffer(
            "table",
            materialize_rank_slice((torch.randn((table_size, engram_dim), generator=g) * 0.02).to(torch.bfloat16).to(device)),
        )
        self.register_buffer(
            "proj",
            materialize_rank_slice((torch.randn((hidden_size, engram_dim), generator=g) * 0.02).to(torch.bfloat16).to(device)),
        )

    def forward(self, hidden: torch.Tensor, engram_slots: torch.Tensor) -> torch.Tensor:
        idx = engram_slots.remainder(self._table_size)
        emb = self.table.index_select(0, idx)
        delta = F.linear(emb.to(torch.float32), self.proj.to(torch.float32)).to(hidden.dtype)
        return hidden + delta


class KVIndexSourceHook(nn.Module):
    """Static-guard compressed KV + sparse-indexer source projection for KV/index-source layers (e.g. 2, 14)."""

    def __init__(self, *, hidden_size: int, kv_dim: int, index_dim: int, device: torch.device, seed: int) -> None:
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.register_buffer(
            "kv_proj",
            materialize_rank_slice((torch.randn((kv_dim, hidden_size), generator=g) * 0.02).to(torch.bfloat16).to(device)),
        )
        self.register_buffer(
            "idx_proj",
            materialize_rank_slice((torch.randn((index_dim, hidden_size), generator=g) * 0.02).to(torch.bfloat16).to(device)),
        )

    def forward(self, x_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kv_latent = F.linear(x_norm.to(torch.float32), self.kv_proj.to(torch.float32)).to(x_norm.dtype)
        idx_keys = F.linear(x_norm.to(torch.float32), self.idx_proj.to(torch.float32)).to(x_norm.dtype)
        return kv_latent, idx_keys


class NPK2MoELayer(nn.Module):
    """Single DeepSeek-V4.1 TrellisMX v2 (procedural NPK 2.0) MoE decoder layer.

    Combines:
    - Optional Engram residual lookup (layers 1, 14).
    - Dense MXFP8 MLA output projection with ``s0_dense`` and optional KV/Index-source hook
      (layers 2, 8, 14, 20, ...).
    - Decoupled 3-matrix routed MoE (``expert_rates_u8[E, 3]`` and ``expert_byte_offsets_i64[E, 3]``
      stored as tensor data with zero Python-value rate guards), coupled ``H512`` / ``H128`` (or
      ``H64`` for ``TP=4``) Hadamard transforms, ``sfb = 127`` inside QMMA, and per-expert FP16 ``s0``.
    - Dense MXFP8 shared expert with ``s0_dense``.
    - Rank-64 BF16 residual sidecar fused into ``PostFFN`` alongside ``down_svh``.
    """

    def __init__(
        self,
        payload: NPK2ExpertLayerPayload,
        *,
        router_weight: torch.Tensor,
        router_correction: torch.Tensor,
        mla_out_proj: DenseMXFP8Projection,
        shared_gate: DenseMXFP8Projection,
        shared_up: DenseMXFP8Projection,
        shared_down: DenseMXFP8Projection,
        sidecar: Rank64ResidualSidecar,
        engram_hook: EngramResidualTable | None = None,
        kv_index_hook: KVIndexSourceHook | None = None,
        top_k: int = DS41_TOP_K,
        hadamard_h: int = 512,
        hadamard_i: int = 128,
        swiglu_limit: float = DS41_SWIGLU_LIMIT,
        routed_scaling_factor: float = 1.0,
    ) -> None:
        super().__init__()
        validate_hadamard_and_ring_alignment(
            payload.local_intermediate_size,
            ring_stride=payload.ring_stride,
            hadamard_i=hadamard_i,
        )
        self._layer_idx = int(payload.layer_idx)
        self._rank = int(payload.rank)
        self._world_size = int(payload.world_size)
        self._num_experts = int(payload.num_experts)
        self._hidden_size = int(payload.hidden_size)
        self._local_inter = int(payload.local_intermediate_size)
        self._top_k = int(top_k)
        self._swiglu_limit = float(swiglu_limit)
        self._routed_scaling = float(routed_scaling_factor)
        self._sfb_unity = int(payload.sfb_unity)
        # Precompute all static Dynamo guards in __init__ (zero dynamic branches in forward).
        self._has_sidecar = True
        self._has_engram = engram_hook is not None
        self._has_kv_index_source = kv_index_hook is not None
        self._sidecar_pre_allreduce = sidecar._is_pre_allreduce

        self.mla_out_proj = mla_out_proj
        self.shared_gate = shared_gate
        self.shared_up = shared_up
        self.shared_down = shared_down
        self.sidecar = sidecar
        self.engram_hook = engram_hook
        self.kv_index_hook = kv_index_hook

        w_gate, w_up, w_down = decode_payload_expert_weights(payload)
        self.register_buffer("router_weight", materialize_rank_slice(router_weight.to(torch.bfloat16)))
        self.register_buffer("router_correction", materialize_rank_slice(router_correction.to(torch.float32)))
        self.register_buffer("expert_rates_u8", materialize_rank_slice(payload.expert_rates_u8))
        self.register_buffer("expert_byte_offsets_i64", materialize_rank_slice(payload.expert_byte_offsets_i64))
        self.register_buffer("w_gate_ref", materialize_rank_slice(w_gate.to(torch.bfloat16)))
        self.register_buffer("w_up_ref", materialize_rank_slice(w_up.to(torch.bfloat16)))
        self.register_buffer("w_down_ref", materialize_rank_slice(w_down.to(torch.bfloat16)))
        self.register_buffer("s0_gate", materialize_rank_slice(payload.s0_gate))
        self.register_buffer("s0_up", materialize_rank_slice(payload.s0_up))
        self.register_buffer("s0_down", materialize_rank_slice(payload.s0_down))
        self.register_buffer("down_svh", materialize_rank_slice(payload.down_svh))

        eff_h_block = hadamard_h if (self._hidden_size % hadamard_h) == 0 else min(64, self._hidden_size)
        self.register_buffer(
            "h_hidden",
            materialize_rank_slice(_hadamard_matrix(eff_h_block, router_weight.device, torch.float32)),
        )
        self.register_buffer(
            "h_inter",
            materialize_rank_slice(_hadamard_matrix(hadamard_i, router_weight.device, torch.float32)),
        )

    def forward(
        self,
        x: torch.Tensor,
        engram_slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Static-guard forward: zero inspect/callable/stream_handle or Python rate-value branches.
        h_curr = x
        if self._has_engram and engram_slots is not None:
            assert self.engram_hook is not None
            h_curr = self.engram_hook(h_curr, engram_slots)

        attn_out = self.mla_out_proj(h_curr)
        h_in = h_curr + attn_out
        rms = torch.rsqrt(h_in.to(torch.float32).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x_norm = (h_in.to(torch.float32) * rms).to(x.dtype)

        kv_latent: torch.Tensor | None = None
        if self._has_kv_index_source:
            assert self.kv_index_hook is not None
            kv_latent, _idx_keys = self.kv_index_hook(x_norm)

        # Router + exact Top-K selection.
        logits = F.linear(x_norm.to(torch.float32), self.router_weight.to(torch.float32))
        scores = torch.sqrt(F.softplus(logits) + 1e-6)
        biased = scores + self.router_correction
        _topk_vals, topk_ids = torch.topk(biased, k=self._top_k, dim=-1)
        gathered_scores = torch.gather(scores, dim=-1, index=topk_ids)
        topk_weights = (gathered_scores / (gathered_scores.sum(dim=-1, keepdim=True) + 1e-6)) * self._routed_scaling

        # Coupled H512 input transform before FC1 (sfb=127 unity QMMA + FP16 s0 epilogue).
        x_rot = block_hadamard_transform(x_norm.to(torch.float32), self.h_hidden)
        flat_ids = topk_ids.reshape(-1)
        flat_x = x_rot.unsqueeze(1).expand(-1, self._top_k, -1).reshape(-1, self._hidden_size)

        wg = self.w_gate_ref.index_select(0, flat_ids).to(torch.float32)
        wu = self.w_up_ref.index_select(0, flat_ids).to(torch.float32)
        wd = self.w_down_ref.index_select(0, flat_ids).to(torch.float32)
        sg = self.s0_gate.index_select(0, flat_ids).to(torch.float32)
        su = self.s0_up.index_select(0, flat_ids).to(torch.float32)
        sd = self.s0_down.index_select(0, flat_ids).to(torch.float32)

        # FC1 epilogue order: QMMA -> per-row s0 -> inverse H128 -> clamp/SwiGLU -> H128 -> FC2.
        gate_pre = torch.bmm(wg, flat_x.unsqueeze(-1)).squeeze(-1) * sg
        up_pre = torch.bmm(wu, flat_x.unsqueeze(-1)).squeeze(-1) * su
        gate_unrot = block_hadamard_transform(gate_pre, self.h_inter)
        up_unrot = block_hadamard_transform(up_pre, self.h_inter)
        gate_act = F.silu(gate_unrot.clamp(-self._swiglu_limit, self._swiglu_limit))
        act = gate_act * up_unrot.clamp(-self._swiglu_limit, self._swiglu_limit)

        act_rot = block_hadamard_transform(act, self.h_inter)
        # FC2 epilogue order: QMMA -> per-expert s0 -> expert aggregation -> shared inverse H512.
        down_pre = torch.bmm(wd, act_rot.unsqueeze(-1)).squeeze(-1) * sd
        routed_rot = (
            down_pre.reshape(x.shape[0], self._top_k, self._hidden_size)
            * topk_weights.unsqueeze(-1)
        ).sum(dim=1)
        routed = block_hadamard_transform(routed_rot, self.h_hidden).to(x.dtype)

        # Shared MXFP8 expert with s0_dense.
        sh_gate = F.silu(self.shared_gate(x_norm).to(torch.float32).clamp(-self._swiglu_limit, self._swiglu_limit))
        sh_up = self.shared_up(x_norm).to(torch.float32).clamp(-self._swiglu_limit, self._swiglu_limit)
        shared_out = self.shared_down((sh_gate * sh_up).to(x.dtype))

        # PostFFN fuses down_svh, shared_out, and Rank-64 BF16 residual sidecar inside one custom op.
        combined_out = torch.empty_like(x)
        _npk2_post_ffn_sidecar_fuse(
            routed,
            shared_out,
            x_norm,
            self.sidecar.v_mat,
            self.sidecar.u_mat,
            self.down_svh,
            combined_out,
        )
        return h_in + combined_out, kv_latent


# ---------------------------------------------------------------------------
# LocalSpark v4 pre-MTP0 GlobalKVTap + MTP-D step-indexed draft adapters
# ---------------------------------------------------------------------------

class PreMTP0GlobalKVTap(nn.Module):
    """LocalSpark v4 ``pre_mtp0`` read-only Global-KV cross-attention tap executed before ``mtp.0``."""

    def __init__(
        self,
        *,
        hidden_size: int,
        q_rank: int,
        o_rank: int,
        num_heads: int,
        head_dim: int,
        kv_source_layer: int = 20,
        index_source_layer: int = 36,
        placement: str = "pre_mtp0",
        device: torch.device,
    ) -> None:
        super().__init__()
        if placement not in ALLOWED_GLOBAL_KV_TAP_PLACEMENTS:
            raise ValueError(f"unsupported GlobalKVTap placement {placement!r}")
        self._placement = str(placement)
        self._is_pre_mtp0 = self._placement == "pre_mtp0"
        self._kv_source_layer = int(kv_source_layer)
        self._index_source_layer = int(index_source_layer)
        self._num_heads = int(num_heads)
        self._head_dim = int(head_dim)
        self._scale = 1.0 / math.sqrt(float(head_dim))

        g = torch.Generator(device="cpu").manual_seed(20261223)
        self.register_buffer("in_norm", materialize_rank_slice(torch.ones((hidden_size,), dtype=torch.bfloat16, device=device)))
        self.register_buffer(
            "q_down",
            materialize_rank_slice(
                (torch.randn((q_rank, hidden_size), generator=g) * 0.02).to(dtype=torch.bfloat16, device=device)
            ),
        )
        self.register_buffer("q_norm", materialize_rank_slice(torch.ones((q_rank,), dtype=torch.bfloat16, device=device)))
        self.register_buffer(
            "q_up",
            materialize_rank_slice(
                (torch.randn((num_heads * head_dim, q_rank), generator=g) * 0.02).to(dtype=torch.bfloat16, device=device)
            ),
        )
        self.register_buffer("attn_sink", materialize_rank_slice(torch.zeros((num_heads,), dtype=torch.float32, device=device)))
        self.register_buffer(
            "o_down",
            materialize_rank_slice(
                (torch.randn((o_rank, num_heads * head_dim), generator=g) * 0.02).to(dtype=torch.bfloat16, device=device)
            ),
        )
        self.register_buffer(
            "o_up",
            materialize_rank_slice(
                (torch.randn((hidden_size, o_rank), generator=g) * 0.02).to(dtype=torch.bfloat16, device=device)
            ),
        )

    def forward(self, hidden: torch.Tensor, kv_latents: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(hidden.to(torch.float32).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x_norm = hidden.to(torch.float32) * rms * self.in_norm.to(torch.float32)
        q_low = F.linear(x_norm, self.q_down.to(torch.float32))
        q_rms = torch.rsqrt(q_low.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        q_low = q_low * q_rms * self.q_norm.to(torch.float32)
        q = F.linear(q_low, self.q_up.to(torch.float32)).reshape(hidden.shape[0], self._num_heads, self._head_dim)

        kv = kv_latents.to(torch.float32)
        scores = torch.einsum("thd,kd->thk", q, kv) * self._scale
        sink = self.attn_sink.reshape(1, self._num_heads, 1).expand(hidden.shape[0], -1, 1)
        probs = F.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
        attended = torch.einsum("thk,kd->thd", probs, kv).reshape(hidden.shape[0], self._num_heads * self._head_dim)
        o_low = F.linear(attended, self.o_down.to(torch.float32))
        delta = F.linear(o_low, self.o_up.to(torch.float32))
        return (hidden.to(torch.float32) + delta).to(hidden.dtype)


class MTPDStepAdapters(nn.Module):
    """Step-indexed BF16 ``MTP-D`` draft adapters strictly capped below ``15 MiB``."""

    def __init__(
        self,
        *,
        num_steps: int,
        hidden_size: int,
        rank: int,
        device: torch.device,
        max_bytes: int = MAX_MTP_D_BYTES,
    ) -> None:
        super().__init__()
        if num_steps < 1 or rank < 1:
            raise ValueError(f"MTP-D requires positive num_steps and rank, got ({num_steps}, {rank})")
        total_bytes = int(num_steps) * 2 * int(hidden_size) * int(rank) * 2
        if total_bytes >= max_bytes:
            raise ExportGateError(
                f"MTP-D step adapter footprint {total_bytes / (1 << 20):.2f} MiB exceeds strict "
                f"< {max_bytes / (1 << 20):.2f} MiB ceiling"
            )
        self._num_steps = int(num_steps)
        self._rank = int(rank)
        self._total_bytes = total_bytes

        g = torch.Generator(device="cpu").manual_seed(20261224)
        a_proj = (torch.randn((num_steps, rank, hidden_size), generator=g) * 0.01).to(
            dtype=torch.bfloat16, device=device
        )
        b_proj = (torch.randn((num_steps, hidden_size, rank), generator=g) * 0.01).to(
            dtype=torch.bfloat16, device=device
        )
        self.register_buffer("a_proj", materialize_rank_slice(a_proj))
        self.register_buffer("b_proj", materialize_rank_slice(b_proj))

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def forward(self, hidden: torch.Tensor, step_indices: torch.Tensor) -> torch.Tensor:
        a_sel = self.a_proj.index_select(0, step_indices).to(torch.float32)
        b_sel = self.b_proj.index_select(0, step_indices).to(torch.float32)
        low = torch.bmm(a_sel, hidden.to(torch.float32).unsqueeze(-1))
        delta = torch.bmm(b_sel, low).squeeze(-1)
        return (hidden.to(torch.float32) + delta).to(hidden.dtype)


class LocalSparkV4DraftModule(nn.Module):
    """LocalSpark v4 speculative draft head with ``pre_mtp0`` ``GlobalKVTap`` and ``MTP-D`` adapters."""

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        draft_steps: int,
        global_kv_tap: PreMTP0GlobalKVTap | None,
        mtp_d: MTPDStepAdapters | None,
        device: torch.device,
        has_aux_stream: bool = False,
    ) -> None:
        super().__init__()
        self._has_global_kv_tap = global_kv_tap is not None
        self._tap_is_pre_mtp0 = bool(global_kv_tap is not None and global_kv_tap._is_pre_mtp0)
        self._has_mtp_d = mtp_d is not None
        self._has_aux_stream = bool(has_aux_stream)
        self._draft_steps = int(draft_steps)

        self.global_kv_tap = global_kv_tap
        self.mtp_d = mtp_d

        g = torch.Generator(device="cpu").manual_seed(20261225)
        self.register_buffer(
            "mtp0_proj",
            materialize_rank_slice(
                (torch.randn((hidden_size, hidden_size), generator=g) * 0.02).to(dtype=torch.bfloat16, device=device)
            ),
        )
        self.register_buffer(
            "draft_norm",
            materialize_rank_slice(torch.ones((hidden_size,), dtype=torch.bfloat16, device=device)),
        )
        self.register_buffer(
            "lm_head",
            materialize_rank_slice(
                (torch.randn((vocab_size, hidden_size), generator=g) * 0.02).to(dtype=torch.bfloat16, device=device)
            ),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        kv_latents: torch.Tensor,
        step_indices: torch.Tensor,
    ) -> torch.Tensor:
        h = hidden
        if self._has_global_kv_tap and self._tap_is_pre_mtp0:
            assert self.global_kv_tap is not None
            h = self.global_kv_tap(h, kv_latents)
        h = (h.to(torch.float32) + F.linear(h.to(torch.float32), self.mtp0_proj.to(torch.float32))).to(hidden.dtype)
        if self._has_mtp_d:
            assert self.mtp_d is not None
            h = self.mtp_d(h, step_indices)
        rms = torch.rsqrt(h.to(torch.float32).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        h_norm = h.to(torch.float32) * rms * self.draft_norm.to(torch.float32)
        return F.linear(h_norm, self.lm_head.to(torch.float32)).to(torch.float32)


class SyntheticDS41NPK2Model(nn.Module):
    """2-layer synthetic DeepSeek-V4.1 TrellisMX v2 model covering Engram + KV/Index layers."""

    def __init__(
        self,
        layers: Sequence[NPK2MoELayer],
        draft: LocalSparkV4DraftModule,
        *,
        final_norm: torch.Tensor,
        lm_head: torch.Tensor,
        mtp_only: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.draft = draft
        self._mtp_only = bool(mtp_only)
        self.register_buffer("final_norm", materialize_rank_slice(final_norm.to(torch.bfloat16)))
        self.register_buffer("lm_head", materialize_rank_slice(lm_head.to(torch.bfloat16)))

    def prefill_forward(self, hidden: torch.Tensor, engram_slots: torch.Tensor) -> torch.Tensor:
        h = hidden
        for layer in self.layers:
            h, _kv = layer(h, engram_slots)
        rms = torch.rsqrt(h.to(torch.float32).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        h_norm = h.to(torch.float32) * rms * self.final_norm.to(torch.float32)
        return F.linear(h_norm, self.lm_head.to(torch.float32))

    def decode_verify_forward(
        self,
        verify_hidden: torch.Tensor,
        engram_slots: torch.Tensor,
        kv_latents: torch.Tensor,
        step_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = verify_hidden
        tapped_kv = kv_latents
        for layer in self.layers:
            h, produced_kv = layer(h, engram_slots)
            if produced_kv is not None:
                tapped_kv = torch.cat((kv_latents, produced_kv), dim=0)
        rms = torch.rsqrt(h.to(torch.float32).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        target_logits = F.linear(
            h.to(torch.float32) * rms * self.final_norm.to(torch.float32),
            self.lm_head.to(torch.float32),
        )
        draft_logits = self.draft(h, tapped_kv, step_indices)
        return target_logits, draft_logits


# ---------------------------------------------------------------------------
# Exact integer-byte 2x 96 GB SM120 VRAM & DCP=2 KV budget + fail-closed gate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrellisMXv2ExportConfig:
    """Export configuration for DeepSeek-V4.1-Flash-1214 TrellisMX v2 (procedural NPK 2.0)."""

    world_size: int = 2
    dcp_size: int = 2
    effective_bpw: float = 2.445
    prefill_chunk: int = REQUIRED_PREFILL_CHUNK
    max_concurrency: int = 32
    mtp_only: bool = True
    tiered_moe_offload: bool = False
    ring_stride: int = 64
    hadamard_i: int = 128
    bit_mode: str = "direct"
    s0_dtype: str = S0_FROZEN_DTYPE
    sidecar_placement: str = "pre_allreduce_sharded"
    draft_steps: int = 7
    global_kv_tap_placement: str = "pre_mtp0"
    mtp_d_rank: int = 32
    dcp_mirror_fraction: float = 0.0
    gpu_usable_vram_bytes: int = RTX_PRO_6000_USABLE_VRAM_BYTES
    # Resident non-MoE dense MXFP8 carriers (MLA + shared experts + norms + routers) per GPU at TP=2.
    dense_mxfp8_carriers_per_gpu_bytes: int = 6_950_000_000
    # Base runtime scratch + CUDA graph overhead excluding explicit FC2 chunk=8192 materialization scratch.
    runtime_base_scratch_and_graph_per_gpu_bytes: int = 3_146_683_520


@dataclass(frozen=True)
class VRAMBudgetReport:
    """Exact integer-byte VRAM and pure-VRAM DCP=2 KV capacity accounting per GPU."""

    world_size: int
    dcp_size: int
    effective_bpw: float
    gpu_usable_vram_bytes: int
    routed_experts_bytes_per_gpu: int
    s0_epilogue_bytes_per_gpu: int
    rate_table_bytes_per_gpu: int
    down_svh_bytes_per_gpu: int
    s0_dense_total_bytes: int
    s0_dense_bytes_per_gpu: int
    rank64_sidecar_bytes_per_gpu: int
    mtp_d_bytes_per_gpu: int
    dense_carriers_bytes_per_gpu: int
    state_rows_bytes_per_gpu: int
    fc2_chunk_scratch_bytes_per_gpu: int
    runtime_base_scratch_bytes_per_gpu: int
    fixed_bytes_per_gpu: int
    free_kv_bytes_per_gpu: int
    kv_pages_per_gpu_4source: int
    kv_tokens_per_gpu_4source: int
    total_dcp_kv_tokens: int
    kv_pages_per_gpu_all8_index: int
    total_dcp_kv_tokens_all8_index: int
    va_reservation_bytes_per_gpu: int
    host_experts_required: bool


def compute_vram_kv_budget(cfg: TrellisMXv2ExportConfig) -> VRAMBudgetReport:
    """Compute exact integer-byte per-GPU VRAM breakdown and resulting pure-VRAM DCP KV capacity."""
    if cfg.world_size not in DS41_SUPPORTED_WORLD_SIZES:
        raise ExportGateError(
            f"unsupported world_size={cfg.world_size}; supported: {DS41_SUPPORTED_WORLD_SIZES}"
        )
    if cfg.s0_dtype != S0_FROZEN_DTYPE:
        raise ExportGateError(f"s0_dtype is frozen to {S0_FROZEN_DTYPE!r}, got {cfg.s0_dtype!r}")
    if cfg.sidecar_placement not in ALLOWED_SIDECAR_PLACEMENTS:
        raise ExportGateError(f"unsupported sidecar_placement={cfg.sidecar_placement!r}")
    if not 0.0 <= float(cfg.dcp_mirror_fraction) <= 1.0:
        raise ExportGateError(f"dcp_mirror_fraction must lie in [0, 1], got {cfg.dcp_mirror_fraction}")

    local_inter = DS41_INTERMEDIATE_FULL // cfg.world_size
    try:
        validate_hadamard_and_ring_alignment(
            local_inter, ring_stride=cfg.ring_stride, hadamard_i=cfg.hadamard_i
        )
    except ValueError as exc:
        raise ExportGateError(str(exc)) from exc

    # Exact integer bytes for routed experts: ceil(params_per_gpu * bpw / 8).
    params_per_gpu = DS41_ROUTED_PARAMS_TOTAL // cfg.world_size
    routed_bytes = int(math.ceil((params_per_gpu * float(cfg.effective_bpw)) / 8.0))

    # Frozen FP16 per-expert per-row s0 epilogue scales: 40 * 384 * (2 * I_local + H) * 2 B.
    # At TP=2: 15,360 * 7,424 * 2 = 228,065,280 B = 217.50 MiB/GPU (228.07 MB decimal).
    s0_bytes = DS41_NUM_LAYERS * DS41_NUM_EXPERTS * (2 * local_inter + DS41_HIDDEN_SIZE) * 2

    # Decoupled 3-matrix rate table: 40 * 384 * 3 = 46,080 B.
    rate_table_bytes = DS41_NUM_LAYERS * DS41_NUM_EXPERTS * 3

    # Shared PostFFN down_svh FP16 vector: 40 * 5120 * 2 = 409,600 B (0.39 MiB).
    down_svh_bytes = DS41_NUM_LAYERS * DS41_HIDDEN_SIZE * 2

    # Per-row FP16 s0_dense on un-rotated dense MXFP8 MLA + shared-expert matrices.
    s0_dense_total = DS41_NUM_LAYERS * DS41_DENSE_S0_FULL_ROWS_PER_LAYER * 2
    if cfg.world_size == 2:
        s0_dense_gpu = DS41_NUM_LAYERS * DS41_DENSE_S0_TP2_ROWS_PER_LAYER * 2
    else:
        s0_dense_gpu = s0_dense_total

    # Rank-64 BF16 residual sidecar: 52,428,800 B (50.00 MiB) full; 26,214,400 B (25.00 MiB) when
    # pre_allreduce_sharded at TP=2.
    sidecar_total = DS41_NUM_LAYERS * 2 * DS41_HIDDEN_SIZE * 64 * 2
    if cfg.sidecar_placement == "pre_allreduce_sharded" and 64 % cfg.world_size == 0:
        sidecar_gpu = sidecar_total // cfg.world_size
    else:
        sidecar_gpu = sidecar_total

    # MTP-D step-indexed BF16 draft adapters (replicated per rank).
    mtp_d_bytes = int(cfg.draft_steps) * 2 * DS41_HIDDEN_SIZE * int(cfg.mtp_d_rank) * 2

    # Per-request continuation state rows.
    state_rows_bytes = int(cfg.max_concurrency) * DS41_STATE_ROW_BYTES_SPEC

    # Explicit BF16 per-route FC2 materialization scratch at prefill_chunk (480.00 MiB at chunk=8192).
    fc2_scratch_bytes = int(cfg.prefill_chunk) * DS41_TOP_K * DS41_HIDDEN_SIZE * 2

    fixed = (
        routed_bytes
        + s0_bytes
        + rate_table_bytes
        + down_svh_bytes
        + s0_dense_gpu
        + sidecar_gpu
        + mtp_d_bytes
        + int(cfg.dense_mxfp8_carriers_per_gpu_bytes)
        + state_rows_bytes
        + fc2_scratch_bytes
        + int(cfg.runtime_base_scratch_and_graph_per_gpu_bytes)
    )
    free_kv = max(0, int(cfg.gpu_usable_vram_bytes) - fixed)
    # Effective DCP multiplier accounts for optional low-C mirrored KV fraction (0.0 = pure DCP sharding).
    eff_dcp_factor = float(cfg.dcp_size) / (1.0 + float(cfg.dcp_mirror_fraction) * (float(cfg.dcp_size) - 1.0))

    kv_pages_4 = free_kv // DS41_KV_PAGE_BYTES
    kv_tokens_4 = kv_pages_4 * DS41_KV_PAGE_TOKENS
    total_dcp_tokens_4 = int(kv_tokens_4 * eff_dcp_factor)

    kv_pages_all8 = free_kv // DS41_ALL8_INDEX_KV_PAGE_BYTES
    total_dcp_tokens_all8 = int(kv_pages_all8 * DS41_KV_PAGE_TOKENS * eff_dcp_factor)

    va_reservation = fixed + (kv_pages_4 * DS41_KV_PAGE_BYTES)

    return VRAMBudgetReport(
        world_size=cfg.world_size,
        dcp_size=cfg.dcp_size,
        effective_bpw=cfg.effective_bpw,
        gpu_usable_vram_bytes=cfg.gpu_usable_vram_bytes,
        routed_experts_bytes_per_gpu=routed_bytes,
        s0_epilogue_bytes_per_gpu=s0_bytes,
        rate_table_bytes_per_gpu=rate_table_bytes,
        down_svh_bytes_per_gpu=down_svh_bytes,
        s0_dense_total_bytes=s0_dense_total,
        s0_dense_bytes_per_gpu=s0_dense_gpu,
        rank64_sidecar_bytes_per_gpu=sidecar_gpu,
        mtp_d_bytes_per_gpu=mtp_d_bytes,
        dense_carriers_bytes_per_gpu=int(cfg.dense_mxfp8_carriers_per_gpu_bytes),
        state_rows_bytes_per_gpu=state_rows_bytes,
        fc2_chunk_scratch_bytes_per_gpu=fc2_scratch_bytes,
        runtime_base_scratch_bytes_per_gpu=int(cfg.runtime_base_scratch_and_graph_per_gpu_bytes),
        fixed_bytes_per_gpu=fixed,
        free_kv_bytes_per_gpu=free_kv,
        kv_pages_per_gpu_4source=kv_pages_4,
        kv_tokens_per_gpu_4source=kv_tokens_4,
        total_dcp_kv_tokens=total_dcp_tokens_4,
        kv_pages_per_gpu_all8_index=kv_pages_all8,
        total_dcp_kv_tokens_all8_index=total_dcp_tokens_all8,
        va_reservation_bytes_per_gpu=va_reservation,
        host_experts_required=(free_kv == 0 or total_dcp_tokens_4 < MIN_DCP2_KV_TOKENS),
    )


def evaluate_export_gate(cfg: TrellisMXv2ExportConfig) -> VRAMBudgetReport:
    """Enforce fail-closed export invariants with hard zero-host-experts enforcement.

    Raises ``ExportGateError`` on any violation (never silently falls back to host offload).
    """
    errors: list[str] = []
    if not cfg.mtp_only:
        errors.append("export requires --mtp-only (mtp_only=True) so redundant spec=off graphs are not compiled")
    if cfg.tiered_moe_offload:
        errors.append("zero host experts hard gate failed: tiered_moe_offload must be False (no offload fallback)")
    if cfg.prefill_chunk < REQUIRED_PREFILL_CHUNK:
        errors.append(f"prefill_chunk={cfg.prefill_chunk} is below required minimum {REQUIRED_PREFILL_CHUNK}")
    if cfg.bit_mode not in BIT_MODE_CONSTANTS:
        errors.append(f"unsupported bit_mode={cfg.bit_mode!r}; expected one of {tuple(BIT_MODE_CONSTANTS)}")
    if cfg.global_kv_tap_placement not in ALLOWED_GLOBAL_KV_TAP_PLACEMENTS:
        errors.append(f"unsupported global_kv_tap_placement={cfg.global_kv_tap_placement!r}")
    if cfg.world_size == 2 and cfg.dcp_size != 2:
        errors.append(f"TP=2 flagship export requires DCP=2, got dcp_size={cfg.dcp_size}")

    report = compute_vram_kv_budget(cfg)
    if report.s0_dense_total_bytes >= MAX_S0_DENSE_BYTES:
        errors.append(
            f"s0_dense total {report.s0_dense_total_bytes} B exceeds < {MAX_S0_DENSE_BYTES} B cap"
        )
    if report.mtp_d_bytes_per_gpu >= MAX_MTP_D_BYTES:
        errors.append(
            f"MTP-D adapters {report.mtp_d_bytes_per_gpu} B exceed < {MAX_MTP_D_BYTES} B cap"
        )
    if report.va_reservation_bytes_per_gpu >= CORE_STORAGE_VA_HALF_CEILING_BYTES:
        errors.append(
            f"VA reservation {report.va_reservation_bytes_per_gpu} B reaches "
            f"CoreStorage.RESERVATION_BYTES // 2 ({CORE_STORAGE_VA_HALF_CEILING_BYTES} B)"
        )
    if report.total_dcp_kv_tokens < MIN_DCP2_KV_TOKENS:
        errors.append(
            f"pure-VRAM DCP={cfg.dcp_size} KV capacity (ContinuationPool 113,920 B/128-tok page, "
            f"mirror_fraction={cfg.dcp_mirror_fraction:.2f}) is {report.total_dcp_kv_tokens:,} tokens "
            f"(free_kv={report.free_kv_bytes_per_gpu / (1 << 30):.2f} GiB/GPU) "
            f"at effective_bpw={cfg.effective_bpw:.4f}, below {MIN_DCP2_KV_TOKENS:,} token floor "
            f"(hard failure: host experts prohibited)"
        )
    if errors:
        raise ExportGateError("TrellisMX v2 export gate failed:\n- " + "\n- ".join(errors))
    return report


# ---------------------------------------------------------------------------
# Manifest generation (zero AI attribution)
# ---------------------------------------------------------------------------

def build_npk2_manifest(
    cfg: TrellisMXv2ExportConfig,
    *,
    silicon: SiliconDeviceSpec,
    gains: Mapping[str, float] = NPK2_DEFAULT_GAINS,
    layer_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build the canonical ``trellismx.v2.procedural-npk2.v3`` checkpoint and export manifest."""
    budget = evaluate_export_gate(cfg)
    c_lock = codec_lock_digest(
        bit_mode=cfg.bit_mode,
        gains=gains,
        s0_dtype=cfg.s0_dtype,
        ring_stride=cfg.ring_stride,
        hadamard_i=cfg.hadamard_i,
    )
    local_inter = DS41_INTERMEDIATE_FULL // cfg.world_size
    cache_key = sm_silicon_cache_key(
        silicon,
        namespace=SCHEMA_VERSION,
        codec_lock_sha256=c_lock,
        tp_size=cfg.world_size,
        local_shapes={
            "hidden_size": DS41_HIDDEN_SIZE,
            "local_intermediate": local_inter,
            "prefill_chunk": cfg.prefill_chunk,
        },
        options={
            "mtp_only": cfg.mtp_only,
            "sidecar_placement": cfg.sidecar_placement,
        },
    )
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "display_name": DISPLAY_NAME,
        "codec": CODEC_LABEL,
        "inference_codec": INFERENCE_SCHEMA_CODEC,
        "variant": CODEC_VARIANT,
        "target_model": TARGET_MODEL_REPO,
        "codec_lock_sha256": c_lock,
        "codec_constants": {
            "bit_mode": cfg.bit_mode,
            "M_CONST": f"0x{BIT_MODE_CONSTANTS[cfg.bit_mode]:08X}",
            "C_CONST": f"0x{C_CONST:08X}",
            "V": TRELLIS_V,
            "T": TRELLIS_T,
            "M": TRELLIS_M,
            "U": TRELLIS_U,
            "sfb_unity": QMMA_SFB_UNITY,
            "s0_dtype": cfg.s0_dtype,
            "ring_stride": cfg.ring_stride,
            "hadamard_i": cfg.hadamard_i,
            "pal_hb16": [f"0x{v:02X}" for v in PAL_HB16],
            "gain": {name: float(gains[name]) for name in NPK2_RATE_SPECS},
        },
        "rate_menu": {
            name: {
                "code": spec.code,
                "bpw": spec.bpw,
                "k_step": spec.k_step,
                "window_bits": spec.window_bits,
                "ring_bits": spec.ring_bits,
                "tile_bytes": spec.tile_bytes,
            }
            for name, spec in NPK2_RATE_SPECS.items()
        },
        "architecture_extensions": {
            "decoupled_3matrix_rates": True,
            "allocation_units_per_layer": DS41_NUM_EXPERTS * 3,
            "expert_byte_offset_dtype": "int64",
            "s0_epilogue_dtype": cfg.s0_dtype,
            "s0_epilogue_bytes_per_gpu": budget.s0_epilogue_bytes_per_gpu,
            "down_svh_bytes_per_gpu": budget.down_svh_bytes_per_gpu,
            "s0_dense_total_bytes": budget.s0_dense_total_bytes,
            "rank64_bf16_sidecar": {
                "rank": 64,
                "dtype": "bfloat16",
                "basis": "unrotated_pre_ffn_hidden",
                "placement": cfg.sidecar_placement,
                "fused_stage": "PostFFN",
                "bytes_per_gpu": budget.rank64_sidecar_bytes_per_gpu,
            },
            "localspark_v4": {
                "global_kv_tap_placement": cfg.global_kv_tap_placement,
                "kv_source_layer": 20,
                "index_source_layer": 36,
                "mtp_d_steps": cfg.draft_steps,
                "mtp_d_rank": cfg.mtp_d_rank,
                "mtp_d_bytes": budget.mtp_d_bytes_per_gpu,
            },
        },
        "export_gate": {
            "mtp_only": cfg.mtp_only,
            "tiered_moe_offload": cfg.tiered_moe_offload,
            "zero_host_experts": True,
            "prefill_chunk": cfg.prefill_chunk,
            "fc2_chunk_scratch_bytes_per_gpu": budget.fc2_chunk_scratch_bytes_per_gpu,
            "world_size": cfg.world_size,
            "dcp_size": cfg.dcp_size,
            "dcp_mirror_fraction": cfg.dcp_mirror_fraction,
            "effective_bpw": cfg.effective_bpw,
            "pure_vram_kv_tokens_per_gpu_4source": budget.kv_tokens_per_gpu_4source,
            "pure_vram_dcp_kv_tokens_4source": budget.total_dcp_kv_tokens,
            "pure_vram_dcp_kv_tokens_all8_index": budget.total_dcp_kv_tokens_all8_index,
            "va_reservation_bytes_per_gpu": budget.va_reservation_bytes_per_gpu,
        },
        "aot_preflight_invariants": {
            "zero_offset_owned_rank_slices": True,
            "static_dynamo_guards": True,
            "zero_python_rate_value_guards": True,
            "uint8_custom_op_e8m0_views": True,
            "silicon_cache_key_tuple": [silicon.major, silicon.minor, silicon.effective_sm_count],
            "aot_cache_key_sha256": cache_key,
        },
        "layer_sha256": dict(sorted((layer_sha256 or {}).items())),
    }
    digest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(digest_bytes).hexdigest()
    return manifest


# ---------------------------------------------------------------------------
# Synthetic 2-layer multi-rank builder (Layer 1 Engram + Layer 2 KV/Index)
# ---------------------------------------------------------------------------

def _make_dense_mxfp8_projection(
    out_features: int,
    in_features: int,
    *,
    device: torch.device,
    seed: int,
    use_e8m0: bool = True,
) -> DenseMXFP8Projection:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_q = torch.randint(-8, 9, (out_features, in_features), generator=g, dtype=torch.int8).to(
        dtype=torch.float32, device=device
    )
    if hasattr(torch, "float8_e4m3fn"):
        w_q = w_q.to(torch.float8_e4m3fn)
    scale_u8 = torch.randint(120, 126, (out_features, in_features // 32), generator=g, dtype=torch.uint8).to(device)
    if use_e8m0 and hasattr(torch, "float8_e8m0fnu"):
        w_scale = scale_u8.view(torch.float8_e8m0fnu)
    else:
        w_scale = scale_u8
    s0_dense = (0.04 + 0.02 * torch.rand((out_features,), generator=g)).to(dtype=torch.float16, device=device)
    return DenseMXFP8Projection(w_q, w_scale, s0_dense)


def build_synthetic_npk2_payload_tp2(
    *,
    layer_idx: int,
    num_experts: int = 8,
    hidden_size: int = 256,
    global_intermediate: int = 256,
    ring_stride: int = 64,
    bit_mode: str = "direct",
    device: torch.device,
    seed: int = 100,
) -> tuple[NPK2ExpertLayerPayload, NPK2ExpertLayerPayload]:
    """Create a canonical TP=2 pair of synthetic decoupled 3-matrix NPK2 layer payloads.

    Covers all 5 rates (``r20..r40``) across mixed ``(r_gate, r_up, r_down)`` triples and populates
    rebased 64-bit byte offsets ``expert_byte_offsets_i64[E, 3]`` with independently owned zero-offset
    storage per rank.
    """
    local_inter = global_intermediate // 2
    validate_ring_stride_alignment(local_inter, ring_stride)
    if hidden_size % TRELLIS_T != 0 or (4 * local_inter) % TRELLIS_T != 0:
        raise ValueError("synthetic hidden_size and 4*local_inter must be divisible by TRELLIS_T=256")
    if num_experts < 5:
        raise ValueError("synthetic payload requires num_experts >= 5 to cover all 5 rates r20..r40")

    g = torch.Generator(device="cpu").manual_seed(seed + layer_idx * 997)
    rates_list = [[(e + 0) % 5, (e + 2) % 5, (e + 4) % 5] for e in range(num_experts)]
    expert_rates_u8 = torch.tensor(rates_list, dtype=torch.uint8, device=device)

    s0_gate_full = (0.05 + 0.05 * torch.rand((num_experts, global_intermediate), generator=g)).to(
        dtype=torch.float16, device=device
    )
    s0_up_full = (0.05 + 0.05 * torch.rand((num_experts, global_intermediate), generator=g)).to(
        dtype=torch.float16, device=device
    )
    s0_down = (0.05 + 0.05 * torch.rand((num_experts, hidden_size), generator=g)).to(
        dtype=torch.float16, device=device
    )
    down_svh = (0.9 + 0.2 * torch.rand((hidden_size,), generator=g)).to(dtype=torch.float16, device=device)

    def _pack_matrix_banks(
        rate_col: int,
        tiles_per_rank: int,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor]:
        slots = torch.zeros((num_experts,), dtype=torch.int64, device=device)
        per_code: dict[int, list[int]] = {}
        for ei in range(num_experts):
            c = int(rates_list[ei][rate_col])
            slots[ei] = len(per_code.setdefault(c, []))
            per_code[c].append(ei)
        bank0: dict[int, torch.Tensor] = {}
        bank1: dict[int, torch.Tensor] = {}
        for c, members in per_code.items():
            spec = NPK2_RATE_BY_CODE[c]
            sym0 = torch.randint(0, 1 << spec.k_step, (len(members), tiles_per_rank, TRELLIS_M), generator=g)
            sym1 = torch.randint(0, 1 << spec.k_step, (len(members), tiles_per_rank, TRELLIS_M), generator=g)
            bank0[c] = materialize_rank_slice(pack_ring_words_to_bytes(sym0, spec.name).to(device))
            bank1[c] = materialize_rank_slice(pack_ring_words_to_bytes(sym1, spec.name).to(device))
        return bank0, bank1, materialize_rank_slice(slots)

    tiles_fc = (local_inter * hidden_size) // TRELLIS_T
    g0, g1, g_slot = _pack_matrix_banks(0, tiles_fc)
    u0, u1, u_slot = _pack_matrix_banks(1, tiles_fc)
    d0, d1, d_slot = _pack_matrix_banks(2, tiles_fc)

    r0_rates = materialize_rank_slice(expert_rates_u8)
    r1_rates = materialize_rank_slice(expert_rates_u8)
    r0_offsets = compute_expert_byte_offsets_i64(r0_rates, tiles_per_matrix=tiles_fc)
    r1_offsets = compute_expert_byte_offsets_i64(r1_rates, tiles_per_matrix=tiles_fc)

    p0 = NPK2ExpertLayerPayload(
        layer_idx=layer_idx,
        rank=0,
        world_size=2,
        num_experts=num_experts,
        hidden_size=hidden_size,
        local_intermediate_size=local_inter,
        ring_stride=ring_stride,
        bit_mode=bit_mode,
        expert_rates_u8=r0_rates,
        expert_byte_offsets_i64=r0_offsets,
        s0_gate=materialize_rank_slice(s0_gate_full[:, :local_inter]),
        s0_up=materialize_rank_slice(s0_up_full[:, :local_inter]),
        s0_down=materialize_rank_slice(s0_down),
        down_svh=materialize_rank_slice(down_svh),
        gate_tiles_u8=g0,
        up_tiles_u8=u0,
        down_tiles_u8=d0,
        gate_slot_u16=g_slot,
        up_slot_u16=u_slot,
        down_slot_u16=d_slot,
    )
    p1 = NPK2ExpertLayerPayload(
        layer_idx=layer_idx,
        rank=1,
        world_size=2,
        num_experts=num_experts,
        hidden_size=hidden_size,
        local_intermediate_size=local_inter,
        ring_stride=ring_stride,
        bit_mode=bit_mode,
        expert_rates_u8=r1_rates,
        expert_byte_offsets_i64=r1_offsets,
        s0_gate=materialize_rank_slice(s0_gate_full[:, local_inter:]),
        s0_up=materialize_rank_slice(s0_up_full[:, local_inter:]),
        s0_down=materialize_rank_slice(s0_down),
        down_svh=materialize_rank_slice(down_svh),
        gate_tiles_u8=g1,
        up_tiles_u8=u1,
        down_tiles_u8=d1,
        gate_slot_u16=materialize_rank_slice(g_slot),
        up_slot_u16=materialize_rank_slice(u_slot),
        down_slot_u16=materialize_rank_slice(d_slot),
    )
    return p0, p1


def build_synthetic_2layer_npk2_model(
    *,
    world_size: int = 2,
    rank: int = 0,
    layer_ids: Sequence[int] = (1, 2),
    num_experts: int = 8,
    top_k: int = 4,
    hidden_size: int = 256,
    global_intermediate: int = 256,
    vocab_size: int = 512,
    sidecar_rank_global: int = 64,
    sidecar_placement: str = "pre_allreduce_sharded",
    draft_steps: int = 7,
    mtp_d_rank: int = 16,
    ring_stride: int = 64,
    hadamard_i: int | None = None,
    bit_mode: str = "direct",
    empty_expert_id: int | None = 7,
    device: torch.device | str = "cpu",
    seed: int = 2026,
    tp2_payloads: Sequence[tuple[NPK2ExpertLayerPayload, NPK2ExpertLayerPayload]] | None = None,
) -> SyntheticDS41NPK2Model:
    """Build a 2-layer synthetic DeepSeek-V4.1 TrellisMX v2 model for rank ``rank`` of ``world_size``.

    Default ``layer_ids=(1, 2)`` covers both an Engram layer (Layer 1) and a KV/Index-source layer
    (Layer 2). When ``empty_expert_id`` is set, router correction bias suppresses that expert so the
    preflight verifies zero-routed-token empty-expert handling.
    """
    dev = torch.device(device)
    local_inter = global_intermediate // world_size
    eff_hadamard_i = hadamard_i if hadamard_i is not None else (128 if local_inter % 128 == 0 else 64)
    validate_hadamard_and_ring_alignment(local_inter, ring_stride=ring_stride, hadamard_i=eff_hadamard_i)

    if sidecar_placement == "pre_allreduce_sharded":
        sidecar_rank_local = sidecar_rank_global // world_size
        r0 = rank * sidecar_rank_local
        r1 = r0 + sidecar_rank_local
    else:
        r0 = 0
        r1 = sidecar_rank_global

    layers: list[NPK2MoELayer] = []
    for pos, li in enumerate(layer_ids):
        if tp2_payloads is not None:
            p0, p1 = tp2_payloads[pos]
        else:
            p0, p1 = build_synthetic_npk2_payload_tp2(
                layer_idx=li,
                num_experts=num_experts,
                hidden_size=hidden_size,
                global_intermediate=global_intermediate,
                ring_stride=64,
                bit_mode=bit_mode,
                device=dev,
                seed=seed,
            )
        if world_size == 2 and ring_stride == p0.ring_stride:
            payload = p0 if rank == 0 else p1
        else:
            payload = reshard_npk2_layer_payload(
                p0, p1, target_world_size=world_size, target_rank=rank, ring_stride=ring_stride
            )

        g = torch.Generator(device="cpu").manual_seed(seed + 10_000 + li * 37)
        router_w = (torch.randn((num_experts, hidden_size), generator=g) * 0.05).to(dtype=torch.bfloat16, device=dev)
        router_corr = torch.zeros((num_experts,), dtype=torch.float32, device=dev)
        if empty_expert_id is not None and 0 <= empty_expert_id < num_experts:
            router_corr[empty_expert_id] = -1e4

        u_full = (torch.randn((hidden_size, sidecar_rank_global), generator=g) * 0.02).to(
            dtype=torch.bfloat16, device=dev
        )
        v_full = (torch.randn((sidecar_rank_global, hidden_size), generator=g) * 0.02).to(
            dtype=torch.bfloat16, device=dev
        )
        sidecar = Rank64ResidualSidecar(
            materialize_rank_slice(u_full[:, r0:r1]),
            materialize_rank_slice(v_full[r0:r1, :]),
            placement=sidecar_placement,
        )

        i0 = rank * local_inter
        i1 = i0 + local_inter
        sh_g_full = _make_dense_mxfp8_projection(global_intermediate, hidden_size, device=dev, seed=seed + li * 10 + 1)
        sh_u_full = _make_dense_mxfp8_projection(global_intermediate, hidden_size, device=dev, seed=seed + li * 10 + 2)
        sh_d_full = _make_dense_mxfp8_projection(hidden_size, global_intermediate, device=dev, seed=seed + li * 10 + 3)

        sh_g = DenseMXFP8Projection(
            sh_g_full.weight_q[i0:i1],
            as_uint8_custom_op_view(sh_g_full.weight_scale)[i0:i1].view(sh_g_full.weight_scale.dtype),
            sh_g_full.s0_dense[i0:i1],
        )
        sh_u = DenseMXFP8Projection(
            sh_u_full.weight_q[i0:i1],
            as_uint8_custom_op_view(sh_u_full.weight_scale)[i0:i1].view(sh_u_full.weight_scale.dtype),
            sh_u_full.s0_dense[i0:i1],
        )
        sb0 = i0 // 32
        sb1 = i1 // 32
        sh_d = DenseMXFP8Projection(
            sh_d_full.weight_q[:, i0:i1],
            as_uint8_custom_op_view(sh_d_full.weight_scale)[:, sb0:sb1].view(sh_d_full.weight_scale.dtype),
            sh_d_full.s0_dense,
        )
        mla_out = _make_dense_mxfp8_projection(hidden_size, hidden_size, device=dev, seed=seed + li * 10 + 4)

        engram_hook = (
            EngramResidualTable(
                hidden_size=hidden_size,
                engram_dim=64,
                table_size=101,
                device=dev,
                seed=seed + li * 100 + 7,
            )
            if li in DS41_ENGRAM_LAYERS
            else None
        )
        kv_index_hook = (
            KVIndexSourceHook(
                hidden_size=hidden_size,
                kv_dim=64,
                index_dim=32,
                device=dev,
                seed=seed + li * 100 + 9,
            )
            if (li in DS41_KV_SOURCE_LAYERS or li in DS41_INDEX_SOURCE_LAYERS)
            else None
        )

        layers.append(
            NPK2MoELayer(
                payload,
                router_weight=router_w,
                router_correction=router_corr,
                mla_out_proj=mla_out,
                shared_gate=sh_g,
                shared_up=sh_u,
                shared_down=sh_d,
                sidecar=sidecar,
                engram_hook=engram_hook,
                kv_index_hook=kv_index_hook,
                top_k=top_k,
                hadamard_h=min(512, hidden_size),
                hadamard_i=eff_hadamard_i,
            )
        )

    tap = PreMTP0GlobalKVTap(
        hidden_size=hidden_size,
        q_rank=64,
        o_rank=64,
        num_heads=4,
        head_dim=64,
        kv_source_layer=20,
        index_source_layer=36,
        placement="pre_mtp0",
        device=dev,
    )
    mtp_d = MTPDStepAdapters(
        num_steps=draft_steps,
        hidden_size=hidden_size,
        rank=mtp_d_rank,
        device=dev,
    )
    draft = LocalSparkV4DraftModule(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        draft_steps=draft_steps,
        global_kv_tap=tap,
        mtp_d=mtp_d,
        device=dev,
    )
    g_head = torch.Generator(device="cpu").manual_seed(seed + 55_000)
    final_norm = torch.ones((hidden_size,), dtype=torch.bfloat16, device=dev)
    lm_head = (torch.randn((vocab_size, hidden_size), generator=g_head) * 0.02).to(dtype=torch.bfloat16, device=dev)
    return SyntheticDS41NPK2Model(layers, draft, final_norm=final_norm, lm_head=lm_head, mtp_only=True)
