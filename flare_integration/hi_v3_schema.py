# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Core Ignition declaration, manifest schema, AOT cache key, and dynamic VA/VRAM
budget verifier for ``trellismx.v2.procedural-npk2.v3`` checkpoints.

This module belongs strictly to the recipe-free ``ignition`` core layer in
``NVIDIA/hyperflare-inference``. It imports no PyTorch or model-recipe modules
so schema validation, byte accounting, AOT key derivation, and VA/VRAM
preflight checks execute ahead of CUDA context creation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any

# Frozen schema and codec identifiers.
SCHEMA_VERSION = "trellismx.v2.procedural-npk2.v3"
CODEC_NAME = "procedural-npk2"
PRIMARY_SCALE_STORAGE = "s0-fp16-epilogue"
OPTIONAL_ATTACHMENTS = frozenset({
    "s0-dense-fp16",
    "rank64-bf16-sidecar",
    "host-dual-trellis-engram-v2",
})
VALID_SIDECAR_PLACEMENTS = frozenset({
    "PreAllReduceMoE",
    "PostFFN",
})

# Frozen UTCVQ2-E4M3 trellis geometry.
VECTOR_DIM = 2
TILE_STEPS = 128
TILE_WEIGHTS = VECTOR_DIM * TILE_STEPS  # 256 weights per closed tail-biting ring
SURVIVOR_STATES = 4096
SURVIVOR_STATE_BITS = 12
PAL_HB16 = (
    0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10,
    0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20,
)
HASH_C_CONST = 0x85EBCA6B
SWIGLU_DEFAULT_LIMIT = 10.0

# CoreStorage and Ignition planning constants (hi-v078/ignition/preparation/core_storage.py
# and hi-v078/ignition/planning.py).
CORE_STORAGE_RESERVATION_BYTES = 1 << 40  # 1 TiB per-rank virtual window
DYNAMIC_VA_CAP_BYTES = CORE_STORAGE_RESERVATION_BYTES // 2  # 512 GiB dynamic VA ceiling
VMM_GRANULARITY_BYTES = 2 << 20  # 2 MiB SM120 CUDA VMM granularity
HEADROOM_BYTES = 1 << 30  # 1 GiB base preparation headroom
HEADROOM_CHUNK_TOKENS = 4096
HEADROOM_CHUNK_TOKEN_BYTES = 128 << 10  # 128 KiB per chunk token above 4096
S0_DENSE_MAX_BYTES = 5 << 20  # 5 MiB upper bound for un-rotated dense FP16 row scales
DEFAULT_MIN_DCP2_KV_TOKENS = 14_500_000

# Exact DeepSeek-V4.1-Flash paged KV and indexer record geometry (128 local tokens / page):
# - 4 kv_source_layers [2, 8, 14, 20] with compress_ratios [2, 2, 2, 1]:
#   64 + 64 + 64 + 128 = 320 latent KV records * 288 B = 92,160 B/page.
# - 8 index_source_layers [2, 8, 14, 20, 24, 28, 32, 36] with ratios [2, 2, 2, 1, 1, 1, 1, 1]:
#   (3 * 64 + 5 * 128) = 832 index records * 68 B = 56,576 B/page.
#   (First 4 index layers: 320 * 68 = 21,760 B; late 4 index layers: 512 * 68 = 34,816 B.)
COMPRESSED_KV_RECORD_BYTES = 288
INDEXER_RECORD_BYTES = 68
DSV41_KV_SOURCE_RECORDS_PER_128 = 320
DSV41_INDEX_SOURCE_RECORDS_PER_128 = 832
DSV41_KV_PAGE_BYTES_4KV_ONLY = DSV41_KV_SOURCE_RECORDS_PER_128 * COMPRESSED_KV_RECORD_BYTES  # 92,160 B
DSV41_INDEX_PAGE_BYTES_ALL_8 = DSV41_INDEX_SOURCE_RECORDS_PER_128 * INDEXER_RECORD_BYTES  # 56,576 B
DSV41_PAGE_BYTES_4KV_8INDEX = DSV41_KV_PAGE_BYTES_4KV_ONLY + DSV41_INDEX_PAGE_BYTES_ALL_8  # 148,736 B
DSV41_PAGE_BYTES_4KV_4INDEX = (
    DSV41_KV_PAGE_BYTES_4KV_ONLY + DSV41_KV_SOURCE_RECORDS_PER_128 * INDEXER_RECORD_BYTES
)  # 113,920 B

# Exact worst-case BF16 FC2 scratch for chunk=8192, top_k=6, H=5120: 503,316,480 B = 480.0 MiB.
DEFAULT_FC2_BF16_SCRATCH_BYTES = 8192 * 6 * 5120 * 2  # 503,316,480 B = 480.0 MiB


class SchemaValidationError(ValueError):
    """Base error raised when a procedural-npk2 v3 manifest fails validation."""


class HostExpertOffloadError(SchemaValidationError):
    """Raised fail-closed when host-offloaded experts are present in a zero-host-expert plan."""


class VaBudgetError(SchemaValidationError):
    """Raised when dynamic virtual address reservations violate the 512 GiB dynamic VA cap."""


class VramBudgetError(SchemaValidationError):
    """Raised when physical VRAM is exhausted or pure-VRAM KV tokens fall below the floor."""


@dataclass(frozen=True, slots=True)
class VariantSpec:
    """Frozen byte-to-E4M3 hash variant specification."""

    variant: str
    bit_mode: str
    m_const: int
    c_const: int
    survivor_states: int = SURVIVOR_STATES


DEFAULT_VARIANT = "utcvq2-direct-u4096"

VARIANT_SPECS: Mapping[str, VariantSpec] = MappingProxyType({
    "utcvq2-direct-u4096": VariantSpec(
        variant="utcvq2-direct-u4096",
        bit_mode="direct",
        m_const=0x61C86A4D,
        c_const=HASH_C_CONST,
    ),
    "utcvq2-monokor-u4096": VariantSpec(
        variant="utcvq2-monokor-u4096",
        bit_mode="monokor",
        m_const=0x61C86A4D,
        c_const=HASH_C_CONST,
    ),
})
VALID_VARIANTS = frozenset(VARIANT_SPECS)


@dataclass(frozen=True, slots=True)
class RateSpec:
    """Frozen trellis rate parameters for one rate menu entry."""

    rate_id: str
    code: int
    bpw: float
    k_step: int
    window_bits: int
    survivor_states: int
    ring_bits: int
    tile_bytes: int


RATE_MENU: Mapping[str, RateSpec] = MappingProxyType({
    "r20": RateSpec("r20", 0, 2.0, 4, 16, SURVIVOR_STATES, 512, 64),
    "r25": RateSpec("r25", 1, 2.5, 5, 17, SURVIVOR_STATES, 640, 80),
    "r30": RateSpec("r30", 2, 3.0, 6, 18, SURVIVOR_STATES, 768, 96),
    "r35": RateSpec("r35", 3, 3.5, 7, 19, SURVIVOR_STATES, 896, 112),
    "r40": RateSpec("r40", 4, 4.0, 8, 20, SURVIVOR_STATES, 1024, 128),
})
RATE_CODE_TO_ID: Mapping[int, str] = MappingProxyType({
    spec.code: rate_id for rate_id, spec in RATE_MENU.items()
})
VALID_RATES = frozenset(RATE_MENU)


def _require_strict_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise SchemaValidationError(f"{label} must be an integer >= {minimum}; got {value!r}")
    return value


def _require_sha256_hex(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise SchemaValidationError(
            f"{label} must be a 64-char lowercase hexadecimal SHA-256 digest; got {value!r}"
        )
    return value


def _align_up(nbytes: int, granularity: int = VMM_GRANULARITY_BYTES) -> int:
    if nbytes <= 0:
        return 0
    return ((nbytes + granularity - 1) // granularity) * granularity


def normalize_rate_id(value: Any, label: str = "rate") -> str:
    """Validate and normalize a rate ID string or integer rate code (0..4)."""
    if isinstance(value, str):
        if value not in RATE_MENU:
            raise SchemaValidationError(
                f"{label} must be one of {sorted(VALID_RATES)}; got {value!r}"
            )
        return value
    if type(value) is int and value in RATE_CODE_TO_ID:
        return RATE_CODE_TO_ID[value]
    raise SchemaValidationError(
        f"{label} must be a rate string in {sorted(VALID_RATES)} or code 0..4; got {value!r}"
    )


@dataclass(frozen=True, slots=True)
class ExpertMatrixRates:
    """Decoupled 3-matrix rate triple for one routed MoE expert."""

    r_gate: str
    r_up: str
    r_down: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "r_gate", normalize_rate_id(self.r_gate, "r_gate"))
        object.__setattr__(self, "r_up", normalize_rate_id(self.r_up, "r_up"))
        object.__setattr__(self, "r_down", normalize_rate_id(self.r_down, "r_down"))

    @property
    def mean_bpw(self) -> float:
        return (
            RATE_MENU[self.r_gate].bpw
            + RATE_MENU[self.r_up].bpw
            + RATE_MENU[self.r_down].bpw
        ) / 3.0

    def tile_bytes_sum(self) -> int:
        """Total bytes across one tile of each of (gate, up, down)."""
        return (
            RATE_MENU[self.r_gate].tile_bytes
            + RATE_MENU[self.r_up].tile_bytes
            + RATE_MENU[self.r_down].tile_bytes
        )

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.r_gate, self.r_up, self.r_down)

    def to_dict(self) -> dict[str, str]:
        return {"r_gate": self.r_gate, "r_up": self.r_up, "r_down": self.r_down}


@dataclass(frozen=True, slots=True)
class LayerRateTable:
    """Per-layer decoupled 3-matrix rate assignments across all routed experts."""

    layer_id: int
    experts: tuple[ExpertMatrixRates, ...]

    def __post_init__(self) -> None:
        _require_strict_int(self.layer_id, "layer_id", minimum=0)
        if not isinstance(self.experts, tuple) or not self.experts:
            raise SchemaValidationError(
                f"layer {self.layer_id} requires a nonempty tuple of ExpertMatrixRates"
            )
        if any(not isinstance(entry, ExpertMatrixRates) for entry in self.experts):
            raise SchemaValidationError(
                f"layer {self.layer_id} rate table entries must be ExpertMatrixRates"
            )

    @property
    def mean_bpw(self) -> float:
        return sum(entry.mean_bpw for entry in self.experts) / len(self.experts)

    def rank_payload_bytes(self, hidden_size: int, intermediate_per_rank: int) -> int:
        """Exact byte size of this layer's routed expert trellis bitstreams on one TP rank."""
        weights_per_matrix = hidden_size * intermediate_per_rank
        if weights_per_matrix % TILE_WEIGHTS != 0:
            raise SchemaValidationError(
                f"matrix weight count {weights_per_matrix} must be divisible by tile length {TILE_WEIGHTS}"
            )
        tiles_per_matrix = weights_per_matrix // TILE_WEIGHTS
        return tiles_per_matrix * sum(entry.tile_bytes_sum() for entry in self.experts)

    def active_rates(self) -> frozenset[str]:
        rates: set[str] = set()
        for entry in self.experts:
            rates.add(entry.r_gate)
            rates.add(entry.r_up)
            rates.add(entry.r_down)
        return frozenset(rates)

    def rate_histogram(self) -> dict[str, int]:
        counts = {rate_id: 0 for rate_id in RATE_MENU}
        for entry in self.experts:
            counts[entry.r_gate] += 1
            counts[entry.r_up] += 1
            counts[entry.r_down] += 1
        return counts


@dataclass(frozen=True, slots=True)
class DenseScaleAttachment:
    """Optional ``s0-dense-fp16`` per-row FP16 scale storage for dense MXFP8 matrices."""

    dtype: str = "fp16"
    total_bytes: int = 0
    replicated_across_tp: bool = True

    def __post_init__(self) -> None:
        if self.dtype != "fp16":
            raise SchemaValidationError(f"s0-dense-fp16 dtype must be 'fp16'; got {self.dtype!r}")
        _require_strict_int(self.total_bytes, "s0-dense-fp16.total_bytes", minimum=1)
        if self.total_bytes > S0_DENSE_MAX_BYTES:
            raise SchemaValidationError(
                f"s0-dense-fp16 total_bytes ({self.total_bytes:,}) exceeds 5 MiB limit "
                f"({S0_DENSE_MAX_BYTES:,})"
            )
        if type(self.replicated_across_tp) is not bool:
            raise SchemaValidationError("s0-dense-fp16.replicated_across_tp must be a bool")

    def bytes_per_rank(self, world_size: int) -> int:
        _require_strict_int(world_size, "world_size", minimum=1)
        if self.replicated_across_tp:
            return self.total_bytes
        return -(-self.total_bytes // world_size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "total_bytes": self.total_bytes,
            "replicated_across_tp": self.replicated_across_tp,
        }


@dataclass(frozen=True, slots=True)
class Rank64SidecarAttachment:
    """Optional ``rank64-bf16-sidecar`` per-layer MoE low-rank residual U_l (V_l^T x).

    Placement determines exact per-rank memory cost and collective semantics:
    - ``fused_into == "PreAllReduceMoE"`` with ``sharded_along_rank=True``: shards the
      inner rank-64 dimension across TP ranks and adds the partial contribution before
      the TP AllReduce (exact ``26,214,400 B = 25.0 MiB/GPU`` at 40 layers, H=5120, TP=2).
    - ``fused_into == "PostFFN"`` with ``sharded_along_rank=False``: adds the full
      low-rank residual after the TP AllReduce, requiring full replication on every rank
      (exact ``52,428,800 B = 50.0 MiB/GPU`` at 40 layers, H=5120).
    Inconsistent ``PostFFN`` + ``sharded_along_rank=True`` is rejected fail-closed.
    """

    rank: int = 64
    dtype: str = "bf16"
    sharded_along_rank: bool = True
    fused_into: str = "PreAllReduceMoE"

    def __post_init__(self) -> None:
        _require_strict_int(self.rank, "rank64-bf16-sidecar.rank", minimum=1)
        if self.rank != 64:
            raise SchemaValidationError(
                f"rank64-bf16-sidecar requires rank=64; got {self.rank}"
            )
        if self.dtype != "bf16":
            raise SchemaValidationError(
                f"rank64-bf16-sidecar dtype must be 'bf16'; got {self.dtype!r}"
            )
        if type(self.sharded_along_rank) is not bool:
            raise SchemaValidationError("rank64-bf16-sidecar.sharded_along_rank must be a bool")
        if self.fused_into not in VALID_SIDECAR_PLACEMENTS:
            raise SchemaValidationError(
                f"rank64-bf16-sidecar.fused_into must be one of {sorted(VALID_SIDECAR_PLACEMENTS)}; "
                f"got {self.fused_into!r}"
            )
        if self.fused_into == "PostFFN" and self.sharded_along_rank:
            raise SchemaValidationError(
                "rank64-bf16-sidecar added in PostFFN (after AllReduce) cannot be rank-sharded; "
                "set sharded_along_rank=False (50.0 MiB/GPU replicated) or fuse into "
                "'PreAllReduceMoE' (25.0 MiB/GPU sharded before AllReduce)"
            )
        if self.fused_into == "PreAllReduceMoE" and not self.sharded_along_rank:
            raise SchemaValidationError(
                "rank64-bf16-sidecar fused into PreAllReduceMoE must set sharded_along_rank=True "
                "so the AllReduce sums disjoint rank slices without multiplying by TP"
            )

    def bytes_per_rank(self, *, num_layers: int, hidden_size: int, world_size: int) -> int:
        _require_strict_int(world_size, "world_size", minimum=1)
        if self.sharded_along_rank and self.rank % world_size != 0:
            raise SchemaValidationError(
                f"rank64-bf16-sidecar rank ({self.rank}) must be divisible by world_size ({world_size})"
            )
        # Per layer: U_l [H, rank] + V_l [H, rank] in BF16 (2 bytes/element) = 1,310,720 B (1.25 MiB).
        per_layer_full = 2 * hidden_size * self.rank * 2
        if self.sharded_along_rank:
            return num_layers * (per_layer_full // world_size)
        return num_layers * per_layer_full

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "dtype": self.dtype,
            "sharded_along_rank": self.sharded_along_rank,
            "fused_into": self.fused_into,
        }


@dataclass(frozen=True, slots=True)
class HostDualTrellisEngramV2Attachment:
    """Optional ``host-dual-trellis-engram-v2`` host-RAM-only auxiliary Engram attachment.

    Enforces strictly zero GPU VRAM, zero GPU VA consumption, and advisory-only
    prefetch semantics backed by a synchronous miss path.
    """

    host_ram_bytes: int
    target_layers: tuple[int, ...]
    device_bytes: int = 0
    device_va_bytes: int = 0
    prefetch_on_draft_emit: bool = True
    advisory_only_with_sync_miss_path: bool = True

    def __post_init__(self) -> None:
        _require_strict_int(self.host_ram_bytes, "host-dual-trellis-engram-v2.host_ram_bytes", minimum=1)
        _require_strict_int(self.device_bytes, "host-dual-trellis-engram-v2.device_bytes", minimum=0)
        _require_strict_int(self.device_va_bytes, "host-dual-trellis-engram-v2.device_va_bytes", minimum=0)
        if self.device_bytes != 0 or self.device_va_bytes != 0:
            raise SchemaValidationError(
                "host-dual-trellis-engram-v2 must consume zero GPU VRAM and zero GPU VA; "
                f"got device_bytes={self.device_bytes}, device_va_bytes={self.device_va_bytes}"
            )
        if (
            not isinstance(self.target_layers, tuple)
            or not self.target_layers
            or any(type(layer) is not int or layer < 0 for layer in self.target_layers)
            or len(set(self.target_layers)) != len(self.target_layers)
            or list(self.target_layers) != sorted(self.target_layers)
        ):
            raise SchemaValidationError(
                "host-dual-trellis-engram-v2.target_layers must be a strictly ascending tuple of layer IDs"
            )
        if type(self.prefetch_on_draft_emit) is not bool:
            raise SchemaValidationError(
                "host-dual-trellis-engram-v2.prefetch_on_draft_emit must be a bool"
            )
        if self.advisory_only_with_sync_miss_path is not True:
            raise SchemaValidationError(
                "host-dual-trellis-engram-v2 prefetch must be strictly advisory with a synchronous miss path"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_ram_bytes": self.host_ram_bytes,
            "target_layers": list(self.target_layers),
            "device_bytes": 0,
            "device_va_bytes": 0,
            "prefetch_on_draft_emit": self.prefetch_on_draft_emit,
            "advisory_only_with_sync_miss_path": self.advisory_only_with_sync_miss_path,
        }


@dataclass(frozen=True, slots=True)
class VerifyScheduleContract:
    """Collective-safe, unbiased marginal-cost verification contract.

    Invariants enforced fail-closed:
    - ``aot_compiled_k_buckets`` is a sorted non-empty subset of ``[1..7]``; runtime
      marginal-cost selection picks strictly from this compiled catalog.
    - ``rank0_broadcast_required`` must be True so rank 0 broadcasts ONE agreed ``k``
      to all TP ranks before graph launch, preventing collective deadlocks.
    - ``pre_sampling_decision_only`` must be True so for ``T > 0``, verify length ``k``
      is selected strictly before sampling from prior-round statistics and never drops a
      drafted token conditioned on its own sampled value or confidence.
    - ``atomic_versioned_state_rollback`` must be True so KV mirrors, all 8
      ``index_source_layers`` states, and Engram rolling history commit or roll back
      under one versioned ``StateEpoch``.
    """

    aot_compiled_k_buckets: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
    rank0_broadcast_required: bool = True
    pre_sampling_decision_only: bool = True
    atomic_versioned_state_rollback: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.aot_compiled_k_buckets, tuple)
            or not self.aot_compiled_k_buckets
            or any(type(k) is not int or not 1 <= k <= 7 for k in self.aot_compiled_k_buckets)
            or list(self.aot_compiled_k_buckets) != sorted(set(self.aot_compiled_k_buckets))
        ):
            raise SchemaValidationError(
                "aot_compiled_k_buckets must be a strictly ascending non-empty tuple of ints in 1..=7"
            )
        if self.rank0_broadcast_required is not True:
            raise SchemaValidationError(
                "VerifyScheduleContract requires rank0_broadcast_required=True to prevent TP collective deadlocks"
            )
        if self.pre_sampling_decision_only is not True:
            raise SchemaValidationError(
                "VerifyScheduleContract requires pre_sampling_decision_only=True to preserve unbiased T > 0 sampling"
            )
        if self.atomic_versioned_state_rollback is not True:
            raise SchemaValidationError(
                "VerifyScheduleContract requires atomic_versioned_state_rollback=True across KV, indexer, and Engram"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "aot_compiled_k_buckets": list(self.aot_compiled_k_buckets),
            "rank0_broadcast_required": self.rank0_broadcast_required,
            "pre_sampling_decision_only": self.pre_sampling_decision_only,
            "atomic_versioned_state_rollback": self.atomic_versioned_state_rollback,
        }


@dataclass(frozen=True, slots=True)
class AotCacheKey:
    """Deterministic AOT forward/kernel cache key distinguishing Green Context SM partitions.

    Key tuple:
    ``(major, minor, active_sm_count_greenctx, codec_lock_sha256, kernel_src_sha256,
       tp_size, rate_set, cuda_version)``

    Explicitly separates a 184-SM Green Context compute partition (``184+4`` slab AR)
    from a 188-SM unpartitioned physical SM120 device, while remaining invariant across
    identical-silicon marketing strings (Max-Q vs Workstation Edition).
    """

    major: int
    minor: int
    active_sm_count_greenctx: int
    codec_lock_sha256: str
    kernel_src_sha256: str
    tp_size: int
    rate_set: tuple[str, ...]
    cuda_version: str
    physical_sm_count: int | None = None

    def __post_init__(self) -> None:
        _require_strict_int(self.major, "major", minimum=1)
        _require_strict_int(self.minor, "minor", minimum=0)
        _require_strict_int(self.active_sm_count_greenctx, "active_sm_count_greenctx", minimum=1)
        if self.physical_sm_count is not None:
            _require_strict_int(self.physical_sm_count, "physical_sm_count", minimum=1)
            if self.active_sm_count_greenctx > self.physical_sm_count:
                raise SchemaValidationError(
                    f"active_sm_count_greenctx ({self.active_sm_count_greenctx}) cannot exceed "
                    f"physical_sm_count ({self.physical_sm_count})"
                )
        _require_sha256_hex(self.codec_lock_sha256, "codec_lock_sha256")
        _require_sha256_hex(self.kernel_src_sha256, "kernel_src_sha256")
        _require_strict_int(self.tp_size, "tp_size", minimum=1)
        if not isinstance(self.rate_set, tuple) or not self.rate_set:
            raise SchemaValidationError("rate_set must be a non-empty tuple of rate IDs")
        normalized = tuple(sorted({normalize_rate_id(r, "rate_set") for r in self.rate_set}))
        if normalized != self.rate_set:
            raise SchemaValidationError(
                f"rate_set must be strictly sorted unique canonical rate IDs; expected {normalized}, "
                f"got {self.rate_set}"
            )
        if not isinstance(self.cuda_version, str) or not self.cuda_version.strip():
            raise SchemaValidationError("cuda_version must be a non-empty string")

    def as_tuple(self) -> tuple[int, int, int, str, str, int, tuple[str, ...], str]:
        return (
            self.major,
            self.minor,
            self.active_sm_count_greenctx,
            self.codec_lock_sha256,
            self.kernel_src_sha256,
            self.tp_size,
            self.rate_set,
            self.cuda_version,
        )

    def digest(self) -> str:
        payload = json.dumps(
            {
                "major": self.major,
                "minor": self.minor,
                "active_sm_count_greenctx": self.active_sm_count_greenctx,
                "codec_lock_sha256": self.codec_lock_sha256,
                "kernel_src_sha256": self.kernel_src_sha256,
                "tp_size": self.tp_size,
                "rate_set": list(self.rate_set),
                "cuda_version": self.cuda_version,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class ModelGeometry:
    """Architecture-neutral MoE geometry validated by the v3 schema.

    When ``locked_tp_size`` is set (default ``2`` for ``H128`` on ``I_tp2 = 1152``),
    every TP query fails closed if ``world_size != locked_tp_size`` or if
    ``intermediate_per_rank % hadamard_intermediate_block != 0``.
    """

    num_layers: int
    num_routed_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    ring_stride_k: int = 64
    hadamard_hidden_block: int = 512
    hadamard_intermediate_block: int = 128
    locked_tp_size: int | None = 2
    kv_source_layers: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layers: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    engram_layers: tuple[int, ...] = (1, 14)

    def __post_init__(self) -> None:
        _require_strict_int(self.num_layers, "num_layers", minimum=1)
        _require_strict_int(self.num_routed_experts, "num_routed_experts", minimum=1)
        _require_strict_int(self.hidden_size, "hidden_size", minimum=256)
        _require_strict_int(self.intermediate_size, "intermediate_size", minimum=256)
        _require_strict_int(self.top_k, "top_k", minimum=1)
        if self.top_k > self.num_routed_experts:
            raise SchemaValidationError("top_k cannot exceed num_routed_experts")
        if self.ring_stride_k not in (64, 128):
            raise SchemaValidationError(
                f"ring_stride_k must be 64 (universal) or 128 (K%128==0 guarded); got {self.ring_stride_k!r}"
            )
        if self.hidden_size % self.hadamard_hidden_block != 0:
            raise SchemaValidationError(
                f"hidden_size ({self.hidden_size}) must be divisible by H_block ({self.hadamard_hidden_block})"
            )
        if self.intermediate_size % self.hadamard_intermediate_block != 0:
            raise SchemaValidationError(
                f"intermediate_size ({self.intermediate_size}) must be divisible by I_block "
                f"({self.hadamard_intermediate_block})"
            )
        if self.locked_tp_size is not None:
            _require_strict_int(self.locked_tp_size, "locked_tp_size", minimum=1)
            # Validate immediately that locked TP satisfies H128 intermediate divisibility.
            self.intermediate_per_rank(self.locked_tp_size)
        for name, layers in (
            ("kv_source_layers", self.kv_source_layers),
            ("index_source_layers", self.index_source_layers),
            ("engram_layers", self.engram_layers),
        ):
            if (
                not isinstance(layers, tuple)
                or any(type(layer) is not int or not 0 <= layer < self.num_layers for layer in layers)
                or list(layers) != sorted(set(layers))
            ):
                raise SchemaValidationError(
                    f"{name} must be a strictly ascending tuple of valid layer indices in 0..{self.num_layers - 1}"
                )
        if not set(self.kv_source_layers) <= set(self.index_source_layers):
            raise SchemaValidationError("kv_source_layers must be a subset of index_source_layers")

    def intermediate_per_rank(self, world_size: int) -> int:
        _require_strict_int(world_size, "world_size", minimum=1)
        if self.locked_tp_size is not None and world_size != self.locked_tp_size:
            raise SchemaValidationError(
                f"checkpoint geometry is locked to TP={self.locked_tp_size} "
                f"(H{self.hadamard_intermediate_block} on I_tp{self.locked_tp_size}="
                f"{self.intermediate_size // self.locked_tp_size}); got TP={world_size}"
            )
        if self.intermediate_size % world_size != 0:
            raise SchemaValidationError(
                f"intermediate_size ({self.intermediate_size}) is not divisible by TP world_size ({world_size})"
            )
        per_rank = self.intermediate_size // world_size
        if per_rank % self.hadamard_intermediate_block != 0:
            raise SchemaValidationError(
                f"per-rank intermediate dimension ({per_rank}) at TP={world_size} is not divisible by "
                f"H{self.hadamard_intermediate_block} coupled Hadamard block ({self.hadamard_intermediate_block})"
            )
        if per_rank % self.ring_stride_k != 0:
            raise SchemaValidationError(
                f"per-rank intermediate dimension ({per_rank}) at TP={world_size} is not divisible by "
                f"ring_stride_k={self.ring_stride_k}"
            )
        if self.hidden_size % self.ring_stride_k != 0:
            raise SchemaValidationError(
                f"hidden_size ({self.hidden_size}) is not divisible by ring_stride_k={self.ring_stride_k}"
            )
        if (self.hidden_size * per_rank) % TILE_WEIGHTS != 0:
            raise SchemaValidationError(
                f"per-rank expert matrix size ({self.hidden_size}x{per_rank}) must be a multiple of {TILE_WEIGHTS}"
            )
        return per_rank

    def s0_epilogue_bytes_per_rank(self, world_size: int, *, dtype_bytes: int = 2) -> int:
        """Exact per-row s0[E, N] epilogue scale bytes per rank across (gate, up, down).

        At 40 layers, 384 experts, H=5120, I_tp2=1152, FP16 (2 B):
        ``40 * 384 * (2 * 1152 + 5120) * 2 = 228,065,280 B = 217.5 MiB/GPU``.
        """
        if dtype_bytes not in (2, 4):
            raise SchemaValidationError(f"s0 epilogue dtype_bytes must be 2 (FP16) or 4 (FP32); got {dtype_bytes}")
        i_rank = self.intermediate_per_rank(world_size)
        rows_per_expert = 2 * i_rank + self.hidden_size
        return self.num_layers * self.num_routed_experts * rows_per_expert * dtype_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "num_routed_experts": self.num_routed_experts,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "top_k": self.top_k,
            "ring_stride_k": self.ring_stride_k,
            "hadamard_hidden_block": self.hadamard_hidden_block,
            "hadamard_intermediate_block": self.hadamard_intermediate_block,
            "locked_tp_size": self.locked_tp_size,
            "kv_source_layers": list(self.kv_source_layers),
            "index_source_layers": list(self.index_source_layers),
            "engram_layers": list(self.engram_layers),
        }


@dataclass(frozen=True, slots=True)
class ProceduralNpk2V3Manifest:
    """Validated ``trellismx.v2.procedural-npk2.v3`` checkpoint declaration manifest."""

    schema: str
    codec: str
    variant: str
    bit_mode: str
    m_const: int
    c_const: int
    survivor_states: int
    scale_storage: str
    s0_dtype: str
    qmma_sfb: int
    geometry: ModelGeometry
    layer_rates: tuple[LayerRateTable, ...]
    gain_by_rate: Mapping[str, float]
    verify_schedule: VerifyScheduleContract = VerifyScheduleContract()
    s0_dense: DenseScaleAttachment | None = None
    rank64_sidecar: Rank64SidecarAttachment | None = None
    host_dual_trellis_engram_v2: HostDualTrellisEngramV2Attachment | None = None
    host_expert_bytes: int = 0
    offloaded_experts: int = 0

    def __post_init__(self) -> None:
        if self.schema != SCHEMA_VERSION:
            raise SchemaValidationError(
                f"schema must be {SCHEMA_VERSION!r}; got {self.schema!r}"
            )
        if self.codec != CODEC_NAME:
            raise SchemaValidationError(
                f"codec must be {CODEC_NAME!r}; got {self.codec!r}"
            )
        if self.variant not in VARIANT_SPECS:
            raise SchemaValidationError(
                f"variant must be one of {sorted(VALID_VARIANTS)}; got {self.variant!r}"
            )
        spec = VARIANT_SPECS[self.variant]
        if self.bit_mode != spec.bit_mode:
            raise SchemaValidationError(
                f"variant {self.variant!r} requires bit_mode={spec.bit_mode!r}; got {self.bit_mode!r}"
            )
        if self.m_const != spec.m_const or self.c_const != spec.c_const:
            raise SchemaValidationError(
                f"variant {self.variant!r} requires M_CONST={spec.m_const:#x}, C_CONST={spec.c_const:#x}; "
                f"got M_CONST={self.m_const:#x}, C_CONST={self.c_const:#x}"
            )
        if self.survivor_states != SURVIVOR_STATES:
            raise SchemaValidationError(
                f"survivor_states must be {SURVIVOR_STATES}; got {self.survivor_states!r}"
            )
        if self.scale_storage != PRIMARY_SCALE_STORAGE:
            raise SchemaValidationError(
                f"scale_storage must be {PRIMARY_SCALE_STORAGE!r}; got {self.scale_storage!r}"
            )
        if self.s0_dtype not in ("fp16", "fp32"):
            raise SchemaValidationError(f"s0_dtype must be 'fp16' or 'fp32'; got {self.s0_dtype!r}")
        if self.qmma_sfb != 127:
            raise SchemaValidationError(
                f"qmma_sfb must be 127 (UE8M0 1.0 inside QMMA); got {self.qmma_sfb!r}"
            )
        if not isinstance(self.geometry, ModelGeometry):
            raise SchemaValidationError("geometry must be a ModelGeometry instance")
        if not isinstance(self.verify_schedule, VerifyScheduleContract):
            raise SchemaValidationError("verify_schedule must be a VerifyScheduleContract instance")
        if len(self.layer_rates) != self.geometry.num_layers:
            raise SchemaValidationError(
                f"layer_rates length ({len(self.layer_rates)}) must equal num_layers "
                f"({self.geometry.num_layers})"
            )
        seen_layers: set[int] = set()
        for expected_idx, table in enumerate(self.layer_rates):
            if not isinstance(table, LayerRateTable):
                raise SchemaValidationError("layer_rates must contain LayerRateTable entries")
            if table.layer_id != expected_idx or table.layer_id in seen_layers:
                raise SchemaValidationError(
                    f"layer_rates must be ordered 0..{self.geometry.num_layers - 1}; "
                    f"found layer_id={table.layer_id} at index {expected_idx}"
                )
            seen_layers.add(table.layer_id)
            if len(table.experts) != self.geometry.num_routed_experts:
                raise SchemaValidationError(
                    f"layer {table.layer_id} declares {len(table.experts)} experts; "
                    f"expected {self.geometry.num_routed_experts}"
                )
        if not isinstance(self.gain_by_rate, Mapping) or set(self.gain_by_rate) != VALID_RATES:
            raise SchemaValidationError(
                f"gain_by_rate must specify exact keys {sorted(VALID_RATES)}"
            )
        frozen_gains: dict[str, float] = {}
        for rate_id, gain in self.gain_by_rate.items():
            if type(gain) not in (int, float) or not math.isfinite(gain) or gain <= 0.0:
                raise SchemaValidationError(
                    f"gain_by_rate[{rate_id!r}] must be a finite positive number; got {gain!r}"
                )
            frozen_gains[rate_id] = float(gain)
        object.__setattr__(self, "gain_by_rate", MappingProxyType(frozen_gains))
        if self.host_dual_trellis_engram_v2 is not None:
            for layer_id in self.host_dual_trellis_engram_v2.target_layers:
                if layer_id >= self.geometry.num_layers:
                    raise SchemaValidationError(
                        f"host-dual-trellis-engram-v2 target layer {layer_id} exceeds "
                        f"num_layers ({self.geometry.num_layers})"
                    )
        _require_strict_int(self.host_expert_bytes, "host_expert_bytes", minimum=0)
        _require_strict_int(self.offloaded_experts, "offloaded_experts", minimum=0)

    @property
    def effective_expert_bpw(self) -> float:
        return sum(layer.mean_bpw for layer in self.layer_rates) / len(self.layer_rates)

    @property
    def active_rate_set(self) -> tuple[str, ...]:
        rates: set[str] = set()
        for layer in self.layer_rates:
            rates.update(layer.active_rates())
        return tuple(sorted(rates))

    @property
    def active_attachments(self) -> tuple[str, ...]:
        names: list[str] = []
        if self.s0_dense is not None:
            names.append("s0-dense-fp16")
        if self.rank64_sidecar is not None:
            names.append("rank64-bf16-sidecar")
        if self.host_dual_trellis_engram_v2 is not None:
            names.append("host-dual-trellis-engram-v2")
        return tuple(names)

    def codec_lock_sha256(self) -> str:
        """Deterministic SHA-256 fingerprint of frozen codec parameters for AOT cache keying."""
        payload = json.dumps(
            {
                "schema": self.schema,
                "codec": self.codec,
                "variant": self.variant,
                "bit_mode": self.bit_mode,
                "m_const": self.m_const,
                "c_const": self.c_const,
                "survivor_states": self.survivor_states,
                "pal_hb16": list(PAL_HB16),
                "scale_storage": self.scale_storage,
                "s0_dtype": self.s0_dtype,
                "qmma_sfb": self.qmma_sfb,
                "ring_stride_k": self.geometry.ring_stride_k,
                "hadamard_hidden_block": self.geometry.hadamard_hidden_block,
                "hadamard_intermediate_block": self.geometry.hadamard_intermediate_block,
                "gain_by_rate": dict(self.gain_by_rate),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def build_aot_cache_key(
        self,
        *,
        major: int,
        minor: int,
        active_sm_count_greenctx: int,
        kernel_src_sha256: str,
        tp_size: int,
        cuda_version: str,
        physical_sm_count: int | None = None,
    ) -> AotCacheKey:
        """Construct the hardened AOT cache key bound to this manifest and Green Context SM partition."""
        # Validate TP compatibility (including explicit TP=2 H128 lock).
        self.geometry.intermediate_per_rank(tp_size)
        return AotCacheKey(
            major=major,
            minor=minor,
            active_sm_count_greenctx=active_sm_count_greenctx,
            codec_lock_sha256=self.codec_lock_sha256(),
            kernel_src_sha256=kernel_src_sha256,
            tp_size=tp_size,
            rate_set=self.active_rate_set,
            cuda_version=cuda_version,
            physical_sm_count=physical_sm_count,
        )

    def expert_payload_bytes_per_rank(self, world_size: int) -> int:
        """Exact routed expert trellis bitstream bytes on one TP rank."""
        i_rank = self.geometry.intermediate_per_rank(world_size)
        return sum(
            layer.rank_payload_bytes(self.geometry.hidden_size, i_rank)
            for layer in self.layer_rates
        )

    def s0_epilogue_bytes_per_rank(self, world_size: int) -> int:
        dtype_bytes = 2 if self.s0_dtype == "fp16" else 4
        return self.geometry.s0_epilogue_bytes_per_rank(world_size, dtype_bytes=dtype_bytes)

    def rate_table_metadata_bytes_per_rank(self) -> int:
        """3 rate bytes per routed expert per layer (replicated across ranks)."""
        return self.geometry.num_layers * self.geometry.num_routed_experts * 3

    def attachment_device_bytes_per_rank(self, world_size: int) -> int:
        total = 0
        if self.s0_dense is not None:
            total += self.s0_dense.bytes_per_rank(world_size)
        if self.rank64_sidecar is not None:
            total += self.rank64_sidecar.bytes_per_rank(
                num_layers=self.geometry.num_layers,
                hidden_size=self.geometry.hidden_size,
                world_size=world_size,
            )
        if self.host_dual_trellis_engram_v2 is not None:
            # Always 0 by dataclass invariant.
            total += self.host_dual_trellis_engram_v2.device_bytes
        return total

    def to_dict(self) -> dict[str, Any]:
        attachments: dict[str, Any] = {}
        if self.s0_dense is not None:
            attachments["s0-dense-fp16"] = self.s0_dense.to_dict()
        if self.rank64_sidecar is not None:
            attachments["rank64-bf16-sidecar"] = self.rank64_sidecar.to_dict()
        if self.host_dual_trellis_engram_v2 is not None:
            attachments["host-dual-trellis-engram-v2"] = self.host_dual_trellis_engram_v2.to_dict()
        return {
            "schema": self.schema,
            "codec": self.codec,
            "variant": self.variant,
            "bit_mode": self.bit_mode,
            "m_const": self.m_const,
            "c_const": self.c_const,
            "survivor_states": self.survivor_states,
            "scale_storage": self.scale_storage,
            "s0_dtype": self.s0_dtype,
            "qmma_sfb": self.qmma_sfb,
            "geometry": self.geometry.to_dict(),
            "gain_by_rate": dict(self.gain_by_rate),
            "verify_schedule": self.verify_schedule.to_dict(),
            "layer_rates": [
                {
                    "layer_id": layer.layer_id,
                    "experts": [entry.as_tuple() for entry in layer.experts],
                }
                for layer in self.layer_rates
            ],
            "attachments": attachments,
            "host_expert_bytes": self.host_expert_bytes,
            "offloaded_experts": self.offloaded_experts,
        }


def validate_v3_manifest(raw: Mapping[str, Any]) -> ProceduralNpk2V3Manifest:
    """Parse and fail-closed validate a ``trellismx.v2.procedural-npk2.v3`` manifest dict."""
    if not isinstance(raw, Mapping):
        raise SchemaValidationError("manifest must be a JSON object / mapping")
    allowed_top_keys = frozenset({
        "schema",
        "codec",
        "variant",
        "bit_mode",
        "m_const",
        "c_const",
        "survivor_states",
        "scale_storage",
        "s0_dtype",
        "qmma_sfb",
        "geometry",
        "gain_by_rate",
        "verify_schedule",
        "layer_rates",
        "attachments",
        "host_expert_bytes",
        "offloaded_experts",
    })
    unknown_top = set(raw) - allowed_top_keys
    if unknown_top:
        raise SchemaValidationError(f"manifest contains unsupported keys: {sorted(unknown_top)}")

    required = (
        "schema",
        "codec",
        "variant",
        "scale_storage",
        "geometry",
        "gain_by_rate",
        "layer_rates",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise SchemaValidationError(f"manifest lacks required fields: {missing}")

    variant = raw["variant"]
    if not isinstance(variant, str) or variant not in VARIANT_SPECS:
        raise SchemaValidationError(
            f"variant must be one of {sorted(VALID_VARIANTS)}; got {variant!r}"
        )
    spec = VARIANT_SPECS[variant]

    geom_raw = raw["geometry"]
    if not isinstance(geom_raw, Mapping):
        raise SchemaValidationError("geometry must be a mapping")
    geometry = ModelGeometry(
        num_layers=geom_raw.get("num_layers"),
        num_routed_experts=geom_raw.get("num_routed_experts"),
        hidden_size=geom_raw.get("hidden_size"),
        intermediate_size=geom_raw.get("intermediate_size"),
        top_k=geom_raw.get("top_k"),
        ring_stride_k=geom_raw.get("ring_stride_k", 64),
        hadamard_hidden_block=geom_raw.get("hadamard_hidden_block", 512),
        hadamard_intermediate_block=geom_raw.get("hadamard_intermediate_block", 128),
        locked_tp_size=geom_raw.get("locked_tp_size", 2),
        kv_source_layers=tuple(geom_raw.get("kv_source_layers", (2, 8, 14, 20))),
        index_source_layers=tuple(
            geom_raw.get("index_source_layers", (2, 8, 14, 20, 24, 28, 32, 36))
        ),
        engram_layers=tuple(geom_raw.get("engram_layers", (1, 14))),
    )

    vs_raw = raw.get("verify_schedule")
    if vs_raw is None:
        verify_schedule = VerifyScheduleContract()
    else:
        if not isinstance(vs_raw, Mapping):
            raise SchemaValidationError("verify_schedule must be a mapping")
        buckets_raw = vs_raw.get("aot_compiled_k_buckets", (1, 2, 3, 4, 5, 6, 7))
        if not isinstance(buckets_raw, (list, tuple)):
            raise SchemaValidationError("verify_schedule.aot_compiled_k_buckets must be a sequence")
        verify_schedule = VerifyScheduleContract(
            aot_compiled_k_buckets=tuple(buckets_raw),
            rank0_broadcast_required=vs_raw.get("rank0_broadcast_required", True),
            pre_sampling_decision_only=vs_raw.get("pre_sampling_decision_only", True),
            atomic_versioned_state_rollback=vs_raw.get("atomic_versioned_state_rollback", True),
        )

    layers_raw = raw["layer_rates"]
    if not isinstance(layers_raw, Sequence) or isinstance(layers_raw, (str, bytes)):
        raise SchemaValidationError("layer_rates must be a sequence")
    parsed_layers: list[LayerRateTable] = []
    for item in layers_raw:
        if not isinstance(item, Mapping):
            raise SchemaValidationError("each layer_rates entry must be a mapping")
        layer_id = item.get("layer_id")
        experts_raw = item.get("experts")
        if not isinstance(experts_raw, Sequence) or isinstance(experts_raw, (str, bytes)):
            raise SchemaValidationError(f"layer {layer_id!r} experts must be a sequence")
        parsed_experts: list[ExpertMatrixRates] = []
        for idx, entry in enumerate(experts_raw):
            if isinstance(entry, Mapping):
                if set(entry) != {"r_gate", "r_up", "r_down"}:
                    raise SchemaValidationError(
                        f"layer {layer_id} expert {idx} must declare exact keys "
                        "('r_gate', 'r_up', 'r_down')"
                    )
                parsed_experts.append(
                    ExpertMatrixRates(entry["r_gate"], entry["r_up"], entry["r_down"])
                )
            elif isinstance(entry, (list, tuple)) and len(entry) == 3:
                parsed_experts.append(ExpertMatrixRates(entry[0], entry[1], entry[2]))
            else:
                raise SchemaValidationError(
                    f"layer {layer_id} expert {idx} must be a 3-tuple or {{r_gate, r_up, r_down}} dict"
                )
        parsed_layers.append(LayerRateTable(layer_id=layer_id, experts=tuple(parsed_experts)))

    attachments_raw = raw.get("attachments", {})
    if not isinstance(attachments_raw, Mapping):
        raise SchemaValidationError("attachments must be a mapping")
    unknown_attach = set(attachments_raw) - OPTIONAL_ATTACHMENTS
    if unknown_attach:
        raise SchemaValidationError(
            f"unsupported attachments: {sorted(unknown_attach)}; "
            f"allowed: {sorted(OPTIONAL_ATTACHMENTS)}"
        )

    s0_dense = None
    if "s0-dense-fp16" in attachments_raw and attachments_raw["s0-dense-fp16"] is not None:
        val = attachments_raw["s0-dense-fp16"]
        if not isinstance(val, Mapping):
            raise SchemaValidationError("s0-dense-fp16 attachment must be a mapping")
        s0_dense = DenseScaleAttachment(
            dtype=val.get("dtype", "fp16"),
            total_bytes=val.get("total_bytes"),
            replicated_across_tp=val.get("replicated_across_tp", True),
        )

    rank64_sidecar = None
    if "rank64-bf16-sidecar" in attachments_raw and attachments_raw["rank64-bf16-sidecar"] is not None:
        val = attachments_raw["rank64-bf16-sidecar"]
        if not isinstance(val, Mapping):
            raise SchemaValidationError("rank64-bf16-sidecar attachment must be a mapping")
        fused_into = val.get("fused_into", "PreAllReduceMoE")
        default_sharded = fused_into == "PreAllReduceMoE"
        rank64_sidecar = Rank64SidecarAttachment(
            rank=val.get("rank", 64),
            dtype=val.get("dtype", "bf16"),
            sharded_along_rank=val.get("sharded_along_rank", default_sharded),
            fused_into=fused_into,
        )

    engram_v2 = None
    if (
        "host-dual-trellis-engram-v2" in attachments_raw
        and attachments_raw["host-dual-trellis-engram-v2"] is not None
    ):
        val = attachments_raw["host-dual-trellis-engram-v2"]
        if not isinstance(val, Mapping):
            raise SchemaValidationError("host-dual-trellis-engram-v2 attachment must be a mapping")
        layers_val = val.get("target_layers")
        if not isinstance(layers_val, (list, tuple)):
            raise SchemaValidationError("host-dual-trellis-engram-v2.target_layers must be a list/tuple")
        engram_v2 = HostDualTrellisEngramV2Attachment(
            host_ram_bytes=val.get("host_ram_bytes"),
            target_layers=tuple(layers_val),
            device_bytes=val.get("device_bytes", 0),
            device_va_bytes=val.get("device_va_bytes", 0),
            prefetch_on_draft_emit=val.get("prefetch_on_draft_emit", True),
            advisory_only_with_sync_miss_path=val.get("advisory_only_with_sync_miss_path", True),
        )

    return ProceduralNpk2V3Manifest(
        schema=raw["schema"],
        codec=raw["codec"],
        variant=variant,
        bit_mode=raw.get("bit_mode", spec.bit_mode),
        m_const=raw.get("m_const", spec.m_const),
        c_const=raw.get("c_const", spec.c_const),
        survivor_states=raw.get("survivor_states", SURVIVOR_STATES),
        scale_storage=raw["scale_storage"],
        s0_dtype=raw.get("s0_dtype", "fp16"),
        qmma_sfb=raw.get("qmma_sfb", 127),
        geometry=geometry,
        layer_rates=tuple(parsed_layers),
        gain_by_rate=raw["gain_by_rate"],
        verify_schedule=verify_schedule,
        s0_dense=s0_dense,
        rank64_sidecar=rank64_sidecar,
        host_dual_trellis_engram_v2=engram_v2,
        host_expert_bytes=raw.get("host_expert_bytes", 0),
        offloaded_experts=raw.get("offloaded_experts", 0),
    )


@dataclass(frozen=True, slots=True)
class ServingBudgetSpec:
    """Target hardware and runtime geometry for exact integer-byte AOT preflight verification.

    Defaults model DeepSeek-V4.1-Flash-1214 on 2x RTX PRO 6000 Blackwell (97,887 MiB usable):
    - Locked ``TP=2``, ``DCP=2`` (256 logical tokens / page across 2 ranks).
    - Exact paged KV + all 8 ``index_source_layers``: ``148,736 B/page/rank``
      (``92,160 B`` across 4 KV source layers + ``56,576 B`` across all 8 index source layers).
    - Worst-case BF16 FC2 scratch reserved by default (``503,316,480 B = 480.0 MiB`` at
      ``prefill_chunk = 8192, top_k = 6, H = 5120``) unless ``fc2_scatter_add_fused=True``.
    - Explicit mirrored KV reserve for ``C <= 2`` hybrid mirroring (``1,024`` mirror pages =
      ``262,144`` mirrored tokens deducted before checking the ``>= 14.5M`` net DCP=2 KV floor).
    """

    world_size: int = 2
    dcp_degree: int = 2
    gpu_total_bytes: int = 96 << 30  # 96 GiB nominal RTX PRO 6000 Blackwell
    gpu_free_bytes: int = 102_641_926_144  # 97,887 MiB usable physical VRAM on RTX PRO 6000
    # DSV4.1 non-MoE backbone (9,846,748,608 / 2 = 4,923,374,304 B/rank) +
    # quantized LocalSpark v4 / MTP-7 draft (1,200,000,000 B/rank, ~2.4 GB total MXFP8/NVFP4).
    dense_and_draft_bytes_per_rank: int = 6_123_374_304
    graph_and_scratch_bytes_per_rank: int = 1_610_612_736  # 1.5 GiB --mtp-only graph + scratch
    fc2_scatter_add_fused: bool = False  # False reserves exact 480.0 MiB BF16 FC2 scratch
    state_row_bytes: int = 3_043_840  # Verified DSV4.1 speculative state row bytes
    max_concurrency: int = 32
    draft_tokens: int = 7
    snapshot_state_rows: int = 256  # CACHE_STATES_PER_REQUEST (8) * 32
    base_page_tokens: int = 128
    # Exact per-rank page bytes covering 4 kv_source_layers (92,160 B) + all 8 index_source_layers (56,576 B).
    kv_latent_page_bytes_per_rank: int = DSV41_KV_PAGE_BYTES_4KV_ONLY  # 92,160 B
    kv_index_page_bytes_per_rank: int = DSV41_INDEX_PAGE_BYTES_ALL_8  # 56,576 B
    # Mirrored KV page reserve for C <= 2 low-concurrency mirroring (1,024 pages = 262,144 tokens).
    mirrored_kv_reserve_pages: int = 1024
    prefill_chunk: int = 8192
    reserve_bytes: int = 0
    device_pool_vram_bytes: int = 0
    device_pool_va_bytes: int = 0
    max_kv_pages_va: int | None = None
    require_zero_host_experts: bool = True
    min_kv_tokens: int = DEFAULT_MIN_DCP2_KV_TOKENS
    va_cap_bytes: int = DYNAMIC_VA_CAP_BYTES

    def __post_init__(self) -> None:
        _require_strict_int(self.world_size, "world_size", minimum=1)
        _require_strict_int(self.dcp_degree, "dcp_degree", minimum=1)
        if self.dcp_degree > self.world_size or self.world_size % self.dcp_degree != 0:
            raise SchemaValidationError(
                f"dcp_degree ({self.dcp_degree}) must divide world_size ({self.world_size})"
            )
        _require_strict_int(self.gpu_total_bytes, "gpu_total_bytes", minimum=1)
        _require_strict_int(self.gpu_free_bytes, "gpu_free_bytes", minimum=1)
        if self.gpu_free_bytes > self.gpu_total_bytes:
            raise SchemaValidationError("gpu_free_bytes cannot exceed gpu_total_bytes")
        _require_strict_int(self.dense_and_draft_bytes_per_rank, "dense_and_draft_bytes_per_rank", minimum=0)
        _require_strict_int(self.graph_and_scratch_bytes_per_rank, "graph_and_scratch_bytes_per_rank", minimum=0)
        if type(self.fc2_scatter_add_fused) is not bool:
            raise SchemaValidationError("fc2_scatter_add_fused must be a bool")
        _require_strict_int(self.state_row_bytes, "state_row_bytes", minimum=1)
        _require_strict_int(self.max_concurrency, "max_concurrency", minimum=1)
        _require_strict_int(self.draft_tokens, "draft_tokens", minimum=0)
        _require_strict_int(self.snapshot_state_rows, "snapshot_state_rows", minimum=0)
        _require_strict_int(self.base_page_tokens, "base_page_tokens", minimum=1)
        _require_strict_int(self.kv_latent_page_bytes_per_rank, "kv_latent_page_bytes_per_rank", minimum=1)
        _require_strict_int(self.kv_index_page_bytes_per_rank, "kv_index_page_bytes_per_rank", minimum=0)
        _require_strict_int(self.mirrored_kv_reserve_pages, "mirrored_kv_reserve_pages", minimum=0)
        _require_strict_int(self.prefill_chunk, "prefill_chunk", minimum=64)
        _require_strict_int(self.reserve_bytes, "reserve_bytes", minimum=0)
        _require_strict_int(self.device_pool_vram_bytes, "device_pool_vram_bytes", minimum=0)
        _require_strict_int(self.device_pool_va_bytes, "device_pool_va_bytes", minimum=0)
        _require_strict_int(self.min_kv_tokens, "min_kv_tokens", minimum=0)
        _require_strict_int(self.va_cap_bytes, "va_cap_bytes", minimum=1)
        if self.max_kv_pages_va is not None:
            _require_strict_int(self.max_kv_pages_va, "max_kv_pages_va", minimum=1)

    @property
    def kv_page_bytes_per_rank(self) -> int:
        """Exact per-rank KV page size combining latent KV planes and all 8 index_source_layers."""
        return self.kv_latent_page_bytes_per_rank + self.kv_index_page_bytes_per_rank

    @property
    def effective_page_tokens(self) -> int:
        return self.base_page_tokens * self.dcp_degree

    @property
    def headroom_bytes(self) -> int:
        chunk_extra = max(0, self.prefill_chunk - HEADROOM_CHUNK_TOKENS) * HEADROOM_CHUNK_TOKEN_BYTES
        return HEADROOM_BYTES + chunk_extra

    @property
    def live_state_rows(self) -> int:
        # Null row 0 + max_concurrency * (1 live + draft_tokens verification rows).
        return 1 + self.max_concurrency * (1 + self.draft_tokens)

    @property
    def total_state_rows_va(self) -> int:
        return self.live_state_rows + self.snapshot_state_rows

    def fc2_bf16_scratch_bytes(self, geometry: ModelGeometry) -> int:
        """Worst-case BF16 FC2 scratch ``prefill_chunk * top_k * H * 2`` unless fused."""
        if self.fc2_scatter_add_fused:
            return 0
        return self.prefill_chunk * geometry.top_k * geometry.hidden_size * 2


@dataclass(frozen=True, slots=True)
class BudgetVerificationReport:
    """Exact integer-byte per-rank VRAM, 8-indexer KV, mirror reserve, and dynamic VA report."""

    world_size: int
    dcp_degree: int
    effective_expert_bpw: float
    expert_payload_bytes_per_rank: int
    s0_epilogue_bytes_per_rank: int
    rate_table_bytes_per_rank: int
    attachment_device_bytes_per_rank: int
    dense_and_draft_bytes_per_rank: int
    total_resident_weights_bytes_per_rank: int
    graph_and_scratch_bytes_per_rank: int
    fc2_bf16_scratch_bytes_per_rank: int
    live_state_bytes_per_rank: int
    headroom_bytes: int
    reserve_bytes: int
    fixed_vram_bytes_per_rank: int
    available_kv_vram_bytes_per_rank: int
    kv_page_bytes_per_rank: int
    kv_latent_page_bytes_per_rank: int
    kv_index_page_bytes_per_rank: int
    kv_pages: int
    mirrored_kv_reserve_pages: int
    net_dcp2_kv_pages: int
    effective_page_tokens: int
    gross_vram_kv_tokens: int
    pure_vram_kv_tokens: int
    device_pool_va_bytes: int
    state_rows_va_bytes: int
    kv_pages_va_bytes: int
    total_dynamic_va_bytes: int
    va_cap_bytes: int
    host_expert_bytes: int
    offloaded_experts: int
    host_engram_v2_ram_bytes: int

    @property
    def va_headroom_bytes(self) -> int:
        return self.va_cap_bytes - self.total_dynamic_va_bytes


def verify_vram_and_va_budget(
    manifest: ProceduralNpk2V3Manifest,
    budget: ServingBudgetSpec,
) -> BudgetVerificationReport:
    """Verify exact integer-byte physical VRAM residency, zero-host-expert policy,
    and 512 GiB dynamic VA cap.

    Enforces:
    1. Explicit TP / coupled-Hadamard lock (``H128`` on ``I_tp2 = 1152``).
    2. Fail-closed zero-host-expert invariant when ``budget.require_zero_host_experts`` is True.
    3. ``DEVICE_POOL + STATE_ROWS + KV_PAGES < 512 GiB`` (``CoreStorage.RESERVATION_BYTES // 2``).
    4. Exact worst-case BF16 FC2 scratch reservation (``480.0 MiB`` at chunk=8192, top_k=6, H=5120)
       unless ``fc2_scatter_add_fused=True``.
    5. Net pure-VRAM ``DCP=2`` KV capacity (counting all 8 ``index_source_layers`` and deducting
       ``mirrored_kv_reserve_pages``) >= ``budget.min_kv_tokens`` (default ``14.5M``).
    6. Host-only ``host-dual-trellis-engram-v2`` charges zero GPU VRAM and zero GPU VA.
    """
    if budget.require_zero_host_experts:
        if manifest.host_expert_bytes > 0 or manifest.offloaded_experts > 0:
            raise HostExpertOffloadError(
                f"zero-host-expert policy violated: manifest declares host_expert_bytes="
                f"{manifest.host_expert_bytes:,}, offloaded_experts={manifest.offloaded_experts}"
            )
        if budget.device_pool_vram_bytes > 0 or budget.device_pool_va_bytes > 0:
            raise HostExpertOffloadError(
                f"zero-host-expert policy forbids DEVICE_POOL offload reservations: "
                f"device_pool_vram_bytes={budget.device_pool_vram_bytes:,}, "
                f"device_pool_va_bytes={budget.device_pool_va_bytes:,}"
            )

    if len(manifest.geometry.index_source_layers) > 0 and budget.kv_index_page_bytes_per_rank == 0:
        raise SchemaValidationError(
            "kv_index_page_bytes_per_rank must be positive when index_source_layers is non-empty"
        )

    expert_bytes = manifest.expert_payload_bytes_per_rank(budget.world_size)
    s0_bytes = manifest.s0_epilogue_bytes_per_rank(budget.world_size)
    rate_meta_bytes = manifest.rate_table_metadata_bytes_per_rank()
    attach_device_bytes = manifest.attachment_device_bytes_per_rank(budget.world_size)

    total_weights = (
        expert_bytes
        + s0_bytes
        + rate_meta_bytes
        + attach_device_bytes
        + budget.dense_and_draft_bytes_per_rank
    )
    fc2_scratch = budget.fc2_bf16_scratch_bytes(manifest.geometry)
    live_state_bytes = budget.live_state_rows * budget.state_row_bytes
    headroom_bytes = budget.headroom_bytes
    fixed_vram = (
        total_weights
        + budget.graph_and_scratch_bytes_per_rank
        + fc2_scratch
        + live_state_bytes
        + budget.device_pool_vram_bytes
        + headroom_bytes
        + budget.reserve_bytes
    )

    if fixed_vram >= budget.gpu_free_bytes:
        raise VramBudgetError(
            f"per-rank fixed VRAM ({fixed_vram / (1 << 30):.3f} GiB) exhausts "
            f"gpu_free_bytes ({budget.gpu_free_bytes / (1 << 30):.3f} GiB)"
        )

    available_kv_bytes = budget.gpu_free_bytes - fixed_vram
    kv_pages = available_kv_bytes // budget.kv_page_bytes_per_rank
    if kv_pages < budget.mirrored_kv_reserve_pages:
        raise VramBudgetError(
            f"available KV pages ({kv_pages:,}) cannot cover mirrored_kv_reserve_pages "
            f"({budget.mirrored_kv_reserve_pages:,})"
        )
    net_dcp2_pages = kv_pages - budget.mirrored_kv_reserve_pages
    gross_vram_kv_tokens = kv_pages * budget.effective_page_tokens
    pure_vram_kv_tokens = net_dcp2_pages * budget.effective_page_tokens

    # Dynamic virtual address accounting:
    # CoreStorage places dynamic allocations starting at DEVICE_BASE + RESERVATION_BYTES // 2,
    # leaving strictly < 512 GiB for DEVICE_POOL + STATE_ROWS + KV_PAGES.
    max_kv_pages_va = (
        budget.max_kv_pages_va
        if budget.max_kv_pages_va is not None
        else max(kv_pages, budget.gpu_total_bytes // budget.kv_page_bytes_per_rank)
    )
    device_pool_va = _align_up(budget.device_pool_va_bytes)
    state_rows_va = _align_up(budget.total_state_rows_va * budget.state_row_bytes)
    kv_pages_va = _align_up(max_kv_pages_va * budget.kv_page_bytes_per_rank)
    total_dynamic_va = device_pool_va + state_rows_va + kv_pages_va

    if total_dynamic_va >= budget.va_cap_bytes:
        raise VaBudgetError(
            f"Dynamic VA cap exceeded: DEVICE_POOL ({device_pool_va / (1 << 30):.2f} GiB) + "
            f"STATE_ROWS ({state_rows_va / (1 << 30):.2f} GiB) + "
            f"KV_PAGES ({kv_pages_va / (1 << 30):.2f} GiB) = "
            f"{total_dynamic_va / (1 << 30):.2f} GiB >= {budget.va_cap_bytes / (1 << 30):.2f} GiB"
        )

    if pure_vram_kv_tokens < budget.min_kv_tokens:
        raise VramBudgetError(
            f"net pure-VRAM DCP={budget.dcp_degree} KV capacity ({pure_vram_kv_tokens:,} tokens "
            f"across {net_dcp2_pages:,} net pages after {budget.mirrored_kv_reserve_pages:,} "
            f"mirrored reserve pages at {budget.kv_page_bytes_per_rank:,} B/page) is below "
            f"required floor ({budget.min_kv_tokens:,} tokens)"
        )

    engram_ram = (
        0
        if manifest.host_dual_trellis_engram_v2 is None
        else manifest.host_dual_trellis_engram_v2.host_ram_bytes
    )

    return BudgetVerificationReport(
        world_size=budget.world_size,
        dcp_degree=budget.dcp_degree,
        effective_expert_bpw=manifest.effective_expert_bpw,
        expert_payload_bytes_per_rank=expert_bytes,
        s0_epilogue_bytes_per_rank=s0_bytes,
        rate_table_bytes_per_rank=rate_meta_bytes,
        attachment_device_bytes_per_rank=attach_device_bytes,
        dense_and_draft_bytes_per_rank=budget.dense_and_draft_bytes_per_rank,
        total_resident_weights_bytes_per_rank=total_weights,
        graph_and_scratch_bytes_per_rank=budget.graph_and_scratch_bytes_per_rank,
        fc2_bf16_scratch_bytes_per_rank=fc2_scratch,
        live_state_bytes_per_rank=live_state_bytes,
        headroom_bytes=headroom_bytes,
        reserve_bytes=budget.reserve_bytes,
        fixed_vram_bytes_per_rank=fixed_vram,
        available_kv_vram_bytes_per_rank=available_kv_bytes,
        kv_page_bytes_per_rank=budget.kv_page_bytes_per_rank,
        kv_latent_page_bytes_per_rank=budget.kv_latent_page_bytes_per_rank,
        kv_index_page_bytes_per_rank=budget.kv_index_page_bytes_per_rank,
        kv_pages=kv_pages,
        mirrored_kv_reserve_pages=budget.mirrored_kv_reserve_pages,
        net_dcp2_kv_pages=net_dcp2_pages,
        effective_page_tokens=budget.effective_page_tokens,
        gross_vram_kv_tokens=gross_vram_kv_tokens,
        pure_vram_kv_tokens=pure_vram_kv_tokens,
        device_pool_va_bytes=device_pool_va,
        state_rows_va_bytes=state_rows_va,
        kv_pages_va_bytes=kv_pages_va,
        total_dynamic_va_bytes=total_dynamic_va,
        va_cap_bytes=budget.va_cap_bytes,
        host_expert_bytes=manifest.host_expert_bytes,
        offloaded_experts=manifest.offloaded_experts,
        host_engram_v2_ram_bytes=engram_ram,
    )


def build_reference_dsv41_v3_manifest(
    *,
    variant: str = DEFAULT_VARIANT,
    include_s0_dense: bool = True,
    include_rank64_sidecar: bool = True,
    sidecar_fused_into: str = "PreAllReduceMoE",
    include_host_engram_v2: bool = False,
    ring_stride_k: int = 64,
    locked_tp_size: int | None = 2,
    uniform_rate: str | None = None,
) -> ProceduralNpk2V3Manifest:
    """Construct a reference 40x384 DeepSeek-V4.1-Flash manifest targeting 2.445 bpw.

    Locks ``TP=2`` (``H128`` on ``I_tp2 = 1152``) by default. When ``uniform_rate`` is
    None, allocates decoupled ``(r_gate, r_up, r_down)`` triples biasing higher bitrate
    toward ``up_proj`` and ``down_proj`` over ``gate_proj`` so the global average equals
    ``2.4450 bpw`` (112,665.5 / 46,080 matrices = 2.444998 bpw).
    """
    if variant not in VARIANT_SPECS:
        raise SchemaValidationError(f"unsupported variant: {variant!r}")
    spec = VARIANT_SPECS[variant]
    geometry = ModelGeometry(
        num_layers=40,
        num_routed_experts=384,
        hidden_size=5120,
        intermediate_size=2304,
        top_k=6,
        ring_stride_k=ring_stride_k,
        locked_tp_size=locked_tp_size,
    )

    layers: list[LayerRateTable] = []
    for layer_id in range(geometry.num_layers):
        if uniform_rate is not None:
            experts = tuple(
                ExpertMatrixRates(uniform_rate, uniform_rate, uniform_rate)
                for _ in range(geometry.num_routed_experts)
            )
        else:
            bump = 1 if layer_id < 11 else 0
            gate_rates = ["r25"] * (64 + bump) + ["r20"] * (320 - bump)
            up_rates = (
                ["r40"] * 8
                + ["r35"] * 52
                + ["r30"] * 114
                + ["r25"] * 166
                + ["r20"] * 44
            )
            down_rates = ["r30"] * 60 + ["r25"] * 259 + ["r20"] * 65
            experts = tuple(
                ExpertMatrixRates(gate_rates[i], up_rates[i], down_rates[i])
                for i in range(geometry.num_routed_experts)
            )
        layers.append(LayerRateTable(layer_id=layer_id, experts=experts))

    sidecar = None
    if include_rank64_sidecar:
        sidecar = Rank64SidecarAttachment(
            sharded_along_rank=(sidecar_fused_into == "PreAllReduceMoE"),
            fused_into=sidecar_fused_into,
        )

    return ProceduralNpk2V3Manifest(
        schema=SCHEMA_VERSION,
        codec=CODEC_NAME,
        variant=variant,
        bit_mode=spec.bit_mode,
        m_const=spec.m_const,
        c_const=spec.c_const,
        survivor_states=SURVIVOR_STATES,
        scale_storage=PRIMARY_SCALE_STORAGE,
        s0_dtype="fp16",
        qmma_sfb=127,
        geometry=geometry,
        layer_rates=tuple(layers),
        gain_by_rate={
            "r20": 15.0317,
            "r25": 16.1652,
            "r30": 17.0393,
            "r35": 18.0824,
            "r40": 18.326,
        },
        verify_schedule=VerifyScheduleContract(),
        s0_dense=DenseScaleAttachment(total_bytes=4_194_304) if include_s0_dense else None,
        rank64_sidecar=sidecar,
        host_dual_trellis_engram_v2=(
            HostDualTrellisEngramV2Attachment(
                host_ram_bytes=24 << 30,
                target_layers=(1, 14),
            )
            if include_host_engram_v2
            else None
        ),
    )
