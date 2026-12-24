"""Sidecar loader, verifier, and Dynamo-safe runtime adapter for TrellisMX v2 (procedural NPK 2.0).

Implements the ``trellismx.v2.procedural-npk2.v3`` rank-local sidecar contract:

* 5-rate UTCVQ2-E4M3 menu (``r20``, ``r25``, ``r30``, ``r35``, ``r40``) with
  constant survivor state count ``U = 4096`` and 16-byte-aligned circular
  tail-biting tile bytes (``64, 80, 96, 112, 128`` bytes per 256-weight tile).
* Decoupled 3-matrix per-expert rate allocation ``(r_gate, r_up, r_down)``
  stored in independent projection banks with 16-byte-aligned uint32 stream
  offsets.
* Constant QMMA weight block scale ``sfb = 127`` paired with per-expert,
  per-row FP16/FP32 epilogue scales ``s0`` (``s0_gate``, ``s0_up``, ``s0_down``),
  kept strictly distinct from shared ``gate_up_suh`` and ``down_svh`` Hadamard
  boundary vectors.
* Optional per-row FP16 ``s0_dense`` dense-carrier scale table (``< 5 MiB``
  total) and optional Rank-64 BF16 per-layer MoE residual sidecar ``U_l (V_l^T x)``.
* Lane-ring stride alignment: ``K64`` default for TP1/2/4 compatibility
  (including ``I_tp4 = 576 = 9 * 64``), and ``K128`` strictly guarded to
  ``H % 128 == 0`` and ``I_local % 128 == 0``.
* AOT / TorchDynamo / TorchInductor invariants:
  - Fail-closed ``storage_offset == 0`` and contiguity validation on every
    rank-local tensor entering a compiled graph.
  - Static booleans precomputed in ``Npk2LayerAdapter.__init__`` (no
    ``inspect.signature``, ``callable()``, or dynamic integer stream-handle
    branching inside ``forward``).
  - Zero-copy ``.view(torch.uint8)`` conversion for ``torch.float8_e8m0fnu``
    activation scales crossing the mutable custom op.
  - Hardware cache keys built exclusively from
    ``(major, minor, multi_processor_count, active_sm_cap)`` for heterogeneous
    identical-silicon parity (for example, Max-Q vs Workstation SM120 cards).
  - Pure-VRAM zero-host-experts byte-budget verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Callable, Mapping

import torch
import torch.nn as nn

from .fi_npk2_custom_op import (
    BIT_MODE_DIRECT,
    BIT_MODE_MONOKOR,
    NPK2_SFB_UNIT_EXPONENT,
    Npk2PreparedRuntime,
    register_npk2_runtime,
    trellismx_v2_moe_forward,
    unregister_npk2_runtime,
    view_e8m0_as_u8,
)

__all__ = [
    "DEVICE_SILICON_SM120_WORKSTATION",
    "LANE_RING_K64",
    "LANE_RING_K128",
    "LANE_RING_STRIDES",
    "NPK2_ACTIVATION",
    "NPK2_ALPHABET",
    "NPK2_BIT_MODES",
    "NPK2_BOUNDARY",
    "NPK2_C_CONST",
    "NPK2_CODEC_LABEL",
    "NPK2_CODEC_V3_ID",
    "NPK2_M_CONST_BY_MODE",
    "NPK2_PROJECTIONS",
    "NPK2_RATES",
    "NPK2_RATE_BPW",
    "NPK2_RATE_CODE",
    "NPK2_RATE_K_STEP",
    "NPK2_RATE_TILE_BYTES",
    "NPK2_RATE_TILE_U32",
    "NPK2_RATE_WINDOW_L",
    "NPK2_S0_DENSE_MAX_BYTES",
    "NPK2_SCALE_MODE",
    "NPK2_SCHEMA_V3",
    "NPK2_SWIGLU_LIMIT",
    "NPK2_TILE_WEIGHTS",
    "NPK2_VARIANT_PRIMARY",
    "PAL_HB16",
    "DeviceSiliconKey",
    "Npk2LayerAdapter",
    "Npk2PackedStreams",
    "Npk2RankSidecar",
    "Npk2SidecarMetadata",
    "VramBudgetExceededError",
    "VramBudgetReport",
    "VramBudgetSpec",
    "check_zero_host_experts_vram_budget",
    "decoupled_assignment_sha256",
    "load_npk2_rank_sidecar",
    "materialize_rank_slice",
    "pack_decoupled_3matrix_streams",
    "require_zero_offset_contiguous",
    "silicon_cache_key",
    "silicon_cache_key_from_props",
    "validate_lane_ring_stride",
]

# --------------------------------------------------------------------------- #
# Frozen TrellisMX v2 (procedural NPK 2.0) contract constants
# --------------------------------------------------------------------------- #

NPK2_SCHEMA_V3 = "trellismx.v2.procedural-npk2.v3"
NPK2_CODEC_LABEL = "procedural-npk2"
NPK2_CODEC_V3_ID = "procedural_utcvq2"
NPK2_VARIANT_PRIMARY = "utcvq2-direct-u4096"
NPK2_ALPHABET = "e4m3"
NPK2_SCALE_MODE = "sfb127-per-row-s0"
NPK2_BOUNDARY = "coupled-h512-h128-suh-svh-v3"
NPK2_ACTIVATION = "silu-cap10"
NPK2_SWIGLU_LIMIT = 10.0
NPK2_TILE_WEIGHTS = 256
NPK2_S0_DENSE_MAX_BYTES = 5 * 1024 * 1024  # < 5 MiB total per contract

NPK2_PROJECTIONS: tuple[str, str, str] = ("gate", "up", "down")
NPK2_RATES: tuple[str, ...] = ("r20", "r25", "r30", "r35", "r40")
NPK2_RATE_CODE: dict[str, int] = {
    "r20": 0,
    "r25": 1,
    "r30": 2,
    "r35": 3,
    "r40": 4,
}
NPK2_RATE_K_STEP: dict[str, int] = {
    "r20": 4,
    "r25": 5,
    "r30": 6,
    "r35": 7,
    "r40": 8,
}
NPK2_RATE_WINDOW_L: dict[str, int] = {
    rate: 12 + k_step for rate, k_step in NPK2_RATE_K_STEP.items()
}
NPK2_RATE_TILE_BYTES: dict[str, int] = {
    "r20": 64,
    "r25": 80,
    "r30": 96,
    "r35": 112,
    "r40": 128,
}
NPK2_RATE_TILE_U32: dict[str, int] = {
    rate: nbytes // 4 for rate, nbytes in NPK2_RATE_TILE_BYTES.items()
}
NPK2_RATE_BPW: dict[str, float] = {
    "r20": 2.0,
    "r25": 2.5,
    "r30": 3.0,
    "r35": 3.5,
    "r40": 4.0,
}

NPK2_BIT_MODES: tuple[str, str] = ("direct", "monokor")
NPK2_M_CONST_BY_MODE: dict[str, int] = {
    "direct": 0x61C86A4D,
    "monokor": 0x61C86A4D,
}
NPK2_BIT_MODE_ID: dict[str, int] = {
    "direct": BIT_MODE_DIRECT,
    "monokor": BIT_MODE_MONOKOR,
}
NPK2_C_CONST = 0x85EBCA6B
PAL_HB16: tuple[int, ...] = (
    0x00,
    0x04,
    0x04,
    0x08,
    0x0C,
    0x0C,
    0x10,
    0x10,
    0x14,
    0x14,
    0x18,
    0x18,
    0x18,
    0x1C,
    0x1C,
    0x20,
)

LANE_RING_K64 = 64
LANE_RING_K128 = 128
LANE_RING_STRIDES: tuple[int, int] = (LANE_RING_K64, LANE_RING_K128)


# --------------------------------------------------------------------------- #
# Heterogeneous identical-silicon hardware cache keys
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DeviceSiliconKey:
    """Silicon-only cache key: ``(major, minor, multi_processor_count, active_sm_cap)``.

    Excludes GPU marketing names so identical silicon across product SKUs
    (such as Max-Q Workstation Edition and Workstation Edition GB202 cards)
    shares AOT compiled graphs and kernel cache entries cleanly.
    """

    major: int
    minor: int
    multi_processor_count: int
    active_sm_cap: int | None = None

    def as_tuple(self) -> tuple[int, int, int, int | None]:
        return (
            int(self.major),
            int(self.minor),
            int(self.multi_processor_count),
            None if self.active_sm_cap is None else int(self.active_sm_cap),
        )

    def effective_sm_count(self) -> int:
        if self.active_sm_cap is None:
            return int(self.multi_processor_count)
        return min(int(self.multi_processor_count), int(self.active_sm_cap))

    def digest(self) -> str:
        payload = json.dumps(
            {
                "major": int(self.major),
                "minor": int(self.minor),
                "multi_processor_count": int(self.multi_processor_count),
                "active_sm_cap": self.active_sm_cap,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()


DEVICE_SILICON_SM120_WORKSTATION = DeviceSiliconKey(
    major=12, minor=0, multi_processor_count=188
)


def silicon_cache_key_from_props(
    major: int,
    minor: int,
    multi_processor_count: int,
    *,
    active_sm_cap: int | None = None,
) -> DeviceSiliconKey:
    """Build a ``DeviceSiliconKey`` directly from compute capability and SM count."""
    maj = int(major)
    min_ = int(minor)
    sms = int(multi_processor_count)
    if maj < 0 or min_ < 0 or sms <= 0:
        raise ValueError(
            f"invalid silicon properties: major={maj}, minor={min_}, sms={sms}"
        )
    cap: int | None = None
    if active_sm_cap is not None:
        cap_int = int(active_sm_cap)
        if cap_int <= 0:
            raise ValueError(f"active_sm_cap must be positive; got {cap_int}")
        if cap_int < sms:
            cap = cap_int
    return DeviceSiliconKey(
        major=maj,
        minor=min_,
        multi_processor_count=sms,
        active_sm_cap=cap,
    )


def silicon_cache_key(
    device: torch.device | int | str | None = None,
    *,
    active_sm_cap: int | None = None,
) -> DeviceSiliconKey:
    """Return the silicon cache key for ``device`` without inspecting product name strings."""
    if device is None:
        if not torch.cuda.is_available():
            return DeviceSiliconKey(major=0, minor=0, multi_processor_count=1)
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int) and not isinstance(device, bool):
        dev = torch.device("cuda", device)
    else:
        dev = torch.device(device)
    if dev.type != "cuda":
        return DeviceSiliconKey(major=0, minor=0, multi_processor_count=1)
    props = torch.cuda.get_device_properties(dev)
    return silicon_cache_key_from_props(
        props.major,
        props.minor,
        props.multi_processor_count,
        active_sm_cap=active_sm_cap,
    )


# --------------------------------------------------------------------------- #
# Zero-offset rank slice enforcement & lane-ring alignment
# --------------------------------------------------------------------------- #


def require_zero_offset_contiguous(
    tensor: torch.Tensor,
    name: str,
    *,
    align_bytes: int = 16,
) -> torch.Tensor:
    """Fail closed unless ``tensor`` is contiguous with ``storage_offset == 0``.

    Non-zero per-rank storage offsets (from raw ``full[r0:r1]`` slicing) compile
    on rank 0 and fail with binding mismatches on ranks 1..N. Enforcing zero
    offset at sidecar load and adapter construction catches the defect early.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}")
    if tensor.storage_offset() != 0:
        raise ValueError(
            f"{name} has non-zero storage_offset={tensor.storage_offset()}; "
            "rank-sliced tensors entering compiled graphs must be materialized "
            "as zero-offset contiguous copies via materialize_rank_slice()"
        )
    if not tensor.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous; got shape={tuple(tensor.shape)}, "
            f"stride={tuple(tensor.stride())}"
        )
    if (
        align_bytes > 0
        and tensor.numel() > 0
        and tensor.device.type == "cuda"
        and (tensor.data_ptr() % align_bytes != 0)
    ):
        raise ValueError(
            f"{name} must be {align_bytes}-byte aligned on CUDA; "
            f"data_ptr % {align_bytes} == {tensor.data_ptr() % align_bytes}"
        )
    return tensor


def materialize_rank_slice(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize a rank-local tensor slice as a zero-offset contiguous tensor."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"expected torch.Tensor; got {type(tensor).__name__}")
    detached = tensor.detach()
    if detached.storage_offset() == 0 and detached.is_contiguous():
        return detached
    return detached.contiguous().clone()


def validate_lane_ring_stride(
    ring_stride: int,
    *,
    hidden_size: int,
    intermediate_size: int,
    tp_size: int = 1,
) -> int:
    """Validate ``K64`` vs ``K128`` lane-ring stride against rank-local geometry.

    ``K64`` is the universal default supporting TP1/2/4 (including ``I_tp4 = 576``).
    ``K128`` is strictly guarded to ``hidden_size % 128 == 0`` and
    ``intermediate_size % 128 == 0`` so TP4 slices with ``I_tp4 % 128 != 0``
    fail closed before compilation or launch.
    """
    if isinstance(ring_stride, bool) or not isinstance(ring_stride, int):
        raise TypeError(f"lane_ring_stride must be an int; got {ring_stride!r}")
    if ring_stride not in LANE_RING_STRIDES:
        raise ValueError(
            f"lane_ring_stride must be one of {LANE_RING_STRIDES}; got {ring_stride}"
        )
    h = int(hidden_size)
    i_local = int(intermediate_size)
    tp = int(tp_size)
    if h <= 0 or i_local <= 0 or tp <= 0:
        raise ValueError(
            f"geometry must be positive; got hidden={h}, intermediate={i_local}, tp={tp}"
        )
    if h % 512 != 0:
        raise ValueError(
            f"TrellisMX v2 requires hidden_size divisible by 512 (H512 boundary); got {h}"
        )
    if i_local % LANE_RING_K64 != 0:
        raise ValueError(
            f"TrellisMX v2 requires local intermediate_size divisible by 64; got {i_local}"
        )
    if ring_stride == LANE_RING_K128:
        if h % LANE_RING_K128 != 0 or i_local % LANE_RING_K128 != 0:
            raise ValueError(
                "K128 lane-ring specialization requires both hidden_size and "
                f"local intermediate_size divisible by 128; got hidden={h}, "
                f"intermediate={i_local} (tp_size={tp}). Use K64 for TP4."
            )
    return ring_stride


# --------------------------------------------------------------------------- #
# Zero-host-experts VRAM budget validation
# --------------------------------------------------------------------------- #


class VramBudgetExceededError(ValueError):
    """Raised when a configuration exceeds pure-VRAM budget and would trigger host experts."""


@dataclass(frozen=True)
class VramBudgetSpec:
    """Hardware and model memory parameters for pure-VRAM zero-host-experts validation.

    Defaults match DeepSeek-V4.1-Flash-1214 on 2x RTX PRO 6000 Blackwell
    (``97,288 MiB/GPU`` usable VRAM, ``TP=2``, ``DCP=2``, ``prefill_chunk=8192``).
    """

    num_layers: int = 40
    num_experts: int = 384
    hidden_size: int = 5120
    global_intermediate_size: int = 2304
    tp_size: int = 2
    gpu_vram_bytes: int = 97_288 * 1024 * 1024
    s0_dtype_bytes: int = 2  # FP16 per-row s0
    residual_rank: int = 64
    residual_sharded_across_tp: bool = True
    s0_dense_bytes: int = 5 * 1024 * 1024
    dense_mxfp8_carriers_bytes_per_gpu: int = 1_100 * 1024 * 1024
    mtp_draft_bytes_per_gpu: int = 15 * 1024 * 1024
    prefill_chunk_tokens: int = 8192
    runtime_scratch_bytes_per_gpu: int = 768 * 1024 * 1024
    kv_source_layers: int = 4
    kv_bytes_per_token_per_source_layer: int = 576  # 512 latent + 64 rope FP8
    dcp_size: int = 2
    min_dcp_kv_tokens_total: int = 14_500_000


@dataclass(frozen=True)
class VramBudgetReport:
    """Exact per-GPU byte ledger and resulting pure-VRAM KV token capacity."""

    effective_bpw: float
    routed_expert_bytes_per_gpu: int
    s0_bytes_per_gpu: int
    boundary_vectors_bytes_per_gpu: int
    sidecar_bytes_per_gpu: int
    s0_dense_bytes_per_gpu: int
    dense_carriers_bytes_per_gpu: int
    mtp_bytes_per_gpu: int
    runtime_scratch_bytes_per_gpu: int
    total_non_kv_bytes_per_gpu: int
    remaining_kv_bytes_per_gpu: int
    kv_tokens_per_gpu: int
    kv_tokens_total_dcp: int
    host_experts_triggered: bool
    fits_pure_vram: bool


def check_zero_host_experts_vram_budget(
    *,
    effective_bpw: float,
    spec: VramBudgetSpec = VramBudgetSpec(),
    strict: bool = True,
) -> VramBudgetReport:
    """Compute exact per-GPU VRAM ledger and enforce zero host experts.

    Raises :class:`VramBudgetExceededError` when ``strict=True`` and either
    non-KV residency exceeds ``spec.gpu_vram_bytes`` or pure-VRAM DCP KV
    capacity drops below ``spec.min_dcp_kv_tokens_total``.
    """
    bpw = float(effective_bpw)
    if not math.isfinite(bpw) or bpw <= 0.0:
        raise ValueError(f"effective_bpw must be positive and finite; got {effective_bpw!r}")
    if spec.global_intermediate_size % spec.tp_size != 0:
        raise ValueError(
            f"global_intermediate_size={spec.global_intermediate_size} "
            f"not divisible by tp_size={spec.tp_size}"
        )
    local_i = spec.global_intermediate_size // spec.tp_size
    weights_per_gpu = (
        spec.num_layers * spec.num_experts * 3 * spec.hidden_size * local_i
    )
    routed_expert_bytes = int(math.ceil(weights_per_gpu * bpw / 8.0))

    # Per-expert per-row s0: gate (I_local) + up (I_local) + down (H).
    s0_rows_per_expert = 2 * local_i + spec.hidden_size
    s0_bytes = (
        spec.num_layers * spec.num_experts * s0_rows_per_expert * spec.s0_dtype_bytes
    )

    # Shared gate_up_suh + down_svh per layer (FP16).
    boundary_bytes = spec.num_layers * 2 * spec.hidden_size * 2

    # Rank-R BF16 residual sidecar: U_l [H, R_local] + V_l [H, R_local].
    if spec.residual_rank > 0:
        rank_local = (
            spec.residual_rank // spec.tp_size
            if spec.residual_sharded_across_tp
            else spec.residual_rank
        )
        sidecar_bytes = spec.num_layers * 2 * spec.hidden_size * rank_local * 2
    else:
        sidecar_bytes = 0

    total_non_kv = (
        routed_expert_bytes
        + s0_bytes
        + boundary_bytes
        + sidecar_bytes
        + spec.s0_dense_bytes
        + spec.dense_mxfp8_carriers_bytes_per_gpu
        + spec.mtp_draft_bytes_per_gpu
        + spec.runtime_scratch_bytes_per_gpu
    )
    remaining_kv = spec.gpu_vram_bytes - total_non_kv
    kv_bytes_per_token = spec.kv_source_layers * spec.kv_bytes_per_token_per_source_layer
    if remaining_kv <= 0:
        kv_tokens_per_gpu = 0
        kv_tokens_total = 0
        host_triggered = True
    else:
        kv_tokens_per_gpu = remaining_kv // kv_bytes_per_token
        kv_tokens_total = kv_tokens_per_gpu * spec.dcp_size
        host_triggered = kv_tokens_total < spec.min_dcp_kv_tokens_total

    fits = not host_triggered
    report = VramBudgetReport(
        effective_bpw=bpw,
        routed_expert_bytes_per_gpu=routed_expert_bytes,
        s0_bytes_per_gpu=s0_bytes,
        boundary_vectors_bytes_per_gpu=boundary_bytes,
        sidecar_bytes_per_gpu=sidecar_bytes,
        s0_dense_bytes_per_gpu=spec.s0_dense_bytes,
        dense_carriers_bytes_per_gpu=spec.dense_mxfp8_carriers_bytes_per_gpu,
        mtp_bytes_per_gpu=spec.mtp_draft_bytes_per_gpu,
        runtime_scratch_bytes_per_gpu=spec.runtime_scratch_bytes_per_gpu,
        total_non_kv_bytes_per_gpu=total_non_kv,
        remaining_kv_bytes_per_gpu=remaining_kv,
        kv_tokens_per_gpu=kv_tokens_per_gpu,
        kv_tokens_total_dcp=kv_tokens_total,
        host_experts_triggered=host_triggered,
        fits_pure_vram=fits,
    )
    if strict and not fits:
        raise VramBudgetExceededError(
            f"pure-VRAM zero-host-experts budget violated at effective_bpw={bpw:.4f}: "
            f"non_kv={total_non_kv / (1024**3):.2f} GiB/GPU, "
            f"remaining_kv={remaining_kv / (1024**3):.2f} GiB/GPU, "
            f"dcp_kv_tokens={kv_tokens_total:,} < required {spec.min_dcp_kv_tokens_total:,}"
        )
    return report


# --------------------------------------------------------------------------- #
# v3 Sidecar Metadata, Decoupled 3-Matrix Stream Packing, & Loader
# --------------------------------------------------------------------------- #


def _parse_int_meta(metadata: Mapping[str, object], key: str) -> int:
    if key not in metadata:
        raise ValueError(f"TrellisMX v2 metadata missing required field {key!r}")
    raw = metadata[key]
    if isinstance(raw, bool):
        raise ValueError(f"TrellisMX v2 metadata {key!r} must be an integer")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        try:
            return int(text, 0)
        except ValueError as exc:
            raise ValueError(
                f"TrellisMX v2 metadata {key!r} must be an integer; got {raw!r}"
            ) from exc
    raise ValueError(f"TrellisMX v2 metadata {key!r} must be an integer; got {raw!r}")


def _parse_float_meta(metadata: Mapping[str, object], key: str) -> float:
    if key not in metadata:
        raise ValueError(f"TrellisMX v2 metadata missing required field {key!r}")
    raw = metadata[key]
    if isinstance(raw, bool):
        raise ValueError(f"TrellisMX v2 metadata {key!r} must be a float")
    try:
        val = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"TrellisMX v2 metadata {key!r} must be a float; got {raw!r}"
        ) from exc
    if not math.isfinite(val):
        raise ValueError(f"TrellisMX v2 metadata {key!r} must be finite; got {raw!r}")
    return val


def _parse_gains(metadata: Mapping[str, object]) -> tuple[float, float, float, float, float]:
    raw = metadata.get("gain")
    if raw is None:
        raise ValueError("TrellisMX v2 metadata missing required field 'gain'")
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        raise ValueError(f"TrellisMX v2 metadata 'gain' must be 5 floats; got {raw!r}")
    if len(parts) != len(NPK2_RATES):
        raise ValueError(
            f"TrellisMX v2 metadata 'gain' must provide {len(NPK2_RATES)} entries "
            f"(for {NPK2_RATES}); got {len(parts)}"
        )
    vals = []
    for item in parts:
        if isinstance(item, bool):
            raise ValueError("TrellisMX v2 metadata 'gain' entries must be floats")
        val = float(item)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"TrellisMX v2 gain must be finite and > 0; got {item!r}")
        vals.append(val)
    return (vals[0], vals[1], vals[2], vals[3], vals[4])


@dataclass(frozen=True)
class Npk2SidecarMetadata:
    """Validated metadata for one rank-local ``trellismx.v2.procedural-npk2.v3`` layer."""

    schema: str
    law: str
    variant: str
    bit_mode: str
    m_const: int
    c_const: int
    gains: tuple[float, float, float, float, float]
    alphabet: str
    scale_mode: str
    boundary: str
    activation: str
    swiglu_limit: float
    rate_set: tuple[str, ...]
    lane_ring_stride: int
    layer: int
    rank: int
    tp_size: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    global_intermediate_size: int
    top_k: int
    residual_rank: int
    decoupled_3matrix: bool = True

    @property
    def bit_mode_id(self) -> int:
        return NPK2_BIT_MODE_ID[self.bit_mode]

    @classmethod
    def from_metadata(
        cls,
        metadata: Mapping[str, object],
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        tp_size: int,
        rank: int,
        layer: int,
    ) -> "Npk2SidecarMetadata":
        if not isinstance(metadata, Mapping):
            raise TypeError("TrellisMX v2 metadata must be a mapping")

        schema = str(metadata.get("schema", "")).strip()
        if schema != NPK2_SCHEMA_V3:
            raise ValueError(
                f"expected schema {NPK2_SCHEMA_V3!r}; got {schema!r}"
            )
        law = str(metadata.get("law", "")).strip()
        if law != NPK2_CODEC_LABEL:
            raise ValueError(
                f"expected law {NPK2_CODEC_LABEL!r}; got {law!r}"
            )
        variant = str(metadata.get("variant", NPK2_VARIANT_PRIMARY)).strip()
        bit_mode = str(metadata.get("bit_mode", "")).strip()
        if bit_mode not in NPK2_BIT_MODES:
            raise ValueError(
                f"TrellisMX v2 bit_mode must be one of {NPK2_BIT_MODES}; got {bit_mode!r}"
            )
        m_const = _parse_int_meta(metadata, "m_const")
        expected_m = NPK2_M_CONST_BY_MODE[bit_mode]
        if m_const != expected_m:
            raise ValueError(
                f"TrellisMX v2 m_const mismatch for bit_mode={bit_mode!r}: "
                f"expected {expected_m:#010x}, got {m_const:#010x}"
            )
        c_const = _parse_int_meta(metadata, "c_const")
        if c_const != NPK2_C_CONST:
            raise ValueError(
                f"TrellisMX v2 c_const must be {NPK2_C_CONST:#010x}; got {c_const:#010x}"
            )
        gains = _parse_gains(metadata)

        alphabet = str(metadata.get("alphabet", "")).strip()
        if alphabet != NPK2_ALPHABET:
            raise ValueError(f"expected alphabet {NPK2_ALPHABET!r}; got {alphabet!r}")
        scale_mode = str(metadata.get("scale", "")).strip()
        if scale_mode != NPK2_SCALE_MODE:
            raise ValueError(f"expected scale {NPK2_SCALE_MODE!r}; got {scale_mode!r}")
        boundary = str(metadata.get("boundary", NPK2_BOUNDARY)).strip()
        if boundary != NPK2_BOUNDARY:
            raise ValueError(f"expected boundary {NPK2_BOUNDARY!r}; got {boundary!r}")
        activation = str(metadata.get("activation", NPK2_ACTIVATION)).strip()
        if activation != NPK2_ACTIVATION:
            raise ValueError(
                f"expected activation {NPK2_ACTIVATION!r}; got {activation!r}"
            )
        swiglu_limit = _parse_float_meta(metadata, "swiglu_limit")
        if swiglu_limit != NPK2_SWIGLU_LIMIT:
            raise ValueError(
                f"TrellisMX v2 requires swiglu_limit == {NPK2_SWIGLU_LIMIT}; got {swiglu_limit}"
            )

        raw_rates = metadata.get("rate_set", ",".join(NPK2_RATES))
        if isinstance(raw_rates, str):
            rate_list = [r.strip() for r in raw_rates.split(",") if r.strip()]
        elif isinstance(raw_rates, (list, tuple)):
            rate_list = [str(r).strip() for r in raw_rates]
        else:
            raise ValueError(f"invalid rate_set {raw_rates!r}")
        if not rate_list or len(set(rate_list)) != len(rate_list):
            raise ValueError(f"rate_set must be non-empty and unique; got {raw_rates!r}")
        for r_name in rate_list:
            if r_name not in NPK2_RATE_CODE:
                raise ValueError(
                    f"rate {r_name!r} is not in {NPK2_RATES}"
                )
        rate_set = tuple(sorted(rate_list, key=NPK2_RATE_CODE.__getitem__))

        # Enforce TP experts (never EP sharding).
        experts_start = int(metadata.get("experts_start", 0))
        if experts_start != 0:
            raise ValueError(
                f"TrellisMX v2 requires tensor-parallel experts (experts_start == 0); "
                f"got experts_start={experts_start}"
            )
        if int(rank) < 0 or int(rank) >= int(tp_size):
            raise ValueError(f"rank={rank} out of bounds for tp_size={tp_size}")

        for key, expected in (
            ("layer", int(layer)),
            ("rank", int(rank)),
            ("tp_size", int(tp_size)),
            ("num_experts", int(num_experts)),
            ("hidden_size", int(hidden_size)),
            ("intermediate_size", int(intermediate_size)),
            ("top_k", int(top_k)),
        ):
            if key in metadata:
                actual = _parse_int_meta(metadata, key)
                if actual != expected:
                    raise ValueError(
                        f"metadata {key}={actual} disagrees with declared {expected}"
                    )

        global_intermediate = int(tp_size) * int(intermediate_size)
        if "global_intermediate" in metadata:
            rec_global = _parse_int_meta(metadata, "global_intermediate")
            if rec_global != global_intermediate:
                raise ValueError(
                    f"metadata global_intermediate={rec_global} != "
                    f"tp_size*intermediate_size={global_intermediate}"
                )

        lane_ring_stride = validate_lane_ring_stride(
            _parse_int_meta(metadata, "lane_ring_stride")
            if "lane_ring_stride" in metadata
            else LANE_RING_K64,
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            tp_size=int(tp_size),
        )
        residual_rank = (
            _parse_int_meta(metadata, "residual_rank")
            if "residual_rank" in metadata
            else 0
        )
        if residual_rank < 0:
            raise ValueError(f"residual_rank must be non-negative; got {residual_rank}")

        return cls(
            schema=schema,
            law=law,
            variant=variant,
            bit_mode=bit_mode,
            m_const=m_const,
            c_const=c_const,
            gains=gains,
            alphabet=alphabet,
            scale_mode=scale_mode,
            boundary=boundary,
            activation=activation,
            swiglu_limit=swiglu_limit,
            rate_set=rate_set,
            lane_ring_stride=lane_ring_stride,
            layer=int(layer),
            rank=int(rank),
            tp_size=int(tp_size),
            num_experts=int(num_experts),
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            global_intermediate_size=global_intermediate,
            top_k=int(top_k),
            residual_rank=residual_rank,
            decoupled_3matrix=True,
        )


def decoupled_assignment_sha256(
    expert_rates_u8: torch.Tensor,
    expert_bases_i64: torch.Tensor,
) -> str:
    """Canonical SHA-256 digest of a decoupled 3-matrix ``(gate, up, down)`` assignment."""
    if expert_rates_u8.ndim != 2 or expert_rates_u8.shape[1] != 3:
        raise ValueError(
            f"expert_rates_u8 must be [E, 3]; got {tuple(expert_rates_u8.shape)}"
        )
    experts = int(expert_rates_u8.shape[0])
    if expert_bases_i64.shape != (experts, 3):
        raise ValueError(
            f"expert_bases_i64 must be {(experts, 3)}; got {tuple(expert_bases_i64.shape)}"
        )
    rates_cpu = expert_rates_u8.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    bases_cpu = expert_bases_i64.detach().to(device="cpu", dtype=torch.int64).contiguous()
    hasher = hashlib.sha256()
    hasher.update(f"npk2-decoupled-3matrix-v3:{experts}:".encode())
    hasher.update(memoryview(rates_cpu.numpy().astype("<u1", copy=False)))
    hasher.update(memoryview(bases_cpu.numpy().astype("<i8", copy=False)))
    return hasher.hexdigest()


@dataclass(frozen=True)
class Npk2PackedStreams:
    """Flat contiguous zero-offset streams for decoupled ``(gate, up, down)`` banks."""

    gate_stream: torch.Tensor  # int32 [total_gate_u32]
    up_stream: torch.Tensor  # int32 [total_up_u32]
    down_stream: torch.Tensor  # int32 [total_down_u32]
    expert_rates_u8: torch.Tensor  # uint8 [E, 3]
    expert_bases_i64: torch.Tensor  # int64 [E, 3] (16B-aligned uint32 word offsets)
    assignment_sha256: str
    effective_bpw: float


def _bank_as_i32_flat(bank: torch.Tensor, name: str) -> torch.Tensor:
    require_zero_offset_contiguous(bank, name)
    if bank.dtype == torch.int32:
        return bank.reshape(-1)
    if bank.dtype == torch.uint32:
        return bank.view(torch.int32).reshape(-1)
    if bank.dtype == torch.int16:
        if (bank.numel() * 2) % 4 != 0:
            raise ValueError(f"{name} byte length must be divisible by 4")
        return bank.view(torch.int32).reshape(-1)
    raise ValueError(
        f"{name} must be int32, uint32, or int16 packed words; got {bank.dtype}"
    )


def pack_decoupled_3matrix_streams(
    *,
    gate_banks: Mapping[str, torch.Tensor],
    up_banks: Mapping[str, torch.Tensor],
    down_banks: Mapping[str, torch.Tensor],
    expert_rates_u8: torch.Tensor,
    expert_slots_u16: torch.Tensor,
    rate_set: tuple[str, ...],
    hidden_size: int,
    intermediate_size: int,
) -> Npk2PackedStreams:
    """Pack independent ``(gate, up, down)`` 5-rate banks into flat zero-offset streams.

    Every tile holds 256 weights and occupies ``tile_u32 in {16, 20, 24, 28, 32}``
    uint32 words (all multiples of 4 uint32 words = 16 bytes), guaranteeing
    16-byte alignment for every expert base offset without inter-rate padding.
    """
    require_zero_offset_contiguous(expert_rates_u8, "expert_rates_u8")
    require_zero_offset_contiguous(expert_slots_u16, "expert_slots_u16")
    if expert_rates_u8.dtype != torch.uint8 or expert_rates_u8.ndim != 2 or expert_rates_u8.shape[1] != 3:
        raise ValueError(
            f"expert_rates_u8 must be uint8 [E, 3]; got {expert_rates_u8.dtype} {tuple(expert_rates_u8.shape)}"
        )
    experts = int(expert_rates_u8.shape[0])
    if (
        expert_slots_u16.dtype not in (torch.uint16, torch.int16, torch.int32)
        or tuple(expert_slots_u16.shape) != (experts, 3)
    ):
        raise ValueError(
            f"expert_slots_u16 must be uint16/int16/int32 {(experts, 3)}; "
            f"got {expert_slots_u16.dtype} {tuple(expert_slots_u16.shape)}"
        )

    tiles_per_matrix = (int(hidden_size) * int(intermediate_size)) // NPK2_TILE_WEIGHTS
    if (int(hidden_size) * int(intermediate_size)) % NPK2_TILE_WEIGHTS != 0:
        raise ValueError(
            f"hidden_size * intermediate_size must be divisible by {NPK2_TILE_WEIGHTS}"
        )

    rates_cpu = expert_rates_u8.detach().cpu().to(torch.int64)
    slots_cpu = expert_slots_u16.detach().cpu().to(torch.int64)
    allowed_codes = {NPK2_RATE_CODE[r] for r in rate_set}

    proj_banks = (gate_banks, up_banks, down_banks)
    streams: list[torch.Tensor] = []
    bases_i64 = torch.empty((experts, 3), dtype=torch.int64)
    total_bits = 0
    total_weights = experts * 3 * int(hidden_size) * int(intermediate_size)

    for proj_idx, (proj_name, banks) in enumerate(zip(NPK2_PROJECTIONS, proj_banks)):
        proj_rates = rates_cpu[:, proj_idx]
        proj_slots = slots_cpu[:, proj_idx]
        parts: list[torch.Tensor] = []
        cursor_u32 = 0

        for rate_name in rate_set:
            code = NPK2_RATE_CODE[rate_name]
            tile_u32 = NPK2_RATE_TILE_U32[rate_name]
            expert_u32 = tiles_per_matrix * tile_u32
            matching = [e for e in range(experts) if int(proj_rates[e]) == code]
            count = len(matching)

            if count == 0:
                if rate_name in banks:
                    raise ValueError(
                        f"empty bank {proj_name}_trellis_{rate_name} must not carry tensors"
                    )
                continue

            if rate_name not in banks:
                raise ValueError(
                    f"missing required bank {proj_name}_trellis_{rate_name} for {count} experts"
                )
            flat_bank = _bank_as_i32_flat(banks[rate_name], f"{proj_name}_trellis_{rate_name}")
            expected_u32 = count * expert_u32
            if int(flat_bank.numel()) != expected_u32:
                raise ValueError(
                    f"{proj_name}_trellis_{rate_name} has {flat_bank.numel()} u32 words; "
                    f"expected {expected_u32} ({count} experts x {tiles_per_matrix} tiles x {tile_u32})"
                )

            seen_slots: set[int] = set()
            for e_idx in matching:
                slot = int(proj_slots[e_idx])
                if slot < 0 or slot >= count or slot in seen_slots:
                    raise ValueError(
                        f"invalid or duplicate slot {slot} for expert {e_idx} in "
                        f"{proj_name}_trellis_{rate_name} (count={count})"
                    )
                seen_slots.add(slot)
                base_u32 = cursor_u32 + slot * expert_u32
                if base_u32 % 4 != 0:
                    raise ValueError(
                        f"unaligned stream base {base_u32} (must be multiple of 4 u32 = 16B)"
                    )
                bases_i64[e_idx, proj_idx] = base_u32

            parts.append(flat_bank)
            cursor_u32 += expected_u32
            total_bits += count * tiles_per_matrix * NPK2_TILE_WEIGHTS * int(
                round(NPK2_RATE_BPW[rate_name] * 2)
            ) // 2

        # Reject any rate code outside the declared rate_set.
        for e_idx in range(experts):
            code = int(proj_rates[e_idx])
            if code not in allowed_codes:
                raise ValueError(
                    f"expert {e_idx} projection {proj_name} has rate code {code} "
                    f"outside declared rate_set {rate_set}"
                )

        if not parts:
            raise ValueError(f"projection {proj_name} has zero packed trellis banks")
        stream = torch.cat(parts, dim=0).contiguous()
        require_zero_offset_contiguous(stream, f"{proj_name}_stream")
        streams.append(stream)

    target_device = streams[0].device
    rates_out = materialize_rank_slice(expert_rates_u8.to(device=target_device))
    bases_out = materialize_rank_slice(bases_i64.to(device=target_device))
    digest = decoupled_assignment_sha256(rates_out, bases_out)
    eff_bpw = float(total_bits) / float(total_weights)
    return Npk2PackedStreams(
        gate_stream=streams[0],
        up_stream=streams[1],
        down_stream=streams[2],
        expert_rates_u8=rates_out,
        expert_bases_i64=bases_out,
        assignment_sha256=digest,
        effective_bpw=eff_bpw,
    )


@dataclass(frozen=True)
class Npk2RankSidecar:
    """Validated, zero-offset contiguous rank-local ``trellismx.v2.procedural-npk2.v3`` sidecar."""

    meta: Npk2SidecarMetadata
    packed: Npk2PackedStreams
    s0_fc1: torch.Tensor  # [E, 2*I] FP16 or FP32 (concat(s0_gate, s0_up))
    s0_fc2: torch.Tensor  # [E, H] FP16 or FP32 (s0_down)
    gate_up_suh: torch.Tensor  # [H] FP16
    down_svh: torch.Tensor  # [H] FP16
    intermediate_scales: torch.Tensor | None = None  # [E, 3*I] FP16
    s0_dense: Mapping[str, torch.Tensor] | None = None
    residual_u_bf16: torch.Tensor | None = None  # [H, R_local] BF16
    residual_v_bf16: torch.Tensor | None = None  # [H, R_local] BF16


def _validate_finite_nonzero(tensor: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains non-finite values")
    if int(torch.count_nonzero(tensor).item()) != tensor.numel():
        raise ValueError(f"{name} contains zero entries (invalid scale)")


def load_npk2_rank_sidecar(
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, object],
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    tp_size: int,
    rank: int,
    layer: int,
    s0_dense: Mapping[str, torch.Tensor] | None = None,
    verify_values: bool = True,
) -> Npk2RankSidecar:
    """Validate and assemble a rank-local TrellisMX v2 sidecar (fail-closed)."""
    meta = Npk2SidecarMetadata.from_metadata(
        metadata,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        tp_size=tp_size,
        rank=rank,
        layer=layer,
    )
    e = meta.num_experts
    h = meta.hidden_size
    i_local = meta.intermediate_size

    # 1. Decoupled 3-matrix rate/slot tables and per-(proj, rate) banks.
    if "expert_rate_u8" not in tensors or "expert_slot_u16" not in tensors:
        raise ValueError(
            "TrellisMX v2 sidecar requires decoupled 'expert_rate_u8' [E, 3] and "
            "'expert_slot_u16' [E, 3]"
        )
    expert_rates_u8 = require_zero_offset_contiguous(
        tensors["expert_rate_u8"], "expert_rate_u8"
    )
    expert_slots_u16 = require_zero_offset_contiguous(
        tensors["expert_slot_u16"], "expert_slot_u16"
    )

    gate_banks: dict[str, torch.Tensor] = {}
    up_banks: dict[str, torch.Tensor] = {}
    down_banks: dict[str, torch.Tensor] = {}
    for rate in meta.rate_set:
        if f"gate_trellis_{rate}" in tensors:
            gate_banks[rate] = tensors[f"gate_trellis_{rate}"]
        if f"up_trellis_{rate}" in tensors:
            up_banks[rate] = tensors[f"up_trellis_{rate}"]
        if f"down_trellis_{rate}" in tensors:
            down_banks[rate] = tensors[f"down_trellis_{rate}"]

    packed = pack_decoupled_3matrix_streams(
        gate_banks=gate_banks,
        up_banks=up_banks,
        down_banks=down_banks,
        expert_rates_u8=expert_rates_u8,
        expert_slots_u16=expert_slots_u16,
        rate_set=meta.rate_set,
        hidden_size=h,
        intermediate_size=i_local,
    )

    expected_assign_sha = metadata.get("decoupled_assignment_sha256")
    if expected_assign_sha is not None and str(expected_assign_sha) != packed.assignment_sha256:
        raise ValueError(
            f"decoupled_assignment_sha256 mismatch: expected {expected_assign_sha!r}, "
            f"computed {packed.assignment_sha256!r}"
        )

    # 2. Per-expert per-row s0 epilogue scales (FC1 and FC2).
    if "s0_fc1_fp16" in tensors:
        s0_fc1 = require_zero_offset_contiguous(tensors["s0_fc1_fp16"], "s0_fc1_fp16")
    elif "s0_gate_fp16" in tensors and "s0_up_fp16" in tensors:
        s0_gate = require_zero_offset_contiguous(tensors["s0_gate_fp16"], "s0_gate_fp16")
        s0_up = require_zero_offset_contiguous(tensors["s0_up_fp16"], "s0_up_fp16")
        if tuple(s0_gate.shape) != (e, i_local) or tuple(s0_up.shape) != (e, i_local):
            raise ValueError(
                f"s0_gate_fp16 and s0_up_fp16 must have shape {(e, i_local)}; "
                f"got {tuple(s0_gate.shape)} and {tuple(s0_up.shape)}"
            )
        if s0_gate.dtype != s0_up.dtype:
            raise ValueError(
                f"s0_gate_fp16 dtype {s0_gate.dtype} != s0_up_fp16 dtype {s0_up.dtype}"
            )
        s0_fc1 = torch.cat((s0_gate, s0_up), dim=1).contiguous()
    else:
        raise ValueError(
            "TrellisMX v2 sidecar requires 's0_fc1_fp16' [E, 2*I] or "
            "('s0_gate_fp16', 's0_up_fp16') [E, I]"
        )

    if "s0_down_fp16" not in tensors:
        raise ValueError("TrellisMX v2 sidecar missing required 's0_down_fp16' [E, H]")
    s0_fc2 = require_zero_offset_contiguous(tensors["s0_down_fp16"], "s0_down_fp16")

    for name, tensor, expected_shape in (
        ("s0_fc1", s0_fc1, (e, 2 * i_local)),
        ("s0_fc2", s0_fc2, (e, h)),
    ):
        if tensor.dtype not in (torch.float16, torch.float32):
            raise ValueError(f"{name} must be fp16 or fp32; got {tensor.dtype}")
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}; got {tuple(tensor.shape)}"
            )
        if verify_values:
            _validate_finite_nonzero(tensor, name)

    # 3. Shared Hadamard boundary vectors (strictly distinct from per-expert s0_down).
    if "gate_up_suh_fp16" not in tensors or "down_svh_fp16" not in tensors:
        raise ValueError(
            "TrellisMX v2 sidecar requires 'gate_up_suh_fp16' [H] and 'down_svh_fp16' [H]"
        )
    gate_up_suh = require_zero_offset_contiguous(
        tensors["gate_up_suh_fp16"], "gate_up_suh_fp16"
    )
    down_svh = require_zero_offset_contiguous(tensors["down_svh_fp16"], "down_svh_fp16")
    for name, tensor in (("gate_up_suh_fp16", gate_up_suh), ("down_svh_fp16", down_svh)):
        if tensor.dtype != torch.float16 or tuple(tensor.shape) != (h,):
            raise ValueError(
                f"{name} must be fp16 {(h,)}; got {tensor.dtype} {tuple(tensor.shape)}"
            )
        if verify_values:
            _validate_finite_nonzero(tensor, name)
    if down_svh.untyped_storage().data_ptr() == s0_fc2.untyped_storage().data_ptr():
        raise ValueError(
            "down_svh_fp16 (shared PostFFN boundary) must never alias per-expert s0_down_fp16"
        )

    # 4. Optional coupled intermediate H128 scales.
    inter_scales: torch.Tensor | None = None
    if "intermediate_scales_fp16" in tensors and tensors["intermediate_scales_fp16"] is not None:
        inter_scales = require_zero_offset_contiguous(
            tensors["intermediate_scales_fp16"], "intermediate_scales_fp16"
        )
        if inter_scales.dtype != torch.float16 or tuple(inter_scales.shape) != (e, 3 * i_local):
            raise ValueError(
                f"intermediate_scales_fp16 must be fp16 {(e, 3 * i_local)}; "
                f"got {inter_scales.dtype} {tuple(inter_scales.shape)}"
            )
        if verify_values:
            _validate_finite_nonzero(inter_scales, "intermediate_scales_fp16")

    # 5. Optional per-row FP16 s0_dense table (< 5 MiB total).
    checked_s0_dense: dict[str, torch.Tensor] | None = None
    if s0_dense is not None:
        checked_s0_dense = {}
        dense_bytes = 0
        for d_name, d_tensor in sorted(s0_dense.items()):
            require_zero_offset_contiguous(d_tensor, f"s0_dense[{d_name!r}]")
            if d_tensor.dtype != torch.float16 or d_tensor.ndim != 1:
                raise ValueError(
                    f"s0_dense[{d_name!r}] must be 1D fp16; "
                    f"got {d_tensor.dtype} {tuple(d_tensor.shape)}"
                )
            if verify_values:
                _validate_finite_nonzero(d_tensor, f"s0_dense[{d_name!r}]")
            dense_bytes += d_tensor.numel() * d_tensor.element_size()
            checked_s0_dense[d_name] = d_tensor
        if dense_bytes >= NPK2_S0_DENSE_MAX_BYTES:
            raise ValueError(
                f"s0_dense total size {dense_bytes} bytes exceeds 5 MiB contract cap"
            )

    # 6. Optional Rank-64 BF16 per-layer MoE residual sidecar U_l (V_l^T x).
    has_u = "residual_u_bf16" in tensors and tensors["residual_u_bf16"] is not None
    has_v = "residual_v_bf16" in tensors and tensors["residual_v_bf16"] is not None
    if has_u != has_v:
        raise ValueError(
            "Rank-64 BF16 residual sidecar requires both 'residual_u_bf16' and 'residual_v_bf16'"
        )
    residual_u: torch.Tensor | None = None
    residual_v: torch.Tensor | None = None
    if has_u:
        residual_u = require_zero_offset_contiguous(
            tensors["residual_u_bf16"], "residual_u_bf16"
        )
        residual_v = require_zero_offset_contiguous(
            tensors["residual_v_bf16"], "residual_v_bf16"
        )
        if residual_u.dtype != torch.bfloat16 or residual_v.dtype != torch.bfloat16:
            raise ValueError(
                f"residual sidecar must be bfloat16; got U={residual_u.dtype}, V={residual_v.dtype}"
            )
        if residual_u.ndim != 2 or residual_v.ndim != 2:
            raise ValueError("residual_u_bf16 and residual_v_bf16 must be 2D [H, R_local]")
        if residual_u.shape != residual_v.shape or residual_u.shape[0] != h:
            raise ValueError(
                f"residual sidecar shape mismatch: U={tuple(residual_u.shape)}, "
                f"V={tuple(residual_v.shape)}, expected ({h}, R_local)"
            )
        rank_local = int(residual_u.shape[1])
        if meta.residual_rank > 0 and rank_local not in (
            meta.residual_rank,
            meta.residual_rank // meta.tp_size,
        ):
            raise ValueError(
                f"residual sidecar rank {rank_local} does not match metadata "
                f"residual_rank={meta.residual_rank} (tp_size={meta.tp_size})"
            )

    return Npk2RankSidecar(
        meta=meta,
        packed=packed,
        s0_fc1=s0_fc1,
        s0_fc2=s0_fc2,
        gate_up_suh=gate_up_suh,
        down_svh=down_svh,
        intermediate_scales=inter_scales,
        s0_dense=checked_s0_dense,
        residual_u_bf16=residual_u,
        residual_v_bf16=residual_v,
    )


# --------------------------------------------------------------------------- #
# Dynamo / Inductor AOT-clean nn.Module runtime adapter
# --------------------------------------------------------------------------- #


class Npk2LayerAdapter(nn.Module):
    """Dynamo-safe single-layer runtime adapter for TrellisMX v2 (procedural NPK 2.0).

    All structural booleans (``_has_residual_sidecar``, ``_has_intermediate_scales``,
    ``_has_s0_dense``, ``_use_k128_ring``, ``_use_monokor``, ``_has_aux_stream``)
    and the integer ``_plan_handle`` are precomputed in ``__init__``. ``forward``
    never calls ``inspect.signature``, ``callable()``, or branches on dynamic
    integer stream handles.
    """

    def __init__(
        self,
        sidecar: Npk2RankSidecar,
        *,
        kernel_fn: Callable[..., None] | None = None,
        silicon_key: DeviceSiliconKey | None = None,
        has_aux_stream: bool = False,
        vram_budget: VramBudgetSpec | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(sidecar, Npk2RankSidecar):
            raise TypeError(f"expected Npk2RankSidecar; got {type(sidecar).__name__}")

        if vram_budget is not None:
            check_zero_host_experts_vram_budget(
                effective_bpw=sidecar.packed.effective_bpw,
                spec=vram_budget,
                strict=True,
            )

        self.meta = sidecar.meta
        self.silicon_key: DeviceSiliconKey = (
            silicon_key
            if silicon_key is not None
            else silicon_cache_key(sidecar.packed.gate_stream.device)
        )

        # Static booleans precomputed once in __init__ for zero Dynamo graph breaks.
        self._has_residual_sidecar: bool = (
            sidecar.residual_u_bf16 is not None and sidecar.residual_v_bf16 is not None
        )
        self._has_intermediate_scales: bool = sidecar.intermediate_scales is not None
        self._has_s0_dense: bool = bool(sidecar.s0_dense)
        self._has_aux_stream: bool = bool(has_aux_stream)
        self._use_k128_ring: bool = sidecar.meta.lane_ring_stride == LANE_RING_K128
        self._use_monokor: bool = sidecar.meta.bit_mode == "monokor"
        self._lane_ring_stride: int = int(sidecar.meta.lane_ring_stride)
        self._bit_mode_id: int = int(sidecar.meta.bit_mode_id)
        self._sfb_exponent: int = NPK2_SFB_UNIT_EXPONENT
        self._swiglu_limit: float = float(sidecar.meta.swiglu_limit)
        self._hidden_size: int = int(sidecar.meta.hidden_size)
        self._intermediate_size: int = int(sidecar.meta.intermediate_size)
        self._num_experts: int = int(sidecar.meta.num_experts)
        self._top_k: int = int(sidecar.meta.top_k)

        # Register zero-offset contiguous persistent buffers.
        self.register_buffer(
            "gate_stream",
            require_zero_offset_contiguous(sidecar.packed.gate_stream, "gate_stream"),
        )
        self.register_buffer(
            "up_stream",
            require_zero_offset_contiguous(sidecar.packed.up_stream, "up_stream"),
        )
        self.register_buffer(
            "down_stream",
            require_zero_offset_contiguous(sidecar.packed.down_stream, "down_stream"),
        )
        self.register_buffer(
            "expert_rates_u8",
            require_zero_offset_contiguous(
                sidecar.packed.expert_rates_u8, "expert_rates_u8"
            ),
        )
        self.register_buffer(
            "expert_bases_i64",
            require_zero_offset_contiguous(
                sidecar.packed.expert_bases_i64, "expert_bases_i64"
            ),
        )
        self.register_buffer(
            "s0_fc1", require_zero_offset_contiguous(sidecar.s0_fc1, "s0_fc1")
        )
        self.register_buffer(
            "s0_fc2", require_zero_offset_contiguous(sidecar.s0_fc2, "s0_fc2")
        )
        self.register_buffer(
            "gate_up_suh",
            require_zero_offset_contiguous(sidecar.gate_up_suh, "gate_up_suh"),
        )
        self.register_buffer(
            "down_svh",
            require_zero_offset_contiguous(sidecar.down_svh, "down_svh"),
        )

        if self._has_residual_sidecar:
            assert sidecar.residual_u_bf16 is not None
            assert sidecar.residual_v_bf16 is not None
            self.register_buffer(
                "residual_u_bf16",
                require_zero_offset_contiguous(
                    sidecar.residual_u_bf16, "residual_u_bf16"
                ),
            )
            self.register_buffer(
                "residual_v_bf16",
                require_zero_offset_contiguous(
                    sidecar.residual_v_bf16, "residual_v_bf16"
                ),
            )
        else:
            self.register_buffer("residual_u_bf16", None)
            self.register_buffer("residual_v_bf16", None)

        if self._has_intermediate_scales:
            assert sidecar.intermediate_scales is not None
            self.register_buffer(
                "intermediate_scales",
                require_zero_offset_contiguous(
                    sidecar.intermediate_scales, "intermediate_scales"
                ),
            )
        else:
            self.register_buffer("intermediate_scales", None)

        self._s0_dense_names: tuple[str, ...] = (
            tuple(sorted(sidecar.s0_dense.keys())) if sidecar.s0_dense else ()
        )
        if sidecar.s0_dense:
            for d_name, d_tensor in sidecar.s0_dense.items():
                self.register_buffer(
                    f"s0_dense__{d_name}",
                    require_zero_offset_contiguous(d_tensor, f"s0_dense[{d_name!r}]"),
                )

        runtime = Npk2PreparedRuntime(
            num_experts=self._num_experts,
            hidden_size=self._hidden_size,
            intermediate_size=self._intermediate_size,
            top_k=self._top_k,
            lane_ring_stride=self._lane_ring_stride,
            bit_mode_id=self._bit_mode_id,
            swiglu_limit=self._swiglu_limit,
            kernel_fn=kernel_fn,
            device_silicon_key=self.silicon_key.as_tuple(),
        )
        self._plan_handle: int = register_npk2_runtime(runtime)

    def get_s0_dense(self, name: str) -> torch.Tensor:
        """Return a registered per-row FP16 dense-carrier scale vector."""
        attr = f"s0_dense__{name}"
        if not hasattr(self, attr):
            raise KeyError(f"unknown s0_dense entry {name!r}")
        return getattr(self, attr)

    def aot_cache_key(self) -> tuple[object, ...]:
        """Return a rank-free AOT cache key keyed on silicon ``(major, minor, sm_count)``."""
        return (
            NPK2_SCHEMA_V3,
            self.silicon_key.as_tuple(),
            self._num_experts,
            self._hidden_size,
            self._intermediate_size,
            self._top_k,
            self._lane_ring_stride,
            self._bit_mode_id,
            self._has_residual_sidecar,
            self._has_intermediate_scales,
        )

    def close(self) -> None:
        """Release the registered process-local runtime handle."""
        if self._plan_handle:
            unregister_npk2_runtime(self._plan_handle)
            self._plan_handle = 0

    def forward(
        self,
        x: torch.Tensor,
        a_scales: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute MoE forward through the Dynamo/Inductor-safe custom op.

        ``a_scales`` may be ``torch.float8_e8m0fnu`` or ``torch.uint8``; it is
        passed across ``b12x_npk2::trellismx_v2_moe_forward`` as a zero-copy
        ``torch.uint8`` byte view.
        """
        a_scales_u8 = a_scales.view(torch.uint8)
        out = torch.empty_like(x) if output is None else output

        trellismx_v2_moe_forward(
            x,
            a_scales_u8,
            topk_weights,
            topk_ids,
            self.gate_stream,
            self.up_stream,
            self.down_stream,
            self.expert_rates_u8,
            self.expert_bases_i64,
            self.s0_fc1,
            self.s0_fc2,
            self.gate_up_suh,
            self.down_svh,
            out,
            self._plan_handle,
            self._lane_ring_stride,
            self._bit_mode_id,
            self._sfb_exponent,
            self._swiglu_limit,
        )

        if self._has_residual_sidecar:
            # Rank-64 BF16 residual sidecar U_l (V_l^T x) fused into PostFFN.
            x_bf16 = x.to(torch.bfloat16)
            proj = torch.matmul(x_bf16, self.residual_v_bf16)
            delta = torch.matmul(proj, self.residual_u_bf16.transpose(0, 1))
            out = out + delta.to(out.dtype)

        return out
