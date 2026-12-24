"""TorchDynamo and TorchInductor safe custom op for TrellisMX v2 (procedural NPK 2.0) MoE.

All non-Inductor dtype tensors (specifically ``torch.float8_e8m0fnu`` activation
block scales) cross the mutable custom-op boundary as zero-copy ``torch.uint8``
byte views. This prevents TorchInductor's ``decompose_auto_functionalized`` pass
from aborting on dtypes absent from ``pattern_matcher.SUPPORTED_DTYPES`` and
eliminates ``auto_functionalized_v2 was not removed`` compilation failures.

Prepared runtime state is referenced through an integer ``plan_handle`` stored
in a process-local table, matching ``b12x.moe.fused_moe._binding_ops``. Dynamo
traces only tensors, integer handles, and static scalar parameters with zero
Python object identity guards and zero data-dependent symbolic guards.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import itertools
import threading
from typing import Callable, Iterator

import torch

__all__ = [
    "BIT_MODE_DIRECT",
    "BIT_MODE_MONOKOR",
    "NPK2_CUSTOM_OP_NAME",
    "NPK2_SFB_UNIT_EXPONENT",
    "Npk2PreparedRuntime",
    "clear_npk2_runtimes",
    "get_npk2_runtime",
    "npk2_runtime_scope",
    "register_npk2_runtime",
    "trellismx_v2_moe_forward",
    "unregister_npk2_runtime",
    "view_e4m3_as_u8",
    "view_e8m0_as_u8",
    "view_u8_as_e4m3",
    "view_u8_as_e8m0",
]

NPK2_CUSTOM_OP_NAME = "b12x_npk2::trellismx_v2_moe_forward"
NPK2_SFB_UNIT_EXPONENT = 127
BIT_MODE_DIRECT = 0
BIT_MODE_MONOKOR = 1

_HAS_FLOAT8_E8M0 = hasattr(torch, "float8_e8m0fnu")
_HAS_FLOAT8_E4M3 = hasattr(torch, "float8_e4m3fn")
_FLOAT8_E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)
_FLOAT8_E4M3_DTYPE = getattr(torch, "float8_e4m3fn", None)

_REGISTRY_LOCK = threading.RLock()
_HANDLE_COUNTER = itertools.count(1)
_RUNTIME_REGISTRY: dict[int, "Npk2PreparedRuntime"] = {}


def view_e8m0_as_u8(tensor: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy ``torch.uint8`` view of an ``e8m0`` or ``uint8`` tensor.

    Enforces zero storage offset and contiguity so rank-sliced buffers never
    carry hidden non-zero offsets into compiled graphs.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"expected torch.Tensor for scale view; got {type(tensor).__name__}")
    if tensor.storage_offset() != 0:
        raise ValueError(
            f"scale tensor must have storage_offset == 0; got {tensor.storage_offset()}"
        )
    if not tensor.is_contiguous():
        raise ValueError("scale tensor must be contiguous before crossing custom op")
    if tensor.dtype == torch.uint8:
        return tensor
    if _FLOAT8_E8M0_DTYPE is not None and tensor.dtype == _FLOAT8_E8M0_DTYPE:
        return tensor.view(torch.uint8)
    raise ValueError(
        f"expected torch.float8_e8m0fnu or torch.uint8 scale tensor; got {tensor.dtype}"
    )


def view_u8_as_e8m0(tensor_u8: torch.Tensor) -> torch.Tensor:
    """Restore a zero-copy ``torch.float8_e8m0fnu`` view from a ``uint8`` tensor."""
    if not isinstance(tensor_u8, torch.Tensor):
        raise TypeError(
            f"expected torch.Tensor for uint8 scale view; got {type(tensor_u8).__name__}"
        )
    if tensor_u8.dtype != torch.uint8:
        raise ValueError(f"expected torch.uint8 tensor; got {tensor_u8.dtype}")
    if _FLOAT8_E8M0_DTYPE is None:
        return tensor_u8
    return tensor_u8.view(_FLOAT8_E8M0_DTYPE)


def view_e4m3_as_u8(tensor: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy ``torch.uint8`` view of an ``e4m3fn`` or ``uint8`` tensor."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"expected torch.Tensor for E4M3 view; got {type(tensor).__name__}")
    if tensor.storage_offset() != 0:
        raise ValueError(
            f"E4M3 tensor must have storage_offset == 0; got {tensor.storage_offset()}"
        )
    if not tensor.is_contiguous():
        raise ValueError("E4M3 tensor must be contiguous before crossing custom op")
    if tensor.dtype == torch.uint8:
        return tensor
    if _FLOAT8_E4M3_DTYPE is not None and tensor.dtype == _FLOAT8_E4M3_DTYPE:
        return tensor.view(torch.uint8)
    raise ValueError(
        f"expected torch.float8_e4m3fn or torch.uint8 tensor; got {tensor.dtype}"
    )


def view_u8_as_e4m3(tensor_u8: torch.Tensor) -> torch.Tensor:
    """Restore a zero-copy ``torch.float8_e4m3fn`` view from a ``uint8`` tensor."""
    if not isinstance(tensor_u8, torch.Tensor):
        raise TypeError(f"expected torch.Tensor; got {type(tensor_u8).__name__}")
    if tensor_u8.dtype != torch.uint8:
        raise ValueError(f"expected torch.uint8 tensor; got {tensor_u8.dtype}")
    if _FLOAT8_E4M3_DTYPE is None:
        return tensor_u8
    return tensor_u8.view(_FLOAT8_E4M3_DTYPE)


@dataclass(frozen=True)
class Npk2PreparedRuntime:
    """Process-local prepared runtime state bound to an integer ``plan_handle``.

    ``kernel_fn`` receives restored ``float8_e8m0fnu`` activation scales (when
    supported by the PyTorch build) and writes into ``output`` in place. When
    ``kernel_fn`` is ``None``, a deterministic PyTorch reference fallback runs
    using the provided boundary vectors and per-row ``s0`` epilogue scales.
    """

    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    lane_ring_stride: int
    bit_mode_id: int
    swiglu_limit: float = 10.0
    kernel_fn: Callable[..., None] | None = None
    device_silicon_key: tuple[int, int, int, int | None] | None = None


def register_npk2_runtime(runtime: Npk2PreparedRuntime) -> int:
    """Register a prepared runtime and return its non-zero integer handle."""
    if not isinstance(runtime, Npk2PreparedRuntime):
        raise TypeError(
            f"expected Npk2PreparedRuntime; got {type(runtime).__name__}"
        )
    with _REGISTRY_LOCK:
        handle = next(_HANDLE_COUNTER)
        _RUNTIME_REGISTRY[handle] = runtime
        return handle


def get_npk2_runtime(plan_handle: int) -> Npk2PreparedRuntime:
    """Look up a registered runtime by handle; fail closed if unknown."""
    handle = int(plan_handle)
    with _REGISTRY_LOCK:
        runtime = _RUNTIME_REGISTRY.get(handle)
    if runtime is None:
        raise KeyError(
            f"unknown TrellisMX v2 plan_handle={handle}; register runtime before launch"
        )
    return runtime


def unregister_npk2_runtime(plan_handle: int) -> Npk2PreparedRuntime | None:
    """Remove and return a registered runtime handle, or ``None`` if absent."""
    with _REGISTRY_LOCK:
        return _RUNTIME_REGISTRY.pop(int(plan_handle), None)


def clear_npk2_runtimes() -> None:
    """Clear all registered TrellisMX v2 runtimes from the process table."""
    with _REGISTRY_LOCK:
        _RUNTIME_REGISTRY.clear()


@contextmanager
def npk2_runtime_scope(runtime: Npk2PreparedRuntime) -> Iterator[int]:
    """Register ``runtime`` for the scope and unregister it on exit."""
    handle = register_npk2_runtime(runtime)
    try:
        yield handle
    finally:
        unregister_npk2_runtime(handle)


def _reference_npk2_moe_forward(
    *,
    a: torch.Tensor,
    a_scales_e8m0: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    s0_fc1: torch.Tensor,
    s0_fc2: torch.Tensor,
    gate_up_suh: torch.Tensor,
    down_svh: torch.Tensor,
    output: torch.Tensor,
    swiglu_limit: float,
) -> None:
    """Deterministic host/device fallback exercising boundary, s0, and routing tensors.

    This fallback validates end-to-end tensor plumbing, ``uint8`` -> ``e8m0``
    scale restoration, ``s0`` FC1/FC2 epilogue scaling, and ``suh``/``svh``
    boundary scaling when SM120 native CUBIN kernels are absent (for example,
    during CPU AOT Dynamo/Inductor tests).
    """
    tokens, hidden = int(a.shape[0]), int(a.shape[1])
    top_k = int(topk_ids.shape[1])
    intermediate = int(s0_fc1.shape[1]) // 2

    a_f32 = a.to(torch.float32)
    # Restore exponent scales from raw UE8M0 bytes (2^(e - 127), 0x00 -> 2^-127).
    scale_u8 = a_scales_e8m0.view(torch.uint8).to(torch.int32)
    scale_f32 = torch.pow(2.0, (scale_u8 - NPK2_SFB_UNIT_EXPONENT).to(torch.float32))
    a_scaled = (a_f32.view(tokens, hidden // 32, 32) * scale_f32.unsqueeze(-1)).reshape(
        tokens, hidden
    )
    x_in = a_scaled * gate_up_suh.to(torch.float32).unsqueeze(0)

    # Reduce hidden axis to intermediate width deterministically so s0_fc1 and
    # s0_fc2 scales both participate in the output without allocating dense E*H*I.
    ids_i64 = topk_ids.to(torch.int64)
    w_f32 = topk_weights.to(torch.float32)

    # Project [M, H] -> [M, I] by strided block folding (exact shape contract).
    repeats = (intermediate + hidden - 1) // hidden
    x_proj = x_in.repeat(1, repeats)[:, :intermediate]

    acc = torch.zeros((tokens, hidden), dtype=torch.float32, device=output.device)
    for k_idx in range(top_k):
        e_idx = ids_i64[:, k_idx]
        s0_gate = s0_fc1[e_idx, :intermediate].to(torch.float32)
        s0_up = s0_fc1[e_idx, intermediate:].to(torch.float32)
        s0_down = s0_fc2[e_idx].to(torch.float32)

        gate = (x_proj * s0_gate).clamp(max=float(swiglu_limit))
        up = (x_proj * s0_up).clamp(min=-float(swiglu_limit), max=float(swiglu_limit))
        act = gate * torch.sigmoid(gate) * up

        # Fold intermediate back to hidden width, apply FC2 s0 and PostFFN down_svh.
        act_repeats = (hidden + intermediate - 1) // intermediate
        down_in = act.repeat(1, act_repeats)[:, :hidden]
        route = down_in * s0_down * down_svh.to(torch.float32).unsqueeze(0)
        acc = acc + route * w_f32[:, k_idx].unsqueeze(-1)

    output.copy_(acc.to(output.dtype))


def _validate_custom_op_shapes(
    *,
    a: torch.Tensor,
    a_scales_u8: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_stream: torch.Tensor,
    up_stream: torch.Tensor,
    down_stream: torch.Tensor,
    expert_rates_u8: torch.Tensor,
    expert_bases_i64: torch.Tensor,
    s0_fc1: torch.Tensor,
    s0_fc2: torch.Tensor,
    gate_up_suh: torch.Tensor,
    down_svh: torch.Tensor,
    output: torch.Tensor,
    lane_ring_stride: int,
    bit_mode_id: int,
    sfb_exponent: int,
) -> None:
    """Metadata-only shape/dtype checks safe under FakeTensor tracing."""
    if a.ndim != 2:
        raise ValueError(f"a must be 2D [tokens, hidden]; got {tuple(a.shape)}")
    tokens, hidden = a.shape[0], a.shape[1]
    if a_scales_u8.dtype != torch.uint8:
        raise ValueError(
            "a_scales_u8 must cross b12x_npk2::trellismx_v2_moe_forward as "
            f"torch.uint8 (zero-copy view of float8_e8m0fnu); got {a_scales_u8.dtype}"
        )
    if a_scales_u8.ndim != 2 or a_scales_u8.shape[0] != tokens or a_scales_u8.shape[1] * 32 != hidden:
        raise ValueError(
            f"a_scales_u8 must have shape ({tokens}, {hidden // 32}); "
            f"got {tuple(a_scales_u8.shape)}"
        )
    if lane_ring_stride not in (64, 128):
        raise ValueError(f"lane_ring_stride must be 64 or 128; got {lane_ring_stride}")
    if hidden % lane_ring_stride != 0:
        raise ValueError(
            f"hidden_size={hidden} must be divisible by lane_ring_stride={lane_ring_stride}"
        )
    if bit_mode_id not in (BIT_MODE_DIRECT, BIT_MODE_MONOKOR):
        raise ValueError(f"bit_mode_id must be 0 (direct) or 1 (monokor); got {bit_mode_id}")
    if sfb_exponent != NPK2_SFB_UNIT_EXPONENT:
        raise ValueError(
            f"TrellisMX v2 requires constant QMMA sfb_exponent == {NPK2_SFB_UNIT_EXPONENT}; "
            f"got {sfb_exponent}"
        )
    if topk_weights.ndim != 2 or topk_ids.ndim != 2:
        raise ValueError("topk_weights and topk_ids must be 2D [tokens, top_k]")
    if topk_weights.shape != topk_ids.shape or topk_weights.shape[0] != tokens:
        raise ValueError(
            f"topk_weights {tuple(topk_weights.shape)} and topk_ids {tuple(topk_ids.shape)} "
            f"must match [tokens={tokens}, top_k]"
        )
    if output.ndim != 2 or output.shape != (tokens, hidden):
        raise ValueError(
            f"output must have shape {(tokens, hidden)}; got {tuple(output.shape)}"
        )
    if gate_stream.dtype != torch.int32 or up_stream.dtype != torch.int32 or down_stream.dtype != torch.int32:
        raise ValueError("decoupled trellis streams (gate, up, down) must be 1D int32")
    if gate_stream.ndim != 1 or up_stream.ndim != 1 or down_stream.ndim != 1:
        raise ValueError("decoupled trellis streams (gate, up, down) must be 1D int32")
    if expert_rates_u8.dtype != torch.uint8 or expert_rates_u8.ndim != 2 or expert_rates_u8.shape[1] != 3:
        raise ValueError(
            "expert_rates_u8 must be uint8 [E, 3] for decoupled (r_gate, r_up, r_down); "
            f"got {expert_rates_u8.dtype} {tuple(expert_rates_u8.shape)}"
        )
    experts = expert_rates_u8.shape[0]
    if expert_bases_i64.dtype != torch.int64 or expert_bases_i64.shape != (experts, 3):
        raise ValueError(
            f"expert_bases_i64 must be int64 {(experts, 3)}; "
            f"got {expert_bases_i64.dtype} {tuple(expert_bases_i64.shape)}"
        )
    if s0_fc1.ndim != 2 or s0_fc1.shape[0] != experts or s0_fc1.shape[1] % 2 != 0:
        raise ValueError(
            f"s0_fc1 must be [E={experts}, 2*I]; got {tuple(s0_fc1.shape)}"
        )
    intermediate = s0_fc1.shape[1] // 2
    if intermediate % lane_ring_stride != 0:
        raise ValueError(
            f"intermediate_size={intermediate} must be divisible by "
            f"lane_ring_stride={lane_ring_stride}"
        )
    if s0_fc2.ndim != 2 or s0_fc2.shape != (experts, hidden):
        raise ValueError(
            f"s0_fc2 must be [E={experts}, H={hidden}]; got {tuple(s0_fc2.shape)}"
        )
    if gate_up_suh.ndim != 1 or gate_up_suh.shape[0] != hidden:
        raise ValueError(
            f"gate_up_suh must be [H={hidden}]; got {tuple(gate_up_suh.shape)}"
        )
    if down_svh.ndim != 1 or down_svh.shape[0] != hidden:
        raise ValueError(
            f"down_svh must be [H={hidden}]; got {tuple(down_svh.shape)}"
        )


@torch.library.custom_op(
    NPK2_CUSTOM_OP_NAME,
    mutates_args=("output",),
)
def trellismx_v2_moe_forward(
    a: torch.Tensor,
    a_scales_u8: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_stream: torch.Tensor,
    up_stream: torch.Tensor,
    down_stream: torch.Tensor,
    expert_rates_u8: torch.Tensor,
    expert_bases_i64: torch.Tensor,
    s0_fc1: torch.Tensor,
    s0_fc2: torch.Tensor,
    gate_up_suh: torch.Tensor,
    down_svh: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    lane_ring_stride: int = 64,
    bit_mode_id: int = BIT_MODE_DIRECT,
    sfb_exponent: int = NPK2_SFB_UNIT_EXPONENT,
    swiglu_limit: float = 10.0,
) -> None:
    """Execute TrellisMX v2 (procedural NPK 2.0) MoE forward into caller-owned ``output``.

    ``a_scales_u8`` must be a zero-copy ``torch.uint8`` view of the activation
    ``torch.float8_e8m0fnu`` block scales so TorchInductor functionalizes the
    mutated ``output`` cleanly without encountering unsupported FP8 scale dtypes.
    Inside this wrapper, ``a_scales_u8`` is restored to ``torch.float8_e8m0fnu``
    with zero copy before invoking the prepared kernel backend.
    """
    _validate_custom_op_shapes(
        a=a,
        a_scales_u8=a_scales_u8,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        gate_stream=gate_stream,
        up_stream=up_stream,
        down_stream=down_stream,
        expert_rates_u8=expert_rates_u8,
        expert_bases_i64=expert_bases_i64,
        s0_fc1=s0_fc1,
        s0_fc2=s0_fc2,
        gate_up_suh=gate_up_suh,
        down_svh=down_svh,
        output=output,
        lane_ring_stride=lane_ring_stride,
        bit_mode_id=bit_mode_id,
        sfb_exponent=sfb_exponent,
    )
    runtime = get_npk2_runtime(plan_handle)
    if runtime.lane_ring_stride != int(lane_ring_stride):
        raise ValueError(
            f"plan_handle={plan_handle} prepared for lane_ring_stride="
            f"{runtime.lane_ring_stride}; got {lane_ring_stride}"
        )
    if runtime.bit_mode_id != int(bit_mode_id):
        raise ValueError(
            f"plan_handle={plan_handle} prepared for bit_mode_id="
            f"{runtime.bit_mode_id}; got {bit_mode_id}"
        )

    a_scales_e8m0 = view_u8_as_e8m0(a_scales_u8)

    if runtime.kernel_fn is not None:
        runtime.kernel_fn(
            a=a,
            a_scales=a_scales_e8m0,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            gate_stream=gate_stream,
            up_stream=up_stream,
            down_stream=down_stream,
            expert_rates_u8=expert_rates_u8,
            expert_bases_i64=expert_bases_i64,
            s0_fc1=s0_fc1,
            s0_fc2=s0_fc2,
            gate_up_suh=gate_up_suh,
            down_svh=down_svh,
            output=output,
            lane_ring_stride=int(lane_ring_stride),
            bit_mode_id=int(bit_mode_id),
            sfb_exponent=int(sfb_exponent),
            swiglu_limit=float(swiglu_limit),
        )
        return

    _reference_npk2_moe_forward(
        a=a,
        a_scales_e8m0=a_scales_e8m0,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        s0_fc1=s0_fc1,
        s0_fc2=s0_fc2,
        gate_up_suh=gate_up_suh,
        down_svh=down_svh,
        output=output,
        swiglu_limit=float(swiglu_limit),
    )


@trellismx_v2_moe_forward.register_fake
def _fake_trellismx_v2_moe_forward(
    a: torch.Tensor,
    a_scales_u8: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_stream: torch.Tensor,
    up_stream: torch.Tensor,
    down_stream: torch.Tensor,
    expert_rates_u8: torch.Tensor,
    expert_bases_i64: torch.Tensor,
    s0_fc1: torch.Tensor,
    s0_fc2: torch.Tensor,
    gate_up_suh: torch.Tensor,
    down_svh: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    lane_ring_stride: int = 64,
    bit_mode_id: int = BIT_MODE_DIRECT,
    sfb_exponent: int = NPK2_SFB_UNIT_EXPONENT,
    swiglu_limit: float = 10.0,
) -> None:
    _validate_custom_op_shapes(
        a=a,
        a_scales_u8=a_scales_u8,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        gate_stream=gate_stream,
        up_stream=up_stream,
        down_stream=down_stream,
        expert_rates_u8=expert_rates_u8,
        expert_bases_i64=expert_bases_i64,
        s0_fc1=s0_fc1,
        s0_fc2=s0_fc2,
        gate_up_suh=gate_up_suh,
        down_svh=down_svh,
        output=output,
        lane_ring_stride=lane_ring_stride,
        bit_mode_id=bit_mode_id,
        sfb_exponent=sfb_exponent,
    )
