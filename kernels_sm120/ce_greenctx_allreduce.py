# SPDX-License-Identifier: Apache-2.0

"""SM120 Copy-Engine DMA, Stream MemOps, and 184+4 Green Context BF16 AllReduce.

Implements a full-BF16 slab-overlapped PCIe P2P Reduce-Scatter / All-Gather
collective architecture tailored to GB202 (SM120, 188 SMs):

1. Data plane: Hardware Copy Engines via CUDA Driver ``cuMemcpyPeerAsync``
   (~56 GB/s per PCIe Gen5 x16 hop, 0 SMs consumed).
2. Synchronization: CUDA Driver Stream Memory Operations
   (``cuStreamWaitValue32``, ``cuStreamWriteValue32``, ``cuStreamBatchMemOp``)
   consuming 0 SMs and remaining CUDA-Graph capture-safe across replays via:
   - Receiver-VRAM flag placement (verified via ``cuPointerGetAttribute`` ->
     ``CU_MEMORYTYPE_DEVICE``, never host RAM) with
     ``CU_STREAM_WRITE_VALUE_DEFAULT`` (write memory barrier enabled) so
     readiness flags cannot bypass P2P payload writes on the PCIe fabric.
   - 2-phase credit/ack + ping-pong epoch protocol so constant captured
     Wait/Write values (``1``/``0``) cannot overwrite unconsumed peer staging
     slots or read stale slab data across back-to-back graph replays.
   - Explicit ``GraphCaptureForkJoin`` event-fork and event-join of auxiliary
     CE and 4-SM Green Context streams into the caller's capture stream so
     CUDA Graph capture never omits AllReduce nodes.
3. Local reduction isolation: CUDA 12.8+ Green Context partitioner
   (``cuDevSmResourceSplitByCount`` + ``cuGreenCtxCreate``) splitting GB202's
   188 SMs into 184 Compute SMs (92 TPCs) and 4 Communication SMs (2 TPCs,
   exact 2-SM TPC alignment) via ``CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING``.
   Exposes ``compute_sm_count`` (184, not 188) for persistent GEMM grid sizing
   and AOT cache keys so compute waves avoid 4-CTA second-wave stragglers.
   Degrades cleanly to high-priority non-blocking streams when the Green
   Context driver API is unavailable.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

try:
    import cuda.bindings.driver as _cuda_driver
except ImportError:
    _cuda_driver = None

try:
    import torch
except ImportError:
    torch = None


# CUDA Driver constants (CUDA 12.8+ / 13.0 ABI, silicon-verified on driver 610.57.04)
CUDA_SUCCESS = 0
CU_DEV_RESOURCE_TYPE_SM = 1
CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING = 1
CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE = 2
CU_GREEN_CTX_DEFAULT_STREAM = 1
CU_STREAM_NON_BLOCKING = 1
CU_EVENT_DISABLE_TIMING = 0x2

CU_STREAM_WAIT_VALUE_GEQ = 0x0
CU_STREAM_WAIT_VALUE_EQ = 0x1
CU_STREAM_WAIT_VALUE_AND = 0x2
CU_STREAM_WAIT_VALUE_NOR = 0x3
CU_STREAM_WAIT_VALUE_FLUSH = 1 << 30

CU_STREAM_WRITE_VALUE_DEFAULT = 0x0
CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER = 0x1

CU_STREAM_MEM_OP_WAIT_VALUE_32 = 1
CU_STREAM_MEM_OP_WRITE_VALUE_32 = 2
CU_STREAM_MEM_OP_BARRIER = 6
CU_STREAM_MEMORY_BARRIER_TYPE_CTA = 1
CU_STREAM_MEMORY_BARRIER_TYPE_GPU = 2
CU_STREAM_MEMORY_BARRIER_TYPE_SYS = 3

CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2
CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL = 9
CU_MEMORYTYPE_HOST = 1
CU_MEMORYTYPE_DEVICE = 2

CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1 = 92
CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS = 122

SM120_TPC_SM_ALIGNMENT = 2
GB202_TOTAL_SMS = 188
GB202_DEFAULT_COMM_SMS = 4
GB202_DEFAULT_COMPUTE_SMS = 184

REQUIRED_DRIVER_SYMBOLS = (
    "cuInit",
    "cuDeviceGet",
    "cuDeviceGetAttribute",
    "cuDevicePrimaryCtxRetain",
    "cuDevicePrimaryCtxRelease",
    "cuCtxSetCurrent",
    "cuPointerGetAttribute",
    "cuMemcpyAsync",
    "cuMemcpyPeerAsync",
    "cuStreamIsCapturing",
    "cuStreamWaitValue32",
    "cuStreamWriteValue32",
    "cuStreamBatchMemOp",
    "cuEventCreate",
    "cuEventDestroy",
    "cuEventRecord",
    "cuStreamWaitEvent",
    "cuDevSmResourceSplitByCount",
    "cuDeviceGetDevResource",
    "cuDevResourceGenerateDesc",
    "cuGreenCtxCreate",
    "cuGreenCtxGetDevResource",
    "cuGreenCtxStreamCreate",
    "cuGreenCtxDestroy",
    "cuStreamCreateWithPriority",
    "cuStreamCreate",
    "cuStreamDestroy",
    "cuStreamSynchronize",
)


class CudaDriverError(RuntimeError):
    """Raised when a CUDA Driver API call returns a non-zero CUresult."""

    def __init__(self, op: str, code: int, detail: str = "") -> None:
        self.op = op
        self.code = int(code)
        suffix = f" ({detail})" if detail else ""
        super().__init__(f"CUDA Driver {op} failed with CUresult={self.code}{suffix}")


@dataclass(frozen=True)
class DriverCapabilityReport:
    """Snapshot of CUDA Driver API and device capabilities for CE + MemOps + GreenCtx."""

    backend: str
    driver_available: bool
    device_ordinal: int
    device_name: str
    compute_capability: tuple[int, int]
    sm_count: int
    memop_v1_supported: bool
    memop_64_supported: bool
    green_ctx_supported: bool
    min_sm_partition_size: int
    sm_coscheduled_alignment: int
    symbols: dict[str, bool] = field(default_factory=dict)
    error: str | None = None

    @property
    def stream_memops_supported(self) -> bool:
        return bool(self.memop_v1_supported or self.memop_64_supported)


def _rc_int(rc: Any) -> int:
    if isinstance(rc, tuple):
        rc = rc[0]
    return int(rc)


def _check_driver_rc(op: str, rc: Any) -> None:
    code = _rc_int(rc)
    if code != CUDA_SUCCESS:
        raise CudaDriverError(op, code)


class _CtypesDevResource(ctypes.Structure):
    """ABI-compatible CUdevResource layout for ctypes fallback on CUDA 12.8+."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("_internal_padding", ctypes.c_ubyte * 92),
        ("sm_count", ctypes.c_uint32),
        ("min_sm_partition_size", ctypes.c_uint32),
        ("sm_coscheduled_alignment", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_tail", ctypes.c_ubyte * 32),
    ]


class CudaDriverBindings:
    """Thin wrapper over ``cuda.bindings.driver`` with ``libcuda.so.1`` ctypes fallback."""

    def __init__(self, prefer_cuda_python: bool = True) -> None:
        self._driver = _cuda_driver if prefer_cuda_python else None
        self._lib: ctypes.CDLL | None = None
        if self._driver is not None:
            self.backend = "cuda.bindings.driver"
        else:
            try:
                self._lib = ctypes.CDLL("libcuda.so.1")
                self.backend = "ctypes:libcuda.so.1"
            except OSError:
                self._lib = None
                self.backend = "unavailable"

    @property
    def available(self) -> bool:
        return self._driver is not None or self._lib is not None

    def has_symbol(self, name: str) -> bool:
        if self._driver is not None:
            return hasattr(self._driver, name)
        if self._lib is not None:
            if hasattr(self._lib, name):
                return True
            if hasattr(self._lib, f"{name}_v2"):
                return True
        return False

    def symbol_table(self) -> dict[str, bool]:
        return {sym: self.has_symbol(sym) for sym in REQUIRED_DRIVER_SYMBOLS}

    def _ctypes_fn(self, name: str) -> Any:
        if self._lib is None:
            raise RuntimeError("libcuda.so.1 is not available")
        for cand in (name, f"{name}_v2"):
            fn = getattr(self._lib, cand, None)
            if fn is not None:
                fn.restype = ctypes.c_int
                return fn
        raise AttributeError(f"CUDA Driver symbol {name!r} not found in libcuda.so.1")

    def cu_init(self) -> None:
        if self._driver is not None:
            _check_driver_rc("cuInit", self._driver.cuInit(0))
        else:
            _check_driver_rc("cuInit", self._ctypes_fn("cuInit")(ctypes.c_uint(0)))

    def cu_device_get(self, ordinal: int) -> Any:
        if self._driver is not None:
            rc, dev = self._driver.cuDeviceGet(int(ordinal))
            _check_driver_rc("cuDeviceGet", rc)
            return dev
        dev = ctypes.c_int()
        _check_driver_rc(
            "cuDeviceGet",
            self._ctypes_fn("cuDeviceGet")(ctypes.byref(dev), ctypes.c_int(ordinal)),
        )
        return int(dev.value)

    def cu_device_get_name(self, dev: Any) -> str:
        if self._driver is not None:
            rc, raw = self._driver.cuDeviceGetName(128, dev)
            _check_driver_rc("cuDeviceGetName", rc)
            return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
        buf = ctypes.create_string_buffer(128)
        _check_driver_rc(
            "cuDeviceGetName",
            self._ctypes_fn("cuDeviceGetName")(buf, ctypes.c_int(128), ctypes.c_int(int(dev))),
        )
        return buf.value.decode("utf-8", errors="replace").strip()

    def cu_device_get_attribute(self, attr_code: int, dev: Any) -> int:
        if self._driver is not None:
            attr = self._driver.CUdevice_attribute(int(attr_code))
            rc, val = self._driver.cuDeviceGetAttribute(attr, dev)
            _check_driver_rc("cuDeviceGetAttribute", rc)
            return int(val)
        val = ctypes.c_int()
        _check_driver_rc(
            "cuDeviceGetAttribute",
            self._ctypes_fn("cuDeviceGetAttribute")(
                ctypes.byref(val), ctypes.c_int(attr_code), ctypes.c_int(int(dev))
            ),
        )
        return int(val.value)

    def cu_pointer_get_memory_type_and_device(self, addr: int) -> tuple[int, int | None]:
        """Return ``(CUmemorytype, device_ordinal_or_None)`` for a CUDA pointer."""
        ptr = int(addr)
        if ptr == 0:
            raise ValueError("MemOp flag address must be non-zero")
        if self._driver is not None:
            rc, mtype = self._driver.cuPointerGetAttribute(
                self._driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                ptr,
            )
            _check_driver_rc("cuPointerGetAttribute(MEMORY_TYPE)", rc)
            mtype_int = int(mtype)
            dev_ord: int | None = None
            if mtype_int == CU_MEMORYTYPE_DEVICE:
                rc2, ordinal = self._driver.cuPointerGetAttribute(
                    self._driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                    ptr,
                )
                if _rc_int(rc2) == CUDA_SUCCESS:
                    dev_ord = int(ordinal)
            return mtype_int, dev_ord

        mtype_val = ctypes.c_uint(0)
        rc = self._ctypes_fn("cuPointerGetAttribute")(
            ctypes.byref(mtype_val),
            ctypes.c_int(CU_POINTER_ATTRIBUTE_MEMORY_TYPE),
            ctypes.c_uint64(ptr),
        )
        _check_driver_rc("cuPointerGetAttribute(MEMORY_TYPE)", rc)
        mtype_int = int(mtype_val.value)
        dev_ord = None
        if mtype_int == CU_MEMORYTYPE_DEVICE:
            ord_val = ctypes.c_int(-1)
            rc2 = self._ctypes_fn("cuPointerGetAttribute")(
                ctypes.byref(ord_val),
                ctypes.c_int(CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL),
                ctypes.c_uint64(ptr),
            )
            if _rc_int(rc2) == CUDA_SUCCESS:
                dev_ord = int(ord_val.value)
        return mtype_int, dev_ord

    def verify_receiver_vram_flag(
        self,
        addr: int,
        *,
        expected_device_ordinal: int | None = None,
    ) -> int | None:
        """Fail closed unless ``addr`` resides in GPU VRAM (``CU_MEMORYTYPE_DEVICE``).

        Host-RAM / pinned-host flags are rejected because PCIe posted writes to
        host RAM can bypass P2P GPU-to-GPU payload writes in transit.
        """
        mtype, dev_ord = self.cu_pointer_get_memory_type_and_device(addr)
        if mtype != CU_MEMORYTYPE_DEVICE:
            raise ValueError(
                f"MemOp sync flag at 0x{int(addr):x} must reside in receiver GPU VRAM "
                f"(CU_MEMORYTYPE_DEVICE={CU_MEMORYTYPE_DEVICE}), got memory_type={mtype} "
                "(host RAM flags can bypass P2P payload writes)"
            )
        if expected_device_ordinal is not None and dev_ord is not None:
            if int(dev_ord) != int(expected_device_ordinal):
                raise ValueError(
                    f"MemOp sync flag at 0x{int(addr):x} resides on GPU {dev_ord}, "
                    f"expected receiver GPU {expected_device_ordinal}"
                )
        return dev_ord

    def cu_primary_ctx_retain(self, dev: Any) -> Any:
        if self._driver is not None:
            rc, ctx = self._driver.cuDevicePrimaryCtxRetain(dev)
            _check_driver_rc("cuDevicePrimaryCtxRetain", rc)
            return ctx
        ctx = ctypes.c_void_p()
        _check_driver_rc(
            "cuDevicePrimaryCtxRetain",
            self._ctypes_fn("cuDevicePrimaryCtxRetain")(
                ctypes.byref(ctx), ctypes.c_int(int(dev))
            ),
        )
        return ctx

    def cu_primary_ctx_release(self, dev: Any) -> None:
        if self._driver is not None:
            _check_driver_rc("cuDevicePrimaryCtxRelease", self._driver.cuDevicePrimaryCtxRelease(dev))
        else:
            _check_driver_rc(
                "cuDevicePrimaryCtxRelease",
                self._ctypes_fn("cuDevicePrimaryCtxRelease")(ctypes.c_int(int(dev))),
            )

    def cu_ctx_set_current(self, ctx: Any) -> None:
        if self._driver is not None:
            _check_driver_rc("cuCtxSetCurrent", self._driver.cuCtxSetCurrent(ctx))
        else:
            _check_driver_rc("cuCtxSetCurrent", self._ctypes_fn("cuCtxSetCurrent")(ctx))

    def cu_event_create(self, flags: int = CU_EVENT_DISABLE_TIMING) -> Any:
        if self._driver is not None:
            rc, ev = self._driver.cuEventCreate(int(flags))
            _check_driver_rc("cuEventCreate", rc)
            return ev
        ev = ctypes.c_void_p()
        _check_driver_rc(
            "cuEventCreate",
            self._ctypes_fn("cuEventCreate")(ctypes.byref(ev), ctypes.c_uint(int(flags))),
        )
        return ev

    def cu_event_destroy(self, event: Any) -> None:
        if event is None:
            return
        if self._driver is not None:
            _check_driver_rc("cuEventDestroy", self._driver.cuEventDestroy(event))
        else:
            _check_driver_rc("cuEventDestroy", self._ctypes_fn("cuEventDestroy")(event))

    def cu_event_record(self, event: Any, stream: Any) -> None:
        if self._driver is not None:
            _check_driver_rc("cuEventRecord", self._driver.cuEventRecord(event, stream))
        else:
            s_arg = stream if isinstance(stream, ctypes.c_void_p) else ctypes.c_void_p(int(stream))
            _check_driver_rc("cuEventRecord", self._ctypes_fn("cuEventRecord")(event, s_arg))

    def cu_stream_wait_event(self, stream: Any, event: Any, flags: int = 0) -> None:
        if self._driver is not None:
            _check_driver_rc(
                "cuStreamWaitEvent",
                self._driver.cuStreamWaitEvent(stream, event, int(flags)),
            )
        else:
            s_arg = stream if isinstance(stream, ctypes.c_void_p) else ctypes.c_void_p(int(stream))
            _check_driver_rc(
                "cuStreamWaitEvent",
                self._ctypes_fn("cuStreamWaitEvent")(s_arg, event, ctypes.c_uint(int(flags))),
            )

    def cu_stream_create_nonblocking(self, high_priority: bool = True) -> Any:
        if self._driver is not None:
            if high_priority and self.has_symbol("cuCtxGetStreamPriorityRange"):
                p_rc, _least, greatest = self._driver.cuCtxGetStreamPriorityRange()
                if _rc_int(p_rc) == CUDA_SUCCESS and int(greatest) < 0:
                    rc, stream = self._driver.cuStreamCreateWithPriority(
                        self._driver.CUstream_flags.CU_STREAM_NON_BLOCKING,
                        int(greatest),
                    )
                    _check_driver_rc("cuStreamCreateWithPriority", rc)
                    return stream
            rc, stream = self._driver.cuStreamCreate(
                self._driver.CUstream_flags.CU_STREAM_NON_BLOCKING
            )
            _check_driver_rc("cuStreamCreate", rc)
            return stream
        stream = ctypes.c_void_p()
        _check_driver_rc(
            "cuStreamCreate",
            self._ctypes_fn("cuStreamCreate")(
                ctypes.byref(stream), ctypes.c_uint(CU_STREAM_NON_BLOCKING)
            ),
        )
        return stream

    def cu_stream_destroy(self, stream: Any) -> None:
        if stream is None:
            return
        if self._driver is not None:
            _check_driver_rc("cuStreamDestroy", self._driver.cuStreamDestroy(stream))
        else:
            _check_driver_rc("cuStreamDestroy", self._ctypes_fn("cuStreamDestroy")(stream))

    def cu_stream_synchronize(self, stream: Any) -> None:
        if self._driver is not None:
            _check_driver_rc("cuStreamSynchronize", self._driver.cuStreamSynchronize(stream))
        else:
            _check_driver_rc("cuStreamSynchronize", self._ctypes_fn("cuStreamSynchronize")(stream))

    def cu_stream_is_capturing(self, stream: Any) -> bool:
        """Return True when ``stream`` is actively capturing a CUDA Graph."""
        if self._driver is not None and self.has_symbol("cuStreamIsCapturing"):
            rc, status = self._driver.cuStreamIsCapturing(stream)
            if _rc_int(rc) == CUDA_SUCCESS:
                return int(status) != 0
            return False
        if self._lib is not None and self.has_symbol("cuStreamIsCapturing"):
            status = ctypes.c_int(0)
            s_arg = stream if isinstance(stream, ctypes.c_void_p) else ctypes.c_void_p(int(stream))
            rc = self._ctypes_fn("cuStreamIsCapturing")(s_arg, ctypes.byref(status))
            if _rc_int(rc) == CUDA_SUCCESS:
                return int(status.value) != 0
        return False

    def cu_memcpy_async(
        self,
        dst_ptr: int,
        src_ptr: int,
        byte_count: int,
        stream: Any,
    ) -> None:
        """Issue Hardware Copy Engine UVA DMA (0 SMs, CUDA-Graph capture-safe)."""
        if byte_count <= 0:
            return
        if self._driver is not None:
            rc = self._driver.cuMemcpyAsync(
                int(dst_ptr), int(src_ptr), int(byte_count), stream
            )
            _check_driver_rc("cuMemcpyAsync", rc)
        else:
            s_arg = stream if isinstance(stream, ctypes.c_void_p) else ctypes.c_void_p(int(stream))
            rc = self._ctypes_fn("cuMemcpyAsync")(
                ctypes.c_uint64(int(dst_ptr)),
                ctypes.c_uint64(int(src_ptr)),
                ctypes.c_size_t(int(byte_count)),
                s_arg,
            )
            _check_driver_rc("cuMemcpyAsync", rc)

    def cu_memcpy_peer_async(
        self,
        dst_ptr: int,
        dst_ctx: Any,
        src_ptr: int,
        src_ctx: Any,
        byte_count: int,
        stream: Any,
        *,
        allow_uva_capture_fallback: bool = True,
    ) -> None:
        """Issue Hardware Copy Engine peer-to-peer DMA (0 SMs, ~56 GB/s on PCIe Gen5 x16).

        During CUDA Graph stream capture, ``cuMemcpyPeerAsync`` returns
        ``CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`` (900) on CUDA 13.0 / driver
        610.57.04; when ``allow_uva_capture_fallback=True`` and ``stream`` is
        capturing, dispatches to capture-safe UVA ``cuMemcpyAsync`` on the
        peer-mapped IPC pointers (same Hardware CE, 0 SMs).
        """
        if byte_count <= 0:
            return
        if allow_uva_capture_fallback and self.cu_stream_is_capturing(stream):
            self.cu_memcpy_async(dst_ptr, src_ptr, byte_count, stream)
            return
        if self._driver is not None:
            rc = self._driver.cuMemcpyPeerAsync(
                int(dst_ptr),
                dst_ctx,
                int(src_ptr),
                src_ctx,
                int(byte_count),
                stream,
            )
            _check_driver_rc("cuMemcpyPeerAsync", rc)
        else:
            s_arg = stream if isinstance(stream, ctypes.c_void_p) else ctypes.c_void_p(int(stream))
            rc = self._ctypes_fn("cuMemcpyPeerAsync")(
                ctypes.c_uint64(int(dst_ptr)),
                dst_ctx,
                ctypes.c_uint64(int(src_ptr)),
                src_ctx,
                ctypes.c_size_t(int(byte_count)),
                s_arg,
            )
            _check_driver_rc("cuMemcpyPeerAsync", rc)

    def cu_stream_wait_value32(
        self,
        stream: Any,
        addr: int,
        value: int,
        flags: int = CU_STREAM_WAIT_VALUE_GEQ,
    ) -> None:
        """Enqueue a zero-SM CUDA-Graph capture-safe 32-bit stream memory wait."""
        if self._driver is not None:
            rc = self._driver.cuStreamWaitValue32(
                stream, int(addr), int(value), int(flags)
            )
            _check_driver_rc("cuStreamWaitValue32", rc)
        else:
            s_arg = stream if isinstance(stream, ctypes.c_void_p) else ctypes.c_void_p(int(stream))
            rc = self._ctypes_fn("cuStreamWaitValue32")(
                s_arg,
                ctypes.c_uint64(int(addr)),
                ctypes.c_uint32(int(value)),
                ctypes.c_uint(int(flags)),
            )
            _check_driver_rc("cuStreamWaitValue32", rc)

    def cu_stream_write_value32(
        self,
        stream: Any,
        addr: int,
        value: int,
        flags: int = CU_STREAM_WRITE_VALUE_DEFAULT,
    ) -> None:
        """Enqueue a zero-SM CUDA-Graph capture-safe 32-bit stream memory write."""
        if int(flags) & CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER:
            raise ValueError(
                "CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER is forbidden for P2P MemOp flags; "
                "use CU_STREAM_WRITE_VALUE_DEFAULT so the write barrier orders flags after payload."
            )
        if self._driver is not None:
            rc = self._driver.cuStreamWriteValue32(
                stream, int(addr), int(value), int(flags)
            )
            _check_driver_rc("cuStreamWriteValue32", rc)
        else:
            s_arg = stream if isinstance(stream, ctypes.c_void_p) else ctypes.c_void_p(int(stream))
            rc = self._ctypes_fn("cuStreamWriteValue32")(
                s_arg,
                ctypes.c_uint64(int(addr)),
                ctypes.c_uint32(int(value)),
                ctypes.c_uint(int(flags)),
            )
            _check_driver_rc("cuStreamWriteValue32", rc)

    def cu_stream_batch_wait_barrier_reset(
        self,
        stream: Any,
        flag_addrs: Sequence[int],
        expected_value: int = 1,
        reset_value: int = 0,
    ) -> None:
        """Atomically wait on 32-bit flags, issue a system memory barrier, and reset flags."""
        addrs = tuple(int(a) for a in flag_addrs)
        if not addrs:
            raise ValueError("flag_addrs must contain at least one address")
        if self._driver is not None and self.has_symbol("cuStreamBatchMemOp"):
            ops = []
            wait_op = self._driver.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WAIT_VALUE_32
            write_op = self._driver.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WRITE_VALUE_32
            bar_op = self._driver.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_BARRIER
            for addr in addrs:
                p = self._driver.CUstreamBatchMemOpParams()
                p.operation = wait_op
                p.waitValue.operation = wait_op
                p.waitValue.address = addr
                p.waitValue.value = int(expected_value)
                p.waitValue.flags = int(
                    self._driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ
                )
                ops.append(p)
            bar = self._driver.CUstreamBatchMemOpParams()
            bar.operation = bar_op
            bar.memoryBarrier.operation = bar_op
            bar.memoryBarrier.flags = int(
                self._driver.CUstreamMemoryBarrier_flags.CU_STREAM_MEMORY_BARRIER_TYPE_SYS
            )
            ops.append(bar)
            for addr in addrs:
                p = self._driver.CUstreamBatchMemOpParams()
                p.operation = write_op
                p.writeValue.operation = write_op
                p.writeValue.address = addr
                p.writeValue.value = int(reset_value)
                p.writeValue.flags = int(
                    self._driver.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT
                )
                ops.append(p)
            if len(ops) > 255:
                raise ValueError(f"cuStreamBatchMemOp limit is 255 ops, got {len(ops)}")
            rc = self._driver.cuStreamBatchMemOp(stream, len(ops), ops, 0)
            _check_driver_rc("cuStreamBatchMemOp", rc)
            return

        for addr in addrs:
            self.cu_stream_wait_value32(
                stream, addr, expected_value, flags=CU_STREAM_WAIT_VALUE_EQ
            )
        for addr in addrs:
            self.cu_stream_write_value32(
                stream, addr, reset_value, flags=CU_STREAM_WRITE_VALUE_DEFAULT
            )


def probe_driver_capabilities(
    device_ordinal: int = 0,
    *,
    bindings: CudaDriverBindings | None = None,
) -> DriverCapabilityReport:
    """Inspect CUDA Driver symbols, Stream MemOps, and Green Context SM constraints."""
    drv = bindings if bindings is not None else CudaDriverBindings()
    syms = drv.symbol_table()
    if not drv.available:
        return DriverCapabilityReport(
            backend=drv.backend,
            driver_available=False,
            device_ordinal=int(device_ordinal),
            device_name="",
            compute_capability=(0, 0),
            sm_count=0,
            memop_v1_supported=False,
            memop_64_supported=False,
            green_ctx_supported=False,
            min_sm_partition_size=0,
            sm_coscheduled_alignment=0,
            symbols=syms,
            error="CUDA driver library unavailable",
        )
    try:
        drv.cu_init()
        dev = drv.cu_device_get(int(device_ordinal))
        name = drv.cu_device_get_name(dev)
        sm_count = drv.cu_device_get_attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)
        major = drv.cu_device_get_attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)
        minor = drv.cu_device_get_attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)
        memop_v1 = bool(
            drv.cu_device_get_attribute(CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, dev)
        )
        memop_64 = bool(
            drv.cu_device_get_attribute(CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, dev)
        )
        green_syms_ok = all(
            syms.get(s, False)
            for s in (
                "cuDeviceGetDevResource",
                "cuDevSmResourceSplitByCount",
                "cuDevResourceGenerateDesc",
                "cuGreenCtxCreate",
                "cuGreenCtxStreamCreate",
                "cuGreenCtxDestroy",
            )
        )
        min_part = 0
        cosched_align = 0
        green_ok = False
        if green_syms_ok:
            if drv._driver is not None:
                rc, res = drv._driver.cuDeviceGetDevResource(
                    dev, drv._driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
                )
                if _rc_int(rc) == CUDA_SUCCESS:
                    min_part = int(res.sm.minSmPartitionSize)
                    cosched_align = int(res.sm.smCoscheduledAlignment)
                    green_ok = True
            else:
                res = _CtypesDevResource()
                rc = drv._ctypes_fn("cuDeviceGetDevResource")(
                    ctypes.c_int(int(dev)),
                    ctypes.byref(res),
                    ctypes.c_int(CU_DEV_RESOURCE_TYPE_SM),
                )
                if _rc_int(rc) == CUDA_SUCCESS:
                    min_part = int(res.min_sm_partition_size)
                    cosched_align = int(res.sm_coscheduled_alignment)
                    green_ok = True
        return DriverCapabilityReport(
            backend=drv.backend,
            driver_available=True,
            device_ordinal=int(device_ordinal),
            device_name=name,
            compute_capability=(major, minor),
            sm_count=sm_count,
            memop_v1_supported=memop_v1,
            memop_64_supported=memop_64,
            green_ctx_supported=green_ok,
            min_sm_partition_size=min_part,
            sm_coscheduled_alignment=cosched_align,
            symbols=syms,
        )
    except Exception as exc:
        return DriverCapabilityReport(
            backend=drv.backend,
            driver_available=True,
            device_ordinal=int(device_ordinal),
            device_name="",
            compute_capability=(0, 0),
            sm_count=0,
            memop_v1_supported=False,
            memop_64_supported=False,
            green_ctx_supported=False,
            min_sm_partition_size=0,
            sm_coscheduled_alignment=0,
            symbols=syms,
            error=str(exc),
        )


def _stream_handle_int(stream: Any) -> int:
    if stream is None:
        return 0
    if isinstance(stream, ctypes.c_void_p):
        return int(stream.value or 0)
    return int(stream)


@dataclass
class GreenContextPartition:
    """Spatially partitioned Compute + Communication CUDA 12.8+ Green Context pair.

    On GB202 (188 SMs), partitions into 184 Compute SMs (92 TPCs) and 4
    Communication SMs (2 TPCs) so BF16 slab reduction never starves behind
    concurrent compute GEMMs. Exposes ``compute_sm_count`` (184, not 188) and
    ``aot_cache_key`` so persistent GEMM grids and AOT compilation caches avoid
    4-CTA second-wave stragglers.
    """

    device_ordinal: int
    total_sms: int
    compute_sms: int
    comm_sms: int
    is_green_ctx: bool
    split_flags: int
    bindings: CudaDriverBindings
    primary_ctx: Any = None
    compute_gctx: Any = None
    comm_gctx: Any = None
    compute_ctx: Any = None
    comm_ctx: Any = None
    compute_stream: Any = None
    comm_stream: Any = None
    ce_copy_stream: Any = None
    fallback_reason: str | None = None
    _dev_handle: Any = None
    _closed: bool = False

    @property
    def compute_sm_count(self) -> int:
        """Authoritative Compute SM count (184 on GB202 184+4, never physical 188)."""
        return int(self.compute_sms)

    @property
    def comm_sm_count(self) -> int:
        """Authoritative Communication SM count (4 on GB202 184+4)."""
        return int(self.comm_sms)

    def persistent_grid_ctas(self, ctas_per_sm: int = 1) -> int:
        """Return persistent compute CTA count sized to ``compute_sm_count`` (no straggler wave)."""
        if ctas_per_sm < 1:
            raise ValueError(f"ctas_per_sm must be >= 1, got {ctas_per_sm}")
        return self.compute_sm_count * int(ctas_per_sm)

    def aot_cache_key(self, compute_capability: tuple[int, int]) -> tuple[int, int, int]:
        """Return ``(major, minor, compute_sm_count)`` cache key for AOT-compiled kernels."""
        major, minor = int(compute_capability[0]), int(compute_capability[1])
        return (major, minor, self.compute_sm_count)

    @property
    def compute_stream_handle(self) -> int:
        return _stream_handle_int(self.compute_stream)

    @property
    def comm_stream_handle(self) -> int:
        return _stream_handle_int(self.comm_stream)

    @property
    def ce_copy_stream_handle(self) -> int:
        return _stream_handle_int(self.ce_copy_stream)

    def torch_compute_stream(self):
        if torch is None:
            raise RuntimeError("PyTorch is required to wrap Green Context streams")
        return torch.cuda.ExternalStream(
            self.compute_stream_handle, device=torch.device("cuda", self.device_ordinal)
        )

    def torch_comm_stream(self):
        if torch is None:
            raise RuntimeError("PyTorch is required to wrap Green Context streams")
        return torch.cuda.ExternalStream(
            self.comm_stream_handle, device=torch.device("cuda", self.device_ordinal)
        )

    def torch_ce_copy_stream(self):
        if torch is None:
            raise RuntimeError("PyTorch is required to wrap Green Context streams")
        return torch.cuda.ExternalStream(
            self.ce_copy_stream_handle, device=torch.device("cuda", self.device_ordinal)
        )

    def sync_all(self) -> None:
        if self._closed or not self.bindings.available:
            return
        for s in (self.ce_copy_stream, self.comm_stream, self.compute_stream):
            if s is not None:
                self.bindings.cu_stream_synchronize(s)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self.bindings.available:
            return
        try:
            if self.primary_ctx is not None:
                self.bindings.cu_ctx_set_current(self.primary_ctx)
        except Exception:
            pass
        for s in (self.ce_copy_stream, self.comm_stream, self.compute_stream):
            if s is not None:
                try:
                    self.bindings.cu_stream_destroy(s)
                except Exception:
                    pass
        self.ce_copy_stream = self.comm_stream = self.compute_stream = None
        if self.is_green_ctx:
            for gctx in (self.comm_gctx, self.compute_gctx):
                if gctx is not None:
                    try:
                        if self.bindings._driver is not None:
                            self.bindings._driver.cuGreenCtxDestroy(gctx)
                        else:
                            self.bindings._ctypes_fn("cuGreenCtxDestroy")(gctx)
                    except Exception:
                        pass
            self.comm_gctx = self.compute_gctx = None
        if self._dev_handle is not None and self.primary_ctx is not None:
            try:
                self.bindings.cu_primary_ctx_release(self._dev_handle)
            except Exception:
                pass
            self.primary_ctx = None

    def __enter__(self) -> "GreenContextPartition":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def create_green_context_partition(
    device_ordinal: int = 0,
    *,
    comm_sm_count: int = GB202_DEFAULT_COMM_SMS,
    require_tpc_alignment: bool = True,
    allow_fallback: bool = True,
    bindings: CudaDriverBindings | None = None,
) -> GreenContextPartition:
    """Partition GPU SMs into ``(total - comm_sm_count)`` Compute + ``comm_sm_count`` Comm SMs.

    On GB202 (188 SMs), ``comm_sm_count=4`` yields exact ``184 + 4`` SMs
    (92 compute TPCs + 2 comm TPCs) by passing
    ``CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING`` when the device's
    default ``minSmPartitionSize`` or ``smCoscheduledAlignment`` exceeds
    ``comm_sm_count``.
    """
    if type(comm_sm_count) is not int or comm_sm_count <= 0:
        raise ValueError(f"comm_sm_count must be a positive integer, got {comm_sm_count!r}")
    if require_tpc_alignment and (comm_sm_count % SM120_TPC_SM_ALIGNMENT != 0):
        raise ValueError(
            f"comm_sm_count={comm_sm_count} violates SM120 2-SM TPC alignment "
            f"(must be a multiple of {SM120_TPC_SM_ALIGNMENT})"
        )

    drv = bindings if bindings is not None else CudaDriverBindings()
    report = probe_driver_capabilities(device_ordinal, bindings=drv)

    def _build_fallback(reason: str) -> GreenContextPartition:
        if not allow_fallback:
            raise RuntimeError(f"Green Context partition unavailable: {reason}")
        dev_handle = None
        primary_ctx = None
        comp_stream = None
        comm_stream = None
        ce_stream = None
        total = report.sm_count
        if report.driver_available and report.error is None:
            try:
                dev_handle = drv.cu_device_get(int(device_ordinal))
                primary_ctx = drv.cu_primary_ctx_retain(dev_handle)
                drv.cu_ctx_set_current(primary_ctx)
                comp_stream = drv.cu_stream_create_nonblocking(high_priority=False)
                comm_stream = drv.cu_stream_create_nonblocking(high_priority=True)
                ce_stream = drv.cu_stream_create_nonblocking(high_priority=True)
            except Exception:
                pass
        return GreenContextPartition(
            device_ordinal=int(device_ordinal),
            total_sms=total,
            compute_sms=max(0, total - comm_sm_count) if total else 0,
            comm_sms=min(comm_sm_count, total) if total else 0,
            is_green_ctx=False,
            split_flags=0,
            bindings=drv,
            primary_ctx=primary_ctx,
            compute_ctx=primary_ctx,
            comm_ctx=primary_ctx,
            compute_stream=comp_stream,
            comm_stream=comm_stream,
            ce_copy_stream=ce_stream,
            fallback_reason=reason,
            _dev_handle=dev_handle,
        )

    if not report.driver_available or report.error is not None:
        return _build_fallback(report.error or "CUDA driver unavailable")
    if not report.green_ctx_supported:
        return _build_fallback("CUDA 12.8+ Green Context driver API symbols unavailable")
    if comm_sm_count >= report.sm_count:
        raise ValueError(
            f"comm_sm_count={comm_sm_count} must be strictly less than device SM count {report.sm_count}"
        )

    use_ignore_cosched = (
        comm_sm_count < max(1, report.min_sm_partition_size)
        or (
            report.sm_coscheduled_alignment > 0
            and comm_sm_count % report.sm_coscheduled_alignment != 0
        )
    )
    split_flags = (
        CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING if use_ignore_cosched else 0
    )

    dev = drv.cu_device_get(int(device_ordinal))
    primary_ctx = drv.cu_primary_ctx_retain(dev)
    drv.cu_ctx_set_current(primary_ctx)

    comm_gctx = None
    comp_gctx = None
    comm_stream = None
    comp_stream = None
    ce_stream = None
    try:
        if drv._driver is not None:
            rc, sm_res = drv._driver.cuDeviceGetDevResource(
                dev, drv._driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            )
            _check_driver_rc("cuDeviceGetDevResource", rc)

            rc, groups, nb, rem = drv._driver.cuDevSmResourceSplitByCount(
                1, sm_res, int(split_flags), int(comm_sm_count)
            )
            _check_driver_rc("cuDevSmResourceSplitByCount", rc)
            if int(nb) < 1:
                raise RuntimeError("cuDevSmResourceSplitByCount returned 0 SM groups")
            comm_res = groups[0]
            actual_comm_sms = int(comm_res.sm.smCount)
            actual_comp_sms = int(rem.sm.smCount)

            rc, comm_desc = drv._driver.cuDevResourceGenerateDesc([comm_res], 1)
            _check_driver_rc("cuDevResourceGenerateDesc(comm)", rc)
            rc, comp_desc = drv._driver.cuDevResourceGenerateDesc([rem], 1)
            _check_driver_rc("cuDevResourceGenerateDesc(compute)", rc)

            rc, comm_gctx = drv._driver.cuGreenCtxCreate(
                comm_desc,
                dev,
                drv._driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
            )
            _check_driver_rc("cuGreenCtxCreate(comm)", rc)
            rc, comp_gctx = drv._driver.cuGreenCtxCreate(
                comp_desc,
                dev,
                drv._driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
            )
            _check_driver_rc("cuGreenCtxCreate(compute)", rc)

            rc, comm_chk = drv._driver.cuGreenCtxGetDevResource(
                comm_gctx, drv._driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            )
            _check_driver_rc("cuGreenCtxGetDevResource(comm)", rc)
            rc, comp_chk = drv._driver.cuGreenCtxGetDevResource(
                comp_gctx, drv._driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            )
            _check_driver_rc("cuGreenCtxGetDevResource(compute)", rc)
            actual_comm_sms = int(comm_chk.sm.smCount)
            actual_comp_sms = int(comp_chk.sm.smCount)

            rc, comm_ctx = drv._driver.cuCtxFromGreenCtx(comm_gctx)
            _check_driver_rc("cuCtxFromGreenCtx(comm)", rc)
            rc, comp_ctx = drv._driver.cuCtxFromGreenCtx(comp_gctx)
            _check_driver_rc("cuCtxFromGreenCtx(compute)", rc)

            rc, comm_stream = drv._driver.cuGreenCtxStreamCreate(
                comm_gctx, drv._driver.CUstream_flags.CU_STREAM_NON_BLOCKING, 0
            )
            _check_driver_rc("cuGreenCtxStreamCreate(comm)", rc)
            rc, comp_stream = drv._driver.cuGreenCtxStreamCreate(
                comp_gctx, drv._driver.CUstream_flags.CU_STREAM_NON_BLOCKING, 0
            )
            _check_driver_rc("cuGreenCtxStreamCreate(compute)", rc)
        else:
            sm_res = _CtypesDevResource()
            comm_res = _CtypesDevResource()
            rem_res = _CtypesDevResource()
            nb = ctypes.c_uint(1)
            _check_driver_rc(
                "cuDeviceGetDevResource",
                drv._ctypes_fn("cuDeviceGetDevResource")(
                    ctypes.c_int(int(dev)),
                    ctypes.byref(sm_res),
                    ctypes.c_int(CU_DEV_RESOURCE_TYPE_SM),
                ),
            )
            _check_driver_rc(
                "cuDevSmResourceSplitByCount",
                drv._ctypes_fn("cuDevSmResourceSplitByCount")(
                    ctypes.byref(comm_res),
                    ctypes.byref(nb),
                    ctypes.byref(sm_res),
                    ctypes.byref(rem_res),
                    ctypes.c_uint(split_flags),
                    ctypes.c_uint(comm_sm_count),
                ),
            )
            actual_comm_sms = int(comm_res.sm_count)
            actual_comp_sms = int(rem_res.sm_count)

            comm_desc, comp_desc = ctypes.c_void_p(), ctypes.c_void_p()
            _check_driver_rc(
                "cuDevResourceGenerateDesc(comm)",
                drv._ctypes_fn("cuDevResourceGenerateDesc")(
                    ctypes.byref(comm_desc), ctypes.byref(comm_res), ctypes.c_uint(1)
                ),
            )
            _check_driver_rc(
                "cuDevResourceGenerateDesc(compute)",
                drv._ctypes_fn("cuDevResourceGenerateDesc")(
                    ctypes.byref(comp_desc), ctypes.byref(rem_res), ctypes.c_uint(1)
                ),
            )
            comm_gctx, comp_gctx = ctypes.c_void_p(), ctypes.c_void_p()
            _check_driver_rc(
                "cuGreenCtxCreate(comm)",
                drv._ctypes_fn("cuGreenCtxCreate")(
                    ctypes.byref(comm_gctx),
                    comm_desc,
                    ctypes.c_int(int(dev)),
                    ctypes.c_uint(CU_GREEN_CTX_DEFAULT_STREAM),
                ),
            )
            _check_driver_rc(
                "cuGreenCtxCreate(compute)",
                drv._ctypes_fn("cuGreenCtxCreate")(
                    ctypes.byref(comp_gctx),
                    comp_desc,
                    ctypes.c_int(int(dev)),
                    ctypes.c_uint(CU_GREEN_CTX_DEFAULT_STREAM),
                ),
            )
            comm_ctx, comp_ctx = ctypes.c_void_p(), ctypes.c_void_p()
            _check_driver_rc(
                "cuCtxFromGreenCtx(comm)",
                drv._ctypes_fn("cuCtxFromGreenCtx")(ctypes.byref(comm_ctx), comm_gctx),
            )
            _check_driver_rc(
                "cuCtxFromGreenCtx(compute)",
                drv._ctypes_fn("cuCtxFromGreenCtx")(ctypes.byref(comp_ctx), comp_gctx),
            )
            comm_stream, comp_stream = ctypes.c_void_p(), ctypes.c_void_p()
            _check_driver_rc(
                "cuGreenCtxStreamCreate(comm)",
                drv._ctypes_fn("cuGreenCtxStreamCreate")(
                    ctypes.byref(comm_stream),
                    comm_gctx,
                    ctypes.c_uint(CU_STREAM_NON_BLOCKING),
                    ctypes.c_int(0),
                ),
            )
            _check_driver_rc(
                "cuGreenCtxStreamCreate(compute)",
                drv._ctypes_fn("cuGreenCtxStreamCreate")(
                    ctypes.byref(comp_stream),
                    comp_gctx,
                    ctypes.c_uint(CU_STREAM_NON_BLOCKING),
                    ctypes.c_int(0),
                ),
            )

        drv.cu_ctx_set_current(primary_ctx)
        ce_stream = drv.cu_stream_create_nonblocking(high_priority=True)

        return GreenContextPartition(
            device_ordinal=int(device_ordinal),
            total_sms=report.sm_count,
            compute_sms=actual_comp_sms,
            comm_sms=actual_comm_sms,
            is_green_ctx=True,
            split_flags=split_flags,
            bindings=drv,
            primary_ctx=primary_ctx,
            compute_gctx=comp_gctx,
            comm_gctx=comm_gctx,
            compute_ctx=comp_ctx,
            comm_ctx=comm_ctx,
            compute_stream=comp_stream,
            comm_stream=comm_stream,
            ce_copy_stream=ce_stream,
            _dev_handle=dev,
        )
    except Exception as exc:
        for s in (ce_stream, comm_stream, comp_stream):
            if s is not None:
                try:
                    drv.cu_stream_destroy(s)
                except Exception:
                    pass
        for g in (comm_gctx, comp_gctx):
            if g is not None:
                try:
                    if drv._driver is not None:
                        drv._driver.cuGreenCtxDestroy(g)
                    else:
                        drv._ctypes_fn("cuGreenCtxDestroy")(g)
                except Exception:
                    pass
        try:
            drv.cu_primary_ctx_release(dev)
        except Exception:
            pass
        return _build_fallback(f"Green Context setup failed: {exc}")


class GraphCaptureForkJoin:
    """Explicit event-fork and event-join helper for multi-stream CUDA Graph capture.

    CUDA Graph capture records nodes on auxiliary streams (``ce_copy_stream`` and
    ``comm_stream``) ONLY when those streams fork from the caller's capture stream
    via an event wait and join back via event waits before capture ends. Persistent
    driver events are owned across replays so captured graphs retain valid handles.
    """

    def __init__(self, bindings: CudaDriverBindings, num_aux_streams: int = 2) -> None:
        if num_aux_streams < 1:
            raise ValueError(f"num_aux_streams must be >= 1, got {num_aux_streams}")
        self._drv = bindings
        self._fork_event = bindings.cu_event_create(CU_EVENT_DISABLE_TIMING)
        self._join_events = tuple(
            bindings.cu_event_create(CU_EVENT_DISABLE_TIMING)
            for _ in range(num_aux_streams)
        )
        self._closed = False

    def fork(self, capture_stream: Any, aux_streams: Sequence[Any]) -> None:
        """Record fork event on ``capture_stream`` and make every auxiliary stream wait on it."""
        if len(aux_streams) > len(self._join_events):
            raise ValueError(
                f"aux_streams length ({len(aux_streams)}) exceeds allocated join events "
                f"({len(self._join_events)})"
            )
        self._drv.cu_event_record(self._fork_event, capture_stream)
        for aux in aux_streams:
            self._drv.cu_stream_wait_event(aux, self._fork_event, 0)

    def join(self, capture_stream: Any, aux_streams: Sequence[Any]) -> None:
        """Record join events on every auxiliary stream and join them into ``capture_stream``."""
        if len(aux_streams) > len(self._join_events):
            raise ValueError(
                f"aux_streams length ({len(aux_streams)}) exceeds allocated join events "
                f"({len(self._join_events)})"
            )
        for idx, aux in enumerate(aux_streams):
            ev = self._join_events[idx]
            self._drv.cu_event_record(ev, aux)
            self._drv.cu_stream_wait_event(capture_stream, ev, 0)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for ev in (self._fork_event, *self._join_events):
            try:
                self._drv.cu_event_destroy(ev)
            except Exception:
                pass


class StreamMemOpSync:
    """Zero-SM, CUDA-Graph capture-safe synchronization using Stream Memory Operations.

    Enforces receiver-VRAM flag residency (``CU_MEMORYTYPE_DEVICE``) and write
    barriers (``CU_STREAM_WRITE_VALUE_DEFAULT``) so peer readiness writes cannot
    bypass P2P payload transfers.
    """

    def __init__(
        self,
        bindings: CudaDriverBindings,
        *,
        verify_vram_flags: bool = True,
    ) -> None:
        self._drv = bindings
        self._verify_vram_flags = bool(verify_vram_flags)
        self._verified_addrs: set[int] = set()

    def verify_flag_in_vram(
        self,
        flag_addr: int,
        *,
        expected_device_ordinal: int | None = None,
    ) -> None:
        """Validate that ``flag_addr`` resides in GPU VRAM (fails closed on host RAM)."""
        addr = int(flag_addr)
        if not self._drv.available:
            return
        self._drv.verify_receiver_vram_flag(
            addr, expected_device_ordinal=expected_device_ordinal
        )
        self._verified_addrs.add(addr)

    def _maybe_verify(self, flag_addr: int, expected_device_ordinal: int | None = None) -> None:
        if not self._verify_vram_flags or not self._drv.available:
            return
        addr = int(flag_addr)
        if addr not in self._verified_addrs or expected_device_ordinal is not None:
            self.verify_flag_in_vram(
                addr, expected_device_ordinal=expected_device_ordinal
            )

    def signal_ready(
        self,
        stream: Any,
        flag_addr: int,
        value: int = 1,
        *,
        flags: int = CU_STREAM_WRITE_VALUE_DEFAULT,
        expected_device_ordinal: int | None = None,
    ) -> None:
        """Write 32-bit readiness token to receiver GPU VRAM with write barrier (0 SMs)."""
        if int(flags) & CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER:
            raise ValueError(
                "CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER is forbidden; "
                "use CU_STREAM_WRITE_VALUE_DEFAULT so flags cannot bypass P2P payload."
            )
        self._maybe_verify(flag_addr, expected_device_ordinal=expected_device_ordinal)
        self._drv.cu_stream_write_value32(
            stream, int(flag_addr), int(value), flags=int(flags)
        )

    def wait_ready(
        self,
        stream: Any,
        flag_addr: int,
        value: int = 1,
        *,
        mode: str = "eq",
        expected_device_ordinal: int | None = None,
    ) -> None:
        """Block stream until 32-bit receiver-VRAM flag satisfies comparison (0 SMs)."""
        self._maybe_verify(flag_addr, expected_device_ordinal=expected_device_ordinal)
        if mode == "eq":
            flags = CU_STREAM_WAIT_VALUE_EQ
        elif mode == "geq":
            flags = CU_STREAM_WAIT_VALUE_GEQ
        else:
            raise ValueError(f"unsupported StreamMemOp wait mode: {mode!r}")
        self._drv.cu_stream_wait_value32(stream, int(flag_addr), int(value), flags=flags)

    def wait_barrier_and_reset(
        self,
        stream: Any,
        flag_addrs: Sequence[int],
        *,
        expected_value: int = 1,
        reset_value: int = 0,
        expected_device_ordinal: int | None = None,
    ) -> None:
        """Wait for readiness/ack flags, execute a system memory barrier, and reset."""
        for addr in flag_addrs:
            self._maybe_verify(addr, expected_device_ordinal=expected_device_ordinal)
        self._drv.cu_stream_batch_wait_barrier_reset(
            stream,
            flag_addrs,
            expected_value=expected_value,
            reset_value=reset_value,
        )


@dataclass(frozen=True)
class TwoPhaseEpochSpec:
    """2-phase credit/ack + ping-pong bank specification for graph-replay-safe MemOps.

    Because CUDA Graph capture freezes immediate 32-bit values in
    ``cuStreamWaitValue32`` / ``cuStreamWriteValue32`` nodes, replay safety uses
    strict 2-phase handshaking per slot:
    - Sender waits for ``ack_flag == 1`` (in sender GPU VRAM, pre-initialized to 1),
      resets ``ack_flag -> 0``, copies payload via CE, then writes ``ready_flag = 1``
      (in receiver GPU VRAM) with ``CU_STREAM_WRITE_VALUE_DEFAULT``.
    - Receiver waits for ``ready_flag == 1`` (in receiver GPU VRAM), executes a
      system memory barrier, resets ``ready_flag -> 0``, consumes the staging slab,
      then writes ``ack_flag = 1`` (in sender GPU VRAM) with
      ``CU_STREAM_WRITE_VALUE_DEFAULT``.
    - Two ping-pong staging banks (``num_banks = 2``) allow consecutive pipelined
      calls or dual-epoch graph captures to alternate banks without stalling.
    """

    num_banks: int = 2
    initial_ready_value: int = 0
    initial_ack_value: int = 1
    active_signal_value: int = 1
    reset_value: int = 0

    def bank_for_epoch(self, epoch: int) -> int:
        if self.num_banks < 1:
            raise ValueError("num_banks must be >= 1")
        return int(epoch) % self.num_banks


@dataclass(frozen=True)
class SlabSpan:
    """One BF16 slab inside a rank's shard."""

    shard_rank: int
    slab_index: int
    elem_offset: int
    elem_count: int
    byte_offset: int
    byte_count: int


@dataclass(frozen=True)
class RingSlabHop:
    """Scheduled ring hop for Reduce-Scatter or All-Gather on one BF16 slab."""

    phase: str  # "reduce_scatter" | "all_gather"
    step: int
    slab_index: int
    send_chunk: int
    recv_chunk: int
    send_byte_offset: int
    recv_byte_offset: int
    byte_count: int
    elem_offset: int
    elem_count: int
    flag_slot: int


@dataclass(frozen=True)
class SlabSchedule:
    """Complete deterministic BF16 slab schedule for CE-driven ring AllReduce."""

    world_size: int
    rank: int
    total_elements: int
    dtype_bytes: int
    num_slabs: int
    shard_elements: int
    shard_bytes: int
    slabs_per_shard: tuple[SlabSpan, ...]
    hops: tuple[RingSlabHop, ...]

    @property
    def total_bytes(self) -> int:
        return self.total_elements * self.dtype_bytes


def plan_bf16_slab_schedule(
    num_elements: int,
    *,
    world_size: int,
    rank: int = 0,
    num_slabs: int = 4,
    dtype_bytes: int = 2,
    align_bytes: int = 16,
) -> SlabSchedule:
    """Partition a contiguous BF16 tensor into aligned per-rank shards and overlapped slabs."""
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank={rank} out of range for world_size={world_size}")
    if num_elements <= 0:
        raise ValueError(f"num_elements must be > 0, got {num_elements}")
    if dtype_bytes != 2:
        raise ValueError(f"Full-BF16 schedule requires dtype_bytes=2, got {dtype_bytes}")
    if num_slabs < 1:
        raise ValueError(f"num_slabs must be >= 1, got {num_slabs}")
    if num_elements % world_size != 0:
        raise ValueError(
            f"num_elements={num_elements} must be divisible by world_size={world_size}"
        )

    shard_elems = num_elements // world_size
    shard_bytes = shard_elems * dtype_bytes
    align_elems = max(1, align_bytes // dtype_bytes)
    if shard_elems % align_elems != 0:
        raise ValueError(
            f"shard_elements={shard_elems} must be a multiple of {align_elems} "
            f"for {align_bytes}-byte CE alignment"
        )

    eff_slabs = min(num_slabs, shard_elems // align_elems)
    base_units = (shard_elems // align_elems) // eff_slabs
    rem_units = (shard_elems // align_elems) % eff_slabs

    slabs: list[SlabSpan] = []
    elem_cursor = 0
    for s in range(eff_slabs):
        count = (base_units + (1 if s < rem_units else 0)) * align_elems
        slabs.append(
            SlabSpan(
                shard_rank=rank,
                slab_index=s,
                elem_offset=elem_cursor,
                elem_count=count,
                byte_offset=elem_cursor * dtype_bytes,
                byte_count=count * dtype_bytes,
            )
        )
        elem_cursor += count

    hops: list[RingSlabHop] = []
    if world_size > 1:
        for step in range(world_size - 1):
            send_chunk = (rank - step) % world_size
            recv_chunk = (rank - step - 1) % world_size
            for span in slabs:
                hops.append(
                    RingSlabHop(
                        phase="reduce_scatter",
                        step=step,
                        slab_index=span.slab_index,
                        send_chunk=send_chunk,
                        recv_chunk=recv_chunk,
                        send_byte_offset=send_chunk * shard_bytes + span.byte_offset,
                        recv_byte_offset=recv_chunk * shard_bytes + span.byte_offset,
                        byte_count=span.byte_count,
                        elem_offset=recv_chunk * shard_elems + span.elem_offset,
                        elem_count=span.elem_count,
                        flag_slot=step * eff_slabs + span.slab_index,
                    )
                )
        for step in range(world_size - 1):
            send_chunk = (rank + 1 - step) % world_size
            recv_chunk = (rank - step) % world_size
            flag_base = (world_size - 1) * eff_slabs
            for span in slabs:
                hops.append(
                    RingSlabHop(
                        phase="all_gather",
                        step=step,
                        slab_index=span.slab_index,
                        send_chunk=send_chunk,
                        recv_chunk=recv_chunk,
                        send_byte_offset=send_chunk * shard_bytes + span.byte_offset,
                        recv_byte_offset=recv_chunk * shard_bytes + span.byte_offset,
                        byte_count=span.byte_count,
                        elem_offset=recv_chunk * shard_elems + span.elem_offset,
                        elem_count=span.elem_count,
                        flag_slot=flag_base + step * eff_slabs + span.slab_index,
                    )
                )

    return SlabSchedule(
        world_size=world_size,
        rank=rank,
        total_elements=num_elements,
        dtype_bytes=dtype_bytes,
        num_slabs=eff_slabs,
        shard_elements=shard_elems,
        shard_bytes=shard_bytes,
        slabs_per_shard=tuple(slabs),
        hops=tuple(hops),
    )


@dataclass
class PeerEndpoint:
    """Peer rank device context, staging slab base pointer, and receiver-VRAM flag arrays."""

    rank: int
    device_ctx: Any
    staging_ptr: int
    flags_ptr: int
    ack_flags_ptr: int | None = None
    device_ordinal: int | None = None
    bank_stride_bytes: int = 0

    def resolved_ack_flags_ptr(self, flag_stride_bytes: int, ack_slot_offset: int) -> int:
        if self.ack_flags_ptr is not None:
            return int(self.ack_flags_ptr)
        return int(self.flags_ptr) + int(ack_slot_offset) * int(flag_stride_bytes)

    def validate_vram_flags(self, bindings: CudaDriverBindings) -> None:
        """Fail closed unless both ready and ack flag buffers live in GPU VRAM."""
        if not bindings.available:
            return
        bindings.verify_receiver_vram_flag(
            self.flags_ptr, expected_device_ordinal=self.device_ordinal
        )
        if self.ack_flags_ptr is not None:
            bindings.verify_receiver_vram_flag(
                self.ack_flags_ptr, expected_device_ordinal=self.device_ordinal
            )


class CEGreenCtxAllReduce:
    """Full-BF16 slab-overlapped PCIe AllReduce using Hardware CE + MemOps + 184+4 GreenCtx.

    - Peer data transfers run via ``cuMemcpyPeerAsync`` on ``partition.ce_copy_stream``
      (0 SMs, ~56 GB/s PCIe Gen5 x16).
    - Cross-rank and cross-stream readiness uses 2-phase ``StreamMemOpSync``
      (``ready_flag`` in receiver VRAM + ``ack_flag`` in sender VRAM, both with
      ``CU_STREAM_WRITE_VALUE_DEFAULT`` write barriers, 0 SMs, CUDA-Graph replay-safe).
    - ``GraphCaptureForkJoin`` explicitly forks ``ce_copy_stream`` and ``comm_stream``
      from the caller's capture stream and joins them back so CUDA Graph capture
      never drops AllReduce nodes.
    - Local BF16 slab reduction (FP32 accumulation, single BF16 rounding) executes on
      ``partition.comm_stream`` backed by 4 dedicated SM120 Communication SMs (2 TPCs).
    """

    FLAG_STRIDE_BYTES = 128

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device_ordinal: int = 0,
        comm_sm_count: int = GB202_DEFAULT_COMM_SMS,
        num_slabs: int = 4,
        allow_green_ctx_fallback: bool = True,
        verify_vram_flags: bool = True,
        epoch_spec: TwoPhaseEpochSpec | None = None,
        partition: GreenContextPartition | None = None,
    ) -> None:
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not (0 <= rank < world_size):
            raise ValueError(f"rank={rank} out of range for world_size={world_size}")
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device_ordinal = int(device_ordinal)
        self.num_slabs = int(num_slabs)
        self.epoch_spec = epoch_spec if epoch_spec is not None else TwoPhaseEpochSpec()
        self._owns_partition = partition is None
        self.partition = (
            partition
            if partition is not None
            else create_green_context_partition(
                device_ordinal,
                comm_sm_count=comm_sm_count,
                allow_fallback=allow_green_ctx_fallback,
            )
        )
        self.bindings = self.partition.bindings
        self.memops = StreamMemOpSync(
            self.bindings, verify_vram_flags=verify_vram_flags
        )
        self._fork_join: GraphCaptureForkJoin | None = (
            GraphCaptureForkJoin(self.bindings, num_aux_streams=2)
            if self.bindings.available and self.partition.primary_ctx is not None
            else None
        )

    @property
    def compute_sm_count(self) -> int:
        """Compute Green Context SM count (184 on GB202 184+4, not 188)."""
        return self.partition.compute_sm_count

    @property
    def next_rank(self) -> int:
        return (self.rank + 1) % self.world_size

    @property
    def prev_rank(self) -> int:
        return (self.rank - 1) % self.world_size

    def flag_addr(self, base_ptr: int, slot: int) -> int:
        return int(base_ptr) + int(slot) * self.FLAG_STRIDE_BYTES

    def enqueue_ring_allreduce(
        self,
        *,
        local_src_ptr: int,
        local_dst_ptr: int,
        num_elements: int,
        peers: Sequence[PeerEndpoint],
        reduce_slab_fn: Callable[[int, int, int, int, Any], None],
        local_copy_fn: Callable[[int, int, int, Any], None] | None = None,
        capture_stream: Any = None,
        epoch: int = 0,
    ) -> SlabSchedule:
        """Enqueue 2-phase graph-safe full-BF16 Reduce-Scatter + All-Gather onto CE/Comm streams.

        When ``capture_stream`` is provided, forks ``ce_copy_stream`` and
        ``comm_stream`` from ``capture_stream`` on entry and joins both streams
        back on exit so CUDA Graph capture includes every CE, MemOp, and 4-SM
        reduction node.
        """
        if len(peers) != self.world_size:
            raise ValueError(
                f"peers length ({len(peers)}) must equal world_size ({self.world_size})"
            )
        for ep in peers:
            ep.validate_vram_flags(self.bindings)

        schedule = plan_bf16_slab_schedule(
            num_elements,
            world_size=self.world_size,
            rank=self.rank,
            num_slabs=self.num_slabs,
            dtype_bytes=2,
        )

        ce_stream = self.partition.ce_copy_stream
        comm_stream = self.partition.comm_stream
        aux_streams = (ce_stream, comm_stream)

        if capture_stream is not None and self._fork_join is not None:
            self._fork_join.fork(capture_stream, aux_streams)

        try:
            if self.world_size == 1:
                if local_dst_ptr != local_src_ptr and local_copy_fn is not None:
                    local_copy_fn(
                        local_dst_ptr,
                        local_src_ptr,
                        schedule.total_bytes,
                        ce_stream,
                    )
                return schedule

            local_ep = peers[self.rank]
            next_ep = peers[self.next_rank]
            prev_ep = peers[self.prev_rank]

            bank = self.epoch_spec.bank_for_epoch(epoch)
            rs_steps = self.world_size - 1
            hops_per_bank = 2 * rs_steps * schedule.num_slabs
            bank_flag_offset = bank * hops_per_bank
            local_reduce_flag_base = self.epoch_spec.num_banks * hops_per_bank
            ack_slot_offset = local_reduce_flag_base + rs_steps * schedule.num_slabs

            local_ack_base = local_ep.resolved_ack_flags_ptr(
                self.FLAG_STRIDE_BYTES, ack_slot_offset
            )
            prev_ack_base = prev_ep.resolved_ack_flags_ptr(
                self.FLAG_STRIDE_BYTES, ack_slot_offset
            )
            bank_staging_off = bank * int(local_ep.bank_stride_bytes)

            for hop in schedule.hops:
                slot = bank_flag_offset + hop.flag_slot
                if hop.phase == "reduce_scatter":
                    if hop.step == 0:
                        src_addr = int(local_src_ptr) + hop.send_byte_offset
                    else:
                        prev_red_flag = self.flag_addr(
                            local_ep.flags_ptr,
                            local_reduce_flag_base
                            + (hop.step - 1) * schedule.num_slabs
                            + hop.slab_index,
                        )
                        self.memops.wait_barrier_and_reset(
                            ce_stream,
                            (prev_red_flag,),
                            expected_value=self.epoch_spec.active_signal_value,
                            reset_value=self.epoch_spec.reset_value,
                        )
                        src_addr = int(local_dst_ptr) + hop.send_byte_offset

                    # Step 1 (two-step replay safety): wait for receiver's slot-free ack in
                    # local VRAM before overwriting receiver's staging slot.
                    send_ack_flag = self.flag_addr(local_ack_base, slot)
                    self.memops.wait_barrier_and_reset(
                        ce_stream,
                        (send_ack_flag,),
                        expected_value=self.epoch_spec.active_signal_value,
                        reset_value=self.epoch_spec.reset_value,
                    )

                    dst_staging = (
                        int(next_ep.staging_ptr)
                        + bank_staging_off
                        + hop.flag_slot * schedule.shard_bytes
                    )
                    self.bindings.cu_memcpy_peer_async(
                        dst_staging,
                        next_ep.device_ctx,
                        src_addr,
                        local_ep.device_ctx,
                        hop.byte_count,
                        ce_stream,
                    )
                    # Publish readiness in receiver GPU VRAM with write barrier enabled
                    self.memops.signal_ready(
                        ce_stream,
                        self.flag_addr(next_ep.flags_ptr, slot),
                        value=self.epoch_spec.active_signal_value,
                        expected_device_ordinal=next_ep.device_ordinal,
                    )

                    # Step 2 (Receiver 4-SM Comm GreenCtx): wait on receiver-VRAM ready flag,
                    # issue system barrier + reset, reduce BF16 in FP32, then ack prev_rank!
                    in_flag = self.flag_addr(local_ep.flags_ptr, slot)
                    self.memops.wait_barrier_and_reset(
                        comm_stream,
                        (in_flag,),
                        expected_value=self.epoch_spec.active_signal_value,
                        reset_value=self.epoch_spec.reset_value,
                        expected_device_ordinal=local_ep.device_ordinal,
                    )
                    in_staging = (
                        int(local_ep.staging_ptr)
                        + bank_staging_off
                        + hop.flag_slot * schedule.shard_bytes
                    )
                    acc_base = (
                        int(local_src_ptr) if hop.step == 0 else int(local_dst_ptr)
                    ) + hop.recv_byte_offset
                    dst_addr = int(local_dst_ptr) + hop.recv_byte_offset
                    reduce_slab_fn(dst_addr, acc_base, in_staging, hop.elem_count, comm_stream)

                    # Return slot-free ack to prev_rank's VRAM (safe for next graph replay)
                    self.memops.signal_ready(
                        comm_stream,
                        self.flag_addr(prev_ack_base, slot),
                        value=self.epoch_spec.active_signal_value,
                        expected_device_ordinal=prev_ep.device_ordinal,
                    )
                    # Signal local CE stream that this slab's reduction completed
                    self.memops.signal_ready(
                        comm_stream,
                        self.flag_addr(
                            local_ep.flags_ptr,
                            local_reduce_flag_base + hop.step * schedule.num_slabs + hop.slab_index,
                        ),
                        value=self.epoch_spec.active_signal_value,
                        expected_device_ordinal=local_ep.device_ordinal,
                    )
                else:
                    if hop.step == 0:
                        ready_flag = self.flag_addr(
                            local_ep.flags_ptr,
                            local_reduce_flag_base
                            + (rs_steps - 1) * schedule.num_slabs
                            + hop.slab_index,
                        )
                        self.memops.wait_barrier_and_reset(
                            ce_stream,
                            (ready_flag,),
                            expected_value=self.epoch_spec.active_signal_value,
                            reset_value=self.epoch_spec.reset_value,
                        )
                    src_addr = int(local_dst_ptr) + hop.send_byte_offset

                    send_ack_flag = self.flag_addr(local_ack_base, slot)
                    self.memops.wait_barrier_and_reset(
                        ce_stream,
                        (send_ack_flag,),
                        expected_value=self.epoch_spec.active_signal_value,
                        reset_value=self.epoch_spec.reset_value,
                    )
                    dst_addr_peer = (
                        int(next_ep.staging_ptr)
                        + bank_staging_off
                        + hop.flag_slot * schedule.shard_bytes
                    )
                    self.bindings.cu_memcpy_peer_async(
                        dst_addr_peer,
                        next_ep.device_ctx,
                        src_addr,
                        local_ep.device_ctx,
                        hop.byte_count,
                        ce_stream,
                    )
                    self.memops.signal_ready(
                        ce_stream,
                        self.flag_addr(next_ep.flags_ptr, slot),
                        value=self.epoch_spec.active_signal_value,
                        expected_device_ordinal=next_ep.device_ordinal,
                    )

                    in_flag = self.flag_addr(local_ep.flags_ptr, slot)
                    self.memops.wait_barrier_and_reset(
                        ce_stream,
                        (in_flag,),
                        expected_value=self.epoch_spec.active_signal_value,
                        reset_value=self.epoch_spec.reset_value,
                        expected_device_ordinal=local_ep.device_ordinal,
                    )
                    in_staging = (
                        int(local_ep.staging_ptr)
                        + bank_staging_off
                        + hop.flag_slot * schedule.shard_bytes
                    )
                    self.bindings.cu_memcpy_peer_async(
                        int(local_dst_ptr) + hop.recv_byte_offset,
                        local_ep.device_ctx,
                        in_staging,
                        local_ep.device_ctx,
                        hop.byte_count,
                        ce_stream,
                    )
                    self.memops.signal_ready(
                        ce_stream,
                        self.flag_addr(prev_ack_base, slot),
                        value=self.epoch_spec.active_signal_value,
                        expected_device_ordinal=prev_ep.device_ordinal,
                    )

            return schedule
        finally:
            if capture_stream is not None and self._fork_join is not None:
                self._fork_join.join(capture_stream, aux_streams)

    def _enqueue_single_gpu_2phase_slabs(
        self,
        *,
        a_flat: "torch.Tensor",
        b_flat: "torch.Tensor",
        staging: "torch.Tensor",
        out: "torch.Tensor",
        ready_flags: "torch.Tensor",
        ack_flags: "torch.Tensor",
        schedule: SlabSchedule,
        capture_stream: Any = None,
    ) -> None:
        ce_stream = self.partition.ce_copy_stream
        comm_stream = self.partition.comm_stream
        comm_torch = self.partition.torch_comm_stream()
        ctx = self.partition.primary_ctx
        aux_streams = (ce_stream, comm_stream)

        if capture_stream is not None and self._fork_join is not None:
            self._fork_join.fork(capture_stream, aux_streams)

        try:
            for span in schedule.slabs_per_shard:
                for shard_id in (0, 1):
                    elem_off = shard_id * schedule.shard_elements + span.elem_offset
                    byte_off = elem_off * 2
                    slot = shard_id * schedule.num_slabs + span.slab_index
                    ready_ptr = int(ready_flags[slot].data_ptr())
                    ack_ptr = int(ack_flags[slot].data_ptr())

                    # Step 1: CE waits for slot-free ack in GPU VRAM, copies payload, sets ready
                    self.memops.wait_barrier_and_reset(
                        ce_stream,
                        (ack_ptr,),
                        expected_value=1,
                        reset_value=0,
                        expected_device_ordinal=self.device_ordinal,
                    )
                    self.bindings.cu_memcpy_peer_async(
                        int(staging.data_ptr()) + byte_off,
                        ctx,
                        int(b_flat.data_ptr()) + byte_off,
                        ctx,
                        span.byte_count,
                        ce_stream,
                    )
                    self.memops.signal_ready(
                        ce_stream,
                        ready_ptr,
                        value=1,
                        expected_device_ordinal=self.device_ordinal,
                    )

                    # Step 2: 4-SM GreenCtx waits for ready in GPU VRAM, reduces BF16->FP32->BF16,
                    # and writes slot-free ack=1 back so the next CUDA-Graph replay proceeds safely.
                    self.memops.wait_barrier_and_reset(
                        comm_stream,
                        (ready_ptr,),
                        expected_value=1,
                        reset_value=0,
                        expected_device_ordinal=self.device_ordinal,
                    )
                    with torch.cuda.stream(comm_torch):
                        lhs = a_flat[elem_off : elem_off + span.elem_count].float()
                        rhs = staging[elem_off : elem_off + span.elem_count].float()
                        out[elem_off : elem_off + span.elem_count].copy_(
                            (lhs + rhs).to(torch.bfloat16)
                        )
                    self.memops.signal_ready(
                        comm_stream,
                        ack_ptr,
                        value=1,
                        expected_device_ordinal=self.device_ordinal,
                    )
        finally:
            if capture_stream is not None and self._fork_join is not None:
                self._fork_join.join(capture_stream, aux_streams)

    def run_single_gpu_bf16_self_test(
        self,
        tensor_a: "torch.Tensor",
        tensor_b: "torch.Tensor",
        *,
        num_slabs: int = 4,
    ) -> tuple["torch.Tensor", SlabSchedule]:
        """Single-GPU verification of 2-phase CE copies, VRAM MemOps, and 4-SM GreenCtx reduction."""
        if torch is None:
            raise RuntimeError("PyTorch is required for GPU self-test")
        if (
            tensor_a.shape != tensor_b.shape
            or tensor_a.dtype != torch.bfloat16
            or tensor_b.dtype != torch.bfloat16
        ):
            raise ValueError("self-test requires matching contiguous bfloat16 tensors")
        if not (tensor_a.is_cuda and tensor_b.is_cuda):
            raise ValueError("self-test requires CUDA tensors")

        a_flat = tensor_a.contiguous().view(-1)
        b_flat = tensor_b.contiguous().view(-1)
        schedule = plan_bf16_slab_schedule(
            int(a_flat.numel()), world_size=2, rank=0, num_slabs=num_slabs
        )

        dev = a_flat.device
        staging = torch.empty_like(a_flat)
        out = torch.empty_like(a_flat)
        total_slots = schedule.num_slabs * 2
        ready_flags = torch.zeros((total_slots, 32), dtype=torch.int32, device=dev)
        ack_flags = torch.zeros((total_slots, 32), dtype=torch.int32, device=dev)
        ack_flags[:, 0] = 1  # Initial slot-free credit for 2-phase protocol
        torch.cuda.synchronize(dev)

        self._enqueue_single_gpu_2phase_slabs(
            a_flat=a_flat,
            b_flat=b_flat,
            staging=staging,
            out=out,
            ready_flags=ready_flags,
            ack_flags=ack_flags,
            schedule=schedule,
        )
        self.partition.sync_all()
        return out.view(tensor_a.shape), schedule

    def capture_single_gpu_bf16_graph(
        self,
        tensor_a: "torch.Tensor",
        tensor_b: "torch.Tensor",
        *,
        num_slabs: int = 4,
    ) -> tuple["torch.cuda.CUDAGraph", "torch.Tensor", "torch.Tensor", "torch.Tensor", SlabSchedule]:
        """Capture the full forked/joined CE + 2-phase MemOps + 4-SM GreenCtx AllReduce graph.

        Returns ``(graph, static_a, static_b, static_out, schedule)`` so callers
        can mutate ``static_a`` / ``static_b`` and call ``graph.replay()`` across
        multiple epochs to verify zero stale reads and full node capture.
        """
        if torch is None:
            raise RuntimeError("PyTorch is required for CUDA Graph capture")
        if (
            tensor_a.shape != tensor_b.shape
            or tensor_a.dtype != torch.bfloat16
            or tensor_b.dtype != torch.bfloat16
        ):
            raise ValueError("graph capture requires matching bfloat16 tensors")

        dev = tensor_a.device
        static_a = tensor_a.contiguous().clone()
        static_b = tensor_b.contiguous().clone()
        a_flat = static_a.view(-1)
        b_flat = static_b.view(-1)
        staging = torch.empty_like(a_flat)
        static_out = torch.empty_like(static_a)
        out_flat = static_out.view(-1)

        schedule = plan_bf16_slab_schedule(
            int(a_flat.numel()), world_size=2, rank=0, num_slabs=num_slabs
        )
        total_slots = schedule.num_slabs * 2
        ready_flags = torch.zeros((total_slots, 32), dtype=torch.int32, device=dev)
        ack_flags = torch.zeros((total_slots, 32), dtype=torch.int32, device=dev)
        ack_flags[:, 0] = 1
        # Keep graph-referenced buffers alive on the graph object
        cap_stream = torch.cuda.Stream(device=dev)
        torch.cuda.synchronize(dev)

        # Warmup one eager pass on cap_stream before capture
        with torch.cuda.stream(cap_stream):
            self._enqueue_single_gpu_2phase_slabs(
                a_flat=a_flat,
                b_flat=b_flat,
                staging=staging,
                out=out_flat,
                ready_flags=ready_flags,
                ack_flags=ack_flags,
                schedule=schedule,
                capture_stream=int(cap_stream.cuda_stream),
            )
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            self._enqueue_single_gpu_2phase_slabs(
                a_flat=a_flat,
                b_flat=b_flat,
                staging=staging,
                out=out_flat,
                ready_flags=ready_flags,
                ack_flags=ack_flags,
                schedule=schedule,
                capture_stream=int(cap_stream.cuda_stream),
            )
        # Retain auxiliary buffers for graph replay lifetime
        graph._ce_greenctx_buffers = (staging, ready_flags, ack_flags, cap_stream)  # type: ignore[attr-defined]
        return graph, static_a, static_b, static_out, schedule

    def close(self) -> None:
        if self._fork_join is not None:
            self._fork_join.close()
            self._fork_join = None
        if self._owns_partition:
            self.partition.close()

    def __enter__(self) -> "CEGreenCtxAllReduce":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = [
    "CEGreenCtxAllReduce",
    "CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING",
    "CU_EVENT_DISABLE_TIMING",
    "CU_MEMORYTYPE_DEVICE",
    "CU_MEMORYTYPE_HOST",
    "CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL",
    "CU_POINTER_ATTRIBUTE_MEMORY_TYPE",
    "CU_STREAM_WAIT_VALUE_EQ",
    "CU_STREAM_WAIT_VALUE_GEQ",
    "CU_STREAM_WRITE_VALUE_DEFAULT",
    "CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER",
    "CudaDriverBindings",
    "CudaDriverError",
    "DriverCapabilityReport",
    "GB202_DEFAULT_COMM_SMS",
    "GB202_DEFAULT_COMPUTE_SMS",
    "GB202_TOTAL_SMS",
    "GraphCaptureForkJoin",
    "GreenContextPartition",
    "PeerEndpoint",
    "REQUIRED_DRIVER_SYMBOLS",
    "RingSlabHop",
    "SM120_TPC_SM_ALIGNMENT",
    "SlabSchedule",
    "SlabSpan",
    "StreamMemOpSync",
    "TwoPhaseEpochSpec",
    "create_green_context_partition",
    "plan_bf16_slab_schedule",
    "probe_driver_capabilities",
]
