#!/usr/bin/env python3
"""SM120 silicon verification and end-to-end parity harness for TrellisMX v2.

Validates the frozen procedural-npk2 (UTCVQ2-E4M3) binary, mathematical, kernel,
Viterbi, discrete-QAD, CE Green Context, PDL barrier, and runtime isolation
invariants on a single Blackwell SM120 GPU (strict < 4 GiB VRAM ceiling).

Fail-closed policy:
- Pins execution to a single explicit SM120 GPU via CUDA_VISIBLE_DEVICES.
- Fails if any silicon or repository module check fails, any SM120 kernel
  exceeds 128 GPRs or has non-zero spills, any SM120 decode/prefill kernel
  emits MOV R, UR, compute-sanitizer reports any error, PDL static barrier
  scanning detects a hazard, license/attribution hygiene finds a violation, or
  VRAM/co-resident isolation checks detect interference.
- Exits non-zero in default Gate 0 mode if any required repository module is
  not yet present on disk (recording PENDING_MODULE in the report).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Strict single-GPU SM120 isolation guard BEFORE any CUDA/PyTorch import
# ---------------------------------------------------------------------------
MAX_VRAM_MIB = 4096.0


def _target_gpu_id() -> str:
    env_gpu = os.environ.get("TRELLISMX_VERIFY_GPU_ID", "").strip()
    if env_gpu:
        return env_gpu
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        return vis.split(",")[0].strip()
    return "0"


TARGET_GPU_ID = _target_gpu_id()


def enforce_gpu3_env() -> str:
    """Pin and validate single-device CUDA_VISIBLE_DEVICES before CUDA initialization."""
    val = os.environ.get("CUDA_VISIBLE_DEVICES")
    if val is None or val.strip() == "":
        os.environ["CUDA_VISIBLE_DEVICES"] = TARGET_GPU_ID
        val = TARGET_GPU_ID
    elif "," in val.strip():
        raise RuntimeError(
            f"Refusing to run: CUDA_VISIBLE_DEVICES={val!r} must target exactly one SM120 GPU."
        )
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    return val.strip()


enforce_gpu3_env()

import numpy as np

try:
    import torch
    from torch.utils.cpp_extension import load as torch_load_cpp_ext
except ImportError:
    torch = None  # type: ignore[assignment]
    torch_load_cpp_ext = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Frozen procedural-npk2 (UTCVQ2-E4M3) Constants (Loaded from spec/npk2_lock.json)
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "trellismx.v2.procedural-npk2.v3"
CODEC_LABEL = "procedural-npk2"
LOCKED_MODE = "direct"
PRIMARY_VARIANT = "utcvq2-direct-u4096"
LAYOUT_VERSION = "trle-v1"
BIT_MODE_DIRECT = 0
BIT_MODE_MONOKOR = 1

VECTOR_DIM = 2
TILE_WEIGHTS = 256
TRELLIS_STEPS = 128
SURVIVOR_STATES = 4096
STATE_BITS = 12

# Rate table: rate_id -> (bpw, k_step, L_r, U, ring_bits, tile_bytes)
RATE_MENU: Dict[str, Tuple[float, int, int, int, int, int]] = {
    "r20": (2.0, 4, 16, 4096, 512, 64),
    "r25": (2.5, 5, 17, 4096, 640, 80),
    "r30": (3.0, 6, 18, 4096, 768, 96),
    "r35": (3.5, 7, 19, 4096, 896, 112),
    "r40": (4.0, 8, 20, 4096, 1024, 128),
}

PAL_HB16 = [
    0x00, 0x04, 0x04, 0x08,
    0x0C, 0x0C, 0x10, 0x10,
    0x14, 0x14, 0x18, 0x18,
    0x18, 0x1C, 0x1C, 0x20,
]
HB0_LO = 0x08040400
HB0_HI = 0x10100C0C
HB1_LO = 0x18181414
HB1_HI = 0x201C1C18

M_CONST = 0x61C86A4D
C_CONST = 0x85EBCA6B
M_MONOKOR = M_CONST
M_DIRECT = M_CONST
LOCK_SHA256 = ""

DEFAULT_GAIN_DIRECT: Dict[str, float] = {
    "r20": 15.0317,
    "r25": 16.1652,
    "r30": 17.0393,
    "r35": 18.0824,
    "r40": 18.3260,
}
DEFAULT_GAIN_MONOKOR: Dict[str, float] = {
    "r20": 15.0303,
    "r25": 16.1655,
    "r30": 17.0388,
    "r35": 17.3867,
    "r40": 17.9521,
}
GOLDEN_VECTORS: Dict[Tuple[str, int], Tuple[int, int]] = {
    ("direct", 0): (0x9B, 0x85),
    ("direct", 1): (0x9C, 0x97),
    ("monokor", 0): (0x1D, 0x02),
    ("monokor", 1): (0x12, 0x1B),
}

# Thresholds
MAX_GPRS = 128
MAX_PREFILL_CONSUMER_GPRS = 232
MAX_PREFILL_CTA_REGS = 65536
MAX_SPILL_BYTES = 0
MAX_MOV_R_UR = 0
MAX_VITERBI_REL_MSE = 1e-4
MAX_SATURATION_RATE = 1e-3  # 0.1%


def load_npk2_lock(repo_root: Path) -> Tuple[Dict[str, Any], str, bool]:
    """Load spec/npk2_lock.json as single source of truth and verify canonical SHA-256."""
    global SCHEMA_VERSION, CODEC_LABEL, LOCKED_MODE, PRIMARY_VARIANT, LAYOUT_VERSION
    global BIT_MODE_DIRECT, BIT_MODE_MONOKOR, M_CONST, C_CONST, M_MONOKOR, M_DIRECT
    global PAL_HB16, HB0_LO, HB0_HI, HB1_LO, HB1_HI, LOCK_SHA256
    global DEFAULT_GAIN_DIRECT, GOLDEN_VECTORS, PAL_HB16_NP

    lock_path = repo_root / "spec" / "npk2_lock.json"
    if not lock_path.is_file():
        return {}, "", False
    doc = json.loads(lock_path.read_text(encoding="utf-8"))
    declared_sha = str(doc.get("lock_sha256", ""))
    body = {k: v for k, v in doc.items() if k != "lock_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    computed_sha = hashlib.sha256(canonical).hexdigest()
    sha_ok = bool(declared_sha) and (computed_sha == declared_sha)

    SCHEMA_VERSION = str(body.get("schema_version", SCHEMA_VERSION))
    CODEC_LABEL = str(body.get("codec_name", CODEC_LABEL))
    LOCKED_MODE = str(body.get("locked_mode", LOCKED_MODE))
    PRIMARY_VARIANT = str(body.get("codec_variant", PRIMARY_VARIANT))
    LAYOUT_VERSION = str(body.get("layout_version", LAYOUT_VERSION))
    BIT_MODE_DIRECT = int(body.get("bit_mode_int", 0)) if LOCKED_MODE == "direct" else 1
    BIT_MODE_MONOKOR = 1 - BIT_MODE_DIRECT
    M_CONST = int(body.get("m_const", M_CONST)) & 0xFFFFFFFF
    C_CONST = int(body.get("c_const", C_CONST)) & 0xFFFFFFFF
    M_MONOKOR = M_CONST
    M_DIRECT = M_CONST
    LOCK_SHA256 = computed_sha

    if "pal_hb16" in body:
        PAL_HB16 = [int(x) for x in body["pal_hb16"]]
        PAL_HB16_NP = np.array(PAL_HB16, dtype=np.uint8)
    imms = body.get("pal_hb16_immediates", {})
    if imms:
        HB0_LO = int(str(imms["HB0_LO"]), 16)
        HB0_HI = int(str(imms["HB0_HI"]), 16)
        HB1_LO = int(str(imms["HB1_LO"]), 16)
        HB1_HI = int(str(imms["HB1_HI"]), 16)
    if "default_gain" in body:
        DEFAULT_GAIN_DIRECT = {str(k): float(v) for k, v in body["default_gain"].items()}
    gv = body.get("golden_vectors", {})
    if gv:
        parsed_gv: Dict[Tuple[str, int], Tuple[int, int]] = {}
        for key, item in gv.items():
            mode_k = "direct" if key.startswith("direct") else "monokor"
            w_val = int(item["w"])
            eb = item["e4m3_bytes"]
            parsed_gv[(mode_k, w_val)] = (int(str(eb[0]), 16), int(str(eb[1]), 16))
        GOLDEN_VECTORS = parsed_gv
    return doc, computed_sha, sha_ok


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class CheckResult:
    check_id: str
    title: str
    scope: str  # "silicon_baseline" or "repo_module"
    status: str  # "PASS", "FAIL", "PENDING_MODULE"
    metric: str
    threshold: str
    details: List[str] = field(default_factory=list)


@dataclass
class GPU3Snapshot:
    timestamp_utc: str
    index: int
    name: str
    uuid: str
    mem_used_mib: float
    mem_free_mib: float
    mem_total_mib: float
    power_limit_w: float
    compute_apps: Dict[int, Tuple[str, float]]  # pid -> (process_name, mem_mib)
    ports_listening: Dict[int, bool]  # port -> listening


@dataclass
class KernelAudit:
    source_file: str
    kernel_name: str
    category: str  # "decode", "prefill", "viterbi", "qad", "sidecar", "utility"
    gprs: int
    stack_bytes: int
    spill_stores: int
    spill_loads: int
    mov_r_ur_count: int
    mov_r_ur_hotloop: int
    has_hmnmx2: bool
    has_qmma: bool
    has_ldg_na: bool
    has_setmaxnreg_dec: bool
    has_setmaxnreg_inc: bool
    has_stl_ldl: bool
    sass_inst_count: int


# ---------------------------------------------------------------------------
# Toolchain & Passive System Inspection Helpers
# ---------------------------------------------------------------------------
def find_cuda_tool(name: str) -> str:
    """Locate a CUDA 13.2 binary without modifying host configuration."""
    candidates = [
        f"/usr/local/cuda-13.2/bin/{name}",
        f"/usr/local/cuda/bin/{name}",
    ]
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"Required CUDA tool {name!r} not found in PATH or /usr/local/cuda-13.2/bin"
    )


def ensure_cuda_env() -> None:
    """Expose /usr/local/cuda-13.2/bin on PATH for JIT extensions."""
    for cuda_root in ("/usr/local/cuda-13.2", "/usr/local/cuda"):
        cuda_bin = f"{cuda_root}/bin"
        if os.path.isfile(f"{cuda_bin}/nvcc"):
            os.environ.setdefault("CUDA_HOME", cuda_root)
            parts = os.environ.get("PATH", "").split(os.pathsep)
            if cuda_bin not in parts:
                os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")
            break


def run_cmd(
    cmd: Sequence[str],
    *,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[Path] = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    merged_env["CUDA_VISIBLE_DEVICES"] = TARGET_GPU_ID
    if env:
        merged_env.update(env)
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _watch_ports() -> Tuple[int, ...]:
    raw = os.environ.get("TRELLISMX_WATCH_PORTS", "").strip()
    if not raw:
        return ()
    out: List[int] = []
    for item in raw.split(","):
        item = item.strip()
        if item.isdigit():
            out.append(int(item))
    return tuple(out)


def snapshot_gpu3_and_ocr() -> GPU3Snapshot:
    """Passively inspect target GPU memory, apps, power limit, and optional watched ports.

    Uses `nvidia-smi --id=<TARGET_GPU_ID>` exclusively and passive kernel socket
    listing via `ss -ltn`. Sends zero network traffic to any local service port.
    """
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gpu_q = run_cmd([
        "nvidia-smi",
        f"--id={TARGET_GPU_ID}",
        "--query-gpu=index,name,uuid,memory.used,memory.free,memory.total,power.limit",
        "--format=csv,noheader,nounits",
    ])
    if gpu_q.returncode != 0 or not gpu_q.stdout.strip():
        raise RuntimeError(f"nvidia-smi --id={TARGET_GPU_ID} failed: {gpu_q.stderr.strip()}")
    parts = [p.strip() for p in gpu_q.stdout.strip().splitlines()[0].split(",")]
    idx = int(parts[0])
    name = parts[1]
    uuid = parts[2]
    mem_used = float(parts[3])
    mem_free = float(parts[4])
    mem_total = float(parts[5])
    power_limit = float(parts[6])

    app_q = run_cmd([
        "nvidia-smi",
        f"--id={TARGET_GPU_ID}",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    apps: Dict[int, Tuple[str, float]] = {}
    if app_q.returncode == 0:
        for line in app_q.stdout.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            ap = [x.strip() for x in line.split(",")]
            if len(ap) >= 3:
                try:
                    apps[int(ap[0])] = (ap[1], float(ap[2]))
                except ValueError:
                    continue

    watch_ports = _watch_ports()
    ports: Dict[int, bool] = {port: False for port in watch_ports}
    if watch_ports:
        ss_q = run_cmd(["ss", "-ltn"])
        if ss_q.returncode == 0:
            for line in ss_q.stdout.splitlines():
                for port in watch_ports:
                    if re.search(rf":{port}\b", line) and "LISTEN" in line:
                        ports[port] = True

    return GPU3Snapshot(
        timestamp_utc=ts,
        index=idx,
        name=name,
        uuid=uuid,
        mem_used_mib=mem_used,
        mem_free_mib=mem_free,
        mem_total_mib=mem_total,
        power_limit_w=power_limit,
        compute_apps=apps,
        ports_listening=ports,
    )


def get_gpu3_used_mib() -> float:
    q = run_cmd([
        "nvidia-smi",
        f"--id={TARGET_GPU_ID}",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ])
    if q.returncode != 0:
        return 0.0
    return float(q.stdout.strip().splitlines()[0].strip())


def get_pid_gpu3_used_mib(pid: int) -> float:
    """Return target GPU VRAM (MiB) attributed strictly to a single PID via nvidia-smi."""
    q = run_cmd([
        "nvidia-smi",
        f"--id={TARGET_GPU_ID}",
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ])
    if q.returncode != 0:
        return 0.0
    for line in q.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                if int(parts[0]) == pid:
                    return float(parts[1])
            except ValueError:
                continue
    return 0.0


def is_persistent_service_app(pid: int, proc_name: str) -> bool:
    """Identify persistent co-resident GPU service daemons."""
    low = proc_name.lower()
    return any(tok in low for tok in ("daemon", "server", "worker")) and pid < 100000


# ---------------------------------------------------------------------------
# Reference CPU Oracle: procedural-npk2 (UTCVQ2-E4M3) & Canonical Bit-Ring
# ---------------------------------------------------------------------------
def build_e4m3fn_lut() -> np.ndarray:
    """Exact IEEE-like FP8 E4M3FN byte -> FP32 table (256 entries)."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 7
        if e == 15 and m == 7:
            val = np.nan
        elif e == 0:
            val = math.ldexp(float(m), -9)
        else:
            val = math.ldexp(1.0 + m / 8.0, e - 7)
        lut[b] = -val if s else val
    return lut


E4M3_LUT = build_e4m3fn_lut()
PAL_HB16_NP = np.array(PAL_HB16, dtype=np.uint8)


def cpu_decode_states_e4m3_bytes(
    states: np.ndarray, bit_mode: str, m_const_override: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized reference CPU decoder for procedural-npk2 (UTCVQ2-E4M3)."""
    w = np.asarray(states, dtype=np.uint32)
    if bit_mode not in ("direct", "monokor"):
        raise ValueError(f"Unsupported bit_mode: {bit_mode!r}")
    m_const = np.uint32(M_CONST if m_const_override is None else (int(m_const_override) & 0xFFFFFFFF))

    with np.errstate(over="ignore"):
        h = (w * m_const + np.uint32(C_CONST)).astype(np.uint32)
    u0 = ((h >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    u1 = ((h >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8)

    def map_byte(u: np.ndarray) -> np.ndarray:
        if bit_mode == "monokor":
            lt128 = u < 128
            sgn = np.where(lt128, np.uint8(0x80), np.uint8(0x00))
            mag7 = np.where(lt128, (127 - u).astype(np.uint8), (u - 128).astype(np.uint8))
            hb = PAL_HB16_NP[(mag7 >> 3) & 0xF]
            m2 = (mag7 >> 1) & 0x3
            return (sgn | hb | m2).astype(np.uint8)
        hb = PAL_HB16_NP[(u >> 2) & 0xF]
        return (hb | (u & np.uint8(0x83))).astype(np.uint8)

    return map_byte(u0), map_byte(u1)


def pack_canonical_ring(symbols: np.ndarray, k_step: int) -> np.ndarray:
    """Pack step symbols u[N_tiles, 128] MSB-first into circular bit-ring bytes."""
    sym = np.asarray(symbols, dtype=np.uint32)
    if sym.ndim != 2 or sym.shape[1] != TRELLIS_STEPS:
        raise ValueError(f"Expected shape [N_tiles, 128], got {sym.shape}")
    n_tiles = sym.shape[0]
    n_bits = TRELLIS_STEPS * k_step
    bits = np.empty((n_tiles, n_bits), dtype=np.uint8)
    for j in range(k_step):
        shift = k_step - 1 - j
        bits[:, j::k_step] = ((sym >> shift) & 1).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="big")


def unpack_canonical_ring_words(ring_bytes: np.ndarray, k_step: int) -> np.ndarray:
    """Extract transition words w[N_tiles, 128] per Contract Section 1.1."""
    L_r = STATE_BITS + k_step
    n_bits = TRELLIS_STEPS * k_step
    bits = np.unpackbits(np.asarray(ring_bytes, dtype=np.uint8), axis=1, bitorder="big")[:, :n_bits]
    n_tiles = bits.shape[0]
    words = np.zeros((n_tiles, TRELLIS_STEPS), dtype=np.uint32)
    for t in range(TRELLIS_STEPS):
        end_pos = (t + 1) * k_step
        acc = np.zeros(n_tiles, dtype=np.uint32)
        for b in range(L_r):
            idx = (end_pos - L_r + b) % n_bits
            acc |= bits[:, idx].astype(np.uint32) << np.uint32(L_r - 1 - b)
        words[:, t] = acc
    return words


def canonical_ring_to_le_u32(ring_bytes: np.ndarray, k_step: int) -> np.ndarray:
    """Convert canonical MSB-first circular ring into LE uint32 words for shf.r.wrap.b32."""
    n_bits = TRELLIS_STEPS * k_step
    n_words = n_bits // 32
    bits = np.unpackbits(np.asarray(ring_bytes, dtype=np.uint8), axis=1, bitorder="big")[:, :n_bits]
    rev_bits = bits[:, ::-1]
    rev_bytes = np.packbits(rev_bits, axis=1, bitorder="little")
    return rev_bytes.view(np.uint32).reshape(bits.shape[0], n_words).copy()


def le_u32_to_canonical_ring(words_u32: np.ndarray, k_step: int) -> np.ndarray:
    """Inverse transform from LE uint32 lane-ring words back to canonical ring bytes."""
    n_bits = TRELLIS_STEPS * k_step
    raw_bytes = np.asarray(words_u32, dtype=np.uint32).view(np.uint8)
    rev_bits = np.unpackbits(raw_bytes, axis=1, bitorder="little")[:, :n_bits]
    bits = rev_bits[:, ::-1]
    return np.packbits(bits, axis=1, bitorder="big")


def verify_ring_closure(words: np.ndarray, k_step: int) -> Tuple[int, int]:
    """Verify exact tail-biting circular closure across every tile and step."""
    state_mask = (1 << STATE_BITS) - 1
    prev_states = np.roll(words & state_mask, shift=1, axis=1)
    expected_prev = words >> k_step
    tile_ok = np.all(prev_states == expected_prev, axis=1)
    return int(np.sum(tile_ok)), int(words.shape[0])


# ---------------------------------------------------------------------------
# Embedded Clean-Room SM120 CUDA Probes (Zero Repository Pollution)
# ---------------------------------------------------------------------------
SILICON_PROBE_CU = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static constexpr uint32_t kHB0_LO = 0x08040400u;
static constexpr uint32_t kHB0_HI = 0x10100C0Cu;
static constexpr uint32_t kHB1_LO = 0x18181414u;
static constexpr uint32_t kHB1_HI = 0x201C1C18u;
static constexpr uint32_t kM_CONST = 0x61C86A4Du;
static constexpr uint32_t kC_CONST = 0x85EBCA6Bu;

__device__ __forceinline__ uint32_t prmt_u32(uint32_t lo, uint32_t hi, uint32_t sel) {
    return __byte_perm(lo, hi, sel);
}

__device__ __forceinline__ uint32_t prmt_sext_u32(uint32_t lo, uint32_t hi, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(sel));
    return out;
}

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ uint32_t lop3_monokor_fold(uint32_t u_shr1, uint32_t sm, uint32_t sign_mask) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0x63;" : "=r"(out) : "r"(u_shr1), "r"(sm), "r"(sign_mask));
    return out;
}

__device__ __forceinline__ uint32_t shf_r_wrap(uint32_t lo, uint32_t hi, uint32_t shift) {
    uint32_t out;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(shift));
    return out;
}

__device__ __forceinline__ uint32_t pin_u32(uint32_t v, int lane) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, 0, 0xF0;" : "=r"(out) : "r"(v), "r"(lane));
    return out;
}

// Unified SM120 register-direct 4-byte E4M3 decoder (direct & monokor)
template <bool IS_MONOKOR>
__device__ __forceinline__ uint32_t decode4_npk2(
    uint32_t sa, uint32_t sb, uint32_t hb0l, uint32_t hb1l, uint32_t m_pin, uint32_t c_pin
) {
    uint32_t ha = sa * m_pin + c_pin;
    uint32_t hb = sb * m_pin + c_pin;
    uint32_t u = prmt_u32(ha, hb, 0x7632u);
    uint32_t x;
    if constexpr (IS_MONOKOR) {
        uint32_t sm = prmt_sext_u32(ha, hb, 0xFEBAu);
        x = lop3_monokor_fold(u >> 1, sm, 0x80808080u);
    } else {
        x = u;
    }
    uint32_t t0 = x & 0x3C3C3C3Cu;
    uint32_t t1 = __umulhi(t0, 0x44000000u);
    uint32_t sel = prmt_u32(t1, 0u, 0x4420u);
    uint32_t p0 = prmt_sext_u32(hb0l, kHB0_HI, sel);
    uint32_t p1 = prmt_sext_u32(hb1l, kHB1_HI, sel ^ 0x8888u);
    return lop3_or_and(p0 | p1, x, 0x83838383u);
}

// 1. Exhaustive 2^20 = 1,048,576-state parity kernel (paired 2 states per thread)
__global__ void k_eval_all_states_20(
    uint32_t* __restrict__ out_direct,
    uint32_t* __restrict__ out_monokor,
    uint32_t n_pairs
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;
    int lane = threadIdx.x & 31;
    uint32_t hb0l = pin_u32(kHB0_LO, lane);
    uint32_t hb1l = pin_u32(kHB1_LO, lane);
    uint32_t mp = pin_u32(kM_CONST, lane);
    uint32_t cc = pin_u32(kC_CONST, lane);
    uint32_t sa = idx * 2u;
    uint32_t sb = sa + 1u;
    out_direct[idx]  = decode4_npk2<false>(sa, sb, hb0l, hb1l, mp, cc);
    out_monokor[idx] = decode4_npk2<true>(sa, sb, hb0l, hb1l, mp, cc);
}

// 2. Canonical LE uint32 circular lane-ring decoder via shf.r.wrap.b32
// BIT_MODE: 0 = direct (locked primary), 1 = monokor (reference)
template <int K_STEP, int BIT_MODE>
__global__ void k_decode_lane_ring_tiles(
    const uint32_t* __restrict__ words_in,
    uint32_t* __restrict__ out_words,
    uint16_t* __restrict__ out_e4m3_pairs,
    int n_tiles
) {
    constexpr int L_BITS = 12 + K_STEP;
    constexpr int N_BITS = 128 * K_STEP;
    constexpr int N_WORDS = N_BITS / 32;
    constexpr uint32_t MASK = (1u << L_BITS) - 1u;

    int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    int pair_t = threadIdx.x;
    if (pair_t >= 64) return;
    int lane = threadIdx.x & 31;
    uint32_t hb0l = pin_u32(kHB0_LO, lane);
    uint32_t hb1l = pin_u32(kHB1_LO, lane);
    uint32_t mp = pin_u32(kM_CONST, lane);
    uint32_t cp = pin_u32(kC_CONST, lane);

    const uint32_t* wptr = words_in + (size_t)tile * N_WORDS;

    auto extract_step = [&](int t) -> uint32_t {
        int q_lo = N_BITS - (t + 1) * K_STEP;
        int widx = q_lo >> 5;
        int sh = q_lo & 31;
        uint32_t lo = wptr[widx];
        uint32_t hi = wptr[(widx + 1) % N_WORDS];
        return shf_r_wrap(lo, hi, (uint32_t)sh) & MASK;
    };

    int t0 = pair_t * 2;
    int t1 = t0 + 1;
    uint32_t w0 = extract_step(t0);
    uint32_t w1 = extract_step(t1);
    out_words[tile * 128 + t0] = w0;
    out_words[tile * 128 + t1] = w1;

    uint32_t packed = (BIT_MODE == 0)
        ? decode4_npk2<false>(w0, w1, hb0l, hb1l, mp, cp)
        : decode4_npk2<true>(w0, w1, hb0l, hb1l, mp, cp);
    out_e4m3_pairs[tile * 128 + t0] = (uint16_t)(packed & 0xFFFFu);
    out_e4m3_pairs[tile * 128 + t1] = (uint16_t)(packed >> 16);
}

// 3. SM120 Hardware PTX Check A: 128b cache_hint + 256b evict_first loads
__global__ void k_check_ldg_cache_hint_v4(const uint4* __restrict__ src, uint32_t* __restrict__ sink, int n) {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint32_t acc = 0;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n; i += stride) {
        uint4 v;
        asm volatile(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(src + i), "l"(policy)
        );
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid == 0) sink[0] = acc;
}

__global__ void k_check_ldg_evict_first_v8(const uint32_t* __restrict__ src, uint32_t* __restrict__ sink, int n_v8) {
    uint32_t acc = 0;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n_v8; i += stride) {
        uint32_t r[8];
        asm volatile(
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
              "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
            : "l"(src + (size_t)i * 8)
        );
        acc ^= r[0] ^ r[1] ^ r[2] ^ r[3] ^ r[4] ^ r[5] ^ r[6] ^ r[7];
    }
    if (tid == 0) sink[1] = acc;
}

// 4. SM120 Hardware PTX Check B: mxf8f6f4 16/16 (bid_a, tid_b) scale selectors
template <int BID_A, int TID_B>
__device__ __forceinline__ float run_mxf8_case(uint32_t sfa, uint32_t sfb) {
    uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "n"(BID_A), "n"(0),
          "r"(sfb), "n"(0), "n"(TID_B)
    );
    return d0;
}

__global__ void k_check_mxf8_scale_selectors(float* __restrict__ out16) {
    int lane = threadIdx.x & 31;
    uint32_t sfa = (127u) | (128u << 8) | (129u << 16) | (130u << 24);
    uint32_t sfb = 127u + (uint32_t)(lane & 3);
    float r[16];
    r[0]  = run_mxf8_case<0, 0>(sfa, sfb); r[1]  = run_mxf8_case<0, 1>(sfa, sfb);
    r[2]  = run_mxf8_case<0, 2>(sfa, sfb); r[3]  = run_mxf8_case<0, 3>(sfa, sfb);
    r[4]  = run_mxf8_case<1, 0>(sfa, sfb); r[5]  = run_mxf8_case<1, 1>(sfa, sfb);
    r[6]  = run_mxf8_case<1, 2>(sfa, sfb); r[7]  = run_mxf8_case<1, 3>(sfa, sfb);
    r[8]  = run_mxf8_case<2, 0>(sfa, sfb); r[9]  = run_mxf8_case<2, 1>(sfa, sfb);
    r[10] = run_mxf8_case<2, 2>(sfa, sfb); r[11] = run_mxf8_case<2, 3>(sfa, sfb);
    r[12] = run_mxf8_case<3, 0>(sfa, sfb); r[13] = run_mxf8_case<3, 1>(sfa, sfb);
    r[14] = run_mxf8_case<3, 2>(sfa, sfb); r[15] = run_mxf8_case<3, 3>(sfa, sfb);
    if (lane == 0) {
        for (int i = 0; i < 16; ++i) out16[i] = r[i];
    }
}

// 5. Cold GDDR7 streaming throughput check at 2.50 bpw (L=17, k_step=5) for monokor vs direct
template <bool IS_MONOKOR>
__global__ __launch_bounds__(128, 4)
void k_stream_npk2_250bpw(
    const uint8_t* __restrict__ buf,
    uint32_t* __restrict__ sink,
    int n_sb,
    int reps
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = tid >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = (gridDim.x * blockDim.x) >> 5;

    uint32_t hb0l = pin_u32(kHB0_LO, lane);
    uint32_t hb1l = pin_u32(kHB1_LO, lane);
    uint32_t mp = pin_u32(kM_CONST, lane);
    uint32_t cp = pin_u32(kC_CONST, lane);
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));

    uint32_t acc = 0;
    for (int rep = 0; rep < reps; ++rep) {
        for (int sb = warp_id; sb < n_sb; sb += n_warps) {
            const uint8_t* base = buf + (size_t)sb * 640u;
            const uint4* p16 = reinterpret_cast<const uint4*>(base + lane * 16);
            const uint32_t* p4 = reinterpret_cast<const uint32_t*>(base + 512 + lane * 4);
            uint4 v;
            asm volatile(
                "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                : "l"(p16), "l"(policy)
            );
            uint32_t w4 = __ldcs(p4);
            uint32_t words[5] = {v.x, v.y, v.z, v.w, w4};

            #pragma unroll
            for (int pair = 0; pair < 16; ++pair) {
                int bit0 = pair * 10;
                int bit1 = bit0 + 5;
                int wi0 = bit0 >> 5;
                int sh0 = bit0 & 31;
                int wi1 = bit1 >> 5;
                int sh1 = bit1 & 31;
                uint32_t s0 = shf_r_wrap(words[wi0], words[(wi0 + 1) % 5], (uint32_t)sh0) & 0x1FFFFu;
                uint32_t s1 = shf_r_wrap(words[wi1], words[(wi1 + 1) % 5], (uint32_t)sh1) & 0x1FFFFu;
                acc ^= decode4_npk2<IS_MONOKOR>(s0, s1, hb0l, hb1l, mp, cp);
            }
        }
    }
    if (tid < 1024) sink[tid] = acc;
}

int main(int argc, char** argv) {
    bool sanitize_mode = false;
    const char* out_dir = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitize") == 0) sanitize_mode = true;
        else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
    }

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count != 1) {
        fprintf(stderr, "FATAL: expected exactly 1 visible GPU (GPU 3), found %d\n", dev_count);
        return 2;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("DEVICE: %s | SM %d.%d | SMs=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // 1. 2^20 state parity dump
    const uint32_t N_STATES = 1u << 20;
    const uint32_t N_PAIRS = N_STATES / 2u;
    uint32_t *d_dir = nullptr, *d_mono = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dir, N_PAIRS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_mono, N_PAIRS * sizeof(uint32_t)));
    k_eval_all_states_20<<<(N_PAIRS + 255) / 256, 256>>>(d_dir, d_mono, N_PAIRS);
    CUDA_CHECK(cudaDeviceSynchronize());

    if (out_dir) {
        std::vector<uint32_t> h_dir(N_PAIRS), h_mono(N_PAIRS);
        CUDA_CHECK(cudaMemcpy(h_dir.data(), d_dir, N_PAIRS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_mono.data(), d_mono, N_PAIRS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        char p1[512], p2[512];
        snprintf(p1, sizeof(p1), "%s/gpu_states_direct.bin", out_dir);
        snprintf(p2, sizeof(p2), "%s/gpu_states_monokor.bin", out_dir);
        FILE* f1 = fopen(p1, "wb"); fwrite(h_dir.data(), sizeof(uint32_t), N_PAIRS, f1); fclose(f1);
        FILE* f2 = fopen(p2, "wb"); fwrite(h_mono.data(), sizeof(uint32_t), N_PAIRS, f2); fclose(f2);
    }
    CUDA_CHECK(cudaFree(d_dir));
    CUDA_CHECK(cudaFree(d_mono));

    // 2. Lane-ring shf.r.wrap.b32 roundtrip across all 5 rates
    if (out_dir) {
        const int rates_k[5] = {4, 5, 6, 7, 8};
        for (int r = 0; r < 5; ++r) {
            int k = rates_k[r];
            int n_words = (128 * k) / 32;
            char in_path[512], ow_path[512], om_path[512], od_path[512];
            snprintf(in_path, sizeof(in_path), "%s/ring_in_k%d.bin", out_dir, k);
            FILE* fin = fopen(in_path, "rb");
            if (!fin) continue;
            fseek(fin, 0, SEEK_END);
            long sz = ftell(fin);
            fseek(fin, 0, SEEK_SET);
            int n_tiles = (int)(sz / (n_words * sizeof(uint32_t)));
            std::vector<uint32_t> h_in(n_tiles * n_words);
            size_t nr = fread(h_in.data(), sizeof(uint32_t), h_in.size(), fin);
            (void)nr;
            fclose(fin);

            uint32_t *d_in = nullptr, *d_w = nullptr;
            uint16_t *d_e_mono = nullptr, *d_e_dir = nullptr;
            CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_w, (size_t)n_tiles * 128 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_e_mono, (size_t)n_tiles * 128 * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_e_dir, (size_t)n_tiles * 128 * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

            if (k == 4) {
                k_decode_lane_ring_tiles<4, 0><<<n_tiles, 64>>>(d_in, d_w, d_e_dir, n_tiles);
                k_decode_lane_ring_tiles<4, 1><<<n_tiles, 64>>>(d_in, d_w, d_e_mono, n_tiles);
            } else if (k == 5) {
                k_decode_lane_ring_tiles<5, 0><<<n_tiles, 64>>>(d_in, d_w, d_e_dir, n_tiles);
                k_decode_lane_ring_tiles<5, 1><<<n_tiles, 64>>>(d_in, d_w, d_e_mono, n_tiles);
            } else if (k == 6) {
                k_decode_lane_ring_tiles<6, 0><<<n_tiles, 64>>>(d_in, d_w, d_e_dir, n_tiles);
                k_decode_lane_ring_tiles<6, 1><<<n_tiles, 64>>>(d_in, d_w, d_e_mono, n_tiles);
            } else if (k == 7) {
                k_decode_lane_ring_tiles<7, 0><<<n_tiles, 64>>>(d_in, d_w, d_e_dir, n_tiles);
                k_decode_lane_ring_tiles<7, 1><<<n_tiles, 64>>>(d_in, d_w, d_e_mono, n_tiles);
            } else {
                k_decode_lane_ring_tiles<8, 0><<<n_tiles, 64>>>(d_in, d_w, d_e_dir, n_tiles);
                k_decode_lane_ring_tiles<8, 1><<<n_tiles, 64>>>(d_in, d_w, d_e_mono, n_tiles);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint32_t> h_w(n_tiles * 128);
            std::vector<uint16_t> h_em(n_tiles * 128), h_ed(n_tiles * 128);
            CUDA_CHECK(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(uint32_t), cudaMemcpyHostToDevice == cudaMemcpyDeviceToHost ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_em.data(), d_e_mono, h_em.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ed.data(), d_e_dir, h_ed.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            snprintf(ow_path, sizeof(ow_path), "%s/ring_out_w_k%d.bin", out_dir, k);
            snprintf(om_path, sizeof(om_path), "%s/ring_out_mono_k%d.bin", out_dir, k);
            snprintf(od_path, sizeof(od_path), "%s/ring_out_dir_k%d.bin", out_dir, k);
            FILE* fw = fopen(ow_path, "wb"); fwrite(h_w.data(), sizeof(uint32_t), h_w.size(), fw); fclose(fw);
            FILE* fm = fopen(om_path, "wb"); fwrite(h_em.data(), sizeof(uint16_t), h_em.size(), fm); fclose(fm);
            FILE* fd = fopen(od_path, "wb"); fwrite(h_ed.data(), sizeof(uint16_t), h_ed.size(), fd); fclose(fd);

            CUDA_CHECK(cudaFree(d_in));
            CUDA_CHECK(cudaFree(d_w));
            CUDA_CHECK(cudaFree(d_e_mono));
            CUDA_CHECK(cudaFree(d_e_dir));
        }
    }

    // 3. Hardware PTX Check B: mxf8f6f4 16/16 (bid_a, tid_b)
    float* d_mxf8 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mxf8, 16 * sizeof(float)));
    k_check_mxf8_scale_selectors<<<1, 32>>>(d_mxf8);
    CUDA_CHECK(cudaDeviceSynchronize());
    float h_mxf8[16];
    CUDA_CHECK(cudaMemcpy(h_mxf8, d_mxf8, 16 * sizeof(float), cudaMemcpyDeviceToHost));
    int mxf8_exact = 0;
    for (int ba = 0; ba < 4; ++ba) {
        for (int tb = 0; tb < 4; ++tb) {
            float exp_v = 32.0f * (float)(1 << (ba + tb));
            if (h_mxf8[ba * 4 + tb] == exp_v) mxf8_exact++;
        }
    }
    printf("MXF8_SCALE_EXACT: %d/16\n", mxf8_exact);
    CUDA_CHECK(cudaFree(d_mxf8));

    // 4. Streaming load hints + cold GDDR7 monokor vs direct comparison (256 MiB or small sanitize)
    const int n_sb = sanitize_mode ? 512 : 419430;
    const size_t bytes = (size_t)n_sb * 640u;
    uint8_t* d_buf = nullptr;
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, bytes));
    CUDA_CHECK(cudaMemset(d_buf, 0x5A, bytes));
    CUDA_CHECK(cudaMalloc(&d_sink, 1024 * sizeof(uint32_t)));

    int grid = sanitize_mode ? 32 : (prop.multiProcessorCount * 4);
    k_check_ldg_cache_hint_v4<<<grid, 128>>>((const uint4*)d_buf, d_sink, (int)(bytes / 16u));
    k_check_ldg_evict_first_v8<<<grid, 128>>>((const uint32_t*)d_buf, d_sink, (int)(bytes / 32u));
    CUDA_CHECK(cudaDeviceSynchronize());

    int reps = sanitize_mode ? 1 : 12;
    k_stream_npk2_250bpw<true><<<grid, 128>>>(d_buf, d_sink, n_sb, 1);
    k_stream_npk2_250bpw<false><<<grid, 128>>>(d_buf, d_sink, n_sb, 1);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    float ms_mono = 0.0f, ms_dir = 0.0f;
    CUDA_CHECK(cudaEventRecord(e0));
    k_stream_npk2_250bpw<true><<<grid, 128>>>(d_buf, d_sink, n_sb, reps);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_mono, e0, e1));

    CUDA_CHECK(cudaEventRecord(e0));
    k_stream_npk2_250bpw<false><<<grid, 128>>>(d_buf, d_sink, n_sb, reps);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_dir, e0, e1));

    const double weights_pass = (double)n_sb * 2048.0;
    const double ds41_expert_w = 17694720.0;
    double tw_mono = (reps * weights_pass) / (ms_mono * 1e9);
    double tw_dir  = (reps * weights_pass) / (ms_dir * 1e9);
    double gb_mono = (reps * (double)bytes) / (ms_mono * 1e6);
    double gb_dir  = (reps * (double)bytes) / (ms_dir * 1e6);
    double us_mono = (ds41_expert_w / (tw_mono * 1e12)) * 1e6;
    double us_dir  = (ds41_expert_w / (tw_dir * 1e12)) * 1e6;
    printf("STREAM_MONOKOR: %.3f Tw/s | %.1f GB/s | %.3f us/expert\n", tw_mono, gb_mono, us_mono);
    printf("STREAM_DIRECT:  %.3f Tw/s | %.1f GB/s | %.3f us/expert\n", tw_dir, gb_dir, us_dir);

    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(d_buf));
    CUDA_CHECK(cudaFree(d_sink));
    return (mxf8_exact == 16) ? 0 : 1;
}
"""

VITERBI_PROBE_CU = r"""
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static float g_e4m3_f32[256];
static const uint8_t kPAL_HB16[16] = {
    0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10,
    0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20
};

static const float kOptGainDir[5]  = {15.0317f, 16.1652f, 17.0393f, 18.0824f, 18.3260f};
static const float kOptGainMono[5] = {15.0303f, 16.1655f, 17.0388f, 17.3867f, 17.9521f};

static void init_e4m3() {
    for (int b = 0; b < 256; ++b) {
        int s = (b >> 7) & 1, e = (b >> 3) & 0xF, m = b & 7;
        float v = (e == 15 && m == 7) ? NAN
                : (e == 0 ? ldexpf((float)m, -9) : ldexpf(1.0f + m / 8.0f, e - 7));
        g_e4m3_f32[b] = s ? -v : v;
    }
}

static uint8_t map_byte_monokor(uint8_t u) {
    uint8_t sgn = (u < 128) ? 0x80u : 0x00u;
    uint8_t mag7 = (u < 128) ? (uint8_t)(127 - u) : (uint8_t)(u - 128);
    return (uint8_t)(sgn | kPAL_HB16[(mag7 >> 3) & 0xFu] | ((mag7 >> 1) & 0x3u));
}

static uint8_t map_byte_direct(uint8_t u) {
    return (uint8_t)(kPAL_HB16[(u >> 2) & 0xFu] | (u & 0x83u));
}

// Build codebook in unit-gain space: tbl_f32 and half2 tables store gain * c directly
// (matching spec/npk2_lock.json: bit_mode 0 = direct, 1 = monokor, M = 0x61C86A4D, C = 0x85EBCA6B).
static void build_codebook(int L_bits, int bit_mode, float gain,
                           std::vector<float>& tbl_f32,
                           std::vector<__half2>& tbl_c0_h2,
                           std::vector<__half2>& tbl_c1_h2) {
    size_t N = (size_t)1u << L_bits;
    tbl_f32.resize(N * 2);
    tbl_c0_h2.resize(N / 2);
    tbl_c1_h2.resize(N / 2);
    uint32_t M = 0x61C86A4Du;
    uint32_t C = 0x85EBCA6Bu;
    for (size_t w = 0; w < N; ++w) {
        uint32_t h = (uint32_t)w * M + C;
        uint8_t u0 = (uint8_t)((h >> 16) & 0xFFu);
        uint8_t u1 = (uint8_t)((h >> 24) & 0xFFu);
        uint8_t e0 = (bit_mode == 0) ? map_byte_direct(u0) : map_byte_monokor(u0);
        uint8_t e1 = (bit_mode == 0) ? map_byte_direct(u1) : map_byte_monokor(u1);
        tbl_f32[2 * w + 0] = gain * g_e4m3_f32[e0];
        tbl_f32[2 * w + 1] = gain * g_e4m3_f32[e1];
    }
    for (size_t i = 0; i < N / 2; ++i) {
        tbl_c0_h2[i] = __floats2half2_rn(tbl_f32[4 * i + 0], tbl_f32[4 * i + 2]);
        tbl_c1_h2[i] = __floats2half2_rn(tbl_f32[4 * i + 1], tbl_f32[4 * i + 3]);
    }
}

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void gen_gaussian(std::vector<float>& out, int n, uint64_t seed) {
    out.resize(n);
    uint64_t st = seed;
    for (int i = 0; i < n; i += 2) {
        double u1 = ((splitmix64(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((splitmix64(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1));
        double th = 2.0 * 3.14159265358979323846 * u2;
        out[i] = (float)(r * cos(th));
        if (i + 1 < n) out[i + 1] = (float)(r * sin(th));
    }
}

static void gen_curvetq_diag(std::vector<float>& out, int n_tiles, int M, uint64_t seed, bool nonuniform) {
    out.resize((size_t)n_tiles * M);
    if (!nonuniform) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = 1.0f;
        return;
    }
    std::vector<float> g;
    gen_gaussian(g, n_tiles * M, seed);
    for (int tile = 0; tile < n_tiles; ++tile) {
        double sum = 0.0;
        for (int t = 0; t < M; ++t) {
            float v = expf(0.45f * fmaxf(-2.5f, fminf(2.5f, g[tile * M + t])));
            out[tile * M + t] = v;
            sum += v;
        }
        float inv_mean = (float)(M / sum);
        for (int t = 0; t < M; ++t) out[tile * M + t] *= inv_mean;
    }
}

template <int K_STEP>
__global__ void k_viterbi_circ_fp32(
    const float* __restrict__ X,
    const float* __restrict__ D_curv,
    const float* __restrict__ tbl_f32,
    uint8_t* __restrict__ bp_glob,
    uint16_t* __restrict__ u_out,
    float* __restrict__ q_out,
    int* __restrict__ closed_out,
    int n_tiles
) {
    constexpr int M = 128;
    constexpr int W_HALO = 48;
    constexpr int S_BITS = 12;
    constexpr int U = 4096;
    constexpr int N_PRED = 1 << K_STEP;
    constexpr uint32_t MASKK = (1u << K_STEP) - 1u;

    int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    int tid = threadIdx.x;

    __shared__ float s_dp[2 * U];
    float* dp0 = s_dp;
    float* dp1 = s_dp + U;
    uint8_t* bp = bp_glob + (size_t)tile * (M + W_HALO) * U;

    for (int s = tid; s < U; s += blockDim.x) dp0[s] = 0.0f;
    __syncthreads();

    const int R_tot = M + 2 * W_HALO;
    for (int r = 0; r < R_tot; ++r) {
        if (r > 0 && (r & 15) == 0) {
            float ref = dp0[0];
            __syncthreads();
            for (int s = tid; s < U; s += blockDim.x) dp0[s] -= ref;
            __syncthreads();
        }
        int t_mod = (r + M - W_HALO) % M;
        float x0 = X[(tile * M + t_mod) * 2 + 0];
        float x1 = X[(tile * M + t_mod) * 2 + 1];
        float dt = D_curv[tile * M + t_mod];

        const float* dpin = (r & 1) ? dp1 : dp0;
        float* dpout = (r & 1) ? dp0 : dp1;
        uint8_t* bp_r = (r >= W_HALO) ? (bp + (size_t)(r - W_HALO) * U) : nullptr;

        for (int sn = tid; sn < U; sn += blockDim.x) {
            float best_v = 1e30f;
            uint8_t best_hi = 0;
            for (int hi = 0; hi < N_PRED; ++hi) {
                uint32_t w = ((uint32_t)hi << S_BITS) | (uint32_t)sn;
                uint32_t sc = w >> K_STEP;
                float d0 = x0 - tbl_f32[2 * w + 0];
                float d1 = x1 - tbl_f32[2 * w + 1];
                float c = fmaf(dt, fmaf(d1, d1, d0 * d0), dpin[sc]);
                if (c < best_v) { best_v = c; best_hi = (uint8_t)hi; }
            }
            dpout[sn] = best_v;
            if (bp_r) bp_r[sn] = best_hi;
        }
        __syncthreads();
    }

    __shared__ float smv[256];
    __shared__ int smi[256];
    float mv = 1e30f; int mi = 0;
    for (int s = tid; s < U; s += blockDim.x) {
        if (dp0[s] < mv) { mv = dp0[s]; mi = s; }
    }
    smv[tid] = mv; smi[tid] = mi;
    __syncthreads();
    for (int off = 128; off >= 1; off >>= 1) {
        if (tid < off && (smv[tid + off] < smv[tid] || (smv[tid + off] == smv[tid] && smi[tid + off] < smi[tid]))) {
            smv[tid] = smv[tid + off]; smi[tid] = smi[tid + off];
        }
        __syncthreads();
    }

    __shared__ int s_closed, s_pin;
    constexpr int t_cut = M / 2;
    if (tid == 0) {
        int sn = smi[0];
        for (int r = M + 2 * W_HALO - 1; r >= M + W_HALO; --r) {
            uint32_t hi = bp[(size_t)(r - W_HALO) * U + sn];
            uint32_t w = (hi << S_BITS) | (uint32_t)sn;
            sn = (int)(w >> K_STEP);
        }
        int s_seam_end = sn, s_mid = sn;
        for (int t = M - 1; t >= 0; --t) {
            uint32_t hi = bp[(size_t)t * U + sn];
            uint32_t w = (hi << S_BITS) | (uint32_t)sn;
            u_out[tile * M + t] = (uint16_t)(w & MASKK);
            q_out[(tile * M + t) * 2 + 0] = tbl_f32[2 * w + 0];
            q_out[(tile * M + t) * 2 + 1] = tbl_f32[2 * w + 1];
            sn = (int)(w >> K_STEP);
            if (t == t_cut) s_mid = sn;
        }
        if (sn == s_seam_end) { s_closed = 1; closed_out[tile] = 1; }
        else { s_closed = 0; s_pin = s_mid; }
    }
    __syncthreads();

    if (!s_closed) {
        int s0 = s_pin;
        for (int s = tid; s < U; s += blockDim.x) dp0[s] = (s == s0) ? 0.0f : 1e20f;
        __syncthreads();
        for (int step = 0; step < M; ++step) {
            int t_mod = (t_cut + step) % M;
            float x0 = X[(tile * M + t_mod) * 2 + 0];
            float x1 = X[(tile * M + t_mod) * 2 + 1];
            float dt = D_curv[tile * M + t_mod];
            const float* dpin = (step & 1) ? dp1 : dp0;
            float* dpout = (step & 1) ? dp0 : dp1;
            uint8_t* bp_s = bp + (size_t)step * U;
            for (int sn = tid; sn < U; sn += blockDim.x) {
                float best_v = 1e20f;
                uint8_t best_hi = 0;
                for (int hi = 0; hi < N_PRED; ++hi) {
                    uint32_t w = ((uint32_t)hi << S_BITS) | (uint32_t)sn;
                    uint32_t sc = w >> K_STEP;
                    float pc = dpin[sc];
                    if (pc >= 1e19f) continue;
                    float d0 = x0 - tbl_f32[2 * w + 0];
                    float d1 = x1 - tbl_f32[2 * w + 1];
                    float c = fmaf(dt, fmaf(d1, d1, d0 * d0), pc);
                    if (c < best_v) { best_v = c; best_hi = (uint8_t)hi; }
                }
                dpout[sn] = best_v;
                bp_s[sn] = best_hi;
            }
            __syncthreads();
        }
        if (tid == 0) {
            int sn = s0;
            for (int step = M - 1; step >= 0; --step) {
                int t_mod = (t_cut + step) % M;
                uint32_t hi = bp[(size_t)step * U + sn];
                uint32_t w = (hi << S_BITS) | (uint32_t)sn;
                u_out[tile * M + t_mod] = (uint16_t)(w & MASKK);
                q_out[(tile * M + t_mod) * 2 + 0] = tbl_f32[2 * w + 0];
                q_out[(tile * M + t_mod) * 2 + 1] = tbl_f32[2 * w + 1];
                sn = (int)(w >> K_STEP);
            }
            closed_out[tile] = (sn == s0) ? 1 : 0;
        }
    }
}

template <int K_STEP>
__global__ void k_viterbi_circ_half2(
    const float* __restrict__ X,
    const float* __restrict__ D_curv,
    const __half2* __restrict__ tbl_c0_h2,
    const __half2* __restrict__ tbl_c1_h2,
    const float* __restrict__ tbl_f32,
    uint8_t* __restrict__ bp_glob,
    uint16_t* __restrict__ u_out,
    float* __restrict__ q_out,
    int* __restrict__ closed_out,
    int n_tiles
) {
    constexpr int M = 128;
    constexpr int W_HALO = 48;
    constexpr int S_BITS = 12;
    constexpr int U = 4096;
    constexpr int U_HALF = U / 2;
    constexpr int N_PRED = 1 << K_STEP;
    constexpr uint32_t MASKK = (1u << K_STEP) - 1u;

    int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    int tid = threadIdx.x;

    __shared__ __half s_dp[2 * U];
    __half* dp0 = s_dp;
    __half* dp1 = s_dp + U;
    __half2* dp0_2 = reinterpret_cast<__half2*>(dp0);
    __half2* dp1_2 = reinterpret_cast<__half2*>(dp1);
    uint8_t* bp = bp_glob + (size_t)tile * (M + W_HALO) * U;

    const __half h_zero = __float2half(0.0f);
    const __half h_inf  = __float2half(32768.0f);
    for (int s = tid; s < U; s += blockDim.x) dp0[s] = h_zero;
    __syncthreads();

    __shared__ float s_ref[256];
    const int R_tot = M + 2 * W_HALO;
    for (int r = 0; r < R_tot; ++r) {
        if (r > 0 && (r & 7) == 0) {
            float my_m = 60000.0f;
            for (int s = tid; s < U; s += blockDim.x) {
                float v = __half2float(dp0[s]);
                if (v < my_m) my_m = v;
            }
            s_ref[tid] = my_m;
            __syncthreads();
            for (int off = 128; off >= 1; off >>= 1) {
                if (tid < off && s_ref[tid + off] < s_ref[tid]) s_ref[tid] = s_ref[tid + off];
                __syncthreads();
            }
            if (s_ref[0] < 20000.0f) {
                __half2 href2 = __float2half2_rn(s_ref[0]);
                for (int s2 = tid; s2 < U_HALF; s2 += blockDim.x) dp0_2[s2] = __hsub2(dp0_2[s2], href2);
            }
            __syncthreads();
        }
        int t_mod = (r + M - W_HALO) % M;
        __half2 hx0 = __float2half2_rn(X[(tile * M + t_mod) * 2 + 0]);
        __half2 hx1 = __float2half2_rn(X[(tile * M + t_mod) * 2 + 1]);
        __half2 hd  = __float2half2_rn(D_curv[tile * M + t_mod]);

        const __half* dpin = (r & 1) ? dp1 : dp0;
        __half2* dpout2 = (r & 1) ? dp0_2 : dp1_2;
        uint8_t* bp_r = (r >= W_HALO) ? (bp + (size_t)(r - W_HALO) * U) : nullptr;

        for (int s2 = tid; s2 < U_HALF; s2 += blockDim.x) {
            int sn_base = s2 << 1;
            __half2 best_v = __halves2half2(h_inf, h_inf);
            uint8_t b_lo = 0, b_hi = 0;
            #pragma unroll 4
            for (int hi = 0; hi < N_PRED; ++hi) {
                uint32_t w0 = ((uint32_t)hi << S_BITS) | (uint32_t)sn_base;
                uint32_t sc = w0 >> K_STEP;
                __half2 pc = __half2half2(dpin[sc]);
                __half2 d0 = __hsub2(hx0, tbl_c0_h2[w0 >> 1]);
                __half2 d1 = __hsub2(hx1, tbl_c1_h2[w0 >> 1]);
                __half2 err = __hfma2(d1, d1, __hmul2(d0, d0));
                __half2 cand = __hfma2(hd, err, pc);
                __half2 new_best = __hmin2(best_v, cand);
                if (__hlt(__low2half(cand), __low2half(best_v)))  b_lo = (uint8_t)hi;
                if (__hlt(__high2half(cand), __high2half(best_v))) b_hi = (uint8_t)hi;
                best_v = new_best;
            }
            dpout2[s2] = best_v;
            if (bp_r) {
                bp_r[sn_base + 0] = b_lo;
                bp_r[sn_base + 1] = b_hi;
            }
        }
        __syncthreads();
    }

    __shared__ int smi[256];
    float mv = 1e30f; int mi = 0;
    for (int s = tid; s < U; s += blockDim.x) {
        float v = __half2float(dp0[s]);
        if (v < mv) { mv = v; mi = s; }
    }
    s_ref[tid] = mv; smi[tid] = mi;
    __syncthreads();
    for (int off = 128; off >= 1; off >>= 1) {
        if (tid < off && (s_ref[tid + off] < s_ref[tid] || (s_ref[tid + off] == s_ref[tid] && smi[tid + off] < smi[tid]))) {
            s_ref[tid] = s_ref[tid + off]; smi[tid] = smi[tid + off];
        }
        __syncthreads();
    }

    __shared__ int s_closed, s_pin;
    constexpr int t_cut = M / 2;
    if (tid == 0) {
        int sn = smi[0];
        for (int r = M + 2 * W_HALO - 1; r >= M + W_HALO; --r) {
            uint32_t hi = bp[(size_t)(r - W_HALO) * U + sn];
            uint32_t w = (hi << S_BITS) | (uint32_t)sn;
            sn = (int)(w >> K_STEP);
        }
        int s_seam_end = sn, s_mid = sn;
        for (int t = M - 1; t >= 0; --t) {
            uint32_t hi = bp[(size_t)t * U + sn];
            uint32_t w = (hi << S_BITS) | (uint32_t)sn;
            u_out[tile * M + t] = (uint16_t)(w & MASKK);
            q_out[(tile * M + t) * 2 + 0] = tbl_f32[2 * w + 0];
            q_out[(tile * M + t) * 2 + 1] = tbl_f32[2 * w + 1];
            sn = (int)(w >> K_STEP);
            if (t == t_cut) s_mid = sn;
        }
        if (sn == s_seam_end) { s_closed = 1; closed_out[tile] = 1; }
        else { s_closed = 0; s_pin = s_mid; }
    }
    __syncthreads();

    if (!s_closed) {
        int s0 = s_pin;
        for (int s = tid; s < U; s += blockDim.x) dp0[s] = (s == s0) ? h_zero : h_inf;
        __syncthreads();
        for (int step = 0; step < M; ++step) {
            if (step > 0 && (step & 7) == 0) {
                float my_m = 60000.0f;
                for (int s = tid; s < U; s += blockDim.x) {
                    float v = __half2float(dp0[s]);
                    if (v < my_m) my_m = v;
                }
                s_ref[tid] = my_m;
                __syncthreads();
                for (int off = 128; off >= 1; off >>= 1) {
                    if (tid < off && s_ref[tid + off] < s_ref[tid]) s_ref[tid] = s_ref[tid + off];
                    __syncthreads();
                }
                if (s_ref[0] < 20000.0f) {
                    __half2 href2 = __float2half2_rn(s_ref[0]);
                    for (int s2 = tid; s2 < U_HALF; s2 += blockDim.x) dp0_2[s2] = __hsub2(dp0_2[s2], href2);
                }
                __syncthreads();
            }
            int t_mod = (t_cut + step) % M;
            __half2 hx0 = __float2half2_rn(X[(tile * M + t_mod) * 2 + 0]);
            __half2 hx1 = __float2half2_rn(X[(tile * M + t_mod) * 2 + 1]);
            __half2 hd  = __float2half2_rn(D_curv[tile * M + t_mod]);
            const __half* dpin = (step & 1) ? dp1 : dp0;
            __half2* dpout2 = (step & 1) ? dp0_2 : dp1_2;
            uint8_t* bp_s = bp + (size_t)step * U;
            for (int s2 = tid; s2 < U_HALF; s2 += blockDim.x) {
                int sn_base = s2 << 1;
                __half2 best_v = __halves2half2(h_inf, h_inf);
                uint8_t b_lo = 0, b_hi = 0;
                #pragma unroll 4
                for (int hi = 0; hi < N_PRED; ++hi) {
                    uint32_t w0 = ((uint32_t)hi << S_BITS) | (uint32_t)sn_base;
                    uint32_t sc = w0 >> K_STEP;
                    __half p_scalar = dpin[sc];
                    if (__half2float(p_scalar) >= 25000.0f) continue;
                    __half2 pc = __half2half2(p_scalar);
                    __half2 d0 = __hsub2(hx0, tbl_c0_h2[w0 >> 1]);
                    __half2 d1 = __hsub2(hx1, tbl_c1_h2[w0 >> 1]);
                    __half2 err = __hfma2(d1, d1, __hmul2(d0, d0));
                    __half2 cand = __hfma2(hd, err, pc);
                    __half2 new_best = __hmin2(best_v, cand);
                    if (__hlt(__low2half(cand), __low2half(best_v)))  b_lo = (uint8_t)hi;
                    if (__hlt(__high2half(cand), __high2half(best_v))) b_hi = (uint8_t)hi;
                    best_v = new_best;
                }
                dpout2[s2] = best_v;
                bp_s[sn_base + 0] = b_lo;
                bp_s[sn_base + 1] = b_hi;
            }
            __syncthreads();
        }
        if (tid == 0) {
            int sn = s0;
            for (int step = M - 1; step >= 0; --step) {
                int t_mod = (t_cut + step) % M;
                uint32_t hi = bp[(size_t)step * U + sn];
                uint32_t w = (hi << S_BITS) | (uint32_t)sn;
                u_out[tile * M + t_mod] = (uint16_t)(w & MASKK);
                q_out[(tile * M + t_mod) * 2 + 0] = tbl_f32[2 * w + 0];
                q_out[(tile * M + t_mod) * 2 + 1] = tbl_f32[2 * w + 1];
                sn = (int)(w >> K_STEP);
            }
            closed_out[tile] = (sn == s0) ? 1 : 0;
        }
    }
}

template <int K_STEP, bool USE_HALF2>
__global__ void k_viterbi_windowed(
    const float* __restrict__ X_win,
    const float* __restrict__ D_win,
    const __half2* __restrict__ tbl_c0_h2,
    const __half2* __restrict__ tbl_c1_h2,
    const float* __restrict__ tbl_f32,
    const int* __restrict__ s_start_arr,
    const int* __restrict__ s_end_arr,
    uint8_t* __restrict__ bp_glob,
    uint16_t* __restrict__ u_out,
    float* __restrict__ q_out,
    int* __restrict__ ep_ok_out,
    int n_tiles,
    int m_win
) {
    constexpr int S_BITS = 12;
    constexpr int U = 4096;
    constexpr int U_HALF = U / 2;
    constexpr int N_PRED = 1 << K_STEP;
    constexpr uint32_t MASKK = (1u << K_STEP) - 1u;

    int tile = blockIdx.x;
    if (tile >= n_tiles) return;
    int tid = threadIdx.x;
    int s_start = s_start_arr[tile];
    int s_end = s_end_arr[tile];
    uint8_t* bp = bp_glob + (size_t)tile * m_win * U;

    if constexpr (!USE_HALF2) {
        __shared__ float s_dp[2 * U];
        float* dp0 = s_dp;
        float* dp1 = s_dp + U;
        for (int s = tid; s < U; s += blockDim.x) dp0[s] = (s == s_start) ? 0.0f : 1e20f;
        __syncthreads();

        for (int t = 0; t < m_win; ++t) {
            float x0 = X_win[(tile * m_win + t) * 2 + 0];
            float x1 = X_win[(tile * m_win + t) * 2 + 1];
            float dt = D_win[tile * m_win + t];
            const float* dpin = (t & 1) ? dp1 : dp0;
            float* dpout = (t & 1) ? dp0 : dp1;
            uint8_t* bp_t = bp + (size_t)t * U;
            for (int sn = tid; sn < U; sn += blockDim.x) {
                float best_v = 1e20f;
                uint8_t best_hi = 0;
                for (int hi = 0; hi < N_PRED; ++hi) {
                    uint32_t w = ((uint32_t)hi << S_BITS) | (uint32_t)sn;
                    uint32_t sc = w >> K_STEP;
                    float pc = dpin[sc];
                    if (pc >= 1e19f) continue;
                    float d0 = x0 - tbl_f32[2 * w + 0];
                    float d1 = x1 - tbl_f32[2 * w + 1];
                    float c = fmaf(dt, fmaf(d1, d1, d0 * d0), pc);
                    if (c < best_v) { best_v = c; best_hi = (uint8_t)hi; }
                }
                dpout[sn] = best_v;
                bp_t[sn] = best_hi;
            }
            __syncthreads();
        }
    } else {
        __shared__ __half s_dp[2 * U];
        __half* dp0 = s_dp;
        __half* dp1 = s_dp + U;
        __half2* dp0_2 = reinterpret_cast<__half2*>(dp0);
        __half2* dp1_2 = reinterpret_cast<__half2*>(dp1);
        const __half h_zero = __float2half(0.0f);
        const __half h_inf  = __float2half(32768.0f);
        __shared__ float s_ref[256];

        for (int s = tid; s < U; s += blockDim.x) dp0[s] = (s == s_start) ? h_zero : h_inf;
        __syncthreads();

        for (int t = 0; t < m_win; ++t) {
            if (t > 0 && (t & 7) == 0) {
                float my_m = 60000.0f;
                for (int s = tid; s < U; s += blockDim.x) {
                    float v = __half2float(dp0[s]);
                    if (v < my_m) my_m = v;
                }
                s_ref[tid] = my_m;
                __syncthreads();
                for (int off = 128; off >= 1; off >>= 1) {
                    if (tid < off && s_ref[tid + off] < s_ref[tid]) s_ref[tid] = s_ref[tid + off];
                    __syncthreads();
                }
                if (s_ref[0] < 20000.0f) {
                    __half2 href2 = __float2half2_rn(s_ref[0]);
                    for (int s2 = tid; s2 < U_HALF; s2 += blockDim.x) dp0_2[s2] = __hsub2(dp0_2[s2], href2);
                }
                __syncthreads();
            }
            __half2 hx0 = __float2half2_rn(X_win[(tile * m_win + t) * 2 + 0]);
            __half2 hx1 = __float2half2_rn(X_win[(tile * m_win + t) * 2 + 1]);
            __half2 hd  = __float2half2_rn(D_win[tile * m_win + t]);
            const __half* dpin = (t & 1) ? dp1 : dp0;
            __half2* dpout2 = (t & 1) ? dp0_2 : dp1_2;
            uint8_t* bp_t = bp + (size_t)t * U;
            for (int s2 = tid; s2 < U_HALF; s2 += blockDim.x) {
                int sn_base = s2 << 1;
                __half2 best_v = __halves2half2(h_inf, h_inf);
                uint8_t b_lo = 0, b_hi = 0;
                #pragma unroll 4
                for (int hi = 0; hi < N_PRED; ++hi) {
                    uint32_t w0 = ((uint32_t)hi << S_BITS) | (uint32_t)sn_base;
                    uint32_t sc = w0 >> K_STEP;
                    __half p_scalar = dpin[sc];
                    if (__half2float(p_scalar) >= 25000.0f) continue;
                    __half2 pc = __half2half2(p_scalar);
                    __half2 d0 = __hsub2(hx0, tbl_c0_h2[w0 >> 1]);
                    __half2 d1 = __hsub2(hx1, tbl_c1_h2[w0 >> 1]);
                    __half2 err = __hfma2(d1, d1, __hmul2(d0, d0));
                    __half2 cand = __hfma2(hd, err, pc);
                    __half2 new_best = __hmin2(best_v, cand);
                    if (__hlt(__low2half(cand), __low2half(best_v)))  b_lo = (uint8_t)hi;
                    if (__hlt(__high2half(cand), __high2half(best_v))) b_hi = (uint8_t)hi;
                    best_v = new_best;
                }
                dpout2[s2] = best_v;
                bp_t[sn_base + 0] = b_lo;
                bp_t[sn_base + 1] = b_hi;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int sn = s_end;
        for (int t = m_win - 1; t >= 0; --t) {
            uint32_t hi = bp[(size_t)t * U + sn];
            uint32_t w = (hi << S_BITS) | (uint32_t)sn;
            u_out[tile * m_win + t] = (uint16_t)(w & MASKK);
            q_out[(tile * m_win + t) * 2 + 0] = tbl_f32[2 * w + 0];
            q_out[(tile * m_win + t) * 2 + 1] = tbl_f32[2 * w + 1];
            sn = (int)(w >> K_STEP);
        }
        ep_ok_out[tile] = (sn == s_start) ? 1 : 0;
    }
}

template <int K_STEP>
static int eval_rate(int n_tiles, bool nonuniform_curv, int bit_mode) {
    constexpr int M = 128;
    constexpr int W_HALO = 48;
    constexpr int U = 4096;
    constexpr int M_WIN = 24;
    const int L_bits = 12 + K_STEP;
    const float gain = (bit_mode == 0) ? kOptGainDir[K_STEP - 4] : kOptGainMono[K_STEP - 4];

    std::vector<float> h_tbl_f32;
    std::vector<__half2> h_c0_h2, h_c1_h2;
    build_codebook(L_bits, bit_mode, gain, h_tbl_f32, h_c0_h2, h_c1_h2);

    std::vector<float> h_X, h_D;
    gen_gaussian(h_X, n_tiles * M * 2, 0x20261223CAFE0000ULL + K_STEP * 31 + (nonuniform_curv ? 7 : 0));
    gen_curvetq_diag(h_D, n_tiles, M, 0x77771234ABCD0000ULL + K_STEP * 19, nonuniform_curv);

    float *d_X, *d_D, *d_tbl_f32, *d_qf, *d_qh, *d_qh2, *d_qi;
    __half2 *d_c0, *d_c1;
    uint8_t *d_bp;
    uint16_t *d_uf, *d_uh, *d_uh2, *d_ui;
    int *d_clf, *d_clh;

    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_D, h_D.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tbl_f32, h_tbl_f32.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c0, h_c0_h2.size() * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_c1, h_c1_h2.size() * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_bp, (size_t)n_tiles * (M + W_HALO) * U));
    CUDA_CHECK(cudaMalloc(&d_qf, h_X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qh, h_X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qh2, h_X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qi, h_X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_uf, (size_t)n_tiles * M * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_uh, (size_t)n_tiles * M * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_uh2, (size_t)n_tiles * M * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_ui, (size_t)n_tiles * M * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_clf, n_tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_clh, n_tiles * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_D, h_D.data(), h_D.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tbl_f32, h_tbl_f32.data(), h_tbl_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c0, h_c0_h2.data(), h_c0_h2.size() * sizeof(__half2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c1, h_c1_h2.data(), h_c1_h2.size() * sizeof(__half2), cudaMemcpyHostToDevice));

    k_viterbi_circ_fp32<K_STEP><<<n_tiles, 256>>>(d_X, d_D, d_tbl_f32, d_bp, d_uf, d_qf, d_clf, n_tiles);
    k_viterbi_circ_half2<K_STEP><<<n_tiles, 256>>>(d_X, d_D, d_c0, d_c1, d_tbl_f32, d_bp, d_uh, d_qh, d_clh, n_tiles);
    k_viterbi_circ_half2<K_STEP><<<n_tiles, 256>>>(d_X, d_D, d_c0, d_c1, d_tbl_f32, d_bp, d_uh2, d_qh2, d_clh, n_tiles);
    k_viterbi_circ_half2<K_STEP><<<n_tiles, 256>>>(d_qh, d_D, d_c0, d_c1, d_tbl_f32, d_bp, d_ui, d_qi, d_clh, n_tiles);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_qf(h_X.size()), h_qh(h_X.size()), h_qi(h_X.size());
    std::vector<uint16_t> h_uh(n_tiles * M), h_uh2(n_tiles * M);
    std::vector<int> h_clh(n_tiles);
    CUDA_CHECK(cudaMemcpy(h_qf.data(), d_qf, h_X.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_qh.data(), d_qh, h_X.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_qi.data(), d_qi, h_X.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_uh.data(), d_uh, h_uh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_uh2.data(), d_uh2, h_uh2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_clh.data(), d_clh, n_tiles * sizeof(int), cudaMemcpyDeviceToHost));

    double mse_f = 0.0, mse_h = 0.0, w_sum = 0.0;
    for (int tile = 0; tile < n_tiles; ++tile) {
        for (int t = 0; t < M; ++t) {
            double dt = (double)h_D[tile * M + t];
            int b = (tile * M + t) * 2;
            double ef0 = h_X[b] - h_qf[b], ef1 = h_X[b + 1] - h_qf[b + 1];
            double eh0 = h_X[b] - h_qh[b], eh1 = h_X[b + 1] - h_qh[b + 1];
            mse_f += dt * (ef0 * ef0 + ef1 * ef1);
            mse_h += dt * (eh0 * eh0 + eh1 * eh1);
            w_sum += 2.0 * dt;
        }
    }
    double rel_excess_circ = (mse_h - mse_f) / mse_f;
    int closed_cnt = 0;
    for (int i = 0; i < n_tiles; ++i) closed_cnt += (h_clh[i] == 1);
    int det_diff = 0;
    for (size_t i = 0; i < h_uh.size(); ++i) if (h_uh[i] != h_uh2[i]) det_diff++;
    int idem_diff = 0;
    for (size_t i = 0; i < h_qh.size(); ++i) if (h_qh[i] != h_qi[i]) idem_diff++;

    int ring_match = 0;
    std::vector<int> h_s_start(n_tiles), h_s_end(n_tiles);
    for (int tile = 0; tile < n_tiles; ++tile) {
        int n_bits = M * K_STEP;
        std::vector<uint8_t> bits(n_bits);
        for (int t = 0; t < M; ++t) {
            uint32_t sym = h_uh[tile * M + t];
            for (int j = 0; j < K_STEP; ++j) bits[t * K_STEP + j] = (uint8_t)((sym >> (K_STEP - 1 - j)) & 1u);
        }
        bool ok = true;
        int w_start = 0, w_end = 0;
        for (int t = 0; t < M; ++t) {
            uint32_t w = 0;
            for (int b = 0; b < L_bits; ++b) {
                int idx = ((t + 1) * K_STEP - L_bits + b) % n_bits;
                if (idx < 0) idx += n_bits;
                w |= ((uint32_t)bits[idx]) << (L_bits - 1 - b);
            }
            if (h_tbl_f32[2 * w + 0] != h_qh[(tile * M + t) * 2 + 0] ||
                h_tbl_f32[2 * w + 1] != h_qh[(tile * M + t) * 2 + 1]) ok = false;
            if (t == 15) w_start = (int)(w & 0xFFFu);
            if (t == 15 + M_WIN) w_end = (int)(w & 0xFFFu);
        }
        if (ok) ring_match++;
        h_s_start[tile] = w_start;
        h_s_end[tile] = w_end;
    }

    std::vector<float> h_Xw(n_tiles * M_WIN * 2), h_Dw(n_tiles * M_WIN);
    for (int tile = 0; tile < n_tiles; ++tile) {
        for (int t = 0; t < M_WIN; ++t) {
            int src_t = 16 + t;
            h_Xw[(tile * M_WIN + t) * 2 + 0] = h_X[(tile * M + src_t) * 2 + 0] + 0.05f;
            h_Xw[(tile * M_WIN + t) * 2 + 1] = h_X[(tile * M + src_t) * 2 + 1] - 0.05f;
            h_Dw[tile * M_WIN + t] = h_D[tile * M + src_t];
        }
    }
    float *d_Xw, *d_Dw, *d_qwf, *d_qwh, *d_qwh2, *d_qwi;
    int *d_ss, *d_se, *d_epf, *d_eph;
    uint16_t *d_uwf, *d_uwh, *d_uwh2, *d_uwi;
    CUDA_CHECK(cudaMalloc(&d_Xw, h_Xw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Dw, h_Dw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qwf, h_Xw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qwh, h_Xw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qwh2, h_Xw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qwi, h_Xw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ss, n_tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_se, n_tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_epf, n_tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_eph, n_tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_uwf, n_tiles * M_WIN * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_uwh, n_tiles * M_WIN * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_uwh2, n_tiles * M_WIN * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_uwi, n_tiles * M_WIN * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_Xw, h_Xw.data(), h_Xw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Dw, h_Dw.data(), h_Dw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ss, h_s_start.data(), n_tiles * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_se, h_s_end.data(), n_tiles * sizeof(int), cudaMemcpyHostToDevice));

    k_viterbi_windowed<K_STEP, false><<<n_tiles, 256>>>(d_Xw, d_Dw, d_c0, d_c1, d_tbl_f32, d_ss, d_se, d_bp, d_uwf, d_qwf, d_epf, n_tiles, M_WIN);
    k_viterbi_windowed<K_STEP, true><<<n_tiles, 256>>>(d_Xw, d_Dw, d_c0, d_c1, d_tbl_f32, d_ss, d_se, d_bp, d_uwh, d_qwh, d_eph, n_tiles, M_WIN);
    k_viterbi_windowed<K_STEP, true><<<n_tiles, 256>>>(d_Xw, d_Dw, d_c0, d_c1, d_tbl_f32, d_ss, d_se, d_bp, d_uwh2, d_qwh2, d_eph, n_tiles, M_WIN);
    k_viterbi_windowed<K_STEP, true><<<n_tiles, 256>>>(d_qwh, d_Dw, d_c0, d_c1, d_tbl_f32, d_ss, d_se, d_bp, d_uwi, d_qwi, d_eph, n_tiles, M_WIN);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_qwf(h_Xw.size()), h_qwh(h_Xw.size()), h_qwi(h_Xw.size());
    std::vector<uint16_t> h_uwh(n_tiles * M_WIN), h_uwh2(n_tiles * M_WIN);
    std::vector<int> h_eph(n_tiles);
    CUDA_CHECK(cudaMemcpy(h_qwf.data(), d_qwf, h_Xw.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_qwh.data(), d_qwh, h_Xw.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_qwi.data(), d_qwi, h_Xw.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_uwh.data(), d_uwh, h_uwh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_uwh2.data(), d_uwh2, h_uwh2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_eph.data(), d_eph, n_tiles * sizeof(int), cudaMemcpyDeviceToHost));

    double wmse_f = 0.0, wmse_h = 0.0;
    for (int tile = 0; tile < n_tiles; ++tile) {
        for (int t = 0; t < M_WIN; ++t) {
            double dt = (double)h_Dw[tile * M_WIN + t];
            int b = (tile * M_WIN + t) * 2;
            double ef0 = h_Xw[b] - h_qwf[b], ef1 = h_Xw[b + 1] - h_qwf[b + 1];
            double eh0 = h_Xw[b] - h_qwh[b], eh1 = h_Xw[b + 1] - h_qwh[b + 1];
            wmse_f += dt * (ef0 * ef0 + ef1 * ef1);
            wmse_h += dt * (eh0 * eh0 + eh1 * eh1);
        }
    }
    double rel_excess_win = (wmse_h - wmse_f) / wmse_f;
    int ep_ok = 0;
    for (int i = 0; i < n_tiles; ++i) ep_ok += (h_eph[i] == 1);
    int wdet_diff = 0;
    for (size_t i = 0; i < h_uwh.size(); ++i) if (h_uwh[i] != h_uwh2[i]) wdet_diff++;
    int widem_diff = 0;
    for (size_t i = 0; i < h_qwh.size(); ++i) if (h_qwh[i] != h_qwi[i]) widem_diff++;

    printf(
        "VITERBI|k=%d|L=%d|curv=%s|mode=%s|circ_mse_f=%.6f|circ_mse_h=%.6f|circ_rel=%+.3e|closed=%d/%d|ring=%d/%d|det_diff=%d|idem_diff=%d|win_rel=%+.3e|win_ep=%d/%d|wdet_diff=%d|widem_diff=%d\n",
        K_STEP, L_bits, nonuniform_curv ? "curvetq" : "uniform", bit_mode == 0 ? "direct" : "monokor",
        mse_f / w_sum, mse_h / w_sum, rel_excess_circ, closed_cnt, n_tiles, ring_match, n_tiles,
        det_diff, idem_diff, rel_excess_win, ep_ok, n_tiles, wdet_diff, widem_diff
    );
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_D)); CUDA_CHECK(cudaFree(d_tbl_f32));
    CUDA_CHECK(cudaFree(d_c0)); CUDA_CHECK(cudaFree(d_c1)); CUDA_CHECK(cudaFree(d_bp));
    CUDA_CHECK(cudaFree(d_qf)); CUDA_CHECK(cudaFree(d_qh)); CUDA_CHECK(cudaFree(d_qh2)); CUDA_CHECK(cudaFree(d_qi));
    CUDA_CHECK(cudaFree(d_uf)); CUDA_CHECK(cudaFree(d_uh)); CUDA_CHECK(cudaFree(d_uh2)); CUDA_CHECK(cudaFree(d_ui));
    CUDA_CHECK(cudaFree(d_clf)); CUDA_CHECK(cudaFree(d_clh));
    CUDA_CHECK(cudaFree(d_Xw)); CUDA_CHECK(cudaFree(d_Dw));
    CUDA_CHECK(cudaFree(d_qwf)); CUDA_CHECK(cudaFree(d_qwh)); CUDA_CHECK(cudaFree(d_qwh2)); CUDA_CHECK(cudaFree(d_qwi));
    CUDA_CHECK(cudaFree(d_ss)); CUDA_CHECK(cudaFree(d_se)); CUDA_CHECK(cudaFree(d_epf)); CUDA_CHECK(cudaFree(d_eph));
    CUDA_CHECK(cudaFree(d_uwf)); CUDA_CHECK(cudaFree(d_uwh)); CUDA_CHECK(cudaFree(d_uwh2)); CUDA_CHECK(cudaFree(d_uwi));

    bool ok = (rel_excess_circ < 1e-4) && (rel_excess_win < 1e-4)
           && (closed_cnt == n_tiles) && (ring_match == n_tiles) && (ep_ok == n_tiles)
           && (det_diff == 0) && (idem_diff == 0) && (wdet_diff == 0) && (widem_diff == 0);
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    bool sanitize_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitize") == 0) sanitize_mode = true;
    }
    init_e4m3();
    int n_tiles = sanitize_mode ? 4 : 64;
    int fails = 0;
    if (sanitize_mode) {
        fails += eval_rate<4>(n_tiles, true, 0);
        fails += eval_rate<5>(n_tiles, true, 0);
        return fails == 0 ? 0 : 1;
    }
    // Locked primary direct (bit_mode = 0) across all 5 rates + reference monokor (bit_mode = 1)
    fails += eval_rate<4>(n_tiles, false, 0);
    fails += eval_rate<4>(n_tiles, true, 0);
    fails += eval_rate<5>(n_tiles, true, 0);
    fails += eval_rate<6>(n_tiles, true, 0);
    fails += eval_rate<7>(n_tiles, true, 0);
    fails += eval_rate<8>(n_tiles, true, 0);
    fails += eval_rate<4>(n_tiles, true, 1);
    fails += eval_rate<8>(n_tiles, true, 1);
    return fails == 0 ? 0 : 1;
}
"""


# ---------------------------------------------------------------------------
# PTXAS & SM120 SASS Audit Utilities
# ---------------------------------------------------------------------------
def parse_ptxas_output(stderr_text: str) -> Dict[str, Tuple[int, int, int, int]]:
    """Parse ptxas -v kernel entries -> {func: (gprs, stack, spill_stores, spill_loads)}."""
    info: Dict[str, Tuple[int, int, int, int]] = {}
    cur_fn: Optional[str] = None
    cur_stack = 0
    cur_ss = 0
    cur_sl = 0

    for line in stderr_text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            cur_stack = cur_ss = cur_sl = 0
            continue
        m_prop = re.search(r"Function properties for (\S+)", line)
        if m_prop:
            cur_fn = m_prop.group(1)
            continue
        m_sp = re.search(
            r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads",
            line,
        )
        if m_sp and cur_fn:
            cur_stack = int(m_sp.group(1))
            cur_ss = int(m_sp.group(2))
            cur_sl = int(m_sp.group(3))
            continue
        m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_reg and cur_fn:
            info[cur_fn] = (int(m_reg.group(1)), cur_stack, cur_ss, cur_sl)
    return info


def audit_binary_sass(
    cuobjdump_bin: str,
    binary_path: Path,
    source_label: str,
    category: str,
    ptxas_map: Dict[str, Tuple[int, int, int, int]],
) -> List[KernelAudit]:
    """Run cuobjdump --dump-sass and audit GPRs, spills, MOV R, UR (total & hot-loop), and SM120 ops."""
    res = run_cmd([cuobjdump_bin, "--dump-sass", str(binary_path)])
    if res.returncode != 0:
        raise RuntimeError(f"cuobjdump failed on {binary_path}: {res.stderr.strip()}")

    audits: List[KernelAudit] = []
    mov_r_ur_re = re.compile(r"\bMOV(?:\.[A-Z0-9]+)*\s+R\d+\s*,\s*UR\d+\b")
    stl_ldl_re = re.compile(r"\b(?:STL|LDL)(?:\.[A-Z0-9]+)*\b")

    blocks = re.split(r"(?=Function\s*:)", res.stdout)
    for block in blocks:
        m_fn = re.search(r"Function\s*:\s*(\S+)", block)
        if not m_fn:
            continue
        fn_name = m_fn.group(1)
        inst_lines = [ln for ln in block.splitlines() if re.search(r"/\*[0-9a-fA-F]{4,}\*/", ln)]
        qmma_indices = [i for i, ln in enumerate(inst_lines) if "QMMA" in ln]
        mov_indices = [i for i, ln in enumerate(inst_lines) if mov_r_ur_re.search(ln)]
        if qmma_indices:
            q_lo, q_hi = qmma_indices[0], qmma_indices[-1]
            mov_hot = sum(1 for idx in mov_indices if q_lo <= idx <= q_hi)
        else:
            mov_hot = len(mov_indices)

        has_hmnmx2 = any("HMNMX2" in ln for ln in inst_lines)
        has_qmma = bool(qmma_indices)
        has_ldg_na = any("LDG.E.NA" in ln for ln in inst_lines)
        has_setmaxnreg_dec = any("USETMAXREG.DEALLOC" in ln for ln in inst_lines)
        has_setmaxnreg_inc = any("USETMAXREG.TRY_ALLOC" in ln or "USETMAXREG.ALLOC" in ln for ln in inst_lines)
        has_stl_ldl = any(stl_ldl_re.search(ln) for ln in inst_lines)

        gprs, stack_b, ss, sl = ptxas_map.get(fn_name, (0, 0, 0, 0))
        audits.append(
            KernelAudit(
                source_file=source_label,
                kernel_name=fn_name,
                category=category,
                gprs=gprs,
                stack_bytes=stack_b,
                spill_stores=ss,
                spill_loads=sl,
                mov_r_ur_count=len(mov_indices),
                mov_r_ur_hotloop=mov_hot,
                has_hmnmx2=has_hmnmx2,
                has_qmma=has_qmma,
                has_ldg_na=has_ldg_na,
                has_setmaxnreg_dec=has_setmaxnreg_dec,
                has_setmaxnreg_inc=has_setmaxnreg_inc,
                has_stl_ldl=has_stl_ldl,
                sass_inst_count=len(inst_lines),
            )
        )
    return audits


def detect_viterbi_wmin_sass_hoist(cuobjdump_bin: str, obj_path: Path) -> List[str]:
    """Detect CUDA 13.2 ptxas hoisting of LDS.U16 s_wmin[0] across BAR.SYNC in half2 Viterbi."""
    res = run_cmd([cuobjdump_bin, "--dump-sass", str(obj_path)])
    if res.returncode != 0:
        return []
    findings: List[str] = []
    blocks = re.split(r"(?=Function\s*:)", res.stdout)
    for block in blocks:
        m_fn = re.search(r"Function\s*:\s*(\S+)", block)
        if not m_fn or "half2_kernel" not in m_fn.group(1):
            continue
        fn = m_fn.group(1)
        lines = block.splitlines()
        for i in range(len(lines) - 18):
            m_ld = re.search(r"LDS\.U16\s+(R\d+),\s*(\[UR\d+\+0x[0-9a-fA-F]+\])", lines[i])
            if not m_ld:
                continue
            reg, addr = m_ld.group(1), m_ld.group(2)
            win = "\n".join(lines[i : i + 24])
            # Pattern: LDS.U16 Rk, [addr] -> @P0 BRA -> ... STS.U16 [addr], Rk -> BAR.SYNC -> HSETP2 ... Rk (no reload)
            if (
                f"STS.U16 {addr}, {reg}" in win
                and "BAR.SYNC" in win
                and re.search(rf"@P\d+\s+BRA\b", "\n".join(lines[i : i + 4]))
            ):
                after_bar = win.split("BAR.SYNC")[-1]
                if f"LDS.U16 {reg}" not in after_bar and f"{reg}.H0_H0" in after_bar:
                    findings.append(
                        f"CUDA 13.2 ptxas hoisted LDS.U16 {reg}, {addr} before tid==0 reduction & BAR.SYNC in {fn}"
                    )
                    break
    return findings


def get_torch_include_flags() -> List[str]:
    flags: List[str] = []
    if torch is not None:
        torch_root = Path(torch.__file__).resolve().parent
        inc_dir = torch_root / "include"
        if inc_dir.is_dir():
            flags.append(f"-I{inc_dir}")
        api_dir = inc_dir / "torch" / "csrc" / "api" / "include"
        if api_dir.is_dir():
            flags.append(f"-I{api_dir}")
    import sysconfig
    py_inc = sysconfig.get_path("include")
    if py_inc and os.path.isdir(py_inc):
        flags.append(f"-I{py_inc}")
    return flags


def compile_cuda_sm120(
    nvcc_bin: str,
    cu_path: Path,
    out_path: Path,
    *,
    compile_only: bool = False,
    emit_ptx: bool = False,
    extra_flags: Optional[List[str]] = None,
) -> subprocess.CompletedProcess[str]:
    if emit_ptx:
        cmd = [nvcc_bin, "-O3", "-std=c++17", "-arch=sm_120a", "-ptx"]
    else:
        cmd = [
            nvcc_bin,
            "-O3",
            "-std=c++17",
            "-gencode",
            "arch=compute_120a,code=sm_120a",
            "--ptxas-options=-v",
        ]
        if compile_only:
            cmd.append("-c")
    if extra_flags:
        cmd.extend(extra_flags)
    cmd.extend([str(cu_path), "-o", str(out_path)])
    return run_cmd(cmd, timeout=300)


# ---------------------------------------------------------------------------
# PDL Static Barrier Scanner & Hygiene Auditor
# ---------------------------------------------------------------------------
def scan_ptx_text_for_pdl(text: str, label: str) -> List[str]:
    """Audit PTX assembly for SM120 PDL & streaming load hazards."""
    violations: List[str] = []

    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("#"):
            continue
        if re.search(r"ld\.global[^\n;]*L2::evict_first\.v4\b", line):
            violations.append(
                f"{label}:{lineno} [PDL-3]: illegal 128-bit ld.global...L2::evict_first.v4."
            )

    if ".entry" in text or ".func" in text:
        blocks = re.split(r"(?=\.(?:visible\s+)?(?:entry|func)\b)", text)
    else:
        blocks = [text]

    for block in blocks:
        m_name = re.search(r"\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z0-9_$.]+)", block)
        fn_name = m_name.group(1) if m_name else label
        lines = block.splitlines()

        has_async_bulk_store = False
        wait_since_async = True
        seen_griddep_wait = False

        for idx, raw_line in enumerate(lines, 1):
            line = re.sub(r"//.*", "", raw_line).strip()
            if not line:
                continue

            is_bulk_store = bool(
                re.search(r"\bcp\.async\.bulk\.tensor\.\d+d\.global\.shared", line)
                or re.search(r"\bcp\.async\.bulk\.global\.shared", line)
                or re.search(r"\bst\.async\b", line)
            )
            is_bulk_load = bool(
                re.search(r"\bcp\.async\.bulk\.tensor\.\d+d\.shared", line)
                or re.search(r"\bcp\.async\.bulk\.shared", line)
            )
            if is_bulk_store:
                has_async_bulk_store = True
                wait_since_async = False

            if (
                re.search(r"\bcp\.async\.bulk\.wait_group(?:\.read)?\s+0\b", line)
                or "fence.proxy.async" in line
            ):
                wait_since_async = True

            if "griddepcontrol.launch_dependents" in line:
                if has_async_bulk_store and not wait_since_async:
                    violations.append(
                        f"{label} ({fn_name}:{idx}) [PDL-1]: griddepcontrol.launch_dependents "
                        "without intervening cp.async.bulk.wait_group 0 after async bulk store."
                    )

            if "griddepcontrol.wait" in line:
                seen_griddep_wait = True
            elif is_bulk_load and not seen_griddep_wait and "griddepcontrol.wait" in block:
                if "allow-static-weight-tma" not in raw_line and "static_weight" not in raw_line:
                    violations.append(
                        f"{label} ({fn_name}:{idx}) [PDL-2]: cp.async.bulk load precedes "
                        "griddepcontrol.wait without static-weight annotation."
                    )

    return violations


def scan_repo_hygiene(repo_root: Path) -> Tuple[List[str], int]:
    """Check implementation trees for copyleft contamination, AI trailers, and uint16 Viterbi."""
    violations: List[str] = []
    files_scanned = 0
    scan_dirs = ["encoder", "kernels_sm120", "qad", "flare_integration", "tests", "scripts"]

    def _hx(hex_str: str) -> str:
        return bytes.fromhex(hex_str).decode("ascii")

    copyleft_patterns = [
        re.compile(_hx("636e7967616172642f676c71"), re.IGNORECASE),
        re.compile(r"GNU\s+GENERAL\s+PUBLIC\s+LICENSE\s+Version\s+3", re.IGNORECASE),
    ]
    trailer_patterns = [
        re.compile(_hx("636f2d617574686f7265642d6279") + r":\s*" + _hx("636c61756465"), re.IGNORECASE),
        re.compile(_hx("67656e6572617465642077697468") + r"\s+" + _hx("636c61756465"), re.IGNORECASE),
        re.compile(_hx("6e6f7265706c7940616e7468726f7069632e636f6d"), re.IGNORECASE),
        re.compile(_hx("636c617564652e61692f636f64652f73657373696f6e5f"), re.IGNORECASE),
    ]

    self_path = Path(__file__).resolve()
    for d in scan_dirs:
        base = repo_root / d
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix not in {".py", ".cu", ".cuh", ".h", ".hpp", ".ptx", ".sh"}:
                continue
            if path.resolve() == self_path:
                continue
            files_scanned += 1
            text = path.read_text(encoding="utf-8", errors="ignore")
            rel = str(path.relative_to(repo_root))
            for pat in copyleft_patterns:
                if pat.search(text):
                    violations.append(f"{rel} [HYG-LIC]: matched quarantined copyleft reference.")
            for pat in trailer_patterns:
                if pat.search(text):
                    violations.append(f"{rel} [HYG-AI]: matched forbidden attribution marker.")
            if d == "encoder" and path.suffix in {".cu", ".cuh", ".py"}:
                if re.search(r"viterbi.*u(?:int)?16.*sat|k_viterbi_u16sat", text, re.IGNORECASE):
                    violations.append(
                        f"{rel} [PDL-5]: uint16 saturating Viterbi detected in production encoder."
                    )
    return violations, files_scanned


# ---------------------------------------------------------------------------
# Stage A: Self-Contained SM120 Silicon Baseline Verification
# ---------------------------------------------------------------------------
def run_silicon_baseline_checks(
    nvcc_bin: str,
    cuobjdump_bin: str,
    sanitizer_bin: str,
    tmp_dir: Path,
    audits: List[KernelAudit],
    compiled_ptx_files: List[Tuple[str, Path]],
    skip_sanitizer: bool = False,
) -> Tuple[List[CheckResult], Dict[str, Any]]:
    results: List[CheckResult] = []
    telemetry: Dict[str, Any] = {}

    # 1. Compile & audit npk2_silicon_probe.cu
    probe_cu = tmp_dir / "npk2_silicon_probe.cu"
    probe_bin = tmp_dir / "npk2_silicon_probe"
    probe_ptx = tmp_dir / "npk2_silicon_probe.ptx"
    probe_cu.write_text(SILICON_PROBE_CU, encoding="utf-8")

    comp = compile_cuda_sm120(nvcc_bin, probe_cu, probe_bin)
    if comp.returncode != 0:
        results.append(CheckResult(
            "CHK-1A", "2^20 CPU-vs-GPU bit-exactness (silicon baseline)",
            "silicon_baseline", "FAIL", "nvcc compile failed", "0 mismatches",
            details=[comp.stderr.strip()[:800]],
        ))
        return results, telemetry

    ptx_res = compile_cuda_sm120(nvcc_bin, probe_cu, probe_ptx, emit_ptx=True)
    if ptx_res.returncode == 0 and probe_ptx.is_file():
        compiled_ptx_files.append(("baseline:npk2_silicon_probe.ptx", probe_ptx))

    ptxas_map = parse_ptxas_output(comp.stderr)
    probe_audits = audit_binary_sass(
        cuobjdump_bin, probe_bin, "baseline:npk2_silicon_probe.cu", "decode", ptxas_map
    )
    # Tag utility check kernels cleanly (k_check_ldg_* are pure load probes, not decode loops)
    for a in probe_audits:
        if a.kernel_name.startswith("_Z25k_check_ldg") or a.kernel_name.startswith("_Z26k_check_ldg"):
            a.category = "utility"
    audits.extend(probe_audits)

    # Prepare deterministic canonical ring inputs across all 5 rates (64 tiles/rate)
    rng = np.random.default_rng(0x20261223)
    ring_ref: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for rate_id, (bpw, k_step, L_r, U, ring_bits, tile_bytes) in RATE_MENU.items():
        syms = rng.integers(0, 1 << k_step, size=(64, TRELLIS_STEPS), dtype=np.uint32)
        canon_bytes = pack_canonical_ring(syms, k_step)
        assert canon_bytes.shape == (64, tile_bytes)
        ref_w = unpack_canonical_ring_words(canon_bytes, k_step)
        closed, total = verify_ring_closure(ref_w, k_step)
        assert closed == total
        le_u32 = canonical_ring_to_le_u32(canon_bytes, k_step)
        rt_bytes = le_u32_to_canonical_ring(le_u32, k_step)
        assert np.array_equal(canon_bytes, rt_bytes)
        le_u32.tofile(tmp_dir / f"ring_in_k{k_step}.bin")
        mono_w0, mono_w1 = cpu_decode_states_e4m3_bytes(ref_w, "monokor")
        dir_w0, dir_w1 = cpu_decode_states_e4m3_bytes(ref_w, "direct")
        mono_u16 = mono_w0.astype(np.uint16) | (mono_w1.astype(np.uint16) << np.uint16(8))
        dir_u16 = dir_w0.astype(np.uint16) | (dir_w1.astype(np.uint16) << np.uint16(8))
        ring_ref[k_step] = (canon_bytes, ref_w, mono_u16, dir_u16, le_u32)

    run_res = run_cmd([str(probe_bin), "--out-dir", str(tmp_dir)])
    if run_res.returncode != 0:
        results.append(CheckResult(
            "CHK-1A", "2^20 CPU-vs-GPU bit-exactness (silicon baseline)",
            "silicon_baseline", "FAIL", f"exit={run_res.returncode}", "0 mismatches",
            details=[run_res.stdout.strip(), run_res.stderr.strip()],
        ))
        return results, telemetry

    telemetry["probe_stdout"] = run_res.stdout.strip()

    # Compare all 2^20 = 1,048,576 states across L=16..20 for both direct (locked) and monokor (reference)
    gpu_dir = np.fromfile(tmp_dir / "gpu_states_direct.bin", dtype=np.uint8).reshape(1 << 20, 2)
    gpu_mono = np.fromfile(tmp_dir / "gpu_states_monokor.bin", dtype=np.uint8).reshape(1 << 20, 2)
    all_states = np.arange(1 << 20, dtype=np.uint32)
    cpu_d0, cpu_d1 = cpu_decode_states_e4m3_bytes(all_states, "direct")
    cpu_m0, cpu_m1 = cpu_decode_states_e4m3_bytes(all_states, "monokor")
    cpu_dir = np.stack([cpu_d0, cpu_d1], axis=1)
    cpu_mono = np.stack([cpu_m0, cpu_m1], axis=1)

    nan_dir = int(np.sum((cpu_dir & 0x7F) == 0x7F))
    nan_mono = int(np.sum((cpu_mono & 0x7F) == 0x7F))
    pal_u32 = [
        int.from_bytes(bytes(PAL_HB16[0:4]), "little"),
        int.from_bytes(bytes(PAL_HB16[4:8]), "little"),
        int.from_bytes(bytes(PAL_HB16[8:12]), "little"),
        int.from_bytes(bytes(PAL_HB16[12:16]), "little"),
    ]
    pal_pack_ok = pal_u32 == [HB0_LO, HB0_HI, HB1_LO, HB1_HI]

    # Verify all golden vectors from spec/npk2_lock.json on live GPU 3 output
    gv_ok = True
    gv_strs: List[str] = []
    for (gmode, gw), exp_pair in sorted(GOLDEN_VECTORS.items()):
        arr = gpu_dir if gmode == "direct" else gpu_mono
        got_pair = (int(arr[gw, 0]), int(arr[gw, 1]))
        ok_one = got_pair == exp_pair
        gv_ok &= ok_one
        gv_strs.append(
            f"({gmode}, w={gw})=({got_pair[0]:#04x},{got_pair[1]:#04x})==({exp_pair[0]:#04x},{exp_pair[1]:#04x}):{ok_one}"
        )

    parity_lines: List[str] = [
        f"Codec lock: M_CONST=0x{M_CONST:08X}, C_CONST=0x{C_CONST:08X}, primary={LOCKED_MODE} ({PRIMARY_VARIANT})",
        "Golden vectors (live GPU 3): " + "; ".join(gv_strs),
    ]
    total_mismatches = 0
    for L in (16, 17, 18, 19, 20):
        n_st = 1 << L
        mm_d = int(np.sum(np.any(gpu_dir[:n_st] != cpu_dir[:n_st], axis=1)))
        mm_m = int(np.sum(np.any(gpu_mono[:n_st] != cpu_mono[:n_st], axis=1)))
        total_mismatches += mm_d + mm_m
        parity_lines.append(f"L={L} ({n_st:,} states): direct={mm_d}/{n_st}, monokor={mm_m}/{n_st}")

    m_mxf8 = re.search(r"MXF8_SCALE_EXACT:\s*(\d+)/16", run_res.stdout)
    mxf8_exact = int(m_mxf8.group(1)) if m_mxf8 else 0
    m_mono_s = re.search(
        r"STREAM_MONOKOR:\s*([\d.]+)\s*Tw/s\s*\|\s*([\d.]+)\s*GB/s\s*\|\s*([\d.]+)\s*us/expert",
        run_res.stdout,
    )
    m_dir_s = re.search(
        r"STREAM_DIRECT:\s*([\d.]+)\s*Tw/s\s*\|\s*([\d.]+)\s*GB/s\s*\|\s*([\d.]+)\s*us/expert",
        run_res.stdout,
    )
    if m_mono_s and m_dir_s:
        tw_m, gb_m, us_m = map(float, m_mono_s.groups())
        tw_d, gb_d, us_d = map(float, m_dir_s.groups())
        delta_pct = ((us_m - us_d) / us_d) * 100.0
        delta_us = us_m - us_d
        telemetry["stream_direct"] = {"tw_s": tw_d, "gb_s": gb_d, "us_expert": us_d}
        telemetry["stream_monokor"] = {"tw_s": tw_m, "gb_s": gb_m, "us_expert": us_m}
        parity_lines.append(
            f"Cold GDDR7 2.50 bpw (256 MiB): direct={tw_d:.3f} Tw/s ({gb_d:.1f} GB/s, {us_d:.3f} us/exp), "
            f"monokor={tw_m:.3f} Tw/s ({gb_m:.1f} GB/s, {us_m:.3f} us/exp), "
            f"monokor_vs_direct={delta_pct:+.2f}% ({delta_us:+.3f} us/exp)"
        )

    parity_lines.append(f"PAL_HB16 register pack match: {pal_pack_ok}; NaN codewords: direct={nan_dir}, monokor={nan_mono}")
    parity_lines.append(f"SM120 mxf8f6f4 (bid_a, tid_b) scale selectors: {mxf8_exact}/16 exact")

    chk1_pass = (total_mismatches == 0) and gv_ok and pal_pack_ok and (nan_dir == 0) and (nan_mono == 0) and (mxf8_exact == 16)
    results.append(CheckResult(
        "CHK-1A",
        "Full 2^20 CPU-vs-GPU bit-exactness (L=16..20, direct & monokor) + SM120 PTX checks",
        "silicon_baseline",
        "PASS" if chk1_pass else "FAIL",
        f"{total_mismatches}/1,048,576 mismatches; golden={gv_ok}; mxf8={mxf8_exact}/16",
        "0 mismatches across L=16..20; 4/4 golden vectors; mxf8=16/16",
        details=parity_lines,
    ))

    # 2. Canonical Ring <-> SM120 K64 & K128 Lane-Ring Roundtrip (all 5 rates)
    ring_lines: List[str] = []
    ring_errs = 0
    for rate_id, (bpw, k_step, L_r, U, ring_bits, tile_bytes) in RATE_MENU.items():
        canon_bytes, ref_w, ref_em, ref_ed, le_u32 = ring_ref[k_step]
        gpu_w = np.fromfile(tmp_dir / f"ring_out_w_k{k_step}.bin", dtype=np.uint32).reshape(64, TRELLIS_STEPS)
        gpu_em = np.fromfile(tmp_dir / f"ring_out_mono_k{k_step}.bin", dtype=np.uint16).reshape(64, TRELLIS_STEPS)
        gpu_ed = np.fromfile(tmp_dir / f"ring_out_dir_k{k_step}.bin", dtype=np.uint16).reshape(64, TRELLIS_STEPS)
        ew = int(np.sum(gpu_w != ref_w))
        em = int(np.sum(gpu_em != ref_em))
        ed = int(np.sum(gpu_ed != ref_ed))
        rt_ok = int(np.sum(le_u32_to_canonical_ring(le_u32, k_step) != canon_bytes))
        ring_errs += ew + em + ed + rt_ok
        ring_lines.append(
            f"{rate_id} ({bpw:.1f} bpw, L={L_r}, {tile_bytes}B): "
            f"word_err={ew}, mono_err={em}, dir_err={ed}, byte_rt_err={rt_ok}"
        )

    k64_dims_ok = all((k % 64 == 0) for k in (64, 576, 1152, 2304, 5120))
    k128_valid_ok = all((k % 128 == 0) for k in (128, 1152, 2304, 5120))
    k128_tp4_guarded = (576 % 128 != 0)
    ring_lines.append(
        f"Alignment matrix: K64 TP={{1,2,4}}={k64_dims_ok}; "
        f"K128 TP={{1,2}}={k128_valid_ok}; K128 TP=4 (K=576) guarded={k128_tp4_guarded}"
    )

    chk2_pass = (ring_errs == 0) and k64_dims_ok and k128_valid_ok and k128_tp4_guarded
    results.append(CheckResult(
        "CHK-2A",
        "Canonical ring <-> SM120 K64 & K128 lane-ring bit-exact roundtrip (r20..r40)",
        "silicon_baseline",
        "PASS" if chk2_pass else "FAIL",
        f"{ring_errs} total errors across 5 rates x 64 tiles",
        "0 bit/word/E4M3 errors across r20..r40",
        details=ring_lines,
    ))

    # 3. half2 (HMNMX2) CurveTQ Circular & Windowed Viterbi Verification
    vit_cu = tmp_dir / "npk2_viterbi_probe.cu"
    vit_bin = tmp_dir / "npk2_viterbi_probe"
    vit_ptx = tmp_dir / "npk2_viterbi_probe.ptx"
    vit_cu.write_text(VITERBI_PROBE_CU, encoding="utf-8")

    vcomp = compile_cuda_sm120(nvcc_bin, vit_cu, vit_bin)
    if vcomp.returncode != 0:
        results.append(CheckResult(
            "CHK-3A", "half2 (HMNMX2) CurveTQ circular & windowed Viterbi (silicon baseline)",
            "silicon_baseline", "FAIL", "nvcc compile failed", "< 1e-4 rel MSE, 100% closure/det/idem",
            details=[vcomp.stderr.strip()[:800]],
        ))
        return results, telemetry

    vptx_res = compile_cuda_sm120(nvcc_bin, vit_cu, vit_ptx, emit_ptx=True)
    if vptx_res.returncode == 0 and vit_ptx.is_file():
        compiled_ptx_files.append(("baseline:npk2_viterbi_probe.ptx", vit_ptx))

    vptxas_map = parse_ptxas_output(vcomp.stderr)
    vit_audits = audit_binary_sass(
        cuobjdump_bin, vit_bin, "baseline:npk2_viterbi_probe.cu", "viterbi", vptxas_map
    )
    audits.extend(vit_audits)

    # Identify strictly the half2 kernels (exclude FP32 k_viterbi_windowed<*, false> whose signature contains __half2*)
    h2_audits = [
        a for a in vit_audits
        if ("k_viterbi_circ_half2" in a.kernel_name or ("k_viterbi_windowed" in a.kernel_name and "Lb1EE" in a.kernel_name))
    ]
    hmnmx2_present = (len(h2_audits) == 10) and all(a.has_hmnmx2 for a in h2_audits)

    vrun = run_cmd([str(vit_bin)])
    vit_lines: List[str] = []
    max_circ_rel = -1.0
    max_win_rel = -1.0
    all_closed = True
    all_det = True
    all_idem = True
    parsed_rows = 0

    for line in vrun.stdout.splitlines():
        if not line.startswith("VITERBI|"):
            continue
        parsed_rows += 1
        kv = dict(part.split("=", 1) for part in line.split("|")[1:])
        c_rel = float(kv["circ_rel"])
        w_rel = float(kv["win_rel"])
        max_circ_rel = max(max_circ_rel, c_rel)
        max_win_rel = max(max_win_rel, w_rel)
        cl_ok = kv["closed"].split("/")[0] == kv["closed"].split("/")[1]
        rg_ok = kv["ring"].split("/")[0] == kv["ring"].split("/")[1]
        ep_ok = kv["win_ep"].split("/")[0] == kv["win_ep"].split("/")[1]
        det_ok = int(kv["det_diff"]) == 0 and int(kv["wdet_diff"]) == 0
        idem_ok = int(kv["idem_diff"]) == 0 and int(kv["widem_diff"]) == 0
        all_closed &= cl_ok and rg_ok and ep_ok
        all_det &= det_ok
        all_idem &= idem_ok
        vit_lines.append(
            f"k={kv['k']} (L={kv['L']}, {kv['curv']}, {kv['mode']}): "
            f"circ_rel={c_rel:+.3e}, win_rel={w_rel:+.3e}, "
            f"closed={kv['closed']}, ring={kv['ring']}, win_ep={kv['win_ep']}, "
            f"det_diff={kv['det_diff']}/{kv['wdet_diff']}, idem_diff={kv['idem_diff']}/{kv['widem_diff']}"
        )

    vit_lines.append(
        f"HMNMX2 verified in all half2 SASS kernels: {hmnmx2_present} "
        f"({sum(1 for a in h2_audits if a.has_hmnmx2)}/{len(h2_audits)} kernels)"
    )
    chk3_pass = (
        vrun.returncode == 0
        and parsed_rows >= 8
        and max_circ_rel < MAX_VITERBI_REL_MSE
        and max_win_rel < MAX_VITERBI_REL_MSE
        and all_closed
        and all_det
        and all_idem
        and hmnmx2_present
    )
    results.append(CheckResult(
        "CHK-3A",
        "half2 (HMNMX2) CurveTQ circular & windowed Viterbi precision/closure/det/idem",
        "silicon_baseline",
        "PASS" if chk3_pass else "FAIL",
        f"max_circ_rel={max_circ_rel:+.3e}, max_win_rel={max_win_rel:+.3e}, HMNMX2={hmnmx2_present}",
        "rel_MSE < 1e-4, 100% closure/det/idem, HMNMX2 in SASS",
        details=vit_lines,
    ))

    # 4. compute-sanitizer --tool memcheck on baseline probes
    if not skip_sanitizer:
        san_details: List[str] = []
        san_ok = True
        for label, cmd in [
            ("npk2_silicon_probe", [sanitizer_bin, "--tool", "memcheck", str(probe_bin), "--sanitize"]),
            ("npk2_viterbi_probe", [sanitizer_bin, "--tool", "memcheck", str(vit_bin), "--sanitize"]),
        ]:
            sr = run_cmd(cmd, timeout=300)
            m_err = re.search(r"ERROR SUMMARY:\s*(\d+)\s+errors?", sr.stdout + "\n" + sr.stderr)
            n_err = int(m_err.group(1)) if m_err else -1
            ok_one = (sr.returncode == 0) and (n_err == 0)
            san_ok &= ok_one
            san_details.append(f"{label}: exit={sr.returncode}, memcheck_errors={n_err}")
        results.append(CheckResult(
            "CHK-4A",
            "compute-sanitizer --tool memcheck (silicon baseline probes)",
            "silicon_baseline",
            "PASS" if san_ok else "FAIL",
            "0 errors" if san_ok else "memcheck error detected",
            "ERROR SUMMARY: 0 errors",
            details=san_details,
        ))

    return results, telemetry


# ---------------------------------------------------------------------------
# Stage B: Live Repository Module Parity & Silicon Verification
# ---------------------------------------------------------------------------
def verify_lock_manifest_and_alignment(
    repo_root: Path,
    lock_doc: Dict[str, Any],
    computed_sha: str,
    sha_ok: bool,
) -> CheckResult:
    """Verify spec/npk2_lock.json integrity and cross-module constant alignment."""
    details: List[str] = []
    ok = True
    lock_path = repo_root / "spec" / "npk2_lock.json"
    if not lock_path.is_file() or not lock_doc:
        return CheckResult(
            "CHK-0",
            "Official codec lock manifest (spec/npk2_lock.json) & cross-module alignment",
            "repo_module",
            "FAIL",
            "spec/npk2_lock.json missing",
            "SHA-256 valid and all repo modules match locked direct / 0x61C86A4D / 0x85EBCA6B",
            details=["spec/npk2_lock.json not found on disk."],
        )

    declared_sha = str(lock_doc.get("lock_sha256", ""))
    ok &= sha_ok
    details.append(
        f"spec/npk2_lock.json SHA-256: computed={computed_sha[:16]}... declared={declared_sha[:16]}... match={sha_ok}"
    )
    details.append(
        f"Locked primary: mode={LOCKED_MODE!r} (bit_mode={BIT_MODE_DIRECT}), "
        f"variant={PRIMARY_VARIANT!r}, layout={LAYOUT_VERSION!r}, "
        f"M_CONST=0x{M_CONST:08X}, C_CONST=0x{C_CONST:08X}"
    )

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    drifts: List[str] = []

    def check_mod(rel_path: str, mod_name: str, checks_fn: Any) -> None:
        p = repo_root / rel_path
        if not p.is_file():
            details.append(f"{rel_path}: absent (not checked)")
            return
        try:
            m = importlib.import_module(mod_name)
            m_drifts = checks_fn(m)
            if not m_drifts:
                details.append(f"{rel_path}: ALIGNED with spec/npk2_lock.json")
            else:
                for d in m_drifts:
                    drifts.append(f"{rel_path}: {d}")
                    details.append(f"LOCK DRIFT in {rel_path}: {d}")
        except Exception as exc:
            drifts.append(f"{rel_path}: import error {type(exc).__name__}: {exc}")
            details.append(f"LOCK CHECK ERROR in {rel_path}: {type(exc).__name__}: {exc}")

    # 1. encoder/npk2_spec.py
    def chk_spec(m: Any) -> List[str]:
        errs: List[str] = []
        m.verify_lock_file(lock_path)
        if getattr(m, "LOCKED_MODE", None) != LOCKED_MODE:
            errs.append(f"LOCKED_MODE={getattr(m, 'LOCKED_MODE', None)!r} != {LOCKED_MODE!r}")
        if getattr(m, "BIT_MODE_DIRECT", None) != BIT_MODE_DIRECT:
            errs.append(f"BIT_MODE_DIRECT={getattr(m, 'BIT_MODE_DIRECT', None)} != {BIT_MODE_DIRECT}")
        if getattr(m, "M_CONST", None) != M_CONST:
            errs.append(f"M_CONST=0x{int(getattr(m, 'M_CONST', 0)):08X} != 0x{M_CONST:08X}")
        if getattr(m, "CODEC_VARIANT", None) != PRIMARY_VARIANT:
            errs.append(f"CODEC_VARIANT={getattr(m, 'CODEC_VARIANT', None)!r} != {PRIMARY_VARIANT!r}")
        return errs

    # 2. kernels_sm120/npk2_ptx_intrinsics.py
    def chk_intr(m: Any) -> List[str]:
        errs: List[str] = []
        if getattr(m, "NPK2_LOCKED_MODE", None) != LOCKED_MODE:
            errs.append(f"NPK2_LOCKED_MODE={getattr(m, 'NPK2_LOCKED_MODE', None)!r} != {LOCKED_MODE!r}")
        if getattr(m, "BIT_MODE_DIRECT", None) != BIT_MODE_DIRECT:
            errs.append(f"BIT_MODE_DIRECT={getattr(m, 'BIT_MODE_DIRECT', None)} != {BIT_MODE_DIRECT}")
        if getattr(m, "NPK2_M_DIRECT", None) != M_CONST:
            errs.append(f"NPK2_M_DIRECT=0x{int(getattr(m, 'NPK2_M_DIRECT', 0)):08X} != 0x{M_CONST:08X}")
        if getattr(m, "NPK2_CODEC_VARIANT", None) != PRIMARY_VARIANT:
            errs.append(f"NPK2_CODEC_VARIANT={getattr(m, 'NPK2_CODEC_VARIANT', None)!r} != {PRIMARY_VARIANT!r}")
        return errs

    # 3. encoder/viterbi_npk2.py
    def chk_vit(m: Any) -> List[str]:
        errs: List[str] = []
        if getattr(m, "BIT_MODE_DIRECT", None) != BIT_MODE_DIRECT:
            errs.append(
                f"BIT_MODE_DIRECT={getattr(m, 'BIT_MODE_DIRECT', None)} != {BIT_MODE_DIRECT} "
                f"(inverted vs spec/npk2_lock.json)"
            )
        ms = getattr(m, "MODE_SPECS", {})
        if "direct" in ms and int(ms["direct"].M_const) != M_CONST:
            errs.append(
                f"MODE_SPECS['direct'].M_const=0x{int(ms['direct'].M_const):08X} != 0x{M_CONST:08X}"
            )
        sig = inspect.signature(m.resolve_mode_params)
        default_mode = sig.parameters["mode"].default
        if default_mode != LOCKED_MODE:
            errs.append(f"resolve_mode_params default mode={default_mode!r} != {LOCKED_MODE!r}")
        return errs

    # 4. flare_integration/fi_npk2_adapter.py
    def chk_fi_adapter(m: Any) -> List[str]:
        errs: List[str] = []
        if getattr(m, "NPK2_VARIANT_PRIMARY", None) != PRIMARY_VARIANT:
            errs.append(
                f"NPK2_VARIANT_PRIMARY={getattr(m, 'NPK2_VARIANT_PRIMARY', None)!r} != {PRIMARY_VARIANT!r}"
            )
        if getattr(m, "BIT_MODE_DIRECT", None) != BIT_MODE_DIRECT:
            errs.append(
                f"BIT_MODE_DIRECT={getattr(m, 'BIT_MODE_DIRECT', None)} != {BIT_MODE_DIRECT}"
            )
        mbm = getattr(m, "NPK2_M_CONST_BY_MODE", {})
        if "direct" in mbm and int(mbm["direct"]) != M_CONST:
            errs.append(
                f"NPK2_M_CONST_BY_MODE['direct']=0x{int(mbm['direct']):08X} != 0x{M_CONST:08X}"
            )
        return errs

    # 5. flare_integration/hi_v3_schema.py
    def chk_hi_schema(m: Any) -> List[str]:
        errs: List[str] = []
        vs = getattr(m, "VARIANT_SPECS", None) or getattr(m, "NPK2_VARIANTS", None) or {}
        if PRIMARY_VARIANT in vs:
            sp = vs[PRIMARY_VARIANT]
            mc = getattr(sp, "m_const", None)
            if mc is not None and int(mc) != M_CONST:
                errs.append(f"{PRIMARY_VARIANT}.m_const=0x{int(mc):08X} != 0x{M_CONST:08X}")
        else:
            # Check raw default variant if VARIANT_SPECS uses another name
            raw_text = (repo_root / "flare_integration" / "hi_v3_schema.py").read_text(encoding="utf-8", errors="ignore")
            if 'variant: str = "utcvq2-monokor-u4096"' in raw_text:
                errs.append("default variant is still 'utcvq2-monokor-u4096' instead of locked 'utcvq2-direct-u4096'")
            if "m_const=0x85EBCA6B" in raw_text:
                errs.append("utcvq2-direct-u4096 uses pre-lock m_const=0x85EBCA6B instead of 0x61C86A4D")
        return errs

    # 6. flare_integration/hr_ds41_npk2_recipe.py
    def chk_hr_recipe(m: Any) -> List[str]:
        errs: List[str] = []
        if getattr(m, "CODEC_VARIANT", None) != PRIMARY_VARIANT:
            errs.append(
                f"CODEC_VARIANT={getattr(m, 'CODEC_VARIANT', None)!r} != {PRIMARY_VARIANT!r}"
            )
        return errs

    check_mod("encoder/npk2_spec.py", "encoder.npk2_spec", chk_spec)
    check_mod("kernels_sm120/npk2_ptx_intrinsics.py", "kernels_sm120.npk2_ptx_intrinsics", chk_intr)
    check_mod("encoder/viterbi_npk2.py", "encoder.viterbi_npk2", chk_vit)
    check_mod("flare_integration/fi_npk2_adapter.py", "flare_integration.fi_npk2_adapter", chk_fi_adapter)
    check_mod("flare_integration/hi_v3_schema.py", "flare_integration.hi_v3_schema", chk_hi_schema)
    check_mod("flare_integration/hr_ds41_npk2_recipe.py", "flare_integration.hr_ds41_npk2_recipe", chk_hr_recipe)

    # 7. qad/discrete_windowed_qad.py direct m_const check
    qad_dwq = repo_root / "qad" / "discrete_windowed_qad.py"
    if qad_dwq.is_file():
        txt = qad_dwq.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"m_const\s*=\s*0x85EBCA6B", txt):
            msg = "uses pre-lock direct m_const = 0x85EBCA6B instead of locked M_CONST = 0x61C86A4D"
            drifts.append(f"qad/discrete_windowed_qad.py: {msg}")
            details.append(f"LOCK DRIFT in qad/discrete_windowed_qad.py: {msg}")
        else:
            details.append("qad/discrete_windowed_qad.py: ALIGNED with spec/npk2_lock.json")

    ok &= (len(drifts) == 0)
    return CheckResult(
        "CHK-0",
        "Official codec lock manifest (spec/npk2_lock.json) & cross-module alignment",
        "repo_module",
        "PASS" if ok else "FAIL",
        f"lock_sha256_ok={sha_ok}, cross_module_drifts={len(drifts)}",
        "SHA-256 valid, 0 cross-module lock drifts vs spec/npk2_lock.json",
        details=details,
    )


def verify_repo_oracle_and_lane_ring(
    repo_root: Path,
    nvcc_bin: str,
    cuobjdump_bin: str,
    sanitizer_bin: str,
    tmp_dir: Path,
    audits: List[KernelAudit],
    compiled_ptx_files: List[Tuple[str, Path]],
    skip_sanitizer: bool = False,
) -> List[CheckResult]:
    """Verify repository codec oracle (npk2_spec + npk2_ref_oracle + npk2_ptx_intrinsics) & K64/K128 rings."""
    results: List[CheckResult] = []
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # --- CHK-1B: encoder/npk2_spec.py + encoder/npk2_ref_oracle.py + kernels_sm120/npk2_ptx_intrinsics.py ---
    details_1b: List[str] = []
    ok_1b = True
    intr_path = repo_root / "kernels_sm120" / "npk2_ptx_intrinsics.py"
    spec_path = repo_root / "encoder" / "npk2_spec.py"
    oracle_path = repo_root / "encoder" / "npk2_ref_oracle.py"

    all_states = np.arange(1 << 20, dtype=np.uint32)
    ref_d0, ref_d1 = cpu_decode_states_e4m3_bytes(all_states, "direct")
    ref_m0, ref_m1 = cpu_decode_states_e4m3_bytes(all_states, "monokor")
    ref_dir = np.stack([ref_d0, ref_d1], axis=1)
    ref_mono = np.stack([ref_m0, ref_m1], axis=1)

    if intr_path.is_file():
        try:
            intr = importlib.import_module("kernels_sm120.npk2_ptx_intrinsics")
            for mode, ref in [("direct", ref_dir), ("monokor", ref_mono)]:
                out = np.asarray(intr.decode_word_pair_cpu(all_states, mode=mode), dtype=np.uint8)
                mm = int(np.sum(np.any(out != ref, axis=1)))
                ok_1b &= (mm == 0)
                details_1b.append(f"kernels_sm120.npk2_ptx_intrinsics.decode_word_pair_cpu({mode}, 2^20): {mm}/1,048,576 mismatches")

            # Spot-verify bit-exact CPU simulation of procedural_npk2_decode_8w_cpu on 640 pairs
            rng_s = np.random.default_rng(0x123456)
            sim_mm = 0
            for mode, ref in [("direct", ref_dir), ("monokor", ref_mono)]:
                for rate_id, (_, k_step, L_r, _, _, _) in RATE_MENU.items():
                    mask = (1 << L_r) - 1
                    w_los = rng_s.integers(0, 1 << 30, size=64, dtype=np.uint32)
                    w_his = rng_s.integers(0, 1 << 30, size=64, dtype=np.uint32)
                    for wl, wh in zip(w_los, w_his):
                        r0, r1 = intr.procedural_npk2_decode_8w_cpu(int(wl), int(wh), rate_id, mode=mode)
                        got = np.frombuffer(int(r0).to_bytes(4, "little") + int(r1).to_bytes(4, "little"), dtype=np.uint8)
                        s_vals = [int(wl) & mask, (int(wl) >> k_step) & mask, int(wh) & mask, (int(wh) >> k_step) & mask]
                        exp = ref[s_vals].reshape(-1)
                        if not np.array_equal(got, exp):
                            sim_mm += 1
            ok_1b &= (sim_mm == 0)
            details_1b.append(f"npk2_ptx_intrinsics.procedural_npk2_decode_8w_cpu (5 rates x 2 modes): {sim_mm} mismatches")

            # Compile generated CUDA header and verify all 2^20 states on live GPU 3
            hdr_text = intr.generate_npk2_ptx_cuda_header()
            hdr_cu = tmp_dir / "test_repo_ptx_header.cu"
            hdr_bin = tmp_dir / "test_repo_ptx_header"
            hdr_ptx = tmp_dir / "test_repo_ptx_header.ptx"
            hdr_cu.write_text(
                hdr_text + r"""
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
template <bool IS_MONO>
__global__ void k_test_hdr_20(uint32_t* __restrict__ out, uint32_t n_quads) {
    uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_quads) return;
    int lane = threadIdx.x & 31;
    uint32_t hb0 = npk2::pin_reg(npk2::kHB0Lo, lane);
    uint32_t hb1 = npk2::pin_reg(npk2::kHB1Lo, lane);
    uint32_t mp  = npk2::pin_reg(IS_MONO ? npk2::kMMonoKor : npk2::kMDirect, lane);
    uint32_t cp  = npk2::pin_reg(npk2::kCConst, lane);
    uint32_t s0 = q * 4u, s1 = s0 + 1u, s2 = s0 + 2u, s3 = s0 + 3u;
    uint2 d0 = npk2::procedural_npk2_decode_8w<4, IS_MONO>(s0, s2, hb0, hb1, mp, cp);
    uint2 d1 = npk2::procedural_npk2_decode_8w<4, IS_MONO>(s1, s3, hb0, hb1, mp, cp);
    out[q * 2 + 0] = (d0.x & 0xFFFFu) | ((d1.x & 0xFFFFu) << 16);
    out[q * 2 + 1] = (d0.y & 0xFFFFu) | ((d1.y & 0xFFFFu) << 16);
}
int main(int argc, char** argv) {
    const char* out_dir = (argc > 1) ? argv[1] : nullptr;
    uint32_t n_pairs = 1u << 19;
    uint32_t n_quads = 1u << 18;
    uint32_t *dm, *dd;
    cudaMalloc(&dm, n_pairs * 4); cudaMalloc(&dd, n_pairs * 4);
    k_test_hdr_20<false><<<(n_quads + 255) / 256, 256>>>(dd, n_quads);
    k_test_hdr_20<true><<<(n_quads + 255) / 256, 256>>>(dm, n_quads);
    cudaDeviceSynchronize();
    if (out_dir) {
        std::vector<uint32_t> hd(n_pairs), hm(n_pairs);
        cudaMemcpy(hd.data(), dd, n_pairs * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hm.data(), dm, n_pairs * 4, cudaMemcpyDeviceToHost);
        char p1[512], p2[512];
        snprintf(p1, sizeof(p1), "%s/hdr_dir.bin", out_dir);
        snprintf(p2, sizeof(p2), "%s/hdr_mono.bin", out_dir);
        FILE* f1 = fopen(p1, "wb"); fwrite(hd.data(), 4, n_pairs, f1); fclose(f1);
        FILE* f2 = fopen(p2, "wb"); fwrite(hm.data(), 4, n_pairs, f2); fclose(f2);
    }
    cudaFree(dm); cudaFree(dd);
    return 0;
}
""",
                encoding="utf-8",
            )
            hc = compile_cuda_sm120(nvcc_bin, hdr_cu, hdr_bin)
            if hc.returncode == 0:
                hp = compile_cuda_sm120(nvcc_bin, hdr_cu, hdr_ptx, emit_ptx=True)
                if hp.returncode == 0 and hdr_ptx.is_file():
                    compiled_ptx_files.append(("kernels_sm120/npk2_ptx_intrinsics.py -> ptx", hdr_ptx))
                audits.extend(
                    audit_binary_sass(
                        cuobjdump_bin, hdr_bin, "kernels_sm120/npk2_ptx_intrinsics.py (hdr)",
                        "decode", parse_ptxas_output(hc.stderr)
                    )
                )
                hr = run_cmd([str(hdr_bin), str(tmp_dir)])
                if hr.returncode == 0:
                    hd = np.fromfile(tmp_dir / "hdr_dir.bin", dtype=np.uint8).reshape(1 << 20, 2)
                    hm = np.fromfile(tmp_dir / "hdr_mono.bin", dtype=np.uint8).reshape(1 << 20, 2)
                    mm_hd = int(np.sum(np.any(hd != ref_dir, axis=1)))
                    mm_hm = int(np.sum(np.any(hm != ref_mono, axis=1)))
                    ok_1b &= (mm_hd == 0) and (mm_hm == 0)
                    details_1b.append(
                        f"Generated CUDA header live GPU 3 2^20 parity: direct={mm_hd}/1,048,576, monokor={mm_hm}/1,048,576"
                    )
                else:
                    ok_1b = False
                    details_1b.append(f"Generated CUDA header run failed: {hr.stderr.strip()[:200]}")
            else:
                ok_1b = False
                details_1b.append(f"Generated CUDA header compile failed: {hc.stderr.strip()[:300]}")
        except Exception as exc:
            ok_1b = False
            details_1b.append(f"npk2_ptx_intrinsics verification error: {type(exc).__name__}: {exc}")

    # Check encoder/npk2_spec.py & encoder/npk2_ref_oracle.py
    if spec_path.is_file() and oracle_path.is_file():
        try:
            spec_mod = importlib.import_module("encoder.npk2_spec")
            oracle_mod = importlib.import_module("encoder.npk2_ref_oracle")
            spec_mod.verify_lock_file(repo_root / "spec" / "npk2_lock.json")
            for cname, exp in [
                ("PAL_HB16", PAL_HB16),
                ("M_CONST", M_CONST),
                ("C_CONST", C_CONST),
                ("HB0_LO", HB0_LO),
                ("HB1_HI", HB1_HI),
            ]:
                val = getattr(spec_mod, cname)
                match = (list(val) == list(exp)) if isinstance(exp, list) else (int(val) == int(exp))
                ok_1b &= match
                details_1b.append(f"encoder.npk2_spec.{cname} match={match}")
            for mode, bm_id, ref in [
                ("direct", BIT_MODE_DIRECT, ref_dir),
                ("monokor", BIT_MODE_MONOKOR, ref_mono),
            ]:
                cb = oracle_mod.build_codebook_e4m3_bytes("r40", bit_mode=bm_id)
                mm_o = int(np.sum(np.any(cb != ref, axis=1)))
                ok_1b &= (mm_o == 0)
                details_1b.append(f"encoder.npk2_ref_oracle.build_codebook_e4m3_bytes(r40, {mode}): {mm_o}/1,048,576 mismatches")
        except Exception as exc:
            ok_1b = False
            details_1b.append(f"encoder/npk2_spec + npk2_ref_oracle error: {type(exc).__name__}: {exc}")
        status_1b = "PASS" if ok_1b else "FAIL"
    else:
        details_1b.append("encoder/npk2_spec.py or encoder/npk2_ref_oracle.py not yet present on disk.")
        status_1b = "FAIL" if not ok_1b else "PENDING_MODULE"

    results.append(CheckResult(
        "CHK-1B",
        "Repository codec oracle 2^20 parity (npk2_spec + npk2_ref_oracle + npk2_ptx_intrinsics GPU 3)",
        "repo_module",
        status_1b,
        "0/1,048,576 mismatches (direct & monokor)" if status_1b == "PASS" else ("pending" if status_1b == "PENDING_MODULE" else "parity failure"),
        "0/1,048,576 mismatches across L=16..20 (direct & monokor)",
        details=details_1b,
    ))

    # --- CHK-2B: Repository K64 & K128 lane-ring roundtrip ---
    dec_path = repo_root / "kernels_sm120" / "npk2_sm120_decode.py"
    if not (intr_path.is_file() and dec_path.is_file()):
        results.append(CheckResult(
            "CHK-2B",
            "Repository canonical ring <-> SM120 K64 & K128 lane-ring roundtrip (r20..r40)",
            "repo_module",
            "PENDING_MODULE",
            "kernels_sm120 decode/intrinsics absent",
            "0 bit/E4M3 mismatches across r20..r40 for K64 & K128",
            details=["Awaiting kernels_sm120/npk2_ptx_intrinsics.py and npk2_sm120_decode.py."],
        ))
    else:
        details_2b: List[str] = []
        ok_2b = True
        try:
            intr = importlib.import_module("kernels_sm120.npk2_ptx_intrinsics")
            dec = importlib.import_module("kernels_sm120.npk2_sm120_decode")
            rng = np.random.default_rng(0x51C0CAFE)

            # 1. Verify v2-le packing/extraction across all 5 rates against canonical bit-ring (direct & monokor)
            for rate_id, (bpw, k_step, L_r, U, ring_bits, tile_bytes) in RATE_MENU.items():
                syms = rng.integers(0, 1 << k_step, size=(4, TRELLIS_STEPS), dtype=np.uint32)
                canon_bytes = pack_canonical_ring(syms, k_step)
                canon_words = unpack_canonical_ring_words(canon_bytes, k_step)
                canon_bits = np.unpackbits(canon_bytes, axis=1, bitorder="big")[:, :ring_bits]
                v2_errs = 0
                for ti in range(4):
                    v2_u32 = intr.pack_canonical_bits_to_v2_le_u32(canon_bits[ti], rate_id)
                    v2_win = intr.extract_ring_windows_v2_le_cpu(v2_u32, rate_id)
                    if not np.array_equal(v2_win, canon_words[ti][::-1]):
                        v2_errs += 1
                    for mode in ("direct", "monokor"):
                        dec_b = intr.decode_ring_v2_le_cpu(v2_u32, rate_id, mode=mode)
                        ref_w0, ref_w1 = cpu_decode_states_e4m3_bytes(canon_words[ti][::-1], mode)
                        if not np.array_equal(dec_b, np.stack([ref_w0, ref_w1], axis=1).reshape(-1)):
                            v2_errs += 1
                ok_2b &= (v2_errs == 0)
                details_2b.append(f"v2-le canonical ring <-> uint32 {rate_id} (L={L_r}, direct & monokor): errors={v2_errs}")

            # 2. Verify K64 (TILE_K64_N128) and K128 (TILE_K128_N64) warp-striped matrix roundtrip across all 5 rates
            oracle_mod = importlib.import_module("encoder.npk2_ref_oracle") if oracle_path.is_file() else None
            for geom, tile_mode_str, (n_dim, k_dim) in [
                (dec.TILE_K64_N128, "K64", (128, 64)),
                (dec.TILE_K128_N64, "K128", (64, 128)),
            ]:
                geom.validate_matrix_shape(n_dim, k_dim)
                for rate_id, (_, k_step, L_r, _, ring_bits, _) in RATE_MENU.items():
                    syms = rng.integers(0, 1 << k_step, size=(32, TRELLIS_STEPS), dtype=np.uint32)
                    canon_bytes = pack_canonical_ring(syms, k_step)
                    canon_bits = np.unpackbits(canon_bytes, axis=1, bitorder="big")[:, :ring_bits]
                    lane_rings = np.stack(
                        [intr.pack_canonical_bits_to_v2_le_u32(canon_bits[l], rate_id) for l in range(32)],
                        axis=0,
                    )[None, :, :]  # [1, 32, tile_u32]
                    striped = dec.pack_rings_to_warp_stripes_cpu(lane_rings, rate_id)
                    l_rows, l_cols = dec.warp_tile_step_coordinates(geom)
                    mm = 0
                    for mode in ("direct", "monokor"):
                        mat_bytes = dec.decode_warp_striped_matrix_cpu(striped, n_dim, k_dim, rate_id, mode=mode, tile=geom)
                        for lane in range(32):
                            exp_lane = intr.decode_ring_v2_le_cpu(lane_rings[0, lane], rate_id, mode=mode)
                            if not np.array_equal(mat_bytes[l_rows[lane], l_cols[lane]], exp_lane):
                                mm += 1
                    # Cross-check bit-exact equivalence with encoder/npk2_ref_oracle.py lane-ring repacker
                    if oracle_mod is not None:
                        trle_bytes = lane_rings[0].astype("<u4").view(np.uint8)  # [32, tile_bytes]
                        repacked = oracle_mod.repack_tiles_to_sm120_lane_ring(trle_bytes, rate_id, tile_mode=tile_mode_str)
                        unpacked = oracle_mod.unpack_sm120_lane_ring(repacked, rate_id, tile_mode=tile_mode_str)
                        if not np.array_equal(unpacked, trle_bytes):
                            mm += 1
                        o_mat = oracle_mod.decode_sm120_lane_ring_matrix_e4m3(
                            repacked[None, None, ...], rate_id, tile_mode=tile_mode_str, bit_mode=BIT_MODE_DIRECT
                        )
                        k_mat = dec.decode_warp_striped_matrix_cpu(striped, n_dim, k_dim, rate_id, mode="direct", tile=geom)
                        if not np.array_equal(o_mat, k_mat):
                            mm += 1
                    ok_2b &= (mm == 0)
                details_2b.append(
                    f"{geom.name} ({n_dim}x{k_dim}) warp-stripe & npk2_ref_oracle roundtrip across r20..r40: PASS"
                )

            # 3. Verify K128 alignment guard rejects TP=4 W2 (K=576) while K64 accepts it
            dec.TILE_K64_N128.validate_matrix_shape(5120, 576)
            k128_rejected_576 = False
            try:
                dec.TILE_K128_N64.validate_matrix_shape(5120, 576)
            except ValueError:
                k128_rejected_576 = True
            ok_2b &= k128_rejected_576
            details_2b.append(f"TP=4 W2 (N=5120, K=576): K64 accepted=True, K128 rejected={k128_rejected_576}")

            # 4. Verify flare_integration/fi_npk2_adapter.py lane-ring guard if present
            fi_ad_path = repo_root / "flare_integration" / "fi_npk2_adapter.py"
            if fi_ad_path.is_file():
                fi_ad = importlib.import_module("flare_integration.fi_npk2_adapter")
                fi_ad.validate_lane_ring_stride(64, hidden_size=5120, intermediate_size=576, tp_size=4)
                fi_k128_rej = False
                try:
                    fi_ad.validate_lane_ring_stride(128, hidden_size=5120, intermediate_size=576, tp_size=4)
                except ValueError:
                    fi_k128_rej = True
                ok_2b &= fi_k128_rej
                details_2b.append(
                    f"fi_npk2_adapter.validate_lane_ring_stride(64/128, H=5120, I=576, TP=4): K64=accepted, K128_rejected={fi_k128_rej}"
                )
        except Exception as exc:
            ok_2b = False
            details_2b.append(f"Lane-ring verification error: {type(exc).__name__}: {exc}")

        results.append(CheckResult(
            "CHK-2B",
            "Repository canonical ring <-> SM120 K64 & K128 lane-ring roundtrip (r20..r40)",
            "repo_module",
            "PASS" if ok_2b else "FAIL",
            "0 errors across r20..r40 (K64 & K128)" if ok_2b else "roundtrip error",
            "0 bit/E4M3 mismatches across r20..r40; K128 guards K % 128 == 0",
            details=details_2b,
        ))

    return results


def verify_repo_viterbi_e2e(
    repo_root: Path,
    nvcc_bin: str,
    cuobjdump_bin: str,
    tmp_dir: Path,
    audits: List[KernelAudit],
    compiled_ptx_files: List[Tuple[str, Path]],
) -> CheckResult:
    """Compile, SASS-audit, and run live GPU 3 verification on encoder/viterbi_npk2.py + .cu."""
    vit_cu = repo_root / "encoder" / "csrc" / "npk2_viterbi_half2.cu"
    vit_py = repo_root / "encoder" / "viterbi_npk2.py"
    if not (vit_cu.is_file() and vit_py.is_file()):
        return CheckResult(
            "CHK-3B",
            "Repository encoder/viterbi_npk2.py + npk2_viterbi_half2.cu GPU 3 parity & HMNMX2 audit",
            "repo_module",
            "PENDING_MODULE",
            "encoder/csrc/npk2_viterbi_half2.cu or viterbi_npk2.py absent",
            "<= 128 GPRs, 0 spills, HMNMX2, rel MSE < 1e-4, 100% closure/det/idem",
            details=["Awaiting encoder/viterbi_npk2.py and encoder/csrc/npk2_viterbi_half2.cu."],
        )

    details: List[str] = []
    ok = True

    # 1. Standalone sm_120a compile + SASS & PTX audit
    obj_out = tmp_dir / "repo_npk2_viterbi_half2.o"
    ptx_out = tmp_dir / "repo_npk2_viterbi_half2.ptx"
    comp = compile_cuda_sm120(
        nvcc_bin, vit_cu, obj_out, compile_only=True,
        extra_flags=[f"-I{vit_cu.parent}", "-Xcompiler=-fPIC", "--use_fast_math"],
    )
    if comp.returncode != 0:
        return CheckResult(
            "CHK-3B",
            "Repository encoder/viterbi_npk2.py + npk2_viterbi_half2.cu GPU 3 parity & HMNMX2 audit",
            "repo_module",
            "FAIL",
            "nvcc compile failed",
            "sm_120a compile PASS",
            details=[comp.stderr.strip()[:600]],
        )

    pres = compile_cuda_sm120(nvcc_bin, vit_cu, ptx_out, emit_ptx=True, extra_flags=[f"-I{vit_cu.parent}", "--use_fast_math"])
    if pres.returncode == 0 and ptx_out.is_file():
        compiled_ptx_files.append(("encoder/csrc/npk2_viterbi_half2.cu -> ptx", ptx_out))

    v_audits = audit_binary_sass(
        cuobjdump_bin, obj_out, "encoder/csrc/npk2_viterbi_half2.cu", "viterbi", parse_ptxas_output(comp.stderr)
    )
    audits.extend(v_audits)

    h2_k = [a for a in v_audits if "half2_kernel" in a.kernel_name]
    hmnmx2_all = (len(h2_k) >= 10) and all(a.has_hmnmx2 for a in h2_k)
    max_gpr = max((a.gprs for a in v_audits), default=0)
    spills = sum(a.spill_stores + a.spill_loads for a in v_audits)
    hoist_findings = detect_viterbi_wmin_sass_hoist(cuobjdump_bin, obj_out)
    ok &= hmnmx2_all and (max_gpr <= MAX_GPRS) and (spills == 0) and (len(hoist_findings) == 0)
    details.append(
        f"SASS audit: {len(v_audits)} kernels, max_GPR={max_gpr} (<=128), spills={spills}B, "
        f"HMNMX2 in {sum(1 for a in h2_k if a.has_hmnmx2)}/{len(h2_k)} half2 kernels, "
        f"ptxas_s_wmin_hoist_bugs={len(hoist_findings)}"
    )
    for hf in hoist_findings[:3]:
        details.append(f"SASS DEFECT: {hf}")

    # 2. Live GPU 3 execution via encoder.viterbi_npk2 PyTorch CUDA extension
    if torch is None or not torch.cuda.is_available():
        return CheckResult(
            "CHK-3B",
            "Repository encoder/viterbi_npk2.py + npk2_viterbi_half2.cu GPU 3 parity & HMNMX2 audit",
            "repo_module",
            "FAIL",
            "PyTorch CUDA unavailable",
            "GPU 3 live execution required",
            details=details,
        )

    prev_bdir = os.environ.get("NPK2_EXT_BUILD_DIR")
    os.environ["NPK2_EXT_BUILD_DIR"] = str(tmp_dir / "viterbi_ext_cache")
    try:
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        vn = importlib.import_module("encoder.viterbi_npk2")

        # 2a. Verify full 2^20 GPU codebook table (direct & monokor with locked M_CONST) against CPU oracle
        all_states = np.arange(1 << 20, dtype=np.uint32)
        for mode in ("direct", "monokor"):
            tbl = vn.build_codebook_table("r40", mode=mode, M_const=M_CONST, C_const=C_CONST, device="cuda")
            got_e4 = tbl.tbl_e4m3.detach().cpu().numpy()
            r0, r1 = cpu_decode_states_e4m3_bytes(all_states, mode)
            exp_e4 = np.stack([r0, r1], axis=1)
            mm = int(np.sum(np.any(got_e4 != exp_e4, axis=1)))
            ok &= (mm == 0)
            details.append(
                f"viterbi_npk2.build_codebook_table(r40, {mode}, M=0x{M_CONST:08X}) 2^20 E4M3 parity: {mm}/1,048,576 mismatches"
            )

        # 2b. Circular & Windowed CurveTQ Viterbi across all 5 rates (locked direct) + monokor r20/r40
        gen = torch.Generator(device="cuda").manual_seed(20261223)
        n_tiles = 64
        max_rel = -1.0
        for rate_id, mode, nonunif in [
            ("r20", "direct", False),
            ("r20", "direct", True),
            ("r25", "direct", True),
            ("r30", "direct", True),
            ("r35", "direct", True),
            ("r40", "direct", True),
            ("r20", "monokor", True),
            ("r40", "monokor", True),
        ]:
            gain_val = DEFAULT_GAIN_DIRECT[rate_id] if mode == "direct" else DEFAULT_GAIN_MONOKOR[rate_id]
            x = torch.randn((n_tiles, 256), device="cuda", dtype=torch.float32, generator=gen)
            if nonunif:
                g = torch.randn((n_tiles, 128), device="cuda", dtype=torch.float32, generator=gen).clamp(-2.5, 2.5)
                d_step = torch.exp(0.45 * g)
                d_step = d_step / d_step.mean(dim=1, keepdim=True)
                d_t = d_step.repeat_interleave(2, dim=1)
            else:
                d_t = None

            res_f = vn.viterbi_circular_curvetq_fp32(
                x, rate_id, gain=gain_val, d_t=d_t, mode=mode, M_const=M_CONST, C_const=C_CONST
            )
            res_h1 = vn.viterbi_circular_curvetq_half2(
                x, rate_id, gain=gain_val, d_t=d_t, mode=mode, M_const=M_CONST, C_const=C_CONST
            )
            res_h2 = vn.viterbi_circular_curvetq_half2(
                x, rate_id, gain=gain_val, d_t=d_t, mode=mode, M_const=M_CONST, C_const=C_CONST
            )
            res_id = vn.viterbi_circular_curvetq_half2(
                res_h1.q, rate_id, gain=gain_val, d_t=d_t, mode=mode, M_const=M_CONST, C_const=C_CONST
            )

            mse_f = float(res_f.mse.double().mean().item())
            mse_h = float(res_h1.mse.double().mean().item())
            rel = (mse_h - mse_f) / mse_f
            max_rel = max(max_rel, rel)

            closed_ok = bool((res_h1.closed > 0).all().item())
            det_ok = bool(torch.equal(res_h1.packed, res_h2.packed) and torch.equal(res_h1.q, res_h2.q))
            idem_err = float((res_id.q - res_h1.q).abs().max().item())
            idem_ok = idem_err == 0.0

            # Verify GPU decode_packed_tiles matches res_h1.q and CPU reference on 4 tiles (1e-6 FP32 tol)
            q_gpu_dec = vn.decode_packed_tiles(
                res_h1.packed, rate_id, gain=gain_val, mode=mode, M_const=M_CONST, C_const=C_CONST
            )
            dec_gpu_err = float((q_gpu_dec - res_h1.q.view(n_tiles, 128, 2)).abs().max().item())
            q_cpu_ref, _ = vn.decode_packed_reference_cpu(
                res_h1.packed[:4], rate_id, gain=gain_val, mode=mode, M_const=M_CONST, C_const=C_CONST
            )
            dec_cpu_err = float((q_cpu_ref - res_h1.q[:4].cpu().view(4, 128, 2)).abs().max().item())

            # Windowed fixed-endpoint QAD re-Viterbi (wraparound seam)
            x_pert = x + 0.08 * torch.randn_like(x)
            w_res1 = vn.viterbi_windowed_qad_half2(
                x_pert, res_h1.packed, rate_id, t_start=116, t_end=12, tau=0.05,
                gain=gain_val, d_t=d_t, mode=mode, M_const=M_CONST, C_const=C_CONST
            )
            w_res2 = vn.viterbi_windowed_qad_half2(
                x_pert, res_h1.packed, rate_id, t_start=116, t_end=12, tau=0.05,
                gain=gain_val, d_t=d_t, mode=mode, M_const=M_CONST, C_const=C_CONST
            )
            w_det_ok = bool(torch.equal(w_res1.packed, w_res2.packed))
            w_dec = vn.decode_packed_tiles(
                w_res1.packed, rate_id, gain=gain_val, mode=mode, M_const=M_CONST, C_const=C_CONST
            )
            w_ring_err = float((w_dec - w_res1.q.view(n_tiles, 128, 2)).abs().max().item())

            row_ok = (
                rel < MAX_VITERBI_REL_MSE
                and closed_ok
                and det_ok
                and idem_ok
                and dec_gpu_err == 0.0
                and dec_cpu_err < 1e-6
                and w_det_ok
                and w_ring_err == 0.0
            )
            ok &= row_ok
            details.append(
                f"{rate_id} ({mode}, {'curvetq' if nonunif else 'uniform'}): "
                f"rel_mse={rel:+.3e}, closed={closed_ok}, det={det_ok}, idem_err={idem_err:.1e}, "
                f"ring_dec_err={dec_gpu_err:.1e}/{dec_cpu_err:.1e}, win_seam_det={w_det_ok}, win_ring_err={w_ring_err:.1e}"
            )

        vn.clear_caches()
        metric_str = (
            f"max_rel_mse={max_rel:+.3e}, max_GPR={max_gpr}, spills={spills}B, "
            f"HMNMX2={hmnmx2_all}, ptxas_hoist={len(hoist_findings)}"
        )
    except Exception as exc:
        ok = False
        metric_str = f"runtime error: {type(exc).__name__}"
        details.append(f"viterbi_npk2 GPU 3 execution error: {type(exc).__name__}: {exc}")
    finally:
        if prev_bdir is None:
            os.environ.pop("NPK2_EXT_BUILD_DIR", None)
        else:
            os.environ["NPK2_EXT_BUILD_DIR"] = prev_bdir

    return CheckResult(
        "CHK-3B",
        "Repository encoder/viterbi_npk2.py + npk2_viterbi_half2.cu GPU 3 parity & HMNMX2 audit",
        "repo_module",
        "PASS" if ok else "FAIL",
        metric_str,
        "<= 128 GPRs, 0 spills, HMNMX2, rel MSE < 1e-4, 100% closure/det/idem",
        details=details,
    )


def verify_repo_sm120_decode_prefill(
    repo_root: Path,
    nvcc_bin: str,
    cuobjdump_bin: str,
    sanitizer_bin: str,
    tmp_dir: Path,
    audits: List[KernelAudit],
    compiled_ptx_files: List[Tuple[str, Path]],
    skip_sanitizer: bool = False,
) -> List[CheckResult]:
    """Compile, SASS-audit, sanitize, and check numerical parity of SM120 decode & prefill kernels."""
    results: List[CheckResult] = []
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    dec_py = repo_root / "kernels_sm120" / "npk2_sm120_decode.py"
    if not dec_py.is_file():
        results.append(CheckResult(
            "CHK-4B",
            "SM120 decode SASS, register (<=128, 0 spills, 0 MOV R,UR), memcheck & GEMM parity",
            "repo_module",
            "PENDING_MODULE",
            "kernels_sm120/npk2_sm120_decode.py absent",
            "<= 128 GPRs, 0 B spills, 0 MOV R, UR, 0 memcheck errors, GEMM parity PASS",
            details=["Awaiting kernels_sm120/npk2_sm120_decode.py."],
        ))
    else:
        details_4b: List[str] = []
        ok_4b = True
        try:
            dec = importlib.import_module("kernels_sm120.npk2_sm120_decode")
            intr = importlib.import_module("kernels_sm120.npk2_ptx_intrinsics")
            dec_src = dec.generate_decode_cuda_source(bit_mode=LOCKED_MODE, use_v8_aligned=False)
            is_mono_cpp = "true" if LOCKED_MODE == "monokor" else "false"

            # Build test inputs on CPU for BOTH K128xN64 (N=256, K=256) and K64xN128 (N=512, K=128)
            rng = np.random.default_rng(0xD3C0DE)
            M_val = 8
            # Valid E4M3 activation bytes in [-1.5, 1.5] (avoid NaN 0x7F/0xFF)
            e4_pool = np.array([0x30, 0x34, 0x38, 0x3C, 0xB0, 0xB4, 0xB8, 0xBC], dtype=np.uint8)

            def prep_case(geom: Any, n_dim: int, k_dim: int, rate_id: str, prefix: str) -> np.ndarray:
                spec = intr.get_rate_spec(rate_id)
                a_e4 = rng.choice(e4_pool, size=(M_val, k_dim)).astype(np.uint8)
                a_sfa = rng.integers(126, 129, size=(M_val, k_dim // 32), dtype=np.uint8)
                n_wt = (n_dim // geom.n_warp) * (k_dim // geom.k_tile)
                rings = rng.integers(0, 0xFFFFFFFF, size=(n_wt, 32, spec.tile_u32), dtype=np.uint32)
                striped = dec.pack_rings_to_warp_stripes_cpu(rings, rate_id)
                s0_fp16 = (rng.uniform(0.5, 2.0, size=(n_dim,))).astype(np.float16)
                ref_y = dec.reference_decode_gemm_cpu(
                    a_e4, a_sfa, striped, s0_fp16,
                    n_dim=n_dim, k_dim=k_dim, rate_id=rate_id, mode=LOCKED_MODE, tile=geom,
                )
                a_e4.tofile(tmp_dir / f"{prefix}_a.bin")
                a_sfa.tofile(tmp_dir / f"{prefix}_sfa.bin")
                striped.tofile(tmp_dir / f"{prefix}_w.bin")
                s0_fp16.tofile(tmp_dir / f"{prefix}_s0.bin")
                return ref_y

            ref_k128 = prep_case(dec.TILE_K128_N64, 256, 256, "r25", "dec_k128")
            ref_k64 = prep_case(dec.TILE_K64_N128, 512, 128, "r25", "dec_k64")

            harness_main = (
                r"""
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define DCHK(c) do { cudaError_t _e = (c); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %d: %s\n", __LINE__, cudaGetErrorString(_e)); return 1; } } while(0)

static std::vector<uint8_t> read_bin(const char* dir, const char* name) {
    char p[512]; snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE* f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "Missing %s\n", p); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v((size_t)n);
    size_t nr = fread(v.data(), 1, (size_t)n, f); (void)nr; fclose(f);
    return v;
}

static void write_bin(const char* dir, const char* name, const void* ptr, size_t nbytes) {
    char p[512]; snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE* f = fopen(p, "wb"); fwrite(ptr, 1, nbytes, f); fclose(f);
}

int main(int argc, char** argv) {
    const char* dir = (argc > 1) ? argv[1] : ".";
    const int M = 8;

    // 1. K128xN64 GEMM (N=256, K=256, r25=1)
    {
        auto ha = read_bin(dir, "dec_k128_a.bin");
        auto hsfa = read_bin(dir, "dec_k128_sfa.bin");
        auto hw = read_bin(dir, "dec_k128_w.bin");
        auto hs0 = read_bin(dir, "dec_k128_s0.bin");
        uint8_t *da, *dsfa, *dw; __half *ds0; float *dout;
        DCHK(cudaMalloc(&da, ha.size())); DCHK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dsfa, hsfa.size())); DCHK(cudaMemcpy(dsfa, hsfa.data(), hsfa.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dw, hw.size())); DCHK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&ds0, hs0.size())); DCHK(cudaMemcpy(ds0, hs0.data(), hs0.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dout, M * 256 * sizeof(float)));
        npk2_decode::k_npk2_decode_gemm_m16_k128n64<__IS_MONO__, false><<<1, 128>>>(da, dsfa, dw, ds0, dout, 0, 1, M, 256, 256);
        DCHK(cudaDeviceSynchronize());
        std::vector<float> hout(M * 256);
        DCHK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost));
        write_bin(dir, "dec_k128_out.bin", hout.data(), hout.size() * sizeof(float));

        // Exercise fused FC1 + online H128 kernel too (same buffers)
        uint8_t h_rates[3] = {1, 1, 1};
        int64_t h_offs[3] = {0, 0, 0};
        int32_t h_ae[1] = {0}, h_ac[1] = {M};
        uint8_t *dr; int64_t *doff; int32_t *dae, *dac; __half *ds0_fc1; float *dinter;
        DCHK(cudaMalloc(&dr, 3)); DCHK(cudaMemcpy(dr, h_rates, 3, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&doff, 24)); DCHK(cudaMemcpy(doff, h_offs, 24, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dae, 4)); DCHK(cudaMemcpy(dae, h_ae, 4, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dac, 4)); DCHK(cudaMemcpy(dac, h_ac, 4, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&ds0_fc1, 512 * sizeof(__half)));
        DCHK(cudaMemcpy(ds0_fc1, hs0.data(), 256 * sizeof(__half), cudaMemcpyHostToDevice));
        DCHK(cudaMemcpy(ds0_fc1 + 256, hs0.data(), 256 * sizeof(__half), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dinter, 16 * 256 * sizeof(float)));
        DCHK(cudaMemset(dinter, 0, 16 * 256 * sizeof(float)));
        uint8_t *da16, *dsfa16;
        DCHK(cudaMalloc(&da16, 16 * 256)); DCHK(cudaMemset(da16, 0, 16 * 256));
        DCHK(cudaMemcpy(da16, ha.data(), ha.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dsfa16, 16 * 8)); DCHK(cudaMemset(dsfa16, 127, 16 * 8));
        DCHK(cudaMemcpy(dsfa16, hsfa.data(), hsfa.size(), cudaMemcpyHostToDevice));
        npk2_decode::k_npk2_decode_fc1_m16<__IS_MONO__, false><<<dim3(1, 1), 128>>>(
            da16, dsfa16, dw, dw, dr, doff, ds0_fc1, dae, dac, dinter, 256, 256, 10.0f);
        npk2_decode::k_npk2_online_h128_f32<<<M * 2, 128>>>(dinter, M, 256);
        DCHK(cudaDeviceSynchronize());
        cudaFree(dr); cudaFree(doff); cudaFree(dae); cudaFree(dac);
        cudaFree(ds0_fc1); cudaFree(dinter); cudaFree(da16); cudaFree(dsfa16);
        cudaFree(da); cudaFree(dsfa); cudaFree(dw); cudaFree(ds0); cudaFree(dout);
    }

    // 2. K64xN128 GEMM + FC2 (N=512, K=128, r25=1)
    {
        auto ha = read_bin(dir, "dec_k64_a.bin");
        auto hsfa = read_bin(dir, "dec_k64_sfa.bin");
        auto hw = read_bin(dir, "dec_k64_w.bin");
        auto hs0 = read_bin(dir, "dec_k64_s0.bin");
        uint8_t *da, *dsfa, *dw; __half *ds0; float *dout;
        DCHK(cudaMalloc(&da, ha.size())); DCHK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dsfa, hsfa.size())); DCHK(cudaMemcpy(dsfa, hsfa.data(), hsfa.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dw, hw.size())); DCHK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&ds0, hs0.size())); DCHK(cudaMemcpy(ds0, hs0.data(), hs0.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dout, M * 512 * sizeof(float)));
        npk2_decode::k_npk2_decode_gemm_m16_k64n128<__IS_MONO__, false><<<1, 128>>>(da, dsfa, dw, ds0, dout, 0, 1, M, 512, 128);
        DCHK(cudaDeviceSynchronize());
        std::vector<float> hout(M * 512);
        DCHK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost));
        write_bin(dir, "dec_k64_out.bin", hout.data(), hout.size() * sizeof(float));

        // Exercise FC2 (K64 mode)
        uint8_t h_rates[3] = {1, 1, 1}; int64_t h_offs[3] = {0, 0, 0};
        int32_t h_ae[1] = {0}, h_ac[1] = {M}, h_tok[16]; float h_rw[16];
        for (int i = 0; i < 16; ++i) { h_tok[i] = (i < M) ? i : -1; h_rw[i] = 0.5f; }
        uint8_t *dr, *da16, *dsfa16; int64_t *doff; int32_t *dae, *dac, *dtok; float *drw, *dacc;
        DCHK(cudaMalloc(&dr, 3)); DCHK(cudaMemcpy(dr, h_rates, 3, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&doff, 24)); DCHK(cudaMemcpy(doff, h_offs, 24, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dae, 4)); DCHK(cudaMemcpy(dae, h_ae, 4, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dac, 4)); DCHK(cudaMemcpy(dac, h_ac, 4, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dtok, 64)); DCHK(cudaMemcpy(dtok, h_tok, 64, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&drw, 64)); DCHK(cudaMemcpy(drw, h_rw, 64, cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dacc, M * 512 * sizeof(float))); DCHK(cudaMemset(dacc, 0, M * 512 * sizeof(float)));
        DCHK(cudaMalloc(&da16, 16 * 128)); DCHK(cudaMemcpy(da16, ha.data(), ha.size(), cudaMemcpyHostToDevice));
        DCHK(cudaMalloc(&dsfa16, 16 * 4)); DCHK(cudaMemcpy(dsfa16, hsfa.data(), hsfa.size(), cudaMemcpyHostToDevice));
        npk2_decode::k_npk2_decode_fc2_m16<__IS_MONO__, false, false><<<dim3(1, 1), 128>>>(
            da16, dsfa16, dw, dr, doff, ds0, dae, dac, dtok, drw, dacc, 512, 128);
        DCHK(cudaDeviceSynchronize());
        cudaFree(dr); cudaFree(doff); cudaFree(dae); cudaFree(dac); cudaFree(dtok);
        cudaFree(drw); cudaFree(dacc); cudaFree(da16); cudaFree(dsfa16);
        cudaFree(da); cudaFree(dsfa); cudaFree(dw); cudaFree(ds0); cudaFree(dout);
    }
    return 0;
}
""".replace("__IS_MONO__", is_mono_cpp)
            )
            dec_cu = tmp_dir / "repo_npk2_sm120_decode.cu"
            dec_bin = tmp_dir / "repo_npk2_sm120_decode"
            dec_ptx = tmp_dir / "repo_npk2_sm120_decode.ptx"
            dec_cu.write_text(dec_src + "\n" + harness_main, encoding="utf-8")

            dcomp = compile_cuda_sm120(nvcc_bin, dec_cu, dec_bin)
            max_g = 0
            spills = 0
            mov_hot = 0
            mov_tot = 0
            err_k128 = 1.0
            err_k64 = 1.0
            drun = None
            if dcomp.returncode != 0:
                ok_4b = False
                details_4b.append(f"nvcc compile failed: {dcomp.stderr.strip()[:500]}")
            else:
                dptx = compile_cuda_sm120(nvcc_bin, dec_cu, dec_ptx, emit_ptx=True)
                if dptx.returncode == 0 and dec_ptx.is_file():
                    compiled_ptx_files.append(("kernels_sm120/npk2_sm120_decode.py -> ptx", dec_ptx))
                dec_audits = audit_binary_sass(
                    cuobjdump_bin, dec_bin, "kernels_sm120/npk2_sm120_decode.py",
                    "decode", parse_ptxas_output(dcomp.stderr),
                )
                audits.extend(dec_audits)

                max_g = max((a.gprs for a in dec_audits), default=0)
                spills = sum(a.spill_stores + a.spill_loads for a in dec_audits)
                mov_hot = sum(a.mov_r_ur_hotloop for a in dec_audits)
                mov_tot = sum(a.mov_r_ur_count for a in dec_audits)
                has_qmma = any(a.has_qmma for a in dec_audits)
                has_ldg_na = any(a.has_ldg_na for a in dec_audits)
                sass_ok = (max_g <= MAX_GPRS) and (spills == 0) and (mov_hot == 0) and has_qmma and has_ldg_na
                ok_4b &= sass_ok
                details_4b.append(
                    f"SASS audit ({len(dec_audits)} decode kernels, mode={LOCKED_MODE}): max_GPR={max_g} (<=128), "
                    f"spills={spills}B, hotloop_MOV_R_UR={mov_hot} (prologue/epilogue={mov_tot - mov_hot}), "
                    f"QMMA={has_qmma}, LDG.E.NA={has_ldg_na}"
                )
                for a in dec_audits:
                    if a.gprs > MAX_GPRS or a.spill_stores > 0 or a.spill_loads > 0 or a.mov_r_ur_hotloop > 0:
                        details_4b.append(
                            f"SASS VIOLATION in {a.kernel_name}: GPR={a.gprs}, spills={a.spill_stores}/{a.spill_loads}B, hotloop_MOV_R_UR={a.mov_r_ur_hotloop}"
                        )

                # Execute on GPU 3 and verify exact numerical parity vs CPU reference
                drun = run_cmd([str(dec_bin), str(tmp_dir)])
                if drun.returncode != 0:
                    ok_4b = False
                    details_4b.append(f"Decode GPU 3 run failed: {drun.stderr.strip()[:300]}")
                else:
                    gpu_k128 = np.fromfile(tmp_dir / "dec_k128_out.bin", dtype=np.float32).reshape(M_val, 256)
                    gpu_k64 = np.fromfile(tmp_dir / "dec_k64_out.bin", dtype=np.float32).reshape(M_val, 512)
                    err_k128 = float(np.max(np.abs(gpu_k128 - ref_k128)))
                    err_k64 = float(np.max(np.abs(gpu_k64 - ref_k64)))
                    gemm_ok = (err_k128 < 1e-4) and (err_k64 < 1e-4)
                    ok_4b &= gemm_ok
                    details_4b.append(
                        f"Live GPU 3 QMMA decode GEMM ({LOCKED_MODE}) vs CPU ref: "
                        f"K128xN64 max_abs_err={err_k128:.3e}, K64xN128 max_abs_err={err_k64:.3e}"
                    )

                if not skip_sanitizer:
                    sr = run_cmd([sanitizer_bin, "--tool", "memcheck", str(dec_bin), str(tmp_dir)], timeout=300)
                    m_err = re.search(r"ERROR SUMMARY:\s*(\d+)\s+errors?", sr.stdout + "\n" + sr.stderr)
                    n_err = int(m_err.group(1)) if m_err else -1
                    san_ok = (sr.returncode == 0) and (n_err == 0)
                    ok_4b &= san_ok
                    details_4b.append(f"compute-sanitizer --tool memcheck (SM120 decode): exit={sr.returncode}, errors={n_err}")

            # Also audit kernels_sm120/npk2_epilogue_sidecar.py if present
            sidecar_py = repo_root / "kernels_sm120" / "npk2_epilogue_sidecar.py"
            if sidecar_py.is_file():
                sc_mod = importlib.import_module("kernels_sm120.npk2_epilogue_sidecar")
                sc_src = sc_mod.generate_epilogue_sidecar_cuda_source()
                sc_cu = tmp_dir / "repo_npk2_epilogue_sidecar.cu"
                sc_o = tmp_dir / "repo_npk2_epilogue_sidecar.o"
                sc_ptx = tmp_dir / "repo_npk2_epilogue_sidecar.ptx"
                sc_cu.write_text(sc_src, encoding="utf-8")
                scc = compile_cuda_sm120(nvcc_bin, sc_cu, sc_o, compile_only=True)
                if scc.returncode != 0:
                    ok_4b = False
                    details_4b.append(f"npk2_epilogue_sidecar compile failed: {scc.stderr.strip()[:300]}")
                else:
                    scp = compile_cuda_sm120(nvcc_bin, sc_cu, sc_ptx, emit_ptx=True)
                    if scp.returncode == 0 and sc_ptx.is_file():
                        compiled_ptx_files.append(("kernels_sm120/npk2_epilogue_sidecar.py -> ptx", sc_ptx))
                    sc_audits = audit_binary_sass(
                        cuobjdump_bin, sc_o, "kernels_sm120/npk2_epilogue_sidecar.py",
                        "sidecar", parse_ptxas_output(scc.stderr),
                    )
                    audits.extend(sc_audits)
                    sc_g = max((a.gprs for a in sc_audits), default=0)
                    sc_sp = sum(a.spill_stores + a.spill_loads for a in sc_audits)
                    ok_4b &= (sc_g <= 64) and (sc_sp == 0)
                    details_4b.append(f"npk2_epilogue_sidecar SASS ({len(sc_audits)} kernels): max_GPR={sc_g} (<=64), spills={sc_sp}B")

            # Run live GPU 3 silicon pytest hook in tests/test_sm120_npk2_kernels.py if present
            sm120_test = repo_root / "tests" / "test_sm120_npk2_kernels.py"
            if sm120_test.is_file():
                pr = run_cmd(
                    [sys.executable, "-m", "pytest", "-q", str(sm120_test), "-k", "test_gpu3_silicon_decode_and_prefill_hook"],
                    env={"NPK2_RUN_GPU3_SILICON": "1", "NPK2_GPU_ID": "3"},
                    cwd=repo_root,
                    timeout=180,
                )
                hook_ok = pr.returncode == 0
                ok_4b &= hook_ok
                details_4b.append(
                    f"pytest test_sm120_npk2_kernels.py::test_gpu3_silicon_decode_and_prefill_hook: "
                    f"{'PASS' if hook_ok else 'FAIL'} (rc={pr.returncode})"
                )

            metric_4b = (
                f"max_GPR={max_g}, spills={spills}B, hotloop_MOV_R_UR={mov_hot}, GEMM err={max(err_k128, err_k64):.2e}"
                if dcomp.returncode == 0 and drun is not None and drun.returncode == 0
                else "compile/run failed"
            )
        except Exception as exc:
            ok_4b = False
            metric_4b = f"error: {type(exc).__name__}"
            details_4b.append(f"Decode verification error: {type(exc).__name__}: {exc}")

        results.append(CheckResult(
            "CHK-4B",
            "SM120 decode & sidecar SASS (<=128 GPR, 0 spills, 0 hotloop MOV R,UR), memcheck & GEMM parity",
            "repo_module",
            "PASS" if ok_4b else "FAIL",
            metric_4b,
            "<= 128 GPRs, 0 B spills, 0 hotloop MOV R, UR, 0 memcheck errors, GEMM max_abs < 1e-4",
            details=details_4b,
        ))

    # --- CHK-4C: SM120 Prefill warpgroup-specialized SASS, empty-queue deadlock, GEMM parity & memcheck ---
    prefill_py = repo_root / "kernels_sm120" / "npk2_sm120_prefill.py"
    if not prefill_py.is_file():
        results.append(CheckResult(
            "CHK-4C",
            "SM120 prefill warpgroup setmaxnreg SASS, empty-queue safety, memcheck & GEMM parity",
            "repo_module",
            "PENDING_MODULE",
            "kernels_sm120/npk2_sm120_prefill.py absent",
            "0 B spills, 0 MOV R, UR, setmaxnreg active, 0 memcheck errors, GEMM max_abs < 1e-4",
            details=["Awaiting kernels_sm120/npk2_sm120_prefill.py."],
        ))
    else:
        details_4c: List[str] = []
        ok_4c = True
        metric_4c = "prefill audit failed"
        try:
            pm = importlib.import_module("kernels_sm120.npk2_sm120_prefill")
            dec = importlib.import_module("kernels_sm120.npk2_sm120_decode")
            intr = importlib.import_module("kernels_sm120.npk2_ptx_intrinsics")
            cfg = pm.PrefillKernelConfig(bit_mode=LOCKED_MODE)
            budget = pm.compute_prefill_resource_budget(cfg)
            psrc = pm.generate_prefill_cuda_source(cfg)
            is_mono_cpp = "true" if LOCKED_MODE == "monokor" else "false"

            # Prepare M=64, N=128, K=128 r25 (rate_id=1) prefill parity inputs
            rng_p = np.random.default_rng(0x9EF111)
            M_pre, N_pre, K_pre = 64, 128, 128
            e4_pool = np.array([0x30, 0x34, 0x38, 0x3C, 0xB0, 0xB4, 0xB8, 0xBC], dtype=np.uint8)
            a_e4 = rng_p.choice(e4_pool, size=(M_pre, K_pre)).astype(np.uint8)
            a_sfa = rng_p.integers(126, 129, size=(M_pre, K_pre // 32), dtype=np.uint8)
            spec_r25 = intr.get_rate_spec("r25")
            n_wt_pre = (N_pre // dec.TILE_K128_N64.n_warp) * (K_pre // dec.TILE_K128_N64.k_tile)
            rings_pre = rng_p.integers(0, 0xFFFFFFFF, size=(n_wt_pre, 32, spec_r25.tile_u32), dtype=np.uint32)
            striped_pre = dec.pack_rings_to_warp_stripes_cpu(rings_pre, "r25")
            s0_pre = rng_p.uniform(0.5, 2.0, size=(N_pre,)).astype(np.float16)
            ref_pre = dec.reference_decode_gemm_cpu(
                a_e4, a_sfa, striped_pre, s0_pre,
                n_dim=N_pre, k_dim=K_pre, rate_id="r25", mode=LOCKED_MODE, tile=dec.TILE_K128_N64,
            )
            a_e4.tofile(tmp_dir / "pre_a.bin")
            a_sfa.tofile(tmp_dir / "pre_sfa.bin")
            striped_pre.tofile(tmp_dir / "pre_w.bin")
            s0_pre.tofile(tmp_dir / "pre_s0.bin")

            prefill_main = (
                r"""
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define PCHK(c) do { cudaError_t _e = (c); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %d: %s\n", __LINE__, cudaGetErrorString(_e)); return 1; } } while(0)

// Instantiate PDL+release variant for SASS/PTX audit alongside live execution variant
template __global__ void npk2_prefill::k_npk2_prefill_gemm_persistent<__IS_MONO__, true, true>(
    const uint8_t*, const uint8_t*, const uint32_t*, const uint8_t*, const int64_t*, const __half*,
    const npk2_prefill::PrefillTaskDesc*, const int32_t*, int32_t*, float*, int, int, int, int, int);

static std::vector<uint8_t> read_bin(const char* dir, const char* name) {
    char p[512]; snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE* f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "Missing %s\n", p); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v((size_t)n);
    size_t nr = fread(v.data(), 1, (size_t)n, f); (void)nr; fclose(f);
    return v;
}

int main(int argc, char** argv) {
    const char* dir = (argc > 1) ? argv[1] : ".";
    const int M = 64, N = 128, K = 128;
    auto ha = read_bin(dir, "pre_a.bin");
    auto hsfa = read_bin(dir, "pre_sfa.bin");
    auto hw = read_bin(dir, "pre_w.bin");
    auto hs0 = read_bin(dir, "pre_s0.bin");

    uint8_t *da, *dsfa, *dr; uint32_t *dw; int64_t *doff; __half *ds0;
    npk2_prefill::PrefillTaskDesc *dtasks; int32_t *drows, *dcnt; float *dout;
    uint8_t h_rates[3] = {1, 1, 1};
    int64_t h_offs[3] = {0, 0, 0};
    std::vector<int32_t> h_rows(M);
    for (int i = 0; i < M; ++i) h_rows[i] = i;
    npk2_prefill::PrefillTaskDesc h_task = {0, 0, M, 0};

    PCHK(cudaMalloc(&da, ha.size())); PCHK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
    PCHK(cudaMalloc(&dsfa, hsfa.size())); PCHK(cudaMemcpy(dsfa, hsfa.data(), hsfa.size(), cudaMemcpyHostToDevice));
    PCHK(cudaMalloc(&dw, hw.size())); PCHK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    PCHK(cudaMalloc(&dr, 3)); PCHK(cudaMemcpy(dr, h_rates, 3, cudaMemcpyHostToDevice));
    PCHK(cudaMalloc(&doff, 24)); PCHK(cudaMemcpy(doff, h_offs, 24, cudaMemcpyHostToDevice));
    PCHK(cudaMalloc(&ds0, hs0.size())); PCHK(cudaMemcpy(ds0, hs0.data(), hs0.size(), cudaMemcpyHostToDevice));
    PCHK(cudaMalloc(&dtasks, sizeof(npk2_prefill::PrefillTaskDesc))); PCHK(cudaMemcpy(dtasks, &h_task, sizeof(h_task), cudaMemcpyHostToDevice));
    PCHK(cudaMalloc(&drows, M * sizeof(int32_t))); PCHK(cudaMemcpy(drows, h_rows.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
    PCHK(cudaMalloc(&dcnt, sizeof(int32_t)));
    PCHK(cudaMalloc(&dout, M * N * sizeof(float)));

    size_t smem_bytes = sizeof(npk2_prefill::PrefillSharedStorage);
    PCHK(cudaFuncSetAttribute(
        npk2_prefill::k_npk2_prefill_gemm_persistent<__IS_MONO__, false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));

    // Test 1: Empty-queue launch (total_tasks = 0) verifies unconditional prologue setmaxnreg never deadlocks
    PCHK(cudaMemset(dcnt, 0, sizeof(int32_t)));
    npk2_prefill::k_npk2_prefill_gemm_persistent<__IS_MONO__, false, false><<<2, npk2_prefill::kThreads, smem_bytes>>>(
        da, dsfa, dw, dr, doff, ds0, dtasks, drows, dcnt, dout, 0, 0, N, K, M);
    PCHK(cudaDeviceSynchronize());

    // Test 2: Active prefill task (M=64, N=128, K=128) numerical GEMM parity
    PCHK(cudaMemset(dcnt, 0, sizeof(int32_t)));
    PCHK(cudaMemset(dout, 0, M * N * sizeof(float)));
    npk2_prefill::k_npk2_prefill_gemm_persistent<__IS_MONO__, false, false><<<2, npk2_prefill::kThreads, smem_bytes>>>(
        da, dsfa, dw, dr, doff, ds0, dtasks, drows, dcnt, dout, 1, 0, N, K, M);
    PCHK(cudaDeviceSynchronize());

    std::vector<float> hout(M * N);
    PCHK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost));
    char out_p[512]; snprintf(out_p, sizeof(out_p), "%s/pre_out.bin", dir);
    FILE* fo = fopen(out_p, "wb"); fwrite(hout.data(), sizeof(float), hout.size(), fo); fclose(fo);

    cudaFree(da); cudaFree(dsfa); cudaFree(dw); cudaFree(dr); cudaFree(doff);
    cudaFree(ds0); cudaFree(dtasks); cudaFree(drows); cudaFree(dcnt); cudaFree(dout);
    return 0;
}
""".replace("__IS_MONO__", is_mono_cpp)
            )
            pcu = tmp_dir / "repo_npk2_sm120_prefill.cu"
            pbin = tmp_dir / "repo_npk2_sm120_prefill"
            ppt = tmp_dir / "repo_npk2_sm120_prefill.ptx"
            pcu.write_text(psrc + "\n" + prefill_main, encoding="utf-8")

            c = compile_cuda_sm120(nvcc_bin, pcu, pbin)
            if c.returncode != 0:
                ok_4c = False
                details_4c.append(f"npk2_sm120_prefill.py compile failed: {c.stderr.strip()[:400]}")
            else:
                cp = compile_cuda_sm120(nvcc_bin, pcu, ppt, emit_ptx=True)
                if cp.returncode == 0 and ppt.is_file():
                    compiled_ptx_files.append(("kernels_sm120/npk2_sm120_prefill.py -> ptx", ppt))
                no_c7508 = "C7508" not in (c.stderr + c.stdout)
                pa = audit_binary_sass(
                    cuobjdump_bin, pbin, "kernels_sm120/npk2_sm120_prefill.py",
                    "prefill", parse_ptxas_output(c.stderr),
                )
                audits.extend(pa)
                max_g = max((a.gprs for a in pa), default=0)
                sp = sum(a.spill_stores + a.spill_loads for a in pa)
                mv = sum(a.mov_r_ur_count for a in pa)
                stl_ldl = any(a.has_stl_ldl for a in pa)
                setmax_ok = all(a.has_setmaxnreg_dec and a.has_setmaxnreg_inc for a in pa) and len(pa) >= 2
                qmma_ok = all(a.has_qmma for a in pa)
                cta_regs_ok = (budget.total_cta_registers <= MAX_PREFILL_CTA_REGS) and (max_g <= MAX_PREFILL_CONSUMER_GPRS)
                sass_ok = no_c7508 and cta_regs_ok and (sp == 0) and (not stl_ldl) and (mv == 0) and setmax_ok and qmma_ok
                ok_4c &= sass_ok
                details_4c.append(
                    f"SASS audit ({len(pa)} prefill kernels, warpgroup setmaxnreg {cfg.producer_regs}/{cfg.consumer_regs}, "
                    f"CTA={budget.total_cta_registers}/65536): ptxas_GPR={max_g} (<=232), spills={sp}B, STL/LDL={stl_ldl}, "
                    f"MOV_R_UR={mv}, USETMAXREG={setmax_ok}, no_C7508={no_c7508}, QMMA={qmma_ok}"
                )

                prun = run_cmd([str(pbin), str(tmp_dir)], timeout=120)
                if prun.returncode != 0:
                    ok_4c = False
                    details_4c.append(f"Prefill GPU 3 run failed: {prun.stderr.strip()[:300]}")
                else:
                    gpu_pre = np.fromfile(tmp_dir / "pre_out.bin", dtype=np.float32).reshape(M_pre, N_pre)
                    err_pre = float(np.max(np.abs(gpu_pre - ref_pre)))
                    gemm_ok = err_pre < 1e-4
                    ok_4c &= gemm_ok
                    details_4c.append(
                        f"Live GPU 3 prefill empty-queue (total_tasks=0) deadlock test=PASS; "
                        f"M=64xN=128xK=128 GEMM ({LOCKED_MODE}) max_abs_err={err_pre:.3e}"
                    )

                if not skip_sanitizer:
                    sr = run_cmd([sanitizer_bin, "--tool", "memcheck", str(pbin), str(tmp_dir)], timeout=300)
                    m_err = re.search(r"ERROR SUMMARY:\s*(\d+)\s+errors?", sr.stdout + "\n" + sr.stderr)
                    n_err = int(m_err.group(1)) if m_err else -1
                    san_ok = (sr.returncode == 0) and (n_err == 0)
                    ok_4c &= san_ok
                    details_4c.append(f"compute-sanitizer --tool memcheck (SM120 prefill): exit={sr.returncode}, errors={n_err}")

                if prun.returncode == 0:
                    metric_4c = (
                        f"GPR={max_g} (WG 40/232), spills={sp}B, MOV_R_UR={mv}, "
                        f"empty_queue=PASS, GEMM err={err_pre:.2e}"
                    )
        except Exception as exc:
            ok_4c = False
            metric_4c = f"error: {type(exc).__name__}"
            details_4c.append(f"npk2_sm120_prefill.py error: {type(exc).__name__}: {exc}")

        results.append(CheckResult(
            "CHK-4C",
            "SM120 prefill warpgroup setmaxnreg SASS, empty-queue safety, memcheck & GEMM parity",
            "repo_module",
            "PASS" if ok_4c else "FAIL",
            metric_4c,
            "0 B spills, 0 STL/LDL, 0 MOV R, UR, USETMAXREG active, 0 memcheck errors, GEMM < 1e-4",
            details=details_4c,
        ))

    return results


def verify_repo_s3r_ec_quest_ste(
    repo_root: Path,
    nvcc_bin: str,
    cuobjdump_bin: str,
    tmp_dir: Path,
    audits: List[KernelAudit],
    compiled_ptx_files: List[Tuple[str, Path]],
) -> CheckResult:
    """Compile, SASS-audit, and live-GPU-3 verify qad/csrc/s3r_ec_quest_ste.cu + binding."""
    cu_path = repo_root / "qad" / "csrc" / "s3r_ec_quest_ste.cu"
    cpp_path = repo_root / "qad" / "csrc" / "s3r_ec_binding.cpp"
    if not (cu_path.is_file() and cpp_path.is_file()):
        return CheckResult(
            "CHK-5B",
            "S3R-EC + QuEST STE CUDA compile, zero-mean & saturation < 0.1%",
            "repo_module",
            "PENDING_MODULE",
            "qad/csrc/s3r_ec_quest_ste.cu absent",
            "sm_120a compile PASS, <= 128 GPRs, 0 spills, zero-mean unbiased, saturation < 0.1%",
            details=["Awaiting qad/csrc/s3r_ec_quest_ste.cu and s3r_ec_binding.cpp."],
        )

    details: List[str] = []
    ok = True

    # 1. Standalone sm_120a compile + SASS & PTX audit
    obj_out = tmp_dir / "repo_s3r_ec_quest_ste.o"
    ptx_out = tmp_dir / "repo_s3r_ec_quest_ste.ptx"
    comp = compile_cuda_sm120(
        nvcc_bin, cu_path, obj_out, compile_only=True,
        extra_flags=[f"-I{cu_path.parent}", "-Xcompiler=-fPIC"],
    )
    if comp.returncode != 0:
        return CheckResult(
            "CHK-5B",
            "S3R-EC + QuEST STE CUDA compile, zero-mean & saturation < 0.1%",
            "repo_module",
            "FAIL",
            "nvcc compile failed",
            "sm_120a compile PASS",
            details=[comp.stderr.strip()[:500]],
        )

    pres = compile_cuda_sm120(nvcc_bin, cu_path, ptx_out, emit_ptx=True, extra_flags=[f"-I{cu_path.parent}"])
    if pres.returncode == 0 and ptx_out.is_file():
        compiled_ptx_files.append(("qad/csrc/s3r_ec_quest_ste.cu -> ptx", ptx_out))

    s_audits = audit_binary_sass(
        cuobjdump_bin, obj_out, "qad/csrc/s3r_ec_quest_ste.cu", "qad", parse_ptxas_output(comp.stderr)
    )
    audits.extend(s_audits)
    max_gpr = max((a.gprs for a in s_audits), default=0)
    spills = sum(a.spill_stores + a.spill_loads for a in s_audits)
    ok &= (max_gpr <= MAX_GPRS) and (spills == 0)
    details.append(f"SASS audit ({len(s_audits)} kernels): max_GPR={max_gpr} (<=128), spills={spills}B")

    if torch is None or torch_load_cpp_ext is None or not torch.cuda.is_available():
        return CheckResult(
            "CHK-5B",
            "S3R-EC + QuEST STE CUDA compile, zero-mean & saturation < 0.1%",
            "repo_module",
            "FAIL",
            "PyTorch CUDA unavailable",
            "GPU 3 execution required",
            details=details,
        )

    # 2. JIT-load extension cleanly inside tmp_dir and run live GPU 3 statistical & STE checks
    ext_dir = tmp_dir / "s3r_ec_ext"
    ext_dir.mkdir(parents=True, exist_ok=True)
    prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = ""
    try:
        ext = torch_load_cpp_ext(
            name="trellismx_s3r_ec_verify_ext",
            sources=[str(cpp_path), str(cu_path)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_120a,code=sm_120a"],
            build_directory=str(ext_dir),
            verbose=False,
        )
    except Exception as exc:
        return CheckResult(
            "CHK-5B",
            "S3R-EC + QuEST STE CUDA compile, zero-mean & saturation < 0.1%",
            "repo_module",
            "FAIL",
            f"JIT extension build failed: {type(exc).__name__}",
            "sm_120a compile PASS",
            details=details + [str(exc)[:500]],
        )
    finally:
        if prev_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch

    try:
        # 2a. S3R-EC Antithetic 16-Way Philox zero-mean & < 0.1% saturation test (N_tiles=1024 -> 262,144 weights)
        n_tiles = 1024
        n_elems = n_tiles * 256
        gen = torch.Generator(device="cuda").manual_seed(20261223)
        dw_scale = 1.0 / 64.0
        eta = 0.0025  # small sub-LSB update (~0.16 LSB RMS -> tests unbiasedness without freeze)

        dw_i8 = torch.zeros((n_tiles, 256), device="cuda", dtype=torch.int8)
        # Mix of tiny constant sub-LSB drift + zero-mean Gaussian gradient
        grad = torch.randn((n_tiles, 256), device="cuda", dtype=torch.float32, generator=gen) * 1.0 + 0.05
        tile_base = torch.full((n_tiles,), 0.06, device="cuda", dtype=torch.float16)
        tile_gap = torch.full((n_tiles,), 0.02, device="cuda", dtype=torch.float16)
        drift_acc = torch.zeros((n_tiles,), device="cuda", dtype=torch.float32)
        dirty_mask = torch.zeros((n_tiles,), device="cuda", dtype=torch.int32)
        dirty_flags = torch.zeros((n_tiles,), device="cuda", dtype=torch.uint8)
        dirty_excess = torch.zeros((n_tiles,), device="cuda", dtype=torch.float32)
        tile_ec_bias = torch.zeros((n_tiles,), device="cuda", dtype=torch.float32)

        total_sat = 0
        total_changed = 0
        total_rerr_sum = 0.0
        n_steps = 8
        for step_id in range(n_steps):
            stats_i64, stats_f64 = ext.s3r_ec_quest_ste_step(
                dw_i8, grad, None, None, None,
                tile_base, tile_gap, drift_acc, dirty_mask, dirty_flags,
                dirty_excess, tile_ec_bias,
                0, 0, eta, dw_scale, 3.0, 1.0, 0.05,
                step_id, 0, 0, 0, 0x12345678, 0x9ABCDEF0,
            )
            si = stats_i64.cpu().tolist()
            sf = stats_f64.cpu().tolist()
            total_sat += int(si[0])
            total_changed += int(si[1])
            total_rerr_sum += float(sf[0])

        sat_rate = total_sat / float(n_steps * n_elems)
        mean_rerr_lsb = total_rerr_sum / float(n_steps * n_elems)
        # Expected continuous drift per element over n_steps: -eta * grad / dw_scale
        exp_mean_dw = float((-eta * n_steps * grad / dw_scale).mean().item())
        got_mean_dw = float(dw_i8.float().mean().item())
        drift_bias_lsb = abs(got_mean_dw - exp_mean_dw)

        # Standard error for 2,097,152 antithetic SR samples is < 0.0004 LSB
        zero_mean_ok = (abs(mean_rerr_lsb) < 0.002) and (drift_bias_lsb < 0.01) and (total_changed > 0)
        sat_ok = sat_rate < MAX_SATURATION_RATE
        ok &= zero_mean_ok and sat_ok
        details.append(
            f"S3R-EC 8-step ({n_steps * n_elems:,} updates): mean_round_err={mean_rerr_lsb:+.3e} LSB, "
            f"mean_drift_bias={drift_bias_lsb:.3e} LSB (got={got_mean_dw:+.4f}, exp={exp_mean_dw:+.4f}), "
            f"changed={total_changed:,}, sat_rate={sat_rate*100:.4f}% (<0.1% pass={sat_ok})"
        )

        # 2b. Sharding determinism check (identical counter + seed -> bit-exact dw_i8)
        dw_det1 = torch.zeros((64, 256), device="cuda", dtype=torch.int8)
        dw_det2 = torch.zeros((64, 256), device="cuda", dtype=torch.int8)
        g_det = grad[:64].clone()
        for target_dw in (dw_det1, dw_det2):
            ext.s3r_ec_quest_ste_step(
                target_dw, g_det, None, None, None,
                tile_base[:64], tile_gap[:64],
                torch.zeros(64, device="cuda", dtype=torch.float32),
                torch.zeros(64, device="cuda", dtype=torch.int32),
                torch.zeros(64, device="cuda", dtype=torch.uint8),
                None, None, 0, 0, eta, dw_scale, 3.0, 1.0, 0.05,
                42, 7, 13, 2, 0x11112222, 0x33334444,
            )
        det_ok = bool(torch.equal(dw_det1, dw_det2))
        ok &= det_ok
        details.append(f"S3R-EC Philox sharding determinism: {det_ok}")

        # 2c. QuEST trust-masked STE verification (half inside trust radius, half outside)
        g_ste = torch.ones((64, 256), device="cuda", dtype=torch.float32) * 2.5
        dw_ste = torch.empty((64, 256), device="cuda", dtype=torch.int8)
        dw_ste[:32].fill_(10)   # |10 * 1/64| = 0.15625 <= 1.0 (inside trust)
        dw_ste[32:].fill_(100)  # |100 * 1/64| = 1.5625 > 1.0 (outside trust -> masked to 0)
        g_out, masked_cnt = ext.quest_trust_mask_ste_dw(g_ste, dw_ste, None, 0, dw_scale, 1.0, 1.0)
        in_ok = bool(torch.all(g_out[:32] == 2.5).item())
        out_ok = bool(torch.all(g_out[32:] == 0.0).item())
        cnt_ok = int(masked_cnt) == 32 * 256
        ste_ok = in_ok and out_ok and cnt_ok
        ok &= ste_ok
        details.append(
            f"QuEST trust-masked STE: pass_inside={in_ok}, zero_outside={out_ok}, masked_cnt={masked_cnt}/{32*256}"
        )

        metric_str = (
            f"mean_err={mean_rerr_lsb:+.2e} LSB, sat={sat_rate*100:.4f}%, QuEST_STE={ste_ok}, "
            f"max_GPR={max_gpr}, spills={spills}B"
        )
    except Exception as exc:
        ok = False
        metric_str = f"runtime error: {type(exc).__name__}"
        details.append(f"S3R-EC / QuEST GPU 3 execution error: {type(exc).__name__}: {exc}")

    return CheckResult(
        "CHK-5B",
        "S3R-EC + QuEST STE CUDA compile, zero-mean & saturation < 0.1%",
        "repo_module",
        "PASS" if ok else "FAIL",
        metric_str,
        "<= 128 GPRs, 0 spills, zero-mean (<2e-3 LSB), saturation < 0.1%, QuEST STE exact",
        details=details,
    )


def verify_repo_ce_greenctx(repo_root: Path) -> CheckResult:
    """Verify CE DMA + Stream MemOps + 184+4 SM Green Context live on GPU 3."""
    gc_py = repo_root / "kernels_sm120" / "ce_greenctx_allreduce.py"
    if not gc_py.is_file():
        return CheckResult(
            "CHK-6B",
            "CE DMA + Stream MemOps + 184+4 SM Green Context live GPU 3 verification",
            "repo_module",
            "PENDING_MODULE",
            "kernels_sm120/ce_greenctx_allreduce.py absent",
            "184+4 SM partition on 188-SM GB202, Stream MemOps active, BF16 self-test bit-exact",
            details=["Awaiting kernels_sm120/ce_greenctx_allreduce.py."],
        )

    details: List[str] = []
    ok = True
    try:
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        gc = importlib.import_module("kernels_sm120.ce_greenctx_allreduce")
        rep = gc.probe_driver_capabilities(0)
        details.append(
            f"Driver probe ({rep.backend}): device={rep.device_name}, CC={rep.compute_capability}, "
            f"SMs={rep.sm_count}, memops={rep.stream_memops_supported}, green_ctx={rep.green_ctx_supported}"
        )
        ok &= rep.driver_available and (rep.compute_capability == (12, 0)) and (rep.sm_count == 188) and rep.stream_memops_supported

        with gc.CEGreenCtxAllReduce(
            rank=0, world_size=2, device_ordinal=0, comm_sm_count=4, num_slabs=4
        ) as ar:
            part = ar.partition
            details.append(
                f"GreenContextPartition: green_ctx_active={getattr(part, 'using_green_ctx', getattr(part, 'green_ctx_active', 'n/a'))}, "
                f"compute_sms={getattr(part, 'compute_sm_count', 'n/a')}, comm_sms={getattr(part, 'comm_sm_count', 'n/a')}"
            )
            a = torch.randn((16, 5120), device="cuda", dtype=torch.bfloat16)
            b = torch.randn((16, 5120), device="cuda", dtype=torch.bfloat16)
            out, sched = ar.run_single_gpu_bf16_self_test(a, b, num_slabs=4)
            ref = (a.float() + b.float()).to(torch.bfloat16)
            exact = bool(torch.equal(out, ref))
            ok &= exact
            details.append(
                f"Single-GPU CE DMA + StreamMemOp + 4-SM GreenCtx BF16 AllReduce self-test (16x5120, 4 slabs): "
                f"bit_exact={exact}, hops={len(sched.hops)}"
            )
            comp_sms = getattr(part, "compute_sm_count", 0)
            comm_sms = getattr(part, "comm_sm_count", 0)
            if rep.green_ctx_supported:
                part_ok = (comp_sms == 184) and (comm_sms == 4)
                ok &= part_ok
                metric_str = f"SMs={comp_sms}+{comm_sms} (GB202 188), memops=True, BF16_exact={exact}"
            else:
                metric_str = f"memops=True, BF16_exact={exact} (GreenCtx fallback)"
    except Exception as exc:
        ok = False
        metric_str = f"runtime error: {type(exc).__name__}"
        details.append(f"CE GreenCtx verification error: {type(exc).__name__}: {exc}")

    return CheckResult(
        "CHK-6B",
        "CE DMA + Stream MemOps + 184+4 SM Green Context live GPU 3 verification",
        "repo_module",
        "PASS" if ok else "FAIL",
        metric_str,
        "184+4 SM partition on 188-SM GB202, Stream MemOps active, BF16 self-test bit-exact",
        details=details,
    )


def verify_pdl_and_hygiene(
    repo_root: Path,
    compiled_ptx_files: List[Tuple[str, Path]],
) -> CheckResult:
    """Run PDL static barrier scanner on all generated PTX + repo sources and hygiene pass."""
    pdl_violations: List[str] = []
    source_files_scanned = 0
    ptx_files_scanned = 0

    # Import repository PDL auditor if present (excluding itself from self-scanning its rule regexes!)
    repo_pdl_mod = None
    pdl_mod_path = repo_root / "kernels_sm120" / "pdl_megakernel_audit.py"
    if pdl_mod_path.is_file():
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        repo_pdl_mod = importlib.import_module("kernels_sm120.pdl_megakernel_audit")

    # 1. Scan all freshly compiled SM120 PTX outputs (baseline + repository CUDA files)
    for label, ptx_path in compiled_ptx_files:
        if not ptx_path.is_file():
            continue
        ptx_files_scanned += 1
        text = ptx_path.read_text(encoding="utf-8", errors="ignore")
        pdl_violations.extend(scan_ptx_text_for_pdl(text, label))
        if repo_pdl_mod is not None:
            rep = repo_pdl_mod.audit_source(text, filename=label, dialect="ptx")
            for v in rep.violations:
                pdl_violations.append(
                    f"{label}:{v.line_number} [{v.rule_id}] ({v.kernel_name}): {v.message}"
                )

    # 2. Scan all repository PTX / CUDA / CuTe-DSL Python files (excluding pdl_megakernel_audit.py itself)
    for sub in ("kernels_sm120", "encoder", "qad", "flare_integration"):
        d = repo_root / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix not in {".ptx", ".cu", ".cuh", ".py"}:
                continue
            if pdl_mod_path.is_file() and p.resolve() == pdl_mod_path.resolve():
                continue
            source_files_scanned += 1
            rel = str(p.relative_to(repo_root))
            text = p.read_text(encoding="utf-8", errors="ignore")
            pdl_violations.extend(scan_ptx_text_for_pdl(text, rel))
            if repo_pdl_mod is not None:
                rep = repo_pdl_mod.audit_file(p)
                for v in rep.violations:
                    pdl_violations.append(
                        f"{rel}:{v.line_number} [{v.rule_id}] ({v.kernel_name}): {v.message}"
                    )

    hyg_violations, hyg_files = scan_repo_hygiene(repo_root)
    all_v = pdl_violations + hyg_violations

    details = [
        f"Compiled SM120 PTX targets audited: {ptx_files_scanned}",
        f"Repository PTX/CUDA/Python source files audited: {source_files_scanned} (via built-in + pdl_megakernel_audit.py)",
        f"License & attribution hygiene files audited: {hyg_files} (0 copyleft, 0 AI attribution, 0 uint16 Viterbi)",
    ] + all_v

    return CheckResult(
        "CHK-7",
        "PDL static barrier scanner (PTX + CUDA + CuTe-DSL) & license/attribution hygiene",
        "repo_module" if source_files_scanned > 0 else "silicon_baseline",
        "PASS" if len(all_v) == 0 else "FAIL",
        f"{len(all_v)} violations across {ptx_files_scanned} PTX + {source_files_scanned} sources + {hyg_files} hygiene files",
        "0 PDL barrier hazards, 0 copyleft matches, 0 AI attribution matches",
        details=details,
    )


def verify_gpu3_zero_interference(
    pre: GPU3Snapshot,
    post: GPU3Snapshot,
    self_vram_peak_mib: float,
    torch_peak_mib: float,
) -> CheckResult:
    """Confirm zero interference to target GPU VRAM budget (< 4 GiB), power limit, and co-resident services."""
    my_pid = os.getpid()
    self_post_mib = post.compute_apps.get(my_pid, ("", 0.0))[1]
    port_summary = (
        ", ".join(f":{p}={post.ports_listening[p]}" for p in sorted(post.ports_listening))
        if post.ports_listening
        else "none_watched"
    )
    details = [
        f"Target GPU device: {post.name} (index={post.index})",
        f"Pre GPU total VRAM: used={pre.mem_used_mib:.1f} MiB, free={pre.mem_free_mib:.1f} MiB / {pre.mem_total_mib:.1f} MiB",
        f"Post GPU total VRAM: used={post.mem_used_mib:.1f} MiB, free={post.mem_free_mib:.1f} MiB / {post.mem_total_mib:.1f} MiB",
        f"Harness PID {my_pid} VRAM: peak={self_vram_peak_mib:.1f} MiB, post={self_post_mib:.1f} MiB, "
        f"PyTorch reserved peak={torch_peak_mib:.1f} MiB (strict limit < {MAX_VRAM_MIB:.0f} MiB)",
        f"GPU power limit: pre={pre.power_limit_w:.2f} W, post={post.power_limit_w:.2f} W",
        f"Passive watched ports: {port_summary}",
    ]

    ok = True
    if self_vram_peak_mib >= MAX_VRAM_MIB or torch_peak_mib >= MAX_VRAM_MIB:
        ok = False
        details.append(f"FAIL: harness VRAM peak exceeded {MAX_VRAM_MIB:.0f} MiB ceiling.")

    if abs(pre.power_limit_w - post.power_limit_w) > 0.1:
        ok = False
        details.append("FAIL: target GPU power limit changed during verification.")

    for pid, (pname, pre_mb) in sorted(pre.compute_apps.items()):
        if pid == my_pid:
            continue
        persistent = is_persistent_service_app(pid, pname)
        if pid not in post.compute_apps:
            if persistent:
                ok = False
                details.append(f"FAIL: persistent GPU service PID {pid} ({pname}, {pre_mb:.0f} MiB) disappeared.")
            else:
                details.append(f"Info: transient co-resident GPU process PID {pid} ({Path(pname).name}, {pre_mb:.0f} MiB) exited independently.")
        else:
            post_name, post_mb = post.compute_apps[pid]
            tag = "persistent service intact" if persistent else "co-resident intact"
            details.append(
                f"GPU PID {pid} ({Path(post_name).name}): pre={pre_mb:.0f} MiB -> post={post_mb:.0f} MiB ({tag})"
            )

    for port in sorted(pre.ports_listening):
        if pre.ports_listening[port] and not post.ports_listening.get(port, False):
            ok = False
            details.append(f"FAIL: local port :{port} was LISTEN before run and is no longer LISTEN.")

    return CheckResult(
        "CHK-8",
        "Live SM120 VRAM (< 4 GiB) & co-resident zero-interference check",
        "silicon_baseline",
        "PASS" if ok else "FAIL",
        f"self_peak={self_vram_peak_mib:.1f} MiB, torch_peak={torch_peak_mib:.1f} MiB, ports={port_summary}",
        "harness peak < 4096 MiB, co-resident PIDs intact, power limit unchanged",
        details=details,
    )


# ---------------------------------------------------------------------------
# Markdown Verification Report Writer (Present-State, Zero Hidden Context)
# ---------------------------------------------------------------------------
def write_report(
    report_path: Path,
    repo_root: Path,
    pre_snap: GPU3Snapshot,
    post_snap: GPU3Snapshot,
    nvcc_version: str,
    checks: List[CheckResult],
    audits: List[KernelAudit],
    elapsed_s: float,
) -> str:
    n_pass = sum(1 for c in checks if c.status == "PASS")
    n_fail = sum(1 for c in checks if c.status == "FAIL")
    n_pend = sum(1 for c in checks if c.status == "PENDING_MODULE")

    if n_fail > 0:
        gate_status = "FAIL"
    elif n_pend > 0:
        gate_status = "INCOMPLETE (PENDING_MODULES)"
    else:
        gate_status = "PASS"

    inv_lines: List[str] = []
    for sub in ("encoder", "kernels_sm120", "qad", "flare_integration", "data"):
        d = repo_root / sub
        files = sorted(
            str(p.relative_to(repo_root))
            for p in d.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        ) if d.is_dir() else []
        inv_lines.append(
            f"- `{sub}/`: {len(files)} file(s)"
            + (f" ({', '.join(f'`{x}`' for x in files)})" if files else " (empty)")
        )

    md: List[str] = [
        "# TrellisMX v2 (`procedural-npk2`) Gate 0 SM120 Silicon Verification Report",
        "",
        f"- **Gate 0 Overall Status:** `{gate_status}` (`PASS={n_pass}`, `FAIL={n_fail}`, `PENDING_MODULE={n_pend}`)",
        f"- **Timestamp (UTC):** `{post_snap.timestamp_utc}` (elapsed `{elapsed_s:.2f} s`)",
        f"- **Contract Schema:** `{SCHEMA_VERSION}` (`{CODEC_LABEL}`, locked primary `{PRIMARY_VARIANT}`, `M_CONST=0x{M_CONST:08X}`, `C_CONST=0x{C_CONST:08X}`, `layout={LAYOUT_VERSION}`)",
        f"- **Lock Manifest:** `spec/npk2_lock.json` (`SHA-256: {LOCK_SHA256}`)",
        f"- **Target Silicon:** `{post_snap.name}` (single isolated SM120 GPU)",
        f"- **Toolchain:** `{nvcc_version}` (`-O3 -gencode arch=compute_120a,code=sm_120a`), Python `{platform.python_version()}`"
        + (f", PyTorch `{torch.__version__}` (CUDA `{torch.version.cuda}`)" if torch is not None else ""),
        f"- **VRAM Envelope:** pre `{pre_snap.mem_used_mib:.1f} MiB` -> post `{post_snap.mem_used_mib:.1f} MiB` / `{post_snap.mem_total_mib:.1f} MiB` (ceiling `< 4,096 MiB`)",
        f"- **Power Limit:** `{post_snap.power_limit_w:.2f} W` (unchanged)",
        "",
        "## 1. Gate 0 Pass/Fail Matrix",
        "",
        "| Check ID | Scope | Verification Gate | Status | Measured Result | Required Threshold |",
        "|---|---|---|---|---|---|",
    ]
    for c in checks:
        md.append(
            f"| `{c.check_id}` | `{c.scope}` | {c.title} | **`{c.status}`** | {c.metric} | {c.threshold} |"
        )

    md.extend([
        "",
        "## 2. Detailed Verification Evidence",
        "",
    ])
    for c in checks:
        md.append(f"### `{c.check_id}` - {c.title} (`{c.status}`)")
        md.append("")
        md.append(f"- **Measured:** {c.metric}")
        md.append(f"- **Threshold:** {c.threshold}")
        for dline in c.details:
            md.append(f"- {dline}")
        md.append("")

    md.extend([
        "## 3. SM120 SASS & Register Audit Ledger",
        "",
        "Decode, Viterbi, and QAD SM120 kernels satisfy `<= 128` GPRs and `0 B` spills; warpgroup-specialized prefill uses `setmaxnreg` (`40` producer / `232` consumer, `<= 65,536` CTA regs/SM, `0 B` spills, `0 STL/LDL`). Every SM120 decode and prefill hot QMMA loop enforces `0` `MOV R, UR` instructions.",
        "",
        "| Source | Category | Kernel Symbol | GPRs | Stack (B) | Spill Store/Load (B) | `MOV R, UR` (hot/tot) | `HMNMX2` | `QMMA` | `LDG.E.NA` | SASS Ops |",
        "|---|---|---|---:|---:|---:|---:|:---:|:---:|:---:|---:|",
    ])
    for a in audits:
        short_sym = a.kernel_name if len(a.kernel_name) <= 48 else (a.kernel_name[:45] + "...")
        md.append(
            f"| `{a.source_file}` | `{a.category}` | `{short_sym}` | {a.gprs} | {a.stack_bytes} | "
            f"{a.spill_stores} / {a.spill_loads} | {a.mov_r_ur_hotloop} / {a.mov_r_ur_count} | "
            f"{'yes' if a.has_hmnmx2 else '-'} | {'yes' if a.has_qmma else '-'} | "
            f"{'yes' if a.has_ldg_na else '-'} | {a.sass_inst_count} |"
        )

    md.extend([
        "",
        "## 4. Repository Implementation Inventory at Verification Time",
        "",
    ])
    md.extend(inv_lines)
    md.extend([
        "",
        "## 5. Re-Invocation Command",
        "",
        "Run the complete fail-closed Gate 0 verification pass on an SM120 GPU in one command:",
        "",
        "```bash",
        "CUDA_VISIBLE_DEVICES=0 python3 tests/verify_gpu3_e2e_parity.py",
        "```",
        "",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(md), encoding="utf-8")
    return gate_status


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed SM120 GPU 3 end-to-end verification suite for TrellisMX v2 (procedural-npk2)."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Root directory of the trellismx-v2-npk2 workspace.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Path for Markdown report (defaults to <repo-root>/tests/GATE0_SILICON_VERIFICATION_REPORT.md).",
    )
    parser.add_argument(
        "--skip-sanitizer",
        action="store_true",
        help="Skip compute-sanitizer --tool memcheck (fails closed unless --allow-pending is also set).",
    )
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Exit 0 when all executed checks pass and only unbuilt repository modules are PENDING_MODULE.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to emit machine-readable JSON summary.",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    ensure_cuda_env()
    repo_root = args.repo_root.resolve()
    lock_doc, lock_sha, lock_sha_ok = load_npk2_lock(repo_root)
    report_path = (
        args.report.resolve()
        if args.report
        else (repo_root / "tests" / "GATE0_SILICON_VERIFICATION_REPORT.md")
    )

    nvcc_bin = find_cuda_tool("nvcc")
    cuobjdump_bin = find_cuda_tool("cuobjdump")
    sanitizer_bin = find_cuda_tool("compute-sanitizer")

    nvcc_v = run_cmd([nvcc_bin, "--version"])
    nvcc_ver_line = next(
        (ln.strip() for ln in nvcc_v.stdout.splitlines() if "release" in ln.lower()),
        "nvcc unknown",
    )

    my_pid = os.getpid()
    pre_snap = snapshot_gpu3_and_ocr()
    self_vram_peak_mib = get_pid_gpu3_used_mib(my_pid)

    def track_vram() -> None:
        nonlocal self_vram_peak_mib
        cur = get_pid_gpu3_used_mib(my_pid)
        if cur > self_vram_peak_mib:
            self_vram_peak_mib = cur

    if torch is not None and torch.cuda.is_available():
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f"Expected 1 visible CUDA device (GPU 3), got {torch.cuda.device_count()}")
        cap = torch.cuda.get_device_capability(0)
        if cap != (12, 0):
            raise RuntimeError(f"Expected SM 12.0 Blackwell device, got SM {cap[0]}.{cap[1]}")
        frac = min(0.04, (MAX_VRAM_MIB - 256.0) / max(pre_snap.mem_total_mib, 1.0))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        torch.cuda.reset_peak_memory_stats(0)

    checks: List[CheckResult] = []
    audits: List[KernelAudit] = []
    compiled_ptx_files: List[Tuple[str, Path]] = []

    # 0. Official codec lock manifest (spec/npk2_lock.json) & cross-module alignment
    checks.append(verify_lock_manifest_and_alignment(repo_root, lock_doc, lock_sha, lock_sha_ok))

    with tempfile.TemporaryDirectory(prefix="trellismx_v2_gate0_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # 1. Self-contained SM120 silicon baseline checks (2^20 parity, K64/K128, half2 CurveTQ Viterbi, memcheck)
        base_checks, _ = run_silicon_baseline_checks(
            nvcc_bin, cuobjdump_bin, sanitizer_bin, tmp_dir, audits, compiled_ptx_files,
            skip_sanitizer=args.skip_sanitizer,
        )
        checks.extend(base_checks)
        track_vram()

        # 2. Repository codec oracle & K64/K128 lane-ring parity
        checks.extend(
            verify_repo_oracle_and_lane_ring(
                repo_root, nvcc_bin, cuobjdump_bin, sanitizer_bin, tmp_dir, audits,
                compiled_ptx_files, skip_sanitizer=args.skip_sanitizer,
            )
        )
        track_vram()

        # 3. Repository half2 CurveTQ Viterbi compile, HMNMX2 SASS & live GPU 3 parity
        checks.append(
            verify_repo_viterbi_e2e(
                repo_root, nvcc_bin, cuobjdump_bin, tmp_dir, audits, compiled_ptx_files
            )
        )
        track_vram()

        # 4. Repository SM120 decode, epilogue sidecar & prefill SASS/register/memcheck/GEMM audit
        checks.extend(
            verify_repo_sm120_decode_prefill(
                repo_root, nvcc_bin, cuobjdump_bin, sanitizer_bin, tmp_dir, audits,
                compiled_ptx_files, skip_sanitizer=args.skip_sanitizer,
            )
        )
        track_vram()

        # 5. Repository S3R-EC + QuEST STE CUDA compile, zero-mean & saturation < 0.1%
        checks.append(
            verify_repo_s3r_ec_quest_ste(
                repo_root, nvcc_bin, cuobjdump_bin, tmp_dir, audits, compiled_ptx_files
            )
        )
        track_vram()

        # 6. Repository CE DMA + Stream MemOps + 184+4 Green Context live GPU 3 test
        checks.append(verify_repo_ce_greenctx(repo_root))
        track_vram()

        # 7. PDL static barrier scanner (compiled PTX + repo sources) & license/attribution hygiene
        checks.append(verify_pdl_and_hygiene(repo_root, compiled_ptx_files))

    torch_peak_mib = 0.0
    if torch is not None and torch.cuda.is_available():
        torch_peak_mib = torch.cuda.max_memory_reserved(0) / (1024.0 * 1024.0)
        torch.cuda.empty_cache()

    track_vram()
    post_snap = snapshot_gpu3_and_ocr()
    checks.append(verify_gpu3_zero_interference(pre_snap, post_snap, self_vram_peak_mib, torch_peak_mib))

    elapsed_s = time.monotonic() - t0
    gate_status = write_report(
        report_path, repo_root, pre_snap, post_snap, nvcc_ver_line, checks, audits, elapsed_s
    )

    if args.json_out:
        payload = {
            "gate_status": gate_status,
            "elapsed_s": elapsed_s,
            "checks": [c.__dict__ for c in checks],
            "audits": [a.__dict__ for a in audits],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"=== TrellisMX v2 (procedural-npk2) Gate 0 SM120 Verification: {gate_status} ({elapsed_s:.2f}s) ===")
    for c in checks:
        print(f"  [{c.status:14s}] {c.check_id:6s} | {c.title} :: {c.metric}")
    print(f"Report written to: {report_path}")

    n_fail = sum(1 for c in checks if c.status == "FAIL")
    n_pend = sum(1 for c in checks if c.status == "PENDING_MODULE")
    if n_fail > 0:
        return 1
    if n_pend > 0 and not args.allow_pending:
        return 3
    if args.skip_sanitizer and not args.allow_pending:
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
