"""8x H100 full-weight 543.6B windowed discrete QAD engine for procedural-npk2.

Implements:
  - Pinned host-RAM int8 dW master storage (506.25 GiB total across 543.58B
    routed weights = 63.28 GiB/GPU = 1.582 GiB/GPU/layer across 40 layers on
    8x H100), with local NUMA node pinning (NUMA 0 for GPUs 0-3, NUMA 1 for
    GPUs 4-7), explicit host RAM + /dev/shm budget accounting, single-owner
    EP=8 shard validation, and optional chunked NVMe snapshot persistence.
  - Double-buffered asynchronous H2D/D2H layer streaming (at most 2 active
    layer staging slots on GPU; zero BF16 gradient accumulation buffers).
  - Antithetic 16-way Philox S3R-EC stochastic rounding with native 16-bit
    thresholds paired antithetically (u_j, 1 - u_j) across adjacent weights,
    keyed globally by (seed, step, global_elem_idx, matrix_id, layer_id) for
    exact sharding determinism.
  - QuEST trust-masked STE blocking pinned Voronoi outlier gradients whenever
    |W_master - W_hat| > tau_trust * sigma_R, maintaining < 0.1% +/-127
    saturation per layer.
  - Cold-expert trust-ratio SGD capping step sizes by
    min(1.0, sqrt(n_tokens / n_ref)).
  - Certified dirty-tile gap tracking with top-K rate-weighted branch-cost
    budgeting (r40 = 16x r20 branch cost) to keep re-Viterbi bounded below
    2.0 s/step.
  - Tile-level full-ring (T=256) W_ldlq recovery directly on stored int8 dW
    with per-tile alpha bisection and zero Step-0 parity mismatches.
  - Integration with encoder.viterbi_npk2 half2 windowed fixed-endpoint
    re-Viterbi, 12-bit ring-seam excursion-split exact FP32 tau=0.05
    hysteresis under a diagonal curvature metric, periodic 64-step full-tile
    sweeps, frozen s0 during the discrete gate, and post-flip LLVQ Alg. 3
    Hessian s0 projection refit.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.cpp_extension import load as _load_cpp_extension

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from encoder.npk2_spec import (
    C_CONST,
    DEFAULT_GAIN,
    DEFAULT_GAIN_MONOKOR,
    LOCKED_MODE,
    M_CONST,
    PAL_HB16,
)


TILE_WEIGHTS = 256
TILE_STEPS = 128
STATE_BITS = 12
NUM_STATES = 4096
DEFAULT_M_CONST = M_CONST
DEFAULT_C_CONST = C_CONST

# DeepSeek-V4.1-Flash-1214 routed MoE geometry constants
DS41_NUM_LAYERS = 40
DS41_NUM_EXPERTS = 384
DS41_HIDDEN_SIZE = 5120
DS41_INTERMEDIATE_FULL = 2304
DS41_ROUTED_PARAMS_TOTAL = (
    DS41_NUM_LAYERS * DS41_NUM_EXPERTS * 3 * DS41_HIDDEN_SIZE * DS41_INTERMEDIATE_FULL
)  # 543,581,798,400 weights


@dataclass(frozen=True)
class RateProfile:
    rate_id: str
    bpw: float
    k_step: int
    window_bits: int
    tile_bytes: int
    gain_monokor: float
    gain_direct: float
    mse_monokor: float
    mse_direct: float

    @property
    def sigma_r_monokor(self) -> float:
        return math.sqrt(self.mse_monokor)

    @property
    def sigma_r_direct(self) -> float:
        return math.sqrt(self.mse_direct)

    @property
    def state_flush_steps(self) -> int:
        """Minimum consecutive shared steps needed to flush all 12 state bits."""
        return math.ceil(STATE_BITS / self.k_step)

    @property
    def branch_cost_weight(self) -> int:
        """Relative Viterbi branch work per step compared against r20 (k=4)."""
        return 1 << (self.k_step - 4)


RATE_PROFILES: Dict[str, RateProfile] = {
    "r20": RateProfile("r20", 2.0, 4, 16, 64, float(DEFAULT_GAIN_MONOKOR["r20"]), float(DEFAULT_GAIN["r20"]), 0.068090, 0.068876),
    "r25": RateProfile("r25", 2.5, 5, 17, 80, float(DEFAULT_GAIN_MONOKOR["r25"]), float(DEFAULT_GAIN["r25"]), 0.034875, 0.035049),
    "r30": RateProfile("r30", 3.0, 6, 18, 96, float(DEFAULT_GAIN_MONOKOR["r30"]), float(DEFAULT_GAIN["r30"]), 0.017825, 0.017908),
    "r35": RateProfile("r35", 3.5, 7, 19, 112, float(DEFAULT_GAIN_MONOKOR["r35"]), float(DEFAULT_GAIN["r35"]), 0.009284, 0.009319),
    "r40": RateProfile("r40", 4.0, 8, 20, 128, float(DEFAULT_GAIN_MONOKOR["r40"]), float(DEFAULT_GAIN["r40"]), 0.004832, 0.004875),
}

K_STEP_TO_PROFILE: Dict[int, RateProfile] = {p.k_step: p for p in RATE_PROFILES.values()}
MATRIX_NAME_TO_ID: Dict[str, int] = {"gate_proj": 0, "up_proj": 1, "down_proj": 2}
MATRIX_PREFIX_TO_ID: Dict[str, int] = {"gate": 0, "up": 1, "down": 2}
VALID_TILE_LAYOUTS: Tuple[str, ...] = ("linear", "n4k64")


def resolve_matrix_id(matrix_name: str) -> int:
    """Resolve canonical matrix ID (gate=0, up=1, down=2) including rate/TP-suffixed names."""
    if matrix_name in MATRIX_NAME_TO_ID:
        return MATRIX_NAME_TO_ID[matrix_name]
    prefix = matrix_name.split("_", 1)[0].lower()
    return MATRIX_PREFIX_TO_ID.get(prefix, 0)


def tile_tensor_n4_k64(mat: torch.Tensor) -> torch.Tensor:
    """Reshape a 2D [rows, cols] or 3D [E, rows, cols] tensor into N4 x K64 tiles [N_tiles, 256]."""
    if mat.dim() == 2:
        rows, cols = mat.shape
        if rows % 4 != 0 or cols % 64 != 0:
            raise ValueError(f"N4 x K64 tiling requires rows%4==0 and cols%64==0, got ({rows}, {cols})")
        return (
            mat.contiguous()
            .view(rows // 4, 4, cols // 64, 64)
            .permute(0, 2, 1, 3)
            .reshape(-1, TILE_WEIGHTS)
            .contiguous()
        )
    if mat.dim() == 3:
        e, rows, cols = mat.shape
        if rows % 4 != 0 or cols % 64 != 0:
            raise ValueError(f"N4 x K64 tiling requires rows%4==0 and cols%64==0, got ({e}, {rows}, {cols})")
        return (
            mat.contiguous()
            .view(e, rows // 4, 4, cols // 64, 64)
            .permute(0, 1, 3, 2, 4)
            .reshape(-1, TILE_WEIGHTS)
            .contiguous()
        )
    raise ValueError(f"tile_tensor_n4_k64 expects a 2D or 3D tensor, got shape {tuple(mat.shape)}")


def untile_tensor_n4_k64(
    tiles: torch.Tensor,
    rows: int,
    cols: int,
    *,
    num_experts: Optional[int] = None,
) -> torch.Tensor:
    """Inverse of tile_tensor_n4_k64: restore [N_tiles, 256] tiles to [rows, cols] or [E, rows, cols]."""
    if rows % 4 != 0 or cols % 64 != 0:
        raise ValueError(f"N4 x K64 untiling requires rows%4==0 and cols%64==0, got ({rows}, {cols})")
    elems_per_mat = rows * cols
    if tiles.numel() % elems_per_mat != 0:
        raise ValueError(
            f"tiles.numel() ({tiles.numel()}) is not divisible by rows*cols ({elems_per_mat})"
        )
    inferred_e = tiles.numel() // elems_per_mat
    e = inferred_e if num_experts is None else int(num_experts)
    if e != inferred_e:
        raise ValueError(f"num_experts={e} does not match tiles.numel()/(rows*cols)={inferred_e}")
    restored = (
        tiles.contiguous()
        .view(e, rows // 4, cols // 64, 4, 64)
        .permute(0, 1, 3, 2, 4)
        .reshape(e, rows, cols)
        .contiguous()
    )
    if num_experts is None and e == 1:
        return restored.squeeze(0)
    return restored


def _expand_row_vec_for_n4k64(
    row_vec: torch.Tensor, num_experts: int, rows: int, cols: int
) -> torch.Tensor:
    """Expand per-row [E, rows] values to 64-element sub-block entries matching N4 x K64 tile order."""
    return (
        row_vec.reshape(num_experts, rows // 4, 1, 4)
        .expand(num_experts, rows // 4, cols // 64, 4)
        .reshape(-1)
        .contiguous()
    )

_S3R_EXT = None
_VITERBI_NPK2_MOD = None
_VITERBI_NPK2_CHECKED = False
_CODEBOOK_CACHE: Dict[Tuple[int, int, int, int, float, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def resolve_rate_profile(rate: Union[str, int, RateProfile]) -> RateProfile:
    if isinstance(rate, RateProfile):
        return rate
    if isinstance(rate, int):
        if rate in K_STEP_TO_PROFILE:
            return K_STEP_TO_PROFILE[rate]
        raise ValueError(f"Unsupported integer k_step={rate}; expected 4..8")
    key = rate.lower().strip()
    if key in RATE_PROFILES:
        return RATE_PROFILES[key]
    raise ValueError(f"Unsupported rate={rate!r}; expected one of {tuple(RATE_PROFILES)}")


def _ensure_cuda_toolchain_env() -> None:
    if "CUDA_HOME" not in os.environ:
        for cand in ("/usr/local/cuda", "/usr/local/cuda-13.2", "/usr/local/cuda-12.8"):
            if Path(cand, "bin", "nvcc").is_file():
                os.environ["CUDA_HOME"] = cand
                break
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        cuda_bin = str(Path(cuda_home) / "bin")
        parts = os.environ.get("PATH", "").split(os.pathsep)
        if cuda_bin not in parts and Path(cuda_bin, "nvcc").is_file():
            os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")


def _resolve_target_arches(dual_arch: bool = True) -> Tuple[str, ...]:
    override = os.environ.get("S3R_EC_CUDA_ARCH", "").strip()
    if override:
        return tuple(s.strip() for s in override.split(",") if s.strip())
    if dual_arch:
        return ("sm_90a", "sm_120a")
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability()
        if (maj, min_) == (12, 0):
            return ("sm_120a",)
        if (maj, min_) == (9, 0):
            return ("sm_90a",)
        return (f"sm_{maj}{min_}",)
    return ("sm_90a", "sm_120a")


def _arch_gencode_flags(arches: Tuple[str, ...]) -> List[str]:
    flags: List[str] = []
    for arch in arches:
        if not arch.startswith("sm_"):
            raise ValueError(f"Invalid CUDA arch {arch!r}; expected sm_<cc>[a]")
        compute = "compute_" + arch[len("sm_"):]
        flags.append(f"-gencode=arch={compute},code={arch}")
    return flags


def load_s3r_ec_extension(dual_arch: bool = True, verbose: bool = False):
    """JIT-compile or load cached s3r_ec_quest_ste CUDA extension for sm_90a and sm_120a."""
    global _S3R_EXT
    if _S3R_EXT is not None:
        return _S3R_EXT

    _ensure_cuda_toolchain_env()
    csrc_dir = Path(__file__).resolve().parent / "csrc"
    sources = [
        csrc_dir / "s3r_ec_binding.cpp",
        csrc_dir / "s3r_ec_quest_ste.cu",
    ]
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"Missing CUDA source file: {src}")

    arches = _resolve_target_arches(dual_arch=dual_arch)
    hasher = hashlib.sha256()
    for src in sources:
        hasher.update(src.read_bytes())
    hasher.update(",".join(arches).encode("utf-8"))
    hasher.update(f"{torch.__version__}|{torch.version.cuda}".encode("utf-8"))
    tag = hasher.hexdigest()[:12]

    cache_root = Path(
        os.environ.get(
            "TRELLISMX_QAD_EXT_DIR",
            Path.home() / ".cache" / "trellismx_v2_npk2_qad",
        )
    )
    build_dir = cache_root / f"s3r_ec_{'_'.join(arches)}_{tag}"
    build_dir.mkdir(parents=True, exist_ok=True)

    prev_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = ""
    try:
        # Omit --use_fast_math so floorf/sqrtf in certified bounds stay IEEE-754 strict.
        # Omit explicit -std= on host C++ flags so PyTorch selects its required C++17/C++20 standard.
        extra_cuda_cflags = [
            "-O3",
            "--expt-relaxed-constexpr",
            *_arch_gencode_flags(arches),
        ]
        extra_cflags = ["-O3"]
        _S3R_EXT = _load_cpp_extension(
            name="s3r_ec_quest_ste_ext",
            sources=[str(s) for s in sources],
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            build_directory=str(build_dir),
            verbose=verbose,
        )
    finally:
        if prev_arch_list is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch_list

    return _S3R_EXT


def _try_load_viterbi_npk2():
    """Import encoder.viterbi_npk2 if present on sys.path or sibling directory."""
    global _VITERBI_NPK2_MOD, _VITERBI_NPK2_CHECKED
    if _VITERBI_NPK2_CHECKED:
        return _VITERBI_NPK2_MOD
    _VITERBI_NPK2_CHECKED = True
    repo_root = str(Path(__file__).resolve().parent.parent)
    import sys
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        _VITERBI_NPK2_MOD = importlib.import_module("encoder.viterbi_npk2")
    except Exception:
        _VITERBI_NPK2_MOD = None
    return _VITERBI_NPK2_MOD


def get_utcvq2_codebook(
    rate: Union[str, int, RateProfile],
    *,
    mode: str = LOCKED_MODE,
    gain: Optional[float] = None,
    device: Union[str, torch.device] = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached (tbl_f32 [2^L, 2], tbl_f16 [2^L, 2]) codebook on CUDA."""
    prof = resolve_rate_profile(rate)
    mode_key = mode.lower().strip()
    if mode_key == "monokor":
        bit_mode = 1
        m_const = M_CONST
        g_val = prof.gain_monokor if gain is None else float(gain)
    elif mode_key == "direct":
        bit_mode = 0
        m_const = M_CONST
        g_val = prof.gain_direct if gain is None else float(gain)
    else:
        raise ValueError(f"Unsupported mode={mode!r}; expected 'monokor' or 'direct'")

    dev = torch.device(device)
    dev_idx = torch.cuda.current_device() if dev.index is None else dev.index
    key = (prof.k_step, bit_mode, m_const, DEFAULT_C_CONST, round(g_val, 8), dev_idx)
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]

    ext = load_s3r_ec_extension()
    tbl_f32, tbl_f16 = ext.utcvq2_build_codebook(
        prof.k_step, g_val, bit_mode, m_const, DEFAULT_C_CONST, dev
    )
    _CODEBOOK_CACHE[key] = (tbl_f32, tbl_f16)
    return tbl_f32, tbl_f16


# ============================================================================
# Exact Circular Bit-Ring Pack / Unpack (Contract Section 1.1)
# ============================================================================


def pack_symbols_to_bit_ring(symbols: torch.Tensor, k_step: int) -> torch.Tensor:
    """Pack [N_tiles, 128] uint8 u_le symbols LSB-first (trle-v1) into [N_tiles, 16*k_step] uint8 bytes."""
    if symbols.dim() != 2 or symbols.shape[1] != TILE_STEPS:
        raise ValueError(f"Expected symbols shape [N_tiles, 128], got {tuple(symbols.shape)}")
    if k_step < 4 or k_step > 8:
        raise ValueError(f"k_step must be in [4, 8], got {k_step}")

    n_tiles = symbols.shape[0]
    tile_bytes = (TILE_STEPS * k_step) // 8
    dev = symbols.device
    sym = symbols.to(dtype=torch.int32) & ((1 << k_step) - 1)

    if k_step == 8:
        return sym.to(dtype=torch.uint8).contiguous()
    if k_step == 4:
        lo = sym[:, 0::2]
        hi = sym[:, 1::2] << 4
        return (lo | hi).to(dtype=torch.uint8).contiguous()

    # General LSB-first trle-v1 bit-ring packing for k_step in {5, 6, 7}
    bit_shifts = torch.arange(0, k_step, device=dev, dtype=torch.int32)
    bits = ((sym.unsqueeze(-1) >> bit_shifts) & 1).reshape(n_tiles, tile_bytes, 8)
    byte_weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], device=dev, dtype=torch.int32)
    packed = (bits * byte_weights).sum(dim=-1).to(dtype=torch.uint8)
    return packed.contiguous()


def unpack_bit_ring_to_symbols(packed: torch.Tensor, k_step: int) -> torch.Tensor:
    """Unpack [N_tiles, 16*k_step] trle-v1 uint8 bytes LSB-first into [N_tiles, 128] uint8 u_le symbols."""
    tile_bytes = (TILE_STEPS * k_step) // 8
    if packed.dim() != 2 or packed.shape[1] != tile_bytes:
        raise ValueError(
            f"Expected packed shape [N_tiles, {tile_bytes}] for k_step={k_step}, got {tuple(packed.shape)}"
        )

    n_tiles = packed.shape[0]
    dev = packed.device
    raw = packed.to(dtype=torch.int32)

    if k_step == 8:
        return raw.to(dtype=torch.uint8).contiguous()
    if k_step == 4:
        out = torch.empty((n_tiles, TILE_STEPS), dtype=torch.uint8, device=dev)
        out[:, 0::2] = (raw & 0xF).to(dtype=torch.uint8)
        out[:, 1::2] = ((raw >> 4) & 0xF).to(dtype=torch.uint8)
        return out

    bit_shifts = torch.arange(0, 8, device=dev, dtype=torch.int32)
    bits = ((raw.unsqueeze(-1) >> bit_shifts) & 1).reshape(n_tiles, TILE_STEPS, k_step)
    sym_weights = 1 << torch.arange(0, k_step, device=dev, dtype=torch.int32)
    symbols = (bits * sym_weights).sum(dim=-1).to(dtype=torch.uint8)
    return symbols.contiguous()


def compute_circular_states_and_words(
    symbols: torch.Tensor, k_step: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute trle-v1 entering 12-bit state s_prev[N, 128] and transition word w[N, 128]."""
    mask_k = (1 << k_step) - 1
    mask_s = (1 << STATE_BITS) - 1
    u = symbols.to(dtype=torch.int32) & mask_k
    n1 = torch.roll(u, shifts=-1, dims=-1)
    n2 = torch.roll(u, shifts=-2, dims=-1)
    n3 = torch.roll(u, shifts=-3, dims=-1)
    hist = (n3 << (2 * k_step)) | (n2 << k_step) | n1
    s_prev = hist & mask_s
    words = (s_prev << k_step) | u
    return s_prev, words


# ============================================================================
# Host RAM, /dev/shm, & NUMA Pinning Ledger
# ============================================================================


@dataclass(frozen=True)
class HostRamLedger:
    """Exact binary GiB host-RAM and GPU staging budget for full-weight discrete QAD."""

    total_routed_params: int
    num_layers: int
    num_gpus: int
    host_ram_gib: float
    dev_shm_gib: float
    dw_master_total_gib: float
    dw_master_per_gpu_gib: float
    dw_master_per_gpu_layer_gib: float
    metadata_total_gib: float
    metadata_per_gpu_layer_gib: float
    gpu_double_buffer_vram_gib: float
    gpu_bf16_grad_accum_gib: float
    remaining_host_ram_after_master_and_shm_gib: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_routed_params": self.total_routed_params,
            "num_layers": self.num_layers,
            "num_gpus": self.num_gpus,
            "host_ram_gib": round(self.host_ram_gib, 3),
            "dev_shm_gib": round(self.dev_shm_gib, 3),
            "dw_master_total_gib": round(self.dw_master_total_gib, 3),
            "dw_master_per_gpu_gib": round(self.dw_master_per_gpu_gib, 3),
            "dw_master_per_gpu_layer_gib": round(self.dw_master_per_gpu_layer_gib, 4),
            "metadata_total_gib": round(self.metadata_total_gib, 3),
            "metadata_per_gpu_layer_gib": round(self.metadata_per_gpu_layer_gib, 4),
            "gpu_double_buffer_vram_gib": round(self.gpu_double_buffer_vram_gib, 3),
            "gpu_bf16_grad_accum_gib": self.gpu_bf16_grad_accum_gib,
            "remaining_host_ram_after_master_and_shm_gib": round(
                self.remaining_host_ram_after_master_and_shm_gib, 3
            ),
        }


def compute_543b_host_ram_ledger(
    *,
    total_routed_params: int = DS41_ROUTED_PARAMS_TOTAL,
    num_layers: int = DS41_NUM_LAYERS,
    num_gpus: int = 8,
    host_ram_gib: float = 1740.8,
    dev_shm_gib: float = 886.0,
) -> HostRamLedger:
    """Compute exact binary GiB ledger for 543.6B CPU-pinned int8 dW streaming."""
    gib = float(1 << 30)
    dw_bytes = float(total_routed_params)  # 1 byte per weight (int8)
    # 16 bytes metadata per 256-weight tile:
    #   base_cost (fp16, 2B) + gap_delta (fp16, 2B) + drift_l2_acc (fp32, 4B)
    #   + dirty_window_mask (u32, 4B) + dirty_excess (fp32, 4B)
    n_tiles = total_routed_params // TILE_WEIGHTS
    meta_bytes = float(n_tiles * 16)

    dw_total_gib = dw_bytes / gib
    dw_per_gpu_gib = dw_total_gib / num_gpus
    dw_per_gpu_layer_gib = dw_per_gpu_gib / num_layers
    meta_total_gib = meta_bytes / gib
    meta_per_gpu_layer_gib = (meta_total_gib / num_gpus) / num_layers
    # Double-buffered streaming holds at most 2 layers per GPU simultaneously
    gpu_db_gib = 2.0 * (dw_per_gpu_layer_gib + meta_per_gpu_layer_gib)
    remaining_gib = host_ram_gib - (dw_total_gib + meta_total_gib + dev_shm_gib)

    return HostRamLedger(
        total_routed_params=total_routed_params,
        num_layers=num_layers,
        num_gpus=num_gpus,
        host_ram_gib=host_ram_gib,
        dev_shm_gib=dev_shm_gib,
        dw_master_total_gib=dw_total_gib,
        dw_master_per_gpu_gib=dw_per_gpu_gib,
        dw_master_per_gpu_layer_gib=dw_per_gpu_layer_gib,
        metadata_total_gib=meta_total_gib,
        metadata_per_gpu_layer_gib=meta_per_gpu_layer_gib,
        gpu_double_buffer_vram_gib=gpu_db_gib,
        gpu_bf16_grad_accum_gib=0.0,
        remaining_host_ram_after_master_and_shm_gib=remaining_gib,
    )


def detect_numa_nodes() -> List[int]:
    """Return sorted online NUMA node indices from sysfs."""
    node_root = Path("/sys/devices/system/node")
    if not node_root.is_dir():
        return [0]
    nodes: List[int] = []
    for entry in node_root.iterdir():
        if entry.name.startswith("node") and entry.name[4:].isdigit():
            nodes.append(int(entry.name[4:]))
    return sorted(nodes) if nodes else [0]


def target_numa_node_for_rank(local_rank: int, gpus_per_numa: int = 4) -> int:
    """Map local GPU rank to local NUMA node (NUMA 0 for GPUs 0-3, NUMA 1 for GPUs 4-7)."""
    online = detect_numa_nodes()
    desired = max(0, int(local_rank)) // max(1, int(gpus_per_numa))
    if desired in online:
        return desired
    return online[desired % len(online)]


class _NumaPreferredContext:
    """Context manager setting preferred NUMA node via libnuma before pinned host allocation."""

    def __init__(self, numa_node: int):
        self.numa_node = int(numa_node)
        self._libnuma = None
        self._active = False

    def __enter__(self) -> "_NumaPreferredContext":
        if len(detect_numa_nodes()) <= 1:
            return self
        try:
            lib = ctypes.CDLL("libnuma.so.1")
            if lib.numa_available() >= 0:
                lib.numa_set_preferred(ctypes.c_int(self.numa_node))
                self._libnuma = lib
                self._active = True
        except OSError:
            self._libnuma = None
            self._active = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._active and self._libnuma is not None:
            try:
                self._libnuma.numa_set_preferred(ctypes.c_int(-1))
            except Exception:
                pass


def allocate_numa_pinned_tensor(
    shape: Sequence[int],
    dtype: torch.dtype,
    *,
    numa_node: int = 0,
    fill_value: Optional[Union[int, float]] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    """Allocate a NUMA-local CPU tensor (optionally page-locked via `pin_memory`)."""
    use_pin = torch.cuda.is_available() if pin_memory is None else (bool(pin_memory) and torch.cuda.is_available())
    with _NumaPreferredContext(numa_node):
        if fill_value is None:
            t = torch.empty(tuple(shape), dtype=dtype, pin_memory=use_pin)
        else:
            t = torch.full(
                tuple(shape), fill_value, dtype=dtype, pin_memory=use_pin
            )
    return t


# ============================================================================
# Configuration & Layer Shard State
# ============================================================================


@dataclass
class DiscreteQADConfig:
    """Configuration for full-weight windowed discrete QAD."""

    rate_id: str = "r25"
    mode: str = LOCKED_MODE
    dw_scale: Optional[float] = None         # Codebook-normalized LSB; default = 4.0 * sigma_R / 127
    use_per_row_dw_scale: bool = False       # Optional per-row LSB = sigma_row / 64
    tau_trust: float = 2.5                   # QuEST trust-mask radius multiplier (in sigma_R)
    hysteresis_tau: float = 0.05             # Exact FP32 excursion-split Schmitt hysteresis threshold
    full_sweep_interval: int = 64            # Periodic full-tile sweep cadence (steps)
    n_ref_tokens: float = 1024.0             # Cold-expert trust-ratio reference token count
    max_trust_ratio: float = 10.0            # Upper cap on raw trust ratio ||W|| / ||g||
    trust_ratio_eps: float = 1e-8
    lr: float = 1e-3
    seed: int = 0x20261223
    freeze_s0_during_discrete_gate: bool = True
    max_s0_log_drift: float = 0.10           # max |log(s / s0)| health bound
    llvq_ridge_lambda: float = 1e-6
    max_dirty_tiles_per_step: int = 4096     # Hard top-K cap per layer/matrix per step
    max_branch_work_budget: int = 131072     # Weighted sum(branch_weight(k) * win_len) budget (< 2 s/step)
    window_pad_multiplier: int = 3           # Window half-pad = multiplier * ceil(12 / k_step)
    max_window_expansions: int = 3           # Auto-grow window if flip touches pinned boundary
    w_halo_full_sweep: int = 48
    sat_canary_limit: float = 0.001          # < 0.1% +/-127 saturation canary
    reversal_canary_limit: float = 0.01      # < 1.0% 4-step reversal rate canary
    prefer_viterbi_npk2_backend: bool = True
    enable_tile_ec_bias: bool = False        # Optional cross-step tile mean error feedback
    ep_rank: int = 0
    ep_world_size: int = 1
    gpus_per_numa: int = 4

    def resolved_dw_scale(self, rate_id: Optional[str] = None) -> float:
        if self.dw_scale is not None:
            return float(self.dw_scale)
        prof = resolve_rate_profile(self.rate_id if rate_id is None else rate_id)
        sigma_r = prof.sigma_r_monokor if self.mode == "monokor" else prof.sigma_r_direct
        # Keep trust boundary (tau_trust * sigma_R) comfortably below 127 LSB
        return float((max(4.0, self.tau_trust + 1.5) * sigma_r) / 127.0)

    def resolved_sigma_r(self, rate_id: Optional[str] = None) -> float:
        prof = resolve_rate_profile(self.rate_id if rate_id is None else rate_id)
        return prof.sigma_r_monokor if self.mode == "monokor" else prof.sigma_r_direct


@dataclass
class LayerDiscreteShard:
    """Host-pinned discrete master and metadata buffers for one layer matrix shard."""

    layer_id: int
    matrix_name: str
    rate_id: str
    num_local_experts: int
    expert_offset: int
    ep_rank: int
    ep_world_size: int
    rows_per_expert: int
    cols: int
    numa_node: int
    # CPU-pinned master buffers (never BF16 grad accumulation on GPU)
    dw_i8_cpu: torch.Tensor                  # [N_tiles, 256] int8 pinned
    tile_base_cost_cpu: torch.Tensor         # [N_tiles] float16 pinned
    tile_gap_delta_cpu: torch.Tensor         # [N_tiles] float16 pinned
    drift_l2_acc_cpu: torch.Tensor           # [N_tiles] float32 pinned
    dirty_window_mask_cpu: torch.Tensor      # [N_tiles] int32 pinned (uint32 bitmask)
    dirty_flags_cpu: torch.Tensor            # [N_tiles] uint8 pinned
    dirty_excess_cpu: torch.Tensor           # [N_tiles] float32 pinned
    # Packed circular bit-ring codes and per-row s0 scales
    packed_codes_cpu: torch.Tensor           # [N_tiles, tile_bytes] uint8 pinned
    s0_cpu: torch.Tensor                     # [num_local_experts, rows_per_expert] float32 pinned
    s0_initial_cpu: torch.Tensor             # [num_local_experts, rows_per_expert] float32
    dw_scale_rows_cpu: Optional[torch.Tensor] = None  # optional [num_local_experts * rows_per_expert] float32 pinned
    tile_ec_bias_cpu: Optional[torch.Tensor] = None   # optional [N_tiles] float32 pinned
    # Per-tile flip step history for 4-step reversal rate canary
    last_flip_step: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.int32))
    prev_packed_hash: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.int64))
    # Optional mixed-rate bucket & layout metadata
    local_expert_ids: Tuple[int, ...] = ()
    tp_chunk_idx: Optional[int] = None
    tile_layout: str = "linear"

    def __post_init__(self) -> None:
        if not self.local_expert_ids:
            self.local_expert_ids = tuple(range(self.num_local_experts))
        if self.tile_layout not in VALID_TILE_LAYOUTS:
            raise ValueError(
                f"Unsupported tile_layout={self.tile_layout!r}; expected one of {VALID_TILE_LAYOUTS}"
            )

    @property
    def matrix_id(self) -> int:
        return resolve_matrix_id(self.matrix_name)

    @property
    def n_tiles(self) -> int:
        return int(self.dw_i8_cpu.shape[0])

    @property
    def tiles_per_expert(self) -> int:
        return self.n_tiles // self.num_local_experts

    @property
    def total_weights(self) -> int:
        return self.n_tiles * TILE_WEIGHTS

    def assert_single_owner(self, expected_ep_rank: int) -> None:
        """Enforce single-owner EP shard invariant before any discrete update."""
        if self.ep_rank != expected_ep_rank:
            raise RuntimeError(
                f"Single-owner EP violation on layer {self.layer_id} {self.matrix_name}: "
                f"shard owned by ep_rank={self.ep_rank}, caller rank={expected_ep_rank}"
            )


@dataclass
class _GpuLayerStageSlot:
    """One GPU staging slot for double-buffered async H2D/D2H streaming."""

    dw_i8: torch.Tensor
    tile_base_cost: torch.Tensor
    tile_gap_delta: torch.Tensor
    drift_l2_acc: torch.Tensor
    dirty_window_mask: torch.Tensor
    dirty_flags: torch.Tensor
    dirty_excess: torch.Tensor
    packed_codes: torch.Tensor
    s0: torch.Tensor
    dw_scale_rows: Optional[torch.Tensor] = None
    tile_ec_bias: Optional[torch.Tensor] = None
    bound_layer_key: Optional[Tuple[int, str]] = None


class PinnedInt8MasterStore:
    """Manages CPU-pinned int8 dW shards with NUMA binding and NVMe snapshot I/O."""

    def __init__(
        self,
        *,
        ep_rank: int = 0,
        ep_world_size: int = 1,
        local_rank: Optional[int] = None,
        gpus_per_numa: int = 4,
        pin_backing_store: bool = True,
    ):
        self.ep_rank = int(ep_rank)
        self.ep_world_size = int(ep_world_size)
        self.local_rank = self.ep_rank if local_rank is None else int(local_rank)
        self.numa_node = target_numa_node_for_rank(self.local_rank, gpus_per_numa=gpus_per_numa)
        self.pin_backing_store = bool(pin_backing_store)
        self.shards: Dict[Tuple[int, str], LayerDiscreteShard] = {}

    def register_shard(
        self,
        *,
        layer_id: int,
        matrix_name: str,
        rate_id: str,
        num_local_experts: int,
        expert_offset: int,
        rows_per_expert: int,
        cols: int,
        packed_codes: torch.Tensor,
        s0: torch.Tensor,
        dw_i8_init: Optional[torch.Tensor] = None,
        base_cost_init: Optional[torch.Tensor] = None,
        gap_delta_init: Optional[torch.Tensor] = None,
        dw_scale_rows: Optional[torch.Tensor] = None,
        enable_tile_ec_bias: bool = False,
        local_expert_ids: Optional[Sequence[int]] = None,
        tp_chunk_idx: Optional[int] = None,
        tile_layout: str = "linear",
    ) -> LayerDiscreteShard:
        if tile_layout not in VALID_TILE_LAYOUTS:
            raise ValueError(
                f"Unsupported tile_layout={tile_layout!r}; expected one of {VALID_TILE_LAYOUTS}"
            )
        if tile_layout == "n4k64" and (rows_per_expert % 4 != 0 or cols % 64 != 0):
            raise ValueError(
                f"tile_layout='n4k64' requires rows_per_expert%4==0 and cols%64==0, "
                f"got ({rows_per_expert}, {cols})"
            )
        if (rows_per_expert * cols) % TILE_WEIGHTS != 0:
            raise ValueError(
                f"Expert matrix weights ({rows_per_expert}*{cols}) must be divisible by {TILE_WEIGHTS}"
            )
        if local_expert_ids is not None:
            resolved_local_ids = tuple(int(e) for e in local_expert_ids)
            if len(resolved_local_ids) != int(num_local_experts):
                raise ValueError(
                    f"len(local_expert_ids)={len(resolved_local_ids)} != num_local_experts={num_local_experts}"
                )
        else:
            resolved_local_ids = tuple(range(int(num_local_experts)))
        prof = resolve_rate_profile(rate_id)
        n_tiles = (num_local_experts * rows_per_expert * cols) // TILE_WEIGHTS
        if packed_codes.shape != (n_tiles, prof.tile_bytes):
            raise ValueError(
                f"packed_codes shape {tuple(packed_codes.shape)} != ({n_tiles}, {prof.tile_bytes})"
            )

        dw_cpu = allocate_numa_pinned_tensor(
            (n_tiles, TILE_WEIGHTS), torch.int8, numa_node=self.numa_node, fill_value=0, pin_memory=self.pin_backing_store
        )
        if dw_i8_init is not None:
            dw_cpu.copy_(dw_i8_init.detach().to(device="cpu", dtype=torch.int8).view(n_tiles, TILE_WEIGHTS))

        base_cpu = allocate_numa_pinned_tensor(
            (n_tiles,), torch.float16, numa_node=self.numa_node, fill_value=0.0, pin_memory=self.pin_backing_store
        )
        if base_cost_init is not None:
            base_cpu.copy_(base_cost_init.detach().to(device="cpu", dtype=torch.float16).view(n_tiles))

        gap_cpu = allocate_numa_pinned_tensor(
            (n_tiles,), torch.float16, numa_node=self.numa_node, fill_value=0.0, pin_memory=self.pin_backing_store
        )
        if gap_delta_init is not None:
            gap_cpu.copy_(gap_delta_init.detach().to(device="cpu", dtype=torch.float16).view(n_tiles))

        drift_cpu = allocate_numa_pinned_tensor(
            (n_tiles,), torch.float32, numa_node=self.numa_node, fill_value=0.0, pin_memory=self.pin_backing_store
        )
        wmask_cpu = allocate_numa_pinned_tensor(
            (n_tiles,), torch.int32, numa_node=self.numa_node, fill_value=0, pin_memory=self.pin_backing_store
        )
        dflag_cpu = allocate_numa_pinned_tensor(
            (n_tiles,), torch.uint8, numa_node=self.numa_node, fill_value=0, pin_memory=self.pin_backing_store
        )
        dexcess_cpu = allocate_numa_pinned_tensor(
            (n_tiles,), torch.float32, numa_node=self.numa_node, fill_value=0.0, pin_memory=self.pin_backing_store
        )
        packed_cpu = allocate_numa_pinned_tensor(
            (n_tiles, prof.tile_bytes), torch.uint8, numa_node=self.numa_node, pin_memory=self.pin_backing_store
        )
        packed_cpu.copy_(packed_codes.detach().to(device="cpu", dtype=torch.uint8))

        s0_cpu = allocate_numa_pinned_tensor(
            (num_local_experts, rows_per_expert), torch.float32, numa_node=self.numa_node, pin_memory=self.pin_backing_store
        )
        s0_cpu.copy_(s0.detach().to(device="cpu", dtype=torch.float32).view(num_local_experts, rows_per_expert))

        dw_scale_rows_cpu = None
        if dw_scale_rows is not None:
            dw_scale_rows_cpu = allocate_numa_pinned_tensor(
                (num_local_experts * rows_per_expert,), torch.float32, numa_node=self.numa_node, pin_memory=self.pin_backing_store
            )
            dw_scale_rows_cpu.copy_(
                dw_scale_rows.detach().to(device="cpu", dtype=torch.float32).view(-1)
            )

        ec_cpu = None
        if enable_tile_ec_bias:
            ec_cpu = allocate_numa_pinned_tensor(
                (n_tiles,), torch.float32, numa_node=self.numa_node, fill_value=0.0, pin_memory=self.pin_backing_store
            )

        shard = LayerDiscreteShard(
            layer_id=int(layer_id),
            matrix_name=str(matrix_name),
            rate_id=prof.rate_id,
            num_local_experts=int(num_local_experts),
            expert_offset=int(expert_offset),
            ep_rank=self.ep_rank,
            ep_world_size=self.ep_world_size,
            rows_per_expert=int(rows_per_expert),
            cols=int(cols),
            numa_node=self.numa_node,
            dw_i8_cpu=dw_cpu,
            tile_base_cost_cpu=base_cpu,
            tile_gap_delta_cpu=gap_cpu,
            drift_l2_acc_cpu=drift_cpu,
            dirty_window_mask_cpu=wmask_cpu,
            dirty_flags_cpu=dflag_cpu,
            dirty_excess_cpu=dexcess_cpu,
            packed_codes_cpu=packed_cpu,
            s0_cpu=s0_cpu,
            s0_initial_cpu=s0_cpu.clone(),
            dw_scale_rows_cpu=dw_scale_rows_cpu,
            tile_ec_bias_cpu=ec_cpu,
            last_flip_step=torch.full((n_tiles,), -1000, dtype=torch.int32),
            prev_packed_hash=_hash_packed_tiles_cpu(packed_cpu),
            local_expert_ids=resolved_local_ids,
            tp_chunk_idx=None if tp_chunk_idx is None else int(tp_chunk_idx),
            tile_layout=str(tile_layout),
        )
        self.shards[(int(layer_id), str(matrix_name))] = shard
        return shard

    def total_pinned_bytes(self) -> int:
        total = 0
        for s in self.shards.values():
            for t in (
                s.dw_i8_cpu, s.tile_base_cost_cpu, s.tile_gap_delta_cpu,
                s.drift_l2_acc_cpu, s.dirty_window_mask_cpu, s.dirty_flags_cpu,
                s.dirty_excess_cpu, s.packed_codes_cpu, s.s0_cpu,
                s.dw_scale_rows_cpu, s.tile_ec_bias_cpu,
            ):
                if t is not None:
                    total += t.numel() * t.element_size()
        return total

    def save_nvme_snapshot(self, snapshot_dir: Union[str, Path], step: int) -> Path:
        """Persist pinned int8 dW master and metadata to NVMe via chunked sequential I/O."""
        root = Path(snapshot_dir)
        root.mkdir(parents=True, exist_ok=True)
        manifest_entries: List[Dict[str, Any]] = []

        for (layer_id, matrix_name), shard in sorted(self.shards.items()):
            stem = f"rank{self.ep_rank}_L{layer_id:02d}_{matrix_name}"
            bin_path = root / f"{stem}.bin"
            tmp_path = root / f"{stem}.bin.tmp"
            hasher = hashlib.sha256()
            offsets: Dict[str, Dict[str, Any]] = {}
            cur_offset = 0

            tensors: List[Tuple[str, torch.Tensor]] = [
                ("dw_i8", shard.dw_i8_cpu),
                ("tile_base_cost", shard.tile_base_cost_cpu),
                ("tile_gap_delta", shard.tile_gap_delta_cpu),
                ("drift_l2_acc", shard.drift_l2_acc_cpu),
                ("dirty_window_mask", shard.dirty_window_mask_cpu),
                ("dirty_flags", shard.dirty_flags_cpu),
                ("dirty_excess", shard.dirty_excess_cpu),
                ("packed_codes", shard.packed_codes_cpu),
                ("s0", shard.s0_cpu),
            ]
            if shard.dw_scale_rows_cpu is not None:
                tensors.append(("dw_scale_rows", shard.dw_scale_rows_cpu))

            chunk_bytes = 64 * 1024 * 1024
            with open(tmp_path, "wb") as f:
                for name, tensor in tensors:
                    raw_u8 = tensor.contiguous().view(torch.uint8).reshape(-1)
                    nbytes = raw_u8.numel()
                    for pos in range(0, nbytes, chunk_bytes):
                        chunk = raw_u8[pos:pos + chunk_bytes].numpy().tobytes()
                        f.write(chunk)
                        hasher.update(chunk)
                    offsets[name] = {
                        "offset": cur_offset,
                        "nbytes": nbytes,
                        "shape": list(tensor.shape),
                        "dtype": str(tensor.dtype),
                    }
                    cur_offset += nbytes
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, bin_path)

            manifest_entries.append({
                "layer_id": layer_id,
                "matrix_name": matrix_name,
                "rate_id": shard.rate_id,
                "num_local_experts": shard.num_local_experts,
                "expert_offset": shard.expert_offset,
                "rows_per_expert": shard.rows_per_expert,
                "cols": shard.cols,
                "local_expert_ids": list(shard.local_expert_ids),
                "tp_chunk_idx": shard.tp_chunk_idx,
                "tile_layout": shard.tile_layout,
                "file": bin_path.name,
                "total_bytes": cur_offset,
                "sha256": hasher.hexdigest(),
                "tensors": offsets,
            })

        manifest_path = root / f"manifest_rank{self.ep_rank}_step{step}.json"
        tmp_manifest = root / f"manifest_rank{self.ep_rank}_step{step}.json.tmp"
        manifest = {
            "schema_version": "trellismx.v2.pinned_dw_snapshot.v1",
            "step": int(step),
            "ep_rank": self.ep_rank,
            "ep_world_size": self.ep_world_size,
            "numa_node": self.numa_node,
            "shards": manifest_entries,
        }
        tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
        return manifest_path

    def load_nvme_snapshot(self, manifest_path: Union[str, Path]) -> int:
        """Restore pinned int8 dW master shards from an NVMe snapshot with SHA-256 verification."""
        mpath = Path(manifest_path)
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        root = mpath.parent
        chunk_bytes = 64 * 1024 * 1024

        for entry in manifest["shards"]:
            key = (int(entry["layer_id"]), str(entry["matrix_name"]))
            if key not in self.shards:
                raise KeyError(f"Snapshot shard {key} not registered in PinnedInt8MasterStore")
            shard = self.shards[key]
            bin_path = root / entry["file"]
            hasher = hashlib.sha256()

            tensor_map: Dict[str, Optional[torch.Tensor]] = {
                "dw_i8": shard.dw_i8_cpu,
                "tile_base_cost": shard.tile_base_cost_cpu,
                "tile_gap_delta": shard.tile_gap_delta_cpu,
                "drift_l2_acc": shard.drift_l2_acc_cpu,
                "dirty_window_mask": shard.dirty_window_mask_cpu,
                "dirty_flags": shard.dirty_flags_cpu,
                "dirty_excess": shard.dirty_excess_cpu,
                "packed_codes": shard.packed_codes_cpu,
                "s0": shard.s0_cpu,
                "dw_scale_rows": shard.dw_scale_rows_cpu,
            }

            with open(bin_path, "rb") as f:
                for name, meta in entry["tensors"].items():
                    dst = tensor_map.get(name)
                    if dst is None:
                        raise KeyError(f"Missing destination buffer {name!r} for shard {key}")
                    raw_u8 = dst.contiguous().view(torch.uint8).reshape(-1)
                    nbytes = int(meta["nbytes"])
                    if raw_u8.numel() != nbytes:
                        raise ValueError(f"Byte-length mismatch for {key}.{name}: {raw_u8.numel()} != {nbytes}")
                    f.seek(int(meta["offset"]))
                    pos = 0
                    while pos < nbytes:
                        buf = f.read(min(chunk_bytes, nbytes - pos))
                        if not buf:
                            raise EOFError(f"Unexpected EOF reading {bin_path}")
                        hasher.update(buf)
                        raw_u8[pos:pos + len(buf)].copy_(torch.frombuffer(bytearray(buf), dtype=torch.uint8))
                        pos += len(buf)

            if hasher.hexdigest() != entry["sha256"]:
                raise ValueError(
                    f"SHA-256 verification failed for {bin_path}: "
                    f"got {hasher.hexdigest()}, expected {entry['sha256']}"
                )
        return int(manifest["step"])


def _hash_packed_tiles_cpu(packed: torch.Tensor) -> torch.Tensor:
    """Fast deterministic 64-bit fingerprint per tile for 4-step reversal tracking."""
    raw = packed.detach().to(device="cpu", dtype=torch.int64)
    weights = (torch.arange(1, raw.shape[1] + 1, dtype=torch.int64) * 0x9E3779B1) & 0x7FFFFFFF
    return (raw * weights.unsqueeze(0)).sum(dim=1)


# ============================================================================
# Double-Buffered Async H2D / D2H Layer Streamer
# ============================================================================


class DoubleBufferedLayerStreamer:
    """Streams pinned CPU int8 dW shards through exactly 2 GPU staging slots."""

    def __init__(self, device: Union[str, torch.device] = "cuda"):
        self.device = torch.device(device)
        self.h2d_stream = torch.cuda.Stream(device=self.device)
        self.d2h_stream = torch.cuda.Stream(device=self.device)
        self._slots: List[Optional[_GpuLayerStageSlot]] = [None, None]
        self._h2d_ready = [torch.cuda.Event() for _ in range(2)]
        self._compute_done = [torch.cuda.Event() for _ in range(2)]
        self._d2h_done = [torch.cuda.Event() for _ in range(2)]
        self._d2h_pending = [False, False]
        self.peak_slot_count = 0

    def _ensure_slot(self, slot_idx: int, shard: LayerDiscreteShard) -> _GpuLayerStageSlot:
        slot = self._slots[slot_idx]
        need_alloc = (
            slot is None
            or slot.dw_i8.shape != shard.dw_i8_cpu.shape
            or slot.packed_codes.shape != shard.packed_codes_cpu.shape
            or slot.s0.shape != shard.s0_cpu.shape
            or (slot.dw_scale_rows is None) != (shard.dw_scale_rows_cpu is None)
            or (slot.tile_ec_bias is None) != (shard.tile_ec_bias_cpu is None)
        )
        if need_alloc:
            slot = _GpuLayerStageSlot(
                dw_i8=torch.empty_like(shard.dw_i8_cpu, device=self.device),
                tile_base_cost=torch.empty_like(shard.tile_base_cost_cpu, device=self.device),
                tile_gap_delta=torch.empty_like(shard.tile_gap_delta_cpu, device=self.device),
                drift_l2_acc=torch.empty_like(shard.drift_l2_acc_cpu, device=self.device),
                dirty_window_mask=torch.empty_like(shard.dirty_window_mask_cpu, device=self.device),
                dirty_flags=torch.empty_like(shard.dirty_flags_cpu, device=self.device),
                dirty_excess=torch.empty_like(shard.dirty_excess_cpu, device=self.device),
                packed_codes=torch.empty_like(shard.packed_codes_cpu, device=self.device),
                s0=torch.empty_like(shard.s0_cpu, device=self.device),
                dw_scale_rows=(
                    torch.empty_like(shard.dw_scale_rows_cpu, device=self.device)
                    if shard.dw_scale_rows_cpu is not None
                    else None
                ),
                tile_ec_bias=(
                    torch.empty_like(shard.tile_ec_bias_cpu, device=self.device)
                    if shard.tile_ec_bias_cpu is not None
                    else None
                ),
            )
            self._slots[slot_idx] = slot
            live_slots = sum(1 for s in self._slots if s is not None)
            self.peak_slot_count = max(self.peak_slot_count, live_slots)
        return slot

    def prefetch_h2d(self, slot_idx: int, shard: LayerDiscreteShard) -> _GpuLayerStageSlot:
        """Issue non-blocking H2D copy for a layer shard into slot_idx (0 or 1)."""
        if slot_idx not in (0, 1):
            raise ValueError(f"Double-buffered streamer supports only 2 slots (0, 1), got {slot_idx}")
        if self._d2h_pending[slot_idx]:
            self.h2d_stream.wait_event(self._d2h_done[slot_idx])
            self._d2h_pending[slot_idx] = False

        slot = self._ensure_slot(slot_idx, shard)
        with torch.cuda.stream(self.h2d_stream):
            slot.dw_i8.copy_(shard.dw_i8_cpu, non_blocking=shard.dw_i8_cpu.is_pinned())
            slot.tile_base_cost.copy_(shard.tile_base_cost_cpu, non_blocking=shard.tile_base_cost_cpu.is_pinned())
            slot.tile_gap_delta.copy_(shard.tile_gap_delta_cpu, non_blocking=shard.tile_gap_delta_cpu.is_pinned())
            slot.drift_l2_acc.copy_(shard.drift_l2_acc_cpu, non_blocking=shard.drift_l2_acc_cpu.is_pinned())
            slot.dirty_window_mask.copy_(shard.dirty_window_mask_cpu, non_blocking=shard.dirty_window_mask_cpu.is_pinned())
            slot.dirty_flags.copy_(shard.dirty_flags_cpu, non_blocking=shard.dirty_flags_cpu.is_pinned())
            slot.dirty_excess.copy_(shard.dirty_excess_cpu, non_blocking=shard.dirty_excess_cpu.is_pinned())
            slot.packed_codes.copy_(shard.packed_codes_cpu, non_blocking=shard.packed_codes_cpu.is_pinned())
            slot.s0.copy_(shard.s0_cpu, non_blocking=shard.s0_cpu.is_pinned())
            if slot.dw_scale_rows is not None and shard.dw_scale_rows_cpu is not None:
                slot.dw_scale_rows.copy_(shard.dw_scale_rows_cpu, non_blocking=shard.dw_scale_rows_cpu.is_pinned())
            if slot.tile_ec_bias is not None and shard.tile_ec_bias_cpu is not None:
                slot.tile_ec_bias.copy_(shard.tile_ec_bias_cpu, non_blocking=shard.tile_ec_bias_cpu.is_pinned())
            slot.bound_layer_key = (shard.layer_id, shard.matrix_name)
            self._h2d_ready[slot_idx].record(self.h2d_stream)
        return slot

    def wait_for_slot(self, slot_idx: int, compute_stream: Optional[torch.cuda.Stream] = None) -> _GpuLayerStageSlot:
        stream = torch.cuda.current_stream(self.device) if compute_stream is None else compute_stream
        stream.wait_event(self._h2d_ready[slot_idx])
        slot = self._slots[slot_idx]
        if slot is None:
            raise RuntimeError(f"Slot {slot_idx} was not prefetched")
        return slot

    def writeback_d2h(
        self,
        slot_idx: int,
        shard: LayerDiscreteShard,
        compute_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Issue non-blocking D2H writeback from GPU staging slot back to pinned CPU RAM."""
        stream = torch.cuda.current_stream(self.device) if compute_stream is None else compute_stream
        self._compute_done[slot_idx].record(stream)
        slot = self._slots[slot_idx]
        if slot is None:
            raise RuntimeError(f"Slot {slot_idx} is empty")
        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(self._compute_done[slot_idx])
            shard.dw_i8_cpu.copy_(slot.dw_i8, non_blocking=shard.dw_i8_cpu.is_pinned())
            shard.tile_base_cost_cpu.copy_(slot.tile_base_cost, non_blocking=shard.tile_base_cost_cpu.is_pinned())
            shard.tile_gap_delta_cpu.copy_(slot.tile_gap_delta, non_blocking=shard.tile_gap_delta_cpu.is_pinned())
            shard.drift_l2_acc_cpu.copy_(slot.drift_l2_acc, non_blocking=shard.drift_l2_acc_cpu.is_pinned())
            shard.dirty_window_mask_cpu.copy_(slot.dirty_window_mask, non_blocking=shard.dirty_window_mask_cpu.is_pinned())
            shard.dirty_flags_cpu.copy_(slot.dirty_flags, non_blocking=shard.dirty_flags_cpu.is_pinned())
            shard.dirty_excess_cpu.copy_(slot.dirty_excess, non_blocking=shard.dirty_excess_cpu.is_pinned())
            shard.packed_codes_cpu.copy_(slot.packed_codes, non_blocking=shard.packed_codes_cpu.is_pinned())
            shard.s0_cpu.copy_(slot.s0, non_blocking=shard.s0_cpu.is_pinned())
            if slot.tile_ec_bias is not None and shard.tile_ec_bias_cpu is not None:
                shard.tile_ec_bias_cpu.copy_(slot.tile_ec_bias, non_blocking=shard.tile_ec_bias_cpu.is_pinned())
            self._d2h_done[slot_idx].record(self.d2h_stream)
            self._d2h_pending[slot_idx] = True

    def synchronize_all(self) -> None:
        self.h2d_stream.synchronize()
        self.d2h_stream.synchronize()
        self._d2h_pending = [False, False]

    def staged_vram_bytes(self) -> int:
        total = 0
        for slot in self._slots:
            if slot is None:
                continue
            for t in (
                slot.dw_i8, slot.tile_base_cost, slot.tile_gap_delta,
                slot.drift_l2_acc, slot.dirty_window_mask, slot.dirty_flags,
                slot.dirty_excess, slot.packed_codes, slot.s0,
                slot.dw_scale_rows, slot.tile_ec_bias,
            ):
                if t is not None:
                    total += t.numel() * t.element_size()
        return total


# ============================================================================
# 12-Bit Ring-Seam Excursion-Split Exact FP32 tau=0.05 Schmitt Hysteresis
# ============================================================================


def _minimal_circular_window_from_mask(
    mask_u32: int, pad_steps: int, min_steps: int
) -> Tuple[int, int]:
    """Compute minimal circular step window [t_start, win_len) covering set 4-step buckets."""
    mask_u32 = int(mask_u32) & 0xFFFFFFFF
    if mask_u32 == 0:
        return 0, 0

    set_buckets = [b for b in range(32) if (mask_u32 >> b) & 1]
    if len(set_buckets) == 32:
        return 0, TILE_STEPS

    # Find largest circular gap between consecutive set buckets
    best_gap = -1
    best_after_idx = 0
    nb = len(set_buckets)
    for i in range(nb):
        cur = set_buckets[i]
        nxt = set_buckets[(i + 1) % nb]
        gap = (nxt - cur - 1) % 32
        if gap > best_gap:
            best_gap = gap
            best_after_idx = (i + 1) % nb

    start_bucket = set_buckets[best_after_idx]
    end_bucket = set_buckets[(best_after_idx - 1) % nb]
    span_buckets = ((end_bucket - start_bucket) % 32) + 1
    raw_start = start_bucket * 4
    raw_len = span_buckets * 4

    padded_len = min(TILE_STEPS, max(min_steps, raw_len + 2 * pad_steps))
    if padded_len >= TILE_STEPS:
        return 0, TILE_STEPS
    t_start = (raw_start - pad_steps) % TILE_STEPS
    return t_start, padded_len


def excursion_split_hysteresis_tile(
    u_old: torch.Tensor,
    u_new: torch.Tensor,
    c_old: torch.Tensor,
    c_new: torch.Tensor,
    x_master: torch.Tensor,
    k_step: int,
    *,
    tau: float = 0.05,
    d_curv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int, int, float]:
    """Split a circular tile diff into 12-bit state-separable excursions and apply FP32 tau hysteresis.

    Excursions are maximal circular runs where transition words (s_prev, u) differ.
    Any two runs separated by fewer than ceil(12 / k_step) shared steps (fewer than
    12 shared bits) are merged so every excursion boundary has exact 12-bit state
    agreement (s_old == s_new). Under a diagonal metric d_curv >= 0, disjoint
    excursions are strictly additive and any accepted subset splices into a valid
    closed circular bit-ring path with monotonic FP32 descent.

    Returns:
      (u_final [128] uint8, c_final [256] float32, n_excursions, n_accepted, fp32_cost_delta)
    """
    u_o = u_old.detach().to(device="cpu", dtype=torch.uint8).view(TILE_STEPS)
    u_n = u_new.detach().to(device="cpu", dtype=torch.uint8).view(TILE_STEPS)
    c_o = c_old.detach().to(device="cpu", dtype=torch.float32).view(TILE_STEPS, 2)
    c_n = c_new.detach().to(device="cpu", dtype=torch.float32).view(TILE_STEPS, 2)
    x_m = x_master.detach().to(device="cpu", dtype=torch.float32).view(TILE_STEPS, 2)
    if d_curv is None:
        d_m = torch.ones((TILE_STEPS, 2), dtype=torch.float32)
    else:
        d_m = d_curv.detach().to(device="cpu", dtype=torch.float32).view(TILE_STEPS, 2)

    s_old, w_old = compute_circular_states_and_words(u_o.unsqueeze(0), k_step)
    s_new, w_new = compute_circular_states_and_words(u_n.unsqueeze(0), k_step)
    s_old_l = s_old[0].tolist()
    s_new_l = s_new[0].tolist()
    w_diff = (w_old[0] != w_new[0]).tolist()

    if not any(w_diff):
        return (
            u_o.to(u_old.device),
            c_o.reshape(TILE_WEIGHTS).to(c_old.device),
            0,
            0,
            0.0,
        )

    # Identify exact circular runs where transition words differ, and merge any
    # two runs separated by fewer than min_shared_steps (12 state bits).
    min_shared_steps = math.ceil(STATE_BITS / k_step)
    active_mask = list(w_diff)

    if all(active_mask):
        excursions: List[List[int]] = [list(range(TILE_STEPS))]
    else:
        # First merge short shared gaps (< min_shared_steps) between diff steps
        changed = True
        while changed:
            changed = False
            # Find a clean anchor where active_mask[anchor] is False
            if all(active_mask):
                break
            anchor = active_mask.index(False)
            # Walk circularly and detect runs of False strictly shorter than min_shared_steps
            pos = 0
            while pos < TILE_STEPS:
                idx = (anchor + pos) % TILE_STEPS
                if not active_mask[idx]:
                    run_start = pos
                    while pos < TILE_STEPS and not active_mask[(anchor + pos) % TILE_STEPS]:
                        pos += 1
                    run_len = pos - run_start
                    # Check if this shared run sits between two active runs (or wraps)
                    if run_len < min_shared_steps:
                        # Also verify whether state agrees at boundary; if < 12 bits shared, merge!
                        for k in range(run_start, pos):
                            active_mask[(anchor + k) % TILE_STEPS] = True
                        changed = True
                else:
                    pos += 1

        if all(active_mask):
            excursions = [list(range(TILE_STEPS))]
        else:
            anchor = active_mask.index(False)
            excursions = []
            pos = 0
            while pos < TILE_STEPS:
                if active_mask[(anchor + pos) % TILE_STEPS]:
                    run: List[int] = []
                    while pos < TILE_STEPS and active_mask[(anchor + pos) % TILE_STEPS]:
                        run.append((anchor + pos) % TILE_STEPS)
                        pos += 1
                    excursions.append(run)
                else:
                    pos += 1

    # Verify exact 12-bit state agreement at every trle-v1 excursion boundary (safety check):
    # In trle-v1, s_prev[t] is formed by u[t+1..t+3], so boundaries are run[-1] (entering
    # from right) and (run[0] - 1) mod 128 (exiting to left).
    if len(excursions) > 1:
        for run in excursions:
            left_outside = (run[0] - 1) % TILE_STEPS
            right_inside = run[-1]
            if s_old_l[left_outside] != s_new_l[left_outside] or s_old_l[right_inside] != s_new_l[right_inside]:
                excursions = [list(range(TILE_STEPS))]
                break

    u_final = u_o.clone()
    c_final = c_o.clone()
    n_accepted = 0
    total_delta = 0.0

    # Per-step exact FP32 diagonal-weighted squared errors
    err_old = (d_m * (x_m - c_o) ** 2).sum(dim=-1)  # [128]
    err_new = (d_m * (x_m - c_n) ** 2).sum(dim=-1)  # [128]

    for run in excursions:
        idx_t = torch.tensor(run, dtype=torch.long)
        d_cur = float(err_old[idx_t].sum().item())
        d_new = float(err_new[idx_t].sum().item())
        # Strict FP32 Schmitt hysteresis acceptance: d_new < (1 - tau) * d_cur
        if d_cur > 0.0 and d_new < (1.0 - tau) * d_cur:
            u_final[idx_t] = u_n[idx_t]
            c_final[idx_t] = c_n[idx_t]
            n_accepted += 1
            total_delta += (d_new - d_cur)

    return (
        u_final.to(u_old.device),
        c_final.reshape(TILE_WEIGHTS).to(c_old.device),
        len(excursions),
        n_accepted,
        total_delta,
    )


# ============================================================================
# Tile-Level W_ldlq Recovery on Stored int8 dW (T=256 Full Circular Tile)
# ============================================================================


@dataclass
class WldlqRecoveryReport:
    dw_i8: torch.Tensor              # [N_tiles, 256] int8
    alpha_per_tile: torch.Tensor     # [N_tiles] float32
    alpha_histogram: Dict[str, int]
    alpha_zero_idempotent: int
    parity_mismatches: int
    n_tiles: int


def recover_tile_w_ldlq_int8(
    w_orig_norm: torch.Tensor,
    packed_ptq: torch.Tensor,
    rate: Union[str, int, RateProfile],
    *,
    dw_scale: float,
    mode: str = LOCKED_MODE,
    gain: Optional[float] = None,
    hessian_diag: Optional[torch.Tensor] = None,
    hessian_full: Optional[torch.Tensor] = None,
    bisect_iters: int = 8,
    w_halo: int = 48,
) -> WldlqRecoveryReport:
    """Recover full-tile (T=256) W_ldlq residual directly into stored int8 dW with Step-0 parity.

    Operates on complete T=256 circular tail-biting tiles (never independent 32-weight
    blocks). Uses the encode-time per-expert Hessian when provided, checks alpha=0
    idempotence first, and runs per-tile alpha bisection with halving fallback directly
    on the quantized int8 dW representation so re-encoding reproduces packed_ptq with
    0 mismatches.
    """
    prof = resolve_rate_profile(rate)
    device = w_orig_norm.device
    if device.type != "cuda":
        raise ValueError("recover_tile_w_ldlq_int8 requires CUDA tensors")

    x_orig = w_orig_norm.to(dtype=torch.float32).contiguous().view(-1, TILE_WEIGHTS)
    n_tiles = x_orig.shape[0]
    u_ptq = unpack_bit_ring_to_symbols(packed_ptq.to(device=device), prof.k_step)
    tbl_f32, tbl_f16 = get_utcvq2_codebook(prof, mode=mode, gain=gain, device=device)
    ext = load_s3r_ec_extension()

    c_ptq = ext.utcvq2_decode_symbols(u_ptq, tbl_f32, prof.k_step)  # [N_tiles, 256]
    curv_tiles: Optional[torch.Tensor] = None
    if hessian_diag is not None:
        curv_tiles = hessian_diag.to(device=device, dtype=torch.float32).contiguous()
        if curv_tiles.numel() == TILE_WEIGHTS:
            curv_tiles = curv_tiles.view(1, TILE_WEIGHTS).expand(n_tiles, TILE_WEIGHTS).contiguous()
        else:
            curv_tiles = curv_tiles.view(n_tiles, TILE_WEIGHTS).contiguous()

    # Compute LDLQ pre-quantization residual r = W_ldlq - c_ptq
    # When full encode-time Hessian H is supplied (for row-major [rows, cols] matrix),
    # recover the Cholesky-LDL feedback residual using H = L D L^T.
    if hessian_full is not None:
        h_mat = hessian_full.to(device=device, dtype=torch.float32)
        cols = h_mat.shape[0]
        if (n_tiles * TILE_WEIGHTS) % cols == 0:
            rows = (n_tiles * TILE_WEIGHTS) // cols
            eye = torch.eye(cols, device=device, dtype=torch.float32)
            damp = max(1e-6, 1e-4 * float(torch.diag(h_mat).mean().item()))
            l_chol = torch.linalg.cholesky(h_mat + damp * eye)
            d_diag = torch.diag(l_chol)
            l_unit = l_chol / d_diag.unsqueeze(0)
            # LDLQ error feedback U = L^T - I (strictly upper triangular)
            u_fb = l_unit.T - eye
            w_err = (x_orig.view(rows, cols) - c_ptq.view(rows, cols))
            r_full = (w_err + w_err @ u_fb.T).view(n_tiles, TILE_WEIGHTS)
            if curv_tiles is None:
                d_row = (d_diag ** 2).view(1, cols).expand(rows, cols).contiguous()
                curv_tiles = d_row.view(n_tiles, TILE_WEIGHTS)
        else:
            r_full = x_orig - c_ptq
    else:
        r_full = x_orig - c_ptq

    # Verify alpha = 0 idempotence Q(c_ptq) == u_ptq
    u_zero, _, _, _ = ext.utcvq2_half2_full_tile_viterbi(
        c_ptq, curv_tiles, tbl_f16, tbl_f32, prof.k_step, w_halo, False
    )
    zero_ok = (u_zero == u_ptq).all(dim=1)
    alpha_zero_idem = int(zero_ok.sum().item())

    # Per-tile alpha bisection directly on the stored int8 dW representation
    lo = torch.zeros((n_tiles,), dtype=torch.float32, device=device)
    hi = torch.ones((n_tiles,), dtype=torch.float32, device=device)
    best_alpha = torch.zeros((n_tiles,), dtype=torch.float32, device=device)
    best_dw = torch.zeros((n_tiles, TILE_WEIGHTS), dtype=torch.int8, device=device)

    def _quantize_i8_candidate(alpha_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cand_dw = torch.clamp(
            torch.round((alpha_vec.unsqueeze(1) * r_full) / dw_scale), -127.0, 127.0
        ).to(dtype=torch.int8)
        x_cand = c_ptq + cand_dw.to(dtype=torch.float32) * dw_scale
        return cand_dw, x_cand

    # Test alpha = 1.0 first (fast path for tiles whose full residual stays inside the Voronoi cell)
    cand_dw_1, x_cand_1 = _quantize_i8_candidate(hi)
    u_1, _, _, _ = ext.utcvq2_half2_full_tile_viterbi(
        x_cand_1, curv_tiles, tbl_f16, tbl_f32, prof.k_step, w_halo, False
    )
    pass_1 = (u_1 == u_ptq).all(dim=1)
    best_alpha = torch.where(pass_1, hi, best_alpha)
    best_dw = torch.where(pass_1.unsqueeze(1), cand_dw_1, best_dw)
    lo = torch.where(pass_1, hi, lo)

    # Bisection on tiles that did not pass at alpha = 1.0
    active_idx = torch.nonzero(~pass_1, as_tuple=False).view(-1)
    for _ in range(bisect_iters):
        if active_idx.numel() == 0:
            break
        mid = 0.5 * (lo[active_idx] + hi[active_idx])
        r_sub = r_full[active_idx]
        c_sub = c_ptq[active_idx]
        curv_sub = curv_tiles[active_idx] if curv_tiles is not None else None
        cand_dw = torch.clamp(
            torch.round((mid.unsqueeze(1) * r_sub) / dw_scale), -127.0, 127.0
        ).to(dtype=torch.int8)
        x_cand = c_sub + cand_dw.to(dtype=torch.float32) * dw_scale
        u_cand, _, _, _ = ext.utcvq2_half2_full_tile_viterbi(
            x_cand, curv_sub, tbl_f16, tbl_f32, prof.k_step, w_halo, False
        )
        ok = (u_cand == u_ptq[active_idx]).all(dim=1)
        pass_ids = active_idx[ok]
        fail_ids = active_idx[~ok]
        if pass_ids.numel() > 0:
            lo[pass_ids] = mid[ok]
            best_alpha[pass_ids] = mid[ok]
            best_dw[pass_ids] = cand_dw[ok]
        if fail_ids.numel() > 0:
            hi[fail_ids] = mid[~ok]

    # Halving fallback verification directly on stored best_dw
    x_verify = c_ptq + best_dw.to(dtype=torch.float32) * dw_scale
    u_ver, _, _, _ = ext.utcvq2_half2_full_tile_viterbi(
        x_verify, curv_tiles, tbl_f16, tbl_f32, prof.k_step, w_halo, False
    )
    bad = torch.nonzero(~(u_ver == u_ptq).all(dim=1), as_tuple=False).view(-1)
    for _ in range(6):
        if bad.numel() == 0:
            break
        best_alpha[bad] *= 0.5
        cand_dw = torch.clamp(
            torch.round((best_alpha[bad].unsqueeze(1) * r_full[bad]) / dw_scale), -127.0, 127.0
        ).to(dtype=torch.int8)
        best_dw[bad] = cand_dw
        x_sub = c_ptq[bad] + cand_dw.to(dtype=torch.float32) * dw_scale
        curv_sub = curv_tiles[bad] if curv_tiles is not None else None
        u_sub, _, _, _ = ext.utcvq2_half2_full_tile_viterbi(
            x_sub, curv_sub, tbl_f16, tbl_f32, prof.k_step, w_halo, False
        )
        still_bad = ~(u_sub == u_ptq[bad]).all(dim=1)
        bad = bad[still_bad]

    # If any non-convex tile still disagrees, force dw = 0 (alpha = 0 exact fallback)
    if bad.numel() > 0:
        best_alpha[bad] = 0.0
        best_dw[bad] = 0

    # Final parity check directly on stored int8 dW
    x_final = c_ptq + best_dw.to(dtype=torch.float32) * dw_scale
    u_final, _, _, _ = ext.utcvq2_half2_full_tile_viterbi(
        x_final, curv_tiles, tbl_f16, tbl_f32, prof.k_step, w_halo, False
    )
    mismatches = int((~(u_final == u_ptq).all(dim=1)).sum().item())

    alpha_cpu = best_alpha.detach().cpu()
    hist = {
        "alpha==0": int((alpha_cpu == 0.0).sum().item()),
        "(0, 0.25]": int(((alpha_cpu > 0.0) & (alpha_cpu <= 0.25)).sum().item()),
        "(0.25, 0.5]": int(((alpha_cpu > 0.25) & (alpha_cpu <= 0.50)).sum().item()),
        "(0.5, 0.75]": int(((alpha_cpu > 0.50) & (alpha_cpu <= 0.75)).sum().item()),
        "(0.75, 1.0)": int(((alpha_cpu > 0.75) & (alpha_cpu < 1.0)).sum().item()),
        "alpha==1": int((alpha_cpu >= 1.0).sum().item()),
    }
    return WldlqRecoveryReport(
        dw_i8=best_dw,
        alpha_per_tile=best_alpha,
        alpha_histogram=hist,
        alpha_zero_idempotent=alpha_zero_idem,
        parity_mismatches=mismatches,
        n_tiles=n_tiles,
    )


# ============================================================================
# Post-Flip LLVQ Alg. 3 Hessian s0 Projection Refit + Continuous Touch-Up
# ============================================================================


@dataclass
class S0RefitReport:
    s0_new: torch.Tensor
    max_abs_log_drift: float
    mean_abs_log_drift: float
    rows_clamped_pos: int
    rows_clamped_drift: int


def post_flip_llvq_s0_refit(
    s0_old: torch.Tensor,
    c_old: torch.Tensor,
    c_new: torch.Tensor,
    dw_i8: torch.Tensor,
    *,
    dw_scale: float,
    dw_scale_rows: Optional[torch.Tensor] = None,
    hessian_diag: Optional[torch.Tensor] = None,
    hessian_full: Optional[torch.Tensor] = None,
    ridge_lambda: float = 1e-6,
    max_log_drift: float = 0.10,
    min_s0: float = 1e-6,
    touchup_grad_s0: Optional[torch.Tensor] = None,
    touchup_lr: float = 0.0,
) -> Tuple[S0RefitReport, torch.Tensor]:
    """Refit per-row s0 via LLVQ Alg. 3 Hessian projection after discrete flips, clamped s0 > 0.

    Solves for each row i:
        s0_i* = (c_new_i^T H w_i) / (c_new_i^T H c_new_i + lambda)
    where w_i = s0_old_i * (c_old_i + dw_scale_i * dw_i8_i) is the exact latent master weight.
    Enforces strict positivity (s0_new >= min_s0) and scale-drift canary bounds
    (|log(s0_new / s0_old)| <= max_log_drift), optionally applies a continuous touch-up
    step on s0, and re-centers dw_i8 in the updated s0_new-normalized coordinates.
    """
    s0_prev = s0_old.to(dtype=torch.float32)
    orig_shape = s0_prev.shape
    s0_flat = s0_prev.reshape(-1)
    n_rows = s0_flat.numel()

    co = c_old.to(dtype=torch.float32).reshape(n_rows, -1)
    cn = c_new.to(dtype=torch.float32).reshape(n_rows, -1)
    dw_f = dw_i8.to(dtype=torch.float32).reshape(n_rows, -1)
    cols = co.shape[1]

    if dw_scale_rows is not None:
        sc_row = dw_scale_rows.to(device=co.device, dtype=torch.float32).reshape(n_rows, 1)
    else:
        sc_row = torch.full((n_rows, 1), float(dw_scale), device=co.device, dtype=torch.float32)

    w_master = s0_flat.unsqueeze(1) * (co + dw_f * sc_row)

    if hessian_full is not None:
        h_mat = hessian_full.to(device=co.device, dtype=torch.float32)
        if h_mat.shape != (cols, cols):
            raise ValueError(f"hessian_full shape {tuple(h_mat.shape)} != ({cols}, {cols})")
        cn_h = cn @ h_mat
        numer = (cn_h * w_master).sum(dim=1)
        denom = (cn_h * cn).sum(dim=1) + float(ridge_lambda)
    elif hessian_diag is not None:
        hd = hessian_diag.to(device=co.device, dtype=torch.float32)
        if hd.numel() == cols:
            hd = hd.view(1, cols)
        else:
            hd = hd.reshape(n_rows, cols)
        numer = (hd * cn * w_master).sum(dim=1)
        denom = (hd * cn * cn).sum(dim=1) + float(ridge_lambda)
    else:
        numer = (cn * w_master).sum(dim=1)
        denom = (cn * cn).sum(dim=1) + float(ridge_lambda)

    s0_star = numer / denom

    # Optional short continuous touch-up pass on s0
    if touchup_grad_s0 is not None and touchup_lr > 0.0:
        s0_star = s0_star - float(touchup_lr) * touchup_grad_s0.to(
            device=co.device, dtype=torch.float32
        ).reshape(n_rows)

    # Strictly clamp s0 > 0 and bound log-drift to protect canary max|log(s/s0)| < 0.1
    pos_clamped = int((s0_star < min_s0).sum().item())
    s0_pos = torch.clamp(s0_star, min=min_s0)

    s0_safe_prev = torch.clamp(s0_flat.abs(), min=min_s0)
    lo_bound = torch.clamp(s0_safe_prev * math.exp(-max_log_drift), min=min_s0)
    hi_bound = s0_safe_prev * math.exp(max_log_drift)
    drift_clamped = int(((s0_pos < lo_bound) | (s0_pos > hi_bound)).sum().item())
    s0_new_flat = torch.clamp(s0_pos, min=lo_bound, max=hi_bound)

    log_drift = torch.log(s0_new_flat / s0_safe_prev).abs()
    max_ld = float(log_drift.max().item()) if n_rows > 0 else 0.0
    mean_ld = float(log_drift.mean().item()) if n_rows > 0 else 0.0

    # Re-express residual in updated s0_new-normalized coordinates
    x_new_norm = w_master / s0_new_flat.unsqueeze(1)
    dw_recentered = torch.clamp(
        torch.round((x_new_norm - cn) / sc_row), -127.0, 127.0
    ).to(dtype=torch.int8).reshape(dw_i8.shape)

    report = S0RefitReport(
        s0_new=s0_new_flat.reshape(orig_shape),
        max_abs_log_drift=max_ld,
        mean_abs_log_drift=mean_ld,
        rows_clamped_pos=pos_clamped,
        rows_clamped_drift=drift_clamped,
    )
    return report, dw_recentered


# ============================================================================
# Discrete Windowed QAD Step Telemetry & Engine
# ============================================================================


@dataclass
class LayerStepTelemetry:
    layer_id: int
    matrix_name: str
    rate_id: str
    step_id: int
    n_tiles: int
    total_weights: int
    sat_count: int
    sat_frac: float
    changed_count: int
    changed_frac: float
    masked_count: int
    masked_frac: float
    dirty_tile_count: int
    selected_dirty_tiles: int
    deferred_dirty_tiles: int
    excursions_proposed: int
    excursions_accepted: int
    tiles_flipped: int
    flip_rate: float
    reversals_4step: int
    reversal_rate_4step: float
    round_err_mean: float
    dw_rms_norm: float
    dw_snr_vs_sqrt_steps_lsb: float
    full_sweep_ran: bool
    viterbi_elapsed_ms: float
    viterbi_backend: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "matrix_name": self.matrix_name,
            "rate_id": self.rate_id,
            "step_id": self.step_id,
            "n_tiles": self.n_tiles,
            "sat_frac": self.sat_frac,
            "changed_frac": self.changed_frac,
            "masked_frac": self.masked_frac,
            "dirty_tile_count": self.dirty_tile_count,
            "selected_dirty_tiles": self.selected_dirty_tiles,
            "deferred_dirty_tiles": self.deferred_dirty_tiles,
            "excursions_proposed": self.excursions_proposed,
            "excursions_accepted": self.excursions_accepted,
            "tiles_flipped": self.tiles_flipped,
            "flip_rate": self.flip_rate,
            "reversal_rate_4step": self.reversal_rate_4step,
            "round_err_mean": self.round_err_mean,
            "dw_rms_norm": self.dw_rms_norm,
            "dw_snr_vs_sqrt_steps_lsb": self.dw_snr_vs_sqrt_steps_lsb,
            "full_sweep_ran": self.full_sweep_ran,
            "viterbi_elapsed_ms": self.viterbi_elapsed_ms,
            "viterbi_backend": self.viterbi_backend,
        }


class DiscreteWindowedQADEngine:
    """Orchestrates full-weight CPU-pinned int8 dW streaming and windowed re-Viterbi QAD."""

    def __init__(
        self,
        config: DiscreteQADConfig,
        master_store: PinnedInt8MasterStore,
        *,
        device: Union[str, torch.device] = "cuda",
        viterbi_backend_override: Optional[Callable[..., Any]] = None,
    ):
        self.config = config
        self.store = master_store
        self.device = torch.device(device)
        self.streamer = DoubleBufferedLayerStreamer(device=self.device)
        self.ext = load_s3r_ec_extension()
        self.viterbi_backend_override = viterbi_backend_override
        self._s0_frozen = bool(config.freeze_s0_during_discrete_gate)
        self.step_history: List[LayerStepTelemetry] = []
        self.snr_checkpoints: Dict[int, Dict[str, float]] = {}

    @property
    def s0_frozen(self) -> bool:
        return self._s0_frozen

    def set_discrete_gate_s0_freeze(self, frozen: bool) -> None:
        self._s0_frozen = bool(frozen)

    def update_s0_continuous(
        self, layer_id: int, matrix_name: str, new_s0: torch.Tensor
    ) -> None:
        """Co-scale s0 without mutating codebook-normalized int8 dW (blocked while s0 frozen)."""
        if self._s0_frozen:
            raise RuntimeError(
                "s0 is frozen during the discrete QAD gate; use post_flip_llvq_s0_refit "
                "after discrete updates or unfreeze explicitly."
            )
        shard = self.store.shards[(int(layer_id), str(matrix_name))]
        shard.assert_single_owner(self.config.ep_rank)
        shard.s0_cpu.copy_(
            new_s0.detach().to(device="cpu", dtype=torch.float32).view_as(shard.s0_cpu)
        )

    def _select_top_k_dirty_tiles(
        self,
        dirty_flags: torch.Tensor,
        dirty_excess: torch.Tensor,
        dirty_window_mask: torch.Tensor,
        prof: RateProfile,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Select top-K dirty tiles prioritized by certified excess within branch-work budget."""
        dirty_ids = torch.nonzero(dirty_flags != 0, as_tuple=False).view(-1)
        total_dirty = int(dirty_ids.numel())
        if total_dirty == 0:
            empty_i64 = torch.empty((0,), dtype=torch.int64, device=self.device)
            empty_i32 = torch.empty((0,), dtype=torch.int32, device=self.device)
            return empty_i64, empty_i32, empty_i32, 0

        # Prioritize highest certified excess (drift_l2_acc - cert_radius) first
        excess_vals = dirty_excess[dirty_ids]
        order = torch.argsort(excess_vals, descending=True)
        ordered_ids = dirty_ids[order]

        cap = min(total_dirty, int(self.config.max_dirty_tiles_per_step))
        cand_ids = ordered_ids[:cap]
        cand_masks = dirty_window_mask[cand_ids].detach().cpu().tolist()

        pad_steps = self.config.window_pad_multiplier * prof.state_flush_steps
        min_steps = max(prof.state_flush_steps * 2, 8)
        branch_weight = prof.branch_cost_weight
        budget = int(self.config.max_branch_work_budget)

        chosen_ids: List[int] = []
        chosen_starts: List[int] = []
        chosen_lens: List[int] = []
        used_work = 0

        cand_id_list = cand_ids.detach().cpu().tolist()
        for tid, mask_val in zip(cand_id_list, cand_masks):
            t_start, win_len = _minimal_circular_window_from_mask(mask_val, pad_steps, min_steps)
            if win_len == 0:
                t_start, win_len = 0, TILE_STEPS
            work = branch_weight * win_len
            if chosen_ids and (used_work + work) > budget:
                break
            chosen_ids.append(tid)
            chosen_starts.append(t_start)
            chosen_lens.append(win_len)
            used_work += work

        deferred = total_dirty - len(chosen_ids)
        return (
            torch.tensor(chosen_ids, dtype=torch.int64, device=self.device),
            torch.tensor(chosen_starts, dtype=torch.int32, device=self.device),
            torch.tensor(chosen_lens, dtype=torch.int32, device=self.device),
            deferred,
        )

    def _run_windowed_reviterbi_and_hysteresis(
        self,
        slot: _GpuLayerStageSlot,
        shard: LayerDiscreteShard,
        tile_ids: torch.Tensor,
        win_starts: torch.Tensor,
        win_lens: torch.Tensor,
        *,
        step_id: int,
        curv_tiles: Optional[torch.Tensor],
        full_sweep: bool,
    ) -> Tuple[int, int, int, int, float, str]:
        """Run half2 windowed or full-tile re-Viterbi + 12-bit excursion-split FP32 hysteresis."""
        if tile_ids.numel() == 0:
            return 0, 0, 0, 0, 0.0, "none"

        t_begin = time.perf_counter()
        prof = resolve_rate_profile(shard.rate_id)
        dw_scale = self.config.resolved_dw_scale(shard.rate_id)
        tbl_f32, tbl_f16 = get_utcvq2_codebook(prof, mode=self.config.mode, device=self.device)

        n_sel = int(tile_ids.numel())
        packed_old = slot.packed_codes[tile_ids]
        u_old = unpack_bit_ring_to_symbols(packed_old, prof.k_step)
        c_old = self.ext.utcvq2_decode_symbols(u_old, tbl_f32, prof.k_step)

        dw_sub = slot.dw_i8[tile_ids].to(dtype=torch.float32)
        if slot.dw_scale_rows is not None:
            # Map each element in selected tiles to its per-row dw_scale
            pos = torch.arange(TILE_WEIGHTS, device=self.device, dtype=torch.int64).unsqueeze(0)
            if shard.tile_layout == "n4k64":
                k_tiles = shard.cols // 64
                row_ids = (tile_ids.unsqueeze(1) // k_tiles) * 4 + (pos // 64)
            else:
                elem_ids = tile_ids.unsqueeze(1) * TILE_WEIGHTS + pos
                row_ids = elem_ids // shard.cols
            sc_elem = slot.dw_scale_rows[row_ids]
            x_master = c_old + dw_sub * sc_elem
        else:
            x_master = c_old + dw_sub * dw_scale

        curv_sub = None
        if curv_tiles is not None:
            curv_sub = curv_tiles[tile_ids]

        # Decide backend: user override -> encoder.viterbi_npk2 -> built-in s3r_ec half2 kernel
        vnpk2 = _try_load_viterbi_npk2() if self.config.prefer_viterbi_npk2_backend else None
        backend_name = "s3r_ec_half2"
        use_external_hysteresis = False
        used_vnpk2 = False

        if self.viterbi_backend_override is not None:
            backend_name = "custom_override"
            prop_sym, prop_w, new_base, new_gap = self.viterbi_backend_override(
                x_master, u_old, packed_old, win_starts, win_lens, prof, curv_sub, full_sweep
            )
            used_vnpk2 = True
        elif vnpk2 is not None and not full_sweep:
            try:
                # Delegate windowed fixed-endpoint re-Viterbi directly to encoder.viterbi_npk2
                res = vnpk2.viterbi_windowed_qad_half2(
                    x_master,
                    packed_old,
                    prof.rate_id,
                    t_start=win_starts,
                    win_len=win_lens,
                    tau=self.config.hysteresis_tau,
                    d_t=curv_sub,
                    mode=self.config.mode,
                )
                backend_name = "encoder.viterbi_npk2"
                u_final = unpack_bit_ring_to_symbols(res.packed, prof.k_step)
                c_final = res.q.view(n_sel, TILE_WEIGHTS)
                n_exc_tot = int(res.n_excursions.sum().item())
                n_acc_tot = int(res.n_accepted.sum().item())
                # Refresh certified base_cost & exact off-path gap_delta on the updated tiles
                _, _, new_base, new_gap = self.ext.utcvq2_half2_windowed_viterbi(
                    x_master,
                    curv_sub,
                    tbl_f16,
                    tbl_f32,
                    u_final,
                    torch.zeros((n_sel,), dtype=torch.int32, device=self.device),
                    torch.full((n_sel,), TILE_STEPS, dtype=torch.int32, device=self.device),
                    prof.k_step,
                    True,
                )
                use_external_hysteresis = True
                used_vnpk2 = True
            except Exception:
                used_vnpk2 = False
        elif vnpk2 is not None and full_sweep:
            try:
                res = vnpk2.viterbi_circular_curvetq_half2(
                    x_master,
                    prof.rate_id,
                    d_t=curv_sub,
                    mode=self.config.mode,
                    w_halo=self.config.w_halo_full_sweep,
                )
                backend_name = "encoder.viterbi_npk2_full"
                prop_sym = unpack_bit_ring_to_symbols(res.packed, prof.k_step)
                prop_w = res.q.view(n_sel, TILE_WEIGHTS)
                _, _, new_base, new_gap = self.ext.utcvq2_half2_windowed_viterbi(
                    x_master,
                    curv_sub,
                    tbl_f16,
                    tbl_f32,
                    prop_sym,
                    torch.zeros((n_sel,), dtype=torch.int32, device=self.device),
                    torch.full((n_sel,), TILE_STEPS, dtype=torch.int32, device=self.device),
                    prof.k_step,
                    True,
                )
                used_vnpk2 = True
            except Exception:
                used_vnpk2 = False

        if not used_vnpk2:
            if full_sweep:
                prop_sym, prop_w, new_base, new_gap = self.ext.utcvq2_half2_full_tile_viterbi(
                    x_master,
                    curv_sub,
                    tbl_f16,
                    tbl_f32,
                    prof.k_step,
                    self.config.w_halo_full_sweep,
                    True,
                )
            else:
                # Auto-grow window if proposed flip touches either pinned window edge
                cur_ws = win_starts.clone()
                cur_wl = win_lens.clone()
                prop_sym, prop_w, new_base, new_gap = self.ext.utcvq2_half2_windowed_viterbi(
                    x_master, curv_sub, tbl_f16, tbl_f32, u_old, cur_ws, cur_wl, prof.k_step, True
                )
                for _ in range(self.config.max_window_expansions):
                    diff = prop_sym != u_old
                    ws_cpu = cur_ws.detach().cpu().tolist()
                    wl_cpu = cur_wl.detach().cpu().tolist()
                    grow_indices: List[int] = []
                    for i in range(n_sel):
                        if wl_cpu[i] >= TILE_STEPS:
                            continue
                        left_edge = ws_cpu[i] % TILE_STEPS
                        right_edge = (ws_cpu[i] + wl_cpu[i] - 1) % TILE_STEPS
                        if bool(diff[i, left_edge].item()) or bool(diff[i, right_edge].item()):
                            grow_indices.append(i)
                    if not grow_indices:
                        break
                    pad_add = 2 * prof.state_flush_steps
                    for i in grow_indices:
                        new_len = min(TILE_STEPS, wl_cpu[i] + 2 * pad_add)
                        cur_ws[i] = 0 if new_len >= TILE_STEPS else (ws_cpu[i] - pad_add) % TILE_STEPS
                        cur_wl[i] = new_len
                    g_idx = torch.tensor(grow_indices, dtype=torch.long, device=self.device)
                    p_s, p_w, n_b, n_g = self.ext.utcvq2_half2_windowed_viterbi(
                        x_master[g_idx],
                        curv_sub[g_idx] if curv_sub is not None else None,
                        tbl_f16,
                        tbl_f32,
                        u_old[g_idx],
                        cur_ws[g_idx],
                        cur_wl[g_idx],
                        prof.k_step,
                        True,
                    )
                    prop_sym[g_idx] = p_s
                    prop_w[g_idx] = p_w
                    new_base[g_idx] = n_b
                    new_gap[g_idx] = n_g

        if not use_external_hysteresis:
            u_final = u_old.clone()
            c_final = c_old.clone()
            n_exc_tot = 0
            n_acc_tot = 0
            for i in range(n_sel):
                uf_i, cf_i, ne_i, na_i, _ = excursion_split_hysteresis_tile(
                    u_old[i],
                    prop_sym[i],
                    c_old[i],
                    prop_w[i],
                    x_master[i],
                    prof.k_step,
                    tau=self.config.hysteresis_tau,
                    d_curv=curv_sub[i] if curv_sub is not None else None,
                )
                u_final[i] = uf_i
                c_final[i] = cf_i
                n_exc_tot += ne_i
                n_acc_tot += na_i

            # Recompute exact base_cost for tiles where hysteresis rejected some/all excursions
            if n_acc_tot < n_exc_tot:
                d_w = curv_sub if curv_sub is not None else torch.ones_like(x_master)
                new_base = (d_w * (x_master - c_final) ** 2).sum(dim=1).to(dtype=torch.float16)

        packed_final = pack_symbols_to_bit_ring(u_final, prof.k_step)
        flipped_mask = (packed_final != packed_old).any(dim=1)
        tiles_flipped = int(flipped_mask.sum().item())

        # Track 4-step reversal rate canary on host
        reversals_4step = 0
        if tiles_flipped > 0:
            flipped_ids_cpu = tile_ids[flipped_mask].detach().cpu()
            new_hashes = _hash_packed_tiles_cpu(packed_final[flipped_mask])
            old_hashes = _hash_packed_tiles_cpu(packed_old[flipped_mask])
            for k_idx, tid_val in enumerate(flipped_ids_cpu.tolist()):
                prev_step = int(shard.last_flip_step[tid_val].item())
                if (step_id - prev_step) <= 4 and int(new_hashes[k_idx].item()) == int(shard.prev_packed_hash[tid_val].item()):
                    reversals_4step += 1
                shard.last_flip_step[tid_val] = int(step_id)
                shard.prev_packed_hash[tid_val] = old_hashes[k_idx]

        # Commit updated packed codes and re-center int8 dW via Antithetic S3R-EC
        slot.packed_codes[tile_ids] = packed_final
        if shard.tile_layout == "n4k64":
            row_stride_recenter = 64
            dw_scale_rows_recenter = (
                _expand_row_vec_for_n4k64(
                    slot.dw_scale_rows, shard.num_local_experts, shard.rows_per_expert, shard.cols
                )
                if slot.dw_scale_rows is not None
                else None
            )
        else:
            row_stride_recenter = shard.cols
            dw_scale_rows_recenter = slot.dw_scale_rows

        self.ext.recenter_dw_after_flip(
            slot.dw_i8,
            tile_ids,
            c_old,
            c_final,
            dw_scale_rows_recenter,
            new_base,
            new_gap,
            slot.tile_base_cost,
            slot.tile_gap_delta,
            slot.drift_l2_acc,
            slot.dirty_window_mask,
            slot.dirty_flags,
            slot.dirty_excess,
            row_stride_recenter,
            shard.tiles_per_expert,
            dw_scale,
            int(step_id),
            shard.layer_id,
            shard.expert_offset,
            shard.matrix_id,
            self.config.seed & 0xFFFFFFFF,
            (self.config.seed >> 32) & 0xFFFFFFFF,
        )

        elapsed_ms = (time.perf_counter() - t_begin) * 1000.0
        return n_exc_tot, n_acc_tot, tiles_flipped, reversals_4step, elapsed_ms, backend_name

    def step_streamed_layers(
        self,
        layer_order: Sequence[Tuple[int, str]],
        grad_provider: Callable[[int, str], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
        *,
        step_id: int,
        apply_post_flip_s0_refit: bool = False,
        refit_hessian_provider: Optional[Callable[[int, str], Optional[torch.Tensor]]] = None,
    ) -> List[LayerStepTelemetry]:
        """Run one discrete QAD step across layers using double-buffered async H2D/D2H streaming.

        Args:
          layer_order: Ordered list of (layer_id, matrix_name) keys to stream.
          grad_provider: Callable returning (grad [E, rows, cols], n_tokens [E],
            optional curv_diag [N_tiles, 256]) on CUDA for the requested layer shard.
          step_id: 1-based global QAD step index.
          apply_post_flip_s0_refit: If True, run LLVQ Alg. 3 Hessian s0 projection on
            layers with accepted discrete flips after unfreezing/refitting s0.
          refit_hessian_provider: Optional callable returning diagonal or full Hessian
            for post-flip s0 refit.
        """
        if not layer_order:
            return []

        results: List[LayerStepTelemetry] = []
        full_sweep = (
            self.config.full_sweep_interval > 0
            and step_id > 0
            and (step_id % self.config.full_sweep_interval) == 0
        )

        # Prefetch first layer into slot 0
        first_shard = self.store.shards[layer_order[0]]
        first_shard.assert_single_owner(self.config.ep_rank)
        self.streamer.prefetch_h2d(0, first_shard)

        for idx, key in enumerate(layer_order):
            slot_idx = idx & 1
            shard = self.store.shards[key]
            shard.assert_single_owner(self.config.ep_rank)

            # Overlap layer L+1 H2D prefetch while computing layer L
            if idx + 1 < len(layer_order):
                next_shard = self.store.shards[layer_order[idx + 1]]
                next_shard.assert_single_owner(self.config.ep_rank)
                self.streamer.prefetch_h2d((idx + 1) & 1, next_shard)

            slot = self.streamer.wait_for_slot(slot_idx)
            grad, n_tokens, curv_tiles = grad_provider(shard.layer_id, shard.matrix_name)
            if shard.tile_layout == "n4k64":
                if grad.dim() == 3:
                    grad_flat = tile_tensor_n4_k64(grad)
                elif (
                    grad.dim() == 2
                    and grad.shape == (shard.rows_per_expert, shard.cols)
                    and shard.num_local_experts == 1
                ):
                    grad_flat = tile_tensor_n4_k64(grad)
                elif grad.dim() == 2 and grad.shape == (shard.n_tiles, TILE_WEIGHTS):
                    grad_flat = grad.contiguous()
                else:
                    raise ValueError(
                        f"Expected grad shape [{shard.num_local_experts}, {shard.rows_per_expert}, {shard.cols}] "
                        f"or [{shard.n_tiles}, {TILE_WEIGHTS}] for tile_layout='n4k64', got {tuple(grad.shape)}"
                    )
                if curv_tiles is not None:
                    if curv_tiles.dim() == 3:
                        curv_tiles = tile_tensor_n4_k64(curv_tiles)
                    elif (
                        curv_tiles.dim() == 2
                        and curv_tiles.shape == (shard.rows_per_expert, shard.cols)
                        and shard.num_local_experts == 1
                    ):
                        curv_tiles = tile_tensor_n4_k64(curv_tiles)
                    elif curv_tiles.dim() == 1 and curv_tiles.numel() == shard.cols:
                        curv_tiles = (
                            curv_tiles.to(device=self.device, dtype=torch.float32)
                            .view(1, 1, shard.cols // 64, 1, 64)
                            .expand(
                                shard.num_local_experts,
                                shard.rows_per_expert // 4,
                                shard.cols // 64,
                                4,
                                64,
                            )
                            .reshape(-1, TILE_WEIGHTS)
                            .contiguous()
                        )
                row_stride_kernel = 64
                s0_kernel = _expand_row_vec_for_n4k64(
                    slot.s0, shard.num_local_experts, shard.rows_per_expert, shard.cols
                )
                dw_scale_rows_kernel = (
                    _expand_row_vec_for_n4k64(
                        slot.dw_scale_rows, shard.num_local_experts, shard.rows_per_expert, shard.cols
                    )
                    if slot.dw_scale_rows is not None
                    else None
                )
            else:
                grad_flat = grad.contiguous().view(shard.n_tiles, TILE_WEIGHTS)
                row_stride_kernel = shard.cols
                s0_kernel = slot.s0.view(-1)
                dw_scale_rows_kernel = slot.dw_scale_rows
            n_tok_gpu = n_tokens.to(device=self.device, dtype=torch.int64).contiguous()

            prof = resolve_rate_profile(shard.rate_id)
            dw_scale = self.config.resolved_dw_scale(shard.rate_id)
            sigma_r = self.config.resolved_sigma_r(shard.rate_id)

            # Estimate expert weight Frobenius norms ||W_e||_F = sqrt(cols * sum_r s0[e, r]^2)
            # (since codebook-normalized weights have unit RMS).
            w_norm = torch.sqrt(
                torch.clamp((slot.s0 ** 2).sum(dim=1) * float(shard.cols), min=1e-12)
            )
            eta_per_expert, _, _ = self.ext.compute_cold_expert_trust_ratio(
                grad_flat.view(shard.num_local_experts, -1),
                slot.dw_i8.view(shard.num_local_experts, -1),
                w_norm,
                n_tok_gpu,
                dw_scale,
                self.config.tau_trust,
                sigma_r,
                self.config.lr,
                self.config.n_ref_tokens,
                self.config.max_trust_ratio,
                self.config.trust_ratio_eps,
            )

            stats_i64, stats_f64 = self.ext.s3r_ec_quest_ste_step(
                slot.dw_i8,
                grad_flat,
                s0_kernel,
                dw_scale_rows_kernel,
                eta_per_expert,
                slot.tile_base_cost,
                slot.tile_gap_delta,
                slot.drift_l2_acc,
                slot.dirty_window_mask,
                slot.dirty_flags,
                slot.dirty_excess,
                slot.tile_ec_bias,
                row_stride_kernel,
                shard.tiles_per_expert,
                0.0,
                dw_scale,
                self.config.tau_trust,
                sigma_r,
                self.config.hysteresis_tau,
                int(step_id),
                shard.layer_id,
                shard.expert_offset,
                shard.matrix_id,
                self.config.seed & 0xFFFFFFFF,
                (self.config.seed >> 32) & 0xFFFFFFFF,
            )

            sat_count = int(stats_i64[0].item())
            changed_count = int(stats_i64[1].item())
            masked_count = int(stats_i64[2].item())
            dirty_tile_count = int(stats_i64[3].item())
            round_err_sum = float(stats_f64[0].item())

            # Preserve pre-flip decoded weights if post-flip s0 refit is requested
            c_before_flip: Optional[torch.Tensor] = None
            if apply_post_flip_s0_refit:
                tbl_f32, _ = get_utcvq2_codebook(prof, mode=self.config.mode, device=self.device)
                u_before = unpack_bit_ring_to_symbols(slot.packed_codes, prof.k_step)
                c_before_flip = self.ext.utcvq2_decode_symbols(u_before, tbl_f32, prof.k_step)

            if full_sweep:
                sel_ids = torch.arange(shard.n_tiles, dtype=torch.int64, device=self.device)
                sel_ws = torch.zeros((shard.n_tiles,), dtype=torch.int32, device=self.device)
                sel_wl = torch.full((shard.n_tiles,), TILE_STEPS, dtype=torch.int32, device=self.device)
                deferred = 0
            else:
                sel_ids, sel_ws, sel_wl, deferred = self._select_top_k_dirty_tiles(
                    slot.dirty_flags, slot.dirty_excess, slot.dirty_window_mask, prof
                )

            n_exc, n_acc, tiles_flipped, rev_4, vit_ms, backend_name = (
                self._run_windowed_reviterbi_and_hysteresis(
                    slot,
                    shard,
                    sel_ids,
                    sel_ws,
                    sel_wl,
                    step_id=step_id,
                    curv_tiles=curv_tiles,
                    full_sweep=full_sweep,
                )
            )

            if apply_post_flip_s0_refit and tiles_flipped > 0 and c_before_flip is not None:
                tbl_f32, _ = get_utcvq2_codebook(prof, mode=self.config.mode, device=self.device)
                u_after = unpack_bit_ring_to_symbols(slot.packed_codes, prof.k_step)
                c_after = self.ext.utcvq2_decode_symbols(u_after, tbl_f32, prof.k_step)
                h_refit = (
                    refit_hessian_provider(shard.layer_id, shard.matrix_name)
                    if refit_hessian_provider is not None
                    else None
                )
                if shard.tile_layout == "n4k64":
                    c_before_rm = untile_tensor_n4_k64(
                        c_before_flip, shard.rows_per_expert, shard.cols, num_experts=shard.num_local_experts
                    )
                    c_after_rm = untile_tensor_n4_k64(
                        c_after, shard.rows_per_expert, shard.cols, num_experts=shard.num_local_experts
                    )
                    dw_rm = untile_tensor_n4_k64(
                        slot.dw_i8, shard.rows_per_expert, shard.cols, num_experts=shard.num_local_experts
                    )
                else:
                    c_before_rm = c_before_flip
                    c_after_rm = c_after
                    dw_rm = slot.dw_i8

                refit_rep, dw_recentered = post_flip_llvq_s0_refit(
                    slot.s0,
                    c_before_rm,
                    c_after_rm,
                    dw_rm,
                    dw_scale=dw_scale,
                    dw_scale_rows=slot.dw_scale_rows,
                    hessian_diag=h_refit if (h_refit is not None and h_refit.dim() <= 1) else None,
                    hessian_full=h_refit if (h_refit is not None and h_refit.dim() == 2) else None,
                    ridge_lambda=self.config.llvq_ridge_lambda,
                    max_log_drift=self.config.max_s0_log_drift,
                )
                slot.s0.copy_(refit_rep.s0_new)
                if shard.tile_layout == "n4k64":
                    slot.dw_i8.copy_(tile_tensor_n4_k64(dw_recentered))
                else:
                    slot.dw_i8.copy_(dw_recentered)

            # Compute dW signal-to-noise ratio vs sqrt(steps) * LSB
            if slot.dw_scale_rows is not None:
                mean_lsb = float(slot.dw_scale_rows.mean().item())
                if shard.tile_layout == "n4k64":
                    assert dw_scale_rows_kernel is not None
                    dw_norm_f = (
                        slot.dw_i8.to(dtype=torch.float32).view(-1, 64)
                        * dw_scale_rows_kernel.view(-1, 1)
                    )
                else:
                    dw_norm_f = slot.dw_i8.to(dtype=torch.float32).view(
                        shard.num_local_experts * shard.rows_per_expert, shard.cols
                    ) * slot.dw_scale_rows.view(-1, 1)
                dw_rms = float(torch.sqrt((dw_norm_f ** 2).mean()).item())
            else:
                mean_lsb = dw_scale
                dw_rms = float(
                    torch.sqrt((slot.dw_i8.to(dtype=torch.float32) ** 2).mean()).item()
                ) * dw_scale
            noise_floor = math.sqrt(max(1, int(step_id))) * max(mean_lsb, 1e-12)
            dw_snr = dw_rms / noise_floor

            # Write modified layer shard back to pinned CPU RAM asynchronously
            self.streamer.writeback_d2h(slot_idx, shard)

            tot_w = shard.total_weights
            tel = LayerStepTelemetry(
                layer_id=shard.layer_id,
                matrix_name=shard.matrix_name,
                rate_id=shard.rate_id,
                step_id=int(step_id),
                n_tiles=shard.n_tiles,
                total_weights=tot_w,
                sat_count=sat_count,
                sat_frac=sat_count / float(tot_w),
                changed_count=changed_count,
                changed_frac=changed_count / float(tot_w),
                masked_count=masked_count,
                masked_frac=masked_count / float(tot_w),
                dirty_tile_count=dirty_tile_count,
                selected_dirty_tiles=int(sel_ids.numel()),
                deferred_dirty_tiles=deferred,
                excursions_proposed=n_exc,
                excursions_accepted=n_acc,
                tiles_flipped=tiles_flipped,
                flip_rate=tiles_flipped / float(max(1, shard.n_tiles)),
                reversals_4step=rev_4,
                reversal_rate_4step=rev_4 / float(max(1, tiles_flipped)),
                round_err_mean=round_err_sum / float(tot_w),
                dw_rms_norm=dw_rms,
                dw_snr_vs_sqrt_steps_lsb=dw_snr,
                full_sweep_ran=full_sweep,
                viterbi_elapsed_ms=vit_ms,
                viterbi_backend=backend_name,
            )
            results.append(tel)
            self.step_history.append(tel)

            if step_id in (64, 192):
                self.snr_checkpoints.setdefault(step_id, {})[
                    f"L{shard.layer_id:02d}_{shard.matrix_name}"
                ] = dw_snr

        self.streamer.synchronize_all()
        return results

    def summarize_health_canaries(self) -> Dict[str, Any]:
        """Aggregate per-layer saturation, flip rates by rate class, reversal rate, and SNR."""
        per_layer_sat: Dict[int, float] = {}
        per_rate_flips: Dict[str, List[float]] = {}
        max_sat = 0.0
        max_rev = 0.0
        total_flipped = 0

        for t in self.step_history:
            per_layer_sat[t.layer_id] = max(per_layer_sat.get(t.layer_id, 0.0), t.sat_frac)
            per_rate_flips.setdefault(t.rate_id, []).append(t.flip_rate)
            max_sat = max(max_sat, t.sat_frac)
            max_rev = max(max_rev, t.reversal_rate_4step)
            total_flipped += t.tiles_flipped

        mean_flip_by_rate = {
            r: (sum(vals) / len(vals) if vals else 0.0) for r, vals in per_rate_flips.items()
        }
        return {
            "max_sat_frac": max_sat,
            "sat_canary_pass": max_sat < self.config.sat_canary_limit,
            "per_layer_max_sat_frac": per_layer_sat,
            "max_reversal_rate_4step": max_rev,
            "reversal_canary_pass": max_rev < self.config.reversal_canary_limit,
            "total_tiles_flipped": total_flipped,
            "mean_flip_rate_by_rate": mean_flip_by_rate,
            "snr_checkpoints": self.snr_checkpoints,
            "peak_gpu_staging_slots": self.streamer.peak_slot_count,
            "staged_vram_bytes": self.streamer.staged_vram_bytes(),
            "pinned_host_bytes": self.store.total_pinned_bytes(),
        }


__all__ = [
    "TILE_WEIGHTS",
    "TILE_STEPS",
    "STATE_BITS",
    "NUM_STATES",
    "DS41_ROUTED_PARAMS_TOTAL",
    "RateProfile",
    "RATE_PROFILES",
    "K_STEP_TO_PROFILE",
    "resolve_matrix_id",
    "tile_tensor_n4_k64",
    "untile_tensor_n4_k64",
    "HostRamLedger",
    "compute_543b_host_ram_ledger",
    "detect_numa_nodes",
    "target_numa_node_for_rank",
    "allocate_numa_pinned_tensor",
    "load_s3r_ec_extension",
    "get_utcvq2_codebook",
    "pack_symbols_to_bit_ring",
    "unpack_bit_ring_to_symbols",
    "compute_circular_states_and_words",
    "excursion_split_hysteresis_tile",
    "WldlqRecoveryReport",
    "recover_tile_w_ldlq_int8",
    "S0RefitReport",
    "post_flip_llvq_s0_refit",
    "DiscreteQADConfig",
    "LayerDiscreteShard",
    "PinnedInt8MasterStore",
    "DoubleBufferedLayerStreamer",
    "LayerStepTelemetry",
    "DiscreteWindowedQADEngine",
]
