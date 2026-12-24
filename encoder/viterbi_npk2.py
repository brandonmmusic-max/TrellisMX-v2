"""PyTorch CUDA JIT extension wrapper for procedural-npk2 half2 CurveTQ Viterbi.

Implements the frozen 5-rate procedural-npk2 (UTCVQ2-E4M3, layout trle-v1)
specification from ``encoder.npk2_spec``:
  - Locked primary mode: ``direct`` (``bit_mode = 0``, ``M_CONST = 0x61C86A4D``,
    ``C_CONST = 0x85EBCA6B``, ``utcvq2-direct-u4096``)
  - Secondary mode: ``monokor`` (``bit_mode = 1``, ``M_CONST = 0x61C86A4D``,
    ``C_CONST = 0x85EBCA6B``)
  - Vector dimension V = 2, tile length T = 256 (M = 128 circular steps)
  - Constant survivor state count U = 4,096 (S_BITS = 12), window L_r = 12 + k_step
  - Rates: r20 (k=4, 64B), r25 (k=5, 80B), r30 (k=6, 96B), r35 (k=7, 112B), r40 (k=8, 128B)
  - Bit-ring layout (trle-v1): uint8[16*k_step] viewed as little-endian uint32[4*k_step];
    transition word w[tp] reads L_r bits starting at bit_pos = (tp * k_step) mod N_bits.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Tuple, Union

import torch
from torch.utils.cpp_extension import load as _load_cpp_extension

try:
    from .npk2_spec import (
        BIT_MODE as LOCKED_BIT_MODE,
        BIT_MODE_DIRECT,
        BIT_MODE_MONOKOR,
        C_CONST,
        CODEC_VARIANT,
        DEFAULT_GAIN,
        DEFAULT_GAIN_MONOKOR,
        K_STEP,
        L_WINDOW,
        LAYOUT_VERSION,
        LOCKED_MODE,
        M_CONST,
        M_CONST_MONOKOR,
        PAL_HB16,
        RATE_BPW,
        RATES,
        STATE_BITS,
        TILE_BYTES,
        TILE_STEPS,
        TILE_WEIGHTS,
        U_STATES as NUM_STATES,
        normalize_bit_mode,
    )
except ImportError:  # pragma: no cover
    from npk2_spec import (  # type: ignore[no-redef]
        BIT_MODE as LOCKED_BIT_MODE,
        BIT_MODE_DIRECT,
        BIT_MODE_MONOKOR,
        C_CONST,
        CODEC_VARIANT,
        DEFAULT_GAIN,
        DEFAULT_GAIN_MONOKOR,
        K_STEP,
        L_WINDOW,
        LAYOUT_VERSION,
        LOCKED_MODE,
        M_CONST,
        M_CONST_MONOKOR,
        PAL_HB16,
        RATE_BPW,
        RATES,
        STATE_BITS,
        TILE_BYTES,
        TILE_STEPS,
        TILE_WEIGHTS,
        U_STATES as NUM_STATES,
        normalize_bit_mode,
    )


DEFAULT_C_CONST = C_CONST


@dataclass(frozen=True)
class RateSpec:
    rate_id: str
    bpw: float
    k_step: int
    window_bits: int
    tile_bytes: int
    num_states: int = NUM_STATES
    num_preds: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "num_preds", 1 << self.k_step)


RATE_SPECS: Dict[str, RateSpec] = {
    r: RateSpec(r, RATE_BPW[r], K_STEP[r], L_WINDOW[r], TILE_BYTES[r])
    for r in RATES
}

K_STEP_TO_RATE: Dict[int, RateSpec] = {spec.k_step: spec for spec in RATE_SPECS.values()}


@dataclass(frozen=True)
class CodecModeSpec:
    name: str
    bit_mode: int
    M_const: int
    C_const: int
    default_gains: Dict[str, float]


MODE_SPECS: Dict[str, CodecModeSpec] = {
    "direct": CodecModeSpec(
        name="direct",
        bit_mode=BIT_MODE_DIRECT,
        M_const=M_CONST,
        C_const=C_CONST,
        default_gains=dict(DEFAULT_GAIN),
    ),
    "monokor": CodecModeSpec(
        name="monokor",
        bit_mode=BIT_MODE_MONOKOR,
        M_const=M_CONST_MONOKOR,
        C_const=C_CONST,
        default_gains=dict(DEFAULT_GAIN_MONOKOR),
    ),
}


@dataclass(frozen=True)
class CodebookTable:
    rate: RateSpec
    mode: str
    bit_mode: int
    M_const: int
    C_const: int
    tbl_f32: torch.Tensor    # [2^L, 2] float32
    tbl_f16: torch.Tensor    # [2^L, 2] float16
    tbl_h2x4: torch.Tensor   # [2^(L-2), 4] int32 (uint4 packed 16*c half2x4)
    tbl_e4m3: torch.Tensor   # [2^L, 2] uint8


class CircularEncodeResult(NamedTuple):
    packed: torch.Tensor     # [N_tiles, tile_bytes] uint8 (trle-v1)
    q: torch.Tensor          # same shape as input x, float32
    mse: torch.Tensor        # [N_tiles] float32 (per-weight weighted MSE)
    closed: torch.Tensor     # [N_tiles] int32 (1=halo pass, 2=pinned midpoint)


class WindowedEncodeResult(NamedTuple):
    packed: torch.Tensor       # [N_tiles, tile_bytes] uint8 (trle-v1)
    q: torch.Tensor            # same shape as input x, float32
    mse: torch.Tensor          # [N_tiles] float32 (per-weight weighted MSE)
    n_excursions: torch.Tensor # [N_tiles] int32
    n_accepted: torch.Tensor   # [N_tiles] int32


_EXT_MODULE = None
_TABLE_CACHE: Dict[Tuple[int, int, int, int, int], CodebookTable] = {}
_WORKSPACE_CACHE: Dict[int, torch.Tensor] = {}


def resolve_rate(rate: Union[str, int, RateSpec]) -> RateSpec:
    if isinstance(rate, RateSpec):
        return rate
    if isinstance(rate, int):
        if rate in K_STEP_TO_RATE:
            return K_STEP_TO_RATE[rate]
        raise ValueError(f"Unsupported integer k_step={rate}; expected one of 4..8")
    key = rate.lower().strip()
    if key in RATE_SPECS:
        return RATE_SPECS[key]
    raise ValueError(f"Unsupported rate={rate!r}; expected one of {tuple(RATE_SPECS)}")


def resolve_mode_params(
    mode: Union[str, int] = LOCKED_MODE,
    M_const: Optional[int] = None,
    C_const: Optional[int] = None,
    bit_mode: Optional[Union[int, str]] = None,
) -> Tuple[str, int, int, int]:
    bm_from_mode = normalize_bit_mode(mode)
    bm = bm_from_mode if bit_mode is None else normalize_bit_mode(bit_mode)
    mode_name = "direct" if bm == BIT_MODE_DIRECT else "monokor"
    spec = MODE_SPECS[mode_name]
    mc = (spec.M_const if M_const is None else int(M_const)) & 0xFFFFFFFF
    cc = (spec.C_const if C_const is None else int(C_const)) & 0xFFFFFFFF
    return mode_name, bm, mc, cc


def _ensure_cuda_toolchain_env() -> None:
    if "CUDA_HOME" not in os.environ:
        for cand in ("/usr/local/cuda", "/usr/local/cuda-13.2", "/usr/local/cuda-12.8"):
            if Path(cand, "bin", "nvcc").is_file():
                os.environ["CUDA_HOME"] = cand
                break
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        cuda_bin = str(Path(cuda_home) / "bin")
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        if cuda_bin not in path_parts and Path(cuda_bin, "nvcc").is_file():
            os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")


def _detect_arch_specs() -> Tuple[str, ...]:
    override = os.environ.get("NPK2_CUDA_ARCH", "").strip()
    if override:
        specs = [s.strip() for s in override.split(",") if s.strip()]
        return tuple(specs)
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability()
        if (maj, min_) == (12, 0):
            return ("sm_120a",)
        if (maj, min_) == (9, 0):
            return ("sm_90a",)
        if (maj, min_) == (10, 0):
            return ("sm_100a",)
        if (maj, min_) == (10, 3):
            return ("sm_103a",)
        return (f"sm_{maj}{min_}",)
    return ("sm_90a", "sm_120a")


def _arch_to_gencode_flags(arch_specs: Tuple[str, ...]) -> list[str]:
    flags: list[str] = []
    for arch in arch_specs:
        if arch.startswith("sm_"):
            compute = "compute_" + arch[len("sm_"):]
            flags.append(f"-gencode=arch={compute},code={arch}")
        else:
            raise ValueError(f"Unsupported arch spec {arch!r}; expected sm_<cc>[a]")
    return flags


def _cpp_std_flag() -> Optional[str]:
    # PyTorch >= 2.12 headers require C++20; older releases (e.g., 2.7/2.11) work
    # with their default C++17 toolchain flags.
    parts = torch.__version__.split("+")[0].split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return None
    if (major, minor) >= (2, 12):
        return "-std=c++20"
    return None


def load_extension(verbose: bool = False):
    """JIT-compile (or load cached) procedural-npk2 CUDA Viterbi extension."""
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE

    _ensure_cuda_toolchain_env()
    csrc_dir = Path(__file__).resolve().parent / "csrc"
    sources = [
        csrc_dir / "npk2_viterbi_binding.cpp",
        csrc_dir / "npk2_viterbi_half2.cu",
    ]
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"Missing extension source file: {src}")

    arch_specs = _detect_arch_specs()
    std_flag = _cpp_std_flag()
    hasher = hashlib.sha256()
    for src in sources:
        hasher.update(src.read_bytes())
    hasher.update(",".join(arch_specs).encode("utf-8"))
    hasher.update(f"{torch.__version__}|{torch.version.cuda}|{std_flag}".encode("utf-8"))
    tag = hasher.hexdigest()[:12]

    cache_root = Path(
        os.environ.get(
            "NPK2_EXT_BUILD_DIR",
            Path.home() / ".cache" / "trellismx_v2_npk2",
        )
    )
    arch_slug = "_".join(arch_specs)
    build_dir = cache_root / f"npk2_viterbi_{arch_slug}_{tag}"
    build_dir.mkdir(parents=True, exist_ok=True)

    prev_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = ""
    try:
        # Omit --use_fast_math so IEEE 754 scaling (16/gain, sqrtf, d_t normalization)
        # retains full accuracy without FTZ or approximate reciprocal distortion.
        extra_cuda_cflags = [
            "-O3",
            "--expt-relaxed-constexpr",
            *_arch_to_gencode_flags(arch_specs),
        ]
        extra_cflags = ["-O3"]
        if std_flag is not None:
            extra_cflags.append(std_flag)
            extra_cuda_cflags.append(std_flag)

        _EXT_MODULE = _load_cpp_extension(
            name="npk2_viterbi_half2_ext",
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

    return _EXT_MODULE


def clear_caches() -> None:
    """Release cached GPU codeword tables and backpointer workspaces."""
    _TABLE_CACHE.clear()
    _WORKSPACE_CACHE.clear()


def _get_bp_workspace(device: torch.device, required_bytes: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACE_CACHE.get(dev_idx)
    if ws is None or ws.numel() < required_bytes:
        ws = torch.empty((required_bytes,), dtype=torch.uint8, device=device)
        _WORKSPACE_CACHE[dev_idx] = ws
    return ws


def build_codebook_table(
    rate: Union[str, int, RateSpec],
    *,
    mode: Union[str, int] = LOCKED_MODE,
    M_const: Optional[int] = None,
    C_const: Optional[int] = None,
    bit_mode: Optional[Union[int, str]] = None,
    device: Optional[Union[str, torch.device]] = None,
    use_cache: bool = True,
) -> CodebookTable:
    """Build GPU codeword tables (FP32, FP16, half2x4, E4M3) for a given rate and mode."""
    spec = resolve_rate(rate)
    mode_name, bm, mc, cc = resolve_mode_params(mode, M_const, C_const, bit_mode)
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        raise ValueError(f"build_codebook_table requires a CUDA device, got {dev}")
    dev_idx = torch.cuda.current_device() if dev.index is None else dev.index

    cache_key = (spec.k_step, bm, mc, cc, dev_idx)
    if use_cache and cache_key in _TABLE_CACHE:
        return _TABLE_CACHE[cache_key]

    ext = load_extension()
    tbl_f32, tbl_f16, tbl_h2x4, tbl_e4m3 = ext.build_codebook_tables(
        spec.k_step, mc, cc, bm, dev_idx
    )
    table = CodebookTable(
        rate=spec,
        mode=mode_name,
        bit_mode=bm,
        M_const=mc,
        C_const=cc,
        tbl_f32=tbl_f32,
        tbl_f16=tbl_f16,
        tbl_h2x4=tbl_h2x4,
        tbl_e4m3=tbl_e4m3,
    )
    if use_cache:
        _TABLE_CACHE[cache_key] = table
    return table


def _prepare_x_d_gain(
    x: torch.Tensor,
    rate_spec: RateSpec,
    mode_name: str,
    gain: Optional[Union[float, torch.Tensor]],
    d_t: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Size, int, Optional[torch.Tensor], Optional[torch.Tensor], float]:
    if not x.is_cuda:
        raise ValueError("x must be on a CUDA device")
    orig_shape = x.shape
    if x.numel() % TILE_WEIGHTS != 0:
        raise ValueError(f"x.numel() ({x.numel()}) must be divisible by {TILE_WEIGHTS}")
    x_f32 = x.to(dtype=torch.float32).contiguous()
    n_tiles = x_f32.numel() // TILE_WEIGHTS

    d_tensor: Optional[torch.Tensor] = None
    if d_t is not None:
        d_tensor = d_t.to(device=x_f32.device, dtype=torch.float32).contiguous()
        if d_tensor.numel() not in (TILE_WEIGHTS, n_tiles * TILE_WEIGHTS):
            raise ValueError(
                f"d_t must have shape [128, 2]/[256] or [{n_tiles}, 128, 2]/[{n_tiles}, 256], "
                f"got {tuple(d_t.shape)}"
            )

    gains_tensor: Optional[torch.Tensor] = None
    if gain is None:
        gain_scalar = MODE_SPECS[mode_name].default_gains[rate_spec.rate_id]
    elif isinstance(gain, torch.Tensor):
        gains_tensor = gain.to(device=x_f32.device, dtype=torch.float32).contiguous().view(-1)
        if gains_tensor.numel() != n_tiles:
            raise ValueError(f"Per-tile gain length {gains_tensor.numel()} != N_tiles {n_tiles}")
        gain_scalar = 1.0
    else:
        gain_scalar = float(gain)

    return x_f32, orig_shape, n_tiles, d_tensor, gains_tensor, gain_scalar


def _resolve_grid_ctas(device: torch.device, n_tiles: int, max_ctas: int) -> int:
    if n_tiles <= 0:
        return 0
    if max_ctas > 0:
        return min(n_tiles, max_ctas)
    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    sm_count = torch.cuda.get_device_properties(dev_idx).multi_processor_count
    return min(n_tiles, max(1, sm_count * 4))


def viterbi_circular_curvetq_half2(
    x: torch.Tensor,
    rate: Union[str, int, RateSpec],
    *,
    gain: Optional[Union[float, torch.Tensor]] = None,
    d_t: Optional[torch.Tensor] = None,
    d_clamp: float = 0.0,
    mode: Union[str, int] = LOCKED_MODE,
    M_const: Optional[int] = None,
    C_const: Optional[int] = None,
    bit_mode: Optional[Union[int, str]] = None,
    table: Optional[CodebookTable] = None,
    w_halo: int = 48,
    max_ctas: int = 0,
) -> CircularEncodeResult:
    """Encode tiles with Halo-Wrap Interior-Cut exact circular CurveTQ half2 Viterbi (trle-v1)."""
    spec = resolve_rate(rate)
    if table is None:
        table = build_codebook_table(
            spec,
            mode=mode,
            M_const=M_const,
            C_const=C_const,
            bit_mode=bit_mode,
            device=x.device,
        )
    x_f32, orig_shape, n_tiles, d_tensor, gains_tensor, gain_scalar = _prepare_x_d_gain(
        x, spec, table.mode, gain, d_t
    )
    grid_ctas = _resolve_grid_ctas(x_f32.device, n_tiles, max_ctas)
    bp_ws = _get_bp_workspace(x_f32.device, grid_ctas * (TILE_STEPS + w_halo) * NUM_STATES) if n_tiles > 0 else None

    ext = load_extension()
    packed, q_out, mse_out, closed_out = ext.viterbi_circular_half2(
        x_f32,
        table.tbl_h2x4,
        table.tbl_f32,
        d_tensor,
        gains_tensor,
        gain_scalar,
        float(d_clamp),
        spec.k_step,
        int(w_halo),
        bp_ws,
        int(grid_ctas),
    )
    return CircularEncodeResult(
        packed=packed,
        q=q_out.view(orig_shape),
        mse=mse_out,
        closed=closed_out,
    )


def viterbi_circular_curvetq_fp32(
    x: torch.Tensor,
    rate: Union[str, int, RateSpec],
    *,
    gain: Optional[Union[float, torch.Tensor]] = None,
    d_t: Optional[torch.Tensor] = None,
    d_clamp: float = 0.0,
    mode: Union[str, int] = LOCKED_MODE,
    M_const: Optional[int] = None,
    C_const: Optional[int] = None,
    bit_mode: Optional[Union[int, str]] = None,
    table: Optional[CodebookTable] = None,
    w_halo: int = 48,
    max_ctas: int = 0,
) -> CircularEncodeResult:
    """Exact FP32 reference Halo-Wrap Interior-Cut circular CurveTQ Viterbi (trle-v1)."""
    spec = resolve_rate(rate)
    if table is None:
        table = build_codebook_table(
            spec,
            mode=mode,
            M_const=M_const,
            C_const=C_const,
            bit_mode=bit_mode,
            device=x.device,
        )
    x_f32, orig_shape, n_tiles, d_tensor, gains_tensor, gain_scalar = _prepare_x_d_gain(
        x, spec, table.mode, gain, d_t
    )
    grid_ctas = _resolve_grid_ctas(x_f32.device, n_tiles, max_ctas)
    bp_ws = _get_bp_workspace(x_f32.device, grid_ctas * (TILE_STEPS + w_halo) * NUM_STATES) if n_tiles > 0 else None

    ext = load_extension()
    packed, q_out, mse_out, closed_out = ext.viterbi_circular_fp32(
        x_f32,
        table.tbl_f32,
        d_tensor,
        gains_tensor,
        gain_scalar,
        float(d_clamp),
        spec.k_step,
        int(w_halo),
        bp_ws,
        int(grid_ctas),
    )
    return CircularEncodeResult(
        packed=packed,
        q=q_out.view(orig_shape),
        mse=mse_out,
        closed=closed_out,
    )


def viterbi_exact_all_starts_mse(
    x_tile: torch.Tensor,
    rate: Union[str, int, RateSpec],
    *,
    gain: Optional[float] = None,
    d_t: Optional[torch.Tensor] = None,
    mode: Union[str, int] = LOCKED_MODE,
    M_const: Optional[int] = None,
    C_const: Optional[int] = None,
    bit_mode: Optional[Union[int, str]] = None,
    table: Optional[CodebookTable] = None,
) -> torch.Tensor:
    """Compute exact circular DP MSE across all 4,096 start states for one tile."""
    spec = resolve_rate(rate)
    if table is None:
        table = build_codebook_table(
            spec,
            mode=mode,
            M_const=M_const,
            C_const=C_const,
            bit_mode=bit_mode,
            device=x_tile.device,
        )
    x_f32 = x_tile.to(dtype=torch.float32).contiguous()
    if x_f32.numel() != TILE_WEIGHTS:
        raise ValueError(f"Expected single tile with 256 weights, got {x_f32.numel()}")
    d_tensor = d_t.to(device=x_f32.device, dtype=torch.float32).contiguous() if d_t is not None else None
    g = MODE_SPECS[table.mode].default_gains[spec.rate_id] if gain is None else float(gain)
    ext = load_extension()
    return ext.viterbi_exact_all_starts_mse(x_f32, table.tbl_f32, d_tensor, g, spec.k_step)


def viterbi_windowed_qad_half2(
    x: torch.Tensor,
    packed_in: torch.Tensor,
    rate: Union[str, int, RateSpec],
    *,
    t_start: Union[int, torch.Tensor] = 0,
    t_end: Optional[Union[int, torch.Tensor]] = None,
    win_len: Optional[Union[int, torch.Tensor]] = None,
    tau: float = 0.05,
    gain: Optional[Union[float, torch.Tensor]] = None,
    d_t: Optional[torch.Tensor] = None,
    d_clamp: float = 0.0,
    mode: Union[str, int] = LOCKED_MODE,
    M_const: Optional[int] = None,
    C_const: Optional[int] = None,
    bit_mode: Optional[Union[int, str]] = None,
    table: Optional[CodebookTable] = None,
    max_ctas: int = 0,
) -> WindowedEncodeResult:
    """Fixed-endpoint windowed QAD re-Viterbi with excursion-split FP32 tau hysteresis.

    Specify the circular dirty span in forward weight-pair coordinates either via
    inclusive (t_start, t_end) where wraparound t_end < t_start spans
    [t_start..127, 0..t_end], or via (t_start, win_len) with win_len in [0, 128]
    (win_len=0 skips the tile unchanged).
    """
    if t_end is not None and win_len is not None:
        raise ValueError("Specify either t_end (inclusive) or win_len, not both")
    if t_end is None and win_len is None:
        raise ValueError("Must specify either t_end (inclusive) or win_len")

    spec = resolve_rate(rate)
    if table is None:
        table = build_codebook_table(
            spec,
            mode=mode,
            M_const=M_const,
            C_const=C_const,
            bit_mode=bit_mode,
            device=x.device,
        )
    x_f32, orig_shape, n_tiles, d_tensor, gains_tensor, gain_scalar = _prepare_x_d_gain(
        x, spec, table.mode, gain, d_t
    )
    packed_u8 = packed_in.to(device=x_f32.device, dtype=torch.uint8).contiguous()

    t_starts_tensor: Optional[torch.Tensor] = None
    win_lens_tensor: Optional[torch.Tensor] = None
    t_start_scalar = 0
    win_len_scalar = 0

    if isinstance(t_start, torch.Tensor) or isinstance(t_end, torch.Tensor) or isinstance(win_len, torch.Tensor):
        if isinstance(t_start, torch.Tensor):
            t_starts_tensor = t_start.to(device=x_f32.device, dtype=torch.int32).contiguous().view(-1)
        else:
            t_starts_tensor = torch.full((n_tiles,), int(t_start) % TILE_STEPS, dtype=torch.int32, device=x_f32.device)
        if win_len is not None:
            if isinstance(win_len, torch.Tensor):
                win_lens_tensor = win_len.to(device=x_f32.device, dtype=torch.int32).contiguous().view(-1)
            else:
                win_lens_tensor = torch.full((n_tiles,), int(win_len), dtype=torch.int32, device=x_f32.device)
        else:
            if isinstance(t_end, torch.Tensor):
                t_ends_t = t_end.to(device=x_f32.device, dtype=torch.int32).contiguous().view(-1)
            else:
                t_ends_t = torch.full((n_tiles,), int(t_end), dtype=torch.int32, device=x_f32.device)
            wl = ((t_ends_t - t_starts_tensor) % TILE_STEPS) + 1
            win_lens_tensor = torch.where(t_ends_t < 0, torch.zeros_like(wl), wl)
        max_win_len = int(win_lens_tensor.max().item()) if n_tiles > 0 else 0
    else:
        t_start_scalar = int(t_start) % TILE_STEPS
        if win_len is not None:
            win_len_scalar = int(win_len)
        else:
            assert t_end is not None
            if int(t_end) < 0:
                win_len_scalar = 0
            else:
                win_len_scalar = ((int(t_end) - t_start_scalar) % TILE_STEPS) + 1
        max_win_len = win_len_scalar

    max_win_len = max(0, min(TILE_STEPS, max_win_len))
    grid_ctas = _resolve_grid_ctas(x_f32.device, n_tiles, max_ctas)
    bp_ws = (
        _get_bp_workspace(x_f32.device, grid_ctas * max(1, max_win_len) * NUM_STATES)
        if n_tiles > 0
        else None
    )

    ext = load_extension()
    packed_out, q_out, mse_out, stats_out = ext.viterbi_windowed_qad_half2(
        x_f32,
        packed_u8,
        table.tbl_h2x4,
        table.tbl_f32,
        d_tensor,
        gains_tensor,
        gain_scalar,
        float(d_clamp),
        t_starts_tensor,
        win_lens_tensor,
        int(t_start_scalar),
        int(win_len_scalar),
        int(max_win_len),
        float(tau),
        spec.k_step,
        bp_ws,
        int(grid_ctas),
    )
    return WindowedEncodeResult(
        packed=packed_out,
        q=q_out.view(orig_shape),
        mse=mse_out,
        n_excursions=stats_out[:, 0],
        n_accepted=stats_out[:, 1],
    )


def decode_packed_tiles(
    packed: torch.Tensor,
    rate: Union[str, int, RateSpec],
    *,
    gain: Optional[Union[float, torch.Tensor]] = None,
    mode: Union[str, int] = LOCKED_MODE,
    M_const: Optional[int] = None,
    C_const: Optional[int] = None,
    bit_mode: Optional[Union[int, str]] = None,
    table: Optional[CodebookTable] = None,
    return_e4m3: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Decode trle-v1 circular bit-ring packed tiles on GPU to exact FP32 weights."""
    spec = resolve_rate(rate)
    if table is None:
        table = build_codebook_table(
            spec,
            mode=mode,
            M_const=M_const,
            C_const=C_const,
            bit_mode=bit_mode,
            device=packed.device,
        )
    packed_u8 = packed.to(dtype=torch.uint8).contiguous()
    gains_tensor: Optional[torch.Tensor] = None
    if gain is None:
        gain_scalar = MODE_SPECS[table.mode].default_gains[spec.rate_id]
    elif isinstance(gain, torch.Tensor):
        gains_tensor = gain.to(device=packed_u8.device, dtype=torch.float32).contiguous().view(-1)
        gain_scalar = 1.0
    else:
        gain_scalar = float(gain)

    ext = load_extension()
    q_out, e4m3_out = ext.decode_packed(
        packed_u8,
        table.tbl_f32,
        table.tbl_e4m3 if return_e4m3 else None,
        gains_tensor,
        gain_scalar,
        spec.k_step,
    )
    if return_e4m3:
        return q_out, e4m3_out
    return q_out


def _e4m3fn_to_f32_py(byte_val: int) -> float:
    s = (byte_val >> 7) & 1
    e = (byte_val >> 3) & 0xF
    m = byte_val & 7
    v = math.ldexp(float(m), -9) if e == 0 else math.ldexp(1.0 + m * 0.125, e - 7)
    return -v if s else v


def _map_byte_to_e4m3_py(u: int, bit_mode: int) -> int:
    if bit_mode == BIT_MODE_DIRECT:
        hb = PAL_HB16[(u >> 2) & 0xF]
        return hb | (u & 0x83)
    sgn = 0x80 if u < 128 else 0x00
    mag7 = (127 - u) if u < 128 else (u - 128)
    hb = PAL_HB16[(mag7 >> 3) & 0xF]
    m2 = (mag7 >> 1) & 0x3
    return sgn | hb | m2


def decode_packed_reference_cpu(
    packed: torch.Tensor,
    rate: Union[str, int, RateSpec],
    *,
    gain: Optional[Union[float, torch.Tensor]] = None,
    mode: Union[str, int] = LOCKED_MODE,
    M_const: Optional[int] = None,
    C_const: Optional[int] = None,
    bit_mode: Optional[Union[int, str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-Python canonical trle-v1 circular bit-ring reference decoder.

    Implements the literal trle-v1 ring extraction law:
      w[tp] = L_r little-endian bits starting at (tp * k_step) mod N_bits
    returning (q_f32 [N_tiles, 128, 2], e4m3_u8 [N_tiles, 128, 2]) on CPU.
    """
    spec = resolve_rate(rate)
    mode_name, bm, mc, cc = resolve_mode_params(mode, M_const, C_const, bit_mode)
    packed_cpu = packed.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    n_tiles = packed_cpu.shape[0]
    k_step = spec.k_step
    L_r = spec.window_bits
    n_bits = TILE_STEPS * k_step

    if gain is None:
        gains_list = [MODE_SPECS[mode_name].default_gains[spec.rate_id]] * n_tiles
    elif isinstance(gain, torch.Tensor):
        gains_list = [float(v) for v in gain.detach().cpu().view(-1).tolist()]
    else:
        gains_list = [float(gain)] * n_tiles

    e4m3_lut = [_e4m3fn_to_f32_py(b) for b in range(256)]
    q_out = torch.empty((n_tiles, TILE_STEPS, 2), dtype=torch.float32)
    e4_out = torch.empty((n_tiles, TILE_STEPS, 2), dtype=torch.uint8)

    for tile in range(n_tiles):
        raw = packed_cpu[tile].tolist()
        bits = [(raw[pos >> 3] >> (pos & 7)) & 1 for pos in range(n_bits)]
        g = gains_list[tile]
        for tp in range(TILE_STEPS):
            start = tp * k_step
            w = 0
            for b in range(L_r):
                w |= bits[(start + b) % n_bits] << b
            h = (w * mc + cc) & 0xFFFFFFFF
            u0 = (h >> 16) & 0xFF
            u1 = (h >> 24) & 0xFF
            e0 = _map_byte_to_e4m3_py(u0, bm)
            e1 = _map_byte_to_e4m3_py(u1, bm)
            e4_out[tile, tp, 0] = e0
            e4_out[tile, tp, 1] = e1
            q_out[tile, tp, 0] = g * e4m3_lut[e0]
            q_out[tile, tp, 1] = g * e4m3_lut[e1]

    return q_out, e4_out


__all__ = [
    "CODEC_VARIANT",
    "LAYOUT_VERSION",
    "LOCKED_MODE",
    "LOCKED_BIT_MODE",
    "TILE_WEIGHTS",
    "TILE_STEPS",
    "STATE_BITS",
    "NUM_STATES",
    "BIT_MODE_DIRECT",
    "BIT_MODE_MONOKOR",
    "M_CONST",
    "C_CONST",
    "DEFAULT_C_CONST",
    "DEFAULT_GAIN",
    "DEFAULT_GAIN_MONOKOR",
    "PAL_HB16",
    "RateSpec",
    "RATE_SPECS",
    "K_STEP_TO_RATE",
    "CodecModeSpec",
    "MODE_SPECS",
    "CodebookTable",
    "CircularEncodeResult",
    "WindowedEncodeResult",
    "resolve_rate",
    "resolve_mode_params",
    "load_extension",
    "clear_caches",
    "build_codebook_table",
    "viterbi_circular_curvetq_half2",
    "viterbi_circular_curvetq_fp32",
    "viterbi_exact_all_starts_mse",
    "viterbi_windowed_qad_half2",
    "decode_packed_tiles",
    "decode_packed_reference_cpu",
]
