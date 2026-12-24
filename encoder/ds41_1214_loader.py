"""Layer-by-layer safetensors loader and exact MXFP4/MXFP8 dequantizer for DeepSeek-V4.1-Flash-1214.

Auto-detects checkpoint tensor naming conventions from `model.safetensors.index.json` (or a single
`.safetensors` file) and supports both the native DeepSeek-V4.1-Flash-1214 schema
(`layers.{L}.ffn.experts.{E}.w{1,2,3}.{weight,scale}`, `layers.{L}.attn.{wq_a,wq_b,wkv,wo_a,wo_b}`,
`layers.{L}.attn.compressor.*`, `layers.{L}.attn.indexer.*`, `layers.{L}.hc_{attn,ffn}_*`,
`layers.{L}.engram.*`, `layers.{L}.ffn.shared_experts.w{1,2,3}`) and Hugging Face naming variants
(`model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.{weight,weight_scale_inv}`).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch
from safetensors.torch import safe_open

# Exact OCP MX FP4 E2M1 codebook: low 4-bit nibble index -> signed floating-point value.
# Bit 3 is sign, bits 2..1 are exponent (bias 1), bit 0 is mantissa.
FP4_E2M1_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# Canonical projection names mapped to native DS41-1214 and HF variant names.
CANONICAL_EXPERT_PROJS: tuple[str, str, str] = ("gate", "up", "down")
_EXPERT_PROJ_CANDIDATES: dict[str, tuple[str, ...]] = {
    "gate": ("w1", "gate_proj"),
    "up": ("w3", "up_proj"),
    "down": ("w2", "down_proj"),
}

_DENSE_ATTN_CANDIDATES: dict[str, tuple[str, ...]] = {
    "attn.wq_a": ("wq_a", "q_a_proj"),
    "attn.wq_b": ("wq_b", "q_b_proj"),
    "attn.wkv": ("wkv", "kv_a_proj_with_mqa"),
    "attn.wo_a": ("wo_a", "o_a_proj"),
    "attn.wo_b": ("wo_b", "o_b_proj", "o_proj"),
    "attn.indexer.wq_b": ("indexer.wq_b",),
}

_SHARED_EXPERT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "ffn.shared_experts.w1": ("w1", "gate_proj"),
    "ffn.shared_experts.w3": ("w3", "up_proj"),
    "ffn.shared_experts.w2": ("w2", "down_proj"),
}

_DS41_DEFAULT_COMPRESS_RATIOS_40: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20


def decode_ue8m0_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    """Decode OCP MX UE8M0 scale tensor bit-exactly to FP32.

    For raw unsigned 8-bit exponent `u`:
      - `u == 0`: `2^-127` (IEEE-754 binary32 subnormal `0x00400000`)
      - `1 <= u <= 254`: `2^(u - 127)` (IEEE-754 binary32 normal `u << 23`)
      - `u == 255`: `NaN` (`0x7FC00000`)
    Already-floating tensors (FP32, BF16, FP16) are cast directly to FP32.
    """
    if hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu:
        u8 = scale.view(torch.uint8)
    elif scale.dtype in (torch.uint8, torch.int8):
        u8 = scale.view(torch.uint8)
    elif scale.is_floating_point():
        return scale.to(torch.float32)
    else:
        raise TypeError(f"Unsupported UE8M0 scale dtype: {scale.dtype}")

    u32 = u8.to(torch.int32)
    bits = torch.where(
        u32 == 0,
        torch.full_like(u32, 0x00400000),
        torch.where(
            u32 == 255,
            torch.full_like(u32, 0x7FC00000),
            u32 << 23,
        ),
    )
    return bits.view(torch.float32)


def encode_fp32_to_ue8m0_u8(scale_f32: torch.Tensor) -> torch.Tensor:
    """Encode positive FP32 power-of-two ceiling scale to raw UE8M0 uint8 (`u = ceil(log2(s)) + 127`)."""
    s = scale_f32.to(torch.float32)
    min_pos = float(2.0**-127)
    max_pos = float(2.0**127)
    clamped = s.clamp(min=min_pos, max=max_pos)
    exp = torch.ceil(torch.log2(clamped)).clamp(-127.0, 127.0)
    u8 = (exp.to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
    return torch.where(s <= 0.0, torch.full_like(u8, 127), u8)


def dequantize_mxfp4(
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_size: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed MXFP4 (`e2m1` packed 2 per byte + `ue8m0` block-32 scale) to dense matrix.

    Args:
        weight_packed: Tensor of shape `[N, K // 2]` with dtype `int8`, `uint8`, or `float4_e2m1fn_x2`.
            Low nibble (`& 0x0F`) stores even column `2*j`; high nibble (`>> 4`) stores odd column `2*j + 1`.
        scale: Tensor of shape `[N, K // block_size]` with dtype `float8_e8m0fnu`, `uint8`, `int8`, or float.
        block_size: Elements per MXFP4 scale block along the inner dimension (default 32).
        out_dtype: Output tensor dtype (default `torch.float32`).

    Returns:
        Dense tensor of shape `[N, K]` and dtype `out_dtype`.
    """
    if weight_packed.ndim != 2:
        raise ValueError(f"Expected 2D packed MXFP4 weight, got shape {tuple(weight_packed.shape)}")
    if scale.ndim != 2:
        raise ValueError(f"Expected 2D MXFP4 scale, got shape {tuple(scale.shape)}")

    n, half_k = weight_packed.shape
    k = half_k * 2
    if k % block_size != 0:
        raise ValueError(f"Unpacked K={k} is not divisible by block_size={block_size}")
    expected_scale_shape = (n, k // block_size)
    if tuple(scale.shape) != expected_scale_shape:
        raise ValueError(f"Scale shape {tuple(scale.shape)} != expected {expected_scale_shape}")

    w_u8 = weight_packed.contiguous().view(torch.uint8)
    lut = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32, device=w_u8.device)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(n, k // block_size, block_size)
    s_f32 = decode_ue8m0_to_fp32(scale.to(device=w_u8.device)).unsqueeze(-1)
    deq = (vals * s_f32).reshape(n, k)
    return deq.to(out_dtype) if out_dtype != torch.float32 else deq


def quantize_mxfp4_reference(
    weight_f32: torch.Tensor,
    *,
    block_size: int = 32,
    pack_dtype: torch.dtype = torch.int8,
    scale_as_e8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference OCP MXFP4 (`e2m1` + `ue8m0` block-32) quantizer for tests and synthetic fixtures.

    Returns `(packed_weight [N, K//2], scale [N, K//block_size], dequant_f32 [N, K])`.
    """
    if weight_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(weight_f32.shape)}")
    n, k = weight_f32.shape
    if k % block_size != 0 or block_size % 2 != 0:
        raise ValueError(f"K={k} must be divisible by even block_size={block_size}")

    w = weight_f32.to(torch.float32)
    blocks = w.reshape(n, k // block_size, block_size)
    amax = blocks.abs().amax(dim=-1)
    scale_u8 = encode_fp32_to_ue8m0_u8(amax / 6.0)
    scale_f32 = decode_ue8m0_to_fp32(scale_u8).unsqueeze(-1)
    normed = (blocks / scale_f32).clamp(-6.0, 6.0)

    pos_levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=w.device)
    abs_n = normed.abs()
    dist = (abs_n.unsqueeze(-1) - pos_levels).abs()
    mag_idx = dist.argmin(dim=-1).to(torch.uint8)
    sign_bit = ((normed < 0.0) & (mag_idx > 0)).to(torch.uint8) << 3
    nibbles = (sign_bit | mag_idx).reshape(n, k // 2, 2)
    packed_u8 = (nibbles[:, :, 0] | (nibbles[:, :, 1] << 4)).contiguous()
    packed = packed_u8.view(pack_dtype) if pack_dtype != torch.uint8 else packed_u8

    if scale_as_e8m0 and hasattr(torch, "float8_e8m0fnu"):
        scale_out = scale_u8.view(torch.float8_e8m0fnu)
    else:
        scale_out = scale_u8

    deq = dequantize_mxfp4(packed, scale_out, block_size=block_size, out_dtype=torch.float32)
    return packed, scale_out, deq


def dequantize_mxfp8(
    weight_fp8: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_shape: tuple[int, int] | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize MXFP8 (`e4m3fn` + `ue8m0` `[BN, BK]` block scale) to dense matrix.

    Supports `[32, 32]`, `[1, 32]`, `[128, 128]`, `[1, 128]`, or arbitrary exact divisors of `[N, K]`.
    """
    if weight_fp8.ndim != 2:
        raise ValueError(f"Expected 2D MXFP8 weight, got shape {tuple(weight_fp8.shape)}")
    if scale.ndim != 2:
        raise ValueError(f"Expected 2D MXFP8 scale, got shape {tuple(scale.shape)}")

    n, k = weight_fp8.shape
    sn, sk = scale.shape
    if n % sn != 0 or k % sk != 0:
        raise ValueError(f"Scale shape {tuple(scale.shape)} does not evenly divide weight shape {tuple(weight_fp8.shape)}")
    inferred = (n // sn, k // sk)
    if block_shape is not None and inferred != block_shape:
        raise ValueError(f"Inferred block_shape {inferred} != requested {block_shape}")
    bn, bk = inferred

    if weight_fp8.dtype == torch.uint8:
        w_f32 = weight_fp8.view(torch.float8_e4m3fn).to(torch.float32)
    else:
        w_f32 = weight_fp8.to(torch.float32)

    s_f32 = decode_ue8m0_to_fp32(scale.to(device=w_f32.device))
    deq = (
        w_f32.reshape(sn, bn, sk, bk) * s_f32[:, None, :, None]
    ).reshape(n, k)
    return deq.to(out_dtype) if out_dtype != torch.float32 else deq


def quantize_mxfp8_reference(
    weight_f32: torch.Tensor,
    *,
    block_shape: tuple[int, int] = (32, 32),
    scale_as_e8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference OCP MXFP8 (`e4m3fn` + `ue8m0` `[BN, BK]`) quantizer for tests and dense init."""
    if weight_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(weight_f32.shape)}")
    n, k = weight_f32.shape
    bn, bk = block_shape
    if n % bn != 0 or k % bk != 0:
        raise ValueError(f"Weight shape {(n, k)} not divisible by block_shape {block_shape}")

    sn, sk = n // bn, k // bk
    w = weight_f32.to(torch.float32).reshape(sn, bn, sk, bk)
    amax = w.abs().amax(dim=(1, 3))
    scale_u8 = encode_fp32_to_ue8m0_u8(amax / 448.0)
    scale_f32 = decode_ue8m0_to_fp32(scale_u8)
    q_blocks = (w / scale_f32[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q = q_blocks.reshape(n, k).contiguous()
    scale_out = scale_u8.view(torch.float8_e8m0fnu) if (scale_as_e8m0 and hasattr(torch, "float8_e8m0fnu")) else scale_u8
    deq = (q_blocks.to(torch.float32) * scale_f32[:, None, :, None]).reshape(n, k)
    return q, scale_out, deq


@dataclass(frozen=True)
class DS41TensorSchema:
    """Auto-detected tensor key schema and architectural dimensions for a DS41 checkpoint."""

    layer_prefix: str  # "layers" or "model.layers"
    attn_attr: str  # "attn" or "self_attn"
    ffn_attr: str  # "ffn" or "mlp"
    scale_suffix: str  # "scale" or "weight_scale_inv"
    expert_proj_names: dict[str, str]  # canonical {"gate","up","down"} -> checkpoint name
    shared_proj_names: dict[str, str]  # canonical {"gate","up","down"} -> checkpoint name
    dense_attn_map: dict[str, str]  # canonical e.g. "attn.wq_b" -> relative key under layer prefix
    embed_key: str
    norm_key: str
    head_key: str
    num_layers: int
    num_experts: int
    hidden_size: int
    moe_intermediate_size: int
    top_k: int
    vocab_size: int
    swiglu_limit: float = 10.0
    route_scale: float = 1.5
    scoring_func: str = "sqrtsoftplus"
    norm_eps: float = 1e-20
    engram_layers: tuple[int, ...] = ()
    kv_source_layers: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layers: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    quantization_config: dict = field(default_factory=dict)
    # Full DS41-1214 architectural parameters (mHC, MLA, Compressor, Indexer, Engram).
    has_full_ds41_arch: bool = False
    n_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: tuple[int, ...] = ()
    compress_rope_theta: float = 160000.0
    rope_theta: float = 10000.0
    original_seq_len: int = 65536
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_num_embeddings: tuple[int, ...] = ()
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 99092

    def compress_ratio_for_layer(self, layer_id: int) -> int:
        if 0 <= layer_id < len(self.compress_ratios):
            return int(self.compress_ratios[layer_id])
        return 0

    def expert_weight_key(self, layer_id: int, expert_id: int, proj: str) -> str:
        pname = self.expert_proj_names[proj]
        return f"{self.layer_prefix}.{layer_id}.{self.ffn_attr}.experts.{expert_id}.{pname}.weight"

    def expert_scale_key(self, layer_id: int, expert_id: int, proj: str) -> str:
        pname = self.expert_proj_names[proj]
        return f"{self.layer_prefix}.{layer_id}.{self.ffn_attr}.experts.{expert_id}.{pname}.{self.scale_suffix}"

    def shared_weight_key(self, layer_id: int, proj: str) -> str:
        pname = self.shared_proj_names[proj]
        return f"{self.layer_prefix}.{layer_id}.{self.ffn_attr}.shared_experts.{pname}.weight"

    def shared_scale_key(self, layer_id: int, proj: str) -> str:
        pname = self.shared_proj_names[proj]
        return f"{self.layer_prefix}.{layer_id}.{self.ffn_attr}.shared_experts.{pname}.{self.scale_suffix}"

    def router_weight_key(self, layer_id: int) -> str:
        return f"{self.layer_prefix}.{layer_id}.{self.ffn_attr}.gate.weight"

    def router_bias_candidates(self, layer_id: int) -> tuple[str, ...]:
        base = f"{self.layer_prefix}.{layer_id}.{self.ffn_attr}.gate"
        return (f"{base}.bias", f"{base}.e_score_correction_bias")


@dataclass
class DenseMatrixRecord:
    """Loaded dense projection with raw quantized buffers (if present) and FP32 dequantized weight."""

    canonical_name: str
    weight_key: str
    scale_key: str | None
    weight_f32: torch.Tensor
    raw_weight: torch.Tensor
    raw_scale: torch.Tensor | None
    block_shape: tuple[int, int] | None


def _load_weight_map(ckpt_dir: Path) -> dict[str, str]:
    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text())
        if "weight_map" not in data:
            raise ValueError(f"Missing 'weight_map' in {index_path}")
        return dict(data["weight_map"])
    single = ckpt_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as sf:
            return {k: single.name for k in sf.keys()}
    shards = sorted(ckpt_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors index or shard files found in {ckpt_dir}")
    wm: dict[str, str] = {}
    for sh in shards:
        with safe_open(str(sh), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                wm[k] = sh.name
    return wm


def _read_model_config(ckpt_dir: Path) -> dict:
    for rel in ("config.json", "inference/config.json"):
        p = ckpt_dir / rel
        if p.exists():
            return json.loads(p.read_text())
    return {}


def detect_ds41_schema(ckpt_dir: str | Path, weight_map: Mapping[str, str] | None = None) -> DS41TensorSchema:
    """Auto-detect exact DS41 tensor key conventions and geometry from checkpoint index and config."""
    ckpt_path = Path(ckpt_dir)
    wm = dict(weight_map) if weight_map is not None else _load_weight_map(ckpt_path)
    keys = set(wm.keys())
    cfg = _read_model_config(ckpt_path)
    tcfg = cfg.get("text_config", cfg)

    exp_pat = re.compile(
        r"^(model\.)?layers\.(\d+)\.(ffn|mlp)\.experts\.(\d+)\.([a-zA-Z0-9_]+)\.(weight|scale|weight_scale_inv)$"
    )
    layer_prefix = None
    ffn_attr = None
    scale_suffix = None
    max_layer = -1
    max_expert = -1
    found_expert_projs: set[str] = set()

    for k in keys:
        m = exp_pat.match(k)
        if not m:
            continue
        pref, lid_s, ffn_s, eid_s, proj_s, kind_s = m.groups()
        layer_prefix = "model.layers" if pref else "layers"
        ffn_attr = ffn_s
        max_layer = max(max_layer, int(lid_s))
        max_expert = max(max_expert, int(eid_s))
        found_expert_projs.add(proj_s)
        if kind_s in ("scale", "weight_scale_inv"):
            scale_suffix = kind_s

    if layer_prefix is None or ffn_attr is None:
        raise ValueError(f"Could not detect routed MoE expert tensors in {ckpt_path}")

    if scale_suffix is None:
        scale_suffix = "weight_scale_inv" if any(k.endswith(".weight_scale_inv") for k in keys) else "scale"

    attn_attr = "self_attn" if any(f"{layer_prefix}.0.self_attn." in k for k in keys) else "attn"

    expert_proj_names: dict[str, str] = {}
    for canon, cands in _EXPERT_PROJ_CANDIDATES.items():
        matched = next((c for c in cands if c in found_expert_projs), None)
        if matched is None:
            raise ValueError(f"Missing routed expert projection for {canon!r}; found {sorted(found_expert_projs)}")
        expert_proj_names[canon] = matched

    shared_proj_names: dict[str, str] = {}
    for canon, cands in _EXPERT_PROJ_CANDIDATES.items():
        for c in cands:
            probe = f"{layer_prefix}.0.{ffn_attr}.shared_experts.{c}.weight"
            if probe in keys:
                shared_proj_names[canon] = c
                break
        if canon not in shared_proj_names:
            shared_proj_names[canon] = expert_proj_names[canon]

    dense_attn_map: dict[str, str] = {}
    for canon, cands in _DENSE_ATTN_CANDIDATES.items():
        for c in cands:
            if any(
                f"{layer_prefix}.{lid}.{attn_attr}.{c}.weight" in keys
                for lid in range(max_layer + 1)
            ):
                dense_attn_map[canon] = f"{attn_attr}.{c}"
                break

    def _pick_top_key(candidates: Sequence[str], default: str) -> str:
        for c in candidates:
            if c in keys:
                return c
        return default

    embed_key = _pick_top_key(("embed.weight", "model.embed_tokens.weight", "model.embed.weight"), "embed.weight")
    norm_key = _pick_top_key(("norm.weight", "model.norm.weight"), "norm.weight")
    head_key = _pick_top_key(("head.weight", "lm_head.weight", "model.head.weight"), "head.weight")

    hidden_size = int(tcfg.get("hidden_size", tcfg.get("dim", 0)))
    moe_inter = int(tcfg.get("moe_intermediate_size", tcfg.get("moe_inter_dim", 0)))
    if hidden_size == 0 or moe_inter == 0:
        w1_key = f"{layer_prefix}.0.{ffn_attr}.experts.0.{expert_proj_names['gate']}.weight"
        w1_shard = ckpt_path / wm[w1_key]
        with safe_open(str(w1_shard), framework="pt", device="cpu") as sf:
            sl = sf.get_slice(w1_key)
            r0, c0 = sl.get_shape()
            dt = str(sl.get_dtype())
        is_packed_fp4 = dt in ("I8", "U8")
        moe_inter = moe_inter or int(r0)
        hidden_size = hidden_size or int(c0 * 2 if is_packed_fp4 else c0)

    num_layers = int(tcfg.get("num_hidden_layers", tcfg.get("n_layers", max_layer + 1)))
    num_experts = int(tcfg.get("n_routed_experts", max_expert + 1))
    top_k = int(tcfg.get("num_experts_per_tok", tcfg.get("n_activated_experts", 6)))
    vocab_size = int(tcfg.get("vocab_size", 129280))
    swiglu_limit = float(tcfg.get("swiglu_limit", 10.0))
    route_scale = float(tcfg.get("routed_scaling_factor", tcfg.get("route_scale", 1.5)))
    scoring_func = str(tcfg.get("scoring_func", tcfg.get("score_func", "sqrtsoftplus")))
    norm_eps = float(tcfg.get("rms_norm_eps", tcfg.get("norm_eps", 1e-20)))

    # Detect whether full DS41-1214 mHC + MLA + wo_a tensors exist in the checkpoint.
    has_full_ds41_arch = (
        f"{layer_prefix}.0.hc_attn_fn" in keys
        and f"{layer_prefix}.0.hc_ffn_fn" in keys
        and "attn.wq_a" in dense_attn_map
        and "attn.wq_b" in dense_attn_map
        and "attn.wkv" in dense_attn_map
        and "attn.wo_a" in dense_attn_map
        and "attn.wo_b" in dense_attn_map
    )

    # Detect engram layers present in checkpoint (must match config when both exist).
    detected_engram_layers = tuple(
        lid for lid in range(num_layers) if f"{layer_prefix}.{lid}.engram.wkv.weight" in keys
    )
    if "engram_layer_ids" in tcfg:
        cfg_engram = tuple(int(x) for x in tcfg["engram_layer_ids"])
        engram_layers = tuple(lid for lid in cfg_engram if lid in detected_engram_layers) if detected_engram_layers else ()
    else:
        engram_layers = detected_engram_layers

    detected_kv_src = tuple(
        lid for lid in range(num_layers) if f"{layer_prefix}.{lid}.{attn_attr}.compressor.wkv.weight" in keys
    )
    detected_idx_src = tuple(
        lid for lid in range(num_layers) if f"{layer_prefix}.{lid}.{attn_attr}.indexer.wq_b.weight" in keys
    )
    kv_source_layers = tuple(
        int(x) for x in tcfg.get("kv_source_layer_ids", tcfg.get("kv_source_layers", detected_kv_src or (2, 8, 14, 20)))
    )
    index_source_layers = tuple(
        int(x)
        for x in tcfg.get(
            "index_source_layer_ids",
            tcfg.get("index_source_layers", detected_idx_src or (2, 8, 14, 20, 24, 28, 32, 36)),
        )
    )

    raw_ratios = tcfg.get("compress_ratios")
    if raw_ratios is not None:
        compress_ratios = tuple(int(x) for x in raw_ratios[:num_layers])
        if len(compress_ratios) < num_layers:
            compress_ratios = compress_ratios + (0,) * (num_layers - len(compress_ratios))
    elif num_layers == 40 and has_full_ds41_arch:
        compress_ratios = _DS41_DEFAULT_COMPRESS_RATIOS_40
    else:
        compress_ratios = (0,) * num_layers

    n_heads = int(tcfg.get("num_attention_heads", tcfg.get("n_heads", 64)))
    head_dim = int(tcfg.get("head_dim", 512))
    qk_rope_head_dim = int(tcfg.get("rope_head_dim", tcfg.get("qk_rope_head_dim", 64)))
    q_lora_rank = int(tcfg.get("q_lora_rank", 1280))
    o_groups = int(tcfg.get("o_groups", 8))
    o_lora_rank = int(tcfg.get("o_lora_rank", 1024))
    window_size = int(tcfg.get("window_size", 128))
    compress_rope_theta = float(tcfg.get("compress_rope_theta", 160000.0))
    rope_theta = float(tcfg.get("rope_theta", 10000.0))
    original_seq_len = int(tcfg.get("original_seq_len", 65536 if num_layers == 40 else 0))
    rope_factor = float(tcfg.get("rope_factor", 16.0))
    beta_fast = int(tcfg.get("beta_fast", 32))
    beta_slow = int(tcfg.get("beta_slow", 1))
    index_n_heads = int(tcfg.get("index_n_heads", 32))
    index_head_dim = int(tcfg.get("index_head_dim", 128))
    index_topk = int(tcfg.get("index_topk", 512))
    default_cand_src = 20 if num_layers > 20 else -1
    candidate_source_layer = int(tcfg.get("candidate_source_layer", default_cand_src))
    candidate_topk_blocks = int(tcfg.get("candidate_topk_blocks", 2048))
    candidate_block_size = int(tcfg.get("candidate_block_size", 8))
    hc_mult = int(tcfg.get("hc_mult", 4))
    hc_sinkhorn_iters = int(tcfg.get("hc_sinkhorn_iters", 20))
    hc_eps = float(tcfg.get("hc_eps", 1e-6))

    engram_num_embeddings = tuple(int(x) for x in tcfg.get("engram_num_embeddings", ()))
    engram_max_ngram_size = int(tcfg.get("engram_max_ngram_size", 4))
    engram_vocab_size = int(tcfg.get("engram_vocab_size", 16000000))
    engram_n_heads = int(tcfg.get("engram_n_heads", 8))
    engram_head_dim = int(tcfg.get("engram_head_dim", 256))
    engram_pad_id = int(tcfg.get("engram_pad_id", 2))
    engram_compressed_vocab_size = int(tcfg.get("engram_compressed_vocab_size", 99092))

    return DS41TensorSchema(
        layer_prefix=layer_prefix,
        attn_attr=attn_attr,
        ffn_attr=ffn_attr,
        scale_suffix=scale_suffix,
        expert_proj_names=expert_proj_names,
        shared_proj_names=shared_proj_names,
        dense_attn_map=dense_attn_map,
        embed_key=embed_key,
        norm_key=norm_key,
        head_key=head_key,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=hidden_size,
        moe_intermediate_size=moe_inter,
        top_k=top_k,
        vocab_size=vocab_size,
        swiglu_limit=swiglu_limit,
        route_scale=route_scale,
        scoring_func=scoring_func,
        norm_eps=norm_eps,
        engram_layers=engram_layers,
        kv_source_layers=kv_source_layers,
        index_source_layers=index_source_layers,
        quantization_config=dict(cfg.get("quantization_config", {})),
        has_full_ds41_arch=has_full_ds41_arch,
        n_heads=n_heads,
        head_dim=head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        q_lora_rank=q_lora_rank,
        o_groups=o_groups,
        o_lora_rank=o_lora_rank,
        window_size=window_size,
        compress_ratios=compress_ratios,
        compress_rope_theta=compress_rope_theta,
        rope_theta=rope_theta,
        original_seq_len=original_seq_len,
        rope_factor=rope_factor,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        candidate_source_layer=candidate_source_layer,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        hc_mult=hc_mult,
        hc_sinkhorn_iters=hc_sinkhorn_iters,
        hc_eps=hc_eps,
        engram_num_embeddings=engram_num_embeddings,
        engram_max_ngram_size=engram_max_ngram_size,
        engram_vocab_size=engram_vocab_size,
        engram_n_heads=engram_n_heads,
        engram_head_dim=engram_head_dim,
        engram_pad_id=engram_pad_id,
        engram_compressed_vocab_size=engram_compressed_vocab_size,
    )


def dequantize_packed_expert(
    packed_e: Mapping[str, torch.Tensor | None],
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> dict[str, torch.Tensor]:
    """Dequantize one packed MXFP4 (or dense fallback) expert on its current device."""
    if tp_size < 1 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"Invalid TP slice: tp_rank={tp_rank}, tp_size={tp_size}")
    result: dict[str, torch.Tensor] = {}
    for proj in CANONICAL_EXPERT_PROJS:
        w_raw = packed_e[f"{proj}_w"]
        s_raw = packed_e.get(f"{proj}_s")
        assert w_raw is not None
        if s_raw is None:
            w_full = w_raw.to(out_dtype)
        else:
            is_fp4_dtype = w_raw.dtype in (torch.int8, torch.uint8) or (
                hasattr(torch, "float4_e2m1fn_x2") and w_raw.dtype == torch.float4_e2m1fn_x2
            )
            if is_fp4_dtype:
                block_k = (w_raw.shape[1] * 2) // s_raw.shape[1]
                w_full = dequantize_mxfp4(w_raw, s_raw, block_size=block_k, out_dtype=out_dtype)
            else:
                bshape = (w_raw.shape[0] // s_raw.shape[0], w_raw.shape[1] // s_raw.shape[1])
                w_full = dequantize_mxfp8(w_raw, s_raw, block_shape=bshape, out_dtype=out_dtype)
        if tp_size > 1:
            if proj in ("gate", "up"):
                chunk = w_full.shape[0] // tp_size
                w_full = w_full[tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()
            else:
                chunk = w_full.shape[1] // tp_size
                w_full = w_full[:, tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()
        result[proj] = w_full
    return result


class DS41ShardLoader:
    """Layer-streaming safetensors loader for DeepSeek-V4.1-Flash-1214 and schema variants."""

    def __init__(self, ckpt_dir: str | Path) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.weight_map = _load_weight_map(self.ckpt_dir)
        self.schema = detect_ds41_schema(self.ckpt_dir, self.weight_map)

    def _read_keys(self, keys: Iterable[str]) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            if k in self.weight_map:
                by_shard[self.weight_map[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for shard_name in sorted(by_shard):
            shard_path = self.ckpt_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                for k in by_shard[shard_name]:
                    out[k] = sf.get_tensor(k)
        return out

    def _dequant_weight_tensor(
        self,
        raw_w: torch.Tensor,
        raw_s: torch.Tensor | None,
        *,
        device: torch.device,
        out_dtype: torch.dtype,
        is_routed_expert: bool,
    ) -> tuple[torch.Tensor, tuple[int, int] | None]:
        w_dev = raw_w.to(device=device)
        if raw_s is None:
            return w_dev.to(out_dtype), None
        s_dev = raw_s.to(device=device)

        is_fp4_dtype = w_dev.dtype in (torch.int8, torch.uint8) or (
            hasattr(torch, "float4_e2m1fn_x2") and w_dev.dtype == torch.float4_e2m1fn_x2
        )
        if is_routed_expert and is_fp4_dtype:
            k_unpacked = w_dev.shape[1] * 2
            block_k = k_unpacked // s_dev.shape[1]
            return dequantize_mxfp4(w_dev, s_dev, block_size=block_k, out_dtype=out_dtype), (1, block_k)

        block_shape = (w_dev.shape[0] // s_dev.shape[0], w_dev.shape[1] // s_dev.shape[1])
        return dequantize_mxfp8(w_dev, s_dev, block_shape=block_shape, out_dtype=out_dtype), block_shape

    def load_layer_routed_experts_packed_mxfp4(
        self,
        layer_id: int,
        *,
        expert_ids: Sequence[int] | None = None,
        device: torch.device | str = "cpu",
    ) -> dict[int, dict[str, torch.Tensor | None]]:
        """Load raw packed MXFP4 (`uint8` weight + `e8m0` scale) routed experts onto `device`.

        For 48 experts on DeepSeek-V4.1-Flash-1214 (EP=8), occupies ~0.85 GiB VRAM total and
        pairs with `dequantize_packed_expert` for single-expert on-the-fly GPU dequantization.
        """
        dev = torch.device(device)
        eids = list(range(self.schema.num_experts)) if expert_ids is None else [int(e) for e in expert_ids]
        keys_to_read: list[str] = []
        for e in eids:
            for proj in CANONICAL_EXPERT_PROJS:
                wk = self.schema.expert_weight_key(layer_id, e, proj)
                sk = self.schema.expert_scale_key(layer_id, e, proj)
                keys_to_read.append(wk)
                if sk in self.weight_map:
                    keys_to_read.append(sk)
        raw = self._read_keys(keys_to_read)
        result: dict[int, dict[str, torch.Tensor | None]] = {}
        for e in eids:
            entry: dict[str, torch.Tensor | None] = {}
            for proj in CANONICAL_EXPERT_PROJS:
                wk = self.schema.expert_weight_key(layer_id, e, proj)
                sk = self.schema.expert_scale_key(layer_id, e, proj)
                if wk not in raw:
                    raise KeyError(f"Missing expert tensor {wk}")
                entry[f"{proj}_w"] = raw[wk].to(device=dev)
                entry[f"{proj}_s"] = raw[sk].to(device=dev) if sk in raw else None
            result[e] = entry
        return result

    def load_layer_routed_experts(
        self,
        layer_id: int,
        *,
        expert_ids: Sequence[int] | None = None,
        device: torch.device | str = "cpu",
        out_dtype: torch.dtype = torch.float32,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Load and dequantize routed experts (`gate`, `up`, `down`) for one layer.

        When `tp_size > 1`, slices intermediate rows of `gate`/`up` to `[I_local, H]` and
        intermediate columns of `down` to `[H, I_local]` directly after dequantization.
        """
        dev = torch.device(device)
        eids = list(range(self.schema.num_experts)) if expert_ids is None else [int(e) for e in expert_ids]
        if tp_size < 1 or not (0 <= tp_rank < tp_size):
            raise ValueError(f"Invalid TP slice: tp_rank={tp_rank}, tp_size={tp_size}")

        keys_to_read: list[str] = []
        for e in eids:
            for proj in CANONICAL_EXPERT_PROJS:
                wk = self.schema.expert_weight_key(layer_id, e, proj)
                sk = self.schema.expert_scale_key(layer_id, e, proj)
                keys_to_read.append(wk)
                if sk in self.weight_map:
                    keys_to_read.append(sk)

        raw = self._read_keys(keys_to_read)
        result: dict[int, dict[str, torch.Tensor]] = {}
        for e in eids:
            emats: dict[str, torch.Tensor] = {}
            for proj in CANONICAL_EXPERT_PROJS:
                wk = self.schema.expert_weight_key(layer_id, e, proj)
                sk = self.schema.expert_scale_key(layer_id, e, proj)
                if wk not in raw:
                    raise KeyError(f"Missing expert tensor {wk}")
                w_full, _ = self._dequant_weight_tensor(
                    raw[wk],
                    raw.get(sk),
                    device=dev,
                    out_dtype=out_dtype,
                    is_routed_expert=True,
                )
                if tp_size > 1:
                    if proj in ("gate", "up"):
                        if w_full.shape[0] % tp_size != 0:
                            raise ValueError(f"{wk} rows {w_full.shape[0]} not divisible by tp_size={tp_size}")
                        chunk = w_full.shape[0] // tp_size
                        w_full = w_full[tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()
                    else:
                        if w_full.shape[1] % tp_size != 0:
                            raise ValueError(f"{wk} cols {w_full.shape[1]} not divisible by tp_size={tp_size}")
                        chunk = w_full.shape[1] // tp_size
                        w_full = w_full[:, tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()
                emats[proj] = w_full
            result[e] = emats
        return result

    def load_layer_dense_matrices(
        self,
        layer_id: int,
        *,
        device: torch.device | str = "cpu",
        out_dtype: torch.dtype = torch.float32,
        include_indexer: bool = False,
    ) -> dict[str, DenseMatrixRecord]:
        """Load and dequantize native MXFP8 dense MLA and shared-expert matrices for one layer."""
        dev = torch.device(device)
        targets: list[tuple[str, str, str]] = []
        for canon, rel in self.schema.dense_attn_map.items():
            if canon == "attn.indexer.wq_b" and not include_indexer:
                continue
            wk = f"{self.schema.layer_prefix}.{layer_id}.{rel}.weight"
            sk = f"{self.schema.layer_prefix}.{layer_id}.{rel}.{self.schema.scale_suffix}"
            if wk in self.weight_map:
                targets.append((canon, wk, sk))

        for canon_proj, canon_key in (
            ("gate", "ffn.shared_experts.w1"),
            ("up", "ffn.shared_experts.w3"),
            ("down", "ffn.shared_experts.w2"),
        ):
            wk = self.schema.shared_weight_key(layer_id, canon_proj)
            sk = self.schema.shared_scale_key(layer_id, canon_proj)
            if wk in self.weight_map:
                targets.append((canon_key, wk, sk))

        keys_to_read: list[str] = []
        for _, wk, sk in targets:
            keys_to_read.append(wk)
            if sk in self.weight_map:
                keys_to_read.append(sk)
        raw = self._read_keys(keys_to_read)

        out: dict[str, DenseMatrixRecord] = {}
        for canon, wk, sk in targets:
            rw = raw[wk]
            rs = raw.get(sk)
            deq, bshape = self._dequant_weight_tensor(
                rw, rs, device=dev, out_dtype=out_dtype, is_routed_expert=False
            )
            out[canon] = DenseMatrixRecord(
                canonical_name=canon,
                weight_key=wk,
                scale_key=sk if rs is not None else None,
                weight_f32=deq,
                raw_weight=rw,
                raw_scale=rs,
                block_shape=bshape,
            )
        return out

    def load_layer_router_and_norms(
        self,
        layer_id: int,
        *,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Load router weights/biases, RMSNorm weights, and hyper-connection tensors for one layer."""
        dev = torch.device(device)
        lp = f"{self.schema.layer_prefix}.{layer_id}"
        aa = self.schema.attn_attr
        fa = self.schema.ffn_attr
        candidates: dict[str, tuple[str, ...]] = {
            "router.weight": (f"{lp}.{fa}.gate.weight",),
            "router.bias": (f"{lp}.{fa}.gate.bias", f"{lp}.{fa}.gate.e_score_correction_bias"),
            "router.bias_vl": (f"{lp}.{fa}.gate.bias_vl",),
            "attn_norm": (f"{lp}.attn_norm.weight", f"{lp}.input_layernorm.weight"),
            "ffn_norm": (f"{lp}.ffn_norm.weight", f"{lp}.post_attention_layernorm.weight"),
            "attn.q_norm": (f"{lp}.{aa}.q_norm.weight", f"{lp}.{aa}.q_a_layernorm.weight"),
            "attn.kv_norm": (f"{lp}.{aa}.kv_norm.weight", f"{lp}.{aa}.kv_a_layernorm.weight"),
            "attn.attn_sink": (f"{lp}.{aa}.attn_sink",),
            "hc_attn_base": (f"{lp}.hc_attn_base",),
            "hc_attn_fn": (f"{lp}.hc_attn_fn",),
            "hc_attn_scale": (f"{lp}.hc_attn_scale",),
            "hc_ffn_base": (f"{lp}.hc_ffn_base",),
            "hc_ffn_fn": (f"{lp}.hc_ffn_fn",),
            "hc_ffn_scale": (f"{lp}.hc_ffn_scale",),
        }
        chosen: dict[str, str] = {}
        for canon, cands in candidates.items():
            for c in cands:
                if c in self.weight_map:
                    chosen[canon] = c
                    break
        raw = self._read_keys(chosen.values())
        return {canon: raw[k].to(device=dev) for canon, k in chosen.items() if k in raw}

    def load_layer_full_dense(
        self,
        layer_id: int,
        *,
        device: torch.device | str = "cpu",
        out_dtype: torch.dtype = torch.bfloat16,
        dense_s0_overrides: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Load every dense tensor for one DS41 layer (excluding routed experts and Engram embed tables).

        Includes:
          - MLA projections (`attn.{wq_a,wq_b,wkv,wo_a,wo_b}`), `attn.{q_norm,kv_norm,attn_sink}`
          - Compressor (`attn.compressor.{norm,wkv,wgate}` on KV-source layers; FP32 for ratio > 1)
          - Indexer (`attn.indexer.{wq_b,weights_proj,wk,k_norm}` on index/KV-source layers)
          - Hyper-connections (`hc_{attn,ffn}_{fn,base,scale}` in FP32)
          - Engram projections (`engram.{wkv,q_weight,k_weight}` on Engram layers; never `engram.embed`)
          - Shared expert (`ffn.shared_experts.{w1,w3,w2}`), router (`router.{weight,bias,bias_vl}`),
            and layer RMSNorms (`attn_norm`, `ffn_norm`).
        """
        dev = torch.device(device)
        lp = f"{self.schema.layer_prefix}.{layer_id}"
        aa = self.schema.attn_attr
        fa = self.schema.ffn_attr
        sc_suf = self.schema.scale_suffix
        c_ratio = self.schema.compress_ratio_for_layer(layer_id)

        # Quantizable linear projections: canonical name -> (weight_key, scale_key, desired_dtype)
        linear_targets: list[tuple[str, str, str, torch.dtype]] = []
        for canon, rel in self.schema.dense_attn_map.items():
            wk = f"{lp}.{rel}.weight"
            sk = f"{lp}.{rel}.{sc_suf}"
            if wk in self.weight_map:
                linear_targets.append((canon, wk, sk, out_dtype))

        for canon_proj, canon_key in (
            ("gate", "ffn.shared_experts.w1"),
            ("up", "ffn.shared_experts.w3"),
            ("down", "ffn.shared_experts.w2"),
        ):
            wk = self.schema.shared_weight_key(layer_id, canon_proj)
            sk = self.schema.shared_scale_key(layer_id, canon_proj)
            if wk in self.weight_map:
                linear_targets.append((canon_key, wk, sk, out_dtype))

        comp_dtype = torch.float32 if c_ratio > 1 else out_dtype
        optional_linears: tuple[tuple[str, str, torch.dtype], ...] = (
            ("attn.compressor.wkv", f"{lp}.{aa}.compressor.wkv", comp_dtype),
            ("attn.compressor.wgate", f"{lp}.{aa}.compressor.wgate", torch.float32),
            ("attn.indexer.weights_proj", f"{lp}.{aa}.indexer.weights_proj", out_dtype),
            ("attn.indexer.wk", f"{lp}.{aa}.indexer.wk", out_dtype),
            ("engram.wkv", f"{lp}.engram.wkv", out_dtype),
        )
        for canon, base, target_dt in optional_linears:
            wk = f"{base}.weight"
            sk = f"{base}.{sc_suf}"
            if wk in self.weight_map:
                linear_targets.append((canon, wk, sk, target_dt))

        # Direct non-MXFP tensors (norms, sinks, router, mHC, engram q/k weights).
        direct_candidates: dict[str, tuple[tuple[str, ...], torch.dtype | None]] = {
            "router.weight": ((f"{lp}.{fa}.gate.weight",), None),
            "router.bias": ((f"{lp}.{fa}.gate.bias", f"{lp}.{fa}.gate.e_score_correction_bias"), torch.float32),
            "router.bias_vl": ((f"{lp}.{fa}.gate.bias_vl",), torch.float32),
            "attn_norm": ((f"{lp}.attn_norm.weight", f"{lp}.input_layernorm.weight"), None),
            "ffn_norm": ((f"{lp}.ffn_norm.weight", f"{lp}.post_attention_layernorm.weight"), None),
            "attn.q_norm": ((f"{lp}.{aa}.q_norm.weight", f"{lp}.{aa}.q_a_layernorm.weight"), None),
            "attn.kv_norm": ((f"{lp}.{aa}.kv_norm.weight", f"{lp}.{aa}.kv_a_layernorm.weight"), None),
            "attn.attn_sink": ((f"{lp}.{aa}.attn_sink",), torch.float32),
            "attn.compressor.norm": ((f"{lp}.{aa}.compressor.norm.weight",), None),
            "attn.indexer.k_norm": ((f"{lp}.{aa}.indexer.k_norm.weight",), None),
            "hc_attn_base": ((f"{lp}.hc_attn_base",), torch.float32),
            "hc_attn_fn": ((f"{lp}.hc_attn_fn",), torch.float32),
            "hc_attn_scale": ((f"{lp}.hc_attn_scale",), torch.float32),
            "hc_ffn_base": ((f"{lp}.hc_ffn_base",), torch.float32),
            "hc_ffn_fn": ((f"{lp}.hc_ffn_fn",), torch.float32),
            "hc_ffn_scale": ((f"{lp}.hc_ffn_scale",), torch.float32),
            "engram.q_weight": ((f"{lp}.engram.q_weight",), torch.float32),
            "engram.k_weight": ((f"{lp}.engram.k_weight",), torch.float32),
        }

        keys_to_read: list[str] = []
        for _, wk, sk, _ in linear_targets:
            keys_to_read.append(wk)
            if sk in self.weight_map:
                keys_to_read.append(sk)

        chosen_direct: dict[str, tuple[str, torch.dtype | None]] = {}
        for canon, (cands, target_dt) in direct_candidates.items():
            for c in cands:
                if c in self.weight_map:
                    chosen_direct[canon] = (c, target_dt)
                    keys_to_read.append(c)
                    break

        raw = self._read_keys(keys_to_read)
        out: dict[str, torch.Tensor] = {}

        for canon, wk, sk, target_dt in linear_targets:
            deq, _ = self._dequant_weight_tensor(
                raw[wk],
                raw.get(sk),
                device=dev,
                out_dtype=target_dt,
                is_routed_expert=False,
            )
            if dense_s0_overrides is not None and canon in dense_s0_overrides:
                s0 = dense_s0_overrides[canon].to(device=dev, dtype=torch.float32).reshape(-1)
                if s0.shape[0] == deq.shape[0]:
                    # Exact identity when s0 == 1.0 (Step 0 PTQ); applies learned QAD row scale otherwise.
                    if not bool((s0 == 1.0).all()):
                        deq = (deq.to(torch.float32) * s0.unsqueeze(1)).to(target_dt)
            out[canon] = deq

        for canon, (k, target_dt) in chosen_direct.items():
            t = raw[k].to(device=dev)
            if target_dt is not None and t.dtype != target_dt:
                t = t.to(target_dt)
            out[canon] = t

        return out

    def has_engram_embed(self, layer_id: int) -> bool:
        wk = f"{self.schema.layer_prefix}.{layer_id}.engram.embed.weight"
        return wk in self.weight_map

    def lookup_engram_embed_cpu(
        self,
        layer_id: int,
        hash_ids: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Zero-GPU-VRAM CPU unique-index mmap lookup of `layers.{L}.engram.embed.{weight,scale}`.

        Reads only the deduplicated rows touched by `hash_ids` directly from the OS mmap page cache
        of the safetensors shard, dequantizing block-32 `F8_E4M3` + `F8_E8M0` scales on CPU.
        """
        lp = f"{self.schema.layer_prefix}.{layer_id}"
        wk = f"{lp}.engram.embed.weight"
        sk = f"{lp}.engram.embed.{self.schema.scale_suffix}"
        if wk not in self.weight_map:
            raise KeyError(f"Missing Engram embedding tensor {wk}")

        orig_shape = tuple(hash_ids.shape)
        flat_ids = hash_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        uniq_ids, inv = torch.unique(flat_ids, return_inverse=True)

        w_shard = self.ckpt_dir / self.weight_map[wk]
        has_scale = sk in self.weight_map
        s_shard = (self.ckpt_dir / self.weight_map[sk]) if has_scale else None

        def _gather_rows(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            if t.element_size() == 1 and t.dtype not in (torch.uint8, torch.int8, torch.bool):
                return t.view(torch.uint8)[idx].view(t.dtype)
            return t[idx]

        if has_scale and s_shard == w_shard:
            with safe_open(str(w_shard), framework="pt", device="cpu") as sf:
                w_u = _gather_rows(sf.get_tensor(wk), uniq_ids)
                s_u = _gather_rows(sf.get_tensor(sk), uniq_ids)
        else:
            with safe_open(str(w_shard), framework="pt", device="cpu") as sf_w:
                w_u = _gather_rows(sf_w.get_tensor(wk), uniq_ids)
            if has_scale and s_shard is not None:
                with safe_open(str(s_shard), framework="pt", device="cpu") as sf_s:
                    s_u = _gather_rows(sf_s.get_tensor(sk), uniq_ids)
            else:
                s_u = None

        if s_u is not None:
            block_size = w_u.shape[1] // s_u.shape[1]
            deq_u = dequantize_mxfp8(w_u, s_u, block_shape=(1, block_size), out_dtype=out_dtype)
        else:
            deq_u = w_u.to(out_dtype)

        head_dim = deq_u.shape[1]
        return deq_u[inv].reshape(*orig_shape, head_dim).contiguous()

    def load_embeddings_and_head(self, *, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """Load token embedding, final RMSNorm, and output head tensors."""
        dev = torch.device(device)
        raw = self._read_keys((self.schema.embed_key, self.schema.norm_key, self.schema.head_key))
        out: dict[str, torch.Tensor] = {}
        if self.schema.embed_key in raw:
            out["embed"] = raw[self.schema.embed_key].to(device=dev)
        if self.schema.norm_key in raw:
            out["norm"] = raw[self.schema.norm_key].to(device=dev)
        if self.schema.head_key in raw:
            out["head"] = raw[self.schema.head_key].to(device=dev)
        return out


def compute_ds41_router(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int = 6,
    route_scale: float = 1.5,
    scoring_func: str = "sqrtsoftplus",
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact DeepSeek-V4.1-Flash-1214 router (`sqrtsoftplus` + bias-only top-k selection).

    Bias affects top-k expert selection only; routing weights come from raw scores.
    """
    logits = torch.nn.functional.linear(x.to(torch.float32), weight.to(torch.float32))
    if scoring_func == "softmax":
        scores = torch.softmax(logits, dim=-1)
    elif scoring_func == "sigmoid":
        scores = torch.sigmoid(logits)
    else:
        scores = torch.nn.functional.softplus(logits).sqrt()

    sel_scores = scores + bias.to(torch.float32) if bias is not None else scores
    indices = sel_scores.topk(top_k, dim=-1).indices
    weights = scores.gather(-1, indices)
    if norm_topk_prob and top_k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * float(route_scale)
    return weights, indices


def apply_swiglu_cap(gate: torch.Tensor, up: torch.Tensor, swiglu_limit: float = 10.0) -> torch.Tensor:
    """Exact DeepSeek-V4.1-Flash-1214 SwiGLU activation with `swiglu_limit` clamp."""
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    if swiglu_limit > 0.0:
        u = u.clamp(min=-swiglu_limit, max=swiglu_limit)
        g = g.clamp(max=swiglu_limit)
    return torch.nn.functional.silu(g) * u
