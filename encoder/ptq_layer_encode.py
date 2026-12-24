"""End-to-end single-layer TrellisMX v2 (procedural NPK 2.0) rank sidecar encoder.

Encodes all routed experts of one MoE layer (default 384 experts for
DeepSeek-V4.1-Flash-1214) across TP=2 (ranks 0 and 1), TP=4 (ranks 0..3), or
TP=1 into ``trellismx.v2.procedural-npk2.v3`` safetensors sidecars:
``layer-{L:03d}-rank-{r}.safetensors`` plus ``layer-{L:03d}-manifest.json``.

Each rank sidecar stores:
- Decoupled 3-matrix rate/slot indices (``rate_{gate,up,down}_u8``,
  ``slot_{gate,up,down}_u16``) across ``{r20, r25, r30, r35, r40}``
- Decoupled 3-matrix 16B-aligned circular bit-ring trellis banks
  (``{gate,up,down}_trellis_{r}`` as contiguous zero-offset ``uint8`` rank slices)
- Per-expert per-row FP16 epilogue scales (``s0_gate``, ``s0_up``, ``s0_down``)
- Layer-shared coupled Hadamard vectors (``suh``, ``down_svh``) and rank-local
  intermediate signs (``down_in_signs``)
- Full SHA-256 per-tensor metadata, canonical manifest digest, and exact
  roundtrip verification.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .allocate_3matrix_dp import (
    DEFAULT_S0_OVERHEAD_BPW,
    DEFAULT_TARGET_EFFECTIVE_BPW,
    MATRIX_NAMES,
    RATE_CODE_V2,
    RATE_FRACTION_V2,
    RATE_NAME_V2,
    RATES_V2,
    LayerAllocationResult,
    canonical_3matrix_assignment_sha256,
)
from .coupled_w2_ldlq import (
    C_CONST,
    CODEC_LABEL_V2,
    DISPLAY_NAME_V2,
    GAIN_BY_MODE,
    LAYOUT_VERSION,
    M_CONST,
    M_CONST_BY_MODE,
    SCHEMA_VERSION_V3,
    TILE_BYTES_BY_RATE,
    TILE_WEIGHTS,
    VARIANT_BY_MODE,
    ViterbiFn,
    augment_hessian_symmetric,
    encode_coupled_w2_expert,
    quantize_matrix_ldlq,
    unpack_matrix_q_raw,
    validate_bit_mode,
    validate_rate,
    validate_s0_fp16,
)
from .npk2_spec import (
    BIT_MODE as LOCKED_BIT_MODE_INT,
    CODEC_VARIANT as LOCKED_CODEC_VARIANT,
    LOCK_FILE_PATH as DEFAULT_LOCK_PATH,
    LOCKED_MODE,
    PAL_HB16,
    normalize_bit_mode,
    validate_checkpoint_codec_metadata,
    verify_lock_file,
)
from .hessian_capture import (
    invert_fc1_weight,
    invert_fc2_weight,
    rademacher_signs,
    rotate_fc1_weight,
    rotate_fc2_weight,
    rotate_hessian,
    select_intermediate_hadamard_block,
)


@dataclass(frozen=True)
class NPK2LockConfig:
    """Verified signed codec lock validated via ``encoder.npk2_spec.verify_lock_file``."""

    path: Path
    bit_mode: str
    bit_mode_int: int
    m_const: int
    c_const: int
    layout_version: str
    codec_variant: str
    lock_sha256: str
    raw_document: dict[str, Any]


def _parse_u32_field(val: Any, field_name: str) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        parsed = val
    elif isinstance(val, str):
        parsed = int(val.strip(), 0)
    else:
        raise ValueError(f"lock field {field_name!r} must be int or hex string, got {type(val).__name__}")
    if not (0 <= parsed <= 0xFFFFFFFF):
        raise ValueError(f"lock field {field_name!r} out of uint32 range: {parsed}")
    return parsed


def build_signed_npk2_lock(
    *,
    bit_mode: str = LOCKED_MODE,
    layout_version: str = LAYOUT_VERSION,
    m_const: int = M_CONST,
    c_const: int = C_CONST,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a canonical hash-signed lock manifest matching ``encoder.npk2_spec.verify_lock_file``."""
    validate_bit_mode(bit_mode)
    if layout_version != LAYOUT_VERSION:
        raise ValueError(f"unsupported layout_version {layout_version!r}; expected {LAYOUT_VERSION!r}")
    mc = int(m_const) & 0xFFFFFFFF
    cc = int(c_const) & 0xFFFFFFFF
    bm_int = normalize_bit_mode(bit_mode)
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V3,
        "codec_name": CODEC_LABEL_V2,
        "display_name": DISPLAY_NAME_V2,
        "codec_variant": VARIANT_BY_MODE[bit_mode],
        "layout_version": layout_version,
        "lock_status": "locked",
        "locked_mode": bit_mode,
        "bit_mode": bit_mode,
        "bit_mode_int": bm_int,
        "M_CONST": f"0x{mc:08X}",
        "C_CONST": f"0x{cc:08X}",
        "m_const": mc,
        "c_const": cc,
        "pal_hb16": list(PAL_HB16),
        "default_gain": GAIN_BY_MODE[bit_mode],
    }
    if extra:
        for k, v in extra.items():
            if k != "lock_sha256":
                body[k] = v
    doc = dict(body)
    doc["lock_sha256"] = _canonical_json_sha256(body)
    return doc


def load_and_verify_npk2_lock(
    lock_path: str | Path | None = None,
    *,
    expected_bit_mode: str | None = None,
) -> NPK2LockConfig:
    """Load and verify ``spec/npk2_lock.json`` directly via ``encoder.npk2_spec.verify_lock_file``.

    Enforces exact parity with the frozen ``npk2_spec`` constants
    (``bit_mode=0/'direct'``, ``M_CONST=0x61C86A4D``, ``C_CONST=0x85EBCA6B``,
    ``LAYOUT_VERSION='trle-v1'``, ``CODEC_VARIANT='utcvq2-direct-u4096'``,
    ``PAL_HB16``) and rejects missing, tampered, or mismatched lock manifests.
    """
    p = DEFAULT_LOCK_PATH if lock_path is None else Path(lock_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"PTQ refused: signed codec lock file not found at {p}; "
            "require verified spec/npk2_lock.json before encoding"
        )
    verified_body = verify_lock_file(p)
    raw = json.loads(p.read_text(encoding="utf-8"))
    bm_int = normalize_bit_mode(verified_body["bit_mode"])
    bm_name = "direct" if bm_int == 0 else "monokor"

    if expected_bit_mode is not None:
        exp_int = normalize_bit_mode(expected_bit_mode)
        if bm_int != exp_int:
            raise ValueError(
                f"requested bit_mode={expected_bit_mode!r} disagrees with locked bit_mode={bm_name!r} in {p}"
            )

    return NPK2LockConfig(
        path=p,
        bit_mode=bm_name,
        bit_mode_int=bm_int,
        m_const=M_CONST,
        c_const=C_CONST,
        layout_version=LAYOUT_VERSION,
        codec_variant=LOCKED_CODEC_VARIANT,
        lock_sha256=str(raw["lock_sha256"]),
        raw_document=dict(raw),
    )


@dataclass(frozen=True)
class LayerGeometry:
    """Geometry and sharding configuration for one routed MoE layer."""

    model_name: str = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    num_experts: int = 384
    hidden_size: int = 5120
    intermediate_size: int = 2304
    tp_size: int = 2
    ring_k_stride: int = 64
    hadamard_hidden: int = 512
    hadamard_inter: int | None = None
    swiglu_limit: float = 10.0

    @property
    def local_intermediate_size(self) -> int:
        return self.intermediate_size // self.tp_size

    @property
    def resolved_hadamard_inter(self) -> int:
        if self.hadamard_inter is not None:
            return int(self.hadamard_inter)
        return select_intermediate_hadamard_block(self.local_intermediate_size, preferred_block=128)

    @property
    def fc1_tiles_per_matrix(self) -> int:
        return (self.local_intermediate_size * self.hidden_size) // TILE_WEIGHTS

    @property
    def fc2_tiles_per_matrix(self) -> int:
        return (self.hidden_size * self.local_intermediate_size) // TILE_WEIGHTS

    def validate(self) -> None:
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}")
        if self.tp_size not in (1, 2, 4):
            raise ValueError(f"tp_size must be in (1, 2, 4), got {self.tp_size}")
        if self.intermediate_size % self.tp_size != 0:
            raise ValueError(
                f"intermediate_size={self.intermediate_size} not divisible by tp_size={self.tp_size}"
            )
        local_i = self.local_intermediate_size
        if self.hidden_size % self.hadamard_hidden != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} not divisible by hadamard_hidden={self.hadamard_hidden}"
            )
        h_inter = self.resolved_hadamard_inter
        if local_i % h_inter != 0:
            raise ValueError(
                f"local_intermediate_size={local_i} not divisible by hadamard_inter={h_inter}"
            )
        if self.ring_k_stride == 128 and (local_i % 128 != 0 or self.hidden_size % 128 != 0):
            raise ValueError(
                f"K128 ring stride requires local_intermediate_size ({local_i}) and hidden_size "
                f"({self.hidden_size}) divisible by 128; use default ring_k_stride=64 for TP=4"
            )
        if self.hidden_size % self.ring_k_stride != 0 or local_i % self.ring_k_stride != 0:
            raise ValueError(
                f"ring_k_stride={self.ring_k_stride} must divide hidden_size={self.hidden_size} "
                f"and local_intermediate_size={local_i}"
            )
        tile_rows = TILE_WEIGHTS // self.ring_k_stride
        if self.hidden_size % tile_rows != 0 or local_i % tile_rows != 0:
            raise ValueError(
                f"tile_rows={tile_rows} must divide hidden_size={self.hidden_size} and local_intermediate_size={local_i}"
            )


@dataclass(frozen=True)
class ExpertWeights:
    """Logical FP32/BF16 weights for one routed expert."""

    gate: torch.Tensor  # [I_full, H]
    up: torch.Tensor    # [I_full, H]
    down: torch.Tensor  # [H, I_full]


@dataclass(frozen=True)
class ExpertCalibration:
    """Optional calibration inputs/Hessians for one routed expert."""

    H_fc1: torch.Tensor | None = None            # [H, H] logical input Hessian
    H_fc2: torch.Tensor | None = None            # [I_full, I_full] logical intermediate Hessian (used if X_0 is None)
    X_0: torch.Tensor | None = None              # [N_tok, H] routed clean inputs for Coupled W2
    token_weights: torch.Tensor | None = None    # [N_tok] ESS-clipped KL-LDLQ token weights
    domains: Sequence[str | int] | None = None   # [N_tok] domain labels for stratified 85/15 split
    X_extra_fc1: torch.Tensor | None = None      # [N_extra, H] optional covariance augmentation
    A_extra_fc2: torch.Tensor | None = None      # [N_extra, I_full] optional covariance augmentation


@dataclass(frozen=True)
class RankSidecarV3:
    """Loaded v3 procedural-npk2 rank sidecar."""

    path: Path
    layer: int
    rank: int
    tp_size: int
    metadata: dict[str, str]
    tensors: dict[str, torch.Tensor]

    def expert_rate(self, expert: int, matrix: str) -> str:
        code = int(self.tensors[f"rate_{matrix}_u8"][expert].item())
        return RATE_NAME_V2[code]

    def expert_slot(self, expert: int, matrix: str) -> int:
        return int(self.tensors[f"slot_{matrix}_u16"][expert].item())


@dataclass(frozen=True)
class LayerEncodeOutput:
    """Summary of one encoded layer across all TP ranks."""

    layer: int
    output_dir: Path
    sidecar_paths: tuple[Path, ...]
    manifest_path: Path
    manifest: dict[str, Any]
    coupled_w2_accepted_count: int
    beta_accepted_count: int
    effective_bpw: float
    payload_bpw: float
    s0_bpw: float
    decoded_experts: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None


def tensor_sha256(t: torch.Tensor) -> str:
    """Exact SHA-256 of raw contiguous tensor bytes."""
    raw = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_sha256(obj: Mapping[str, Any]) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def rank_sidecar_filename(layer: int, rank: int) -> str:
    return f"layer-{int(layer):03d}-rank-{int(rank)}.safetensors"


def layer_manifest_filename(layer: int) -> str:
    return f"layer-{int(layer):03d}-manifest.json"


def write_rank_sidecar_v3(
    path: str | Path,
    *,
    geometry: LayerGeometry,
    layer: int,
    rank: int,
    bit_mode: str,
    rates_gate: Sequence[str],
    rates_up: Sequence[str],
    rates_down: Sequence[str],
    banks_gate: Mapping[str, torch.Tensor],
    banks_up: Mapping[str, torch.Tensor],
    banks_down: Mapping[str, torch.Tensor],
    s0_gate: torch.Tensor,
    s0_up: torch.Tensor,
    s0_down: torch.Tensor,
    suh: torch.Tensor,
    down_svh: torch.Tensor,
    down_in_signs: torch.Tensor,
    assignment_sha256: str,
    s0_overhead_bpw: float = DEFAULT_S0_OVERHEAD_BPW,
    lock_sha256: str = "",
    layout_version: str = LAYOUT_VERSION,
    m_const: int | None = None,
    c_const: int = C_CONST,
    extra_tensors: Mapping[str, torch.Tensor] | None = None,
) -> tuple[Path, dict[str, str]]:
    """Write one v3 procedural-npk2 rank sidecar atomically with per-tensor SHA-256 metadata."""
    geometry.validate()
    validate_bit_mode(bit_mode)
    if not (0 <= rank < geometry.tp_size):
        raise ValueError(f"rank {rank} out of range for tp_size={geometry.tp_size}")

    num_e = geometry.num_experts
    local_i = geometry.local_intermediate_size
    hidden = geometry.hidden_size
    fc1_tiles = geometry.fc1_tiles_per_matrix
    fc2_tiles = geometry.fc2_tiles_per_matrix

    rates_map = {"gate": list(rates_gate), "up": list(rates_up), "down": list(rates_down)}
    banks_map = {"gate": banks_gate, "up": banks_up, "down": banks_down}
    tiles_map = {"gate": fc1_tiles, "up": fc1_tiles, "down": fc2_tiles}

    tensors: dict[str, torch.Tensor] = {}
    counts_by_matrix: dict[str, dict[str, int]] = {}
    payload_bits = 0

    for m in MATRIX_NAMES:
        m_rates = rates_map[m]
        if len(m_rates) != num_e:
            raise ValueError(f"{m} rates length {len(m_rates)} != {num_e}")
        for r in m_rates:
            validate_rate(r)
        rate_u8 = torch.tensor([RATE_CODE_V2[r] for r in m_rates], dtype=torch.uint8)
        slot_u16 = torch.empty(num_e, dtype=torch.uint16)
        m_counts = {r: 0 for r in RATES_V2}
        for e, r in enumerate(m_rates):
            slot_u16[e] = m_counts[r]
            m_counts[r] += 1
        counts_by_matrix[m] = m_counts
        tensors[f"rate_{m}_u8"] = rate_u8
        tensors[f"slot_{m}_u16"] = slot_u16

        m_banks = banks_map[m]
        n_tiles = tiles_map[m]
        for r in RATES_V2:
            c = m_counts[r]
            if c == 0:
                if r in m_banks and m_banks[r].numel() > 0:
                    raise ValueError(f"bank {m}_trellis_{r} must be empty/omitted when count is 0")
                continue
            bank = m_banks[r].detach().cpu().contiguous()
            exp_shape = (c, n_tiles, TILE_BYTES_BY_RATE[r])
            if bank.dtype != torch.uint8 or tuple(bank.shape) != exp_shape:
                raise ValueError(
                    f"{m}_trellis_{r} expected uint8 {exp_shape}, got {bank.dtype} {tuple(bank.shape)}"
                )
            tensors[f"{m}_trellis_{r}"] = bank
            payload_bits += int(c * n_tiles * TILE_WEIGHTS * RATE_FRACTION_V2[r])

    def _check_fp16(name: str, t: torch.Tensor, exp_shape: tuple[int, ...]) -> torch.Tensor:
        out = t.detach().cpu().contiguous()
        if out.dtype != torch.float16 or tuple(out.shape) != exp_shape:
            raise ValueError(f"{name} expected float16 {exp_shape}, got {out.dtype} {tuple(out.shape)}")
        return out

    tensors["s0_gate"] = validate_s0_fp16(_check_fp16("s0_gate", s0_gate, (num_e, local_i)), name="s0_gate")
    tensors["s0_up"] = validate_s0_fp16(_check_fp16("s0_up", s0_up, (num_e, local_i)), name="s0_up")
    tensors["s0_down"] = validate_s0_fp16(_check_fp16("s0_down", s0_down, (num_e, hidden)), name="s0_down")
    tensors["suh"] = _check_fp16("suh", suh, (hidden,))
    tensors["down_svh"] = _check_fp16("down_svh", down_svh, (hidden,))
    tensors["down_in_signs"] = _check_fp16("down_in_signs", down_in_signs, (local_i,))

    if extra_tensors:
        for k, v in extra_tensors.items():
            if k in tensors:
                raise ValueError(f"extra_tensors collides with reserved key {k!r}")
            tensors[k] = v.detach().cpu().contiguous()

    local_total_weights = num_e * 3 * local_i * hidden
    payload_bpw = float(payload_bits / local_total_weights)
    effective_bpw = payload_bpw + float(s0_overhead_bpw)

    mc = M_CONST_BY_MODE[bit_mode] if m_const is None else (int(m_const) & 0xFFFFFFFF)
    cc = int(c_const) & 0xFFFFFFFF
    t_hashes = {k: tensor_sha256(v) for k, v in sorted(tensors.items())}
    metadata: dict[str, str] = {
        "schema": SCHEMA_VERSION_V3,
        "schema_version": SCHEMA_VERSION_V3,
        "display_name": DISPLAY_NAME_V2,
        "codec": CODEC_LABEL_V2,
        "codec_name": CODEC_LABEL_V2,
        "variant": VARIANT_BY_MODE[bit_mode],
        "codec_variant": VARIANT_BY_MODE[bit_mode],
        "layout_version": str(layout_version),
        "bit_mode": bit_mode,
        "m_const": f"0x{mc:08X}",
        "c_const": f"0x{cc:08X}",
        "lock_sha256": str(lock_sha256),
        "gain_json": json.dumps(GAIN_BY_MODE[bit_mode], sort_keys=True, separators=(",", ":")),
        "model_name": geometry.model_name,
        "layer": str(int(layer)),
        "rank": str(int(rank)),
        "tp_size": str(int(geometry.tp_size)),
        "num_experts": str(int(num_e)),
        "hidden_size": str(int(hidden)),
        "intermediate_size": str(int(geometry.intermediate_size)),
        "local_intermediate_size": str(int(local_i)),
        "ring_k_stride": str(int(geometry.ring_k_stride)),
        "hadamard_hidden": str(int(geometry.hadamard_hidden)),
        "hadamard_inter": str(int(geometry.resolved_hadamard_inter)),
        "swiglu_limit": str(float(geometry.swiglu_limit)),
        "rate_set": ",".join(RATES_V2),
        "counts_json": json.dumps(counts_by_matrix, sort_keys=True, separators=(",", ":")),
        "assignment_sha256": str(assignment_sha256),
        "payload_bpw": f"{payload_bpw:.9f}",
        "s0_bpw": f"{float(s0_overhead_bpw):.9f}",
        "effective_bpw": f"{effective_bpw:.9f}",
        "tensor_sha256_json": json.dumps(t_hashes, sort_keys=True, separators=(",", ":")),
    }

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    save_file(tensors, str(tmp_path), metadata=metadata)
    os.replace(tmp_path, out_path)
    return out_path, metadata


def read_rank_sidecar_v3(path: str | Path, *, verify_hashes: bool = True) -> RankSidecarV3:
    """Read a v3 procedural-npk2 rank sidecar and optionally verify every tensor SHA-256."""
    p = Path(path)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    if metadata.get("schema") != SCHEMA_VERSION_V3:
        raise ValueError(f"unexpected sidecar schema {metadata.get('schema')!r}; expected {SCHEMA_VERSION_V3!r}")
    if metadata.get("codec") != CODEC_LABEL_V2:
        raise ValueError(f"unexpected codec {metadata.get('codec')!r}; expected {CODEC_LABEL_V2!r}")
    validate_checkpoint_codec_metadata(metadata)

    if verify_hashes:
        expected_hashes = json.loads(metadata["tensor_sha256_json"])
        if set(expected_hashes.keys()) != set(tensors.keys()):
            raise ValueError(f"tensor key mismatch in {p}")
        for k, exp_h in expected_hashes.items():
            got_h = tensor_sha256(tensors[k])
            if got_h != exp_h:
                raise ValueError(f"SHA-256 mismatch for tensor {k!r} in {p}: expected {exp_h}, got {got_h}")
        for s_key in ("s0_gate", "s0_up", "s0_down"):
            validate_s0_fp16(tensors[s_key], name=s_key)

    return RankSidecarV3(
        path=p,
        layer=int(metadata["layer"]),
        rank=int(metadata["rank"]),
        tp_size=int(metadata["tp_size"]),
        metadata=metadata,
        tensors=tensors,
    )


def decode_layer_sidecars_v3(
    sidecars: Sequence[RankSidecarV3],
    *,
    expert_indices: Sequence[int] | None = None,
    device: torch.device | str = "cpu",
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Decode logical ``(W_gate, W_up, W_down)`` across all TP rank sidecars."""
    if not sidecars:
        raise ValueError("sidecars must be non-empty")
    ordered = sorted(sidecars, key=lambda sc: sc.rank)
    tp_size = ordered[0].tp_size
    if len(ordered) != tp_size or [sc.rank for sc in ordered] != list(range(tp_size)):
        raise ValueError(f"expected complete ranks 0..{tp_size - 1}, got {[sc.rank for sc in ordered]}")

    meta0 = ordered[0].metadata
    num_e = int(meta0["num_experts"])
    hidden = int(meta0["hidden_size"])
    local_i = int(meta0["local_intermediate_size"])
    ring_k = int(meta0["ring_k_stride"])
    h_hid = int(meta0["hadamard_hidden"])
    h_int = int(meta0["hadamard_inter"])
    bit_mode = meta0["bit_mode"]
    m_const = _parse_u32_field(meta0["m_const"], "m_const")
    c_const = _parse_u32_field(meta0["c_const"], "c_const")

    # Cross-rank consistency checks.
    for sc in ordered[1:]:
        for mk in ("layer", "num_experts", "hidden_size", "local_intermediate_size", "bit_mode", "assignment_sha256"):
            if sc.metadata[mk] != meta0[mk]:
                raise ValueError(f"rank {sc.rank} metadata {mk!r} disagrees with rank 0")
        for tk in ("suh", "down_svh", "rate_gate_u8", "rate_up_u8", "rate_down_u8"):
            if not torch.equal(sc.tensors[tk], ordered[0].tensors[tk]):
                raise ValueError(f"rank {sc.rank} tensor {tk!r} disagrees with rank 0")

    dev = torch.device(device)
    suh = ordered[0].tensors["suh"].to(dev)
    down_svh = ordered[0].tensors["down_svh"].to(dev)

    indices = list(range(num_e)) if expert_indices is None else [int(e) for e in expert_indices]
    decoded: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for e in indices:
        g_parts: list[torch.Tensor] = []
        u_parts: list[torch.Tensor] = []
        d_parts: list[torch.Tensor] = []
        for sc in ordered:
            r_g = sc.expert_rate(e, "gate")
            r_u = sc.expert_rate(e, "up")
            r_d = sc.expert_rate(e, "down")
            sl_g = sc.expert_slot(e, "gate")
            sl_u = sc.expert_slot(e, "up")
            sl_d = sc.expert_slot(e, "down")

            q_g = unpack_matrix_q_raw(
                sc.tensors[f"gate_trellis_{r_g}"][sl_g].to(dev),
                rows=local_i,
                cols=hidden,
                rate=r_g,
                bit_mode=bit_mode,
                m_const=m_const,
                c_const=c_const,
                ring_k_stride=ring_k,
            )
            q_u = unpack_matrix_q_raw(
                sc.tensors[f"up_trellis_{r_u}"][sl_u].to(dev),
                rows=local_i,
                cols=hidden,
                rate=r_u,
                bit_mode=bit_mode,
                m_const=m_const,
                c_const=c_const,
                ring_k_stride=ring_k,
            )
            q_d = unpack_matrix_q_raw(
                sc.tensors[f"down_trellis_{r_d}"][sl_d].to(dev),
                rows=hidden,
                cols=local_i,
                rate=r_d,
                bit_mode=bit_mode,
                m_const=m_const,
                c_const=c_const,
                ring_k_stride=ring_k,
            )
            w_g_r = invert_fc1_weight(q_g, suh, s0_row=sc.tensors["s0_gate"][e].to(dev), hidden_block=h_hid)
            w_u_r = invert_fc1_weight(q_u, suh, s0_row=sc.tensors["s0_up"][e].to(dev), hidden_block=h_hid)
            w_d_r = invert_fc2_weight(
                q_d,
                down_svh=down_svh,
                down_in_signs=sc.tensors["down_in_signs"].to(dev),
                s0_row=sc.tensors["s0_down"][e].to(dev),
                hidden_block=h_hid,
                inter_block=h_int,
            )
            g_parts.append(w_g_r)
            u_parts.append(w_u_r)
            d_parts.append(w_d_r)

        decoded[e] = (
            torch.cat(g_parts, dim=0).contiguous(),
            torch.cat(u_parts, dim=0).contiguous(),
            torch.cat(d_parts, dim=1).contiguous(),
        )
    return decoded


def verify_layer_sidecars_roundtrip(
    output_dir: str | Path,
    *,
    layer: int,
    expected_decoded: Mapping[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    expert_indices: Sequence[int] | None = None,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Verify manifest digest, rank file SHA-256s, tensor hashes, and decoded weight roundtrip."""
    out_dir = Path(output_dir)
    manifest_path = out_dir / layer_manifest_filename(layer)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA_VERSION_V3:
        raise ValueError(f"unexpected manifest schema {manifest.get('schema')!r}")

    saved_digest = manifest["manifest_sha256"]
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if _canonical_json_sha256(body) != saved_digest:
        raise ValueError(f"manifest SHA-256 mismatch in {manifest_path}")

    sidecars: list[RankSidecarV3] = []
    for r_entry in manifest["ranks"]:
        r_path = out_dir / r_entry["filename"]
        if file_sha256(r_path) != r_entry["file_sha256"]:
            raise ValueError(f"rank file SHA-256 mismatch for {r_path}")
        if r_path.stat().st_size != int(r_entry["size_bytes"]):
            raise ValueError(f"rank file size mismatch for {r_path}")
        sc = read_rank_sidecar_v3(r_path, verify_hashes=True)
        sidecars.append(sc)

    decoded = decode_layer_sidecars_v3(sidecars, expert_indices=expert_indices)
    max_diff = 0.0
    if expected_decoded is not None:
        check_ids = list(expected_decoded.keys()) if expert_indices is None else [int(e) for e in expert_indices]
        for e in check_ids:
            eg, eu, ed = expected_decoded[e]
            dg, du, dd = decoded[e]
            for label, a, b in (("gate", eg, dg), ("up", eu, du), ("down", ed, dd)):
                diff = float((a.cpu().float() - b.cpu().float()).abs().max().item())
                if diff > max_diff:
                    max_diff = diff
                if diff > atol:
                    raise AssertionError(
                        f"roundtrip mismatch on layer {layer} expert {e} {label}: max_abs_diff={diff:.3e} > {atol:.3e}"
                    )

    return {
        "verified": True,
        "layer": int(layer),
        "tp_size": len(sidecars),
        "checked_experts": len(decoded),
        "max_abs_diff": max_diff,
        "manifest_sha256": saved_digest,
    }


def encode_layer_ptq_sidecars(
    *,
    layer: int,
    geometry: LayerGeometry,
    allocation: LayerAllocationResult,
    expert_provider: Callable[[int], ExpertWeights] | Sequence[ExpertWeights],
    calibration_provider: Callable[[int], ExpertCalibration | None] | Mapping[int, ExpertCalibration] | None = None,
    output_dir: str | Path,
    lock_path: str | Path | None = None,
    bit_mode: str | None = None,
    suh: torch.Tensor | None = None,
    down_svh: torch.Tensor | None = None,
    down_in_signs_full: torch.Tensor | None = None,
    seed: int = 0x20261223,
    damp_rel: float = 0.01,
    coupled_margin_ratio: float = 0.98,
    coupled_min_val_tokens: int = 256,
    coupled_ridge_rel: float = 0.05,
    cov_aug_gamma: float = 0.0,
    use_curvetq: bool = True,
    retract_strength: float = 1.0,
    s0_proj_lam: float = 1e-8,
    viterbi_fn: ViterbiFn | None = None,
    prefer_external_viterbi: bool = True,
    ref_beam_width: int = 32,
    device: torch.device | str = "cpu",
    verify_roundtrip: bool = True,
    return_decoded: bool = False,
) -> LayerEncodeOutput:
    """Encode all experts of one layer into TP rank sidecars with SHA-256 manifest.

    Refuses to run unless ``spec/npk2_lock.json`` (or explicit ``lock_path``) is
    present and passes SHA-256 + ``(bit_mode, M_CONST, C_CONST, layout_version)``
    verification. Every TP rank holds all ``geometry.num_experts`` experts
    sharded cleanly along the intermediate dimension with zero-offset contiguous
    rank slices and decoupled 3-matrix banks.
    """
    lock_cfg = load_and_verify_npk2_lock(lock_path, expected_bit_mode=bit_mode)
    resolved_bit_mode = lock_cfg.bit_mode
    geometry.validate()
    if allocation.num_experts != geometry.num_experts:
        raise ValueError(
            f"allocation.num_experts={allocation.num_experts} != geometry.num_experts={geometry.num_experts}"
        )

    dev = torch.device(device)
    num_e = geometry.num_experts
    tp_size = geometry.tp_size
    hidden = geometry.hidden_size
    inter_full = geometry.intermediate_size
    local_i = geometry.local_intermediate_size
    h_hid = geometry.hadamard_hidden
    h_int = geometry.resolved_hadamard_inter
    ring_k = geometry.ring_k_stride

    suh_vec = (
        rademacher_signs(hidden, seed=seed, salt=layer * 3 + 1, device=dev, dtype=torch.float32)
        if suh is None
        else suh.detach().to(device=dev, dtype=torch.float32)
    )
    down_svh_vec = (
        rademacher_signs(hidden, seed=seed, salt=layer * 3 + 2, device=dev, dtype=torch.float32)
        if down_svh is None
        else down_svh.detach().to(device=dev, dtype=torch.float32)
    )
    down_in_full = (
        rademacher_signs(inter_full, seed=seed, salt=layer * 3 + 3, device=dev, dtype=torch.float32)
        if down_in_signs_full is None
        else down_in_signs_full.detach().to(device=dev, dtype=torch.float32)
    )
    # Round shared sign/scale vectors to FP16 first so encoder and decoder use bit-identical vectors.
    suh_fp16 = suh_vec.to(torch.float16)
    down_svh_fp16 = down_svh_vec.to(torch.float16)
    down_in_full_fp16 = down_in_full.to(torch.float16)
    suh_f32 = suh_fp16.to(torch.float32)
    down_svh_f32 = down_svh_fp16.to(torch.float32)
    down_in_full_f32 = down_in_full_fp16.to(torch.float32)

    rates_gate = list(allocation.rates_gate)
    rates_up = list(allocation.rates_up)
    rates_down = list(allocation.rates_down)
    assign_hash = canonical_3matrix_assignment_sha256(
        layer=layer,
        rates_gate=rates_gate,
        rates_up=rates_up,
        rates_down=rates_down,
        target_effective_bpw=allocation.target_effective_bpw,
        s0_overhead_bpw=allocation.s0_overhead_bpw,
    )

    # Pre-allocate rank storage containers.
    counts_by_m: dict[str, dict[str, int]] = {m: {r: 0 for r in RATES_V2} for m in MATRIX_NAMES}
    slots_by_m: dict[str, list[int]] = {m: [0] * num_e for m in MATRIX_NAMES}
    for m, m_rates in (("gate", rates_gate), ("up", rates_up), ("down", rates_down)):
        for e, r in enumerate(m_rates):
            slots_by_m[m][e] = counts_by_m[m][r]
            counts_by_m[m][r] += 1

    fc1_tiles = geometry.fc1_tiles_per_matrix
    fc2_tiles = geometry.fc2_tiles_per_matrix

    rank_banks_gate: list[dict[str, torch.Tensor]] = []
    rank_banks_up: list[dict[str, torch.Tensor]] = []
    rank_banks_down: list[dict[str, torch.Tensor]] = []
    rank_s0_gate: list[torch.Tensor] = []
    rank_s0_up: list[torch.Tensor] = []
    rank_s0_down: list[torch.Tensor] = []
    rank_coupled_flag: list[torch.Tensor] = []
    rank_beta_fp16: list[torch.Tensor] = []

    for _rk in range(tp_size):
        rank_banks_gate.append(
            {
                r: torch.empty((counts_by_m["gate"][r], fc1_tiles, TILE_BYTES_BY_RATE[r]), dtype=torch.uint8)
                for r in RATES_V2
                if counts_by_m["gate"][r] > 0
            }
        )
        rank_banks_up.append(
            {
                r: torch.empty((counts_by_m["up"][r], fc1_tiles, TILE_BYTES_BY_RATE[r]), dtype=torch.uint8)
                for r in RATES_V2
                if counts_by_m["up"][r] > 0
            }
        )
        rank_banks_down.append(
            {
                r: torch.empty((counts_by_m["down"][r], fc2_tiles, TILE_BYTES_BY_RATE[r]), dtype=torch.uint8)
                for r in RATES_V2
                if counts_by_m["down"][r] > 0
            }
        )
        rank_s0_gate.append(torch.empty((num_e, local_i), dtype=torch.float16))
        rank_s0_up.append(torch.empty((num_e, local_i), dtype=torch.float16))
        rank_s0_down.append(torch.empty((num_e, hidden), dtype=torch.float16))
        rank_coupled_flag.append(torch.zeros((num_e,), dtype=torch.uint8))
        rank_beta_fp16.append(torch.ones((num_e,), dtype=torch.float16))

    eye_h = torch.eye(hidden, dtype=torch.float64, device=dev)
    eye_local_i = torch.eye(local_i, dtype=torch.float64, device=dev)
    decoded_expected: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    coupled_accepted_total = 0
    beta_accepted_total = 0

    for e in range(num_e):
        ew = expert_provider(e) if callable(expert_provider) else expert_provider[e]
        if calibration_provider is None:
            cal = None
        elif callable(calibration_provider):
            cal = calibration_provider(e)
        else:
            cal = calibration_provider.get(e)

        Wg_full = ew.gate.detach().to(device=dev, dtype=torch.float32)
        Wu_full = ew.up.detach().to(device=dev, dtype=torch.float32)
        Wd_full = ew.down.detach().to(device=dev, dtype=torch.float32)
        if tuple(Wg_full.shape) != (inter_full, hidden):
            raise ValueError(f"expert {e} gate shape {tuple(Wg_full.shape)} != {(inter_full, hidden)}")
        if tuple(Wu_full.shape) != (inter_full, hidden):
            raise ValueError(f"expert {e} up shape {tuple(Wu_full.shape)} != {(inter_full, hidden)}")
        if tuple(Wd_full.shape) != (hidden, inter_full):
            raise ValueError(f"expert {e} down shape {tuple(Wd_full.shape)} != {(hidden, inter_full)}")

        if cal is not None and cal.H_fc1 is not None:
            H_fc1_log = augment_hessian_symmetric(
                cal.H_fc1.to(device=dev, dtype=torch.float64),
                cal.X_extra_fc1,
                gamma=cov_aug_gamma,
            )
        elif cal is not None and cal.X_0 is not None and cal.X_0.shape[0] > 0:
            x64 = cal.X_0.detach().to(device=dev, dtype=torch.float64)
            if cal.token_weights is not None:
                wt = cal.token_weights.detach().to(device=dev, dtype=torch.float64).reshape(-1).clamp_min(0.0)
                H_fc1_log = ((x64 * wt[:, None]).T @ x64) / max(float(wt.sum().item()), 1e-12)
            else:
                H_fc1_log = (x64.T @ x64) / float(x64.shape[0])
            H_fc1_log = augment_hessian_symmetric(H_fc1_log, cal.X_extra_fc1, gamma=cov_aug_gamma)
        else:
            H_fc1_log = eye_h

        H_fc1_rot = rotate_hessian(H_fc1_log, suh_f32, block_size=h_hid)
        r_g = rates_gate[e]
        r_u = rates_up[e]
        r_d = rates_down[e]

        g_rank_hats: list[torch.Tensor] = []
        u_rank_hats: list[torch.Tensor] = []
        d_rank_hats: list[torch.Tensor] = []

        for rk in range(tp_size):
            i0 = rk * local_i
            i1 = i0 + local_i
            Wg_r = Wg_full[i0:i1, :]
            Wu_r = Wu_full[i0:i1, :]
            Wd_r = Wd_full[:, i0:i1]
            d_in_r = down_in_full_f32[i0:i1]

            # 1. Quantize gate_proj and up_proj in rotated H512 basis.
            qg = quantize_matrix_ldlq(
                rotate_fc1_weight(Wg_r, suh_f32, hidden_block=h_hid),
                H_fc1_rot,
                rate=r_g,
                bit_mode=resolved_bit_mode,
                m_const=lock_cfg.m_const,
                c_const=lock_cfg.c_const,
                ring_k_stride=ring_k,
                damp_rel=damp_rel,
                use_curvetq=use_curvetq,
                retract_strength=retract_strength,
                s0_proj_lam=s0_proj_lam,
                viterbi_fn=viterbi_fn,
                prefer_external_viterbi=prefer_external_viterbi,
                ref_beam_width=ref_beam_width,
            )
            qu = quantize_matrix_ldlq(
                rotate_fc1_weight(Wu_r, suh_f32, hidden_block=h_hid),
                H_fc1_rot,
                rate=r_u,
                bit_mode=resolved_bit_mode,
                m_const=lock_cfg.m_const,
                c_const=lock_cfg.c_const,
                ring_k_stride=ring_k,
                damp_rel=damp_rel,
                use_curvetq=use_curvetq,
                retract_strength=retract_strength,
                s0_proj_lam=s0_proj_lam,
                viterbi_fn=viterbi_fn,
                prefer_external_viterbi=prefer_external_viterbi,
                ref_beam_width=ref_beam_width,
            )
            Wg_r_hat = invert_fc1_weight(qg.q_raw_f32, suh_f32, s0_row=qg.s0_fp16, hidden_block=h_hid)
            Wu_r_hat = invert_fc1_weight(qu.q_raw_f32, suh_f32, s0_row=qu.s0_fp16, hidden_block=h_hid)

            # 2. Quantize down_proj via Parallel Coupled W2 (when X_0 calibration is present)
            # or standard LDLQ with H_fc2 / identity Hessian.
            if cal is not None and cal.X_0 is not None and cal.X_0.shape[0] >= 4:
                A_extra_r = cal.A_extra_fc2[:, i0:i1] if cal.A_extra_fc2 is not None else None
                cpl_res = encode_coupled_w2_expert(
                    cal.X_0,
                    Wg_r,
                    Wu_r,
                    Wd_r,
                    Wg_r_hat,
                    Wu_r_hat,
                    rate_down=r_d,
                    down_svh=down_svh_f32,
                    down_in_signs=d_in_r,
                    hidden_block=h_hid,
                    inter_block=h_int,
                    ring_k_stride=ring_k,
                    bit_mode=resolved_bit_mode,
                    m_const=lock_cfg.m_const,
                    c_const=lock_cfg.c_const,
                    swiglu_limit=geometry.swiglu_limit,
                    token_weights=cal.token_weights,
                    domains=cal.domains,
                    split_seed=seed + layer * 1009 + e * 17 + rk,
                    margin_ratio=coupled_margin_ratio,
                    min_val_tokens=coupled_min_val_tokens,
                    ridge_rel=coupled_ridge_rel,
                    damp_rel=damp_rel,
                    cov_aug_gamma=cov_aug_gamma,
                    A_extra=A_extra_r,
                    use_curvetq=use_curvetq,
                    retract_strength=retract_strength,
                    s0_proj_lam=s0_proj_lam,
                    viterbi_fn=viterbi_fn,
                    prefer_external_viterbi=prefer_external_viterbi,
                    ref_beam_width=ref_beam_width,
                )
                qd = cpl_res.quant
                Wd_r_hat = cpl_res.w_down_logical_hat
                if cpl_res.used_coupled:
                    rank_coupled_flag[rk][e] = 1
                    coupled_accepted_total += 1
                if cpl_res.beta_accepted:
                    rank_beta_fp16[rk][e] = torch.tensor(cpl_res.beta_e, dtype=torch.float16)
                    beta_accepted_total += 1
            else:
                if cal is not None and cal.H_fc2 is not None:
                    H_fc2_r = cal.H_fc2[i0:i1, i0:i1].to(device=dev, dtype=torch.float64)
                else:
                    H_fc2_r = eye_local_i
                A_extra_r = cal.A_extra_fc2[:, i0:i1] if (cal is not None and cal.A_extra_fc2 is not None) else None
                H_fc2_r = augment_hessian_symmetric(H_fc2_r, A_extra_r, gamma=cov_aug_gamma)
                H_fc2_rot = rotate_hessian(H_fc2_r, d_in_r, block_size=h_int)
                qd = quantize_matrix_ldlq(
                    rotate_fc2_weight(
                        Wd_r,
                        down_svh=down_svh_f32,
                        down_in_signs=d_in_r,
                        hidden_block=h_hid,
                        inter_block=h_int,
                    ),
                    H_fc2_rot,
                    rate=r_d,
                    bit_mode=resolved_bit_mode,
                    m_const=lock_cfg.m_const,
                    c_const=lock_cfg.c_const,
                    ring_k_stride=ring_k,
                    damp_rel=damp_rel,
                    use_curvetq=use_curvetq,
                    retract_strength=retract_strength,
                    s0_proj_lam=s0_proj_lam,
                    viterbi_fn=viterbi_fn,
                    prefer_external_viterbi=prefer_external_viterbi,
                    ref_beam_width=ref_beam_width,
                )
                Wd_r_hat = invert_fc2_weight(
                    qd.q_raw_f32,
                    down_svh=down_svh_f32,
                    down_in_signs=d_in_r,
                    s0_row=qd.s0_fp16,
                    hidden_block=h_hid,
                    inter_block=h_int,
                )

            rank_banks_gate[rk][r_g][slots_by_m["gate"][e]] = qg.packed_tiles_u8.cpu()
            rank_banks_up[rk][r_u][slots_by_m["up"][e]] = qu.packed_tiles_u8.cpu()
            rank_banks_down[rk][r_d][slots_by_m["down"][e]] = qd.packed_tiles_u8.cpu()
            rank_s0_gate[rk][e] = qg.s0_fp16.cpu()
            rank_s0_up[rk][e] = qu.s0_fp16.cpu()
            rank_s0_down[rk][e] = qd.s0_fp16.cpu()

            if verify_roundtrip or return_decoded:
                g_rank_hats.append(Wg_r_hat.cpu())
                u_rank_hats.append(Wu_r_hat.cpu())
                d_rank_hats.append(Wd_r_hat.cpu())

        if verify_roundtrip or return_decoded:
            decoded_expected[e] = (
                torch.cat(g_rank_hats, dim=0).contiguous(),
                torch.cat(u_rank_hats, dim=0).contiguous(),
                torch.cat(d_rank_hats, dim=1).contiguous(),
            )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar_paths: list[Path] = []
    manifest_ranks: list[dict[str, Any]] = []
    payload_bpw_val = 0.0
    effective_bpw_val = 0.0

    for rk in range(tp_size):
        i0 = rk * local_i
        i1 = i0 + local_i
        sc_path = out_dir / rank_sidecar_filename(layer, rk)
        written_path, meta = write_rank_sidecar_v3(
            sc_path,
            geometry=geometry,
            layer=layer,
            rank=rk,
            bit_mode=resolved_bit_mode,
            rates_gate=rates_gate,
            rates_up=rates_up,
            rates_down=rates_down,
            banks_gate=rank_banks_gate[rk],
            banks_up=rank_banks_up[rk],
            banks_down=rank_banks_down[rk],
            s0_gate=rank_s0_gate[rk],
            s0_up=rank_s0_up[rk],
            s0_down=rank_s0_down[rk],
            suh=suh_fp16.cpu(),
            down_svh=down_svh_fp16.cpu(),
            down_in_signs=down_in_full_fp16[i0:i1].cpu(),
            assignment_sha256=assign_hash,
            s0_overhead_bpw=allocation.s0_overhead_bpw,
            lock_sha256=lock_cfg.lock_sha256,
            layout_version=lock_cfg.layout_version,
            m_const=lock_cfg.m_const,
            c_const=lock_cfg.c_const,
            extra_tensors={
                "coupled_w2_used_u8": rank_coupled_flag[rk],
                "beta_down_fp16": rank_beta_fp16[rk],
            },
        )
        sidecar_paths.append(written_path)
        payload_bpw_val = float(meta["payload_bpw"])
        effective_bpw_val = float(meta["effective_bpw"])
        manifest_ranks.append(
            {
                "rank": rk,
                "filename": written_path.name,
                "size_bytes": int(written_path.stat().st_size),
                "file_sha256": file_sha256(written_path),
                "tensor_sha256": json.loads(meta["tensor_sha256_json"]),
            }
        )

    manifest_body: dict[str, Any] = {
        "schema": SCHEMA_VERSION_V3,
        "display_name": DISPLAY_NAME_V2,
        "codec": CODEC_LABEL_V2,
        "variant": VARIANT_BY_MODE[resolved_bit_mode],
        "layout_version": lock_cfg.layout_version,
        "bit_mode": resolved_bit_mode,
        "m_const": f"0x{lock_cfg.m_const:08X}",
        "c_const": f"0x{lock_cfg.c_const:08X}",
        "lock_sha256": lock_cfg.lock_sha256,
        "gain": GAIN_BY_MODE[resolved_bit_mode],
        "layer": int(layer),
        "tp_size": int(tp_size),
        "geometry": {
            "model_name": geometry.model_name,
            "num_experts": int(num_e),
            "hidden_size": int(hidden),
            "intermediate_size": int(inter_full),
            "local_intermediate_size": int(local_i),
            "ring_k_stride": int(ring_k),
            "hadamard_hidden": int(h_hid),
            "hadamard_inter": int(h_int),
            "swiglu_limit": float(geometry.swiglu_limit),
        },
        "assignment_sha256": assign_hash,
        "payload_bpw": payload_bpw_val,
        "s0_bpw": float(allocation.s0_overhead_bpw),
        "effective_bpw": effective_bpw_val,
        "counts_by_matrix": counts_by_m,
        "coupled_w2_accepted_rank_experts": int(coupled_accepted_total),
        "beta_accepted_rank_experts": int(beta_accepted_total),
        "ranks": manifest_ranks,
    }
    manifest = dict(manifest_body)
    manifest["manifest_sha256"] = _canonical_json_sha256(manifest_body)
    manifest_path = out_dir / layer_manifest_filename(layer)
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    if verify_roundtrip:
        verify_layer_sidecars_roundtrip(
            out_dir,
            layer=layer,
            expected_decoded=decoded_expected,
            atol=1e-5,
        )

    return LayerEncodeOutput(
        layer=int(layer),
        output_dir=out_dir,
        sidecar_paths=tuple(sidecar_paths),
        manifest_path=manifest_path,
        manifest=manifest,
        coupled_w2_accepted_count=coupled_accepted_total,
        beta_accepted_count=beta_accepted_total,
        effective_bpw=effective_bpw_val,
        payload_bpw=payload_bpw_val,
        s0_bpw=float(allocation.s0_overhead_bpw),
        decoded_experts=decoded_expected if return_decoded else None,
    )
