"""Step-indexed MTP-D (arXiv:2603.23911) LoRA and RMSNorm adapters for TrellisMX v2 draft alignment.

Provides lightweight per-depth draft adapters across draft steps ``d = 1..7`` for DeepSeek-V4.1-Flash-1214
native MTP-7 heads and LocalSpark v4 ``GlobalKVTap`` placements (including ``pre_mtp0``).

Design invariants:
- Total adapter parameter footprint for full DeepSeek-V4.1 hidden dimension ``H = 5120`` and
  ``num_steps = 7`` stays strictly below ``15 MiB`` (default configuration: ``6.70 MiB`` in BF16,
  ``13.40 MiB`` in FP32).
- Every step-indexed LoRA down/up pair initializes ``lora_B = 0`` and every step-indexed RMSNorm
  delta initializes ``delta_weight = 0``, guaranteeing exact bit-for-bit preservation of the base
  draft model at Step-0 before post-QAD draft alignment begins.
- All step-indexed LoRA and RMSNorm weights are algebraically mergeable into base linear and norm
  weights (per-step materialization or weighted-average merge for single-weight LocalSpark v4 export).
- Checkpoint export emits LocalSpark v4 and Hyperflare compatible safetensors artifacts, folding
  optional ``GlobalKVTap`` ``head_gate`` and ``tap_gate_alpha`` scalars into the canonical 7 Flare
  ``GlobalKVTap`` tensor keys.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, safe_open, save_file

__all__ = [
    "TRELLISMX_V2_SCHEMA_VERSION",
    "TRELLISMX_V2_CODEC_LABEL",
    "DSV41_HIDDEN_SIZE",
    "DSV41_VOCAB_SIZE",
    "DEFAULT_NUM_DRAFT_STEPS",
    "MAX_ADAPTER_VRAM_MIB",
    "GLOBAL_KV_TAP_PLACEMENTS",
    "REQUIRED_GLOBAL_KV_TAP_SUFFIXES",
    "FOLDABLE_TAP_GATE_SUFFIXES",
    "FOLDABLE_HEAD_GATE_SUFFIXES",
    "GlobalKVTapPlacement",
    "MTPDAdapterConfig",
    "StepIndexedRMSNorm",
    "StepIndexedLoRA",
    "PreMTP0GlobalKVTapAdapter",
    "MTPDAdapterBank",
    "fold_global_kv_tap_state_dict",
    "validate_sha256_hex",
    "verify_draft_artifact_binding",
]

TRELLISMX_V2_SCHEMA_VERSION = "trellismx.v2.procedural-npk2.v3"
TRELLISMX_V2_CODEC_LABEL = "procedural-npk2"
DSV41_HIDDEN_SIZE = 5120
DSV41_VOCAB_SIZE = 129280
DEFAULT_NUM_DRAFT_STEPS = 7
MAX_ADAPTER_VRAM_MIB = 15.0

GlobalKVTapPlacement = Literal["pre_mtp0", "pre_mtp1_ffn", "pre_mtp2_ffn", "post_mtp2"]
GLOBAL_KV_TAP_PLACEMENTS: tuple[GlobalKVTapPlacement, ...] = (
    "pre_mtp0",
    "pre_mtp1_ffn",
    "pre_mtp2_ffn",
    "post_mtp2",
)

# Canonical 7 GlobalKVTap tensor suffixes consumed by LocalSpark v4 and Hyperflare.
REQUIRED_GLOBAL_KV_TAP_SUFFIXES: tuple[str, ...] = (
    "in_norm.weight",
    "q_down.weight",
    "q_norm.weight",
    "q_up.weight",
    "attn_sink",
    "o_down.weight",
    "o_up.weight",
)

FOLDABLE_TAP_GATE_SUFFIXES: tuple[str, ...] = (
    "tap_gate_alpha",
    "res_gate",
    "gate_alpha",
    "alpha",
)
FOLDABLE_HEAD_GATE_SUFFIXES: tuple[str, ...] = ("head_gate",)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = dtype.strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype={dtype!r}; expected one of {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


def _validate_step_index(step: int, num_steps: int) -> int:
    if isinstance(step, bool) or not isinstance(step, int):
        raise TypeError(f"Draft step must be a 1-indexed int, got {type(step).__name__}")
    if step < 1 or step > num_steps:
        raise ValueError(f"Draft step must lie in [1, {num_steps}], got {step}")
    return step - 1


def _validate_step_tensor(step_indices: torch.Tensor, num_steps: int, leading_shape: tuple[int, ...]) -> torch.Tensor:
    if step_indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"step_indices must have an integer dtype, got {step_indices.dtype}")
    if tuple(step_indices.shape) != leading_shape:
        raise ValueError(
            f"step_indices shape {tuple(step_indices.shape)} must match input leading shape {leading_shape}"
        )
    idx0 = step_indices.to(dtype=torch.long) - 1
    if idx0.numel() > 0:
        min_v = int(idx0.min().item())
        max_v = int(idx0.max().item())
        if min_v < 0 or max_v >= num_steps:
            raise ValueError(
                f"step_indices must contain 1-indexed steps in [1, {num_steps}], "
                f"got range [{min_v + 1}, {max_v + 1}]"
            )
    return idx0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_sha256_hex(digest: str, *, field_name: str) -> str:
    """Validate and normalize a 64-character hexadecimal SHA-256 digest."""
    if not isinstance(digest, str):
        raise TypeError(f"{field_name} must be a 64-char hex SHA-256 string, got {type(digest).__name__}")
    norm = digest.strip().lower()
    if len(norm) != 64 or any(c not in "0123456789abcdef" for c in norm):
        raise ValueError(f"{field_name} must be a valid 64-char hex SHA-256 digest, got {digest!r}")
    return norm


def verify_draft_artifact_binding(
    ckpt_dir: str | Path,
    *,
    student_artifact_sha256: str,
    codec_lock_sha256: str,
    strict: bool = True,
) -> bool:
    """Verify that an exported MTP-D draft checkpoint matches the active post-QAD student and codec lock."""
    exp_student = validate_sha256_hex(student_artifact_sha256, field_name="student_artifact_sha256")
    exp_codec = validate_sha256_hex(codec_lock_sha256, field_name="codec_lock_sha256")

    path = Path(ckpt_dir)
    manifest_path = path / "mtp_d_manifest.json"
    adapters_path = path / "mtp_d_adapters.safetensors"
    if not manifest_path.is_file() or not adapters_path.is_file():
        if strict:
            raise FileNotFoundError(f"Incomplete MTP-D checkpoint under {path}")
        return False

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    man_student = manifest.get("student_artifact_sha256")
    man_codec = manifest.get("codec_lock_sha256")
    with safe_open(str(adapters_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    meta_student = meta.get("student_artifact_sha256")
    meta_codec = meta.get("codec_lock_sha256")

    mismatches: list[str] = []
    if man_student != exp_student or meta_student != exp_student:
        mismatches.append(
            f"student_artifact_sha256 mismatch (expected={exp_student}, manifest={man_student}, header={meta_student})"
        )
    if man_codec != exp_codec or meta_codec != exp_codec:
        mismatches.append(
            f"codec_lock_sha256 mismatch (expected={exp_codec}, manifest={man_codec}, header={meta_codec})"
        )
    if mismatches:
        if strict:
            raise ValueError(f"Stale or mismatched MTP-D draft checkpoint at {path}: {'; '.join(mismatches)}")
        return False
    return True


@dataclass(frozen=True)
class MTPDAdapterConfig:
    """Configuration for step-indexed MTP-D LoRA and RMSNorm draft adapters."""

    hidden_size: int = DSV41_HIDDEN_SIZE
    num_steps: int = DEFAULT_NUM_DRAFT_STEPS
    hidden_lora_rank: int = 32
    hidden_lora_alpha: float = 64.0
    tap_lora_rank: int = 16
    tap_lora_alpha: float = 32.0
    enable_pre_mtp0_tap_adapter: bool = True
    tap_placement: GlobalKVTapPlacement = "pre_mtp0"
    tap_stage_idx: int = 0
    norm_eps: float = 1e-20
    dtype: str = "bfloat16"
    max_vram_mib: float = MAX_ADAPTER_VRAM_MIB
    base_model_name: str = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {self.hidden_size}")
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")
        if self.hidden_lora_rank < 1:
            raise ValueError(f"hidden_lora_rank must be >= 1, got {self.hidden_lora_rank}")
        if self.hidden_lora_alpha <= 0.0:
            raise ValueError(f"hidden_lora_alpha must be > 0, got {self.hidden_lora_alpha}")
        if self.enable_pre_mtp0_tap_adapter:
            if self.tap_lora_rank < 1:
                raise ValueError(f"tap_lora_rank must be >= 1, got {self.tap_lora_rank}")
            if self.tap_lora_alpha <= 0.0:
                raise ValueError(f"tap_lora_alpha must be > 0, got {self.tap_lora_alpha}")
        if self.tap_placement not in GLOBAL_KV_TAP_PLACEMENTS:
            raise ValueError(
                f"Unsupported tap_placement={self.tap_placement!r}; expected one of {GLOBAL_KV_TAP_PLACEMENTS}"
            )
        if self.tap_stage_idx < 0:
            raise ValueError(f"tap_stage_idx must be >= 0, got {self.tap_stage_idx}")
        if self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be > 0, got {self.norm_eps}")
        if self.max_vram_mib <= 0.0:
            raise ValueError(f"max_vram_mib must be > 0, got {self.max_vram_mib}")
        _resolve_dtype(self.dtype)

    @property
    def torch_dtype(self) -> torch.dtype:
        return _resolve_dtype(self.dtype)


class StepIndexedRMSNorm(nn.Module):
    """Step-indexed residual RMSNorm adapter across draft depths ``d = 1..num_steps``.

    Stores a zero-initialized per-step weight delta ``delta_weight[d - 1]`` of shape
    ``[num_steps, dim]``. When applied with a base RMSNorm weight ``w_base`` (or default unit
    vector ``1``), the effective scale is ``w_eff = w_base + delta_weight[d - 1]``, so Step-0
    reproduces base RMSNorm identically and every step weight merges additively into ``w_base``.
    """

    def __init__(
        self,
        dim: int,
        num_steps: int = DEFAULT_NUM_DRAFT_STEPS,
        *,
        eps: float = 1e-20,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        self.dim = int(dim)
        self.num_steps = int(num_steps)
        self.eps = float(eps)
        self.delta_weight = nn.Parameter(
            torch.zeros((self.num_steps, self.dim), dtype=dtype, device=device)
        )

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.delta_weight.zero_()

    def effective_weight(
        self,
        step: int,
        base_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return FP32 merged RMSNorm scale vector ``[dim]`` for 1-indexed draft step ``step``."""
        idx0 = _validate_step_index(step, self.num_steps)
        delta = self.delta_weight[idx0].float()
        if base_weight is None:
            return torch.ones_like(delta) + delta
        if base_weight.shape != (self.dim,):
            raise ValueError(f"Expected base_weight shape ({self.dim},), got {tuple(base_weight.shape)}")
        return base_weight.to(device=delta.device, dtype=torch.float32) + delta

    @torch.no_grad()
    def merge_into_base_weight(
        self,
        base_weight: torch.Tensor,
        step: int | None = None,
        step_weights: Sequence[float] | None = None,
    ) -> torch.Tensor:
        """Merge step-indexed RMSNorm delta into ``base_weight`` (single step or weighted average)."""
        if base_weight.shape != (self.dim,):
            raise ValueError(f"Expected base_weight shape ({self.dim},), got {tuple(base_weight.shape)}")
        base_fp32 = base_weight.detach().float()
        if step is not None:
            idx0 = _validate_step_index(step, self.num_steps)
            merged = base_fp32 + self.delta_weight[idx0].detach().to(device=base_fp32.device, dtype=torch.float32)
            return merged.to(dtype=base_weight.dtype)
        if step_weights is None:
            w = torch.full((self.num_steps,), 1.0 / self.num_steps, device=base_fp32.device, dtype=torch.float32)
        else:
            if len(step_weights) != self.num_steps:
                raise ValueError(f"Expected {self.num_steps} step_weights, got {len(step_weights)}")
            w = torch.tensor(step_weights, device=base_fp32.device, dtype=torch.float32)
            w_sum = float(w.sum().item())
            if w_sum <= 0.0:
                raise ValueError("step_weights must have positive sum")
            w = w / w_sum
        delta_avg = (self.delta_weight.detach().to(device=base_fp32.device, dtype=torch.float32) * w.unsqueeze(-1)).sum(0)
        return (base_fp32 + delta_avg).to(dtype=base_weight.dtype)

    def forward(
        self,
        x: torch.Tensor,
        step: int | torch.Tensor,
        *,
        base_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply step-indexed RMSNorm along the last dimension of ``x``."""
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {x.shape[-1]}")
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = x_fp32 * inv_rms

        if isinstance(step, int):
            w_eff = self.effective_weight(step, base_weight=base_weight).to(device=x.device, dtype=torch.float32)
            out = normed * w_eff
        else:
            idx0 = _validate_step_tensor(step, self.num_steps, tuple(x.shape[:-1])).to(device=self.delta_weight.device)
            delta = F.embedding(idx0, self.delta_weight.float()).to(device=x.device)
            if base_weight is None:
                w_eff = 1.0 + delta
            else:
                if base_weight.shape != (self.dim,):
                    raise ValueError(f"Expected base_weight shape ({self.dim},), got {tuple(base_weight.shape)}")
                w_eff = base_weight.to(device=x.device, dtype=torch.float32) + delta
            out = normed * w_eff
        return out.to(dtype=x.dtype)


class StepIndexedLoRA(nn.Module):
    """Step-indexed low-rank LoRA projection across draft depths ``d = 1..num_steps``.

    Computes ``delta(x, d) = (alpha / rank) * (x @ A_d^T @ B_d^T)`` with ``lora_B`` initialized to
    exact zero so ``delta(x, d) == 0`` for all ``d`` at Step-0. Supports both single-step calls
    (``step: int``) and vectorized per-position mixed-step batches (``step: Tensor``).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        num_steps: int = DEFAULT_NUM_DRAFT_STEPS,
        *,
        alpha: float | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError(f"in_features and out_features must be >= 1, got ({in_features}, {out_features})")
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.num_steps = int(num_steps)
        self.alpha = float(2 * rank if alpha is None else alpha)
        self.scaling = self.alpha / float(self.rank)

        self.lora_A = nn.Parameter(
            torch.empty((self.num_steps, self.rank, self.in_features), dtype=dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.num_steps, self.out_features, self.rank), dtype=dtype, device=device)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            bound = 1.0 / math.sqrt(self.in_features)
            for s in range(self.num_steps):
                nn.init.kaiming_uniform_(self.lora_A[s], a=math.sqrt(5.0))
                self.lora_A[s].clamp_(-3.0 * bound, 3.0 * bound)
            self.lora_B.zero_()

    def delta_weight(self, step: int) -> torch.Tensor:
        """Materialize FP32 weight delta ``[out_features, in_features]`` for 1-indexed draft step ``step``."""
        idx0 = _validate_step_index(step, self.num_steps)
        a = self.lora_A[idx0].float()
        b = self.lora_B[idx0].float()
        return (self.scaling * (b @ a)).contiguous()

    @torch.no_grad()
    def merge_into_weight(
        self,
        base_weight: torch.Tensor,
        step: int | None = None,
        step_weights: Sequence[float] | None = None,
    ) -> torch.Tensor:
        """Merge step-indexed LoRA delta into a ``[out_features, in_features]`` base weight tensor."""
        expected = (self.out_features, self.in_features)
        if tuple(base_weight.shape) != expected:
            raise ValueError(f"Expected base_weight shape {expected}, got {tuple(base_weight.shape)}")
        base_fp32 = base_weight.detach().float()
        if step is not None:
            delta = self.delta_weight(step).to(device=base_fp32.device)
            return (base_fp32 + delta).to(dtype=base_weight.dtype)

        if step_weights is None:
            w = [1.0 / self.num_steps] * self.num_steps
        else:
            if len(step_weights) != self.num_steps:
                raise ValueError(f"Expected {self.num_steps} step_weights, got {len(step_weights)}")
            w_sum = sum(float(v) for v in step_weights)
            if w_sum <= 0.0:
                raise ValueError("step_weights must have positive sum")
            w = [float(v) / w_sum for v in step_weights]

        acc = torch.zeros_like(base_fp32)
        for s_idx in range(1, self.num_steps + 1):
            acc = acc + w[s_idx - 1] * self.delta_weight(s_idx).to(device=base_fp32.device)
        return (base_fp32 + acc).to(dtype=base_weight.dtype)

    def forward(self, x: torch.Tensor, step: int | torch.Tensor) -> torch.Tensor:
        """Compute low-rank residual update for 1-indexed draft step ``step``."""
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last dim {self.in_features}, got {x.shape[-1]}")

        if isinstance(step, int):
            idx0 = _validate_step_index(step, self.num_steps)
            a = self.lora_A[idx0].to(device=x.device, dtype=x.dtype)
            b = self.lora_B[idx0].to(device=x.device, dtype=x.dtype)
            low = F.linear(x, a)
            out = F.linear(low, b)
            return out * self.scaling

        leading = tuple(x.shape[:-1])
        idx0 = _validate_step_tensor(step, self.num_steps, leading).to(device=x.device)
        x_flat = x.reshape(-1, self.in_features)
        idx_flat = idx0.reshape(-1)
        out_flat = torch.zeros((x_flat.shape[0], self.out_features), dtype=x.dtype, device=x.device)
        for s in range(self.num_steps):
            sel = idx_flat == s
            if not bool(sel.any().item()):
                continue
            a = self.lora_A[s].to(device=x.device, dtype=x.dtype)
            b = self.lora_B[s].to(device=x.device, dtype=x.dtype)
            low = F.linear(x_flat[sel], a)
            out_flat[sel] = F.linear(low, b) * self.scaling
        return out_flat.reshape(*leading, self.out_features)


class PreMTP0GlobalKVTapAdapter(nn.Module):
    """Step-indexed MTP-D adapter bound to LocalSpark v4's ``pre_mtp0`` GlobalKVTap placement.

    Modulates the pre-MTP0 hidden stream (and optional ``GlobalKVTap`` cross-attention delta) with
    a step-indexed RMSNorm and zero-initialized LoRA residual branch:

        y = h_in + tap_delta + LoRA_d(StepRMSNorm_d(h_in + tap_delta))

    At Step-0 (``lora_B == 0``), the adapter returns ``h_in + tap_delta`` identically so existing
    GlobalKVTap and MTP-0 behavior is preserved with zero drift.
    """

    def __init__(
        self,
        hidden_size: int = DSV41_HIDDEN_SIZE,
        num_steps: int = DEFAULT_NUM_DRAFT_STEPS,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        norm_eps: float = 1e-20,
        placement: GlobalKVTapPlacement = "pre_mtp0",
        stage_idx: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if placement not in GLOBAL_KV_TAP_PLACEMENTS:
            raise ValueError(f"Unsupported placement={placement!r}; expected one of {GLOBAL_KV_TAP_PLACEMENTS}")
        self.hidden_size = int(hidden_size)
        self.num_steps = int(num_steps)
        self.placement: GlobalKVTapPlacement = placement
        self.stage_idx = int(stage_idx)
        self.norm = StepIndexedRMSNorm(hidden_size, num_steps, eps=norm_eps, dtype=dtype, device=device)
        self.lora = StepIndexedLoRA(
            hidden_size,
            hidden_size,
            rank,
            num_steps,
            alpha=alpha,
            dtype=dtype,
            device=device,
        )

    def forward(
        self,
        h_in: torch.Tensor,
        step: int | torch.Tensor,
        *,
        tap_delta: torch.Tensor | None = None,
        base_in_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        combined = h_in if tap_delta is None else (h_in + tap_delta.to(dtype=h_in.dtype))
        normed = self.norm(combined, step, base_weight=base_in_norm_weight)
        delta = self.lora(normed, step)
        return combined + delta


def fold_global_kv_tap_state_dict(
    tap_state: Mapping[str, torch.Tensor],
    *,
    prefix: str = "mtp.0.global_kv_tap",
    num_heads: int = 16,
    head_dim: int = 512,
    out_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Fold training-only GlobalKVTap gates into the canonical 7 Flare/LocalSpark v4 tensor keys.

    Matches LocalSpark v4 ``merge_stage1_mtp.py`` algebra:
    - ``head_gate`` folds multiplicatively per head into ``o_down.weight`` in FP32.
    - ``tap_gate_alpha`` (or ``res_gate`` / ``gate_alpha`` / ``alpha``) folds via ``tanh(alpha)``
      into ``o_up.weight`` in FP32.
    - All 7 required canonical keys are validated and emitted with ``prefix``.
    """
    norm_map: dict[str, torch.Tensor] = {}
    for raw_k, tensor in tap_state.items():
        if ".global_kv_tap." in raw_k:
            suffix = raw_k.split(".global_kv_tap.", 1)[1]
        elif raw_k.startswith(f"{prefix}."):
            suffix = raw_k[len(prefix) + 1 :]
        else:
            suffix = raw_k
        norm_map[suffix] = tensor.detach().cpu()

    missing = [s for s in REQUIRED_GLOBAL_KV_TAP_SUFFIXES if s not in norm_map]
    if missing:
        raise KeyError(f"GlobalKVTap state dict missing required keys: {missing}")

    o_down = norm_map["o_down.weight"].float()
    for hg_key in FOLDABLE_HEAD_GATE_SUFFIXES:
        if hg_key in norm_map:
            hg = norm_map[hg_key].float()
            if hg.numel() != num_heads:
                raise ValueError(f"Expected {hg_key} numel={num_heads}, got {hg.numel()}")
            o_rank = int(o_down.shape[0])
            o_down = (o_down.view(o_rank, num_heads, head_dim) * hg.view(1, num_heads, 1)).reshape_as(o_down)
            break

    o_up = norm_map["o_up.weight"].float()
    for tg_key in FOLDABLE_TAP_GATE_SUFFIXES:
        if tg_key in norm_map:
            alpha = norm_map[tg_key].float()
            o_up = o_up * torch.tanh(alpha)
            break

    exported: dict[str, torch.Tensor] = {}
    for suffix in REQUIRED_GLOBAL_KV_TAP_SUFFIXES:
        if suffix == "o_down.weight":
            t = o_down.to(dtype=out_dtype).contiguous()
        elif suffix == "o_up.weight":
            t = o_up.to(dtype=out_dtype).contiguous()
        elif suffix in ("in_norm.weight", "q_norm.weight", "attn_sink"):
            t = norm_map[suffix].float().contiguous()
        else:
            t = norm_map[suffix].to(dtype=out_dtype).contiguous()
        exported[f"{prefix}.{suffix}"] = t
    return exported


class MTPDAdapterBank(nn.Module):
    """Unified step-indexed MTP-D adapter bank for draft depths ``d = 1..7``.

    Combines:
    1. Optional ``pre_mtp0`` GlobalKVTap step-indexed RMSNorm + LoRA adapter
       (``PreMTP0GlobalKVTapAdapter``) placed before native DS41 ``mtp.0``.
    2. Step-indexed MTP hidden RMSNorm + LoRA residual adapter applied to the MTP draft hidden
       representation prior to the frozen quantized target LM head.

    All adapters initialize to exact zero residual delta at Step-0 and stay strictly under
    ``15 MiB`` total VRAM for full DeepSeek-V4.1 ``H = 5120, K = 7``.
    """

    def __init__(
        self,
        cfg: MTPDAdapterConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else MTPDAdapterConfig()
        dtype = self.cfg.torch_dtype

        if self.cfg.enable_pre_mtp0_tap_adapter:
            self.pre_mtp0_tap: PreMTP0GlobalKVTapAdapter | None = PreMTP0GlobalKVTapAdapter(
                hidden_size=self.cfg.hidden_size,
                num_steps=self.cfg.num_steps,
                rank=self.cfg.tap_lora_rank,
                alpha=self.cfg.tap_lora_alpha,
                norm_eps=self.cfg.norm_eps,
                placement=self.cfg.tap_placement,
                stage_idx=self.cfg.tap_stage_idx,
                dtype=dtype,
                device=device,
            )
        else:
            self.pre_mtp0_tap = None

        self.mtp_hidden_norm = StepIndexedRMSNorm(
            dim=self.cfg.hidden_size,
            num_steps=self.cfg.num_steps,
            eps=self.cfg.norm_eps,
            dtype=dtype,
            device=device,
        )
        self.mtp_hidden_lora = StepIndexedLoRA(
            in_features=self.cfg.hidden_size,
            out_features=self.cfg.hidden_size,
            rank=self.cfg.hidden_lora_rank,
            num_steps=self.cfg.num_steps,
            alpha=self.cfg.hidden_lora_alpha,
            dtype=dtype,
            device=device,
        )

    def apply_pre_mtp0(
        self,
        h_in: torch.Tensor,
        step: int | torch.Tensor,
        *,
        tap_delta: torch.Tensor | None = None,
        base_in_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the ``pre_mtp0`` step-indexed GlobalKVTap bridge adapter."""
        if self.pre_mtp0_tap is None:
            return h_in if tap_delta is None else (h_in + tap_delta.to(dtype=h_in.dtype))
        return self.pre_mtp0_tap(
            h_in,
            step,
            tap_delta=tap_delta,
            base_in_norm_weight=base_in_norm_weight,
        )

    def apply_mtp_hidden(
        self,
        h_mtp: torch.Tensor,
        step: int | torch.Tensor,
        *,
        base_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply step-indexed MTP-D RMSNorm + zero-init LoRA residual to draft hidden states."""
        normed = self.mtp_hidden_norm(h_mtp, step, base_weight=base_norm_weight)
        delta = self.mtp_hidden_lora(normed, step)
        return h_mtp + delta

    def forward(
        self,
        h_mtp: torch.Tensor,
        step: int | torch.Tensor,
        *,
        tap_delta: torch.Tensor | None = None,
        apply_pre_mtp0: bool = False,
        base_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply step-indexed MTP-D adapters (optionally including ``pre_mtp0`` tap bridge)."""
        h = h_mtp
        if apply_pre_mtp0:
            h = self.apply_pre_mtp0(h, step, tap_delta=tap_delta)
        return self.apply_mtp_hidden(h, step, base_norm_weight=base_norm_weight)

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def vram_bytes(self, dtype_override: torch.dtype | None = None) -> int:
        """Exact adapter byte footprint across all parameters and persistent buffers."""
        total = 0
        for p in self.parameters():
            elem_bytes = p.element_size() if dtype_override is None else torch.empty((), dtype=dtype_override).element_size()
            total += p.numel() * elem_bytes
        for b in self.buffers():
            elem_bytes = b.element_size() if dtype_override is None else torch.empty((), dtype=dtype_override).element_size()
            total += b.numel() * elem_bytes
        return total

    def vram_mib(self, dtype_override: torch.dtype | None = None) -> float:
        return self.vram_bytes(dtype_override=dtype_override) / float(1024 * 1024)

    def assert_vram_budget(self, max_mib: float | None = None) -> float:
        """Assert that adapter VRAM footprint stays strictly below ``max_mib`` (default ``15 MiB``)."""
        limit = float(self.cfg.max_vram_mib if max_mib is None else max_mib)
        actual = self.vram_mib()
        if actual >= limit:
            raise ValueError(
                f"MTP-D adapter VRAM footprint {actual:.4f} MiB exceeds budget {limit:.4f} MiB "
                f"(params={self.total_parameters()}, dtype={self.cfg.dtype})"
            )
        return actual

    def parameter_summary(self) -> dict[str, Any]:
        breakdown: dict[str, dict[str, Any]] = {}
        for name, p in self.named_parameters():
            breakdown[name] = {
                "shape": list(p.shape),
                "dtype": str(p.dtype),
                "numel": int(p.numel()),
                "bytes": int(p.numel() * p.element_size()),
            }
        return {
            "schema_version": TRELLISMX_V2_SCHEMA_VERSION,
            "codec": TRELLISMX_V2_CODEC_LABEL,
            "hidden_size": self.cfg.hidden_size,
            "num_steps": self.cfg.num_steps,
            "tap_placement": self.cfg.tap_placement,
            "total_parameters": self.total_parameters(),
            "vram_bytes": self.vram_bytes(),
            "vram_mib": self.vram_mib(),
            "vram_mib_bf16": self.vram_mib(dtype_override=torch.bfloat16),
            "vram_mib_fp32": self.vram_mib(dtype_override=torch.float32),
            "budget_mib": self.cfg.max_vram_mib,
            "within_budget": self.vram_mib() < self.cfg.max_vram_mib,
            "tensors": breakdown,
        }

    def is_zero_initialized(self) -> bool:
        """Verify Step-0 identity invariant: every ``lora_B`` and ``delta_weight`` is exact zero."""
        if not bool(torch.all(self.mtp_hidden_lora.lora_B == 0).item()):
            return False
        if not bool(torch.all(self.mtp_hidden_norm.delta_weight == 0).item()):
            return False
        if self.pre_mtp0_tap is not None:
            if not bool(torch.all(self.pre_mtp0_tap.lora.lora_B == 0).item()):
                return False
            if not bool(torch.all(self.pre_mtp0_tap.norm.delta_weight == 0).item()):
                return False
        return True

    @torch.no_grad()
    def merge_step_weights(
        self,
        base_hidden_weight: torch.Tensor,
        step: int,
        *,
        base_norm_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Materialize merged weights for a specific 1-indexed draft step ``d``."""
        merged: dict[str, torch.Tensor] = {
            "mtp_hidden.weight": self.mtp_hidden_lora.merge_into_weight(base_hidden_weight, step=step),
        }
        if base_norm_weight is not None:
            merged["mtp_hidden.norm.weight"] = self.mtp_hidden_norm.merge_into_base_weight(
                base_norm_weight, step=step
            )
        return merged

    @torch.no_grad()
    def export_localspark_v4_checkpoint(
        self,
        output_dir: str | Path,
        *,
        student_artifact_sha256: str,
        codec_lock_sha256: str,
        global_kv_tap_state: Mapping[str, torch.Tensor] | None = None,
        extra_heads_state: Mapping[str, torch.Tensor] | None = None,
        step_merge_weights: Sequence[float] | None = None,
        metadata: Mapping[str, str] | None = None,
        global_kv_tap_num_heads: int = 16,
        global_kv_tap_head_dim: int = 512,
    ) -> dict[str, Any]:
        """Export step-indexed MTP-D adapters and LocalSpark v4 compatible checkpoint artifacts.

        Requires and embeds ``student_artifact_sha256`` and ``codec_lock_sha256`` in both
        ``mtp_d_manifest.json`` and safetensors headers so any post-QAD target re-export or
        scale-table (``s0``) change invalidates stale drafts automatically.

        Writes:
        - ``mtp_d_adapters.safetensors``: exact per-step ``d = 1..num_steps`` LoRA + RMSNorm tensors.
        - ``adapter_model.safetensors`` & ``adapter_config.json``: PEFT/LocalSpark v4 compatible
          key layout (``base_model.model.mtp.*``) for downstream tooling.
        - ``stage1_heads.safetensors`` (when ``global_kv_tap_state`` or ``extra_heads_state`` is
          provided): canonical folded 7-key ``GlobalKVTap`` and optional Markov/Confidence heads.
        - ``mtp_d_manifest.json``: exact shapes, dtypes, SHA-256 digests, student/codec hash
          bindings, and VRAM accounting.
        """
        student_sha = validate_sha256_hex(student_artifact_sha256, field_name="student_artifact_sha256")
        codec_sha = validate_sha256_hex(codec_lock_sha256, field_name="codec_lock_sha256")

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        self.assert_vram_budget()

        raw_state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        st_meta: dict[str, str] = {
            "schema_version": TRELLISMX_V2_SCHEMA_VERSION,
            "codec": TRELLISMX_V2_CODEC_LABEL,
            "adapter_type": "mtp_d_step_indexed",
            "tap_placement": self.cfg.tap_placement,
            "tap_stage_idx": str(self.cfg.tap_stage_idx),
            "num_steps": str(self.cfg.num_steps),
            "hidden_size": str(self.cfg.hidden_size),
            "vram_mib": f"{self.vram_mib():.6f}",
            "student_artifact_sha256": student_sha,
            "codec_lock_sha256": codec_sha,
        }
        if metadata:
            for k, v in metadata.items():
                st_meta[str(k)] = str(v)

        mtp_d_file = out_path / "mtp_d_adapters.safetensors"
        save_file(raw_state, str(mtp_d_file), metadata=st_meta)

        # Emit LocalSpark v4 PEFT-compatible step-indexed adapter_model.safetensors + adapter_config.json.
        peft_state: dict[str, torch.Tensor] = {}
        for s_idx in range(self.cfg.num_steps):
            step_num = s_idx + 1
            peft_state[f"base_model.model.mtp.step_{step_num}.hidden_proj.lora_A.weight"] = (
                self.mtp_hidden_lora.lora_A[s_idx].detach().cpu().clone().contiguous()
            )
            peft_state[f"base_model.model.mtp.step_{step_num}.hidden_proj.lora_B.weight"] = (
                self.mtp_hidden_lora.lora_B[s_idx].detach().cpu().clone().contiguous()
            )
            peft_state[f"base_model.model.mtp.step_{step_num}.hidden_norm.delta_weight"] = (
                self.mtp_hidden_norm.delta_weight[s_idx].detach().cpu().clone().contiguous()
            )
            if self.pre_mtp0_tap is not None:
                tap_pfx = f"base_model.model.mtp.{self.cfg.tap_stage_idx}.global_kv_tap.step_{step_num}"
                peft_state[f"{tap_pfx}.bridge.lora_A.weight"] = (
                    self.pre_mtp0_tap.lora.lora_A[s_idx].detach().cpu().clone().contiguous()
                )
                peft_state[f"{tap_pfx}.bridge.lora_B.weight"] = (
                    self.pre_mtp0_tap.lora.lora_B[s_idx].detach().cpu().clone().contiguous()
                )
                peft_state[f"{tap_pfx}.in_norm.delta_weight"] = (
                    self.pre_mtp0_tap.norm.delta_weight[s_idx].detach().cpu().clone().contiguous()
                )

        # Also emit step-averaged canonical LoRA keys if downstream LocalSpark v4 merge is used.
        if step_merge_weights is None:
            w = torch.full((self.cfg.num_steps,), 1.0 / self.cfg.num_steps, dtype=torch.float32)
        else:
            if len(step_merge_weights) != self.cfg.num_steps:
                raise ValueError(
                    f"Expected {self.cfg.num_steps} step_merge_weights, got {len(step_merge_weights)}"
                )
            w = torch.tensor(step_merge_weights, dtype=torch.float32)
            w = w / w.sum().clamp_min(1e-12)

        # Exact step-0 key compatibility (step 1 is primary anchor for single-step fallback).
        peft_state["base_model.model.mtp.0.main_proj.lora_A.weight"] = (
            self.mtp_hidden_lora.lora_A[0].detach().cpu().clone().contiguous()
        )
        peft_state["base_model.model.mtp.0.main_proj.lora_B.weight"] = (
            self.mtp_hidden_lora.lora_B[0].detach().cpu().clone().contiguous()
        )

        adapter_model_file = out_path / "adapter_model.safetensors"
        save_file(peft_state, str(adapter_model_file), metadata=st_meta)

        adapter_cfg: dict[str, Any] = {
            "base_model_name_or_path": self.cfg.base_model_name,
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.cfg.hidden_lora_rank,
            "lora_alpha": self.cfg.hidden_lora_alpha,
            "target_modules": ["hidden_proj", "global_kv_tap.bridge"] if self.pre_mtp0_tap is not None else ["hidden_proj"],
            "bias": "none",
            "lora_dropout": 0.0,
            "use_rslora": False,
            "use_dora": False,
            "fan_in_fan_out": False,
            "inference_mode": True,
            "trellismx_v2_schema": TRELLISMX_V2_SCHEMA_VERSION,
            "codec": TRELLISMX_V2_CODEC_LABEL,
            "student_artifact_sha256": student_sha,
            "codec_lock_sha256": codec_sha,
            "mtp_d_num_steps": self.cfg.num_steps,
            "tap_placement": self.cfg.tap_placement,
            "tap_stage_idx": self.cfg.tap_stage_idx,
            "tap_lora_rank": self.cfg.tap_lora_rank if self.pre_mtp0_tap is not None else 0,
            "tap_lora_alpha": self.cfg.tap_lora_alpha if self.pre_mtp0_tap is not None else 0.0,
            "step_merge_weights": [float(v) for v in w.tolist()],
        }
        adapter_cfg_file = out_path / "adapter_config.json"
        adapter_cfg_file.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")

        heads_out: dict[str, torch.Tensor] = {}
        if global_kv_tap_state is not None:
            tap_prefix = f"mtp.{self.cfg.tap_stage_idx}.global_kv_tap"
            folded = fold_global_kv_tap_state_dict(
                global_kv_tap_state,
                prefix=tap_prefix,
                num_heads=global_kv_tap_num_heads,
                head_dim=global_kv_tap_head_dim,
                out_dtype=self.cfg.torch_dtype,
            )
            heads_out.update(folded)
        if extra_heads_state is not None:
            for k, v in extra_heads_state.items():
                heads_out[k] = v.detach().cpu().contiguous()

        stage1_heads_file: Path | None = None
        if heads_out:
            stage1_heads_file = out_path / "stage1_heads.safetensors"
            save_file(heads_out, str(stage1_heads_file), metadata=st_meta)

        manifest: dict[str, Any] = {
            "schema_version": TRELLISMX_V2_SCHEMA_VERSION,
            "codec": TRELLISMX_V2_CODEC_LABEL,
            "student_artifact_sha256": student_sha,
            "codec_lock_sha256": codec_sha,
            "config": asdict(self.cfg),
            "summary": self.parameter_summary(),
            "files": {
                "mtp_d_adapters.safetensors": {
                    "sha256": _sha256_file(mtp_d_file),
                    "bytes": mtp_d_file.stat().st_size,
                },
                "adapter_model.safetensors": {
                    "sha256": _sha256_file(adapter_model_file),
                    "bytes": adapter_model_file.stat().st_size,
                },
                "adapter_config.json": {
                    "sha256": _sha256_file(adapter_cfg_file),
                    "bytes": adapter_cfg_file.stat().st_size,
                },
            },
        }
        if stage1_heads_file is not None:
            manifest["files"]["stage1_heads.safetensors"] = {
                "sha256": _sha256_file(stage1_heads_file),
                "bytes": stage1_heads_file.stat().st_size,
            }

        manifest_file = out_path / "mtp_d_manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    @classmethod
    def load_localspark_v4_checkpoint(
        cls,
        ckpt_dir: str | Path,
        *,
        expected_student_artifact_sha256: str | None = None,
        expected_codec_lock_sha256: str | None = None,
        device: torch.device | str | None = None,
    ) -> "MTPDAdapterBank":
        """Load an exported ``MTPDAdapterBank`` checkpoint and validate schema + artifact hash bindings."""
        path = Path(ckpt_dir)
        manifest_path = path / "mtp_d_manifest.json"
        adapters_path = path / "mtp_d_adapters.safetensors"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        if not adapters_path.is_file():
            raise FileNotFoundError(f"Missing adapter weights: {adapters_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        man_student = validate_sha256_hex(
            manifest.get("student_artifact_sha256", ""), field_name="manifest.student_artifact_sha256"
        )
        man_codec = validate_sha256_hex(
            manifest.get("codec_lock_sha256", ""), field_name="manifest.codec_lock_sha256"
        )
        cfg = MTPDAdapterConfig(**manifest["config"])
        bank = cls(cfg=cfg, device=device)

        with safe_open(str(adapters_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("schema_version") != TRELLISMX_V2_SCHEMA_VERSION:
                raise ValueError(
                    f"Checkpoint schema mismatch: expected {TRELLISMX_V2_SCHEMA_VERSION!r}, "
                    f"got {meta.get('schema_version')!r}"
                )
            if meta.get("student_artifact_sha256") != man_student or meta.get("codec_lock_sha256") != man_codec:
                raise ValueError(
                    "Inconsistent student_artifact_sha256 / codec_lock_sha256 between manifest and safetensors header"
                )

        if expected_student_artifact_sha256 is not None or expected_codec_lock_sha256 is not None:
            verify_draft_artifact_binding(
                path,
                student_artifact_sha256=(
                    man_student if expected_student_artifact_sha256 is None else expected_student_artifact_sha256
                ),
                codec_lock_sha256=(
                    man_codec if expected_codec_lock_sha256 is None else expected_codec_lock_sha256
                ),
                strict=True,
            )

        state = load_file(str(adapters_path), device="cpu")
        bank.load_state_dict(state, strict=True)
        if device is not None:
            bank.to(device=device)
        return bank
