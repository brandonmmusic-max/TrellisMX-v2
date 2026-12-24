"""Host-RAM Dual-Trellis Engram v2 correction sidecar for TrellisMX v2.

Provides an optional mid/late-depth n-gram residual sidecar whose embedding tables
reside exclusively in pinned host RAM (0 bytes of GPU VRAM), paired with tiny
per-layer GPU projections, multi-group context gating, long-context positional
modulation for ``pos > 1024`` copy/symbol error recovery, and sparse bucket-only
host gradient updates for Wave-1 and Wave-2 quantization-aware distillation.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

DEFAULT_PRIME_BUCKETS: int = 1_048_573
DEFAULT_ENGRAM_LAYERS: tuple[int, ...] = (14, 24, 34)
SIDECAR_SCHEMA_VERSION: str = "trellismx.v2.engram-v2.v1"
CODEC_MACHINE_LABEL: str = "procedural-npk2"

_MASK63: int = (1 << 63) - 1
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)


def is_prime(n: int) -> bool:
    """Return True if ``n`` is a prime integer."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def distinct_primes_at_or_below(limit: int, count: int) -> list[int]:
    """Return ``count`` strictly distinct odd primes <= ``limit`` in descending order."""
    if count <= 0:
        return []
    cand = max(3, int(limit))
    if cand % 2 == 0:
        cand -= 1
    primes: list[int] = []
    while len(primes) < count and cand >= 3:
        if is_prime(cand):
            primes.append(cand)
        cand -= 2
    if len(primes) < count:
        raise ValueError(
            f"unable to find {count} distinct odd primes at or below {limit}"
        )
    return primes


def _quantize_fp8_per_row(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D CPU embedding table to FP8 E4M3 with per-row FP32 scales."""
    w = weight.detach().cpu().float()
    max_val = float(torch.finfo(torch.float8_e4m3fn).max)
    row_max = w.abs().amax(dim=-1).clamp_min(1e-12)
    scale = (row_max / max_val).to(torch.float32)
    q = (w / scale.unsqueeze(-1)).clamp(-max_val, max_val).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def _dequantize_fp8_per_row(
    q_weight: torch.Tensor, row_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize a 2D FP8 E4M3 embedding table with per-row FP32 scales on CPU."""
    return (q_weight.detach().cpu().float() * row_scale.detach().cpu().float().unsqueeze(-1)).to(dtype)


def _resolve_module(root: nn.Module, dotted_path: str) -> nn.Module:
    obj: object = root
    for part in dotted_path.split("."):
        if part.isdigit():
            obj = obj[int(part)]  # type: ignore[index]
        else:
            obj = getattr(obj, part)
    if not isinstance(obj, nn.Module):
        raise TypeError(f"path {dotted_path!r} resolved to {type(obj).__name__}, expected nn.Module")
    return obj


def _module_device(module: nn.Module) -> torch.device:
    for param in module.parameters():
        if param.device.type != "meta":
            return param.device
    for buf in module.buffers():
        if buf.device.type != "meta":
            return buf.device
    return torch.device("cpu")


def _pin_cpu_tensor_inplace(param: nn.Parameter) -> None:
    """Replace a CPU parameter's backing storage with page-locked host memory when CUDA is available."""
    if param.device.type != "cpu":
        raise RuntimeError(f"host embedding parameter must reside on CPU, got {param.device}")
    if torch.cuda.is_available() and not param.data.is_pinned():
        param.data = param.data.contiguous().pin_memory()


def _default_bank_groups(engram_layers: Sequence[int]) -> dict[str, tuple[int, ...]]:
    layers = tuple(sorted(set(int(x) for x in engram_layers)))
    if not layers:
        return {}
    if len(layers) <= 3:
        return {f"bank_l{layer}": (layer,) for layer in layers}
    n = len(layers)
    c1 = max(1, n // 3)
    c2 = max(c1 + 1, (2 * n) // 3)
    groups = {
        "mid_early": layers[:c1],
        "mid": layers[c1:c2],
        "late": layers[c2:],
    }
    return {k: v for k, v in groups.items() if v}


@dataclass(frozen=True)
class EngramV2Config:
    """Configuration for the Host-RAM Dual-Trellis Engram v2 sidecar."""

    hidden_size: int = 5120
    vocab_size: int = 129_280
    engram_layers: tuple[int, ...] = DEFAULT_ENGRAM_LAYERS
    bank_groups: Mapping[str, Sequence[int]] | None = None
    buckets: int = DEFAULT_PRIME_BUCKETS
    d_uni: int = 64
    d_bi: int = 64
    n_bi_dual_heads: int = 2
    d_tri: int = 64
    n_tri_dual_heads: int = 1
    d_skip: int = 64
    n_skip_dual_heads: int = 1
    gate_groups: int = 8
    use_causal_conv: bool = True
    pos_threshold: int = 1024
    pos_ramp: int = 1024
    long_context_only: bool = False
    table_dtype: torch.dtype = torch.float32
    pin_host_memory: bool = True
    dropout: float = 0.0
    seed: int = 7000

    def resolved_bank_groups(self) -> dict[str, tuple[int, ...]]:
        if self.bank_groups is not None:
            return {
                str(k): tuple(int(layer) for layer in v)
                for k, v in self.bank_groups.items()
                if len(v) > 0
            }
        return _default_bank_groups(self.engram_layers)

    def resolved_layers(self) -> tuple[int, ...]:
        groups = self.resolved_bank_groups()
        flat: list[int] = []
        for ls in groups.values():
            flat.extend(ls)
        return tuple(sorted(set(flat)))


@dataclass(frozen=True)
class EngramV2Footprint:
    """Exact byte-level memory accounting for Host-RAM Engram v2."""

    host_embedding_bytes: int
    gpu_embedding_bytes: int
    gpu_projection_bytes: int
    total_table_rows: int
    num_banks: int
    engram_layers: tuple[int, ...]

    @property
    def host_embedding_mib(self) -> float:
        return self.host_embedding_bytes / float(1024 * 1024)

    @property
    def gpu_embedding_mib(self) -> float:
        return self.gpu_embedding_bytes / float(1024 * 1024)

    @property
    def gpu_projection_mib(self) -> float:
        return self.gpu_projection_bytes / float(1024 * 1024)


class _SparseHostGatherFn(torch.autograd.Function):
    """Differentiable CPU-table gather with compact H2D transfer and sparse COO gradients.

    Forward deduplicates bucket indices before indexing the CPU table so repeated
    n-grams transfer once over PCIe. Backward reduces gradients per unique bucket
    on the compute device, transfers only ``[U, D]`` D2H, and emits a coalesced
    ``torch.sparse_coo_tensor`` gradient so untouched buckets allocate zero gradient
    memory and never trigger dense optimizer sweeps.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        weight_cpu: torch.Tensor,
        indices_cpu: torch.Tensor,
        signs_cpu: torch.Tensor | None,
        out_device: torch.device,
    ) -> torch.Tensor:
        if weight_cpu.device.type != "cpu":
            raise RuntimeError(
                f"Engram v2 embedding table must stay on CPU, found {weight_cpu.device}"
            )
        orig_shape = tuple(indices_cpu.shape)
        flat_idx = indices_cpu.reshape(-1)
        unique_idx, inverse = torch.unique(flat_idx, sorted=True, return_inverse=True)

        gathered_cpu = weight_cpu.index_select(0, unique_idx)
        # Newly materialized index_select / unique / sign tensors are unpinned CPU buffers;
        # keep H2D synchronous to prevent driver stream stalls or torn reads under NCCL.
        gathered_dev = gathered_cpu.to(device=out_device, non_blocking=False)
        inverse_dev = inverse.to(device=out_device, non_blocking=False)

        out = gathered_dev.index_select(0, inverse_dev).reshape(*orig_shape, weight_cpu.shape[1])
        if signs_cpu is not None:
            signs_dev = signs_cpu.to(
                device=out_device,
                dtype=out.dtype,
                non_blocking=False,
            )
            out = out * signs_dev.unsqueeze(-1)
            ctx.save_for_backward(unique_idx, inverse_dev, signs_dev)
            ctx.has_signs = True
        else:
            ctx.save_for_backward(unique_idx, inverse_dev)
            ctx.has_signs = False

        ctx.num_rows = int(weight_cpu.shape[0])
        ctx.weight_dtype = weight_cpu.dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):  # type: ignore[override]
        if ctx.has_signs:
            unique_idx, inverse_dev, signs_dev = ctx.saved_tensors
            g_flat = (grad_output * signs_dev.unsqueeze(-1)).reshape(-1, grad_output.shape[-1])
        else:
            unique_idx, inverse_dev = ctx.saved_tensors
            g_flat = grad_output.reshape(-1, grad_output.shape[-1])

        num_unique = int(unique_idx.numel())
        dim = int(g_flat.shape[-1])
        reduced_dev = torch.zeros((num_unique, dim), device=g_flat.device, dtype=torch.float32)
        reduced_dev.index_add_(0, inverse_dev, g_flat.float())
        reduced_cpu = reduced_dev.to(device="cpu", dtype=ctx.weight_dtype)

        # unique_idx from torch.unique(..., sorted=True) is strictly sorted and duplicate-free.
        sparse_grad = torch.sparse_coo_tensor(
            unique_idx.unsqueeze(0),
            reduced_cpu,
            size=(ctx.num_rows, dim),
            dtype=ctx.weight_dtype,
            device=torch.device("cpu"),
            is_coalesced=True,
            check_invariants=True,
        )
        return sparse_grad, None, None, None


class DualHashPrimeTable(nn.Module):
    """Collision-reduced dual-hash prime-bucket embedding table pinned in host RAM.

    Each n-gram key is hashed into two independent prime-sized tables
    ``(prime_a, prime_b)`` with independent deterministic Rademacher signs
    ``(s_a, s_b) in {-1, +1}``. The retrieved vector is
    ``(s_a * E_a[h_a(x)] + s_b * E_b[h_b(x)]) / sqrt(2)``.
    Because two keys colliding in table A collide in table B with probability
    ``~1 / prime_b`` (~1e-6) and random sign alignment, hash interference is
    suppressed while unseen keys remain identically zero.
    """

    def __init__(
        self,
        prime_a: int,
        prime_b: int,
        dim: int,
        arity: int,
        *,
        table_dtype: torch.dtype = torch.float32,
        pin_host_memory: bool = True,
        seed: int = 7000,
    ) -> None:
        super().__init__()
        if prime_a == prime_b:
            raise ValueError(f"dual-hash primes must be distinct, got {prime_a}")
        if arity not in (2, 3):
            raise ValueError(f"arity must be 2 or 3, got {arity}")
        self.prime_a = int(prime_a)
        self.prime_b = int(prime_b)
        self.dim = int(dim)
        self.arity = int(arity)
        self.pin_host_memory = bool(pin_host_memory)

        gen = torch.Generator().manual_seed(int(seed))
        self.register_buffer(
            "mult_a",
            torch.randint(100_003, 999_999_937, (arity,), generator=gen, dtype=torch.int64) | 1,
        )
        self.register_buffer(
            "salt_a",
            torch.randint(1, 999_999_937, (1,), generator=gen, dtype=torch.int64),
        )
        self.register_buffer(
            "mult_b",
            torch.randint(100_003, 999_999_937, (arity,), generator=gen, dtype=torch.int64) | 1,
        )
        self.register_buffer(
            "salt_b",
            torch.randint(1, 999_999_937, (1,), generator=gen, dtype=torch.int64),
        )

        # Zero-initialized so Step-0 output is exact zero and unseen buckets inject zero noise.
        self.weight_a = nn.Parameter(
            torch.zeros((self.prime_a, self.dim), dtype=table_dtype, device=torch.device("cpu"))
        )
        self.weight_b = nn.Parameter(
            torch.zeros((self.prime_b, self.dim), dtype=table_dtype, device=torch.device("cpu"))
        )
        if self.pin_host_memory:
            self.pin_tables()

    def pin_tables(self) -> None:
        _pin_cpu_tensor_inplace(self.weight_a)
        _pin_cpu_tensor_inplace(self.weight_b)

    def _apply(self, fn):  # type: ignore[override]
        # Host-RAM tables and hash buffers must never migrate off CPU even if a parent
        # module calls .to("cuda") or .cuda().
        super()._apply(lambda t: t if t.device.type == "cpu" else t.cpu())
        if self.weight_a.device.type != "cpu":
            self.weight_a.data = self.weight_a.data.cpu()
        if self.weight_b.device.type != "cpu":
            self.weight_b.data = self.weight_b.data.cpu()
        if self.pin_host_memory:
            self.pin_tables()
        return self

    def compute_hash_pair(
        self, *keys_cpu: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute deterministic ``(idx_a, sign_a, idx_b, sign_b)`` on CPU."""
        if len(keys_cpu) != self.arity:
            raise ValueError(f"expected {self.arity} key tensors, got {len(keys_cpu)}")

        acc_a = self.salt_a
        acc_b = self.salt_b
        for i, key in enumerate(keys_cpu):
            kp = key + 1
            acc_a = acc_a ^ (kp * self.mult_a[i])
            acc_b = acc_b ^ (kp * self.mult_b[i])

        # SplitMix-style 64-bit bit-diffusion in signed int64 without Python loops.
        mix_a = (acc_a ^ (acc_a >> 17)) * 0xBF58476D1CE4E5B
        mix_b = (acc_b ^ (acc_b >> 19)) * 0x94D049BB133111E

        idx_a = (mix_a & _MASK63) % self.prime_a
        idx_b = (mix_b & _MASK63) % self.prime_b
        sign_a = torch.where(((mix_a >> 31) & 1) == 0, 1.0, -1.0)
        sign_b = torch.where(((mix_b >> 31) & 1) == 0, 1.0, -1.0)
        return idx_a, sign_a, idx_b, sign_b

    def gather_host_numpy_free(
        self,
        idx_a: torch.Tensor,
        sign_a: torch.Tensor,
        idx_b: torch.Tensor,
        sign_b: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Non-differentiable host-side gather used by async inference prefetch."""
        orig_shape = tuple(idx_a.shape)
        ea = self.weight_a.data.index_select(0, idx_a.reshape(-1)).reshape(*orig_shape, self.dim)
        eb = self.weight_b.data.index_select(0, idx_b.reshape(-1)).reshape(*orig_shape, self.dim)
        dtype = out_dtype if out_dtype is not None else ea.dtype
        sa = sign_a.to(dtype=dtype).unsqueeze(-1)
        sb = sign_b.to(dtype=dtype).unsqueeze(-1)
        return (ea.to(dtype=dtype) * sa + eb.to(dtype=dtype) * sb) * _INV_SQRT2

    def lookup(
        self,
        *keys_cpu: torch.Tensor,
        out_device: torch.device,
    ) -> torch.Tensor:
        """Differentiable dual-hash lookup with sparse CPU bucket gradients."""
        idx_a, sign_a, idx_b, sign_b = self.compute_hash_pair(*keys_cpu)
        ea = _SparseHostGatherFn.apply(self.weight_a, idx_a, sign_a, out_device)
        eb = _SparseHostGatherFn.apply(self.weight_b, idx_b, sign_b, out_device)
        return (ea + eb) * _INV_SQRT2

    def host_bytes(self) -> int:
        return int(
            self.weight_a.numel() * self.weight_a.element_size()
            + self.weight_b.numel() * self.weight_b.element_size()
        )

    def gpu_bytes(self) -> int:
        total = 0
        for p in (self.weight_a, self.weight_b):
            if p.device.type != "cpu":
                total += int(p.numel() * p.element_size())
        return total


class HostExactUnigramTable(nn.Module):
    """Exact vocabulary-indexed unigram table pinned in host RAM with sparse gradients."""

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        *,
        table_dtype: torch.dtype = torch.float32,
        pin_host_memory: bool = True,
        seed: int = 7000,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.pin_host_memory = bool(pin_host_memory)

        gen = torch.Generator().manual_seed(int(seed))
        init_w = torch.empty((self.vocab_size, self.dim), dtype=torch.float32)
        init_w.normal_(mean=0.0, std=0.02, generator=gen)
        self.weight = nn.Parameter(init_w.to(dtype=table_dtype, device=torch.device("cpu")))
        if self.pin_host_memory:
            self.pin_tables()

    def pin_tables(self) -> None:
        _pin_cpu_tensor_inplace(self.weight)

    def _apply(self, fn):  # type: ignore[override]
        super()._apply(lambda t: t if t.device.type == "cpu" else t.cpu())
        if self.weight.device.type != "cpu":
            self.weight.data = self.weight.data.cpu()
        if self.pin_host_memory:
            self.pin_tables()
        return self

    def gather_host(
        self, t0_cpu: torch.Tensor, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        orig_shape = tuple(t0_cpu.shape)
        out = self.weight.data.index_select(0, t0_cpu.reshape(-1)).reshape(*orig_shape, self.dim)
        if out_dtype is not None and out.dtype != out_dtype:
            return out.to(dtype=out_dtype)
        return out

    def lookup(self, t0_cpu: torch.Tensor, *, out_device: torch.device) -> torch.Tensor:
        return _SparseHostGatherFn.apply(self.weight, t0_cpu, None, out_device)

    def host_bytes(self) -> int:
        return int(self.weight.numel() * self.weight.element_size())

    def gpu_bytes(self) -> int:
        return 0 if self.weight.device.type == "cpu" else int(self.weight.numel() * self.weight.element_size())


@dataclass(frozen=True)
class HostBankLookupPlan:
    """Precomputed CPU token slices and dual-hash indices for one bank lookup."""

    t0_cpu: torch.Tensor
    bi_hashes: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...]
    tri_hashes: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...]
    skip_hashes: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...]


class HostDualTrellisBank(nn.Module):
    """Shared depth bank of host-RAM exact unigram and dual-hash prime n-gram tables.

    All embedding parameters are strictly pinned to CPU memory (0 bytes GPU VRAM).
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        canon_map: torch.Tensor | None = None,
        d_uni: int = 64,
        d_bi: int = 64,
        n_bi_dual_heads: int = 2,
        d_tri: int = 64,
        n_tri_dual_heads: int = 1,
        d_skip: int = 64,
        n_skip_dual_heads: int = 1,
        buckets: int = DEFAULT_PRIME_BUCKETS,
        table_dtype: torch.dtype = torch.float32,
        pin_host_memory: bool = True,
        seed: int = 7000,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.sentinel = int(vocab_size)
        self.d_uni = int(d_uni)
        self.d_bi = int(d_bi)
        self.n_bi_dual_heads = int(n_bi_dual_heads) if d_bi > 0 else 0
        self.d_tri = int(d_tri)
        self.n_tri_dual_heads = int(n_tri_dual_heads) if d_tri > 0 else 0
        self.d_skip = int(d_skip)
        self.n_skip_dual_heads = int(n_skip_dual_heads) if d_skip > 0 else 0

        self.d_bi_tot = self.n_bi_dual_heads * self.d_bi
        self.d_tri_tot = self.n_tri_dual_heads * self.d_tri
        self.d_skip_tot = self.n_skip_dual_heads * self.d_skip
        self.total_dim = self.d_uni + self.d_bi_tot + self.d_tri_tot + self.d_skip_tot
        self.buckets = int(buckets)
        self.pin_host_memory = bool(pin_host_memory)

        if canon_map is not None:
            if tuple(canon_map.shape) != (self.vocab_size,):
                raise ValueError(
                    f"canon_map must have shape ({self.vocab_size},), got {tuple(canon_map.shape)}"
                )
            self.register_buffer("canon_map", canon_map.detach().cpu().to(torch.int64).clone())
        else:
            self.register_buffer("canon_map", None)

        total_dual_heads = self.n_bi_dual_heads + self.n_tri_dual_heads + self.n_skip_dual_heads
        primes = distinct_primes_at_or_below(self.buckets, 2 * total_dual_heads)
        self.prime_pairs: list[tuple[int, int]] = [
            (primes[2 * i], primes[2 * i + 1]) for i in range(total_dual_heads)
        ]

        if self.d_uni > 0:
            self.uni_table: HostExactUnigramTable | None = HostExactUnigramTable(
                self.vocab_size,
                self.d_uni,
                table_dtype=table_dtype,
                pin_host_memory=pin_host_memory,
                seed=seed,
            )
        else:
            self.uni_table = None

        cursor = 0
        self.bi_tables = nn.ModuleList()
        for h in range(self.n_bi_dual_heads):
            pa, pb = self.prime_pairs[cursor]
            cursor += 1
            self.bi_tables.append(
                DualHashPrimeTable(
                    pa,
                    pb,
                    self.d_bi,
                    arity=2,
                    table_dtype=table_dtype,
                    pin_host_memory=pin_host_memory,
                    seed=seed + 101 + h * 17,
                )
            )

        self.tri_tables = nn.ModuleList()
        for h in range(self.n_tri_dual_heads):
            pa, pb = self.prime_pairs[cursor]
            cursor += 1
            self.tri_tables.append(
                DualHashPrimeTable(
                    pa,
                    pb,
                    self.d_tri,
                    arity=3,
                    table_dtype=table_dtype,
                    pin_host_memory=pin_host_memory,
                    seed=seed + 307 + h * 17,
                )
            )

        self.skip_tables = nn.ModuleList()
        for h in range(self.n_skip_dual_heads):
            pa, pb = self.prime_pairs[cursor]
            cursor += 1
            self.skip_tables.append(
                DualHashPrimeTable(
                    pa,
                    pb,
                    self.d_skip,
                    arity=2,
                    table_dtype=table_dtype,
                    pin_host_memory=pin_host_memory,
                    seed=seed + 509 + h * 17,
                )
            )

    def _apply(self, fn):  # type: ignore[override]
        # Keep the entire bank and its buffers on CPU at all times.
        super()._apply(lambda t: t if t.device.type == "cpu" else t.cpu())
        return self

    def _prepare_token_streams(
        self,
        token_ids: torch.Tensor,
        prev_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t0 = token_ids.detach().to(device="cpu", dtype=torch.int64).clamp(0, self.vocab_size - 1)
        if t0.ndim != 2:
            raise ValueError(f"token_ids must be 2D [B, T], got shape {tuple(t0.shape)}")
        bsz, seq_len = int(t0.shape[0]), int(t0.shape[1])

        if prev_tokens is not None:
            if tuple(prev_tokens.shape) != (bsz, 2):
                raise ValueError(
                    f"prev_tokens must have shape ({bsz}, 2), got {tuple(prev_tokens.shape)}"
                )
            prev = prev_tokens.detach().to(device="cpu", dtype=torch.int64)
            padded_raw = torch.cat((prev, t0), dim=1)
        else:
            sent = torch.full((bsz, 2), self.sentinel, device="cpu", dtype=torch.int64)
            padded_raw = torch.cat((sent, t0), dim=1)

        t1_raw = padded_raw[:, 1 : 1 + seq_len]
        t2_raw = padded_raw[:, 0:seq_len]

        if self.canon_map is not None:
            cmap = self.canon_map

            def _map(x: torch.Tensor) -> torch.Tensor:
                valid = x < self.vocab_size
                return torch.where(valid, cmap[x.clamp(0, self.vocab_size - 1)], x)

            t0_c = _map(t0)
            t1_c = _map(t1_raw)
            t2_c = _map(t2_raw)
        else:
            t0_c, t1_c, t2_c = t0, t1_raw, t2_raw

        return t0, t1_raw, t2_raw, t0_c, t1_c, t2_c

    def compute_lookup_plan(
        self,
        token_ids: torch.Tensor,
        *,
        prev_tokens: torch.Tensor | None = None,
    ) -> HostBankLookupPlan:
        """Compute deterministic CPU hash indices and signs for all active orders."""
        t0, t1_raw, t2_raw, t0_c, t1_c, t2_c = self._prepare_token_streams(
            token_ids, prev_tokens=prev_tokens
        )
        # Keep raw exact token IDs on the first half of bigram heads (and all heads when
        # canon_map is None) so case, whitespace, and punctuation copy spans stay exact.
        bi_hashes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        raw_split = max(1, (self.n_bi_dual_heads + 1) // 2)
        for h, table in enumerate(self.bi_tables):
            assert isinstance(table, DualHashPrimeTable)
            use_raw = (self.canon_map is None) or (h < raw_split)
            a, b = (t1_raw, t0) if use_raw else (t1_c, t0_c)
            bi_hashes.append(table.compute_hash_pair(a, b))

        tri_hashes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for h, table in enumerate(self.tri_tables):
            assert isinstance(table, DualHashPrimeTable)
            # First trigram head hashes exact raw tokens for long-context verbatim copy fidelity.
            use_raw = (self.canon_map is None) or (h == 0)
            a, b, c = (t2_raw, t1_raw, t0) if use_raw else (t2_c, t1_c, t0_c)
            tri_hashes.append(table.compute_hash_pair(a, b, c))

        skip_hashes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for h, table in enumerate(self.skip_tables):
            assert isinstance(table, DualHashPrimeTable)
            use_raw = (self.canon_map is None) or (h == 0)
            a, b = (t2_raw, t0) if use_raw else (t2_c, t0_c)
            skip_hashes.append(table.compute_hash_pair(a, b))

        return HostBankLookupPlan(
            t0_cpu=t0,
            bi_hashes=tuple(bi_hashes),
            tri_hashes=tuple(tri_hashes),
            skip_hashes=tuple(skip_hashes),
        )

    @torch.no_grad()
    def gather_host_packed(
        self,
        token_ids: torch.Tensor,
        *,
        prev_tokens: torch.Tensor | None = None,
        out_dtype: torch.dtype = torch.float32,
        out_buffer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gather all orders into a single contiguous CPU tensor ``[B, T, total_dim]``.

        Used by the async DMA prefetcher to copy all orders for a bank in one
        single PCIe transaction per bank.
        """
        plan = self.compute_lookup_plan(token_ids, prev_tokens=prev_tokens)
        bsz, seq_len = int(plan.t0_cpu.shape[0]), int(plan.t0_cpu.shape[1])
        if out_buffer is not None:
            if out_buffer.device.type != "cpu":
                raise ValueError(f"out_buffer must be on CPU, got {out_buffer.device}")
            target = out_buffer[:bsz, :seq_len, : self.total_dim]
        else:
            target = torch.empty((bsz, seq_len, self.total_dim), dtype=out_dtype, device="cpu")

        col = 0
        if self.uni_table is not None:
            part = self.uni_table.gather_host(plan.t0_cpu, out_dtype=out_dtype)
            target[:, :, col : col + self.d_uni].copy_(part)
            col += self.d_uni

        for table, (ia, sa, ib, sb) in zip(self.bi_tables, plan.bi_hashes):
            assert isinstance(table, DualHashPrimeTable)
            part = table.gather_host_numpy_free(ia, sa, ib, sb, out_dtype=out_dtype)
            target[:, :, col : col + self.d_bi].copy_(part)
            col += self.d_bi

        for table, (ia, sa, ib, sb) in zip(self.tri_tables, plan.tri_hashes):
            assert isinstance(table, DualHashPrimeTable)
            part = table.gather_host_numpy_free(ia, sa, ib, sb, out_dtype=out_dtype)
            target[:, :, col : col + self.d_tri].copy_(part)
            col += self.d_tri

        for table, (ia, sa, ib, sb) in zip(self.skip_tables, plan.skip_hashes):
            assert isinstance(table, DualHashPrimeTable)
            part = table.gather_host_numpy_free(ia, sa, ib, sb, out_dtype=out_dtype)
            target[:, :, col : col + self.d_skip].copy_(part)
            col += self.d_skip

        return target

    def split_packed(
        self, packed: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Split a packed ``[B, T, total_dim]`` tensor into ``(e_uni, e_bi, e_tri, e_skip)``."""
        col = 0
        e_uni = None
        if self.d_uni > 0:
            e_uni = packed[:, :, col : col + self.d_uni]
            col += self.d_uni
        e_bi = None
        if self.d_bi_tot > 0:
            e_bi = packed[:, :, col : col + self.d_bi_tot]
            col += self.d_bi_tot
        e_tri = None
        if self.d_tri_tot > 0:
            e_tri = packed[:, :, col : col + self.d_tri_tot]
            col += self.d_tri_tot
        e_skip = None
        if self.d_skip_tot > 0:
            e_skip = packed[:, :, col : col + self.d_skip_tot]
            col += self.d_skip_tot
        return e_uni, e_bi, e_tri, e_skip

    def lookup(
        self,
        token_ids: torch.Tensor,
        *,
        prev_tokens: torch.Tensor | None = None,
        out_device: torch.device | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Differentiable lookup returning ``(e_uni, e_bi, e_tri, e_skip)`` on ``out_device``."""
        target_dev = out_device if out_device is not None else token_ids.device
        t0, t1_raw, t2_raw, t0_c, t1_c, t2_c = self._prepare_token_streams(
            token_ids, prev_tokens=prev_tokens
        )

        e_uni = (
            self.uni_table.lookup(t0, out_device=target_dev)
            if self.uni_table is not None
            else None
        )

        e_bi: torch.Tensor | None = None
        if self.n_bi_dual_heads > 0:
            raw_split = max(1, (self.n_bi_dual_heads + 1) // 2)
            parts = []
            for h, table in enumerate(self.bi_tables):
                assert isinstance(table, DualHashPrimeTable)
                use_raw = (self.canon_map is None) or (h < raw_split)
                a, b = (t1_raw, t0) if use_raw else (t1_c, t0_c)
                parts.append(table.lookup(a, b, out_device=target_dev))
            e_bi = torch.cat(parts, dim=-1)

        e_tri: torch.Tensor | None = None
        if self.n_tri_dual_heads > 0:
            parts = []
            for h, table in enumerate(self.tri_tables):
                assert isinstance(table, DualHashPrimeTable)
                use_raw = (self.canon_map is None) or (h == 0)
                a, b, c = (t2_raw, t1_raw, t0) if use_raw else (t2_c, t1_c, t0_c)
                parts.append(table.lookup(a, b, c, out_device=target_dev))
            e_tri = torch.cat(parts, dim=-1)

        e_skip: torch.Tensor | None = None
        if self.n_skip_dual_heads > 0:
            parts = []
            for h, table in enumerate(self.skip_tables):
                assert isinstance(table, DualHashPrimeTable)
                use_raw = (self.canon_map is None) or (h == 0)
                a, b = (t2_raw, t0) if use_raw else (t2_c, t0_c)
                parts.append(table.lookup(a, b, out_device=target_dev))
            e_skip = torch.cat(parts, dim=-1)

        return e_uni, e_bi, e_tri, e_skip

    def host_embedding_bytes(self) -> int:
        total = self.uni_table.host_bytes() if self.uni_table is not None else 0
        for modlist in (self.bi_tables, self.tri_tables, self.skip_tables):
            for table in modlist:
                assert isinstance(table, DualHashPrimeTable)
                total += table.host_bytes()
        return total

    def gpu_embedding_bytes(self) -> int:
        total = self.uni_table.gpu_bytes() if self.uni_table is not None else 0
        for modlist in (self.bi_tables, self.tri_tables, self.skip_tables):
            for table in modlist:
                assert isinstance(table, DualHashPrimeTable)
                total += table.gpu_bytes()
        return total

    def total_table_rows(self) -> int:
        rows = self.vocab_size if self.uni_table is not None else 0
        for pa, pb in self.prime_pairs:
            rows += pa + pb
        return rows

    def sparse_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        if self.uni_table is not None and self.uni_table.weight.requires_grad:
            params.append(self.uni_table.weight)
        for modlist in (self.bi_tables, self.tri_tables, self.skip_tables):
            for table in modlist:
                assert isinstance(table, DualHashPrimeTable)
                if table.weight_a.requires_grad:
                    params.append(table.weight_a)
                if table.weight_b.requires_grad:
                    params.append(table.weight_b)
        return params


class DualTrellisEngramV2Layer(nn.Module):
    """Per-layer GPU projection, context gate, long-context modulation, and causal conv.

    Step-0 identity guarantee:
    - Unigram branch is multiplied by a zero-initialized per-channel output gate
      ``uni_out_gate`` (while ``uni_table`` and ``w_v_uni`` are non-zero), yielding
      exact 0.0 output with immediate non-zero Step-0 gradient on ``uni_out_gate``.
    - Bigram, trigram, and skip-gram host tables are zero-initialized (while their
      value projections ``w_v_*`` are orthogonal non-zero), yielding exact 0.0 output
      at Step 0 with immediate non-zero Step-0 sparse gradients on touched buckets.
    - Width-4 causal depthwise Conv1D weights are zero-initialized so its residual
      contribution is exact 0.0 at Step 0.
    """

    def __init__(
        self,
        hidden_size: int,
        bank: HostDualTrellisBank,
        *,
        gate_groups: int = 8,
        use_causal_conv: bool = True,
        pos_threshold: int = 1024,
        pos_ramp: int = 1024,
        long_context_only: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        if gate_groups <= 0 or self.hidden_size % gate_groups != 0:
            gate_groups = 1
        self.gate_groups = int(gate_groups)
        self.group_dim = self.hidden_size // self.gate_groups
        self.use_causal_conv = bool(use_causal_conv)
        self.pos_threshold = int(pos_threshold)
        self.pos_ramp = max(1, int(pos_ramp))
        self.long_context_only = bool(long_context_only)
        self.dropout = nn.Dropout(float(dropout))

        # Static flags for TorchDynamo-safe control flow.
        self._has_uni: bool = bank.d_uni > 0
        self._has_bi: bool = bank.d_bi_tot > 0
        self._has_tri: bool = bank.d_tri_tot > 0
        self._has_skip: bool = bank.d_skip_tot > 0

        self.w_k_uni = nn.Linear(bank.d_uni, self.hidden_size, bias=False) if self._has_uni else None
        self.w_v_uni = nn.Linear(bank.d_uni, self.hidden_size, bias=False) if self._has_uni else None
        self.w_k_bi = nn.Linear(bank.d_bi_tot, self.hidden_size, bias=False) if self._has_bi else None
        self.w_v_bi = nn.Linear(bank.d_bi_tot, self.hidden_size, bias=False) if self._has_bi else None
        self.w_k_tri = nn.Linear(bank.d_tri_tot, self.hidden_size, bias=False) if self._has_tri else None
        self.w_v_tri = nn.Linear(bank.d_tri_tot, self.hidden_size, bias=False) if self._has_tri else None
        self.w_k_skip = nn.Linear(bank.d_skip_tot, self.hidden_size, bias=False) if self._has_skip else None
        self.w_v_skip = nn.Linear(bank.d_skip_tot, self.hidden_size, bias=False) if self._has_skip else None

        for wk, wv in (
            (self.w_k_uni, self.w_v_uni),
            (self.w_k_bi, self.w_v_bi),
            (self.w_k_tri, self.w_v_tri),
            (self.w_k_skip, self.w_v_skip),
        ):
            if wk is not None and wv is not None:
                nn.init.normal_(wk.weight, std=0.02)
                nn.init.orthogonal_(wv.weight, gain=0.05)

        # Zero-initialized output gate on the non-zero unigram branch guarantees exact
        # Step-0 identity while preserving non-zero Step-0 gradient flow.
        self.uni_out_gate = nn.Parameter(torch.zeros(self.hidden_size))
        self.h_scale = nn.Parameter(torch.ones(self.hidden_size))
        self.k_scales = nn.Parameter(torch.ones(4, self.hidden_size))
        self.gate_bias = nn.Parameter(torch.zeros(4, self.gate_groups))
        # Learnable long-context gate emphasis activated smoothly for pos > pos_threshold.
        self.pos_gate_w = nn.Parameter(torch.zeros(4, 1))

        if self.use_causal_conv:
            self.conv_norm_scale = nn.Parameter(torch.ones(self.hidden_size))
            self.dw_conv = nn.Conv1d(
                self.hidden_size,
                self.hidden_size,
                kernel_size=4,
                groups=self.hidden_size,
                bias=False,
            )
            nn.init.zeros_(self.dw_conv.weight)
        else:
            self.conv_norm_scale = None
            self.dw_conv = None

    def _compute_pos_feature(
        self,
        bsz: int,
        seq_len: int,
        device: torch.device,
        position_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if position_ids is None:
            return None, None
        pos = position_ids.to(device=device, dtype=torch.float32)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0).expand(bsz, seq_len)
        feat = ((pos - float(self.pos_threshold)) / float(self.pos_ramp)).clamp(0.0, 1.0)
        hard_mask = (pos > float(self.pos_threshold)).to(dtype=torch.float32) if self.long_context_only else None
        return feat, hard_mask

    def _gate_and_apply(
        self,
        h_norm_g: torch.Tensor,
        e: torch.Tensor | None,
        wk: nn.Linear | None,
        wv: nn.Linear | None,
        order_idx: int,
        pos_feat: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if e is None or wk is None or wv is None:
            return None
        e_f = self.dropout(e).to(device=wk.weight.device, dtype=torch.float32)
        k = F.linear(e_f, wk.weight.float())
        k_norm = (
            k
            * torch.rsqrt(k.square().mean(dim=-1, keepdim=True) + 1e-6)
            * self.k_scales[order_idx].float()
        )
        bsz, seq_len, hdim = k_norm.shape
        k_g = k_norm.view(bsz, seq_len, self.gate_groups, self.group_dim)
        score = (h_norm_g * k_g).sum(dim=-1) / math.sqrt(self.group_dim)
        bias = self.gate_bias[order_idx].float().view(1, 1, self.gate_groups)
        logits = score + bias
        if pos_feat is not None:
            logits = logits + pos_feat.unsqueeze(-1) * self.pos_gate_w[order_idx].float().view(1, 1, 1)
        alpha = torch.sigmoid(logits).unsqueeze(-1)
        v = F.linear(e_f, wv.weight.float()).view(bsz, seq_len, self.gate_groups, self.group_dim)
        out = (alpha * v).reshape(bsz, seq_len, hdim)
        if order_idx == 0:
            out = out * self.uni_out_gate.float().view(1, 1, hdim)
        return out

    def _pointwise_orders(
        self,
        h_c: torch.Tensor,
        e_uni_c: torch.Tensor | None,
        e_bi_c: torch.Tensor | None,
        e_tri_c: torch.Tensor | None,
        e_skip_c: torch.Tensor | None,
        pos_c: torch.Tensor | None,
    ) -> torch.Tensor:
        dev = self.h_scale.device
        h_f = h_c.to(device=dev, dtype=torch.float32)
        bsz, seq_len, hdim = h_f.shape
        h_norm = (
            h_f
            * torch.rsqrt(h_f.square().mean(dim=-1, keepdim=True) + 1e-6)
            * self.h_scale.float()
        )
        h_norm_g = h_norm.view(bsz, seq_len, self.gate_groups, self.group_dim)
        pos_feat, hard_mask = self._compute_pos_feature(bsz, seq_len, dev, pos_c)

        y: torch.Tensor | None = None
        for idx, (e, wk, wv) in enumerate(
            (
                (e_uni_c, self.w_k_uni, self.w_v_uni),
                (e_bi_c, self.w_k_bi, self.w_v_bi),
                (e_tri_c, self.w_k_tri, self.w_v_tri),
                (e_skip_c, self.w_k_skip, self.w_v_skip),
            )
        ):
            term = self._gate_and_apply(h_norm_g, e, wk, wv, idx, pos_feat)
            if term is not None:
                y = term if y is None else (y + term)

        if y is None:
            y = torch.zeros_like(h_f)
        if hard_mask is not None:
            y = y * hard_mask.unsqueeze(-1)
        return y

    def _causal_conv_chunk(self, y_win: torch.Tensor, left_pad: int) -> torch.Tensor:
        assert self.dw_conv is not None and self.conv_norm_scale is not None
        hdim = self.hidden_size
        y_norm = (
            y_win
            * torch.rsqrt(y_win.square().mean(dim=-1, keepdim=True) + 1e-6)
            * self.conv_norm_scale.float()
        )
        if left_pad > 0:
            y_pad = F.pad(y_norm.transpose(1, 2), (left_pad, 0))
            y_center = y_win
        else:
            y_pad = y_norm.transpose(1, 2)
            y_center = y_win[:, 3:, :]
        conv_out = F.silu(
            F.conv1d(y_pad, self.dw_conv.weight.float(), groups=hdim).transpose(1, 2)
        )
        return y_center + conv_out

    def forward(
        self,
        hidden: torch.Tensor,
        bank_out: tuple[
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
        *,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        e_uni, e_bi, e_tri, e_skip = bank_out
        seq_len = int(hidden.shape[1])
        seq_chunk = 4096 if seq_len >= 65536 else 8192

        if seq_len <= 16384:
            y = self._pointwise_orders(hidden, e_uni, e_bi, e_tri, e_skip, position_ids)
            if self.use_causal_conv and self.dw_conv is not None and self.conv_norm_scale is not None:
                y = self._causal_conv_chunk(y, left_pad=3)
            return y.to(device=hidden.device, dtype=hidden.dtype)

        use_ckpt = bool(torch.is_grad_enabled())
        y_parts: list[torch.Tensor] = []
        for t0 in range(0, seq_len, seq_chunk):
            t1 = min(seq_len, t0 + seq_chunk)
            h_c = hidden[:, t0:t1]
            eu_c = e_uni[:, t0:t1] if e_uni is not None else None
            eb_c = e_bi[:, t0:t1] if e_bi is not None else None
            et_c = e_tri[:, t0:t1] if e_tri is not None else None
            es_c = e_skip[:, t0:t1] if e_skip is not None else None
            pos_c = (
                position_ids[:, t0:t1]
                if (position_ids is not None and position_ids.ndim == 2)
                else (position_ids[t0:t1] if position_ids is not None else None)
            )
            if use_ckpt:
                y_c = _grad_checkpoint(
                    self._pointwise_orders,
                    h_c,
                    eu_c,
                    eb_c,
                    et_c,
                    es_c,
                    pos_c,
                    use_reentrant=False,
                )
            else:
                y_c = self._pointwise_orders(h_c, eu_c, eb_c, et_c, es_c, pos_c)
            y_parts.append(y_c)
        y = torch.cat(y_parts, dim=1)

        if self.use_causal_conv and self.dw_conv is not None and self.conv_norm_scale is not None:
            conv_parts: list[torch.Tensor] = []
            for t0 in range(0, seq_len, seq_chunk):
                t1 = min(seq_len, t0 + seq_chunk)
                if t0 == 0:
                    y_win = y[:, 0:t1]
                    lpad = 3
                else:
                    y_win = y[:, t0 - 3 : t1]
                    lpad = 0
                if use_ckpt:
                    c_out = _grad_checkpoint(
                        self._causal_conv_chunk, y_win, lpad, use_reentrant=False
                    )
                else:
                    c_out = self._causal_conv_chunk(y_win, lpad)
                conv_parts.append(c_out)
            y = torch.cat(conv_parts, dim=1)

        return y.to(device=hidden.device, dtype=hidden.dtype)

    def projection_bytes(self) -> int:
        return sum(int(p.numel() * p.element_size()) for p in self.parameters())


class SparseHostAdamW:
    """Lazy bucket-sparse AdamW optimizer for host-RAM Engram v2 embedding tables.

    Allocates first/second moment rows strictly for bucket indices that have
    actually received non-zero gradients, preventing dense ``O(N_buckets * D)``
    optimizer state OOM and eliminating full-table CPU sweeps.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        *,
        lr: float = 1.5e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        slab_rows: int = 4096,
    ) -> None:
        self.params: list[nn.Parameter] = [p for p in params if p.requires_grad]
        for p in self.params:
            if p.device.type != "cpu" or p.ndim != 2:
                raise ValueError(
                    f"SparseHostAdamW expects 2D CPU embedding tables, got {p.device} shape {tuple(p.shape)}"
                )
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.slab_rows = max(64, int(slab_rows))

        # Per-parameter compact sparse slot tables keyed by id(param).
        self._state: dict[int, dict[str, Any]] = {}
        for p in self.params:
            self._state[id(p)] = {
                "bucket_to_slot": {},
                "used_slots": 0,
                "capacity": 0,
                "exp_avg": None,
                "exp_avg_sq": None,
                "steps": None,
            }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def _ensure_slots(self, st: dict[str, Any], bucket_ids: list[int], dim: int) -> torch.Tensor:
        b2s: dict[int, int] = st["bucket_to_slot"]
        new_ids = [bid for bid in bucket_ids if bid not in b2s]
        if new_ids:
            needed = st["used_slots"] + len(new_ids)
            if needed > st["capacity"]:
                new_cap = max(needed, st["capacity"] + self.slab_rows)
                new_m = torch.zeros((new_cap, dim), dtype=torch.float32)
                new_v = torch.zeros((new_cap, dim), dtype=torch.float32)
                new_steps = torch.zeros((new_cap,), dtype=torch.int64)
                if st["used_slots"] > 0:
                    used = st["used_slots"]
                    new_m[:used].copy_(st["exp_avg"][:used])
                    new_v[:used].copy_(st["exp_avg_sq"][:used])
                    new_steps[:used].copy_(st["steps"][:used])
                st["exp_avg"] = new_m
                st["exp_avg_sq"] = new_v
                st["steps"] = new_steps
                st["capacity"] = new_cap
            slot = st["used_slots"]
            for bid in new_ids:
                b2s[bid] = slot
                slot += 1
            st["used_slots"] = slot
        return torch.tensor([b2s[bid] for bid in bucket_ids], dtype=torch.int64)

    @torch.no_grad()
    def step(self) -> int:
        """Apply lazy AdamW updates strictly to touched buckets. Return touched row count."""
        total_touched = 0
        for p in self.params:
            grad = p.grad
            if grad is None:
                continue
            if grad.is_sparse:
                g_coal = grad.coalesce()
                idx = g_coal.indices()[0]
                g_val = g_coal.values().float()
            else:
                nz = grad.abs().amax(dim=-1) > 0
                idx = nz.nonzero(as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                g_val = grad.index_select(0, idx).float()

            if idx.numel() == 0:
                continue

            st = self._state[id(p)]
            dim = int(p.shape[1])
            bucket_ids = idx.tolist()
            slot_idx = self._ensure_slots(st, bucket_ids, dim)

            m = st["exp_avg"].index_select(0, slot_idx)
            v = st["exp_avg_sq"].index_select(0, slot_idx)
            steps = st["steps"].index_select(0, slot_idx) + 1

            m = m * self.beta1 + g_val * (1.0 - self.beta1)
            v = v * self.beta2 + (g_val * g_val) * (1.0 - self.beta2)

            st["exp_avg"].index_copy_(0, slot_idx, m)
            st["exp_avg_sq"].index_copy_(0, slot_idx, v)
            st["steps"].index_copy_(0, slot_idx, steps)

            steps_f = steps.to(dtype=torch.float32)
            bc1 = 1.0 - torch.pow(torch.full_like(steps_f, self.beta1), steps_f)
            bc2 = 1.0 - torch.pow(torch.full_like(steps_f, self.beta2), steps_f)
            m_hat = m / bc1.unsqueeze(-1)
            v_hat = v / bc2.unsqueeze(-1)

            w_rows = p.data.index_select(0, idx).float()
            if self.weight_decay != 0.0:
                w_rows = w_rows * (1.0 - self.lr * self.weight_decay)
            w_rows = w_rows - self.lr * (m_hat / (v_hat.sqrt() + self.eps))
            p.data.index_copy_(0, idx, w_rows.to(dtype=p.data.dtype))
            total_touched += int(idx.numel())
        return total_touched

    def touched_bucket_count(self) -> int:
        return sum(int(st["used_slots"]) for st in self._state.values())

    def state_memory_bytes(self) -> int:
        total = 0
        for st in self._state.values():
            for key in ("exp_avg", "exp_avg_sq", "steps"):
                t = st[key]
                if isinstance(t, torch.Tensor):
                    total += int(t.numel() * t.element_size())
        return total


class HostDualTrellisEngramV2(nn.Module):
    """Mid/Late Host-RAM Dual-Trellis Engram v2 correction sidecar.

    Designed as an optional Wave-1 / Wave-2 QAD plug-in and Flare serving module:
    - Embedding tables live exclusively in pinned host RAM (``0 MiB`` GPU VRAM).
    - Per-layer projections and context gates reside on each target layer's device.
    - Step-0 output is bit-exact zero so attaching the module preserves exact
      baseline model logits before distillation begins.
    """

    def __init__(
        self,
        config: EngramV2Config | None = None,
        *,
        canon_map: torch.Tensor | None = None,
        projection_device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else EngramV2Config()
        self.bank_groups = self.config.resolved_bank_groups()
        self.engram_layers = self.config.resolved_layers()

        self.banks = nn.ModuleDict()
        self.bank_map: dict[int, str] = {}
        for idx_b, (bname, layers_in_bank) in enumerate(self.bank_groups.items()):
            bank = HostDualTrellisBank(
                vocab_size=self.config.vocab_size,
                canon_map=canon_map,
                d_uni=self.config.d_uni,
                d_bi=self.config.d_bi,
                n_bi_dual_heads=self.config.n_bi_dual_heads,
                d_tri=self.config.d_tri,
                n_tri_dual_heads=self.config.n_tri_dual_heads,
                d_skip=self.config.d_skip,
                n_skip_dual_heads=self.config.n_skip_dual_heads,
                buckets=self.config.buckets,
                table_dtype=self.config.table_dtype,
                pin_host_memory=self.config.pin_host_memory,
                seed=self.config.seed + idx_b * 1009,
            )
            self.banks[bname] = bank
            for layer_idx in layers_in_bank:
                self.bank_map[int(layer_idx)] = bname

        proj_dev = torch.device(projection_device) if projection_device is not None else None
        self.layers = nn.ModuleDict()
        for layer_idx in self.engram_layers:
            bname = self.bank_map[layer_idx]
            bank_mod = self.banks[bname]
            assert isinstance(bank_mod, HostDualTrellisBank)
            layer_mod = DualTrellisEngramV2Layer(
                hidden_size=self.config.hidden_size,
                bank=bank_mod,
                gate_groups=self.config.gate_groups,
                use_causal_conv=self.config.use_causal_conv,
                pos_threshold=self.config.pos_threshold,
                pos_ramp=self.config.pos_ramp,
                long_context_only=self.config.long_context_only,
                dropout=self.config.dropout,
            )
            if proj_dev is not None:
                layer_mod = layer_mod.to(proj_dev)
            self.layers[str(layer_idx)] = layer_mod

        self.enabled: bool = True
        self._wave_mode: str = "wave1"
        self._cur_tokens: torch.Tensor | None = None
        self._cur_positions: torch.Tensor | None = None
        self._cur_prev_tokens: torch.Tensor | None = None
        self._bank_cache: dict[
            str,
            tuple[
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
            ],
        ] = {}
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []

    def to(self, *args: Any, **kwargs: Any) -> "HostDualTrellisEngramV2":  # type: ignore[override]
        # Move per-layer GPU projections as requested while enforcing 0 MiB GPU VRAM for banks.
        self.layers.to(*args, **kwargs)
        return self

    def cuda(self, device: int | torch.device | None = None) -> "HostDualTrellisEngramV2":  # type: ignore[override]
        self.layers.cuda(device=device)
        return self

    def set_step_context(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        prev_tokens: torch.Tensor | None = None,
    ) -> None:
        self._cur_tokens = input_ids
        self._cur_positions = position_ids
        self._cur_prev_tokens = prev_tokens
        self._bank_cache.clear()

    def clear_step_context(self) -> None:
        self._cur_tokens = None
        self._cur_positions = None
        self._cur_prev_tokens = None
        self._bank_cache.clear()

    @contextmanager
    def step_context(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        prev_tokens: torch.Tensor | None = None,
    ) -> Iterator["HostDualTrellisEngramV2"]:
        self.set_step_context(input_ids, position_ids=position_ids, prev_tokens=prev_tokens)
        try:
            yield self
        finally:
            self.clear_step_context()

    def set_wave_mode(self, mode: str) -> None:
        """Configure trainable components for Wave-1, Wave-2, frozen, or disabled operation."""
        if mode not in ("wave1", "wave2", "frozen", "disabled"):
            raise ValueError(f"unsupported wave mode {mode!r}")
        self._wave_mode = mode
        if mode == "disabled":
            self.enabled = False
            for p in self.parameters():
                p.requires_grad_(False)
            return
        self.enabled = True
        if mode == "frozen":
            for p in self.parameters():
                p.requires_grad_(False)
            return
        # Both Wave-1 and Wave-2 permit joint sparse host bucket + GPU projection updates.
        for p in self.parameters():
            p.requires_grad_(True)

    def lookup_bank(
        self,
        bank_name: str,
        token_ids: torch.Tensor,
        *,
        prev_tokens: torch.Tensor | None = None,
        out_device: torch.device,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if use_cache and not (torch.is_grad_enabled() and self.training):
            cached = self._bank_cache.get(bank_name)
            if cached is not None:
                return cached
        bank = self.banks[bank_name]
        assert isinstance(bank, HostDualTrellisBank)
        out = bank.lookup(token_ids, prev_tokens=prev_tokens, out_device=out_device)
        if use_cache and not (torch.is_grad_enabled() and self.training):
            self._bank_cache[bank_name] = out
        return out

    def forward_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        *,
        position_ids: torch.Tensor | None = None,
        prev_tokens: torch.Tensor | None = None,
        prefetched_bank_out: tuple[
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
        | None = None,
    ) -> torch.Tensor:
        """Compute residual correction ``delta`` for ``layer_idx`` (caller adds ``hidden + delta``)."""
        if not self.enabled:
            return torch.zeros_like(hidden)
        lkey = str(int(layer_idx))
        if lkey not in self.layers:
            raise KeyError(f"layer {layer_idx} is not in engram_layers {self.engram_layers}")

        layer_mod = self.layers[lkey]
        assert isinstance(layer_mod, DualTrellisEngramV2Layer)
        pos = position_ids if position_ids is not None else self._cur_positions
        if prefetched_bank_out is not None:
            bank_out = prefetched_bank_out
        else:
            toks = token_ids if token_ids is not None else self._cur_tokens
            if toks is None:
                raise RuntimeError("token_ids must be supplied or set via set_step_context()")
            prev = prev_tokens if prev_tokens is not None else self._cur_prev_tokens
            bname = self.bank_map[int(layer_idx)]
            bank_out = self.lookup_bank(bname, toks, prev_tokens=prev, out_device=hidden.device)
        return layer_mod(hidden, bank_out, position_ids=pos)

    def attach_to_model(
        self,
        model: nn.Module,
        *,
        layer_path_template: str = "model.layers.{layer}",
        target_attr: str | None = "mlp",
    ) -> list[torch.utils.hooks.RemovableHandle]:
        """Register residual forward hooks on ``engram_layers`` for Wave-1/Wave-2 QAD."""
        self.detach_from_model()
        for layer_idx in self.engram_layers:
            block = _resolve_module(model, layer_path_template.format(layer=layer_idx))
            target_mod = (
                getattr(block, target_attr)
                if (target_attr is not None and hasattr(block, target_attr))
                else block
            )
            dev = _module_device(target_mod)
            self.layers[str(layer_idx)].to(dev)

            def _make_hook(l_idx: int):
                def _hook(_module: nn.Module, _inp: Any, out: Any) -> Any:
                    if not self.enabled:
                        return out
                    h = out[0] if isinstance(out, tuple) else out
                    delta = self.forward_layer(l_idx, h)
                    if isinstance(out, tuple):
                        return (h + delta,) + out[1:]
                    return h + delta

                return _hook

            self._hooks.append(target_mod.register_forward_hook(_make_hook(layer_idx)))
        return list(self._hooks)

    def detach_from_model(self) -> None:
        for handle in reversed(self._hooks):
            handle.remove()
        self._hooks.clear()

    def sparse_host_parameters(self) -> list[nn.Parameter]:
        """Return host-RAM embedding table parameters for ``SparseHostAdamW``."""
        params: list[nn.Parameter] = []
        for bank in self.banks.values():
            assert isinstance(bank, HostDualTrellisBank)
            params.extend(bank.sparse_parameters())
        return params

    def dense_parameter_groups(
        self,
        *,
        lr_proj: float = 4e-4,
        lr_gate: float = 3e-4,
        weight_decay: float = 1e-2,
    ) -> list[dict[str, Any]]:
        """Return dense GPU projection/gate parameter groups (zero host tables)."""
        proj: list[nn.Parameter] = []
        no_wd: list[nn.Parameter] = []
        for name, param in self.layers.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or "gate" in name or "scale" in name or "bias" in name:
                no_wd.append(param)
            else:
                proj.append(param)
        groups: list[dict[str, Any]] = []
        if proj:
            groups.append({"params": proj, "lr": float(lr_proj), "weight_decay": float(weight_decay)})
        if no_wd:
            groups.append({"params": no_wd, "lr": float(lr_gate), "weight_decay": 0.0})
        return groups

    def build_sparse_optimizer(
        self,
        *,
        lr: float = 1.5e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        slab_rows: int = 4096,
    ) -> SparseHostAdamW:
        return SparseHostAdamW(
            self.sparse_host_parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            slab_rows=slab_rows,
        )

    def memory_footprint(self) -> EngramV2Footprint:
        host_emb_bytes = 0
        gpu_emb_bytes = 0
        total_rows = 0
        for bank in self.banks.values():
            assert isinstance(bank, HostDualTrellisBank)
            host_emb_bytes += bank.host_embedding_bytes()
            gpu_emb_bytes += bank.gpu_embedding_bytes()
            total_rows += bank.total_table_rows()
        gpu_proj_bytes = 0
        for layer_mod in self.layers.values():
            assert isinstance(layer_mod, DualTrellisEngramV2Layer)
            gpu_proj_bytes += layer_mod.projection_bytes()
        return EngramV2Footprint(
            host_embedding_bytes=host_emb_bytes,
            gpu_embedding_bytes=gpu_emb_bytes,
            gpu_projection_bytes=gpu_proj_bytes,
            total_table_rows=total_rows,
            num_banks=len(self.banks),
            engram_layers=self.engram_layers,
        )

    def export_sidecar(self, *, table_dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
        """Export pinned host banks (BF16 or FP8 E4M3) and per-layer GPU projections."""
        banks_out: dict[str, dict[str, torch.Tensor]] = {}
        for bname, bank in self.banks.items():
            b_state: dict[str, torch.Tensor] = {}
            for k, v in bank.state_dict().items():
                is_table_weight = (
                    k.endswith(".weight") or k.endswith(".weight_a") or k.endswith(".weight_b")
                ) and v.ndim == 2
                if is_table_weight and table_dtype == torch.float8_e4m3fn:
                    q, sc = _quantize_fp8_per_row(v)
                    b_state[k] = q
                    b_state[f"{k}.row_scale"] = sc
                elif is_table_weight:
                    b_state[k] = v.detach().cpu().to(table_dtype).contiguous()
                else:
                    b_state[k] = v.detach().cpu().contiguous()
            banks_out[bname] = b_state

        layers_out: dict[str, dict[str, torch.Tensor]] = {}
        for lkey, layer_mod in self.layers.items():
            l_state: dict[str, torch.Tensor] = {}
            for k, v in layer_mod.state_dict().items():
                l_state[k] = (
                    v.detach().cpu().to(torch.bfloat16 if v.is_floating_point() else v.dtype).contiguous()
                )
            layers_out[lkey] = l_state

        fp = self.memory_footprint()
        return {
            "schema_version": SIDECAR_SCHEMA_VERSION,
            "codec_label": CODEC_MACHINE_LABEL,
            "table_dtype": str(table_dtype),
            "engram_layers": list(self.engram_layers),
            "bank_groups": {k: list(v) for k, v in self.bank_groups.items()},
            "bank_map": dict(self.bank_map),
            "buckets": self.config.buckets,
            "host_embedding_bytes": fp.host_embedding_bytes,
            "gpu_embedding_bytes": fp.gpu_embedding_bytes,
            "banks": banks_out,
            "layers": layers_out,
        }

    @torch.no_grad()
    def load_sidecar(self, payload: Mapping[str, Any]) -> None:
        """Load an exported sidecar payload while preserving CPU-only host table placement."""
        banks_in = payload["banks"]
        for bname, bank in self.banks.items():
            b_src = banks_in[bname]
            rebuilt: dict[str, torch.Tensor] = {}
            cur_sd = bank.state_dict()
            for k, target_tensor in cur_sd.items():
                if f"{k}.row_scale" in b_src:
                    rebuilt[k] = _dequantize_fp8_per_row(
                        b_src[k], b_src[f"{k}.row_scale"], dtype=target_tensor.dtype
                    )
                else:
                    rebuilt[k] = b_src[k].detach().cpu().to(dtype=target_tensor.dtype)
            bank.load_state_dict(rebuilt, strict=True)
            if self.config.pin_host_memory:
                for p in bank.parameters():
                    _pin_cpu_tensor_inplace(p)

        layers_in = payload["layers"]
        for lkey, layer_mod in self.layers.items():
            l_src = layers_in[lkey]
            cur_sd = layer_mod.state_dict()
            rebuilt_l = {
                k: l_src[k].detach().to(device=cur_sd[k].device, dtype=cur_sd[k].dtype)
                for k in cur_sd
            }
            layer_mod.load_state_dict(rebuilt_l, strict=True)
