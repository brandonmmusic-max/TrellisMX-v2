"""Exact PyTorch forward engine for DeepSeek-V4.1-Flash-1214 (mHC + Engram + MLA + Compressor + Two-Level DSA Indexer + Chunked Online-Softmax Sparse Attention + EP=8 MoE).

Matches the authoritative DeepSeek-V4.1-Flash-1214 inference specification without requiring
external TileLang or SymPy dependencies, and uses query-chunked indexer scoring plus chunked
online-softmax sparse attention so sequences up to 32,768 tokens execute within < 400 MiB VRAM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    from .ds41_1214_loader import (
        DS41ShardLoader,
        DS41TensorSchema,
        apply_swiglu_cap,
        compute_ds41_router,
        dequantize_packed_expert,
    )
except ImportError:  # pragma: no cover
    from ds41_1214_loader import (  # type: ignore[no-redef]
        DS41ShardLoader,
        DS41TensorSchema,
        apply_swiglu_cap,
        compute_ds41_router,
        dequantize_packed_expert,
    )


# ---------------------------------------------------------------------------
# Deterministic Primality & Engram N-gram Hasher (Zero SymPy Dependency)
# ---------------------------------------------------------------------------

_SMALL_PRIMES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test exact for all 64-bit unsigned integers."""
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _SMALL_PRIMES:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    """Return the smallest prime strictly above `start` not present in `seen_primes`."""
    cand = int(start) + 1
    if cand <= 2:
        cand = 2
    elif cand % 2 == 0:
        cand += 1
    while not is_prime(cand) or cand in seen_primes:
        cand += 2 if cand > 2 else 1
    return cand


@dataclass(frozen=True)
class EngramLayout:
    """Disjoint prime-sized n-gram hash table bucket layout per Engram layer."""

    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][ngram_idx][head]
    n_heads: int
    head_dim: int

    @classmethod
    def from_schema(cls, schema: DS41TensorSchema) -> "EngramLayout | None":
        if not schema.engram_layers or schema.engram_max_ngram_size < 2 or schema.engram_n_heads <= 0:
            return None
        layer_ids = tuple(int(x) for x in schema.engram_layers)
        max_ngram_size = int(schema.engram_max_ngram_size)
        n_heads = int(schema.engram_n_heads)
        primes: list[tuple[tuple[int, ...], ...]] = []
        seen: set[int] = set()
        for _ in layer_ids:
            per_ngram: list[tuple[int, ...]] = []
            for _ in range(max_ngram_size - 1):
                sizes: list[int] = []
                current = int(schema.engram_vocab_size) - 1
                for _ in range(n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        num_emb = (
            tuple(int(x) for x in schema.engram_num_embeddings)
            if schema.engram_num_embeddings
            else tuple(sum(p for ng in layer_p for p in ng) for layer_p in primes)
        )
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=num_emb,
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=int(schema.engram_head_dim),
        )


def _build_compressed_token_map_from_backend(backend: Any, n_tokens: int) -> tuple[list[int], int]:
    from tokenizers import Regex, normalizers  # type: ignore[import-untyped]

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    key_to_new: dict[str, int] = {}
    lookup = [0] * n_tokens
    for token_id in range(n_tokens):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def build_compressed_token_map_from_dir(
    ckpt_dir: str | Path,
    *,
    vocab_size: int,
    expected_compressed_vocab_size: int = 0,
) -> tuple[list[int], int]:
    """Build the exact DS41 compressed token lookup table from `tokenizer.json`."""
    ckpt_path = Path(ckpt_dir)
    tok_json = ckpt_path / "tokenizer.json"
    if tok_json.is_file():
        from tokenizers import Tokenizer  # type: ignore[import-untyped]

        backend = Tokenizer.from_file(str(tok_json))
        n_tok = int(backend.get_vocab_size(with_added_tokens=True))
        lookup, comp_vocab = _build_compressed_token_map_from_backend(backend, n_tok)
        if expected_compressed_vocab_size > 0 and comp_vocab != expected_compressed_vocab_size:
            # Fallback to Hugging Face AutoTokenizer if added_tokens.json alters tokenizer length.
            try:
                from transformers import AutoTokenizer  # type: ignore[import-untyped]

                hf_tok = AutoTokenizer.from_pretrained(str(ckpt_path), trust_remote_code=False)
                lookup2, comp_vocab2 = _build_compressed_token_map_from_backend(hf_tok.backend_tokenizer, len(hf_tok))
                if comp_vocab2 == expected_compressed_vocab_size:
                    lookup, comp_vocab = lookup2, comp_vocab2
            except Exception:
                pass
        if len(lookup) < vocab_size:
            # Extend padding slots safely if model vocab has unused trailing rows.
            lookup.extend(range(comp_vocab, comp_vocab + (vocab_size - len(lookup))))
        return lookup, comp_vocab

    # Synthetic checkpoint without tokenizer.json: deterministic identity token map.
    comp_v = expected_compressed_vocab_size if expected_compressed_vocab_size > 0 else vocab_size
    lookup = [i % comp_v for i in range(vocab_size)]
    return lookup, comp_v


def compute_engram_hash_multipliers(
    layer_ids: tuple[int, ...],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> torch.Tensor:
    """Compute exact per-layer odd int64 XOR hash multipliers bounded against int64 overflow."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // int(compressed_vocab_size)) // 2)
    rows = []
    for layer_id in layer_ids:
        gen = np.random.default_rng(10007 * int(layer_id))
        vals = gen.integers(low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(vals * 2 + 1, dtype=torch.int64))
    return torch.stack(rows, dim=0)


class DS41NgramHasher:
    """Stateless-friendly exact DS41 n-gram hasher producing `[B, S, n_engram_layers, n_hash_cols]`."""

    def __init__(self, ckpt_dir: str | Path, schema: DS41TensorSchema, layout: EngramLayout) -> None:
        self.layout = layout
        token_map, comp_vocab = build_compressed_token_map_from_dir(
            ckpt_dir,
            vocab_size=schema.vocab_size,
            expected_compressed_vocab_size=schema.engram_compressed_vocab_size,
        )
        if schema.engram_compressed_vocab_size > 0 and (Path(ckpt_dir) / "tokenizer.json").is_file():
            if comp_vocab != schema.engram_compressed_vocab_size:
                raise RuntimeError(
                    f"Compressed tokenizer vocab size {comp_vocab} != config {schema.engram_compressed_vocab_size}"
                )
        self.compressed_vocab_size = comp_vocab
        self.pad_id = int(token_map[int(schema.engram_pad_id)])
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        self.primes = torch.tensor(layout.primes, dtype=torch.int64)  # [n_layers, max_ng-1, n_heads]
        self.offsets = torch.tensor(np.array(offsets), dtype=torch.int64)  # [n_layers, n_hash_cols]
        self.multipliers = compute_engram_hash_multipliers(layout.layer_ids, layout.max_ngram_size, comp_vocab)
        self.token_map = torch.tensor(token_map, dtype=torch.int64)

    @torch.no_grad()
    def compute_hashes(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute exact n-gram hash IDs on CPU for `input_ids [B, S]` -> `[B, S, n_engram_layers, n_hash_cols]`."""
        ids = input_ids.detach().to(device="cpu", dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        bsz, seqlen = ids.shape
        compressed = self.token_map[ids]  # [B, S]
        positions = torch.arange(seqlen, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        tokens_list: list[torch.Tensor] = []
        for shift in range(self.layout.max_ngram_size):
            src = compressed.gather(1, (positions - shift).clamp_min(0))
            tokens_list.append(torch.where(positions < shift, self.pad_id, src))
        tokens = torch.stack(tokens_list, dim=-1)  # [B, S, max_ngram_size]

        products = tokens.unsqueeze(2) * self.multipliers  # [B, S, n_engram_layers, max_ngram_size]
        rolling = products[..., 0]
        hashes: list[torch.Tensor] = []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


@torch.no_grad()
def apply_engram_layer(
    h: torch.Tensor,  # [B, S, hc_mult, dim]
    hash_ids_layer: torch.Tensor,  # [B, S, n_hash_cols]
    loader: DS41ShardLoader,
    layer_id: int,
    dense_weights: Mapping[str, torch.Tensor],
    *,
    norm_eps: float = 1e-20,
    clamp_value: float = 1e-6,
    ep_group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Apply exact DS41 Engram lookup and signed-sqrt sigmoid gate into the `hc_mult` residual stream.

    When `ep_group` is distributed (`world_size > 1`), only rank 0 performs the CPU mmap lookup
    on the multi-GB `engram.embed` shard and broadcasts the gathered embeddings across the group.
    """
    dev = h.device
    orig_dtype = h.dtype
    bsz, seqlen, hc_mult, dim = h.shape
    wkv = dense_weights["engram.wkv"]
    use_ep = ep_group is not None and dist.is_initialized() and dist.get_world_size(ep_group) > 1
    if use_ep:
        if dist.get_rank(ep_group) == 0:
            emb_cpu = loader.lookup_engram_embed_cpu(layer_id, hash_ids_layer, out_dtype=orig_dtype)
            emb_flat = emb_cpu.to(device=dev).flatten(-2).contiguous()
        else:
            emb_flat = torch.empty((bsz, seqlen, int(wkv.shape[1])), dtype=orig_dtype, device=dev)
        dist.broadcast(emb_flat, src=0, group=ep_group)
    else:
        emb_cpu = loader.lookup_engram_embed_cpu(layer_id, hash_ids_layer, out_dtype=orig_dtype)
        emb_flat = emb_cpu.to(device=dev).flatten(-2)  # [B, S, n_hash_cols * head_dim]
    kv = F.linear(emb_flat.to(wkv.dtype), wkv)
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key_f = key.float().unflatten(-1, (hc_mult, dim))
    weight = dense_weights["engram.q_weight"].float() * dense_weights["engram.k_weight"].float()
    hf = h.float()
    rstd = torch.rsqrt(hf.square().mean(dim=-1) + norm_eps) * torch.rsqrt(key_f.square().mean(dim=-1) + norm_eps)
    dot = (hf * weight * key_f).sum(dim=-1) * rstd * (dim**-0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    return (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(orig_dtype)


# ---------------------------------------------------------------------------
# Exact Hyper-Connections (mHC) with 20-Iteration Sinkhorn
# ---------------------------------------------------------------------------

def make_identity_pre_mix(bsz: int, seqlen: int, hc_mult: int, device: torch.device) -> torch.Tensor:
    """Initial one-hot hyper-connection pre-mix `[B, S, hc_mult]` with channel 0 set to 1.0."""
    pm = torch.zeros((bsz, seqlen, hc_mult), dtype=torch.float32, device=device)
    pm[:, :, 0] = 1.0
    return pm


def hc_split_sinkhorn_torch(
    mixes: torch.Tensor,  # [B, S, (2 + hc_mult) * hc_mult] float32
    hc_scale: torch.Tensor,  # [3] float32
    hc_base: torch.Tensor,  # [(2 + hc_mult) * hc_mult] float32
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch equivalent of DS41 `hc_split_sinkhorn_kernel`."""
    bsz, seqlen, _ = mixes.shape
    sc = hc_scale.float()
    base = hc_base.float()

    pre = torch.sigmoid(mixes[..., :hc_mult] * sc[0] + base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * sc[1] + base[hc_mult : 2 * hc_mult])
    comb = (mixes[..., 2 * hc_mult :] * sc[2] + base[2 * hc_mult :]).reshape(bsz, seqlen, hc_mult, hc_mult)

    # First iteration: row softmax + eps, then col normalize.
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    # Remaining sinkhorn_iters - 1 iterations: row normalize then col normalize.
    for _ in range(max(0, int(sinkhorn_iters) - 1)):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def hc_mixes(
    x: torch.Tensor,  # [B, S, hc_mult, dim]
    hc_fn: torch.Tensor,  # [mix_hc, hc_mult * dim]
    hc_scale: torch.Tensor,  # [3]
    hc_base: torch.Tensor,  # [mix_hc]
    *,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = x.flatten(2).float()
    rsqrt = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + norm_eps)
    mixes = F.linear(xf, hc_fn.float()) * rsqrt
    return hc_split_sinkhorn_torch(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)


def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse `hc_mult` copies `[B, S, hc, D]` into `[B, S, D]` weighted by `pre_mix [B, S, hc]`."""
    return torch.sum(pre_mix.float().unsqueeze(-1) * x.float(), dim=2).to(x.dtype)


def hc_post(
    x: torch.Tensor,  # [B, S, D]
    residual: torch.Tensor,  # [B, S, hc, D]
    post: torch.Tensor,  # [B, S, hc]
    comb: torch.Tensor,  # [B, S, hc, hc]
) -> torch.Tensor:
    """Expand sublayer output `[B, S, D]` into `[B, S, hc, D]` and mix `residual` via `comb`."""
    mixed_res = torch.einsum("bsij,bsid->bsjd", comb.float(), residual.float())
    return (post.float().unsqueeze(-1) * x.float().unsqueeze(-2) + mixed_res).to(x.dtype)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    return (weight.float() * (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps))).to(x.dtype)


# ---------------------------------------------------------------------------
# Exact DS41 Activation Quantization Emulation (UE8M0 FP8 & E8M0/E4M3 FP4)
# ---------------------------------------------------------------------------

def _fast_round_scale_pow2(val: torch.Tensor) -> torch.Tensor:
    """Bit-exact IEEE-754 `2^ceil(log2(val))` matching DS41 `fast_round_scale`."""
    bits = val.contiguous().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127
    mant = bits & 0x7FFFFF
    exp_ceil = exp + (mant != 0).to(torch.int32)
    out_bits = ((exp_ceil + 127).clamp(1, 254)) << 23
    return out_bits.view(torch.float32)


@torch.no_grad()
def act_quant_mxfp8_inplace(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact in-place 1x32 UE8M0 FP8 E4M3FN quant-dequant matching DS41 `act_quant(..., inplace=True)`."""
    orig_dtype = x.dtype
    last = x.shape[-1]
    if last % block_size != 0:
        return x
    xf = x.float().reshape(-1, last // block_size, block_size)
    amax = xf.abs().amax(dim=-1).clamp_min(1e-4)
    scale = _fast_round_scale_pow2(amax * (1.0 / 448.0)).unsqueeze(-1)
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    x.copy_((q * scale).reshape(x.shape).to(orig_dtype))
    return x


@torch.no_grad()
def _quantize_e2m1_rne(normed: torch.Tensor) -> torch.Tensor:
    """Bit-exact IEEE round-to-nearest-even projection onto E2M1 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`."""
    a = normed.abs()
    q_abs = torch.where(
        a <= 0.25,
        0.0,
        torch.where(
            a < 0.75,
            0.5,
            torch.where(
                a <= 1.25,
                1.0,
                torch.where(
                    a < 1.75,
                    1.5,
                    torch.where(
                        a <= 2.5,
                        2.0,
                        torch.where(a < 3.5, 3.0, torch.where(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return torch.copysign(q_abs, normed)


@torch.no_grad()
def fp4_act_quant_inplace(
    x: torch.Tensor,
    block_size: int = 32,
    *,
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
) -> torch.Tensor:
    """Exact in-place FP4 E2M1 quant-dequant with E8M0 (indexer, 1x32) or E4M3FN (compress KV, 1x16) scales."""
    orig_dtype = x.dtype
    last = x.shape[-1]
    if last % block_size != 0:
        return x
    xf = x.float().reshape(-1, last // block_size, block_size)
    amax = xf.abs().amax(dim=-1)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp_min(6.0 * (2.0**-9))
        scale = (amax / 6.0).to(torch.float8_e4m3fn).to(torch.float32).unsqueeze(-1)
    else:
        amax = amax.clamp_min(6.0 * (2.0**-126))
        scale = _fast_round_scale_pow2(amax * (1.0 / 6.0)).unsqueeze(-1)
    q = _quantize_e2m1_rne((xf / scale).clamp(-6.0, 6.0))
    x.copy_((q * scale).reshape(x.shape).to(orig_dtype))
    return x


# ---------------------------------------------------------------------------
# Exact YaRN RoPE, Sliding Window Indices, Compressor, Two-Level Indexer, Chunked Sparse Attention
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def precompute_freqs_cis_cpu(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: int,
    beta_slow: int,
) -> torch.Tensor:
    """Precompute complex RoPE exponentials with optional YaRN extrapolation."""
    freqs = 1.0 / (float(base) ** (torch.arange(0, dim, 2, dtype=torch.float32) / float(dim)))
    if original_seq_len > 0:
        def _corr_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

        low = max(math.floor(_corr_dim(beta_fast)), 0)
        high = min(math.ceil(_corr_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / float(factor) * (1.0 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(angles), angles)


def get_layer_freqs_cis(schema: DS41TensorSchema, layer_id: int, seqlen: int, device: torch.device) -> torch.Tensor:
    c_ratio = schema.compress_ratio_for_layer(layer_id)
    if c_ratio > 0:
        orig_len = schema.original_seq_len
        base = schema.compress_rope_theta
    else:
        orig_len = 0
        base = schema.rope_theta
    freqs = precompute_freqs_cis_cpu(
        schema.qk_rope_head_dim,
        seqlen,
        orig_len,
        base,
        schema.rope_factor,
        schema.beta_fast,
        schema.beta_slow,
    )
    return freqs.to(device=device)


def apply_rotary_emb_inplace(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """In-place complex-pair rotary embedding for `[B, S, D]` or `[B, S, H, D]`."""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    out = torch.view_as_real(xc * fc).flatten(-2)
    x.copy_(out.to(x.dtype))
    return x


def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, device: torch.device) -> torch.Tensor:
    """Causal sliding-window prefill indices `[B, S, min(S, window_size)]` int32 (`-1` = masked)."""
    end = torch.arange(seqlen, device=device).unsqueeze(1)
    idxs = (end - window_size + 1).clamp_min(0) + torch.arange(min(seqlen, window_size), device=device)
    idxs = torch.where(idxs > end, -1, idxs)
    return idxs.to(torch.int32).unsqueeze(0).expand(bsz, -1, -1).contiguous()


@dataclass
class SharedAttnState:
    """Per-window/batch shared attention caches carried across KV-source and index-source layers."""

    compress_kv: torch.Tensor | None = None  # [B, T, head_dim] BF16
    index_k: torch.Tensor | None = None  # [B, T, index_head_dim] BF16
    topk_idxs: torch.Tensor | None = None  # [B, S, topk] int32 (shifted by offset=S)
    candidate_blocks: torch.Tensor | None = None  # [B, S, num_blocks] bool
    candidate_block_size: int = 8

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> "SharedAttnState":
        dev = torch.device(device)
        return SharedAttnState(
            compress_kv=self.compress_kv.to(dev, non_blocking=non_blocking) if self.compress_kv is not None else None,
            index_k=self.index_k.to(dev, non_blocking=non_blocking) if self.index_k is not None else None,
            topk_idxs=self.topk_idxs.to(dev, non_blocking=non_blocking) if self.topk_idxs is not None else None,
            candidate_blocks=(
                self.candidate_blocks.to(dev, non_blocking=non_blocking) if self.candidate_blocks is not None else None
            ),
            candidate_block_size=self.candidate_block_size,
        )

    def clone(self) -> "SharedAttnState":
        return SharedAttnState(
            compress_kv=self.compress_kv.clone() if self.compress_kv is not None else None,
            index_k=self.index_k.clone() if self.index_k is not None else None,
            topk_idxs=self.topk_idxs.clone() if self.topk_idxs is not None else None,
            candidate_blocks=self.candidate_blocks.clone() if self.candidate_blocks is not None else None,
            candidate_block_size=self.candidate_block_size,
        )

    @staticmethod
    def cat(states: Sequence["SharedAttnState"]) -> "SharedAttnState":
        if not states:
            return SharedAttnState()
        if len(states) == 1:
            return states[0]

        def _cat_attr(attr: str) -> torch.Tensor | None:
            vals = [getattr(st, attr) for st in states]
            if all(v is None for v in vals):
                return None
            return torch.cat([v for v in vals if v is not None], dim=0)

        return SharedAttnState(
            compress_kv=_cat_attr("compress_kv"),
            index_k=_cat_attr("index_k"),
            topk_idxs=_cat_attr("topk_idxs"),
            candidate_blocks=_cat_attr("candidate_blocks"),
            candidate_block_size=states[0].candidate_block_size,
        )

    def split(self, sizes: Sequence[int]) -> list["SharedAttnState"]:
        if len(sizes) == 1:
            return [self]
        ckv_s = self.compress_kv.split(list(sizes), dim=0) if self.compress_kv is not None else [None] * len(sizes)
        ik_s = self.index_k.split(list(sizes), dim=0) if self.index_k is not None else [None] * len(sizes)
        tk_s = self.topk_idxs.split(list(sizes), dim=0) if self.topk_idxs is not None else [None] * len(sizes)
        cb_s = (
            self.candidate_blocks.split(list(sizes), dim=0)
            if self.candidate_blocks is not None
            else [None] * len(sizes)
        )
        return [
            SharedAttnState(
                compress_kv=ckv_s[i].contiguous() if ckv_s[i] is not None else None,
                index_k=ik_s[i].contiguous() if ik_s[i] is not None else None,
                topk_idxs=tk_s[i].contiguous() if tk_s[i] is not None else None,
                candidate_blocks=cb_s[i].contiguous() if cb_s[i] is not None else None,
                candidate_block_size=self.candidate_block_size,
            )
            for i in range(len(sizes))
        ]


def _select_candidate_block_mask_chunk(
    logits: torch.Tensor,  # [B, q_blk, T] float32 (causal already masked to -inf)
    compress_lens: torch.Tensor,  # [q_blk, 1] int64
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Level-1 candidate block selection returning compact `[B, q_blk, num_blocks]` bool mask."""
    width = logits.size(-1)
    pad_r = (-width) % block_size
    padded = F.pad(logits, (0, pad_r), value=-torch.inf) if pad_r > 0 else logits
    scores = padded.unflatten(-1, (-1, block_size)).amax(dim=-1)  # [B, q_blk, num_blocks]
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size  # [q_blk, 1]
    blk_idx = torch.arange(num_blocks, device=logits.device).view(1, 1, num_blocks)
    scores = scores.masked_fill(blk_idx == last.unsqueeze(0), torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep


@torch.no_grad()
def _run_compressor_prefill(
    x: torch.Tensor,  # [B, S, dim]
    dense_weights: Mapping[str, torch.Tensor],
    compress_ratio: int,
    norm_eps: float,
) -> torch.Tensor | None:
    """Exact DS41 `Compressor.forward` for `start_pos == 0`."""
    _, seqlen, _ = x.shape
    orig_dtype = x.dtype
    wkv = dense_weights["attn.compressor.wkv"]
    c_norm = dense_weights["attn.compressor.norm"]
    if compress_ratio == 1:
        return rms_norm(F.linear(x.to(wkv.dtype), wkv), c_norm, norm_eps)
    if seqlen < compress_ratio:
        return None
    cutoff = seqlen - (seqlen % compress_ratio)
    xf = x[:, :cutoff].float()
    kv = F.linear(xf, wkv.float()).unflatten(1, (-1, compress_ratio))
    score = F.linear(xf, dense_weights["attn.compressor.wgate"].float()).unflatten(1, (-1, compress_ratio))
    pooled = (kv * score.softmax(dim=2)).sum(dim=2).to(orig_dtype)
    return rms_norm(pooled, c_norm, norm_eps)


@torch.no_grad()
def _run_indexer_chunked(
    x: torch.Tensor,  # [B, S, dim]
    qr: torch.Tensor,  # [B, S, q_lora_rank]
    latent: torch.Tensor | None,  # [B, T, head_dim] pre-RoPE or None
    freqs_cis: torch.Tensor,  # [S, rd/2]
    dense_weights: Mapping[str, torch.Tensor],
    shared_state: SharedAttnState,
    schema: DS41TensorSchema,
    layer_id: int,
    offset: int,
) -> torch.Tensor:
    """Exact DS41 two-level `Indexer` with query chunking (`< 300 MiB` VRAM at S=32,768)."""
    bsz, seqlen, _ = x.shape
    dev = x.device
    ratio = schema.compress_ratio_for_layer(layer_id)
    rd = schema.qk_rope_head_dim
    owns_k = layer_id in schema.kv_source_layers
    is_cand_src = (schema.candidate_source_layer >= 0) and (layer_id == schema.candidate_source_layer)
    uses_cands = (schema.candidate_source_layer >= 0) and (schema.candidate_source_layer < layer_id)

    if owns_k and latent is not None:
        freqs_k = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
        wk = dense_weights["attn.indexer.wk"]
        k = rms_norm(F.linear(latent.to(wk.dtype), wk), dense_weights["attn.indexer.k_norm"], schema.norm_eps)
        apply_rotary_emb_inplace(k[..., -rd:], freqs_k)
        fp4_act_quant_inplace(k, 32, scale_dtype=torch.float8_e8m0fnu)
        shared_state.index_k = k

    assert shared_state.index_k is not None
    index_k = shared_state.index_k[:, : seqlen // ratio]  # [B, T, index_head_dim]
    t_len = index_k.shape[1]
    if t_len == 0:
        return torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=dev)

    wq_b = dense_weights["attn.indexer.wq_b"]
    q = F.linear(qr.to(wq_b.dtype), wq_b).unflatten(-1, (schema.index_n_heads, schema.index_head_dim))
    apply_rotary_emb_inplace(q[..., -rd:], freqs_cis)
    fp4_act_quant_inplace(q, 32, scale_dtype=torch.float8_e8m0fnu)

    w_proj = dense_weights["attn.indexer.weights_proj"]
    scale_w = (schema.index_head_dim**-0.5) * (schema.index_n_heads**-0.5)
    weights = F.linear(x.to(w_proj.dtype), w_proj).float() * scale_w  # [B, S, index_n_heads]

    topk = min(schema.index_topk, t_len)
    topk_out = torch.empty((bsz, seqlen, topk), dtype=torch.int32, device=dev)
    t_pos = torch.arange(t_len, device=dev).view(1, 1, t_len)

    # Bound peak VRAM of [B, q_blk, index_n_heads, T] FP32 to <= ~256 MiB even at S=32,768.
    target_elems = 64 * 1024 * 1024  # 256 MiB in FP32
    q_blk = max(16, min(256, target_elems // max(1, bsz * schema.index_n_heads * t_len)))

    cand_blk_size = max(1, int(schema.candidate_block_size))
    cand_blocks_out: torch.Tensor | None = None
    if is_cand_src:
        num_blocks = (t_len + cand_blk_size - 1) // cand_blk_size
        cand_blocks_out = torch.empty((bsz, seqlen, num_blocks), dtype=torch.bool, device=dev)

    index_k_f = index_k.float()
    for q0 in range(0, seqlen, q_blk):
        q1 = min(seqlen, q0 + q_blk)
        q_c = q[:, q0:q1].float()  # [B, qc, H_i, D_i]
        w_c = weights[:, q0:q1]  # [B, qc, H_i]
        # [B, qc, H_i, T]
        scores_h = torch.einsum("bshd,btd->bsht", q_c, index_k_f)
        scores_h.relu_()
        scores_c = (scores_h * w_c.unsqueeze(-1)).sum(dim=2)  # [B, qc, T]
        del scores_h

        compress_lens_c = (torch.arange(q0 + 1, q1 + 1, device=dev) // ratio).unsqueeze(-1)  # [qc, 1]
        scores_c.masked_fill_(t_pos >= compress_lens_c.unsqueeze(0), -torch.inf)

        if is_cand_src:
            assert cand_blocks_out is not None
            cand_blocks_out[:, q0:q1] = _select_candidate_block_mask_chunk(
                scores_c, compress_lens_c, schema.candidate_topk_blocks, cand_blk_size
            )
        elif uses_cands and shared_state.candidate_blocks is not None:
            blk_mask = shared_state.candidate_blocks[:, q0:q1]
            pos_mask = blk_mask.repeat_interleave(shared_state.candidate_block_size, dim=-1)[..., :t_len]
            scores_c.masked_fill_(~pos_mask, -torch.inf)

        idxs_c = scores_c.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        topk_out[:, q0:q1] = torch.where(idxs_c < compress_lens_c.unsqueeze(0), idxs_c + offset, -1).to(torch.int32)

    if is_cand_src and cand_blocks_out is not None:
        shared_state.candidate_blocks = cand_blocks_out
        shared_state.candidate_block_size = cand_blk_size

    return topk_out


@torch.no_grad()
def sparse_attn_chunked(
    q: torch.Tensor,  # [B, S, H, D]
    kv: torch.Tensor,  # [B, N_kv, D]
    attn_sink: torch.Tensor,  # [H] float32
    topk_idxs: torch.Tensor,  # [B, S, K_tot] int32 (-1 = masked)
    softmax_scale: float,
    *,
    q_chunk: int = 128,
    k_chunk: int = 128,
) -> torch.Tensor:
    """Chunked online-softmax sparse attention matching DS41 `sparse_attn_kernel` (< 400 MiB at 32K)."""
    bsz, seqlen, n_heads, head_dim = q.shape
    k_tot = topk_idxs.shape[-1]
    dev = q.device
    o_out = torch.empty_like(q)
    sink_f = attn_sink.to(device=dev, dtype=torch.float32).view(1, n_heads)

    # Cap q_chunk dynamically so gathered [qc, kc, D] stays small (< 32 MiB).
    qc_eff = min(q_chunk, max(16, (16 * 1024 * 1024) // max(1, k_chunk * head_dim * 2)))

    for b in range(bsz):
        kv_b = kv[b]  # [N_kv, D]
        for q0 in range(0, seqlen, qc_eff):
            q1 = min(seqlen, q0 + qc_eff)
            qc = q1 - q0
            q_blk = q[b, q0:q1]  # [qc, H, D]
            scores_max = torch.full((qc, n_heads), -1e30, dtype=torch.float32, device=dev)
            sum_exp = torch.zeros((qc, n_heads), dtype=torch.float32, device=dev)
            acc_o = torch.zeros((qc, n_heads, head_dim), dtype=torch.float32, device=dev)

            for t0 in range(0, k_tot, k_chunk):
                t1 = min(k_tot, t0 + k_chunk)
                idx_c = topk_idxs[b, q0:q1, t0:t1]  # [qc, kc]
                valid = idx_c != -1
                safe_idx = idx_c.clamp_min(0).to(torch.long)
                kv_blk = kv_b[safe_idx]  # [qc, kc, D]
                if not bool(valid.all()):
                    kv_blk = kv_blk * valid.unsqueeze(-1).to(kv_blk.dtype)

                acc_s = torch.bmm(q_blk, kv_blk.transpose(1, 2)).float() * float(softmax_scale)  # [qc, H, kc]
                if not bool(valid.all()):
                    acc_s.masked_fill_(~valid.unsqueeze(1), -torch.inf)

                blk_max = acc_s.amax(dim=-1)  # [qc, H]
                new_max = torch.maximum(scores_max, blk_max)
                scale_prev = torch.exp(scores_max - new_max)
                p = torch.exp(acc_s - new_max.unsqueeze(-1))  # [qc, H, kc]
                sum_exp = sum_exp * scale_prev + p.sum(dim=-1)
                acc_o.mul_(scale_prev.unsqueeze(-1))
                acc_o.add_(torch.bmm(p.to(kv_blk.dtype), kv_blk).float())
                scores_max = new_max

            sum_exp = sum_exp + torch.exp(sink_f - scores_max)
            safe_den = torch.where(sum_exp > 0.0, sum_exp, torch.ones_like(sum_exp))
            o_out[b, q0:q1] = (acc_o / safe_den.unsqueeze(-1)).to(q.dtype)

    return o_out


@torch.no_grad()
def run_ds41_attention(
    x: torch.Tensor,  # [B, S, dim]
    layer_id: int,
    dense_weights: Mapping[str, torch.Tensor],
    shared_state: SharedAttnState,
    schema: DS41TensorSchema,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run exact DS41-1214 Attention (`start_pos=0`) returning `(attn_out [B, S, dim], compress_idxs_or_None)`."""
    bsz, seqlen, _ = x.shape
    dev = x.device
    rd = schema.qk_rope_head_dim
    freqs_cis = get_layer_freqs_cis(schema, layer_id, seqlen, dev)

    wq_a = dense_weights["attn.wq_a"]
    qr = rms_norm(F.linear(x.to(wq_a.dtype), wq_a), dense_weights["attn.q_norm"], schema.norm_eps)
    wq_b = dense_weights["attn.wq_b"]
    q = F.linear(qr.to(wq_b.dtype), wq_b).unflatten(-1, (schema.n_heads, schema.head_dim))
    apply_rotary_emb_inplace(q[..., -rd:], freqs_cis)

    # Sliding-window raw KV (post-RoPE 1x32 UE8M0 FP8 quantization).
    wkv = dense_weights["attn.wkv"]
    kv = rms_norm(F.linear(x.to(wkv.dtype), wkv), dense_weights["attn.kv_norm"], schema.norm_eps)
    apply_rotary_emb_inplace(kv[..., -rd:], freqs_cis)
    act_quant_mxfp8_inplace(kv, 32)
    topk_idxs = get_window_topk_idxs(schema.window_size, bsz, seqlen, dev)

    compress_idxs_out: torch.Tensor | None = None
    c_ratio = schema.compress_ratio_for_layer(layer_id)
    if c_ratio > 0:
        is_kv_src = layer_id in schema.kv_source_layers
        is_idx_src = layer_id in schema.index_source_layers
        compress_len = seqlen // c_ratio
        offset = kv.size(1)

        latent: torch.Tensor | None = None
        if is_kv_src:
            latent = _run_compressor_prefill(x, dense_weights, c_ratio, schema.norm_eps)

        if is_idx_src:
            if compress_len == 0:
                c_idxs = torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=dev)
            else:
                c_idxs = _run_indexer_chunked(
                    x, qr, latent, freqs_cis, dense_weights, shared_state, schema, layer_id, offset
                )
            shared_state.topk_idxs = c_idxs
            compress_idxs_out = c_idxs
        else:
            c_idxs = shared_state.topk_idxs
            assert c_idxs is not None, f"Layer {layer_id} missing shared_state.topk_idxs"

        if is_kv_src:
            if latent is not None:
                freqs_c = freqs_cis[: seqlen - (seqlen % c_ratio) : c_ratio]
                apply_rotary_emb_inplace(latent[..., -rd:], freqs_c)
                fp4_act_quant_inplace(latent, 16, scale_dtype=torch.float8_e4m3fn)
                shared_state.compress_kv = latent
            else:
                shared_state.compress_kv = torch.empty((bsz, 0, schema.head_dim), dtype=kv.dtype, device=dev)

        assert shared_state.compress_kv is not None
        compress_kv = shared_state.compress_kv[:, :compress_len]
        kv = torch.cat((kv, compress_kv), dim=1)
        topk_idxs = torch.cat((topk_idxs, c_idxs), dim=-1)

    o = sparse_attn_chunked(q, kv, dense_weights["attn.attn_sink"], topk_idxs, schema.head_dim**-0.5)
    apply_rotary_emb_inplace(o[..., -rd:], freqs_cis, inverse=True)

    # Grouped low-rank output projection `wo_a` + `wo_b`.
    o_g = o.view(bsz, seqlen, schema.o_groups, -1)
    act_quant_mxfp8_inplace(o_g, 32)
    wo_a = dense_weights["attn.wo_a"].view(schema.o_groups, schema.o_lora_rank, -1)
    o_proj = torch.einsum("bsgd,grd->bsgr", o_g.to(wo_a.dtype), wo_a)
    wo_b = dense_weights["attn.wo_b"]
    return F.linear(o_proj.flatten(2).to(wo_b.dtype), wo_b), compress_idxs_out


# ---------------------------------------------------------------------------
# Split Pre-FFN / MoE / Post-FFN Layer Primitives (Shared by PTQ & Zero-Floor Eval)
# ---------------------------------------------------------------------------

@dataclass
class PreFFNContext:
    """State carried across the MoE sub-block for exact `mHC` post-mix (or simple residual fallback)."""

    x_ffn: torch.Tensor  # [B, S, dim]
    residual_ffn: torch.Tensor  # [B, S, hc_mult, dim] or [B, S, dim]
    ffn_pre: torch.Tensor | None  # [B, S, hc_mult] or None
    ffn_post: torch.Tensor | None  # [B, S, hc_mult] or None
    ffn_comb: torch.Tensor | None  # [B, S, hc_mult, hc_mult] or None
    compress_idxs: torch.Tensor | None = None  # [B, S, topk] int32 on index_source_layers


@torch.no_grad()
def run_ds41_layer_pre_ffn(
    h: torch.Tensor,  # [B, S, hc_mult, dim] if full arch else [B, S, dim]
    pre_mix: torch.Tensor | None,
    layer_id: int,
    dense_weights: Mapping[str, torch.Tensor],
    shared_state: SharedAttnState,
    schema: DS41TensorSchema,
    *,
    loader: DS41ShardLoader | None = None,
    engram_hash_ids_layer: torch.Tensor | None = None,
    ep_group: dist.ProcessGroup | None = None,
) -> PreFFNContext:
    """Execute Engram (if active) + mHC + MLA Attention + mHC post + FFN pre-norm."""
    if not schema.has_full_ds41_arch:
        if "ffn_norm" in dense_weights:
            x_ffn = rms_norm(h, dense_weights["ffn_norm"], schema.norm_eps)
        else:
            x_ffn = h
        return PreFFNContext(x_ffn=x_ffn, residual_ffn=h, ffn_pre=None, ffn_post=None, ffn_comb=None)

    assert pre_mix is not None
    if (
        engram_hash_ids_layer is not None
        and loader is not None
        and layer_id in schema.engram_layers
        and "engram.wkv" in dense_weights
        and loader.has_engram_embed(layer_id)
    ):
        h = apply_engram_layer(
            h,
            engram_hash_ids_layer,
            loader,
            layer_id,
            dense_weights,
            norm_eps=schema.norm_eps,
            ep_group=ep_group,
        )

    # Attention sub-block with mHC.
    res_attn = h
    attn_pre, attn_post, attn_comb = hc_mixes(
        h,
        dense_weights["hc_attn_fn"],
        dense_weights["hc_attn_scale"],
        dense_weights["hc_attn_base"],
        hc_mult=schema.hc_mult,
        sinkhorn_iters=schema.hc_sinkhorn_iters,
        hc_eps=schema.hc_eps,
        norm_eps=schema.norm_eps,
    )
    x_attn = rms_norm(hc_pre(h, pre_mix), dense_weights["attn_norm"], schema.norm_eps)
    y_attn, compress_idxs = run_ds41_attention(x_attn, layer_id, dense_weights, shared_state, schema)
    h = hc_post(y_attn, res_attn, attn_post, attn_comb)

    # FFN pre-mix & RMSNorm.
    res_ffn = h
    ffn_pre, ffn_post, ffn_comb = hc_mixes(
        h,
        dense_weights["hc_ffn_fn"],
        dense_weights["hc_ffn_scale"],
        dense_weights["hc_ffn_base"],
        hc_mult=schema.hc_mult,
        sinkhorn_iters=schema.hc_sinkhorn_iters,
        hc_eps=schema.hc_eps,
        norm_eps=schema.norm_eps,
    )
    x_ffn = rms_norm(hc_pre(h, attn_pre), dense_weights["ffn_norm"], schema.norm_eps)
    return PreFFNContext(
        x_ffn=x_ffn,
        residual_ffn=res_ffn,
        ffn_pre=ffn_pre,
        ffn_post=ffn_post,
        ffn_comb=ffn_comb,
        compress_idxs=compress_idxs,
    )


@torch.no_grad()
def run_ds41_layer_post_ffn(
    y_moe: torch.Tensor,  # [B, S, dim]
    ctx: PreFFNContext,
    schema: DS41TensorSchema,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Complete layer residual update (`hc_post` for full DS41 arch, else `residual + y_moe`)."""
    if not schema.has_full_ds41_arch:
        return (ctx.residual_ffn.float() + y_moe.float()).to(ctx.residual_ffn.dtype), None
    assert ctx.ffn_post is not None and ctx.ffn_comb is not None
    h_next = hc_post(y_moe, ctx.residual_ffn, ctx.ffn_post, ctx.ffn_comb)
    return h_next, ctx.ffn_pre


@torch.no_grad()
def run_ds41_moe_ep(
    x_ffn: torch.Tensor,  # [B, S, dim]
    dense_weights: Mapping[str, torch.Tensor],
    local_experts: Mapping[int, Mapping[str, torch.Tensor | None]],
    schema: DS41TensorSchema,
    *,
    experts_are_packed: bool = False,
    ep_group: dist.ProcessGroup | None = None,
    sidecar_u_bf16: torch.Tensor | None = None,
    sidecar_v_bf16: torch.Tensor | None = None,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute exact DS41 MoE (EP-sharded routed experts + shared expert + optional Rank-64 sidecar).

    Returns `(y_moe [B, S, dim], router_indices [B * S, top_k])`.
    """
    bsz, seqlen, dim = x_ffn.shape
    orig_dtype = x_ffn.dtype
    mat_dtype = compute_dtype if compute_dtype is not None else orig_dtype
    x_flat = x_ffn.reshape(-1, dim)

    r_weights, r_indices = compute_ds41_router(
        x_flat,
        dense_weights["router.weight"],
        dense_weights.get("router.bias"),
        top_k=schema.top_k,
        route_scale=schema.route_scale,
        scoring_func=schema.scoring_func,
    )

    y_f32 = torch.zeros((x_flat.shape[0], dim), dtype=torch.float32, device=x_flat.device)
    counts = torch.bincount(r_indices.reshape(-1), minlength=schema.num_experts).tolist()

    for eid, exp_entry in local_experts.items():
        if counts[eid] == 0:
            continue
        t_pos, k_pos = torch.where(r_indices == eid)
        if t_pos.numel() == 0:
            continue
        if experts_are_packed:
            emats = dequantize_packed_expert(exp_entry, out_dtype=mat_dtype)
        else:
            emats = exp_entry  # type: ignore[assignment]
        w_g = emats["gate"]
        w_u = emats["up"]
        w_d = emats["down"]
        assert w_g is not None and w_u is not None and w_d is not None
        xe = x_flat[t_pos].to(w_g.dtype)
        we = r_weights[t_pos, k_pos].unsqueeze(-1)
        g = F.linear(xe, w_g)
        u = F.linear(xe, w_u)
        a = apply_swiglu_cap(g, u, swiglu_limit=schema.swiglu_limit)
        y_e = F.linear((a * we).to(w_d.dtype), w_d).float()
        y_f32.index_add_(0, t_pos, y_e)

    if ep_group is not None and dist.is_initialized() and dist.get_world_size(ep_group) > 1:
        dist.all_reduce(y_f32, op=dist.ReduceOp.SUM, group=ep_group)

    if all(k in dense_weights for k in ("ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2")):
        sw1 = dense_weights["ffn.shared_experts.w1"]
        sw3 = dense_weights["ffn.shared_experts.w3"]
        sw2 = dense_weights["ffn.shared_experts.w2"]
        x_s = x_flat.to(sw1.dtype)
        sa = apply_swiglu_cap(F.linear(x_s, sw1), F.linear(x_s, sw3), swiglu_limit=schema.swiglu_limit)
        y_f32.add_(F.linear(sa.to(sw2.dtype), sw2).float())

    if sidecar_u_bf16 is not None and sidecar_v_bf16 is not None:
        z = torch.matmul(x_flat.float(), sidecar_v_bf16.to(device=x_flat.device, dtype=torch.float32))
        y_f32.add_(torch.matmul(z, sidecar_u_bf16.to(device=x_flat.device, dtype=torch.float32).t()))

    return y_f32.to(orig_dtype).reshape(bsz, seqlen, dim), r_indices


@torch.no_grad()
def run_ds41_final_head(
    h: torch.Tensor,  # [B, S, hc_mult, dim] if full arch else [B, S, dim]
    pre_mix: torch.Tensor | None,
    final_norm: torch.Tensor | None,
    head_shard: torch.Tensor,
    schema: DS41TensorSchema,
) -> torch.Tensor:
    """Collapse hyper-connections (`hc_pre`), apply final RMSNorm, and project FP32 logits."""
    if schema.has_full_ds41_arch:
        assert pre_mix is not None
        h_2d = hc_pre(h, pre_mix)
    else:
        h_2d = h
    if final_norm is not None:
        h_2d = rms_norm(h_2d, final_norm, schema.norm_eps)
    return F.linear(h_2d.float(), head_shard.float())
