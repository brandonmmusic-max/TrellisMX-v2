"""Exact MLA KV-cache and incremental prefill/decode engine for DeepSeekV41TrellisV2Student.

Provides `O(G)` incremental autoregressive decoding for Wave-2 Student On-Policy Distillation
rollouts (`qad/wave2_student_opd.py`) matching `DeepSeekV41TrellisV2Student.forward_features`
mathematically across all DeepSeek-V4.1-Flash-1214 architectural components:

- Per-layer bounded sliding-window KV (`window_size`, chronological amortized-O(1) buffer).
- Compact compressed KV (`compress_kv`) and DSA `index_k` cached strictly on `kv_source_layers`
  (e.g. `[2, 8, 14, 20]`) and shared across downstream layers identically to `forward_features`.
- Exact softmax-gated pooling compressor state (`pending_comp_kv`, `pending_comp_score`) for
  `compress_ratio > 1` layers so block boundaries across prefill and single-token decode match
  full-sequence execution.
- Exact two-stage DSA indexer scoring (`DSAIndexerModule`) including `candidate_source_layer`
  block pre-filtering (`candidate_topk_blocks`, `candidate_block_size`) and `index_source_layers`
  sharing rules (`owns_k=True` vs `owns_k=False`).
- Dual RoPE schedules (base `theta=10000` for `compress_ratio == 0`; YaRN `compress_rope_theta`
  for `compress_ratio > 0`) and inverse RoPE on attention outputs.
- Exact n-gram Engram lookup (`CPUMmapEngramProvider` or internal `embed_table`) maintained via a
  rolling `engram_max_ngram_size` token history buffer.
- Sequence-chunked prompt prefill capping active tokens per chunk to `max_prefill_tokens` (16,384)
  for bounded HBM usage under `B * P > 16384` and lockstep `EP=8` execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from qad.student_ds41_v2 import (
    DeepSeekV41Block,
    DeepSeekV41MLAAttention,
    DeepSeekV41TrellisV2Student,
    DSAIndexerModule,
    _apply_rope,
    _select_candidate_block_mask,
    make_identity_pre_mix,
)

__all__ = [
    "DEFAULT_MAX_PREFILL_TOKENS",
    "GrowableSeqBuffer",
    "SlidingWindowBuffer",
    "MLAKVCache",
    "supports_mla_kv_cache",
    "prefill_and_init_cache",
    "decode_step_with_cache",
]

DEFAULT_MAX_PREFILL_TOKENS = 16384


def supports_mla_kv_cache(student: Any) -> bool:
    """Return True if `student` implements the full `DeepSeekV41TrellisV2Student` layer interface."""
    if isinstance(student, DeepSeekV41TrellisV2Student):
        return True
    required_attrs = ("cfg", "embed", "layers", "final_norm", "_get_rope_pair")
    if not all(hasattr(student, a) for a in required_attrs):
        return False
    layers = getattr(student, "layers", None)
    if not isinstance(layers, (nn.ModuleList, list, tuple)) or len(layers) == 0:
        return False
    first = layers[0]
    return hasattr(first, "attn") and hasattr(first, "ffn") and hasattr(first, "_hc_mixes")


class GrowableSeqBuffer:
    """Pre-allocated doubling sequence buffer `[B, capacity, D]` for zero-copy decode appends."""

    def __init__(
        self,
        bsz: int,
        dim: int,
        init_capacity: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.bsz = int(bsz)
        self.dim = int(dim)
        self.dtype = dtype
        self.device = device
        cap = max(1, int(init_capacity))
        self.buf = torch.empty((self.bsz, cap, self.dim), dtype=dtype, device=device)
        self.length = 0

    @property
    def capacity(self) -> int:
        return int(self.buf.shape[1])

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity:
            return
        new_cap = max(needed, self.capacity * 2)
        new_buf = torch.empty((self.bsz, new_cap, self.dim), dtype=self.dtype, device=self.device)
        if self.length > 0:
            new_buf[:, : self.length, :].copy_(self.buf[:, : self.length, :])
        self.buf = new_buf

    def append(self, new_tokens: torch.Tensor) -> torch.Tensor:
        """Append `[B, n_new, D]` in-place and return a contiguous view `[B, length, D]`."""
        n_new = int(new_tokens.shape[1])
        if n_new > 0:
            self._ensure_capacity(self.length + n_new)
            self.buf[:, self.length : self.length + n_new, :].copy_(
                new_tokens.to(device=self.device, dtype=self.dtype)
            )
            self.length += n_new
        return self.buf[:, : self.length, :]

    def view(self) -> torch.Tensor:
        return self.buf[:, : self.length, :]

    def nbytes(self) -> int:
        return int(self.buf.numel() * self.buf.element_size())


class SlidingWindowBuffer:
    """Chronological amortized-O(1) buffer retaining at least the latest `window_size` KV vectors.

    Stores live entries contiguously in `buf[:, head:tail, :]` so decode appends are single-slice
    in-place writes with compaction occurring at most once every `window_size` steps.
    """

    def __init__(
        self,
        bsz: int,
        dim: int,
        window_size: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.bsz = int(bsz)
        self.dim = int(dim)
        self.window_size = max(1, int(window_size))
        self.dtype = dtype
        self.device = device
        cap = max(2 * self.window_size, self.window_size + 16)
        self.buf = torch.empty((self.bsz, cap, self.dim), dtype=dtype, device=device)
        self.head = 0
        self.tail = 0
        self.start_pos = 0

    def append_and_view(self, wkv_new: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Append `[B, S_new, D]` and return `(ctx_view [B, ctx_len, D], ctx_start_pos)`.

        `ctx_view` always covers every sliding-window key needed by all `S_new` queries in exact
        chronological order starting at global token index `ctx_start_pos`.
        """
        s_new = int(wkv_new.shape[1])
        live_prev = self.tail - self.head
        keep_prev = min(live_prev, self.window_size - 1) if self.window_size > 1 else 0
        # Advance head to drop keys older than (T_prev - (window_size - 1)) which no future query can attend to.
        drop = live_prev - keep_prev
        if drop > 0:
            self.head += drop
            self.start_pos += drop

        needed_total = keep_prev + s_new
        if self.tail + s_new > self.buf.shape[1]:
            if needed_total > self.buf.shape[1]:
                new_cap = max(needed_total + self.window_size, self.buf.shape[1] * 2)
                new_buf = torch.empty((self.bsz, new_cap, self.dim), dtype=self.dtype, device=self.device)
                if keep_prev > 0:
                    new_buf[:, :keep_prev, :].copy_(self.buf[:, self.head : self.tail, :])
                self.buf = new_buf
            else:
                if keep_prev > 0:
                    # Non-overlapping copy via clone when regions could overlap.
                    src = self.buf[:, self.head : self.tail, :]
                    if keep_prev > self.head:
                        src = src.clone()
                    self.buf[:, :keep_prev, :].copy_(src)
            self.head = 0
            self.tail = keep_prev

        self.buf[:, self.tail : self.tail + s_new, :].copy_(wkv_new.to(device=self.device, dtype=self.dtype))
        self.tail += s_new
        return self.buf[:, self.head : self.tail, :], self.start_pos

    def trim_to_window_(self) -> None:
        """Advance head so at most `window_size` entries remain live after attention completes."""
        live = self.tail - self.head
        if live > self.window_size:
            drop = live - self.window_size
            self.head += drop
            self.start_pos += drop

    def nbytes(self) -> int:
        return int(self.buf.numel() * self.buf.element_size())


@dataclass
class MLAKVCache:
    """Compact incremental KV cache for `DeepSeekV41TrellisV2Student`.

    Caches:
    - `window_kv[lid]`: bounded sliding-window KV (`<= window_size` live tokens) per layer.
    - `compress_kv[lid]`: RoPE-rotated compressed KV strictly on `kv_source_layers`.
    - `index_k[lid]`: RoPE-rotated DSA indexer keys strictly on `kv_source_layers` (`owns_k=True`).
    - `pending_comp_kv[lid]` / `pending_comp_score[lid]`: `< compress_ratio` unpooled compressor
      remainder tokens (FP32) strictly on `kv_source_layers` with `compress_ratio > 1`.
    - `recent_token_ids`: rolling `[B, <= engram_max_ngram_size]` token history for exact n-gram
      Engram hashing during incremental decode.
    """

    batch_size: int
    device: torch.device
    dtype: torch.dtype
    seq_len: int = 0
    window_kv: dict[int, SlidingWindowBuffer] = field(default_factory=dict)
    compress_kv: dict[int, GrowableSeqBuffer] = field(default_factory=dict)
    index_k: dict[int, GrowableSeqBuffer] = field(default_factory=dict)
    pending_comp_kv: dict[int, torch.Tensor] = field(default_factory=dict)
    pending_comp_score: dict[int, torch.Tensor] = field(default_factory=dict)
    recent_token_ids: torch.Tensor | None = None
    last_step_hidden: torch.Tensor | None = None
    last_routing_indices: dict[int, torch.Tensor] = field(default_factory=dict)

    def memory_bytes(self) -> int:
        """Exact byte footprint of all cached KV, indexer, and compressor buffers."""
        total = 0
        for buf in self.window_kv.values():
            total += buf.nbytes()
        for buf in self.compress_kv.values():
            total += buf.nbytes()
        for buf in self.index_k.values():
            total += buf.nbytes()
        for t in self.pending_comp_kv.values():
            total += int(t.numel() * t.element_size())
        for t in self.pending_comp_score.values():
            total += int(t.numel() * t.element_size())
        if self.recent_token_ids is not None:
            total += int(self.recent_token_ids.numel() * self.recent_token_ids.element_size())
        return total

    def memory_mib(self) -> float:
        return self.memory_bytes() / float(1024 * 1024)


def _sparse_mqa_attention_split_kv(
    q: torch.Tensor,
    window_kv: torch.Tensor,
    window_idxs: torch.Tensor,
    compress_kv: torch.Tensor | None,
    compress_idxs: torch.Tensor | None,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    *,
    q_chunk: int = 128,
) -> torch.Tensor:
    """Exact FP32 chunked sparse MQA attention reading window KV and compressed KV without cat-copying KV.

    Mathematically identical to `chunked_sparse_mqa_attention(q, cat(window_kv, compress_kv), attn_sink,
    cat(window_idxs, compress_idxs + window_kv.shape[1]), softmax_scale)` while avoiding copying the
    full `[B, T_comp, D]` compressed KV buffer on every decode step.
    """
    bsz, seqlen, n_heads, head_dim = q.shape
    device = q.device
    scale = float(softmax_scale)
    sink_f32 = attn_sink.float()

    has_comp = (
        compress_kv is not None
        and compress_kv.shape[1] > 0
        and compress_idxs is not None
        and compress_idxs.shape[-1] > 0
    )
    k_win = int(window_idxs.shape[-1])
    k_comp = int(compress_idxs.shape[-1]) if has_comp and compress_idxs is not None else 0
    k_tot = k_win + k_comp

    if k_tot == 0:
        return torch.zeros_like(q)

    n_win = int(window_kv.shape[1])
    # Single-token decode fast path: window_kv tail [:, -k_win:, :] already holds all valid keys contiguously.
    if seqlen == 1 and k_win > 0 and k_win <= n_win and bool(window_idxs.numel() == bsz * k_win):
        q_f = q.float()  # [B, 1, H, D]
        kv_g = window_kv[:, n_win - k_win : n_win, :].unsqueeze(1).float()  # [B, 1, k_win, D]
        if has_comp:
            assert compress_kv is not None and compress_idxs is not None
            n_comp = int(compress_kv.shape[1])
            comp_flat = compress_kv.reshape(bsz * n_comp, head_dim)
            comp_batch_off = (torch.arange(bsz, device=device, dtype=torch.long) * n_comp).unsqueeze(1)
            c_valid = compress_idxs >= 0  # [B, 1, k_comp]
            c_flat_i = (compress_idxs.clamp_min(0).long().reshape(bsz, k_comp) + comp_batch_off).reshape(-1)
            c_kv_g = comp_flat[c_flat_i].reshape(bsz, 1, k_comp, head_dim).float()
            kv_g = torch.cat((kv_g, c_kv_g), dim=2)
            logits = torch.matmul(q_f, kv_g.transpose(-1, -2)) * scale
            valid_g = torch.cat(
                (torch.ones((bsz, 1, k_win), dtype=torch.bool, device=device), c_valid),
                dim=-1,
            )
            logits = logits.masked_fill(~valid_g.unsqueeze(2), -float("inf"))
            sink_col = sink_f32.view(1, 1, n_heads, 1).expand(bsz, 1, n_heads, 1)
            lse = torch.logsumexp(torch.cat((logits, sink_col), dim=-1), dim=-1)
            probs = torch.exp(logits - lse.unsqueeze(-1)).masked_fill(~valid_g.unsqueeze(2), 0.0)
        else:
            logits = torch.matmul(q_f, kv_g.transpose(-1, -2)) * scale
            sink_col = sink_f32.view(1, 1, n_heads, 1).expand(bsz, 1, n_heads, 1)
            lse = torch.logsumexp(torch.cat((logits, sink_col), dim=-1), dim=-1)
            probs = torch.exp(logits - lse.unsqueeze(-1))
        return torch.matmul(probs, kv_g).to(q.dtype)

    win_flat = window_kv.reshape(bsz * n_win, head_dim)
    win_batch_off = (torch.arange(bsz, device=device, dtype=torch.long) * n_win).unsqueeze(1)

    if has_comp:
        assert compress_kv is not None and compress_idxs is not None
        n_comp = int(compress_kv.shape[1])
        comp_flat = compress_kv.reshape(bsz * n_comp, head_dim)
        comp_batch_off = (torch.arange(bsz, device=device, dtype=torch.long) * n_comp).unsqueeze(1)
    else:
        comp_flat = None
        comp_batch_off = None

    bytes_per_q = max(1, bsz * k_tot * head_dim * 4)
    eff_chunk = max(1, min(int(q_chunk), seqlen, (64 * 1024 * 1024) // bytes_per_q))
    out = torch.empty_like(q)

    for q0 in range(0, seqlen, eff_chunk):
        q1 = min(seqlen, q0 + eff_chunk)
        qc = q1 - q0

        w_idx_c = window_idxs[:, q0:q1, :]
        w_valid_c = w_idx_c >= 0
        w_flat_i = (w_idx_c.clamp_min(0).long().reshape(bsz, qc * k_win) + win_batch_off).reshape(-1)
        kv_g = win_flat[w_flat_i].reshape(bsz, qc, k_win, head_dim).float()
        valid_g = w_valid_c

        if has_comp:
            assert compress_idxs is not None and comp_flat is not None and comp_batch_off is not None
            c_idx_c = compress_idxs[:, q0:q1, :]
            c_valid_c = c_idx_c >= 0
            c_flat_i = (c_idx_c.clamp_min(0).long().reshape(bsz, qc * k_comp) + comp_batch_off).reshape(-1)
            c_kv_g = comp_flat[c_flat_i].reshape(bsz, qc, k_comp, head_dim).float()
            kv_g = torch.cat((kv_g, c_kv_g), dim=2)
            valid_g = torch.cat((valid_g, c_valid_c), dim=-1)

        q_c = q[:, q0:q1, :, :].float()
        logits = torch.matmul(q_c, kv_g.transpose(-1, -2)) * scale
        logits = logits.masked_fill(~valid_g.unsqueeze(2), -float("inf"))
        sink_col = sink_f32.view(1, 1, n_heads, 1).expand(bsz, qc, n_heads, 1)
        lse_c = torch.logsumexp(torch.cat((logits, sink_col), dim=-1), dim=-1)
        probs = torch.exp(logits - lse_c.unsqueeze(-1)).masked_fill(~valid_g.unsqueeze(2), 0.0)
        o_c = torch.matmul(probs, kv_g)
        out[:, q0:q1] = o_c.to(q.dtype)

    return out


def _build_local_window_idxs(
    window_size: int,
    bsz: int,
    pos_start: int,
    s_new: int,
    ctx_start_pos: int,
    ctx_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Return exact local sliding-window key indices `[B, S_new, w_eff]` into `window_kv_ctx`."""
    t_total = pos_start + s_new
    if s_new == 1:
        # Fast path for single-token decode: keys [max(0, pos - W + 1) .. pos] sit contiguously at the tail.
        pos = pos_start
        start_global = max(0, pos - window_size + 1)
        local_start = start_global - ctx_start_pos
        w_eff = pos - start_global + 1
        idxs = torch.arange(local_start, local_start + w_eff, device=device, dtype=torch.int32)
        return idxs.view(1, 1, w_eff).expand(bsz, 1, w_eff).contiguous()

    w_eff = min(t_total, int(window_size))
    ends = torch.arange(pos_start, t_total, device=device, dtype=torch.int64).unsqueeze(1)  # [S_new, 1]
    starts = (ends - int(window_size) + 1).clamp_min(0)
    global_k = starts + torch.arange(w_eff, device=device, dtype=torch.int64).unsqueeze(0)
    local_k = global_k - int(ctx_start_pos)
    valid = (global_k <= ends) & (local_k >= 0) & (local_k < ctx_len)
    local_k = torch.where(valid, local_k, torch.full_like(local_k, -1))
    return local_k.to(torch.int32).unsqueeze(0).expand(bsz, -1, -1).contiguous()


def _compress_latent_incremental(
    attn: DeepSeekV41MLAAttention,
    x: torch.Tensor,
    cache: MLAKVCache,
) -> tuple[torch.Tensor, int]:
    """Incrementally run `DeepSeekV41MLAAttention._compress_latent` preserving exact ratio>1 pooling."""
    assert attn.compressor_wkv is not None and attn.compressor_norm is not None
    lid = attn.layer_id
    ratio = max(1, int(attn.compress_ratio))
    prev_t_comp = cache.compress_kv[lid].length if lid in cache.compress_kv else 0

    if ratio == 1:
        new_lat = attn.compressor_norm(attn.compressor_wkv(x.to(attn.compressor_wkv.weight.dtype)))
        return new_lat, prev_t_comp

    assert attn.compressor_wgate is not None
    xf = x.float()
    kv_new = F.linear(xf, attn.compressor_wkv.weight.float())
    sc_new = F.linear(xf, attn.compressor_wgate.weight.float())

    if lid in cache.pending_comp_kv and cache.pending_comp_kv[lid].shape[1] > 0:
        kv_cat = torch.cat((cache.pending_comp_kv[lid], kv_new), dim=1)
        sc_cat = torch.cat((cache.pending_comp_score[lid], sc_new), dim=1)
    else:
        kv_cat = kv_new
        sc_cat = sc_new

    total_avail = int(kv_cat.shape[1])
    cutoff = (total_avail // ratio) * ratio
    cache.pending_comp_kv[lid] = kv_cat[:, cutoff:, :].contiguous()
    cache.pending_comp_score[lid] = sc_cat[:, cutoff:, :].contiguous()

    if cutoff == 0:
        return kv_cat[:, :0, :].to(x.dtype), prev_t_comp

    kv_g = kv_cat[:, :cutoff, :].unflatten(1, (-1, ratio))
    sc_g = sc_cat[:, :cutoff, :].unflatten(1, (-1, ratio))
    pooled = (kv_g * sc_g.softmax(dim=2)).sum(dim=2)
    return attn.compressor_norm(pooled.to(x.dtype)), prev_t_comp


def _indexer_incremental(
    indexer: DSAIndexerModule,
    x: torch.Tensor,
    qr: torch.Tensor,
    new_latent_pre_rope: torch.Tensor | None,
    prev_t_comp: int,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    pos_start: int,
    cache: MLAKVCache,
    *,
    shared_index_k: torch.Tensor | None,
    shared_candidates: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact incremental DSA indexer step returning `(topk_pos_idxs, index_k_full, candidates_out)`."""
    bsz, s_new, _ = x.shape
    device = x.device
    ratio = indexer.compress_ratio
    rd = indexer.rope_head_dim
    pos_end = pos_start + s_new

    cos_cur = cos_all[pos_start:pos_end, : rd // 2]
    sin_cur = sin_all[pos_start:pos_end, : rd // 2]

    q = indexer.wq_b(qr.to(indexer.wq_b.weight.dtype)).unflatten(-1, (indexer.n_heads, indexer.head_dim))
    q_nope, q_rope = q[..., :-rd], _apply_rope(q[..., -rd:], cos_cur, sin_cur)
    q = torch.cat((q_nope, q_rope), dim=-1)

    if indexer.owns_k:
        lid = indexer.layer_id
        assert indexer.wk is not None and indexer.k_norm is not None
        if lid not in cache.index_k:
            init_cap = max(64, prev_t_comp + (0 if new_latent_pre_rope is None else int(new_latent_pre_rope.shape[1])) + 64)
            cache.index_k[lid] = GrowableSeqBuffer(
                bsz,
                indexer.head_dim,
                init_cap,
                dtype=indexer.wk.weight.dtype,
                device=device,
            )
        buf_k = cache.index_k[lid]
        if new_latent_pre_rope is not None and new_latent_pre_rope.shape[1] > 0:
            n_new_c = int(new_latent_pre_rope.shape[1])
            k_new = indexer.k_norm(indexer.wk(new_latent_pre_rope.to(indexer.wk.weight.dtype)))
            c_pos = torch.arange(prev_t_comp, prev_t_comp + n_new_c, device=device, dtype=torch.long) * ratio
            k_nope, k_rope = (
                k_new[..., :-rd],
                _apply_rope(k_new[..., -rd:], cos_all[c_pos, : rd // 2], sin_all[c_pos, : rd // 2]),
            )
            index_k_new = torch.cat((k_nope, k_rope), dim=-1)
            index_k_full = buf_k.append(index_k_new)
        else:
            index_k_full = buf_k.view()
        t_comp = int(index_k_full.shape[1])
        if t_comp == 0:
            empty_i = torch.empty((bsz, s_new, 0), dtype=torch.int32, device=device)
            return empty_i, index_k_full, shared_candidates
    else:
        if shared_index_k is None:
            raise RuntimeError(
                f"DSAIndexerModule layer {indexer.layer_id} has owns_k=False and requires shared_index_k"
            )
        index_k_full = shared_index_k
        t_comp = int(index_k_full.shape[1])
        if t_comp == 0:
            empty_i = torch.empty((bsz, s_new, 0), dtype=torch.int32, device=device)
            return empty_i, index_k_full, shared_candidates

    w = indexer.weights_proj(x.to(indexer.weights_proj.weight.dtype)).float() * (
        indexer.softmax_scale * (indexer.n_heads ** -0.5)
    )
    k_eff = min(indexer.index_topk, t_comp)
    comp_lens_all = (torch.arange(pos_start + 1, pos_end + 1, device=device) // ratio).unsqueeze(-1)  # [S_new, 1]
    key_idx = torch.arange(t_comp, device=device).unsqueeze(0)  # [1, T_comp]

    q_chunk = max(1, min(int(indexer.q_chunk_size), s_new))
    if pos_end >= 2048:
        q_chunk = min(q_chunk, max(1, (32 * 1024 * 1024) // max(1, bsz * t_comp * 4)))
    h_chunk = max(1, min(indexer.n_heads, (64 * 1024 * 1024) // max(1, bsz * q_chunk * t_comp * 4)))

    k_t = index_k_full.float().transpose(-1, -2)  # [B, D_idx, T_comp]
    pos_idx_chunks: list[torch.Tensor] = []
    cand_chunks: list[torch.Tensor] = []

    for q0 in range(0, s_new, q_chunk):
        q1 = min(s_new, q0 + q_chunk)
        qc = q1 - q0
        q_c = q[:, q0:q1].float()
        w_c = w[:, q0:q1]

        scores_c = torch.zeros((bsz, qc, t_comp), dtype=torch.float32, device=device)
        for h0 in range(0, indexer.n_heads, h_chunk):
            h1 = min(indexer.n_heads, h0 + h_chunk)
            qh = q_c[:, :, h0:h1, :].reshape(bsz, qc * (h1 - h0), indexer.head_dim)
            raw_h = torch.bmm(qh, k_t).reshape(bsz, qc, h1 - h0, t_comp)
            scores_c = scores_c + (F.relu(raw_h) * w_c[:, :, h0:h1].unsqueeze(-1)).sum(dim=2)

        comp_lens_c = comp_lens_all[q0:q1]
        causal_ok = key_idx < comp_lens_c
        scores_c = scores_c.masked_fill(~causal_ok.unsqueeze(0), -float("inf"))

        if indexer.is_candidate_source:
            cand_blk_c = _select_candidate_block_mask(
                scores_c, comp_lens_c, indexer.candidate_topk_blocks, indexer.candidate_block_size
            )
            cand_chunks.append(cand_blk_c)
        elif indexer.uses_candidates and shared_candidates is not None:
            cand_slice = shared_candidates[:, q0:q1, :]
            if cand_slice.shape[-1] == t_comp:
                cand_mask_c = cand_slice
            else:
                cand_mask_c = cand_slice.repeat_interleave(indexer.candidate_block_size, dim=-1)[..., :t_comp]
            scores_c = scores_c.masked_fill(~cand_mask_c, -float("inf"))

        if k_eff == 0:
            pos_idx_chunks.append(torch.empty((bsz, qc, 0), dtype=torch.int32, device=device))
        else:
            _, tk_raw = torch.topk(scores_c, k=k_eff, dim=-1, sorted=True)
            idxs_pos = tk_raw.sort(dim=-1).values
            idxs_pos = torch.where(
                idxs_pos < comp_lens_c.unsqueeze(0), idxs_pos, torch.full_like(idxs_pos, -1)
            ).int()
            pos_idx_chunks.append(idxs_pos)

    topk_pos = pos_idx_chunks[0] if len(pos_idx_chunks) == 1 else torch.cat(pos_idx_chunks, dim=1)
    candidates_out = (
        (cand_chunks[0] if len(cand_chunks) == 1 else torch.cat(cand_chunks, dim=1))
        if indexer.is_candidate_source and cand_chunks
        else shared_candidates
    )
    return topk_pos, index_k_full, candidates_out


def _attn_forward_cached(
    attn: DeepSeekV41MLAAttention,
    x: torch.Tensor,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    pos_start: int,
    cache: MLAKVCache,
    shared_compress_kv: torch.Tensor | None,
    shared_topk_idxs: torch.Tensor | None,
    shared_index_k: torch.Tensor | None,
    shared_candidates: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Exact incremental `DeepSeekV41MLAAttention` forward updating `cache` in-place."""
    bsz, s_new, _ = x.shape
    device = x.device
    rd = attn.rope_head_dim
    lid = attn.layer_id
    pos_end = pos_start + s_new

    cos_cur = cos_all[pos_start:pos_end]
    sin_cur = sin_all[pos_start:pos_end]

    qr = attn.q_norm(attn.wq_a(x.to(attn.wq_a.weight.dtype)))
    q = attn.wq_b(qr).unflatten(-1, (attn.n_heads, attn.head_dim))
    q_nope, q_rope = q[..., :-rd], _apply_rope(q[..., -rd:], cos_cur, sin_cur)
    q = torch.cat((q_nope, q_rope), dim=-1)

    wkv_new = attn.kv_norm(attn.wkv(x))
    kv_nope, kv_rope = wkv_new[..., :-rd], _apply_rope(wkv_new[..., -rd:], cos_cur, sin_cur)
    wkv_new = torch.cat((kv_nope, kv_rope), dim=-1)

    if lid not in cache.window_kv:
        cache.window_kv[lid] = SlidingWindowBuffer(
            bsz,
            attn.head_dim,
            attn.window_size,
            dtype=wkv_new.dtype,
            device=device,
        )
    win_buf = cache.window_kv[lid]
    win_ctx, win_start_pos = win_buf.append_and_view(wkv_new)
    if s_new == 1:
        w_eff = min(pos_end, attn.window_size)
        win_idxs = torch.empty((bsz, 1, w_eff), dtype=torch.int32, device=device)
    else:
        win_idxs = _build_local_window_idxs(
            attn.window_size,
            bsz,
            pos_start,
            s_new,
            win_start_pos,
            int(win_ctx.shape[1]),
            device,
        )

    compress_kv_out = shared_compress_kv
    index_k_out = shared_index_k
    topk_out = shared_topk_idxs
    cand_out = shared_candidates

    if attn.compress_ratio > 0:
        new_latent_pre_rope: torch.Tensor | None = None
        prev_t_comp = 0
        if attn.is_kv_source:
            new_latent_pre_rope, prev_t_comp = _compress_latent_incremental(attn, x, cache)

        if attn.is_index_source and attn.indexer is not None:
            topk_out, index_k_out, cand_out = _indexer_incremental(
                attn.indexer,
                x,
                qr,
                new_latent_pre_rope,
                prev_t_comp,
                cos_all,
                sin_all,
                pos_start,
                cache,
                shared_index_k=shared_index_k,
                shared_candidates=shared_candidates,
            )

        if attn.is_kv_source:
            if lid not in cache.compress_kv:
                init_cap = max(
                    64,
                    prev_t_comp + (0 if new_latent_pre_rope is None else int(new_latent_pre_rope.shape[1])) + 64,
                )
                cache.compress_kv[lid] = GrowableSeqBuffer(
                    bsz,
                    attn.head_dim,
                    init_cap,
                    dtype=x.dtype,
                    device=device,
                )
            comp_buf = cache.compress_kv[lid]
            if new_latent_pre_rope is not None and new_latent_pre_rope.shape[1] > 0:
                n_new_c = int(new_latent_pre_rope.shape[1])
                c_pos = (
                    torch.arange(prev_t_comp, prev_t_comp + n_new_c, device=device, dtype=torch.long)
                    * attn.compress_ratio
                )
                ln, lr = (
                    new_latent_pre_rope[..., :-rd],
                    _apply_rope(new_latent_pre_rope[..., -rd:], cos_all[c_pos], sin_all[c_pos]),
                )
                new_comp_rot = torch.cat((ln, lr), dim=-1)
                compress_kv_out = comp_buf.append(new_comp_rot)
            else:
                compress_kv_out = comp_buf.view()

    o = _sparse_mqa_attention_split_kv(
        q,
        win_ctx,
        win_idxs,
        compress_kv_out if attn.compress_ratio > 0 else None,
        topk_out if attn.compress_ratio > 0 else None,
        attn.attn_sink,
        attn.softmax_scale,
        q_chunk=attn.cfg.attn_q_chunk_size,
    )
    win_buf.trim_to_window_()

    o_nope, o_rope = o[..., :-rd], _apply_rope(o[..., -rd:], cos_cur, sin_cur, inverse=True)
    o = torch.cat((o_nope, o_rope), dim=-1)
    o = o.reshape(bsz, s_new, attn.o_groups, -1)
    o = attn.wo_a(o)
    out = attn.wo_b(o.flatten(2))
    return out, compress_kv_out, topk_out, index_k_out, cand_out


def _forward_chunk_with_cache(
    student: DeepSeekV41TrellisV2Student,
    token_ids: torch.Tensor,
    cache: MLAKVCache,
    *,
    engram_embeds: dict[int, torch.Tensor] | None = None,
    capture_routing: bool = False,
) -> torch.Tensor:
    """Process a chunk `[B, S_new]` starting at `cache.seq_len`, updating `cache` in-place.

    Returns normalized pre-head hidden states `[B, S_new, H]`.
    """
    bsz, s_new = token_ids.shape
    device = token_ids.device
    pos_start = cache.seq_len
    pos_end = pos_start + s_new

    cos_base, sin_base = student._get_rope_pair(0, pos_end, device)
    cos_comp, sin_comp = student._get_rope_pair(1, pos_end, device)

    h_emb = student.embed(token_ids)
    h = h_emb.unsqueeze(2).repeat(1, 1, student.cfg.hc_mult, 1)
    pre_mix = make_identity_pre_mix(bsz, s_new, student.cfg.hc_mult, device)

    compress_kv: torch.Tensor | None = None
    topk_idxs: torch.Tensor | None = None
    index_k: torch.Tensor | None = None
    candidates: torch.Tensor | None = None

    if capture_routing:
        cache.last_routing_indices = {}

    for lid, blk in enumerate(student.layers):
        cos_l, sin_l = (cos_comp, sin_comp) if blk.attn.compress_ratio > 0 else (cos_base, sin_base)

        eng_emb = None if engram_embeds is None else engram_embeds.get(lid)
        if blk.engram is not None and eng_emb is None and blk.engram.embed_table is not None:
            eng_emb = blk.engram.lookup(token_ids)
        if blk.engram is not None and eng_emb is not None:
            h = blk.engram(h, eng_emb)

        res_attn = h
        attn_pre, attn_post, attn_comb = blk._hc_mixes(h, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)
        x_attn_in = blk.attn_norm(blk._hc_pre(h, pre_mix))
        x_attn_out, compress_kv, topk_idxs, index_k, candidates = _attn_forward_cached(
            blk.attn,
            x_attn_in,
            cos_l,
            sin_l,
            pos_start,
            cache,
            compress_kv,
            topk_idxs,
            index_k,
            candidates,
        )
        h = blk._hc_post(x_attn_out, res_attn, attn_post, attn_comb)

        res_ffn = h
        ffn_pre, ffn_post, ffn_comb = blk._hc_mixes(h, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)
        x_ffn_in = blk.ffn_norm(blk._hc_pre(h, attn_pre))
        x_ffn_out = blk.ffn(x_ffn_in)
        h = blk._hc_post(x_ffn_out, res_ffn, ffn_post, ffn_comb)
        pre_mix = ffn_pre

        if capture_routing and blk.ffn.last_routing_indices is not None:
            cache.last_routing_indices[lid] = blk.ffn.last_routing_indices.detach()

    h_out = DeepSeekV41Block._hc_pre(h, pre_mix)
    final_h = student.final_norm(h_out)
    cache.seq_len = pos_end
    cache.last_step_hidden = final_h
    return final_h


@torch.no_grad()
def prefill_and_init_cache(
    student: DeepSeekV41TrellisV2Student,
    prompt_ids: torch.Tensor,
    *,
    engram_provider: Any | None = None,
    max_prefill_tokens: int = DEFAULT_MAX_PREFILL_TOKENS,
    capture_routing: bool = False,
) -> tuple[torch.Tensor, MLAKVCache]:
    """Prefill `prompt_ids [B, P]` and initialize an exact `MLAKVCache` for incremental decoding.

    When `B * P > max_prefill_tokens` (default `16,384`), prefills in causal sequence chunks of
    width `max(1, max_prefill_tokens // B)` so peak activation memory stays strictly bounded while
    producing mathematically identical hidden states and KV cache entries.

    Returns `(last_hidden [B, H], kv_cache)`.
    """
    if prompt_ids.ndim != 2 or prompt_ids.shape[1] < 1:
        raise ValueError(f"prompt_ids must have shape [B, P] with P >= 1, got {tuple(prompt_ids.shape)}")
    was_training = student.training
    student.eval()
    dev = next(student.parameters()).device
    ids = prompt_ids.to(device=dev, dtype=torch.long)
    bsz, prompt_len = ids.shape

    h_dtype = student.embed.weight.dtype
    cache = MLAKVCache(batch_size=bsz, device=dev, dtype=h_dtype, seq_len=0)

    max_ng = max(1, int(getattr(student.cfg, "engram_max_ngram_size", 4)))
    all_engram = engram_provider.lookup(ids, device=dev) if engram_provider is not None else None

    chunk_s = prompt_len if (bsz * prompt_len) <= max_prefill_tokens else max(1, int(max_prefill_tokens) // max(1, bsz))
    last_final_h: torch.Tensor | None = None
    routing_chunks: dict[int, list[torch.Tensor]] = {}

    for s0 in range(0, prompt_len, chunk_s):
        s1 = min(prompt_len, s0 + chunk_s)
        sub_ids = ids[:, s0:s1]
        sub_engram = (
            None
            if all_engram is None
            else {lid: emb[:, s0:s1, :] for lid, emb in all_engram.items()}
        )
        chunk_h = _forward_chunk_with_cache(
            student,
            sub_ids,
            cache,
            engram_embeds=sub_engram,
            capture_routing=capture_routing,
        )
        last_final_h = chunk_h
        if capture_routing:
            for lid, r_idx in cache.last_routing_indices.items():
                routing_chunks.setdefault(lid, []).append(r_idx.view(bsz, s1 - s0, -1))

    if capture_routing and routing_chunks:
        cache.last_routing_indices = {
            lid: torch.cat(parts, dim=1).reshape(bsz * prompt_len, -1)
            for lid, parts in routing_chunks.items()
        }

    cache.recent_token_ids = ids[:, -max_ng:].detach().clone()

    if was_training:
        student.train()
    assert last_final_h is not None
    return last_final_h[:, -1, :], cache


@torch.no_grad()
def decode_step_with_cache(
    student: DeepSeekV41TrellisV2Student,
    next_token_ids: torch.Tensor,
    kv_cache: MLAKVCache,
    *,
    recent_token_ids: torch.Tensor | None = None,
    engram_provider: Any | None = None,
    capture_routing: bool = False,
) -> torch.Tensor:
    """Decode `next_token_ids` (`[B, 1]` or `[B]` or `[B, K]`) updating `kv_cache` in-place.

    Returns `last_hidden [B, H]` for the final decoded position.

    Engram n-gram context handling:
    - If `engram_provider` is provided, computes exact n-gram hashes using the rolling
      `engram_max_ngram_size` window ending at `next_token_ids` (from `recent_token_ids` if
      supplied and ending with `next_token_ids`, otherwise from `kv_cache.recent_token_ids`
      concatenated with `next_token_ids`).
    """
    was_training = student.training
    student.eval()
    dev = kv_cache.device

    if next_token_ids.ndim == 1:
        tok = next_token_ids.unsqueeze(1).to(device=dev, dtype=torch.long)
    elif next_token_ids.ndim == 2:
        tok = next_token_ids.to(device=dev, dtype=torch.long)
    else:
        raise ValueError(f"next_token_ids must be 1D [B] or 2D [B, K], got {tuple(next_token_ids.shape)}")

    bsz, s_new = tok.shape
    if bsz != kv_cache.batch_size:
        raise ValueError(f"Batch size mismatch: next_token_ids B={bsz} != kv_cache.batch_size={kv_cache.batch_size}")

    max_ng = max(1, int(getattr(student.cfg, "engram_max_ngram_size", 4)))
    ctx_window_len = max_ng + s_new - 1

    if recent_token_ids is not None:
        rec = recent_token_ids.to(device=dev, dtype=torch.long)
        if rec.ndim != 2 or rec.shape[0] != bsz:
            raise ValueError(f"recent_token_ids must have shape [B, L] with B={bsz}, got {tuple(rec.shape)}")
        if engram_provider is not None:
            # Support callers passing history either ending with `tok` or immediately preceding `tok`.
            if rec.shape[1] >= s_new and torch.equal(rec[:, -s_new:], tok):
                eng_ctx_ids = rec[:, -ctx_window_len:]
            else:
                eng_ctx_ids = torch.cat((rec[:, -(max_ng - 1) :] if max_ng > 1 else rec[:, :0], tok), dim=1)
        else:
            eng_ctx_ids = rec[:, -ctx_window_len:]
    elif kv_cache.recent_token_ids is not None:
        eng_ctx_ids = torch.cat((kv_cache.recent_token_ids, tok), dim=1)[:, -ctx_window_len:]
    else:
        eng_ctx_ids = tok

    kv_cache.recent_token_ids = eng_ctx_ids[:, -max_ng:].detach().clone()

    step_engram: dict[int, torch.Tensor] | None = None
    if engram_provider is not None:
        raw_eng = engram_provider.lookup(eng_ctx_ids, device=dev)
        step_engram = {lid: emb[:, -s_new:, :] for lid, emb in raw_eng.items()}

    final_h = _forward_chunk_with_cache(
        student,
        tok,
        kv_cache,
        engram_embeds=step_engram,
        capture_routing=capture_routing,
    )

    if was_training:
        student.train()
    return final_h[:, -1, :]
