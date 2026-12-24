"""Memory-efficient Tiled Cut Cross-Entropy, Tiled KL/Skew-JSD, SmoothNucleusTV, HMSE, and DSA IndexerAux.

Designed for large-vocabulary (vocab = 129,280) long-context (8K-16K) distillation on 8x H100 80GB HBM3.
Streaming over token tiles (B_n) and vocabulary tiles (B_v) keeps peak logit tile memory under 128 MiB
(16-32 MiB at default tile sizes) instead of >10 GiB for materialized [N, V] FP32 logits.

References:
- Cut Cross-Entropy (arXiv:2411.09009): tiled log-sum-exp forward and recomputed tiled gradient backward.
- DeepSeek Sparse Attention (DSA): top-512 compressed-KV indexer distillation weighted on pos > 1024.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


KLMode = Literal["forward_kl", "reverse_kl", "skew_jsd", "mixture_jsd"]

# Peak logit budget guard: 128 MiB across student + teacher active tiles
MAX_TILE_LOGIT_BYTES = 128 * 1024 * 1024


def estimate_tiled_logit_peak_bytes(
    block_n: int,
    block_v: int,
    *,
    num_live_tiles: int = 2,
    dtype_bytes: int = 4,
) -> int:
    """Return exact peak bytes held by active [block_n, block_v] logit tiles."""
    return int(block_n) * int(block_v) * int(num_live_tiles) * int(dtype_bytes)


def _auto_tile_sizes(
    n_tokens: int,
    vocab_size: int,
    block_n: int,
    block_v: int,
    *,
    num_live_tiles: int = 2,
    max_bytes: int = MAX_TILE_LOGIT_BYTES,
) -> tuple[int, int]:
    """Clamp (block_n, block_v) so active FP32 logit tiles stay strictly below max_bytes."""
    bn = max(1, min(block_n, n_tokens))
    bv = max(1, min(block_v, vocab_size))
    while estimate_tiled_logit_peak_bytes(bn, bv, num_live_tiles=num_live_tiles, dtype_bytes=4) >= max_bytes:
        if bv >= bn and bv > 256:
            bv = max(256, bv // 2)
        elif bn > 64:
            bn = max(64, bn // 2)
        else:
            break
    return bn, bv


def _triton_usable(t: torch.Tensor) -> bool:
    return _HAS_TRITON and t.is_cuda


if _HAS_TRITON:

    @triton.jit
    def _online_lse_update_kernel(
        logits_ptr,
        m_ptr,
        l_ptr,
        n_rows,
        n_cols,
        stride_row,
        inv_temp,
        BLOCK_V: tl.constexpr,
    ):
        """Update running (m, l) online log-sum-exp statistics across a [n_rows, n_cols] logit tile."""
        row = tl.program_id(0)
        if row >= n_rows:
            return
        m_prev = tl.load(m_ptr + row).to(tl.float32)
        l_prev = tl.load(l_ptr + row).to(tl.float32)

        row_base = logits_ptr + row.to(tl.int64) * stride_row
        # Pass 1 over columns inside the tile to find tile max
        m_tile = tl.full((), -float("inf"), dtype=tl.float32)
        for col_start in range(0, n_cols, BLOCK_V):
            offs = col_start + tl.arange(0, BLOCK_V)
            mask = offs < n_cols
            val = tl.load(row_base + offs, mask=mask, other=-float("inf")).to(tl.float32) * inv_temp
            m_tile = tl.maximum(m_tile, tl.max(val, axis=0))

        m_new = tl.maximum(m_prev, m_tile)
        # Guard -inf - (-inf) on the very first tile
        scale_prev = tl.where(l_prev > 0.0, tl.exp(m_prev - m_new), 0.0)
        acc = l_prev * scale_prev

        for col_start in range(0, n_cols, BLOCK_V):
            offs = col_start + tl.arange(0, BLOCK_V)
            mask = offs < n_cols
            val = tl.load(row_base + offs, mask=mask, other=-float("inf")).to(tl.float32) * inv_temp
            acc += tl.sum(tl.where(mask, tl.exp(val - m_new), 0.0), axis=0)

        tl.store(m_ptr + row, m_new)
        tl.store(l_ptr + row, acc)

    @triton.jit
    def _tiled_kl_loss_inplace_grad_kernel(
        zs_ptr,  # [n_rows, n_cols] f32 (overwritten in-place with grad_zs when WRITE_GRAD=1)
        zt_ptr,  # [n_rows, n_cols] f32
        lse_s_ptr,  # [n_rows] f32
        lse_t_ptr,  # [n_rows] f32
        es_ptr,  # [n_rows] f32 (E_S = D_KL(p_S || p_T) or D_KL(p_S || M_beta))
        tok_w_ptr,  # [n_rows] f32
        row_loss_ptr,  # [n_rows] f32 (accumulated in-place)
        n_rows,
        n_cols,
        stride_s,
        stride_t,
        inv_temp,
        alpha_rev,
        MODE: tl.constexpr,  # 0=fwd_kl, 1=rev_kl, 2=skew_jsd, 3=mixture_jsd
        WRITE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Compute exact per-tile KL contribution and optionally overwrite zs_ptr with dL/dz_s."""
        row = tl.program_id(0)
        if row >= n_rows:
            return
        lse_s = tl.load(lse_s_ptr + row).to(tl.float32)
        lse_t = tl.load(lse_t_ptr + row).to(tl.float32)
        e_s = tl.load(es_ptr + row).to(tl.float32)
        w_tok = tl.load(tok_w_ptr + row).to(tl.float32)

        s_base = zs_ptr + row.to(tl.int64) * stride_s
        t_base = zt_ptr + row.to(tl.int64) * stride_t

        loss_acc = tl.full((), 0.0, dtype=tl.float32)
        log_alpha = tl.log(tl.maximum(alpha_rev, 1e-30))
        log_one_minus = tl.log(tl.maximum(1.0 - alpha_rev, 1e-30))

        for col_start in range(0, n_cols, BLOCK_V):
            offs = col_start + tl.arange(0, BLOCK_V)
            mask = offs < n_cols
            zs = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32) * inv_temp
            zt = tl.load(t_base + offs, mask=mask, other=0.0).to(tl.float32) * inv_temp

            log_ps = zs - lse_s
            log_pt = zt - lse_t
            ps = tl.where(mask, tl.exp(log_ps), 0.0)
            pt = tl.where(mask, tl.exp(log_pt), 0.0)

            if MODE == 0:  # forward_kl: sum pt * (log_pt - log_ps)
                term = tl.where(pt > 0.0, pt * (log_pt - log_ps), 0.0)
                loss_acc += tl.sum(term, axis=0)
                if WRITE_GRAD:
                    gz = (ps - pt) * (w_tok * inv_temp)
                    tl.store(s_base + offs, gz, mask=mask)
            elif MODE == 1:  # reverse_kl: sum ps * (log_ps - log_pt)
                diff = log_ps - log_pt
                term = tl.where(ps > 0.0, ps * diff, 0.0)
                loss_acc += tl.sum(term, axis=0)
                if WRITE_GRAD:
                    gz = ps * (diff - e_s) * (w_tok * inv_temp)
                    tl.store(s_base + offs, gz, mask=mask)
            elif MODE == 2:  # skew_jsd: alpha_rev * KL(S||T) + (1 - alpha_rev) * KL(T||S)
                diff = log_ps - log_pt
                fwd_term = tl.where(pt > 0.0, pt * (-diff), 0.0)
                rev_term = tl.where(ps > 0.0, ps * diff, 0.0)
                loss_acc += tl.sum(alpha_rev * rev_term + (1.0 - alpha_rev) * fwd_term, axis=0)
                if WRITE_GRAD:
                    g_rev = ps * (diff - e_s)
                    g_fwd = ps - pt
                    gz = (alpha_rev * g_rev + (1.0 - alpha_rev) * g_fwd) * (w_tok * inv_temp)
                    tl.store(s_base + offs, gz, mask=mask)
            else:  # MODE == 3: mixture_jsd via exact FP32 logaddexp (zero underflow)
                la = log_ps + log_alpha
                lb = log_pt + log_one_minus
                mx = tl.maximum(la, lb)
                log_m = tl.where(
                    alpha_rev <= 0.0,
                    log_pt,
                    tl.where(alpha_rev >= 1.0, log_ps, mx + tl.log(tl.exp(la - mx) + tl.exp(lb - mx))),
                )
                rev_m = tl.where(ps > 0.0, ps * (log_ps - log_m), 0.0)
                fwd_m = tl.where(pt > 0.0, pt * (log_pt - log_m), 0.0)
                loss_acc += tl.sum(alpha_rev * rev_m + (1.0 - alpha_rev) * fwd_m, axis=0)
                if WRITE_GRAD:
                    gz = alpha_rev * ps * ((log_ps - log_m) - e_s) * (w_tok * inv_temp)
                    tl.store(s_base + offs, gz, mask=mask)

        if not WRITE_GRAD:
            prev = tl.load(row_loss_ptr + row).to(tl.float32)
            tl.store(row_loss_ptr + row, prev + loss_acc)


def _update_online_lse(
    z_tile: torch.Tensor,
    m: torch.Tensor,
    l: torch.Tensor,
    inv_temp: float,
) -> None:
    """In-place update of (m, l) online log-sum-exp buffers for a [B_n, B_v] FP32 logit tile."""
    if _triton_usable(z_tile) and z_tile.is_contiguous():
        n_rows, n_cols = z_tile.shape
        block_v = 1024 if n_cols >= 1024 else triton.next_power_of_2(max(64, n_cols))
        _online_lse_update_kernel[(n_rows,)](
            z_tile,
            m,
            l,
            n_rows,
            n_cols,
            z_tile.stride(0),
            float(inv_temp),
            BLOCK_V=block_v,
            num_warps=4,
        )
        return
    z_scaled = z_tile if inv_temp == 1.0 else z_tile * inv_temp
    m_tile = z_scaled.amax(dim=-1)
    m_new = torch.maximum(m, m_tile)
    scale_prev = torch.where(l > 0.0, torch.exp(m - m_new), torch.zeros_like(m))
    l.mul_(scale_prev).add_(torch.exp(z_scaled - m_new.unsqueeze(-1)).sum(dim=-1))
    m.copy_(m_new)


def _sync_lse_across_vocab_pg(
    m_local: torch.Tensor,
    l_local: torch.Tensor,
    vocab_pg: dist.ProcessGroup | None,
) -> torch.Tensor:
    """Reduce local (m, l) across a vocab-parallel ProcessGroup into exact global log-sum-exp."""
    if vocab_pg is None or not dist.is_initialized() or dist.get_world_size(vocab_pg) <= 1:
        return m_local + torch.log(l_local.clamp_min(1e-38))
    m_global = m_local.clone()
    dist.all_reduce(m_global, op=dist.ReduceOp.MAX, group=vocab_pg)
    l_rescaled = l_local * torch.exp(m_local - m_global)
    dist.all_reduce(l_rescaled, op=dist.ReduceOp.SUM, group=vocab_pg)
    return m_global + torch.log(l_rescaled.clamp_min(1e-38))


def _normalize_token_weights(
    n_tokens: int,
    token_weights: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Return per-token weights summing to 1.0 (or 0.0 if all masked) and total raw weight."""
    if token_weights is None:
        w = torch.full((n_tokens,), 1.0 / max(1, n_tokens), dtype=torch.float32, device=device)
        return w, float(n_tokens)
    w_raw = token_weights.reshape(-1).to(device=device, dtype=torch.float32)
    assert w_raw.numel() == n_tokens, f"token_weights length {w_raw.numel()} != {n_tokens}"
    denom = float(w_raw.sum(dtype=torch.float64).item())
    if denom <= 0.0:
        return torch.zeros_like(w_raw), 0.0
    return w_raw / denom, denom


def _exact_log_mixture(log_ps: torch.Tensor, log_pt: torch.Tensor, alpha_rev: float) -> torch.Tensor:
    """Compute log(alpha_rev * exp(log_ps) + (1 - alpha_rev) * exp(log_pt)) in FP32 via exact logaddexp."""
    if alpha_rev <= 0.0:
        return log_pt
    if alpha_rev >= 1.0:
        return log_ps
    return torch.logaddexp(log_ps + math.log(alpha_rev), log_pt + math.log(1.0 - alpha_rev))


def _tile_matmul_f32(h_tile: torch.Tensor, w_tile: torch.Tensor) -> torch.Tensor:
    """Compute [B_n, H] @ [B_v, H]^T in native precision (FP32 if inputs FP32, else BF16->FP32)."""
    if h_tile.dtype == torch.float32 and w_tile.dtype == torch.float32:
        return F.linear(h_tile, w_tile)
    if h_tile.dtype == w_tile.dtype:
        return F.linear(h_tile, w_tile).float()
    return F.linear(h_tile.float(), w_tile.float())


_KL_MODE_ID: dict[str, int] = {
    "forward_kl": 0,
    "reverse_kl": 1,
    "skew_jsd": 2,
    "mixture_jsd": 3,
}


class _TiledKLFunction(torch.autograd.Function):
    """Memory-bounded exact Tiled Forward/Reverse/Skew-JSD/Mixture-JSD KL over [N, H] x [V, H].

    Peak logit memory is bounded by 2 * block_n * block_v * 4 bytes (< 128 MiB).
    Saves only [N, H], [V, H], and O(N) scalar buffers (lse_s, lse_t, e_s, norm_w); never [N, V].
    """

    @staticmethod
    def forward(
        ctx,
        h_s: torch.Tensor,
        w_s: torch.Tensor,
        h_t: torch.Tensor,
        w_t: torch.Tensor,
        token_weights: torch.Tensor | None,
        mode: str,
        temperature: float,
        alpha_reverse: float,
        block_n: int,
        block_v: int,
        vocab_pg: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        if mode not in _KL_MODE_ID:
            raise ValueError(f"unsupported KL mode {mode!r}; expected one of {tuple(_KL_MODE_ID)}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if not (0.0 <= alpha_reverse <= 1.0):
            raise ValueError(f"alpha_reverse must lie in [0, 1], got {alpha_reverse}")

        orig_shape = h_s.shape[:-1]
        h_s_2d = h_s.reshape(-1, h_s.shape[-1]).contiguous()
        h_t_2d = h_t.detach().reshape(-1, h_t.shape[-1]).contiguous()
        w_s_c = w_s.contiguous()
        w_t_c = w_t.detach().contiguous()

        n_tok, hidden = h_s_2d.shape
        v_local = w_s_c.shape[0]
        assert h_t_2d.shape == (n_tok, hidden), f"h_t shape {h_t_2d.shape} != {(n_tok, hidden)}"
        assert w_s_c.shape == (v_local, hidden) and w_t_c.shape == (v_local, hidden)

        bn, bv = _auto_tile_sizes(n_tok, v_local, block_n, block_v, num_live_tiles=2)
        device = h_s_2d.device
        inv_temp = 1.0 / float(temperature)
        mode_id = _KL_MODE_ID[mode]

        norm_w, total_w = _normalize_token_weights(n_tok, token_weights, device)
        lse_s = torch.empty((n_tok,), dtype=torch.float32, device=device)
        lse_t = torch.empty((n_tok,), dtype=torch.float32, device=device)
        # e_s holds E_{p_S}[log p_S - log p_T] for reverse_kl/skew_jsd, or E_{p_S}[log p_S - log M] for mixture_jsd
        e_s = torch.zeros((n_tok,), dtype=torch.float32, device=device)
        row_loss = torch.zeros((n_tok,), dtype=torch.float32, device=device)

        if total_w == 0.0:
            ctx.save_for_backward(h_s_2d, w_s_c, h_t_2d, w_t_c, lse_s, lse_t, e_s, norm_w)
            ctx.meta = (orig_shape, mode, temperature, alpha_reverse, bn, bv, vocab_pg, False)
            return torch.zeros((), dtype=torch.float32, device=device)

        need_es = mode_id in (1, 2, 3)

        # Pass 1: exact online log-sum-exp for student and teacher across vocab tiles
        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            c = ne - ns
            hs_c = h_s_2d[ns:ne]
            ht_c = h_t_2d[ns:ne]
            ms = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
            ls = torch.zeros((c,), dtype=torch.float32, device=device)
            mt = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
            lt = torch.zeros((c,), dtype=torch.float32, device=device)
            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                zs_tile = _tile_matmul_f32(hs_c, w_s_c[vs:ve])
                zt_tile = _tile_matmul_f32(ht_c, w_t_c[vs:ve])
                _update_online_lse(zs_tile, ms, ls, inv_temp)
                _update_online_lse(zt_tile, mt, lt, inv_temp)
                del zs_tile, zt_tile
            lse_s[ns:ne] = _sync_lse_across_vocab_pg(ms, ls, vocab_pg)
            lse_t[ns:ne] = _sync_lse_across_vocab_pg(mt, lt, vocab_pg)

        # Pass 2: exact per-row divergence and e_s accumulation across vocab tiles
        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            hs_c = h_s_2d[ns:ne]
            ht_c = h_t_2d[ns:ne]
            lse_s_c = lse_s[ns:ne]
            lse_t_c = lse_t[ns:ne]
            es_c = e_s[ns:ne]
            rl_c = row_loss[ns:ne]
            w_c = norm_w[ns:ne]
            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                zs_tile = _tile_matmul_f32(hs_c, w_s_c[vs:ve])
                zt_tile = _tile_matmul_f32(ht_c, w_t_c[vs:ve])
                if _triton_usable(zs_tile) and zs_tile.is_contiguous() and zt_tile.is_contiguous() and not need_es:
                    block_v_tr = 1024 if (ve - vs) >= 1024 else triton.next_power_of_2(max(64, ve - vs))
                    _tiled_kl_loss_inplace_grad_kernel[(ne - ns,)](
                        zs_tile,
                        zt_tile,
                        lse_s_c,
                        lse_t_c,
                        es_c,
                        w_c,
                        rl_c,
                        ne - ns,
                        ve - vs,
                        zs_tile.stride(0),
                        zt_tile.stride(0),
                        inv_temp,
                        float(alpha_reverse),
                        MODE=mode_id,
                        WRITE_GRAD=0,
                        BLOCK_V=block_v_tr,
                        num_warps=4,
                    )
                else:
                    if inv_temp != 1.0:
                        zs_tile = zs_tile * inv_temp
                        zt_tile = zt_tile * inv_temp
                    log_ps = zs_tile - lse_s_c.unsqueeze(-1)
                    log_pt = zt_tile - lse_t_c.unsqueeze(-1)
                    ps = torch.exp(log_ps)
                    pt = torch.exp(log_pt)
                    if mode_id == 0:
                        term = torch.where(pt > 0.0, pt * (log_pt - log_ps), torch.zeros_like(pt))
                        rl_c.add_(term.sum(dim=-1, dtype=torch.float64).float())
                    elif mode_id == 1:
                        rev_t = torch.where(ps > 0.0, ps * (log_ps - log_pt), torch.zeros_like(ps))
                        rev_sum = rev_t.sum(dim=-1, dtype=torch.float64).float()
                        es_c.add_(rev_sum)
                        rl_c.add_(rev_sum)
                    elif mode_id == 2:
                        diff = log_ps - log_pt
                        rev_sum = torch.where(ps > 0.0, ps * diff, torch.zeros_like(ps)).sum(dim=-1, dtype=torch.float64).float()
                        fwd_sum = torch.where(pt > 0.0, pt * (-diff), torch.zeros_like(pt)).sum(dim=-1, dtype=torch.float64).float()
                        es_c.add_(rev_sum)
                        rl_c.add_(alpha_reverse * rev_sum + (1.0 - alpha_reverse) * fwd_sum)
                    else:
                        log_m = _exact_log_mixture(log_ps, log_pt, alpha_reverse)
                        rev_m = torch.where(ps > 0.0, ps * (log_ps - log_m), torch.zeros_like(ps)).sum(dim=-1, dtype=torch.float64).float()
                        fwd_m = torch.where(pt > 0.0, pt * (log_pt - log_m), torch.zeros_like(pt)).sum(dim=-1, dtype=torch.float64).float()
                        es_c.add_(rev_m)
                        rl_c.add_(alpha_reverse * rev_m + (1.0 - alpha_reverse) * fwd_m)
                del zs_tile, zt_tile

        if vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
            dist.all_reduce(row_loss, op=dist.ReduceOp.SUM, group=vocab_pg)
            if need_es:
                dist.all_reduce(e_s, op=dist.ReduceOp.SUM, group=vocab_pg)

        total_loss = (row_loss.double() * norm_w.double()).sum().float()

        ctx.save_for_backward(h_s_2d, w_s_c, h_t_2d, w_t_c, lse_s, lse_t, e_s, norm_w)
        ctx.meta = (orig_shape, mode, temperature, alpha_reverse, bn, bv, vocab_pg, True)
        return total_loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_s_2d, w_s_c, h_t_2d, w_t_c, lse_s, lse_t, e_s, norm_w = ctx.saved_tensors
        orig_shape, mode, temperature, alpha_reverse, bn, bv, vocab_pg, active = ctx.meta

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not active or (not need_dh and not need_dw):
            dh = torch.zeros_like(h_s_2d).view(*orig_shape, h_s_2d.shape[-1]) if need_dh else None
            dw = torch.zeros_like(w_s_c) if need_dw else None
            return dh, dw, None, None, None, None, None, None, None, None, None

        n_tok, hidden = h_s_2d.shape
        v_local = w_s_c.shape[0]
        inv_temp = 1.0 / float(temperature)
        mode_id = _KL_MODE_ID[mode]
        g_scale = grad_out.float()
        eff_w = norm_w * g_scale

        grad_h_s = torch.zeros((n_tok, hidden), dtype=torch.float32, device=h_s_2d.device) if need_dh else None
        grad_w_s = torch.zeros((v_local, hidden), dtype=torch.float32, device=w_s_c.device) if need_dw else None
        dummy_loss = torch.empty((1,), dtype=torch.float32, device=h_s_2d.device)

        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            hs_c = h_s_2d[ns:ne]
            ht_c = h_t_2d[ns:ne]
            lse_s_c = lse_s[ns:ne]
            lse_t_c = lse_t[ns:ne]
            es_c = e_s[ns:ne]
            w_c = eff_w[ns:ne]
            hs_f32 = hs_c.float() if need_dw else None

            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                ws_v = w_s_c[vs:ve]
                zs_tile = _tile_matmul_f32(hs_c, ws_v)
                zt_tile = _tile_matmul_f32(ht_c, w_t_c[vs:ve])

                if _triton_usable(zs_tile) and zs_tile.is_contiguous() and zt_tile.is_contiguous():
                    block_v_tr = 1024 if (ve - vs) >= 1024 else triton.next_power_of_2(max(64, ve - vs))
                    _tiled_kl_loss_inplace_grad_kernel[(ne - ns,)](
                        zs_tile,
                        zt_tile,
                        lse_s_c,
                        lse_t_c,
                        es_c,
                        w_c,
                        dummy_loss,
                        ne - ns,
                        ve - vs,
                        zs_tile.stride(0),
                        zt_tile.stride(0),
                        inv_temp,
                        float(alpha_reverse),
                        MODE=mode_id,
                        WRITE_GRAD=1,
                        BLOCK_V=block_v_tr,
                        num_warps=4,
                    )
                    grad_z = zs_tile
                else:
                    if inv_temp != 1.0:
                        zs_tile = zs_tile * inv_temp
                        zt_tile = zt_tile * inv_temp
                    log_ps = zs_tile - lse_s_c.unsqueeze(-1)
                    log_pt = zt_tile - lse_t_c.unsqueeze(-1)
                    ps = torch.exp(log_ps)
                    pt = torch.exp(log_pt)
                    scale_row = (w_c * inv_temp).unsqueeze(-1)
                    if mode_id == 0:
                        grad_z = (ps - pt) * scale_row
                    elif mode_id == 1:
                        grad_z = ps * ((log_ps - log_pt) - es_c.unsqueeze(-1)) * scale_row
                    elif mode_id == 2:
                        diff = log_ps - log_pt
                        g_rev = ps * (diff - es_c.unsqueeze(-1))
                        g_fwd = ps - pt
                        grad_z = (alpha_reverse * g_rev + (1.0 - alpha_reverse) * g_fwd) * scale_row
                    else:
                        log_m = _exact_log_mixture(log_ps, log_pt, alpha_reverse)
                        grad_z = alpha_reverse * ps * ((log_ps - log_m) - es_c.unsqueeze(-1)) * scale_row

                del zt_tile
                if need_dh:
                    grad_h_s[ns:ne].addmm_(grad_z, ws_v.float())
                if need_dw:
                    grad_w_s[vs:ve].addmm_(grad_z.t(), hs_f32)
                del grad_z

        if need_dh and vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
            dist.all_reduce(grad_h_s, op=dist.ReduceOp.SUM, group=vocab_pg)

        dh_out = grad_h_s.to(h_s_2d.dtype).view(*orig_shape, hidden) if need_dh else None
        dw_out = grad_w_s.to(w_s_c.dtype) if need_dw else None
        return dh_out, dw_out, None, None, None, None, None, None, None, None, None


def tiled_kl_divergence(
    h_student: torch.Tensor,
    w_student: torch.Tensor,
    h_teacher: torch.Tensor,
    w_teacher: torch.Tensor,
    *,
    mode: KLMode = "forward_kl",
    temperature: float = 1.0,
    alpha_reverse: float = 0.3,
    token_weights: torch.Tensor | None = None,
    block_n: int = 512,
    block_v: int = 4096,
    vocab_pg: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Compute exact tiled KL divergence without materializing [N, V] logits.

    Modes:
    - 'forward_kl':  D_KL(pi_T || pi_S)
    - 'reverse_kl':  D_KL(pi_S || pi_T)
    - 'skew_jsd':    alpha_reverse * D_KL(pi_S || pi_T) + (1 - alpha_reverse) * D_KL(pi_T || pi_S)
                     (Wave-2 default alpha_reverse = 0.3: 0.3 D_KL(pi_S || pi_T) + 0.7 D_KL(pi_T || pi_S))
    - 'mixture_jsd': alpha_reverse * D_KL(pi_S || M) + (1 - alpha_reverse) * D_KL(pi_T || M)
                     where M = alpha_reverse * pi_S + (1 - alpha_reverse) * pi_T.
    """
    return _TiledKLFunction.apply(
        h_student,
        w_student,
        h_teacher,
        w_teacher,
        token_weights,
        mode,
        float(temperature),
        float(alpha_reverse),
        int(block_n),
        int(block_v),
        vocab_pg,
    )


class _TiledCutCrossEntropyFunction(torch.autograd.Function):
    """Exact Tiled Cut Cross-Entropy (arXiv:2411.09009) over [N, H] x [V, H] -> scalar NLL."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        token_weights: torch.Tensor | None,
        block_n: int,
        block_v: int,
        vocab_offset: int,
        vocab_pg: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        orig_shape = h.shape[:-1]
        h_2d = h.reshape(-1, h.shape[-1]).contiguous()
        w_c = weight.contiguous()
        tgt = targets.reshape(-1).to(device=h_2d.device, dtype=torch.long)

        n_tok, hidden = h_2d.shape
        v_local = w_c.shape[0]
        bn, bv = _auto_tile_sizes(n_tok, v_local, block_n, block_v, num_live_tiles=1)
        device = h_2d.device

        valid_mask = tgt != ignore_index
        if token_weights is not None:
            raw_w = token_weights.reshape(-1).to(device=device, dtype=torch.float32) * valid_mask.float()
        else:
            raw_w = valid_mask.float()
        norm_w, total_w = _normalize_token_weights(n_tok, raw_w, device)

        lse = torch.empty((n_tok,), dtype=torch.float32, device=device)
        target_logit = torch.zeros((n_tok,), dtype=torch.float32, device=device)

        if total_w == 0.0:
            ctx.save_for_backward(h_2d, w_c, tgt, lse, norm_w)
            ctx.meta = (orig_shape, ignore_index, bn, bv, vocab_offset, vocab_pg, False)
            return torch.zeros((), dtype=torch.float32, device=device)

        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            c = ne - ns
            h_c = h_2d[ns:ne]
            t_c = tgt[ns:ne]
            m = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
            l = torch.zeros((c,), dtype=torch.float32, device=device)

            # Gather exact target logit if the target belongs to this vocab shard
            in_shard = (t_c >= vocab_offset) & (t_c < vocab_offset + v_local) & (t_c != ignore_index)
            if bool(in_shard.any()):
                local_t = (t_c[in_shard] - vocab_offset).long()
                w_sel = w_c[local_t]
                tl_vals = (h_c[in_shard].float() * w_sel.float()).sum(dim=-1)
                target_logit[ns:ne][in_shard] = tl_vals

            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                z_tile = _tile_matmul_f32(h_c, w_c[vs:ve])
                _update_online_lse(z_tile, m, l, 1.0)
                del z_tile

            lse[ns:ne] = _sync_lse_across_vocab_pg(m, l, vocab_pg)

        if vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
            dist.all_reduce(target_logit, op=dist.ReduceOp.SUM, group=vocab_pg)

        nll = (lse - target_logit) * valid_mask.float()
        loss = (nll.double() * norm_w.double()).sum().float()

        ctx.save_for_backward(h_2d, w_c, tgt, lse, norm_w)
        ctx.meta = (orig_shape, ignore_index, bn, bv, vocab_offset, vocab_pg, True)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, w_c, tgt, lse, norm_w = ctx.saved_tensors
        orig_shape, ignore_index, bn, bv, vocab_offset, vocab_pg, active = ctx.meta
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not active or (not need_dh and not need_dw):
            dh = torch.zeros_like(h_2d).view(*orig_shape, h_2d.shape[-1]) if need_dh else None
            dw = torch.zeros_like(w_c) if need_dw else None
            return dh, dw, None, None, None, None, None, None, None

        n_tok, hidden = h_2d.shape
        v_local = w_c.shape[0]
        eff_w = norm_w * grad_out.float()

        grad_h = torch.zeros((n_tok, hidden), dtype=torch.float32, device=h_2d.device) if need_dh else None
        grad_w = torch.zeros((v_local, hidden), dtype=torch.float32, device=w_c.device) if need_dw else None

        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            h_c = h_2d[ns:ne]
            t_c = tgt[ns:ne]
            lse_c = lse[ns:ne]
            w_c_row = eff_w[ns:ne]
            h_f32 = h_c.float() if need_dw else None

            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                wv = w_c[vs:ve]
                z_tile = _tile_matmul_f32(h_c, wv)
                p_tile = torch.exp(z_tile - lse_c.unsqueeze(-1))
                # Subtract 1 at target positions falling in [vocab_offset + vs, vocab_offset + ve)
                g_lo = vocab_offset + vs
                g_hi = vocab_offset + ve
                in_tile = (t_c >= g_lo) & (t_c < g_hi) & (t_c != ignore_index)
                if bool(in_tile.any()):
                    rows_idx = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
                    cols_idx = (t_c[rows_idx] - g_lo).long()
                    p_tile[rows_idx, cols_idx] -= 1.0
                p_tile.mul_(w_c_row.unsqueeze(-1))
                if need_dh:
                    grad_h[ns:ne].addmm_(p_tile, wv.float())
                if need_dw:
                    grad_w[vs:ve].addmm_(p_tile.t(), h_f32)
                del z_tile, p_tile

        if need_dh and vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
            dist.all_reduce(grad_h, op=dist.ReduceOp.SUM, group=vocab_pg)

        dh_out = grad_h.to(h_2d.dtype).view(*orig_shape, hidden) if need_dh else None
        dw_out = grad_w.to(w_c.dtype) if need_dw else None
        return dh_out, dw_out, None, None, None, None, None, None, None


def tiled_cut_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    token_weights: torch.Tensor | None = None,
    block_n: int = 512,
    block_v: int = 4096,
    vocab_offset: int = 0,
    vocab_pg: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Exact Tiled Cut Cross-Entropy (arXiv:2411.09009) keeping peak logit memory < 128 MiB."""
    return _TiledCutCrossEntropyFunction.apply(
        hidden_states,
        lm_head_weight,
        targets,
        int(ignore_index),
        token_weights,
        int(block_n),
        int(block_v),
        int(vocab_offset),
        vocab_pg,
    )


@torch.no_grad()
def tiled_teacher_nll_and_entropy(
    h_teacher: torch.Tensor,
    w_teacher: torch.Tensor,
    targets: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    block_n: int = 512,
    block_v: int = 4096,
    vocab_offset: int = 0,
    vocab_pg: dist.ProcessGroup | None = None,
) -> tuple[float, float, float]:
    """Compute exact (mean_nll, mean_entropy, nll_minus_entropy) without materializing [N, V] logits.

    Used by Step-0 completion sanity verification: on true T=1.0 teacher-sampled completions,
    E[NLL(y_t | y_<t)] == E[H(p_T(. | y_<t))], so `nll - entropy` concentrates near 0.
    """
    h_2d = h_teacher.detach().reshape(-1, h_teacher.shape[-1]).contiguous()
    w_c = w_teacher.detach().contiguous()
    tgt = targets.reshape(-1).to(device=h_2d.device, dtype=torch.long)
    n_tok = h_2d.shape[0]
    v_local = w_c.shape[0]
    bn, bv = _auto_tile_sizes(n_tok, v_local, block_n, block_v, num_live_tiles=1)
    inv_temp = 1.0 / float(temperature)
    device = h_2d.device

    valid = tgt >= 0
    if mask is not None:
        valid = valid & mask.reshape(-1).to(device=device, dtype=torch.bool)
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return 0.0, 0.0, 0.0

    lse = torch.empty((n_tok,), dtype=torch.float32, device=device)
    target_logit = torch.zeros((n_tok,), dtype=torch.float32, device=device)
    entropy = torch.zeros((n_tok,), dtype=torch.float64, device=device)

    for ns in range(0, n_tok, bn):
        ne = min(n_tok, ns + bn)
        c = ne - ns
        h_c = h_2d[ns:ne]
        t_c = tgt[ns:ne]
        m = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
        l = torch.zeros((c,), dtype=torch.float32, device=device)
        in_shard = (t_c >= vocab_offset) & (t_c < vocab_offset + v_local) & valid[ns:ne]
        if bool(in_shard.any()):
            local_t = (t_c[in_shard] - vocab_offset).long()
            target_logit[ns:ne][in_shard] = (h_c[in_shard].float() * w_c[local_t].float()).sum(dim=-1) * inv_temp
        for vs in range(0, v_local, bv):
            ve = min(v_local, vs + bv)
            z_tile = _tile_matmul_f32(h_c, w_c[vs:ve])
            _update_online_lse(z_tile, m, l, inv_temp)
            del z_tile
        lse[ns:ne] = _sync_lse_across_vocab_pg(m, l, vocab_pg)

    for ns in range(0, n_tok, bn):
        ne = min(n_tok, ns + bn)
        h_c = h_2d[ns:ne]
        lse_c = lse[ns:ne].unsqueeze(-1)
        for vs in range(0, v_local, bv):
            ve = min(v_local, vs + bv)
            z_tile = _tile_matmul_f32(h_c, w_c[vs:ve])
            if inv_temp != 1.0:
                z_tile = z_tile * inv_temp
            log_p = z_tile - lse_c
            p = torch.exp(log_p)
            ent_tile = torch.where(p > 0.0, -p.double() * log_p.double(), torch.zeros_like(p, dtype=torch.float64))
            entropy[ns:ne].add_(ent_tile.sum(dim=-1))
            del z_tile, log_p, p, ent_tile

    if vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
        dist.all_reduce(target_logit, op=dist.ReduceOp.SUM, group=vocab_pg)
        dist.all_reduce(entropy, op=dist.ReduceOp.SUM, group=vocab_pg)

    nll = (lse.double() - target_logit.double())[valid]
    ent = entropy[valid]
    mean_nll = float(nll.mean().item())
    mean_ent = float(ent.mean().item())
    return mean_nll, mean_ent, mean_nll - mean_ent


@torch.no_grad()
def tiled_exact_kld_and_top1(
    h_student: torch.Tensor,
    w_student: torch.Tensor,
    h_teacher: torch.Tensor,
    w_teacher: torch.Tensor,
    *,
    block_n: int = 512,
    block_v: int = 4096,
    vocab_offset: int = 0,
    vocab_pg: dist.ProcessGroup | None = None,
) -> tuple[float, float, torch.Tensor]:
    """Compute exact per-token FP64 KLD(p_T || p_S) and Top-1 agreement without [N, V] materialization."""
    hs = h_student.detach().reshape(-1, h_student.shape[-1]).contiguous()
    ht = h_teacher.detach().reshape(-1, h_teacher.shape[-1]).contiguous()
    ws = w_student.detach().contiguous()
    wt = w_teacher.detach().contiguous()
    n_tok = hs.shape[0]
    v_local = ws.shape[0]
    bn, bv = _auto_tile_sizes(n_tok, v_local, block_n, block_v, num_live_tiles=2)
    device = hs.device

    lse_s = torch.empty((n_tok,), dtype=torch.float32, device=device)
    lse_t = torch.empty((n_tok,), dtype=torch.float32, device=device)
    per_tok_kl = torch.zeros((n_tok,), dtype=torch.float64, device=device)
    s_best_val = torch.full((n_tok,), -float("inf"), dtype=torch.float32, device=device)
    s_best_idx = torch.zeros((n_tok,), dtype=torch.long, device=device)
    t_best_val = torch.full((n_tok,), -float("inf"), dtype=torch.float32, device=device)
    t_best_idx = torch.zeros((n_tok,), dtype=torch.long, device=device)

    for ns in range(0, n_tok, bn):
        ne = min(n_tok, ns + bn)
        c = ne - ns
        hs_c, ht_c = hs[ns:ne], ht[ns:ne]
        ms = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
        ls = torch.zeros((c,), dtype=torch.float32, device=device)
        mt = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
        lt = torch.zeros((c,), dtype=torch.float32, device=device)
        for vs in range(0, v_local, bv):
            ve = min(v_local, vs + bv)
            zs = _tile_matmul_f32(hs_c, ws[vs:ve])
            zt = _tile_matmul_f32(ht_c, wt[vs:ve])
            _update_online_lse(zs, ms, ls, 1.0)
            _update_online_lse(zt, mt, lt, 1.0)
            sv, si = zs.max(dim=-1)
            tv, ti = zt.max(dim=-1)
            better_s = sv > s_best_val[ns:ne]
            s_best_val[ns:ne] = torch.where(better_s, sv, s_best_val[ns:ne])
            s_best_idx[ns:ne] = torch.where(better_s, si + (vocab_offset + vs), s_best_idx[ns:ne])
            better_t = tv > t_best_val[ns:ne]
            t_best_val[ns:ne] = torch.where(better_t, tv, t_best_val[ns:ne])
            t_best_idx[ns:ne] = torch.where(better_t, ti + (vocab_offset + vs), t_best_idx[ns:ne])
            del zs, zt
        lse_s[ns:ne] = _sync_lse_across_vocab_pg(ms, ls, vocab_pg)
        lse_t[ns:ne] = _sync_lse_across_vocab_pg(mt, lt, vocab_pg)

    for ns in range(0, n_tok, bn):
        ne = min(n_tok, ns + bn)
        hs_c, ht_c = hs[ns:ne], ht[ns:ne]
        ls_c = lse_s[ns:ne].unsqueeze(-1).double()
        lt_c = lse_t[ns:ne].unsqueeze(-1).double()
        for vs in range(0, v_local, bv):
            ve = min(v_local, vs + bv)
            zs = _tile_matmul_f32(hs_c, ws[vs:ve]).double()
            zt = _tile_matmul_f32(ht_c, wt[vs:ve]).double()
            log_ps = zs - ls_c
            log_pt = zt - lt_c
            pt = torch.exp(log_pt)
            term = torch.where(pt > 0.0, pt * (log_pt - log_ps), torch.zeros_like(pt))
            per_tok_kl[ns:ne].add_(term.sum(dim=-1))
            del zs, zt, log_ps, log_pt, pt, term

    if vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
        dist.all_reduce(per_tok_kl, op=dist.ReduceOp.SUM, group=vocab_pg)
        wsz = dist.get_world_size(vocab_pg)
        sv_list = [torch.empty_like(s_best_val) for _ in range(wsz)]
        si_list = [torch.empty_like(s_best_idx) for _ in range(wsz)]
        tv_list = [torch.empty_like(t_best_val) for _ in range(wsz)]
        ti_list = [torch.empty_like(t_best_idx) for _ in range(wsz)]
        dist.all_gather(sv_list, s_best_val, group=vocab_pg)
        dist.all_gather(si_list, s_best_idx, group=vocab_pg)
        dist.all_gather(tv_list, t_best_val, group=vocab_pg)
        dist.all_gather(ti_list, t_best_idx, group=vocab_pg)
        s_arg = torch.stack(sv_list, dim=0).argmax(dim=0)
        t_arg = torch.stack(tv_list, dim=0).argmax(dim=0)
        s_best_idx = torch.stack(si_list, dim=0).gather(0, s_arg.unsqueeze(0)).squeeze(0)
        t_best_idx = torch.stack(ti_list, dim=0).gather(0, t_arg.unsqueeze(0)).squeeze(0)

    mean_kl = float(per_tok_kl.mean().item())
    top1 = float((s_best_idx == t_best_idx).float().mean().item())
    return mean_kl, top1, per_tok_kl.float()


class _TiledSmoothNucleusTVFunction(torch.autograd.Function):
    """Memory-bounded Smooth Nucleus Total Variation loss with exact softmax-Jacobian backward.

    Definition:
        tau_n = max_v log p_T(v) - log_margin   (or exact nucleus probability floor from top-K)
        w_nuc(v) = sigmoid((log p_T(v) - tau_n) / gate_temp)
        L_SNTV = 0.5 * sum_v w_nuc(v) * (sqrt((p_S(v) - p_T(v))^2 + eps^2) - eps)
    """

    @staticmethod
    def forward(
        ctx,
        h_s: torch.Tensor,
        w_s: torch.Tensor,
        h_t: torch.Tensor,
        w_t: torch.Tensor,
        token_weights: torch.Tensor | None,
        nucleus_p: float,
        nucleus_topk: int,
        gate_temp: float,
        smooth_eps: float,
        temperature: float,
        block_n: int,
        block_v: int,
        vocab_pg: dist.ProcessGroup | None,
    ) -> torch.Tensor:
        orig_shape = h_s.shape[:-1]
        h_s_2d = h_s.reshape(-1, h_s.shape[-1]).contiguous()
        h_t_2d = h_t.detach().reshape(-1, h_t.shape[-1]).contiguous()
        w_s_c = w_s.contiguous()
        w_t_c = w_t.detach().contiguous()
        n_tok, hidden = h_s_2d.shape
        v_local = w_s_c.shape[0]
        bn, bv = _auto_tile_sizes(n_tok, v_local, block_n, block_v, num_live_tiles=2)
        device = h_s_2d.device
        inv_temp = 1.0 / float(temperature)

        norm_w, total_w = _normalize_token_weights(n_tok, token_weights, device)
        lse_s = torch.empty((n_tok,), dtype=torch.float32, device=device)
        lse_t = torch.empty((n_tok,), dtype=torch.float32, device=device)
        log_tau = torch.empty((n_tok,), dtype=torch.float32, device=device)
        # dot_pg[n] = sum_v p_S(v) * g(v) needed for exact softmax Jacobian backward
        dot_pg = torch.zeros((n_tok,), dtype=torch.float32, device=device)
        row_loss = torch.zeros((n_tok,), dtype=torch.float32, device=device)

        if total_w == 0.0:
            ctx.save_for_backward(h_s_2d, w_s_c, h_t_2d, w_t_c, lse_s, lse_t, log_tau, dot_pg, norm_w)
            ctx.meta = (orig_shape, gate_temp, smooth_eps, temperature, bn, bv, vocab_pg, False)
            return torch.zeros((), dtype=torch.float32, device=device)

        k_cap = max(1, min(int(nucleus_topk), v_local))

        # Pass 1: online LSE + running top-K teacher logits to compute exact nucleus cutoff log_tau
        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            c = ne - ns
            hs_c, ht_c = h_s_2d[ns:ne], h_t_2d[ns:ne]
            ms = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
            ls = torch.zeros((c,), dtype=torch.float32, device=device)
            mt = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
            lt = torch.zeros((c,), dtype=torch.float32, device=device)
            top_vals = torch.full((c, k_cap), -float("inf"), dtype=torch.float32, device=device)

            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                zs = _tile_matmul_f32(hs_c, w_s_c[vs:ve])
                zt = _tile_matmul_f32(ht_c, w_t_c[vs:ve])
                _update_online_lse(zs, ms, ls, inv_temp)
                _update_online_lse(zt, mt, lt, inv_temp)
                zt_s = zt if inv_temp == 1.0 else zt * inv_temp
                tk_tile = min(k_cap, ve - vs)
                tile_top = torch.topk(zt_s, k=tk_tile, dim=-1).values
                merged = torch.cat((top_vals, tile_top), dim=-1)
                top_vals = torch.topk(merged, k=k_cap, dim=-1, sorted=True).values
                del zs, zt, zt_s, tile_top, merged

            lse_s_c = _sync_lse_across_vocab_pg(ms, ls, vocab_pg)
            lse_t_c = _sync_lse_across_vocab_pg(mt, lt, vocab_pg)
            lse_s[ns:ne] = lse_s_c
            lse_t[ns:ne] = lse_t_c

            if vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
                wsz = dist.get_world_size(vocab_pg)
                gathered = [torch.empty_like(top_vals) for _ in range(wsz)]
                dist.all_gather(gathered, top_vals, group=vocab_pg)
                top_vals = torch.topk(torch.cat(gathered, dim=-1), k=k_cap, dim=-1, sorted=True).values

            top_logp = top_vals - lse_t_c.unsqueeze(-1)
            top_probs = torch.exp(top_logp)
            csum = torch.cumsum(top_probs, dim=-1)
            # First index where cumulative mass >= nucleus_p (fallback to last top-K element)
            reached = csum >= float(nucleus_p)
            first_idx = torch.where(
                reached.any(dim=-1),
                reached.float().argmax(dim=-1),
                torch.full((c,), k_cap - 1, dtype=torch.long, device=device),
            )
            log_tau[ns:ne] = top_logp.gather(1, first_idx.unsqueeze(-1)).squeeze(-1)

        # Pass 2: compute exact SmoothNucleusTV loss and dot_pg = sum_v p_S(v) * g(v)
        eps_sq = float(smooth_eps) * float(smooth_eps)
        inv_gate = 1.0 / max(1e-6, float(gate_temp))

        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            hs_c, ht_c = h_s_2d[ns:ne], h_t_2d[ns:ne]
            ls_c = lse_s[ns:ne].unsqueeze(-1)
            lt_c = lse_t[ns:ne].unsqueeze(-1)
            tau_c = log_tau[ns:ne].unsqueeze(-1)
            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                zs = _tile_matmul_f32(hs_c, w_s_c[vs:ve])
                zt = _tile_matmul_f32(ht_c, w_t_c[vs:ve])
                if inv_temp != 1.0:
                    zs = zs * inv_temp
                    zt = zt * inv_temp
                log_ps = zs - ls_c
                log_pt = zt - lt_c
                ps = torch.exp(log_ps)
                pt = torch.exp(log_pt)
                w_nuc = torch.sigmoid((log_pt - tau_c) * inv_gate)
                diff = ps - pt
                rad = torch.sqrt(diff * diff + eps_sq)
                loss_tile = 0.5 * w_nuc * (rad - float(smooth_eps))
                g_tile = 0.5 * w_nuc * (diff / rad)
                row_loss[ns:ne].add_(loss_tile.sum(dim=-1, dtype=torch.float64).float())
                dot_pg[ns:ne].add_((ps * g_tile).sum(dim=-1, dtype=torch.float64).float())
                del zs, zt, log_ps, log_pt, ps, pt, w_nuc, diff, rad, loss_tile, g_tile

        if vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
            dist.all_reduce(row_loss, op=dist.ReduceOp.SUM, group=vocab_pg)
            dist.all_reduce(dot_pg, op=dist.ReduceOp.SUM, group=vocab_pg)

        total_loss = (row_loss.double() * norm_w.double()).sum().float()
        ctx.save_for_backward(h_s_2d, w_s_c, h_t_2d, w_t_c, lse_s, lse_t, log_tau, dot_pg, norm_w)
        ctx.meta = (orig_shape, gate_temp, smooth_eps, temperature, bn, bv, vocab_pg, True)
        return total_loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_s_2d, w_s_c, h_t_2d, w_t_c, lse_s, lse_t, log_tau, dot_pg, norm_w = ctx.saved_tensors
        orig_shape, gate_temp, smooth_eps, temperature, bn, bv, vocab_pg, active = ctx.meta
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not active or (not need_dh and not need_dw):
            dh = torch.zeros_like(h_s_2d).view(*orig_shape, h_s_2d.shape[-1]) if need_dh else None
            dw = torch.zeros_like(w_s_c) if need_dw else None
            return dh, dw, None, None, None, None, None, None, None, None, None, None, None

        n_tok, hidden = h_s_2d.shape
        v_local = w_s_c.shape[0]
        inv_temp = 1.0 / float(temperature)
        eps_sq = float(smooth_eps) * float(smooth_eps)
        inv_gate = 1.0 / max(1e-6, float(gate_temp))
        eff_w = norm_w * grad_out.float() * inv_temp

        grad_h_s = torch.zeros((n_tok, hidden), dtype=torch.float32, device=h_s_2d.device) if need_dh else None
        grad_w_s = torch.zeros((v_local, hidden), dtype=torch.float32, device=w_s_c.device) if need_dw else None

        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            hs_c, ht_c = h_s_2d[ns:ne], h_t_2d[ns:ne]
            ls_c = lse_s[ns:ne].unsqueeze(-1)
            lt_c = lse_t[ns:ne].unsqueeze(-1)
            tau_c = log_tau[ns:ne].unsqueeze(-1)
            dpg_c = dot_pg[ns:ne].unsqueeze(-1)
            w_row = eff_w[ns:ne].unsqueeze(-1)
            hs_f32 = hs_c.float() if need_dw else None

            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                ws_v = w_s_c[vs:ve]
                zs = _tile_matmul_f32(hs_c, ws_v)
                zt = _tile_matmul_f32(ht_c, w_t_c[vs:ve])
                if inv_temp != 1.0:
                    zs = zs * inv_temp
                    zt = zt * inv_temp
                log_ps = zs - ls_c
                log_pt = zt - lt_c
                ps = torch.exp(log_ps)
                pt = torch.exp(log_pt)
                w_nuc = torch.sigmoid((log_pt - tau_c) * inv_gate)
                diff = ps - pt
                rad = torch.sqrt(diff * diff + eps_sq)
                g_tile = 0.5 * w_nuc * (diff / rad)
                grad_z = ps * (g_tile - dpg_c) * w_row
                del zs, zt, log_ps, log_pt, ps, pt, w_nuc, diff, rad, g_tile
                if need_dh:
                    grad_h_s[ns:ne].addmm_(grad_z, ws_v.float())
                if need_dw:
                    grad_w_s[vs:ve].addmm_(grad_z.t(), hs_f32)
                del grad_z

        if need_dh and vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
            dist.all_reduce(grad_h_s, op=dist.ReduceOp.SUM, group=vocab_pg)

        dh_out = grad_h_s.to(h_s_2d.dtype).view(*orig_shape, hidden) if need_dh else None
        dw_out = grad_w_s.to(w_s_c.dtype) if need_dw else None
        return dh_out, dw_out, None, None, None, None, None, None, None, None, None, None, None


def tiled_smooth_nucleus_tv(
    h_student: torch.Tensor,
    w_student: torch.Tensor,
    h_teacher: torch.Tensor,
    w_teacher: torch.Tensor,
    *,
    nucleus_p: float = 0.95,
    nucleus_topk: int = 256,
    gate_temp: float = 0.5,
    smooth_eps: float = 1e-4,
    temperature: float = 1.0,
    token_weights: torch.Tensor | None = None,
    block_n: int = 512,
    block_v: int = 4096,
    vocab_pg: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Compute tiled Smooth Nucleus Total Variation loss with < 128 MiB peak logit memory."""
    return _TiledSmoothNucleusTVFunction.apply(
        h_student,
        w_student,
        h_teacher,
        w_teacher,
        token_weights,
        float(nucleus_p),
        int(nucleus_topk),
        float(gate_temp),
        float(smooth_eps),
        float(temperature),
        int(block_n),
        int(block_v),
        vocab_pg,
    )


class _TiledKLAndSNTVFunction(torch.autograd.Function):
    """Fused single-pass Tiled KL + SmoothNucleusTV keeping peak logit memory < 128 MiB.

    Computes student and teacher log-sum-exp AND top-K nucleus cutoff in the same Pass-1 scan,
    computes exact KL and tail-bucketed/smooth-nucleus TV in Pass 2, and recomputes tiles in
    backward with zero [N, V] materialization.
    """

    @staticmethod
    def forward(
        ctx,
        h_s: torch.Tensor,
        w_s: torch.Tensor,
        h_t: torch.Tensor,
        w_t: torch.Tensor,
        token_weights: torch.Tensor | None,
        kl_mode: str,
        kl_weight: float,
        tv_weight: float,
        temperature: float,
        alpha_reverse: float,
        nucleus_p: float,
        nucleus_topk: int,
        gate_temp: float,
        smooth_eps: float,
        block_n: int,
        block_v: int,
        vocab_pg: dist.ProcessGroup | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if kl_mode not in _KL_MODE_ID:
            raise ValueError(f"unsupported KL mode {kl_mode!r}")
        orig_shape = h_s.shape[:-1]
        h_s_2d = h_s.reshape(-1, h_s.shape[-1]).contiguous()
        h_t_2d = h_t.detach().reshape(-1, h_t.shape[-1]).contiguous()
        w_s_c = w_s.contiguous()
        w_t_c = w_t.detach().contiguous()
        n_tok, hidden = h_s_2d.shape
        v_local = w_s_c.shape[0]
        bn, bv = _auto_tile_sizes(n_tok, v_local, block_n, block_v, num_live_tiles=2)
        device = h_s_2d.device
        inv_temp = 1.0 / float(temperature)
        mode_id = _KL_MODE_ID[kl_mode]
        use_tv = tv_weight > 0.0

        norm_w, total_w = _normalize_token_weights(n_tok, token_weights, device)
        lse_s = torch.empty((n_tok,), dtype=torch.float32, device=device)
        lse_t = torch.empty((n_tok,), dtype=torch.float32, device=device)
        e_s = torch.zeros((n_tok,), dtype=torch.float32, device=device)
        log_tau = torch.zeros((n_tok,), dtype=torch.float32, device=device)
        dot_pg = torch.zeros((n_tok,), dtype=torch.float32, device=device)
        row_kl = torch.zeros((n_tok,), dtype=torch.float32, device=device)
        row_tv = torch.zeros((n_tok,), dtype=torch.float32, device=device)

        if total_w == 0.0:
            z = torch.zeros((), dtype=torch.float32, device=device)
            ctx.save_for_backward(h_s_2d, w_s_c, h_t_2d, w_t_c, lse_s, lse_t, e_s, log_tau, dot_pg, norm_w)
            ctx.meta = (orig_shape, kl_mode, kl_weight, tv_weight, temperature, alpha_reverse, gate_temp, smooth_eps, bn, bv, vocab_pg, False)
            return z, z.clone(), z.clone()

        k_cap = max(1, min(int(nucleus_topk), v_local))
        # Pass 1: shared online LSE for student & teacher + top-K teacher threshold for SmoothNucleusTV
        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            c = ne - ns
            hs_c, ht_c = h_s_2d[ns:ne], h_t_2d[ns:ne]
            ms = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
            ls = torch.zeros((c,), dtype=torch.float32, device=device)
            mt = torch.full((c,), -float("inf"), dtype=torch.float32, device=device)
            lt = torch.zeros((c,), dtype=torch.float32, device=device)
            top_vals = torch.full((c, k_cap), -float("inf"), dtype=torch.float32, device=device) if use_tv else None

            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                zs = _tile_matmul_f32(hs_c, w_s_c[vs:ve])
                zt = _tile_matmul_f32(ht_c, w_t_c[vs:ve])
                _update_online_lse(zs, ms, ls, inv_temp)
                _update_online_lse(zt, mt, lt, inv_temp)
                if use_tv and top_vals is not None:
                    zt_s = zt if inv_temp == 1.0 else zt * inv_temp
                    tk_tile = min(k_cap, ve - vs)
                    tile_top = torch.topk(zt_s, k=tk_tile, dim=-1).values
                    top_vals = torch.topk(torch.cat((top_vals, tile_top), dim=-1), k=k_cap, dim=-1, sorted=True).values
                    del zt_s, tile_top
                del zs, zt

            lse_s_c = _sync_lse_across_vocab_pg(ms, ls, vocab_pg)
            lse_t_c = _sync_lse_across_vocab_pg(mt, lt, vocab_pg)
            lse_s[ns:ne] = lse_s_c
            lse_t[ns:ne] = lse_t_c

            if use_tv and top_vals is not None:
                if vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
                    wsz = dist.get_world_size(vocab_pg)
                    gathered = [torch.empty_like(top_vals) for _ in range(wsz)]
                    dist.all_gather(gathered, top_vals, group=vocab_pg)
                    top_vals = torch.topk(torch.cat(gathered, dim=-1), k=k_cap, dim=-1, sorted=True).values
                top_logp = top_vals - lse_t_c.unsqueeze(-1)
                csum = torch.cumsum(torch.exp(top_logp), dim=-1)
                reached = csum >= float(nucleus_p)
                first_idx = torch.where(
                    reached.any(dim=-1),
                    reached.float().argmax(dim=-1),
                    torch.full((c,), k_cap - 1, dtype=torch.long, device=device),
                )
                log_tau[ns:ne] = top_logp.gather(1, first_idx.unsqueeze(-1)).squeeze(-1)

        # Pass 2: exact KL + SmoothNucleusTV forward loss and backward summary scalars (e_s, dot_pg)
        eps_sq = float(smooth_eps) * float(smooth_eps)
        inv_gate = 1.0 / max(1e-6, float(gate_temp))

        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            hs_c, ht_c = h_s_2d[ns:ne], h_t_2d[ns:ne]
            ls_c = lse_s[ns:ne].unsqueeze(-1)
            lt_c = lse_t[ns:ne].unsqueeze(-1)
            tau_c = log_tau[ns:ne].unsqueeze(-1)
            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                zs = _tile_matmul_f32(hs_c, w_s_c[vs:ve])
                zt = _tile_matmul_f32(ht_c, w_t_c[vs:ve])
                if inv_temp != 1.0:
                    zs = zs * inv_temp
                    zt = zt * inv_temp
                log_ps = zs - ls_c
                log_pt = zt - lt_c
                ps = torch.exp(log_ps)
                pt = torch.exp(log_pt)

                if mode_id == 0:
                    term = torch.where(pt > 0.0, pt * (log_pt - log_ps), torch.zeros_like(pt))
                    row_kl[ns:ne].add_(term.sum(dim=-1, dtype=torch.float64).float())
                elif mode_id == 1:
                    rev_sum = torch.where(ps > 0.0, ps * (log_ps - log_pt), torch.zeros_like(ps)).sum(dim=-1, dtype=torch.float64).float()
                    e_s[ns:ne].add_(rev_sum)
                    row_kl[ns:ne].add_(rev_sum)
                elif mode_id == 2:
                    diff_lp = log_ps - log_pt
                    rev_sum = torch.where(ps > 0.0, ps * diff_lp, torch.zeros_like(ps)).sum(dim=-1, dtype=torch.float64).float()
                    fwd_sum = torch.where(pt > 0.0, pt * (-diff_lp), torch.zeros_like(pt)).sum(dim=-1, dtype=torch.float64).float()
                    e_s[ns:ne].add_(rev_sum)
                    row_kl[ns:ne].add_(alpha_reverse * rev_sum + (1.0 - alpha_reverse) * fwd_sum)
                else:
                    log_m = _exact_log_mixture(log_ps, log_pt, alpha_reverse)
                    rev_m = torch.where(ps > 0.0, ps * (log_ps - log_m), torch.zeros_like(ps)).sum(dim=-1, dtype=torch.float64).float()
                    fwd_m = torch.where(pt > 0.0, pt * (log_pt - log_m), torch.zeros_like(pt)).sum(dim=-1, dtype=torch.float64).float()
                    e_s[ns:ne].add_(rev_m)
                    row_kl[ns:ne].add_(alpha_reverse * rev_m + (1.0 - alpha_reverse) * fwd_m)

                if use_tv:
                    w_nuc = torch.sigmoid((log_pt - tau_c) * inv_gate)
                    diff_p = ps - pt
                    rad = torch.sqrt(diff_p * diff_p + eps_sq)
                    row_tv[ns:ne].add_((0.5 * w_nuc * (rad - float(smooth_eps))).sum(dim=-1, dtype=torch.float64).float())
                    g_tv = 0.5 * w_nuc * (diff_p / rad)
                    dot_pg[ns:ne].add_((ps * g_tv).sum(dim=-1, dtype=torch.float64).float())
                del zs, zt, log_ps, log_pt, ps, pt

        if vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
            dist.all_reduce(row_kl, op=dist.ReduceOp.SUM, group=vocab_pg)
            if mode_id in (1, 2, 3):
                dist.all_reduce(e_s, op=dist.ReduceOp.SUM, group=vocab_pg)
            if use_tv:
                dist.all_reduce(row_tv, op=dist.ReduceOp.SUM, group=vocab_pg)
                dist.all_reduce(dot_pg, op=dist.ReduceOp.SUM, group=vocab_pg)

        kl_scalar = (row_kl.double() * norm_w.double()).sum().float()
        tv_scalar = (row_tv.double() * norm_w.double()).sum().float()
        total_scalar = float(kl_weight) * kl_scalar + float(tv_weight) * tv_scalar

        ctx.save_for_backward(h_s_2d, w_s_c, h_t_2d, w_t_c, lse_s, lse_t, e_s, log_tau, dot_pg, norm_w)
        ctx.meta = (orig_shape, kl_mode, kl_weight, tv_weight, temperature, alpha_reverse, gate_temp, smooth_eps, bn, bv, vocab_pg, True)
        return total_scalar, kl_scalar.detach(), tv_scalar.detach()

    @staticmethod
    def backward(ctx, grad_total: torch.Tensor, _grad_kl: torch.Tensor, _grad_tv: torch.Tensor):
        h_s_2d, w_s_c, h_t_2d, w_t_c, lse_s, lse_t, e_s, log_tau, dot_pg, norm_w = ctx.saved_tensors
        orig_shape, kl_mode, kl_weight, tv_weight, temperature, alpha_reverse, gate_temp, smooth_eps, bn, bv, vocab_pg, active = ctx.meta
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not active or (not need_dh and not need_dw):
            dh = torch.zeros_like(h_s_2d).view(*orig_shape, h_s_2d.shape[-1]) if need_dh else None
            dw = torch.zeros_like(w_s_c) if need_dw else None
            return (dh, dw) + (None,) * 15

        n_tok, hidden = h_s_2d.shape
        v_local = w_s_c.shape[0]
        inv_temp = 1.0 / float(temperature)
        mode_id = _KL_MODE_ID[kl_mode]
        use_tv = tv_weight > 0.0
        eps_sq = float(smooth_eps) * float(smooth_eps)
        inv_gate = 1.0 / max(1e-6, float(gate_temp))
        eff_w = norm_w * grad_total.float() * inv_temp

        grad_h_s = torch.zeros((n_tok, hidden), dtype=torch.float32, device=h_s_2d.device) if need_dh else None
        grad_w_s = torch.zeros((v_local, hidden), dtype=torch.float32, device=w_s_c.device) if need_dw else None

        for ns in range(0, n_tok, bn):
            ne = min(n_tok, ns + bn)
            hs_c, ht_c = h_s_2d[ns:ne], h_t_2d[ns:ne]
            ls_c = lse_s[ns:ne].unsqueeze(-1)
            lt_c = lse_t[ns:ne].unsqueeze(-1)
            es_c = e_s[ns:ne].unsqueeze(-1)
            tau_c = log_tau[ns:ne].unsqueeze(-1)
            dpg_c = dot_pg[ns:ne].unsqueeze(-1)
            w_row = eff_w[ns:ne].unsqueeze(-1)
            hs_f32 = hs_c.float() if need_dw else None

            for vs in range(0, v_local, bv):
                ve = min(v_local, vs + bv)
                ws_v = w_s_c[vs:ve]
                zs = _tile_matmul_f32(hs_c, ws_v)
                zt = _tile_matmul_f32(ht_c, w_t_c[vs:ve])
                if inv_temp != 1.0:
                    zs = zs * inv_temp
                    zt = zt * inv_temp
                log_ps = zs - ls_c
                log_pt = zt - lt_c
                ps = torch.exp(log_ps)
                pt = torch.exp(log_pt)

                if mode_id == 0:
                    g_kl = ps - pt
                elif mode_id == 1:
                    g_kl = ps * ((log_ps - log_pt) - es_c)
                elif mode_id == 2:
                    diff_lp = log_ps - log_pt
                    g_kl = alpha_reverse * ps * (diff_lp - es_c) + (1.0 - alpha_reverse) * (ps - pt)
                else:
                    log_m = _exact_log_mixture(log_ps, log_pt, alpha_reverse)
                    g_kl = alpha_reverse * ps * ((log_ps - log_m) - es_c)

                grad_z = float(kl_weight) * g_kl
                if use_tv:
                    w_nuc = torch.sigmoid((log_pt - tau_c) * inv_gate)
                    diff_p = ps - pt
                    rad = torch.sqrt(diff_p * diff_p + eps_sq)
                    g_tv = 0.5 * w_nuc * (diff_p / rad)
                    grad_z = grad_z + float(tv_weight) * ps * (g_tv - dpg_c)
                grad_z = grad_z * w_row
                del zs, zt, log_ps, log_pt, ps, pt, g_kl

                if need_dh:
                    grad_h_s[ns:ne].addmm_(grad_z, ws_v.float())
                if need_dw:
                    grad_w_s[vs:ve].addmm_(grad_z.t(), hs_f32)
                del grad_z

        if need_dh and vocab_pg is not None and dist.is_initialized() and dist.get_world_size(vocab_pg) > 1:
            dist.all_reduce(grad_h_s, op=dist.ReduceOp.SUM, group=vocab_pg)

        dh_out = grad_h_s.to(h_s_2d.dtype).view(*orig_shape, hidden) if need_dh else None
        dw_out = grad_w_s.to(w_s_c.dtype) if need_dw else None
        return (dh_out, dw_out) + (None,) * 15


def tiled_kl_and_smooth_nucleus_tv(
    h_student: torch.Tensor,
    w_student: torch.Tensor,
    h_teacher: torch.Tensor,
    w_teacher: torch.Tensor,
    *,
    kl_mode: KLMode = "forward_kl",
    kl_weight: float = 1.0,
    tv_weight: float = 0.1,
    temperature: float = 1.0,
    alpha_reverse: float = 0.3,
    nucleus_p: float = 0.95,
    nucleus_topk: int = 256,
    gate_temp: float = 0.5,
    smooth_eps: float = 1e-4,
    token_weights: torch.Tensor | None = None,
    block_n: int = 512,
    block_v: int = 4096,
    vocab_pg: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute fused `kl_weight * TiledKL + tv_weight * SmoothNucleusTV` in one shared tiled scan (< 128 MiB)."""
    return _TiledKLAndSNTVFunction.apply(
        h_student,
        w_student,
        h_teacher,
        w_teacher,
        token_weights,
        kl_mode,
        float(kl_weight),
        float(tv_weight),
        float(temperature),
        float(alpha_reverse),
        float(nucleus_p),
        int(nucleus_topk),
        float(gate_temp),
        float(smooth_eps),
        int(block_n),
        int(block_v),
        vocab_pg,
    )


class SmoothNucleusTVLoss(nn.Module):
    """Module wrapper for tiled Smooth Nucleus Total Variation distillation loss."""

    def __init__(
        self,
        nucleus_p: float = 0.95,
        nucleus_topk: int = 256,
        gate_temp: float = 0.5,
        smooth_eps: float = 1e-4,
        temperature: float = 1.0,
        block_n: int = 512,
        block_v: int = 4096,
    ) -> None:
        super().__init__()
        self.nucleus_p = float(nucleus_p)
        self.nucleus_topk = int(nucleus_topk)
        self.gate_temp = float(gate_temp)
        self.smooth_eps = float(smooth_eps)
        self.temperature = float(temperature)
        self.block_n = int(block_n)
        self.block_v = int(block_v)

    def forward(
        self,
        h_student: torch.Tensor,
        w_student: torch.Tensor,
        h_teacher: torch.Tensor,
        w_teacher: torch.Tensor,
        *,
        token_weights: torch.Tensor | None = None,
        vocab_pg: dist.ProcessGroup | None = None,
    ) -> torch.Tensor:
        return tiled_smooth_nucleus_tv(
            h_student,
            w_student,
            h_teacher,
            w_teacher,
            nucleus_p=self.nucleus_p,
            nucleus_topk=self.nucleus_topk,
            gate_temp=self.gate_temp,
            smooth_eps=self.smooth_eps,
            temperature=self.temperature,
            token_weights=token_weights,
            block_n=self.block_n,
            block_v=self.block_v,
            vocab_pg=vocab_pg,
        )


@dataclass
class HMSEGradShareReport:
    """Gradient-share telemetry for the HMSE <= 70% canary."""

    hmse_grad_norm: float
    main_grad_norm: float
    hmse_grad_share: float
    max_allowed_share: float
    canary_passed: bool
    suggested_weight_scale: float


class LayerHMSELoss(nn.Module):
    """Scale-normalized layer hidden-state MSE with automatic HMSE <= 70% gradient-share monitoring."""

    def __init__(
        self,
        weight: float = 0.1,
        *,
        max_grad_share: float = 0.70,
        eps: float = 1e-6,
        normalize_by_teacher_energy: bool = True,
        auto_damp: bool = False,
    ) -> None:
        super().__init__()
        self.weight = float(weight)
        self.max_grad_share = float(max_grad_share)
        self.eps = float(eps)
        self.normalize_by_teacher_energy = bool(normalize_by_teacher_energy)
        self.auto_damp = bool(auto_damp)
        self.last_report: HMSEGradShareReport | None = None

    def forward(
        self,
        student_hiddens: Sequence[torch.Tensor] | dict[int, torch.Tensor],
        teacher_hiddens: Sequence[torch.Tensor] | dict[int, torch.Tensor],
        *,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(student_hiddens, dict):
            assert isinstance(teacher_hiddens, dict)
            common_layers = sorted(set(student_hiddens.keys()) & set(teacher_hiddens.keys()))
            pairs = [(student_hiddens[lid], teacher_hiddens[lid]) for lid in common_layers]
        else:
            pairs = list(zip(student_hiddens, teacher_hiddens))
        if not pairs:
            raise ValueError("LayerHMSELoss requires at least one matched (student, teacher) hidden pair")

        device = pairs[0][0].device
        total = torch.zeros((), dtype=torch.float32, device=device)
        mask_f: torch.Tensor | None = None
        if token_mask is not None:
            mask_f = token_mask.to(device=device, dtype=torch.float32)

        for hs, ht in pairs:
            hs_f = hs.float()
            ht_f = ht.detach().to(device=device, dtype=torch.float32)
            diff_sq = (hs_f - ht_f).square().mean(dim=-1)
            if self.normalize_by_teacher_energy:
                denom = ht_f.square().mean(dim=-1).clamp_min(self.eps)
                layer_err = diff_sq / denom
            else:
                layer_err = diff_sq

            if mask_f is not None:
                m = mask_f
                while m.ndim < layer_err.ndim:
                    m = m.unsqueeze(-1)
                m = m.expand_as(layer_err)
                denom_m = m.sum().clamp_min(1.0)
                layer_loss = (layer_err * m).sum() / denom_m
            else:
                layer_loss = layer_err.mean()
            total = total + layer_loss

        return total / float(len(pairs))

    def measure_grad_share(
        self,
        hmse_loss_weighted: torch.Tensor,
        main_loss: torch.Tensor,
        probe_tensors: Iterable[torch.Tensor],
        *,
        retain_graph: bool = True,
    ) -> HMSEGradShareReport:
        """Compute exact L2 gradient share of weighted HMSE relative to main distillation loss.

        Checks `hmse_norm / (hmse_norm + main_norm) <= max_grad_share` (default 0.70).
        If `auto_damp=True` and the share exceeds `max_grad_share`, scales `self.weight` down
        so the next step sits cleanly below 0.85 * max_grad_share.
        """
        probes = [t for t in probe_tensors if t.requires_grad]
        if not probes:
            raise ValueError("measure_grad_share requires at least one tensor with requires_grad=True")

        g_hmse = torch.autograd.grad(
            hmse_loss_weighted,
            probes,
            retain_graph=True,  # Always retain graph so main_loss can differentiate next
            allow_unused=True,
        )
        g_main = torch.autograd.grad(
            main_loss,
            probes,
            retain_graph=retain_graph,
            allow_unused=True,
        )

        hmse_sq = 0.0
        main_sq = 0.0
        for gh, gm in zip(g_hmse, g_main):
            if gh is not None:
                hmse_sq += float(gh.detach().float().square().sum(dtype=torch.float64).item())
            if gm is not None:
                main_sq += float(gm.detach().float().square().sum(dtype=torch.float64).item())

        hmse_norm = math.sqrt(max(0.0, hmse_sq))
        main_norm = math.sqrt(max(0.0, main_sq))
        denom = hmse_norm + main_norm
        share = (hmse_norm / denom) if denom > 1e-12 else 0.0
        passed = share <= self.max_grad_share

        target_share = 0.85 * self.max_grad_share
        if not passed and hmse_norm > 1e-12 and main_norm > 0.0:
            # Desired hmse_norm' = target_share / (1 - target_share) * main_norm
            desired_hmse = (target_share / max(1e-6, 1.0 - target_share)) * main_norm
            scale = min(1.0, desired_hmse / hmse_norm)
        else:
            scale = 1.0

        if self.auto_damp and not passed:
            self.weight = max(1e-6, self.weight * scale)

        report = HMSEGradShareReport(
            hmse_grad_norm=hmse_norm,
            main_grad_norm=main_norm,
            hmse_grad_share=share,
            max_allowed_share=self.max_grad_share,
            canary_passed=passed,
            suggested_weight_scale=scale,
        )
        self.last_report = report
        return report


class IndexerAuxLoss(nn.Module):
    """DeepSeek Sparse Attention (DSA) top-512 indexer KL loss weighted on pos > 1024 sparse copy boundaries.

    Positions at or below `pos_threshold` (default 1024) fit inside or near the unconditional
    compressed top-512 selection window and receive weight `short_pos_weight` (default 0.0).
    Positions strictly above `pos_threshold` receive base weight 1.0 plus `boundary_boost` times
    the fraction of teacher top-512 probability mass placed on distant keys outside `local_window`,
    focusing capacity on sparse long-range copy boundaries.

    Supports both:
    1. Full score tensors: `(student_scores [B, S, T_k], teacher_scores [B, S, T_k])`
    2. Compact teacher top-K representation: `(student_scores [B, S, T_k], teacher_topk_idx [B, S, K], teacher_topk_scores [B, S, K])`
    """

    def __init__(
        self,
        *,
        topk: int = 512,
        pos_threshold: int | None = None,
        local_window: int = 128,
        compress_ratio: int = 1,
        boundary_boost: float = 2.0,
        short_pos_weight: float = 0.0,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.topk = int(topk)
        self.compress_ratio = max(1, int(compress_ratio))
        # Sparse boundary mask strictly satisfies pos > max(pos_threshold, topk * compress_ratio)
        # so compressed selection is never degenerate whether index_topk is 512 or 2048.
        min_non_degenerate = self.topk * self.compress_ratio
        self.pos_threshold = min_non_degenerate if pos_threshold is None else max(int(pos_threshold), self.topk)
        self.local_window = int(local_window)
        self.boundary_boost = float(boundary_boost)
        self.short_pos_weight = float(short_pos_weight)
        self.temperature = float(temperature)

    def effective_pos_threshold(self, compress_ratio: int | None = None) -> int:
        ratio = self.compress_ratio if compress_ratio is None else max(1, int(compress_ratio))
        return max(self.pos_threshold, self.topk * ratio)

    def _compute_position_weights(
        self,
        bsz: int,
        seqlen: int,
        top_idx: torch.Tensor,
        top_probs: torch.Tensor,
        valid_top: torch.Tensor,
        *,
        positions: torch.Tensor | None,
        compress_ratio: int,
        device: torch.device,
    ) -> torch.Tensor:
        if positions is None:
            pos = torch.arange(seqlen, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        else:
            pos = positions.to(device=device, dtype=torch.long)
            if pos.ndim == 1:
                pos = pos.unsqueeze(0).expand(bsz, seqlen)

        eff_thresh = self.effective_pos_threshold(compress_ratio)
        is_long = pos > eff_thresh
        base_w = torch.where(
            is_long,
            torch.ones_like(pos, dtype=torch.float32),
            torch.full_like(pos, self.short_pos_weight, dtype=torch.float32),
        )

        # Distant copy-boundary mass: fraction of teacher top-K probability landing outside local_window
        key_token_pos = top_idx.long() * int(compress_ratio)
        is_distant = valid_top & ((pos.unsqueeze(-1) - key_token_pos) > self.local_window)
        distant_mass = (top_probs * is_distant.float()).sum(dim=-1).clamp(0.0, 1.0)
        return base_w * (1.0 + self.boundary_boost * distant_mass)

    def forward(
        self,
        student_scores: torch.Tensor,
        teacher_scores: torch.Tensor | None = None,
        *,
        teacher_topk_idx: torch.Tensor | None = None,
        teacher_topk_scores: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        compress_ratio: int | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        bsz, seqlen, t_keys = student_scores.shape
        device = student_scores.device
        ratio = self.compress_ratio if compress_ratio is None else max(1, int(compress_ratio))
        inv_temp = 1.0 / float(self.temperature)

        s_f = student_scores.float() * inv_temp
        # Identify causally reachable keys (finite student scores)
        s_valid = torch.isfinite(s_f)
        has_valid_key = s_valid.any(dim=-1)

        if teacher_topk_idx is not None and teacher_topk_scores is not None:
            t_idx = teacher_topk_idx.to(device=device, dtype=torch.long)
            t_val = teacher_topk_scores.detach().to(device=device, dtype=torch.float32) * inv_temp
            valid_top = (t_idx >= 0) & (t_idx < t_keys) & torch.isfinite(t_val)
        elif teacher_scores is not None:
            t_f = teacher_scores.detach().to(device=device, dtype=torch.float32) * inv_temp
            k_eff = min(self.topk, t_keys)
            t_val, t_idx = torch.topk(t_f, k=k_eff, dim=-1, sorted=True)
            valid_top = torch.isfinite(t_val)
        else:
            raise ValueError("Provide either teacher_scores or (teacher_topk_idx, teacher_topk_scores)")

        # Mask positions where no valid keys exist (e.g., pos=0 with compress_ratio=2)
        safe_s = torch.where(s_valid, s_f, torch.full_like(s_f, -1e9))
        s_lse = torch.logsumexp(safe_s, dim=-1)  # [B, S]

        safe_t_idx = t_idx.clamp(0, max(0, t_keys - 1))
        s_at_top = torch.gather(safe_s, dim=-1, index=safe_t_idx)
        s_logp_at_top = s_at_top - s_lse.unsqueeze(-1)

        safe_t_val = torch.where(valid_top, t_val, torch.full_like(t_val, -1e9))
        t_logp = F.log_softmax(safe_t_val, dim=-1)
        t_prob = torch.where(valid_top, torch.exp(t_logp), torch.zeros_like(t_logp))
        # Renormalize t_prob over valid_top slots to guard all-masked rows
        t_sum = t_prob.sum(dim=-1, keepdim=True)
        row_has_top = (t_sum.squeeze(-1) > 0.0) & has_valid_key
        t_prob = torch.where(t_sum > 0.0, t_prob / t_sum.clamp_min(1e-30), torch.zeros_like(t_prob))
        t_logp = torch.where(valid_top & (t_prob > 0.0), torch.log(t_prob.clamp_min(1e-30)), torch.zeros_like(t_logp))

        kl_per_pos = torch.where(
            valid_top & (t_prob > 0.0),
            t_prob * (t_logp - s_logp_at_top),
            torch.zeros_like(t_prob),
        ).sum(dim=-1)
        kl_per_pos = torch.where(row_has_top, kl_per_pos, torch.zeros_like(kl_per_pos))

        pos_w = self._compute_position_weights(
            bsz,
            seqlen,
            safe_t_idx,
            t_prob,
            valid_top,
            positions=positions,
            compress_ratio=ratio,
            device=device,
        )
        pos_w = torch.where(row_has_top, pos_w, torch.zeros_like(pos_w))

        weight_sum = pos_w.sum()
        if float(weight_sum.item()) <= 0.0:
            loss = (safe_s * 0.0).sum()
        else:
            loss = (kl_per_pos * pos_w).sum() / weight_sum

        if not return_metrics:
            return loss

        with torch.no_grad():
            eff_thresh = self.effective_pos_threshold(ratio)
            recall = compute_dsa_indexer_recall(
                student_scores,
                teacher_scores=teacher_scores,
                teacher_topk_idx=t_idx,
                topk=min(self.topk, t_keys),
                pos_threshold=eff_thresh,
                positions=positions,
            )
            metrics = {
                "indexer_aux_kl": float(loss.detach().item()),
                "indexer_topk_recall": float(recall),
                "active_long_positions": float((pos_w > 0.0).sum().item()),
                "effective_pos_threshold": float(eff_thresh),
            }
        return loss, metrics


@torch.no_grad()
def compute_dsa_indexer_recall(
    student_scores: torch.Tensor | None = None,
    *,
    student_topk_idx: torch.Tensor | None = None,
    teacher_scores: torch.Tensor | None = None,
    teacher_topk_idx: torch.Tensor | None = None,
    topk: int = 512,
    pos_threshold: int = 1024,
    positions: torch.Tensor | None = None,
    n_keys: int | None = None,
) -> float:
    """Compute exact DSA top-K recall of student indexer against teacher on pos > pos_threshold.

    Supports either full `student_scores [B, S, T_keys]` or compact `student_topk_idx [B, S, K]`
    (avoiding `[B, 32768, 32768]` score materialization during 32K evaluation).
    """
    if student_scores is not None:
        bsz, seqlen, t_keys = student_scores.shape
        device = student_scores.device
        k_eff = min(int(topk), t_keys)
        if k_eff <= 0:
            return 1.0
        s_f = student_scores.detach().float()
        s_vals, s_idx = torch.topk(s_f, k=k_eff, dim=-1, sorted=False)
        s_valid = torch.isfinite(s_vals)
    elif student_topk_idx is not None:
        bsz, seqlen, k_raw = student_topk_idx.shape
        device = student_topk_idx.device
        k_eff = min(int(topk), k_raw)
        if k_eff <= 0:
            return 1.0
        s_idx = student_topk_idx[..., :k_eff].detach().to(device=device, dtype=torch.long)
        s_valid = s_idx >= 0
        if n_keys is not None:
            t_keys = int(n_keys)
        else:
            max_s = int(s_idx.max().item()) if s_idx.numel() > 0 else 0
            max_t = 0
            if teacher_topk_idx is not None and teacher_topk_idx.numel() > 0:
                max_t = int(teacher_topk_idx.max().item())
            elif teacher_scores is not None:
                max_t = int(teacher_scores.shape[-1]) - 1
            t_keys = max(1, max(max_s, max_t) + 1)
    else:
        raise ValueError("Provide either student_scores or student_topk_idx")

    if positions is None:
        pos = torch.arange(seqlen, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
    else:
        pos = positions.to(device=device, dtype=torch.long)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0).expand(bsz, seqlen)

    if teacher_topk_idx is not None:
        t_idx = teacher_topk_idx[..., :k_eff].to(device=device, dtype=torch.long)
        t_valid = (t_idx >= 0) & (t_idx < t_keys)
    elif teacher_scores is not None:
        t_f = teacher_scores.detach().to(device=device, dtype=torch.float32)
        t_vals, t_idx = torch.topk(t_f, k=k_eff, dim=-1, sorted=False)
        t_valid = torch.isfinite(t_vals)
    else:
        raise ValueError("Provide teacher_scores or teacher_topk_idx")

    long_mask = (pos > pos_threshold) & (t_valid.sum(dim=-1) > 0)
    if not bool(long_mask.any()):
        return 1.0

    t_sel = t_idx[long_mask]
    tv_sel = t_valid[long_mask]
    s_sel = s_idx[long_mask]
    sv_sel = s_valid[long_mask]

    # Exact vectorized set intersection via [M, t_keys] boolean membership mask (chunked for 32K)
    n_rows = t_sel.shape[0]
    chunk = max(1, min(n_rows, (16 * 1024 * 1024) // max(1, t_keys)))
    hits_total = 0.0
    denom_total = 0.0
    for rs in range(0, n_rows, chunk):
        re = min(n_rows, rs + chunk)
        m = re - rs
        mem = torch.zeros((m, t_keys), dtype=torch.bool, device=device)
        s_chunk = s_sel[rs:re].clamp(0, t_keys - 1)
        mem.scatter_(1, s_chunk, sv_sel[rs:re])
        t_chunk = t_sel[rs:re].clamp(0, t_keys - 1)
        matched = mem.gather(1, t_chunk) & tv_sel[rs:re]
        hits_total += float(matched.sum().item())
        denom_total += float(tv_sel[rs:re].sum().item())

    return hits_total / max(1.0, denom_total)


@torch.no_grad()
def aggregate_consumer_indexer_targets(
    index_source_layers: Sequence[int],
    consumer_attn_masses: dict[int, torch.Tensor],
    *,
    topk: int = 512,
    eps: float = 1e-12,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Aggregate main-attention compressed-key probability mass across all consumer layers per index source.

    Each source layer `s` in sorted `index_source_layers` owns every consumer layer `l` with
    `s <= l < next_source` (e.g., for DeepSeek-V4.1 `[2,8,14,20,24,28,32,36]`, source 2 aggregates
    layers 2..7, source 36 aggregates layers 36..39). Returns `(topk_idx, topk_log_scores)` per source.
    """
    sources = sorted(int(s) for s in index_source_layers)
    topk_idx: dict[int, torch.Tensor] = {}
    topk_scores: dict[int, torch.Tensor] = {}
    for idx_pos, src in enumerate(sources):
        nxt = sources[idx_pos + 1] if (idx_pos + 1) < len(sources) else 10**9
        group_masses = [
            mass.detach().float()
            for lid, mass in sorted(consumer_attn_masses.items())
            if src <= int(lid) < nxt
        ]
        if not group_masses:
            continue
        avg_mass = torch.stack(group_masses, dim=0).mean(dim=0)
        k_eff = min(int(topk), avg_mass.shape[-1])
        vals, indices = torch.topk(avg_mass, k=k_eff, dim=-1, sorted=True)
        # Convert positive probability mass to log-scores so softmax(log_scores) reproduces normalized mass
        log_scores = torch.where(vals > 0.0, torch.log(vals.clamp_min(eps)), torch.full_like(vals, -float("inf")))
        topk_idx[src] = indices
        topk_scores[src] = log_scores
    return topk_idx, topk_scores
