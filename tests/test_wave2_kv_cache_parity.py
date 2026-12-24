"""Exact equivalence and speedup tests for MLA KV-cached Wave-2 incremental decoding."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qad.mla_kv_cache import (  # noqa: E402
    decode_step_with_cache,
    prefill_and_init_cache,
    supports_mla_kv_cache,
)
from qad.student_ds41_v2 import (  # noqa: E402
    DeepSeekV41TrellisV2Student,
    DeepSeekV41V2Config,
)
from qad.wave2_student_opd import StudentRolloutGenerator  # noqa: E402


class SyntheticNgramEngramProvider:
    """Deterministic n-gram hashing Engram provider matching CPUMmapEngramProvider semantics.

    Hashes context windows `[pos - (max_ngram_size - 1) .. pos]` with left-edge `pad_id` masking
    so any boundary or rolling-window bug during incremental decode causes an immediate mismatch.
    """

    def __init__(
        self,
        layer_ids: tuple[int, ...],
        *,
        max_ngram_size: int,
        n_heads: int,
        head_dim: int,
        table_size: int = 512,
        pad_id: int = 2,
        seed: int = 1234,
    ) -> None:
        self.layer_ids = tuple(int(l) for l in layer_ids)
        self.max_ngram_size = int(max_ngram_size)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.n_hash_cols = max(1, self.max_ngram_size - 1) * self.n_heads
        self.table_size = int(table_size)
        self.pad_id = int(pad_id)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.tables: dict[int, torch.Tensor] = {
            lid: torch.randn((self.table_size, self.head_dim), generator=gen, dtype=torch.float32) * 0.25
            for lid in self.layer_ids
        }
        self.multipliers = torch.tensor(
            [[(10007 * (lid + 1) + 37 * s) | 1 for s in range(self.max_ngram_size)] for lid in self.layer_ids],
            dtype=torch.int64,
        )

    @torch.no_grad()
    def lookup(self, input_ids: torch.Tensor, *, device: torch.device | None = None) -> dict[int, torch.Tensor]:
        ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
        bsz, seqlen = ids_cpu.shape
        out_dev = device or input_ids.device

        positions = torch.arange(seqlen, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        tokens: list[torch.Tensor] = []
        blocked = torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.max_ngram_size):
            src = ids_cpu.gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift) | (src == -1)
            tokens.append(torch.where(blocked, torch.full_like(src, self.pad_id), src))
        tok_stack = torch.stack(tokens, dim=-1)  # [B, S, max_ng]

        result: dict[int, torch.Tensor] = {}
        for l_idx, lid in enumerate(self.layer_ids):
            mult = self.multipliers[l_idx]  # [max_ng]
            prods = tok_stack * mult
            rolling = prods[..., 0]
            cols: list[torch.Tensor] = []
            for ng in range(1, self.max_ngram_size):
                rolling = torch.bitwise_xor(rolling, prods[..., ng])
                for h_i in range(self.n_heads):
                    idx = ((rolling + 97 * h_i).abs()) % self.table_size
                    cols.append(idx)
            hash_idx = torch.stack(cols, dim=-1)  # [B, S, n_hash_cols]
            emb = self.tables[lid][hash_idx].reshape(bsz, seqlen, self.n_hash_cols * self.head_dim)
            result[lid] = emb.to(device=out_dev)
        return result


def _build_full_feature_ds41_student(
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    use_external_engram: bool = True,
    seed: int = 20261223,
) -> tuple[DeepSeekV41TrellisV2Student, SyntheticNgramEngramProvider | None]:
    """Build a compact 6-layer student exercising every DS41-1214 architectural mechanism.

    Layer layout:
      L0: compress_ratio=0 (base RoPE, sliding window)
      L1: compress_ratio=0 + Engram
      L2: compress_ratio=2, kv_source + index_source (owns_k=True, softmax-gated pooling compressor)
      L3: compress_ratio=2, shared compress_kv + shared topk_idxs from L2
      L4: compress_ratio=1, kv_source + index_source + candidate_source_layer + Engram
      L5: compress_ratio=1, index_source (owns_k=False, consumes L4 index_k + shared_candidates)
    """
    torch.manual_seed(seed)
    cfg = DeepSeekV41V2Config(
        vocab_size=256,
        hidden_size=128,
        moe_intermediate_size=64,
        n_layers=6,
        n_heads=4,
        head_dim=32,
        rope_head_dim=8,
        q_lora_rank=64,
        o_lora_rank=32,
        o_groups=2,
        n_routed_experts=12,
        n_shared_experts=1,
        top_k=6,
        sliding_window=16,
        kv_source_layers=(2, 4),
        index_source_layers=(2, 4, 5),
        compress_ratios=(0, 0, 2, 2, 1, 1),
        index_n_heads=2,
        index_head_dim=16,
        index_topk=12,
        candidate_source_layer=4,
        candidate_topk_blocks=4,
        candidate_block_size=4,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        original_seq_len=256,
        rope_factor=4.0,
        beta_fast=32.0,
        beta_slow=1.0,
        hc_mult=4,
        hc_sinkhorn_iters=6,
        engram_layers=(1, 4),
        engram_n_heads=2,
        engram_head_dim=16,
        engram_max_ngram_size=4,
        engram_num_embeddings=(256, 256),
        engram_table_size=0 if use_external_engram else 256,
        sidecar_rank=16,
        h_hidden_block=64,
        h_inter_block=32,
        max_seq_len=1024,
        grad_checkpoint=False,
        teacher_expert_mxfp4=False,
        attn_q_chunk_size=16,
        indexer_q_chunk_size=32,
    )
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=device)
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=device)
    student.initialize_from_teacher(teacher, quantize_experts=True)
    del teacher

    # Activate non-trivial mHC, attn_sink, sidecar, and router biases so no path is degenerate zero.
    with torch.no_grad():
        for blk in student.layers:
            blk.hc_attn_fn.normal_(std=0.05)
            blk.hc_ffn_fn.normal_(std=0.05)
            blk.hc_attn_base.normal_(std=0.1)
            blk.hc_ffn_base.normal_(std=0.1)
            blk.attn.attn_sink.normal_(mean=0.2, std=0.3)
            if blk.ffn.sidecar is not None:
                blk.ffn.sidecar.u_proj.normal_(std=0.02)
            blk.ffn.gate.bias.normal_(std=0.05)
    student.invalidate_weight_caches()
    if dtype != torch.float32:
        student.embed.to(dtype)
        student.lm_head.to(dtype)
    student.eval()

    provider = (
        SyntheticNgramEngramProvider(
            cfg.engram_layers,
            max_ngram_size=cfg.engram_max_ngram_size,
            n_heads=cfg.engram_n_heads,
            head_dim=cfg.engram_head_dim,
            seed=seed + 7,
        )
        if use_external_engram
        else None
    )
    return student, provider


def _compute_logit_kl_and_router_agreement(
    student: DeepSeekV41TrellisV2Student,
    full_ids: torch.Tensor,
    prompt_len: int,
    *,
    engram_provider: SyntheticNgramEngramProvider | None,
    max_prefill_tokens: int = 16384,
) -> dict[str, float]:
    bsz, total_len = full_ids.shape
    gen_len = total_len - prompt_len
    dev = full_ids.device

    # 1. Exact full-sequence ground truth via student.forward_features(full_ids)
    full_engram = engram_provider.lookup(full_ids, device=dev) if engram_provider is not None else None
    ref_out = student.forward_features(
        full_ids,
        engram_embeds=full_engram,
        capture_layers=(),
        capture_indexer=False,
        capture_routing=True,
    )
    # Decoded positions: last prompt token (pos P-1) through last generated token (pos P+G-1)
    ref_h_tail = ref_out.final_hidden[:, prompt_len - 1 :, :]  # [B, G+1, H]

    # 2. Incremental prefill + teacher-forced token-by-token decode with MLA KV cache
    prompt_ids = full_ids[:, :prompt_len]
    h_p, cache = prefill_and_init_cache(
        student,
        prompt_ids,
        engram_provider=engram_provider,
        max_prefill_tokens=max_prefill_tokens,
        capture_routing=True,
    )
    cached_h_list = [h_p]
    cached_routing_by_layer: dict[int, list[torch.Tensor]] = {
        lid: [r.view(bsz, prompt_len, -1)[:, -1:, :]] for lid, r in cache.last_routing_indices.items()
    }

    for g in range(gen_len):
        tok_pos = prompt_len + g
        next_tok = full_ids[:, tok_pos : tok_pos + 1]
        h_g = decode_step_with_cache(
            student,
            next_tok,
            cache,
            recent_token_ids=full_ids[:, : tok_pos + 1],
            engram_provider=engram_provider,
            capture_routing=True,
        )
        cached_h_list.append(h_g)
        for lid, r in cache.last_routing_indices.items():
            cached_routing_by_layer[lid].append(r.view(bsz, 1, -1))

    cached_h_tail = torch.stack(cached_h_list, dim=1)  # [B, G+1, H]
    assert cached_h_tail.shape == ref_h_tail.shape

    max_abs_h = float((cached_h_tail.float() - ref_h_tail.float()).abs().max().item())

    # Exact full-vocab logit KL(p_ref || p_cached) across all decoded positions
    ref_logits = F.linear(ref_h_tail.float(), student.lm_head_weight.float())
    cached_logits = F.linear(cached_h_tail.float(), student.lm_head_weight.float())
    log_p_ref = F.log_softmax(ref_logits, dim=-1)
    log_p_cached = F.log_softmax(cached_logits, dim=-1)
    p_ref = log_p_ref.exp()
    kl_per_tok = (p_ref * (log_p_ref - log_p_cached)).sum(dim=-1).clamp_min(0.0)
    mean_kl = float(kl_per_tok.mean().item())
    max_kl = float(kl_per_tok.max().item())

    # Exact Top-6 router expert agreement across all layers and all decoded positions
    total_slots = 0
    matched_slots = 0
    min_layer_agree = 1.0
    for lid in range(student.cfg.n_layers):
        ref_r = ref_out.routing_indices[lid].view(bsz, total_len, -1)[:, prompt_len - 1 :, :]
        cac_r = torch.cat(cached_routing_by_layer[lid], dim=1)
        assert ref_r.shape == cac_r.shape
        # Set-level overlap (order-insensitive Top-K expert set equality per token)
        overlap = (ref_r.unsqueeze(-1) == cac_r.unsqueeze(-2)).any(dim=-1).sum().item()
        slots = int(ref_r.numel())
        layer_agree = float(overlap) / float(max(1, slots))
        min_layer_agree = min(min_layer_agree, layer_agree)
        matched_slots += int(overlap)
        total_slots += slots

    return {
        "max_abs_hidden": max_abs_h,
        "mean_logit_kl": mean_kl,
        "max_logit_kl": max_kl,
        "router_agreement": float(matched_slots) / float(max(1, total_slots)),
        "min_layer_router_agreement": min_layer_agree,
        "cache_mib": cache.memory_mib(),
    }


@pytest.mark.parametrize(
    "prompt_len,gen_len,max_prefill_tokens,use_external_engram",
    [
        (64, 32, 16384, True),   # Standard P=64, G=32 crossing window=16, index_topk=12, cand_blocks=4*4
        (3, 29, 16384, True),    # Short prompt < engram_max_ngram_size=4 & ratio=2 odd/even transitions
        (64, 32, 46, True),      # Multi-chunk prefill with non-even chunk width (23 tokens/chunk at B=2)
        (48, 24, 16384, False),  # Internal synthetic embed_table Engram path
    ],
)
def test_kv_cache_parity_full_ds41_features(
    prompt_len: int,
    gen_len: int,
    max_prefill_tokens: int,
    use_external_engram: bool,
) -> None:
    """Incremental MLA KV cache matches full-sequence forward_features across all DS41 features."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, provider = _build_full_feature_ds41_student(
        device=dev,
        dtype=torch.float32,
        use_external_engram=use_external_engram,
        seed=20261223 + prompt_len,
    )
    gen = torch.Generator(device="cpu").manual_seed(9001 + prompt_len)
    full_ids = torch.randint(3, student.cfg.vocab_size, (2, prompt_len + gen_len), generator=gen).to(dev)

    metrics = _compute_logit_kl_and_router_agreement(
        student,
        full_ids,
        prompt_len,
        engram_provider=provider,
        max_prefill_tokens=max_prefill_tokens,
    )
    assert metrics["mean_logit_kl"] < 1e-4, f"mean KL too high: {metrics}"
    assert metrics["max_logit_kl"] < 1e-4, f"max KL too high: {metrics}"
    assert metrics["max_abs_hidden"] < 1e-4, f"max hidden diff too high: {metrics}"
    assert metrics["router_agreement"] > 0.999, f"router agreement too low: {metrics}"
    assert metrics["min_layer_router_agreement"] > 0.999, f"layer router agreement too low: {metrics}"


def test_kv_cache_parity_bf16_long_boundaries() -> None:
    """BF16 parity across longer sequence crossing window, ratio=2, index_topk, and candidate blocks."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, provider = _build_full_feature_ds41_student(
        device=dev,
        dtype=torch.bfloat16,
        use_external_engram=True,
        seed=777,
    )
    gen = torch.Generator(device="cpu").manual_seed(778)
    prompt_len, gen_len = 80, 48
    full_ids = torch.randint(3, student.cfg.vocab_size, (2, prompt_len + gen_len), generator=gen).to(dev)

    metrics = _compute_logit_kl_and_router_agreement(
        student,
        full_ids,
        prompt_len,
        engram_provider=provider,
    )
    print(
        f"\n[BF16 Parity P={prompt_len} G={gen_len} dev={dev}] "
        f"mean_kl={metrics['mean_logit_kl']:.3e} max_kl={metrics['max_logit_kl']:.3e} "
        f"max_abs_h={metrics['max_abs_hidden']:.3e} router_agree={metrics['router_agreement']*100:.4f}% "
        f"cache={metrics['cache_mib']:.3f} MiB"
    )
    assert metrics["mean_logit_kl"] < 1e-4, f"BF16 mean KL too high: {metrics}"
    assert metrics["max_logit_kl"] < 1e-4, f"BF16 max KL too high: {metrics}"
    assert metrics["router_agreement"] > 0.999, f"BF16 router agreement too low: {metrics}"


def test_student_rollout_generator_cached_vs_uncached_and_mock_fallback() -> None:
    """StudentRolloutGenerator produces identical T=1.0 rollouts with/without cache and supports mocks."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, provider = _build_full_feature_ds41_student(
        device=dev,
        dtype=torch.float32,
        use_external_engram=True,
        seed=404,
    )
    assert supports_mla_kv_cache(student)

    prompt = torch.randint(3, student.cfg.vocab_size, (3, 24), device=dev)
    gen_cached = torch.Generator(device=dev).manual_seed(2026)
    gen_uncached = torch.Generator(device=dev).manual_seed(2026)

    roll_cached = StudentRolloutGenerator(
        student, temperature=1.0, eos_token_id=1, use_kv_cache=True, engram_provider=provider
    )
    roll_uncached = StudentRolloutGenerator(
        student, temperature=1.0, eos_token_id=1, use_kv_cache=False, engram_provider=provider
    )

    ids_c, mask_c = roll_cached.generate(prompt, max_new_tokens=20, generator=gen_cached)
    ids_u, mask_u = roll_uncached.generate(prompt, max_new_tokens=20, generator=gen_uncached)

    assert torch.equal(ids_c, ids_u), "Cached and uncached T=1.0 rollouts diverged!"
    assert torch.equal(mask_c, mask_u), "Cached and uncached completion masks diverged!"
    assert ids_c.shape == (3, 44)
    assert not bool(mask_c[:, :24].any())

    # Lightweight mock student lacking DS41 layers cleanly falls back without crashing.
    class TinyMockStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.lm_head = nn.Linear(16, 32, bias=False)

        @property
        def lm_head_weight(self) -> torch.Tensor:
            return self.lm_head.weight

        def forward_features(self, input_ids: torch.Tensor, **_kwargs):
            return SimpleNamespace(final_hidden=self.emb(input_ids))

    mock = TinyMockStudent().to(dev)
    assert not supports_mla_kv_cache(mock)
    mock_roll = StudentRolloutGenerator(mock, temperature=1.0, eos_token_id=None, use_kv_cache=True)
    m_ids, m_mask = mock_roll.generate(torch.randint(0, 32, (2, 8), device=dev), max_new_tokens=6)
    assert m_ids.shape == (2, 14)
    assert m_mask[:, 8:].all()


def test_kv_cache_linear_speedup_gpu() -> None:
    """Confirm O(G) KV-cached decode delivers large speedup and O(1) per-token prompt scaling."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(808)
    is_cuda = dev.type == "cuda"

    # Compute-bound GPU benchmark (H=2048, 2L, B=8, P=2048, G=32) on CUDA; compact on CPU.
    cfg = DeepSeekV41V2Config(
        vocab_size=1024 if is_cuda else 256,
        hidden_size=2048 if is_cuda else 128,
        moe_intermediate_size=1024 if is_cuda else 64,
        n_layers=2,
        n_heads=16 if is_cuda else 4,
        head_dim=128 if is_cuda else 32,
        rope_head_dim=32 if is_cuda else 8,
        q_lora_rank=512 if is_cuda else 64,
        o_lora_rank=256 if is_cuda else 32,
        o_groups=4 if is_cuda else 2,
        n_routed_experts=8,
        n_shared_experts=1,
        top_k=2,
        sliding_window=128 if is_cuda else 32,
        kv_source_layers=(0, 1),
        index_source_layers=(0, 1),
        compress_ratios=(2, 1),
        index_n_heads=8 if is_cuda else 2,
        index_head_dim=64 if is_cuda else 16,
        index_topk=256 if is_cuda else 16,
        candidate_source_layer=1,
        candidate_topk_blocks=64 if is_cuda else 8,
        candidate_block_size=8 if is_cuda else 4,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        engram_layers=(),
        sidecar_rank=32 if is_cuda else 16,
        h_hidden_block=512 if is_cuda else 64,
        h_inter_block=128 if is_cuda else 32,
        max_seq_len=4096 if is_cuda else 512,
        grad_checkpoint=False,
        teacher_expert_mxfp4=False,
        attn_q_chunk_size=128,
        indexer_q_chunk_size=256 if is_cuda else 64,
    )
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=dev)
    if is_cuda:
        student.embed.to(torch.bfloat16)
        student.lm_head.to(torch.bfloat16)
    student.invalidate_weight_caches()
    student.eval()

    bsz = 8 if is_cuda else 2
    p_long = 2048 if is_cuda else 128
    p_short = 256 if is_cuda else 32
    gen_len = 32 if is_cuda else 16
    prompt = torch.randint(3, student.cfg.vocab_size, (bsz, p_long), device=dev)

    roll_cached = StudentRolloutGenerator(student, temperature=1.0, eos_token_id=None, use_kv_cache=True)
    roll_uncached = StudentRolloutGenerator(student, temperature=1.0, eos_token_id=None, use_kv_cache=False)

    # Warmup
    _ = roll_cached.generate(prompt[:, :32], max_new_tokens=2)
    _ = roll_uncached.generate(prompt[:, :32], max_new_tokens=2)
    if is_cuda:
        torch.cuda.synchronize(dev)

    t0_short = time.perf_counter()
    _ = roll_cached.generate(prompt[:, :p_short], max_new_tokens=gen_len)
    if is_cuda:
        torch.cuda.synchronize(dev)
    t_cached_short = time.perf_counter() - t0_short

    t0 = time.perf_counter()
    _ = roll_cached.generate(prompt, max_new_tokens=gen_len)
    if is_cuda:
        torch.cuda.synchronize(dev)
    t_cached = time.perf_counter() - t0

    t1 = time.perf_counter()
    _ = roll_uncached.generate(prompt, max_new_tokens=gen_len)
    if is_cuda:
        torch.cuda.synchronize(dev)
    t_uncached = time.perf_counter() - t1

    speedup = t_uncached / max(t_cached, 1e-9)
    scaling_ratio = t_cached / max(t_cached_short, 1e-9)
    print(
        f"\n[KV-Cache Speedup dev={dev} H={cfg.hidden_size} 2L B={bsz} P={p_long} G={gen_len}] "
        f"cached(P={p_short})={t_cached_short*1000:.1f}ms cached(P={p_long})={t_cached*1000:.1f}ms "
        f"uncached(P={p_long})={t_uncached*1000:.1f}ms speedup={speedup:.2f}x P_scale_ratio={scaling_ratio:.2f}x"
    )
    min_speedup = 5.0 if is_cuda else 1.5
    assert speedup > min_speedup, f"Expected >{min_speedup}x KV-cache speedup, got {speedup:.2f}x"
    assert scaling_ratio < 2.5, f"Cached decode should scale near-O(1) with prompt length, got {scaling_ratio:.2f}x"
