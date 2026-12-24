"""Verification suite for Host-RAM Dual-Trellis Engram v2 and Flare async prefetch."""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flare_integration.engram_v2_prefetch import (
    EngramV2PrefetchEngine,
    SpeculativeEngramPrefetcher,
    StaticEngramV2Consumer,
    build_prefetch_schedule,
    materialize_zero_offset_copy,
)
from qad.host_dual_trellis_engram_v2 import (
    DEFAULT_ENGRAM_LAYERS,
    DEFAULT_PRIME_BUCKETS,
    DualHashPrimeTable,
    EngramV2Config,
    HostDualTrellisEngramV2,
    SparseHostAdamW,
    distinct_primes_at_or_below,
    is_prime,
)


def _test_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


class _ToyBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _ToyTransformer(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyBlock(hidden_size) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return self.lm_head(h)


def test_zero_init_identity_and_model_attachment() -> None:
    """Step-0 output is bit-exact zero and attaching to a base model preserves exact logits."""
    torch.manual_seed(42)
    dev = _test_device()
    vocab = 512
    hidden = 64
    num_layers = 36

    base_model = _ToyTransformer(vocab, hidden, num_layers).to(dev)
    input_ids = torch.randint(0, vocab, (2, 48), device=dev, dtype=torch.int64)
    position_ids = torch.arange(48, device=dev).unsqueeze(0).expand(2, 48) + 1000

    with torch.no_grad():
        baseline_logits = base_model(input_ids).clone()

    cfg = EngramV2Config(
        hidden_size=hidden,
        vocab_size=vocab,
        engram_layers=DEFAULT_ENGRAM_LAYERS,
        buckets=1021,
        d_uni=16,
        d_bi=16,
        n_bi_dual_heads=2,
        d_tri=16,
        n_tri_dual_heads=1,
        d_skip=16,
        n_skip_dual_heads=1,
        gate_groups=4,
        use_causal_conv=True,
        pin_host_memory=(dev.type == "cuda"),
    )
    sidecar = HostDualTrellisEngramV2(cfg, projection_device=dev)

    # Direct layer residual check at Step 0.
    h_probe = torch.randn((2, 48, hidden), device=dev, dtype=torch.float32)
    for layer_idx in DEFAULT_ENGRAM_LAYERS:
        delta = sidecar.forward_layer(layer_idx, h_probe, input_ids, position_ids=position_ids)
        assert delta.shape == h_probe.shape
        assert delta.device == h_probe.device
        assert delta.dtype == h_probe.dtype
        assert torch.all(delta == 0.0), f"layer {layer_idx} non-zero delta at Step 0"
        assert torch.equal(h_probe + delta, h_probe)

    # Full attached model check at Step 0.
    sidecar.attach_to_model(base_model, layer_path_template="model.layers.{layer}", target_attr="mlp")
    with torch.no_grad(), sidecar.step_context(input_ids, position_ids=position_ids):
        attached_logits = base_model(input_ids)
    assert torch.equal(attached_logits, baseline_logits)
    sidecar.detach_from_model()


def test_prime_buckets_exact_host_footprint_and_zero_gpu_vram() -> None:
    """1,048,573 prime-bucket tables stay 100% in host RAM with strictly 0 bytes GPU VRAM."""
    assert is_prime(DEFAULT_PRIME_BUCKETS)
    dev = _test_device()

    # Use full 1,048,573 prime buckets with compact dim=16 in BF16 across 2 mid/late banks
    # so the test validates the exact production bucket count while staying fast.
    cfg = EngramV2Config(
        hidden_size=128,
        vocab_size=4096,
        engram_layers=(14, 24, 34),
        bank_groups={"mid": (14, 24), "late": (34,)},
        buckets=DEFAULT_PRIME_BUCKETS,
        d_uni=16,
        d_bi=16,
        n_bi_dual_heads=1,
        d_tri=16,
        n_tri_dual_heads=1,
        d_skip=16,
        n_skip_dual_heads=1,
        gate_groups=4,
        table_dtype=torch.bfloat16,
        pin_host_memory=(dev.type == "cuda"),
    )
    sidecar = HostDualTrellisEngramV2(cfg)

    # Verify prime table geometry: 3 dual heads -> 6 distinct primes per bank, starting at 1,048,573.
    expected_primes = distinct_primes_at_or_below(DEFAULT_PRIME_BUCKETS, 6)
    assert expected_primes[0] == DEFAULT_PRIME_BUCKETS
    assert len(set(expected_primes)) == 6
    assert all(is_prime(p) for p in expected_primes)

    expected_rows_per_bank = cfg.vocab_size + sum(expected_primes)
    expected_host_bytes = 2 * expected_rows_per_bank * 16 * 2  # 2 banks * rows * dim * bf16(2B)

    fp_cpu = sidecar.memory_footprint()
    assert fp_cpu.host_embedding_bytes == expected_host_bytes
    assert fp_cpu.gpu_embedding_bytes == 0
    assert fp_cpu.total_table_rows == 2 * expected_rows_per_bank
    assert fp_cpu.num_banks == 2
    assert fp_cpu.engram_layers == (14, 24, 34)

    # Attempt to move sidecar to CUDA and verify embedding tables NEVER migrate to GPU VRAM.
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        mem_before = torch.cuda.memory_allocated(dev)
        sidecar.to(dev)
        sidecar.cuda(dev)
        torch.cuda.synchronize(dev)
        mem_after = torch.cuda.memory_allocated(dev)

        fp_after = sidecar.memory_footprint()
        assert fp_after.gpu_embedding_bytes == 0
        assert fp_after.host_embedding_bytes == expected_host_bytes
        for bname, bank in sidecar.banks.items():
            for pname, p in bank.named_parameters():
                assert p.device.type == "cpu", f"{bname}.{pname} leaked onto {p.device}"
                assert p.data.is_pinned(), f"{bname}.{pname} is not pinned host memory"

        # GPU memory delta must reflect ONLY the small per-layer projections, never the host tables.
        delta_vram = mem_after - mem_before
        assert delta_vram < fp_after.host_embedding_bytes // 100
        assert delta_vram <= fp_after.gpu_projection_bytes + 4 * 1024 * 1024


def test_dual_hash_collision_reduction() -> None:
    """Dual-hash prime lookup with Rademacher signs lowers collision MSE vs single-hash."""
    torch.manual_seed(7)
    dim = 16

    def _compare(num_keys: int, steps: int) -> tuple[float, float]:
        # Equal row budget: dual-hash uses (101, 97) = 198 rows; single-hash uses 199 rows.
        dual = DualHashPrimeTable(101, 97, dim, arity=2, pin_host_memory=False, seed=13)
        a_keys = torch.arange(num_keys, dtype=torch.int64)
        b_keys = (a_keys * 37 + 11) % 2048
        targets = torch.randn((num_keys, dim), dtype=torch.float32)

        opt_dual = SparseHostAdamW([dual.weight_a, dual.weight_b], lr=0.12)
        for _ in range(steps):
            opt_dual.zero_grad()
            pred = dual.lookup(a_keys.unsqueeze(0), b_keys.unsqueeze(0), out_device=torch.device("cpu"))[0]
            F.mse_loss(pred, targets).backward()
            opt_dual.step()
        dual_mse = float(
            F.mse_loss(
                dual.lookup(a_keys.unsqueeze(0), b_keys.unsqueeze(0), out_device=torch.device("cpu"))[0],
                targets,
            ).item()
        )

        single_w = nn.Parameter(torch.zeros((199, dim), dtype=torch.float32))
        idx_single = (((a_keys + 1) * 100_003) ^ ((b_keys + 1) * 999_983)).abs() % 199
        opt_single = torch.optim.Adam([single_w], lr=0.12)
        for _ in range(steps):
            opt_single.zero_grad()
            F.mse_loss(single_w[idx_single], targets).backward()
            opt_single.step()
        single_mse = float(F.mse_loss(single_w[idx_single], targets).item())
        return dual_mse, single_mse

    # Sub-capacity operating regime (50% load factor, matching sparse 1M-bucket tables):
    # dual-hash resolves birthday collisions to near-zero error while single-hash cannot.
    dual_sub, single_sub = _compare(num_keys=100, steps=160)
    assert dual_sub < 0.01, f"expected near-zero sub-capacity dual_mse, got {dual_sub:.5f}"
    assert dual_sub < single_sub * 0.05, (
        f"sub-capacity dual_mse={dual_sub:.5f} did not beat single_mse={single_sub:.5f} by 20x"
    )

    # Over-capacity regime (400 keys in ~198 rows): dual-hash still improves rank utilization.
    dual_over, single_over = _compare(num_keys=400, steps=120)
    assert dual_over < single_over * 0.90, (
        f"over-capacity dual_mse={dual_over:.5f} did not beat single_mse={single_over:.5f}"
    )


def test_sparse_bucket_gradients_and_long_context_copy_convergence() -> None:
    """Sparse bucket-only updates converge on synthetic pos > 1024 copy errors below 0.050 KLD."""
    torch.manual_seed(123)
    dev = _test_device()

    vocab = 256
    hidden = 64
    seq_len = 1536  # Exercises pos > 1024 long-context region (512 long-context tokens).
    buckets = 16_381  # Large enough to prove sparse untouched-bucket invariant clearly.

    cfg = EngramV2Config(
        hidden_size=hidden,
        vocab_size=vocab,
        engram_layers=(14, 24),
        buckets=buckets,
        d_uni=16,
        d_bi=16,
        n_bi_dual_heads=2,
        d_tri=16,
        n_tri_dual_heads=1,
        d_skip=16,
        n_skip_dual_heads=1,
        gate_groups=4,
        use_causal_conv=True,
        pos_threshold=1024,
        pos_ramp=256,
        pin_host_memory=(dev.type == "cuda"),
    )
    sidecar = HostDualTrellisEngramV2(cfg, projection_device=dev)
    sidecar.set_wave_mode("wave1")

    # Synthetic teacher vs corrupted quantized student on long-context copy symbols at pos > 1024.
    lm_head = nn.Linear(hidden, vocab, bias=False).to(dev)
    nn.init.normal_(lm_head.weight, std=0.25)
    lm_head.weight.requires_grad_(False)

    # Construct repeating symbol-copy spans in the pos > 1024 tail.
    base_tokens = torch.randint(0, 64, (1, seq_len), device=dev, dtype=torch.int64)
    copy_patterns = [
        (180, 181, 182, 183),
        (190, 191, 192, 193),
        (200, 201, 202, 203),
        (210, 211, 212, 213),
    ]
    for p_idx, pat in enumerate(copy_patterns):
        for rep in range(12):
            pos = 1040 + p_idx * 100 + rep * 6
            if pos + 4 <= seq_len:
                base_tokens[0, pos : pos + 4] = torch.tensor(pat, device=dev, dtype=torch.int64)

    position_ids = torch.arange(seq_len, device=dev, dtype=torch.int64).unsqueeze(0)
    h_student = torch.randn((1, seq_len, hidden), device=dev, dtype=torch.float32) * 0.4

    # Teacher hidden state adds a symbol-specific vector whenever pos > 1024 and token is in copy_patterns.
    symbol_deltas = torch.randn((vocab, hidden), device=dev, dtype=torch.float32) * 0.8
    h_teacher = h_student.clone()
    long_mask = (position_ids > 1024) & (base_tokens >= 180)
    h_teacher[long_mask] = h_student[long_mask] + symbol_deltas[base_tokens[long_mask]]

    with torch.no_grad():
        teacher_logits = lm_head(h_teacher)
        teacher_logp = F.log_softmax(teacher_logits, dim=-1)
        teacher_p = teacher_logp.exp()

        init_logits = lm_head(h_student)
        init_logp = F.log_softmax(init_logits, dim=-1)
        init_kld_long = float(
            (teacher_p[:, 1024:] * (teacher_logp[:, 1024:] - init_logp[:, 1024:])).sum(dim=-1).mean().item()
        )
    assert init_kld_long > 0.15, f"expected meaningful initial long-context KLD, got {init_kld_long}"

    sparse_opt = sidecar.build_sparse_optimizer(lr=0.06, slab_rows=512)
    dense_opt = torch.optim.AdamW(sidecar.dense_parameter_groups(lr_proj=8e-3, lr_gate=1.5e-2))

    # Step 0 check: verify gradients on host tables are strictly sparse COO and touch << buckets.
    sparse_opt.zero_grad()
    dense_opt.zero_grad()
    h1 = h_student + sidecar.forward_layer(14, h_student, base_tokens, position_ids=position_ids)
    h2 = h1 + sidecar.forward_layer(24, h1, base_tokens, position_ids=position_ids)
    s_logp0 = F.log_softmax(lm_head(h2), dim=-1)
    kld0 = (teacher_p * (teacher_logp - s_logp0)).sum(dim=-1).mean()
    kld0.backward()

    host_params = sidecar.sparse_host_parameters()
    assert len(host_params) > 0
    touched_by_param: dict[int, set[int]] = {}
    for p in host_params:
        assert p.device.type == "cpu"
        assert p.grad is not None
        assert p.grad.is_sparse, "host table gradient must be sparse COO"
        g_coal = p.grad.coalesce()
        nnz = int(g_coal._nnz())
        assert 0 < nnz <= seq_len
        if p.shape[0] > seq_len * 2:
            assert nnz < p.shape[0] // 8
        touched_by_param[id(p)] = set(g_coal.indices()[0].tolist())

    # Test micro-batch sparse gradient accumulation before stepping.
    h1_b = h_student + sidecar.forward_layer(14, h_student, base_tokens, position_ids=position_ids)
    h2_b = h1_b + sidecar.forward_layer(24, h1_b, base_tokens, position_ids=position_ids)
    ((teacher_p * (teacher_logp - F.log_softmax(lm_head(h2_b), dim=-1))).sum(dim=-1).mean() * 0.5).backward()
    for p in host_params:
        assert p.grad is not None and p.grad.is_sparse

    sparse_opt.step()
    dense_opt.step()

    # Verify untouched prime n-gram buckets remain bit-exact zero after sparse optimizer step.
    for bank in sidecar.banks.values():
        for modlist in (bank.bi_tables, bank.tri_tables, bank.skip_tables):
            for table in modlist:
                assert isinstance(table, DualHashPrimeTable)
                for p in (table.weight_a, table.weight_b):
                    touched = touched_by_param[id(p)]
                    untouched_mask = torch.ones(p.shape[0], dtype=torch.bool)
                    untouched_mask[list(touched)] = False
                    assert torch.all(p.data[untouched_mask] == 0.0)

    # Verify sparse optimizer state memory is strictly smaller than dense AdamW (2 * FP32 * total).
    dense_adam_bytes = sum(p.numel() * 4 * 2 for p in host_params)
    assert sparse_opt.state_memory_bytes() < dense_adam_bytes // 3

    # Continue Wave-1 + Wave-2 steps and verify long-context KLD drops strictly below 0.050.
    for step in range(85):
        if step == 60:
            sidecar.set_wave_mode("wave2")
        sparse_opt.zero_grad()
        dense_opt.zero_grad()
        h1 = h_student + sidecar.forward_layer(14, h_student, base_tokens, position_ids=position_ids)
        h2 = h1 + sidecar.forward_layer(24, h1, base_tokens, position_ids=position_ids)
        s_logp = F.log_softmax(lm_head(h2), dim=-1)
        loss = (teacher_p * (teacher_logp - s_logp)).sum(dim=-1).mean()
        loss.backward()
        sparse_opt.step()
        dense_opt.step()

    with torch.no_grad():
        h1_f = h_student + sidecar.forward_layer(14, h_student, base_tokens, position_ids=position_ids)
        h2_f = h1_f + sidecar.forward_layer(24, h1_f, base_tokens, position_ids=position_ids)
        final_logp = F.log_softmax(lm_head(h2_f), dim=-1)
        final_kld_long = float(
            (teacher_p[:, 1024:] * (teacher_logp[:, 1024:] - final_logp[:, 1024:])).sum(dim=-1).mean().item()
        )

    assert final_kld_long < 0.050, (
        f"long-context KLD did not reach sub-0.050: init={init_kld_long:.4f}, final={final_kld_long:.4f}"
    )
    assert final_kld_long < init_kld_long * 0.15


def test_prefetch_schedule_slack_async_parity_and_speculative_rolling_history() -> None:
    """Verify >=13 / >=23 layer slack, async CUDA DMA parity, and speculative verify bit-parity."""
    torch.manual_seed(99)
    dev = _test_device()

    cfg = EngramV2Config(
        hidden_size=64,
        vocab_size=512,
        engram_layers=(14, 24, 34),
        buckets=4093,
        d_uni=16,
        d_bi=16,
        n_bi_dual_heads=2,
        d_tri=16,
        n_tri_dual_heads=1,
        d_skip=16,
        n_skip_dual_heads=1,
        gate_groups=4,
        use_causal_conv=True,
        pin_host_memory=(dev.type == "cuda"),
    )
    sidecar = HostDualTrellisEngramV2(cfg, projection_device=dev)

    # Populate non-zero host tables and gates so parity test checks real non-trivial values.
    with torch.no_grad():
        for bank in sidecar.banks.values():
            for p in bank.parameters():
                p.normal_(mean=0.0, std=0.1)
        for layer_mod in sidecar.layers.values():
            layer_mod.uni_out_gate.normal_(mean=0.0, std=0.5)
            layer_mod.pos_gate_w.normal_(mean=0.0, std=0.3)
            if layer_mod.dw_conv is not None:
                layer_mod.dw_conv.weight.normal_(mean=0.0, std=0.05)

    schedule = build_prefetch_schedule(sidecar.bank_groups, stagger_launches=True, min_slack_layers=13)
    assert schedule.slack_for_layer(14) >= 13
    assert schedule.slack_for_layer(24) >= 23
    assert schedule.slack_for_layer(34) >= 32
    assert schedule.windows[0].launch_layer == 0
    assert schedule.windows[1].launch_layer == 1
    assert schedule.windows[2].launch_layer == 2

    engine = EngramV2PrefetchEngine(
        sidecar,
        device=dev,
        transfer_dtype=torch.float32,
        max_batch=4,
        max_seq=128,
        num_ring_slots=2,
    )
    assert sidecar.memory_footprint().gpu_embedding_bytes == 0

    bsz, seq_len = 2, 64
    token_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len), device=dev, dtype=torch.int64)
    position_ids = torch.arange(seq_len, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, seq_len) + 1000
    hidden_by_layer = {
        l_idx: torch.randn((bsz, seq_len, cfg.hidden_size), device=dev, dtype=torch.float32)
        for l_idx in cfg.engram_layers
    }

    # Simulate 40-layer forward pass launching async DMA at scheduled early layers.
    async_deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l_idx in range(40):
            engine.on_layer_begin(l_idx, token_ids)
            if l_idx in hidden_by_layer:
                async_deltas[l_idx] = engine.apply_layer(
                    l_idx, hidden_by_layer[l_idx], position_ids=position_ids
                )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        for l_idx in cfg.engram_layers:
            sync_delta = sidecar.forward_layer(
                l_idx, hidden_by_layer[l_idx], token_ids, position_ids=position_ids
            )
            max_err = float((async_deltas[l_idx] - sync_delta).abs().max().item())
            assert max_err < 1e-5, f"layer {l_idx} async/sync mismatch: max_err={max_err}"

    # Verify speculative rolling 2-token history produces bit-exact bank lookups vs full-sequence prefill.
    full_tokens = torch.randint(0, cfg.vocab_size, (2, 24), device="cpu", dtype=torch.int64)
    bank0 = sidecar.banks[sidecar.bank_map[14]]
    full_packed = bank0.gather_host_packed(full_tokens, out_dtype=torch.float32)

    spec = SpeculativeEngramPrefetcher(engine, batch_size=2)
    # Chunk 1: prefill first 10 tokens (all accepted).
    prefill = full_tokens[:, :10]
    spec.prefetch_step(prefill)
    got_prefill = engine.wait_and_get_bank_tensor(14).cpu().clone()
    assert torch.equal(got_prefill, full_packed[:, :10])
    spec.commit_accepted_tokens(prefill, accepted_lengths=[10, 10])

    # Chunk 2: speculative draft block of 8 tokens where seq 0 accepts 5 and seq 1 accepts 3.
    draft_block = full_tokens[:, 10:18].clone()
    draft_block[0, 5:] = 7  # rejected draft tail for seq 0
    draft_block[1, 3:] = 9  # rejected draft tail for seq 1
    spec.prefetch_step(draft_block)
    got_verify = engine.wait_and_get_bank_tensor(14).cpu().clone()
    assert torch.equal(got_verify[0, :5], full_packed[0, 10:15])
    assert torch.equal(got_verify[1, :3], full_packed[1, 10:13])
    spec.commit_accepted_tokens(draft_block, accepted_lengths=[5, 3])

    # Chunk 3: next decode tokens continuing strictly from each sequence's accepted position!
    next_tokens = torch.stack([full_tokens[0, 15:19], full_tokens[1, 13:17]], dim=0)
    spec.prefetch_step(next_tokens)
    got_next = engine.wait_and_get_bank_tensor(14).cpu().clone()
    assert torch.equal(got_next[0], full_packed[0, 15:19])
    assert torch.equal(got_next[1], full_packed[1, 13:17])


def test_hard_1204_dynamo_static_safety_and_zero_offset_slices() -> None:
    """StaticEngramV2Consumer compiles with fullgraph=True and zero forbidden Dynamo patterns."""
    # Static source audit for TorchDynamo-forbidden patterns in traced consumer forward.
    src = inspect.getsource(StaticEngramV2Consumer.forward) + inspect.getsource(
        StaticEngramV2Consumer._apply_order_static
    )
    for forbidden in ("inspect.signature", "callable(", "cuda_stream", "stream_handle"):
        assert forbidden not in src, f"forbidden Dynamo pattern {forbidden!r} found in consumer"

    # Verify zero-offset materialization on a non-zero TP rank slice.
    full_w = torch.randn((128, 64), dtype=torch.float32)
    rank1_view = full_w[64:128]
    assert rank1_view.storage_offset() > 0
    rank1_mat = materialize_zero_offset_copy(rank1_view)
    assert rank1_mat.storage_offset() == 0
    assert torch.equal(rank1_mat, rank1_view)

    dev = _test_device()
    cfg = EngramV2Config(
        hidden_size=64,
        vocab_size=256,
        engram_layers=(14,),
        buckets=1021,
        d_uni=16,
        d_bi=16,
        n_bi_dual_heads=1,
        d_tri=16,
        n_tri_dual_heads=1,
        d_skip=16,
        n_skip_dual_heads=1,
        gate_groups=4,
        use_causal_conv=True,
        pin_host_memory=(dev.type == "cuda"),
    )
    sidecar = HostDualTrellisEngramV2(cfg, projection_device=dev)
    with torch.no_grad():
        sidecar.layers["14"].uni_out_gate.fill_(0.25)

    bank = sidecar.banks[sidecar.bank_map[14]]
    consumer = StaticEngramV2Consumer(sidecar.layers["14"], bank, device=dev, dtype=torch.float32)
    for bname, buf in consumer.named_buffers():
        if buf is not None:
            assert buf.storage_offset() == 0, f"buffer {bname} has non-zero storage_offset"

    # Compile with fullgraph=True (backend='eager' verifies Dynamo graph capture with zero graph breaks).
    compiled = torch.compile(consumer, backend="eager", fullgraph=True)
    hidden = torch.randn((2, 32, cfg.hidden_size), device=dev, dtype=torch.float32)
    packed = torch.randn((2, 32, bank.total_dim), device=dev, dtype=torch.float32)
    pos = torch.arange(32, device=dev, dtype=torch.int64).unsqueeze(0).expand(2, 32) + 1024

    with torch.no_grad():
        eager_out = consumer(hidden, packed, pos)
        compiled_out = compiled(hidden, packed, pos)
    assert torch.allclose(compiled_out, eager_out, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_export_and_reload_roundtrip(table_dtype: torch.dtype) -> None:
    """Exporting in BF16 or FP8 E4M3 and reloading preserves CPU-only placement and accuracy."""
    torch.manual_seed(31)
    cfg = EngramV2Config(
        hidden_size=32,
        vocab_size=128,
        engram_layers=(14, 24),
        buckets=509,
        d_uni=16,
        d_bi=16,
        n_bi_dual_heads=1,
        d_tri=16,
        n_tri_dual_heads=1,
        d_skip=16,
        n_skip_dual_heads=1,
        gate_groups=4,
        pin_host_memory=False,
    )
    src = HostDualTrellisEngramV2(cfg)
    with torch.no_grad():
        for bank in src.banks.values():
            for p in bank.parameters():
                p.normal_(mean=0.0, std=0.2)
        for layer_mod in src.layers.values():
            layer_mod.uni_out_gate.normal_(mean=0.0, std=0.3)

    payload = src.export_sidecar(table_dtype=table_dtype)
    assert payload["gpu_embedding_bytes"] == 0
    assert payload["codec_label"] == "procedural-npk2"

    dst = HostDualTrellisEngramV2(cfg)
    dst.load_sidecar(payload)
    assert dst.memory_footprint().gpu_embedding_bytes == 0

    toks = torch.randint(0, 128, (2, 16), dtype=torch.int64)
    h = torch.randn((2, 16, 32), dtype=torch.float32)
    with torch.no_grad():
        y_src = src.forward_layer(14, h, toks)
        y_dst = dst.forward_layer(14, h, toks)
    rel_err = float((y_src - y_dst).norm() / y_src.norm().clamp_min(1e-6))
    tol = 0.02 if table_dtype == torch.bfloat16 else 0.12
    assert rel_err < tol, f"export roundtrip rel_err={rel_err:.4f} exceeded {tol}"
