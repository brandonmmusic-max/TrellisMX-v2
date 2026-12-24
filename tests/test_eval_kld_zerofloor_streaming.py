"""Unit tests for synchronous streaming transfers, allocator hygiene, and CLI watchdog in eval_kld_zerofloor.py."""

from __future__ import annotations

import ast
import faulthandler
import inspect
import json
from pathlib import Path
from typing import Any
import sys

import pytest
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parent.parent
ENCODER_DIR = REPO_ROOT / "encoder"
TESTS_DIR = REPO_ROOT / "tests"
for p in (str(REPO_ROOT), str(ENCODER_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_kld_zerofloor as ekz  # noqa: E402
from ds41_exact_forward import SharedAttnState  # noqa: E402
from test_ds41_ptq_orchestrator import _build_synthetic_ds41_checkpoint  # noqa: E402


def _eval_device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def test_bcast_window_tensor_synchronous_and_contiguous(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_bcast_window_tensor` omits `non_blocking=True` and passes contiguous device buffers to broadcast."""
    dev = _eval_device()
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()  # deliberately non-contiguous [6, 4]
    assert not base.is_contiguous()

    # Track calls to Tensor.to to assert non_blocking is never True.
    orig_to = torch.Tensor.to
    non_blocking_flags: list[bool] = []

    def spy_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if "non_blocking" in kwargs:
            non_blocking_flags.append(bool(kwargs["non_blocking"]))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy_to)

    # 1. Single-rank path (pg=None)
    out_single = ekz._bcast_window_tensor([base], 0, (6, 4), torch.bfloat16, dev, None, 0)
    assert out_single.device == dev
    assert out_single.dtype == torch.bfloat16
    assert out_single.is_contiguous()
    assert torch.equal(out_single.cpu(), base.to(torch.bfloat16))
    assert not any(non_blocking_flags)

    # 2. Distributed rank-0 and non-zero rank paths via mock dist.broadcast
    bcast_calls: list[tuple[torch.Tensor, int, Any]] = []
    fake_pg = object()

    def fake_broadcast(tensor: torch.Tensor, src: int = 0, group: Any = None) -> None:
        assert tensor.device == dev
        assert tensor.is_contiguous()
        bcast_calls.append((tensor.clone(), src, group))
        if src == 0 and tensor.shape == (6, 4) and len(bcast_calls) == 2:
            tensor.fill_(3.5)

    monkeypatch.setattr(dist, "broadcast", fake_broadcast)

    out_r0 = ekz._bcast_window_tensor([base], 0, (6, 4), torch.bfloat16, dev, fake_pg, 0)  # type: ignore[arg-type]
    assert out_r0.device == dev
    assert out_r0.is_contiguous()
    assert torch.equal(out_r0.cpu(), base.to(torch.bfloat16))

    out_r1 = ekz._bcast_window_tensor(None, 0, (6, 4), torch.bfloat16, dev, fake_pg, 1)  # type: ignore[arg-type]
    assert out_r1.device == dev
    assert out_r1.dtype == torch.bfloat16
    assert out_r1.is_contiguous()
    assert torch.all(out_r1.cpu() == 3.5)
    assert len(bcast_calls) == 2
    assert bcast_calls[0][1] == 0 and bcast_calls[0][2] is fake_pg
    assert bcast_calls[1][1] == 0 and bcast_calls[1][2] is fake_pg
    assert not any(non_blocking_flags)


def test_move_shared_attn_state_sync_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_move_shared_attn_state_sync` transfers all state tensors synchronously and contiguously."""
    dev = _eval_device()
    non_blocking_seen: list[bool] = []
    orig_to = torch.Tensor.to

    def spy_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if "non_blocking" in kwargs:
            non_blocking_seen.append(bool(kwargs["non_blocking"]))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy_to)

    st_cpu = SharedAttnState(
        compress_kv=torch.randn(1, 8, 16, dtype=torch.bfloat16).transpose(1, 2),
        index_k=torch.randn(1, 8, 4, dtype=torch.bfloat16),
        topk_idxs=torch.arange(16, dtype=torch.int32).reshape(1, 4, 4),
        candidate_blocks=None,
        candidate_block_size=16,
    )
    st_dev = ekz._move_shared_attn_state_sync(st_cpu, dev)
    assert st_dev.compress_kv is not None and st_dev.compress_kv.device == dev and st_dev.compress_kv.is_contiguous()
    assert st_dev.index_k is not None and st_dev.index_k.device == dev and st_dev.index_k.is_contiguous()
    assert st_dev.topk_idxs is not None and st_dev.topk_idxs.device == dev and st_dev.topk_idxs.is_contiguous()
    assert st_dev.candidate_blocks is None
    assert st_dev.candidate_block_size == 16

    st_back = ekz._move_shared_attn_state_sync(st_dev, "cpu")
    assert st_back.compress_kv is not None and st_back.compress_kv.device.type == "cpu"
    assert torch.equal(st_back.compress_kv, st_cpu.compress_kv.contiguous())
    assert not any(non_blocking_seen)


def test_call_run_ds41_layer_pre_ffn_ep_group_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_call_run_ds41_layer_pre_ffn` works with both legacy and ep_group-enabled pre-FFN signatures."""
    captured: dict[str, Any] = {}
    sentinel_pg = object()

    def fn_without_ep_group(
        h: Any,
        pre_mix: Any,
        layer_id: int,
        dense_weights: Any,
        shared_state: Any,
        schema: Any,
        *,
        loader: Any = None,
        engram_hash_ids_layer: Any = None,
    ) -> str:
        captured["without"] = (layer_id, loader, engram_hash_ids_layer)
        return "ok_without"

    monkeypatch.setattr(ekz, "run_ds41_layer_pre_ffn", fn_without_ep_group)
    res1 = ekz._call_run_ds41_layer_pre_ffn(
        torch.zeros(1), None, 3, {}, SharedAttnState(), object(), ep_group=sentinel_pg  # type: ignore[arg-type]
    )
    assert res1 == "ok_without"
    assert captured["without"][0] == 3

    def fn_with_ep_group(
        h: Any,
        pre_mix: Any,
        layer_id: int,
        dense_weights: Any,
        shared_state: Any,
        schema: Any,
        *,
        loader: Any = None,
        engram_hash_ids_layer: Any = None,
        ep_group: Any = None,
    ) -> str:
        captured["with"] = (layer_id, ep_group)
        return "ok_with"

    monkeypatch.setattr(ekz, "run_ds41_layer_pre_ffn", fn_with_ep_group)
    res2 = ekz._call_run_ds41_layer_pre_ffn(
        torch.zeros(1), None, 7, {}, SharedAttnState(), object(), ep_group=sentinel_pg  # type: ignore[arg-type]
    )
    assert res2 == "ok_with"
    assert captured["with"] == (7, sentinel_pg)


def test_streaming_evaluator_no_per_layer_empty_cache_and_zero_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify streaming evaluator omits per-layer empty_cache() and hits exact 0.0 zero-floor KLD."""
    # Static AST audit of _bcast_window_tensor, evaluate_matched_suite_streaming, and ds41_1214_loader
    loader_src = (ENCODER_DIR / "ds41_1214_loader.py").read_text(encoding="utf-8")
    eval_src = (ENCODER_DIR / "eval_kld_zerofloor.py").read_text(encoding="utf-8")
    assert "non_blocking=True" not in loader_src
    assert "non_blocking=True" not in eval_src

    src = inspect.getsource(ekz._bcast_window_tensor)
    assert "non_blocking" not in src

    stream_src = inspect.getsource(ekz.evaluate_matched_suite_streaming)
    tree = ast.parse(stream_src)
    fn_node = tree.body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    layer_barrier_found = False
    window_order_checked = 0
    for node in ast.walk(fn_node):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            if isinstance(node.iter.func, ast.Name) and node.iter.func.id == "enumerate":
                if node.iter.args and isinstance(node.iter.args[0], ast.Name) and node.iter.args[0].id == "lids":
                    for inner in ast.walk(node):
                        if isinstance(inner, ast.Attribute) and inner.attr == "empty_cache":
                            pytest.fail("torch.cuda.empty_cache() must not be called inside the per-layer loop")
                        if isinstance(inner, ast.Attribute) and inner.attr == "barrier":
                            layer_barrier_found = True
                    # Verify every `for w_idx in range(n_total)` inside the layer loop transfers
                    # SharedAttnState H2D BEFORE calling _bcast_window_tensor.
                    for sub in node.body:
                        if isinstance(sub, ast.For) and isinstance(sub.target, ast.Name) and sub.target.id == "w_idx":
                            lines_move_dev = [
                                n.lineno
                                for n in ast.walk(sub)
                                if isinstance(n, ast.Call)
                                and isinstance(n.func, ast.Name)
                                and n.func.id == "_move_shared_attn_state_sync"
                                and len(n.args) >= 2
                                and isinstance(n.args[1], ast.Name)
                                and n.args[1].id == "dev"
                            ]
                            lines_bcast = [
                                n.lineno
                                for n in ast.walk(sub)
                                if isinstance(n, ast.Call)
                                and isinstance(n.func, ast.Name)
                                and n.func.id == "_bcast_window_tensor"
                            ]
                            assert lines_move_dev and lines_bcast
                            assert max(lines_move_dev) < min(lines_bcast), (
                                "SharedAttnState H2D transfer must precede _bcast_window_tensor"
                            )
                            window_order_checked += 1
    assert layer_barrier_found, "Per-layer dist.barrier(group=pg) required to prevent inter-layer rank stagger"
    assert window_order_checked == 2, f"Expected teacher and student window loops, checked {window_order_checked}"

    ckpt_dir = tmp_path / "tiny_ckpt_3l"
    _build_synthetic_ds41_checkpoint(ckpt_dir, n_layers=3, n_experts=8, hidden=256, moe_inter=128, vocab_size=512)

    gen = torch.Generator().manual_seed(20261223)
    windows = [
        {"input_ids": torch.randint(0, 512, (24,), generator=gen), "domain": "code"},
        {"input_ids": torch.randint(0, 512, (24,), generator=gen), "domain": "math"},
    ]

    empty_cache_calls = 0
    orig_empty_cache = torch.cuda.empty_cache

    def spy_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1
        orig_empty_cache()

    monkeypatch.setattr(torch.cuda, "empty_cache", spy_empty_cache)
    dev = _eval_device()
    summary, records = ekz.evaluate_matched_suite_streaming(
        ckpt_dir,
        windows,
        v3_dir=None,
        layer_ids=[0, 1, 2],
        device=dev,
        tp_size=2,
        pg=None,
        suite_name="tiny_3l_zerofloor",
        expected_domains=None,
        bootstrap_resamples=50,
    )
    assert len(records) == 2
    assert summary["equal_domain_mean_kld"] == 0.0
    assert summary["unweighted_window_mean_kld"] == 0.0
    assert summary["top1_agreement_pct"] == 100.0
    assert summary["teacher_mean_ppl"] > 0.0
    if dev.type == "cuda":
        # Exactly one post-loop empty_cache() call across 3 layers (never per-layer).
        assert empty_cache_calls == 1
    else:
        assert empty_cache_calls == 0


def test_cli_faulthandler_timeout_flag_and_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--faulthandler-timeout` parses cleanly and arms/cancels faulthandler in `main()`."""
    parser = ekz.build_arg_parser()
    ns_default = parser.parse_args(["--model-dir", "m", "--windows-pt", "w.pt", "--out-json", "o.json"])
    assert ns_default.faulthandler_timeout == 0

    ns_set = parser.parse_args(
        ["--model-dir", "m", "--windows-pt", "w.pt", "--out-json", "o.json", "--faulthandler-timeout", "90"]
    )
    assert ns_set.faulthandler_timeout == 90

    ckpt_dir = tmp_path / "tiny_ckpt_cli"
    _build_synthetic_ds41_checkpoint(ckpt_dir, n_layers=2, n_experts=8, hidden=256, moe_inter=128, vocab_size=512)
    win_pt = tmp_path / "wins.pt"
    torch.save(
        [
            {"input_ids": torch.randint(0, 512, (16,)), "domain": "code"},
            {"input_ids": torch.randint(0, 512, (16,)), "domain": "math"},
        ],
        win_pt,
    )
    out_json = tmp_path / "selfcheck.json"

    events: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        faulthandler,
        "dump_traceback_later",
        lambda timeout, repeat=False, **kw: events.append(("arm", (timeout, repeat))),
    )
    monkeypatch.setattr(
        faulthandler,
        "cancel_dump_traceback_later",
        lambda: events.append(("cancel", None)),
    )
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    ekz.main(
        [
            "--model-dir",
            str(ckpt_dir),
            "--windows-pt",
            str(win_pt),
            "--self-check-zero-floor",
            "--faulthandler-timeout",
            "45",
            "--out-json",
            str(out_json),
        ]
    )
    assert events == [("arm", (45, True)), ("cancel", None)]
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["equal_domain_mean_kld"] == 0.0
