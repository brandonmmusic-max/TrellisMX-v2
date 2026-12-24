"""End-to-end CLI wiring, flag-audit, format-adapter, and 2-layer smoke tests for TrellisMX v2 H100 pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file as save_safetensors_np
from safetensors.torch import safe_open, save_file as save_safetensors_pt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
ENCODER_DIR = REPO_ROOT / "encoder"
if str(ENCODER_DIR) not in sys.path:
    sys.path.insert(0, str(ENCODER_DIR))

from encoder import npk2_spec
from encoder.ds41_1214_loader import DS41ShardLoader, quantize_mxfp4_reference, quantize_mxfp8_reference
from encoder.eval_kld_zerofloor import EQUAL11_DOMAINS as EVAL_EQUAL11_DOMAINS
from encoder.eval_kld_zerofloor import MatchedDS41StreamingEngine, evaluate_matched_suite
from encoder.run_8xh100_ptq import (
    _load_calib_activations,
    audit_pcal_domain_balance,
    stage2_encode_distributed,
)
from qad.discrete_windowed_qad import (
    DiscreteQADConfig,
    DiscreteWindowedQADEngine,
    PinnedInt8MasterStore,
)
from qad.mtp_d_adapters import verify_draft_artifact_binding
from qad.run_discrete_qad import (
    _compute_routed_expert_gradients,
    _materialize_bucket_grad,
    _register_student_shards_into_master_store,
    _sync_master_store_back_to_student,
)
from qad.run_wave1_qad import (
    build_ds41_v2_config_from_checkpoint,
    compute_student_artifact_sha256,
    export_student_checkpoint,
    load_student_from_v3_or_qad_dir,
    populate_student_base_from_ds41_checkpoint,
    populate_teacher_from_ds41_checkpoint,
)
from qad.student_ds41_v2 import (
    RATE_BY_CODE,
    DeepSeekV41TrellisV2Student,
    OnlineTeacherRunner,
)
from qad.wave1_continuous_qad import Wave1Sample


PIPELINE_SH = REPO_ROOT / "scripts" / "run_h100_full_pipeline.sh"
LOCK_FILE = REPO_ROOT / "spec" / "npk2_lock.json"

QAD_DRIVERS = (
    REPO_ROOT / "qad" / "run_wave1_qad.py",
    REPO_ROOT / "qad" / "run_discrete_qad.py",
    REPO_ROOT / "qad" / "run_wave2_opd.py",
    REPO_ROOT / "qad" / "run_draft_align.py",
)

ALL_STAGE_DRIVERS = (
    REPO_ROOT / "data" / "build_equal11_eval.py",
    REPO_ROOT / "data" / "build_disjoint_splits.py",
    REPO_ROOT / "data" / "verify_zero_leakage.py",
    REPO_ROOT / "encoder" / "run_8xh100_ptq.py",
    REPO_ROOT / "encoder" / "eval_kld_zerofloor.py",
    *QAD_DRIVERS,
)

EQUAL11_BUILD_DOMAINS = (
    "agentic",
    "chat",
    "code",
    "legal",
    "long_context",
    "math",
    "multilingual",
    "pretraining",
    "safety",
    "science",
    "swe",
)

OOD15_BUILD_DOMAINS = (
    "agriculture_ecology",
    "astronomy_astrophysics",
    "biomedical_clinical",
    "classical_literature",
    "earth_climate_science",
    "economics_policy",
    "electrical_engineering",
    "financial_filings",
    "historical_archives",
    "linguistics_grammar",
    "materials_chemistry",
    "mechanical_aerospace",
    "music_art_theory",
    "patents_ip",
    "philosophy_ethics",
)


def _cpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    return env


def _active_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    return env


def _run_py(
    script: Path,
    args: list[str],
    *,
    check: bool = True,
    use_gpu: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO_ROOT),
        env=_active_env() if use_gpu else _cpu_env(),
        capture_output=True,
        text=True,
        check=check,
    )


def _get_script_help_stdout(script: Path) -> str:
    """Invoke ``script --help`` and return stdout.

    Data builders under ``data/`` import ``pyarrow`` at module import time for
    parquet serialization. When the test virtualenv omits ``pyarrow``, fall back
    for ``data/`` scripts only to executing the real script's ``argparse``
    ``--help`` path with stubbed ``pyarrow`` modules so every CLI option is
    still verified directly from the script's parser.
    """
    hres = _run_py(script, ["--help"], check=False)
    if hres.returncode == 0:
        return hres.stdout
    if script.parent.name == "data" and "No module named 'pyarrow'" in hres.stderr:
        stub_runner = (
            "import runpy, sys, types; "
            "pa = types.ModuleType('pyarrow'); "
            "pq = types.ModuleType('pyarrow.parquet'); "
            "pa.parquet = pq; "
            "sys.modules['pyarrow'] = pa; "
            "sys.modules['pyarrow.parquet'] = pq; "
            "target = sys.argv[1]; "
            "sys.argv = [target, '--help']; "
            "runpy.run_path(target, run_name='__main__')"
        )
        hres = subprocess.run(
            [sys.executable, "-c", stub_runner, str(script)],
            cwd=str(REPO_ROOT),
            env=_cpu_env(),
            capture_output=True,
            text=True,
            check=False,
        )
    assert hres.returncode == 0, (
        f"{script.name} --help failed (rc={hres.returncode}):\n"
        f"STDOUT:\n{hres.stdout}\nSTDERR:\n{hres.stderr}"
    )
    return hres.stdout


def _build_synthetic_ds41_checkpoint(
    ckpt_dir: Path,
    *,
    n_layers: int = 2,
    n_experts: int = 8,
    hidden: int = 128,
    moe_inter: int = 128,
    top_k: int = 2,
    vocab_size: int = 256,
    seed: int = 101,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    weight_map: dict[str, str] = {}

    top_tensors = {
        "embed.weight": (torch.randn((vocab_size, hidden), generator=gen) * 0.25).to(torch.bfloat16),
        "norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "head.weight": (torch.randn((vocab_size, hidden), generator=gen) * 0.15).to(torch.bfloat16),
    }
    top_shard = "model-00001-of-00003.safetensors"
    save_safetensors_pt(top_tensors, str(ckpt_dir / top_shard))
    for k in top_tensors:
        weight_map[k] = top_shard

    for lid in range(n_layers):
        ltensors: dict[str, torch.Tensor] = {
            f"layers.{lid}.ffn.gate.weight": (torch.randn((n_experts, hidden), generator=gen) * 0.1).to(torch.bfloat16),
            f"layers.{lid}.ffn.gate.bias": torch.zeros((n_experts,), dtype=torch.float32),
            f"layers.{lid}.attn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
            f"layers.{lid}.ffn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        }
        dense_specs = [
            (f"layers.{lid}.attn.wq_a", (64, hidden)),
            (f"layers.{lid}.attn.wkv", (64, hidden)),
            (f"layers.{lid}.attn.wo_b", (hidden, hidden)),
            (f"layers.{lid}.ffn.shared_experts.w1", (moe_inter, hidden)),
            (f"layers.{lid}.ffn.shared_experts.w3", (moe_inter, hidden)),
            (f"layers.{lid}.ffn.shared_experts.w2", (hidden, moe_inter)),
        ]
        for base_k, shape in dense_specs:
            wf = torch.randn(shape, generator=gen) * (0.05 / math.sqrt(shape[1] / 64.0))
            q8, s8, _ = quantize_mxfp8_reference(wf, block_shape=(32, 32))
            ltensors[f"{base_k}.weight"] = q8
            ltensors[f"{base_k}.scale"] = s8

        for e in range(n_experts):
            amp = 0.08 * (1.0 + 0.3 * (e == 0))
            for pname, shape in (("w1", (moe_inter, hidden)), ("w3", (moe_inter, hidden)), ("w2", (hidden, moe_inter))):
                wf = torch.randn(shape, generator=gen) * amp
                w4, s4, _ = quantize_mxfp4_reference(wf, block_size=32, pack_dtype=torch.int8)
                ltensors[f"layers.{lid}.ffn.experts.{e}.{pname}.weight"] = w4
                ltensors[f"layers.{lid}.ffn.experts.{e}.{pname}.scale"] = s4

        shard_name = f"model-{lid + 2:05d}-of-{n_layers + 1:05d}.safetensors"
        save_safetensors_pt(ltensors, str(ckpt_dir / shard_name))
        for k in ltensors:
            weight_map[k] = shard_name

    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": n_layers,
            "n_routed_experts": n_experts,
            "n_shared_experts": 1,
            "num_experts_per_tok": top_k,
            "scoring_func": "sqrtsoftplus",
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return ckpt_dir


def _build_synthetic_step1_artifacts(
    splits_dir: Path,
    eval_dir: Path,
    *,
    vocab_size: int = 256,
    seq_short: int = 32,
    seq_long: int = 48,
    seed: int = 2026,
) -> None:
    """Create exact Step 1 `.safetensors` + manifest directory layouts for splits and sealed eval packs."""
    rng = np.random.default_rng(seed)
    packs_dir = splits_dir / "packs"
    packs_dir.mkdir(parents=True, exist_ok=True)

    p_val = rng.integers(0, vocab_size, size=(6, seq_short), dtype=np.int32)
    p_cal = rng.integers(0, vocab_size, size=(10, seq_short), dtype=np.int32)
    p_draft = rng.integers(0, vocab_size, size=(8, seq_short), dtype=np.int32)
    p_qad_short = rng.integers(0, vocab_size, size=(12, seq_short), dtype=np.int32)
    p_qad_long = rng.integers(0, vocab_size, size=(4, seq_long), dtype=np.int32)

    save_safetensors_np({"input_ids": p_val}, str(packs_dir / "P_VAL.safetensors"))
    save_safetensors_np({"input_ids": p_cal}, str(packs_dir / "P_CAL.safetensors"))
    save_safetensors_np({"input_ids": p_draft}, str(packs_dir / "P_DRAFT.safetensors"))
    save_safetensors_np({"input_ids": p_qad_short}, str(packs_dir / "P_QAD_2048.safetensors"))
    save_safetensors_np({"input_ids": p_qad_long}, str(packs_dir / "P_QAD_8192.safetensors"))

    splits_manifest = {
        "schema_version": "trellismx.v2.disjoint-splits.v1",
        "splits": {
            "P_VAL": {"path": str(packs_dir / "P_VAL.safetensors"), "seq_len": seq_short, "num_windows": int(p_val.shape[0])},
            "P_CAL": {
                "path": str(packs_dir / "P_CAL.safetensors"),
                "seq_len": seq_short,
                "num_windows": int(p_cal.shape[0]),
                "domain_shares": {
                    "chat": 0.25,
                    "code": 0.20,
                    "math": 0.20,
                    "pretraining": 0.15,
                    "swe": 0.10,
                    "tool_agentic": 0.10,
                },
                "swe_share": 0.10,
                "tool_agentic_share": 0.10,
            },
            "P_DRAFT": {"path": str(packs_dir / "P_DRAFT.safetensors"), "seq_len": seq_short, "num_windows": int(p_draft.shape[0])},
            "P_QAD": {
                "rollout_domain_tokens": {"chat": 300, "code": 250, "math": 250, "swe": 100, "tool_agentic": 100},
                "raw_complement_domain_tokens": {"pretraining": 140, "code": 70, "multilingual": 70, "legal": 60, "safety": 37, "science": 37, "long_context": 36},
                "pack_files": {
                    "P_QAD_2048.safetensors": {
                        "path": str(packs_dir / "P_QAD_2048.safetensors"),
                        "bucket": "short_2k_4k",
                        "seq_len": 2048,
                        "num_windows": int(p_qad_short.shape[0]),
                    },
                    "P_QAD_8192.safetensors": {
                        "path": str(packs_dir / "P_QAD_8192.safetensors"),
                        "bucket": "long_8k_16k",
                        "seq_len": 8192,
                        "num_windows": int(p_qad_long.shape[0]),
                    },
                },
            },
        },
    }
    (splits_dir / "splits_manifest.json").write_text(json.dumps(splits_manifest, indent=2) + "\n", encoding="utf-8")

    # Sealed Equal-11 (2K & 8K), OOD-15, and LongCtx-32K
    e11_dir = eval_dir / "equal11"
    ood_dir = eval_dir / "ood15"
    lc_dir = eval_dir / "longctx_32k"
    e11_dir.mkdir(parents=True, exist_ok=True)
    ood_dir.mkdir(parents=True, exist_ok=True)
    lc_dir.mkdir(parents=True, exist_ok=True)

    e11_suites: dict[str, Any] = {}
    for label, slen in (("equal11_2k", seq_short), ("equal11_8k", seq_long)):
        wins = rng.integers(0, vocab_size, size=(len(EQUAL11_BUILD_DOMAINS) * 2, slen), dtype=np.int32)
        doms = [d for d in EQUAL11_BUILD_DOMAINS for _ in range(2)]
        comb_p = e11_dir / f"{label}_all.safetensors"
        save_safetensors_np({"input_ids": wins}, str(comb_p))
        e11_suites[label] = {
            "combined_path": str(comb_p),
            "seq_len": slen,
            "window_domains": doms,
        }
    (e11_dir / "equal11_manifest.json").write_text(
        json.dumps({"suites": e11_suites}, indent=2) + "\n",
        encoding="utf-8",
    )

    ood_wins = rng.integers(0, vocab_size, size=(len(OOD15_BUILD_DOMAINS) * 2, seq_short), dtype=np.int32)
    ood_doms = [d for d in OOD15_BUILD_DOMAINS for _ in range(2)]
    ood_comb = ood_dir / "ood15_all.safetensors"
    save_safetensors_np({"input_ids": ood_wins}, str(ood_comb))
    (ood_dir / "ood15_manifest.json").write_text(
        json.dumps({"combined_path": str(ood_comb), "seq_len": seq_short, "window_domains": ood_doms}, indent=2) + "\n",
        encoding="utf-8",
    )

    lc_wins = rng.integers(0, vocab_size, size=(2, seq_long), dtype=np.int32)
    lc_st = lc_dir / "longctx_32k_needles.safetensors"
    save_safetensors_np({"input_ids": lc_wins}, str(lc_st))
    (lc_dir / "longctx_32k_manifest.json").write_text(
        json.dumps(
            {
                "path": str(lc_st),
                "seq_len": seq_long,
                "windows": [{"window_idx": 0, "target_depth": 0.25}, {"window_idx": 1, "target_depth": 0.75}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. --help Checks for All Drivers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("driver_path", QAD_DRIVERS, ids=lambda p: p.name)
def test_qad_cli_drivers_help(driver_path: Path) -> None:
    res = _run_py(driver_path, ["--help"])
    assert res.returncode == 0
    assert "usage:" in res.stdout.lower()
    assert "--lock-file" in res.stdout
    assert "--smoke-layers" in res.stdout
    assert "--resume" in res.stdout


# ---------------------------------------------------------------------------
# 2. run_h100_full_pipeline.sh --dry-run & 100% Flag Match Audit
# ---------------------------------------------------------------------------

def test_pipeline_dry_run_zero_pending_and_100pct_flag_match() -> None:
    res = subprocess.run(
        ["bash", str(PIPELINE_SH), "--dry-run"],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"--dry-run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    combined = res.stdout + "\n" + res.stderr

    # Zero PENDING steps and zero legacy --bit-mode monokor references
    assert "PENDING" not in combined
    assert "--bit-mode monokor" not in combined
    assert "--bit-mode direct" in combined
    assert "spec/npk2_lock.json" in combined

    # All four QAD CLI drivers and both encoder drivers appear cleanly in dry-run commands
    for expected_driver in (
        "data/build_equal11_eval.py",
        "data/build_disjoint_splits.py",
        "data/verify_zero_leakage.py",
        "encoder/run_8xh100_ptq.py",
        "encoder/eval_kld_zerofloor.py",
        "qad/run_wave1_qad.py",
        "qad/run_discrete_qad.py",
        "qad/run_wave2_opd.py",
        "qad/run_draft_align.py",
    ):
        assert expected_driver in res.stdout, f"Expected {expected_driver} in --dry-run output"

    # Extract every [DRY-RUN CMD] invoking a Python driver and verify EVERY --flag against --help
    help_cache: dict[Path, set[str]] = {}
    cmd_lines = [ln[len("[DRY-RUN CMD] ") :] for ln in res.stdout.splitlines() if ln.startswith("[DRY-RUN CMD] ")]
    assert len(cmd_lines) >= 12

    checked_drivers: set[str] = set()
    for line in cmd_lines:
        if "<< 'PYEOF'" in line:
            continue
        tokens = shlex.split(line)
        py_idx = next((i for i, tok in enumerate(tokens) if tok.endswith(".py")), None)
        if py_idx is None:
            continue
        script_path = Path(tokens[py_idx])
        assert script_path.is_file(), f"Dry-run script does not exist: {script_path}"
        checked_drivers.add(script_path.name)

        if script_path not in help_cache:
            help_stdout = _get_script_help_stdout(script_path)
            help_cache[script_path] = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", help_stdout))

        valid_flags = help_cache[script_path]
        passed_flags = [tok.split("=", 1)[0] for tok in tokens[py_idx + 1 :] if tok.startswith("--")]
        assert passed_flags, f"No CLI flags parsed for {script_path}"
        for flag in passed_flags:
            assert flag in valid_flags, f"Flag {flag!r} passed to {script_path.name} missing from --help ({sorted(valid_flags)})"

    # Confirm all 9 stage Python scripts were flag-audited
    assert {
        "build_equal11_eval.py",
        "build_disjoint_splits.py",
        "verify_zero_leakage.py",
        "run_8xh100_ptq.py",
        "eval_kld_zerofloor.py",
        "run_wave1_qad.py",
        "run_discrete_qad.py",
        "run_wave2_opd.py",
        "run_draft_align.py",
    }.issubset(checked_drivers)

    # Confirm upgraded Steps 4, 5, 6 memory-safe modes, grad_accum, and disjoint schedule offsets
    assert "--teacher-mode nvme_cache" in res.stdout
    assert "--teacher-cache-dir" in res.stdout
    assert "--grad-accum 64" in res.stdout
    assert "--schedule-offset 0" in res.stdout
    assert "--schedule-offset 9600" in res.stdout
    assert "--schedule-offset 22000" in res.stdout
    assert "--teacher-mode pinned_cpu_stream" in res.stdout


# ---------------------------------------------------------------------------
# 3. Step 1 (.safetensors) -> Steps 2/3/8 (.pt) Adapter Verification
# ---------------------------------------------------------------------------

def test_step1_safetensors_to_pt_adapters_compatible_with_ptq_and_eval(tmp_path: Path) -> None:
    model_dir = _build_synthetic_ds41_checkpoint(tmp_path / "model")
    splits_dir = tmp_path / "splits"
    eval_dir = tmp_path / "eval"
    _build_synthetic_step1_artifacts(splits_dir, eval_dir, vocab_size=256)

    # Extract and execute the exact adapter commands from run_h100_full_pipeline.sh
    env = _cpu_env()
    env.update(
        {
            "TRELLISMX_ROOT": str(tmp_path),
            "TRELLISMX_CODE_DIR": str(REPO_ROOT),
            "TRELLISMX_SPLITS_DIR": str(splits_dir),
            "TRELLISMX_EVAL_DATA_DIR": str(eval_dir),
            "TRELLISMX_PYTHON": sys.executable,
        }
    )
    script_snippet = (
        f"source <(sed '/^# Main Dispatch/,$d' {shlex.quote(str(PIPELINE_SH))})\n"
        "DRY_RUN=0\n"
        "ensure_pcal_pt\n"
        "ensure_eval_windows_pt\n"
        "echo PCAL=$(resolve_pcal_path)\n"
    )
    res = subprocess.run(["bash", "-c", script_snippet], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Adapter failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    pcal_pt = splits_dir / "packs" / "P_CAL.pt"
    assert pcal_pt.is_file()
    loader = DS41ShardLoader(model_dir)
    acts, domains = _load_calib_activations(pcal_pt, loader)
    assert acts.shape == (10, 32, 128)
    audit = audit_pcal_domain_balance(domains)
    assert audit["swe_cap_passed"] and audit["tool_agentic_cap_passed"]

    for fname in ("equal11_2k_windows.pt", "equal11_8k_windows.pt", "ood15_2k_windows.pt", "longctx_32k_windows.pt"):
        assert (eval_dir / fname).is_file(), f"Adapter did not produce {fname}"

    # Verify eval_kld_zerofloor consumes equal11_2k_windows.pt cleanly with exact 0.0 zero-floor parity
    wins_2k = torch.load(eval_dir / "equal11_2k_windows.pt", map_location="cpu", weights_only=False)
    eng = MatchedDS41StreamingEngine(model_dir, v3_dir=None, layer_ids=[0, 1], device="cpu", tp_size=2)
    summary, _ = evaluate_matched_suite(
        eng,
        eng,
        wins_2k,
        suite_name="equal11_2k",
        expected_domains=EVAL_EQUAL11_DOMAINS,
        bootstrap_resamples=100,
    )
    assert summary["equal_expected_complete"] is True
    assert summary["equal_domain_mean_kld"] == 0.0


# ---------------------------------------------------------------------------
# 4. Fail-Closed Lock File, Split, and Temperature Guards
# ---------------------------------------------------------------------------

def test_cli_drivers_fail_closed_on_tampered_lock_and_invalid_invariants(tmp_path: Path) -> None:
    bad_lock = tmp_path / "bad_lock.json"
    doc = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    doc["bit_mode"] = "monokor"  # mismatches lock_sha256 & spec
    bad_lock.write_text(json.dumps(doc), encoding="utf-8")

    # Every QAD driver must refuse tampered lock file immediately
    for drv, extra in (
        (REPO_ROOT / "qad" / "run_wave1_qad.py", ["--teacher-dir", str(tmp_path), "--student-dir", str(tmp_path), "--splits-dir", str(tmp_path), "--out-dir", str(tmp_path / "o1")]),
        (REPO_ROOT / "qad" / "run_discrete_qad.py", ["--teacher-dir", str(tmp_path), "--student-dir", str(tmp_path), "--splits-dir", str(tmp_path), "--out-dir", str(tmp_path / "o2")]),
        (REPO_ROOT / "qad" / "run_wave2_opd.py", ["--teacher-dir", str(tmp_path), "--student-dir", str(tmp_path), "--splits-dir", str(tmp_path), "--out-dir", str(tmp_path / "o3")]),
        (REPO_ROOT / "qad" / "run_draft_align.py", ["--target-dir", str(tmp_path), "--base-model-dir", str(tmp_path), "--splits-dir", str(tmp_path), "--out-dir", str(tmp_path / "o4")]),
    ):
        res = _run_py(drv, [*extra, "--lock-file", str(bad_lock)], check=False)
        assert res.returncode != 0, f"{drv.name} accepted tampered lock file"

    # Wave-2 OPD must reject T=0.0
    res_t0_w2 = _run_py(
        REPO_ROOT / "qad" / "run_wave2_opd.py",
        ["--teacher-dir", str(tmp_path), "--student-dir", str(tmp_path), "--splits-dir", str(tmp_path), "--out-dir", str(tmp_path / "o5"), "--temperature", "0.0"],
        check=False,
    )
    assert res_t0_w2.returncode != 0

    # Draft aligner must reject non-P_DRAFT split and T=0.0
    res_bad_split = _run_py(
        REPO_ROOT / "qad" / "run_draft_align.py",
        ["--target-dir", str(tmp_path), "--base-model-dir", str(tmp_path), "--splits-dir", str(tmp_path), "--split", "P_QAD", "--out-dir", str(tmp_path / "o6")],
        check=False,
    )
    assert res_bad_split.returncode != 0


# ---------------------------------------------------------------------------
# 5. Full Synthetic 2-Layer End-to-End Smoke Chain (Steps 2 -> 4 -> 5 -> 6 -> 7 -> 8 + --resume)
# ---------------------------------------------------------------------------

def test_synthetic_2layer_end_to_end_cli_chain_and_resume(tmp_path: Path) -> None:
    model_dir = _build_synthetic_ds41_checkpoint(tmp_path / "model", n_layers=2, n_experts=8, hidden=128, moe_inter=128, vocab_size=256)
    splits_dir = tmp_path / "splits"
    eval_dir = tmp_path / "eval"
    _build_synthetic_step1_artifacts(splits_dir, eval_dir, vocab_size=256, seq_short=24, seq_long=32)

    # Materialize P_CAL.pt and eval windows .pt (Step 1d adapter)
    from safetensors.torch import load_file as st_load
    pcal_ids = st_load(str(splits_dir / "packs" / "P_CAL.safetensors"))["input_ids"].to(torch.long)
    pcal_pt = splits_dir / "packs" / "P_CAL.pt"
    torch.save({"input_ids": pcal_ids[:4], "domains": ["chat", "code", "math", "pretraining"]}, pcal_pt)

    e11_ids = st_load(str(eval_dir / "equal11" / "equal11_2k_all.safetensors"))["input_ids"].to(torch.long)
    e11_doms = json.loads((eval_dir / "equal11" / "equal11_manifest.json").read_text())["suites"]["equal11_2k"]["window_domains"]
    e11_pt = eval_dir / "equal11_2k_windows.pt"
    torch.save([{"input_ids": e11_ids[i], "domain": e11_doms[i]} for i in range(e11_ids.shape[0])], e11_pt)

    # Step 2: 2-layer PTQ with direct bit-mode & lock file
    ptq_dir = tmp_path / "ptq_2layer"
    res_ptq = _run_py(
        REPO_ROOT / "encoder" / "run_8xh100_ptq.py",
        [
            "--model-dir", str(model_dir),
            "--lock-file", str(LOCK_FILE),
            "--pcal-path", str(pcal_pt),
            "--out-dir", str(ptq_dir),
            "--target-bpw", "2.445",
            "--bit-mode", "direct",
            "--arithmetic", "half2",
            "--tp-size", "2",
            "--sidecar-rank", "16",
            "--smoke-layers", "2",
            "--viterbi-beam", "8",
        ],
    )
    assert (ptq_dir / "trellismx_v2_manifest.json").is_file(), res_ptq.stderr

    # Step 4: Wave-1 continuous QAD (2-layer smoke + canary + JSONL + resume)
    w1_dir = tmp_path / "wave1_out"
    w1_canary = tmp_path / "step4_canary.json"
    w1_jsonl = tmp_path / "step4_metrics.jsonl"
    w1_args = [
        "--teacher-dir", str(model_dir),
        "--student-dir", str(ptq_dir),
        "--lock-file", str(LOCK_FILE),
        "--splits-dir", str(splits_dir),
        "--eval-dir", str(eval_dir),
        "--out-dir", str(w1_dir),
        "--total-steps", "4",
        "--grad-accum", "1",
        "--warmup-steps", "1",
        "--lr-dense", "5e-4",
        "--lr-s0", "2e-3",
        "--lr-sidecar", "2e-3",
        "--lr-norm", "5e-4",
        "--hmse-weight", "0.02",
        "--canary-step", "4",
        "--min-pval-z-score", "-100.0",
        "--max-onpolicy-raw-divergence", "1.0",
        "--no-step0-completion-sanity",
        "--canary-out-json", str(w1_canary),
        "--metrics-jsonl", str(w1_jsonl),
        "--teacher-mode", "resident",
        "--smoke-layers", "2",
        "--max-tokens-per-sample", "24",
        "--tile-block-n", "16",
        "--tile-block-v", "64",
        "--seed", "20261223",
    ]
    _run_py(REPO_ROOT / "qad" / "run_wave1_qad.py", w1_args)
    assert w1_canary.is_file()
    assert w1_jsonl.is_file() and len(w1_jsonl.read_text().strip().splitlines()) == 4
    w1_doc = json.loads(w1_canary.read_text())
    assert w1_doc["canary_report"]["all_passed"] is True
    assert w1_doc["canary_report"]["frozen_codes_unchanged"] is True
    assert w1_doc["student_load"]["tile_layout"] == "n4k64"
    assert w1_doc["student_load"]["tp_chunks"] == 2
    assert (w1_dir / "trellismx_v2_manifest.json").is_file()
    with safe_open(str(w1_dir / "trellismx_v2" / "tp2" / "layer-000-rank-0.safetensors"), framework="pt", device="cpu") as sf:
        assert (sf.metadata() or {}).get("zero_reencode_export") == "true"
        assert "qad.dense.attn.wq_b.weight_fp8" in set(sf.keys())

    # Step 4 --resume idempotence
    res_w1_res = _run_py(REPO_ROOT / "qad" / "run_wave1_qad.py", [*w1_args, "--resume"])
    assert "skipping" in res_w1_res.stdout.lower()

    # Step 5a & 5b: Discrete windowed QAD + 2-checkpoint A/B gate + selected pointer + --resume
    d64_dir = tmp_path / "discrete_64"
    d192_dir = tmp_path / "discrete_192"
    gate_64 = tmp_path / "gate_64.json"
    gate_192 = tmp_path / "gate_192.json"
    sel_ptr = tmp_path / "post_step5_selected.txt"
    d64_jsonl = tmp_path / "step5a_metrics.jsonl"
    d192_jsonl = tmp_path / "step5b_metrics.jsonl"

    _run_py(
        REPO_ROOT / "qad" / "run_discrete_qad.py",
        [
            "--teacher-dir", str(model_dir),
            "--student-dir", str(w1_dir),
            "--baseline-dir", str(w1_dir),
            "--lock-file", str(LOCK_FILE),
            "--splits-dir", str(splits_dir),
            "--eval-dir", str(eval_dir),
            "--out-dir", str(d64_dir),
            "--steps", "2",
            "--full-sweep-interval", "2",
            "--hysteresis-tau", "0.05",
            "--min-relative-drop", "0.03",
            "--gate-out-json", str(gate_64),
            "--metrics-jsonl", str(d64_jsonl),
            "--teacher-mode", "resident",
            "--smoke-layers", "2",
            "--max-tokens-per-sample", "24",
            "--max-eval-windows", "4",
            "--tile-block-n", "16",
            "--tile-block-v", "64",
            "--seed", "20261223",
        ],
    )
    assert gate_64.is_file()
    assert len(d64_jsonl.read_text().strip().splitlines()) == 2

    d192_args = [
        "--teacher-dir", str(model_dir),
        "--student-dir", str(d64_dir),
        "--baseline-dir", str(w1_dir),
        "--lock-file", str(LOCK_FILE),
        "--splits-dir", str(splits_dir),
        "--eval-dir", str(eval_dir),
        "--out-dir", str(d192_dir),
        "--steps", "4",
        "--full-sweep-interval", "4",
        "--hysteresis-tau", "0.05",
        "--min-relative-drop", "0.03",
        "--prev-gate-json", str(gate_64),
        "--gate-out-json", str(gate_192),
        "--selected-pointer", str(sel_ptr),
        "--metrics-jsonl", str(d192_jsonl),
        "--teacher-mode", "resident",
        "--smoke-layers", "2",
        "--max-tokens-per-sample", "24",
        "--max-eval-windows", "4",
        "--tile-block-n", "16",
        "--tile-block-v", "64",
        "--seed", "20261223",
    ]
    _run_py(REPO_ROOT / "qad" / "run_discrete_qad.py", d192_args)
    assert gate_192.is_file() and sel_ptr.is_file()
    gate_doc = json.loads(gate_192.read_text())
    assert gate_doc["decision"] in ("PASS", "HOLD")
    assert set(gate_doc["evaluated_steps"]) == {2, 4}
    selected_post_step5 = Path(sel_ptr.read_text().strip())
    assert selected_post_step5.is_dir()

    # Step 5b --resume idempotence
    res_d_res = _run_py(REPO_ROOT / "qad" / "run_discrete_qad.py", [*d192_args, "--resume"])
    assert "skipping" in res_d_res.stdout.lower()

    # Step 6: Wave-2 Student-OPD + 32K recall & router drift canary + --resume
    w2_dir = tmp_path / "wave2_final"
    w2_canary = tmp_path / "step6_canary.json"
    w2_jsonl = tmp_path / "step6_metrics.jsonl"
    w2_args = [
        "--teacher-dir", str(model_dir),
        "--student-dir", str(selected_post_step5),
        "--lock-file", str(LOCK_FILE),
        "--splits-dir", str(splits_dir),
        "--eval-dir", str(eval_dir),
        "--out-dir", str(w2_dir),
        "--total-steps", "4",
        "--student-rollout-frac", "0.25",
        "--rollout-seq-len", "8",
        "--rollout-concurrency", "2",
        "--temperature", "1.0",
        "--router-lr-scale", "0.1",
        "--max-teacher-nll", "50.0",
        "--min-recall-32k", "0.01",
        "--max-jaccard-drift-pp", "50.0",
        "--max-ep8-load-ratio", "10.0",
        "--max-32k-kld-multiplier", "2.0",
        "--canary-every-steps", "4",
        "--indexer-pos-threshold", "8",
        "--canary-out-json", str(w2_canary),
        "--metrics-jsonl", str(w2_jsonl),
        "--teacher-mode", "resident",
        "--smoke-layers", "2",
        "--max-tokens-per-sample", "24",
        "--max-prompt-tokens", "8",
        "--tile-block-n", "16",
        "--tile-block-v", "64",
        "--seed", "20261223",
    ]
    _run_py(REPO_ROOT / "qad" / "run_wave2_opd.py", w2_args)
    assert w2_canary.is_file() and w2_jsonl.is_file()
    w2_doc = json.loads(w2_canary.read_text())
    assert w2_doc["steps_completed"] == 4
    assert w2_doc["opd_steps"] >= 1
    assert w2_doc["canary_report"]["all_passed"] is True
    assert w2_doc["canary_report"]["frozen_codes_unchanged"] is True
    assert (w2_dir / "trellismx_v2_manifest.json").is_file()

    # Step 6 --resume idempotence
    res_w2_res = _run_py(REPO_ROOT / "qad" / "run_wave2_opd.py", [*w2_args, "--resume"])
    assert "skipping" in res_w2_res.stdout.lower()

    # Step 7: Post-QAD HSM + HSGD MTP-7 draft alignment on P_DRAFT at T=1.0 + binding check + --resume
    draft_dir = tmp_path / "draft_out"
    draft_eval = tmp_path / "step7_eval.json"
    draft_jsonl = tmp_path / "step7_metrics.jsonl"
    draft_args = [
        "--target-dir", str(w2_dir),
        "--base-model-dir", str(model_dir),
        "--lock-file", str(LOCK_FILE),
        "--splits-dir", str(splits_dir),
        "--split", "P_DRAFT",
        "--out-dir", str(draft_dir),
        "--temperature", "1.0",
        "--steps", "4",
        "--num-draft-steps", "7",
        "--kl-warmup-steps", "2",
        "--mc-trials", "2",
        "--max-tokens-per-sample", "24",
        "--smoke-layers", "2",
        "--metrics-jsonl", str(draft_jsonl),
        "--eval-out-json", str(draft_eval),
        "--seed", "20261223",
    ]
    _run_py(REPO_ROOT / "qad" / "run_draft_align.py", draft_args)
    assert draft_eval.is_file() and draft_jsonl.is_file()
    assert len(draft_jsonl.read_text().strip().splitlines()) == 4
    d_eval_doc = json.loads(draft_eval.read_text())
    assert d_eval_doc["acceptance"]["temperature"] == 1.0
    assert d_eval_doc["acceptance"]["num_steps"] == 7
    assert d_eval_doc["adapter_vram_mib"] < 15.0

    # Verify cryptographic binding of draft checkpoint to Wave-2 student & lock file
    lock_sha = json.loads(LOCK_FILE.read_text())["lock_sha256"]
    student_sha = compute_student_artifact_sha256(w2_dir)
    assert verify_draft_artifact_binding(
        draft_dir,
        student_artifact_sha256=student_sha,
        codec_lock_sha256=lock_sha,
        strict=True,
    )

    # Step 7 --resume idempotence
    res_dr_res = _run_py(REPO_ROOT / "qad" / "run_draft_align.py", [*draft_args, "--resume"])
    assert "skipping" in res_dr_res.stdout.lower()

    # Step 8: Zero-floor evaluator reads Step 6's exported v3 safetensors + adapted equal11_2k_windows.pt
    eval_out_json = tmp_path / "step8_equal11_2k.json"
    _run_py(
        REPO_ROOT / "encoder" / "eval_kld_zerofloor.py",
        [
            "--model-dir", str(model_dir),
            "--v3-dir", str(w2_dir),
            "--windows-pt", str(e11_pt),
            "--suite-name", "equal11_2k",
            "--suite-type", "equal11",
            "--tp-size", "2",
            "--smoke-layers", "2",
            "--out-json", str(eval_out_json),
        ],
    )
    assert eval_out_json.is_file()
    s8_doc = json.loads(eval_out_json.read_text())
    assert s8_doc["equal_expected_complete"] is True
    assert math.isfinite(s8_doc["equal_domain_mean_kld"])


# ---------------------------------------------------------------------------
# 6. Lossless v3 N4xK64 Load/Export (0 Bit Diff), Native MXFP4 Teacher, & Full Submodules
# ---------------------------------------------------------------------------

def _build_full_submodule_ds41_checkpoint(
    ckpt_dir: Path,
    *,
    n_layers: int = 2,
    n_experts: int = 8,
    hidden: int = 128,
    moe_inter: int = 128,
    vocab_size: int = 256,
    seed: int = 303,
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Build a compact DS41 checkpoint including compressor, indexer, and Engram projection tensors."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    weight_map: dict[str, str] = {}
    expected_submodules: dict[str, torch.Tensor] = {}

    q_lora = 64
    head_dim = 64
    o_groups = 2
    o_lora = 64
    idx_heads = 2
    idx_dim = 32
    hc_mult = 2
    eng_in = 3 * 2 * 16  # (max_ngram_size-1=3) * engram_n_heads(2) * engram_head_dim(16) = 96

    top_tensors = {
        "embed.weight": (torch.randn((vocab_size, hidden), generator=gen) * 0.2).to(torch.bfloat16),
        "norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "head.weight": (torch.randn((vocab_size, hidden), generator=gen) * 0.15).to(torch.bfloat16),
    }
    top_shard = "model-00001-of-00003.safetensors"
    save_safetensors_pt(top_tensors, str(ckpt_dir / top_shard))
    for k in top_tensors:
        weight_map[k] = top_shard

    for lid in range(n_layers):
        ltensors: dict[str, torch.Tensor] = {
            f"layers.{lid}.ffn.gate.weight": (torch.randn((n_experts, hidden), generator=gen) * 0.1).to(torch.bfloat16),
            f"layers.{lid}.ffn.gate.bias": torch.zeros((n_experts,), dtype=torch.float32),
            f"layers.{lid}.attn_norm.weight": (1.0 + 0.05 * torch.randn((hidden,), generator=gen)).to(torch.bfloat16),
            f"layers.{lid}.ffn_norm.weight": (1.0 + 0.05 * torch.randn((hidden,), generator=gen)).to(torch.bfloat16),
            f"layers.{lid}.attn.q_norm.weight": torch.ones((q_lora,), dtype=torch.bfloat16),
            f"layers.{lid}.attn.kv_norm.weight": torch.ones((head_dim,), dtype=torch.bfloat16),
            f"layers.{lid}.attn.attn_sink": torch.zeros((4,), dtype=torch.float32),
            f"layers.{lid}.attn.compressor.norm.weight": (1.0 + 0.05 * torch.randn((head_dim,), generator=gen)).to(torch.float32),
            f"layers.{lid}.attn.indexer.k_norm.weight": (1.0 + 0.05 * torch.randn((idx_dim,), generator=gen)).to(torch.float32),
        }
        expected_submodules[f"L{lid}.compressor.norm"] = ltensors[f"layers.{lid}.attn.compressor.norm.weight"].clone()
        expected_submodules[f"L{lid}.indexer.k_norm"] = ltensors[f"layers.{lid}.attn.indexer.k_norm.weight"].clone()

        comp_wkv = (torch.randn((head_dim, hidden), generator=gen) * 0.05).to(torch.float32)
        idx_wproj = (torch.randn((idx_heads, hidden), generator=gen) * 0.05).to(torch.float32)
        idx_wk = (torch.randn((idx_dim, head_dim), generator=gen) * 0.05).to(torch.float32)
        idx_wqb = (torch.randn((idx_heads * idx_dim, q_lora), generator=gen) * 0.05).to(torch.float32)
        ltensors[f"layers.{lid}.attn.compressor.wkv.weight"] = comp_wkv
        ltensors[f"layers.{lid}.attn.indexer.weights_proj.weight"] = idx_wproj
        ltensors[f"layers.{lid}.attn.indexer.wk.weight"] = idx_wk
        ltensors[f"layers.{lid}.attn.indexer.wq_b.weight"] = idx_wqb
        expected_submodules[f"L{lid}.compressor.wkv"] = comp_wkv.clone()
        expected_submodules[f"L{lid}.indexer.weights_proj"] = idx_wproj.clone()
        expected_submodules[f"L{lid}.indexer.wk"] = idx_wk.clone()
        expected_submodules[f"L{lid}.indexer.wq_b"] = idx_wqb.clone()

        if lid == 0:
            eng_wkv = (torch.randn(((hc_mult + 1) * hidden, eng_in), generator=gen) * 0.05).to(torch.float32)
            eng_q = (1.0 + 0.05 * torch.randn((hc_mult, hidden), generator=gen)).to(torch.float32)
            eng_k = (1.0 + 0.05 * torch.randn((hc_mult, hidden), generator=gen)).to(torch.float32)
            ltensors[f"layers.{lid}.engram.wkv.weight"] = eng_wkv
            ltensors[f"layers.{lid}.engram.q_weight"] = eng_q
            ltensors[f"layers.{lid}.engram.k_weight"] = eng_k
            expected_submodules["L0.engram.wkv"] = eng_wkv.clone()
            expected_submodules["L0.engram.q_weight"] = eng_q.clone()
            expected_submodules["L0.engram.k_weight"] = eng_k.clone()

        dense_specs = [
            (f"layers.{lid}.attn.wq_a", (q_lora, hidden)),
            (f"layers.{lid}.attn.wq_b", (4 * head_dim, q_lora)),
            (f"layers.{lid}.attn.wkv", (head_dim, hidden)),
            (f"layers.{lid}.attn.wo_a", (o_groups * o_lora, (4 * head_dim) // o_groups)),
            (f"layers.{lid}.attn.wo_b", (hidden, o_groups * o_lora)),
            (f"layers.{lid}.ffn.shared_experts.w1", (moe_inter, hidden)),
            (f"layers.{lid}.ffn.shared_experts.w3", (moe_inter, hidden)),
            (f"layers.{lid}.ffn.shared_experts.w2", (hidden, moe_inter)),
        ]
        for base_k, shape in dense_specs:
            wf = torch.randn(shape, generator=gen) * 0.05
            q8, s8, _ = quantize_mxfp8_reference(wf, block_shape=(32, 32))
            ltensors[f"{base_k}.weight"] = q8
            ltensors[f"{base_k}.scale"] = s8

        for e in range(n_experts):
            amp = 0.08 * (1.0 + 0.25 * (e % 3))
            for pname, shape in (("w1", (moe_inter, hidden)), ("w3", (moe_inter, hidden)), ("w2", (hidden, moe_inter))):
                wf = torch.randn(shape, generator=gen) * amp
                w4, s4, _ = quantize_mxfp4_reference(wf, block_size=32, pack_dtype=torch.int8)
                ltensors[f"layers.{lid}.ffn.experts.{e}.{pname}.weight"] = w4
                ltensors[f"layers.{lid}.ffn.experts.{e}.{pname}.scale"] = s4

        shard_name = f"model-{lid + 2:05d}-of-{n_layers + 1:05d}.safetensors"
        save_safetensors_pt(ltensors, str(ckpt_dir / shard_name))
        for k in ltensors:
            weight_map[k] = shard_name

    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": n_layers,
            "n_routed_experts": n_experts,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return ckpt_dir, expected_submodules


def _build_mixed_rate_ptq_v3(
    model_dir: Path,
    ptq_dir: Path,
    *,
    device: torch.device,
    tp_size: int = 2,
) -> Path:
    """Encode a 2-layer checkpoint into mixed-rate (`r20`, `r25`, `r35`) `v3` `N4 x K64` safetensors."""
    loader = DS41ShardLoader(model_dir)
    # Explicit mixed rates: r20 (0), r25 (1), r35 (3) across experts and matrices
    rate_pattern = [
        [0, 1, 3],
        [1, 3, 0],
        [3, 0, 1],
        [0, 3, 1],
        [1, 0, 3],
        [3, 1, 0],
        [1, 1, 3],
        [0, 1, 1],
    ]
    alloc_doc = {
        "target_bpw": 2.445,
        "layers": {str(lid): rate_pattern for lid in range(loader.schema.num_layers)},
    }
    stage2_encode_distributed(
        loader,
        alloc_doc,
        ptq_dir,
        lock_path=LOCK_FILE,
        layer_ids=list(range(loader.schema.num_layers)),
        device=device,
        tp_size=tp_size,
        sidecar_rank=16,
        bit_mode="direct",
        arithmetic="half2",
        beam_width=8 if device.type == "cpu" else None,
        resume=False,
    )
    return ptq_dir


def test_lossless_v3_n4k64_load_export_zero_bit_diff_and_mxfp4_teacher(tmp_path: Path) -> None:
    """Verify (a) 0-bit-diff lossless v3 N4xK64 load/export + <1e-5 forward parity, (b) native MXFP4 teacher & submodules."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir, exp_sub = _build_full_submodule_ds41_checkpoint(tmp_path / "model")
    ptq_dir = _build_mixed_rate_ptq_v3(model_dir, tmp_path / "ptq_mixed", device=device, tp_size=2)

    # 1. Verify native MXFP4 teacher loading + full compressor/indexer/engram tensor loading
    cfg_mxfp4 = build_ds41_v2_config_from_checkpoint(
        model_dir, smoke_layers=2, bit_mode="direct", teacher_expert_mxfp4=True
    )
    cfg_fp32 = build_ds41_v2_config_from_checkpoint(
        model_dir, smoke_layers=2, bit_mode="direct", teacher_expert_mxfp4=False
    )
    torch.manual_seed(42)
    t_mxfp4 = DeepSeekV41TrellisV2Student(cfg_mxfp4, is_teacher=True, device=device)
    populate_teacher_from_ds41_checkpoint(t_mxfp4, model_dir)

    torch.manual_seed(42)
    t_fp32 = DeepSeekV41TrellisV2Student(cfg_fp32, is_teacher=True, device=device)
    populate_teacher_from_ds41_checkpoint(t_fp32, model_dir)

    for lid in range(2):
        blk = t_mxfp4.layers[lid]
        assert blk.ffn.uses_mxfp4_teacher_storage is True
        assert blk.ffn.w_gate_ref is None and blk.ffn.w_gate_fp4 is not None
        assert torch.allclose(blk.attn.compressor_wkv.weight.cpu(), exp_sub[f"L{lid}.compressor.wkv"], atol=1e-5)
        assert torch.allclose(blk.attn.compressor_norm.weight.cpu(), exp_sub[f"L{lid}.compressor.norm"], atol=1e-5)
        assert torch.allclose(blk.attn.indexer.wq_b.weight.cpu(), exp_sub[f"L{lid}.indexer.wq_b"], atol=1e-5)
        assert torch.allclose(blk.attn.indexer.weights_proj.weight.cpu(), exp_sub[f"L{lid}.indexer.weights_proj"], atol=1e-5)
        assert torch.allclose(blk.attn.indexer.wk.weight.cpu(), exp_sub[f"L{lid}.indexer.wk"], atol=1e-5)
        assert torch.allclose(blk.attn.indexer.k_norm.weight.cpu(), exp_sub[f"L{lid}.indexer.k_norm"], atol=1e-5)
    assert torch.allclose(t_mxfp4.layers[0].engram.wkv.weight.cpu(), exp_sub["L0.engram.wkv"], atol=1e-5)
    assert torch.allclose(t_mxfp4.layers[0].engram.q_weight.cpu(), exp_sub["L0.engram.q_weight"], atol=1e-5)
    assert torch.allclose(t_mxfp4.layers[0].engram.k_weight.cpu(), exp_sub["L0.engram.k_weight"], atol=1e-5)

    probe_ids = torch.randint(0, cfg_mxfp4.vocab_size, (1, 16), device=device, generator=torch.Generator(device=device).manual_seed(7))
    with torch.no_grad():
        h_mxfp4 = t_mxfp4.forward_features(probe_ids).final_hidden.float()
        h_fp32 = t_fp32.forward_features(probe_ids).final_hidden.float()
    assert float((h_mxfp4 - h_fp32).abs().max().item()) < 1e-5

    # 2. Verify lossless v3 N4 x K64 load via load_student_from_v3_or_qad_dir (0 bit diffs vs PTQ safetensors!)
    torch.manual_seed(42)
    student = DeepSeekV41TrellisV2Student(cfg_mxfp4, is_teacher=False, device=device)
    load_info = load_student_from_v3_or_qad_dir(student, t_mxfp4, ptq_dir, tp_size=2)
    assert load_info["loaded_v3_safetensors"] is True
    assert load_info["tile_layout"] == "n4k64"
    assert load_info["tp_chunks"] == 2

    tp_dir = ptq_dir / "trellismx_v2" / "tp2"
    for lid in range(2):
        ffn = student.layers[lid].ffn
        assert ffn.tile_layout == "n4k64" and ffn.tp_chunks == 2
        assert ffn.s0_down_tp is not None and ffn.rate_table_tp is not None
        for c_idx in range(2):
            with safe_open(str(tp_dir / f"layer-{lid:03d}-rank-{c_idx}.safetensors"), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for m_idx, pname in ((0, "gate"), (1, "up"), (2, "down")):
                    for rc in (0, 1, 3):
                        rname = RATE_BY_CODE[rc].rate_id
                        pref = f"{rname}.{pname}"
                        if f"{pref}.expert_ids" not in keys:
                            continue
                        eids = sf.get_tensor(f"{pref}.expert_ids").tolist()
                        trellis_bank = sf.get_tensor(f"{pref}.trellis")
                        for pos, eid in enumerate(eids):
                            loaded_buf = getattr(ffn, f"npk2_m{m_idx}_e{eid}_c{c_idx}").detach().cpu()
                            assert torch.equal(loaded_buf, trellis_bank[pos]), (
                                f"Bit diff on L{lid} rank={c_idx} {pref} e={eid}"
                            )

    # Forward parity < 1e-5 vs direct student.load_v3_safetensors_dir reference
    torch.manual_seed(42)
    ref_student = DeepSeekV41TrellisV2Student(cfg_mxfp4, is_teacher=False, device=device)
    populate_student_base_from_ds41_checkpoint(ref_student, model_dir)
    ref_student.load_v3_safetensors_dir(tp_dir, tp_size=2)
    with torch.no_grad():
        hs_loaded = student.forward_features(probe_ids).final_hidden.float()
        hs_ref = ref_student.forward_features(probe_ids).final_hidden.float()
    assert float((hs_loaded - hs_ref).abs().max().item()) < 1e-5

    # 3. Verify zero-reencode export_student_checkpoint preserves 0 bit diffs in BOTH buffers AND v3 safetensors
    exp_dir = tmp_path / "exported_v3"
    export_student_checkpoint(
        student,
        exp_dir,
        lock_file=LOCK_FILE,
        tp_size=2,
        stage_name="wave1_continuous_qad",
    )
    exp_tp_dir = exp_dir / "trellismx_v2" / "tp2"
    for lid in range(2):
        for c_idx in range(2):
            with (
                safe_open(str(tp_dir / f"layer-{lid:03d}-rank-{c_idx}.safetensors"), framework="pt", device="cpu") as sf_in,
                safe_open(str(exp_tp_dir / f"layer-{lid:03d}-rank-{c_idx}.safetensors"), framework="pt", device="cpu") as sf_out,
            ):
                assert (sf_out.metadata() or {}).get("zero_reencode_export") == "true"
                for m_idx, pname in ((0, "gate"), (1, "up"), (2, "down")):
                    for rc in (0, 1, 3):
                        rname = RATE_BY_CODE[rc].rate_id
                        tk = f"{rname}.{pname}.trellis"
                        if tk in set(sf_in.keys()):
                            assert torch.equal(sf_in.get_tensor(tk), sf_out.get_tensor(tk))

    # Reload via student_npk2_buffers.pt AND via v3-only (no buffers) -> < 1e-5 forward parity
    torch.manual_seed(42)
    reloaded_buf = DeepSeekV41TrellisV2Student(cfg_mxfp4, is_teacher=False, device=device)
    load_student_from_v3_or_qad_dir(reloaded_buf, None, exp_dir, tp_size=2, base_model_dir=model_dir)
    with torch.no_grad():
        hs_buf = reloaded_buf.forward_features(probe_ids).final_hidden.float()
    assert float((hs_buf - hs_loaded).abs().max().item()) < 1e-5

    # Confirm eval_kld_zerofloor reads exported v3 safetensors cleanly
    eng_t = MatchedDS41StreamingEngine(model_dir, v3_dir=None, layer_ids=[0, 1], device=device, tp_size=2)
    eng_s = MatchedDS41StreamingEngine(model_dir, v3_dir=exp_dir, layer_ids=[0, 1], device=device, tp_size=2)
    t_res = eng_t.forward_window(probe_ids[0])
    s_res = eng_s.forward_window(probe_ids[0])
    assert torch.isfinite(t_res["logits"]).all() and torch.isfinite(s_res["logits"]).all()


# ---------------------------------------------------------------------------
# 7. GPU 3 CUDA Step 5 Discrete QAD: Streaming Grad Hook + Mixed Rates + Lossless Export
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU (e.g. CUDA_VISIBLE_DEVICES=3)")
def test_cuda_step5_discrete_qad_streaming_grad_hook_mixed_rates_and_export(tmp_path: Path) -> None:
    """Prove on CUDA (< 4 GiB VRAM) that Step 5 uses capture_expert_weight_grads + DiscreteWindowedQADEngine
    preserving mixed r20/r25/r35 rates natively and exports valid v3 N4xK64 safetensors readable by eval_kld_zerofloor."""
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    model_dir = _build_synthetic_ds41_checkpoint(tmp_path / "model", n_layers=2, n_experts=8, hidden=128, moe_inter=128, vocab_size=256)
    splits_dir = tmp_path / "splits"
    eval_dir = tmp_path / "eval"
    _build_synthetic_step1_artifacts(splits_dir, eval_dir, vocab_size=256, seq_short=24, seq_long=32)
    ptq_dir = _build_mixed_rate_ptq_v3(model_dir, tmp_path / "ptq_mixed_cuda", device=device, tp_size=2)

    # 1. In-process CUDA verification of capture_expert_weight_grads + DiscreteWindowedQADEngine mixed-rate buckets
    cfg = build_ds41_v2_config_from_checkpoint(model_dir, smoke_layers=2, bit_mode="direct", teacher_expert_mxfp4=True)
    torch.manual_seed(123)
    teacher = DeepSeekV41TrellisV2Student(cfg, is_teacher=True, device=device)
    populate_teacher_from_ds41_checkpoint(teacher, model_dir)

    torch.manual_seed(123)
    student = DeepSeekV41TrellisV2Student(cfg, is_teacher=False, device=device)
    linfo = load_student_from_v3_or_qad_dir(student, teacher, ptq_dir, tp_size=2)
    assert linfo["tile_layout"] == "n4k64" and linfo["tp_chunks"] == 2

    store = PinnedInt8MasterStore(ep_rank=0, ep_world_size=1, local_rank=0)
    layer_order = _register_student_shards_into_master_store(student, store, bit_mode="direct")
    reg_rates = sorted({store.shards[k].rate_id for k in layer_order})
    assert reg_rates == ["r20", "r25", "r35"], f"Mixed rates collapsed: {reg_rates}"
    assert all(store.shards[k].tile_layout == "n4k64" for k in layer_order)

    runner = OnlineTeacherRunner(teacher, mode="resident", compute_device=device)
    try:
        sample = Wave1Sample(
            input_ids=torch.randint(0, cfg.vocab_size, (1, 24), generator=torch.Generator().manual_seed(9)),
            domain="code",
            is_on_policy=True,
            is_long_context=False,
        )
        loss_v, kl_v, sparse_g, sparse_t, exp_cnts = _compute_routed_expert_gradients(
            student, runner, sample, tile_block_n=16, tile_block_v=64
        )
        assert math.isfinite(loss_v) and math.isfinite(kl_v)
        assert len(sparse_g) > 0, "capture_expert_weight_grads did not capture any active-expert gradients"
        assert all(t.device.type == "cpu" for t in sparse_g.values())

        dq_cfg = DiscreteQADConfig(
            rate_id="r25",
            mode="direct",
            lr=1e-2,
            full_sweep_interval=1,
            hysteresis_tau=0.05,
            freeze_s0_during_discrete_gate=False,
        )
        engine = DiscreteWindowedQADEngine(dq_cfg, store, device=device)

        def _gp(lid: int, mname: str):
            sh = store.shards[(lid, mname)]
            gb, ntb = _materialize_bucket_grad(sh, student, sparse_g, sparse_t, exp_cnts, device)
            return gb, ntb, None

        tels = engine.step_streamed_layers(layer_order, _gp, step_id=1, apply_post_flip_s0_refit=True)
        assert len(tels) == len(layer_order)
        assert sorted({t.rate_id for t in tels}) == ["r20", "r25", "r35"]
        assert all(t.viterbi_backend != "cpu_reference" for t in tels)
        _sync_master_store_back_to_student(student, store, sync_s0=True)
    finally:
        runner.close()

    # 2. Subprocess CLI verification of qad/run_discrete_qad.py on GPU 3 + eval_kld_zerofloor compatibility
    disc_out = tmp_path / "disc_cuda_out"
    disc_gate = tmp_path / "disc_cuda_gate.json"
    disc_jsonl = tmp_path / "disc_cuda_metrics.jsonl"
    res = _run_py(
        REPO_ROOT / "qad" / "run_discrete_qad.py",
        [
            "--teacher-dir", str(model_dir),
            "--student-dir", str(ptq_dir),
            "--baseline-dir", str(ptq_dir),
            "--lock-file", str(LOCK_FILE),
            "--splits-dir", str(splits_dir),
            "--eval-dir", str(eval_dir),
            "--out-dir", str(disc_out),
            "--steps", "2",
            "--full-sweep-interval", "2",
            "--hysteresis-tau", "0.05",
            "--lr", "0.01",
            "--post-flip-s0-refit",
            "--gate-out-json", str(disc_gate),
            "--metrics-jsonl", str(disc_jsonl),
            "--teacher-mode", "resident",
            "--smoke-layers", "2",
            "--max-tokens-per-sample", "24",
            "--max-eval-windows", "4",
            "--tile-block-n", "16",
            "--tile-block-v", "64",
            "--seed", "20261223",
        ],
        use_gpu=True,
    )
    assert res.returncode == 0, res.stderr
    done_doc = json.loads((disc_out / "discrete_step2_complete.json").read_text())
    assert done_doc["engine_backend"] == "cuda_DiscreteWindowedQADEngine"
    assert done_doc["tile_layout"] == "n4k64"
    assert done_doc["tp_chunks"] == 2
    assert done_doc["registered_rates"] == ["r20", "r25", "r35"]

    # Exported v3 safetensors preserve mixed r20/r25/r35 banks with zero re-encoding and load in eval_kld_zerofloor
    r0_path = disc_out / "trellismx_v2" / "tp2" / "layer-000-rank-0.safetensors"
    with safe_open(str(r0_path), framework="pt", device="cpu") as sf:
        assert (sf.metadata() or {}).get("zero_reencode_export") == "true"
        keys = set(sf.keys())
        for rname in ("r20", "r25", "r35"):
            assert f"{rname}.gate.trellis" in keys

    eng_t = MatchedDS41StreamingEngine(model_dir, v3_dir=None, layer_ids=[0, 1], device=device, tp_size=2)
    eng_s = MatchedDS41StreamingEngine(model_dir, v3_dir=disc_out, layer_ids=[0, 1], device=device, tp_size=2)
    probe_1d = torch.randint(0, 256, (16,), generator=torch.Generator().manual_seed(11))
    assert torch.isfinite(eng_t.forward_window(probe_1d)["logits"]).all()
    assert torch.isfinite(eng_s.forward_window(probe_1d)["logits"]).all()

    peak_gib = torch.cuda.max_memory_allocated(device) / float(1 << 30)
    assert peak_gib < 4.0, f"Unexpectedly high CUDA VRAM during 2-layer smoke: {peak_gib:.2f} GiB"


def test_cli_two_phase_nvme_cache_wave1_and_discrete_grad_accum(tmp_path: Path) -> None:
    """Verify two-phase --teacher-mode nvme_cache CLI execution on run_wave1_qad and run_discrete_qad (--grad-accum 2)."""
    model_dir = _build_synthetic_ds41_checkpoint(tmp_path / "model", n_layers=2, n_experts=8, hidden=128, moe_inter=128, vocab_size=256)
    splits_dir = tmp_path / "splits"
    eval_dir = tmp_path / "eval"
    _build_synthetic_step1_artifacts(splits_dir, eval_dir, vocab_size=256, seq_short=24, seq_long=32)
    ptq_dir = _build_mixed_rate_ptq_v3(model_dir, tmp_path / "ptq", device=torch.device("cpu"), tp_size=2)
    cache_dir = tmp_path / "shared_teacher_cache"

    w1_dir = tmp_path / "w1_nvme"
    w1_res = _run_py(
        REPO_ROOT / "qad" / "run_wave1_qad.py",
        [
            "--teacher-dir", str(model_dir),
            "--student-dir", str(ptq_dir),
            "--lock-file", str(LOCK_FILE),
            "--splits-dir", str(splits_dir),
            "--eval-dir", str(eval_dir),
            "--out-dir", str(w1_dir),
            "--teacher-mode", "nvme_cache",
            "--teacher-cache-dir", str(cache_dir),
            "--total-steps", "2",
            "--grad-accum", "2",
            "--warmup-steps", "1",
            "--canary-step", "2",
            "--schedule-offset", "0",
            "--min-pval-z-score", "-100.0",
            "--max-onpolicy-raw-divergence", "1.0",
            "--no-step0-completion-sanity",
            "--smoke-layers", "2",
            "--max-tokens-per-sample", "24",
            "--tile-block-n", "16",
            "--tile-block-v", "64",
            "--seed", "20261223",
        ],
    )
    assert (w1_dir / "wave1_complete.json").is_file(), w1_res.stderr
    assert list(cache_dir.rglob("*.pt")), "Expected Phase-1 nvme_cache to materialize cached target files"

    # Second run into a fresh out-dir using the same cache_dir must hit 100% cache (0 teacher load).
    w1_dir2 = tmp_path / "w1_nvme_hit"
    w1_hit = _run_py(
        REPO_ROOT / "qad" / "run_wave1_qad.py",
        [
            "--teacher-dir", str(model_dir),
            "--student-dir", str(ptq_dir),
            "--lock-file", str(LOCK_FILE),
            "--splits-dir", str(splits_dir),
            "--eval-dir", str(eval_dir),
            "--out-dir", str(w1_dir2),
            "--teacher-mode", "nvme_cache",
            "--teacher-cache-dir", str(cache_dir),
            "--total-steps", "2",
            "--grad-accum", "2",
            "--warmup-steps", "1",
            "--canary-step", "2",
            "--schedule-offset", "0",
            "--min-pval-z-score", "-100.0",
            "--max-onpolicy-raw-divergence", "1.0",
            "--no-step0-completion-sanity",
            "--smoke-layers", "2",
            "--max-tokens-per-sample", "24",
            "--tile-block-n", "16",
            "--tile-block-v", "64",
            "--seed", "20261223",
        ],
    )
    assert "100% cache hit" in w1_hit.stdout

    # Step 5 discrete QAD with --teacher-mode nvme_cache, --grad-accum 2, disjoint --schedule-offset 4, and A/B gate
    d_out = tmp_path / "disc_nvme"
    d_gate = tmp_path / "disc_nvme_gate.json"
    d_res = _run_py(
        REPO_ROOT / "qad" / "run_discrete_qad.py",
        [
            "--teacher-dir", str(model_dir),
            "--student-dir", str(w1_dir),
            "--baseline-dir", str(w1_dir),
            "--lock-file", str(LOCK_FILE),
            "--splits-dir", str(splits_dir),
            "--eval-dir", str(eval_dir),
            "--out-dir", str(d_out),
            "--teacher-mode", "nvme_cache",
            "--teacher-cache-dir", str(cache_dir),
            "--steps", "2",
            "--grad-accum", "2",
            "--schedule-offset", "4",
            "--full-sweep-interval", "2",
            "--gate-out-json", str(d_gate),
            "--smoke-layers", "2",
            "--max-tokens-per-sample", "24",
            "--max-eval-windows", "4",
            "--tile-block-n", "16",
            "--tile-block-v", "64",
            "--seed", "20261223",
        ],
    )
    assert (d_out / "discrete_step2_complete.json").is_file(), d_res.stderr
    assert d_gate.is_file()


def test_pipeline_dry_run_wave1_and_wave2_stabilization_env_vars() -> None:
    """Verify optional WAVE1_*/WAVE2_* stabilization env overrides wire cleanly into Steps 4 and 6 --dry-run."""
    env = _cpu_env()
    env.update(
        {
            "WAVE1_FREEZE_SIDECAR": "1",
            "WAVE1_FREEZE_MHC": "1",
            "WAVE1_FREEZE_SINK": "1",
            "WAVE1_FREEZE_KV_SOURCE_NORMS": "1",
            "WAVE1_FREEZE_FINAL_NORM": "1",
            "WAVE1_FREEZE_S0_DENSE": "1",
            "WAVE1_FREEZE_NORMS": "1",
            "WAVE1_NORM_FP32_FORWARD": "1",
            "WAVE1_NORM_FREEZE_SMALL_THRESH": "0.05",
            "WAVE1_ADAM_BETA2": "0.99",
            "WAVE1_MAX_GRAD_NORM": "0.5",
            "WAVE1_SKIP_GRAD_SPIKE_NORM": "5.0",
            "WAVE1_MAX_PVAL_WINDOWS": "64",
            "WAVE1_CANARY_STEP": "20",
            # Explicitly override one Wave-2 flag to 0 while inheriting the rest from WAVE1_*
            "WAVE2_FREEZE_SIDECAR": "0",
        }
    )
    res = subprocess.run(
        ["bash", str(PIPELINE_SH), "--dry-run"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"--dry-run with stabilization env vars failed:\n{res.stdout}\n{res.stderr}"

    cmd_lines = [ln[len("[DRY-RUN CMD] ") :] for ln in res.stdout.splitlines() if ln.startswith("[DRY-RUN CMD] ")]
    w1_line = next(ln for ln in cmd_lines if "qad/run_wave1_qad.py" in ln)
    w2_line = next(ln for ln in cmd_lines if "qad/run_wave2_opd.py" in ln)

    for flag in (
        "--freeze-sidecar",
        "--freeze-mhc",
        "--freeze-sink",
        "--freeze-kv-source-norms",
        "--freeze-final-norm",
        "--freeze-s0-dense",
        "--freeze-norms",
        "--norm-fp32-forward",
        "--norm-freeze-small-thresh 0.05",
        "--adam-beta2 0.99",
        "--max-grad-norm 0.5",
        "--skip-grad-spike-norm 5.0",
        "--max-pval-windows 64",
        "--canary-step 20",
    ):
        assert flag in w1_line, f"Missing {flag!r} in Step 4 dry-run command: {w1_line}"

    # Wave-2 inherits WAVE1_* stabilization flags EXCEPT WAVE2_FREEZE_SIDECAR=0
    assert "--freeze-sidecar" not in w2_line
    for flag in (
        "--freeze-mhc",
        "--freeze-sink",
        "--freeze-kv-source-norms",
        "--freeze-final-norm",
        "--freeze-s0-dense",
        "--freeze-norms",
        "--norm-fp32-forward",
        "--norm-freeze-small-thresh 0.05",
        "--adam-beta2 0.99",
        "--max-grad-norm 0.5",
    ):
        assert flag in w2_line, f"Missing inherited {flag!r} in Step 6 dry-run command: {w2_line}"

    # Verify every emitted flag exists in --help for both drivers
    for script_rel, line in (("qad/run_wave1_qad.py", w1_line), ("qad/run_wave2_opd.py", w2_line)):
        sp = REPO_ROOT / script_rel
        valid = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", _get_script_help_stdout(sp)))
        tokens = shlex.split(line)
        py_idx = next(i for i, tok in enumerate(tokens) if tok.endswith(".py"))
        for tok in tokens[py_idx + 1 :]:
            if tok.startswith("--"):
                flag_name = tok.split("=", 1)[0]
                assert flag_name in valid, f"Emitted flag {flag_name!r} missing from {script_rel} --help"
