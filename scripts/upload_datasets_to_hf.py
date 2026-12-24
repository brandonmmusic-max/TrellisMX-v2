#!/usr/bin/env python3
"""Stage and upload the TrellisMX v2 OPD & QAD datasets to Hugging Face.

Uploads the disjoint training/calibration/validation/draft packs
(`disjoint_splits_v2/packs/`), the sealed evaluation suites (`sealed_eval_v2/`),
sanitized manifests (`splits_manifest.json`, `eval_seal.json`), and the dataset
card (`hf_dataset_card/*`, plus optional chart assets) to a public Hugging Face
dataset repository (`private=False` by default).

Safety invariants:
- Dry-run is enabled by default; pass `--execute` explicitly to upload.
- Public repository visibility (`private=False`) is the default.
- Sets `HF_XET_HIGH_PERFORMANCE=1` for Hugging Face Xet transfers.
- Relies strictly on the ambient Hugging Face CLI login; never copies, reads,
  or writes credential files.
- Validates file existence, byte sizes, optional safetensors tensor shapes,
  and SHA-256 digests before any transfer.
- Sanitizes manifests to repo-relative paths and fails closed if any local
  filesystem path, IPv4 address, or retained ShareAlike record is detected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Enable Hugging Face Xet high-performance transfer path before importing Hub SDK.
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

DEFAULT_REPO_ID = "brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset"
DEFAULT_COMMIT_MESSAGE = (
    "Stage TrellisMX v2 OPD & QAD disjoint splits and sealed evaluation suites"
)

# Verified SHA-256 digests for primary packs and combined sealed evaluation suites.
LOCKED_SHA256: dict[str, str] = {
    "disjoint_splits_v2/packs/P_QAD_2048.safetensors": (
        "27639ecdec6c0cb65376cdb984a287a1f33d0072ee2f9f49249716c59d8f81a7"
    ),
    "disjoint_splits_v2/packs/P_QAD_4096.safetensors": (
        "eab1ba7b79094f846b2f5a32509fc122918d6b8c36918b93e16a99cde10b0d16"
    ),
    "disjoint_splits_v2/packs/P_QAD_8192.safetensors": (
        "e2dc878a4b7cbd452080b5fad41707b193e7fb0ad6b9390f5c9dd4b52319b1f3"
    ),
    "disjoint_splits_v2/packs/P_QAD_16384.safetensors": (
        "b4c2ef427639b3ad4f84bf4f8904777eab54b645469b2e1e2881f62e754c1ff6"
    ),
    "sealed_eval_v2/equal11/equal11_2k_all.safetensors": (
        "85afdce8188988b6fd46df7b163ac8a0f9e3a35b6603eae85c5c8ecb586752af"
    ),
    "sealed_eval_v2/equal11/equal11_8k_all.safetensors": (
        "4937929bec10ae8541bcbfd62d39e53b0af6652bde5d131d9b7f5b591f2860e2"
    ),
    "sealed_eval_v2/ood15/ood15_all.safetensors": (
        "f8a2f0ec174b3910dfb739aaace1910b5f0ebca1704e076659d85761f32c74b6"
    ),
    "sealed_eval_v2/longctx_32k/longctx_32k_needles.safetensors": (
        "49c53462f78624fa8bdd4af95b265c580a982d5cacf616b4b517b097be05decf"
    ),
}

# Expected (num_windows, seq_len) shapes for primary int32 input_ids packs.
EXPECTED_TENSOR_SHAPES: dict[str, tuple[int, int]] = {
    "disjoint_splits_v2/packs/P_QAD_2048.safetensors": (22800, 2048),
    "disjoint_splits_v2/packs/P_QAD_4096.safetensors": (11400, 4096),
    "disjoint_splits_v2/packs/P_QAD_8192.safetensors": (1900, 8192),
    "disjoint_splits_v2/packs/P_QAD_16384.safetensors": (950, 16384),
    "disjoint_splits_v2/packs/P_CAL.safetensors": (512, 2048),
    "disjoint_splits_v2/packs/P_VAL.safetensors": (256, 2048),
    "disjoint_splits_v2/packs/P_DRAFT.safetensors": (1024, 4096),
    "sealed_eval_v2/equal11/equal11_2k_all.safetensors": (88, 2048),
    "sealed_eval_v2/equal11/equal11_8k_all.safetensors": (44, 8192),
    "sealed_eval_v2/ood15/ood15_all.safetensors": (30, 2048),
    "sealed_eval_v2/longctx_32k/longctx_32k_needles.safetensors": (10, 32768),
}

REQUIRED_CARD_FILES: tuple[str, ...] = (
    "README.md",
    "CREDITS.md",
    "LICENSE",
    "NOTICE",
)

OPTIONAL_ASSET_FILES: tuple[str, ...] = (
    "qad_opd_dataset_composition.png",
)

REQUIRED_DISJOINT_PACK_FILES: tuple[str, ...] = (
    "P_QAD_2048.safetensors",
    "P_QAD_4096.safetensors",
    "P_QAD_8192.safetensors",
    "P_QAD_16384.safetensors",
    "P_CAL.safetensors",
    "P_VAL.safetensors",
    "P_DRAFT.safetensors",
)

OPTIONAL_DISJOINT_AUX_FILES: tuple[str, ...] = (
    "P_VAL_13grams.npy",
    "boilerplate_13grams.npy",
)

FORBIDDEN_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_home_path", re.compile(r"/home/[A-Za-z0-9_.-]+")),
    ("unix_root_path", re.compile(r"/root/[A-Za-z0-9_.-]+")),
    ("unix_media_path", re.compile(r"/media/[A-Za-z0-9_.-]+")),
    ("unix_mnt_path", re.compile(r"/mnt/[A-Za-z0-9_.-]+")),
    ("unix_workspace_path", re.compile(r"/workspace/[A-Za-z0-9_.-]+")),
    ("ipv4_address", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
)


@dataclass(frozen=True)
class StagedEntry:
    """One verified file scheduled for staging and optional Hub upload."""

    repo_path: str
    source_path: Path
    size_bytes: int
    sha256: str
    expected_sha256: str | None


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def normalize_manifest_path(value: str) -> str:
    """Rewrite absolute or source-rooted manifest paths into repo-relative paths."""
    normalized = value.replace("\\", "/")
    anchors = (
        "disjoint_splits_v2/",
        "sealed_eval_v2/",
        "datasets/dsv41_opd_t1_rollouts",
        "models/DeepSeek-V4.1-Flash-1214",
    )
    for anchor in anchors:
        idx = normalized.find(anchor)
        if idx != -1:
            return normalized[idx:]
    if normalized.startswith("datasets/disjoint_splits_v2/"):
        return normalized[len("datasets/") :]
    if normalized.startswith("datasets/sealed_eval_v2/"):
        return normalized[len("datasets/") :]
    return normalized


def sanitize_manifest_obj(obj: Any) -> Any:
    """Recursively normalize path fields inside a JSON manifest structure."""
    if isinstance(obj, dict):
        sanitized: dict[str, Any] = {}
        for key, val in obj.items():
            if isinstance(val, str) and (
                key.endswith("path")
                or key.endswith("_dir")
                or key in ("tokenizer_source", "rollouts_dir")
                or val.startswith("/")
            ):
                sanitized[key] = normalize_manifest_path(val)
            else:
                sanitized[key] = sanitize_manifest_obj(val)
        return sanitized
    if isinstance(obj, list):
        return [sanitize_manifest_obj(item) for item in obj]
    return obj


def assert_no_leaks(text: str, label: str) -> None:
    """Fail closed if serialized text contains private paths or IPv4 literals."""
    for name, pattern in FORBIDDEN_LEAK_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            raise ValueError(
                f"Sanitization check failed ({name}) in {label}: {match.group(0)!r}"
            )


def extract_manifest_sha256s(
    splits_manifest: dict[str, Any],
    eval_seal: dict[str, Any],
) -> dict[str, str]:
    """Build complete repo-path -> expected SHA-256 map from manifests and locks."""
    expected: dict[str, str] = dict(LOCKED_SHA256)

    qad_packs = (
        splits_manifest.get("splits", {})
        .get("P_QAD", {})
        .get("pack_files", {})
    )
    for filename, meta in qad_packs.items():
        digest = meta.get("sha256")
        if digest:
            repo_path = f"disjoint_splits_v2/packs/{filename}"
            if repo_path in expected and expected[repo_path] != digest:
                raise ValueError(
                    f"Manifest SHA-256 mismatch vs locked hash for {repo_path}: "
                    f"manifest={digest} locked={expected[repo_path]}"
                )
            expected[repo_path] = str(digest)

    equal11_suites = eval_seal.get("equal11", {}).get("suites", {})
    for suite_meta in equal11_suites.values():
        comb_path = normalize_manifest_path(str(suite_meta.get("combined_path", "")))
        comb_sha = suite_meta.get("combined_sha256")
        if comb_path and comb_sha:
            expected[comb_path] = str(comb_sha)
        for dom_meta in suite_meta.get("domains", {}).values():
            dom_path = normalize_manifest_path(str(dom_meta.get("path", "")))
            dom_sha = dom_meta.get("sha256")
            if dom_path and dom_sha:
                expected[dom_path] = str(dom_sha)

    ood15 = eval_seal.get("ood15", {})
    ood_comb = normalize_manifest_path(str(ood15.get("combined_path", "")))
    if ood_comb and ood15.get("combined_sha256"):
        expected[ood_comb] = str(ood15["combined_sha256"])
    for dom_meta in ood15.get("domains", {}).values():
        dom_path = normalize_manifest_path(str(dom_meta.get("path", "")))
        dom_sha = dom_meta.get("sha256")
        if dom_path and dom_sha:
            expected[dom_path] = str(dom_sha)

    lc32 = eval_seal.get("longctx_32k", {})
    lc_path = normalize_manifest_path(str(lc32.get("path", "")))
    if lc_path and lc32.get("sha256"):
        expected[lc_path] = str(lc32["sha256"])

    return expected


def verify_license_audit(splits_manifest: dict[str, Any]) -> None:
    """Enforce zero ShareAlike rows/tokens retained in splits_manifest.json."""
    audit = splits_manifest.get("license_audit")
    if not isinstance(audit, dict):
        raise ValueError("splits_manifest.json missing required 'license_audit' section")
    retained_rows = int(audit.get("share_alike_rows_retained", -1))
    retained_tokens = int(audit.get("share_alike_tokens_retained", -1))
    if retained_rows != 0 or retained_tokens != 0:
        raise ValueError(
            f"Zero-ShareAlike invariant violated: "
            f"rows_retained={retained_rows}, tokens_retained={retained_tokens}"
        )


def validate_safetensors_header(repo_path: str, file_path: Path) -> None:
    """Validate safetensors input_ids tensor shape and int32 dtype when expected."""
    expected_shape = EXPECTED_TENSOR_SHAPES.get(repo_path)
    if expected_shape is None:
        return
    min_payload_bytes = expected_shape[0] * expected_shape[1] * 4
    size_bytes = file_path.stat().st_size
    if size_bytes < min_payload_bytes:
        raise ValueError(
            f"Truncated safetensors pack {repo_path}: "
            f"{size_bytes} B < expected minimum {min_payload_bytes} B"
        )
    with file_path.open("rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors header length in {repo_path}")
        header_len = int.from_bytes(header_len_bytes, byteorder="little", signed=False)
        header_raw = fh.read(header_len)
        header = json.loads(header_raw.decode("utf-8"))
    tensor_info = header.get("input_ids")
    if not isinstance(tensor_info, dict):
        raise ValueError(f"Missing 'input_ids' tensor key in {repo_path}")
    actual_shape = tuple(int(dim) for dim in tensor_info.get("shape", ()))
    actual_dtype = str(tensor_info.get("dtype", ""))
    if actual_shape != expected_shape:
        raise ValueError(
            f"Shape mismatch in {repo_path}: got {actual_shape}, expected {expected_shape}"
        )
    if actual_dtype != "I32":
        raise ValueError(
            f"Dtype mismatch in {repo_path}: got {actual_dtype}, expected I32"
        )


def resolve_manifest_file(
    filename: str,
    source_dir: Path,
    manifests_dir: Path | None,
    repo_root: Path,
) -> Path:
    """Locate a manifest JSON file from explicit directory, source tree, or results."""
    candidates: list[Path] = []
    if manifests_dir is not None:
        candidates.append(manifests_dir / filename)
    candidates.extend(
        [
            source_dir / filename,
            source_dir / "disjoint_splits_v2" / filename,
            source_dir / "sealed_eval_v2" / filename,
            repo_root / "results" / filename,
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not locate {filename}; searched: {searched}")


def collect_staged_entries(
    source_dir: Path,
    card_dir: Path,
    assets_dir: Path | None,
    expected_sha256s: dict[str, str],
) -> list[StagedEntry]:
    """Discover and cryptographically verify all files queued for staging."""
    entries: list[StagedEntry] = []

    def add_verified(repo_path: str, file_path: Path) -> None:
        if not file_path.is_file():
            raise FileNotFoundError(f"Required file missing for {repo_path}: {file_path}")
        size_bytes = file_path.stat().st_size
        if size_bytes <= 0:
            raise ValueError(f"Zero-byte file rejected for {repo_path}: {file_path}")
        if repo_path.endswith(".safetensors"):
            validate_safetensors_header(repo_path, file_path)
        computed = sha256_file(file_path)
        expected = expected_sha256s.get(repo_path)
        if expected is not None and computed != expected:
            raise ValueError(
                f"SHA-256 mismatch for {repo_path}: computed={computed} expected={expected}"
            )
        entries.append(
            StagedEntry(
                repo_path=repo_path,
                source_path=file_path,
                size_bytes=size_bytes,
                sha256=computed,
                expected_sha256=expected,
            )
        )

    # 1. Dataset card files (README.md, CREDITS.md, LICENSE, NOTICE).
    for card_name in REQUIRED_CARD_FILES:
        card_path = card_dir / card_name
        if not card_path.is_file():
            raise FileNotFoundError(f"Required dataset card file missing: {card_path}")
        assert_no_leaks(card_path.read_text(encoding="utf-8"), label=card_name)
        add_verified(card_name, card_path)

    # 2. Optional visual assets referenced by the dataset card.
    if assets_dir is not None and assets_dir.is_dir():
        for asset_name in OPTIONAL_ASSET_FILES:
            asset_path = assets_dir / asset_name
            if asset_path.is_file():
                add_verified(f"assets/{asset_name}", asset_path)

    # 3. Disjoint training/calibration/validation/draft packs.
    packs_dir = source_dir / "disjoint_splits_v2" / "packs"
    if not packs_dir.is_dir():
        raise FileNotFoundError(f"Missing packs directory: {packs_dir}")
    for pack_name in REQUIRED_DISJOINT_PACK_FILES:
        add_verified(f"disjoint_splits_v2/packs/{pack_name}", packs_dir / pack_name)
    for aux_name in OPTIONAL_DISJOINT_AUX_FILES:
        aux_path = packs_dir / aux_name
        if aux_path.is_file():
            add_verified(f"disjoint_splits_v2/packs/{aux_name}", aux_path)

    # 4. Sealed evaluation suites (`sealed_eval_v2/`).
    sealed_dir = source_dir / "sealed_eval_v2"
    if not sealed_dir.is_dir():
        raise FileNotFoundError(f"Missing sealed evaluation directory: {sealed_dir}")
    sealed_files = sorted(
        p for p in sealed_dir.rglob("*") if p.is_file() and p.suffix in {".safetensors", ".npy"}
    )
    if not sealed_files:
        raise FileNotFoundError(f"No .safetensors or .npy files found under {sealed_dir}")
    for sf in sealed_files:
        rel = sf.relative_to(source_dir).as_posix()
        add_verified(rel, sf)

    # Confirm every expected SHA-256 entry from manifests was verified.
    staged_paths = {e.repo_path for e in entries}
    missing_expected = sorted(set(expected_sha256s.keys()) - staged_paths)
    if missing_expected:
        raise FileNotFoundError(
            "Expected manifest files missing from source tree: "
            + ", ".join(missing_expected)
        )

    return entries


def populate_staging_tree(
    staging_root: Path,
    entries: list[StagedEntry],
    sanitized_splits_json: str,
    sanitized_eval_json: str,
) -> list[StagedEntry]:
    """Materialize a clean staging tree via symlinks for data and sanitized manifests."""
    staging_root.mkdir(parents=True, exist_ok=True)
    all_entries = list(entries)

    for entry in entries:
        dest = staging_root / entry.repo_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        os.symlink(entry.source_path.resolve(), dest)

    manifest_payloads = (
        ("manifests/splits_manifest.json", sanitized_splits_json),
        ("manifests/eval_seal.json", sanitized_eval_json),
    )
    for repo_path, text in manifest_payloads:
        dest = staging_root / repo_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        all_entries.append(
            StagedEntry(
                repo_path=repo_path,
                source_path=dest,
                size_bytes=dest.stat().st_size,
                sha256=sha256_file(dest),
                expected_sha256=None,
            )
        )

    return all_entries


def print_inventory_summary(
    repo_id: str,
    private: bool,
    dry_run: bool,
    entries: list[StagedEntry],
) -> None:
    """Print deterministic file-size and SHA-256 verification summary."""
    total_bytes = sum(e.size_bytes for e in entries)
    verified_hashes = sum(1 for e in entries if e.expected_sha256 is not None)
    mode = "DRY-RUN (no network upload)" if dry_run else "EXECUTE (live Hugging Face upload)"
    print(f"Mode:                     {mode}")
    print(f"Target dataset repo:      {repo_id}")
    print(f"Repository visibility:    {'private' if private else 'public (private=False)'}")
    print(f"HF_XET_HIGH_PERFORMANCE:  {os.environ.get('HF_XET_HIGH_PERFORMANCE', 'unset')}")
    print(f"Staged files:             {len(entries)}")
    print(f"SHA-256 locked checks:    {verified_hashes} passed")
    print(f"Total payload size:       {total_bytes:,} B ({total_bytes / (1024 ** 2):.2f} MiB)")
    print("-" * 104)
    print(f"{'Repo Path':<58} {'Bytes':>14}  {'SHA-256 (first 16)':<18} {'Check'}")
    print("-" * 104)
    for entry in sorted(entries, key=lambda item: item.repo_path):
        status = "VERIFIED" if entry.expected_sha256 is not None else "HASHED"
        print(
            f"{entry.repo_path:<58} {entry.size_bytes:>14,}  {entry.sha256[:16]:<18} {status}"
        )
    print("-" * 104)


def execute_upload(
    staging_root: Path,
    repo_id: str,
    private: bool,
    commit_message: str,
) -> None:
    """Create the dataset repository if needed and upload the staged folder."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(staging_root),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message,
    )
    print(f"Upload complete: https://huggingface.co/datasets/{repo_id}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments with safe dry-run and public-repo defaults."""
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Validate, sanitize, and upload TrellisMX v2 OPD & QAD datasets "
            "to a public Hugging Face dataset repository. Defaults to --dry-run."
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=repo_root / "datasets",
        help=(
            "Directory containing disjoint_splits_v2/packs/ and sealed_eval_v2/ "
            "(default: <repo>/datasets)."
        ),
    )
    parser.add_argument(
        "--card-dir",
        type=Path,
        default=repo_root / "hf_dataset_card",
        help="Directory containing dataset card README.md, CREDITS.md, LICENSE, NOTICE.",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=repo_root / "assets",
        help="Optional directory containing dataset card PNG figures.",
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=None,
        help="Optional directory holding splits_manifest.json and eval_seal.json.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help=f"Target Hugging Face dataset repo ID (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        default=False,
        help="Create a private repository (default: False / public).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Validate files, SHA-256s, and sanitized manifests without uploading (default).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Perform the actual Hugging Face dataset upload after all checks pass.",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Optional persistent staging directory; defaults to an ephemeral temp dir.",
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default=DEFAULT_COMMIT_MESSAGE,
        help="Commit message for the Hugging Face Hub upload.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dry_run = not args.execute
    repo_root = Path(__file__).resolve().parent.parent

    splits_path = resolve_manifest_file(
        "splits_manifest.json", args.source_dir, args.manifests_dir, repo_root
    )
    eval_seal_path = resolve_manifest_file(
        "eval_seal.json", args.source_dir, args.manifests_dir, repo_root
    )

    raw_splits = json.loads(splits_path.read_text(encoding="utf-8"))
    raw_eval = json.loads(eval_seal_path.read_text(encoding="utf-8"))

    verify_license_audit(raw_splits)

    sanitized_splits = sanitize_manifest_obj(raw_splits)
    sanitized_eval = sanitize_manifest_obj(raw_eval)
    sanitized_splits_json = json.dumps(sanitized_splits, indent=2) + "\n"
    sanitized_eval_json = json.dumps(sanitized_eval, indent=2) + "\n"

    assert_no_leaks(sanitized_splits_json, label="splits_manifest.json")
    assert_no_leaks(sanitized_eval_json, label="eval_seal.json")

    expected_sha256s = extract_manifest_sha256s(sanitized_splits, sanitized_eval)
    entries = collect_staged_entries(
        source_dir=args.source_dir,
        card_dir=args.card_dir,
        assets_dir=args.assets_dir,
        expected_sha256s=expected_sha256s,
    )

    if args.staging_dir is not None:
        all_entries = populate_staging_tree(
            staging_root=args.staging_dir,
            entries=entries,
            sanitized_splits_json=sanitized_splits_json,
            sanitized_eval_json=sanitized_eval_json,
        )
        print_inventory_summary(args.repo_id, args.private, dry_run, all_entries)
        if not dry_run:
            execute_upload(args.staging_dir, args.repo_id, args.private, args.commit_message)
        return 0

    with tempfile.TemporaryDirectory(prefix="trellismx_v2_hf_stage_") as tmp_dir:
        staging_root = Path(tmp_dir)
        all_entries = populate_staging_tree(
            staging_root=staging_root,
            entries=entries,
            sanitized_splits_json=sanitized_splits_json,
            sanitized_eval_json=sanitized_eval_json,
        )
        print_inventory_summary(args.repo_id, args.private, dry_run, all_entries)
        if not dry_run:
            execute_upload(staging_root, args.repo_id, args.private, args.commit_message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
