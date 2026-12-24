# SPDX-License-Identifier: Apache-2.0

"""Fail-closed static PTX / CUDA / CuTe-DSL verifier for SM120 PDL barriers.

Scans PTX assembly, CUDA C/C++ source, and CuTe-DSL Python kernel definitions
for Programmatic Dependent Launch (PDL) primitives and fails closed on five
safety invariants required on SM120 (``sm_120a``):

- ``PDL-001`` (``MISSING_ASYNC_PROXY_BARRIER_BEFORE_LAUNCH_DEPENDENTS``):
  A TMA bulk store (``cp.async.bulk.global...`` / ``cp.async.bulk.tensor...global`` /
  ``tma_store``) issued prior to ``griddepcontrol.launch_dependents`` lacks a
  subsequent ``cp.async.bulk.wait_group 0`` (zero in-flight groups) or an
  async-proxy fence (``fence.proxy.async``). Note that
  ``cp.async.bulk.wait_group 0`` covers ONLY bulk stores committed by the
  executing thread; see ``PDL-005`` for CTA-wide visibility and transitive
  consumer-warp wait invariants.
- ``PDL-002`` (``PRODUCER_DATA_TMA_BEFORE_WAIT``):
  A TMA bulk load (``cp.async.bulk.shared::cta.global...`` / ``tma_load``)
  issues prior to ``griddepcontrol.wait`` without an explicit static-weight
  annotation, or targets a producer/activation buffer.
- ``PDL-003`` (``CONDITIONAL_SETMAXNREG_AFTER_WORK_STEALING``):
  ``setmaxnreg.inc`` or ``setmaxnreg.dec`` is predicated or appears
  conditionally after a work-stealing branch/atomic instead of unconditionally
  in the CTA prologue.
- ``PDL-004`` (``CUTLASS_GDC_MACRO_ON_SM120A``):
  Kernel or host wrapper relies on ``CUTLASS_ENABLE_GDC_FOR_SM100`` /
  ``cutlass::arch::{launch_dependent_grids,wait_on_dependent_grids}`` on
  ``sm_120a`` instead of explicit inline PTX with ``"memory"`` clobber, or
  emits inline PTX ``griddepcontrol.*`` without a ``"memory"`` clobber.
- ``PDL-005`` (``TRANSITIVE_PDL_AND_WARP_WAIT_INVARIANT``):
  ``griddepcontrol.wait`` in EVERY dependent consumer warp (including TMA
  producer warps, and every middle kernel ``B`` in transitive ``A -> B -> C``
  chains) is the true PDL safety invariant. Fails closed if:
  (1) ``griddepcontrol.wait`` is predicated or warp/thread-restricted (e.g.
      only warp 0 or thread 0 waits while TMA producer warps proceed unguarded),
  (2) thread-local ``cp.async.bulk.wait_group 0`` executes inside an elected
      single-thread / single-warp TMA guard without a subsequent CTA barrier
      (``bar.sync`` / ``__syncthreads`` / ``sync_threads``) before CTA-wide
      ``griddepcontrol.launch_dependents``, or
  (3) in an ``A -> B -> C`` chain audited via ``audit_pdl_chain(...)``, a
      dependent kernel following a ``launch_dependents`` producer omits
      ``griddepcontrol.wait``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence


RULE_MISSING_ASYNC_BARRIER = "PDL-001"
RULE_PRODUCER_TMA_BEFORE_WAIT = "PDL-002"
RULE_CONDITIONAL_SETMAXNREG = "PDL-003"
RULE_CUTLASS_GDC_MACRO = "PDL-004"
RULE_TRANSITIVE_PDL = "PDL-005"

# Explicit opt-in marker required to allow immutable static weight TMA preloads
# ahead of griddepcontrol.wait (still rejected if operand names look like producer data).
STATIC_WEIGHT_ALLOW_MARKER = "pdl-audit: allow-static-weight-tma"

_LAUNCH_DEP_RE = re.compile(
    r"\b(?:griddepcontrol\.launch_dependents|griddepcontrol_launch_dependents)\b"
)
_WAIT_DEP_RE = re.compile(
    r"\b(?:griddepcontrol\.wait|griddepcontrol_wait)\b"
)

# TMA bulk stores: shared -> global (PTX, CUDA C wrappers, CuTe-DSL)
_TMA_STORE_RE = re.compile(
    r"(?:"
    r"\bcp\.(?:reduce\.)?async\.bulk(?:\.tensor\.[1-5]d)?\.global\.shared::cta\b"
    r"|\bcp_async_bulk_store\b"
    r"|\btma_store(?:_add|_min|_max)?\s*\("
    r"|\bcute\.copy\([^)]*CopyBulkTensorTileS2G"
    r")"
)

# TMA bulk loads: global -> shared (PTX, CUDA C wrappers, CuTe-DSL)
_TMA_LOAD_RE = re.compile(
    r"(?:"
    r"\bcp\.async\.bulk(?:\.tensor\.[1-5]d)?\.shared::(?:cta|cluster)\.global\b"
    r"|\bcp_async_bulk_load\b"
    r"|\btma_load(?:_multicast)?\s*\("
    r"|\bcute\.copy\([^)]*CopyBulkTensorTileG2S"
    r")"
)

# Async-proxy completion & fence primitives
_WAIT_GROUP_RE = re.compile(
    r"\bcp\.async\.bulk\.wait_group(?:\.read)?\s+(\d+)\b"
    r"|\b(?:cp_async_bulk_wait_group|tma_store_wait|bulk_wait_group)\s*\(\s*(\d+)\s*\)"
)
_FENCE_PROXY_ASYNC_RE = re.compile(
    r"\bfence\.proxy\.async(?:\.shared::cta|\.global)?\b"
    r"|\bfence_proxy_async(?:_shared_cta)?\s*\("
)
_CTA_BARRIER_RE = re.compile(
    r"\b(?:bar\.sync\b|__syncthreads\s*\(|cute\.arch\.sync_threads\s*\(|sync_threads\s*\()"
)

# Thread / warp restriction guards (for PDL-005 warp-wait and elected-thread wait_group checks)
_WARP_OR_THREAD_GUARD_RE = re.compile(
    r"\bif\s*\(?\s*[^):]*\b(?:tid|threadIdx\.x|warp_id|warpId|warp_idx|lane|lane_id|"
    r"elect_one|is_tma_warp|is_producer_warp|is_math_warp|is_consumer_warp|wg_id)\b"
)

# Register reallocation instructions
_SETMAXNREG_RE = re.compile(
    r"\bsetmaxnreg\.(?:inc|dec)(?:\.sync\.aligned\.u32)?\b"
    r"|\bwarpgroup_reg_(?:alloc|dealloc)\s*\("
    r"|\bsetmaxnreg_(?:inc|dec)\s*\("
)
_PTX_PREDICATE_PREFIX_RE = re.compile(r"^\s*@!?\s*%?[a-zA-Z_]\w*\s+")

# Work-stealing indicators (dynamic tile claiming / atomic counters / persistent scheduler)
_WORK_STEAL_RE = re.compile(
    r"\b(?:atom(?:\.global)?\.(?:acq_rel|relaxed|release|acquire)?(?:\.gpu|\.cta|\.sys)?\.add"
    r"|atomicAdd"
    r"|atom_add"
    r"|claim_task"
    r"|_claim_guarded_cursor"
    r"|work_steal"
    r"|tile_cursor"
    r"|next_tile"
    r"|fetch_next_work"
    r")\b"
)
_BRANCH_RE = re.compile(
    r"(?:^\s*@!?\s*%?[a-zA-Z_]\w*\s+bra\b"
    r"|^\s*bra(?:\.uni)?\b"
    r"|^\s*if\s*\("
    r"|^\s*if\s+[^:]+:"
    r"|^\s*while\s*[\(:]"
    r"|^\s*else\b"
    r")"
)
_PRODUCER_BUFFER_HINT_RE = re.compile(
    r"\b(?:act|acts|activation|input|inp|hidden|resid|residual|route|routes|"
    r"scratch|topk|prod|producer|prev_out|stage_out|x_desc|tma_x|tma_a|desc_x|desc_a)\b",
    re.IGNORECASE,
)

# Forbidden CUTLASS SM100 GDC macro reliance on sm_120a
_CUTLASS_GDC_RE = re.compile(
    r"\b(?:CUTLASS_ENABLE_GDC_FOR_SM100"
    r"|CUTLASS_GDC_ENABLED"
    r"|launch_dependent_grids\s*\("
    r"|wait_on_dependent_grids\s*\()"
)

# Inline asm in CUDA C/C++ with griddepcontrol
_CUDA_ASM_GDC_RE = re.compile(
    r"\b(?:__asm__|asm)\s*(?:volatile)?\s*\([^)]*griddepcontrol\.(?:wait|launch_dependents)[^)]*\)\s*;"
)

# Kernel / function boundary detectors
_PTX_FUNC_RE = re.compile(r"^\s*(?:\.visible\s+)?\.(?:entry|func)\s+(?:\([^)]*\)\s+)?([A-Za-z_.$][\w.$]*)")
_CUDA_FUNC_RE = re.compile(r"\b__global__\s+[\w:<>,\s\*&]+\b([A-Za-z_]\w*)\s*\(")
_PY_DEF_RE = re.compile(r"^(\s*)def\s+([A-Za-z_]\w*)\s*\(")


@dataclass(frozen=True)
class AuditViolation:
    """Single fail-closed PDL barrier violation."""

    rule_id: str
    severity: str
    filename: str
    kernel_name: str
    line_number: int
    message: str
    snippet: str

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "filename": self.filename,
            "kernel_name": self.kernel_name,
            "line_number": self.line_number,
            "message": self.message,
            "snippet": self.snippet,
        }


@dataclass(frozen=True)
class AuditReport:
    """Aggregate static PDL audit result for a single source unit."""

    filename: str
    dialect: str
    kernels_scanned: int
    launch_dependents_count: int
    wait_count: int
    violations: tuple[AuditViolation, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0

    def rule_ids(self) -> tuple[str, ...]:
        return tuple(v.rule_id for v in self.violations)

    def to_dict(self) -> dict[str, object]:
        return {
            "filename": self.filename,
            "dialect": self.dialect,
            "passed": self.passed,
            "kernels_scanned": self.kernels_scanned,
            "launch_dependents_count": self.launch_dependents_count,
            "wait_count": self.wait_count,
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass(frozen=True)
class ChainAuditReport:
    """Aggregate static audit for a multi-kernel transitive PDL chain (A -> B -> C)."""

    stage_reports: tuple[AuditReport, ...]
    chain_violations: tuple[AuditViolation, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.stage_reports) and len(self.chain_violations) == 0

    def all_violations(self) -> tuple[AuditViolation, ...]:
        out: list[AuditViolation] = []
        for r in self.stage_reports:
            out.extend(r.violations)
        out.extend(self.chain_violations)
        return tuple(out)

    def rule_ids(self) -> tuple[str, ...]:
        return tuple(v.rule_id for v in self.all_violations())


def _detect_dialect(source: str, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".ptx":
        return "ptx"
    if ext in (".cu", ".cuh", ".h", ".hpp", ".cc", ".cpp"):
        return "cuda"
    if ext == ".py":
        return "cute_dsl"
    if re.search(r"^\s*\.(?:version|target|entry|func)\b", source, re.MULTILINE):
        return "ptx"
    if "__global__" in source or "#include" in source or "asm volatile" in source:
        return "cuda"
    return "cute_dsl"


def _strip_line_comment(line: str, dialect: str) -> tuple[str, str]:
    """Return ``(code_part, comment_part)`` for a single line."""
    if dialect == "cute_dsl":
        idx = line.find("#")
        if idx >= 0:
            return line[:idx], line[idx:]
        return line, ""
    idx = line.find("//")
    if idx >= 0:
        return line[:idx], line[idx:]
    return line, ""


def _split_into_kernel_blocks(
    lines: list[str], dialect: str
) -> list[tuple[str, int, list[tuple[int, str]]]]:
    """Split source lines into ``(kernel_name, start_line, [(lineno, line), ...])`` blocks."""
    blocks: list[tuple[str, int, list[tuple[int, str]]]] = []

    if dialect == "ptx":
        cur_name = "<module>"
        cur_start = 1
        cur_lines: list[tuple[int, str]] = []
        brace_depth = 0
        in_kernel = False
        for idx, raw in enumerate(lines, start=1):
            code, _ = _strip_line_comment(raw, dialect)
            m = _PTX_FUNC_RE.match(code)
            if m and not in_kernel:
                if cur_lines:
                    blocks.append((cur_name, cur_start, cur_lines))
                cur_name = m.group(1)
                cur_start = idx
                cur_lines = [(idx, raw)]
                brace_depth = code.count("{") - code.count("}")
                in_kernel = True
                continue
            cur_lines.append((idx, raw))
            if in_kernel:
                brace_depth += code.count("{") - code.count("}")
                if "}" in code and brace_depth <= 0:
                    blocks.append((cur_name, cur_start, cur_lines))
                    cur_name = "<module>"
                    cur_start = idx + 1
                    cur_lines = []
                    in_kernel = False
        if cur_lines:
            blocks.append((cur_name, cur_start, cur_lines))
        return blocks

    if dialect == "cuda":
        cur_name = "<module>"
        cur_start = 1
        cur_lines = []
        brace_depth = 0
        in_kernel = False
        pending_kernel_name: str | None = None
        for idx, raw in enumerate(lines, start=1):
            code, _ = _strip_line_comment(raw, dialect)
            if not in_kernel and pending_kernel_name is None:
                m = _CUDA_FUNC_RE.search(code)
                if m:
                    if cur_lines:
                        blocks.append((cur_name, cur_start, cur_lines))
                    pending_kernel_name = m.group(1)
                    cur_name = pending_kernel_name
                    cur_start = idx
                    cur_lines = [(idx, raw)]
                    if "{" in code:
                        in_kernel = True
                        pending_kernel_name = None
                        brace_depth = code.count("{") - code.count("}")
                    continue
            elif pending_kernel_name is not None:
                cur_lines.append((idx, raw))
                if ";" in code and "{" not in code:
                    blocks.append((cur_name, cur_start, cur_lines))
                    cur_name = "<module>"
                    cur_start = idx + 1
                    cur_lines = []
                    pending_kernel_name = None
                elif "{" in code:
                    in_kernel = True
                    pending_kernel_name = None
                    brace_depth = code.count("{") - code.count("}")
                continue
            cur_lines.append((idx, raw))
            if in_kernel:
                brace_depth += code.count("{") - code.count("}")
                if "}" in code and brace_depth <= 0:
                    blocks.append((cur_name, cur_start, cur_lines))
                    cur_name = "<module>"
                    cur_start = idx + 1
                    cur_lines = []
                    in_kernel = False
        if cur_lines:
            blocks.append((cur_name, cur_start, cur_lines))
        return blocks

    cur_name = "<module>"
    cur_start = 1
    cur_lines = []
    cur_indent = -1
    for idx, raw in enumerate(lines, start=1):
        m = _PY_DEF_RE.match(raw)
        if m:
            indent = len(m.group(1))
            if cur_lines and (cur_indent < 0 or indent <= cur_indent):
                blocks.append((cur_name, cur_start, cur_lines))
                cur_lines = []
            if not cur_lines:
                cur_name = m.group(2)
                cur_start = idx
                cur_indent = indent
        cur_lines.append((idx, raw))
    if cur_lines:
        blocks.append((cur_name, cur_start, cur_lines))
    return blocks


def _audit_block(
    *,
    filename: str,
    dialect: str,
    kernel_name: str,
    block_lines: list[tuple[int, str]],
) -> tuple[int, int, list[AuditViolation]]:
    violations: list[AuditViolation] = []
    launch_count = 0
    wait_count = 0

    in_block_comment = False
    cleaned: list[tuple[int, str, str]] = []
    for lineno, raw in block_lines:
        if dialect in ("ptx", "cuda"):
            text = raw
            comment_acc = ""
            out = []
            i = 0
            n = len(text)
            while i < n:
                if in_block_comment:
                    end = text.find("*/", i)
                    if end < 0:
                        comment_acc += text[i:]
                        break
                    comment_acc += text[i : end + 2]
                    i = end + 2
                    in_block_comment = False
                else:
                    start = text.find("/*", i)
                    sl = text.find("//", i)
                    if sl >= 0 and (start < 0 or sl < start):
                        out.append(text[i:sl])
                        comment_acc += text[sl:]
                        break
                    if start >= 0:
                        out.append(text[i:start])
                        in_block_comment = True
                        i = start + 2
                    else:
                        out.append(text[i:])
                        break
            cleaned.append((lineno, "".join(out), comment_acc))
        else:
            code, cmt = _strip_line_comment(raw, dialect)
            cleaned.append((lineno, code, cmt))

    wait_lines: list[int] = []
    block_code_joined = "\n".join(code for _, code, _ in cleaned)

    for lineno, code, cmt in cleaned:
        full_line = code + cmt
        # Rule PDL-004: CUTLASS_ENABLE_GDC_FOR_SM100 macro reliance on sm_120a
        if _CUTLASS_GDC_RE.search(code):
            violations.append(
                AuditViolation(
                    rule_id=RULE_CUTLASS_GDC_MACRO,
                    severity="ERROR",
                    filename=filename,
                    kernel_name=kernel_name,
                    line_number=lineno,
                    message=(
                        "Reliance on CUTLASS_ENABLE_GDC_FOR_SM100 / cutlass::arch GDC helper "
                        "is forbidden on sm_120a; emit explicit inline PTX "
                        "griddepcontrol.{wait,launch_dependents} with a memory clobber."
                    ),
                    snippet=full_line.strip(),
                )
            )
        elif (
            "CUTLASS_ENABLE_GDC_FOR_SM100" in cmt
            and not _LAUNCH_DEP_RE.search(block_code_joined)
            and not _WAIT_DEP_RE.search(block_code_joined)
        ):
            violations.append(
                AuditViolation(
                    rule_id=RULE_CUTLASS_GDC_MACRO,
                    severity="ERROR",
                    filename=filename,
                    kernel_name=kernel_name,
                    line_number=lineno,
                    message=(
                        "Host/template wrapper relies on compile-time CUTLASS_ENABLE_GDC_FOR_SM100 "
                        "for sm_120a PDL instead of explicit inline PTX griddepcontrol."
                    ),
                    snippet=full_line.strip(),
                )
            )

        if dialect == "cuda":
            for m in _CUDA_ASM_GDC_RE.finditer(code):
                stmt = m.group(0)
                if '"memory"' not in stmt:
                    violations.append(
                        AuditViolation(
                            rule_id=RULE_CUTLASS_GDC_MACRO,
                            severity="ERROR",
                            filename=filename,
                            kernel_name=kernel_name,
                            line_number=lineno,
                            message=(
                                'Inline PTX griddepcontrol statement is missing `::: "memory"` '
                                "compiler memory barrier clobber."
                            ),
                            snippet=stmt.strip(),
                        )
                    )

        if _WAIT_DEP_RE.search(code):
            wait_count += 1
            wait_lines.append(lineno)
        if _LAUNCH_DEP_RE.search(code):
            launch_count += 1

    first_wait_line = wait_lines[0] if wait_lines else None

    # State-machine tracking for PDL-001, PDL-002, PDL-003, and PDL-005
    has_tma_store_since_start = False
    last_tma_store_line = -1
    tma_store_drained_zero = True
    fence_proxy_async_seen = False
    fence_proxy_async_for_store = False

    # PDL-005 tracking: thread/warp-restricted scopes and CTA barrier after elected wait_group 0
    warp_guard_brace_depth = 0
    warp_guard_indent: int | None = None
    wait_group_zero_was_thread_restricted = False
    cta_barrier_after_wait_group_zero = True

    work_stealing_seen = False
    work_stealing_branch_seen = False
    conditional_depth_after_steal = 0

    for idx_in_block, (lineno, code, cmt) in enumerate(cleaned):
        stripped = code.strip()
        if not stripped:
            continue

        # Update Python indentation-based warp/thread guard tracking
        if dialect == "cute_dsl" and warp_guard_indent is not None:
            cur_indent = len(code) - len(code.lstrip(" "))
            if cur_indent <= warp_guard_indent:
                warp_guard_indent = None

        # Detect entering a warp/thread-restricted scope (e.g., if (warp_id == 0), if (tid == 0))
        is_warp_guard_line = bool(_WARP_OR_THREAD_GUARD_RE.search(code))
        in_warp_guard_now = (
            warp_guard_brace_depth > 0
            or warp_guard_indent is not None
            or is_warp_guard_line
        )

        if is_warp_guard_line:
            if dialect in ("cuda", "ptx"):
                if "{" in code:
                    warp_guard_brace_depth += code.count("{") - code.count("}")
            else:
                warp_guard_indent = len(code) - len(code.lstrip(" "))
        elif dialect in ("cuda", "ptx") and warp_guard_brace_depth > 0:
            warp_guard_brace_depth = max(
                0, warp_guard_brace_depth + code.count("{") - code.count("}")
            )

        # Track CTA-wide barriers
        if _CTA_BARRIER_RE.search(code) and not in_warp_guard_now:
            cta_barrier_after_wait_group_zero = True

        # Track async-proxy fences
        if _FENCE_PROXY_ASYNC_RE.search(code):
            fence_proxy_async_seen = True
            fence_proxy_async_for_store = True

        # Track TMA bulk stores
        if _TMA_STORE_RE.search(code):
            has_tma_store_since_start = True
            last_tma_store_line = lineno
            tma_store_drained_zero = False
            wait_group_zero_was_thread_restricted = False
            cta_barrier_after_wait_group_zero = False

        # Track cp.async.bulk.wait_group N
        wg_match = _WAIT_GROUP_RE.search(code)
        if wg_match:
            count_str = wg_match.group(1) if wg_match.group(1) is not None else wg_match.group(2)
            wait_n = int(count_str)
            if wait_n == 0 and has_tma_store_since_start:
                tma_store_drained_zero = True
                is_pred_wg = bool(_PTX_PREDICATE_PREFIX_RE.match(code))
                if in_warp_guard_now or is_pred_wg:
                    wait_group_zero_was_thread_restricted = True
                    cta_barrier_after_wait_group_zero = False

        # Rule PDL-005 (warp-wide wait): griddepcontrol.wait must NOT be predicated or
        # restricted to a single thread/warp (every dependent consumer warp, including
        # TMA producer warps, must execute griddepcontrol.wait).
        if _WAIT_DEP_RE.search(code):
            is_pred_wait = bool(_PTX_PREDICATE_PREFIX_RE.match(code))
            if is_pred_wait or in_warp_guard_now:
                reason = (
                    "predicated griddepcontrol.wait"
                    if is_pred_wait
                    else "warp/thread-restricted griddepcontrol.wait"
                )
                violations.append(
                    AuditViolation(
                        rule_id=RULE_TRANSITIVE_PDL,
                        severity="ERROR",
                        filename=filename,
                        kernel_name=kernel_name,
                        line_number=lineno,
                        message=(
                            f"Unsafe PDL consumer wait ({reason}): griddepcontrol.wait must "
                            "execute unconditionally in every dependent consumer warp (including "
                            "TMA producer warps)."
                        ),
                        snippet=stripped,
                    )
                )

        # Rule PDL-001 & PDL-005 at griddepcontrol.launch_dependents
        if _LAUNCH_DEP_RE.search(code) and has_tma_store_since_start:
            missing_parts: list[str] = []
            if not tma_store_drained_zero:
                missing_parts.append("cp.async.bulk.wait_group 0")
            if not (fence_proxy_async_seen and fence_proxy_async_for_store):
                missing_parts.append("fence.proxy.async")
            if missing_parts:
                violations.append(
                    AuditViolation(
                        rule_id=RULE_MISSING_ASYNC_BARRIER,
                        severity="ERROR",
                        filename=filename,
                        kernel_name=kernel_name,
                        line_number=lineno,
                        message=(
                            f"TMA bulk store at line {last_tma_store_line} precedes "
                            f"griddepcontrol.launch_dependents without required async-proxy "
                            f"completion barrier(s): {', '.join(missing_parts)}."
                        ),
                        snippet=stripped,
                    )
                )
            elif wait_group_zero_was_thread_restricted and not cta_barrier_after_wait_group_zero:
                violations.append(
                    AuditViolation(
                        rule_id=RULE_TRANSITIVE_PDL,
                        severity="ERROR",
                        filename=filename,
                        kernel_name=kernel_name,
                        line_number=lineno,
                        message=(
                            "cp.async.bulk.wait_group 0 only drains bulk stores committed by "
                            "the executing thread; an elected-thread/warp wait_group 0 must be "
                            "followed by a CTA barrier (bar.sync / __syncthreads / sync_threads) "
                            "before CTA-wide griddepcontrol.launch_dependents."
                        ),
                        snippet=stripped,
                    )
                )

        # Rule PDL-002: producer-data TMA load before griddepcontrol.wait
        if first_wait_line is not None and lineno < first_wait_line and _TMA_LOAD_RE.search(code):
            prev_cmt = cleaned[idx_in_block - 1][2] if idx_in_block > 0 else ""
            has_static_allow = (
                STATIC_WEIGHT_ALLOW_MARKER in cmt or STATIC_WEIGHT_ALLOW_MARKER in prev_cmt
            )
            looks_like_producer = bool(_PRODUCER_BUFFER_HINT_RE.search(code))
            if looks_like_producer or not has_static_allow:
                reason = (
                    "targets producer/activation operand"
                    if looks_like_producer
                    else f"unannotated TMA load (add `{STATIC_WEIGHT_ALLOW_MARKER}` only for immutable weights)"
                )
                violations.append(
                    AuditViolation(
                        rule_id=RULE_PRODUCER_TMA_BEFORE_WAIT,
                        severity="ERROR",
                        filename=filename,
                        kernel_name=kernel_name,
                        line_number=lineno,
                        message=(
                            f"TMA bulk load issued before griddepcontrol.wait (line {first_wait_line}): "
                            f"{reason}."
                        ),
                        snippet=stripped,
                    )
                )

        # Track work-stealing and subsequent branches for Rule PDL-003
        if _WORK_STEAL_RE.search(code):
            work_stealing_seen = True
        if work_stealing_seen and _BRANCH_RE.search(code):
            work_stealing_branch_seen = True
            if dialect in ("cuda", "ptx") and "{" in code:
                conditional_depth_after_steal += code.count("{")

        # Rule PDL-003: setmaxnreg must be unconditional in CTA prologue
        if _SETMAXNREG_RE.search(code):
            is_predicated = bool(_PTX_PREDICATE_PREFIX_RE.match(code))
            if is_predicated or work_stealing_branch_seen or conditional_depth_after_steal > 0:
                reason = (
                    "predicated setmaxnreg instruction"
                    if is_predicated
                    else "setmaxnreg appears conditionally after a work-stealing branch"
                )
                violations.append(
                    AuditViolation(
                        rule_id=RULE_CONDITIONAL_SETMAXNREG,
                        severity="ERROR",
                        filename=filename,
                        kernel_name=kernel_name,
                        line_number=lineno,
                        message=(
                            f"Unsafe register reallocation ({reason}); setmaxnreg must execute "
                            "unconditionally in the CTA prologue."
                        ),
                        snippet=stripped,
                    )
                )

        if dialect in ("cuda", "ptx") and conditional_depth_after_steal > 0 and "}" in code:
            conditional_depth_after_steal = max(
                0, conditional_depth_after_steal - code.count("}")
            )

    return launch_count, wait_count, violations


def audit_source(
    source: str,
    *,
    filename: str = "<memory>",
    dialect: str = "auto",
) -> AuditReport:
    """Audit PTX, CUDA C/C++, or CuTe-DSL source text for SM120 PDL barrier compliance."""
    resolved_dialect = _detect_dialect(source, filename) if dialect == "auto" else dialect
    if resolved_dialect not in ("ptx", "cuda", "cute_dsl"):
        raise ValueError(f"unsupported audit dialect: {resolved_dialect!r}")

    lines = source.splitlines()
    blocks = _split_into_kernel_blocks(lines, resolved_dialect)

    total_launch = 0
    total_wait = 0
    all_violations: list[AuditViolation] = []
    kernel_blocks = 0

    for kernel_name, _start_line, block_lines in blocks:
        if kernel_name != "<module>":
            kernel_blocks += 1
        lc, wc, v = _audit_block(
            filename=filename,
            dialect=resolved_dialect,
            kernel_name=kernel_name,
            block_lines=block_lines,
        )
        total_launch += lc
        total_wait += wc
        all_violations.extend(v)

    return AuditReport(
        filename=filename,
        dialect=resolved_dialect,
        kernels_scanned=max(kernel_blocks, 1 if blocks else 0),
        launch_dependents_count=total_launch,
        wait_count=total_wait,
        violations=tuple(all_violations),
    )


def audit_pdl_chain(
    stages: Sequence[tuple[str, str]],
    *,
    dialect: str = "auto",
) -> ChainAuditReport:
    """Audit an ordered transitive PDL kernel chain ``[(stage_name, source), ...]`` (A -> B -> C).

    Enforces ``PDL-005`` across consecutive stages: whenever stage ``i`` emits
    ``griddepcontrol.launch_dependents``, dependent stage ``i + 1`` (including
    middle kernels ``B`` in ``A -> B -> C``) MUST execute ``griddepcontrol.wait``
    before consuming producer-written memory.
    """
    stage_reports: list[AuditReport] = []
    chain_violations: list[AuditViolation] = []

    for name, src in stages:
        stage_reports.append(audit_source(src, filename=name, dialect=dialect))

    for idx in range(1, len(stage_reports)):
        prev_rep = stage_reports[idx - 1]
        curr_rep = stage_reports[idx]
        if prev_rep.launch_dependents_count > 0 and curr_rep.wait_count == 0:
            chain_violations.append(
                AuditViolation(
                    rule_id=RULE_TRANSITIVE_PDL,
                    severity="ERROR",
                    filename=curr_rep.filename,
                    kernel_name=curr_rep.filename,
                    line_number=1,
                    message=(
                        f"Transitive PDL chain violation ({prev_rep.filename} -> {curr_rep.filename}): "
                        f"predecessor emits {prev_rep.launch_dependents_count} launch_dependents "
                        f"trigger(s), but dependent stage {curr_rep.filename!r} emits 0 "
                        "griddepcontrol.wait barriers."
                    ),
                    snippet=f"{prev_rep.filename} -> {curr_rep.filename}",
                )
            )
        if (
            idx + 1 < len(stage_reports)
            and prev_rep.launch_dependents_count > 0
            and stage_reports[idx + 1].wait_count > 0
            and curr_rep.launch_dependents_count == 0
        ):
            chain_violations.append(
                AuditViolation(
                    rule_id=RULE_TRANSITIVE_PDL,
                    severity="ERROR",
                    filename=curr_rep.filename,
                    kernel_name=curr_rep.filename,
                    line_number=1,
                    message=(
                        f"Broken 3-stage PDL chain ({prev_rep.filename} -> {curr_rep.filename} -> "
                        f"{stage_reports[idx + 1].filename}): middle stage {curr_rep.filename!r} "
                        "omits griddepcontrol.launch_dependents for waiting successor."
                    ),
                    snippet=f"{prev_rep.filename} -> {curr_rep.filename} -> {stage_reports[idx + 1].filename}",
                )
            )

    return ChainAuditReport(
        stage_reports=tuple(stage_reports),
        chain_violations=tuple(chain_violations),
    )


def audit_file(path: str | Path, *, dialect: str = "auto") -> AuditReport:
    """Audit a single PTX, CUDA, or CuTe-DSL source file."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return audit_source(text, filename=str(file_path), dialect=dialect)


def audit_paths(
    paths: Iterable[str | Path],
    *,
    extensions: Sequence[str] = (".ptx", ".cu", ".cuh", ".h", ".hpp", ".py"),
) -> list[AuditReport]:
    """Audit files or recursively scan directories matching ``extensions``."""
    ext_set = {e.lower() for e in extensions}
    reports: list[AuditReport] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            reports.append(audit_file(p))
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in ext_set:
                    reports.append(audit_file(child))
        else:
            raise FileNotFoundError(f"Audit target does not exist: {p}")
    return reports


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed static SM120 PDL barrier verifier (PTX / CUDA / CuTe-DSL)."
    )
    parser.add_argument("paths", nargs="+", help="Files or directories to audit")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    reports = audit_paths(args.paths)
    failed = [r for r in reports if not r.passed]

    if args.json:
        payload = {
            "passed": len(failed) == 0,
            "files_scanned": len(reports),
            "files_failed": len(failed),
            "reports": [r.to_dict() for r in reports],
        }
        print(json.dumps(payload, indent=2))
    else:
        for r in reports:
            status = "PASS" if r.passed else "FAIL"
            print(
                f"[{status}] {r.filename} ({r.dialect}, kernels={r.kernels_scanned}, "
                f"wait={r.wait_count}, launch_dep={r.launch_dependents_count}, "
                f"violations={len(r.violations)})"
            )
            for v in r.violations:
                print(
                    f"  - {v.rule_id} line {v.line_number} ({v.kernel_name}): {v.message}\n"
                    f"    > {v.snippet}"
                )
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "AuditReport",
    "AuditViolation",
    "ChainAuditReport",
    "RULE_CONDITIONAL_SETMAXNREG",
    "RULE_CUTLASS_GDC_MACRO",
    "RULE_MISSING_ASYNC_BARRIER",
    "RULE_PRODUCER_TMA_BEFORE_WAIT",
    "RULE_TRANSITIVE_PDL",
    "STATIC_WEIGHT_ALLOW_MARKER",
    "audit_file",
    "audit_paths",
    "audit_pdl_chain",
    "audit_source",
    "main",
]
