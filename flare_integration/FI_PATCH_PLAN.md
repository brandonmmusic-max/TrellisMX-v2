# FlashInfer (`b12x`) Wiring Plan for TrellisMX v2 (`procedural NPK 2.0`)

**Target Repository:** `local-inference-lab/flashinfer`
**Baseline Commit:** `040a51d9b` (`fi_main`)
**Contract Schema:** `trellismx.v2.procedural-npk2.v3` (`procedural-npk2`, `utcvq2-direct-u4096`)
**Status:** Design and standalone integration modules implemented in `flare_integration/`; in-tree patch staged for `local-inference-lab/flashinfer`.

---

## 1. Scope and Repository Boundaries

TrellisMX v2 spans three repositories with a strict ownership boundary:

1. `local-inference-lab/flashinfer` (`flashinfer/experimental/b12x/`):
   - SM120 `UTCVQ2-E4M3` lane-local zero-SMEM decode PTX/CuTe-DSL kernels, `sfb = 127` + per-row FP16 `s0` epilogue, `(bid_a, tid_b)` 4-way packed scale selection, `.L1::no_allocate` vector loads, `mma.py` `has_side_effects=True` barrier discipline, unconditional `setmaxnreg` prologue, `Uint8`/`Uint32` TMA descriptors, and PDL `cp.async.bulk.wait_group 0` audit.
   - `b12x` MoE sidecar metadata validation, decoupled 3-matrix `(r_gate, r_up, r_down)` stream packing, `K64`/`K128` lane-ring guards, `uint8`-view custom-op boundary for `float8_e8m0fnu` tensors, and lossless `TP4 -> TP2` merge support for v3 sidecars.
   - CE DMA + Stream MemOps + `184+4` Green Context slab all-reduce collective (profile-gated upgrade if live telemetry shows SM-copy saturation).
2. `NVIDIA/hyperflare-inference` (DCO `Signed-off-by` + `.githooks/commit-msg` required):
   - Core `ignition` v3 declaration/format schema (`codec = "procedural_utcvq2"`, 3-matrix per-expert rates, `s0`, `s0_dense`, Rank-64 BF16 residual sidecar).
   - Runtime hybrid `DCP=2` low-concurrency KV mirroring, marginal-cost verify scheduling, and draft-token Engram prefetch.
3. `local-inference-lab/hyperflare-recipes`:
   - `half2` (`HMNMX2`) Viterbi encoder, CurveTQ, LLVQ Alg. 3, ESS-clipped KL-LDLQ, Parallel Coupled `W2`, Empirical-Bayes 3-matrix DP allocator, 8K-16K QAD waves, post-QAD LocalSpark v4 / MTP-7 alignment, and model recipes/qualification suites.

---

## 2. Already-Shipped Infrastructure (Zero Double-Counting)

The following components are already present in `fi_main@040a51d9b` or `local-inference-lab/hyperflare-recipes` and must be extended in place rather than re-implemented:

| Component | Existing Location | Action for TrellisMX v2 |
|---|---|---|
| Silicon-only compile cache key | `b12x/_lib/compiler.py:1485-1511` (`_device_arch_key`) | Already keys on `((major, minor), multi_processor_count)` with Green Context SM clamping and excludes GPU product name strings. Reuse verbatim; do not add a parallel hardware key helper. |
| In-tree P8 runtime & attachment contract | `b12x/moe/fused_moe/trellismx_p8.py`, `trellismx_p8_runtime.py`, `b12x/moe/_shared/p8/p8_native_kernel.py` | Extend existing attachment tables, `TrellisMxP8Contract`, and `P8ProgramSpec` with v3 fields rather than introducing a second attachment subsystem. |
| Custom-op `plan_handle` + `uint8` scale view pattern | `b12x/moe/fused_moe/_binding_ops.py:240-496` (`scale_buffers`, `prepared_moe_mxfp8_out`) | Follow the existing `plan_handle` + `.view(torch.uint8)` pattern for `b12x_npk2::trellismx_v2_moe_forward` (or extend `prepared_moe_mxfp8_out` to enforce `uint8` on `a_scales`). |
| TP4-to-TP2 lossless pair merger | `b12x/moe/_shared/p8/tp2_merge.py` | Extend `merge_tp4_pair_to_tp2` with a v3 branch for decoupled 3-matrix banks, `s0` FP16 scales, and replicated Rank-64 BF16 sidecar tensors. |
| Slab-overlapped BF16 all-reduce, dead replay skip, Pre/PostFFN megakernel | `hyperflare-recipes`: `_run_row_shard_dma`, `prefill_skip_suffix`, `ds41_trellismx_megakernel.py` | Already shipped in recipes. Profile live serving first; only upgrade `_run_row_shard_dma` to CE DMA + Stream MemOps + `184+4` Green Context if SM-copy bound. |

---

## 3. File-by-File Patch Plan for `local-inference-lab/flashinfer`

All paths are relative to `flashinfer/experimental/b12x/`.

### 3.1 `moe/_shared/trellis_codebooks.py`
- **Existing hook:** `PROCEDURAL_NPK = "procedural_npk"` (line 52), `W4A8_ARM_CODEBOOKS` (line 58), `validate_codebook_bits` (lines 273-331).
- **Changes:**
  - Add `PROCEDURAL_NPK2 = "procedural_npk2"` and include it in `W4A8_ARM_CODEBOOKS`.
  - Allow the 5-rate menu `(2, 2.5, 3, 3.5, 4)` (`r20..r40`) under `PROCEDURAL_NPK2` in `validate_codebook_bits` (preserving existing rejection of half-bit rates on legacy `PROCEDURAL_NPK` and `LUT_E4M3`).
  - Export `NPK2_M_CONST = 0x61C86A4D`, `NPK2_C_CONST = 0x85EBCA6B`, `BIT_MODE_DIRECT = 0`, `BIT_MODE_MONOKOR = 1`, and `PAL_HB16`.

### 3.2 `moe/_shared/p8/rates.py`
- **Existing hook:** `RATE_CODE`, `RATE_TILE_U32`, `PER_EXPERT_SCHEMA_V2` (lines 11-15), `pack_per_expert_streams_cpu` (lines 254-310), `per_expert_assignment_sha256` (lines 313-365).
- **Changes:**
  - Add `PER_EXPERT_SCHEMA_V3 = "trellismx.v2.procedural-npk2.v3"` and append to `PER_EXPERT_SCHEMAS`.
  - Add 5-rate v3 tables: `NPK2_RATE_CODE = {"r20": 0, "r25": 1, "r30": 2, "r35": 3, "r40": 4}` and `NPK2_RATE_TILE_U32 = {"r20": 16, "r25": 20, "r30": 24, "r35": 28, "r40": 32}`.
  - Port `pack_decoupled_3matrix_streams` and `decoupled_assignment_sha256` from `flare_integration/fi_npk2_adapter.py` so `gate`, `up`, and `down` pack into independent flat zero-offset `int32` streams with 16-byte-aligned `int64[E, 3]` base offsets.

### 3.3 `moe/_shared/p8/options.py` and `moe/_shared/p8/plan.py`
- **Existing hook:** `P8RuntimeOptions` (`options.py:48-104`) and `P8ProgramSpec` (`plan.py:45-255`).
- **Changes:**
  - Add immutable fields to `P8RuntimeOptions` and `P8ProgramSpec`:
    - `lane_ring_stride: int = 64` (validated via `validate_lane_ring_stride`; `128` rejected unless `hidden % 128 == 0` and `intermediate % 128 == 0`).
    - `npk2_bit_mode: str = "direct"` (`"direct"` locked primary = `0`, `"monokor"` reference = `1`).
    - `scale_mode: str = "ue8m0-k32"` (allowing `"sfb127-per-row-s0"` for v3).
    - `decoupled_3matrix: bool = False`.
    - `residual_rank: int = 0`.
  - Include all new fields in `KernelCompileSpec.from_fields` inside `p8_native_kernel.py` (`P8_NATIVE_COMPILE_VERSION` bump) while keeping `P8ProgramSpec` rank-free so all TP ranks compile one identical program.

### 3.4 `_lib/intrinsics/mma.py`
- **Existing hook:** `mxf8f6f4` block-scaled QMMA inline assembly at lines 433-470 (`has_side_effects=False` at line 465).
- **Changes:**
  - Set `has_side_effects=True` on the `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` inline assembly (or introduce a dedicated `mxf8_mma_m16n8k32_f32_e4m3_ordered` op with `has_side_effects=True` and explicit `bar.warp.sync` around fused decode + QMMA) to prevent LLVM/PTXAS hoisting decode instructions across warp barriers.
  - Verify `(bid_a, tid_b)` 4-way packed scale selection (`16/16` exact mapping) and constant `sfb = 0x7F7F7F7F` (`127` per byte) path.

### 3.5 `moe/_shared/kernels/npk_state_law.py` (or sibling `npk2_utcvq2_decode.py`)
- **Existing hook:** `packed_decode_npk_4rate_to_e4m3x8` (`npk_state_law.py:493-599`).
- **Changes:**
  - Add `packed_decode_utcvq2_to_e4m3x8` implementing the frozen `UTCVQ2-E4M3` upper-half multiplicative hash (`h = uint32(w) * M_CONST + C_CONST`, `M_CONST = 0x61C86A4D`, `C_CONST = 0x85EBCA6B`), 4-register `PAL_HB16` (`HB0_LO`, `HB0_HI`, `HB1_LO`, `HB1_HI`) `prmt.b32` lookup, and locked `direct` (`bit_mode = 0`) plus reference `monokor` (`bit_mode = 1`) modes.
  - Add pure-PyTorch CPU reference `utcvq2_decode_states_reference` covering full `2^{L_r}` sweep (`L = 16..20`) for bit-exactness tests against SM120 device decode.
  - Wire `.L1::no_allocate.L2::cache_hint.v4.u32` (128-bit) and `.L1::no_allocate.L2::evict_first.v8.b32` (256-bit) loads, unconditional `setmaxnreg` in CTA prologues, `Uint8`/`Uint32` TMA descriptors, and explicit `cp.async.bulk.wait_group 0` before `launch_dependents`.

### 3.6 `moe/fused_moe/config.py` and `moe/fused_moe/trellismx.py`
- **Existing hook:** `TrellisCodebook` (`config.py:15-22`), `TrellisMxMetadata.from_sidecar` (`trellismx.py:212-390`), `validate_trellismx_tensors` (`trellismx.py:1029-1265`).
- **Changes:**
  - Add `TrellisCodebook.PROCEDURAL_NPK2 = "procedural_npk2"` in `config.py`.
  - Allow `version in (2, 3)` in `TrellisConfig.from_dict` (`config.py:355`), gating `procedural_npk2` and `sfb127-per-row-s0` to `version == 3`.
  - Extend `trellismx.py` to dispatch `schema == "trellismx.v2.procedural-npk2.v3"` to `Npk2SidecarMetadata.from_metadata` and `load_npk2_rank_sidecar` (enforcing `storage_offset == 0`, decoupled 3-matrix banks, `s0` FP16 scales, `gate_up_suh`/`down_svh` non-aliasing, `s0_dense < 5 MiB`, Rank-64 BF16 residual sidecar, and `K64`/`K128` alignment).

### 3.7 `moe/fused_moe/trellismx_p8.py` and `moe/fused_moe/trellismx_p8_runtime.py`
- **Existing hook:** `TrellisMxP8Contract` (`trellismx_p8.py:411-446`), `_RUNTIME_TENSORS` / `_RUNTIME_TABLE_HANDLES` (`trellismx_p8.py:521-535`), `_verify_contents` (`trellismx_p8.py:1252-1350`).
- **Changes:**
  - Add `scale_format = "sfb127_per_row_s0"`, `lane_ring_stride`, `bit_mode`, and `decoupled_3matrix` to `TrellisMxP8Contract.computation()`.
  - Enforce `tensor.storage_offset() == 0` in `_launch_tensor` and `_launch_table` (`trellismx_p8.py:890-953`) so rank-sliced buffers with non-zero offsets fail closed at attach time.
  - Validate decoupled 3-matrix streams (`gate_stream`, `up_stream`, `down_stream`), `expert_rates_u8` `[E, 3]`, `expert_bases_i64` `[E, 3]`, `s0_fc1` `[E, 2*I]`, and `s0_fc2` `[E, H]` in `_verify_contents` when `decoupled_3matrix=True`.

### 3.8 `moe/fused_moe/_binding_ops.py`
- **Existing hook:** `prepared_moe_mxfp8_out` (`_binding_ops.py:973-1059`).
- **Changes:**
  - Register `b12x_npk2::trellismx_v2_moe_forward` (or `b12x::prepared_npk2_moe_out`) following `flare_integration/fi_npk2_custom_op.py`:
    - Mutates only `output` (and optional `scratch`); passes `a_scales` as a zero-copy `torch.uint8` view of `torch.float8_e8m0fnu`.
    - Restores `a_scales.view(torch.float8_e8m0fnu)` inside the custom-op wrapper before invoking the prepared kernel.
    - Provides `@register_fake` metadata validation with zero data-dependent `.item()` calls.

### 3.9 `moe/_shared/p8/tp2_merge.py`
- **Existing hook:** `merge_tp4_pair_to_tp2` (`tp2_merge.py:175-498`).
- **Changes:**
  - Add a `trellismx.v2.procedural-npk2.v3` merge branch:
    - Verify replicated `expert_rate_u8` `[E, 3]`, `expert_slot_u16` `[E, 3]`, `gate_up_suh_fp16`, `down_svh_fp16`, `s0_down_fp16` `[E, H]`, and metadata constants (`bit_mode`, `m_const`, `c_const`, `gain`).
    - Concatenate `gate_trellis_{rate}` and `up_trellis_{rate}` along the intermediate-tile axis, `down_trellis_{rate}` along the intermediate-tile axis, and `s0_gate_fp16`/`s0_up_fp16` along dim 1 (`I_tp4 -> I_tp2`).
    - Concatenate rank-sharded `residual_u_bf16` / `residual_v_bf16` along the rank axis (`dim=1`) when sharded across TP, or verify byte-equality when replicated.
    - Enforce `materialize_rank_slice` so every output tensor is contiguous with `storage_offset == 0`.

---

## 4. Merge Order and Preflight Gate

1. **PR 1 (`local-inference-lab/flashinfer`):** Zero-reencode SM120 kernel invariants (`mma.py` `has_side_effects=True`, `(bid_a, tid_b)` scale packing, `.L1::no_allocate` loads, `setmaxnreg`, TMA `Uint8`/`Uint32`, PDL wait audit).
2. **PR 2 (`NVIDIA/hyperflare-inference`, DCO required):** Freeze `trellismx.v2.procedural-npk2.v3` core `ignition` declaration and format schema.
3. **PR 3 (`local-inference-lab/flashinfer`):** Land `UTCVQ2-E4M3` decode kernels, decoupled 3-matrix v3 sidecar loader/adapter, `b12x_npk2::trellismx_v2_moe_forward` custom op, and `tp2_merge.py` v3 branch.
4. **PR 4 (`local-inference-lab/hyperflare-recipes`):** Land PTQ/QAD pipeline, DeepSeek-V4.1-Flash-1214 recipe, and qualification tests.
5. **Mandatory 2-Layer Multi-Rank AOT Preflight (before any full 40-layer export):**
   - Run a 2-layer synthetic compile, serialize, and cross-rank load across heterogeneous identical-silicon GPUs (Max-Q + Workstation `SM120`, `188` SMs).
   - Verify `torch.compile(fullgraph=True, backend="inductor")` with `float8_e8m0fnu` activation scales completes with zero graph breaks, zero `auto_functionalized_v2` errors, zero `GuardOnDataDependentSymNode` errors, and `storage_offset == 0` on all rank-local buffers.
   - Verify pure-VRAM zero-host-experts budget at `2.445 bpw` on `2x 96 GB` (`>= 14.5M` `DCP=2` KV tokens at `prefill_chunk = 8192`).
