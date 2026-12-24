# Existing Flare Features & SM120 PDL Barrier Forensic Audit

**Scope:** Present-state forensic inspection of `local-inference-lab/hyperflare-recipes` (Hyperflare `v0.7.7` tree) and `local-inference-lab/flashinfer` (`main`, with cross-check against the `v0.7.7` persistent-layer branch) for DeepSeek-V4.1 TrellisMX serving on SM120 (`GB202`, `188` SMs, driver `610.57.04`).

---

## 1. Executive Summary Matrix

| Feature / Component | Primary File(s) | Active on TrellisMX Exports? | Transport / Hardware Reality | Status & Gap |
| --- | --- | --- | --- | --- |
| `PreparedDS41TrellisMXLayerMegakernel` | `hyperflare-recipes/hyperflare_recipes/components/ds41_trellismx_megakernel.py` | **Conditional** (policy enables it; inactive on `flashinfer` `main`, active only with the `v0.7.7` persistent-layer `b12x.moe.persistent` module) | Stage 1 (`PreFFN`) and Stage 3 (`PostFFN`) emit PDL; Stage 2 (`P8NativeTPMoE`) emits **zero** PDL instructions | `implemented` (partial): missing `b12x.moe.persistent` on `flashinfer` `main`; Stage 2 breaks PDL chain; unguarded `b12x.moe.persistent` import in `bootstrap.py:402` |
| `_run_row_shard_dma` / `row_shard_dma` | `qwen38/decoder.py:1891` (symbol `_run_row_shard_dma`); `deepseek41/decoder.py:3828` (`self.row_shard_dma`); `fi_main/.../pcie/pcie_dma.py` | **Active** for resident TP > 1 TrellisMX when `row_shard_prefill=True` (`prefill_dma=sharded`); **inactive** for offloaded TrellisMX (`prefill_dma=False`) | Cross-GPU P2P uses **Hardware CE** via `libcudart.cudaMemcpyAsync(..., cudaMemcpyDefault=4)` (`~56 GB/s`, 0 SMs), NOT SM-copy (`~34 GB/s`). Local D2D copies default to SM-copy (`dma_sm_copy`, 128 CTAs) unless `zero_sm_copy=True` | `implemented` (partial): **Stream MemOps disabled** (`use_memop_sync` absent from `PrefillSchedulePolicy`, always `False` -> SM flag kernels used); **no Green Contexts** on SM120 (only software `moe_reserve_sms=2`) |
| `prefill_skip_suffix` | `deepseek41/tp3_policy.py:160,1017,1141`; `deepseek41/decoder_prefill.py:77`; `deepseek41/bootstrap.py:3539` | **Active** on both resident and offloaded TrellisMX exports when `prefill_chunk >= 3072` and runtime exposes `TERMINAL_PREFILL` | Emits encoder-only `prefill` + `terminal_prefill` twins (`(4096, 8192)` for `chunk=8192` at TP=1/2; `(3072, 4096)` for `chunk=4096`) | `implemented` and active |
| SM120 `184+4` Green Contexts | Absent in `pcie_dma.py` and `deepseek41/`; only SM103 uses `cuGreenCtxCreate` (`sm103_expert_mover.py:318`) | **Inactive** on SM120 / TrellisMX | Live GB202 silicon (`188` SMs, driver `610.57.04`) reports `minSmPartitionSize=8, smCoscheduledAlignment=8`. `flags=0` rounds `req=4` to `180+8`; **`flags=1` (`CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING`) yields exact `184+4` (`92` + `2` TPCs)** | `unsupported` in `hyperflare-recipes` `v0.7.7` / `flashinfer` `main`; implemented in `kernels_sm120/ce_greenctx_allreduce.py` |

---

## 2. Detailed Feature Forensics

### 2.1 `ds41_trellismx_megakernel.py` (`PreparedDS41TrellisMXLayerMegakernel`)

- **Policy activation (`hyperflare-recipes/recipes/deepseek41/tp3_policy.py`):**
  - Resident TrellisMX (`is_trellismx_resident`, L1094–L1098) sets `use_cute_megakernel=True`, `cute_megakernel_min_rows=1` (for `world != 4`; `9` for `world == 4`), `cute_megakernel_max_rows=128` (`96` for `world == 4`), and `cute_megakernel_full_layer=True`.
  - Offloaded TrellisMX (`is_trellismx_offload`, L1184–L1188) sets `use_cute_megakernel=use_dspark_markov`, `cute_megakernel_full_layer=True`, though `PreparedDS41TrellisMXLayerMegakernel.fits()` rejects offloaded layers (`hot_map is not None` or `_is_offloaded_layer_scales`, L661–L667).
  - `deepseek41/decoder.py` checks `PreparedDS41TrellisMXLayerMegakernel.fits(...)` at L4049 and instantiates it at L5779 for non-draft layers when `M <= 128`.
- **Import gate & `fi_main` absence:**
  - `ds41_trellismx_megakernel.py` (L48–L80) wraps `from b12x.moe.persistent import (compile_trellismx_pre_ffn, compile_trellismx_post_ffn, ...)` in a `try/except ImportError`, setting `_HAS_TRELLISMX_PERSISTENT_LAYER = False` when absent.
  - `flashinfer/experimental/b12x/moe/` on `main` does **not** contain a `persistent/` subpackage (the `v0.7.7` persistent-layer branch does). Against `flashinfer` `main`, `PreparedDS41TrellisMXLayerMegakernel.fits()` always returns `False`.
  - **Latent crash bug on `flashinfer` `main` (`bootstrap.py:379–410`):** `_push_v2_inbox_aligned_bytes()` (L365–L371) catches `ImportError` and returns `0`, but `_allocate_push_v2_inbox()` (L402–L406) executes an unguarded `from b12x.moe.persistent import ...` whenever `use_cute_megakernel=True` and `cute_megakernel_full_layer=True` on multi-rank local-IPC exports.
- **Incomplete 3-stage PDL chain:**
  - Even in the `v0.7.7` persistent-layer `flashinfer/experimental/b12x/moe/_shared/kernels/trellismx_persistent_layer.py`, Stage 1 (`TrellisMXPreFFNMegakernel`, L3325) emits `cute.arch.griddepcontrol_launch_dependents()` and Stage 3 (`TrellisMXPostFFNMegakernel`, L3771) emits `cute.arch.griddepcontrol_wait()`, while Stage 2 (`p8_native_kernel.py` and `trellismx_p8_runtime.py`) contains **zero** `griddepcontrol` instructions. Consequently, Stage 2 does not wait via PDL on Stage 1 nor launch Stage 3 early via PDL.

### 2.2 `_run_row_shard_dma`, `row_shard_dma`, and `PCIeDmaAllReduce` (`pcie_dma.py`)

- **Symbol and recipe routing:**
  - The literal method `_run_row_shard_dma` exists in `hyperflare_recipes/recipes/qwen38/decoder.py:1891` (invoked at L2568). It pipelines `ConcurrentGatherShards` / `ConcurrentReduceScatter` / `ConcurrentAllReduce` (`self.pipelined_reductions`) across half-token waves (`res_a`, `res_b`).
  - DeepSeek-V4.1 uses `self.row_shard_dma` (`hyperflare_recipes/recipes/deepseek41/decoder.py:2891,3272,3828–3940,4083–4306`). In `tp3_policy.py` (`is_trellismx_resident`, L978–L1025), `prefill_dma=sharded` (`True` for `world > 1`), `half_slot_prefill_ar=sharded`, and `use_rs = bool(sharded and row_shard_prefill and stream_overlap)`. When `--row-shard-prefill` is active on TP >= 2 resident TrellisMX exports, `row_shard_dma` is active and backed by `b12x.comm.pcie.pcie_dma.PCIeDmaAllReduce` (`DmaAllReduce`). Offloaded TrellisMX (`is_trellismx_offload`, L1137) disables it (`prefill_dma=False`).
- **Hardware CE (`~56 GB/s`) vs SM-copy (`~34 GB/s`):**
  - Cross-GPU P2P data transfers in `flashinfer/experimental/b12x/comm/pcie/pcie_dma.py` execute on **Hardware Copy Engines**, NOT SM-copy kernels. Specifically, `DmaKernels.dma_copy()` (`_dma_kernels.py:1813–1815`) calls `CudaRTLibrary.cudaMemcpyAsync(dst_ptr, src_ptr, bytes_, stream)` with `cudaMemcpyDefault = 4` (`_cuda_ipc.py:136–147`) targeting CUDA IPC-opened peer pointers on dedicated high-priority non-blocking copy streams (`_copy_stream`, `_ag_copy_stream`). As documented in `pcie_dma.py:3–9`, CE peer copies sustain `~56 GB/s` per ring hop with 0 SMs, compared to NCCL's `~34 GB/s` SM-copy transport.
  - **Remaining SM-copy paths inside `pcie_dma.py`:** Local device-to-device staging and output copies still default to `kernels.dma_sm_copy` (a CuTe-DSL 16-byte SM copy kernel capped at `DMA_COPY_MAX_GRID = 128` CTAs, `_dma_kernels.py:1842–1874`) in ring all-reduce (`pcie_dma.py:1941`), TP16 island copy (`pcie_dma.py:3708`), and all-gather when `zero_sm_copy=False` (`pcie_dma.py:2145–2148`). Only `all_gather_to_dst` / `all_gather_to_dst_targets` pass `zero_sm_copy=True` (`pcie_dma.py:1335,1371`).
  - **Runtime vs Driver API (CUDA Graph capture finding):** `pcie_dma.py` uses `libcudart.cudaMemcpyAsync` (unified VA peer routing) rather than Driver API `cuMemcpyPeerAsync`. Live silicon verification on an isolated SM120 GPU (CUDA 13.0, driver `610.57.04`) proves why: `cuMemcpyPeerAsync` returns `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)` during CUDA Graph stream capture, whereas Driver API `cuMemcpyAsync` on IPC-mapped UVA pointers captures cleanly (`rc=0`) and drives the same Hardware Copy Engine (`~56 GB/s`, 0 SMs). `ce_greenctx_allreduce.py` uses `cuMemcpyPeerAsync` eagerly and automatically dispatches to capture-safe UVA `cuMemcpyAsync` when `cuStreamIsCapturing(stream)` is true.
- **Stream Memory Operations (`cuStreamBatchMemOp` / `cuStreamWaitValue32` / `cuStreamWriteValue32`) — Implemented but Unwired:**
  - `_dma_kernels.py:1743–1840` implements `supports_stream_mem_ops()`, `dma_memop_wait_reset()`, and `dma_memop_barrier_sys()` using `cuda.cuStreamBatchMemOp` (`CU_STREAM_MEM_OP_WAIT_VALUE_32`, `CU_STREAM_MEM_OP_BARRIER`, `CU_STREAM_MEM_OP_WRITE_VALUE_32`).
  - `PCIeDmaAllReduce.__init__` (`pcie_dma.py:578`) defaults `use_memop_sync: bool = False`.
  - `deepseek41/bootstrap.py:1585,2516` reads `getattr(policy.prefill, "use_memop_sync", False)`, **but `PrefillSchedulePolicy` in `tp3_policy.py` has no `use_memop_sync` field**. Therefore, `use_memop_sync` evaluates to `False` on every DeepSeek-V4.1 export (including TrellisMX), forcing SM-based `dma_set_flag` / `dma_wait_flag` kernels onto `_flag_stream` even though GB202 silicon supports both 32-bit V1 and 64-bit Stream MemOps (`CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS=1`, `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1=1`).
- **Green Context SM Partitioning — Absent on SM120:**
  - `hyperflare-recipes` uses `cuDevSmResourceSplitByCount` and `cuGreenCtxCreate` only in `sm103_expert_mover.py:318` and `test_sm103_gpu_expert_mover_cuda.py:53–73` (SM103 persistent mover).
  - For DeepSeek-V4.1 TrellisMX on SM120, `tp3_policy.py:1025` sets software grid-cap `moe_reserve_sms=2`, which reduces MoE CTA launch count without hardware SM isolation. Concurrent GEMMs and attention kernels can still oversubscribe all 188 SMs and starve `dma_add` / `dma_add3` slab reductions.
  - **Live GB202 silicon verification (`NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`, `sm_120`, `188` SMs, driver `610.57.04`):**
    - `cuDeviceGetDevResource(..., CU_DEV_RESOURCE_TYPE_SM)` reports `smCount=188`, `minSmPartitionSize=8`, `smCoscheduledAlignment=8`.
    - `cuDevSmResourceSplitByCount(1, res, flags=0, minCount=4)` rounds `4` up to `8`, producing `comm=8, compute=180`.
    - `cuDevSmResourceSplitByCount(1, res, flags=1, minCount=4)` (`CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING = 0x1`) produces exact **`comm=4, compute=184`** (`2` TPCs communication + `92` TPCs compute, exact 2-SM TPC alignment), verified via `cuGreenCtxCreate` + `cuGreenCtxGetDevResource` + `cuGreenCtxStreamCreate`.

### 2.3 `prefill_skip_suffix`

- **Policy definition (`tp3_policy.py:160–175`):** `default_trellismx_skip_suffix(chunk_size, world_size)` returns:
  - `(4096, 8192)` for `chunk=8192` at `world_size in (1, 2)`
  - `(3072, 4096)` for `chunk=4096` at `world_size in (1, 2)`
  - `(chunk,)` for `world_size >= 3` and `chunk >= 3072`
  - `None` for `chunk < 3072`
- **Export wiring:** Both `is_trellismx_resident` (`tp3_policy.py:988,1017`) and `is_trellismx_offload` (`tp3_policy.py:1116,1141`) assign `prefill_skip_suffix=tmx_skip_suffix`. `bootstrap.py:3538–3545` passes `policy.prefill.prefill_skip_suffix` to `decoder_prefill.encoder_capacities(...)` and builds encoder-only `prefill` + `terminal_prefill` twins whenever `_has_terminal_prefill_op()` and `weights.config.decoder_start is not None`.
- **Verdict:** **Active** on TrellisMX exports for `prefill_chunk >= 3072` (including the TrellisMX v2 target `prefill_chunk = 8192`).

---

## 3. SM120 PDL Async-Proxy Barrier Audit

### 3.1 Required SM120 PDL Invariants (Fail-Closed Contract)

1. **Async-Proxy TMA Store Drain Before `griddepcontrol.launch_dependents` (`PDL-001`):**
   - Any kernel issuing TMA bulk stores (`cp.async.bulk.global.shared::cta`, `cp.async.bulk.tensor.*.global.shared::cta`, `cp.reduce.async.bulk.global`) must fence the generic-to-async proxy transition (`fence.proxy.async.shared::cta` prior to the TMA store, or `fence.proxy.async`), commit the bulk group (`cp.async.bulk.commit_group`), and drain all in-flight TMA stores (`cp.async.bulk.wait_group 0` or `cp.async.bulk.wait_group.read 0`) **before** issuing `griddepcontrol.launch_dependents`.
   - `griddepcontrol.launch_dependents` signals only generic-proxy visibility of completed thread stores; unwaited TMA async-proxy stores race with dependent grids.
2. **No Producer-Data TMA Load Before `griddepcontrol.wait` (`PDL-002`):**
   - A dependent kernel must not issue TMA bulk loads (`cp.async.bulk.shared::cta.global`, `cp.async.bulk.tensor.*.shared::cta.global`) reading producer-written buffers prior to `griddepcontrol.wait`.
   - Preloading immutable read-only static weights before `griddepcontrol.wait` is legal only when provably disjoint from producer outputs and explicitly annotated for static auditing.
3. **Unconditional `setmaxnreg` in CTA Prologue (`PDL-003`):**
   - `setmaxnreg.inc.sync.aligned.u32` and `setmaxnreg.dec.sync.aligned.u32` must execute unconditionally in the CTA prologue (uniform warpgroup role split) and never conditionally behind a dynamic branch or work-stealing cursor (`atom.global.add` / `claim_task`). Conditional `setmaxnreg` inside a persistent work-stealing loop risks register-file deadlock across warpgroups.
4. **Explicit Inline PTX on `sm_120a` — No `CUTLASS_ENABLE_GDC_FOR_SM100` Reliance (`PDL-004`):**
   - In `fi_main/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/arch/grid_dependency_control.h:37–76`, `cutlass::arch::launch_dependent_grids()` and `wait_on_dependent_grids()` silently compile to **no-ops** if `CUTLASS_ENABLE_GDC_FOR_SM100` or `__CUDA_ARCH_FEAT_SM120_ALL` is undefined, and their `asm volatile` statements omit `::: "memory"`.
   - On `sm_120a`, PDL barriers must emit explicit inline PTX with memory clobber (`asm volatile("griddepcontrol.wait;" ::: "memory");` / `asm volatile("griddepcontrol.launch_dependents;" ::: "memory");`) or CuTe-DSL `cute.arch.griddepcontrol_wait()` / `cute.arch.griddepcontrol_launch_dependents()` with `has_side_effects=True`.
5. **Transitive PDL & Per-Warp `griddepcontrol.wait` Invariant (`PDL-005`):**
   - `griddepcontrol.wait` executing unconditionally in **every dependent consumer warp** (including TMA producer warps, and every middle stage `B` in transitive `A -> B -> C` chains) is the governing PDL safety invariant.
   - `cp.async.bulk.wait_group 0` drains **only** TMA bulk stores committed by the executing thread; an elected-thread or single-warp TMA drain requires a subsequent CTA barrier (`bar.sync` / `__syncthreads()` / `cute.arch.sync_threads()`) before CTA-wide `griddepcontrol.launch_dependents`.
   - In `CEGreenCtxAllReduce`, CUDA-Graph replay safety requires (a) a 2-phase credit/ack + ping-pong epoch protocol with explicit event-fork and event-join (`GraphCaptureForkJoin`) across CE and 4-SM Green Context streams, (b) receiver-VRAM MemOp flag residency verified via `cuPointerGetAttribute` (`CU_MEMORYTYPE_DEVICE`, rejecting host RAM) with `CU_STREAM_WRITE_VALUE_DEFAULT`, and (c) `compute_sm_count = 184` propagation to persistent GEMM grids and `(major, minor, sm_count)` AOT cache keys to avoid 4-CTA second-wave stragglers.

### 3.2 Audited Codebase Sites

| File & Line(s) | Kernel / Routine | PDL Instructions & Barriers Observed | Audit Finding |
| --- | --- | --- | --- |
| `flashinfer (persistent-layer)/.../trellismx_persistent_layer.py:2491–2505, 3307–3326` | `TrellisMXPreFFNMegakernel` | Hoists immutable `peer_ptrs` address setup before `cute.arch.griddepcontrol_wait()` (L2504); uses generic `st_global` (no TMA bulk stores); runs `sync_threads()` + `atom_add_acq_rel_gpu_i32` + `sync_threads()` before `griddepcontrol_launch_dependents()` (L3325). | **PASS** for generic-proxy stores. Caution: final CTA resets workspace counters (`st_global_cg_i32`) *after* `launch_dependents()` (L3327–L3345), safe only because dependent P8 FC1 does not read `_ws_off_pre_ctrl`. |
| `flashinfer (persistent-layer)/.../trellismx_persistent_layer.py:3756–3772, 4136–4155` | `TrellisMXPostFFNMegakernel` | Hoists only immutable `peer_ptrs` address setup before `cute.arch.griddepcontrol_wait()` (L3771); uses generic stores + `sync_threads()` + `atom_add_acq_rel_gpu_i32` + `sync_threads()` before `griddepcontrol_launch_dependents()` (L4154). | **PASS** for generic-proxy stores. |
| `flashinfer (persistent-layer)/.../p8/p8_native_kernel.py` & `flashinfer/.../trellismx_p8_runtime.py` | `P8NativeTPMoE` FC1/FC2 | Zero `griddepcontrol` instructions emitted. | **GAP**: Stage 2 lacks PDL wait/launch; breaks 3-stage overlap between PreFFN and PostFFN. |
| `flashinfer/.../b12x/moe/_shared/kernels/w4a8_compact_projection.py:1260,1422,2136,3239–3267,3303,3630,3647` | W4A8 Compact MoE kernels | Issues `cp.async` preload of static slice-0 weights before `cute.arch.griddepcontrol_wait()` (L3239–L3267); calls `sync_threads()` before `griddepcontrol_launch_dependents()` (L1422). | **PASS** (static weights only before wait; generic stores). |
| `flashinfer/.../b12x/moe/_shared/kernels/dynamic/kernel.py:6682` & `mla/prefill_mg.py:11158` | Dynamic MoE & MLA Prefill | Explicitly notes dominating CTA-prologue `setmaxnreg` requirement (`setmaxnreg.dec(24)` / `setmaxnreg.inc(240)` on warpgroup-128). | **PASS** (unconditional prologue `setmaxnreg`). |
| `hyperflare-recipes/.../sm103_nvfp4_csf_kernel/nvfp4_csf_kernels.cu:794,893–900,952–956,1041` | SM103 NVFP4 CSF kernels | Explicit `asm volatile("griddepcontrol.wait;" ::: "memory")`, `fence.acq_rel.gpu`, and `asm volatile("griddepcontrol.launch_dependents;" ::: "memory")`. Preloads static weight stage 0 before wait (L953), then issues activation `issue_x_stage(0)` after wait (L955). | **PASS** (model pattern for explicit inline PTX with `"memory"` clobber). |
| `flashinfer/include/flashinfer/gemm/fp4_gemm_template_sm120.h:187–188` | CUTLASS FP4 SM120 GEMM runner | Relies on compile-time `CUTLASS_ENABLE_GDC_FOR_SM100` (`gemm.run(stream, nullptr, /*enablePDL=*/true)`). | **FAIL (`PDL-004`)**: Macro-gated GDC silently drops barriers if build flags drift and omits `"memory"` clobber in `grid_dependency_control.h:64,74`. |
| `flashinfer/.../b12x/_lib/dense_gemm/_prefill_128x256.py:2274` | Dense prefill TMA GEMM | Uses `cp.async.bulk.wait_group` for TMA pipeline synchronization; no PDL `launch_dependents`. | **NOTE**: Any future PDL enablement on TMA-storing GEMMs must enforce `cp.async.bulk.wait_group 0` + `fence.proxy.async` before `griddepcontrol.launch_dependents` (verified by `kernels_sm120/pdl_megakernel_audit.py`). |
