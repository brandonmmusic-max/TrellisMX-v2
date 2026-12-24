# `hyperflare-inference` Runtime Specification: Hybrid `DCP=2` Low-Concurrency Mirroring, Marginal-Cost Verify Scheduling, and Draft-Token Engram Prefetch

**Status:** `design-specification` (targets `NVIDIA/hyperflare-inference` `hi-v078` runtime and core `ignition` ABI only; model recipes remain in `local-inference-lab/hyperflare-recipes`).  
**Target Schema:** `trellismx.v2.procedural-npk2.v3` (`procedural-npk2`, `2.445 bpw`, locked `TP=2` with coupled `H128` on `I_tp2 = 1152`, `2× RTX PRO 6000 Blackwell`, `100%` VRAM resident, zero host experts, `>= 14.5M` net pure-VRAM `DCP=2` KV).  
**Reference Source Tree (read-only anchor):** `NVIDIA/hyperflare-inference` (`v0.7.8` runtime tree)

---

## 1. Repository Boundary, Exact Integer-Byte Budget, & AOT Cache Key

All changes in this specification stay strictly within `NVIDIA/hyperflare-inference`:

- **Core Python `ignition/`:** schema validation, AOT cache-key derivation, and VA/VRAM preflight checks (`ignition/declaration.py`, `ignition/registry.py`, `ignition/planning.py`, `ignition/preparation/core_storage.py`, `ignition/components/engram.py`, `ignition/components/ngram_delivery.py`). Zero model recipes or `qualify/` drivers are added.
- **Rust `helios/` and `flare/`:** KV replication mode management, collective-safe speculative verification width scheduling, atomic versioned state commit/rollback, advisory Engram draft-emission prefetching with synchronous miss fallback, and runtime configuration plumbing.

### 1.1 AOT Virtual Address, Exact Integer-Byte VRAM/KV Budget, & `TP=2` Lock

In `ignition/preparation/core_storage.py:60,124,800-828`:
- `CoreStorage.RESERVATION_BYTES = 1 << 40` (`1 TiB` per rank).
- `CoreStorage._device_cursor` starts at `self.DEVICE_BASE + self.RESERVATION_BYTES // 2` (`+512 GiB`).
- Every `device_allocate(..., group=...)` for `DEVICE_POOL`, `STATE_ROWS`, and `KV_PAGES` advances `_device_cursor` and fails with `MemoryError("dynamic storage address range exhausted")` once total dynamic VA reaches `512 GiB`.

`flare_integration/hi_v3_schema.py` enforces the exact integer-byte per-rank budget on `2× RTX PRO 6000 Blackwell` (`97,887 MiB = 102,641,926,144 B` usable VRAM/GPU, locked `TP=2` with `H128` on `I_tp2 = 1152 = 9 × 128`):

| Component (Per GPU Rank at `TP=2`) | Exact Bytes | Binary Size | Rule / Notes |
|---|---:|---:|---|
| Routed expert trellis payloads (`2.4450 bpw`) | `83,066,048,512 B` | `77.361 GiB` | `40 × 384 × 3` decoupled matrices (`17,694,720` w/expert/GPU), zero host experts |
| `s0` FP16 epilogue scales (`s0-fp16-epilogue`) | `228,065,280 B` | `217.500 MiB` | `40 × 384 × (2 × 1152 + 5120) × 2 B` exact; `qmma_sfb = 127` |
| Decoupled 3-matrix rate table metadata | `46,080 B` | `45.0 KiB` | `40 × 384 × 3 B` |
| Optional `s0-dense-fp16` | `4,194,304 B` | `4.000 MiB` | Bounded `<= 5 MiB` (`5,242,880 B`) |
| Optional `rank64-bf16-sidecar` (`PreAllReduceMoE`, sharded) | `26,214,400 B` | `25.000 MiB` | Sharded along inner rank-64 (`32`/GPU), added **before** TP AllReduce |
| Optional `rank64-bf16-sidecar` (`PostFFN`, replicated) | `52,428,800 B` | `50.000 MiB` | Full replication required if added in `PostFFN` **after** TP AllReduce; `PostFFN + sharded` rejected fail-closed |
| Non-MoE backbone + quantized LocalSpark v4 / MTP-7 draft | `6,123,374,304 B` | `5.703 GiB` | `4,923,374,304 B` backbone (`9.85 GB / 2`) + `1,200,000,000 B` MXFP8/NVFP4 draft/GPU |
| `--mtp-only` graphs + operator scratch | `1,610,612,736 B` | `1.500 GiB` | Excludes redundant `spec=off` graph copies |
| Worst-case BF16 FC2 intermediate scratch | `503,316,480 B` | `480.000 MiB` | `8192 × 6 × 5120 × 2 B` reserved by default unless `fc2_scatter_add_fused=True` |
| Live `STATE_ROWS` (`1 + 32 × 8 = 257` rows) | `782,266,880 B` | `746.028 MiB` | `257 × 3,043,840 B` |
| Preparation headroom (`prefill_chunk = 8192`) | `1,610,612,736 B` | `1.500 GiB` | `1 GiB + 4096 × 128 KiB` (`hi-v078/ignition/planning.py:33-36`) |
| Optional `host-dual-trellis-engram-v2` | `0 B` GPU | `0 B` GPU | Host RAM only (`device_bytes == 0`, `device_va_bytes == 0` fail-closed) |
| **Total Fixed VRAM (with replicated `PostFFN` 50 MiB sidecar + 480 MiB FC2 scratch)** | **`93,981,164,032 B`** | **`87.527 GiB`** | Leaves `8,660,762,112 B` (`8.066 GiB`) pure-VRAM KV budget |
| **Paged KV + all 8 `index_source_layers` (`128` local / `256` `DCP=2` tok/page)** | **`148,736 B/page`** | **`145.25 KiB`** | `4` KV sources (`320 × 288 = 92,160 B`) + all `8` index sources (`832 × 68 = 56,576 B`) |
| **Mirrored KV reserve (`C <= 2`, `1,024` mirror pages = `262,144` tok)** | **`152,305,664 B`** | **`145.25 MiB`** | Deducted before checking `14.5M` floor |
| **Net Pure-VRAM `DCP=2` KV Capacity** | **`57,205` net pages** | **`14,644,480` tok** | Strictly `>= 14,500,000` tokens (`14,689,792` tok with `PreAllReduceMoE` 25 MiB sidecar) |
| **Dynamic VA (`DEVICE_POOL + STATE_ROWS + KV_PAGES`)** | **`< 98 GiB`** | **`< 512 GiB` cap** | `DEVICE_POOL = 0 B`, `VA < CoreStorage.RESERVATION_BYTES // 2` |

### 1.2 Hardened AOT Forward/Kernel Cache Key

`AotCacheKey` in `flare_integration/hi_v3_schema.py` keys AOT compiled forwards and kernels on the 8-tuple:

```text
(major, minor, active_sm_count_greenctx, codec_lock_sha256,
 kernel_src_sha256, tp_size, rate_set, cuda_version)
```

This key remains invariant across identical-silicon marketing strings (Max-Q Workstation Edition vs. Workstation Edition) while strictly separating a `184`-SM Green Context compute partition (`184+4` slab AllReduce) from a `188`-SM unpartitioned physical SM120 device, as well as separating distinct codec constants, kernel revisions, TP degrees, active rate subsets, and CUDA toolkits.

---

## 2. Subsystem A: Hybrid `DCP=2` Low-Concurrency Mirroring (`C <= 2`) & Atomic Versioned State

### 2.1 Motivation & Mechanism

Under `DCP=2` on `TP=2`, each logical `256`-token KV superpage stores `128` tokens on rank `0` and `128` tokens on rank `1` (`148,736 B/page/rank` covering the `4` `kv_source_layers` `[2, 8, 14, 20]` and all `8` `index_source_layers` `[2, 8, 14, 20, 24, 28, 32, 36]`). During decode attention, every layer executes a cross-rank PCIe attention log-sum-exp (LSE) reduction across ranks `0` and `1`, imposing a `-13%` single-stream decode tax (`285.0` vs `329.6` tok/s at `C = 1`).

At low concurrency (`C <= 2`), active sessions occupy a small fraction of the `>= 14.5M`-token pure-VRAM KV pool. Mirroring only the active sessions' KV and indexer pages across both TP ranks while `C <= 2` removes the cross-rank attention LSE synchronization from every decode and speculative verify step, recovering `283.2 -> 325.0+` tok/s while automatically reverting to distributed `DCP=2` storage whenever `C > 2` or free VRAM drops below a watermark.

### 2.2 Exact `hi-v078` Anchors & Required Changes

| File (under `hi-v078/`) | Line Anchor | Current Behavior | Required Change |
|---|---:|---|---|
| `helios/src/model/contract.rs` | `538-578` | `CacheContract` stores `page_tokens`, `regions: Vec<HistoryRegion>`, and `page_tables: Vec<PageTableView>`. | Add optional `hybrid_dcp_mirror: Option<HybridDcpMirrorContract>` (`dcp_degree: u8`, `local_page_tokens: usize`, `default_max_concurrency: usize`, `index_source_layers: Vec<u16>`). |
| `helios/src/scheduler.rs` | `170-189`, `906-918`, `1999-2085` | `RequestScheduler` tracks one flat `free_pages: BTreeSet<PageId>` split at `device_pages`. | Add per-request `kv_mode: KvReplicationMode` (`MirroredLocal` vs `DistributedDcp2`), monotonic `state_epoch: StateEpoch(u64)`, `mirror_min_free_device_pages: usize`, and `mirror_max_concurrency: usize` (default `2`). |
| `helios/src/scheduler/cache_memory.rs` | `64-171`, `206-262` | `SnapshotQuotePool` quotes snapshot backing pages against `writable_page_limit()`. | Deduct `mirrored_kv_reserve_pages` while `C <= 2`; cold prefix-cache checkpoints always commit as `DistributedDcp2` so idle checkpoints never consume mirror capacity. |
| `helios/src/model/packing.rs` | `698-716` | Packs `ValueSource::PageTable` entries from `live.pages()` using `page_tables[view].page_offset`. | Pack full local page tables (`128` tok/page, both halves per `256`-tok superpage) when `dcp_mirrored == true`, and standard `DCP=2` superpage IDs when `dcp_mirrored == false`, tagged with `state_epoch`. |
| `helios/src/scheduler/cost.rs` | `52-67`, `186-261` | `cost::Key` keys graph timings on `(drafts, kind, batch, tokens, prefill, packed)`. | Add `mirrored: bool` to `cost::Key` (and `GraphDescriptor`) so `MirroredLocal` and `DistributedDcp2` graphs maintain disjoint timing windows in `enforce_monotonic_durations`. |
| `helios/src/execution/kv_migration.rs` | `89-208`, `216-392` | `KvMigrationWorker` runs 8 MiB `KV_MIGRATION_QUANTUM_BYTES` copies under `CopyEngineGate`. | Add `KvMigrationOp::MirrorSync` copying the missing 128-token half-page (both latent KV and all 8 `index_source_layers` planes) into each rank's paired mirror slot on background `DistributedDcp2 -> MirroredLocal` promotion. |
| `helios/src/runtime_core/cache_memory.rs` | `4200-4526` | `plan_multi_rank_shared_caches` maps replicated host-VMM chunks `PROT_READWRITE` on rank 0 and `PROT_READ` on peers. | Keep `MirroredLocal` pages strictly inside device VRAM (`page_id < device_pages`); demote to `DistributedDcp2` before any host-VMM spill. |
| `flare/src/runtime_settings.rs` | `15-175` | `RuntimeSettings` maps overrides onto `LoadOptions`. | Add `hybrid_dcp_mirror_max_concurrency: Option<usize>` (validated `0..=4`, default `Some(2)` for `DCP=2`). |

### 2.3 Atomic Versioned Commit & Rollback Across Mirror KV, All 8 Indexer Layers, and Engram History

Every speculative verification commit, rejection truncation, mode switch (`MirroredLocal <-> DistributedDcp2`), or preemption/error rollback executes as **ONE atomic versioned transition** keyed by `StateEpoch(u64)` bound to the execution `Fence`:

1. **Single Transaction Record (`VersionedStateDelta`):**
   - `epoch: StateEpoch` (strictly monotonic per request)
   - `committed_tokens: u64` (authoritative sequence length after accepted drafts)
   - `kv_mirror_delta`: page-table mapping + replication mode (`MirroredLocal` / `DistributedDcp2`) across all `4` `kv_source_layers` (`[2, 8, 14, 20]`)
   - `indexer_delta`: committed record counts and sparse top-K page/block state across **all `8` `index_source_layers`** (`[2, 8, 14, 20, 24, 28, 32, 36]`)
   - `engram_history_delta`: committed 3-token rolling suffix (`engram_history[3]`) feeding n-gram hashing for `engram_layers = [1, 14]` (and optional `host-dual-trellis-engram-v2`)
2. **Atomic Commit Rule:** On `complete_packed_round_with_survival` (`helios/src/server/runtime.rs:5170`), `RequestScheduler` validates that all three components advance to `epoch + 1` together before exposing the new `committed_tokens` to the next round's packing (`helios/src/model/packing.rs`).
3. **Atomic Rollback Rule:** On draft rejection (partial acceptance `a < k`), cancellation, or mid-flight migration abort (`abort_kv_migration` at `helios/src/scheduler.rs:2360`), all three components—KV mirror page tables, all `8` `index_source_layers` states, and `engram_history[3]`—roll back to the exact last committed `StateEpoch` in one lock-step operation. No step can ever observe a committed KV token with stale indexer state or mismatched Engram rolling history.
4. **Zero-Copy Demotion (`C: 2 -> 3`):** Rank `0` retains `p_even` and releases `p_odd`; Rank `1` retains `p_odd` and releases `p_even` (across all `4` KV + `8` indexer planes) at the atomic `StateEpoch` boundary. Zero bytes are copied; freed partner pages return immediately to `free_pages` (`helios/src/scheduler.rs:2022`).

---

## 3. Subsystem B: Collective-Safe, Unbiased Marginal-Cost Verification Length Scheduling (`k ∈ [1..7]`)

### 3.1 Collective Deadlock & Unbiased `T > 0` Sampling Invariants

Two hard runtime invariants govern dynamic verification length `k`:

1. **Rank-0 Single-Agreed Broadcast Across TP Ranks (Collective Deadlock Guard):**
   - TP ranks execute collective AllReduces inside every transformer layer. If rank `0` and rank `1` ever picked different verify widths `k_0 != k_1` (or different `mirrored` flags), their CUDA graphs would mismatch collective payload sizes or launch counts and deadlock immediately.
   - Therefore, **only rank `0`** (`RequestScheduler` inside `ThreadedExecutor` / `TensorParallelExecutor`, `helios/src/execution/threaded/protocol.rs` and `helios/src/execution/parallel/wire.rs`) selects `(graph_index, agreed_k, mirrored, state_epoch)` strictly from the intersection of **AOT-compiled graph buckets** (`aot_compiled_k_buckets ⊆ [1..7]`), and broadcasts that single immutable decision to all peer ranks before graph launch. Peer ranks never compute `k` locally and assert `agreed_k ∈ aot_compiled_k_buckets` before launching `graph_index`.
2. **Pre-Sampling Decision Only (Unbiased `T > 0` Sampling Guard):**
   - For any stochastic sampling (`temperature > 0.0`), dropping or truncating a drafted token after inspecting its own sampled value or draft-logit confidence alters the proposal distribution $q(x_t \mid x_{<t})$ in a way not accounted for by standard speculative rejection sampling $\min(1, p(x_t)/q(x_t))$, introducing systematic sampling bias.
   - Therefore, marginal-cost scheduling MUST choose `k` **strictly BEFORE draft sampling / verification** using exclusively prior-round statistics: the request's historical `AcceptanceProfile` (`helios/src/scheduler/speculation.rs:93-188`), active cohort concurrency `C`, context bin (`<64K` vs `>=64K`), and retained `CostTable` latencies (`ms_per_new_expert_row`). Post-draft token-conditioned truncation is forbidden whenever `temperature > 0.0`.

### 3.2 Two-Regime MoE Cost Physics & Marginal Optimality Rule

For `E = 384, top_k = 6`, moving from verify width `k - 1` to `k` (`R = C * (k + 1)` total verification tokens) activates:

$$\Delta E_{\text{new}}(C, k) = E \cdot \left[\left(1 - \frac{\text{top\_k}}{E}\right)^{C k} - \left(1 - \frac{\text{top\_k}}{E}\right)^{C(k+1)}\right]$$

additional distinct experts per layer. This creates two distinct operating regimes across concurrency:
- **Unsaturated expert-bandwidth regime (`C = 1..8`):** At `C = 1`, fixed launch and dense latency dominate so `k* = 2..5` recovers strong speculative speedup. As `C` grows to `2..8`, each additional verification token multiplies newly activated distinct experts (`Delta E_new` reaches `20..40` experts/layer), causing static `k = 7` to trail the marginal-cost optimum (`k* = 1..3`) by `15%–55%`.
- **Expert-saturation regime (`C = 16..32`):** Once `C * (k + 1)` already activates `> 90%` of the `384` routed experts, `Delta E_new` collapses toward `4..15` experts/layer; marginal bandwidth cost flattens and high acceptance rates (`p >= 0.75`) profitably re-expand `k*` toward `5..7` while moderate acceptance rates (`p = 0.60..0.70`) remain tightly capped at `k* = 1..5`.

A fixed `k = 7` or heuristic monotonic `k(C)` schedule misses one of these two regimes; evaluating the exact pre-sampling marginal-cost ratio across AOT-compiled buckets $k \in \mathcal{K}_{\text{AOT}} \subseteq \{1,\dots,7\}$:

$$\frac{\Delta G(k)}{\Delta T(C, k)} > \frac{E_{\text{tok}}(k_{\text{prev}})}{T(C, k_{\text{prev}})}$$

tracks the global optimum across both regimes (`0 / 36` mismatches vs. exhaustive `argmax` in `flare_integration/hi_marginal_verify_sim.py`).

### 3.3 Exact `hi-v078` Anchors & Required Changes

| File (under `hi-v078/`) | Line Anchor | Current Behavior | Required Change |
|---|---:|---|---|
| `helios/src/scheduler/cost.rs` | `52-76`, `186-261`, `2367-2470` | Stores rolling per-`Key` `nanos` across shallow/deep bins; enforces monotonic durations via `enforce_monotonic_durations`. | Add `MarginalExpertRowCost` table per `(spec_bin, batch_bucket, mirrored)` tracking online `ms_per_new_expert_row` fitted from adjacent measured AOT widths inside `refresh_packed_durations` (`cost.rs:2367`). |
| `helios/src/scheduler/speculation.rs` | `93-188` | `AcceptanceProfile::curve(generated, optimistic)` computes cumulative prefix survival from prior rounds. | Expose pre-sampling `marginal_survival(depth, generated)` strictly from prior committed rounds (`rounds > 0` or population prior), never ingesting current-round unverified draft tokens. |
| `helios/src/scheduler/rounds.rs` | `1146-1467` | Evaluates every captured `(batch, width)` candidate in `packed_round_candidates_with_curves`. | Restrict candidate widths strictly to `self.aot_compiled_k_buckets`; gate deep widths via pre-sampling `marginal_verify_gate(shape, cohort_mask, curve, &self.costs)` and disable post-draft confidence truncation whenever any lane has `temperature > 0.0`. |
| `helios/src/scheduler/policy.rs` | `47-157`, `1083-1200`, `4280-4302` | `PolicyConfig` controls `adaptive_verification_alpha`. | Add `marginal_verify_cost: bool`, `marginal_verify_hysteresis: f64` (default `0.02`), and `strict_presampling_k_for_stochastic: bool` (default `true`). |
| `helios/src/execution/threaded/protocol.rs` & `helios/src/execution/parallel/wire.rs` | step dispatch frame | Broadcasts `graph_index` and upload slices from rank 0 to peer ranks. | Include `(agreed_k: u8, dcp_mirrored: bool, state_epoch: u64)` in the rank-0 step dispatch frame; peer ranks validate against their local AOT catalog before launch, guaranteeing collective lockstep. |
| `helios/src/server/runtime.rs` | `5169-5244` | Calls `complete_packed_round_with_survival` and `metrics.speculative_completed(...)`. | Commit atomic `StateEpoch` delta and emit `flare_speculative_marginal_ms_per_expert_row` and `flare_speculative_selected_verify_k` metrics. |

---

## 4. Subsystem C: Advisory Draft-Token Engram Prefetch with Synchronous Miss Fallback (`engram_layers = [1, 14]`)

### 4.1 Strictly Advisory Prefetch & Synchronous Miss Path

Draft-token Engram prefetch MUST NEVER become a correctness dependency:
1. **Advisory-Only Warming:** Draft-emitted hash IDs published at the end of round `N` (`publish_draft_prefetch` -> `AdvisoryMailbox`) warm **only** the host-side row cache (`helios/src/engram/cache.rs`). They never mutate `engram_history`, never bypass foreground hashing, and never signal `engram_{1,14}_ready`.
2. **Authoritative Foreground Path + Synchronous Miss Fallback:** At round `N + 1` launch (`helios/src/execution/transport.rs:2114-2118`), `Transfers::enqueue` (`helios/src/engram.rs:3526-3632`) always computes authoritative row IDs from the committed `StateEpoch` token history (`engram_history[3]`) and current round tokens.
   - Rows already warmed by draft prefetch hit host RAM cache immediately (zero disk I/O, sub-microsecond staging).
   - Any row that missed prefetch (rejected draft, newly admitted request, evicted cache line, or truncated `k`) executes the existing synchronous host-RAM / direct-I/O `DiskReader::gather` fallback path inside `run_multi_lane_worker` before `transfer.stream.record_borrowed(transfer.event)` (`helios/src/engram.rs:3628`) signals `engram_1_ready` / `engram_14_ready`.
   - Disk errors during advisory warming are counted in `prefetch_errors_total` (`helios/src/engram.rs:281-285`) and ignored; real foreground misses still surface storage errors fail-closed.

### 4.2 Exact `hi-v078` Anchors & Required Changes

| File (under `hi-v078/`) | Line Anchor | Current Behavior | Required Change |
|---|---:|---|---|
| `ignition/components/engram.py` | `419-521` | `PreparedEngramRequests.publish_lookahead` hashes prompt lookahead windows into `mailbox`. | Add `PreparedEngramRequests.publish_draft_prefetch(draft_token_ids, starts, committed_history, counts, live_rows, mailbox)` invoked in the speculative graph's draft-emit epilogue for both Layer 1 and Layer 14. |
| `helios/src/runtime_core/engram.rs` | `255-285` | Validates `prefetch_buffer` per table. | Preserve `prefetch_buffer`; add `prefetch_kind: wire::engram_table::PrefetchKind` (`PromptLookahead = 0`, `DraftEmit = 1`, `Both = 2`) and order warming by ascending `table.layer` (Layer 1 before Layer 14). |
| `helios/src/engram.rs` | `879-907`, `1176-1262` | `WarmAccumulator::should_abort_for_held` aborts all warming on any held decode job. | Tag warm batches with `WarmPriority::{DraftSpeculative, PrefillLookahead}`. Abort only `PrefillLookahead` on newer decode arrival; retain `DraftSpeculative` for `job.sequence == self.current_sequence + 1`. |
| `helios/src/engram.rs` | `2158-2215` | `run_multi_lane_worker` reads `AdvisoryMailbox` only after foreground `finish_gather`. | Poll `draft_mailboxes` non-blockingly at the top of `run_multi_lane_worker` (`engram.rs:2183`), waking via `wait_published_u64` (`engram.rs:1132`) on `MWAITX`/`UMWAIT`/`WFET` immediately when the GPU draft head executes `tl.atomic_xchg(..., sem="release", scope="sys")` (`ignition/components/ngram_delivery.py:33`). |
| `helios/src/engram.rs` | `3366-3632` | `Transfers::enqueue` stages rows into the 2-frame `STAGING_FRAMES` ring and signals `transfer.event`. | Prioritize Layer 1 (`engram_1`) warming ahead of Layer 14 (`engram_14`) and optional `host-dual-trellis-engram-v2` (which enjoy `13` full transformer layers of compute slack between Layer 1 and Layer 14), keeping the synchronous miss path intact before signaling `ready_event`. |

### 4.3 Slack Timeline for Layer 1 and Layer 14

```text
Round N (Speculative Verify + MTP-7 Draft Emit, StateEpoch E):
  [Layers 0..39] -> [MTP-7 Draft Head emits k draft tokens]
                         |
                         +-> publish_draft_prefetch(L1, L14)  [advisory sys-scope release store]
                         |      |
  [D2H completion copy]  |      +-> Host Engram worker warms L1 rows into RAM cache (priority 0)
  [Atomic commit E->E+1] |          then warms L14 / dual-trellis-v2 rows (priority 1)
  [Rank-0 broadcasts k*] |          (strictly pre-sampling, restricted to AOT k buckets)
                         v
Round N+1 (Speculative Verify, StateEpoch E+1):
  [inputs_ready -> Transfers::enqueue]
  [Layer 0]  --- Authoritative L1 hash IDs hit warmed RAM cache (or sync miss fallback)
  [Layer 1]  --- wait_for_readiness(engram_1_ready): ZERO STALL on hit; exact on miss
  [Layers 2..13] (13 full MoE transformer layers of compute slack, ~1.5-4.5 ms)
                 --- Authoritative L14 (+ optional host-dual-trellis-engram-v2) gather & H2D staging completes
  [Layer 14] --- wait_for_readiness(engram_14_ready): ZERO STALL on hit; exact on miss
```

---

## 5. Verification & Preflight Checklist (AOT Export Invariants)

1. Run `pytest tests/test_hi_v3_schema.py` to validate:
   - Schema invariants, explicit `TP=2` (`H128` on `I_tp2 = 1152`) lock, exact `217.5 MiB` `s0` FP16, `25.0 MiB` (`PreAllReduceMoE`) vs `50.0 MiB` (`PostFFN`) Rank-64 sidecar placement enforcement, `480.0 MiB` default BF16 FC2 scratch reservation, all `8` `index_source_layers` (`148,736 B/page`) + mirrored KV reserve in the `14.5M` KV floor, fail-closed zero-host-expert rejection, and exact `512 GiB` VA cap boundary.
   - `AotCacheKey` separation between `184`-SM Green Context (`184+4` slab AR) and `188`-SM physical SM120 device.
   - Collective-safe `aot_compiled_k_buckets` restriction, pre-sampling-only `T > 0` contract, and marginal-verify optimality across all `C x p` cells.
2. Run a 2-layer multi-rank (`TP=2`, mixed Max-Q + Workstation `SM120`) AOT compile, serialize, and load preflight verifying zero-offset rank slices, static TorchDynamo guards, `uint8` views for mutable custom ops, and `AotCacheKey` parity across identical-silicon cards under `184`-SM Green Context.
3. Run `cargo test -p flare-helios` covering rank-0 `agreed_k` broadcast lockstep, atomic `StateEpoch` rollback across KV + all 8 indexer layers + Engram history, zero-copy `MirroredLocal -> DistributedDcp2` demotion, and advisory-prefetch synchronous miss fallback.
4. Pass the full serving release gate (`agentic-tml.sh` + `BFCL`, zero server errors) before packaging.
