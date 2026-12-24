# DeepSeek-V4.1-Flash-1214 TrellisMX v2 (`procedural NPK 2.0`) Export Wiring Guide

**Status:** `implemented` (staged in `flare_integration/hr_ds41_npk2_recipe.py` and `flare_integration/preflight_2layer_aot.py`; pending coordinated PR merge)  
**Schema Version:** `trellismx.v2.procedural-npk2.v3`  
**Display Name:** `TrellisMX v2 (procedural NPK 2.0)`  
**Codec Identifiers:** `procedural-npk2` (checkpoint metadata), `procedural_utcvq2` (`NVIDIA/hyperflare-inference` declaration schema), `utcvq2-direct-u4096` (locked variant, `bit_mode = "direct"`, `M_CONST = 0x61C86A4D`, `C_CONST = 0x85EBCA6B`)  
**Target Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`40` layers, `384` routed experts, `H = 5120`, `I_full = 2304`, `I_tp2 = 1152`, `I_tp4 = 576`, `top_k = 6`, `vocab = 129280`, `engram_layers = [1, 14]`, `kv_source_layers = [2, 8, 14, 20]`, `index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]`)  
**Target Serving Topology:** `2× RTX PRO 6000 Blackwell` (`SM120` / `GB202`, `97,288 MiB` usable VRAM per GPU, `TP=2`, `DCP=2`, `prefill_chunk = 8192`, hard zero host experts, `>= 14.5M` pure-VRAM KV tokens)

---

## 1. Repository Ownership and Merge Order

Hyperflare splits serving runtime, model recipes, and GPU kernels across three repositories:

| Repository | Owned TrellisMX v2 Components | Commit & Hook Requirements |
|---|---|---|
| `local-inference-lab/flashinfer` | `b12x` `UTCVQ2-E4M3` lane-local zero-SMEM decode kernels, `mxf8f6f4` `{bid_a, tid_b}` 4-way packed scale selection, `.L1::no_allocate` load hints (`.v4.u32` or paired loads for 80 B `r25` and 112 B `r35` tiles), `has_side_effects=True` / `bar.warp.sync` / balanced `setmaxnreg` prologue across empty-expert paths, `Uint8`/`Uint32` TMA descriptors, PDL `cp.async.bulk.wait_group 0` + consumer `griddepcontrol.wait`, `b12x.moe.persistent` `TrellisMXPostFFNMegakernel` Rank-64 sidecar fusion, `P8NativeTPMoE` NPK2 FP16 `s0` epilogue + `sfb = 127` + 64-bit per-expert byte offsets | Install `.githooks/commit-msg`; permissive Apache-2.0 / MIT licensing only |
| `NVIDIA/hyperflare-inference` | Declaration/registry codec `procedural_utcvq2`, `ignition/preparation/aot.py` and `ignition/preparation/compilation.py` cache keys keyed on `(major, minor, active_sm_count, codec_lock_sha256, tp_size, rate_set, local_shapes, toolchain_version)` rather than marketing GPU names (distinguishing `184`-SM Green Context from `188` physical SMs), `SystemInfo.check_compatibility` mixed identical-silicon check | DCO `Signed-off-by` required; install `.githooks/commit-msg`; read `AGENTS.md`, `docs/design-review.md`, `.agents/skills/repo-prose/SKILL.md` |
| `local-inference-lab/hyperflare-recipes` | DeepSeek-V4.1 `procedural-npk2` loader/resharder, decoupled 3-matrix rate table + 64-bit byte offsets, frozen FP16 `s0` / `s0_dense` / Rank-64 BF16 sidecar loading, LocalSpark v4 `pre_mtp0` `GlobalKVTap` + `MTP-D` adapters, `ds41_trellismx_megakernel.py` wiring, fail-closed integer-byte export gate, 2-layer Engram + KV/Index AOT preflight | Install `.githooks/commit-msg`; read `AGENTS.md`, `docs/design-review.md`, `.agents/skills/repo-prose/SKILL.md`; permissive Apache-2.0 / MIT licensing only |

Required merge sequence:
1. Land `local-inference-lab/flashinfer` `b12x` kernel and persistent megakernel ABI PRs.
2. Land `NVIDIA/hyperflare-inference` `procedural_utcvq2` declaration schema and silicon/codec cache-key PR.
3. Land `local-inference-lab/hyperflare-recipes` DS41 `procedural-npk2` recipe, megakernel wiring, LocalSpark v4 `pre_mtp0` + `MTP-D` draft wiring, and qualification tests.

---

## 2. Exact `hyperflare-recipes` File-by-File Wiring

### 2.1 `hyperflare_recipes/recipes/deepseek41/trellismx.py`

Stage from `flare_integration/hr_ds41_npk2_recipe.py` into `trellismx.py` (or a sibling `trellismx_npk2.py` dispatched by `resolve_trellismx_source`):

- **Sidecar detection and compile-time codec lock:** Recognize `schema_version == "trellismx.v2.procedural-npk2.v3"` and `codec == "procedural-npk2"` in `manifest.json` and safetensors `__metadata__` (`bit_mode`, `M_CONST`, `C_CONST`, `gain[r20..r40]`, `s0_dtype="float16"`, `ring_stride`, `hadamard_i`, `codec_lock_sha256`). Reject any mismatch between checkpoint `codec_lock_sha256` and kernel identity.
- **Decoupled 3-matrix rate table and 64-bit byte offsets:** Load `expert_rates_u8` of shape `[384, 3]` (`r_gate`, `r_up`, `r_down` in `{0, 1, 2, 3, 4}` for `{r20, r25, r30, r35, r40}`, `1,152` allocation units/layer) and rebased 64-bit byte offsets `expert_byte_offsets_i64` of shape `[384, 3]` (`torch.int64`, rebased to `0` per rank so slabs exceeding `4 GiB` never overflow 32-bit offsets). Pass rates and offsets strictly as tensor data — never as Python-value Dynamo guards per layer.
- **Frozen FP16 per-expert epilogue scales (`s0`) without CSF planes:** Replace `w13_scale_csf_*` / `w2_scale_csf_*` / `w13_scale_ue8m0` / `w2_scale_ue8m0` expansion with constant `sfb = 127` inside QMMA (retaining activation-side `sfa`) and frozen FP16 tensors `s0_gate[E, I_local]`, `s0_up[E, I_local]`, `s0_down[E, H]` (`228,065,280 B = 217.50 MiB/GPU` across `40 × 384` experts at `TP=2`). Keep shared `down_svh[H]` (`409,600 B = 0.39 MiB` across 40 layers) separate for `PostFFN`.
- **Hadamard and lane-ring alignment:** Enforce `local_intermediate % ring_stride == 0` AND `local_intermediate % hadamard_i == 0`. `H128` requires `local_intermediate % 128 == 0` (`TP ∈ {1, 2, 3, 6}`); `TP=4` (`I_tp4 = 576 = 9 × 64 = 4.5 × 128`) straddles an `H128` block boundary and therefore requires `H64` (`hadamard_i = 64`) alongside `K64` (`ring_stride = 64`).
- **Independently owned zero-offset rank materialization:** Materialize every rank-sliced tensor through `persistent_copy(slice.contiguous())` inside `layer_transient_scope()` and assert `tensor.storage_offset() == 0`, `tensor.is_contiguous()`, and disjoint `untyped_storage().data_ptr()` across ranks.

### 2.2 `hyperflare_recipes/recipes/deepseek41/recipe.py`

- **Exact integer-byte VRAM & KV ledger (`_inspect_trellismx_replacement`, `DeepSeek41Parameters.validate`):**
  - Routed experts at `2.445 bpw`, `TP=2`: `83,066,974,806 B` (`77.362 GiB/GPU`).
  - Frozen FP16 `s0` epilogue scales at `TP=2`: `228,065,280 B` (`217.50 MiB/GPU`).
  - Decoupled 3-matrix rate table: `46,080 B`; shared `down_svh`: `409,600 B`.
  - `s0_dense` FP16: `4,613,120 B` (`4.40 MiB` full, `< 5 MiB`) / `2,790,400 B` (`2.66 MiB/GPU` at `TP=2`).
  - Rank-64 BF16 residual sidecar: `26,214,400 B` (`25.00 MiB/GPU`) under `pre_allreduce_sharded` at `TP=2`, or `52,428,800 B` (`50.00 MiB/GPU`) under `post_allreduce_replicated`.
  - `FC2` `prefill_chunk=8192` BF16 route materialization scratch: `8192 × 6 × 5120 × 2 = 503,316,480 B` (`480.00 MiB/GPU`), explicitly reserved in `fixed_bytes_per_gpu`.
  - Pure-VRAM `DCP=2` KV capacity gated on `ContinuationPool` (`pool.py` / `config.py:297-299` / `recipe.py:66`) page size `113,920 B / 128 tokens = 890 B/tok` (covering `config.sources = [2, 8, 14, 20]` with `compress_ratios = [2, 2, 2, 1]`; index-source layers `[24, 28, 32, 36]` operate over layer 20 candidate history without separate global `index_page` allocations) plus explicit `dcp_mirror_fraction`, with hypothetical all-8 persistent index-page capacity (`148,736 B / 128 tokens`) reported alongside as an audit sensitivity figure.
- **Hard fail-closed export gate (`ExportGateError`, zero silent offload fallback):** Reject export when:
  - `speculation.mtp_only` is `False`.
  - `tiered_moe_offload.enabled` is `True` (hard failure — zero host experts).
  - `prefill_chunk < 8192`.
  - Pure-VRAM `DCP=2` KV capacity (`ContinuationPool` `113,920 B / 128-token page` adjusted for `dcp_mirror_fraction`) falls below `14,500,000` tokens.
  - `s0_dense >= 5 MiB` total or `MTP-D >= 15 MiB`.
  - Per-rank VA reservation (`DEVICE_POOL + STATE_ROWS + KV_PAGES`) reaches `CoreStorage.RESERVATION_BYTES // 2` (`512 GiB`).
  - Any of the four staging mounts (`extents`, `kc`, `assembly`, `core_cache`) lacks cumulative free space.
- **Manifest parameters (`manifest_parameters`):** Record `deepseek41.npk2_manifest_sha256` and `deepseek41.codec_lock_sha256` under `ParameterScope.TARGET_WEIGHT` and `deepseek41.mtp_d_sha256` under `ParameterScope.DRAFT_WEIGHT`.

### 2.3 `hyperflare_recipes/recipes/deepseek41/weights.py` and `solospec_weights.py`

- **Dense `s0_dense` attachment:** Load per-row FP16 `s0_dense[N]` onto un-rotated dense MXFP8 MLA (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`) and shared-expert (`w1`, `w2`, `w3`) `MXFP8LinearWeight` wrappers so epilogue alpha fuses `s0_dense` without extra memory traffic.
- **Rank-64 BF16 residual sidecar (`ExpertWeights` / `LayerWeights`):** Add `sidecar_u` and `sidecar_v` in BF16 in the unrotated pre-FFN hidden basis `x_norm` to `ExpertWeights` (registered in `@weight_container`):
  - Default `pre_allreduce_sharded`: shard along the rank-64 inner axis (`[H, 32]` and `[32, H]`, `25.00 MiB/GPU` across 40 layers at `TP=2`) via `persistent_copy(slice.contiguous())` and add strictly BEFORE MLP Push-v2 AllReduce.
  - Alternative `post_allreduce_replicated`: replicate full `[H, 64]` and `[64, H]` (`50.00 MiB/GPU`) if applied after AllReduce, avoiding rank hidden-state divergence.
- **LocalSpark v4 `pre_mtp0` `GlobalKVTap`:** Extend `ALLOWED_GLOBAL_KV_TAP_PLACEMENTS` in `solospec_weights.py` from `{"post_mtp2", "pre_mtp2_ffn", "pre_mtp1_ffn"}` to include `"pre_mtp0"`. Add `"mtp.0.global_kv_tap"` and `"model.layers.mtp.0.global_kv_tap"` to `DEFAULT_GLOBAL_KV_TAP_PREFIXES` and infer `"pre_mtp0"` when resolved from `mtp.0`.
- **`MTP-D` step-indexed draft adapters (`DSparkWeights`):** Add optional `mtp_d_adapters` (`a_proj: [7, r, H]`, `b_proj: [7, H, r]` in BF16) to `DSparkWeights` and fail closed if `total_bytes >= 15 * 1024 * 1024`.

### 2.4 `hyperflare_recipes/recipes/deepseek41/dspark.py`

- **`PreparedDraft.__init__`:** Accept `tap_placement == "pre_mtp0"` without requiring `len(weights.draft.layers) >= 2`. Precompute static boolean flags `_tap_is_pre_mtp0`, `_has_global_kv_tap`, `_has_mtp_d`, and `_has_aux_stream` in `__init__` so `run_backbone` never calls `inspect.signature`, `callable()`, or branches on dynamic `stream_handle` integers.
- **`PreparedDraft.run_backbone`:** Execute `self.global_kv_tap` on `incoming` prior to `self.layers[0]` (`mtp.0`) when `self._tap_is_pre_mtp0` is `True`. Apply `self.mtp_d_adapters(hidden, step_indices)` before the final `draft_norm` + `head` projection when `self._has_mtp_d` is `True`.

### 2.5 `hyperflare_recipes/components/ds41_trellismx_megakernel.py` and `b12x` Entrypoints

The 3-stage persistent megakernel in `ds41_trellismx_megakernel.py` wraps:
1. `b12x.moe.persistent.compile_trellismx_pre_ffn` / `launch_trellismx_pre_ffn`
2. `b12x.moe.fused_moe.trellismx_p8_runtime.P8NativeTPMoE.run_routed_fc1_fc2`
3. `b12x.moe.persistent.compile_trellismx_post_ffn` / `launch_trellismx_post_ffn`

Exact NPK2 wiring delta across the 3 stages:
- **Stage 1 (`TrellisMXPreFFNMegakernel`):**
  - Keep existing `invRoPE + wo_a + wo_b + Push-v2 J_XA + mHC + Pre-FFN RMSNorm + Router/TopK + Shared Expert + H512 -> suh -> H128 -> MXFP8` packing.
  - Pass `wo_a_s0_dense`, `wo_b_s0_dense`, `sh_gu_s0_dense`, `sh_dn_s0_dense` into epilogue alpha.
  - Pass all `float8_e8m0fnu` scale tensors (`wo_a_scale_mma`, `wo_b_scale_mma`, `sh_gu_scale_mma`, `sh_dn_scale_mma`, `pm_next_a_smma`) through `_as_uint8_view_if_e8m0(...)` before entering `flare::ds41_trellismx_layer_megakernel`, `flare::ds41_trellismx_layer_post_norm`, and `flare::ds41_trellismx_layer_post_norm_mxfp8`.
- **Stage 2 (`P8NativeTPMoE.run_routed_fc1_fc2`):**
  - Dispatch to the `procedural_utcvq2` (`UTCVQ2-E4M3`) SM120 decode+QMMA kernel when `runtime.codec == "procedural-npk2"`.
  - Bind tensor-data `expert_rates_u8[E, 3]` and 64-bit `expert_byte_offsets_i64[E, 3]`, constant `sfb = 127` in QMMA (with activation `sfa` retained), and frozen FP16 `s0_gate`, `s0_up`, `s0_down`.
  - Enforce exact epilogue ordering:
    - FC1: `QMMA -> per-row s0 -> inverse H128 + signs (complete 128-row N-block CTA ownership) -> swiglu_limit clamp / SwiGLU -> H128 -> activation quantization`.
    - FC2: `QMMA -> per-expert s0 -> expert aggregation -> shared inverse H512`.
  - Keep `has_side_effects=True` / `bar.warp.sync` around fused decode+QMMA, balanced `setmaxnreg` across empty-expert and early-exit paths, `Uint8`/`Uint32` TMA descriptors, and explicit `cp.async.bulk.wait_group 0` before `launch_dependents` paired with consumer `griddepcontrol.wait`.
- **Stage 3 (`TrellisMXPostFFNMegakernel`):**
  - Add optional `sidecar_v` (`[r_local, H]` BF16) and `sidecar_u` (`[H, r_local]` BF16) operands plus unrotated pre-FFN `y_norm_buf` to `compile_trellismx_post_ffn` / `launch_trellismx_post_ffn` and the three `flare::ds41_trellismx_layer_*` custom ops.
  - Under `pre_allreduce_sharded`, accumulate `U_l_local (V_l_local^T x_norm)` directly into `combined_out` alongside `P8CoupledTopKSum (H128 -> svh -> H512)` and `shared_out` strictly BEFORE the Push-v2 MLP AllReduce (`J_XF`).
  - Deduplicate read-only `PreparedAllReduce` `zero_addend` buffers on `runtime` keyed by `(shape, stride, dtype, device)`.

### 2.6 Coordinated `NVIDIA/hyperflare-inference` Cache-Key Fix

In `ignition/preparation/aot.py` (`ForwardCache.__init__`, line 1614 in `hi-v077`) and `ignition/preparation/compilation.py` (line 315 in `hi-v077`):
- Remove `properties.name` and `torch.cuda.get_device_name()` from `key_tail` and the compiled-forward key tuple.
- Key on `(properties.major, properties.minor, effective_sm_count, codec_lock_sha256, tp_size, rate_set, local_shapes, toolchain_version)` where `effective_sm_count` distinguishes `184`-SM Green Context partitions from `188` physical SMs while matching `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` and `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`(12, 0, 188)` or `(12, 0, 184)`).

---

## 3. Mandatory Pre-Export Preflight and Export Invocation

Run the 2-layer synthetic AOT preflight (covering Layer 1 Engram + Layer 2 KV/Index source, all 5 rates `r20..r40`, mixed `(r_gate, r_up, r_down)`, an empty expert, and fresh-process Rank-1 reload with zero recompiles) on an isolated SM120 GPU prior to any full 40-layer export:

```bash
CUDA_VISIBLE_DEVICES=0 "${VENV_PYTHON}" \
  flare_integration/preflight_2layer_aot.py \
  --bit-mode direct \
  --extents-dir "${WORK_DIR}/extents" \
  --kc-dir "${WORK_DIR}/kc" \
  --assembly-dir "${WORK_DIR}/assembly" \
  --core-cache-dir "${WORK_DIR}/core_cache" \
  --json
```

Only after the preflight exits `0` (`TRELLISMX_V2_NPK2_2LAYER_AOT_PREFLIGHT_PASS`), launch the flagship `TP=2` resident `DCP=2` export with `--mtp-only` and `--prefill-chunk 8192`:

```bash
"${VENV_PYTHON}" -m hyperflare_recipes.cli export deepseek-v4.1-flash-1214 \
  --checkpoint "${NPK2_SNAPSHOT_DIR}" \
  --solodspark-checkpoint "${LOCALSPARK_V4_DIR}" \
  --speculative-method solodspark \
  --mtp-only \
  --tensor-parallel 2 \
  --prefill-chunk 8192 \
  --max-concurrency 32 \
  --vocabulary-parallel-sampling \
  --row-shard-prefill \
  --row-shard-attention \
  --kernel-cache "${KC_DIR}" \
  --output "${ASSEMBLY_DIR}/ds41-trellismx-v2-tp2"
```

Verify the resulting package passes the full release gate (agentic tool-call and multi-turn suite plus BFCL with zero server errors) prior to signing or publication.
