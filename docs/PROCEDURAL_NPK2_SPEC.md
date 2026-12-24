# TrellisMX v2 (`procedural NPK 2.0`) Technical Specification

- **Display Name:** `TrellisMX v2 (procedural NPK 2.0)`
- **Schema Version:** `trellismx.v2.procedural-npk2.v3`
- **Machine Codec Label:** `procedural-npk2` (`procedural_utcvq2` in `NVIDIA/hyperflare-inference` declaration schema)
- **Locked Primary Variant:** `utcvq2-direct-u4096` (`bit_mode = "direct"`, `bit_mode_int = 0`)
- **Reference Variant (Non-Primary):** `utcvq2-monokor-u4096` (`bit_mode = "monokor"`, `bit_mode_int = 1`)
- **Canonical Ring Layout:** `trle-v1` (time-reversed little-endian circular bit-ring, `4 rows x 64 K` tile shape)
- **Hash Constants:** `M_CONST = 0x61C86A4D` (`1640524365`), `C_CONST = 0x85EBCA6B` (`2246822507`)
- **Lock Manifest:** [`spec/npk2_lock.json`](../spec/npk2_lock.json) (`SHA-256: e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25`)
- **Target Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`40` layers, `384` routed experts, `46,080` expert matrices, `hidden_size = 5120`, `moe_intermediate_size = 2304`, `top_k = 6`, `vocab_size = 129280`, `engram_layers = [1, 14]`, `kv_source_layers = [2, 8, 14, 20]`, `index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]`, `swiglu_limit = 10.0`)
- **Target Serving Hardware:** `2x NVIDIA RTX PRO 6000 Blackwell` (`SM120` / `GB202`, `96 GiB` each, `TP=2`, `DCP=2`, `100%` VRAM-resident experts, `prefill_chunk = 8192`)
- **Training & Calibration Hardware:** `8x NVIDIA H100 80GB SXM5` (compute donated by Lambda Inc.)

---

## 1. Subsystem Qualification Status

| Subsystem | Status | Verified Artifact / Scope |
|---|---|---|
| `procedural-npk2` (`utcvq2-direct-u4096`, `trle-v1`) codec law & lock | `qualified` | `spec/npk2_lock.json` (`0 / 1,048,576` CPU-vs-SM120 mismatches across `L=16..20`, GF(2) extraction `0` errors) |
| Gate-0 SM120 silicon verification & unit test suite | `qualified` | `14 / 14` Gate-0 checks PASS, `113 / 113` pytest PASS (`docs/GATE0_SM120_SILICON_VERIFICATION.md`) |
| Decoupled 3-matrix PTQ (`46,080` matrices, `2.444994 bpw`) & Step-0 evals | `qualified` | Manifest `120b3542e192795d...`, Allocation `69907818298226a4...`, Equal-11 `2K`/`8K`, OOD-15, LIL yardstick |
| Zero-leakage `124.5M`-token `P_QAD` + sealed evaluation suites | `qualified` | `0` ShareAlike rows retained (`2,338` excluded), `<= 1%` 13-gram overlap across `891,111` eval 13-grams |
| SM120 `b12x` decode/prefill kernels, sidecar epilogue, Flare v3 schema & recipe | `implemented` | `kernels_sm120/`, `flare_integration/` (pending live SM120 Flare `v0.7.8` serving benchmark) |
| Wave-1 continuous QAD (`8K–16K`), Discrete QAD gate, Wave-2 Student-OPD | `in-progress` | Running on Lambda Inc. `8x NVIDIA H100 80GB SXM5` (`results/wave1_live_progress.json`) |
| Post-QAD final evals, `HSM + HSGD` draft alignment, Agentic + BFCL release gate | `pending` | Scheduled immediately after QAD/OPD completion and SM120 Flare package assembly |

---

## 2. `procedural-npk2` (`UTCVQ2-E4M3`) Codec Law

### 2.1 Trellis Geometry and Five-Rate Menu

`procedural NPK 2.0` (`procedural-npk2`) encodes rotated MoE expert weight tiles using closed tail-biting circular trellises with zero uncharged startup bits:

- **Vector dimension per step:** `V = 2` weights per trellis transition.
- **Tile span:** `T = 256` weights = `M = 128` trellis steps arranged in a `4 rows x 64 K` 2D tile (`N4 x K64`), dividing `H = 5120`, `I_tp2 = 1152`, and `I_tp4 = 576` evenly.
- **Constant survivor state count:** `U = 4,096` states (`S_bits = 12`) across all five rates via rate-coupled transition window width `L_r = 12 + k_step`.

| Rate ID | Effective Payload bpw | `k_step` (bits / 2w) | Window `L_r` | States `U = 2^{L_r - k}` | Ring Bits (`128 * k_step`) | Tile Bytes (16 B-aligned) | Informational `default_gain` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r20` | `2.0` | `4` | `16` | `4,096` | `512` | `64 B` | `15.0317` |
| `r25` | `2.5` | `5` | `17` | `4,096` | `640` | `80 B` | `16.1652` |
| `r30` | `3.0` | `6` | `18` | `4,096` | `768` | `96 B` | `17.0393` |
| `r35` | `3.5` | `7` | `19` | `4,096` | `896` | `112 B` | `18.0824` |
| `r40` | `4.0` | `8` | `20` | `4,096` | `1,024` | `128 B` | `18.3260` |

### 2.2 Time-Reversed Little-Endian Circular Bit-Ring (`trle-v1`)

Each closed circular ring of `N_bits = 128 * k_step` bits is stored as `16 / 20 / 24 / 28 / 32` contiguous little-endian `uint32` limbs (`64 / 80 / 96 / 112 / 128 B`), with logical trellis steps indexed in time-reversed order `t' = 127 - t`:

- For step `t' in 0..127`, the `L_r`-bit transition word `w[t'] in [0, 2^{L_r} - 1]` consists of the `L_r` contiguous bits beginning at bit offset `pos = (t' * k_step) mod N_bits`.
- Hardware extraction loads the current `uint32` limb as low word and the next limb as high word and extracts via funnel shift (`shf.r.wrap.b32`, shift amount `pos & 31`), eliminating shift-by-32 wrap hazards. Only the final wrap steps read the low `12` bits of limb `0` (held in a single register across the tile sweep).
- Warp-striped memory layouts match SM120 `m16n8k32` QMMA tiles:
  - **`K128` (`K128 x N64` warp tile):** `n_atoms = 8`, `k_atoms = 4`, `32` warp lanes, `16 B` stripes, guard `N % 64 == 0 and K % 128 == 0` (used for `gate`/`up` at `TP in {1, 2, 4}` and `down` at `TP in {1, 2}`).
  - **`K64` (`K64 x N128` warp tile):** `n_atoms = 16`, `k_atoms = 2`, `32` warp lanes, `16 B` stripes, guard `N % 128 == 0 and K % 64 == 0` (required for `down` at `TP = 4` where `K = 576`, and valid for all `TP in {1, 2}` matrices).

### 2.3 Upper-Half Multiplicative Hash and `PAL_HB16` Half-Binade E4M3 Map

Every `L_r`-bit transition word `w` maps to two signed FP8 E4M3FN bytes `(eb0, eb1)` without lookup-table shared-memory traffic:

```text
h  = (uint32(w) * M_CONST + C_CONST) & 0xFFFFFFFF
u0 = (h >> 16) & 0xFF
u1 = (h >> 24) & 0xFF
```

with `M_CONST = 0x61C86A4D` (`M_CONST != C_CONST`, odd 32-bit multiplier spanning all 20 state bits) and `C_CONST = 0x85EBCA6B`.

The 16-entry half-binade E4M3 palette (`PAL_HB16`, tail reach `3.33 sigma`) packs into four 32-bit SM120 register immediates for `prmt.b32` byte selection:

```text
PAL_HB16 = [0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10,
            0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20]
HB0_LO = 0x08040400   HB0_HI = 0x10100C0C
HB1_LO = 0x18181414   HB1_HI = 0x201C1C18
```

`PAL_HB16` exposes `9` half-binade prefixes (`0x00..0x20`) times `4` mantissa states = `36` non-negative magnitudes (`0x00..0x23`, maximum finite value `E4M3(0x23) = 11/64 = 0.171875`), yielding `71` distinct numerical values (`72` signed E4M3 bytes, `0` reachable NaN encodings).

**Locked Primary Byte Map (`direct`, `bit_mode = 0`, `utcvq2-direct-u4096`):**

```text
hb        = PAL_HB16[(u >> 2) & 0xF]
e4m3_byte = hb | (u & 0x83)
```

Sign polarity for `direct` (`bit_mode = 0`): `u >= 128` (`bit 7 == 1`) maps to negative (`0x80`); `u < 128` (`bit 7 == 0`) maps to positive (`0x00`); `u[5:2]` indexes `PAL_HB16`; `u[1:0]` supplies the 2-bit E4M3 mantissa; `u[6]` is unused.

**Reference Byte Map (`monokor`, `bit_mode = 1`, non-primary):**

```text
sgn       = (~u) & 0x80
mag7      = (127 - u) if (u < 128) else (u - 128)
hb        = PAL_HB16[(mag7 >> 3) & 0xF]
m2        = (mag7 >> 1) & 0x3
e4m3_byte = sgn | hb | m2
```

**Golden Vectors (`M_CONST = 0x61C86A4D`, `C_CONST = 0x85EBCA6B`):**

| Mode | `w` | `h` (`uint32`) | `(eb0, eb1)` |
|---|---:|---|---|
| `direct` (`bit_mode = 0`, locked) | `0` | `0x85EBCA6B` | `(0x9B, 0x85)` |
| `direct` (`bit_mode = 0`, locked) | `1` | `0xE7B434B8` | `(0x9C, 0x97)` |
| `monokor` (`bit_mode = 1`, reference) | `0` | `0x85EBCA6B` | `(0x1D, 0x02)` |
| `monokor` (`bit_mode = 1`, reference) | `1` | `0xE7B434B8` | `(0x12, 0x1B)` |

### 2.4 SM120 Silicon Lock Evidence (`direct` vs. `monokor`)

Measured on `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`sm_120a`, `188` SMs, CUDA `13.2`, `256 MiB` cold GDDR7 working set, `0` `compute-sanitizer` errors) and `131,072` held-out i.i.d. `N(0,1)` weights (`512` closed circular `U=4,096` TRLE tiles):

| Metric | `direct` (`M = 0x61C86A4D`, LOCKED) | `monokor` (`M = 0x61C86A4D`) | Delta (`monokor` vs. `direct`) |
|---|---:|---:|---:|
| Pure decode SM120 SASS ops / 8 weights | **`30`** (`3.75` ops/w) | `36` (`4.50` ops/w) | `+20.0%` instructions |
| Baseline `2.50 bpw` cold GDDR7 (`Tw/s`) | **`5.139`** | `4.877` | `-5.10%` |
| `T=256` `r20` `K128xN64` fused QMMA cold (`Tw/s`) | **`6.422`** | `5.785` | `-9.92%` |
| `T=256` `r20` `K64xN128` fused QMMA cold (`Tw/s`) | **`5.946`** | `5.264` | `-11.47%` |
| `T=256` `r25` `K128xN64` fused QMMA cold (`Tw/s`) | **`5.209`** | `5.176` | `-0.63%` |
| `T=256` `r30` `K128xN64` fused QMMA cold (`Tw/s`) | **`4.384`** | `4.228` | `-3.55%` |
| Uniform 5-rate mix fused QMMA (`µs` / 17.695M expert) | **`3.401 µs`** | `3.562 µs` | `-4.51%` (`+0.161 µs`) |
| Held-out `N(0,1)` SQNR (`r20 / r25 / r30 / r35 / r40`, dB) | `11.645 / 14.548 / 17.444 / 20.282 / 23.139` (mean `17.412`) | `11.672 / 14.571 / 17.486 / 20.339 / 23.150` (mean `17.444`) | `+0.032 dB` mean |

Because saturating `1,650 GB/s` GDDR7 at `r20` (`2.00 bpw`, `27,393 / 46,080` = `59.4%` of allocated matrices) requires `6.60 Tw/s`, `monokor`'s `36`-op SASS floor becomes permanently ALU-bound (`~5.90–6.05 Tw/s` warm ALU vs. `direct`'s `~7.03–7.31 Tw/s`). `direct` with `M_CONST = 0x61C86A4D` saturates GDDR7 while staying within `0.032 dB` of `monokor` and eliminating the `M == C` lookalike.

---

## 3. Scales, Coupled Hadamard Rotations, Allocation, and Sidecars

### 3.1 Gain Absorption and Per-Row FP16 Epilogue Scales (`s0`)

Weight reconstruction obeys the single-scale law:

```text
W_hat_rot[n, k] = s0[n] * E4M3(byte)
```

- Codec `default_gain[r]` is absorbed directly into per-row FP16 `s0[n]` (`s0 > 0`; export rejects zero, subnormal, or non-finite values). Metadata `default_gain` is informational only.
- Inside SM120 QMMA (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`), the weight block scale is pinned to unity (`sfb = 127` / `0x7F7F7F7F`), eliminating per-`K32` CSF UE8M0 scale planes while preserving activation-side MXFP8 scaling (`sfa`).
- Across `40 x 384` experts at `TP=2`, per-row FP16 `s0` occupies `228,065,280 B` (`217.50 MiB/GPU`, `0.006713 bpw` overhead inclusive of replicated `down` row scales).
- All expert pool byte offsets use 64-bit integers (`expert_byte_offsets_i64` of shape `[384, 3]`) to prevent 32-bit offset overflow above `64 GiB` (`77.424 GiB/GPU` resident expert payload).

### 3.2 Coupled Hadamard Rotation and Epilogue Ordering

- **Hidden basis (`H512`):** `5120 = 10 x 512`, applied consistently across all consumers so router logits remain unchanged.
- **Intermediate basis (`H128` for `TP=2`, `H64` for `TP=4`):** At `TP=2`, `I_tp2 = 1152 = 9 x 128` aligns cleanly to `H128`. At `TP=4`, `I_tp4 = 576 = 9 x 64` does not divide `128`, requiring `H64` and `K64`. `H128` is applied strictly online **after** `SwiGLU_cap10` and folded exclusively into `W2`'s K-input (`W2_rot_in = W2 @ H128^T`), never into `W13` output rows.
- **FC1 epilogue order:** `QMMA -> per-row FP16 s0 -> SwiGLU_cap10 -> online H128 -> MXFP8 activation pack`.
- **FC2 epilogue order:** `QMMA -> per-expert FP16 s0 -> top-6 weighted sum -> shared H512^T + down_svh (0.39 MiB) + Rank-64 BF16 residual sidecar`.

### 3.3 Decoupled 3-Matrix Cross-Layer Allocation (`46,080` Units)

Each expert stores three independent rate bytes `(r_gate, r_up, r_down) in {r20, r25, r30, r35, r40}` across `40 x 384 x 3 = 46,080` equal-size matrices (`5120 x 2304 = 11,796,480` weights each). A global cross-layer Lagrangian dynamic-programming solver (`encoder/allocate_3matrix_dp.py`, allocation SHA-256 `69907818298226a4...`) uses Empirical-Bayes-shrunk, cross-fitted per-matrix sensitivities weighted by layer-level routed-expert Fisher KLD (`results/layer_fisher_kld.json`):

- **Target vs. achieved bitrate:** target `2.445 bpw`; achieved payload `2.438281 bpw` + `s0` overhead `0.006713 bpw` = **`2.444994 bpw`** (`2.446981 bpw` effective file bpw including safetensors headers/sidecars; `83,133,394,848 B` = `77.424 GiB/rank`).
- **Rate distribution across `46,080` matrices:** `r20`: `27,393` (`59.45%`), `r25`: `6,596` (`14.31%`), `r30`: `5,548` (`12.04%`), `r35`: `3,472` (`7.53%`), `r40`: `3,071` (`6.66%`).
- **Per-matrix mean bitrate:** `gate = 2.329915 bpw`, `up = 2.356738 bpw`, `down = 2.628190 bpw`.
- **5-bootstrap stability:** mean exact rate agreement `93.72%` (`0.937192`), minimum `90.78%` (`0.907834`), within-one-rate agreement `99.96%` (`0.999553`).
- **40-layer PTQ SQNR:** mean raw SQNR `gate 12.684 dB` / `up 12.840 dB` / `down 14.036 dB`; mean Hessian-weighted H-SQNR `gate 18.819 dB` / `up 17.962 dB` / `down 18.691 dB`; parallel coupled `W2` accepted on `4.59%` of experts (`34.38%` in Layer 0, `30.08%` in Layer 39).

### 3.4 Sub-0.001-bpw Dense and Residual Extensions

- **Per-row FP16 `s0_dense[N]`:** Attached to un-rotated dense MXFP8 MLA and shared-expert matrices (`< 5 MiB` total, `2.66 MiB/GPU` at `TP=2`), fused into epilogue scaling.
- **Rank-64 BF16 Per-Layer Residual Sidecar:** `U_l (V_l^T x_norm)` (`5120 -> 64 -> 5120`), sharded along the rank-64 axis (`25.00 MiB/GPU` across 40 layers at `TP=2`, `0.0008 bpw`) and accumulated strictly prior to MLP TP AllReduce (`pre_allreduce_sharded`).
- **Optional Host-RAM Dual-Trellis Engram v2:** Strictly zero GPU VRAM (`device_bytes == 0`), prefetched asynchronously via draft-token emission slack (`flare_integration/engram_v2_prefetch.py`).

---

## 4. PTQ, QAD, OPD, and Draft-Alignment Pipeline

1. **Viterbi Engine (`encoder/csrc/npk2_viterbi_half2.cu`, `qualified`):** Exact `half2` (`HMNMX2`) CurveTQ circular and windowed fixed-endpoint Viterbi DP. Enforces relative MSE excess `< 1e-4` vs. FP32 (`4.022e-06` measured max), `100%` ring closure, `100%` determinism, and `100%` idempotence `Q(Q(x)) == Q(x)`.
2. **Stage-0 Calibration & 40-Layer PTQ (`encoder/run_8xh100_ptq.py`, `qualified`):** Captures Hessians and ESS-clipped KL-LDLQ gradient importance (`clip <= 8.0x`, `ESS >= 5 x 5120`, cross-seed `rho >= 0.997` across all 40 layers) on `1,048,576` tokens (`P_CAL`), encodes all `46,080` matrices with CurveTQ LDLQ + LLVQ Alg. 3 Hessian-metric `s0` projection + globally shuffled 85/15 held-out-guarded parallel coupled `W2` in `15,981.11 s` (`4.44 h`) on `8x NVIDIA H100 80GB SXM5`.
3. **Wave-1 Continuous QAD (`qad/run_wave1_qad.py`, `in-progress`):** Online teacher (`nvme_cache` / BF16) with tiled Cut Cross-Entropy (`8K–16K` windows) + `HMSE` + `SmoothNucleusTV` + `IndexerAux` (`pos > 1024`), updating `[1, 32]` MXFP8-STE dense carriers, `s0`, `s0_dense`, Rank-64 BF16 sidecar, and norms on `8x H100` EP=8 (`~69.4–70.1 GiB` peak VRAM/GPU).
4. **Discrete Windowed QAD A/B Gate (`qad/run_discrete_qad.py`, `implemented`):** Streams pinned CPU `int8 ΔW` masters with 16-way antithetic Philox `S3R-EC` stochastic rounding, QuEST trust-masked STE, `half2` fixed-endpoint re-Viterbi, and FP32 `tau = 0.05` hysteresis; adopted only if held-out KLD drops `>= 3%` further on both `2K` and `OOD`.
5. **Wave-2 Student-OPD (`qad/run_wave2_opd.py`, `implemented`):** Mixes `20–25%` true student-generated `T=1.0` rollouts (Skew-JSD) with routers (`0.1x` LR), DSA indexer, and Engram projections, gated on `32K` DSA recall `> 0.95` and `< 3 pp` Top-6 router Jaccard drift.
6. **Post-QAD Draft Alignment (`qad/run_draft_align.py`, `pending`):** Trains LocalSpark v4 (`pre_mtp0` `GlobalKVTap`) / MTP-7 with `HSM + HSGD` and step-indexed `MTP-D` (`< 15 MiB`) strictly on disjoint `P_DRAFT` (`4.19M` tokens) at `T=1.0` after final target QAD weights lock.

---

## 5. SM120 Kernel and Flare Integration Invariants (`implemented`)

- **Register and spill bounds:** Decode, Viterbi, and QAD kernels stay `<= 128` GPRs with `0 B` spills and `0` hot-loop `MOV R, UR`. Warpgroup-specialized prefill uses unconditional CTA-prologue `setmaxnreg` (`40` producer / `232` consumer, `168` ptxas GPRs, `0 B` spills, `0 STL/LDL`).
- **Load hints and MMA ordering:** Uses `.L1::no_allocate.L2::cache_hint.v4.u32` (128-bit) and `.L1::no_allocate.L2::evict_first.v8.b32` (256-bit), verified `16/16` `(bid_a, tid_b)` `mxf8f6f4` scale selectors, `has_side_effects=True` / `bar.warp.sync` around fused decode+QMMA, `Uint8`/`Uint32` TMA descriptors, and explicit `cp.async.bulk.wait_group 0` prior to `griddepcontrol.launch_dependents`.
- **Collectives and Green Contexts:** Hardware Copy Engine DMA (`~56 GB/s`) + Stream MemOps + `184+4` SM Green Context partitioning (`188`-SM GB202 via `CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING`).
- **Two-repository routing & AOT preflight:** Core `ignition` v3 schema and `(major, minor, active_sm_count, codec_lock_sha256, ...)` cache keys route to `NVIDIA/hyperflare-inference`; SM120 kernels and custom-op `uint8` scale views route to `local-inference-lab/flashinfer`; DeepSeek-V4.1 `procedural-npk2` recipes and export gates route to `local-inference-lab/hyperflare-recipes` (detailed in `flare_integration/FI_PATCH_PLAN.md`, `flare_integration/HR_EXPORT_WIRING.md`, and `flare_integration/hi_dcp2_mirror_and_verify.md`).
