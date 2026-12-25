# TrellisMX v2 (`procedural NPK 2.0`): Technical Notes on Encoding, Quantization, OPD/QAD, and Two-Yardstick Measurement

**Author:** Brandon M. Music (Local Inference Lab)  
**Target Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`40` layers, `384` routed experts, `46,080` expert matrices, `H = 5120`, `I = 2304`, `top_k = 6`, `vocab_size = 129,280`)  
**Target Serving Hardware:** `2x NVIDIA RTX PRO 6000 Blackwell` (`SM120` / `GB202`, `96 GiB` each, `TP=2` / `DCP=2`, `100%` VRAM-resident experts)  
**Calibration & Training Hardware:** `8x NVIDIA H100 80GB SXM5` (compute generously donated by **Lambda Inc.**)  
**Locked Codec Spec:** `trellismx.v2.procedural-npk2.v3` / `procedural-npk2` / `utcvq2-direct-u4096` / `trle-v1` (`spec/npk2_lock.json`, SHA-256 `e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25`)  
**Pipeline Completion Snapshot:** `2026-12-25 02:32 UTC` — All 8 / 8 `8x H100` stages **COMPLETE** (Wave-1 `120 / 120` steps `P_VAL = 0.057105`, Step-5a Discrete Diagnostic `KEEP_CONTINUOUS_ONLY`, Wave-2 Student-OPD `24 / 24` steps `all_passed = True`, Draft Align `500 / 500` steps `6.699 MiB`, Final Post-QAD Zero-Floor & LIL-Yardstick Evals **QUALIFIED**: Equal-11 `2K 0.05804` `-17.60%` / `8K 0.05163` `-17.16%` / OOD-15 `0.07726` `-15.29%` / `LongCtx-32K 0.10616`; LIL Top-128 `2K 0.12132` / `8K 0.09224` / `OOD-15 0.03989`, vs Native FLARE `8K 0.08463`)

### Public Artifacts & Live Links

- **Code, Codec Spec, Kernels & Raw JSON Results:** [github.com/brandonmmusic-max/TrellisMX-v2](https://github.com/brandonmmusic-max/TrellisMX-v2)
- **Live Continuously Updating Training & Forecast Dashboard:** [trellismx.ngrok.app](https://trellismx.ngrok.app)
- **Public Zero-ShareAlike OPD / QAD & Sealed Eval Dataset (`124.5M` `P_QAD` + splits):** [huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset)
- **Hugging Face Flare Model Card (weights held until QAD + live SM120 release gate pass):** [huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare)

---

## 1. Executive Summary & Architectural Positioning

These notes document the exact design changes implemented in **TrellisMX v2 (`procedural NPK 2.0`)**, the technical reasoning behind each change, and the measured evidence collected across SM120 silicon, 40-layer PTQ, and live `8x H100` QAD. The goal is to share an apples-to-apples engineering breakdown with Martin (`festr` / `voipmonitor`) and Derek (`drock` / `eidonix-ai/bvt`) — including where the architecture gains headroom, where it currently trails, and where ideas across `procedural-npk2`, `BVT v3.2`, and `BVT v3.3 PAIR8K` converge.

At a high level, `TrellisMX v2` makes six linked architectural changes over earlier LUT-based or per-`K32` block-scaled trellis quants:

1. **Zero-SMEM Procedural E4M3 Register Decode (`utcvq2-direct-u4096`, `trle-v1`, `qualified`):** Replaces shared-memory lookup tables and dual-plane `e2m1` packing with closed tail-biting circular bit-rings (`T = 256` weights, `V = 2`, constant `U = 4,096` states across `r20..r40` via `L_r = 16..20` bits) decoded directly into SM120 `E4M3 x E4M3` QMMA operands via an upper-half multiplicative hash (`M = 0x61C86A4D`, `C = 0x85EBCA6B`) and a 4-register `PAL_HB16` `prmt.b32` map (`30` pure-decode SASS ops / `8` weights, `0 B` SMEM, `0` reachable NaNs, `5.197 Tw/s` / `1,624.2 GB/s` cold GDDR7 at `r25`).
2. **Unity QMMA Weight Scales (`sfb = 127`) + Per-Row FP16 `s0` + Coupled `H512` / `H128` Rotations (`qualified`):** Drops per-`K32` UE8M0 weight scale planes entirely (`sfb = 0x7F7F7F7F`, activation `sfa` retained), absorbs codec gain directly into per-row FP16 epilogue scales `s0` (`217.50 MiB/GPU`, `0.006713 bpw` overhead), and applies `H128` strictly online after `SwiGLU_cap10` folded exclusively into `W2`.
3. **46,080-Matrix Decoupled Cross-Layer Lagrangian DP MCKP + `half2` CurveTQ PTQ (`qualified`):** Allocates `(r_gate, r_up, r_down)` independently across all `40 x 384 x 3 = 46,080` expert matrices using Empirical-Bayes-shrunk sensitivities and routed-expert Fisher KLD layer weights (`2.444994 bpw` achieved, `77.424 GiB/GPU`, `14.644M` projected pure-VRAM `DCP=2` KV tokens), encoded with exact `half2` (`HMNMX2`) CurveTQ Viterbi (`4.022e-06` max rel MSE vs. FP32), ESS-clipped KL-LDLQ, LLVQ Alg. 3 Hessian `s0` projection, and 85/15 held-out-guarded Parallel Coupled `W2`.
4. **Zero-Leakage, Zero-ShareAlike `124.52M`-Token `55/45` OPD/QAD Corpus (`qualified`):** Replaces single-source raw or rollout-only training mixes with `55%` on-policy `DeepSeek-V4.1-Flash-1214` `T=1.0` rollouts + `45%` clean raw Equal-11 domains (`75%` `2K–4K` + `25%` `8K–16K`), union-find turn deduplicated, `<= 1%` 13-gram decontaminated against `891,111` sealed evaluation 13-grams, and stripped of all `2,338` ShareAlike rows (`0` retained).
5. **Stabilized Orthogonal QAD + Deterministic 6-Slot MoE Scatter + Gated Discrete & Wave-2 Student-OPD Stages (`qualified`):** Isolates orthogonal trainable groups in Wave-1 (dense `[1, 32]` MXFP8-STE carriers + per-expert `s0`, freezing collinear `s0_dense`, zero-init sidecar, and BF16-STE rounding-lottery norms), fixes CUDA `index_add_` FP32 atomic non-determinism across Top-6 experts via collision-free 6-slot scattering (`0.0` resume diff), closes Step-5a `int8 dW` discrete QAD cleanly as `KEEP_CONTINUOUS_ONLY` after 6 diagnostic steps showed `100%` 4-step flip reversal, and completes 24-step Wave-2 Student-OPD (`--aux-bias-gamma 0.0`, `S <= 4096` differentiable indexer bound, `all_passed = True`) plus 500-step `HSM + HSGD` / `MTP-D` draft alignment.
6. **Honest Two-Yardstick Zero-Floor + LIL-Pack Measurement (`qualified`):** Reports every checkpoint simultaneously on sealed zero-floor `Equal-11 2K/8K` + `OOD-15` (exact `1/11` and `1/15` domain weights, `0.000000` teacher self-check) AND on the exact LIL packs (`ref_1214_eval_pack.pt`, `ood_raw_text_15doc_pack.pt`) across all four reference lanes (`same-engine full-vocab`, `same-engine Top-128`, `vs Packed B200`, `vs Native Flare TP4`), strictly separating Step-0 PTQ from Post-QAD and never ranking `OOD-15` against `OOD-16`.

### Subsystem Status Summary

| Subsystem | Status | Key Verified Evidence |
|---|---|---|
| `procedural-npk2` codec law, `half2` Viterbi & SM120 Gate-0 silicon | `qualified` | `14 / 14` Gate-0 checks PASS (`0 / 1,048,576` mismatches across `L=16..20`, `5.197 Tw/s` / `1,624.2 GB/s` cold GDDR7 `r25`, `<= 128` GPR decode, `0 B` spills, `0` memcheck errors); `113 / 113` pytest PASS |
| Zero-leakage `124.5M` `P_QAD` + sealed eval suites | `qualified` | `124,518,400` `P_QAD` tokens (`55/45`), `0` ShareAlike rows (`2,338` excluded), `0.0%` 13-gram overlap across `891,111` sealed eval 13-grams |
| 40-layer Step-0 PTQ (`2.444994 bpw`) & Two-Yardstick evals | `qualified` | `46,080` matrices (`77.424 GiB/GPU`); Equal-11 `2K 0.07043` / `8K 0.06232` / `OOD-15 0.09120`; LIL same-engine Top-128 `2K 0.13333` / `8K 0.10870` / `OOD-15 0.04574` |
| SM120 `b12x` decode/prefill kernels, CE DMA / Green Contexts, Flare v3 wiring | `implemented` | Verified on isolated SM120 GPU (`0.000e+00` GEMM err, `184+4` SM partition); live `2x` SM120 Flare `v0.7.8` serving integration pending |
| `8x H100` Wave-1 Continuous QAD (`120` steps) | `qualified` | Completed `120 / 120` steps (`69.62 GiB/GPU`); 64-window `P_VAL` **`0.065062 -> 0.060089` (Step 20, `-7.64%`, `z = +5.339`) `-> 0.057105` (Step 120, `-12.23%` cumulative, `z = +2.938` vs. Step 20)**, `0.0` reload diff, `all_passed = True` |
| Step-5a `543.6B` Discrete QAD Diagnostic (`6` steps) | `qualified` | Closed cleanly as **`KEEP_CONTINUOUS_ONLY`**: `3,561` tiles flipped (`0.0004%..0.0017%` per step) with `100%` 4-step flip reversal on Steps `4..6`; Wave-1 Step-120 continuous checkpoint retained |
| Wave-2 Student-OPD (`24` steps, Skew-JSD) | `qualified` | Completed `24 / 24` steps (`--aux-bias-gamma 0.0`, `S <= 4096` indexer bound, `15–16 / 16` live `T=1.0` rollouts accepted per OPD step); `all_passed = True`, `ep8_max_over_mean = 1.899x`, `recall_32k = 0.8983`, `kld_32k = 0.1241`, manifest `c16d6220a1a8224b...` |
| Post-QAD Final Two-Yardstick Evaluations | `qualified` | Zero-Floor (`929,620` pos): Equal-11 `2K` **`0.05804`** (`-17.60%`), `8K` **`0.05163`** (`-17.16%`), OOD-15 `2K` **`0.07726`** (`-15.29%`), `LongCtx-32K` **`0.10616`**; LIL Top-128: `2K` **`0.12132`** (`-9.01%`), `8K` **`0.09224`** (`-15.14%`), `OOD-15` **`0.03989`** (`-12.79%`); vs Native FLARE `8K` **`0.08463`** |
| Post-QAD `HSM + HSGD` / `MTP-D` Draft Alignment (`500` steps) | `implemented` | Exported cryptographically bound `6.699 MiB` adapter bank (`< 15 MiB` budget) on disjoint `P_DRAFT`; standalone LoRA-only stub logs `E[tau] = 1.345` analytical / `1.338` MC (native MTP layer attached in SM120 Flare integration) |
| Live SM120 Flare `v0.7.8` Serving & Release Gate | `pending` | Live `2x RTX PRO 6000 Blackwell` `TP=2 / DCP=2` throughput plus Agentic multi-turn/tool-call and BFCL v4 release gate (`0` server errors) required before publishing `gb202` |

---

## 2. Codec & Encoding Changes (`procedural NPK 2.0`)

### 2.1 Why Move to Single-Plane `E4M3 x E4M3` with Zero-SMEM Procedural Register Decode

Both `TrellisMX v2` (`procedural-npk2`) and LIL's `BVT v3.3 PAIR8K` arrived independently at the same SM120 Tensor Core conclusion: driving SM120 `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` directly in single-plane **`E4M3 x E4M3` with unity weight scale (`sfb = 127`)** and **`V = 2` weights per trellis step** beats dual-plane `e2m1` (`R400_DUAL2`, `sfb = 127/125`) on both arithmetic efficiency and distortion floor across `{2.0..4.0 bpw}`.

The architectural fork between `BVT v3.3 PAIR8K` and `TrellisMX v2` is **how a trellis transition word `w` becomes two signed FP8 E4M3 bytes `(eb0, eb1)`**:

| Design Axis | `BVT v3.3 PAIR8K` (LIL / Eidonix lineage) | `TrellisMX v2` (`procedural-npk2` / `utcvq2-direct-u4096`) | Technical Trade-Off |
|---|---|---|---|
| **MMA Operand Pipe** | Single-plane `E4M3 x E4M3`, `sfb = 127`, `V = 2` | Single-plane `E4M3 x E4M3`, `sfb = 127`, `V = 2` | Same native SM120 FP8 pipe rate, zero `K32` weight-scale unpack |
| **Codebook Realization** | Shared `8 KiB` SMEM Pair-LUT (`4,096 x u16` = `2x e4m3`, `LDS.U16`) | **Zero-SMEM** procedural hash (`M=0x61C86A4D`, `C=0x85EBCA6B`) + 4-reg `PAL_HB16` `prmt.b32` (`0 B` SMEM) | `PAIR8K` spends `0` `IMAD`/`PRMT` regs and relies on `LDS.U16` (risking bank conflicts under high concurrency / prefill SMEM pressure); `procedural-npk2` uses `0 B` SMEM and `0` LDS bandwidth at the cost of `30` ALU/PRMT ops per `8` weights |
| **Transition Window / State Space** | `L = 12..14` (4K-entry Pair-LUT) | Full **`L_r = 16..20`** (`65,536..1,048,576` transition words) with constant **`U = 4,096`** survivor states (`S_bits = 12`) | Procedural decoding decouples transition-word entropy from SMEM capacity, giving full `16..20`-bit mixing without blowing up table size |
| **Tile & Ring Geometry** | Circular Viterbi | Closed tail-biting circular bit-ring (`T = 256` weights, `M = 128` steps, `4 rows x 64 K`), `16 B`-aligned (`64..128 B`), `trle-v1` | Zero uncharged startup bits; divides `H = 5120`, `I_tp2 = 1152`, and `I_tp4 = 576` cleanly |

**Reasoning behind closed tail-biting rings (`T = 256`, `trle-v1`):**
- Short linear trellises lose rate efficiency at tile boundaries because the initial `S_bits = 12` state bits are uncharged or zero-padded. Closing the ring over `M = 128` steps (`T = 256` weights = `4 rows x 64 K`) eliminates startup waste while keeping every tile `16 B`-aligned (`r20: 64 B`, `r25: 80 B`, `r30: 96 B`, `r35: 112 B`, `r40: 128 B`) for coalesced 128-bit (`LDG.E.NA.128`) and 256-bit (`LDG.E.NA.256`) GDDR7 loads.
- Storing steps in **time-reversed little-endian order (`trle-v1`, `t' = 127 - t`)** allows hardware to extract each `L_r`-bit transition word via `shf.r.wrap.b32` over adjacent `uint32` limbs with shift amount `(t' * k_step) & 31` — avoiding shift-by-32 wrap hazards while holding only the low `12` bits of limb `0` in a single wrap register across the sweep.

### 2.2 Why `utcvq2-direct-u4096` Was Locked Over `monokor` (The `r20` ALU Wall)

Every `L_r`-bit word `w` hashes via:

```text
h  = (uint32(w) * 0x61C86A4D + 0x85EBCA6B) & 0xFFFFFFFF
u0 = (h >> 16) & 0xFF
u1 = (h >> 24) & 0xFF
```

Using `M_CONST = 0x61C86A4D` (`M != C`, odd 32-bit multiplier mixing all 20 transition bits into the upper 16 bits) avoids hash degeneracy when `M == C`. Both `u0` and `u1` map through a 16-entry half-binade FP8 E4M3 palette (`PAL_HB16`, `9` prefixes `0x00..0x20` x `4` mantissas = `36` magnitudes, `71` distinct finite values up to `0x23 = 11/64 = 0.171875`, tail reach `3.33 sigma`, **`0` reachable NaN bytes**), packed into four 32-bit SM120 register immediates (`HB0_LO=0x08040400`, `HB0_HI=0x10100C0C`, `HB1_LO=0x18181414`, `HB1_HI=0x201C1C18`) for `prmt.b32` lookup.

Two byte mappings were silicon-benchmarked head-to-head on an isolated `NVIDIA RTX PRO 6000 Blackwell` (`sm_120a`, `188` SMs, CUDA `13.2`, `256 MiB` cold GDDR7 working set) and on `131,072` held-out i.i.d. `N(0,1)` weights (`512` tiles):

- **Locked `direct` (`bit_mode = 0`):** `e4m3_byte = PAL_HB16[(u >> 2) & 0xF] | (u & 0x83)` (bit 7 = sign, bits 5:2 = half-binade index, bits 1:0 = mantissa).
- **Reference `monokor` (`bit_mode = 1`):** symmetric magnitude-folded mapping (`mag7 = (127 - u) if u < 128 else (u - 128)`).

| Metric (SM120 Silicon & `N(0,1)` R-D) | `direct` (LOCKED) | `monokor` (ref) | Delta (`monokor` vs. `direct`) |
|---|---:|---:|---:|
| Pure-decode SM120 SASS ops / `8` weights | **`30`** (`3.75` ops/w) | `36` (`4.50` ops/w) | `+20.0%` instructions |
| Cold GDDR7 `r25` (`2.500 bpw`, `256 MiB`) | **`5.139–5.197 Tw/s`** (`1,624.2 GB/s`) | `4.869–4.877 Tw/s` | `-5.1%` to `-6.3%` |
| Fused QMMA `r20` `K128xN64` cold GDDR7 | **`6.422 Tw/s`** | `5.785 Tw/s` | **`-9.92%`** |
| Fused QMMA `r20` `K64xN128` cold GDDR7 | **`5.946 Tw/s`** | `5.264 Tw/s` | **`-11.47%`** |
| Uniform 5-rate mix fused QMMA (`17.695M` TP=2 expert) | **`3.401 µs`** | `3.562 µs` | `-4.51%` (`+0.161 µs`) |
| Mean `N(0,1)` SQNR (`r20 / r25 / r30 / r35 / r40`, dB) | `11.645 / 14.548 / 17.444 / 20.282 / 23.139` (`17.412`) | `11.672 / 14.571 / 17.486 / 20.339 / 23.150` (`17.444`) | `+0.032 dB` |

**Why this mattered:** Under decoupled cross-layer MCKP allocation, **`59.45%` (`27,393 / 46,080`) of all matrices receive `r20` (`2.00 bpw`)**. Saturating `1,650 GB/s` of GDDR7 at `2.00 bpw` requires `6.60 Tw/s`. `monokor`'s `36`-op SASS floor hits a hard warm-ALU ceiling around `~5.90–6.05 Tw/s`, permanently throttling `r20` decode by `~10–11.5%`, whereas `direct` (`30` ops/8w, `~7.03–7.31 Tw/s` ALU ceiling) stays bandwidth-bound for a `0.032 dB` SQNR difference.

### 2.3 Unity QMMA Scales (`sfb = 127`), FP16 `s0`, `i64` Offsets & Coupled Hadamard Rotations

- **Single-scale reconstruction law:** `W_hat_rot[n, k] = s0[n] * E4M3(byte)`. Rate-dependent codebook gains (`15.0317..18.3260`) are absorbed directly into per-row FP16 `s0[n]` (export rejects zero, subnormal, or non-finite scales). Pinning `sfb = 0x7F7F7F7F` removes per-`K32` CSF scale loads inside the QMMA loop while preserving activation MXFP8 block scales (`sfa`), costing `228,065,280 B` (`217.50 MiB/GPU`, `0.006713 bpw` overhead including replicated `down` row scales at `TP=2`).
- **64-bit expert byte offsets (`expert_byte_offsets_i64`):** Because `100%` VRAM-resident experts at `2.445 bpw` occupy `77.424 GiB/GPU` (above the `64 GiB` `uint32` offset ceiling for byte-addressed pools), all pool offsets are explicitly 64-bit integers.
- **Coupled Hadamard placement (`H512` + online `H128`):** Hidden activations use `H512` (`5120 = 10 x 512`), applied consistently across consumers so router logits remain invariant. Intermediate activations apply `H128` (`I_tp2 = 1152 = 9 x 128`) strictly **online after `SwiGLU_cap10`** and fold `H128^T` exclusively into `W2`'s K-input (`W2_rot_in = W2 @ H128^T`), never into `W13` output rows (because `SwiGLU` is elementwise non-linear). For `TP=4` (`I_tp4 = 576`), `128` does not divide `576`, so the spec enforces `H64` and `K64xN128` warp-stripe tiling fail-closed.

---

## 3. PTQ Quantizer & 46,080-Matrix Allocation Changes

### 3.1 `half2` (`HMNMX2`) CurveTQ Circular & Windowed Viterbi (`encoder/csrc/npk2_viterbi_half2.cu`)

- **What changed:** Built a dedicated CUDA `half2` (`HMNMX2`) Viterbi engine implementing both full closed-ring circular DP (for PTQ) and fixed-endpoint windowed DP (for discrete QAD re-encoding), with diagonal curvature branch-metric weighting `d_t` (CurveTQ) derived from the local Hessian diagonal.
- **Why:** FP32 Viterbi over `U = 4,096` states x `128` steps x `46,080` matrices is compute-bound; moving survivor-cost comparisons to native `half2` (`HMNMX2`) doubles branch-compare throughput while staying within `max_GPR = 64` and `0 B` spills.
- **Measured verification (`CHK-3B`):** Compiles `26` kernels at `max_GPR = 64`, `0 B` spills, `HMNMX2` verified in `10 / 10` `half2` kernels, `0` `ptxas` `s_wmin` hoist regressions, maximum relative MSE excess vs. FP32 **`+4.022e-06`** (gate `< 1e-4`), `100%` ring closure (`64/64`), `100%` determinism, `100%` idempotence `Q(Q(x)) == Q(x)`, and `0.0e+00` windowed seam error. Full 40-layer PTQ across all `46,080` matrices (`543.58B` routed weights) finished in **`15,981.11 s` (`4.44 h`)** on `8x H100 80GB SXM5`.

### 3.2 46,080-Matrix Decoupled Cross-Layer Lagrangian DP MCKP (`encoder/allocate_3matrix_dp.py`)

- **What changed:** Instead of assigning one shared bitrate per layer or per expert, every `(layer, expert, matrix)` triple `(r_gate, r_up, r_down) in {r20, r25, r30, r35, r40}` is solved globally across all `40 x 384 x 3 = 46,080` matrices by an exact cross-layer Lagrangian DP allocator.
- **Why:**
  1. `down_proj` injects distortion directly into the residual stream (unattenuated by `SwiGLU` gating), whereas `gate_proj` and `up_proj` absorb substantial error through sparsity and gating. Decoupling allows the solver to spend bits where KLD sensitivity actually lives.
  2. Rarely routed experts suffer Zipf-tail winner's curse under raw empirical sensitivities; **Empirical-Bayes shrinkage** `imp_e = (n_e * I_e + kappa * I_bar) / (n_e + kappa)` stabilizes tail matrices, weighted by measured per-layer routed-expert Fisher KLD (`results/layer_fisher_kld.json`).
  3. Targeting **`2.445 bpw` effective** (`2.438281` payload + `0.006713` FP16 `s0` = **`2.444994 bpw`**, `77.424 GiB/GPU`) instead of `2.500 bpw` frees `~1.75 GiB/GPU` of HBM/GDDR7 — translating directly into **`+3.66M` extra pure-VRAM `DCP=2` KV tokens** (`14.644M` vs. `10.98M`).
- **Measured result (`allocation_sha256: 69907818298226a4...`):**
  - **Per-matrix mean bitrate:** `down = 2.628190 bpw` vs. `up = 2.356738 bpw` and `gate = 2.329915 bpw`.
  - **Cross-layer profile:** Early/mid high-Fisher layers `L0–L13` automatically pull `2.80–2.96 bpw` (peaking at Layer `7` at `2.9568 bpw`), while late layers `L26–L39` compress to `2.03–2.12 bpw`.
  - **Rate mix across `46,080` matrices:** `r20`: `27,393` (`59.45%`), `r25`: `6,596` (`14.31%`), `r30`: `5,548` (`12.04%`), `r35`: `3,472` (`7.53%`), `r40`: `3,071` (`6.66%`).
  - **Stability (`5`-bootstrap resamples):** **`93.72%`** mean exact rate agreement (`90.78%` minimum), **`99.96%`** within-one-rate agreement.

### 3.3 ESS-Clipped KL-LDLQ, LLVQ Alg. 3 Hessian `s0` Projection, and 85/15 Held-Out-Guarded Coupled `W2`

- **Calibration (`P_CAL`, `1,048,576` tokens):** Captures per-expert Hessians plus **ESS-clipped KL-weighted importance** (`clip <= 8.0x`, `ESS >= 5 x 5120`, cross-seed `rho >= 0.997` across all 40 layers) so gradient outliers cannot collapse effective sample size.
- **Block-64 Schur LDLQ + LLVQ Alg. 3:** Right-to-left Block-64 LDLQ error feedback uses LLVQ Alg. 3 per-block spherical norm retraction and finishes every row with closed-form Hessian-metric scale projection `s0_i* = (w_hat_i^T H w_i) / (w_hat_i^T H w_hat_i + lam)`.
- **85/15 Held-Out-Guarded Parallel Coupled `W2`:** After quantizing `W_gate_hat` and `W_up_hat`, `W2` can be refit to target exact unquantized expert outputs `Y_0 = f_e(X_0)` from quantized intermediates `A_q = SwiGLU_cap10(W_gate_hat X_0, W_up_hat X_0)`. Unconstrained coupled `W2` can overfit rarely routed experts (which directly hurts OOD generalization), so every expert requires a **domain-stratified 85/15 held-out margin guard (`nse_cpl < 0.98 * nse_std`)**, with guarded per-expert `beta_e in [0.85, 1.15]` folded into `s0_down`. Across 40 layers, coupled `W2` passed the strict held-out guard on **`4.59%` of experts overall** (`34.38%` in Layer 0, `30.08%` in Layer 39).
- **40-layer SQNR & Hessian-weighted H-SQNR:** Raw SQNR `gate 12.684 dB` / `up 12.840 dB` / `down 14.036 dB`; H-SQNR `gate 18.819 dB` / `up 17.962 dB` / `down 18.691 dB`.

### 3.4 Sub-0.001-bpw Dense & Residual Extensions

- **Per-row FP16 `s0_dense` (`2.66 MiB/GPU` at `TP=2`):** Un-rotated dense MXFP8 MLA and shared-expert matrices receive fused epilogue row scales (frozen in Wave-1 as detailed in Section 6.2).
- **Rank-64 BF16 MoE Residual Sidecar (`25.00 MiB/GPU` sharded pre-AllReduce, `0.0008 bpw`):** Structural hook `U_l (V_l^T x_norm)` (`5120 -> 64 -> 5120`) accumulated prior to MLP TP AllReduce; kept zero-initialized and frozen during Wave-1 after ablation showed zero-init cold-start jumps.
- **Optional Host-RAM Dual-Trellis Engram v2 (`0 B` GPU VRAM):** Prefetches Engram table rows asynchronously over PCIe using draft-token emission slack.

---

## 4. SM120 Blackwell Kernel & Serving Runtime Changes

All kernel invariants were verified fail-closed on a single isolated `NVIDIA RTX PRO 6000 Blackwell` (`sm_120a`, `188` SMs, CUDA `13.2`, `14 / 14` Gate-0 checks PASS, `0` `compute-sanitizer --tool memcheck` errors):

1. **Zero-SMEM Fused Decode (`kernels_sm120/npk2_sm120_decode.py`, `qualified`):** `max_GPR = 128`, `0 B` spills, `0` hot-loop `MOV R, UR`, `0.000e+00` QMMA GEMM error vs. CPU reference across both `K128xN64` and `K64xN128` warp-stripe layouts, `16 / 16` exact SM120 `mxf8f6f4` `(bid_a, tid_b)` packed scale selectors, non-allocating streaming loads (`.L1::no_allocate.L2::cache_hint.v4.u32` and `.evict_first.v8.b32`). Cold GDDR7 (`256 MiB` working set, `r25 = 2.500 bpw`): **`5.197 Tw/s` / `1,624.2 GB/s` / `3.405 µs` per `17,694,720`-weight TP=2 expert shard** (`90.64%` of `1,792 GB/s` nominal GDDR7 peak).
2. **Warpgroup-Specialized Prefill (`kernels_sm120/npk2_sm120_prefill.py`, `qualified`):** Unconditional CTA-prologue `setmaxnreg` (`40` producer / `232` consumer, `168` ptxas GPR, `0 B` spills, `0 STL/LDL`, `0 MOV R, UR`, `USETMAXREG` active), verified empty-queue (`total_tasks = 0`) deadlock safety, and `0.000e+00` `M=64 x N=128 x K=128` GEMM error.
3. **CE DMA + Stream MemOps + `184+4` SM Green Context Collectives (`kernels_sm120/ce_greenctx_allreduce.py`, `qualified`):** Partitions the `188`-SM GB202 via `CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING` into `184` compute SMs + `4` dedicated collective SMs paired with Hardware Copy Engine DMA (`~56 GB/s` PCIe) and Stream MemOps (`bit_exact = True` on BF16 slab AllReduce self-test). Paired with a static PDL barrier scanner (`0` hazards across `8` PTX + `34` source files).
4. **Hybrid `C<=2` `DCP=2` Mirroring & Collective-Safe Marginal-Cost Verify (`flare_integration/`, `implemented`):** Reserves `1,024` pages (`145.25 MiB/GPU`) to mirror hot `C <= 2` decode KV pages across ranks via atomic versioned writes, leaving **`57,205` net pages = `14,644,480` pure-VRAM `DCP=2` KV tokens** (`+33.4%` vs. `10.98M` on `BVT v3.2`/`v3.3`, assuming `97,887 MiB` usable VRAM/GPU and `87.527 GiB` fixed allocation).
5. **Cross-Pollination Note on Pure-CuTeDSL (`flashinfer#744`):** Seeing `BVT v3.2` and `BVT v3.3 PAIR8K` run **100% Pure-CuTeDSL** (`0` `.cu`/`.so` in serving/export) on live `flare v0.7.8` is a clear deployment win. Because `procedural-npk2`'s decode core is only `30` register-local arithmetic/PRMT instructions with `0 B` SMEM, porting the `utcvq2-direct-u4096` decode body directly into the exact same Pure-CuTeDSL `b12x` single-plane `E4M3 x E4M3` (`sfb = 127`) template is straightforward and enables a clean apples-to-apples live `flare v0.7.8` A/B between **0-SMEM procedural `L=16..20`** and **8 KiB SMEM `PAIR8K` `L=12..14`** on identical `2x RTX PRO 6000 Blackwell` silicon.

---

## 5. OPD & QAD Dataset Redesign (`124.52M` Tokens, Zero-ShareAlike, Zero-Leakage)

### 5.1 Why Move to a `55%` On-Policy `T=1.0` Rollout + `45%` Raw Equal-11 Complement Mix

Earlier QAD runs exposed two symmetric failure modes:
- **Pure raw pretraining/SFT text** improves generic perplexity but leaves exposure bias on the model's own `T=1.0` chain-of-thought, coding, and tool-use trajectories — causing speculative acceptance (`E[tau]`) and multi-turn fidelity to lag.
- **Pure on-policy rollouts** (especially if over-concentrated in SWE and agentic logs) drive down rollout KL quickly while starving multilingual, legal, science, long-context, and broad pretraining domains — inflating OOD KLD and distorting rarely routed experts.

`TrellisMX v2` therefore builds `P_QAD` (`124,518,400` tokens, `schema_version: trellismx.v2.disjoint-splits.v1`, `seed = 20261223`) as a strictly balanced **`55 / 45` hybrid**:

| Split / Component | Token Count | Composition & Hard Quotas |
|---|---:|---|
| **`P_QAD` Total** | **`124,518,400`** (`124.52M`) | **`55%`** on-policy `DeepSeek-V4.1-Flash-1214` `T=1.0` rollouts (`68,485,120` tok; `72.22M` collected with headroom) + **`45%`** clean raw Equal-11 complement (`56,033,280` tok) |
| **Raw Equal-11 `45%` Breakdown** | `56,033,280` | `14%` pretraining, `7%` raw code, `7%` multilingual, `6%` legal, `3.67%` safety, `3.67%` science, `3.66%` long-context |
| **Domain Concentration Caps** | Enforced on token share | `swe = 11.65%` (`<= 12%` cap); `tool_agentic = 1.62%` (`<= 13%` cap) |
| **Context-Length Mixture** | `25%` long / `75%` short | **`25%`** `8K–16K` (`31,129,600` tok: `1,900 x 8192` + `950 x 16384`) + **`75%`** `2K–4K` (`93,388,800` tok: `22,800 x 2048` + `11,400 x 4096`) |
| **`P_CAL` (Stage-0 PTQ)** | `1,048,576` (`512 x 2048`) | Disjoint clusters (`868` train / `147` W2-guard; `swe 11.43%`, `tool_agentic 12.38%`) |
| **`P_VAL` (QAD Canary / Gate)** | `524,288` (`256 x 2048`) | Strictly disjoint from `P_CAL`, `P_QAD`, `P_DRAFT`, and all sealed eval suites |
| **`P_DRAFT` (Post-QAD Draft Align)** | `4,194,304` (`1,024 x 4096`) | Held out strictly for post-QAD LocalSpark v4 / MTP-7 `T=1.0` alignment |
| **Sealed Eval Suites** | `889,792` | `Equal-11 2K` (`88 x 2048`), `Equal-11 8K` (`44 x 8192`), `OOD-15 2K` (`30 x 2048`), `LongCtx-32K` (`10 x 32768`) |

### 5.2 Union-Find Deduplication, 13-Gram Decontamination & Zero-ShareAlike Hygiene

- **Cluster-level splitting:** Multi-turn near-duplicates are merged via Union-Find clustering (`64,587` clean rows -> `64,001` clusters, `546` multi-row clusters, max size `4`) **before** assigning any cluster to `P_CAL`, `P_QAD`, `P_VAL`, or `P_DRAFT`.
- **Fail-closed 13-gram decontamination (`data/verify_zero_leakage.py`):** Every candidate document is screened against all `891,111` unique 13-grams across the four sealed evaluation suites (`2,213` boilerplate 13-grams excluded); `19,583` overlapping rollout documents, `284` repetition-loop rollouts, and `1,393` overlapping raw documents were rejected, guaranteeing `<= 1%` overlap (`0.0%` vs. `P_CAL`).
- **License hygiene:** All `2,338` ShareAlike rows (`10,703,429` tokens / `10.70M`) in upstream prompt sources were stripped prior to split assembly, leaving **`0` ShareAlike rows (`0` tokens)** in the published dataset.

---

## 6. QAD Architecture, Stabilization Lessons & Post-QAD Pipeline

### 6.1 Wave-1 Continuous QAD: Memory-Bounded Loss & Live Run Configuration

Wave-1 runs on `8x H100 80GB SXM5` (`EP=8`, `48` experts/GPU, frozen `procedural-npk2` trellis bit-rings) using an online BF16/NVMe-cached teacher and tiled Cut Cross-Entropy (`tile_block_n = 512`, `tile_block_v = 4096`, `< 128 MiB` logit peak even at `16K` context), holding peak GPU VRAM to **`69.41–69.62 GiB/GPU`**:

```text
L_Wave1 = 1.0 * KL(pi_T || pi_S) + 0.1 * SmoothNucleusTV + 0.05 * HMSE_rep_layers + 0.05 * IndexerAux(gated)
```

- `SmoothNucleusTV` (`0.1`) directly sharpens top-nucleus probability agreement (correlating with speculative acceptance).
- `HMSE` (`0.05`) anchors representative-layer hidden states with an automated `<= 70%` gradient-share canary (measured **`1.12%`** at Step 20 — never dominating logit KL).
- `IndexerAux` (`pos > 1024`) is gated off when DSA indexer weights are frozen in Wave-1 so it does not push upstream MLA weights against the KL gradient.
- Optimizer: CPU-offloaded FP32 AdamW (`beta2 = 0.99`, `weight_decay = 0.0`), `total_steps = 120`, `warmup_steps = 12`, `grad_accum = 12`, cosine decay to `0.1 * lr_max`, exact `1/ws` `EP=8` gradient scaling, distributed FP32 global norm clipping (`max_grad_norm = 1.0`), and spike guard (`skip_grad_spike_norm = 15.0`).

### 6.2 Key Stabilization Finding #1: Orthogonal Trainable Parameterization

Early unconstrained Wave-1 ablations revealed three subtle interaction pathologies when updating every continuous parameter simultaneously under MXFP8/BF16 STE:

1. **Dense `s0_dense` collinearity:** Updating both full-rank `[1, 32]` MXFP8-STE dense weight carriers AND their per-row `s0_dense` multipliers creates a poorly conditioned gauge direction that amplifies step-size overshoot.
2. **RMSNorm BF16-STE rounding lottery:** Small-step updates to RMSNorm gains (`attn`/`ffn`/KV-source/final norms) interact non-monotonically with downstream MXFP8 block-exponent boundaries; running norms in **FP32 forward** and freezing norm weights, mHC parameters, and attention sinks eliminates the oscillation.
3. **Zero-initialized Rank-64 BF16 sidecar cold-start:** Unfreezing `U_l, V_l` simultaneously with carriers caused large initial step-1..5 transient spikes.

**Fix adopted in the live Wave-1 run (`fast_overnight.env`):** Restrict Wave-1 updates strictly to the two orthogonal, highest-leverage parameter families — **dense `[1, 32]` MXFP8-STE carriers (`lr = 5e-6`)** and **per-expert FP16 `s0` scales (`lr = 1.5e-4`)** — with `s0_dense`, norms (FP32 forward), mHC, sinks, and Rank-64 sidecar frozen.

**Verified Step-20 & Step-120 64-Window `P_VAL` Canary Results:**
- **Step 20:** `P_VAL` KLD dropped from **`0.065062 -> 0.060089`** (**`-7.64%`**, `drop = +0.004973 nats`, paired `SE = 0.000931`, **`z = +5.339`**, `p < 5e-8`, paired bootstrap `2,000` resamples `95% CI [4.91%, 10.51%]`, `HMSE` grad share `1.12%`, on-policy/raw divergence **`0.06%`**).
- **Step 120 (Final Wave-1):** `P_VAL` KLD reached **`0.057105`** (**`-12.23%`** cumulative / `-0.007957` nats from Step 0, `-5.13%` / `z = +2.938` from resumed Step 20 `0.060190`, `95% CI [2.58%, 7.62%]`, `1.43%` on-policy/raw divergence, **`0.0` bit-exact checkpoint-resume diff**, `frozen_codes_unchanged = True`, `all_passed = True`).
- Across all `120 / 120` completed steps (`69.41–69.62 GiB` peak VRAM/GPU), training stayed completely stable (`1` spike skip on Step `108` at `gn = 16.56 > 15.0`; run-low batch KL **`0.035038`** at Step `92`).

### 6.3 Key Stabilization Finding #2: Deterministic 6-Slot MoE Scatter-Add (`_DeterministicSlotTokenSumFn`)

At Step 20, the fail-closed `verify_checkpoint_resume` gate flagged a `7.378e-01` max logit discrepancy between a pre-save and post-load forward pass — even though every saved weight and buffer hash matched bit-for-bit.

**Root cause:** In `ProceduralNPK2MoELayer.forward`, scattering Top-6 routed expert outputs back into `[N, H]` via a single `out.index_add_(0, sorted_tok, y)` triggers concurrent FP32 `atomicAdd` races whenever multiple experts target the same token row. Across 40 layers, `~1e-6` atomic rounding differences flip near-tie Top-6 routing boundaries, amplifying into `~0.7` logit diffs (`20 / 20` non-deterministic runs reproduced on SM120).

**Fix (`qad/student_ds41_v2.py`):** Replaced the flat `index_add_` with `_DeterministicSlotTokenSumFn`, which sorts dispatches stably by routing slot `k in {0..5}` and issues six sequential `index_add_` slices. Within any single Top-k slot, every token index appears **at most once** (zero atomic collisions), guaranteeing **`0.00000e+00` forward repeatability across all 40 layers**, allocating only one `[N, H]` FP32 accumulator (slightly reducing peak VRAM), and using a single `index_select` gather in backward (`79 / 79` unit tests PASS on SM120).

### 6.4 Completed Step-5a Discrete Diagnostic, Wave-2 Student-OPD & Post-QAD Draft Alignment

After Wave-1 finished at Step 120, the pipeline executed all three post-Wave-1 stages on `8x H100 80GB SXM5`:

1. **Step-5a Full-Weight `543.6B` Windowed Discrete QAD Diagnostic (`6` steps -> `KEEP_CONTINUOUS_ONLY`):**
   - Stored `int8 dW` masters (`506.25 GiB` total = `63.28 GiB/GPU` = `1.582 GiB/GPU/layer`) in NUMA-local pinned host RAM with double-buffered async H2D/D2H streaming (`59.58–60.42 GiB` peak GPU VRAM), 16-way antithetic Philox `S3R-EC` stochastic rounding, QuEST trust-masked STE, and `half2` fixed-endpoint windowed re-Viterbi at `tau = 0.05` hysteresis (`122 s/step` Viterbi).
   - **Measured diagnostic outcome (`results/step5_discrete_qad_64_ab_gate.json`, `results/step5_discrete_diagnostic_metrics.json`):** At `dw_scale = 4*sigma_R/127` (`lr = 5e-3`), updates moved `0.88–0.99 LSB/step`, yielding `0.0004%..0.0017%` per-step flip rates (`3,561` total tiles flipped across 6 steps) and **`100%` 4-step flip reversal** on Steps `4..6` (`sat_frac = 3.8e-7..2.1e-5`). This independently confirms the same `int8` STE dead-zone / boundary oscillation mechanism noted in LIL's `PAIR8K 2.500` audit: moving `543.6B` discrete codes cleanly requires higher-precision `BF16+SR` deltas + momentum rather than `int8` at `4*sigma_R/127`. The fail-closed gate closed cleanly as **`KEEP_CONTINUOUS_ONLY`**, forwarding the Wave-1 Step-120 checkpoint directly to Wave-2.
2. **Wave-2 True Student-OPD (`24 / 24` steps, `rollout_concurrency = 16`, `rollout_len = 512`, `T = 1.0`, `qualified`):**
   - Mixed `25%` live student-generated `T=1.0` rollouts (filtered for `4`-gram repetition ratio `<= 0.35` and teacher NLL `<= 8.0`) scored in a single online teacher prefill pass under **Skew-JSD** (`0.3 * D_KL(pi_S || pi_T) + 0.7 * D_KL(pi_T || pi_S)`), selectively unfreezing `wq_a`, MoE routers (`0.1x` LR), DSA indexer, and Engram projections.
   - **Three critical stabilization fixes validated live (`qad/wave2_student_opd.py`, `qad/student_ds41_v2.py`):**
     1. *Freeze DeepSeek's pretrained `e_score_correction_bias` (`--aux-bias-gamma 0.0`):* Running `update_aux_loss_free_bias_` at `gamma = 1e-3` on single-document batches applied bang-bang `+/-0.001` steps that drove `14.09 pp` router drift and HMSE spikes; freezing `aux_bias_gamma = 0.0` immediately reduced Wave-2 OPD KL (`Step 8: 0.0582 -> 0.0451`, `Step 16: 0.0444 -> 0.03386`, `15–16 / 16` rollouts accepted on every OPD step).
     2. *Bound differentiable indexer capture to `S <= 4096`:* Enabling `capture_indexer_scores=True` on `16K` anchors allocated `~32 GiB` of `[1, 16384, 32, 16384]` recompute scratch inside gradient checkpointing; gating differentiable indexer aux to `S <= 4096` (using the `no_grad` top-K path on `8K`/`16K`) eliminated OOM while preserving exact `32K` recall verification.
     3. *EP-rank load aggregation & baseline-anchored canaries:* Aggregating EP8 load balance across 8 EP ranks (rather than 384 individual experts) and adding HMSE/grad-norm spike skipping (`grad_norm <= 250`, `hmse <= 50`) yielded clean 24-step completion (`all_passed = True`, `ep8_max_over_mean = 1.899x`, `effective_bpw = 2.670`, `r20_mass = 44.90%`, `recall_32k = 0.8983`, `kld_32k = 0.1241`, `jaccard_drift_pp = 13.23`, exported `manifest_sha256 = c16d6220a1a8224b...`; `results/step6_wave2_32k_recall_canary.json`).
3. **Post-QAD Draft Alignment (`500 / 500` steps on disjoint `P_DRAFT`, `T = 1.0`, `implemented`):**
   - Froze the final Wave-2 target backbone and trained `MTP-D` + `pre_mtp0` adapters (`HSM + HSGD` + discounted `T=1.0` TV loss) strictly on disjoint `P_DRAFT` (`4.19M` tokens), exporting a cryptographically bound **`6.699 MiB`** adapter bank (`< 15 MiB` budget, `results/step7_draft_t1_acceptance.json`). Evaluated standalone without DeepSeek-V4.1's native MTP transformer layer attached, the LoRA-only stub logs `E[tau] = 1.345` analytical / `1.338` MC; full MTP layer attachment runs during live SM120 Flare integration.

### 6.5 Exact Backpropagation Strategy (`8x H100 80GB`, `EP=8`)

Full-model distillation across 40 layers (`543.6B` routed expert weights + dense MLA/shared backbone) fits inside `69.4–70.1 GiB/GPU` on `8x H100 80GB` without ever materializing full BF16 routed experts through five coupled autograd primitives (`qad/student_ds41_v2.py`, `qad/tiled_kl_cce.py`, `qad/cpu_offload_adamw.py`):

1. **On-the-Fly Decode & Re-Decode in Backward (`_NPK2ExpertLinearGradHookFn`):** Routed experts remain packed as `2.445 bpw` `procedural-npk2` bitstreams (`~19.3 GiB/GPU` at `EP=8`). Forward decodes only active Top-6 experts on-the-fly (`w_e`), computes `y = (x @ w_e^T) * s0_q`, and frees `w_e` immediately without saving decoded weights to autograd. Backward re-decodes `w_e` on-the-fly to compute `grad_x = (grad_y * s0_q) @ w_e` and `grad_s0 = sum(grad_y * y_raw)`, and in Step-5a streams `dL/dW_rot` via callback straight into NUMA-local pinned host RAM `int8 dW` masters (`S3R-EC` + QuEST STE).
2. **Deterministic 6-Slot MoE Scatter-Add (`_DeterministicSlotTokenSumFn`):** Replaces flat `index_add_` with six sequential collision-free slot scatters in forward and a single `index_select` gather in backward (`0.0` bit-exact resume parity).
3. **Cached `[1, 32]` MXFP8-STE Linear & Zero-State Activation STE (`_FullRankMXFP8LinearFn`, `_QuantizeActMXFP81x32STEFn`):** Dense MLA and shared-expert layers run forward with quantized `[1, 32]` MXFP8 weights (`0.05` exponent hysteresis) and per-32 MXFP8 activations matching SM120 numerics, while backward passes straight-through gradients (`dw_master`) directly into full-rank master carriers and uses zero-saved-tensor identity STE for activations.
4. **Memory-Bounded Tiled Logit & Sparse Attention Backprop (`_TiledKLAndSNTVFunction`, `_ChunkedSparseMQAAttnFn`):** Never materializes `[S, 129280]` logits (`< 128 MiB` logit peak even at `S = 16,384` via `512 x 4096` tiling computing exact forward KL + SmoothNucleusTV + `dL/dh` analytically) paired with chunked sparse MQA backward, 40-layer `torch.utils.checkpoint` with pinned CPU boundary activation offload, and `CPUOffloadAdamW` storing FP32 optimizer moments in host RAM.
5. **Exact `EP=8` Synchronization:** Applies exact `1/ws` gradient scaling across `EP=8` ranks, distributed FP32 global gradient norm clipping (`max_grad_norm = 1.0`), and automated spike skipping (`gn > 15.0` in Wave-1; `gn > 250` or `hmse > 50` in Wave-2).

---

## 7. Honest Two-Yardstick Measurement & Comparison

### 7.1 Why Two Independent Yardsticks (and Why All Four Reference Lanes Are Published)

Cross-engine KLD numbers can look artificially lower or higher depending on vocabulary truncation (`Top-128` vs. `129,280`), domain mix, entropy of the chosen documents, and teacher-engine mismatch (`PyTorch` vs. `Packed B200` vs. `Native Flare TP4`). To avoid any unfair or cherry-picked comparison:

1. **Zero-Floor Self-Check Invariant:** Every evaluation verifies `KLD(teacher, teacher) == 0.000000` nats on the exact same engine, plus shift-1 alignment canaries, BF16 LM head / FP64 softmax accumulation, and single-window forward passes.
2. **Equal Domain Weighting (Sealed Yardstick):** `Equal-11 2K` (`88` windows, `180,136` pos) and `Equal-11 8K` (`44` windows, `360,404` pos) enforce exact `1/11` domain weights; `OOD-15 2K` (`30` windows, `61,410` pos) enforces exact `1/15` domain weights. No domain is dropped or upweighted.
3. **No Reference Shopping (LIL Yardstick):** On the identical LIL packs (`ref_1214_eval_pack.pt` — `16` `2k_prefill_s16` docs / `2,032` pos and `8` `8k_prefill_s64` docs / `1,016` pos — and `ood_raw_text_15doc_pack.pt` — `15` docs / `960` pos), **all four `TrellisMX v2` reference lanes** are published side by side, including the exact unquantized teacher-vs-external-engine floors (`2K: 0.06743` vs. B200 / `0.07181` vs. Native TP4; `8K: 0.07145` / `0.06809`; `OOD-15: 0.01300`).
4. **Strict Stage & Pack Separation:** Step-0 PTQ checkpoints are compared only against Step-0 PTQ anchors; Post-QAD checkpoints live in a separate table; **`OOD-15` is never ranked against `OOD-16`**.

### 7.2 Step-0 PTQ Comparison on Identical LIL Packs (`M` = Measured, `A` = Published Anchor)

| Model / Lane (Step-0 PTQ Only — Pre-QAD) | bpw | Tag | LIL `2K` (`s16`) | LIL `8K` (`s64`) | LIL `OOD-15` | LIL `OOD-16` | `OOD-15` Top-1 |
|---|---:|:---:|---:|---:|---:|---:|---:|
| **TrellisMX v2 — Same-Engine Top-128 Lumped (Primary)** | `2.445` | `M` | **`0.13333`** | **`0.10870`** | `0.04574` | — | **`92.08%`** |
| **TrellisMX v2 — Same-Engine Full-Vocab (`129,280`)** | `2.445` | `M` | `0.14671` | `0.11554` | `0.04812` | — | `92.08%` |
| **TrellisMX v2 — vs. Packed B200 Teacher (Top-128)** | `2.445` | `M` | `0.11763` | `0.11414` | `0.04730` | — | `91.04%` |
| **TrellisMX v2 — vs. Native Flare TP4 (Top-128)** | `2.445` | `M` | `0.10707` | `0.10566` | — | — | — |
| *BVT3 PTQ (Eidonix / LIL ref)* | `2.420` | `A` | `0.15312` | `0.15427` | `0.05190` | — | `90.0%` |
| *BVT v3.2 Step-0 PTQ (LIL ref)* | `2.500` | `A` | `0.14440` | `0.13360` | **`0.04197`** | `0.04840` | — |
| *BVT v3.3 PAIR8K Step-0 PTQ (LIL live / summary card)* | `2.500` | `A` | `0.13542` / `0.1327` | `0.12111` / `0.1196` | — | `0.04548` / `0.0453` | — |
| *Diffbot EXL3 `3.00 bpw` (higher bitrate ref, `+0.555 bpw`)* | `3.000` | `A` | `0.10880` | `0.09580` | — | — | — |

**Candid Step-0 Assessment:**
- Against **`BVT3 2.42 bpw`**, `TrellisMX v2` (`2.445 bpw`) leads across all three suites (`-12.9%` on `2K`, `-29.5%` on `8K`, `-11.9%` on `OOD-15`, `+2.08 pp` Top-1).
- Against **`BVT v3.2 2.500 bpw`**, `TrellisMX v2` leads on `2K` (`-7.7%` same-engine / `-18.5%` vs. B200) and `8K` (`-18.6%` same-engine / `-14.6%` vs. B200) at `-0.055 bpw` lower bitrate, **but trails on `OOD-15` by `+9.0%` (`0.04574` vs. `0.04197`, `+0.00377` nats)**. Likely drivers: `0.055 bpw` tighter budget, conservative `4.59%` coupled `W2` acceptance rate, and heavier late-layer `r20` compression (`59.45%` of matrices).
- Against **`BVT v3.3 PAIR8K 2.500 bpw`**, `TrellisMX v2` Step-0 is comparable or lower on `2K` (`0.13333` same-engine / `0.11763` vs. B200 vs. `0.13542`/`0.1327`) and lower on `8K` (`0.10870` / `0.11414` vs. `0.12111`/`0.1196`) at `-0.055 bpw`; `PAIR8K` reports `OOD-16` (`0.04548`/`0.0453`), which is a distinct 16-document pack.

### 7.3 Sealed Zero-Floor Step-0 PTQ -> Post-QAD Comparison (`Equal-11 2K/8K`, `OOD-15 2K`, `LongCtx-32K`)

| Sealed Suite | Windows / Pos | Step-0 Mean KLD | Post-QAD Mean KLD (Delta) | Post-QAD BCa 95% CI | Post-QAD Med / P90 / P99 | Post-QAD Top-1 (Delta) | Post-QAD PPL Ratio (`T -> S`) |
|---|---:|---:|---|---|---|---:|---|
| **`equal11_2k`** (`11` dom x `8`) | `88` / `180,136` | `0.070432` | **`0.058038`** (**`-17.60%`**) | `[0.052320, 0.065273]` | `0.00904 / 0.14265 / 0.74308` | **`92.40%`** (`+1.01 pp`) | `0.9885x` (`3.4584 -> 3.4187`) |
| **`equal11_8k`** (`11` dom x `4`) | `44` / `360,404` | `0.062318` | **`0.051627`** (**`-17.16%`**) | `[0.043761, 0.061564]` | `0.01124 / 0.12518 / 0.60974` | **`92.21%`** (`+1.06 pp`) | `0.9950x` (`3.8466 -> 3.8274`) |
| **`ood15_2k`** (`15` dom x `2`) | `30` / `61,410` | `0.091202` | **`0.077257`** (**`-15.29%`**) | `[0.068836, 0.087590]` | `0.02535 / 0.18718 / 0.79389` | **`89.92%`** (`+1.26 pp`) | `1.0072x` (`4.9147 -> 4.9499`) |
| **`longctx_32k`** (`DSA topk=512`) | `10` / `327,670` | — | **`0.106164`** | `[0.086068, 0.128297]` | `0.03726 / 0.24816 / 1.10504` | **`88.00%`** | `1.0675x` (`4.3941 -> 4.6909`) |

Every one of the `11` Equal-11 domains (at both `2K` and `8K`) and every one of the `15` unseen OOD-15 domains improved monotonically from Step-0 to Post-QAD.

### 7.4 Measured Post-QAD Results (`M`) vs. Published Post-QAD Anchors (`A`) on Identical LIL Packs

All six final evaluation benchmarks on the dashboard ([trellismx.ngrok.app](https://trellismx.ngrok.app)) are now promoted from `(P)`/`(S)` to **`(M)` Measured** (evaluated with `qad_override_layers = 40`, `640.65 s` elapsed, manifest `c16d6220a1a8224b...`):

| Benchmark / Post-QAD Anchor | bpw | Tag | `2K` (`s16`) | `8K` (`s64`) | `OOD-15` | `OOD-16` | `OOD-15` Top-1 |
|---|---:|:---:|---|---|---|---|---:|
| **TrellisMX v2 Post-QAD — Same-Engine Top-128 Lumped** | `2.445` | `M` | **`0.12132`** (`-9.01%`) | **`0.09224`** (`-15.14%`) | **`0.03989`** (`-12.79%`) | — | **`93.02%`** |
| **TrellisMX v2 Post-QAD — Same-Engine Full-Vocab (`129,280`)** | `2.445` | `M` | `0.15138` (`+3.18%`) | `0.09886` (`-14.44%`) | `0.04219` (`-12.33%`) | — | `93.02%` |
| **TrellisMX v2 Post-QAD — vs. Packed B200 Teacher (Top-128)** | `2.445` | `M` | `0.10831` (`-7.93%`) | `0.09563` (`-16.22%`) | `0.04113` (`-13.05%`) | — | `92.29%` |
| **TrellisMX v2 Post-QAD — vs. Native Flare TP4 (Top-128)** | `2.445` | `M` | **`0.09545`** (`-10.85%`) | **`0.08463`** (`-19.90%`) | — | — | — |
| *Published Post-QAD: LIL `BVT v3.2` (`1,024` steps, `268.4M` tok)* | `2.500` | `A` | — | — | `0.0346` (`TP=2`) / `0.0354` (`DCP=2`) | — | — |
| *Published Post-QAD: LIL `v8` TrellisMX* | `2.500` | `A` | `0.09900` | `0.08890` | `0.02894` (Flare live) | — | — |
| *Published Intermediate: LIL `BVT v3.3 PAIR8K` (32-GPU Step 20)* | `2.500` | `A` | `0.11860` | `0.10950` | — | `0.0431` | — |

**Candid Post-QAD Assessment:** Pure continuous Wave-1 (`120` steps) + Wave-2 Student-OPD (`24` steps) with **zero discrete bit-ring flips** (`~5.5M` training tokens total — roughly `~50x` fewer tokens than LIL's `268.4M`-token `1,024`-step `543.6B` full-weight QAD) beat the `kld-1` forecast on `Equal-11 2K` (`0.05804` vs. `0.0598` predicted), `Equal-11 8K` (`0.05163` vs. `0.0529`), `OOD-15` zero-floor (`0.07726` vs. `0.0833`), LIL `8K` (`0.09224` same-engine / `0.08463` vs. Native FLARE — beating completed `LIL v8 2.50` `0.0889` at `-0.055 bpw` smaller), and LIL `OOD-15` (`0.03989` vs. `0.0418` predicted, `93.02%` Top-1, `code_python` `0.01836` at `98.44%` Top-1). The remaining gap to LIL's `1,024`-step `OOD-15` (`0.02894–0.0346`) directly isolates the headroom available from `BF16+SR` full-weight discrete optimization over `543.6B` routed codes.

### 7.5 Projected SM120 Throughput & Pure-VRAM `DCP=2` KV Budget (`tp-1`, `P` / `S`)

Calibrating Gate-0 isolated SM120 cold GDDR7 `r25` (`1,624.2 GB/s`, `eta_Gate0 = 0.9064`, `3.405 µs` per `17.695M`-weight TP=2 expert shard) against LIL's published `flare v0.7.8` `BVT v3.2 2.500 bpw` anchors (`2x RTX PRO 6000 Blackwell`, assuming equal speculative acceptance `alpha` and excluding hybrid `C<=2` mirror uplift):

| Mode / Context | Tag | `C=1` (`low / base / high`) | `C=4` (`low / base / high`) | `C=8` (`low / base / high`) | `C=16` (`low / base / high`) | Published `BVT v3.2` Anchor (`A`) |
|---|:---:|---|---|---|---|---|
| **`TP=2`, `0K`** | `P` | `250 / 261 / 269` | `610 / 659 / 699` | `971 / 1,084 / 1,182` | `1,397 / 1,586 / 1,753` | `260 / 656 / 1,077 / 1,573` |
| **`DCP=2`, `0K`** | `P` | `238 / 249 / 257` | `614 / 663 / 703` | `952 / 1,063 / 1,159` | `1,360 / 1,544 / 1,706` | `248 / 660 / 1,056 / 1,531` |
| **`DCP=2`, `32K`** | `P` | `232 / 243 / 251` | `720 / 778 / 825` | `958 / 1,070 / 1,167` | `1,337 / 1,518 / 1,677` | `242 / 774 / 1,063 / 1,505` |
| **Prefill `64K` / `128K`** | `P` | `64K`: **`32.6K`** (`31.4K–33.4K`) | `128K`: **`32.4K`** (`31.2K–33.2K`) | Full-model expert read: `52.3 ms` (`20.7%` of `8K` chunk) | — | `32.5K / 32.3K` (`DCP=2`), `32.6K / 32.5K` (`TP=2`) |
| **Pure-VRAM `DCP=2` KV** | `P` | **`14,644,480` net tokens** (`57,205` pages after `1,024`-page `C<=2` mirror reserve) | **`+33.4%`** vs. `10.98M` | `87.527 GiB` fixed / `8.066 GiB` KV budget (`97,887 MiB` usable) | — | `10.98M` (`DCP=2`), `5.61M` (`TP=2`) |

---

## 8. Credits & Open Collaboration Notes

- **Lambda Inc. ([lambda.ai](https://lambda.ai)):** Generous donation of the `8x NVIDIA H100 80GB SXM5` compute powering dataset construction, Stage-0 calibration, 40-layer PTQ, zero-floor/LIL evaluations, and QAD/OPD training.
- **Derek Yates / D-Rock ([eidonix-ai/bvt](https://github.com/eidonix-ai/bvt), Apache-2.0):** Open-source circular Viterbi (`BVT`) foundation and published Step-0 PTQ baselines on the LIL evaluation packs.
- **Martin Vit (`voipmonitor`) & NVIDIA Hyperflare ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference), Apache-2.0):** Flare serving runtime, SM120 PCIe collectives, Pure-CuTeDSL `BVT v3.2` / `v3.3 PAIR8K` engineering, and live dashboard pattern.
- **Luke Alonso (`lukealonso`) & Local Inference Lab ([hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes), [flashinfer](https://github.com/local-inference-lab/flashinfer)):** SM120 `b12x` kernel foundation, `llm-inference-bench`, LIL evaluation packs (`ref_1214_eval_pack.pt`, `ood_raw_text_15doc_pack.pt`), and Flare multi-branch release layout.
- **Foundational Methods & Data:** DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), QTIP (Tseng et al.), ExLlamaV3 / EXL3 (`turboderp`), GPTQ, QuIP / QuIP#, QuaRot / SpinQuant, OCP Microscaling (MX), and NVIDIA Nemotron open post-training datasets (`0` ShareAlike rows retained).

Everything in [github.com/brandonmmusic-max/TrellisMX-v2](https://github.com/brandonmmusic-max/TrellisMX-v2) and the `124.5M`-token zero-ShareAlike OPD/QAD dataset is public so any piece — the `utcvq2-direct-u4096` zero-SMEM register decode, the 46,080-matrix decoupled cross-layer MCKP allocator, the `half2` (`HMNMX2`) CurveTQ Viterbi engine, `_DeterministicSlotTokenSumFn`, or the `55/45` dataset splits — can be benchmarked, audited, or cross-ported directly.
