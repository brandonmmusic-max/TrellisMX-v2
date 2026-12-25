# TrellisMX v2 (`procedural NPK 2.0`)

**Zero-SMEM `UTCVQ2-E4M3` Circular Trellis Quantization (`utcvq2-direct-u4096`, `trle-v1`, `2.444994 bpw`) for DeepSeek-V4.1-Flash-1214 on 2x NVIDIA RTX PRO 6000 Blackwell (`SM120` `TP=2` / `DCP=2`)**

TrellisMX v2 (`procedural NPK 2.0`, schema `trellismx.v2.procedural-npk2.v3`, machine label `procedural-npk2`) is a closed tail-biting circular trellis quantization codec, decoupled 46,080-matrix cross-layer PTQ allocator, `8K–16K` QAD/OPD training stack, and SM120 Blackwell PTX/CuTe-DSL kernel suite targeting **DeepSeek-V4.1-Flash-1214** (`40` layers, `384` routed experts, `H = 5120`, `I = 2304`) with `100%` VRAM-resident experts (`77.424 GiB/GPU`, zero host-expert offloading, `>= 14.5M` pure-VRAM `DCP=2` KV capacity) across **2x NVIDIA RTX PRO 6000 Blackwell (`96 GiB` each, `SM120` `GB202`, `TP=2`, `DCP=2`)**.

Dataset preparation, Stage-0 Hessian and Fisher calibration, 40-layer PTQ encoding, sealed zero-floor and LIL-yardstick evaluations, and QAD/OPD training compute (`8x NVIDIA H100 80GB SXM5`) was generously donated by **Lambda Inc.**

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), Local Inference Lab & Luke Alonso (`lukealonso`, `hyperflare-recipes`, `flashinfer`/`b12x`, `llm-inference-bench`, LIL evaluation packs), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`) & Martin Vit (`voipmonitor`), Derek / D-Rock (`eidonix-ai/bvt`), QTIP, ExLlamaV3 / EXL3, GPTQ, QuIP / QuIP#, QuaRot / SpinQuant, OCP Microscaling (MX), NVIDIA Nemotron open post-training datasets, and compute donated by Lambda Inc. See [Credits](#credits) and [`CREDITS.md`](CREDITS.md).

> **Locked codec manifest, live telemetry, Hugging Face repositories & ground-truth ledger:** The hardware-locked codec specification lives at [`spec/npk2_lock.json`](spec/npk2_lock.json) (`SHA-256: e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25`, variant `utcvq2-direct-u4096`, `M_CONST=0x61C86A4D`, `C_CONST=0x85EBCA6B`, layout `trle-v1`). The companion training & evaluation dashboard runs at [`trellismx.ngrok.app`](https://trellismx.ngrok.app). The Hugging Face Flare model card lives at [`brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare`](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare) and the public zero-ShareAlike OPD/QAD splits plus sealed evaluation suites live at [`brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset`](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset). All verified Step-0 and Post-QAD metrics, allocation hashes, dataset counts, Wave-1/Wave-2 canary receipts, and final manifest hashes (`c16d6220a1a8224b...`) reside in [`results/trellismx_v2_release_summary.json`](results/trellismx_v2_release_summary.json) and `results/post_qad_*.json`. Full mathematical, silicon, QAD operational, and engineering notes are documented in [`docs/PROCEDURAL_NPK2_SPEC.md`](docs/PROCEDURAL_NPK2_SPEC.md), [`docs/GATE0_SM120_SILICON_VERIFICATION.md`](docs/GATE0_SM120_SILICON_VERIFICATION.md), [`docs/TRELLISMX_V2_TECHNICAL_NOTES.md`](docs/TRELLISMX_V2_TECHNICAL_NOTES.md), and [`docs/QAD_DOS_AND_DONTS.md`](docs/QAD_DOS_AND_DONTS.md).

![TrellisMX v2 procedural NPK 2.0 Architecture and SM120 Pipeline](assets/trellismx_v2_architecture.png)

## Qualification Status & Roadmap

Every subsystem is labeled explicitly as `qualified`, `implemented`, `in-progress`, or `pending` matching [`results/trellismx_v2_release_summary.json`](results/trellismx_v2_release_summary.json):

| Component / Milestone | Status | Verified Evidence / Target Scope |
|---|---|---|
| **Gate-0 SM120 Silicon Verification & Unit Tests** | `qualified` | `14 / 14` Gate-0 silicon checks PASS (`0 / 1,048,576` CPU-vs-GPU decode mismatches across `L=16..20`, `5.197 Tw/s` / `1,624.2 GB/s` cold GDDR7 `r25`, `<= 128` GPR decode, `0 B` spills, `0` memcheck errors, `184+4` SM Green Context); `113 / 113` pytest PASS |
| **Zero-Leakage OPD/QAD Corpus & Sealed Eval Suites** | `qualified` | `124,518,400`-token `P_QAD` (`55%` on-policy rollouts / `45%` raw Equal-11), disjoint `P_CAL` (`1.05M`), `P_VAL` (`524K`), `P_DRAFT` (`4.19M`), sealed `Equal-11 2K/8K` + `OOD-15` + `LongCtx-32K` (`891,111` 13-grams, `0.0%` overlap, `0` ShareAlike rows retained) |
| **40-Layer Step-0 PTQ & Two-Yardstick Evaluation** | `qualified` | `46,080` expert matrices encoded at `2.444994 bpw` (`77.424 GiB/rank`, manifest `120b3542e192795d...`); Equal-11 `2K` KLD `0.070432`, `8K` KLD `0.062318`, OOD-15 `0.091202`; LIL yardstick `2K` `0.13333` / `8K` `0.10870` / `OOD` `0.04574` (same-engine Top-128) |
| **SM120 `b12x` Kernels & Flare v3 Schema / Recipe Patches** | `implemented` | Lane-local zero-SMEM decode & warpgroup prefill kernels (`kernels_sm120/`), `procedural_utcvq2` declaration schema, decoupled 3-matrix loader, Rank-64 BF16 sidecar wiring, and 2-layer AOT preflight (`flare_integration/`) |
| **8x H100 Wave-1 Continuous QAD (`120 / 120` steps)** | `qualified` | Completed `120 / 120` steps on Lambda Inc. `8x H100 80GB SXM5` (`69.41–69.62 GiB` peak VRAM/GPU); 64-window held-out `P_VAL` KLD dropped `0.065062 -> 0.060089` (Step 20, `-7.64%`, `z = +5.34`) `-> 0.057105` (Step 120, **`-12.23%`** cumulative, `z = +2.94` vs. Step 20), `0.0` checkpoint-resume diff, `1.43%` on-policy/raw divergence, frozen `procedural-npk2` codes unchanged (`results/step4_wave1_step120_canary.json`) |
| **Step-5a `543.6B` Discrete QAD Diagnostic (`6` steps)** | `qualified` | Closed cleanly as **`KEEP_CONTINUOUS_ONLY`** (`results/step5_discrete_qad_64_ab_gate.json`): `3,561` tiles flipped (`0.0004%..0.0017%` per-step flip rate, `0.88–0.99 LSB/step`) with `100%` 4-step flip reversal on Steps `4..6`; Wave-1 Step-120 continuous checkpoint retained |
| **Wave-2 Student-OPD (`24 / 24` steps, Skew-JSD)** | `qualified` | Completed `24 / 24` steps (`--aux-bias-gamma 0.0`, `S <= 4096` differentiable indexer bound, `15–16 / 16` live `T=1.0` rollouts accepted per OPD step); `all_passed = True`, `ep8_max_over_mean = 1.899x`, `effective_bpw = 2.670`, `r20_mass = 44.90%`, `recall_32k = 0.8983`, `kld_32k = 0.1241`, `jaccard_drift_pp = 13.23`, exported `manifest_sha256: c16d6220a1a8224b...` (`results/step6_wave2_32k_recall_canary.json`) |
| **Post-QAD Final Two-Yardstick Evaluations** | `qualified` | Sealed Zero-Floor (`929,620` pos): Equal-11 `2K` **`0.058038`** (`-17.60%`), `8K` **`0.051627`** (`-17.16%`), OOD-15 `2K` **`0.077257`** (`-15.29%`), `LongCtx-32K` **`0.106164`**; LIL yardstick (`4,008` pos): Same-Engine Top-128 `2K` **`0.12132`** (`-9.01%`), `8K` **`0.09224`** (`-15.14%`), `OOD-15` **`0.03989`** (`-12.79%`); vs Native FLARE TP4 `2K` **`0.09545`** / `8K` **`0.08463`** (`results/post_qad_*.json`) |
| **Post-QAD LocalSpark v4 / MTP-7 Draft Alignment** | `implemented` | `500 / 500` steps on disjoint `P_DRAFT` (`4.19M` tok, `T=1.0`); exported cryptographically bound `6.699 MiB` adapter bank (`< 15 MiB` budget, `results/step7_draft_t1_acceptance.json`). Standalone LoRA-only stub (without native DeepSeek-V4.1 MTP transformer layer attached) logs `E[tau] = 1.345` analytical / `1.338` MC (`meets_target_floor = false`); full MTP transformer attachment runs during SM120 Flare integration |
| **Live SM120 Flare `v0.7.8` `TP=2` Serving & Release Gate** | `pending` | Live `2x RTX PRO 6000 Blackwell` `TP=2 / DCP=2` throughput benchmarks plus full Agentic multi-turn/tool-call and BFCL release gate (`0` server errors) prior to signing and publishing the `gb202` revision |

## TrellisMX v2 Technical Architecture

TrellisMX v2 replaces LUT-backed or per-`K32` block-scale trellis storage with a register-resident procedural E4M3 codec engineered specifically for SM120 Blackwell QMMA throughput:

1. **Zero-SMEM `procedural NPK 2.0` (`utcvq2-direct-u4096`, `trle-v1`):** Closed tail-biting circular bit-rings of `T = 256` weights (`M = 128` steps, `V = 2` weights/step, `4 rows x 64 K` tile shape) span five rates (`r20` `64 B`, `r25` `80 B`, `r30` `96 B`, `r35` `112 B`, `r40` `128 B`) with constant `U = 4,096` survivor states (`L_r = 12 + k_step`). Each `L_r`-bit window passes through an upper-half multiplicative hash (`h = uint32(w) * 0x61C86A4D + 0x85EBCA6B`) and a 4-register `PAL_HB16` `prmt.b32` half-binade E4M3 map (`71` finite values, `0` reachable NaN encodings). On SM120 silicon, locked `direct` mode executes in **`30` pure-decode SASS ops/8w** (`5.197 Tw/s`, `1,624.2 GB/s`, `3.405 µs/expert` cold GDDR7 at `r25`) vs. `36` ops/8w for `monokor`, avoiding the `r20` ALU bottleneck while staying within `0.032 dB` SQNR (`17.412` vs. `17.444 dB` mean across `r20..r40`).
2. **Unity QMMA Scales (`sfb = 127`) + Per-Row FP16 `s0` + Coupled Hadamard Rotations:** Eliminating per-`K32` UE8M0 CSF weight scales removes scale-unpack traffic inside the QMMA loop (`sfb = 0x7F7F7F7F`, activation `sfa` retained) and absorbs codec gain directly into per-row FP16 epilogue scales `s0` (`217.50 MiB/GPU`, `0.006713 bpw` overhead). Hidden activations use `H512` (`5120 = 10 x 512`), while intermediate activations apply `H128` (`I_tp2 = 1152 = 9 x 128`) strictly online after `SwiGLU_cap10` and fold `H128^T` exclusively into `W2`.
3. **46,080-Matrix Decoupled Cross-Layer MCKP Allocator + `half2` CurveTQ PTQ:** Independent `(r_gate, r_up, r_down)` rate assignments across all `40 x 384 x 3 = 46,080` expert matrices are solved by global cross-layer Lagrangian dynamic programming weighted by Empirical-Bayes-shrunk, cross-fitted sensitivities and layer-level routed-expert Fisher KLD (`5`-bootstrap exact agreement `93.72%`, within-one-rate `99.96%`). Exact `half2` (`HMNMX2`) CurveTQ Viterbi (`max_rel_mse = 4.022e-06` vs. FP32, `100%` closure/determinism/idempotence) combines with ESS-clipped KL-LDLQ (`clip <= 8.0x`, cross-seed `rho >= 0.997`), LLVQ Alg. 3 Hessian-metric `s0` projection, and 85/15 held-out-guarded parallel coupled `W2`.
4. **Sub-0.001-bpw Dense & Residual Upgrades:** Adds un-rotated dense MXFP8 per-row FP16 `s0_dense` (`< 5 MiB` total) and a per-layer Rank-64 BF16 MoE residual sidecar (`25.00 MiB/GPU` sharded pre-AllReduce, `0.0008 bpw`) alongside an optional zero-VRAM host-RAM Dual-Trellis Engram v2 path.
5. **SM120 Fused Kernels & Zero-Host-Expert `TP=2` / `DCP=2` Runtime Integration:** Fused decode (`<= 128` GPR, `0 B` spills, `0` hot-loop `MOV R, UR`, `0.00e+00` GEMM error), warpgroup-specialized prefill (`setmaxnreg 40 / 232`, `168` ptxas GPR, `0 B` spills, `0 STL/LDL`), `16/16` verified `mxf8f6f4` scale selectors, Hardware Copy Engine DMA + Stream MemOps + `184+4` SM Green Context partitioning (`188`-SM GB202), and Flare `v0.7.8` hybrid `DCP=2` mirroring + marginal-cost verification scheduling.

## Step-0 PTQ & Post-QAD Fidelity Results (Two-Yardstick Honest Reporting)

Both the raw **Step-0 PTQ checkpoint** (`achieved_bpw = 2.444994`, manifest SHA-256 `120b3542e192795d...`, `15,981.11 s` on Lambda Inc. `8x H100 SXM5`) and the final **Post-QAD checkpoint** (Wave-1 `120` continuous steps + Wave-2 `24` Student-OPD steps, zero discrete bit-ring flips, manifest SHA-256 `c16d6220a1a8224b...`) are reported side by side across both independent evaluation yardsticks.

### 1. LIL Cross-Yardstick Evaluation (`ref_1214_eval_pack.pt` & `ood_raw_text_15doc_pack.pt`)

![LIL Cross-Yardstick Step-0 PTQ and Post-QAD Comparison](assets/lil_yardstick_comparison.png)

Evaluated across all `39` unique documents (`16` `2k_prefill_s16`, `8` `8k_prefill_s64`, `15` `ood_raw_text`; `632.88 s` Step-0 / `640.65 s` Post-QAD with `qad_override_layers = 40`) with zero-floor same-engine full-vocabulary (`129,280`) scoring, same-engine Top-128 lumped scoring, cross-engine vs. Packed B200 teacher, and cross-engine vs. Native FLARE TP4 (including exact teacher-vs-reference engine floors). Third-party reference figures published on the identical LIL packs are listed strictly as reference anchors:

| Evaluation Suite & Comparison Basis | bpw | Step-0 PTQ KLD | Post-QAD KLD (Delta vs. Step-0) | Post-QAD 95% CI | Post-QAD Top-1 | Post-QAD TV95 | Post-QAD PPL (`T -> S`) |
|---|---:|---:|---|---|---:|---:|---|
| **`2k_prefill_s16` (`16` docs, `2,032` pos)** | | | | | | | |
| TrellisMX v2 — Same-Engine Full-Vocab (`129,280`) | `2.445` | `0.14671` | `0.15138` (`+3.18%`) | `[0.07501, 0.25024]` | `88.39%` | `0.08531` | `6.3345 -> 5.5389` (`0.8744x`) |
| TrellisMX v2 — Same-Engine Top-128 Lumped | `2.445` | `0.13333` | **`0.12132`** (**`-9.01%`**) | `[0.07071, 0.17977]` | `88.39%` | `0.08409` | `p_cov 99.01% / q_cov 98.59%` |
| TrellisMX v2 — vs. Packed B200 Teacher | `2.445` | `0.11763` | **`0.10831`** (**`-7.93%`**) | `[0.06936, 0.15096]` | `88.19%` | `0.08376` | Teacher-vs-B200 floor `0.06743` |
| TrellisMX v2 — vs. Native FLARE TP4 | `2.445` | `0.10707` | **`0.09545`** (**`-10.85%`**) | `[0.05164, 0.14428]` | `87.89%` | `0.08165` | Teacher-vs-Native floor `0.07181` |
| *Third-party ref: BVT3 PTQ (Eidonix/LIL)* | *`2.420`* | *`0.15312`* | *—* | *—* | *—* | *—* | *Published Step-0 Top-128 ref* |
| *Third-party ref: BVT v3.2 Step-0 PTQ (LIL)* | *`2.500`* | *`0.14440`* | *—* | *—* | *—* | *—* | *Published Step-0 Top-128 ref (`+0.055 bpw`)* |
| *Third-party ref: LIL v8 TrellisMX Post-QAD* | *`2.500`* | *—* | *`0.09900`* | *—* | *—* | *—* | *Published Post-QAD Top-128 ref (`+0.055 bpw`)* |
| **`8k_prefill_s64` (`8` docs, `1,016` pos)** | | | | | | | |
| TrellisMX v2 — Same-Engine Full-Vocab (`129,280`) | `2.445` | `0.11554` | **`0.09886`** (**`-14.44%`**) | `[0.03588, 0.17463]` | `89.86%` | `0.07282` | `4.7085 -> 4.3483` (`0.9235x`) |
| TrellisMX v2 — Same-Engine Top-128 Lumped | `2.445` | `0.10870` | **`0.09224`** (**`-15.14%`**) | `[0.03505, 0.15996]` | `89.86%` | `0.07146` | `p_cov 99.16% / q_cov 98.76%` |
| TrellisMX v2 — vs. Packed B200 Teacher | `2.445` | `0.11414` | **`0.09563`** (**`-16.22%`**) | `[0.03687, 0.16444]` | `89.86%` | `0.07360` | Teacher-vs-B200 floor `0.07145` |
| TrellisMX v2 — vs. Native FLARE TP4 | `2.445` | `0.10566` | **`0.08463`** (**`-19.90%`**) | `[0.03482, 0.14312]` | **`90.45%`** | `0.07066` | Teacher-vs-Native floor `0.06809` |
| *Third-party ref: BVT3 PTQ (Eidonix/LIL)* | *`2.420`* | *`0.15427`* | *—* | *—* | *—* | *—* | *Published Step-0 Top-128 ref* |
| *Third-party ref: BVT v3.2 Step-0 PTQ (LIL)* | *`2.500`* | *`0.13360`* | *—* | *—* | *—* | *—* | *Published Step-0 Top-128 ref (`+0.055 bpw`)* |
| *Third-party ref: LIL v8 TrellisMX Post-QAD* | *`2.500`* | *—* | *`0.08890`* | *—* | *—* | *—* | *Published Post-QAD Top-128 ref (`+0.055 bpw`)* |
| **`ood_raw_text` (`15` docs, `960` pos)** | | | | | | | |
| TrellisMX v2 — Same-Engine Full-Vocab (`129,280`) | `2.445` | `0.04812` | **`0.04219`** (**`-12.33%`**) | `[0.02866, 0.05932]` | **`93.02%`** | `0.06153` | `3.8556 -> 3.8872` (`1.0082x`) |
| TrellisMX v2 — Same-Engine Top-128 Lumped | `2.445` | `0.04574` | **`0.03989`** (**`-12.79%`**) | `[0.02702, 0.05640]` | **`93.02%`** | `0.06051` | `p_cov 98.50% / q_cov 98.19%` |
| TrellisMX v2 — vs. Packed B200 Teacher | `2.445` | `0.04730` | **`0.04113`** (**`-13.05%`**) | `[0.02809, 0.05706]` | `92.29%` | `0.06160` | Teacher-vs-B200 floor `0.01300` |
| *Third-party ref: BVT3 PTQ (Eidonix/LIL)* | *`2.420`* | *`0.05190`* | *—* | *—* | *`90.0%`* | *—* | *Published Step-0 Top-128 ref* |
| *Third-party ref: BVT v3.2 Step-0 PTQ (LIL)* | *`2.500`* | *`0.04197`* | *—* | *—* | *—* | *—* | *Published Step-0 Top-128 ref (`ood_16 0.04840`)* |
| *Third-party ref: BVT v3.2 Post-QAD (LIL, 1,024 steps)* | *`2.500`* | *—* | *`0.0346–0.0354`* | *—* | *—* | *—* | *Published live FLARE (`268.4M` tok full-weight QAD)* |

Post-QAD (`120` Wave-1 continuous steps + `24` Wave-2 Student-OPD steps, zero discrete bit flips) reduces Same-Engine Top-128 KLD by **`-9.01%`** on `2k_prefill_s16` (`0.13333 -> 0.12132`), **`-15.14%`** on `8k_prefill_s64` (`0.10870 -> 0.09224`), and **`-12.79%`** on `ood_raw_text` (`0.04574 -> 0.03989`, `93.02%` Top-1, `code_python` `0.01836` at `98.44%` Top-1). Against the Native FLARE TP4 reference, Post-QAD reaches **`0.09545`** on `2K` (`-10.85%`) and **`0.08463`** on `8K` (`-19.90%`, below completed `LIL v8 2.50` `8K` `0.0889` at `-0.055 bpw` lower bitrate). On `2k_prefill_s16` Same-Engine Full-Vocab (`129,280`), a small tail mass shift raises mean full-vocab KLD (`0.14671 -> 0.15138`, `+3.18%`) even while Top-128 KLD (`-9.01%`), Top-1 (`+0.50 pp`), and TV95 (`0.0899 -> 0.0853`) all improve; the easy 7-doc subset records `0.05887` full-vocab / `0.05790` Top-128.

### 2. Sealed Zero-Floor Multi-Domain Evaluation (`Equal-11 2K/8K`, `OOD-15 2K`, & `LongCtx-32K`)

![Equal-11 2K/8K and OOD-15 Zero-Floor KLD Breakdown](assets/equal11_zerofloor_breakdown.png)

All suites below enforce exact equal domain weighting (`1/11` per Equal-11 domain, `1/15` per OOD-15 domain), `0.0%` 13-gram overlap with `P_CAL`, single-window forward passes, full `129,280`-vocabulary FP64 softmax KLD, exact zero-floor teacher self-check (`0.000000`), bit-exact `r0_repeat_abs_diff = 0.0`, and shift-1 canary validation:

| Sealed Suite | Windows / Pos | Step-0 Mean KLD | Post-QAD Mean KLD (Delta) | Post-QAD BCa 95% CI | Post-QAD Med / P90 / P99 | Post-QAD Top-1 (Delta) | Post-QAD PPL Ratio (`T -> S`) |
|---|---:|---:|---|---|---|---:|---|
| **`equal11_2k`** (`11` dom x `8`) | `88` / `180,136` | `0.070432` | **`0.058038`** (**`-17.60%`**) | `[0.052320, 0.065273]` | `0.00904 / 0.14265 / 0.74308` | **`92.40%`** (`+1.01 pp`) | `0.9885x` (`3.4584 -> 3.4187`) |
| **`equal11_8k`** (`11` dom x `4`) | `44` / `360,404` | `0.062318` | **`0.051627`** (**`-17.16%`**) | `[0.043761, 0.061564]` | `0.01124 / 0.12518 / 0.60974` | **`92.21%`** (`+1.06 pp`) | `0.9950x` (`3.8466 -> 3.8274`) |
| **`ood15_2k`** (`15` dom x `2`) | `30` / `61,410` | `0.091202` | **`0.077257`** (**`-15.29%`**) | `[0.068836, 0.087590]` | `0.02535 / 0.18718 / 0.79389` | **`89.92%`** (`+1.26 pp`) | `1.0072x` (`4.9147 -> 4.9499`) |
| **`longctx_32k`** (`DSA topk=512`) | `10` / `327,670` | — | **`0.106164`** | `[0.086068, 0.128297]` | `0.03726 / 0.24816 / 1.10504` | **`88.00%`** | `1.0675x` (`4.3941 -> 4.6909`) |

Per-domain Step-0 -> Post-QAD KLD across all 11 Equal-11 domains (`equal11_2k` / `equal11_8k`):

| Domain | `equal11_2k` (S0 -> Post-QAD) | `equal11_8k` (S0 -> Post-QAD) | Domain | `equal11_2k` (S0 -> Post-QAD) | `equal11_8k` (S0 -> Post-QAD) |
|---|---:|---:|---|---:|---:|
| `agentic` | `0.03637 -> 0.03145` | `0.01208 -> 0.00992` | `multilingual` | `0.16366 -> 0.13330` | `0.16153 -> 0.12835` |
| `chat` | `0.04379 -> 0.03266` | `0.03750 -> 0.02765` | `pretrain` | `0.06250 -> 0.05033` | `0.04799 -> 0.03977` |
| `code` | `0.07316 -> 0.06571` | `0.07708 -> 0.06891` | `safety` | `0.05635 -> 0.03922` | `0.04770 -> 0.03317` |
| `legal` | `0.06585 -> 0.05606` | `0.04797 -> 0.04048` | `science` | `0.08373 -> 0.06995` | `0.06714 -> 0.05734` |
| `longctx` | `0.07407 -> 0.06021` | `0.06814 -> 0.05724` | `swe` | `0.05419 -> 0.04708` | `0.06434 -> 0.05726` |
| `math` | `0.06109 -> 0.05243` | `0.05404 -> 0.04782` | **Equal-11 Mean** | **`0.07043 -> 0.05804`** | **`0.06232 -> 0.05163`** |

Per-domain Post-QAD KLD across all 15 unseen OOD-15 domains (`ood15_2k`, `2` windows each, all 15 domains improved vs. Step-0): `mechanical_aerospace` `0.03897` (`0.05021`), `earth_climate_science` `0.05234` (`0.05972`), `materials_chemistry` `0.05733` (`0.06415`), `linguistics_grammar` `0.06442` (`0.07527`), `economics_policy` `0.06531` (`0.07536`), `philosophy_ethics` `0.06563` (`0.07704`), `biomedical_clinical` `0.06786` (`0.08703`), `patents_ip` `0.07018` (`0.08775`), `music_art_theory` `0.07073` (`0.08409`), `electrical_engineering` `0.07941` (`0.09243`), `classical_literature` `0.08778` (`0.10449`), `financial_filings` `0.08897` (`0.10018`), `historical_archives` `0.09584` (`0.11221`), `agriculture_ecology` `0.11566` (`0.13609`), `astronomy_astrophysics` `0.13843` (`0.16200`). On `LongCtx-32K` (`327,670` pos), post-QAD records `0.10616` KLD with `pos <= 1024` KLD `0.11636` vs. `pos > 1024` KLD `0.10584` (zero context-length degradation) and DSA indexer recall `0.8257` overall / `0.8207` on `pos > 1024` (below the `0.95` strict recall target because the Wave-2 differentiable indexer loss was bounded to `S <= 4096` for 80 GiB VRAM safety).

## 46,080-Matrix Cross-Layer MCKP Allocation & PTQ Diagnostics

![46,080-Matrix Cross-Layer MCKP Bit Allocation and SQNR Profile](assets/mckp_allocation_and_sqnr.png)

The global cross-layer Lagrangian DP allocator (`allocation_sha256: 69907818298226a4...`) automatically concentrates higher rates into early/middle high-Fisher-KLD layers (`L0–L13` averaging `2.80–2.96 bpw`, peaking at Layer `7` at `2.9568 bpw`) and down-projections (`down 2.6282 bpw` vs. `up 2.3567 bpw` and `gate 2.3299 bpw`), compressing lower-sensitivity late layers (`L26–L39` at `2.03–2.12 bpw`) to hit **`2.444994 bpw`** (`0.000006 bpw` from the `2.445 bpw` target):

- **Rate allocation counts (`46,080` matrices):** `r20`: `27,393` (`59.45%`), `r25`: `6,596` (`14.31%`), `r30`: `5,548` (`12.04%`), `r35`: `3,472` (`7.53%`), `r40`: `3,071` (`6.66%`).
- **Bootstrap stability (`5` resamples):** `93.72%` mean exact rate agreement (`90.78%` minimum), `99.96%` within-one-rate agreement.
- **40-layer SQNR & Hessian-weighted H-SQNR:** raw SQNR `gate 12.684 dB` / `up 12.840 dB` / `down 14.036 dB`; H-SQNR `gate 18.819 dB` / `up 17.962 dB` / `down 18.691 dB`; parallel coupled `W2` accepted on `4.59%` of experts overall (`34.38%` in Layer 0, `30.08%` in Layer 39).

## Zero-Leakage OPD, QAD, & Sealed Evaluation Datasets (`qualified`)

![OPD and QAD Dataset Composition and Zero-Leakage Pipeline](assets/qad_opd_dataset_composition.png)

All splits (`schema_version: trellismx.v2.disjoint-splits.v1`, `seed = 20261223`) are constructed by Union-Find clustering (`64,587` clean rows -> `64,001` clusters, `546` multi-row clusters, max cluster size `4`) followed by `<= 1%` 13-gram decontamination against all `891,111` unique sealed evaluation 13-grams (`2,213` boilerplate 13-grams excluded; `19,583` overlapping rollout docs, `284` repetition-loop docs, and `1,393` overlapping raw docs rejected):

- **Zero ShareAlike license hygiene:** All `2,338` ShareAlike rows (`10,703,429` tokens / `10.70M`) in upstream prompt sources were excluded prior to split assembly, leaving **`0` ShareAlike rows (`0` tokens)** retained.
- **`P_QAD` (`124,518,400` tokens / `124.5M`):** `55%` on-policy `T=1.0` rollouts (`68,485,120` tokens; `72,220,672` collected with headroom) + `45%` clean raw Equal-11 complement (`56,033,280` tokens: `14%` pretraining, `7%` raw code, `7%` multilingual, `6%` legal, `3.67%` safety, `3.67%` science, `3.66%` long-context). Length mixture: `25%` long `8K–16K` (`31,129,600` tokens: `1,900` x `8192` + `950` x `16384`) + `75%` short `2K–4K` (`93,388,800` tokens: `22,800` x `2048` + `11,400` x `4096`). Domain caps satisfied strictly on token share: `swe = 11.65%` (`<= 12%`), `tool_agentic = 1.62%` (`<= 13%`).
- **Disjoint auxiliary splits:** `P_CAL` (`1,048,576` tokens, `512 x 2048`, `868` train / `147` W2-guard clusters, `swe 11.43%`, `tool_agentic 12.38%`), `P_VAL` (`524,288` tokens, `256 x 2048`), `P_DRAFT` (`4,194,304` tokens, `1,024 x 4096`).
- **Sealed evaluation packs:** `Equal-11 2K` (`88 x 2048 = 180,224` tokens, SHA-256 `85afdce8...`), `Equal-11 8K` (`44 x 8192 = 360,448` tokens, SHA-256 `4937929b...`), `OOD-15 2K` (`30 x 2048 = 61,440` tokens, SHA-256 `f8a2f0ec...`), `LongCtx-32K` (`10 x 32768 = 327,680` tokens, SHA-256 `49c53462...`).

## Wave-1 Continuous QAD, Discrete Gate & Wave-2 Student-OPD Telemetry (`qualified`)

![Wave-1 8x H100 QAD Training Dynamics](assets/qad_training_dynamics.png)

All 8 stages of the `8x H100 80GB SXM5` pipeline completed cleanly (all final receipts live in `results/` and are reflected on [`trellismx.ngrok.app`](https://trellismx.ngrok.app)):

- **Wave-1 Continuous QAD (`120 / 120` steps, `qualified`):** `8K–16K` tiled Cut Cross-Entropy + `SmoothNucleusTV` + `HMSE`, updating orthogonal `[1, 32]` MXFP8-STE dense carriers (`lr = 5e-6`) and per-expert FP16 `s0` (`lr = 1.5e-4`) with `s0_dense`, FP32-forward norms, mHC, sinks, Rank-64 sidecar, and `procedural-npk2` routed-expert bit-rings frozen (`EP=8`, `69.41–69.62 GiB` peak VRAM/GPU, `1` spike skip across `120` steps, run-low batch KL `0.035038` at Step `92`). Held-out 64-window `P_VAL` KLD dropped **`0.065062 -> 0.060089`** (Step 20, `-7.64%`, `z = +5.339`, `p < 5e-8`, `HMSE` grad share `1.12%`, on-policy/raw divergence `0.06%`) **`-> 0.057105`** (Step 120, **`-12.23%`** cumulative / `-0.007957` nats, `-5.13%` / `z = +2.938` vs. resumed Step 20 `0.060190`, `1.43%` on-policy/raw divergence, **`0.0` bit-exact checkpoint-resume diff** across all 40 layers via `_DeterministicSlotTokenSumFn`, `frozen_codes_unchanged = True`, `all_passed = True`; [`results/step4_wave1_step120_canary.json`](results/step4_wave1_step120_canary.json)).
- **Step-5a `543.6B` Discrete QAD Diagnostic (`6` steps -> `KEEP_CONTINUOUS_ONLY`):** Streamed per-layer `dL/dW_rot` into NUMA-local pinned host RAM `int8 dW` accumulators (`59.58–60.42 GiB` GPU VRAM, `S3R-EC` + QuEST STE + `half2` windowed re-Viterbi at `tau = 0.05` hysteresis). At `dw_scale = 4*sigma_R/127` (`0.88–0.99 LSB/step`), per-step flip rates stayed at `0.0004%..0.0017%` (`3,561` total tiles flipped across 6 steps) with `100%` 4-step reversal oscillation on Steps `4..6`; the fail-closed gate closed cleanly as **`KEEP_CONTINUOUS_ONLY`** ([`results/step5_discrete_qad_64_ab_gate.json`](results/step5_discrete_qad_64_ab_gate.json), [`results/step5_discrete_diagnostic_metrics.json`](results/step5_discrete_diagnostic_metrics.json)), retaining the Wave-1 Step-120 checkpoint.
- **Wave-2 Student-OPD (`24 / 24` steps, `qualified`):** Hardened with three runtime fixes backported in `qad/wave2_student_opd.py` and `qad/student_ds41_v2.py`: freezing DeepSeek's pretrained `e_score_correction_bias` (`--aux-bias-gamma 0.0`) to stop single-document bang-bang router drift, bounding differentiable indexer capture to `S <= 4096` (using the `no_grad` top-K path on `8K`/`16K` anchors) to eliminate `16K` recompute OOM, and aggregating EP8 load balance per EP rank with baseline-anchored EP8/32K-recall guards plus HMSE/grad-norm spike skipping. Achieved `15–16 / 16` accepted live `T=1.0` student rollouts on every OPD step (`Step 16 OPD KL = 0.03386`), passed all final canaries (`all_passed = True`, `ep8_max_over_mean = 1.899x`, `effective_bpw = 2.670`, `r20_mass = 44.90%`, `recall_32k = 0.8983`, `kld_32k = 0.1241`, `jaccard_drift_pp = 13.23`), and exported the 80-shard `TP=2` final checkpoint (`manifest_sha256: c16d6220a1a8224b...`; [`results/step6_wave2_32k_recall_canary.json`](results/step6_wave2_32k_recall_canary.json), [`results/wave2_opd_metrics.json`](results/wave2_opd_metrics.json), [`results/wave2_final_manifest.json`](results/wave2_final_manifest.json)).
- **Post-QAD Draft Alignment (`500 / 500` steps, `implemented`):** Exported the cryptographically bound `6.699 MiB` step-indexed `MTP-D` + `pre_mtp0` adapter bank (`< 15 MiB` budget) bound to `c16d6220a1a8224b...` ([`results/step7_draft_t1_acceptance.json`](results/step7_draft_t1_acceptance.json)). Evaluated standalone without the native DeepSeek-V4.1 MTP transformer layer attached, the LoRA-only stub logs `E[tau] = 1.345` analytical / `1.338` MC at `T=1.0`; attaching the native MTP layer occurs during live SM120 Flare `v0.7.8` integration.

## Repository Layout

- [`spec/npk2_lock.json`](spec/npk2_lock.json): Hardware-locked `procedural-npk2` (`utcvq2-direct-u4096`, `trle-v1`) manifest and SHA-256 lock.
- [`docs/`](docs/): Present-state codec specification ([`PROCEDURAL_NPK2_SPEC.md`](docs/PROCEDURAL_NPK2_SPEC.md)), Gate-0 SM120 silicon verification ledger ([`GATE0_SM120_SILICON_VERIFICATION.md`](docs/GATE0_SM120_SILICON_VERIFICATION.md)), end-to-end technical notes ([`TRELLISMX_V2_TECHNICAL_NOTES.md`](docs/TRELLISMX_V2_TECHNICAL_NOTES.md)), and field-tested QAD/OPD engineering guide ([`QAD_DOS_AND_DONTS.md`](docs/QAD_DOS_AND_DONTS.md)).
- [`data/`](data/): Union-Find deduplication, `55/45` Equal-11 split builder (`build_disjoint_splits.py`), `124.5M`-token `P_QAD` expander (`expand_qad_150m.py`), sealed evaluation builder (`build_equal11_eval.py`), and fail-closed zero-leakage verifier (`verify_zero_leakage.py`).
- [`encoder/`](encoder/): `procedural-npk2` reference oracle (`npk2_spec.py`, `npk2_ref_oracle.py`), `half2` (`HMNMX2`) CurveTQ Viterbi CUDA extension (`viterbi_npk2.py`, `csrc/npk2_viterbi_half2.cu`), Hessian/Fisher capture (`hessian_capture.py`), global 3-matrix Lagrangian DP allocator (`allocate_3matrix_dp.py`), coupled `W2` LDLQ (`coupled_w2_ldlq.py`), dense/sidecar init (`dense_sidecar_init.py`), 8x H100 PTQ driver (`run_8xh100_ptq.py`), and zero-floor evaluators (`eval_kld_zerofloor.py`, `eval_lil_yardstick_zerofloor.py`).
- [`qad/`](qad/): EP=8 DeepSeek-V4.1 student (`student_ds41_v2.py`), tiled Cut Cross-Entropy (`tiled_kl_cce.py`), Wave-1 continuous QAD (`wave1_continuous_qad.py`, `run_wave1_qad.py`), CPU-offloaded FP32 AdamW (`cpu_offload_adamw.py`), `S3R-EC` + QuEST STE CUDA extension (`csrc/s3r_ec_quest_ste.cu`, `discrete_windowed_qad.py`, `discrete_ab_gate.py`, `run_discrete_qad.py`), Wave-2 student OPD (`wave2_student_opd.py`, `run_wave2_opd.py`), and post-QAD `HSM + HSGD` / `MTP-D` draft alignment (`hsm_hsgd_draft_align.py`, `mtp_d_adapters.py`, `run_draft_align.py`).
- [`kernels_sm120/`](kernels_sm120/): SM120 `UTCVQ2-E4M3` PTX intrinsics (`npk2_ptx_intrinsics.py`), fused decode (`npk2_sm120_decode.py`), warpgroup prefill (`npk2_sm120_prefill.py`), epilogue/Rank-64 sidecar (`npk2_epilogue_sidecar.py`), CE DMA + Stream MemOps + `184+4` Green Context AllReduce (`ce_greenctx_allreduce.py`), and static PDL barrier auditor (`pdl_megakernel_audit.py`, `EXISTING_FLARE_FEATURES_AUDIT.md`).
- [`flare_integration/`](flare_integration/): Coordinated Flare v3 declaration schema (`hi_v3_schema.py`), hybrid `DCP=2` mirroring & marginal-cost verify spec/simulator (`hi_dcp2_mirror_and_verify.md`, `hi_marginal_verify_sim.py`), draft-token Engram prefetch (`engram_v2_prefetch.py`), FlashInfer `b12x` adapter & custom op (`fi_npk2_adapter.py`, `fi_npk2_custom_op.py`, `FI_PATCH_PLAN.md`), `hyperflare-recipes` wiring (`hr_ds41_npk2_recipe.py`, `HR_EXPORT_WIRING.md`), and 2-layer AOT preflight (`preflight_2layer_aot.py`).
- [`scripts/`](scripts/): Resumable 8-stage 8x H100 pipeline runner ([`run_h100_full_pipeline.sh`](scripts/run_h100_full_pipeline.sh)) and release-ledger / chart refresher ([`refresh_release_results.py`](scripts/refresh_release_results.py)).
- [`results/`](results/): Machine-readable JSON manifests, receipts, allocation ledgers, Step-0 zero-floor & LIL-yardstick reports, and live QAD telemetry ([`trellismx_v2_release_summary.json`](results/trellismx_v2_release_summary.json)).
- [`assets/`](assets/): Publication charts for architecture, LIL cross-yardstick comparison, Equal-11/OOD-15 breakdown, MCKP allocation/SQNR, dataset composition, and QAD dynamics.
- [`tests/`](tests/): Full `113`-test pytest suite plus fail-closed SM120 silicon verification harness (`verify_gpu3_e2e_parity.py`).

## Reproduction Commands

```bash
# 1. Verify all unit tests (CPU + GPU hooks where available)
pytest -q tests/

# 2. Run fail-closed Gate-0 SM120 silicon verification on one isolated RTX PRO 6000 Blackwell GPU
CUDA_VISIBLE_DEVICES=0 python3 tests/verify_gpu3_e2e_parity.py

# 3. Dry-run the 8-stage 8x H100 PTQ -> QAD -> OPD -> Draft -> Eval pipeline
TRELLISMX_ROOT=./work bash scripts/run_h100_full_pipeline.sh --dry-run

# 4. Run full 8-stage pipeline on 8x H100 80GB SXM5 inside detached tmux
TRELLISMX_ROOT=./work \
TRELLISMX_MODEL_DIR=./work/models/DeepSeek-V4.1-Flash-1214 \
TRELLISMX_ROLLOUTS_DIR=./work/datasets/dsv41_opd_t1_rollouts/data \
bash scripts/run_h100_full_pipeline.sh --tmux

# 5. Refresh release summary JSON and re-render charts after post-QAD / SM120 evals finish
python3 scripts/refresh_release_results.py \
  --summary results/trellismx_v2_release_summary.json \
  --post-qad-dir ./evals \
  --wave1-progress results/wave1_live_progress.json
```

## Credits

- **Compute donation:** **Lambda Inc.** ([`lambda.ai`](https://lambda.ai)) generously donated the **8x NVIDIA H100 80GB SXM5** GPU compute used for dataset preparation, Stage-0 Hessian and Fisher calibration, 40-layer PTQ encoding, sealed zero-floor and LIL-yardstick evaluation, and QAD/OPD training.
- **Base model:** **DeepSeek AI** ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT License) — base 40-layer Sparse-MLA, 384-expert MoE, Engram tables, vision tower, and tokenizer.
- **Model recipes, SM120 kernels, evaluation packs, and Flare release architecture:** **Local Inference Lab & Luke Alonso (`lukealonso`)** — [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) (Apache-2.0), [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer) / `b12x` SM120 Blackwell kernels (Apache-2.0), `llm-inference-bench`, LIL evaluation packs (`ref_1214_eval_pack.pt`, `ood_raw_text_15doc_pack.pt`) used for honest cross-yardstick reporting, and the Flare multi-branch release architecture.
- **Serving runtime, PCIe collectives, and kernel engineering:** **NVIDIA Hyperflare** ([`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference), Apache-2.0) & **Martin Vit (`voipmonitor`)** — native Rust Flare serving runtime, SM120 PCIe collectives, and kernel engineering.
- **Circular Viterbi quantization inspiration and Step-0 PTQ reference baselines:** **Derek / D-Rock** ([`eidonix-ai/bvt`](https://github.com/eidonix-ai/bvt), Apache-2.0) — open-source BVT circular Viterbi quantization inspiration and public Step-0 PTQ reference baselines on the LIL evaluation packs.
- **Quantization and microscaling foundations:** **QTIP** (Tseng et al., NeurIPS 2024), **ExLlamaV3 / EXL3** (`turboderp`, MIT License), **GPTQ**, **QuIP / QuIP#**, **QuaRot / SpinQuant**, and the **OCP Microscaling (MX) specification** — trellis quantization, LDLQ/Hessian compensation, Hadamard rotation, and E4M3/MXFP8/MXFP4 foundations.
- **Upstream prompt datasets:** **NVIDIA Nemotron open post-training datasets** ([`nvidia/Nemotron-Post-Training-Dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2), [`nvidia/Nemotron-Cascade-2-SFT-Data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data), [`nvidia/Nemotron-Cascade-2-RL-data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-RL-data)) — upstream prompt sources, with all `2,338` ShareAlike rows (`10.70M` tokens) strictly excluded so `0` ShareAlike rows remain.
- **TrellisMX v2 (`procedural NPK 2.0`) codec, allocator, PTQ/QAD/OPD trainer, SM120 kernels, datasets, and evaluation:** **Brandon M. Music (Local Inference Lab)** — `TrellisMX v2`, `procedural NPK 2.0` (`utcvq2-direct-u4096` / `trle-v1`), `half2` (`HMNMX2`) CurveTQ Viterbi engine, 46,080-matrix decoupled cross-layer MCKP allocator, coupled `W2` LDLQ, SM120 PTX/CuTe-DSL fused decode and prefill kernels, 8x H100 EP=8 QAD/OPD trainer, zero-leakage `124.5M`-token `P_QAD` + sealed `Equal-11` / `OOD-15` / `LongCtx-32K` datasets, and end-to-end verification and evaluation.
