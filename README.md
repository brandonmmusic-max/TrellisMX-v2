# TrellisMX v2 (`procedural NPK 2.0`)

**Zero-SMEM `UTCVQ2-E4M3` Circular Trellis Quantization (`utcvq2-direct-u4096`, `trle-v1`, `2.444994 bpw`) for DeepSeek-V4.1-Flash-1214 on 2x NVIDIA RTX PRO 6000 Blackwell (`SM120` `TP=2` / `DCP=2`)**

TrellisMX v2 (`procedural NPK 2.0`, schema `trellismx.v2.procedural-npk2.v3`, machine label `procedural-npk2`) is a closed tail-biting circular trellis quantization codec, decoupled 46,080-matrix cross-layer PTQ allocator, `8K–16K` QAD/OPD training stack, and SM120 Blackwell PTX/CuTe-DSL kernel suite targeting **DeepSeek-V4.1-Flash-1214** (`40` layers, `384` routed experts, `H = 5120`, `I = 2304`) with `100%` VRAM-resident experts (`77.424 GiB/GPU`, zero host-expert offloading, `>= 14.5M` pure-VRAM `DCP=2` KV capacity) across **2x NVIDIA RTX PRO 6000 Blackwell (`96 GiB` each, `SM120` `GB202`, `TP=2`, `DCP=2`)**.

Dataset preparation, Stage-0 Hessian and Fisher calibration, 40-layer PTQ encoding, sealed zero-floor and LIL-yardstick evaluations, and QAD/OPD training compute (`8x NVIDIA H100 80GB SXM5`) was generously donated by **Lambda Inc.**

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), Local Inference Lab & Luke Alonso (`lukealonso`, `hyperflare-recipes`, `flashinfer`/`b12x`, `llm-inference-bench`, LIL evaluation packs), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`) & Martin Vit (`voipmonitor`), Derek / D-Rock (`eidonix-ai/bvt`), QTIP, ExLlamaV3 / EXL3, GPTQ, QuIP / QuIP#, QuaRot / SpinQuant, OCP Microscaling (MX), NVIDIA Nemotron open post-training datasets, and compute donated by Lambda Inc. See [Credits](#credits) and [`CREDITS.md`](CREDITS.md).

> **Locked codec manifest, live telemetry, Hugging Face repositories & ground-truth ledger:** The hardware-locked codec specification lives at [`spec/npk2_lock.json`](spec/npk2_lock.json) (`SHA-256: e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25`, variant `utcvq2-direct-u4096`, `M_CONST=0x61C86A4D`, `C_CONST=0x85EBCA6B`, layout `trle-v1`). Live training telemetry and Bayesian `kld-1` / SM120 `tp-1` projections run at [`trellismx.ngrok.app`](https://trellismx.ngrok.app). The companion Hugging Face Flare model card lives at [`brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare`](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare) and the public zero-ShareAlike OPD/QAD splits plus sealed evaluation suites live at [`brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset`](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset). All verified metrics, allocation hashes, dataset counts, and Wave-1 Step-120 canary telemetry reside in [`results/trellismx_v2_release_summary.json`](results/trellismx_v2_release_summary.json). Full mathematical, silicon, and engineering notes are documented in [`docs/PROCEDURAL_NPK2_SPEC.md`](docs/PROCEDURAL_NPK2_SPEC.md), [`docs/GATE0_SM120_SILICON_VERIFICATION.md`](docs/GATE0_SM120_SILICON_VERIFICATION.md), and [`docs/TRELLISMX_V2_TECHNICAL_NOTES.md`](docs/TRELLISMX_V2_TECHNICAL_NOTES.md).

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
| **Step-5a `543.6B` Discrete QAD & Wave-2 Student-OPD** | `in-progress` | `543.6B` windowed discrete QAD (`32` steps, `tau = 0.05` hysteresis, `>= 3%` `2K`/`OOD` A/B gate) followed by Wave-2 Student-OPD (`24` steps, Skew-JSD, `32K` DSA recall `> 0.95`) |
| **Post-QAD Final Evals (`2K`, `8K`, `OOD-15`, `32K`, LIL)** | `pending` | Full zero-floor and LIL-yardstick post-QAD sweep; ingested automatically via `scripts/refresh_release_results.py` |
| **Post-QAD LocalSpark v4 / MTP-7 Draft Alignment** | `pending` | `HSM + HSGD` + `MTP-D` (`< 15 MiB`) alignment on disjoint `P_DRAFT` at `T=1.0` after final QAD weights lock |
| **Live SM120 Flare `v0.7.8` `TP=2` Serving & Release Gate** | `pending` | Live `2x RTX PRO 6000 Blackwell` `TP=2 / DCP=2` throughput benchmarks plus full Agentic multi-turn/tool-call and BFCL release gate (`0` server errors) |

## TrellisMX v2 Technical Architecture

TrellisMX v2 replaces LUT-backed or per-`K32` block-scale trellis storage with a register-resident procedural E4M3 codec engineered specifically for SM120 Blackwell QMMA throughput:

1. **Zero-SMEM `procedural NPK 2.0` (`utcvq2-direct-u4096`, `trle-v1`):** Closed tail-biting circular bit-rings of `T = 256` weights (`M = 128` steps, `V = 2` weights/step, `4 rows x 64 K` tile shape) span five rates (`r20` `64 B`, `r25` `80 B`, `r30` `96 B`, `r35` `112 B`, `r40` `128 B`) with constant `U = 4,096` survivor states (`L_r = 12 + k_step`). Each `L_r`-bit window passes through an upper-half multiplicative hash (`h = uint32(w) * 0x61C86A4D + 0x85EBCA6B`) and a 4-register `PAL_HB16` `prmt.b32` half-binade E4M3 map (`71` finite values, `0` reachable NaN encodings). On SM120 silicon, locked `direct` mode executes in **`30` pure-decode SASS ops/8w** (`5.197 Tw/s`, `1,624.2 GB/s`, `3.405 µs/expert` cold GDDR7 at `r25`) vs. `36` ops/8w for `monokor`, avoiding the `r20` ALU bottleneck while staying within `0.032 dB` SQNR (`17.412` vs. `17.444 dB` mean across `r20..r40`).
2. **Unity QMMA Scales (`sfb = 127`) + Per-Row FP16 `s0` + Coupled Hadamard Rotations:** Eliminating per-`K32` UE8M0 CSF weight scales removes scale-unpack traffic inside the QMMA loop (`sfb = 0x7F7F7F7F`, activation `sfa` retained) and absorbs codec gain directly into per-row FP16 epilogue scales `s0` (`217.50 MiB/GPU`, `0.006713 bpw` overhead). Hidden activations use `H512` (`5120 = 10 x 512`), while intermediate activations apply `H128` (`I_tp2 = 1152 = 9 x 128`) strictly online after `SwiGLU_cap10` and fold `H128^T` exclusively into `W2`.
3. **46,080-Matrix Decoupled Cross-Layer MCKP Allocator + `half2` CurveTQ PTQ:** Independent `(r_gate, r_up, r_down)` rate assignments across all `40 x 384 x 3 = 46,080` expert matrices are solved by global cross-layer Lagrangian dynamic programming weighted by Empirical-Bayes-shrunk, cross-fitted sensitivities and layer-level routed-expert Fisher KLD (`5`-bootstrap exact agreement `93.72%`, within-one-rate `99.96%`). Exact `half2` (`HMNMX2`) CurveTQ Viterbi (`max_rel_mse = 4.022e-06` vs. FP32, `100%` closure/determinism/idempotence) combines with ESS-clipped KL-LDLQ (`clip <= 8.0x`, cross-seed `rho >= 0.997`), LLVQ Alg. 3 Hessian-metric `s0` projection, and 85/15 held-out-guarded parallel coupled `W2`.
4. **Sub-0.001-bpw Dense & Residual Upgrades:** Adds un-rotated dense MXFP8 per-row FP16 `s0_dense` (`< 5 MiB` total) and a per-layer Rank-64 BF16 MoE residual sidecar (`25.00 MiB/GPU` sharded pre-AllReduce, `0.0008 bpw`) alongside an optional zero-VRAM host-RAM Dual-Trellis Engram v2 path.
5. **SM120 Fused Kernels & Zero-Host-Expert `TP=2` / `DCP=2` Runtime Integration:** Fused decode (`<= 128` GPR, `0 B` spills, `0` hot-loop `MOV R, UR`, `0.00e+00` GEMM error), warpgroup-specialized prefill (`setmaxnreg 40 / 232`, `168` ptxas GPR, `0 B` spills, `0 STL/LDL`), `16/16` verified `mxf8f6f4` scale selectors, Hardware Copy Engine DMA + Stream MemOps + `184+4` SM Green Context partitioning (`188`-SM GB202), and Flare `v0.7.8` hybrid `DCP=2` mirroring + marginal-cost verification scheduling.

## Step-0 PTQ Fidelity Results (Two-Yardstick Honest Reporting)

All Step-0 PTQ results below evaluate the **raw PTQ checkpoint prior to any QAD/OPD fine-tuning** (`achieved_bpw = 2.444994`, manifest SHA-256 `120b3542e192795d...`, `15,981.11 s` on Lambda Inc. `8x H100 SXM5`). Both independent evaluation yardsticks are reported in full.

### 1. LIL Cross-Yardstick Evaluation (`ref_1214_eval_pack.pt` & `ood_raw_text_15doc_pack.pt`)

![LIL Cross-Yardstick Step-0 PTQ Comparison](assets/lil_yardstick_comparison.png)

Evaluated across all `39` unique documents (`16` `2k_prefill_s16`, `8` `8k_prefill_s64`, `15` `ood_raw_text`; `632.88 s` elapsed) with zero-floor same-engine full-vocabulary (`129,280`) scoring, same-engine Top-128 lumped scoring, cross-engine vs. Packed B200 teacher, and cross-engine vs. Native FLARE TP4 (including exact teacher-vs-reference engine floors). Third-party BVT Step-0 PTQ numbers published on the same LIL evaluation packs are listed strictly as third-party reference figures:

| Evaluation Suite & Comparison Basis | bpw | KLD (Lower Better) | 95% CI | Top-1 Agree | TV95 | PPL (`Teacher -> Student`) | Notes / Engine Floor Sanity |
|---|---:|---:|---|---:|---:|---:|---|
| **`2k_prefill_s16` (`16` docs, `2,032` pos)** | | | | | | | |
| TrellisMX v2 — Same-Engine Full-Vocab (`129,280`) | `2.445` | **`0.14671`** | `[0.08524, 0.21813]` | `87.89%` | `0.08994` | `6.3345 -> 5.9878` (`0.9453x`) | Exact zero-floor full-vocab KLD |
| TrellisMX v2 — Same-Engine Top-128 Lumped | `2.445` | **`0.13333`** | `[0.07825, 0.19906]` | `87.89%` | `0.08878` | `6.3345 -> 5.9878` | Renorm `0.14152`; `p_cov 99.01%` |
| TrellisMX v2 — vs. Packed B200 Teacher | `2.445` | **`0.11763`** | `[0.07343, 0.16850]` | `88.14%` | `0.08736` | `6.1343 -> 5.9878` | Teacher-vs-B200 floor `0.06743` (`92.37%`) |
| TrellisMX v2 — vs. Native FLARE TP4 | `2.445` | **`0.10707`** | `[0.06131, 0.16014]` | `87.99%` | `0.08453` | — | Teacher-vs-Native floor `0.07181` (`91.83%`) |
| *Third-party ref: BVT3 PTQ (Eidonix/LIL)* | *`2.420`* | *`0.15312`* | *—* | *—* | *—* | *—* | *Published Top-128 reference* |
| *Third-party ref: BVT v3.2 Step-0 PTQ (LIL)* | *`2.500`* | *`0.14440`* | *—* | *—* | *—* | *—* | *Published Top-128 reference (`+0.055 bpw`)* |
| **`8k_prefill_s64` (`8` docs, `1,016` pos)** | | | | | | | |
| TrellisMX v2 — Same-Engine Full-Vocab (`129,280`) | `2.445` | **`0.11554`** | `[0.04042, 0.20364]` | `88.29%` | `0.07667` | `4.7085 -> 4.7940` (`1.0182x`) | Exact zero-floor full-vocab KLD |
| TrellisMX v2 — Same-Engine Top-128 Lumped | `2.445` | **`0.10870`** | `[0.03942, 0.19024]` | `88.29%` | `0.07575` | `4.7085 -> 4.7940` | Renorm `0.11172`; `p_cov 99.16%` |
| TrellisMX v2 — vs. Packed B200 Teacher | `2.445` | **`0.11414`** | `[0.04440, 0.19716]` | `87.99%` | `0.07673` | `4.7385 -> 4.7940` | Teacher-vs-B200 floor `0.07145` (`92.32%`) |
| TrellisMX v2 — vs. Native FLARE TP4 | `2.445` | **`0.10566`** | `[0.04146, 0.18070]` | `89.37%` | `0.07491` | — | Teacher-vs-Native floor `0.06809` (`92.42%`) |
| *Third-party ref: BVT3 PTQ (Eidonix/LIL)* | *`2.420`* | *`0.15427`* | *—* | *—* | *—* | *—* | *Published Top-128 reference* |
| *Third-party ref: BVT v3.2 Step-0 PTQ (LIL)* | *`2.500`* | *`0.13360`* | *—* | *—* | *—* | *—* | *Published Top-128 reference (`+0.055 bpw`)* |
| **`ood_raw_text` (`15` docs, `960` pos)** | | | | | | | |
| TrellisMX v2 — Same-Engine Full-Vocab (`129,280`) | `2.445` | **`0.04812`** | `[0.03278, 0.06841]` | `92.08%` | `0.06622` | `3.8556 -> 3.9509` (`1.0247x`) | Exact zero-floor full-vocab KLD |
| TrellisMX v2 — Same-Engine Top-128 Lumped | `2.445` | **`0.04574`** | `[0.03117, 0.06531]` | `92.08%` | `0.06517` | `3.8556 -> 3.9509` | Renorm `0.04644`; `p_cov 98.50%` |
| TrellisMX v2 — vs. Packed B200 Teacher | `2.445` | **`0.04730`** | `[0.03244, 0.06718]` | `91.04%` | `0.06628` | `3.8759 -> 3.9509` | Teacher-vs-B200 floor `0.01300` (`94.90%`) |
| *Third-party ref: BVT3 PTQ (Eidonix/LIL)* | *`2.420`* | *`0.05190`* | *—* | *`90.0%`* | *—* | *—* | *Published Top-128 reference* |
| *Third-party ref: BVT v3.2 Step-0 PTQ (LIL)* | *`2.500`* | *`0.04197`* | *—* | *—* | *—* | *—* | *Published Top-128 reference (`ood_16 0.04840`)* |

At Step-0 PTQ (before QAD), TrellisMX v2 (`2.445 bpw`) beats third-party `BVT3 2.42 bpw` across all three suites (`-12.9%` to `-29.5%` lower Same-Engine Top-128 KLD; `+2.08 pp` higher `ood_raw_text` Top-1) and outperforms higher-bitrate `BVT v3.2 2.50 bpw` on both `2k_prefill_s16` (`0.13333` / `0.11763` vs. `0.14440`) and `8k_prefill_s64` (`0.10870` / `0.11414` vs. `0.13360`) at `-0.055 bpw` lower bitrate, while trailing `BVT v3.2 2.50 bpw` by `+0.00377` on `ood_raw_text` (`0.04574` vs. `0.04197`) ahead of QAD.

### 2. Sealed Zero-Floor Multi-Domain Evaluation (`Equal-11 2K/8K` & `OOD-15 2K`)

![Equal-11 2K/8K and OOD-15 Zero-Floor KLD Breakdown](assets/equal11_zerofloor_breakdown.png)

All suites below enforce exact equal domain weighting (`1/11` per Equal-11 domain, `1/15` per OOD-15 domain), `0.0%` 13-gram overlap with `P_CAL`, single-window forward passes, full `129,280`-vocabulary FP32 softmax KLD, exact zero-floor teacher self-check, and shift-1 canary validation:

| Sealed Suite | Windows | Positions | Equal-Domain Mean KLD | Unweighted BCa 95% CI | Median / P90 / P99 KLD | Top-1 Agree | PPL Ratio (`Teacher -> Student`) |
|---|---:|---:|---:|---|---|---:|---|
| **`equal11_2k`** (`11` domains x `8`) | `88` | `180,136` | **`0.070432`** | `[0.063722, 0.079141]` | `0.01053 / 0.17017 / 0.91137` | **`91.39%`** | `1.0264x` (`3.4584 -> 3.5496`) |
| **`equal11_8k`** (`11` domains x `4`) | `44` | `360,404` | **`0.062318`** | `[0.052827, 0.074836]` | `0.01354 / 0.14958 / 0.73857` | **`91.15%`** | `1.0257x` (`3.8466 -> 3.9454`) |
| **`ood15_2k`** (`15` domains x `2`) | `30` | `61,410` | **`0.091202`** | `[0.081653, 0.103121]` | `0.03038 / 0.22041 / 0.91228` | **`88.67%`** | `1.0473x` (`4.9147 -> 5.1470`) |

Per-domain Step-0 PTQ KLD across all 11 Equal-11 domains (`equal11_2k` / `equal11_8k`):

| Domain | `equal11_2k` Mean KLD | `equal11_8k` Mean KLD | Domain | `equal11_2k` Mean KLD | `equal11_8k` Mean KLD |
|---|---:|---:|---|---:|---:|
| `agentic` | `0.03637` | `0.01208` | `multilingual` | `0.16366` | `0.16153` |
| `chat` | `0.04379` | `0.03750` | `pretrain` | `0.06250` | `0.04799` |
| `code` | `0.07316` | `0.07708` | `safety` | `0.05635` | `0.04770` |
| `legal` | `0.06585` | `0.04797` | `science` | `0.08373` | `0.06714` |
| `longctx` | `0.07407` | `0.06814` | `swe` | `0.05419` | `0.06434` |
| `math` | `0.06109` | `0.05404` | **Equal-11 Mean** | **`0.07043`** | **`0.06232`** |

Per-domain Step-0 PTQ KLD across all 15 OOD-15 domains (`ood15_2k`, `2` windows each): `mechanical_aerospace` `0.05021`, `earth_climate_science` `0.05972`, `materials_chemistry` `0.06415`, `linguistics_grammar` `0.07527`, `economics_policy` `0.07536`, `philosophy_ethics` `0.07704`, `music_art_theory` `0.08409`, `biomedical_clinical` `0.08703`, `patents_ip` `0.08775`, `electrical_engineering` `0.09243`, `financial_filings` `0.10018`, `classical_literature` `0.10449`, `historical_archives` `0.11221`, `agriculture_ecology` `0.13609`, `astronomy_astrophysics` `0.16200`.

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

## Wave-1 QAD Training Telemetry (`qualified` — `120 / 120` Steps Complete)

![Wave-1 8x H100 QAD Live Training Dynamics](assets/qad_training_dynamics.png)

Wave-1 continuous QAD (`120 / 120` steps, `8K–16K` tiled Cut Cross-Entropy + `SmoothNucleusTV` + `HMSE`, updating orthogonal `[1, 32]` MXFP8-STE dense carriers at `lr = 5e-6` and per-expert FP16 `s0` at `lr = 1.5e-4` with `s0_dense`, FP32-forward norms, mHC, sinks, Rank-64 sidecar, and `procedural-npk2` routed-expert bit-rings frozen) completed cleanly on Lambda Inc. `8x NVIDIA H100 80GB SXM5` (`EP=8`, `69.41–69.62 GiB` peak VRAM/GPU, `1` spike skip across `120` steps, run-low batch KL `0.035038` at Step `92`). Held-out 64-window `P_VAL` KLD dropped from **`0.065062`** (Step 0) to **`0.060089`** (Step 20, `-7.64%`, `z = +5.339`, `p < 5e-8`, `HMSE` grad share `1.12%`, on-policy/raw divergence `0.06%`) and finished at **`0.057105`** (Step 120, **`-12.23%`** cumulative drop / `-0.007957` nats from Step 0, `-5.13%` / `z = +2.938` from resumed Step 20 `0.060190`, `95% CI [2.58%, 7.62%]`, `1.43%` on-policy/raw divergence, **`0.0` bit-exact checkpoint-resume diff** across all 40 layers via collision-free 6-slot MoE scattering `_DeterministicSlotTokenSumFn`, `frozen_codes_unchanged = True`, `all_passed = True`; full receipts in [`results/step4_wave1_step20_canary_verified.json`](results/step4_wave1_step20_canary_verified.json), [`results/step4_wave1_step120_canary.json`](results/step4_wave1_step120_canary.json), and [`results/wave1_live_progress.json`](results/wave1_live_progress.json)). Step-5a (`543.6B` discrete QAD), Wave-2 Student-OPD, post-QAD draft alignment, and final untouched two-yardstick evaluations follow next, tracked live at [`trellismx.ngrok.app`](https://trellismx.ngrok.app).

## Repository Layout

- [`spec/npk2_lock.json`](spec/npk2_lock.json): Hardware-locked `procedural-npk2` (`utcvq2-direct-u4096`, `trle-v1`) manifest and SHA-256 lock.
- [`docs/`](docs/): Present-state codec specification ([`PROCEDURAL_NPK2_SPEC.md`](docs/PROCEDURAL_NPK2_SPEC.md)) and Gate-0 SM120 silicon verification ledger ([`GATE0_SM120_SILICON_VERIFICATION.md`](docs/GATE0_SM120_SILICON_VERIFICATION.md)).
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
