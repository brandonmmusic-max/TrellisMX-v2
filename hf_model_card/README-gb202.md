---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
license: mit
pipeline_tag: image-text-to-text
tags:
- flare
- hyperflare
- trellismx
- trellismx-v2
- procedural-npk2
- mxfp8
- nvfp4
- fp8
- moe
- tensor-parallel
- tp2
- dcp2
- gb202
- sm120
- vision
---

# DeepSeek-V4.1-Flash-1214 TrellisMX v2 (`2.445 bpw`) on Two RTX PRO 6000 Blackwell GPUs (`gb202` TP=2 / DCP=2 Core)

This platform revision specifies the click-and-download **Hyperflare (Flare) `v0.7.8` TP=2 / `DCP=2`** runtime package of [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (revision `8108c1f477ea07125394e8be834696f6f9b13cfe`, MIT License) quantized with **TrellisMX v2** (`procedural NPK 2.0`, machine label `procedural-npk2`, locked variant `utcvq2-direct-u4096`, layout `trle-v1`) for **2× NVIDIA RTX PRO 6000 Blackwell GPUs (`96 GiB` VRAM each, `192 GiB` total, SM120 / `gb202`)**. Flare is a native Rust inference runtime (`NVIDIA/hyperflare-inference`). Each hardware revision contains prepared runtime weights, precompiled SM120 CUDA kernels, captured execution graphs, and signed package metadata, with zero source code, zero encoder scripts, and zero source checkpoint shards inside the Hugging Face model repository. Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

Quantization, calibration, evaluation, and online QAD/OPD distillation compute (**`8x NVIDIA H100 80GB SXM5`**) was generously donated by **Lambda Inc.**

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`, Flare `v0.7.8`), Local Inference Lab (`hyperflare-recipes` and `flashinfer`/`b12x`), Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), Derek / D-Rock (`eidonix-ai/bvt` reference baselines), QTIP, ExLlamaV3/EXL3, GPTQ, QuIP#, QuaRot, SpinQuant, OCP MX, NVIDIA Nemotron prompt datasets (zero ShareAlike retained), compute donated by Lambda Inc., and Brandon M. Music. See [Credits](#credits) and [`CREDITS.md`](CREDITS.md).

## Release readiness status

| Stage | Status | Notes |
| --- | --- | --- |
| Step-0 PTQ (`46,080` routed expert matrices) | `qualified` | `2.444994 bpw` achieved (`77.424 GiB/GPU`), `0.0623` nats Equal-11 8K KLD |
| Gate-0 SM120 silicon validation (`gb202`, 188 SMs) | `qualified` | `14/14` checks passed, `113/113` pytest, `0 / 1,048,576` decode mismatches, `0` sanitizer errors |
| SM120 Hyperflare `v0.7.8` TP=2 / `DCP=2` integration | `implemented` | `100%` VRAM-resident experts, hybrid `C <= 2` KV mirroring, `>= 14.5M` KV target |
| Online QAD (Wave 1 continuous + Wave 2 student OPD) | `in-progress` | Running on Lambda Inc. `8x NVIDIA H100 80GB SXM5` |
| Post-QAD draft alignment (`MTP-7` on `P_DRAFT`) | `pending` | Scheduled strictly after final QAD checkpoint lock |
| Live SM120 `flare v0.7.8` throughput & Agentic + BFCL v4 release gate | `pending` | Mandatory gate with zero server errors required before signing and publishing `gb202` |

## Package configuration (`gb202` TP=2 / `DCP=2`)

| Setting | Specification |
| --- | --- |
| Target hardware | `2× NVIDIA RTX PRO 6000 Blackwell` (`96 GiB` VRAM each, `97,887 MiB` usable/GPU, SM120 / `gb202`) |
| Parallelism & KV topology | `TP=2` tensor-parallel routed experts (`100%` VRAM-resident, zero host experts) with `DCP=2` distributed KV cache and low-concurrency (`C <= 2`) active-session KV mirroring |
| Routed-expert codec (`40` layers × `384` experts = `46,080` matrices) | **TrellisMX v2** (`procedural NPK 2.0`), codec `procedural-npk2`, locked variant `utcvq2-direct-u4096`, layout `trle-v1`, `4×64` closed circular tail-biting tiles (`U = 4,096` survivor states across 5 rates `{r20, r25, r30, r35, r40}`), decoded in registers into native `E4M3` operands for SM120 `mxf8f6f4` Tensor Core MMA |
| Bitrate accounting | Target `2.445 bpw`; achieved payload `2.438281 bpw` + `s0` FP16 epilogue scale overhead `0.006713 bpw` = **`2.444994 bpw`** (`effective_file_bpw = 2.446981`) |
| Routed-expert VRAM footprint | **`83,133,394,848 B` (`77.424 GiB/GPU`)** identical on Rank 0 and Rank 1 (`154.848 GiB` total across `2×` GPUs); `s0` FP16 epilogue scales `228,065,280 B` (`217.500 MiB/GPU`) with `gain[r]` absorbed directly into `s0` (`absorbed-in-s0-fp16`) |
| Coupled Hadamard rotations | `H512` on hidden width (`5,120 = 10 × 512`); `H128` applied online after `SwiGLU_cap10` on `TP=2` intermediate width (`1,152 = 9 × 128`) |
| Non-routed & speculative precision | BF16 Sparse-MLA compute with FP8 compressed KV (`4` KV source layers `[2, 8, 14, 20]` + all `8` sparse index source layers `[2, 8, 14, 20, 24, 28, 32, 36]`), BF16 target LM head with FP32 logits (`head_bits = 16`), MXFP8/NVFP4 `MTP-7` draft head, FP8 Markov head with TP=2 vocabulary-parallel rejection sampling |
| Context & pure-VRAM `DCP=2` KV target | `1,048,576`-token per-request context limit, `prefill_chunk = 8,192`, **`>= 14.5M` pure-VRAM `DCP=2` KV token target** (`14,644,480` net tokens / `57,205` pages after `1,024`-page `C <= 2` mirrored KV reserve) |
| Engram embedding tables (`layers [1, 14]`) | `188.8 GiB` host RAM (`--embedding-table-storage ram` on hosts with `>= 320 GiB` RAM) or local NVMe (`--embedding-table-storage disk`) with advisory draft-token prefetch and synchronous miss fallback |
| Cryptographic lock & manifest hashes | `lock_sha256`: `e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25`<br>`allocation_sha256`: `69907818298226a429f29dc2a40800d9794167c281106eea6d897df41e2b48d0`<br>`manifest_sha256`: `120b3542e192795d8d128866d9d71655f99e7ab992b31e01508866c7e032a5ed` |

## Gate-0 SM120 silicon validation (`qualified`)

Verified directly on physical SM120 (`gb202`, `188`-SM RTX PRO 6000 Blackwell) silicon (`14/14` Gate-0 checks passed, `113/113` unit tests passed, `0` `compute-sanitizer` errors):

| SM120 Gate-0 Check | Measured Result | Status |
| --- | --- | --- |
| Exhaustive `2^20` state decode bit-exactness | `0 / 1,048,576` mismatches | `qualified` |
| Cold GDDR7 `r25` streaming bandwidth & rate | `5.197 TW/s` / `1,624.2 GB/s` / `3.405 µs/expert` | `qualified` |
| Decode kernel register & spill budget | `<= 128` GPRs, `0 B` spills, `0` hot-loop `MOV R, UR` | `qualified` |
| Prefill workgroup register & spill budget | `168` WG GPRs, `0 B` spills | `qualified` |
| `half2` Viterbi max relative MSE vs FP32 | `4.022e-06` (`< 1e-4` gate) | `qualified` |
| `mxf8f6f4` 4-way packed scale selectors | `16/16` exact | `qualified` |
| Green Context SM partition (`slab` AllReduce) | `184+4` on `188`-SM GB202 | `qualified` |
| CUDA `compute-sanitizer` memory check | `0` errors | `qualified` |

## Running this revision (`flare v0.7.8`)

Requirements: Linux x86-64 (`glibc >= 2.39`), `2× NVIDIA RTX PRO 6000 Blackwell` (`96 GiB` each) with working CUDA peer access, `NVreg_EnablePCIERelaxedOrderingMode=1` (`RO=1`) enabled for PCIe P2P collectives, and fast local NVMe storage. Flare `v0.7.5+` sets `CUDA_DEVICE_MAX_CONNECTIONS=32` automatically.

```bash
flare run \
  brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare \
  --revision gb202 \
  --gpus 0,1 \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name DeepSeek-V4.1-Flash-1214 \
  --max-concurrency 32 \
  --mtp-draft-tokens 7 \
  --mtp-adaptive-verification \
  --scheduler-policy balanced \
  --embedding-table-storage ram \
  --prefix-cache-memory 64G
```

On hosts with less than `320 GiB` of system RAM, substitute `--embedding-table-storage disk` to stream the `188.8 GiB` Engram tables from local NVMe.

## Measured SM120 throughput (`llm-inference-bench v0.9.2`, `pending`)

Conditions (planned on final signed `gb202` core): `2× NVIDIA RTX PRO 6000 Blackwell` (`96 GiB`, `TP=2`, `DCP=2` with `C <= 2` active-session mirroring), Flare `v0.7.8`, `--mtp-draft-tokens 7` with marginal-cost adaptive verification, and default sampling (`temperature=1.0`, `top_p=1.0`).

### Cold prefill (`C=1`, `--prefill-duration 15`)

| Context | Client tok/s | Server tok/s | TTFT (s) | Status |
| --- | ---: | ---: | ---: | --- |
| `8k` | *Pending* | *Pending* | *Pending* | `pending` |
| `32k` | *Pending* | *Pending* | *Pending* | `pending` |
| `64k` | *Pending* | *Pending* | *Pending* | `pending` |
| `128k` | *Pending* | *Pending* | *Pending* | `pending` |

### Sustained decode (`--duration 20`, `--max-tokens 8192`)

| Context | `C=1` | `C=2` | `C=4` | `C=8` | `C=16` | `C=32` | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0k` (agg tok/s) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | `pending` |
| `32k` (agg tok/s) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | `pending` |
| `128k` (agg tok/s) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | `pending` |

## Release gate verification (`pending`)

A signed `gb202` revision is published only after every release gate below passes on live SM120 `flare v0.7.8` hardware with zero server errors:

| Gate | Requirement | Measured Result | Status |
| --- | --- | --- | --- |
| Streamed multi-turn & tool-calling suite (`/v1/chat/completions` & `/v1/responses`, `T=1.0`) | `100%` passing trials, `0` HTTP 500 or stream errors | *Pending final post-QAD + draft-aligned `gb202` build* | `pending` |
| BFCL v4 (`temperature=1.0`, 7 categories, `0` inference errors) | Full 7-category score table (`simple_python`, `multiple`, `parallel`, `parallel_multiple`, `live_simple`, `multi_turn_base`, `irrelevance`) | *Pending final post-QAD + draft-aligned `gb202` build* | `pending` |
| Runtime & CUDA log audit | `0` panics, aborts, segfaults, or CUDA errors | *Pending* | `pending` |

## Trust and package verification

Keep `model.safetensors`, all companion files under `weights/` and `deployments/`, and `publisher.json` together with their original filenames. Once signed by publisher namespace `brandonmusic`, verify the complete `gb202` directory anonymously against an empty trust store (`trusted = []`):

```bash
flare inspect model.safetensors --publisher-keys publisher.json
```

See the main repository [`README.md`](README.md) for complete first-party KL divergence fidelity tables, per-domain breakdowns, and `fidelity-provenance/v1` metadata. Encoder source code, quantization tooling, and reproduction harnesses live in the separate companion GitHub repository rather than inside this runtime package.

## Credits

- **Compute donation:** **Lambda Inc.** ([`lambda.ai`](https://lambda.ai)) generously donated the **8x NVIDIA H100 80GB SXM5** GPU compute used for on-policy rollout collection, disjoint dataset construction, Hessian and KL-weighted sensitivity calibration, 40-layer TrellisMX v2 quantization, zero-floor and LIL-yardstick evaluation, and online QAD/OPD distillation.
- **Base model:** DeepSeek-V4.1-Flash-1214 by DeepSeek AI ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), revision `8108c1f477ea07125394e8be834696f6f9b13cfe`, MIT License). All 40 transformer layers, Sparse-MLA attention weights, routed and shared MoE experts, vision tower, Engram embedding tables, tokenizer (`129,280` vocabulary), chat template, and initial MTP and Markov heads originate from this release.
- **Serving runtime:** Hyperflare (Flare) `v0.7.8`, [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (Apache-2.0), developed by NVIDIA Hyperflare contributors together with Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), Jason Cook, and community contributors. Native Rust execution, Helios graph scheduling, `DCP=2` KV management, and exact multi-rank vocabulary-parallel rejection sampling are provided by Flare.
- **Model recipes, SM120 kernels, CSF encoding, evaluation yardstick, and release layout:** Local Inference Lab and Luke Alonso (`lukealonso`) for `b12x` SM120 Blackwell MoE/attention/GEMM kernels and FlashInfer ([`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer), [`lukealonso/b12x`](https://github.com/lukealonso/b12x), Apache-2.0), [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) (Apache-2.0), lossless Compressed Scale Format (CSF) MXFP4 block-scale encoding, `llm-inference-bench v0.9.2`, the LIL-yardstick evaluation suite, KQuant/QSRT inspiration for register-level trellis decoding directly into low-precision Tensor Core operands (`E4M3` / `E2M1`), and the multi-branch click-and-download Flare Hugging Face release layout established in [`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE); with Martin Vit (`voipmonitor`) for split-lagged mHC overlapped with PCIe AllReduce, compact prequantized W4A8 MoE kernels, fused RoPE registration, BF16 TC-GEMV, and SM120 PCIe `RO=1` collective optimizations.
- **Community trellis quantization baselines:** Derek / D-Rock ([`eidonix-ai/bvt`](https://github.com/eidonix-ai/bvt), Apache-2.0) for BitVectorTrellis (`BVT3` and `BVT v3.2`) reference benchmark results reported on the shared `ref_1214_eval_pack.pt` and `ood_raw_text_15doc_pack.pt` evaluation packs.
- **Trellis, error-feedback, incoherence, and microscaling foundations:** TrellisMX v2 builds on trellis quantization and procedural-codebook prior art from **QTIP** (Albert Tseng, Qingyao Sun, David Hou, and Christopher De Sa, "QTIP: Quantization with Trellises and Incoherence Processing", NeurIPS 2024) and **ExLlamaV3 / EXL3** (turboderp and contributors, [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3), MIT License), alongside error-feedback, rotation, and microscaling methods from **GPTQ** (Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh, ICLR 2023), **QuIP** (Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, and Christopher De Sa, NeurIPS 2023), **QuIP#** (Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, and Christopher De Sa, ICML 2024), **QuaRot** (Saleh Ashkboos et al., NeurIPS 2024), **SpinQuant** (Zechun Liu et al., 2024), and the **OCP Microscaling (MX) Formats Specification** (Bita Darvish Rouhani et al., 2023).
- **Prompt and evaluation corpora (zero ShareAlike retained):** NVIDIA Nemotron open post-training, cascade, safety, and SWE prompt collections ([`nvidia/Nemotron-Post-Training-Dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2), [`nvidia/Nemotron-Cascade-2-SFT-Data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data), [`nvidia/Nemotron-Cascade-2-RL-data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-RL-data), [`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces)) under their upstream NVIDIA Open Data / CC-BY license terms, complemented by public Parquet corpora (`HuggingFaceFW/fineweb-edu`, `HuggingFaceFW/fineweb-2`, `HuggingFaceFW/finepdfs`, `common-pile/*`, `wikimedia/wikipedia`, `codeparrot/codeparrot-clean`, `FiscalNote/billsum`, `coastalcph/lex_glue`, `PKU-Alignment/PKU-SafeRLHF`, `ccdv/*`, `HuggingFaceTB/*`, `HuggingFaceH4/*`, `EleutherAI/hendrycks_math`, `princeton-nlp/SWE-bench_*`, `allenai/*`). Every ShareAlike-licensed source row (`2,338` rows / `10,703,429` tokens) was excluded during dataset construction (`0` ShareAlike rows and `0` ShareAlike tokens retained).
- **TrellisMX v2 codec, SM120 kernels, rate allocation, QAD/OPD dataset curation, evaluation, and packaging:** **Brandon M. Music** (Local Inference Lab). Original contributions include the **TrellisMX v2** (`procedural NPK 2.0`, machine label `procedural-npk2`, locked variant `utcvq2-direct-u4096`, layout `trle-v1`) closed circular tail-biting 5-rate `U=4,096` trellis codec decoded in registers into native `E4M3` Tensor Core (`mxf8f6f4`) operands with `s0` FP16 epilogue gain absorption, global cross-layer Lagrangian DP decoupled 3-matrix rate allocation (building on ShapleyMCG), KL-weighted LDLQ / CurveTQ / LLVQ / coupled-`W2` quantization, SM120 `half2` Viterbi and cold-GDDR7 streaming kernels, zero-overlap 13-gram OPD/QAD dataset curation, Hyperflare `v0.7.8` TP=2 / `DCP=2` integration, full-vocabulary FP64 fidelity verification, and Flare package staging.
