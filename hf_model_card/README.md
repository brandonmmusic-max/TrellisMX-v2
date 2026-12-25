---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
license: mit
license_link: LICENSE
pipeline_tag: image-text-to-text
tags:
- flare
- hyperflare
- trellismx
- trellismx-v2
- procedural-npk2
- utcvq2-direct-u4096
- mxfp8
- nvfp4
- fp8
- moe
- quantization
- deepseek
- deepseek-v4.1
- tensor-parallel
- tp2
- dcp2
- gb202
- sm120
- vision
model-index:
- name: DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare
  results:
  - task:
      type: text-generation
      name: Distribution fidelity (Step-0 PTQ KL divergence vs DeepSeek-V4.1-Flash-1214, Equal-11 2K)
    dataset:
      type: brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset
      name: sealed_eval_v2/equal11/equal11_2k_all.safetensors (88 windows, 11 domains equal weight 1/11, 180,136 scored positions)
      revision: sha256:85afdce8188988b6fd46df7b163ac8a0f9e3a35b6603eae85c5c8ecb586752af
    metrics:
    - type: kl_divergence
      name: Equal-domain mean tokenwise KLD (reference || candidate), Step-0 PTQ zero-floor, Equal-11 2K, nats
      value: 0.07043202202698844
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
        aggregation: equal_domain_11
    - type: top1_agreement
      name: Top-1 agreement vs reference, Step-0 PTQ zero-floor, Equal-11 2K
      value: 0.9138872851623218
    - type: perplexity_ratio
      name: Student/teacher perplexity ratio, Step-0 PTQ zero-floor, Equal-11 2K
      value: 1.0263936306739498
  - task:
      type: text-generation
      name: Distribution fidelity (Step-0 PTQ KL divergence vs DeepSeek-V4.1-Flash-1214, Equal-11 8K)
    dataset:
      type: brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset
      name: sealed_eval_v2/equal11/equal11_8k_all.safetensors (44 windows, 11 domains equal weight 1/11, 360,404 scored positions)
      revision: sha256:4937929bec10ae8541bcbfd62d39e53b0af6652bde5d131d9b7f5b591f2860e2
    metrics:
    - type: kl_divergence
      name: Equal-domain mean tokenwise KLD (reference || candidate), Step-0 PTQ zero-floor, Equal-11 8K, nats
      value: 0.06231823811043647
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
        aggregation: equal_domain_11
    - type: top1_agreement
      name: Top-1 agreement vs reference, Step-0 PTQ zero-floor, Equal-11 8K
      value: 0.9115326134005171
    - type: perplexity_ratio
      name: Student/teacher perplexity ratio, Step-0 PTQ zero-floor, Equal-11 8K
      value: 1.025685067287482
  - task:
      type: text-generation
      name: Distribution fidelity (Step-0 PTQ KL divergence vs DeepSeek-V4.1-Flash-1214, OOD-15 2K)
    dataset:
      type: brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset
      name: sealed_eval_v2/ood15/ood15_all.safetensors (30 windows, 15 out-of-domain raw text domains equal weight 1/15, 61,410 scored positions)
      revision: sha256:f8a2f0ec174b3910dfb739aaace1910b5f0ebca1704e076659d85761f32c74b6
    metrics:
    - type: kl_divergence
      name: Equal-domain mean tokenwise KLD (reference || candidate), Step-0 PTQ zero-floor, OOD-15 2K, nats
      value: 0.09120172272504114
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
        aggregation: equal_domain_15
    - type: top1_agreement
      name: Top-1 agreement vs reference, Step-0 PTQ zero-floor, OOD-15 2K
      value: 0.8866634098680997
    - type: perplexity_ratio
      name: Student/teacher perplexity ratio, Step-0 PTQ zero-floor, OOD-15 2K
      value: 1.047267599943415
  - task:
      type: text-generation
      name: Distribution fidelity (Step-0 PTQ LIL-yardstick 2k_prefill_s16)
    dataset:
      type: local-inference-lab/lil-yardstick-1214
      name: "ref_1214_eval_pack.pt (2k_prefill_s16, 16 docs, stride 16, 2,032 scored positions)"
      revision: sha256:7fb7c547430c6d8eed821c79403f46f5792e511d1c2edad022e6b262c947f5c5
    metrics:
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), same-engine full-vocab FP64, 2k_prefill_s16, nats
      value: 0.1467145687270094
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), same-engine top-128 lumped-tail, 2k_prefill_s16, nats
      value: 0.13333184813584428
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs packed B200 teacher, top-128 lumped-tail, 2k_prefill_s16, nats
      value: 0.11763459517547287
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs native SM120 Flare TP4, top-128 lumped-tail, 2k_prefill_s16, nats
      value: 0.10706922098946185
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: top1_agreement
      name: Top-1 agreement vs same-engine reference, 2k_prefill_s16
      value: 0.8789370078740157
  - task:
      type: text-generation
      name: Distribution fidelity (Step-0 PTQ LIL-yardstick 8k_prefill_s64)
    dataset:
      type: local-inference-lab/lil-yardstick-1214
      name: "ref_1214_eval_pack.pt (8k_prefill_s64, 8 docs, stride 64, 1,016 scored positions)"
      revision: sha256:7fb7c547430c6d8eed821c79403f46f5792e511d1c2edad022e6b262c947f5c5
    metrics:
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), same-engine full-vocab FP64, 8k_prefill_s64, nats
      value: 0.11554472734777602
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), same-engine top-128 lumped-tail, 8k_prefill_s64, nats
      value: 0.1086979336202504
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs packed B200 teacher, top-128 lumped-tail, 8k_prefill_s64, nats
      value: 0.1141389371499687
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs native SM120 Flare TP4, top-128 lumped-tail, 8k_prefill_s64, nats
      value: 0.10565652905860044
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: top1_agreement
      name: Top-1 agreement vs same-engine reference, 8k_prefill_s64
      value: 0.8828740157480314
  - task:
      type: text-generation
      name: Distribution fidelity (Step-0 PTQ LIL-yardstick ood_raw_text)
    dataset:
      type: local-inference-lab/lil-yardstick-1214
      name: "ood_raw_text_15doc_pack.pt (ood_raw_text, 15 unseen raw prose/docs/Python/Rust docs, 960 scored positions)"
      revision: sha256:c7ecb2a168dec7e18aad145081c713f00f340a395980693c390b972f7993f581
    metrics:
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), same-engine full-vocab FP64, ood_raw_text, nats
      value: 0.04812104407349396
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), same-engine top-128 lumped-tail, ood_raw_text, nats
      value: 0.04573829904624405
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs packed B200 teacher, top-128 lumped-tail, ood_raw_text, nats
      value: 0.04729917329683731
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: top1_agreement
      name: Top-1 agreement vs same-engine reference, ood_raw_text
      value: 0.9208333333333333
  - task:
      type: text-generation
      name: Distribution fidelity (Post-QAD KL divergence vs DeepSeek-V4.1-Flash-1214, Equal-11 2K)
    dataset:
      type: brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset
      name: sealed_eval_v2/equal11/equal11_2k_all.safetensors (88 windows, 11 domains equal weight 1/11, 180,136 scored positions)
      revision: sha256:85afdce8188988b6fd46df7b163ac8a0f9e3a35b6603eae85c5c8ecb586752af
    metrics:
    - type: kl_divergence
      name: Equal-domain mean tokenwise KLD (reference || candidate), Post-QAD zero-floor, Equal-11 2K, nats
      value: 0.05803808794856494
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
        aggregation: equal_domain_11
    - type: top1_agreement
      name: Top-1 agreement vs reference, Post-QAD zero-floor, Equal-11 2K
      value: 0.9239741084513923
    - type: perplexity_ratio
      name: Student/teacher perplexity ratio, Post-QAD zero-floor, Equal-11 2K
      value: 0.9885395382178696
  - task:
      type: text-generation
      name: Distribution fidelity (Post-QAD KL divergence vs DeepSeek-V4.1-Flash-1214, Equal-11 8K)
    dataset:
      type: brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset
      name: sealed_eval_v2/equal11/equal11_8k_all.safetensors (44 windows, 11 domains equal weight 1/11, 360,404 scored positions)
      revision: sha256:4937929bec10ae8541bcbfd62d39e53b0af6652bde5d131d9b7f5b591f2860e2
    metrics:
    - type: kl_divergence
      name: Equal-domain mean tokenwise KLD (reference || candidate), Post-QAD zero-floor, Equal-11 8K, nats
      value: 0.05162737378943627
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
        aggregation: equal_domain_11
    - type: top1_agreement
      name: Top-1 agreement vs reference, Post-QAD zero-floor, Equal-11 8K
      value: 0.9221068578595133
    - type: perplexity_ratio
      name: Student/teacher perplexity ratio, Post-QAD zero-floor, Equal-11 8K
      value: 0.9950150656213064
  - task:
      type: text-generation
      name: Distribution fidelity (Post-QAD KL divergence vs DeepSeek-V4.1-Flash-1214, OOD-15 2K)
    dataset:
      type: brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset
      name: sealed_eval_v2/ood15/ood15_all.safetensors (30 windows, 15 out-of-domain raw text domains equal weight 1/15, 61,410 scored positions)
      revision: sha256:f8a2f0ec174b3910dfb739aaace1910b5f0ebca1704e076659d85761f32c74b6
    metrics:
    - type: kl_divergence
      name: Equal-domain mean tokenwise KLD (reference || candidate), Post-QAD zero-floor, OOD-15 2K, nats
      value: 0.07725678334765265
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
        aggregation: equal_domain_15
    - type: top1_agreement
      name: Top-1 agreement vs reference, Post-QAD zero-floor, OOD-15 2K
      value: 0.899234652336753
    - type: perplexity_ratio
      name: Student/teacher perplexity ratio, Post-QAD zero-floor, OOD-15 2K
      value: 1.007170311104121
  - task:
      type: text-generation
      name: Distribution fidelity (Post-QAD KL divergence vs DeepSeek-V4.1-Flash-1214, LongCtx-32K)
    dataset:
      type: brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset
      name: sealed_eval_v2/longctx_32k/longctx_32k_needles.safetensors (10 windows, 327,670 scored positions, DSA topk=512)
      revision: sha256:49c53462f78624fa8bdd4af95b265c580a982d5cacf616b4b517b097be05decf
    metrics:
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), Post-QAD zero-floor, LongCtx-32K, nats
      value: 0.10616431591179201
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
    - type: top1_agreement
      name: Top-1 agreement vs reference, Post-QAD zero-floor, LongCtx-32K
      value: 0.8800256355479598
    - type: perplexity_ratio
      name: Student/teacher perplexity ratio, Post-QAD zero-floor, LongCtx-32K
      value: 1.0675395746089391
  - task:
      type: text-generation
      name: Distribution fidelity (Post-QAD LIL-yardstick 2k_prefill_s16)
    dataset:
      type: local-inference-lab/lil-yardstick-1214
      name: "ref_1214_eval_pack.pt (2k_prefill_s16, 16 docs, stride 16, 2,032 scored positions)"
      revision: sha256:7fb7c547430c6d8eed821c79403f46f5792e511d1c2edad022e6b262c947f5c5
    metrics:
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), Post-QAD same-engine full-vocab FP64, 2k_prefill_s16, nats
      value: 0.1513768727876042
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), Post-QAD same-engine top-128 lumped-tail, 2k_prefill_s16, nats
      value: 0.1213220691605705
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs packed B200 teacher, Post-QAD top-128 lumped-tail, 2k_prefill_s16, nats
      value: 0.10830780450378269
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs native SM120 Flare TP4, Post-QAD top-128 lumped-tail, 2k_prefill_s16, nats
      value: 0.09545476231682912
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: top1_agreement
      name: Top-1 agreement vs same-engine reference, Post-QAD 2k_prefill_s16
      value: 0.8838582677165354
  - task:
      type: text-generation
      name: Distribution fidelity (Post-QAD LIL-yardstick 8k_prefill_s64)
    dataset:
      type: local-inference-lab/lil-yardstick-1214
      name: "ref_1214_eval_pack.pt (8k_prefill_s64, 8 docs, stride 64, 1,016 scored positions)"
      revision: sha256:7fb7c547430c6d8eed821c79403f46f5792e511d1c2edad022e6b262c947f5c5
    metrics:
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), Post-QAD same-engine full-vocab FP64, 8k_prefill_s64, nats
      value: 0.0988619694972635
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), Post-QAD same-engine top-128 lumped-tail, 8k_prefill_s64, nats
      value: 0.09224302759503115
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs packed B200 teacher, Post-QAD top-128 lumped-tail, 8k_prefill_s64, nats
      value: 0.09563226905658773
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs native SM120 Flare TP4, Post-QAD top-128 lumped-tail, 8k_prefill_s64, nats
      value: 0.08463395859404807
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: top1_agreement
      name: Top-1 agreement vs same-engine reference, Post-QAD 8k_prefill_s64
      value: 0.8986220472440945
  - task:
      type: text-generation
      name: Distribution fidelity (Post-QAD LIL-yardstick ood_raw_text)
    dataset:
      type: local-inference-lab/lil-yardstick-1214
      name: "ood_raw_text_15doc_pack.pt (ood_raw_text, 15 unseen raw prose/docs/Python/Rust docs, 960 scored positions)"
      revision: sha256:c7ecb2a168dec7e18aad145081c713f00f340a395980693c390b972f7993f581
    metrics:
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), Post-QAD same-engine full-vocab FP64, ood_raw_text, nats
      value: 0.04218747226266986
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: full_vocabulary_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD (reference || candidate), Post-QAD same-engine top-128 lumped-tail, ood_raw_text, nats
      value: 0.03988873392308308
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: kl_divergence
      name: Mean tokenwise KLD vs packed B200 teacher, Post-QAD top-128 lumped-tail, ood_raw_text, nats
      value: 0.041125564644688986
      args:
        units: nats
        higher_is_better: false
        direction: reference_to_candidate
        estimator: top128_lumped_tail_fp64
    - type: top1_agreement
      name: Top-1 agreement vs same-engine reference, Post-QAD ood_raw_text
      value: 0.9302083333333333
x_fidelity:
  spec_version: fidelity-provenance/v1
  role: quant
  reference_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
  reference_revision: 8108c1f477ea07125394e8be834696f6f9b13cfe
  fidelity_dataset: "brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset (sealed_eval_v2: equal11_2k sha256:85afdce8188988b6fd46df7b163ac8a0f9e3a35b6603eae85c5c8ecb586752af, equal11_8k sha256:4937929bec10ae8541bcbfd62d39e53b0af6652bde5d131d9b7f5b591f2860e2, ood15_2k sha256:f8a2f0ec174b3910dfb739aaace1910b5f0ebca1704e076659d85761f32c74b6, longctx_32k sha256:49c53462f78624fa8bdd4af95b265c580a982d5cacf616b4b517b097be05decf; LIL-yardstick: ref_1214_eval_pack.pt sha256:7fb7c547430c6d8eed821c79403f46f5792e511d1c2edad022e6b262c947f5c5, ood_raw_text_15doc_pack.pt sha256:c7ecb2a168dec7e18aad145081c713f00f340a395980693c390b972f7993f581)"
  registry: null
  lane: sealed
  scope: routed_experts_46080_matrices
  head_bits: 16
  measured_by: first-party
---

# DeepSeek-V4.1-Flash-1214 TrellisMX v2 (`2.445 bpw`) for Hyperflare

This Hugging Face model repository stages the click-and-download **Hyperflare (Flare) `v0.7.8`** runtime package for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (revision `8108c1f477ea07125394e8be834696f6f9b13cfe`, MIT License) quantized to **`2.444994 bpw`** (`77.424 GiB/GPU` routed expert payload) using **TrellisMX v2** (`procedural NPK 2.0`, machine label `procedural-npk2`, locked variant `utcvq2-direct-u4096`, layout `trle-v1`) for **two NVIDIA RTX PRO 6000 Blackwell (`96 GiB`, SM120 / `gb202`) GPUs** in `TP=2` / `DCP=2` configuration (`100%` VRAM-resident routed experts, zero host experts, `>= 14.5M` pure-VRAM `DCP=2` KV target). Flare is a native Rust inference runtime (`NVIDIA/hyperflare-inference`). Following the NVIDIA and Local Inference Lab click-and-download Flare repository layout, `main` holds the model card, license, notice, credits, and publisher profile while the `gb202` revision holds only the prepared signed runtime package (no source code, no encoder scripts, no reproduction harnesses, and no source checkpoint shards inside this Hugging Face repository). Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

Quantization, calibration, evaluation, and online QAD/OPD distillation compute (**`8x NVIDIA H100 80GB SXM5`**) was generously donated by **Lambda Inc.**

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`, Flare `v0.7.8`), Local Inference Lab (`hyperflare-recipes` and `flashinfer`/`b12x`), Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), Derek / D-Rock (`eidonix-ai/bvt` reference baselines), QTIP, ExLlamaV3/EXL3, GPTQ, QuIP#, QuaRot, SpinQuant, OCP MX, NVIDIA Nemotron prompt datasets (zero ShareAlike retained), compute donated by Lambda Inc., and Brandon M. Music. See [Credits](#credits) and [`CREDITS.md`](CREDITS.md).

Encoder tooling, SM120 kernel sources, quantization scripts, and reproduction harnesses live separately in the companion GitHub repository ([`github.com/brandonmmusic-max/TrellisMX-v2`](https://github.com/brandonmmusic-max/TrellisMX-v2)), and the public disjoint OPD/QAD splits plus sealed evaluation suites live in [`brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset`](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset).

![TrellisMX v2 Architecture](assets/trellismx_v2_architecture.png)

## Release status matrix

| Milestone | Status | Summary |
| --- | --- | --- |
| Step-0 PTQ (`40` layers × `384` experts = `46,080` matrices) | `qualified` | `2.444994 bpw` achieved (`77.424 GiB/GPU`), `0.07043` nats Equal-11 2K, `0.06232` nats Equal-11 8K, `0.09120` nats OOD-15 2K |
| Gate-0 SM120 silicon validation (`gb202`, 188 SMs) | `qualified` | `14/14` Gate-0 checks passed, `113/113` pytest, `0 / 1,048,576` decode mismatches, `5.197 TW/s` (`1,624.2 GB/s`), `0` sanitizer errors |
| SM120 Hyperflare `v0.7.8` TP=2 / `DCP=2` serving path | `implemented` | `100%` VRAM-resident experts, `C <= 2` mirrored KV, marginal-cost verify scheduler, `>= 14.5M` KV target |
| Online QAD (Wave 1 `120` steps + Step-5a diagnostic + Wave 2 `24` steps) | `qualified` | Completed on Lambda Inc. `8x H100 80GB SXM5`: Wave-1 `P_VAL` `-12.23%` (`0.06506 -> 0.05711`, `0.0` resume diff); Step-5a closed `KEEP_CONTINUOUS_ONLY`; Wave-2 Student-OPD `24/24` passed (`all_passed = true`, `manifest_sha256: c16d6220a1a8224b...`) |
| Post-QAD two-yardstick evaluations (`929,620` zero-floor + `4,008` LIL pos) | `qualified` | Equal-11 `2K` **`0.05804`** (`-17.60%`), `8K` **`0.05163`** (`-17.16%`), OOD-15 `2K` **`0.07726`** (`-15.29%`), `LongCtx-32K` **`0.10616`**; LIL Top-128 `2K` **`0.12132`**, `8K` **`0.09224`**, `OOD-15` **`0.03989`** (vs Native FLARE `8K` **`0.08463`**) |
| Post-QAD draft alignment (`MTP-7` on `P_DRAFT`) | `implemented` | `500/500` steps exported cryptographically bound `6.699 MiB` adapter bank (`< 15 MiB` budget); standalone LoRA-only stub logs `E[tau] = 1.345` analytical / `1.338` MC (native MTP layer attached in SM120 Flare integration) |
| Live SM120 `flare v0.7.8` speed & Agentic + BFCL v4 release gate | `pending` | Mandatory zero-error release gate required prior to signing and publishing `gb202` |

## Codec & memory architecture

- **Codec law:** **TrellisMX v2** (`procedural NPK 2.0`, machine label `procedural-npk2`, locked variant `utcvq2-direct-u4096`, layout `trle-v1`, constants `M_CONST = 0x61C86A4D`, `C_CONST = 0x85EBCA6B`, `lock_sha256 = e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25`).
- **Trellis & hardware operand geometry:** Closed circular tail-biting `4×64` (`256`-weight, `128`-step) rings with constant survivor state count `U = 4,096` across 5 rates `{r20, r25, r30, r35, r40}` (`64 / 80 / 96 / 112 / 128 B/tile`), decoded directly in registers into native `E4M3` operands for SM120 `mxf8f6f4` Tensor Core MMA with per-row FP16 epilogue scales `s0` (`gain[r]` absorbed directly into `s0`, `absorbed-in-s0-fp16`, `0.006713 bpw` overhead).
- **Achieved footprint (`TP=2` on `2× 96 GiB` RTX PRO 6000 Blackwell):** Target `2.445 bpw`; achieved payload `2.438281 bpw` + `s0` overhead `0.006713 bpw` = **`2.444994 bpw`** (`effective_file_bpw = 2.446981`), occupying exactly **`83,133,394,848 B` (`77.424 GiB/GPU`)** on both Rank 0 and Rank 1 (`allocation_sha256 = 69907818298226a429f29dc2a40800d9794167c281106eea6d897df41e2b48d0`, `manifest_sha256 = 120b3542e192795d8d128866d9d71655f99e7ab992b31e01508866c7e032a5ed`).
- **Target LM head & non-routed backbone:** BF16 target LM head with FP32 logits (`head_bits = 16`), BF16 Sparse-MLA compute with FP8 compressed KV (`4` KV source layers `[2, 8, 14, 20]` + `8` sparse index source layers `[2, 8, 14, 20, 24, 28, 32, 36]`), `188.8 GiB` host-RAM or disk-backed Engram tables (`layers [1, 14]`), and `>= 14.5M` pure-VRAM `DCP=2` KV token capacity (`14,644,480` net tokens after `1,024`-page `C <= 2` active-session mirror reserve).

## Step-0 PTQ & Post-QAD distribution fidelity (`qualified`)

### 1. Sealed zero-floor full-vocabulary KLD (`Equal-11 2K`, `Equal-11 8K`, `OOD-15 2K`, `LongCtx-32K`)

All zero-floor measurements evaluate $\mathrm{KL}(P_{\text{ref}} \parallel Q_{\text{cand}})$ in **nats** over the full `129,280`-token vocabulary in FP64 at every next-token position (row $r$ predicts token $r+1$) using identical reference-engine execution (`streaming_mode = layer_outer_ep`, where teacher-vs-teacher KLD is identically `0.0`). Multi-domain aggregates apply strictly equal weight per domain (`1/11` across Equal-11, `1/15` across OOD-15). All four sealed suites passed every protocol invariant: `one_window_per_forward = true`, `max_cal_13gram_overlap = 0.0` (`overlap_gate_strict_passed = true`), bit-exact `r0_repeat_abs_diff = 0.0` determinism, shifted-position canary KLD (`14.86`, `18.35`, `10.34`, and `12.14` nats Post-QAD), and realized teacher token alignment (`72.13%`, `68.97%`, `64.19%`, and `65.30%`). Target LM head precision is BF16 with FP32 logits (`head_bits = 16`).

![Equal-11 and OOD-15 Zero-Floor KLD Breakdown](assets/equal11_zerofloor_breakdown.png)

#### Post-QAD sealed zero-floor results (Final Wave-1 + Wave-2 Student-OPD, manifest `c16d6220a1a8224b...`)

| Sealed Suite (Post-QAD, Zero-Floor) | Windows | Scored Positions | Equal-Domain Mean KLD [BCa 95% CI] | Delta vs Step-0 | Median | p90 | p99 | p99.9 | Max | Top-1 [Wilson 95% CI] | PPL Ratio (Ref -> Cand) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Equal-11 2K** (`equal11_2k`) | `88` (`8`/dom) | `180,136` | **`0.058038`** `[0.052320, 0.065273]` | **`-17.60%`** | `0.009044` | `0.142655` | `0.743083` | `1.983931` | `6.663777` | **`92.40%`** `[92.27%, 92.52%]` | `0.9885` (`3.4584` -> `3.4187`) |
| **Equal-11 8K** (`equal11_8k`) | `44` (`4`/dom) | `360,404` | **`0.051627`** `[0.043761, 0.061564]` | **`-17.16%`** | `0.011241` | `0.125181` | `0.609745` | `1.695797` | `8.963516` | **`92.21%`** `[92.12%, 92.30%]` | `0.9950` (`3.8466` -> `3.8274`) |
| **OOD-15 2K** (`ood15_2k`) | `30` (`2`/dom) | `61,410` | **`0.077257`** `[0.068836, 0.087590]` | **`-15.29%`** | `0.025351` | `0.187176` | `0.793892` | `2.059683` | `6.430495` | **`89.92%`** `[89.68%, 90.16%]` | `1.0072` (`4.9147` -> `4.9499`) |
| **LongCtx-32K** (`longctx_32k`) | `10` (`DSA topk=512`) | `327,670` | **`0.106164`** `[0.086068, 0.128297]` | — | `0.037264` | `0.248165` | `1.105037` | `3.071243` | `11.077434` | **`88.00%`** `[87.89%, 88.11%]` | `1.0675` (`4.3941` -> `4.6909`) |

*LongCtx-32K secondary diagnostics: `pos <= 1024` mean KLD `0.116357` vs `pos > 1024` mean KLD `0.105836` (zero context-length degradation); DSA indexer recall `0.8257` all / `0.8207` `pos > 1024` (below the `0.95` strict recall target because Wave-2 differentiable indexer capture was bounded to `S <= 4096` for 80 GiB H100 VRAM headroom).*

#### Step-0 PTQ sealed zero-floor baseline (Pre-QAD, manifest `120b3542e192795d...`)

| Sealed Suite (Step-0 PTQ, Zero-Floor) | Windows | Scored Positions | Equal-Domain Mean KLD [BCa 95% CI] | Median | p90 | p99 | p99.9 | Max | Top-1 [Wilson 95% CI] | PPL Ratio (Ref -> Cand) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Equal-11 2K** (`equal11_2k`) | `88` (`8`/dom) | `180,136` | **`0.070432`** `[0.063722, 0.079141]` | `0.010525` | `0.170168` | `0.911370` | `2.455855` | `11.116698` | **`91.39%`** `[91.26%, 91.52%]` | `1.0264` (`3.4584` -> `3.5496`) |
| **Equal-11 8K** (`equal11_8k`) | `44` (`4`/dom) | `360,404` | **`0.062318`** `[0.052827, 0.074836]` | `0.013537` | `0.149580` | `0.738566` | `2.074453` | `12.375424` | **`91.15%`** `[91.06%, 91.25%]` | `1.0257` (`3.8466` -> `3.9454`) |
| **OOD-15 2K** (`ood15_2k`) | `30` (`2`/dom) | `61,410` | **`0.091202`** `[0.081653, 0.103121]` | `0.030377` | `0.220411` | `0.912277` | `2.381866` | `7.377036` | **`88.67%`** `[88.41%, 88.91%]` | `1.0473` (`4.9147` -> `5.1470`) |

#### Per-domain KLD summary: Equal-11 2K & Equal-11 8K (equal weight `1/11` each)

| Domain | 2K Step-0 PTQ | 2K Post-QAD | 8K Step-0 PTQ | 8K Post-QAD |
| --- | ---: | ---: | ---: | ---: |
| `agentic` | `0.036374` | `0.031455` | `0.012078` | `0.009917` |
| `chat` | `0.043786` | `0.032664` | `0.037496` | `0.027646` |
| `code` | `0.073158` | `0.065715` | `0.077085` | `0.068910` |
| `legal` | `0.065848` | `0.056062` | `0.047971` | `0.040479` |
| `longctx` | `0.074067` | `0.060213` | `0.068136` | `0.057236` |
| `math` | `0.061091` | `0.052426` | `0.054042` | `0.047820` |
| `multilingual` | `0.163661` | `0.133298` | `0.161530` | `0.128346` |
| `pretrain` | `0.062502` | `0.050333` | `0.047985` | `0.039772` |
| `safety` | `0.056355` | `0.039219` | `0.047696` | `0.033170` |
| `science` | `0.083725` | `0.069952` | `0.067141` | `0.057342` |
| `swe` | `0.054185` | `0.047082` | `0.064340` | `0.057264` |
| **Equal-Domain Mean (`1/11` each)** | **`0.070432`** | **`0.058038`** | **`0.062318`** | **`0.051627`** |

<details>
<summary>Per-domain KLD summary: OOD-15 2K (15 out-of-domain raw text domains, 2 windows each, equal weight 1/15)</summary>

| OOD-15 Domain | Step-0 PTQ KLD (nats) | Post-QAD KLD (nats) |
| --- | ---: | ---: |
| `mechanical_aerospace` | `0.050210` | `0.038969` |
| `earth_climate_science` | `0.059716` | `0.052342` |
| `materials_chemistry` | `0.064147` | `0.057332` |
| `linguistics_grammar` | `0.075272` | `0.064421` |
| `economics_policy` | `0.075362` | `0.065308` |
| `philosophy_ethics` | `0.077040` | `0.065629` |
| `biomedical_clinical` | `0.087034` | `0.067863` |
| `patents_ip` | `0.087751` | `0.070176` |
| `music_art_theory` | `0.084094` | `0.070725` |
| `electrical_engineering` | `0.092429` | `0.079407` |
| `classical_literature` | `0.104492` | `0.087784` |
| `financial_filings` | `0.100178` | `0.088970` |
| `historical_archives` | `0.112212` | `0.095840` |
| `agriculture_ecology` | `0.136087` | `0.115655` |
| `astronomy_astrophysics` | `0.162002` | `0.138431` |
| **Equal-Domain Mean (`1/15` each)** | **`0.091202`** | **`0.077257`** |

</details>

### 2. Step-0 PTQ & Post-QAD LIL-yardstick measurements (`ref_1214_eval_pack.pt` & `ood_raw_text_15doc_pack.pt`)

First-party measurements of **TrellisMX v2 (`2.444994 bpw`)** across all `39` unique documents (`632.88 s` Step-0 / `640.65 s` Post-QAD with `qad_override_layers = 40`) under the LIL-yardstick protocol, reporting full-vocabulary FP64 KLD, same-engine top-128 lumped-tail KLD, cross-engine KLD against the packed B200 FP64 teacher logits, and cross-engine KLD against the bundled SM120 Native 1214 MXFP4 TP4 Flare reference (`native_1214_mxfp4_flare_tp4.logq.pt`, `sha256:349c8ed1f9bf215d99c067bc2db366b8e14a4d20996f9994f8b916af5c83670c`):

![LIL-Yardstick Multi-Reference Comparison](assets/lil_yardstick_comparison.png)

#### Post-QAD LIL-yardstick measurements (Final Wave-1 + Wave-2 Student-OPD)

| LIL-Yardstick Suite (Post-QAD) | Docs / Pos | Same-Engine Full-Vocab KLD [95% CI] | Same-Engine Top-128 Lumped KLD [95% CI] | vs Packed B200 Teacher (Top-128 Lumped) | vs Native Flare TP4 (Top-128 Lumped) | Same-Engine Top-1% | Same-Engine TV95 | PPL Ratio (Same-Engine) |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `2k_prefill_s16` | `16` / `2,032` | `0.151377` `[0.0750, 0.2502]` | **`0.121322`** `[0.0707, 0.1798]` (`-9.01%`) | `0.108308` `[0.0694, 0.1510]` (`88.19%` Top-1) | **`0.095455`** `[0.0516, 0.1443]` (`87.89%` Top-1) | `88.39%` | `0.0853` | `0.8744` (`6.334` -> `5.539`) |
| `8k_prefill_s64` | `8` / `1,016` | **`0.098862`** `[0.0359, 0.1746]` | **`0.092243`** `[0.0350, 0.1600]` (`-15.14%`) | `0.095632` `[0.0369, 0.1644]` (`89.86%` Top-1) | **`0.084634`** `[0.0348, 0.1431]` (`90.45%` Top-1) | `89.86%` | `0.0728` | `0.9235` (`4.709` -> `4.348`) |
| `ood_raw_text` | `15` / `960` | **`0.042187`** `[0.0287, 0.0593]` | **`0.039889`** `[0.0270, 0.0564]` (`-12.79%`) | `0.041126` `[0.0281, 0.0571]` (`92.29%` Top-1) | — | **`93.02%`** | `0.0615` | `1.0082` (`3.856` -> `3.887`) |

*Post-QAD per-domain `ood_raw_text` same-engine full-vocab / top-128 lumped KLD: `code_python` `0.018399` / `0.018363` (`98.44%` Top-1), `code_rust` `0.039277` / `0.037024` (`94.14%` Top-1), `prose_docs` `0.052352` / `0.047674` (`88.67%` Top-1), `prose_paper` `0.052774` / `0.051113` (`92.19%` Top-1).*

#### Step-0 PTQ LIL-yardstick baseline (Pre-QAD)

| LIL-Yardstick Suite (Step-0 PTQ) | Docs / Pos | Same-Engine Full-Vocab KLD [95% CI] | Same-Engine Top-128 Lumped KLD [95% CI] | vs Packed B200 Teacher (Top-128 Lumped) | vs Native Flare TP4 (Top-128 Lumped) | Same-Engine Top-1% | Same-Engine TV95 | PPL Ratio (Same-Engine) |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `2k_prefill_s16` | `16` / `2,032` | `0.146715` `[0.0852, 0.2181]` | `0.133332` `[0.0782, 0.1991]` | `0.117635` `[0.0734, 0.1685]` (`88.14%` Top-1) | `0.107069` `[0.0613, 0.1601]` (`87.99%` Top-1) | `87.89%` | `0.0899` | `0.9453` (`6.334` -> `5.988`) |
| `8k_prefill_s64` | `8` / `1,016` | `0.115545` `[0.0404, 0.2036]` | `0.108698` `[0.0394, 0.1902]` | `0.114139` `[0.0444, 0.1972]` (`87.99%` Top-1) | `0.105657` `[0.0415, 0.1807]` (`89.37%` Top-1) | `88.29%` | `0.0767` | `1.0182` (`4.709` -> `4.794`) |
| `ood_raw_text` | `15` / `960` | `0.048121` `[0.0328, 0.0684]` | `0.045738` `[0.0312, 0.0653]` | `0.047299` `[0.0324, 0.0672]` (`91.04%` Top-1) | — | `92.08%` | `0.0662` | `1.0247` (`3.856` -> `3.951`) |

*Cross-engine teacher sanity floor (unquantized reference engine vs packed B200 teacher / vs native SM120 Flare TP4, top-128 lumped-tail): `2k_prefill_s16` = `0.067430` / `0.071810` nats; `8k_prefill_s64` = `0.071453` / `0.068087` nats; `ood_raw_text` = `0.013000` nats vs B200.*

#### Prose comparison against published community/LIL reference baselines (excluded from `model-index`)

The table below compares **first-party** TrellisMX v2 Step-0 PTQ and Post-QAD top-128 lumped-tail measurements against **third-party published community/LIL reference baselines** reported on the identical `ref_1214_eval_pack.pt` and `ood_raw_text_15doc_pack.pt` evaluation packs (third-party values appear strictly in this prose table and are excluded from `model-index`):

| Checkpoint (Source & Protocol) | Bitrate | `2k_prefill_s16` Top-128 KLD | `8k_prefill_s64` Top-128 KLD | `ood_raw_text` Top-128 KLD | `ood_raw_text` Top-1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TrellisMX v2 Post-QAD** (first-party, vs Native Flare TP4) | **`2.445 bpw`** | **`0.09545`** | **`0.08463`** | — | — |
| **TrellisMX v2 Post-QAD** (first-party, vs Packed B200 Teacher) | **`2.445 bpw`** | `0.10831` | `0.09563` | `0.04113` | `92.29%` |
| **TrellisMX v2 Post-QAD** (first-party, same-engine Top-128) | **`2.445 bpw`** | `0.12132` | `0.09224` | `0.03989` | **`93.02%`** |
| **TrellisMX v2 Step-0 PTQ** (first-party, same-engine Top-128) | **`2.445 bpw`** | `0.13333` | `0.10870` | `0.04574` | `92.08%` |
| `BVT3` PTQ (third-party Eidonix / LIL ref, `eidonix-ai/bvt`) | `2.42 bpw` | `0.15312` | `0.15427` | `0.05190` | `90.0%` |
| `BVT v3.2` Step-0 PTQ (third-party LIL ref, `eidonix-ai/bvt`) | `2.50 bpw` | `0.14440` | `0.13360` | `0.04197` | — |
| `BVT v3.2` Post-QAD (third-party LIL ref, `1,024` steps / `268.4M` tok) | `2.50 bpw` | — | — | `0.0346–0.0354` | — |
| `LIL v8` TrellisMX Post-QAD (third-party LIL ref) | `2.50 bpw` | `0.09900` | `0.08890` | `0.02894` (Flare live) | — |

*Protocol note: Published `BVT3`, `BVT v3.2`, and `LIL v8` reference values are community/LIL baselines on `ref_1214_eval_pack.pt` and `ood_raw_text_15doc_pack.pt`. First-party TrellisMX v2 measurements include all three top-128 lanes (vs Native Flare TP4, vs Packed B200 Teacher, and same-engine) alongside full-vocabulary FP64 KLD.*

## Global cross-layer bit allocation & SQNR (`qualified`)

The global cross-layer Lagrangian dynamic-programming allocator (`global-cross-layer-lagrangian-dp`) assigns independent rates across all `46,080` routed-expert matrices (`40` layers × `384` experts × `3` projections) under `5`-bootstrap stability validation (`93.72%` exact mean agreement, `90.78%` minimum, `99.96%` within-1-rate agreement; `15,981.11 s` full 40-layer PTQ runtime on `8x H100`):

![Global Cross-Layer Bit Allocation and SQNR](assets/mckp_allocation_and_sqnr.png)

| Rate Allocation / Quality Metric | Verified Value |
| --- | --- |
| Matrix rate histogram (`46,080` matrices) | `r20: 27,393` (`59.45%`), `r25: 6,596` (`14.31%`), `r30: 5,548` (`12.04%`), `r35: 3,472` (`7.54%`), `r40: 3,071` (`6.66%`) |
| Per-projection mean payload bitrate | `gate`: `2.329915 bpw` · `up`: `2.356738 bpw` · `down`: `2.628190 bpw` |
| Mean weight SQNR (`dB`) | `gate`: `12.684 dB` · `up`: `12.840 dB` · `down`: `14.036 dB` |
| Mean Hessian-weighted H-SQNR (`dB`) | `gate`: `18.819 dB` · `up`: `17.962 dB` · `down`: `18.691 dB` |
| Coupled-`W2` guard acceptance fraction | `4.59%` (`0.0459`) across all 40 layers (`34.38%` Layer 0, `30.08%` Layer 39) |

## Gate-0 SM120 silicon validation (`qualified`)

Validated directly on physical SM120 (`gb202`, `188`-SM NVIDIA RTX PRO 6000 Blackwell) silicon (`14/14` checks passed, `113/113` pytest tests passed, `0` `compute-sanitizer` errors):

| SM120 Silicon Verification Gate | Measured Result | Status |
| --- | --- | --- |
| Exhaustive `2^20`-state bit-exact decode verification | `0 / 1,048,576` mismatches | `qualified` |
| Cold GDDR7 `r25` streaming bandwidth & latency | `5.197 TW/s` · `1,624.2 GB/s` · `3.405 µs/expert` | `qualified` |
| Decode kernel register ceiling & stack spills | `<= 128` GPRs · `0 B` spills · `0` hot-loop `MOV R, UR` | `qualified` |
| Prefill workgroup register count & spills | `168` WG GPRs · `0 B` spills | `qualified` |
| `half2` Viterbi max relative MSE vs FP32 | `4.022e-06` (`< 1e-4` limit) | `qualified` |
| `mxf8f6f4` 4-way packed scale selector matrix | `16/16` exact | `qualified` |
| Green Context SM partitioning (`slab` AllReduce) | `184+4` (`188`-SM GB202) | `qualified` |
| `compute-sanitizer` memcheck | `0` errors | `qualified` |

## Online QAD completion & remaining release gates

### Online QAD (Wave 1 continuous + Step-5a diagnostic + Wave 2 student OPD, `qualified`)

![Online QAD Training Dynamics](assets/qad_training_dynamics.png)

All 8 stages of the Lambda Inc. `8x NVIDIA H100 80GB SXM5` distillation pipeline completed cleanly over the `124,518,400`-token `P_QAD` split (`59.5–70.1 GiB` peak VRAM):

- **Wave 1 Continuous QAD (`120 / 120` steps, `qualified`):** Updated orthogonal `[1, 32]` MXFP8-STE dense carriers (`lr = 5e-6`) and per-expert FP16 `s0` scales (`lr = 1.5e-4`) with routed `procedural-npk2` codes frozen (`EP=8`, `1` spike skip, run-low batch KL `0.03504` at step `92`). Held-out 64-window `P_VAL` KLD dropped **`0.065062 -> 0.060089`** (Step 20, `-7.64%`, `z = +5.339`) **`-> 0.057105`** (Step 120, **`-12.23%`** cumulative, `0.0` bit-exact checkpoint-resume diff, `all_passed = true`).
- **Step-5a `543.6B` Discrete QAD Diagnostic (`6` steps -> `KEEP_CONTINUOUS_ONLY`):** `int8 dW` streaming (`59.58–60.42 GiB` VRAM, `S3R-EC` + QuEST STE + `half2` windowed re-Viterbi at `tau = 0.05`) observed `0.0004%..0.0017%` per-step flip rates (`3,561` total tiles) with `100%` 4-step flip reversal on steps `4..6`; the fail-closed gate retained the Wave-1 Step-120 checkpoint.
- **Wave 2 Student-OPD (`24 / 24` steps, `qualified`):** Mixed `25%` live `T=1.0` student rollouts (`15–16 / 16` accepted per OPD step, `Step 16 OPD KL = 0.03386`) under Skew-JSD with `--aux-bias-gamma 0.0` and `S <= 4096` differentiable indexer bound; passed all final canaries (`all_passed = true`, `ep8_max_over_mean = 1.899x`, `effective_bpw = 2.670`, `r20_mass = 44.90%`, `recall_32k = 0.8983`, `kld_32k = 0.1241`, `jaccard_drift_pp = 13.23`) and exported manifest `c16d6220a1a8224b...`.

| Post-QAD & Serving Deliverable | Target Suite / Metric | Status |
| --- | --- | --- |
| Post-QAD Zero-Floor KLD | `Equal-11 2K` `0.05804` (`-17.60%`), `Equal-11 8K` `0.05163` (`-17.16%`), `OOD-15 2K` `0.07726` (`-15.29%`), `LongCtx-32K` `0.10616` | `qualified` |
| Post-QAD LIL-Yardstick KLD | Top-128 `2K` `0.12132` (`-9.01%`), `8K` `0.09224` (`-15.14%`), `OOD-15` `0.03989` (`-12.79%`); vs Native FLARE `8K` `0.08463` | `qualified` |
| Post-QAD Draft Alignment | `500/500` steps on disjoint `P_DRAFT` (`4,194,304` tokens); exported `6.699 MiB` bound adapter bank (`E[tau] = 1.345` standalone LoRA-only stub) | `implemented` |
| Live SM120 `flare v0.7.8` TP=2 / `DCP=2` Benchmarks | Cold prefill (`8k–128k`) & sustained decode (`0k`, `32k`, `128k`, `C=1..32`, `llm-inference-bench v0.9.2`, `T=1.0`) | `pending` |
| Mandatory Release Gate (Agentic + BFCL v4) | Streamed multi-turn/tool-calling suite + BFCL v4 (7 categories, `T=1.0`), strictly `0` server errors | `pending` |

The `gb202` hardware revision containing the signed SM120 `TP=2` / `DCP=2` Flare runtime package, launch commands, live throughput tables, and release-gate verification results will be published after online QAD and the mandatory live SM120 release gate complete with zero server errors.

## Credits

- **Compute donation:** **Lambda Inc.** ([`lambda.ai`](https://lambda.ai)) generously donated the **8x NVIDIA H100 80GB SXM5** GPU compute used for on-policy rollout collection, disjoint dataset construction, Hessian and KL-weighted sensitivity calibration, 40-layer TrellisMX v2 quantization, zero-floor and LIL-yardstick evaluation, and online QAD/OPD distillation.
- **Base model:** DeepSeek-V4.1-Flash-1214 by DeepSeek AI ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), revision `8108c1f477ea07125394e8be834696f6f9b13cfe`, MIT License). All 40 transformer layers, Sparse-MLA attention weights, routed and shared MoE experts, vision tower, Engram embedding tables, tokenizer (`129,280` vocabulary), chat template, and initial MTP and Markov heads originate from this release.
- **Serving runtime:** Hyperflare (Flare) `v0.7.8`, [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (Apache-2.0), developed by NVIDIA Hyperflare contributors together with Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), Jason Cook, and community contributors. Native Rust execution, Helios graph scheduling, `DCP=2` KV management, and exact multi-rank vocabulary-parallel rejection sampling are provided by Flare.
- **Model recipes, SM120 kernels, CSF encoding, evaluation yardstick, and release layout:** Local Inference Lab and Luke Alonso (`lukealonso`) for `b12x` SM120 Blackwell MoE/attention/GEMM kernels and FlashInfer ([`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer), [`lukealonso/b12x`](https://github.com/lukealonso/b12x), Apache-2.0), [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) (Apache-2.0), lossless Compressed Scale Format (CSF) MXFP4 block-scale encoding, `llm-inference-bench v0.9.2`, the LIL-yardstick evaluation suite, KQuant/QSRT inspiration for register-level trellis decoding directly into low-precision Tensor Core operands (`E4M3` / `E2M1`), and the multi-branch click-and-download Flare Hugging Face release layout established in [`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE); with Martin Vit (`voipmonitor`) for split-lagged mHC overlapped with PCIe AllReduce, compact prequantized W4A8 MoE kernels, fused RoPE registration, BF16 TC-GEMV, and SM120 PCIe `RO=1` collective optimizations.
- **Community trellis quantization baselines:** Derek / D-Rock ([`eidonix-ai/bvt`](https://github.com/eidonix-ai/bvt), Apache-2.0) for BitVectorTrellis (`BVT3` and `BVT v3.2`) reference benchmark results reported on the shared `ref_1214_eval_pack.pt` and `ood_raw_text_15doc_pack.pt` evaluation packs.
- **Trellis, error-feedback, incoherence, and microscaling foundations:** TrellisMX v2 builds on trellis quantization and procedural-codebook prior art from **QTIP** (Albert Tseng, Qingyao Sun, David Hou, and Christopher De Sa, "QTIP: Quantization with Trellises and Incoherence Processing", NeurIPS 2024) and **ExLlamaV3 / EXL3** (turboderp and contributors, [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3), MIT License), alongside error-feedback, rotation, and microscaling methods from **GPTQ** (Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh, ICLR 2023), **QuIP** (Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, and Christopher De Sa, NeurIPS 2023), **QuIP#** (Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, and Christopher De Sa, ICML 2024), **QuaRot** (Saleh Ashkboos et al., NeurIPS 2024), **SpinQuant** (Zechun Liu et al., 2024), and the **OCP Microscaling (MX) Formats Specification** (Bita Darvish Rouhani et al., 2023).
- **Prompt and evaluation corpora (zero ShareAlike retained):** NVIDIA Nemotron open post-training, cascade, safety, and SWE prompt collections ([`nvidia/Nemotron-Post-Training-Dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2), [`nvidia/Nemotron-Cascade-2-SFT-Data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data), [`nvidia/Nemotron-Cascade-2-RL-data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-RL-data), [`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces)) under their upstream NVIDIA Open Data / CC-BY license terms, complemented by public Parquet corpora (`HuggingFaceFW/fineweb-edu`, `HuggingFaceFW/fineweb-2`, `HuggingFaceFW/finepdfs`, `common-pile/*`, `wikimedia/wikipedia`, `codeparrot/codeparrot-clean`, `FiscalNote/billsum`, `coastalcph/lex_glue`, `PKU-Alignment/PKU-SafeRLHF`, `ccdv/*`, `HuggingFaceTB/*`, `HuggingFaceH4/*`, `EleutherAI/hendrycks_math`, `princeton-nlp/SWE-bench_*`, `allenai/*`). Every ShareAlike-licensed source row (`2,338` rows / `10,703,429` tokens) was excluded during dataset construction (`0` ShareAlike rows and `0` ShareAlike tokens retained).
- **TrellisMX v2 codec, SM120 kernels, rate allocation, QAD/OPD dataset curation, evaluation, and packaging:** **Brandon M. Music** (Local Inference Lab). Original contributions include the **TrellisMX v2** (`procedural NPK 2.0`, machine label `procedural-npk2`, locked variant `utcvq2-direct-u4096`, layout `trle-v1`) closed circular tail-biting 5-rate `U=4,096` trellis codec decoded in registers into native `E4M3` Tensor Core (`mxf8f6f4`) operands with `s0` FP16 epilogue gain absorption, global cross-layer Lagrangian DP decoupled 3-matrix rate allocation (building on ShapleyMCG), KL-weighted LDLQ / CurveTQ / LLVQ / coupled-`W2` quantization, SM120 `half2` Viterbi and cold-GDDR7 streaming kernels, zero-overlap 13-gram OPD/QAD dataset curation, Hyperflare `v0.7.8` TP=2 / `DCP=2` integration, full-vocabulary FP64 fidelity verification, and Flare package staging.
