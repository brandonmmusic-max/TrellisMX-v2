---
license: apache-2.0
task_categories:
- text-generation
language:
- en
- zh
- es
- fr
- ja
- multilingual
tags:
- qad
- opd
- on-policy-distillation
- quantization
- trellismx
- deepseek
- mxfp4
- mxfp8
size_categories:
- 100M<n<1B
pretty_name: DeepSeek-V4.1-Flash-1214 TrellisMX v2 OPD & QAD Disjoint Splits and Sealed Evaluation Suites
---

# DeepSeek-V4.1-Flash-1214 TrellisMX v2 OPD & QAD Dataset (`disjoint_splits_v2` & `sealed_eval_v2`)

This public Hugging Face dataset publishes the strictly disjoint, 13-gram decontaminated, zero-ShareAlike tokenized training, calibration, validation, speculative draft-alignment, and sealed evaluation packs built for **TrellisMX v2** (`procedural NPK 2.0`, machine label `procedural-npk2`, locked variant `utcvq2-direct-u4096`, layout `trle-v1`) quantization and online Quantization-Aware / On-Policy Distillation (QAD / OPD) of [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (revision `8108c1f477ea07125394e8be834696f6f9b13cfe`). Every `.safetensors` pack stores a single contiguous `int32` tensor under key `input_ids` with shape `[num_windows, seq_len]`, tokenized directly with the exact DeepSeek-V4.1-Flash-1214 tokenizer (`vocab_size = 129,280`, `eos_token_id = 1`, deterministic construction seed `20261223`).

On-policy rollout generation, disjoint split construction, 13-gram zero-overlap decontamination, and sealed evaluation suite generation compute (**`8x NVIDIA H100 80GB SXM5`**) was generously donated by **Lambda Inc.**

Built with DeepSeek AI (`DeepSeek-V4.1-Flash-1214`), NVIDIA Nemotron open post-training and cascade prompt datasets (zero ShareAlike retained), NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`), Local Inference Lab (`hyperflare-recipes` and `flashinfer`/`b12x`), Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), Derek / D-Rock (`eidonix-ai/bvt`), QTIP, ExLlamaV3/EXL3, GPTQ, QuIP#, QuaRot, SpinQuant, OCP MX, compute donated by Lambda Inc., and Brandon M. Music. See [Credits](#credits) and [`CREDITS.md`](CREDITS.md).

![TrellisMX v2 OPD and QAD Dataset Composition](assets/qad_opd_dataset_composition.png)

## Dataset overview & status

- **Dataset schema versions:** `trellismx.v2.disjoint-splits.v1` (`disjoint_splits_v2/packs/`, `509 MB`, `130,285,568` packed tokens across `38,842` windows) and `trellismx.v2.equal11-eval-seal.v1` (`sealed_eval_v2/`, `14 MB`, `929,792` unique tokens across `172` windows and `891,111` unique 13-grams).
- **Status:** `qualified` (`0.0` calibration-to-eval 13-gram overlap verified across `Equal-11 2K`, `Equal-11 8K`, and `OOD-15 2K`; `0` ShareAlike rows and `0` ShareAlike tokens retained).
- **Total packed token volume:** `131,215,360` tokens across all training, calibration, validation, draft-alignment, and sealed evaluation packs (`124,518,400` in `P_QAD`, `1,048,576` in `P_CAL`, `524,288` in `P_VAL`, `4,194,304` in `P_DRAFT`, and `929,792` in `sealed_eval_v2`).

## Splits & cryptographic file inventory

### 1. Disjoint training, calibration, validation, and draft packs (`disjoint_splits_v2/packs/`, `509 MB`)

| Split / File | Bucket / Role | `seq_len` | Windows | Packed Tokens | Boundary Drops | SHA-256 (`splits_manifest.json`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `disjoint_splits_v2/packs/P_QAD_2048.safetensors` | `short_2k_4k` QAD/OPD train | `2,048` | `22,800` | `46,694,400` | `89` | `27639ecdec6c0cb65376cdb984a287a1f33d0072ee2f9f49249716c59d8f81a7` |
| `disjoint_splits_v2/packs/P_QAD_4096.safetensors` | `short_2k_4k` QAD/OPD train | `4,096` | `11,400` | `46,694,400` | `4` | `eab1ba7b79094f846b2f5a32509fc122918d6b8c36918b93e16a99cde10b0d16` |
| `disjoint_splits_v2/packs/P_QAD_8192.safetensors` | `long_8k_16k` QAD/OPD train | `8,192` | `1,900` | `15,564,800` | `0` | `e2dc878a4b7cbd452080b5fad41707b193e7fb0ad6b9390f5c9dd4b52319b1f3` |
| `disjoint_splits_v2/packs/P_QAD_16384.safetensors` | `long_8k_16k` QAD/OPD train | `16,384` | `950` | `15,564,800` | `0` | `b4c2ef427639b3ad4f84bf4f8904777eab54b645469b2e1e2881f62e754c1ff6` |
| `disjoint_splits_v2/packs/P_CAL.safetensors` | Hessian / KL-LDLQ calibration & coupled-`W2` 85/15 guard (`868` train / `147` guard clusters) | `2,048` | `512` | `1,048,576` | `9` | Manifest-verified at upload |
| `disjoint_splits_v2/packs/P_VAL.safetensors` | Disjoint validation split (`+ P_VAL_13grams.npy`) | `2,048` | `256` | `524,288` | `0` | Manifest-verified at upload |
| `disjoint_splits_v2/packs/P_DRAFT.safetensors` | Disjoint post-QAD `MTP-7` draft alignment (`189` docs) | `4,096` | `1,024` | `4,194,304` | `7` | Manifest-verified at upload |
| `disjoint_splits_v2/packs/boilerplate_13grams.npy` | Ubiquitous boilerplate 13-gram exclusion list (`2,213` hashes) | — | — | — | — | Auxiliary `uint64` index |

`P_QAD` packs `124,518,400` tokens across `37,050` windows (`75.0%` short `2K–4K` = `93,388,800` tokens; `25.0%` long `8K–16K` = `31,129,600` tokens; `93` boundary windows dropped during packing; expanded from `65,536,000` tokens in `345.95 s`).

### 2. Sealed evaluation suites (`sealed_eval_v2/`, `14 MB`, `eval_seal.json`)

Every sealed multi-domain suite assigns strictly equal weight per domain (`1/11` across Equal-11 domains; `1/15` across OOD-15 domains). Combined packs and per-domain shards carry pinned SHA-256 digests in `manifests/eval_seal.json`:

| Suite | Combined Safetensors File | Domains | Weight / Domain | `seq_len` | Windows | Tokens | Scored Positions | SHA-256 (`eval_seal.json`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `equal11_2k` | `sealed_eval_v2/equal11/equal11_2k_all.safetensors` | `11` | `1/11` | `2,048` | `88` (`8`/dom) | `180,224` | `180,136` | `85afdce8188988b6fd46df7b163ac8a0f9e3a35b6603eae85c5c8ecb586752af` |
| `equal11_8k` | `sealed_eval_v2/equal11/equal11_8k_all.safetensors` | `11` | `1/11` | `8,192` | `44` (`4`/dom) | `360,448` | `360,404` | `4937929bec10ae8541bcbfd62d39e53b0af6652bde5d131d9b7f5b591f2860e2` |
| `ood15_2k` | `sealed_eval_v2/ood15/ood15_all.safetensors` | `15` | `1/15` | `2,048` | `30` (`2`/dom) | `61,440` | `61,410` | `f8a2f0ec174b3910dfb739aaace1910b5f0ebca1704e076659d85761f32c74b6` |
| `longctx_32k` | `sealed_eval_v2/longctx_32k/longctx_32k_needles.safetensors` | `1` (10 depths `0.05–0.97`, `dsa_recall_gate = 0.95`) | `1.0` | `32,768` | `10` | `327,680` | `327,670` | `49c53462f78624fa8bdd4af95b265c580a982d5cacf616b4b517b097be05decf` |

Companion 13-gram `uint64` decontamination indices included under `sealed_eval_v2/`:
- `sealed_eval_v2/all_eval_13grams.npy` (`891,111` unique 13-grams across all sealed suites)
- `sealed_eval_v2/equal11/equal11_13grams.npy` (`503,789` unique 13-grams)
- `sealed_eval_v2/ood15/ood15_13grams.npy` (`60,186` unique 13-grams)
- `sealed_eval_v2/longctx_32k/longctx_32k_13grams.npy` (`327,512` unique 13-grams)

<details>
<summary>Per-domain sealed evaluation file SHA-256 inventory (37 per-domain safetensors files)</summary>

#### Equal-11 2K (`8 × 2,048 = 16,384` tokens per domain)

| Domain | File | SHA-256 |
| --- | --- | --- |
| `agentic` | `sealed_eval_v2/equal11/equal11_2k_agentic.safetensors` | `df950d594b3eb4eaabdc5c3877ad0749bb41a6f201b850b319d60ad9e84a8dac` |
| `chat` | `sealed_eval_v2/equal11/equal11_2k_chat.safetensors` | `f25ab7f4a49391d04d8b93bacab0846b0f27f9a97506955bf4bb5f8a146f1ee4` |
| `code` | `sealed_eval_v2/equal11/equal11_2k_code.safetensors` | `676946379c1de2f84efabc04207f71dd9c9f8ee5072003e562ede817986d30f6` |
| `legal` | `sealed_eval_v2/equal11/equal11_2k_legal.safetensors` | `20b2a4030740d9b78dbb81114fb48c533e51d39cd6bc453a4e1ce49978d8077c` |
| `long_context` | `sealed_eval_v2/equal11/equal11_2k_long_context.safetensors` | `5a06675e047195180833c1a3bc0e8813cd3b2279264b0a1fbbbe3343ea1c2f2f` |
| `math` | `sealed_eval_v2/equal11/equal11_2k_math.safetensors` | `1e2dbf4b1977e1f0ce2d8cffc036a05282910181e9d02668942aa2c1a9292729` |
| `multilingual` | `sealed_eval_v2/equal11/equal11_2k_multilingual.safetensors` | `164a0ddbcd9b8479ab99f1a676a1479546f0378cef3ddcb4a958a05c84f14919` |
| `pretraining` | `sealed_eval_v2/equal11/equal11_2k_pretraining.safetensors` | `047dd1826117199c2a724304e67652084639b7f76e774ef668ed1ddadb579fb8` |
| `safety` | `sealed_eval_v2/equal11/equal11_2k_safety.safetensors` | `556e7225b3ab22193a60abeb0e3de306c3460459cc07b0647edcf98f711249e5` |
| `science` | `sealed_eval_v2/equal11/equal11_2k_science.safetensors` | `8a501793a1057a4927687c3a3575275ab2b754a7ff61375908e5fbea28a201fe` |
| `swe` | `sealed_eval_v2/equal11/equal11_2k_swe.safetensors` | `2ea9ad2e2f737eb6882b5e60eb55a883cc4ae2eabe39c408e8c959dd55063d61` |

#### Equal-11 8K (`4 × 8,192 = 32,768` tokens per domain)

| Domain | File | SHA-256 |
| --- | --- | --- |
| `agentic` | `sealed_eval_v2/equal11/equal11_8k_agentic.safetensors` | `931ea5b2b9be07da1f83a48b9239eebf1968a2c15534847ccf6eff6c1aeb1bd3` |
| `chat` | `sealed_eval_v2/equal11/equal11_8k_chat.safetensors` | `c817d238f35421ab5532a6d3f87444d126cff20c7fe1f91dd3a9f562076ecdb7` |
| `code` | `sealed_eval_v2/equal11/equal11_8k_code.safetensors` | `6bb6966f928a197283b7c632d91149b3815c546ea05f1c131d301e9cd217b720` |
| `legal` | `sealed_eval_v2/equal11/equal11_8k_legal.safetensors` | `b3118993ac9f213f8174383ecf8a4c41e194bd8f143b94633cfa2f15fb73228b` |
| `long_context` | `sealed_eval_v2/equal11/equal11_8k_long_context.safetensors` | `f6fd0d85c124dd909f3c8371e27a42577512d3e1c2785769f8bfe0fcd8d6c8fb` |
| `math` | `sealed_eval_v2/equal11/equal11_8k_math.safetensors` | `a842e89cc3acc768ee787d55565ac837698336301947535c1bd4ee5ce2c587c3` |
| `multilingual` | `sealed_eval_v2/equal11/equal11_8k_multilingual.safetensors` | `c6b3a2bb4ee4302e4d68bd104ebb0d14cf0124f12b4914bc74e3145cda3d07d7` |
| `pretraining` | `sealed_eval_v2/equal11/equal11_8k_pretraining.safetensors` | `8253535bf64e77540e08ebeadab45c8b5df643a20c0a319129601222aec59a99` |
| `safety` | `sealed_eval_v2/equal11/equal11_8k_safety.safetensors` | `c2df5c0880dd921064452b31dc1b42d8e924772b42cf73beef0b0bd8fd369bbb` |
| `science` | `sealed_eval_v2/equal11/equal11_8k_science.safetensors` | `222f32a1bb5eb991d0346d5c725791bc6c134133a29f06289fad1ed6f45e2cb9` |
| `swe` | `sealed_eval_v2/equal11/equal11_8k_swe.safetensors` | `e2cf08b80259e5b3432d54531e603b42e5bb9bc73cd3b07d037f951adccbf101` |

#### OOD-15 2K (`2 × 2,048 = 4,096` tokens per domain)

| Domain | File | SHA-256 |
| --- | --- | --- |
| `agriculture_ecology` | `sealed_eval_v2/ood15/ood15_agriculture_ecology.safetensors` | `545930cdde0d134c61cf2c27bd0065310a103b5ef931aa6e7435b7e46966826a` |
| `astronomy_astrophysics` | `sealed_eval_v2/ood15/ood15_astronomy_astrophysics.safetensors` | `f84d7925ae95c7e4f145f053e9884654f37cadce7661dbcbfbccd50aa73d7be9` |
| `biomedical_clinical` | `sealed_eval_v2/ood15/ood15_biomedical_clinical.safetensors` | `3ff858d47fdf89f254dfd488aac6a97ae432d80a83ce1141684e6c6d20364633` |
| `classical_literature` | `sealed_eval_v2/ood15/ood15_classical_literature.safetensors` | `c484860f9423fd8254b2f490315ae9edd2ed0ea33954bee8b9d281ce01e4d030` |
| `earth_climate_science` | `sealed_eval_v2/ood15/ood15_earth_climate_science.safetensors` | `e3afdf85015ccc1e74a2ea6fa2bb6923003640c345dc945cda265fd2d76741c2` |
| `economics_policy` | `sealed_eval_v2/ood15/ood15_economics_policy.safetensors` | `90c3ba339adca13939a94bdc4fdd135f631016f29b63190be6b011603fb9a274` |
| `electrical_engineering` | `sealed_eval_v2/ood15/ood15_electrical_engineering.safetensors` | `823a6ccfd1ba405f60034a655fc5578c5f92ba9ab26b3e17ef82cdeb264ff967` |
| `financial_filings` | `sealed_eval_v2/ood15/ood15_financial_filings.safetensors` | `16269b4b8b589c6708b3339452d1bb5a6d07f90b772fd1ed0ff741e05e434cf2` |
| `historical_archives` | `sealed_eval_v2/ood15/ood15_historical_archives.safetensors` | `3f45c98ee18d466fc82090744b13602060f69a931f8461a2880e47dd49672478` |
| `linguistics_grammar` | `sealed_eval_v2/ood15/ood15_linguistics_grammar.safetensors` | `bf62e3cdb8e5a165fd45a53d4ab173f14a1eda500006a307b1d184f5767db824` |
| `materials_chemistry` | `sealed_eval_v2/ood15/ood15_materials_chemistry.safetensors` | `b39119dc6d84a8953dd14a22c619b5bea80d2ce81ffb16236a7c343f9900c8f0` |
| `mechanical_aerospace` | `sealed_eval_v2/ood15/ood15_mechanical_aerospace.safetensors` | `c761de21cf3e6b2554f10c2209f7273cc66c866973f4c54881dad605925315cd` |
| `music_art_theory` | `sealed_eval_v2/ood15/ood15_music_art_theory.safetensors` | `8b6585e78ce1403c07feaa27b37805e9071d9a52e2daf50a3e14ddd0590152db` |
| `patents_ip` | `sealed_eval_v2/ood15/ood15_patents_ip.safetensors` | `df8d3c111eaeb5c30d7a3280dde22ac1ec3edf2b45dd5a3b86cb2b584665d17d` |
| `philosophy_ethics` | `sealed_eval_v2/ood15/ood15_philosophy_ethics.safetensors` | `61d0fa52359d4e4b60325024f90cf4bab23859756602b5d9adb5bda9ab1e9b9b` |

</details>

## `P_QAD` 55/45 on-policy/raw composition & domain token table

`P_QAD` packs exactly **`124,518,400` tokens** across four fixed-length files (`P_QAD_{2048,4096,8192,16384}.safetensors`), combining:
- **`55.0%` On-Policy `T=1.0` Rollouts (`68,485,120` packed tokens):** Drawn from `72,220,672` collected rollout tokens (including packing headroom prior to fixed-window boundary trimming). Completions were generated on-policy by `DeepSeek-V4.1-Flash-1214` at default sampling (`temperature=1.0`, `top_p=1.0`).
- **`45.0%` Clean Raw Equal-11 Complement (`56,033,280` packed tokens):** Drawn from public, script-free Parquet corpora covering `pretraining` (`14.00%`), `code` (`7.00%`), `multilingual` (`7.00%`), `legal` (`6.00%`), `safety` (`3.67%`), `science` (`3.67%`), and `long_context` (`3.66%`).
- **Length stratification:** `75.0%` short `2K–4K` (`93,388,800` tokens) and `25.0%` long `8K–16K` (`31,129,600` tokens).
- **Domain caps (token-share basis):** `swe` capped at `<= 12%` (`11.65%` achieved) and `tool_agentic` capped at `<= 13%` (`1.62%` achieved).

The table below reports exact pre-trim stream token counts (`72,220,672` rollout + `56,033,280` raw = `128,253,952` collected tokens before `93` boundary windows are dropped to yield exactly `124,518,400` packed tokens):

| Domain | On-Policy Rollout Tokens | Raw Complement Tokens | Combined Collected Tokens | Share of Collected Stream |
| --- | ---: | ---: | ---: | ---: |
| `pretraining` | `0` | `17,432,576` | `17,432,576` | `13.59%` |
| `code` | `7,381,761` | `8,716,288` | `16,098,049` | `12.55%` |
| `swe` | `14,942,208` | `0` | `14,942,208` | `11.65%` |
| `chat` | `14,617,301` | `0` | `14,617,301` | `11.40%` |
| `long_context` | `7,001,622` | `4,557,374` | `11,558,996` | `9.01%` |
| `rl_mixed` | `9,528,904` | `0` | `9,528,904` | `7.43%` |
| `math` | `8,849,736` | `0` | `8,849,736` | `6.90%` |
| `multilingual` | `0` | `8,716,288` | `8,716,288` | `6.80%` |
| `legal` | `0` | `7,471,104` | `7,471,104` | `5.83%` |
| `safety` | `879,311` | `4,569,825` | `5,449,136` | `4.25%` |
| `science` | `0` | `4,569,825` | `4,569,825` | `3.56%` |
| `stem` | `3,934,141` | `0` | `3,934,141` | `3.07%` |
| `tool_agentic` | `2,076,416` | `0` | `2,076,416` | `1.62%` |
| `instruction_following` | `1,853,341` | `0` | `1,853,341` | `1.45%` |
| `finance` | `631,564` | `0` | `631,564` | `0.49%` |
| `tool_math` | `524,367` | `0` | `524,367` | `0.41%` |
| **Total (Collected Stream -> Packed)** | **`72,220,672`** (`68,485,120` packed) | **`56,033,280`** | **`128,253,952`** (`124,518,400` packed) | **`100.00%`** |

### `P_CAL` calibration domain breakdown (`1,048,576` packed tokens / `1,101,004` pre-trim stream tokens)

`P_CAL` (`512 × 2,048` windows, `868` train-85% clusters and `147` guard-15% clusters for coupled-`W2` validation) spans `rl_mixed` (`274,379` / `24.92%`), `chat` (`215,750` / `19.60%`), `tool_agentic` (`136,314` / `12.38%`), `swe` (`125,829` / `11.43%`), `long_context` (`122,881` / `11.16%`), `code` (`105,159` / `9.55%`), `math` (`63,504` / `5.77%`), `instruction_following` (`42,350` / `3.85%`), and `finance` (`14,838` / `1.35%`).

## Clustering & 13-gram zero-overlap decontamination

All splits are partitioned **after** prompt-cluster deduplication and screened against `891,111` sealed evaluation 13-grams (`max_13gram_overlap = 0.01`, `max_completion_repeat_ratio = 0.35`, deterministic seed `20261223`):

| Decontamination / Quality Metric | Exact Count / Value |
| --- | ---: |
| Source rollout rows clustered (union-find on normalized stem & first user turn) | `64,587` rows -> `64,001` unique clusters |
| Multi-row clusters (`max_cluster_size = 4`, `0` high-df turn keys dropped) | `546` clusters (`1,132` rows) |
| Ubiquitous boilerplate 13-grams excluded from overlap screening (`sample = 4,000`, `min_df = 20`) | `2,213` 13-grams |
| `P_QAD` rollout documents rejected for 13-gram overlap (total) | **`19,583`** docs |
| — overlapping sealed evaluation (`Equal-11` / `OOD-15` / `LongCtx-32K`) | `6,837` docs |
| — overlapping `P_VAL` | `6,240` docs |
| — overlapping `P_CAL` / `P_DRAFT` | `6,506` docs |
| `P_QAD` raw complement documents rejected for 13-gram overlap | **`1,393`** docs |
| `P_QAD` rollout documents rejected for completion repetition (`> 0.35`) | **`284`** docs |
| `P_CAL` rejections (`overlap` / `repetition`) | `232` / `5` docs |
| `P_VAL` rejections (`overlap`) | `99` docs |
| `P_DRAFT` rejections (`overlap` / `repetition`) | `507` / `7` docs |
| Verified `P_CAL` vs sealed eval 13-gram overlap (`Equal-11 2K`, `Equal-11 8K`, `OOD-15 2K`) | **`0.0`** (`overlap_gate_strict_passed = true`) |

## Zero-ShareAlike license audit

During split construction (`exclude_share_alike = true`, `share_alike_flagged = false`), every source record carrying a ShareAlike upstream license clause (such as CC-BY-SA) was filtered out before clustering and packing:

| License Audit Metric | Rows | Tokens |
| --- | ---: | ---: |
| ShareAlike records present in source rollout corpus | `2,338` | `10,703,429` |
| ShareAlike records excluded during dataset build | `2,338` | `10,703,429` |
| **ShareAlike records retained in published splits** | **`0`** | **`0`** |

Dataset packaging, manifests, decontamination indices, and curation tooling are released under the **Apache License 2.0** (`LICENSE`). Underlying tokenized text windows remain governed by their respective permissive / CC-BY / NVIDIA Open Data upstream dataset terms (zero ShareAlike retained).

## Quickstart loader (PyTorch & `safetensors`)

```python
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.utils.data import DataLoader, TensorDataset

REPO_ID = "brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset"

# Download a QAD training pack and verify its SHA-256 against the published manifest.
manifest_path = hf_hub_download(REPO_ID, "manifests/splits_manifest.json", repo_type="dataset")
pack_path = hf_hub_download(
    REPO_ID, "disjoint_splits_v2/packs/P_QAD_2048.safetensors", repo_type="dataset"
)

manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
expected_sha = manifest["splits"]["P_QAD"]["pack_files"]["P_QAD_2048.safetensors"]["sha256"]
actual_sha = hashlib.sha256(Path(pack_path).read_bytes()).hexdigest()
assert actual_sha == expected_sha, f"SHA-256 mismatch: {actual_sha} != {expected_sha}"

tensors = load_file(pack_path)
input_ids = tensors["input_ids"]  # shape: [22800, 2048], dtype: torch.int32
assert input_ids.shape == (22800, 2048) and input_ids.dtype == torch.int32

loader = DataLoader(TensorDataset(input_ids), batch_size=4, shuffle=True)
(batch_ids,) = next(iter(loader))
print(batch_ids.shape, batch_ids.dtype)

# Load a sealed Equal-11 8K evaluation pack (44 windows x 8,192 tokens, 1/11 equal domain weight).
eval_path = hf_hub_download(
    REPO_ID, "sealed_eval_v2/equal11/equal11_8k_all.safetensors", repo_type="dataset"
)
eval_ids = load_file(eval_path)["input_ids"]  # shape: [44, 8192], dtype: torch.int32
assert eval_ids.shape == (44, 8192) and eval_ids.dtype == torch.int32
```

## Credits

- **Compute donation:** **Lambda Inc.** ([`lambda.ai`](https://lambda.ai)) generously donated the **8x NVIDIA H100 80GB SXM5** GPU compute used for on-policy rollout collection, disjoint dataset construction, Hessian and KL-weighted sensitivity calibration, 40-layer TrellisMX v2 quantization, zero-floor and LIL-yardstick evaluation, and online QAD/OPD distillation.
- **Base model:** DeepSeek-V4.1-Flash-1214 by DeepSeek AI ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), revision `8108c1f477ea07125394e8be834696f6f9b13cfe`, MIT License). All on-policy `T=1.0` completions and exact `129,280`-vocabulary tokenization originate from this release.
- **Serving runtime:** Hyperflare (Flare) `v0.7.8`, [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) (Apache-2.0), developed by NVIDIA Hyperflare contributors together with Luke Alonso (`lukealonso`), Martin Vit (`voipmonitor`), Jason Cook, and community contributors.
- **Model recipes, SM120 kernels, CSF encoding, evaluation yardstick, and release layout:** Local Inference Lab and Luke Alonso (`lukealonso`) for `b12x` SM120 Blackwell kernels and FlashInfer ([`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer), [`lukealonso/b12x`](https://github.com/lukealonso/b12x), Apache-2.0), [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) (Apache-2.0), lossless Compressed Scale Format (CSF) MXFP4 block-scale encoding, `llm-inference-bench v0.9.2`, the LIL-yardstick evaluation suite, KQuant/QSRT inspiration for register-level trellis operand decoding, and the multi-branch Flare Hugging Face release layout ([`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE)); with Martin Vit (`voipmonitor`) for SM120 kernel and PCIe collective optimizations.
- **Community trellis quantization baselines:** Derek / D-Rock ([`eidonix-ai/bvt`](https://github.com/eidonix-ai/bvt), Apache-2.0) for BitVectorTrellis (`BVT3` and `BVT v3.2`) reference benchmarks on the shared LIL-yardstick evaluation packs.
- **Trellis, error-feedback, incoherence, and microscaling foundations:** QTIP (Albert Tseng, Qingyao Sun, David Hou, and Christopher De Sa, NeurIPS 2024), ExLlamaV3 / EXL3 (turboderp and contributors, [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3), MIT License), GPTQ (Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh, ICLR 2023), QuIP (Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, and Christopher De Sa, NeurIPS 2023), QuIP# (Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, and Christopher De Sa, ICML 2024), QuaRot (Saleh Ashkboos et al., NeurIPS 2024), SpinQuant (Zechun Liu et al., 2024), and the OCP Microscaling (MX) Formats Specification (Bita Darvish Rouhani et al., 2023).
- **Prompt and open-data sources (zero ShareAlike retained):** NVIDIA Nemotron open post-training, cascade, safety, and SWE prompt collections ([`nvidia/Nemotron-Post-Training-Dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2), [`nvidia/Nemotron-Cascade-2-SFT-Data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data), [`nvidia/Nemotron-Cascade-2-RL-data`](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-RL-data), [`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces)) under their upstream NVIDIA Open Data / CC-BY license terms, complemented by public Parquet corpora (`HuggingFaceFW/fineweb-edu`, `HuggingFaceFW/fineweb-2`, `HuggingFaceFW/finepdfs`, `common-pile/*`, `wikimedia/wikipedia`, `codeparrot/codeparrot-clean`, `FiscalNote/billsum`, `coastalcph/lex_glue`, `PKU-Alignment/PKU-SafeRLHF`, `ccdv/*`, `HuggingFaceTB/*`, `HuggingFaceH4/*`, `EleutherAI/hendrycks_math`, `princeton-nlp/SWE-bench_*`, `allenai/*`). Every ShareAlike-licensed source row (`2,338` rows / `10,703,429` tokens) was excluded during dataset construction (`0` ShareAlike rows and `0` ShareAlike tokens retained).
- **Dataset curation, zero-overlap decontamination, sealed evaluation suites, and TrellisMX v2 (`procedural NPK 2.0`):** **Brandon M. Music** (Local Inference Lab). Original contributions include the union-find cluster deduplication pipeline, 13-gram zero-overlap decontamination and boilerplate filtering (`2,213` boilerplate 13-grams excluded), zero-ShareAlike license audit, 55/45 on-policy/raw `124,518,400`-token QAD pack expansion, sealed Equal-11 2K/8K, OOD-15 2K, and 32K needle evaluation suites, and TrellisMX v2 (`procedural-npk2`, `utcvq2-direct-u4096`, `trle-v1`).
