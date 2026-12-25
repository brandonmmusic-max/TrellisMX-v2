# Large-MoE QAD & OPD: Engineering Dos and Don'ts

**Scope:** Field-tested operational rules, failure modes, and verified fixes from running end-to-end sub-3-bit Quantization-Aware Distillation (QAD) and On-Policy Distillation (OPD) on `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`40` layers, `384` routed experts, `46,080` expert matrices, `543.6B` routed parameters, `2.444994 bpw` `procedural-npk2`) across `8x NVIDIA H100 80GB SXM5` (`EP=8`, compute donated by **Lambda Inc.**).

Every rule below maps directly to a measured failure mode observed during live multi-GPU distillation and the concrete invariant implemented in [`qad/`](../qad/) and [`scripts/run_h100_full_pipeline.sh`](../scripts/run_h100_full_pipeline.sh).

---

## 1. Trainable Parameterization & Continuous QAD Stability (Wave-1)

### DO: Restrict Wave-1 continuous updates to strictly orthogonal parameter families
- Update only **full-rank `[1, 32]` MXFP8-STE dense MLA & shared-expert carriers** (`lr = 5e-6`) and **per-expert FP16 `s0` row scales** (`lr = 1.5e-4`), keeping routed `procedural-npk2` trellis bit-rings frozen.
- Run RMSNorm layers in **FP32 forward** and freeze norm weights (`attn_norm`, `ffn_norm`, `kv_source_norms`, `final_norm`), mHC parameters, attention sinks, dense `s0_dense` scales, and zero-initialized residual sidecars during Wave-1.
- Gate off `IndexerAux` whenever DSA indexer weights are frozen (`indexer_aux_mode = gated`) so auxiliary indexer gradients do not push upstream MLA projections against the primary logit KL objective.
- Apply exact `1/ws` `EP=8` gradient scaling, distributed FP32 global gradient norm clipping (`max_grad_norm = 1.0`), automated spike skipping (`skip_grad_spike_norm = 15.0`), and an `HMSE` gradient-share canary (`<= 70%`; measured `1.12%` at Step 20).
- **Verified result:** `120 / 120` stable steps (`69.41–69.62 GiB` peak VRAM/GPU, `1` spike skip across `120` steps), dropping 64-window held-out `P_VAL` KLD from `0.065062` to `0.057105` (`-12.23%`, `z = +5.339` at Step 20, `z = +2.938` Steps 20–120).

### DON'T: Unfreeze collinear scales, BF16-STE norms, or zero-initialized sidecars simultaneously
- **Collinear `s0_dense` + full-rank dense carriers:** Updating `W_master` and `s0_dense` jointly in `y = (x @ W_q^T) * s0_dense` creates a poorly conditioned gauge direction that amplifies AdamW step overshoot.
- **BF16-STE RMSNorm rounding lottery:** Small updates to RMSNorm gains shift activations discontinuously across downstream `[1, 32]` MXFP8 block-exponent boundaries, injecting non-monotonic loss jitter.
- **Zero-initialized Rank-64 BF16 sidecar cold-start:** Unfreezing `U_l, V_l` alongside carriers triggers sharp transient loss spikes on Steps 1–5.

---

## 2. Bit-Exact Determinism & Checkpoint Parity (MoE Scatter Races)

### DO: Use collision-free K-slot MoE scatter-add and fail-closed resume checks
- Replace flat MoE output scatter (`out.index_add_(0, sorted_tok, y)`) with slot-partitioned sequential scatter (`_DeterministicSlotTokenSumFn` in [`qad/student_ds41_v2.py`](../qad/student_ds41_v2.py)): sort dispatches stably by Top-k routing slot `k in {0..top_k-1}` and issue `top_k` sequential slices where every token index appears at most once per slice, paired with a single `index_select` gather in backward.
- Run a fail-closed **save -> perturb -> reload -> forward parity gate (`< 1e-6` max logit diff)** and a **frozen-code SHA-256 invariance check** at the first canary checkpoint (Step 20), never solely at run end.
- **Verified result:** Reduced reload forward discrepancy from `7.378e-01` to **`0.00000e+00`** across all 40 layers with lower peak VRAM than buffered scatter workarounds.

### DON'T: Trust flat CUDA `index_add_` across Top-k routed experts
- When multiple Top-6 experts target the same token row concurrently in a single `index_add_` call, non-associative FP32 `atomicAdd` scheduling introduces `~1e-6` rounding noise that flips near-tie Top-6 routing boundaries downstream. Across 40 layers this amplifies into `~0.7` max logit differences on identical inputs and identical parameter hashes (`20 / 20` non-deterministic runs reproduced on SM120 before the fix).

---

## 3. VRAM, Host RAM & Allocator Discipline (`543.6B` on `8x 80 GiB` GPUs)

### DO: Keep experts packed, tile logit losses, bound long-sequence autograd, and avoid pinned-RAM pool bloat
- **On-the-fly decode & re-decode in backward (`_NPK2ExpertLinearGradHookFn`):** Keep routed experts packed in VRAM (`~19.3 GiB/GPU` at `EP=8`), decode only active Top-6 experts in forward, free `w_e` immediately without saving decoded weights to autograd, and re-decode `w_e` on-the-fly in backward for `grad_x` and `grad_s0`.
- **Tiled full-vocab logit loss (`_TiledKLAndSNTVFunction`):** Tile `512 x 4096` blocks (`< 128 MiB` peak even at `16K` context and `129,280` vocab) to compute exact KL, SmoothNucleusTV, and analytical `dL/dh` without ever materializing `[S, V]` logits.
- **Exact-byte pageable host buffers on 40-layer runs:** For `n_layers >= 8`, disable `pin_memory=True` on checkpoint activation offloads (`_ckpt_pin_memory = False`) and large CPU master stores (`pin_backing = False`), sort packed microbatches **longest-first (`16K -> 8K -> 4K -> 2K`)**, stage active-layer gradients on GPU to flush once per `(layer, proj, tp_chunk)` slab (`~240` bulk transfers instead of `~46,080` per-expert syncs), and call glibc `malloc_trim(0)` after clearing large CPU gradient dictionaries.
- **Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** to prevent allocator fragmentation across mixed `2K / 4K / 8K / 16K` microbatches.

### DON'T: Allocate full `16K` differentiable indexer graphs or power-of-2 pinned host pools
- **Differentiable `16K` indexer OOM:** Enabling `capture_indexer_scores=True` on `16K` anchors inside gradient checkpointing allocates `~32 GiB` of `[1, 16384, 32, 16384]` recompute scratch and crashes `80 GiB` GPUs (`76.15 GiB` wall). Bound differentiable indexer aux strictly to `S <= 4096` (using the `no_grad` top-K path on `8K`/`16K` anchors). *(Trade-off: capping differentiable indexer aux at `S <= 4096` avoids OOM but limits `32K` DSA recall recovery, measured at `0.8257` on `LongCtx-32K`; full `32K` indexer distillation requires chunked indexer backward or higher-VRAM GPUs.)*
- **`CachingHostAllocator` power-of-2 pinned-RAM explosion:** Pinning hundreds of variable-length host tensors (`2K -> 16K` checkpoint boundary buffers plus `968` master shards/rank) triggers PyTorch `CachingHostAllocator` power-of-2 rounding and pool resizing (`~1.1 TiB` locked Shmem + `~408 GiB` boundary pool growth), causing host OOM even on `1.8 TiB` RAM nodes.
- **Unsafe `non_blocking=True` and inner-loop `empty_cache()`:** Never pass `non_blocking=True` on transient transfers without explicit stream synchronization, and never scatter redundant `torch.cuda.empty_cache()` calls inside training loops.

---

## 4. Full-Weight `543.6B` Discrete QAD (The `int8` Dead-Zone Trap)

### DO: Gate discrete QAD with an early flip-rate / reversal diagnostic and an automatic A/B adoption gate
- Log per-step tile flip rate, saturation fraction, effective `LSB/step` (`dw_snr_vs_sqrt_steps_lsb`), and **4-step flip reversal rate** from Step 1 onward.
- Enforce a fail-closed A/B adoption gate (`KEEP_CONTINUOUS_ONLY` vs. `ENABLE_DISCRETE_FLIPS`) so a stalled or oscillating discrete stage terminates early and preserves the clean continuous checkpoint instead of burning GPU-hours.
- When running discrete-only gradient passes, freeze all non-`s0` dense parameters (`_freeze_non_s0_params_for_discrete_qad`) to avoid wasting backward compute on unused dense `dL/dW`, and lift sparse-MoE LARS trust-ratio caps (`--max-trust-ratio 1e6`) so rarely routed experts are not clipped to zero.
- For future genuine discrete code-flip optimization across `543.6B` MoE weights, use **`BF16+SR` `delta_W` accumulators + `INT8+SR` matrix-RMS momentum (`beta = 0.90`, token-count damping) + per-expert diagonal Hessian (`h_diag`) Viterbi weighting + Polyak EMA (`0.995`)** rather than un-momentumed `int8` accumulators.

### DON'T: Expect `int8` `dW` at `4 * sigma_R / 127` without momentum to move `543.6B` discrete codes
- **Measured diagnostic evidence (`results/step5_discrete_diagnostic_metrics.json`, `results/step5_discrete_qad_64_ab_gate.json`):** Even with 16-way antithetic Philox `S3R-EC` stochastic rounding, QuEST trust-masked STE, and `half2` windowed re-Viterbi (`tau = 0.05` hysteresis), `int8 dW` scaled at `4 * sigma_R / 127` (`lr = 5e-3`) moved only `0.88–0.99 LSB/step`, yielding `0.0004%..0.0017%` per-step flip rates (`3,561` total tiles across 6 steps) and **`100%` 4-step flip reversal** on Steps `4..6`. This independently confirms the same `int8` STE dead-zone / boundary oscillation limit observed in community `543.6B` `PAIR8K 2.500` runs (`0.0000%` crossings on `85.6%` of MoE weights once row `amax` saturated).
- **Key takeaway:** Pure continuous Wave-1 (`120` steps) + Wave-2 Student-OPD (`24` steps) with **zero discrete bit flips** (`~5.5M` tokens total) already achieved `-17.60%` (`Equal-11 2K`), `-17.16%` (`Equal-11 8K`), `-15.29%` (`OOD-15 2K`), and `-15.14%` (`LIL 8K` Top-128) KLD reductions. Never burn compute on a dead-zone discrete pass when continuous + OPD already dominates.

---

## 5. Wave-2 Student-OPD, Router Stability & Canary Design

### DO: Freeze pretrained load-balancing biases, aggregate EP balance per rank, and guard anchor spikes
- **Freeze DeepSeek `e_score_correction_bias` (`--aux-bias-gamma 0.0`):** Keep pretrained load-balancing biases frozen during small-batch QAD/OPD. On the live Wave-2 run, setting `--aux-bias-gamma 0.0` immediately cut OPD KL (`Step 8: 0.0582 -> 0.0451`, `Step 16: 0.0444 -> 0.03386`) with `15–16 / 16` live `T=1.0` student rollouts accepted on every OPD step.
- **Aggregate `EP=8` load balance across EP ranks, not individual experts:** Sum token counts per EP rank (`c.view(ep_world_size, -1).sum(dim=1)`), measure over `>= 4` `P_VAL` probe windows, and anchor canaries to measured pre-Wave-2 baselines (`ep8_limit = max(2.0, baseline_ep8 * 1.15)`, `recall_floor = min(0.95, baseline_32k_recall - 0.02)`).
- **Guard optimizer steps on BOTH `grad_norm` and `hmse`:** Gate `optimizer.step()` on `isfinite(grad_norm) and grad_norm <= 250.0 and hmse <= 50.0`. During the live 24-step Wave-2 run, three outlier anchor windows spiked to `hmse = 733.8` / `24,128` (`gn = 12,047` / `177,549`); skipping those three updates preserved clean convergence (`all_passed = True`, `ep8_max_over_mean = 1.899x`, `effective_bpw = 2.670`, `r20_mass = 44.90%`).

### DON'T: Mutate `e_score_correction_bias` on single-document batches or calibrate EP8 on 2 docs
- **Single-document bang-bang bias corruption:** Running `update_aux_loss_free_bias_` at `gamma = 1e-3` on single-document microbatches applies `+/-0.001` steps based on a heavily skewed subset of 384 experts, driving `14.09 pp` router Jaccard drift and `hmse` explosions within 20 steps.
- **Per-expert vs. per-rank EP8 false alarms:** Computing max/mean across 384 individual experts on a 2-document probe falsely trips a `2.0x` EP8 alarm (`2.044x`) even when true 8-rank EP load balance is healthy (`< 1.90x`).

---

## 6. Corpus Hygiene, On-Policy Balance & Draft Alignment

### DO: Mix on-policy `T=1.0` rollouts with raw Equal-11 text, decontaminate at cluster level, and attach real MTP layers
- **Balanced `55 / 45` hybrid `P_QAD`:** Combine `55%` on-policy `T=1.0` teacher rollouts (fixing exposure bias on CoT, coding, and tool-use trajectories) with `45%` clean raw Equal-11 complement (`75%` `2K–4K` + `25%` `8K–16K`), enforcing strict token-share caps (`swe <= 12%`, `tool_agentic <= 13%`), Union-Find prompt-cluster deduplication prior to splitting, `<= 1%` 13-gram decontamination against all `891,111` sealed evaluation 13-grams (`0.0%` vs. `P_CAL`), and `0` ShareAlike rows retained (`2,338` excluded).
- **Monitor on-policy vs. raw divergence:** Track separate canary KLD on on-policy vs. raw `P_VAL` subsets (`0.06%` divergence at Step 20, `1.43%` at Step 120) so neither distribution silently drifts.
- **Align speculative drafters at production `T = 1.0` with the full native MTP transformer block attached:** Train strictly on disjoint `P_DRAFT` (`4.19M` tokens) after final target weights lock.

### DON'T: Train QAD on single-source data or score LoRA-only draft stubs as full drafters
- **Pure raw text** misses on-policy `T=1.0` exposure bias; **pure SWE/agentic rollouts** starve multilingual, legal, science, and OOD domains and distort tail experts.
- **Standalone LoRA-only `MTP-D` stubs without the native DeepSeek-V4.1 MTP transformer block** cannot sustain multi-step lookahead (`E[tau] = 1.345` analytical / `1.338` MC on `P_DRAFT` despite `< 15 MiB` `6.699 MiB` footprint). Always attach the native MTP transformer layer before claiming production `E[tau]` acceptance, and never evaluate speculative acceptance at `T = 0`.

---

## 7. Honest Two-Yardstick Evaluation & Checkpoint Wiring

### DO: Verify zero-floor invariants, log QAD override counts, and report full-vocab + Top-128 side by side
- Enforce `KLD(teacher, teacher) == 0.000000`, single-window forwards (`one_window_per_forward = true`), bit-exact `r0_repeat_abs_diff = 0.0`, shift-1 position canaries, and strict equal-domain weighting (`1/11`, `1/15`, zero dropped domains).
- Emit `qad_override_layers` (`40`) and `final_norm_overridden` (`true`) directly in every post-QAD evaluation JSON so evaluators fail closed if base Step-0 shards are loaded instead of QAD overlays.
- Report **all four LIL-yardstick lanes** (`same-engine full-vocab`, `same-engine Top-128`, `vs Packed B200`, `vs Native FLARE TP4`) alongside teacher-vs-reference engine floors (`0.067–0.072` nats on `2K`/`8K`), and keep Step-0 PTQ strictly separate from Post-QAD and `OOD-15` strictly separate from `OOD-16`.

### DON'T: Assume Top-128 and full-vocabulary KLD always move identically
- On `2k_prefill_s16`, Post-QAD cut Same-Engine Top-128 KLD by `-9.01%` (`0.13333 -> 0.12132`), improved Top-1 (`87.89% -> 88.39%`), and improved TV95 (`0.0899 -> 0.0853`), while Same-Engine Full-Vocab (`129,280`) KLD ticked up `+3.18%` (`0.14671 -> 0.15138`) from low-probability tail mass shifting. Reporting both surfaces tail behavior transparently instead of masking it.
