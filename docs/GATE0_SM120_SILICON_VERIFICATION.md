# TrellisMX v2 (`procedural-npk2`) Gate-0 SM120 Silicon Verification Report

- **Verification Status:** `qualified` — **`PASS` (`14 / 14` Gate-0 checks PASS, `0` FAIL, `0` PENDING)**; repository pytest suite **`113 / 113` PASS**
- **Contract Schema:** `trellismx.v2.procedural-npk2.v3` (`procedural-npk2`, locked primary `utcvq2-direct-u4096`, `M_CONST=0x61C86A4D`, `C_CONST=0x85EBCA6B`, `layout=trle-v1`)
- **Lock Manifest:** [`spec/npk2_lock.json`](../spec/npk2_lock.json) (`SHA-256: e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25`)
- **Verified Silicon:** `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`sm_120a`, `188` SMs, `97,887 MiB` GDDR7, single isolated GPU)
- **Toolchain:** CUDA `13.2` (`V13.2.51`, `-O3 -gencode arch=compute_120a,code=sm_120a`), Python `3.12.3`, PyTorch `2.11.0+cu130` (CUDA `13.0`)
- **Harness Peak VRAM:** `796.0 MiB` (`116.0 MiB` PyTorch reserved peak; ceiling `< 4,096 MiB`); power limit `300.00 W` unchanged; total elapsed `77.36 s`

---

## 1. Gate-0 Pass/Fail Matrix (`14 / 14 PASS`)

| Check ID | Scope | Verification Gate | Status | Measured Result | Required Threshold |
|---|---|---|---|---|---|
| `CHK-0` | `repo_module` | Official codec lock manifest (`spec/npk2_lock.json`) & cross-module alignment | **`PASS`** | `lock_sha256_ok=True`, `cross_module_drifts=0` | SHA-256 valid, `0` cross-module lock drifts vs. `spec/npk2_lock.json` |
| `CHK-1A` | `silicon_baseline` | Exhaustive `2^20` CPU-vs-GPU bit-exactness (`L=16..20`, `direct` & `monokor`) + SM120 PTX checks | **`PASS`** | `0 / 1,048,576` mismatches; `golden=True`; `mxf8=16/16` | `0` mismatches across `L=16..20`; `4/4` golden vectors; `mxf8=16/16` |
| `CHK-2A` | `silicon_baseline` | Canonical ring <-> SM120 `K64` & `K128` lane-ring bit-exact roundtrip (`r20..r40`) | **`PASS`** | `0` total errors across `5` rates x `64` tiles | `0` bit/word/E4M3 errors across `r20..r40` |
| `CHK-3A` | `silicon_baseline` | `half2` (`HMNMX2`) CurveTQ circular & windowed Viterbi precision/closure/det/idem | **`PASS`** | `max_circ_rel=+3.683e-05`, `max_win_rel=+4.396e-05`, `HMNMX2=True` | `rel_MSE < 1e-4`, `100%` closure/det/idem, `HMNMX2` in SASS |
| `CHK-4A` | `silicon_baseline` | `compute-sanitizer --tool memcheck` (silicon baseline probes) | **`PASS`** | `0` errors | `ERROR SUMMARY: 0 errors` |
| `CHK-1B` | `repo_module` | Repository codec oracle `2^20` parity (`npk2_spec` + `npk2_ref_oracle` + `npk2_ptx_intrinsics`) | **`PASS`** | `0 / 1,048,576` mismatches (`direct` & `monokor`) | `0 / 1,048,576` mismatches across `L=16..20` (`direct` & `monokor`) |
| `CHK-2B` | `repo_module` | Repository canonical ring <-> SM120 `K64` & `K128` lane-ring roundtrip (`r20..r40`) | **`PASS`** | `0` errors across `r20..r40` (`K64` & `K128`) | `0` bit/E4M3 mismatches across `r20..r40`; `K128` guards `K % 128 == 0` |
| `CHK-3B` | `repo_module` | Repository `encoder/viterbi_npk2.py` + `npk2_viterbi_half2.cu` SM120 parity & `HMNMX2` audit | **`PASS`** | `max_rel_mse=+4.022e-06`, `max_GPR=64`, `spills=0 B`, `HMNMX2=True`, `ptxas_hoist=0` | `<= 128` GPRs, `0` spills, `HMNMX2`, `rel_MSE < 1e-4`, `100%` closure/det/idem |
| `CHK-4B` | `repo_module` | SM120 decode & sidecar SASS (`<=128` GPR, `0` spills, `0` hot-loop `MOV R, UR`), memcheck & GEMM parity | **`PASS`** | `max_GPR=128`, `spills=0 B`, `hotloop_MOV_R_UR=0`, `GEMM err=0.00e+00` | `<= 128` GPRs, `0 B` spills, `0` hot-loop `MOV R, UR`, `0` memcheck errors, GEMM `< 1e-4` |
| `CHK-4C` | `repo_module` | SM120 prefill warpgroup `setmaxnreg` SASS, empty-queue safety, memcheck & GEMM parity | **`PASS`** | `GPR=168` (WG `40/232`), `spills=0 B`, `MOV_R_UR=0`, `empty_queue=PASS`, `GEMM err=0.00e+00` | `0 B` spills, `0 STL/LDL`, `0 MOV R, UR`, `USETMAXREG` active, `0` memcheck errors |
| `CHK-5B` | `repo_module` | `S3R-EC` + QuEST STE CUDA compile, zero-mean & saturation `< 0.1%` | **`PASS`** | `mean_err=-3.37e-04` LSB, `sat=0.0000%`, `QuEST_STE=True`, `max_GPR=72`, `spills=0 B` | `<= 128` GPRs, `0` spills, zero-mean (`< 2e-3` LSB), saturation `< 0.1%`, QuEST STE exact |
| `CHK-6B` | `repo_module` | CE DMA + Stream MemOps + `184+4` SM Green Context live SM120 verification | **`PASS`** | `SMs=184+4` (`188`-SM GB202), `memops=True`, `BF16_exact=True` | `184+4` SM partition on `188`-SM GB202, Stream MemOps active, BF16 self-test bit-exact |
| `CHK-7` | `repo_module` | PDL static barrier scanner (PTX + CUDA + CuTe-DSL) & license/attribution hygiene | **`PASS`** | `0` violations across `8` PTX + `34` sources + `53` hygiene files | `0` PDL barrier hazards, `0` copyleft/attribution violations |
| `CHK-8` | `silicon_baseline` | Live SM120 VRAM (`< 4 GiB`) & zero-interference isolation check | **`PASS`** | `self_peak=796.0 MiB`, `torch_peak=116.0 MiB`, power limit unchanged | Harness peak `< 4,096 MiB`, co-resident services intact, power limit unchanged |

---

## 2. Detailed Silicon Evidence

### `CHK-0` — Codec Lock Manifest & Cross-Module Alignment (`PASS`)

- `spec/npk2_lock.json` computed SHA-256 matches declared `e98d8de3a31d5f7a3f8fbc59a99adc633bf8382227bb7ff79c462e0300073f25`.
- Zero lock drift across all seven consuming modules: `encoder/npk2_spec.py`, `kernels_sm120/npk2_ptx_intrinsics.py`, `encoder/viterbi_npk2.py`, `flare_integration/fi_npk2_adapter.py`, `flare_integration/hi_v3_schema.py`, `flare_integration/hr_ds41_npk2_recipe.py`, and `qad/discrete_windowed_qad.py`.

### `CHK-1A` & `CHK-1B` — Exhaustive `2^20` State Parity, Throughput & `mxf8f6f4` Selectors (`PASS`)

- Exhaustive CPU-vs-GPU state sweeps across `L=16` (`65,536`), `L=17` (`131,072`), `L=18` (`262,144`), `L=19` (`524,288`), and `L=20` (`1,048,576`) report **`0` mismatches** for both `direct` and `monokor`, across both standalone CUDA probes and `npk2_spec` / `npk2_ref_oracle` / `npk2_ptx_intrinsics`.
- All `4 / 4` golden vectors match bit-for-bit; `PAL_HB16` register pack matches; `0` NaN E4M3 codewords reachable.
- Cold GDDR7 `2.50 bpw` (`256 MiB` working set): **`direct = 5.197 Tw/s`** (`1,624.2 GB/s`, `3.405 µs/expert`) vs. `monokor = 4.869 Tw/s` (`1,521.6 GB/s`, `3.634 µs/expert`, `+6.73%` / `+0.229 µs/expert` slower).
- SM120 `mxf8f6f4` `(bid_a, tid_b)` 4-way packed scale selectors: **`16 / 16` exact**.

### `CHK-2A` & `CHK-2B` — Canonical Ring <-> SM120 `K64` / `K128` Lane-Ring Roundtrip (`PASS`)

- `0` word, byte, or E4M3 errors across all five rates (`r20`, `r25`, `r30`, `r35`, `r40`) and both `K64xN128` and `K128xN64` warp-stripe layouts.
- Alignment guards verified: `K64` accepts `TP in {1, 2, 4}`; `K128` accepts `TP in {1, 2}` and rejects `TP = 4` (`K = 576`) fail-closed in `fi_npk2_adapter.validate_lane_ring_stride`.

### `CHK-3A` & `CHK-3B` — `half2` (`HMNMX2`) CurveTQ Circular & Windowed Viterbi (`PASS`)

- Repository `encoder/csrc/npk2_viterbi_half2.cu` compiles `26` kernels at `max_GPR = 64` (`<= 128`), `0 B` spills, `HMNMX2` verified in `10 / 10` `half2` kernels, and `0` `ptxas` `s_wmin` hoist regressions.
- Across all five rates (`r20..r40`) on `direct` and `monokor` (`curvetq` and `uniform`): maximum relative MSE excess vs. FP32 is **`+4.022e-06`** (`< 1e-4`), with `100%` ring closure (`64/64`), `100%` determinism (`0` diffs), `100%` idempotence (`0.0e+00`), and `0.0e+00` windowed seam error.

### `CHK-4A`, `CHK-4B`, & `CHK-4C` — SM120 Decode, Sidecar, Prefill & `compute-sanitizer` (`PASS`)

- **SM120 decode (`5` kernels, `mode=direct`):** `max_GPR = 128`, `0 B` spills, `0` hot-loop `MOV R, UR`, `QMMA` and `LDG.E.NA` confirmed in SASS. Live SM120 QMMA GEMM vs. CPU reference: `K128xN64 max_abs_err = 0.000e+00`, `K64xN128 max_abs_err = 0.000e+00`. `compute-sanitizer --tool memcheck`: `0` errors.
- **Epilogue & Rank-64 sidecar (`4` kernels):** `max_GPR = 34` (`<= 64`), `0 B` spills.
- **SM120 warpgroup-specialized prefill (`2` kernels, `setmaxnreg 40 / 232`, `64,512 / 65,536` CTA regs):** `ptxas GPR = 168` (`<= 232`), `0 B` spills, `0 STL/LDL`, `0 MOV R, UR`, `USETMAXREG` active, `no_C7508 = True`, `QMMA = True`. Empty-queue (`total_tasks = 0`) deadlock test: `PASS`; `M=64 x N=128 x K=128` GEMM `max_abs_err = 0.000e+00`; `compute-sanitizer --tool memcheck`: `0` errors.

### `CHK-5B` — `S3R-EC` + QuEST Trust-Masked STE (`PASS`)

- `26` compiled kernels at `max_GPR = 72` (`<= 128`), `0 B` spills.
- 8-step `S3R-EC` (`2,097,152` updates): `mean_round_err = -3.374e-04 LSB`, `mean_drift_bias = 7.523e-04 LSB`, `sat_rate = 0.0000%` (`< 0.1%`), Philox sharding determinism `True`.
- QuEST trust-masked STE: `pass_inside = True`, `zero_outside = True`, `masked_cnt = 8192 / 8192`.

### `CHK-6B` — CE DMA + Stream MemOps + `184+4` SM Green Context (`PASS`)

- Driver capability probe on `sm_120` (`188` SMs): `memops = True`, `green_ctx = True`, exact `184 + 4` SM partition via `CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING`.
- Single-GPU CE DMA + Stream MemOp + 4-SM Green Context BF16 AllReduce self-test (`16 x 5120`, `4` slabs, `8` hops): **`bit_exact = True`**.

### `CHK-7` & `CHK-8` — PDL Static Barrier Scanner, Hygiene, & VRAM Isolation (`PASS`)

- `0` PDL barrier hazards across `8` compiled SM120 PTX targets and `34` repository source files; `0` license/attribution hygiene violations across `53` audited files.
- Harness peak VRAM `796.0 MiB` (`116.0 MiB` PyTorch reserved) under `< 4,096 MiB` limit with zero interference to co-resident workloads and `300.00 W` power limit unchanged.

---

## 3. Summary SM120 SASS & Register Audit Ledger

All decode, Viterbi, sidecar, and QAD kernels stay within `<= 128` GPRs with `0 B` spills; warpgroup-specialized prefill stays within `40 / 232` `setmaxnreg` (`<= 65,536` CTA regs/SM) with `0 B` spills and `0 STL/LDL`. Every decode and prefill hot QMMA loop emits `0` `MOV R, UR`.

| Source Module | Category | Kernel Count | Max GPRs | Stack / Spill (B) | Hot-Loop `MOV R, UR` | Verified Instructions |
|---|---|---:|---:|---:|---:|---|
| `kernels_sm120/npk2_sm120_decode.py` | `decode` | `5` | `128` | `0 / 0` | `0` | `QMMA`, `LDG.E.NA` |
| `kernels_sm120/npk2_epilogue_sidecar.py` | `sidecar` | `4` | `34` | `0 / 0` | `0` | FP16 `s0`, Rank-64 BF16, `H512` |
| `kernels_sm120/npk2_sm120_prefill.py` | `prefill` | `2` | `168` (WG `40/232`) | `0 / 0` | `0` | `USETMAXREG`, `QMMA`, `LDG.E.NA` |
| `encoder/csrc/npk2_viterbi_half2.cu` | `viterbi` | `26` | `64` | `0 / 0` | N/A | `HMNMX2` (`10/10` half2) |
| `qad/csrc/s3r_ec_quest_ste.cu` | `qad` | `26` | `72` | `0 / 0` | N/A | `HMNMX2`, Philox `S3R-EC` |
| `kernels_sm120/npk2_ptx_intrinsics.py` | `decode` | `2` | `22` | `0 / 0` | `0` | `PRMT`, `LEA.HI`, `LOP3` |

---

## 4. Re-Invocation

Execute the fail-closed SM120 verification suite on a single isolated Blackwell SM120 GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python3 tests/verify_gpu3_e2e_parity.py
pytest -q tests/
```
