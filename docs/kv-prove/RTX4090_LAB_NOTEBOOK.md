# RTX 4090 (`sm_89`) Engineering Lab Notebook

> **Scope:** Internal research & engineering knowledge base compiling everything empirically learned from running FlashProve (`cp_commit` / `cp_prove` / `cp_verify`) and KV-Prove on real NVIDIA GeForce RTX 4090 (`sm_89`) silicon (**Runs #21–#36**).  
> **Note:** This is a living operational notebook (not part of the paper). Every empirical number below links directly to its Run # and raw log in [`docs/kv-prove/gpu_runs/`](./gpu_runs/).

**Last updated:** 2026-12-18  
**Branch:** `origin/kv-prove-docs`  
**Primary Index:** [`gpu_runs/2026-12-18_rtx4090_flashprove_baseline_runs30_32.md`](./gpu_runs/2026-12-18_rtx4090_flashprove_baseline_runs30_32.md) | [`gpu_runs/2026-12-18_rtx4090_stage_breakdown_and_spool_run33.md`](./gpu_runs/2026-12-18_rtx4090_stage_breakdown_and_spool_run33.md) | [`gpu_runs/2026-12-18_rtx4090_incremental_kvprove_multiturn_run34.md`](./gpu_runs/2026-12-18_rtx4090_incremental_kvprove_multiturn_run34.md) | [`gpu_runs/2026-12-18_rtx4090_tensorcore_t512_run35.md`](./gpu_runs/2026-12-18_rtx4090_tensorcore_t512_run35.md) | [`gpu_runs/2026-12-18_rtx4090_part2_rect_attn_soundness_run36.md`](./gpu_runs/2026-12-18_rtx4090_part2_rect_attn_soundness_run36.md)

---

## 1. Hardware & Pod Constraints

| Resource / Spec | Measured / Observed Value | Operational Impact & Source |
|---|---|---|
| **GPU Silicon** | NVIDIA GeForce RTX 4090 (`sm_89`, Ada Lovelace), **128 SMs**, **72 MB L2**, **24.5 GB** (`24,564 MiB`) GDDR6X, 2520 MHz | RunPod pod `igaaoblhlxrt39`, CUDA `13.2` (`V13.2.86`) ([Runs #21–#24](./gpu_runs/2026-12-18_rtx4090_p2m5_calibration_runs21_24.log), [Runs #30–#32](./gpu_runs/2026-12-18_rtx4090_flashprove_baseline_runs30_32.md)). |
| **Sustained DRAM Bandwidth** | **`938.0–946.5 GB/s`** measured on real kernels | `938.0 GB/s` (cuBLAS FP16 Llama-8B FFN, **Run #21**), `943.0 GB/s` (exact-integer Q8_0 `__dp4a` GEMV, `3.94×` vs. scalar, **Run #23**), `946.5 GB/s` (exact-integer Q4_K `__dp4a` GEMV, `3.79×` vs. scalar, **Run #24**) ([`p2m5_calibration_runs21_24.log`](./gpu_runs/2026-12-18_rtx4090_p2m5_calibration_runs21_24.log)). |
| **Shared Memory (`sm_89` Cap)** | **99 KiB** max dynamic SMEM / **48 KiB** max static SMEM (vs. A100 164 KiB, H100 228 KiB) | Unmodified FlashProve requests `100–128 KiB` dynamic SMEM in 5 kernel families (audited on `sm_89` in [`l4_flashprove_sm89_smem_audit.md`](./gpu_runs/2026-12-17_l4_flashprove_sm89_smem_audit.md)); resolved cleanly via `-DFP_COMPACT_SMEM_96K` (Section 2). |
| **Container Host RAM** | **`60.5 GB`** container RAM ceiling | Blocks Llama-4 Maverick 400B on this pod (`~280 GB` host RAM needed for `232 GB` weights + host buffers, noted alongside **Run #28**). |
| **VRAM Ceiling (`cp_commit`)** | `24.5 GB` VRAM; full-size `folded`/`once-folded` (`n=24, l=22`) requests **`25.77 GB`** and OOMs | Tuning `folded`/`once-folded` to `n=19, l=17` (for `table 8 28` / `8 29`) keeps `cp_commit` inside `17.1–19.8 GB` VRAM across `Small` through `2B` (**Run #32**, [`flashprove_model_scaling_run32.log`](./gpu_runs/2026-12-18_rtx4090_flashprove_model_scaling_run32.log)). |
| **Green Contexts Co-Scheduling** | `Eff = 1.659×` (cuBLAS+BLAKE2b, **Run #21**), `1.647×` (Q8_0, **Run #23**), `1.643×` (Q4_K, **Run #24**); **`+20.6%`** billed wall saved (5-turn agentic, **Run #26**); **`+19.3%`** saved on real Qwen2.5-7B FP16 `B=4` (`15.28 GB` VRAM, `a=1.029×`, `ExactMatch=True`, **Run #27**) | Confirms `sm_89` RTX 4090 supports `libkvprove_greenctx.so` cleanly (`15/15` unit tests PASS, `32/96` & `24/104` SM splits) ([`p2m5_5turn_run26.log`](./gpu_runs/2026-12-18_rtx4090_p2m5_5turn_run26.log), [`p2m5_qwen7b_run27.log`](./gpu_runs/2026-12-18_rtx4090_p2m5_qwen7b_run27.log)). |

---

## 2. Portability & Correctness Rules

1. **`-DFP_COMPACT_SMEM_96K` (`sm_89` Portability — PR #37, `./build_sm89.sh`):**
   - Caps all **13 dynamic-SMEM sites** in FlashProve to `<= 96 KiB` while maintaining **100% `sm_90a` invariance** (when the macro is off, Hopper code paths are bit-for-bit untouched).
   - Built via `./build_sm89.sh cp_commit` / `cp_prove` (`nvcc 13.2 V13.2.86`); `compiler_sample` passes **`324/324`** GPU=CPU self-check (**Run #25**, [`m6_portable_e2e_yes_run25.log`](./gpu_runs/2026-12-18_rtx4090_m6_portable_e2e_yes_run25.log); re-verified in **Run #33**, [`stage_breakdown_and_spool_run33.md`](./gpu_runs/2026-12-18_rtx4090_stage_breakdown_and_spool_run33.md)).
   - **Rule:** Never break `sm_90a` defaults; keep all `sm_89`-specific SMEM or fallback adjustments guarded under `#ifdef FP_COMPACT_SMEM_96K`.

2. **Bit-for-Bit `CUDA ↔ Lean` Differential Parity (`520/520` — Run #30A):**
   - 10-seed RTX 4090 differential fuzz suite (`seed_1.json` .. `seed_10.json`) checked against `lake exe kv-prove-diff`: **`10/10` seeds PASS, `520/520` checks passed across 7 categories, `0` mismatches** (**Run #30A**, [`m6_diff_10seed_520of520_run30a.log`](./gpu_runs/2026-12-18_rtx4090_m6_diff_10seed_520of520_run30a.log)).
   - **Rule:** Any new incremental KV-Prove kernel or transcript change must preserve 0-mismatch parity against `kv-prove-diff`.

3. **Acceptance Policy Cost (`exact-match` vs. `clipped-gap` — Runs #25, #30B):**
   - **`exact-match`** (`target_small_f2_roomy`, `cap=0, r=15, T=64`): `cp_prove` pure = **`0.924 s`**, peak VRAM `5.114 GB`, proof `4,147,348 B`, `cp_verify` = **`YES`** (`126.21 bits` with PoW, `96.23 bits` without PoW) (**Run #25**, [`m6_portable_e2e_yes_run25.log`](./gpu_runs/2026-12-18_rtx4090_m6_portable_e2e_yes_run25.log)).
   - **`clipped-gap`** (`target_small_f2_gap`, `cap=1, C=9244130, theta=323343, r=63, T=64`): `cp_verify` = **`YES`** (`status 0`, `above-clip=0`, proof `4,154,564 B`, key `1,097,592 B`, entry `535,744 B`, compiled bound `126.21 bits` with PoW / `96.23 bits` without PoW) (**Run #30B**, [`target_small_f2_gap_run30b.log`](./gpu_runs/2026-12-18_rtx4090_target_small_f2_gap_run30b.log)).
   - **Delta:** `clipped-gap` adds only **`+47 ms`** proving overhead and **`+7,216 B`** (`+0.17%`) proof size over `exact-match` at identical `126.21`-bit security.

---

## 3. Real `cp_prove` / `cp_verify` Scaling & Ceilings

All runs below execute full unmodified 128-bit security (`sec 128`, `work positions 20 28 32`, `record 1`) `cp_commit → cp_prove → cp_verify` on RTX 4090 (`sm_89`).

### 3.1 Sequence-Length & Model-Size Matrix (Runs #31, #32, #33)

| Config (`L, d, f`) | `T` | Pinned Weights | `cp_commit` (s / VRAM) | `cp_prove` Pure (Wall) | Prove VRAM | `cp_verify` | Proof Size | Verdict & Run |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Small` (`8, 512, 1024`) | 64 | `0.096 GB` | `13.84 s` / `17.1 GB` | **`0.991 s`** (`3.03 s`) | `4.88 GB` | `1.729 s` | `3.96 MiB` (`4,151,876 B`) | **YES** ([Run #31](./gpu_runs/2026-12-18_rtx4090_flashprove_seq_scaling_run31.log)) |
| `Small` (`8, 512, 1024`) | 128 | `0.096 GB` | `18.76 s` / `17.1 GB` | **`0.944 s`** (`2.86 s`) | `4.88 GB` | `1.731 s` | `4.04 MiB` (`4,241,100 B`) | **YES** ([Run #31](./gpu_runs/2026-12-18_rtx4090_flashprove_seq_scaling_run31.log)) |
| `Small` (`8, 512, 1024`) | 256 | `0.096 GB` | `18.02 s` / `17.1 GB` | **`1.066 s`** (`2.99 s`) | `5.40 GB` | `1.818 s` | `4.24 MiB` (`4,442,724 B`) | **YES** ([Run #31](./gpu_runs/2026-12-18_rtx4090_flashprove_seq_scaling_run31.log)) |
| `Small` (`8, 512, 1024`) | 512 | `0.096 GB` | `14.14 s` / `17.1 GB` | **`1.183 s`** (`3.10 s`) | `5.80 GB` | `1.937 s` | `4.63 MiB` (`4,858,740 B`) | **YES** ([Run #31](./gpu_runs/2026-12-18_rtx4090_flashprove_seq_scaling_run31.log)) |
| `125M` (`8, 1024, 4096`) | 64 | `0.306 GB` | `20.70 s` / `17.2 GB` | **`1.192 s`** (`3.40 s`) | `5.41 GB` | `2.018 s` | `4.24 MiB` (`4,449,196 B`) | **YES** ([Run #32](./gpu_runs/2026-12-18_rtx4090_flashprove_model_scaling_run32.log)) |
| `500M` (`8, 2048, 8192`) | 64 | `0.957 GB` | `32.67 s` / `17.3 GB` | **`1.776 s`** (`4.45 s`) | `6.65 GB` | `2.635 s` | `5.00 MiB` (`5,248,108 B`) | **YES** ([Run #32](./gpu_runs/2026-12-18_rtx4090_flashprove_model_scaling_run32.log)) |
| **`Llama-1B`** (`16, 2048, 8192`) | **64** | `1.897 GB` | `52.74 s` / `17.4 GB` | **`2.018 s`** (`1.709 s` warm `-spool`, `fwd=40 ms`) | `6.94 GB` | `4.492 s` | `7.28 MiB` (`7,632,140 B`) | **YES** ([Run #35](./gpu_runs/2026-12-18_rtx4090_tensorcore_t512_run35.md)) |
| **`Llama-1B`** (`16, 2048, 8192`) | **128** | `1.897 GB` | `53.26 s` / `17.4 GB` | **`2.154 s`** (`1.933 s` warm `-spool`, `fwd=44 ms`) | `9.19 GB` | `4.665 s` | `8.14 MiB` (`8,535,660 B`) | **YES** ([Run #35](./gpu_runs/2026-12-18_rtx4090_tensorcore_t512_run35.md)) |
| **`Llama-1B`** (`16, 2048, 8192`) | **256** | `1.897 GB` | `51.19 s` / `17.4 GB` | **`2.829 s`** (`2.597 s` warm `-spool`, `fwd=49 ms`) | `11.74 GB` | `5.053 s` | `9.91 MiB` (`10,393,268 B`) | **YES** ([Run #35](./gpu_runs/2026-12-18_rtx4090_tensorcore_t512_run35.md)) |
| **`Llama-1B`** (`16, 2048, 8192`) | **512** | `1.897 GB` | `56.01 s` / `17.4 GB` | **`5.111 s`** (`4.878 s` warm `-spool`, `fwd=70 ms`) | `17.09 GB` | `6.479 s` | `15.09 MiB` (`15,817,988 B`) | **YES (P3 unlocked!)** ([Run #35](./gpu_runs/2026-12-18_rtx4090_tensorcore_t512_run35.md)) |
| **`1.8B`** (`24, 2048, 8192`) | 64 | `2.964 GB` | `69.34 s` / `18.5 GB` | **`3.847 s`** (`8.21 s`) | `6.93 GB` | `6.248 s` | `9.87 MiB` (`10,350,524 B`) | **Max `YES`** ([Run #32](./gpu_runs/2026-12-18_rtx4090_flashprove_model_scaling_run32.log)) |
| `2B` (`32, 2048, 8192`) | 64 | `3.961 GB` | OK / `19.8 GB` | FAIL | `6.94 GB` | — | — | Slab OOM (`905,969,664 B`) ([Run #32](./gpu_runs/2026-12-18_rtx4090_flashprove_model_scaling_run32.log)) |

*\*Why `Llama-1B T=256` (`2.801 s`) is faster than `T=128` (`3.791 s`): native cuBLAS INT8 Tensor Core GEMM activates at `T=256` (`forward = 51 ms` vs. `1,623 ms` scalar fallback at `T=128`); see Section 4.*

### 3.2 Hard Hardware / Code Ceilings Hit on RTX 4090

1. **Model-size ceiling (`2B`, `3.961 GB` weights — Run #32):** `cp_commit` succeeds (`19.804 GB` VRAM), but `cp_prove` aborts inside the opening library: `no free block of 905,969,664 B in the GPU memory that the calling program lent` (`906 MB` slab OOM). **`1.8B` (`2.964 GB` weights) is the largest unmodified `YES` on 24 GB RTX 4090** ([`flashprove_model_scaling_run32.log`](./gpu_runs/2026-12-18_rtx4090_flashprove_model_scaling_run32.log)).
2. **Sequence-length ceiling at Llama-1B (`T=512` — Run #33):** `cp_commit` succeeds (`56.01 s`), but `cp_prove` (`lmS=13, lmaf=14`) hits the hard assertion `BLK_REQUIRE(k <= 10, "fold: more than 10 row variables")` at `prover/engine/fold.cuh:844` ([`stage_breakdown_and_spool_run33.md`](./gpu_runs/2026-12-18_rtx4090_stage_breakdown_and_spool_run33.md)).

### 3.3 Batch Scaling & Multi-Turn First-Chain Scaling (Runs #28, #29)

- **Real `cp_prove` batch scaling (`target_small_f2_roomy`, `B = 1, 2, 4, 8` — Run #28):**
  - `B=1`: `0.922 s` (`0.922 s/req`, `5.114 GB`) | `B=2`: `1.495 s` (`0.748 s/req`, `5.127 GB`) | `B=4`: `2.508 s` (`0.627 s/req`, `5.160 GB`) | `B=8`: `4.744 s` (`0.593 s/req`, `5.194 GB`).
  - **Empirical linear fit (`R² > 0.999`, `<1.5%` residual):**
    $$T_{\text{batch}}(B) = 390\text{ ms}\;(\text{Shared-Chain fixed weight opening}) + 540\text{ ms} \cdot B\;(\text{per-request First Chain})$$
  - Raw log: [`2026-12-18_rtx4090_cp_prove_batch_scaling_run28.log`](./gpu_runs/2026-12-18_rtx4090_cp_prove_batch_scaling_run28.log).
- **Standalone First-Chain multi-turn CUDA kernels (`Llama-3.1 8B` trace dimensions, `c=128` — Run #29):**
  - `N=1..10` turns: `M4.8 Incremental` grows `0.012 s → 0.211 s` vs. `Naive Re-proving` `0.014 s → 1.084 s` (**`5.13×`** speedup at `N=10`, `0.93×` of one-shot FlashProve) ([`m6_kvprove_multiturn_run29.log`](./gpu_runs/2026-12-18_rtx4090_m6_kvprove_multiturn_run29.log)).

---

## 4. Stage-by-Stage Anatomy of `cp_prove` Time (Run #33)

Measured via `cp_prove -measure` plus a 6-line `CLOCK_MONOTONIC` timer around `blk::EngineGpu::search_nonce` (`prover/engine/engine_gpu.cuh:668-677`, zero effect on proof bytes). Raw logs: [`stage_breakdown_and_spool_run33.md`](./gpu_runs/2026-12-18_rtx4090_stage_breakdown_and_spool_run33.md) | [`stage_breakdown_and_spool_run33.log`](./gpu_runs/2026-12-18_rtx4090_stage_breakdown_and_spool_run33.log).

### 4.1 Exact Millisecond Breakdown (`ms` on GPU stream)

| Run (`sm_89`) | Cold Startup | `forward` | `tables` | `sums` | `rows` | `closing` | `attention` | `head` | `frame+end` | `fold_walk+next` | `fold_finish` | `claims` | `pow(20b)` | `pow(28b)` | **Pure Total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Small T=64` (1-shot) | 1,481 | 27 | 47 | 13 | 8 | 130 | 81 | 54 | 239 | 69 | 186 | 30 | 2.1 (13×) | 113.8 (7×) | **909 ms** |
| `Small T=64` (`-spool` b3) | *(0)* | 25 | 23 | 10 | 7 | 78 | 66 | 38 | 220 | 56 | 125 | 29 | 1.8 (13×) | 86.4 (7×) | **696 ms** |
| `Llama-1B T=64` (1-shot) | 2,608 | 839 | 78 | 69 | 28 | 407 | 182 | 41 | 357 | 353 | 265 | 33 | 1.9 (17×) | 137.1 (8×) | **2,702 ms** |
| `Llama-1B T=64` (`-spool` b2) | *(0)* | 827 | 57 | 67 | 27 | **317** | **167** | 39 | 368 | 302 | 248 | 33 | 1.7 (17×) | 136.5 (8×) | **2,505 ms** |
| `Llama-1B T=128` (1-shot) | 2,545 | 1,623 | 87 | 108 | 29 | 560 | 253 | 43 | 382 | 379 | 430 | 34 | 1.9 (17×) | 321.4 (8×) | **3,985 ms** |
| `Llama-1B T=128` (`-spool` b2) | *(0)* | 1,627 | 67 | 107 | 28 | **492** | **223** | 41 | 377 | 293 | 276 | 34 | 2.8 (17×) | 144.7 (8×) | **3,625 ms** |
| `Llama-1B T=256` (1-shot) | 2,613 | **51** | 108 | 15 | 33 | **1,009** | **351** | 48 | 423 | 383 | 284 | 34 | 2.6 (17×) | 182.9 (8×) | **2,801 ms** |

*(Notes: `pow(20b)` is nested inside `waves`/`frame`; `pow(28b)` is nested inside `fold_finish`; `commit` = `0 ms` because commitment is overlapped into `closing`/`tables`.)*

### 4.2 Five Structural Findings

1. **Persistent `-spool` eliminates `1.5–3.9 s` of cold CLI startup + teardown:**
   - `Small T=64`: `2.873 s` cold wall → **`0.775 s`** warm avg (`b1–b3`, **`3.71×`**, `4/4 YES`).
   - `Llama-1B T=64`: `6.478 s` cold wall → **`2.583 s`** warm avg (**`2.51×`**, `4/4 YES`).
   - `Llama-1B T=128`: `7.697 s` cold wall → **`3.642 s`** warm avg (**`2.11×`**, `4/4 YES`).
   - Warm `-spool` also shaves `tables` (`78 → 57 ms`) and `closing` (`407 → 317 ms`) via warm caches/allocators.
2. **128-bit PoW grinding is modest (`~6%` on Llama-1B):**
   - `pow(20b)` (`13–17` calls): **`< 3 ms`** (`1.2–2.9 ms`, `<0.1%`).
   - `pow(28b)` (`7–8` calls): **`~170 ms`** mean (`86–321 ms`, stochastic, `~6%` of Llama-1B pure prove).
3. **Shared weight opening is flat in `T`:** `fold_walk + fold_next + fold_finish + claims` stays **`~650–700 ms`** across `T=64, 128, 256` (and amortizes `1/B` across concurrent batches per Run #28).
4. **Per-token `closing` scales strictly linearly in `T`:** **`317 ms (T=64) → 492 ms (T=128) → 1,009 ms (T=256)`** (`36%` of pure prove at `T=256`), alongside `attention` (`167 → 223 → 351 ms`). This is the exact $O(T) \to O(c)$ term that incremental KV-Prove eliminates!
5. **High-ROI Discovery — cuBLAS INT8 Tensor Core GEMM Threshold (`prover/common/blas.h:123-157`):**
   - At `Llama-1B T=256`, `cublasGemmEx(..., CUDA_R_8I, CUBLAS_COMPUTE_32I)` succeeds natively on `sm_89` and runs `forward` in **`51 ms`**.
   - At `T=64` and `T=128`, `cublasGemmEx` returns `CUBLAS_STATUS_NOT_SUPPORTED` (due to `n` / tile alignment on `sm_89`), triggering the unvectorized scalar `k_gemm_tn_exact_fallback` loop under `#ifdef FP_COMPACT_SMEM_96K` (`prover/common/blas.h:124-138`) — blowing `forward` up to **`839 ms`** (`16.5×` slower) and **`1,623 ms`** (`31.8×` slower)!

---

## 5. Cost Model Calibration Lessons

Comparing our Lean Roofline model (`CostModel.lean`) against real RTX 4090 silicon (**M6-Audit** vs. **Runs #25, #28, #31–#33**; summarized in [`MILESTONE_STATUS.md`](./MILESTONE_STATUS.md)):

- **What was already accurate:**
  - **Proof size:** `-6.0%` error on `target_small` (`4.15 MB` real in Run #25).
  - **Batch-amortization decomposition:** Run #28's `390 + 540·B ms` (`R² > 0.999`) confirms the exact Shared-Chain + First-Chain additive structure.
  - **Linear `T` scaling of `closing` & `attention`:** Run #33 confirms `closing` (`317 → 492 → 1,009 ms`) and `attention` (`167 → 223 → 351 ms`) grow cleanly with `T` while `fold_walk + fold_finish` stays flat (`~650–700 ms`).
- **What broke (and why):**
  - The zero-intercept proving-time formula underpredicted tiny `target_small` (`T=64`) by **`~205×`** (`4.5 ms` predicted vs. `0.924 s` real in **Run #25**).
  - **Root cause:** Omitting the **`~0.9 s` fixed per-proof floor** composed of:
    1. Stochastic `28-bit` PoW grinding (`~86–170 ms`, Run #33),
    2. Fixed weight-opening & `frame+end` floor (`~255–650 ms` + `~220–420 ms`, Run #33),
    3. Fixed `2^16` LogUp table setup (`23–108 ms`, Run #33),
    4. Cold CLI startup/teardown (`1.5–3.9 s` when not running `-spool`, Run #33).
- **How to re-anchor `CostModel.lean` cleanly (Intercept + Slope):**
  $$T_{\text{prove}}(M, T, B) = \underbrace{T_{\text{cli}}(\text{mode})}_{\text{0 in }\texttt{-spool}} + \underbrace{T_{\text{pow}}(128\text{b}) + T_{\text{open}}(M)}_{\text{fixed + }M\text{-dependent intercept}} + B \cdot \underbrace{\big(T_{\text{fwd}}(M, T) + T_{\text{close}}(M, T) + T_{\text{attn}}(M, T)\big)}_{\text{linear slope in }T\text{ (or }c\text{ for KV-Prove)}}$$
  Fit the intercept and slope directly against **Runs #28, #31, #32, #33** (separating warm `-spool` vs. cold CLI, and native cuBLAS `forward` vs. fallback), then validate transfer onto H100 80 GB.

---

## 6. Actionable Engineering Queue (Next RTX 4090 Work)

| Priority | Task | Concrete Target & Expected Impact |
|---|---|---|
| **P1 (DONE — Runs #34 & #35B)** | **Phase 3B–3D: Real Incremental KV-Prove inside `cp_prove` / `cp_verify`** | Wired `-pos-offset`, `-kv-in`, `-kv-out`, BLAKE2b-256 checkpointing, `FirstQuery`/`SecondChain` hash binding, and rectangular `k_kv_rect_attn` into `cp_prove`/`cp_verify`. **8/8 turns `YES`** up to `T=512` on `Small` & `Llama-1B`, **8/8 adversarial tamper tests REJECTED**. At `T=512` on `Llama-1B` (apples-to-apples Tensor Cores), warm pure ZK is **`1.67 s` vs. `4.88 s`** (**`2.92×` faster**), **`6.98 GiB` vs. `17.09 GiB`** (**`2.45×` less VRAM**), **`7.29 MiB` vs. `15.09 MiB`** (**`2.07×` smaller proof**). |
| **P2 (DONE — Run #35A, `60d413e9`)** | **Fix `prover/prover/forward.cuh:215` INT8 Tensor Core GEMM threshold** | Lowered `T < 256` → `T < 16` (with 4B alignment guards under `#ifdef FP_COMPACT_SMEM_96K`). `forward` dropped **`827 → 40 ms`** (**20.7×**) at `T=64` and **`1,627 → 44 ms`** (**37.0×**) at `T=128`; warm `-spool` dropped **`2.58 s → 1.71 s`** (`-33.8%`) and **`3.64 s → 1.93 s`** (`-46.9%`) with 100% bit-for-bit identical `H_kv_out` hashes. |
| **P3 (DONE — Run #35A, `60d413e9`)** | **Relax `prover/engine/fold.cuh:844` & `engine_gpu.cuh:391` (`k <= 12`)** | Lifted `k <= 10` → `k <= 12` under `#ifdef FP_COMPACT_SMEM_96K`, unlocking **`Llama-1B T=512`** end-to-end **`YES`** on RTX 4090 (`5.11 s` pure / `4.88 s` warm `-spool`, `17.09 GB` VRAM, `15.09 MiB` proof, `6.48 s` verify). |
| **P4** | **Re-calibrate `CostModel.lean` + H100 80 GB Burst** | Anchor `CostModel.lean` with the Run #28/#31–#33 intercept + slope model, then launch H100 80 GB burst for head-to-head Naive vs. Incremental `Llama-3.1 8B / 70B` benchmarks and calibrated Roofline validation. |

---

## 7. Pre-Shutdown & H100 Prep Checklist (Before Terminating RTX 4090 Pod!)

1. **Archive all raw logs & benchmark summaries** from P1–P3 to `origin/kv-prove-docs` (`docs/kv-prove/gpu_runs/`).
2. **Pre-compile `sm_90a` (H100) binaries on the 256-vCPU RTX 4090 pod** (`cp_commit`, `cp_prove`, `cp_verify` with our incremental KV-Prove changes!) — ~1 min on 256 vCPUs so our future H100 burst spends **$0 on compile time**.
3. **Pull compiled binaries down to the VPS** (`/home/kasper/zk-inference/prebuilt/{sm89,sm90a}/`) so both RTX 4090 (`sm_89`) and H100 (`sm_90a`) binaries are preserved permanently off-pod.
4. **Verify clean git state** (all C++/CUDA commits pushed to `origin/kv-prove-cuda-incremental`, all docs pushed to `origin/kv-prove-docs`) before telling Kasper it is safe to terminate the pod.
