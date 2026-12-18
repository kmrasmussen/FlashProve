# KV-Prove: Milestone 6 & Paper Status

**Last updated:** 2026-12-18  
**Branch:** `origin/kv-prove-docs`  
**Baseline, Stage-Breakdown, Incremental, Tensor-Core & Rect-Attn logs:** [`Runs #30–#32`](./gpu_runs/2026-12-18_rtx4090_flashprove_baseline_runs30_32.md) | [`Run #33`](./gpu_runs/2026-12-18_rtx4090_stage_breakdown_and_spool_run33.md) | [`Run #34`](./gpu_runs/2026-12-18_rtx4090_incremental_kvprove_multiturn_run34.md) | [`Run #35`](./gpu_runs/2026-12-18_rtx4090_tensorcore_t512_run35.md) | [`Run #36`](./gpu_runs/2026-12-18_rtx4090_part2_rect_attn_soundness_run36.md)

---

## Milestone 6 & Paper Tracker

| Sub-Milestone | Status | Key Findings, Artifacts & Next Gate |
|---|---|---|
| **M6-Portable (`sm_89`)** | **DONE** (PR #37 merged) | All 13 dynamic-SMEM sites `<= 96 KiB`, 100% `sm_90a` invariance. Unlocks full unmodified `cp_commit`/`cp_prove`/`cp_verify` builds on consumer RTX 4090 (`sm_89`). |
| **M6-Diff (`CUDA↔Lean`)** | **DONE** (PR #34 merged + Run #30A) | 10-seed RTX 4090 differential parity test: **`520/520` checks PASS** across 7 categories, 0 mismatches (100% bit-for-bit `CUDA ↔ Lean` parity). Run #30B clipped-gap (`target_small_f2_gap`) verified `YES` (`126.21 bits`). |
| **M6-Audit (Step 1 Model-vs.-Real Calibration Audit)** | **DONE** | **Brutally honest finding:** `CostModel.lean` proof size is accurate (**`-6.0%`**), but its zero-intercept proving time underpredicted tiny `target_small` (`T=64`) by **`~205×`** (`4.5 ms` predicted vs. `0.924 s` real) due to a missing fixed per-proof floor (`~0.9 s`: PoW grinding, CLI/slab setup, fixed `2^16` LogUp tables). |
| **M6-Baseline (Step 2 Real FlashProve Silicon Sweep on RTX 4090, Runs #30–#32)** | **DONE & archived** (`origin/kv-prove-docs` `09ac74e7`) | Full `cp_commit → cp_prove → cp_verify → YES` across `Small` (`T=64..512`: `0.991–1.183 s`), `125M` (`1.192 s`), `500M` (`1.776 s`), **`Llama-1B`** (`T=64`: `2.781 s`, `6.92 GB`, `7.27 MiB`; `T=128`: `3.791 s`, `9.17 GB`, `8.14 MiB` → **`+1.010 s` / `+36.3%`** and **`+2.25 GB` VRAM** per `+64` tokens!), and **`1.8B`** (`3.847 s`, `6.93 GB`, `9.87 MiB`, largest `YES` on 24 GB RTX 4090; `2B` hits `906 MB` slab OOM). |
| **M6-Incremental (Step 3 Stage-Breakdown + Real Incremental KV-Prove + P2/P3 + Part 2 Full Rectangular `c × (P+c)` Attention WHIR Sumcheck)** | **DONE (Runs #33–#36, `kv-prove-cuda-incremental` `01004104`)** | **Runs #33–#35:** `-measure`/`-spool`, BLAKE2b-256 `FirstQuery`/`SecondChain` KV hash chaining, P2 cuBLAS INT8 Tensor Cores (`T>=16`), P3 `fold` `k<=12` (`Llama-1B T=512 YES`). **Run #36 (Part 2 — 100% Sound Rectangular Attention WHIR Sumcheck):** Generalized `A_g` (`prover/attn/` + `verifier/src/` + `blocks/frame/req_frame.h` deterministic buddy-repack) to `c × (P+c)` with verifier-side prefix MLE bound to `H_kv_in` and cuBLAS INT8 rectangular forward. **9/9 honest proofs `YES`** (`M0_Small` compat `P=0` + multi-turn `P=0..192`, **`Llama-1B` multi-turn `P=0..192`**: `1.97 → 2.13 s` pure prove, `183 → 203 ms` attention, `7.25 → 7.28 GB` VRAM, `7.28 → 7.38 MiB` proof, `4.55 → 4.90 s` verify) + **3/3 adversarial soundness attacks CAUGHT (`NO`, `rc=1`)**: `KV_TAMPER_PREFIX_K=1`, `KV_TAMPER_O_NEW=1`, and 1-byte `ckpt.bin` flip! |
| **M5.6-Wire-Protocol (Realistic PQ CA-Chain + OpenAI `/v1/chat/completions` PoC Harness)** | **PLANNED (CPU)** | Upgrade `kv-prove/harness/` with a Root-CA → Provider-Cert → Model-Manifest PQ hash-signature trust chain (`GET /.well-known/kv-prove/...`), OpenAI-compatible `POST /v1/chat/completions` with `kv_prove` extensions + `GET /v1/kv-prove/proofs/{id}`, wired directly to our real C++ `cp_verify` binary with full 3-way latency breakdown (`harness` + `cp_prove` + `cp_verify`). |
| **M6-Verify-MT (Client-Side C++ `cp_verify` Multi-Threading & Profiling)** | **PLANNED (CPU)** | Profile our forked C++ `cp_verify` (`4.44 s` on Llama-1B) and parallelize across client CPU cores (OpenMP / `std::thread`) to drive client-side pre-action verification latency down toward `< 0.5 s`. |
| **M6-H100** | **NEXT** | Starts after `M6-Incremental` passes end-to-end on RTX 4090 (head-to-head Naive vs. Incremental multi-turn Llama-3.1 8B / 70B benchmarks + calibrated Roofline validation on H100 80 GB). |
| **M7-Paper (LaTeX Paper — `KV-Prove: Zero-Knowledge Proofs for Multi-Turn Agentic LLM Inference`)** | **IN PROGRESS** (Draft PR #38) | Official ICLR template, 42 verified clickable citations, Tailscale live PDF; integrating M6-Audit, M6-Baseline, and upcoming M6-Incremental / M6-H100 empirical results. |

---

## Real RTX 4090 Baseline Snapshot (Runs #31–#32, Unmodified FlashProve `YES`)

| Config | `T` | Pinned Weights | `cp_prove` Pure | Prove VRAM | `cp_verify` | Proof Size | Verdict |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `Small` (`L=8, d=512`) | `64 → 512` | `0.096 GB` | `0.991 → 1.183 s` | `4.88 → 5.80 GB` | `1.73 → 1.94 s` | `3.96 → 4.63 MiB` | **YES** |
| `125M` (`L=8, d=1024`) | `64` | `0.306 GB` | `1.192 s` | `5.41 GB` | `2.018 s` | `4.24 MiB` | **YES** |
| `500M` (`L=8, d=2048`) | `64` | `0.957 GB` | `1.776 s` | `6.65 GB` | `2.635 s` | `5.00 MiB` | **YES** |
| **`Llama-1B`** (`L=16, d=2048`) | **`64`** | `1.897 GB` | **`2.781 s`** | **`6.92 GB`** | `4.519 s` | **`7.27 MiB`** | **YES** |
| **`Llama-1B`** (`L=16, d=2048`) | **`128`** | `1.897 GB` | **`3.791 s`** (`+1.010 s` / `+36.3%`) | **`9.17 GB`** (`+2.25 GB`) | `4.704 s` | **`8.14 MiB`** | **YES** |
| **`Llama-1B`** (`L=16, d=2048`, Run #33) | **`256`** | `1.897 GB` | **`2.801 s`** (`6.618 s` wall; native INT8 GEMM) | **`11.73 GB`** | `5.093 s` | **`9.91 MiB`** | **YES** |
| **`1.8B`** (`L=24, d=2048`, largest `YES`) | `64` | `2.964 GB` | **`3.847 s`** | **`6.93 GB`** | `6.248 s` | **`9.87 MiB`** | **YES** |
| `2B` (`L=32, d=2048`, 24 GB ceiling) | `64` | `3.961 GB` | — | `6.94 GB` | — | — | Slab OOM (`906 MB`) |

---

## Run #33 Stage Breakdown & Persistent `-spool` Summary (RTX 4090 `sm_89`)

- **Persistent `-spool` warm per-turn latency:**
  - `Small T=64`: `2.873 s` cold wall → **`0.775 s`** warm (**3.71×**, `4/4 YES`).
  - `Llama-1B T=64`: `6.478 s` cold wall → **`2.583 s`** warm (**2.51×**, `4/4 YES`).
  - `Llama-1B T=128`: `7.697 s` cold wall → **`3.642 s`** warm (**2.11×**, `4/4 YES`).
- **Exact stage breakdown (Llama-1B):**
  - 28-bit PoW grinding: **`~170 ms`** (**~6%** of proving time; 20-bit PoW `< 3 ms`).
  - Shared weight opening (`fold_walk + fold_next + fold_finish + claims`): flat **`~650–700 ms`** across $T$.
  - Per-token layer sub-proof `closing`: scales linearly with $T$ (**`317 ms → 492 ms → 1,009 ms`** across $T=64, 128, 256$; `attention`: `167 → 223 → 351 ms`).
  - At `T=256`, native cuBLAS INT8 Tensor Core GEMM activates (`forward = 51 ms` vs. `839/1,623 ms` fallback at `T=64/128`); `T=512` hits `fold.cuh:844: >10 row vars`.
