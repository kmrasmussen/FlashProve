# KV-Prove: Milestone 6 & Paper Status

**Last updated:** 2026-12-18  
**Branch:** `origin/kv-prove-docs`  
**Baseline logs:** [`gpu_runs/2026-12-18_rtx4090_flashprove_baseline_runs30_32.md`](./gpu_runs/2026-12-18_rtx4090_flashprove_baseline_runs30_32.md)

---

## Milestone 6 & Paper Tracker

| Sub-Milestone | Status | Key Findings, Artifacts & Next Gate |
|---|---|---|
| **M6-Portable (`sm_89`)** | **DONE** (PR #37 merged) | All 13 dynamic-SMEM sites `<= 96 KiB`, 100% `sm_90a` invariance. Unlocks full unmodified `cp_commit`/`cp_prove`/`cp_verify` builds on consumer RTX 4090 (`sm_89`). |
| **M6-Diff (`CUDA↔Lean`)** | **DONE** (PR #34 merged + Run #30A) | 10-seed RTX 4090 differential parity test: **`520/520` checks PASS** across 7 categories, 0 mismatches (100% bit-for-bit `CUDA ↔ Lean` parity). Run #30B clipped-gap (`target_small_f2_gap`) verified `YES` (`126.21 bits`). |
| **M6-Audit (Step 1 Model-vs.-Real Calibration Audit)** | **DONE** | **Brutally honest finding:** `CostModel.lean` proof size is accurate (**`-6.0%`**), but its zero-intercept proving time underpredicted tiny `target_small` (`T=64`) by **`~205×`** (`4.5 ms` predicted vs. `0.924 s` real) due to a missing fixed per-proof floor (`~0.9 s`: PoW grinding, CLI/slab setup, fixed `2^16` LogUp tables). |
| **M6-Baseline (Step 2 Real FlashProve Silicon Sweep on RTX 4090, Runs #30–#32)** | **DONE & archived** (`origin/kv-prove-docs` `09ac74e7`) | Full `cp_commit → cp_prove → cp_verify → YES` across `Small` (`T=64..512`: `0.991–1.183 s`), `125M` (`1.192 s`), `500M` (`1.776 s`), **`Llama-1B`** (`T=64`: `2.781 s`, `6.92 GB`, `7.27 MiB`; `T=128`: `3.791 s`, `9.17 GB`, `8.14 MiB` → **`+1.010 s` / `+36.3%`** and **`+2.25 GB` VRAM** per `+64` tokens!), and **`1.8B`** (`3.847 s`, `6.93 GB`, `9.87 MiB`, largest `YES` on 24 GB RTX 4090; `2B` hits `906 MB` slab OOM). |
| **M6-Incremental (Step 3 Stage-Breakdown + Real Incremental KV-Prove inside `cp_prove`/`cp_verify`)** | **IN PROGRESS** (live RTX 4090) | Running `-measure` + `-spool` persistent daemon + 6-line `search_nonce` PoW timer to decompose the fixed floor, then `-pos-offset`/`-kv-in`/`-kv-out` + rectangular `c × (P+c)` attention + `cp_verify` `YES`/`NO` tamper tests. |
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
| **`1.8B`** (`L=24, d=2048`, largest `YES`) | `64` | `2.964 GB` | **`3.847 s`** | **`6.93 GB`** | `6.248 s` | **`9.87 MiB`** | **YES** |
| `2B` (`L=32, d=2048`, 24 GB ceiling) | `64` | `3.961 GB` | — | `6.94 GB` | — | — | Slab OOM (`906 MB`) |
