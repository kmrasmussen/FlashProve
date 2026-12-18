# RTX 4090 (`sm_89`) Real FlashProve Baseline Measurements (Runs #30–#32)

**Hardware:** NVIDIA GeForce RTX 4090 (24,564 MiB VRAM, 128 SMs, 2520 MHz, `sm_89`), RunPod pod `igaaoblhlxrt39`.  
**Binaries:** Unmodified FlashProve `cp_commit`, `cp_prove`, `cp_verify` built for `sm_89` (`/workspace/FlashProve/prover/build-sm89/hc/test_build/`), full 128-bit security (`sec 128`, `work positions 20 28 32`, `record 1`).

---

## 1. Run #30A & #30B: Differential Parity & Clipped-Gap Verification

- **Run #30A (`520/520` CUDA ↔ Lean Parity):** All 10 RTX 4090 differential fuzz seeds (`seed_1.json` .. `seed_10.json`) verified against `lake exe kv-prove-diff` in `/home/kasper/zk-inference/FlashProve/kv-prove`:
  - **Result:** `10/10` seeds PASS, **`520/520` checks passed across 7 categories, 0 mismatches (100% bit-for-bit CUDA ↔ Lean parity)**.
  - Raw log: [`2026-12-18_rtx4090_m6_diff_10seed_520of520_run30a.log`](./2026-12-18_rtx4090_m6_diff_10seed_520of520_run30a.log).
- **Run #30B (`target_small_f2_gap`, clipped-gap acceptance policy):** Full `cp_commit → cp_prove → cp_verify` passed with **`YES`** (status `0`, proof `4,154,564 B`, key `1,097,592 B`, entry `535,744 B`, `policy=clipped-gap`, `above-clip=0`, compiled bound `126.21 bits`).
  - Raw log: [`2026-12-18_rtx4090_target_small_f2_gap_run30b.log`](./2026-12-18_rtx4090_target_small_f2_gap_run30b.log).

---

## 2. Run #31 (Sweep A): Sequence-Length / Multi-Turn Naive Re-Proving Baseline

**Model:** `target_small_f2_roomy` (`L=8, ll=2, d=512, H=4, G=2, dh=128, f=1024, fe=512, NE=4, V=512`, `0.096 GB` pinned weights, `table 8 23`).  
Each `T` directly measures unmodified FlashProve re-proving `N = T / 64` turns of `c = 64` tokens from scratch (`cp_commit → cp_prove → cp_verify → YES`).

| `T` (Tokens) | Equiv. Turns (`c=64`) | `cp_commit` (s) | Commit VRAM (MiB) | `cp_prove` Wall (s) | `cp_prove` Pure (s) | Prove VRAM (MiB) | `cp_verify` (s) | Proof Size (B) | Committed Cells / Sub-proof | Chain Rows (`F` / `E`) | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **64** | 1×64 | 13.840 | 17,124 | 3.033 | **0.991** | 4,878 | 1.729 | 4,151,876 (3.96 MiB) | 24,674,304 | 670 / 7 | **YES** |
| **128** | 2×64 | 18.759 | 17,124 | 2.859 | **0.944** | 4,880 | 1.731 | 4,241,100 (4.04 MiB) | 32,567,296 | 715 / 7 | **YES** |
| **256** | 4×64 | 18.016 | 17,124 | 2.992 | **1.066** | 5,404 | 1.818 | 4,442,724 (4.24 MiB) | 48,332,800 | 810 / 7 | **YES** |
| **512** | 8×64 | 14.141 | 17,124 | 3.099 | **1.183** | 5,800 | 1.937 | 4,858,740 (4.63 MiB) | 79,884,288 | 1,021 / 7 | **YES** |

- **Notes:**
  - `cp_prove` Pure is `batch 0 tick − set-up done` (excludes one-time ~1.10 s process startup/weight pinning and ~0.9 s teardown).
  - At `target_small` (`0.096 GB` weights), the ~0.9 s fixed weight-opening + PoW + smallness-test floor dominates `T=64..128`, while committed cells scale linearly (`24.7M → 79.9M`) and proof size grows `+17.0%` (`4.15 MB → 4.86 MB`).
  - Raw log: [`2026-12-18_rtx4090_flashprove_seq_scaling_run31.log`](./2026-12-18_rtx4090_flashprove_seq_scaling_run31.log).

---

## 3. Run #32 (Sweep B): Model-Size Scaling Toward Llama-1B / RTX 4090 Ceiling

Scaling `L`, `d`, `H`, `G`, `f`, `fe`, `V` with `folded`/`once-folded` tuned to `n=19, l=17` (for `table 8 28` / `8 29`) so `cp_commit` stays within 24.5 GB RTX 4090 VRAM (full-size `n=24, l=22` asks for `25.77 GB` and OOMs on RTX 4090).

| Config | Arch (`L, d, H/G, f, fe, NE, V`) | `T` | Pinned Weights (GB) | `cp_commit` (s) | Commit VRAM (MiB) | `cp_prove` Wall (s) | `cp_prove` Pure (s) | Prove VRAM (MiB) | `cp_verify` (s) | Proof Size (B) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **M0_Small** | `8, 512, 4/2, 1024, 512, 4, 512` | 64 | 0.096 | 13.84 | 17,124 | 3.03 | **0.991** | 4,878 | 1.729 | 4,151,876 (3.96 MiB) | **YES** |
| **M1_125M** | `8, 1024, 8/4, 4096, 2048, 2, 2048` | 64 | 0.306 | 20.70 | 17,212 | 3.40 | **1.192** | 5,412 | 2.018 | 4,449,196 (4.24 MiB) | **YES** |
| **M2_500M** | `8, 2048, 16/8, 8192, 4096, 2, 2048` | 64 | 0.957 | 32.67 | 17,336 | 4.45 | **1.776** | 6,650 | 2.635 | 5,248,108 (5.00 MiB) | **YES** |
| **M3_1B (Llama-1B)** | `16, 2048, 16/8, 8192, 4096, 2, 2048` | **64** | **1.897** | 52.74 | 17,362 | 6.45 | **2.781** | 6,920 | 4.519 | 7,628,068 (7.27 MiB) | **YES** |
| **M3_1B (Llama-1B)** | `16, 2048, 16/8, 8192, 4096, 2, 2048` | **128** | **1.897** | 52.74 | 17,362 | 7.50 | **3.791** | 9,170 | 4.704 | 8,533,204 (8.14 MiB) | **YES** |
| **M35_1.8B (Largest YES)** | `24, 2048, 16/8, 8192, 4096, 2, 2048` | 64 | **2.964** | 69.34 | 18,518 | 8.21 | **3.847** | 6,934 | 6.248 | 10,350,524 (9.87 MiB) | **YES** |
| **M4_2B (Ceiling)** | `32, 2048, 16/8, 8192, 4096, 2, 2048` | 64 | 3.961 | OK | 19,804 | FAIL | — | 6,940 | — | — | Slab OOM (`906 MB` opening block) |

- **Key Takeaways:**
  1. **Llama-1B-class (`L=16, d=2048, f=8192`, `1.90 GB` weights)** runs full end-to-end unmodified FlashProve (`cp_commit → cp_prove → cp_verify → YES`) cleanly on a single consumer RTX 4090 in **`2.781 s`** (`T=64`, `6.92 GB` VRAM, `7.27 MiB` proof) and **`3.791 s`** (`T=128`, `9.17 GB` VRAM, `8.14 MiB` proof) — **doubling `T` from 64→128 at Llama-1B scale adds `+1.010 s` (+36.3%) to pure proving time and `+2.25 GB` VRAM**, demonstrating that at real model widths (`d=2048, f=8192`) per-token proving cost is already significant (`~15.8 ms/token` marginal)!
  2. **Largest Llama-architecture `YES` on RTX 4090:** `L=24, d=2048, f=8192` (`2.964 GB` pinned weights, `W: 2^13 × 507,904`, `13` links) proves in **`3.847 s`** (`6.93 GB` VRAM, `9.87 MiB` proof) and verifies in `6.248 s` (`YES`).
  3. **Exact RTX 4090 Ceiling (`L=32, d=2048, f=8192`, `3.961 GB` weights, `table 8 29`):** `cp_commit` succeeds (`19.8 GB` VRAM), while `cp_prove` hits the unmodified opening-library slab-lending limit (`no free block of 905,969,664 B in the GPU memory that the calling program lent`).
  - Raw log: [`2026-12-18_rtx4090_flashprove_model_scaling_run32.log`](./2026-12-18_rtx4090_flashprove_model_scaling_run32.log).
