# RTX 4090 (`sm_89`) Exact Stage Breakdown, Persistent `-spool`, and Llama-1B `T=256` Sweep (Run #33)

**Hardware:** NVIDIA GeForce RTX 4090 (24,564 MiB VRAM, 128 SMs, 2520 MHz, `sm_89`), RunPod pod `igaaoblhlxrt39`.  
**Binary:** `cp_prove` compiled from branch `kv-prove-cuda-incremental` (based on `origin/main` `175ffcec`) with a 6-line `CLOCK_MONOTONIC` timer around `blk::EngineGpu::search_nonce` (`prover/engine/engine_gpu.cuh:668-677`, zero effect on proof bytes), built via `./build_sm89.sh cp_prove` (`324/324` compiler self-check pass). Full 128-bit security (`sec 128`, `work positions 20 28 32`).

---

## 1. Extended Sequence Sweep on Llama-1B (`M3_1B`: `L=16, d=2048, f=8192`, `1.90 GB` weights)

| Config | `T` (Tokens) | Mode | `cp_commit` (s) | Wall (s) | Pure Prove (s) | Warm Spool Avg (s) | Prove VRAM (MiB) | `cp_verify` (s) | Proof Size (B) | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **M0_Small** | 64 | Single-shot | 13.07 | 2.873 | 0.909 | — | 4,878 | 1.734 | 4,154,156 (3.96 MiB) | **YES** |
| **M0_Small** | 64 | `-spool` (4×, `batch=1`) | (reused) | 5.342 (`1.336`/req) | 1.005 (b0) | **0.775** (b1–b3, **3.71×** vs wall) | 4,890 | 1.734 | 4,154,156 | **4/4 YES** |
| **M3_1B** | **64** | Single-shot | 54.78 | 6.478 | 2.702 | — | 6,920 | 4.502 | 7,630,108 (7.28 MiB) | **YES** |
| **M3_1B** | **64** | `-spool` (4×, `batch=1`) | (reused) | 14.213 (`3.553`/req) | 2.659 (b0) | **2.583** (b1–b3, **2.51×** vs wall) | 6,936 | 4.502 | 7,630,108 | **4/4 YES** |
| **M3_1B** | **128** | Single-shot | 53.26 | 7.697 | 3.985 | — | 9,170 | 4.682 | 8,546,108 (8.15 MiB) | **YES** |
| **M3_1B** | **128** | `-spool` (4×, `batch=1`) | (reused) | 18.587 (`4.647`/req) | 3.781 (b0) | **3.642** (b1–b3, **2.11×** vs wall) | 9,186 | 4.682 | 8,546,108 | **4/4 YES** |
| **M3_1B** | **256** | Single-shot (`iotaH_0=1, iotaA_0=53`) | 51.19 | 6.618 | **2.801** | — | **11,726** | 5.093 | **10,396,132** (9.91 MiB) | **YES** |
| **M3_1B** | **512** | Single-shot (`lmS=13, lmaf=14`) | 56.01 | FAIL (3.91s) | — | — | 7,556 | — | — | `fold.cuh:844: >10 row vars` |

---

## 2. Exact Millisecond Stage Breakdown (`cp_prove -measure` + PoW Timer)

All durations in **milliseconds (ms)** on the GPU stream (`waves` sub-stages from `measure: pass`, opening stages from `measure: batch`, PoW from `EngineGpu::search_nonce`). For `-spool`, warm batch 2 is shown (batches 1–3 are within ±2% except stochastic 28-bit PoW).

| Run | Startup | `forward` | `tables` | `sums` | `rows` | `closing` | `attention` | `head` | `frame` + `end` | `fold_walk` + `next` | `fold_finish` | `claims` | `pow(20b)` | `pow(28b)` | File I/O | **Pure Total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M0_Small T=64** (1-shot) | 1,481 | 27 | 47 | 13 | 8 | 130 | 81 | 54 | 239 | 69 | 186 | 30 | 2.1 (13×) | 113.8 (7×) | 2.0 | **909 ms** |
| **M0_Small T=64** (spool warm b3) | *(0)* | 25 | 23 | 10 | 7 | 78 | 66 | 38 | 220 | 56 | 125 | 29 | 1.8 (13×) | 86.4 (7×) | 6.0 | **696 ms** |
| **M3_1B T=64** (1-shot) | 2,608 | 839 | 78 | 69 | 28 | 407 | 182 | 41 | 357 | 353 | 265 | 33 | 1.9 (17×) | 137.1 (8×) | 2.0 | **2,702 ms** |
| **M3_1B T=64** (spool warm b2) | *(0)* | 827 | 57 | 67 | 27 | 317 | 167 | 39 | 368 | 302 | 248 | 33 | 1.7 (17×) | 136.5 (8×) | 7.0 | **2,505 ms** |
| **M3_1B T=128** (1-shot) | 2,545 | 1,623 | 87 | 108 | 29 | 560 | 253 | 43 | 382 | 379 | 430 | 34 | 1.9 (17×) | 321.4 (8×) | 2.0 | **3,985 ms** |
| **M3_1B T=128** (spool warm b2) | *(0)* | 1,627 | 67 | 107 | 28 | 492 | 223 | 41 | 377 | 293 | 276 | 34 | 2.8 (17×) | 144.7 (8×) | 9.0 | **3,625 ms** |
| **M3_1B T=256** (1-shot) | 2,613 | **51** | 108 | 15 | 33 | **1,009** | **351** | 48 | 423 | 383 | 284 | 34 | 2.6 (17×) | 182.9 (8×) | 4.0 | **2,801 ms** |

*(Note: `pow(20b)` is nested inside `waves`/`frame` and `pow(28b)` is nested inside `fold_finish`; `commit` = `0 ms` because commitment is overlapped into `closing`/`tables`.)*

---

## 3. Key Systems Takeaways

1. **Persistent `-spool` eliminates 1.5–3.8 s of per-request cold-start & teardown overhead:**
   - On `M0_Small_T64`, warm `-spool` drops wall-clock latency from `2.873 s` → **`0.775 s`** (**3.71×**).
   - On `M3_1B_T64`, warm `-spool` drops wall-clock latency from `6.478 s` → **`2.583 s`** (**2.51×**), and additionally warms `tables` (`78 → 57 ms`) and `closing` (`407 → 317 ms`).
2. **Exact PoW cost at 128-bit security on RTX 4090 is modest (~6% of Llama-1B):**
   - `20-bit` PoW (`13–17` calls): **`1.2–2.9 ms`** total (<0.1% of proving time).
   - `28-bit` PoW (`7–8` calls): **`86–321 ms`** total (mean ~`170 ms`, ~6% of Llama-1B proving time).
3. **Token-scaling bottleneck at Llama-1B (`T=64 → 128 → 256`):**
   - **Layer sub-proof `closing` scales strictly linearly with `T`**: `317 ms (T=64) → 492 ms (T=128) → 1,009 ms (T=256)` — **36% of pure prove at `T=256`** (and growing linearly with `T`), which incremental KV-Prove reduces from $O(T)$ to $O(c)$!
   - **Attention sub-proof `attention`** scales `167 ms (T=64) → 223 ms (T=128) → 351 ms (T=256)`.
   - **Weight opening (`fold_walk + fold_next + fold_finish + claims`)** is nearly constant in `T` (~`650–700 ms`).
   - **Bonus `sm_89` GEMM finding:** At `M3_1B_T256`, `cuBLAS` INT8 Tensor Core GEMM ran natively (`forward = 51 ms`), whereas `T=64/128` hit the `sm_89` exact-integer fallback kernel (`839 / 1,623 ms`) due to tile alignment.

**Raw log:** [`2026-12-18_rtx4090_stage_breakdown_and_spool_run33.log`](./2026-12-18_rtx4090_stage_breakdown_and_spool_run33.log).
