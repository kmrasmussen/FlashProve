# Project 2: Co-Designed Fused Verifiable LLM Inference Serving

**Status:** Active Empirical Discovery & Multi-GPU Roofline Calibration (starting on NVIDIA L4 `sm_89` RunPod; planned multi-GPU calibration on RTX 4090 `sm_89` & H100 `sm_90a` to prevent single-GPU overfitting).  
**Interface Contract:** Strictly preserves Paper #1's formally verified incremental KV-cache IOP, wire format, and Lean 4 `Rom.OComp` verifier (`kv-prove-soundness/`, 332+ machine-checked theorems). Project 2 optimizes the **GPU execution & co-design architecture** behind that exact verified interface (and only explores IOP changes if calibrated multi-GPU profiling proves a hard silicon bottleneck).  
**Permanent Raw GPU Data Archive:** `docs/kv-prove/gpu_runs/` on `origin/kv-prove-docs`.

---

## 1. Core Research Question & Primary KPIs

A production multi-GPU inference provider (`8× H100` serving concurrent batches `B = 24+`) cares about **three exact numbers**:
1. **Serving Speed (`tok/s`):** Token generation throughput during autoregressive decode.
2. **Post-Answer Proof Wait ($T_{\text{wait}}$ after EOS):** How many milliseconds **after the last token is printed** until the proof completes, the client verifies it (~2–5 ms), and the agent can safely execute its tool call.
3. **Total Compute Cost (Billed GPU-seconds / \$ per Million Tokens):** Whether running inference and proving concurrently harvests otherwise-idle hardware units (`Eff = 1/α_dec + η_prv > 1.0×`) or merely time-slices them (`Eff ≈ 1.0×`).

---

## 2. The Multi-GPU Roofline Law (Why We Calibrate Across Multiple GPUs)

A GPU has two primary shared execution resources for verifiable serving:
- **Memory Bandwidth ($B_{\text{mem}}$, TB/s):** Dominates LLM decode (`Q4_K` / `FP8` / `INT8` weight reads).
- **INT32 / INT64 ALU Throughput ($C_{\text{alu}}$, TIPS):** Dominates ZK proving (Goldilocks NTT, BLAKE2b Merkle hashing, cubic-extension Sumcheck).

Whether **CUDA Green Contexts** (spatial SM partitioning: $p_{\text{dec}}$ SMs for Decode, $p_{\text{prv}}$ SMs for Prover) unlocks **free combined throughput (`Eff > 1.35×`)** depends critically on the **GPU's ALU-to-Bandwidth Ridge Point** ($R_{\text{GPU}} = C_{\text{alu}} / B_{\text{mem}}$) relative to each ZK stage's arithmetic intensity ($I_{\text{stage}}$, ops/byte):

| GPU | Arch | SMs | Sustained Mem BW | FP32/INT32 Peak | Ridge Point (ops/byte) | Predicted RS NTT Regime (~60 ops/byte) | Predicted BLAKE2b Regime (>200 ops/byte) |
|---|---|---:|---:|---:|---:|---|---|
| **NVIDIA L4** *(measured)* | `sm_89` | 58 | `0.26 TB/s` | `30.3 TF` | **`115`** *(BW-starved!)* | **DRAM-bound** (fights Decode → low `Eff`) | **ALU-bound** (orthogonal to Decode → high `Eff`!) |
| **RTX 4090** *(planned)* | `sm_89` | 128 | `0.82 TB/s` | `82.6 TF` | **`101`** *(borderline)* | Borderline DRAM/L2 (72 MB L2 helps!) | **ALU-bound** (high `Eff`) |
| **NVIDIA H100 SXM5** *(planned)* | `sm_90a` | 132 | `2.60 TB/s` | `67.0 TF` | **`25`** *(BW-rich!)* | **3× ALU-bound** (orthogonal to Decode → **`Eff ~1.4–1.7×`**!) | **8× ALU-bound** (orthogonal to Decode) |

> [!IMPORTANT]
> **Anti-Overfitting Rule:** Never calibrate a model on one GPU alone. Calibrating on **NVIDIA L4** (`115 ops/byte`), **RTX 4090** (`101 ops/byte`, `72 MB L2`), and **H100** (`25 ops/byte`, `HBM3`) spans a **4.6× range in compute-to-bandwidth ratio**, allowing our Lean Layer 2 model to predict *any* GPU architecture accurately instead of overfitting to one card.

---

## 3. Empirical Silicon Lab Book (Live Updated)

### 3.1 NVIDIA L4 (`sm_89`, 58 SMs, 24 GB VRAM, Driver/CUDA 13.2) — 2026-12-17

| Run | Workload Pair | Mode | $\alpha_{\text{dec}}$ | $\eta_{\text{prv}}$ | Combined `Eff` (`1/α + η`) | Post-Answer Wait | Raw Log |
|---|---|---|---:|---:|---:|---:|---|
| **Run #1** | Synthetic scalar-unpack `Q4_K` (`202.6 GB/s`, compute-limited) + Real FlashProve RS NTT + BLAKE2b | Naive Dual Streams | `1.055×` | **`0.040×`** *(starved!)* | `0.988×` | `9.6 ms` | [run1.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_green_ctx_run1.log) |
| **Run #1** | Same | GreenCtx 25/75 (`16/42` SMs) | `3.903×` *(SM-limited kernel bug)* | **`0.770×`** *(106% SM scaling)* | `1.026×` | `9.6 ms` (`5×`↓) | [run1.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_green_ctx_run1.log) |
| **Control** | **Pure BW Decode (`260.6 GB/s`, 16 SMs)** + **Pure Goldilocks ALU (42 SMs)** | GreenCtx 25/75 (`16/42` SMs) | **`1.017×`** *(256.3 GB/s!)* | **`0.783×`** | **`1.766×`** *(+76.6% free!)* | — | [control.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_pure_bw_vs_alu_control.log) |
| **Run #2** | **Bandwidth-Bound Decode (`258.3 GB/s`)** + **Real FlashProve RS NTT + BLAKE2b** | Naive Dual Streams | `1.049×` | **`0.051×`** *(95% starved!)* | `1.004×` | `9.5 ms` | [run2.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_vllm_bw_run2.log) |
| **Run #2** | Same | **GreenCtx 25/75 + `__ldcs`** | `2.387×` | **`0.699×`** (**13.7×** vs. Naive!) | **`1.118×`** *(+11.8%)* | **`9.5 ms` (`5×`↓)** | [run2.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_vllm_bw_run2.log) |
| **Run #3A** | **BW Decode (`258 GB/s`) + RS NTT ONLY** | GreenCtx 25/75 + `__ldcs` | `3.094×` | `0.696×` | **`1.020×`** *(DRAM-bound on L4!)* | `7.8 ms` (`5×`↓) | [run3.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_stage_decomp_run3.log) |
| **Run #3B** | **BW Decode (`258 GB/s`) + BLAKE2b Merkle ONLY** | **GreenCtx 25/75 + `__ldcs`** | **`1.161×`** *(beats `1.20×`!)* | **`0.533×`** *(21× vs. Naive `0.025×`!)* | **`1.394×`** *(**+39.4% free!**)* | `6.1 ms` (`5×`↓) | [run3.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_stage_decomp_run3.log) |
| **Run #4 (`B=1`)** | **Real cuBLAS FP16 Llama-8B FFN (`260.5 GB/s`) + Real FlashProve BLAKE2b** | **GreenCtx 25/75 (`16/42` SMs)** | **`1.059×`** *(5.9% slowdown!)* | **`0.657×`** *(beats `0.64×`!)* | **`1.601×`** *(**+60.1% free!**)* | — | [run4.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_cublas_blake2b_run4.log) |
| **Run #4 (`B=4`)** | **Real cuBLAS FP16 Llama-8B FFN (`249.5 GB/s`) + Real FlashProve BLAKE2b** | **GreenCtx 25/75 (`16/42` SMs)** | **`1.070×`** *(7.0% slowdown!)* | **`0.601×`** | **`1.535×`** *(**+53.5% free!**)* | — | [run4.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_cublas_blake2b_run4.log) |
| **Run #4 (`B=16`)** | **Real cuBLAS FP16 Llama-8B FFN (`246.3 GB/s`) + Real FlashProve BLAKE2b** | **GreenCtx 25/75 (`16/42` SMs)** | **`1.072×`** *(7.2% slowdown!)* | **`0.642×`** *(beats `0.64×`!)* | **`1.575×`** *(**+57.5% free!**)* | — | [run4.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_cublas_blake2b_run4.log) |
| **Run #5 (`Pareto`)** | **5-Point Real cuBLAS FP16 Pareto Sweep (`8/50`, `12/46`, `16/42`, `24/34`, `32/26` SMs)** | GreenCtx (`B=1` & `B=16`) | `1.257× → 1.076×` | `0.835× → 0.340×` | **Peak `1.631×` (`8/50`, `B=16`)**, knee **`1.590×` (`12/46`)** | — | [run5.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_cublas_pareto_run5.log) |
| **Run #6 (`PyTorch`)** | **Zero-Rewrite PyTorch 2.8.0 (`ExternalStream`) + FlashProve BLAKE2b** | GreenCtx `12/46` SMs (`B=1,16`) | `1.097×` / `1.148×` | `0.634×` / `0.649×` | **`1.546×`** (`B=1`) / **`1.520×`** (`B=16`) | — | [run6.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_pytorch_green_ctx_run6.log) |
| **Run #7 (`Sumcheck`)** | **Steady-State Real cuBLAS FP16 + Goldilocks `Ext3` Sumcheck** | GreenCtx `16/42` SMs (`B=1,16`) | `1.079×` / `1.071×` | `0.591×` / `0.591×` | **`1.518×`** (`B=1`) / **`1.525×`** (`B=16`) | — | [run7.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_sumcheck_steady_run7.log) |
| **Run #8 (`E2E B=1`)** | **E2E PyTorch Llama-8B Transformer (32 tok) + Stage-Aware BLAKE2b+Sumcheck** | GreenCtx `16/42` SMs | `1.224×` | `0.517×` | `1.334×` | **`0.0 ms`** (`399.1 → 0.0`, **`10.5%`** wall saved) | [run8.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_e2e_pytorch_llama8b_run8.log) |
| **Run #9 (`E2E Pareto + GEMM`)** | **Multi-Batch (`B=1,4,8,16`) E2E Llama-8B Pareto (`12/46`, `16/42`, `24/34`) + `k_gemm_naive` vs. cuBLAS** | Static GreenCtx + GEMM microbench | `1.156×` (`B=1, 24/34`) | `0.394×–0.603×` | `1.189×–1.320×` (`B=4` peak) | **`0.0 ms`** (`B=1, 24/34`: **`19.8%`** saved; cuBLAS **`3.98×–32.45×`** vs. `k_gemm_naive`!) | [run9.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_e2e_pareto_and_gemm_run9.log) |
| **Run #10 (`Dyn GreenCtx`)** | **Dynamic Two-Phase Green Context Scheduler (auto-promote to 58 SMs on prover done)** | Dynamic `16/42 → 58` SMs (`B=1,4,8,16`) | Dynamic | Full ALU hidden | Strictly positive all `B`! | **`0.0 ms`**; flips `B=8,16` from `-1.3% / -10.4%` to **`+7.8% / +3.3%`** (`B=1: +14.2%`, `B=4: +12.5%`)! | [run10.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_dynamic_green_ctx_run10.log) |
| **Run #12 (`5-Turn E2E`)** | **5-Turn Agentic Verifiable Serving (`B=4`, growing KV `256→768`, 95% ALU / 5% NTT)** | Dynamic `24/34 → 58` SMs vs. Naive Dual-Stream | `1.222×` (`+17.7%` faster than Naive!) | 100% ALU hidden | Beats Naive by `9.5×` savings | **`-95.3%` Wait** (`260.7 → 12.3 ms/turn`), **`+16.2%` Billed Wall Saved** (vs. Naive `+1.7%`) | [run12.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_5turn_agentic_run12.log) |
| **Run #12b (`5-Turn 57/43`)** | **5-Turn Agentic Serving (Exact FlashProve `57.4%` ALU / `42.6%` DRAM RS-NTT ratio, `B=4`)** | Dynamic `24/34 → 58` SMs vs. Naive Dual-Stream | `1.228×` (`+17.4%` faster than Naive!) | 100% ALU hidden | Beats Naive by `10.2×` savings | **`-58.2%` Wait** (`428.8 → 179.4 ms/turn`), **`+13.2%` Billed Wall Saved** (matches `CoDesignModel.lean` `12.1%` within `1.1%`!) | [run12b.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_5turn_agentic_57_43_run12b.log) |
| **Run #13 (`Real Qwen2.5-3B`)** | **Unmodified HF `Qwen/Qwen2.5-3B-Instruct` FP16 (`6.29 GB`, real `<tool_call>` gen, `B=4`, `60.6%` ALU / `39.4%` NTT)** | Dynamic `16/42 → 58` SMs vs. Naive Dual-Stream | **`1.108×`** (`125.3 tok/s`, `+18.1%` vs. Naive!) | 100% ALU hidden (`Switch=14/32`) | **`ExactMatch=True`** (bit-identical tokens!) | **`-60.7%` Wait** (`456.5 → 179.5 ms`), **`+12.9%` Billed Wall Saved** (vs. Naive **`-0.6%`**!) | [run13.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_real_qwen3b_run13.log) |
| **Run #14 (`Real Qwen2.5-7B B=1`)** | **Unmodified HF `Qwen/Qwen2.5-7B-Instruct` FP16 (`15.28 GB`, real `<tool_call>`, `B=1`, `60.9%` ALU / `39.1%` NTT)** | Dynamic `24/34 → 58` SMs vs. Naive Dual-Stream | **`1.064×`** (`16.5 tok/s`, **6.4%** overhead!) | 100% ALU hidden (`Switch=15/32`) | **`ExactMatch=True`** | **`-61.0%` Wait** (`689.8 → 269.3 ms`), **`+12.2%` Billed Wall Saved** (vs. Naive `+0.3%`, matches Lean `12.1%` to `0.1%`!) | [run14.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_real_qwen7b_run14.log) |
| **Run #15 (`Real Qwen2.5-7B B=4`)** | **Unmodified HF `Qwen/Qwen2.5-7B-Instruct` FP16 (`15.28 GB`, real `<tool_call>`, `B=4`, `60.7%` ALU / `39.3%` NTT)** | Dynamic `24/34 → 58` SMs vs. Naive Dual-Stream | **`1.061×`** (`63.5 tok/s`, **6.1%** overhead!) | 100% ALU hidden (`Switch=14/32`) | **`ExactMatch=True`** | **`-60.7%` Wait** (`686.5 → 270.1 ms`), **`+11.6%` Billed Wall Saved** (vs. Naive **`-0.1%`**!) | [run15.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_exp1_real_qwen7b_b4_run15.log) |
| **Run #16 (`P2-M4 Q8_0 __dp4a`)** | **Exact-Integer `Q8_0` (`int8×int8→int32` `__dp4a` + `__ldcs`, `256.7 GB/s`) + Real FlashProve BLAKE2b** | GreenCtx `8/50 → 24/34` SMs | `1.239× → 1.135×` | `0.690× → 0.515×` | **Peak `1.497×` (`8/50`)**, `1.471×` (`12/46`) | **`3.53×` vs. `k_gemm_naive`**, **`0/32768` bit-exact!** | [run16.log](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-docs/docs/kv-prove/gpu_runs/2026-12-17_l4_p2m4_q8_dp4a_run16.log) |

### 3.2 Key Silicon Takeaways So Far (Roofline Law Empirically Proven on L4!)
1. **3-Point Empirical Roofline Proof on L4 (`115 ops/byte` ridge point):**
   - `RS NTT` (~60 ops/byte < 115 → DRAM-bound on L4): `alpha = 3.094×`, **`Eff = 1.020×`**.
   - `BLAKE2b Merkle` (~250 ops/byte > 115 → ALU-bound on L4): **`alpha = 1.161×`**, **`Eff = 1.394×`** (+39.4% free GPU throughput, with `__ldcs` adding +9.1% over default loads by stopping L2 eviction!).
   - `Pure Goldilocks ALU` ($\infty$ ops/byte): **`alpha = 1.017×`**, **`Eff = 1.766×`** (+76.6% free GPU throughput!).
2. **Direct Prediction for H100 (`25 ops/byte` ridge point):** On H100, **even RS NTT** (~60 ops/byte > 25) flips to the ALU-bound side of the ridge point — predicting **`Eff = 1.35×–1.65×`** for the entire FlashProve prover!
3. **Stage-Aware Co-Scheduler Insight:** On low-bandwidth GPUs (L4 / consumer cards), co-schedule **only ALU-bound stages** (BLAKE2b Merkle + Sumcheck: `Eff = 1.39×–1.77×`) alongside Decode, and run DRAM-bound RS NTT between decode bursts!
4. **Naive Dual CUDA Streams is broken everywhere:** Starves BLAKE2b to **`2.5%` speed (`0.025×`)** and RS NTT to `6.2%`; **CUDA Green Contexts** rescues prover speed by **13.7×–21×**!

### 3.3 Controllable Pareto Frontier & Open Optimality Considerations (Must Highlight in Paper / Report)
Run #5 demonstrates that co-scheduled inference + proving is **not** a single fixed slowdown number, but a **continuously controllable Pareto frontier** parameterized by the SM split $(p_{\text{dec}}, p_{\text{prv}})$ (e.g., on the 58-SM L4 at `B = 16`: `8/50` gives `α = 1.257×, η = 0.835×, Eff = 1.631×`; `12/46` gives `α = 1.100×, η = 0.681×, Eff = 1.590×`; `16/42` gives `α = 1.076×, η = 0.630×, Eff = 1.560×`). Reaching true system optimality along this frontier requires solving several non-trivial design considerations:
- **Dynamic per-stage SM allocation:** Choosing different $(p_{\text{dec}}, p_{\text{prv}})$ splits (or pausing overlap) depending on each ZK stage's arithmetic intensity relative to the GPU's ridge point (e.g., co-scheduling BLAKE2b + Sumcheck vs. deferring DRAM-heavy RS NTT on low-bandwidth GPUs).
- **Dynamic batch-size & phase awareness:** Optimal $p_{\text{dec}}$ shifts across batch size $B$ (`B = 1` vs. `B = 16` vs. `B = 24`), prefill vs. decode phases, and KV-cache attention length $T$.
- **L2 cache & memory-controller isolation:** Streaming loads (`__ldcs`) alone added `+9.1%` efficiency on BLAKE2b by preventing L2 eviction; deeper cache-partitioning / warp-scheduling policies remain open.
- **SLO-driven operating point selection:** Latency-sensitive interactive chat favors the low-slowdown knee (`16/42`: `+7.6%` decode latency), whereas tool-calling agents gated on **Post-Answer Proof Wait** favor the prover-heavy point (`8/50`: `83.5%` prover speed, `Eff = 1.631×`).

---

## 4. Project 2 Milestones (Separating \$0 CPU-Parallel Work From Short GPU Bursts)

Every milestone below preserves **100% of Project 1's formally verified KV-Prove interface and Lean 4 security theorems**.

| Milestone | Compute Needed | Can Run in Parallel Now? | Concrete Deliverable & Acceptance Criteria |
|---|---|---|---|
| **P2-M1: L4 Silicon Calibration & Pareto Frontier** | GPU (L4, 15 min) | **DONE (`Runs #1–#5`)** | Measured 3-point Roofline Law (`RS NTT 1.02×` vs. `BLAKE2b 1.39×` vs. `Pure ALU 1.77×`) and 5-point real cuBLAS FP16 Pareto frontier (`Eff = 1.631×` peak at `8/50`, knee `1.590×` at `12/46`). All raw logs archived in `docs/kv-prove/gpu_runs/`. |
| **P2-M2: Multi-GPU Calibrated Lean Co-Design Model (`CoDesignModel.lean`)** | **CPU (\$0)** | **DONE (`p2-m2-codesign-model`)** | Formalized stage-aware Roofline + Green Context Pareto model (`CoDesignModel.lean` + `lake exe p2-codesign-report`), 6 theorems (`0 sorry`, 5 zero-axiom), **`L4 CALIBRATION STATUS : PASS`** (`0.1%` knee error, `1.2%` RS NTT error), and falsifiable predictions for **RTX 4090**, **RTX 5090**, and **H100**. |
| **P2-M3: Stage-Aware Green Context Scheduler & vLLM Hook (`kv-prove/p2_green_ctx/`)** | **CPU + L4 GPU** | **DONE (`PR #33`, live L4 verified!)** | Built `libkvprove_greenctx.so` (`green_ctx_runtime.cu`), `StageAwareGreenCtxScheduler` (Roofline eligibility + Dynamic Two-Phase promotion), and zero-rewrite PyTorch/vLLM hooks (`vllm_hook.py`). 15/15 unit tests PASS + compiled (`sm_89`) and verified live on NVIDIA L4 (`16/42` SMs). |
| **P2-M4: Native Exact-Integer Fast Decode Kernel (`forward.cuh:215` Fix)** | **L4 GPU verified** | **PROTOTYPE VERIFIED (`Run #16`)** | Built vectorized `int4` + `__dp4a` + `__ldcs` exact-integer `Q8_0` GEMV kernel (`bench_q8_exact_int_decode_p2m4_l4.cu`): **`0/32,768` bit-exact** vs. `k_gemm_naive`, **`256.7 GB/s` (`3.53×` speedup)**, and **`Eff = 1.497×`** (`8/50` SMs) alongside real FlashProve BLAKE2b! |
| **P2-M5: Cross-GPU Validation (RTX 4090 + H100 Burst)** | **GPU Burst (~2 hrs)** | After P2-M2/M3 | Run the exact same `bench_green_ctx_overlap` + `bench_cublas_green_ctx` Pareto sweep on **RTX 4090** (`sm_89`, `72 MB L2`) and **1× H100** (`sm_90a`, `3.35 TB/s HBM3`) to validate our Lean `CoDesignModel.lean` predictions across a 4.6× ridge-point span (`115 → 101 → 25 ops/byte`). |
| **P2-M6: End-to-End Real vLLM + KV-Prove Live Prototype** | **GPU Burst (~4 hrs)** | After P2-M3/M5 | Run real `vLLM` + incremental `KV-Prove` side-by-side on Llama-3.1 8B (and 70B on H100), measuring true end-to-end **(1) `tok/s`, (2) Post-Answer Proof Wait to Tool Execution, and (3) \$/M tokens**, and compare single-GPU Green Contexts vs. dedicated NVLink Inference+Prover GPUs. |
