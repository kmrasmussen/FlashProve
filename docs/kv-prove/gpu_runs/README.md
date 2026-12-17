# GPU Silicon Experiment Archive

Permanent archive of all raw GPU benchmark logs, hardware specs, and structured analyses so zero empirical silicon data is ever lost.

## Run Index

| Date | GPU / Arch / CUDA | Experiment | Raw Log | Key Findings |
|---|---|---|---|---|
| 2026-12-17 | NVIDIA L4 (`sm_89`, 58 SMs, 24 GB, Driver/CUDA 13.2) | Exp 1: CUDA Green Contexts Overlap (`bench_green_ctx_overlap.cu`, Run #1) | [2026-12-17_l4_exp1_green_ctx_run1.log](2026-12-17_l4_exp1_green_ctx_run1.log) | **Naive Dual Streams starved prover (`eta_prv = 0.040x`)**; **Green Contexts 25/75 rescued prover to `eta_prv = 0.770x` (106% linear SM scaling!)**, cut Post-Answer Wait `47.8 -> 9.6 ms` (5x), **BUT** `alpha_dec = 3.903x` (~`58/16 = 3.625x`, linear with SM count) → `Eff = 1.026x` (`[FALSIFIED]` vs. pre-registered `1.20x` / `Eff >= 1.35x`). Needs isolated-SM control run to separate kernel SM-scaling vs. DRAM contention. |
| 2026-12-17 | NVIDIA L4 (`sm_89`, 58 SMs, CUDA 13.2) | Exp 1 Control: Pure BW (`260.6 GB/s`, 16 SMs) + Pure Goldilocks ALU (42 SMs) | [2026-12-17_l4_exp1_pure_bw_vs_alu_control.log](2026-12-17_l4_exp1_pure_bw_vs_alu_control.log) | **`alpha_dec = 1.017x` (256.3 GB/s!), `eta_prv = 0.783x`, `Eff = 1.766x` (+76.6% free GPU throughput!)** — proves Green Contexts achieves near-ideal overlap whenever Prover is ALU-bound. |
| 2026-12-17 | NVIDIA L4 (`sm_89`, 58 SMs, CUDA 13.2) | Exp 1 Run #2: Bandwidth-Bound Decode (`258.3 GB/s`) + Real FlashProve RS NTT + BLAKE2b | [2026-12-17_l4_exp1_vllm_bw_run2.log](2026-12-17_l4_exp1_vllm_bw_run2.log) | Naive Dual Streams starves prover (`eta = 0.051x`); **GreenCtx 25/75 + `__ldcs`** rescues prover **13.7x** (`eta = 0.699x`), cuts Wait **5x** (`47.3 -> 9.5 ms`), **`Eff = 1.118x`** (+11.8%). Why `1.118x` vs `1.766x`: L4's low 260 GB/s DRAM (`115 ops/byte`) makes FlashProve RS NTT DRAM-bound, whereas H100 (`20 ops/byte`, 3,350 GB/s) keeps RS NTT 3x ALU-bound! |
