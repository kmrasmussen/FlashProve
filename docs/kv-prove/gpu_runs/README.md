# GPU Silicon Experiment Archive

Permanent archive of all raw GPU benchmark logs, hardware specs, and structured analyses so zero empirical silicon data is ever lost.

## Run Index

| Date | GPU / Arch / CUDA | Experiment | Raw Log | Key Findings |
|---|---|---|---|---|
| 2026-12-17 | NVIDIA L4 (`sm_89`, 58 SMs, 24 GB, Driver/CUDA 13.2) | Exp 1: CUDA Green Contexts Overlap (`bench_green_ctx_overlap.cu`, Run #1) | [2026-12-17_l4_exp1_green_ctx_run1.log](2026-12-17_l4_exp1_green_ctx_run1.log) | **Naive Dual Streams starved prover (`eta_prv = 0.040x`)**; **Green Contexts 25/75 rescued prover to `eta_prv = 0.770x` (106% linear SM scaling!)**, cut Post-Answer Wait `47.8 -> 9.6 ms` (5x), **BUT** `alpha_dec = 3.903x` (~`58/16 = 3.625x`, linear with SM count) → `Eff = 1.026x` (`[FALSIFIED]` vs. pre-registered `1.20x` / `Eff >= 1.35x`). Needs isolated-SM control run to separate kernel SM-scaling vs. DRAM contention. |
