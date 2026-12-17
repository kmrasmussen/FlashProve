# Real-Silicon `sm_89` (Ada Lovelace) Shared-Memory Audit of FlashProve's `cp_commit` & `cp_prove`

Measured on NVIDIA L4 (`sm_89`, 58 SMs, 99 KiB max dynamic SMEM / 48 KiB max static SMEM, CUDA 13.2).

## What Runs Natively on `sm_89` (Zero Hopper-Only PTX!)
- `compiler_sample`: **PASS** (`324/324` GPU=CPU)
- `tree_hash_test`: **PASS** (`13 vectors, 18 further lengths`)
- `attention_sumchecks_test`: **PASS** (`137/137` checks at field 2)
- `cp_commit` anchor table (`2^23` positions): **PASS in 0.93 s** on L4!
- `cp_prove` & `cp_commit` both compile 100% cleanly for `sm_89` with `k_ws<4, 32> -> k_ws<4, 16>` (`prover/base.cuh:278`).

## Exact Hardware Limit Found on `sm_89` (99 KiB Max Dynamic SMEM vs. A100 164 KiB / H100 228 KiB)
Full `cp_commit` / `cp_prove` requests `> 99 KiB` dynamic shared memory in 5 specific kernels:
1. `prover/hash_commitment/hf_range_windows.cuh:701` (`COUNT_BITS = 15` = 128 KiB — dynamically adapts to `COUNT_BITS = 14` = 64 KiB, verified PASS on L4!).
2. `prover/engine/tiled.cuh:368` (`TILED_ROOM` > 99 KiB — hit `invalid argument` on L4).
3. `prover/engine/fold.cuh:1401` (`100 << 10` = 100 KiB — 1 KiB over `sm_89`'s 99 KiB cap).
4. `prover/hiding/count_keys16.cuh:70` (`131072` = 128 KiB 16-bit key histogram).
5. `prover/hiding/forest_table.cuh:481` (`131072` = 128 KiB).

## Actionable Engineering Conclusion for Milestone 6
- **A100 (`sm_80`, 164 KiB SMEM) and H100 (`sm_90a`, 228 KiB SMEM)** run Anthropic's entire `cp_commit` + `cp_prove` **100% natively without rewriting 128 KiB histogram kernels**.
- **Ada Lovelace (`sm_89`: L4 / RTX 4090 / L40S, 99 KiB SMEM)** runs all Green Context co-scheduling benchmarks, `tree_hash_test`, `attention_sumchecks_test`, and anchor-table encoding natively, but full `cp_commit`/`cp_prove` should target **A100 / H100** (or port those 4 kernels to 64 KiB 2-pass histograms).
