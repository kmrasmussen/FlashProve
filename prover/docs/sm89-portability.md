# Ada Lovelace (`sm_89`) Portability (`-DFP_COMPACT_SMEM_96K`)

This document specifies the compile-time portability profile `-DFP_COMPACT_SMEM_96K` that enables `cp_commit`, `cp_prove`, and `cp_verify` to run natively end-to-end on **Ada Lovelace (`sm_89`)** GPUs — such as the **NVIDIA L4 (24 GiB)** and **RTX 4090 (24 GiB)** — without modifying a single byte of the proof format, commitment IDs, Lean verifier, or default Hopper (`sm_90a`) build.

## Why Ada Lovelace Needs a Compact Profile

| Hardware Limit | Hopper (`sm_90a`, H100) | Ada Lovelace (`sm_89`, L4 / 4090) |
| --- | --- | --- |
| Max dynamic SMEM per block | 227 KiB (232,448 B) | **99 KiB (101,376 B)** |
| Max threads per SM | 2,048 | **1,536** |
| Typical VRAM | 80 GiB | **24 GiB** |
| `cublasLtMatmul` int8 TN edge shapes | Supported | Returns `CUBLAS_STATUS_NOT_SUPPORTED` for some shapes |

When `FP_COMPACT_SMEM_96K` is **not** defined, zero lines of code change and the H100 (`sm_90a`) binary is identical. When `FP_COMPACT_SMEM_96K` **is** defined, every dynamic shared-memory opt-in (`cudaFuncAttributeMaxDynamicSharedMemorySize`) in `prover/` is strictly bounded by **≤ 96 KiB (98,304 B)** (leaving ≥ 3 KiB headroom below Ada's 99 KiB hardware ceiling).

## Building for `sm_89`

Use the wrapper script `prover/build_sm89.sh`, which leaves `prover/build.sh` untouched:

```bash
# 1. Build the CPU verifier first (unchanged)
./verifier/build.sh

# 2. Build cp_prove, cp_commit, and make_model for sm_89 into prover/build-sm89/
./prover/build_sm89.sh tests
```

## Complete Audit of Dynamic SMEM Sites in `prover/`

Every `cudaFuncAttributeMaxDynamicSharedMemorySize` call in `prover/` has been audited and bounded under `FP_COMPACT_SMEM_96K`:

| File & Site | Kernel(s) | Default H100 (`sm_90a`) SMEM | Compact `sm_89` (`FP_COMPACT_SMEM_96K`) SMEM | Strategy |
| --- | --- | --- | --- | --- |
| `prover/engine/fold.cuh:1406` | `k_fold_combine_bytes` | 100 KiB (102,400 B) | **96 KiB (98,304 B)** | Cap `FOLD_BYTES_MAX_ROOM` to 96 KiB; larger folds fall back cleanly |
| `prover/engine/tiled.cuh:372` | `k_tiled_multiply` | 108 KiB (110,592 B, 3 stages) | **72 KiB (73,728 B, 2 stages)** | Reduce pipeline depth `TILED_STAGES` from 3 to 2 |
| `prover/hash_commitment/hf_range_windows.cuh:513-515` | `k_count`, `k_count_places<T/F>` | 128 KiB (`COUNT_BITS=15`) | **64 KiB (`COUNT_BITS=14`)** | Halve histogram window from 2^15 to 2^14 `u32` bins |
| `prover/hiding/count_keys16.cuh:95` | `k_count_keys16` | 128 KiB (2 passes × 32,768 bins) | **64 KiB (4 passes × 16,384 bins)** | 4-pass 16,384-bin histogram instead of 2-pass 32,768-bin |
| `prover/hiding/forest_table.cuh:482` | `h_idk<1>` | 128 KiB (`k == 15` uses `h_idk<1>`) | **64 KiB (`k >= 15` uses `count_keys16`)** | Route `k = 15` through 64 KiB `count_keys16` with mask `(1u << k) - 1u` |
| `prover/hiding/forest_keys.cuh:361` | `k_build`, `k_digits_*`, `k_fold_*` | 128.25 KiB (`PackedSrc`), 64.25 KiB (`LimbSrc`) | **256 B** (all table kinds) | Read `tab8` / `ctab` via `__ldg` (L1/RO cache) instead of staging 64/128 KiB in SMEM; `Form<PackedSrc>::THREADS = 256` |
| `prover/hiding/forest_fused.cuh:210` | `ff::k_pass` (`Keys`, `Second`) | Up to 197.4 KiB (`PackedSrc`), 133.4 KiB (`LimbSrc`) | **≤ 69.4 KiB (71,040 B)** | Inherits 256 B `Form<S>::shared`; `PASS_MAX_SMEM` capped at 96 KiB |
| `prover/hiding/forest_fused.cuh:498` | `ff::k_stored` | 214.0 KiB (219,136 B, double-buffered `RAW+WEIGHTS+DIGITS`) | **54.0 KiB (55,296 B, single-buffered `DIGITS`)** | Single-buffer digit tiles; load `J.L`, `J.R`, `J.eqlo` via `__ldg` |
| `prover/hiding/forest_fused_first.cuh:215` | `ff::k_first_range` | 94.375 KiB (96,640 B) | **94.375 KiB (96,640 B)** | Already strictly ≤ 96 KiB (0 B static SMEM); guarded by `static_assert` |
| `prover/hiding/forest_fused_folds.cuh:405` | `k_fold_values`, `k_fold64_values` | 188.75 KiB (`PackedSrc`), 124.75 KiB (`LimbSrc`) | **48.75 KiB dynamic (60.75 KiB w/ static)** | Inherits 256 B `Form<S>::shared`; guarded by `static_assert` |
| `prover/hiding/forest_fused_second.cuh:274` | `ff::k_second_range` | 162.0 KiB (165,888 B, double-buffered) | **81.0 KiB (82,944 B, single-buffered)** | Single-buffer `PAIR + 8 * NEAR`; synchronous tile loop |
| `prover/hiding/tails.cuh:363` | `k_tails` | ~52.8 KiB (`sizeof(ShT)`) | **~52.8 KiB (`sizeof(ShT)`)** | Already strictly ≤ 96 KiB (0 B static SMEM); guarded by `static_assert` |
| `prover/weights_blocks/experts_in_one_launch.cuh:373` | `pk::k_grouped_blocks` | > 99 KiB (Hopper fused MoE Q4_K/Q5_K) | **Disabled (`pk_fits = false`)** | Falls back cleanly to standard exact decode + GEMM |

## Non-SMEM Portability Guards Under `FP_COMPACT_SMEM_96K`

- **24 GiB VRAM ceiling** (`prover/hash_commitment/hf_commit_once.cuh:308`, `prover/prover/base.cuh:278`, `prover/prover/forward.cuh:222`): Lowers `HF_ONCE_ENGINE_ROOM` and workspace reservations so 24 GiB GPUs (L4 / RTX 4090) stay comfortably within VRAM.
- **Exact-integer int8 GEMM fallback** (`prover/common/blas.h:123,146`): When `cublasLtMatmul` returns `CUBLAS_STATUS_NOT_SUPPORTED` on `sm_89` for certain matrix shapes, falls back to an exact-integer CUDA kernel computing the identical `int32` inner products.

## Why Proof Bytes Are Bit-for-Bit Identical

1. **Exact arithmetic everywhere**: Every field operation in $\mathbb{F}_{p^3}$ ($p = 2^{64} - 2^{32} + 1$) and every int8/u8 tensor-core matrix multiply (`mma.sync.aligned.m16n8k32`) accumulates exact integers without rounding or overflow.
2. **Read-only table lookups**: Replacing SMEM staging of `tab8` / `ctab` / `J.L` / `J.R` / `J.eqlo` with `__ldg()` reads the exact same immutable bytes from global memory.
3. **Single-buffering vs. double-buffering**: Removing software-pipelined tile overlap in `k_stored` and `k_second_range` changes only execution scheduling within a thread block; every tile's digits, tensor-core products, and chunk reductions are computed in the exact same order and yield identical `int32` sums and canonical field elements.
4. **Multi-pass histograms**: Splitting `count_keys16` from 2 passes of 32,768 bins into 4 passes of 16,384 bins partitions the same 16-bit key domain into four disjoint ranges and sums into the same `u32` output counts.
5. **Unchanged transcript & verifier**: Fiat-Shamir challenges, sumcheck round polynomials, commitment Merkle roots, and `cp_verify` are completely untouched.
