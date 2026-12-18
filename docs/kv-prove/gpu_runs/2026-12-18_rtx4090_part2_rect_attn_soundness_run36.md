# Run #36: Full End-to-End Rectangular `c × (P + c)` Attention WHIR Sumcheck (`cp_prove` + `cp_verify`, RTX 4090 `sm_89`)

- **Date:** 2026-12-18
- **GPU:** NVIDIA GeForce RTX 4090 (`sm_89`, 128 SMs, 24.5 GB GDDR6X, CUDA 13.2)
- **Code Commit:** `origin/kv-prove-cuda-incremental` `01004104`
- **Raw Log:** [`2026-12-18_rtx4090_part2_rect_attn_soundness_run36.log`](./2026-12-18_rtx4090_part2_rect_attn_soundness_run36.log)

## 1. Architecture Summary

- Generalized FlashProve's attention sub-proof `A_g` (`prover/attn/` + `verifier/src/vf_attention_{shape,check}.h` + `cp_verify.cpp` + `prover/prover/`) from square `T × T` to **rectangular `c × (P + c)`** with **100% cryptographic soundness**, **zero `policy.txt` changes**, and **bit-for-bit invariance at `P = 0`**.
- **Public/Verified Prefix MLE (`K_prefix, V_prefix` bound to `H_kv_in`):** `cp_verify -kv-in ckpt.bin` reads and verifies `BLAKE2b-256(L, dkv, P, K, V) == H_kv_in`, binds `(P, H_kv_in)` into `FirstQuery`, and directly evaluates the multilinear extensions of `K_prefix, V_prefix` at `A_g`'s 3 sumcheck end points (Claim 4 `sFM`, Claim 6 `vpm`, Claim 7 `scd`), while `Q_new, K_new, V_new, O_new` remain WHIR-committed in `qa_g`.
- **cuBLAS INT8 Rectangular Forward:** Replaced the slow scalar `k_kv_rect_attn` loop with native cuBLAS INT8 rectangular attention inside `AOutput` (`attF.init(..., P)`).
- **Deterministic Buddy-Allocator Repacking (`blocks/frame/req_frame.h`):** When `P > 0` resizes `A_g`'s arrays, both `cp_prove` and `cp_verify` deterministically repack only the resized attention groups using the exact `pack_layout.py::lay()` algorithm, preserving a **single weight commitment (`key.bin` + `leaf/0.bin` + `cid`)** across all `P = 0, 64, 128, 192, ...`.

---

## 2. Completeness Results (`c = 64`, 128-bit security `sec 128`)

### 2.1 `M0_Small` (`L=8, d=512, f=1024`, 2 layer groups)

| Case | `P` | `T_kv = P+c` | `waves` (s) | `forward` (ms) | `attention` (ms) | `closing` (ms) | Pure Prove (s) | VRAM (GB) | Proof Size | `cp_verify -j 1` | `cp_verify -j 16` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `m0_compat_P0` (no KV flags) | 0 | 64 | `0.592` | `12` | `82` | `129` | `1.002` | `5.104` | `4,150,740 B` | `1.770 s` | `1.927 s` | **YES** |
| `m0_turn0_P0` | 0 | 64 | `0.582` | `12` | `81` | `131` | `1.074` | `5.104` | `4,157,764 B` | `1.758 s` | `1.956 s` | **YES** |
| `m0_turn1_P64` | 64 | 128 | `0.600` | `12` | `86` | `142` | `0.914` | `5.106` | `4,159,284 B` | `1.767 s` | `1.997 s` | **YES** |
| `m0_turn2_P128` | 128 | 192 | `0.643` | `11` | `87` | `133` | `0.979` | `5.108` | `4,163,684 B` | `1.774 s` | `1.953 s` | **YES** |
| `m0_turn3_P192` | 192 | 256 | `0.610` | `12` | `89` | `148` | `0.925` | `5.108` | `4,166,788 B` | `1.780 s` | `1.976 s` | **YES** |

### 2.2 `Llama-1B` (`M3_1B`, `L=16, d=2048, f=8192`, 4 layer groups)

| Case | `P` | `T_kv = P+c` | `waves` (s) | `forward` (ms) | `attention` (ms) | `closing` (ms) | Pure Prove (s) | VRAM (GB) | Proof Size | `cp_verify -j 1` | `cp_verify -j 16` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `1b_turn0_P0` | 0 | 64 | `1.228` | `42` | `183` | `457` | `1.968` | `7.245` | `7,631,716 B` (`7.28 MiB`) | `4.548 s` | `4.847 s` | **YES** |
| `1b_turn1_P64` | 64 | 128 | `1.236` | `43` | `186` | `464` | `1.960` | `7.255` | `7,681,292 B` (`7.33 MiB`) | `4.648 s` | `5.323 s` | **YES** |
| `1b_turn2_P128` | 128 | 192 | `1.238` | `42` | `197` | `461` | `2.089` | `7.266` | `7,732,372 B` (`7.37 MiB`) | `4.764 s` | `5.013 s` | **YES** |
| `1b_turn3_P192` | 192 | 256 | `1.290` | `44` | `203` | `483` | `2.132` | `7.276` | `7,737,948 B` (`7.38 MiB`) | `4.897 s` | `5.159 s` | **YES** |

*Key takeaway:* Across `P = 0 → 192` (`T_kv = 64 → 256`) on **Llama-1B**, full rectangular `c × (P+c)` attention WHIR sumcheck adds only **`+20 ms` attention** (`183 → 203 ms`), **`+31 MB` VRAM** (`7.25 → 7.28 GB`, vs. `11.74 GB` for monolithic `T=256`), and **`+106 KB` proof size** (`7.28 → 7.38 MiB`, vs. `9.91 MiB` monolithic `T=256`), while keeping `forward` flat at `42–44 ms` via cuBLAS INT8 Tensor Cores.

---

## 3. Adversarial Soundness Suite (`M0_Small`, `P = 64`, `c = 64`)

| # | Attack | Fault Injected | Prover Behavior | `cp_verify` Exit | Exact Verifier Rejection | Result |
|---:|---|---|---|---:|---|:---:|
| 1 | **`KV_TAMPER_PREFIX_K=1`** | Flip 1 bit in `K_prefix[0]` AFTER `H_kv_in` binding | Emits full proof (`rc=0`) | **`1`** | `NO: proof-refused` (`BASE: the masked message in the proof does not satisfy the linear claim`) | **CAUGHT** |
| 2 | **`KV_TAMPER_O_NEW=1`** | Flip 1 bit in `O_new[0]` identically in both `G_g.qa` and `A_g.qa` | Emits full proof (`rc=0`) | **`1`** | `NO: proof-refused` (`BASE: the masked message in the proof does not satisfy the linear claim`) | **CAUGHT** |
| 3 | **Corrupted `ckpt0.bin`** | Flip 1 bit in last byte of `ckpt0.bin` | *(existing honest proof)* | **`1`** | `NO: kv-in-corrupt` (`kv-in BLAKE2b hash mismatch`) | **CAUGHT** |
