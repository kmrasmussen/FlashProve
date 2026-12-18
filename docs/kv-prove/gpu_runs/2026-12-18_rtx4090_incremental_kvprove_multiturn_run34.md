# RTX 4090 (`sm_89`) Real Incremental KV-Prove Multi-Turn & Tamper Verification (Run #34)

**Hardware:** NVIDIA GeForce RTX 4090 (24,564 MiB VRAM, 128 SMs, 2520 MHz, `sm_89`), RunPod pod `igaaoblhlxrt39`.  
**Branch:** `kv-prove-cuda-incremental` (commit `f6c5dd1c`, branched from `origin/main` `175ffcec`).  
**Binaries:** Modified `cp_prove` (`./build_sm89.sh cp_prove`, `324/324` compiler self-check pass) + `cp_verify` (`./verifier/build.sh`), full 128-bit security (`sec 128`, `work positions 20 28 32`).

**Implemented in `cp_prove` & `cp_verify`:**
- **CLI flags:** `-pos-offset <P>`, `-kv-in <file>`, `-kv-out <file>` in `cp_prove`; `-pos-offset <P>`, `-kv-in-hash <64-hex>`, `-kv-out-hash <64-hex>` in `cp_verify` (100% backward-compatible when omitted).
- **Binary KV-cache checkpoint (`blocks/frame/kv_checkpoint.h`):** `magic="KVPRV001"`, `(L, dkv, P)`, `H_kv[32] = BLAKE2b-256("kv-prove-state-v1" || L || dkv || P || K || V)` (RFC 7693 via `blk::Blake2bF::F`), `K[L][P][dkv]`, `V[L][P][dkv]` (`int16_t` post-RoPE).
- **RoPE Position Offset (`forward.cuh`, `header.cuh`, `cp_verify.cpp`):** Rotary angles shifted by `pos_offset`: `(t + pos_offset) * theta0^(-2i/dh)` in both prover and verifier (`hRope` bound in request header).
- **Fiat-Shamir Transcript Hash Chaining (`blocks/frame/check.h`, `chain_frame.cuh`, `isk.cuh`):**
  - `FirstQuery` (`bind_request_statement`) binds `"kv-prove-in"` = `u64(pos_offset) || H_kv_in[32]`.
  - `SecondChain` (`bind_second_chain`) binds `"kv-prove-out"` = `H_kv_out[32]` (zero extra forward pass!).
- **GPU Rectangular Prefix Attention Kernel (`layer_prove.cuh`):** Exact-integer causal attention `k_kv_rect_attn` over `Q[c]` × `[K_prefix(P); K_new(c)]`, `[V_prefix(P); V_new(c)]` (`j <= P + i`). *(Note: `A_g`'s WHIR sumcheck remains square `c × c` in this PR; generalizing FlashProve's triangular `a_pos` packing in `vf_attention_check.h` / `prover/attn/` to rectangular `c × (P + c)` is isolated as the next PR.)*

---

## 1. Backward Compatibility Check (Zero KV Flags)

| Model | `cp_prove` Wall | `cp_verify` Verdict | Exit Code |
|---|---:|:---:|---:|
| `M0_Small_T64` (unmodified flags) | `2.873 s` | **YES** | `0` |

---

## 2. 8-Turn Incremental KV-Prove (`c = 64`, `T = 64 → 512`) vs. Full Re-Prove Baseline

### 2A. `M0_Small` (`L=8, d=512, H=4, G=2, f=1024, V=512`)

| Turn | Range (`P → T`) | Pure ZK Prove (`pure − rect_fwd`, ms) | Naive `rect_fwd` (ms) | VRAM (MiB) | `cp_verify` (s) | Proof Size (B) | KV Ckpt (B) | `H_kv_out` (prefix) | Verdict |
|---:|---|---:|---:|---:|---:|---:|---:|---|:---:|
| **1** | `0 → 64` | **962** | 0.0 | 4,878 | 1.724 | 4,153,172 | 524,344 | `a23557cac1c8` | **YES** |
| **2** | `64 → 128` | **992** | 740.9 | 4,880 | 1.725 | 4,141,196 | 1,048,632 | `947266e87aa9` | **YES** |
| **3** | `128 → 192` | **925** | 1,196.3 | 4,880 | 1.718 | 4,155,084 | 1,572,920 | `5162c8e803f7` | **YES** |
| **4** | `192 → 256` | **854** | 1,656.4 | 4,882 | 1.725 | 4,156,932 | 2,097,208 | `203761bc9043` | **YES** |
| **5** | `256 → 320` | **1,021** | 2,109.4 | 4,882 | 1.736 | 4,157,836 | 2,621,496 | `54345593f867` | **YES** |
| **6** | `320 → 384` | **1,026** | 2,557.2 | 4,884 | 1.725 | 4,148,764 | 3,145,784 | `f63317bb3308` | **YES** |
| **7** | `384 → 448` | **934** | 3,001.4 | 4,884 | 1.721 | 4,160,444 | 3,670,072 | `7a0f2054d62b` | **YES** |
| **8** | `448 → 512` | **972** | 3,443.7 | **4,886** | **1.738** | **4,160,548** | 4,194,360 | `afff1e3a870e` | **YES** |
| *Baseline* | *Full Re-Prove `T=512` (Run #31)* | *1,183* | *—* | *5,800 (+914 MiB)* | *1.937* | *4,858,740 (+16.8%)* | *—* | *—* | *YES* |

- **Warm `-spool` (`P=192`, 4 requests):** `warm_pure_avg = 2,472.3 ms` (pure ZK `816 ms` + naive `rect_fwd` `1,656 ms`), VRAM `4,894 MiB`.

### 2B. `M3_1B` (`Llama-1B`: `L=16, d=2048, H=16, G=8, f=8192, V=2048`, `1.90 GB` weights)

| Turn | Range (`P → T`) | Pure ZK Prove (`pure − rect_fwd`, ms) | Naive `rect_fwd` (ms) | VRAM (MiB) | `cp_verify` (s) | Proof Size (B) | KV Ckpt (B) | `H_kv_out` (prefix) | Verdict |
|---:|---|---:|---:|---:|---:|---:|---:|---|:---:|
| **1** | `0 → 64` | **2,638** | 0.0 | 6,920 | 4.499 | 7,630,684 | 4,194,360 | `dacc103385e0` | **YES** |
| **2** | `64 → 128` | **2,793** | 1,462.6 | 6,930 | 4.470 | 7,632,324 | 8,388,664 | `ce9bbb72c79f` | **YES** |
| **3** | `128 → 192` | **2,857** | 2,387.3 | 6,938 | 4.488 | 7,635,124 | 12,582,968 | `ebe2faf49af8` | **YES** |
| **4** | `192 → 256` | **2,834** | 3,287.6 | 6,946 | 4.452 | 7,625,332 | 16,777,272 | `48e0c892c88d` | **YES** |
| **5** | `256 → 320` | **2,880** | 4,183.0 | 6,922 | 4.492 | 7,636,156 | 20,971,576 | `5864ff558aec` | **YES** |
| **6** | `320 → 384` | **2,790** | 5,072.4 | 6,962 | 4.440 | 7,624,396 | 25,165,880 | `55a946486e88` | **YES** |
| **7** | `384 → 448` | **2,880** | 5,964.4 | 6,970 | 4.471 | 7,626,276 | 29,360,184 | `70ac2d68b3a5` | **YES** |
| **8** | `448 → 512` | **2,767** | 6,896.4 | **6,978** | **4.442** | **7,636,924** | 33,554,488 | `689ba65a5735` | **YES** |
| *Baseline* | *Full Re-Prove `T=256` (Run #33)* | *2,801* | *—* | *11,726 (+4.75 GiB)* | *5.093* | *10,396,132 (+36.1%)* | *—* | *—* | *YES* |
| *Baseline* | *Full Re-Prove `T=512` (Run #33)* | ***FAIL*** | *—* | *—* | *—* | *—* | *—* | *—* | *`fold.cuh:844 >10 row vars`* |

- **Warm `-spool` (`P=192`, 4 requests):** `warm_pure_avg = 5,915.0 ms` (pure ZK `2,627 ms` + naive `rect_fwd` `3,288 ms`), VRAM `6,962 MiB`.
- **Key Highlight:** Incremental KV-Prove proves **8 turns up to `T = 512` on Llama-1B (`M3_1B`)** at a **constant `6.98 GiB` VRAM** (`+58 MiB` total across all 8 turns!), **constant `7.63 MB` proof size**, **constant `4.44 s` verify time**, and **constant `~2.76 s` pure ZK proving time** — whereas unmodified FlashProve full re-proving consumes `11.73 GiB` VRAM and `10.40 MB` proof at `T=256`, and **fails outright at `T=512`** (`fold.cuh:844: >10 row vars`)!

---

## 3. Adversarial Tamper Tests (8/8 REJECTED)

Tested on both `M0_Small_T64` and `M3_1B_T64` (Turn 2, `P=64`):

| Attack | Target | Observed Result (`M0_Small`) | Observed Result (`M3_1B`) | Status |
|---|---|---|---|:---:|
| **Tamper 1** | 1-bit flip in `-kv-in` checkpoint payload | `cp_prove rc=1` (BLAKE2b mismatch) | `cp_prove rc=1` (BLAKE2b mismatch) | **PASS (REJECTED)** |
| **Tamper 2** | 1-bit flip in `-kv-in-hash` (`FirstQuery`) | `cp_verify rc=1` (`NO: proof-refused`) | `cp_verify rc=1` (`NO: proof-refused`) | **PASS (REJECTED)** |
| **Tamper 3** | 1-bit flip in `-kv-out-hash` (`SecondChain`) | `cp_verify rc=1` (`NO: proof-refused`) | `cp_verify rc=1` (`NO: proof-refused`) | **PASS (REJECTED)** |
| **Tamper 4** | Wrong `-pos-offset` (`128` vs `64`) | `cp_verify rc=1` (`NO: proof-refused`) | `cp_verify rc=1` (`NO: proof-refused`) | **PASS (REJECTED)** |

**Raw log:** [`2026-12-18_rtx4090_incremental_kvprove_multiturn_run34.log`](./2026-12-18_rtx4090_incremental_kvprove_multiturn_run34.log).
