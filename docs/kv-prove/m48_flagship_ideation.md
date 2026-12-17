# Milestone 4.8 Flagship Optimization Ideation Brief

**Target Baseline:** Stacked `M4.6 + M4.7a + M4.7b` (`ProverConfig.m47bFullZK` + M4.7a re-blinding), **strict every-turn finality** ($k=1$, zero policy relaxation, no extra workload knobs), **100% 3-pillar FlashProve ZK-RS security parity**.  
**Workload Anchor:** §1.5 Living Benchmark Scoreboard (`N = 10, c = 128, q = 128`) across `Llama-3.1 8B (1×H100 B=1)`, `Llama-3.1 70B (1×H100 B=1)`, and `Maverick 400B (8×H100 B=24)`.

---

## 1. Where 100% of Remaining Wall-Clock Time & Proof Bytes Go (`M4.7b` Baseline)

Exact numbers evaluated directly from [CostModel.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m4-7b/kv-prove/KVProve/CostModel.lean) (`evalRooflineSessionCfg`, `evalAblationRow`, `layerTraceElemsPerTokenCfg`):

### A. Wall-Clock Breakdown (Strict Every-Turn, $N=10, c=128$)

| Stage | **8B 1×H100 B=1** (`5.05 s`) | **70B 1×H100 B=1** (`26.82 s`) | **400B 8×H100 B=24** (`1.25 s`) | Hardware Bottleneck |
| :--- | :---: | :---: | :---: | :--- |
| **`rsEncode`** | `1.583 s` (**31.4%**) | `7.749 s` (**28.9%**) | `0.394 s` (**31.5%**) | **Compute** (`rsOps` $\propto$ `trElems`) |
| **`merkleHash`** | `1.460 s` (**28.9%**) | `7.144 s` (**26.6%**) | `0.364 s` (**29.1%**) | **Compute** (`mHashes` $\propto$ `trElems`) |
| **`sumcheck`** | `1.243 s` (**24.6%**) | `6.187 s` (**23.1%**) | `0.296 s` (**23.7%**) | **Compute** (84% `4·aOps`, 16% `8·trElems`) |
| **`weightOpen`** | `0.750 s` (**14.9%**) | `5.700 s` (**21.2%**) | `0.186 s` (**14.9%**) | **Compute** (fixed `C_M` per live turn) |
| **`kvOpen`** | `0.001 s` (**0.0%**) | `0.003 s` (**0.0%**) | `0.007 s` (**0.6%**) | **NVLink sync** (`N·L = 480` barriers on 400B) |
| **`zkExtra`** | `0.010 s` (**0.2%**) | `0.051 s` (**0.2%**) | `0.003 s` (**0.2%**) | Masking overhead |

> **Key Wall-Clock Takeaway:** `rsEncode + merkleHash` is **55.5%–60.6%** of total wall-clock across all three regimes — and **both scale 1:1 with `layerTraceElemsPerToken`**! Meanwhile, `sumcheck` is **84% dominated by causal attention pair-ops `4·aOps`** (which already matches One-Shot's $\Theta(N^2 c^2)$ lower bound), and `weightOpen` is fixed by strict every-turn finality ($\Theta(N)$ openings of `C_M`). Therefore, **the #1 wall-clock lever remaining in the entire protocol is cutting `layerTraceElemsPerToken`**.

### B. Turn Proof Size Breakdown (Turn 10, $N=10, c=128, q=128$, `activeRoots = popcount(9) = 2`)

| Component | **8B** (`9.19 MB`) | **70B** (`20.66 MB`) | **400B** (`13.02 MB`) | Root Cause |
| :--- | :---: | :---: | :---: | :--- |
| **`firstChainNet`** | `4.53 MB` (**49.3%**) | `11.25 MB` (**54.5%**) | `6.77 MB` (**52.0%**) | Per-layer LogUp (`6L–8L` tables/proofs) + remaining First Chain |
| **`sharedChain`** | `3.10 MB` (**33.7%**) | `5.50 MB` (**26.6%**) | `3.90 MB` (**30.0%**) | FlashProve `C_M` weight opening (`1.5 MB + 50 KB·L`) |
| **`kvOpenBytes`** | `1.22 MB` (**13.3%**) | `3.05 MB` (**14.8%**) | `1.83 MB` (**14.1%**) | **`L` separate `pastKVOpening`s per turn** against the same 2 roots! |
| **`secondChain`** | `0.32 MB` (**3.5%**) | `0.80 MB` (**3.9%**) | `0.48 MB` (**3.7%**) | Proximity/smallness check (`10 KB·L`) |
| **`crossAttnSC`** | `0.02 MB` (**0.2%**) | `0.06 MB` (**0.3%**) | `0.03 MB` (**0.3%**) | `L` separate cross-turn attention Sumchecks |

> **Key Proof-Size Takeaway:** `firstChainNet + kvOpenBytes` is **62.6%–69.3%** of turn proof size. Specifically, in [SuccinctLayer.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m4-7b/kv-prove/KVProve/SuccinctLayer.lean#L950) and [SuccinctLayer.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m4-7b/kv-prove/KVProve/SuccinctLayer.lean#L1413-L1417), **every layer still carries its own `pastKVOpening : ZKRSFoldedKVOpeningProof` AND its own `kvCrossCommitEval : KVCrossCommitClaim`** — causing $L\times$ (`32×–80×`) redundant Merkle multiproof openings against the exact same `popcount(t)` active past KV roots!

---

## 2. Brutal-Honesty Kill List (Rejected Ideas & Why)

Before ranking winners, here are three tempting ideas we audited and **explicitly rejected**:

1. **Packing 4× 12-bit / 16-bit Activations into One 64-bit Goldilocks `F` Element:**
   - **Verdict: REJECT (does not work without breaking Goldilocks parity or adding unpacking overhead).**
   - **Why:** If you commit only to $Y = x_0 + 2^{16} x_1 + 2^{32} x_2$ in `C_trace^(t)` or `C_KV^(t)`, neither LogUp ($\sum \frac{1}{\gamma + x_j}$) nor bilinear attention ($Q \cdot K^T$) can evaluate on $Y$ because both are **non-linear** in $(x_0, x_1, x_2)$. Unpacking $Y \mapsto (x_0, x_1, x_2)$ inside Sumcheck requires committing the unpacked limbs anyway (zero net savings!). Achieving sub-64-bit native packing requires switching the PCS base field to 16-bit/32-bit binary towers (Binius) or Mersenne31, which breaks 100% FlashProve Goldilocks parity.
2. **Virtualizing MatMul Outputs (`qkw`, `vw`, `aw`, `mw`, `gi`, `u`) via Sumcheck Chaining:**
   - **Verdict: REJECT.**
   - **Why:** In `IntegerModel.Model` ([LayerForms.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m4-7b/lean/OnBytes/Model/LayerForms.lean#L513-L536)), every MatMul output is immediately followed by an **integer right-shift `>> s`** (`X · W = 2^s · q + r`). Integer floor-division is non-linear over `F`, so the quotient (`qkw, vw, aw, mw, gi, u`) and remainder (`rqk, rv, ra, rm, rg, ru`) **must** be committed.
3. **Fusing Turn-$t$'s `C_trace^(t)` and `C_KV^(t)` into One Single Commitment:**
   - **Verdict: REJECT.**
   - **Why:** `C_trace^(t)` is ephemeral (`95%` of data, discarded after Turn $t$), whereas `C_KV^(t)` persists across turns and undergoes binary LSM compaction + re-blinding. Fusing them would either retain `95%` dead trace rows in the KV stack or force re-committing `C_KV^(t)` anyway.

---

## 3. Ranked Flagship Milestone 4.8 Candidates

### Candidate #1 (RECOMMENDED FLAGSHIP PICK): **Unified M4.8 — Single-Limb Native-`F` Trace + Global Cross-Layer LogUp Pooling + Cross-Layer Batched KV Openings**

Combines two orthogonal, cleanly gated `ProverConfig` flags (`nativeFSingleLimbAndGlobalLogUp` + `crossLayerBatchKVOpen`) that attack **BOTH** the #1 wall-clock bottleneck (`rsEncode + merkleHash`, **60% of wall-clock**) **AND** the #1 incremental proof-size/verifier bottleneck (`L×` redundant past-KV openings, **14% of proof bytes & `32×–80×` KV-opening verifier hashes**).

#### How It Works
1. **Part A — Single-Limb Native-`F` Trace & KV Representation + Global Cross-Layer LogUp Pooling (General ZK-IOP Win):**
   - Look at [LayerLayout.lean](file:///home/kasper/zk-inference/FlashProve/.claude/worktrees/kv-prove-m4-7b/lean/OnBytes/Model/LayerLayout.lean#L315-L334): FlashProve's `layerTraceElemsPerToken` (`8h + 24d + 7dq + 10dkv`) splits every 12-bit/16-bit integer (`gi, s, u, aw, ra, mw, rm, a, m, qkw, q, o, vw, kx, v`) into **`nl = 2` byte limbs** and every residual stream write `xs` into **`xl = 5` limbs** (`10d` total!), purely to feed its legacy 8-bit `Second Chain` smallness test.
   - In Goldilocks `F` ($64$ bits), **every 12-bit and 16-bit activation/quotient/remainder fits in 1 native `F` element (`nl = 1`)**, range-checked directly by `R16` (`65,536` entries) / `FC` (`65,536`) / `FL` (`65,536`) — and M4.7b's linear residual virtualization eliminates **all `10 * d` limbs of `xs`** (not just `2 * d`!).
   - **Why Global Cross-Layer LogUp Pooling is the enabler:** All $L$ transformer layers share the **exact same 4 static tables (`R16`, `FC`, `FL`, `EX`)**. Pooling multiplicities across all $L$ layers into **4 global multiplicity columns** adds only `3 × 65,536 + 256 = 196,864` elements/turn for the **entire model** (`0.008%–0.04%` of saved trace elements!) while collapsing `6L–8L` per-layer LogUp RHS Sumchecks (`192–640` proofs) into **4 global Sumchecks**!
   - **Exact Trace Reduction:**
     - `8B`: `239,616 → 124,928` elems/tok (**`-47.9%`**, `1.92×` smaller!)
     - `70B`: `473,088 → 245,760` elems/tok (**`-48.1%`**, `1.93×` smaller!)
     - `400B`: `319,488 → 164,352` elems/tok (**`-48.6%`**, `1.94×` smaller!)
     - Plus `C_KV^(t)` halves from `4·dkv` (2 limbs each for `K,V`) to `2·dkv` (1 native `F` each for `K,V`)!
2. **Part B — Cross-Layer Batched Past-KV Opening, New-KV Binding & Cross-Turn Attention Sumcheck (100% Incremental-Specific Win):**
   - Just as M4.6 collapsed $L$ per-layer `TraceOpeningProof`s into **ONE** cross-layer RLC-folded opening against `C_trace^(t)`, collapse all $L$ layers' `pastKVOpening`s (against `popcount(t)` active past KV roots) AND all $L$ layers' M4.7b `kvCrossCommitEval`s (against `newKVCommit`) into **ONE** cross-layer RLC-folded `CrossLayerKVOpeningProof` per turn!
   - All $L$ layers' $(K, V)$ rows already live in the **same** `ZKRSRowCommitment` (`rowIdx = (l·2 + isValue)·c + tok`), so opening `q` codeword columns **once per active root** (instead of $L$ times!) authenticates all $L$ layers simultaneously via `maskRow + ∑_{l,b} α^{l·B + b} · row_{l,b}`!

#### Exact Before → After Scoreboard Impact (`N=10, c=128, q=128`, Conservative `0%` Sumcheck Credit)

| Regime (Strict Every-Turn) | **Wall-Clock (M4.7b → M4.8)** | **Turn Proof Size (M4.7b → M4.8)** | **KV-Open Bytes** | **KV-Open Verifier Hashes** |
| :--- | :---: | :---: | :---: | :---: |
| **8B 1×H100 B=1** | `5.05 s → 3.59 s` (**`-28.9%`**) | `9.19 MB → 6.77 MB` (**`-26.3%`**) | `1.22 → 0.045 MB` (**`27×`**) | **`32×` fewer** |
| **70B 1×H100 B=1** | `26.82 s → 19.66 s` (**`-26.7%`**) | `20.66 MB → 14.55 MB` (**`-29.6%`**) | `3.05 → 0.052 MB` (**`59×`**) | **`80×` fewer** |
| **400B 8×H100 B=24** | **`1.25 s → 0.87 s` (`-30.0%`, sub-1s!)** | `13.02 MB → 9.36 MB` (**`-28.1%`**) | `1.83 → 0.047 MB` (**`39×`**) | **`48×` fewer** (+ `480→10` barriers) |

*(Note: Even with a realistic 25% LogUp/range-check Sumcheck reduction, Row 5 drops slightly further to `0.86 s` / `-31.0%`. Using `0%` Sumcheck credit keeps the headline numbers 100% bulletproof.)*

- **Asymptotic Class:** **TWO Genuine Asymptotic Depth-$L$ Collapses** (`Θ(L·|T|) → O(|T|)` on LogUp tables + `Θ(L·log t·q·log d_kv) → O(log t·q·log d_kv + L·log t)` on past-KV openings) + **~1.93× constant-factor** trace/KV element reduction.
- **General vs. Incremental Honesty:** **Part A is General ZK-IOP** (One-Shot can also adopt it); **Part B is 100% Incremental-Specific** (One-Shot has no past-KV blocks). Keeping two separate `ProverConfig` flags makes ablation attribution 100% transparent.
- **3-Pillar Security Parity:** Preserves `IntegerModel.Model` exactness (every 12/16-bit value is range-checked by `R16`/`FC`/`FL` with `v < 63` mod-`pGold` guards), Soundness (`BCHKS46RowsAt` + `Hash.MerklePure` on RLC-folded RS rows), Completeness, and ZK (`Enc.Props.hides_table` with fresh folded mask rows, `SC.Prover.masked_sc_on`, `0 B` clear activations, `refusedHandsOutNoProof`).

---

### Candidate #2: **Part A Standalone — Single-Limb Native-`F` Trace + Global Cross-Layer LogUp Pooling**
- **Asymptotic Class:** Genuine Depth-$L$ Collapse on LogUp tables (`Θ(L·|T|) → O(|T|)`) + `1.92×–1.94×` constant-factor trace reduction.
- **Before → After:**
  - **Wall-Clock:** `8B: 5.05 → 3.59 s (-28.9%)`, `70B: 26.82 → 19.66 s (-26.7%)`, `400B Row 5: 1.25 → 0.88 s (-29.5%, sub-second!)`.
  - **Proof Size:** `8B: 9.19 → 7.97 MB (-13.3%)`, `70B: 20.66 → 17.60 MB (-14.8%)`, `400B: 13.02 → 11.18 MB (-14.1%)`.
- **General vs. Incremental Honesty:** **100% General ZK-IOP** (One-Shot benefits identically).
- **Pros/Cons:** Delivers the entire **~30% wall-clock breakthrough (sub-second 400B)** in one crisp PR, but leaves the glaring $L\times$ redundant `pastKVOpening` bug in `VirtualTraceLayerSummaryM47b` unfixed.

---

### Candidate #3: **Part B Standalone — Cross-Layer Batched Past-KV Opening, New-KV Binding & Cross-Turn Attention Sumcheck**
- **Asymptotic Class:** **Genuine Asymptotic Depth-$L$ Collapse** (`Θ(L·log t·q·log d_kv) → O(log t·q·log d_kv + L·log t)`), plus `Θ(L·log(t·c)) → O(log(t·c))` cross-attention Sumcheck rounds and `N·L → N` `kvOpen` NVLink barriers.
- **Before → After:**
  - **Wall-Clock:** `8B: 5.05 → 5.05 s (0.0%)`, `70B: 26.82 → 26.82 s (0.0%)`, `400B Row 5: 1.249 → 1.242 s (-0.6%, -7 ms NVLink sync)`.
  - **Proof Size:** `8B: 9.19 → 8.00 MB (-13.0%)`, `70B: 20.66 → 17.61 MB (-14.8%)`, `400B: 13.02 → 11.20 MB (-14.0%)`.
  - **KV-Open Proof Bytes & Verifier Hashes:** **`27×–59×` smaller KV-opening bytes**, **`32×–80×` fewer verifier BLAKE2b hashes**.
- **General vs. Incremental Honesty:** **100% Incremental-Specific!** (One-Shot has zero past-KV commitments or cross-turn openings.)
- **Pros/Cons:** Cleanest, smallest, 100% incremental-specific Lean implementation (`CrossLayerKVBatch.lean`, mirrors M4.6's `CrossLayerBatch.lean` directly!) — **but** barely moves headline prover wall-clock (`< 1%`) because `kvOpen` is already `< 0.6%` of prover time.

---

## 4. Final Recommendation

**Ship Candidate #1 (Unified Milestone 4.8: Single-Limb Native-`F` + Global Cross-Layer LogUp Pooling + Cross-Layer Batched KV Openings)** with **two explicit ablation rows (`8a. +CrossLayerKVOpen` [100% Incremental] and `8b. +NativeF+GlobalLogUp` [General ZK-IOP])**!

Why this is the undeniable flagship PR:
1. **Breaks the 1-Second Barrier on Maverick 400B (`1.25 s → 0.87 s`, `-30.0%`)** under strict every-turn finality with **zero** Sumcheck hand-waving.
2. **Cuts Turn Proof Size by `26%–30%`** (`9.19→6.77 MB` on 8B, `20.66→14.55 MB` on 70B, `13.02→9.36 MB` on 400B) and **slashes KV-opening verifier hashes by `32×–80×`**.
3. **100% Intellectual Honesty:** Two separate `ProverConfig` flags cleanly attribute the **100% Incremental-Specific** depth-$L$ KV-opening collapse vs. the **General ZK-IOP** Single-Limb Native-`F` + Global LogUp pooling win, with zero policy relaxation and full 3-pillar ZK-RS security parity.
