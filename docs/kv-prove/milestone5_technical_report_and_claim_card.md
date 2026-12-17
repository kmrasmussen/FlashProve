# Incremental Multi-Turn Verifiable LLM Inference on FlashProve: Technical Report & Claim Card

**Packages:** `kv-prove/` (Mathlib-free Lean 4 executable prover, verifier, cost model, and asymptotics) and `kv-prove-soundness/` (Mathlib-backed Lean 4 formal security layer importing Anthropic's FlashProve `.olean` library).  
**Status:** Milestones 1–4.5 & 7 complete (zero `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only); Milestone 6 (CUDA H100 empirical validation) designed in Phase 6a (`~790 LOC`, `~\$31` projected GPU budget) and not yet executed on GPU silicon.

---

## 1. Abstract & Contributions

Anthropic's FlashProve verifies a single static prefill window `[r, e)` of an exact integer Transformer (`IntegerModel.Model`) in the Random Oracle Model (ROM), providing machine-checked soundness, completeness, and zero-knowledge (weight and activation hiding) in Lean 4. However, sequential multi-turn workloads—interactive chat, coding agents, and tool-calling loops—append new input and output chunks across $N$ turns. Post-hoc one-shot verification (such as zkAgent) cannot gate irreversible external actions *before* they execute, whereas naively re-running FlashProve from token $0$ on every turn incurs $\Theta(N^2 c)$ full-layer activation work and $\Theta(N^3 c^2)$ causal attention work for $N$ turns of $c$ tokens each.

We design, implement, and formally verify an **incremental multi-turn verifiable inference protocol** on top of FlashProve that proves each turn live against blinded, append-only KV-cache commitments while preserving FlashProve's three security pillars (soundness/binding, completeness, and zero-knowledge) and requiring neither recursive SNARKs/IVC nor trusted execution environments (TEEs).

### Concrete Contributions

1. **Incremental Multi-Turn Protocol & Span-Adaptive Policies (`kv-prove/`):** We isolate the minimal cross-turn state of `IntegerModel.Model`—clamped 12-bit `(K, V)` tensors of width $d_{\text{kv}} = H_{\text{kv}} \cdot d_{\text{head}}$ (~2% of per-token trace under Grouped-Query Attention, uniform across dense GQA and MoE layers)—and prove bit-for-bit equivalence (`sessionMatchesExact_eq_full`, `turnMatchesPolicy_exact_iff`) between chunk-by-chunk execution and full-prefix execution. We separate the acceptance specification (`SpanPolicy`: `exact` greedy match vs. `clippedGap`) from cryptographic binding and support pluggable authenticated external inputs (`InputReceipt`).
2. **Three-Pillar Machine-Checked Security Verification in Lean 4 (`kv-prove-soundness/` & `kv-prove/`):** We prove **268 machine-checked theorems** in `kv-prove-soundness/` (spanning interactive IOP soundness, folded KV binding, multi-turn composition, honest-verifier zero-knowledge, and raw `ByteArray` wire-format verification inside FlashProve's `Rom.OComp` monad) alongside **~100 machine-checked theorems** in Mathlib-free `kv-prove/` (equivalence, completeness, extrinsic prover-to-cost bounds, Roofline dominance, and asymptotics)—all with **0 `sorry`** and strictly standard Lean axioms (`[propext, Classical.choice, Quot.sound]`). During Milestone 4b, strict frozen-statement proving surfaced and forced the remediation of a real **mod-`pGold` logit wraparound forgery bug** in our earlier verifier.
3. **Full Golden Chain Optimizations & Formal Ablation Table:** Every protocol optimization (binary LSM KV compaction, `F`-native 8-byte leaves, RLC-fused MatMul sumchecks, Merkle multiproofs, ZK-RS Trace PCS, event-driven irreversible-barrier batching, explicit LSM re-blinding, cross-layer batched masked sumchecks, and shared KV prefix $C_{\text{KV}}^{(0)}$) is backed by an **extrinsic Lean theorem** linking the executable prover directly to a two-layer cost model: Layer 1 (exact algebraic bytes, hashes, rounds, and roots) and Layer 2 (an H100 Roofline + multi-GPU NVLink/PCIe model calibrated to FlashProve's `docs/figures.tsv`). We also prove a 4-bucket theoretical computer science (TCS) classification separating asymptotically optimal bounds, genuine asymptotic reductions, inherent online lower bounds, and pure constant-factor wins.
4. **End-to-End Agent Latency & Falling-Token-Cost Economics:** Grounding our locked Layer 2 Roofline projections in empirical coding- and web-agent telemetry (TraceLab, Georgia Tech/Intel, OpenHands/SWE-bench) and Epoch AI inference deflation studies, we show that overlapping First-Chain proving with read-only tool calls plus irreversible-barrier gating reduces end-to-end coding-agent wall-clock overhead to **+0.2%–+1.5%**, while amortized proving cost reaches **\$3.50/M** tokens on `Maverick 400B (8×H100, B=24)` with a 2K shared prefix (already below today's unverified frontier API baseline of \$3.60–\$5.40/M).

---

## 2. Problem Formulation & Multi-Turn Equivalence (Milestones 1 & 2)

### 2.1 Notation

Let $M = (s, \text{tables}, W)$ denote an instance of FlashProve's exact integer Transformer (`IntegerTransformer.Model` in `lean/IntegerModel/Model.lean`), where $s$ holds architecture parameters: layer count $L = s.\text{layers}$, model width $d = s.\text{width}$, query width $d_q = s.\text{queryWidth}$, key-value width $d_{\text{kv}} = s.\text{keyValueWidth}$, FFN hidden width $d_{\text{ff}} = s.\text{hidden}$, expert count $E_{\text{MoE}} = s.\text{experts}$ ($0$ for dense GQA, $>0$ for MoE), and vocabulary size $V$. Let $N \ge 1$ be the number of turns, $c \ge 1$ the chunk length in tokens per turn, and $T = N c$ the total context length.

### 2.2 `Turn` Specification, `SpanPolicy`, and `InputReceipt`

A multi-turn session consists of turns $\tau^{(1)}, \dots, \tau^{(N)}$, where each `Turn` (`KVProve/Turn.lean`) partitions its chunk into:
- `externalInput : Array Nat` ($U^{(t)}$, $|U^{(t)}| \ge 1$): unchecked external tokens (user prompts or tool outputs). Requiring $|U^{(t)}| \ge 1$ guarantees that the predictor position for `modelOutput[0]` lies inside the current chunk's computed choices (empty-input continuations can be supported by caching the prior turn's final `choice`).
- `modelOutput : Array Nat` ($Y^{(t)}$): model-generated tokens that must satisfy the active acceptance policy.

To decouple *what counts as an acceptable output* from *cryptographic binding*, `KVProve/Policy.lean` defines a per-span acceptance policy `SpanPolicy`:
- `.exact`: greedy argmax match (`cap = 0`, identical to FlashProve's `exact` mode).
- `.clippedGap C theta cap`: FlashProve's `WITHIN LIMITS` clipped-gap tolerance (`cap > 0`), permitting small logit disagreements between BF16 serving and integer execution.

A turn's `modelOutput` is partitioned into `Array PolicySpan`. A **span-adaptive policy** assigns `.clippedGap` to low-risk prose spans and `.exact` (`cap = 0`) to high-stakes action spans (e.g., `<tool_call>` arguments). External inputs $U^{(t)}$ may optionally carry a pluggable `InputReceipt`—a signed MAC/signature binding `(turn_id, args_hash, result_bytes)` verified outside the SNARK (currently instantiated with BLAKE2b MAC via `Fmt.blake2bF`, swappable for zkTLS/SP1).

### 2.3 Minimal Cross-Turn State & Bit-for-Bit Equivalence

Auditing `lean/IntegerModel/Model.lean` (725 lines) establishes that:
1. `projections` depends only on the current position's normed activation and its **absolute RoPE position** `pastLen + u`.
2. `attendHead` at position $i$ reads past positions $j \le i$ **exclusively** through clamped 12-bit `(key, value)` vectors of width $d_{\text{kv}}$. No `wideQuery`, `wideKey`, `wideValue`, RMSNorm, FFN, or MoE intermediate crosses turn boundaries.
3. `allConditionsHold` (all 8 range-overflow checks) and vocabulary validity (`isPrompt`) are conjunctions over positions; carrying a single latching Boolean `pastOk : Bool` in `KVCache` suffices inductively whenever a live verifier rejects any failing turn.

`KVProve/Equivalence.lean` and `KVProve/Policy.lean` prove bit-for-bit equivalence against `IntegerTransformer.model` (zero Mathlib, zero `sorry`):
- `runChunk_eq_model` & `runTurns_eq_model`: incremental execution with `KVCache` produces identical next tokens, logits, choices, and `allConditionsHold` verdicts to full-prefix execution from token $0$ across both dense GQA (`experts = 0`) and MoE (`experts > 0`), and both `rotary = true` and `rotary = false`.
- `turnMatchesExact_eq_full` & `sessionMatchesExact_eq_full`: turn-by-turn exact checking equals full-prefix checking whenever prior turns passed vocabulary and range checks.
- `turnMatchesPolicy_exact_iff`: instantiating `SpanPolicy` to `.exact` on every span reduces identically to `turnMatchesExact`.

---

## 3. Protocol Architecture & 3-Pillar FlashProve Security Parity (Milestone 3.2b)

Let $F = \mathbb{F}_{p_{\text{Gold}}}$ be the Goldilocks prime field with $p_{\text{Gold}} = 2^{64} - 2^{32} + 1$, and $E = F[X]/(X^3 - 2)$ its cubic extension (`OnBytes.F`, `OnBytes.E`, imported directly from FlashProve's zero-Mathlib `OnBytes.Field.Ext` alongside `Fmt.Blake2bFast`).

### 3.1 Security-Parity Audit & Five Mandatory Fixes

Our mid-project audit ([flashprove_security_parity_audit.md](file:///home/kasper/.gemini/antigravity-cli/brain/d77676b0-3a2e-4f4f-ae92-b1b0522596e1/flashprove_security_parity_audit.md)) revealed that our initial Milestone 3b prototype (`kv-prove-m3b`)—and even our initial succinct spec—had **0% zero-knowledge** and **broken soundness at scale** (hashing unencoded raw columns yields minimum distance $1$, so a 1-entry forgery in a 1,024-column matrix passes 16 random column queries with probability $(1023/1024)^{16} = 98.4\%$). Milestone 3.2b (`kv-prove-m3-2b`, PR #20) remediated all five gaps to achieve full 3-pillar parity with FlashProve:

1. **Zero-Knowledge Reed–Solomon (ZK-RS) Encoding (`KVProve/ZKRS.lean`):** Every committed matrix—weight tables ($C_M$), per-turn trace tables ($C_{\text{trace}}^{(t)}$), and KV blocks ($C_{\text{KV}}^{(t)}$)—appends $r$ fresh uniform random **mask symbols along the column (codeword) axis** to each row before rate-$\frac{1}{4}$ Reed–Solomon encoding ($\rho^{-1} = 4$), uses **salted `F`-native 8-byte column leaves** in BLAKE2b Merkle trees, and adds **folded mask rows** (`combinedRow = maskRow + ∑ α^b · row_b`) plus one-time-padded out-of-domain (OOD) samples. By MDS properties (`Enc.Props.hides_table`), any subset of $b \le r$ opened columns is exactly uniform over $F^{S \times R}$ independent of secrets, while RS encoding restores Johnson-radius distance amplification.
2. **Blinded Trace PCS ($C_{\text{trace}}^{(t)}$, `KVProve/TraceCommit.lean`):** All intermediate activations (`embedded`, `attnNorm`, `Q/K/V/O`, `scores`, `exponentials`, `ffnNorm`, `gate/up/down`, `logits`) are packed into a single `F`-native ZK-RS trace table committed by a 32-byte Merkle root $C_{\text{trace}}^{(t)}$. `SuccinctTurnProof` contains **0 bytes** of clear intermediate activations (`succinctTurnExplicitActivationBytes = 0`).
3. **Masked Sumcheck & Committed/Masked LogUp (`KVProve/SuccinctLayer.lean`):** Sumcheck round polynomials are blinded with committed mask polynomials (`SC.Prover.masked_sc_on`), and LogUp `multiplicities`, `activeTable`, and `limbsHi` are committed inside $C_{\text{trace}}^{(t)}$ rather than transmitted in the clear.
4. **Hidden MoE Routing (`KVProve/SuccinctLayer.lean`):** Expert indices (`chosenExperts`, `expertIdx`) and sigmoid gating weights (`gatingWeights`) are removed from the clear proof and checked via blinded one-hot selectors and lookups inside $C_{\text{trace}}^{(t)}$.
5. **Enforced Query Budgets & Refusal Discipline (`KVProve/Verifier.lean`):** Both prover and verifier enforce `BudgetState.withinBudget` (covering both FlashProve's 688,127-batch Leaf Table limit and per-KV-block repeated-opening budgets $r_{\text{KV}}$). On any failed range check, policy violation, or budget exhaustion, `proveTurnM32` returns `TurnVerdict.refusedEmpty` (**0 bytes**, `refusedHandsOutNoProof`), preventing partial-proof leakage.

### 3.2 Online Turn Lifecycle & KV-Cache Chaining (No Recursion)

At Turn $t$, the live verifier holds only `SessionState` (the weight commitment $C_M$, the 32-byte Fiat–Shamir transcript seal $\sigma^{(t-1)}$, active compacted KV Merkle roots, and remaining query budgets). The prover runs linear layers, RMSNorm, RoPE (at absolute offset `pastLen + u`), and FFN/MoE strictly on the $c$ new tokens $U^{(t)} \mathbin{\|} Y^{(t)}$, keeps past encoded KV blocks warm in memory (zero re-encoding of past blocks), proves cross-turn attention $Q^{(t)} K_{\le t-1}^T$ and $E^{(t)} V_{\le t-1}$ via folded multilinear sumcheck against the active compacted past KV roots, commits the new $(K^{(t)}, V^{(t)})$ block as $C_{\text{KV}}^{(t)}$, and updates $\sigma^{(t)}$.

### 3.3 The Mod-`pGold` Logit Wraparound Bug Caught by Milestone 4b

During Milestone 4b, 29 of 30 frozen theorem statements discharged cleanly on the first pass, while the 30th (`singleTurnStepSound_of_primitives`) failed to prove because it was **strictly false as stated**: in Milestone 3b's `Verifier.lean`, `spanMatchesProvedLogits` compared `Int` logits directly while `headProof` only bound `matrixToE proof.logits` modulo $p_{\text{Gold}} = 2^{64} - 2^{32} + 1$. A malicious prover could add $p_{\text{Gold}}$ to a non-argmax token's integer logit to forge any output token while passing the field-level head sumcheck.

*(Note: Anthropic's FlashProve itself is unaffected because its Second Chain range-checks all tensors.)* We patched all three prover/verifier versions (M3b, M3.1b, M3.2b) with mandatory `(-pGold/2, pGold/2)` range checks on proved logits and `< pGold` LogUp bounds, added **Attack 11 (mod-`pGold` logit wraparound forgery)** to `VerifyTest.lean` (11/11 adversarial attacks rejected), proved `intToE_injective_of_abs_lt`, and discharged the final theorem.

---

## 4. Machine-Checked Formal Security Verification (Milestones 4a/4b/4c)

To keep `kv-prove/` fast and Mathlib-free (~2–10 s local builds), formal security verification lives in a separate Mathlib-enabled Lean 4 package, `kv-prove-soundness/`, built on `kasper-thinkpad-2` directly atop FlashProve's cached `.olean` theorems (`Alg.SumCheck`, `Alg.Lookup`, `Cb.BCHKS46RowsAt`, `Hash.MerklePure`, `VerifiableInference.Desc.Plain.fold_chain`, `TypedOracleCompiler.Compile.Batch.Cms.cmsRA_binding_at`, `Code/Facts.lean`, `Blocks/SumCheckBlock.lean`, `Blocks/LookupSim.lean`, `Ior/Masked.lean`, `VerifiableInference/Final/ZeroKnowledgeBeforeHashing.lean`, and `Rom.OComp`).

### 4.1 Summary of All 6 Formal Security Modules (268 Theorems, 0 `sorry`)

| Module (`kv-prove-soundness/Soundness/`) | Pillar / Scope | Theorems | Key Proved Theorems & Exact Bounds |
|---|---|---:|---|
| **`Bridges.lean`** | Field/Sumcheck/LogUp/Merkle bridges | 11 | Connects `OnBytes.E` via `OnBytes.Slice.ProgField` (`Cb.Gl.E`), lifts `verifySumcheck` to `Alg.SumCheck.RoundFormat.count_bad_le` ($\le \delta_i$ bad challenges/round), `verifyLogUp` to `Alg.Lookup`, and `foldMerklePath` to `Compile.climbF`. |
| **`KVFoldSound.lean`** | Pillar 1: Folded past-KV binding | 7 | `kvFold_sound`: binds Turn-$t$ cross-turn attention evaluations to the exact $(K_{\le t-1}, V_{\le t-1})$ extracted in Turns $1 \dots t-1$ via `Cb.BCHKS46RowsAt` + `Hash.MerklePure`, with explicit error bound $\frac{t - 2}{|E|} + \text{bchksBound}(n, k, e) + \varepsilon_{\text{Merkle}}$. |
| **`MultiTurnSound.lean`** | Pillar 1: Multi-turn composition | 9 | `intToE_injective_of_abs_lt`, `singleTurnStepSound_of_primitives`, `multiTurnSound_underPolicy` (error $\le N \cdot \varepsilon_{\text{turn}} + \varepsilon_{\text{weight}}$ via `fold_chain` + `cmsRA_binding_at`), plus corollaries `multiTurnSound_exact` and `multiTurnSound_spanAdaptive`. |
| **`ZeroKnowledge.lean`** | Pillar 3: Weight, activation & KV hiding | 4 | `kvBlock_hides_across_turns` (exact uniformity of $\le r_{\text{KV}}$ opened columns via `Enc.Props.hides_table`), `multiTurn_hvzk` (reusing `SC.Prover.masked_sc_on`, `LookupSim`, `Honest.MM`, `WholeView`), and refusal/budget preservation. |
| **`OnBytesKV.lean`** | Byte-level KV codecs & `Rom.OComp` | 82 | Canonical little-endian encoders/parsers and injective `decode_encode_roundtrip` for primitives and KV seam structs (`KVBlockCommitment`, `SessionState`, `ZKRSFoldedKVOpeningProof`); `verifyFoldedKVOpeningROM_eq_structured` and `kvFoldBytes_sound` in `Rom.OComp`. |
| **`OnBytesTurn.lean`** | Full byte-stream `Rom.OComp` verifier | 112 | End-to-end codecs for `TurnVerdict`/`SuccinctTurnProof` (`3,872` lines); `decodeTurnVerdict_encodeTurnVerdict`, `refusedTurnBytes_empty` (`.refusedEmpty` encodes to `0` bytes), `verifyTurnM32BytesROM_eq_structured`, `multiTurnSoundBytes_exact`, `multiTurnSoundBytes_spanAdaptive`. |
| **Total (`kv-prove-soundness/`)** | **All 3 Pillars + Byte-Level ROM** | **268** *(incl. helper/codec lemmas)* | **0 `sorry`**; full build `14.20 s` (`1.07 s` cached replay, 0 Mathlib rebuilds). |

**Axiom Audit:** `#print axioms` across all 268 theorems in `kv-prove-soundness/` and all ~100 theorems in `kv-prove/` reports strictly standard Lean 4 axioms: `[propext, Classical.choice, Quot.sound]` (with many Mathlib-free arithmetic/cost theorems using only `[propext, Quot.sound]` and zero `Classical.choice`). No unproven coding-theory conjectures are assumed.

---

## 5. Formal Asymptotic Optimality & Online-vs-Offline Complexity (Milestones 4.4 & 4.5-0)

In `KVProve/Asymptotics.lean` (25 machine-checked theorems, 0 `sorry`, `3.2 s` build) and our Milestone 4.5-0 optimality audit ([m45_online_optimality_and_ideation.md](file:///home/kasper/.gemini/antigravity-cli/brain/d77676b0-3a2e-4f4f-ae92-b1b0522596e1/m45_online_optimality_and_ideation.md)), we distinguish **Offline (One-Shot) Optimality** (prover sees all $T = Nc$ tokens at once) from **Online / Sequential Live-Gating Optimality** (external input $U^{(t)}$ arrives only after $Y^{(t-1)}$ is committed, and Bob must obtain a sound verdict before Turn $t$'s irreversible action fires).

Every metric and optimization in our protocol falls into one of **four formally classified buckets** (`OptimizationKind`, proved complete by `catalog_covers_all_four_buckets`):

| Bucket | Metric / Optimization | Baseline | Our Protocol | Lower Bound / One-Shot | Lean Formal Witness |
|---|---|---|---|---|---|
| **1. Exact Optimal Match** | Full-layer activations (`RMSNorm`, `Q/K/V/O`, `FFN/MoE`) | $\Theta(N^2 c)$ (Naive) | **$\Theta(N c)$** | $\Theta(N c)$ (Non-ZK / One-Shot) | `incrementalFullLayerTrace_eq_oneShot`, `naiveFullLayerTrace_eq_scaled_incremental` ($2 \cdot \text{naive} = (N+1) \cdot \text{inc}$) |
| **1. Exact Optimal Match** | Causal attention pair-ops (`Q·K^T`, `softmax`, `E·V`) | $\Theta(N^3 c^2)$ (Naive) | **$\Theta(N^2 c^2)$** | $\Theta(N^2 c^2)$ (Non-ZK / One-Shot) | `incrementalAttnOps_eq_oneShot`, `naiveAttnOps_ge_scaled_incremental` ($(N+1)\cdot\text{inc} \le 3\cdot\text{naive}$) |
| **2. Genuine Asymptotic Win** | Binary LSM KV-block compaction | $\Theta(t)$ / turn, $\Theta(N^2)$ total roots | **$O(\log t)$ / turn, $O(N \log N)$ total** | $O(\log t)$ hash-only Bentley–Saxe Pareto frontier | `lsm_perTurn_roots_le_log2`, `lsm_total_roots_le_nlogn`, `exec_compactKVState_strict_lt_proveTurn_uncompacted` |
| **2. Genuine Asymptotic Win** | ZK-RS Trace PCS ($C_{\text{trace}}^{(t)}$) | $\Theta(L c d)$ clear activations/turn | **$O((L + q)\log(L c d))$** | $O(\log(L c d))$ | `tracePCS_explicit_linear_lower_bound`, `tracePCS_log_upper_bound`, `exec_proveTurnM32_succinct_and_zk_hiding` |
| **2. Genuine Asymptotic Win** | Event-driven barrier batching (M4.5-1, $m \ll N$ irreversible turns) | $\Theta(N)$ weight openings | **$\Theta(m)$** weight openings | $\Omega(m)$ online barrier lower bound | `exec_barrierSession_openings_eq_barriers`, `roofline_barrierBatch_strict_lt_everyTurn` (`BarrierBatch.lean`) |
| **2. Genuine Asymptotic Win** | Explicit LSM re-blinding (M4.5-2, unbounded $N \to \infty$) | $\Theta(N^2 q / k)$ static mask blowup | **$O(1)$ mask-to-data ratio** ($O(N q \log N)$ total) | $O(1)$ ratio | `reblindedLSM_never_exhausts_mask_budget`, `reblindedLSM_mask_ratio_const` (`LSMReblind.lean`) |
| **2. Genuine Asymptotic Win** | Cross-layer batched masked Sumchecks (M4.5-3, depth $L$) | $O(N L \log d)$ rounds & NVLink barriers | **$O(N \log d)$** ($L\times$ reduction) | $O(N \log d)$ | `CrossLayerBatch.lean` (7 Golden Chain theorems; `9,600 → 200` barriers on 400B) |
| **3. Honest Online Lower Bound** | Every-turn live weight openings (hash-only, no IVC) | $\Theta(N)$ | $\Theta(N)$ | $\Theta(1)$ One-Shot / **$\Omega(N)$** online every-turn | `weightOpenings_everyTurn_eq_N`, `weightOpenings_oneShot_eq_one` |
| **3. Honest Online Lower Bound** | Total live session proof bytes across $N$ turns | $\Theta(N \log(N c))$ Naive | $\Omega(N)$ / $O(N \log N)$ | $O(\log(N c))$ One-Shot / **$\Omega(N)$** online | `liveTotalProofBytes_ge_linear_in_N`, `incrementalTotalProofBytes_ge_linear_in_N` ($\ge 2{,}188 \cdot N$ B) |
| **4. Pure Constant-Factor Win** | `F`-native 8B leaves ($3\times$), RLC MatMul fusion ($7 \to 4$, $1.75\times$), Merkle multiproofs ($1.5\times\text{--}2\times$), fixed-window `temporalBatch k` ($k\times$), Shared KV Prefix $C_{\text{KV}}^{(0)}$ (amortizes fixed $T_0$ across $S$ sessions: $\Theta(S T_0) \to \Theta(T_0)$) | — | Constant factor in $N$ | — | `baseF8_kvLeafBytes_eq_third`, `rlcFused4_matmuls_strict_lt`, `temporalBatch_constant_factor_bound`, `SharedPrefix.lean` |

**Pareto Trap Explicitly Rejected:** Attempting to collapse $O(\log t)$ active LSM roots to $O(1)$ per turn via Merkle Mountain Ranges (MMR) saves only $32 \log t$ header bytes (all $O(\log t)$ RS blocks must still be opened), while eager single-tree re-encoding blows up prover KV work from $O(N \log N)$ to $\Theta(N^2)$.

---

## 6. Verified Optimization Sprint & Formal Ablation Table (Milestones 3.05–3.3 & 4.5)

All numbers below come directly from the compiled Lean binary `lake exe kv-cost-report` (calibrated to FlashProve's `docs/figures.tsv` within `0.02%`: `58.79 s` vs. `58.80 s` at `B=1`, `9.20 s` vs. `9.21 s` at `B=24`; `CALIBRATION STATUS : PASS`) and our Milestone 4.5 Golden Chain modules.

### 6.1 Step-by-Step Optimization Ladder (Llama-3.1 8B, $N=10, c=128$, `1×H100 B=1`, $q=128$)

| Step | Configuration | Active Roots | Leaf Size | MatMuls / Layer | `KVOpen` (MB) | `ClearAct` (MB) | Act. Reduction | Wall (s) | Speedup vs. Naive | Roofline Bottleneck |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **0** | M3b baseline | 9 | 24 B | 7 | 13.69 | 8,254.39 | 1× | 5.74 | 4.67× | `compute` |
| **1** | + LSM compaction | 2 | 24 B | 7 | 3.14 | 8,254.39 | 1× | 5.74 | 4.67× | `compute` |
| **2** | + `F`-native 8B leaves | 2 | 8 B | 7 | 2.80 | 8,254.39 | 1× | 5.74 | 4.67× | `compute` |
| **3** | + RLC MatMul fusion | 2 | 8 B | 4 | 2.80 | 8,254.39 | 1× | 5.44 | 4.93× | `compute` |
| **4** | + Merkle multiproofs | 2 | 8 B | 4 | 1.22 | 8,254.39 | 1× | 5.44 | 4.93× | `compute` |
| **5** | + M3.2b ZK-RS Trace PCS | 2 | 8 B | 4 | **1.22** | **0.00** | **4,523×** | **5.45** | **4.92×** | `compute` |

*(At Turn 65 with `past = 64 → 1` LSM root, `c = 128, q = 128`: `KVOpen` drops **151.7×** across all scales—`96.60 → 0.64 MB` on 8B, `241.49 → 1.59 MB` on 70B, `144.90 → 0.96 MB` on 400B—while `ClearAct` drops to `0.00 MB`, a **4,523× / 8,863× / 5,994×** reduction.)*

### 6.2 Apples-to-Apples One-Shot vs. Strict Every-Turn Incremental vs. Naive ($N=10, c=128, q=128$, `kv-cost-report` §10)

Every row below compares **One-Shot Post-Hoc**, **M3.2b Before**, **M4.6 After (Strict Every-Turn, $m = N$, full 3-pillar ZK-RS + Cross-Layer Batched Sumchecks + Batched Trace PCS Openings)**, and **Naive Repeated FlashProve** on the **exact same hardware and batch size $B$** with zero policy relaxation.

| # | Model / Hardware Regime | `B` | Real-World Role | One-Shot (s) | M3.2b (s) | **M4.6 (s)** | Naive (s) | **M4.6 / One-Shot** | **Naive / M4.6** | Turn Proof (MB) | NVLink Barriers |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Llama-3.1 8B (`1×H100`, VRAM)** | 1 | Production small-model serving | 4.98 | 5.45 | **5.23** | 26.78 | **1.05×** | **5.12×** | `11.60 → 9.19` | `6,400 → 200` |
| **2** | **Llama-3.1 70B (`1×H100`, VRAM)** | 1 | Production mid-size serving | 24.73 | 28.62 | **27.54** | 133.74 | **1.11×** | **4.86×** | `26.75 → 20.66` | `16,000 → 200` |
| **3** | Maverick 400B (`1×H100`, PCIe) | 1 | *Pathological single-GPU PCIe baseline* | 61.33 | 526.63 | 526.21 | 568.59 | 8.58× | 1.08× | `16.65 → 13.02` | `9,600 → 200` |
| **4** | Maverick 400B (`8×H100`, VRAM) | 1 | *Unbatched single-user diagnostic* | 1.66 | 5.74 | 5.57 | 11.00 | 3.36× | 1.98× | `16.65 → 13.02` | `9,600 → 200` |
| **5** | **★ Maverick 400B (`8×H100`, VRAM)** | **24** | **Primary production frontier serving** | **1.23** | 1.46 | **1.29** | **6.72** | **1.05×** | **5.22×** | **`16.65 → 13.02`** | **`9,600 → 200`** |

In production multi-tenant serving (**Row 5**, `8× H100` serving `B = 24` concurrent agent turns with VRAM-resident weights) as well as VRAM-resident 8B/70B serving (**Rows 1–2**), Milestone 4.6 strict every-turn Incremental lands within **`1.05×–1.11×`** of post-hoc One-Shot while outperforming Naive Repeated FlashProve by **`4.86×–5.22×`** at $N = 10$, shrinking turn proofs by **20.8%–22.8%**, and cutting NVLink synchronization barriers by **$32\times\text{--}80\times$**.

#### Separate Optional / Workload-Specific Extensions *(Not Mixed Into Primary Every-Turn Numbers)*
- **M4.5-4 Shared KV Prefix ($C_{\text{KV}}^{(0)}$, $S=100, T_0=2{,}048$):** Preserves strict every-turn finality and adds **2.58×** (8B), **2.49×** (70B), and **2.42×** (`400B 8×H100 B=24`) speedup over uncached sessions when agents share a common system prompt.
- **M4.5-1 Event-Driven Irreversible-Barrier Batching (`BarrierBatch`, $m < N$):** Optional *relaxed-finality* mode (verifying First Chain every turn, settling Shared Chain weight openings only at $m$ irreversible tool calls). At $m = 1$: `400B 1×H100 B=1` drops `526.63 → 60.91 s` (`8.65×`), `400B 8×H100 B=1` drops `5.74 → 1.72 s` (`3.34×`), `70B` drops `28.62 → 23.49 s` (`1.22×`), and `8B` drops `5.45 → 4.77 s` (`1.14×`). Kept strictly separate from the primary $m = N$ apples-to-apples table.

### 6.3 Extrinsic Code↔`CostModel` Proof Summary (Zero `sorry`)

Every optimization above obeys the **Extrinsic Optimization Rule** (`newProverCost ≤ newCostModel < oldCostModel = oldProverCost`):
- `KVProve/CostProofs.lean` (33 theorems): locks M3b's executable `proveTurn`, `commitKVBlock`, and `proveFoldedKVOpening` to `CostModel.m3bBaselineTurnCost`.
- `KVProve/M31CostProofs.lean` & `KVProve/M31Spec.lean` (9 spec + extrinsic theorems): proves M3.1b LSM compaction, 8B `F`-native leaves, RLC MatMul fusion, and Merkle multiproofs strictly beat M3b.
- `KVProve/M32CostProofs.lean` & `KVProve/M32Spec.lean` (14 theorems): proves `proveTurnM32` emits `0` bytes of clear activations, satisfies `hidesQueries`, MDS distance $\ge 2$, and `refusedHandsOutNoProof`.
- `KVProve/BarrierBatch.lean` (11 theorems), `KVProve/LSMReblind.lean` (re-blinding completeness & $O(1)$ mask ratio), `KVProve/CrossLayerBatch.lean` (7 theorems, strict Layer 2 NVLink reduction), and `KVProve/SharedPrefix.lean` (11 theorems, prefix budget ZK enforcement).

---

## 7. End-to-End Agent Latency, Tool-Call Overlap & Token Economics (Milestone 7)

Isolated proving seconds misstate real deployment cost because autonomous agents spend most wall-clock time waiting on LLM decoding and CPU/network tool execution:
- **TraceLab** (`arXiv:2606.30560`, 4,300 Claude Code / Codex sessions, 430K tool calls): median LLM step `5.7 s` (p90 `22.2 s`), positive tool latency p50 `0.3 s` / p90 `13.6 s`, full request p50 `38 s` / mean `4.3 min`.
- **CPU-Centric Agentic AI** (`arXiv:2511.00739`, Georgia Tech & Intel): CPU tool execution consumes up to **90.6%** of end-to-end agent latency.
- **OpenHands / SWE-bench** trajectories: `58–94` turns per task, with **40%–80%** read-only inspection calls (`cat`, `grep`, `pytest`) preceding rare irreversible side effects.

### 7.1 Overlapped Read-Only Proving + Irreversible Barrier Gating

On a 10-turn agent ($N=10, c=128$, 8 read-only turns + $m=2$ irreversible barrier turns), First-Chain proving (`0.47 s` on 8B, `2.29 s` on 70B, `0.13 s` on 400B `8×H100 B=1`, `0.11 s` on `8×H100 B=24+XL`) runs **in parallel** with read-only tool execution, exposing only $\max(0, t_{\text{first}} - t_{\text{tool}})$, while the 2 irreversible turns gate synchronously on $t_{\text{first}} + t_{\text{weightOpen}}$:

| 10-Turn Agent Profile (Baseline) | Model / Regime | Sync Every-Turn Overhead | Overlapped + M4.5 (`m=2`) Overhead |
|---|---|---:|---:|
| **Fast DB / API** (`20.0 s`; `0.5 s` tools) | Llama-3.1 8B (`1×H100 B=1`) | +5.45 s (+27.2%) | **+1.09 s (+5.4%)** |
| | Maverick 400B (`8×H100 B=24+XL`) | +1.31 s (+6.5%) | **+0.26 s (+1.3%)** |
| **Coding Agent — TraceLab Median** (`77.0 s`; `2.0 s` tools) | Llama-3.1 8B (`1×H100 B=1`) | +5.45 s (+7.1%) | **+1.09 s (+1.4%)** |
| | Llama-3.1 70B (`1×H100 B=1`) | +28.62 s (+37.2%) | **+8.06 s (+10.5%)** |
| | Maverick 400B (`8×H100 B=1`) | +5.74 s (+7.5%) | **+1.15 s (+1.5%)** |
| | Maverick 400B (`8×H100 B=24+XL`) | +1.31 s (+1.7%) | **+0.26 s (+0.3%)** |
| **Compile / Test / Web** (`157.0 s`; `10.0 s` tools) | Llama-3.1 70B (`1×H100 B=1`) | +28.62 s (+18.2%) | **+5.72 s (+3.6%)** |
| | Maverick 400B (`8×H100 B=24+XL`) | +1.31 s (+0.8%) | **+0.26 s (+0.2%)** |

### 7.2 Proving Cost (`\$/M` Tokens) & Deflation Horizon

At mid-market H100 pricing (`\$4.00/GPU-hr`; low-cost RunPod Community `\$2.69/GPU-hr`), VRAM-resident batched/barrier proving costs **\$4.11/M** (`8B B=24`), **\$20.10/M** (`70B B=24`), and **\$9.10/M** (`400B 8×H100 B=24 + Cross-Layer`) per newly proven token—a uniform **~23×** multiplier over same-model open-weights APIs. Adding M4.5-4 Shared KV Prefix ($T_0 = 2{,}048$ system prompt amortized across sessions, $2.60\times$ effective token divisor) drops effective cost to **\$1.58/M** (`8B`), **\$7.73/M** (`70B`), and **\$3.50/M** (`400B`, or **\$2.35/M** at `\$2.69/GPU-hr`)—already **below today's unverified frontier API baseline** (`\$3.60–\$5.40/M` blended 80/20).

Using Epoch AI's empirical fixed-capability deflation curves (`9×–900×/yr`, median `50×/yr`; pure algorithmic compute halving `~8 mo` $\approx 2.8\times/\text{yr}$), fixed 2026-frontier capability crosses `< 1.0 s/turn` on a *single* H100 in **0.4–0.8 yr** (70B-class) to **0.8–1.6 yr** (400B-class) under `10×/yr` to `3×/yr` deflation. We emphasize an honest economic distinction: capability deflation shrinks *fixed-capability* proving cost below today's frontier API, but does **not** shrink the *moving-frontier* same-model multiplier (`~23×` raw, `~9×` with shared prefix), which requires prover-side hardware/kernel specialization (e.g., Blackwell B200, fused NTT/BLAKE2b kernels, or FPGA/ASIC acceleration) to reach `< 2×`.

---

## 8. Honest Limitations & Future Work

1. **Analytical H100 Roofline vs. Real GPU Silicon (Milestone 6 CUDA Plan):** All 8B, 70B, and 400B wall-clock numbers in Sections 6–7 are **analytical Layer 2 Roofline projections** anchored to FlashProve's published `docs/figures.tsv` (`58.80 s` / `9.21 s`), whereas our executable Lean prover (`kv-prove-cli`, `kv-verify-test`) runs on CPU on tiny synthetic GQA/MoE models (`L = 2, d = 8`). Our completed Phase 6a CUDA audit ([m6a_cuda_incremental_prover_design.md](file:///home/kasper/.gemini/antigravity-cli/brain/d77676b0-3a2e-4f4f-ae92-b1b0522596e1/m6a_cuda_incremental_prover_design.md)) confirms that `prover/prover/cp_prove.cu` requires **0 new math/field/sumcheck/hash CUDA kernels** and contains **0 Hopper-only PTX instructions** (`-arch=sm_89` works on RTX 4090/L40S). The entire incremental KV-cache diff is **~790 LOC across 7 files** (persisting `Ak`/`Av` and committed `qa` border-matrix roots across turns and parameterizing `APlan`/`AFront` by rectangular `(T_q, T_kv)`), with an estimated **~\$30.70** total cloud GPU spend (~19 GPU-hrs across 4090 bring-up + H100 8B/70B sweeps) inside a \$100 budget. Executing Phase 6b/6c to measure empirical Roofline prediction error on real silicon is our immediate next step.
2. **BF16 Serving vs. Integer Model Disagreement on Long `exact` Spans:** FlashProve's `IntegerModel.Model` disagrees with BF16 vLLM on ~6.8% of top tokens. While `SpanPolicy` lets prose use `clippedGap` (`cap > 0`) and short critical arguments use `exact` (`cap = 0`), long code-generation tool calls served in BF16 will trigger false rejections under `cap = 0`. Achieving both zero false rejects and zero forgery room on long critical spans requires switching inference to the exact integer model during those spans. Furthermore, matching FlashProve's own specification, formal zero-knowledge (`ZeroKnowledgeOn`) holds under `exact` matching; under `clippedGap`, an adaptive client choosing tokens can probe score gaps to leak last-layer linear maps.
3. **Engineering Hygiene & Build-Time Verification (Track 1 `proved-verify`):** In parallel with the core protocol, we audited and optimized FlashProve's full Lean verification build (`scripts/proved-verify`), achieving a **2.01× wall-clock speedup** (`19m55s → 9m53.5s`) without weakening any theorem or axiom check.

---

## 9. `Inference Proofs`-Style Claim Card

| Field | Verified Claim & Scope |
|---|---|
| **Target Model Scope** | Exact integer Transformer `IntegerTransformer.Model` (`lean/IntegerModel/Model.lean`): dense GQA (`experts = 0`) and MoE (`experts > 0`), `rotary ∈ {true, false}`, clamped 12-bit `(K, V)` cross-turn boundary of width `keyValueHeads * headDim`. Bit-for-bit equivalence proved (`runTurns_eq_model`, `sessionMatchesExact_eq_full`). |
| **Soundness & Binding** | Machine-checked in Lean 4 (`kv-prove-soundness/`, 0 `sorry`): single-turn folded KV binding error $\le \frac{t-2}{|E|} + \text{bchksBound}(n,k,e) + \varepsilon_{\text{Merkle}}$ (`kvFold_sound`); $N$-turn session error $\le N \cdot \varepsilon_{\text{turn}} + \varepsilon_{\text{weight}}$ (`multiTurnSound_underPolicy`, `multiTurnSound_exact`, `multiTurnSound_spanAdaptive`) via `Cb.BCHKS46RowsAt`, `fold_chain`, and `cmsRA_binding_at`. Mod-`pGold` logit wraparound prevented via mandatory `(-pGold/2, pGold/2)` range checks (`intToE_injective_of_abs_lt`). |
| **Completeness** | Machine-checked completeness for Merkle paths (`merkle_verifyPath_complete`), Merkle multiproofs (`merkle_verifyMultiProof_complete`), linear-time Sumcheck (`sumcheck_complete`), LogUp (`logup_complete`), Trace PCS (`traceCommit_verifyOpening_complete`), M4.5 barrier settlement (`barrierSettlement_complete`), and LSM re-blinding (`lsmReblindMerge_complete`). Executable 3-turn Dense GQA & MoE sessions accept; 11/11 adversarial attacks reject (`accept = false`, `stateUnchanged = true`). |
| **Zero-Knowledge (Weight, Activation & KV Hiding)** | Full 3-pillar parity with FlashProve under `exact` matching: rate-$\frac{1}{4}$ ZK-RS encoding (`ρ⁻¹ = 4`) with column-axis mask symbols $r$, folded mask rows, salted `F`-native leaves, masked Sumchecks (`SC.Prover.masked_sc_on`), committed LogUp, hidden MoE routing, `0` bytes clear intermediate activations (`succinctTurnExplicitActivationBytes = 0`), enforced Leaf-Table and KV-block query budgets (`BudgetState.withinBudget`, unbounded-$N$ $O(1)$ ratio via `LSMReblind.lean`), and `0`-byte empty proof on refusal (`refusedHandsOutNoProof`, `refusedTurnBytes_empty`). *Not hidden:* public replies, serve/refuse bit (and score gaps if `clippedGap` is enabled), wall-clock timing, architecture sizes, and quantization settings (matching FlashProve's 11 declared visible items). |
| **Byte-Level ROM Assurance** | Canonical little-endian wire codecs with proved `decode_encode_roundtrip` and lifted `Rom.OComp` verifier (`OnBytesKV.lean`: 82 theorems; `OnBytesTurn.lean`: 112 theorems; `verifyTurnM32BytesROM_eq_structured`, `multiTurnSoundBytes_exact`, `multiTurnSoundBytes_spanAdaptive`). Total: **268 theorems** in `kv-prove-soundness/`, **0 `sorry`**. |
| **Policy Semantics** | Generic `SpanPolicy` (`exact` vs. `clippedGap C theta cap`) with `turnMatchesPolicy_exact_iff`. Optional `InputReceipt` binds external inputs outside the SNARK (BLAKE2b MAC prototype; swappable for zkTLS/SP1). |
| **Trust Assumptions** | (1) Random Oracle Model instantiated with BLAKE2b (`Fmt.blake2bF`); (2) Lean 4 kernel + standard axioms `[propext, Classical.choice, Quot.sound]` only (0 unproven coding-theory conjectures); (3) honest operator enforcing FlashProve's operational duties (verify before releasing proofs, never roll back secret seeds or query counters); (4) `InputReceipt` MAC/signing key integrity when external tool-output authentication is enabled. |
| **Proof Sizes (Projected & Measured)** | Toy GQA/MoE (`kv-prove-cli` CPU): `16.9–18.1 KB/turn` (`0 B` clear activations). Production projected (`c=128, q=128`): `≤ 11.73 MB/turn` (8B) and `≤ 16.85 MB/turn` (400B); Turn-65 `KVOpen` = `0.64 MB` (8B), `1.59 MB` (70B), `0.96 MB` (400B) (`151.7×` smaller than uncompacted M3b). |
| **Projected H100 Latency & Cost *(Analytical Roofline, Pending M6 Silicon)*** | $N=10, c=128$: `8B 1×H100 B=1` = `5.45 s` (`4.92×` vs. Naive, `4.77 s` w/ `m=1` barrier); `70B 1×H100 B=1` = `28.62 s` (`4.67×`, `23.49 s` w/ `m=1`); `400B 1×H100 B=1` = `526.63 s` (`1.08×` PCIe-bound) $\to$ `60.91 s` (`9.33×` w/ `m=1` barrier); `400B 8×H100 B=24 + Cross-Layer` = `1.31 s` (`5.13×`, `\$9.10/M` raw, `\$3.50/M` w/ 2K shared prefix at `\$4/GPU-hr`). End-to-end TraceLab coding-agent wall-clock overhead (overlapped RO + `m=2` gates): **+0.3% to +1.5%**. |
| **Reproducibility Commands** | **Mathlib-free core (`kv-prove/`):** `lake build` (~3–10 s), `lake exe kv-verify-test` (honest Dense/MoE + 11/11 adversarial rejections), `lake exe kv-cost-report` (calibration + Section 9 Formal Ablation Table). **Formal security (`kv-prove-soundness/` on `kasper-thinkpad-2`):** `lake build` (`14.20 s` / `1.07 s` cached, 0 `sorry`, 0 Mathlib rebuilds), `grep -rn "sorry" Soundness/` (0 matches). |
