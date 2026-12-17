# FlashProve vs. `kv-prove`: Unflinching Security, Zero-Knowledge & Requirements Parity Audit

> [!CAUTION]
> **Verdict:** Milestone 3b (`kv-prove-m3b`) has **0% Zero-Knowledge / Weight Hiding** and **broken cryptographic soundness at scale** (unencoded matrices have minimum distance $1$, so sampling 16 columns catches a 1-entry forgery with probability $\approx 1.5\%$, not $1 - 2^{-128}$). Worse, the frozen Milestone 3.1a (`M31Spec.lean`) and Milestone 3.2a (`M32Spec.lean`) wire-format specs **still violate Zero-Knowledge** in five distinct ways (unencoded raw column leaves, unmasked folded rows, unblinded Sumchecks, clear LogUp multiplicities/`activeTable`/`limbsHi`, and clear MoE `chosenExperts`/`gatingWeights`). Fixing this is mandatory before Milestone 3.2b and Milestone 4.

---

## 1. What FlashProve Actually Formalizes in Lean 4 (Ground Truth)

Anthropic's FlashProve Lean library (`lean/AtFullSide/Face/TheSixLines.lean`, `lean/E2E/ThreeAtOneProtocol.lean`, `lean/THEOREM.md`) formally proves **six top-level theorems** about one compiled non-interactive argument system `compile (flashProve setup)` in the Random Oracle Model (ROM), resting on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`) and **zero** unproven coding-theory conjectures.

### 1.1 The Three Pillars (and Six Top-Level Theorems)

| Pillar | Interactive Level (IOP, before hashing) | Compiled ROM Level (`AtFullSide/Face/TheSixLines.lean`) | Exact Bound & Scope |
|---|---|---|---|
| **(a) Soundness & Binding** | `IndexKnowledgeSoundIOP` in `ThreeAtOneProtocol` (`lean/E2E/SoundAsIOPAtFiles.lean`); probability $< 2^{-79}$ before hashing (`67,391 × 2^-96`) | `sound` (via `VerifierAndGoals.AtTheName.sound_of_verify_at` in `lean/Johnson/Goal/Skeleton/SoundOfVerifyAt.lean`) & `soundAndBinding` (`lean/AtFullSide/Face/FinalBindingAtTheValue.lean`) | False accept $\le q/2^{124} + 2^{-101}$ (`sound`), binding $\le q/2^{124} + 2^{-100}$ (`soundAndBinding`), for $q$ total ROM queries, exact match, one extractor for both. |
| **(b) Completeness** | `CompleteIOP` / `CompleteOnServedRequests` (`lean/E2E/CompleteAsIOPAtFiles.lean`, `completeOnServedRequests_at_every_files_in_use`) | `completeOnCanServe` (`CompleteOn`, `lean/VerifiableInference/Steps.lean`) & `completeAtWellFormedRequests` (`ProofAcceptedWhere`) | Honest proof rejected with prob $\le 2^{-41}$ (IOP) / $\le 2^{-40}$ (compiled ROM) on every well-formed `CanServe` request whose claimed output is the integer model's greedy output. |
| **(c) Zero-Knowledge (Weight & Activation Hiding)** | `HonestVerifierZeroKnowledge` (`lean/VerifiableInference/Final/ZeroKnowledgeBeforeHashing.lean`) & `ZeroKnowledgeOnServedRequests` (`lean/VerifiableInference/Final/ZeroKnowledgeAtTheProtocol.lean`, `zkOnServedRequests_inScope`) | `zeroKnowledgeOnCanServe` (`ZeroKnowledgeOn`), `refusedHandsOutNoProof` (`HandsOutNoProof`), `repliesFit`, and corollary `zeroKnowledgeAtEveryRequest` (`FinalZeroKnowledgeOneBit`, `lean/AtFullSide/CompletenessAndZeroKnowledge/OneBitAtHonestProversAndSettings.lean`) | Statistical distance $\le 2^{-154}$ for up to **$2^{64}$ verifier ROM queries** and **$688{,}127$ replies** on one leaf table ($\le 2^{-135}$ across the full life of $710{,}324$ leaf tables $\times 688{,}127$ runs). Simulator sees **zero weights** — only public files, requests, and 1 bit per request (`served` or `refused`). |

### 1.2 How FlashProve's Zero-Knowledge & Mask-Code Mechanism Works

FlashProve achieves weight and activation hiding through **five interlocking mechanisms** (documented in `docs/protocol.md` §5–§7 and formalized in `Code/Facts.lean`, `Blocks/SumCheckBlock.lean`, `Blocks/LookupSim.lean`, `Ior/Masked.lean`):

1. **Zero-Knowledge Reed–Solomon Encoding (`Code/Facts.lean`):** Every row of a committed table (weight table or trace table) appends $r$ uniform random **mask elements** to the message vector before Reed–Solomon encoding. By `Enc.hides_iff_ontoUpTo` and `Enc.Props.hides_table`, **any** subset $S$ of at most $b = r$ opened columns has the **exact uniform distribution** over $F^{S \times R}$, independent of the weights/activations.
   - For a leaf weight table, $b = 44{,}040{,}191$ columns (`62` for the link proof + `688,127 × 64` for online runs, **zero slack** — proved sharp by `not_hidE_own`).
   - For a trace table opened once, $r$ equals the exact number of columns opened in that proof (e.g., `219` random values for `219` opened positions).
2. **Salted Merkle Trees (`docs/protocol.md` §5.2):** Every column leaf in every Merkle tree includes a fresh secret 32-byte salt so unopened leaves cannot be brute-forced or dictionary-tested.
3. **Out-of-Domain (OOD) Samples with Dedicated Pads (`docs/protocol.md` §5.5, §7):** Every committed table publishes OOD answers (multilinear evaluations at a random point) to disambiguate list-decoded codewords up to the Johnson radius. Each OOD answer is masked by a fresh uniform **pad** (one-time pad in $E$).
4. **Blinded Sumchecks & Blinded Lookups (`Blocks/SumCheckBlock.lean`, `Blocks/LookupSim.lean`):**
   - In every Sumcheck round, the prover masks every sent scalar with a fresh pad from a committed mask vector (`SC.Prover.masked_sc_on`); the verifier tracks running *affine forms* (`SC.nextForm`) and checks the masked linear combination at the end.
   - Lookups (including multiplicities and table checks) never reveal raw multiplicities or active lookup sets; every intermediate message is masked (`Blocks/LookupSim.lean`), and every oracle is blinded (`allBlinded_atFiles`).
5. **Refusal Discipline & Operational Hiding Conditions (`docs/what-is-not-hidden.md`, `docs/how-hiding-is-checked.md`, `lean/VerifiableInference/Final/ZeroKnowledgeBeforeHashing.lean`):**
   - `refusedHandsOutNoProof`: On any refused request (ill-formed, range overflow, or non-matching output), the prover outputs **only the empty proof** (zero partial trace/masks).
   - **Private stops** (aborts depending on secrets, e.g., `smallness` range check K8) are bounded in measure ($\le 2^{-174}$ online, $0$ offline/link).
   - **Operational conditions:** (i) honest production build (not `-public-weights` or test seed), (ii) provider enforces the 13 operator duties — critically **Duty 6** (run `cp_verify` on every proof before releasing any response, because a rejected proof can leak unmasked linear forms in weights) and **never restore/copy the secret key directory or roll back leaf-table counters**, (iii) fresh secret seed + ChaCha20 key schedule, (iv) no hardware faults dropping masks silently.

### 1.3 What FlashProve Explicitly Does *Not* Hide (`docs/what-is-not-hidden.md`)

Even when everything works as designed, FlashProve declares **11 visible items** (and does not claim the list is exhaustive):
1. **Each reply** (and the unmasked next token if the checked range reaches the window end).
2. **Whether a request was served or failed** (1 bit under `exact` match; under `clippedGap`, a client choosing tokens can measure hidden score gaps and extract the last layer up to a linear map).
3. **Wall-clock time** (depends on MoE expert routing, batch size, and failures — excluded from the Lean theorem).
4. **Model architecture and all tensor sizes** (layers, widths, experts, vocabulary, window length).
5. **Settings fitted to the weights** (`KL.bin` quantization scales and fitted lines of `policy.txt`, ~3 KB total).
6. **That `cp_commit`'s checks passed** (weights lie in declared ranges).
7. **That a batch failed or the service stopped.**
8. **Service volume and schedule** (leaf table index in each proof; stops/rotations reveal batch count).
9. **Batch-mates** (the shared chain is identical across proofs in one batch).
10. **File lengths, batch slot positions, and PoW nonces.**
11. **Masked OOD sums of the weights** (public forever; safe only while the seed is secret and never reused).

---

## 2. Brutal Gap Audit of Our Current `kv-prove/` vs. FlashProve

Every single cryptographic component in `kv-prove-m3b` (`kv-prove-m3-05`), `M31Spec.lean` (`kv-prove-m3-1a`), and `M32Spec.lean` (`kv-prove-m3-2a`) was inspected line by line. **None of them currently achieves Zero-Knowledge.**

| Component / File | What Our Code Currently Does | Exact Security / ZK Violation | Severity |
|---|---|---|---|
| **`Verifier.lean` & `LayerProof.lean`** (`TurnProof`, `LayerTurnProof`, `RMSNormProof`, `HeadWitness`) | Sends `embedded : Matrix`, `logits : Matrix`, `attnNorm.{sumSquares, roots, reciprocals, quotients, out}`, `queryProducts`, `keyProducts`, `valueProducts`, `wideQuery/Key/Value`, `query/key/value`, `heads : Array (Array HeadWitness)` (raw `scores`, `exponentials`, `mix`, `out`), `woProducts`, `attnOut`, `ffnNorm`, `gateProducts`, `upProducts`, `activation`, `up`, `downProducts`, `layerOut` **all in the clear**. | **Total activation & weight leakage.** Sending full-vocab `logits : Matrix` lets Bob extract the entire `W_head` matrix directly; sending `embedded` + every layer's pre/post-MatMul activations lets Bob solve linear systems for **every weight matrix $W_q, W_k, W_v, W_o, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$** in a handful of turns! | **CRITICAL** |
| **`WeightCommit.lean`** (`WeightOpeningProof`, `WeightRowOpeningProof`) | Commits **unencoded** weight columns in `MerkleTree`. `verifyWeightOpening` opens raw `colVals : Array E` directly (and opens **all** columns whenever `paddedCols ≤ numQueries`!) and sends an unmasked `foldedRow = evalMLE W[:, j] rRow`. `WeightRowOpeningProof` sends raw `claimedRow` of `embedding` in the clear. | **(1) Zero hiding:** Every queried column directly reveals raw weight entries! **(2) Broken soundness at scale:** Without RS encoding + proximity test + OOD sample, a matrix has distance $1$; flipping 1 entry in a 1,024-column matrix passes 16 random column queries with probability $(1023/1024)^{16} = 98.4\%$! **(3) No Anchor → Leaf Table architecture** or query counter. | **CRITICAL** |
| **`KVCommit.lean`** (`commitKVBlock`, `FoldedKVOpeningProof`) | Appends `blindingRows` as extra rows at the bottom of an **unencoded** matrix, then opens raw column vectors `blockCols[b]` containing both real `(K, V)` rows and blinding rows, plus an unmasked `combinedRow`. | **(1) Blinding rows do nothing!** Opening a column reveals every real `(K, V)` entry in that column in the clear — appending rows at the bottom does **not** mask real rows without RS encoding along the row/column axis and a folded-row mask! **(2) Broken soundness** (distance $1$ without RS encoding). **(3) No repeated-opening query counter** across Turns $2 \dots N$. | **CRITICAL** |
| **`Sumcheck.lean`** (`proveSumcheck`, `RoundPoly`) | Sends exact, unblinded degree-2 round polynomials `g(X) = c0 + c1·X + c2·X²` for $\sum A(x)B(x)$. | **Zero-Knowledge leak:** Unmasked round polynomials leak partial inner products of secret weights and secret activations at every round (e.g., `g(0)` and `g(1)` reveal exact half-hypercube sums). | **HIGH** |
| **`Lookup.lean`** (`LogUpProof`, `ActiveTableLogUpProof`, `Fits16LogUpProof`) | Sends `multiplicities : Array Nat` in the clear, `activeTable` (exact distinct lookup pairs!) in the clear, `limbsHi` (high limbs of activations!) in the clear, and runs unblinded `lhsSumcheck`/`rhsSumcheck`. | **Severe activation histogram leakage:** Exposes exact frequency distributions of every `EX`, `SiLU`, `sigmoid`, and 12-bit clamp value, plus the exact set of distinct activations and all high limbs! | **HIGH** |
| **`M31Spec.lean`** (`FLeafMerkleTree`, `KVCompactionMergeProof`) | Switches leaves from `E` (24B) to `F` (8B) and adds binary LSM compaction, but leaves are still **unencoded raw `F` columns** (`blockCols : Array (Array F)`), and `KVCompactionMergeProof` sends unmasked `foldedLeftRow`, `foldedRightRow`, `foldedMergedRow`. | **Still leaks raw past KV entries and unmasked folded KV rows** on every opening and every LSM merge; still lacks RS encoding + proximity test + fresh re-blinding mask-budget accounting. | **CRITICAL** |
| **`M32Spec.lean`** (`TraceCommitment`, `TraceOpeningProof`, `MoERouterProof`, `SingleExpertFFNProof`) | Removes raw `Matrix` fields (great for succinctness!), **but**: (1) `TraceOpeningProof` opens raw unencoded `colLeaves : Array (Array F)` and unmasked `combinedRow`; (2) `MoERouterProof` sends `chosenExperts : Array Nat` and `gatingWeights : Array Int` **in the clear**; (3) `SingleExpertFFNProof` exposes `expertIdx : Nat` **in the clear**; (4) still embeds `ActiveTableLogUpProof` and `Fits16LogUpProof` with clear `activeTable` / `limbsHi`. | **Five distinct ZK leaks remain in M3.2a:** (1) raw unencoded trace columns, (2) unmasked `combinedRow`, (3) clear MoE expert routing indices & sigmoid gating weights (leaks router weights $W_{\text{router}}$ directly!), (4) clear LogUp multiplicities/`activeTable`/`limbsHi`, (5) unblinded Sumchecks. | **CRITICAL** |
| **`Verifier.lean` & `Policy.lean`** (Operational & Policy) | (1) `verifyTurn` checks `spanMatchesProvedLogits` on clear `proof.logits`; (2) increments `st.budget.consumeLeafBatches 1` but **never checks `st.budget.withinBudget`**; (3) no `refusedHandsOutNoProof` empty-proof discipline; (4) `clippedGap` score-gap leakage not gated by front-end rules; (5) variable chunk lengths / padding not normalized. | **(1) Policy check leaks logits;** **(2) Budget counter is dead code** (never halts when exhausted); **(3) No refusal hiding**; **(4) `clippedGap` without exact-match restriction breaks formal ZK** (just as FlashProve's Lean ZK theorem requires `exact` match). | **HIGH** |

---

## 3. FlashProve Lean Modules We Can Directly Reuse for Zero-Knowledge (Milestone 4)

We do **not** need to build Zero-Knowledge proof infrastructure from scratch in Lean 4. FlashProve's cached `.olean` library (`kasper-thinkpad-2`) already contains battle-tested, Mathlib-backed ZK modules that compose cleanly with our Milestone 4 soundness layer:

| Layer | Exact FlashProve Module Path | Key Definitions & Theorems to Reuse | How `kv-prove-soundness` Uses It |
|---|---|---|---|
| **1. ZK RS Encoding & Table Hiding** | `lean/Code/Facts.lean`<br>`lean/Code/RS.lean`<br>`lean/Code/QueryUniform.lean` | `Enc.hides_iff_ontoUpTo`, `Enc.Props.hidesE`, `Enc.Props.hides_table`, `Enc.Props.hidesE_table`, `le_of_hides` | Directly proves that any $b \le r$ opened columns of an RS-encoded weight table, trace table, or KV block (across Turns $2 \dots N$) are **exact uniform** over $F^{S \times R}$. |
| **2. Blinded Sumcheck & Lookup Simulators** | `lean/Blocks/SumCheckBlock.lean`<br>`lean/Blocks/LookupSim.lean`<br>`lean/Blocks/HvzkKit_rs.lean`<br>`lean/Blocks/PfrHVZK_rs.lean` | `SC.Prover.masked_sc_on`, `SC.nextForm`, `Lk.cs*` simulators, `dview_congr_rs`, `map_unif_four_rs` | Proves exact HVZK simulation for every masked Sumcheck, masked LogUp, and folded proximity test in a turn proof. |
| **3. Masked IOR Composition** | `lean/Ior/Masked.lean`<br>`lean/Ior/KnowCollRulesMaskSeq.lean`<br>`lean/Ior/LinkVMasked.lean`<br>`lean/Ior/BatchSeqZk.lean` | `MaskData`, `Honest.MM`, `GoodM`, `MaskLink.OK`, `MaskDataV` | Composes per-layer / per-turn masked sub-protocols sequentially while preserving exact simulation and private-stop bounds. |
| **4. IOP-Level HVZK & Commitment Life** | `lean/VerifiableInference/Final/ZeroKnowledgeBeforeHashing.lean`<br>`lean/VerifiableInference/Final/ZeroKnowledgeAtTheProtocol.lean`<br>`lean/VerifiableInference/Final/ZeroKnowledgeLaws.lean` | `ExactOutsideStops`, `PrivateStopsAtMost`, `Budget`, `RunByRun`, `WholeView`, `HonestVerifierZeroKnowledge`, `WholeLife`, `ZeroKnowledgeOnServedRequests`, `TwoIndicesServeOneRequest` | Generalizes `commitmentLife` from `(offline, link, online)` to `(offline, link, turn_1 .. turn_N)` with per-KV-block query budgets $B_{\text{KV}}$! |
| **5. ROM Compiler Lifting (IOP → Non-Interactive ZK)** | `lean/VerifiableInference/Final/CompilerTheorems.lean`<br>`lean/VerifiableInference/Final/CompilerTheoremsAtVerify.lean`<br>`lean/Compile/GluePrivacy.lean`<br>`lean/Compile/MerkleRom.lean` | Lifts `HonestVerifierZeroKnowledge` + salted Merkle ROM hiding to `ZeroKnowledgeOn (compile input)` | Lifts our multi-turn IOP HVZK theorem to full non-interactive ROM Zero-Knowledge against any adaptive verifier with $\le Q$ hash queries! |
| **6. Top-Level ZK Statements & Refusal Discipline** | `lean/VerifiableInference/MoreStatements.lean`<br>`lean/VerifiableInference/AtEveryRequestGuards.lean`<br>`lean/AtFullSide/Face/TheSixLines.lean`<br>`lean/Johnson/CompletenessAndZeroKnowledge/SlotBudget.lean` | `ZeroKnowledgeOn`, `ZeroKnowledgeBelowWhere`, `HandsOutNoProof`, `zeroKnowledgeFollowsFromOn`, `TableBudgetFits` | Gives us the exact 3-pillar top-level statement (`SoundAndBinding` + `CompleteOn` + `ZeroKnowledgeOn` + `HandsOutNoProof` + `RepliesFit`) achieving **true parity** with FlashProve's `TheSixLines.lean`! |

---

## 4. Concrete Remediation Plan (Milestone 3.2 & Milestone 4)

### 4.1 Cryptographic Fixes in `kv-prove/` (Before/During Milestone 3.2b)

To make `kv-prove/` **genuinely Zero-Knowledge** (hiding weights, activations, MoE routing, AND past KV caches) AND **cryptographically sound at scale**:

1. **Zero-Knowledge Reed–Solomon Encoding + OOD Samples on All Committed Tables (`Crypto.lean`, `WeightCommit.lean`, `KVCommit.lean`, `TraceCommit.lean`):**
   - Replace raw column commitments with **RS-encoded rows** (`blowup = 4`) where every row appends $r$ fresh uniform random mask symbols *before* RS encoding:
     - **Trace table $C_{\text{trace}}^{(t)}$:** $r_{\text{trace}} \ge q$ (opened once per turn).
     - **KV block $C_{\text{KV}}^{(t)}$:** $r_{\text{KV}} \ge Q_{\text{block}}$ (where $Q_{\text{block}}$ is the block's lifetime column-opening budget; see §6.1).
     - **Weight table $C_M$ (Anchor + Leaf Table):** $r_{\text{weight}} \ge q_{\text{link}} + B_{\max} \cdot q$ with a persistent per-leaf-table counter enforced inside `verifyTurn` (and prover halts before exceeding `leafTableMaxBatches`).
   - Add **one-time-padded OOD samples** and **folded-row mask rows** (`combinedRow = maskRow + ∑ α^b · row_b`) so opening `combinedRow` in a proximity test leaks zero linear combinations of weights, trace, or past KV rows.
2. **Blinded Sumchecks (`Sumcheck.lean`):**
   - Upgrade `proveSumcheck` / `verifySumcheck` to FlashProve's masked Sumcheck (`Blocks/SumCheckBlock.lean`): commit a random mask polynomial $h(X)$ (or mask scalars per round) in $C_{\text{trace}}^{(t)}$, prove $\sum (A(x)B(x) + \rho \cdot h(x)) = v + \rho \cdot H$ (or pad each round polynomial scalar and verify the affine form at the end).
3. **Blinded LogUp (`Lookup.lean`):**
   - **Delete** clear `multiplicities : Array Nat`, clear `activeTable`, and clear `limbsHi` from `LogUpProof`, `ActiveTableLogUpProof`, and `Fits16LogUpProof`.
   - Commit multiplicities, inverse denominators, and high limbs as blinded columns inside `C_trace^(t)`, and prove the rational-sum identity $\sum 1/(\gamma - a_i) = \sum m_j/(\gamma - t_j)$ via blinded Sumcheck against `C_trace^(t)`!
4. **Zero-Clear-Activation `SuccinctTurnProof` + Blinded MoE + Blinded Output Policy (`M32Spec.lean` → `TraceCommit.lean`, `LayerProof.lean`, `Verifier.lean`):**
   - Remove clear `chosenExperts : Array Nat`, clear `gatingWeights : Array Int`, and clear `expertIdx : Nat` from `MoERouterProof` / `SingleExpertFFNProof`. Prove expert selection and sigmoid gating inside `C_trace^(t)` via blinded one-hot selector / lookup constraints (matching FlashProve's `OnBytes/Model/LayerLayout.lean` `sel, lr, rl` tensors).
   - Remove clear `logits : Matrix` from `TurnProof`. Prove `exact` argmax (or `clippedGap` cost bounds) inside the blinded output-head segment, revealing **only** the public checked output tokens (and next token if applicable).
5. **Enforce Budget Checks & Refusal Discipline (`Verifier.lean`, `Prover.lean`):**
   - Enforce `st.budget.withinBudget` (and per-KV-block remaining opening budget) as a hard gate in both prover and verifier.
   - Enforce `refusedHandsOutNoProof`: if any range check, policy check, or budget check fails, `proveTurn` returns an empty refusal token (zero partial proof bytes).

### 4.2 Milestone 4 Additions (Achieving True 3-Pillar Parity in Lean 4)

Extend `kv-prove-soundness/` (Milestone 4a–4c) from a 1-pillar (Soundness-only) formalization to a **3-pillar formalization** matching FlashProve's `TheSixLines.lean`:

1. **Pillar 1 — Multi-Turn Soundness & Binding (`MultiTurnSound.lean`):** Existing Milestone 4b–4c plan (`BCHKS46RowsAt`, `fold_chain`, `cmsRA_binding_at`, `Rom.OComp`). Now genuinely backed by RS distance amplification + OOD samples!
2. **Pillar 2 — Multi-Turn Completeness (`MultiTurnComplete.lean`):** Prove `CompleteOn` for `proveTurn` / `verifyTurn` on all `CanServe` multi-turn sessions (extending Milestone 3a/3b's `sumcheck_complete` and `logup_complete` to full RS + masked Sumcheck + blinded LogUp + LSM compaction).
3. **Pillar 3 — Multi-Turn Zero-Knowledge / Weight & KV Hiding (`MultiTurnZK.lean`):**
   - **IOP HVZK:** Instantiate FlashProve's `Code/Facts.lean` (`Enc.Props.hides_table`), `Blocks/SumCheckBlock.lean` (`masked_sc_on`), `Blocks/LookupSim.lean`, and `Ior/Masked.lean` (`Honest.MM`) to prove `RunByRun` and `WholeView` (`ZeroKnowledgeBeforeHashing.lean`) across $N$ sequential turns, explicitly tracking **both** the Leaf-Table query budget ($B_{\text{leaf}}$) and each KV block's repeated-opening mask budget ($Q_{\text{KV}}$).
   - **ROM Lifting:** Apply `VerifiableInference/Final/CompilerTheorems.lean` to lift multi-turn HVZK to `ZeroKnowledgeOn` in the Random Oracle Model (for `exact` span policies; explicitly documenting `clippedGap` score-gap leakage in the Claim Card, matching FlashProve).
   - **Refusal & Budget Lemmas:** Prove `refusedHandsOutNoProof` (`HandsOutNoProof`) and `repliesFit` (`TableBudgetFits` for both leaf tables and LSM-compacted KV blocks).

---

## 5. Summary Parity Matrix: FlashProve vs. `kv-prove`

| Security / Formal Property | Anthropic FlashProve (Ground Truth) | `kv-prove` Now (M3b / M3.1a / M3.2a) | `kv-prove` After Remediation (M3.2b + M4) |
|---|---|---|---|
| **Intermediate Activations Hidden** | Yes (blinded RS trace PCS, zero clear matrices) | **NO** (M3b sends all matrices in clear; M3.2a still opens raw unencoded trace columns) | **Yes** (RS-encoded + masked `C_trace^(t)`, zero clear matrices) |
| **Weight Table Hiding (Repeated Openings)** | Yes (Anchor + Leaf Tables, RS mask codes, $44{,}040{,}191$ col budget = $688{,}127$ batches, salted Merkle, padded OOD) | **NO** (raw unencoded weight columns, no OOD, no Leaf Tables, dead budget check) | **Yes** (Anchor + Leaf Tables, RS mask codes, padded OOD, enforced counter) |
| **Past KV-Cache Hiding (Multi-Turn)** | N/A (single-turn static prefill) | **NO** (raw unencoded KV columns; bottom blinding rows leak real rows; unmasked folds) | **Yes** (RS mask codes + wide-row packing / LSM re-blinding + folded-row masks) |
| **Blinded Sumcheck & Blinded LogUp** | Yes (`Blocks/SumCheckBlock.lean`, `Blocks/LookupSim.lean`) | **NO** (unblinded `Sumcheck.lean`; clear `multiplicities`, `activeTable`, `limbsHi`) | **Yes** (masked Sumcheck scalars + committed blinded LogUp multiplicities/limbs) |
| **MoE Router & Expert Hiding** | Yes (routing proved inside blinded trace; only timing leaks) | **NO** (`M32Spec.lean` sends `chosenExperts`, `gatingWeights`, `expertIdx` in clear) | **Yes** (blinded selector & sigmoid lookup inside `C_trace^(t)`) |
| **Output Logits & Policy Hiding** | Yes (`exact` match proved in blinded head; `clippedGap` documented leak) | **NO** (`logits : Matrix` sent in clear; policy checked on clear logits) | **Yes** (policy proved inside blinded head; `exact` formal ZK, `clippedGap` documented) |
| **Refusal Hiding (`refusedHandsOutNoProof`)** | Yes (empty proof on refusal, proved in Lean) | **NO** | **Yes** (empty proof on refusal, proved in Lean) |
| **Cryptographic Soundness at Scale** | Yes (RS + Johnson-radius list decoding + OOD, $\le q/2^{124} + 2^{-101}$) | **BROKEN** (unencoded distance-1 columns: 1-entry forgery passes 16 queries with 98.4% prob) | **Yes** (RS + proximity test + OOD, reusing `BCHKS46RowsAt` + `cmsRA_binding_at`) |
| **Lean 4 Formal Proofs (3 Pillars)** | Soundness + Binding + Completeness + ZK (`TheSixLines.lean`, 3 axioms) | Soundness statements only (M4a, `sorry`); 0 ZK proofs | **All 3 Pillars** (Multi-Turn Soundness/Binding + Completeness + ZK, 3 axioms) |

---

## 6. Prover-Work & Proof-Size Efficiency Impact of Full Zero-Knowledge Hiding

### 6.1 Repeated-Opening Hiding: The Multi-Turn KV Mask Budget

In single-turn FlashProve, a trace table is opened **once**, whereas a leaf weight table $C_M$ is opened up to **$688{,}127$ times** using FlashProve's RS mask-code mechanism (`Code/Facts.lean`, `Enc.Props.hides_table`): each row of $k$ message elements appends $r$ uniform random mask elements **along the codeword (column) axis** before RS encoding, hiding any $b \le r$ opened columns across the table's entire lifetime. (In addition, a fresh random **mask row** blinds the folded linear combination in each proximity test so the folded vector itself reveals nothing.)

In our incremental multi-turn protocol, Turn 1's KV block $C_{\text{KV}}^{(1)}$ is opened across Turns $2 \dots N$ — up to **$N - 1$ times**! Suppose each turn opens $q = 64$ columns (matching FlashProve's online query count with PoW):

- **Total column openings on $C_{\text{KV}}^{(1)}$ over $N$ turns:** $Q_{\text{KV}}(N) = (N - 1) \cdot q$.
  - $N = 10$ turns $\implies Q_{\text{KV}} = 576$ mask symbols per row.
  - $N = 20$ turns $\implies Q_{\text{KV}} = 1{,}216$ mask symbols per row.
  - $N = 100$ turns $\implies Q_{\text{KV}} = 6{,}336$ mask symbols per row.

**The Trap (Naive 1-Token-Per-Row Layout) vs. The Fix (Wide Row Packing + LSM Re-Blinding):**

On Llama-3.1 8B, 70B, and Maverick 400B, a single token's K or V vector has width `kvWidth = keyValueHeads * headDim = 8 × 128 = 1,024`.
- **If you put 1 token per RS row ($k = 1{,}024$):**
  - At $N = 10$: $1{,}024 + 576 = 1{,}600 \to 2{,}048$ (**2×** KV block blowup).
  - At $N = 20$: $1{,}024 + 1{,}216 = 2{,}240 \to 4{,}096$ (**4×** KV block blowup).
  - At $N = 100$: $1{,}024 + 6{,}336 = 7{,}360 \to 8{,}192$ (**8×** KV block blowup — 87% of the block is masks!).
- **Fix A — Wide RS Row Packing (matching FlashProve's weight table!):** Pack multiple tokens/layers into a single wide RS row of width $k = 65{,}536$ (e.g., on Llama-3.1 8B at $c = 128$, one turn's KV cache has $32 \times 2 \times 128 \times 1{,}024 = 8.39\text{M}$ elements = $128$ rows of width $k = 65{,}536$). Now the per-row mask overhead is:
  - $N = 10$: $576 / 65{,}536 = \mathbf{0.88\%}$.
  - $N = 20$: $1{,}216 / 65{,}536 = \mathbf{1.86\%}$.
  - $N = 100$: $6{,}336 / 65{,}536 = \mathbf{9.67\%}$.
- **Fix B — Free LSM Re-Blinding (from Milestone 3.1's Binary LSM Compaction!):** Every time two level-$k$ KV blocks merge into a fresh level-$(k+1)$ block $B_{12}$, $B_{12}$ is encoded with **brand-new uniform randomness** (analogous to FlashProve's Link Proof). Consequently:
  - A level-$0$ block is opened **at most once** (on the next turn's merge) $\implies$ needs only $r_0 = 64$ mask symbols!
  - A level-$k$ block lives for at most $2^k$ turns before merging $\implies$ needs at most $r_k = 2^k \cdot 64$ mask symbols, while its data payload is $2^k\times$ larger — so with row width scaling with $2^k$, the **mask-to-data ratio stays constant ($\approx 1\text{--}2\%$)** for arbitrarily long sessions! And if a top-level block ever approaches its mask cap (e.g., $N > 1{,}000$), a single FlashProve Link Proof re-blinds it in $O(1)$.

### 6.2 Net Efficiency Impact vs. Naive Repeated FlashProve (Brutally Honest Numbers)

Here is the crucial architectural fact from inspecting `CostModel.lean`:

1. **`CostModel.lean` ALREADY pays for full RS encoding + Merkle hashing + KV blinding!**
   - `CostModel.lean` (`rsEncodingOps`, `blake2bMerkleHashes`, `kvCommittedRowsPerTurn`) **already** accounts for `rsBlowup = 4` RS encoding on *both* the full-layer trace and KV blocks, BLAKE2b Merkle hashing over all $4\times$ RS leaves, `kvMaskRowsPerBlock = 64` blinding rows per KV block (already a **1.5×** multiplier at $c = 128$, **5×** at $c = 16$), and FlashProve's empirical H100 calibration (`58.796 s`, `18.78 MB`) which already includes full ZK hiding!
2. **True incremental overhead of adding every missing ZK mechanism:**
   - **Repeated-opening KV mask symbols ($r_{\text{KV}}$):** Under GQA, KV cache is only **~2% of total per-turn trace** (`kv_fraction_bound`). With wide row packing ($k = 65{,}536$) or LSM re-blinding, the extra mask symbols add **0.9%–9.7%** to KV-block RS/Merkle work, which is **< 0.2% of total prover time**! (Even *without* wide row packing, a 4× blowup on 2% of trace is only **+6%** total prover time.)
   - **Blinded Sumchecks & Blinded LogUp:** Masking Sumcheck round scalars (`Blocks/SumCheckBlock.lean`) sends the exact same number of scalars per round ($e_i + 1$) and adds **< 1%** prover compute (one linear pass over a small mask vector). Committing blinded LogUp multiplicities/limbs inside `C_trace^(t)` adds **~3–5%** trace columns — which **both** naive repeated FlashProve and incremental KVProve pay equally per token, leaving the $O(N)$ speedup ratio **unchanged**.
   - **Blinded MoE routing & output policy:** Already included in `CostModel.lean`'s `layerTraceElemsPerToken` (`2 * hidden + 8 * experts`, anchored to FlashProve's `OnBytes/Model/LayerLayout.lean` which already models FlashProve's blinded MoE tensors!).
   - **Proof size:** Replacing raw column openings with RS-encoded folded-mask proximity tests + padded OOD samples adds **~0.1–0.3 MB/turn** (well inside `CostModel.lean`'s already-budgeted `11.73 MB` on 8B and `16.85 MB` on 400B, since FlashProve's entire 48-layer Second Chain proximity test is only `0.48 MB`).
3. **Where full ZK *does* noticeably bite (the honest edge case):**
   - **Very short chunks ($c \le 16$) + long sessions ($N \ge 50$) WITHOUT wide-row packing or LSM re-blinding:** Naive 1-token-per-row masking ($k = 1{,}024, r = 6{,}336$) would blow up KV blocks by **8×**, pushing KV from 6.1% to ~34% of per-turn trace and shifting the VRAM wall-clock crossover from **Turn 2 → Turn 3–4**. Using wide-row packing ($k \ge 16{,}384$) or LSM re-blinding eliminates this penalty completely.
   - **Tiny synthetic CPU testbed (`kv-prove-cli`):** Adding 4× RS encoding + 64-symbol mask codes + proximity tests on CPU will increase Tiny GQA proof generation from ~0.2 s to ~0.5–1.5 s (still interactive, ~1 s/turn).

### Bottom-Line Efficiency Verdict

| Regime (`c = 128`, `perTurn + folded`, wide-row/LSM ZK) | `CostModel.lean` Speedup (Current) | Projected Speedup After Full ZK Hiding | Wall-Clock Crossover |
|---|---|---|---|
| **Llama-3.1 8B (1× H100 VRAM, `B = 1`)** | **4.49×** ($N=10$) / **8.25×** ($N=20$) | **~4.45×** ($N=10$) / **~8.15×** ($N=20$) (< 1.5% delta) | **Turn 2** (unchanged) |
| **Llama-3.1 70B (1× H100 VRAM, `B = 1`)** | **4.30×** ($N=10$) / **7.89×** ($N=20$) | **~4.26×** ($N=10$) / **~7.80×** ($N=20$) (< 1.5% delta) | **Turn 2** (unchanged) |
| **Maverick 400B (1× H100 PCIe, `B = 24`)** | **2.24×** ($N=10$) / **3.80×** ($N=20$) | **~2.23×** ($N=10$) / **~3.78×** ($N=20$) (< 0.5% delta) | **Turn 2** (unchanged) |
| **Maverick 400B (1× H100, temporal `k = 5 / 10`)** | **5.01×** / **9.25×** ($N=10$) | **~4.98×** / **~9.18×** ($N=10$) (< 1% delta) | **Turn 2** (unchanged) |
| **Maverick 400B (8× H100 VRAM, `B = 24`)** | **4.54×** ($N=10$) / **8.34×** ($N=20$) | **~4.50×** ($N=10$) / **~8.25×** ($N=20$) (< 1.5% delta) | **Turn 2** (unchanged) |

**Conclusion:** Full Zero-Knowledge hiding **does not** break our $4\times\text{--}8\times$ (VRAM) or $5\times\text{--}9\times$ (temporal batching) speedups — `CostModel.lean` already paid for 98%+ of the ZK cost via `rsBlowup = 4`, `kvMaskRowsPerBlock = 64`, and FlashProve's empirical baselines, and wide-row packing / LSM re-blinding keeps multi-turn repeated-opening KV masking under **0.2% of total prover time**. The cost of true ZK parity is **implementation and formalization rigor**, not performance.
