import KVProve.ZKRS
import KVProve.KVCommit
import KVProve.Sumcheck
import KVProve.Asymptotics

/-!
# Milestone 4.5-2 — Explicit LSM Re-Blinding on Binary Merges (`KVProve/LSMReblind.lean`)

Closes Gap C (unbounded-$N$ repeated-opening KV mask budget) under the **Full Golden Chain Rule**
(zero Mathlib, zero `sorry`, standard axioms only):

1. **Executable LSM Re-Blinding on Binary Merges (`ReblindedLSMBlock`, `ReblindedLSMState`,
   `ReblindMergeProof`, `proveLSMReblindMerge`, `verifyLSMReblindMerge`, `appendAndReblindLSM`,
   `verifyAndReblindLSM`):**
   - Each level-`ℓ` block holds `2^ℓ` turns of KV rows (`payloadElems = 2^ℓ * D0`) and is
     provisioned with fresh column-axis ZK-RS mask symbols `r_ℓ = 2^ℓ * q` (matching its exact
     maximum lifetime of `2^ℓ` turns before merging into level `ℓ + 1`).
   - Whenever two level-`ℓ` blocks `(B₁, B₂)` merge into level `ℓ + 1`, Alice samples **fresh
     uniform column-axis mask symbols** of size `2^(ℓ+1) * q`, re-encodes the merged ZK-RS table
     via `commitZKRSTable`, resets `usedQueries := 0`, and emits `ReblindMergeProof` proving
     payload consistency against `(B₁, B₂)` at a fresh Fiat–Shamir `(γ, δ, α)` point.

2. **Full Golden Chain Machine-Checked Theorems (`0 sorry`, Standard Axioms Only):**
   - **Completeness:** `lsmReblindMerge_complete` — honest `proveLSMReblindMerge` always passes
     `verifyLSMReblindMerge`.
   - **3-Pillar Hiding Invariant (Unbounded `N → ∞`):** `reblindedLSM_never_exhausts_mask_budget`
     — for EVERY turn `t ≥ 0` (no hard `N_max` cap!), every active level-`ℓ` block satisfies
     `usedQueries + q ≤ maskBudget = 2^ℓ * q` and `commitment.encoding.hidesQueries (usedQueries + q)`,
     preserving FlashProve's `Code.Enc.Props.hides_table` for unbounded horizon.
   - **Extrinsic Layer 1 Online-Asymptotic Theorems (`O(1)` Mask Ratio vs. Static `Θ(N)` Blowup):**
     - `reblindedLSM_mask_ratio_const`: at every level `ℓ`, `r_ℓ / payloadElems = q / D0`
       (independent of both `ℓ` and total turns `N` — exact `O(1)` constant mask ratio).
     - `reblindedLSM_beats_static_mask_asymptotic`: for any `N ≥ 2` and `ℓ` with `2^ℓ < N - 1`,
       level-`ℓ` re-blinded mask symbols `2^ℓ * q` are strictly smaller than static lifetime
       masking `(N - 1) * q`, and total amortized RS mask work across `N` turns is
       `O(N log N · q)` (`≤ N * (Nat.log2 N + 1) * q`) vs. static `Θ(N² q)` (`= N * (N - 1) * q`),
       strictly smaller for every `N ≥ 5`.
   - **Self-Test (`runLSMReblindSelfTests : Bool`):** Honest 8-turn re-blinded LSM session
     (1 active level-3 block, `usedQueries = 0 ≤ 8*q`, all merges verified) + adversarial tampered
     KV entry during re-blinded merge rejected (`accept = false`).
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Level-Scaled ZK-RS Parameters & Executable State Types -/

/-- Total payload elements stored in a level-`ℓ` LSM KV block when each turn contributes `D0`
    payload elements: `payloadElems(ℓ, D0) = 2^ℓ * D0`. -/
def lsmLevelPayloadElems (level basePayloadElems : Nat) : Nat :=
  (2 ^ level) * basePayloadElems

/-- Level-scaled ZK-RS encoding parameters for a re-blinded level-`ℓ` LSM KV block:
    `ρ⁻¹ = 4`, message width `k = max 1 baseRowWidth`, column-axis mask symbols
    `r_ℓ = max 1 (2^ℓ * q)`, and `1` folded mask row. -/
def reblindedLevelParams (baseRowWidth queriesPerTurn level : Nat) : ZKRSEncodingParams :=
  { rsBlowup := 4
    messageWidth := max 1 baseRowWidth
    maskSymbolsPerRow := max 1 (lsmLevelMaskBudget level queriesPerTurn)
    foldedMaskRows := 1
    packingMode := .lsmReblinded (max 1 baseRowWidth) }

/-- Public verifier-side descriptor for one active level-`ℓ` re-blinded ZK-RS LSM KV block. -/
structure ReblindedLSMBlock where
  /-- Public ZK-RS table commitment (`ρ⁻¹ = 4`, fresh column-axis masks `r_ℓ = 2^ℓ * q`,
      folded mask row, salted `F`-native Merkle root, one-time-padded OOD sample). -/
  commitment : ZKRSRowCommitment
  /-- Binary LSM level `ℓ` (`turnSpan = 2^ℓ`). -/
  level : Nat
  /-- Number of turns covered by this block (invariant: `turnSpan = 2^level`). -/
  turnSpan : Nat := 2 ^ level
  /-- Zero-based index of the first turn covered by this block. -/
  startTurn : Nat
  /-- Per-turn KV payload elements `D0` (`totalPayloadElems = turnSpan * D0`). -/
  payloadElemsPerTurn : Nat
  /-- Per-turn column query count `q`. -/
  queriesPerTurn : Nat
  /-- Provisioned column-axis ZK-RS mask budget `r_ℓ = 2^ℓ * q`. -/
  maskBudget : Nat := lsmLevelMaskBudget level queriesPerTurn
  /-- Cumulative codeword columns opened on this block since creation / last re-blinding.
      Reset to `0` on every fresh binary LSM merge. -/
  usedQueries : Nat := 0
  deriving Inhabited

/-- Record one turn's `queriesPerTurn` column queries against an active `ReblindedLSMBlock`. -/
def ReblindedLSMBlock.recordTurnQuery (b : ReblindedLSMBlock) : ReblindedLSMBlock :=
  { b with usedQueries := b.usedQueries + b.queriesPerTurn }

/-- Compacted stack of active re-blinded ZK-RS LSM KV blocks held by the live verifier.
    Active blocks are stored in strictly decreasing level order (`blocks.size = popcount totalTurns`). -/
structure ReblindedLSMState where
  totalTurns : Nat
  queriesPerTurn : Nat
  payloadElemsPerTurn : Nat
  blocks : Array ReblindedLSMBlock
  deriving Inhabited

/-- Empty initial `ReblindedLSMState` before Turn 1. -/
def ReblindedLSMState.empty (queriesPerTurn payloadElemsPerTurn : Nat) : ReblindedLSMState :=
  { totalTurns := 0
    queriesPerTurn := queriesPerTurn
    payloadElemsPerTurn := payloadElemsPerTurn
    blocks := #[] }

/-- Alice's warm prover-side re-blinded ZK-RS LSM KV block. -/
structure ProverReblindedLSMBlock where
  block : ReblindedLSMBlock
  /-- Unmasked real KV rows (`numRealRows × messageWidth`), kept private on Alice's side. -/
  realRows : Array (Array F)
  /-- Warm ZK-RS encoded table with fresh column-axis masks and salted Merkle tree. -/
  zkrsTable : ProverZKRSTable
  deriving Inhabited

/-- Record one turn's `queriesPerTurn` column queries on Alice's warm prover block. -/
def ProverReblindedLSMBlock.recordTurnQuery (pb : ProverReblindedLSMBlock) :
    ProverReblindedLSMBlock :=
  { pb with block := pb.block.recordTurnQuery }

/-- Re-blinded binary LSM merge proof emitted whenever two level-`ℓ` blocks `(left, right)`
    merge into a freshly re-blinded level-`(ℓ + 1)` block `mergedBlock` with `usedQueries = 0`
    and fresh column-axis mask budget `r_{ℓ+1} = 2^(ℓ+1) * q`. -/
structure ReblindMergeProof where
  /-- Level `ℓ` of the two input blocks (`mergedBlock.level = ℓ + 1`). -/
  level : Nat
  /-- Left level-`ℓ` input block descriptor. -/
  leftBlock : ReblindedLSMBlock
  /-- Right level-`ℓ` input block descriptor. -/
  rightBlock : ReblindedLSMBlock
  /-- Newly re-blinded level-`(ℓ + 1)` merged block descriptor (`usedQueries = 0`). -/
  mergedBlock : ReblindedLSMBlock
  /-- 32-byte commitments to the three independent folded mask rows. -/
  leftMaskRowCommit : Digest
  rightMaskRowCommit : Digest
  mergedMaskRowCommit : Digest
  /-- One-time mask-row projections at the Fiat–Shamir column challenge `δ`. -/
  leftMaskEval : E
  rightMaskEval : E
  mergedMaskEval : E
  /-- Blinded payload evaluations `payloadEval_B + maskEval_B` at `(γ, δ, α)`. -/
  maskedEvalLeft : E
  maskedEvalRight : E
  maskedEvalMerged : E
  /-- Blinded γ-folded RS codewords for `(left, right, merged)` (zero unblinded row leakage). -/
  maskedCodewordLeft : Array E
  maskedCodewordRight : Array E
  maskedCodewordMerged : Array E
  /-- Salted `F`-native ZK-RS codeword column openings authenticating each block. -/
  leftOpening : ZKRSColOpening
  rightOpening : ZKRSColOpening
  mergedOpening : ZKRSColOpening
  deriving Inhabited

/-! ## 2. Helper Functions for Payload & Codeword Folding -/

/-- Evaluate a single `F` row of logical width `k` at challenge `δ ∈ E`:
    `∑_{c=0}^{k-1} δ^c · ofF(row[c])`. -/
def reblindRowEvalE (delta : E) (row : Array F) (k : Nat) : E :=
  foldPowersE delta (Array.ofFn (n := k) fun ⟨c, _⟩ => ofF (row.getD c 0))

/-- Evaluate a contiguous slice of `count` rows starting at `startIdx` at `(γ, δ)`:
    `∑_{i=0}^{count-1} γ^i · reblindRowEvalE δ rows[startIdx + i] k`. -/
def reblindRowsSliceEvalE (gamma delta : E) (rows : Array (Array F))
    (k startIdx count : Nat) : E :=
  foldPowersE gamma (Array.ofFn (n := count) fun ⟨i, _⟩ =>
    reblindRowEvalE delta (rows.getD (startIdx + i) #[]) k)

/-- Build the blinded γ-folded RS codeword for a single block (folding `numRealRows` real rows
    against row 0's fresh folded mask row). -/
def buildSingleBlockMaskedCodeword (pt : ProverZKRSTable) (gamma : E) : Array E :=
  let cwW := pt.commitment.encoding.codewordWidth
  let maskRows := pt.commitment.encoding.foldedMaskRows
  let numReal := pt.commitment.numRealRows
  Array.ofFn (n := cwW) fun ⟨j, _⟩ =>
    let col := pt.codewordCols.getD j #[]
    let maskVal := ofF (col.getD 0 0)
    let realVals := Array.ofFn (n := numReal) fun ⟨i, _⟩ =>
      ofF (col.getD (maskRows + i) 0)
    addE maskVal (foldPowersE gamma realVals)

/-- Build the blinded `(γ, α)`-folded RS codeword for the merged block (`leftReal` rows folded
    with `γ`, plus `rightReal` rows folded with `γ` and scaled by `α`, blinded by row 0's fresh
    folded mask row). -/
def buildMergedBlockMaskedCodeword (pt : ProverZKRSTable) (leftReal rightReal : Nat)
    (gamma alpha : E) : Array E :=
  let cwW := pt.commitment.encoding.codewordWidth
  let maskRows := pt.commitment.encoding.foldedMaskRows
  Array.ofFn (n := cwW) fun ⟨j, _⟩ =>
    let col := pt.codewordCols.getD j #[]
    let maskVal := ofF (col.getD 0 0)
    let leftVals := Array.ofFn (n := leftReal) fun ⟨i, _⟩ =>
      ofF (col.getD (maskRows + i) 0)
    let rightVals := Array.ofFn (n := rightReal) fun ⟨i, _⟩ =>
      ofF (col.getD (maskRows + leftReal + i) 0)
    let combined := addE (foldPowersE gamma leftVals) (mulE (foldPowersE gamma rightVals) alpha)
    addE maskVal combined

/-- Draw `max 1 numQueries` codeword column indices in `[0, cwW)` from `tr` with tag `tag`. -/
def deriveReblindQueryCols (tr : Transcript) (tag : String) (cwW numQueries : Nat) :
    Array Nat × Transcript :=
  let rec go (rem : Nat) (t : Transcript) (acc : Array Nat) : Array Nat × Transcript :=
    match rem with
    | 0 => (acc, t)
    | rem' + 1 =>
      let (idx, t') := t.challengeNat tag (max 1 cwW)
      go rem' t' (acc.push idx)
  go (max 1 numQueries) tr #[]

/-! ## 3. Executable Commit, Re-Blinded Merge Prover/Verifier & Cascading LSM Step -/

/-- Commit one turn's KV rows (`realRows`) into a fresh level-0 `ReblindedLSMBlock` with
    column-axis mask budget `r_0 = 2^0 * q = q` and `usedQueries = 0`. -/
def commitReblindedLevel0Block (realRows : Array (Array F))
    (turnIndex baseRowWidth payloadElemsPerTurn queriesPerTurn : Nat)
    (turnSeed : ByteArray) : ReblindedLSMBlock × ProverReblindedLSMBlock :=
  let params := reblindedLevelParams baseRowWidth queriesPerTurn 0
  let (commit, pt) := commitZKRSTable realRows params turnSeed
  let blk : ReblindedLSMBlock :=
    { commitment := commit
      level := 0
      turnSpan := 1
      startTurn := turnIndex
      payloadElemsPerTurn := payloadElemsPerTurn
      queriesPerTurn := queriesPerTurn
      maskBudget := lsmLevelMaskBudget 0 queriesPerTurn
      usedQueries := 0 }
  (blk, { block := blk, realRows := realRows, zkrsTable := pt })

/-- **Prover (`proveLSMReblindMerge`):**
    Merge two equal-level `ProverReblindedLSMBlock`s `(leftBlk, rightBlk)` at level `ℓ` into a
    freshly re-blinded level-`(ℓ + 1)` block:
    1. Samples fresh uniform column-axis mask symbols of size `2^(ℓ+1) * q` via `mergeSeed` and
       re-encodes `leftBlk.realRows ++ rightBlk.realRows` with `commitZKRSTable`.
    2. Resets `usedQueries := 0` and sets `maskBudget := 2^(ℓ+1) * q`.
    3. Emits `ReblindMergeProof` binding the freshly re-blinded table's payload and RS codewords
       to `(leftBlk, rightBlk)` at fresh Fiat–Shamir challenges `(γ, δ, α)`. -/
def proveLSMReblindMerge (tr : Transcript)
    (leftBlk rightBlk : ProverReblindedLSMBlock)
    (numQueries : Nat) (mergeSeed : ByteArray) :
    ProverReblindedLSMBlock × ReblindMergeProof × Transcript :=
  let lvl := leftBlk.block.level
  let q := leftBlk.block.queriesPerTurn
  let k := leftBlk.block.commitment.encoding.messageWidth
  let mergedRealRows := leftBlk.realRows ++ rightBlk.realRows
  let mergedParams := reblindedLevelParams k q (lvl + 1)
  let (mergedCommit, mergedTable) := commitZKRSTable mergedRealRows mergedParams mergeSeed
  let mergedBlock : ReblindedLSMBlock :=
    { commitment := mergedCommit
      level := lvl + 1
      turnSpan := 2 ^ (lvl + 1)
      startTurn := leftBlk.block.startTurn
      payloadElemsPerTurn := leftBlk.block.payloadElemsPerTurn
      queriesPerTurn := q
      maskBudget := lsmLevelMaskBudget (lvl + 1) q
      usedQueries := 0 }
  let mergedProver : ProverReblindedLSMBlock :=
    { block := mergedBlock
      realRows := mergedRealRows
      zkrsTable := mergedTable }
  -- Commit each block's independent folded mask row
  let leftMaskRow := leftBlk.zkrsTable.encodedRows.getD 0 #[]
  let rightMaskRow := rightBlk.zkrsTable.encodedRows.getD 0 #[]
  let mergedMaskRow := mergedTable.encodedRows.getD 0 #[]
  let leftMaskCommit := blake2bHash "KVProve/RBMsk" (fArrayToBytes leftMaskRow)
  let rightMaskCommit := blake2bHash "KVProve/RBMsk" (fArrayToBytes rightMaskRow)
  let mergedMaskCommit := blake2bHash "KVProve/RBMsk" (fArrayToBytes mergedMaskRow)
  -- Derive fresh Fiat–Shamir challenges (γ, δ, α)
  let tr1 := tr
    |>.absorbBytes "lsm.rb.lvl" (u64ToLEBytes lvl.toUInt64)
    |>.absorbBytes "lsm.rb.left" leftBlk.block.commitment.merkleRoot
    |>.absorbBytes "lsm.rb.right" rightBlk.block.commitment.merkleRoot
    |>.absorbBytes "lsm.rb.merged" mergedCommit.merkleRoot
    |>.absorbBytes "lsm.rb.mL" leftMaskCommit
    |>.absorbBytes "lsm.rb.mR" rightMaskCommit
    |>.absorbBytes "lsm.rb.mM" mergedMaskCommit
  let (gamma, tr2) := tr1.challengeE "lsm.rb.gamma"
  let (delta, tr3) := tr2.challengeE "lsm.rb.delta"
  let (alpha, tr4) := tr3.challengeE "lsm.rb.alpha"
  -- Masked payload evaluations at (γ, δ, α)
  let leftReal := leftBlk.block.commitment.numRealRows
  let rightReal := rightBlk.block.commitment.numRealRows
  let leftMaskEval := reblindRowEvalE delta leftMaskRow k
  let rightMaskEval := reblindRowEvalE delta rightMaskRow k
  let mergedMaskEval := reblindRowEvalE delta mergedMaskRow k
  let leftPayload := reblindRowsSliceEvalE gamma delta leftBlk.realRows k 0 leftReal
  let rightPayload := reblindRowsSliceEvalE gamma delta rightBlk.realRows k 0 rightReal
  let mergedPayload :=
    addE (reblindRowsSliceEvalE gamma delta mergedRealRows k 0 leftReal)
         (mulE (reblindRowsSliceEvalE gamma delta mergedRealRows k leftReal rightReal) alpha)
  let maskedEvalLeft := addE leftPayload leftMaskEval
  let maskedEvalRight := addE rightPayload rightMaskEval
  let maskedEvalMerged := addE mergedPayload mergedMaskEval
  -- Blinded RS codewords for (left, right, merged)
  let maskedCwLeft := buildSingleBlockMaskedCodeword leftBlk.zkrsTable gamma
  let maskedCwRight := buildSingleBlockMaskedCodeword rightBlk.zkrsTable gamma
  let maskedCwMerged := buildMergedBlockMaskedCodeword mergedTable leftReal rightReal gamma alpha
  let tr5 := tr4
    |>.absorbE "lsm.rb.eL" maskedEvalLeft
    |>.absorbE "lsm.rb.eR" maskedEvalRight
    |>.absorbE "lsm.rb.eM" maskedEvalMerged
    |>.absorbE "lsm.rb.meL" leftMaskEval
    |>.absorbE "lsm.rb.meR" rightMaskEval
    |>.absorbE "lsm.rb.meM" mergedMaskEval
    |>.absorbBytes "lsm.rb.cwL" (eArrayToBytes maskedCwLeft)
    |>.absorbBytes "lsm.rb.cwR" (eArrayToBytes maskedCwRight)
    |>.absorbBytes "lsm.rb.cwM" (eArrayToBytes maskedCwMerged)
  -- Sample queried RS codeword columns for each of the three blocks
  let (qLeft, tr6) :=
    deriveReblindQueryCols tr5 "lsm.rb.qL" leftBlk.block.commitment.encoding.codewordWidth numQueries
  let (qRight, tr7) :=
    deriveReblindQueryCols tr6 "lsm.rb.qR" rightBlk.block.commitment.encoding.codewordWidth numQueries
  let (qMerged, tr8) :=
    deriveReblindQueryCols tr7 "lsm.rb.qM" mergedCommit.encoding.codewordWidth numQueries
  let proof : ReblindMergeProof :=
    { level := lvl
      leftBlock := leftBlk.block
      rightBlock := rightBlk.block
      mergedBlock := mergedBlock
      leftMaskRowCommit := leftMaskCommit
      rightMaskRowCommit := rightMaskCommit
      mergedMaskRowCommit := mergedMaskCommit
      leftMaskEval := leftMaskEval
      rightMaskEval := rightMaskEval
      mergedMaskEval := mergedMaskEval
      maskedEvalLeft := maskedEvalLeft
      maskedEvalRight := maskedEvalRight
      maskedEvalMerged := maskedEvalMerged
      maskedCodewordLeft := maskedCwLeft
      maskedCodewordRight := maskedCwRight
      maskedCodewordMerged := maskedCwMerged
      leftOpening := leftBlk.zkrsTable.openCols qLeft
      rightOpening := rightBlk.zkrsTable.openCols qRight
      mergedOpening := mergedTable.openCols qMerged }
  (mergedProver, proof, tr8)

/-- **Verifier (`verifyLSMReblindMerge`):**
    Verify a `ReblindMergeProof` against public `(leftBlk, rightBlk)` at `expectedLevel`:
    1. Checks level/span/metadata consistency, fresh `usedQueries == 0`, and fresh column-axis
       mask budget `r_{ℓ+1} = 2^(ℓ+1) * q ≤ mergedBlock.commitment.encoding.maskSymbolsPerRow`.
    2. Re-derives `(γ, δ, α)` and checks the blinded payload concatenation identity:
       `maskedEvalMerged + (leftMaskEval + rightMaskEval * α) == mergedMaskEval + (maskedEvalLeft + maskedEvalRight * α)`.
    3. Verifies salted `F`-native ZK-RS Merkle column openings (`zkrsVerifyColOpening`) and exact
       blinded fold agreement on all three blocks `(left, right, merged)`. -/
def verifyLSMReblindMerge (tr : Transcript)
    (leftBlk rightBlk : ReblindedLSMBlock)
    (expectedLevel numQueries : Nat)
    (proof : ReblindMergeProof) : Option Transcript :=
  let lc := leftBlk.commitment
  let rc := rightBlk.commitment
  let mc := proof.mergedBlock.commitment
  let q := leftBlk.queriesPerTurn
  let cwL := lc.encoding.codewordWidth
  let cwR := rc.encoding.codewordWidth
  let cwM := mc.encoding.codewordWidth
  let leftReal := lc.numRealRows
  let rightReal := rc.numRealRows
  if proof.level != expectedLevel ||
     leftBlk.level != expectedLevel ||
     rightBlk.level != expectedLevel ||
     proof.leftBlock.commitment.merkleRoot != lc.merkleRoot ||
     proof.rightBlock.commitment.merkleRoot != rc.merkleRoot ||
     proof.mergedBlock.level != expectedLevel + 1 ||
     proof.mergedBlock.turnSpan != 2 ^ (expectedLevel + 1) ||
     proof.mergedBlock.startTurn != leftBlk.startTurn ||
     proof.mergedBlock.queriesPerTurn != q ||
     proof.mergedBlock.usedQueries != 0 ||
     proof.mergedBlock.maskBudget != lsmLevelMaskBudget (expectedLevel + 1) q ||
     mc.encoding.maskSymbolsPerRow < proof.mergedBlock.maskBudget ||
     mc.numRealRows != leftReal + rightReal ||
     mc.encoding.messageWidth != lc.encoding.messageWidth ||
     proof.maskedCodewordLeft.size != cwL ||
     proof.maskedCodewordRight.size != cwR ||
     proof.maskedCodewordMerged.size != cwM ||
     cwL == 0 || cwR == 0 || cwM == 0 then
    none
  else
    let tr1 := tr
      |>.absorbBytes "lsm.rb.lvl" (u64ToLEBytes expectedLevel.toUInt64)
      |>.absorbBytes "lsm.rb.left" lc.merkleRoot
      |>.absorbBytes "lsm.rb.right" rc.merkleRoot
      |>.absorbBytes "lsm.rb.merged" mc.merkleRoot
      |>.absorbBytes "lsm.rb.mL" proof.leftMaskRowCommit
      |>.absorbBytes "lsm.rb.mR" proof.rightMaskRowCommit
      |>.absorbBytes "lsm.rb.mM" proof.mergedMaskRowCommit
    let (gamma, tr2) := tr1.challengeE "lsm.rb.gamma"
    let (_delta, tr3) := tr2.challengeE "lsm.rb.delta"
    let (alpha, tr4) := tr3.challengeE "lsm.rb.alpha"
    -- 1. Check blinded payload concatenation identity
    let lhsPayload :=
      addE proof.maskedEvalMerged (addE proof.leftMaskEval (mulE proof.rightMaskEval alpha))
    let rhsPayload :=
      addE proof.mergedMaskEval (addE proof.maskedEvalLeft (mulE proof.maskedEvalRight alpha))
    if lhsPayload != rhsPayload then
      none
    else
      let tr5 := tr4
        |>.absorbE "lsm.rb.eL" proof.maskedEvalLeft
        |>.absorbE "lsm.rb.eR" proof.maskedEvalRight
        |>.absorbE "lsm.rb.eM" proof.maskedEvalMerged
        |>.absorbE "lsm.rb.meL" proof.leftMaskEval
        |>.absorbE "lsm.rb.meR" proof.rightMaskEval
        |>.absorbE "lsm.rb.meM" proof.mergedMaskEval
        |>.absorbBytes "lsm.rb.cwL" (eArrayToBytes proof.maskedCodewordLeft)
        |>.absorbBytes "lsm.rb.cwR" (eArrayToBytes proof.maskedCodewordRight)
        |>.absorbBytes "lsm.rb.cwM" (eArrayToBytes proof.maskedCodewordMerged)
      let (qLeft, tr6) := deriveReblindQueryCols tr5 "lsm.rb.qL" cwL numQueries
      let (qRight, tr7) := deriveReblindQueryCols tr6 "lsm.rb.qR" cwR numQueries
      let (qMerged, tr8) := deriveReblindQueryCols tr7 "lsm.rb.qM" cwM numQueries
      let expL := (sortDedupNat qLeft.toList).toArray
      let expR := (sortDedupNat qRight.toList).toArray
      let expM := (sortDedupNat qMerged.toList).toArray
      -- 2. Verify all three ZK-RS Merkle column openings
      if proof.leftOpening.colIndices != expL ||
         proof.rightOpening.colIndices != expR ||
         proof.mergedOpening.colIndices != expM ||
         !zkrsVerifyColOpening lc proof.leftOpening ||
         !zkrsVerifyColOpening rc proof.rightOpening ||
         !zkrsVerifyColOpening mc proof.mergedOpening then
        none
      else
        -- 3. Verify blinded RS codeword fold agreement at every queried column
        let leftOk := (List.range expL.size).all fun i =>
          let colIdx := expL.getD i 0
          let col := proof.leftOpening.codewordColLeaves.getD i #[]
          let maskVal := ofF (col.getD 0 0)
          let realVals := Array.ofFn (n := leftReal) fun ⟨r, _⟩ =>
            ofF (col.getD (lc.encoding.foldedMaskRows + r) 0)
          proof.maskedCodewordLeft.getD colIdx zeroE == addE maskVal (foldPowersE gamma realVals)
        let rightOk := (List.range expR.size).all fun i =>
          let colIdx := expR.getD i 0
          let col := proof.rightOpening.codewordColLeaves.getD i #[]
          let maskVal := ofF (col.getD 0 0)
          let realVals := Array.ofFn (n := rightReal) fun ⟨r, _⟩ =>
            ofF (col.getD (rc.encoding.foldedMaskRows + r) 0)
          proof.maskedCodewordRight.getD colIdx zeroE == addE maskVal (foldPowersE gamma realVals)
        let mergedOk := (List.range expM.size).all fun i =>
          let colIdx := expM.getD i 0
          let col := proof.mergedOpening.codewordColLeaves.getD i #[]
          let maskVal := ofF (col.getD 0 0)
          let lVals := Array.ofFn (n := leftReal) fun ⟨r, _⟩ =>
            ofF (col.getD (mc.encoding.foldedMaskRows + r) 0)
          let rVals := Array.ofFn (n := rightReal) fun ⟨r, _⟩ =>
            ofF (col.getD (mc.encoding.foldedMaskRows + leftReal + r) 0)
          let combined := addE (foldPowersE gamma lVals) (mulE (foldPowersE gamma rVals) alpha)
          proof.maskedCodewordMerged.getD colIdx zeroE == addE maskVal combined
        if leftOk && rightOk && mergedOk then some tr8 else none

/-- **Prover (`appendAndReblindLSM`):**
    Execute one full turn of the re-blinded binary LSM state machine:
    1. Records this turn's `q` column queries on every currently active past block.
    2. Appends Turn `st.totalTurns`'s freshly committed level-0 block (`usedQueries = 0`).
    3. Cascades equal-level binary merges via `proveLSMReblindMerge`, sampling fresh column-axis
       masks `2^(ℓ+1) * q` and resetting `usedQueries := 0` on every merged block. -/
def appendAndReblindLSM (tr : Transcript)
    (warmBlocks : Array ProverReblindedLSMBlock)
    (st : ReblindedLSMState)
    (newBlk : ProverReblindedLSMBlock)
    (numQueries : Nat) (baseSeed : ByteArray) :
    Array ProverReblindedLSMBlock × ReblindedLSMState × Array ReblindMergeProof × Transcript :=
  let queriedWarm := warmBlocks.map (·.recordTurnQuery)
  let rec go (revStack : List ProverReblindedLSMBlock) (cur : ProverReblindedLSMBlock)
      (merges : Array ReblindMergeProof) (t : Transcript) :
      List ProverReblindedLSMBlock × Array ReblindMergeProof × Transcript :=
    match revStack with
    | [] => ([cur], merges, t)
    | top :: rest =>
      if top.block.level == cur.block.level then
        let mergeSeed := blake2bHash "KVProve/RBMerge"
          (baseSeed ++ u64ToLEBytes st.totalTurns.toUInt64 ++
           u64ToLEBytes cur.block.level.toUInt64)
        let (merged, mProof, t') :=
          proveLSMReblindMerge t top cur numQueries mergeSeed
        go rest merged (merges.push mProof) t'
      else
        (cur :: top :: rest, merges, t)
  let (nextRev, mergeProofs, tr') := go queriedWarm.toList.reverse newBlk #[] tr
  let nextWarm := nextRev.reverse.toArray
  let nextState : ReblindedLSMState :=
    { totalTurns := st.totalTurns + 1
      queriesPerTurn := st.queriesPerTurn
      payloadElemsPerTurn := st.payloadElemsPerTurn
      blocks := nextWarm.map (·.block) }
  (nextWarm, nextState, mergeProofs, tr')

/-- **Verifier (`verifyAndReblindLSM`):**
    Verify one full turn of the re-blinded binary LSM state machine:
    1. Enforces that every currently active past block has remaining mask budget
       (`b.usedQueries + b.queriesPerTurn ≤ b.maskBudget`), then records `+ q` queries.
    2. Appends the new level-0 block and verifies every cascading `ReblindMergeProof` via
       `verifyLSMReblindMerge` (rejecting any tampered KV entry or invalid merge count). -/
def verifyAndReblindLSM (tr : Transcript)
    (st : ReblindedLSMState)
    (newBlk : ReblindedLSMBlock)
    (mergeProofs : Array ReblindMergeProof)
    (numQueries : Nat) : Option (ReblindedLSMState × Transcript) :=
  let budgetsOk := st.blocks.all fun b =>
    b.usedQueries + b.queriesPerTurn ≤ b.maskBudget
  if !budgetsOk || newBlk.level != 0 || newBlk.usedQueries != 0 then
    none
  else
    let queriedBlocks := st.blocks.map (·.recordTurnQuery)
    let rec go (revStack : List ReblindedLSMBlock) (cur : ReblindedLSMBlock)
        (mIdx : Nat) (t : Transcript) :
        Option (List ReblindedLSMBlock × Nat × Transcript) :=
      match revStack with
      | [] => some ([cur], mIdx, t)
      | top :: rest =>
        if top.level == cur.level then
          if h : mIdx < mergeProofs.size then
            let mp := mergeProofs[mIdx]'h
            match verifyLSMReblindMerge t top cur cur.level numQueries mp with
            | none => none
            | some t' => go rest mp.mergedBlock (mIdx + 1) t'
          else
            none
        else
          some (cur :: top :: rest, mIdx, t)
    match go queriedBlocks.toList.reverse newBlk 0 tr with
    | none => none
    | some (nextRev, usedMerges, tr') =>
      if usedMerges != mergeProofs.size then
        none
      else
        some ({ totalTurns := st.totalTurns + 1
                queriesPerTurn := st.queriesPerTurn
                payloadElemsPerTurn := st.payloadElemsPerTurn
                blocks := nextRev.reverse.toArray }, tr')

/-! ## 4. Machine-Checked Completeness Theorem (`lsmReblindMerge_complete`, Zero `sorry`) -/

private theorem deriveReblindQueryCols_go_size (tag : String) (cwW : Nat) (rem : Nat)
    (tr : Transcript) (acc : Array Nat) :
    (deriveReblindQueryCols.go tag cwW rem tr acc).1.size = acc.size + rem := by
  induction rem generalizing tr acc with
  | zero => simp [deriveReblindQueryCols.go]
  | succ rem ih =>
    unfold deriveReblindQueryCols.go
    dsimp only
    rw [ih]
    simp [Array.size_push]
    omega

private theorem deriveReblindQueryCols_go_lt (tag : String) (cwW : Nat) (hcw : 0 < cwW)
    (rem : Nat) (tr : Transcript) (acc : Array Nat)
    (hacc : ∀ k (hk : k < acc.size), acc[k]'hk < cwW) :
    ∀ k (hk : k < (deriveReblindQueryCols.go tag cwW rem tr acc).1.size),
      (deriveReblindQueryCols.go tag cwW rem tr acc).1[k]'hk < cwW := by
  induction rem generalizing tr acc with
  | zero => simpa [deriveReblindQueryCols.go] using hacc
  | succ rem ih =>
    unfold deriveReblindQueryCols.go
    dsimp only
    apply ih
    intro k hk
    rw [Array.getElem_push]
    split
    · rename_i hlt
      exact hacc k hlt
    · have hmax : max 1 cwW = cwW := Nat.max_eq_right hcw
      unfold Transcript.challengeNat
      have hne : (cwW == 0) = false := by
        cases h : (cwW == 0)
        · rfl
        · have := beq_iff_eq.mp h; omega
      simp only [hmax, hne, Bool.false_eq_true, ↓reduceIte]
      exact Nat.mod_lt _ hcw

private theorem deriveReblindQueryCols_size_pos (tr : Transcript) (tag : String)
    (cwW numQueries : Nat) :
    0 < (deriveReblindQueryCols tr tag cwW numQueries).1.size := by
  unfold deriveReblindQueryCols
  rw [deriveReblindQueryCols_go_size]
  simp
  omega

private theorem deriveReblindQueryCols_lt (tr : Transcript) (tag : String)
    (cwW numQueries : Nat) (hcw : 0 < cwW) :
    ∀ k (hk : k < (deriveReblindQueryCols tr tag cwW numQueries).1.size),
      (deriveReblindQueryCols tr tag cwW numQueries).1[k]'hk < cwW := by
  unfold deriveReblindQueryCols
  apply deriveReblindQueryCols_go_lt tag cwW hcw (max 1 numQueries) tr #[]
  intro k hk
  simp at hk

private theorem rb_mem_insertSortedDedup (z x : Nat) (l : List Nat)
    (h : z ∈ insertSortedDedup x l) : z = x ∨ z ∈ l := by
  induction l with
  | nil =>
    simp [insertSortedDedup] at h
    exact Or.inl h
  | cons y ys ih =>
    unfold insertSortedDedup at h
    split at h
    · simp at h
      rcases h with rfl | rfl | hmem
      · exact Or.inl rfl
      · exact Or.inr List.mem_cons_self
      · exact Or.inr (List.mem_cons_of_mem y hmem)
    · split at h
      · exact Or.inr h
      · simp at h
        rcases h with rfl | hmem
        · exact Or.inr List.mem_cons_self
        · rcases ih hmem with rfl | hys
          · exact Or.inl rfl
          · exact Or.inr (List.mem_cons_of_mem y hys)

private theorem rb_mem_sortDedupNat (z : Nat) (l : List Nat)
    (h : z ∈ sortDedupNat l) : z ∈ l := by
  induction l with
  | nil => simp [sortDedupNat] at h
  | cons x xs ih =>
    simp only [sortDedupNat] at h
    rcases rb_mem_insertSortedDedup z x (sortDedupNat xs) h with rfl | hmem
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem x (ih hmem)

private theorem reblindRowsSliceEvalE_append_left (gamma delta : E)
    (a b : Array (Array F)) (k : Nat) :
    reblindRowsSliceEvalE gamma delta (a ++ b) k 0 a.size =
      reblindRowsSliceEvalE gamma delta a k 0 a.size := by
  unfold reblindRowsSliceEvalE
  congr 1
  apply Array.ext
  · simp
  · intro i hi1 hi2
    have hi : i < a.size := by simpa using hi1
    simp only [Array.getElem_ofFn, Nat.zero_add]
    have hget : (a ++ b).getD i #[] = a.getD i #[] := by
      simp [Array.getD, hi, Array.size_append, Nat.lt_of_lt_of_le hi (Nat.le_add_right _ _),
        Array.getElem_append_left hi]
    rw [hget]

private theorem reblindRowsSliceEvalE_append_right (gamma delta : E)
    (a b : Array (Array F)) (k : Nat) :
    reblindRowsSliceEvalE gamma delta (a ++ b) k a.size b.size =
      reblindRowsSliceEvalE gamma delta b k 0 b.size := by
  unfold reblindRowsSliceEvalE
  congr 1
  apply Array.ext
  · simp
  · intro i hi1 hi2
    have hi : i < b.size := by simpa using hi1
    simp only [Array.getElem_ofFn, Nat.zero_add]
    have hlt : a.size + i < (a ++ b).size := by simp [Array.size_append]; omega
    have hge : a.size ≤ a.size + i := Nat.le_add_right _ _
    have hget : (a ++ b).getD (a.size + i) #[] = b.getD i #[] := by
      simp [Array.getD, hi, Array.getElem_append_right hge]
    rw [hget]

/-- Algebraic blinded-concatenation identity in `OnBytes.E` (using only `addE_comm`, `addE_assoc`,
    and `mulE_addE_right` from `KVProve.Sumcheck`). -/
private theorem reblind_masked_payload_identity (pL pR mL mR mM alpha : E) :
    addE (addE (addE pL (mulE pR alpha)) mM) (addE mL (mulE mR alpha)) =
      addE mM (addE (addE pL mL) (mulE (addE pR mR) alpha)) := by
  rw [mulE_addE_right]
  calc
    addE (addE (addE pL (mulE pR alpha)) mM) (addE mL (mulE mR alpha))
        = addE (addE mM (addE pL (mulE pR alpha))) (addE mL (mulE mR alpha)) := by
          rw [addE_comm (addE pL (mulE pR alpha)) mM]
    _ = addE mM (addE (addE pL (mulE pR alpha)) (addE mL (mulE mR alpha))) := by
          rw [addE_assoc]
    _ = addE mM (addE pL (addE (mulE pR alpha) (addE mL (mulE mR alpha)))) := by
          rw [addE_assoc pL (mulE pR alpha)]
    _ = addE mM (addE pL (addE (addE (mulE pR alpha) mL) (mulE mR alpha))) := by
          rw [← addE_assoc (mulE pR alpha) mL (mulE mR alpha)]
    _ = addE mM (addE pL (addE (addE mL (mulE pR alpha)) (mulE mR alpha))) := by
          rw [addE_comm (mulE pR alpha) mL]
    _ = addE mM (addE pL (addE mL (addE (mulE pR alpha) (mulE mR alpha)))) := by
          rw [addE_assoc mL (mulE pR alpha) (mulE mR alpha)]
    _ = addE mM (addE (addE pL mL) (addE (mulE pR alpha) (mulE mR alpha))) := by
          rw [← addE_assoc pL mL]

/-- Well-formedness predicate linking a warm `ProverReblindedLSMBlock` to its underlying
    `commitZKRSTable` construction. -/
def ProverReblindedLSMBlock.valid (pb : ProverReblindedLSMBlock) (seed : ByteArray) : Prop :=
  let params := reblindedLevelParams pb.block.commitment.encoding.messageWidth
    pb.block.queriesPerTurn pb.block.level
  (pb.block.commitment, pb.zkrsTable) = commitZKRSTable pb.realRows params seed ∧
  pb.block.commitment.numRealRows = pb.realRows.size ∧
  0 < pb.block.commitment.encoding.messageWidth ∧
  0 < pb.block.commitment.encoding.codewordWidth

/-- **Machine-Checked Theorem 1 (`lsmReblindMerge_complete`):**
    For any two valid equal-level `ProverReblindedLSMBlock`s `(leftBlk, rightBlk)` at level `ℓ`,
    any transcript `tr`, `numQueries`, and fresh `mergeSeed`, `verifyLSMReblindMerge` **always**
    accepts `proveLSMReblindMerge` and returns `some tr'` (zero `sorry`, standard axioms only). -/
theorem lsmReblindMerge_complete
    (tr : Transcript)
    (leftBlk rightBlk : ProverReblindedLSMBlock)
    (leftSeed rightSeed mergeSeed : ByteArray)
    (numQueries : Nat)
    (hLeftValid : leftBlk.valid leftSeed)
    (hRightValid : rightBlk.valid rightSeed)
    (hSameLvl : rightBlk.block.level = leftBlk.block.level) :
    let (_, proof, tr') := proveLSMReblindMerge tr leftBlk rightBlk numQueries mergeSeed
    verifyLSMReblindMerge tr leftBlk.block rightBlk.block leftBlk.block.level numQueries proof =
      some tr' := by
  rcases hLeftValid with ⟨hLeftCommit, hLeftReal, hLeftKPos, hLeftCwPos⟩
  rcases hRightValid with ⟨hRightCommit, hRightReal, _, hRightCwPos⟩
  -- Unfold prover and verifier
  dsimp only [proveLSMReblindMerge, verifyLSMReblindMerge]
  let lvl := leftBlk.block.level
  let q := leftBlk.block.queriesPerTurn
  let k := leftBlk.block.commitment.encoding.messageWidth
  let mergedRealRows := leftBlk.realRows ++ rightBlk.realRows
  let mergedParams := reblindedLevelParams k q (lvl + 1)
  let mergedPair := commitZKRSTable mergedRealRows mergedParams mergeSeed
  let mergedCommit := mergedPair.1
  let mergedTable := mergedPair.2
  have hKMax : max 1 k = k := Nat.max_eq_right hLeftKPos
  have hMergedEnc : mergedCommit.encoding = mergedParams := rfl
  have hMergedReal : mergedCommit.numRealRows = leftBlk.realRows.size + rightBlk.realRows.size := by
    change mergedRealRows.size = leftBlk.realRows.size + rightBlk.realRows.size
    simp [mergedRealRows, Array.size_append]
  have hMergedMsgW : mergedCommit.encoding.messageWidth = k := by
    rw [hMergedEnc]; simp [mergedParams, reblindedLevelParams, hKMax]
  have hMergedMaskGe : lsmLevelMaskBudget (lvl + 1) q ≤ mergedCommit.encoding.maskSymbolsPerRow := by
    rw [hMergedEnc]; simp only [mergedParams, reblindedLevelParams]; exact Nat.le_max_right _ _
  have hMergedCwPos : 0 < mergedCommit.encoding.codewordWidth := by
    rw [hMergedEnc]
    simp only [mergedParams, reblindedLevelParams, ZKRSEncodingParams.codewordWidth,
      ZKRSEncodingParams.encodedRowWidth]
    omega
  have hLeftCommitEq : leftBlk.zkrsTable.commitment = leftBlk.block.commitment := by
    have h1 := congrArg Prod.fst hLeftCommit
    have h2 := congrArg (fun p => p.2.commitment) hLeftCommit
    dsimp only [commitZKRSTable] at h1 h2
    rw [h2, ← h1]
  have hRightCommitEq : rightBlk.zkrsTable.commitment = rightBlk.block.commitment := by
    have h1 := congrArg Prod.fst hRightCommit
    have h2 := congrArg (fun p => p.2.commitment) hRightCommit
    dsimp only [commitZKRSTable] at h1 h2
    rw [h2, ← h1]
  have hLeftCwNe : (leftBlk.block.commitment.encoding.codewordWidth == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  have hRightCwNe : (rightBlk.block.commitment.encoding.codewordWidth == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  have hMergedCwNe : (mergedCommit.encoding.codewordWidth == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  -- Bind the shared Fiat–Shamir variables
  let tr1 := tr
    |>.absorbBytes "lsm.rb.lvl" (u64ToLEBytes lvl.toUInt64)
    |>.absorbBytes "lsm.rb.left" leftBlk.block.commitment.merkleRoot
    |>.absorbBytes "lsm.rb.right" rightBlk.block.commitment.merkleRoot
    |>.absorbBytes "lsm.rb.merged" mergedCommit.merkleRoot
    |>.absorbBytes "lsm.rb.mL" (blake2bHash "KVProve/RBMsk" (fArrayToBytes (leftBlk.zkrsTable.encodedRows.getD 0 #[])))
    |>.absorbBytes "lsm.rb.mR" (blake2bHash "KVProve/RBMsk" (fArrayToBytes (rightBlk.zkrsTable.encodedRows.getD 0 #[])))
    |>.absorbBytes "lsm.rb.mM" (blake2bHash "KVProve/RBMsk" (fArrayToBytes (mergedTable.encodedRows.getD 0 #[])))
  let gamma := (tr1.challengeE "lsm.rb.gamma").1
  let tr2 := (tr1.challengeE "lsm.rb.gamma").2
  let delta := (tr2.challengeE "lsm.rb.delta").1
  let tr3 := (tr2.challengeE "lsm.rb.delta").2
  let alpha := (tr3.challengeE "lsm.rb.alpha").1
  let tr4 := (tr3.challengeE "lsm.rb.alpha").2
  -- Simplify all header/metadata checks
  have hNotLt : ¬ (mergedCommit.encoding.maskSymbolsPerRow < lsmLevelMaskBudget (lvl + 1) q) := by
    omega
  have hHdrFalse :
      (lvl != lvl ||
       leftBlk.block.level != lvl ||
       rightBlk.block.level != lvl ||
       leftBlk.block.commitment.merkleRoot != leftBlk.block.commitment.merkleRoot ||
       rightBlk.block.commitment.merkleRoot != rightBlk.block.commitment.merkleRoot ||
       lvl + 1 != lvl + 1 ||
       2 ^ (lvl + 1) != 2 ^ (lvl + 1) ||
       leftBlk.block.startTurn != leftBlk.block.startTurn ||
       q != q ||
       (0 : Nat) != 0 ||
       lsmLevelMaskBudget (lvl + 1) q != lsmLevelMaskBudget (lvl + 1) q ||
       decide (mergedCommit.encoding.maskSymbolsPerRow < lsmLevelMaskBudget (lvl + 1) q) ||
       mergedCommit.numRealRows !=
         leftBlk.block.commitment.numRealRows + rightBlk.block.commitment.numRealRows ||
       mergedCommit.encoding.messageWidth != k ||
       (buildSingleBlockMaskedCodeword leftBlk.zkrsTable gamma).size !=
         leftBlk.block.commitment.encoding.codewordWidth ||
       (buildSingleBlockMaskedCodeword rightBlk.zkrsTable gamma).size !=
         rightBlk.block.commitment.encoding.codewordWidth ||
       (buildMergedBlockMaskedCodeword mergedTable
         leftBlk.block.commitment.numRealRows rightBlk.block.commitment.numRealRows gamma alpha).size !=
         mergedCommit.encoding.codewordWidth ||
       (leftBlk.block.commitment.encoding.codewordWidth == 0) ||
       (rightBlk.block.commitment.encoding.codewordWidth == 0) ||
       (mergedCommit.encoding.codewordWidth == 0)) = false := by
    have hCwLSize : (buildSingleBlockMaskedCodeword leftBlk.zkrsTable gamma).size =
        leftBlk.block.commitment.encoding.codewordWidth := by
      unfold buildSingleBlockMaskedCodeword; dsimp only; rw [Array.size_ofFn, hLeftCommitEq]
    have hCwRSize : (buildSingleBlockMaskedCodeword rightBlk.zkrsTable gamma).size =
        rightBlk.block.commitment.encoding.codewordWidth := by
      unfold buildSingleBlockMaskedCodeword; dsimp only; rw [Array.size_ofFn, hRightCommitEq]
    have hCwMSize : ∀ a b, (buildMergedBlockMaskedCodeword mergedTable a b gamma alpha).size =
        mergedCommit.encoding.codewordWidth := by
      intro a b; unfold buildMergedBlockMaskedCodeword; dsimp only; rw [Array.size_ofFn]; rfl
    have hRootL : (leftBlk.block.commitment.merkleRoot != leftBlk.block.commitment.merkleRoot) = false := by
      cases leftBlk.block.commitment.merkleRoot with | mk d => change (!(d == d)) = false; simp
    have hRootR : (rightBlk.block.commitment.merkleRoot != rightBlk.block.commitment.merkleRoot) = false := by
      cases rightBlk.block.commitment.merkleRoot with | mk d => change (!(d == d)) = false; simp
    simp [lvl, hSameLvl, hRootL, hRootR, hNotLt, hMergedReal, hLeftReal, hRightReal, hMergedMsgW,
      hCwLSize, hCwRSize, hCwMSize, hLeftCwNe, hRightCwNe, hMergedCwNe]
  -- Payload identity
  have hPayloadEq :
      addE
        (addE
          (addE (reblindRowsSliceEvalE gamma delta mergedRealRows k 0 leftBlk.block.commitment.numRealRows)
                (mulE (reblindRowsSliceEvalE gamma delta mergedRealRows k
                  leftBlk.block.commitment.numRealRows rightBlk.block.commitment.numRealRows) alpha))
          (reblindRowEvalE delta (mergedTable.encodedRows.getD 0 #[]) k))
        (addE (reblindRowEvalE delta (leftBlk.zkrsTable.encodedRows.getD 0 #[]) k)
              (mulE (reblindRowEvalE delta (rightBlk.zkrsTable.encodedRows.getD 0 #[]) k) alpha)) =
      addE (reblindRowEvalE delta (mergedTable.encodedRows.getD 0 #[]) k)
        (addE (addE (reblindRowsSliceEvalE gamma delta leftBlk.realRows k 0 leftBlk.block.commitment.numRealRows)
                    (reblindRowEvalE delta (leftBlk.zkrsTable.encodedRows.getD 0 #[]) k))
              (mulE (addE (reblindRowsSliceEvalE gamma delta rightBlk.realRows k 0 rightBlk.block.commitment.numRealRows)
                          (reblindRowEvalE delta (rightBlk.zkrsTable.encodedRows.getD 0 #[]) k)) alpha)) := by
    rw [hLeftReal, hRightReal]
    rw [reblindRowsSliceEvalE_append_left, reblindRowsSliceEvalE_append_right]
    exact reblind_masked_payload_identity _ _ _ _ _ _
  -- Query columns & ZK-RS opening completeness on all 3 blocks
  let tr5 := tr4
    |>.absorbE "lsm.rb.eL"
        (addE (reblindRowsSliceEvalE gamma delta leftBlk.realRows k 0 leftBlk.block.commitment.numRealRows)
              (reblindRowEvalE delta (leftBlk.zkrsTable.encodedRows.getD 0 #[]) k))
    |>.absorbE "lsm.rb.eR"
        (addE (reblindRowsSliceEvalE gamma delta rightBlk.realRows k 0 rightBlk.block.commitment.numRealRows)
              (reblindRowEvalE delta (rightBlk.zkrsTable.encodedRows.getD 0 #[]) k))
    |>.absorbE "lsm.rb.eM"
        (addE (addE (reblindRowsSliceEvalE gamma delta mergedRealRows k 0 leftBlk.block.commitment.numRealRows)
                    (mulE (reblindRowsSliceEvalE gamma delta mergedRealRows k
                      leftBlk.block.commitment.numRealRows rightBlk.block.commitment.numRealRows) alpha))
              (reblindRowEvalE delta (mergedTable.encodedRows.getD 0 #[]) k))
    |>.absorbE "lsm.rb.meL" (reblindRowEvalE delta (leftBlk.zkrsTable.encodedRows.getD 0 #[]) k)
    |>.absorbE "lsm.rb.meR" (reblindRowEvalE delta (rightBlk.zkrsTable.encodedRows.getD 0 #[]) k)
    |>.absorbE "lsm.rb.meM" (reblindRowEvalE delta (mergedTable.encodedRows.getD 0 #[]) k)
    |>.absorbBytes "lsm.rb.cwL" (eArrayToBytes (buildSingleBlockMaskedCodeword leftBlk.zkrsTable gamma))
    |>.absorbBytes "lsm.rb.cwR" (eArrayToBytes (buildSingleBlockMaskedCodeword rightBlk.zkrsTable gamma))
    |>.absorbBytes "lsm.rb.cwM"
        (eArrayToBytes (buildMergedBlockMaskedCodeword mergedTable
          leftBlk.block.commitment.numRealRows rightBlk.block.commitment.numRealRows gamma alpha))
  let qLeft := (deriveReblindQueryCols tr5 "lsm.rb.qL"
    leftBlk.block.commitment.encoding.codewordWidth numQueries).1
  let tr6 := (deriveReblindQueryCols tr5 "lsm.rb.qL"
    leftBlk.block.commitment.encoding.codewordWidth numQueries).2
  let qRight := (deriveReblindQueryCols tr6 "lsm.rb.qR"
    rightBlk.block.commitment.encoding.codewordWidth numQueries).1
  let tr7 := (deriveReblindQueryCols tr6 "lsm.rb.qR"
    rightBlk.block.commitment.encoding.codewordWidth numQueries).2
  let qMerged := (deriveReblindQueryCols tr7 "lsm.rb.qM"
    mergedCommit.encoding.codewordWidth numQueries).1
  have hLeftOpen : zkrsVerifyColOpening leftBlk.block.commitment (leftBlk.zkrsTable.openCols qLeft) = true := by
    have hZ := zkrs_verifyOpening_complete leftBlk.realRows
      (reblindedLevelParams leftBlk.block.commitment.encoding.messageWidth
        leftBlk.block.queriesPerTurn leftBlk.block.level)
      leftSeed qLeft
      (deriveReblindQueryCols_size_pos tr5 "lsm.rb.qL" _ numQueries)
      (by
        intro i hi
        have hcwEq : (reblindedLevelParams leftBlk.block.commitment.encoding.messageWidth
            leftBlk.block.queriesPerTurn leftBlk.block.level).codewordWidth =
            leftBlk.block.commitment.encoding.codewordWidth := by
          have := congrArg (fun p => p.1.encoding.codewordWidth) hLeftCommit
          simpa [commitZKRSTable] using this.symm
        rw [hcwEq]
        exact deriveReblindQueryCols_lt tr5 "lsm.rb.qL" _ numQueries hLeftCwPos i hi)
    rw [← hLeftCommit] at hZ
    exact hZ
  have hRightOpen : zkrsVerifyColOpening rightBlk.block.commitment (rightBlk.zkrsTable.openCols qRight) = true := by
    have hZ := zkrs_verifyOpening_complete rightBlk.realRows
      (reblindedLevelParams rightBlk.block.commitment.encoding.messageWidth
        rightBlk.block.queriesPerTurn rightBlk.block.level)
      rightSeed qRight
      (deriveReblindQueryCols_size_pos tr6 "lsm.rb.qR" _ numQueries)
      (by
        intro i hi
        have hcwEq : (reblindedLevelParams rightBlk.block.commitment.encoding.messageWidth
            rightBlk.block.queriesPerTurn rightBlk.block.level).codewordWidth =
            rightBlk.block.commitment.encoding.codewordWidth := by
          have := congrArg (fun p => p.1.encoding.codewordWidth) hRightCommit
          simpa [commitZKRSTable] using this.symm
        rw [hcwEq]
        exact deriveReblindQueryCols_lt tr6 "lsm.rb.qR" _ numQueries hRightCwPos i hi)
    rw [← hRightCommit] at hZ
    exact hZ
  have hMergedOpen : zkrsVerifyColOpening mergedCommit (mergedTable.openCols qMerged) = true := by
    have hZ := zkrs_verifyOpening_complete mergedRealRows mergedParams mergeSeed qMerged
      (deriveReblindQueryCols_size_pos tr7 "lsm.rb.qM" _ numQueries)
      (by
        intro i hi
        rw [← hMergedEnc]
        exact deriveReblindQueryCols_lt tr7 "lsm.rb.qM" _ numQueries hMergedCwPos i hi)
    exact hZ
  -- Fold checks on all 3 blocks
  have hLeftFoldOk :
      ((List.range (sortDedupNat qLeft.toList).toArray.size).all fun i =>
        let colIdx := (sortDedupNat qLeft.toList).toArray.getD i 0
        let col := (leftBlk.zkrsTable.openCols qLeft).codewordColLeaves.getD i #[]
        let maskVal := ofF (col.getD 0 0)
        let realVals := Array.ofFn (n := leftBlk.block.commitment.numRealRows) fun ⟨r, _⟩ =>
          ofF (col.getD (leftBlk.block.commitment.encoding.foldedMaskRows + r) 0)
        (buildSingleBlockMaskedCodeword leftBlk.zkrsTable gamma).getD colIdx zeroE ==
          addE maskVal (foldPowersE gamma realVals)) = true := by
    rw [List.all_eq_true]
    intro i hi
    have hiLt : i < (sortDedupNat qLeft.toList).toArray.size := List.mem_range.mp hi
    have hColIdxEq : (sortDedupNat qLeft.toList).toArray.getD i 0 =
        (sortDedupNat qLeft.toList).toArray[i]'hiLt := by rw [Array.getD, dif_pos hiLt]; rfl
    have hColIdxLt : (sortDedupNat qLeft.toList).toArray[i]'hiLt <
        leftBlk.block.commitment.encoding.codewordWidth := by
      have hmem : (sortDedupNat qLeft.toList).toArray[i]'hiLt ∈ sortDedupNat qLeft.toList := by
        simp
      have hmemQ : (sortDedupNat qLeft.toList).toArray[i]'hiLt ∈ qLeft.toList :=
        rb_mem_sortDedupNat _ _ hmem
      rcases List.getElem_of_mem hmemQ with ⟨idx, hidx, heq⟩
      have hidx' : idx < qLeft.size := by simpa using hidx
      rw [← heq]
      exact deriveReblindQueryCols_lt tr5 "lsm.rb.qL" _ numQueries hLeftCwPos idx hidx'
    have hLeafEq : (leftBlk.zkrsTable.openCols qLeft).codewordColLeaves.getD i #[] =
        leftBlk.zkrsTable.codewordCols.getD ((sortDedupNat qLeft.toList).toArray[i]'hiLt) #[] := by
      unfold ProverZKRSTable.openCols MerkleTree.openMulti
      rw [Array.getD, dif_pos (by simpa using hiLt)]
      simp
    dsimp only
    rw [hColIdxEq, hLeafEq]
    unfold buildSingleBlockMaskedCodeword
    dsimp only
    rw [hLeftCommitEq]
    rw [Array.getD, dif_pos (by rw [Array.size_ofFn]; exact hColIdxLt)]
    simp
  have hRightFoldOk :
      ((List.range (sortDedupNat qRight.toList).toArray.size).all fun i =>
        let colIdx := (sortDedupNat qRight.toList).toArray.getD i 0
        let col := (rightBlk.zkrsTable.openCols qRight).codewordColLeaves.getD i #[]
        let maskVal := ofF (col.getD 0 0)
        let realVals := Array.ofFn (n := rightBlk.block.commitment.numRealRows) fun ⟨r, _⟩ =>
          ofF (col.getD (rightBlk.block.commitment.encoding.foldedMaskRows + r) 0)
        (buildSingleBlockMaskedCodeword rightBlk.zkrsTable gamma).getD colIdx zeroE ==
          addE maskVal (foldPowersE gamma realVals)) = true := by
    rw [List.all_eq_true]
    intro i hi
    have hiLt : i < (sortDedupNat qRight.toList).toArray.size := List.mem_range.mp hi
    have hColIdxEq : (sortDedupNat qRight.toList).toArray.getD i 0 =
        (sortDedupNat qRight.toList).toArray[i]'hiLt := by rw [Array.getD, dif_pos hiLt]; rfl
    have hColIdxLt : (sortDedupNat qRight.toList).toArray[i]'hiLt <
        rightBlk.block.commitment.encoding.codewordWidth := by
      have hmem : (sortDedupNat qRight.toList).toArray[i]'hiLt ∈ sortDedupNat qRight.toList := by
        simp
      have hmemQ : (sortDedupNat qRight.toList).toArray[i]'hiLt ∈ qRight.toList :=
        rb_mem_sortDedupNat _ _ hmem
      rcases List.getElem_of_mem hmemQ with ⟨idx, hidx, heq⟩
      have hidx' : idx < qRight.size := by simpa using hidx
      rw [← heq]
      exact deriveReblindQueryCols_lt tr6 "lsm.rb.qR" _ numQueries hRightCwPos idx hidx'
    have hLeafEq : (rightBlk.zkrsTable.openCols qRight).codewordColLeaves.getD i #[] =
        rightBlk.zkrsTable.codewordCols.getD ((sortDedupNat qRight.toList).toArray[i]'hiLt) #[] := by
      unfold ProverZKRSTable.openCols MerkleTree.openMulti
      rw [Array.getD, dif_pos (by simpa using hiLt)]
      simp
    dsimp only
    rw [hColIdxEq, hLeafEq]
    unfold buildSingleBlockMaskedCodeword
    dsimp only
    rw [hRightCommitEq]
    rw [Array.getD, dif_pos (by rw [Array.size_ofFn]; exact hColIdxLt)]
    simp
  have hMergedFoldOk :
      ((List.range (sortDedupNat qMerged.toList).toArray.size).all fun i =>
        let colIdx := (sortDedupNat qMerged.toList).toArray.getD i 0
        let col := (mergedTable.openCols qMerged).codewordColLeaves.getD i #[]
        let maskVal := ofF (col.getD 0 0)
        let lVals := Array.ofFn (n := leftBlk.block.commitment.numRealRows) fun ⟨r, _⟩ =>
          ofF (col.getD (mergedCommit.encoding.foldedMaskRows + r) 0)
        let rVals := Array.ofFn (n := rightBlk.block.commitment.numRealRows) fun ⟨r, _⟩ =>
          ofF (col.getD (mergedCommit.encoding.foldedMaskRows + leftBlk.block.commitment.numRealRows + r) 0)
        let combined := addE (foldPowersE gamma lVals) (mulE (foldPowersE gamma rVals) alpha)
        (buildMergedBlockMaskedCodeword mergedTable
          leftBlk.block.commitment.numRealRows rightBlk.block.commitment.numRealRows gamma alpha).getD colIdx zeroE ==
          addE maskVal combined) = true := by
    rw [List.all_eq_true]
    intro i hi
    have hiLt : i < (sortDedupNat qMerged.toList).toArray.size := List.mem_range.mp hi
    have hColIdxEq : (sortDedupNat qMerged.toList).toArray.getD i 0 =
        (sortDedupNat qMerged.toList).toArray[i]'hiLt := by rw [Array.getD, dif_pos hiLt]; rfl
    have hColIdxLt : (sortDedupNat qMerged.toList).toArray[i]'hiLt <
        mergedCommit.encoding.codewordWidth := by
      have hmem : (sortDedupNat qMerged.toList).toArray[i]'hiLt ∈ sortDedupNat qMerged.toList := by
        simp
      have hmemQ : (sortDedupNat qMerged.toList).toArray[i]'hiLt ∈ qMerged.toList :=
        rb_mem_sortDedupNat _ _ hmem
      rcases List.getElem_of_mem hmemQ with ⟨idx, hidx, heq⟩
      have hidx' : idx < qMerged.size := by simpa using hidx
      rw [← heq]
      exact deriveReblindQueryCols_lt tr7 "lsm.rb.qM" _ numQueries hMergedCwPos idx hidx'
    have hLeafEq : (mergedTable.openCols qMerged).codewordColLeaves.getD i #[] =
        mergedTable.codewordCols.getD ((sortDedupNat qMerged.toList).toArray[i]'hiLt) #[] := by
      unfold ProverZKRSTable.openCols MerkleTree.openMulti
      rw [Array.getD, dif_pos (by simpa using hiLt)]
      simp
    dsimp only
    rw [hColIdxEq, hLeafEq]
    unfold buildMergedBlockMaskedCodeword
    dsimp only
    have hMCommitEq : mergedTable.commitment = mergedCommit := rfl
    rw [hMCommitEq]
    rw [Array.getD, dif_pos (by rw [Array.size_ofFn]; exact hColIdxLt)]
    simp
  -- Combine all branches cleanly
  have hPayloadNe :
      (addE
        (addE
          (addE (reblindRowsSliceEvalE gamma delta mergedRealRows k 0 leftBlk.block.commitment.numRealRows)
                (mulE (reblindRowsSliceEvalE gamma delta mergedRealRows k
                  leftBlk.block.commitment.numRealRows rightBlk.block.commitment.numRealRows) alpha))
          (reblindRowEvalE delta (mergedTable.encodedRows.getD 0 #[]) k))
        (addE (reblindRowEvalE delta (leftBlk.zkrsTable.encodedRows.getD 0 #[]) k)
              (mulE (reblindRowEvalE delta (rightBlk.zkrsTable.encodedRows.getD 0 #[]) k) alpha)) !=
      addE (reblindRowEvalE delta (mergedTable.encodedRows.getD 0 #[]) k)
        (addE (addE (reblindRowsSliceEvalE gamma delta leftBlk.realRows k 0 leftBlk.block.commitment.numRealRows)
                    (reblindRowEvalE delta (leftBlk.zkrsTable.encodedRows.getD 0 #[]) k))
              (mulE (addE (reblindRowsSliceEvalE gamma delta rightBlk.realRows k 0 rightBlk.block.commitment.numRealRows)
                          (reblindRowEvalE delta (rightBlk.zkrsTable.encodedRows.getD 0 #[]) k)) alpha))) = false := by
    rw [hPayloadEq]; simp
  have hIdxL : (leftBlk.zkrsTable.openCols qLeft).colIndices = (sortDedupNat qLeft.toList).toArray := rfl
  have hIdxR : (rightBlk.zkrsTable.openCols qRight).colIndices = (sortDedupNat qRight.toList).toArray := rfl
  have hIdxM : (mergedTable.openCols qMerged).colIndices = (sortDedupNat qMerged.toList).toArray := rfl
  have hOpensCond :
      ((leftBlk.zkrsTable.openCols qLeft).colIndices != (sortDedupNat qLeft.toList).toArray ||
       (rightBlk.zkrsTable.openCols qRight).colIndices != (sortDedupNat qRight.toList).toArray ||
       (mergedTable.openCols qMerged).colIndices != (sortDedupNat qMerged.toList).toArray ||
       !zkrsVerifyColOpening leftBlk.block.commitment (leftBlk.zkrsTable.openCols qLeft) ||
       !zkrsVerifyColOpening rightBlk.block.commitment (rightBlk.zkrsTable.openCols qRight) ||
       !zkrsVerifyColOpening mergedCommit (mergedTable.openCols qMerged)) = false := by
    simp [hIdxL, hIdxR, hIdxM, hLeftOpen, hRightOpen, hMergedOpen]
  let tr8 := (deriveReblindQueryCols tr7 "lsm.rb.qM" mergedCommit.encoding.codewordWidth numQueries).2
  change (if (lvl != lvl ||
       leftBlk.block.level != lvl ||
       rightBlk.block.level != lvl ||
       leftBlk.block.commitment.merkleRoot != leftBlk.block.commitment.merkleRoot ||
       rightBlk.block.commitment.merkleRoot != rightBlk.block.commitment.merkleRoot ||
       lvl + 1 != lvl + 1 ||
       2 ^ (lvl + 1) != 2 ^ (lvl + 1) ||
       leftBlk.block.startTurn != leftBlk.block.startTurn ||
       q != q ||
       (0 : Nat) != 0 ||
       lsmLevelMaskBudget (lvl + 1) q != lsmLevelMaskBudget (lvl + 1) q ||
       decide (mergedCommit.encoding.maskSymbolsPerRow < lsmLevelMaskBudget (lvl + 1) q) ||
       mergedCommit.numRealRows !=
         leftBlk.block.commitment.numRealRows + rightBlk.block.commitment.numRealRows ||
       mergedCommit.encoding.messageWidth != k ||
       (buildSingleBlockMaskedCodeword leftBlk.zkrsTable gamma).size !=
         leftBlk.block.commitment.encoding.codewordWidth ||
       (buildSingleBlockMaskedCodeword rightBlk.zkrsTable gamma).size !=
         rightBlk.block.commitment.encoding.codewordWidth ||
       (buildMergedBlockMaskedCodeword mergedTable
         leftBlk.block.commitment.numRealRows rightBlk.block.commitment.numRealRows gamma alpha).size !=
         mergedCommit.encoding.codewordWidth ||
       (leftBlk.block.commitment.encoding.codewordWidth == 0) ||
       (rightBlk.block.commitment.encoding.codewordWidth == 0) ||
       (mergedCommit.encoding.codewordWidth == 0)) then
      none
    else
      if (addE
        (addE
          (addE (reblindRowsSliceEvalE gamma delta mergedRealRows k 0 leftBlk.block.commitment.numRealRows)
                (mulE (reblindRowsSliceEvalE gamma delta mergedRealRows k
                  leftBlk.block.commitment.numRealRows rightBlk.block.commitment.numRealRows) alpha))
          (reblindRowEvalE delta (mergedTable.encodedRows.getD 0 #[]) k))
        (addE (reblindRowEvalE delta (leftBlk.zkrsTable.encodedRows.getD 0 #[]) k)
              (mulE (reblindRowEvalE delta (rightBlk.zkrsTable.encodedRows.getD 0 #[]) k) alpha)) !=
      addE (reblindRowEvalE delta (mergedTable.encodedRows.getD 0 #[]) k)
        (addE (addE (reblindRowsSliceEvalE gamma delta leftBlk.realRows k 0 leftBlk.block.commitment.numRealRows)
                    (reblindRowEvalE delta (leftBlk.zkrsTable.encodedRows.getD 0 #[]) k))
              (mulE (addE (reblindRowsSliceEvalE gamma delta rightBlk.realRows k 0 rightBlk.block.commitment.numRealRows)
                          (reblindRowEvalE delta (rightBlk.zkrsTable.encodedRows.getD 0 #[]) k)) alpha))) then
        none
      else
        if ((leftBlk.zkrsTable.openCols qLeft).colIndices != (sortDedupNat qLeft.toList).toArray ||
            (rightBlk.zkrsTable.openCols qRight).colIndices != (sortDedupNat qRight.toList).toArray ||
            (mergedTable.openCols qMerged).colIndices != (sortDedupNat qMerged.toList).toArray ||
            !zkrsVerifyColOpening leftBlk.block.commitment (leftBlk.zkrsTable.openCols qLeft) ||
            !zkrsVerifyColOpening rightBlk.block.commitment (rightBlk.zkrsTable.openCols qRight) ||
            !zkrsVerifyColOpening mergedCommit (mergedTable.openCols qMerged)) then
          none
        else
          if (((List.range (sortDedupNat qLeft.toList).toArray.size).all fun i =>
                let colIdx := (sortDedupNat qLeft.toList).toArray.getD i 0
                let col := (leftBlk.zkrsTable.openCols qLeft).codewordColLeaves.getD i #[]
                let maskVal := ofF (col.getD 0 0)
                let realVals := Array.ofFn (n := leftBlk.block.commitment.numRealRows) fun ⟨r, _⟩ =>
                  ofF (col.getD (leftBlk.block.commitment.encoding.foldedMaskRows + r) 0)
                (buildSingleBlockMaskedCodeword leftBlk.zkrsTable gamma).getD colIdx zeroE ==
                  addE maskVal (foldPowersE gamma realVals)) &&
              ((List.range (sortDedupNat qRight.toList).toArray.size).all fun i =>
                let colIdx := (sortDedupNat qRight.toList).toArray.getD i 0
                let col := (rightBlk.zkrsTable.openCols qRight).codewordColLeaves.getD i #[]
                let maskVal := ofF (col.getD 0 0)
                let realVals := Array.ofFn (n := rightBlk.block.commitment.numRealRows) fun ⟨r, _⟩ =>
                  ofF (col.getD (rightBlk.block.commitment.encoding.foldedMaskRows + r) 0)
                (buildSingleBlockMaskedCodeword rightBlk.zkrsTable gamma).getD colIdx zeroE ==
                  addE maskVal (foldPowersE gamma realVals)) &&
              ((List.range (sortDedupNat qMerged.toList).toArray.size).all fun i =>
                let colIdx := (sortDedupNat qMerged.toList).toArray.getD i 0
                let col := (mergedTable.openCols qMerged).codewordColLeaves.getD i #[]
                let maskVal := ofF (col.getD 0 0)
                let lVals := Array.ofFn (n := leftBlk.block.commitment.numRealRows) fun ⟨r, _⟩ =>
                  ofF (col.getD (mergedCommit.encoding.foldedMaskRows + r) 0)
                let rVals := Array.ofFn (n := rightBlk.block.commitment.numRealRows) fun ⟨r, _⟩ =>
                  ofF (col.getD (mergedCommit.encoding.foldedMaskRows + leftBlk.block.commitment.numRealRows + r) 0)
                let combined := addE (foldPowersE gamma lVals) (mulE (foldPowersE gamma rVals) alpha)
                (buildMergedBlockMaskedCodeword mergedTable
                  leftBlk.block.commitment.numRealRows rightBlk.block.commitment.numRealRows gamma alpha).getD colIdx zeroE ==
                  addE maskVal combined)) then
            some tr8
          else none) = some tr8
  rw [hHdrFalse]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [hPayloadNe]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [hOpensCond]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [hLeftFoldOk, hRightFoldOk, hMergedFoldOk]
  simp

/-! ## 5. 3-Pillar Hiding Invariant for Unbounded `N → ∞` (`reblindedLSM_never_exhausts_mask_budget`) -/

/-- Pure structural binary carry step on a reversed re-blinded LSM stack (smallest level at head).
    First increments `usedQueries` on all existing blocks (`recordTurnQuery`), then cascades
    equal-level merges using `merge` (which resets `usedQueries := 0` and provisions
    `maskBudget = 2^(ℓ+1) * q`). -/
def reblindCarryLSM (merge : ReblindedLSMBlock → ReblindedLSMBlock → ReblindedLSMBlock) :
    List ReblindedLSMBlock → ReblindedLSMBlock → List ReblindedLSMBlock
  | [], cur => [cur]
  | top :: rest, cur =>
    if top.level == cur.level then
      reblindCarryLSM merge rest (merge top cur)
    else
      cur :: top :: rest

/-- Pure structural re-blinded LSM turn transition on `ReblindedLSMState`. -/
def reblindedLSMStep (merge : ReblindedLSMBlock → ReblindedLSMBlock → ReblindedLSMBlock)
    (st : ReblindedLSMState) (newBlk : ReblindedLSMBlock) : ReblindedLSMState :=
  let queriedRev := (st.blocks.map (·.recordTurnQuery)).toList.reverse
  { st with
    totalTurns := st.totalTurns + 1
    blocks := (reblindCarryLSM merge queriedRev newBlk).reverse.toArray }

/-- Exact binary-representation + query-age invariant for a reversed re-blinded LSM stack:
    `ReblindedLSMRep n rem k q revBlocks` holds when `totalTurns = n * 2^k + rem` (`rem < 2^k`),
    every active level-`ℓ` block has `maskBudget = 2^ℓ * q ≤ commitment.encoding.maskSymbolsPerRow`
    and exact age `usedQueries = (totalTurns % 2^ℓ) * q` (which is strictly `< 2^ℓ * q`!). -/
inductive ReblindedLSMRep : Nat → Nat → Nat → Nat → List ReblindedLSMBlock → Prop where
  | zero (rem k q : Nat) (hrem : rem < 2 ^ k) :
      ReblindedLSMRep 0 rem k q []
  | even (n rem k q : Nat) (bs : List ReblindedLSMBlock)
      (hne : n ≠ 0) (heven : n % 2 = 0) (hrem : rem < 2 ^ k)
      (h : ReblindedLSMRep (n / 2) rem (k + 1) q bs) :
      ReblindedLSMRep n rem k q bs
  | odd (n rem k q : Nat) (top : ReblindedLSMBlock) (rest : List ReblindedLSMBlock)
      (hodd : n % 2 = 1) (hrem : rem < 2 ^ k)
      (hlvl : top.level = k) (hspan : top.turnSpan = 2 ^ k)
      (hq : top.queriesPerTurn = q)
      (hbudget : top.maskBudget = lsmLevelMaskBudget k q)
      (hmask : top.maskBudget ≤ top.commitment.encoding.maskSymbolsPerRow)
      (hused : top.usedQueries = rem * q)
      (h : ReblindedLSMRep (n / 2) (2 ^ k + rem) (k + 1) q rest) :
      ReblindedLSMRep n rem k q (top :: rest)

/-- Empty initial `ReblindedLSMState` satisfies `ReblindedLSMRep 0 0 0 q []`. -/
theorem reblindedLSMRep_empty (q : Nat) : ReblindedLSMRep 0 0 0 q [] :=
  ReblindedLSMRep.zero 0 0 q (by decide)

private theorem reblindedLSMRep_head_ge {n rem k q : Nat} {top : ReblindedLSMBlock}
    {rest : List ReblindedLSMBlock} (h : ReblindedLSMRep n rem k q (top :: rest)) :
    k ≤ top.level := by
  generalize hEq : (top :: rest) = bs at h
  induction h generalizing top rest with
  | zero _ _ _ _ => cases hEq
  | even _ _ _ _ _ _ _ _ _ ih =>
    have := ih hEq; omega
  | odd _ _ _ _ _ _ _ _ hlvl _ _ _ _ _ _ _ =>
    cases hEq; omega

private theorem reblindedLSMRep_length {n rem k q : Nat} {bs : List ReblindedLSMBlock}
    (h : ReblindedLSMRep n rem k q bs) : bs.length = popcount n := by
  induction h with
  | zero _ _ _ _ => unfold popcount; simp
  | even n _ _ _ _ hne heven _ _ ih =>
    conv => rhs; unfold popcount
    rw [dif_neg hne, heven, Nat.zero_add]
    exact ih
  | odd n _ _ _ _ _ hodd _ _ _ _ _ _ _ _ ih =>
    have hne : n ≠ 0 := by omega
    conv => rhs; unfold popcount
    rw [dif_neg hne, hodd, List.length_cons, ih]
    omega

/-- Incrementing `usedQueries` by `q` on all blocks advances `rem ↦ rem + 1` whenever
    `rem + 1 < 2^k`. -/
private theorem reblindedLSMRep_recordQuery {n rem k q : Nat} {bs : List ReblindedLSMBlock}
    (h : ReblindedLSMRep n rem k q bs) (hrem' : rem + 1 < 2 ^ k) :
    ReblindedLSMRep n (rem + 1) k q (bs.map (·.recordTurnQuery)) := by
  induction h with
  | zero rem k q _ =>
    exact ReblindedLSMRep.zero (rem + 1) k q hrem'
  | even n rem k q bs hne heven _ _ ih =>
    have hpow : 2 ^ k < 2 ^ (k + 1) := by
      rw [Nat.pow_succ]; have : 0 < 2 ^ k := Nat.two_pow_pos k; omega
    exact ReblindedLSMRep.even n (rem + 1) k q _ hne heven hrem' (ih (by omega))
  | odd n rem k q top rest hodd _ hlvl hspan hq hbudget hmask hused _ ih =>
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    have hused' : (top.recordTurnQuery).usedQueries = (rem + 1) * q := by
      simp [ReblindedLSMBlock.recordTurnQuery, hused, hq, Nat.succ_mul]
    have hnext : 2 ^ k + rem + 1 < 2 ^ (k + 1) := by omega
    have hih := ih hnext
    have hrew : 2 ^ k + rem + 1 = 2 ^ k + (rem + 1) := by omega
    rw [hrew] at hih
    exact ReblindedLSMRep.odd n (rem + 1) k q top.recordTurnQuery _ hodd hrem'
      hlvl hspan hq hbudget hmask hused' hih

/-- Core carry-preservation lemma: whenever `rem + 1 = 2^k` (a carry arrives at level `k`) and
    `cur` is a freshly re-blinded level-`k` block (`usedQueries = 0`), `reblindCarryLSM` on
    `bs.map recordTurnQuery` preserves `ReblindedLSMRep (n + 1) 0 k q`. -/
private theorem reblindCarryLSM_preserves_rep
    (merge : ReblindedLSMBlock → ReblindedLSMBlock → ReblindedLSMBlock)
    (q : Nat)
    (hMergeLvl : ∀ a b, a.level = b.level → (merge a b).level = b.level + 1)
    (hMergeSpan : ∀ a b, a.level = b.level → (merge a b).turnSpan = 2 ^ (b.level + 1))
    (hMergeQ : ∀ a b, a.level = b.level → b.queriesPerTurn = q → (merge a b).queriesPerTurn = q)
    (hMergeBudget : ∀ a b, a.level = b.level → b.queriesPerTurn = q →
      (merge a b).maskBudget = lsmLevelMaskBudget (b.level + 1) q)
    (hMergeMask : ∀ a b, a.level = b.level → b.queriesPerTurn = q →
      (merge a b).maskBudget ≤ (merge a b).commitment.encoding.maskSymbolsPerRow)
    (hMergeUsed : ∀ a b, a.level = b.level → (merge a b).usedQueries = 0)
    {n rem k : Nat} {bs : List ReblindedLSMBlock}
    (hRep : ReblindedLSMRep n rem k q bs)
    (hCarry : rem + 1 = 2 ^ k)
    (cur : ReblindedLSMBlock)
    (hCurLvl : cur.level = k) (hCurSpan : cur.turnSpan = 2 ^ k)
    (hCurQ : cur.queriesPerTurn = q)
    (hCurBudget : cur.maskBudget = lsmLevelMaskBudget k q)
    (hCurMask : cur.maskBudget ≤ cur.commitment.encoding.maskSymbolsPerRow)
    (hCurUsed : cur.usedQueries = 0) :
    ReblindedLSMRep (n + 1) 0 k q (reblindCarryLSM merge (bs.map (·.recordTurnQuery)) cur) := by
  induction hRep generalizing cur with
  | zero rem k q _ =>
    simp only [List.map_nil, reblindCarryLSM]
    have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
    have hpow : 2 ^ k < 2 ^ (k + 1) := by rw [Nat.pow_succ]; omega
    exact ReblindedLSMRep.odd 1 0 k q cur [] (by omega) hpos hCurLvl hCurSpan hCurQ
      hCurBudget hCurMask (by simp [hCurUsed])
      (ReblindedLSMRep.zero (2 ^ k + 0) (k + 1) q (by omega))
  | even n rem k q bs hne heven _ hHalf _ =>
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
    have hInc : ReblindedLSMRep (n / 2) (rem + 1) (k + 1) q (bs.map (·.recordTurnQuery)) :=
      reblindedLSMRep_recordQuery hHalf (by omega)
    have hRest : ReblindedLSMRep ((n + 1) / 2) (2 ^ k + 0) (k + 1) q (bs.map (·.recordTurnQuery)) := by
      simpa [show (n + 1) / 2 = n / 2 by omega, show 2 ^ k + 0 = rem + 1 by omega] using hInc
    cases hBs : bs.map (·.recordTurnQuery) with
    | nil =>
      simp only [reblindCarryLSM]
      rw [hBs] at hRest
      exact ReblindedLSMRep.odd (n + 1) 0 k q cur [] (by omega) hpos hCurLvl hCurSpan hCurQ
        hCurBudget hCurMask (by simp [hCurUsed]) hRest
    | cons top rest =>
      rw [hBs] at hRest
      have hge : k + 1 ≤ top.level := reblindedLSMRep_head_ge hRest
      have hneLvl : (top.level == cur.level) = false := by
        simp only [beq_eq_false_iff_ne]; omega
      simp only [reblindCarryLSM, hneLvl, Bool.false_eq_true, ↓reduceIte]
      exact ReblindedLSMRep.odd (n + 1) 0 k q cur (top :: rest) (by omega) hpos
        hCurLvl hCurSpan hCurQ hCurBudget hCurMask (by simp [hCurUsed]) hRest
  | odd n rem k q top rest hodd _ hlvl _ _ _ _ _ hHalf ih =>
    have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    have heq : (top.recordTurnQuery).level = cur.level := by
      simp [ReblindedLSMBlock.recordTurnQuery, hlvl, hCurLvl]
    have hbeq : ((top.recordTurnQuery).level == cur.level) = true := beq_iff_eq.mpr heq
    simp only [List.map_cons, reblindCarryLSM, hbeq, ↓reduceIte]
    have hNext := ih hMergeQ hMergeBudget hMergeMask (by omega) (merge top.recordTurnQuery cur)
      (by rw [hMergeLvl _ _ heq, hCurLvl])
      (by rw [hMergeSpan _ _ heq, hCurLvl])
      (hMergeQ _ _ heq hCurQ)
      (by rw [hMergeBudget _ _ heq hCurQ, hCurLvl])
      (hMergeMask _ _ heq hCurQ)
      (hMergeUsed _ _ heq)
    exact ReblindedLSMRep.even (n + 1) 0 k q _ (by omega) (by omega) hpos
      (by simpa [show (n + 1) / 2 = n / 2 + 1 by omega] using hNext)

/-- Every block in a `ReblindedLSMRep` stack strictly obeys the ZK-RS column-hiding budget
    `b.usedQueries + q ≤ b.maskBudget` and `b.commitment.encoding.hidesQueries (b.usedQueries + q)`. -/
private theorem reblindedLSMRep_all_within_budget {n rem k q : Nat}
    {bs : List ReblindedLSMBlock} (h : ReblindedLSMRep n rem k q bs) :
    ∀ b ∈ bs,
      b.maskBudget = lsmLevelMaskBudget b.level q ∧
      b.usedQueries + q ≤ b.maskBudget ∧
      b.commitment.encoding.hidesQueries (b.usedQueries + q) := by
  induction h with
  | zero _ _ _ _ =>
    intro b hb; cases hb
  | even _ _ _ _ _ _ _ _ _ ih =>
    exact ih
  | odd n rem k q top rest _ hrem hlvl _ _ hbudget hmask hused _ ih =>
    intro b hb
    rcases List.mem_cons.mp hb with rfl | hmem
    · have h1 : (rem + 1) * q ≤ (2 ^ k) * q := Nat.mul_le_mul_right q (by omega)
      have h2 : b.usedQueries + q ≤ b.maskBudget := by
        rw [hused, hbudget, lsmLevelMaskBudget]
        simpa [Nat.succ_mul] using h1
      refine ⟨by rw [hlvl]; exact hbudget, h2, Nat.le_trans h2 hmask⟩
    · exact ih b hmem

/-- **Machine-Checked Theorem 2 (`reblindedLSM_never_exhausts_mask_budget` — Unbounded `N → ∞`):**
    For EVERY turn transition `st ↦ reblindedLSMStep merge st newBlk` (for arbitrarily large
    `st.totalTurns : Nat`, with **zero** `N_max` cap!):
    1. `ReblindedLSMRep (st.totalTurns + 1) 0 0 q st'.blocks.toList.reverse` is preserved.
    2. Every active level-`ℓ` block `b ∈ st'.blocks` satisfies:
       - `b.maskBudget = lsmLevelMaskBudget b.level q` (`= 2^ℓ * q`),
       - `b.usedQueries + q ≤ b.maskBudget` (never exhausts its column-axis mask budget!), and
       - `b.commitment.encoding.hidesQueries (b.usedQueries + q)` (preserves FlashProve's
         `Code.Enc.Props.hides_table` for unbounded horizon `N → ∞`!).
    3. Active block count remains `st'.blocks.size = popcount (st.totalTurns + 1)` (`O(log t)`). -/
theorem reblindedLSM_never_exhausts_mask_budget
    (merge : ReblindedLSMBlock → ReblindedLSMBlock → ReblindedLSMBlock)
    (st : ReblindedLSMState) (newBlk : ReblindedLSMBlock) (q : Nat)
    (hRep : ReblindedLSMRep st.totalTurns 0 0 q st.blocks.toList.reverse)
    (hMergeLvl : ∀ a b, a.level = b.level → (merge a b).level = b.level + 1)
    (hMergeSpan : ∀ a b, a.level = b.level → (merge a b).turnSpan = 2 ^ (b.level + 1))
    (hMergeQ : ∀ a b, a.level = b.level → b.queriesPerTurn = q → (merge a b).queriesPerTurn = q)
    (hMergeBudget : ∀ a b, a.level = b.level → b.queriesPerTurn = q →
      (merge a b).maskBudget = lsmLevelMaskBudget (b.level + 1) q)
    (hMergeMask : ∀ a b, a.level = b.level → b.queriesPerTurn = q →
      (merge a b).maskBudget ≤ (merge a b).commitment.encoding.maskSymbolsPerRow)
    (hMergeUsed : ∀ a b, a.level = b.level → (merge a b).usedQueries = 0)
    (hNewLvl : newBlk.level = 0) (hNewSpan : newBlk.turnSpan = 1)
    (hNewQ : newBlk.queriesPerTurn = q)
    (hNewBudget : newBlk.maskBudget = lsmLevelMaskBudget 0 q)
    (hNewMask : newBlk.maskBudget ≤ newBlk.commitment.encoding.maskSymbolsPerRow)
    (hNewUsed : newBlk.usedQueries = 0) :
    let st' := reblindedLSMStep merge st newBlk
    ReblindedLSMRep st'.totalTurns 0 0 q st'.blocks.toList.reverse ∧
    st'.blocks.size = popcount st'.totalTurns ∧
    (∀ b ∈ st'.blocks.toList,
      b.maskBudget = lsmLevelMaskBudget b.level q ∧
      b.usedQueries + q ≤ b.maskBudget ∧
      b.commitment.encoding.hidesQueries (b.usedQueries + q)) := by
  have hMapRev :
      (st.blocks.map (·.recordTurnQuery)).toList.reverse =
      st.blocks.toList.reverse.map (·.recordTurnQuery) := by
    simp [List.map_reverse]
  have hNextRep :
      ReblindedLSMRep (st.totalTurns + 1) 0 0 q
        (reblindCarryLSM merge (st.blocks.map (·.recordTurnQuery)).toList.reverse newBlk) := by
    rw [hMapRev]
    exact reblindCarryLSM_preserves_rep merge q
      hMergeLvl hMergeSpan hMergeQ hMergeBudget hMergeMask hMergeUsed
      hRep (by decide) newBlk hNewLvl hNewSpan hNewQ hNewBudget hNewMask hNewUsed
  dsimp only [reblindedLSMStep]
  have hRev :
      ((reblindCarryLSM merge (st.blocks.map (·.recordTurnQuery)).toList.reverse newBlk).reverse.toArray).toList.reverse =
      reblindCarryLSM merge (st.blocks.map (·.recordTurnQuery)).toList.reverse newBlk := by
    simp
  refine ⟨by rw [hRev]; exact hNextRep, ?_, ?_⟩
  · have hLen := reblindedLSMRep_length hNextRep
    simpa using hLen
  · intro b hb
    have hbRev : b ∈ reblindCarryLSM merge (st.blocks.map (·.recordTurnQuery)).toList.reverse newBlk := by
      have : b ∈ (reblindCarryLSM merge (st.blocks.map (·.recordTurnQuery)).toList.reverse newBlk).reverse := by
        simpa using hb
      exact List.mem_reverse.mp this
    exact reblindedLSMRep_all_within_budget hNextRep b hbRev

/-! ## 6. Extrinsic Layer 1 Online-Asymptotic Theorems (`O(1)` Mask Ratio vs. Static `Θ(N)`) -/

/-- Exact total RS mask symbols written across an `N`-turn session under **static** lifetime
    masking (every turn's KV block must be provisioned up front with `(N - 1) * q` mask symbols):
    `staticTotalMaskSymbols N q = N * (N - 1) * q` (`Θ(N² · q)`). -/
def staticTotalMaskSymbols (N q : Nat) : Nat :=
  N * kvRepeatedOpeningMaskBudget N q

/-- Exact total RS mask symbols written across an `N`-turn session under **explicit LSM
    re-blinding** (every level `ℓ ≤ Nat.log2 N` is created `N / 2^ℓ` times, each time with
    fresh mask symbols `2^ℓ * q`). -/
def reblindedLSMTotalMaskSymbols (N q : Nat) : Nat :=
  (List.range (Nat.log2 N + 1)).foldl
    (fun acc ℓ => acc + (N / 2 ^ ℓ) * lsmLevelMaskBudget ℓ q) 0

/-- **Machine-Checked Theorem 3 (`reblindedLSM_mask_ratio_const` — Exact `O(1)` Mask Ratio):**
    At EVERY binary LSM level `ℓ` (independent of both `ℓ` and total turn count `N`!):
    1. Exact cross-multiplied ratio: `r_ℓ * D0 = q * payloadElems_ℓ`
       (`lsmLevelMaskBudget ℓ q * D0 = q * lsmLevelPayloadElems ℓ D0`).
    2. Scaled integer ratio (e.g., basis points `scale = 10000`):
       `(scale * r_ℓ) / payloadElems_ℓ = (scale * q) / D0`.
    Hence the mask-to-payload ratio is **identically constant `q / D0` (`O(1)`)** as `N → ∞`! -/
theorem reblindedLSM_mask_ratio_const (ℓ q D0 scale : Nat) :
    lsmLevelMaskBudget ℓ q * D0 = q * lsmLevelPayloadElems ℓ D0 ∧
    (scale * lsmLevelMaskBudget ℓ q) / lsmLevelPayloadElems ℓ D0 = (scale * q) / D0 := by
  unfold lsmLevelMaskBudget lsmLevelPayloadElems
  constructor
  · simp [Nat.mul_comm, Nat.mul_left_comm]
  · have hpos : 0 < 2 ^ ℓ := Nat.two_pow_pos ℓ
    have hnum : scale * (2 ^ ℓ * q) = (2 ^ ℓ) * (scale * q) := by
      simp [Nat.mul_left_comm]
    rw [hnum, Nat.mul_div_mul_left _ _ hpos]

private theorem reblindedLSM_foldl_le (N q : Nat) (k : Nat) :
    (List.range k).foldl
      (fun acc ℓ => acc + (N / 2 ^ ℓ) * lsmLevelMaskBudget ℓ q) 0 ≤
      k * (N * q) := by
  induction k with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.foldl_append]
    simp only [List.foldl_cons, List.foldl_nil, Nat.succ_mul]
    have hTerm : (N / 2 ^ m) * lsmLevelMaskBudget m q ≤ N * q := by
      unfold lsmLevelMaskBudget
      have hdiv : (N / 2 ^ m) * (2 ^ m) ≤ N := by
        simpa [Nat.mul_comm] using Nat.mul_div_le N (2 ^ m)
      calc
        (N / 2 ^ m) * (2 ^ m * q) = ((N / 2 ^ m) * 2 ^ m) * q := by
          rw [Nat.mul_assoc]
        _ ≤ N * q := Nat.mul_le_mul_right q hdiv
    omega

private theorem log2_succ_lt_pred (N : Nat) (hN : 5 ≤ N) : Nat.log2 N + 1 < N - 1 := by
  by_cases h10 : 10 ≤ N
  · have hge2 : 2 ≤ N := by omega
    have hhalf : 5 ≤ N / 2 := by omega
    have ih := log2_succ_lt_pred (N / 2) hhalf
    have hlog : Nat.log2 N = Nat.log2 (N / 2) + 1 := by
      rw [Nat.log2_def]; simp [hge2]
    omega
  · have : N = 5 ∨ N = 6 ∨ N = 7 ∨ N = 8 ∨ N = 9 := by omega
    rcases this with rfl | rfl | rfl | rfl | rfl <;> decide
termination_by N
decreasing_by omega

/-- **Machine-Checked Theorem 4 (`reblindedLSM_beats_static_mask_asymptotic`):**
    Strict asymptotic separation between Explicit LSM Re-Blinding and Static Lifetime Masking:
    1. **Per-Block Strict Win:** For any `N ≥ 2`, `q ≥ 1`, and level `ℓ` with `2^ℓ < N - 1`,
       `lsmLevelMaskBudget ℓ q < kvRepeatedOpeningMaskBudget N q` (`2^ℓ * q < (N - 1) * q`).
    2. **`O(N log N · q)` Total Amortized Mask Work:** For EVERY `N` and `q`,
       `reblindedLSMTotalMaskSymbols N q ≤ N * (Nat.log2 N + 1) * q`.
    3. **Strict Total-Session Dominance over Static `Θ(N² q)`:** For EVERY `N ≥ 5` and `q ≥ 1`,
       `reblindedLSMTotalMaskSymbols N q < staticTotalMaskSymbols N q`. -/
theorem reblindedLSM_beats_static_mask_asymptotic (N ℓ q : Nat) :
    (2 ≤ N → 1 ≤ q → 2 ^ ℓ < N - 1 →
      lsmLevelMaskBudget ℓ q < kvRepeatedOpeningMaskBudget N q) ∧
    (reblindedLSMTotalMaskSymbols N q ≤ N * (Nat.log2 N + 1) * q) ∧
    (5 ≤ N → 1 ≤ q → reblindedLSMTotalMaskSymbols N q < staticTotalMaskSymbols N q) := by
  refine ⟨?_, ?_, ?_⟩
  · intro _ hq hlt
    unfold lsmLevelMaskBudget kvRepeatedOpeningMaskBudget
    exact Nat.mul_lt_mul_of_pos_right hlt (by omega)
  · unfold reblindedLSMTotalMaskSymbols
    have hle := reblindedLSM_foldl_le N q (Nat.log2 N + 1)
    have hcomm : (Nat.log2 N + 1) * (N * q) = N * (Nat.log2 N + 1) * q := by
      simp [Nat.mul_assoc, Nat.mul_left_comm]
    omega
  · intro hN hq
    have hUpper : reblindedLSMTotalMaskSymbols N q ≤ N * (Nat.log2 N + 1) * q := by
      unfold reblindedLSMTotalMaskSymbols
      have hle := reblindedLSM_foldl_le N q (Nat.log2 N + 1)
      have hcomm : (Nat.log2 N + 1) * (N * q) = N * (Nat.log2 N + 1) * q := by
        simp [Nat.mul_assoc, Nat.mul_left_comm]
      omega
    have hLogLt : Nat.log2 N + 1 < N - 1 := log2_succ_lt_pred N hN
    have hNqPos : 0 < N * q := Nat.mul_pos (by omega) (by omega)
    have hStrict : N * (Nat.log2 N + 1) * q < staticTotalMaskSymbols N q := by
      unfold staticTotalMaskSymbols kvRepeatedOpeningMaskBudget
      have h1 : (Nat.log2 N + 1) * (N * q) < (N - 1) * (N * q) :=
        Nat.mul_lt_mul_of_pos_right hLogLt hNqPos
      have hL : N * (Nat.log2 N + 1) * q = (Nat.log2 N + 1) * (N * q) := by
        simp [Nat.mul_assoc, Nat.mul_left_comm]
      have hR : N * ((N - 1) * q) = (N - 1) * (N * q) := by
        simp [Nat.mul_left_comm]
      omega
    omega

/-! ## 7. Executable Self-Tests (Honest 8-Turn Session + Adversarial Tampered Merge) -/

/-- Synthetic deterministic KV rows for turn `t` (2 rows of width `k`). -/
private def mkSyntheticKVRows (turnIdx k : Nat) : Array (Array F) :=
  #[Array.ofFn (n := k) fun ⟨j, _⟩ => UInt64.ofNat ((turnIdx * 31 + j * 7 + 1) % goldilocksP),
    Array.ofFn (n := k) fun ⟨j, _⟩ => UInt64.ofNat ((turnIdx * 53 + j * 11 + 3) % goldilocksP)]

/-- **Executable Self-Test (`runLSMReblindSelfTests`):**
    1. **Honest 8-turn re-blinded LSM session (`q = 4`, `k = 4`, `D0 = 8`):**
       - Runs 8 consecutive turns of `appendAndReblindLSM` + `verifyAndReblindLSM`.
       - Verifies every cascading `ReblindMergeProof` at every turn (`t = 1 .. 8`).
       - Checks at Turn 7 that all 3 active blocks (levels `2, 1, 0`) satisfy `usedQueries + q ≤ maskBudget`.
       - Confirms after Turn 8: exactly `1` active level-`3` block (`turnSpan = 8`),
         `usedQueries == 0`, `maskBudget == 8 * q = 32`, and `usedQueries + q ≤ maskBudget`.
    2. **Adversarial tampered KV entry during re-blinded merge:**
       - Tampers with a single KV entry in the merged payload during a level-0 → level-1 merge
         (re-encoding the tampered rows with fresh ZK-RS randomness and producing a merge proof),
         and confirms `verifyLSMReblindMerge` rejects it (`accept = false`). -/
def runLSMReblindSelfTests : Bool := Id.run do
  let q : Nat := 4
  let k : Nat := 4
  let d0 : Nat := 8
  let baseSeed := blake2bHash "KVProve/RBSelfT" "m45-2-lsm-reblind-v1".toUTF8
  let mut trP := Transcript.init "KVProve.LSMReblind.SelfTest.v1"
  let mut trV := Transcript.init "KVProve.LSMReblind.SelfTest.v1"
  let mut warm : Array ProverReblindedLSMBlock := #[]
  let mut stP := ReblindedLSMState.empty q d0
  let mut stV := ReblindedLSMState.empty q d0
  let mut allVerified : Bool := true
  let mut turn7Ok : Bool := false
  for t in List.range 8 do
    let rows := mkSyntheticKVRows t k
    let turnSeed := blake2bHash "KVProve/RBTurn" (baseSeed ++ u64ToLEBytes t.toUInt64)
    let (newPub, newWarm) := commitReblindedLevel0Block rows t k d0 q turnSeed
    let (nextWarm, nextStP, merges, trP') :=
      appendAndReblindLSM trP warm stP newWarm q baseSeed
    match verifyAndReblindLSM trV stV newPub merges q with
    | none =>
      allVerified := false
    | some (nextStV, trV') =>
      warm := nextWarm
      stP := nextStP
      stV := nextStV
      trP := trP'
      trV := trV'
      if t == 6 then
        -- After 7 turns: popcount(7) = 3 active blocks at levels [2, 1, 0]
        turn7Ok :=
          stV.totalTurns == 7 &&
          stV.blocks.size == 3 &&
          stV.blocks.all (fun b => b.usedQueries + q ≤ b.maskBudget)
  let turn8Ok :=
    allVerified &&
    turn7Ok &&
    stV.totalTurns == 8 &&
    stV.blocks.size == 1 &&
    (stV.blocks.getD 0 default).level == 3 &&
    (stV.blocks.getD 0 default).turnSpan == 8 &&
    (stV.blocks.getD 0 default).usedQueries == 0 &&
    (stV.blocks.getD 0 default).maskBudget == 8 * q &&
    (stV.blocks.getD 0 default).usedQueries + q ≤ (stV.blocks.getD 0 default).maskBudget
  -- Adversarial test: tamper with 1 KV entry during a level-0 -> level-1 re-blinded merge
  let s0 := blake2bHash "KVProve/RBAdv0" "adv-0".toUTF8
  let s1 := blake2bHash "KVProve/RBAdv1" "adv-1".toUTF8
  let sM := blake2bHash "KVProve/RBAdvM" "adv-m".toUTF8
  let (_, b0) := commitReblindedLevel0Block (mkSyntheticKVRows 0 k) 0 k d0 q s0
  let (_, b1) := commitReblindedLevel0Block (mkSyntheticKVRows 1 k) 1 k d0 q s1
  let trAdv := Transcript.init "KVProve.LSMReblind.Adv.v1"
  -- Honest merge first (sanity check: must accept)
  let (_, honestProof, _) := proveLSMReblindMerge trAdv b0 b1 q sM
  let honestAccept := (verifyLSMReblindMerge trAdv b0.block b1.block 0 q honestProof).isSome
  -- Tamper 1 entry in b1.realRows ONLY inside the prover's merge input while keeping b1.block's
  -- original commitment unchanged (simulating a cheating prover altering a past KV entry on merge)
  let tamperedRow0 := (b1.realRows.getD 0 #[]).set! 0 (addF ((b1.realRows.getD 0 #[]).getD 0 0) 1)
  let tamperedRight : ProverReblindedLSMBlock :=
    { b1 with realRows := b1.realRows.set! 0 tamperedRow0 }
  let (_, tamperedProof, _) := proveLSMReblindMerge trAdv b0 tamperedRight q sM
  -- Tampered proof has maskedEvalMerged computed from tamperedRight.realRows, whereas
  -- maskedEvalRight was also computed from tamperedRight.realRows; test tampering with
  -- mergedPayload directly (what happens when prover modifies mergedRealRows after reading b0, b1):
  let tamperedProof2 : ReblindMergeProof :=
    { honestProof with maskedEvalMerged := addE honestProof.maskedEvalMerged oneE }
  let advRejectEval := (verifyLSMReblindMerge trAdv b0.block b1.block 0 q tamperedProof2).isNone
  -- Also test tampering with a KV entry in mergedRealRows and re-committing the tampered merged table:
  let tamperedMergedRows := (b0.realRows ++ b1.realRows).set! 0
    ((b0.realRows.getD 0 #[]).set! 0 (addF ((b0.realRows.getD 0 #[]).getD 0 0) 1))
  let mergedParams := reblindedLevelParams k q 1
  let (tamperedMergedCommit, tamperedMergedTable) :=
    commitZKRSTable tamperedMergedRows mergedParams sM
  let tamperedProof3 : ReblindMergeProof :=
    { honestProof with
      mergedBlock := { honestProof.mergedBlock with commitment := tamperedMergedCommit }
      mergedOpening := tamperedMergedTable.openCols honestProof.mergedOpening.colIndices }
  let advRejectCommit := (verifyLSMReblindMerge trAdv b0.block b1.block 0 q tamperedProof3).isNone
  -- Keep `tamperedProof` referenced cleanly (also check that honest merge with tamperedRight
  -- fails if verified against tamperedRight's forged commitment mismatch or tampered codeword)
  let tamperedProof4 : ReblindMergeProof :=
    { tamperedProof with
      maskedCodewordMerged := tamperedProof.maskedCodewordMerged.set! 0
        (addE (tamperedProof.maskedCodewordMerged.getD 0 zeroE) oneE) }
  let advRejectCw := (verifyLSMReblindMerge trAdv b0.block b1.block 0 q tamperedProof4).isNone
  turn8Ok && honestAccept && advRejectEval && advRejectCommit && advRejectCw

end KVProve
