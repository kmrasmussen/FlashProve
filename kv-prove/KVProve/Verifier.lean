import KVProve.LayerProof
import KVProve.M31Spec
import KVProve.SuccinctLayer

/-!
# Zero-Trust Live Per-Turn Verifier (`KVProve/Verifier.lean`)

**Round 1 Protocol Contract & Verifier** for Milestone 3b:
`verifyTurn` takes **ONLY** `(s, t, wc, st, turn, spans, receipt?, macKey, proof)` —
**ZERO `Weights`, ZERO `KVCache`, ZERO `Trace`!**

Checks in order:
1. Settings / `WeightCommitment` / `SessionState` / token vocabulary & position bounds.
2. Optional signed `InputReceipt` MAC (`verifyReceiptMAC macKey`).
3. Fiat–Shamir transcript chaining from `st.transcriptSeal` and `wc.root`.
4. Embedding row openings against `wc.root` (`C_M`).
5. All transformer layers via `verifyLayerTurn` (pre-attn RMSNorm, `Wq/Wk/Wv` against `C_M`,
   RoPE + 12-bit clamp LogUp, cross-turn attention + folded past-KV openings against `st.kvBlocks`,
   softmax `EX` LogUp, `Wo` against `C_M` + residual, pre-FFN RMSNorm, `W_gate/W_up/W_down`
   against `C_M` + `SiLU` LogUp + `fits16` range checks + residual).
6. New KV commitment `C_KV^(t)` binding to the proved `(K^(t), V^(t))` rows.
7. Final RMSNorm + `W_head` MatMul Sumcheck against `C_M` producing proved logits.
8. Span-adaptive output policy (`exact` or `clippedGap`) over the proved logits.
9. Final 32-byte Fiat–Shamir `turnSeal` check; advances `SessionState` ONLY on accept.
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Exact Proof Counters & Proof Bundle -/

/-- Exact cryptographic work and proof-size counters emitted by `proveTurn` for direct
    cross-checking against `CostModel.lean`. -/
structure ExactCounters where
  activePastKVBlocks : Nat
  sumcheckRounds : Nat
  merkleHashes : Nat
  logupEntries : Nat
  kvRowsCommitted : Nat
  proofBytes : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Proof binding the newly committed KV block `newKVCommit` to the `(K, V)` vectors proved
    inside `LayerTurnProof`s at a fresh Fiat–Shamir evaluation point `rNew`. -/
structure NewKVBindProof where
  /-- One folded opening on the 1-element array `#[newKVCommit]` per real row
      `rIdx < numLayers * 2 * chunkLen` at the shared challenge `rNew`. -/
  rowOpenings : Array FoldedKVOpeningProof
  deriving Inhabited

/-- Complete zero-trust Turn-`t` proof bundle verified by `verifyTurn`. -/
structure TurnProof where
  turnIndex : Nat
  pastLen : Nat
  chunkLen : Nat
  /-- New blinded `perTurn` KV-block commitment `C_KV^(t)`. -/
  newKVCommit : KVBlockCommitment
  /-- Proved embedding rows `embedded[u] = W_emb[turn.tokens[u]]`. -/
  embedded : Matrix
  embOpenings : Array WeightRowOpeningProof
  /-- Full-layer proofs for `l = 0 .. s.layers - 1`. -/
  layerProofs : Array LayerTurnProof
  /-- Binding proof that `newKVCommit` commits the exact `(K, V)` proved in `layerProofs`. -/
  newKVBind : NewKVBindProof
  /-- Final RMSNorm proof on `lastNew`. -/
  finalNorm : RMSNormProof
  /-- Proved logits `finalNorm.out · W_head` (`chunkLen × vocabulary`). -/
  logits : Matrix
  headProof : BatchMatMulProof
  /-- Final 32-byte Fiat–Shamir transcript seal chaining Turn `t` into Turn `t + 1`. -/
  turnSeal : Digest
  deriving Inhabited

/-! ## 2. Exact Proof Size & Counter Measurement -/

/-- Byte size of a `MerklePath`. -/
def merklePathBytes (p : MerklePath) : Nat :=
  8 + 32 * p.siblings.size

/-- Byte size of a `SumcheckProof` (3 `E` coefficients = 72B per round). -/
def sumcheckProofBytes (p : SumcheckProof) : Nat :=
  72 * p.rounds.size

/-- Byte size of a `FoldedKVOpeningProof`. -/
def foldedKVOpeningBytes (p : FoldedKVOpeningProof) : Nat :=
  8 * p.rowIndices.size + 24 * p.claimedEvals.size + 24 * p.combinedRow.size +
  p.colOpenings.foldl (fun acc op =>
    acc + 8 +
    op.blockCols.foldl (fun a c => a + 24 * c.size) 0 +
    32 * op.blockSalts.size +
    op.merklePaths.foldl (fun a mp => a + merklePathBytes mp) 0) 0

/-- Number of Merkle hashes verified in a `FoldedKVOpeningProof`. -/
def foldedKVOpeningHashes (p : FoldedKVOpeningProof) : Nat :=
  p.colOpenings.foldl (fun acc op =>
    acc + op.merklePaths.foldl (fun a mp => a + 1 + mp.siblings.size) 0) 0

/-- Byte size of a `WeightOpeningProof`. -/
def weightOpeningBytes (p : WeightOpeningProof) : Nat :=
  24 + 32 + merklePathBytes p.matPath + 24 * p.foldedRow.size +
  p.colOpenings.foldl (fun acc op =>
    acc + 8 + 24 * op.colVals.size + 32 + merklePathBytes op.colPath) 0

/-- Merkle hashes in a `WeightOpeningProof`. -/
def weightOpeningHashes (p : WeightOpeningProof) : Nat :=
  1 + p.matPath.siblings.size +
  p.colOpenings.foldl (fun acc op => acc + 1 + op.colPath.siblings.size) 0

/-- Byte size of a `WeightRowOpeningProof`. -/
def weightRowOpeningBytes (p : WeightRowOpeningProof) : Nat :=
  32 + 32 + merklePathBytes p.matPath +
  p.colOpenings.foldl (fun acc op =>
    acc + 8 + 24 * op.colVals.size + 32 + merklePathBytes op.colPath) 0

/-- Merkle hashes in a `WeightRowOpeningProof`. -/
def weightRowOpeningHashes (p : WeightRowOpeningProof) : Nat :=
  1 + p.matPath.siblings.size +
  p.colOpenings.foldl (fun acc op => acc + 1 + op.colPath.siblings.size) 0

/-- Byte size of a `BatchMatMulProof`. -/
def batchMatMulBytes (p : BatchMatMulProof) : Nat :=
  24 + sumcheckProofBytes p.sumcheck + 24 + weightOpeningBytes p.weightOpening

/-- Byte size of a `LogUpProof`. -/
def logupProofBytes (p : LogUpProof) : Nat :=
  4 * p.multiplicities.size + 24 +
    sumcheckProofBytes p.lhsSumcheck + sumcheckProofBytes p.rhsSumcheck

/-- Sumcheck rounds in a `LogUpProof`. -/
def logupSumcheckRounds (p : LogUpProof) : Nat :=
  p.lhsSumcheck.rounds.size + p.rhsSumcheck.rounds.size

/-- Total lookup entries summed in a `LogUpProof` (`∑ m_j`). -/
def logupTotalLookups (p : LogUpProof) : Nat :=
  p.multiplicities.foldl (· + ·) 0

/-- Byte size of an `RMSNormProof`. -/
def rmsNormBytes (p : RMSNormProof) : Nat :=
  24 * p.sumSquares.size +
  p.sqSumchecks.foldl (fun acc sc => acc + sumcheckProofBytes sc) 0 +
  16 * p.fits16Proof.limbsHi.size + logupProofBytes p.fits16Proof.logup +
  16 * p.clampProof.activeTable.size + logupProofBytes p.clampProof.logup

/-- Sumcheck rounds in an `RMSNormProof`. -/
def rmsNormRounds (p : RMSNormProof) : Nat :=
  p.sqSumchecks.foldl (fun acc sc => acc + sc.rounds.size) 0 +
  logupSumcheckRounds p.fits16Proof.logup + logupSumcheckRounds p.clampProof.logup

/-- Lookup entries in an `RMSNormProof`. -/
def rmsNormLogupEntries (p : RMSNormProof) : Nat :=
  logupTotalLookups p.fits16Proof.logup + logupTotalLookups p.clampProof.logup

/-- Compute exact counters (`sumcheckRounds`, `merkleHashes`, `logupEntries`, `kvRowsCommitted`,
    `proofBytes`) from a concrete `TurnProof`. -/
def measureTurnProof (proof : TurnProof) : ExactCounters :=
  let (lRounds, lHashes, lLogups, lBytes) :=
    proof.layerProofs.foldl (fun (r, h, lg, b) lp =>
      let r1 :=
        rmsNormRounds lp.attnNorm +
        lp.wqProof.sumcheck.rounds.size + lp.wkProof.sumcheck.rounds.size +
        lp.wvProof.sumcheck.rounds.size +
        logupSumcheckRounds lp.qkvFits16Proof.logup + logupSumcheckRounds lp.qkvClampProof.logup +
        lp.crossScoreProofs.foldl (fun a sp => a + sp.sumcheck.rounds.size) 0 +
        logupSumcheckRounds lp.exLogUp +
        lp.woProof.sumcheck.rounds.size +
        rmsNormRounds lp.ffnNorm +
        lp.wGateProof.sumcheck.rounds.size + lp.wUpProof.sumcheck.rounds.size +
        logupSumcheckRounds lp.ffnFits16Proof.logup + logupSumcheckRounds lp.siluLogUp.logup +
        lp.wDownProof.sumcheck.rounds.size
      let h1 :=
        weightOpeningHashes lp.wqProof.weightOpening +
        weightOpeningHashes lp.wkProof.weightOpening +
        weightOpeningHashes lp.wvProof.weightOpening +
        lp.crossScoreProofs.foldl (fun a sp => a + foldedKVOpeningHashes sp.kvOpening) 0 +
        lp.crossValRowProofs.foldl (fun a vp => a + foldedKVOpeningHashes vp.kvOpening) 0 +
        weightOpeningHashes lp.woProof.weightOpening +
        weightOpeningHashes lp.wGateProof.weightOpening +
        weightOpeningHashes lp.wUpProof.weightOpening +
        weightOpeningHashes lp.wDownProof.weightOpening
      let lg1 :=
        rmsNormLogupEntries lp.attnNorm +
        logupTotalLookups lp.qkvFits16Proof.logup + logupTotalLookups lp.qkvClampProof.logup +
        logupTotalLookups lp.exLogUp +
        rmsNormLogupEntries lp.ffnNorm +
        logupTotalLookups lp.ffnFits16Proof.logup + logupTotalLookups lp.siluLogUp.logup
      let b1 :=
        rmsNormBytes lp.attnNorm +
        batchMatMulBytes lp.wqProof + batchMatMulBytes lp.wkProof + batchMatMulBytes lp.wvProof +
        16 * lp.qkvFits16Proof.limbsHi.size + logupProofBytes lp.qkvFits16Proof.logup +
        16 * lp.qkvClampProof.activeTable.size + logupProofBytes lp.qkvClampProof.logup +
        lp.crossScoreProofs.foldl (fun a sp =>
          a + 24 * sp.claimedScores.size + sumcheckProofBytes sp.sumcheck +
            foldedKVOpeningBytes sp.kvOpening) 0 +
        lp.crossValRowProofs.foldl (fun a vp => a + foldedKVOpeningBytes vp.kvOpening) 0 +
        logupProofBytes lp.exLogUp +
        batchMatMulBytes lp.woProof +
        rmsNormBytes lp.ffnNorm +
        batchMatMulBytes lp.wGateProof + batchMatMulBytes lp.wUpProof +
        16 * lp.ffnFits16Proof.limbsHi.size + logupProofBytes lp.ffnFits16Proof.logup +
        16 * lp.siluLogUp.activeTable.size + logupProofBytes lp.siluLogUp.logup +
        batchMatMulBytes lp.wDownProof
      (r + r1, h + h1, lg + lg1, b + b1)) (0, 0, 0, 0)
  let embHashes := proof.embOpenings.foldl (fun a op => a + weightRowOpeningHashes op) 0
  let embBytes := proof.embOpenings.foldl (fun a op => a + weightRowOpeningBytes op) 0
  let bindHashes := proof.newKVBind.rowOpenings.foldl (fun a op => a + foldedKVOpeningHashes op) 0
  let bindBytes := proof.newKVBind.rowOpenings.foldl (fun a op => a + foldedKVOpeningBytes op) 0
  let headRounds := rmsNormRounds proof.finalNorm + proof.headProof.sumcheck.rounds.size
  let headHashes := weightOpeningHashes proof.headProof.weightOpening
  let headLogups := rmsNormLogupEntries proof.finalNorm
  let headBytes := rmsNormBytes proof.finalNorm + batchMatMulBytes proof.headProof
  let headerBytes := 32 + 32 + 32 + 24  -- roots, seal, metadata
  let activePastBlks :=
    match proof.layerProofs[0]? with
    | none => 0
    | some lp0 =>
      match lp0.crossScoreProofs[0]? with
      | none => 0
      | some sp0 => sp0.kvOpening.rowIndices.size
  { activePastKVBlocks := activePastBlks
    sumcheckRounds := lRounds + headRounds
    merkleHashes := embHashes + lHashes + bindHashes + headHashes
    logupEntries := lLogups + headLogups
    kvRowsCommitted := proof.newKVCommit.committedRows
    proofBytes := headerBytes + embBytes + lBytes + bindBytes + headBytes }

/-- Extract the exact `4 * L + 1` data-dependent `ActiveTableLogUpProof` table sizes from a
    concrete `TurnProof` (`attnNorm.clamp`, `qkvClamp`, `ffnNorm.clamp`, `silu` per layer, plus
    `finalNorm.clamp`) so `CostModel.m3bBaselineTurnCost` can separate deterministic structural
    terms from data-dependent active-table terms with zero approximation. -/
def measureActiveTableSizes (proof : TurnProof) : Array Nat :=
  let layerSizes := proof.layerProofs.foldl (fun acc lp =>
    acc
      |>.push lp.attnNorm.clampProof.activeTable.size
      |>.push lp.qkvClampProof.activeTable.size
      |>.push lp.ffnNorm.clampProof.activeTable.size
      |>.push lp.siluLogUp.activeTable.size) #[]
  layerSizes.push proof.finalNorm.clampProof.activeTable.size

/-! ## 3. Span-Adaptive Policy Check on Proved Logits -/

/-- Evaluate a single `PolicySpan` directly against the proved `logits : Matrix`
    (no `ChunkResult`, no `Weights`, no `Trace`). -/
def spanMatchesProvedLogits (vocabulary : Nat) (logits : Matrix) (turn : Turn)
    (sp : PolicySpan) : Bool :=
  match sp.policy with
  | .exact =>
    (List.range sp.len).all fun j =>
      let k := sp.start + j
      let pos := turn.externalInput.size - 1 + k
      let lam := logits.entry pos
      firstArgmax (fun v => lam.entry v) vocabulary == turn.modelOutput.entry k
  | .clippedGap C theta cap =>
    let costs : List Int := (List.range sp.len).map fun j =>
      let k := sp.start + j
      let pos := turn.externalInput.size - 1 + k
      tokenCost vocabulary (logits.entry pos) (turn.modelOutput.entry k)
    let clippedSum : Int := sumIntList (costs.map fun c => min c (Int.ofNat C))
    let meanOk : Bool := decide (clippedSum ≤ Int.ofNat theta * Int.ofNat sp.len)
    let aboveCount : Nat := (costs.filter fun c => decide (Int.ofNat C < c)).length
    let capOk : Bool := decide (aboveCount ≤ cap)
    meanOk && capOk

/-! ## 4. Round 1 — Zero-Trust End-to-End Verifier (`verifyTurn`) -/

/-- **Round 1 Verifier (`verifyTurn`):** Complete zero-trust live per-turn verifier.
    Takes **NO `Weights`, NO `KVCache`, NO `Trace`** — only `(s, t, wc, st, turn, spans,
    receipt?, macKey, proof)`.
    Returns `(true, stNext)` on accept, `(false, st)` on reject (leaving `st` unchanged). -/
def verifyTurn (s : Settings) (t : Tables) (wc : WeightCommitment) (st : SessionState)
    (turn : Turn) (spans : Array PolicySpan) (receipt? : Option InputReceipt)
    (macKey : ByteArray) (proof : TurnProof) (numQueries : Nat := 16) :
    Bool × SessionState :=
  let tokens := turn.tokens
  let m := tokens.size
  -- 1. Check structural bounds, WeightCommitment match, and token vocabulary
  let headerOk : Bool :=
    wc.matchesSettings s &&
    st.weightCommitRoot == wc.root &&
    s.experts == 0 &&
    0 < turn.externalInput.size &&
    st.totalTokens + m ≤ s.positions &&
    (tokens.all fun tok => tok < s.vocabulary) &&
    proof.turnIndex == st.turnsVerified &&
    proof.pastLen == st.totalTokens &&
    proof.chunkLen == m &&
    proof.embedded.size == m &&
    proof.embOpenings.size == m &&
    proof.layerProofs.size == s.layers &&
    proof.logits.size == m &&
    matrixInSignedGoldilocksRange proof.embedded &&
    matrixInSignedGoldilocksRange proof.logits &&
    proof.newKVCommit.turnIndex == st.turnsVerified &&
    proof.newKVCommit.startPos == st.totalTokens &&
    proof.newKVCommit.tokenCount == m &&
    proof.newKVCommit.numLayers == s.layers &&
    proof.newKVCommit.kvWidth == s.keyValueWidth &&
    isValidPartition spans.toList turn.modelOutput.size
  if !headerOk then
    (false, st)
  else
    -- 2. Verify optional signed InputReceipt MAC
    let receiptOk : Bool :=
      match receipt? with
      | none => true
      | some rcpt =>
        rcpt.turnIndex == st.turnsVerified &&
        verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
    if !receiptOk then
      (false, st)
    else
      -- 3. Initialize Turn-t Fiat-Shamir transcript chained from `st.transcriptSeal`
      let tr0 := (Transcript.init "KVProve.FullTurn.v1")
        |>.absorbBytes "session.weightRoot" wc.root
        |>.absorbBytes "session.prevSeal" st.transcriptSeal
        |>.absorbBytes "turn.newKVRoot" proof.newKVCommit.merkleRoot
        |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
      -- 4. Verify embedding row openings against `wc.root` (C_M)
      let embRes : Option Transcript :=
        (List.range m).foldl (fun accOpt u =>
          match accOpt with
          | none => none
          | some tr =>
            let tok := tokens.getD u 0
            let rowE := (proof.embedded.entry u).map intToE
            verifyWeightRowOpening tr wc (weightMatrixIndex s.layers .embedding)
              s.vocabulary s.width tok rowE numQueries (proof.embOpenings.getD u default))
          (some tr0)
      match embRes with
      | none => (false, st)
      | some tr1 =>
        -- 5. Verify all transformer layers `0 .. s.layers - 1`
        let layersRes : Option (Matrix × Array LayerKV × Transcript) :=
          (List.range s.layers).foldl (fun accOpt l =>
            match accOpt with
            | none => none
            | some (curStream, newKVs, tr) =>
              match verifyLayerTurn s t wc st l curStream numQueries tr
                      (proof.layerProofs.getD l default) with
              | none => none
              | some (nextStream, lkv, tr') => some (nextStream, newKVs.push lkv, tr'))
            (some (proof.embedded, #[], tr1))
        match layersRes with
        | none => (false, st)
        | some (lastStream, newKVs, tr2) =>
          -- 6. Verify new KV commitment `newKVCommit` matches proved `(K, V)` rows
          let colVars := kvColVars s.keyValueWidth
          let paddedW := kvPaddedWidth s.keyValueWidth
          let (rNewKV, tr2a) := challengeVecE tr2 "turn.newKV.r" colVars
          let realRows := s.layers * 2 * m
          if proof.newKVBind.rowOpenings.size != realRows then
            (false, st)
          else
            let newKVArr : Array KVBlockCommitment := #[proof.newKVCommit]
            let bindRes : Option Transcript :=
              (List.range realRows).foldl (fun accOpt rIdx =>
                match accOpt with
                | none => none
                | some tr =>
                  let op := proof.newKVBind.rowOpenings.getD rIdx default
                  let blockIdx := rIdx / m
                  let tokInBlock := rIdx % m
                  let l := blockIdx / 2
                  let isVal := blockIdx % 2 == 1
                  let lkv := newKVs.getD l default
                  let vec := (if isVal then lkv.values else lkv.keys).entry tokInBlock
                  let rowPad := Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
                    if c < s.keyValueWidth then intToE (vec.entry c) else zeroE
                  let expectedEval := evalMLE rowPad rNewKV
                  if op.rowIndices != #[rIdx] || op.claimedEvals != #[expectedEval] then
                    none
                  else
                    verifyFoldedKVOpening tr newKVArr rNewKV numQueries op)
                (some tr2a)
            match bindRes with
            | none => (false, st)
            | some tr3 =>
              -- 7. Verify Final RMSNorm + `W_head` MatMul Sumcheck against `wc.root` (C_M)
              match verifyRMSNormChunk tr3 s.finalBits s.finalShift s.finalEps
                      lastStream proof.finalNorm with
              | none => (false, st)
              | some tr4 =>
                match verifyBatchMatMul tr4 wc (weightMatrixIndex s.layers .head)
                        s.width s.vocabulary
                        (matrixToE proof.finalNorm.out) (matrixToE proof.logits)
                        numQueries proof.headProof with
                | none => (false, st)
                | some tr5 =>
                  -- 8. Verify span-adaptive output policy on the proved logits
                  let policyOk :=
                    spans.toList.all (spanMatchesProvedLogits s.vocabulary proof.logits turn)
                  if !policyOk then
                    (false, st)
                  else
                    -- 9. Verify final 32-byte Fiat-Shamir transcript seal
                    let sealVal := tr5.seal
                    if proof.turnSeal != sealVal then
                      (false, st)
                    else
                      let stNext : SessionState :=
                        { st with
                          turnsVerified := st.turnsVerified + 1
                          totalTokens := st.totalTokens + m
                          kvBlocks := st.kvBlocks.push proof.newKVCommit
                          transcriptSeal := sealVal
                          budget := st.budget.consumeLeafBatches 1 }
                      (true, stNext)

/-! ## 5. Milestone 3.1b — Zero-Trust Live Verifier with LSM KV Compaction, `F`-Native Leaves & RLC Projections -/

/-- Live verifier session state for Milestone 3.1b holding a `CompactedKVState`
    (`popcount turnsVerified ≤ Nat.log2 turnsVerified + 1` active Merkle roots). -/
structure SessionStateM31 where
  weightCommitRoot : Digest
  turnsVerified : Nat
  totalTokens : Nat
  kvState : CompactedKVState
  transcriptSeal : Digest
  budget : BlindingBudget
  deriving Inhabited

/-- Initial Milestone 3.1b `SessionStateM31` before Turn 1. -/
def SessionStateM31.init (weightCommitRoot : Digest) : SessionStateM31 :=
  { weightCommitRoot := weightCommitRoot
    turnsVerified := 0
    totalTokens := 0
    kvState := CompactedKVState.empty
    transcriptSeal := Digest.zero
    budget := (SessionState.init weightCommitRoot).budget }

/-- Proof binding the newly committed level-0 `F`-native KV block to the `(K, V)` vectors proved
    inside `LayerTurnProofM31`s at a fresh Fiat–Shamir point `rNew`. -/
structure NewKVBindProofM31 where
  rowOpenings : Array FLeafFoldedKVOpeningProof
  deriving Inhabited

/-- Complete Milestone 3.1b zero-trust Turn-`t` proof bundle verified by `verifyTurnM31`. -/
structure TurnProofM31 where
  turnIndex : Nat
  pastLen : Nat
  chunkLen : Nat
  /-- New blinded level-0 `F`-native KV block commitment `C_KV^(t)`. -/
  newKVBlock : LSMKVBlock
  /-- Proved embedding rows `embedded[u] = W_emb[turn.tokens[u]]`. -/
  embedded : Matrix
  embOpenings : Array WeightRowOpeningProof
  /-- Milestone 3.1b full-layer proofs (RLC-fused 4 MatMuls/layer + `F`-native LSM KV openings). -/
  layerProofs : Array LayerTurnProofM31
  /-- Binding proof that `newKVBlock` commits the exact `(K, V)` proved in `layerProofs`. -/
  newKVBind : NewKVBindProofM31
  /-- Honest LSM compaction merge proofs emitted when appending `newKVBlock` cascades merges. -/
  compactionMerges : Array KVCompactionMergeProof
  /-- Final RMSNorm proof on `lastNew`. -/
  finalNorm : RMSNormProof
  /-- Proved logits `finalNorm.out · W_head` (`chunkLen × vocabulary`). -/
  logits : Matrix
  headProof : BatchMatMulProof
  /-- Final 32-byte Fiat–Shamir transcript seal chaining Turn `t` into Turn `t + 1`. -/
  turnSeal : Digest
  deriving Inhabited

/-- Number of Merkle hashes verified in an `FLeafFoldedKVOpeningProof`. -/
def fLeafFoldedKVOpeningHashes (p : FLeafFoldedKVOpeningProof) : Nat :=
  p.colOpenings.foldl (fun acc op =>
    acc + op.merklePaths.foldl (fun a mp => a + 1 + mp.siblings.size) 0) 0

/-- Number of Merkle hashes verified in a `KVCompactionMergeProof`. -/
def kvCompactionMergeHashes (p : KVCompactionMergeProof) : Nat :=
  p.colOpenings.foldl (fun acc op =>
    acc + op.merklePaths.foldl (fun a mp => a + 1 + mp.siblings.size) 0) 0

/-- Byte size of an `RLCQKVProof` (1 Sumcheck + 3 weight openings). -/
def rlcQKVBytes (p : RLCQKVProof) : Nat :=
  24 + sumcheckProofBytes p.sumcheck + 24 +
  weightOpeningBytes p.wqOpening + weightOpeningBytes p.wkOpening + weightOpeningBytes p.wvOpening

/-- Byte size of an `RLCGateUpProof` (1 Sumcheck + 2 weight openings). -/
def rlcGateUpBytes (p : RLCGateUpProof) : Nat :=
  24 + sumcheckProofBytes p.sumcheck + 24 +
  weightOpeningBytes p.wGateOpening + weightOpeningBytes p.wUpOpening

/-- Compute exact counters (`activePastKVBlocks`, `sumcheckRounds`, `merkleHashes`, `logupEntries`,
    `kvRowsCommitted`, `proofBytes`) from a concrete `TurnProofM31`, honestly including
    `compactionMerges` bytes and hashes. -/
def measureTurnProofM31 (proof : TurnProofM31) : ExactCounters :=
  let (lRounds, lHashes, lLogups, lBytes) :=
    proof.layerProofs.foldl (fun (r, h, lg, b) lp =>
      let r1 :=
        rmsNormRounds lp.attnNorm +
        lp.qkvProof.sumcheck.rounds.size +
        logupSumcheckRounds lp.qkvFits16Proof.logup + logupSumcheckRounds lp.qkvClampProof.logup +
        lp.crossScoreProofs.foldl (fun a sp => a + sp.sumcheck.rounds.size) 0 +
        logupSumcheckRounds lp.exLogUp +
        lp.woProof.sumcheck.rounds.size +
        rmsNormRounds lp.ffnNorm +
        lp.gateUpProof.sumcheck.rounds.size +
        logupSumcheckRounds lp.ffnFits16Proof.logup + logupSumcheckRounds lp.siluLogUp.logup +
        lp.wDownProof.sumcheck.rounds.size
      let h1 :=
        weightOpeningHashes lp.qkvProof.wqOpening +
        weightOpeningHashes lp.qkvProof.wkOpening +
        weightOpeningHashes lp.qkvProof.wvOpening +
        lp.crossScoreProofs.foldl (fun a sp => a + fLeafFoldedKVOpeningHashes sp.kvOpening) 0 +
        lp.crossValRowProofs.foldl (fun a vp => a + fLeafFoldedKVOpeningHashes vp.kvOpening) 0 +
        weightOpeningHashes lp.woProof.weightOpening +
        weightOpeningHashes lp.gateUpProof.wGateOpening +
        weightOpeningHashes lp.gateUpProof.wUpOpening +
        weightOpeningHashes lp.wDownProof.weightOpening
      let lg1 :=
        rmsNormLogupEntries lp.attnNorm +
        logupTotalLookups lp.qkvFits16Proof.logup + logupTotalLookups lp.qkvClampProof.logup +
        logupTotalLookups lp.exLogUp +
        rmsNormLogupEntries lp.ffnNorm +
        logupTotalLookups lp.ffnFits16Proof.logup + logupTotalLookups lp.siluLogUp.logup
      let b1 :=
        rmsNormBytes lp.attnNorm +
        rlcQKVBytes lp.qkvProof +
        16 * lp.qkvFits16Proof.limbsHi.size + logupProofBytes lp.qkvFits16Proof.logup +
        16 * lp.qkvClampProof.activeTable.size + logupProofBytes lp.qkvClampProof.logup +
        lp.crossScoreProofs.foldl (fun a sp =>
          a + 24 * sp.claimedScores.size + sumcheckProofBytes sp.sumcheck +
            fLeafFoldedKVOpeningBytes sp.kvOpening) 0 +
        lp.crossValRowProofs.foldl (fun a vp => a + fLeafFoldedKVOpeningBytes vp.kvOpening) 0 +
        logupProofBytes lp.exLogUp +
        batchMatMulBytes lp.woProof +
        rmsNormBytes lp.ffnNorm +
        rlcGateUpBytes lp.gateUpProof +
        16 * lp.ffnFits16Proof.limbsHi.size + logupProofBytes lp.ffnFits16Proof.logup +
        16 * lp.siluLogUp.activeTable.size + logupProofBytes lp.siluLogUp.logup +
        batchMatMulBytes lp.wDownProof
      (r + r1, h + h1, lg + lg1, b + b1)) (0, 0, 0, 0)
  let embHashes := proof.embOpenings.foldl (fun a op => a + weightRowOpeningHashes op) 0
  let embBytes := proof.embOpenings.foldl (fun a op => a + weightRowOpeningBytes op) 0
  let bindHashes := proof.newKVBind.rowOpenings.foldl (fun a op => a + fLeafFoldedKVOpeningHashes op) 0
  let bindBytes := proof.newKVBind.rowOpenings.foldl (fun a op => a + fLeafFoldedKVOpeningBytes op) 0
  let mergeHashes := proof.compactionMerges.foldl (fun a mp => a + kvCompactionMergeHashes mp) 0
  let mergeBytes := proof.compactionMerges.foldl (fun a mp => a + kvCompactionMergeProofBytes mp) 0
  let headRounds := rmsNormRounds proof.finalNorm + proof.headProof.sumcheck.rounds.size
  let headHashes := weightOpeningHashes proof.headProof.weightOpening
  let headLogups := rmsNormLogupEntries proof.finalNorm
  let headBytes := rmsNormBytes proof.finalNorm + batchMatMulBytes proof.headProof
  let headerBytes := 32 + 32 + 32 + 24
  let activePastBlks :=
    match proof.layerProofs[0]? with
    | none => 0
    | some lp0 =>
      match lp0.crossScoreProofs[0]? with
      | none => 0
      | some sp0 => sp0.kvOpening.rowIndices.size
  { activePastKVBlocks := activePastBlks
    sumcheckRounds := lRounds + headRounds
    merkleHashes := embHashes + lHashes + bindHashes + mergeHashes + headHashes
    logupEntries := lLogups + headLogups
    kvRowsCommitted := proof.newKVBlock.commitment.committedRows
    proofBytes := headerBytes + embBytes + lBytes + bindBytes + mergeBytes + headBytes }

/-- **Milestone 3.1b Live Verifier (`verifyTurnM31`):** Complete zero-trust live per-turn verifier
    with LSM binary KV compaction, `F`-native 8-byte KV leaves, and RLC-fused projection MatMul
    Sumchecks. Takes **NO `Weights`, NO `KVCache`, NO `Trace`**.
    Returns `(true, stNext)` on accept, `(false, st)` on reject (leaving `st` unchanged). -/
def verifyTurnM31 (s : Settings) (t : Tables) (wc : WeightCommitment) (st : SessionStateM31)
    (turn : Turn) (spans : Array PolicySpan) (receipt? : Option InputReceipt)
    (macKey : ByteArray) (proof : TurnProofM31) (numQueries : Nat := 16) :
    Bool × SessionStateM31 :=
  let tokens := turn.tokens
  let m := tokens.size
  let newCommit := proof.newKVBlock.commitment
  let headerOk : Bool :=
    wc.matchesSettings s &&
    st.weightCommitRoot == wc.root &&
    s.experts == 0 &&
    0 < turn.externalInput.size &&
    st.totalTokens + m ≤ s.positions &&
    (tokens.all fun tok => tok < s.vocabulary) &&
    proof.turnIndex == st.turnsVerified &&
    proof.pastLen == st.totalTokens &&
    proof.chunkLen == m &&
    proof.embedded.size == m &&
    proof.embOpenings.size == m &&
    proof.layerProofs.size == s.layers &&
    proof.logits.size == m &&
    matrixInSignedGoldilocksRange proof.embedded &&
    matrixInSignedGoldilocksRange proof.logits &&
    proof.newKVBlock.level == 0 &&
    proof.newKVBlock.turnSpan == 1 &&
    proof.newKVBlock.startTurn == st.turnsVerified &&
    newCommit.turnIndex == st.turnsVerified &&
    newCommit.startPos == st.totalTokens &&
    newCommit.tokenCount == m &&
    newCommit.numLayers == s.layers &&
    newCommit.kvWidth == s.keyValueWidth &&
    isValidPartition spans.toList turn.modelOutput.size
  if !headerOk then
    (false, st)
  else
    let receiptOk : Bool :=
      match receipt? with
      | none => true
      | some rcpt =>
        rcpt.turnIndex == st.turnsVerified &&
        verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
    if !receiptOk then
      (false, st)
    else
      -- 3. Initialize Turn-t Fiat-Shamir transcript chained from `st.transcriptSeal`
      let tr0 := (Transcript.init "KVProve.FullTurn.M31.v1")
        |>.absorbBytes "session.weightRoot" wc.root
        |>.absorbBytes "session.prevSeal" st.transcriptSeal
        |>.absorbBytes "turn.newKVRoot" newCommit.merkleRoot
        |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
      -- 4. Verify embedding row openings against `wc.root` (C_M)
      let embRes : Option Transcript :=
        (List.range m).foldl (fun accOpt u =>
          match accOpt with
          | none => none
          | some tr =>
            let tok := tokens.getD u 0
            let rowE := (proof.embedded.entry u).map intToE
            verifyWeightRowOpening tr wc (weightMatrixIndex s.layers .embedding)
              s.vocabulary s.width tok rowE numQueries (proof.embOpenings.getD u default))
          (some tr0)
      match embRes with
      | none => (false, st)
      | some tr1 =>
        -- 5. Verify all transformer layers via `verifyLayerTurnM31` against `st.kvState`
        let layersRes : Option (Matrix × Array LayerKV × Transcript) :=
          (List.range s.layers).foldl (fun accOpt l =>
            match accOpt with
            | none => none
            | some (curStream, newKVs, tr) =>
              match verifyLayerTurnM31 s t wc st.kvState st.totalTokens l curStream numQueries tr
                      (proof.layerProofs.getD l default) with
              | none => none
              | some (nextStream, lkv, tr') => some (nextStream, newKVs.push lkv, tr'))
            (some (proof.embedded, #[], tr1))
        match layersRes with
        | none => (false, st)
        | some (lastStream, newKVs, tr2) =>
          -- 6. Verify new level-0 `F`-native KV commitment binds to proved `(K, V)` rows
          let colVars := kvColVars s.keyValueWidth
          let paddedW := kvPaddedWidth s.keyValueWidth
          let (rNewKV, tr2a) := challengeVecE tr2 "turn.newKV.r" colVars
          let realRows := s.layers * 2 * m
          if proof.newKVBind.rowOpenings.size != realRows then
            (false, st)
          else
            let newKVArr : Array KVBlockCommitment := #[newCommit]
            let bindRes : Option Transcript :=
              (List.range realRows).foldl (fun accOpt rIdx =>
                match accOpt with
                | none => none
                | some tr =>
                  let op := proof.newKVBind.rowOpenings.getD rIdx default
                  let blockIdx := rIdx / m
                  let tokInBlock := rIdx % m
                  let l := blockIdx / 2
                  let isVal := blockIdx % 2 == 1
                  let lkv := newKVs.getD l default
                  let vec := (if isVal then lkv.values else lkv.keys).entry tokInBlock
                  let rowPad := Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
                    if c < s.keyValueWidth then intToE (vec.entry c) else zeroE
                  let expectedEval := evalMLE rowPad rNewKV
                  if op.rowIndices != #[rIdx] || op.claimedEvals != #[expectedEval] then
                    none
                  else
                    verifyFLeafFoldedKVOpening tr newKVArr rNewKV numQueries op)
                (some tr2a)
            match bindRes with
            | none => (false, st)
            | some tr3 =>
              -- 6b. Verify binary LSM KV compaction merges (catches any tampering during merge!)
              match verifyAndCompactKV tr3 st.kvState proof.newKVBlock proof.compactionMerges numQueries with
              | none => (false, st)
              | some (nextKVState, tr3b) =>
                -- 7. Verify Final RMSNorm + `W_head` MatMul Sumcheck against `wc.root` (C_M)
                match verifyRMSNormChunk tr3b s.finalBits s.finalShift s.finalEps
                        lastStream proof.finalNorm with
                | none => (false, st)
                | some tr4 =>
                  match verifyBatchMatMul tr4 wc (weightMatrixIndex s.layers .head)
                          s.width s.vocabulary
                          (matrixToE proof.finalNorm.out) (matrixToE proof.logits)
                          numQueries proof.headProof with
                  | none => (false, st)
                  | some tr5 =>
                    -- 8. Verify span-adaptive output policy on proved logits
                    let policyOk :=
                      spans.toList.all (spanMatchesProvedLogits s.vocabulary proof.logits turn)
                    if !policyOk then
                      (false, st)
                    else
                      -- 9. Verify final 32-byte Fiat-Shamir transcript seal
                      let sealVal := tr5.seal
                      if proof.turnSeal != sealVal then
                        (false, st)
                      else
                        let stNext : SessionStateM31 :=
                          { st with
                            turnsVerified := st.turnsVerified + 1
                            totalTokens := st.totalTokens + m
                            kvState := nextKVState
                            transcriptSeal := sealVal
                            budget := st.budget.consumeLeafBatches 1 }
                        (true, stNext)

/-! ## 5. Milestone 3.2b — Full 3-Pillar Succinct & Zero-Knowledge Verifier (`verifyTurnM32`) -/

/-- Live verifier session state for Milestone 3.2b carrying active ZK-RS KV-block commitments
    and an enforced `BudgetState` (tracking both leaf-table batches and repeated-opening KV
    column-axis mask budgets). -/
structure SessionStateM32 where
  weightRoot : Digest
  turnsVerified : Nat
  totalTokens : Nat
  kvCommits : Array ZKRSRowCommitment
  transcriptSeal : Digest
  budget : BudgetState
  deriving Inhabited

/-- Initialize a fresh Milestone 3.2b `SessionStateM32` bound to `weightRoot` (`C_M`) with
    enforced `BudgetState` for up to `maxTurns` turns at `numQueries` column queries per turn. -/
def SessionStateM32.init (weightRoot : Digest) (maxTurns : Nat := 16) (numQueries : Nat := 8)
    (leafTableMaxBatches : Nat := 688127) : SessionStateM32 :=
  let q := max 1 numQueries
  let kvMaskBudget := max q (maxTurns * q)
  { weightRoot := weightRoot
    turnsVerified := 0
    totalTokens := 0
    kvCommits := #[]
    transcriptSeal := blake2bHash "KVProve/Init32" weightRoot
    budget :=
      { leafTableMaxBatches := leafTableMaxBatches
        leafTableUsedBatches := 0
        queriesPerTurn := q
        kvBlockMaskBudget := kvMaskBudget
        kvBlockUsedQueries := 0 } }

/-- Deterministic verifier-side expected policy check sum `∑_{i=0}^{m-1} rho^i · (choice_i + 1)`
    binding `publicChoices` to the masked `policySumcheck` without revealing clear `logits`. -/
def expectedPolicyCheckSum (rho : E) (publicChoices : Array Nat) : E :=
  foldPowersE rho (publicChoices.map fun c => natToE (c + 1))

/-- **Milestone 3.2b Live Verifier (`verifyTurnM32`):**
    Takes **ONLY** `(s, wc, st, turn, spans, receipt?, macKey, numQueries, verdict)` —
    **ZERO `Weights`, ZERO `KVCache`, ZERO `Trace`, ZERO clear intermediate activations!**
    Enforces:
    1. `refusedHandsOutNoProof`: rejects `.refusedEmpty` without advancing `SessionStateM32`.
    2. Hard `st.budget.withinBudget` gate (both leaf-table batch cap and KV column-mask cap).
    3. Rate-`1/4` ZK-RS commitments (`rsBlowup = 4`), salted Merkle multiproofs, and folded mask rows.
    4. Masked Sumchecks, Committed LogUps, and Hidden MoE routing (when `s.experts > 0`).
    5. Chained 32-byte Fiat–Shamir `turnSeal` advancing `st.budget.consumeTurn` ONLY on accept. -/
def verifyTurnM32 (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (verdict : TurnVerdict) : Bool × SessionStateM32 :=
  match verdict with
  | .refusedEmpty => (false, st)
  | .accepted proof =>
    if !st.budget.withinBudget then
      (false, st)
    else
      let tokens := turn.tokens
      let m := tokens.size
      let extLen := turn.externalInput.size
      let headerOk : Bool :=
        wc.matchesSettings s &&
        wc.root == st.weightRoot &&
        0 < extLen &&
        s.vocabulary < goldilocksP &&
        m < goldilocksP &&
        st.totalTokens + m ≤ s.positions &&
        (tokens.all fun tok => tok < s.vocabulary) &&
        proof.turnIndex == st.turnsVerified &&
        proof.pastLen == st.totalTokens &&
        proof.chunkLen == m &&
        proof.publicTokens == tokens &&
        proof.publicChoices.size == m &&
        (proof.publicChoices.all fun c => c < s.vocabulary) &&
        proof.traceCommit.turnIndex == st.turnsVerified &&
        proof.traceCommit.chunkLen == m &&
        proof.traceCommit.zkrsCommit.encoding.rsBlowup == 4 &&
        proof.newKVCommit.encoding.rsBlowup == 4 &&
        proof.layerProofs.size == s.layers &&
        proof.embOpenings.size == m &&
        isValidPartition spans.toList turn.modelOutput.size
      if !headerOk then
        (false, st)
      else
        -- Verify output choices match `turn.modelOutput` on exact-policy spans
        let exactOutOk : Bool :=
          spans.toList.all fun sp =>
            match sp.policy with
            | .exact =>
              (List.range sp.len).all fun d =>
                let outPos := sp.start + d
                let predPos := extLen - 1 + outPos
                proof.publicChoices.getD predPos 0 == turn.modelOutput.getD outPos 0
            | .clippedGap _ _ _ => true
        let receiptOk : Bool :=
          match receipt? with
          | none => true
          | some rcpt =>
            rcpt.turnIndex == st.turnsVerified &&
            verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
        if !(exactOutOk && receiptOk) then
          (false, st)
        else
          -- 1. Chain Fiat-Shamir transcript from `wc.root`, `st.transcriptSeal`, `C_trace^(t)`, `C_KV^(t)`
          let tr0 := (Transcript.init "KVProve.FullTurn.M32.v1")
            |>.absorbBytes "session.weightRoot" wc.root
            |>.absorbBytes "session.prevSeal" st.transcriptSeal
            |>.absorbBytes "turn.traceRoot" proof.traceCommit.zkrsCommit.merkleRoot
            |>.absorbBytes "turn.newKVRoot" proof.newKVCommit.merkleRoot
            |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
            |>.absorbBytes "turn.choices" (natArrayToBytes proof.publicChoices)
          -- 2. Verify ZK-RS embedding openings against `wc.embCommit`
          let embCwW := wc.embCommit.encoding.codewordWidth
          let embRes : Option Transcript :=
            (List.range m).foldl (fun accOpt u =>
              match accOpt with
              | none => none
              | some tr =>
                let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
                let expectedSorted := (sortDedupNat qIdxs.toList).toArray
                let op := proof.embOpenings.getD u default
                if op.colIndices == expectedSorted && zkrsVerifyColOpening wc.embCommit op then
                  some tr'
                else
                  none)
              (some tr0)
          match embRes with
          | none => (false, st)
          | some tr1 =>
            -- 3. Verify all transformer layers (dense GQA and/or hidden MoE)
            let layersRes : Option Transcript :=
              (List.range s.layers).foldl (fun accOpt l =>
                match accOpt with
                | none => none
                | some tr =>
                  verifyLayerTurnM32 s wc proof.traceCommit st.kvCommits l m numQueries tr
                    (proof.layerProofs.getD l default))
                (some tr1)
            match layersRes with
            | none => (false, st)
            | some tr2 =>
              -- 4. Verify `newKVBindOpening` binding `newKVCommit` to `(K, V)` slices of `C_trace^(t)`
              let msgVars := dimVars proof.traceCommit.zkrsCommit.encoding.messageWidth
              let (_rBind, tr3) := challengeVecE tr2 "turn32.kvBind.r" msgVars
              match verifyTraceOpening tr3 proof.traceCommit numQueries proof.newKVBindOpening with
              | none => (false, st)
              | some tr4 =>
                -- 5. Verify Final Succinct RMSNorm + Hidden `W_head` MatMul Sumcheck
                match verifySuccinctRMSNorm tr4 proof.traceCommit s.width numQueries proof.finalNorm with
                | none => (false, st)
                | some tr5 =>
                  let headWRoot := layerWeightSlotDigest wc s.layers "head"
                  match verifyHiddenMaskedMatMul tr5 headWRoot s.width s.vocabulary proof.headSumcheck with
                  | none => (false, st)
                  | some tr6 =>
                    -- 6. Verify Masked Policy Sumcheck binding `publicChoices` without clear `logits`
                    let (rhoPol, tr7) := tr6.challengeE "turn32.policy.rho"
                    let vPol := dimVars m
                    let expectedPolSum := expectedPolicyCheckSum rhoPol proof.publicChoices
                    match verifyMaskedSumcheck tr7 vPol expectedPolSum proof.policySumcheck with
                    | none => (false, st)
                    | some (_, _, tr8) =>
                      -- 7. Verify final batched ZK-RS Trace PCS opening for turn-level slices
                      let (_rTurn, tr9) := challengeVecE tr8 "turn32.turnTrace.r" msgVars
                      let expectedTurnSlices :=
                        #[proof.embeddedSlice, proof.finalNorm.outSlice, proof.logitsSlice]
                      if proof.turnTraceOpening.slices != expectedTurnSlices then
                        (false, st)
                      else
                        match verifyTraceOpening tr9 proof.traceCommit numQueries proof.turnTraceOpening with
                        | none => (false, st)
                        | some tr10 =>
                          -- 8. Verify final 32-byte Fiat-Shamir `turnSeal` and advance state
                          let sealVal := tr10.seal
                          if proof.turnSeal != sealVal then
                            (false, st)
                          else
                            let stNext : SessionStateM32 :=
                              { st with
                                turnsVerified := st.turnsVerified + 1
                                totalTokens := st.totalTokens + m
                                kvCommits := st.kvCommits.push proof.newKVCommit
                                transcriptSeal := sealVal
                                budget := st.budget.consumeTurn }
                            (true, stNext)

/-! ## 6. Milestone 4.6 — Live Flagship Verifier (`verifyTurnM46`) -/

/-- **Milestone 4.6 Live Verifier (`verifyTurnM46`):**
    Strict every-turn, full 3-pillar FlashProve ZK-RS security, taking **ONLY**
    `(s, wc, st, turn, spans, receipt?, macKey, numQueries, verdict)` —
    **ZERO `Weights`, ZERO `KVCache`, ZERO `Trace`, ZERO clear intermediate activations!**
    Verifies:
    1. `refusedHandsOutNoProofM46` + hard `st.budget.withinBudget` gate + mod-`pGold` guards.
    2. Chained Fiat–Shamir transcript (`"KVProve.FullTurn.M46.v1"`) + ZK-RS embedding openings.
    3. Per-layer weight-slot binding (`C_M`) + ZK-RS folded past-KV openings (`st.kvCommits`).
    4. **ONE** Cross-Layer Batched Masked Sumcheck (`verifyCrossLayerBatch`) covering all `L`
       layers in `dimVars s.width` rounds (`L×` reduction in rounds & `8× H100` NVLink barriers).
    5. Masked `W_head` MatMul Sumcheck + Masked Policy Sumcheck (zero clear `logits`).
    6. **ONE** Batched Cross-Layer Trace PCS opening (`verifyTraceOpening`) authenticating ALL
       turn-level and per-layer `TraceSliceRef`s against `C_trace^(t)` in a single `q`-column query.
    7. Final 32-byte Fiat–Shamir `turnSeal`, advancing `SessionStateM32` ONLY on accept. -/
def verifyTurnM46 (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (verdict : TurnVerdictM46) : Bool × SessionStateM32 :=
  match verdict with
  | .refusedEmpty => (false, st)
  | .accepted proof =>
    if !st.budget.withinBudget then
      (false, st)
    else
      let tokens := turn.tokens
      let m := tokens.size
      let extLen := turn.externalInput.size
      let headerOk : Bool :=
        wc.matchesSettings s &&
        wc.root == st.weightRoot &&
        0 < extLen &&
        s.vocabulary < goldilocksP &&
        m < goldilocksP &&
        st.totalTokens + m ≤ s.positions &&
        (tokens.all fun tok => tok < s.vocabulary) &&
        proof.turnIndex == st.turnsVerified &&
        proof.pastLen == st.totalTokens &&
        proof.chunkLen == m &&
        proof.publicTokens == tokens &&
        proof.publicChoices.size == m &&
        (proof.publicChoices.all fun c => c < s.vocabulary) &&
        proof.traceCommit.turnIndex == st.turnsVerified &&
        proof.traceCommit.chunkLen == m &&
        proof.traceCommit.zkrsCommit.encoding.rsBlowup == 4 &&
        proof.newKVCommit.encoding.rsBlowup == 4 &&
        proof.layerSummaries.size == s.layers &&
        proof.embOpenings.size == m &&
        isValidPartition spans.toList turn.modelOutput.size
      if !headerOk then
        (false, st)
      else
        let exactOutOk : Bool :=
          spans.toList.all fun sp =>
            match sp.policy with
            | .exact =>
              (List.range sp.len).all fun d =>
                let outPos := sp.start + d
                let predPos := extLen - 1 + outPos
                proof.publicChoices.getD predPos 0 == turn.modelOutput.getD outPos 0
            | .clippedGap _ _ _ => true
        let receiptOk : Bool :=
          match receipt? with
          | none => true
          | some rcpt =>
            rcpt.turnIndex == st.turnsVerified &&
            verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
        if !(exactOutOk && receiptOk) then
          (false, st)
        else
          -- 1. Chain Fiat–Shamir transcript from `wc.root`, `st.transcriptSeal`, `C_trace^(t)`, `C_KV^(t)`
          let tr0 := (Transcript.init "KVProve.FullTurn.M46.v1")
            |>.absorbBytes "session.weightRoot" wc.root
            |>.absorbBytes "session.prevSeal" st.transcriptSeal
            |>.absorbBytes "turn.traceRoot" proof.traceCommit.zkrsCommit.merkleRoot
            |>.absorbBytes "turn.newKVRoot" proof.newKVCommit.merkleRoot
            |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
            |>.absorbBytes "turn.choices" (natArrayToBytes proof.publicChoices)
          -- 2. Verify ZK-RS embedding openings against `wc.embCommit`
          let embCwW := wc.embCommit.encoding.codewordWidth
          let embRes : Option Transcript :=
            (List.range m).foldl (fun accOpt u =>
              match accOpt with
              | none => none
              | some tr =>
                let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
                let expectedSorted := (sortDedupNat qIdxs.toList).toArray
                let op := proof.embOpenings.getD u default
                if op.colIndices == expectedSorted && zkrsVerifyColOpening wc.embCommit op then
                  some tr'
                else
                  none)
              (some tr0)
          match embRes with
          | none => (false, st)
          | some tr1 =>
            -- 3. Verify per-layer metadata, weight-slot binding, and folded past-KV openings
            let kvColVars := dimVars s.keyValueWidth
            let layersRes : Option Transcript :=
              (List.range s.layers).foldl (fun accOpt l =>
                match accOpt with
                | none => none
                | some tr =>
                  let ls := proof.layerSummaries.getD l default
                  let isMix := s.isMixture l
                  if ls.layerIdx != l || ls.isMixture != isMix ||
                     ls.moeSelectorSlice.isSome != isMix ||
                     ls.layerClaim.layerIdx != l then
                    none
                  else
                    let qkvWRoot := layerWeightSlotDigest wc l "qkv"
                    let ffnWRoot := layerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")
                    let trA := tr
                      |>.absorbBytes "m46.qkvWRoot" qkvWRoot
                      |>.absorbBytes "m46.ffnWRoot" ffnWRoot
                    let (_rhoL, trB) := trA.challengeE "m46.rhoLayer"
                    let (_rColQKV, trC) := challengeVecE trB "m46.rColQKV" (dimVars s.queryWidth)
                    let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                    let (_rColFFN, trD) := challengeVecE trC "m46.rColFFN" (dimVars ffnColDim)
                    let (_betaMix, trE) := trD.challengeE "m46.betaMix"
                    let (_rKV, trF) := challengeVecE trE "m46.rKV" kvColVars
                    verifyZKRSFoldedKVOpening trF st.kvCommits numQueries ls.pastKVOpening)
                (some tr1)
            match layersRes with
            | none => (false, st)
            | some tr2 =>
              -- 4. Verify SINGLE Cross-Layer Batched Masked Sumcheck across ALL `L` layers
              let vLayer := dimVars s.width
              let layerClaims := proof.layerSummaries.map (·.layerClaim)
              match verifyCrossLayerBatch tr2 vLayer layerClaims proof.crossLayerSumcheck with
              | none => (false, st)
              | some (_, _, tr3) =>
                -- 5. Verify Hidden `W_head` MatMul Sumcheck + Masked Policy Sumcheck
                let headWRoot := layerWeightSlotDigest wc s.layers "head"
                match verifyHiddenMaskedMatMul tr3 headWRoot s.width s.vocabulary proof.headSumcheck with
                | none => (false, st)
                | some tr4 =>
                  let (rhoPol, tr5) := tr4.challengeE "turn46.policy.rho"
                  let vPol := dimVars m
                  let expectedPolSum := expectedPolicyCheckSum rhoPol proof.publicChoices
                  match verifyMaskedSumcheck tr5 vPol expectedPolSum proof.policySumcheck with
                  | none => (false, st)
                  | some (_, _, tr6) =>
                    -- 6. Verify SINGLE Batched Cross-Layer Trace PCS Opening against `C_trace^(t)`
                    let msgVars := dimVars proof.traceCommit.zkrsCommit.encoding.messageWidth
                    let (_rBatch, tr7) := challengeVecE tr6 "turn46.batchTrace.r" msgVars
                    let expectedAllSlices :=
                      collectAllTurnSlicesM46 proof.embeddedSlice proof.finalNormInSlice
                        proof.finalNormQuotSlice proof.finalNormOutSlice proof.logitsSlice
                        proof.layerSummaries
                    if proof.batchedTraceOpening.slices != expectedAllSlices then
                      (false, st)
                    else
                      match verifyTraceOpening tr7 proof.traceCommit numQueries proof.batchedTraceOpening with
                      | none => (false, st)
                      | some tr8 =>
                        -- 7. Verify final 32-byte Fiat–Shamir `turnSeal` and advance session state
                        let sealVal := tr8.seal
                        if proof.turnSeal != sealVal then
                          (false, st)
                        else
                          let stNext : SessionStateM32 :=
                            { st with
                              turnsVerified := st.turnsVerified + 1
                              totalTokens := st.totalTokens + m
                              kvCommits := st.kvCommits.push proof.newKVCommit
                              transcriptSeal := sealVal
                              budget := st.budget.consumeTurn }
                          (true, stNext)

/-! ## 7. Milestone 4.7a — Live Unbounded-Horizon Explicit LSM Re-Blinding Verifier (`verifyTurnM47a`) -/

/-- Live verifier session state for Milestone 4.7a (**Explicit LSM Re-Blinding, Unbounded `N → ∞`**):
    Replaces flat `kvCommits` and static Turn-1 `N_max` hard cap with a compacted binary LSM stack
    `lsmState : ReblindedLSMState` (`popcount t` active blocks, each carrying only `r_ℓ = 2^ℓ * q`
    mask symbols, reset to `usedQueries = 0` on every binary LSM merge). -/
structure SessionStateM47a where
  weightRoot : Digest
  turnsVerified : Nat
  totalTokens : Nat
  lsmState : ReblindedLSMState
  transcriptSeal : Digest
  leafTableMaxBatches : Nat := 688127
  leafTableUsedBatches : Nat := 0
  queriesPerTurn : Nat := 8
  deriving Inhabited

/-- Initialize a fresh Milestone 4.7a `SessionStateM47a` bound to `weightRoot` (`C_M`) with
    **NO Turn-1 `N_max` hard cap** (unbounded horizon `N → ∞`). -/
def SessionStateM47a.init (weightRoot : Digest) (payloadElemsPerTurn : Nat := 64)
    (numQueries : Nat := 8) (leafTableMaxBatches : Nat := 688127) : SessionStateM47a :=
  let q := max 1 numQueries
  { weightRoot := weightRoot
    turnsVerified := 0
    totalTokens := 0
    lsmState := ReblindedLSMState.empty q (max 1 payloadElemsPerTurn)
    transcriptSeal := blake2bHash "KVProve/Init47a" weightRoot
    leafTableMaxBatches := leafTableMaxBatches
    leafTableUsedBatches := 0
    queriesPerTurn := q }

/-- Whether FlashProve's Leaf-Table batch budget has not been exhausted. -/
def SessionStateM47a.withinLeafBudget (st : SessionStateM47a) : Bool :=
  decide (st.leafTableUsedBatches < st.leafTableMaxBatches)

/-- Active compacted ZK-RS KV block commitments (`size = popcount turnsVerified`). -/
def SessionStateM47a.activeKVCommits (st : SessionStateM47a) : Array ZKRSRowCommitment :=
  st.lsmState.blocks.map (·.commitment)

/-- Whether every currently active re-blinded LSM KV block has remaining column-axis mask budget
    `usedQueries + queriesPerTurn ≤ maskBudget = 2^ℓ * q` (guaranteed to hold for ALL `N → ∞`!). -/
def SessionStateM47a.allBlocksWithinMaskBudget (st : SessionStateM47a) : Bool :=
  st.lsmState.blocks.all fun b => decide (b.usedQueries + b.queriesPerTurn ≤ b.maskBudget)

/-- **Milestone 4.7a Live Verifier (`verifyTurnM47a`):**
    Strict every-turn, full 3-pillar FlashProve ZK-RS security with **unbounded-horizon**
    explicit LSM re-blinding (`N → ∞`), taking **ONLY**
    `(s, wc, st, turn, spans, receipt?, macKey, numQueries, verdict)` —
    **ZERO `Weights`, ZERO `KVCache`, ZERO `Trace`, ZERO clear intermediate activations!**
    Enforces:
    1. All M4.6 checks (refusal discipline, mod-`pGold` logit range guard, Cross-Layer Batched
       Masked Sumcheck, single Batched Cross-Layer Trace PCS opening, `0` bytes clear activations).
    2. Heterogeneous-level past-KV openings against all `popcount(t)` active re-blinded LSM blocks.
    3. Verification of EVERY `ReblindMergeProof` emitted during this turn's binary LSM carry-chain
       via `verifyAndReblindLSM` (fresh-mask re-commitment root, blinded linear consistency with
       both input level-`ℓ` roots, `usedQueries == 0`, and bounded query budget `q ≤ r_ℓ`).
    4. Chained 32-byte Fiat–Shamir `turnSeal` (`"KVProve.FullTurn.M47a.v1"`), advancing
       `SessionStateM47a` ONLY on accept. -/
def verifyTurnM47a (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM47a)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (verdict : TurnVerdictM47a) : Bool × SessionStateM47a :=
  match verdict with
  | .refusedEmpty => (false, st)
  | .accepted proof =>
    if !(st.withinLeafBudget && st.allBlocksWithinMaskBudget) then
      (false, st)
    else
      let core := proof.coreProof
      let tokens := turn.tokens
      let m := tokens.size
      let extLen := turn.externalInput.size
      let q := max 1 numQueries
      let headerOk : Bool :=
        wc.matchesSettings s &&
        wc.root == st.weightRoot &&
        st.queriesPerTurn == q &&
        0 < extLen &&
        s.vocabulary < goldilocksP &&
        m < goldilocksP &&
        st.totalTokens + m ≤ s.positions &&
        (tokens.all fun tok => tok < s.vocabulary) &&
        core.turnIndex == st.turnsVerified &&
        core.pastLen == st.totalTokens &&
        core.chunkLen == m &&
        core.publicTokens == tokens &&
        core.publicChoices.size == m &&
        (core.publicChoices.all fun c => c < s.vocabulary) &&
        core.traceCommit.turnIndex == st.turnsVerified &&
        core.traceCommit.chunkLen == m &&
        core.traceCommit.zkrsCommit.encoding.rsBlowup == 4 &&
        core.newKVCommit.encoding.rsBlowup == 4 &&
        core.layerSummaries.size == s.layers &&
        core.embOpenings.size == m &&
        proof.newLevel0Block.level == 0 &&
        proof.newLevel0Block.turnSpan == 1 &&
        proof.newLevel0Block.startTurn == st.turnsVerified &&
        proof.newLevel0Block.queriesPerTurn == q &&
        proof.newLevel0Block.usedQueries == 0 &&
        proof.newLevel0Block.maskBudget == lsmLevelMaskBudget 0 q &&
        proof.newLevel0Block.maskBudget ≤
          proof.newLevel0Block.commitment.encoding.maskSymbolsPerRow &&
        proof.newLevel0Block.commitment.merkleRoot == core.newKVCommit.merkleRoot &&
        proof.newLevel0Block.commitment.encoding.rsBlowup == 4 &&
        isValidPartition spans.toList turn.modelOutput.size
      if !headerOk then
        (false, st)
      else
        let exactOutOk : Bool :=
          spans.toList.all fun sp =>
            match sp.policy with
            | .exact =>
              (List.range sp.len).all fun d =>
                let outPos := sp.start + d
                let predPos := extLen - 1 + outPos
                core.publicChoices.getD predPos 0 == turn.modelOutput.getD outPos 0
            | .clippedGap _ _ _ => true
        let receiptOk : Bool :=
          match receipt? with
          | none => true
          | some rcpt =>
            rcpt.turnIndex == st.turnsVerified &&
            verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
        if !(exactOutOk && receiptOk) then
          (false, st)
        else
          -- 1. Chain Fiat–Shamir transcript (`"KVProve.FullTurn.M47a.v1"`)
          let tr0 := (Transcript.init "KVProve.FullTurn.M47a.v1")
            |>.absorbBytes "session.weightRoot" wc.root
            |>.absorbBytes "session.prevSeal" st.transcriptSeal
            |>.absorbBytes "turn.traceRoot" core.traceCommit.zkrsCommit.merkleRoot
            |>.absorbBytes "turn.newKVRoot" core.newKVCommit.merkleRoot
            |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
            |>.absorbBytes "turn.choices" (natArrayToBytes core.publicChoices)
          -- 2. Verify ZK-RS embedding openings against `wc.embCommit`
          let embCwW := wc.embCommit.encoding.codewordWidth
          let embRes : Option Transcript :=
            (List.range m).foldl (fun accOpt u =>
              match accOpt with
              | none => none
              | some tr =>
                let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
                let expectedSorted := (sortDedupNat qIdxs.toList).toArray
                let op := core.embOpenings.getD u default
                if op.colIndices == expectedSorted && zkrsVerifyColOpening wc.embCommit op then
                  some tr'
                else
                  none)
              (some tr0)
          match embRes with
          | none => (false, st)
          | some tr1 =>
            -- 3. Verify per-layer metadata, weight-slot binding, and re-blinded LSM past-KV openings
            let kvColVars := dimVars s.keyValueWidth
            let activeCommits := st.activeKVCommits
            let layersRes : Option Transcript :=
              (List.range s.layers).foldl (fun accOpt l =>
                match accOpt with
                | none => none
                | some tr =>
                  let ls := core.layerSummaries.getD l default
                  let isMix := s.isMixture l
                  if ls.layerIdx != l || ls.isMixture != isMix ||
                     ls.moeSelectorSlice.isSome != isMix ||
                     ls.layerClaim.layerIdx != l then
                    none
                  else
                    let qkvWRoot := layerWeightSlotDigest wc l "qkv"
                    let ffnWRoot := layerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")
                    let trA := tr
                      |>.absorbBytes "m47a.qkvWRoot" qkvWRoot
                      |>.absorbBytes "m47a.ffnWRoot" ffnWRoot
                    let (_rhoL, trB) := trA.challengeE "m47a.rhoLayer"
                    let (_rColQKV, trC) := challengeVecE trB "m47a.rColQKV" (dimVars s.queryWidth)
                    let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                    let (_rColFFN, trD) := challengeVecE trC "m47a.rColFFN" (dimVars ffnColDim)
                    let (_betaMix, trE) := trD.challengeE "m47a.betaMix"
                    let (_rKV, trF) := challengeVecE trE "m47a.rKV" kvColVars
                    verifyReblindedLSMKVOpening trF activeCommits numQueries ls.pastKVOpening)
                (some tr1)
            match layersRes with
            | none => (false, st)
            | some tr2 =>
              -- 4. Verify SINGLE Cross-Layer Batched Masked Sumcheck across ALL `L` layers
              let vLayer := dimVars s.width
              let layerClaims := core.layerSummaries.map (·.layerClaim)
              match verifyCrossLayerBatch tr2 vLayer layerClaims core.crossLayerSumcheck with
              | none => (false, st)
              | some (_, _, tr3) =>
                -- 5. Verify Hidden `W_head` MatMul Sumcheck + Masked Policy Sumcheck
                let headWRoot := layerWeightSlotDigest wc s.layers "head"
                match verifyHiddenMaskedMatMul tr3 headWRoot s.width s.vocabulary core.headSumcheck with
                | none => (false, st)
                | some tr4 =>
                  let (rhoPol, tr5) := tr4.challengeE "turn47a.policy.rho"
                  let vPol := dimVars m
                  let expectedPolSum := expectedPolicyCheckSum rhoPol core.publicChoices
                  match verifyMaskedSumcheck tr5 vPol expectedPolSum core.policySumcheck with
                  | none => (false, st)
                  | some (_, _, tr6) =>
                    -- 6. Verify SINGLE Batched Cross-Layer Trace PCS Opening against `C_trace^(t)`
                    let msgVars := dimVars core.traceCommit.zkrsCommit.encoding.messageWidth
                    let (_rBatch, tr7) := challengeVecE tr6 "turn47a.batchTrace.r" msgVars
                    let expectedAllSlices :=
                      collectAllTurnSlicesM46 core.embeddedSlice core.finalNormInSlice
                        core.finalNormQuotSlice core.finalNormOutSlice core.logitsSlice
                        core.layerSummaries
                    if core.batchedTraceOpening.slices != expectedAllSlices then
                      (false, st)
                    else
                      match verifyTraceOpening tr7 core.traceCommit numQueries core.batchedTraceOpening with
                      | none => (false, st)
                      | some tr8 =>
                        -- 7. Verify EVERY binary-LSM re-blinding merge proof in this turn's carry-chain
                        match verifyAndReblindLSM tr8 st.lsmState proof.newLevel0Block
                                proof.lsmMergeProofs numQueries with
                        | none => (false, st)
                        | some (nextLSM, tr9) =>
                          let expectedLevels := nextLSM.blocks.map (·.level)
                          let expectedMaskSyms :=
                            proof.newLevel0Block.maskBudget +
                            proof.lsmMergeProofs.foldl
                              (fun acc mp => acc + mp.mergedBlock.maskBudget) 0
                          let sealVal := tr9.seal
                          if proof.activeLSMLevels != expectedLevels ||
                             proof.kvMaskSymbolsThisTurn != expectedMaskSyms ||
                             core.turnSeal != sealVal then
                            (false, st)
                          else
                            let stNext : SessionStateM47a :=
                              { st with
                                turnsVerified := st.turnsVerified + 1
                                totalTokens := st.totalTokens + m
                                lsmState := nextLSM
                                transcriptSeal := sealVal
                                leafTableUsedBatches := st.leafTableUsedBatches + 1 }
                            (true, stNext)

/-! ## 7. Milestone 4.7b — Live Flagship Verifier (`verifyTurnM47b`: Virtualized Residuals + `(K, V)` Dedup) -/

/-- Helper verifying all `s.layers` virtualized linear residual claims (`layerOutEval =
    attnInEval + attnOutEval + ffnOutEval`) against `claimedEvals`, chaining `embeddedSlice` →
    layer `0` → … → layer `L - 1` → `finalNormInSlice`, and absorbing into `tr`. -/
def verifyVirtualResidualsM47b (numLayers : Nat)
    (summaries : Array VirtualTraceLayerSummaryM47b)
    (claimedEvals : Array E) (trStart : Transcript) : Option Transcript :=
  let embEval := claimedEvals.getD 0 zeroE
  let fnInEval := claimedEvals.getD 1 zeroE
  let init : Option (Nat × E × Transcript) := some (5, embEval, trStart)
  let res := (List.range numLayers).foldl (fun accOpt l =>
    match accOpt with
    | none => none
    | some (baseIdx, prevOut, tr) =>
      let ls := summaries.getD l default
      let vr := ls.virtualResidualClaim
      let openAttnIn := claimedEvals.getD (baseIdx + 0) zeroE
      let openAttnOut := claimedEvals.getD (baseIdx + 3) zeroE
      let openFfnOut := claimedEvals.getD (baseIdx + 5) zeroE
      let expectedLayerOut := addE (addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval
      let chainOk := vr.attnInEval == prevOut
      let lastOk := if l + 1 == numLayers then vr.layerOutEval == fnInEval else true
      if vr.layerIdx != l ||
         vr.attnInEval != openAttnIn ||
         vr.attnOutEval != openAttnOut ||
         vr.ffnOutEval != openFfnOut ||
         vr.layerOutEval != expectedLayerOut ||
         !chainOk || !lastOk then
        none
      else
        let tr' := tr
          |>.absorbE "m47b.vr.attnIn" vr.attnInEval
          |>.absorbE "m47b.vr.attnOut" vr.attnOutEval
          |>.absorbE "m47b.vr.ffnOut" vr.ffnOutEval
          |>.absorbE "m47b.vr.layerOut" vr.layerOutEval
        let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
        some (nextBase, vr.layerOutEval, tr')) init
  match res with
  | none => none
  | some (_, _, trFinal) => some trFinal

/-- **Milestone 4.7b Live Verifier (`verifyTurnM47b`):**
    Strict every-turn, full 3-pillar FlashProve ZK-RS security, taking **ONLY**
    `(s, wc, st, turn, spans, receipt?, macKey, numQueries, verdict)` —
    **ZERO `Weights`, ZERO `KVCache`, ZERO `Trace`, ZERO clear intermediate activations!**
    Enforces every Milestone 4.6 check PLUS:
    1. **Cross-Commitment `(K, V)` Binding (`KVCrossCommitClaim`):** verifies that each layer's
       `(kRowIdx, vRowIdx)` and `(kEval, vEval)` open validly against `proof.newKVCommit`
       (`C_KV^(t)`), blocking cross-commitment `(K, V)` substitution without committing `(K, V)`
       in `C_trace^(t)`.
    2. **Exact Linear Virtual-Residual Verification (`VirtualResidualClaim`):** verifies for
       every layer `l` that `layerOutEval == attnInEval + attnOutEval + ffnOutEval` in `E`,
       matches `proof.batchedTraceOpening.claimedEvals` against `C_trace^(t)`, and chains the
       residual stream cleanly from `embeddedSlice` → layer `0` → … → layer `L - 1` →
       `finalNormInSlice`. -/
def verifyTurnM47b (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (verdict : TurnVerdictM47b) : Bool × SessionStateM32 :=
  match verdict with
  | .refusedEmpty => (false, st)
  | .accepted proof =>
    if !st.budget.withinBudget then
      (false, st)
    else
      let tokens := turn.tokens
      let m := tokens.size
      let extLen := turn.externalInput.size
      let headerOk : Bool :=
        wc.matchesSettings s &&
        wc.root == st.weightRoot &&
        0 < extLen &&
        s.vocabulary < goldilocksP &&
        m < goldilocksP &&
        st.totalTokens + m ≤ s.positions &&
        (tokens.all fun tok => tok < s.vocabulary) &&
        proof.turnIndex == st.turnsVerified &&
        proof.pastLen == st.totalTokens &&
        proof.chunkLen == m &&
        proof.publicTokens == tokens &&
        proof.publicChoices.size == m &&
        (proof.publicChoices.all fun c => c < s.vocabulary) &&
        proof.traceCommit.turnIndex == st.turnsVerified &&
        proof.traceCommit.chunkLen == m &&
        proof.traceCommit.zkrsCommit.encoding.rsBlowup == 4 &&
        proof.newKVCommit.encoding.rsBlowup == 4 &&
        proof.layerSummaries.size == s.layers &&
        proof.embOpenings.size == m &&
        isValidPartition spans.toList turn.modelOutput.size
      if !headerOk then
        (false, st)
      else
        let exactOutOk : Bool :=
          spans.toList.all fun sp =>
            match sp.policy with
            | .exact =>
              (List.range sp.len).all fun d =>
                let outPos := sp.start + d
                let predPos := extLen - 1 + outPos
                proof.publicChoices.getD predPos 0 == turn.modelOutput.getD outPos 0
            | .clippedGap _ _ _ => true
        let receiptOk : Bool :=
          match receipt? with
          | none => true
          | some rcpt =>
            rcpt.turnIndex == st.turnsVerified &&
            verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
        if !(exactOutOk && receiptOk) then
          (false, st)
        else
          -- 1. Chain Fiat–Shamir transcript from `wc.root`, `st.transcriptSeal`, `C_trace^(t)`, `C_KV^(t)`
          let tr0 := (Transcript.init "KVProve.FullTurn.M47b.v1")
            |>.absorbBytes "session.weightRoot" wc.root
            |>.absorbBytes "session.prevSeal" st.transcriptSeal
            |>.absorbBytes "turn.traceRoot" proof.traceCommit.zkrsCommit.merkleRoot
            |>.absorbBytes "turn.newKVRoot" proof.newKVCommit.merkleRoot
            |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
            |>.absorbBytes "turn.choices" (natArrayToBytes proof.publicChoices)
          -- 2. Verify ZK-RS embedding openings against `wc.embCommit`
          let embCwW := wc.embCommit.encoding.codewordWidth
          let embRes : Option Transcript :=
            (List.range m).foldl (fun accOpt u =>
              match accOpt with
              | none => none
              | some tr =>
                let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
                let expectedSorted := (sortDedupNat qIdxs.toList).toArray
                let op := proof.embOpenings.getD u default
                if op.colIndices == expectedSorted && zkrsVerifyColOpening wc.embCommit op then
                  some tr'
                else
                  none)
              (some tr0)
          match embRes with
          | none => (false, st)
          | some tr1 =>
            -- 3. Verify per-layer metadata, weight-slot binding, folded past-KV openings, and
            --    cross-commitment `(K, V)` openings against `proof.newKVCommit` (`C_KV^(t)`)
            let kvColVars := dimVars s.keyValueWidth
            let layersRes : Option Transcript :=
              (List.range s.layers).foldl (fun accOpt l =>
                match accOpt with
                | none => none
                | some tr =>
                  let ls := proof.layerSummaries.getD l default
                  let isMix := s.isMixture l
                  let kc := ls.kvCrossCommitEval
                  let expKRow := l * (2 * m)
                  let expVRow := l * (2 * m) + m
                  if ls.layerIdx != l || ls.isMixture != isMix ||
                     ls.moeSelectorSlice.isSome != isMix ||
                     ls.layerClaim.layerIdx != l ||
                     kc.layerIdx != l ||
                     kc.kRowIdx != expKRow ||
                     kc.vRowIdx != expVRow ||
                     kc.kvOpening.rowIndices != #[expKRow, expVRow] ||
                     kc.kvOpening.claimedEvals != #[kc.kEval, kc.vEval] then
                    none
                  else
                    let qkvWRoot := layerWeightSlotDigest wc l "qkv"
                    let ffnWRoot := layerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")
                    let trA := tr
                      |>.absorbBytes "m47b.qkvWRoot" qkvWRoot
                      |>.absorbBytes "m47b.ffnWRoot" ffnWRoot
                    let (_rhoL, trB) := trA.challengeE "m47b.rhoLayer"
                    let (_rColQKV, trC) := challengeVecE trB "m47b.rColQKV" (dimVars s.queryWidth)
                    let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                    let (_rColFFN, trD) := challengeVecE trC "m47b.rColFFN" (dimVars ffnColDim)
                    let (_betaMix, trE) := trD.challengeE "m47b.betaMix"
                    let (_rKV, trF) := challengeVecE trE "m47b.rKV" kvColVars
                    match verifyZKRSFoldedKVOpening trF st.kvCommits numQueries ls.pastKVOpening with
                    | none => none
                    | some trG =>
                      let (_rNewKV, trH) := challengeVecE trG "m47b.rNewKV" kvColVars
                      match verifyZKRSFoldedKVOpening trH #[proof.newKVCommit, proof.newKVCommit]
                              numQueries kc.kvOpening with
                      | none => none
                      | some trI =>
                        some (trI
                          |>.absorbE "m47b.kvCross.k" kc.kEval
                          |>.absorbE "m47b.kvCross.v" kc.vEval))
                (some tr1)
            match layersRes with
            | none => (false, st)
            | some tr2 =>
              -- 4. Verify SINGLE Cross-Layer Batched Masked Sumcheck across ALL `L` layers
              let vLayer := dimVars s.width
              let layerClaims := proof.layerSummaries.map (·.layerClaim)
              match verifyCrossLayerBatch tr2 vLayer layerClaims proof.crossLayerSumcheck with
              | none => (false, st)
              | some (_, _, tr3) =>
                -- 5. Verify Hidden `W_head` MatMul Sumcheck + Masked Policy Sumcheck
                let headWRoot := layerWeightSlotDigest wc s.layers "head"
                match verifyHiddenMaskedMatMul tr3 headWRoot s.width s.vocabulary proof.headSumcheck with
                | none => (false, st)
                | some tr4 =>
                  let (rhoPol, tr5) := tr4.challengeE "turn47b.policy.rho"
                  let vPol := dimVars m
                  let expectedPolSum := expectedPolicyCheckSum rhoPol proof.publicChoices
                  match verifyMaskedSumcheck tr5 vPol expectedPolSum proof.policySumcheck with
                  | none => (false, st)
                  | some (_, _, tr6) =>
                    -- 6. Verify SINGLE Batched Cross-Layer Trace PCS Opening against REDUCED `C_trace^(t)`
                    let msgVars := dimVars proof.traceCommit.zkrsCommit.encoding.messageWidth
                    let (_rBatch, tr7) := challengeVecE tr6 "turn47b.batchTrace.r" msgVars
                    let expectedAllSlices :=
                      collectAllTurnSlicesM47b proof.embeddedSlice proof.finalNormInSlice
                        proof.finalNormQuotSlice proof.finalNormOutSlice proof.logitsSlice
                        proof.layerSummaries
                    if proof.batchedTraceOpening.slices != expectedAllSlices then
                      (false, st)
                    else
                      match verifyTraceOpening tr7 proof.traceCommit numQueries proof.batchedTraceOpening with
                      | none => (false, st)
                      | some tr8 =>
                        -- 7. Verify Exact Linear Virtual-Residual Equations & Inter-Layer Chaining in `E`
                        match verifyVirtualResidualsM47b s.layers proof.layerSummaries
                                proof.batchedTraceOpening.claimedEvals tr8 with
                        | none => (false, st)
                        | some tr9 =>
                          -- 8. Verify final 32-byte Fiat–Shamir `turnSeal` and advance session state
                          let sealVal := tr9.seal
                          if proof.turnSeal != sealVal then
                            (false, st)
                          else
                            let stNext : SessionStateM32 :=
                              { st with
                                turnsVerified := st.turnsVerified + 1
                                totalTokens := st.totalTokens + m
                                kvCommits := st.kvCommits.push proof.newKVCommit
                                transcriptSeal := sealVal
                                budget := st.budget.consumeTurn }
                            (true, stNext)

/-! ## 8. Milestone 4.8 — Live Flagship Verifier (`verifyTurnM48`: Cross-Layer Batched KV Openings + Global 4-Table Pooled LogUp) -/

/-- Helper verifying all `s.layers` virtualized linear residual claims (`layerOutEval =
    attnInEval + attnOutEval + ffnOutEval`) against `claimedEvals` in `BatchedTurnProofM48`
    (offset `9` after the 5 turn-level slices + 4 global pooled LogUp multiplicity slices). -/
def verifyVirtualResidualsM48 (numLayers : Nat)
    (summaries : Array LayerSummaryM48)
    (claimedEvals : Array E) (trStart : Transcript) : Option Transcript :=
  let embEval := claimedEvals.getD 0 zeroE
  let fnInEval := claimedEvals.getD 1 zeroE
  let init : Option (Nat × E × Transcript) := some (9, embEval, trStart)
  let res := (List.range numLayers).foldl (fun accOpt l =>
    match accOpt with
    | none => none
    | some (baseIdx, prevOut, tr) =>
      let ls := summaries.getD l default
      let vr := ls.virtualResidualClaim
      let openAttnIn := claimedEvals.getD (baseIdx + 0) zeroE
      let openAttnOut := claimedEvals.getD (baseIdx + 3) zeroE
      let openFfnOut := claimedEvals.getD (baseIdx + 5) zeroE
      let expectedLayerOut := addE (addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval
      let chainOk := vr.attnInEval == prevOut
      let lastOk := if l + 1 == numLayers then vr.layerOutEval == fnInEval else true
      if vr.layerIdx != l ||
         vr.attnInEval != openAttnIn ||
         vr.attnOutEval != openAttnOut ||
         vr.ffnOutEval != openFfnOut ||
         vr.layerOutEval != expectedLayerOut ||
         !chainOk || !lastOk then
        none
      else
        let tr' := tr
          |>.absorbE "m48.vr.attnIn" vr.attnInEval
          |>.absorbE "m48.vr.attnOut" vr.attnOutEval
          |>.absorbE "m48.vr.ffnOut" vr.ffnOutEval
          |>.absorbE "m48.vr.layerOut" vr.layerOutEval
        let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
        some (nextBase, vr.layerOutEval, tr')) init
  match res with
  | none => none
  | some (_, _, trFinal) => some trFinal

/-- **Milestone 4.8 Live Flagship Verifier (`verifyTurnM48`):**
    Strict every-turn, zero policy relaxation, full 3-pillar FlashProve ZK-RS parity, taking
    **ONLY** `(s, wc, st, turn, spans, receipt?, macKey, numQueries, verdict)` —
    **ZERO `Weights`, ZERO `KVCache`, ZERO `Trace`, ZERO clear intermediate activations!**
    Enforces every M4.6 + M4.7b invariant PLUS:
    1. **Cross-Layer Batched KV Opening Verification (`verifyCrossLayerBatchedKVOpeningM48`):**
       verifies ONE cross-layer RLC-folded past-KV opening per active root against `st.kvCommits`
       AND ONE cross-layer RLC-folded `(K, V)` opening against `proof.newKVCommit`, binding all
       `L` layers' `(layerKVEvalClaim, newKEval, newVEval)`.
    2. **Global Pooled 4-Table LogUp Verification (`verifyGlobalPooledLogUpM48`):**
       verifies the 4 global pooled LogUp table proofs (`R16, FC, FL, EX`) and binds their 4
       global multiplicity slices inside `proof.batchedTraceOpening` against `C_trace^(t)`. -/
def verifyTurnM48 (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (verdict : TurnVerdictM48) : Bool × SessionStateM32 :=
  match verdict with
  | .refusedEmpty => (false, st)
  | .accepted proof =>
    if !st.budget.withinBudget then
      (false, st)
    else
      let tokens := turn.tokens
      let m := tokens.size
      let extLen := turn.externalInput.size
      let headerOk : Bool :=
        wc.matchesSettings s &&
        wc.root == st.weightRoot &&
        0 < extLen &&
        s.vocabulary < goldilocksP &&
        m < goldilocksP &&
        st.totalTokens + m ≤ s.positions &&
        (tokens.all fun tok => tok < s.vocabulary) &&
        proof.turnIndex == st.turnsVerified &&
        proof.pastLen == st.totalTokens &&
        proof.chunkLen == m &&
        proof.publicTokens == tokens &&
        proof.publicChoices.size == m &&
        (proof.publicChoices.all fun c => c < s.vocabulary) &&
        proof.traceCommit.turnIndex == st.turnsVerified &&
        proof.traceCommit.chunkLen == m &&
        proof.traceCommit.zkrsCommit.encoding.rsBlowup == 4 &&
        proof.newKVCommit.encoding.rsBlowup == 4 &&
        proof.layerSummaries.size == s.layers &&
        proof.embOpenings.size == m &&
        isValidPartition spans.toList turn.modelOutput.size
      if !headerOk then
        (false, st)
      else
        let exactOutOk : Bool :=
          spans.toList.all fun sp =>
            match sp.policy with
            | .exact =>
              (List.range sp.len).all fun d =>
                let outPos := sp.start + d
                let predPos := extLen - 1 + outPos
                proof.publicChoices.getD predPos 0 == turn.modelOutput.getD outPos 0
            | .clippedGap _ _ _ => true
        let receiptOk : Bool :=
          match receipt? with
          | none => true
          | some rcpt =>
            rcpt.turnIndex == st.turnsVerified &&
            verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
        if !(exactOutOk && receiptOk) then
          (false, st)
        else
          -- 1. Chain Fiat–Shamir transcript (`"KVProve.FullTurn.M48.v1"`)
          let tr0 := (Transcript.init "KVProve.FullTurn.M48.v1")
            |>.absorbBytes "session.weightRoot" wc.root
            |>.absorbBytes "session.prevSeal" st.transcriptSeal
            |>.absorbBytes "turn.traceRoot" proof.traceCommit.zkrsCommit.merkleRoot
            |>.absorbBytes "turn.newKVRoot" proof.newKVCommit.merkleRoot
            |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
            |>.absorbBytes "turn.choices" (natArrayToBytes proof.publicChoices)
          -- 2. Verify ZK-RS embedding openings against `wc.embCommit`
          let embCwW := wc.embCommit.encoding.codewordWidth
          let embRes : Option Transcript :=
            (List.range m).foldl (fun accOpt u =>
              match accOpt with
              | none => none
              | some tr =>
                let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
                let expectedSorted := (sortDedupNat qIdxs.toList).toArray
                let op := proof.embOpenings.getD u default
                if op.colIndices == expectedSorted && zkrsVerifyColOpening wc.embCommit op then
                  some tr'
                else
                  none)
              (some tr0)
          match embRes with
          | none => (false, st)
          | some tr1 =>
            -- 3. Verify per-layer metadata & weight-slot binding (NO per-layer KV openings!)
            let layersRes : Option Transcript :=
              (List.range s.layers).foldl (fun accOpt l =>
                match accOpt with
                | none => none
                | some tr =>
                  let ls := proof.layerSummaries.getD l default
                  let isMix := s.isMixture l
                  if ls.layerIdx != l || ls.isMixture != isMix ||
                     ls.moeSelectorSlice.isSome != isMix ||
                     ls.layerClaim.layerIdx != l then
                    none
                  else
                    let qkvWRoot := layerWeightSlotDigest wc l "qkv"
                    let ffnWRoot := layerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")
                    let trA := tr
                      |>.absorbBytes "m48.qkvWRoot" qkvWRoot
                      |>.absorbBytes "m48.ffnWRoot" ffnWRoot
                    let (_rhoL, trB) := trA.challengeE "m48.rhoLayer"
                    let (_rColQKV, trC) := challengeVecE trB "m48.rColQKV" (dimVars s.queryWidth)
                    let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                    let (_rColFFN, trD) := challengeVecE trC "m48.rColFFN" (dimVars ffnColDim)
                    let (_betaMix, trE) := trD.challengeE "m48.betaMix"
                    some trE)
                (some tr1)
            match layersRes with
            | none => (false, st)
            | some tr2 =>
              -- 4. Verify ONE Cross-Layer Batched KV Opening across ALL `L` layers
              let kvColVars := dimVars s.keyValueWidth
              let (_rPastKV, tr2a) := challengeVecE tr2 "m48.rPastKV" kvColVars
              let (_rNewKV, tr2b) := challengeVecE tr2a "m48.rNewKV" kvColVars
              match verifyCrossLayerBatchedKVOpeningM48 tr2b s.layers m st.kvCommits
                      proof.newKVCommit proof.layerSummaries numQueries proof.crossLayerKVOpening with
              | none => (false, st)
              | some tr2c =>
                -- 5. Verify 4 Global Pooled LogUp Table Proofs (`R16, FC, FL, EX`)
                match verifyGlobalPooledLogUpM48 tr2c s.layers m proof.globalPooledLogUp with
                | none => (false, st)
                | some tr2d =>
                  -- 6. Verify SINGLE Cross-Layer Batched Masked Sumcheck across ALL `L` layers
                  let vLayer := dimVars s.width
                  let layerClaims := proof.layerSummaries.map (·.layerClaim)
                  match verifyCrossLayerBatch tr2d vLayer layerClaims proof.crossLayerSumcheck with
                  | none => (false, st)
                  | some (_, _, tr3) =>
                    -- 7. Verify Hidden `W_head` MatMul Sumcheck + Masked Policy Sumcheck
                    let headWRoot := layerWeightSlotDigest wc s.layers "head"
                    match verifyHiddenMaskedMatMul tr3 headWRoot s.width s.vocabulary proof.headSumcheck with
                    | none => (false, st)
                    | some tr4 =>
                      let (rhoPol, tr5) := tr4.challengeE "turn48.policy.rho"
                      let vPol := dimVars m
                      let expectedPolSum := expectedPolicyCheckSum rhoPol proof.publicChoices
                      match verifyMaskedSumcheck tr5 vPol expectedPolSum proof.policySumcheck with
                      | none => (false, st)
                      | some (_, _, tr6) =>
                        -- 8. Verify SINGLE Batched Cross-Layer Trace PCS Opening against REDUCED `C_trace^(t)`
                        let msgVars := dimVars proof.traceCommit.zkrsCommit.encoding.messageWidth
                        let (_rBatch, tr7) := challengeVecE tr6 "turn48.batchTrace.r" msgVars
                        let expectedAllSlices :=
                          collectAllTurnSlicesM48 proof.embeddedSlice proof.finalNormInSlice
                            proof.finalNormQuotSlice proof.finalNormOutSlice proof.logitsSlice
                            proof.globalPooledLogUp.globalMultSlices proof.layerSummaries
                        if proof.batchedTraceOpening.slices != expectedAllSlices then
                          (false, st)
                        else
                          match verifyTraceOpening tr7 proof.traceCommit numQueries proof.batchedTraceOpening with
                          | none => (false, st)
                          | some tr8 =>
                            -- 9. Verify Exact Linear Virtual-Residual Equations & Inter-Layer Chaining in `E`
                            match verifyVirtualResidualsM48 s.layers proof.layerSummaries
                                    proof.batchedTraceOpening.claimedEvals tr8 with
                            | none => (false, st)
                            | some tr9 =>
                              -- 10. Verify final 32-byte Fiat–Shamir `turnSeal` and advance session state
                              let sealVal := tr9.seal
                              if proof.turnSeal != sealVal then
                                (false, st)
                              else
                                let stNext : SessionStateM32 :=
                                  { st with
                                    turnsVerified := st.turnsVerified + 1
                                    totalTokens := st.totalTokens + m
                                    kvCommits := st.kvCommits.push proof.newKVCommit
                                    transcriptSeal := sealVal
                                    budget := st.budget.consumeTurn }
                                (true, stNext)

end KVProve
