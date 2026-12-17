import KVProve.Verifier

/-!
# Zero-Trust Full-Model Multi-Turn Prover (`KVProve/Prover.lean`)

**Round 2 Executable Prover** for Milestone 3b:
- `ProverState`: Alice's stateful prover holding her plaintext `KVCache`, warm pre-built
  `Array ProverKVBlock`s (zero re-encoding / Merkle rebuilding across turns), running
  `SessionState`, and per-session seed for fresh per-turn KV blinding.
- `proveTurn`: executes `runChunk` + `firstLayersChunk`, commits the new KV block with fresh
  blinding rows & column salts, generates full-layer proofs (`proveLayerTurn`), embedding row
  openings, new-KV binding openings, final RMSNorm + `W_head` MatMul proof, and emits
  `(TurnProof, nextProverState, ExactCounters)`.
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Prover State -/

/-- Alice's multi-turn prover state carried across turns. -/
structure ProverState where
  session : SessionState
  kv : KVCache
  warmBlocks : Array ProverKVBlock
  baseSeed : ByteArray
  deriving Inhabited

/-- Initialize a fresh `ProverState` for a session bound to `wc : WeightCommitment`. -/
def ProverState.init (s : Settings) (wc : WeightCommitment)
    (baseSeed : ByteArray := blake2bHash "KVProve/SessSeed" "default-session-seed-v1".toUTF8) :
    ProverState :=
  { session := SessionState.init wc.root
    kv := KVCache.empty s.layers
    warmBlocks := #[]
    baseSeed := baseSeed }

/-! ## 2. Round 2 — End-to-End Prover (`proveTurn`) -/

/-- **Round 2 Prover (`proveTurn`):** Run incremental inference on `turn`, commit the new
    blinded KV block, and generate a complete zero-trust `TurnProof`, updated `ProverState`,
    and `ExactCounters`. Returns `none` if the turn fails well-formedness, range conditions,
    receipt verification, or the requested span-adaptive policy. -/
def proveTurn (s : Settings) (t : Tables) (w : Weights) (pw : ProverWeights)
    (ps : ProverState) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (blindingRows : Nat := 4) (numQueries : Nat := 16) :
    Option (TurnProof × ProverState × ExactCounters) :=
  let st := ps.session
  let tokens := turn.tokens
  let m := tokens.size
  -- Pre-flight checks (matching `turnMatchesPolicy` + optional receipt)
  let receiptOk : Bool :=
    match receipt? with
    | none => true
    | some rcpt =>
      rcpt.turnIndex == st.turnsVerified &&
      verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
  if !(wellFormed s t w && s.experts == 0 && 0 < turn.externalInput.size &&
       st.totalTokens + m ≤ s.positions && (tokens.all fun tok => tok < s.vocabulary) &&
       isValidPartition spans.toList turn.modelOutput.size && receiptOk) then
    none
  else
    -- 1. Execute incremental model chunk
    let embNew := tokens.map fun tok => w.embedding.entry tok
    let (chunkLayers, newBlocks) := firstLayersChunk s t w ps.kv embNew s.layers
    let lastNew := streamAbove embNew chunkLayers
    let chunkFinalNorm := lastNew.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
    let logits := chunkFinalNorm.map fun nm => product nm.out w.head s.vocabulary
    let chunkOk := chunkConditionsHold s chunkLayers chunkFinalNorm m
    let policyOk := spans.toList.all (spanMatchesProvedLogits s.vocabulary logits turn)
    if !(chunkOk && policyOk) then
      none
    else
      -- 2. Commit new KV block with fresh per-turn blinding seed
      let turnSeed := blake2bHash "KVProve/TurnSeed"
        (ps.baseSeed ++ u64ToLEBytes st.turnsVerified.toUInt64)
      let (newCommit, newProverBlk) :=
        commitKVBlock newBlocks st.turnsVerified st.totalTokens s.keyValueWidth
          blindingRows turnSeed
      -- 3. Initialize Fiat-Shamir transcript chained from `st.transcriptSeal`
      let tr0 := (Transcript.init "KVProve.FullTurn.v1")
        |>.absorbBytes "session.weightRoot" pw.commitment.root
        |>.absorbBytes "session.prevSeal" st.transcriptSeal
        |>.absorbBytes "turn.newKVRoot" newCommit.merkleRoot
        |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
      -- 4. Prove embedding row openings against `C_M`
      let (embOpenings, tr1) := Id.run do
        let mut ops : Array WeightRowOpeningProof := #[]
        let mut tr := tr0
        for u in List.range m do
          let tok := tokens.getD u 0
          let rowE := (embNew.entry u).map intToE
          let (op, tr') :=
            proveWeightRowOpening tr pw (weightMatrixIndex s.layers .embedding)
              tok rowE numQueries
          ops := ops.push op
          tr := tr'
        return (ops, tr)
      -- 5. Prove all transformer layers `0 .. s.layers - 1`
      let (layerProofs, tr2) := Id.run do
        let mut lps : Array LayerTurnProof := #[]
        let mut tr := tr1
        for l in List.range s.layers do
          let (lp, tr') :=
            proveLayerTurn s t w pw st ps.kv ps.warmBlocks l
              (chunkLayers.entry l) numQueries tr
          lps := lps.push lp
          tr := tr'
        return (lps, tr)
      -- 6. Prove new KV commitment binding to the proved `(K, V)` rows
      let colVars := kvColVars s.keyValueWidth
      let (rNewKV, tr2a) := challengeVecE tr2 "turn.newKV.r" colVars
      let realRows := s.layers * 2 * m
      let newBlkArr : Array ProverKVBlock := #[newProverBlk]
      let (bindOps, tr3) := Id.run do
        let mut ops : Array FoldedKVOpeningProof := #[]
        let mut tr := tr2a
        for rIdx in List.range realRows do
          let (op, tr') := proveFoldedKVOpening tr newBlkArr #[rIdx] rNewKV numQueries
          ops := ops.push op
          tr := tr'
        return (ops, tr)
      -- 7. Prove Final RMSNorm + `W_head` MatMul Sumcheck against `C_M`
      let (finalNormProof, tr4) := proveRMSNormChunk tr3 lastNew chunkFinalNorm
      let (headProof, tr5) :=
        proveBatchMatMul tr4 pw (weightMatrixIndex s.layers .head)
          (matrixToE finalNormProof.out) (matrixToE logits) numQueries
      let sealVal := tr5.seal
      let proof : TurnProof :=
        { turnIndex := st.turnsVerified
          pastLen := st.totalTokens
          chunkLen := m
          newKVCommit := newCommit
          embedded := embNew
          embOpenings := embOpenings
          layerProofs := layerProofs
          newKVBind := { rowOpenings := bindOps }
          finalNorm := finalNormProof
          logits := logits
          headProof := headProof
          turnSeal := sealVal }
      let newKVBlock : KVCache := { len := m, layers := newBlocks, pastOk := chunkOk }
      let nextKV := KVCache.append ps.kv newKVBlock chunkOk
      let nextSession : SessionState :=
        { st with
          turnsVerified := st.turnsVerified + 1
          totalTokens := st.totalTokens + m
          kvBlocks := st.kvBlocks.push newCommit
          transcriptSeal := sealVal
          budget := st.budget.consumeLeafBatches 1 }
      let nextPS : ProverState :=
        { ps with
          session := nextSession
          kv := nextKV
          warmBlocks := ps.warmBlocks.push newProverBlk }
      let counters := measureTurnProof proof
      some (proof, nextPS, counters)

/-! ## 3. Milestone 3.1b — Optimized Prover (`ProverStateM31`, `proveTurnM31`) -/

/-- Alice's Milestone 3.1b multi-turn prover state holding warm `F`-native compacted LSM blocks. -/
structure ProverStateM31 where
  session : SessionStateM31
  kv : KVCache
  warmBlocks : Array ProverFLeafKVBlock
  baseSeed : ByteArray
  deriving Inhabited

/-- Initialize a fresh Milestone 3.1b `ProverStateM31` bound to `wc : WeightCommitment`. -/
def ProverStateM31.init (s : Settings) (wc : WeightCommitment)
    (baseSeed : ByteArray := blake2bHash "KVProve/SessSeed" "default-m31-session-seed-v1".toUTF8) :
    ProverStateM31 :=
  { session := SessionStateM31.init wc.root
    kv := KVCache.empty s.layers
    warmBlocks := #[]
    baseSeed := baseSeed }

/-- **Milestone 3.1b Prover (`proveTurnM31`):** Run incremental inference on `turn`, commit the new
    level-0 `F`-native 8-byte KV block, prove all layers with RLC-fused MatMuls (4/layer) and
    LSM-compacted past KV openings (`popcount pastTurns` active roots), cascade any equal-level
    LSM merges with verified `KVCompactionMergeProof`s, and emit `(TurnProofM31, nextPS, counters)`. -/
def proveTurnM31 (s : Settings) (t : Tables) (w : Weights) (pw : ProverWeights)
    (ps : ProverStateM31) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (blindingRows : Nat := 4) (numQueries : Nat := 16) :
    Option (TurnProofM31 × ProverStateM31 × ExactCounters) :=
  let st := ps.session
  let tokens := turn.tokens
  let m := tokens.size
  let receiptOk : Bool :=
    match receipt? with
    | none => true
    | some rcpt =>
      rcpt.turnIndex == st.turnsVerified &&
      verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
  if !(wellFormed s t w && s.experts == 0 && 0 < turn.externalInput.size &&
       st.totalTokens + m ≤ s.positions && (tokens.all fun tok => tok < s.vocabulary) &&
       isValidPartition spans.toList turn.modelOutput.size && receiptOk) then
    none
  else
    -- 1. Execute incremental model chunk (identical `IntegerModel.Model` semantics!)
    let embNew := tokens.map fun tok => w.embedding.entry tok
    let (chunkLayers, newBlocks) := firstLayersChunk s t w ps.kv embNew s.layers
    let lastNew := streamAbove embNew chunkLayers
    let chunkFinalNorm := lastNew.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
    let logits := chunkFinalNorm.map fun nm => product nm.out w.head s.vocabulary
    let chunkOk := chunkConditionsHold s chunkLayers chunkFinalNorm m
    let policyOk := spans.toList.all (spanMatchesProvedLogits s.vocabulary logits turn)
    if !(chunkOk && policyOk) then
      none
    else
      -- 2. Commit new level-0 `F`-native 8-byte KV block
      let turnSeed := blake2bHash "KVProve/TurnSeed"
        (ps.baseSeed ++ u64ToLEBytes st.turnsVerified.toUInt64)
      let (newLSMBlk, newProverBlk) :=
        commitFLeafKVBlock newBlocks st.turnsVerified st.totalTokens s.keyValueWidth
          blindingRows turnSeed
      -- 3. Initialize Fiat-Shamir transcript chained from `st.transcriptSeal`
      let tr0 := (Transcript.init "KVProve.FullTurn.M31.v1")
        |>.absorbBytes "session.weightRoot" pw.commitment.root
        |>.absorbBytes "session.prevSeal" st.transcriptSeal
        |>.absorbBytes "turn.newKVRoot" newLSMBlk.commitment.merkleRoot
        |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
      -- 4. Prove embedding row openings against `C_M`
      let (embOpenings, tr1) := Id.run do
        let mut ops : Array WeightRowOpeningProof := #[]
        let mut tr := tr0
        for u in List.range m do
          let tok := tokens.getD u 0
          let rowE := (embNew.entry u).map intToE
          let (op, tr') :=
            proveWeightRowOpening tr pw (weightMatrixIndex s.layers .embedding)
              tok rowE numQueries
          ops := ops.push op
          tr := tr'
        return (ops, tr)
      -- 5. Prove all transformer layers with RLC-fused MatMuls + `F`-native LSM KV openings
      let (layerProofs, tr2) := Id.run do
        let mut lps : Array LayerTurnProofM31 := #[]
        let mut tr := tr1
        for l in List.range s.layers do
          let (lp, tr') :=
            proveLayerTurnM31 s t w pw st.totalTokens ps.kv ps.warmBlocks l
              (chunkLayers.entry l) numQueries tr
          lps := lps.push lp
          tr := tr'
        return (lps, tr)
      -- 6. Prove new level-0 `F`-native KV commitment binds to proved `(K, V)` rows
      let colVars := kvColVars s.keyValueWidth
      let (rNewKV, tr2a) := challengeVecE tr2 "turn.newKV.r" colVars
      let realRows := s.layers * 2 * m
      let newBlkArr : Array ProverFLeafKVBlock := #[newProverBlk]
      let (bindOps, tr3) := Id.run do
        let mut ops : Array FLeafFoldedKVOpeningProof := #[]
        let mut tr := tr2a
        for rIdx in List.range realRows do
          let (op, tr') := proveFLeafFoldedKVOpening tr newBlkArr #[rIdx] rNewKV numQueries
          ops := ops.push op
          tr := tr'
        return (ops, tr)
      -- 6b. Append & compact KV state via binary LSM merges (emitting `KVCompactionMergeProof`s)
      let (nextWarmBlocks, nextKVState, mergeProofs, tr3b) :=
        appendAndCompactKV tr3 ps.warmBlocks st.kvState newProverBlk
          blindingRows numQueries ps.baseSeed
      -- 7. Prove Final RMSNorm + `W_head` MatMul Sumcheck against `C_M`
      let (finalNormProof, tr4) := proveRMSNormChunk tr3b lastNew chunkFinalNorm
      let (headProof, tr5) :=
        proveBatchMatMul tr4 pw (weightMatrixIndex s.layers .head)
          (matrixToE finalNormProof.out) (matrixToE logits) numQueries
      let sealVal := tr5.seal
      let proof : TurnProofM31 :=
        { turnIndex := st.turnsVerified
          pastLen := st.totalTokens
          chunkLen := m
          newKVBlock := newLSMBlk
          embedded := embNew
          embOpenings := embOpenings
          layerProofs := layerProofs
          newKVBind := { rowOpenings := bindOps }
          compactionMerges := mergeProofs
          finalNorm := finalNormProof
          logits := logits
          headProof := headProof
          turnSeal := sealVal }
      let newKVBlock : KVCache := { len := m, layers := newBlocks, pastOk := chunkOk }
      let nextKV := KVCache.append ps.kv newKVBlock chunkOk
      let nextSession : SessionStateM31 :=
        { st with
          turnsVerified := st.turnsVerified + 1
          totalTokens := st.totalTokens + m
          kvState := nextKVState
          transcriptSeal := sealVal
          budget := st.budget.consumeLeafBatches 1 }
      let nextPS : ProverStateM31 :=
        { ps with
          session := nextSession
          kv := nextKV
          warmBlocks := nextWarmBlocks }
      let counters := measureTurnProofM31 proof
      some (proof, nextPS, counters)

end KVProve
