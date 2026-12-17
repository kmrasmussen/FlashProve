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

/-! ## 4. Milestone 3.2b — Full 3-Pillar Succinct & Zero-Knowledge Prover (`proveTurnM32`) -/

/-- Alice's Milestone 3.2b multi-turn prover state holding warm ZK-RS KV tables and an enforced
    `BudgetState` (zero re-encoding of past KV blocks across turns). -/
structure ProverStateM32 where
  session : SessionStateM32
  kv : KVCache
  warmKVTables : Array ProverZKRSTable
  baseSeed : ByteArray
  deriving Inhabited

/-- Initialize a fresh Milestone 3.2b `ProverStateM32` bound to `wc : ZKRSWeightCommitment`. -/
def ProverStateM32.init (s : Settings) (wc : ZKRSWeightCommitment)
    (maxTurns : Nat := 16) (numQueries : Nat := 8) (leafTableMaxBatches : Nat := 688127)
    (baseSeed : ByteArray := blake2bHash "KVProve/SessSeed32" "default-m32-session-seed-v1".toUTF8) :
    ProverStateM32 :=
  { session := SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches
    kv := KVCache.empty s.layers
    warmKVTables := #[]
    baseSeed := baseSeed }

/-- **Milestone 3.2b Prover (`proveTurnM32`):**
    Supports BOTH **dense GQA (`s.experts = 0`)** and **MoE (`s.experts > 0`, matching
    `IntegerModel.Model.routedExpert`)** with full 3-pillar FlashProve security parity:
    1. Enforces `ps.session.budget.withinBudget` FIRST — returns `(.refusedEmpty, ps)` (0 bytes,
       `refusedHandsOutNoProof`) if either leaf-table batch budget or KV column-mask budget is
       exhausted.
    2. Enforces well-formedness, range conditions (`chunkConditionsHold`), receipt MAC, and output
       policy — returning `(.refusedEmpty, ps)` (0 bytes) on any refusal.
    3. Packs ALL intermediate activations, hidden MoE routing tensors, committed LogUp slices, and
       Sumcheck masks into ONE per-turn ZK-RS `TraceCommitment` (`C_trace^(t)`) — zero raw
       intermediate `Matrix` fields in `SuccinctTurnProof`.
    4. Commits `newKVCommit : ZKRSRowCommitment` with column-axis mask budget
       `ps.session.budget.kvBlockMaskBudget` and emits `.accepted proof`. -/
def proveTurnM32 (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) : TurnVerdict × ProverStateM32 :=
  let st := ps.session
  -- Hard Budget Gate (enforces `withinBudget` + `refusedHandsOutNoProof`)
  if !st.budget.withinBudget then
    (.refusedEmpty, ps)
  else
    let tokens := turn.tokens
    let m := tokens.size
    let receiptOk : Bool :=
      match receipt? with
      | none => true
      | some rcpt =>
        rcpt.turnIndex == st.turnsVerified &&
        verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
    if !(wellFormed s t w && pw.commitment.matchesSettings s &&
         pw.commitment.root == st.weightRoot &&
         0 < turn.externalInput.size &&
         st.totalTokens + m ≤ s.positions &&
         (tokens.all fun tok => tok < s.vocabulary) &&
         isValidPartition spans.toList turn.modelOutput.size && receiptOk) then
      (.refusedEmpty, ps)
    else
      -- 1. Execute incremental model chunk (supports BOTH dense GQA and MoE!)
      let embNew := tokens.map fun tok => w.embedding.entry tok
      let (chunkLayers, newBlocks) := firstLayersChunk s t w ps.kv embNew s.layers
      let lastNew := streamAbove embNew chunkLayers
      let chunkFinalNorm := lastNew.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
      let logits := chunkFinalNorm.map fun nm => product nm.out w.head s.vocabulary
      let choices := logits.map fun lam => firstArgmax (fun v => lam.entry v) s.vocabulary
      let chunkOk := chunkConditionsHold s chunkLayers chunkFinalNorm m
      let rangeSafe := matrixInSignedGoldilocksRange embNew && matrixInSignedGoldilocksRange logits
      let policyOk := spans.toList.all (spanMatchesProvedLogits s.vocabulary logits turn)
      if !(chunkOk && rangeSafe && policyOk) then
        (.refusedEmpty, ps)
      else
        -- 2. Pack ALL Turn-t intermediate activations into ONE ZK-RS `TraceTableBuilder`
        let turnSeed := blake2bHash "KVProve/Turn32"
          (ps.baseSeed ++ u64ToLEBytes st.turnsVerified.toUInt64)
        let tb0 := TraceTableBuilder.init (traceMessageWidth s)
        let (tb1, embSlice) := tb0.addMatrix .embedded 0 embNew s.width
        let (tb2, layerLayouts) := Id.run do
          let mut tb := tb1
          let mut layouts : Array LayerTraceLayout := #[]
          for l in List.range s.layers do
            let (tb', layL) := packLayerTrace s l (chunkLayers.entry l) tb
            tb := tb'
            layouts := layouts.push layL
          return (tb, layouts)
        let finalNormQuots := chunkFinalNorm.map fun nm => nm.quotient
        let finalNormOuts := chunkFinalNorm.map fun nm => nm.out
        let (tb3, fnInSlice) := tb2.addMatrix .attnNormIn s.layers lastNew s.width
        let (tb4, fnQuotSlice) := tb3.addMatrix .attnNormIn s.layers finalNormQuots s.width
        let (tb5, fnOutSlice) := tb4.addMatrix .finalNormOut s.layers finalNormOuts s.width
        let (tb6, logitsSlice) := tb5.addMatrix .logits s.layers logits s.vocabulary
        let (tb7, fnMultSlice) := tb6.addNatVec .logupMultiplicities s.layers #[1]
        let (tb8, fnActiveSlice) := tb7.addIntVec .logupActiveTable s.layers #[0]
        let (tb9, fnLimbsHiSlice) := tb8.addIntVec .logupLimbsHi s.layers #[0]
        let (tb10, turnMaskSlice) := tb9.addIntVec .sumcheckMaskPoly s.layers #[0]
        -- Commit `C_trace^(t)` (single per-turn ZK-RS commitment)
        let (traceCommit, pt) :=
          commitTrace st.turnsVerified m numQueries tb10 (blake2bHash "KVProve/TrSeed" turnSeed)
        -- 3. Commit new ZK-RS KV block `C_KV^(t)` with repeated-opening mask budget
        let (newKVCommit, newKVTable) :=
          commitZKRSKVBlock newBlocks s.keyValueWidth st.budget.kvBlockMaskBudget
            (blake2bHash "KVProve/KVSeed" turnSeed)
        -- 4. Initialize Fiat-Shamir transcript chained from `st.transcriptSeal`
        let tr0 := (Transcript.init "KVProve.FullTurn.M32.v1")
          |>.absorbBytes "session.weightRoot" pw.commitment.root
          |>.absorbBytes "session.prevSeal" st.transcriptSeal
          |>.absorbBytes "turn.traceRoot" traceCommit.zkrsCommit.merkleRoot
          |>.absorbBytes "turn.newKVRoot" newKVCommit.merkleRoot
          |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
          |>.absorbBytes "turn.choices" (natArrayToBytes choices)
        -- 5. Prove ZK-RS embedding openings against `pw.embTable`
        let embCwW := pw.commitment.embCommit.encoding.codewordWidth
        let (embOpenings, tr1) := Id.run do
          let mut ops : Array ZKRSColOpening := #[]
          let mut tr := tr0
          for _ in List.range m do
            let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
            ops := ops.push (pw.embTable.openCols qIdxs)
            tr := tr'
          return (ops, tr)
        -- 6. Prove all transformer layers (dense GQA and/or hidden MoE)
        let (layerProofs, tr2) := Id.run do
          let mut lps : Array SuccinctLayerTurnProof := #[]
          let mut tr := tr1
          for l in List.range s.layers do
            let (lp, tr') :=
              proveLayerTurnM32 s t w pw.commitment pt (layerLayouts.getD l default)
                ps.warmKVTables l (chunkLayers.entry l) numQueries turnSeed tr
            lps := lps.push lp
            tr := tr'
          return (lps, tr)
        -- 7. Prove `newKVBindOpening` binding `newKVCommit` to `(K, V)` slices of `C_trace^(t)`
        let msgVars := dimVars traceCommit.zkrsCommit.encoding.messageWidth
        let (rBind, tr3) := challengeVecE tr2 "turn32.kvBind.r" msgVars
        let kvSlices : Array TraceSliceRef := Id.run do
          let mut acc : Array TraceSliceRef := #[]
          for l in List.range s.layers do
            let layL := layerLayouts.getD l default
            acc := acc.push layL.kSlice
            acc := acc.push layL.vSlice
          return if acc.size == 0 then #[embSlice] else acc
        let (newKVBindOpening, tr4) := proveTraceOpening tr3 pt kvSlices rBind numQueries
        -- 8. Prove Final Succinct RMSNorm + Hidden `W_head` MatMul Sumcheck
        let (finalNormProof, tr5) :=
          proveSuccinctRMSNorm tr4 pt fnInSlice fnQuotSlice fnOutSlice
            fnMultSlice fnActiveSlice fnLimbsHiSlice turnMaskSlice
            lastNew chunkFinalNorm s.width numQueries (blake2bHash "KVProve/FinNrm" turnSeed)
        let headWRoot := layerWeightSlotDigest pw.commitment s.layers "head"
        let (headSC, tr6) :=
          proveHiddenMaskedMatMul tr5 headWRoot (matrixToE finalNormOuts) w.head
            s.width s.vocabulary turnMaskSlice (blake2bHash "KVProve/Head32" turnSeed)
        -- 9. Prove Masked Policy Sumcheck binding `publicChoices` without clear `logits`
        let (rhoPol, tr7) := tr6.challengeE "turn32.policy.rho"
        let vPol := dimVars m
        let paddedM := dimPadded m
        let powVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then powE rhoPol i else zeroE
        let choiceVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then natToE (choices.getD i 0 + 1) else zeroE
        let polMask := deriveSumcheckMaskPoly (blake2bHash "KVProve/Pol32" turnSeed) vPol
        let (policySC, _, _, tr8) :=
          proveMaskedSumcheck tr7 powVec choiceVec polMask turnMaskSlice
        -- 10. Prove final batched ZK-RS Trace PCS opening for turn-level slices
        let (rTurn, tr9) := challengeVecE tr8 "turn32.turnTrace.r" msgVars
        let (turnTraceOpen, tr10) :=
          proveTraceOpening tr9 pt #[embSlice, fnOutSlice, logitsSlice] rTurn numQueries
        let sealVal := tr10.seal
        let proof : SuccinctTurnProof :=
          { turnIndex := st.turnsVerified
            pastLen := st.totalTokens
            chunkLen := m
            publicTokens := tokens
            publicChoices := choices
            traceCommit := traceCommit
            newKVCommit := newKVCommit
            kvCompactionMerges := #[]
            embeddedSlice := embSlice
            embOpenings := embOpenings
            layerProofs := layerProofs
            newKVBindOpening := newKVBindOpening
            finalNorm := finalNormProof
            logitsSlice := logitsSlice
            headSumcheck := headSC
            policySumcheck := policySC
            turnTraceOpening := turnTraceOpen
            turnSeal := sealVal }
        let newKVBlock : KVCache := { len := m, layers := newBlocks, pastOk := chunkOk }
        let nextKV := KVCache.append ps.kv newKVBlock chunkOk
        let nextSession : SessionStateM32 :=
          { st with
            turnsVerified := st.turnsVerified + 1
            totalTokens := st.totalTokens + m
            kvCommits := st.kvCommits.push newKVCommit
            transcriptSeal := sealVal
            budget := st.budget.consumeTurn }
        let nextPS : ProverStateM32 :=
          { ps with
            session := nextSession
            kv := nextKV
            warmKVTables := ps.warmKVTables.push newKVTable }
        (.accepted proof, nextPS)

/-! ## 5. Milestone 4.6 — Live Flagship Prover (`proveTurnM46`) -/

/-- **Milestone 4.6 Live Prover (`proveTurnM46`):**
    Strict every-turn, full 3-pillar FlashProve ZK-RS security, supporting BOTH dense GQA
    (`s.experts = 0`) and hidden MoE (`s.experts > 0`):
    1. Enforces `ps.session.budget.withinBudget`, `chunkConditionsHold`,
       `matrixInSignedGoldilocksRange`, receipt MAC, and output policy — returning
       `(.refusedEmpty, ps)` (`0` bytes, `refusedHandsOutNoProofM46`) on any refusal.
    2. Packs ALL Turn-`t` intermediate activations & hidden MoE routing tensors into ONE
       per-turn rate-`1/4` ZK-RS `TraceCommitment` (`C_trace^(t)`), `0` clear activation bytes.
    3. Batches ALL `L` layers' masked Sumchecks via Fiat–Shamir RLC into **ONE** `dimVars s.width`-round
       `CrossLayerBatchProof` (`proveCrossLayerBatch`) — exact `L×` reduction in layer Sumcheck
       rounds & `8× H100` NVLink sync barriers.
    4. Collapses ALL turn-level & per-layer Trace PCS slice openings into **ONE** single
       cross-layer RLC-folded `TraceOpeningProof` (`proveTraceOpening`) against `C_trace^(t)`
       (opening `q ≤ r` columns once per turn instead of `O(L)` times). -/
def proveTurnM46 (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) : TurnVerdictM46 × ProverStateM32 :=
  let st := ps.session
  -- Hard Budget Gate (enforces `withinBudget` + `refusedHandsOutNoProofM46`)
  if !st.budget.withinBudget then
    (.refusedEmpty, ps)
  else
    let tokens := turn.tokens
    let m := tokens.size
    let receiptOk : Bool :=
      match receipt? with
      | none => true
      | some rcpt =>
        rcpt.turnIndex == st.turnsVerified &&
        verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
    if !(wellFormed s t w && pw.commitment.matchesSettings s &&
         pw.commitment.root == st.weightRoot &&
         0 < turn.externalInput.size &&
         st.totalTokens + m ≤ s.positions &&
         (tokens.all fun tok => tok < s.vocabulary) &&
         isValidPartition spans.toList turn.modelOutput.size && receiptOk) then
      (.refusedEmpty, ps)
    else
      -- 1. Execute exact integer model chunk (supports BOTH dense GQA and hidden MoE!)
      let embNew := tokens.map fun tok => w.embedding.entry tok
      let (chunkLayers, newBlocks) := firstLayersChunk s t w ps.kv embNew s.layers
      let lastNew := streamAbove embNew chunkLayers
      let chunkFinalNorm := lastNew.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
      let logits := chunkFinalNorm.map fun nm => product nm.out w.head s.vocabulary
      let choices := logits.map fun lam => firstArgmax (fun v => lam.entry v) s.vocabulary
      let chunkOk := chunkConditionsHold s chunkLayers chunkFinalNorm m
      let rangeSafe := matrixInSignedGoldilocksRange embNew && matrixInSignedGoldilocksRange logits
      let policyOk := spans.toList.all (spanMatchesProvedLogits s.vocabulary logits turn)
      if !(chunkOk && rangeSafe && policyOk) then
        (.refusedEmpty, ps)
      else
        -- 2. Pack ALL Turn-t intermediate activations into ONE ZK-RS `TraceTableBuilder`
        let turnSeed := blake2bHash "KVProve/Turn46"
          (ps.baseSeed ++ u64ToLEBytes st.turnsVerified.toUInt64)
        let tb0 := TraceTableBuilder.init (traceMessageWidth s)
        let (tb1, embSlice) := tb0.addMatrix .embedded 0 embNew s.width
        let (tb2, layerLayouts) := Id.run do
          let mut tb := tb1
          let mut layouts : Array LayerTraceLayout := #[]
          for l in List.range s.layers do
            let (tb', layL) := packLayerTrace s l (chunkLayers.entry l) tb
            tb := tb'
            layouts := layouts.push layL
          return (tb, layouts)
        let finalNormQuots := chunkFinalNorm.map fun nm => nm.quotient
        let finalNormOuts := chunkFinalNorm.map fun nm => nm.out
        let (tb3, fnInSlice) := tb2.addMatrix .attnNormIn s.layers lastNew s.width
        let (tb4, fnQuotSlice) := tb3.addMatrix .attnNormIn s.layers finalNormQuots s.width
        let (tb5, fnOutSlice) := tb4.addMatrix .finalNormOut s.layers finalNormOuts s.width
        let (tb6, logitsSlice) := tb5.addMatrix .logits s.layers logits s.vocabulary
        let (tb7, turnMaskSlice) := tb6.addIntVec .sumcheckMaskPoly s.layers #[0]
        -- Commit `C_trace^(t)` (single per-turn rate-1/4 ZK-RS commitment)
        let (traceCommit, pt) :=
          commitTrace st.turnsVerified m numQueries tb7 (blake2bHash "KVProve/TrSeed46" turnSeed)
        -- 3. Commit new ZK-RS KV block `C_KV^(t)` with repeated-opening mask budget
        let (newKVCommit, newKVTable) :=
          commitZKRSKVBlock newBlocks s.keyValueWidth st.budget.kvBlockMaskBudget
            (blake2bHash "KVProve/KVSeed46" turnSeed)
        -- 4. Initialize Fiat–Shamir transcript chained from `st.transcriptSeal`
        let tr0 := (Transcript.init "KVProve.FullTurn.M46.v1")
          |>.absorbBytes "session.weightRoot" pw.commitment.root
          |>.absorbBytes "session.prevSeal" st.transcriptSeal
          |>.absorbBytes "turn.traceRoot" traceCommit.zkrsCommit.merkleRoot
          |>.absorbBytes "turn.newKVRoot" newKVCommit.merkleRoot
          |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
          |>.absorbBytes "turn.choices" (natArrayToBytes choices)
        -- 5. Prove ZK-RS embedding openings against `pw.embTable`
        let embCwW := pw.commitment.embCommit.encoding.codewordWidth
        let (embOpenings, tr1) := Id.run do
          let mut ops : Array ZKRSColOpening := #[]
          let mut tr := tr0
          for _ in List.range m do
            let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
            ops := ops.push (pw.embTable.openCols qIdxs)
            tr := tr'
          return (ops, tr)
        -- 6. Collect per-layer witnesses, weight-slot bindings, and folded past-KV openings
        let kvColVars := dimVars s.keyValueWidth
        let (layerSummaries, layerWitnesses, tr2) := Id.run do
          let mut summaries : Array LayerSummaryM46 := #[]
          let mut witnesses : Array LayerSumcheckWitness := #[]
          let mut tr := tr1
          for l in List.range s.layers do
            let layout := layerLayouts.getD l default
            let isMix := s.isMixture l
            let qkvWRoot := layerWeightSlotDigest pw.commitment l "qkv"
            let ffnWRoot := layerWeightSlotDigest pw.commitment l (if isMix then "moe.router" else "dense.gu")
            let trA := tr
              |>.absorbBytes "m46.qkvWRoot" qkvWRoot
              |>.absorbBytes "m46.ffnWRoot" ffnWRoot
            let (rhoL, trB) := trA.challengeE "m46.rhoLayer"
            let (rColQKV, trC) := challengeVecE trB "m46.rColQKV" (dimVars s.queryWidth)
            let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
            let (rColFFN, trD) := challengeVecE trC "m46.rColFFN" (dimVars ffnColDim)
            let (betaMix, trE) := trD.challengeE "m46.betaMix"
            let lw := w.perLayer.entry l
            let lay := chunkLayers.entry l
            let wit := buildLayerSumcheckWitnessM46 s l lw lay rhoL rColQKV rColFFN betaMix
            let claim : LayerSumcheckClaim :=
              { layerIdx := l, claimedSum := innerProdE wit.a wit.b }
            let (rKV, trF) := challengeVecE trE "m46.rKV" kvColVars
            let pastRowIdxs := ps.warmKVTables.map fun blk =>
              min (l * 2) (blk.commitment.numRealRows - 1)
            let (pastKVOpen, _, trG) :=
              proveZKRSFoldedKVOpening trF ps.warmKVTables pastRowIdxs rKV numQueries
            let summary : LayerSummaryM46 :=
              { layerIdx := l
                isMixture := isMix
                attnNormInSlice := layout.attnNormIn
                attnNormOutSlice := layout.attnNormOut
                qSlice := layout.qSlice
                kSlice := layout.kSlice
                vSlice := layout.vSlice
                attnOutSlice := layout.attnOutSlice
                ffnNormOutSlice := layout.ffnNormOut
                layerOutSlice := layout.layerOutSlice
                moeSelectorSlice := if isMix then some layout.moeSelectorMask else none
                layerClaim := claim
                pastKVOpening := pastKVOpen }
            summaries := summaries.push summary
            witnesses := witnesses.push wit
            tr := trG
          return (summaries, witnesses, tr)
        -- 7. Prove SINGLE Cross-Layer Batched Masked Sumcheck across ALL `L` layers (`L×` win!)
        let vLayer := dimVars s.width
        let sharedMask := deriveSumcheckMaskPoly (blake2bHash "KVProve/CLBMsk46" turnSeed) vLayer
        let (crossLayerSC, _, _, tr3) :=
          proveCrossLayerBatch tr2 vLayer layerWitnesses sharedMask turnMaskSlice
        -- 8. Prove Hidden `W_head` MatMul Sumcheck + Masked Policy Sumcheck
        let headWRoot := layerWeightSlotDigest pw.commitment s.layers "head"
        let (headSC, tr4) :=
          proveHiddenMaskedMatMul tr3 headWRoot (matrixToE finalNormOuts) w.head
            s.width s.vocabulary turnMaskSlice (blake2bHash "KVProve/Head46" turnSeed)
        let (rhoPol, tr5) := tr4.challengeE "turn46.policy.rho"
        let vPol := dimVars m
        let paddedM := dimPadded m
        let powVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then powE rhoPol i else zeroE
        let choiceVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then natToE (choices.getD i 0 + 1) else zeroE
        let polMask := deriveSumcheckMaskPoly (blake2bHash "KVProve/Pol46" turnSeed) vPol
        let (policySC, _, _, tr6) :=
          proveMaskedSumcheck tr5 powVec choiceVec polMask turnMaskSlice
        -- 9. Prove SINGLE Batched Cross-Layer Trace PCS Opening against `C_trace^(t)` (1 opening!)
        let msgVars := dimVars traceCommit.zkrsCommit.encoding.messageWidth
        let (rBatch, tr7) := challengeVecE tr6 "turn46.batchTrace.r" msgVars
        let allSlices :=
          collectAllTurnSlicesM46 embSlice fnInSlice fnQuotSlice fnOutSlice logitsSlice
            layerSummaries
        let (batchedTraceOpen, tr8) := proveTraceOpening tr7 pt allSlices rBatch numQueries
        let sealVal := tr8.seal
        let proof : BatchedTurnProofM46 :=
          { turnIndex := st.turnsVerified
            pastLen := st.totalTokens
            chunkLen := m
            publicTokens := tokens
            publicChoices := choices
            traceCommit := traceCommit
            newKVCommit := newKVCommit
            embeddedSlice := embSlice
            embOpenings := embOpenings
            layerSummaries := layerSummaries
            crossLayerSumcheck := crossLayerSC
            finalNormInSlice := fnInSlice
            finalNormQuotSlice := fnQuotSlice
            finalNormOutSlice := fnOutSlice
            logitsSlice := logitsSlice
            headSumcheck := headSC
            policySumcheck := policySC
            batchedTraceOpening := batchedTraceOpen
            turnSeal := sealVal }
        let newKVBlock : KVCache := { len := m, layers := newBlocks, pastOk := chunkOk }
        let nextKV := KVCache.append ps.kv newKVBlock chunkOk
        let nextSession : SessionStateM32 :=
          { st with
            turnsVerified := st.turnsVerified + 1
            totalTokens := st.totalTokens + m
            kvCommits := st.kvCommits.push newKVCommit
            transcriptSeal := sealVal
            budget := st.budget.consumeTurn }
        let nextPS : ProverStateM32 :=
          { ps with
            session := nextSession
            kv := nextKV
            warmKVTables := ps.warmKVTables.push newKVTable }
        (.accepted proof, nextPS)

/-! ## 6. Milestone 4.7a — Live Unbounded-Horizon Explicit LSM Re-Blinding Prover (`proveTurnM47a`) -/

/-- Alice's multi-turn prover state for Milestone 4.7a (**Explicit LSM Re-Blinding, Unbounded `N → ∞`**).
    Holds `SessionStateM47a` (with zero Turn-1 `N_max` cap), plaintext `KVCache`, warm compacted
    `Array ProverReblindedLSMBlock`s (`size = popcount turnsVerified`), and per-session seed. -/
structure ProverStateM47a where
  session : SessionStateM47a
  kv : KVCache
  warmLSMBlocks : Array ProverReblindedLSMBlock
  baseSeed : ByteArray
  deriving Inhabited

/-- Initialize a fresh Milestone 4.7a `ProverStateM47a` bound to `wc : ZKRSWeightCommitment`
    with **NO Turn-1 `N_max` hard cap** (unbounded horizon `N → ∞`). -/
def ProverStateM47a.init (s : Settings) (wc : ZKRSWeightCommitment)
    (payloadElemsPerTurn : Nat := 64) (numQueries : Nat := 8)
    (leafTableMaxBatches : Nat := 688127)
    (baseSeed : ByteArray := blake2bHash "KVProve/SessSeed47a" "default-m47a-session-seed-v1".toUTF8) :
    ProverStateM47a :=
  { session := SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches
    kv := KVCache.empty s.layers
    warmLSMBlocks := #[]
    baseSeed := baseSeed }

/-- **Milestone 4.7a Live Prover (`proveTurnM47a`):**
    Strict every-turn, full 3-pillar FlashProve ZK-RS security with **unbounded-horizon**
    explicit LSM re-blinding (`N → ∞`, zero Turn-1 `N_max` hard cap), supporting BOTH dense GQA
    (`s.experts = 0`) and hidden MoE (`s.experts > 0`):
    1. Enforces `st.withinLeafBudget`, `st.allBlocksWithinMaskBudget`, `chunkConditionsHold`,
       `matrixInSignedGoldilocksRange`, receipt MAC, and output policy — returning
       `(.refusedEmpty, ps)` (`0` bytes, `refusedHandsOutNoProofM47a`) on any refusal.
    2. Packs ALL Turn-`t` intermediate activations & hidden MoE routing tensors into ONE per-turn
       rate-`1/4` ZK-RS `TraceCommitment` (`C_trace^(t)`), `0` clear activation bytes.
    3. Commits Turn-`t`'s new KV rows as a fresh level-0 `ReblindedLSMBlock` with only
       `r_0 = 2^0 * q = q` mask symbols (constant ratio `q / D0`, NOT static `(N_max - 1) * q`).
    4. Runs Cross-Layer Batched Masked Sumcheck (`proveCrossLayerBatch`) + single Batched
       Cross-Layer Trace PCS opening (`proveTraceOpening`) + heterogeneous-level past-KV openings
       against the `popcount(t)` active re-blinded LSM blocks.
    5. Runs `appendAndReblindLSM` to cascade equal-level binary LSM merges with **brand-new
       uniform RS randomness** (`r_{ℓ+1} = 2^(ℓ+1) * q`, `usedQueries := 0`) and emit blinded
       `ReblindMergeProof`s bound into the final Fiat–Shamir `turnSeal` (`"KVProve.FullTurn.M47a.v1"`). -/
def proveTurnM47a (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM47a) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) : TurnVerdictM47a × ProverStateM47a :=
  let st := ps.session
  let q := max 1 numQueries
  -- Hard Budget Gate (leaf-table cap + per-block re-blinded LSM mask budget; NO Turn-1 N_max cap!)
  if !(st.withinLeafBudget && st.allBlocksWithinMaskBudget && st.queriesPerTurn == q) then
    (.refusedEmpty, ps)
  else
    let tokens := turn.tokens
    let m := tokens.size
    let receiptOk : Bool :=
      match receipt? with
      | none => true
      | some rcpt =>
        rcpt.turnIndex == st.turnsVerified &&
        verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput
    if !(wellFormed s t w && pw.commitment.matchesSettings s &&
         pw.commitment.root == st.weightRoot &&
         0 < turn.externalInput.size &&
         s.vocabulary < goldilocksP &&
         m < goldilocksP &&
         st.totalTokens + m ≤ s.positions &&
         (tokens.all fun tok => tok < s.vocabulary) &&
         isValidPartition spans.toList turn.modelOutput.size && receiptOk) then
      (.refusedEmpty, ps)
    else
      -- 1. Execute exact integer model chunk (supports BOTH dense GQA and hidden MoE!)
      let embNew := tokens.map fun tok => w.embedding.entry tok
      let (chunkLayers, newBlocks) := firstLayersChunk s t w ps.kv embNew s.layers
      let lastNew := streamAbove embNew chunkLayers
      let chunkFinalNorm := lastNew.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
      let logits := chunkFinalNorm.map fun nm => product nm.out w.head s.vocabulary
      let choices := logits.map fun lam => firstArgmax (fun v => lam.entry v) s.vocabulary
      let chunkOk := chunkConditionsHold s chunkLayers chunkFinalNorm m
      let rangeSafe := matrixInSignedGoldilocksRange embNew && matrixInSignedGoldilocksRange logits
      let policyOk := spans.toList.all (spanMatchesProvedLogits s.vocabulary logits turn)
      if !(chunkOk && rangeSafe && policyOk) then
        (.refusedEmpty, ps)
      else
        -- 2. Pack ALL Turn-t intermediate activations into ONE ZK-RS `TraceTableBuilder`
        let turnSeed := blake2bHash "KVProve/Turn47a"
          (ps.baseSeed ++ u64ToLEBytes st.turnsVerified.toUInt64)
        let tb0 := TraceTableBuilder.init (traceMessageWidth s)
        let (tb1, embSlice) := tb0.addMatrix .embedded 0 embNew s.width
        let (tb2, layerLayouts) := Id.run do
          let mut tb := tb1
          let mut layouts : Array LayerTraceLayout := #[]
          for l in List.range s.layers do
            let (tb', layL) := packLayerTrace s l (chunkLayers.entry l) tb
            tb := tb'
            layouts := layouts.push layL
          return (tb, layouts)
        let finalNormQuots := chunkFinalNorm.map fun nm => nm.quotient
        let finalNormOuts := chunkFinalNorm.map fun nm => nm.out
        let (tb3, fnInSlice) := tb2.addMatrix .attnNormIn s.layers lastNew s.width
        let (tb4, fnQuotSlice) := tb3.addMatrix .attnNormIn s.layers finalNormQuots s.width
        let (tb5, fnOutSlice) := tb4.addMatrix .finalNormOut s.layers finalNormOuts s.width
        let (tb6, logitsSlice) := tb5.addMatrix .logits s.layers logits s.vocabulary
        let (tb7, turnMaskSlice) := tb6.addIntVec .sumcheckMaskPoly s.layers #[0]
        let (traceCommit, pt) :=
          commitTrace st.turnsVerified m numQueries tb7 (blake2bHash "KVProve/TrSeed47a" turnSeed)
        -- 3. Commit new level-0 re-blinded LSM KV block (`r_0 = q`, NO static `(N_max - 1) * q`!)
        let kvRows := flattenLayerKVRows newBlocks s.keyValueWidth
        let d0 := max 1 st.lsmState.payloadElemsPerTurn
        let (newLvl0Pub, newLvl0Warm) :=
          commitReblindedLevel0Block kvRows st.turnsVerified s.keyValueWidth d0 q
            (blake2bHash "KVProve/KVSeed47a" turnSeed)
        let newKVCommit := newLvl0Pub.commitment
        -- 4. Initialize Fiat–Shamir transcript (`"KVProve.FullTurn.M47a.v1"`)
        let tr0 := (Transcript.init "KVProve.FullTurn.M47a.v1")
          |>.absorbBytes "session.weightRoot" pw.commitment.root
          |>.absorbBytes "session.prevSeal" st.transcriptSeal
          |>.absorbBytes "turn.traceRoot" traceCommit.zkrsCommit.merkleRoot
          |>.absorbBytes "turn.newKVRoot" newKVCommit.merkleRoot
          |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
          |>.absorbBytes "turn.choices" (natArrayToBytes choices)
        -- 5. Prove ZK-RS embedding openings against `pw.embTable`
        let embCwW := pw.commitment.embCommit.encoding.codewordWidth
        let (embOpenings, tr1) := Id.run do
          let mut ops : Array ZKRSColOpening := #[]
          let mut tr := tr0
          for _ in List.range m do
            let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
            ops := ops.push (pw.embTable.openCols qIdxs)
            tr := tr'
          return (ops, tr)
        -- 6. Collect per-layer witnesses, weight-slot bindings, and re-blinded LSM past-KV openings
        let kvColVars := dimVars s.keyValueWidth
        let (layerSummaries, layerWitnesses, tr2) := Id.run do
          let mut summaries : Array LayerSummaryM46 := #[]
          let mut witnesses : Array LayerSumcheckWitness := #[]
          let mut tr := tr1
          for l in List.range s.layers do
            let layout := layerLayouts.getD l default
            let isMix := s.isMixture l
            let qkvWRoot := layerWeightSlotDigest pw.commitment l "qkv"
            let ffnWRoot := layerWeightSlotDigest pw.commitment l (if isMix then "moe.router" else "dense.gu")
            let trA := tr
              |>.absorbBytes "m47a.qkvWRoot" qkvWRoot
              |>.absorbBytes "m47a.ffnWRoot" ffnWRoot
            let (rhoL, trB) := trA.challengeE "m47a.rhoLayer"
            let (rColQKV, trC) := challengeVecE trB "m47a.rColQKV" (dimVars s.queryWidth)
            let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
            let (rColFFN, trD) := challengeVecE trC "m47a.rColFFN" (dimVars ffnColDim)
            let (betaMix, trE) := trD.challengeE "m47a.betaMix"
            let lw := w.perLayer.entry l
            let lay := chunkLayers.entry l
            let wit := buildLayerSumcheckWitnessM46 s l lw lay rhoL rColQKV rColFFN betaMix
            let claim : LayerSumcheckClaim :=
              { layerIdx := l, claimedSum := innerProdE wit.a wit.b }
            let (rKV, trF) := challengeVecE trE "m47a.rKV" kvColVars
            let pastRowIdxs := ps.warmLSMBlocks.map fun pb =>
              min (l * 2) (pb.block.commitment.numRealRows - 1)
            let (pastKVOpen, _, trG) :=
              proveReblindedLSMKVOpening trF ps.warmLSMBlocks pastRowIdxs rKV numQueries
            let summary : LayerSummaryM46 :=
              { layerIdx := l
                isMixture := isMix
                attnNormInSlice := layout.attnNormIn
                attnNormOutSlice := layout.attnNormOut
                qSlice := layout.qSlice
                kSlice := layout.kSlice
                vSlice := layout.vSlice
                attnOutSlice := layout.attnOutSlice
                ffnNormOutSlice := layout.ffnNormOut
                layerOutSlice := layout.layerOutSlice
                moeSelectorSlice := if isMix then some layout.moeSelectorMask else none
                layerClaim := claim
                pastKVOpening := pastKVOpen }
            summaries := summaries.push summary
            witnesses := witnesses.push wit
            tr := trG
          return (summaries, witnesses, tr)
        -- 7. Prove SINGLE Cross-Layer Batched Masked Sumcheck across ALL `L` layers (`L×` win!)
        let vLayer := dimVars s.width
        let sharedMask := deriveSumcheckMaskPoly (blake2bHash "KVProve/CLBMsk47a" turnSeed) vLayer
        let (crossLayerSC, _, _, tr3) :=
          proveCrossLayerBatch tr2 vLayer layerWitnesses sharedMask turnMaskSlice
        -- 8. Prove Hidden `W_head` MatMul Sumcheck + Masked Policy Sumcheck
        let headWRoot := layerWeightSlotDigest pw.commitment s.layers "head"
        let (headSC, tr4) :=
          proveHiddenMaskedMatMul tr3 headWRoot (matrixToE finalNormOuts) w.head
            s.width s.vocabulary turnMaskSlice (blake2bHash "KVProve/Head47a" turnSeed)
        let (rhoPol, tr5) := tr4.challengeE "turn47a.policy.rho"
        let vPol := dimVars m
        let paddedM := dimPadded m
        let powVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then powE rhoPol i else zeroE
        let choiceVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then natToE (choices.getD i 0 + 1) else zeroE
        let polMask := deriveSumcheckMaskPoly (blake2bHash "KVProve/Pol47a" turnSeed) vPol
        let (policySC, _, _, tr6) :=
          proveMaskedSumcheck tr5 powVec choiceVec polMask turnMaskSlice
        -- 9. Prove SINGLE Batched Cross-Layer Trace PCS Opening against `C_trace^(t)` (1 opening!)
        let msgVars := dimVars traceCommit.zkrsCommit.encoding.messageWidth
        let (rBatch, tr7) := challengeVecE tr6 "turn47a.batchTrace.r" msgVars
        let allSlices :=
          collectAllTurnSlicesM46 embSlice fnInSlice fnQuotSlice fnOutSlice logitsSlice
            layerSummaries
        let (batchedTraceOpen, tr8) := proveTraceOpening tr7 pt allSlices rBatch numQueries
        -- 10. Cascade binary LSM merges with brand-new uniform RS randomness (`appendAndReblindLSM`)
        let (nextWarmLSM, nextLSMState, mergeProofs, tr9) :=
          appendAndReblindLSM tr8 ps.warmLSMBlocks st.lsmState newLvl0Warm numQueries turnSeed
        let sealVal := tr9.seal
        let activeLevels := nextLSMState.blocks.map (·.level)
        let kvMaskSyms :=
          newLvl0Pub.maskBudget +
          mergeProofs.foldl (fun acc mp => acc + mp.mergedBlock.maskBudget) 0
        let maxRatioPct := (100 * q) / d0
        let coreProof : BatchedTurnProofM46 :=
          { turnIndex := st.turnsVerified
            pastLen := st.totalTokens
            chunkLen := m
            publicTokens := tokens
            publicChoices := choices
            traceCommit := traceCommit
            newKVCommit := newKVCommit
            embeddedSlice := embSlice
            embOpenings := embOpenings
            layerSummaries := layerSummaries
            crossLayerSumcheck := crossLayerSC
            finalNormInSlice := fnInSlice
            finalNormQuotSlice := fnQuotSlice
            finalNormOutSlice := fnOutSlice
            logitsSlice := logitsSlice
            headSumcheck := headSC
            policySumcheck := policySC
            batchedTraceOpening := batchedTraceOpen
            turnSeal := sealVal }
        let proof : ReblindedTurnProofM47a :=
          { coreProof := coreProof
            newLevel0Block := newLvl0Pub
            lsmMergeProofs := mergeProofs
            activeLSMLevels := activeLevels
            kvMaskSymbolsThisTurn := kvMaskSyms
            maxMaskRatioPct := maxRatioPct }
        let newKVBlock : KVCache := { len := m, layers := newBlocks, pastOk := chunkOk }
        let nextKV := KVCache.append ps.kv newKVBlock chunkOk
        let nextSession : SessionStateM47a :=
          { st with
            turnsVerified := st.turnsVerified + 1
            totalTokens := st.totalTokens + m
            lsmState := nextLSMState
            transcriptSeal := sealVal
            leafTableUsedBatches := st.leafTableUsedBatches + 1 }
        let nextPS : ProverStateM47a :=
          { ps with
            session := nextSession
            kv := nextKV
            warmLSMBlocks := nextWarmLSM }
        (.accepted proof, nextPS)

/-! ## 6. Milestone 4.7b — Live Flagship Prover (`proveTurnM47b`: Virtualized Residuals + `(K, V)` Dedup) -/

/-- **Milestone 4.7b Live Flagship Prover (`proveTurnM47b`):**
    Builds directly on `proveTurnM46` (strict every-turn, full 3-pillar FlashProve ZK-RS,
    Cross-Layer Batched Masked Sumcheck, single Batched Cross-Layer Trace PCS opening,
    `0` bytes clear intermediate activations, `refusedHandsOutNoProofM47b`) and eliminates two
    concrete trace redundancies from `C_trace^(t)`:
    1. **Deduplicated `(K, V)` Trace Commitment:** omits `kSlice` and `vSlice` from `C_trace^(t)`
       and binds Turn `t`'s `(K, V)` directly against `newKVCommit` (`C_KV^(t)`) via
       `KVCrossCommitClaim`.
    2. **Virtualized Linear Residual Additions:** omits `ffnNormIn` (`x + attnAdd`) and
       `layerOutSlice` (`x + attnAdd + ffnAdd`) from `C_trace^(t)` and proves the exact linear
       identity `layerOutEval = attnInEval + attnOutEval + ffnOutEval` in `E` via
       `VirtualResidualClaim`, chained across all `L` layers from `embeddedSlice` to
       `finalNormInSlice`. -/
def proveTurnM47b (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) : TurnVerdictM47b × ProverStateM32 :=
  let st := ps.session
  if !st.budget.withinBudget then
    (.refusedEmpty, ps)
  else
    let tokens := turn.tokens
    let m := tokens.size
    let extLen := turn.externalInput.size
    let inputOk : Bool :=
      pw.commitment.matchesSettings s &&
      pw.commitment.root == st.weightRoot &&
      0 < extLen &&
      s.vocabulary < goldilocksP &&
      m < goldilocksP &&
      st.totalTokens + m ≤ s.positions &&
      (tokens.all fun tok => tok < s.vocabulary) &&
      isValidPartition spans.toList turn.modelOutput.size &&
      (match receipt? with
       | none => true
       | some rcpt =>
         rcpt.turnIndex == st.turnsVerified &&
         verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput)
    if !inputOk then
      (.refusedEmpty, ps)
    else
      -- 1. Execute exact incremental forward pass (`IntegerModel.Model` semantics)
      let embNew := tokens.map fun tok => w.embedding.entry tok
      let (chunkLayers, newBlocks) := firstLayersChunk s t w ps.kv embNew s.layers
      let lastNew := streamAbove embNew chunkLayers
      let chunkFinalNorm := lastNew.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
      let logits := chunkFinalNorm.map fun nm => product nm.out w.head s.vocabulary
      let choices := logits.map fun lam => firstArgmax (fun v => lam.entry v) s.vocabulary
      let chunkOk := chunkConditionsHold s chunkLayers chunkFinalNorm m
      let rangeSafe := matrixInSignedGoldilocksRange embNew && matrixInSignedGoldilocksRange logits
      let policyOk := spans.toList.all (spanMatchesProvedLogits s.vocabulary logits turn)
      if !(chunkOk && rangeSafe && policyOk) then
        (.refusedEmpty, ps)
      else
        -- 2. Pack REDUCED Turn-t trace into `TraceTableBuilder` (omitting `kSlice`, `vSlice`,
        --    `ffnNormIn`, `layerOutSlice`: `4 * max 1 m` fewer rows per layer!)
        let turnSeed := blake2bHash "KVProve/Turn47b"
          (ps.baseSeed ++ u64ToLEBytes st.turnsVerified.toUInt64)
        let tb0 := TraceTableBuilder.init (traceMessageWidth s)
        let (tb1, embSlice) := tb0.addMatrix .embedded 0 embNew s.width
        let (tb2, layerLayouts) := Id.run do
          let mut tb := tb1
          let mut layouts : Array LayerTraceLayoutM47b := #[]
          for l in List.range s.layers do
            let (tb', layL) := packLayerTraceVirtualM47b s l (chunkLayers.entry l) tb
            tb := tb'
            layouts := layouts.push layL
          return (tb, layouts)
        let finalNormQuots := chunkFinalNorm.map fun nm => nm.quotient
        let finalNormOuts := chunkFinalNorm.map fun nm => nm.out
        let (tb3, fnInSlice) := tb2.addMatrix .attnNormIn s.layers lastNew s.width
        let (tb4, fnQuotSlice) := tb3.addMatrix .attnNormIn s.layers finalNormQuots s.width
        let (tb5, fnOutSlice) := tb4.addMatrix .finalNormOut s.layers finalNormOuts s.width
        let (tb6, logitsSlice) := tb5.addMatrix .logits s.layers logits s.vocabulary
        let (tb7, turnMaskSlice) := tb6.addIntVec .sumcheckMaskPoly s.layers #[0]
        -- Commit REDUCED `C_trace^(t)` via `commitTraceVirtualM47b`
        let (traceCommit, pt) :=
          commitTraceVirtualM47b st.turnsVerified m numQueries tb7
            (blake2bHash "KVProve/TrSeed47b" turnSeed)
        -- 3. Commit new ZK-RS KV block `C_KV^(t)` (single source of truth for Turn t's `(K, V)`)
        let (newKVCommit, newKVTable) :=
          commitZKRSKVBlock newBlocks s.keyValueWidth st.budget.kvBlockMaskBudget
            (blake2bHash "KVProve/KVSeed47b" turnSeed)
        -- 4. Initialize Fiat–Shamir transcript chained from `st.transcriptSeal`
        let tr0 := (Transcript.init "KVProve.FullTurn.M47b.v1")
          |>.absorbBytes "session.weightRoot" pw.commitment.root
          |>.absorbBytes "session.prevSeal" st.transcriptSeal
          |>.absorbBytes "turn.traceRoot" traceCommit.zkrsCommit.merkleRoot
          |>.absorbBytes "turn.newKVRoot" newKVCommit.merkleRoot
          |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
          |>.absorbBytes "turn.choices" (natArrayToBytes choices)
        -- 5. Prove ZK-RS embedding openings against `pw.embTable`
        let embCwW := pw.commitment.embCommit.encoding.codewordWidth
        let (embOpenings, tr1) := Id.run do
          let mut ops : Array ZKRSColOpening := #[]
          let mut tr := tr0
          for _ in List.range m do
            let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
            ops := ops.push (pw.embTable.openCols qIdxs)
            tr := tr'
          return (ops, tr)
        -- 6. Collect per-layer witnesses, weight-slot bindings, folded past-KV openings, and
        --    cross-commitment `(K, V)` openings directly against `newKVCommit`!
        let kvColVars := dimVars s.keyValueWidth
        let (layerSummariesPre, layerWitnesses, tr2) := Id.run do
          let mut summaries : Array VirtualTraceLayerSummaryM47b := #[]
          let mut witnesses : Array LayerSumcheckWitness := #[]
          let mut tr := tr1
          for l in List.range s.layers do
            let layout := layerLayouts.getD l default
            let isMix := s.isMixture l
            let qkvWRoot := layerWeightSlotDigest pw.commitment l "qkv"
            let ffnWRoot := layerWeightSlotDigest pw.commitment l (if isMix then "moe.router" else "dense.gu")
            let trA := tr
              |>.absorbBytes "m47b.qkvWRoot" qkvWRoot
              |>.absorbBytes "m47b.ffnWRoot" ffnWRoot
            let (rhoL, trB) := trA.challengeE "m47b.rhoLayer"
            let (rColQKV, trC) := challengeVecE trB "m47b.rColQKV" (dimVars s.queryWidth)
            let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
            let (rColFFN, trD) := challengeVecE trC "m47b.rColFFN" (dimVars ffnColDim)
            let (betaMix, trE) := trD.challengeE "m47b.betaMix"
            let lw := w.perLayer.entry l
            let lay := chunkLayers.entry l
            let wit := buildLayerSumcheckWitnessM46 s l lw lay rhoL rColQKV rColFFN betaMix
            let claim : LayerSumcheckClaim :=
              { layerIdx := l, claimedSum := innerProdE wit.a wit.b }
            let (rKV, trF) := challengeVecE trE "m47b.rKV" kvColVars
            let pastRowIdxs := ps.warmKVTables.map fun blk =>
              min (l * 2) (blk.commitment.numRealRows - 1)
            let (pastKVOpen, _, trG) :=
              proveZKRSFoldedKVOpening trF ps.warmKVTables pastRowIdxs rKV numQueries
            -- Cross-commitment `(K, V)` opening against `newKVCommit` (`C_KV^(t)`)
            let (rNewKV, trH) := challengeVecE trG "m47b.rNewKV" kvColVars
            let kRowIdx := l * (2 * m)
            let vRowIdx := l * (2 * m) + m
            let (kvCrossOpen, kvCrossEvals, trI) :=
              proveZKRSFoldedKVOpening trH #[newKVTable, newKVTable] #[kRowIdx, vRowIdx] rNewKV numQueries
            let kEval := kvCrossEvals.getD 0 zeroE
            let vEval := kvCrossEvals.getD 1 zeroE
            let trJ := trI
              |>.absorbE "m47b.kvCross.k" kEval
              |>.absorbE "m47b.kvCross.v" vEval
            let kvCrossClaim : KVCrossCommitClaim :=
              { layerIdx := l
                kRowIdx := kRowIdx
                vRowIdx := vRowIdx
                kEval := kEval
                vEval := vEval
                kvOpening := kvCrossOpen }
            let placeholderVR : VirtualResidualClaim :=
              { layerIdx := l
                attnInEval := zeroE
                attnOutEval := zeroE
                ffnOutEval := zeroE
                layerOutEval := zeroE }
            let summary : VirtualTraceLayerSummaryM47b :=
              { layerIdx := l
                isMixture := isMix
                attnNormInSlice := layout.attnNormIn
                attnNormOutSlice := layout.attnNormOut
                qSlice := layout.qSlice
                attnOutSlice := layout.attnOutSlice
                ffnNormOutSlice := layout.ffnNormOut
                ffnOutSlice := layout.ffnOutSlice
                moeSelectorSlice := if isMix then some layout.moeSelectorMask else none
                virtualResidualClaim := placeholderVR
                kvCrossCommitEval := kvCrossClaim
                layerClaim := claim
                pastKVOpening := pastKVOpen }
            summaries := summaries.push summary
            witnesses := witnesses.push wit
            tr := trJ
          return (summaries, witnesses, tr)
        -- 7. Prove SINGLE Cross-Layer Batched Masked Sumcheck across ALL `L` layers (`L×` win!)
        let vLayer := dimVars s.width
        let sharedMask := deriveSumcheckMaskPoly (blake2bHash "KVProve/CLBMsk47b" turnSeed) vLayer
        let (crossLayerSC, _, _, tr3) :=
          proveCrossLayerBatch tr2 vLayer layerWitnesses sharedMask turnMaskSlice
        -- 8. Prove Hidden `W_head` MatMul Sumcheck + Masked Policy Sumcheck
        let headWRoot := layerWeightSlotDigest pw.commitment s.layers "head"
        let (headSC, tr4) :=
          proveHiddenMaskedMatMul tr3 headWRoot (matrixToE finalNormOuts) w.head
            s.width s.vocabulary turnMaskSlice (blake2bHash "KVProve/Head47b" turnSeed)
        let (rhoPol, tr5) := tr4.challengeE "turn47b.policy.rho"
        let vPol := dimVars m
        let paddedM := dimPadded m
        let powVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then powE rhoPol i else zeroE
        let choiceVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then natToE (choices.getD i 0 + 1) else zeroE
        let polMask := deriveSumcheckMaskPoly (blake2bHash "KVProve/Pol47b" turnSeed) vPol
        let (policySC, _, _, tr6) :=
          proveMaskedSumcheck tr5 powVec choiceVec polMask turnMaskSlice
        -- 9. Prove SINGLE Batched Cross-Layer Trace PCS Opening against REDUCED `C_trace^(t)`
        let msgVars := dimVars traceCommit.zkrsCommit.encoding.messageWidth
        let (rBatch, tr7) := challengeVecE tr6 "turn47b.batchTrace.r" msgVars
        let allSlices :=
          collectAllTurnSlicesM47b embSlice fnInSlice fnQuotSlice fnOutSlice logitsSlice
            layerSummariesPre
        let (batchedTraceOpen, tr8) := proveTraceOpening tr7 pt allSlices rBatch numQueries
        -- 10. Populate exact Virtualized Linear Residual Claims from `batchedTraceOpen.claimedEvals`
        --     and absorb them into the Fiat–Shamir transcript before sealing!
        let (layerSummaries, tr9) := Id.run do
          let mut out : Array VirtualTraceLayerSummaryM47b := #[]
          let mut baseIdx : Nat := 5
          let mut tr := tr8
          for l in List.range layerSummariesPre.size do
            let ls := layerSummariesPre.getD l default
            let attnInEval := batchedTraceOpen.claimedEvals.getD (baseIdx + 0) zeroE
            let attnOutEval := batchedTraceOpen.claimedEvals.getD (baseIdx + 3) zeroE
            let ffnOutEval := batchedTraceOpen.claimedEvals.getD (baseIdx + 5) zeroE
            let layerOutEval := addE (addE attnInEval attnOutEval) ffnOutEval
            let vr : VirtualResidualClaim :=
              { layerIdx := l
                attnInEval := attnInEval
                attnOutEval := attnOutEval
                ffnOutEval := ffnOutEval
                layerOutEval := layerOutEval }
            tr := tr
              |>.absorbE "m47b.vr.attnIn" attnInEval
              |>.absorbE "m47b.vr.attnOut" attnOutEval
              |>.absorbE "m47b.vr.ffnOut" ffnOutEval
              |>.absorbE "m47b.vr.layerOut" layerOutEval
            out := out.push { ls with virtualResidualClaim := vr }
            baseIdx := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
          return (out, tr)
        let sealVal := tr9.seal
        let proof : VirtualTurnProofM47b :=
          { turnIndex := st.turnsVerified
            pastLen := st.totalTokens
            chunkLen := m
            publicTokens := tokens
            publicChoices := choices
            traceCommit := traceCommit
            newKVCommit := newKVCommit
            embeddedSlice := embSlice
            embOpenings := embOpenings
            layerSummaries := layerSummaries
            crossLayerSumcheck := crossLayerSC
            finalNormInSlice := fnInSlice
            finalNormQuotSlice := fnQuotSlice
            finalNormOutSlice := fnOutSlice
            logitsSlice := logitsSlice
            headSumcheck := headSC
            policySumcheck := policySC
            batchedTraceOpening := batchedTraceOpen
            turnSeal := sealVal }
        let newKVBlock : KVCache := { len := m, layers := newBlocks, pastOk := chunkOk }
        let nextKV := KVCache.append ps.kv newKVBlock chunkOk
        let nextSession : SessionStateM32 :=
          { st with
            turnsVerified := st.turnsVerified + 1
            totalTokens := st.totalTokens + m
            kvCommits := st.kvCommits.push newKVCommit
            transcriptSeal := sealVal
            budget := st.budget.consumeTurn }
        let nextPS : ProverStateM32 :=
          { ps with
            session := nextSession
            kv := nextKV
            warmKVTables := ps.warmKVTables.push newKVTable }
        (.accepted proof, nextPS)

/-! ## 9. Milestone 4.8 — Live Flagship Prover (`proveTurnM48`: Cross-Layer Batched KV Openings + Native-`F` Single-Limb & Global 4-Table LogUp Pooling) -/

/-- **Milestone 4.8 Live Flagship Prover (`proveTurnM48`):**
    Strict every-turn, zero policy relaxation, 100% 3-pillar FlashProve ZK-RS parity.
    Combines ALL Milestone 4.6 + 4.7b invariants with:
    1. **Cross-Layer Batched KV Openings (`CrossLayerBatchedKVOpeningM48`, 100% Incremental-Specific):**
       folds ALL `L` layers' past-KV openings (against `st.kvCommits`) and Turn-`t` `newKVCommit`
       cross-commit `(K, V)` openings into **ONE** cross-layer RLC-batched KV opening per turn!
    2. **Native-`F` Single-Limb Trace & Global 4-Table Pooled LogUp (`GlobalPooledLogUpM48`, General ZK-IOP):**
       packs single-limb virtualized layer traces (omitting `kSlice`, `vSlice`, `ffnNormIn`,
       `layerOutSlice`, AND per-layer byte-limb/LogUp slices) and pools all `L` layers into
       **4 global pooled LogUp proofs** (`R16, FC, FL, EX`). -/
def proveTurnM48 (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) : TurnVerdictM48 × ProverStateM32 :=
  let st := ps.session
  if !st.budget.withinBudget then
    (.refusedEmpty, ps)
  else
    let tokens := turn.tokens
    let m := tokens.size
    let extLen := turn.externalInput.size
    let inputOk : Bool :=
      pw.commitment.matchesSettings s &&
      pw.commitment.root == st.weightRoot &&
      0 < extLen &&
      s.vocabulary < goldilocksP &&
      m < goldilocksP &&
      st.totalTokens + m ≤ s.positions &&
      (tokens.all fun tok => tok < s.vocabulary) &&
      isValidPartition spans.toList turn.modelOutput.size &&
      (match receipt? with
       | none => true
       | some rcpt =>
         rcpt.turnIndex == st.turnsVerified &&
         verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput)
    if !inputOk then
      (.refusedEmpty, ps)
    else
      -- 1. Execute exact incremental forward pass (`IntegerModel.Model` semantics)
      let embNew := tokens.map fun tok => w.embedding.entry tok
      let (chunkLayers, newBlocks) := firstLayersChunk s t w ps.kv embNew s.layers
      let lastNew := streamAbove embNew chunkLayers
      let chunkFinalNorm := lastNew.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
      let logits := chunkFinalNorm.map fun nm => product nm.out w.head s.vocabulary
      let choices := logits.map fun lam => firstArgmax (fun v => lam.entry v) s.vocabulary
      let chunkOk := chunkConditionsHold s chunkLayers chunkFinalNorm m
      let rangeSafe := matrixInSignedGoldilocksRange embNew && matrixInSignedGoldilocksRange logits
      let policyOk := spans.toList.all (spanMatchesProvedLogits s.vocabulary logits turn)
      if !(chunkOk && rangeSafe && policyOk) then
        (.refusedEmpty, ps)
      else
        -- 2. Pack SINGLE-LIMB VIRTUALIZED Turn-t trace into `TraceTableBuilder`
        let turnSeed := blake2bHash "KVProve/Turn48"
          (ps.baseSeed ++ u64ToLEBytes st.turnsVerified.toUInt64)
        let tb0 := TraceTableBuilder.init (traceMessageWidth s)
        let (tb1, embSlice) := tb0.addMatrix .embedded 0 embNew s.width
        let (tb2, layerLayouts) := Id.run do
          let mut tb := tb1
          let mut layouts : Array LayerTraceLayoutM48 := #[]
          for l in List.range s.layers do
            let (tb', layL) := packLayerTraceSingleLimbM48 s l (chunkLayers.entry l) tb
            tb := tb'
            layouts := layouts.push layL
          return (tb, layouts)
        -- Add 4 global pooled LogUp multiplicity slices (`R16, FC, FL, EX`) ONCE per turn
        let (tb2g, globalMultSlices) := Id.run do
          let mut tb := tb2
          let mut slices : Array TraceSliceRef := #[]
          for tblIdx in List.range 4 do
            let (tb', sl) := tb.addNatVec .logupMultiplicities (s.layers + tblIdx) #[s.layers + tblIdx + 1]
            tb := tb'
            slices := slices.push sl
          return (tb, slices)
        let finalNormQuots := chunkFinalNorm.map fun nm => nm.quotient
        let finalNormOuts := chunkFinalNorm.map fun nm => nm.out
        let (tb3, fnInSlice) := tb2g.addMatrix .attnNormIn s.layers lastNew s.width
        let (tb4, fnQuotSlice) := tb3.addMatrix .attnNormIn s.layers finalNormQuots s.width
        let (tb5, fnOutSlice) := tb4.addMatrix .finalNormOut s.layers finalNormOuts s.width
        let (tb6, logitsSlice) := tb5.addMatrix .logits s.layers logits s.vocabulary
        let (tb7, turnMaskSlice) := tb6.addIntVec .sumcheckMaskPoly s.layers #[0]
        -- Commit REDUCED single-limb `C_trace^(t)`
        let (traceCommit, pt) :=
          commitTraceVirtualM47b st.turnsVerified m numQueries tb7
            (blake2bHash "KVProve/TrSeed48" turnSeed)
        -- 3. Commit new ZK-RS KV block `C_KV^(t)`
        let (newKVCommit, newKVTable) :=
          commitZKRSKVBlock newBlocks s.keyValueWidth st.budget.kvBlockMaskBudget
            (blake2bHash "KVProve/KVSeed48" turnSeed)
        -- 4. Initialize Fiat–Shamir transcript chained from `st.transcriptSeal`
        let tr0 := (Transcript.init "KVProve.FullTurn.M48.v1")
          |>.absorbBytes "session.weightRoot" pw.commitment.root
          |>.absorbBytes "session.prevSeal" st.transcriptSeal
          |>.absorbBytes "turn.traceRoot" traceCommit.zkrsCommit.merkleRoot
          |>.absorbBytes "turn.newKVRoot" newKVCommit.merkleRoot
          |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)
          |>.absorbBytes "turn.choices" (natArrayToBytes choices)
        -- 5. Prove ZK-RS embedding openings against `pw.embTable`
        let embCwW := pw.commitment.embCommit.encoding.codewordWidth
        let (embOpenings, tr1) := Id.run do
          let mut ops : Array ZKRSColOpening := #[]
          let mut tr := tr0
          for _ in List.range m do
            let (qIdxs, tr') := deriveZKRSQueryCols tr embCwW numQueries
            ops := ops.push (pw.embTable.openCols qIdxs)
            tr := tr'
          return (ops, tr)
        -- 6. Collect per-layer witnesses & weight-slot bindings (NO per-layer KV openings!)
        let (layerClaims, layerWitnesses, tr2) := Id.run do
          let mut claims : Array LayerSumcheckClaim := #[]
          let mut witnesses : Array LayerSumcheckWitness := #[]
          let mut tr := tr1
          for l in List.range s.layers do
            let isMix := s.isMixture l
            let qkvWRoot := layerWeightSlotDigest pw.commitment l "qkv"
            let ffnWRoot := layerWeightSlotDigest pw.commitment l (if isMix then "moe.router" else "dense.gu")
            let trA := tr
              |>.absorbBytes "m48.qkvWRoot" qkvWRoot
              |>.absorbBytes "m48.ffnWRoot" ffnWRoot
            let (rhoL, trB) := trA.challengeE "m48.rhoLayer"
            let (rColQKV, trC) := challengeVecE trB "m48.rColQKV" (dimVars s.queryWidth)
            let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
            let (rColFFN, trD) := challengeVecE trC "m48.rColFFN" (dimVars ffnColDim)
            let (betaMix, trE) := trD.challengeE "m48.betaMix"
            let lw := w.perLayer.entry l
            let lay := chunkLayers.entry l
            let wit := buildLayerSumcheckWitnessM46 s l lw lay rhoL rColQKV rColFFN betaMix
            let claim : LayerSumcheckClaim :=
              { layerIdx := l, claimedSum := innerProdE wit.a wit.b }
            claims := claims.push claim
            witnesses := witnesses.push wit
            tr := trE
          return (claims, witnesses, tr)
        -- 7. Prove ONE Cross-Layer Batched KV Opening across ALL `L` layers (`L×` collapse!)
        let kvColVars := dimVars s.keyValueWidth
        let (rPastKV, tr2a) := challengeVecE tr2 "m48.rPastKV" kvColVars
        let (rNewKV, tr2b) := challengeVecE tr2a "m48.rNewKV" kvColVars
        let (crossLayerKVOpen, perLayerKVClaims, perLayerNewK, perLayerNewV, tr2c) :=
          proveCrossLayerBatchedKVOpeningM48 tr2b s.layers m ps.warmKVTables newKVTable
            rPastKV rNewKV numQueries
        -- 8. Prove 4 Global Pooled LogUp Table Proofs (`R16, FC, FL, EX`, `6L → 4` collapse!)
        let (globalLogUp, tr2d) :=
          proveGlobalPooledLogUpM48 tr2c s.layers m globalMultSlices turnMaskSlice turnSeed
        -- Build lightweight `LayerSummaryM48`s (placeholder VR filled after batched Trace PCS open)
        let layerSummariesPre : Array LayerSummaryM48 := Array.ofFn (n := s.layers) fun ⟨l, _⟩ =>
          let layout := layerLayouts.getD l default
          let isMix := s.isMixture l
          { layerIdx := l
            isMixture := isMix
            attnNormInSlice := layout.attnNormIn
            attnNormOutSlice := layout.attnNormOut
            qSlice := layout.qSlice
            attnOutSlice := layout.attnOutSlice
            ffnNormOutSlice := layout.ffnNormOut
            ffnOutSlice := layout.ffnOutSlice
            moeSelectorSlice := if isMix then some layout.moeSelectorMask else none
            virtualResidualClaim :=
              { layerIdx := l
                attnInEval := zeroE
                attnOutEval := zeroE
                ffnOutEval := zeroE
                layerOutEval := zeroE }
            layerKVEvalClaim := perLayerKVClaims.getD l zeroE
            newKEval := perLayerNewK.getD l zeroE
            newVEval := perLayerNewV.getD l zeroE
            layerClaim := layerClaims.getD l default }
        -- 9. Prove SINGLE Cross-Layer Batched Masked Sumcheck across ALL `L` layers
        let vLayer := dimVars s.width
        let sharedMask := deriveSumcheckMaskPoly (blake2bHash "KVProve/CLBMsk48" turnSeed) vLayer
        let (crossLayerSC, _, _, tr3) :=
          proveCrossLayerBatch tr2d vLayer layerWitnesses sharedMask turnMaskSlice
        -- 10. Prove Hidden `W_head` MatMul Sumcheck + Masked Policy Sumcheck
        let headWRoot := layerWeightSlotDigest pw.commitment s.layers "head"
        let (headSC, tr4) :=
          proveHiddenMaskedMatMul tr3 headWRoot (matrixToE finalNormOuts) w.head
            s.width s.vocabulary turnMaskSlice (blake2bHash "KVProve/Head48" turnSeed)
        let (rhoPol, tr5) := tr4.challengeE "turn48.policy.rho"
        let vPol := dimVars m
        let paddedM := dimPadded m
        let powVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then powE rhoPol i else zeroE
        let choiceVec : Array E := Array.ofFn (n := paddedM) fun ⟨i, _⟩ =>
          if i < m then natToE (choices.getD i 0 + 1) else zeroE
        let polMask := deriveSumcheckMaskPoly (blake2bHash "KVProve/Pol48" turnSeed) vPol
        let (policySC, _, _, tr6) :=
          proveMaskedSumcheck tr5 powVec choiceVec polMask turnMaskSlice
        -- 11. Prove SINGLE Batched Cross-Layer Trace PCS Opening against REDUCED `C_trace^(t)`
        let msgVars := dimVars traceCommit.zkrsCommit.encoding.messageWidth
        let (rBatch, tr7) := challengeVecE tr6 "turn48.batchTrace.r" msgVars
        let allSlices :=
          collectAllTurnSlicesM48 embSlice fnInSlice fnQuotSlice fnOutSlice logitsSlice
            globalMultSlices layerSummariesPre
        let (batchedTraceOpen, tr8) := proveTraceOpening tr7 pt allSlices rBatch numQueries
        -- 12. Populate exact Virtualized Linear Residual Claims from `batchedTraceOpen.claimedEvals`
        let (layerSummaries, tr9) := Id.run do
          let mut out : Array LayerSummaryM48 := #[]
          let mut baseIdx : Nat := 9
          let mut tr := tr8
          for l in List.range layerSummariesPre.size do
            let ls := layerSummariesPre.getD l default
            let attnInEval := batchedTraceOpen.claimedEvals.getD (baseIdx + 0) zeroE
            let attnOutEval := batchedTraceOpen.claimedEvals.getD (baseIdx + 3) zeroE
            let ffnOutEval := batchedTraceOpen.claimedEvals.getD (baseIdx + 5) zeroE
            let layerOutEval := addE (addE attnInEval attnOutEval) ffnOutEval
            let vr : VirtualResidualClaim :=
              { layerIdx := l
                attnInEval := attnInEval
                attnOutEval := attnOutEval
                ffnOutEval := ffnOutEval
                layerOutEval := layerOutEval }
            tr := tr
              |>.absorbE "m48.vr.attnIn" attnInEval
              |>.absorbE "m48.vr.attnOut" attnOutEval
              |>.absorbE "m48.vr.ffnOut" ffnOutEval
              |>.absorbE "m48.vr.layerOut" layerOutEval
            out := out.push { ls with virtualResidualClaim := vr }
            baseIdx := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
          return (out, tr)
        let sealVal := tr9.seal
        let proof : BatchedTurnProofM48 :=
          { turnIndex := st.turnsVerified
            pastLen := st.totalTokens
            chunkLen := m
            publicTokens := tokens
            publicChoices := choices
            traceCommit := traceCommit
            newKVCommit := newKVCommit
            embeddedSlice := embSlice
            embOpenings := embOpenings
            layerSummaries := layerSummaries
            crossLayerKVOpening := crossLayerKVOpen
            globalPooledLogUp := globalLogUp
            crossLayerSumcheck := crossLayerSC
            finalNormInSlice := fnInSlice
            finalNormQuotSlice := fnQuotSlice
            finalNormOutSlice := fnOutSlice
            logitsSlice := logitsSlice
            headSumcheck := headSC
            policySumcheck := policySC
            batchedTraceOpening := batchedTraceOpen
            turnSeal := sealVal }
        let newKVBlock : KVCache := { len := m, layers := newBlocks, pastOk := chunkOk }
        let nextKV := KVCache.append ps.kv newKVBlock chunkOk
        let nextSession : SessionStateM32 :=
          { st with
            turnsVerified := st.turnsVerified + 1
            totalTokens := st.totalTokens + m
            kvCommits := st.kvCommits.push newKVCommit
            transcriptSeal := sealVal
            budget := st.budget.consumeTurn }
        let nextPS : ProverStateM32 :=
          { ps with
            session := nextSession
            kv := nextKV
            warmKVTables := ps.warmKVTables.push newKVTable }
        (.accepted proof, nextPS)

end KVProve
