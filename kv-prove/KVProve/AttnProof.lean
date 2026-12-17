import KVProve.Sumcheck
import KVProve.KVCommit

/-!
# Cross-Turn Attention Proving & Verification (`KVProve/AttnProof.lean`)

Connects `KVProve/Incremental.lean` (`firstLayersChunk`, `attendHeadKV`),
`KVProve/Sumcheck.lean` (`proveSumcheck` / `verifySumcheck`), and
`KVProve/KVCommit.lean` (`commitKVBlock`, `proveFoldedKVOpening` / `verifyFoldedKVOpening`)
to prove and verify cross-turn attention score dot products `s_{ij} = q_i · k_j` and
value mixes `acc_i = ∑_{j < pastLen} e_{ij} · v_j` against committed past KV blocks.
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Round 1 — Cross-Turn Attention Proof Types & Verifier -/

/-- Proof for one `(layer, queryPos u, head h, step)` folded cross-turn key-score dot product
    `∑_b γ^b · (q_{u,h} · K_{b, tok_b})` bound to `SessionState.kvBlocks` via `FoldedKVOpeningProof`. -/
structure CrossScoreStepProof where
  layer : Nat
  queryPos : Nat
  head : Nat
  /-- Claimed score `q_{u,h} · K_{b, tok_b}` for each past block `b`. -/
  claimedScores : Array E
  /-- Sumcheck proof over `kvColVars` variables for `qPad · (∑_b γ^b · K_{b, tok_b})`. -/
  sumcheck : SumcheckProof
  /-- Folded KV opening proof binding `K_{b, tok_b}(r)` to `kvBlocks[b].merkleRoot`. -/
  kvOpening : FoldedKVOpeningProof
  deriving Inhabited

/-- Proof for one `(layer, queryPos u, head h, dim c)` cross-turn value mix
    `acc^{past}_{u,h,c} = ∑_{j < pastLen} e_{u,h,j} · v_{j,g,c}`. -/
structure CrossValueMixProof where
  layer : Nat
  queryPos : Nat
  head : Nat
  dim : Nat
  /-- Claimed cross-turn value-mix accumulator `∑_{j < pastLen} e_{u,h,j} · v_{j,g,c}`. -/
  claimedPastMix : E
  /-- Claimed MLE evaluation `V_col(r_v)` at the sumcheck challenge point `r_v`. -/
  claimedValEval : E
  /-- Sumcheck proof over `ceil(log2(pastLen))` variables for `innerProdE eVec vVec`. -/
  sumcheck : SumcheckProof
  deriving Inhabited

/-- Complete Turn-`t` cross-turn attention proof bundle (Milestone 3a seam). -/
structure AttnTurnProof where
  turnIndex : Nat
  chunkLen : Nat
  pastLen : Nat
  /-- New KV-block commitment produced on this turn (appended to `SessionState.kvBlocks`). -/
  newKVCommit : KVBlockCommitment
  /-- Folded cross-turn key-score proofs across past KV blocks. -/
  scoreProofs : Array CrossScoreStepProof
  /-- Cross-turn value-mix sumcheck proofs across past tokens. -/
  valueMixProofs : Array CrossValueMixProof
  /-- Folded KV opening proof binding past value rows to `SessionState.kvBlocks`. -/
  valueRowOpening : FoldedKVOpeningProof
  /-- Evaluation point `r` used for `valueRowOpening`. -/
  valueRowPoint : Array E
  /-- Optional authenticated `InputReceipt` for external input tokens. -/
  receipt? : Option InputReceipt
  /-- Final 32-byte Fiat–Shamir transcript seal for Turn `t`. -/
  turnSeal : Digest
  deriving Inhabited

/-- Embed a head's query slice `q[h*dh .. (h+1)*dh)` into a `paddedWidth`-length vector
    at the corresponding GQA KV-head offset `g*dh .. (g+1)*dh)`. -/
def embedQueryForKVHead (s : Settings) (queryVec : IntegerVector) (h : Nat) : Array E :=
  let dh := s.headDim
  let g := h / (s.queryHeads / s.keyValueHeads)
  let paddedW := kvPaddedWidth s.keyValueWidth
  Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
    if g * dh ≤ c && c < (g + 1) * dh then
      intToE (queryVec.entry (h * dh + (c - g * dh)))
    else
      zeroE

/-- Public per-turn query & exponential witness inputs available at the attention seam
    (in Milestone 3b these are bound to the full-layer matmul & LogUp proofs). -/
structure AttnTurnPublic where
  /-- Current turn's external input tokens (authenticated by `receipt?` when present). -/
  externalInput : Array Nat
  /-- Current turn's query vectors: `queries[layer][u]` has width `s.queryWidth`. -/
  queries : Array (Array IntegerVector)
  /-- Current turn's past attention weights: `pastExps[layer][u][h]` has length `pastLen`. -/
  pastExps : Array (Array (Array IntegerVector))
  deriving Inhabited

/-- **Round 1 Verifier (`verifyAttnTurn`):** Verify a Turn-`t` cross-turn attention proof
    using ONLY Bob's `SessionState` (32-byte KV block roots + running transcript seal),
    the public attention inputs, and the pluggable `ReceiptVerifier` — zero access to
    raw past KV cache! Returns updated `SessionState` on accept, `none` on reject. -/
def verifyAttnTurn (s : Settings) (st : SessionState) (pub : AttnTurnPublic)
    (proof : AttnTurnProof) (receiptVerifier : ReceiptVerifier := acceptAllReceipts)
    (numQueries : Nat := 8) : Option SessionState :=
  -- 1. Check turn metadata & optional InputReceipt
  if proof.turnIndex != st.turnsVerified || proof.pastLen != st.totalTokens then
    none
  else
    let receiptOk := match proof.receipt? with
      | none => true
      | some rcpt => verifyReceipt receiptVerifier rcpt pub.externalInput
    if !receiptOk then
      none
    else
      -- 2. Initialize Turn-t Fiat-Shamir transcript chained from previous turn's seal
      let tr0 := (Transcript.init "KVProve.AttnTurn.v1")
        |>.absorbBytes "session.weightRoot" st.weightCommitRoot
        |>.absorbBytes "session.prevSeal" st.transcriptSeal
        |>.absorbBytes "turn.newKVRoot" proof.newKVCommit.merkleRoot
        |>.absorbBytes "turn.extInput" (natArrayToBytes pub.externalInput)
      -- 3. Verify all folded cross-turn score step proofs (if past blocks exist)
      if st.kvBlocks.size == 0 then
        if proof.scoreProofs.size != 0 || proof.valueMixProofs.size != 0 then
          none
        else
          let turnSealVal := tr0.seal
          if proof.turnSeal != turnSealVal then none
          else
            some { st with
              turnsVerified := st.turnsVerified + 1
              totalTokens := st.totalTokens + proof.chunkLen
              kvBlocks := st.kvBlocks.push proof.newKVCommit
              transcriptSeal := turnSealVal }
      else
        let colVars := kvColVars s.keyValueWidth
        let scoreRes : Option Transcript :=
          proof.scoreProofs.foldl (fun accOpt sp =>
            match accOpt with
            | none => none
            | some tr =>
              if sp.claimedScores.size != st.kvBlocks.size then
                none
              else
                let tr1 := tr.absorbBytes "attn.score.meta"
                  (u64ToLEBytes sp.layer.toUInt64 ++
                   u64ToLEBytes sp.queryPos.toUInt64 ++
                   u64ToLEBytes sp.head.toUInt64)
                let (gamma, tr2) := tr1.challengeE "attn.score.gamma"
                let foldedScore := foldPowersE gamma sp.claimedScores
                match verifySumcheck tr2 colVars foldedScore sp.sumcheck with
                | none => none
                | some (r, finalClaim, tr3) =>
                  -- Verify folded KV opening at point `r` against committed past block roots
                  match verifyFoldedKVOpening tr3 st.kvBlocks r numQueries sp.kvOpening with
                  | none => none
                  | some tr4 =>
                    let qVec := (pub.queries.getD sp.layer #[]).getD sp.queryPos #[]
                    let qPad := embedQueryForKVHead s qVec sp.head
                    let qEval := evalMLE qPad r
                    let kFoldEval := foldPowersE gamma sp.kvOpening.claimedEvals
                    if finalClaim == mulE qEval kFoldEval then some tr4 else none)
            (some tr0)
        match scoreRes with
        | none => none
        | some trAfterScores =>
          -- 4. Verify cross-turn value-mix sumcheck proofs
          let pastVars := if proof.pastLen ≤ 1 then 0 else Nat.log2 (proof.pastLen - 1) + 1
          let valRes : Option Transcript :=
            proof.valueMixProofs.foldl (fun accOpt vp =>
              match accOpt with
              | none => none
              | some tr =>
                let tr1 := tr.absorbBytes "attn.val.meta"
                  (u64ToLEBytes vp.layer.toUInt64 ++
                   u64ToLEBytes vp.queryPos.toUInt64 ++
                   u64ToLEBytes vp.head.toUInt64 ++
                   u64ToLEBytes vp.dim.toUInt64)
                match verifySumcheck tr1 pastVars vp.claimedPastMix vp.sumcheck with
                | none => none
                | some (rv, finalClaim, tr2) =>
                  let eRaw := ((pub.pastExps.getD vp.layer #[]).getD vp.queryPos #[]).getD vp.head #[]
                  let (_, ePad) := padToPow2E (Array.ofFn (n := proof.pastLen) fun ⟨j, _⟩ =>
                    intToE (eRaw.entry j))
                  let eEval := evalMLE ePad rv
                  if finalClaim == mulE eEval vp.claimedValEval then some tr2 else none)
              (some trAfterScores)
          match valRes with
          | none => none
          | some trAfterVals =>
            -- 5. Verify folded KV opening binding past value rows to `st.kvBlocks`
            match verifyFoldedKVOpening trAfterVals st.kvBlocks proof.valueRowPoint
                    numQueries proof.valueRowOpening with
            | none => none
            | some trFinal =>
              let turnSealVal := trFinal.seal
              if proof.turnSeal != turnSealVal then none
              else
                some { st with
                  turnsVerified := st.turnsVerified + 1
                  totalTokens := st.totalTokens + proof.chunkLen
                  kvBlocks := st.kvBlocks.push proof.newKVCommit
                  transcriptSeal := turnSealVal }

/-! ## 2. Round 2 — Cross-Turn Attention Prover (From Real `runChunk` Traces) -/

/-- Extract `AttnTurnPublic` from the real `chunkLayers` produced by `firstLayersChunk`. -/
def extractAttnPublic (s : Settings) (chunkLayers : Array Layer)
    (pastLen : Nat) (externalInput : Array Nat) : AttnTurnPublic :=
  let queries := Array.ofFn (n := s.layers) fun ⟨l, _⟩ =>
    let attn := (chunkLayers.entry l).attention
    attn.projected.map (·.query)
  let pastExps := Array.ofFn (n := s.layers) fun ⟨l, _⟩ =>
    let attn := (chunkLayers.entry l).attention
    attn.heads.map fun headsAtU =>
      headsAtU.map fun hd =>
        Array.ofFn (n := pastLen) fun ⟨j, _⟩ => hd.exponentials.entry j
  { externalInput, queries, pastExps }

/-- **Round 2 Prover (`proveAttnTurn`):** Given real `chunkLayers` & `newBlocks` from
    `firstLayersChunk`, warm `pastBlocks : Array ProverKVBlock`, and Bob's `SessionState`,
    commits the new KV block (with fresh `turnSeed`) and generates a complete `AttnTurnProof`
    plus the warm `ProverKVBlock` for Turn `t + 1`. -/
def proveAttnTurn (s : Settings) (st : SessionState) (pastKV : KVCache)
    (pastBlocks : Array ProverKVBlock) (chunkLayers : Array Layer)
    (newBlocks : Array LayerKV) (externalInput : Array Nat) (chunkLen : Nat)
    (turnSeed : ByteArray) (receipt? : Option InputReceipt := none)
    (blindingRows : Nat := 4) (numQueries : Nat := 8) :
    AttnTurnProof × ProverKVBlock × AttnTurnPublic :=
  let (newCommit, newProverBlk) :=
    commitKVBlock newBlocks st.turnsVerified st.totalTokens s.keyValueWidth blindingRows turnSeed
  let pub := extractAttnPublic s chunkLayers st.totalTokens externalInput
  let tr0 := (Transcript.init "KVProve.AttnTurn.v1")
    |>.absorbBytes "session.weightRoot" st.weightCommitRoot
    |>.absorbBytes "session.prevSeal" st.transcriptSeal
    |>.absorbBytes "turn.newKVRoot" newCommit.merkleRoot
    |>.absorbBytes "turn.extInput" (natArrayToBytes externalInput)
  if pastBlocks.size == 0 then
    let proof : AttnTurnProof :=
      { turnIndex := st.turnsVerified
        chunkLen := chunkLen
        pastLen := st.totalTokens
        newKVCommit := newCommit
        scoreProofs := #[]
        valueMixProofs := #[]
        valueRowOpening := default
        valueRowPoint := #[]
        receipt? := receipt?
        turnSeal := tr0.seal }
    (proof, newProverBlk, pub)
  else
    let paddedW := kvPaddedWidth s.keyValueWidth
    let maxTokInBlock := pastBlocks.foldl (fun m blk => max m blk.commitment.tokenCount) 0
    -- 1. Prove folded cross-turn key-score dot products for all (layer, u, h, step)
    let (scoreProofs, trAfterScores) := Id.run do
      let mut proofs : Array CrossScoreStepProof := #[]
      let mut tr := tr0
      for l in List.range s.layers do
        for u in List.range chunkLen do
          for h in List.range s.queryHeads do
            let qVec := (pub.queries.getD l #[]).getD u #[]
            let qPad := embedQueryForKVHead s qVec h
            for step in List.range maxTokInBlock do
              let rowIndices := pastBlocks.map fun blk =>
                let tok := min step (blk.commitment.tokenCount - 1)
                kvBlockRowIndex blk.commitment.tokenCount l false tok
              let claimedScores := Array.ofFn (n := pastBlocks.size) fun ⟨b, _⟩ =>
                let blk := pastBlocks.getD b default
                let kRow := blk.rows.getD (rowIndices.getD b 0) #[]
                innerProdE qPad kRow
              let tr1 := tr.absorbBytes "attn.score.meta"
                (u64ToLEBytes l.toUInt64 ++ u64ToLEBytes u.toUInt64 ++ u64ToLEBytes h.toUInt64)
              let (gamma, tr2) := tr1.challengeE "attn.score.gamma"
              let kComb := Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
                let colEntries := Array.ofFn (n := pastBlocks.size) fun ⟨b, _⟩ =>
                  let blk := pastBlocks.getD b default
                  (blk.rows.getD (rowIndices.getD b 0) #[]).getD c zeroE
                foldPowersE gamma colEntries
              let (scProof, r, _finalVal, tr3) := proveSumcheck tr2 qPad kComb
              let (kvOpen, tr4) := proveFoldedKVOpening tr3 pastBlocks rowIndices r numQueries
              proofs := proofs.push
                { layer := l
                  queryPos := u
                  head := h
                  claimedScores := claimedScores
                  sumcheck := scProof
                  kvOpening := kvOpen }
              tr := tr4
      return (proofs, tr)
    -- 2. Prove cross-turn value mixes for all (layer, u, h, dim)
    let (valProofs, trAfterVals) := Id.run do
      let mut proofs : Array CrossValueMixProof := #[]
      let mut tr := trAfterScores
      let dh := s.headDim
      for l in List.range s.layers do
        let pastLKV := pastKV.layers.entry l
        for u in List.range chunkLen do
          for h in List.range s.queryHeads do
            let g := h / (s.queryHeads / s.keyValueHeads)
            let eRaw := ((pub.pastExps.getD l #[]).getD u #[]).getD h #[]
            let (_, ePad) := padToPow2E (Array.ofFn (n := st.totalTokens) fun ⟨j, _⟩ =>
              intToE (eRaw.entry j))
            for c in List.range dh do
              let (_, vPad) := padToPow2E (Array.ofFn (n := st.totalTokens) fun ⟨j, _⟩ =>
                intToE ((pastLKV.values.entry j).entry (g * dh + c)))
              let claimedPastMix := innerProdE ePad vPad
              let tr1 := tr.absorbBytes "attn.val.meta"
                (u64ToLEBytes l.toUInt64 ++ u64ToLEBytes u.toUInt64 ++
                 u64ToLEBytes h.toUInt64 ++ u64ToLEBytes c.toUInt64)
              let (scProof, rv, _finalVal, tr2) := proveSumcheck tr1 ePad vPad
              let claimedValEval := evalMLE vPad rv
              proofs := proofs.push
                { layer := l
                  queryPos := u
                  head := h
                  dim := c
                  claimedPastMix := claimedPastMix
                  claimedValEval := claimedValEval
                  sumcheck := scProof }
              tr := tr2
      return (proofs, tr)
    -- 3. Folded KV opening binding past value rows to `SessionState.kvBlocks`
    let colVars := kvColVars s.keyValueWidth
    let (valPoint, trForValOpen) := Id.run do
      let mut pts : Array E := #[]
      let mut tr := trAfterVals
      for _ in List.range colVars do
        let (ri, tr') := tr.challengeE "attn.valRow.r"
        pts := pts.push ri
        tr := tr'
      return (pts, tr)
    let valRowIndices := pastBlocks.map fun blk =>
      kvBlockRowIndex blk.commitment.tokenCount 0 true 0
    let (valRowOpen, trFinal) :=
      proveFoldedKVOpening trAfterVals pastBlocks valRowIndices valPoint numQueries
    let _ := trForValOpen
    let proof : AttnTurnProof :=
      { turnIndex := st.turnsVerified
        chunkLen := chunkLen
        pastLen := st.totalTokens
        newKVCommit := newCommit
        scoreProofs := scoreProofs
        valueMixProofs := valProofs
        valueRowOpening := valRowOpen
        valueRowPoint := valPoint
        receipt? := receipt?
        turnSeal := trFinal.seal }
    (proof, newProverBlk, pub)

end KVProve
