import KVProve.WeightCommit
import KVProve.Lookup
import KVProve.AttnProof

/-!
# Full-Layer Proving & Verification (`KVProve/LayerProof.lean`)

Implements full-layer zero-trust proving and verification for every equation of
`IntegerModel.Model` on a newly appended turn chunk `chunkLen` starting at `pastLen`:
- **Round 1 (Protocol Contract & Verifier):**
  - `RMSNormProof` & `verifyRMSNormChunk` (sum-of-squares Sumcheck, exact `isqrt`, `normOk`,
    `fits16` LogUp, 12-bit clamp LogUp)
  - `LayerTurnProof` & `verifyLayerTurn` enforcing:
    1. Pre-attention RMSNorm + `fits16` + 12-bit clamp LogUp
    2. `Wq, Wk, Wv` batched MatMul Sumchecks with weight openings against `WeightCommitment.root` (`C_M`)
    3. RoPE rotation at absolute position `pastLen + u` + `roundShift` + `fits16` + 12-bit clamp LogUp
    4. Cross-turn attention (`Sumcheck` + `FoldedKVOpeningProof` against `SessionState.kvBlocks`)
       + intra-turn causal attention + softmax `EX` LogUp + cross-turn value-mix binding
    5. `Wo` batched MatMul Sumcheck against `C_M` + residual addition
    6. Pre-FFN RMSNorm + `W_gate`, `W_up` batched MatMul Sumchecks against `C_M` + `SiLU` LogUp
       + `fits16` / `highPart` range checks + elementwise multiply + `W_down` batched MatMul
       Sumcheck against `C_M` + residual addition
- **Round 2 (Prover):**
  - `proveRMSNormChunk` and `proveLayerTurn` generating full-layer proofs directly from
    `firstLayersChunk` traces, `ProverWeights`, and warm `pastBlocks : Array ProverKVBlock`.
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Matrix Conversion Helpers -/

/-- Convert an integer `Matrix` (`rows × cols`) to `Array (Array E)`. -/
def matrixToE (m : Matrix) : Array (Array E) :=
  m.map fun row => row.map intToE

/-- Flatten a `Matrix` into a 1D `Array Int`. -/
def flattenMatrix (m : Matrix) : Array Int :=
  m.foldl (fun acc row => acc ++ row) #[]

/-- Pair up two identically-shaped matrices elementwise into `Array (Int × Int)`. -/
def zipMatrices (a b : Matrix) : Array (Int × Int) :=
  Id.run do
    let mut out : Array (Int × Int) := #[]
    for u in List.range a.size do
      let ra := a.entry u
      let rb := b.entry u
      for k in List.range ra.size do
        out := out.push (ra.entry k, rb.entry k)
    return out

/-! ## 2. RMSNorm Proof & Verifier / Prover -/

/-- Proof of `rmsNorm bits shift eps` across all `chunkLen` rows of a stream matrix. -/
structure RMSNormProof where
  sumSquares : Array Int
  roots : Array Int
  reciprocals : Array Int
  quotients : Matrix
  out : Matrix
  /-- One degree-2 sumcheck per row proving `∑_k x[k] * x[k] == sumSquares[u]`. -/
  sqSumchecks : Array SumcheckProof
  /-- LogUp `fits16` proof covering all entries of `quotients`. -/
  fits16Proof : Fits16LogUpProof
  /-- LogUp 12-bit clamp proof covering all `(quotient, out)` pairs. -/
  clampProof : ActiveTableLogUpProof
  deriving Inhabited

/-- **Round 1 Verifier (`verifyRMSNormChunk`):** Verify `rmsNorm bits shift eps` and `normOk`
    on every row of `xIn` (zero access to weights or raw trace). -/
def verifyRMSNormChunk (tr : Transcript) (bits shift : Nat) (eps : Int)
    (xIn : Matrix) (proof : RMSNormProof) : Option Transcript :=
  let m := xIn.size
  if proof.sumSquares.size != m || proof.roots.size != m ||
     proof.reciprocals.size != m || proof.quotients.size != m ||
     proof.out.size != m || proof.sqSumchecks.size != m then
    none
  else
    let rowsRes : Option Transcript :=
      (List.range m).foldl (fun accOpt u =>
        match accOpt with
        | none => none
        | some t =>
          let row := xIn.entry u
          let d := row.size
          let qRow := proof.quotients.entry u
          let oRow := proof.out.entry u
          let vx := proof.sumSquares.getD u 0
          let rt := proof.roots.getD u 0
          let rc := proof.reciprocals.getD u 0
          if qRow.size != d || oRow.size != d then
            none
          else if !(0 ≤ vx && vx + eps < 2 ^ 78 && 1 ≤ rt &&
                    rt * rt ≤ vx + eps && vx + eps < (rt + 1) * (rt + 1) &&
                    rc == (2 ^ bits + rt / 2) / rt) then
            none
          else
            let qOk := (List.range d).all fun k =>
              qRow.entry k == roundShift (row.entry k * rc) shift
            if !qOk then
              none
            else
              let (v, xPad) := padToPow2E (row.map intToE)
              let t1 := t.absorbBytes "norm.row" (eArrayToBytes xPad)
              match verifySumcheck t1 v (intToE vx) (proof.sqSumchecks.getD u default) with
              | none => none
              | some (r, finalClaim, t2) =>
                let xEval := evalMLE xPad r
                if finalClaim == mulE xEval xEval then some t2 else none)
        (some tr)
    match rowsRes with
    | none => none
    | some tr1 =>
      match verifyFits16LogUp tr1 (flattenMatrix proof.quotients) proof.fits16Proof with
      | none => none
      | some tr2 =>
        verifyClampLogUp tr2 activationBound (zipMatrices proof.quotients proof.out)
          proof.clampProof

/-- **Round 2 Prover (`proveRMSNormChunk`):** Generate an `RMSNormProof` from `norms : Array Norm`. -/
def proveRMSNormChunk (tr : Transcript) (xIn : Matrix) (norms : Array Norm) :
    RMSNormProof × Transcript :=
  let sumSquares := norms.map (·.sumSquares)
  let roots := norms.map (·.root)
  let reciprocals := norms.map (·.reciprocal)
  let quotients := norms.map (·.quotient)
  let out := norms.map (·.out)
  let (sqSCs, tr1) := Id.run do
    let mut scs : Array SumcheckProof := #[]
    let mut t := tr
    for u in List.range xIn.size do
      let (_, xPad) := padToPow2E ((xIn.entry u).map intToE)
      let t1 := t.absorbBytes "norm.row" (eArrayToBytes xPad)
      let (sc, _, _, t2) := proveSumcheck t1 xPad xPad
      scs := scs.push sc
      t := t2
    return (scs, t)
  let (f16, tr2) := proveFits16LogUp tr1 (flattenMatrix quotients)
  let (clp, tr3) := proveClampLogUp tr2 (zipMatrices quotients out)
  ({ sumSquares, roots, reciprocals, quotients, out, sqSumchecks := sqSCs,
     fits16Proof := f16, clampProof := clp }, tr3)

/-! ## 3. Cross-Turn Value-Row Folded Binding Proof -/

/-- Folded KV opening proof for one `step < maxTokInBlock` binding past value rows
    `V_{b, tok}` across all past blocks `b` at a shared evaluation point `rCol`. -/
structure CrossValueRowStepProof where
  step : Nat
  kvOpening : FoldedKVOpeningProof
  deriving Inhabited

/-- Per-head attention witness for position `u`, query head `h`. -/
structure HeadWitness where
  scores : IntegerVector
  top : Int
  distances : IntegerVector
  exponentials : IntegerVector
  total : Int
  /-- Full KV-width past value mix `∑_{j < pastLen} e_j · V_j` (length `kvWidth`). -/
  pastMixFull : IntegerVector
  mix : IntegerVector
  out : IntegerVector
  deriving Inhabited

/-! ## 4. Full-Layer Proof Type (`LayerTurnProof`) -/

/-- Complete zero-trust proof for one dense GQA transformer layer `l` on a chunk of `chunkLen`
    tokens starting at absolute position `pastLen`. -/
structure LayerTurnProof where
  layerIdx : Nat
  -- 1. Pre-attention RMSNorm
  attnNorm : RMSNormProof
  -- 2. Q, K, V MatMul Sumchecks against `C_M`
  queryProducts : Matrix
  keyProducts : Matrix
  valueProducts : Matrix
  wqProof : BatchMatMulProof
  wkProof : BatchMatMulProof
  wvProof : BatchMatMulProof
  -- 3. RoPE + shift + fits16 + 12-bit clamp
  wideQuery : Matrix
  wideKey : Matrix
  wideValue : Matrix
  query : Matrix
  key : Matrix
  value : Matrix
  qkvFits16Proof : Fits16LogUpProof
  qkvClampProof : ActiveTableLogUpProof
  -- 4. Causal attention (cross-turn + intra-turn) + EX softmax LogUp
  heads : Array (Array HeadWitness)
  crossScoreProofs : Array CrossScoreStepProof
  crossValRowProofs : Array CrossValueRowStepProof
  exLogUp : LogUpProof
  -- 5. Wo MatMul Sumcheck against `C_M` + residual
  woProducts : Matrix
  woProof : BatchMatMulProof
  attnOut : Matrix
  -- 6. Pre-FFN RMSNorm + FFN (W_gate, W_up, SiLU, W_down) + residual
  ffnNorm : RMSNormProof
  gateProducts : Matrix
  upProducts : Matrix
  wGateProof : BatchMatMulProof
  wUpProof : BatchMatMulProof
  activation : Matrix
  up : Matrix
  ffnFits16Proof : Fits16LogUpProof
  siluLogUp : ActiveTableLogUpProof
  downProducts : Matrix
  wDownProof : BatchMatMulProof
  layerOut : Matrix
  deriving Inhabited

/-! ## 5. Round 1 — Full-Layer Verifier (`verifyLayerTurn`) -/

/-- **Round 1 Verifier (`verifyLayerTurn`):** Verify every single step of dense GQA layer `l`
    on `xIn` starting at `pastLen`, checking all weight openings against `wc.root` (`C_M`),
    all past KV reads against `st.kvBlocks`, and all non-linearities/range checks via LogUp.
    Returns `some (layerOut, newLayerKV, tr')` on accept, `none` on reject. -/
def verifyLayerTurn (s : Settings) (tables : Tables) (wc : WeightCommitment)
    (st : SessionState) (l : Nat) (xIn : Matrix) (numQueries : Nat)
    (tr : Transcript) (proof : LayerTurnProof) : Option (Matrix × LayerKV × Transcript) :=
  let m := xIn.size
  let pastLen := st.totalTokens
  let p := s.perLayer.entry l
  let dh := s.headDim
  let gqaRatio := s.queryHeads / s.keyValueHeads
  if proof.layerIdx != l || s.isMixture l then
    none
  else
    -- Step 1: Pre-attention RMSNorm
    match verifyRMSNormChunk tr p.attentionBits p.attentionShift p.attentionEps xIn proof.attnNorm with
    | none => none
    | some tr1 =>
      let aE := matrixToE proof.attnNorm.out
      -- Step 2: Wq, Wk, Wv MatMul Sumchecks against `C_M`
      match verifyBatchMatMul tr1 wc (weightMatrixIndex s.layers .wq l)
              s.width s.queryWidth aE (matrixToE proof.queryProducts) numQueries proof.wqProof with
      | none => none
      | some tr2 =>
        match verifyBatchMatMul tr2 wc (weightMatrixIndex s.layers .wk l)
                s.width s.keyValueWidth aE (matrixToE proof.keyProducts) numQueries proof.wkProof with
        | none => none
        | some tr3 =>
          match verifyBatchMatMul tr3 wc (weightMatrixIndex s.layers .wv l)
                  s.width s.keyValueWidth aE (matrixToE proof.valueProducts) numQueries proof.wvProof with
          | none => none
          | some tr4 =>
            -- Step 3: RoPE rotation at absolute position `pastLen + u` + shift + fits16 + 12-bit clamp
            let ropeShiftOk : Bool :=
              proof.wideQuery.size == m && proof.wideKey.size == m && proof.wideValue.size == m &&
              proof.query.size == m && proof.key.size == m && proof.value.size == m &&
              (List.range m).all fun u =>
                let absPos := pastLen + u
                let cosine :=
                  if p.rotary then tables.cosine.entry absPos
                  else tabulate (dh / 2) fun _ => 2 ^ s.rotaryScale
                let sine :=
                  if p.rotary then tables.sine.entry absPos
                  else tabulate (dh / 2) fun _ => 0
                let rotQ := rotate cosine sine dh (proof.queryProducts.entry u)
                let rotK := rotate cosine sine dh (proof.keyProducts.entry u)
                let expWQ := rotQ.map fun e => roundShift e p.queryShift
                let expWK := rotK.map fun e => roundShift e p.keyShift
                let expWV := (proof.valueProducts.entry u).map fun e => roundShift e p.valueShift
                proof.wideQuery.entry u == expWQ &&
                proof.wideKey.entry u == expWK &&
                proof.wideValue.entry u == expWV
            if !ropeShiftOk then
              none
            else
              let allWideQKV :=
                flattenMatrix proof.wideQuery ++ flattenMatrix proof.wideKey ++ flattenMatrix proof.wideValue
              match verifyFits16LogUp tr4 allWideQKV proof.qkvFits16Proof with
              | none => none
              | some tr5 =>
                let qkvClampPairs :=
                  zipMatrices proof.wideQuery proof.query ++
                  zipMatrices proof.wideKey proof.key ++
                  zipMatrices proof.wideValue proof.value
                match verifyClampLogUp tr5 activationBound qkvClampPairs proof.qkvClampProof with
                | none => none
                | some tr6 =>
                  -- Step 4: Causal Attention (Cross-Turn + Intra-Turn)
                  if proof.heads.size != m then
                    none
                  else
                    let numBlocks := st.kvBlocks.size
                    let colVars := kvColVars s.keyValueWidth
                    let paddedW := kvPaddedWidth s.keyValueWidth
                    let maxTokInBlock :=
                      st.kvBlocks.foldl (fun mx blk => max mx blk.tokenCount) 0
                    -- 4a: Verify cross-turn key scores against `st.kvBlocks`
                    let crossScoreRes : Option Transcript :=
                      if numBlocks == 0 then
                        if proof.crossScoreProofs.size == 0 then some tr6 else none
                      else
                        let expectedCount := m * s.queryHeads * maxTokInBlock
                        if proof.crossScoreProofs.size != expectedCount then
                          none
                        else
                          (List.range expectedCount).foldl (fun accOpt idx =>
                            match accOpt with
                            | none => none
                            | some t =>
                              let sp := proof.crossScoreProofs.getD idx default
                              let u := idx / (s.queryHeads * maxTokInBlock)
                              let rem := idx % (s.queryHeads * maxTokInBlock)
                              let h := rem / maxTokInBlock
                              let step := rem % maxTokInBlock
                              if sp.layer != l || sp.queryPos != u || sp.head != h ||
                                 sp.claimedScores.size != numBlocks then
                                none
                              else
                                -- Check rowIndices match layer `l` key rows for each past block
                                let rowsMatch := (List.range numBlocks).all fun b =>
                                  let blk := st.kvBlocks.getD b default
                                  let tok := min step (blk.tokenCount - 1)
                                  let expRow := kvBlockRowIndex blk.tokenCount l false tok
                                  sp.kvOpening.rowIndices.getD b 0 == expRow &&
                                  (sp.claimedScores.getD b zeroE ==
                                    intToE (((proof.heads.getD u #[]).getD h default).scores.entry
                                      (blk.startPos + tok)))
                                if !rowsMatch then
                                  none
                                else
                                  let t1 := t.absorbBytes "layer.score.meta"
                                    (u64ToLEBytes l.toUInt64 ++ u64ToLEBytes u.toUInt64 ++
                                     u64ToLEBytes h.toUInt64 ++ u64ToLEBytes step.toUInt64)
                                  let (gamma, t2) := t1.challengeE "layer.score.gamma"
                                  let foldedScore := foldPowersE gamma sp.claimedScores
                                  match verifySumcheck t2 colVars foldedScore sp.sumcheck with
                                  | none => none
                                  | some (r, finalClaim, t3) =>
                                    match verifyFoldedKVOpening t3 st.kvBlocks r numQueries sp.kvOpening with
                                    | none => none
                                    | some t4 =>
                                      let qPad := embedQueryForKVHead s (proof.query.entry u) h
                                      let qEval := evalMLE qPad r
                                      let kFoldEval := foldPowersE gamma sp.kvOpening.claimedEvals
                                      if finalClaim == mulE qEval kFoldEval then some t4 else none)
                            (some tr6)
                    match crossScoreRes with
                    | none => none
                    | some tr7 =>
                      -- 4b: Verify cross-turn value-mix binding against `st.kvBlocks`
                      let crossValRes : Option Transcript :=
                        if numBlocks == 0 then
                          if proof.crossValRowProofs.size != 0 then none
                          else
                            let zeroPastOk := (List.range m).all fun u =>
                              (List.range s.queryHeads).all fun h =>
                                let hw := (proof.heads.getD u #[]).getD h default
                                hw.pastMixFull.size == s.keyValueWidth &&
                                hw.pastMixFull.all fun v => v == 0
                            if zeroPastOk then some tr7 else none
                        else
                          if proof.crossValRowProofs.size != maxTokInBlock then
                            none
                          else
                            -- Absorb all `pastMixFull` claims and draw random `rValCol ∈ E^colVars`
                            let tr7a := (List.range m).foldl (fun t u =>
                              (List.range s.queryHeads).foldl (fun t' h =>
                                let hw := (proof.heads.getD u #[]).getD h default
                                t'.absorbBytes "layer.valMix"
                                  (eArrayToBytes (hw.pastMixFull.map intToE))) t) tr7
                            let (rValCol, tr7b) := challengeVecE tr7a "layer.val.rCol" colVars
                            -- Verify folded KV opening for every `step < maxTokInBlock` at `rValCol`
                            let valOpenRes : Option (Array (Array E) × Transcript) :=
                              (List.range maxTokInBlock).foldl (fun accOpt step =>
                                match accOpt with
                                | none => none
                                | some (evalsByStep, t) =>
                                  let vp := proof.crossValRowProofs.getD step default
                                  let rowsMatch := vp.step == step &&
                                    (List.range numBlocks).all fun b =>
                                      let blk := st.kvBlocks.getD b default
                                      let tok := min step (blk.tokenCount - 1)
                                      vp.kvOpening.rowIndices.getD b 0 ==
                                        kvBlockRowIndex blk.tokenCount l true tok
                                  if !rowsMatch then none
                                  else
                                    match verifyFoldedKVOpening t st.kvBlocks rValCol numQueries vp.kvOpening with
                                    | none => none
                                    | some t' => some (evalsByStep.push vp.kvOpening.claimedEvals, t'))
                                (some (#[], tr7b))
                            match valOpenRes with
                            | none => none
                            | some (vEvalsByStep, tr7c) =>
                              -- Check `evalMLE (pad pastMixFull) rValCol == ∑_{b, tok} e_{pos} * V_{b, tok}(rValCol)`
                              let mixCheckOk := (List.range m).all fun u =>
                                (List.range s.queryHeads).all fun h =>
                                  let hw := (proof.heads.getD u #[]).getD h default
                                  if hw.pastMixFull.size != s.keyValueWidth then false
                                  else
                                    let pmPad := Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
                                      if c < s.keyValueWidth then intToE (hw.pastMixFull.entry c) else zeroE
                                    let lhs := evalMLE pmPad rValCol
                                    let rhs := (List.range numBlocks).foldl (fun accB b =>
                                      let blk := st.kvBlocks.getD b default
                                      (List.range blk.tokenCount).foldl (fun accT tok =>
                                        let pos := blk.startPos + tok
                                        let eVal := intToE (hw.exponentials.entry pos)
                                        let vEval := (vEvalsByStep.getD tok #[]).getD b zeroE
                                        addE accT (mulE eVal vEval)) accB) zeroE
                                    lhs == rhs
                              if mixCheckOk then some tr7c else none
                      match crossValRes with
                      | none => none
                      | some tr8 =>
                        -- 4c: Verify intra-turn scores, softmax top/dist/total, intra-turn value mix, and head out
                        let exPairsAndOk : Option (Array (Int × Int)) := Id.run do
                          let mut exPairs : Array (Int × Int) := #[]
                          let exCap : Int := Int.ofNat tables.exponential.size
                          for u in List.range m do
                            let hsAtU := proof.heads.getD u #[]
                            if hsAtU.size != s.queryHeads then return none
                            let seqLen := pastLen + u + 1
                            for h in List.range s.queryHeads do
                              let hw := hsAtU.getD h default
                              let g := h / gqaRatio
                              if hw.scores.size != seqLen || hw.distances.size != seqLen ||
                                 hw.exponentials.size != seqLen || hw.mix.size != dh ||
                                 hw.out.size != dh then
                                return none
                              -- Check intra-turn scores `j ∈ [pastLen, pastLen + u]`
                              for du in List.range (u + 1) do
                                let expS := sumOver dh fun c =>
                                  (proof.query.entry u).entry (h * dh + c) *
                                  (proof.key.entry du).entry (g * dh + c)
                                if hw.scores.entry (pastLen + du) != expS then return none
                              -- Check top, distances, EX pairs, total
                              let expTop := maxUpTo (fun j => hw.scores.entry j) (pastLen + u)
                              if hw.top != expTop then return none
                              let mut expTotal : Int := 0
                              for j in List.range seqLen do
                                let expDist := (hw.top - hw.scores.entry j) / 2 ^ p.softmaxShift
                                if hw.distances.entry j != expDist then return none
                                let clampedDist := if expDist < exCap then expDist else exCap
                                exPairs := exPairs.push (clampedDist, hw.exponentials.entry j)
                                expTotal := expTotal + hw.exponentials.entry j
                              if hw.total != expTotal || hw.total ≤ 0 then return none
                              -- Check mix = pastMix + intraMix, and out = (2*mix + total)/(2*total)
                              for c in List.range dh do
                                let intraC := sumOver (u + 1) fun du =>
                                  hw.exponentials.entry (pastLen + du) *
                                  (proof.value.entry du).entry (g * dh + c)
                                let expMix := hw.pastMixFull.entry (g * dh + c) + intraC
                                if hw.mix.entry c != expMix then return none
                                let expOut := (2 * expMix + hw.total) / (2 * hw.total)
                                if hw.out.entry c != expOut then return none
                          return some exPairs
                        match exPairsAndOk with
                        | none => none
                        | some exPairs =>
                          -- 4d: Verify softmax EX table via LogUp
                          match verifyExLogUp tr8 tables exPairs proof.exLogUp with
                          | none => none
                          | some tr9 =>
                            -- Step 5: Assemble `mixed`, verify `Wo` MatMul against `C_M` + residual
                            let mixed : Matrix := tabulate m fun u =>
                              tabulate s.queryWidth fun j =>
                                ((proof.heads.getD u #[]).getD (j / dh) default).out.entry (j % dh)
                            match verifyBatchMatMul tr9 wc (weightMatrixIndex s.layers .wo l)
                                    s.queryWidth s.width (matrixToE mixed)
                                    (matrixToE proof.woProducts) numQueries proof.woProof with
                            | none => none
                            | some tr10 =>
                              let attnOutOk :=
                                proof.attnOut.size == m &&
                                (List.range m).all fun u =>
                                  let expAdd := (proof.woProducts.entry u).map fun e =>
                                    roundShift e p.outputShift
                                  proof.attnOut.entry u == addVectors (xIn.entry u) expAdd
                              if !attnOutOk then
                                none
                              else
                                -- Step 6: Pre-FFN RMSNorm + Dense FFN
                                match verifyRMSNormChunk tr10 p.feedForwardBits p.feedForwardShift
                                        p.feedForwardEps proof.attnOut proof.ffnNorm with
                                | none => none
                                | some tr11 =>
                                  let mE := matrixToE proof.ffnNorm.out
                                  match verifyBatchMatMul tr11 wc (weightMatrixIndex s.layers .wGate l)
                                          s.width s.hidden mE (matrixToE proof.gateProducts)
                                          numQueries proof.wGateProof with
                                  | none => none
                                  | some tr12 =>
                                    match verifyBatchMatMul tr12 wc (weightMatrixIndex s.layers .wUp l)
                                            s.width s.hidden mE (matrixToE proof.upProducts)
                                            numQueries proof.wUpProof with
                                    | none => none
                                    | some tr13 =>
                                      -- Check gate decomposition, highPart range, up shift, SiLU LogUp
                                      let ffnPrep : Option (Array Int × Array (Int × Int) × Matrix) := Id.run do
                                        if proof.activation.size != m || proof.up.size != m then
                                          return none
                                        let mut fits16Vals : Array Int := #[]
                                        let mut siluPairs : Array (Int × Int) := #[]
                                        let mut gatedRows : Array IntegerVector := #[]
                                        for u in List.range m do
                                          let gProd := proof.gateProducts.entry u
                                          let uProd := proof.upProducts.entry u
                                          let actRow := proof.activation.entry u
                                          let upRow := proof.up.entry u
                                          if gProd.size != s.hidden || uProd.size != s.hidden ||
                                             actRow.size != s.hidden || upRow.size != s.hidden then
                                            return none
                                          let mut gatedRow : Array Int := #[]
                                          for j in List.range s.hidden do
                                            let wg := roundShift (gProd.entry j) p.gateShift
                                            let lo := balancedLowByte wg
                                            let gh := (wg - lo) / 256
                                            if !(-16384 ≤ gh && gh ≤ 16383) then return none
                                            let ch := clamp gh 127
                                            let k := 256 * ch + lo
                                            let expUp := roundShift (uProd.entry j) p.upShift
                                            if upRow.entry j != expUp then return none
                                            fits16Vals := fits16Vals.push gh
                                            fits16Vals := fits16Vals.push expUp
                                            siluPairs := siluPairs.push (k, actRow.entry j)
                                            gatedRow := gatedRow.push (actRow.entry j * expUp)
                                          gatedRows := gatedRows.push gatedRow
                                        return some (fits16Vals, siluPairs, gatedRows)
                                      match ffnPrep with
                                      | none => none
                                      | some (ffnF16Vals, siluPairs, gatedMat) =>
                                        match verifyFits16LogUp tr13 ffnF16Vals proof.ffnFits16Proof with
                                        | none => none
                                        | some tr14 =>
                                          match verifySiluLogUp tr14 tables siluPairs proof.siluLogUp with
                                          | none => none
                                          | some tr15 =>
                                            match verifyBatchMatMul tr15 wc (weightMatrixIndex s.layers .wDown l)
                                                    s.hidden s.width (matrixToE gatedMat)
                                                    (matrixToE proof.downProducts) numQueries proof.wDownProof with
                                            | none => none
                                            | some tr16 =>
                                              let layerOutOk :=
                                                proof.layerOut.size == m &&
                                                (List.range m).all fun u =>
                                                  let expAdd := (proof.downProducts.entry u).map fun e =>
                                                    roundShift e p.downShift
                                                  proof.layerOut.entry u ==
                                                    addVectors (proof.attnOut.entry u) expAdd
                                              if !layerOutOk then
                                                none
                                              else
                                                let newLKV : LayerKV :=
                                                  { keys := proof.key, values := proof.value }
                                                some (proof.layerOut, newLKV, tr16)

/-! ## 6. Round 2 — Full-Layer Prover (`proveLayerTurn`) -/

/-- **Round 2 Prover (`proveLayerTurn`):** Generate a `LayerTurnProof` for dense GQA layer `l`
    from the real `Layer` trace produced by `firstLayersChunk`, `ProverWeights`, and warm
    `pastBlocks : Array ProverKVBlock`. -/
def proveLayerTurn (s : Settings) (tables : Tables) (w : Weights) (pw : ProverWeights)
    (st : SessionState) (pastKV : KVCache) (pastBlocks : Array ProverKVBlock)
    (l : Nat) (lyr : Layer) (numQueries : Nat) (tr : Transcript) :
    LayerTurnProof × Transcript :=
  let m := lyr.input.size
  let pastLen := st.totalTokens
  let lw := w.perLayer.entry l
  let attn := lyr.attention
  -- Step 1: Pre-attention RMSNorm
  let (attnNormProof, tr1) := proveRMSNormChunk tr lyr.input attn.norm
  -- Step 2: Wq, Wk, Wv MatMul Sumchecks
  let aE := matrixToE attnNormProof.out
  let queryProducts := attn.projected.map (·.queryProducts)
  let keyProducts := attn.projected.map (·.keyProducts)
  let valueProducts := attn.norm.map fun nm => product nm.out lw.value s.keyValueWidth
  let (wqProof, tr2) :=
    proveBatchMatMul tr1 pw (weightMatrixIndex s.layers .wq l) aE (matrixToE queryProducts) numQueries
  let (wkProof, tr3) :=
    proveBatchMatMul tr2 pw (weightMatrixIndex s.layers .wk l) aE (matrixToE keyProducts) numQueries
  let (wvProof, tr4) :=
    proveBatchMatMul tr3 pw (weightMatrixIndex s.layers .wv l) aE (matrixToE valueProducts) numQueries
  -- Step 3: Q, K, V fits16 & 12-bit clamp LogUp
  let wideQuery := attn.projected.map (·.wideQuery)
  let wideKey := attn.projected.map (·.wideKey)
  let wideValue := attn.projected.map (·.wideValue)
  let query := attn.projected.map (·.query)
  let key := attn.projected.map (·.key)
  let value := attn.projected.map (·.value)
  let allWideQKV :=
    flattenMatrix wideQuery ++ flattenMatrix wideKey ++ flattenMatrix wideValue
  let (qkvFits16Proof, tr5) := proveFits16LogUp tr4 allWideQKV
  let qkvClampPairs :=
    zipMatrices wideQuery query ++ zipMatrices wideKey key ++ zipMatrices wideValue value
  let (qkvClampProof, tr6) := proveClampLogUp tr5 qkvClampPairs
  -- Build HeadWitnesses (including full-width pastMixFull)
  let pastLKV := pastKV.layers.entry l
  let heads : Array (Array HeadWitness) := Array.ofFn (n := m) fun ⟨u, _⟩ =>
    Array.ofFn (n := s.queryHeads) fun ⟨h, _⟩ =>
      let hd := (attn.heads.entry u).entry h
      let pastMixFull : IntegerVector := tabulate s.keyValueWidth fun k =>
        sumOver pastLen fun j => hd.exponentials.entry j * (pastLKV.values.entry j).entry k
      { scores := hd.scores
        top := hd.top
        distances := hd.distances
        exponentials := hd.exponentials
        total := hd.total
        pastMixFull := pastMixFull
        mix := hd.mix
        out := hd.out }
  -- Step 4a: Cross-turn key score proofs
  let paddedW := kvPaddedWidth s.keyValueWidth
  let colVars := kvColVars s.keyValueWidth
  let maxTokInBlock := pastBlocks.foldl (fun mx blk => max mx blk.commitment.tokenCount) 0
  let (crossScoreProofs, tr7) := Id.run do
    if pastBlocks.size == 0 then return (#[], tr6)
    let mut proofs : Array CrossScoreStepProof := #[]
    let mut t := tr6
    for u in List.range m do
      for h in List.range s.queryHeads do
        let qPad := embedQueryForKVHead s (query.entry u) h
        for step in List.range maxTokInBlock do
          let rowIndices := pastBlocks.map fun blk =>
            let tok := min step (blk.commitment.tokenCount - 1)
            kvBlockRowIndex blk.commitment.tokenCount l false tok
          let claimedScores := Array.ofFn (n := pastBlocks.size) fun ⟨b, _⟩ =>
            let blk := pastBlocks.getD b default
            let kRow := blk.rows.getD (rowIndices.getD b 0) #[]
            innerProdE qPad kRow
          let t1 := t.absorbBytes "layer.score.meta"
            (u64ToLEBytes l.toUInt64 ++ u64ToLEBytes u.toUInt64 ++
             u64ToLEBytes h.toUInt64 ++ u64ToLEBytes step.toUInt64)
          let (gamma, t2) := t1.challengeE "layer.score.gamma"
          let kComb := Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
            let entries := Array.ofFn (n := pastBlocks.size) fun ⟨b, _⟩ =>
              let blk := pastBlocks.getD b default
              (blk.rows.getD (rowIndices.getD b 0) #[]).getD c zeroE
            foldPowersE gamma entries
          let (sc, r, _, t3) := proveSumcheck t2 qPad kComb
          let (kvOpen, t4) := proveFoldedKVOpening t3 pastBlocks rowIndices r numQueries
          proofs := proofs.push
            { layer := l, queryPos := u, head := h,
              claimedScores := claimedScores, sumcheck := sc, kvOpening := kvOpen }
          t := t4
    return (proofs, t)
  -- Step 4b: Cross-turn value-row folded openings
  let (crossValRowProofs, tr8) := Id.run do
    if pastBlocks.size == 0 then return (#[], tr7)
    let mut t := tr7
    for u in List.range m do
      for h in List.range s.queryHeads do
        let hw := (heads.getD u #[]).getD h default
        t := t.absorbBytes "layer.valMix" (eArrayToBytes (hw.pastMixFull.map intToE))
    let (rValCol, t1) := challengeVecE t "layer.val.rCol" colVars
    let mut vProofs : Array CrossValueRowStepProof := #[]
    let mut tc := t1
    for step in List.range maxTokInBlock do
      let rowIndices := pastBlocks.map fun blk =>
        let tok := min step (blk.commitment.tokenCount - 1)
        kvBlockRowIndex blk.commitment.tokenCount l true tok
      let (kvOpen, tc') := proveFoldedKVOpening tc pastBlocks rowIndices rValCol numQueries
      vProofs := vProofs.push { step := step, kvOpening := kvOpen }
      tc := tc'
    return (vProofs, tc)
  -- Step 4d: Softmax EX LogUp
  let exPairs : Array (Int × Int) := Id.run do
    let mut arr : Array (Int × Int) := #[]
    let exCap : Int := Int.ofNat tables.exponential.size
    for u in List.range m do
      for h in List.range s.queryHeads do
        let hw := (heads.getD u #[]).getD h default
        for j in List.range hw.distances.size do
          let d := hw.distances.entry j
          let cd := if d < exCap then d else exCap
          arr := arr.push (cd, hw.exponentials.entry j)
    return arr
  let (exLogUp, tr9) := proveExLogUp tr8 tables exPairs
  -- Step 5: Wo MatMul Sumcheck + residual
  let woProducts := attn.mixed.map fun o => product o lw.output s.width
  let (woProof, tr10) :=
    proveBatchMatMul tr9 pw (weightMatrixIndex s.layers .wo l)
      (matrixToE attn.mixed) (matrixToE woProducts) numQueries
  -- Step 6: Pre-FFN RMSNorm + Dense FFN
  let ffnNorms := lyr.feedForward.map (·.norm)
  let (ffnNormProof, tr11) := proveRMSNormChunk tr10 attn.out ffnNorms
  let mE := matrixToE ffnNormProof.out
  let gateProducts := ffnNormProof.out.map fun row => product row lw.shared.gate s.hidden
  let upProducts := ffnNormProof.out.map fun row => product row lw.shared.up s.hidden
  let (wGateProof, tr12) :=
    proveBatchMatMul tr11 pw (weightMatrixIndex s.layers .wGate l) mE (matrixToE gateProducts) numQueries
  let (wUpProof, tr13) :=
    proveBatchMatMul tr12 pw (weightMatrixIndex s.layers .wUp l) mE (matrixToE upProducts) numQueries
  let activation := lyr.feedForward.map fun ff => ff.shared.activation
  let up := lyr.feedForward.map fun ff => ff.shared.up
  let (ffnF16Vals, siluPairs, gatedMat) := Id.run do
    let mut f16 : Array Int := #[]
    let mut sPairs : Array (Int × Int) := #[]
    let mut gRows : Array IntegerVector := #[]
    for u in List.range m do
      let units := (lyr.feedForward.entry u).shared
      let mut gRow : Array Int := #[]
      for j in List.range s.hidden do
        f16 := f16.push (units.highPart.entry j)
        f16 := f16.push (units.up.entry j)
        sPairs := sPairs.push (units.key.entry j, units.activation.entry j)
        gRow := gRow.push (units.activation.entry j * units.up.entry j)
      gRows := gRows.push gRow
    return (f16, sPairs, gRows)
  let (ffnFits16Proof, tr14) := proveFits16LogUp tr13 ffnF16Vals
  let (siluLogUp, tr15) := proveSiluLogUp tr14 siluPairs
  let downProducts := gatedMat.map fun row => product row lw.shared.down s.width
  let (wDownProof, tr16) :=
    proveBatchMatMul tr15 pw (weightMatrixIndex s.layers .wDown l)
      (matrixToE gatedMat) (matrixToE downProducts) numQueries
  let proof : LayerTurnProof :=
    { layerIdx := l
      attnNorm := attnNormProof
      queryProducts, keyProducts, valueProducts
      wqProof, wkProof, wvProof
      wideQuery, wideKey, wideValue, query, key, value
      qkvFits16Proof, qkvClampProof
      heads, crossScoreProofs, crossValRowProofs, exLogUp
      woProducts, woProof, attnOut := attn.out
      ffnNorm := ffnNormProof
      gateProducts, upProducts, wGateProof, wUpProof
      activation, up, ffnFits16Proof, siluLogUp
      downProducts, wDownProof, layerOut := lyr.out }
  (proof, tr16)

/-! ## 7. Milestone 3.1b — RLC-Fused & LSM-Compacted `F`-Native Layer Proof (`LayerTurnProofM31`) -/

/-- Cross-turn key score step proof over compacted LSM `F`-native KV blocks. -/
structure CrossScoreStepProofM31 where
  layer : Nat
  queryPos : Nat
  head : Nat
  /-- Per-active-block `gammaSub`-folded score claims (length `kvState.blocks.size = popcount pastTurns`). -/
  claimedScores : Array E
  sumcheck : SumcheckProof
  kvOpening : FLeafFoldedKVOpeningProof
  deriving Inhabited

/-- Cross-turn value-row step proof over compacted LSM `F`-native KV blocks. -/
structure CrossValueRowStepProofM31 where
  step : Nat
  kvOpening : FLeafFoldedKVOpeningProof
  deriving Inhabited

/-- Milestone 3.1b optimized dense GQA layer proof:
    - RLC-fused `RLCQKVProof` (`Wq, Wk, Wv` in 1 Sumcheck instead of 3)
    - RLC-fused `RLCGateUpProof` (`W_gate, W_up` in 1 Sumcheck instead of 2)
    - Total 4 MatMul Sumchecks/layer instead of 7 (42.9% reduction)
    - `F`-native 8-byte folded KV openings over `CompactedKVState` (`popcount pastTurns` roots). -/
structure LayerTurnProofM31 where
  layerIdx : Nat
  attnNorm : RMSNormProof
  queryProducts : Matrix
  keyProducts : Matrix
  valueProducts : Matrix
  qkvProof : RLCQKVProof
  wideQuery : Matrix
  wideKey : Matrix
  wideValue : Matrix
  query : Matrix
  key : Matrix
  value : Matrix
  qkvFits16Proof : Fits16LogUpProof
  qkvClampProof : ActiveTableLogUpProof
  heads : Array (Array HeadWitness)
  crossScoreProofs : Array CrossScoreStepProofM31
  crossValRowProofs : Array CrossValueRowStepProofM31
  exLogUp : LogUpProof
  woProducts : Matrix
  woProof : BatchMatMulProof
  attnOut : Matrix
  ffnNorm : RMSNormProof
  gateProducts : Matrix
  upProducts : Matrix
  gateUpProof : RLCGateUpProof
  activation : Matrix
  up : Matrix
  ffnFits16Proof : Fits16LogUpProof
  siluLogUp : ActiveTableLogUpProof
  downProducts : Matrix
  wDownProof : BatchMatMulProof
  layerOut : Matrix
  deriving Inhabited

/-- **Milestone 3.1b Verifier (`verifyLayerTurnM31`):** Verify layer `l` using RLC-fused MatMul
    Sumchecks (4/layer) and `F`-native 8-byte folded KV openings against `kvState : CompactedKVState`. -/
def verifyLayerTurnM31 (s : Settings) (tables : Tables) (wc : WeightCommitment)
    (kvState : CompactedKVState) (pastLen : Nat) (l : Nat) (xIn : Matrix) (numQueries : Nat)
    (tr : Transcript) (proof : LayerTurnProofM31) : Option (Matrix × LayerKV × Transcript) :=
  let m := xIn.size
  let p := s.perLayer.entry l
  let dh := s.headDim
  let gqaRatio := s.queryHeads / s.keyValueHeads
  if proof.layerIdx != l || s.isMixture l then
    none
  else
    -- Step 1: Pre-attention RMSNorm
    match verifyRMSNormChunk tr p.attentionBits p.attentionShift p.attentionEps xIn proof.attnNorm with
    | none => none
    | some tr1 =>
      let aE := matrixToE proof.attnNorm.out
      -- Step 2: Single RLC-fused Q/K/V MatMul Sumcheck against `C_M`
      match verifyRLCQKV tr1 wc
              (weightMatrixIndex s.layers .wq l)
              (weightMatrixIndex s.layers .wk l)
              (weightMatrixIndex s.layers .wv l)
              s.width s.queryWidth s.keyValueWidth
              aE (matrixToE proof.queryProducts) (matrixToE proof.keyProducts)
              (matrixToE proof.valueProducts) numQueries proof.qkvProof with
      | none => none
      | some tr4 =>
        -- Step 3: RoPE rotation at absolute position `pastLen + u` + shift + fits16 + 12-bit clamp
        let ropeShiftOk : Bool :=
          proof.wideQuery.size == m && proof.wideKey.size == m && proof.wideValue.size == m &&
          proof.query.size == m && proof.key.size == m && proof.value.size == m &&
          (List.range m).all fun u =>
            let absPos := pastLen + u
            let cosine :=
              if p.rotary then tables.cosine.entry absPos
              else tabulate (dh / 2) fun _ => 2 ^ s.rotaryScale
            let sine :=
              if p.rotary then tables.sine.entry absPos
              else tabulate (dh / 2) fun _ => 0
            let rotQ := rotate cosine sine dh (proof.queryProducts.entry u)
            let rotK := rotate cosine sine dh (proof.keyProducts.entry u)
            let expWQ := rotQ.map fun e => roundShift e p.queryShift
            let expWK := rotK.map fun e => roundShift e p.keyShift
            let expWV := (proof.valueProducts.entry u).map fun e => roundShift e p.valueShift
            proof.wideQuery.entry u == expWQ &&
            proof.wideKey.entry u == expWK &&
            proof.wideValue.entry u == expWV
        if !ropeShiftOk then
          none
        else
          let allWideQKV :=
            flattenMatrix proof.wideQuery ++ flattenMatrix proof.wideKey ++ flattenMatrix proof.wideValue
          match verifyFits16LogUp tr4 allWideQKV proof.qkvFits16Proof with
          | none => none
          | some tr5 =>
            let qkvClampPairs :=
              zipMatrices proof.wideQuery proof.query ++
              zipMatrices proof.wideKey proof.key ++
              zipMatrices proof.wideValue proof.value
            match verifyClampLogUp tr5 activationBound qkvClampPairs proof.qkvClampProof with
            | none => none
            | some tr6 =>
              -- Step 4: Causal Attention against `kvState : CompactedKVState`
              if proof.heads.size != m then
                none
              else
                let numBlocks := kvState.blocks.size
                let colVars := kvColVars s.keyValueWidth
                let paddedW := kvPaddedWidth s.keyValueWidth
                let chunkPerTurn :=
                  if h0 : 0 < numBlocks then
                    let b0 := kvState.blocks[0]'h0
                    if b0.turnSpan == 0 then 0 else b0.commitment.tokenCount / b0.turnSpan
                  else 0
                let turnStride := s.layers * 2 * chunkPerTurn
                -- 4a: Verify cross-turn key scores against compacted `kvState.blocks`
                let crossScoreRes : Option Transcript :=
                  if numBlocks == 0 then
                    if proof.crossScoreProofs.size == 0 then some tr6 else none
                  else
                    let expectedCount := m * s.queryHeads * chunkPerTurn
                    if proof.crossScoreProofs.size != expectedCount then
                      none
                    else
                      (List.range expectedCount).foldl (fun accOpt idx =>
                        match accOpt with
                        | none => none
                        | some t =>
                          let sp := proof.crossScoreProofs.getD idx default
                          let u := idx / (s.queryHeads * chunkPerTurn)
                          let rem := idx % (s.queryHeads * chunkPerTurn)
                          let h := rem / chunkPerTurn
                          let step := rem % chunkPerTurn
                          if sp.layer != l || sp.queryPos != u || sp.head != h ||
                             sp.claimedScores.size != numBlocks then
                            none
                          else
                            let t1 := t.absorbBytes "layer31.score.meta"
                              (u64ToLEBytes l.toUInt64 ++ u64ToLEBytes u.toUInt64 ++
                               u64ToLEBytes h.toUInt64 ++ u64ToLEBytes step.toUInt64)
                            let (gammaSub, t1a) := t1.challengeE "layer31.score.gammaSub"
                            let (gammaBlk, t2) := t1a.challengeE "layer31.score.gammaBlk"
                            let expBaseRow := kvBlockRowIndex chunkPerTurn l false step
                            let rowsMatch := (List.range numBlocks).all fun b =>
                              let lsm := kvState.blocks.getD b default
                              let blk := lsm.commitment
                              let subScores := Array.ofFn (n := lsm.turnSpan) fun ⟨sub, _⟩ =>
                                intToE (((proof.heads.getD u #[]).getD h default).scores.entry
                                  (blk.startPos + sub * chunkPerTurn + step))
                              sp.kvOpening.rowIndices.getD b 0 == expBaseRow &&
                              sp.claimedScores.getD b zeroE == foldPowersE gammaSub subScores
                            if !rowsMatch then
                              none
                            else
                              let foldedScore := foldPowersE gammaBlk sp.claimedScores
                              match verifySumcheck t2 colVars foldedScore sp.sumcheck with
                              | none => none
                              | some (r, finalClaim, t3) =>
                                match verifyFLeafSubFoldedKVOpening t3 kvState.blocks
                                        turnStride gammaSub r numQueries sp.kvOpening with
                                | none => none
                                | some t4 =>
                                  let qPad := embedQueryForKVHead s (proof.query.entry u) h
                                  let qEval := evalMLE qPad r
                                  let kFoldEval := foldPowersE gammaBlk sp.kvOpening.claimedEvals
                                  if finalClaim == mulE qEval kFoldEval then some t4 else none)
                        (some tr6)
                match crossScoreRes with
                | none => none
                | some tr7 =>
                  -- 4b: Verify cross-turn value-mix binding against compacted `kvState.blocks`
                  let crossValRes : Option Transcript :=
                    if numBlocks == 0 then
                      if proof.crossValRowProofs.size != 0 then none
                      else
                        let zeroPastOk := (List.range m).all fun u =>
                          (List.range s.queryHeads).all fun h =>
                            let hw := (proof.heads.getD u #[]).getD h default
                            hw.pastMixFull.size == s.keyValueWidth &&
                            hw.pastMixFull.all fun v => v == 0
                        if zeroPastOk then some tr7 else none
                    else
                      if proof.crossValRowProofs.size != chunkPerTurn then
                        none
                      else
                        let tr7a := (List.range m).foldl (fun t u =>
                          (List.range s.queryHeads).foldl (fun t' h =>
                            let hw := (proof.heads.getD u #[]).getD h default
                            t'.absorbBytes "layer31.valMix"
                              (eArrayToBytes (hw.pastMixFull.map intToE))) t) tr7
                        let (rValCol, tr7b) := challengeVecE tr7a "layer31.val.rCol" colVars
                        let valOpenRes : Option (Array (Array E) × Transcript) :=
                          (List.range chunkPerTurn).foldl (fun accOpt step =>
                            match accOpt with
                            | none => none
                            | some (evalsByStep, t) =>
                              let vp := proof.crossValRowProofs.getD step default
                              if vp.step != step then none
                              else
                                let baseRow := kvBlockRowIndex chunkPerTurn l true step
                                match verifyFLeafMultiSubKVOpening t kvState.blocks baseRow
                                        turnStride rValCol numQueries vp.kvOpening with
                                | none => none
                                | some t' => some (evalsByStep.push vp.kvOpening.claimedEvals, t'))
                            (some (#[], tr7b))
                        match valOpenRes with
                        | none => none
                        | some (vEvalsByStep, tr7c) =>
                          let mixCheckOk := (List.range m).all fun u =>
                            (List.range s.queryHeads).all fun h =>
                              let hw := (proof.heads.getD u #[]).getD h default
                              if hw.pastMixFull.size != s.keyValueWidth then false
                              else
                                let pmPad := Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
                                  if c < s.keyValueWidth then intToE (hw.pastMixFull.entry c) else zeroE
                                let lhs := evalMLE pmPad rValCol
                                let (rhs, _) := (List.range numBlocks).foldl (fun (accB, flatIdx) b =>
                                  let lsm := kvState.blocks.getD b default
                                  let blk := lsm.commitment
                                  (List.range lsm.turnSpan).foldl (fun (accS, fIdx) sub =>
                                    let accT := (List.range chunkPerTurn).foldl (fun accStep step =>
                                      let pos := blk.startPos + sub * chunkPerTurn + step
                                      let eVal := intToE (hw.exponentials.entry pos)
                                      let vEval := (vEvalsByStep.getD step #[]).getD fIdx zeroE
                                      addE accStep (mulE eVal vEval)) accS
                                    (accT, fIdx + 1)) (accB, flatIdx)) (zeroE, 0)
                                lhs == rhs
                          if mixCheckOk then some tr7c else none
                  match crossValRes with
                  | none => none
                  | some tr8 =>
                    -- 4c: Verify intra-turn scores, softmax, intra-turn value mix, and head out
                    let exPairsAndOk : Option (Array (Int × Int)) := Id.run do
                      let mut exPairs : Array (Int × Int) := #[]
                      let exCap : Int := Int.ofNat tables.exponential.size
                      for u in List.range m do
                        let hsAtU := proof.heads.getD u #[]
                        if hsAtU.size != s.queryHeads then return none
                        let seqLen := pastLen + u + 1
                        for h in List.range s.queryHeads do
                          let hw := hsAtU.getD h default
                          let g := h / gqaRatio
                          if hw.scores.size != seqLen || hw.distances.size != seqLen ||
                             hw.exponentials.size != seqLen || hw.mix.size != dh ||
                             hw.out.size != dh then
                            return none
                          for du in List.range (u + 1) do
                            let expS := sumOver dh fun c =>
                              (proof.query.entry u).entry (h * dh + c) *
                              (proof.key.entry du).entry (g * dh + c)
                            if hw.scores.entry (pastLen + du) != expS then return none
                          let expTop := maxUpTo (fun j => hw.scores.entry j) (pastLen + u)
                          if hw.top != expTop then return none
                          let mut expTotal : Int := 0
                          for j in List.range seqLen do
                            let expDist := (hw.top - hw.scores.entry j) / 2 ^ p.softmaxShift
                            if hw.distances.entry j != expDist then return none
                            let clampedDist := if expDist < exCap then expDist else exCap
                            exPairs := exPairs.push (clampedDist, hw.exponentials.entry j)
                            expTotal := expTotal + hw.exponentials.entry j
                          if hw.total != expTotal || hw.total ≤ 0 then return none
                          for c in List.range dh do
                            let intraC := sumOver (u + 1) fun du =>
                              hw.exponentials.entry (pastLen + du) *
                              (proof.value.entry du).entry (g * dh + c)
                            let expMix := hw.pastMixFull.entry (g * dh + c) + intraC
                            if hw.mix.entry c != expMix then return none
                            let expOut := (2 * expMix + hw.total) / (2 * hw.total)
                            if hw.out.entry c != expOut then return none
                      return some exPairs
                    match exPairsAndOk with
                    | none => none
                    | some exPairs =>
                      match verifyExLogUp tr8 tables exPairs proof.exLogUp with
                      | none => none
                      | some tr9 =>
                        -- Step 5: Assemble `mixed`, verify `Wo` MatMul against `C_M` + residual
                        let mixed : Matrix := tabulate m fun u =>
                          tabulate s.queryWidth fun j =>
                            ((proof.heads.getD u #[]).getD (j / dh) default).out.entry (j % dh)
                        match verifyBatchMatMul tr9 wc (weightMatrixIndex s.layers .wo l)
                                s.queryWidth s.width (matrixToE mixed)
                                (matrixToE proof.woProducts) numQueries proof.woProof with
                        | none => none
                        | some tr10 =>
                          let attnOutOk :=
                            proof.attnOut.size == m &&
                            (List.range m).all fun u =>
                              let expAdd := (proof.woProducts.entry u).map fun e =>
                                roundShift e p.outputShift
                              proof.attnOut.entry u == addVectors (xIn.entry u) expAdd
                          if !attnOutOk then
                            none
                          else
                            -- Step 6: Pre-FFN RMSNorm + RLC-fused Gate/Up + SiLU + W_down
                            match verifyRMSNormChunk tr10 p.feedForwardBits p.feedForwardShift
                                    p.feedForwardEps proof.attnOut proof.ffnNorm with
                            | none => none
                            | some tr11 =>
                              let mE := matrixToE proof.ffnNorm.out
                              match verifyRLCGateUp tr11 wc
                                      (weightMatrixIndex s.layers .wGate l)
                                      (weightMatrixIndex s.layers .wUp l)
                                      s.width s.hidden mE
                                      (matrixToE proof.gateProducts) (matrixToE proof.upProducts)
                                      numQueries proof.gateUpProof with
                              | none => none
                              | some tr13 =>
                                let ffnPrep : Option (Array Int × Array (Int × Int) × Matrix) := Id.run do
                                  if proof.activation.size != m || proof.up.size != m then
                                    return none
                                  let mut fits16Vals : Array Int := #[]
                                  let mut siluPairs : Array (Int × Int) := #[]
                                  let mut gatedRows : Array IntegerVector := #[]
                                  for u in List.range m do
                                    let gProd := proof.gateProducts.entry u
                                    let uProd := proof.upProducts.entry u
                                    let actRow := proof.activation.entry u
                                    let upRow := proof.up.entry u
                                    if gProd.size != s.hidden || uProd.size != s.hidden ||
                                       actRow.size != s.hidden || upRow.size != s.hidden then
                                      return none
                                    let mut gatedRow : Array Int := #[]
                                    for j in List.range s.hidden do
                                      let wg := roundShift (gProd.entry j) p.gateShift
                                      let lo := balancedLowByte wg
                                      let gh := (wg - lo) / 256
                                      if !(-16384 ≤ gh && gh ≤ 16383) then return none
                                      let ch := clamp gh 127
                                      let k := 256 * ch + lo
                                      let expUp := roundShift (uProd.entry j) p.upShift
                                      if upRow.entry j != expUp then return none
                                      fits16Vals := fits16Vals.push gh
                                      fits16Vals := fits16Vals.push expUp
                                      siluPairs := siluPairs.push (k, actRow.entry j)
                                      gatedRow := gatedRow.push (actRow.entry j * expUp)
                                    gatedRows := gatedRows.push gatedRow
                                  return some (fits16Vals, siluPairs, gatedRows)
                                match ffnPrep with
                                | none => none
                                | some (ffnF16Vals, siluPairs, gatedMat) =>
                                  match verifyFits16LogUp tr13 ffnF16Vals proof.ffnFits16Proof with
                                  | none => none
                                  | some tr14 =>
                                    match verifySiluLogUp tr14 tables siluPairs proof.siluLogUp with
                                    | none => none
                                    | some tr15 =>
                                      match verifyBatchMatMul tr15 wc (weightMatrixIndex s.layers .wDown l)
                                              s.hidden s.width (matrixToE gatedMat)
                                              (matrixToE proof.downProducts) numQueries proof.wDownProof with
                                      | none => none
                                      | some tr16 =>
                                        let layerOutOk :=
                                          proof.layerOut.size == m &&
                                          (List.range m).all fun u =>
                                            let expAdd := (proof.downProducts.entry u).map fun e =>
                                              roundShift e p.downShift
                                            proof.layerOut.entry u ==
                                              addVectors (proof.attnOut.entry u) expAdd
                                        if !layerOutOk then
                                          none
                                        else
                                          let newLKV : LayerKV :=
                                            { keys := proof.key, values := proof.value }
                                          some (proof.layerOut, newLKV, tr16)

/-- **Milestone 3.1b Prover (`proveLayerTurnM31`):** Generate a `LayerTurnProofM31` using RLC-fused
    Q/K/V and Gate/Up MatMul Sumchecks (4/layer) and `F`-native 8-byte folded KV openings over
    Alice's warm compacted LSM blocks. -/
def proveLayerTurnM31 (s : Settings) (tables : Tables) (w : Weights) (pw : ProverWeights)
    (pastLen : Nat) (pastKV : KVCache) (warmBlocks : Array ProverFLeafKVBlock)
    (l : Nat) (lyr : Layer) (numQueries : Nat) (tr : Transcript) :
    LayerTurnProofM31 × Transcript :=
  let m := lyr.input.size
  let lw := w.perLayer.entry l
  let attn := lyr.attention
  -- Step 1: Pre-attention RMSNorm
  let (attnNormProof, tr1) := proveRMSNormChunk tr lyr.input attn.norm
  -- Step 2: Single RLC-fused Q/K/V MatMul Sumcheck
  let aE := matrixToE attnNormProof.out
  let queryProducts := attn.projected.map (·.queryProducts)
  let keyProducts := attn.projected.map (·.keyProducts)
  let valueProducts := attn.norm.map fun nm => product nm.out lw.value s.keyValueWidth
  let (qkvProof, tr4) :=
    proveRLCQKV tr1 pw
      (weightMatrixIndex s.layers .wq l)
      (weightMatrixIndex s.layers .wk l)
      (weightMatrixIndex s.layers .wv l)
      aE (matrixToE queryProducts) (matrixToE keyProducts) (matrixToE valueProducts) numQueries
  -- Step 3: Q, K, V fits16 & 12-bit clamp LogUp
  let wideQuery := attn.projected.map (·.wideQuery)
  let wideKey := attn.projected.map (·.wideKey)
  let wideValue := attn.projected.map (·.wideValue)
  let query := attn.projected.map (·.query)
  let key := attn.projected.map (·.key)
  let value := attn.projected.map (·.value)
  let allWideQKV :=
    flattenMatrix wideQuery ++ flattenMatrix wideKey ++ flattenMatrix wideValue
  let (qkvFits16Proof, tr5) := proveFits16LogUp tr4 allWideQKV
  let qkvClampPairs :=
    zipMatrices wideQuery query ++ zipMatrices wideKey key ++ zipMatrices wideValue value
  let (qkvClampProof, tr6) := proveClampLogUp tr5 qkvClampPairs
  -- Build HeadWitnesses
  let pastLKV := pastKV.layers.entry l
  let heads : Array (Array HeadWitness) := Array.ofFn (n := m) fun ⟨u, _⟩ =>
    Array.ofFn (n := s.queryHeads) fun ⟨h, _⟩ =>
      let hd := (attn.heads.entry u).entry h
      let pastMixFull : IntegerVector := tabulate s.keyValueWidth fun k =>
        sumOver pastLen fun j => hd.exponentials.entry j * (pastLKV.values.entry j).entry k
      { scores := hd.scores
        top := hd.top
        distances := hd.distances
        exponentials := hd.exponentials
        total := hd.total
        pastMixFull := pastMixFull
        mix := hd.mix
        out := hd.out }
  -- Step 4a: Cross-turn key score proofs over compacted LSM blocks
  let paddedW := kvPaddedWidth s.keyValueWidth
  let colVars := kvColVars s.keyValueWidth
  let numBlocks := warmBlocks.size
  let chunkPerTurn :=
    if h0 : 0 < numBlocks then
      let b0 := (warmBlocks[0]'h0).lsmBlock
      if b0.turnSpan == 0 then 0 else b0.commitment.tokenCount / b0.turnSpan
    else 0
  let turnStride := s.layers * 2 * chunkPerTurn
  let (crossScoreProofs, tr7) := Id.run do
    if numBlocks == 0 then return (#[], tr6)
    let mut proofs : Array CrossScoreStepProofM31 := #[]
    let mut t := tr6
    for u in List.range m do
      for h in List.range s.queryHeads do
        let qPad := embedQueryForKVHead s (query.entry u) h
        for step in List.range chunkPerTurn do
          let baseRow := kvBlockRowIndex chunkPerTurn l false step
          let baseRowIndices := Array.replicate numBlocks baseRow
          let t1 := t.absorbBytes "layer31.score.meta"
            (u64ToLEBytes l.toUInt64 ++ u64ToLEBytes u.toUInt64 ++
             u64ToLEBytes h.toUInt64 ++ u64ToLEBytes step.toUInt64)
          let (gammaSub, t1a) := t1.challengeE "layer31.score.gammaSub"
          let (gammaBlk, t2) := t1a.challengeE "layer31.score.gammaBlk"
          -- Per-block γ_sub-folded key row and score
          let blockFoldedRows : Array (Array E) := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
            let blk := warmBlocks.getD b default
            let span := blk.lsmBlock.turnSpan
            Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
              let entries := Array.ofFn (n := span) fun ⟨sub, _⟩ =>
                ofF ((blk.rows.getD (baseRow + sub * turnStride) #[]).getD c 0)
              foldPowersE gammaSub entries
          let claimedScores : Array E := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
            innerProdE qPad (blockFoldedRows.getD b #[])
          let kComb : Array E := Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
            let entries := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
              (blockFoldedRows.getD b #[]).getD c zeroE
            foldPowersE gammaBlk entries
          let (sc, r, _, t3) := proveSumcheck t2 qPad kComb
          let (kvOpen, t4) :=
            proveFLeafSubFoldedKVOpening t3 warmBlocks baseRowIndices turnStride gammaSub r numQueries
          proofs := proofs.push
            { layer := l, queryPos := u, head := h,
              claimedScores := claimedScores, sumcheck := sc, kvOpening := kvOpen }
          t := t4
    return (proofs, t)
  -- Step 4b: Cross-turn value-row openings over compacted LSM blocks
  let (crossValRowProofs, tr8) := Id.run do
    if numBlocks == 0 then return (#[], tr7)
    let mut t := tr7
    for u in List.range m do
      for h in List.range s.queryHeads do
        let hw := (heads.getD u #[]).getD h default
        t := t.absorbBytes "layer31.valMix" (eArrayToBytes (hw.pastMixFull.map intToE))
    let (rValCol, t1) := challengeVecE t "layer31.val.rCol" colVars
    let mut vProofs : Array CrossValueRowStepProofM31 := #[]
    let mut tc := t1
    for step in List.range chunkPerTurn do
      let baseRow := kvBlockRowIndex chunkPerTurn l true step
      let (kvOpen, tc') :=
        proveFLeafMultiSubKVOpening tc warmBlocks baseRow turnStride rValCol numQueries
      vProofs := vProofs.push { step := step, kvOpening := kvOpen }
      tc := tc'
    return (vProofs, tc)
  -- Step 4d: Softmax EX LogUp
  let exPairs : Array (Int × Int) := Id.run do
    let mut arr : Array (Int × Int) := #[]
    let exCap : Int := Int.ofNat tables.exponential.size
    for u in List.range m do
      for h in List.range s.queryHeads do
        let hw := (heads.getD u #[]).getD h default
        for j in List.range hw.distances.size do
          let d := hw.distances.entry j
          let cd := if d < exCap then d else exCap
          arr := arr.push (cd, hw.exponentials.entry j)
    return arr
  let (exLogUp, tr9) := proveExLogUp tr8 tables exPairs
  -- Step 5: Wo MatMul Sumcheck + residual
  let woProducts := attn.mixed.map fun o => product o lw.output s.width
  let (woProof, tr10) :=
    proveBatchMatMul tr9 pw (weightMatrixIndex s.layers .wo l)
      (matrixToE attn.mixed) (matrixToE woProducts) numQueries
  -- Step 6: Pre-FFN RMSNorm + RLC-fused Gate/Up + SiLU + W_down
  let ffnNorms := lyr.feedForward.map (·.norm)
  let (ffnNormProof, tr11) := proveRMSNormChunk tr10 attn.out ffnNorms
  let mE := matrixToE ffnNormProof.out
  let gateProducts := ffnNormProof.out.map fun row => product row lw.shared.gate s.hidden
  let upProducts := ffnNormProof.out.map fun row => product row lw.shared.up s.hidden
  let (gateUpProof, tr13) :=
    proveRLCGateUp tr11 pw
      (weightMatrixIndex s.layers .wGate l)
      (weightMatrixIndex s.layers .wUp l)
      mE (matrixToE gateProducts) (matrixToE upProducts) numQueries
  let activation := lyr.feedForward.map fun ff => ff.shared.activation
  let up := lyr.feedForward.map fun ff => ff.shared.up
  let (ffnF16Vals, siluPairs, gatedMat) := Id.run do
    let mut f16 : Array Int := #[]
    let mut sPairs : Array (Int × Int) := #[]
    let mut gRows : Array IntegerVector := #[]
    for u in List.range m do
      let units := (lyr.feedForward.entry u).shared
      let mut gRow : Array Int := #[]
      for j in List.range s.hidden do
        f16 := f16.push (units.highPart.entry j)
        f16 := f16.push (units.up.entry j)
        sPairs := sPairs.push (units.key.entry j, units.activation.entry j)
        gRow := gRow.push (units.activation.entry j * units.up.entry j)
      gRows := gRows.push gRow
    return (f16, sPairs, gRows)
  let (ffnFits16Proof, tr14) := proveFits16LogUp tr13 ffnF16Vals
  let (siluLogUp, tr15) := proveSiluLogUp tr14 siluPairs
  let downProducts := gatedMat.map fun row => product row lw.shared.down s.width
  let (wDownProof, tr16) :=
    proveBatchMatMul tr15 pw (weightMatrixIndex s.layers .wDown l)
      (matrixToE gatedMat) (matrixToE downProducts) numQueries
  let proof : LayerTurnProofM31 :=
    { layerIdx := l
      attnNorm := attnNormProof
      queryProducts, keyProducts, valueProducts
      qkvProof
      wideQuery, wideKey, wideValue, query, key, value
      qkvFits16Proof, qkvClampProof
      heads, crossScoreProofs, crossValRowProofs, exLogUp
      woProducts, woProof, attnOut := attn.out
      ffnNorm := ffnNormProof
      gateProducts, upProducts, gateUpProof
      activation, up, ffnFits16Proof, siluLogUp
      downProducts, wDownProof, layerOut := lyr.out }
  (proof, tr16)

end KVProve
