import KVProve.ZKRS

/-!
# Per-Turn Blinded ZK-RS Trace PCS, Masked Sumcheck & Committed LogUp (`KVProve/TraceCommit.lean`)

Implements Pillars 1, 2, and 3 for Turn-`t` hidden activations in Milestone 3.2b (zero Mathlib,
zero `sorry`):
- **Per-Turn Blinded Trace PCS (`TraceTableBuilder`, `ProverTraceTable`, `commitTrace`,
  `proveTraceOpening`, `verifyTraceOpening`):**
  Packs every intermediate activation (`embedded`, RMSNorm inputs/quotients/outputs, `q/k/v`,
  attention outputs, FFN intermediates, hidden MoE router/selector/gating/expert slices,
  committed LogUp multiplicities/active-table/high-limbs, Sumcheck mask polynomials, final norm,
  and logits) into a single ZK-RS-encoded `TraceCommitment` (`C_trace^(t)`) referenced exclusively
  via `TraceSliceRef`s — **zero raw intermediate `Matrix` fields on the wire**.
- **Machine-checked completeness theorem `traceCommit_verifyOpening_complete`** (zero `sorry`,
  standard axioms only).
- **Masked Sumcheck (`proveMaskedSumcheck`, `verifyMaskedSumcheck`)** on `M32Spec.MaskedSumcheckProof`
  with **machine-checked completeness theorem `maskedSumcheck_complete`** (zero `sorry`, standard
  axioms only).
- **Committed/Masked LogUp (`proveCommittedLogUp`, `verifyCommittedLogUp`)** on
  `M32Spec.CommittedLogUpProof` (zero clear `multiplicities`, `activeTable`, or `limbsHi`).
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Per-Turn Blinded ZK-RS Trace Table Builder & Commitment -/

/-- True iff `x : Int` lies strictly inside `(-goldilocksP / 2, goldilocksP / 2)`, ensuring
    `intToF` and `intToE` are strictly injective (blocking mod-`pGold` wraparound exploits). -/
def isInSignedGoldilocksRange (x : Int) : Bool :=
  let half : Int := Int.ofNat (goldilocksP / 2)
  decide (-half < x) && decide (x < half)

/-- True iff every entry of `mat : Matrix` lies strictly inside `(-goldilocksP / 2, goldilocksP / 2)`. -/
def matrixInSignedGoldilocksRange (mat : Matrix) : Bool :=
  mat.all fun row => row.all isInSignedGoldilocksRange

/-- Mutable builder used by Alice during Turn `t` to pack all intermediate activations, hidden
    MoE routing tensors, and committed LogUp auxiliary columns into one uniform-width `F`-native
    table before ZK-RS commitment (`C_trace^(t)`). -/
structure TraceTableBuilder where
  messageWidth : Nat
  rows : Array (Array F)
  deriving Inhabited

/-- Initialize an empty `TraceTableBuilder` with uniform message row width `messageWidth`. -/
def TraceTableBuilder.init (messageWidth : Nat) : TraceTableBuilder :=
  { messageWidth := max 1 messageWidth, rows := #[] }

/-- Append a matrix of `Int` rows (zero-padded / sliced to `messageWidth`) and return its
    `TraceSliceRef` handle. -/
def TraceTableBuilder.addMatrix (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (layerIdx : Nat) (mat : Matrix) (colWidth : Nat) : TraceTableBuilder × TraceSliceRef :=
  let startRow := tb.rows.size
  let rowCount := max 1 mat.size
  let newRows := Array.ofFn (n := rowCount) fun ⟨u, _⟩ =>
    let row := mat.getD u #[]
    Array.ofFn (n := tb.messageWidth) fun ⟨j, _⟩ =>
      if j < row.size then intToF (row.getD j 0) else 0
  let ref : TraceSliceRef :=
    { kind := kind
      layerIdx := layerIdx
      startRow := startRow
      rowCount := rowCount
      colOffset := 0
      colWidth := min colWidth tb.messageWidth }
  ({ tb with rows := tb.rows ++ newRows }, ref)

/-- Append a single vector of `F` values (split across rows of width `messageWidth`) and return
    its `TraceSliceRef` handle. -/
def TraceTableBuilder.addFVec (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (layerIdx : Nat) (vals : Array F) : TraceTableBuilder × TraceSliceRef :=
  let startRow := tb.rows.size
  let w := max 1 tb.messageWidth
  let rowCount := max 1 ((vals.size + w - 1) / w)
  let newRows := Array.ofFn (n := rowCount) fun ⟨r, _⟩ =>
    Array.ofFn (n := w) fun ⟨j, _⟩ =>
      vals.getD (r * w + j) 0
  let ref : TraceSliceRef :=
    { kind := kind
      layerIdx := layerIdx
      startRow := startRow
      rowCount := rowCount
      colOffset := 0
      colWidth := min vals.size w }
  ({ tb with rows := tb.rows ++ newRows }, ref)

/-- Append a single vector of `Int` values as `F` elements and return its `TraceSliceRef`. -/
def TraceTableBuilder.addIntVec (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (layerIdx : Nat) (vals : Array Int) : TraceTableBuilder × TraceSliceRef :=
  tb.addFVec kind layerIdx (vals.map intToF)

/-- Append a single vector of `Nat` values (e.g., LogUp multiplicities or one-hot selector mask)
    as `F` elements and return its `TraceSliceRef`. -/
def TraceTableBuilder.addNatVec (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (layerIdx : Nat) (vals : Array Nat) : TraceTableBuilder × TraceSliceRef :=
  tb.addFVec kind layerIdx (vals.map fun n => UInt64.ofNat (n % goldilocksP))

/-- Append a single vector of `E` values (storing `c0` base-field coordinates in `C_trace^(t)`)
    and return its `TraceSliceRef`. -/
def TraceTableBuilder.addEVec (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (layerIdx : Nat) (vals : Array E) : TraceTableBuilder × TraceSliceRef :=
  tb.addFVec kind layerIdx (vals.map fun e => e.c0)

/-- Alice's warm prover-side committed Turn-`t` trace table (`C_trace^(t)`). -/
structure ProverTraceTable where
  commitment : TraceCommitment
  table : ProverZKRSTable
  deriving Inhabited

/-- Commit all accumulated Turn-`t` trace rows under canonical FlashProve ZK-RS parameters
    (`rsBlowup = 4`, `maskSymbolsPerRow = max 1 numQueries`, `foldedMaskRows = 1`) with fresh
    per-turn randomness `traceSeed`. -/
def commitTrace (turnIndex chunkLen numQueries : Nat) (tb : TraceTableBuilder)
    (traceSeed : ByteArray) : TraceCommitment × ProverTraceTable :=
  let rows := if tb.rows.size == 0 then #[Array.replicate (max 1 tb.messageWidth) (0 : F)] else tb.rows
  let params := canonicalTraceZKRSParams (max 1 tb.messageWidth) (max 1 numQueries)
  let (zkrsC, zkrsT) := commitZKRSTable rows params traceSeed
  let tc : TraceCommitment :=
    { turnIndex := turnIndex
      chunkLen := chunkLen
      zkrsCommit := zkrsC }
  (tc, { commitment := tc, table := zkrsT })

/-- **Milestone 4.7b Virtualized Trace Commitment (`commitTraceVirtualM47b`):**
    Commits the reduced virtual-residual / KV-deduplicated Turn-`t` trace table `tb` under
    canonical FlashProve ZK-RS parameters (`rsBlowup = 4`, `maskSymbolsPerRow = max 1 numQueries`,
    `foldedMaskRows = 1`) with domain-separated randomness `"KVProve/TrVirt47b"`.
    Because `kSlice`, `vSlice`, `ffnNormIn`, and `layerOutSlice` are omitted from `tb`,
    `commitTraceVirtualM47b` commits strictly fewer rows and elements than `commitTrace`. -/
def commitTraceVirtualM47b (turnIndex chunkLen numQueries : Nat) (tb : TraceTableBuilder)
    (traceSeed : ByteArray) : TraceCommitment × ProverTraceTable :=
  let rows := if tb.rows.size == 0 then #[Array.replicate (max 1 tb.messageWidth) (0 : F)] else tb.rows
  let params := canonicalTraceZKRSParams (max 1 tb.messageWidth) (max 1 numQueries)
  let (zkrsC, zkrsT) := commitZKRSTable rows params (blake2bHash "KVProve/TrVirt47b" traceSeed)
  let tc : TraceCommitment :=
    { turnIndex := turnIndex
      chunkLen := chunkLen
      zkrsCommit := zkrsC }
  (tc, { commitment := tc, table := zkrsT })

/-- Exact committed real-row count of `commitTrace` when `tb.rows.size > 0`. -/
theorem commitTrace_numRealRows (turnIndex chunkLen numQueries : Nat) (tb : TraceTableBuilder)
    (traceSeed : ByteArray) (hPos : 0 < tb.rows.size) :
    (commitTrace turnIndex chunkLen numQueries tb traceSeed).1.zkrsCommit.numRealRows =
      tb.rows.size := by
  unfold commitTrace commitZKRSTable
  have hNe : (tb.rows.size == 0) = false := by
    cases h : tb.rows.size with
    | zero => omega
    | succ _ => rfl
  simp [hNe]

/-- Exact committed real-row count of `commitTraceVirtualM47b` when `tb.rows.size > 0`. -/
theorem commitTraceVirtualM47b_numRealRows (turnIndex chunkLen numQueries : Nat)
    (tb : TraceTableBuilder) (traceSeed : ByteArray) (hPos : 0 < tb.rows.size) :
    (commitTraceVirtualM47b turnIndex chunkLen numQueries tb traceSeed).1.zkrsCommit.numRealRows =
      tb.rows.size := by
  unfold commitTraceVirtualM47b commitZKRSTable
  have hNe : (tb.rows.size == 0) = false := by
    cases h : tb.rows.size with
    | zero => omega
    | succ _ => rfl
  simp [hNe]

/-- Exact committed message width of `commitTrace`. -/
theorem commitTrace_messageWidth (turnIndex chunkLen numQueries : Nat) (tb : TraceTableBuilder)
    (traceSeed : ByteArray) :
    (commitTrace turnIndex chunkLen numQueries tb traceSeed).1.zkrsCommit.encoding.messageWidth =
      max 1 tb.messageWidth := by
  unfold commitTrace commitZKRSTable canonicalTraceZKRSParams
  simp

/-- Exact committed message width of `commitTraceVirtualM47b`. -/
theorem commitTraceVirtualM47b_messageWidth (turnIndex chunkLen numQueries : Nat)
    (tb : TraceTableBuilder) (traceSeed : ByteArray) :
    (commitTraceVirtualM47b turnIndex chunkLen numQueries tb traceSeed).1.zkrsCommit.encoding.messageWidth =
      max 1 tb.messageWidth := by
  unfold commitTraceVirtualM47b commitZKRSTable canonicalTraceZKRSParams
  simp

/-! ## 2. Batched ZK-RS Trace PCS Opening & Verification -/

/-- Serialize a `TraceSliceRef` canonically for Fiat–Shamir transcript absorption. -/
def traceSliceRefToBytes (s : TraceSliceRef) : ByteArray :=
  u64ToLEBytes s.layerIdx.toUInt64 ++
  u64ToLEBytes s.startRow.toUInt64 ++
  u64ToLEBytes s.rowCount.toUInt64 ++
  u64ToLEBytes s.colOffset.toUInt64 ++
  u64ToLEBytes s.colWidth.toUInt64

/-- Draw `numQueries` codeword column indices in `[0, cwW)` from `tr`. -/
def deriveZKRSQueryCols (tr : Transcript) (cwW numQueries : Nat) : Array Nat × Transcript :=
  let rec go (rem : Nat) (t : Transcript) (acc : Array Nat) : Array Nat × Transcript :=
    match rem with
    | 0 => (acc, t)
    | rem' + 1 =>
      let (idx, t') := t.challengeNat "trace.q" (max 1 cwW)
      go rem' t' (acc.push idx)
  go (max 1 numQueries) tr #[]

/-- Fold the mask codeword column (`row 0`) and each slice's starting codeword row across all
    `cwW` RS codeword columns: `maskedCombinedRow[j] = ofF(col[j][0]) + ∑ α^b · ofF(col[j][maskRows + startRow_b])`. -/
def buildMaskedCombinedCodeword (pt : ProverZKRSTable) (slices : Array TraceSliceRef)
    (alpha : E) : Array E :=
  let cwW := pt.commitment.encoding.codewordWidth
  let maskRows := pt.commitment.encoding.foldedMaskRows
  Array.ofFn (n := cwW) fun ⟨j, _⟩ =>
    let col := pt.codewordCols.getD j #[]
    let maskVal := ofF (col.getD 0 0)
    let sliceVals := Array.ofFn (n := slices.size) fun ⟨b, _⟩ =>
      let s := slices.getD b default
      ofF (col.getD (maskRows + s.startRow) 0)
    addE maskVal (foldPowersE alpha sliceVals)

/-- **Round 2 Prover (`proveTraceOpening`):**
    Open a batch of named `TraceSliceRef`s against `C_trace^(t)` using a masked folded RS codeword
    `maskedCombinedRow = maskRow + ∑ α^b · row_b` and a salted `ZKRSColOpening`. -/
def proveTraceOpening (tr : Transcript) (pt : ProverTraceTable)
    (slices : Array TraceSliceRef) (rCol : Array E) (numQueries : Nat) :
    TraceOpeningProof × Transcript :=
  let c := pt.commitment.zkrsCommit
  let k := c.encoding.messageWidth
  let cwW := c.encoding.codewordWidth
  let maskRows := c.encoding.foldedMaskRows
  let paddedK := dimPadded k
  let maskCoeffs := pt.table.encodedRows.getD 0 #[]
  let maskRowCommit := blake2bHash "KVProve/TrMskRow" (fArrayToBytes maskCoeffs)
  let maskRowE := Array.ofFn (n := paddedK) fun ⟨j, _⟩ =>
    if j < k then ofF (maskCoeffs.getD j 0) else zeroE
  let oodPadEval := evalMLE maskRowE rCol
  let claimedEvals : Array E := Array.ofFn (n := slices.size) fun ⟨b, _⟩ =>
    let s := slices.getD b default
    let rowF := pt.table.encodedRows.getD (maskRows + s.startRow) #[]
    let rowE := Array.ofFn (n := paddedK) fun ⟨j, _⟩ =>
      if j < k then ofF (rowF.getD j 0) else zeroE
    evalMLE rowE rCol
  let tr1 := tr
    |>.absorbBytes "trace.root" c.merkleRoot
    |>.absorbBytes "trace.maskRow" maskRowCommit
    |>.absorbE "trace.oodPadEval" oodPadEval
  let tr2 := slices.foldl (fun t s => t.absorbBytes "trace.slice" (traceSliceRefToBytes s)) tr1
  let tr3 := claimedEvals.foldl (fun t ev => t.absorbE "trace.eval" ev) tr2
  let (alpha, tr4) := tr3.challengeE "trace.alpha"
  let maskedCombinedRow := buildMaskedCombinedCodeword pt.table slices alpha
  let tr5 := tr4.absorbBytes "trace.comb" (eArrayToBytes maskedCombinedRow)
  let (qIdxs, tr6) := deriveZKRSQueryCols tr5 cwW numQueries
  let colOpening := pt.table.openCols qIdxs
  ({ slices := slices
     claimedEvals := claimedEvals
     maskRowCommitment := maskRowCommit
     oodPadEval := oodPadEval
     maskedCombinedRow := maskedCombinedRow
     colOpening := colOpening }, tr6)

/-- **Round 1 Verifier (`verifyTraceOpening`):**
    Verify a `TraceOpeningProof` against `tc : TraceCommitment` (`C_trace^(t)`):
    1. Checks non-empty valid `slices` within `tc.zkrsCommit.numRealRows`.
    2. Re-derives `α` and queried codeword column indices from `tr`.
    3. Verifies `proof.colOpening` against `tc.zkrsCommit` via `zkrsVerifyColOpening`.
    4. Checks at every queried RS codeword column `j` that
       `proof.maskedCombinedRow[j] == ofF(maskCol[0]) + ∑ α^b · ofF(sliceCol[maskRows + startRow_b])`. -/
def verifyTraceOpening (tr : Transcript) (tc : TraceCommitment)
    (numQueries : Nat) (proof : TraceOpeningProof) : Option Transcript :=
  let c := tc.zkrsCommit
  let cwW := c.encoding.codewordWidth
  let maskRows := c.encoding.foldedMaskRows
  if proof.slices.size == 0 ||
     proof.claimedEvals.size != proof.slices.size ||
     proof.maskedCombinedRow.size != cwW ||
     cwW == 0 then
    none
  else
    let slicesOk := proof.slices.all fun s => s.startRow < c.numRealRows
    if !slicesOk then
      none
    else
      let tr1 := tr
        |>.absorbBytes "trace.root" c.merkleRoot
        |>.absorbBytes "trace.maskRow" proof.maskRowCommitment
        |>.absorbE "trace.oodPadEval" proof.oodPadEval
      let tr2 := proof.slices.foldl (fun t s => t.absorbBytes "trace.slice" (traceSliceRefToBytes s)) tr1
      let tr3 := proof.claimedEvals.foldl (fun t ev => t.absorbE "trace.eval" ev) tr2
      let (alpha, tr4) := tr3.challengeE "trace.alpha"
      let tr5 := tr4.absorbBytes "trace.comb" (eArrayToBytes proof.maskedCombinedRow)
      let (qIdxs, tr6) := deriveZKRSQueryCols tr5 cwW numQueries
      let expectedSorted := (sortDedupNat qIdxs.toList).toArray
      if proof.colOpening.colIndices != expectedSorted ||
         !zkrsVerifyColOpening c proof.colOpening then
        none
      else
        let foldOk := (List.range expectedSorted.size).all fun q =>
          let colIdx := expectedSorted.getD q 0
          let col := proof.colOpening.codewordColLeaves.getD q #[]
          let maskVal := ofF (col.getD 0 0)
          let sliceVals := Array.ofFn (n := proof.slices.size) fun ⟨b, _⟩ =>
            let s := proof.slices.getD b default
            ofF (col.getD (maskRows + s.startRow) 0)
          proof.maskedCombinedRow.getD colIdx zeroE == addE maskVal (foldPowersE alpha sliceVals)
        if foldOk then some tr6 else none

/-! ## 3. Machine-Checked Completeness Theorem (`traceCommit_verifyOpening_complete`, Zero `sorry`) -/

private theorem deriveZKRSQueryCols_go_size (cwW : Nat) (rem : Nat) (tr : Transcript)
    (acc : Array Nat) :
    (deriveZKRSQueryCols.go cwW rem tr acc).1.size = acc.size + rem := by
  induction rem generalizing tr acc with
  | zero => simp [deriveZKRSQueryCols.go]
  | succ rem ih =>
    unfold deriveZKRSQueryCols.go
    dsimp only
    rw [ih]
    simp [Array.size_push]
    omega

private theorem deriveZKRSQueryCols_go_lt (cwW : Nat) (hcw : 0 < cwW) (rem : Nat) (tr : Transcript)
    (acc : Array Nat) (hacc : ∀ k (hk : k < acc.size), acc[k]'hk < cwW) :
    ∀ k (hk : k < (deriveZKRSQueryCols.go cwW rem tr acc).1.size),
      (deriveZKRSQueryCols.go cwW rem tr acc).1[k]'hk < cwW := by
  induction rem generalizing tr acc with
  | zero =>
    simpa [deriveZKRSQueryCols.go] using hacc
  | succ rem ih =>
    unfold deriveZKRSQueryCols.go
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

private theorem deriveZKRSQueryCols_size_pos (tr : Transcript) (cwW numQueries : Nat) :
    0 < (deriveZKRSQueryCols tr cwW numQueries).1.size := by
  unfold deriveZKRSQueryCols
  rw [deriveZKRSQueryCols_go_size]
  simp
  omega

private theorem deriveZKRSQueryCols_lt (tr : Transcript) (cwW numQueries : Nat) (hcw : 0 < cwW) :
    ∀ k (hk : k < (deriveZKRSQueryCols tr cwW numQueries).1.size),
      (deriveZKRSQueryCols tr cwW numQueries).1[k]'hk < cwW := by
  unfold deriveZKRSQueryCols
  apply deriveZKRSQueryCols_go_lt cwW hcw (max 1 numQueries) tr #[]
  intro k hk
  simp at hk

private theorem tc_mem_insertSortedDedup (z x : Nat) (l : List Nat)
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

private theorem tc_mem_sortDedupNat (z : Nat) (l : List Nat)
    (h : z ∈ sortDedupNat l) : z ∈ l := by
  induction l with
  | nil => simp [sortDedupNat] at h
  | cons x xs ih =>
    simp only [sortDedupNat] at h
    rcases tc_mem_insertSortedDedup z x (sortDedupNat xs) h with rfl | hmem
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem x (ih hmem)

private theorem buildMaskedCombinedCodeword_getD
    (pt : ProverZKRSTable) (slices : Array TraceSliceRef) (alpha : E) (j : Nat)
    (hj : j < pt.commitment.encoding.codewordWidth) :
    (buildMaskedCombinedCodeword pt slices alpha).getD j zeroE =
      addE (ofF ((pt.codewordCols.getD j #[]).getD 0 0))
        (foldPowersE alpha (Array.ofFn (n := slices.size) fun ⟨b, _⟩ =>
          let s := slices.getD b default
          ofF ((pt.codewordCols.getD j #[]).getD (pt.commitment.encoding.foldedMaskRows + s.startRow) 0))) := by
  unfold buildMaskedCombinedCodeword
  rw [Array.getD, dif_pos (by simp [hj])]
  simp

/-- **Machine-Checked Theorem (`traceCommit_verifyOpening_complete`):**
    For any committed `TraceTableBuilder` `tb`, non-empty array of valid `TraceSliceRef`s
    (`∀ s ∈ slices, s.startRow < tc.zkrsCommit.numRealRows`), any evaluation point `rCol`,
    and any `numQueries`, `verifyTraceOpening` **always** accepts `proveTraceOpening` and returns
    `some tr'` (zero `sorry`, standard axioms only). -/
theorem traceCommit_verifyOpening_complete
    (turnIndex chunkLen numQueries : Nat) (tb : TraceTableBuilder) (traceSeed : ByteArray)
    (tr : Transcript) (slices : Array TraceSliceRef) (rCol : Array E)
    (hne : 0 < slices.size)
    (hslices : ∀ k (hk : k < slices.size),
      (slices[k]'hk).startRow < (commitTrace turnIndex chunkLen numQueries tb traceSeed).1.zkrsCommit.numRealRows) :
    let (tc, pt) := commitTrace turnIndex chunkLen numQueries tb traceSeed
    let (proof, tr') := proveTraceOpening tr pt slices rCol numQueries
    verifyTraceOpening tr tc numQueries proof = some tr' := by
  dsimp only [commitTrace, proveTraceOpening, verifyTraceOpening]
  let rows := if tb.rows.size == 0 then #[Array.replicate (max 1 tb.messageWidth) (0 : F)] else tb.rows
  let params := canonicalTraceZKRSParams (max 1 tb.messageWidth) (max 1 numQueries)
  let cwW := params.codewordWidth
  have hCwPos : 0 < cwW := by
    simp only [cwW, params, canonicalTraceZKRSParams, ZKRSEncodingParams.codewordWidth,
      ZKRSEncodingParams.encodedRowWidth]
    omega
  have hCwNeZero : (cwW == 0) = false := by
    cases h : (cwW == 0)
    · rfl
    · have := beq_iff_eq.mp h; omega
  have hSlicesNeZero : (slices.size == 0) = false := by
    cases h : (slices.size == 0)
    · rfl
    · have := beq_iff_eq.mp h; omega
  let zkrsRes := commitZKRSTable rows params traceSeed
  let zkrsC := zkrsRes.1
  let zkrsT := zkrsRes.2
  have hEncEq : zkrsC.encoding = params := rfl
  have hNumReal : zkrsC.numRealRows = rows.size := rfl
  have hSlicesOk : (slices.all fun s => decide (s.startRow < zkrsC.numRealRows)) = true := by
    rw [Array.all_eq_true]
    intro k hk
    exact decide_eq_true (hslices k hk)
  -- Setup the transcript & query columns
  let k := zkrsC.encoding.messageWidth
  let maskRows := zkrsC.encoding.foldedMaskRows
  let paddedK := dimPadded k
  let maskCoeffs := zkrsT.encodedRows.getD 0 #[]
  let maskRowCommit := blake2bHash "KVProve/TrMskRow" (fArrayToBytes maskCoeffs)
  let maskRowE := Array.ofFn (n := paddedK) fun ⟨j, _⟩ =>
    if j < k then ofF (maskCoeffs.getD j 0) else zeroE
  let oodPadEval := evalMLE maskRowE rCol
  let claimedEvals : Array E := Array.ofFn (n := slices.size) fun ⟨b, _⟩ =>
    let s := slices.getD b default
    let rowF := zkrsT.encodedRows.getD (maskRows + s.startRow) #[]
    let rowE := Array.ofFn (n := paddedK) fun ⟨j, _⟩ =>
      if j < k then ofF (rowF.getD j 0) else zeroE
    evalMLE rowE rCol
  let tr1 := tr
    |>.absorbBytes "trace.root" zkrsC.merkleRoot
    |>.absorbBytes "trace.maskRow" maskRowCommit
    |>.absorbE "trace.oodPadEval" oodPadEval
  let tr2 := slices.foldl (fun t s => t.absorbBytes "trace.slice" (traceSliceRefToBytes s)) tr1
  let tr3 := claimedEvals.foldl (fun t ev => t.absorbE "trace.eval" ev) tr2
  let alpha := (tr3.challengeE "trace.alpha").1
  let tr4 := (tr3.challengeE "trace.alpha").2
  let maskedCombinedRow := buildMaskedCombinedCodeword zkrsT slices alpha
  let tr5 := tr4.absorbBytes "trace.comb" (eArrayToBytes maskedCombinedRow)
  let qRes := deriveZKRSQueryCols tr5 cwW numQueries
  let qIdxs := qRes.1
  let tr6 := qRes.2
  have hQPos : 0 < qIdxs.size := deriveZKRSQueryCols_size_pos tr5 cwW numQueries
  have hQLt : ∀ i (hi : i < qIdxs.size), qIdxs[i]'hi < params.codewordWidth :=
    deriveZKRSQueryCols_lt tr5 cwW numQueries hCwPos
  have hZkrsOk : zkrsVerifyColOpening zkrsC (zkrsT.openCols qIdxs) = true :=
    zkrs_verifyOpening_complete rows params traceSeed qIdxs hQPos hQLt
  have hComEq : zkrsT.commitment = zkrsC := rfl
  have hCombSize : maskedCombinedRow.size = cwW := by
    simp [maskedCombinedRow, buildMaskedCombinedCodeword, hComEq, hEncEq, cwW]
  have hSortedEq : (zkrsT.openCols qIdxs).colIndices = (sortDedupNat qIdxs.toList).toArray := rfl
  have hFoldOk :
      ((List.range (sortDedupNat qIdxs.toList).toArray.size).all fun q =>
        let colIdx := (sortDedupNat qIdxs.toList).toArray.getD q 0
        let col := (zkrsT.openCols qIdxs).codewordColLeaves.getD q #[]
        let maskVal := ofF (col.getD 0 0)
        let sliceVals := Array.ofFn (n := slices.size) fun ⟨b, _⟩ =>
          let s := slices.getD b default
          ofF (col.getD (maskRows + s.startRow) 0)
        maskedCombinedRow.getD colIdx zeroE == addE maskVal (foldPowersE alpha sliceVals)) = true := by
    rw [List.all_eq_true]
    intro q hq
    rw [List.mem_range] at hq
    have hqSorted : q < (sortDedupNat qIdxs.toList).toArray.size := hq
    have hColIdxLt : (sortDedupNat qIdxs.toList).toArray.getD q 0 < cwW := by
      have hget : (sortDedupNat qIdxs.toList).toArray.getD q 0 =
          (sortDedupNat qIdxs.toList).toArray[q]'hqSorted := by
        exact dif_pos hqSorted
      rw [hget]
      have hmem : (sortDedupNat qIdxs.toList).toArray[q]'hqSorted ∈ sortDedupNat qIdxs.toList := by
        simp
      have hmemQ : (sortDedupNat qIdxs.toList).toArray[q]'hqSorted ∈ qIdxs.toList :=
        tc_mem_sortDedupNat _ qIdxs.toList hmem
      rcases List.getElem_of_mem hmemQ with ⟨j, hj, hjeq⟩
      have hj' : j < qIdxs.size := by simpa using hj
      rw [← hjeq]
      exact hQLt j hj'
    have hColEq : (zkrsT.openCols qIdxs).codewordColLeaves.getD q #[] =
        zkrsT.codewordCols.getD ((sortDedupNat qIdxs.toList).toArray.getD q 0) #[] := by
      simp only [ProverZKRSTable.openCols, MerkleTree.openMulti, Array.getD, Array.size_map,
        hqSorted, ↓reduceDIte]
      simp
    have hLtT : (sortDedupNat qIdxs.toList).toArray.getD q 0 <
        zkrsT.commitment.encoding.codewordWidth := by
      rw [hComEq, hEncEq]; exact hColIdxLt
    have hCombAt := buildMaskedCombinedCodeword_getD zkrsT slices alpha
      ((sortDedupNat qIdxs.toList).toArray.getD q 0) hLtT
    rw [hComEq] at hCombAt
    change (maskedCombinedRow.getD ((sortDedupNat qIdxs.toList).toArray.getD q 0) zeroE ==
      addE (ofF (((zkrsT.openCols qIdxs).codewordColLeaves.getD q #[]).getD 0 0))
        (foldPowersE alpha (Array.ofFn (n := slices.size) fun ⟨b, _⟩ =>
          let s := slices.getD b default
          ofF (((zkrsT.openCols qIdxs).codewordColLeaves.getD q #[]).getD (maskRows + s.startRow) 0)))) = true
    rw [hColEq, show maskedCombinedRow = buildMaskedCombinedCodeword zkrsT slices alpha from rfl, hCombAt]
    exact beq_self_eq_true _
  change (if (slices.size == 0 || claimedEvals.size != slices.size ||
              maskedCombinedRow.size != cwW || cwW == 0) then none
          else
            if !(slices.all fun s => decide (s.startRow < zkrsC.numRealRows)) then none
            else
              if ((zkrsT.openCols qIdxs).colIndices != (sortDedupNat qIdxs.toList).toArray ||
                  !zkrsVerifyColOpening zkrsC (zkrsT.openCols qIdxs)) then none
              else
                if ((List.range (sortDedupNat qIdxs.toList).toArray.size).all fun q =>
                    let colIdx := (sortDedupNat qIdxs.toList).toArray.getD q 0
                    let col := (zkrsT.openCols qIdxs).codewordColLeaves.getD q #[]
                    let maskVal := ofF (col.getD 0 0)
                    let sliceVals := Array.ofFn (n := slices.size) fun ⟨b, _⟩ =>
                      let s := slices.getD b default
                      ofF (col.getD (maskRows + s.startRow) 0)
                    maskedCombinedRow.getD colIdx zeroE == addE maskVal (foldPowersE alpha sliceVals))
                then some tr6 else none) = some tr6
  simp only [hSlicesNeZero, hCwNeZero, hCombSize, hSlicesOk, hSortedEq, hZkrsOk, hFoldOk,
    claimedEvals, Array.size_ofFn, bne_self_eq_false, Bool.or_self, Bool.not_true,
    Bool.false_eq_true, ↓reduceIte]

/-! ## 4. Masked Sumcheck on `M32Spec.MaskedSumcheckProof` + Completeness Theorem -/

/-- Derive a deterministic random masking polynomial `mask : Array E` of length `2 ^ v` from
    `maskSeed`. -/
def deriveSumcheckMaskPoly (maskSeed : ByteArray) (v : Nat) : Array E :=
  Array.ofFn (n := 2 ^ v) fun ⟨i, _⟩ =>
    bytesToE (blake2bHash "KVProve/SCMsk" (maskSeed ++ u64ToLEBytes i.toUInt64))

/-- **Round 2 Prover (`proveMaskedSumcheck`):**
    Generate a Zero-Knowledge `MaskedSumcheckProof` for `∑_{x ∈ {0,1}^v} a[x] · b[x]`
    using random masking polynomial `mask` (committed via `maskPolyCommit` and referenced by
    `maskPolySlice` inside `C_trace^(t)`). -/
def proveMaskedSumcheck (tr : Transcript) (a b mask : Array E) (maskPolySlice : TraceSliceRef) :
    MaskedSumcheckProof × Array E × E × Transcript :=
  let maskCommit := blake2bHash "KVProve/SCMskC" (eArrayToBytes mask)
  let (maskedClaim, rounds, r, fA, fB, fM, tr') :=
    proveMaskedSumcheckCore tr a b mask maskCommit
  let proof : MaskedSumcheckProof :=
    { maskPolyCommit := maskCommit
      maskPolySlice := maskPolySlice
      maskedClaim := maskedClaim
      maskedRoundPolys := rounds
      finalMaskedEvalA := fA
      finalMaskedEvalB := fB
      finalMaskEval := fM }
  let finalVal := mulE fA fB
  (proof, r, finalVal, tr')

/-- **Round 1 Verifier (`verifyMaskedSumcheck`):**
    Verify a `MaskedSumcheckProof` against `claimedSum` over `numVars` variables.
    Returns `some (r, finalMaskedClaim, tr')` on accept. -/
def verifyMaskedSumcheck (tr : Transcript) (numVars : Nat) (claimedSum : E)
    (proof : MaskedSumcheckProof) : Option (Array E × E × Transcript) :=
  verifyMaskedSumcheckCore tr numVars claimedSum proof.maskPolyCommit proof.maskedClaim
    proof.maskedRoundPolys proof.finalMaskedEvalA proof.finalMaskedEvalB proof.finalMaskEval

/-- **Machine-Checked Theorem (`maskedSumcheck_complete`):**
    For any `v : Nat`, arrays `a b mask : Array E` of size `2 ^ v`, and `maskPolySlice`,
    `verifyMaskedSumcheck` **always** accepts `proveMaskedSumcheck` on `innerProdE a b` and
    returns `finalVal = mulE (evalMLE a r) (evalMLE b r)` (zero `sorry`, standard axioms only). -/
theorem maskedSumcheck_complete (tr : Transcript) (v : Nat) (a b mask : Array E)
    (maskPolySlice : TraceSliceRef)
    (ha : a.size = 2 ^ v) (hb : b.size = 2 ^ v) (hm : mask.size = 2 ^ v) :
    let (proof, r, finalVal, tr') := proveMaskedSumcheck tr a b mask maskPolySlice
    (verifyMaskedSumcheck tr v (innerProdE a b) proof).isSome = true ∧
    finalVal = mulE (evalMLE a r) (evalMLE b r) ∧
    (verifyMaskedSumcheck tr v (innerProdE a b) proof).map (fun x => (x.1, x.2.2)) =
      some (r, tr') := by
  dsimp only [proveMaskedSumcheck, verifyMaskedSumcheck]
  let maskCommit := blake2bHash "KVProve/SCMskC" (eArrayToBytes mask)
  have hCore := maskedSumcheckCore_complete tr v a b mask maskCommit ha hb hm
  rcases hP : proveMaskedSumcheckCore tr a b mask maskCommit with
    ⟨maskedClaim, rounds, r, fA, fB, fM, tr'⟩
  rw [hP] at hCore
  rcases hCore with ⟨hVer, hfA, hfB, _hfM⟩
  rw [hVer, hfA, hfB]
  exact ⟨rfl, rfl, rfl⟩

/-! ## 5. Committed/Masked LogUp (`proveCommittedLogUp`, `verifyCommittedLogUp`) -/

/-- Absorb slice coordinates for a `CommittedLogUpProof` into `tr` (zero clear multiplicities,
    zero clear `activeTable`, zero clear `limbsHi`). -/
def absorbCommittedLogUpMeta (tr : Transcript) (traceRoot : Digest)
    (querySlice multSlice : TraceSliceRef)
    (activeTableSlice? limbsHiSlice? : Option TraceSliceRef) : Transcript :=
  let tr1 := tr
    |>.absorbBytes "clogup.root" traceRoot
    |>.absorbBytes "clogup.qSlice" (traceSliceRefToBytes querySlice)
    |>.absorbBytes "clogup.mSlice" (traceSliceRefToBytes multSlice)
  let tr2 := match activeTableSlice? with
    | none => tr1.absorbBytes "clogup.aSlice" ByteArray.empty
    | some s => tr1.absorbBytes "clogup.aSlice" (traceSliceRefToBytes s)
  match limbsHiSlice? with
  | none => tr2.absorbBytes "clogup.hSlice" ByteArray.empty
  | some s => tr2.absorbBytes "clogup.hSlice" (traceSliceRefToBytes s)

/-- Collect all non-none `TraceSliceRef`s referenced by a `CommittedLogUpProof`. -/
def committedLogUpSlices (querySlice multSlice : TraceSliceRef)
    (activeTableSlice? limbsHiSlice? : Option TraceSliceRef) : Array TraceSliceRef :=
  let s0 := #[querySlice, multSlice]
  let s1 := match activeTableSlice? with | none => s0 | some s => s0.push s
  match limbsHiSlice? with | none => s1 | some s => s1.push s

/-- **Round 2 Prover (`proveCommittedLogUp`):**
    Generate a Zero-Knowledge `CommittedLogUpProof` where `multiplicities`, optional `activeTable`,
    and optional `limbsHi` live strictly inside `C_trace^(t)` via `TraceSliceRef`s, and both
    LHS and RHS rational sums are proved via `proveMaskedSumcheck`. -/
def proveCommittedLogUp (tr : Transcript) (pt : ProverTraceTable)
    (querySlice multSlice maskSlice : TraceSliceRef)
    (activeTableSlice? limbsHiSlice? : Option TraceSliceRef)
    (tablePairs lookupPairs : Array (E × E))
    (numQueries : Nat) (maskSeed : ByteArray) : CommittedLogUpProof × Transcript :=
  let mults := computeMultiplicities tablePairs lookupPairs
  let tr1 := absorbCommittedLogUpMeta tr pt.commitment.zkrsCommit.merkleRoot
    querySlice multSlice activeTableSlice? limbsHiSlice?
  let (beta, tr2) := tr1.challengeE "clogup.beta"
  let (gamma, tr3) := tr2.challengeE "clogup.gamma"
  let (vL, onesPad, lhsInvsPad) := buildLogUpLhsArrays beta gamma lookupPairs
  let (vR, multsPad, rhsInvsPad) := buildLogUpRhsArrays beta gamma tablePairs mults
  let claimedSum := innerProdE onesPad lhsInvsPad
  let maskL := deriveSumcheckMaskPoly (blake2bHash "KVProve/LUL" maskSeed) vL
  let maskR := deriveSumcheckMaskPoly (blake2bHash "KVProve/LUR" maskSeed) vR
  let (lhsSC, _, _, tr4) := proveMaskedSumcheck tr3 onesPad lhsInvsPad maskL maskSlice
  let (rhsSC, _, _, tr5) := proveMaskedSumcheck tr4 multsPad rhsInvsPad maskR maskSlice
  let msgVars := dimVars pt.commitment.zkrsCommit.encoding.messageWidth
  let (rTrace, tr6) := challengeVecE tr5 "clogup.rTrace" msgVars
  let slices := committedLogUpSlices querySlice multSlice activeTableSlice? limbsHiSlice?
  let (traceOpen, tr7) := proveTraceOpening tr6 pt slices rTrace numQueries
  ({ querySlice := querySlice
     multiplicitiesSlice := multSlice
     activeTableSlice := activeTableSlice?
     limbsHiSlice := limbsHiSlice?
     claimedRationalSum := claimedSum
     lhsSumcheck := lhsSC
     rhsSumcheck := rhsSC
     traceOpening := traceOpen }, tr7)

/-- **Round 1 Verifier (`verifyCommittedLogUp`):**
    Verify a Zero-Knowledge `CommittedLogUpProof` against `tc : TraceCommitment` (`C_trace^(t)`):
    1. Re-derives `(β, γ)` from slice coordinates and `C_trace^(t)` root (zero clear tables/mults).
    2. Verifies both `lhsSumcheck` and `rhsSumcheck` via `verifyMaskedSumcheck` against the
       common `claimedRationalSum`.
    3. Verifies `traceOpening` against `tc` authenticating all committed lookup slices. -/
def verifyCommittedLogUp (tr : Transcript) (tc : TraceCommitment)
    (numQueries : Nat) (proof : CommittedLogUpProof) : Option Transcript :=
  let tr1 := absorbCommittedLogUpMeta tr tc.zkrsCommit.merkleRoot
    proof.querySlice proof.multiplicitiesSlice proof.activeTableSlice proof.limbsHiSlice
  let (_beta, tr2) := tr1.challengeE "clogup.beta"
  let (_gamma, tr3) := tr2.challengeE "clogup.gamma"
  let vL := proof.lhsSumcheck.maskedRoundPolys.size
  let vR := proof.rhsSumcheck.maskedRoundPolys.size
  -- Strictly bound `lookupPairs.size ≤ 2^vL < 2^63 < goldilocksP` and `mults[j] < goldilocksP`
  if vL ≥ 63 || vR ≥ 63 then
    none
  else
  match verifyMaskedSumcheck tr3 vL proof.claimedRationalSum proof.lhsSumcheck with
  | none => none
  | some (_, _, tr4) =>
    match verifyMaskedSumcheck tr4 vR proof.claimedRationalSum proof.rhsSumcheck with
    | none => none
    | some (_, _, tr5) =>
      let msgVars := dimVars tc.zkrsCommit.encoding.messageWidth
      let (_rTrace, tr6) := challengeVecE tr5 "clogup.rTrace" msgVars
      let expectedSlices := committedLogUpSlices proof.querySlice proof.multiplicitiesSlice
        proof.activeTableSlice proof.limbsHiSlice
      if proof.traceOpening.slices != expectedSlices then
        none
      else
        verifyTraceOpening tr6 tc numQueries proof.traceOpening

end KVProve
