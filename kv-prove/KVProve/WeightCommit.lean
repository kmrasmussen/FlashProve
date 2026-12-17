import KVProve.Sumcheck
import KVProve.KVCommit

/-!
# Offline Weight Commitment & Batched MatMul Openings (`KVProve/WeightCommit.lean`)

Implements the offline weight-commitment phase for Milestone 3b (zero Mathlib, zero `sorry`):
- **Round 1 (Protocol Contract & Verifier):**
  - `WeightCommitment`: 32-byte top-level BLAKE2b Merkle root `C_M` over all model weight matrices
    (`embedding`, per-layer `Wq, Wk, Wv, Wo, W_gate, W_up, W_down`, and `head`) plus shape metadata.
  - `WeightOpeningProof` & `verifyWeightOpening`: verifies a claimed multilinear evaluation
    `W(rRow, rCol) = claimedEval` against `C_M` using column-oriented Merkle openings.
  - `WeightRowOpeningProof` & `verifyWeightRowOpening`: verifies an embedding row lookup
    `W_emb[tok] = row` against `C_M`.
  - `BatchMatMulProof` & `verifyBatchMatMul`: verifies `Y[u] = X[u] · W` for all positions
    `u < m` in a turn chunk using random row folding + `Sumcheck` + `verifyWeightOpening` against `C_M`.
- **Round 2 (Prover):**
  - `commitWeights (s : Settings) (w : Weights) : WeightCommitment × ProverWeights`
  - `proveWeightOpening`, `proveWeightRowOpening`, `proveBatchMatMul`
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Weight Matrix Indexing & Helpers -/

/-- Enumeration of committed weight matrix roles in a dense GQA model. -/
inductive WeightMatrixKind where
  | embedding
  | wq
  | wk
  | wv
  | wo
  | wGate
  | wUp
  | wDown
  | head
  deriving Repr, DecidableEq, Inhabited

/-- Canonical index of each weight matrix in the top-level commitment tree `C_M`.
    Layout: `0 = embedding`, `1 + 7*l + {0..6} = layer l matrices`, `1 + 7*L = head`. -/
def weightMatrixIndex (numLayers : Nat) (kind : WeightMatrixKind) (layer : Nat := 0) : Nat :=
  match kind with
  | .embedding => 0
  | .wq        => 1 + 7 * layer + 0
  | .wk        => 1 + 7 * layer + 1
  | .wv        => 1 + 7 * layer + 2
  | .wo        => 1 + 7 * layer + 3
  | .wGate     => 1 + 7 * layer + 4
  | .wUp       => 1 + 7 * layer + 5
  | .wDown     => 1 + 7 * layer + 6
  | .head      => 1 + 7 * numLayers

/-- Total number of committed weight matrices for a dense model with `numLayers` layers. -/
def totalWeightMatrices (numLayers : Nat) : Nat :=
  2 + 7 * numLayers

/-- Number of multilinear variables `ceil(log2(n))` for dimension `n`. -/
def dimVars (n : Nat) : Nat :=
  if n ≤ 1 then 0 else Nat.log2 (n - 1) + 1

/-- Power-of-two padded dimension `2 ^ dimVars n`. -/
def dimPadded (n : Nat) : Nat :=
  2 ^ dimVars n

/-- Serialize a matrix metadata leaf `(matIdx, rows, cols, matRoot)` for the top-level tree `C_M`. -/
def weightMatMetaPayload (matIdx rows cols : Nat) (matRoot : Digest) : ByteArray :=
  u64ToLEBytes matIdx.toUInt64 ++ u64ToLEBytes rows.toUInt64 ++
    u64ToLEBytes cols.toUInt64 ++ matRoot

/-- BLAKE2b leaf hash for a matrix entry in the top-level weight commitment tree `C_M`. -/
def weightMatMetaLeaf (matIdx rows cols : Nat) (matRoot : Digest) : ByteArray :=
  merkleHashLeaf matIdx (weightMatMetaPayload matIdx rows cols matRoot)

/-- BLAKE2b leaf hash for a salted column of a committed weight matrix. -/
def weightColLeafHash (colIdx : Nat) (colSalt : ByteArray) (colVals : Array E) : ByteArray :=
  merkleHashLeaf colIdx (colSalt ++ eArrayToBytes colVals)

/-- Squeeze `k` random field challenges from `tr` with tag `tag`. -/
def challengeVecE (tr : Transcript) (tag : String) (k : Nat) : Array E × Transcript :=
  let rec go (rem : Nat) (t : Transcript) (acc : Array E) : Array E × Transcript :=
    match rem with
    | 0 => (acc, t)
    | rem' + 1 =>
      let (r, t') := t.challengeE tag
      go rem' t' (acc.push r)
  go k tr #[]

/-- Fold a batch of `m` rows `rows[0..m-1]` of length `len` using powers of `rho`:
    `out[j] = ∑_{u=0}^{m-1} rho^u · rows[u][j]`, zero-padded to `paddedLen`. -/
def foldMatrixRowsE (rho : E) (rows : Array (Array E)) (paddedLen : Nat) : Array E :=
  Array.ofFn (n := paddedLen) fun ⟨j, _⟩ =>
    let col := Array.ofFn (n := rows.size) fun ⟨u, _⟩ => (rows.getD u #[]).getD j zeroE
    foldPowersE rho col

/-! ## 2. Round 1 — Weight Commitment, Openings & Batched MatMul Verifier -/

/-- Offline public commitment `C_M` to all model weight matrices.
    Bob holds ONLY this compact struct — zero weight entries! -/
structure WeightCommitment where
  /-- 32-byte top-level BLAKE2b Merkle root `C_M` binding all weight matrices. -/
  root : Digest
  layers : Nat
  width : Nat
  queryWidth : Nat
  keyValueWidth : Nat
  hidden : Nat
  vocabulary : Nat
  matrixCount : Nat
  deriving Inhabited

/-- Check that `wc` matches the model `Settings`. -/
def WeightCommitment.matchesSettings (wc : WeightCommitment) (s : Settings) : Bool :=
  wc.layers == s.layers &&
  wc.width == s.width &&
  wc.queryWidth == s.queryWidth &&
  wc.keyValueWidth == s.keyValueWidth &&
  wc.hidden == s.hidden &&
  wc.vocabulary == s.vocabulary &&
  wc.matrixCount == totalWeightMatrices s.layers

/-- One queried column opening for a committed weight matrix. -/
structure WeightColOpening where
  colIdx : Nat
  colVals : Array E
  colSalt : ByteArray
  colPath : MerklePath
  deriving Inhabited

/-- Proof of a multilinear evaluation `W(rRow, rCol) = claimedEval` against `WeightCommitment.root`. -/
structure WeightOpeningProof where
  matIdx : Nat
  rows : Nat
  cols : Nat
  matRoot : Digest
  matPath : MerklePath
  /-- Column-wise folded evaluations `foldedRow[j] = evalMLE W[:, j] rRow` (length `dimPadded cols`). -/
  foldedRow : Array E
  /-- Queried column openings verifying `foldedRow` against `matRoot`. -/
  colOpenings : Array WeightColOpening
  deriving Inhabited

/-- **Round 1 Verifier (`verifyWeightOpening`):** Verify `W(rRow, rCol) == claimedEval`
    against `wc.root` (`C_M`) with zero access to raw weights. -/
def verifyWeightOpening (tr : Transcript) (wc : WeightCommitment)
    (matIdx expectedRows expectedCols : Nat)
    (rRow rCol : Array E) (claimedEval : E) (numQueries : Nat)
    (proof : WeightOpeningProof) : Option Transcript :=
  let rowVars := dimVars expectedRows
  let colVars := dimVars expectedCols
  let paddedRows := dimPadded expectedRows
  let paddedCols := dimPadded expectedCols
  if proof.matIdx != matIdx || proof.rows != expectedRows || proof.cols != expectedCols ||
     matIdx ≥ wc.matrixCount ||
     rRow.size != rowVars || rCol.size != colVars ||
     proof.foldedRow.size != paddedCols then
    none
  else
    -- 1. Verify matrix root + shape metadata is committed inside `wc.root` (C_M)
    let matLeaf := weightMatMetaLeaf matIdx expectedRows expectedCols proof.matRoot
    if proof.matPath.index != matIdx ||
       !MerkleTree.verifyPath wc.root matLeaf proof.matPath then
      none
    else
      -- 2. Check MLE evaluation of `foldedRow` at `rCol` equals `claimedEval`
      if evalMLE proof.foldedRow rCol != claimedEval then
        none
      else
        -- 3. Absorb opening statement and derive queried columns
        let tr1 := tr
          |>.absorbBytes "wt.meta" (weightMatMetaPayload matIdx expectedRows expectedCols proof.matRoot)
          |>.absorbE "wt.eval" claimedEval
          |>.absorbBytes "wt.rRow" (eArrayToBytes rRow)
          |>.absorbBytes "wt.rCol" (eArrayToBytes rCol)
          |>.absorbBytes "wt.folded" (eArrayToBytes proof.foldedRow)
        let (qCols, tr2) := deriveQueryColumns tr1 paddedCols numQueries
        if proof.colOpenings.size != qCols.size then
          none
        else
          -- 4. Verify each queried column's Merkle path and `evalMLE colVals rRow == foldedRow[colIdx]`
          let colsOk := (List.range qCols.size).all fun q =>
            let expectedCol := qCols.getD q 0
            let op := proof.colOpenings.getD q default
            op.colIdx == expectedCol &&
            op.colVals.size == paddedRows &&
            op.colPath.index == expectedCol &&
            MerkleTree.verifyPath proof.matRoot
              (weightColLeafHash expectedCol op.colSalt op.colVals) op.colPath &&
            (evalMLE op.colVals rRow == proof.foldedRow.getD expectedCol zeroE)
          if colsOk then some tr2 else none

/-- Proof that row `rowIdx` of a committed weight matrix (e.g. `embedding`) equals `claimedRow`. -/
structure WeightRowOpeningProof where
  matIdx : Nat
  rows : Nat
  cols : Nat
  rowIdx : Nat
  matRoot : Digest
  matPath : MerklePath
  colOpenings : Array WeightColOpening
  deriving Inhabited

/-- **Round 1 Verifier (`verifyWeightRowOpening`):** Verify that row `rowIdx` of matrix `matIdx`
    equals `claimedRow` against `wc.root` (`C_M`). -/
def verifyWeightRowOpening (tr : Transcript) (wc : WeightCommitment)
    (matIdx expectedRows expectedCols rowIdx : Nat) (claimedRow : Array E)
    (numQueries : Nat) (proof : WeightRowOpeningProof) : Option Transcript :=
  let paddedRows := dimPadded expectedRows
  let paddedCols := dimPadded expectedCols
  if proof.matIdx != matIdx || proof.rows != expectedRows || proof.cols != expectedCols ||
     proof.rowIdx != rowIdx || matIdx ≥ wc.matrixCount || rowIdx ≥ expectedRows ||
     claimedRow.size != expectedCols then
    none
  else
    let matLeaf := weightMatMetaLeaf matIdx expectedRows expectedCols proof.matRoot
    if proof.matPath.index != matIdx ||
       !MerkleTree.verifyPath wc.root matLeaf proof.matPath then
      none
    else
      let tr1 := tr
        |>.absorbBytes "wt.row.meta" (weightMatMetaPayload matIdx expectedRows expectedCols proof.matRoot)
        |>.absorbBytes "wt.row.idx" (u64ToLEBytes rowIdx.toUInt64)
        |>.absorbBytes "wt.row.vals" (eArrayToBytes claimedRow)
      let (qCols, tr2) := deriveQueryColumns tr1 paddedCols numQueries
      if proof.colOpenings.size != qCols.size then
        none
      else
        let colsOk := (List.range qCols.size).all fun q =>
          let expectedCol := qCols.getD q 0
          let op := proof.colOpenings.getD q default
          let expectedVal := if expectedCol < expectedCols then claimedRow.getD expectedCol zeroE else zeroE
          op.colIdx == expectedCol &&
          op.colVals.size == paddedRows &&
          op.colPath.index == expectedCol &&
          MerkleTree.verifyPath proof.matRoot
            (weightColLeafHash expectedCol op.colSalt op.colVals) op.colPath &&
          (op.colVals.getD rowIdx zeroE == expectedVal)
        if colsOk then some tr2 else none

/-- Batched MatMul proof verifying `Y[u] = X[u] · W` for all `u < m` against `C_M`. -/
structure BatchMatMulProof where
  matIdx : Nat
  rows : Nat
  cols : Nat
  /-- Degree-2 sumcheck reducing `evalMLE yFold rCol = ∑_i xFold[i] · W_col(i)` to `rRow`. -/
  sumcheck : SumcheckProof
  /-- Claimed weight evaluation `W(rRow, rCol)` verified by `weightOpening`. -/
  claimedWEval : E
  /-- Weight opening proof binding `W(rRow, rCol)` to `WeightCommitment.root` (`C_M`). -/
  weightOpening : WeightOpeningProof
  deriving Inhabited

/-- **Round 1 Verifier (`verifyBatchMatMul`):** Verify `Y[u] = X[u] · W` for all `u < X.size`
    using random row folding, `verifySumcheck`, and `verifyWeightOpening` against `wc.root` (`C_M`). -/
def verifyBatchMatMul (tr : Transcript) (wc : WeightCommitment)
    (matIdx rows cols : Nat) (X Y : Array (Array E)) (numQueries : Nat)
    (proof : BatchMatMulProof) : Option Transcript :=
  if proof.matIdx != matIdx || proof.rows != rows || proof.cols != cols ||
     X.size != Y.size then
    none
  else
    let rowVars := dimVars rows
    let colVars := dimVars cols
    let paddedRows := dimPadded rows
    let paddedCols := dimPadded cols
    -- Absorb X and Y statements into transcript
    let tr1 := tr.absorbBytes "mm.meta"
      (u64ToLEBytes matIdx.toUInt64 ++ u64ToLEBytes rows.toUInt64 ++
       u64ToLEBytes cols.toUInt64 ++ u64ToLEBytes X.size.toUInt64)
    let tr2 := X.foldl (fun t row => t.absorbBytes "mm.X" (eArrayToBytes row)) tr1
    let tr3 := Y.foldl (fun t row => t.absorbBytes "mm.Y" (eArrayToBytes row)) tr2
    -- Draw random row-folding challenge `rho` and column-evaluation point `rCol`
    let (rho, tr4) := tr3.challengeE "mm.rho"
    let (rCol, tr5) := challengeVecE tr4 "mm.rCol" colVars
    let xFold := foldMatrixRowsE rho X paddedRows
    let yFold := foldMatrixRowsE rho Y paddedCols
    let claimedDot := evalMLE yFold rCol
    match verifySumcheck tr5 rowVars claimedDot proof.sumcheck with
    | none => none
    | some (rRow, finalClaim, tr6) =>
      let xEval := evalMLE xFold rRow
      if finalClaim != mulE xEval proof.claimedWEval then
        none
      else
        verifyWeightOpening tr6 wc matIdx rows cols rRow rCol proof.claimedWEval
          numQueries proof.weightOpening

/-! ## 3. Round 2 — Offline Weight Commitment & Opening Prover -/

/-- Pre-committed prover-side representation of a single weight matrix. -/
structure ProverWeightMatrix where
  matIdx : Nat
  rows : Nat
  cols : Nat
  paddedRows : Nat
  paddedCols : Nat
  /-- Row-major `paddedRows × paddedCols` entries in `OnBytes.E`. -/
  rowMajor : Array (Array E)
  /-- Column-major `paddedCols × paddedRows` entries in `OnBytes.E`. -/
  colMajor : Array (Array E)
  /-- 32-byte per-column salts. -/
  colSalts : Array ByteArray
  /-- Column-oriented BLAKE2b Merkle tree for this matrix. -/
  tree : MerkleTree
  deriving Inhabited

/-- Complete offline prover weight store (warm across all turns of all sessions). -/
structure ProverWeights where
  commitment : WeightCommitment
  matrices : Array ProverWeightMatrix
  topTree : MerkleTree
  deriving Inhabited

/-- Commit a single integer `Matrix` into a `ProverWeightMatrix`. -/
def commitSingleMatrix (matIdx rows cols : Nat) (mat : Matrix)
    (seed : ByteArray) : ProverWeightMatrix :=
  let paddedRows := dimPadded rows
  let paddedCols := dimPadded cols
  let rowMajor : Array (Array E) := Array.ofFn (n := paddedRows) fun ⟨r, _⟩ =>
    Array.ofFn (n := paddedCols) fun ⟨c, _⟩ =>
      if r < rows && c < cols then intToE ((mat.entry r).entry c) else zeroE
  let colMajor : Array (Array E) := Array.ofFn (n := paddedCols) fun ⟨c, _⟩ =>
    Array.ofFn (n := paddedRows) fun ⟨r, _⟩ => (rowMajor.getD r #[]).getD c zeroE
  let colSalts : Array ByteArray := Array.ofFn (n := paddedCols) fun ⟨c, _⟩ =>
    blake2bHash "KVProve/WtSalt" (seed ++ u64ToLEBytes matIdx.toUInt64 ++ u64ToLEBytes c.toUInt64)
  let leafPayloads : Array ByteArray := Array.ofFn (n := paddedCols) fun ⟨c, _⟩ =>
    (colSalts.getD c ByteArray.empty) ++ eArrayToBytes (colMajor.getD c #[])
  let tree := MerkleTree.build leafPayloads
  { matIdx, rows, cols, paddedRows, paddedCols, rowMajor, colMajor, colSalts, tree }

/-- **Round 2 Offline Phase (`commitWeights`):** Commit all dense-model weight matrices
    (`embedding`, per-layer `Wq, Wk, Wv, Wo, W_gate, W_up, W_down`, and `head`) into a
    single 32-byte Merkle root `WeightCommitment.root` (`C_M`) and warm `ProverWeights`. -/
def commitWeights (s : Settings) (w : Weights)
    (seed : ByteArray := blake2bHash "KVProve/WtSeed" "offline-weight-commit-v1".toUTF8) :
    WeightCommitment × ProverWeights :=
  let mats : Array ProverWeightMatrix := Id.run do
    let mut arr : Array ProverWeightMatrix := #[]
    arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .embedding)
      s.vocabulary s.width w.embedding seed)
    for l in List.range s.layers do
      let lw := w.perLayer.entry l
      arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wq l)
        s.width s.queryWidth lw.query seed)
      arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wk l)
        s.width s.keyValueWidth lw.key seed)
      arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wv l)
        s.width s.keyValueWidth lw.value seed)
      arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wo l)
        s.queryWidth s.width lw.output seed)
      arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wGate l)
        s.width s.hidden lw.shared.gate seed)
      arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wUp l)
        s.width s.hidden lw.shared.up seed)
      arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .wDown l)
        s.hidden s.width lw.shared.down seed)
    arr := arr.push (commitSingleMatrix (weightMatrixIndex s.layers .head)
      s.width s.vocabulary w.head seed)
    return arr
  let topPayloads : Array ByteArray := mats.map fun pm =>
    weightMatMetaPayload pm.matIdx pm.rows pm.cols pm.tree.root
  let topTree := MerkleTree.build topPayloads
  let wc : WeightCommitment :=
    { root := topTree.root
      layers := s.layers
      width := s.width
      queryWidth := s.queryWidth
      keyValueWidth := s.keyValueWidth
      hidden := s.hidden
      vocabulary := s.vocabulary
      matrixCount := mats.size }
  let pw : ProverWeights :=
    { commitment := wc
      matrices := mats
      topTree := topTree }
  (wc, pw)

/-- **Round 2 Prover (`proveWeightOpening`):** Prove `W(rRow, rCol)` against `pw.commitment.root`. -/
def proveWeightOpening (tr : Transcript) (pw : ProverWeights) (matIdx : Nat)
    (rRow rCol : Array E) (numQueries : Nat) :
    WeightOpeningProof × E × Transcript :=
  let pm := pw.matrices.getD matIdx default
  let foldedRow : Array E := Array.ofFn (n := pm.paddedCols) fun ⟨j, _⟩ =>
    evalMLE (pm.colMajor.getD j #[]) rRow
  let claimedEval := evalMLE foldedRow rCol
  let tr1 := tr
    |>.absorbBytes "wt.meta" (weightMatMetaPayload pm.matIdx pm.rows pm.cols pm.tree.root)
    |>.absorbE "wt.eval" claimedEval
    |>.absorbBytes "wt.rRow" (eArrayToBytes rRow)
    |>.absorbBytes "wt.rCol" (eArrayToBytes rCol)
    |>.absorbBytes "wt.folded" (eArrayToBytes foldedRow)
  let (qCols, tr2) := deriveQueryColumns tr1 pm.paddedCols numQueries
  let colOpenings : Array WeightColOpening := qCols.map fun colIdx =>
    { colIdx := colIdx
      colVals := pm.colMajor.getD colIdx #[]
      colSalt := pm.colSalts.getD colIdx ByteArray.empty
      colPath := pm.tree.openCol colIdx }
  let proof : WeightOpeningProof :=
    { matIdx := pm.matIdx
      rows := pm.rows
      cols := pm.cols
      matRoot := pm.tree.root
      matPath := pw.topTree.openCol pm.matIdx
      foldedRow := foldedRow
      colOpenings := colOpenings }
  (proof, claimedEval, tr2)

/-- **Round 2 Prover (`proveWeightRowOpening`):** Prove row `rowIdx` of matrix `matIdx`
    equals `claimedRow` against `pw.commitment.root`. -/
def proveWeightRowOpening (tr : Transcript) (pw : ProverWeights) (matIdx rowIdx : Nat)
    (claimedRow : Array E) (numQueries : Nat) :
    WeightRowOpeningProof × Transcript :=
  let pm := pw.matrices.getD matIdx default
  let tr1 := tr
    |>.absorbBytes "wt.row.meta" (weightMatMetaPayload pm.matIdx pm.rows pm.cols pm.tree.root)
    |>.absorbBytes "wt.row.idx" (u64ToLEBytes rowIdx.toUInt64)
    |>.absorbBytes "wt.row.vals" (eArrayToBytes claimedRow)
  let (qCols, tr2) := deriveQueryColumns tr1 pm.paddedCols numQueries
  let colOpenings : Array WeightColOpening := qCols.map fun colIdx =>
    { colIdx := colIdx
      colVals := pm.colMajor.getD colIdx #[]
      colSalt := pm.colSalts.getD colIdx ByteArray.empty
      colPath := pm.tree.openCol colIdx }
  let proof : WeightRowOpeningProof :=
    { matIdx := pm.matIdx
      rows := pm.rows
      cols := pm.cols
      rowIdx := rowIdx
      matRoot := pm.tree.root
      matPath := pw.topTree.openCol pm.matIdx
      colOpenings := colOpenings }
  (proof, tr2)

/-- **Round 2 Prover (`proveBatchMatMul`):** Prove `Y[u] = X[u] · W` for all `u < X.size`
    using random row folding, `proveSumcheck`, and `proveWeightOpening`. -/
def proveBatchMatMul (tr : Transcript) (pw : ProverWeights) (matIdx : Nat)
    (X Y : Array (Array E)) (numQueries : Nat) :
    BatchMatMulProof × Transcript :=
  let pm := pw.matrices.getD matIdx default
  let colVars := dimVars pm.cols
  let tr1 := tr.absorbBytes "mm.meta"
    (u64ToLEBytes pm.matIdx.toUInt64 ++ u64ToLEBytes pm.rows.toUInt64 ++
     u64ToLEBytes pm.cols.toUInt64 ++ u64ToLEBytes X.size.toUInt64)
  let tr2 := X.foldl (fun t row => t.absorbBytes "mm.X" (eArrayToBytes row)) tr1
  let tr3 := Y.foldl (fun t row => t.absorbBytes "mm.Y" (eArrayToBytes row)) tr2
  let (rho, tr4) := tr3.challengeE "mm.rho"
  let (rCol, tr5) := challengeVecE tr4 "mm.rCol" colVars
  let xFold := foldMatrixRowsE rho X pm.paddedRows
  -- Compute W_col(i) = evalMLE W[i, :] rCol for i = 0 .. paddedRows - 1
  let wCol : Array E := Array.ofFn (n := pm.paddedRows) fun ⟨i, _⟩ =>
    evalMLE (pm.rowMajor.getD i #[]) rCol
  let (scProof, rRow, _finalVal, tr6) := proveSumcheck tr5 xFold wCol
  let (wtOpen, claimedWEval, tr7) := proveWeightOpening tr6 pw matIdx rRow rCol numQueries
  let proof : BatchMatMulProof :=
    { matIdx := pm.matIdx
      rows := pm.rows
      cols := pm.cols
      sumcheck := scProof
      claimedWEval := claimedWEval
      weightOpening := wtOpen }
  (proof, tr7)

end KVProve
