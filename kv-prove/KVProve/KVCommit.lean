import KVProve.Crypto
import KVProve.Incremental

/-!
# Blinded KV-Block Commitments & Folded Past-KV Openings (`KVProve/KVCommit.lean`)

Implements the Milestone 3a KV-cache commitment seam:
- **Round 1 (Verifier Contract & Blinding Spec):** `FoldedColOpening`, `FoldedKVOpeningProof`,
  and `verifyFoldedKVOpening` (deriving random folding challenge `α ∈ E` and query columns from
  `Transcript`, verifying `evalMLE combinedRow r == ∑ α^b · claimedEvals[b]`, and checking every
  queried column's BLAKE2b Merkle paths against `SessionState.kvBlocks[b].merkleRoot` and linear
  fold agreement).
- **Round 2 (Prover):** `commitKVBlock` (`perTurn`, appending fresh BLAKE2b-derived blinding rows
  and column salts from a per-turn seed, returning a compact 32-byte `KVBlockCommitment` for Bob
  and a warm `ProverKVBlock` for Alice so Turn `t + 1` does zero re-encoding / Merkle rebuilding)
  and `proveFoldedKVOpening`.
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Row Layout & Helper Functions -/

/-- Row index inside a `perTurn` KV block for `(layer, isValue, tokInBlock)`. -/
def kvBlockRowIndex (tokenCount layer : Nat) (isValue : Bool) (tokInBlock : Nat) : Nat :=
  (layer * 2 + (if isValue then 1 else 0)) * tokenCount + tokInBlock

/-- Number of multilinear column variables `ceil(log2(kvWidth))` for width `kvWidth`. -/
def kvColVars (kvWidth : Nat) : Nat :=
  if kvWidth ≤ 1 then 0 else Nat.log2 (kvWidth - 1) + 1

/-- Power-of-two padded column width `2 ^ kvColVars kvWidth`. -/
def kvPaddedWidth (kvWidth : Nat) : Nat :=
  2 ^ kvColVars kvWidth

/-- Compute `∑_{b=0}^{n-1} α^b · vals[b]` over `OnBytes.E`. -/
def foldPowersE (alpha : E) (vals : Array E) : E :=
  let rec go (b : Nat) (powA acc : E) : E :=
    if h : b < vals.size then
      go (b + 1) (mulE powA alpha) (addE acc (mulE powA (vals[b]'h)))
    else
      acc
  termination_by vals.size - b
  go 0 oneE zeroE

/-- Compute the leaf hash of a salted column vector in a committed KV block. -/
def kvColumnLeafHash (colIdx : Nat) (colSalt : ByteArray) (colVals : Array E) : ByteArray :=
  merkleHashLeaf colIdx (colSalt ++ eArrayToBytes colVals)

/-! ## 2. Round 1 — Folded Past-KV Opening Proof Types & Verifier -/

/-- One queried column opening across all committed past KV blocks `0 .. B - 1`. -/
structure FoldedColOpening where
  colIdx : Nat
  /-- Column values `blockCols[b]` (length `kvBlocks[b].committedRows`) for each past block `b`. -/
  blockCols : Array (Array E)
  /-- Per-block column salt `blockSalts[b]` (32 bytes) for each past block `b`. -/
  blockSalts : Array ByteArray
  /-- BLAKE2b Merkle authentication path `merklePaths[b]` against `kvBlocks[b].merkleRoot`. -/
  merklePaths : Array MerklePath
  deriving Inhabited

/-- Proof that `claimedEvals[b] = evalMLE (Block_b.row[rowIndices[b]]) r` for all past blocks
    `b = 0 .. B - 1`, folded via a single random challenge `α ∈ E` into `combinedRow`. -/
structure FoldedKVOpeningProof where
  /-- Target row index inside each past block `b`. -/
  rowIndices : Array Nat
  /-- Claimed multilinear evaluation `evalMLE (Block_b.row[rowIndices[b]]) r` for each block `b`. -/
  claimedEvals : Array E
  /-- Folded row `∑_{b=0}^{B-1} α^b · Block_b.row[rowIndices[b]]` (length `paddedWidth`). -/
  combinedRow : Array E
  /-- Column openings verifying `combinedRow` against every past block's Merkle root. -/
  colOpenings : Array FoldedColOpening
  deriving Inhabited

/-- Absorb folded-opening statement and squeeze folding challenge `α ∈ E`. -/
def absorbFoldedStatement (tr : Transcript) (kvBlocks : Array KVBlockCommitment)
    (rowIndices : Array Nat) (r : Array E) (claimedEvals : Array E) : E × Transcript :=
  let tr1 := (List.range kvBlocks.size).foldl (fun t b =>
    let blk := kvBlocks.getD b default
    let t1 := t.absorbBytes "kv.root" blk.merkleRoot
    let t2 := t1.absorbBytes "kv.row" (u64ToLEBytes (rowIndices.getD b 0).toUInt64)
    t2.absorbE "kv.eval" (claimedEvals.getD b zeroE)) tr
  let tr2 := r.foldl (fun t ri => t.absorbE "kv.r" ri) tr1
  tr2.challengeE "kv.fold.alpha"

/-- Derive the list of column indices to open for `paddedWidth` and `numQueries`.
    When `paddedWidth ≤ numQueries`, opens all columns `0 .. paddedWidth - 1` deterministically;
    otherwise samples `numQueries` columns from the Fiat–Shamir transcript. -/
def deriveQueryColumns (tr : Transcript) (paddedWidth numQueries : Nat) :
    Array Nat × Transcript :=
  if paddedWidth ≤ numQueries then
    let cols := Array.ofFn (n := paddedWidth) fun ⟨j, _⟩ => j
    let tr' := tr.absorbBytes "kv.qall" (u64ToLEBytes paddedWidth.toUInt64)
    (cols, tr')
  else
    let rec go (k : Nat) (t : Transcript) (acc : Array Nat) : Array Nat × Transcript :=
      match k with
      | 0 => (acc, t)
      | k' + 1 =>
        let (idx, t') := t.challengeNat "kv.qcol" paddedWidth
        go k' t' (acc.push idx)
    go numQueries tr #[]

/-- **Round 1 Verifier:** Verify a `FoldedKVOpeningProof` against Bob's committed
    `kvBlocks : Array KVBlockCommitment` (zero access to raw past KV entries!).
    Checks:
    1. Structural sizes match `kvBlocks.size` and `paddedWidth`.
    2. `evalMLE proof.combinedRow r == ∑ α^b · proof.claimedEvals[b]`.
    3. Every queried column `colIdx` has valid BLAKE2b Merkle paths against every
       `kvBlocks[b].merkleRoot`, and `proof.combinedRow[colIdx] == ∑ α^b · blockCols[b][rowIndices[b]]`. -/
def verifyFoldedKVOpening (tr : Transcript) (kvBlocks : Array KVBlockCommitment)
    (r : Array E) (numQueries : Nat) (proof : FoldedKVOpeningProof) : Option Transcript :=
  if kvBlocks.size == 0 then
    if proof.rowIndices.size == 0 && proof.claimedEvals.size == 0 &&
       proof.colOpenings.size == 0 then some tr else none
  else
    let numBlocks := kvBlocks.size
    let kvWidth := (kvBlocks.getD 0 default).kvWidth
    let paddedWidth := kvPaddedWidth kvWidth
    if proof.rowIndices.size != numBlocks || proof.claimedEvals.size != numBlocks ||
       proof.combinedRow.size != paddedWidth || r.size != kvColVars kvWidth then
      none
    else
      -- Check every block has consistent width and valid target row index
      let metaOk := (List.range numBlocks).all fun b =>
        let blk := kvBlocks.getD b default
        let rIdx := proof.rowIndices.getD b 0
        blk.kvWidth == kvWidth && rIdx < blk.committedRows
      if !metaOk then
        none
      else
        let (alpha, tr1) :=
          absorbFoldedStatement tr kvBlocks proof.rowIndices r proof.claimedEvals
        let tr2 := tr1.absorbBytes "kv.combined" (eArrayToBytes proof.combinedRow)
        -- Check folded MLE evaluation agreement
        let lhsEval := evalMLE proof.combinedRow r
        let rhsEval := foldPowersE alpha proof.claimedEvals
        if lhsEval != rhsEval then
          none
        else
          -- Derive queried column indices and verify Merkle paths + linear fold agreement
          let (qCols, tr3) := deriveQueryColumns tr2 paddedWidth numQueries
          if proof.colOpenings.size != qCols.size then
            none
          else
            let openingsOk := (List.range qCols.size).all fun q =>
              let expectedCol := qCols.getD q 0
              let op := proof.colOpenings.getD q default
              if op.colIdx != expectedCol ||
                 op.blockCols.size != numBlocks ||
                 op.blockSalts.size != numBlocks ||
                 op.merklePaths.size != numBlocks then
                false
              else
                let merkleOk := (List.range numBlocks).all fun b =>
                  let blk := kvBlocks.getD b default
                  let colVals := op.blockCols.getD b #[]
                  let salt := op.blockSalts.getD b ByteArray.empty
                  let path := op.merklePaths.getD b default
                  colVals.size == blk.committedRows &&
                  path.index == expectedCol &&
                  MerkleTree.verifyPath blk.merkleRoot
                    (kvColumnLeafHash expectedCol salt colVals) path
                if !merkleOk then
                  false
                else
                  let colAtRows := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
                    let colVals := op.blockCols.getD b #[]
                    let rIdx := proof.rowIndices.getD b 0
                    colVals.getD rIdx zeroE
                  let expectedFold := foldPowersE alpha colAtRows
                  proof.combinedRow.getD expectedCol zeroE == expectedFold
            if openingsOk then some tr3 else none

/-! ## 3. Round 2 — Warm Prover Block Commitment & Folded Opening Prover -/

/-- Warm prover-side KV block kept in Alice's `ProverState` across turns so Turn `t + 1`
    performs zero re-encoding and zero Merkle-tree rebuilding. -/
structure ProverKVBlock where
  commitment : KVBlockCommitment
  paddedWidth : Nat
  colVars : Nat
  /-- Row-major matrix `(realRows + blindingRows) × paddedWidth`. -/
  rows : Array (Array E)
  /-- Column-major transpose `paddedWidth × (realRows + blindingRows)`. -/
  cols : Array (Array E)
  /-- Fresh 32-byte per-column salts derived from the per-turn seed. -/
  colSalts : Array ByteArray
  /-- Pre-built column-oriented BLAKE2b Merkle tree. -/
  tree : MerkleTree
  deriving Inhabited

/-- Derive a fresh blinding element in `OnBytes.E` from `(turnSeed, row, col)`. -/
def deriveBlindingE (turnSeed : ByteArray) (row col : Nat) : E :=
  let msg := turnSeed ++ u64ToLEBytes row.toUInt64 ++ u64ToLEBytes col.toUInt64
  bytesToE (blake2bHash "KVProve/Blind" msg)

/-- Derive a fresh 32-byte column salt from `(turnSeed, col)`. -/
def deriveColSalt (turnSeed : ByteArray) (col : Nat) : ByteArray :=
  blake2bHash "KVProve/ColSalt" (turnSeed ++ u64ToLEBytes col.toUInt64)

/-- **Round 2 Prover (`commitKVBlock`):** Commit one turn's `newBlocks : Array LayerKV`
    (`perTurn` layout) with `blindingRows` fresh BLAKE2b-derived blinding rows and per-column
    salts from `turnSeed`. Returns `(commitment, warmProverBlock)`. -/
def commitKVBlock (newBlocks : Array LayerKV) (turnIndex startPos kvWidth : Nat)
    (blindingRows : Nat) (turnSeed : ByteArray) : KVBlockCommitment × ProverKVBlock :=
  let numLayers := newBlocks.size
  let tokenCount := if h : 0 < newBlocks.size then (newBlocks[0]'h).keys.size else 0
  let colVars := kvColVars kvWidth
  let paddedWidth := kvPaddedWidth kvWidth
  let realRows := numLayers * 2 * tokenCount
  let totalRows := realRows + blindingRows
  -- Build real data rows: (layer, isValue, tokInBlock)
  let rows : Array (Array E) := Array.ofFn (n := totalRows) fun ⟨r, _⟩ =>
    if r < realRows then
      let blockIdx := r / tokenCount
      let tokInBlock := r % tokenCount
      let layer := blockIdx / 2
      let isValue := blockIdx % 2 == 1
      let lkv := newBlocks.getD layer default
      let mat := if isValue then lkv.values else lkv.keys
      let vec := mat.entry tokInBlock
      Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
        if c < kvWidth then intToE (vec.entry c) else zeroE
    else
      Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
        deriveBlindingE turnSeed r c
  -- Transpose to columns for column-oriented Merkle commitment
  let cols : Array (Array E) := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
    Array.ofFn (n := totalRows) fun ⟨r, _⟩ => (rows.getD r #[]).getD c zeroE
  let colSalts : Array ByteArray := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
    deriveColSalt turnSeed c
  let leafPayloads : Array ByteArray := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
    (colSalts.getD c ByteArray.empty) ++ eArrayToBytes (cols.getD c #[])
  let tree := MerkleTree.build leafPayloads
  let saltDigest := blake2bHash "KVProve/SaltDig" turnSeed
  let commit : KVBlockCommitment :=
    { merkleRoot := tree.root
      saltDigest := saltDigest
      turnIndex := turnIndex
      startPos := startPos
      tokenCount := tokenCount
      committedRows := totalRows
      numLayers := numLayers
      kvWidth := kvWidth
      layout := .perTurn }
  let proverBlk : ProverKVBlock :=
    { commitment := commit
      paddedWidth := paddedWidth
      colVars := colVars
      rows := rows
      cols := cols
      colSalts := colSalts
      tree := tree }
  (commit, proverBlk)

/-- **Round 2 Prover (`proveFoldedKVOpening`):** Generate a `FoldedKVOpeningProof` across
    all warm past `ProverKVBlock`s without re-encoding or rebuilding any Merkle trees. -/
def proveFoldedKVOpening (tr : Transcript) (pastBlocks : Array ProverKVBlock)
    (rowIndices : Array Nat) (r : Array E) (numQueries : Nat) :
    FoldedKVOpeningProof × Transcript :=
  if pastBlocks.size == 0 then
    ({ rowIndices := #[], claimedEvals := #[], combinedRow := #[], colOpenings := #[] }, tr)
  else
    let numBlocks := pastBlocks.size
    let paddedWidth := (pastBlocks.getD 0 default).paddedWidth
    let commitments := pastBlocks.map (·.commitment)
    let claimedEvals := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
      let blk := pastBlocks.getD b default
      let row := blk.rows.getD (rowIndices.getD b 0) #[]
      evalMLE row r
    let (alpha, tr1) :=
      absorbFoldedStatement tr commitments rowIndices r claimedEvals
    let combinedRow := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
      let entries := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
        let blk := pastBlocks.getD b default
        let rIdx := rowIndices.getD b 0
        (blk.rows.getD rIdx #[]).getD c zeroE
      foldPowersE alpha entries
    let tr2 := tr1.absorbBytes "kv.combined" (eArrayToBytes combinedRow)
    let (qCols, tr3) := deriveQueryColumns tr2 paddedWidth numQueries
    let colOpenings := qCols.map fun colIdx =>
      let blockCols := pastBlocks.map fun blk => blk.cols.getD colIdx #[]
      let blockSalts := pastBlocks.map fun blk => blk.colSalts.getD colIdx ByteArray.empty
      let merklePaths := pastBlocks.map fun blk => blk.tree.openCol colIdx
      { colIdx := colIdx
        blockCols := blockCols
        blockSalts := blockSalts
        merklePaths := merklePaths }
    ({ rowIndices := rowIndices
       claimedEvals := claimedEvals
       combinedRow := combinedRow
       colOpenings := colOpenings }, tr3)

end KVProve
