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

/-! ## 4. Milestone 3.1b — `F`-Native 8-Byte KV Leaves & Binary LSM KV Compaction -/

/-- Exact number of active power-of-two LSM KV blocks after `t` turns (Hamming weight / binary
    popcount of `t`). E.g. `popcount 0 = 0`, `popcount 1 = 1`, `popcount 3 = 2`, `popcount 8 = 1`. -/
def popcount (t : Nat) : Nat :=
  if _h : t = 0 then 0
  else (t % 2) + popcount (t / 2)
termination_by t
decreasing_by omega

/-- Exact number of level-`k` compaction merges triggered when appending Turn `t + 1` onto a
    `CompactedKVState` containing `t` prior turns (equals the number of trailing `1`-bits of `t`). -/
def lsmMergeCountAtTurn (t : Nat) : Nat :=
  if _h : t % 2 = 1 then
    1 + lsmMergeCountAtTurn (t / 2)
  else
    0
termination_by t
decreasing_by omega

/-- Compute `∑_{i=0}^{n-1} alpha^i · ofF(vals[i])` over `OnBytes.E`, lifting `F` leaves to `E`. -/
def foldPowersF (alpha : E) (vals : Array F) (limit : Nat := vals.size) : E :=
  let n := min limit vals.size
  let rec go (i : Nat) (powA acc : E) : E :=
    if h : i < n then
      go (i + 1) (mulE powA alpha) (addE acc (mulE powA (ofF (vals.getD i 0))))
    else
      acc
  termination_by n - i
  go 0 oneE zeroE

/-- Leaf hash of a salted base-field (`F`-native, 8 bytes/element) KV column. -/
def kvFColumnLeafHash (colIdx : Nat) (colSalt : Digest) (colVals : Array F) : ByteArray :=
  merkleHashLeaf colIdx (colSalt ++ fArrayToBytes colVals)

/-- Derive a fresh Goldilocks base-field (`F`) blinding element from `(seed, row, col)`. -/
def deriveBlindingF (seed : ByteArray) (row col : Nat) : F :=
  let msg := seed ++ u64ToLEBytes row.toUInt64 ++ u64ToLEBytes col.toUInt64
  normF (leBytesToU64 (blake2bHash "KVProve/BlindF" msg) 0)

/-- Column-oriented BLAKE2b Merkle tree storing Goldilocks base-field `OnBytes.F` (8-byte) KV
    leaves instead of cubic extension `OnBytes.E` (24-byte) leaves. Entries are lifted to `E`
    via `OnBytes.ofF` only during extension-field folding and Sumcheck. -/
structure FLeafMerkleTree where
  /-- Number of committed rows (`realRows + blindingRows`). -/
  numRows : Nat
  /-- Power-of-two padded column width (`kvPaddedWidth kvWidth`). -/
  paddedWidth : Nat
  /-- Column-major base-field matrix (`paddedWidth × numRows`, 8 bytes per entry). -/
  cols : Array (Array F)
  /-- Fresh 32-byte per-column salts derived from the block's random seed. -/
  colSalts : Array Digest
  /-- Pre-built column-oriented BLAKE2b Merkle tree over `colSalt ++ fArrayToBytes col`. -/
  tree : MerkleTree
  deriving Inhabited

/-- Build an `F`-native 8-byte column Merkle tree from row-major `rows : Array (Array F)`. -/
def FLeafMerkleTree.build (rows : Array (Array F)) (paddedWidth : Nat)
    (seed : ByteArray) : FLeafMerkleTree :=
  let numRows := rows.size
  let cols : Array (Array F) := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
    Array.ofFn (n := numRows) fun ⟨r, _⟩ => (rows.getD r #[]).getD c 0
  let colSalts : Array Digest := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
    deriveColSalt seed c
  let leafPayloads : Array ByteArray := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
    (colSalts.getD c Digest.zero) ++ fArrayToBytes (cols.getD c #[])
  let tree := MerkleTree.build leafPayloads
  { numRows, paddedWidth, cols, colSalts, tree }

/-- The 32-byte Merkle root of an `FLeafMerkleTree`. -/
def FLeafMerkleTree.root (ft : FLeafMerkleTree) : Digest :=
  ft.tree.root

/-- Open column `colIdx` of an `FLeafMerkleTree`, returning `(colVals, colSalt, merklePath)`. -/
def FLeafMerkleTree.openCol (ft : FLeafMerkleTree) (colIdx : Nat) :
    Array F × Digest × MerklePath :=
  (ft.cols.getD colIdx #[], ft.colSalts.getD colIdx Digest.zero, ft.tree.openCol colIdx)

/-- Verify a single `F`-native column opening against `root`. -/
def FLeafMerkleTree.verifyCol (root : Digest) (colIdx expectedRows : Nat)
    (colVals : Array F) (salt : Digest) (path : MerklePath) : Bool :=
  colVals.size == expectedRows &&
  path.index == colIdx &&
  MerkleTree.verifyPath root (kvFColumnLeafHash colIdx salt colVals) path

/-- One queried column opening across `B` active past KV blocks using `F`-native 8-byte leaves. -/
structure FLeafColOpening where
  colIdx : Nat
  /-- Base-field column values `blockCols[b]` (8 bytes per `F` element) for each active block `b`. -/
  blockCols : Array (Array F)
  /-- Per-block 32-byte column salts `blockSalts[b]`. -/
  blockSalts : Array Digest
  /-- BLAKE2b Merkle authentication paths `merklePaths[b]` against each active block's root. -/
  merklePaths : Array MerklePath
  deriving Inhabited

/-- Folded past-KV opening proof using `F`-native 8-byte column leaves (`baseF8`).
    Mirrors `FoldedKVOpeningProof`, cutting leaf payload bytes by 3×. -/
structure FLeafFoldedKVOpeningProof where
  /-- Target row index inside each active block `b`. -/
  rowIndices : Array Nat
  /-- Claimed multilinear evaluations `evalMLE (Block_b.row[rowIndices[b]]) r` in `E`. -/
  claimedEvals : Array E
  /-- Folded row `∑_{b=0}^{B-1} α^b · ofF(Block_b.row[rowIndices[b]])` in `E` (length `paddedWidth`). -/
  combinedRow : Array E
  /-- Queried `F`-native column openings verifying `combinedRow` against every active root. -/
  colOpenings : Array FLeafColOpening
  deriving Inhabited

/-- One power-of-two sized KV block inside a `CompactedKVState`.
    A level-`k` block spans `turnSpan = 2 ^ level` consecutive turns starting at `startTurn`. -/
structure LSMKVBlock where
  /-- Underlying 32-byte Merkle root + metadata commitment (`KVBlockCommitment`). -/
  commitment : KVBlockCommitment
  /-- Binary LSM level `k` (`turnSpan = 2 ^ level`). -/
  level : Nat
  /-- Number of turns merged into this block (invariant: `turnSpan = 2 ^ level`). -/
  turnSpan : Nat := 2 ^ level
  /-- Zero-based index of the first turn covered by this block. -/
  startTurn : Nat
  deriving Inhabited

/-- Compacted binary LSM stack of active past KV commitments held by the live verifier.
    Maintains at most `popcount totalTurns ≤ Nat.log2 totalTurns + 1` active Merkle roots. -/
structure CompactedKVState where
  /-- Total number of past turns committed across all active blocks. -/
  totalTurns : Nat
  /-- Active power-of-two blocks ordered by strictly decreasing level (`blocks.size = popcount totalTurns`). -/
  blocks : Array LSMKVBlock
  deriving Inhabited

/-- Empty initial `CompactedKVState` before Turn 1. -/
def CompactedKVState.empty : CompactedKVState :=
  { totalTurns := 0, blocks := #[] }

/-- Structural well-formedness invariant for `CompactedKVState`:
    1. `blocks.size = popcount totalTurns`
    2. Every block satisfies `turnSpan = 2 ^ level`
    3. Total `turnSpan` across all active blocks equals `totalTurns`
    4. Active levels are strictly decreasing (`blocks[i].level > blocks[i+1].level`). -/
def CompactedKVState.wellFormed (st : CompactedKVState) : Prop :=
  st.blocks.size = popcount st.totalTurns ∧
  (∀ i (hi : i < st.blocks.size), (st.blocks[i]'hi).turnSpan = 2 ^ (st.blocks[i]'hi).level) ∧
  (st.blocks.foldl (fun acc b => acc + b.turnSpan) 0 = st.totalTurns) ∧
  (∀ i (hi : i + 1 < st.blocks.size),
    (st.blocks[i + 1]'hi).level < (st.blocks[i]'(Nat.lt_of_succ_lt hi)).level)

/-- Merge-consistency proof emitted whenever two level-`k` blocks `(leftBlock, rightBlock)` merge
    into one level-`(k + 1)` block `mergedBlock` during binary LSM compaction. -/
structure KVCompactionMergeProof where
  /-- Level `k` of the two input blocks (`mergedBlock` has level `k + 1`). -/
  level : Nat
  /-- Left level-`k` input block commitment `B₁`. -/
  leftBlock : KVBlockCommitment
  /-- Right level-`k` input block commitment `B₂`. -/
  rightBlock : KVBlockCommitment
  /-- Newly committed level-`(k + 1)` merged block `B₁₂`. -/
  mergedBlock : KVBlockCommitment
  /-- Claimed MLE evaluation of the `γ`-folded real rows of `B₁` at `rCol`. -/
  claimedLeftEval : E
  /-- Claimed MLE evaluation of the `γ`-folded real rows of `B₂` at `rCol`. -/
  claimedRightEval : E
  /-- Claimed MLE evaluation of the `γ`-folded real rows of `B₁₂` at `rCol`. -/
  claimedMergedEval : E
  /-- `γ`-folded row of `B₁` (length `paddedWidth`). -/
  foldedLeftRow : Array E
  /-- `γ`-folded row of `B₂` (length `paddedWidth`). -/
  foldedRightRow : Array E
  /-- `γ`-folded row of `B₁₂` (length `paddedWidth`). -/
  foldedMergedRow : Array E
  /-- Queried `F`-native column openings across the 3 blocks `#[B₁, B₂, B₁₂]`. -/
  colOpenings : Array FLeafColOpening
  deriving Inhabited

/-- Warm prover-side `F`-native LSM KV block kept in Alice's `ProverStateM31`. -/
structure ProverFLeafKVBlock where
  lsmBlock : LSMKVBlock
  paddedWidth : Nat
  colVars : Nat
  /-- Number of real (non-blinding) KV rows (`numLayers * 2 * tokenCount`). -/
  realRows : Nat
  /-- Row-major base-field matrix `(realRows + blindingRows) × paddedWidth`. -/
  rows : Array (Array F)
  /-- Pre-built `F`-native 8-byte column Merkle tree. -/
  fTree : FLeafMerkleTree
  deriving Inhabited

/-- Commit one turn's `newBlocks : Array LayerKV` into a level-0 `F`-native 8-byte KV block. -/
def commitFLeafKVBlock (newBlocks : Array LayerKV) (turnIndex startPos kvWidth : Nat)
    (blindingRows : Nat) (turnSeed : ByteArray) : LSMKVBlock × ProverFLeafKVBlock :=
  let numLayers := newBlocks.size
  let tokenCount := if h : 0 < newBlocks.size then (newBlocks[0]'h).keys.size else 0
  let colVars := kvColVars kvWidth
  let paddedWidth := kvPaddedWidth kvWidth
  let realRows := numLayers * 2 * tokenCount
  let totalRows := realRows + blindingRows
  let rows : Array (Array F) := Array.ofFn (n := totalRows) fun ⟨r, _⟩ =>
    if r < realRows then
      let blockIdx := r / tokenCount
      let tokInBlock := r % tokenCount
      let layer := blockIdx / 2
      let isValue := blockIdx % 2 == 1
      let lkv := newBlocks.getD layer default
      let mat := if isValue then lkv.values else lkv.keys
      let vec := mat.entry tokInBlock
      Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
        if c < kvWidth then intToF (vec.entry c) else 0
    else
      Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
        deriveBlindingF turnSeed r c
  let fTree := FLeafMerkleTree.build rows paddedWidth turnSeed
  let saltDigest := blake2bHash "KVProve/SaltDig" turnSeed
  let commit : KVBlockCommitment :=
    { merkleRoot := fTree.root
      saltDigest := saltDigest
      turnIndex := turnIndex
      startPos := startPos
      tokenCount := tokenCount
      committedRows := totalRows
      numLayers := numLayers
      kvWidth := kvWidth
      layout := .perTurn }
  let lsmBlk : LSMKVBlock :=
    { commitment := commit
      level := 0
      turnSpan := 1
      startTurn := turnIndex }
  let proverBlk : ProverFLeafKVBlock :=
    { lsmBlock := lsmBlk
      paddedWidth := paddedWidth
      colVars := colVars
      realRows := realRows
      rows := rows
      fTree := fTree }
  (lsmBlk, proverBlk)

/-- **Prover (`proveKVCompactionMerge`):** Merge two equal-level `ProverFLeafKVBlock`s
    `(leftBlk, rightBlk)` into a level-`(k + 1)` block and emit a `KVCompactionMergeProof`
    bound to a fresh Fiat–Shamir `(γ, rCol)` point so Alice cannot alter past KV entries. -/
def proveKVCompactionMerge (tr : Transcript) (leftBlk rightBlk : ProverFLeafKVBlock)
    (blindingRows numQueries : Nat) (mergeSeed : ByteArray) :
    ProverFLeafKVBlock × KVCompactionMergeProof × Transcript :=
  let lvl := leftBlk.lsmBlock.level
  let lc := leftBlk.lsmBlock.commitment
  let rc := rightBlk.lsmBlock.commitment
  let paddedWidth := leftBlk.paddedWidth
  let colVars := leftBlk.colVars
  let leftReal := leftBlk.realRows
  let rightReal := rightBlk.realRows
  let mergedReal := leftReal + rightReal
  let mergedTotal := mergedReal + blindingRows
  let mergedRows : Array (Array F) := Array.ofFn (n := mergedTotal) fun ⟨r, _⟩ =>
    if r < leftReal then
      leftBlk.rows.getD r (Array.replicate paddedWidth 0)
    else if r < mergedReal then
      rightBlk.rows.getD (r - leftReal) (Array.replicate paddedWidth 0)
    else
      Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ => deriveBlindingF mergeSeed r c
  let mergedTree := FLeafMerkleTree.build mergedRows paddedWidth mergeSeed
  let mergedCommit : KVBlockCommitment :=
    { merkleRoot := mergedTree.root
      saltDigest := blake2bHash "KVProve/SaltDig" mergeSeed
      turnIndex := rc.turnIndex
      startPos := lc.startPos
      tokenCount := lc.tokenCount + rc.tokenCount
      committedRows := mergedTotal
      numLayers := lc.numLayers
      kvWidth := lc.kvWidth
      layout := .perTurn }
  let mergedLSM : LSMKVBlock :=
    { commitment := mergedCommit
      level := lvl + 1
      turnSpan := 2 ^ (lvl + 1)
      startTurn := leftBlk.lsmBlock.startTurn }
  let mergedProver : ProverFLeafKVBlock :=
    { lsmBlock := mergedLSM
      paddedWidth := paddedWidth
      colVars := colVars
      realRows := mergedReal
      rows := mergedRows
      fTree := mergedTree }
  -- Derive Fiat-Shamir row-folding challenge `γ` and column evaluation point `rCol`
  let tr1 := tr
    |>.absorbBytes "lsm.merge.lvl" (u64ToLEBytes lvl.toUInt64)
    |>.absorbBytes "lsm.merge.left" lc.merkleRoot
    |>.absorbBytes "lsm.merge.right" rc.merkleRoot
    |>.absorbBytes "lsm.merge.out" mergedCommit.merkleRoot
  let (gamma, tr2) := tr1.challengeE "lsm.merge.gamma"
  let (rCol, tr3) :=
    let rec go (rem : Nat) (t : Transcript) (acc : Array E) : Array E × Transcript :=
      match rem with
      | 0 => (acc, t)
      | rem' + 1 =>
        let (x, t') := t.challengeE "lsm.merge.rCol"
        go rem' t' (acc.push x)
    go colVars tr2 #[]
  let foldedLeftRow : Array E := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
    foldPowersF gamma (leftBlk.fTree.cols.getD c #[]) leftReal
  let foldedRightRow : Array E := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
    foldPowersF gamma (rightBlk.fTree.cols.getD c #[]) rightReal
  let foldedMergedRow : Array E := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
    foldPowersF gamma (mergedTree.cols.getD c #[]) mergedReal
  let claimedLeftEval := evalMLE foldedLeftRow rCol
  let claimedRightEval := evalMLE foldedRightRow rCol
  let claimedMergedEval := evalMLE foldedMergedRow rCol
  let tr4 := tr3
    |>.absorbE "lsm.eval.L" claimedLeftEval
    |>.absorbE "lsm.eval.R" claimedRightEval
    |>.absorbE "lsm.eval.M" claimedMergedEval
    |>.absorbBytes "lsm.row.L" (eArrayToBytes foldedLeftRow)
    |>.absorbBytes "lsm.row.R" (eArrayToBytes foldedRightRow)
    |>.absorbBytes "lsm.row.M" (eArrayToBytes foldedMergedRow)
  let (qCols, tr5) := deriveQueryColumns tr4 paddedWidth numQueries
  let triple : Array ProverFLeafKVBlock := #[leftBlk, rightBlk, mergedProver]
  let colOpenings : Array FLeafColOpening := qCols.map fun colIdx =>
    { colIdx := colIdx
      blockCols := triple.map fun b => b.fTree.cols.getD colIdx #[]
      blockSalts := triple.map fun b => b.fTree.colSalts.getD colIdx Digest.zero
      merklePaths := triple.map fun b => b.fTree.tree.openCol colIdx }
  let proof : KVCompactionMergeProof :=
    { level := lvl
      leftBlock := lc
      rightBlock := rc
      mergedBlock := mergedCommit
      claimedLeftEval := claimedLeftEval
      claimedRightEval := claimedRightEval
      claimedMergedEval := claimedMergedEval
      foldedLeftRow := foldedLeftRow
      foldedRightRow := foldedRightRow
      foldedMergedRow := foldedMergedRow
      colOpenings := colOpenings }
  (mergedProver, proof, tr5)

/-- **Verifier (`verifyKVCompactionMerge`):** Verify that `proof.mergedBlock`'s real rows equal
    the exact concatenation `leftCommit || rightCommit` at a fresh Fiat–Shamir `(γ, rCol)` point. -/
def verifyKVCompactionMerge (tr : Transcript) (leftCommit rightCommit : KVBlockCommitment)
    (expectedLevel numQueries : Nat) (proof : KVCompactionMergeProof) : Option Transcript :=
  let kvWidth := leftCommit.kvWidth
  let numLayers := leftCommit.numLayers
  let paddedWidth := kvPaddedWidth kvWidth
  let colVars := kvColVars kvWidth
  let leftReal := numLayers * 2 * leftCommit.tokenCount
  let rightReal := numLayers * 2 * rightCommit.tokenCount
  let mergedReal := leftReal + rightReal
  if proof.level != expectedLevel ||
     proof.leftBlock.merkleRoot != leftCommit.merkleRoot ||
     proof.rightBlock.merkleRoot != rightCommit.merkleRoot ||
     rightCommit.kvWidth != kvWidth || rightCommit.numLayers != numLayers ||
     proof.mergedBlock.kvWidth != kvWidth || proof.mergedBlock.numLayers != numLayers ||
     proof.mergedBlock.startPos != leftCommit.startPos ||
     proof.mergedBlock.tokenCount != leftCommit.tokenCount + rightCommit.tokenCount ||
     leftCommit.committedRows < leftReal || rightCommit.committedRows < rightReal ||
     proof.mergedBlock.committedRows < mergedReal ||
     proof.foldedLeftRow.size != paddedWidth ||
     proof.foldedRightRow.size != paddedWidth ||
     proof.foldedMergedRow.size != paddedWidth then
    none
  else
    let tr1 := tr
      |>.absorbBytes "lsm.merge.lvl" (u64ToLEBytes expectedLevel.toUInt64)
      |>.absorbBytes "lsm.merge.left" leftCommit.merkleRoot
      |>.absorbBytes "lsm.merge.right" rightCommit.merkleRoot
      |>.absorbBytes "lsm.merge.out" proof.mergedBlock.merkleRoot
    let (gamma, tr2) := tr1.challengeE "lsm.merge.gamma"
    let (rCol, tr3) :=
      let rec go (rem : Nat) (t : Transcript) (acc : Array E) : Array E × Transcript :=
        match rem with
        | 0 => (acc, t)
        | rem' + 1 =>
          let (x, t') := t.challengeE "lsm.merge.rCol"
          go rem' t' (acc.push x)
      go colVars tr2 #[]
    -- 1. Check MLE evaluations and exact concatenation identity:
    --    `claimedMergedEval == claimedLeftEval + γ^(leftReal) · claimedRightEval`
    let evalsOk :=
      evalMLE proof.foldedLeftRow rCol == proof.claimedLeftEval &&
      evalMLE proof.foldedRightRow rCol == proof.claimedRightEval &&
      evalMLE proof.foldedMergedRow rCol == proof.claimedMergedEval &&
      proof.claimedMergedEval ==
        addE proof.claimedLeftEval (mulE (powE gamma leftReal) proof.claimedRightEval)
    if !evalsOk then
      none
    else
      let tr4 := tr3
        |>.absorbE "lsm.eval.L" proof.claimedLeftEval
        |>.absorbE "lsm.eval.R" proof.claimedRightEval
        |>.absorbE "lsm.eval.M" proof.claimedMergedEval
        |>.absorbBytes "lsm.row.L" (eArrayToBytes proof.foldedLeftRow)
        |>.absorbBytes "lsm.row.R" (eArrayToBytes proof.foldedRightRow)
        |>.absorbBytes "lsm.row.M" (eArrayToBytes proof.foldedMergedRow)
      let (qCols, tr5) := deriveQueryColumns tr4 paddedWidth numQueries
      if proof.colOpenings.size != qCols.size then
        none
      else
        let opensOk := (List.range qCols.size).all fun q =>
          let expectedCol := qCols.getD q 0
          let op := proof.colOpenings.getD q default
          if op.colIdx != expectedCol ||
             op.blockCols.size != 3 || op.blockSalts.size != 3 || op.merklePaths.size != 3 then
            false
          else
            let cL := op.blockCols.getD 0 #[]
            let cR := op.blockCols.getD 1 #[]
            let cM := op.blockCols.getD 2 #[]
            FLeafMerkleTree.verifyCol leftCommit.merkleRoot expectedCol leftCommit.committedRows
              cL (op.blockSalts.getD 0 Digest.zero) (op.merklePaths.getD 0 default) &&
            FLeafMerkleTree.verifyCol rightCommit.merkleRoot expectedCol rightCommit.committedRows
              cR (op.blockSalts.getD 1 Digest.zero) (op.merklePaths.getD 1 default) &&
            FLeafMerkleTree.verifyCol proof.mergedBlock.merkleRoot expectedCol
              proof.mergedBlock.committedRows
              cM (op.blockSalts.getD 2 Digest.zero) (op.merklePaths.getD 2 default) &&
            foldPowersF gamma cL leftReal == proof.foldedLeftRow.getD expectedCol zeroE &&
            foldPowersF gamma cR rightReal == proof.foldedRightRow.getD expectedCol zeroE &&
            foldPowersF gamma cM mergedReal == proof.foldedMergedRow.getD expectedCol zeroE
        if opensOk then some tr5 else none

/-! ### 4.1 Binary LSM Carry Compaction & Structural Invariant (`compactKVState_blocks_le_log2`) -/

/-- Pure binary carry step on a reversed LSM stack (smallest level at head). -/
def compactCarryLSM (merge : LSMKVBlock → LSMKVBlock → LSMKVBlock) :
    List LSMKVBlock → LSMKVBlock → List LSMKVBlock
  | [], cur => [cur]
  | top :: rest, cur =>
    if top.level == cur.level then
      compactCarryLSM merge rest (merge top cur)
    else
      cur :: top :: rest

/-- Pure structural LSM state update appending one level-0 block onto `st : CompactedKVState`. -/
def compactKVStateStep (merge : LSMKVBlock → LSMKVBlock → LSMKVBlock)
    (st : CompactedKVState) (newBlk : LSMKVBlock) : CompactedKVState :=
  { totalTurns := st.totalTurns + 1
    blocks := (compactCarryLSM merge st.blocks.toList.reverse newBlk).reverse.toArray }

/-- Inductive binary-representation invariant for a reversed LSM block stack:
    `LSMBinaryRep n k revBlocks` means `revBlocks` holds blocks at strictly increasing levels `≥ k`
    whose `2^(level - k)` weights equal the binary digits of `n`. -/
inductive LSMBinaryRep : Nat → Nat → List LSMKVBlock → Prop where
  | zero (k : Nat) : LSMBinaryRep 0 k []
  | even (n k : Nat) (bs : List LSMKVBlock) (hne : n ≠ 0) (heven : n % 2 = 0)
      (h : LSMBinaryRep (n / 2) (k + 1) bs) : LSMBinaryRep n k bs
  | odd (n k : Nat) (top : LSMKVBlock) (rest : List LSMKVBlock) (hodd : n % 2 = 1)
      (hlvl : top.level = k) (hspan : top.turnSpan = 2 ^ k)
      (h : LSMBinaryRep (n / 2) (k + 1) rest) : LSMBinaryRep n k (top :: rest)

private theorem lsmBinaryRep_head_ge {n k : Nat} {top : LSMKVBlock} {rest : List LSMKVBlock}
    (h : LSMBinaryRep n k (top :: rest)) : k ≤ top.level := by
  generalize hEq : (top :: rest) = bs at h
  induction h generalizing top rest with
  | zero _ => cases hEq
  | even _ _ _ _ _ _ ih =>
    have := ih hEq; omega
  | odd _ _ _ _ _ hlvl _ _ _ =>
    cases hEq; omega

private theorem lsmBinaryRep_length {n k : Nat} {bs : List LSMKVBlock}
    (h : LSMBinaryRep n k bs) : bs.length = popcount n := by
  induction h with
  | zero _ =>
    unfold popcount; simp
  | even n _ _ hne heven _ ih =>
    conv => rhs; unfold popcount
    rw [dif_neg hne, heven, Nat.zero_add]
    exact ih
  | odd n _ _ _ hodd _ _ _ ih =>
    have hne : n ≠ 0 := by omega
    conv => rhs; unfold popcount
    rw [dif_neg hne, hodd, List.length_cons, ih]
    omega

private theorem compactCarryLSM_preserves_rep
    (merge : LSMKVBlock → LSMKVBlock → LSMKVBlock)
    (hMergeLvl : ∀ a b, a.level = b.level → (merge a b).level = b.level + 1)
    (hMergeSpan : ∀ a b, a.level = b.level → (merge a b).turnSpan = 2 ^ (b.level + 1))
    {n k : Nat} {bs : List LSMKVBlock} (hRep : LSMBinaryRep n k bs)
    (cur : LSMKVBlock) (hCurLvl : cur.level = k) (hCurSpan : cur.turnSpan = 2 ^ k) :
    LSMBinaryRep (n + 1) k (compactCarryLSM merge bs cur) := by
  induction hRep generalizing cur with
  | zero k =>
    simp only [compactCarryLSM]
    exact LSMBinaryRep.odd 1 k cur [] (by omega) hCurLvl hCurSpan (LSMBinaryRep.zero (k + 1))
  | even n k bs hne heven hHalf _ =>
    cases bs with
    | nil =>
      simp only [compactCarryLSM]
      exact LSMBinaryRep.odd (n + 1) k cur [] (by omega) hCurLvl hCurSpan
        (by simpa [show (n + 1) / 2 = n / 2 by omega] using hHalf)
    | cons top rest =>
      have hge : k + 1 ≤ top.level := lsmBinaryRep_head_ge hHalf
      have hneLvl : (top.level == cur.level) = false := by
        simp only [beq_eq_false_iff_ne]; omega
      simp only [compactCarryLSM, hneLvl, Bool.false_eq_true, ↓reduceIte]
      exact LSMBinaryRep.odd (n + 1) k cur (top :: rest) (by omega) hCurLvl hCurSpan
        (by simpa [show (n + 1) / 2 = n / 2 by omega] using hHalf)
  | odd n k top rest hodd hlvl _ hHalf ih =>
    have heq : top.level = cur.level := by omega
    have hbeq : (top.level == cur.level) = true := beq_iff_eq.mpr heq
    simp only [compactCarryLSM, hbeq, ↓reduceIte]
    have hMLvl : (merge top cur).level = k + 1 := by rw [hMergeLvl top cur heq, hCurLvl]
    have hMSpan : (merge top cur).turnSpan = 2 ^ (k + 1) := by rw [hMergeSpan top cur heq, hCurLvl]
    have hNext := ih (merge top cur) hMLvl hMSpan
    exact LSMBinaryRep.even (n + 1) k _ (by omega) (by omega)
      (by simpa [show (n + 1) / 2 = n / 2 + 1 by omega] using hNext)

/-- Helper lemma (self-contained in `KVCommit.lean`): `popcount t ≤ Nat.log2 t + 1` for `t ≥ 1`. -/
private theorem kv_popcount_le_log2_succ (t : Nat) (ht : 1 ≤ t) : popcount t ≤ Nat.log2 t + 1 := by
  if h1 : t = 1 then
    subst h1
    unfold popcount
    simp [popcount]
  else
    have hge2 : 2 ≤ t := by omega
    have hne : t ≠ 0 := by omega
    have hhalf : 1 ≤ t / 2 := by omega
    conv => lhs; unfold popcount
    rw [dif_neg hne]
    have ih := kv_popcount_le_log2_succ (t / 2) hhalf
    have hlog : Nat.log2 t = Nat.log2 (t / 2) + 1 := by
      rw [Nat.log2_def]; simp [hge2]
    omega
termination_by t
decreasing_by omega

/-- **Machine-Checked Structural Invariant (`compactKVState_blocks_eq_popcount`):**
    Any `CompactedKVState` satisfying `LSMBinaryRep st.totalTurns 0 st.blocks.toList.reverse`
    maintains exact block count `blocks.size = popcount st.totalTurns`, preserved across
    `compactKVStateStep`. -/
theorem compactKVState_blocks_eq_popcount (st : CompactedKVState)
    (hRep : LSMBinaryRep st.totalTurns 0 st.blocks.toList.reverse) :
    st.blocks.size = popcount st.totalTurns := by
  have hLen := lsmBinaryRep_length hRep
  simpa using hLen

/-- **Machine-Checked Structural Invariant (`compactKVState_blocks_le_log2`):**
    After appending any level-0 block onto a well-formed `CompactedKVState`, the number of
    active compacted KV Merkle roots satisfies `st'.blocks.size ≤ Nat.log2 st'.totalTurns + 1`
    (zero `sorry`, standard axioms only). -/
theorem compactKVState_blocks_le_log2
    (merge : LSMKVBlock → LSMKVBlock → LSMKVBlock)
    (hMergeLvl : ∀ a b, a.level = b.level → (merge a b).level = b.level + 1)
    (hMergeSpan : ∀ a b, a.level = b.level → (merge a b).turnSpan = 2 ^ (b.level + 1))
    (st : CompactedKVState) (newBlk : LSMKVBlock)
    (hRep : LSMBinaryRep st.totalTurns 0 st.blocks.toList.reverse)
    (hNewLvl : newBlk.level = 0) (hNewSpan : newBlk.turnSpan = 1) :
    let st' := compactKVStateStep merge st newBlk
    st'.blocks.size ≤ Nat.log2 st'.totalTurns + 1 := by
  have hRep' : LSMBinaryRep (st.totalTurns + 1) 0
      (compactCarryLSM merge st.blocks.toList.reverse newBlk) :=
    compactCarryLSM_preserves_rep merge hMergeLvl hMergeSpan hRep newBlk hNewLvl hNewSpan
  have hLen : (compactCarryLSM merge st.blocks.toList.reverse newBlk).length =
      popcount (st.totalTurns + 1) := lsmBinaryRep_length hRep'
  have hSize : (compactKVStateStep merge st newBlk).blocks.size = popcount (st.totalTurns + 1) := by
    simp [compactKVStateStep, hLen]
  dsimp only
  rw [hSize]
  exact kv_popcount_le_log2_succ (st.totalTurns + 1) (by omega)

/-- **Prover (`appendAndCompactKV`):** Append a new level-0 `ProverFLeafKVBlock` onto Alice's
    warm LSM stack, cascading equal-level merges via `proveKVCompactionMerge` and returning
    `(nextWarmStack, nextCompactedState, mergeProofs, nextTranscript)`. -/
def appendAndCompactKV (tr : Transcript) (warmBlocks : Array ProverFLeafKVBlock)
    (st : CompactedKVState) (newBlk : ProverFLeafKVBlock)
    (blindingRows numQueries : Nat) (baseSeed : ByteArray) :
    Array ProverFLeafKVBlock × CompactedKVState × Array KVCompactionMergeProof × Transcript :=
  let rec go (revStack : List ProverFLeafKVBlock) (cur : ProverFLeafKVBlock)
      (merges : Array KVCompactionMergeProof) (t : Transcript) :
      List ProverFLeafKVBlock × Array KVCompactionMergeProof × Transcript :=
    match revStack with
    | [] => ([cur], merges, t)
    | top :: rest =>
      if top.lsmBlock.level == cur.lsmBlock.level then
        let mergeSeed := blake2bHash "KVProve/MergeSd"
          (baseSeed ++ u64ToLEBytes st.totalTurns.toUInt64 ++
           u64ToLEBytes cur.lsmBlock.level.toUInt64)
        let (merged, mProof, t') :=
          proveKVCompactionMerge t top cur blindingRows numQueries mergeSeed
        go rest merged (merges.push mProof) t'
      else
        (cur :: top :: rest, merges, t)
  let (nextRev, mergeProofs, tr') := go warmBlocks.toList.reverse newBlk #[] tr
  let nextWarm := nextRev.reverse.toArray
  let nextState : CompactedKVState :=
    { totalTurns := st.totalTurns + 1
      blocks := nextWarm.map (·.lsmBlock) }
  (nextWarm, nextState, mergeProofs, tr')

/-- **Verifier (`verifyAndCompactKV`):** Append a new level-0 `LSMKVBlock` onto Bob's
    `CompactedKVState`, verifying every cascading `KVCompactionMergeProof` against the
    Fiat–Shamir transcript (rejecting if Alice tampered with any past KV entry or supplied
    the wrong number of merges). -/
def verifyAndCompactKV (tr : Transcript) (st : CompactedKVState) (newBlk : LSMKVBlock)
    (mergeProofs : Array KVCompactionMergeProof) (numQueries : Nat) :
    Option (CompactedKVState × Transcript) :=
  let rec go (revStack : List LSMKVBlock) (cur : LSMKVBlock) (mIdx : Nat) (t : Transcript) :
      Option (List LSMKVBlock × Nat × Transcript) :=
    match revStack with
    | [] => some ([cur], mIdx, t)
    | top :: rest =>
      if top.level == cur.level then
        if h : mIdx < mergeProofs.size then
          let mp := mergeProofs[mIdx]'h
          match verifyKVCompactionMerge t top.commitment cur.commitment cur.level numQueries mp with
          | none => none
          | some t' =>
            let mergedLSM : LSMKVBlock :=
              { commitment := mp.mergedBlock
                level := cur.level + 1
                turnSpan := 2 ^ (cur.level + 1)
                startTurn := top.startTurn }
            go rest mergedLSM (mIdx + 1) t'
        else
          none
      else
        some (cur :: top :: rest, mIdx, t)
  match go st.blocks.toList.reverse newBlk 0 tr with
  | none => none
  | some (nextRev, usedMerges, tr') =>
    if usedMerges != mergeProofs.size then
      none
    else
      some ({ totalTurns := st.totalTurns + 1
              blocks := nextRev.reverse.toArray }, tr')

/-! ### 4.2 `F`-Native 8-Byte Folded KV Openings (`proveFLeafFoldedKVOpening` / `verifyFLeafFoldedKVOpening`) -/

/-- **Prover (`proveFLeafFoldedKVOpening`):** Generate an `FLeafFoldedKVOpeningProof` across
    `activeBlocks : Array ProverFLeafKVBlock` using 8-byte `F` leaves, lifting to `E` during
    folding. -/
def proveFLeafFoldedKVOpening (tr : Transcript) (activeBlocks : Array ProverFLeafKVBlock)
    (rowIndices : Array Nat) (r : Array E) (numQueries : Nat) :
    FLeafFoldedKVOpeningProof × Transcript :=
  if activeBlocks.size == 0 then
    ({ rowIndices := #[], claimedEvals := #[], combinedRow := #[], colOpenings := #[] }, tr)
  else
    let numBlocks := activeBlocks.size
    let paddedWidth := (activeBlocks.getD 0 default).paddedWidth
    let commitments := activeBlocks.map (·.lsmBlock.commitment)
    let claimedEvals := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
      let blk := activeBlocks.getD b default
      let rowF := blk.rows.getD (rowIndices.getD b 0) #[]
      evalMLE (rowF.map ofF) r
    let (alpha, tr1) :=
      absorbFoldedStatement tr commitments rowIndices r claimedEvals
    let combinedRow := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
      let entries := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
        let blk := activeBlocks.getD b default
        let rIdx := rowIndices.getD b 0
        ofF ((blk.rows.getD rIdx #[]).getD c 0)
      foldPowersE alpha entries
    let tr2 := tr1.absorbBytes "kv.f8.combined" (eArrayToBytes combinedRow)
    let (qCols, tr3) := deriveQueryColumns tr2 paddedWidth numQueries
    let colOpenings : Array FLeafColOpening := qCols.map fun colIdx =>
      { colIdx := colIdx
        blockCols := activeBlocks.map fun blk => blk.fTree.cols.getD colIdx #[]
        blockSalts := activeBlocks.map fun blk => blk.fTree.colSalts.getD colIdx Digest.zero
        merklePaths := activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx }
    ({ rowIndices := rowIndices
       claimedEvals := claimedEvals
       combinedRow := combinedRow
       colOpenings := colOpenings }, tr3)

/-- **Verifier (`verifyFLeafFoldedKVOpening`):** Verify an `FLeafFoldedKVOpeningProof` against
    `kvBlocks : Array KVBlockCommitment` (8-byte `F` leaves, lifted to `E` during folding). -/
def verifyFLeafFoldedKVOpening (tr : Transcript) (kvBlocks : Array KVBlockCommitment)
    (r : Array E) (numQueries : Nat) (proof : FLeafFoldedKVOpeningProof) : Option Transcript :=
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
      let metaOk := (List.range numBlocks).all fun b =>
        let blk := kvBlocks.getD b default
        let rIdx := proof.rowIndices.getD b 0
        blk.kvWidth == kvWidth && rIdx < blk.committedRows
      if !metaOk then
        none
      else
        let (alpha, tr1) :=
          absorbFoldedStatement tr kvBlocks proof.rowIndices r proof.claimedEvals
        let tr2 := tr1.absorbBytes "kv.f8.combined" (eArrayToBytes proof.combinedRow)
        let lhsEval := evalMLE proof.combinedRow r
        let rhsEval := foldPowersE alpha proof.claimedEvals
        if lhsEval != rhsEval then
          none
        else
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
                  FLeafMerkleTree.verifyCol blk.merkleRoot expectedCol blk.committedRows
                    (op.blockCols.getD b #[]) (op.blockSalts.getD b Digest.zero)
                    (op.merklePaths.getD b default)
                if !merkleOk then
                  false
                else
                  let colAtRows := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
                    let colVals := op.blockCols.getD b #[]
                    let rIdx := proof.rowIndices.getD b 0
                    ofF (colVals.getD rIdx 0)
                  proof.combinedRow.getD expectedCol zeroE == foldPowersE alpha colAtRows
            if openingsOk then some tr3 else none

/-- Row index inside a compacted LSM block spanning `turnSpan` uniform turns of `tokensPerTurn`
    tokens each, for sub-turn `sub < turnSpan`, layer `l`, `isValue`, and `tokInTurn < tokensPerTurn`. -/
def lsmBlockRowIndex (numLayers tokensPerTurn sub l : Nat) (isValue : Bool) (tokInTurn : Nat) : Nat :=
  sub * (numLayers * 2 * tokensPerTurn) + kvBlockRowIndex tokensPerTurn l isValue tokInTurn

/-- **Prover (`proveFLeafSubFoldedKVOpening`):** Fold `turnSpan` sub-turn rows inside each active
    LSM block `b` using `gammaSub` (with stride `turnStride = numLayers * 2 * tokensPerTurn`) and
    then fold across all `B = popcount pastTurns` active blocks using `α` into one
    `FLeafFoldedKVOpeningProof`. -/
def proveFLeafSubFoldedKVOpening (tr : Transcript) (activeBlocks : Array ProverFLeafKVBlock)
    (baseRowIndices : Array Nat) (turnStride : Nat) (gammaSub : E)
    (r : Array E) (numQueries : Nat) :
    FLeafFoldedKVOpeningProof × Transcript :=
  if activeBlocks.size == 0 then
    ({ rowIndices := #[], claimedEvals := #[], combinedRow := #[], colOpenings := #[] }, tr)
  else
    let numBlocks := activeBlocks.size
    let paddedWidth := (activeBlocks.getD 0 default).paddedWidth
    let commitments := activeBlocks.map (·.lsmBlock.commitment)
    -- Per-block γ_sub-folded row in `E`
    let blockFoldedRows : Array (Array E) := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
      let blk := activeBlocks.getD b default
      let baseRow := baseRowIndices.getD b 0
      let span := blk.lsmBlock.turnSpan
      Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
        let entries := Array.ofFn (n := span) fun ⟨sub, _⟩ =>
          ofF ((blk.rows.getD (baseRow + sub * turnStride) #[]).getD c 0)
        foldPowersE gammaSub entries
    let claimedEvals : Array E := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
      evalMLE (blockFoldedRows.getD b #[]) r
    let (alpha, tr1) :=
      absorbFoldedStatement tr commitments baseRowIndices r claimedEvals
    let combinedRow : Array E := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
      let entries := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
        (blockFoldedRows.getD b #[]).getD c zeroE
      foldPowersE alpha entries
    let tr2 := tr1.absorbBytes "kv.f8sub.combined" (eArrayToBytes combinedRow)
    let (qCols, tr3) := deriveQueryColumns tr2 paddedWidth numQueries
    let colOpenings : Array FLeafColOpening := qCols.map fun colIdx =>
      { colIdx := colIdx
        blockCols := activeBlocks.map fun blk => blk.fTree.cols.getD colIdx #[]
        blockSalts := activeBlocks.map fun blk => blk.fTree.colSalts.getD colIdx Digest.zero
        merklePaths := activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx }
    ({ rowIndices := baseRowIndices
       claimedEvals := claimedEvals
       combinedRow := combinedRow
       colOpenings := colOpenings }, tr3)

/-- **Verifier (`verifyFLeafSubFoldedKVOpening`):** Verify a `gammaSub`-folded
    `FLeafFoldedKVOpeningProof` over `st.blocks` (`popcount pastTurns` active roots). -/
def verifyFLeafSubFoldedKVOpening (tr : Transcript) (blocks : Array LSMKVBlock)
    (turnStride : Nat) (gammaSub : E) (r : Array E) (numQueries : Nat)
    (proof : FLeafFoldedKVOpeningProof) : Option Transcript :=
  if blocks.size == 0 then
    if proof.rowIndices.size == 0 && proof.claimedEvals.size == 0 &&
       proof.colOpenings.size == 0 then some tr else none
  else
    let numBlocks := blocks.size
    let commitments := blocks.map (·.commitment)
    let kvWidth := (commitments.getD 0 default).kvWidth
    let paddedWidth := kvPaddedWidth kvWidth
    if proof.rowIndices.size != numBlocks || proof.claimedEvals.size != numBlocks ||
       proof.combinedRow.size != paddedWidth || r.size != kvColVars kvWidth then
      none
    else
      let metaOk := (List.range numBlocks).all fun b =>
        let lsm := blocks.getD b default
        let blk := lsm.commitment
        let baseRow := proof.rowIndices.getD b 0
        blk.kvWidth == kvWidth &&
        (lsm.turnSpan == 0 || baseRow + (lsm.turnSpan - 1) * turnStride < blk.committedRows)
      if !metaOk then
        none
      else
        let (alpha, tr1) :=
          absorbFoldedStatement tr commitments proof.rowIndices r proof.claimedEvals
        let tr2 := tr1.absorbBytes "kv.f8sub.combined" (eArrayToBytes proof.combinedRow)
        if evalMLE proof.combinedRow r != foldPowersE alpha proof.claimedEvals then
          none
        else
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
                  let blk := commitments.getD b default
                  FLeafMerkleTree.verifyCol blk.merkleRoot expectedCol blk.committedRows
                    (op.blockCols.getD b #[]) (op.blockSalts.getD b Digest.zero)
                    (op.merklePaths.getD b default)
                if !merkleOk then
                  false
                else
                  let colAtBlocks := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
                    let colVals := op.blockCols.getD b #[]
                    let baseRow := proof.rowIndices.getD b 0
                    let span := (blocks.getD b default).turnSpan
                    let subVals := Array.ofFn (n := span) fun ⟨sub, _⟩ =>
                      ofF (colVals.getD (baseRow + sub * turnStride) 0)
                    foldPowersE gammaSub subVals
                  proof.combinedRow.getD expectedCol zeroE == foldPowersE alpha colAtBlocks
            if openingsOk then some tr3 else none

/-- **Prover (`proveFLeafMultiSubKVOpening`):** Open one target row per `(block b, sub < turnSpan)`
    (for `totalTurns` claimed evaluations) using only `B = activeBlocks.size = popcount totalTurns`
    `F`-native Merkle paths per queried column! -/
def proveFLeafMultiSubKVOpening (tr : Transcript) (activeBlocks : Array ProverFLeafKVBlock)
    (baseRow : Nat) (turnStride : Nat) (r : Array E) (numQueries : Nat) :
    FLeafFoldedKVOpeningProof × Transcript :=
  if activeBlocks.size == 0 then
    ({ rowIndices := #[], claimedEvals := #[], combinedRow := #[], colOpenings := #[] }, tr)
  else
    let numBlocks := activeBlocks.size
    let paddedWidth := (activeBlocks.getD 0 default).paddedWidth
    -- Flatten `(b, sub)` pairs in block order
    let pairs : Array (Nat × Nat) := Id.run do
      let mut out : Array (Nat × Nat) := #[]
      for b in List.range numBlocks do
        let blk := activeBlocks.getD b default
        for sub in List.range blk.lsmBlock.turnSpan do
          out := out.push (b, baseRow + sub * turnStride)
      return out
    let rowIndices := pairs.map (·.2)
    let claimedEvals := pairs.map fun (b, rIdx) =>
      let blk := activeBlocks.getD b default
      evalMLE ((blk.rows.getD rIdx #[]).map ofF) r
    let tr0 := activeBlocks.foldl (fun t blk => t.absorbBytes "kv.ms.root" blk.lsmBlock.commitment.merkleRoot) tr
    let tr1 := (List.range pairs.size).foldl (fun t idx =>
      t |>.absorbBytes "kv.ms.row" (u64ToLEBytes (rowIndices.getD idx 0).toUInt64)
        |>.absorbE "kv.ms.eval" (claimedEvals.getD idx zeroE)) tr0
    let tr1a := r.foldl (fun t ri => t.absorbE "kv.ms.r" ri) tr1
    let (alpha, tr1b) := tr1a.challengeE "kv.ms.alpha"
    let combinedRow : Array E := Array.ofFn (n := paddedWidth) fun ⟨c, _⟩ =>
      let entries := pairs.map fun (b, rIdx) =>
        let blk := activeBlocks.getD b default
        ofF ((blk.rows.getD rIdx #[]).getD c 0)
      foldPowersE alpha entries
    let tr2 := tr1b.absorbBytes "kv.ms.combined" (eArrayToBytes combinedRow)
    let (qCols, tr3) := deriveQueryColumns tr2 paddedWidth numQueries
    let colOpenings : Array FLeafColOpening := qCols.map fun colIdx =>
      { colIdx := colIdx
        blockCols := activeBlocks.map fun blk => blk.fTree.cols.getD colIdx #[]
        blockSalts := activeBlocks.map fun blk => blk.fTree.colSalts.getD colIdx Digest.zero
        merklePaths := activeBlocks.map fun blk => blk.fTree.tree.openCol colIdx }
    ({ rowIndices := rowIndices
       claimedEvals := claimedEvals
       combinedRow := combinedRow
       colOpenings := colOpenings }, tr3)

/-- **Verifier (`verifyFLeafMultiSubKVOpening`):** Verify a multi-sub-turn `FLeafFoldedKVOpeningProof`
    against `blocks : Array LSMKVBlock` (`popcount totalTurns` active roots). -/
def verifyFLeafMultiSubKVOpening (tr : Transcript) (blocks : Array LSMKVBlock)
    (baseRow : Nat) (turnStride : Nat) (r : Array E) (numQueries : Nat)
    (proof : FLeafFoldedKVOpeningProof) : Option Transcript :=
  if blocks.size == 0 then
    if proof.rowIndices.size == 0 && proof.claimedEvals.size == 0 &&
       proof.colOpenings.size == 0 then some tr else none
  else
    let numBlocks := blocks.size
    let kvWidth := (blocks.getD 0 default).commitment.kvWidth
    let paddedWidth := kvPaddedWidth kvWidth
    let pairs : Array (Nat × Nat) := Id.run do
      let mut out : Array (Nat × Nat) := #[]
      for b in List.range numBlocks do
        let lsm := blocks.getD b default
        for sub in List.range lsm.turnSpan do
          out := out.push (b, baseRow + sub * turnStride)
      return out
    if proof.rowIndices.size != pairs.size || proof.claimedEvals.size != pairs.size ||
       proof.combinedRow.size != paddedWidth || r.size != kvColVars kvWidth then
      none
    else
      let metaOk :=
        (List.range numBlocks).all (fun b => (blocks.getD b default).commitment.kvWidth == kvWidth) &&
        (List.range pairs.size).all fun idx =>
          let (b, expRow) := pairs.getD idx (0, 0)
          let blk := (blocks.getD b default).commitment
          proof.rowIndices.getD idx 0 == expRow && expRow < blk.committedRows
      if !metaOk then
        none
      else
        let tr0 := blocks.foldl (fun t lsm => t.absorbBytes "kv.ms.root" lsm.commitment.merkleRoot) tr
        let tr1 := (List.range pairs.size).foldl (fun t idx =>
          t |>.absorbBytes "kv.ms.row" (u64ToLEBytes (proof.rowIndices.getD idx 0).toUInt64)
            |>.absorbE "kv.ms.eval" (proof.claimedEvals.getD idx zeroE)) tr0
        let tr1a := r.foldl (fun t ri => t.absorbE "kv.ms.r" ri) tr1
        let (alpha, tr1b) := tr1a.challengeE "kv.ms.alpha"
        let tr2 := tr1b.absorbBytes "kv.ms.combined" (eArrayToBytes proof.combinedRow)
        if evalMLE proof.combinedRow r != foldPowersE alpha proof.claimedEvals then
          none
        else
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
                  let blk := (blocks.getD b default).commitment
                  FLeafMerkleTree.verifyCol blk.merkleRoot expectedCol blk.committedRows
                    (op.blockCols.getD b #[]) (op.blockSalts.getD b Digest.zero)
                    (op.merklePaths.getD b default)
                if !merkleOk then
                  false
                else
                  let colEntries := pairs.map fun (b, rIdx) =>
                    ofF ((op.blockCols.getD b #[]).getD rIdx 0)
                  proof.combinedRow.getD expectedCol zeroE == foldPowersE alpha colEntries
            if openingsOk then some tr3 else none

end KVProve
