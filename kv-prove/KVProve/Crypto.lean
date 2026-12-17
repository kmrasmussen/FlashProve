import OnBytes.Field.Ext
import Fmt.Blake2bFast
import KVProve.Protocol

/-!
# Cryptographic Core (`KVProve/Crypto.lean`)

Mathlib-free cryptographic primitives built directly on FlashProve's Goldilocks extension field
(`OnBytes.F`, `OnBytes.E`) and native BLAKE2b (`Fmt.blake2bF`):
- Field embeddings (`intToF`, `intToE`, `eToBytes`, `bytesToE`, `innerProdE`, `evalMLE`)
- Domain-separated BLAKE2b Fiat–Shamir `Transcript` (`init`, `absorbBytes`, `absorbE`,
  `challengeE`, `challengeNat`, `seal`)
- Column-oriented BLAKE2b `MerkleTree` (`build`, `root`, `openCol`, `verifyPath`) with
  machine-checked completeness theorem **`merkle_verifyPath_complete`** (zero `sorry`)
- Concrete `InputReceipt` MAC (`signReceiptMAC`, `verifyReceiptMAC`) behind `Protocol.lean`'s
  pluggable `ReceiptVerifier` interface
-/

namespace KVProve

open OnBytes

/-! ## 1. Goldilocks Field Embeddings & Byte Serialization -/

/-- The Goldilocks prime `p = 2^64 - 2^32 + 1`. -/
def goldilocksP : Nat := 18446744069414584321

/-- Signed integer embedding into Goldilocks base field `OnBytes.F` (least residue mod `p`). -/
def intToF (x : Int) : F :=
  if x ≥ 0 then
    UInt64.ofNat (x.toNat % goldilocksP)
  else
    let r := (-x).toNat % goldilocksP
    if r == 0 then 0 else UInt64.ofNat (goldilocksP - r)

/-- Signed integer embedding into cubic extension field `OnBytes.E = F[X]/(X^3 - 2)`. -/
def intToE (x : Int) : E :=
  ofF (intToF x)

/-- Encode a `UInt64` as 8 bytes little-endian. -/
def u64ToLEBytes (w : UInt64) : ByteArray :=
  ByteArray.mk #[
    (w &&& 0xFF).toUInt8,
    ((w >>> 8) &&& 0xFF).toUInt8,
    ((w >>> 16) &&& 0xFF).toUInt8,
    ((w >>> 24) &&& 0xFF).toUInt8,
    ((w >>> 32) &&& 0xFF).toUInt8,
    ((w >>> 40) &&& 0xFF).toUInt8,
    ((w >>> 48) &&& 0xFF).toUInt8,
    ((w >>> 56) &&& 0xFF).toUInt8
  ]

/-- Decode 8 little-endian bytes at `off` into a `UInt64` (0-padded if out of bounds). -/
def leBytesToU64 (b : ByteArray) (off : Nat) : UInt64 :=
  let byteAt (k : Nat) : UInt64 :=
    if h : off + k < b.size then (b.get (off + k) h).toUInt64 else 0
  byteAt 0
    ||| (byteAt 1 <<< 8)
    ||| (byteAt 2 <<< 16)
    ||| (byteAt 3 <<< 24)
    ||| (byteAt 4 <<< 32)
    ||| (byteAt 5 <<< 40)
    ||| (byteAt 6 <<< 48)
    ||| (byteAt 7 <<< 56)

/-- Encode an element of `OnBytes.E` as 24 bytes little-endian (`c0 || c1 || c2`). -/
def eToBytes (x : E) : ByteArray :=
  u64ToLEBytes x.c0 ++ u64ToLEBytes x.c1 ++ u64ToLEBytes x.c2

/-- Decode 24 bytes little-endian into a canonical element of `OnBytes.E` (each coordinate mod `p`). -/
def bytesToE (b : ByteArray) : E :=
  E.mk3 (normF (leBytesToU64 b 0)) (normF (leBytesToU64 b 8)) (normF (leBytesToU64 b 16))

/-- Encode an array of `E` elements as concatenated 24-byte LE words. -/
def eArrayToBytes (xs : Array E) : ByteArray :=
  xs.foldl (fun acc x => acc ++ eToBytes x) ByteArray.empty

/-- Encode an element of Goldilocks base field `OnBytes.F` as 8 bytes little-endian. -/
def fToBytes (x : F) : ByteArray :=
  u64ToLEBytes x

/-- Encode an array of `OnBytes.F` elements as concatenated 8-byte LE words (`baseF8`). -/
def fArrayToBytes (xs : Array F) : ByteArray :=
  xs.foldl (fun acc x => acc ++ u64ToLEBytes x) ByteArray.empty

/-- Compute `a ^ n` over `OnBytes.E` by repeated squaring / linear recursion. -/
def powE (base : E) : Nat → E
  | 0 => oneE
  | n + 1 => mulE (powE base n) base

/-- Encode an array of `Nat`s (length prefix + 8B LE per element). -/
def natArrayToBytes (xs : Array Nat) : ByteArray :=
  xs.foldl (fun acc n => acc ++ u64ToLEBytes n.toUInt64) (u64ToLEBytes xs.size.toUInt64)

/-- Recursive inner product over the first `n` elements of `a` and `b`. -/
def innerProdPrefix (a b : Array E) : Nat → E
  | 0 => zeroE
  | k + 1 => addE (innerProdPrefix a b k) (mulE (a.getD k zeroE) (b.getD k zeroE))

/-- Inner product `∑_i a[i] * b[i]` over `OnBytes.E`. -/
def innerProdE (a b : Array E) : E :=
  innerProdPrefix a b (min a.size b.size)

/-- One folding layer of multilinear evaluation: pairs `(2*j, 2*j + 1)` with `foldPairE`. -/
def foldLayerE (table : Array E) (ri : E) : Array E :=
  Array.ofFn (n := table.size / 2) fun ⟨j, _⟩ =>
    foldPairE (table.getD (2 * j) zeroE) (table.getD (2 * j + 1) zeroE) ri

/-- Recursive helper for `evalMLE` over a list of challenges. -/
def evalMLEList (table : Array E) : List E → E
  | [] => table.getD 0 zeroE
  | ri :: rest => evalMLEList (foldLayerE table ri) rest

/-- Multilinear extension evaluation `table(r)` over `OnBytes.E`, binding coordinates from
    LSB (`r[0]`) to MSB (`r[r.size - 1]`) using `OnBytes.foldPairE`. -/
def evalMLE (table : Array E) (r : Array E) : E :=
  evalMLEList table r.toList

/-- Pad an `E` array with `zeroE` to a power-of-two length `2 ^ v` (at least `1`). -/
def padToPow2E (xs : Array E) : Nat × Array E :=
  let v := if xs.size ≤ 1 then 0 else Nat.log2 (xs.size - 1) + 1
  let target := 2 ^ v
  let padded := Array.ofFn (n := target) fun ⟨i, _⟩ => xs.getD i zeroE
  (v, padded)

/-! ## 2. Domain-Separated BLAKE2b Fiat–Shamir Transcript -/

/-- Domain-separated 32-byte BLAKE2b hash using FlashProve's `Fmt.blake2bF`.
    `domain` should be at most 16 bytes (BLAKE2b personalization field). -/
def blake2bHash (domain : String) (msg : ByteArray) : ByteArray :=
  Fmt.blake2bF 32 ByteArray.empty domain.toUTF8 msg

/-- Fiat–Shamir transcript backed by a 32-byte chained BLAKE2b state. -/
structure Transcript where
  state : ByteArray
  deriving Inhabited

/-- Initialize a transcript with a protocol label. -/
def Transcript.init (label : String) : Transcript :=
  { state := blake2bHash "KVProve/Init" label.toUTF8 }

/-- Absorb a tagged byte string into the transcript. -/
def Transcript.absorbBytes (tr : Transcript) (tag : String) (data : ByteArray) : Transcript :=
  let tagB := tag.toUTF8
  let msg := tr.state ++ u64ToLEBytes tagB.size.toUInt64 ++ tagB ++
             u64ToLEBytes data.size.toUInt64 ++ data
  { state := blake2bHash "KVProve/Absorb" msg }

/-- Absorb a tagged `OnBytes.E` element into the transcript. -/
def Transcript.absorbE (tr : Transcript) (tag : String) (x : E) : Transcript :=
  tr.absorbBytes tag (eToBytes x)

/-- Squeeze 32 pseudo-random bytes and advance the transcript state. -/
def Transcript.challengeBytes (tr : Transcript) (tag : String) : ByteArray × Transcript :=
  let tagB := tag.toUTF8
  let msg := tr.state ++ u64ToLEBytes tagB.size.toUInt64 ++ tagB
  let out := blake2bHash "KVProve/Chal" msg
  let nextState := blake2bHash "KVProve/Next" (tr.state ++ out)
  (out, { state := nextState })

/-- Squeeze a field challenge in `OnBytes.E` and advance the transcript state. -/
def Transcript.challengeE (tr : Transcript) (tag : String) : E × Transcript :=
  let (bytes, tr') := tr.challengeBytes tag
  (bytesToE bytes, tr')

/-- Squeeze a bounded `Nat` challenge in `[0, bound)` and advance the transcript state. -/
def Transcript.challengeNat (tr : Transcript) (tag : String) (bound : Nat) : Nat × Transcript :=
  let (bytes, tr') := tr.challengeBytes tag
  if bound == 0 then (0, tr')
  else ((leBytesToU64 bytes 0).toNat % bound, tr')

/-- Produce a 32-byte Fiat–Shamir seal chaining Turn `t - 1` into Turn `t`. -/
def Transcript.seal (tr : Transcript) : ByteArray :=
  blake2bHash "KVProve/Seal" tr.state

/-! ## 3. Column-Oriented BLAKE2b Merkle Tree + Completeness Theorem -/

/-- Domain-separated BLAKE2b leaf hash for column `colIndex` with serialized payload. -/
def merkleHashLeaf (colIndex : Nat) (payload : ByteArray) : ByteArray :=
  blake2bHash "KVProve/Leaf" (u64ToLEBytes colIndex.toUInt64 ++ payload)

/-- Domain-separated BLAKE2b internal node hash. -/
def merkleHashNode (left right : ByteArray) : ByteArray :=
  blake2bHash "KVProve/Node" (left ++ right)

/-- Merkle authentication path for column `index`. -/
structure MerklePath where
  index : Nat
  siblings : Array ByteArray
  deriving Inhabited

/-- Fold a leaf hash up the Merkle tree along `siblings` using the bits of `idx`. -/
def foldMerklePath (cur : ByteArray) (idx : Nat) : List ByteArray → ByteArray
  | [] => cur
  | sib :: rest =>
    let next := if idx % 2 == 0 then merkleHashNode cur sib else merkleHashNode sib cur
    foldMerklePath next (idx / 2) rest

/-- **Round 1 Verifier Spec:** Verify a `MerklePath` for `leafHash` against `root`. -/
def MerkleTree.verifyPath (root : ByteArray) (leafHash : ByteArray) (path : MerklePath) : Bool :=
  decide (foldMerklePath leafHash path.index path.siblings.toList = root)

/-- Compute the parent layer of a Merkle level by hashing adjacent pairs `(2*j, 2*j + 1)`. -/
def merkleParentLayer (layer : Array ByteArray) : Array ByteArray :=
  Array.ofFn (n := layer.size / 2) fun ⟨j, _⟩ =>
    merkleHashNode (layer.getD (2 * j) Digest.zero) (layer.getD (2 * j + 1) Digest.zero)

/-- Build `d + 1` Merkle levels from bottom (`layer` of size `2^d`) to top (size `1`). -/
def buildMerkleLevels : Nat → Array ByteArray → List (Array ByteArray)
  | 0, layer => [layer]
  | d + 1, layer => layer :: buildMerkleLevels d (merkleParentLayer layer)

/-- Extract the sibling list for index `idx` from bottom-to-top Merkle levels. -/
def openMerkleLevels (idx : Nat) : List (Array ByteArray) → List ByteArray
  | [] => []
  | [_] => []
  | layer :: rest =>
    let sibIdx := if idx % 2 == 0 then idx + 1 else idx - 1
    layer.getD sibIdx Digest.zero :: openMerkleLevels (idx / 2) rest

/-- Extract the root digest from bottom-to-top Merkle levels. -/
def rootOfMerkleLevels : List (Array ByteArray) → ByteArray
  | [] => Digest.zero
  | [top] => top.getD 0 Digest.zero
  | _ :: rest => rootOfMerkleLevels rest

/-- Column-oriented binary BLAKE2b Merkle tree over power-of-two padded column leaves. -/
structure MerkleTree where
  numCols : Nat
  depth : Nat
  levels : List (Array ByteArray)
  deriving Inhabited

/-- Build a column-oriented BLAKE2b Merkle tree from column payloads. -/
def MerkleTree.build (cols : Array ByteArray) : MerkleTree :=
  let depth := if cols.size ≤ 1 then 0 else Nat.log2 (cols.size - 1) + 1
  let paddedSize := 2 ^ depth
  let leaves := Array.ofFn (n := paddedSize) fun ⟨i, _⟩ =>
    if h : i < cols.size then
      merkleHashLeaf i (cols[i]'h)
    else
      merkleHashLeaf i ByteArray.empty
  { numCols := cols.size
    depth := depth
    levels := buildMerkleLevels depth leaves }

/-- The 32-byte Merkle root of the tree. -/
def MerkleTree.root (tree : MerkleTree) : ByteArray :=
  rootOfMerkleLevels tree.levels

/-- Open column `colIdx` and return its `MerklePath`. -/
def MerkleTree.openCol (tree : MerkleTree) (colIdx : Nat) : MerklePath :=
  { index := colIdx
    siblings := (openMerkleLevels colIdx tree.levels).toArray }

/-! ### Machine-Checked Completeness Theorem (`merkle_verifyPath_complete`) -/

private theorem merkleParentLayer_size (layer : Array ByteArray) :
    (merkleParentLayer layer).size = layer.size / 2 := by
  unfold merkleParentLayer
  simp

private theorem merkleParentLayer_getD (layer : Array ByteArray) (j : Nat)
    (hj : j < layer.size / 2) :
    (merkleParentLayer layer).getD j Digest.zero =
      merkleHashNode (layer.getD (2 * j) Digest.zero) (layer.getD (2 * j + 1) Digest.zero) := by
  unfold merkleParentLayer
  simp [Array.getD, hj]

private theorem buildMerkleLevels_ne_nil (d : Nat) (layer : Array ByteArray) :
    buildMerkleLevels d layer ≠ [] := by
  cases d <;> simp [buildMerkleLevels]

private theorem foldMerklePath_buildLevels (d : Nat) (layer : Array ByteArray)
    (hlen : layer.size = 2 ^ d) (idx : Nat) (hidx : idx < 2 ^ d) :
    foldMerklePath (layer.getD idx Digest.zero) idx
      (openMerkleLevels idx (buildMerkleLevels d layer)) =
      rootOfMerkleLevels (buildMerkleLevels d layer) := by
  induction d generalizing layer idx with
  | zero =>
    have h0 : idx = 0 := by omega
    subst h0
    simp [buildMerkleLevels, openMerkleLevels, foldMerklePath, rootOfMerkleLevels]
  | succ d ih =>
    have hRestNe : buildMerkleLevels d (merkleParentLayer layer) ≠ [] :=
      buildMerkleLevels_ne_nil d (merkleParentLayer layer)
    cases hRest : buildMerkleLevels d (merkleParentLayer layer) with
    | nil => exact absurd hRest hRestNe
    | cons rhead rtail =>
      have hParentLen : (merkleParentLayer layer).size = 2 ^ d := by
        rw [merkleParentLayer_size, hlen]
        have : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
        omega
      have hHalfLt : idx / 2 < 2 ^ d := by
        have : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
        omega
      have hStep :
          (if idx % 2 == 0 then
              merkleHashNode (layer.getD idx Digest.zero) (layer.getD (idx + 1) Digest.zero)
            else
              merkleHashNode (layer.getD (idx - 1) Digest.zero) (layer.getD idx Digest.zero)) =
          (merkleParentLayer layer).getD (idx / 2) Digest.zero := by
        rw [merkleParentLayer_getD layer (idx / 2) (by omega)]
        by_cases heven : idx % 2 = 0
        · have h1 : 2 * (idx / 2) = idx := by omega
          simp [heven, h1]
        · have h1 : 2 * (idx / 2) = idx - 1 := by omega
          have hidx1 : idx - 1 + 1 = idx := by omega
          have hne : (idx % 2 == 0) = false := by
            cases hmod : (idx % 2 == 0)
            · rfl
            · exact absurd (beq_iff_eq.mp hmod) heven
          simp [hne, h1, hidx1]
      have hIH := ih (merkleParentLayer layer) hParentLen (idx / 2) hHalfLt
      rw [hRest] at hIH
      simp only [buildMerkleLevels, hRest, openMerkleLevels, foldMerklePath, rootOfMerkleLevels]
      by_cases heven : idx % 2 = 0
      · have hbeq : (idx % 2 == 0) = true := beq_iff_eq.mpr heven
        simp only [hbeq, ↓reduceIte]
        have hStep' : merkleHashNode (layer.getD idx Digest.zero) (layer.getD (idx + 1) Digest.zero) =
            (merkleParentLayer layer).getD (idx / 2) Digest.zero := by
          simpa [hbeq] using hStep
        rw [hStep']
        exact hIH
      · have hbeq : (idx % 2 == 0) = false := by
          cases hmod : (idx % 2 == 0)
          · rfl
          · exact absurd (beq_iff_eq.mp hmod) heven
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
        have hStep' : merkleHashNode (layer.getD (idx - 1) Digest.zero) (layer.getD idx Digest.zero) =
            (merkleParentLayer layer).getD (idx / 2) Digest.zero := by
          simpa [hbeq] using hStep
        rw [hStep']
        exact hIH

/-- **Machine-Checked Theorem (`merkle_verifyPath_complete`):** For any array of column payloads
    `cols` and any valid column index `i < cols.size`, opening column `i` in `MerkleTree.build cols`
    always passes `MerkleTree.verifyPath` against the tree's root and `merkleHashLeaf i cols[i]`. -/
theorem merkle_verifyPath_complete (cols : Array ByteArray) (i : Nat) (hi : i < cols.size) :
    let tree := MerkleTree.build cols
    MerkleTree.verifyPath tree.root (merkleHashLeaf i (cols[i]'hi)) (tree.openCol i) = true := by
  dsimp only [MerkleTree.build, MerkleTree.root, MerkleTree.openCol, MerkleTree.verifyPath]
  let d := if cols.size ≤ 1 then 0 else Nat.log2 (cols.size - 1) + 1
  have hPowGe : cols.size ≤ 2 ^ d := by
    by_cases hle : cols.size ≤ 1
    · simp [d, hle]
    · have hlog : cols.size - 1 < 2 ^ (Nat.log2 (cols.size - 1) + 1) :=
        (Nat.log2_lt (by omega)).mp (Nat.lt_succ_self _)
      have hd : d = Nat.log2 (cols.size - 1) + 1 := if_neg hle
      rw [hd]
      omega
  have hiPow : i < 2 ^ d := Nat.lt_of_lt_of_le hi hPowGe
  let leaves : Array ByteArray := Array.ofFn (n := 2 ^ d) fun ⟨j, _⟩ =>
    if h : j < cols.size then merkleHashLeaf j (cols[j]'h) else merkleHashLeaf j ByteArray.empty
  have hLen : leaves.size = 2 ^ d := by simp [leaves]
  have hLeafAt : leaves.getD i Digest.zero = merkleHashLeaf i (cols[i]'hi) := by
    simp [leaves, Array.getD, hiPow, hi]
  change decide (foldMerklePath (merkleHashLeaf i (cols[i]'hi)) i
      (openMerkleLevels i (buildMerkleLevels d leaves)).toArray.toList =
      rootOfMerkleLevels (buildMerkleLevels d leaves)) = true
  rw [List.toList_toArray, ← hLeafAt]
  rw [foldMerklePath_buildLevels d leaves hLen i hiPow]
  exact decide_eq_true rfl

/-! ### 3.2 Deduplicated Merkle Multiproofs + Completeness Theorem (`merkle_verifyMultiProof_complete`) -/

/-- Deduplicated BLAKE2b Merkle multiproof for a sorted list of queried leaf indices in a tree of
    height `depth`. Shared internal ancestor digests near the root are transmitted and hashed once
    rather than once per queried column. -/
structure MerkleMultiProof where
  /-- Tree height (`log2Ceil numLeaves`). -/
  depth : Nat
  /-- Sorted, deduplicated queried leaf indices (`0 ≤ idx < 2 ^ depth`). -/
  leafIndices : Array Nat
  /-- Deduplicated internal sibling digests needed to reconstruct the Merkle root bottom-up. -/
  siblings : Array Digest
  deriving Inhabited

/-- Insert `x` into a strictly increasing `List Nat`, deduplicating if already present. -/
def insertSortedDedup (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys =>
    if x < y then x :: y :: ys
    else if x == y then y :: ys
    else y :: insertSortedDedup x ys

/-- Sort and deduplicate a `List Nat` into strictly increasing order. -/
def sortDedupNat : List Nat → List Nat
  | [] => []
  | x :: xs => insertSortedDedup x (sortDedupNat xs)

/-- Check that a `List Nat` is strictly increasing and every element is `< bound`. -/
def isStrictlyIncreasingBounded (bound : Nat) : List Nat → Bool
  | [] => true
  | [x] => decide (x < bound)
  | x :: y :: rest => decide (x < y) && decide (x < bound) && isStrictlyIncreasingBounded bound (y :: rest)

/-- One bottom-up level of Merkle multiproof opening: pairs adjacent siblings `(2j, 2j+1)` with
    zero emitted sibling digests, and emits the missing sibling for unpaired nodes. -/
def stepOpenMulti (layer : Array ByteArray) : List Nat → List Nat × List ByteArray
  | [] => ([], [])
  | [i] =>
    let sibIdx := if i % 2 == 0 then i + 1 else i - 1
    ([i / 2], [layer.getD sibIdx Digest.zero])
  | i :: j :: rest =>
    if i % 2 == 0 && j == i + 1 then
      let (parents, sibs) := stepOpenMulti layer rest
      ((i / 2) :: parents, sibs)
    else
      let sibIdx := if i % 2 == 0 then i + 1 else i - 1
      let (parents, sibs) := stepOpenMulti layer (j :: rest)
      ((i / 2) :: parents, layer.getD sibIdx Digest.zero :: sibs)

/-- Extract deduplicated sibling digests bottom-up across all levels of a Merkle tree. -/
def openMerkleLevelsMulti (idxs : List Nat) : List (Array ByteArray) → List ByteArray
  | [] => []
  | [_] => []
  | layer :: rest =>
    let (parents, levelSibs) := stepOpenMulti layer idxs
    levelSibs ++ openMerkleLevelsMulti parents rest

/-- One bottom-up level of Merkle multiproof verification: pairs adjacent siblings directly
    without consuming a proof digest, and consumes one digest from `sibs` for unpaired nodes. -/
def stepVerifyMulti :
    List (Nat × ByteArray) → List ByteArray → Option (List (Nat × ByteArray) × List ByteArray)
  | [], sibs => some ([], sibs)
  | [(i, hi)], sib :: sibs =>
    let parentHash := if i % 2 == 0 then merkleHashNode hi sib else merkleHashNode sib hi
    some ([(i / 2, parentHash)], sibs)
  | [(_, _)], [] => none
  | (i, hi) :: (j, hj) :: rest, sibs =>
    if i % 2 == 0 && j == i + 1 then
      match stepVerifyMulti rest sibs with
      | none => none
      | some (parents, sibs') => some ((i / 2, merkleHashNode hi hj) :: parents, sibs')
    else
      match sibs with
      | [] => none
      | sib :: sibs' =>
        let parentHash := if i % 2 == 0 then merkleHashNode hi sib else merkleHashNode sib hi
        match stepVerifyMulti ((j, hj) :: rest) sibs' with
        | none => none
        | some (parents, sibs'') => some ((i / 2, parentHash) :: parents, sibs'')

/-- Fold a frontier of `(index, digest)` pairs up `d` levels using deduplicated `siblings`. -/
def foldMerkleMulti :
    Nat → List (Nat × ByteArray) → List ByteArray → Option (List (Nat × ByteArray) × List ByteArray)
  | 0, nodes, sibs => some (nodes, sibs)
  | d + 1, nodes, sibs =>
    match stepVerifyMulti nodes sibs with
    | none => none
    | some (parents, sibs') => foldMerkleMulti d parents sibs'

/-- **Prover (`MerkleTree.openMulti`):** Open a batch of queried column indices with a single
    deduplicated `MerkleMultiProof` (shared internal ancestor digests emitted once). -/
def MerkleTree.openMulti (tree : MerkleTree) (idxs : Array Nat) : MerkleMultiProof :=
  let sorted := sortDedupNat idxs.toList
  let sibs := openMerkleLevelsMulti sorted tree.levels
  { depth := tree.depth
    leafIndices := sorted.toArray
    siblings := sibs.toArray }

/-- **Verifier (`MerkleTree.verifyMultiProof`):** Verify a batch of `leafHashes` (aligned with
    `proof.leafIndices`) against `root` using deduplicated internal siblings. -/
def MerkleTree.verifyMultiProof (root : ByteArray) (leafHashes : Array ByteArray)
    (proof : MerkleMultiProof) : Bool :=
  if proof.leafIndices.size == 0 || proof.leafIndices.size != leafHashes.size then
    false
  else if !isStrictlyIncreasingBounded (2 ^ proof.depth) proof.leafIndices.toList then
    false
  else
    let nodes := (proof.leafIndices.toList).zip leafHashes.toList
    match foldMerkleMulti proof.depth nodes proof.siblings.toList with
    | some ([(0, computedRoot)], []) => decide (computedRoot = root)
    | _ => false

private theorem mem_insertSortedDedup (x z : Nat) (ys : List Nat) :
    z ∈ insertSortedDedup x ys → z = x ∨ z ∈ ys := by
  induction ys with
  | nil =>
    simp [insertSortedDedup]
  | cons y ys ih =>
    unfold insertSortedDedup
    split
    · intro h
      simp only [List.mem_cons] at h
      rcases h with rfl | rfl | h
      · exact Or.inl rfl
      · exact Or.inr (List.mem_cons_self)
      · exact Or.inr (List.mem_cons_of_mem y h)
    · split
      · intro h; exact Or.inr h
      · intro h
        simp only [List.mem_cons] at h
        rcases h with rfl | h
        · exact Or.inr List.mem_cons_self
        · rcases ih h with rfl | h'
          · exact Or.inl rfl
          · exact Or.inr (List.mem_cons_of_mem y h')

private theorem mem_sortDedupNat (z : Nat) (xs : List Nat) :
    z ∈ sortDedupNat xs → z ∈ xs := by
  induction xs with
  | nil => simp [sortDedupNat]
  | cons x xs ih =>
    intro h
    unfold sortDedupNat at h
    rcases mem_insertSortedDedup x z (sortDedupNat xs) h with rfl | h'
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem x (ih h')

private theorem insertSortedDedup_ne_nil (x : Nat) (ys : List Nat) :
    insertSortedDedup x ys ≠ [] := by
  cases ys with
  | nil => simp [insertSortedDedup]
  | cons y ys =>
    unfold insertSortedDedup
    split <;> simp
    split <;> simp

private theorem sortDedupNat_ne_nil (xs : List Nat) (hne : xs ≠ []) :
    sortDedupNat xs ≠ [] := by
  cases xs with
  | nil => exact absurd rfl hne
  | cons x xs =>
    unfold sortDedupNat
    exact insertSortedDedup_ne_nil x (sortDedupNat xs)

private theorem pairwise_insertSortedDedup (x : Nat) (ys : List Nat)
    (hp : List.Pairwise (· < ·) ys) :
    List.Pairwise (· < ·) (insertSortedDedup x ys) := by
  induction ys with
  | nil =>
    simp [insertSortedDedup]
  | cons y ys ih =>
    cases hp with
    | cons hlt hrest =>
      unfold insertSortedDedup
      split
      · rename_i hxy
        refine List.Pairwise.cons ?_ (List.Pairwise.cons hlt hrest)
        intro z hz
        simp only [List.mem_cons] at hz
        rcases hz with rfl | hz
        · exact hxy
        · exact Nat.lt_trans hxy (hlt z hz)
      · split
        · exact List.Pairwise.cons hlt hrest
        · rename_i hnotlt hnoteq
          have hyx : y < x := by
            have hne : x ≠ y := fun h => hnoteq (beq_iff_eq.mpr h)
            omega
          refine List.Pairwise.cons ?_ (ih hrest)
          intro z hz
          rcases mem_insertSortedDedup x z ys hz with rfl | hz'
          · exact hyx
          · exact hlt z hz'

private theorem pairwise_sortDedupNat (xs : List Nat) :
    List.Pairwise (· < ·) (sortDedupNat xs) := by
  induction xs with
  | nil => simp [sortDedupNat]
  | cons x xs ih =>
    unfold sortDedupNat
    exact pairwise_insertSortedDedup x (sortDedupNat xs) ih

private theorem isStrictlyIncreasingBounded_of_pairwise (bound : Nat) (xs : List Nat)
    (hp : List.Pairwise (· < ·) xs) (hb : ∀ x ∈ xs, x < bound) :
    isStrictlyIncreasingBounded bound xs = true := by
  induction xs with
  | nil => simp [isStrictlyIncreasingBounded]
  | cons x rest ih =>
    cases rest with
    | nil =>
      simp only [isStrictlyIncreasingBounded, decide_eq_true_eq]
      exact hb x List.mem_cons_self
    | cons y ys =>
      cases hp with
      | cons hlt hrest =>
        have hxy : x < y := hlt y List.mem_cons_self
        have hxb : x < bound := hb x List.mem_cons_self
        have hih := ih hrest (fun z hz => hb z (List.mem_cons_of_mem x hz))
        simp [isStrictlyIncreasingBounded, hxy, hxb, hih]

private theorem stepOpenMulti_ne_nil (layer : Array ByteArray) (idxs : List Nat) (hne : idxs ≠ []) :
    (stepOpenMulti layer idxs).1 ≠ [] := by
  cases idxs with
  | nil => exact absurd rfl hne
  | cons i rest =>
    cases rest with
    | nil => simp [stepOpenMulti]
    | cons j rest' =>
      unfold stepOpenMulti
      split <;> simp

private theorem stepOpenMulti_mem_lt (layer : Array ByteArray) (bound : Nat) (idxs : List Nat)
    (hb : ∀ i ∈ idxs, i < 2 * bound) :
    ∀ p ∈ (stepOpenMulti layer idxs).1, p < bound := by
  match idxs with
  | [] =>
    intro p hp; simp [stepOpenMulti] at hp
  | [i] =>
    intro p hp
    simp only [stepOpenMulti, List.mem_singleton] at hp
    have hi := hb i List.mem_cons_self
    omega
  | i :: j :: rest =>
    intro p hp
    unfold stepOpenMulti at hp
    split at hp
    · simp only [List.mem_cons] at hp
      rcases hp with rfl | hp'
      · have hi := hb i List.mem_cons_self; omega
      · exact stepOpenMulti_mem_lt layer bound rest
          (fun k hk => hb k (List.mem_cons_of_mem i (List.mem_cons_of_mem j hk))) p hp'
    · simp only [List.mem_cons] at hp
      rcases hp with rfl | hp'
      · have hi := hb i List.mem_cons_self; omega
      · exact stepOpenMulti_mem_lt layer bound (j :: rest)
          (fun k hk => hb k (List.mem_cons_of_mem i hk)) p hp'

private theorem stepOpenMulti_mem_ge (layer : Array ByteArray) (idxs : List Nat) (lo : Nat)
    (hlo : ∀ k ∈ idxs, lo ≤ k) :
    ∀ p ∈ (stepOpenMulti layer idxs).1, lo / 2 ≤ p := by
  match idxs with
  | [] =>
    intro p hp; simp [stepOpenMulti] at hp
  | [i] =>
    intro p hp
    simp only [stepOpenMulti, List.mem_singleton] at hp
    have hi := hlo i List.mem_cons_self
    omega
  | i :: j :: rest =>
    intro p hp
    unfold stepOpenMulti at hp
    split at hp
    · simp only [List.mem_cons] at hp
      rcases hp with rfl | hp'
      · have hi := hlo i List.mem_cons_self; omega
      · exact stepOpenMulti_mem_ge layer rest lo
          (fun k hk => hlo k (List.mem_cons_of_mem i (List.mem_cons_of_mem j hk))) p hp'
    · simp only [List.mem_cons] at hp
      rcases hp with rfl | hp'
      · have hi := hlo i List.mem_cons_self; omega
      · exact stepOpenMulti_mem_ge layer (j :: rest) lo
          (fun k hk => hlo k (List.mem_cons_of_mem i hk)) p hp'

private theorem stepOpenMulti_pairwise (layer : Array ByteArray) (idxs : List Nat)
    (hp : List.Pairwise (· < ·) idxs) :
    List.Pairwise (· < ·) (stepOpenMulti layer idxs).1 := by
  match idxs with
  | [] => simp [stepOpenMulti]
  | [_] => simp [stepOpenMulti]
  | i :: j :: rest =>
    cases hp with
    | cons hi hrest =>
      cases hrest with
      | cons hj htail =>
        unfold stepOpenMulti
        split
        · rename_i hpair
          have hih := stepOpenMulti_pairwise layer rest htail
          refine List.Pairwise.cons ?_ hih
          intro p hp'
          have hij : i % 2 = 0 ∧ j = i + 1 := by
            simp only [Bool.and_eq_true, beq_iff_eq] at hpair
            exact hpair
          have hge : ∀ k ∈ rest, i + 2 ≤ k := by
            intro k hk
            have hjk := hj k hk
            omega
          have hpge := stepOpenMulti_mem_ge layer rest (i + 2) hge p hp'
          omega
        · rename_i hnotpair
          have hih := stepOpenMulti_pairwise layer (j :: rest) (List.Pairwise.cons hj htail)
          refine List.Pairwise.cons ?_ hih
          intro p hp'
          have hltij : i < j := hi j List.mem_cons_self
          have hge : ∀ k ∈ j :: rest, (if i % 2 = 0 then i + 2 else i + 1) ≤ k := by
            intro k hk
            simp only [List.mem_cons] at hk
            by_cases heven : i % 2 = 0
            · simp only [heven, ↓reduceIte]
              have hne : j ≠ i + 1 := by
                intro heq
                apply hnotpair
                simp [heven, heq]
              rcases hk with rfl | hk'
              · omega
              · have hjk := hj k hk'; omega
            · simp only [heven, ↓reduceIte]
              rcases hk with rfl | hk'
              · omega
              · have hjk := hj k hk'; omega
          have hpge := stepOpenMulti_mem_ge layer (j :: rest)
            (if i % 2 = 0 then i + 2 else i + 1) hge p hp'
          by_cases heven : i % 2 = 0 <;> simp [heven] at hpge <;> omega

private theorem stepVerifyMulti_stepOpenMulti (layer : Array ByteArray) (d : Nat)
    (hlen : layer.size = 2 ^ (d + 1)) (idxs : List Nat) (moreSibs : List ByteArray)
    (hb : ∀ i ∈ idxs, i < 2 ^ (d + 1)) :
    let res := stepOpenMulti layer idxs
    stepVerifyMulti (idxs.map fun i => (i, layer.getD i Digest.zero)) (res.2 ++ moreSibs) =
      some (res.1.map fun p => (p, (merkleParentLayer layer).getD p Digest.zero), moreSibs) := by
  have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
  match idxs with
  | [] =>
    simp [stepOpenMulti, stepVerifyMulti]
  | [i] =>
    have hi : i < 2 ^ (d + 1) := hb i List.mem_cons_self
    have hHalfLt : i / 2 < layer.size / 2 := by omega
    simp only [stepOpenMulti, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
      stepVerifyMulti]
    rw [merkleParentLayer_getD layer (i / 2) hHalfLt]
    by_cases heven : i % 2 = 0
    · have hbeq : (i % 2 == 0) = true := beq_iff_eq.mpr heven
      have h2 : 2 * (i / 2) = i := by omega
      simp [hbeq, h2]
    · have hbeq : (i % 2 == 0) = false := by
        cases hmod : (i % 2 == 0)
        · rfl
        · exact absurd (beq_iff_eq.mp hmod) heven
      have h2 : 2 * (i / 2) = i - 1 := by omega
      have h21 : i - 1 + 1 = i := by omega
      simp [hbeq, h2, h21]
  | i :: j :: rest =>
    have hi : i < 2 ^ (d + 1) := hb i List.mem_cons_self
    have hHalfLt : i / 2 < layer.size / 2 := by omega
    dsimp only [stepOpenMulti]
    split
    · rename_i hpair
      have hij : i % 2 = 0 ∧ j = i + 1 := by
        simp only [Bool.and_eq_true, beq_iff_eq] at hpair
        exact hpair
      have hih := stepVerifyMulti_stepOpenMulti layer d hlen rest moreSibs
        (fun k hk => hb k (List.mem_cons_of_mem i (List.mem_cons_of_mem j hk)))
      simp only [List.map_cons, stepVerifyMulti, hpair, ↓reduceIte]
      rw [hih]
      simp only [Option.some.injEq, Prod.mk.injEq, List.cons.injEq, and_true]
      rw [merkleParentLayer_getD layer (i / 2) hHalfLt]
      have h2 : 2 * (i / 2) = i := by omega
      simp [h2, hij.2]
    · rename_i hnotpair
      have hih := stepVerifyMulti_stepOpenMulti layer d hlen (j :: rest) moreSibs
        (fun k hk => hb k (List.mem_cons_of_mem i hk))
      simp only [List.map_cons] at hih
      simp only [List.map_cons, List.cons_append, stepVerifyMulti, hnotpair, Bool.false_eq_true,
        ↓reduceIte]
      rw [hih]
      simp only [Option.some.injEq, Prod.mk.injEq, List.cons.injEq, and_true]
      rw [merkleParentLayer_getD layer (i / 2) hHalfLt]
      by_cases heven : i % 2 = 0
      · have hbeq : (i % 2 == 0) = true := beq_iff_eq.mpr heven
        have h2 : 2 * (i / 2) = i := by omega
        simp [hbeq, h2]
      · have hbeq : (i % 2 == 0) = false := by
          cases hmod : (i % 2 == 0)
          · rfl
          · exact absurd (beq_iff_eq.mp hmod) heven
        have h2 : 2 * (i / 2) = i - 1 := by omega
        have h21 : i - 1 + 1 = i := by omega
        simp [hbeq, h2, h21]

private theorem foldMerkleMulti_buildLevels (d : Nat) (layer : Array ByteArray)
    (hlen : layer.size = 2 ^ d) (idxs : List Nat)
    (hne : idxs ≠ []) (hp : List.Pairwise (· < ·) idxs) (hb : ∀ i ∈ idxs, i < 2 ^ d) :
    foldMerkleMulti d (idxs.map fun i => (i, layer.getD i Digest.zero))
      (openMerkleLevelsMulti idxs (buildMerkleLevels d layer)) =
      some ([(0, rootOfMerkleLevels (buildMerkleLevels d layer))], []) := by
  induction d generalizing layer idxs with
  | zero =>
    cases idxs with
    | nil => exact absurd rfl hne
    | cons i rest =>
      have hi0 : i = 0 := by
        have := hb i List.mem_cons_self; omega
      subst hi0
      cases rest with
      | nil =>
        simp [buildMerkleLevels, openMerkleLevelsMulti, foldMerkleMulti, rootOfMerkleLevels]
      | cons j _ =>
        cases hp with
        | cons hlt _ =>
          have h0j := hlt j List.mem_cons_self
          have hj1 := hb j (List.mem_cons_of_mem 0 List.mem_cons_self)
          omega
  | succ d ih =>
    have hRestNe : buildMerkleLevels d (merkleParentLayer layer) ≠ [] :=
      buildMerkleLevels_ne_nil d (merkleParentLayer layer)
    cases hRest : buildMerkleLevels d (merkleParentLayer layer) with
    | nil => exact absurd hRest hRestNe
    | cons rhead rtail =>
      have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
      have hParentLen : (merkleParentLayer layer).size = 2 ^ d := by
        rw [merkleParentLayer_size, hlen]; omega
      let stepRes := stepOpenMulti layer idxs
      have hPNe : stepRes.1 ≠ [] := stepOpenMulti_ne_nil layer idxs hne
      have hPPair : List.Pairwise (· < ·) stepRes.1 := stepOpenMulti_pairwise layer idxs hp
      have hPLt : ∀ p ∈ stepRes.1, p < 2 ^ d :=
        stepOpenMulti_mem_lt layer (2 ^ d) idxs (fun i hi => by have := hb i hi; omega)
      have hStep := stepVerifyMulti_stepOpenMulti layer d hlen idxs
        (openMerkleLevelsMulti stepRes.1 (rhead :: rtail)) hb
      have hIH := ih (merkleParentLayer layer) hParentLen stepRes.1 hPNe hPPair hPLt
      rw [hRest] at hIH
      simp only [buildMerkleLevels, hRest, openMerkleLevelsMulti, foldMerkleMulti, rootOfMerkleLevels]
      change (match stepVerifyMulti (idxs.map fun i => (i, layer.getD i Digest.zero))
          (stepRes.2 ++ openMerkleLevelsMulti stepRes.1 (rhead :: rtail)) with
        | none => none
        | some (parents, sibs') => foldMerkleMulti d parents sibs') =
        some ([(0, rootOfMerkleLevels (rhead :: rtail))], [])
      rw [hStep]
      exact hIH

/-- **Machine-Checked Theorem (`merkle_verifyMultiProof_complete`):** For any array of column
    payloads `cols` and any non-empty array of valid column indices `idxs` (`∀ k, idxs[k] < cols.size`),
    opening `idxs` with `MerkleTree.openMulti` always passes `MerkleTree.verifyMultiProof` against
    the tree's root and the corresponding leaf hashes (zero `sorry`, standard axioms only). -/
theorem merkle_verifyMultiProof_complete (cols : Array ByteArray) (idxs : Array Nat)
    (hne : 0 < idxs.size) (hvalid : ∀ k (hk : k < idxs.size), idxs[k]'hk < cols.size) :
    let tree := MerkleTree.build cols
    let mp := tree.openMulti idxs
    let leafHashes := mp.leafIndices.map fun idx =>
      merkleHashLeaf idx (cols.getD idx ByteArray.empty)
    MerkleTree.verifyMultiProof tree.root leafHashes mp = true := by
  dsimp only [MerkleTree.build, MerkleTree.root, MerkleTree.openMulti, MerkleTree.verifyMultiProof]
  let d := if cols.size ≤ 1 then 0 else Nat.log2 (cols.size - 1) + 1
  have hPowGe : cols.size ≤ 2 ^ d := by
    by_cases hle : cols.size ≤ 1
    · simp [d, hle]
    · have hlog : cols.size - 1 < 2 ^ (Nat.log2 (cols.size - 1) + 1) :=
        (Nat.log2_lt (by omega)).mp (Nat.lt_succ_self _)
      have hd : d = Nat.log2 (cols.size - 1) + 1 := if_neg hle
      rw [hd]; omega
  let sorted := sortDedupNat idxs.toList
  have hIdxsNe : idxs.toList ≠ [] := by
    intro hnil
    have : idxs.size = 0 := by rw [← Array.length_toList, hnil]; rfl
    omega
  have hSortedNe : sorted ≠ [] := sortDedupNat_ne_nil idxs.toList hIdxsNe
  have hPair : List.Pairwise (· < ·) sorted := pairwise_sortDedupNat idxs.toList
  have hLtCols : ∀ i ∈ sorted, i < cols.size := by
    intro i hi
    have hmem : i ∈ idxs.toList := mem_sortDedupNat i idxs.toList hi
    rcases List.getElem_of_mem hmem with ⟨k, hk, hkeq⟩
    have hk' : k < idxs.size := by simpa using hk
    have hvk := hvalid k hk'
    have heq : idxs[k]'hk' = i := hkeq
    rw [← heq]
    exact hvk
  have hLtPow : ∀ i ∈ sorted, i < 2 ^ d :=
    fun i hi => Nat.lt_of_lt_of_le (hLtCols i hi) hPowGe
  have hIncOk : isStrictlyIncreasingBounded (2 ^ d) sorted = true :=
    isStrictlyIncreasingBounded_of_pairwise (2 ^ d) sorted hPair hLtPow
  let leaves : Array ByteArray := Array.ofFn (n := 2 ^ d) fun ⟨j, _⟩ =>
    if h : j < cols.size then merkleHashLeaf j (cols[j]'h) else merkleHashLeaf j ByteArray.empty
  have hLen : leaves.size = 2 ^ d := by simp [leaves]
  have hZipEq :
      sorted.zip (sorted.map fun idx => merkleHashLeaf idx (cols.getD idx ByteArray.empty)) =
      sorted.map fun i => (i, leaves.getD i Digest.zero) := by
    have hMap : ∀ l : List Nat, (∀ i ∈ l, i < cols.size) →
        l.zip (l.map fun idx => merkleHashLeaf idx (cols.getD idx ByteArray.empty)) =
        l.map fun i => (i, leaves.getD i Digest.zero) := by
      intro l hl
      induction l with
      | nil => rfl
      | cons x xs ih =>
        have hx : x < cols.size := hl x List.mem_cons_self
        have hxPow : x < 2 ^ d := Nat.lt_of_lt_of_le hx hPowGe
        have hLeafAt : leaves.getD x Digest.zero = merkleHashLeaf x (cols.getD x ByteArray.empty) := by
          simp [leaves, Array.getD, hxPow, hx]
        simp only [List.map_cons, List.zip_cons_cons, hLeafAt]
        congr 1
        exact ih (fun z hz => hl z (List.mem_cons_of_mem x hz))
    exact hMap sorted hLtCols
  have hCond1 : (sorted.toArray.size == 0 || sorted.toArray.size !=
      (sorted.toArray.map fun idx => merkleHashLeaf idx (cols.getD idx ByteArray.empty)).size) = false := by
    simp [hSortedNe]
  rw [hCond1]
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hCond2 : (!isStrictlyIncreasingBounded (2 ^ d) sorted.toArray.toList) = false := by
    simp [hIncOk]
  rw [hCond2]
  simp only [Bool.false_eq_true, ↓reduceIte]
  change (match foldMerkleMulti d
      (sorted.toArray.toList.zip
        (sorted.toArray.map fun idx => merkleHashLeaf idx (cols.getD idx ByteArray.empty)).toList)
      (openMerkleLevelsMulti sorted (buildMerkleLevels d leaves)).toArray.toList with
    | some ([(0, computedRoot)], []) => decide (computedRoot = rootOfMerkleLevels (buildMerkleLevels d leaves))
    | _ => false) = true
  have hMapList :
      (sorted.toArray.map fun idx => merkleHashLeaf idx (cols.getD idx ByteArray.empty)).toList =
      sorted.map fun idx => merkleHashLeaf idx (cols.getD idx ByteArray.empty) := by
    simp
  rw [List.toList_toArray, List.toList_toArray, hMapList, hZipEq]
  rw [foldMerkleMulti_buildLevels d leaves hLen sorted hSortedNe hPair hLtPow]
  exact decide_eq_true rfl

/-! ## 4. Concrete `InputReceipt` MAC (Pluggable `ReceiptVerifier`) -/

/-- Compute the BLAKE2b MAC authenticating `(turnIndex, argsHash, resultHash, signerId)`. -/
def computeReceiptMAC (key : ByteArray) (turnIndex : Nat) (argsHash resultHash : ByteArray)
    (signerId : String) : ByteArray :=
  let signerB := signerId.toUTF8
  let msg := key ++ u64ToLEBytes turnIndex.toUInt64 ++ argsHash ++ resultHash ++
             u64ToLEBytes signerB.size.toUInt64 ++ signerB
  blake2bHash "KVProve/MAC" msg

/-- Hash an external input token array into a 32-byte result digest. -/
def hashExternalInput (externalInput : Array Nat) : ByteArray :=
  blake2bHash "KVProve/Result" (natArrayToBytes externalInput)

/-- Sign an `InputReceipt` with a shared BLAKE2b MAC key. -/
def signReceiptMAC (key : ByteArray) (turnIndex : Nat) (argsHash : ByteArray)
    (signerId : String) (externalInput : Array Nat) : InputReceipt :=
  let rHash := hashExternalInput externalInput
  let sig := computeReceiptMAC key turnIndex argsHash rHash signerId
  { turnIndex := turnIndex
    argsHash := argsHash
    resultHash := rHash
    signerId := signerId
    signature := sig }

/-- Concrete `ReceiptVerifier` checking both the `resultHash` binding to `externalInput`
    and the BLAKE2b MAC signature under `key`. -/
def verifyReceiptMAC (key : ByteArray) : ReceiptVerifier :=
  fun receipt externalInput =>
    let expectedHash := hashExternalInput externalInput
    let expectedSig :=
      computeReceiptMAC key receipt.turnIndex receipt.argsHash expectedHash receipt.signerId
    (receipt.resultHash == expectedHash) && (receipt.signature == expectedSig)

end KVProve
