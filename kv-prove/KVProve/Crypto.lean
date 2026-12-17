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
