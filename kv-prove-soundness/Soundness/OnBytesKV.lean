import Rom.OComp
import KVProve.ZKRS
import Soundness.KVFoldSound

/-!
# Milestone 4c-1 — Incremental KV Seam Byte-Level Codec & `Rom.OComp` Lifting (`Soundness/OnBytesKV.lean`)

Lowers Milestone 4b's structured `KVProve.verifyFoldedKVOpening` soundness guarantee down to
raw serialized `ByteArray` wire streams executed inside FlashProve's `Rom.OComp` Random Oracle
Model monad:

1. **Canonical Little-Endian Binary Codecs (`ByteArray × Nat → Option (α × Nat)`):**
   - Primitives: `UInt64`, `Nat` (64-bit wire length/index), `OnBytes.F`, `OnBytes.E`,
     32-byte `Digest`, length-prefixed `ByteArray`, length-prefixed `Array α`.
   - Merkle & Incremental KV Seam: `MerklePath`, `MerkleMultiProof`, `KVLayout`,
     `BlindingBudget`, `KVBlockCommitment`, `SessionState`, `FoldedColOpening`,
     `FoldedKVOpeningProof`, `ZKRSColOpening`, `ZKRSFoldedKVOpeningProof`.
   - Injective prefix-suffix and standalone `decode_encode` roundtrip theorems for every codec
     (zero unproved obligations, standard axioms only).
2. **`Rom.OComp` Random Oracle Model Lifting:**
   - Lifts BLAKE2b transcript absorption, Fiat–Shamir challenge squeezing, Merkle leaf/node
     hashing, `SessionState` transcript sealing, and `verifyFoldedKVOpening` into FlashProve's
     `Rom.OComp kvRomSpec` monad.
   - Proves `verifyFoldedKVOpeningOptROM_eq_structured` and `verifyFoldedKVOpeningROM_eq_structured`:
     instantiating the ROM oracle with `KVProve.blake2bHash` (`Fmt.blake2bF` = `Fmt.blake2b`)
     produces the exact same result as decoding raw bytes and running `KVProve.verifyFoldedKVOpening`.
   - Proves `kvFoldBytes_sound` and `kvFoldBytes_sound_probBound`: composing byte-level decoding,
     ROM equivalence, and Milestone 4b's `kvFold_sound` / `kvFold_sound_probBound`.
-/

namespace KVProve.Soundness.OnBytesKV

open OnBytes
open KVProve
open KVProve.Soundness

/-! ## Section 1: Low-Level `ByteArray` & Little-Endian `UInt64` Helpers -/

private theorem byteArray_ext_data {a b : ByteArray} (h : a.data = b.data) : a = b := by
  cases a; cases b; cases h; rfl

private theorem byteArray_append_assoc (a b c : ByteArray) :
    (a ++ b) ++ c = a ++ (b ++ c) := by
  apply byteArray_ext_data
  simp [ByteArray.data_append, Array.append_assoc]

private theorem byteArray_empty_append (a : ByteArray) :
    ByteArray.empty ++ a = a := by
  apply byteArray_ext_data
  simp [ByteArray.data_append, ByteArray.empty, ByteArray.emptyWithCapacity]
  rfl

private theorem byteArray_append_empty (a : ByteArray) :
    a ++ ByteArray.empty = a := by
  apply byteArray_ext_data
  simp [ByteArray.data_append, ByteArray.empty, ByteArray.emptyWithCapacity]
  rfl

private theorem byteArray_size_append (a b : ByteArray) :
    (a ++ b).size = a.size + b.size :=
  ByteArray.size_append

private theorem byteArray_get_append_left {a b : ByteArray} {i : Nat}
    (hi : i < a.size) (h : i < (a ++ b).size) :
    (a ++ b).get i h = a.get i hi := by
  change (a ++ b).data[i] = a.data[i]
  have hi' : i < a.data.size := by rwa [ByteArray.size_data]
  simp only [ByteArray.data_append, Array.getElem_append_left hi']
  rfl

private theorem byteArray_get_append_right {a b : ByteArray} {i : Nat}
    (hi : i < b.size) (h : a.size + i < (a ++ b).size) :
    (a ++ b).get (a.size + i) h = b.get i hi := by
  change (a ++ b).data[a.size + i] = b.data[i]
  have hge : a.data.size ≤ a.size + i := by rw [ByteArray.size_data]; omega
  simp only [ByteArray.data_append, Array.getElem_append_right hge]
  have hsub : a.size + i - a.data.size = i := by rw [ByteArray.size_data]; omega
  simp only [hsub]
  rfl

private theorem byteArray_ext {a b : ByteArray}
    (hsz : a.size = b.size)
    (hget : ∀ (i : Nat) (ha : i < a.size) (hb : i < b.size), a.get i ha = b.get i hb) :
    a = b := by
  cases a with | mk da =>
  cases b with | mk db =>
  congr 1
  apply Array.ext
  · exact hsz
  · intro i ha hb
    exact hget i ha hb

private theorem byteArray_extract_append_mid (pfx mid rest : ByteArray) :
    (pfx ++ mid ++ rest).extract pfx.size (pfx.size + mid.size) = mid := by
  have hsz : ((pfx ++ mid ++ rest).extract pfx.size (pfx.size + mid.size)).size = mid.size := by
    rw [ByteArray.size_extract]
    have hle : pfx.size + mid.size ≤ (pfx ++ mid ++ rest).size := by
      simp [ByteArray.size_append]
    rw [Nat.min_eq_left hle]
    omega
  apply byteArray_ext hsz
  intro i ha hb
  change ((pfx ++ mid ++ rest).extract pfx.size (pfx.size + mid.size))[i] = mid.get i hb
  rw [ByteArray.getElem_extract]
  have h1 : pfx.size + i < (pfx ++ mid).size := by
    rw [byteArray_size_append]; omega
  have h2 : pfx.size + i < (pfx ++ mid ++ rest).size := by
    rw [byteArray_size_append]; omega
  change (pfx ++ mid ++ rest).get (pfx.size + i) h2 = mid.get i hb
  rw [byteArray_get_append_left h1 h2]
  exact byteArray_get_append_right hb h1

private theorem u64_le_roundtrip_bitvec (w : UInt64) :
    let b0 : UInt64 := (w &&& 0xFF).toUInt8.toUInt64
    let b1 : UInt64 := ((w >>> 8) &&& 0xFF).toUInt8.toUInt64
    let b2 : UInt64 := ((w >>> 16) &&& 0xFF).toUInt8.toUInt64
    let b3 : UInt64 := ((w >>> 24) &&& 0xFF).toUInt8.toUInt64
    let b4 : UInt64 := ((w >>> 32) &&& 0xFF).toUInt8.toUInt64
    let b5 : UInt64 := ((w >>> 40) &&& 0xFF).toUInt8.toUInt64
    let b6 : UInt64 := ((w >>> 48) &&& 0xFF).toUInt8.toUInt64
    let b7 : UInt64 := ((w >>> 56) &&& 0xFF).toUInt8.toUInt64
    b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24) |||
    (b4 <<< 32) ||| (b5 <<< 40) ||| (b6 <<< 48) ||| (b7 <<< 56) = w := by
  dsimp only
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hbyte (k : UInt64) (j : Nat) (hj : j < 64) :
      (((w >>> k) &&& 0xFF).toUInt8.toUInt64).toBitVec.getLsbD j =
        (decide (j < 8) && w.toBitVec.getLsbD ((k.toBitVec % 64).toNat + j)) := by
    simp only [UInt8.toBitVec_toUInt64, UInt64.toBitVec_toUInt8, UInt64.toBitVec_and,
               UInt64.toBitVec_shiftRight, BitVec.getLsbD_setWidth, BitVec.getLsbD_and,
               UInt64.toBitVec_ofNat]
    have hush : (w.toBitVec >>> (k.toBitVec % 64)).getLsbD j =
        w.toBitVec.getLsbD ((k.toBitVec % 64).toNat + j) := by
      rw [BitVec.ushiftRight_eq']
      exact BitVec.getLsbD_ushiftRight w.toBitVec (k.toBitVec % 64).toNat j
    rw [hush]
    by_cases hj8 : j < 8
    · have hff : (255#64).getLsbD j = true := by
        have : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 := by omega
        rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
      simp [hj, hj8, hff]
    · simp [hj8]
  have h0 : ((w &&& 0xFF).toUInt8.toUInt64).toBitVec.getLsbD i =
      (decide (i < 8) && w.toBitVec.getLsbD i) := by
    have := hbyte 0 i hi
    simpa [show w >>> (0 : UInt64) = w by apply UInt64.eq_of_toBitVec_eq; simp] using this
  have hsh (x : UInt64) (s : UInt64) :
      (x <<< s).toBitVec.getLsbD i =
        (decide (i < 64) && !decide (i < (s.toBitVec % 64).toNat) &&
          x.toBitVec.getLsbD (i - (s.toBitVec % 64).toNat)) := by
    rw [UInt64.toBitVec_shiftLeft, BitVec.shiftLeft_eq', BitVec.getLsbD_shiftLeft]
  simp only [UInt64.toBitVec_or, BitVec.getLsbD_or, hsh, hi, decide_true, Bool.true_and]
  rw [h0]
  have hm8 : ((8 : UInt64).toBitVec % 64).toNat = 8 := by decide
  have hm16 : ((16 : UInt64).toBitVec % 64).toNat = 16 := by decide
  have hm24 : ((24 : UInt64).toBitVec % 64).toNat = 24 := by decide
  have hm32 : ((32 : UInt64).toBitVec % 64).toNat = 32 := by decide
  have hm40 : ((40 : UInt64).toBitVec % 64).toNat = 40 := by decide
  have hm48 : ((48 : UInt64).toBitVec % 64).toNat = 48 := by decide
  have hm56 : ((56 : UInt64).toBitVec % 64).toNat = 56 := by decide
  rw [hm8, hm16, hm24, hm32, hm40, hm48, hm56]
  by_cases h8 : i < 8
  · simp [h8, show i < 16 by omega, show i < 24 by omega, show i < 32 by omega,
          show i < 40 by omega, show i < 48 by omega, show i < 56 by omega]
  · rw [hbyte 8 (i - 8) (by omega), hm8]
    by_cases h16 : i < 16
    · simp [h8, h16, show i - 8 < 8 by omega, show i < 24 by omega, show i < 32 by omega,
            show i < 40 by omega, show i < 48 by omega, show i < 56 by omega,
            show 8 + (i - 8) = i by omega]
    · rw [hbyte 16 (i - 16) (by omega), hm16]
      by_cases h24 : i < 24
      · simp [h8, h16, h24, show ¬(i - 8 < 8) by omega, show i - 16 < 8 by omega,
              show i < 32 by omega, show i < 40 by omega, show i < 48 by omega, show i < 56 by omega,
              show 16 + (i - 16) = i by omega]
      · rw [hbyte 24 (i - 24) (by omega), hm24]
        by_cases h32 : i < 32
        · simp [h8, h16, h24, h32, show ¬(i - 8 < 8) by omega, show ¬(i - 16 < 8) by omega,
                show i - 24 < 8 by omega, show i < 40 by omega, show i < 48 by omega,
                show i < 56 by omega, show 24 + (i - 24) = i by omega]
        · rw [hbyte 32 (i - 32) (by omega), hm32]
          by_cases h40 : i < 40
          · simp [h8, h16, h24, h32, h40, show ¬(i - 8 < 8) by omega, show ¬(i - 16 < 8) by omega,
                  show ¬(i - 24 < 8) by omega, show i - 32 < 8 by omega, show i < 48 by omega,
                  show i < 56 by omega, show 32 + (i - 32) = i by omega]
          · rw [hbyte 40 (i - 40) (by omega), hm40]
            by_cases h48 : i < 48
            · simp [h8, h16, h24, h32, h40, h48, show ¬(i - 8 < 8) by omega,
                    show ¬(i - 16 < 8) by omega, show ¬(i - 24 < 8) by omega,
                    show ¬(i - 32 < 8) by omega, show i - 40 < 8 by omega, show i < 56 by omega,
                    show 40 + (i - 40) = i by omega]
            · rw [hbyte 48 (i - 48) (by omega), hm48]
              by_cases h56 : i < 56
              · simp [h8, h16, h24, h32, h40, h48, h56, show ¬(i - 8 < 8) by omega,
                      show ¬(i - 16 < 8) by omega, show ¬(i - 24 < 8) by omega,
                      show ¬(i - 32 < 8) by omega, show ¬(i - 40 < 8) by omega,
                      show i - 48 < 8 by omega, show 48 + (i - 48) = i by omega]
              · rw [hbyte 56 (i - 56) (by omega), hm56]
                simp [h8, h16, h24, h32, h40, h48, h56, show ¬(i - 8 < 8) by omega,
                      show ¬(i - 16 < 8) by omega, show ¬(i - 24 < 8) by omega,
                      show ¬(i - 32 < 8) by omega, show ¬(i - 40 < 8) by omega,
                      show ¬(i - 48 < 8) by omega, show i - 56 < 8 by omega,
                      show 56 + (i - 56) = i by omega]

/-! ## Section 2: Primitive Canonical Little-Endian Codecs -/

/-- Canonical 8-byte little-endian `UInt64` encoder. -/
def encodeU64 (w : UInt64) : ByteArray :=
  KVProve.u64ToLEBytes w

/-- Canonical total 8-byte little-endian `UInt64` parser. -/
def decodeU64 (b : ByteArray) (off : Nat) : Option (UInt64 × Nat) :=
  if off + 8 ≤ b.size then
    some (KVProve.leBytesToU64 b off, off + 8)
  else
    none

theorem encodeU64_size (w : UInt64) : (encodeU64 w).size = 8 := by
  rfl

theorem decodeU64_encodeU64_append (w : UInt64) (pfx rest : ByteArray) :
    decodeU64 (pfx ++ encodeU64 w ++ rest) pfx.size = some (w, pfx.size + 8) := by
  unfold decodeU64
  have hle : pfx.size + 8 ≤ (pfx ++ encodeU64 w ++ rest).size := by
    simp [ByteArray.size_append, encodeU64_size]
  rw [if_pos hle]
  congr 1
  apply Prod.ext
  · unfold KVProve.leBytesToU64
    have hbyte : ∀ (k : Nat) (hk : k < 8),
        (if h : pfx.size + k < (pfx ++ encodeU64 w ++ rest).size then
          ((pfx ++ encodeU64 w ++ rest).get (pfx.size + k) h).toUInt64
        else 0) = ((encodeU64 w).get k (by rw [encodeU64_size]; exact hk)).toUInt64 := by
      intro k hk
      have h1 : pfx.size + k < (pfx ++ encodeU64 w).size := by
        rw [byteArray_size_append, encodeU64_size]; omega
      have h2 : pfx.size + k < (pfx ++ encodeU64 w ++ rest).size := by
        rw [byteArray_size_append]; omega
      rw [dif_pos h2, byteArray_get_append_left h1 h2,
          byteArray_get_append_right (by rw [encodeU64_size]; exact hk) h1]
    simp only [hbyte 0 (by decide), hbyte 1 (by decide), hbyte 2 (by decide), hbyte 3 (by decide),
               hbyte 4 (by decide), hbyte 5 (by decide), hbyte 6 (by decide), hbyte 7 (by decide)]
    exact u64_le_roundtrip_bitvec w
  · rfl

theorem decodeU64_encodeU64 (w : UInt64) :
    decodeU64 (encodeU64 w) 0 = some (w, (encodeU64 w).size) := by
  have h := decodeU64_encodeU64_append w ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty, encodeU64_size] using h

/-- Canonical 8-byte little-endian `Nat` encoder (for wire values `< 2^64`). -/
def encodeNat (n : Nat) : ByteArray :=
  encodeU64 n.toUInt64

/-- Canonical total 8-byte little-endian `Nat` parser. -/
def decodeNat (b : ByteArray) (off : Nat) : Option (Nat × Nat) :=
  match decodeU64 b off with
  | none => none
  | some (w, off') => some (w.toNat, off')

theorem encodeNat_size (n : Nat) : (encodeNat n).size = 8 := rfl

theorem decodeNat_encodeNat_append (n : Nat) (hn : n < UInt64.size) (pfx rest : ByteArray) :
    decodeNat (pfx ++ encodeNat n ++ rest) pfx.size = some (n, pfx.size + 8) := by
  unfold decodeNat encodeNat
  rw [decodeU64_encodeU64_append]
  have hto : n.toUInt64.toNat = n := by
    rw [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt hn]
  simp [hto]

theorem decodeNat_encodeNat (n : Nat) (hn : n < UInt64.size) :
    decodeNat (encodeNat n) 0 = some (n, (encodeNat n).size) := by
  have h := decodeNat_encodeNat_append n hn ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty, encodeNat_size] using h

/-- Canonical 8-byte little-endian Goldilocks base field `OnBytes.F` encoder. -/
def encodeF (x : OnBytes.F) : ByteArray :=
  encodeU64 x

/-- Canonical total 8-byte little-endian `OnBytes.F` parser. -/
def decodeF (b : ByteArray) (off : Nat) : Option (OnBytes.F × Nat) :=
  decodeU64 b off

theorem encodeF_size (x : OnBytes.F) : (encodeF x).size = 8 := rfl

theorem decodeF_encodeF_append (x : OnBytes.F) (pfx rest : ByteArray) :
    decodeF (pfx ++ encodeF x ++ rest) pfx.size = some (x, pfx.size + 8) :=
  decodeU64_encodeU64_append x pfx rest

theorem decodeF_encodeF (x : OnBytes.F) :
    decodeF (encodeF x) 0 = some (x, (encodeF x).size) :=
  decodeU64_encodeU64 x

/-- Canonical 24-byte little-endian cubic extension `OnBytes.E` encoder (`c0 || c1 || c2`). -/
def encodeE (x : OnBytes.E) : ByteArray :=
  encodeF x.c0 ++ encodeF x.c1 ++ encodeF x.c2

/-- Canonical total 24-byte little-endian `OnBytes.E` parser. -/
def decodeE (b : ByteArray) (off : Nat) : Option (OnBytes.E × Nat) := do
  let (c0, off1) ← decodeF b off
  let (c1, off2) ← decodeF b off1
  let (c2, off3) ← decodeF b off2
  pure (E.mk3 c0 c1 c2, off3)

theorem encodeE_eq_eToBytes (x : OnBytes.E) : encodeE x = KVProve.eToBytes x := rfl

theorem encodeE_size (x : OnBytes.E) : (encodeE x).size = 24 := by
  simp [encodeE, ByteArray.size_append, encodeF_size]

theorem decodeE_encodeE_append (x : OnBytes.E) (pfx rest : ByteArray) :
    decodeE (pfx ++ encodeE x ++ rest) pfx.size = some (x, pfx.size + 24) := by
  unfold decodeE encodeE
  have h1 : pfx ++ (encodeF x.c0 ++ encodeF x.c1 ++ encodeF x.c2) ++ rest =
      pfx ++ encodeF x.c0 ++ (encodeF x.c1 ++ encodeF x.c2 ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [h1, decodeF_encodeF_append]
  have h2 : pfx ++ encodeF x.c0 ++ (encodeF x.c1 ++ encodeF x.c2 ++ rest) =
      (pfx ++ encodeF x.c0) ++ encodeF x.c1 ++ (encodeF x.c2 ++ rest) := by
    simp only [byteArray_append_assoc]
  have hsz1 : (pfx ++ encodeF x.c0).size = pfx.size + 8 := by
    rw [byteArray_size_append, encodeF_size]
  simp only [Option.bind_eq_bind, Option.bind_some]
  rw [h2, ← hsz1, decodeF_encodeF_append]
  have h3 : (pfx ++ encodeF x.c0) ++ encodeF x.c1 ++ (encodeF x.c2 ++ rest) =
      (pfx ++ encodeF x.c0 ++ encodeF x.c1) ++ encodeF x.c2 ++ rest := by
    simp only [byteArray_append_assoc]
  have hsz2 : (pfx ++ encodeF x.c0 ++ encodeF x.c1).size = (pfx ++ encodeF x.c0).size + 8 := by
    rw [byteArray_size_append, encodeF_size]
  simp only [Option.bind_some]
  rw [h3, ← hsz2, decodeF_encodeF_append]
  cases x
  simp [E.mk3, hsz2, hsz1, Nat.add_assoc]

theorem decodeE_encodeE (x : OnBytes.E) :
    decodeE (encodeE x) 0 = some (x, (encodeE x).size) := by
  have h := decodeE_encodeE_append x ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty, encodeE_size] using h

/-- Canonical fixed 32-byte `Digest` encoder. -/
def encodeDigest (d : KVProve.Digest) : ByteArray := d

/-- Canonical total fixed 32-byte `Digest` parser. -/
def decodeDigest (b : ByteArray) (off : Nat) : Option (KVProve.Digest × Nat) :=
  if off + 32 ≤ b.size then
    some (b.extract off (off + 32), off + 32)
  else
    none

theorem decodeDigest_encodeDigest_append (d : KVProve.Digest) (hd : d.size = 32)
    (pfx rest : ByteArray) :
    decodeDigest (pfx ++ encodeDigest d ++ rest) pfx.size = some (d, pfx.size + 32) := by
  unfold decodeDigest encodeDigest
  have hle : pfx.size + 32 ≤ (pfx ++ d ++ rest).size := by
    simp [ByteArray.size_append, hd]
  rw [if_pos hle, ← hd, byteArray_extract_append_mid, hd]

theorem decodeDigest_encodeDigest (d : KVProve.Digest) (hd : d.size = 32) :
    decodeDigest (encodeDigest d) 0 = some (d, (encodeDigest d).size) := by
  have h := decodeDigest_encodeDigest_append d hd ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty, encodeDigest, hd] using h

/-- Canonical length-prefixed `ByteArray` encoder (`u64 len || raw bytes`). -/
def encodeByteArray (bs : ByteArray) : ByteArray :=
  encodeNat bs.size ++ bs

/-- Canonical total length-prefixed `ByteArray` parser. -/
def decodeByteArray (b : ByteArray) (off : Nat) : Option (ByteArray × Nat) := do
  let (len, off1) ← decodeNat b off
  if off1 + len ≤ b.size then
    pure (b.extract off1 (off1 + len), off1 + len)
  else
    none

theorem encodeByteArray_size (bs : ByteArray) :
    (encodeByteArray bs).size = 8 + bs.size := by
  simp [encodeByteArray, ByteArray.size_append, encodeNat_size]

theorem decodeByteArray_encodeByteArray_append (bs : ByteArray) (hbs : bs.size < UInt64.size)
    (pfx rest : ByteArray) :
    decodeByteArray (pfx ++ encodeByteArray bs ++ rest) pfx.size =
      some (bs, pfx.size + (encodeByteArray bs).size) := by
  unfold decodeByteArray encodeByteArray
  have h1 : pfx ++ (encodeNat bs.size ++ bs) ++ rest =
      pfx ++ encodeNat bs.size ++ (bs ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [h1, decodeNat_encodeNat_append bs.size hbs]
  simp only [Option.bind_eq_bind, Option.bind_some]
  have h2 : pfx ++ encodeNat bs.size ++ (bs ++ rest) =
      (pfx ++ encodeNat bs.size) ++ bs ++ rest := by
    simp only [byteArray_append_assoc]
  have hsz : (pfx ++ encodeNat bs.size).size = pfx.size + 8 := by
    rw [byteArray_size_append, encodeNat_size]
  have hle : pfx.size + 8 + bs.size ≤ (pfx ++ encodeNat bs.size ++ (bs ++ rest)).size := by
    simp [ByteArray.size_append, encodeNat_size]
  rw [if_pos hle, h2, ← hsz, byteArray_extract_append_mid, hsz]
  simp [ByteArray.size_append, encodeNat_size, Nat.add_assoc]

theorem decodeByteArray_encodeByteArray (bs : ByteArray) (hbs : bs.size < UInt64.size) :
    decodeByteArray (encodeByteArray bs) 0 = some (bs, (encodeByteArray bs).size) := by
  have h := decodeByteArray_encodeByteArray_append bs hbs ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Encode a list of elements by concatenation. -/
def encodeListBody {α : Type} (enc : α → ByteArray) : List α → ByteArray
  | [] => ByteArray.empty
  | x :: xs => enc x ++ encodeListBody enc xs

/-- Decode `n` sequential elements into a list. -/
def decodeListBody {α : Type} (dec : ByteArray → Nat → Option (α × Nat)) :
    Nat → ByteArray → Nat → Option (List α × Nat)
  | 0, _, off => some ([], off)
  | n + 1, b, off => do
    let (x, off1) ← dec b off
    let (xs, off2) ← decodeListBody dec n b off1
    pure (x :: xs, off2)

theorem decodeListBody_encodeListBody_append {α : Type}
    (enc : α → ByteArray) (dec : ByteArray → Nat → Option (α × Nat))
    (P : α → Prop)
    (hElem : ∀ x, P x → ∀ pfx rest,
      dec (pfx ++ enc x ++ rest) pfx.size = some (x, pfx.size + (enc x).size)) :
    ∀ (xs : List α), (∀ x ∈ xs, P x) → ∀ (pfx rest : ByteArray),
      decodeListBody dec xs.length (pfx ++ encodeListBody enc xs ++ rest) pfx.size =
        some (xs, pfx.size + (encodeListBody enc xs).size)
  | [], _, pfx, rest => by
    simp [decodeListBody, encodeListBody, ByteArray.size_empty]
  | x :: xs, hP, pfx, rest => by
    have hx : P x := hP x (List.mem_cons_self ..)
    have hxs : ∀ y ∈ xs, P y := fun y hy => hP y (List.mem_cons_of_mem _ hy)
    simp only [List.length_cons, decodeListBody, encodeListBody]
    have h1 : pfx ++ (enc x ++ encodeListBody enc xs) ++ rest =
        pfx ++ enc x ++ (encodeListBody enc xs ++ rest) := by
      simp only [byteArray_append_assoc]
    rw [h1, hElem x hx pfx (encodeListBody enc xs ++ rest)]
    simp only [Option.bind_eq_bind, Option.bind_some]
    have h2 : pfx ++ enc x ++ (encodeListBody enc xs ++ rest) =
        (pfx ++ enc x) ++ encodeListBody enc xs ++ rest := by
      simp only [byteArray_append_assoc]
    have hsz : (pfx ++ enc x).size = pfx.size + (enc x).size := byteArray_size_append _ _
    rw [h2, ← hsz, decodeListBody_encodeListBody_append enc dec P hElem xs hxs (pfx ++ enc x) rest]
    simp [hsz, Nat.add_assoc]

/-- Canonical length-prefixed `Array α` encoder (`u64 len || elem_0 || ... || elem_{len-1}`). -/
def encodeArray {α : Type} (enc : α → ByteArray) (xs : Array α) : ByteArray :=
  encodeNat xs.size ++ encodeListBody enc xs.toList

/-- Canonical total length-prefixed `Array α` parser. -/
def decodeArray {α : Type} (dec : ByteArray → Nat → Option (α × Nat))
    (b : ByteArray) (off : Nat) : Option (Array α × Nat) := do
  let (len, off1) ← decodeNat b off
  let (xs, off2) ← decodeListBody dec len b off1
  pure (xs.toArray, off2)

theorem decodeArray_encodeArray_append {α : Type}
    (enc : α → ByteArray) (dec : ByteArray → Nat → Option (α × Nat))
    (P : α → Prop)
    (hElem : ∀ x, P x → ∀ pfx rest,
      dec (pfx ++ enc x ++ rest) pfx.size = some (x, pfx.size + (enc x).size))
    (xs : Array α) (hsz : xs.size < UInt64.size) (hP : ∀ x ∈ xs.toList, P x)
    (pfx rest : ByteArray) :
    decodeArray dec (pfx ++ encodeArray enc xs ++ rest) pfx.size =
      some (xs, pfx.size + (encodeArray enc xs).size) := by
  unfold decodeArray encodeArray
  have h1 : pfx ++ (encodeNat xs.size ++ encodeListBody enc xs.toList) ++ rest =
      pfx ++ encodeNat xs.size ++ (encodeListBody enc xs.toList ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [h1, decodeNat_encodeNat_append xs.size hsz]
  simp only [Option.bind_eq_bind, Option.bind_some]
  have h2 : pfx ++ encodeNat xs.size ++ (encodeListBody enc xs.toList ++ rest) =
      (pfx ++ encodeNat xs.size) ++ encodeListBody enc xs.toList ++ rest := by
    simp only [byteArray_append_assoc]
  have hsz1 : (pfx ++ encodeNat xs.size).size = pfx.size + 8 := by
    rw [byteArray_size_append, encodeNat_size]
  have hlen : xs.size = xs.toList.length := by simp
  rw [h2, ← hsz1]
  have hbody := decodeListBody_encodeListBody_append enc dec P hElem xs.toList hP
    (pfx ++ encodeNat xs.size) rest
  rw [← hlen] at hbody
  rw [hbody]
  simp [hsz1, encodeNat_size, Nat.add_assoc]

theorem decodeArray_encodeArray {α : Type}
    (enc : α → ByteArray) (dec : ByteArray → Nat → Option (α × Nat))
    (P : α → Prop)
    (hElem : ∀ x, P x → ∀ pfx rest,
      dec (pfx ++ enc x ++ rest) pfx.size = some (x, pfx.size + (enc x).size))
    (xs : Array α) (hsz : xs.size < UInt64.size) (hP : ∀ x ∈ xs.toList, P x) :
    decodeArray dec (encodeArray enc xs) 0 = some (xs, (encodeArray enc xs).size) := by
  have h := decodeArray_encodeArray_append enc dec P hElem xs hsz hP ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-! ## Section 3: Merkle & Incremental KV Seam Canonical Codecs -/

/-- Wire-size well-formedness for `MerklePath`. -/
def WellSizedMerklePath (p : KVProve.MerklePath) : Prop :=
  p.index < UInt64.size ∧
  p.siblings.size < UInt64.size ∧
  ∀ s ∈ p.siblings.toList, s.size < UInt64.size

def encodeMerklePath (p : KVProve.MerklePath) : ByteArray :=
  encodeNat p.index ++ encodeArray encodeByteArray p.siblings

def decodeMerklePath (b : ByteArray) (off : Nat) : Option (KVProve.MerklePath × Nat) := do
  let (index, off1) ← decodeNat b off
  let (siblings, off2) ← decodeArray decodeByteArray b off1
  pure ({ index := index, siblings := siblings }, off2)

theorem decodeMerklePath_encodeMerklePath_append (p : KVProve.MerklePath)
    (hp : WellSizedMerklePath p) (pfx rest : ByteArray) :
    decodeMerklePath (pfx ++ encodeMerklePath p ++ rest) pfx.size =
      some (p, pfx.size + (encodeMerklePath p).size) := by
  rcases hp with ⟨hIdx, hSz, hSibs⟩
  unfold decodeMerklePath encodeMerklePath
  have h1 : pfx ++ (encodeNat p.index ++ encodeArray encodeByteArray p.siblings) ++ rest =
      pfx ++ encodeNat p.index ++ (encodeArray encodeByteArray p.siblings ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [h1, decodeNat_encodeNat_append p.index hIdx]
  simp only [Option.bind_eq_bind, Option.bind_some]
  have h2 : pfx ++ encodeNat p.index ++ (encodeArray encodeByteArray p.siblings ++ rest) =
      (pfx ++ encodeNat p.index) ++ encodeArray encodeByteArray p.siblings ++ rest := by
    simp only [byteArray_append_assoc]
  have hsz1 : (pfx ++ encodeNat p.index).size = pfx.size + 8 := by
    rw [byteArray_size_append, encodeNat_size]
  rw [h2, ← hsz1,
      decodeArray_encodeArray_append encodeByteArray decodeByteArray
        (fun s => s.size < UInt64.size) (fun s hs => decodeByteArray_encodeByteArray_append s hs)
        p.siblings hSz hSibs]
  cases p
  simp [hsz1, encodeNat_size, Nat.add_assoc]

theorem decodeMerklePath_encodeMerklePath (p : KVProve.MerklePath) (hp : WellSizedMerklePath p) :
    decodeMerklePath (encodeMerklePath p) 0 = some (p, (encodeMerklePath p).size) := by
  have h := decodeMerklePath_encodeMerklePath_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Wire-size well-formedness for `MerkleMultiProof`. -/
def WellSizedMerkleMultiProof (p : KVProve.MerkleMultiProof) : Prop :=
  p.depth < UInt64.size ∧
  p.leafIndices.size < UInt64.size ∧
  (∀ idx ∈ p.leafIndices.toList, idx < UInt64.size) ∧
  p.siblings.size < UInt64.size ∧
  (∀ s ∈ p.siblings.toList, s.size = 32)

def encodeMerkleMultiProof (p : KVProve.MerkleMultiProof) : ByteArray :=
  encodeNat p.depth ++
  encodeArray encodeNat p.leafIndices ++
  encodeArray encodeDigest p.siblings

def decodeMerkleMultiProof (b : ByteArray) (off : Nat) : Option (KVProve.MerkleMultiProof × Nat) := do
  let (depth, off1) ← decodeNat b off
  let (leafIndices, off2) ← decodeArray decodeNat b off1
  let (siblings, off3) ← decodeArray decodeDigest b off2
  pure ({ depth := depth, leafIndices := leafIndices, siblings := siblings }, off3)

theorem decodeMerkleMultiProof_encodeMerkleMultiProof_append (p : KVProve.MerkleMultiProof)
    (hp : WellSizedMerkleMultiProof p) (pfx rest : ByteArray) :
    decodeMerkleMultiProof (pfx ++ encodeMerkleMultiProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeMerkleMultiProof p).size) := by
  rcases hp with ⟨hD, hISz, hI, hSSz, hS⟩
  unfold decodeMerkleMultiProof encodeMerkleMultiProof
  have h1 : pfx ++ (encodeNat p.depth ++ encodeArray encodeNat p.leafIndices ++
      encodeArray encodeDigest p.siblings) ++ rest =
      pfx ++ encodeNat p.depth ++
      (encodeArray encodeNat p.leafIndices ++ encodeArray encodeDigest p.siblings ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [h1, decodeNat_encodeNat_append p.depth hD]
  simp only [Option.bind_eq_bind, Option.bind_some]
  have h2 : pfx ++ encodeNat p.depth ++
      (encodeArray encodeNat p.leafIndices ++ encodeArray encodeDigest p.siblings ++ rest) =
      (pfx ++ encodeNat p.depth) ++ encodeArray encodeNat p.leafIndices ++
      (encodeArray encodeDigest p.siblings ++ rest) := by
    simp only [byteArray_append_assoc]
  have hsz1 : (pfx ++ encodeNat p.depth).size = pfx.size + 8 := by
    rw [byteArray_size_append, encodeNat_size]
  rw [h2, ← hsz1,
      decodeArray_encodeArray_append encodeNat decodeNat
        (fun n => n < UInt64.size) (fun n hn => decodeNat_encodeNat_append n hn)
        p.leafIndices hISz hI]
  simp only [Option.bind_some]
  have h3 : (pfx ++ encodeNat p.depth) ++ encodeArray encodeNat p.leafIndices ++
      (encodeArray encodeDigest p.siblings ++ rest) =
      (pfx ++ encodeNat p.depth ++ encodeArray encodeNat p.leafIndices) ++
      encodeArray encodeDigest p.siblings ++ rest := by
    simp only [byteArray_append_assoc]
  have hsz2 : (pfx ++ encodeNat p.depth ++ encodeArray encodeNat p.leafIndices).size =
      (pfx ++ encodeNat p.depth).size + (encodeArray encodeNat p.leafIndices).size := by
    rw [byteArray_size_append]
  rw [h3, ← hsz2,
      decodeArray_encodeArray_append encodeDigest decodeDigest
        (fun d => d.size = 32)
        (fun d hd pfx rest => by simpa [encodeDigest, hd] using decodeDigest_encodeDigest_append d hd pfx rest)
        p.siblings hSSz hS]
  cases p
  simp [hsz2, hsz1, encodeNat_size, Nat.add_assoc]

theorem decodeMerkleMultiProof_encodeMerkleMultiProof (p : KVProve.MerkleMultiProof)
    (hp : WellSizedMerkleMultiProof p) :
    decodeMerkleMultiProof (encodeMerkleMultiProof p) 0 =
      some (p, (encodeMerkleMultiProof p).size) := by
  have h := decodeMerkleMultiProof_encodeMerkleMultiProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Wire-size well-formedness for `KVLayout`. -/
def WellSizedKVLayout : KVProve.KVLayout → Prop
  | .perTurn => True
  | .paged pageSize => pageSize < UInt64.size

def encodeKVLayout : KVProve.KVLayout → ByteArray
  | .perTurn => ByteArray.mk #[0]
  | .paged pageSize => ByteArray.mk #[1] ++ encodeNat pageSize

def decodeKVLayout (b : ByteArray) (off : Nat) : Option (KVProve.KVLayout × Nat) :=
  if h : off < b.size then
    let tag := b.get off h
    if tag == 0 then
      some (.perTurn, off + 1)
    else if tag == 1 then
      match decodeNat b (off + 1) with
      | none => none
      | some (ps, off') => some (.paged ps, off')
    else
      none
  else
    none

theorem decodeKVLayout_encodeKVLayout_append (l : KVProve.KVLayout) (hl : WellSizedKVLayout l)
    (pfx rest : ByteArray) :
    decodeKVLayout (pfx ++ encodeKVLayout l ++ rest) pfx.size =
      some (l, pfx.size + (encodeKVLayout l).size) := by
  cases l with
  | perTurn =>
    unfold decodeKVLayout encodeKVLayout
    have h1 : pfx.size < (pfx ++ ByteArray.mk #[0]).size := by
      rw [byteArray_size_append]; change pfx.size < pfx.size + 1; omega
    have h2 : pfx.size < (pfx ++ ByteArray.mk #[0] ++ rest).size := by
      rw [byteArray_size_append]; omega
    rw [dif_pos h2, byteArray_get_append_left h1 h2]
    have hget : (pfx ++ ByteArray.mk #[0]).get pfx.size h1 = 0 := by
      have h0 := byteArray_get_append_right (a := pfx) (b := ByteArray.mk #[0]) (i := 0)
        (by decide) (by simpa using h1)
      simpa using h0
    rw [hget]
    rfl
  | paged ps =>
    unfold decodeKVLayout encodeKVLayout
    have h1 : pfx.size < (pfx ++ ByteArray.mk #[1]).size := by
      rw [byteArray_size_append]; change pfx.size < pfx.size + 1; omega
    have hrew : pfx ++ (ByteArray.mk #[1] ++ encodeNat ps) ++ rest =
        (pfx ++ ByteArray.mk #[1]) ++ encodeNat ps ++ rest := by
      simp only [byteArray_append_assoc]
    have h2 : pfx.size < (pfx ++ (ByteArray.mk #[1] ++ encodeNat ps) ++ rest).size := by
      rw [hrew, byteArray_size_append, byteArray_size_append]; omega
    rw [dif_pos h2]
    have h3 : pfx.size < ((pfx ++ ByteArray.mk #[1]) ++ encodeNat ps).size := by
      rw [byteArray_size_append]; omega
    have hget : (pfx ++ (ByteArray.mk #[1] ++ encodeNat ps) ++ rest).get pfx.size h2 = 1 := by
      have h2' : pfx.size < ((pfx ++ ByteArray.mk #[1]) ++ encodeNat ps ++ rest).size := by
        simpa [hrew] using h2
      have hEq : (pfx ++ (ByteArray.mk #[1] ++ encodeNat ps) ++ rest).get pfx.size h2 =
          ((pfx ++ ByteArray.mk #[1]) ++ encodeNat ps ++ rest).get pfx.size h2' := by
        congr 1
      rw [hEq, byteArray_get_append_left h3 h2', byteArray_get_append_left h1 h3]
      have h0 := byteArray_get_append_right (a := pfx) (b := ByteArray.mk #[1]) (i := 0)
        (by decide) (by simpa using h1)
      simpa using h0
    rw [hget]
    have hsz : (pfx ++ ByteArray.mk #[1]).size = pfx.size + 1 := by
      rw [byteArray_size_append]; rfl
    rw [hrew, ← hsz, decodeNat_encodeNat_append ps hl]
    change some (KVLayout.paged ps, (pfx ++ ByteArray.mk #[1]).size + 8) =
      some (KVLayout.paged ps, pfx.size + (ByteArray.mk #[1] ++ encodeNat ps).size)
    rw [hsz, byteArray_size_append, encodeNat_size]
    change some (KVLayout.paged ps, pfx.size + 1 + 8) =
      some (KVLayout.paged ps, pfx.size + (1 + 8))
    rw [Nat.add_assoc]

theorem decodeKVLayout_encodeKVLayout (l : KVProve.KVLayout) (hl : WellSizedKVLayout l) :
    decodeKVLayout (encodeKVLayout l) 0 = some (l, (encodeKVLayout l).size) := by
  have h := decodeKVLayout_encodeKVLayout_append l hl ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Wire-size well-formedness for `BlindingBudget`. -/
def WellSizedBlindingBudget (b : KVProve.BlindingBudget) : Prop :=
  b.leafTableMaxBatches < UInt64.size ∧
  b.leafBatchesUsed < UInt64.size ∧
  b.kvSaltBytes < UInt64.size ∧
  b.kvMaskRowsPerBlock < UInt64.size ∧
  b.rsBlowup < UInt64.size

def encodeBlindingBudget (b : KVProve.BlindingBudget) : ByteArray :=
  encodeNat b.leafTableMaxBatches ++
  encodeNat b.leafBatchesUsed ++
  encodeNat b.kvSaltBytes ++
  encodeNat b.kvMaskRowsPerBlock ++
  encodeNat b.rsBlowup

def decodeBlindingBudget (bs : ByteArray) (off : Nat) : Option (KVProve.BlindingBudget × Nat) := do
  let (m, off1) ← decodeNat bs off
  let (u, off2) ← decodeNat bs off1
  let (s, off3) ← decodeNat bs off2
  let (r, off4) ← decodeNat bs off3
  let (k, off5) ← decodeNat bs off4
  pure ({ leafTableMaxBatches := m, leafBatchesUsed := u, kvSaltBytes := s,
          kvMaskRowsPerBlock := r, rsBlowup := k }, off5)

theorem decodeBlindingBudget_encodeBlindingBudget_append (b : KVProve.BlindingBudget)
    (hb : WellSizedBlindingBudget b) (pfx rest : ByteArray) :
    decodeBlindingBudget (pfx ++ encodeBlindingBudget b ++ rest) pfx.size =
      some (b, pfx.size + (encodeBlindingBudget b).size) := by
  rcases hb with ⟨h1, h2, h3, h4, h5⟩
  unfold decodeBlindingBudget encodeBlindingBudget
  have rw1 : pfx ++ (encodeNat b.leafTableMaxBatches ++ encodeNat b.leafBatchesUsed ++
      encodeNat b.kvSaltBytes ++ encodeNat b.kvMaskRowsPerBlock ++ encodeNat b.rsBlowup) ++ rest =
      pfx ++ encodeNat b.leafTableMaxBatches ++
      (encodeNat b.leafBatchesUsed ++ encodeNat b.kvSaltBytes ++
       encodeNat b.kvMaskRowsPerBlock ++ encodeNat b.rsBlowup ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [rw1, decodeNat_encodeNat_append _ h1]
  simp only [Option.bind_eq_bind, Option.bind_some]
  set p1 := pfx ++ encodeNat b.leafTableMaxBatches
  have hs1 : p1.size = pfx.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw2 : pfx ++ encodeNat b.leafTableMaxBatches ++
      (encodeNat b.leafBatchesUsed ++ encodeNat b.kvSaltBytes ++
       encodeNat b.kvMaskRowsPerBlock ++ encodeNat b.rsBlowup ++ rest) =
      p1 ++ encodeNat b.leafBatchesUsed ++
      (encodeNat b.kvSaltBytes ++ encodeNat b.kvMaskRowsPerBlock ++ encodeNat b.rsBlowup ++ rest) := by
    simp only [p1, byteArray_append_assoc]
  rw [rw2, ← hs1, decodeNat_encodeNat_append _ h2]
  simp only [Option.bind_some]
  set p2 := p1 ++ encodeNat b.leafBatchesUsed
  have hs2 : p2.size = p1.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw3 : p1 ++ encodeNat b.leafBatchesUsed ++
      (encodeNat b.kvSaltBytes ++ encodeNat b.kvMaskRowsPerBlock ++ encodeNat b.rsBlowup ++ rest) =
      p2 ++ encodeNat b.kvSaltBytes ++
      (encodeNat b.kvMaskRowsPerBlock ++ encodeNat b.rsBlowup ++ rest) := by
    simp only [p2, byteArray_append_assoc]
  rw [rw3, ← hs2, decodeNat_encodeNat_append _ h3]
  simp only [Option.bind_some]
  set p3 := p2 ++ encodeNat b.kvSaltBytes
  have hs3 : p3.size = p2.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw4 : p2 ++ encodeNat b.kvSaltBytes ++
      (encodeNat b.kvMaskRowsPerBlock ++ encodeNat b.rsBlowup ++ rest) =
      p3 ++ encodeNat b.kvMaskRowsPerBlock ++ (encodeNat b.rsBlowup ++ rest) := by
    simp only [p3, byteArray_append_assoc]
  rw [rw4, ← hs3, decodeNat_encodeNat_append _ h4]
  simp only [Option.bind_some]
  set p4 := p3 ++ encodeNat b.kvMaskRowsPerBlock
  have hs4 : p4.size = p3.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw5 : p3 ++ encodeNat b.kvMaskRowsPerBlock ++ (encodeNat b.rsBlowup ++ rest) =
      p4 ++ encodeNat b.rsBlowup ++ rest := by
    simp only [p4, byteArray_append_assoc]
  rw [rw5, ← hs4, decodeNat_encodeNat_append _ h5]
  cases b
  simp [hs4, hs3, hs2, hs1, encodeNat_size, Nat.add_assoc]

theorem decodeBlindingBudget_encodeBlindingBudget (b : KVProve.BlindingBudget)
    (hb : WellSizedBlindingBudget b) :
    decodeBlindingBudget (encodeBlindingBudget b) 0 = some (b, (encodeBlindingBudget b).size) := by
  have h := decodeBlindingBudget_encodeBlindingBudget_append b hb ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Wire-size well-formedness for `KVBlockCommitment`. -/
def WellSizedKVBlockCommitment (c : KVProve.KVBlockCommitment) : Prop :=
  c.merkleRoot.size = 32 ∧
  c.saltDigest.size = 32 ∧
  c.turnIndex < UInt64.size ∧
  c.startPos < UInt64.size ∧
  c.tokenCount < UInt64.size ∧
  c.committedRows < UInt64.size ∧
  c.numLayers < UInt64.size ∧
  c.kvWidth < UInt64.size ∧
  WellSizedKVLayout c.layout

def encodeKVBlockCommitment (c : KVProve.KVBlockCommitment) : ByteArray :=
  encodeDigest c.merkleRoot ++
  encodeDigest c.saltDigest ++
  encodeNat c.turnIndex ++
  encodeNat c.startPos ++
  encodeNat c.tokenCount ++
  encodeNat c.committedRows ++
  encodeNat c.numLayers ++
  encodeNat c.kvWidth ++
  encodeKVLayout c.layout

def decodeKVBlockCommitment (b : ByteArray) (off : Nat) : Option (KVProve.KVBlockCommitment × Nat) := do
  let (merkleRoot, off1) ← decodeDigest b off
  let (saltDigest, off2) ← decodeDigest b off1
  let (turnIndex, off3) ← decodeNat b off2
  let (startPos, off4) ← decodeNat b off3
  let (tokenCount, off5) ← decodeNat b off4
  let (committedRows, off6) ← decodeNat b off5
  let (numLayers, off7) ← decodeNat b off6
  let (kvWidth, off8) ← decodeNat b off7
  let (layout, off9) ← decodeKVLayout b off8
  pure ({ merkleRoot := merkleRoot, saltDigest := saltDigest, turnIndex := turnIndex,
          startPos := startPos, tokenCount := tokenCount, committedRows := committedRows,
          numLayers := numLayers, kvWidth := kvWidth, layout := layout }, off9)

theorem decodeKVBlockCommitment_encodeKVBlockCommitment_append (c : KVProve.KVBlockCommitment)
    (hc : WellSizedKVBlockCommitment c) (pfx rest : ByteArray) :
    decodeKVBlockCommitment (pfx ++ encodeKVBlockCommitment c ++ rest) pfx.size =
      some (c, pfx.size + (encodeKVBlockCommitment c).size) := by
  rcases hc with ⟨hR, hS, hT, hSP, hTC, hCR, hNL, hKW, hL⟩
  unfold decodeKVBlockCommitment encodeKVBlockCommitment
  have rw1 : pfx ++ (encodeDigest c.merkleRoot ++ encodeDigest c.saltDigest ++
      encodeNat c.turnIndex ++ encodeNat c.startPos ++ encodeNat c.tokenCount ++
      encodeNat c.committedRows ++ encodeNat c.numLayers ++ encodeNat c.kvWidth ++
      encodeKVLayout c.layout) ++ rest =
      pfx ++ encodeDigest c.merkleRoot ++
      (encodeDigest c.saltDigest ++ encodeNat c.turnIndex ++ encodeNat c.startPos ++
       encodeNat c.tokenCount ++ encodeNat c.committedRows ++ encodeNat c.numLayers ++
       encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [rw1, decodeDigest_encodeDigest_append _ hR]
  simp only [Option.bind_eq_bind, Option.bind_some]
  set p1 := pfx ++ encodeDigest c.merkleRoot
  have hs1 : p1.size = pfx.size + 32 := by rw [byteArray_size_append, encodeDigest, hR]
  have rw2 : pfx ++ encodeDigest c.merkleRoot ++
      (encodeDigest c.saltDigest ++ encodeNat c.turnIndex ++ encodeNat c.startPos ++
       encodeNat c.tokenCount ++ encodeNat c.committedRows ++ encodeNat c.numLayers ++
       encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) =
      p1 ++ encodeDigest c.saltDigest ++
      (encodeNat c.turnIndex ++ encodeNat c.startPos ++ encodeNat c.tokenCount ++
       encodeNat c.committedRows ++ encodeNat c.numLayers ++ encodeNat c.kvWidth ++
       encodeKVLayout c.layout ++ rest) := by
    simp only [p1, byteArray_append_assoc]
  rw [rw2, ← hs1, decodeDigest_encodeDigest_append _ hS]
  simp only [Option.bind_some]
  set p2 := p1 ++ encodeDigest c.saltDigest
  have hs2 : p2.size = p1.size + 32 := by rw [byteArray_size_append, encodeDigest, hS]
  have rw3 : p1 ++ encodeDigest c.saltDigest ++
      (encodeNat c.turnIndex ++ encodeNat c.startPos ++ encodeNat c.tokenCount ++
       encodeNat c.committedRows ++ encodeNat c.numLayers ++ encodeNat c.kvWidth ++
       encodeKVLayout c.layout ++ rest) =
      p2 ++ encodeNat c.turnIndex ++
      (encodeNat c.startPos ++ encodeNat c.tokenCount ++ encodeNat c.committedRows ++
       encodeNat c.numLayers ++ encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) := by
    simp only [p2, byteArray_append_assoc]
  rw [rw3, ← hs2, decodeNat_encodeNat_append _ hT]
  simp only [Option.bind_some]
  set p3 := p2 ++ encodeNat c.turnIndex
  have hs3 : p3.size = p2.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw4 : p2 ++ encodeNat c.turnIndex ++
      (encodeNat c.startPos ++ encodeNat c.tokenCount ++ encodeNat c.committedRows ++
       encodeNat c.numLayers ++ encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) =
      p3 ++ encodeNat c.startPos ++
      (encodeNat c.tokenCount ++ encodeNat c.committedRows ++ encodeNat c.numLayers ++
       encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) := by
    simp only [p3, byteArray_append_assoc]
  rw [rw4, ← hs3, decodeNat_encodeNat_append _ hSP]
  simp only [Option.bind_some]
  set p4 := p3 ++ encodeNat c.startPos
  have hs4 : p4.size = p3.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw5 : p3 ++ encodeNat c.startPos ++
      (encodeNat c.tokenCount ++ encodeNat c.committedRows ++ encodeNat c.numLayers ++
       encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) =
      p4 ++ encodeNat c.tokenCount ++
      (encodeNat c.committedRows ++ encodeNat c.numLayers ++ encodeNat c.kvWidth ++
       encodeKVLayout c.layout ++ rest) := by
    simp only [p4, byteArray_append_assoc]
  rw [rw5, ← hs4, decodeNat_encodeNat_append _ hTC]
  simp only [Option.bind_some]
  set p5 := p4 ++ encodeNat c.tokenCount
  have hs5 : p5.size = p4.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw6 : p4 ++ encodeNat c.tokenCount ++
      (encodeNat c.committedRows ++ encodeNat c.numLayers ++ encodeNat c.kvWidth ++
       encodeKVLayout c.layout ++ rest) =
      p5 ++ encodeNat c.committedRows ++
      (encodeNat c.numLayers ++ encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) := by
    simp only [p5, byteArray_append_assoc]
  rw [rw6, ← hs5, decodeNat_encodeNat_append _ hCR]
  simp only [Option.bind_some]
  set p6 := p5 ++ encodeNat c.committedRows
  have hs6 : p6.size = p5.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw7 : p5 ++ encodeNat c.committedRows ++
      (encodeNat c.numLayers ++ encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) =
      p6 ++ encodeNat c.numLayers ++
      (encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) := by
    simp only [p6, byteArray_append_assoc]
  rw [rw7, ← hs6, decodeNat_encodeNat_append _ hNL]
  simp only [Option.bind_some]
  set p7 := p6 ++ encodeNat c.numLayers
  have hs7 : p7.size = p6.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw8 : p6 ++ encodeNat c.numLayers ++
      (encodeNat c.kvWidth ++ encodeKVLayout c.layout ++ rest) =
      p7 ++ encodeNat c.kvWidth ++ (encodeKVLayout c.layout ++ rest) := by
    simp only [p7, byteArray_append_assoc]
  rw [rw8, ← hs7, decodeNat_encodeNat_append _ hKW]
  simp only [Option.bind_some]
  set p8 := p7 ++ encodeNat c.kvWidth
  have hs8 : p8.size = p7.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw9 : p7 ++ encodeNat c.kvWidth ++ (encodeKVLayout c.layout ++ rest) =
      p8 ++ encodeKVLayout c.layout ++ rest := by
    simp only [p8, byteArray_append_assoc]
  rw [rw9, ← hs8, decodeKVLayout_encodeKVLayout_append _ hL]
  cases c
  simp [hs8, hs7, hs6, hs5, hs4, hs3, hs2, hs1, encodeDigest, encodeNat_size,
        hR, hS, Nat.add_assoc]

theorem decodeKVBlockCommitment_encodeKVBlockCommitment (c : KVProve.KVBlockCommitment)
    (hc : WellSizedKVBlockCommitment c) :
    decodeKVBlockCommitment (encodeKVBlockCommitment c) 0 =
      some (c, (encodeKVBlockCommitment c).size) := by
  have h := decodeKVBlockCommitment_encodeKVBlockCommitment_append c hc ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Wire-size well-formedness for `SessionState`. -/
def WellSizedSessionState (st : KVProve.SessionState) : Prop :=
  st.weightCommitRoot.size = 32 ∧
  st.turnsVerified < UInt64.size ∧
  st.totalTokens < UInt64.size ∧
  st.kvBlocks.size < UInt64.size ∧
  (∀ blk ∈ st.kvBlocks.toList, WellSizedKVBlockCommitment blk) ∧
  st.transcriptSeal.size = 32 ∧
  st.pendingWeightClaims < UInt64.size ∧
  WellSizedBlindingBudget st.budget

def encodeSessionState (st : KVProve.SessionState) : ByteArray :=
  encodeDigest st.weightCommitRoot ++
  encodeNat st.turnsVerified ++
  encodeNat st.totalTokens ++
  encodeArray encodeKVBlockCommitment st.kvBlocks ++
  encodeDigest st.transcriptSeal ++
  encodeNat st.pendingWeightClaims ++
  encodeBlindingBudget st.budget

def decodeSessionState (b : ByteArray) (off : Nat) : Option (KVProve.SessionState × Nat) := do
  let (weightCommitRoot, off1) ← decodeDigest b off
  let (turnsVerified, off2) ← decodeNat b off1
  let (totalTokens, off3) ← decodeNat b off2
  let (kvBlocks, off4) ← decodeArray decodeKVBlockCommitment b off3
  let (transcriptSeal, off5) ← decodeDigest b off4
  let (pendingWeightClaims, off6) ← decodeNat b off5
  let (budget, off7) ← decodeBlindingBudget b off6
  pure ({ weightCommitRoot := weightCommitRoot, turnsVerified := turnsVerified,
          totalTokens := totalTokens, kvBlocks := kvBlocks,
          transcriptSeal := transcriptSeal, pendingWeightClaims := pendingWeightClaims,
          budget := budget }, off7)

theorem decodeSessionState_encodeSessionState_append (st : KVProve.SessionState)
    (hst : WellSizedSessionState st) (pfx rest : ByteArray) :
    decodeSessionState (pfx ++ encodeSessionState st ++ rest) pfx.size =
      some (st, pfx.size + (encodeSessionState st).size) := by
  rcases hst with ⟨hW, hTV, hTT, hBSz, hB, hSeal, hPW, hBud⟩
  unfold decodeSessionState encodeSessionState
  have rw1 : pfx ++ (encodeDigest st.weightCommitRoot ++ encodeNat st.turnsVerified ++
      encodeNat st.totalTokens ++ encodeArray encodeKVBlockCommitment st.kvBlocks ++
      encodeDigest st.transcriptSeal ++ encodeNat st.pendingWeightClaims ++
      encodeBlindingBudget st.budget) ++ rest =
      pfx ++ encodeDigest st.weightCommitRoot ++
      (encodeNat st.turnsVerified ++ encodeNat st.totalTokens ++
       encodeArray encodeKVBlockCommitment st.kvBlocks ++ encodeDigest st.transcriptSeal ++
       encodeNat st.pendingWeightClaims ++ encodeBlindingBudget st.budget ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [rw1, decodeDigest_encodeDigest_append _ hW]
  simp only [Option.bind_eq_bind, Option.bind_some]
  set p1 := pfx ++ encodeDigest st.weightCommitRoot
  have hs1 : p1.size = pfx.size + 32 := by rw [byteArray_size_append, encodeDigest, hW]
  have rw2 : pfx ++ encodeDigest st.weightCommitRoot ++
      (encodeNat st.turnsVerified ++ encodeNat st.totalTokens ++
       encodeArray encodeKVBlockCommitment st.kvBlocks ++ encodeDigest st.transcriptSeal ++
       encodeNat st.pendingWeightClaims ++ encodeBlindingBudget st.budget ++ rest) =
      p1 ++ encodeNat st.turnsVerified ++
      (encodeNat st.totalTokens ++ encodeArray encodeKVBlockCommitment st.kvBlocks ++
       encodeDigest st.transcriptSeal ++ encodeNat st.pendingWeightClaims ++
       encodeBlindingBudget st.budget ++ rest) := by
    simp only [p1, byteArray_append_assoc]
  rw [rw2, ← hs1, decodeNat_encodeNat_append _ hTV]
  simp only [Option.bind_some]
  set p2 := p1 ++ encodeNat st.turnsVerified
  have hs2 : p2.size = p1.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw3 : p1 ++ encodeNat st.turnsVerified ++
      (encodeNat st.totalTokens ++ encodeArray encodeKVBlockCommitment st.kvBlocks ++
       encodeDigest st.transcriptSeal ++ encodeNat st.pendingWeightClaims ++
       encodeBlindingBudget st.budget ++ rest) =
      p2 ++ encodeNat st.totalTokens ++
      (encodeArray encodeKVBlockCommitment st.kvBlocks ++ encodeDigest st.transcriptSeal ++
       encodeNat st.pendingWeightClaims ++ encodeBlindingBudget st.budget ++ rest) := by
    simp only [p2, byteArray_append_assoc]
  rw [rw3, ← hs2, decodeNat_encodeNat_append _ hTT]
  simp only [Option.bind_some]
  set p3 := p2 ++ encodeNat st.totalTokens
  have hs3 : p3.size = p2.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw4 : p2 ++ encodeNat st.totalTokens ++
      (encodeArray encodeKVBlockCommitment st.kvBlocks ++ encodeDigest st.transcriptSeal ++
       encodeNat st.pendingWeightClaims ++ encodeBlindingBudget st.budget ++ rest) =
      p3 ++ encodeArray encodeKVBlockCommitment st.kvBlocks ++
      (encodeDigest st.transcriptSeal ++ encodeNat st.pendingWeightClaims ++
       encodeBlindingBudget st.budget ++ rest) := by
    simp only [p3, byteArray_append_assoc]
  rw [rw4, ← hs3,
      decodeArray_encodeArray_append encodeKVBlockCommitment decodeKVBlockCommitment
        WellSizedKVBlockCommitment
        (fun c hc => decodeKVBlockCommitment_encodeKVBlockCommitment_append c hc)
        st.kvBlocks hBSz hB]
  simp only [Option.bind_some]
  set p4 := p3 ++ encodeArray encodeKVBlockCommitment st.kvBlocks
  have hs4 : p4.size = p3.size + (encodeArray encodeKVBlockCommitment st.kvBlocks).size :=
    byteArray_size_append _ _
  have rw5 : p3 ++ encodeArray encodeKVBlockCommitment st.kvBlocks ++
      (encodeDigest st.transcriptSeal ++ encodeNat st.pendingWeightClaims ++
       encodeBlindingBudget st.budget ++ rest) =
      p4 ++ encodeDigest st.transcriptSeal ++
      (encodeNat st.pendingWeightClaims ++ encodeBlindingBudget st.budget ++ rest) := by
    simp only [p4, byteArray_append_assoc]
  rw [rw5, ← hs4, decodeDigest_encodeDigest_append _ hSeal]
  simp only [Option.bind_some]
  set p5 := p4 ++ encodeDigest st.transcriptSeal
  have hs5 : p5.size = p4.size + 32 := by rw [byteArray_size_append, encodeDigest, hSeal]
  have rw6 : p4 ++ encodeDigest st.transcriptSeal ++
      (encodeNat st.pendingWeightClaims ++ encodeBlindingBudget st.budget ++ rest) =
      p5 ++ encodeNat st.pendingWeightClaims ++ (encodeBlindingBudget st.budget ++ rest) := by
    simp only [p5, byteArray_append_assoc]
  rw [rw6, ← hs5, decodeNat_encodeNat_append _ hPW]
  simp only [Option.bind_some]
  set p6 := p5 ++ encodeNat st.pendingWeightClaims
  have hs6 : p6.size = p5.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw7 : p5 ++ encodeNat st.pendingWeightClaims ++ (encodeBlindingBudget st.budget ++ rest) =
      p6 ++ encodeBlindingBudget st.budget ++ rest := by
    simp only [p6, byteArray_append_assoc]
  rw [rw7, ← hs6, decodeBlindingBudget_encodeBlindingBudget_append _ hBud]
  cases st
  simp [hs6, hs5, hs4, hs3, hs2, hs1, encodeDigest, encodeNat_size,
        hW, hSeal, Nat.add_assoc]

theorem decodeSessionState_encodeSessionState (st : KVProve.SessionState)
    (hst : WellSizedSessionState st) :
    decodeSessionState (encodeSessionState st) 0 = some (st, (encodeSessionState st).size) := by
  have h := decodeSessionState_encodeSessionState_append st hst ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Wire-size well-formedness for `FoldedColOpening`. -/
def WellSizedFoldedColOpening (op : KVProve.FoldedColOpening) : Prop :=
  op.colIdx < UInt64.size ∧
  op.blockCols.size < UInt64.size ∧
  (∀ col ∈ op.blockCols.toList, col.size < UInt64.size) ∧
  op.blockSalts.size < UInt64.size ∧
  (∀ s ∈ op.blockSalts.toList, s.size < UInt64.size) ∧
  op.merklePaths.size < UInt64.size ∧
  (∀ p ∈ op.merklePaths.toList, WellSizedMerklePath p)

def encodeFoldedColOpening (op : KVProve.FoldedColOpening) : ByteArray :=
  encodeNat op.colIdx ++
  encodeArray (encodeArray encodeE) op.blockCols ++
  encodeArray encodeByteArray op.blockSalts ++
  encodeArray encodeMerklePath op.merklePaths

def decodeFoldedColOpening (b : ByteArray) (off : Nat) : Option (KVProve.FoldedColOpening × Nat) := do
  let (colIdx, off1) ← decodeNat b off
  let (blockCols, off2) ← decodeArray (decodeArray decodeE) b off1
  let (blockSalts, off3) ← decodeArray decodeByteArray b off2
  let (merklePaths, off4) ← decodeArray decodeMerklePath b off3
  pure ({ colIdx := colIdx, blockCols := blockCols, blockSalts := blockSalts,
          merklePaths := merklePaths }, off4)

theorem decodeFoldedColOpening_encodeFoldedColOpening_append (op : KVProve.FoldedColOpening)
    (hop : WellSizedFoldedColOpening op) (pfx rest : ByteArray) :
    decodeFoldedColOpening (pfx ++ encodeFoldedColOpening op ++ rest) pfx.size =
      some (op, pfx.size + (encodeFoldedColOpening op).size) := by
  rcases hop with ⟨hC, hBCSz, hBC, hBSSz, hBS, hMPSz, hMP⟩
  unfold decodeFoldedColOpening encodeFoldedColOpening
  have rw1 : pfx ++ (encodeNat op.colIdx ++ encodeArray (encodeArray encodeE) op.blockCols ++
      encodeArray encodeByteArray op.blockSalts ++ encodeArray encodeMerklePath op.merklePaths) ++ rest =
      pfx ++ encodeNat op.colIdx ++
      (encodeArray (encodeArray encodeE) op.blockCols ++
       encodeArray encodeByteArray op.blockSalts ++ encodeArray encodeMerklePath op.merklePaths ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [rw1, decodeNat_encodeNat_append _ hC]
  simp only [Option.bind_eq_bind, Option.bind_some]
  set p1 := pfx ++ encodeNat op.colIdx
  have hs1 : p1.size = pfx.size + 8 := by rw [byteArray_size_append, encodeNat_size]
  have rw2 : pfx ++ encodeNat op.colIdx ++
      (encodeArray (encodeArray encodeE) op.blockCols ++
       encodeArray encodeByteArray op.blockSalts ++ encodeArray encodeMerklePath op.merklePaths ++ rest) =
      p1 ++ encodeArray (encodeArray encodeE) op.blockCols ++
      (encodeArray encodeByteArray op.blockSalts ++ encodeArray encodeMerklePath op.merklePaths ++ rest) := by
    simp only [p1, byteArray_append_assoc]
  rw [rw2, ← hs1,
      decodeArray_encodeArray_append (encodeArray encodeE) (decodeArray decodeE)
        (fun col => col.size < UInt64.size)
        (fun col hcol => decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
          (fun x _ => decodeE_encodeE_append x) col hcol (fun _ _ => trivial))
        op.blockCols hBCSz hBC]
  simp only [Option.bind_some]
  set p2 := p1 ++ encodeArray (encodeArray encodeE) op.blockCols
  have hs2 : p2.size = p1.size + (encodeArray (encodeArray encodeE) op.blockCols).size :=
    byteArray_size_append _ _
  have rw3 : p1 ++ encodeArray (encodeArray encodeE) op.blockCols ++
      (encodeArray encodeByteArray op.blockSalts ++ encodeArray encodeMerklePath op.merklePaths ++ rest) =
      p2 ++ encodeArray encodeByteArray op.blockSalts ++
      (encodeArray encodeMerklePath op.merklePaths ++ rest) := by
    simp only [p2, byteArray_append_assoc]
  rw [rw3, ← hs2,
      decodeArray_encodeArray_append encodeByteArray decodeByteArray
        (fun s => s.size < UInt64.size) (fun s hs => decodeByteArray_encodeByteArray_append s hs)
        op.blockSalts hBSSz hBS]
  simp only [Option.bind_some]
  set p3 := p2 ++ encodeArray encodeByteArray op.blockSalts
  have hs3 : p3.size = p2.size + (encodeArray encodeByteArray op.blockSalts).size :=
    byteArray_size_append _ _
  have rw4 : p2 ++ encodeArray encodeByteArray op.blockSalts ++
      (encodeArray encodeMerklePath op.merklePaths ++ rest) =
      p3 ++ encodeArray encodeMerklePath op.merklePaths ++ rest := by
    simp only [p3, byteArray_append_assoc]
  rw [rw4, ← hs3,
      decodeArray_encodeArray_append encodeMerklePath decodeMerklePath
        WellSizedMerklePath (fun mp hmp => decodeMerklePath_encodeMerklePath_append mp hmp)
        op.merklePaths hMPSz hMP]
  cases op
  simp [hs3, hs2, hs1, encodeNat_size, Nat.add_assoc]

theorem decodeFoldedColOpening_encodeFoldedColOpening (op : KVProve.FoldedColOpening)
    (hop : WellSizedFoldedColOpening op) :
    decodeFoldedColOpening (encodeFoldedColOpening op) 0 =
      some (op, (encodeFoldedColOpening op).size) := by
  have h := decodeFoldedColOpening_encodeFoldedColOpening_append op hop ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Wire-size well-formedness for `FoldedKVOpeningProof`. -/
def WellSizedFoldedKVOpeningProof (p : KVProve.FoldedKVOpeningProof) : Prop :=
  p.rowIndices.size < UInt64.size ∧
  (∀ r ∈ p.rowIndices.toList, r < UInt64.size) ∧
  p.claimedEvals.size < UInt64.size ∧
  p.combinedRow.size < UInt64.size ∧
  p.colOpenings.size < UInt64.size ∧
  (∀ op ∈ p.colOpenings.toList, WellSizedFoldedColOpening op)

def encodeFoldedKVOpening (p : KVProve.FoldedKVOpeningProof) : ByteArray :=
  encodeArray encodeNat p.rowIndices ++
  encodeArray encodeE p.claimedEvals ++
  encodeArray encodeE p.combinedRow ++
  encodeArray encodeFoldedColOpening p.colOpenings

def decodeFoldedKVOpening (b : ByteArray) (off : Nat) :
    Option (KVProve.FoldedKVOpeningProof × Nat) := do
  let (rowIndices, off1) ← decodeArray decodeNat b off
  let (claimedEvals, off2) ← decodeArray decodeE b off1
  let (combinedRow, off3) ← decodeArray decodeE b off2
  let (colOpenings, off4) ← decodeArray decodeFoldedColOpening b off3
  pure ({ rowIndices := rowIndices, claimedEvals := claimedEvals,
          combinedRow := combinedRow, colOpenings := colOpenings }, off4)

/-- Exact full-buffer decoder for `FoldedKVOpeningProof` (rejects trailing garbage bytes). -/
def decodeFoldedKVOpeningExact (b : ByteArray) : Option KVProve.FoldedKVOpeningProof :=
  match decodeFoldedKVOpening b 0 with
  | some (proof, off) => if off == b.size then some proof else none
  | none => none

theorem decodeFoldedKVOpening_encodeFoldedKVOpening_append (p : KVProve.FoldedKVOpeningProof)
    (hp : WellSizedFoldedKVOpeningProof p) (pfx rest : ByteArray) :
    decodeFoldedKVOpening (pfx ++ encodeFoldedKVOpening p ++ rest) pfx.size =
      some (p, pfx.size + (encodeFoldedKVOpening p).size) := by
  rcases hp with ⟨hRSz, hR, hCESz, hCRSz, hCOSz, hCO⟩
  unfold decodeFoldedKVOpening encodeFoldedKVOpening
  have rw1 : pfx ++ (encodeArray encodeNat p.rowIndices ++ encodeArray encodeE p.claimedEvals ++
      encodeArray encodeE p.combinedRow ++ encodeArray encodeFoldedColOpening p.colOpenings) ++ rest =
      pfx ++ encodeArray encodeNat p.rowIndices ++
      (encodeArray encodeE p.claimedEvals ++ encodeArray encodeE p.combinedRow ++
       encodeArray encodeFoldedColOpening p.colOpenings ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [rw1,
      decodeArray_encodeArray_append encodeNat decodeNat
        (fun n => n < UInt64.size) (fun n hn => decodeNat_encodeNat_append n hn)
        p.rowIndices hRSz hR]
  simp only [Option.bind_eq_bind, Option.bind_some]
  set p1 := pfx ++ encodeArray encodeNat p.rowIndices
  have hs1 : p1.size = pfx.size + (encodeArray encodeNat p.rowIndices).size :=
    byteArray_size_append _ _
  have rw2 : pfx ++ encodeArray encodeNat p.rowIndices ++
      (encodeArray encodeE p.claimedEvals ++ encodeArray encodeE p.combinedRow ++
       encodeArray encodeFoldedColOpening p.colOpenings ++ rest) =
      p1 ++ encodeArray encodeE p.claimedEvals ++
      (encodeArray encodeE p.combinedRow ++ encodeArray encodeFoldedColOpening p.colOpenings ++ rest) := by
    simp only [p1, byteArray_append_assoc]
  rw [rw2, ← hs1,
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ => decodeE_encodeE_append x) p.claimedEvals hCESz (fun _ _ => trivial)]
  simp only [Option.bind_some]
  set p2 := p1 ++ encodeArray encodeE p.claimedEvals
  have hs2 : p2.size = p1.size + (encodeArray encodeE p.claimedEvals).size :=
    byteArray_size_append _ _
  have rw3 : p1 ++ encodeArray encodeE p.claimedEvals ++
      (encodeArray encodeE p.combinedRow ++ encodeArray encodeFoldedColOpening p.colOpenings ++ rest) =
      p2 ++ encodeArray encodeE p.combinedRow ++
      (encodeArray encodeFoldedColOpening p.colOpenings ++ rest) := by
    simp only [p2, byteArray_append_assoc]
  rw [rw3, ← hs2,
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ => decodeE_encodeE_append x) p.combinedRow hCRSz (fun _ _ => trivial)]
  simp only [Option.bind_some]
  set p3 := p2 ++ encodeArray encodeE p.combinedRow
  have hs3 : p3.size = p2.size + (encodeArray encodeE p.combinedRow).size :=
    byteArray_size_append _ _
  have rw4 : p2 ++ encodeArray encodeE p.combinedRow ++
      (encodeArray encodeFoldedColOpening p.colOpenings ++ rest) =
      p3 ++ encodeArray encodeFoldedColOpening p.colOpenings ++ rest := by
    simp only [p3, byteArray_append_assoc]
  rw [rw4, ← hs3,
      decodeArray_encodeArray_append encodeFoldedColOpening decodeFoldedColOpening
        WellSizedFoldedColOpening
        (fun op hop => decodeFoldedColOpening_encodeFoldedColOpening_append op hop)
        p.colOpenings hCOSz hCO]
  cases p
  simp [hs3, hs2, hs1, Nat.add_assoc]

theorem decodeFoldedKVOpening_encodeFoldedKVOpening (p : KVProve.FoldedKVOpeningProof)
    (hp : WellSizedFoldedKVOpeningProof p) :
    decodeFoldedKVOpening (encodeFoldedKVOpening p) 0 =
      some (p, (encodeFoldedKVOpening p).size) := by
  have h := decodeFoldedKVOpening_encodeFoldedKVOpening_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

theorem decodeFoldedKVOpeningExact_encodeFoldedKVOpening (p : KVProve.FoldedKVOpeningProof)
    (hp : WellSizedFoldedKVOpeningProof p) :
    decodeFoldedKVOpeningExact (encodeFoldedKVOpening p) = some p := by
  unfold decodeFoldedKVOpeningExact
  rw [decodeFoldedKVOpening_encodeFoldedKVOpening p hp]
  simp

/-- Wire-size well-formedness for `ZKRSColOpening`. -/
def WellSizedZKRSColOpening (p : KVProve.ZKRSColOpening) : Prop :=
  p.colIndices.size < UInt64.size ∧
  (∀ idx ∈ p.colIndices.toList, idx < UInt64.size) ∧
  p.codewordColLeaves.size < UInt64.size ∧
  (∀ col ∈ p.codewordColLeaves.toList, col.size < UInt64.size) ∧
  p.colSalts.size < UInt64.size ∧
  (∀ s ∈ p.colSalts.toList, s.size = 32) ∧
  WellSizedMerkleMultiProof p.multiProof

def encodeZKRSColOpening (p : KVProve.ZKRSColOpening) : ByteArray :=
  encodeArray encodeNat p.colIndices ++
  encodeArray (encodeArray encodeF) p.codewordColLeaves ++
  encodeArray encodeDigest p.colSalts ++
  encodeMerkleMultiProof p.multiProof

def decodeZKRSColOpening (b : ByteArray) (off : Nat) : Option (KVProve.ZKRSColOpening × Nat) := do
  let (colIndices, off1) ← decodeArray decodeNat b off
  let (codewordColLeaves, off2) ← decodeArray (decodeArray decodeF) b off1
  let (colSalts, off3) ← decodeArray decodeDigest b off2
  let (multiProof, off4) ← decodeMerkleMultiProof b off3
  pure ({ colIndices := colIndices, codewordColLeaves := codewordColLeaves,
          colSalts := colSalts, multiProof := multiProof }, off4)

theorem decodeZKRSColOpening_encodeZKRSColOpening_append (p : KVProve.ZKRSColOpening)
    (hp : WellSizedZKRSColOpening p) (pfx rest : ByteArray) :
    decodeZKRSColOpening (pfx ++ encodeZKRSColOpening p ++ rest) pfx.size =
      some (p, pfx.size + (encodeZKRSColOpening p).size) := by
  rcases hp with ⟨hCISz, hCI, hCLSz, hCL, hSSz, hS, hMP⟩
  unfold decodeZKRSColOpening encodeZKRSColOpening
  have rw1 : pfx ++ (encodeArray encodeNat p.colIndices ++
      encodeArray (encodeArray encodeF) p.codewordColLeaves ++
      encodeArray encodeDigest p.colSalts ++ encodeMerkleMultiProof p.multiProof) ++ rest =
      pfx ++ encodeArray encodeNat p.colIndices ++
      (encodeArray (encodeArray encodeF) p.codewordColLeaves ++
       encodeArray encodeDigest p.colSalts ++ encodeMerkleMultiProof p.multiProof ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [rw1,
      decodeArray_encodeArray_append encodeNat decodeNat
        (fun n => n < UInt64.size) (fun n hn => decodeNat_encodeNat_append n hn)
        p.colIndices hCISz hCI]
  simp only [Option.bind_eq_bind, Option.bind_some]
  set p1 := pfx ++ encodeArray encodeNat p.colIndices
  have hs1 : p1.size = pfx.size + (encodeArray encodeNat p.colIndices).size :=
    byteArray_size_append _ _
  have rw2 : pfx ++ encodeArray encodeNat p.colIndices ++
      (encodeArray (encodeArray encodeF) p.codewordColLeaves ++
       encodeArray encodeDigest p.colSalts ++ encodeMerkleMultiProof p.multiProof ++ rest) =
      p1 ++ encodeArray (encodeArray encodeF) p.codewordColLeaves ++
      (encodeArray encodeDigest p.colSalts ++ encodeMerkleMultiProof p.multiProof ++ rest) := by
    simp only [p1, byteArray_append_assoc]
  rw [rw2, ← hs1,
      decodeArray_encodeArray_append (encodeArray encodeF) (decodeArray decodeF)
        (fun col => col.size < UInt64.size)
        (fun col hcol => decodeArray_encodeArray_append encodeF decodeF (fun _ => True)
          (fun x _ => decodeF_encodeF_append x) col hcol (fun _ _ => trivial))
        p.codewordColLeaves hCLSz hCL]
  simp only [Option.bind_some]
  set p2 := p1 ++ encodeArray (encodeArray encodeF) p.codewordColLeaves
  have hs2 : p2.size = p1.size + (encodeArray (encodeArray encodeF) p.codewordColLeaves).size :=
    byteArray_size_append _ _
  have rw3 : p1 ++ encodeArray (encodeArray encodeF) p.codewordColLeaves ++
      (encodeArray encodeDigest p.colSalts ++ encodeMerkleMultiProof p.multiProof ++ rest) =
      p2 ++ encodeArray encodeDigest p.colSalts ++
      (encodeMerkleMultiProof p.multiProof ++ rest) := by
    simp only [p2, byteArray_append_assoc]
  rw [rw3, ← hs2,
      decodeArray_encodeArray_append encodeDigest decodeDigest
        (fun d => d.size = 32)
        (fun d hd pfx rest => by simpa [encodeDigest, hd] using decodeDigest_encodeDigest_append d hd pfx rest)
        p.colSalts hSSz hS]
  simp only [Option.bind_some]
  set p3 := p2 ++ encodeArray encodeDigest p.colSalts
  have hs3 : p3.size = p2.size + (encodeArray encodeDigest p.colSalts).size :=
    byteArray_size_append _ _
  have rw4 : p2 ++ encodeArray encodeDigest p.colSalts ++
      (encodeMerkleMultiProof p.multiProof ++ rest) =
      p3 ++ encodeMerkleMultiProof p.multiProof ++ rest := by
    simp only [p3, byteArray_append_assoc]
  rw [rw4, ← hs3, decodeMerkleMultiProof_encodeMerkleMultiProof_append _ hMP]
  cases p
  simp [hs3, hs2, hs1, Nat.add_assoc]

theorem decodeZKRSColOpening_encodeZKRSColOpening (p : KVProve.ZKRSColOpening)
    (hp : WellSizedZKRSColOpening p) :
    decodeZKRSColOpening (encodeZKRSColOpening p) 0 =
      some (p, (encodeZKRSColOpening p).size) := by
  have h := decodeZKRSColOpening_encodeZKRSColOpening_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Wire-size well-formedness for `ZKRSFoldedKVOpeningProof`. -/
def WellSizedZKRSFoldedKVOpeningProof (p : KVProve.ZKRSFoldedKVOpeningProof) : Prop :=
  p.rowIndices.size < UInt64.size ∧
  (∀ r ∈ p.rowIndices.toList, r < UInt64.size) ∧
  p.claimedEvals.size < UInt64.size ∧
  p.maskRowCommitment.size = 32 ∧
  p.maskedCombinedRow.size < UInt64.size ∧
  p.blockOpenings.size < UInt64.size ∧
  (∀ op ∈ p.blockOpenings.toList, WellSizedZKRSColOpening op)

def encodeZKRSFoldedKVOpening (p : KVProve.ZKRSFoldedKVOpeningProof) : ByteArray :=
  encodeArray encodeNat p.rowIndices ++
  encodeArray encodeE p.claimedEvals ++
  encodeDigest p.maskRowCommitment ++
  encodeArray encodeE p.maskedCombinedRow ++
  encodeArray encodeZKRSColOpening p.blockOpenings

def decodeZKRSFoldedKVOpening (b : ByteArray) (off : Nat) :
    Option (KVProve.ZKRSFoldedKVOpeningProof × Nat) := do
  let (rowIndices, off1) ← decodeArray decodeNat b off
  let (claimedEvals, off2) ← decodeArray decodeE b off1
  let (maskRowCommitment, off3) ← decodeDigest b off2
  let (maskedCombinedRow, off4) ← decodeArray decodeE b off3
  let (blockOpenings, off5) ← decodeArray decodeZKRSColOpening b off4
  pure ({ rowIndices := rowIndices, claimedEvals := claimedEvals,
          maskRowCommitment := maskRowCommitment, maskedCombinedRow := maskedCombinedRow,
          blockOpenings := blockOpenings }, off5)

theorem decodeZKRSFoldedKVOpening_encodeZKRSFoldedKVOpening_append
    (p : KVProve.ZKRSFoldedKVOpeningProof) (hp : WellSizedZKRSFoldedKVOpeningProof p)
    (pfx rest : ByteArray) :
    decodeZKRSFoldedKVOpening (pfx ++ encodeZKRSFoldedKVOpening p ++ rest) pfx.size =
      some (p, pfx.size + (encodeZKRSFoldedKVOpening p).size) := by
  rcases hp with ⟨hRSz, hR, hCESz, hMRC, hMCRSz, hBOSz, hBO⟩
  unfold decodeZKRSFoldedKVOpening encodeZKRSFoldedKVOpening
  have rw1 : pfx ++ (encodeArray encodeNat p.rowIndices ++ encodeArray encodeE p.claimedEvals ++
      encodeDigest p.maskRowCommitment ++ encodeArray encodeE p.maskedCombinedRow ++
      encodeArray encodeZKRSColOpening p.blockOpenings) ++ rest =
      pfx ++ encodeArray encodeNat p.rowIndices ++
      (encodeArray encodeE p.claimedEvals ++ encodeDigest p.maskRowCommitment ++
       encodeArray encodeE p.maskedCombinedRow ++
       encodeArray encodeZKRSColOpening p.blockOpenings ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [rw1,
      decodeArray_encodeArray_append encodeNat decodeNat
        (fun n => n < UInt64.size) (fun n hn => decodeNat_encodeNat_append n hn)
        p.rowIndices hRSz hR]
  simp only [Option.bind_eq_bind, Option.bind_some]
  set p1 := pfx ++ encodeArray encodeNat p.rowIndices
  have hs1 : p1.size = pfx.size + (encodeArray encodeNat p.rowIndices).size :=
    byteArray_size_append _ _
  have rw2 : pfx ++ encodeArray encodeNat p.rowIndices ++
      (encodeArray encodeE p.claimedEvals ++ encodeDigest p.maskRowCommitment ++
       encodeArray encodeE p.maskedCombinedRow ++
       encodeArray encodeZKRSColOpening p.blockOpenings ++ rest) =
      p1 ++ encodeArray encodeE p.claimedEvals ++
      (encodeDigest p.maskRowCommitment ++ encodeArray encodeE p.maskedCombinedRow ++
       encodeArray encodeZKRSColOpening p.blockOpenings ++ rest) := by
    simp only [p1, byteArray_append_assoc]
  rw [rw2, ← hs1,
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ => decodeE_encodeE_append x) p.claimedEvals hCESz (fun _ _ => trivial)]
  simp only [Option.bind_some]
  set p2 := p1 ++ encodeArray encodeE p.claimedEvals
  have hs2 : p2.size = p1.size + (encodeArray encodeE p.claimedEvals).size :=
    byteArray_size_append _ _
  have rw3 : p1 ++ encodeArray encodeE p.claimedEvals ++
      (encodeDigest p.maskRowCommitment ++ encodeArray encodeE p.maskedCombinedRow ++
       encodeArray encodeZKRSColOpening p.blockOpenings ++ rest) =
      p2 ++ encodeDigest p.maskRowCommitment ++
      (encodeArray encodeE p.maskedCombinedRow ++
       encodeArray encodeZKRSColOpening p.blockOpenings ++ rest) := by
    simp only [p2, byteArray_append_assoc]
  rw [rw3, ← hs2, decodeDigest_encodeDigest_append _ hMRC]
  simp only [Option.bind_some]
  set p3 := p2 ++ encodeDigest p.maskRowCommitment
  have hs3 : p3.size = p2.size + 32 := by rw [byteArray_size_append, encodeDigest, hMRC]
  have rw4 : p2 ++ encodeDigest p.maskRowCommitment ++
      (encodeArray encodeE p.maskedCombinedRow ++
       encodeArray encodeZKRSColOpening p.blockOpenings ++ rest) =
      p3 ++ encodeArray encodeE p.maskedCombinedRow ++
      (encodeArray encodeZKRSColOpening p.blockOpenings ++ rest) := by
    simp only [p3, byteArray_append_assoc]
  rw [rw4, ← hs3,
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ => decodeE_encodeE_append x) p.maskedCombinedRow hMCRSz (fun _ _ => trivial)]
  simp only [Option.bind_some]
  set p4 := p3 ++ encodeArray encodeE p.maskedCombinedRow
  have hs4 : p4.size = p3.size + (encodeArray encodeE p.maskedCombinedRow).size :=
    byteArray_size_append _ _
  have rw5 : p3 ++ encodeArray encodeE p.maskedCombinedRow ++
      (encodeArray encodeZKRSColOpening p.blockOpenings ++ rest) =
      p4 ++ encodeArray encodeZKRSColOpening p.blockOpenings ++ rest := by
    simp only [p4, byteArray_append_assoc]
  rw [rw5, ← hs4,
      decodeArray_encodeArray_append encodeZKRSColOpening decodeZKRSColOpening
        WellSizedZKRSColOpening
        (fun op hop => decodeZKRSColOpening_encodeZKRSColOpening_append op hop)
        p.blockOpenings hBOSz hBO]
  cases p
  simp [hs4, hs3, hs2, hs1, encodeDigest, hMRC, Nat.add_assoc]

theorem decodeZKRSFoldedKVOpening_encodeZKRSFoldedKVOpening
    (p : KVProve.ZKRSFoldedKVOpeningProof) (hp : WellSizedZKRSFoldedKVOpeningProof p) :
    decodeZKRSFoldedKVOpening (encodeZKRSFoldedKVOpening p) 0 =
      some (p, (encodeZKRSFoldedKVOpening p).size) := by
  have h := decodeZKRSFoldedKVOpening_encodeZKRSFoldedKVOpening_append p hp
    ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-! ## Section 4: `Rom.OComp` Random Oracle Model Lifting -/

noncomputable section

/-- 32-byte digest carrier with canonical `Fintype` and `Nonempty` instances for `Rom.OSpec`. -/
abbrev Digest32 : Type := Fin 32 → Fin 256

/-- Convert a `Digest32` to a 32-byte `ByteArray`. -/
def digest32ToBytes (d : Digest32) : ByteArray :=
  ByteArray.mk (Array.ofFn fun i => UInt8.ofNat (d i).val)

/-- Convert a `ByteArray` to a `Digest32` (0-padded if shorter than 32 bytes). -/
def bytesToDigest32 (b : ByteArray) : Digest32 :=
  fun i =>
    let byte : UInt8 := if h : i.val < b.size then b.get i.val h else 0
    ⟨byte.toNat, byte.toBitVec.isLt⟩

theorem digest32ToBytes_bytesToDigest32 (b : ByteArray) (hb : b.size = 32) :
    digest32ToBytes (bytesToDigest32 b) = b := by
  apply byteArray_ext_data
  unfold digest32ToBytes
  apply Array.ext
  · rw [Array.size_ofFn, ByteArray.size_data, hb]
  · intro i ha hb'
    rw [Array.getElem_ofFn]
    have hi : i < b.size := by rwa [← ByteArray.size_data]
    dsimp only [bytesToDigest32]
    rw [dif_pos hi]
    exact UInt8.ofNat_toNat

/-- Domain-separated BLAKE2b-256 random oracle specification in FlashProve's `Rom.OSpec`. -/
def kvRomSpec : Rom.OSpec where
  ι := String
  Dom := fun _ => ByteArray
  Rng := fun _ => Digest32

/-- Concrete BLAKE2b-256 instantiation of `kvRomSpec` via `KVProve.blake2bHash` (`Fmt.blake2bF`). -/
def blake2bFam : Rom.Fam kvRomSpec :=
  fun domain msg => bytesToDigest32 (KVProve.blake2bHash domain msg)

theorem blake2bHash_size (domain : String) (msg : ByteArray) :
    (KVProve.blake2bHash domain msg).size = 32 := by
  unfold KVProve.blake2bHash Fmt.blake2bF
  exact Run.Blake2b.size_blake2bSalted ByteArray.empty domain.toUTF8 msg 32 (by decide)

theorem digest32ToBytes_blake2bFam (domain : String) (msg : ByteArray) :
    digest32ToBytes (blake2bFam domain msg) = KVProve.blake2bHash domain msg :=
  digest32ToBytes_bytesToDigest32 _ (blake2bHash_size domain msg)

/-- Bind law for `Rom.OComp.runEager`. -/
theorem runEager_bind {S : Rom.OSpec} {α β : Type} (f : Rom.Fam S)
    (c : Rom.OComp S α) (g : α → Rom.OComp S β) :
    (c.bind g).runEager f = (c.runEager f).bind (fun a => (g a).runEager f) := by
  induction c with
  | pure a => simp [Rom.OComp.bind, Rom.OComp.runEager]
  | query o q k ih => simp [Rom.OComp.bind, Rom.OComp.runEager, ih]
  | sample n k ih =>
    simp [Rom.OComp.bind, Rom.OComp.runEager, PMF.bind_bind, ih]

theorem runEager_bind_pure {S : Rom.OSpec} {α β : Type} (f : Rom.Fam S)
    (c : Rom.OComp S α) (g : α → Rom.OComp S β) (a : α)
    (hc : c.runEager f = PMF.pure a) :
    (c.bind g).runEager f = (g a).runEager f := by
  rw [runEager_bind, hc, PMF.pure_bind]

private theorem pmf_pure_inj {α : Type} {a b : α} (h : PMF.pure a = PMF.pure b) : a = b := by
  have h1 : (PMF.pure a) a = (PMF.pure b) a := congrFun (congrArg DFunLike.coe h) a
  simp only [PMF.pure_apply, ↓reduceIte] at h1
  by_contra hne
  have hba : a ≠ b := hne
  rw [if_neg hba] at h1
  exact one_ne_zero h1

/-- Single domain-separated ROM hash query returning 32 bytes. -/
def romHash (domain : String) (msg : ByteArray) : Rom.OComp kvRomSpec ByteArray :=
  (Rom.OComp.ask domain msg).bind fun d => Rom.OComp.pure (digest32ToBytes d)

theorem romHash_runEager (domain : String) (msg : ByteArray) :
    (romHash domain msg).runEager blake2bFam = PMF.pure (KVProve.blake2bHash domain msg) := by
  simp [romHash, Rom.OComp.ask, Rom.OComp.bind, Rom.OComp.runEager, digest32ToBytes_blake2bFam]

/-! ### Lifted Transcript & SessionState Operations in `Rom.OComp kvRomSpec` -/

def romTranscriptInit (label : String) : Rom.OComp kvRomSpec KVProve.Transcript :=
  (romHash "KVProve/Init" label.toUTF8).bind fun h => Rom.OComp.pure { state := h }

def romTranscriptAbsorbBytes (tr : KVProve.Transcript) (tag : String) (data : ByteArray) :
    Rom.OComp kvRomSpec KVProve.Transcript :=
  let tagB := tag.toUTF8
  let msg := tr.state ++ u64ToLEBytes tagB.size.toUInt64 ++ tagB ++
             u64ToLEBytes data.size.toUInt64 ++ data
  (romHash "KVProve/Absorb" msg).bind fun h => Rom.OComp.pure { state := h }

def romTranscriptAbsorbE (tr : KVProve.Transcript) (tag : String) (x : OnBytes.E) :
    Rom.OComp kvRomSpec KVProve.Transcript :=
  romTranscriptAbsorbBytes tr tag (eToBytes x)

def romTranscriptChallengeBytes (tr : KVProve.Transcript) (tag : String) :
    Rom.OComp kvRomSpec (ByteArray × KVProve.Transcript) :=
  let tagB := tag.toUTF8
  let msg := tr.state ++ u64ToLEBytes tagB.size.toUInt64 ++ tagB
  (romHash "KVProve/Chal" msg).bind fun out =>
    (romHash "KVProve/Next" (tr.state ++ out)).bind fun nextState =>
      Rom.OComp.pure (out, { state := nextState })

def romTranscriptChallengeE (tr : KVProve.Transcript) (tag : String) :
    Rom.OComp kvRomSpec (OnBytes.E × KVProve.Transcript) :=
  (romTranscriptChallengeBytes tr tag).bind fun (bytes, tr') =>
    Rom.OComp.pure (bytesToE bytes, tr')

def romTranscriptChallengeNat (tr : KVProve.Transcript) (tag : String) (bound : Nat) :
    Rom.OComp kvRomSpec (Nat × KVProve.Transcript) :=
  (romTranscriptChallengeBytes tr tag).bind fun (bytes, tr') =>
    if bound == 0 then Rom.OComp.pure (0, tr')
    else Rom.OComp.pure ((leBytesToU64 bytes 0).toNat % bound, tr')

def romTranscriptSeal (tr : KVProve.Transcript) : Rom.OComp kvRomSpec ByteArray :=
  romHash "KVProve/Seal" tr.state

/-- Lifted `SessionState` turn-chaining transcript initialization (`KVProve.FullTurn.v1`). -/
def romSessionTranscriptChain (st : KVProve.SessionState) (newKVRoot : ByteArray)
    (tokens : Array Nat) : Rom.OComp kvRomSpec KVProve.Transcript :=
  (romTranscriptInit "KVProve.FullTurn.v1").bind fun tr0 =>
    (romTranscriptAbsorbBytes tr0 "session.weightRoot" st.weightCommitRoot).bind fun tr1 =>
      (romTranscriptAbsorbBytes tr1 "session.prevSeal" st.transcriptSeal).bind fun tr2 =>
        (romTranscriptAbsorbBytes tr2 "turn.newKVRoot" newKVRoot).bind fun tr3 =>
          romTranscriptAbsorbBytes tr3 "turn.tokens" (natArrayToBytes tokens)

theorem romTranscriptInit_runEager (label : String) :
    (romTranscriptInit label).runEager blake2bFam = PMF.pure (KVProve.Transcript.init label) := by
  unfold romTranscriptInit KVProve.Transcript.init
  rw [runEager_bind_pure _ _ _ _ (romHash_runEager _ _)]
  rfl

theorem romTranscriptAbsorbBytes_runEager (tr : KVProve.Transcript) (tag : String) (data : ByteArray) :
    (romTranscriptAbsorbBytes tr tag data).runEager blake2bFam =
      PMF.pure (tr.absorbBytes tag data) := by
  unfold romTranscriptAbsorbBytes KVProve.Transcript.absorbBytes
  rw [runEager_bind_pure _ _ _ _ (romHash_runEager _ _)]
  rfl

theorem romTranscriptAbsorbE_runEager (tr : KVProve.Transcript) (tag : String) (x : OnBytes.E) :
    (romTranscriptAbsorbE tr tag x).runEager blake2bFam = PMF.pure (tr.absorbE tag x) :=
  romTranscriptAbsorbBytes_runEager tr tag (eToBytes x)

theorem romTranscriptChallengeBytes_runEager (tr : KVProve.Transcript) (tag : String) :
    (romTranscriptChallengeBytes tr tag).runEager blake2bFam =
      PMF.pure (tr.challengeBytes tag) := by
  unfold romTranscriptChallengeBytes KVProve.Transcript.challengeBytes
  rw [runEager_bind_pure _ _ _ _ (romHash_runEager _ _)]
  rw [runEager_bind_pure _ _ _ _ (romHash_runEager _ _)]
  rfl

theorem romTranscriptChallengeE_runEager (tr : KVProve.Transcript) (tag : String) :
    (romTranscriptChallengeE tr tag).runEager blake2bFam =
      PMF.pure (tr.challengeE tag) := by
  unfold romTranscriptChallengeE KVProve.Transcript.challengeE
  rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeBytes_runEager tr tag)]
  rfl

theorem romTranscriptChallengeNat_runEager (tr : KVProve.Transcript) (tag : String) (bound : Nat) :
    (romTranscriptChallengeNat tr tag bound).runEager blake2bFam =
      PMF.pure (tr.challengeNat tag bound) := by
  unfold romTranscriptChallengeNat KVProve.Transcript.challengeNat
  rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeBytes_runEager tr tag)]
  cases h : tr.challengeBytes tag with
  | mk bytes tr' =>
    dsimp only
    split <;> rfl

theorem romTranscriptSeal_runEager (tr : KVProve.Transcript) :
    (romTranscriptSeal tr).runEager blake2bFam = PMF.pure tr.seal :=
  romHash_runEager "KVProve/Seal" tr.state

theorem romSessionTranscriptChain_runEager (st : KVProve.SessionState) (newKVRoot : ByteArray)
    (tokens : Array Nat) :
    (romSessionTranscriptChain st newKVRoot tokens).runEager blake2bFam =
      PMF.pure ((KVProve.Transcript.init "KVProve.FullTurn.v1")
        |>.absorbBytes "session.weightRoot" st.weightCommitRoot
        |>.absorbBytes "session.prevSeal" st.transcriptSeal
        |>.absorbBytes "turn.newKVRoot" newKVRoot
        |>.absorbBytes "turn.tokens" (natArrayToBytes tokens)) := by
  unfold romSessionTranscriptChain
  rw [runEager_bind_pure _ _ _ _ (romTranscriptInit_runEager _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  exact romTranscriptAbsorbBytes_runEager _ _ _

/-! ### Lifted Merkle Path Verification in `Rom.OComp kvRomSpec` -/

def romMerkleHashLeaf (colIdx : Nat) (payload : ByteArray) : Rom.OComp kvRomSpec ByteArray :=
  romHash "KVProve/Leaf" (u64ToLEBytes colIdx.toUInt64 ++ payload)

def romMerkleHashNode (left right : ByteArray) : Rom.OComp kvRomSpec ByteArray :=
  romHash "KVProve/Node" (left ++ right)

theorem romMerkleHashNode_runEager (left right : ByteArray) :
    (romMerkleHashNode left right).runEager blake2bFam =
      PMF.pure (KVProve.merkleHashNode left right) :=
  romHash_runEager "KVProve/Node" (left ++ right)

def romFoldMerklePath (cur : ByteArray) (idx : Nat) :
    List ByteArray → Rom.OComp kvRomSpec ByteArray
  | [] => Rom.OComp.pure cur
  | sib :: rest =>
    let step :=
      if idx % 2 == 0 then romMerkleHashNode cur sib
      else romMerkleHashNode sib cur
    step.bind fun next => romFoldMerklePath next (idx / 2) rest

def romVerifyMerklePath (root leafHash : ByteArray) (path : KVProve.MerklePath) :
    Rom.OComp kvRomSpec Bool :=
  (romFoldMerklePath leafHash path.index path.siblings.toList).bind fun computed =>
    Rom.OComp.pure (decide (computed = root))

def romKVColumnLeafHash (colIdx : Nat) (colSalt : ByteArray) (colVals : Array OnBytes.E) :
    Rom.OComp kvRomSpec ByteArray :=
  romMerkleHashLeaf colIdx (colSalt ++ eArrayToBytes colVals)

theorem romFoldMerklePath_runEager (cur : ByteArray) (idx : Nat) (sibs : List ByteArray) :
    (romFoldMerklePath cur idx sibs).runEager blake2bFam =
      PMF.pure (KVProve.foldMerklePath cur idx sibs) := by
  induction sibs generalizing cur idx with
  | nil => rfl
  | cons sib rest ih =>
    unfold romFoldMerklePath KVProve.foldMerklePath
    by_cases h : (idx % 2 == 0) = true
    · simp only [h, ↓reduceIte]
      rw [runEager_bind_pure _ _ _ _ (romMerkleHashNode_runEager cur sib)]
      exact ih _ _
    · simp only [h, Bool.false_eq_true, ↓reduceIte]
      rw [runEager_bind_pure _ _ _ _ (romMerkleHashNode_runEager sib cur)]
      exact ih _ _

theorem romVerifyMerklePath_runEager (root leafHash : ByteArray) (path : KVProve.MerklePath) :
    (romVerifyMerklePath root leafHash path).runEager blake2bFam =
      PMF.pure (KVProve.MerkleTree.verifyPath root leafHash path) := by
  unfold romVerifyMerklePath KVProve.MerkleTree.verifyPath
  rw [runEager_bind_pure _ _ _ _ (romFoldMerklePath_runEager _ _ _)]
  rfl

theorem romKVColumnLeafHash_runEager (colIdx : Nat) (colSalt : ByteArray) (colVals : Array OnBytes.E) :
    (romKVColumnLeafHash colIdx colSalt colVals).runEager blake2bFam =
      PMF.pure (KVProve.kvColumnLeafHash colIdx colSalt colVals) :=
  romHash_runEager "KVProve/Leaf" (u64ToLEBytes colIdx.toUInt64 ++ (colSalt ++ eArrayToBytes colVals))

/-! ### Monadic Fold / All Helpers in `Rom.OComp` -/

def romFoldl {S : Rom.OSpec} {α β : Type} (f : α → β → Rom.OComp S α) :
    α → List β → Rom.OComp S α
  | acc, [] => Rom.OComp.pure acc
  | acc, b :: bs => (f acc b).bind fun acc' => romFoldl f acc' bs

theorem romFoldl_runEager {S : Rom.OSpec} {α β : Type} (fam : Rom.Fam S)
    (f : α → β → Rom.OComp S α) (g : α → β → α)
    (hfg : ∀ a b, (f a b).runEager fam = PMF.pure (g a b)) :
    ∀ (acc : α) (bs : List β),
      (romFoldl f acc bs).runEager fam = PMF.pure (bs.foldl g acc)
  | acc, [] => rfl
  | acc, b :: bs => by
    unfold romFoldl
    rw [runEager_bind_pure _ _ _ _ (hfg acc b)]
    exact romFoldl_runEager fam f g hfg (g acc b) bs

def romAll {S : Rom.OSpec} {α : Type} (p : α → Rom.OComp S Bool) :
    List α → Rom.OComp S Bool
  | [] => Rom.OComp.pure true
  | a :: as =>
    (p a).bind fun ok =>
      if ok then romAll p as else Rom.OComp.pure false

theorem romAll_runEager {S : Rom.OSpec} {α : Type} (fam : Rom.Fam S)
    (p : α → Rom.OComp S Bool) (q : α → Bool)
    (hpq : ∀ a, (p a).runEager fam = PMF.pure (q a)) :
    ∀ (as : List α), (romAll p as).runEager fam = PMF.pure (as.all q)
  | [] => rfl
  | a :: as => by
    unfold romAll
    rw [runEager_bind_pure _ _ _ _ (hpq a)]
    cases hq : q a
    · simp [List.all_cons, hq, Rom.OComp.runEager]
    · simp only [↓reduceIte, List.all_cons, hq, Bool.true_and]
      exact romAll_runEager fam p q hpq as

/-! ### Lifted `verifyFoldedKVOpening` in `Rom.OComp kvRomSpec` -/

def romAbsorbFoldedStatement (tr : KVProve.Transcript)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (rowIndices : Array Nat) (r : Array OnBytes.E) (claimedEvals : Array OnBytes.E) :
    Rom.OComp kvRomSpec (OnBytes.E × KVProve.Transcript) :=
  let stepBlock (t : KVProve.Transcript) (b : Nat) : Rom.OComp kvRomSpec KVProve.Transcript :=
    let blk := kvBlocks.getD b default
    (romTranscriptAbsorbBytes t "kv.root" blk.merkleRoot).bind fun t1 =>
      (romTranscriptAbsorbBytes t1 "kv.row" (u64ToLEBytes (rowIndices.getD b 0).toUInt64)).bind fun t2 =>
        romTranscriptAbsorbE t2 "kv.eval" (claimedEvals.getD b zeroE)
  (romFoldl stepBlock tr (List.range kvBlocks.size)).bind fun tr1 =>
    (romFoldl (fun t ri => romTranscriptAbsorbE t "kv.r" ri) tr1 r.toList).bind fun tr2 =>
      romTranscriptChallengeE tr2 "kv.fold.alpha"

theorem romAbsorbFoldedStatement_runEager (tr : KVProve.Transcript)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (rowIndices : Array Nat) (r : Array OnBytes.E) (claimedEvals : Array OnBytes.E) :
    (romAbsorbFoldedStatement tr kvBlocks rowIndices r claimedEvals).runEager blake2bFam =
      PMF.pure (KVProve.absorbFoldedStatement tr kvBlocks rowIndices r claimedEvals) := by
  unfold romAbsorbFoldedStatement KVProve.absorbFoldedStatement
  have h1 :
      (romFoldl (fun t b =>
        let blk := kvBlocks.getD b default
        (romTranscriptAbsorbBytes t "kv.root" blk.merkleRoot).bind fun t1 =>
          (romTranscriptAbsorbBytes t1 "kv.row" (u64ToLEBytes (rowIndices.getD b 0).toUInt64)).bind fun t2 =>
            romTranscriptAbsorbE t2 "kv.eval" (claimedEvals.getD b zeroE))
        tr (List.range kvBlocks.size)).runEager blake2bFam =
      PMF.pure ((List.range kvBlocks.size).foldl (fun t b =>
        let blk := kvBlocks.getD b default
        let t1 := t.absorbBytes "kv.root" blk.merkleRoot
        let t2 := t1.absorbBytes "kv.row" (u64ToLEBytes (rowIndices.getD b 0).toUInt64)
        t2.absorbE "kv.eval" (claimedEvals.getD b zeroE)) tr) := by
    apply romFoldl_runEager
    intro t b
    rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    exact romTranscriptAbsorbE_runEager _ _ _
  rw [runEager_bind_pure _ _ _ _ h1]
  have h2 : ∀ (t0 : KVProve.Transcript),
      (romFoldl (fun t ri => romTranscriptAbsorbE t "kv.r" ri) t0 r.toList).runEager blake2bFam =
      PMF.pure (r.foldl (fun t ri => t.absorbE "kv.r" ri) t0) := by
    intro t0
    rw [← Array.foldl_toList]
    exact romFoldl_runEager blake2bFam _ _ (fun t ri => romTranscriptAbsorbE_runEager t "kv.r" ri) t0 r.toList
  rw [runEager_bind_pure _ _ _ _ (h2 _)]
  exact romTranscriptChallengeE_runEager _ _

def romDeriveQueryColumnsGo (paddedWidth : Nat) :
    Nat → KVProve.Transcript → Array Nat → Rom.OComp kvRomSpec (Array Nat × KVProve.Transcript)
  | 0, t, acc => Rom.OComp.pure (acc, t)
  | k' + 1, t, acc =>
    (romTranscriptChallengeNat t "kv.qcol" paddedWidth).bind fun (idx, t') =>
      romDeriveQueryColumnsGo paddedWidth k' t' (acc.push idx)

def romDeriveQueryColumns (tr : KVProve.Transcript) (paddedWidth numQueries : Nat) :
    Rom.OComp kvRomSpec (Array Nat × KVProve.Transcript) :=
  if paddedWidth ≤ numQueries then
    let cols := Array.ofFn (n := paddedWidth) fun ⟨j, _⟩ => j
    (romTranscriptAbsorbBytes tr "kv.qall" (u64ToLEBytes paddedWidth.toUInt64)).bind fun tr' =>
      Rom.OComp.pure (cols, tr')
  else
    romDeriveQueryColumnsGo paddedWidth numQueries tr #[]

private theorem romDeriveQueryColumnsGo_runEager (paddedWidth : Nat) :
    ∀ (k : Nat) (t : KVProve.Transcript) (acc : Array Nat),
      (romDeriveQueryColumnsGo paddedWidth k t acc).runEager blake2bFam =
        PMF.pure (KVProve.deriveQueryColumns.go paddedWidth k t acc)
  | 0, t, acc => rfl
  | k' + 1, t, acc => by
    unfold romDeriveQueryColumnsGo KVProve.deriveQueryColumns.go
    rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeNat_runEager t "kv.qcol" paddedWidth)]
    exact romDeriveQueryColumnsGo_runEager paddedWidth k' _ _

theorem romDeriveQueryColumns_runEager (tr : KVProve.Transcript) (paddedWidth numQueries : Nat) :
    (romDeriveQueryColumns tr paddedWidth numQueries).runEager blake2bFam =
      PMF.pure (KVProve.deriveQueryColumns tr paddedWidth numQueries) := by
  unfold romDeriveQueryColumns KVProve.deriveQueryColumns
  by_cases h : paddedWidth ≤ numQueries
  · simp only [h, ↓reduceIte]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    rfl
  · simp only [h, ↓reduceIte]
    exact romDeriveQueryColumnsGo_runEager paddedWidth numQueries tr #[]

/-- Lifted structured folded KV opening verifier in `Rom.OComp kvRomSpec`. -/
def verifyFoldedKVOpeningStructROM (tr : KVProve.Transcript)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (proof : KVProve.FoldedKVOpeningProof) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  if kvBlocks.size == 0 then
    if proof.rowIndices.size == 0 && proof.claimedEvals.size == 0 &&
       proof.colOpenings.size == 0 then Rom.OComp.pure (some tr)
    else Rom.OComp.pure none
  else
    let numBlocks := kvBlocks.size
    let kvWidth := (kvBlocks.getD 0 default).kvWidth
    let paddedWidth := kvPaddedWidth kvWidth
    if proof.rowIndices.size != numBlocks || proof.claimedEvals.size != numBlocks ||
       proof.combinedRow.size != paddedWidth || r.size != kvColVars kvWidth then
      Rom.OComp.pure none
    else
      let metaOk := (List.range numBlocks).all fun b =>
        let blk := kvBlocks.getD b default
        let rIdx := proof.rowIndices.getD b 0
        blk.kvWidth == kvWidth && rIdx < blk.committedRows
      if !metaOk then
        Rom.OComp.pure none
      else
        (romAbsorbFoldedStatement tr kvBlocks proof.rowIndices r proof.claimedEvals).bind fun (alpha, tr1) =>
          (romTranscriptAbsorbBytes tr1 "kv.combined" (eArrayToBytes proof.combinedRow)).bind fun tr2 =>
            let lhsEval := evalMLE proof.combinedRow r
            let rhsEval := foldPowersE alpha proof.claimedEvals
            if lhsEval != rhsEval then
              Rom.OComp.pure none
            else
              (romDeriveQueryColumns tr2 paddedWidth numQueries).bind fun (qCols, tr3) =>
                if proof.colOpenings.size != qCols.size then
                  Rom.OComp.pure none
                else
                  let checkCol (q : Nat) : Rom.OComp kvRomSpec Bool :=
                    let expectedCol := qCols.getD q 0
                    let op := proof.colOpenings.getD q default
                    if op.colIdx != expectedCol ||
                       op.blockCols.size != numBlocks ||
                       op.blockSalts.size != numBlocks ||
                       op.merklePaths.size != numBlocks then
                      Rom.OComp.pure false
                    else
                      let checkBlock (b : Nat) : Rom.OComp kvRomSpec Bool :=
                        let blk := kvBlocks.getD b default
                        let colVals := op.blockCols.getD b #[]
                        let salt := op.blockSalts.getD b ByteArray.empty
                        let path := op.merklePaths.getD b default
                        if colVals.size == blk.committedRows && path.index == expectedCol then
                          (romKVColumnLeafHash expectedCol salt colVals).bind fun leafHash =>
                            romVerifyMerklePath blk.merkleRoot leafHash path
                        else
                          Rom.OComp.pure false
                      (romAll checkBlock (List.range numBlocks)).bind fun merkleOk =>
                        if !merkleOk then
                          Rom.OComp.pure false
                        else
                          let colAtRows := Array.ofFn (n := numBlocks) fun ⟨b, _⟩ =>
                            let colVals := op.blockCols.getD b #[]
                            let rIdx := proof.rowIndices.getD b 0
                            colVals.getD rIdx zeroE
                          let expectedFold := foldPowersE alpha colAtRows
                          Rom.OComp.pure (proof.combinedRow.getD expectedCol zeroE == expectedFold)
                  (romAll checkCol (List.range qCols.size)).bind fun openingsOk =>
                    if openingsOk then Rom.OComp.pure (some tr3) else Rom.OComp.pure none

theorem verifyFoldedKVOpeningStructROM_runEager (tr : KVProve.Transcript)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (proof : KVProve.FoldedKVOpeningProof) :
    (verifyFoldedKVOpeningStructROM tr kvBlocks r numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyFoldedKVOpening tr kvBlocks r numQueries proof) := by
  unfold verifyFoldedKVOpeningStructROM KVProve.verifyFoldedKVOpening
  by_cases h0 : (kvBlocks.size == 0) = true
  · simp only [h0, ↓reduceIte]
    split <;> rfl
  · simp only [h0, Bool.false_eq_true, ↓reduceIte]
    by_cases h1 : (proof.rowIndices.size != kvBlocks.size ||
        proof.claimedEvals.size != kvBlocks.size ||
        proof.combinedRow.size != kvPaddedWidth (kvBlocks.getD 0 default).kvWidth ||
        r.size != kvColVars (kvBlocks.getD 0 default).kvWidth) = true
    · simp only [h1, ↓reduceIte]; rfl
    · simp only [h1, Bool.false_eq_true, ↓reduceIte]
      set metaOk := (List.range kvBlocks.size).all fun b =>
        let blk := kvBlocks.getD b default
        let rIdx := proof.rowIndices.getD b 0
        blk.kvWidth == (kvBlocks.getD 0 default).kvWidth && rIdx < blk.committedRows
      by_cases h2 : (!metaOk) = true
      · simp only [h2, ↓reduceIte]; rfl
      · simp only [h2, Bool.false_eq_true, ↓reduceIte]
        rw [runEager_bind_pure _ _ _ _
            (romAbsorbFoldedStatement_runEager tr kvBlocks proof.rowIndices r proof.claimedEvals)]
        set res1 := KVProve.absorbFoldedStatement tr kvBlocks proof.rowIndices r proof.claimedEvals
        rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager res1.2 "kv.combined" _)]
        by_cases h3 : (evalMLE proof.combinedRow r != foldPowersE res1.1 proof.claimedEvals) = true
        · simp only [h3, ↓reduceIte]; rfl
        · simp only [h3, Bool.false_eq_true, ↓reduceIte]
          rw [runEager_bind_pure _ _ _ _ (romDeriveQueryColumns_runEager _ _ _)]
          set res2 := KVProve.deriveQueryColumns
            (res1.2.absorbBytes "kv.combined" (eArrayToBytes proof.combinedRow))
            (kvPaddedWidth (kvBlocks.getD 0 default).kvWidth) numQueries
          by_cases h4 : (proof.colOpenings.size != res2.1.size) = true
          · simp only [h4, ↓reduceIte]; rfl
          · simp only [h4, Bool.false_eq_true, ↓reduceIte]
            have hOpen :
                (romAll (fun q =>
                  let expectedCol := res2.1.getD q 0
                  let op := proof.colOpenings.getD q default
                  if op.colIdx != expectedCol ||
                     op.blockCols.size != kvBlocks.size ||
                     op.blockSalts.size != kvBlocks.size ||
                     op.merklePaths.size != kvBlocks.size then
                    Rom.OComp.pure false
                  else
                    (romAll (fun b =>
                      let blk := kvBlocks.getD b default
                      let colVals := op.blockCols.getD b #[]
                      let salt := op.blockSalts.getD b ByteArray.empty
                      let path := op.merklePaths.getD b default
                      if colVals.size == blk.committedRows && path.index == expectedCol then
                        (romKVColumnLeafHash expectedCol salt colVals).bind fun leafHash =>
                          romVerifyMerklePath blk.merkleRoot leafHash path
                      else
                        Rom.OComp.pure false) (List.range kvBlocks.size)).bind fun merkleOk =>
                      if !merkleOk then Rom.OComp.pure false
                      else
                        let colAtRows := Array.ofFn (n := kvBlocks.size) fun ⟨b, _⟩ =>
                          let colVals := op.blockCols.getD b #[]
                          let rIdx := proof.rowIndices.getD b 0
                          colVals.getD rIdx zeroE
                        let expectedFold := foldPowersE res1.1 colAtRows
                        Rom.OComp.pure (proof.combinedRow.getD expectedCol zeroE == expectedFold))
                  (List.range res2.1.size)).runEager blake2bFam =
                PMF.pure ((List.range res2.1.size).all fun q =>
                  let expectedCol := res2.1.getD q 0
                  let op := proof.colOpenings.getD q default
                  if op.colIdx != expectedCol ||
                     op.blockCols.size != kvBlocks.size ||
                     op.blockSalts.size != kvBlocks.size ||
                     op.merklePaths.size != kvBlocks.size then
                    false
                  else
                    let merkleOk := (List.range kvBlocks.size).all fun b =>
                      let blk := kvBlocks.getD b default
                      let colVals := op.blockCols.getD b #[]
                      let salt := op.blockSalts.getD b ByteArray.empty
                      let path := op.merklePaths.getD b default
                      colVals.size == blk.committedRows &&
                      path.index == expectedCol &&
                      MerkleTree.verifyPath blk.merkleRoot
                        (kvColumnLeafHash expectedCol salt colVals) path
                    if !merkleOk then false
                    else
                      let colAtRows := Array.ofFn (n := kvBlocks.size) fun ⟨b, _⟩ =>
                        let colVals := op.blockCols.getD b #[]
                        let rIdx := proof.rowIndices.getD b 0
                        colVals.getD rIdx zeroE
                      let expectedFold := foldPowersE res1.1 colAtRows
                      proof.combinedRow.getD expectedCol zeroE == expectedFold) := by
              apply romAll_runEager
              intro q
              dsimp only
              split
              · rfl
              · have hBlk :
                    (romAll (fun b =>
                      let blk := kvBlocks.getD b default
                      let colVals := (proof.colOpenings.getD q default).blockCols.getD b #[]
                      let salt := (proof.colOpenings.getD q default).blockSalts.getD b ByteArray.empty
                      let path := (proof.colOpenings.getD q default).merklePaths.getD b default
                      if colVals.size == blk.committedRows && path.index == res2.1.getD q 0 then
                        (romKVColumnLeafHash (res2.1.getD q 0) salt colVals).bind fun leafHash =>
                          romVerifyMerklePath blk.merkleRoot leafHash path
                      else
                        Rom.OComp.pure false) (List.range kvBlocks.size)).runEager blake2bFam =
                    PMF.pure ((List.range kvBlocks.size).all fun b =>
                      let blk := kvBlocks.getD b default
                      let colVals := (proof.colOpenings.getD q default).blockCols.getD b #[]
                      let salt := (proof.colOpenings.getD q default).blockSalts.getD b ByteArray.empty
                      let path := (proof.colOpenings.getD q default).merklePaths.getD b default
                      colVals.size == blk.committedRows &&
                      path.index == res2.1.getD q 0 &&
                      MerkleTree.verifyPath blk.merkleRoot
                        (kvColumnLeafHash (res2.1.getD q 0) salt colVals) path) := by
                  apply romAll_runEager
                  intro b
                  dsimp only
                  by_cases hcond :
                      ((((proof.colOpenings.getD q default).blockCols.getD b #[]).size ==
                        (kvBlocks.getD b default).committedRows) &&
                       (((proof.colOpenings.getD q default).merklePaths.getD b default).index ==
                        res2.1.getD q 0)) = true
                  · simp only [hcond, ↓reduceIte, Bool.true_and]
                    rw [runEager_bind_pure _ _ _ _ (romKVColumnLeafHash_runEager _ _ _)]
                    exact romVerifyMerklePath_runEager _ _ _
                  · simp only [hcond, Bool.false_eq_true, ↓reduceIte, Bool.false_and]
                    rfl
                rw [runEager_bind_pure _ _ _ _ hBlk]
                split <;> rfl
            rw [runEager_bind_pure _ _ _ _ hOpen]
            split <;> rfl

/-- Raw-byte `Rom.OComp` folded KV opening verifier (returning `Option Transcript`). -/
def verifyFoldedKVOpeningOptROM (tr : KVProve.Transcript)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (bytes : ByteArray) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  match decodeFoldedKVOpeningExact bytes with
  | none => Rom.OComp.pure none
  | some proof => verifyFoldedKVOpeningStructROM tr kvBlocks r numQueries proof

/-- Raw-byte `Rom.OComp` folded KV opening verifier (returning `Bool`). -/
def verifyFoldedKVOpeningROM (tr : KVProve.Transcript)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (bytes : ByteArray) :
    Rom.OComp kvRomSpec Bool :=
  (verifyFoldedKVOpeningOptROM tr kvBlocks r numQueries bytes).bind fun res =>
    Rom.OComp.pure res.isSome

/-- Exact ROM-to-structured equivalence (`Option Transcript` form). -/
theorem verifyFoldedKVOpeningOptROM_eq_structured (tr : KVProve.Transcript)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (bytes : ByteArray) :
    (verifyFoldedKVOpeningOptROM tr kvBlocks r numQueries bytes).runEager blake2bFam =
      PMF.pure (match decodeFoldedKVOpeningExact bytes with
        | none => none
        | some proof => KVProve.verifyFoldedKVOpening tr kvBlocks r numQueries proof) := by
  unfold verifyFoldedKVOpeningOptROM
  cases hdec : decodeFoldedKVOpeningExact bytes with
  | none => rfl
  | some proof => exact verifyFoldedKVOpeningStructROM_runEager tr kvBlocks r numQueries proof

/-- Exact ROM-to-structured equivalence (`Bool` form). -/
theorem verifyFoldedKVOpeningROM_eq_structured (tr : KVProve.Transcript)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat) (bytes : ByteArray) :
    (verifyFoldedKVOpeningROM tr kvBlocks r numQueries bytes).runEager blake2bFam =
      PMF.pure (match decodeFoldedKVOpeningExact bytes with
        | none => false
        | some proof => (KVProve.verifyFoldedKVOpening tr kvBlocks r numQueries proof).isSome) := by
  unfold verifyFoldedKVOpeningROM
  rw [runEager_bind_pure _ _ _ _ (verifyFoldedKVOpeningOptROM_eq_structured tr kvBlocks r numQueries bytes)]
  cases decodeFoldedKVOpeningExact bytes <;> rfl

/-- On canonical encoded proofs, `verifyFoldedKVOpeningROM` agrees identically with
    `KVProve.verifyFoldedKVOpening`. -/
theorem verifyFoldedKVOpeningROM_on_encoded (tr : KVProve.Transcript)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat)
    (proof : KVProve.FoldedKVOpeningProof) (hp : WellSizedFoldedKVOpeningProof proof) :
    (verifyFoldedKVOpeningROM tr kvBlocks r numQueries (encodeFoldedKVOpening proof)).runEager blake2bFam =
      PMF.pure (KVProve.verifyFoldedKVOpening tr kvBlocks r numQueries proof).isSome := by
  rw [verifyFoldedKVOpeningROM_eq_structured,
      decodeFoldedKVOpeningExact_encodeFoldedKVOpening proof hp]

/-! ## Section 5: End-to-End Byte-Level Folded KV Soundness (`kvFoldBytes_sound`) -/

/-- **Byte-Level Folded KV Opening Soundness (`kvFoldBytes_sound`):**
    If the raw-byte `Rom.OComp` verifier `verifyFoldedKVOpeningOptROM` accepts raw wire bytes
    `bytes : ByteArray` under `blake2bFam` (producing `some fsTr'`), then `bytes` uniquely decodes
    to a structured `proof : KVProve.FoldedKVOpeningProof`, and under the exact Milestone 4b
    `kvFold_sound` preconditions (Merkle extraction, no hash collision, no query miss, no bad
    folding challenge `α`), every block's claimed evaluation equals the exact multilinear
    evaluation of the previously extracted KV row! -/
theorem kvFoldBytes_sound
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (romTr : List EvT)
    (fsTr : KVProve.Transcript) (kvBlocks : Array KVProve.KVBlockCommitment)
    (r : Array OnBytes.E) (numQueries : Nat)
    (bytes : ByteArray) (fsTr' : KVProve.Transcript)
    (hROM : (verifyFoldedKVOpeningOptROM fsTr kvBlocks r numQueries bytes).runEager blake2bFam =
              PMF.pure (some fsTr'))
    (extracted : ExtractedKVBlocks kvBlocks)
    (hComm : ExtractedKVBlocks.CommittedIn V romTr kvBlocks extracted)
    (hNonEmpty : 0 < kvBlocks.size)
    (hNoCol : ¬ Ev.HashEvent romTr)
    (hRec : ∀ proof, decodeFoldedKVOpeningExact bytes = some proof →
      FoldedOpeningRecordedIn V romTr kvBlocks proof)
    (hRows : ∀ proof, decodeFoldedKVOpeningExact bytes = some proof →
      ∀ b : Fin kvBlocks.size, proof.rowIndices.getD b.val 0 < kvBlocks[b].committedRows)
    (hWidth : ∀ b : Fin kvBlocks.size, kvBlocks[b].kvWidth = (kvBlocks.getD 0 default).kvWidth)
    (hNoQueryMiss : ∀ proof (hdec : decodeFoldedKVOpeningExact bytes = some proof),
      let kvWidth := (kvBlocks.getD 0 default).kvWidth
      let paddedWidth := KVProve.kvPaddedWidth kvWidth
      let (alpha, tr1) :=
        KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals
      let tr2 := tr1.absorbBytes "kv.combined" (KVProve.eArrayToBytes proof.combinedRow)
      let (qCols, _) := KVProve.deriveQueryColumns tr2 paddedWidth numQueries
      ¬ BadKVQueryMiss kvBlocks extracted proof.rowIndices (hRows proof hdec) hWidth
          (onBytesEToGlE alpha) proof.combinedRow qCols)
    (hNoBadAlpha : ∀ proof (hdec : decodeFoldedKVOpeningExact bytes = some proof),
      let kvWidth := (kvBlocks.getD 0 default).kvWidth
      let (alpha, _) :=
        KVProve.absorbFoldedStatement fsTr kvBlocks proof.rowIndices r proof.claimedEvals
      let rVec : Fin (KVProve.kvColVars kvWidth) → GlE :=
        fun i => OnBytes.Slice.readV r i.val
      ¬ BadKVFoldAlpha kvBlocks extracted proof.rowIndices (hRows proof hdec) hWidth
          rVec proof.claimedEvals (onBytesEToGlE alpha)) :
    ∃ (proof : KVProve.FoldedKVOpeningProof) (hdec : decodeFoldedKVOpeningExact bytes = some proof),
      ∀ b : Fin kvBlocks.size,
        onBytesEToGlE (proof.claimedEvals.getD b.val OnBytes.zeroE) =
          evalMLEGlE ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows proof hdec b⟩)
            (fun (i : Fin (KVProve.kvColVars kvBlocks[b].kvWidth)) => OnBytes.Slice.readV r i.val) := by
  rw [verifyFoldedKVOpeningOptROM_eq_structured] at hROM
  have hEq : (match decodeFoldedKVOpeningExact bytes with
      | none => none
      | some proof => KVProve.verifyFoldedKVOpening fsTr kvBlocks r numQueries proof) =
      some fsTr' := pmf_pure_inj hROM
  by_cases hnone : decodeFoldedKVOpeningExact bytes = none
  · rw [hnone] at hEq
    cases hEq
  · obtain ⟨proof, hdec⟩ := Option.ne_none_iff_exists'.mp hnone
    rw [hdec] at hEq
    refine ⟨proof, hdec, ?_⟩
    exact kvFold_sound V romTr fsTr kvBlocks r numQueries proof fsTr' hEq
      extracted hComm (hRec proof hdec) hNonEmpty hNoCol
      (hRows proof hdec) hWidth (hNoQueryMiss proof hdec) (hNoBadAlpha proof hdec)

/-- **Byte-Level Probabilistic Soundness Bound (`kvFoldBytes_sound_probBound`):**
    Raw `ByteArray` proofs verified via `verifyFoldedKVOpeningROM` inherit Milestone 4b's exact
    folded KV soundness error bound `kvFoldErrorBound numPastBlocks n k e numQueries εMerkle`. -/
theorem kvFoldBytes_sound_probBound
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (numPastBlocks n k e numQueries : ℕ) (εMerkle : ℝ)
    (hεM : 0 ≤ εMerkle)
    (BadMerkle BadRS BadQuery BadAlpha ByteCheatEvent : Set Ω)
    (hSub : ByteCheatEvent ⊆ BadMerkle ∪ BadRS ∪ BadQuery ∪ BadAlpha)
    (hMerkle : μ BadMerkle ≤ ENNReal.ofReal εMerkle)
    (hRS : μ BadRS ≤ ENNReal.ofReal (Cb.bchksBound n k e / (Fintype.card GlE : ℝ)))
    (hQuery : μ BadQuery ≤ ENNReal.ofReal (((n - e : ℕ) : ℝ) ^ numQueries / (n : ℝ) ^ numQueries))
    (hAlpha : μ BadAlpha ≤ ENNReal.ofReal (((numPastBlocks - 1 : ℕ) : ℝ) / (Fintype.card GlE : ℝ))) :
    μ ByteCheatEvent ≤ ENNReal.ofReal (kvFoldErrorBound numPastBlocks n k e numQueries εMerkle) :=
  kvFold_sound_probBound μ numPastBlocks n k e numQueries εMerkle hεM
    BadMerkle BadRS BadQuery BadAlpha ByteCheatEvent hSub hMerkle hRS hQuery hAlpha

end

end KVProve.Soundness.OnBytesKV
