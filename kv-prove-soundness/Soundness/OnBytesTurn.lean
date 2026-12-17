import Rom.OComp
import KVProve.Verifier
import Soundness.OnBytesKV
import Soundness.MultiTurnSound

/-!
# Milestone 4c-2 — Full End-to-End `SuccinctTurnProof` / `TurnVerdict` Byte-Stream & `Rom.OComp` Verifier (`Soundness/OnBytesTurn.lean`)

Extends Milestone 4c-1 (`Soundness/OnBytesKV.lean`) across the entire Milestone 3.2b succinct
zero-knowledge verifier (`KVProve.verifyTurnM32`), lowering Milestone 4b's multi-turn soundness
and FlashProve's `refusedHandsOutNoProof` discipline all the way down to raw serialized
`ByteArray` proof streams executed inside FlashProve's `Rom.OComp kvRomSpec` Random Oracle Model:

1. **Canonical Binary Codecs & Injective Roundtrips (Complete Proofs, Standard Axioms Only):**
   - Reuses all `OnBytesKV` little-endian primitives (`U64`, `Nat`, `F`, `E`, 32-byte `Digest`,
     `ByteArray`, `Array`, `MerklePath`, `MerkleMultiProof`, `KVBlockCommitment`,
     `ZKRSColOpening`, `ZKRSFoldedKVOpeningProof`).
   - Adds canonical encoders, total parsers, and injective prefix-suffix & standalone roundtrip
     theorems for `Bool`, `Option`, `ZKMaskPackingMode`, `ZKRSEncodingParams`, `ZKRSRowCommitment`,
     `TraceSliceKind`, `TraceSliceRef`, `TraceCommitment`, `TraceOpeningProof`, `RoundPoly`,
     `SumcheckProof`, `MaskedSumcheckProof`, `CommittedLogUpProof`, `SuccinctRMSNormProof`,
     `HiddenMoERouterProof`, `HiddenSingleExpertFFNProof`, `HiddenMoEExpertFFNProof`,
     `SuccinctLayerTurnProof`, `FLeafColOpening`, `KVCompactionMergeProof`, `SuccinctTurnProof`,
     `BudgetState`, `SessionStateM32`, and `TurnVerdict` — with
     `encodeTurnVerdict .refusedEmpty = ByteArray.empty` (`0` bytes!).
2. **End-to-End `Rom.OComp kvRomSpec` Raw-Byte Verifier (`verifyTurnM32BytesROM`):**
   - Lifts every BLAKE2b hash call in `KVProve.verifyTurnM32` (Fiat–Shamir transcript absorbs,
     challenges, seals; salted ZK-RS Merkle multiproofs; weight-slot digests; `InputReceipt` MACs)
     into `Rom.OComp kvRomSpec`.
   - Proves `verifyTurnM32BytesROM_eq_structured`, `verifyTurnM32BytesROM_on_encoded`, and
     `refusedTurnBytes_empty`.
3. **Multi-Turn Raw-Byte Session Soundness (`verifySessionM32BytesROM`):**
   - Proves `verifySessionM32BytesROM_eq_structured`, `multiTurnSoundBytes_underPolicy`,
     `multiTurnSoundBytes_exact`, and `multiTurnSoundBytes_spanAdaptive`.
-/

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace KVProve.Soundness.OnBytesTurn

open OnBytes
open IntegerTransformer
open KVProve
open KVProve.Soundness
open KVProve.Soundness.OnBytesKV
open scoped ENNReal

/-! ## Section 1: Low-Level `ByteArray` Combinators & Primitive Extensions (`U8`, `Bool`, `Option`) -/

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

private theorem opt_some_bind {α β : Type} (a : α) (f : α → Option β) :
    (some a >>= f) = f a := rfl

private theorem decodeDigest_enc_append (d : KVProve.Digest) (hd : d.size = 32)
    (pfx rest : ByteArray) :
    decodeDigest (pfx ++ encodeDigest d ++ rest) pfx.size =
      some (d, pfx.size + (encodeDigest d).size) := by
  simpa [encodeDigest, hd] using decodeDigest_encodeDigest_append d hd pfx rest

/-- Single-byte `UInt8` encoder. -/
def encodeU8 (b : UInt8) : ByteArray :=
  ByteArray.mk #[b]

/-- Single-byte `UInt8` decoder. -/
def decodeU8 (bs : ByteArray) (off : Nat) : Option (UInt8 × Nat) :=
  if h : off < bs.size then
    some (bs.get off h, off + 1)
  else
    none

theorem encodeU8_size (b : UInt8) : (encodeU8 b).size = 1 := rfl

theorem decodeU8_encodeU8_append (b : UInt8) (pfx rest : ByteArray) :
    decodeU8 (pfx ++ encodeU8 b ++ rest) pfx.size = some (b, pfx.size + 1) := by
  unfold decodeU8
  have hlt1 : pfx.size < (pfx ++ encodeU8 b).size := by
    rw [ByteArray.size_append, encodeU8_size]; omega
  have hlt2 : pfx.size < (pfx ++ encodeU8 b ++ rest).size := by
    rw [ByteArray.size_append]; omega
  rw [dif_pos hlt2]
  have hget : (pfx ++ encodeU8 b ++ rest).get pfx.size hlt2 = b := by
    rw [byteArray_get_append_left hlt1 hlt2]
    have h0 : (0 : Nat) < (encodeU8 b).size := by rw [encodeU8_size]; omega
    have h1 : pfx.size + 0 < (pfx ++ encodeU8 b).size := by simpa using hlt1
    have := byteArray_get_append_right (a := pfx) (b := encodeU8 b) h0 h1
    simpa [encodeU8] using this
  rw [hget]

theorem decodeU8_encodeU8 (b : UInt8) :
    decodeU8 (encodeU8 b) 0 = some (b, 1) := by
  have h := decodeU8_encodeU8_append b ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Canonical 1-byte `Bool` encoder (`false ↦ 0`, `true ↦ 1`). -/
def encodeBool (b : Bool) : ByteArray :=
  encodeU8 (if b then 1 else 0)

/-- Canonical 1-byte `Bool` decoder. -/
def decodeBool (bs : ByteArray) (off : Nat) : Option (Bool × Nat) := do
  let (tag, off1) ← decodeU8 bs off
  if tag == 0 then some (false, off1)
  else if tag == 1 then some (true, off1)
  else none

theorem encodeBool_size (b : Bool) : (encodeBool b).size = 1 := rfl

theorem decodeBool_encodeBool_append (b : Bool) (pfx rest : ByteArray) :
    decodeBool (pfx ++ encodeBool b ++ rest) pfx.size = some (b, pfx.size + 1) := by
  cases b <;>
    simp [decodeBool, encodeBool, decodeU8_encodeU8_append]

theorem decodeBool_encodeBool (b : Bool) :
    decodeBool (encodeBool b) 0 = some (b, 1) := by
  have h := decodeBool_encodeBool_append b ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Canonical `Option α` encoder (`none ↦ 0`, `some x ↦ 1 ++ enc x`). -/
def encodeOption {α : Type} (enc : α → ByteArray) : Option α → ByteArray
  | none => encodeU8 0
  | some x => encodeU8 1 ++ enc x

/-- Canonical `Option α` decoder. -/
def decodeOption {α : Type} (dec : ByteArray → Nat → Option (α × Nat))
    (bs : ByteArray) (off : Nat) : Option (Option α × Nat) := do
  let (tag, off1) ← decodeU8 bs off
  if tag == 0 then
    some (none, off1)
  else if tag == 1 then
    let (x, off2) ← dec bs off1
    some (some x, off2)
  else
    none

theorem decodeOption_encodeOption_append {α : Type}
    (enc : α → ByteArray) (dec : ByteArray → Nat → Option (α × Nat))
    (P : α → Prop)
    (hdec : ∀ x, P x → ∀ pfx rest, dec (pfx ++ enc x ++ rest) pfx.size = some (x, pfx.size + (enc x).size))
    (ox : Option α) (hox : ∀ x, ox = some x → P x) (pfx rest : ByteArray) :
    decodeOption dec (pfx ++ encodeOption enc ox ++ rest) pfx.size =
      some (ox, pfx.size + (encodeOption enc ox).size) := by
  cases ox with
  | none =>
    simp [decodeOption, encodeOption, decodeU8_encodeU8_append, encodeU8_size]
  | some x =>
    have hx : P x := hox x rfl
    unfold decodeOption encodeOption
    have hrw1 : pfx ++ (encodeU8 1 ++ enc x) ++ rest = pfx ++ encodeU8 1 ++ (enc x ++ rest) := by
      simp only [byteArray_append_assoc]
    rw [hrw1, decodeU8_encodeU8_append]
    simp only [Option.bind_eq_bind, Option.bind_some, show ((1 : UInt8) == 0) = false by decide,
      show ((1 : UInt8) == 1) = true by decide, Bool.false_eq_true, ↓reduceIte]
    set p1 := pfx ++ encodeU8 1
    have hs1 : p1.size = pfx.size + 1 := by rw [ByteArray.size_append, encodeU8_size]
    have hrw2 : pfx ++ encodeU8 1 ++ (enc x ++ rest) = p1 ++ enc x ++ rest := by
      simp only [p1, byteArray_append_assoc]
    rw [hrw2, ← hs1, hdec x hx p1 rest]
    simp [hs1, encodeU8_size, Nat.add_assoc]

theorem decodeOption_encodeOption {α : Type}
    (enc : α → ByteArray) (dec : ByteArray → Nat → Option (α × Nat))
    (P : α → Prop)
    (hdec : ∀ x, P x → ∀ pfx rest, dec (pfx ++ enc x ++ rest) pfx.size = some (x, pfx.size + (enc x).size))
    (ox : Option α) (hox : ∀ x, ox = some x → P x) :
    decodeOption dec (encodeOption enc ox) 0 = some (ox, (encodeOption enc ox).size) := by
  have h := decodeOption_encodeOption_append enc dec P hdec ox hox ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-! ## Section 2: Canonical Codecs & Roundtrips for Milestone 3.2b Types -/

/-! ### 2.1 `ZKMaskPackingMode`, `ZKRSEncodingParams`, `ZKRSRowCommitment` -/

def WellSizedZKMaskPackingMode : KVProve.ZKMaskPackingMode → Prop
  | .naiveOneTokenPerRow => True
  | .wideRowPacked w => w < UInt64.size
  | .lsmReblinded w => w < UInt64.size

def encodeZKMaskPackingMode : KVProve.ZKMaskPackingMode → ByteArray
  | .naiveOneTokenPerRow => encodeU8 0
  | .wideRowPacked w => encodeU8 1 ++ encodeNat w
  | .lsmReblinded w => encodeU8 2 ++ encodeNat w

def decodeZKMaskPackingMode (bs : ByteArray) (off : Nat) :
    Option (KVProve.ZKMaskPackingMode × Nat) := do
  let (tag, off1) ← decodeU8 bs off
  if tag == 0 then some (.naiveOneTokenPerRow, off1)
  else if tag == 1 then
    let (w, off2) ← decodeNat bs off1
    some (.wideRowPacked w, off2)
  else if tag == 2 then
    let (w, off2) ← decodeNat bs off1
    some (.lsmReblinded w, off2)
  else none

theorem decodeZKMaskPackingMode_encodeZKMaskPackingMode_append
    (m : KVProve.ZKMaskPackingMode) (hm : WellSizedZKMaskPackingMode m)
    (pfx rest : ByteArray) :
    decodeZKMaskPackingMode (pfx ++ encodeZKMaskPackingMode m ++ rest) pfx.size =
      some (m, pfx.size + (encodeZKMaskPackingMode m).size) := by
  cases m with
  | naiveOneTokenPerRow =>
    simp [decodeZKMaskPackingMode, encodeZKMaskPackingMode, decodeU8_encodeU8_append, encodeU8_size]
  | wideRowPacked w =>
    unfold decodeZKMaskPackingMode encodeZKMaskPackingMode
    have hrw1 : pfx ++ (encodeU8 1 ++ encodeNat w) ++ rest = pfx ++ encodeU8 1 ++ (encodeNat w ++ rest) := by
      simp only [byteArray_append_assoc]
    rw [hrw1, decodeU8_encodeU8_append]
    simp only [Option.bind_eq_bind, Option.bind_some, show ((1 : UInt8) == 0) = false by decide,
      show ((1 : UInt8) == 1) = true by decide, Bool.false_eq_true, ↓reduceIte]
    set p1 := pfx ++ encodeU8 1
    have hs1 : p1.size = pfx.size + 1 := by rw [ByteArray.size_append, encodeU8_size]
    have hrw2 : pfx ++ encodeU8 1 ++ (encodeNat w ++ rest) = p1 ++ encodeNat w ++ rest := by
      simp only [p1, byteArray_append_assoc]
    rw [hrw2, ← hs1, decodeNat_encodeNat_append w hm p1 rest]
    simp [hs1, encodeU8_size, encodeNat_size, Nat.add_assoc]
  | lsmReblinded w =>
    unfold decodeZKMaskPackingMode encodeZKMaskPackingMode
    have hrw1 : pfx ++ (encodeU8 2 ++ encodeNat w) ++ rest = pfx ++ encodeU8 2 ++ (encodeNat w ++ rest) := by
      simp only [byteArray_append_assoc]
    rw [hrw1, decodeU8_encodeU8_append]
    simp only [Option.bind_eq_bind, Option.bind_some, show ((2 : UInt8) == 0) = false by decide,
      show ((2 : UInt8) == 1) = false by decide, show ((2 : UInt8) == 2) = true by decide,
      Bool.false_eq_true, ↓reduceIte]
    set p1 := pfx ++ encodeU8 2
    have hs1 : p1.size = pfx.size + 1 := by rw [ByteArray.size_append, encodeU8_size]
    have hrw2 : pfx ++ encodeU8 2 ++ (encodeNat w ++ rest) = p1 ++ encodeNat w ++ rest := by
      simp only [p1, byteArray_append_assoc]
    rw [hrw2, ← hs1, decodeNat_encodeNat_append w hm p1 rest]
    simp [hs1, encodeU8_size, encodeNat_size, Nat.add_assoc]

theorem decodeZKMaskPackingMode_encodeZKMaskPackingMode
    (m : KVProve.ZKMaskPackingMode) (hm : WellSizedZKMaskPackingMode m) :
    decodeZKMaskPackingMode (encodeZKMaskPackingMode m) 0 =
      some (m, (encodeZKMaskPackingMode m).size) := by
  have h := decodeZKMaskPackingMode_encodeZKMaskPackingMode_append m hm ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedZKRSEncodingParams (p : KVProve.ZKRSEncodingParams) : Prop :=
  p.rsBlowup < UInt64.size ∧
  p.messageWidth < UInt64.size ∧
  p.maskSymbolsPerRow < UInt64.size ∧
  p.foldedMaskRows < UInt64.size ∧
  WellSizedZKMaskPackingMode p.packingMode

def encodeZKRSEncodingParams (p : KVProve.ZKRSEncodingParams) : ByteArray :=
  encodeNat p.rsBlowup ++
  encodeNat p.messageWidth ++
  encodeNat p.maskSymbolsPerRow ++
  encodeNat p.foldedMaskRows ++
  encodeZKMaskPackingMode p.packingMode

def decodeZKRSEncodingParams (bs : ByteArray) (off : Nat) :
    Option (KVProve.ZKRSEncodingParams × Nat) := do
  let (rsBlowup, off1) ← decodeNat bs off
  let (messageWidth, off2) ← decodeNat bs off1
  let (maskSymbolsPerRow, off3) ← decodeNat bs off2
  let (foldedMaskRows, off4) ← decodeNat bs off3
  let (packingMode, off5) ← decodeZKMaskPackingMode bs off4
  pure ({ rsBlowup := rsBlowup, messageWidth := messageWidth,
          maskSymbolsPerRow := maskSymbolsPerRow, foldedMaskRows := foldedMaskRows,
          packingMode := packingMode }, off5)

theorem decodeZKRSEncodingParams_encodeZKRSEncodingParams_append
    (p : KVProve.ZKRSEncodingParams) (hp : WellSizedZKRSEncodingParams p)
    (pfx rest : ByteArray) :
    decodeZKRSEncodingParams (pfx ++ encodeZKRSEncodingParams p ++ rest) pfx.size =
      some (p, pfx.size + (encodeZKRSEncodingParams p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5⟩
  unfold decodeZKRSEncodingParams encodeZKRSEncodingParams
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeNat_encodeNat_append _ h1, Option.bind_some, ← encodeNat_size p.rsBlowup, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat p.messageWidth), decodeNat_encodeNat_append _ h2, Option.bind_some, ← encodeNat_size p.messageWidth, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat p.maskSymbolsPerRow), decodeNat_encodeNat_append _ h3, Option.bind_some, ← encodeNat_size p.maskSymbolsPerRow, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat p.foldedMaskRows), decodeNat_encodeNat_append _ h4, Option.bind_some, ← encodeNat_size p.foldedMaskRows, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeZKMaskPackingMode p.packingMode), decodeZKMaskPackingMode_encodeZKMaskPackingMode_append _ h5]
  cases p
  simp [Nat.add_assoc]

theorem decodeZKRSEncodingParams_encodeZKRSEncodingParams
    (p : KVProve.ZKRSEncodingParams) (hp : WellSizedZKRSEncodingParams p) :
    decodeZKRSEncodingParams (encodeZKRSEncodingParams p) 0 =
      some (p, (encodeZKRSEncodingParams p).size) := by
  have h := decodeZKRSEncodingParams_encodeZKRSEncodingParams_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedZKRSRowCommitment (c : KVProve.ZKRSRowCommitment) : Prop :=
  WellSizedZKRSEncodingParams c.encoding ∧
  c.numRealRows < UInt64.size ∧
  c.numRows < UInt64.size ∧
  c.merkleRoot.size = 32 ∧
  c.saltDigest.size = 32 ∧
  c.oodPadCommitment.size = 32

def encodeZKRSRowCommitment (c : KVProve.ZKRSRowCommitment) : ByteArray :=
  encodeZKRSEncodingParams c.encoding ++
  encodeNat c.numRealRows ++
  encodeNat c.numRows ++
  encodeDigest c.merkleRoot ++
  encodeDigest c.saltDigest ++
  encodeDigest c.oodPadCommitment ++
  encodeE c.maskedOODEval

def decodeZKRSRowCommitment (bs : ByteArray) (off : Nat) :
    Option (KVProve.ZKRSRowCommitment × Nat) := do
  let (encoding, off1) ← decodeZKRSEncodingParams bs off
  let (numRealRows, off2) ← decodeNat bs off1
  let (numRows, off3) ← decodeNat bs off2
  let (merkleRoot, off4) ← decodeDigest bs off3
  let (saltDigest, off5) ← decodeDigest bs off4
  let (oodPadCommitment, off6) ← decodeDigest bs off5
  let (maskedOODEval, off7) ← decodeE bs off6
  pure ({ encoding := encoding, numRealRows := numRealRows, numRows := numRows,
          merkleRoot := merkleRoot, saltDigest := saltDigest,
          oodPadCommitment := oodPadCommitment, maskedOODEval := maskedOODEval }, off7)

theorem decodeZKRSRowCommitment_encodeZKRSRowCommitment_append
    (c : KVProve.ZKRSRowCommitment) (hc : WellSizedZKRSRowCommitment c)
    (pfx rest : ByteArray) :
    decodeZKRSRowCommitment (pfx ++ encodeZKRSRowCommitment c ++ rest) pfx.size =
      some (c, pfx.size + (encodeZKRSRowCommitment c).size) := by
  rcases hc with ⟨h1, h2, h3, h4, h5, h6⟩
  unfold decodeZKRSRowCommitment encodeZKRSRowCommitment
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeZKRSEncodingParams_encodeZKRSEncodingParams_append _ h1, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat c.numRealRows), decodeNat_encodeNat_append _ h2, Option.bind_some, ← encodeNat_size c.numRealRows, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat c.numRows), decodeNat_encodeNat_append _ h3, Option.bind_some, ← encodeNat_size c.numRows, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeDigest c.merkleRoot), decodeDigest_enc_append _ h4, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeDigest c.saltDigest), decodeDigest_enc_append _ h5, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeDigest c.oodPadCommitment), decodeDigest_enc_append _ h6, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE c.maskedOODEval), decodeE_encodeE_append]
  cases c
  simp [encodeE_size, Nat.add_assoc]

theorem decodeZKRSRowCommitment_encodeZKRSRowCommitment
    (c : KVProve.ZKRSRowCommitment) (hc : WellSizedZKRSRowCommitment c) :
    decodeZKRSRowCommitment (encodeZKRSRowCommitment c) 0 =
      some (c, (encodeZKRSRowCommitment c).size) := by
  have h := decodeZKRSRowCommitment_encodeZKRSRowCommitment_append c hc ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-! ### 2.2 `TraceSliceKind`, `TraceSliceRef`, `TraceCommitment`, `TraceOpeningProof` -/

def traceSliceKindTag : KVProve.TraceSliceKind → UInt8
  | .embedded => 0
  | .attnNormIn => 1
  | .attnNormOut => 2
  | .q => 3
  | .k => 4
  | .v => 5
  | .attnOut => 6
  | .ffnNormOut => 7
  | .ffnGate => 8
  | .ffnUp => 9
  | .ffnDown => 10
  | .moeRouterLogits => 11
  | .moeSelectorMask => 12
  | .moeGatingWeights => 13
  | .moeExpertIn => 14
  | .moeExpertOut => 15
  | .logupMultiplicities => 16
  | .logupActiveTable => 17
  | .logupLimbsHi => 18
  | .sumcheckMaskPoly => 19
  | .finalNormOut => 20
  | .logits => 21

def traceSliceKindOfTag : UInt8 → Option KVProve.TraceSliceKind
  | 0 => some .embedded
  | 1 => some .attnNormIn
  | 2 => some .attnNormOut
  | 3 => some .q
  | 4 => some .k
  | 5 => some .v
  | 6 => some .attnOut
  | 7 => some .ffnNormOut
  | 8 => some .ffnGate
  | 9 => some .ffnUp
  | 10 => some .ffnDown
  | 11 => some .moeRouterLogits
  | 12 => some .moeSelectorMask
  | 13 => some .moeGatingWeights
  | 14 => some .moeExpertIn
  | 15 => some .moeExpertOut
  | 16 => some .logupMultiplicities
  | 17 => some .logupActiveTable
  | 18 => some .logupLimbsHi
  | 19 => some .sumcheckMaskPoly
  | 20 => some .finalNormOut
  | 21 => some .logits
  | _ => none

theorem traceSliceKindOfTag_tag (sk : KVProve.TraceSliceKind) :
    traceSliceKindOfTag (traceSliceKindTag sk) = some sk := by
  cases sk <;> rfl

def encodeTraceSliceKind (sk : KVProve.TraceSliceKind) : ByteArray :=
  encodeU8 (traceSliceKindTag sk)

def decodeTraceSliceKind (bs : ByteArray) (off : Nat) :
    Option (KVProve.TraceSliceKind × Nat) := do
  let (tag, off1) ← decodeU8 bs off
  let sk ← traceSliceKindOfTag tag
  pure (sk, off1)

theorem encodeTraceSliceKind_size (sk : KVProve.TraceSliceKind) :
    (encodeTraceSliceKind sk).size = 1 := rfl

theorem decodeTraceSliceKind_encodeTraceSliceKind_append
    (sk : KVProve.TraceSliceKind) (pfx rest : ByteArray) :
    decodeTraceSliceKind (pfx ++ encodeTraceSliceKind sk ++ rest) pfx.size =
      some (sk, pfx.size + 1) := by
  unfold decodeTraceSliceKind encodeTraceSliceKind
  rw [decodeU8_encodeU8_append]
  simp [traceSliceKindOfTag_tag]

theorem decodeTraceSliceKind_encodeTraceSliceKind (sk : KVProve.TraceSliceKind) :
    decodeTraceSliceKind (encodeTraceSliceKind sk) 0 = some (sk, 1) := by
  have h := decodeTraceSliceKind_encodeTraceSliceKind_append sk ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedTraceSliceRef (r : KVProve.TraceSliceRef) : Prop :=
  r.layerIdx < UInt64.size ∧
  r.startRow < UInt64.size ∧
  r.rowCount < UInt64.size ∧
  r.colOffset < UInt64.size ∧
  r.colWidth < UInt64.size

def encodeTraceSliceRef (r : KVProve.TraceSliceRef) : ByteArray :=
  encodeTraceSliceKind r.kind ++
  encodeNat r.layerIdx ++
  encodeNat r.startRow ++
  encodeNat r.rowCount ++
  encodeNat r.colOffset ++
  encodeNat r.colWidth

def decodeTraceSliceRef (bs : ByteArray) (off : Nat) :
    Option (KVProve.TraceSliceRef × Nat) := do
  let (kind, off1) ← decodeTraceSliceKind bs off
  let (layerIdx, off2) ← decodeNat bs off1
  let (startRow, off3) ← decodeNat bs off2
  let (rowCount, off4) ← decodeNat bs off3
  let (colOffset, off5) ← decodeNat bs off4
  let (colWidth, off6) ← decodeNat bs off5
  pure ({ kind := kind, layerIdx := layerIdx, startRow := startRow,
          rowCount := rowCount, colOffset := colOffset, colWidth := colWidth }, off6)

theorem decodeTraceSliceRef_encodeTraceSliceRef_append
    (r : KVProve.TraceSliceRef) (hr : WellSizedTraceSliceRef r) (pfx rest : ByteArray) :
    decodeTraceSliceRef (pfx ++ encodeTraceSliceRef r ++ rest) pfx.size =
      some (r, pfx.size + (encodeTraceSliceRef r).size) := by
  rcases hr with ⟨h1, h2, h3, h4, h5⟩
  unfold decodeTraceSliceRef encodeTraceSliceRef
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeTraceSliceKind_encodeTraceSliceKind_append, Option.bind_some, ← encodeTraceSliceKind_size r.kind, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat r.layerIdx), decodeNat_encodeNat_append _ h1, Option.bind_some, ← encodeNat_size r.layerIdx, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat r.startRow), decodeNat_encodeNat_append _ h2, Option.bind_some, ← encodeNat_size r.startRow, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat r.rowCount), decodeNat_encodeNat_append _ h3, Option.bind_some, ← encodeNat_size r.rowCount, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat r.colOffset), decodeNat_encodeNat_append _ h4, Option.bind_some, ← encodeNat_size r.colOffset, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat r.colWidth), decodeNat_encodeNat_append _ h5]
  cases r
  simp [encodeNat_size, Nat.add_assoc]

theorem decodeTraceSliceRef_encodeTraceSliceRef
    (r : KVProve.TraceSliceRef) (hr : WellSizedTraceSliceRef r) :
    decodeTraceSliceRef (encodeTraceSliceRef r) 0 = some (r, (encodeTraceSliceRef r).size) := by
  have h := decodeTraceSliceRef_encodeTraceSliceRef_append r hr ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedTraceCommitment (tc : KVProve.TraceCommitment) : Prop :=
  tc.turnIndex < UInt64.size ∧
  tc.chunkLen < UInt64.size ∧
  WellSizedZKRSRowCommitment tc.zkrsCommit

def encodeTraceCommitment (tc : KVProve.TraceCommitment) : ByteArray :=
  encodeNat tc.turnIndex ++
  encodeNat tc.chunkLen ++
  encodeZKRSRowCommitment tc.zkrsCommit

def decodeTraceCommitment (bs : ByteArray) (off : Nat) :
    Option (KVProve.TraceCommitment × Nat) := do
  let (turnIndex, off1) ← decodeNat bs off
  let (chunkLen, off2) ← decodeNat bs off1
  let (zkrsCommit, off3) ← decodeZKRSRowCommitment bs off2
  pure ({ turnIndex := turnIndex, chunkLen := chunkLen, zkrsCommit := zkrsCommit }, off3)

theorem decodeTraceCommitment_encodeTraceCommitment_append
    (tc : KVProve.TraceCommitment) (htc : WellSizedTraceCommitment tc) (pfx rest : ByteArray) :
    decodeTraceCommitment (pfx ++ encodeTraceCommitment tc ++ rest) pfx.size =
      some (tc, pfx.size + (encodeTraceCommitment tc).size) := by
  rcases htc with ⟨h1, h2, h3⟩
  unfold decodeTraceCommitment encodeTraceCommitment
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeNat_encodeNat_append _ h1, Option.bind_some, ← encodeNat_size tc.turnIndex, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat tc.chunkLen), decodeNat_encodeNat_append _ h2, Option.bind_some, ← encodeNat_size tc.chunkLen, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeZKRSRowCommitment tc.zkrsCommit), decodeZKRSRowCommitment_encodeZKRSRowCommitment_append _ h3]
  cases tc
  simp [Nat.add_assoc]

theorem decodeTraceCommitment_encodeTraceCommitment
    (tc : KVProve.TraceCommitment) (htc : WellSizedTraceCommitment tc) :
    decodeTraceCommitment (encodeTraceCommitment tc) 0 =
      some (tc, (encodeTraceCommitment tc).size) := by
  have h := decodeTraceCommitment_encodeTraceCommitment_append tc htc ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedTraceOpeningProof (p : KVProve.TraceOpeningProof) : Prop :=
  p.slices.size < UInt64.size ∧
  (∀ s ∈ p.slices.toList, WellSizedTraceSliceRef s) ∧
  p.claimedEvals.size < UInt64.size ∧
  p.maskRowCommitment.size = 32 ∧
  p.maskedCombinedRow.size < UInt64.size ∧
  WellSizedZKRSColOpening p.colOpening

def encodeTraceOpeningProof (p : KVProve.TraceOpeningProof) : ByteArray :=
  encodeArray encodeTraceSliceRef p.slices ++
  encodeArray encodeE p.claimedEvals ++
  encodeDigest p.maskRowCommitment ++
  encodeE p.oodPadEval ++
  encodeArray encodeE p.maskedCombinedRow ++
  encodeZKRSColOpening p.colOpening

def decodeTraceOpeningProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.TraceOpeningProof × Nat) := do
  let (slices, off1) ← decodeArray decodeTraceSliceRef bs off
  let (claimedEvals, off2) ← decodeArray decodeE bs off1
  let (maskRowCommitment, off3) ← decodeDigest bs off2
  let (oodPadEval, off4) ← decodeE bs off3
  let (maskedCombinedRow, off5) ← decodeArray decodeE bs off4
  let (colOpening, off6) ← decodeZKRSColOpening bs off5
  pure ({ slices := slices, claimedEvals := claimedEvals,
          maskRowCommitment := maskRowCommitment, oodPadEval := oodPadEval,
          maskedCombinedRow := maskedCombinedRow, colOpening := colOpening }, off6)

theorem decodeTraceOpeningProof_encodeTraceOpeningProof_append
    (p : KVProve.TraceOpeningProof) (hp : WellSizedTraceOpeningProof p) (pfx rest : ByteArray) :
    decodeTraceOpeningProof (pfx ++ encodeTraceOpeningProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeTraceOpeningProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6⟩
  unfold decodeTraceOpeningProof encodeTraceOpeningProof
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx,
      decodeArray_encodeArray_append encodeTraceSliceRef decodeTraceSliceRef
        WellSizedTraceSliceRef (fun x hx => decodeTraceSliceRef_encodeTraceSliceRef_append x hx) p.slices h1 h2,
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeE p.claimedEvals),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ => decodeE_encodeE_append x) p.claimedEvals h3 (fun _ _ => trivial),
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeDigest p.maskRowCommitment),
      decodeDigest_enc_append _ h4, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.oodPadEval),
      decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.oodPadEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeE p.maskedCombinedRow),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ => decodeE_encodeE_append x) p.maskedCombinedRow h5 (fun _ _ => trivial),
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeZKRSColOpening p.colOpening),
      decodeZKRSColOpening_encodeZKRSColOpening_append _ h6]
  cases p
  simp [Nat.add_assoc]

theorem decodeTraceOpeningProof_encodeTraceOpeningProof
    (p : KVProve.TraceOpeningProof) (hp : WellSizedTraceOpeningProof p) :
    decodeTraceOpeningProof (encodeTraceOpeningProof p) 0 =
      some (p, (encodeTraceOpeningProof p).size) := by
  have h := decodeTraceOpeningProof_encodeTraceOpeningProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-! ### 2.3 `RoundPoly`, `SumcheckProof`, `MaskedSumcheckProof`, `CommittedLogUpProof` -/

def encodeRoundPoly (p : KVProve.RoundPoly) : ByteArray :=
  encodeE p.c0 ++ encodeE p.c1 ++ encodeE p.c2

def decodeRoundPoly (bs : ByteArray) (off : Nat) : Option (KVProve.RoundPoly × Nat) := do
  let (c0, off1) ← decodeE bs off
  let (c1, off2) ← decodeE bs off1
  let (c2, off3) ← decodeE bs off2
  pure ({ c0 := c0, c1 := c1, c2 := c2 }, off3)

theorem decodeRoundPoly_encodeRoundPoly_append (p : KVProve.RoundPoly) (pfx rest : ByteArray) :
    decodeRoundPoly (pfx ++ encodeRoundPoly p ++ rest) pfx.size =
      some (p, pfx.size + (encodeRoundPoly p).size) := by
  unfold decodeRoundPoly encodeRoundPoly
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.c0, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.c1), decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.c1, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.c2), decodeE_encodeE_append]
  cases p
  simp [encodeE_size, Nat.add_assoc]

theorem decodeRoundPoly_encodeRoundPoly (p : KVProve.RoundPoly) :
    decodeRoundPoly (encodeRoundPoly p) 0 = some (p, (encodeRoundPoly p).size) := by
  have h := decodeRoundPoly_encodeRoundPoly_append p ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedSumcheckProof (p : KVProve.SumcheckProof) : Prop :=
  p.rounds.size < UInt64.size

def encodeSumcheckProof (p : KVProve.SumcheckProof) : ByteArray :=
  encodeArray encodeRoundPoly p.rounds

def decodeSumcheckProof (bs : ByteArray) (off : Nat) : Option (KVProve.SumcheckProof × Nat) := do
  let (rounds, off1) ← decodeArray decodeRoundPoly bs off
  pure ({ rounds := rounds }, off1)

theorem decodeSumcheckProof_encodeSumcheckProof_append
    (p : KVProve.SumcheckProof) (hp : WellSizedSumcheckProof p) (pfx rest : ByteArray) :
    decodeSumcheckProof (pfx ++ encodeSumcheckProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeSumcheckProof p).size) := by
  unfold decodeSumcheckProof encodeSumcheckProof
  rw [decodeArray_encodeArray_append encodeRoundPoly decodeRoundPoly (fun _ => True)
        (fun x _ => decodeRoundPoly_encodeRoundPoly_append x) p.rounds hp (fun _ _ => trivial)]
  cases p
  rfl

theorem decodeSumcheckProof_encodeSumcheckProof
    (p : KVProve.SumcheckProof) (hp : WellSizedSumcheckProof p) :
    decodeSumcheckProof (encodeSumcheckProof p) 0 = some (p, (encodeSumcheckProof p).size) := by
  have h := decodeSumcheckProof_encodeSumcheckProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedMaskedSumcheckProof (p : KVProve.MaskedSumcheckProof) : Prop :=
  p.maskPolyCommit.size = 32 ∧
  WellSizedTraceSliceRef p.maskPolySlice ∧
  p.maskedRoundPolys.size < UInt64.size

def encodeMaskedSumcheckProof (p : KVProve.MaskedSumcheckProof) : ByteArray :=
  encodeDigest p.maskPolyCommit ++
  encodeTraceSliceRef p.maskPolySlice ++
  encodeE p.maskedClaim ++
  encodeArray encodeRoundPoly p.maskedRoundPolys ++
  encodeE p.finalMaskedEvalA ++
  encodeE p.finalMaskedEvalB ++
  encodeE p.finalMaskEval

def decodeMaskedSumcheckProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.MaskedSumcheckProof × Nat) := do
  let (maskPolyCommit, off1) ← decodeDigest bs off
  let (maskPolySlice, off2) ← decodeTraceSliceRef bs off1
  let (maskedClaim, off3) ← decodeE bs off2
  let (maskedRoundPolys, off4) ← decodeArray decodeRoundPoly bs off3
  let (finalMaskedEvalA, off5) ← decodeE bs off4
  let (finalMaskedEvalB, off6) ← decodeE bs off5
  let (finalMaskEval, off7) ← decodeE bs off6
  pure ({ maskPolyCommit := maskPolyCommit, maskPolySlice := maskPolySlice,
          maskedClaim := maskedClaim, maskedRoundPolys := maskedRoundPolys,
          finalMaskedEvalA := finalMaskedEvalA, finalMaskedEvalB := finalMaskedEvalB,
          finalMaskEval := finalMaskEval }, off7)

theorem decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append
    (p : KVProve.MaskedSumcheckProof) (hp : WellSizedMaskedSumcheckProof p) (pfx rest : ByteArray) :
    decodeMaskedSumcheckProof (pfx ++ encodeMaskedSumcheckProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeMaskedSumcheckProof p).size) := by
  rcases hp with ⟨h1, h2, h3⟩
  unfold decodeMaskedSumcheckProof encodeMaskedSumcheckProof
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeDigest_enc_append _ h1, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.maskPolySlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h2, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.maskedClaim), decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.maskedClaim, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeRoundPoly p.maskedRoundPolys),
      decodeArray_encodeArray_append encodeRoundPoly decodeRoundPoly (fun _ => True)
        (fun x _ => decodeRoundPoly_encodeRoundPoly_append x) p.maskedRoundPolys h3 (fun _ _ => trivial),
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.finalMaskedEvalA), decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.finalMaskedEvalA, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.finalMaskedEvalB), decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.finalMaskedEvalB, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.finalMaskEval), decodeE_encodeE_append]
  cases p
  simp [encodeE_size, Nat.add_assoc]

theorem decodeMaskedSumcheckProof_encodeMaskedSumcheckProof
    (p : KVProve.MaskedSumcheckProof) (hp : WellSizedMaskedSumcheckProof p) :
    decodeMaskedSumcheckProof (encodeMaskedSumcheckProof p) 0 =
      some (p, (encodeMaskedSumcheckProof p).size) := by
  have h := decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedCommittedLogUpProof (p : KVProve.CommittedLogUpProof) : Prop :=
  WellSizedTraceSliceRef p.querySlice ∧
  WellSizedTraceSliceRef p.multiplicitiesSlice ∧
  (∀ s, p.activeTableSlice = some s → WellSizedTraceSliceRef s) ∧
  (∀ s, p.limbsHiSlice = some s → WellSizedTraceSliceRef s) ∧
  WellSizedMaskedSumcheckProof p.lhsSumcheck ∧
  WellSizedMaskedSumcheckProof p.rhsSumcheck ∧
  WellSizedTraceOpeningProof p.traceOpening

def encodeCommittedLogUpProof (p : KVProve.CommittedLogUpProof) : ByteArray :=
  encodeTraceSliceRef p.querySlice ++
  encodeTraceSliceRef p.multiplicitiesSlice ++
  encodeOption encodeTraceSliceRef p.activeTableSlice ++
  encodeOption encodeTraceSliceRef p.limbsHiSlice ++
  encodeE p.claimedRationalSum ++
  encodeMaskedSumcheckProof p.lhsSumcheck ++
  encodeMaskedSumcheckProof p.rhsSumcheck ++
  encodeTraceOpeningProof p.traceOpening

def decodeCommittedLogUpProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.CommittedLogUpProof × Nat) := do
  let (querySlice, off1) ← decodeTraceSliceRef bs off
  let (multiplicitiesSlice, off2) ← decodeTraceSliceRef bs off1
  let (activeTableSlice, off3) ← decodeOption decodeTraceSliceRef bs off2
  let (limbsHiSlice, off4) ← decodeOption decodeTraceSliceRef bs off3
  let (claimedRationalSum, off5) ← decodeE bs off4
  let (lhsSumcheck, off6) ← decodeMaskedSumcheckProof bs off5
  let (rhsSumcheck, off7) ← decodeMaskedSumcheckProof bs off6
  let (traceOpening, off8) ← decodeTraceOpeningProof bs off7
  pure ({ querySlice := querySlice, multiplicitiesSlice := multiplicitiesSlice,
          activeTableSlice := activeTableSlice, limbsHiSlice := limbsHiSlice,
          claimedRationalSum := claimedRationalSum, lhsSumcheck := lhsSumcheck,
          rhsSumcheck := rhsSumcheck, traceOpening := traceOpening }, off8)

theorem decodeCommittedLogUpProof_encodeCommittedLogUpProof_append
    (p : KVProve.CommittedLogUpProof) (hp : WellSizedCommittedLogUpProof p) (pfx rest : ByteArray) :
    decodeCommittedLogUpProof (pfx ++ encodeCommittedLogUpProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeCommittedLogUpProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7⟩
  unfold decodeCommittedLogUpProof encodeCommittedLogUpProof
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeTraceSliceRef_encodeTraceSliceRef_append _ h1, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.multiplicitiesSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h2, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeTraceSliceRef p.activeTableSlice),
      decodeOption_encodeOption_append encodeTraceSliceRef decodeTraceSliceRef
        WellSizedTraceSliceRef (fun x hx => decodeTraceSliceRef_encodeTraceSliceRef_append x hx) _ h3,
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeTraceSliceRef p.limbsHiSlice),
      decodeOption_encodeOption_append encodeTraceSliceRef decodeTraceSliceRef
        WellSizedTraceSliceRef (fun x hx => decodeTraceSliceRef_encodeTraceSliceRef_append x hx) _ h4,
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.claimedRationalSum), decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.claimedRationalSum, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.lhsSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h5, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.rhsSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h6, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceOpeningProof p.traceOpening), decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h7]
  cases p
  simp [Nat.add_assoc]

theorem decodeCommittedLogUpProof_encodeCommittedLogUpProof
    (p : KVProve.CommittedLogUpProof) (hp : WellSizedCommittedLogUpProof p) :
    decodeCommittedLogUpProof (encodeCommittedLogUpProof p) 0 =
      some (p, (encodeCommittedLogUpProof p).size) := by
  have h := decodeCommittedLogUpProof_encodeCommittedLogUpProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-! ### 2.4 `SuccinctRMSNormProof`, `HiddenMoERouterProof`, `HiddenSingleExpertFFNProof`, `HiddenMoEExpertFFNProof`, `SuccinctLayerTurnProof` -/

def WellSizedSuccinctRMSNormProof (p : KVProve.SuccinctRMSNormProof) : Prop :=
  WellSizedTraceSliceRef p.inputSlice ∧
  WellSizedTraceSliceRef p.quotientSlice ∧
  WellSizedTraceSliceRef p.outSlice ∧
  WellSizedMaskedSumcheckProof p.sqSumcheck ∧
  WellSizedCommittedLogUpProof p.fits16Proof ∧
  WellSizedCommittedLogUpProof p.clampProof ∧
  WellSizedTraceOpeningProof p.traceOpening

def encodeSuccinctRMSNormProof (p : KVProve.SuccinctRMSNormProof) : ByteArray :=
  encodeTraceSliceRef p.inputSlice ++
  encodeTraceSliceRef p.quotientSlice ++
  encodeTraceSliceRef p.outSlice ++
  encodeE p.claimedSumSquaresEval ++
  encodeMaskedSumcheckProof p.sqSumcheck ++
  encodeCommittedLogUpProof p.fits16Proof ++
  encodeCommittedLogUpProof p.clampProof ++
  encodeTraceOpeningProof p.traceOpening

def decodeSuccinctRMSNormProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.SuccinctRMSNormProof × Nat) := do
  let (inputSlice, off1) ← decodeTraceSliceRef bs off
  let (quotientSlice, off2) ← decodeTraceSliceRef bs off1
  let (outSlice, off3) ← decodeTraceSliceRef bs off2
  let (claimedSumSquaresEval, off4) ← decodeE bs off3
  let (sqSumcheck, off5) ← decodeMaskedSumcheckProof bs off4
  let (fits16Proof, off6) ← decodeCommittedLogUpProof bs off5
  let (clampProof, off7) ← decodeCommittedLogUpProof bs off6
  let (traceOpening, off8) ← decodeTraceOpeningProof bs off7
  pure ({ inputSlice := inputSlice, quotientSlice := quotientSlice, outSlice := outSlice,
          claimedSumSquaresEval := claimedSumSquaresEval, sqSumcheck := sqSumcheck,
          fits16Proof := fits16Proof, clampProof := clampProof,
          traceOpening := traceOpening }, off8)

theorem decodeSuccinctRMSNormProof_encodeSuccinctRMSNormProof_append
    (p : KVProve.SuccinctRMSNormProof) (hp : WellSizedSuccinctRMSNormProof p)
    (pfx rest : ByteArray) :
    decodeSuccinctRMSNormProof (pfx ++ encodeSuccinctRMSNormProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeSuccinctRMSNormProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7⟩
  unfold decodeSuccinctRMSNormProof encodeSuccinctRMSNormProof
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeTraceSliceRef_encodeTraceSliceRef_append _ h1, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.quotientSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h2, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.outSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h3, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.claimedSumSquaresEval), decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.claimedSumSquaresEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.sqSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h4, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeCommittedLogUpProof p.fits16Proof), decodeCommittedLogUpProof_encodeCommittedLogUpProof_append _ h5, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeCommittedLogUpProof p.clampProof), decodeCommittedLogUpProof_encodeCommittedLogUpProof_append _ h6, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceOpeningProof p.traceOpening), decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h7]
  cases p
  simp [Nat.add_assoc]

theorem decodeSuccinctRMSNormProof_encodeSuccinctRMSNormProof
    (p : KVProve.SuccinctRMSNormProof) (hp : WellSizedSuccinctRMSNormProof p) :
    decodeSuccinctRMSNormProof (encodeSuccinctRMSNormProof p) 0 =
      some (p, (encodeSuccinctRMSNormProof p).size) := by
  have h := decodeSuccinctRMSNormProof_encodeSuccinctRMSNormProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedHiddenMoERouterProof (p : KVProve.HiddenMoERouterProof) : Prop :=
  WellSizedTraceSliceRef p.inputSlice ∧
  WellSizedTraceSliceRef p.routerLogitsSlice ∧
  WellSizedTraceSliceRef p.selectorMaskSlice ∧
  WellSizedTraceSliceRef p.gatingWeightsSlice ∧
  WellSizedTraceSliceRef p.scaledInputSlice ∧
  WellSizedMaskedSumcheckProof p.routerMatMulSumcheck ∧
  WellSizedCommittedLogUpProof p.routerClampProof ∧
  WellSizedMaskedSumcheckProof p.topKSelectionSumcheck ∧
  WellSizedCommittedLogUpProof p.sigmoidLogUp ∧
  WellSizedTraceOpeningProof p.traceOpening

def encodeHiddenMoERouterProof (p : KVProve.HiddenMoERouterProof) : ByteArray :=
  encodeTraceSliceRef p.inputSlice ++
  encodeTraceSliceRef p.routerLogitsSlice ++
  encodeTraceSliceRef p.selectorMaskSlice ++
  encodeTraceSliceRef p.gatingWeightsSlice ++
  encodeTraceSliceRef p.scaledInputSlice ++
  encodeMaskedSumcheckProof p.routerMatMulSumcheck ++
  encodeCommittedLogUpProof p.routerClampProof ++
  encodeMaskedSumcheckProof p.topKSelectionSumcheck ++
  encodeCommittedLogUpProof p.sigmoidLogUp ++
  encodeTraceOpeningProof p.traceOpening

def decodeHiddenMoERouterProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.HiddenMoERouterProof × Nat) := do
  let (inputSlice, off1) ← decodeTraceSliceRef bs off
  let (routerLogitsSlice, off2) ← decodeTraceSliceRef bs off1
  let (selectorMaskSlice, off3) ← decodeTraceSliceRef bs off2
  let (gatingWeightsSlice, off4) ← decodeTraceSliceRef bs off3
  let (scaledInputSlice, off5) ← decodeTraceSliceRef bs off4
  let (routerMatMulSumcheck, off6) ← decodeMaskedSumcheckProof bs off5
  let (routerClampProof, off7) ← decodeCommittedLogUpProof bs off6
  let (topKSelectionSumcheck, off8) ← decodeMaskedSumcheckProof bs off7
  let (sigmoidLogUp, off9) ← decodeCommittedLogUpProof bs off8
  let (traceOpening, off10) ← decodeTraceOpeningProof bs off9
  pure ({ inputSlice := inputSlice, routerLogitsSlice := routerLogitsSlice,
          selectorMaskSlice := selectorMaskSlice, gatingWeightsSlice := gatingWeightsSlice,
          scaledInputSlice := scaledInputSlice, routerMatMulSumcheck := routerMatMulSumcheck,
          routerClampProof := routerClampProof, topKSelectionSumcheck := topKSelectionSumcheck,
          sigmoidLogUp := sigmoidLogUp, traceOpening := traceOpening }, off10)

theorem decodeHiddenMoERouterProof_encodeHiddenMoERouterProof_append
    (p : KVProve.HiddenMoERouterProof) (hp : WellSizedHiddenMoERouterProof p)
    (pfx rest : ByteArray) :
    decodeHiddenMoERouterProof (pfx ++ encodeHiddenMoERouterProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeHiddenMoERouterProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩
  unfold decodeHiddenMoERouterProof encodeHiddenMoERouterProof
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeTraceSliceRef_encodeTraceSliceRef_append _ h1, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.routerLogitsSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h2, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.selectorMaskSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h3, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.gatingWeightsSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h4, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.scaledInputSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h5, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.routerMatMulSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h6, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeCommittedLogUpProof p.routerClampProof), decodeCommittedLogUpProof_encodeCommittedLogUpProof_append _ h7, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.topKSelectionSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h8, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeCommittedLogUpProof p.sigmoidLogUp), decodeCommittedLogUpProof_encodeCommittedLogUpProof_append _ h9, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceOpeningProof p.traceOpening), decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h10]
  cases p
  simp [Nat.add_assoc]

theorem decodeHiddenMoERouterProof_encodeHiddenMoERouterProof
    (p : KVProve.HiddenMoERouterProof) (hp : WellSizedHiddenMoERouterProof p) :
    decodeHiddenMoERouterProof (encodeHiddenMoERouterProof p) 0 =
      some (p, (encodeHiddenMoERouterProof p).size) := by
  have h := decodeHiddenMoERouterProof_encodeHiddenMoERouterProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedHiddenSingleExpertFFNProof (p : KVProve.HiddenSingleExpertFFNProof) : Prop :=
  WellSizedTraceSliceRef p.selectorMaskSlice ∧
  WellSizedTraceSliceRef p.inputSlice ∧
  WellSizedTraceSliceRef p.gateSlice ∧
  WellSizedTraceSliceRef p.upSlice ∧
  WellSizedTraceSliceRef p.downSlice ∧
  WellSizedMaskedSumcheckProof p.gateUpSumcheck ∧
  WellSizedCommittedLogUpProof p.fits16Proof ∧
  WellSizedCommittedLogUpProof p.siluLogUp ∧
  WellSizedMaskedSumcheckProof p.downSumcheck ∧
  WellSizedTraceOpeningProof p.traceOpening

def encodeHiddenSingleExpertFFNProof (p : KVProve.HiddenSingleExpertFFNProof) : ByteArray :=
  encodeTraceSliceRef p.selectorMaskSlice ++
  encodeTraceSliceRef p.inputSlice ++
  encodeTraceSliceRef p.gateSlice ++
  encodeTraceSliceRef p.upSlice ++
  encodeTraceSliceRef p.downSlice ++
  encodeMaskedSumcheckProof p.gateUpSumcheck ++
  encodeCommittedLogUpProof p.fits16Proof ++
  encodeCommittedLogUpProof p.siluLogUp ++
  encodeMaskedSumcheckProof p.downSumcheck ++
  encodeTraceOpeningProof p.traceOpening

def decodeHiddenSingleExpertFFNProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.HiddenSingleExpertFFNProof × Nat) := do
  let (selectorMaskSlice, off1) ← decodeTraceSliceRef bs off
  let (inputSlice, off2) ← decodeTraceSliceRef bs off1
  let (gateSlice, off3) ← decodeTraceSliceRef bs off2
  let (upSlice, off4) ← decodeTraceSliceRef bs off3
  let (downSlice, off5) ← decodeTraceSliceRef bs off4
  let (gateUpSumcheck, off6) ← decodeMaskedSumcheckProof bs off5
  let (fits16Proof, off7) ← decodeCommittedLogUpProof bs off6
  let (siluLogUp, off8) ← decodeCommittedLogUpProof bs off7
  let (downSumcheck, off9) ← decodeMaskedSumcheckProof bs off8
  let (traceOpening, off10) ← decodeTraceOpeningProof bs off9
  pure ({ selectorMaskSlice := selectorMaskSlice, inputSlice := inputSlice,
          gateSlice := gateSlice, upSlice := upSlice, downSlice := downSlice,
          gateUpSumcheck := gateUpSumcheck, fits16Proof := fits16Proof,
          siluLogUp := siluLogUp, downSumcheck := downSumcheck,
          traceOpening := traceOpening }, off10)

theorem decodeHiddenSingleExpertFFNProof_encodeHiddenSingleExpertFFNProof_append
    (p : KVProve.HiddenSingleExpertFFNProof) (hp : WellSizedHiddenSingleExpertFFNProof p)
    (pfx rest : ByteArray) :
    decodeHiddenSingleExpertFFNProof (pfx ++ encodeHiddenSingleExpertFFNProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeHiddenSingleExpertFFNProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩
  unfold decodeHiddenSingleExpertFFNProof encodeHiddenSingleExpertFFNProof
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeTraceSliceRef_encodeTraceSliceRef_append _ h1, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.inputSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h2, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.gateSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h3, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.upSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h4, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.downSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h5, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.gateUpSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h6, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeCommittedLogUpProof p.fits16Proof), decodeCommittedLogUpProof_encodeCommittedLogUpProof_append _ h7, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeCommittedLogUpProof p.siluLogUp), decodeCommittedLogUpProof_encodeCommittedLogUpProof_append _ h8, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.downSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h9, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceOpeningProof p.traceOpening), decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h10]
  cases p
  simp [Nat.add_assoc]

theorem decodeHiddenSingleExpertFFNProof_encodeHiddenSingleExpertFFNProof
    (p : KVProve.HiddenSingleExpertFFNProof) (hp : WellSizedHiddenSingleExpertFFNProof p) :
    decodeHiddenSingleExpertFFNProof (encodeHiddenSingleExpertFFNProof p) 0 =
      some (p, (encodeHiddenSingleExpertFFNProof p).size) := by
  have h := decodeHiddenSingleExpertFFNProof_encodeHiddenSingleExpertFFNProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedHiddenMoEExpertFFNProof (p : KVProve.HiddenMoEExpertFFNProof) : Prop :=
  WellSizedHiddenSingleExpertFFNProof p.sharedExpert ∧
  p.activeExperts.size < UInt64.size ∧
  (∀ e ∈ p.activeExperts.toList, WellSizedHiddenSingleExpertFFNProof e) ∧
  WellSizedMaskedSumcheckProof p.weightedResidualSumcheck ∧
  WellSizedTraceSliceRef p.outSlice ∧
  WellSizedTraceOpeningProof p.traceOpening

def encodeHiddenMoEExpertFFNProof (p : KVProve.HiddenMoEExpertFFNProof) : ByteArray :=
  encodeHiddenSingleExpertFFNProof p.sharedExpert ++
  encodeArray encodeHiddenSingleExpertFFNProof p.activeExperts ++
  encodeMaskedSumcheckProof p.weightedResidualSumcheck ++
  encodeTraceSliceRef p.outSlice ++
  encodeTraceOpeningProof p.traceOpening

def decodeHiddenMoEExpertFFNProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.HiddenMoEExpertFFNProof × Nat) := do
  let (sharedExpert, off1) ← decodeHiddenSingleExpertFFNProof bs off
  let (activeExperts, off2) ← decodeArray decodeHiddenSingleExpertFFNProof bs off1
  let (weightedResidualSumcheck, off3) ← decodeMaskedSumcheckProof bs off2
  let (outSlice, off4) ← decodeTraceSliceRef bs off3
  let (traceOpening, off5) ← decodeTraceOpeningProof bs off4
  pure ({ sharedExpert := sharedExpert, activeExperts := activeExperts,
          weightedResidualSumcheck := weightedResidualSumcheck, outSlice := outSlice,
          traceOpening := traceOpening }, off5)

theorem decodeHiddenMoEExpertFFNProof_encodeHiddenMoEExpertFFNProof_append
    (p : KVProve.HiddenMoEExpertFFNProof) (hp : WellSizedHiddenMoEExpertFFNProof p)
    (pfx rest : ByteArray) :
    decodeHiddenMoEExpertFFNProof (pfx ++ encodeHiddenMoEExpertFFNProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeHiddenMoEExpertFFNProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6⟩
  unfold decodeHiddenMoEExpertFFNProof encodeHiddenMoEExpertFFNProof
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeHiddenSingleExpertFFNProof_encodeHiddenSingleExpertFFNProof_append _ h1, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeHiddenSingleExpertFFNProof p.activeExperts),
      decodeArray_encodeArray_append encodeHiddenSingleExpertFFNProof decodeHiddenSingleExpertFFNProof
        WellSizedHiddenSingleExpertFFNProof
        (fun x hx => decodeHiddenSingleExpertFFNProof_encodeHiddenSingleExpertFFNProof_append x hx) p.activeExperts h2 h3,
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.weightedResidualSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h4, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.outSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h5, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceOpeningProof p.traceOpening), decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h6]
  cases p
  simp [Nat.add_assoc]

theorem decodeHiddenMoEExpertFFNProof_encodeHiddenMoEExpertFFNProof
    (p : KVProve.HiddenMoEExpertFFNProof) (hp : WellSizedHiddenMoEExpertFFNProof p) :
    decodeHiddenMoEExpertFFNProof (encodeHiddenMoEExpertFFNProof p) 0 =
      some (p, (encodeHiddenMoEExpertFFNProof p).size) := by
  have h := decodeHiddenMoEExpertFFNProof_encodeHiddenMoEExpertFFNProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedSuccinctLayerTurnProof (p : KVProve.SuccinctLayerTurnProof) : Prop :=
  p.layerIdx < UInt64.size ∧
  WellSizedSuccinctRMSNormProof p.attnNorm ∧
  WellSizedTraceSliceRef p.qSlice ∧
  WellSizedTraceSliceRef p.kSlice ∧
  WellSizedTraceSliceRef p.vSlice ∧
  WellSizedMaskedSumcheckProof p.qkvSumcheck ∧
  WellSizedCommittedLogUpProof p.qkvFits16Proof ∧
  WellSizedCommittedLogUpProof p.qkvClampProof ∧
  p.crossScoreSumchecks.size < UInt64.size ∧
  (∀ sc ∈ p.crossScoreSumchecks.toList, WellSizedMaskedSumcheckProof sc) ∧
  WellSizedZKRSFoldedKVOpeningProof p.pastKVOpening ∧
  WellSizedCommittedLogUpProof p.exLogUp ∧
  WellSizedMaskedSumcheckProof p.woSumcheck ∧
  WellSizedTraceSliceRef p.attnOutSlice ∧
  WellSizedSuccinctRMSNormProof p.ffnNorm ∧
  (∀ s, p.denseGateSlice = some s → WellSizedTraceSliceRef s) ∧
  (∀ s, p.denseUpSlice = some s → WellSizedTraceSliceRef s) ∧
  (∀ s, p.denseDownSlice = some s → WellSizedTraceSliceRef s) ∧
  (∀ s, p.denseGateUpSumcheck = some s → WellSizedMaskedSumcheckProof s) ∧
  (∀ s, p.denseFits16Proof = some s → WellSizedCommittedLogUpProof s) ∧
  (∀ s, p.denseSiluLogUp = some s → WellSizedCommittedLogUpProof s) ∧
  (∀ s, p.denseDownSumcheck = some s → WellSizedMaskedSumcheckProof s) ∧
  (∀ s, p.moeRouter = some s → WellSizedHiddenMoERouterProof s) ∧
  (∀ s, p.moeExpertFFN = some s → WellSizedHiddenMoEExpertFFNProof s) ∧
  WellSizedTraceSliceRef p.layerOutSlice ∧
  WellSizedTraceOpeningProof p.layerTraceOpening

def encodeSuccinctLayerTurnProof (p : KVProve.SuccinctLayerTurnProof) : ByteArray :=
  encodeNat p.layerIdx ++
  encodeBool p.isMixture ++
  encodeSuccinctRMSNormProof p.attnNorm ++
  encodeTraceSliceRef p.qSlice ++
  encodeTraceSliceRef p.kSlice ++
  encodeTraceSliceRef p.vSlice ++
  encodeMaskedSumcheckProof p.qkvSumcheck ++
  encodeCommittedLogUpProof p.qkvFits16Proof ++
  encodeCommittedLogUpProof p.qkvClampProof ++
  encodeArray encodeMaskedSumcheckProof p.crossScoreSumchecks ++
  encodeZKRSFoldedKVOpening p.pastKVOpening ++
  encodeCommittedLogUpProof p.exLogUp ++
  encodeMaskedSumcheckProof p.woSumcheck ++
  encodeTraceSliceRef p.attnOutSlice ++
  encodeSuccinctRMSNormProof p.ffnNorm ++
  encodeOption encodeTraceSliceRef p.denseGateSlice ++
  encodeOption encodeTraceSliceRef p.denseUpSlice ++
  encodeOption encodeTraceSliceRef p.denseDownSlice ++
  encodeOption encodeMaskedSumcheckProof p.denseGateUpSumcheck ++
  encodeOption encodeCommittedLogUpProof p.denseFits16Proof ++
  encodeOption encodeCommittedLogUpProof p.denseSiluLogUp ++
  encodeOption encodeMaskedSumcheckProof p.denseDownSumcheck ++
  encodeOption encodeHiddenMoERouterProof p.moeRouter ++
  encodeOption encodeHiddenMoEExpertFFNProof p.moeExpertFFN ++
  encodeTraceSliceRef p.layerOutSlice ++
  encodeTraceOpeningProof p.layerTraceOpening

def decodeSuccinctLayerTurnProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.SuccinctLayerTurnProof × Nat) := do
  let (layerIdx, off1) ← decodeNat bs off
  let (isMixture, off2) ← decodeBool bs off1
  let (attnNorm, off3) ← decodeSuccinctRMSNormProof bs off2
  let (qSlice, off4) ← decodeTraceSliceRef bs off3
  let (kSlice, off5) ← decodeTraceSliceRef bs off4
  let (vSlice, off6) ← decodeTraceSliceRef bs off5
  let (qkvSumcheck, off7) ← decodeMaskedSumcheckProof bs off6
  let (qkvFits16Proof, off8) ← decodeCommittedLogUpProof bs off7
  let (qkvClampProof, off9) ← decodeCommittedLogUpProof bs off8
  let (crossScoreSumchecks, off10) ← decodeArray decodeMaskedSumcheckProof bs off9
  let (pastKVOpening, off11) ← decodeZKRSFoldedKVOpening bs off10
  let (exLogUp, off12) ← decodeCommittedLogUpProof bs off11
  let (woSumcheck, off13) ← decodeMaskedSumcheckProof bs off12
  let (attnOutSlice, off14) ← decodeTraceSliceRef bs off13
  let (ffnNorm, off15) ← decodeSuccinctRMSNormProof bs off14
  let (denseGateSlice, off16) ← decodeOption decodeTraceSliceRef bs off15
  let (denseUpSlice, off17) ← decodeOption decodeTraceSliceRef bs off16
  let (denseDownSlice, off18) ← decodeOption decodeTraceSliceRef bs off17
  let (denseGateUpSumcheck, off19) ← decodeOption decodeMaskedSumcheckProof bs off18
  let (denseFits16Proof, off20) ← decodeOption decodeCommittedLogUpProof bs off19
  let (denseSiluLogUp, off21) ← decodeOption decodeCommittedLogUpProof bs off20
  let (denseDownSumcheck, off22) ← decodeOption decodeMaskedSumcheckProof bs off21
  let (moeRouter, off23) ← decodeOption decodeHiddenMoERouterProof bs off22
  let (moeExpertFFN, off24) ← decodeOption decodeHiddenMoEExpertFFNProof bs off23
  let (layerOutSlice, off25) ← decodeTraceSliceRef bs off24
  let (layerTraceOpening, off26) ← decodeTraceOpeningProof bs off25
  pure ({ layerIdx := layerIdx, isMixture := isMixture, attnNorm := attnNorm,
          qSlice := qSlice, kSlice := kSlice, vSlice := vSlice,
          qkvSumcheck := qkvSumcheck, qkvFits16Proof := qkvFits16Proof,
          qkvClampProof := qkvClampProof, crossScoreSumchecks := crossScoreSumchecks,
          pastKVOpening := pastKVOpening, exLogUp := exLogUp, woSumcheck := woSumcheck,
          attnOutSlice := attnOutSlice, ffnNorm := ffnNorm,
          denseGateSlice := denseGateSlice, denseUpSlice := denseUpSlice,
          denseDownSlice := denseDownSlice, denseGateUpSumcheck := denseGateUpSumcheck,
          denseFits16Proof := denseFits16Proof, denseSiluLogUp := denseSiluLogUp,
          denseDownSumcheck := denseDownSumcheck, moeRouter := moeRouter,
          moeExpertFFN := moeExpertFFN, layerOutSlice := layerOutSlice,
          layerTraceOpening := layerTraceOpening }, off26)

theorem decodeSuccinctLayerTurnProof_encodeSuccinctLayerTurnProof_append
    (p : KVProve.SuccinctLayerTurnProof) (hp : WellSizedSuccinctLayerTurnProof p)
    (pfx rest : ByteArray) :
    decodeSuccinctLayerTurnProof (pfx ++ encodeSuccinctLayerTurnProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeSuccinctLayerTurnProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15,
                  h16, h17, h18, h19, h20, h21, h22, h23, h24, h25, h26⟩
  unfold decodeSuccinctLayerTurnProof encodeSuccinctLayerTurnProof
  have hbuf :
      pfx ++ (encodeNat p.layerIdx ++ encodeBool p.isMixture ++
        encodeSuccinctRMSNormProof p.attnNorm ++ encodeTraceSliceRef p.qSlice ++
        encodeTraceSliceRef p.kSlice ++ encodeTraceSliceRef p.vSlice ++
        encodeMaskedSumcheckProof p.qkvSumcheck ++ encodeCommittedLogUpProof p.qkvFits16Proof ++
        encodeCommittedLogUpProof p.qkvClampProof ++
        encodeArray encodeMaskedSumcheckProof p.crossScoreSumchecks ++
        encodeZKRSFoldedKVOpening p.pastKVOpening ++ encodeCommittedLogUpProof p.exLogUp ++
        encodeMaskedSumcheckProof p.woSumcheck ++ encodeTraceSliceRef p.attnOutSlice ++
        encodeSuccinctRMSNormProof p.ffnNorm ++
        encodeOption encodeTraceSliceRef p.denseGateSlice ++
        encodeOption encodeTraceSliceRef p.denseUpSlice ++
        encodeOption encodeTraceSliceRef p.denseDownSlice ++
        encodeOption encodeMaskedSumcheckProof p.denseGateUpSumcheck ++
        encodeOption encodeCommittedLogUpProof p.denseFits16Proof ++
        encodeOption encodeCommittedLogUpProof p.denseSiluLogUp ++
        encodeOption encodeMaskedSumcheckProof p.denseDownSumcheck ++
        encodeOption encodeHiddenMoERouterProof p.moeRouter ++
        encodeOption encodeHiddenMoEExpertFFNProof p.moeExpertFFN ++
        encodeTraceSliceRef p.layerOutSlice ++
        encodeTraceOpeningProof p.layerTraceOpening) ++ rest =
      pfx ++ (encodeNat p.layerIdx ++ (encodeBool p.isMixture ++
        (encodeSuccinctRMSNormProof p.attnNorm ++ (encodeTraceSliceRef p.qSlice ++
        (encodeTraceSliceRef p.kSlice ++ (encodeTraceSliceRef p.vSlice ++
        (encodeMaskedSumcheckProof p.qkvSumcheck ++ (encodeCommittedLogUpProof p.qkvFits16Proof ++
        (encodeCommittedLogUpProof p.qkvClampProof ++
        (encodeArray encodeMaskedSumcheckProof p.crossScoreSumchecks ++
        (encodeZKRSFoldedKVOpening p.pastKVOpening ++ (encodeCommittedLogUpProof p.exLogUp ++
        (encodeMaskedSumcheckProof p.woSumcheck ++ (encodeTraceSliceRef p.attnOutSlice ++
        (encodeSuccinctRMSNormProof p.ffnNorm ++
        (encodeOption encodeTraceSliceRef p.denseGateSlice ++
        (encodeOption encodeTraceSliceRef p.denseUpSlice ++
        (encodeOption encodeTraceSliceRef p.denseDownSlice ++
        (encodeOption encodeMaskedSumcheckProof p.denseGateUpSumcheck ++
        (encodeOption encodeCommittedLogUpProof p.denseFits16Proof ++
        (encodeOption encodeCommittedLogUpProof p.denseSiluLogUp ++
        (encodeOption encodeMaskedSumcheckProof p.denseDownSumcheck ++
        (encodeOption encodeHiddenMoERouterProof p.moeRouter ++
        (encodeOption encodeHiddenMoEExpertFFNProof p.moeExpertFFN ++
        (encodeTraceSliceRef p.layerOutSlice ++
        (encodeTraceOpeningProof p.layerTraceOpening ++ rest)))))))))))))))))))))))))) := by
    repeat rw [byteArray_append_assoc]
  rw [hbuf]
  rw [← byteArray_append_assoc pfx, decodeNat_encodeNat_append _ h1, opt_some_bind]; dsimp only; rw [← encodeNat_size p.layerIdx, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeBool p.isMixture), decodeBool_encodeBool_append, opt_some_bind]; dsimp only; rw [← encodeBool_size p.isMixture, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeSuccinctRMSNormProof p.attnNorm), decodeSuccinctRMSNormProof_encodeSuccinctRMSNormProof_append _ h2, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.qSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h3, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.kSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h4, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.vSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h5, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.qkvSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h6, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeCommittedLogUpProof p.qkvFits16Proof), decodeCommittedLogUpProof_encodeCommittedLogUpProof_append _ h7, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeCommittedLogUpProof p.qkvClampProof), decodeCommittedLogUpProof_encodeCommittedLogUpProof_append _ h8, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeMaskedSumcheckProof p.crossScoreSumchecks),
      decodeArray_encodeArray_append encodeMaskedSumcheckProof decodeMaskedSumcheckProof
        WellSizedMaskedSumcheckProof
        (fun x hx => decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append x hx) p.crossScoreSumchecks h9 h10,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeZKRSFoldedKVOpening p.pastKVOpening), decodeZKRSFoldedKVOpening_encodeZKRSFoldedKVOpening_append _ h11, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeCommittedLogUpProof p.exLogUp), decodeCommittedLogUpProof_encodeCommittedLogUpProof_append _ h12, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.woSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h13, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.attnOutSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h14, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeSuccinctRMSNormProof p.ffnNorm), decodeSuccinctRMSNormProof_encodeSuccinctRMSNormProof_append _ h15, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeTraceSliceRef p.denseGateSlice),
      decodeOption_encodeOption_append encodeTraceSliceRef decodeTraceSliceRef
        WellSizedTraceSliceRef (fun x hx => decodeTraceSliceRef_encodeTraceSliceRef_append x hx) _ h16,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeTraceSliceRef p.denseUpSlice),
      decodeOption_encodeOption_append encodeTraceSliceRef decodeTraceSliceRef
        WellSizedTraceSliceRef (fun x hx => decodeTraceSliceRef_encodeTraceSliceRef_append x hx) _ h17,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeTraceSliceRef p.denseDownSlice),
      decodeOption_encodeOption_append encodeTraceSliceRef decodeTraceSliceRef
        WellSizedTraceSliceRef (fun x hx => decodeTraceSliceRef_encodeTraceSliceRef_append x hx) _ h18,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeMaskedSumcheckProof p.denseGateUpSumcheck),
      decodeOption_encodeOption_append encodeMaskedSumcheckProof decodeMaskedSumcheckProof
        WellSizedMaskedSumcheckProof (fun x hx => decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append x hx) _ h19,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeCommittedLogUpProof p.denseFits16Proof),
      decodeOption_encodeOption_append encodeCommittedLogUpProof decodeCommittedLogUpProof
        WellSizedCommittedLogUpProof (fun x hx => decodeCommittedLogUpProof_encodeCommittedLogUpProof_append x hx) _ h20,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeCommittedLogUpProof p.denseSiluLogUp),
      decodeOption_encodeOption_append encodeCommittedLogUpProof decodeCommittedLogUpProof
        WellSizedCommittedLogUpProof (fun x hx => decodeCommittedLogUpProof_encodeCommittedLogUpProof_append x hx) _ h21,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeMaskedSumcheckProof p.denseDownSumcheck),
      decodeOption_encodeOption_append encodeMaskedSumcheckProof decodeMaskedSumcheckProof
        WellSizedMaskedSumcheckProof (fun x hx => decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append x hx) _ h22,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeHiddenMoERouterProof p.moeRouter),
      decodeOption_encodeOption_append encodeHiddenMoERouterProof decodeHiddenMoERouterProof
        WellSizedHiddenMoERouterProof (fun x hx => decodeHiddenMoERouterProof_encodeHiddenMoERouterProof_append x hx) _ h23,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeOption encodeHiddenMoEExpertFFNProof p.moeExpertFFN),
      decodeOption_encodeOption_append encodeHiddenMoEExpertFFNProof decodeHiddenMoEExpertFFNProof
        WellSizedHiddenMoEExpertFFNProof (fun x hx => decodeHiddenMoEExpertFFNProof_encodeHiddenMoEExpertFFNProof_append x hx) _ h24,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.layerOutSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h25, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceOpeningProof p.layerTraceOpening), decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h26, opt_some_bind]; dsimp only
  cases p
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeSuccinctLayerTurnProof_encodeSuccinctLayerTurnProof
    (p : KVProve.SuccinctLayerTurnProof) (hp : WellSizedSuccinctLayerTurnProof p) :
    decodeSuccinctLayerTurnProof (encodeSuccinctLayerTurnProof p) 0 =
      some (p, (encodeSuccinctLayerTurnProof p).size) := by
  have h := decodeSuccinctLayerTurnProof_encodeSuccinctLayerTurnProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-! ### 2.5 `FLeafColOpening`, `KVCompactionMergeProof`, `SuccinctTurnProof`, `BudgetState`, `SessionStateM32`, `TurnVerdict` -/

def WellSizedFLeafColOpening (p : KVProve.FLeafColOpening) : Prop :=
  p.colIdx < UInt64.size ∧
  p.blockCols.size < UInt64.size ∧
  (∀ col ∈ p.blockCols.toList, col.size < UInt64.size) ∧
  p.blockSalts.size < UInt64.size ∧
  (∀ d ∈ p.blockSalts.toList, d.size = 32) ∧
  p.merklePaths.size < UInt64.size ∧
  (∀ mp ∈ p.merklePaths.toList, WellSizedMerklePath mp)

def encodeFLeafColOpening (p : KVProve.FLeafColOpening) : ByteArray :=
  encodeNat p.colIdx ++
  encodeArray (encodeArray encodeF) p.blockCols ++
  encodeArray encodeDigest p.blockSalts ++
  encodeArray encodeMerklePath p.merklePaths

def decodeFLeafColOpening (bs : ByteArray) (off : Nat) :
    Option (KVProve.FLeafColOpening × Nat) := do
  let (colIdx, off1) ← decodeNat bs off
  let (blockCols, off2) ← decodeArray (decodeArray decodeF) bs off1
  let (blockSalts, off3) ← decodeArray decodeDigest bs off2
  let (merklePaths, off4) ← decodeArray decodeMerklePath bs off3
  pure ({ colIdx := colIdx, blockCols := blockCols, blockSalts := blockSalts,
          merklePaths := merklePaths }, off4)

theorem decodeFLeafColOpening_encodeFLeafColOpening_append
    (p : KVProve.FLeafColOpening) (hp : WellSizedFLeafColOpening p) (pfx rest : ByteArray) :
    decodeFLeafColOpening (pfx ++ encodeFLeafColOpening p ++ rest) pfx.size =
      some (p, pfx.size + (encodeFLeafColOpening p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7⟩
  unfold decodeFLeafColOpening encodeFLeafColOpening
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeNat_encodeNat_append _ h1, Option.bind_some, ← encodeNat_size p.colIdx, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray (encodeArray encodeF) p.blockCols),
      decodeArray_encodeArray_append (encodeArray encodeF) (decodeArray decodeF)
        (fun col => col.size < UInt64.size)
        (fun col hcol => decodeArray_encodeArray_append encodeF decodeF (fun _ => True)
          (fun x _ => decodeF_encodeF_append x) col hcol (fun _ _ => trivial))
        p.blockCols h2 h3,
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeDigest p.blockSalts),
      decodeArray_encodeArray_append encodeDigest decodeDigest (fun d => d.size = 32)
        (fun d hd pfx' rest' => by simpa [encodeDigest, hd] using decodeDigest_encodeDigest_append d hd pfx' rest')
        p.blockSalts h4 h5,
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeMerklePath p.merklePaths),
      decodeArray_encodeArray_append encodeMerklePath decodeMerklePath WellSizedMerklePath
        (fun mp hmp => decodeMerklePath_encodeMerklePath_append mp hmp) p.merklePaths h6 h7]
  cases p
  simp [Nat.add_assoc]

theorem decodeFLeafColOpening_encodeFLeafColOpening
    (p : KVProve.FLeafColOpening) (hp : WellSizedFLeafColOpening p) :
    decodeFLeafColOpening (encodeFLeafColOpening p) 0 =
      some (p, (encodeFLeafColOpening p).size) := by
  have h := decodeFLeafColOpening_encodeFLeafColOpening_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedKVCompactionMergeProof (p : KVProve.KVCompactionMergeProof) : Prop :=
  p.level < UInt64.size ∧
  WellSizedKVBlockCommitment p.leftBlock ∧
  WellSizedKVBlockCommitment p.rightBlock ∧
  WellSizedKVBlockCommitment p.mergedBlock ∧
  p.foldedLeftRow.size < UInt64.size ∧
  p.foldedRightRow.size < UInt64.size ∧
  p.foldedMergedRow.size < UInt64.size ∧
  p.colOpenings.size < UInt64.size ∧
  (∀ op ∈ p.colOpenings.toList, WellSizedFLeafColOpening op)

def encodeKVCompactionMergeProof (p : KVProve.KVCompactionMergeProof) : ByteArray :=
  encodeNat p.level ++
  encodeKVBlockCommitment p.leftBlock ++
  encodeKVBlockCommitment p.rightBlock ++
  encodeKVBlockCommitment p.mergedBlock ++
  encodeE p.claimedLeftEval ++
  encodeE p.claimedRightEval ++
  encodeE p.claimedMergedEval ++
  encodeArray encodeE p.foldedLeftRow ++
  encodeArray encodeE p.foldedRightRow ++
  encodeArray encodeE p.foldedMergedRow ++
  encodeArray encodeFLeafColOpening p.colOpenings

def decodeKVCompactionMergeProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.KVCompactionMergeProof × Nat) := do
  let (level, off1) ← decodeNat bs off
  let (leftBlock, off2) ← decodeKVBlockCommitment bs off1
  let (rightBlock, off3) ← decodeKVBlockCommitment bs off2
  let (mergedBlock, off4) ← decodeKVBlockCommitment bs off3
  let (claimedLeftEval, off5) ← decodeE bs off4
  let (claimedRightEval, off6) ← decodeE bs off5
  let (claimedMergedEval, off7) ← decodeE bs off6
  let (foldedLeftRow, off8) ← decodeArray decodeE bs off7
  let (foldedRightRow, off9) ← decodeArray decodeE bs off8
  let (foldedMergedRow, off10) ← decodeArray decodeE bs off9
  let (colOpenings, off11) ← decodeArray decodeFLeafColOpening bs off10
  pure ({ level := level, leftBlock := leftBlock, rightBlock := rightBlock,
          mergedBlock := mergedBlock, claimedLeftEval := claimedLeftEval,
          claimedRightEval := claimedRightEval, claimedMergedEval := claimedMergedEval,
          foldedLeftRow := foldedLeftRow, foldedRightRow := foldedRightRow,
          foldedMergedRow := foldedMergedRow, colOpenings := colOpenings }, off11)

theorem decodeKVCompactionMergeProof_encodeKVCompactionMergeProof_append
    (p : KVProve.KVCompactionMergeProof) (hp : WellSizedKVCompactionMergeProof p)
    (pfx rest : ByteArray) :
    decodeKVCompactionMergeProof (pfx ++ encodeKVCompactionMergeProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeKVCompactionMergeProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
  unfold decodeKVCompactionMergeProof encodeKVCompactionMergeProof
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeNat_encodeNat_append _ h1, Option.bind_some, ← encodeNat_size p.level, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeKVBlockCommitment p.leftBlock), decodeKVBlockCommitment_encodeKVBlockCommitment_append _ h2, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeKVBlockCommitment p.rightBlock), decodeKVBlockCommitment_encodeKVBlockCommitment_append _ h3, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeKVBlockCommitment p.mergedBlock), decodeKVBlockCommitment_encodeKVBlockCommitment_append _ h4, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.claimedLeftEval), decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.claimedLeftEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.claimedRightEval), decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.claimedRightEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeE p.claimedMergedEval), decodeE_encodeE_append, Option.bind_some, ← encodeE_size p.claimedMergedEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeE p.foldedLeftRow),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ => decodeE_encodeE_append x) p.foldedLeftRow h5 (fun _ _ => trivial),
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeE p.foldedRightRow),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ => decodeE_encodeE_append x) p.foldedRightRow h6 (fun _ _ => trivial),
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeE p.foldedMergedRow),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ => decodeE_encodeE_append x) p.foldedMergedRow h7 (fun _ _ => trivial),
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeFLeafColOpening p.colOpenings),
      decodeArray_encodeArray_append encodeFLeafColOpening decodeFLeafColOpening
        WellSizedFLeafColOpening (fun op hop => decodeFLeafColOpening_encodeFLeafColOpening_append op hop)
        p.colOpenings h8 h9]
  cases p
  simp [Nat.add_assoc]

theorem decodeKVCompactionMergeProof_encodeKVCompactionMergeProof
    (p : KVProve.KVCompactionMergeProof) (hp : WellSizedKVCompactionMergeProof p) :
    decodeKVCompactionMergeProof (encodeKVCompactionMergeProof p) 0 =
      some (p, (encodeKVCompactionMergeProof p).size) := by
  have h := decodeKVCompactionMergeProof_encodeKVCompactionMergeProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedSuccinctTurnProof (p : KVProve.SuccinctTurnProof) : Prop :=
  p.turnIndex < UInt64.size ∧
  p.pastLen < UInt64.size ∧
  p.chunkLen < UInt64.size ∧
  p.publicTokens.size < UInt64.size ∧
  (∀ t ∈ p.publicTokens.toList, t < UInt64.size) ∧
  p.publicChoices.size < UInt64.size ∧
  (∀ c ∈ p.publicChoices.toList, c < UInt64.size) ∧
  WellSizedTraceCommitment p.traceCommit ∧
  WellSizedZKRSRowCommitment p.newKVCommit ∧
  p.kvCompactionMerges.size < UInt64.size ∧
  (∀ m ∈ p.kvCompactionMerges.toList, WellSizedKVCompactionMergeProof m) ∧
  WellSizedTraceSliceRef p.embeddedSlice ∧
  p.embOpenings.size < UInt64.size ∧
  (∀ op ∈ p.embOpenings.toList, WellSizedZKRSColOpening op) ∧
  p.layerProofs.size < UInt64.size ∧
  (∀ lp ∈ p.layerProofs.toList, WellSizedSuccinctLayerTurnProof lp) ∧
  WellSizedTraceOpeningProof p.newKVBindOpening ∧
  WellSizedSuccinctRMSNormProof p.finalNorm ∧
  WellSizedTraceSliceRef p.logitsSlice ∧
  WellSizedMaskedSumcheckProof p.headSumcheck ∧
  WellSizedMaskedSumcheckProof p.policySumcheck ∧
  WellSizedTraceOpeningProof p.turnTraceOpening ∧
  p.turnSeal.size = 32

def encodeSuccinctTurnProof (p : KVProve.SuccinctTurnProof) : ByteArray :=
  encodeNat p.turnIndex ++
  encodeNat p.pastLen ++
  encodeNat p.chunkLen ++
  encodeArray encodeNat p.publicTokens ++
  encodeArray encodeNat p.publicChoices ++
  encodeTraceCommitment p.traceCommit ++
  encodeZKRSRowCommitment p.newKVCommit ++
  encodeArray encodeKVCompactionMergeProof p.kvCompactionMerges ++
  encodeTraceSliceRef p.embeddedSlice ++
  encodeArray encodeZKRSColOpening p.embOpenings ++
  encodeArray encodeSuccinctLayerTurnProof p.layerProofs ++
  encodeTraceOpeningProof p.newKVBindOpening ++
  encodeSuccinctRMSNormProof p.finalNorm ++
  encodeTraceSliceRef p.logitsSlice ++
  encodeMaskedSumcheckProof p.headSumcheck ++
  encodeMaskedSumcheckProof p.policySumcheck ++
  encodeTraceOpeningProof p.turnTraceOpening ++
  encodeDigest p.turnSeal

def decodeSuccinctTurnProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.SuccinctTurnProof × Nat) := do
  let (turnIndex, off1) ← decodeNat bs off
  let (pastLen, off2) ← decodeNat bs off1
  let (chunkLen, off3) ← decodeNat bs off2
  let (publicTokens, off4) ← decodeArray decodeNat bs off3
  let (publicChoices, off5) ← decodeArray decodeNat bs off4
  let (traceCommit, off6) ← decodeTraceCommitment bs off5
  let (newKVCommit, off7) ← decodeZKRSRowCommitment bs off6
  let (kvCompactionMerges, off8) ← decodeArray decodeKVCompactionMergeProof bs off7
  let (embeddedSlice, off9) ← decodeTraceSliceRef bs off8
  let (embOpenings, off10) ← decodeArray decodeZKRSColOpening bs off9
  let (layerProofs, off11) ← decodeArray decodeSuccinctLayerTurnProof bs off10
  let (newKVBindOpening, off12) ← decodeTraceOpeningProof bs off11
  let (finalNorm, off13) ← decodeSuccinctRMSNormProof bs off12
  let (logitsSlice, off14) ← decodeTraceSliceRef bs off13
  let (headSumcheck, off15) ← decodeMaskedSumcheckProof bs off14
  let (policySumcheck, off16) ← decodeMaskedSumcheckProof bs off15
  let (turnTraceOpening, off17) ← decodeTraceOpeningProof bs off16
  let (turnSeal, off18) ← decodeDigest bs off17
  pure ({ turnIndex := turnIndex, pastLen := pastLen, chunkLen := chunkLen,
          publicTokens := publicTokens, publicChoices := publicChoices,
          traceCommit := traceCommit, newKVCommit := newKVCommit,
          kvCompactionMerges := kvCompactionMerges, embeddedSlice := embeddedSlice,
          embOpenings := embOpenings, layerProofs := layerProofs,
          newKVBindOpening := newKVBindOpening, finalNorm := finalNorm,
          logitsSlice := logitsSlice, headSumcheck := headSumcheck,
          policySumcheck := policySumcheck, turnTraceOpening := turnTraceOpening,
          turnSeal := turnSeal }, off18)

theorem decodeSuccinctTurnProof_encodeSuccinctTurnProof_append
    (p : KVProve.SuccinctTurnProof) (hp : WellSizedSuccinctTurnProof p)
    (pfx rest : ByteArray) :
    decodeSuccinctTurnProof (pfx ++ encodeSuccinctTurnProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeSuccinctTurnProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14,
                  h15, h16, h17, h18, h19, h20, h21, h22, h23⟩
  unfold decodeSuccinctTurnProof encodeSuccinctTurnProof
  have hbuf :
      pfx ++ (encodeNat p.turnIndex ++ encodeNat p.pastLen ++ encodeNat p.chunkLen ++
        encodeArray encodeNat p.publicTokens ++ encodeArray encodeNat p.publicChoices ++
        encodeTraceCommitment p.traceCommit ++ encodeZKRSRowCommitment p.newKVCommit ++
        encodeArray encodeKVCompactionMergeProof p.kvCompactionMerges ++
        encodeTraceSliceRef p.embeddedSlice ++ encodeArray encodeZKRSColOpening p.embOpenings ++
        encodeArray encodeSuccinctLayerTurnProof p.layerProofs ++
        encodeTraceOpeningProof p.newKVBindOpening ++ encodeSuccinctRMSNormProof p.finalNorm ++
        encodeTraceSliceRef p.logitsSlice ++ encodeMaskedSumcheckProof p.headSumcheck ++
        encodeMaskedSumcheckProof p.policySumcheck ++
        encodeTraceOpeningProof p.turnTraceOpening ++ encodeDigest p.turnSeal) ++ rest =
      pfx ++ (encodeNat p.turnIndex ++ (encodeNat p.pastLen ++ (encodeNat p.chunkLen ++
        (encodeArray encodeNat p.publicTokens ++ (encodeArray encodeNat p.publicChoices ++
        (encodeTraceCommitment p.traceCommit ++ (encodeZKRSRowCommitment p.newKVCommit ++
        (encodeArray encodeKVCompactionMergeProof p.kvCompactionMerges ++
        (encodeTraceSliceRef p.embeddedSlice ++ (encodeArray encodeZKRSColOpening p.embOpenings ++
        (encodeArray encodeSuccinctLayerTurnProof p.layerProofs ++
        (encodeTraceOpeningProof p.newKVBindOpening ++ (encodeSuccinctRMSNormProof p.finalNorm ++
        (encodeTraceSliceRef p.logitsSlice ++ (encodeMaskedSumcheckProof p.headSumcheck ++
        (encodeMaskedSumcheckProof p.policySumcheck ++
        (encodeTraceOpeningProof p.turnTraceOpening ++ (encodeDigest p.turnSeal ++ rest)))))))))))))))))) := by
    repeat rw [byteArray_append_assoc]
  rw [hbuf]
  rw [← byteArray_append_assoc pfx, decodeNat_encodeNat_append _ h1, opt_some_bind]; dsimp only; rw [← encodeNat_size p.turnIndex, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat p.pastLen), decodeNat_encodeNat_append _ h2, opt_some_bind]; dsimp only; rw [← encodeNat_size p.pastLen, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat p.chunkLen), decodeNat_encodeNat_append _ h3, opt_some_bind]; dsimp only; rw [← encodeNat_size p.chunkLen, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeNat p.publicTokens),
      decodeArray_encodeArray_append encodeNat decodeNat (fun n => n < UInt64.size)
        (fun n hn => decodeNat_encodeNat_append n hn) p.publicTokens h4 h5,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeNat p.publicChoices),
      decodeArray_encodeArray_append encodeNat decodeNat (fun n => n < UInt64.size)
        (fun n hn => decodeNat_encodeNat_append n hn) p.publicChoices h6 h7,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceCommitment p.traceCommit), decodeTraceCommitment_encodeTraceCommitment_append _ h8, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeZKRSRowCommitment p.newKVCommit), decodeZKRSRowCommitment_encodeZKRSRowCommitment_append _ h9, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeKVCompactionMergeProof p.kvCompactionMerges),
      decodeArray_encodeArray_append encodeKVCompactionMergeProof decodeKVCompactionMergeProof
        WellSizedKVCompactionMergeProof
        (fun m hm => decodeKVCompactionMergeProof_encodeKVCompactionMergeProof_append m hm) p.kvCompactionMerges h10 h11,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.embeddedSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h12, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeZKRSColOpening p.embOpenings),
      decodeArray_encodeArray_append encodeZKRSColOpening decodeZKRSColOpening
        WellSizedZKRSColOpening
        (fun op hop => decodeZKRSColOpening_encodeZKRSColOpening_append op hop) p.embOpenings h13 h14,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeSuccinctLayerTurnProof p.layerProofs),
      decodeArray_encodeArray_append encodeSuccinctLayerTurnProof decodeSuccinctLayerTurnProof
        WellSizedSuccinctLayerTurnProof
        (fun lp hlp => decodeSuccinctLayerTurnProof_encodeSuccinctLayerTurnProof_append lp hlp) p.layerProofs h15 h16,
      opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceOpeningProof p.newKVBindOpening), decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h17, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeSuccinctRMSNormProof p.finalNorm), decodeSuccinctRMSNormProof_encodeSuccinctRMSNormProof_append _ h18, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceSliceRef p.logitsSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h19, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.headSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h20, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeMaskedSumcheckProof p.policySumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h21, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeTraceOpeningProof p.turnTraceOpening), decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h22, opt_some_bind]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeDigest p.turnSeal), decodeDigest_enc_append _ h23, opt_some_bind]; dsimp only
  cases p
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeSuccinctTurnProof_encodeSuccinctTurnProof
    (p : KVProve.SuccinctTurnProof) (hp : WellSizedSuccinctTurnProof p) :
    decodeSuccinctTurnProof (encodeSuccinctTurnProof p) 0 =
      some (p, (encodeSuccinctTurnProof p).size) := by
  have h := decodeSuccinctTurnProof_encodeSuccinctTurnProof_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedBudgetState (b : KVProve.BudgetState) : Prop :=
  b.leafTableMaxBatches < UInt64.size ∧
  b.leafTableUsedBatches < UInt64.size ∧
  b.queriesPerTurn < UInt64.size ∧
  b.kvBlockMaskBudget < UInt64.size ∧
  b.kvBlockUsedQueries < UInt64.size

def encodeBudgetState (b : KVProve.BudgetState) : ByteArray :=
  encodeNat b.leafTableMaxBatches ++
  encodeNat b.leafTableUsedBatches ++
  encodeNat b.queriesPerTurn ++
  encodeNat b.kvBlockMaskBudget ++
  encodeNat b.kvBlockUsedQueries

def decodeBudgetState (bs : ByteArray) (off : Nat) : Option (KVProve.BudgetState × Nat) := do
  let (leafTableMaxBatches, off1) ← decodeNat bs off
  let (leafTableUsedBatches, off2) ← decodeNat bs off1
  let (queriesPerTurn, off3) ← decodeNat bs off2
  let (kvBlockMaskBudget, off4) ← decodeNat bs off3
  let (kvBlockUsedQueries, off5) ← decodeNat bs off4
  pure ({ leafTableMaxBatches := leafTableMaxBatches,
          leafTableUsedBatches := leafTableUsedBatches,
          queriesPerTurn := queriesPerTurn,
          kvBlockMaskBudget := kvBlockMaskBudget,
          kvBlockUsedQueries := kvBlockUsedQueries }, off5)

theorem decodeBudgetState_encodeBudgetState_append
    (b : KVProve.BudgetState) (hb : WellSizedBudgetState b) (pfx rest : ByteArray) :
    decodeBudgetState (pfx ++ encodeBudgetState b ++ rest) pfx.size =
      some (b, pfx.size + (encodeBudgetState b).size) := by
  rcases hb with ⟨h1, h2, h3, h4, h5⟩
  unfold decodeBudgetState encodeBudgetState
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeNat_encodeNat_append _ h1, Option.bind_some, ← encodeNat_size b.leafTableMaxBatches, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat b.leafTableUsedBatches), decodeNat_encodeNat_append _ h2, Option.bind_some, ← encodeNat_size b.leafTableUsedBatches, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat b.queriesPerTurn), decodeNat_encodeNat_append _ h3, Option.bind_some, ← encodeNat_size b.queriesPerTurn, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat b.kvBlockMaskBudget), decodeNat_encodeNat_append _ h4, Option.bind_some, ← encodeNat_size b.kvBlockMaskBudget, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat b.kvBlockUsedQueries), decodeNat_encodeNat_append _ h5]
  cases b
  simp [encodeNat_size, Nat.add_assoc]

theorem decodeBudgetState_encodeBudgetState
    (b : KVProve.BudgetState) (hb : WellSizedBudgetState b) :
    decodeBudgetState (encodeBudgetState b) 0 = some (b, (encodeBudgetState b).size) := by
  have h := decodeBudgetState_encodeBudgetState_append b hb ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

def WellSizedSessionStateM32 (st : KVProve.SessionStateM32) : Prop :=
  st.weightRoot.size = 32 ∧
  st.turnsVerified < UInt64.size ∧
  st.totalTokens < UInt64.size ∧
  st.kvCommits.size < UInt64.size ∧
  (∀ c ∈ st.kvCommits.toList, WellSizedZKRSRowCommitment c) ∧
  st.transcriptSeal.size = 32 ∧
  WellSizedBudgetState st.budget

def encodeSessionStateM32 (st : KVProve.SessionStateM32) : ByteArray :=
  encodeDigest st.weightRoot ++
  encodeNat st.turnsVerified ++
  encodeNat st.totalTokens ++
  encodeArray encodeZKRSRowCommitment st.kvCommits ++
  encodeDigest st.transcriptSeal ++
  encodeBudgetState st.budget

def decodeSessionStateM32 (bs : ByteArray) (off : Nat) :
    Option (KVProve.SessionStateM32 × Nat) := do
  let (weightRoot, off1) ← decodeDigest bs off
  let (turnsVerified, off2) ← decodeNat bs off1
  let (totalTokens, off3) ← decodeNat bs off2
  let (kvCommits, off4) ← decodeArray decodeZKRSRowCommitment bs off3
  let (transcriptSeal, off5) ← decodeDigest bs off4
  let (budget, off6) ← decodeBudgetState bs off5
  pure ({ weightRoot := weightRoot, turnsVerified := turnsVerified,
          totalTokens := totalTokens, kvCommits := kvCommits,
          transcriptSeal := transcriptSeal, budget := budget }, off6)

theorem decodeSessionStateM32_encodeSessionStateM32_append
    (st : KVProve.SessionStateM32) (hst : WellSizedSessionStateM32 st) (pfx rest : ByteArray) :
    decodeSessionStateM32 (pfx ++ encodeSessionStateM32 st ++ rest) pfx.size =
      some (st, pfx.size + (encodeSessionStateM32 st).size) := by
  rcases hst with ⟨h1, h2, h3, h4, h5, h6, h7⟩
  unfold decodeSessionStateM32 encodeSessionStateM32
  simp only [Option.bind_eq_bind, byteArray_append_assoc]
  rw [← byteArray_append_assoc pfx, decodeDigest_enc_append _ h1, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat st.turnsVerified), decodeNat_encodeNat_append _ h2, Option.bind_some, ← encodeNat_size st.turnsVerified, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeNat st.totalTokens), decodeNat_encodeNat_append _ h3, Option.bind_some, ← encodeNat_size st.totalTokens, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeArray encodeZKRSRowCommitment st.kvCommits),
      decodeArray_encodeArray_append encodeZKRSRowCommitment decodeZKRSRowCommitment
        WellSizedZKRSRowCommitment
        (fun c hc => decodeZKRSRowCommitment_encodeZKRSRowCommitment_append c hc) st.kvCommits h4 h5,
      Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeDigest st.transcriptSeal), decodeDigest_enc_append _ h6, Option.bind_some, ← ByteArray.size_append]
  rw [← byteArray_append_assoc _ (encodeBudgetState st.budget), decodeBudgetState_encodeBudgetState_append _ h7]
  cases st
  simp only [Option.bind_some, pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeSessionStateM32_encodeSessionStateM32
    (st : KVProve.SessionStateM32) (hst : WellSizedSessionStateM32 st) :
    decodeSessionStateM32 (encodeSessionStateM32 st) 0 =
      some (st, (encodeSessionStateM32 st).size) := by
  have h := decodeSessionStateM32_encodeSessionStateM32_append st hst ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append, byteArray_append_empty] using h

/-- Wire-size well-formedness for `TurnVerdict`. -/
def WellSizedTurnVerdict : KVProve.TurnVerdict → Prop
  | .refusedEmpty => True
  | .accepted p => WellSizedSuccinctTurnProof p

/-- Canonical `TurnVerdict` wire encoder enforcing FlashProve's `refusedHandsOutNoProof`:
    `.refusedEmpty` encodes to **identically `0` bytes (`ByteArray.empty`)**, while
    `.accepted p` starts with tag byte `1` followed by `encodeSuccinctTurnProof p`. -/
def encodeTurnVerdict : KVProve.TurnVerdict → ByteArray
  | .refusedEmpty => ByteArray.empty
  | .accepted p => encodeU8 1 ++ encodeSuccinctTurnProof p

/-- Total `TurnVerdict` wire parser:
    - If `off == bs.size` (including `ByteArray.empty` at `off = 0`), decodes `.refusedEmpty`.
    - Otherwise reads tag byte `1` followed by `SuccinctTurnProof`. -/
def decodeTurnVerdict (bs : ByteArray) (off : Nat) : Option (KVProve.TurnVerdict × Nat) :=
  if off == bs.size then
    some (.refusedEmpty, off)
  else do
    let (tag, off1) ← decodeU8 bs off
    if tag == 1 then
      let (p, off2) ← decodeSuccinctTurnProof bs off1
      some (.accepted p, off2)
    else
      none

/-- Exact whole-buffer `TurnVerdict` parser (rejects trailing garbage bytes). -/
def decodeTurnVerdictExact (bs : ByteArray) : Option KVProve.TurnVerdict :=
  match decodeTurnVerdict bs 0 with
  | some (v, off) => if off == bs.size then some v else none
  | none => none

theorem encodeTurnVerdict_refusedEmpty :
    encodeTurnVerdict .refusedEmpty = ByteArray.empty := rfl

theorem decodeTurnVerdict_empty :
    decodeTurnVerdict ByteArray.empty 0 = some (.refusedEmpty, 0) := rfl

theorem decodeTurnVerdictExact_empty :
    decodeTurnVerdictExact ByteArray.empty = some .refusedEmpty := rfl

theorem decodeTurnVerdict_encodeTurnVerdict_accepted_append
    (p : KVProve.SuccinctTurnProof) (hp : WellSizedSuccinctTurnProof p)
    (pfx rest : ByteArray) :
    decodeTurnVerdict (pfx ++ encodeTurnVerdict (.accepted p) ++ rest) pfx.size =
      some (.accepted p, pfx.size + (encodeTurnVerdict (.accepted p)).size) := by
  unfold decodeTurnVerdict encodeTurnVerdict
  have hne : (pfx.size == (pfx ++ (encodeU8 1 ++ encodeSuccinctTurnProof p) ++ rest).size) = false := by
    have hlt : pfx.size < (pfx ++ (encodeU8 1 ++ encodeSuccinctTurnProof p) ++ rest).size := by
      simp [encodeU8_size]
      omega
    exact beq_false_of_ne (Nat.ne_of_lt hlt)
  rw [hne]
  simp only [Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind]
  have hrw1 : pfx ++ (encodeU8 1 ++ encodeSuccinctTurnProof p) ++ rest =
      pfx ++ encodeU8 1 ++ (encodeSuccinctTurnProof p ++ rest) := by
    simp only [byteArray_append_assoc]
  rw [hrw1, decodeU8_encodeU8_append]
  simp only [Option.bind_some, show ((1 : UInt8) == 1) = true by decide, ↓reduceIte]
  set p1 := pfx ++ encodeU8 1
  have hs1 : p1.size = pfx.size + 1 := by rw [ByteArray.size_append, encodeU8_size]
  have hrw2 : pfx ++ encodeU8 1 ++ (encodeSuccinctTurnProof p ++ rest) =
      p1 ++ encodeSuccinctTurnProof p ++ rest := by
    simp only [p1, byteArray_append_assoc]
  rw [hrw2, ← hs1, decodeSuccinctTurnProof_encodeSuccinctTurnProof_append p hp p1 rest]
  simp [hs1, encodeU8_size, Nat.add_assoc]

theorem decodeTurnVerdict_encodeTurnVerdict
    (v : KVProve.TurnVerdict) (hv : WellSizedTurnVerdict v) :
    decodeTurnVerdict (encodeTurnVerdict v) 0 = some (v, (encodeTurnVerdict v).size) := by
  cases v with
  | refusedEmpty => rfl
  | accepted p =>
    have h := decodeTurnVerdict_encodeTurnVerdict_accepted_append p hv ByteArray.empty ByteArray.empty
    simpa [byteArray_empty_append, byteArray_append_empty] using h

theorem decodeTurnVerdictExact_encodeTurnVerdict
    (v : KVProve.TurnVerdict) (hv : WellSizedTurnVerdict v) :
    decodeTurnVerdictExact (encodeTurnVerdict v) = some v := by
  unfold decodeTurnVerdictExact
  rw [decodeTurnVerdict_encodeTurnVerdict v hv]
  simp

/-! ## Section 3: `Rom.OComp kvRomSpec` Lifting of Full Milestone 3.2b Verifier (`verifyTurnM32`) -/

noncomputable section

private theorem pmf_pure_inj {α : Type} {a b : α} (h : PMF.pure a = PMF.pure b) : a = b := by
  have h1 := congrFun (congrArg DFunLike.coe h) a
  simp only [PMF.pure_apply, ↓reduceIte] at h1
  by_contra hne
  have hne' : a ≠ b := hne
  simp [hne'] at h1

local macro "step_prod" h:term : tactic =>
  `(tactic| (
    rw [runEager_bind_pure _ _ _ _ $h]
    try dsimp only))

local macro "step_opt" h:term : tactic =>
  `(tactic| (
    rw [runEager_bind_pure _ _ _ _ $h]
    try dsimp only
    split
    · rename_i heq
      try rw [heq]
      try erw [heq]
      rfl
    rename_i heq
    try rw [heq]
    try erw [heq]
    try dsimp only
    clear heq))

local macro "step_bool_rfl" h:term : tactic =>
  `(tactic| (
    rw [runEager_bind_pure _ _ _ _ $h]
    try dsimp only
    split <;> (rename_i heq; (try rw [heq]); rfl)))

/-- ROM-lifted `challengeVecE`: draws `k` field challenges from `tr`. -/
def romChallengeVecEGo (tag : String) :
    Nat → KVProve.Transcript → Array OnBytes.E → Rom.OComp kvRomSpec (Array OnBytes.E × KVProve.Transcript)
  | 0, tr, acc => Rom.OComp.pure (acc, tr)
  | rem + 1, tr, acc =>
    (romTranscriptChallengeE tr tag).bind fun (r, tr') =>
      romChallengeVecEGo tag rem tr' (acc.push r)

def romChallengeVecE (tr : KVProve.Transcript) (tag : String) (k : Nat) :
    Rom.OComp kvRomSpec (Array OnBytes.E × KVProve.Transcript) :=
  romChallengeVecEGo tag k tr #[]

private theorem romChallengeVecEGo_runEager (tag : String) (rem : Nat)
    (tr : KVProve.Transcript) (acc : Array OnBytes.E) :
    (romChallengeVecEGo tag rem tr acc).runEager blake2bFam =
      PMF.pure (KVProve.challengeVecE.go tag rem tr acc) := by
  induction rem generalizing tr acc with
  | zero => rfl
  | succ rem ih =>
    unfold romChallengeVecEGo KVProve.challengeVecE.go
    rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeE_runEager tr tag)]
    exact ih _ _

theorem romChallengeVecE_runEager (tr : KVProve.Transcript) (tag : String) (k : Nat) :
    (romChallengeVecE tr tag k).runEager blake2bFam =
      PMF.pure (KVProve.challengeVecE tr tag k) :=
  romChallengeVecEGo_runEager tag k tr #[]

/-- ROM-lifted `deriveZKRSQueryCols`: draws `max 1 numQueries` codeword column indices in `[0, cwW)`. -/
def romDeriveZKRSQueryColsGo (cwW : Nat) :
    Nat → KVProve.Transcript → Array Nat → Rom.OComp kvRomSpec (Array Nat × KVProve.Transcript)
  | 0, tr, acc => Rom.OComp.pure (acc, tr)
  | rem + 1, tr, acc =>
    (romTranscriptChallengeNat tr "trace.q" (max 1 cwW)).bind fun (idx, tr') =>
      romDeriveZKRSQueryColsGo cwW rem tr' (acc.push idx)

def romDeriveZKRSQueryCols (tr : KVProve.Transcript) (cwW numQueries : Nat) :
    Rom.OComp kvRomSpec (Array Nat × KVProve.Transcript) :=
  romDeriveZKRSQueryColsGo cwW (max 1 numQueries) tr #[]

private theorem romDeriveZKRSQueryColsGo_runEager (cwW rem : Nat)
    (tr : KVProve.Transcript) (acc : Array Nat) :
    (romDeriveZKRSQueryColsGo cwW rem tr acc).runEager blake2bFam =
      PMF.pure (KVProve.deriveZKRSQueryCols.go cwW rem tr acc) := by
  induction rem generalizing tr acc with
  | zero => rfl
  | succ rem ih =>
    unfold romDeriveZKRSQueryColsGo KVProve.deriveZKRSQueryCols.go
    rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeNat_runEager tr "trace.q" (max 1 cwW))]
    exact ih _ _

theorem romDeriveZKRSQueryCols_runEager (tr : KVProve.Transcript) (cwW numQueries : Nat) :
    (romDeriveZKRSQueryCols tr cwW numQueries).runEager blake2bFam =
      PMF.pure (KVProve.deriveZKRSQueryCols tr cwW numQueries) :=
  romDeriveZKRSQueryColsGo_runEager cwW (max 1 numQueries) tr #[]

/-- ROM-lifted `stepVerifyMulti` (one level of deduplicated Merkle multiproof folding). -/
def romStepVerifyMulti :
    List (Nat × ByteArray) → List ByteArray →
      Rom.OComp kvRomSpec (Option (List (Nat × ByteArray) × List ByteArray))
  | [], sibs => Rom.OComp.pure (some ([], sibs))
  | [(i, hi)], sib :: sibs =>
    (if i % 2 == 0 then romMerkleHashNode hi sib else romMerkleHashNode sib hi).bind fun parentHash =>
      Rom.OComp.pure (some ([(i / 2, parentHash)], sibs))
  | [(_, _)], [] => Rom.OComp.pure none
  | (i, hi) :: (j, hj) :: rest, sibs =>
    if i % 2 == 0 && j == i + 1 then
      (romStepVerifyMulti rest sibs).bind fun
        | none => Rom.OComp.pure none
        | some (parents, sibs') =>
          (romMerkleHashNode hi hj).bind fun parentHash =>
            Rom.OComp.pure (some ((i / 2, parentHash) :: parents, sibs'))
    else
      match sibs with
      | [] => Rom.OComp.pure none
      | sib :: sibs' =>
        (if i % 2 == 0 then romMerkleHashNode hi sib else romMerkleHashNode sib hi).bind fun parentHash =>
          (romStepVerifyMulti ((j, hj) :: rest) sibs').bind fun
            | none => Rom.OComp.pure none
            | some (parents, sibs'') =>
              Rom.OComp.pure (some ((i / 2, parentHash) :: parents, sibs''))
termination_by nodes _ => nodes.length

private theorem romStepVerifyMulti_runEager_aux :
    ∀ (n : Nat) (nodes : List (Nat × ByteArray)) (sibs : List ByteArray),
      nodes.length ≤ n →
      (romStepVerifyMulti nodes sibs).runEager blake2bFam =
        PMF.pure (KVProve.stepVerifyMulti nodes sibs) := by
  intro n
  induction n with
  | zero =>
    intro nodes sibs hlen
    cases nodes with
    | nil => unfold romStepVerifyMulti KVProve.stepVerifyMulti; rfl
    | cons _ _ => simp at hlen
  | succ n ih =>
    intro nodes sibs hlen
    match nodes, sibs with
    | [], sibs =>
      unfold romStepVerifyMulti KVProve.stepVerifyMulti; rfl
    | [(i, hi)], sib :: sibs =>
      unfold romStepVerifyMulti KVProve.stepVerifyMulti
      by_cases hpar : (i % 2 == 0) = true
      · simp only [hpar, ↓reduceIte]
        rw [runEager_bind_pure _ _ _ _ (romMerkleHashNode_runEager hi sib)]; rfl
      · simp only [hpar, Bool.false_eq_true, ↓reduceIte]
        rw [runEager_bind_pure _ _ _ _ (romMerkleHashNode_runEager sib hi)]; rfl
    | [(_, _)], [] =>
      unfold romStepVerifyMulti KVProve.stepVerifyMulti; rfl
    | (i, hi) :: (j, hj) :: rest, sibs =>
      unfold romStepVerifyMulti KVProve.stepVerifyMulti
      by_cases hpair : (i % 2 == 0 && j == i + 1) = true
      · simp only [hpair, ↓reduceIte]
        have hlen' : rest.length ≤ n := by simp at hlen; omega
        rw [runEager_bind_pure _ _ _ _ (ih rest sibs hlen')]
        cases KVProve.stepVerifyMulti rest sibs with
        | none => rfl
        | some p =>
          rw [runEager_bind_pure _ _ _ _ (romMerkleHashNode_runEager hi hj)]; rfl
      · simp only [hpair, Bool.false_eq_true, ↓reduceIte]
        cases sibs with
        | nil => rfl
        | cons sib sibs' =>
          have hNode :
              (if (i % 2 == 0) = true then romMerkleHashNode hi sib else romMerkleHashNode sib hi).runEager blake2bFam =
              PMF.pure (if (i % 2 == 0) = true then KVProve.merkleHashNode hi sib else KVProve.merkleHashNode sib hi) := by
            split
            · exact romMerkleHashNode_runEager hi sib
            · exact romMerkleHashNode_runEager sib hi
          rw [runEager_bind_pure _ _ _ _ hNode]
          have hlen' : ((j, hj) :: rest).length ≤ n := by simp at hlen ⊢; omega
          rw [runEager_bind_pure _ _ _ _ (ih ((j, hj) :: rest) sibs' hlen')]
          dsimp only
          cases KVProve.stepVerifyMulti ((j, hj) :: rest) sibs' <;> rfl

theorem romStepVerifyMulti_runEager (nodes : List (Nat × ByteArray)) (sibs : List ByteArray) :
    (romStepVerifyMulti nodes sibs).runEager blake2bFam =
      PMF.pure (KVProve.stepVerifyMulti nodes sibs) :=
  romStepVerifyMulti_runEager_aux nodes.length nodes sibs le_rfl

/-- ROM-lifted `foldMerkleMulti`. -/
def romFoldMerkleMulti :
    Nat → List (Nat × ByteArray) → List ByteArray →
      Rom.OComp kvRomSpec (Option (List (Nat × ByteArray) × List ByteArray))
  | 0, nodes, sibs => Rom.OComp.pure (some (nodes, sibs))
  | d + 1, nodes, sibs =>
    (romStepVerifyMulti nodes sibs).bind fun
      | none => Rom.OComp.pure none
      | some (parents, sibs') => romFoldMerkleMulti d parents sibs'

theorem romFoldMerkleMulti_runEager (d : Nat)
    (nodes : List (Nat × ByteArray)) (sibs : List ByteArray) :
    (romFoldMerkleMulti d nodes sibs).runEager blake2bFam =
      PMF.pure (KVProve.foldMerkleMulti d nodes sibs) := by
  induction d generalizing nodes sibs with
  | zero => rfl
  | succ d ih =>
    unfold romFoldMerkleMulti KVProve.foldMerkleMulti
    rw [runEager_bind_pure _ _ _ _ (romStepVerifyMulti_runEager nodes sibs)]
    cases KVProve.stepVerifyMulti nodes sibs with
    | none => rfl
    | some p => exact ih p.1 p.2

/-- ROM-lifted `MerkleTree.verifyMultiProof`. -/
def romVerifyMultiProof (root : ByteArray) (leafHashes : Array ByteArray)
    (proof : KVProve.MerkleMultiProof) : Rom.OComp kvRomSpec Bool :=
  if proof.leafIndices.size == 0 || proof.leafIndices.size != leafHashes.size then
    Rom.OComp.pure false
  else if !KVProve.isStrictlyIncreasingBounded (2 ^ proof.depth) proof.leafIndices.toList then
    Rom.OComp.pure false
  else
    let nodes := proof.leafIndices.toList.zip leafHashes.toList
    (romFoldMerkleMulti proof.depth nodes proof.siblings.toList).bind fun
      | some ([(0, computedRoot)], []) => Rom.OComp.pure (decide (computedRoot = root))
      | _ => Rom.OComp.pure false

theorem romVerifyMultiProof_runEager (root : ByteArray) (leafHashes : Array ByteArray)
    (proof : KVProve.MerkleMultiProof) :
    (romVerifyMultiProof root leafHashes proof).runEager blake2bFam =
      PMF.pure (KVProve.MerkleTree.verifyMultiProof root leafHashes proof) := by
  unfold romVerifyMultiProof KVProve.MerkleTree.verifyMultiProof
  split
  · rfl
  · split
    · rfl
    · rw [runEager_bind_pure _ _ _ _ (romFoldMerkleMulti_runEager _ _ _)]
      dsimp only
      cases KVProve.foldMerkleMulti proof.depth
          (proof.leafIndices.toList.zip leafHashes.toList) proof.siblings.toList with
      | none => rfl
      | some p =>
        cases p with
        | mk ns ss =>
          cases ns with
          | nil => rfl
          | cons hd tl =>
            cases hd with
            | mk i r =>
              cases i <;> cases tl <;> cases ss <;> rfl

/-- ROM-lifted `zkrsColLeafHash`. -/
def romZKRSColLeafHash (colIdx : Nat) (colSalt : KVProve.Digest) (colVals : Array OnBytes.F) :
    Rom.OComp kvRomSpec ByteArray :=
  romMerkleHashLeaf colIdx (KVProve.zkrsSaltedLeafPayload colSalt colVals)

theorem romZKRSColLeafHash_runEager (colIdx : Nat) (colSalt : KVProve.Digest)
    (colVals : Array OnBytes.F) :
    (romZKRSColLeafHash colIdx colSalt colVals).runEager blake2bFam =
      PMF.pure (KVProve.zkrsColLeafHash colIdx colSalt colVals) := by
  unfold romZKRSColLeafHash romMerkleHashLeaf KVProve.zkrsColLeafHash KVProve.merkleHashLeaf
  exact romHash_runEager _ _

/-- Helper: map a `Rom.OComp` function over `List.range n`, returning an `Array β`. -/
def romMapRange {S : Rom.OSpec} {β : Type} (f : Nat → Rom.OComp S β) (n : Nat) :
    Rom.OComp S (Array β) :=
  romFoldl (fun acc k => (f k).bind fun y => Rom.OComp.pure (acc.push y)) #[] (List.range n)

private theorem list_foldl_push_eq_ofFn {β : Type} (g : Nat → β) (n : Nat) :
    (List.range n).foldl (fun acc k => acc.push (g k)) #[] =
      Array.ofFn (n := n) fun ⟨k, _⟩ => g k := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]
    apply Array.ext
    · simp
    · intro i hi1 hi2
      rw [Array.getElem_push, Array.getElem_ofFn]
      split
      · rw [Array.getElem_ofFn]
      · rename_i hnot
        simp only [Array.size_ofFn] at hnot
        simp only [Array.size_ofFn] at hi2
        have hi : i = n := by omega
        subst hi
        rfl

private theorem romMapRange_runEager {β : Type} (f : Nat → Rom.OComp kvRomSpec β)
    (g : Nat → β) (n : Nat)
    (hfg : ∀ k, (f k).runEager blake2bFam = PMF.pure (g k)) :
    (romMapRange f n).runEager blake2bFam =
      PMF.pure (Array.ofFn (n := n) fun ⟨k, _⟩ => g k) := by
  unfold romMapRange
  rw [romFoldl_runEager blake2bFam
        (fun acc k => (f k).bind fun y => Rom.OComp.pure (acc.push y))
        (fun acc k => acc.push (g k))
        (fun acc k => by rw [runEager_bind_pure _ _ _ _ (hfg k)]; rfl)
        #[] (List.range n)]
  rw [list_foldl_push_eq_ofFn]

/-- ROM-lifted `zkrsVerifyColOpening`. -/
def romZKRSVerifyColOpening (commit : KVProve.ZKRSRowCommitment)
    (opening : KVProve.ZKRSColOpening) : Rom.OComp kvRomSpec Bool :=
  let cwW := commit.encoding.codewordWidth
  if opening.colIndices.size == 0 ||
     opening.colIndices != opening.multiProof.leafIndices ||
     opening.codewordColLeaves.size != opening.colIndices.size ||
     opening.colSalts.size != opening.colIndices.size then
    Rom.OComp.pure false
  else
    let boundsOk := opening.colIndices.all fun idx => idx < cwW
    let lensOk := opening.codewordColLeaves.all fun col => col.size == commit.numRows
    if !(boundsOk && lensOk) then
      Rom.OComp.pure false
    else
      (romMapRange (fun k =>
        let idx := opening.colIndices.getD k 0
        let salt := opening.colSalts.getD k Digest.zero
        let col := opening.codewordColLeaves.getD k #[]
        romZKRSColLeafHash idx salt col) opening.colIndices.size).bind fun leafHashes =>
        romVerifyMultiProof commit.merkleRoot leafHashes opening.multiProof

theorem romZKRSVerifyColOpening_runEager (commit : KVProve.ZKRSRowCommitment)
    (opening : KVProve.ZKRSColOpening) :
    (romZKRSVerifyColOpening commit opening).runEager blake2bFam =
      PMF.pure (KVProve.zkrsVerifyColOpening commit opening) := by
  unfold romZKRSVerifyColOpening KVProve.zkrsVerifyColOpening
  dsimp only
  split
  · rfl
  · split
    · rfl
    · have hLeaves :=
        romMapRange_runEager
          (fun k =>
            romZKRSColLeafHash (opening.colIndices.getD k 0)
              (opening.colSalts.getD k Digest.zero) (opening.codewordColLeaves.getD k #[]))
          (fun k =>
            KVProve.zkrsColLeafHash (opening.colIndices.getD k 0)
              (opening.colSalts.getD k Digest.zero) (opening.codewordColLeaves.getD k #[]))
          opening.colIndices.size
          (fun k => romZKRSColLeafHash_runEager _ _ _)
      rw [runEager_bind_pure _ _ _ _ hLeaves]
      exact romVerifyMultiProof_runEager commit.merkleRoot _ opening.multiProof

/-- Helper: `Id.run do` two-state `for _ in xs` loop equals `xs.foldl`. -/
private theorem id_forIn_two_eq_foldl (xs : List Nat) (cwW : Nat)
    (idxs0 : Array Nat) (t0 : KVProve.Transcript) :
    (Id.run do
      let mut idxs : Array Nat := idxs0
      let mut t := t0
      for _ in xs do
        let (idx, t') := t.challengeNat "zkrs.kv.q" (max 1 cwW)
        idxs := idxs.push idx
        t := t'
      return (idxs, t)) =
      xs.foldl (fun p _ =>
        let (idx, t') := p.2.challengeNat "zkrs.kv.q" (max 1 cwW)
        (p.1.push idx, t')) (idxs0, t0) := by
  induction xs generalizing idxs0 t0 with
  | nil => rfl
  | cons x xs ih =>
    simpa [List.foldl] using ih
      (idxs0.push (t0.challengeNat "zkrs.kv.q" (max 1 cwW)).1)
      (t0.challengeNat "zkrs.kv.q" (max 1 cwW)).2

/-- ROM-lifted `verifyZKRSFoldedKVOpening`. -/
def romVerifyZKRSFoldedKVOpening (tr : KVProve.Transcript)
    (commits : Array KVProve.ZKRSRowCommitment)
    (numQueries : Nat) (proof : KVProve.ZKRSFoldedKVOpeningProof) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  if commits.size == 0 then
    Rom.OComp.pure (some tr)
  else if proof.rowIndices.size != commits.size ||
          proof.claimedEvals.size != commits.size ||
          proof.blockOpenings.size != commits.size then
    Rom.OComp.pure none
  else
    let c0 := commits.getD 0 default
    let enc := c0.encoding
    let encW := enc.encodedRowWidth
    let cwW := enc.codewordWidth
    if proof.maskedCombinedRow.size != encW || cwW == 0 then
      Rom.OComp.pure none
    else
      (romTranscriptAbsorbBytes tr "zkrs.kv.maskRow" proof.maskRowCommitment).bind fun tr0a =>
      (romTranscriptAbsorbBytes tr0a "zkrs.kv.rows" (natArrayToBytes proof.rowIndices)).bind fun tr0b =>
      (romFoldl (fun t c => romTranscriptAbsorbBytes t "zkrs.kv.root" c.merkleRoot) tr0b commits.toList).bind fun tr1 =>
      (romFoldl (fun t ev => romTranscriptAbsorbE t "zkrs.kv.eval" ev) tr1 proof.claimedEvals.toList).bind fun tr2 =>
      (romTranscriptChallengeE tr2 "zkrs.kv.alpha").bind fun (alpha, tr3) =>
      (romTranscriptAbsorbBytes tr3 "zkrs.kv.comb" (eArrayToBytes proof.maskedCombinedRow)).bind fun tr4 =>
      (romFoldl (fun (p : Array Nat × KVProve.Transcript) (_ : Nat) =>
          (romTranscriptChallengeNat p.2 "zkrs.kv.q" (max 1 cwW)).bind fun (idx, t') =>
            Rom.OComp.pure (p.1.push idx, t'))
        ((#[] : Array Nat), tr4) (List.range (max 1 numQueries))).bind fun (qIdxs, tr5) =>
      let expectedSorted := (sortDedupNat qIdxs.toList).toArray
      (romAll (fun b =>
        let c := commits.getD b default
        let op := proof.blockOpenings.getD b default
        let rIdx := proof.rowIndices.getD b 0
        if c.encoding.codewordWidth == cwW && rIdx < c.numRealRows && op.colIndices == expectedSorted then
          romZKRSVerifyColOpening c op
        else
          Rom.OComp.pure false) (List.range commits.size)).bind fun openingsOk =>
      if !openingsOk then
        Rom.OComp.pure none
      else
        let op0 := proof.blockOpenings.getD 0 default
        let rsConsistencyOk := (List.range expectedSorted.size).all fun q =>
          let colIdx := expectedSorted.getD q 0
          let pt := rsDomainPoint cwW colIdx
          let lhs := evalPolyEFast proof.maskedCombinedRow pt
          let maskVal := ofF ((op0.codewordColLeaves.getD q #[]).getD 0 0)
          let blockVals := Array.ofFn (n := commits.size) fun ⟨b, _⟩ =>
            let c := commits.getD b default
            let op := proof.blockOpenings.getD b default
            let rIdx := c.encoding.foldedMaskRows + proof.rowIndices.getD b 0
            ofF ((op.codewordColLeaves.getD q #[]).getD rIdx 0)
          let rhs := addE maskVal (foldPowersE alpha blockVals)
          lhs == rhs
        Rom.OComp.pure (if rsConsistencyOk then some tr5 else none)

theorem romVerifyZKRSFoldedKVOpening_runEager (tr : KVProve.Transcript)
    (commits : Array KVProve.ZKRSRowCommitment)
    (numQueries : Nat) (proof : KVProve.ZKRSFoldedKVOpeningProof) :
    (romVerifyZKRSFoldedKVOpening tr commits numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyZKRSFoldedKVOpening tr commits numQueries proof) := by
  unfold romVerifyZKRSFoldedKVOpening KVProve.verifyZKRSFoldedKVOpening
  split
  · rfl
  · split
    · rfl
    · dsimp only
      split
      · rfl
      · rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
        rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
        let tr0b := (tr.absorbBytes "zkrs.kv.maskRow" proof.maskRowCommitment).absorbBytes
          "zkrs.kv.rows" (natArrayToBytes proof.rowIndices)
        have hFold1 :
            (romFoldl (fun t c => romTranscriptAbsorbBytes t "zkrs.kv.root" c.merkleRoot)
              tr0b commits.toList).runEager blake2bFam =
            PMF.pure (commits.foldl (fun t c => t.absorbBytes "zkrs.kv.root" c.merkleRoot) tr0b) := by
          rw [← Array.foldl_toList]
          exact romFoldl_runEager blake2bFam _ _
            (fun t c => romTranscriptAbsorbBytes_runEager t _ _) tr0b commits.toList
        rw [runEager_bind_pure _ _ _ _ hFold1]
        let tr1 := commits.foldl (fun t c => t.absorbBytes "zkrs.kv.root" c.merkleRoot) tr0b
        have hFold2 :
            (romFoldl (fun t ev => romTranscriptAbsorbE t "zkrs.kv.eval" ev)
              tr1 proof.claimedEvals.toList).runEager blake2bFam =
            PMF.pure (proof.claimedEvals.foldl (fun t ev => t.absorbE "zkrs.kv.eval" ev) tr1) := by
          rw [← Array.foldl_toList]
          exact romFoldl_runEager blake2bFam _ _
            (fun t ev => romTranscriptAbsorbE_runEager t _ _) tr1 proof.claimedEvals.toList
        rw [runEager_bind_pure _ _ _ _ hFold2]
        let tr2 := proof.claimedEvals.foldl (fun t ev => t.absorbE "zkrs.kv.eval" ev) tr1
        rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeE_runEager tr2 "zkrs.kv.alpha")]
        try dsimp only
        rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
        let tr4 := (tr2.challengeE "zkrs.kv.alpha").2.absorbBytes "zkrs.kv.comb" (eArrayToBytes proof.maskedCombinedRow)
        let cwW := (commits.getD 0 default).encoding.codewordWidth
        let qRes := Id.run do
          let mut idxs : Array Nat := #[]
          let mut t := tr4
          for _ in List.range (max 1 numQueries) do
            let (idx, t') := t.challengeNat "zkrs.kv.q" (max 1 cwW)
            idxs := idxs.push idx
            t := t'
          return (idxs, t)
        have hQ :
            (romFoldl (fun (p : Array Nat × KVProve.Transcript) (_ : Nat) =>
              (romTranscriptChallengeNat p.2 "zkrs.kv.q" (max 1 cwW)).bind fun (idx, t') =>
                Rom.OComp.pure (p.1.push idx, t'))
              ((#[] : Array Nat), tr4) (List.range (max 1 numQueries))).runEager blake2bFam =
            PMF.pure qRes := by
          have hStep : ∀ (p : Array Nat × KVProve.Transcript) (_ : Nat),
              ((romTranscriptChallengeNat p.2 "zkrs.kv.q" (max 1 cwW)).bind fun (idx, t') =>
                Rom.OComp.pure (p.1.push idx, t')).runEager blake2bFam =
              PMF.pure (let (idx, t') := p.2.challengeNat "zkrs.kv.q" (max 1 cwW)
                        (p.1.push idx, t')) := by
            intro p _
            rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeNat_runEager _ _ _)]
            rfl
          rw [romFoldl_runEager blake2bFam _ _ hStep ((#[] : Array Nat), tr4) (List.range (max 1 numQueries))]
          congr 1
          symm
          exact id_forIn_two_eq_foldl (List.range (max 1 numQueries)) cwW #[] tr4
        rw [runEager_bind_pure _ _ _ _ hQ]
        try dsimp only
        have hOpen :
            (romAll (fun b =>
              let c := commits.getD b default
              let op := proof.blockOpenings.getD b default
              let rIdx := proof.rowIndices.getD b 0
              if c.encoding.codewordWidth == cwW && rIdx < c.numRealRows &&
                 op.colIndices == (sortDedupNat qRes.1.toList).toArray then
                romZKRSVerifyColOpening c op
              else
                Rom.OComp.pure false) (List.range commits.size)).runEager blake2bFam =
            PMF.pure ((List.range commits.size).all fun b =>
              let c := commits.getD b default
              let op := proof.blockOpenings.getD b default
              let rIdx := proof.rowIndices.getD b 0
              c.encoding.codewordWidth == cwW && rIdx < c.numRealRows &&
              op.colIndices == (sortDedupNat qRes.1.toList).toArray &&
              zkrsVerifyColOpening c op) := by
          apply romAll_runEager
          intro b
          dsimp only
          by_cases hcond :
              ((commits.getD b default).encoding.codewordWidth == cwW &&
               decide (proof.rowIndices.getD b 0 < (commits.getD b default).numRealRows) &&
               (proof.blockOpenings.getD b default).colIndices == (sortDedupNat qRes.1.toList).toArray) = true
          · simp only [hcond, ↓reduceIte, Bool.true_and]
            exact romZKRSVerifyColOpening_runEager _ _
          · simp only [hcond, Bool.false_eq_true, ↓reduceIte, Bool.false_and]
            rfl
        dsimp only [qRes, tr4, tr2, tr1, tr0b, cwW] at hOpen ⊢
        rw [runEager_bind_pure _ _ _ _ hOpen]
        split
        · rename_i h
          erw [if_pos h]
          rfl
        · rename_i h
          erw [if_neg h]
          rfl

/-- ROM-lifted `verifyTraceOpening`. -/
def romVerifyTraceOpening (tr : KVProve.Transcript) (tc : KVProve.TraceCommitment)
    (numQueries : Nat) (proof : KVProve.TraceOpeningProof) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  let c := tc.zkrsCommit
  let cwW := c.encoding.codewordWidth
  let maskRows := c.encoding.foldedMaskRows
  if proof.slices.size == 0 ||
     proof.claimedEvals.size != proof.slices.size ||
     proof.maskedCombinedRow.size != cwW ||
     cwW == 0 then
    Rom.OComp.pure none
  else
    let slicesOk := proof.slices.all fun s => s.startRow < c.numRealRows
    if !slicesOk then
      Rom.OComp.pure none
    else
      (romTranscriptAbsorbBytes tr "trace.root" c.merkleRoot).bind fun tr1a =>
      (romTranscriptAbsorbBytes tr1a "trace.maskRow" proof.maskRowCommitment).bind fun tr1b =>
      (romTranscriptAbsorbE tr1b "trace.oodPadEval" proof.oodPadEval).bind fun tr1 =>
      (romFoldl (fun t s => romTranscriptAbsorbBytes t "trace.slice" (traceSliceRefToBytes s))
        tr1 proof.slices.toList).bind fun tr2 =>
      (romFoldl (fun t ev => romTranscriptAbsorbE t "trace.eval" ev)
        tr2 proof.claimedEvals.toList).bind fun tr3 =>
      (romTranscriptChallengeE tr3 "trace.alpha").bind fun (alpha, tr4) =>
      (romTranscriptAbsorbBytes tr4 "trace.comb" (eArrayToBytes proof.maskedCombinedRow)).bind fun tr5 =>
      (romDeriveZKRSQueryCols tr5 cwW numQueries).bind fun (qIdxs, tr6) =>
      let expectedSorted := (sortDedupNat qIdxs.toList).toArray
      if proof.colOpening.colIndices != expectedSorted then
        Rom.OComp.pure none
      else
        (romZKRSVerifyColOpening c proof.colOpening).bind fun opOk =>
        if !opOk then
          Rom.OComp.pure none
        else
          let foldOk := (List.range expectedSorted.size).all fun q =>
            let colIdx := expectedSorted.getD q 0
            let col := proof.colOpening.codewordColLeaves.getD q #[]
            let maskVal := ofF (col.getD 0 0)
            let sliceVals := Array.ofFn (n := proof.slices.size) fun ⟨b, _⟩ =>
              let s := proof.slices.getD b default
              ofF (col.getD (maskRows + s.startRow) 0)
            proof.maskedCombinedRow.getD colIdx zeroE == addE maskVal (foldPowersE alpha sliceVals)
          Rom.OComp.pure (if foldOk then some tr6 else none)

theorem romVerifyTraceOpening_runEager (tr : KVProve.Transcript) (tc : KVProve.TraceCommitment)
    (numQueries : Nat) (proof : KVProve.TraceOpeningProof) :
    (romVerifyTraceOpening tr tc numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyTraceOpening tr tc numQueries proof) := by
  unfold romVerifyTraceOpening KVProve.verifyTraceOpening
  dsimp only
  split
  · rfl
  · split
    · rfl
    · rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
      let tr1 := ((tr.absorbBytes "trace.root" tc.zkrsCommit.merkleRoot).absorbBytes
        "trace.maskRow" proof.maskRowCommitment).absorbE "trace.oodPadEval" proof.oodPadEval
      have hF1 :
          (romFoldl (fun t s => romTranscriptAbsorbBytes t "trace.slice" (traceSliceRefToBytes s))
            tr1 proof.slices.toList).runEager blake2bFam =
          PMF.pure (proof.slices.foldl (fun t s => t.absorbBytes "trace.slice" (traceSliceRefToBytes s)) tr1) := by
        rw [← Array.foldl_toList]
        exact romFoldl_runEager blake2bFam _ _
          (fun t s => romTranscriptAbsorbBytes_runEager t _ _) tr1 proof.slices.toList
      rw [runEager_bind_pure _ _ _ _ hF1]
      let tr2 := proof.slices.foldl (fun t s => t.absorbBytes "trace.slice" (traceSliceRefToBytes s)) tr1
      have hF2 :
          (romFoldl (fun t ev => romTranscriptAbsorbE t "trace.eval" ev)
            tr2 proof.claimedEvals.toList).runEager blake2bFam =
          PMF.pure (proof.claimedEvals.foldl (fun t ev => t.absorbE "trace.eval" ev) tr2) := by
        rw [← Array.foldl_toList]
        exact romFoldl_runEager blake2bFam _ _
          (fun t ev => romTranscriptAbsorbE_runEager t _ _) tr2 proof.claimedEvals.toList
      rw [runEager_bind_pure _ _ _ _ hF2]
      let tr3 := proof.claimedEvals.foldl (fun t ev => t.absorbE "trace.eval" ev) tr2
      rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeE_runEager tr3 "trace.alpha")]
      rcases hAlpha : tr3.challengeE "trace.alpha" with ⟨alpha, tr4⟩
      dsimp only
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
      let tr5 := tr4.absorbBytes "trace.comb" (eArrayToBytes proof.maskedCombinedRow)
      rw [runEager_bind_pure _ _ _ _ (romDeriveZKRSQueryCols_runEager tr5 tc.zkrsCommit.encoding.codewordWidth numQueries)]
      rcases hQ : deriveZKRSQueryCols tr5 tc.zkrsCommit.encoding.codewordWidth numQueries with ⟨qIdxs, tr6⟩
      dsimp only
      by_cases hci : (proof.colOpening.colIndices != (sortDedupNat qIdxs.toList).toArray) = true
      · simp only [hci, Bool.true_or, ↓reduceIte]; rfl
      · simp only [hci, Bool.false_eq_true, Bool.false_or, ↓reduceIte]
        rw [runEager_bind_pure _ _ _ _ (romZKRSVerifyColOpening_runEager _ _)]
        cases zkrsVerifyColOpening tc.zkrsCommit proof.colOpening <;> rfl

/-- ROM-lifted `sumcheckRoundChallenge`. -/
def romSumcheckRoundChallenge (tr : KVProve.Transcript) (poly : KVProve.RoundPoly) :
    Rom.OComp kvRomSpec (OnBytes.E × KVProve.Transcript) :=
  (romTranscriptAbsorbE tr "sc.c0" poly.c0).bind fun tr1 =>
  (romTranscriptAbsorbE tr1 "sc.c1" poly.c1).bind fun tr2 =>
  (romTranscriptAbsorbE tr2 "sc.c2" poly.c2).bind fun tr3 =>
  romTranscriptChallengeE tr3 "sc.r"

theorem romSumcheckRoundChallenge_runEager (tr : KVProve.Transcript) (poly : KVProve.RoundPoly) :
    (romSumcheckRoundChallenge tr poly).runEager blake2bFam =
      PMF.pure (KVProve.sumcheckRoundChallenge tr poly) := by
  unfold romSumcheckRoundChallenge KVProve.sumcheckRoundChallenge
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
  exact romTranscriptChallengeE_runEager _ _

/-- ROM-lifted `verifySumcheckLoop`. -/
def romVerifySumcheckLoop (tr : KVProve.Transcript) (claim : OnBytes.E) :
    List KVProve.RoundPoly → Array OnBytes.E →
      Rom.OComp kvRomSpec (Option (Array OnBytes.E × OnBytes.E × KVProve.Transcript))
  | [], rsAcc => Rom.OComp.pure (some (rsAcc, claim, tr))
  | poly :: rest, rsAcc =>
    if addE (poly.eval zeroE) (poly.eval oneE) == claim then
      (romSumcheckRoundChallenge tr poly).bind fun (r, tr') =>
        romVerifySumcheckLoop tr' (poly.eval r) rest (rsAcc.push r)
    else
      Rom.OComp.pure none

theorem romVerifySumcheckLoop_runEager (tr : KVProve.Transcript) (claim : OnBytes.E)
    (polys : List KVProve.RoundPoly) (rsAcc : Array OnBytes.E) :
    (romVerifySumcheckLoop tr claim polys rsAcc).runEager blake2bFam =
      PMF.pure (KVProve.verifySumcheckLoop tr claim polys rsAcc) := by
  induction polys generalizing tr claim rsAcc with
  | nil => rfl
  | cons poly rest ih =>
    unfold romVerifySumcheckLoop KVProve.verifySumcheckLoop
    split
    · rw [runEager_bind_pure _ _ _ _ (romSumcheckRoundChallenge_runEager tr poly)]
      exact ih _ _ _
    · rfl

/-- ROM-lifted `verifyMaskedSumcheckCore` and `verifyMaskedSumcheck`. -/
def romVerifyMaskedSumcheckCore (tr : KVProve.Transcript) (numVars : Nat) (claimedSum : OnBytes.E)
    (maskCommit : KVProve.Digest) (maskedClaim : OnBytes.E) (rounds : Array KVProve.RoundPoly)
    (finalA finalB finalMask : OnBytes.E) :
    Rom.OComp kvRomSpec (Option (Array OnBytes.E × OnBytes.E × KVProve.Transcript)) :=
  (romTranscriptAbsorbBytes tr "msc.maskCommit" maskCommit).bind fun tr1a =>
  (romTranscriptAbsorbE tr1a "msc.claim" claimedSum).bind fun tr1 =>
  (romTranscriptChallengeE tr1 "msc.rho").bind fun (rho, tr2) =>
  (romTranscriptAbsorbE tr2 "msc.maskedClaim" maskedClaim).bind fun tr3 =>
  if rounds.size != numVars then
    Rom.OComp.pure none
  else
    (romVerifySumcheckLoop tr3 maskedClaim rounds.toList #[]).bind fun
      | none => Rom.OComp.pure none
      | some (r, finalClaim, tr4) =>
        let expectedFinal := addE (mulE finalA finalB) (mulE rho finalMask)
        Rom.OComp.pure (if finalClaim == expectedFinal then some (r, finalClaim, tr4) else none)

def romVerifyMaskedSumcheck (tr : KVProve.Transcript) (numVars : Nat) (claimedSum : OnBytes.E)
    (proof : KVProve.MaskedSumcheckProof) :
    Rom.OComp kvRomSpec (Option (Array OnBytes.E × OnBytes.E × KVProve.Transcript)) :=
  romVerifyMaskedSumcheckCore tr numVars claimedSum proof.maskPolyCommit proof.maskedClaim
    proof.maskedRoundPolys proof.finalMaskedEvalA proof.finalMaskedEvalB proof.finalMaskEval

theorem romVerifyMaskedSumcheck_runEager (tr : KVProve.Transcript) (numVars : Nat)
    (claimedSum : OnBytes.E) (proof : KVProve.MaskedSumcheckProof) :
    (romVerifyMaskedSumcheck tr numVars claimedSum proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyMaskedSumcheck tr numVars claimedSum proof) := by
  unfold romVerifyMaskedSumcheck romVerifyMaskedSumcheckCore
    KVProve.verifyMaskedSumcheck KVProve.verifyMaskedSumcheckCore
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
  step_prod (romTranscriptChallengeE_runEager _ _)
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
  split
  · rfl
  · step_opt (romVerifySumcheckLoop_runEager _ _ _ _)
    rfl

/-- ROM-lifted `verifyHiddenMaskedSumcheck`. -/
def romVerifyHiddenMaskedSumcheck (tr : KVProve.Transcript) (numVars : Nat)
    (proof : KVProve.MaskedSumcheckProof) :
    Rom.OComp kvRomSpec (Option (Array OnBytes.E × OnBytes.E × KVProve.Transcript)) :=
  (romTranscriptAbsorbBytes tr "hmsc.maskCommit" proof.maskPolyCommit).bind fun tr1 =>
  (romTranscriptChallengeE tr1 "hmsc.rho").bind fun (rho, tr2) =>
  (romTranscriptAbsorbE tr2 "hmsc.maskedClaim" proof.maskedClaim).bind fun tr3 =>
  if proof.maskedRoundPolys.size != numVars then
    Rom.OComp.pure none
  else
    (romVerifySumcheckLoop tr3 proof.maskedClaim proof.maskedRoundPolys.toList #[]).bind fun
      | none => Rom.OComp.pure none
      | some (r, finalClaim, tr4) =>
        let expectedFinal :=
          addE (mulE proof.finalMaskedEvalA proof.finalMaskedEvalB) (mulE rho proof.finalMaskEval)
        Rom.OComp.pure (if finalClaim == expectedFinal then some (r, finalClaim, tr4) else none)

theorem romVerifyHiddenMaskedSumcheck_runEager (tr : KVProve.Transcript) (numVars : Nat)
    (proof : KVProve.MaskedSumcheckProof) :
    (romVerifyHiddenMaskedSumcheck tr numVars proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyHiddenMaskedSumcheck tr numVars proof) := by
  unfold romVerifyHiddenMaskedSumcheck KVProve.verifyHiddenMaskedSumcheck
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  step_prod (romTranscriptChallengeE_runEager _ _)
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
  split
  · rfl
  · step_opt (romVerifySumcheckLoop_runEager _ _ _ _)
    rfl

/-- ROM-lifted `absorbCommittedLogUpMeta` and `verifyCommittedLogUp`. -/
def romAbsorbCommittedLogUpMeta (tr : KVProve.Transcript) (traceRoot : KVProve.Digest)
    (querySlice multSlice : KVProve.TraceSliceRef)
    (activeTableSlice? limbsHiSlice? : Option KVProve.TraceSliceRef) :
    Rom.OComp kvRomSpec KVProve.Transcript :=
  (romTranscriptAbsorbBytes tr "clogup.root" traceRoot).bind fun tr1a =>
  (romTranscriptAbsorbBytes tr1a "clogup.qSlice" (traceSliceRefToBytes querySlice)).bind fun tr1b =>
  (romTranscriptAbsorbBytes tr1b "clogup.mSlice" (traceSliceRefToBytes multSlice)).bind fun tr1 =>
  (match activeTableSlice? with
    | none => romTranscriptAbsorbBytes tr1 "clogup.aSlice" ByteArray.empty
    | some s => romTranscriptAbsorbBytes tr1 "clogup.aSlice" (traceSliceRefToBytes s)).bind fun tr2 =>
  match limbsHiSlice? with
  | none => romTranscriptAbsorbBytes tr2 "clogup.hSlice" ByteArray.empty
  | some s => romTranscriptAbsorbBytes tr2 "clogup.hSlice" (traceSliceRefToBytes s)

theorem romAbsorbCommittedLogUpMeta_runEager (tr : KVProve.Transcript) (traceRoot : KVProve.Digest)
    (querySlice multSlice : KVProve.TraceSliceRef)
    (activeTableSlice? limbsHiSlice? : Option KVProve.TraceSliceRef) :
    (romAbsorbCommittedLogUpMeta tr traceRoot querySlice multSlice activeTableSlice? limbsHiSlice?).runEager blake2bFam =
      PMF.pure (KVProve.absorbCommittedLogUpMeta tr traceRoot querySlice multSlice activeTableSlice? limbsHiSlice?) := by
  unfold romAbsorbCommittedLogUpMeta KVProve.absorbCommittedLogUpMeta
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  cases activeTableSlice? <;> cases limbsHiSlice? <;>
    · rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
      exact romTranscriptAbsorbBytes_runEager _ _ _

def romVerifyCommittedLogUp (tr : KVProve.Transcript) (tc : KVProve.TraceCommitment)
    (numQueries : Nat) (proof : KVProve.CommittedLogUpProof) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  (romAbsorbCommittedLogUpMeta tr tc.zkrsCommit.merkleRoot
    proof.querySlice proof.multiplicitiesSlice proof.activeTableSlice proof.limbsHiSlice).bind fun tr1 =>
  (romTranscriptChallengeE tr1 "clogup.beta").bind fun (_, tr2) =>
  (romTranscriptChallengeE tr2 "clogup.gamma").bind fun (_, tr3) =>
  let vL := proof.lhsSumcheck.maskedRoundPolys.size
  let vR := proof.rhsSumcheck.maskedRoundPolys.size
  if vL ≥ 63 || vR ≥ 63 then
    Rom.OComp.pure none
  else
    (romVerifyMaskedSumcheck tr3 vL proof.claimedRationalSum proof.lhsSumcheck).bind fun
      | none => Rom.OComp.pure none
      | some (_, _, tr4) =>
        (romVerifyMaskedSumcheck tr4 vR proof.claimedRationalSum proof.rhsSumcheck).bind fun
          | none => Rom.OComp.pure none
          | some (_, _, tr5) =>
            let msgVars := dimVars tc.zkrsCommit.encoding.messageWidth
            (romChallengeVecE tr5 "clogup.rTrace" msgVars).bind fun (_, tr6) =>
            let expectedSlices := committedLogUpSlices proof.querySlice proof.multiplicitiesSlice
              proof.activeTableSlice proof.limbsHiSlice
            if proof.traceOpening.slices != expectedSlices then
              Rom.OComp.pure none
            else
              romVerifyTraceOpening tr6 tc numQueries proof.traceOpening

theorem romVerifyCommittedLogUp_runEager (tr : KVProve.Transcript) (tc : KVProve.TraceCommitment)
    (numQueries : Nat) (proof : KVProve.CommittedLogUpProof) :
    (romVerifyCommittedLogUp tr tc numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyCommittedLogUp tr tc numQueries proof) := by
  unfold romVerifyCommittedLogUp KVProve.verifyCommittedLogUp
  rw [runEager_bind_pure _ _ _ _ (romAbsorbCommittedLogUpMeta_runEager _ _ _ _ _ _)]
  step_prod (romTranscriptChallengeE_runEager _ _)
  step_prod (romTranscriptChallengeE_runEager _ _)
  split
  · rfl
  · step_opt (romVerifyMaskedSumcheck_runEager _ _ _ _)
    step_opt (romVerifyMaskedSumcheck_runEager _ _ _ _)
    step_prod (romChallengeVecE_runEager _ _ _)
    split
    · rfl
    · exact romVerifyTraceOpening_runEager _ _ _ _

/-- ROM-lifted `verifySuccinctRMSNorm`. -/
def romVerifySuccinctRMSNorm (tr : KVProve.Transcript) (tc : KVProve.TraceCommitment)
    (width numQueries : Nat) (proof : KVProve.SuccinctRMSNormProof) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  let v := dimVars width
  (romTranscriptAbsorbBytes tr "srms.in" (traceSliceRefToBytes proof.inputSlice)).bind fun tr1a =>
  (romTranscriptAbsorbBytes tr1a "srms.q" (traceSliceRefToBytes proof.quotientSlice)).bind fun tr1b =>
  (romTranscriptAbsorbBytes tr1b "srms.out" (traceSliceRefToBytes proof.outSlice)).bind fun tr1 =>
  (romTranscriptChallengeE tr1 "srms.rho").bind fun (_, tr2) =>
  (romVerifyMaskedSumcheck tr2 v proof.claimedSumSquaresEval proof.sqSumcheck).bind fun
    | none => Rom.OComp.pure none
    | some (_, _, tr3) =>
      (romVerifyCommittedLogUp tr3 tc numQueries proof.fits16Proof).bind fun
        | none => Rom.OComp.pure none
        | some tr4 =>
          (romVerifyCommittedLogUp tr4 tc numQueries proof.clampProof).bind fun
            | none => Rom.OComp.pure none
            | some tr5 =>
              let msgVars := dimVars tc.zkrsCommit.encoding.messageWidth
              (romChallengeVecE tr5 "srms.rTrace" msgVars).bind fun (_, tr6) =>
              if proof.traceOpening.slices != #[proof.inputSlice, proof.quotientSlice, proof.outSlice] then
                Rom.OComp.pure none
              else
                romVerifyTraceOpening tr6 tc numQueries proof.traceOpening

theorem romVerifySuccinctRMSNorm_runEager (tr : KVProve.Transcript) (tc : KVProve.TraceCommitment)
    (width numQueries : Nat) (proof : KVProve.SuccinctRMSNormProof) :
    (romVerifySuccinctRMSNorm tr tc width numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifySuccinctRMSNorm tr tc width numQueries proof) := by
  unfold romVerifySuccinctRMSNorm KVProve.verifySuccinctRMSNorm
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  step_prod (romTranscriptChallengeE_runEager _ _)
  step_opt (romVerifyMaskedSumcheck_runEager _ _ _ _)
  step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
  step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
  step_prod (romChallengeVecE_runEager _ _ _)
  split
  · rfl
  · exact romVerifyTraceOpening_runEager _ _ _ _

/-- ROM-lifted `verifyHiddenMaskedMatMul`. -/
def romVerifyHiddenMaskedMatMul (tr : KVProve.Transcript) (weightRoot : KVProve.Digest)
    (inDim outDim : Nat) (proof : KVProve.MaskedSumcheckProof) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  let v := dimVars inDim
  let colVars := dimVars outDim
  (romTranscriptAbsorbBytes tr "hmmm.wRoot" weightRoot).bind fun tr1 =>
  (romTranscriptChallengeE tr1 "hmmm.rho").bind fun (_, tr2) =>
  (romChallengeVecE tr2 "hmmm.rCol" colVars).bind fun (_, tr3) =>
  (romVerifyHiddenMaskedSumcheck tr3 v proof).bind fun
    | none => Rom.OComp.pure none
    | some (_, _, tr4) => Rom.OComp.pure (some tr4)

theorem romVerifyHiddenMaskedMatMul_runEager (tr : KVProve.Transcript) (weightRoot : KVProve.Digest)
    (inDim outDim : Nat) (proof : KVProve.MaskedSumcheckProof) :
    (romVerifyHiddenMaskedMatMul tr weightRoot inDim outDim proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyHiddenMaskedMatMul tr weightRoot inDim outDim proof) := by
  unfold romVerifyHiddenMaskedMatMul KVProve.verifyHiddenMaskedMatMul
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  step_prod (romTranscriptChallengeE_runEager _ _)
  step_prod (romChallengeVecE_runEager _ _ _)
  step_opt (romVerifyHiddenMaskedSumcheck_runEager _ _ _)
  rfl

/-- ROM-lifted `layerWeightSlotDigest`. -/
def romLayerWeightSlotDigest (wc : KVProve.ZKRSWeightCommitment) (l : Nat) (role : String) :
    Rom.OComp kvRomSpec KVProve.Digest :=
  romHash "KVProve/WSlot" (wc.root ++ u64ToLEBytes l.toUInt64 ++ role.toUTF8)

theorem romLayerWeightSlotDigest_runEager (wc : KVProve.ZKRSWeightCommitment) (l : Nat) (role : String) :
    (romLayerWeightSlotDigest wc l role).runEager blake2bFam =
      PMF.pure (KVProve.layerWeightSlotDigest wc l role) :=
  romHash_runEager _ _

/-- ROM-lifted `verifyHiddenMoERouterM32`. -/
def romVerifyHiddenMoERouterM32 (tr : KVProve.Transcript) (s : Settings) (tc : KVProve.TraceCommitment)
    (routerWeightRoot : KVProve.Digest) (chunkLen numQueries : Nat)
    (proof : KVProve.HiddenMoERouterProof) : Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  let numExp := max 1 s.experts
  let vExp := dimVars numExp
  (romVerifyHiddenMaskedMatMul tr routerWeightRoot s.width s.experts proof.routerMatMulSumcheck).bind fun
    | none => Rom.OComp.pure none
    | some tr1 =>
      (romVerifyCommittedLogUp tr1 tc numQueries proof.routerClampProof).bind fun
        | none => Rom.OComp.pure none
        | some tr2 =>
          (romTranscriptChallengeE tr2 "moe.sel.rho").bind fun (rhoSel, tr3) =>
          let expectedSelSum := expectedOneHotSelectorSum rhoSel chunkLen
          (romVerifyMaskedSumcheck tr3 vExp expectedSelSum proof.topKSelectionSumcheck).bind fun
            | none => Rom.OComp.pure none
            | some (_, _, tr4) =>
              (romVerifyCommittedLogUp tr4 tc numQueries proof.sigmoidLogUp).bind fun
                | none => Rom.OComp.pure none
                | some tr5 =>
                  let msgVars := dimVars tc.zkrsCommit.encoding.messageWidth
                  (romChallengeVecE tr5 "moe.rt.rTrace" msgVars).bind fun (_, tr6) =>
                  let expectedSlices :=
                    #[proof.inputSlice, proof.routerLogitsSlice, proof.selectorMaskSlice,
                      proof.gatingWeightsSlice, proof.scaledInputSlice]
                  if proof.traceOpening.slices != expectedSlices then
                    Rom.OComp.pure none
                  else
                    romVerifyTraceOpening tr6 tc numQueries proof.traceOpening

theorem romVerifyHiddenMoERouterM32_runEager (tr : KVProve.Transcript) (s : Settings)
    (tc : KVProve.TraceCommitment) (routerWeightRoot : KVProve.Digest) (chunkLen numQueries : Nat)
    (proof : KVProve.HiddenMoERouterProof) :
    (romVerifyHiddenMoERouterM32 tr s tc routerWeightRoot chunkLen numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyHiddenMoERouterM32 tr s tc routerWeightRoot chunkLen numQueries proof) := by
  unfold romVerifyHiddenMoERouterM32 KVProve.verifyHiddenMoERouterM32
  step_opt (romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _)
  step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
  step_prod (romTranscriptChallengeE_runEager _ _)
  step_opt (romVerifyMaskedSumcheck_runEager _ _ _ _)
  step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
  step_prod (romChallengeVecE_runEager _ _ _)
  split
  · rfl
  · exact romVerifyTraceOpening_runEager _ _ _ _

/-- ROM-lifted `verifyHiddenSingleExpertFFN`. -/
def romVerifyHiddenSingleExpertFFN (tr : KVProve.Transcript) (tc : KVProve.TraceCommitment)
    (gateUpWeightRoot downWeightRoot : KVProve.Digest) (width hiddenDim numQueries : Nat)
    (proof : KVProve.HiddenSingleExpertFFNProof) : Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  (romTranscriptAbsorbBytes tr "hexp.sel" (traceSliceRefToBytes proof.selectorMaskSlice)).bind fun tr0 =>
  (romTranscriptChallengeE tr0 "hexp.betaGU").bind fun (_, tr1) =>
  let vIn := dimVars width
  let colVars := dimVars hiddenDim
  (romTranscriptAbsorbBytes tr1 "hexp.guWRoot" gateUpWeightRoot).bind fun tr2 =>
  (romTranscriptChallengeE tr2 "hexp.rhoGU").bind fun (_, tr3) =>
  (romChallengeVecE tr3 "hexp.rColGU" colVars).bind fun (_, tr4) =>
  (romVerifyHiddenMaskedSumcheck tr4 vIn proof.gateUpSumcheck).bind fun
    | none => Rom.OComp.pure none
    | some (_, _, tr5) =>
      (romVerifyCommittedLogUp tr5 tc numQueries proof.fits16Proof).bind fun
        | none => Rom.OComp.pure none
        | some tr6 =>
          (romVerifyCommittedLogUp tr6 tc numQueries proof.siluLogUp).bind fun
            | none => Rom.OComp.pure none
            | some tr7 =>
              (romVerifyHiddenMaskedMatMul tr7 downWeightRoot hiddenDim width proof.downSumcheck).bind fun
                | none => Rom.OComp.pure none
                | some tr8 =>
                  let msgVars := dimVars tc.zkrsCommit.encoding.messageWidth
                  (romChallengeVecE tr8 "hexp.rTrace" msgVars).bind fun (_, tr9) =>
                  let expectedSlices :=
                    #[proof.selectorMaskSlice, proof.inputSlice, proof.gateSlice,
                      proof.upSlice, proof.downSlice]
                  if proof.traceOpening.slices != expectedSlices then
                    Rom.OComp.pure none
                  else
                    romVerifyTraceOpening tr9 tc numQueries proof.traceOpening

theorem romVerifyHiddenSingleExpertFFN_runEager (tr : KVProve.Transcript) (tc : KVProve.TraceCommitment)
    (gateUpWeightRoot downWeightRoot : KVProve.Digest) (width hiddenDim numQueries : Nat)
    (proof : KVProve.HiddenSingleExpertFFNProof) :
    (romVerifyHiddenSingleExpertFFN tr tc gateUpWeightRoot downWeightRoot width hiddenDim numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyHiddenSingleExpertFFN tr tc gateUpWeightRoot downWeightRoot width hiddenDim numQueries proof) := by
  unfold romVerifyHiddenSingleExpertFFN KVProve.verifyHiddenSingleExpertFFN
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  step_prod (romTranscriptChallengeE_runEager _ _)
  rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
  step_prod (romTranscriptChallengeE_runEager _ _)
  step_prod (romChallengeVecE_runEager _ _ _)
  step_opt (romVerifyHiddenMaskedSumcheck_runEager _ _ _)
  step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
  step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
  step_opt (romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _)
  step_prod (romChallengeVecE_runEager _ _ _)
  split
  · rfl
  · exact romVerifyTraceOpening_runEager _ _ _ _

/-- ROM-lifted `verifyHiddenMoEExpertFFN`. -/
def romVerifyHiddenMoEExpertFFN (tr : KVProve.Transcript) (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (tc : KVProve.TraceCommitment) (l numQueries : Nat)
    (proof : KVProve.HiddenMoEExpertFFNProof) : Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  (romLayerWeightSlotDigest wc l "moe.shared.gu").bind fun shGURoot =>
  (romLayerWeightSlotDigest wc l "moe.shared.dn").bind fun shDnRoot =>
  (romVerifyHiddenSingleExpertFFN tr tc shGURoot shDnRoot s.width s.expertHidden numQueries
    proof.sharedExpert).bind fun
    | none => Rom.OComp.pure none
    | some tr1 =>
      if proof.activeExperts.size != 1 then
        Rom.OComp.pure none
      else
        (romLayerWeightSlotDigest wc l "moe.routed.gu").bind fun rtGURoot =>
        (romLayerWeightSlotDigest wc l "moe.routed.dn").bind fun rtDnRoot =>
        (romVerifyHiddenSingleExpertFFN tr1 tc rtGURoot rtDnRoot s.width s.expertHidden numQueries
          (proof.activeExperts.getD 0 default)).bind fun
          | none => Rom.OComp.pure none
          | some tr2 =>
            let vW := dimVars s.width
            (romTranscriptChallengeE tr2 "moe.res.rho").bind fun (_, tr3) =>
            (romVerifyHiddenMaskedSumcheck tr3 vW proof.weightedResidualSumcheck).bind fun
              | none => Rom.OComp.pure none
              | some (_, _, tr4) =>
                let msgVars := dimVars tc.zkrsCommit.encoding.messageWidth
                (romChallengeVecE tr4 "moe.out.rTrace" msgVars).bind fun (_, tr5) =>
                if proof.traceOpening.slices.size != 2 ||
                   proof.traceOpening.slices.getD 1 default != proof.outSlice then
                  Rom.OComp.pure none
                else
                  romVerifyTraceOpening tr5 tc numQueries proof.traceOpening

theorem romVerifyHiddenMoEExpertFFN_runEager (tr : KVProve.Transcript) (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (tc : KVProve.TraceCommitment) (l numQueries : Nat)
    (proof : KVProve.HiddenMoEExpertFFNProof) :
    (romVerifyHiddenMoEExpertFFN tr s wc tc l numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyHiddenMoEExpertFFN tr s wc tc l numQueries proof) := by
  unfold romVerifyHiddenMoEExpertFFN KVProve.verifyHiddenMoEExpertFFN
  rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
  rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
  step_opt (romVerifyHiddenSingleExpertFFN_runEager _ _ _ _ _ _ _ _)
  split
  · rfl
  · rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
    rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
    step_opt (romVerifyHiddenSingleExpertFFN_runEager _ _ _ _ _ _ _ _)
    step_prod (romTranscriptChallengeE_runEager _ _)
    step_opt (romVerifyHiddenMaskedSumcheck_runEager _ _ _)
    step_prod (romChallengeVecE_runEager _ _ _)
    split
    · rfl
    · exact romVerifyTraceOpening_runEager _ _ _ _

/-- ROM-lifted `verifyLayerTurnM32`. -/
def romVerifyLayerTurnM32 (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (tc : KVProve.TraceCommitment) (pastKVCommits : Array KVProve.ZKRSRowCommitment)
    (l chunkLen numQueries : Nat) (tr : KVProve.Transcript)
    (proof : KVProve.SuccinctLayerTurnProof) : Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  let expectedMix := s.isMixture l
  if proof.layerIdx != l || proof.isMixture != expectedMix then
    Rom.OComp.pure none
  else
    (romVerifySuccinctRMSNorm tr tc s.width numQueries proof.attnNorm).bind fun
      | none => Rom.OComp.pure none
      | some tr1 =>
        (romLayerWeightSlotDigest wc l "qkv").bind fun qkvWRoot =>
        (romVerifyHiddenMaskedMatMul tr1 qkvWRoot s.width s.queryWidth proof.qkvSumcheck).bind fun
          | none => Rom.OComp.pure none
          | some tr2 =>
            (romVerifyCommittedLogUp tr2 tc numQueries proof.qkvFits16Proof).bind fun
              | none => Rom.OComp.pure none
              | some tr3 =>
                (romVerifyCommittedLogUp tr3 tc numQueries proof.qkvClampProof).bind fun
                  | none => Rom.OComp.pure none
                  | some tr4 =>
                    if proof.crossScoreSumchecks.size != 1 then
                      Rom.OComp.pure none
                    else
                      let vHd := dimVars s.headDim
                      (romVerifyHiddenMaskedSumcheck tr4 vHd
                        (proof.crossScoreSumchecks.getD 0 default)).bind fun
                        | none => Rom.OComp.pure none
                        | some (_, _, tr5) =>
                          let kvColVars := dimVars s.keyValueWidth
                          (romChallengeVecE tr5 "lay32.rKV" kvColVars).bind fun (_, tr6) =>
                          (romVerifyZKRSFoldedKVOpening tr6 pastKVCommits numQueries
                            proof.pastKVOpening).bind fun
                            | none => Rom.OComp.pure none
                            | some tr7 =>
                              (romVerifyCommittedLogUp tr7 tc numQueries proof.exLogUp).bind fun
                                | none => Rom.OComp.pure none
                                | some tr8 =>
                                  (romLayerWeightSlotDigest wc l "wo").bind fun woWRoot =>
                                  (romVerifyHiddenMaskedMatMul tr8 woWRoot s.queryWidth s.width
                                    proof.woSumcheck).bind fun
                                    | none => Rom.OComp.pure none
                                    | some tr9 =>
                                      (romVerifySuccinctRMSNorm tr9 tc s.width numQueries
                                        proof.ffnNorm).bind fun
                                        | none => Rom.OComp.pure none
                                        | some tr10 =>
                                          let ffnComp : Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
                                            if expectedMix then
                                              match proof.moeRouter, proof.moeExpertFFN with
                                              | some rProof, some eProof =>
                                                (romLayerWeightSlotDigest wc l "moe.router").bind fun rtWRoot =>
                                                (romVerifyHiddenMoERouterM32 tr10 s tc rtWRoot
                                                  chunkLen numQueries rProof).bind fun
                                                  | none => Rom.OComp.pure none
                                                  | some tr11 =>
                                                    romVerifyHiddenMoEExpertFFN tr11 s wc tc l
                                                      numQueries eProof
                                              | _, _ => Rom.OComp.pure none
                                            else
                                              match proof.denseGateUpSumcheck, proof.denseFits16Proof,
                                                    proof.denseSiluLogUp, proof.denseDownSumcheck with
                                              | some guSC, some f16P, some siluP, some dnSC =>
                                                (romLayerWeightSlotDigest wc l "dense.gu").bind fun guWRoot =>
                                                (romLayerWeightSlotDigest wc l "dense.dn").bind fun dnWRoot =>
                                                (romVerifyHiddenMaskedMatMul tr10 guWRoot s.width
                                                  s.hidden guSC).bind fun
                                                  | none => Rom.OComp.pure none
                                                  | some tr11 =>
                                                    (romVerifyCommittedLogUp tr11 tc numQueries f16P).bind fun
                                                      | none => Rom.OComp.pure none
                                                      | some tr12 =>
                                                        (romVerifyCommittedLogUp tr12 tc numQueries siluP).bind fun
                                                          | none => Rom.OComp.pure none
                                                          | some tr13 =>
                                                            romVerifyHiddenMaskedMatMul tr13 dnWRoot
                                                              s.hidden s.width dnSC
                                              | _, _, _, _ => Rom.OComp.pure none
                                          ffnComp.bind fun
                                            | none => Rom.OComp.pure none
                                            | some tr14 =>
                                              let msgVars := dimVars tc.zkrsCommit.encoding.messageWidth
                                              (romChallengeVecE tr14 "lay32.rTrace" msgVars).bind fun (_, tr15) =>
                                              let expectedSlices :=
                                                #[proof.qSlice, proof.kSlice, proof.vSlice,
                                                  proof.attnOutSlice, proof.layerOutSlice]
                                              if proof.layerTraceOpening.slices != expectedSlices then
                                                Rom.OComp.pure none
                                              else
                                                romVerifyTraceOpening tr15 tc numQueries
                                                  proof.layerTraceOpening

theorem romVerifyLayerTurnM32_runEager (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (tc : KVProve.TraceCommitment) (pastKVCommits : Array KVProve.ZKRSRowCommitment)
    (l chunkLen numQueries : Nat) (tr : KVProve.Transcript)
    (proof : KVProve.SuccinctLayerTurnProof) :
    (romVerifyLayerTurnM32 s wc tc pastKVCommits l chunkLen numQueries tr proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyLayerTurnM32 s wc tc pastKVCommits l chunkLen numQueries tr proof) := by
  unfold romVerifyLayerTurnM32 KVProve.verifyLayerTurnM32
  dsimp only
  split
  · rfl
  · step_opt (romVerifySuccinctRMSNorm_runEager _ _ _ _ _)
    rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
    step_opt (romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _)
    step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
    step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
    split
    · rfl
    · step_opt (romVerifyHiddenMaskedSumcheck_runEager _ _ _)
      step_prod (romChallengeVecE_runEager _ _ _)
      step_opt (romVerifyZKRSFoldedKVOpening_runEager _ _ _ _)
      step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
      rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
      step_opt (romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _)
      step_opt (romVerifySuccinctRMSNorm_runEager _ _ _ _ _)
      rename_i tr10
      split
      · cases proof.moeRouter <;> cases proof.moeExpertFFN <;> try rfl
        rename_i rProof eProof
        dsimp only
        rw [Rom.OComp.runEager_bind]
        have hMoe :
            ((romLayerWeightSlotDigest wc l "moe.router").bind fun rtWRoot =>
              (romVerifyHiddenMoERouterM32 tr10 s tc rtWRoot chunkLen numQueries rProof).bind fun
                | none => Rom.OComp.pure none
                | some tr11 => romVerifyHiddenMoEExpertFFN tr11 s wc tc l numQueries eProof).runEager blake2bFam =
            PMF.pure (match verifyHiddenMoERouterM32 tr10 s tc (layerWeightSlotDigest wc l "moe.router")
                        chunkLen numQueries rProof with
              | none => none
              | some tr11 => verifyHiddenMoEExpertFFN tr11 s wc tc l numQueries eProof) := by
          rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
          step_opt (romVerifyHiddenMoERouterM32_runEager _ _ _ _ _ _ _)
          exact romVerifyHiddenMoEExpertFFN_runEager _ _ _ _ _ _ _
        rw [hMoe, PMF.pure_bind]
        cases verifyHiddenMoERouterM32 tr10 s tc (layerWeightSlotDigest wc l "moe.router")
                chunkLen numQueries rProof with
        | none => rfl
        | some tr11 =>
          dsimp only
          cases verifyHiddenMoEExpertFFN tr11 s wc tc l numQueries eProof with
          | none => rfl
          | some tr14 =>
            dsimp only
            step_prod (romChallengeVecE_runEager _ _ _)
            split
            · rfl
            · exact romVerifyTraceOpening_runEager _ _ _ _
      · cases proof.denseGateUpSumcheck <;> cases proof.denseFits16Proof <;>
          cases proof.denseSiluLogUp <;> cases proof.denseDownSumcheck <;> try rfl
        rename_i guSC f16P siluP dnSC
        dsimp only
        rw [Rom.OComp.runEager_bind]
        have hDense :
            ((romLayerWeightSlotDigest wc l "dense.gu").bind fun guWRoot =>
              (romLayerWeightSlotDigest wc l "dense.dn").bind fun dnWRoot =>
              (romVerifyHiddenMaskedMatMul tr10 guWRoot s.width s.hidden guSC).bind fun
                | none => Rom.OComp.pure none
                | some tr11 =>
                  (romVerifyCommittedLogUp tr11 tc numQueries f16P).bind fun
                    | none => Rom.OComp.pure none
                    | some tr12 =>
                      (romVerifyCommittedLogUp tr12 tc numQueries siluP).bind fun
                        | none => Rom.OComp.pure none
                        | some tr13 => romVerifyHiddenMaskedMatMul tr13 dnWRoot s.hidden s.width dnSC).runEager blake2bFam =
            PMF.pure (match verifyHiddenMaskedMatMul tr10 (layerWeightSlotDigest wc l "dense.gu") s.width s.hidden guSC with
              | none => none
              | some tr11 =>
                match verifyCommittedLogUp tr11 tc numQueries f16P with
                | none => none
                | some tr12 =>
                  match verifyCommittedLogUp tr12 tc numQueries siluP with
                  | none => none
                  | some tr13 => verifyHiddenMaskedMatMul tr13 (layerWeightSlotDigest wc l "dense.dn") s.hidden s.width dnSC) := by
          rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
          rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
          step_opt (romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _)
          step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
          step_opt (romVerifyCommittedLogUp_runEager _ _ _ _)
          exact romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _
        rw [hDense, PMF.pure_bind]
        cases verifyHiddenMaskedMatMul tr10 (layerWeightSlotDigest wc l "dense.gu") s.width s.hidden guSC with
        | none => rfl
        | some tr11 =>
          dsimp only
          cases verifyCommittedLogUp tr11 tc numQueries f16P with
          | none => rfl
          | some tr12 =>
            dsimp only
            cases verifyCommittedLogUp tr12 tc numQueries siluP with
            | none => rfl
            | some tr13 =>
              dsimp only
              cases verifyHiddenMaskedMatMul tr13 (layerWeightSlotDigest wc l "dense.dn") s.hidden s.width dnSC with
              | none => rfl
              | some tr14 =>
                dsimp only
                step_prod (romChallengeVecE_runEager _ _ _)
                split
                · rfl
                · exact romVerifyTraceOpening_runEager _ _ _ _

/-- ROM-lifted `verifyReceipt (verifyReceiptMAC macKey)`. -/
def romVerifyReceiptMAC (macKey : ByteArray) (rcpt : KVProve.InputReceipt)
    (externalInput : Array Nat) : Rom.OComp kvRomSpec Bool :=
  (romHash "KVProve/Result" (natArrayToBytes externalInput)).bind fun expectedHash =>
  let signerB := rcpt.signerId.toUTF8
  let msg := macKey ++ u64ToLEBytes rcpt.turnIndex.toUInt64 ++ rcpt.argsHash ++ expectedHash ++
             u64ToLEBytes signerB.size.toUInt64 ++ signerB
  (romHash "KVProve/MAC" msg).bind fun expectedSig =>
  Rom.OComp.pure ((rcpt.resultHash == expectedHash) && (rcpt.signature == expectedSig))

theorem romVerifyReceiptMAC_runEager (macKey : ByteArray) (rcpt : KVProve.InputReceipt)
    (externalInput : Array Nat) :
    (romVerifyReceiptMAC macKey rcpt externalInput).runEager blake2bFam =
      PMF.pure (KVProve.verifyReceipt (KVProve.verifyReceiptMAC macKey) rcpt externalInput) := by
  unfold romVerifyReceiptMAC KVProve.verifyReceipt KVProve.verifyReceiptMAC
    KVProve.hashExternalInput KVProve.computeReceiptMAC
  rw [runEager_bind_pure _ _ _ _ (romHash_runEager _ _)]
  rw [runEager_bind_pure _ _ _ _ (romHash_runEager _ _)]
  rfl

/-- ROM-lifted `SessionStateM32.init`. -/
def romSessionStateM32Init (weightRoot : KVProve.Digest) (maxTurns : Nat := 16)
    (numQueries : Nat := 8) (leafTableMaxBatches : Nat := 688127) :
    Rom.OComp kvRomSpec KVProve.SessionStateM32 :=
  let q := max 1 numQueries
  let kvMaskBudget := max q (maxTurns * q)
  (romHash "KVProve/Init32" weightRoot).bind fun initSeal =>
  Rom.OComp.pure
    { weightRoot := weightRoot
      turnsVerified := 0
      totalTokens := 0
      kvCommits := #[]
      transcriptSeal := initSeal
      budget :=
        { leafTableMaxBatches := leafTableMaxBatches
          leafTableUsedBatches := 0
          queriesPerTurn := q
          kvBlockMaskBudget := kvMaskBudget
          kvBlockUsedQueries := 0 } }

theorem romSessionStateM32Init_runEager (weightRoot : KVProve.Digest)
    (maxTurns numQueries leafTableMaxBatches : Nat) :
    (romSessionStateM32Init weightRoot maxTurns numQueries leafTableMaxBatches).runEager blake2bFam =
      PMF.pure (KVProve.SessionStateM32.init weightRoot maxTurns numQueries leafTableMaxBatches) := by
  unfold romSessionStateM32Init KVProve.SessionStateM32.init
  rw [runEager_bind_pure _ _ _ _ (romHash_runEager _ _)]
  rfl

/-- **Structured `Rom.OComp kvRomSpec` Milestone 3.2b Verifier (`verifyTurnM32StructROM`):**
    Exact `Rom.OComp` lifting of `KVProve.verifyTurnM32` where every BLAKE2b transcript
    absorption, challenge squeeze, seal, salted Merkle multiproof hash, weight-slot digest,
    and `InputReceipt` MAC is an explicit `kvRomSpec` random-oracle query. -/
def verifyTurnM32StructROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (verdict : KVProve.TurnVerdict) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32) :=
  match verdict with
  | .refusedEmpty => Rom.OComp.pure (false, st)
  | .accepted proof =>
    if !st.budget.withinBudget then
      Rom.OComp.pure (false, st)
    else
      let tokens := turn.tokens
      let m := tokens.size
      let extLen := turn.externalInput.size
      let headerOk : Bool :=
        wc.matchesSettings s &&
        wc.root == st.weightRoot &&
        0 < extLen &&
        s.vocabulary < goldilocksP &&
        m < goldilocksP &&
        st.totalTokens + m ≤ s.positions &&
        (tokens.all fun tok => tok < s.vocabulary) &&
        proof.turnIndex == st.turnsVerified &&
        proof.pastLen == st.totalTokens &&
        proof.chunkLen == m &&
        proof.publicTokens == tokens &&
        proof.publicChoices.size == m &&
        (proof.publicChoices.all fun c => c < s.vocabulary) &&
        proof.traceCommit.turnIndex == st.turnsVerified &&
        proof.traceCommit.chunkLen == m &&
        proof.traceCommit.zkrsCommit.encoding.rsBlowup == 4 &&
        proof.newKVCommit.encoding.rsBlowup == 4 &&
        proof.layerProofs.size == s.layers &&
        proof.embOpenings.size == m &&
        isValidPartition spans.toList turn.modelOutput.size
      if !headerOk then
        Rom.OComp.pure (false, st)
      else
        let exactOutOk : Bool :=
          spans.toList.all fun sp =>
            match sp.policy with
            | .exact =>
              (List.range sp.len).all fun d =>
                let outPos := sp.start + d
                let predPos := extLen - 1 + outPos
                proof.publicChoices.getD predPos 0 == turn.modelOutput.getD outPos 0
            | .clippedGap _ _ _ => true
        let receiptComp : Rom.OComp kvRomSpec Bool :=
          match receipt? with
          | none => Rom.OComp.pure true
          | some rcpt =>
            if rcpt.turnIndex == st.turnsVerified then
              romVerifyReceiptMAC macKey rcpt turn.externalInput
            else
              Rom.OComp.pure false
        receiptComp.bind fun receiptOk =>
        if !(exactOutOk && receiptOk) then
          Rom.OComp.pure (false, st)
        else
          (romTranscriptInit "KVProve.FullTurn.M32.v1").bind fun tr0a =>
          (romTranscriptAbsorbBytes tr0a "session.weightRoot" wc.root).bind fun tr0b =>
          (romTranscriptAbsorbBytes tr0b "session.prevSeal" st.transcriptSeal).bind fun tr0c =>
          (romTranscriptAbsorbBytes tr0c "turn.traceRoot" proof.traceCommit.zkrsCommit.merkleRoot).bind fun tr0d =>
          (romTranscriptAbsorbBytes tr0d "turn.newKVRoot" proof.newKVCommit.merkleRoot).bind fun tr0e =>
          (romTranscriptAbsorbBytes tr0e "turn.tokens" (natArrayToBytes tokens)).bind fun tr0f =>
          (romTranscriptAbsorbBytes tr0f "turn.choices" (natArrayToBytes proof.publicChoices)).bind fun tr0 =>
          let embCwW := wc.embCommit.encoding.codewordWidth
          (romFoldl (fun accOpt u =>
            match accOpt with
            | none => Rom.OComp.pure none
            | some tr =>
              (romDeriveZKRSQueryCols tr embCwW numQueries).bind fun (qIdxs, tr') =>
              let expectedSorted := (sortDedupNat qIdxs.toList).toArray
              let op := proof.embOpenings.getD u default
              if op.colIndices == expectedSorted then
                (romZKRSVerifyColOpening wc.embCommit op).bind fun ok =>
                  Rom.OComp.pure (if ok then some tr' else none)
              else
                Rom.OComp.pure none)
            (some tr0) (List.range m)).bind fun
            | none => Rom.OComp.pure (false, st)
            | some tr1 =>
              (romFoldl (fun accOpt l =>
                match accOpt with
                | none => Rom.OComp.pure none
                | some tr =>
                  romVerifyLayerTurnM32 s wc proof.traceCommit st.kvCommits l m numQueries tr
                    (proof.layerProofs.getD l default))
                (some tr1) (List.range s.layers)).bind fun
                | none => Rom.OComp.pure (false, st)
                | some tr2 =>
                  let msgVars := dimVars proof.traceCommit.zkrsCommit.encoding.messageWidth
                  (romChallengeVecE tr2 "turn32.kvBind.r" msgVars).bind fun (_, tr3) =>
                  (romVerifyTraceOpening tr3 proof.traceCommit numQueries proof.newKVBindOpening).bind fun
                    | none => Rom.OComp.pure (false, st)
                    | some tr4 =>
                      (romVerifySuccinctRMSNorm tr4 proof.traceCommit s.width numQueries proof.finalNorm).bind fun
                        | none => Rom.OComp.pure (false, st)
                        | some tr5 =>
                          (romLayerWeightSlotDigest wc s.layers "head").bind fun headWRoot =>
                          (romVerifyHiddenMaskedMatMul tr5 headWRoot s.width s.vocabulary proof.headSumcheck).bind fun
                            | none => Rom.OComp.pure (false, st)
                            | some tr6 =>
                              (romTranscriptChallengeE tr6 "turn32.policy.rho").bind fun (rhoPol, tr7) =>
                              let vPol := dimVars m
                              let expectedPolSum := expectedPolicyCheckSum rhoPol proof.publicChoices
                              (romVerifyMaskedSumcheck tr7 vPol expectedPolSum proof.policySumcheck).bind fun
                                | none => Rom.OComp.pure (false, st)
                                | some (_, _, tr8) =>
                                  (romChallengeVecE tr8 "turn32.turnTrace.r" msgVars).bind fun (_, tr9) =>
                                  let expectedTurnSlices :=
                                    #[proof.embeddedSlice, proof.finalNorm.outSlice, proof.logitsSlice]
                                  if proof.turnTraceOpening.slices != expectedTurnSlices then
                                    Rom.OComp.pure (false, st)
                                  else
                                    (romVerifyTraceOpening tr9 proof.traceCommit numQueries proof.turnTraceOpening).bind fun
                                      | none => Rom.OComp.pure (false, st)
                                      | some tr10 =>
                                        (romTranscriptSeal tr10).bind fun sealVal =>
                                        if proof.turnSeal != sealVal then
                                          Rom.OComp.pure (false, st)
                                        else
                                          let stNext : KVProve.SessionStateM32 :=
                                            { st with
                                              turnsVerified := st.turnsVerified + 1
                                              totalTokens := st.totalTokens + m
                                              kvCommits := st.kvCommits.push proof.newKVCommit
                                              transcriptSeal := sealVal
                                              budget := st.budget.consumeTurn }
                                          Rom.OComp.pure (true, stNext)

theorem verifyTurnM32StructROM_runEager (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (verdict : KVProve.TurnVerdict) :
    (verifyTurnM32StructROM s wc st turn spans receipt? macKey numQueries verdict).runEager blake2bFam =
      PMF.pure (KVProve.verifyTurnM32 s wc st turn spans receipt? macKey numQueries verdict) := by
  cases verdict with
  | refusedEmpty => rfl
  | accepted proof =>
    unfold verifyTurnM32StructROM KVProve.verifyTurnM32
    dsimp only
    split
    · rfl
    · split
      · rfl
      · have hRcpt :
            (match receipt? with
              | none => Rom.OComp.pure true
              | some rcpt =>
                if rcpt.turnIndex == st.turnsVerified then
                  romVerifyReceiptMAC macKey rcpt turn.externalInput
                else
                  Rom.OComp.pure false).runEager blake2bFam =
            PMF.pure (match receipt? with
              | none => true
              | some rcpt =>
                rcpt.turnIndex == st.turnsVerified &&
                verifyReceipt (verifyReceiptMAC macKey) rcpt turn.externalInput) := by
          cases receipt? with
          | none => rfl
          | some rcpt =>
            by_cases hti : (rcpt.turnIndex == st.turnsVerified) = true
            · simp only [hti, ↓reduceIte, Bool.true_and]
              exact romVerifyReceiptMAC_runEager macKey rcpt turn.externalInput
            · simp only [hti, Bool.false_eq_true, ↓reduceIte, Bool.false_and]
              rfl
        rw [runEager_bind_pure _ _ _ _ hRcpt]
        have hIf : ∀ (b : Bool) (c : Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32))
            (v : Bool × KVProve.SessionStateM32),
            c.runEager blake2bFam = PMF.pure v →
            (if !b then Rom.OComp.pure (false, st) else c).runEager blake2bFam =
              PMF.pure (if !b then (false, st) else v) := by
          intro b c v hcv; cases b
          · rfl
          · exact hcv
        apply hIf
        rw [runEager_bind_pure _ _ _ _ (romTranscriptInit_runEager _)]
        rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
        rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
        rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
        rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
        rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
        rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
        let tr0 := ((((((Transcript.init "KVProve.FullTurn.M32.v1").absorbBytes "session.weightRoot" wc.root).absorbBytes
          "session.prevSeal" st.transcriptSeal).absorbBytes "turn.traceRoot" proof.traceCommit.zkrsCommit.merkleRoot).absorbBytes
          "turn.newKVRoot" proof.newKVCommit.merkleRoot).absorbBytes "turn.tokens" (natArrayToBytes turn.tokens)).absorbBytes
          "turn.choices" (natArrayToBytes proof.publicChoices)
        have hEmb :
            (romFoldl (fun accOpt u =>
              match accOpt with
              | none => Rom.OComp.pure none
              | some tr =>
                (romDeriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).bind fun (qIdxs, tr') =>
                let expectedSorted := (sortDedupNat qIdxs.toList).toArray
                let op := proof.embOpenings.getD u default
                if op.colIndices == expectedSorted then
                  (romZKRSVerifyColOpening wc.embCommit op).bind fun ok =>
                    Rom.OComp.pure (if ok then some tr' else none)
                else
                  Rom.OComp.pure none)
              (some tr0) (List.range turn.tokens.size)).runEager blake2bFam =
            PMF.pure ((List.range turn.tokens.size).foldl (fun accOpt u =>
              match accOpt with
              | none => none
              | some tr =>
                if (proof.embOpenings.getD u default).colIndices ==
                      (sortDedupNat (deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).1.toList).toArray &&
                    zkrsVerifyColOpening wc.embCommit (proof.embOpenings.getD u default) then
                  some (deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).2
                else
                  none) (some tr0)) := by
          apply romFoldl_runEager
          intro accOpt u
          cases accOpt with
          | none => rfl
          | some tr =>
            step_prod (romDeriveZKRSQueryCols_runEager _ _ _)
            by_cases hci : ((proof.embOpenings.getD u default).colIndices ==
                (sortDedupNat (deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).1.toList).toArray) = true
            · simp only [hci, ↓reduceIte, Bool.true_and]
              rw [runEager_bind_pure _ _ _ _ (romZKRSVerifyColOpening_runEager _ _)]
              rfl
            · simp only [hci, Bool.false_eq_true, ↓reduceIte, Bool.false_and]
              rfl
        dsimp only [tr0] at hEmb
        step_opt hEmb
        rename_i tr1
        have hLayers :
            (romFoldl (fun accOpt l =>
              match accOpt with
              | none => Rom.OComp.pure none
              | some tr =>
                romVerifyLayerTurnM32 s wc proof.traceCommit st.kvCommits l turn.tokens.size numQueries tr
                  (proof.layerProofs.getD l default))
              (some tr1) (List.range s.layers)).runEager blake2bFam =
            PMF.pure ((List.range s.layers).foldl (fun accOpt l =>
              match accOpt with
              | none => none
              | some tr =>
                verifyLayerTurnM32 s wc proof.traceCommit st.kvCommits l turn.tokens.size numQueries tr
                  (proof.layerProofs.getD l default)) (some tr1)) := by
          apply romFoldl_runEager
          intro accOpt l
          cases accOpt with
          | none => rfl
          | some tr => exact romVerifyLayerTurnM32_runEager _ _ _ _ _ _ _ _ _
        step_opt hLayers
        step_prod (romChallengeVecE_runEager _ _ _)
        step_opt (romVerifyTraceOpening_runEager _ _ _ _)
        step_opt (romVerifySuccinctRMSNorm_runEager _ _ _ _ _)
        rw [runEager_bind_pure _ _ _ _ (romLayerWeightSlotDigest_runEager _ _ _)]
        step_opt (romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _)
        step_prod (romTranscriptChallengeE_runEager _ _)
        step_opt (romVerifyMaskedSumcheck_runEager _ _ _ _)
        step_prod (romChallengeVecE_runEager _ _ _)
        split
        · rfl
        · step_opt (romVerifyTraceOpening_runEager _ _ _ _)
          rw [runEager_bind_pure _ _ _ _ (romTranscriptSeal_runEager _)]
          split <;> rfl

/-- **End-to-End Raw-Byte `Rom.OComp kvRomSpec` Milestone 3.2b Verifier (`verifyTurnM32BytesROM`):**
    Parses raw wire bytes `bytes : ByteArray` via `decodeTurnVerdictExact` and runs
    `verifyTurnM32StructROM` inside `Rom.OComp kvRomSpec`. Malformed byte streams and
    empty refused proofs (`ByteArray.empty`) both return `(false, st)` with state unchanged. -/
def verifyTurnM32BytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (bytes : ByteArray) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32) :=
  match decodeTurnVerdictExact bytes with
  | none => Rom.OComp.pure (false, st)
  | some verdict => verifyTurnM32StructROM s wc st turn spans receipt? macKey numQueries verdict

/-- **Theorem (`verifyTurnM32BytesROM_eq_structured`):**
    Instantiating `kvRomSpec` with `blake2bFam` yields the exact same `(Bool × SessionStateM32)`
    as decoding `bytes` via `decodeTurnVerdictExact` and running `KVProve.verifyTurnM32`. -/
theorem verifyTurnM32BytesROM_eq_structured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (bytes : ByteArray) :
    (verifyTurnM32BytesROM s wc st turn spans receipt? macKey numQueries bytes).runEager blake2bFam =
      PMF.pure (match decodeTurnVerdictExact bytes with
        | none => (false, st)
        | some verdict => KVProve.verifyTurnM32 s wc st turn spans receipt? macKey numQueries verdict) := by
  unfold verifyTurnM32BytesROM
  cases hdec : decodeTurnVerdictExact bytes with
  | none => rfl
  | some verdict =>
    exact verifyTurnM32StructROM_runEager s wc st turn spans receipt? macKey numQueries verdict

/-- **Corollary (`verifyTurnM32BytesROM_on_encoded`):**
    Running `verifyTurnM32BytesROM` on `encodeTurnVerdict v` (for any well-sized `v`) under
    `blake2bFam` agrees identically with `KVProve.verifyTurnM32 ... v`. -/
theorem verifyTurnM32BytesROM_on_encoded (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (v : KVProve.TurnVerdict) (hv : WellSizedTurnVerdict v) :
    (verifyTurnM32BytesROM s wc st turn spans receipt? macKey numQueries
      (encodeTurnVerdict v)).runEager blake2bFam =
      PMF.pure (KVProve.verifyTurnM32 s wc st turn spans receipt? macKey numQueries v) := by
  rw [verifyTurnM32BytesROM_eq_structured, decodeTurnVerdictExact_encodeTurnVerdict v hv]

/-- **Theorem (`refusedTurnBytes_empty`):**
    Enforces FlashProve's `refusedHandsOutNoProof` discipline at the raw wire-byte level:
    1. `encodeTurnVerdict .refusedEmpty = ByteArray.empty` (`0` bytes!),
    2. `decodeTurnVerdict ByteArray.empty 0 = some (.refusedEmpty, 0)`, and
    3. `verifyTurnM32BytesROM ... ByteArray.empty` always returns `(false, st)` with `st` unchanged. -/
theorem refusedTurnBytes_empty (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    encodeTurnVerdict .refusedEmpty = ByteArray.empty ∧
    decodeTurnVerdict ByteArray.empty 0 = some (.refusedEmpty, 0) ∧
    (verifyTurnM32BytesROM s wc st turn spans receipt? macKey numQueries
      ByteArray.empty).runEager blake2bFam = PMF.pure (false, st) := by
  refine ⟨rfl, rfl, ?_⟩
  rw [verifyTurnM32BytesROM_eq_structured, decodeTurnVerdictExact_empty]
  rfl

/-! ## Section 4: Multi-Turn Raw-Byte Session Verifier & Soundness Theorems -/

/-- Public per-turn metadata for a Milestone 3.2b raw-byte session (paired with raw wire bytes
    `ByteArray` in `List (SessionTurnM32Step × ByteArray)`). -/
structure SessionTurnM32Step where
  turn : KVProve.Turn
  spans : Array KVProve.PolicySpan
  receipt? : Option KVProve.InputReceipt
  deriving Inhabited

/-- Extract `(Turn, List PolicySpan)` pairs for Milestone 2's `KVProve.sessionMatchesPolicy`. -/
def sessionM32TurnSpecs (steps : List (SessionTurnM32Step × ByteArray)) :
    List (KVProve.Turn × List KVProve.PolicySpan) :=
  steps.map fun (st, _) => (st.turn, st.spans.toList)

/-- Extract the raw `List KVProve.Turn` for Milestone 1's `KVProve.fullSessionMatchesExact`. -/
def sessionM32Turns (steps : List (SessionTurnM32Step × ByteArray)) : List KVProve.Turn :=
  steps.map fun (st, _) => st.turn

/-- Flattened prefix token array of the first `k` turns in `steps`. -/
def flattenSessionM32Prefix (steps : List (SessionTurnM32Step × ByteArray)) (k : Nat) :
    Array Nat :=
  (steps.take k).foldl (fun acc p => acc ++ p.1.turn.tokens) #[]

/-- Full-prefix span satisfaction predicate for a Milestone 3.2b raw-byte session (exact
    counterpart of Milestone 4b's `SessionSatisfiesFullSpans`). -/
def SessionM32SatisfiesFullSpans (s : Settings) (t : Tables) (M : Weights)
    (steps : List (SessionTurnM32Step × ByteArray)) : Prop :=
  ∀ k : Fin steps.length,
    let past := flattenSessionM32Prefix steps k.val
    let step := steps[k].1
    let fullTr := IntegerTransformer.trace s t M (past ++ step.turn.tokens)
    IntegerTransformer.allConditionsHold s fullTr = true ∧
    ∀ sp ∈ step.spans.toList,
      match sp.policy with
      | .exact =>
        ∀ j : Fin sp.len,
          fullTr.choices.entry (past.size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
            step.turn.modelOutput.entry (sp.start + j.val)
      | .clippedGap _ _ _ =>
        KVProve.fullSpanMatchesPolicy s.vocabulary fullTr past.size step.turn sp = true

/-- Structured pure raw-byte session verification loop (decodes each turn via
    `decodeTurnVerdictExact` and runs `KVProve.verifyTurnM32`). -/
def verifySessionM32StepsBytesStructured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (st : KVProve.SessionStateM32) :
    List (SessionTurnM32Step × ByteArray) → Bool × KVProve.SessionStateM32
  | [] => (true, st)
  | (step, bytes) :: rest =>
    let (ok, stNext) :=
      match decodeTurnVerdictExact bytes with
      | none => (false, st)
      | some verdict =>
        KVProve.verifyTurnM32 s wc st step.turn step.spans step.receipt? macKey numQueries verdict
    if ok then
      verifySessionM32StepsBytesStructured s wc macKey numQueries stNext rest
    else
      (false, st)

/-- Structured pure raw-byte session verifier starting from `SessionStateM32.init`. -/
def verifySessionM32BytesStructured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat := 8)
    (maxTurns : Nat := 16) (leafTableMaxBatches : Nat := 688127)
    (steps : List (SessionTurnM32Step × ByteArray)) : Bool × KVProve.SessionStateM32 :=
  verifySessionM32StepsBytesStructured s wc macKey numQueries
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches) steps

/-- Multi-turn `Rom.OComp kvRomSpec` raw-byte session verifier loop over
    `List (SessionTurnM32Step × ByteArray)`. -/
def verifySessionM32StepsBytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (st : KVProve.SessionStateM32) :
    List (SessionTurnM32Step × ByteArray) → Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32)
  | [] => Rom.OComp.pure (true, st)
  | (step, bytes) :: rest =>
    (verifyTurnM32BytesROM s wc st step.turn step.spans step.receipt? macKey numQueries bytes).bind
      fun (ok, stNext) =>
        if ok then
          verifySessionM32StepsBytesROM s wc macKey numQueries stNext rest
        else
          Rom.OComp.pure (false, st)

/-- **Multi-Turn `Rom.OComp kvRomSpec` Raw-Byte Session Verifier (`verifySessionM32BytesROM`):**
    Initializes `SessionStateM32` via `romSessionStateM32Init` and verifies every turn's raw
    wire bytes sequentially via `verifyTurnM32BytesROM`. -/
def verifySessionM32BytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat := 8)
    (maxTurns : Nat := 16) (leafTableMaxBatches : Nat := 688127)
    (steps : List (SessionTurnM32Step × ByteArray)) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32) :=
  (romSessionStateM32Init wc.root maxTurns numQueries leafTableMaxBatches).bind fun st0 =>
    verifySessionM32StepsBytesROM s wc macKey numQueries st0 steps

theorem verifySessionM32StepsBytesROM_eq_structured (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (macKey : ByteArray) (numQueries : Nat)
    (st : KVProve.SessionStateM32) (steps : List (SessionTurnM32Step × ByteArray)) :
    (verifySessionM32StepsBytesROM s wc macKey numQueries st steps).runEager blake2bFam =
      PMF.pure (verifySessionM32StepsBytesStructured s wc macKey numQueries st steps) := by
  induction steps generalizing st with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨step, bytes⟩
    unfold verifySessionM32StepsBytesROM verifySessionM32StepsBytesStructured
    rw [runEager_bind_pure _ _ _ _
      (verifyTurnM32BytesROM_eq_structured s wc st step.turn step.spans step.receipt? macKey numQueries bytes)]
    cases decodeTurnVerdictExact bytes with
    | none => rfl
    | some verdict =>
      dsimp only
      split
      · exact ih _
      · rfl

theorem verifySessionM32BytesROM_eq_structured (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (macKey : ByteArray)
    (numQueries maxTurns leafTableMaxBatches : Nat)
    (steps : List (SessionTurnM32Step × ByteArray)) :
    (verifySessionM32BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches steps).runEager blake2bFam =
      PMF.pure (verifySessionM32BytesStructured s wc macKey numQueries maxTurns leafTableMaxBatches steps) := by
  unfold verifySessionM32BytesROM verifySessionM32BytesStructured
  rw [runEager_bind_pure _ _ _ _ (romSessionStateM32Init_runEager wc.root maxTurns numQueries leafTableMaxBatches)]
  exact verifySessionM32StepsBytesROM_eq_structured s wc macKey numQueries _ steps

/-- Inductive cross-turn state invariant for Milestone 3.2b (`SessionStateM32 ↔ KVCache`). -/
def SessionKVBoundM32 (s : Settings) (t : Tables) (M : Weights)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat) : Prop :=
  kv.len = st.totalTokens ∧
  kv.pastOk = true ∧
  KVProve.KVCache.matchesTrace s (IntegerTransformer.trace s t M past) kv ∧
  past.all (fun tok => tok < s.vocabulary) = true ∧
  st.turnsVerified = st.kvCommits.size

theorem SessionKVBoundM32.init (s : Settings) (t : Tables) (M : Weights)
    (root : KVProve.Digest) (maxTurns numQueries leafTableMaxBatches : Nat) :
    SessionKVBoundM32 s t M
      (KVProve.SessionStateM32.init root maxTurns numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[] :=
  ⟨rfl, rfl, KVProve.KVCache.empty_matchesTrace s t M, by simp, rfl⟩

/-- Single-turn M3.2b soundness predicate (the M3.2b counterpart of Milestone 4b's
    `SingleTurnStepSound`): whenever `KVProve.verifyTurnM32` accepts a decoded `verdict` from a
    `SessionKVBoundM32` state `(st, kv, past)` yielding `(true, stNext)`, the turn satisfies
    `KVProve.turnMatchesPolicy` at `M` and preserves `SessionKVBoundM32` into Turn `k + 1`. -/
def SingleTurnStepM32Sound (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM32Step) (verdict : KVProve.TurnVerdict) : Prop :=
  SessionKVBoundM32 s t M st kv past →
  ∀ stNext : KVProve.SessionStateM32,
    KVProve.verifyTurnM32 s wc st step.turn step.spans step.receipt? macKey numQueries verdict =
      (true, stNext) →
    KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
    SessionKVBoundM32 s t M stNext
      (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens)

private theorem verifySessionM32StepsBytesStructured_sound
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List (SessionTurnM32Step × ByteArray))
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM32StepsBytesStructured s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length) (verdict : KVProve.TurnVerdict),
        decodeTurnVerdictExact steps[k].2 = some verdict →
        SingleTurnStepM32Sound s t wc macKey numQueries M st' kv' past' steps[k].1 verdict) :
    KVProve.sessionMatchesPolicyLoop s t M kv (sessionM32TurnSpecs steps) = true := by
  induction steps generalizing st kv past with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨step, bytes⟩
    unfold verifySessionM32StepsBytesStructured at hAccept
    cases hdec : decodeTurnVerdictExact bytes with
    | none =>
      simp [hdec] at hAccept
    | some verdict =>
      simp only [hdec] at hAccept
      rcases hvt : KVProve.verifyTurnM32 s wc st step.turn step.spans step.receipt? macKey numQueries verdict with ⟨ok, stNext⟩
      rw [hvt] at hAccept
      cases ok with
      | false => simp at hAccept
      | true =>
        simp only [↓reduceIte] at hAccept
        have h0 := hSteps st kv past ⟨0, Nat.zero_lt_succ _⟩ verdict hdec hBound stNext hvt
        simp only [Fin.getElem_fin, List.getElem_cons_zero] at h0
        rcases h0 with ⟨hTurnOk, hBoundNext⟩
        have hRestOk := ih stNext (KVProve.runChunk s t M kv step.turn.tokens).nextKV
          (past ++ step.turn.tokens) hBoundNext hAccept
          (fun st' kv' past' m v hdv =>
            hSteps st' kv' past' ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩ v hdv)
        simp only [sessionM32TurnSpecs, List.map_cons, KVProve.sessionMatchesPolicyLoop]
        simp only [Bool.and_eq_true]
        exact ⟨hTurnOk, hRestOk⟩

/-- **Deterministic Good-Event Raw-Byte Multi-Turn Soundness (`multiTurnSoundBytes_underPolicy_of_goodEvents`):**
    If `verifySessionM32BytesROM` accepts all turns (under `blake2bFam`) and every turn's decoded
    verdict satisfies `SingleTurnStepM32Sound`, then the session satisfies `KVProve.sessionMatchesPolicy`. -/
theorem multiTurnSoundBytes_underPolicy_of_goodEvents
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches : Nat)
    (M : Weights) (steps : List (SessionTurnM32Step × ByteArray))
    (stEnd : KVProve.SessionStateM32)
    (hROM : (verifySessionM32BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches steps).runEager blake2bFam =
              PMF.pure (true, stEnd))
    (hSteps :
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (k : Fin steps.length) (verdict : KVProve.TurnVerdict),
        decodeTurnVerdictExact steps[k].2 = some verdict →
        SingleTurnStepM32Sound s t wc macKey numQueries M st kv past steps[k].1 verdict) :
    KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs steps) = true := by
  rw [verifySessionM32BytesROM_eq_structured] at hROM
  have hEq := pmf_pure_inj hROM
  have hAcc : (verifySessionM32BytesStructured s wc macKey numQueries maxTurns leafTableMaxBatches steps).1 = true := by
    rw [hEq]
  exact verifySessionM32StepsBytesStructured_sound s t wc macKey numQueries M steps
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
    (KVProve.KVCache.empty s.layers) #[]
    (SessionKVBoundM32.init s t M wc.root maxTurns numQueries leafTableMaxBatches)
    hAcc hSteps

private theorem measure_badUnion_le_bytes
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    {N : Nat} (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn) :
    μ (BadWeight ∪ ⋃ k : Fin N, BadTurn k) ≤ multiTurnErrorBound N εTurn εWeight := by
  calc μ (BadWeight ∪ ⋃ k : Fin N, BadTurn k)
      ≤ μ BadWeight + μ (⋃ k : Fin N, BadTurn k) := MeasureTheory.measure_union_le _ _
    _ ≤ μ BadWeight + ∑' k : Fin N, μ (BadTurn k) :=
        add_le_add le_rfl (MeasureTheory.measure_iUnion_le BadTurn)
    _ = μ BadWeight + ∑ k : Fin N, μ (BadTurn k) := by rw [tsum_fintype]
    _ ≤ εWeight + ∑ _k : Fin N, εTurn :=
        add_le_add hWeight (Finset.sum_le_sum fun k _ => hTurn k)
    _ = multiTurnErrorBound N εTurn εWeight := by
        unfold multiTurnErrorBound
        simp [Finset.sum_const, nsmul_eq_mul, add_comm]

/-- **Layer 1 End-to-End Raw-Byte Multi-Turn Soundness (`multiTurnSoundBytes_underPolicy`):**
    Composes `decodeTurnVerdictExact`, `verifySessionM32BytesROM_eq_structured`, and Milestone 4b's
    `multiTurnErrorBound N εTurn εWeight` over raw `ByteArray` wire proofs executed inside
    FlashProve's `Rom.OComp kvRomSpec` monad. -/
theorem multiTurnSoundBytes_underPolicy
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List (SessionTurnM32Step × ByteArray))
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (verdict : KVProve.TurnVerdict),
        decodeTurnVerdictExact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some verdict →
        SingleTurnStepM32Sound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1 verdict) :
    μ { ω : Ω |
        (∃ stEnd, (verifySessionM32BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
        KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stEnd, (verifySessionM32BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs (steps ω)) ≠ true } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨⟨stEnd, hROM⟩, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hOk := multiTurnSoundBytes_underPolicy_of_goodEvents s t wc macKey numQueries
      maxTurns leafTableMaxBatches M (steps ω) stEnd hROM
      (fun st kv past k verdict hdv => by
        let kN : Fin N := ⟨k.val, by rw [← hLen ω]; exact k.isLt⟩
        exact hSound ω hNotW kN (hNotT kN) st kv past verdict hdv)
    exact hFail hOk
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_bytes μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

/-- **Layer 2 End-to-End Raw-Byte Exact Soundness (`multiTurnSoundBytes_exact`):**
    Under an all-`exact` span policy (`cap = 0`), except with probability at most
    `N * εTurn + εWeight`, every accepted raw-byte `Rom.OComp` multi-turn session satisfies
    Milestone 1's `KVProve.fullSessionMatchesExact s t M (sessionM32Turns (steps ω)) = true`
    (matching `IntegerTransformer.model` bit-for-bit on the full flattened prefix from token `0`). -/
theorem multiTurnSoundBytes_exact
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List (SessionTurnM32Step × ByteArray))
    (hLen : ∀ ω, (steps ω).length = N)
    (hExact : ∀ ω, ∀ p ∈ steps ω,
      KVProve.isValidPartition p.1.spans.toList p.1.turn.modelOutput.size = true ∧
      ∀ sp ∈ p.1.spans.toList, sp.policy = .exact)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (verdict : KVProve.TurnVerdict),
        decodeTurnVerdictExact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some verdict →
        SingleTurnStepM32Sound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1 verdict) :
    μ { ω : Ω |
        (∃ stEnd, (verifySessionM32BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
        KVProve.fullSessionMatchesExact s t M (sessionM32Turns (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stEnd, (verifySessionM32BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          KVProve.fullSessionMatchesExact s t M (sessionM32Turns (steps ω)) ≠ true } ⊆
      { ω : Ω |
          (∃ stEnd, (verifySessionM32BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs (steps ω)) ≠ true } := by
    intro ω ⟨hAcc, hFailFull⟩
    refine ⟨hAcc, fun hPol => hFailFull ?_⟩
    let stepsM3b : List SessionTurnStep :=
      (steps ω).map fun p =>
        { turn := p.1.turn, spans := p.1.spans, receipt? := p.1.receipt?, proof := default }
    have hEq := sessionMatchesPolicy_allExact_eq_full s t M stepsM3b
      (fun st hst => by
        rcases List.mem_map.mp hst with ⟨x, hx, rfl⟩
        exact hExact ω x hx)
    have hSpecs : sessionTurnSpecs stepsM3b = sessionM32TurnSpecs (steps ω) := by
      simp [stepsM3b, sessionTurnSpecs, sessionM32TurnSpecs, List.map_map]
    have hTurns : sessionTurns stepsM3b = sessionM32Turns (steps ω) := by
      simp [stepsM3b, sessionTurns, sessionM32Turns, List.map_map]
    rw [hSpecs, hTurns] at hEq
    exact hEq.symm.trans hPol
  exact le_trans (MeasureTheory.measure_mono hSub)
    (multiTurnSoundBytes_underPolicy μ s t wc macKey numQueries maxTurns leafTableMaxBatches N
      M steps hLen εTurn εWeight BadWeight BadTurn hWeight hTurn hSound)

private theorem flattenSessionM32Prefix_cons_succ (hd : SessionTurnM32Step × ByteArray)
    (rest : List (SessionTurnM32Step × ByteArray)) (k : Nat) :
    flattenSessionM32Prefix (hd :: rest) (k + 1) =
      hd.1.turn.tokens ++ flattenSessionM32Prefix rest k := by
  have hFold : ∀ (l : List (SessionTurnM32Step × ByteArray)) (init : Array Nat),
      l.foldl (fun acc p => acc ++ p.1.turn.tokens) init =
        init ++ l.foldl (fun acc p => acc ++ p.1.turn.tokens) #[] := by
    intro l
    induction l with
    | nil => intro init; simp
    | cons x xs ih =>
      intro init
      simp only [List.foldl_cons, Array.empty_append]
      rw [ih (init ++ x.1.turn.tokens), ih x.1.turn.tokens, Array.append_assoc]
  unfold flattenSessionM32Prefix
  simp only [List.take_succ_cons, List.foldl_cons, Array.empty_append]
  exact hFold (rest.take k) hd.1.turn.tokens

private theorem fullSpans_of_verifySessionM32StepsBytesStructured
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List (SessionTurnM32Step × ByteArray))
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM32StepsBytesStructured s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length) (verdict : KVProve.TurnVerdict),
        decodeTurnVerdictExact steps[k].2 = some verdict →
        SingleTurnStepM32Sound s t wc macKey numQueries M st' kv' past' steps[k].1 verdict) :
    ∀ k : Fin steps.length,
      let pfx := past ++ flattenSessionM32Prefix steps k.val
      let step := steps[k].1
      let fullTr := IntegerTransformer.trace s t M (pfx ++ step.turn.tokens)
      IntegerTransformer.allConditionsHold s fullTr = true ∧
      ∀ sp ∈ step.spans.toList,
        match sp.policy with
        | .exact =>
          ∀ j : Fin sp.len,
            fullTr.choices.entry (pfx.size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
              step.turn.modelOutput.entry (sp.start + j.val)
        | .clippedGap _ _ _ =>
          KVProve.fullSpanMatchesPolicy s.vocabulary fullTr pfx.size step.turn sp = true := by
  induction steps generalizing st kv past with
  | nil => intro k; exact Fin.elim0 k
  | cons hd rest ih =>
    rcases hd with ⟨step, bytes⟩
    unfold verifySessionM32StepsBytesStructured at hAccept
    cases hdec : decodeTurnVerdictExact bytes with
    | none => simp [hdec] at hAccept
    | some verdict =>
      simp only [hdec] at hAccept
      rcases hvt : KVProve.verifyTurnM32 s wc st step.turn step.spans step.receipt? macKey numQueries verdict with ⟨ok, stNext⟩
      rw [hvt] at hAccept
      cases ok with
      | false => simp at hAccept
      | true =>
        simp only [↓reduceIte] at hAccept
        have h0 := hSteps st kv past ⟨0, Nat.zero_lt_succ _⟩ verdict hdec hBound stNext hvt
        simp only [Fin.getElem_fin, List.getElem_cons_zero] at h0
        rcases h0 with ⟨hTurnPol, hBoundNext⟩
        intro k
        cases k using Fin.cases with
        | zero =>
          have hpfx : past ++ flattenSessionM32Prefix ((step, bytes) :: rest) 0 = past := by
            simp [flattenSessionM32Prefix]
          change IntegerTransformer.allConditionsHold s
              (IntegerTransformer.trace s t M ((past ++ flattenSessionM32Prefix ((step, bytes) :: rest) 0) ++ step.turn.tokens)) = true ∧
            ∀ sp ∈ step.spans.toList,
              match sp.policy with
              | .exact =>
                ∀ j : Fin sp.len,
                  (IntegerTransformer.trace s t M ((past ++ flattenSessionM32Prefix ((step, bytes) :: rest) 0) ++ step.turn.tokens)).choices.entry
                    ((past ++ flattenSessionM32Prefix ((step, bytes) :: rest) 0).size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
                    step.turn.modelOutput.entry (sp.start + j.val)
              | .clippedGap _ _ _ =>
                KVProve.fullSpanMatchesPolicy s.vocabulary
                  (IntegerTransformer.trace s t M ((past ++ flattenSessionM32Prefix ((step, bytes) :: rest) 0) ++ step.turn.tokens))
                  (past ++ flattenSessionM32Prefix ((step, bytes) :: rest) 0).size step.turn sp = true
          rw [hpfx]
          unfold KVProve.turnMatchesPolicy at hTurnPol
          dsimp only at hTurnPol
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hTurnPol
          rcases hTurnPol with ⟨⟨⟨⟨⟨⟨_, hExtPos⟩, _⟩, _⟩, hPastOkNext⟩, _⟩, hSpansAll⟩
          have hTokPos : 0 < step.turn.tokens.size := by
            unfold KVProve.Turn.tokens
            simp only [Array.size_append]
            omega
          have hRun := KVProve.runChunk_eq_model s t M past step.turn.tokens kv
            hBound.2.2.1 hTokPos hBound.2.2.2.1
          rcases hRun with ⟨_, hMatchNext, hChoicesEq⟩
          have hLogitsEq := runChunk_allLogits_eq s t M past step.turn.tokens kv hBound.2.2.1
          have hCond : IntegerTransformer.allConditionsHold s
              (IntegerTransformer.trace s t M (past ++ step.turn.tokens)) = true := by
            have h4 := hMatchNext.2.2.2
            rw [← h4, hPastOkNext]
          have hPastChSz : (IntegerTransformer.trace s t M past).choices.size = past.size := by
            simp [IntegerTransformer.trace, KVProve.streamAbove_firstLayers_size]
          have hPastLogSz : (IntegerTransformer.trace s t M past).logits.size = past.size := by
            simp [IntegerTransformer.trace, KVProve.streamAbove_firstLayers_size]
          refine ⟨hCond, fun sp hsp => ?_⟩
          have hSpOk := List.all_eq_true.mp hSpansAll sp hsp
          cases hpol : sp.policy with
          | exact =>
            simp only [KVProve.spanMatchesPolicy, hpol] at hSpOk
            intro j
            have hjOk := List.all_eq_true.mp hSpOk j.val (List.mem_range.mpr j.isLt)
            have hjEq := beq_iff_eq.mp hjOk
            have hIdx : past.size + step.turn.externalInput.size - 1 + (sp.start + j.val) =
                (IntegerTransformer.trace s t M past).choices.size +
                  (step.turn.externalInput.size - 1 + (sp.start + j.val)) := by
              rw [hPastChSz]; omega
            rw [hIdx, hChoicesEq, KVProve.Array.entry_append_add]
            exact hjEq
          | clippedGap C theta cap =>
            simp only [KVProve.spanMatchesPolicy, hpol] at hSpOk
            simp only [KVProve.fullSpanMatchesPolicy, hpol]
            have hCostsEq :
                (List.range sp.len).map (fun j =>
                  let k_1 := sp.start + j
                  let pos := past.size + step.turn.externalInput.size - 1 + k_1
                  KVProve.tokenCost s.vocabulary
                    ((IntegerTransformer.trace s t M (past ++ step.turn.tokens)).logits.entry pos)
                    (step.turn.modelOutput.entry k_1)) =
                (List.range sp.len).map (fun j =>
                  let k_1 := sp.start + j
                  let pos := step.turn.externalInput.size - 1 + k_1
                  KVProve.tokenCost s.vocabulary
                    ((KVProve.runChunk s t M kv step.turn.tokens).allLogits.entry pos)
                    (step.turn.modelOutput.entry k_1)) := by
              refine List.map_congr_left fun j _ => ?_
              dsimp only
              have hIdx : past.size + step.turn.externalInput.size - 1 + (sp.start + j) =
                  (IntegerTransformer.trace s t M past).logits.size +
                    (step.turn.externalInput.size - 1 + (sp.start + j)) := by
                rw [hPastLogSz]; omega
              rw [hIdx, hLogitsEq, KVProve.Array.entry_append_add]
            rw [hCostsEq]
            exact hSpOk
        | succ k' =>
          have hIH := ih stNext (KVProve.runChunk s t M kv step.turn.tokens).nextKV
            (past ++ step.turn.tokens) hBoundNext hAccept
            (fun st' kv' past' m v hdv =>
              hSteps st' kv' past' ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩ v hdv)
            k'
          have hpfx : past ++ flattenSessionM32Prefix ((step, bytes) :: rest) (k'.val + 1) =
              (past ++ step.turn.tokens) ++ flattenSessionM32Prefix rest k'.val := by
            rw [flattenSessionM32Prefix_cons_succ, Array.append_assoc]
          simpa only [Fin.val_succ, hpfx, List.getElem_cons_succ] using hIH

/-- **Layer 2 End-to-End Raw-Byte Span-Adaptive Soundness (`multiTurnSoundBytes_spanAdaptive`):**
    Under any mixed span-adaptive policy (`exact` on critical spans, `clippedGap` on prose spans),
    except with probability at most `N * εTurn + εWeight`, every accepted raw-byte `Rom.OComp`
    multi-turn session satisfies `SessionM32SatisfiesFullSpans s t M (steps ω)` on the full-prefix
    `IntegerTransformer.trace` from token `0`. -/
theorem multiTurnSoundBytes_spanAdaptive
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List (SessionTurnM32Step × ByteArray))
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (verdict : KVProve.TurnVerdict),
        decodeTurnVerdictExact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some verdict →
        SingleTurnStepM32Sound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1 verdict) :
    μ { ω : Ω |
        (∃ stEnd, (verifySessionM32BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
        ¬ SessionM32SatisfiesFullSpans s t M (steps ω) } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stEnd, (verifySessionM32BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          ¬ SessionM32SatisfiesFullSpans s t M (steps ω) } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨⟨stEnd, hROM⟩, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    rw [verifySessionM32BytesROM_eq_structured] at hROM
    have hEq := pmf_pure_inj hROM
    have hAcc : (verifySessionM32BytesStructured s wc macKey numQueries maxTurns leafTableMaxBatches
        (steps ω)).1 = true := by
      rw [hEq]
    have hFull : SessionM32SatisfiesFullSpans s t M (steps ω) := by
      intro k
      have hRes := fullSpans_of_verifySessionM32StepsBytesStructured s t wc macKey numQueries M
        (steps ω)
        (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
        (KVProve.KVCache.empty s.layers) #[]
        (SessionKVBoundM32.init s t M wc.root maxTurns numQueries leafTableMaxBatches)
        hAcc
        (fun st kv past m v hdv => by
          let mN : Fin N := ⟨m.val, by rw [← hLen ω]; exact m.isLt⟩
          exact hSound ω hNotW mN (hNotT mN) st kv past v hdv)
        k
      simpa only [Array.empty_append] using hRes
    exact hFail hFull
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_bytes μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

end

end KVProve.Soundness.OnBytesTurn
