-- Copyright 2026 Anthropic PBC
-- SPDX-License-Identifier: Apache-2.0
/-
Run/CodingBits.lean: bit strings and byte strings.

Definitions that compute, with guards (tests that run while the file compiles).
The one oracle of this library's definitions is a function on bit strings with answers of lam bits
(Rom/Family.lean); in this file lam is 256; the programs' format speaks of byte strings and digests
of 32 bytes.

The order of bits is that of Fmt/Rules1.lean (`bitAt`): bit i of a string is bit (i mod 8), counted
from the lowest, of byte (i div 8). With it "the first w bits of a block" are "the low w bits of its
first word" (w at most 64).

Main names:
  `bytesL l`: the bytes of a bit string, eight bits a byte; a last group of fewer than eight bits is
    filled up with 0 (`whole l` says whether there is one).
  `bitsToBytes l`: the same as a `ByteArray`.
  `bitsOfByte`, `bitsL`, `bytesToBits`: the way back.
  `digToBytes`, `bytesToDig`: a digest of 256 bits as 32 bytes, and back (of a shorter string:
    filled up with 0; of a longer one: its first 32 bytes).

Limits: no theorem in this file: that the two ways undo each other is guarded at examples only.

Terms: lean/GLOSSARY.md.
-/
import Fmt.Rules1
import Iop.Wire

namespace Run

/-- The byte whose bits, lowest first, are the first eight of l (a shorter list is filled up with
0). -/
def byteOf (l : List Bool) : UInt8 :=
  (l.take 8).foldr (fun b acc => acc * 2 + (if b then 1 else 0)) 0

/-- The bytes of a bit string; a last group of fewer than eight bits is filled up with 0. -/
def bytesL : List Bool → List UInt8
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: r =>
    byteOf [b0, b1, b2, b3, b4, b5, b6, b7] :: bytesL r
  | [] => []
  | l => [byteOf l]

def bitsToBytes (l : List Bool) : ByteArray := ⟨(bytesL l).toArray⟩

/-- Pack 8 bits (lowest bit first) directly into a `UInt8` without list allocation. -/
@[inline] def pack8 (b0 b1 b2 b3 b4 b5 b6 b7 : Bool) : UInt8 :=
  (if b0 then 1 else 0) |||
  (if b1 then 2 else 0) |||
  (if b2 then 4 else 0) |||
  (if b3 then 8 else 0) |||
  (if b4 then 16 else 0) |||
  (if b5 then 32 else 0) |||
  (if b6 then 64 else 0) |||
  (if b7 then 128 else 0)

theorem pack8_eq_byteOf (b0 b1 b2 b3 b4 b5 b6 b7 : Bool) :
    pack8 b0 b1 b2 b3 b4 b5 b6 b7 = byteOf [b0, b1, b2, b3, b4, b5, b6, b7] := by
  cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;>
  cases b4 <;> cases b5 <;> cases b6 <;> cases b7 <;> rfl

/-- Tail-recursive accumulator packing `List Bool` directly into an `Array UInt8`. -/
def bytesArrAux : List Bool → Array UInt8 → Array UInt8
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: r, acc =>
    bytesArrAux r (acc.push (pack8 b0 b1 b2 b3 b4 b5 b6 b7))
  | [], acc => acc
  | l, acc => acc.push (byteOf l)

theorem bytesArrAux_eq (l : List Bool) :
    ∀ acc : Array UInt8, bytesArrAux l acc = acc ++ (bytesL l).toArray := by
  fun_induction bytesL l with
  | case1 b0 b1 b2 b3 b4 b5 b6 b7 r ih =>
      intro acc
      rw [bytesArrAux, pack8_eq_byteOf, ih]
      simp
  | case2 =>
      intro acc
      simp [bytesArrAux]
  | case3 l h1 h2 =>
      intro acc
      rw [bytesArrAux]
      · simp
      · exact h1
      · exact h2

def bytesLFast (l : List Bool) : List UInt8 := (bytesArrAux l #[]).toList

@[csimp] theorem bytesL_eq_fast : bytesL = bytesLFast := by
  funext l
  unfold bytesLFast
  rw [bytesArrAux_eq]
  simp

def bitsToBytesFast (l : List Bool) : ByteArray := ⟨bytesArrAux l #[]⟩

@[csimp] theorem bitsToBytes_eq_fast : bitsToBytes = bitsToBytesFast := by
  funext l
  unfold bitsToBytes bitsToBytesFast
  rw [bytesArrAux_eq]
  simp

/-- The length is a multiple of 8. -/
def whole (l : List Bool) : Bool := l.length % 8 == 0

/-- Pack exactly `n` bytes (8*n bits) directly onto `acc`, returning `none` if length ≠ 8*n. -/
def packExactBytes : ℕ → List Bool → Array UInt8 → Option (Array UInt8)
  | 0, [], acc => some acc
  | n + 1, b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: r, acc =>
    packExactBytes n r (acc.push (pack8 b0 b1 b2 b3 b4 b5 b6 b7))
  | _, _, _ => none

theorem packExactBytes_eq (n : ℕ) :
    ∀ (l : List Bool) (acc : Array UInt8),
      packExactBytes n l acc =
        if l.length = 8 * n then some (acc ++ (bytesL l).toArray) else none := by
  induction n with
  | zero =>
    intro l acc
    cases l with
    | nil => simp [packExactBytes, bytesL]
    | cons _ _ => simp [packExactBytes]
  | succ n ih =>
    intro l acc
    match l with
    | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: r =>
      rw [packExactBytes, pack8_eq_byteOf, ih]
      have hlen : (b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: r).length = 8 * (n + 1) ↔
          r.length = 8 * n := by
        simp; omega
      by_cases hr : r.length = 8 * n
      · rw [if_pos hr, if_pos (hlen.mpr hr)]
        simp [bytesL]
      · rw [if_neg hr, if_neg (fun h => hr (hlen.mp h))]
    | [] | [_] | [_, _] | [_, _, _] | [_, _, _, _] | [_, _, _, _, _]
    | [_, _, _, _, _, _] | [_, _, _, _, _, _, _] =>
      simp [packExactBytes]; try omega

/-- The eight bits of a byte, lowest first. -/
def bitsOfByte (x : UInt8) : List Bool :=
  (List.range 8).map fun i => (x >>> UInt8.ofNat i) &&& 1 == 1

@[inline] def bitsOfByteFast (x : UInt8) : List Bool :=
  [ x &&& 1 == 1,
    (x >>> 1) &&& 1 == 1,
    (x >>> 2) &&& 1 == 1,
    (x >>> 3) &&& 1 == 1,
    (x >>> 4) &&& 1 == 1,
    (x >>> 5) &&& 1 == 1,
    (x >>> 6) &&& 1 == 1,
    (x >>> 7) &&& 1 == 1 ]

@[csimp] theorem bitsOfByte_eq_fast : bitsOfByte = bitsOfByteFast := by
  funext x
  rfl

def bitsL (l : List UInt8) : List Bool := l.flatMap bitsOfByte

def bytesToBits (b : ByteArray) : List Bool := bitsL b.data.toList

/-- A digest as 32 bytes. -/
def digToBytes (d : Iop.Dig 256) : ByteArray := bitsToBytes (List.ofFn d)

/-- 32 bytes as a digest. -/
def bytesToDig (b : ByteArray) : Iop.Dig 256 := fun i => _root_.Fmt.bitAt b i.val

#guard (bitsToBytes (bytesToBits (_root_.Fmt.pattern 40))).data == (_root_.Fmt.pattern 40).data
#guard (digToBytes (bytesToDig (_root_.Fmt.pattern 32))).data == (_root_.Fmt.pattern 32).data
#guard bytesL [true, false, false, false, false, false, false, false, false, true] == [1, 2]
#guard bitsOfByte 5 == [true, false, true, false, false, false, false, false]
#guard whole (bytesToBits (_root_.Fmt.pattern 3)) && !whole [true]
#guard (List.range 256).all fun n => byteOf (bitsOfByte (UInt8.ofNat n)) == UInt8.ofNat n

end Run
