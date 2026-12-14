import Fmt.FieldEFast

/-!
# FastField: zero-allocation pure-`UInt64` Goldilocks (`Fld.two`) arithmetic

`Fmt.Fld.mulEF` reduces from 17 to 3 modular reductions per `Ext3` multiply,
but still converts every `UInt64` coordinate via `.toNat` into arbitrary-precision
GMP `Nat`s. On `aarch64`, that makes one `Ext3` multiply take ~3,705 ns
(6x slower than hashing a 64-byte Merkle node with pure-Lean `blake2bF`).

Here we implement base-field and cubic-extension multiplication for the
Goldilocks field `Fld.two` (`p = 2^64 - 2^32 + 1`, `E = F[X] / (X^3 - 2)`)
using only unboxed `UInt64` operations, and prove exact equality to
`Fmt.Fld.mulE .two` for all `UInt64` triples (even unreduced inputs).
-/

namespace FastField

open Fmt

/-- The Goldilocks prime `p = 2^64 - 2^32 + 1`. -/
def P : UInt64 := 0xffffffff00000001

/-- `EPS = 2^32 - 1 = 2^64 - P`, so `2^64 ≡ EPS (mod P)` and `2^96 ≡ -1 (mod P)`. -/
def EPS : UInt64 := 0xffffffff

/-- Canonical reduction of a single `UInt64` modulo `P`. -/
@[inline] def red64 (x : UInt64) : UInt64 :=
  if x ≥ P then x - P else x

/-- Addition modulo `P` for canonical inputs `a < P`, `b < P`. -/
@[inline] def add64 (a b : UInt64) : UInt64 :=
  let s := a + b
  let s' := if s < a then s + EPS else s
  if s' ≥ P then s' - P else s'

/-- Doubling modulo `P` (multiplication by `c = 2` in `E = F[X]/(X^3 - 2)`). -/
@[inline] def dbl64 (a : UInt64) : UInt64 :=
  add64 a a

/-- Full 64×64 → 128-bit product `(hi, lo)` using 32-bit halves, purely in `UInt64`. -/
@[inline] def mul64x64 (a b : UInt64) : UInt64 × UInt64 :=
  let a0 := a &&& EPS
  let a1 := a >>> 32
  let b0 := b &&& EPS
  let b1 := b >>> 32
  let ll := a0 * b0
  let lh := a0 * b1
  let hl := a1 * b0
  let hh := a1 * b1
  let mid := (ll >>> 32) + (lh &&& EPS) + (hl &&& EPS)
  let lo := (ll &&& EPS) + (mid <<< 32)
  let hi := hh + (lh >>> 32) + (hl >>> 32) + (mid >>> 32)
  (hi, lo)

/-- Reduce a 128-bit integer `hi * 2^64 + lo` modulo `P` using
    `2^64 ≡ EPS (mod P)` and `2^96 ≡ -1 (mod P)`. -/
@[inline] def reduce128 (hi lo : UInt64) : UInt64 :=
  let hi_hi := hi >>> 32
  let hi_lo := hi &&& EPS
  let t0 := if lo ≥ hi_hi then lo - hi_hi else (lo - hi_hi) - EPS
  let prod := hi_lo * EPS
  add64 (red64 t0) prod

/-- Base-field multiplication modulo `P` for arbitrary `UInt64` inputs. -/
@[inline] def mul64 (a b : UInt64) : UInt64 :=
  let (hi, lo) := mul64x64 a b
  reduce128 hi lo

/-- Cubic extension multiplication in `E = F[X] / (X^3 - 2)`, purely in `UInt64`. -/
def mulEU64 (a b : Ext3) : Ext3 :=
  let c0 := add64 (mul64 a.1 b.1) (dbl64 (add64 (mul64 a.2.1 b.2.2) (mul64 a.2.2 b.2.1)))
  let c1 := add64 (add64 (mul64 a.1 b.2.1) (mul64 a.2.1 b.1)) (dbl64 (mul64 a.2.2 b.2.2))
  let c2 := add64 (add64 (mul64 a.1 b.2.2) (mul64 a.2.1 b.2.1)) (mul64 a.2.2 b.1)
  (c0, c1, c2)

/-! ### Correctness proofs -/

private theorem p_two_eq : Fld.two.p = P.toNat := by decide
private theorem c_two_eq : Fld.two.c = 2 := by decide
private theorem P_toNat : P.toNat = 18446744069414584321 := by decide
private theorem EPS_toNat : EPS.toNat = 4294967295 := by decide

private theorem uint64_eq_of_toNat {x y : UInt64} (h : x.toNat = y.toNat) : x = y := by
  cases x; cases y
  congr
  exact BitVec.eq_of_toNat_eq h

theorem red64_lt (x : UInt64) : (red64 x).toNat < P.toNat := by
  have hx := x.toNat_lt
  unfold red64
  split
  · rename_i hge
    rw [UInt64.toNat_sub_of_le _ _ (UInt64.le_iff_toNat_le.mp hge), P_toNat]
    have hge' := UInt64.le_iff_toNat_le.mp hge
    rw [P_toNat] at hge'
    omega
  · rename_i hlt
    have : ¬ (P.toNat ≤ x.toNat) := fun h => hlt (UInt64.le_iff_toNat_le.mpr h)
    omega

theorem red64_toNat (x : UInt64) : (red64 x).toNat = x.toNat % P.toNat := by
  have hx := x.toNat_lt
  unfold red64
  split
  · rename_i hge
    have hge' := UInt64.le_iff_toNat_le.mp hge
    rw [UInt64.toNat_sub_of_le _ _ hge', P_toNat]
    rw [P_toNat] at hge'
    omega
  · rename_i hlt
    have : ¬ (P.toNat ≤ x.toNat) := fun h => hlt (UInt64.le_iff_toNat_le.mpr h)
    rw [P_toNat] at this ⊢
    omega

theorem add64_lt {a b : UInt64} (ha : a.toNat < P.toNat) (hb : b.toNat < P.toNat) :
    (add64 a b).toNat < P.toNat := by
  rw [P_toNat] at ha hb ⊢
  unfold add64
  dsimp only
  by_cases h1 : a.toNat + b.toNat < 2 ^ 64
  · have hns : ¬ (a + b < a) := by
      rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_add]; omega
    simp only [hns, ↓reduceIte]
    split
    · rename_i hge
      have hge' := UInt64.le_iff_toNat_le.mp hge
      rw [UInt64.toNat_sub_of_le _ _ hge', UInt64.toNat_add, P_toNat]
      rw [UInt64.toNat_add, P_toNat] at hge'
      omega
    · rename_i hlt
      have : ¬ (P.toNat ≤ (a + b).toNat) := fun h => hlt (UInt64.le_iff_toNat_le.mpr h)
      rw [P_toNat] at this
      omega
  · have hs : a + b < a := by
      rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_add]; omega
    simp only [hs, ↓reduceIte]
    have hs' : (a + b + EPS).toNat < 18446744069414584321 := by
      rw [UInt64.toNat_add, UInt64.toNat_add, EPS_toNat]; omega
    have hnge : ¬ (a + b + EPS ≥ P) := by
      intro h; have := UInt64.le_iff_toNat_le.mp h; rw [P_toNat] at this; omega
    simp only [hnge, ↓reduceIte]
    exact hs'

theorem add64_toNat {a b : UInt64} (ha : a.toNat < P.toNat) (hb : b.toNat < P.toNat) :
    (add64 a b).toNat = (a.toNat + b.toNat) % P.toNat := by
  rw [P_toNat] at ha hb ⊢
  unfold add64
  dsimp only
  by_cases h1 : a.toNat + b.toNat < 2 ^ 64
  · have hns : ¬ (a + b < a) := by
      rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_add]; omega
    simp only [hns, ↓reduceIte]
    split
    · rename_i hge
      have hge' := UInt64.le_iff_toNat_le.mp hge
      rw [UInt64.toNat_sub_of_le _ _ hge', UInt64.toNat_add, P_toNat]
      rw [UInt64.toNat_add, P_toNat] at hge'
      omega
    · rename_i hlt
      have : ¬ (P.toNat ≤ (a + b).toNat) := fun h => hlt (UInt64.le_iff_toNat_le.mpr h)
      rw [UInt64.toNat_add, P_toNat] at this
      rw [UInt64.toNat_add]
      omega
  · have hs : a + b < a := by
      rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_add]; omega
    simp only [hs, ↓reduceIte]
    have hs' : (a + b + EPS).toNat < 18446744069414584321 := by
      rw [UInt64.toNat_add, UInt64.toNat_add, EPS_toNat]; omega
    have hnge : ¬ (a + b + EPS ≥ P) := by
      intro h; have := UInt64.le_iff_toNat_le.mp h; rw [P_toNat] at this; omega
    simp only [hnge, ↓reduceIte]
    rw [UInt64.toNat_add, UInt64.toNat_add, EPS_toNat]
    omega

theorem dbl64_lt {a : UInt64} (ha : a.toNat < P.toNat) : (dbl64 a).toNat < P.toNat :=
  add64_lt ha ha

theorem dbl64_toNat {a : UInt64} (ha : a.toNat < P.toNat) :
    (dbl64 a).toNat = (2 * a.toNat) % P.toNat := by
  unfold dbl64
  rw [add64_toNat ha ha]
  congr 1
  omega

private theorem and_eps_toNat (x : UInt64) : (x &&& EPS).toNat = x.toNat % 2 ^ 32 := by
  have h : (x &&& EPS).toBitVec = x.toBitVec &&& (0xffffffff : BitVec 64) := rfl
  simp only [UInt64.toNat, h, BitVec.toNat_and]
  have hmask : (0xffffffff : BitVec 64).toNat = 2 ^ 32 - 1 := by decide
  rw [hmask, Nat.and_two_pow_sub_one_eq_mod]

private theorem shr32_toNat (x : UInt64) : (x >>> 32).toNat = x.toNat / 2 ^ 32 := by
  simp [UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow]

private theorem mul_le_max32 {x y : Nat} (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    x * y ≤ 18446744065119617025 := by
  have h1 : x * y ≤ (2 ^ 32 - 1) * (2 ^ 32 - 1) := Nat.mul_le_mul (by omega) (by omega)
  have h2 : (2 ^ 32 - 1) * (2 ^ 32 - 1) = 18446744065119617025 := by decide
  omega

theorem mul64x64_toNat (a b : UInt64) :
    (mul64x64 a b).1.toNat * 2 ^ 64 + (mul64x64 a b).2.toNat = a.toNat * b.toNat := by
  unfold mul64x64
  dsimp only
  let a0 := a &&& EPS
  let a1 := a >>> 32
  let b0 := b &&& EPS
  let b1 := b >>> 32
  have ha0 : a0.toNat = a.toNat % 2 ^ 32 := and_eps_toNat a
  have ha1 : a1.toNat = a.toNat / 2 ^ 32 := shr32_toNat a
  have hb0 : b0.toNat = b.toNat % 2 ^ 32 := and_eps_toNat b
  have hb1 : b1.toNat = b.toNat / 2 ^ 32 := shr32_toNat b
  have ha0_lt : a0.toNat < 2 ^ 32 := by omega
  have ha1_lt : a1.toNat < 2 ^ 32 := by have := a.toNat_lt; omega
  have hb0_lt : b0.toNat < 2 ^ 32 := by omega
  have hb1_lt : b1.toNat < 2 ^ 32 := by have := b.toNat_lt; omega
  let ll := a0 * b0
  let lh := a0 * b1
  let hl := a1 * b0
  let hh := a1 * b1
  have hll_le : a0.toNat * b0.toNat ≤ 18446744065119617025 := mul_le_max32 ha0_lt hb0_lt
  have hlh_le : a0.toNat * b1.toNat ≤ 18446744065119617025 := mul_le_max32 ha0_lt hb1_lt
  have hhl_le : a1.toNat * b0.toNat ≤ 18446744065119617025 := mul_le_max32 ha1_lt hb0_lt
  have hhh_le : a1.toNat * b1.toNat ≤ 18446744065119617025 := mul_le_max32 ha1_lt hb1_lt
  have hll : ll.toNat = a0.toNat * b0.toNat := by
    change (a0 * b0).toNat = _; rw [UInt64.toNat_mul]; exact Nat.mod_eq_of_lt (by omega)
  have hlh : lh.toNat = a0.toNat * b1.toNat := by
    change (a0 * b1).toNat = _; rw [UInt64.toNat_mul]; exact Nat.mod_eq_of_lt (by omega)
  have hhl : hl.toNat = a1.toNat * b0.toNat := by
    change (a1 * b0).toNat = _; rw [UInt64.toNat_mul]; exact Nat.mod_eq_of_lt (by omega)
  have hhh : hh.toNat = a1.toNat * b1.toNat := by
    change (a1 * b1).toNat = _; rw [UInt64.toNat_mul]; exact Nat.mod_eq_of_lt (by omega)
  let mid := (ll >>> 32) + (lh &&& EPS) + (hl &&& EPS)
  have hmid : mid.toNat = ll.toNat / 2 ^ 32 + lh.toNat % 2 ^ 32 + hl.toNat % 2 ^ 32 := by
    have h1 := shr32_toNat ll
    have h2 := and_eps_toNat lh
    have h3 := and_eps_toNat hl
    change ((ll >>> 32) + (lh &&& EPS) + (hl &&& EPS)).toNat = _
    simp only [UInt64.toNat_add, h1, h2, h3]
    omega
  have hlo : ((ll &&& EPS) + (mid <<< 32)).toNat = ll.toNat % 2 ^ 32 + (mid.toNat % 2 ^ 32) * 2 ^ 32 := by
    have h1 := and_eps_toNat ll
    have h2 : (mid <<< 32).toNat = (mid.toNat % 2 ^ 32) * 2 ^ 32 := by
      simp only [UInt64.toNat_shiftLeft, Nat.shiftLeft_eq]
      have h32 : (32 : UInt64).toNat % 64 = 32 := by decide
      rw [h32]
      have h64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
      rw [h64, Nat.mul_mod_mul_right]
    rw [UInt64.toNat_add, h1, h2]
    omega
  have hhi : (hh + (lh >>> 32) + (hl >>> 32) + (mid >>> 32)).toNat =
      hh.toNat + lh.toNat / 2 ^ 32 + hl.toNat / 2 ^ 32 + mid.toNat / 2 ^ 32 := by
    have h1 := shr32_toNat lh
    have h2 := shr32_toNat hl
    have h3 := shr32_toNat mid
    simp only [UInt64.toNat_add, h1, h2, h3]
    omega
  change (hh + (lh >>> 32) + (hl >>> 32) + (mid >>> 32)).toNat * 2 ^ 64 +
    ((ll &&& EPS) + (mid <<< 32)).toNat = a.toNat * b.toNat
  rw [hhi, hlo]
  have ha_eq : a.toNat = a1.toNat * 2 ^ 32 + a0.toNat := by omega
  have hb_eq : b.toNat = b1.toNat * 2 ^ 32 + b0.toNat := by omega
  have hprod : a.toNat * b.toNat =
      hh.toNat * 2 ^ 64 + (lh.toNat + hl.toNat) * 2 ^ 32 + ll.toNat := by
    rw [ha_eq, hb_eq, hhh, hlh, hhl, hll]
    have h64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
    rw [h64]
    simp only [Nat.add_mul, Nat.mul_add, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
    omega
  rw [hprod]
  omega

theorem reduce128_lt (hi lo : UInt64) : (reduce128 hi lo).toNat < P.toNat := by
  unfold reduce128
  dsimp only
  have hprod : ((hi &&& EPS) * EPS).toNat < P.toNat := by
    have h1 := and_eps_toNat hi
    have hle : (hi.toNat % 2 ^ 32) * 4294967295 ≤ 18446744065119617025 := by
      have : hi.toNat % 2 ^ 32 < 2 ^ 32 := by omega
      have := mul_le_max32 this (by decide : 4294967295 < 2 ^ 32)
      exact this
    rw [UInt64.toNat_mul, h1, EPS_toNat, P_toNat, Nat.mod_eq_of_lt (by omega)]
    omega
  exact add64_lt (red64_lt _) hprod

theorem reduce128_toNat (hi lo : UInt64) :
    (reduce128 hi lo).toNat = (hi.toNat * 2 ^ 64 + lo.toNat) % P.toNat := by
  unfold reduce128
  dsimp only
  let hi_hi := hi >>> 32
  let hi_lo := hi &&& EPS
  have hhi_hi : hi_hi.toNat = hi.toNat / 2 ^ 32 := shr32_toNat hi
  have hhi_lo : hi_lo.toNat = hi.toNat % 2 ^ 32 := and_eps_toNat hi
  have hhi_lt : hi_hi.toNat < 2 ^ 32 := by have := hi.toNat_lt; omega
  have hprod_le : hi_lo.toNat * 4294967295 ≤ 18446744065119617025 :=
    mul_le_max32 (by omega) (by decide : 4294967295 < 2 ^ 32)
  have hprod : (hi_lo * EPS).toNat = hi_lo.toNat * 4294967295 := by
    rw [UInt64.toNat_mul, EPS_toNat]
    exact Nat.mod_eq_of_lt (by omega)
  have hprod_lt : (hi_lo * EPS).toNat < P.toNat := by
    rw [hprod, P_toNat]; omega
  let t0 := if lo ≥ hi_hi then lo - hi_hi else (lo - hi_hi) - EPS
  change (add64 (red64 t0) (hi_lo * EPS)).toNat = _
  rw [add64_toNat (red64_lt t0) hprod_lt, red64_toNat, Nat.mod_add_mod, hprod]
  have hhi_split : hi.toNat = hi_hi.toNat * 2 ^ 32 + hi_lo.toNat := by omega
  have ht0 : t0.toNat + hi_hi.toNat = lo.toNat ∨ t0.toNat + hi_hi.toNat = lo.toNat + P.toNat := by
    by_cases hge : lo ≥ hi_hi
    · left
      have ht0_eq : t0 = lo - hi_hi := if_pos hge
      rw [ht0_eq, UInt64.toNat_sub_of_le _ _ (UInt64.le_iff_toNat_le.mp hge)]
      have := UInt64.le_iff_toNat_le.mp hge
      omega
    · right
      have ht0_eq : t0 = (lo - hi_hi) - EPS := if_neg hge
      have hlt' : lo.toNat < hi_hi.toNat := by
        have : ¬ (hi_hi.toNat ≤ lo.toNat) := fun h => hge (UInt64.le_iff_toNat_le.mpr h)
        omega
      have hsub1 : (lo - hi_hi).toNat = 2 ^ 64 + lo.toNat - hi_hi.toNat := by
        rw [UInt64.toNat_sub]; omega
      have hsub2 : ((lo - hi_hi) - EPS).toNat = (lo - hi_hi).toNat - EPS.toNat := by
        apply UInt64.toNat_sub_of_le
        rw [UInt64.le_iff_toNat_le, hsub1, EPS_toNat]; omega
      rw [ht0_eq, hsub2, hsub1, EPS_toNat, P_toNat]
      omega
  have h96 : 2 ^ 32 * 2 ^ 64 + 1 = (2 ^ 32 + 1) * P.toNat := by rw [P_toNat]
  have h64 : 2 ^ 64 = P.toNat + 4294967295 := by rw [P_toNat]
  have hstep1 : hi_hi.toNat * (2 ^ 32 * 2 ^ 64) + hi_hi.toNat =
      hi_hi.toNat * ((2 ^ 32 + 1) * P.toNat) := by
    rw [← h96, Nat.mul_add, Nat.mul_one]
  have hstep2 : hi_lo.toNat * 2 ^ 64 = hi_lo.toNat * P.toNat + hi_lo.toNat * 4294967295 := by
    rw [h64, Nat.mul_add]
  have hstep3 : (hi_hi.toNat * (2 ^ 32 + 1) + hi_lo.toNat) * P.toNat =
      hi_hi.toNat * ((2 ^ 32 + 1) * P.toNat) + hi_lo.toNat * P.toNat := by
    rw [Nat.add_mul, Nat.mul_assoc]
  have hsplit : hi.toNat * 2 ^ 64 = hi_hi.toNat * (2 ^ 32 * 2 ^ 64) + hi_lo.toNat * 2 ^ 64 := by
    rw [hhi_split, Nat.add_mul, Nat.mul_assoc]
  rcases ht0 with ht | ht
  · have heq : hi.toNat * 2 ^ 64 + lo.toNat =
        (t0.toNat + hi_lo.toNat * 4294967295) + (hi_hi.toNat * (2 ^ 32 + 1) + hi_lo.toNat) * P.toNat := by
      rw [hsplit, ← ht, hstep2, hstep3, ← hstep1]
      ac_rfl
    rw [heq, Nat.add_mul_mod_self_right]
  · have heq : hi.toNat * 2 ^ 64 + lo.toNat + P.toNat =
        (t0.toNat + hi_lo.toNat * 4294967295) + (hi_hi.toNat * (2 ^ 32 + 1) + hi_lo.toNat) * P.toNat := by
      rw [hsplit, Nat.add_assoc, ← ht, hstep2, hstep3, ← hstep1]
      ac_rfl
    have hmod := congrArg (· % P.toNat) heq
    simp only [Nat.add_mod_right, Nat.add_mul_mod_self_right] at hmod
    exact hmod.symm

theorem mul64_lt (a b : UInt64) : (mul64 a b).toNat < P.toNat :=
  reduce128_lt _ _

theorem mul64_toNat (a b : UInt64) : (mul64 a b).toNat = (a.toNat * b.toNat) % P.toNat := by
  unfold mul64
  rw [reduce128_toNat, mul64x64_toNat]

/-- Main theorem: `mulEU64` equals `Fmt.Fld.mulE .two` for all `UInt64` triples. -/
theorem mulEU64_eq (a b : Ext3) : mulEU64 a b = Fld.mulE .two a b := by
  rw [← Fmt.mulEF_eq .two a b]
  unfold mulEU64 Fld.mulEF
  refine Prod.ext ?_ (Prod.ext ?_ ?_)
  · apply uint64_eq_of_toNat
    rw [Fld.toNat_red, p_two_eq, c_two_eq]
    rw [add64_toNat (mul64_lt _ _) (dbl64_lt (add64_lt (mul64_lt _ _) (mul64_lt _ _)))]
    rw [dbl64_toNat (add64_lt (mul64_lt _ _) (mul64_lt _ _))]
    rw [add64_toNat (mul64_lt _ _) (mul64_lt _ _)]
    simp only [mul64_toNat, Nat.add_mod, Nat.mul_mod, Nat.mod_mod]
  · apply uint64_eq_of_toNat
    rw [Fld.toNat_red, p_two_eq, c_two_eq]
    rw [add64_toNat (add64_lt (mul64_lt _ _) (mul64_lt _ _)) (dbl64_lt (mul64_lt _ _))]
    rw [add64_toNat (mul64_lt _ _) (mul64_lt _ _), dbl64_toNat (mul64_lt _ _)]
    simp only [mul64_toNat, Nat.add_mod, Nat.mul_mod, Nat.mod_mod]
  · apply uint64_eq_of_toNat
    rw [Fld.toNat_red, p_two_eq]
    rw [add64_toNat (add64_lt (mul64_lt _ _) (mul64_lt _ _)) (mul64_lt _ _)]
    rw [add64_toNat (mul64_lt _ _) (mul64_lt _ _)]
    simp only [mul64_toNat, Nat.add_mod, Nat.mul_mod, Nat.mod_mod]

#print axioms mulEU64_eq

end FastField
