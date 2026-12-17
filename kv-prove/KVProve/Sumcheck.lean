import KVProve.Crypto

/-!
# Multilinear Sumcheck over Goldilocks Extension Field `OnBytes.E` (`KVProve/Sumcheck.lean`)

Implements the degree-2 multilinear sumcheck protocol for
`∑_{x ∈ {0,1}^v} A(x) · B(x)` over `OnBytes.E = F[X] / (X^3 - 2)` with zero Mathlib:
- **Round 1 (Verifier Spec):** `RoundPoly` (`c0, c1, c2 : OnBytes.E`, `eval`), `SumcheckProof`,
  and `verifySumcheck`.
- **Round 2 (Prover & Completeness Proof):** linear-time bookkeeping prover `proveSumcheck` and
  machine-checked theorem **`sumcheck_complete`** (zero `sorry`, standard axioms only):
  for any `a b : Array OnBytes.E` of length `2 ^ v`, `verifySumcheck` accepts `proveSumcheck`
  and returns `(r, mulE (evalMLE a r) (evalMLE b r), tr')`.
-/

namespace KVProve

open OnBytes

/-! ## 1. Round 1 — Proof Types & Verifier Specification -/

/-- Univariate degree-2 round polynomial `g(X) = c0 + c1·X + c2·X²` over `OnBytes.E`. -/
structure RoundPoly where
  c0 : E
  c1 : E
  c2 : E
  deriving Repr, DecidableEq, Inhabited

/-- Evaluate `g(x) = c0 + x · (c1 + x · c2)` using Horner's rule. -/
def RoundPoly.eval (p : RoundPoly) (x : E) : E :=
  addE p.c0 (mulE x (addE p.c1 (mulE x p.c2)))

/-- Pointwise sum of two degree-2 round polynomials. -/
def RoundPoly.add (p q : RoundPoly) : RoundPoly :=
  { c0 := addE p.c0 q.c0
    c1 := addE p.c1 q.c1
    c2 := addE p.c2 q.c2 }

/-- Zero degree-2 round polynomial. -/
def RoundPoly.zero : RoundPoly :=
  { c0 := zeroE, c1 := zeroE, c2 := zeroE }

/-- Complete multilinear sumcheck proof (one degree-2 `RoundPoly` per variable). -/
structure SumcheckProof where
  rounds : Array RoundPoly
  deriving Repr, DecidableEq, Inhabited

/-- Absorb a round polynomial into the Fiat–Shamir transcript and squeeze the round challenge `r`. -/
def sumcheckRoundChallenge (tr : Transcript) (poly : RoundPoly) : E × Transcript :=
  let tr1 := tr.absorbE "sc.c0" poly.c0
  let tr2 := tr1.absorbE "sc.c1" poly.c1
  let tr3 := tr2.absorbE "sc.c2" poly.c2
  tr3.challengeE "sc.r"

/-- Verifier inner loop checking `g(0) + g(1) == claim` at each round and folding `claim := g(r)`. -/
def verifySumcheckLoop (tr : Transcript) (claim : E) :
    List RoundPoly → Array E → Option (Array E × E × Transcript)
  | [], rsAcc => some (rsAcc, claim, tr)
  | poly :: rest, rsAcc =>
    if addE (poly.eval zeroE) (poly.eval oneE) == claim then
      let (r, tr') := sumcheckRoundChallenge tr poly
      verifySumcheckLoop tr' (poly.eval r) rest (rsAcc.push r)
    else
      none

/-- **Round 1 Verifier:** Verify a `numVars`-round degree-2 sumcheck proof for `claimedSum`.
    Returns `some (r, finalClaim, tr')` on accept, where `r : Array E` is the vector of
    Fiat–Shamir challenges and `finalClaim` is the reduced evaluation claim `A(r) · B(r)`. -/
def verifySumcheck (tr : Transcript) (numVars : Nat) (claimedSum : E)
    (proof : SumcheckProof) : Option (Array E × E × Transcript) :=
  if proof.rounds.size == numVars then
    verifySumcheckLoop tr claimedSum proof.rounds.toList #[]
  else
    none

/-! ## 2. Round 2 — Linear-Time Bookkeeping Prover -/

/-- Single-pair degree-2 polynomial `(a0 + (a1 - a0)·X) · (b0 + (b1 - b0)·X)`. -/
def pairRoundPoly (a0 a1 b0 b1 : E) : RoundPoly :=
  let da := subE a1 a0
  let db := subE b1 b0
  { c0 := mulE a0 b0
    c1 := addE (mulE a0 db) (mulE da b0)
    c2 := mulE da db }

/-- Sum `pairRoundPoly` over `j = 0 .. k - 1`. -/
def sumPairPolys (a b : Array E) : Nat → RoundPoly
  | 0 => RoundPoly.zero
  | k + 1 =>
    RoundPoly.add (sumPairPolys a b k)
      (pairRoundPoly (a.getD (2 * k) zeroE) (a.getD (2 * k + 1) zeroE)
                     (b.getD (2 * k) zeroE) (b.getD (2 * k + 1) zeroE))

/-- Compute the current round's degree-2 polynomial `g(X) = ∑_j A_j(X) · B_j(X)`. -/
def sumcheckRoundPoly (a b : Array E) : RoundPoly :=
  sumPairPolys a b (a.size / 2)

/-- Prover inner loop running `v` rounds of linear-time bookkeeping (non-reversing for clean proofs). -/
def proveSumcheckRec : Nat → Transcript → Array E → Array E →
    (List RoundPoly × List E × E × Transcript)
  | 0, tr, a, b =>
    ([], [], mulE (a.getD 0 zeroE) (b.getD 0 zeroE), tr)
  | v + 1, tr, a, b =>
    let poly := sumcheckRoundPoly a b
    let (r, tr') := sumcheckRoundChallenge tr poly
    let a' := foldLayerE a r
    let b' := foldLayerE b r
    let (restPolys, restRs, finalVal, trFinal) := proveSumcheckRec v tr' a' b'
    (poly :: restPolys, r :: restRs, finalVal, trFinal)

/-- **Round 2 Prover:** Generate a degree-2 multilinear sumcheck proof for
    `∑_{x ∈ {0,1}^v} a[x] · b[x]` where `a.size = b.size = 2 ^ v`.
    Returns `(proof, r, finalVal, tr')` with `finalVal = mulE (evalMLE a r) (evalMLE b r)`. -/
def proveSumcheck (tr : Transcript) (a b : Array E) :
    SumcheckProof × Array E × E × Transcript :=
  let numVars := Nat.log2 a.size
  let (polys, rs, finalVal, tr') := proveSumcheckRec numVars tr a b
  ({ rounds := polys.toArray }, rs.toArray, finalVal, tr')

/-! ## 3. Mathlib-Free Goldilocks `F` and `E` Ring Algebra -/

private theorem toNat_pW : pW.toNat = 18446744069414584321 := rfl
private theorem toNat_epsW : epsW.toNat = 4294967295 := rfl

theorem toNat_normF (a : UInt64) : (normF a).toNat = a.toNat % 18446744069414584321 := by
  have ha := a.toNat_lt
  unfold normF
  by_cases h : a < pW
  · rw [if_pos h]
    rw [UInt64.lt_iff_toNat_lt, toNat_pW] at h
    omega
  · rw [if_neg h, UInt64.toNat_sub, toNat_pW]
    rw [UInt64.lt_iff_toNat_lt, toNat_pW] at h
    omega

theorem toNat_addF (a b : UInt64) :
    (addF a b).toNat = (a.toNat + b.toNat) % 18446744069414584321 := by
  have hx := toNat_normF a
  have hy := toNat_normF b
  unfold addF
  by_cases h : normF a < pW - normF b
  · simp only [if_pos h]
    rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_sub, toNat_pW] at h
    rw [UInt64.toNat_add]
    omega
  · simp only [if_neg h]
    rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_sub, toNat_pW] at h
    rw [UInt64.toNat_sub, UInt64.toNat_sub, toNat_pW]
    omega

private theorem toNat_subF (a b : UInt64) :
    (subF a b).toNat =
      (a.toNat + (18446744069414584321 - b.toNat % 18446744069414584321)) % 18446744069414584321 := by
  have hx := toNat_normF a
  have hy := toNat_normF b
  unfold subF
  by_cases h : normF a < normF b
  · simp only [if_pos h]
    rw [UInt64.lt_iff_toNat_lt] at h
    rw [UInt64.toNat_add, UInt64.toNat_sub, toNat_pW]
    omega
  · simp only [if_neg h]
    rw [UInt64.lt_iff_toNat_lt] at h
    rw [UInt64.toNat_sub]
    omega

private theorem toNat_lowHalf (a : UInt64) : (a &&& epsW).toNat = a.toNat % 4294967296 := by
  rw [UInt64.toNat_and, toNat_epsW]
  exact Nat.and_two_pow_sub_one_eq_mod a.toNat 32

private theorem toNat_highHalf (a : UInt64) : (a >>> 32).toNat = a.toNat / 4294967296 := by
  rw [UInt64.toNat_shiftRight]
  exact Nat.shiftRight_eq_div_pow a.toNat 32

private theorem toNat_shiftUp (a : UInt64) :
    (a <<< 32).toNat = a.toNat * 4294967296 % 18446744073709551616 := by
  have h : (32 : UInt64).toNat % 64 = 32 := by decide
  have h32 : (2 : Nat) ^ 32 = 4294967296 := by decide
  have h64 : (2 : Nat) ^ 64 = 18446744073709551616 := by decide
  rw [UInt64.toNat_shiftLeft, h, Nat.shiftLeft_eq, h32, h64]

private theorem mul_halves (a0 a1 b0 b1 : Nat) :
    (a1 * 4294967296 + a0) * (b1 * 4294967296 + b0) =
      a1 * b1 * 18446744073709551616 + (a0 * b1 + a1 * b0) * 4294967296 + a0 * b0 := by
  have h429 : 4294967296 * 4294967296 = 18446744073709551616 := by decide
  rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
  have h2 : a1 * 4294967296 * (b1 * 4294967296) = a1 * b1 * 18446744073709551616 := by
    calc a1 * 4294967296 * (b1 * 4294967296)
        = a1 * (4294967296 * b1) * 4294967296 := by simp only [Nat.mul_assoc]
      _ = a1 * (b1 * 4294967296) * 4294967296 := by rw [Nat.mul_comm 4294967296 b1]
      _ = a1 * b1 * (4294967296 * 4294967296) := by simp only [Nat.mul_assoc]
      _ = a1 * b1 * 18446744073709551616 := by rw [h429]
  have h3 : a1 * 4294967296 * b0 = a1 * b0 * 4294967296 := by
    calc a1 * 4294967296 * b0
        = a1 * (4294967296 * b0) := Nat.mul_assoc _ _ _
      _ = a1 * (b0 * 4294967296) := by rw [Nat.mul_comm 4294967296 b0]
      _ = a1 * b0 * 4294967296 := (Nat.mul_assoc _ _ _).symm
  have h4 : a0 * (b1 * 4294967296) = a0 * b1 * 4294967296 := (Nat.mul_assoc _ _ _).symm
  rw [h2, h3, h4, Nat.add_mul]
  ac_rfl

private theorem half_mul_le {x y : Nat} (hx : x < 4294967296) (hy : y < 4294967296) :
    x * y ≤ 18446744065119617025 :=
  Nat.mul_le_mul (Nat.le_of_lt_succ hx) (Nat.le_of_lt_succ hy)

private theorem mulHi_carries (p00 p01 p10 p11 : Nat) (h00 : p00 ≤ 18446744065119617025)
    (h01 : p01 ≤ 18446744065119617025) (h10 : p10 ≤ 18446744065119617025)
    (h11 : p11 ≤ 18446744065119617025) :
    ((p11 % 18446744073709551616 +
        (p01 % 18446744073709551616 + p00 % 18446744073709551616 / 4294967296) %
          18446744073709551616 / 4294967296) % 18446744073709551616 +
      (p10 % 18446744073709551616 +
        (p01 % 18446744073709551616 + p00 % 18446744073709551616 / 4294967296) %
          18446744073709551616 % 4294967296) % 18446744073709551616 / 4294967296) %
      18446744073709551616 =
    (p11 * 18446744073709551616 + (p01 + p10) * 4294967296 + p00) / 18446744073709551616 := by
  omega

private theorem mulHi_spec (a b : UInt64) :
    (mulHi a b).toNat = a.toNat * b.toNat / 18446744073709551616 := by
  have ea : a.toNat = a.toNat / 4294967296 * 4294967296 + a.toNat % 4294967296 := by omega
  have eb : b.toNat = b.toNat / 4294967296 * 4294967296 + b.toNat % 4294967296 := by omega
  have ha := a.toNat_lt
  have hb := b.toNat_lt
  have la : a.toNat % 4294967296 < 4294967296 := by omega
  have lb : b.toNat % 4294967296 < 4294967296 := by omega
  have ua : a.toNat / 4294967296 < 4294967296 := by omega
  have ub : b.toNat / 4294967296 < 4294967296 := by omega
  have e : a.toNat * b.toNat =
      a.toNat / 4294967296 * (b.toNat / 4294967296) * 18446744073709551616 +
      (a.toNat % 4294967296 * (b.toNat / 4294967296) +
        a.toNat / 4294967296 * (b.toNat % 4294967296)) * 4294967296 +
      a.toNat % 4294967296 * (b.toNat % 4294967296) := by
    rw [← mul_halves, ← ea, ← eb]
  rw [e]
  unfold mulHi
  simp only [UInt64.toNat_add, UInt64.toNat_mul, toNat_lowHalf, toNat_highHalf]
  exact mulHi_carries _ _ _ _ (half_mul_le la lb) (half_mul_le la ub) (half_mul_le ua lb)
    (half_mul_le ua ub)

private theorem subMend_spec (a b : UInt64) (hb : b.toNat < 4294967296) :
    ((subMend a b).toNat + b.toNat) % 18446744069414584321 = a.toNat % 18446744069414584321 := by
  have ha := a.toNat_lt
  unfold subMend
  by_cases h : a < b
  · rw [if_pos h, UInt64.toNat_sub, UInt64.toNat_sub, toNat_epsW]
    rw [UInt64.lt_iff_toNat_lt] at h
    omega
  · rw [if_neg h, UInt64.toNat_sub]
    rw [UInt64.lt_iff_toNat_lt] at h
    omega

private theorem addMend_spec (a b : UInt64) (hb : b.toNat ≤ 18446744065119617025) :
    (addMend a b).toNat % 18446744069414584321 = (a.toNat + b.toNat) % 18446744069414584321 := by
  have ha := a.toNat_lt
  unfold addMend
  by_cases h : a + b < b
  · rw [if_pos h, UInt64.toNat_add, UInt64.toNat_add, toNat_epsW]
    rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_add] at h
    omega
  · rw [if_neg h, UInt64.toNat_add]
    rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_add] at h
    omega

private theorem reduceWide_nat (hi lo t r : Nat)
    (ht : (t + hi / 4294967296) % 18446744069414584321 = lo % 18446744069414584321)
    (hr : r % 18446744069414584321 =
      (t + (hi % 4294967296 * 4294967296 - hi % 4294967296)) % 18446744069414584321) :
    r % 18446744069414584321 = (hi * 18446744073709551616 + lo) % 18446744069414584321 := by
  omega

private theorem toNat_reduceWide (hi lo : UInt64) :
    (reduceWide hi lo).toNat =
      (hi.toNat * 18446744073709551616 + lo.toNat) % 18446744069414584321 := by
  have h1 := hi.toNat_lt
  have hh : (hi >>> 32).toNat < 4294967296 := by rw [toNat_highHalf]; omega
  have em : (((hi &&& epsW) <<< 32) - (hi &&& epsW)).toNat =
      hi.toNat % 4294967296 * 4294967296 - hi.toNat % 4294967296 := by
    rw [UInt64.toNat_sub, toNat_shiftUp, toNat_lowHalf]
    omega
  have hm : (((hi &&& epsW) <<< 32) - (hi &&& epsW)).toNat ≤ 18446744065119617025 := by
    rw [em]
    omega
  have ht := subMend_spec lo (hi >>> 32) hh
  have hr := addMend_spec (subMend lo (hi >>> 32)) _ hm
  rw [toNat_highHalf] at ht
  rw [em] at hr
  unfold reduceWide
  rw [toNat_normF]
  exact reduceWide_nat _ _ _ _ ht hr

private theorem toNat_mulF (a b : UInt64) :
    (mulF a b).toNat = a.toNat * b.toNat % 18446744069414584321 := by
  unfold mulF
  rw [toNat_reduceWide, mulHi_spec, UInt64.toNat_mul]
  congr 1
  omega

private theorem toNat_twiceF (a : UInt64) :
    (twiceF a).toNat = (2 * a.toNat) % 18446744069414584321 := by
  unfold twiceF
  rw [toNat_addF]
  congr 1
  omega

/-! ### Base-Field `F` Ring Laws -/

private theorem addF_comm (a b : F) : addF a b = addF b a := by
  apply UInt64.toNat_inj.1
  rw [toNat_addF, toNat_addF, Nat.add_comm]

private theorem addF_assoc (a b c : F) : addF (addF a b) c = addF a (addF b c) := by
  apply UInt64.toNat_inj.1
  simp only [toNat_addF, Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]

private theorem addF_zero_left (a : F) : addF 0 a = normF a := by
  apply UInt64.toNat_inj.1
  rw [toNat_addF, toNat_normF]
  have h0 : (0 : UInt64).toNat = 0 := rfl
  simp [h0]

private theorem addF_zero_right (a : F) : addF a 0 = normF a := by
  rw [addF_comm, addF_zero_left]

private theorem normF_addF (a b : F) : normF (addF a b) = addF a b := by
  apply UInt64.toNat_inj.1
  rw [toNat_normF, toNat_addF, Nat.mod_mod]

private theorem normF_mulF (a b : F) : normF (mulF a b) = mulF a b := by
  apply UInt64.toNat_inj.1
  rw [toNat_normF, toNat_mulF, Nat.mod_mod]

private theorem addF_normF_left (a b : F) : addF (normF a) b = addF a b := by
  apply UInt64.toNat_inj.1
  simp only [toNat_addF, toNat_normF, Nat.mod_add_mod]

private theorem addF_normF_right (a b : F) : addF a (normF b) = addF a b := by
  rw [addF_comm, addF_normF_left, addF_comm]

private theorem mulF_normF_left (a b : F) : mulF (normF a) b = mulF a b := by
  apply UInt64.toNat_inj.1
  simp only [toNat_mulF, toNat_normF, Nat.mod_mul_mod]

private theorem mulF_normF_right (a b : F) : mulF a (normF b) = mulF a b := by
  apply UInt64.toNat_inj.1
  simp only [toNat_mulF, toNat_normF, Nat.mul_mod_mod]

private theorem mulF_comm (a b : F) : mulF a b = mulF b a := by
  apply UInt64.toNat_inj.1
  rw [toNat_mulF, toNat_mulF, Nat.mul_comm]

private theorem mulF_assoc (a b c : F) : mulF (mulF a b) c = mulF a (mulF b c) := by
  apply UInt64.toNat_inj.1
  simp only [toNat_mulF, Nat.mod_mul_mod, Nat.mul_mod_mod, Nat.mul_assoc]

private theorem mulF_zero_left (a : F) : mulF 0 a = 0 := by
  apply UInt64.toNat_inj.1
  rw [toNat_mulF]
  have h0 : (0 : UInt64).toNat = 0 := rfl
  simp [h0]

private theorem mulF_zero_right (a : F) : mulF a 0 = 0 := by
  rw [mulF_comm, mulF_zero_left]

private theorem mulF_one_left (a : F) : mulF 1 a = normF a := by
  apply UInt64.toNat_inj.1
  rw [toNat_mulF, toNat_normF]
  have h1 : (1 : UInt64).toNat = 1 := rfl
  simp [h1]

private theorem mulF_one_right (a : F) : mulF a 1 = normF a := by
  rw [mulF_comm, mulF_one_left]

private theorem mulF_addF_left (a b c : F) : mulF a (addF b c) = addF (mulF a b) (mulF a c) := by
  apply UInt64.toNat_inj.1
  simp only [toNat_mulF, toNat_addF]
  rw [Nat.mul_mod_mod, Nat.mul_add, Nat.add_mod_mod, Nat.mod_add_mod]

private theorem mulF_addF_right (a b c : F) : mulF (addF a b) c = addF (mulF a c) (mulF b c) := by
  rw [mulF_comm, mulF_addF_left, mulF_comm c a, mulF_comm c b]

private theorem addF_subF (a b : F) : addF a (subF b a) = normF b := by
  apply UInt64.toNat_inj.1
  rw [toNat_addF, toNat_subF, toNat_normF]
  have h1 : (a.toNat + (b.toNat + (18446744069414584321 - a.toNat % 18446744069414584321)) %
      18446744069414584321) % 18446744069414584321 =
      (a.toNat + (b.toNat + (18446744069414584321 - a.toNat % 18446744069414584321))) %
      18446744069414584321 := Nat.add_mod_mod _ _ _
  rw [h1]
  omega

/-! ### Extension-Field `E` Ring Laws -/

def normE_canon (x : E) : E :=
  E.mk3 (normF x.c0) (normF x.c1) (normF x.c2)

theorem addE_comm (a b : E) : addE a b = addE b a := by
  unfold addE
  apply E.ext3
  · simp only [E.c0_mk3]; exact addF_comm _ _
  · simp only [E.c1_mk3]; exact addF_comm _ _
  · simp only [E.c2_mk3]; exact addF_comm _ _

theorem addE_assoc (a b c : E) : addE (addE a b) c = addE a (addE b c) := by
  unfold addE
  apply E.ext3
  · simp only [E.c0_mk3]; exact addF_assoc _ _ _
  · simp only [E.c1_mk3]; exact addF_assoc _ _ _
  · simp only [E.c2_mk3]; exact addF_assoc _ _ _

theorem addE_zero_left (a : E) : addE zeroE a = normE_canon a := by
  unfold addE zeroE normE_canon
  apply E.ext3
  · simp only [E.c0_mk3]; exact addF_zero_left _
  · simp only [E.c1_mk3]; exact addF_zero_left _
  · simp only [E.c2_mk3]; exact addF_zero_left _

theorem addE_zero_right (a : E) : addE a zeroE = normE_canon a := by
  rw [addE_comm, addE_zero_left]

theorem normE_zeroE : normE_canon zeroE = zeroE := rfl

theorem normE_addE (a b : E) : normE_canon (addE a b) = addE a b := by
  unfold normE_canon addE
  apply E.ext3
  · simp only [E.c0_mk3]; exact normF_addF _ _
  · simp only [E.c1_mk3]; exact normF_addF _ _
  · simp only [E.c2_mk3]; exact normF_addF _ _

theorem normE_mulE (a b : E) : normE_canon (mulE a b) = mulE a b := by
  unfold normE_canon mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2
  apply E.ext3
  · simp only [E.c0_mk3]; exact normF_addF _ _
  · simp only [E.c1_mk3]; exact normF_addF _ _
  · simp only [E.c2_mk3]; exact normF_addF _ _

theorem addE_normE_left (a b : E) : addE (normE_canon a) b = addE a b := by
  unfold normE_canon addE
  apply E.ext3
  · simp only [E.c0_mk3]; exact addF_normF_left _ _
  · simp only [E.c1_mk3]; exact addF_normF_left _ _
  · simp only [E.c2_mk3]; exact addF_normF_left _ _

theorem addE_normE_right (a b : E) : addE a (normE_canon b) = addE a b := by
  rw [addE_comm, addE_normE_left, addE_comm]

private theorem mulE_normE_left (a b : E) : mulE (normE_canon a) b = mulE a b := by
  unfold normE_canon mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2
  simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_normF_left]

private theorem mulE_normE_right (a b : E) : mulE a (normE_canon b) = mulE a b := by
  unfold normE_canon mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2
  simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_normF_right]

theorem mulE_zero_left (a : E) : mulE zeroE a = zeroE := by
  unfold mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2 zeroE twiceF
  simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_zero_left]
  rfl

theorem mulE_zero_right (a : E) : mulE a zeroE = zeroE := by
  unfold mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2 zeroE twiceF
  simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_zero_right]
  rfl

theorem mulE_one_left (a : E) : mulE oneE a = normE_canon a := by
  unfold mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2 oneE twiceF normE_canon
  simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_one_left, mulF_zero_left]
  have h0 : addF (0 : F) 0 = 0 := rfl
  simp only [h0, addF_zero_right]
  apply E.ext3
  · simp only [E.c0_mk3]; apply UInt64.toNat_inj.1; simp [toNat_normF]
  · simp only [E.c1_mk3]; apply UInt64.toNat_inj.1; simp [toNat_normF]
  · simp only [E.c2_mk3]; apply UInt64.toNat_inj.1; simp [toNat_normF]

private theorem mulE_comm (a b : E) : mulE a b = mulE b a := by
  unfold mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2
  apply E.ext3
  · simp only [E.c0_mk3, mulF_comm]
    rw [addF_comm (mulF a.c1 b.c2) (mulF b.c1 a.c2)]
  · simp only [E.c1_mk3, mulF_comm]
    rw [addF_comm (mulF a.c0 b.c1) (mulF b.c0 a.c1)]
  · simp only [E.c2_mk3, mulF_comm]
    apply UInt64.toNat_inj.1
    simp only [toNat_addF, Nat.mod_add_mod]
    apply congrArg (· % 18446744069414584321)
    omega

private theorem addF_four (w x y z : F) :
    addF (addF w x) (addF y z) = addF (addF w y) (addF x z) := by
  apply UInt64.toNat_inj.1
  simp only [toNat_addF, Nat.mod_add_mod, Nat.add_mod_mod]
  congr 1
  omega

private theorem twiceF_addF (a b : F) : twiceF (addF a b) = addF (twiceF a) (twiceF b) := by
  unfold twiceF
  exact addF_four a b a b

private theorem mulE_addE_left (a b c : E) :
    mulE a (addE b c) = addE (mulE a b) (mulE a c) := by
  unfold mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2 addE
  apply E.ext3
  · simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_addF_left]
    rw [addF_four, twiceF_addF, addF_four]
  · simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_addF_left]
    rw [addF_four, twiceF_addF, addF_four]
  · simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_addF_left]
    rw [addF_four (mulF a.c0 b.c2) (mulF a.c0 c.c2) (mulF a.c1 b.c1) (mulF a.c1 c.c1), addF_four]

theorem mulE_addE_right (a b c : E) :
    mulE (addE a b) c = addE (mulE a c) (mulE b c) := by
  rw [mulE_comm, mulE_addE_left, mulE_comm c a, mulE_comm c b]

private theorem mod_add_congr {a b a' b' m : Nat}
    (ha : a % m = a' % m) (hb : b % m = b' % m) : (a + b) % m = (a' + b') % m := by
  rw [Nat.add_mod, ha, hb, ← Nat.add_mod]

private theorem mod_mul_congr {a b a' b' m : Nat}
    (ha : a % m = a' % m) (hb : b % m = b' % m) : (a * b) % m = (a' * b') % m := by
  rw [Nat.mul_mod, ha, hb, ← Nat.mul_mod]

private theorem toNat_mulW0 (a0 a1 a2 b0 b1 b2 : F) :
    (mulW0 a0 a1 a2 b0 b1 b2).toNat =
      (a0.toNat * b0.toNat + 2 * (a1.toNat * b2.toNat + a2.toNat * b1.toNat)) %
        18446744069414584321 := by
  unfold mulW0
  simp only [toNat_addF, toNat_mulF, toNat_twiceF]
  exact mod_add_congr (Nat.mod_mod _ _)
    ((Nat.mod_mod _ _).trans
      (mod_mul_congr rfl
        ((Nat.mod_mod _ _).trans (mod_add_congr (Nat.mod_mod _ _) (Nat.mod_mod _ _)))))

private theorem toNat_mulW1 (a0 a1 a2 b0 b1 b2 : F) :
    (mulW1 a0 a1 a2 b0 b1 b2).toNat =
      (a0.toNat * b1.toNat + a1.toNat * b0.toNat + 2 * (a2.toNat * b2.toNat)) %
        18446744069414584321 := by
  unfold mulW1
  simp only [toNat_addF, toNat_mulF, toNat_twiceF]
  exact mod_add_congr
    ((Nat.mod_mod _ _).trans (mod_add_congr (Nat.mod_mod _ _) (Nat.mod_mod _ _)))
    ((Nat.mod_mod _ _).trans (mod_mul_congr rfl (Nat.mod_mod _ _)))

private theorem toNat_mulW2 (a0 a1 a2 b0 b1 b2 : F) :
    (mulW2 a0 a1 a2 b0 b1 b2).toNat =
      (a0.toNat * b2.toNat + a1.toNat * b1.toNat + a2.toNat * b0.toNat) %
        18446744069414584321 := by
  unfold mulW2
  simp only [toNat_addF, toNat_mulF]
  exact mod_add_congr
    ((Nat.mod_mod _ _).trans (mod_add_congr (Nat.mod_mod _ _) (Nat.mod_mod _ _)))
    (Nat.mod_mod _ _)

private theorem mulE_assoc (a b c : E) : mulE (mulE a b) c = mulE a (mulE b c) := by
  apply E.ext3
  · apply UInt64.toNat_inj.1
    simp only [mulE, mulE0, mulE1, mulE2, E.c0_mk3, E.c1_mk3, E.c2_mk3,
      toNat_mulW0, toNat_mulW1, toNat_mulW2]
    have hModL :
        ((a.c0.toNat * b.c0.toNat + 2 * (a.c1.toNat * b.c2.toNat + a.c2.toNat * b.c1.toNat)) %
          18446744069414584321 * c.c0.toNat +
        2 * ((a.c0.toNat * b.c1.toNat + a.c1.toNat * b.c0.toNat + 2 * (a.c2.toNat * b.c2.toNat)) %
          18446744069414584321 * c.c2.toNat +
             (a.c0.toNat * b.c2.toNat + a.c1.toNat * b.c1.toNat + a.c2.toNat * b.c0.toNat) %
          18446744069414584321 * c.c1.toNat)) % 18446744069414584321 =
        ((a.c0.toNat * b.c0.toNat + 2 * (a.c1.toNat * b.c2.toNat + a.c2.toNat * b.c1.toNat)) * c.c0.toNat +
         2 * ((a.c0.toNat * b.c1.toNat + a.c1.toNat * b.c0.toNat + 2 * (a.c2.toNat * b.c2.toNat)) * c.c2.toNat +
              (a.c0.toNat * b.c2.toNat + a.c1.toNat * b.c1.toNat + a.c2.toNat * b.c0.toNat) * c.c1.toNat)) %
          18446744069414584321 :=
      mod_add_congr (mod_mul_congr (Nat.mod_mod _ _) rfl)
        (mod_mul_congr rfl (mod_add_congr (mod_mul_congr (Nat.mod_mod _ _) rfl)
                                          (mod_mul_congr (Nat.mod_mod _ _) rfl)))
    have hModR :
        (a.c0.toNat * ((b.c0.toNat * c.c0.toNat + 2 * (b.c1.toNat * c.c2.toNat + b.c2.toNat * c.c1.toNat)) %
          18446744069414584321) +
        2 * (a.c1.toNat * ((b.c0.toNat * c.c2.toNat + b.c1.toNat * c.c1.toNat + b.c2.toNat * c.c0.toNat) %
          18446744069414584321) +
             a.c2.toNat * ((b.c0.toNat * c.c1.toNat + b.c1.toNat * c.c0.toNat + 2 * (b.c2.toNat * c.c2.toNat)) %
          18446744069414584321))) % 18446744069414584321 =
        (a.c0.toNat * (b.c0.toNat * c.c0.toNat + 2 * (b.c1.toNat * c.c2.toNat + b.c2.toNat * c.c1.toNat)) +
         2 * (a.c1.toNat * (b.c0.toNat * c.c2.toNat + b.c1.toNat * c.c1.toNat + b.c2.toNat * c.c0.toNat) +
              a.c2.toNat * (b.c0.toNat * c.c1.toNat + b.c1.toNat * c.c0.toNat + 2 * (b.c2.toNat * c.c2.toNat)))) %
          18446744069414584321 :=
      mod_add_congr (mod_mul_congr rfl (Nat.mod_mod _ _))
        (mod_mul_congr rfl (mod_add_congr (mod_mul_congr rfl (Nat.mod_mod _ _))
                                          (mod_mul_congr rfl (Nat.mod_mod _ _))))
    rw [hModL, hModR]
    congr 1
    simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
    have h2 : ∀ x y z : Nat, 2 * (x * (y * z)) = x * (2 * (y * z)) := fun x y z =>
      (Nat.mul_left_comm x 2 (y * z)).symm
    have h4 : ∀ x y : Nat, 2 * (2 * (x * y)) = 4 * (x * y) := fun x y => by omega
    simp only [h2, h4]
    omega
  · apply UInt64.toNat_inj.1
    simp only [mulE, mulE0, mulE1, mulE2, E.c0_mk3, E.c1_mk3, E.c2_mk3,
      toNat_mulW0, toNat_mulW1, toNat_mulW2]
    have hModL :
        ((a.c0.toNat * b.c0.toNat + 2 * (a.c1.toNat * b.c2.toNat + a.c2.toNat * b.c1.toNat)) %
          18446744069414584321 * c.c1.toNat +
        (a.c0.toNat * b.c1.toNat + a.c1.toNat * b.c0.toNat + 2 * (a.c2.toNat * b.c2.toNat)) %
          18446744069414584321 * c.c0.toNat +
        2 * ((a.c0.toNat * b.c2.toNat + a.c1.toNat * b.c1.toNat + a.c2.toNat * b.c0.toNat) %
          18446744069414584321 * c.c2.toNat)) % 18446744069414584321 =
        ((a.c0.toNat * b.c0.toNat + 2 * (a.c1.toNat * b.c2.toNat + a.c2.toNat * b.c1.toNat)) * c.c1.toNat +
         (a.c0.toNat * b.c1.toNat + a.c1.toNat * b.c0.toNat + 2 * (a.c2.toNat * b.c2.toNat)) * c.c0.toNat +
         2 * ((a.c0.toNat * b.c2.toNat + a.c1.toNat * b.c1.toNat + a.c2.toNat * b.c0.toNat) * c.c2.toNat)) %
          18446744069414584321 :=
      mod_add_congr (mod_add_congr (mod_mul_congr (Nat.mod_mod _ _) rfl)
                                   (mod_mul_congr (Nat.mod_mod _ _) rfl))
                    (mod_mul_congr rfl (mod_mul_congr (Nat.mod_mod _ _) rfl))
    have hModR :
        (a.c0.toNat * ((b.c0.toNat * c.c1.toNat + b.c1.toNat * c.c0.toNat + 2 * (b.c2.toNat * c.c2.toNat)) %
          18446744069414584321) +
        a.c1.toNat * ((b.c0.toNat * c.c0.toNat + 2 * (b.c1.toNat * c.c2.toNat + b.c2.toNat * c.c1.toNat)) %
          18446744069414584321) +
        2 * (a.c2.toNat * ((b.c0.toNat * c.c2.toNat + b.c1.toNat * c.c1.toNat + b.c2.toNat * c.c0.toNat) %
          18446744069414584321))) % 18446744069414584321 =
        (a.c0.toNat * (b.c0.toNat * c.c1.toNat + b.c1.toNat * c.c0.toNat + 2 * (b.c2.toNat * c.c2.toNat)) +
         a.c1.toNat * (b.c0.toNat * c.c0.toNat + 2 * (b.c1.toNat * c.c2.toNat + b.c2.toNat * c.c1.toNat)) +
         2 * (a.c2.toNat * (b.c0.toNat * c.c2.toNat + b.c1.toNat * c.c1.toNat + b.c2.toNat * c.c0.toNat))) %
          18446744069414584321 :=
      mod_add_congr (mod_add_congr (mod_mul_congr rfl (Nat.mod_mod _ _))
                                   (mod_mul_congr rfl (Nat.mod_mod _ _)))
                    (mod_mul_congr rfl (mod_mul_congr rfl (Nat.mod_mod _ _)))
    rw [hModL, hModR]
    congr 1
    simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
    have h2 : ∀ x y z : Nat, 2 * (x * (y * z)) = x * (2 * (y * z)) := fun x y z =>
      (Nat.mul_left_comm x 2 (y * z)).symm
    simp only [h2]
    omega
  · apply UInt64.toNat_inj.1
    simp only [mulE, mulE0, mulE1, mulE2, E.c0_mk3, E.c1_mk3, E.c2_mk3,
      toNat_mulW0, toNat_mulW1, toNat_mulW2]
    have hModL :
        ((a.c0.toNat * b.c0.toNat + 2 * (a.c1.toNat * b.c2.toNat + a.c2.toNat * b.c1.toNat)) %
          18446744069414584321 * c.c2.toNat +
        (a.c0.toNat * b.c1.toNat + a.c1.toNat * b.c0.toNat + 2 * (a.c2.toNat * b.c2.toNat)) %
          18446744069414584321 * c.c1.toNat +
        (a.c0.toNat * b.c2.toNat + a.c1.toNat * b.c1.toNat + a.c2.toNat * b.c0.toNat) %
          18446744069414584321 * c.c0.toNat) % 18446744069414584321 =
        ((a.c0.toNat * b.c0.toNat + 2 * (a.c1.toNat * b.c2.toNat + a.c2.toNat * b.c1.toNat)) * c.c2.toNat +
         (a.c0.toNat * b.c1.toNat + a.c1.toNat * b.c0.toNat + 2 * (a.c2.toNat * b.c2.toNat)) * c.c1.toNat +
         (a.c0.toNat * b.c2.toNat + a.c1.toNat * b.c1.toNat + a.c2.toNat * b.c0.toNat) * c.c0.toNat) %
          18446744069414584321 :=
      mod_add_congr (mod_add_congr (mod_mul_congr (Nat.mod_mod _ _) rfl)
                                   (mod_mul_congr (Nat.mod_mod _ _) rfl))
                    (mod_mul_congr (Nat.mod_mod _ _) rfl)
    have hModR :
        (a.c0.toNat * ((b.c0.toNat * c.c2.toNat + b.c1.toNat * c.c1.toNat + b.c2.toNat * c.c0.toNat) %
          18446744069414584321) +
        a.c1.toNat * ((b.c0.toNat * c.c1.toNat + b.c1.toNat * c.c0.toNat + 2 * (b.c2.toNat * c.c2.toNat)) %
          18446744069414584321) +
        a.c2.toNat * ((b.c0.toNat * c.c0.toNat + 2 * (b.c1.toNat * c.c2.toNat + b.c2.toNat * c.c1.toNat)) %
          18446744069414584321)) % 18446744069414584321 =
        (a.c0.toNat * (b.c0.toNat * c.c2.toNat + b.c1.toNat * c.c1.toNat + b.c2.toNat * c.c0.toNat) +
         a.c1.toNat * (b.c0.toNat * c.c1.toNat + b.c1.toNat * c.c0.toNat + 2 * (b.c2.toNat * c.c2.toNat)) +
         a.c2.toNat * (b.c0.toNat * c.c0.toNat + 2 * (b.c1.toNat * c.c2.toNat + b.c2.toNat * c.c1.toNat))) %
          18446744069414584321 :=
      mod_add_congr (mod_add_congr (mod_mul_congr rfl (Nat.mod_mod _ _))
                                   (mod_mul_congr rfl (Nat.mod_mod _ _)))
                    (mod_mul_congr rfl (Nat.mod_mod _ _))
    rw [hModL, hModR]
    congr 1
    simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
    have h2 : ∀ x y z : Nat, 2 * (x * (y * z)) = x * (2 * (y * z)) := fun x y z =>
      (Nat.mul_left_comm x 2 (y * z)).symm
    simp only [h2]
    omega

private theorem addE_subE (a b : E) : addE a (subE b a) = normE_canon b := by
  unfold addE subE normE_canon
  apply E.ext3
  · simp only [E.c0_mk3]; exact addF_subF _ _
  · simp only [E.c1_mk3]; exact addF_subF _ _
  · simp only [E.c2_mk3]; exact addF_subF _ _

private theorem foldPairE_eq (a b g : E) : foldPairE a b g = addE a (mulE g (subE b a)) := by
  unfold foldPairE addE mulE mulE0 mulE1 mulE2 subE
  apply E.ext3 <;> simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3]

private theorem foldPairE_oneE (a b : E) : foldPairE a b oneE = normE_canon b := by
  rw [foldPairE_eq, mulE_one_left, addE_normE_right, addE_subE]

private theorem addE_four (w x y z : E) :
    addE (addE w x) (addE y z) = addE (addE w y) (addE x z) := by
  rw [addE_assoc, ← addE_assoc x y z, addE_comm x y, addE_assoc y x z, ← addE_assoc]

/-! ## 4. Machine-Checked Sumcheck Completeness (`sumcheck_complete`) -/

private theorem roundPoly_eval_zero (x : E) : RoundPoly.zero.eval x = zeroE := by
  unfold RoundPoly.zero RoundPoly.eval
  dsimp only
  rw [mulE_zero_right, addE_zero_right, normE_zeroE, mulE_zero_right, addE_zero_left, normE_zeroE]

private theorem roundPoly_eval_add (p q : RoundPoly) (x : E) :
    (RoundPoly.add p q).eval x = addE (p.eval x) (q.eval x) := by
  unfold RoundPoly.add RoundPoly.eval
  dsimp only
  rw [mulE_addE_left x p.c2 q.c2, addE_four, mulE_addE_left, addE_four]

private theorem pairRoundPoly_eval (a0 a1 b0 b1 r : E) :
    (pairRoundPoly a0 a1 b0 b1).eval r = mulE (foldPairE a0 a1 r) (foldPairE b0 b1 r) := by
  unfold pairRoundPoly RoundPoly.eval
  dsimp only
  let da := subE a1 a0
  let db := subE b1 b0
  change addE (mulE a0 b0) (mulE r (addE (addE (mulE a0 db) (mulE da b0)) (mulE r (mulE da db)))) =
    mulE (foldPairE a0 a1 r) (foldPairE b0 b1 r)
  have h1 : mulE r (mulE a0 db) = mulE a0 (mulE r db) := by
    rw [mulE_comm r (mulE a0 db), mulE_assoc, mulE_comm db r]
  have h2 : mulE r (mulE da b0) = mulE (mulE r da) b0 :=
    (mulE_assoc r da b0).symm
  have h3 : mulE r (mulE r (mulE da db)) = mulE (mulE r da) (mulE r db) := by
    calc mulE r (mulE r (mulE da db))
        = mulE r (mulE (mulE r da) db) := by rw [← mulE_assoc r da db]
      _ = mulE r (mulE (mulE da r) db) := by rw [mulE_comm r da]
      _ = mulE r (mulE da (mulE r db)) := by rw [mulE_assoc da r db]
      _ = mulE (mulE r da) (mulE r db) := (mulE_assoc r da (mulE r db)).symm
  calc addE (mulE a0 b0) (mulE r (addE (addE (mulE a0 db) (mulE da b0)) (mulE r (mulE da db))))
      = addE (mulE a0 b0)
          (addE (mulE r (addE (mulE a0 db) (mulE da b0))) (mulE r (mulE r (mulE da db)))) := by
        rw [mulE_addE_left r]
    _ = addE (mulE a0 b0)
          (addE (addE (mulE r (mulE a0 db)) (mulE r (mulE da b0))) (mulE r (mulE r (mulE da db)))) := by
        rw [mulE_addE_left r]
    _ = addE (mulE a0 b0)
          (addE (mulE r (mulE a0 db)) (addE (mulE r (mulE da b0)) (mulE r (mulE r (mulE da db))))) := by
        rw [addE_assoc]
    _ = addE (mulE a0 b0)
          (addE (mulE a0 (mulE r db)) (addE (mulE (mulE r da) b0) (mulE (mulE r da) (mulE r db)))) := by
        rw [h1, h2, h3]
    _ = addE (addE (mulE a0 b0) (mulE a0 (mulE r db)))
          (addE (mulE (mulE r da) b0) (mulE (mulE r da) (mulE r db))) := by
        rw [← addE_assoc]
    _ = addE (mulE a0 (addE b0 (mulE r db)))
          (mulE (mulE r da) (addE b0 (mulE r db))) := by
        rw [← mulE_addE_left, ← mulE_addE_left]
    _ = mulE (addE a0 (mulE r da)) (addE b0 (mulE r db)) := by
        rw [← mulE_addE_right]
    _ = mulE (foldPairE a0 a1 r) (foldPairE b0 b1 r) := by
        rw [foldPairE_eq, foldPairE_eq]

private theorem pairRoundPoly_sum (a0 a1 b0 b1 : E) :
    addE ((pairRoundPoly a0 a1 b0 b1).eval zeroE) ((pairRoundPoly a0 a1 b0 b1).eval oneE) =
      addE (mulE a0 b0) (mulE a1 b1) := by
  have h0 : (pairRoundPoly a0 a1 b0 b1).eval zeroE = mulE a0 b0 := by
    unfold pairRoundPoly RoundPoly.eval
    dsimp only
    rw [mulE_zero_left, addE_zero_right, normE_mulE]
  have h1 : (pairRoundPoly a0 a1 b0 b1).eval oneE = mulE a1 b1 := by
    rw [pairRoundPoly_eval, foldPairE_oneE, foldPairE_oneE, mulE_normE_left, mulE_normE_right]
  rw [h0, h1]

private theorem sumPairPolys_sum (a b : Array E) (k : Nat) :
    addE ((sumPairPolys a b k).eval zeroE) ((sumPairPolys a b k).eval oneE) =
      innerProdPrefix a b (2 * k) := by
  induction k with
  | zero =>
    simp only [sumPairPolys, roundPoly_eval_zero, innerProdPrefix]
    rfl
  | succ k ih =>
    simp only [sumPairPolys, roundPoly_eval_add]
    rw [addE_four, ih, pairRoundPoly_sum]
    have h2 : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
    rw [h2]
    simp only [innerProdPrefix, addE_assoc]

private theorem sumPairPolys_eval (a b : Array E) (r : E) (k : Nat)
    (hka : k ≤ a.size / 2) (hkb : k ≤ b.size / 2) :
    (sumPairPolys a b k).eval r = innerProdPrefix (foldLayerE a r) (foldLayerE b r) k := by
  induction k with
  | zero =>
    simp only [sumPairPolys, roundPoly_eval_zero, innerProdPrefix]
  | succ k ih =>
    have hka' : k < a.size / 2 := by omega
    have hkb' : k < b.size / 2 := by omega
    simp only [sumPairPolys, roundPoly_eval_add, innerProdPrefix]
    rw [ih (by omega) (by omega), pairRoundPoly_eval]
    have ha : (foldLayerE a r).getD k zeroE =
        foldPairE (a.getD (2 * k) zeroE) (a.getD (2 * k + 1) zeroE) r := by
      unfold foldLayerE
      simp [Array.getD, hka']
    have hb : (foldLayerE b r).getD k zeroE =
        foldPairE (b.getD (2 * k) zeroE) (b.getD (2 * k + 1) zeroE) r := by
      unfold foldLayerE
      simp [Array.getD, hkb']
    rw [ha, hb]

private theorem foldLayerE_size (a : Array E) (r : E) :
    (foldLayerE a r).size = a.size / 2 := by
  unfold foldLayerE
  simp

private theorem innerProdPrefix_one (a b : Array E) :
    innerProdPrefix a b 1 = mulE (a.getD 0 zeroE) (b.getD 0 zeroE) := by
  simp only [innerProdPrefix, addE_zero_left, normE_mulE]

private theorem proveSumcheckRec_spec (v : Nat) (tr : Transcript) (a b : Array E)
    (ha : a.size = 2 ^ v) (hb : b.size = 2 ^ v) (rsAcc : Array E) :
    let (polys, rs, finalVal, tr') := proveSumcheckRec v tr a b
    polys.length = v ∧
    finalVal = mulE (evalMLEList a rs) (evalMLEList b rs) ∧
    verifySumcheckLoop tr (innerProdPrefix a b (2 ^ v)) polys rsAcc =
      some (rsAcc ++ rs.toArray, finalVal, tr') := by
  induction v generalizing tr a b rsAcc with
  | zero =>
    simp [proveSumcheckRec, verifySumcheckLoop, evalMLEList, innerProdPrefix_one]
  | succ v ih =>
    dsimp only [proveSumcheckRec]
    let poly := sumcheckRoundPoly a b
    let rc := sumcheckRoundChallenge tr poly
    let r := rc.1
    let tr1 := rc.2
    let a' := foldLayerE a r
    let b' := foldLayerE b r
    have hPow : 2 ^ (v + 1) = 2 * 2 ^ v := by rw [Nat.pow_succ, Nat.mul_comm]
    have ha' : a'.size = 2 ^ v := by
      rw [foldLayerE_size, ha, hPow]
      omega
    have hb' : b'.size = 2 ^ v := by
      rw [foldLayerE_size, hb, hPow]
      omega
    have hHalf : a.size / 2 = 2 ^ v := by rw [ha, hPow]; omega
    have hHalfB : b.size / 2 = 2 ^ v := by rw [hb, hPow]; omega
    have hSum : addE (poly.eval zeroE) (poly.eval oneE) = innerProdPrefix a b (2 ^ (v + 1)) := by
      simp only [poly, sumcheckRoundPoly, hHalf, sumPairPolys_sum, hPow]
    have hEval : poly.eval r = innerProdPrefix a' b' (2 ^ v) := by
      simp only [poly, sumcheckRoundPoly, a', b']
      rw [hHalf]
      exact sumPairPolys_eval a b r (2 ^ v) (by omega) (by omega)
    have hIH := ih tr1 a' b' ha' hb' (rsAcc.push r)
    rcases hRec : proveSumcheckRec v tr1 a' b' with ⟨restPolys, restRs, finalVal, trFinal⟩
    rw [hRec] at hIH
    rcases hIH with ⟨hLen, hFinal, hVerify⟩
    refine ⟨?_, ?_, ?_⟩
    · simp [hLen]
    · simpa [evalMLEList, a', b'] using hFinal
    · unfold verifySumcheckLoop
      rw [hSum, beq_self_eq_true, if_pos rfl]
      change verifySumcheckLoop tr1 (poly.eval r) restPolys (rsAcc.push r) =
        some (rsAcc ++ (r :: restRs).toArray, finalVal, trFinal)
      rw [hEval, hVerify]
      have hArr : rsAcc.push r ++ restRs.toArray = rsAcc ++ (r :: restRs).toArray := by
        apply Array.ext'
        simp [Array.toList_append]
      rw [hArr]

/-- **Machine-Checked Theorem (`sumcheck_complete`):** For any `v : Nat` and arrays
    `a b : Array OnBytes.E` of length `2 ^ v`, `verifySumcheck` always accepts `proveSumcheck`
    on `claimedSum = innerProdE a b` and returns `(r, mulE (evalMLE a r) (evalMLE b r), tr')`. -/
theorem sumcheck_complete (tr : Transcript) (v : Nat) (a b : Array E)
    (ha : a.size = 2 ^ v) (hb : b.size = 2 ^ v) :
    let (proof, r, finalVal, tr') := proveSumcheck tr a b
    verifySumcheck tr v (innerProdE a b) proof =
      some (r, mulE (evalMLE a r) (evalMLE b r), tr') ∧
    finalVal = mulE (evalMLE a r) (evalMLE b r) := by
  dsimp only [proveSumcheck, verifySumcheck, innerProdE, evalMLE]
  have hLog : Nat.log2 a.size = v := by
    rw [ha]
    exact Nat.log2_two_pow
  have hMin : min a.size b.size = 2 ^ v := by rw [ha, hb]; omega
  rw [hLog, hMin]
  have hSpec := proveSumcheckRec_spec v tr a b ha hb #[]
  rcases hRec : proveSumcheckRec v tr a b with ⟨polys, rs, finalVal, tr'⟩
  rw [hRec] at hSpec
  rcases hSpec with ⟨hLen, hFinal, hVerify⟩
  simp only [List.size_toArray, hLen, beq_self_eq_true, ↓reduceIte, Array.empty_append] at hVerify ⊢
  rw [hVerify, hFinal]
  exact ⟨rfl, rfl⟩

/-! ## 5. Milestone 3.2b — Zero-Knowledge Masked Sumcheck Core & Completeness Theorem -/

/-- Recursive prefix sum `∑_{i=0}^{k-1} xs[i]` in `OnBytes.E`. -/
def sumArrayPrefixE (xs : Array E) : Nat → E
  | 0 => zeroE
  | k + 1 => addE (sumArrayPrefixE xs k) (xs.getD k zeroE)

/-- Total sum `∑_i xs[i]` over `OnBytes.E`. -/
def sumArrayE (xs : Array E) : E :=
  sumArrayPrefixE xs xs.size

/-- Single-pair linear mask polynomial `ρ · (m0 + (m1 - m0) · X)` over `OnBytes.E`. -/
def maskPairPoly (rho m0 m1 : E) : RoundPoly :=
  { c0 := mulE rho m0
    c1 := mulE rho (subE m1 m0)
    c2 := zeroE }

/-- Sum `maskPairPoly` over `j = 0 .. k - 1`. -/
def sumMaskPairPolys (rho : E) (mask : Array E) : Nat → RoundPoly
  | 0 => RoundPoly.zero
  | k + 1 =>
    RoundPoly.add (sumMaskPairPolys rho mask k)
      (maskPairPoly rho (mask.getD (2 * k) zeroE) (mask.getD (2 * k + 1) zeroE))

/-- Masked round polynomial `g_masked(X) = ∑_j (A_j(X) · B_j(X) + ρ · H_j(X))`. -/
def maskedSumcheckRoundPoly (rho : E) (a b mask : Array E) : RoundPoly :=
  RoundPoly.add (sumcheckRoundPoly a b) (sumMaskPairPolys rho mask (a.size / 2))

/-- Prover inner loop for Masked Sumcheck (returns round polys, challenges, final `A(r), B(r), H(r)`,
    and final transcript). -/
def proveMaskedSumcheckRec : Nat → Transcript → E → Array E → Array E → Array E →
    (List RoundPoly × List E × E × E × E × Transcript)
  | 0, tr, _rho, a, b, mask =>
    ([], [], a.getD 0 zeroE, b.getD 0 zeroE, mask.getD 0 zeroE, tr)
  | v + 1, tr, rho, a, b, mask =>
    let poly := maskedSumcheckRoundPoly rho a b mask
    let (r, tr') := sumcheckRoundChallenge tr poly
    let a' := foldLayerE a r
    let b' := foldLayerE b r
    let m' := foldLayerE mask r
    let (restPolys, restRs, fA, fB, fM, trFinal) := proveMaskedSumcheckRec v tr' rho a' b' m'
    (poly :: restPolys, r :: restRs, fA, fB, fM, trFinal)

/-- Core Masked Sumcheck prover (matching FlashProve's `Blocks/SumCheckBlock.lean`):
    absorbs `maskCommit` and `claimedSum = innerProdE a b`, draws masking challenge `ρ`,
    and proves `∑ (A(x)·B(x) + ρ·H(x)) = claimedSum + ρ·∑ H(x)` with blinded round polynomials.
    Returns `(maskedClaim, rounds, r, finalA, finalB, finalMask, tr')`. -/
def proveMaskedSumcheckCore (tr : Transcript) (a b mask : Array E) (maskCommit : Digest) :
    E × Array RoundPoly × Array E × E × E × E × Transcript :=
  let claimedSum := innerProdE a b
  let tr1 := tr.absorbBytes "msc.maskCommit" maskCommit |>.absorbE "msc.claim" claimedSum
  let (rho, tr2) := tr1.challengeE "msc.rho"
  let maskedClaim := addE claimedSum (mulE rho (sumArrayE mask))
  let tr3 := tr2.absorbE "msc.maskedClaim" maskedClaim
  let numVars := Nat.log2 a.size
  let (polys, rs, fA, fB, fM, tr4) := proveMaskedSumcheckRec numVars tr3 rho a b mask
  (maskedClaim, polys.toArray, rs.toArray, fA, fB, fM, tr4)

/-- Core Masked Sumcheck verifier: checks all `numVars` masked round polynomials against
    `maskedClaim` and verifies `finalClaim == finalA * finalB + ρ * finalMask`. -/
def verifyMaskedSumcheckCore (tr : Transcript) (numVars : Nat) (claimedSum : E)
    (maskCommit : Digest) (maskedClaim : E) (rounds : Array RoundPoly)
    (finalA finalB finalMask : E) : Option (Array E × E × Transcript) :=
  let tr1 := tr.absorbBytes "msc.maskCommit" maskCommit |>.absorbE "msc.claim" claimedSum
  let (rho, tr2) := tr1.challengeE "msc.rho"
  let tr3 := tr2.absorbE "msc.maskedClaim" maskedClaim
  if rounds.size != numVars then
    none
  else
    match verifySumcheckLoop tr3 maskedClaim rounds.toList #[] with
    | none => none
    | some (r, finalClaim, tr4) =>
      let expectedFinal := addE (mulE finalA finalB) (mulE rho finalMask)
      if finalClaim == expectedFinal then
        some (r, finalClaim, tr4)
      else
        none

private theorem maskPairPoly_eval (rho m0 m1 r : E) :
    (maskPairPoly rho m0 m1).eval r = mulE rho (foldPairE m0 m1 r) := by
  unfold maskPairPoly RoundPoly.eval
  dsimp only
  rw [mulE_zero_right, addE_zero_right, normE_mulE]
  rw [foldPairE_eq, mulE_addE_left]
  have h : mulE r (mulE rho (subE m1 m0)) = mulE rho (mulE r (subE m1 m0)) := by
    rw [mulE_comm r (mulE rho (subE m1 m0)), mulE_assoc, mulE_comm (subE m1 m0) r]
  rw [h]

private theorem maskPairPoly_sum (rho m0 m1 : E) :
    addE ((maskPairPoly rho m0 m1).eval zeroE) ((maskPairPoly rho m0 m1).eval oneE) =
      mulE rho (addE m0 m1) := by
  have h0 : (maskPairPoly rho m0 m1).eval zeroE = mulE rho m0 := by
    unfold maskPairPoly RoundPoly.eval
    dsimp only
    rw [mulE_zero_left, addE_zero_right, normE_mulE]
  have h1 : (maskPairPoly rho m0 m1).eval oneE = mulE rho m1 := by
    rw [maskPairPoly_eval, foldPairE_oneE, mulE_normE_right]
  rw [h0, h1, ← mulE_addE_left]

private theorem sumMaskPairPolys_sum (rho : E) (mask : Array E) (k : Nat) :
    addE ((sumMaskPairPolys rho mask k).eval zeroE) ((sumMaskPairPolys rho mask k).eval oneE) =
      mulE rho (sumArrayPrefixE mask (2 * k)) := by
  induction k with
  | zero =>
    simp only [sumMaskPairPolys, roundPoly_eval_zero, sumArrayPrefixE, mulE_zero_right]
    rw [addE_zero_left, normE_zeroE]
  | succ k ih =>
    simp only [sumMaskPairPolys, roundPoly_eval_add]
    rw [addE_four, ih, maskPairPoly_sum, ← mulE_addE_left]
    have h2 : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
    rw [h2]
    simp only [sumArrayPrefixE, addE_assoc]

private theorem sumMaskPairPolys_eval (rho : E) (mask : Array E) (r : E) (k : Nat)
    (hkm : k ≤ mask.size / 2) :
    (sumMaskPairPolys rho mask k).eval r = mulE rho (sumArrayPrefixE (foldLayerE mask r) k) := by
  induction k with
  | zero =>
    simp only [sumMaskPairPolys, roundPoly_eval_zero, sumArrayPrefixE, mulE_zero_right]
  | succ k ih =>
    have hkm' : k < mask.size / 2 := by omega
    simp only [sumMaskPairPolys, roundPoly_eval_add, sumArrayPrefixE]
    rw [ih (by omega), maskPairPoly_eval, ← mulE_addE_left]
    have hm : (foldLayerE mask r).getD k zeroE =
        foldPairE (mask.getD (2 * k) zeroE) (mask.getD (2 * k + 1) zeroE) r := by
      unfold foldLayerE
      simp [Array.getD, hkm']
    rw [hm]

private theorem sumArrayPrefixE_one (mask : Array E) :
    sumArrayPrefixE mask 1 = normE_canon (mask.getD 0 zeroE) := by
  simp only [sumArrayPrefixE, addE_zero_left]

private theorem proveMaskedSumcheckRec_spec (v : Nat) (tr : Transcript) (rho : E)
    (a b mask : Array E)
    (ha : a.size = 2 ^ v) (hb : b.size = 2 ^ v) (hm : mask.size = 2 ^ v)
    (rsAcc : Array E) :
    let (polys, rs, fA, fB, fM, tr') := proveMaskedSumcheckRec v tr rho a b mask
    polys.length = v ∧
    fA = evalMLEList a rs ∧
    fB = evalMLEList b rs ∧
    fM = evalMLEList mask rs ∧
    verifySumcheckLoop tr
      (addE (innerProdPrefix a b (2 ^ v)) (mulE rho (sumArrayPrefixE mask (2 ^ v))))
      polys rsAcc =
      some (rsAcc ++ rs.toArray, addE (mulE fA fB) (mulE rho fM), tr') := by
  induction v generalizing tr a b mask rsAcc with
  | zero =>
    simp [proveMaskedSumcheckRec, verifySumcheckLoop, evalMLEList,
      innerProdPrefix_one, sumArrayPrefixE_one, mulE_normE_right]
  | succ v ih =>
    dsimp only [proveMaskedSumcheckRec]
    let poly := maskedSumcheckRoundPoly rho a b mask
    let rc := sumcheckRoundChallenge tr poly
    let r := rc.1
    let tr1 := rc.2
    let a' := foldLayerE a r
    let b' := foldLayerE b r
    let m' := foldLayerE mask r
    have hPow : 2 ^ (v + 1) = 2 * 2 ^ v := by rw [Nat.pow_succ, Nat.mul_comm]
    have ha' : a'.size = 2 ^ v := by rw [foldLayerE_size, ha, hPow]; omega
    have hb' : b'.size = 2 ^ v := by rw [foldLayerE_size, hb, hPow]; omega
    have hm' : m'.size = 2 ^ v := by rw [foldLayerE_size, hm, hPow]; omega
    have hHalf : a.size / 2 = 2 ^ v := by rw [ha, hPow]; omega
    have hHalfB : b.size / 2 = 2 ^ v := by rw [hb, hPow]; omega
    have hHalfM : mask.size / 2 = 2 ^ v := by rw [hm, hPow]; omega
    have hSum : addE (poly.eval zeroE) (poly.eval oneE) =
        addE (innerProdPrefix a b (2 ^ (v + 1))) (mulE rho (sumArrayPrefixE mask (2 ^ (v + 1)))) := by
      simp only [poly, maskedSumcheckRoundPoly, sumcheckRoundPoly, roundPoly_eval_add]
      rw [addE_four, hHalf, sumPairPolys_sum, sumMaskPairPolys_sum, hPow]
    have hEval : poly.eval r =
        addE (innerProdPrefix a' b' (2 ^ v)) (mulE rho (sumArrayPrefixE m' (2 ^ v))) := by
      simp only [poly, maskedSumcheckRoundPoly, sumcheckRoundPoly, roundPoly_eval_add, a', b', m']
      rw [hHalf, sumPairPolys_eval a b r (2 ^ v) (by omega) (by omega),
          sumMaskPairPolys_eval rho mask r (2 ^ v) (by omega)]
    have hIH := ih tr1 a' b' m' ha' hb' hm' (rsAcc.push r)
    rcases hRec : proveMaskedSumcheckRec v tr1 rho a' b' m' with ⟨restPolys, restRs, fA, fB, fM, trFinal⟩
    rw [hRec] at hIH
    rcases hIH with ⟨hLen, hfA, hfB, hfM, hVerify⟩
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · simp [hLen]
    · simpa [evalMLEList, a'] using hfA
    · simpa [evalMLEList, b'] using hfB
    · simpa [evalMLEList, m'] using hfM
    · unfold verifySumcheckLoop
      rw [hSum, beq_self_eq_true, if_pos rfl]
      change verifySumcheckLoop tr1 (poly.eval r) restPolys (rsAcc.push r) =
        some (rsAcc ++ (r :: restRs).toArray, addE (mulE fA fB) (mulE rho fM), trFinal)
      rw [hEval, hVerify]
      have hArr : rsAcc.push r ++ restRs.toArray = rsAcc ++ (r :: restRs).toArray := by
        apply Array.ext'
        simp [Array.toList_append]
      rw [hArr]

/-- **Machine-Checked Theorem (`maskedSumcheckCore_complete`):** For any `v : Nat` and arrays
    `a b mask : Array OnBytes.E` of length `2 ^ v`, `verifyMaskedSumcheckCore` always accepts
    `proveMaskedSumcheckCore` on `claimedSum = innerProdE a b` and returns the exact masked
    final evaluation `evalMLE a r * evalMLE b r + ρ * evalMLE mask r` (zero `sorry`, standard
    axioms only). -/
theorem maskedSumcheckCore_complete (tr : Transcript) (v : Nat) (a b mask : Array E)
    (maskCommit : Digest)
    (ha : a.size = 2 ^ v) (hb : b.size = 2 ^ v) (hm : mask.size = 2 ^ v) :
    let (maskedClaim, rounds, r, fA, fB, fM, tr') :=
      proveMaskedSumcheckCore tr a b mask maskCommit
    verifyMaskedSumcheckCore tr v (innerProdE a b) maskCommit maskedClaim rounds fA fB fM =
      some (r, addE (mulE (evalMLE a r) (evalMLE b r))
        (mulE ((tr.absorbBytes "msc.maskCommit" maskCommit
                |>.absorbE "msc.claim" (innerProdE a b)).challengeE "msc.rho").1
              (evalMLE mask r)), tr') ∧
    fA = evalMLE a r ∧ fB = evalMLE b r ∧ fM = evalMLE mask r := by
  dsimp only [proveMaskedSumcheckCore, verifyMaskedSumcheckCore, innerProdE, sumArrayE, evalMLE]
  have hLog : Nat.log2 a.size = v := by rw [ha]; exact Nat.log2_two_pow
  have hMin : min a.size b.size = 2 ^ v := by rw [ha, hb]; omega
  rw [hLog, hMin, hm]
  let tr1 := tr.absorbBytes "msc.maskCommit" maskCommit
    |>.absorbE "msc.claim" (innerProdPrefix a b (2 ^ v))
  let rho := (tr1.challengeE "msc.rho").1
  let tr2 := (tr1.challengeE "msc.rho").2
  let tr3 := tr2.absorbE "msc.maskedClaim"
    (addE (innerProdPrefix a b (2 ^ v)) (mulE rho (sumArrayPrefixE mask (2 ^ v))))
  have hSpec := proveMaskedSumcheckRec_spec v tr3 rho a b mask ha hb hm #[]
  rcases hRec : proveMaskedSumcheckRec v tr3 rho a b mask with ⟨polys, rs, fA, fB, fM, tr4⟩
  rw [hRec] at hSpec
  rcases hSpec with ⟨hLen, hfA, hfB, hfM, hVerify⟩
  simp only [List.size_toArray, hLen, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte,
    Array.empty_append] at hVerify ⊢
  change (match verifySumcheckLoop tr3
      (addE (innerProdPrefix a b (2 ^ v)) (mulE rho (sumArrayPrefixE mask (2 ^ v))))
      polys #[] with
    | none => none
    | some (r, finalClaim, tr4') =>
      if (finalClaim == addE (mulE fA fB) (mulE rho fM)) = true then some (r, finalClaim, tr4')
      else none) =
    some (rs.toArray,
      addE (mulE (evalMLEList a rs) (evalMLEList b rs)) (mulE rho (evalMLEList mask rs)), tr4) ∧
    fA = evalMLEList a rs ∧ fB = evalMLEList b rs ∧ fM = evalMLEList mask rs
  rw [hVerify]
  simp only [beq_self_eq_true, ↓reduceIte, hfA, hfB, hfM, and_self]

end KVProve
