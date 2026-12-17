/-
# Milestone 4b: Soundness Bridges (`Soundness/Bridges.lean`)

Connects `KVProve`'s executable Mathlib-free verifiers (`Crypto`, `Sumcheck`, `Lookup`, `KVCommit`)
to FlashProve's prebuilt Mathlib cryptographic soundness modules:
1. **Field Bridge:** Reuses FlashProve's `OnBytes.Slice.ProgField` (`OnBytes.E → Cb.Gl.E`,
   where `Cb.Gl.E` already carries `[Field Cb.Gl.E] [Fintype Cb.Gl.E] [Algebra Cb.Gl.F Cb.Gl.E]`).
2. **Sumcheck Bridge:** Connects `KVProve.Sumcheck.verifySumcheck` / `RoundPoly` to
   `Alg.RoundFormat` and `Alg.RoundFormat.count_bad_le` (`Alg.SumCheck`).
3. **LogUp Lookup Bridge:** Connects `KVProve.Lookup.verifyLogUp` to rational-sum / polynomial
   lookup soundness paralleling `Alg.Lookup.count_badAlpha_le` & `Alg.Lookup.forall_key_in_table`.
4. **Merkle Binding Bridge:** Connects `KVProve.MerkleTree.verifyPath` (`foldMerklePath`) to
   `Compile.climbF` / `Compile.ClimbsIn` (`Compile.MerkleList`) and `Merkle.OraclePair.eq_of_opensIn`
   (`Hash.MerklePure`).
-/
import KVProve.Crypto
import KVProve.Sumcheck
import KVProve.Lookup
import KVProve.KVCommit
import OnBytes.Slice.ProgField
import Alg.SumCheck
import Alg.Lookup
import Cb.Gen.CodeListRSAt
import Hash.MerklePure
import Compile.MerkleList
import Johnson.Desc.Plain.FoldChain
import Johnson.TypedOracleCompiler.RecCompile.FrontRootAns

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace KVProve.Soundness

open Polynomial

/-! ## 1. Field Bridge (`OnBytes.E` ↔ FlashProve's Mathlib Field `Cb.Gl.E`)

FlashProve already proves in `OnBytes.Slice.ProgField` that `OnBytes.E` maps homomorphically
via `OnBytes.Slice.readE` into `Cb.Gl.E`, which carries Mathlib `Field`, `Fintype`, and
`Algebra Cb.Gl.F Cb.Gl.E` instances. We alias those exact types and bridges here. -/

/-- Goldilocks base field `F_p` (`p = 2^64 - 2^32 + 1`) with Mathlib `[Field]` & `[Fintype]`. -/
abbrev GlF : Type := Cb.Gl.F

/-- Goldilocks cubic extension `E = F_p[X]/(X^3 - 2)` with Mathlib `[Field]`, `[Fintype]`,
    and `[Algebra GlF GlE]`. -/
abbrev GlE : Type := Cb.Gl.E

/-- Canonical homomorphism from executable `OnBytes.E` into Mathlib field `GlE`. -/
abbrev onBytesEToGlE : OnBytes.E → GlE := OnBytes.Slice.readE

/-- Canonical homomorphism from executable `OnBytes.F` into Mathlib field `GlF`. -/
abbrev onBytesFToGlF : OnBytes.F → GlF := OnBytes.Slice.toF

/-- Read an array of executable `OnBytes.E` elements as a function `Fin xs.size → GlE`. -/
def readArrayE (xs : Array OnBytes.E) : Fin xs.size → GlE :=
  fun i => onBytesEToGlE xs[i]

/-- Multilinear equality indicator `eq(x, r) = ∏_i (if x i then r i else 1 - r i)` over `GlE`. -/
def eqPoly {v : ℕ} (x : Fin v → Bool) (r : Fin v → GlE) : GlE :=
  ∏ i : Fin v, if x i then r i else 1 - r i

/-- Little-endian binary index `∑_i (if x i then 2^i else 0)` of a boolean vector. -/
def bitsToNat {v : ℕ} (x : Fin v → Bool) : ℕ :=
  ∑ i : Fin v, if x i then 2 ^ i.val else 0

/-- Mathematical multilinear extension of `table : Array OnBytes.E` at `r : Fin v → GlE`. -/
def evalMLEGlE {v : ℕ} (table : Array OnBytes.E) (r : Fin v → GlE) : GlE :=
  ∑ x : Fin v → Bool, OnBytes.Slice.readV table (bitsToNat x) * eqPoly x r

private theorem bitsToNat_cons {v : ℕ} (b : Bool) (x : Fin v → Bool) :
    bitsToNat (Fin.cons b x) = 2 * bitsToNat x + (if b then 1 else 0) := by
  unfold bitsToNat
  rw [Fin.sum_univ_succ]
  simp only [Fin.cons_zero, Fin.cons_succ, Fin.val_zero, pow_zero, Fin.val_succ]
  have hmul : ∑ i : Fin v, (if x i then 2 ^ (i.val + 1) else 0) =
      2 * ∑ i : Fin v, (if x i then 2 ^ i.val else 0) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    cases x i <;> simp [pow_succ, Nat.mul_comm]
  rw [hmul]
  omega

private theorem bitsToNat_lt {v : ℕ} (x : Fin v → Bool) : bitsToNat x < 2 ^ v := by
  induction v with
  | zero => simp [bitsToNat]
  | succ v ih =>
    have hcons : x = Fin.cons (x 0) (fun i => x i.succ) := by
      ext i; exact Fin.cases rfl (fun _ => rfl) i
    rw [hcons, bitsToNat_cons, pow_succ, Nat.mul_comm]
    have h := ih (fun i => x i.succ)
    cases x 0 <;> simp <;> omega

private theorem eqPoly_cons {v : ℕ} (b : Bool) (x : Fin v → Bool) (r : Fin (v + 1) → GlE) :
    eqPoly (Fin.cons b x) r =
      (if b then r 0 else 1 - r 0) * eqPoly x (fun i => r i.succ) := by
  unfold eqPoly
  rw [Fin.prod_univ_succ]
  simp only [Fin.cons_zero, Fin.cons_succ]

private theorem readE_foldPairE (a b g : OnBytes.E) :
    OnBytes.Slice.readE (OnBytes.foldPairE a b g) =
      (1 - OnBytes.Slice.readE g) * OnBytes.Slice.readE a +
      OnBytes.Slice.readE g * OnBytes.Slice.readE b := by
  rw [OnBytes.foldPairE_def, OnBytes.Slice.readE_add, OnBytes.Slice.readE_mul,
      OnBytes.Slice.readE_sub]
  ring

private theorem readE_evalMLEList :
    ∀ (v : ℕ) (table : Array OnBytes.E) (rs : List OnBytes.E),
      table.size = 2 ^ v → rs.length = v →
      OnBytes.Slice.readE (KVProve.evalMLEList table rs) =
        evalMLEGlE table (fun (i : Fin v) => OnBytes.Slice.readL rs i.val)
  | 0, table, [], _, _ => by
    simp only [KVProve.evalMLEList, evalMLEGlE, OnBytes.Slice.readV]
    rw [Fintype.sum_unique]
    simp [bitsToNat, eqPoly]
  | v + 1, table, r0 :: rest, ht, hr => by
    have hrest : rest.length = v := by simp at hr; exact hr
    have hpow : 2 ^ (v + 1) = 2 * 2 ^ v := by rw [pow_succ, Nat.mul_comm]
    have hfoldSize : (KVProve.foldLayerE table r0).size = 2 ^ v := by
      unfold KVProve.foldLayerE
      simp only [Array.size_ofFn, ht, hpow]
      omega
    simp only [KVProve.evalMLEList]
    rw [readE_evalMLEList v (KVProve.foldLayerE table r0) rest hfoldSize hrest]
    unfold evalMLEGlE
    let e : Bool × (Fin v → Bool) ≃ (Fin (v + 1) → Bool) :=
      (Fin.consEquiv (fun _ : Fin (v + 1) => Bool))
    rw [← Equiv.sum_comp e]
    rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_bool]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    have hlt : bitsToNat x < table.size / 2 := by
      have h1 := bitsToNat_lt x
      omega
    have hread : OnBytes.Slice.readV (KVProve.foldLayerE table r0) (bitsToNat x) =
        (1 - OnBytes.Slice.readE r0) * OnBytes.Slice.readV table (2 * bitsToNat x) +
        OnBytes.Slice.readE r0 * OnBytes.Slice.readV table (2 * bitsToNat x + 1) := by
      have hget : (KVProve.foldLayerE table r0).getD (bitsToNat x) OnBytes.zeroE =
          OnBytes.foldPairE (table.getD (2 * bitsToNat x) OnBytes.zeroE)
            (table.getD (2 * bitsToNat x + 1) OnBytes.zeroE) r0 := by
        unfold KVProve.foldLayerE
        simp [Array.getD, hlt]
      unfold OnBytes.Slice.readV
      rw [hget]
      exact readE_foldPairE _ _ _
    rw [hread]
    change _ = OnBytes.Slice.readV table (bitsToNat (Fin.cons true x)) *
        eqPoly (Fin.cons true x) (fun i => OnBytes.Slice.readL (r0 :: rest) i.val) +
      OnBytes.Slice.readV table (bitsToNat (Fin.cons false x)) *
        eqPoly (Fin.cons false x) (fun i => OnBytes.Slice.readL (r0 :: rest) i.val)
    rw [bitsToNat_cons true x, bitsToNat_cons false x, eqPoly_cons true x, eqPoly_cons false x]
    simp only [↓reduceIte, Bool.false_eq_true, Nat.add_zero,
      OnBytes.Slice.readL_cons_zero, OnBytes.Slice.readL_cons_succ, Fin.val_zero, Fin.val_succ]
    ring

/-- Bridge theorem: executable `KVProve.evalMLE` equals the mathematical MLE `evalMLEGlE`
    under `OnBytes.Slice.readE`. -/
theorem readE_evalMLE {v : ℕ} (table : Array OnBytes.E) (r : Array OnBytes.E)
    (ht : table.size = 2 ^ v) (hr : r.size = v) :
    onBytesEToGlE (KVProve.evalMLE table r) =
      evalMLEGlE table (fun (i : Fin v) => OnBytes.Slice.readV r i.val) := by
  unfold KVProve.evalMLE onBytesEToGlE
  rw [readE_evalMLEList v table r.toList ht (by simp [hr])]
  congr 1
  funext i
  exact (OnBytes.Slice.readV_eq_readL r i.val).symm

/-! ## 2. Sumcheck Bridge (`KVProve.Sumcheck.verifySumcheck` ↔ `Alg.RoundFormat.count_bad_le`) -/

/-- Interpret an executable degree-2 `KVProve.RoundPoly` as a polynomial in `GlE[X]`. -/
noncomputable def roundPolyToPoly (p : KVProve.RoundPoly) : GlE[X] :=
  C (onBytesEToGlE p.c0) + C (onBytesEToGlE p.c1) * X + C (onBytesEToGlE p.c2) * X ^ 2

/-- Executable `RoundPoly.eval` agrees with `Polynomial.eval` under `onBytesEToGlE`. -/
theorem readE_roundPoly_eval (p : KVProve.RoundPoly) (x : OnBytes.E) :
    onBytesEToGlE (p.eval x) = (roundPolyToPoly p).eval (onBytesEToGlE x) := by
  unfold KVProve.RoundPoly.eval roundPolyToPoly onBytesEToGlE
  simp only [OnBytes.Slice.readE_add, OnBytes.Slice.readE_mul,
    eval_add, eval_mul, eval_C, eval_X, eval_pow]
  ring

/-- Degree bound: every `roundPolyToPoly p` has `natDegree ≤ 2`. -/
theorem roundPoly_natDegree_le_two (p : KVProve.RoundPoly) :
    (roundPolyToPoly p).natDegree ≤ 2 := by
  unfold roundPolyToPoly
  refine le_trans (natDegree_add_le _ _) (max_le ?_ ?_)
  · refine le_trans (natDegree_add_le _ _) (max_le ?_ ?_)
    · simp
    · exact le_trans (natDegree_C_mul_le _ _) (by simp)
  · exact le_trans (natDegree_C_mul_le _ _) (by simp)

/-- FlashProve's `Alg.RoundFormat` for degree-2 plain sumcheck (`w = fun _ => 1`) over `GlE`. -/
noncomputable def kvSumcheckFormat : Alg.RoundFormat GlE (fun _ => (1 : GlE)) 2 :=
  Alg.coeffFormat (F := GlE) (fun _ => (1 : GlE)) one_ne_zero 1

/-- **Single-Round Sumcheck Soundness Bridge (`kvProveSumcheck_roundSoundness`):**
    If `KVProve`'s round check `poly.eval 0 + poly.eval 1 == claim` passes, then for any
    multivariate function `g : (Fin v → GlE) → GlE` of per-variable degree `≤ 2` (`Alg.DegLE`),
    at most `2` challenges `r : GlE` satisfy `Alg.BadRound` (i.e., `claim` is false yet
    `poly.eval r` matches the next partial sum).
    Discharged in Milestone 4b directly via `Alg.RoundFormat.count_bad_le` / `Alg.sumcheck_round_of_format`. -/
theorem kvProveSumcheck_roundSoundness
    {v : ℕ} {g : (Fin v → GlE) → GlE} (hg : Alg.DegLE (fun _ => 2) g)
    (i : Fin v) (rest : List (Fin v)) (z : Fin v → GlE)
    (claim : OnBytes.E) (poly : KVProve.RoundPoly)
    (hcheck : (OnBytes.addE (poly.eval OnBytes.zeroE) (poly.eval OnBytes.oneE) == claim) = true) :
    Nat.card { r : GlE //
      Alg.BadRound (fun _ _ => (1 : GlE)) g i rest z (onBytesEToGlE claim)
        (fun r => (roundPolyToPoly poly).eval r) r } ≤ 2 := by
  refine Alg.sumcheck_round_of_format hg (fun _ _ => (1 : GlE)) i rest z le_rfl
    (onBytesEToGlE claim) (fun r => (roundPolyToPoly poly).eval r) ?_
  refine ⟨roundPolyToPoly poly, roundPoly_natDegree_le_two poly, ?_, fun _ => rfl⟩
  have heq := OnBytes.Slice.readE_of_beq _ _ hcheck
  rw [OnBytes.Slice.readE_add] at heq
  change onBytesEToGlE (poly.eval OnBytes.zeroE) + onBytesEToGlE (poly.eval OnBytes.oneE) =
    onBytesEToGlE claim at heq
  rw [readE_roundPoly_eval, readE_roundPoly_eval] at heq
  change (roundPolyToPoly poly).eval (OnBytes.Slice.readE OnBytes.zeroE) +
    (roundPolyToPoly poly).eval (OnBytes.Slice.readE OnBytes.oneE) = onBytesEToGlE claim at heq
  rw [OnBytes.Slice.readE_zero, OnBytes.Slice.readE_one] at heq
  simpa [Alg.lam] using heq

private theorem verifySumcheckLoop_finalClaim :
    ∀ (polys : List KVProve.RoundPoly) (tr : KVProve.Transcript) (claim : OnBytes.E)
      (rsAcc rs : Array OnBytes.E) (finalClaim : OnBytes.E) (tr' : KVProve.Transcript),
      KVProve.verifySumcheckLoop tr claim polys rsAcc = some (rs, finalClaim, tr') →
      rs.size = rsAcc.size + polys.length ∧
      (polys = [] → finalClaim = claim) ∧
      (∀ (hne : polys ≠ []),
        ∃ hlt : rsAcc.size + polys.length - 1 < rs.size,
          finalClaim = (polys.getLast hne).eval (rs[rsAcc.size + polys.length - 1]'hlt)) := by
  intro polys
  induction polys with
  | nil =>
    intro tr claim rsAcc rs finalClaim tr' h
    simp only [KVProve.verifySumcheckLoop, Option.some.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl, rfl⟩
    exact ⟨by simp, fun _ => rfl, fun hne => (hne rfl).elim⟩
  | cons poly rest ih =>
    intro tr claim rsAcc rs finalClaim tr' h
    simp only [KVProve.verifySumcheckLoop] at h
    split at h
    · rename_i hchk
      have hrec := ih (KVProve.sumcheckRoundChallenge tr poly).2
        (poly.eval (KVProve.sumcheckRoundChallenge tr poly).1)
        (rsAcc.push (KVProve.sumcheckRoundChallenge tr poly).1) rs finalClaim tr' h
      rcases hrec with ⟨hsz, hnil, hlast⟩
      have hsz' : rs.size = rsAcc.size + (poly :: rest).length := by
        simp only [Array.size_push, List.length_cons] at hsz ⊢; omega
      refine ⟨hsz', fun hne => (List.cons_ne_nil _ _ hne).elim, fun _ => ?_⟩
      cases rest with
      | nil =>
        have hfc := hnil rfl
        have hloop : rs = rsAcc.push (KVProve.sumcheckRoundChallenge tr poly).1 := by
          simp only [KVProve.verifySumcheckLoop, Option.some.injEq, Prod.mk.injEq] at h
          exact h.1.symm
        refine ⟨by rw [hsz']; simp, ?_⟩
        rw [hfc]
        apply congrArg poly.eval
        subst hloop
        simp
      | cons poly2 rest2 =>
        obtain ⟨hlt, hlast'⟩ := hlast (List.cons_ne_nil _ _)
        refine ⟨by rw [hsz']; simp, ?_⟩
        simp only [List.getLast_cons (List.cons_ne_nil _ _)]
        rw [hlast']
        apply congrArg ((poly2 :: rest2).getLast (List.cons_ne_nil _ _)).eval
        have heqIdx : (rsAcc.push (KVProve.sumcheckRoundChallenge tr poly).1).size +
            (poly2 :: rest2).length - 1 =
            rsAcc.size + (poly :: poly2 :: rest2).length - 1 := by
          simp only [Array.size_push, List.length_cons]
          omega
        simp only [heqIdx]
    · cases h

private theorem exists_bad_step {v : ℕ} (C T : Fin (v + 1) → GlE)
    (h0 : C 0 ≠ T 0) (hv : C ⟨v, Nat.lt_succ_self v⟩ = T ⟨v, Nat.lt_succ_self v⟩) :
    ∃ k : Fin v, C ⟨k.val, by omega⟩ ≠ T ⟨k.val, by omega⟩ ∧
      C ⟨k.val + 1, by omega⟩ = T ⟨k.val + 1, by omega⟩ := by
  induction v with
  | zero => exact absurd hv h0
  | succ v ih =>
    by_cases h1 : C ⟨v, by omega⟩ = T ⟨v, by omega⟩
    · obtain ⟨k, hk1, hk2⟩ := ih (fun i => C ⟨i.val, by omega⟩) (fun i => T ⟨i.val, by omega⟩) h0 h1
      exact ⟨⟨k.val, by omega⟩, hk1, hk2⟩
    · exact ⟨⟨v, Nat.lt_succ_self v⟩, h1, hv⟩

/-- **Multi-Round Sumcheck Soundness Bridge (`kvProveSumcheck_exists_badRound`):**
    If `KVProve.verifySumcheck tr v claimedSum proof = some (rs, finalClaim, tr')` accepts,
    and `claimedSum` disagrees with the true boolean-hypercube sum of `g`, while `finalClaim`
    agrees with `g` evaluated at the transcript challenges `rs`, then at least one round `k < v`
    hit `Alg.BadRound` at challenge `rs[k]`. -/
theorem kvProveSumcheck_exists_badRound
    {v : ℕ} {g : (Fin v → GlE) → GlE} (hg : Alg.DegLE (fun _ => 2) g)
    (tr : KVProve.Transcript) (claimedSum : OnBytes.E) (proof : KVProve.SumcheckProof)
    (rs : Array OnBytes.E) (finalClaim : OnBytes.E) (tr' : KVProve.Transcript)
    (hver : KVProve.verifySumcheck tr v claimedSum proof = some (rs, finalClaim, tr'))
    (hrs : rs.size = v)
    (hfalse : onBytesEToGlE claimedSum ≠ ∑ x : Fin v → Bool, g (fun i => if x i then 1 else 0))
    (hfinal : onBytesEToGlE finalClaim = g (fun i => onBytesEToGlE (rs[i.val]'(by omega)))) :
    ∃ k : Fin v,
      let z : Fin v → GlE := fun j =>
        if h : j.val < k.val then onBytesEToGlE (rs[j.val]'(by omega)) else 0
      let rest : List (Fin v) := (List.finRange v).drop (k.val + 1)
      let poly := proof.rounds.getD k.val KVProve.RoundPoly.zero
      let claimK : GlE :=
        if h0 : k.val = 0 then onBytesEToGlE claimedSum
        else (roundPolyToPoly (proof.rounds.getD (k.val - 1) KVProve.RoundPoly.zero)).eval
               (onBytesEToGlE (rs[k.val - 1]'(by omega)))
      Alg.BadRound (fun _ _ => (1 : GlE)) g k rest z claimK
        (fun r => (roundPolyToPoly poly).eval r)
        (onBytesEToGlE (rs[k.val]'(by omega))) := by
  unfold KVProve.verifySumcheck at hver
  split at hver
  · rename_i hszEq
    have hProofSz : proof.rounds.size = v := beq_iff_eq.mp hszEq
    have hLoop := verifySumcheckLoop_finalClaim proof.rounds.toList tr claimedSum #[] rs
      finalClaim tr' hver
    rcases hLoop with ⟨_, hnil, hlast⟩
    let zOf : Fin (v + 1) → Fin v → GlE := fun m j =>
      if h : j.val < m.val then onBytesEToGlE (rs[j.val]'(by omega)) else 0
    let T : Fin (v + 1) → GlE := fun m =>
      Alg.sumOutL (fun _ _ => (1 : GlE)) ((List.finRange v).drop m.val) g (zOf m)
    let C : Fin (v + 1) → GlE := fun m =>
      if h0 : m.val = 0 then onBytesEToGlE claimedSum
      else (roundPolyToPoly (proof.rounds.getD (m.val - 1) KVProve.RoundPoly.zero)).eval
             (onBytesEToGlE (rs[m.val - 1]'(by omega)))
    have hC0 : C 0 ≠ T 0 := by
      simp only [C, T, Fin.val_zero, ↓reduceDIte, List.drop_zero]
      change onBytesEToGlE claimedSum ≠ Alg.sumOutL Alg.plainW (List.finRange v) g (zOf 0)
      have hplain := Alg.sumOutL_plain (K := GlE) (List.finRange v)
        (List.nodup_finRange v) (fun i => List.mem_finRange i) g (zOf 0)
      rw [hplain]
      exact hfalse
    have hCv : C ⟨v, Nat.lt_succ_self v⟩ = T ⟨v, Nat.lt_succ_self v⟩ := by
      have hTv : T ⟨v, Nat.lt_succ_self v⟩ = g (fun i => onBytesEToGlE (rs[i.val]'(by omega))) := by
        have hdrop : (List.finRange v).drop v = [] := by
          rw [List.drop_eq_nil_iff]; simp
        simp only [T, hdrop, Alg.sumOutL]
        congr 1; funext i
        simp [zOf, i.isLt]
      rw [hTv, ← hfinal]
      by_cases hv0 : v = 0
      · subst hv0
        simp only [C, ↓reduceDIte]
        have hnilList : proof.rounds.toList = [] := by
          rw [List.eq_nil_iff_length_eq_zero]; simp [hProofSz]
        rw [hnil hnilList]
      · simp only [C, hv0, ↓reduceDIte]
        have hneList : proof.rounds.toList ≠ [] := by
          intro h; have := congrArg List.length h; simp [hProofSz] at this; omega
        obtain ⟨hlt, hfc⟩ := hlast hneList
        rw [hfc, readE_roundPoly_eval]
        have hpoly : proof.rounds.getD (v - 1) KVProve.RoundPoly.zero =
            proof.rounds.toList.getLast hneList := by
          rw [List.getLast_eq_getElem]
          simp [Array.getD, hProofSz, show v - 1 < v by omega]
        have hidx : rs[v - 1]'(by omega) =
            rs[(#[] : Array OnBytes.E).size + proof.rounds.toList.length - 1]'hlt := by
          congr 1
          simp [hProofSz]
        rw [hpoly, hidx]
    obtain ⟨k, hk1, hk2⟩ := exists_bad_step C T hC0 hCv
    refine ⟨k, ?_, ?_⟩
    · have hdrop : (List.finRange v).drop k.val = k :: (List.finRange v).drop (k.val + 1) := by
        have hlt : k.val < (List.finRange v).length := by simp [k.isLt]
        rw [List.drop_eq_getElem_cons hlt]
        simp [List.getElem_finRange]
      simpa only [C, T, zOf, hdrop] using hk1
    · have hupd : Function.update (zOf ⟨k.val, by omega⟩) k (onBytesEToGlE (rs[k.val]'(by omega))) =
          zOf ⟨k.val + 1, by omega⟩ := by
        funext j
        by_cases hjk : j = k
        · subst hjk
          simp [Function.update, zOf]
        · have hne : j.val ≠ k.val := fun h => hjk (Fin.ext h)
          simp only [Function.update, hjk, ↓reduceDIte, zOf]
          have hiff : j.val < k.val ↔ j.val < k.val + 1 := by omega
          by_cases hlt : j.val < k.val
          · simp [hlt, hiff.mp hlt]
          · simp [hlt, show ¬ (j.val < k.val + 1) by omega]
      rw [hupd]
      simpa only [C, T, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceDIte,
        Nat.add_sub_cancel] using hk2
  · cases hver

/-! ## 3. LogUp Lookup Bridge (`KVProve.Lookup.verifyLogUp` ↔ `Alg.Lookup`) -/

/-- Compress a pair `(x, y) : OnBytes.E × OnBytes.E` into `GlE` via challenge `β`: `x + β · y`. -/
def compressPairGlE (beta : GlE) (p : OnBytes.E × OnBytes.E) : GlE :=
  onBytesEToGlE p.1 + beta * onBytesEToGlE p.2

/-- Exact LogUp rational-sum identity over `GlE` with nonzero denominators. -/
def LogUpRationalEq (beta gamma : GlE)
    (tablePairs lookupPairs : Array (OnBytes.E × OnBytes.E)) (mults : Array Nat) : Prop :=
  (∀ i : Fin lookupPairs.size, gamma - compressPairGlE beta lookupPairs[i] ≠ 0) ∧
  (∀ j : Fin tablePairs.size, gamma - compressPairGlE beta tablePairs[j] ≠ 0) ∧
  (∑ i : Fin lookupPairs.size, (gamma - compressPairGlE beta lookupPairs[i])⁻¹) =
    (∑ j : Fin tablePairs.size,
      ((mults.getD j.val 0 : ℕ) : GlE) * (gamma - compressPairGlE beta tablePairs[j])⁻¹)

/-- Bad `γ` event for LogUp: some compressed lookup key is absent from the compressed table,
    yet the LogUp rational-sum identity holds at `γ`. -/
def BadLogUpGamma (beta : GlE)
    (tablePairs lookupPairs : Array (OnBytes.E × OnBytes.E)) (mults : Array Nat)
    (gamma : GlE) : Prop :=
  (∃ i : Fin lookupPairs.size, ∀ j : Fin tablePairs.size,
    compressPairGlE beta lookupPairs[i] ≠ compressPairGlE beta tablePairs[j]) ∧
  LogUpRationalEq beta gamma tablePairs lookupPairs mults

/-- Pair-compression collision event for `β`: two distinct `(GlE × GlE)` pairs collide under `x + β·y`. -/
def BadLogUpBeta (tablePairs lookupPairs : Array (OnBytes.E × OnBytes.E)) (beta : GlE) : Prop :=
  ∃ (i : Fin lookupPairs.size) (j : Fin tablePairs.size),
    (onBytesEToGlE lookupPairs[i].1 ≠ onBytesEToGlE tablePairs[j].1 ∨
     onBytesEToGlE lookupPairs[i].2 ≠ onBytesEToGlE tablePairs[j].2) ∧
    compressPairGlE beta lookupPairs[i] = compressPairGlE beta tablePairs[j]

private theorem natDegree_prod_X_sub_C_le {ι : Type*} (s : Finset ι) (f : ι → GlE) :
    (∏ i ∈ s, (X - C (f i))).natDegree ≤ s.card := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.card_insert_of_notMem ha]
    exact le_trans (natDegree_mul_le) (by
      have h1 : (X - C (f a)).natDegree ≤ 1 := by simp
      omega)

private theorem derivative_prod_X_sub_C {ι : Type*} [DecidableEq ι] (s : Finset ι) (f : ι → GlE) :
    Polynomial.derivative (∏ i ∈ s, (X - C (f i))) =
      ∑ i ∈ s, ∏ j ∈ s.erase i, (X - C (f j)) := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Polynomial.derivative_mul, Polynomial.derivative_X_sub_C, one_mul,
        ih, Finset.sum_insert ha, Finset.erase_insert ha, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun i hi => ?_
    have hne : a ≠ i := fun h => ha (h ▸ hi)
    rw [Finset.erase_insert_of_ne hne, Finset.prod_insert (by simp [ha])]

/-- **Bad-`γ` Cardinality Bound (`kvProveLogUp_badGamma_card_le`):**
    Paralleling `Alg.Lookup.count_badAlpha_le`, when `lookupPairs.size < Code.pGold` and every
    table multiplicity is `< Code.pGold` (avoiding characteristic-`p` cancellation), at most
    `lookupPairs.size + tablePairs.size` values of `γ : GlE` satisfy `BadLogUpGamma`. -/
theorem kvProveLogUp_badGamma_card_le (beta : GlE)
    (tablePairs lookupPairs : Array (OnBytes.E × OnBytes.E)) (mults : Array Nat)
    (hL : lookupPairs.size < Code.pGold)
    (hM : ∀ j : Fin tablePairs.size, mults.getD j.val 0 < Code.pGold) :
    Nat.card { gamma : GlE // BadLogUpGamma beta tablePairs lookupPairs mults gamma } ≤
      lookupPairs.size + tablePairs.size := by
  classical
  let a : Fin lookupPairs.size → GlE := fun i => compressPairGlE beta lookupPairs[i]
  let b : Fin tablePairs.size → GlE := fun j => compressPairGlE beta tablePairs[j]
  by_cases hmiss : ∃ i0 : Fin lookupPairs.size, ∀ j : Fin tablePairs.size, a i0 ≠ b j
  · rcases hmiss with ⟨i0, hi0⟩
    let P : GlE[X] := ∏ i : Fin lookupPairs.size, (X - C (a i))
    let Q : GlE[X] := ∏ j : Fin tablePairs.size, (X - C (b j))
    let lhsPoly : GlE[X] := (∑ i : Fin lookupPairs.size,
      ∏ i' ∈ Finset.univ.erase i, (X - C (a i'))) * Q
    let rhsPoly : GlE[X] := P * (∑ j : Fin tablePairs.size,
      C ((mults.getD j.val 0 : ℕ) : GlE) * ∏ j' ∈ Finset.univ.erase j, (X - C (b j')))
    let D : GlE[X] := lhsPoly - rhsPoly
    -- 1. Degree bound: D.natDegree ≤ lookupPairs.size + tablePairs.size
    have hDegP : P.natDegree ≤ lookupPairs.size := by
      simp [P, natDegree_prod_X_sub_C_le Finset.univ a]
    have hDegQ : Q.natDegree ≤ tablePairs.size := by
      simp [Q, natDegree_prod_X_sub_C_le Finset.univ b]
    have hDegLhs : lhsPoly.natDegree ≤ lookupPairs.size + tablePairs.size := by
      refine le_trans natDegree_mul_le ?_
      have hsum : (∑ i : Fin lookupPairs.size,
          ∏ i' ∈ Finset.univ.erase i, (X - C (a i'))).natDegree ≤ lookupPairs.size := by
        refine natDegree_sum_le_of_forall_le _ _ fun i _ => ?_
        exact le_trans (natDegree_prod_X_sub_C_le _ a) (by
          rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_fin]; omega)
      omega
    have hDegRhs : rhsPoly.natDegree ≤ lookupPairs.size + tablePairs.size := by
      refine le_trans natDegree_mul_le ?_
      have hsum : (∑ j : Fin tablePairs.size,
          C ((mults.getD j.val 0 : ℕ) : GlE) *
            ∏ j' ∈ Finset.univ.erase j, (X - C (b j'))).natDegree ≤ tablePairs.size := by
        refine natDegree_sum_le_of_forall_le _ _ fun j _ => ?_
        exact le_trans (natDegree_C_mul_le _ _) (le_trans (natDegree_prod_X_sub_C_le _ b) (by
          rw [Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_fin]; omega))
      omega
    have hDegD : D.natDegree ≤ lookupPairs.size + tablePairs.size :=
      le_trans (natDegree_sub_le _ _) (max_le hDegLhs hDegRhs)
    -- 2. Nonzero: D ≠ 0, proved by multiplicity of (X - C (a i0))
    have hDne : D ≠ 0 := by
      intro hDz
      have hEq : lhsPoly = rhsPoly := sub_eq_zero.mp hDz
      let S : Finset (Fin lookupPairs.size) := Finset.univ.filter (fun i => a i = a i0)
      let T : Finset (Fin lookupPairs.size) := Finset.univ.filter (fun i => a i ≠ a i0)
      have hdisj : Disjoint S T := Finset.disjoint_filter.mpr fun _ _ h1 h2 => h2 h1
      have hunion : S ∪ T = Finset.univ := Finset.filter_union_filter_not_eq _ _
      let k := S.card
      have hk_pos : 0 < k := Finset.card_pos.mpr ⟨i0, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩⟩
      have hk_lt : k < Code.pGold := lt_of_le_of_lt
        (by simpa [k] using Finset.card_le_univ S) hL
      let R : GlE[X] := ∏ i ∈ T, (X - C (a i))
      have hP_fac : P = (X - C (a i0)) ^ k * R := by
        dsimp only [P, R]
        rw [← hunion, Finset.prod_union hdisj]
        congr 1
        have hconst : ∏ i ∈ S, (X - C (a i)) = ∏ _i ∈ S, (X - C (a i0)) :=
          Finset.prod_congr rfl fun i hi => by
            rw [(Finset.mem_filter.mp hi).2]
        rw [hconst, Finset.prod_const]
      have hLhs_eq : lhsPoly = Polynomial.derivative P * Q := by
        dsimp only [lhsPoly, P]
        rw [derivative_prod_X_sub_C]
      have hDerivP : Polynomial.derivative P =
          (X - C (a i0)) ^ (k - 1) *
            (C (k : GlE) * R + (X - C (a i0)) * Polynomial.derivative R) := by
        rw [hP_fac, Polynomial.derivative_mul, Polynomial.derivative_pow,
            Polynomial.derivative_X_sub_C, mul_one]
        have hk1 : k = (k - 1) + 1 := (Nat.sub_add_cancel hk_pos).symm
        conv_rhs => rw [mul_add]
        have hpow : (X - C (a i0)) ^ k = (X - C (a i0)) ^ (k - 1) * (X - C (a i0)) := by
          conv_lhs => rw [hk1, pow_succ]
        rw [hpow]
        simp only [Polynomial.C_eq_natCast]
        ring
      -- (X - C (a i0))^k divides rhsPoly, hence divides lhsPoly
      have hPow_dvd_rhs : (X - C (a i0)) ^ k ∣ rhsPoly := by
        dsimp only [rhsPoly]
        rw [hP_fac, mul_assoc]
        exact dvd_mul_right _ _
      have hPow_dvd_lhs : (X - C (a i0)) ^ k ∣ lhsPoly := hEq ▸ hPow_dvd_rhs
      rw [hLhs_eq, hDerivP, mul_assoc] at hPow_dvd_lhs
      have hPow_ne : (X - C (a i0)) ^ (k - 1) ≠ 0 := pow_ne_zero _ (X_sub_C_ne_zero _)
      have hk1 : (X - C (a i0)) ^ k = (X - C (a i0)) ^ (k - 1) * (X - C (a i0)) := by
        conv_lhs => rw [← Nat.sub_add_cancel hk_pos, pow_succ]
      rw [hk1] at hPow_dvd_lhs
      have hX_dvd : (X - C (a i0)) ∣
          (C (k : GlE) * R + (X - C (a i0)) * Polynomial.derivative R) * Q :=
        (mul_dvd_mul_iff_left hPow_ne).mp hPow_dvd_lhs
      have heval0 : ((C (k : GlE) * R + (X - C (a i0)) * Polynomial.derivative R) * Q).eval (a i0) = 0 := by
        rcases hX_dvd with ⟨w, hw⟩
        rw [hw, eval_mul, eval_sub, eval_X, eval_C, sub_self, zero_mul]
      simp only [eval_mul, eval_add, eval_C, eval_sub, eval_X, sub_self, zero_mul, add_zero] at heval0
      have hk_ne : (k : GlE) ≠ 0 := by
        intro h
        have hd := (CharP.cast_eq_zero_iff GlE Code.pGold k).mp h
        exact absurd (Nat.le_of_dvd hk_pos hd) (by omega)
      have hR_ne : R.eval (a i0) ≠ 0 := by
        dsimp only [R]
        rw [eval_prod]
        exact Finset.prod_ne_zero_iff.mpr fun i hi => by
          simp only [eval_sub, eval_X, eval_C]
          exact sub_ne_zero.mpr (Finset.mem_filter.mp hi).2.symm
      have hQ_ne : Q.eval (a i0) ≠ 0 := by
        dsimp only [Q]
        rw [eval_prod]
        exact Finset.prod_ne_zero_iff.mpr fun j _ => by
          simp only [eval_sub, eval_X, eval_C]
          exact sub_ne_zero.mpr (hi0 j)
      exact mul_ne_zero (mul_ne_zero hk_ne hR_ne) hQ_ne heval0
    -- 3. Every gamma with BadLogUpGamma is a root of D
    refine le_trans (Alg.count_mono fun gamma hbad => ?_) (Alg.count_roots_le hDne hDegD)
    rcases hbad with ⟨_, hdenL, hdenT, hsum⟩
    have hP_eval : P.eval gamma = ∏ i : Fin lookupPairs.size, (gamma - a i) := by
      simp [P, eval_prod]
    have hQ_eval : Q.eval gamma = ∏ j : Fin tablePairs.size, (gamma - b j) := by
      simp [Q, eval_prod]
    have hLhs_eval : lhsPoly.eval gamma =
        (∑ i : Fin lookupPairs.size, (gamma - a i)⁻¹) * (P.eval gamma * Q.eval gamma) := by
      simp only [lhsPoly, eval_mul, eval_finset_sum, eval_prod, eval_sub, eval_X, eval_C]
      rw [Finset.sum_mul, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [hP_eval, ← Finset.mul_prod_erase Finset.univ (fun i' => gamma - a i') (Finset.mem_univ i)]
      have hne : gamma - a i ≠ 0 := hdenL i
      field_simp [hne]
    have hRhs_eval : rhsPoly.eval gamma =
        (∑ j : Fin tablePairs.size, ((mults.getD j.val 0 : ℕ) : GlE) * (gamma - b j)⁻¹) *
          (P.eval gamma * Q.eval gamma) := by
      simp only [rhsPoly, eval_mul, eval_finset_sum, eval_C, eval_prod, eval_sub, eval_X]
      rw [Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hQ_eval, ← Finset.mul_prod_erase Finset.univ (fun j' => gamma - b j') (Finset.mem_univ j)]
      have hne : gamma - b j ≠ 0 := hdenT j
      field_simp [hne]
    simp only [D, eval_sub, hLhs_eval, hRhs_eval]
    rw [hsum, sub_self]
  · rw [Alg.count_eq_zero fun gamma hbad => hmiss hbad.1]
    exact Nat.zero_le _

/-- **Bad-`β` Cardinality Bound (`kvProveLogUp_badBeta_card_le`):**
    At most `lookupPairs.size * tablePairs.size` values of `β : GlE` cause a pair collision. -/
theorem kvProveLogUp_badBeta_card_le
    (tablePairs lookupPairs : Array (OnBytes.E × OnBytes.E)) :
    Nat.card { beta : GlE // BadLogUpBeta tablePairs lookupPairs beta } ≤
      lookupPairs.size * tablePairs.size := by
  classical
  let badAt (i : Fin lookupPairs.size) (j : Fin tablePairs.size) (beta : GlE) : Prop :=
    (onBytesEToGlE lookupPairs[i].1 ≠ onBytesEToGlE tablePairs[j].1 ∨
     onBytesEToGlE lookupPairs[i].2 ≠ onBytesEToGlE tablePairs[j].2) ∧
    compressPairGlE beta lookupPairs[i] = compressPairGlE beta tablePairs[j]
  have hsub : ∀ beta : GlE, BadLogUpBeta tablePairs lookupPairs beta →
      ∃ p : Fin lookupPairs.size × Fin tablePairs.size, badAt p.1 p.2 beta := by
    intro beta ⟨i, j, h⟩; exact ⟨(i, j), h⟩
  let S : Finset GlE := Finset.univ.filter (BadLogUpBeta tablePairs lookupPairs)
  have hcard : Nat.card { beta : GlE // BadLogUpBeta tablePairs lookupPairs beta } = S.card := by
    rw [Nat.card_eq_fintype_card, Fintype.card_subtype]
  rw [hcard]
  have hS_sub : S ⊆ Finset.univ.biUnion
      (fun p : Fin lookupPairs.size × Fin tablePairs.size =>
        Finset.univ.filter (badAt p.1 p.2)) := by
    intro beta hbeta
    rw [Finset.mem_filter] at hbeta
    obtain ⟨p, hp⟩ := hsub beta hbeta.2
    exact Finset.mem_biUnion.mpr ⟨p, Finset.mem_univ p, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hp⟩⟩
  refine le_trans (Finset.card_le_card hS_sub) ?_
  refine le_trans Finset.card_biUnion_le ?_
  have hpair : ∀ p : Fin lookupPairs.size × Fin tablePairs.size,
      (Finset.univ.filter (badAt p.1 p.2)).card ≤ 1 := by
    intro ⟨i, j⟩
    rw [Finset.card_le_one]
    intro β₁ h₁ β₂ h₂
    rcases (Finset.mem_filter.mp h₁).2 with ⟨hne, heq₁⟩
    rcases (Finset.mem_filter.mp h₂).2 with ⟨_, heq₂⟩
    unfold compressPairGlE at heq₁ heq₂
    by_cases hy : onBytesEToGlE lookupPairs[i].2 = onBytesEToGlE tablePairs[j].2
    · rw [hy] at heq₁
      have hx : onBytesEToGlE lookupPairs[i].1 = onBytesEToGlE tablePairs[j].1 :=
        add_right_cancel heq₁
      exact (hne.elim (fun h => h hx) (fun h => h hy)).elim
    · have hdiff : (β₁ - β₂) * (onBytesEToGlE lookupPairs[i].2 - onBytesEToGlE tablePairs[j].2) = 0 := by
        linear_combination heq₁ - heq₂
      have hyne : onBytesEToGlE lookupPairs[i].2 - onBytesEToGlE tablePairs[j].2 ≠ 0 :=
        sub_ne_zero.mpr hy
      exact sub_eq_zero.mp ((mul_eq_zero.mp hdiff).resolve_right hyne)
  calc ∑ p : Fin lookupPairs.size × Fin tablePairs.size,
        (Finset.univ.filter (badAt p.1 p.2)).card
      ≤ ∑ _p : Fin lookupPairs.size × Fin tablePairs.size, 1 :=
        Finset.sum_le_sum fun p _ => hpair p
    _ = lookupPairs.size * tablePairs.size := by
        simp [Fintype.card_prod]

/-- **LogUp Soundness Bridge (`kvProveLogUp_soundness`):**
    If `KVProve.verifyLogUp tr tablePairs lookupPairs proof = some tr'` accepts, both
    underlying sumchecks yield their true rational sums (no sumcheck bad round), and the
    derived challenges `(β, γ)` avoid `BadLogUpBeta` and `BadLogUpGamma`, then every lookup
    pair `(x_i, y_i)` appears in `tablePairs` (in `GlE × GlE`).
    Parallels `Alg.Lookup.forall_key_in_table`. -/
theorem kvProveLogUp_soundness
    (tr : KVProve.Transcript) (tablePairs lookupPairs : Array (OnBytes.E × OnBytes.E))
    (proof : KVProve.LogUpProof) (tr' : KVProve.Transcript)
    (hver : KVProve.verifyLogUp tr tablePairs lookupPairs proof = some tr')
    (hL : lookupPairs.size < Code.pGold)
    (hM : ∀ j : Fin tablePairs.size, proof.multiplicities.getD j.val 0 < Code.pGold)
    (hSumEq :
      let (beta, gamma, _) :=
        KVProve.logupChallenges tr tablePairs lookupPairs proof.multiplicities
      LogUpRationalEq (onBytesEToGlE beta) (onBytesEToGlE gamma)
        tablePairs lookupPairs proof.multiplicities)
    (hNoBadBeta :
      let (beta, _, _) :=
        KVProve.logupChallenges tr tablePairs lookupPairs proof.multiplicities
      ¬ BadLogUpBeta tablePairs lookupPairs (onBytesEToGlE beta))
    (hNoBadGamma :
      let (beta, gamma, _) :=
        KVProve.logupChallenges tr tablePairs lookupPairs proof.multiplicities
      ¬ BadLogUpGamma (onBytesEToGlE beta) tablePairs lookupPairs proof.multiplicities
          (onBytesEToGlE gamma)) :
    ∀ i : Fin lookupPairs.size, ∃ j : Fin tablePairs.size,
      onBytesEToGlE lookupPairs[i].1 = onBytesEToGlE tablePairs[j].1 ∧
      onBytesEToGlE lookupPairs[i].2 = onBytesEToGlE tablePairs[j].2 := by
  dsimp only at hSumEq hNoBadBeta hNoBadGamma
  intro i
  have hcomp : ∃ j : Fin tablePairs.size,
      compressPairGlE (onBytesEToGlE (KVProve.logupChallenges tr tablePairs lookupPairs proof.multiplicities).1)
        lookupPairs[i] =
      compressPairGlE (onBytesEToGlE (KVProve.logupChallenges tr tablePairs lookupPairs proof.multiplicities).1)
        tablePairs[j] := by
    by_contra hno
    push Not at hno
    exact hNoBadGamma ⟨⟨i, hno⟩, hSumEq⟩
  rcases hcomp with ⟨j, hj⟩
  refine ⟨j, ?_⟩
  by_contra hne
  have hor : onBytesEToGlE lookupPairs[i].1 ≠ onBytesEToGlE tablePairs[j].1 ∨
      onBytesEToGlE lookupPairs[i].2 ≠ onBytesEToGlE tablePairs[j].2 := by
    tauto
  exact hNoBadBeta ⟨i, j, hor, hj⟩

/-! ## 4. Merkle Binding Bridge (`KVProve.MerkleTree.verifyPath` ↔ `Hash.MerklePure` & `Compile.MerkleList`) -/

/-- Exact syntactic agreement between `KVProve.foldMerklePath` and FlashProve's `Compile.climbF`. -/
theorem foldMerklePath_eq_climbF (cur : ByteArray) (idx : Nat) (sibs : List ByteArray) :
    KVProve.foldMerklePath cur idx sibs =
      Compile.climbF KVProve.merkleHashNode sibs idx cur := by
  induction sibs generalizing cur idx with
  | nil => rfl
  | cons sib rest ih =>
    rw [KVProve.foldMerklePath, Compile.climbF_cons]
    by_cases h : idx % 2 = 0
    · simp only [h, beq_self_eq_true, ↓reduceIte]
      exact ih _ _
    · have hbf : (idx % 2 == 0) = false := beq_false_of_ne h
      simp only [h, hbf, Bool.false_eq_true, ↓reduceIte]
      exact ih _ _

/-- A trace `tr` records every hash evaluation along a `KVProve.MerklePath` under an abstract
    `Merkle.OraclePair Ev X` (modeling BLAKE2b in the ROM) when the leaf query and every internal
    node query appear in `tr`. -/
def PathRecordedIn {EvT : Type} {Ev : Merkle.Events EvT ByteArray} {X : Type}
    (V : Merkle.OraclePair Ev X) (tr : List EvT)
    (leafInput : X) (leafHash root : ByteArray) (path : KVProve.MerklePath) : Prop :=
  (∃ e ∈ tr, V.leaf e = some (leafInput, leafHash)) ∧
  Compile.ClimbsIn V tr path.siblings.toList path.index leafHash root

/-- **Merkle Path Opening Bridge (`kvProveMerkle_opensIn`):**
    Any verified `KVProve.MerkleTree.verifyPath` whose hash calls are recorded in trace `tr`
    produces a `Merkle.OraclePair.OpensIn` witness at `Compile.posOf path.siblings.size path.index`. -/
theorem kvProveMerkle_opensIn
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray} {X : Type}
    (V : Merkle.OraclePair Ev X) (tr : List EvT)
    (leafInput : X) (leafHash root : ByteArray) (path : KVProve.MerklePath)
    (hver : KVProve.MerkleTree.verifyPath root leafHash path = true)
    (hrec : PathRecordedIn V tr leafInput leafHash root path) :
    V.OpensIn tr (Compile.posOf path.siblings.size path.index) leafInput root :=
  Compile.opensIn_of_climbsIn V hrec.1 path.siblings.size path.siblings.toList root
    (by simp) hrec.2

/-- **Merkle Binding Bridge (`kvProveMerkle_binding`):**
    Outside a hash collision event (`¬ Ev.HashEvent tr`), if two `KVProve.MerkleTree.verifyPath`
    proofs open the same depth `d` and column index `idx` under the same `root` with recorded
    hash queries in `tr`, then their underlying leaf preimages `x` and `x'` MUST be equal.
    Discharged in Milestone 4b directly via `Compile.opensIn_of_climbsIn` and
    `Merkle.OraclePair.eq_of_opensIn`. -/
theorem kvProveMerkle_binding
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray} {X : Type}
    (V : Merkle.OraclePair Ev X) (tr : List EvT)
    (hNoCol : ¬ Ev.HashEvent tr)
    (root leafHash₁ leafHash₂ : ByteArray)
    (x₁ x₂ : X) (path₁ path₂ : KVProve.MerklePath)
    (hDepth : path₁.siblings.size = path₂.siblings.size)
    (hIdx : path₁.index % 2 ^ path₁.siblings.size = path₂.index % 2 ^ path₂.siblings.size)
    (hver₁ : KVProve.MerkleTree.verifyPath root leafHash₁ path₁ = true)
    (hver₂ : KVProve.MerkleTree.verifyPath root leafHash₂ path₂ = true)
    (hrec₁ : PathRecordedIn V tr x₁ leafHash₁ root path₁)
    (hrec₂ : PathRecordedIn V tr x₂ leafHash₂ root path₂) :
    x₁ = x₂ := by
  have h1 := kvProveMerkle_opensIn V tr x₁ leafHash₁ root path₁ hver₁ hrec₁
  have h2 := kvProveMerkle_opensIn V tr x₂ leafHash₂ root path₂ hver₂ hrec₂
  rw [← hDepth] at hIdx
  have hpos : Compile.posOf path₁.siblings.size path₁.index =
      Compile.posOf path₁.siblings.size path₂.index :=
    Compile.posOf_congr path₁.siblings.size hIdx
  rw [← hDepth] at h2
  rw [← hpos] at h2
  exact V.eq_of_opensIn hNoCol h1 h2

/-! ## 5. Verified Imports of FlashProve Core Soundness Theorems (Smoke Checks for 4a) -/

#check @Alg.RoundFormat.count_bad_le
#check @Alg.Lookup.count_badAlpha_le
#check @Alg.Lookup.forall_key_in_table
#check @Cb.BCHKS46At
#check @Cb.BCHKS46RowsAt
#check @Merkle.OraclePair.eq_of_opensIn
#check @Compile.opensIn_of_climbsIn
#check @VerifiableInference.Desc.Plain.fold_chain
#check @TypedOracleCompiler.Compile.Batch.Cms.cmsRA_binding_at

end KVProve.Soundness
