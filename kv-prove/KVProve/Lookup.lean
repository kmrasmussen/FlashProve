import KVProve.Sumcheck
import IntegerModel.Model

/-!
# LogUp Lookup Arguments & Range Checks (`KVProve/Lookup.lean`)

Implements the LogUp rational-sum lookup argument over Goldilocks cubic extension `OnBytes.E`:
  `∑_i 1 / (γ - (x_i + β·y_i)) = ∑_j m_j / (γ - (t_{x,j} + β·t_{y,j}))`

- **Round 1 (Protocol Contract & Verifier):**
  - `LogUpProof` and `verifyLogUp`: draws random challenges `β, γ ∈ E` from `Transcript`,
    checks all denominators are nonzero, and verifies both LHS and RHS rational sums via
    `verifySumcheck`.
  - Specialized verifiers for `EX` softmax (`verifyExLogUp`), `SiLU` (`verifySiluLogUp`),
    12-bit clamp (`verifyClampLogUp`), and `fits16` range checks (`verifyFits16LogUp`).
- **Round 2 (Prover & Completeness Proof):**
  - `proveLogUp` and specialized provers (`proveExLogUp`, `proveSiluLogUp`, `proveClampLogUp`,
    `proveFits16LogUp`).
  - **Machine-checked theorem `logup_complete`** (zero `sorry`, standard axioms only):
    whenever `tablePairs` has no duplicates, every entry of `lookupPairs` appears in `tablePairs`,
    `lookupPairs.size < goldilocksP`, and all denominators are nonzero at the derived `(β, γ)`,
    `verifyLogUp` always accepts `proveLogUp`.
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Field Helpers & LogUp Statement Encoding -/

/-- Embed a `Nat` into `OnBytes.E` via `UInt64.ofNat (n % goldilocksP)`. -/
def natToE (n : Nat) : E :=
  ofF (UInt64.ofNat (n % goldilocksP))

/-- Encode an array of `(E × E)` pairs as bytes for transcript absorption. -/
def pairArrayToBytes (ps : Array (E × E)) : ByteArray :=
  ps.foldl (fun acc p => acc ++ eToBytes p.1 ++ eToBytes p.2) (u64ToLEBytes ps.size.toUInt64)

/-- Compute the LogUp denominator `γ - (x + β · y)` in `OnBytes.E`. -/
def logupDenom (beta gamma : E) (p : E × E) : E :=
  subE gamma (addE p.1 (mulE beta p.2))

/-- Absorb `(tablePairs, lookupPairs, multiplicities)` into `tr` and squeeze `(β, γ) ∈ E²`. -/
def logupChallenges (tr : Transcript) (tablePairs lookupPairs : Array (E × E))
    (multiplicities : Array Nat) : E × E × Transcript :=
  let tr1 := tr
    |>.absorbBytes "logup.table" (pairArrayToBytes tablePairs)
    |>.absorbBytes "logup.lookups" (pairArrayToBytes lookupPairs)
    |>.absorbBytes "logup.mults" (natArrayToBytes multiplicities)
  let (beta, tr2) := tr1.challengeE "logup.beta"
  let (gamma, tr3) := tr2.challengeE "logup.gamma"
  (beta, gamma, tr3)

/-- Build power-of-two padded `ones` and `lhsInvs` arrays for the LHS rational sum. -/
def buildLogUpLhsArrays (beta gamma : E) (lookupPairs : Array (E × E)) :
    Nat × Array E × Array E :=
  let v := if lookupPairs.size ≤ 1 then 0 else Nat.log2 (lookupPairs.size - 1) + 1
  let sz := 2 ^ v
  let ones := Array.ofFn (n := sz) fun ⟨i, _⟩ =>
    if i < lookupPairs.size then oneE else zeroE
  let invs := Array.ofFn (n := sz) fun ⟨i, _⟩ =>
    if h : i < lookupPairs.size then invE (logupDenom beta gamma (lookupPairs[i]'h)) else zeroE
  (v, ones, invs)

/-- Build power-of-two padded `mults` and `rhsInvs` arrays for the RHS rational sum. -/
def buildLogUpRhsArrays (beta gamma : E) (tablePairs : Array (E × E))
    (multiplicities : Array Nat) : Nat × Array E × Array E :=
  let v := if tablePairs.size ≤ 1 then 0 else Nat.log2 (tablePairs.size - 1) + 1
  let sz := 2 ^ v
  let mults := Array.ofFn (n := sz) fun ⟨j, _⟩ =>
    if j < tablePairs.size then natToE (multiplicities.getD j 0) else zeroE
  let invs := Array.ofFn (n := sz) fun ⟨j, _⟩ =>
    if h : j < tablePairs.size then invE (logupDenom beta gamma (tablePairs[j]'h)) else zeroE
  (v, mults, invs)

/-- Check that every LogUp denominator for `lookupPairs` and `tablePairs` is nonzero. -/
def logupDenomsNonZero (beta gamma : E) (tablePairs lookupPairs : Array (E × E)) : Bool :=
  (lookupPairs.all fun p => !isZeroE (logupDenom beta gamma p)) &&
  (tablePairs.all fun p => !isZeroE (logupDenom beta gamma p))

/-! ## 2. Round 1 — LogUp Proof Type & Verifier -/

/-- LogUp proof asserting every `(x_i, y_i) ∈ lookupPairs` belongs to `tablePairs`
    via the rational-sum identity `∑ 1/(γ - (x_i + β y_i)) = ∑ m_j/(γ - (t_{x,j} + β t_{y,j}))`. -/
structure LogUpProof where
  /-- Multiplicity `m_j` for each table entry `tablePairs[j]`. -/
  multiplicities : Array Nat
  /-- Common rational sum value over `OnBytes.E`. -/
  claimedSum : E
  /-- Sumcheck proof for `∑_i 1 · invE(γ - (x_i + β y_i)) == claimedSum`. -/
  lhsSumcheck : SumcheckProof
  /-- Sumcheck proof for `∑_j m_j · invE(γ - (t_{x,j} + β t_{y,j})) == claimedSum`. -/
  rhsSumcheck : SumcheckProof
  deriving Inhabited

/-- **Round 1 Verifier (`verifyLogUp`):** Verify the LogUp rational-sum identity over `OnBytes.E`
    using Fiat–Shamir challenges `β, γ` and two `verifySumcheck` checks. -/
def verifyLogUp (tr : Transcript) (tablePairs lookupPairs : Array (E × E))
    (proof : LogUpProof) : Option Transcript :=
  if proof.multiplicities.size != tablePairs.size then
    none
  else
    let (beta, gamma, tr1) := logupChallenges tr tablePairs lookupPairs proof.multiplicities
    if !logupDenomsNonZero beta gamma tablePairs lookupPairs then
      none
    else
      let (vL, onesPad, lhsInvsPad) := buildLogUpLhsArrays beta gamma lookupPairs
      let (vR, multsPad, rhsInvsPad) :=
        buildLogUpRhsArrays beta gamma tablePairs proof.multiplicities
      match verifySumcheck tr1 vL proof.claimedSum proof.lhsSumcheck with
      | none => none
      | some (rL, finalL, tr2) =>
        if finalL != mulE (evalMLE onesPad rL) (evalMLE lhsInvsPad rL) then
          none
        else
          match verifySumcheck tr2 vR proof.claimedSum proof.rhsSumcheck with
          | none => none
          | some (rR, finalR, tr3) =>
            if finalR != mulE (evalMLE multsPad rR) (evalMLE rhsInvsPad rR) then
              none
            else
              some tr3

/-! ## 3. Round 2 — LogUp Prover -/

/-- Count how many times `target` occurs in `xs`. -/
def countOccurrences (xs : Array (E × E)) (target : E × E) : Nat :=
  xs.foldl (fun acc p => if p == target then acc + 1 else acc) 0

/-- Compute the multiplicity vector `m_j = |{ i | lookupPairs[i] = tablePairs[j] }|`. -/
def computeMultiplicities (tablePairs lookupPairs : Array (E × E)) : Array Nat :=
  tablePairs.map (countOccurrences lookupPairs)

/-- **Round 2 Prover (`proveLogUp`):** Generate a `LogUpProof` for `lookupPairs ⊆ tablePairs`. -/
def proveLogUp (tr : Transcript) (tablePairs lookupPairs : Array (E × E)) :
    LogUpProof × Transcript :=
  let mults := computeMultiplicities tablePairs lookupPairs
  let (beta, gamma, tr1) := logupChallenges tr tablePairs lookupPairs mults
  let (_, onesPad, lhsInvsPad) := buildLogUpLhsArrays beta gamma lookupPairs
  let (_, multsPad, rhsInvsPad) := buildLogUpRhsArrays beta gamma tablePairs mults
  let claimedSum := innerProdE onesPad lhsInvsPad
  let (lhsSC, _, _, tr2) := proveSumcheck tr1 onesPad lhsInvsPad
  let (rhsSC, _, _, tr3) := proveSumcheck tr2 multsPad rhsInvsPad
  ({ multiplicities := mults
     claimedSum := claimedSum
     lhsSumcheck := lhsSC
     rhsSumcheck := rhsSC }, tr3)

/-! ## 4. Machine-Checked Completeness Theorem (`logup_complete`) -/

private theorem natToE_zero : natToE 0 = zeroE := rfl

private theorem natToE_one : natToE 1 = oneE := rfl

private theorem natToE_succ (k : Nat) (hk : k + 1 < goldilocksP) :
    natToE (k + 1) = addE (natToE k) oneE := by
  unfold natToE addE ofF oneE
  apply E.ext3
  · simp only [E.c0_mk3]
    apply UInt64.toNat_inj.1
    rw [toNat_addF]
    unfold goldilocksP at hk ⊢
    rw [Nat.mod_eq_of_lt hk, Nat.mod_eq_of_lt (by omega : k < 18446744069414584321)]
    have hlt1 : k + 1 < 2 ^ 64 := by omega
    have hlt2 : k < 2 ^ 64 := by omega
    have hU1 : (UInt64.ofNat (k + 1)).toNat = k + 1 := Nat.mod_eq_of_lt hlt1
    have hU2 : (UInt64.ofNat k).toNat = k := Nat.mod_eq_of_lt hlt2
    have h1 : (1 : UInt64).toNat = 1 := rfl
    rw [hU1, hU2, h1]
    omega
  · simp only [E.c1_mk3]; rfl
  · simp only [E.c2_mk3]; rfl

private theorem innerProdPrefix_pad_zero (a b : Array E) (n k : Nat)
    (hZero : ∀ i, n ≤ i → i < n + k → a.getD i zeroE = zeroE) :
    innerProdPrefix a b (n + k) = innerProdPrefix a b n := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hEq : n + (k + 1) = (n + k) + 1 := by omega
    rw [hEq]
    change addE (innerProdPrefix a b (n + k))
        (mulE (a.getD (n + k) zeroE) (b.getD (n + k) zeroE)) = innerProdPrefix a b n
    rw [hZero (n + k) (by omega) (by omega), mulE_zero_left, addE_zero_right]
    have hNorm : ∀ m, normE_canon (innerProdPrefix a b m) = innerProdPrefix a b m := by
      intro m
      cases m with
      | zero => exact normE_zeroE
      | succ m' => exact normE_addE _ _
    rw [hNorm, ih (fun i h1 h2 => hZero i h1 (by omega))]

/-- Sum of `f x` over a list `xs`, accumulated in `OnBytes.E`. -/
private def sumListE {α : Type} (f : α → E) : List α → E
  | [] => zeroE
  | x :: rest => addE (sumListE f rest) (mulE oneE (f x))

private theorem normE_sumListE {α : Type} (f : α → E) (xs : List α) :
    normE_canon (sumListE f xs) = sumListE f xs := by
  cases xs with
  | nil => exact normE_zeroE
  | cons _ _ => exact normE_addE _ _

/-- Sum of `natToE (count x) * f x` over a table list `ts`. -/
private def sumWeightedListE {α : Type} (w : α → Nat) (f : α → E) : List α → E
  | [] => zeroE
  | x :: rest => addE (sumWeightedListE w f rest) (mulE (natToE (w x)) (f x))

private theorem normE_sumWeightedListE {α : Type} (w : α → Nat) (f : α → E) (ts : List α) :
    normE_canon (sumWeightedListE w f ts) = sumWeightedListE w f ts := by
  cases ts with
  | nil => exact normE_zeroE
  | cons _ _ => exact normE_addE _ _

private theorem sumWeightedListE_zero {α : Type} (f : α → E) (ts : List α) :
    sumWeightedListE (fun _ => 0) f ts = zeroE := by
  induction ts with
  | nil => rfl
  | cons t rest ih =>
    simp only [sumWeightedListE, ih, natToE_zero, mulE_zero_left]
    rfl

private theorem sumWeightedListE_congr {α : Type} (w1 w2 : α → Nat) (f : α → E) (ts : List α)
    (h : ∀ t ∈ ts, w1 t = w2 t) :
    sumWeightedListE w1 f ts = sumWeightedListE w2 f ts := by
  induction ts with
  | nil => rfl
  | cons t rest ih =>
    simp only [sumWeightedListE]
    rw [h t (List.Mem.head _), ih (fun x hx => h x (List.Mem.tail _ hx))]

private theorem sumWeightedListE_inc {α : Type} [DecidableEq α]
    (w : α → Nat) (f : α → E) (ts : List α) (target : α)
    (hNodup : ts.Nodup) (hMem : target ∈ ts)
    (hBound : w target + 1 < goldilocksP) :
    sumWeightedListE (fun t => if t = target then w t + 1 else w t) f ts =
      addE (sumWeightedListE w f ts) (mulE oneE (f target)) := by
  induction ts with
  | nil => cases hMem
  | cons t rest ih =>
    simp only [List.nodup_cons] at hNodup
    rcases hNodup with ⟨hNotMem, hRestNodup⟩
    simp only [sumWeightedListE]
    by_cases hEq : t = target
    · subst hEq
      have hRestEq :
          sumWeightedListE (fun x => if x = t then w x + 1 else w x) f rest =
            sumWeightedListE w f rest := by
        apply sumWeightedListE_congr
        intro x hx
        have hne : x ≠ t := fun h => hNotMem (h ▸ hx)
        simp [hne]
      rw [hRestEq, if_pos rfl, natToE_succ (w t) hBound, mulE_addE_right, addE_assoc]
    · have hMemRest : target ∈ rest := by
        cases hMem with
        | head => exact absurd rfl hEq
        | tail _ h => exact h
      rw [if_neg hEq, ih hRestNodup hMemRest]
      rw [addE_assoc, addE_comm (mulE oneE (f target)) (mulE (natToE (w t)) (f t)), ← addE_assoc]

/-- List-based occurrence count matching `countOccurrences`. -/
private def countList {α : Type} [BEq α] (xs : List α) (target : α) : Nat :=
  xs.foldl (fun acc p => if p == target then acc + 1 else acc) 0

private theorem countList_foldl_shift {α : Type} [BEq α] (xs : List α) (target : α) (init : Nat) :
    xs.foldl (fun acc p => if p == target then acc + 1 else acc) init =
      init + countList xs target := by
  induction xs generalizing init with
  | nil => simp [countList]
  | cons x rest ih =>
    simp only [List.foldl_cons, countList]
    rw [ih, ih (if x == target then 1 else 0)]
    split <;> omega

private theorem countList_cons (x : E × E) (rest : List (E × E)) (target : E × E) :
    countList (x :: rest) target =
      (if target = x then countList rest target + 1 else countList rest target) := by
  change List.foldl (fun acc p => if p == target then acc + 1 else acc)
      (if x == target then 1 else 0) rest =
    if target = x then countList rest target + 1 else countList rest target
  rw [countList_foldl_shift]
  by_cases h : target = x
  · subst h
    have hbeq : (target == target) = true := beq_self_eq_true target
    rw [hbeq, if_pos rfl, if_pos rfl]
    omega
  · have hne : x ≠ target := fun h' => h h'.symm
    have hbeq : (x == target) = false := beq_false_of_ne hne
    rw [hbeq, if_neg Bool.false_ne_true, if_neg h]
    omega

private theorem countList_le_length {α : Type} [BEq α] (xs : List α) (target : α) :
    countList xs target ≤ xs.length := by
  induction xs with
  | nil => simp [countList]
  | cons x rest ih =>
    unfold countList
    simp only [List.foldl_cons, List.length_cons]
    rw [countList_foldl_shift]
    split <;> omega

private theorem countOccurrences_eq_countList (xs : Array (E × E)) (target : E × E) :
    countOccurrences xs target = countList xs.toList target := by
  unfold countOccurrences countList
  rw [← Array.foldl_toList]

private theorem logup_list_sum_eq (f : (E × E) → E)
    (ts xs : List (E × E))
    (hNodup : ts.Nodup)
    (hSub : ∀ p ∈ xs, p ∈ ts)
    (hLen : xs.length < goldilocksP) :
    sumListE f xs = sumWeightedListE (fun t => countList xs t) f ts := by
  induction xs with
  | nil =>
    simp only [sumListE]
    rw [sumWeightedListE_congr (fun t => countList [] t) (fun _ => 0) f ts (fun _ _ => rfl)]
    rw [sumWeightedListE_zero]
  | cons x rest ih =>
    have hSubRest : ∀ p ∈ rest, p ∈ ts := fun p hp => hSub p (List.Mem.tail _ hp)
    have hLenRest : rest.length < goldilocksP := by simp at hLen; omega
    have hMemX : x ∈ ts := hSub x (List.Mem.head _)
    have hCountBound : countList rest x + 1 < goldilocksP := by
      have hLe := countList_le_length rest x
      simp at hLen
      omega
    simp only [sumListE]
    rw [ih hSubRest hLenRest]
    rw [sumWeightedListE_congr (fun t => countList (x :: rest) t)
          (fun t => if t = x then countList rest t + 1 else countList rest t) f ts
          (fun t _ => countList_cons x rest t)]
    rw [sumWeightedListE_inc (fun t => countList rest t) f ts x hNodup hMemX hCountBound]

private theorem innerProdPrefix_eq_sumListE_take (f : (E × E) → E)
    (xs : Array (E × E)) (a b : Array E) (k : Nat) (hk : k ≤ xs.size)
    (ha : ∀ i, (hi : i < xs.size) → a.getD i zeroE = oneE)
    (hb : ∀ i, (hi : i < xs.size) → b.getD i zeroE = f (xs[i]'hi)) :
    innerProdPrefix a b k = sumListE f (xs.toList.take k).reverse := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hlt : k < xs.size := by omega
    have hTake : (xs.toList.take (k + 1)).reverse = (xs[k]'hlt) :: (xs.toList.take k).reverse := by
      have hLen : k < xs.toList.length := by simpa using hlt
      rw [List.take_succ_eq_append_getElem hLen, List.reverse_append]
      simp [Array.getElem_toList]
    rw [hTake]
    unfold innerProdPrefix sumListE
    rw [ih (by omega), ha k hlt, hb k hlt]

private theorem innerProdPrefix_eq_sumWeightedListE_take (w : (E × E) → Nat) (f : (E × E) → E)
    (ts : Array (E × E)) (a b : Array E) (k : Nat) (hk : k ≤ ts.size)
    (ha : ∀ i, (hi : i < ts.size) → a.getD i zeroE = natToE (w (ts[i]'hi)))
    (hb : ∀ i, (hi : i < ts.size) → b.getD i zeroE = f (ts[i]'hi)) :
    innerProdPrefix a b k = sumWeightedListE w f (ts.toList.take k).reverse := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hlt : k < ts.size := by omega
    have hTake : (ts.toList.take (k + 1)).reverse = (ts[k]'hlt) :: (ts.toList.take k).reverse := by
      have hLen : k < ts.toList.length := by simpa using hlt
      rw [List.take_succ_eq_append_getElem hLen, List.reverse_append]
      simp [Array.getElem_toList]
    rw [hTake]
    unfold innerProdPrefix sumWeightedListE
    rw [ih (by omega), ha k hlt, hb k hlt]

private theorem pow2_ge_size (n : Nat) :
    n ≤ 2 ^ (if n ≤ 1 then 0 else Nat.log2 (n - 1) + 1) := by
  by_cases h : n ≤ 1
  · simp [h]
  · rw [if_neg h]
    have hlog : n - 1 < 2 ^ (Nat.log2 (n - 1) + 1) :=
      (Nat.log2_lt (by omega)).mp (Nat.lt_succ_self _)
    omega

/-- **Machine-Checked Theorem (`logup_complete`):**
    If `tablePairs` has no duplicate entries, every entry of `lookupPairs` appears in `tablePairs`,
    `lookupPairs.size < goldilocksP`, and all denominators at the Fiat–Shamir `(β, γ)` are nonzero,
    then `verifyLogUp` ALWAYS accepts `proveLogUp` and returns the exact final transcript `tr'`. -/
theorem logup_complete (tr : Transcript)
    (tablePairs lookupPairs : Array (E × E))
    (hNodup : tablePairs.toList.Nodup)
    (hSub : ∀ p ∈ lookupPairs.toList, p ∈ tablePairs.toList)
    (hSize : lookupPairs.size < goldilocksP)
    (hDenoms :
      let mults := computeMultiplicities tablePairs lookupPairs
      let (beta, gamma, _) := logupChallenges tr tablePairs lookupPairs mults
      logupDenomsNonZero beta gamma tablePairs lookupPairs = true) :
    let (proof, tr') := proveLogUp tr tablePairs lookupPairs
    verifyLogUp tr tablePairs lookupPairs proof = some tr' := by
  dsimp only [proveLogUp, verifyLogUp, buildLogUpLhsArrays, buildLogUpRhsArrays]
  let mults := computeMultiplicities tablePairs lookupPairs
  have hMultsSize : mults.size = tablePairs.size := by
    simp [mults, computeMultiplicities]
  change (if (mults.size != tablePairs.size) = true then none else _) = _
  simp only [hMultsSize, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
  rcases hCh : logupChallenges tr tablePairs lookupPairs mults with ⟨beta, gamma, tr1⟩
  dsimp only [mults] at hDenoms
  rw [hCh] at hDenoms
  dsimp only at hDenoms
  simp only [hDenoms, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  let vL := if lookupPairs.size ≤ 1 then 0 else Nat.log2 (lookupPairs.size - 1) + 1
  let vR := if tablePairs.size ≤ 1 then 0 else Nat.log2 (tablePairs.size - 1) + 1
  let onesPad : Array E := Array.ofFn (n := 2 ^ vL) fun ⟨i, _⟩ =>
    if i < lookupPairs.size then oneE else zeroE
  let lhsInvsPad : Array E := Array.ofFn (n := 2 ^ vL) fun ⟨i, _⟩ =>
    if h : i < lookupPairs.size then invE (logupDenom beta gamma (lookupPairs[i]'h)) else zeroE
  let multsPad : Array E := Array.ofFn (n := 2 ^ vR) fun ⟨j, _⟩ =>
    if j < tablePairs.size then natToE (mults.getD j 0) else zeroE
  let rhsInvsPad : Array E := Array.ofFn (n := 2 ^ vR) fun ⟨j, _⟩ =>
    if h : j < tablePairs.size then invE (logupDenom beta gamma (tablePairs[j]'h)) else zeroE
  have hOnesSz : onesPad.size = 2 ^ vL := by simp [onesPad]
  have hLhsInvsSz : lhsInvsPad.size = 2 ^ vL := by simp [lhsInvsPad]
  have hMultsPadSz : multsPad.size = 2 ^ vR := by simp [multsPad]
  have hRhsInvsSz : rhsInvsPad.size = 2 ^ vR := by simp [rhsInvsPad]
  -- Core LogUp rational-sum identity: innerProdE onesPad lhsInvsPad = innerProdE multsPad rhsInvsPad
  have hLogUpEq : innerProdE onesPad lhsInvsPad = innerProdE multsPad rhsInvsPad := by
    unfold innerProdE
    rw [hOnesSz, hLhsInvsSz, hMultsPadSz, hRhsInvsSz, Nat.min_self, Nat.min_self]
    have hGeL : lookupPairs.size ≤ 2 ^ vL := pow2_ge_size lookupPairs.size
    have hGeR : tablePairs.size ≤ 2 ^ vR := pow2_ge_size tablePairs.size
    have hSplitL : 2 ^ vL = lookupPairs.size + (2 ^ vL - lookupPairs.size) := by omega
    have hSplitR : 2 ^ vR = tablePairs.size + (2 ^ vR - tablePairs.size) := by omega
    rw [hSplitL, innerProdPrefix_pad_zero onesPad lhsInvsPad lookupPairs.size (2 ^ vL - lookupPairs.size)
          (fun i hi1 hi2 => by
            have hlt : i < 2 ^ vL := by omega
            have hnot : ¬ (i < lookupPairs.size) := by omega
            simp [onesPad, Array.getD, hlt, hnot])]
    rw [hSplitR, innerProdPrefix_pad_zero multsPad rhsInvsPad tablePairs.size (2 ^ vR - tablePairs.size)
          (fun i hi1 hi2 => by
            have hlt : i < 2 ^ vR := by omega
            have hnot : ¬ (i < tablePairs.size) := by omega
            simp [multsPad, Array.getD, hlt, hnot])]
    let f : (E × E) → E := fun p => invE (logupDenom beta gamma p)
    have hLhsList :
        innerProdPrefix onesPad lhsInvsPad lookupPairs.size =
          sumListE f lookupPairs.toList.reverse := by
      have hTakeAll : lookupPairs.toList.take lookupPairs.size = lookupPairs.toList := by
        exact List.take_of_length_le (by simp)
      rw [← hTakeAll]
      exact innerProdPrefix_eq_sumListE_take f lookupPairs onesPad lhsInvsPad lookupPairs.size
        (Nat.le_refl _)
        (fun i hi => by
          have hlt : i < 2 ^ vL := Nat.lt_of_lt_of_le hi hGeL
          simp [onesPad, Array.getD, hlt, hi])
        (fun i hi => by
          have hlt : i < 2 ^ vL := Nat.lt_of_lt_of_le hi hGeL
          simp [lhsInvsPad, Array.getD, hlt, hi, f])
    have hRhsList :
        innerProdPrefix multsPad rhsInvsPad tablePairs.size =
          sumWeightedListE (fun t => countList lookupPairs.toList t) f tablePairs.toList.reverse := by
      have hTakeAll : tablePairs.toList.take tablePairs.size = tablePairs.toList := by
        exact List.take_of_length_le (by simp)
      rw [← hTakeAll]
      exact innerProdPrefix_eq_sumWeightedListE_take
        (fun t => countList lookupPairs.toList t) f tablePairs multsPad rhsInvsPad tablePairs.size
        (Nat.le_refl _)
        (fun i hi => by
          have hlt : i < 2 ^ vR := Nat.lt_of_lt_of_le hi hGeR
          simp [multsPad, mults, computeMultiplicities, Array.getD, hlt, hi,
                countOccurrences_eq_countList])
        (fun i hi => by
          have hlt : i < 2 ^ vR := Nat.lt_of_lt_of_le hi hGeR
          simp [rhsInvsPad, Array.getD, hlt, hi, f])
    rw [hLhsList, hRhsList]
    have hNodupRev : tablePairs.toList.reverse.Nodup := by
      have hRev : ∀ (ls : List (E × E)), ls.Nodup → ls.reverse.Nodup := by
        intro ls hls
        induction ls with
        | nil => simp
        | cons x xs ihx =>
          simp only [List.nodup_cons] at hls
          rw [List.reverse_cons, List.nodup_append]
          refine ⟨ihx hls.2, by simp, ?_⟩
          intro y hy z hz
          simp only [List.mem_singleton] at hz
          subst hz
          intro hEq
          subst hEq
          exact hls.1 (List.mem_reverse.mp hy)
      exact hRev tablePairs.toList hNodup
    have hSubRev : ∀ p ∈ lookupPairs.toList.reverse, p ∈ tablePairs.toList.reverse := by
      intro p hp
      rw [List.mem_reverse] at hp ⊢
      exact hSub p hp
    have hLenRev : lookupPairs.toList.reverse.length < goldilocksP := by
      simpa using hSize
    have hMain := logup_list_sum_eq f tablePairs.toList.reverse lookupPairs.toList.reverse
      hNodupRev hSubRev hLenRev
    rw [hMain]
    apply sumWeightedListE_congr
    intro t _
    -- countList on reversed list equals countList on original list
    have hCountRev : ∀ (ls : List (E × E)), countList ls.reverse t = countList ls t := by
      intro ls
      induction ls with
      | nil => rfl
      | cons a as ihas =>
        rw [List.reverse_cons]
        have hApp : ∀ (l1 l2 : List (E × E)),
            countList (l1 ++ l2) t = countList l1 t + countList l2 t := by
          intro l1 l2
          change List.foldl (fun acc p => if p == t then acc + 1 else acc) 0 (l1 ++ l2) =
            countList l1 t + countList l2 t
          rw [List.foldl_append, countList_foldl_shift]
          rfl
        rw [hApp, ihas, countList_cons a [] t, countList_cons a as t]
        have hNil : countList ([] : List (E × E)) t = 0 := rfl
        rw [hNil]
        split <;> omega
    exact hCountRev lookupPairs.toList
  -- Apply `sumcheck_complete` to both LHS and RHS sumchecks
  change
    (match verifySumcheck tr1 vL (innerProdE onesPad lhsInvsPad)
        (proveSumcheck tr1 onesPad lhsInvsPad).1 with
    | none => none
    | some (rL, finalL, tr2) =>
      if finalL != mulE (evalMLE onesPad rL) (evalMLE lhsInvsPad rL) then none
      else
        match verifySumcheck tr2 vR (innerProdE onesPad lhsInvsPad)
            (proveSumcheck (proveSumcheck tr1 onesPad lhsInvsPad).2.2.2 multsPad rhsInvsPad).1 with
        | none => none
        | some (rR, finalR, tr3) =>
          if finalR != mulE (evalMLE multsPad rR) (evalMLE rhsInvsPad rR) then none
          else some tr3) =
    some (proveSumcheck (proveSumcheck tr1 onesPad lhsInvsPad).2.2.2 multsPad rhsInvsPad).2.2.2
  have hSC1 := sumcheck_complete tr1 vL onesPad lhsInvsPad hOnesSz hLhsInvsSz
  rcases hP1 : proveSumcheck tr1 onesPad lhsInvsPad with ⟨lhsSC, rL, finalL, tr2⟩
  rw [hP1] at hSC1
  rw [hSC1.1]
  simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
  rw [hLogUpEq]
  have hSC2 := sumcheck_complete tr2 vR multsPad rhsInvsPad hMultsPadSz hRhsInvsSz
  rcases hP2 : proveSumcheck tr2 multsPad rhsInvsPad with ⟨rhsSC, rR, finalR, tr3⟩
  rw [hP2] at hSC2
  rw [hSC2.1]
  simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]

/-! ## 5. Specialized Non-Linearity & Range-Check LogUp Wrappers -/

/-- Deduplicate an array of `(Int × Int)` pairs while preserving order. -/
def dedupIntPairs (ps : Array (Int × Int)) : Array (Int × Int) :=
  ps.foldl (fun acc p => if acc.contains p then acc else acc.push p) #[]

/-- Check that an array of `(Int × Int)` pairs has no duplicates. -/
def noDupIntPairs (ps : Array (Int × Int)) : Bool :=
  (List.range ps.size).all fun i =>
    let pi := ps.getD i (0, 0)
    (List.range i).all fun j => ps.getD j (0, 0) != pi

/-- Convert `(Int × Int)` pairs into `(E × E)` pairs. -/
def intPairsToE (ps : Array (Int × Int)) : Array (E × E) :=
  ps.map fun p => (intToE p.1, intToE p.2)

/-- Full 256-entry 8-bit byte range table `[(0, 0), (1, 1), ..., (255, 255)]` for `fits16` LogUp. -/
def byteRangeTableE : Array (E × E) :=
  Array.ofFn (n := 256) fun ⟨i, _⟩ => (natToE i, natToE i)

/-- Full `EX` softmax table `[(0, EX[0]), ..., (L-1, EX[L-1]), (L, 0)]` for softmax LogUp. -/
def exTableE (tables : Tables) : Array (E × E) :=
  let n := tables.exponential.size
  Array.ofFn (n := n + 1) fun ⟨i, _⟩ =>
    if i < n then (natToE i, intToE (tables.exponential.entry i))
    else (natToE n, zeroE)

/-- Active sub-table LogUp proof for large keyed tables (`SiLU`, 12-bit clamp). -/
structure ActiveTableLogUpProof where
  activeTable : Array (Int × Int)
  logup : LogUpProof
  deriving Inhabited

/-- **Round 1 Verifier (`verifyExLogUp`):** Verify `(clampedDist, expVal)` pairs against
    `tables.exponential` via LogUp. -/
def verifyExLogUp (tr : Transcript) (tables : Tables)
    (pairs : Array (Int × Int)) (proof : LogUpProof) : Option Transcript :=
  verifyLogUp tr (exTableE tables) (intPairsToE pairs) proof

/-- **Round 2 Prover (`proveExLogUp`):** Prove `(clampedDist, expVal)` pairs against
    `tables.exponential` via LogUp. -/
def proveExLogUp (tr : Transcript) (tables : Tables)
    (pairs : Array (Int × Int)) : LogUpProof × Transcript :=
  proveLogUp tr (exTableE tables) (intPairsToE pairs)

/-- **Round 1 Verifier (`verifySiluLogUp`):** Verify `(key, siluVal)` pairs against `tables.silu`
    via LogUp over the verified active sub-table. -/
def verifySiluLogUp (tr : Transcript) (tables : Tables)
    (pairs : Array (Int × Int)) (proof : ActiveTableLogUpProof) : Option Transcript :=
  let tableOk :=
    noDupIntPairs proof.activeTable &&
    proof.activeTable.all fun (k, v) =>
      (-32768 ≤ k && k ≤ 32767) && (tables.silu.read k == v)
  if !tableOk then none
  else verifyLogUp tr (intPairsToE proof.activeTable) (intPairsToE pairs) proof.logup

/-- **Round 2 Prover (`proveSiluLogUp`):** Prove `(key, siluVal)` pairs against `tables.silu`. -/
def proveSiluLogUp (tr : Transcript) (pairs : Array (Int × Int)) :
    ActiveTableLogUpProof × Transcript :=
  let active := dedupIntPairs pairs
  let (lp, tr') := proveLogUp tr (intPairsToE active) (intPairsToE pairs)
  ({ activeTable := active, logup := lp }, tr')

/-- **Round 1 Verifier (`verifyClampLogUp`):** Verify `(wideVal, clampedVal)` pairs satisfy
    `clampedVal == clamp wideVal bound` via LogUp over the verified active sub-table. -/
def verifyClampLogUp (tr : Transcript) (bound : Int)
    (pairs : Array (Int × Int)) (proof : ActiveTableLogUpProof) : Option Transcript :=
  let tableOk :=
    noDupIntPairs proof.activeTable &&
    proof.activeTable.all fun (x, y) => y == clamp x bound
  if !tableOk then none
  else verifyLogUp tr (intPairsToE proof.activeTable) (intPairsToE pairs) proof.logup

/-- **Round 2 Prover (`proveClampLogUp`):** Prove `(wideVal, clampedVal)` pairs via LogUp. -/
def proveClampLogUp (tr : Transcript) (pairs : Array (Int × Int)) :
    ActiveTableLogUpProof × Transcript :=
  let active := dedupIntPairs pairs
  let (lp, tr') := proveLogUp tr (intPairsToE active) (intPairsToE pairs)
  ({ activeTable := active, logup := lp }, tr')

/-- Proof that every integer `x ∈ values` lies in `[-32768, 32767]` (`fits16`) via 8-bit limb
    decomposition `x + 32768 = 256 * hi + lo` with `(hi, hi), (lo, lo) ∈ byteRangeTableE`. -/
structure Fits16LogUpProof where
  limbsHi : Array Int
  limbsLo : Array Int
  logup : LogUpProof
  deriving Inhabited

/-- **Round 1 Verifier (`verifyFits16LogUp`):** Verify every `x ∈ values` satisfies `-32768 ≤ x ≤ 32767`
    using 8-bit limb decomposition + LogUp against `byteRangeTableE`. -/
def verifyFits16LogUp (tr : Transcript) (values : Array Int)
    (proof : Fits16LogUpProof) : Option Transcript :=
  if proof.limbsHi.size != values.size || proof.limbsLo.size != values.size then
    none
  else
    let reconOk := (List.range values.size).all fun i =>
      let x := values.getD i 0
      let hi := proof.limbsHi.getD i 0
      let lo := proof.limbsLo.getD i 0
      intToE (x + 32768) == addE (mulE (intToE 256) (intToE hi)) (intToE lo)
    if !reconOk then
      none
    else
      let lookupLimbs : Array (E × E) := Id.run do
        let mut arr : Array (E × E) := #[]
        for i in List.range values.size do
          let hiE := intToE (proof.limbsHi.getD i 0)
          let loE := intToE (proof.limbsLo.getD i 0)
          arr := arr.push (hiE, hiE)
          arr := arr.push (loE, loE)
        return arr
      verifyLogUp tr byteRangeTableE lookupLimbs proof.logup

/-- **Round 2 Prover (`proveFits16LogUp`):** Generate a `Fits16LogUpProof` for `values`. -/
def proveFits16LogUp (tr : Transcript) (values : Array Int) :
    Fits16LogUpProof × Transcript :=
  let limbsHi := values.map fun x => (x + 32768) / 256
  let limbsLo := values.map fun x => (x + 32768) % 256
  let lookupLimbs : Array (E × E) := Id.run do
    let mut arr : Array (E × E) := #[]
    for i in List.range values.size do
      let hiE := intToE (limbsHi.getD i 0)
      let loE := intToE (limbsLo.getD i 0)
      arr := arr.push (hiE, hiE)
      arr := arr.push (loE, loE)
    return arr
  let (lp, tr') := proveLogUp tr byteRangeTableE lookupLimbs
  ({ limbsHi, limbsLo, logup := lp }, tr')

end KVProve
