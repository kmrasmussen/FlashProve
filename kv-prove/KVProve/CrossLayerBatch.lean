import KVProve.Sumcheck
import KVProve.TraceCommit
import KVProve.CostModel

/-!
# Milestone 4.5-3 — Cross-Layer Batched Masked Sumchecks & NVLink Sync-Barrier Reduction
(`KVProve/CrossLayerBatch.lean`)

Mathlib-free, machine-checked implementation and Golden-Chain verification of **Cross-Layer
Batched Masked Sumchecks** (zero `sorry`, standard axioms only):

1. **Executable Cross-Layer Batched Masked Sumcheck:**
   - `LayerSumcheckClaim`, `LayerSumcheckWitness`, `CrossLayerMaskedSC`, `CrossLayerBatchProof`,
     `proveCrossLayerBatch`, `verifyCrossLayerBatch`.
   - Given `L` transformer layers each with a degree-2 multilinear inner-product claim
     `∑_{x ∈ {0,1}^v} a_ℓ(x) · b_ℓ(x) = S_ℓ`, Bob draws a random Fiat–Shamir RLC challenge
     `α ∈ E`, and Alice runs **one single `v`-round masked Sumcheck** (reusing `SumcheckProof`,
     `RoundPoly`, `sumcheckRoundChallenge`, `sumcheckRoundPoly`, `sumMaskPairPolys`, and
     `verifySumcheckLoop` from `KVProve/Sumcheck.lean`) for
     `G(x) = ∑_{ℓ=0}^{L-1} α^ℓ · a_ℓ(x) · b_ℓ(x)` with `∑_x G(x) = ∑_{ℓ=0}^{L-1} α^ℓ · S_ℓ`,
     collapsing `L · v` Sumcheck rounds & inter-GPU NVLink barriers down to **`v` rounds**
     — an exact **`L×` reduction (`32×` on 8B, `48×` on 400B, `80×` on 70B)**.
2. **3-Pillar Completeness (`crossLayerBatch_complete`):**
   - Honest `proveCrossLayerBatch` always passes `verifyCrossLayerBatch` and binds every
     layer's final MLE evaluations `(a_ℓ(r), b_ℓ(r))` at the shared random point `r ∈ E^v`.
3. **Extrinsic Layer 1 Online-Asymptotic-in-Depth-`L` Theorems:**
   - `exec_crossLayerBatch_rounds_eq_single`: `(proveCrossLayerBatch ...).1.maskedSC.proof.rounds.size = v`
     (strictly independent of `L`: `O(v)` vs. `Θ(L · v)`).
   - `exec_crossLayerBatch_rounds_lt_perLayer`: for `L ≥ 2, v ≥ 1`, batched rounds `v < L * v`.
   - `exec_crossLayerBatch_bytes_lt_perLayer`: for `L ≥ 2, v ≥ 1`, strict Sumcheck proof-byte reduction.
4. **Layer 2 Roofline Cluster Speedup Theorems (`8× H100` NVLink Sync-Barrier Reduction):**
   - `evalCrossLayerRooflineSession` reduces `scSyncRounds` from `N * L * 20` to `N * 20`.
   - `crossLayerRoofline_syncRounds_div_L`: exact `L×` NVLink barrier reduction.
   - `roofline_crossLayerBatch_commUs_strict_lt_multiGPU`: symbolic strict NVLink + wall-clock
     reduction for any multi-GPU cluster (`numGPUs ≥ 2, L ≥ 2, N ≥ 1`).
   - `roofline_crossLayerBatch_strict_lt_perLayer_8xH100`: exact `8× H100` Maverick 400B
     (`B = 1` and `B = 24`) strict wall-clock and `141,000 us` (`0.141 s`) NVLink sync savings.
5. **Executable Self-Test (`runCrossLayerSelfTests`):**
   - Honest 4-layer batched masked Sumcheck (`v = 4`: `4` rounds vs. `16` per-layer, `4×` win)
     passes; adversarial tampered layer-2 claim (`S_2 + oneE`) and tampered final evaluation
     are both rejected (`none`).
-/

namespace KVProve

open OnBytes
open IntegerTransformer

/-! ## 1. Cross-Layer Batched Masked Sumcheck Types & Byte-Size Model -/

/-- Public per-layer degree-2 multilinear inner-product claim:
    `∑_{x ∈ {0,1}^v} a_ℓ(x) · b_ℓ(x) = claimedSum`. -/
structure LayerSumcheckClaim where
  layerIdx : Nat
  claimedSum : E
  deriving Repr, DecidableEq, Inhabited

/-- Prover witness for a single layer's multilinear inner-product claim. -/
structure LayerSumcheckWitness where
  a : Array E
  b : Array E
  deriving Repr, DecidableEq, Inhabited

/-- Shared Zero-Knowledge Masked Sumcheck body reusing `SumcheckProof` from `KVProve/Sumcheck.lean`. -/
structure CrossLayerMaskedSC where
  /-- 32-byte commitment to the single shared random masking polynomial `h(X)`. -/
  maskPolyCommit : Digest
  /-- Handle to the committed masking polynomial slice inside `C_trace^(t)`. -/
  maskPolySlice : TraceSliceRef
  /-- Masked combined sum claim `combinedClaim + ρ · ∑ h(x)` in `E`. -/
  maskedClaim : E
  /-- Single `v`-round degree-2 Sumcheck proof (independent of depth `L`). -/
  proof : SumcheckProof
  /-- Final evaluation `h(r)` of the shared masking polynomial at `r ∈ E^v`. -/
  finalMaskEval : E
  deriving Inhabited

/-- Complete Cross-Layer Batched Masked Sumcheck proof across `L` transformer layers. -/
structure CrossLayerBatchProof where
  numLayers : Nat
  numVars : Nat
  /-- RLC-combined sum claim `∑_{ℓ=0}^{L-1} α^ℓ · S_ℓ`. -/
  combinedClaim : E
  /-- Single shared `v`-round masked Sumcheck proof (`maskedSC.proof.rounds.size = v`). -/
  maskedSC : CrossLayerMaskedSC
  /-- Final per-layer evaluations `a_ℓ(r)` at the shared random point `r ∈ E^v`. -/
  finalLayerEvalsA : Array E
  /-- Final per-layer evaluations `b_ℓ(r)` at the shared random point `r ∈ E^v`. -/
  finalLayerEvalsB : Array E
  deriving Inhabited

/-- Exact serialized byte size of a `CrossLayerBatchProof`:
    `32` B `maskPolyCommit` + `24` B `maskPolySlice` + `24` B `combinedClaim` +
    `24` B `maskedClaim` + `24` B `finalMaskEval` + `72 * v` B round polynomials +
    `48 * L` B final per-layer evaluations `(a_ℓ(r), b_ℓ(r))`. -/
def crossLayerBatchProofBytes (p : CrossLayerBatchProof) : Nat :=
  128 + 72 * p.maskedSC.proof.rounds.size + 48 * p.finalLayerEvalsA.size

/-- Total serialized byte size of `L` separate per-layer `MaskedSumcheckProof`s of `v` rounds each
    (matching `M32Spec.maskedSumcheckProofBytes = 152 + 72 * v`). -/
def perLayerMaskedSumcheckTotalBytes (numLayers numVars : Nat) : Nat :=
  numLayers * (152 + 72 * numVars)

/-! ## 2. Executable Cross-Layer Batched Masked Sumcheck Prover & Verifier -/

/-- Scale a degree-2 `RoundPoly` by a scalar `w ∈ OnBytes.E`. -/
def RoundPoly.scale (w : E) (p : RoundPoly) : RoundPoly :=
  { c0 := mulE w p.c0
    c1 := mulE w p.c1
    c2 := mulE w p.c2 }

/-- Compute the RLC linear combination `∑_{i=0}^{k-1} (pow · α^i) · xs[i]` in `OnBytes.E`. -/
def combineWeightedList (alpha pow : E) : List E → E
  | [] => zeroE
  | x :: rest => addE (mulE pow x) (combineWeightedList alpha (mulE pow alpha) rest)

/-- Compute the RLC linear combination of final layer products
    `∑_{i=0}^{k-1} (pow · α^i) · (a_i · b_i)` in `OnBytes.E`. -/
def combineWeightedPairs (alpha pow : E) : List (E × E) → E
  | [] => zeroE
  | (a, b) :: rest =>
    addE (mulE pow (mulE a b)) (combineWeightedPairs alpha (mulE pow alpha) rest)

/-- Zip two arrays of equal length into a list of pairs. -/
def zipEList : List E → List E → List (E × E)
  | a :: as, b :: bs => (a, b) :: zipEList as bs
  | _, _ => []

/-- Combined degree-2 round polynomial across all layers:
    `∑_{ℓ=0}^{L-1} (pow · α^ℓ) · sumcheckRoundPoly a_ℓ b_ℓ`. -/
def batchSumcheckRoundPolyList (alpha pow : E) : List LayerSumcheckWitness → RoundPoly
  | [] => RoundPoly.zero
  | w :: rest =>
    RoundPoly.add (RoundPoly.scale pow (sumcheckRoundPoly w.a w.b))
      (batchSumcheckRoundPolyList alpha (mulE pow alpha) rest)

/-- Fold a single layer witness `(a, b)` at challenge `r`. -/
def foldLayerWitness (r : E) (w : LayerSumcheckWitness) : LayerSumcheckWitness :=
  { a := foldLayerE w.a r, b := foldLayerE w.b r }

/-- Absorb `numLayers`, `numVars`, every layer's claimed sum, and `maskCommit` into `tr`. -/
def absorbLayerClaims (tr : Transcript) : List E → Transcript
  | [] => tr
  | s :: rest => absorbLayerClaims (tr.absorbE "clb.layerSum" s) rest

/-- Shared Fiat–Shamir transcript prefix for cross-layer RLC challenge `α`. -/
def crossLayerRLCChallenge (tr : Transcript) (numLayers numVars : Nat)
    (claimedSums : List E) (maskCommit : Digest) : E × Transcript :=
  let tr1 := tr
    |>.absorbBytes "clb.meta" (u64ToLEBytes numLayers.toUInt64 ++ u64ToLEBytes numVars.toUInt64)
  let tr2 := absorbLayerClaims tr1 claimedSums
  let tr3 := tr2.absorbBytes "clb.maskCommit" maskCommit
  tr3.challengeE "clb.alpha"

/-- Build honest `LayerSumcheckClaim`s from prover layer witnesses. -/
def honestLayerClaims (layers : Array LayerSumcheckWitness) : Array LayerSumcheckClaim :=
  Array.ofFn (n := layers.size) fun ⟨i, hi⟩ =>
    let w := layers[i]'hi
    { layerIdx := i, claimedSum := innerProdE w.a w.b }

/-- Recursive `v`-round prover loop for Cross-Layer Batched Masked Sumcheck.
    In each round, emits ONE degree-2 `RoundPoly` combining all `L` layers with the single
    shared masking polynomial `mask`, squeezes ONE challenge `r`, and folds all layers + `mask`. -/
def proveCrossLayerRec : Nat → Transcript → E → E → List LayerSumcheckWitness → Array E →
    (List RoundPoly × List E × List E × List E × E × Transcript)
  | 0, tr, _rho, _alpha, layers, mask =>
    let fAs := layers.map (fun w => w.a.getD 0 zeroE)
    let fBs := layers.map (fun w => w.b.getD 0 zeroE)
    ([], [], fAs, fBs, mask.getD 0 zeroE, tr)
  | v + 1, tr, rho, alpha, layers, mask =>
    let poly :=
      RoundPoly.add
        (batchSumcheckRoundPolyList alpha oneE layers)
        (sumMaskPairPolys rho mask (mask.size / 2))
    let (r, tr1) := sumcheckRoundChallenge tr poly
    let layers' := layers.map (foldLayerWitness r)
    let mask' := foldLayerE mask r
    let (restPolys, restRs, fAs, fBs, fM, trFinal) :=
      proveCrossLayerRec v tr1 rho alpha layers' mask'
    (poly :: restPolys, r :: restRs, fAs, fBs, fM, trFinal)

/-- **Executable Cross-Layer Batched Masked Sumcheck Prover (`proveCrossLayerBatch`):**
    Batches `L = layers.size` multilinear inner-product Sumchecks over `{0,1}^v` into ONE
    single `v`-round Zero-Knowledge Masked Sumcheck proof.
    Returns `(proof, r, finalCombinedVal, tr')`. -/
def proveCrossLayerBatch (tr : Transcript) (v : Nat) (layers : Array LayerSumcheckWitness)
    (mask : Array E) (maskPolySlice : TraceSliceRef) :
    CrossLayerBatchProof × Array E × E × Transcript :=
  let claimedSums := layers.toList.map (fun w => innerProdE w.a w.b)
  let maskCommit := blake2bHash "KVProve/CLBMskC" (eArrayToBytes mask)
  let (alpha, tr1) := crossLayerRLCChallenge tr layers.size v claimedSums maskCommit
  let combinedClaim := combineWeightedList alpha oneE claimedSums
  let tr2 := tr1.absorbE "clb.combinedClaim" combinedClaim
  let (rho, tr3) := tr2.challengeE "clb.rho"
  let maskedClaim := addE combinedClaim (mulE rho (sumArrayE mask))
  let tr4 := tr3.absorbE "clb.maskedClaim" maskedClaim
  let (polys, rs, fAs, fBs, fM, tr5) :=
    proveCrossLayerRec v tr4 rho alpha layers.toList mask
  let maskedSC : CrossLayerMaskedSC :=
    { maskPolyCommit := maskCommit
      maskPolySlice := maskPolySlice
      maskedClaim := maskedClaim
      proof := { rounds := polys.toArray }
      finalMaskEval := fM }
  let proof : CrossLayerBatchProof :=
    { numLayers := layers.size
      numVars := v
      combinedClaim := combinedClaim
      maskedSC := maskedSC
      finalLayerEvalsA := fAs.toArray
      finalLayerEvalsB := fBs.toArray }
  let finalCombinedVal := combineWeightedPairs alpha oneE (zipEList fAs fBs)
  (proof, rs.toArray, finalCombinedVal, tr5)

/-- **Executable Cross-Layer Batched Masked Sumcheck Verifier (`verifyCrossLayerBatch`):**
    Verifies a `CrossLayerBatchProof` against `L = claims.size` per-layer claims in `v` rounds
    (reusing `verifySumcheckLoop` from `KVProve/Sumcheck.lean`).
    Returns `some (r, finalMaskedClaim, tr')` on accept, `none` on reject. -/
def verifyCrossLayerBatch (tr : Transcript) (v : Nat) (claims : Array LayerSumcheckClaim)
    (proof : CrossLayerBatchProof) : Option (Array E × E × Transcript) :=
  if claims.size != proof.numLayers ||
     proof.numVars != v ||
     proof.finalLayerEvalsA.size != proof.numLayers ||
     proof.finalLayerEvalsB.size != proof.numLayers ||
     proof.maskedSC.proof.rounds.size != v then
    none
  else
    let claimedSums := claims.toList.map (·.claimedSum)
    let (alpha, tr1) :=
      crossLayerRLCChallenge tr proof.numLayers v claimedSums proof.maskedSC.maskPolyCommit
    let expectedCombined := combineWeightedList alpha oneE claimedSums
    if proof.combinedClaim != expectedCombined then
      none
    else
      let tr2 := tr1.absorbE "clb.combinedClaim" proof.combinedClaim
      let (rho, tr3) := tr2.challengeE "clb.rho"
      let tr4 := tr3.absorbE "clb.maskedClaim" proof.maskedSC.maskedClaim
      match verifySumcheckLoop tr4 proof.maskedSC.maskedClaim proof.maskedSC.proof.rounds.toList #[] with
      | none => none
      | some (r, finalClaim, tr5) =>
        let expectedProd :=
          combineWeightedPairs alpha oneE
            (zipEList proof.finalLayerEvalsA.toList proof.finalLayerEvalsB.toList)
        let expectedFinal := addE expectedProd (mulE rho proof.maskedSC.finalMaskEval)
        if finalClaim == expectedFinal then
          some (r, finalClaim, tr5)
        else
          none

/-! ## 3. Private Ring & Polynomial Helpers for `crossLayerBatch_complete` (Mathlib-Free) -/

private theorem toNat_pW' : pW.toNat = 18446744069414584321 := rfl
private theorem toNat_epsW' : epsW.toNat = 4294967295 := rfl

private theorem toNat_subF' (a b : UInt64) :
    (subF a b).toNat =
      (a.toNat + (18446744069414584321 - b.toNat % 18446744069414584321)) % 18446744069414584321 := by
  have hx := toNat_normF a
  have hy := toNat_normF b
  unfold subF
  by_cases h : normF a < normF b
  · simp only [if_pos h]
    rw [UInt64.lt_iff_toNat_lt] at h
    rw [UInt64.toNat_add, UInt64.toNat_sub, toNat_pW']
    omega
  · simp only [if_neg h]
    rw [UInt64.lt_iff_toNat_lt] at h
    rw [UInt64.toNat_sub]
    omega

private theorem toNat_lowHalf' (a : UInt64) : (a &&& epsW).toNat = a.toNat % 4294967296 := by
  rw [UInt64.toNat_and, toNat_epsW']
  exact Nat.and_two_pow_sub_one_eq_mod a.toNat 32

private theorem toNat_highHalf' (a : UInt64) : (a >>> 32).toNat = a.toNat / 4294967296 := by
  rw [UInt64.toNat_shiftRight]
  exact Nat.shiftRight_eq_div_pow a.toNat 32

private theorem toNat_shiftUp' (a : UInt64) :
    (a <<< 32).toNat = a.toNat * 4294967296 % 18446744073709551616 := by
  have h : (32 : UInt64).toNat % 64 = 32 := by decide
  have h32 : (2 : Nat) ^ 32 = 4294967296 := by decide
  have h64 : (2 : Nat) ^ 64 = 18446744073709551616 := by decide
  rw [UInt64.toNat_shiftLeft, h, Nat.shiftLeft_eq, h32, h64]

private theorem mul_halves' (a0 a1 b0 b1 : Nat) :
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

private theorem half_mul_le' {x y : Nat} (hx : x < 4294967296) (hy : y < 4294967296) :
    x * y ≤ 18446744065119617025 :=
  Nat.mul_le_mul (Nat.le_of_lt_succ hx) (Nat.le_of_lt_succ hy)

private theorem mulHi_carries' (p00 p01 p10 p11 : Nat) (h00 : p00 ≤ 18446744065119617025)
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

private theorem mulHi_spec' (a b : UInt64) :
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
    rw [← mul_halves', ← ea, ← eb]
  rw [e]
  unfold mulHi
  simp only [UInt64.toNat_add, UInt64.toNat_mul, toNat_lowHalf', toNat_highHalf']
  exact mulHi_carries' _ _ _ _ (half_mul_le' la lb) (half_mul_le' la ub) (half_mul_le' ua lb)
    (half_mul_le' ua ub)

private theorem subMend_spec' (a b : UInt64) (hb : b.toNat < 4294967296) :
    ((subMend a b).toNat + b.toNat) % 18446744069414584321 = a.toNat % 18446744069414584321 := by
  have ha := a.toNat_lt
  unfold subMend
  by_cases h : a < b
  · rw [if_pos h, UInt64.toNat_sub, UInt64.toNat_sub, toNat_epsW']
    rw [UInt64.lt_iff_toNat_lt] at h
    omega
  · rw [if_neg h, UInt64.toNat_sub]
    rw [UInt64.lt_iff_toNat_lt] at h
    omega

private theorem addMend_spec' (a b : UInt64) (hb : b.toNat ≤ 18446744065119617025) :
    (addMend a b).toNat % 18446744069414584321 = (a.toNat + b.toNat) % 18446744069414584321 := by
  have ha := a.toNat_lt
  unfold addMend
  by_cases h : a + b < b
  · rw [if_pos h, UInt64.toNat_add, UInt64.toNat_add, toNat_epsW']
    rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_add] at h
    omega
  · rw [if_neg h, UInt64.toNat_add]
    rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_add] at h
    omega

private theorem toNat_reduceWide' (hi lo : UInt64) :
    (reduceWide hi lo).toNat =
      (hi.toNat * 18446744073709551616 + lo.toNat) % 18446744069414584321 := by
  have h1 := hi.toNat_lt
  have hh : (hi >>> 32).toNat < 4294967296 := by rw [toNat_highHalf']; omega
  have em : (((hi &&& epsW) <<< 32) - (hi &&& epsW)).toNat =
      hi.toNat % 4294967296 * 4294967296 - hi.toNat % 4294967296 := by
    rw [UInt64.toNat_sub, toNat_shiftUp', toNat_lowHalf']
    omega
  have hm : (((hi &&& epsW) <<< 32) - (hi &&& epsW)).toNat ≤ 18446744065119617025 := by
    rw [em]; omega
  have ht := subMend_spec' lo (hi >>> 32) hh
  have hr := addMend_spec' (subMend lo (hi >>> 32)) _ hm
  rw [toNat_highHalf'] at ht
  rw [em] at hr
  unfold reduceWide
  rw [toNat_normF]
  omega

private theorem toNat_mulF' (a b : UInt64) :
    (mulF a b).toNat = a.toNat * b.toNat % 18446744069414584321 := by
  unfold mulF
  rw [toNat_reduceWide', mulHi_spec', UInt64.toNat_mul]
  congr 1
  omega

private theorem toNat_twiceF' (a : UInt64) :
    (twiceF a).toNat = (2 * a.toNat) % 18446744069414584321 := by
  unfold twiceF
  rw [toNat_addF]
  congr 1
  omega

private theorem addF_comm' (a b : F) : addF a b = addF b a := by
  apply UInt64.toNat_inj.1; rw [toNat_addF, toNat_addF, Nat.add_comm]

private theorem addF_four' (w x y z : F) :
    addF (addF w x) (addF y z) = addF (addF w y) (addF x z) := by
  apply UInt64.toNat_inj.1
  simp only [toNat_addF, Nat.mod_add_mod, Nat.add_mod_mod]
  congr 1; omega

private theorem twiceF_addF' (a b : F) : twiceF (addF a b) = addF (twiceF a) (twiceF b) := by
  unfold twiceF; exact addF_four' a b a b

private theorem mulF_comm' (a b : F) : mulF a b = mulF b a := by
  apply UInt64.toNat_inj.1; rw [toNat_mulF', toNat_mulF', Nat.mul_comm]

private theorem mulF_normF_left' (a b : F) : mulF (normF a) b = mulF a b := by
  apply UInt64.toNat_inj.1; simp only [toNat_mulF', toNat_normF, Nat.mod_mul_mod]

private theorem mulF_normF_right' (a b : F) : mulF a (normF b) = mulF a b := by
  apply UInt64.toNat_inj.1; simp only [toNat_mulF', toNat_normF, Nat.mul_mod_mod]

private theorem mulF_addF_left' (a b c : F) : mulF a (addF b c) = addF (mulF a b) (mulF a c) := by
  apply UInt64.toNat_inj.1
  simp only [toNat_mulF', toNat_addF]
  rw [Nat.mul_mod_mod, Nat.mul_add, Nat.add_mod_mod, Nat.mod_add_mod]

private theorem addF_subF' (a b : F) : addF a (subF b a) = normF b := by
  apply UInt64.toNat_inj.1
  rw [toNat_addF, toNat_subF', toNat_normF]
  have h1 : (a.toNat + (b.toNat + (18446744069414584321 - a.toNat % 18446744069414584321)) %
      18446744069414584321) % 18446744069414584321 =
      (a.toNat + (b.toNat + (18446744069414584321 - a.toNat % 18446744069414584321))) %
      18446744069414584321 := Nat.add_mod_mod _ _ _
  rw [h1]; omega

private theorem mulE_normE_left' (a b : E) : mulE (normE_canon a) b = mulE a b := by
  unfold normE_canon mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2
  simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_normF_left']

private theorem mulE_normE_right' (a b : E) : mulE a (normE_canon b) = mulE a b := by
  unfold normE_canon mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2
  simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_normF_right']

private theorem mulE_comm' (a b : E) : mulE a b = mulE b a := by
  unfold mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2
  apply E.ext3
  · simp only [E.c0_mk3, mulF_comm']
    rw [addF_comm' (mulF a.c1 b.c2) (mulF b.c1 a.c2)]
  · simp only [E.c1_mk3, mulF_comm']
    rw [addF_comm' (mulF a.c0 b.c1) (mulF b.c0 a.c1)]
  · simp only [E.c2_mk3, mulF_comm']
    apply UInt64.toNat_inj.1
    simp only [toNat_addF, Nat.mod_add_mod]
    apply congrArg (· % 18446744069414584321)
    omega

private theorem mulE_addE_left' (a b c : E) :
    mulE a (addE b c) = addE (mulE a b) (mulE a c) := by
  unfold mulE mulE0 mulE1 mulE2 mulW0 mulW1 mulW2 addE
  apply E.ext3
  · simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_addF_left']
    rw [addF_four', twiceF_addF', addF_four']
  · simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_addF_left']
    rw [addF_four', twiceF_addF', addF_four']
  · simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3, mulF_addF_left']
    rw [addF_four' (mulF a.c0 b.c2) (mulF a.c0 c.c2) (mulF a.c1 b.c1) (mulF a.c1 c.c1), addF_four']

private theorem mod_add_congr' {a b a' b' m : Nat}
    (ha : a % m = a' % m) (hb : b % m = b' % m) : (a + b) % m = (a' + b') % m := by
  rw [Nat.add_mod, ha, hb, ← Nat.add_mod]

private theorem mod_mul_congr' {a b a' b' m : Nat}
    (ha : a % m = a' % m) (hb : b % m = b' % m) : (a * b) % m = (a' * b') % m := by
  rw [Nat.mul_mod, ha, hb, ← Nat.mul_mod]

private theorem toNat_mulW0' (a0 a1 a2 b0 b1 b2 : F) :
    (mulW0 a0 a1 a2 b0 b1 b2).toNat =
      (a0.toNat * b0.toNat + 2 * (a1.toNat * b2.toNat + a2.toNat * b1.toNat)) %
        18446744069414584321 := by
  unfold mulW0
  simp only [toNat_addF, toNat_mulF', toNat_twiceF']
  exact mod_add_congr' (Nat.mod_mod _ _)
    ((Nat.mod_mod _ _).trans
      (mod_mul_congr' rfl
        ((Nat.mod_mod _ _).trans (mod_add_congr' (Nat.mod_mod _ _) (Nat.mod_mod _ _)))))

private theorem toNat_mulW1' (a0 a1 a2 b0 b1 b2 : F) :
    (mulW1 a0 a1 a2 b0 b1 b2).toNat =
      (a0.toNat * b1.toNat + a1.toNat * b0.toNat + 2 * (a2.toNat * b2.toNat)) %
        18446744069414584321 := by
  unfold mulW1
  simp only [toNat_addF, toNat_mulF', toNat_twiceF']
  exact mod_add_congr'
    ((Nat.mod_mod _ _).trans (mod_add_congr' (Nat.mod_mod _ _) (Nat.mod_mod _ _)))
    ((Nat.mod_mod _ _).trans (mod_mul_congr' rfl (Nat.mod_mod _ _)))

private theorem toNat_mulW2' (a0 a1 a2 b0 b1 b2 : F) :
    (mulW2 a0 a1 a2 b0 b1 b2).toNat =
      (a0.toNat * b2.toNat + a1.toNat * b1.toNat + a2.toNat * b0.toNat) %
        18446744069414584321 := by
  unfold mulW2
  simp only [toNat_addF, toNat_mulF']
  exact mod_add_congr'
    ((Nat.mod_mod _ _).trans (mod_add_congr' (Nat.mod_mod _ _) (Nat.mod_mod _ _)))
    (Nat.mod_mod _ _)

private theorem mulE_assoc' (a b c : E) : mulE (mulE a b) c = mulE a (mulE b c) := by
  apply E.ext3
  · apply UInt64.toNat_inj.1
    simp only [mulE, mulE0, mulE1, mulE2, E.c0_mk3, E.c1_mk3, E.c2_mk3,
      toNat_mulW0', toNat_mulW1', toNat_mulW2']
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
      mod_add_congr' (mod_mul_congr' (Nat.mod_mod _ _) rfl)
        (mod_mul_congr' rfl (mod_add_congr' (mod_mul_congr' (Nat.mod_mod _ _) rfl)
                                            (mod_mul_congr' (Nat.mod_mod _ _) rfl)))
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
      mod_add_congr' (mod_mul_congr' rfl (Nat.mod_mod _ _))
        (mod_mul_congr' rfl (mod_add_congr' (mod_mul_congr' rfl (Nat.mod_mod _ _))
                                            (mod_mul_congr' rfl (Nat.mod_mod _ _))))
    rw [hModL, hModR]; congr 1
    simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
    have h2 : ∀ x y z : Nat, 2 * (x * (y * z)) = x * (2 * (y * z)) := fun x y z =>
      (Nat.mul_left_comm x 2 (y * z)).symm
    have h4 : ∀ x y : Nat, 2 * (2 * (x * y)) = 4 * (x * y) := fun x y => by omega
    simp only [h2, h4]; omega
  · apply UInt64.toNat_inj.1
    simp only [mulE, mulE0, mulE1, mulE2, E.c0_mk3, E.c1_mk3, E.c2_mk3,
      toNat_mulW0', toNat_mulW1', toNat_mulW2']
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
      mod_add_congr' (mod_add_congr' (mod_mul_congr' (Nat.mod_mod _ _) rfl)
                                     (mod_mul_congr' (Nat.mod_mod _ _) rfl))
                     (mod_mul_congr' rfl (mod_mul_congr' (Nat.mod_mod _ _) rfl))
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
      mod_add_congr' (mod_add_congr' (mod_mul_congr' rfl (Nat.mod_mod _ _))
                                     (mod_mul_congr' rfl (Nat.mod_mod _ _)))
                     (mod_mul_congr' rfl (mod_mul_congr' rfl (Nat.mod_mod _ _)))
    rw [hModL, hModR]; congr 1
    simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
    have h2 : ∀ x y z : Nat, 2 * (x * (y * z)) = x * (2 * (y * z)) := fun x y z =>
      (Nat.mul_left_comm x 2 (y * z)).symm
    simp only [h2]; omega
  · apply UInt64.toNat_inj.1
    simp only [mulE, mulE0, mulE1, mulE2, E.c0_mk3, E.c1_mk3, E.c2_mk3,
      toNat_mulW0', toNat_mulW1', toNat_mulW2']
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
      mod_add_congr' (mod_add_congr' (mod_mul_congr' (Nat.mod_mod _ _) rfl)
                                     (mod_mul_congr' (Nat.mod_mod _ _) rfl))
                     (mod_mul_congr' (Nat.mod_mod _ _) rfl)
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
      mod_add_congr' (mod_add_congr' (mod_mul_congr' rfl (Nat.mod_mod _ _))
                                     (mod_mul_congr' rfl (Nat.mod_mod _ _)))
                     (mod_mul_congr' rfl (Nat.mod_mod _ _))
    rw [hModL, hModR]; congr 1
    simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
    have h2 : ∀ x y z : Nat, 2 * (x * (y * z)) = x * (2 * (y * z)) := fun x y z =>
      (Nat.mul_left_comm x 2 (y * z)).symm
    simp only [h2]; omega

private theorem addE_subE' (a b : E) : addE a (subE b a) = normE_canon b := by
  unfold addE subE normE_canon
  apply E.ext3
  · simp only [E.c0_mk3]; exact addF_subF' _ _
  · simp only [E.c1_mk3]; exact addF_subF' _ _
  · simp only [E.c2_mk3]; exact addF_subF' _ _

private theorem foldPairE_eq' (a b g : E) : foldPairE a b g = addE a (mulE g (subE b a)) := by
  unfold foldPairE addE mulE mulE0 mulE1 mulE2 subE
  apply E.ext3 <;> simp only [E.c0_mk3, E.c1_mk3, E.c2_mk3]

private theorem foldPairE_oneE' (a b : E) : foldPairE a b oneE = normE_canon b := by
  rw [foldPairE_eq', mulE_one_left, addE_normE_right, addE_subE']

private theorem addE_four' (w x y z : E) :
    addE (addE w x) (addE y z) = addE (addE w y) (addE x z) := by
  rw [addE_assoc, ← addE_assoc x y z, addE_comm x y, addE_assoc y x z, ← addE_assoc]

private theorem roundPoly_eval_zero' (x : E) : RoundPoly.zero.eval x = zeroE := by
  unfold RoundPoly.zero RoundPoly.eval
  dsimp only
  rw [mulE_zero_right, addE_zero_right, normE_zeroE, mulE_zero_right, addE_zero_left, normE_zeroE]

private theorem roundPoly_eval_add' (p q : RoundPoly) (x : E) :
    (RoundPoly.add p q).eval x = addE (p.eval x) (q.eval x) := by
  unfold RoundPoly.add RoundPoly.eval
  dsimp only
  rw [mulE_addE_left' x p.c2 q.c2, addE_four', mulE_addE_left', addE_four']

private theorem roundPoly_eval_scale (w : E) (p : RoundPoly) (x : E) :
    (RoundPoly.scale w p).eval x = mulE w (p.eval x) := by
  unfold RoundPoly.scale RoundPoly.eval
  dsimp only
  have h1 : mulE x (mulE w p.c2) = mulE w (mulE x p.c2) := by
    rw [← mulE_assoc', mulE_comm' x w, mulE_assoc']
  have h2 : mulE x (mulE w (addE p.c1 (mulE x p.c2))) =
      mulE w (mulE x (addE p.c1 (mulE x p.c2))) := by
    rw [← mulE_assoc', mulE_comm' x w, mulE_assoc']
  rw [h1, ← mulE_addE_left', h2, ← mulE_addE_left']

private theorem pairRoundPoly_eval' (a0 a1 b0 b1 r : E) :
    (pairRoundPoly a0 a1 b0 b1).eval r = mulE (foldPairE a0 a1 r) (foldPairE b0 b1 r) := by
  unfold pairRoundPoly RoundPoly.eval
  dsimp only
  let da := subE a1 a0
  let db := subE b1 b0
  change addE (mulE a0 b0) (mulE r (addE (addE (mulE a0 db) (mulE da b0)) (mulE r (mulE da db)))) =
    mulE (foldPairE a0 a1 r) (foldPairE b0 b1 r)
  have h1 : mulE r (mulE a0 db) = mulE a0 (mulE r db) := by
    rw [mulE_comm' r (mulE a0 db), mulE_assoc', mulE_comm' db r]
  have h2 : mulE r (mulE da b0) = mulE (mulE r da) b0 :=
    (mulE_assoc' r da b0).symm
  have h3 : mulE r (mulE r (mulE da db)) = mulE (mulE r da) (mulE r db) := by
    calc mulE r (mulE r (mulE da db))
        = mulE r (mulE (mulE r da) db) := by rw [← mulE_assoc' r da db]
      _ = mulE r (mulE (mulE da r) db) := by rw [mulE_comm' r da]
      _ = mulE r (mulE da (mulE r db)) := by rw [mulE_assoc' da r db]
      _ = mulE (mulE r da) (mulE r db) := (mulE_assoc' r da (mulE r db)).symm
  calc addE (mulE a0 b0) (mulE r (addE (addE (mulE a0 db) (mulE da b0)) (mulE r (mulE da db))))
      = addE (mulE a0 b0)
          (addE (mulE r (addE (mulE a0 db) (mulE da b0))) (mulE r (mulE r (mulE da db)))) := by
        rw [mulE_addE_left' r]
    _ = addE (mulE a0 b0)
          (addE (addE (mulE r (mulE a0 db)) (mulE r (mulE da b0))) (mulE r (mulE r (mulE da db)))) := by
        rw [mulE_addE_left' r]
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
        rw [← mulE_addE_left', ← mulE_addE_left']
    _ = mulE (addE a0 (mulE r da)) (addE b0 (mulE r db)) := by
        rw [← mulE_addE_right]
    _ = mulE (foldPairE a0 a1 r) (foldPairE b0 b1 r) := by
        rw [foldPairE_eq', foldPairE_eq']

private theorem pairRoundPoly_sum' (a0 a1 b0 b1 : E) :
    addE ((pairRoundPoly a0 a1 b0 b1).eval zeroE) ((pairRoundPoly a0 a1 b0 b1).eval oneE) =
      addE (mulE a0 b0) (mulE a1 b1) := by
  have h0 : (pairRoundPoly a0 a1 b0 b1).eval zeroE = mulE a0 b0 := by
    unfold pairRoundPoly RoundPoly.eval; dsimp only
    rw [mulE_zero_left, addE_zero_right, normE_mulE]
  have h1 : (pairRoundPoly a0 a1 b0 b1).eval oneE = mulE a1 b1 := by
    rw [pairRoundPoly_eval', foldPairE_oneE', foldPairE_oneE', mulE_normE_left', mulE_normE_right']
  rw [h0, h1]

private theorem sumPairPolys_sum' (a b : Array E) (k : Nat) :
    addE ((sumPairPolys a b k).eval zeroE) ((sumPairPolys a b k).eval oneE) =
      innerProdPrefix a b (2 * k) := by
  induction k with
  | zero => simp only [sumPairPolys, roundPoly_eval_zero', innerProdPrefix]; rfl
  | succ k ih =>
    simp only [sumPairPolys, roundPoly_eval_add']
    rw [addE_four', ih, pairRoundPoly_sum']
    have h2 : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
    rw [h2]; simp only [innerProdPrefix, addE_assoc]

private theorem sumPairPolys_eval' (a b : Array E) (r : E) (k : Nat)
    (hka : k ≤ a.size / 2) (hkb : k ≤ b.size / 2) :
    (sumPairPolys a b k).eval r = innerProdPrefix (foldLayerE a r) (foldLayerE b r) k := by
  induction k with
  | zero => simp only [sumPairPolys, roundPoly_eval_zero', innerProdPrefix]
  | succ k ih =>
    have hka' : k < a.size / 2 := by omega
    have hkb' : k < b.size / 2 := by omega
    simp only [sumPairPolys, roundPoly_eval_add', innerProdPrefix]
    rw [ih (by omega) (by omega), pairRoundPoly_eval']
    have ha : (foldLayerE a r).getD k zeroE =
        foldPairE (a.getD (2 * k) zeroE) (a.getD (2 * k + 1) zeroE) r := by
      unfold foldLayerE; simp [Array.getD, hka']
    have hb : (foldLayerE b r).getD k zeroE =
        foldPairE (b.getD (2 * k) zeroE) (b.getD (2 * k + 1) zeroE) r := by
      unfold foldLayerE; simp [Array.getD, hkb']
    rw [ha, hb]

private theorem maskPairPoly_eval' (rho m0 m1 r : E) :
    (maskPairPoly rho m0 m1).eval r = mulE rho (foldPairE m0 m1 r) := by
  unfold maskPairPoly RoundPoly.eval; dsimp only
  rw [mulE_zero_right, addE_zero_right, normE_mulE, foldPairE_eq', mulE_addE_left']
  have h : mulE r (mulE rho (subE m1 m0)) = mulE rho (mulE r (subE m1 m0)) := by
    rw [mulE_comm' r (mulE rho (subE m1 m0)), mulE_assoc', mulE_comm' (subE m1 m0) r]
  rw [h]

private theorem maskPairPoly_sum' (rho m0 m1 : E) :
    addE ((maskPairPoly rho m0 m1).eval zeroE) ((maskPairPoly rho m0 m1).eval oneE) =
      mulE rho (addE m0 m1) := by
  have h0 : (maskPairPoly rho m0 m1).eval zeroE = mulE rho m0 := by
    unfold maskPairPoly RoundPoly.eval; dsimp only
    rw [mulE_zero_left, addE_zero_right, normE_mulE]
  have h1 : (maskPairPoly rho m0 m1).eval oneE = mulE rho m1 := by
    rw [maskPairPoly_eval', foldPairE_oneE', mulE_normE_right']
  rw [h0, h1, ← mulE_addE_left']

private theorem sumMaskPairPolys_sum' (rho : E) (mask : Array E) (k : Nat) :
    addE ((sumMaskPairPolys rho mask k).eval zeroE) ((sumMaskPairPolys rho mask k).eval oneE) =
      mulE rho (sumArrayPrefixE mask (2 * k)) := by
  induction k with
  | zero =>
    simp only [sumMaskPairPolys, roundPoly_eval_zero', sumArrayPrefixE, mulE_zero_right]
    rw [addE_zero_left, normE_zeroE]
  | succ k ih =>
    simp only [sumMaskPairPolys, roundPoly_eval_add']
    rw [addE_four', ih, maskPairPoly_sum', ← mulE_addE_left']
    have h2 : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
    rw [h2]; simp only [sumArrayPrefixE, addE_assoc]

private theorem sumMaskPairPolys_eval' (rho : E) (mask : Array E) (r : E) (k : Nat)
    (hkm : k ≤ mask.size / 2) :
    (sumMaskPairPolys rho mask k).eval r = mulE rho (sumArrayPrefixE (foldLayerE mask r) k) := by
  induction k with
  | zero => simp only [sumMaskPairPolys, roundPoly_eval_zero', sumArrayPrefixE, mulE_zero_right]
  | succ k ih =>
    have hkm' : k < mask.size / 2 := by omega
    simp only [sumMaskPairPolys, roundPoly_eval_add', sumArrayPrefixE]
    rw [ih (by omega), maskPairPoly_eval', ← mulE_addE_left']
    have hm : (foldLayerE mask r).getD k zeroE =
        foldPairE (mask.getD (2 * k) zeroE) (mask.getD (2 * k + 1) zeroE) r := by
      unfold foldLayerE; simp [Array.getD, hkm']
    rw [hm]

private theorem foldLayerE_size' (a : Array E) (r : E) :
    (foldLayerE a r).size = a.size / 2 := by
  unfold foldLayerE; simp

private theorem innerProdPrefix_one' (a b : Array E) :
    innerProdPrefix a b 1 = mulE (a.getD 0 zeroE) (b.getD 0 zeroE) := by
  simp only [innerProdPrefix, addE_zero_left, normE_mulE]

private theorem sumArrayPrefixE_one' (mask : Array E) :
    sumArrayPrefixE mask 1 = normE_canon (mask.getD 0 zeroE) := by
  simp only [sumArrayPrefixE, addE_zero_left]

/-! ## 4. Machine-Checked Completeness Theorem (`crossLayerBatch_complete`) -/

/-- Specification of the RLC-combined inner-product prefix across a list of layers. -/
private def combinedInnerProdPrefix (alpha pow : E) (n : Nat) : List LayerSumcheckWitness → E
  | [] => zeroE
  | w :: rest =>
    addE (mulE pow (innerProdPrefix w.a w.b n))
      (combinedInnerProdPrefix alpha (mulE pow alpha) n rest)

private theorem batchSumcheckRoundPolyList_sum (alpha pow : E) (k : Nat)
    (layers : List LayerSumcheckWitness)
    (hSz : ∀ w ∈ layers, w.a.size = 2 * k ∧ w.b.size = 2 * k) :
    addE ((batchSumcheckRoundPolyList alpha pow layers).eval zeroE)
         ((batchSumcheckRoundPolyList alpha pow layers).eval oneE) =
      combinedInnerProdPrefix alpha pow (2 * k) layers := by
  induction layers generalizing pow with
  | nil =>
    simp only [batchSumcheckRoundPolyList, roundPoly_eval_zero', combinedInnerProdPrefix]
    rw [addE_zero_left, normE_zeroE]
  | cons w rest ih =>
    have hw := hSz w (List.mem_cons_self ..)
    have hRest : ∀ u ∈ rest, u.a.size = 2 * k ∧ u.b.size = 2 * k :=
      fun u hu => hSz u (List.mem_cons_of_mem _ hu)
    simp only [batchSumcheckRoundPolyList, combinedInnerProdPrefix, roundPoly_eval_add',
      roundPoly_eval_scale]
    rw [addE_four', ← mulE_addE_left', ih (mulE pow alpha) hRest]
    have hHalf : w.a.size / 2 = k := by omega
    simp only [sumcheckRoundPoly, hHalf, sumPairPolys_sum']

private theorem batchSumcheckRoundPolyList_eval (alpha pow r : E) (k : Nat)
    (layers : List LayerSumcheckWitness)
    (hSz : ∀ w ∈ layers, w.a.size = 2 * k ∧ w.b.size = 2 * k) :
    (batchSumcheckRoundPolyList alpha pow layers).eval r =
      combinedInnerProdPrefix alpha pow k (layers.map (foldLayerWitness r)) := by
  induction layers generalizing pow with
  | nil =>
    simp only [batchSumcheckRoundPolyList, roundPoly_eval_zero', List.map_nil,
      combinedInnerProdPrefix]
  | cons w rest ih =>
    have hw := hSz w (List.mem_cons_self ..)
    have hRest : ∀ u ∈ rest, u.a.size = 2 * k ∧ u.b.size = 2 * k :=
      fun u hu => hSz u (List.mem_cons_of_mem _ hu)
    simp only [batchSumcheckRoundPolyList, List.map_cons, combinedInnerProdPrefix,
      roundPoly_eval_add', roundPoly_eval_scale, foldLayerWitness]
    rw [ih (mulE pow alpha) hRest]
    have hHalf : w.a.size / 2 = k := by omega
    simp only [sumcheckRoundPoly, hHalf]
    rw [sumPairPolys_eval' w.a w.b r k (by omega) (by omega)]

private theorem combinedInnerProdPrefix_one (alpha pow : E)
    (layers : List LayerSumcheckWitness) :
    combinedInnerProdPrefix alpha pow 1 layers =
      combineWeightedPairs alpha pow
        (zipEList (layers.map (fun w => w.a.getD 0 zeroE))
                  (layers.map (fun w => w.b.getD 0 zeroE))) := by
  induction layers generalizing pow with
  | nil =>
    simp [combinedInnerProdPrefix, combineWeightedPairs, zipEList]
  | cons w rest ih =>
    simp only [combinedInnerProdPrefix, List.map_cons, zipEList, combineWeightedPairs,
      innerProdPrefix_one']
    rw [ih (mulE pow alpha)]

private theorem combineWeightedList_eq_combinedInnerProdPrefix (alpha pow : E) (n : Nat)
    (layers : List LayerSumcheckWitness)
    (hSz : ∀ w ∈ layers, w.a.size = n ∧ w.b.size = n) :
    combineWeightedList alpha pow (layers.map (fun w => innerProdE w.a w.b)) =
      combinedInnerProdPrefix alpha pow n layers := by
  induction layers generalizing pow with
  | nil =>
    simp [combineWeightedList, combinedInnerProdPrefix]
  | cons w rest ih =>
    have hw := hSz w (List.mem_cons_self ..)
    have hRest : ∀ u ∈ rest, u.a.size = n ∧ u.b.size = n :=
      fun u hu => hSz u (List.mem_cons_of_mem _ hu)
    simp only [List.map_cons, combineWeightedList, combinedInnerProdPrefix]
    rw [ih (mulE pow alpha) hRest]
    have hMin : min w.a.size w.b.size = n := by omega
    simp only [innerProdE, hMin]

private theorem proveCrossLayerRec_lengths (v : Nat) (tr : Transcript) (rho alpha : E)
    (layers : List LayerSumcheckWitness) (mask : Array E) :
    let (polys, rs, fAs, fBs, _fM, _tr') := proveCrossLayerRec v tr rho alpha layers mask
    polys.length = v ∧ rs.length = v ∧ fAs.length = layers.length ∧ fBs.length = layers.length := by
  induction v generalizing tr layers mask with
  | zero =>
    simp [proveCrossLayerRec]
  | succ v ih =>
    dsimp only [proveCrossLayerRec]
    let poly := RoundPoly.add (batchSumcheckRoundPolyList alpha oneE layers)
      (sumMaskPairPolys rho mask (mask.size / 2))
    let rc := sumcheckRoundChallenge tr poly
    have hIH := ih rc.2 (layers.map (foldLayerWitness rc.1)) (foldLayerE mask rc.1)
    rcases hRec : proveCrossLayerRec v rc.2 rho alpha
        (layers.map (foldLayerWitness rc.1)) (foldLayerE mask rc.1) with
      ⟨restPolys, restRs, fAs, fBs, fM, trFinal⟩
    rw [hRec] at hIH
    rcases hIH with ⟨hP, hR, hA, hB⟩
    simp only [List.length_map] at hA hB
    exact ⟨by simp [hP], by simp [hR], hA, hB⟩

private theorem proveCrossLayerRec_spec (v : Nat) (tr : Transcript) (rho alpha : E)
    (layers : List LayerSumcheckWitness) (mask : Array E)
    (hLayers : ∀ w ∈ layers, w.a.size = 2 ^ v ∧ w.b.size = 2 ^ v)
    (hm : mask.size = 2 ^ v) (rsAcc : Array E) :
    let (polys, rs, fAs, fBs, fM, tr') := proveCrossLayerRec v tr rho alpha layers mask
    polys.length = v ∧
    fAs = layers.map (fun w => evalMLEList w.a rs) ∧
    fBs = layers.map (fun w => evalMLEList w.b rs) ∧
    fM = evalMLEList mask rs ∧
    verifySumcheckLoop tr
      (addE (combinedInnerProdPrefix alpha oneE (2 ^ v) layers)
            (mulE rho (sumArrayPrefixE mask (2 ^ v))))
      polys rsAcc =
      some (rsAcc ++ rs.toArray,
            addE (combineWeightedPairs alpha oneE (zipEList fAs fBs)) (mulE rho fM),
            tr') := by
  induction v generalizing tr layers mask rsAcc with
  | zero =>
    simp [proveCrossLayerRec, verifySumcheckLoop, evalMLEList,
      combinedInnerProdPrefix_one, sumArrayPrefixE_one', mulE_normE_right']
  | succ v ih =>
    dsimp only [proveCrossLayerRec]
    let poly := RoundPoly.add (batchSumcheckRoundPolyList alpha oneE layers)
      (sumMaskPairPolys rho mask (mask.size / 2))
    let rc := sumcheckRoundChallenge tr poly
    let r := rc.1
    let tr1 := rc.2
    let layers' := layers.map (foldLayerWitness r)
    let m' := foldLayerE mask r
    have hPow : 2 ^ (v + 1) = 2 * 2 ^ v := by rw [Nat.pow_succ, Nat.mul_comm]
    have hLayers2 : ∀ w ∈ layers, w.a.size = 2 * 2 ^ v ∧ w.b.size = 2 * 2 ^ v := by
      intro w hw
      have h := hLayers w hw
      omega
    have hLayers' : ∀ w ∈ layers', w.a.size = 2 ^ v ∧ w.b.size = 2 ^ v := by
      intro w hw
      rw [List.mem_map] at hw
      rcases hw with ⟨u, hu, rfl⟩
      have h := hLayers2 u hu
      simp only [foldLayerWitness, foldLayerE_size']
      omega
    have hm' : m'.size = 2 ^ v := by rw [foldLayerE_size', hm, hPow]; omega
    have hHalfM : mask.size / 2 = 2 ^ v := by rw [hm, hPow]; omega
    have hSum : addE (poly.eval zeroE) (poly.eval oneE) =
        addE (combinedInnerProdPrefix alpha oneE (2 ^ (v + 1)) layers)
             (mulE rho (sumArrayPrefixE mask (2 ^ (v + 1)))) := by
      simp only [poly, roundPoly_eval_add']
      rw [addE_four', hHalfM, batchSumcheckRoundPolyList_sum alpha oneE (2 ^ v) layers hLayers2,
          sumMaskPairPolys_sum', hPow]
    have hEval : poly.eval r =
        addE (combinedInnerProdPrefix alpha oneE (2 ^ v) layers')
             (mulE rho (sumArrayPrefixE m' (2 ^ v))) := by
      simp only [poly, roundPoly_eval_add', layers', m']
      rw [hHalfM, batchSumcheckRoundPolyList_eval alpha oneE r (2 ^ v) layers hLayers2,
          sumMaskPairPolys_eval' rho mask r (2 ^ v) (by omega)]
    have hIH := ih tr1 layers' m' hLayers' hm' (rsAcc.push r)
    rcases hRec : proveCrossLayerRec v tr1 rho alpha layers' m' with
      ⟨restPolys, restRs, fAs, fBs, fM, trFinal⟩
    rw [hRec] at hIH
    rcases hIH with ⟨hLen, hfAs, hfBs, hfM, hVerify⟩
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · simp [hLen]
    · simpa [layers', List.map_map, Function.comp_def, foldLayerWitness, evalMLEList, r, rc, poly] using hfAs
    · simpa [layers', List.map_map, Function.comp_def, foldLayerWitness, evalMLEList, r, rc, poly] using hfBs
    · simpa [evalMLEList, m'] using hfM
    · unfold verifySumcheckLoop
      rw [hSum, beq_self_eq_true, if_pos rfl]
      change verifySumcheckLoop tr1 (poly.eval r) restPolys (rsAcc.push r) =
        some (rsAcc ++ (r :: restRs).toArray,
              addE (combineWeightedPairs alpha oneE (zipEList fAs fBs)) (mulE rho fM), trFinal)
      rw [hEval, hVerify]
      have hArr : rsAcc.push r ++ restRs.toArray = rsAcc ++ (r :: restRs).toArray := by
        apply Array.ext'
        simp [Array.toList_append]
      rw [hArr]

private theorem honestLayerClaims_map_claimedSum (layers : Array LayerSumcheckWitness) :
    (honestLayerClaims layers).toList.map (·.claimedSum) =
      layers.toList.map (fun w => innerProdE w.a w.b) := by
  apply List.ext_getElem
  · simp [honestLayerClaims]
  · intro i h1 h2
    simp [honestLayerClaims]

/-- **3-Pillar Completeness Theorem (`crossLayerBatch_complete`):**
    For any `v : Nat`, any array `layers` of `L` layer witnesses with `a.size = b.size = 2 ^ v`,
    and any random masking polynomial `mask` of size `2 ^ v`, `verifyCrossLayerBatch` **always**
    accepts `proveCrossLayerBatch` on `honestLayerClaims layers`, returns the exact `(r, tr')`,
    and binds every layer's final MLE evaluations `(evalMLE a_ℓ r, evalMLE b_ℓ r)` (zero `sorry`,
    standard axioms only). -/
theorem crossLayerBatch_complete (tr : Transcript) (v : Nat)
    (layers : Array LayerSumcheckWitness) (mask : Array E) (maskPolySlice : TraceSliceRef)
    (hLayers : ∀ w ∈ layers.toList, w.a.size = 2 ^ v ∧ w.b.size = 2 ^ v)
    (hm : mask.size = 2 ^ v) :
    let (proof, r, _finalVal, tr') := proveCrossLayerBatch tr v layers mask maskPolySlice
    (verifyCrossLayerBatch tr v (honestLayerClaims layers) proof).isSome = true ∧
    (verifyCrossLayerBatch tr v (honestLayerClaims layers) proof).map (fun x => (x.1, x.2.2)) =
      some (r, tr') ∧
    proof.finalLayerEvalsA.toList = layers.toList.map (fun w => evalMLE w.a r) ∧
    proof.finalLayerEvalsB.toList = layers.toList.map (fun w => evalMLE w.b r) := by
  dsimp only [proveCrossLayerBatch, verifyCrossLayerBatch]
  let claimedSums := layers.toList.map (fun w => innerProdE w.a w.b)
  let maskCommit := blake2bHash "KVProve/CLBMskC" (eArrayToBytes mask)
  let rcAlpha := crossLayerRLCChallenge tr layers.size v claimedSums maskCommit
  let alpha := rcAlpha.1
  let tr1 := rcAlpha.2
  let combinedClaim := combineWeightedList alpha oneE claimedSums
  let tr2 := tr1.absorbE "clb.combinedClaim" combinedClaim
  let rcRho := tr2.challengeE "clb.rho"
  let rho := rcRho.1
  let tr3 := rcRho.2
  let maskedClaim := addE combinedClaim (mulE rho (sumArrayE mask))
  let tr4 := tr3.absorbE "clb.maskedClaim" maskedClaim
  have hSpec := proveCrossLayerRec_spec v tr4 rho alpha layers.toList mask hLayers hm #[]
  rcases hRec : proveCrossLayerRec v tr4 rho alpha layers.toList mask with
    ⟨polys, rs, fAs, fBs, fM, tr5⟩
  rw [hRec] at hSpec
  rcases hSpec with ⟨hLen, hfAs, hfBs, _hfM, hVerify⟩
  have hClaimsSz : (honestLayerClaims layers).size = layers.size := by
    simp [honestLayerClaims]
  have hFAsLen : fAs.length = layers.size := by
    rw [hfAs, List.length_map, Array.length_toList]
  have hFBsLen : fBs.length = layers.size := by
    rw [hfBs, List.length_map, Array.length_toList]
  have hCombEq : combinedClaim = combinedInnerProdPrefix alpha oneE (2 ^ v) layers.toList :=
    combineWeightedList_eq_combinedInnerProdPrefix alpha oneE (2 ^ v) layers.toList hLayers
  have hMaskSum : sumArrayE mask = sumArrayPrefixE mask (2 ^ v) := by
    simp only [sumArrayE, hm]
  have hMaskedClaimEq : maskedClaim =
      addE (combinedInnerProdPrefix alpha oneE (2 ^ v) layers.toList)
           (mulE rho (sumArrayPrefixE mask (2 ^ v))) := by
    rw [← hCombEq, ← hMaskSum]
  simp only [hClaimsSz, List.size_toArray, hFAsLen, hFBsLen, hLen, bne_self_eq_false,
    Bool.or_self, Bool.false_eq_true, ↓reduceIte, honestLayerClaims_map_claimedSum]
  change (match verifySumcheckLoop tr4 maskedClaim polys #[] with
    | none => none
    | some (r, finalClaim, tr5') =>
      if (finalClaim == addE (combineWeightedPairs alpha oneE (zipEList fAs fBs)) (mulE rho fM)) = true
      then some (r, finalClaim, tr5')
      else none).isSome = true ∧
    Option.map (fun x => (x.1, x.2.2))
      (match verifySumcheckLoop tr4 maskedClaim polys #[] with
       | none => none
       | some (r, finalClaim, tr5') =>
         if (finalClaim == addE (combineWeightedPairs alpha oneE (zipEList fAs fBs)) (mulE rho fM)) = true
         then some (r, finalClaim, tr5')
         else none) = some (rs.toArray, tr5) ∧
    fAs = layers.toList.map (fun w => evalMLE w.a rs.toArray) ∧
    fBs = layers.toList.map (fun w => evalMLE w.b rs.toArray)
  rw [hMaskedClaimEq, hVerify]
  simp only [Array.empty_append, beq_self_eq_true, ↓reduceIte, Option.isSome_some, Option.map_some,
    evalMLE, hfAs, hfBs, and_self]

/-! ## 5. Extrinsic Layer 1 Online-Asymptotic-in-Depth-`L` Theorems (Executable Prover) -/

/-- **Extrinsic Depth-Independence Theorem (`exec_crossLayerBatch_rounds_eq_single`):**
    Directly on the executable `proveCrossLayerBatch` prover, the emitted Sumcheck proof
    always has **exactly `v` rounds**, strictly independent of transformer depth `L`
    (`O(v)` instead of `Θ(L · v)`). -/
theorem exec_crossLayerBatch_rounds_eq_single (tr : Transcript) (v : Nat)
    (layers : Array LayerSumcheckWitness) (mask : Array E) (maskPolySlice : TraceSliceRef) :
    (proveCrossLayerBatch tr v layers mask maskPolySlice).1.maskedSC.proof.rounds.size = v := by
  dsimp only [proveCrossLayerBatch]
  let claimedSums := layers.toList.map (fun w => innerProdE w.a w.b)
  let maskCommit := blake2bHash "KVProve/CLBMskC" (eArrayToBytes mask)
  let rcAlpha := crossLayerRLCChallenge tr layers.size v claimedSums maskCommit
  let combinedClaim := combineWeightedList rcAlpha.1 oneE claimedSums
  let tr2 := rcAlpha.2.absorbE "clb.combinedClaim" combinedClaim
  let rcRho := tr2.challengeE "clb.rho"
  let maskedClaim := addE combinedClaim (mulE rcRho.1 (sumArrayE mask))
  let tr4 := rcRho.2.absorbE "clb.maskedClaim" maskedClaim
  have hLen := proveCrossLayerRec_lengths v tr4 rcRho.1 rcAlpha.1 layers.toList mask
  rcases hRec : proveCrossLayerRec v tr4 rcRho.1 rcAlpha.1 layers.toList mask with
    ⟨polys, rs, fAs, fBs, fM, tr5⟩
  rw [hRec] at hLen
  simpa using hLen.1

/-- **Extrinsic `L×` Round-Reduction Theorem (`exec_crossLayerBatch_rounds_lt_perLayer`):**
    For any `L = layers.size ≥ 2` and `v ≥ 1`, executable `proveCrossLayerBatch` emits strictly
    fewer Sumcheck rounds (`v < L * v`, exact `L×` reduction) than `L` separate per-layer
    masked Sumchecks. -/
theorem exec_crossLayerBatch_rounds_lt_perLayer (tr : Transcript) (v : Nat)
    (layers : Array LayerSumcheckWitness) (mask : Array E) (maskPolySlice : TraceSliceRef)
    (hL : 2 ≤ layers.size) (hv : 1 ≤ v) :
    (proveCrossLayerBatch tr v layers mask maskPolySlice).1.maskedSC.proof.rounds.size <
      layers.size * v := by
  rw [exec_crossLayerBatch_rounds_eq_single]
  have hMul : 2 * v ≤ layers.size * v := Nat.mul_le_mul_right v hL
  omega

/-- **Extrinsic Proof-Byte Reduction Theorem (`exec_crossLayerBatch_bytes_lt_perLayer`):**
    For any `L = layers.size ≥ 2` and `v ≥ 1`, executable `proveCrossLayerBatch` produces a
    strictly smaller Sumcheck proof in bytes than `L` separate per-layer `MaskedSumcheckProof`s. -/
theorem exec_crossLayerBatch_bytes_lt_perLayer (tr : Transcript) (v : Nat)
    (layers : Array LayerSumcheckWitness) (mask : Array E) (maskPolySlice : TraceSliceRef)
    (hL : 2 ≤ layers.size) (hv : 1 ≤ v) :
    crossLayerBatchProofBytes (proveCrossLayerBatch tr v layers mask maskPolySlice).1 <
      perLayerMaskedSumcheckTotalBytes layers.size v := by
  unfold crossLayerBatchProofBytes perLayerMaskedSumcheckTotalBytes
  have hRounds := exec_crossLayerBatch_rounds_eq_single tr v layers mask maskPolySlice
  have hFAs : (proveCrossLayerBatch tr v layers mask maskPolySlice).1.finalLayerEvalsA.size =
      layers.size := by
    dsimp only [proveCrossLayerBatch]
    let claimedSums := layers.toList.map (fun w => innerProdE w.a w.b)
    let maskCommit := blake2bHash "KVProve/CLBMskC" (eArrayToBytes mask)
    let rcAlpha := crossLayerRLCChallenge tr layers.size v claimedSums maskCommit
    let combinedClaim := combineWeightedList rcAlpha.1 oneE claimedSums
    let tr2 := rcAlpha.2.absorbE "clb.combinedClaim" combinedClaim
    let rcRho := tr2.challengeE "clb.rho"
    let maskedClaim := addE combinedClaim (mulE rcRho.1 (sumArrayE mask))
    let tr4 := rcRho.2.absorbE "clb.maskedClaim" maskedClaim
    have hLen := proveCrossLayerRec_lengths v tr4 rcRho.1 rcAlpha.1 layers.toList mask
    rcases hRec : proveCrossLayerRec v tr4 rcRho.1 rcAlpha.1 layers.toList mask with
      ⟨polys, rs, fAs, fBs, fM, tr5⟩
    rw [hRec] at hLen
    simpa [Array.length_toList] using hLen.2.2.1
  rw [hRounds, hFAs]
  have h1 : 2 * (72 * v) ≤ layers.size * (72 * v) := Nat.mul_le_mul_right (72 * v) hL
  have h2 : layers.size * (152 + 72 * v) = layers.size * 152 + layers.size * (72 * v) :=
    Nat.mul_add layers.size 152 (72 * v)
  omega

/-! ## 6. Layer 2 Roofline Cluster Speedup Model & `8× H100` NVLink Sync-Barrier Theorems -/

/-- **Layer 2 Roofline Evaluator with Cross-Layer Batched Sumchecks (`evalCrossLayerRooflineSession`):**
    Identical to `CostModel.evalRooflineSession` on all compute/bandwidth stages (`rsEncode`,
    `merkleHash`, `weightOpen`, `kvOpen`), except Stage 3 (`sumcheck`) collapses `scSyncRounds`
    from `N * s.layers * 20` down to **`N * 20`** (exact `L×` reduction in inter-GPU NVLink
    all-reduce sync barriers and round-polynomial transfer bytes!). -/
def evalCrossLayerRooflineSession (s : Settings) (hw : HardwareProfile) (sched : TurnSchedule)
    (isIncremental : Bool := true) : RooflineSessionCost :=
  let base := evalRooflineSession s hw sched isIncremental
  let N := sched.turns
  let g := max 1 hw.numGPUs
  let isMultiGPU := decide (1 < g)
  let hbmBytesPerUs := hw.aggHbmGBs * 1000
  let nvlinkBytesPerUs := hw.aggNvlinkGBs * 1000
  -- Stage 3 with Cross-Layer Batching: `N * 20` barriers instead of `N * s.layers * 20` (`L×` fewer!)
  let scSyncRoundsBatched := N * 20
  let scCommBytesBatched := scSyncRoundsBatched * g * 72
  let stSumcheckBatched := mkRooflineStage "sumcheck"
    base.sumcheck.ops base.sumcheck.bytesMoved scCommBytesBatched scSyncRoundsBatched
    (g * hw.sumcheckOpsPerUsPerGPU) hbmBytesPerUs nvlinkBytesPerUs hw.barrierLatencyUs
    false isMultiGPU
  let totComm :=
    base.rsEncode.commUs + base.merkleHash.commUs + stSumcheckBatched.commUs +
      base.weightOpen.commUs + base.kvOpen.commUs
  let totWall :=
    base.rsEncode.totalUs + base.merkleHash.totalUs + stSumcheckBatched.totalUs +
      base.weightOpen.totalUs + base.kvOpen.totalUs
  { base with
    schemeName := if isIncremental then "Incremental KV + CrossLayerBatch" else "Naive + CrossLayerBatch"
    sumcheck := stSumcheckBatched
    totalCommUs := totComm
    totalWallUs := totWall
    dominantBottleneck :=
      dominantStageBottleneck base.rsEncode base.merkleHash stSumcheckBatched
        base.weightOpen base.kvOpen }

/-- **Exact `L×` NVLink Barrier Reduction Theorem (`crossLayerRoofline_syncRounds_div_L`):**
    For every model `s`, hardware profile `hw`, and turn schedule `sched`, cross-layer batching
    reduces Sumcheck NVLink sync barriers by an exact factor of `s.layers` (`L×`). -/
theorem crossLayerRoofline_syncRounds_div_L (s : Settings) (hw : HardwareProfile)
    (sched : TurnSchedule) (isIncremental : Bool := true) :
    (evalCrossLayerRooflineSession s hw sched isIncremental).sumcheck.syncRounds * s.layers =
      (evalRooflineSession s hw sched isIncremental).sumcheck.syncRounds := by
  unfold evalCrossLayerRooflineSession evalRooflineSession mkRooflineStage
  dsimp only
  simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]

/-- **Symbolic Multi-GPU NVLink & Wall-Clock Speedup Theorem (`roofline_crossLayerBatch_commUs_strict_lt_multiGPU`):**
    For ANY multi-GPU cluster (`2 ≤ hw.numGPUs`, `1 ≤ hw.barrierLatencyUs`), ANY model with
    `2 ≤ s.layers`, and ANY session with `1 ≤ sched.turns`, cross-layer batched Sumchecks
    strictly reduce both `sumcheck.commUs` and end-to-end `totalWallUs`. -/
theorem roofline_crossLayerBatch_commUs_strict_lt_multiGPU
    (s : Settings) (hw : HardwareProfile) (sched : TurnSchedule)
    (isIncremental : Bool := true)
    (hG : 2 ≤ hw.numGPUs) (hBar : 1 ≤ hw.barrierLatencyUs)
    (hL : 2 ≤ s.layers) (hN : 1 ≤ sched.turns) :
    (evalCrossLayerRooflineSession s hw sched isIncremental).sumcheck.commUs <
      (evalRooflineSession s hw sched isIncremental).sumcheck.commUs ∧
    (evalCrossLayerRooflineSession s hw sched isIncremental).totalWallUs <
      (evalRooflineSession s hw sched isIncremental).totalWallUs := by
  unfold evalCrossLayerRooflineSession evalRooflineSession mkRooflineStage
  dsimp only
  have hMulti : decide (1 < max 1 hw.numGPUs) = true := by
    simp only [decide_eq_true_eq]
    omega
  simp only [hMulti, ↓reduceIte]
  have hRoundsLt : sched.turns * 20 < sched.turns * s.layers * 20 := by
    have h1 : sched.turns * 2 ≤ sched.turns * s.layers := Nat.mul_le_mul_left sched.turns hL
    have h2 : sched.turns * 2 * 20 ≤ sched.turns * s.layers * 20 := Nat.mul_le_mul_right 20 h1
    omega
  have hBarLt : sched.turns * 20 * hw.barrierLatencyUs <
      sched.turns * s.layers * 20 * hw.barrierLatencyUs :=
    Nat.mul_lt_mul_of_pos_right hRoundsLt (by omega)
  have hCommBytesLe : sched.turns * 20 * max 1 hw.numGPUs * 72 ≤
      sched.turns * s.layers * 20 * max 1 hw.numGPUs * 72 := by
    have h1 : sched.turns * 20 * max 1 hw.numGPUs ≤ sched.turns * s.layers * 20 * max 1 hw.numGPUs :=
      Nat.mul_le_mul_right _ (Nat.le_of_lt hRoundsLt)
    exact Nat.mul_le_mul_right 72 h1
  have hCommDivLe :
      (if hw.aggNvlinkGBs * 1000 == 0 then 0
       else sched.turns * 20 * max 1 hw.numGPUs * 72 / (hw.aggNvlinkGBs * 1000)) ≤
      (if hw.aggNvlinkGBs * 1000 == 0 then 0
       else sched.turns * s.layers * 20 * max 1 hw.numGPUs * 72 / (hw.aggNvlinkGBs * 1000)) := by
    by_cases h0 : (hw.aggNvlinkGBs * 1000 == 0) = true
    · simp [h0]
    · simp only [h0, Bool.false_eq_true, ↓reduceIte]
      exact Nat.div_le_div_right hCommBytesLe
  omega

/-- **Layer 2 Roofline `8× H100` Speedup Theorem (`roofline_crossLayerBatch_strict_lt_perLayer_8xH100`):**
    On `8× H100` Maverick 400B (`N = 10, c = 128`, `L = 48` layers), both for `B = 1` and `B = 24`:
    1. Sumcheck NVLink sync barriers drop **48×** (`9,600 → 200`), saving **`141,000 us` (`0.141 s`)**
       of NVLink barrier latency;
    2. `sumcheck.commUs`, `sumcheck.totalUs`, and end-to-end `totalWallUs` are **strictly lower**
       under `evalCrossLayerRooflineSession` than `evalRooflineSession`. -/
theorem roofline_crossLayerBatch_strict_lt_perLayer_8xH100 :
    let schedB1 : TurnSchedule :=
      { turns := 10, chunkSize := 128, concurrentBatch := 1,
        kvLayout := .perTurn, kvOpenMode := .folded, weightOpenMode := .everyTurn,
        proverConfig := ProverConfig.m32FullZK }
    let schedB24 : TurnSchedule := { schedB1 with concurrentBatch := 24 }
    let baseB1 := evalRooflineSession maverickSettings maverick400B_8xH100 schedB1 true
    let batchB1 := evalCrossLayerRooflineSession maverickSettings maverick400B_8xH100 schedB1 true
    let baseB24 := evalRooflineSession maverickSettings maverick400B_8xH100 schedB24 true
    let batchB24 := evalCrossLayerRooflineSession maverickSettings maverick400B_8xH100 schedB24 true
    batchB1.sumcheck.syncRounds = 200 ∧
    baseB1.sumcheck.syncRounds = 9600 ∧
    batchB1.sumcheck.commUs + 141_000 ≤ baseB1.sumcheck.commUs ∧
    batchB1.totalWallUs < baseB1.totalWallUs ∧
    batchB24.sumcheck.commUs + 141_000 ≤ baseB24.sumcheck.commUs ∧
    batchB24.totalWallUs < baseB24.totalWallUs := by
  decide

/-! ## 7. Executable Self-Tests (Honest 4-Layer Pass + Adversarial Tamper Rejections) -/

/-- Run executable self-tests for Milestone 4.5-3 Cross-Layer Batched Masked Sumcheck:
    1. Honest 4-layer (`L = 4, v = 4`) batched masked Sumcheck passes (`rounds = 4` vs. `16`
       per-layer — exact `4×` reduction!) and proof bytes `< perLayerMaskedSumcheckTotalBytes 4 4`.
    2. Adversarial tampered single-layer claim (`S_2 + oneE` on layer 2) is **rejected** (`none`).
    3. Adversarial tampered final layer evaluation (`finalLayerEvalsA[1] + oneE`) is **rejected** (`none`). -/
def runCrossLayerSelfTests : Bool :=
  let v := 4
  let n := 2 ^ v  -- 16 elements per layer
  let mkLayer (layerId : Nat) : LayerSumcheckWitness :=
    let a := Array.ofFn (n := n) fun ⟨i, _⟩ =>
      E.mk3 ((layerId * 17 + i * 3 + 1).toUInt64) ((i + 2).toUInt64) ((layerId + 1).toUInt64)
    let b := Array.ofFn (n := n) fun ⟨i, _⟩ =>
      E.mk3 ((layerId * 11 + i * 5 + 7).toUInt64) ((layerId * 2 + 1).toUInt64) ((i + 3).toUInt64)
    { a := a, b := b }
  let layers : Array LayerSumcheckWitness := #[mkLayer 0, mkLayer 1, mkLayer 2, mkLayer 3]
  let claims := honestLayerClaims layers
  let mask := deriveSumcheckMaskPoly "m45-3-cross-layer-mask-seed".toUTF8 v
  let maskSlice : TraceSliceRef :=
    { kind := default, layerIdx := 0, startRow := 0, rowCount := 1, colOffset := 0, colWidth := n }
  let tr0 := Transcript.init "KVProve/M45-3-SelfTest"
  -- 1. Honest 4-layer batched masked Sumcheck
  let (proof, _r, _finalVal, _tr1) := proveCrossLayerBatch tr0 v layers mask maskSlice
  let honestOk :=
    (verifyCrossLayerBatch tr0 v claims proof).isSome &&
    (proof.maskedSC.proof.rounds.size == v) &&
    (proof.maskedSC.proof.rounds.size < layers.size * v) &&
    (crossLayerBatchProofBytes proof < perLayerMaskedSumcheckTotalBytes layers.size v)
  -- 2. Adversarial tampered single-layer claim (S_2 + oneE)
  let badClaims :=
    claims.set! 2 { claims[2]! with claimedSum := addE claims[2]!.claimedSum oneE }
  let tamperClaimRejected :=
    (verifyCrossLayerBatch tr0 v badClaims proof).isNone
  -- 3. Adversarial tampered final layer evaluation (finalLayerEvalsA[1] + oneE)
  let badProof : CrossLayerBatchProof :=
    { proof with
      finalLayerEvalsA :=
        proof.finalLayerEvalsA.set! 1 (addE proof.finalLayerEvalsA[1]! oneE) }
  let tamperEvalRejected :=
    (verifyCrossLayerBatch tr0 v claims badProof).isNone
  honestOk && tamperClaimRejected && tamperEvalRejected

end KVProve
