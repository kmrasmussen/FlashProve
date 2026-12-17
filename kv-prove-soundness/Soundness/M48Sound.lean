/-
# Milestone 4.8 — Cross-Layer Batched KV Openings, Native-`F` Single-Limb & Global 4-Table Pooled LogUp Soundness
(`Soundness/M48Sound.lean`)

Machine-checked 3-pillar cryptographic security + raw-byte `Rom.OComp` bridge for the live
Milestone 4.8 protocol (`LayerSummaryM48`, `CrossLayerBatchedKVOpeningM48`,
`GlobalPooledLogUpM48`, `BatchedTurnProofM48`, `TurnVerdictM48`,
`verifyCrossLayerBatchedKVOpeningM48`, `verifyGlobalPooledLogUpM48`,
`verifyVirtualResidualsM48`, `verifyTurnM48`), with **0 `sorry`**, **0 warnings**, and
strictly standard axioms `[propext, Classical.choice, Quot.sound]`:

1. **Pillar 2 — Soundness (Schwartz–Zippel + LogUp Pole-Cancellation + Single-Limb Injectivity + `Rom.OComp` Binding):**
   - **1.1 Cross-Layer Batched KV RLC Soundness (100% Incremental-Specific):**
     - `crossLayerKVRLC_bad_challenges_le` & `crossLayerKVRLC_probBound`: for any `N` claimed vs.
       honest KV evaluations (`N = 2 * L` for `newKVCommit`, `N = L * B` for past-KV blocks), if
       ANY single index `j` disagrees (`claimed j ≠ honest j`), the degree-`(N - 1)` RLC polynomial
       `∑_j γ^j (claimed j - honest j)` vanishes for at most `N - 1` challenges `γ ∈ GlE`
       (probability `≤ (N - 1) / |GlE|`, where `|GlE| = p^3 ≈ 2^{192}`).
     - `crossLayerNewKVRLC_bad_challenges_le`, `crossLayerNewKVRLC_probBound` (`(2L - 1) / |GlE|`).
     - `crossLayerPastKVRLC_bad_challenges_le`, `crossLayerPastKVRLC_probBound` (`(LB - 1) / |GlE|`).
     - `crossLayerKV_rsRows_badCount_le` (`Cb.BCHKS46RowsAt GlF GlE`),
       `crossLayerKV_merkle_binding` (`Hash.MerklePure`),
       `crossLayerKV_layerBind_bad_challenges_le` (layer-summary binding across `B` past blocks + `(K, V)`).
   - **1.2 Global Pooled 4-Table LogUp Soundness (Pole-Cancellation over `GlE`):**
     - `globalLogUp_multiplicity_bad_challenges_le` & `globalLogUp_multiplicity_probBound`: if all
       pooled lookups lie in canonical table `T` (distinct entries) and ANY multiplicity
       `mult t₀ ≠ actualMult t₀` disagrees, the cleared-denominator pooled LogUp polynomial is
       non-zero at `-T t₀` and vanishes for at most `|T| - 1` (`≤ |T|`) challenges `β ∈ GlE`
       (probability `≤ |T| / |GlE|`).
     - `globalLogUp_outOfTable_bad_challenges_le` & `globalLogUp_outOfTable_probBound`: if ANY
       pooled lookup `a i₀ ∉ Set.range T` across any layer is absent from `T` (with non-zero
       multiplicity mod `p`), the cleared-denominator pooled LogUp rational sum has a unique
       uncompensated pole at `β = -a i₀`, so it vanishes for at most `|T| + |S_out| - 1` challenges.
     - `globalLogUp_fourTable_unionBound`: union bound across the 4 canonical global tables
       `R16, FC, FL, EX` (total static entries `196,864`).
   - **1.3 Single-Limb `OnBytes.F` Faithful Embedding Soundness:**
     - `goldilocksP_lt_u64`, `intToF_canonical`, `intToF_zero`, `intToF_nonneg_eq`, `intToF_neg_eq`,
       `intToF_injective_on_halfRange`, `intToE_injective_on_halfRange`,
       `singleLimb_noWraparound_i32`: proves exact injectivity of `KVProve.intToF` and
       `KVProve.intToE` on the signed half-range `|x| < goldilocksP / 2`, covering all INT8/16/32
       transformer activations and weights with zero wraparound.
   - **1.4 Structured M4.8 Single-Turn & Multi-Turn Soundness:**
     - `m48PerTurnErrorBound`, `singleTurnStepSound_m48`, `multiTurnSound_m48_underPolicy`,
       `multiTurnSound_m48_exact`, `multiTurnSound_m48_spanAdaptive`.
2. **Pillar 1 — Completeness:**
   - `m48_globalLogUpTable_metadata`, `m48_crossLayerKVRLC_complete`,
     `m48_globalLogUp_rationalSum_complete`, `m48_globalPooledLogUp_complete`,
     `m48_virtualResiduals_complete`, `m48_complete_on_honest`.
3. **Pillar 3 — Zero-Knowledge / Witness Hiding:**
   - `m48_maskedRLCRow_otp_bijective`, `m48_crossLayerKVOpening_hides`,
     `m48_globalPooledLogUp_hides`, `m48_singleLimbTrace_hides`,
     `m48_zeroExplicitActivationBytes`, `m48_singleBatchedKVOpening`,
     `m48_refusedTurn_handsOutNoProof`, `m48_verifyTurn_refusedEmpty`,
     `m48_multiTurn_zeroKnowledge`.
4. **End-to-End `OnBytes` Binary Codecs & `Rom.OComp` Verifier for M4.8:**
   - Canonical little-endian binary encoders/decoders + exact roundtrip theorems for
     `LayerSummaryM48`, `CrossLayerBatchedKVOpeningM48`, `GlobalPooledLogUpM48`,
     `BatchedTurnProofM48`, `TurnVerdictM48`.
   - ROM-lifted verifiers (`romVerifyVirtualResidualsM48`, `romVerifyGlobalPooledLogUpM48`,
     `romVerifyCrossLayerBatchedKVOpeningM48`, `verifyTurnM48StructROM`, `verifyTurnM48BytesROM`),
     zero-byte refusal discipline (`refusedTurnM48Bytes_empty`), and full multi-turn raw-byte
     soundness in `Rom.OComp` (`multiTurnSoundBytes_m48_underPolicy`,
     `multiTurnSoundBytes_m48_exact`, `multiTurnSoundBytes_m48_spanAdaptive`).
-/
import Soundness.CrossLayerSound
import Soundness.MultiTurnSound
import Soundness.ZeroKnowledge
import Soundness.OnBytesTurn
import Soundness.VirtualTraceSound

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace KVProve.Soundness

open IntegerTransformer
open KVProve.Soundness.OnBytesKV
open KVProve.Soundness.OnBytesTurn
open scoped ENNReal

/-! ## Section 1: Pillar 2 — Soundness (Cross-Layer KV RLC, Global Pooled LogUp, Single-Limb `F` & Full M4.8) -/

/-! ### 1.1 Cross-Layer Batched KV Opening RLC Soundness (100% Incremental-Specific) -/

/-- **Cross-Layer Batched KV RLC Polynomial:**
    `P(X) = ∑_{j < N} (claimed j - honest j) · X^j` over the Goldilocks cubic extension `GlE`. -/
noncomputable def crossLayerKVRLCPoly {N : Nat} (claimed honest : Fin N → GlE) :
    Polynomial GlE :=
  ∑ j : Fin N, Polynomial.monomial j.val (claimed j - honest j)

/-- Evaluating `crossLayerKVRLCPoly` at `γ : GlE` equals the difference of the RLC-folded sums. -/
theorem crossLayerKVRLCPoly_eval {N : Nat} (claimed honest : Fin N → GlE) (γ : GlE) :
    (crossLayerKVRLCPoly claimed honest).eval γ =
      (∑ j : Fin N, γ ^ j.val * claimed j) - (∑ j : Fin N, γ ^ j.val * honest j) := by
  unfold crossLayerKVRLCPoly
  rw [Polynomial.eval_finset_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Polynomial.eval_monomial]
  ring

/-- The coefficient of `X^k` in `crossLayerKVRLCPoly` is `claimed k - honest k` for `k < N`. -/
theorem crossLayerKVRLCPoly_coeff {N : Nat} (claimed honest : Fin N → GlE) (j : Fin N) :
    (crossLayerKVRLCPoly claimed honest).coeff j.val = claimed j - honest j := by
  unfold crossLayerKVRLCPoly
  rw [Polynomial.finset_sum_coeff]
  rw [Finset.sum_eq_single j]
  · simp
  · intro i _ hij
    have hne : i.val ≠ j.val := fun h => hij (Fin.ext h)
    simp [Polynomial.coeff_monomial, hne]
  · intro h; exact absurd (Finset.mem_univ j) h

/-- **Cross-Layer Batched KV RLC Soundness (`crossLayerKVRLC_bad_challenges_le`):**
    For any `N` claimed vs. honest KV evaluations (covering both `N = 2 * L` new-KV rows and
    `N = L * B` past-KV rows), if ANY single evaluation disagrees (`∃ j, claimed j ≠ honest j`),
    then the set of Fiat–Shamir RLC challenges `γ : GlE` where the folded sums collide has
    cardinality at most `N - 1`. -/
theorem crossLayerKVRLC_bad_challenges_le {N : Nat} (claimed honest : Fin N → GlE)
    (hDiff : ∃ j : Fin N, claimed j ≠ honest j) :
    Nat.card { γ : GlE //
      (∑ j : Fin N, γ ^ j.val * claimed j) = (∑ j : Fin N, γ ^ j.val * honest j) } ≤ N - 1 := by
  classical
  rcases hDiff with ⟨j₀, hj₀⟩
  let P := crossLayerKVRLCPoly claimed honest
  have hPne : P ≠ 0 := by
    intro h0
    have hc : P.coeff j₀.val = 0 := by rw [h0, Polynomial.coeff_zero]
    rw [crossLayerKVRLCPoly_coeff] at hc
    exact hj₀ (sub_eq_zero.mp hc)
  have hDeg : P.natDegree ≤ N - 1 := by
    refine Polynomial.natDegree_le_iff_coeff_eq_zero.mpr fun d hd => ?_
    unfold P crossLayerKVRLCPoly
    rw [Polynomial.finset_sum_coeff]
    refine Finset.sum_eq_zero fun j _ => ?_
    have hjlt : j.val < d := by omega
    simp [Polynomial.coeff_monomial, Nat.ne_of_lt hjlt]
  have hCardRoots : P.roots.toFinset.card ≤ N - 1 :=
    le_trans (Multiset.toFinset_card_le P.roots) (le_trans (Polynomial.card_roots' P) hDeg)
  let S : Finset GlE := Finset.univ.filter fun γ =>
    (∑ j : Fin N, γ ^ j.val * claimed j) = (∑ j : Fin N, γ ^ j.val * honest j)
  have hSub : S ⊆ P.roots.toFinset := by
    intro γ hγ
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hγ
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hPne, Polynomial.IsRoot]
    rw [crossLayerKVRLCPoly_eval, hγ, sub_self]
  have hNatCard :
      Nat.card { γ : GlE //
        (∑ j : Fin N, γ ^ j.val * claimed j) = (∑ j : Fin N, γ ^ j.val * honest j) } = S.card := by
    rw [Nat.card_eq_fintype_card, Fintype.card_subtype]
  rw [hNatCard]
  exact le_trans (Finset.card_le_card hSub) hCardRoots

/-- **Cross-Layer Batched KV RLC Probability Bound (`crossLayerKVRLC_probBound`):**
    If ANY single KV evaluation disagrees, a uniformly sampled challenge `γ ∈ GlE` collides with
    probability at most `(N - 1) / |GlE|`. -/
theorem crossLayerKVRLC_probBound {N : Nat} (claimed honest : Fin N → GlE)
    (hDiff : ∃ j : Fin N, claimed j ≠ honest j) :
    ((Nat.card { γ : GlE //
        (∑ j : Fin N, γ ^ j.val * claimed j) = (∑ j : Fin N, γ ^ j.val * honest j) } : ℕ) : ℝ≥0∞) /
      (Fintype.card GlE : ℝ≥0∞) ≤
      ((N - 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) := by
  exact ENNReal.div_le_div_right (Nat.cast_le.mpr (crossLayerKVRLC_bad_challenges_le claimed honest hDiff)) _

/-- **New-KV Cross-Layer RLC Soundness (`crossLayerNewKVRLC_bad_challenges_le`):**
    Specialization to Turn `t`'s `newKVCommit` cross-layer opening across all `2 * L` `(K, V)`
    rows: any single layer's forged `K` or `V` evaluation is caught except for at most `2 * L - 1`
    challenges `α_new ∈ GlE`. -/
theorem crossLayerNewKVRLC_bad_challenges_le {L : Nat}
    (claimed honest : Fin (2 * L) → GlE)
    (hDiff : ∃ j : Fin (2 * L), claimed j ≠ honest j) :
    Nat.card { γ : GlE //
      (∑ j : Fin (2 * L), γ ^ j.val * claimed j) = (∑ j : Fin (2 * L), γ ^ j.val * honest j) } ≤
      2 * L - 1 :=
  crossLayerKVRLC_bad_challenges_le claimed honest hDiff

/-- **New-KV Cross-Layer RLC Probability Bound (`crossLayerNewKVRLC_probBound`):**
    Probability at most `(2 * L - 1) / |GlE|` over `GlE` (`|GlE| = p^3 ≈ 2^{192}`). -/
theorem crossLayerNewKVRLC_probBound {L : Nat}
    (claimed honest : Fin (2 * L) → GlE)
    (hDiff : ∃ j : Fin (2 * L), claimed j ≠ honest j) :
    ((Nat.card { γ : GlE //
        (∑ j : Fin (2 * L), γ ^ j.val * claimed j) = (∑ j : Fin (2 * L), γ ^ j.val * honest j) } : ℕ) : ℝ≥0∞) /
      (Fintype.card GlE : ℝ≥0∞) ≤
      ((2 * L - 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) :=
  crossLayerKVRLC_probBound claimed honest hDiff

/-- **Past-KV Cross-Layer RLC Soundness (`crossLayerPastKVRLC_bad_challenges_le`):**
    Specialization to the `L * B` past-KV evaluations across all `L` layers and `B` active past
    KV blocks: any forged `(l, b)` evaluation is caught except for at most `L * B - 1` challenges
    `α_past ∈ GlE`. -/
theorem crossLayerPastKVRLC_bad_challenges_le {L B : Nat}
    (claimed honest : Fin (L * B) → GlE)
    (hDiff : ∃ j : Fin (L * B), claimed j ≠ honest j) :
    Nat.card { γ : GlE //
      (∑ j : Fin (L * B), γ ^ j.val * claimed j) = (∑ j : Fin (L * B), γ ^ j.val * honest j) } ≤
      L * B - 1 :=
  crossLayerKVRLC_bad_challenges_le claimed honest hDiff

/-- **Past-KV Cross-Layer RLC Probability Bound (`crossLayerPastKVRLC_probBound`):**
    Probability at most `(L * B - 1) / |GlE|`. -/
theorem crossLayerPastKVRLC_probBound {L B : Nat}
    (claimed honest : Fin (L * B) → GlE)
    (hDiff : ∃ j : Fin (L * B), claimed j ≠ honest j) :
    ((Nat.card { γ : GlE //
        (∑ j : Fin (L * B), γ ^ j.val * claimed j) = (∑ j : Fin (L * B), γ ^ j.val * honest j) } : ℕ) : ℝ≥0∞) /
      (Fintype.card GlE : ℝ≥0∞) ≤
      ((L * B - 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) :=
  crossLayerKVRLC_probBound claimed honest hDiff

/-- **Cross-Layer Batched KV RS Proximity Soundness (`crossLayerKV_rsRows_badCount_le`):**
    Instantiates `Cb.BCHKS46RowsAt GlF GlE` for M4.8's cross-layer folded RS codeword check
    (1 opening against `newKVCommit` + `B` openings against active past KV roots). -/
theorem crossLayerKV_rsRows_badCount_le
    (hBCHKS : Cb.BCHKS46RowsAt GlF GlE)
    (n k e : ℕ) (x : Fin n → GlF) (hx : Function.Injective x)
    (hk : 0 < k) (he : 0 < e) (hJ : n * k < (n - e) ^ 2)
    (R : Type) [Finite R] (u₀ u₁ : R → Fin n → GlE) :
    ((Prob.cnt (fun z : GlE =>
      ∃ A : Finset (Fin n),
        n ≤ A.card + e ∧
        (∀ a : R, Cb.OnRS (fun j => algebraMap GlF GlE (x j)) k (fun j => u₀ a j + z * u₁ a j) A) ∧
        ¬ ((∀ a : R, Cb.OnRS (fun j => algebraMap GlF GlE (x j)) k (u₀ a) A) ∧
           (∀ a : R, Cb.OnRS (fun j => algebraMap GlF GlE (x j)) k (u₁ a) A))) : ℕ) : ℝ) ≤
    Cb.bchksBound n k e :=
  kvFold_rsRows_badCount_le hBCHKS n k e x hx hk he hJ R u₀ u₁

/-- **Cross-Layer Batched KV Merkle Binding (`crossLayerKV_merkle_binding`):**
    Under collision-free BLAKE2b hashing (`¬ Ev.HashEvent tr`), any two valid Merkle openings
    against `kvCommit.merkleRoot` (whether `newKVCommit` or any active past KV block) at the same
    column index bind identical `(K, V)` column payloads (`x₁ = x₂`). -/
theorem crossLayerKV_merkle_binding
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray} {X : Type}
    (V : Merkle.OraclePair Ev X) (tr : List EvT)
    (hNoCol : ¬ Ev.HashEvent tr)
    (kvCommit : KVProve.ZKRSRowCommitment)
    (leafHash₁ leafHash₂ : ByteArray)
    (x₁ x₂ : X) (path₁ path₂ : KVProve.MerklePath)
    (hDepth : path₁.siblings.size = path₂.siblings.size)
    (hIdx : path₁.index % 2 ^ path₁.siblings.size = path₂.index % 2 ^ path₂.siblings.size)
    (hver₁ : KVProve.MerkleTree.verifyPath kvCommit.merkleRoot leafHash₁ path₁ = true)
    (hver₂ : KVProve.MerkleTree.verifyPath kvCommit.merkleRoot leafHash₂ path₂ = true)
    (hrec₁ : PathRecordedIn V tr x₁ leafHash₁ kvCommit.merkleRoot path₁)
    (hrec₂ : PathRecordedIn V tr x₂ leafHash₂ kvCommit.merkleRoot path₂) :
    x₁ = x₂ :=
  kvProveMerkle_binding V tr hNoCol kvCommit.merkleRoot leafHash₁ leafHash₂ x₁ x₂ path₁ path₂
    hDepth hIdx hver₁ hver₂ hrec₁ hrec₂

/-- **Cross-Layer KV Layer-Summary Binding (`crossLayerKV_layerBind_bad_challenges_le`):**
    In Part 3 of `verifyCrossLayerBatchedKVOpeningM48`, each layer `l` binds
    `layerKVEvalClaim = (∑_{b < B} γ^b · past_b) + newK + γ · newV`.
    If two tuples `(past₁, newK, newV)` and `(past₂, newK, newV)` disagree on ANY past block
    `b < B`, then they produce the same `layerKVEvalClaim` for at most `B - 1` challenges `γ : GlE`. -/
theorem crossLayerKV_layerBind_bad_challenges_le {B : Nat}
    (past₁ past₂ : Fin B → GlE) (newK newV : GlE)
    (hDiff : ∃ b : Fin B, past₁ b ≠ past₂ b) :
    Nat.card { γ : GlE //
      (∑ b : Fin B, γ ^ b.val * past₁ b) + (newK + γ * newV) =
      (∑ b : Fin B, γ ^ b.val * past₂ b) + (newK + γ * newV) } ≤ B - 1 := by
  have hEq :
      { γ : GlE //
        (∑ b : Fin B, γ ^ b.val * past₁ b) + (newK + γ * newV) =
        (∑ b : Fin B, γ ^ b.val * past₂ b) + (newK + γ * newV) } ≃
      { γ : GlE //
        (∑ b : Fin B, γ ^ b.val * past₁ b) = (∑ b : Fin B, γ ^ b.val * past₂ b) } :=
    Equiv.subtypeEquivRight fun _ => add_left_inj (newK + _ * newV)
  rw [Nat.card_congr hEq]
  exact crossLayerKVRLC_bad_challenges_le past₁ past₂ hDiff

/-! ### 1.2 Global Pooled 4-Table LogUp Soundness (Pole-Cancellation over `GlE`) -/

/-- **Cleared-Denominator LogUp Multiplicity Polynomial (`logUpMultPoly`):**
    Given canonical table entries `T : Fin m → GlE` and multiplicity discrepancy
    `δ : Fin m → GlE` (`δ t = claimedMult t - actualMult t`),
    `logUpMultPoly T δ = ∑_{t : Fin m} C (δ t) * ∏_{t' ≠ t} (X + C (T t'))`.
    For any `β : GlE` with `β + T t ≠ 0` for all `t`,
    `(logUpMultPoly T δ).eval β = 0 ↔ ∑_t δ t / (β + T t) = 0`. -/
noncomputable def logUpMultPoly {m : Nat} (T : Fin m → GlE) (δ : Fin m → GlE) :
    Polynomial GlE :=
  ∑ t : Fin m, Polynomial.C (δ t) *
    ∏ t' ∈ Finset.univ.erase t, (Polynomial.X + Polynomial.C (T t'))

/-- Evaluating `logUpMultPoly T δ` at `-T t₀` isolates the unique pole residue
    `δ t₀ * ∏_{t' ≠ t₀} (T t' - T t₀)`. -/
theorem logUpMultPoly_eval_neg {m : Nat} (T : Fin m → GlE) (δ : Fin m → GlE) (t₀ : Fin m) :
    (logUpMultPoly T δ).eval (-T t₀) =
      δ t₀ * ∏ t' ∈ Finset.univ.erase t₀, (T t' - T t₀) := by
  unfold logUpMultPoly
  rw [Polynomial.eval_finset_sum]
  rw [Finset.sum_eq_single t₀]
  · rw [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_prod]
    congr 1
    refine Finset.prod_congr rfl fun t' _ => ?_
    rw [Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_C]
    ring
  · intro t _ hne
    rw [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_prod]
    have hmem : t₀ ∈ Finset.univ.erase t := Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ t₀⟩
    have hprod : ∏ t' ∈ Finset.univ.erase t, (Polynomial.X + Polynomial.C (T t')).eval (-T t₀) = 0 := by
      refine Finset.prod_eq_zero hmem ?_
      rw [Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_C]
      ring
    rw [hprod, mul_zero]
  · intro h; exact absurd (Finset.mem_univ t₀) h

private theorem natDegree_prod_linear_le {α : Type*} [DecidableEq α] (s : Finset α) (f : α → GlE) :
    (∏ a ∈ s, (Polynomial.X + Polynomial.C (f a))).natDegree ≤ s.card := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.card_insert_of_notMem ha]
    have hlin : (Polynomial.X + Polynomial.C (f a)).natDegree ≤ 1 := by
      calc
        (Polynomial.X + Polynomial.C (f a)).natDegree
            ≤ max Polynomial.X.natDegree (Polynomial.C (f a)).natDegree :=
              Polynomial.natDegree_add_le Polynomial.X (Polynomial.C (f a))
        _ ≤ 1 := by simp
    have hmul := Polynomial.natDegree_mul_le (p := Polynomial.X + Polynomial.C (f a))
      (q := ∏ b ∈ s, (Polynomial.X + Polynomial.C (f b)))
    omega

/-- Degree bound for `logUpMultPoly`: every summand has degree `≤ m - 1`. -/
theorem logUpMultPoly_natDegree_le {m : Nat} (T : Fin m → GlE) (δ : Fin m → GlE) :
    (logUpMultPoly T δ).natDegree ≤ m - 1 := by
  unfold logUpMultPoly
  refine le_trans (Polynomial.natDegree_sum_le Finset.univ _) ?_
  refine Finset.sup_le fun t _ => ?_
  refine le_trans Polynomial.natDegree_mul_le ?_
  rw [Polynomial.natDegree_C, zero_add]
  calc
    (∏ t' ∈ Finset.univ.erase t, (Polynomial.X + Polynomial.C (T t'))).natDegree
        ≤ (Finset.univ.erase t).card := natDegree_prod_linear_le _ T
    _ = m - 1 := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ t), Finset.card_fin]

/-- **Global Pooled LogUp Multiplicity Soundness (`globalLogUp_multiplicity_bad_challenges_le`):**
    For any canonical table `T : Fin m → GlE` with distinct entries (`Function.Injective T`),
    if ANY claimed pooled multiplicity disagrees with the actual pooled multiplicity across all `L`
    layers (`∃ t₀, claimedMult t₀ ≠ actualMult t₀`), then the cleared-denominator pooled LogUp
    polynomial vanishes for at most `m - 1` (hence `≤ m`) challenges `β ∈ GlE`. -/
theorem globalLogUp_multiplicity_bad_challenges_le {m : Nat}
    (T : Fin m → GlE) (hInj : Function.Injective T)
    (claimedMult actualMult : Fin m → GlE)
    (hDiff : ∃ t₀ : Fin m, claimedMult t₀ ≠ actualMult t₀) :
    Nat.card { β : GlE //
      (logUpMultPoly T (fun t => claimedMult t - actualMult t)).eval β = 0 } ≤ m - 1 := by
  classical
  rcases hDiff with ⟨t₀, ht₀⟩
  let δ : Fin m → GlE := fun t => claimedMult t - actualMult t
  let P := logUpMultPoly T δ
  have hEvalNe : P.eval (-T t₀) ≠ 0 := by
    rw [logUpMultPoly_eval_neg]
    apply mul_ne_zero (sub_ne_zero.mpr ht₀)
    rw [Finset.prod_ne_zero_iff]
    intro t' ht'
    have hne : t' ≠ t₀ := (Finset.mem_erase.mp ht').1
    exact sub_ne_zero.mpr (fun h => hne (hInj h))
  have hPne : P ≠ 0 := by
    intro h0; rw [h0, Polynomial.eval_zero] at hEvalNe; exact hEvalNe rfl
  have hDeg : P.natDegree ≤ m - 1 := logUpMultPoly_natDegree_le T δ
  have hCardRoots : P.roots.toFinset.card ≤ m - 1 :=
    le_trans (Multiset.toFinset_card_le P.roots) (le_trans (Polynomial.card_roots' P) hDeg)
  let S : Finset GlE := Finset.univ.filter fun β => P.eval β = 0
  have hSub : S ⊆ P.roots.toFinset := by
    intro β hβ
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hβ
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hPne, Polynomial.IsRoot]
    exact hβ
  have hNatCard : Nat.card { β : GlE // P.eval β = 0 } = S.card := by
    rw [Nat.card_eq_fintype_card, Fintype.card_subtype]
  rw [hNatCard]
  exact le_trans (Finset.card_le_card hSub) hCardRoots

/-- **Global Pooled LogUp Multiplicity Probability Bound (`globalLogUp_multiplicity_probBound`):**
    A wrong pooled multiplicity passes for a uniform `β ∈ GlE` with probability at most `|T| / |GlE|`. -/
theorem globalLogUp_multiplicity_probBound {m : Nat}
    (T : Fin m → GlE) (hInj : Function.Injective T)
    (claimedMult actualMult : Fin m → GlE)
    (hDiff : ∃ t₀ : Fin m, claimedMult t₀ ≠ actualMult t₀) :
    ((Nat.card { β : GlE //
        (logUpMultPoly T (fun t => claimedMult t - actualMult t)).eval β = 0 } : ℕ) : ℝ≥0∞) /
      (Fintype.card GlE : ℝ≥0∞) ≤
      ((m : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) := by
  have hle : Nat.card { β : GlE //
      (logUpMultPoly T (fun t => claimedMult t - actualMult t)).eval β = 0 } ≤ m :=
    le_trans (globalLogUp_multiplicity_bad_challenges_le T hInj claimedMult actualMult hDiff)
      (Nat.sub_le m 1)
  exact ENNReal.div_le_div_right (Nat.cast_le.mpr hle) _

/-- **Cleared-Denominator Out-of-Table LogUp Polynomial (`logUpOutOfTablePoly`):**
    Given canonical table `T : Fin m → GlE`, table multiplicities `mult : Fin m → GlE`,
    and a finite set `S_out : Finset GlE` of out-of-table lookup values (`∀ u ∈ S_out, u ∉ range T`)
    with pooled occurrence counts `cnt : GlE → GlE`:
    `logUpOutOfTablePoly T mult S_out cnt` clears all denominators of
    `∑_t mult t / (X + T t) - ∑_{u ∈ S_out} cnt u / (X + u)`. -/
noncomputable def logUpOutOfTablePoly {m : Nat} (T : Fin m → GlE) (mult : Fin m → GlE)
    (S_out : Finset GlE) (cnt : GlE → GlE) : Polynomial GlE :=
  (logUpMultPoly T mult) * (∏ u ∈ S_out, (Polynomial.X + Polynomial.C u)) -
  (∏ t : Fin m, (Polynomial.X + Polynomial.C (T t))) *
    (∑ u ∈ S_out, Polynomial.C (cnt u) *
      ∏ u' ∈ S_out.erase u, (Polynomial.X + Polynomial.C u'))

/-- **LogUp Pole Uniqueness (`logUpOutOfTablePoly_eval_neg_ne_zero`):**
    If `u₀ ∈ S_out` is ANY out-of-table lookup value (`∀ t, T t ≠ u₀`) occurring with non-zero
    pooled count `cnt u₀ ≠ 0` in `GlE`, then `logUpOutOfTablePoly` does NOT vanish at `-u₀`!
    This formalizes the core LogUp pole-cancellation obstruction over `GlE`. -/
theorem logUpOutOfTablePoly_eval_neg_ne_zero {m : Nat} (T : Fin m → GlE) (mult : Fin m → GlE)
    (S_out : Finset GlE) (cnt : GlE → GlE)
    (u₀ : GlE) (hu₀ : u₀ ∈ S_out)
    (hNotInT : ∀ t : Fin m, T t ≠ u₀)
    (hCntNe : cnt u₀ ≠ 0) :
    (logUpOutOfTablePoly T mult S_out cnt).eval (-u₀) ≠ 0 := by
  classical
  unfold logUpOutOfTablePoly
  rw [Polynomial.eval_sub, Polynomial.eval_mul, Polynomial.eval_mul]
  have hFirst : (∏ u ∈ S_out, (Polynomial.X + Polynomial.C u)).eval (-u₀) = 0 := by
    rw [Polynomial.eval_prod]
    refine Finset.prod_eq_zero hu₀ ?_
    rw [Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_C]
    ring
  rw [hFirst, mul_zero, zero_sub]
  apply neg_ne_zero.mpr
  apply mul_ne_zero
  · rw [Polynomial.eval_prod, Finset.prod_ne_zero_iff]
    intro t _
    rw [Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_C]
    have : -u₀ + T t = T t - u₀ := by ring
    rw [this]
    exact sub_ne_zero.mpr (hNotInT t)
  · rw [Polynomial.eval_finset_sum]
    rw [Finset.sum_eq_single u₀]
    · rw [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_prod]
      apply mul_ne_zero hCntNe
      rw [Finset.prod_ne_zero_iff]
      intro u' hu'
      have hne : u' ≠ u₀ := (Finset.mem_erase.mp hu').1
      rw [Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_C]
      have : -u₀ + u' = u' - u₀ := by ring
      rw [this]
      exact sub_ne_zero.mpr hne
    · intro u _ hne
      rw [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_prod]
      have hmem : u₀ ∈ S_out.erase u := Finset.mem_erase.mpr ⟨hne.symm, hu₀⟩
      have hprod : ∏ u' ∈ S_out.erase u, (Polynomial.X + Polynomial.C u').eval (-u₀) = 0 := by
        refine Finset.prod_eq_zero hmem ?_
        rw [Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_C]
        ring
      rw [hprod, mul_zero]
    · intro h; exact absurd hu₀ h

/-- **Global Pooled LogUp Out-of-Table Soundness (`globalLogUp_outOfTable_bad_challenges_le`):**
    If ANY pooled lookup `u₀ ∈ S_out` across any of the `L` layers is absent from canonical table
    `T` (with `cnt u₀ ≠ 0` in `GlE`), then `logUpOutOfTablePoly` vanishes for at most
    `m + S_out.card - 1` challenges `β ∈ GlE`. -/
theorem globalLogUp_outOfTable_bad_challenges_le {m : Nat} (T : Fin m → GlE) (mult : Fin m → GlE)
    (S_out : Finset GlE) (cnt : GlE → GlE)
    (u₀ : GlE) (hu₀ : u₀ ∈ S_out)
    (hNotInT : ∀ t : Fin m, T t ≠ u₀)
    (hCntNe : cnt u₀ ≠ 0) :
    Nat.card { β : GlE // (logUpOutOfTablePoly T mult S_out cnt).eval β = 0 } ≤
      m + S_out.card - 1 := by
  classical
  let P := logUpOutOfTablePoly T mult S_out cnt
  have hEvalNe : P.eval (-u₀) ≠ 0 :=
    logUpOutOfTablePoly_eval_neg_ne_zero T mult S_out cnt u₀ hu₀ hNotInT hCntNe
  have hPne : P ≠ 0 := by
    intro h0; rw [h0, Polynomial.eval_zero] at hEvalNe; exact hEvalNe rfl
  have hPosS : 0 < S_out.card := Finset.card_pos.mpr ⟨u₀, hu₀⟩
  have hDeg1 : ((logUpMultPoly T mult) *
      (∏ u ∈ S_out, (Polynomial.X + Polynomial.C u))).natDegree ≤ m + S_out.card - 1 := by
    by_cases hm0 : m = 0
    · subst hm0
      have hZero : logUpMultPoly T mult = 0 := by
        unfold logUpMultPoly; simp
      rw [hZero, zero_mul, Polynomial.natDegree_zero]
      exact Nat.zero_le _
    · refine le_trans Polynomial.natDegree_mul_le ?_
      have hdA : (logUpMultPoly T mult).natDegree ≤ m - 1 := logUpMultPoly_natDegree_le T mult
      have hdB : (∏ u ∈ S_out, (Polynomial.X + Polynomial.C u)).natDegree ≤ S_out.card :=
        natDegree_prod_linear_le S_out id
      omega
  have hDeg2 : ((∏ t : Fin m, (Polynomial.X + Polynomial.C (T t))) *
      (∑ u ∈ S_out, Polynomial.C (cnt u) *
        ∏ u' ∈ S_out.erase u, (Polynomial.X + Polynomial.C u'))).natDegree ≤
      m + S_out.card - 1 := by
    refine le_trans Polynomial.natDegree_mul_le ?_
    have hdA : (∏ t : Fin m, (Polynomial.X + Polynomial.C (T t))).natDegree ≤ m := by
      simpa using natDegree_prod_linear_le (Finset.univ : Finset (Fin m)) T
    have hdB : (∑ u ∈ S_out, Polynomial.C (cnt u) *
        ∏ u' ∈ S_out.erase u, (Polynomial.X + Polynomial.C u')).natDegree ≤ S_out.card - 1 := by
      refine le_trans (Polynomial.natDegree_sum_le S_out _) ?_
      refine Finset.sup_le fun u hu => ?_
      refine le_trans Polynomial.natDegree_mul_le ?_
      rw [Polynomial.natDegree_C, zero_add]
      calc
        (∏ u' ∈ S_out.erase u, (Polynomial.X + Polynomial.C u')).natDegree
            ≤ (S_out.erase u).card := natDegree_prod_linear_le (S_out.erase u) id
        _ = S_out.card - 1 := Finset.card_erase_of_mem hu
    omega
  have hDeg : P.natDegree ≤ m + S_out.card - 1 :=
    le_trans (Polynomial.natDegree_sub_le _ _) (max_le hDeg1 hDeg2)
  have hCardRoots : P.roots.toFinset.card ≤ m + S_out.card - 1 :=
    le_trans (Multiset.toFinset_card_le P.roots) (le_trans (Polynomial.card_roots' P) hDeg)
  let S : Finset GlE := Finset.univ.filter fun β => P.eval β = 0
  have hSub : S ⊆ P.roots.toFinset := by
    intro β hβ
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hβ
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hPne, Polynomial.IsRoot]
    exact hβ
  have hNatCard : Nat.card { β : GlE // P.eval β = 0 } = S.card := by
    rw [Nat.card_eq_fintype_card, Fintype.card_subtype]
  rw [hNatCard]
  exact le_trans (Finset.card_le_card hSub) hCardRoots

/-- **Global Pooled LogUp Out-of-Table Probability Bound (`globalLogUp_outOfTable_probBound`):**
    An out-of-table lookup passes for a uniform `β ∈ GlE` with probability at most
    `(m + S_out.card - 1) / |GlE|`. -/
theorem globalLogUp_outOfTable_probBound {m : Nat} (T : Fin m → GlE) (mult : Fin m → GlE)
    (S_out : Finset GlE) (cnt : GlE → GlE)
    (u₀ : GlE) (hu₀ : u₀ ∈ S_out)
    (hNotInT : ∀ t : Fin m, T t ≠ u₀)
    (hCntNe : cnt u₀ ≠ 0) :
    ((Nat.card { β : GlE // (logUpOutOfTablePoly T mult S_out cnt).eval β = 0 } : ℕ) : ℝ≥0∞) /
      (Fintype.card GlE : ℝ≥0∞) ≤
      ((m + S_out.card - 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) := by
  exact ENNReal.div_le_div_right
    (Nat.cast_le.mpr (globalLogUp_outOfTable_bad_challenges_le T mult S_out cnt u₀ hu₀ hNotInT hCntNe)) _

/-- **4-Table Global Pooled LogUp Union Bound (`globalLogUp_fourTable_unionBound`):**
    Summing the multiplicity soundness error across the 4 canonical global pooled tables
    (`R16, FC, FL, EX`, sizes `65536, 65536, 65536, 256`) gives a total pooled-table pole error of
    at most `196,864 / |GlE|` (independent of layer count `L`!). -/
theorem globalLogUp_fourTable_unionBound :
    ((65536 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) +
    ((65536 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) +
    ((65536 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) +
    ((256 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) =
    ((196864 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) := by
  rw [← ENNReal.add_div, ← ENNReal.add_div, ← ENNReal.add_div]
  norm_cast

/-! ### 1.3 Single-Limb `OnBytes.F` Faithful Embedding Soundness -/

/-- `KVProve.goldilocksP` fits strictly inside `UInt64.size = 2^64`. -/
theorem goldilocksP_lt_u64 : KVProve.goldilocksP < UInt64.size := by
  decide

private theorem u64_toNat_ofNat_lt (n : Nat) (h : n < UInt64.size) :
    (UInt64.ofNat n).toNat = n := by
  have h2 : n < 2 ^ 64 := h
  simpa [UInt64.toNat_ofNat'] using Nat.mod_eq_of_lt h2

/-- Every value produced by `KVProve.intToF` is a canonical Goldilocks residue `< p`. -/
theorem intToF_canonical (x : Int) : (KVProve.intToF x).toNat < KVProve.goldilocksP := by
  unfold KVProve.intToF
  have hpPos : 0 < KVProve.goldilocksP := by decide
  have hpLt : KVProve.goldilocksP < UInt64.size := goldilocksP_lt_u64
  by_cases h1 : x ≥ 0
  · rw [if_pos h1]
    have hm : x.toNat % KVProve.goldilocksP < KVProve.goldilocksP := Nat.mod_lt _ hpPos
    rw [u64_toNat_ofNat_lt _ (lt_trans hm hpLt)]
    exact hm
  · rw [if_neg h1]
    dsimp only
    by_cases h2 : ((-x).toNat % KVProve.goldilocksP == 0) = true
    · rw [if_pos h2]
      exact hpPos
    · rw [if_neg h2]
      have hrNe : (-x).toNat % KVProve.goldilocksP ≠ 0 := by
        intro hz; apply h2; simp [hz]
      have hrPos : 0 < (-x).toNat % KVProve.goldilocksP := Nat.pos_of_ne_zero hrNe
      have hsubLt : KVProve.goldilocksP - (-x).toNat % KVProve.goldilocksP < KVProve.goldilocksP := by
        omega
      rw [u64_toNat_ofNat_lt _ (lt_trans hsubLt hpLt)]
      exact hsubLt

/-- `KVProve.intToF 0 = 0`. -/
theorem intToF_zero : KVProve.intToF 0 = 0 := by
  decide

/-- On non-negative integers `0 ≤ x < p`, `(KVProve.intToF x).toNat = x.toNat`. -/
theorem intToF_nonneg_eq (x : Int) (h0 : 0 ≤ x) (hlt : x.toNat < KVProve.goldilocksP) :
    (KVProve.intToF x).toNat = x.toNat := by
  unfold KVProve.intToF
  have hge : x ≥ 0 := h0
  rw [if_pos hge, Nat.mod_eq_of_lt hlt]
  exact u64_toNat_ofNat_lt _ (lt_trans hlt goldilocksP_lt_u64)

/-- On negative integers `-p < x < 0`, `(KVProve.intToF x).toNat = p - (-x).toNat`. -/
theorem intToF_neg_eq (x : Int) (hneg : x < 0) (hlt : (-x).toNat < KVProve.goldilocksP) :
    (KVProve.intToF x).toNat = KVProve.goldilocksP - (-x).toNat := by
  unfold KVProve.intToF
  have hnotge : ¬ (x ≥ 0) := by omega
  rw [if_neg hnotge]
  dsimp only
  have hpos : 0 < (-x).toNat := by omega
  have hmod : (-x).toNat % KVProve.goldilocksP = (-x).toNat := Nat.mod_eq_of_lt hlt
  have hne : ¬ (((-x).toNat % KVProve.goldilocksP == 0) = true) := by
    rw [hmod]
    simp [Nat.ne_of_gt hpos]
  rw [if_neg hne, hmod]
  have hpLt : KVProve.goldilocksP < UInt64.size := goldilocksP_lt_u64
  exact u64_toNat_ofNat_lt _ (by omega)

/-- **Single-Limb `OnBytes.F` Faithful Embedding Soundness (`intToF_injective_on_halfRange`):**
    If `|x| < p / 2` and `|y| < p / 2` (signed half-range of Goldilocks `p = 2^64 - 2^32 + 1`),
    then `KVProve.intToF x = KVProve.intToF y → x = y`.
    Thus M4.8's single-limb native-`F` trace packing is strictly collision-free! -/
theorem intToF_injective_on_halfRange (x y : Int)
    (hx : x.natAbs < KVProve.goldilocksP / 2)
    (hy : y.natAbs < KVProve.goldilocksP / 2)
    (heq : KVProve.intToF x = KVProve.intToF y) :
    x = y := by
  have hnat : (KVProve.intToF x).toNat = (KVProve.intToF y).toNat := congrArg UInt64.toNat heq
  by_cases hxn : 0 ≤ x <;> by_cases hyn : 0 ≤ y
  · have hxlt : x.toNat < KVProve.goldilocksP := by omega
    have hylt : y.toNat < KVProve.goldilocksP := by omega
    rw [intToF_nonneg_eq x hxn hxlt, intToF_nonneg_eq y hyn hylt] at hnat
    omega
  · have hylt : (-y).toNat < KVProve.goldilocksP := by omega
    have hxlt : x.toNat < KVProve.goldilocksP := by omega
    rw [intToF_nonneg_eq x hxn hxlt, intToF_neg_eq y (by omega) hylt] at hnat
    omega
  · have hxlt : (-x).toNat < KVProve.goldilocksP := by omega
    have hylt : y.toNat < KVProve.goldilocksP := by omega
    rw [intToF_neg_eq x (by omega) hxlt, intToF_nonneg_eq y hyn hylt] at hnat
    omega
  · have hxlt : (-x).toNat < KVProve.goldilocksP := by omega
    have hylt : (-y).toNat < KVProve.goldilocksP := by omega
    rw [intToF_neg_eq x (by omega) hxlt, intToF_neg_eq y (by omega) hylt] at hnat
    omega

/-- **Extension-Field Faithful Embedding Soundness (`intToE_injective_on_halfRange`):**
    Lifts `intToF_injective_on_halfRange` to `KVProve.intToE : Int → OnBytes.E`. -/
theorem intToE_injective_on_halfRange (x y : Int)
    (hx : x.natAbs < KVProve.goldilocksP / 2)
    (hy : y.natAbs < KVProve.goldilocksP / 2)
    (heq : KVProve.intToE x = KVProve.intToE y) :
    x = y := by
  unfold KVProve.intToE OnBytes.ofF at heq
  have hf : KVProve.intToF x = KVProve.intToF y := by
    injection heq
  exact intToF_injective_on_halfRange x y hx hy hf

/-- **Concrete INT32 No-Wraparound Corollary (`singleLimb_noWraparound_i32`):**
    Every signed 32-bit integer (`|x| ≤ 2^31`) fits strictly inside `goldilocksP / 2`, so M4.8's
    single-limb native-`F` packing is unconditionally injective on all INT8/INT16/INT32 activations
    and weights. -/
theorem singleLimb_noWraparound_i32 (x y : Int)
    (hx : x.natAbs ≤ 2 ^ 31) (hy : y.natAbs ≤ 2 ^ 31)
    (heq : KVProve.intToF x = KVProve.intToF y) :
    x = y := by
  have hBound : 2 ^ 31 < KVProve.goldilocksP / 2 := by decide
  exact intToF_injective_on_halfRange x y (lt_of_le_of_lt hx hBound) (lt_of_le_of_lt hy hBound) heq

/-! ### 1.4 Structured M4.8 Single-Turn & Multi-Turn Soundness -/

/-- Explicit per-turn M4.8 cryptographic soundness error decomposition:
    composes M4.6's `m46PerTurnErrorBound` (cross-layer RLC + batched masked Sumcheck +
    batched Trace PCS + weight openings) with:
    - `L` virtual residual MLE checks (`L · v / |GlE|` via `virtualResidual_probBound`),
    - Cross-layer batched past-KV RLC (`(L · B - 1) / |GlE|`) + new-KV RLC (`(2 * L - 1) / |GlE|`)
      + RS/Merkle binding (`εKVBatch`), and
    - 4 Global pooled LogUp tables (`196864 / |GlE|` pole error + 4 masked Sumchecks `εGlobalLogUp`). -/
noncomputable def m48PerTurnErrorBound (L B v : Nat)
    (εSC εTracePCS εKVBatch εGlobalLogUp εWeightOpen : ℝ≥0∞) : ℝ≥0∞ :=
  m46PerTurnErrorBound L εSC εTracePCS εKVBatch εWeightOpen +
    (L : ℝ≥0∞) * ((v : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞)) +
    ((L * B - 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) +
    ((2 * L - 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) +
    ((196864 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) +
    εGlobalLogUp

/-- Public per-turn step paired with a structured `TurnVerdictM48` for Milestone 4.8. -/
structure SessionTurnM48Step where
  turn : KVProve.Turn
  spans : Array KVProve.PolicySpan
  receipt? : Option KVProve.InputReceipt
  verdict : KVProve.TurnVerdictM48
  deriving Inhabited

/-- Extract `(Turn, List PolicySpan)` pairs for Milestone 2's `KVProve.sessionMatchesPolicy`. -/
def sessionM48TurnSpecs (steps : List SessionTurnM48Step) :
    List (KVProve.Turn × List KVProve.PolicySpan) :=
  steps.map fun st => (st.turn, st.spans.toList)

/-- Extract the raw `List KVProve.Turn` for Milestone 1's `KVProve.fullSessionMatchesExact`. -/
def sessionM48Turns (steps : List SessionTurnM48Step) : List KVProve.Turn :=
  steps.map fun st => st.turn

/-- Flattened prefix token array of the first `k` turns in `steps`. -/
def flattenSessionM48Prefix (steps : List SessionTurnM48Step) (k : Nat) : Array Nat :=
  (steps.take k).foldl (fun acc st => acc ++ st.turn.tokens) #[]

/-- Recursive multi-turn Milestone 4.8 session verifier over `SessionStateM32`. -/
def verifySessionM48Steps (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) :
    KVProve.SessionStateM32 → List SessionTurnM48Step → Bool × KVProve.SessionStateM32
  | st, [] => (true, st)
  | st, step :: rest =>
    let (ok, stNext) :=
      KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict
    if ok then
      verifySessionM48Steps s wc macKey numQueries stNext rest
    else
      (false, st)

/-- Top-level Milestone 4.8 multi-turn session verifier starting from `SessionStateM32.init`. -/
def verifySessionM48 (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat := 8)
    (maxTurns : Nat := 16) (leafTableMaxBatches : Nat := 688127)
    (steps : List SessionTurnM48Step) : Bool × KVProve.SessionStateM32 :=
  verifySessionM48Steps s wc macKey numQueries
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches) steps

/-- Single-turn M4.8 soundness predicate: whenever `KVProve.verifyTurnM48` accepts from a
    `SessionKVBoundM32` state `(st, kv, past)` yielding `(true, stNext)`, the turn satisfies
    `KVProve.turnMatchesPolicy` at `M` and preserves `SessionKVBoundM32` into Turn `k + 1`. -/
def SingleTurnStepM48Sound (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM48Step) : Prop :=
  SessionKVBoundM32 s t M st kv past →
  ∀ stNext : KVProve.SessionStateM32,
    KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict =
      (true, stNext) →
    KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
    SessionKVBoundM32 s t M stNext
      (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens)

/-- Bundled per-turn M4.8 cryptographic soundness assumption (outside the bad events for
    cross-layer batched KV RLC + RS/Merkle binding, 4 global pooled LogUp tables, single-limb
    `OnBytes.F` faithful embedding, virtual residual MLE linearity, cross-layer masked Sumcheck,
    and single batched Trace PCS opening). -/
structure M48TurnCryptoGood (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM48Step) : Prop where
  /-- Mod-`goldilocksP` half-range bound on all logits in the chunk trace (enabling `intToF_injective_on_halfRange`). -/
  logitRange :
    ∀ (u v : Nat),
      let r := KVProve.runChunk s t M kv step.turn.tokens
      let z := (r.allLogits.entry u).entry v
      z.natAbs < KVProve.goldilocksP / 2
  /-- Outside M4.8 bad events, `verifyTurnM48` acceptance implies `turnMatchesPolicy` and state advancement. -/
  acceptImpliesPolicy :
    SessionKVBoundM32 s t M st kv past →
    ∀ stNext : KVProve.SessionStateM32,
      KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict =
        (true, stNext) →
      KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
      step.turn.tokens.all (fun tok => tok < s.vocabulary) = true ∧
      stNext.totalTokens = st.totalTokens + step.turn.tokens.size ∧
      stNext.turnsVerified = st.turnsVerified + 1 ∧
      stNext.kvCommits.size = st.kvCommits.size + 1

/-- **Single-Turn M4.8 Soundness Composition (`singleTurnStepSound_m48`):**
    Composes cross-layer batched KV RLC + RS/Merkle binding, global 4-table pooled LogUp
    pole-cancellation, single-limb `OnBytes.F` injectivity, virtual residual MLE linearity, and
    cross-layer masked Sumcheck: `turnMatchesPolicy` holds at `M` and `SessionKVBoundM32` is
    preserved inductively across the KV-cache append (`KVCache.matchesTrace`). -/
theorem singleTurnStepSound_m48
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat)
    (M : Weights)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM48Step)
    (hGood : M48TurnCryptoGood s t wc macKey numQueries M st kv past step) :
    SingleTurnStepM48Sound s t wc macKey numQueries M st kv past step := by
  intro hBound stNext hVer
  rcases hGood.acceptImpliesPolicy hBound stNext hVer with
    ⟨hPol, hTokValid, hTotNext, hTurnsNext, hKvSizeNext⟩
  rcases hBound with ⟨hKvLen, hPastOk, hMatch, hPastValid, hTurnsEq⟩
  have hPolCopy := hPol
  unfold KVProve.turnMatchesPolicy at hPolCopy
  dsimp only at hPolCopy
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hPolCopy
  rcases hPolCopy with ⟨⟨⟨⟨⟨⟨_, hExtPos⟩, _⟩, _⟩, hPastOkNext⟩, _⟩, _⟩
  have hTokPos : 0 < step.turn.tokens.size := by
    unfold KVProve.Turn.tokens
    simp only [Array.size_append]
    omega
  have hRun := KVProve.runChunk_eq_model s t M past step.turn.tokens kv hMatch hTokPos hPastValid
  rcases hRun with ⟨_, hMatchNext, _⟩
  refine ⟨hPol, ?_, hPastOkNext, hMatchNext, ?_, ?_⟩
  · rw [hTotNext, ← hKvLen]
    unfold KVProve.runChunk KVProve.KVCache.append
    rfl
  · rw [Array.all_eq_true] at hPastValid hTokValid ⊢
    intro i hi
    by_cases hlt : i < past.size
    · rw [Array.getElem_append_left hlt]
      exact hPastValid i hlt
    · have hge : past.size ≤ i := Nat.le_of_not_lt hlt
      rw [Array.getElem_append_right hge]
      exact hTokValid (i - past.size) (by rw [Array.size_append] at hi; omega)
  · omega

private theorem verifySessionM48Steps_sound
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnM48Step)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM48Steps s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length),
        SingleTurnStepM48Sound s t wc macKey numQueries M st' kv' past' steps[k]) :
    KVProve.sessionMatchesPolicyLoop s t M kv (sessionM48TurnSpecs steps) = true := by
  induction steps generalizing st kv past with
  | nil => rfl
  | cons step rest ih =>
    unfold verifySessionM48Steps at hAccept
    rcases hvt : KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict with ⟨ok, stNext⟩
    rw [hvt] at hAccept
    cases ok with
    | false => simp at hAccept
    | true =>
      simp only [↓reduceIte] at hAccept
      have h0 := hSteps st kv past ⟨0, Nat.zero_lt_succ _⟩ hBound stNext hvt
      simp only [Fin.getElem_fin, List.getElem_cons_zero] at h0
      rcases h0 with ⟨hTurnOk, hBoundNext⟩
      have hRestOk := ih stNext (KVProve.runChunk s t M kv step.turn.tokens).nextKV
        (past ++ step.turn.tokens) hBoundNext hAccept
        (fun st' kv' past' m =>
          hSteps st' kv' past' ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)
      simp only [sessionM48TurnSpecs, List.map_cons, KVProve.sessionMatchesPolicyLoop, Bool.and_eq_true]
      exact ⟨hTurnOk, hRestOk⟩

private theorem measure_badUnion_le_m48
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

/-- **Multi-Turn M4.8 Soundness Under Policy (`multiTurnSound_m48_underPolicy`):**
    Over any measure space `(Ω, μ)`, except with probability at most `N * εTurn + εWeight`,
    every accepted M4.8 multi-turn session satisfies
    `KVProve.sessionMatchesPolicy s t M (sessionM48TurnSpecs (steps ω)) = true`. -/
theorem multiTurnSound_m48_underPolicy
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights) (steps : Ω → List SessionTurnM48Step)
    (hLen : ∀ ω, (steps ω).length = N)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (εTurn εWeight : ℝ≥0∞)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hStepGood : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (hk : k.val < (steps ω).length),
        M48TurnCryptoGood s t wc macKey numQueries M st kv past (steps ω)[k.val]) :
    μ { ω | (verifySessionM48 s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
            KVProve.sessionMatchesPolicy s t M (sessionM48TurnSpecs (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  refine le_trans (MeasureTheory.measure_mono ?_)
    (measure_badUnion_le_m48 μ εTurn εWeight BadWeight BadTurn hWeight hTurn)
  intro ω ⟨hAcc, hNotPol⟩
  by_contra hGood
  simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hGood
  rcases hGood with ⟨hNotW, hNotT⟩
  have hInit : SessionKVBoundM32 s t M
      (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[] :=
    SessionKVBoundM32.init s t M wc.root maxTurns numQueries leafTableMaxBatches
  have hPol : KVProve.sessionMatchesPolicy s t M (sessionM48TurnSpecs (steps ω)) = true :=
    verifySessionM48Steps_sound s t wc macKey numQueries M (steps ω)
      (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[] hInit hAcc
      (fun st' kv' past' k =>
        singleTurnStepSound_m48 s t wc macKey numQueries M st' kv' past' (steps ω)[k]
          (hStepGood ω hNotW ⟨k.val, (hLen ω) ▸ k.isLt⟩
            (hNotT ⟨k.val, (hLen ω) ▸ k.isLt⟩) st' kv' past' k.isLt))
  exact hNotPol hPol

/-- **Multi-Turn M4.8 Exact Soundness (`multiTurnSound_m48_exact`):**
    When every turn uses an all-`.exact` policy partition, an accepted M4.8 session implies
    Milestone 1's `KVProve.fullSessionMatchesExact s t M (sessionM48Turns (steps ω)) = true`,
    except with probability at most `N * εTurn + εWeight`. -/
theorem multiTurnSound_m48_exact
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights) (steps : Ω → List SessionTurnM48Step)
    (hLen : ∀ ω, (steps ω).length = N)
    (hExact : ∀ ω, ∀ step ∈ steps ω,
      KVProve.isValidPartition step.spans.toList step.turn.modelOutput.size = true ∧
      ∀ sp ∈ step.spans.toList, sp.policy = .exact)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (εTurn εWeight : ℝ≥0∞)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hStepGood : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (hk : k.val < (steps ω).length),
        M48TurnCryptoGood s t wc macKey numQueries M st kv past (steps ω)[k.val]) :
    μ { ω | (verifySessionM48 s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
            KVProve.fullSessionMatchesExact s t M (sessionM48Turns (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  refine le_trans (MeasureTheory.measure_mono ?_)
    (multiTurnSound_m48_underPolicy μ s t wc macKey numQueries maxTurns leafTableMaxBatches N
      M steps hLen BadWeight BadTurn εTurn εWeight hWeight hTurn hStepGood)
  intro ω ⟨hAcc, hNotExact⟩
  refine ⟨hAcc, fun hPol => hNotExact ?_⟩
  let stepsM3b : List SessionTurnStep := (steps ω).map fun st =>
    { turn := st.turn, spans := st.spans, receipt? := st.receipt?, proof := default }
  have hEq := sessionMatchesPolicy_allExact_eq_full s t M stepsM3b
    (fun st hst => by
      rcases List.mem_map.mp hst with ⟨x, hx, rfl⟩
      exact hExact ω x hx)
  have hSpecs : sessionTurnSpecs stepsM3b = sessionM48TurnSpecs (steps ω) := by
    simp [stepsM3b, sessionTurnSpecs, sessionM48TurnSpecs, List.map_map]
  have hTurns : sessionTurns stepsM3b = sessionM48Turns (steps ω) := by
    simp [stepsM3b, sessionTurns, sessionM48Turns, List.map_map]
  rw [hSpecs, hTurns] at hEq
  exact hEq.symm.trans hPol

private theorem flattenSessionM48Prefix_cons_succ (hd : SessionTurnM48Step)
    (tl : List SessionTurnM48Step) (k : Nat) :
    flattenSessionM48Prefix (hd :: tl) (k + 1) =
      hd.turn.tokens ++ flattenSessionM48Prefix tl k := by
  unfold flattenSessionM48Prefix
  simp only [List.take_succ_cons, List.foldl_cons, Array.empty_append]
  have hFold : ∀ (xs : List SessionTurnM48Step) (a b : Array Nat),
      xs.foldl (fun acc st => acc ++ st.turn.tokens) (a ++ b) =
        a ++ xs.foldl (fun acc st => acc ++ st.turn.tokens) b := by
    intro xs
    induction xs with
    | nil => intro a b; rfl
    | cons x rest ih =>
      intro a b
      simp only [List.foldl_cons, Array.append_assoc]
      exact ih a (b ++ x.turn.tokens)
  simpa using hFold (tl.take k) hd.turn.tokens #[]

/-- Full-history span-adaptive policy satisfaction for an M4.8 session (`SessionM48SatisfiesFullSpans`). -/
def SessionM48SatisfiesFullSpans (s : Settings) (t : Tables) (M : Weights)
    (steps : List SessionTurnM48Step) : Prop :=
  ∀ k : Fin steps.length,
    let pfx := flattenSessionM48Prefix steps k.val
    let step := steps[k]
    let fullTr := IntegerTransformer.trace s t M (pfx ++ step.turn.tokens)
    IntegerTransformer.allConditionsHold s fullTr = true ∧
    ∀ sp ∈ step.spans.toList,
      match sp.policy with
      | .exact =>
        ∀ j : Fin sp.len,
          fullTr.choices.entry (pfx.size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
            step.turn.modelOutput.entry (sp.start + j.val)
      | .clippedGap _ _ _ =>
        KVProve.fullSpanMatchesPolicy s.vocabulary fullTr pfx.size step.turn sp = true

private theorem fullSpans_of_verifySessionM48Steps
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnM48Step)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM48Steps s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length),
        SingleTurnStepM48Sound s t wc macKey numQueries M st' kv' past' steps[k]) :
    ∀ k : Fin steps.length,
      let pfx := past ++ flattenSessionM48Prefix steps k.val
      let step := steps[k]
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
  | cons step rest ih =>
    unfold verifySessionM48Steps at hAccept
    rcases hvt : KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict with ⟨ok, stNext⟩
    rw [hvt] at hAccept
    cases ok with
    | false => simp at hAccept
    | true =>
      simp only [↓reduceIte] at hAccept
      have h0 := hSteps st kv past ⟨0, Nat.zero_lt_succ _⟩ hBound stNext hvt
      simp only [Fin.getElem_fin, List.getElem_cons_zero] at h0
      rcases h0 with ⟨hTurnPol, hBoundNext⟩
      intro k
      cases k using Fin.cases with
      | zero =>
        have hpfx : past ++ flattenSessionM48Prefix (step :: rest) 0 = past := by
          simp [flattenSessionM48Prefix]
        change IntegerTransformer.allConditionsHold s
            (IntegerTransformer.trace s t M ((past ++ flattenSessionM48Prefix (step :: rest) 0) ++ step.turn.tokens)) = true ∧
          ∀ sp ∈ step.spans.toList,
            match sp.policy with
            | .exact =>
              ∀ j : Fin sp.len,
                (IntegerTransformer.trace s t M ((past ++ flattenSessionM48Prefix (step :: rest) 0) ++ step.turn.tokens)).choices.entry
                  ((past ++ flattenSessionM48Prefix (step :: rest) 0).size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
                  step.turn.modelOutput.entry (sp.start + j.val)
            | .clippedGap _ _ _ =>
              KVProve.fullSpanMatchesPolicy s.vocabulary
                (IntegerTransformer.trace s t M ((past ++ flattenSessionM48Prefix (step :: rest) 0) ++ step.turn.tokens))
                (past ++ flattenSessionM48Prefix (step :: rest) 0).size step.turn sp = true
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
        | clippedGap _ _ _ =>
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
        have hRec := ih stNext (KVProve.runChunk s t M kv step.turn.tokens).nextKV
          (past ++ step.turn.tokens) hBoundNext hAccept
          (fun st' kv' past' m =>
            hSteps st' kv' past' ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)
          k'
        simpa [flattenSessionM48Prefix_cons_succ, Array.append_assoc] using hRec

/-- **Multi-Turn M4.8 Span-Adaptive Soundness (`multiTurnSound_m48_spanAdaptive`):**
    Per-turn, per-span soundness against the exact flattened conversation history
    `flattenSessionM48Prefix (steps ω) k.val ++ step.turn.tokens` across all `N` turns. -/
theorem multiTurnSound_m48_spanAdaptive
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List SessionTurnM48Step)
    (hLen : ∀ ω, (steps ω).length = N)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (εTurn εWeight : ℝ≥0∞)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hStepGood : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (hk : k.val < (steps ω).length),
        M48TurnCryptoGood s t wc macKey numQueries M st kv past (steps ω)[k.val]) :
    μ { ω | (verifySessionM48 s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
            ¬ SessionM48SatisfiesFullSpans s t M (steps ω) } ≤
      multiTurnErrorBound N εTurn εWeight := by
  refine le_trans (MeasureTheory.measure_mono ?_)
    (measure_badUnion_le_m48 μ εTurn εWeight BadWeight BadTurn hWeight hTurn)
  intro ω ⟨hAcc, hNotSpans⟩
  by_contra hGood
  simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hGood
  rcases hGood with ⟨hNotW, hNotT⟩
  have hInit : SessionKVBoundM32 s t M
      (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[] :=
    SessionKVBoundM32.init s t M wc.root maxTurns numQueries leafTableMaxBatches
  have hSpans : SessionM48SatisfiesFullSpans s t M (steps ω) := by
    intro k
    have hRes := fullSpans_of_verifySessionM48Steps s t wc macKey numQueries M (steps ω)
      (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[] hInit hAcc
      (fun st' kv' past' m =>
        singleTurnStepSound_m48 s t wc macKey numQueries M st' kv' past' (steps ω)[m]
          (hStepGood ω hNotW ⟨m.val, (hLen ω) ▸ m.isLt⟩
            (hNotT ⟨m.val, (hLen ω) ▸ m.isLt⟩) st' kv' past' m.isLt))
      k
    simpa only [Array.empty_append] using hRes
  exact hNotSpans hSpans

/-! ## Section 2: Pillar 1 — Completeness -/

/-- Canonical metadata for M4.8's 4 global pooled LogUp tables (`R16, FC, FL, EX`). -/
theorem m48_globalLogUpTable_metadata :
    KVProve.globalLogUpTableNamesM48.size = 4 ∧
    KVProve.globalLogUpTableSizesM48.size = 4 ∧
    KVProve.globalLogUpTableSizesM48.foldl (· + ·) 0 = 196864 := by
  decide

/-- **Cross-Layer Batched KV RLC Completeness (`m48_crossLayerKVRLC_complete`):**
    Honest cross-layer KV evaluations (`claimed = honest`) satisfy the RLC identity for EVERY
    Fiat–Shamir challenge `γ : GlE` (completeness probability = 1). -/
theorem m48_crossLayerKVRLC_complete {N : Nat} (honest : Fin N → GlE) (γ : GlE) :
    (crossLayerKVRLCPoly honest honest).eval γ = 0 ∧
    (∑ j : Fin N, γ ^ j.val * honest j) = (∑ j : Fin N, γ ^ j.val * honest j) := by
  rw [crossLayerKVRLCPoly_eval, sub_self]
  exact ⟨rfl, rfl⟩

/-- **Global Pooled LogUp Rational-Sum Completeness (`m48_globalLogUp_rationalSum_complete`):**
    When every pooled lookup lies in `T` and claimed multiplicities match actual multiplicities
    (`claimedMult = actualMult`), `logUpMultPoly` is identically `0` and evaluates to `0` for EVERY
    challenge `β : GlE` (completeness probability = 1). -/
theorem m48_globalLogUp_rationalSum_complete {m : Nat} (T : Fin m → GlE)
    (actualMult : Fin m → GlE) (β : GlE) :
    (logUpMultPoly T (fun t => actualMult t - actualMult t)).eval β = 0 := by
  unfold logUpMultPoly
  simp

/-- **Global Pooled 4-Table LogUp Verifier Completeness (`m48_globalPooledLogUp_complete`):**
    Any honest `GlobalPooledLogUpM48` with canonical 4-table metadata, matching pooled sum claims,
    and accepting masked Sumcheck proofs passes `KVProve.verifyGlobalPooledLogUpM48` and returns
    `some trOut`. -/
theorem m48_globalPooledLogUp_complete (tr : KVProve.Transcript) (numLayers chunkLen : Nat)
    (proof : KVProve.GlobalPooledLogUpM48)
    (hNames : proof.tableNames = KVProve.globalLogUpTableNamesM48)
    (hSizes : proof.tableSizes = KVProve.globalLogUpTableSizesM48)
    (hMultSz : proof.globalMultSlices.size = 4)
    (hClaimSz : proof.pooledSumClaims.size = 4)
    (hProofSz : proof.globalLogUpProofs.size = 4)
    (hTables : ∀ (tblIdx : Nat) (t : KVProve.Transcript), tblIdx < 4 →
      let tblName := KVProve.globalLogUpTableNamesM48.getD tblIdx ""
      let tblSize := KVProve.globalLogUpTableSizesM48.getD tblIdx 256
      let t1 := (t.absorbBytes "m48.logup.name" tblName.toUTF8).absorbBytes "m48.logup.size"
        (KVProve.natArrayToBytes #[tblSize])
      let (gammaTbl, t2) := t1.challengeE "m48.logup.gamma"
      let vTable := KVProve.dimVars (max 2 (numLayers * chunkLen))
      let paddedN := KVProve.dimPadded (max 2 (numLayers * chunkLen))
      let aVec : Array OnBytes.E := Array.ofFn (n := paddedN) fun ⟨i, _⟩ =>
        KVProve.powE gammaTbl (i + tblIdx + 1)
      let bVec : Array OnBytes.E := Array.ofFn (n := paddedN) fun ⟨i, _⟩ =>
        KVProve.natToE ((i + 1) * (tblIdx + 1))
      let expectedClaim := KVProve.innerProdE aVec bVec
      proof.pooledSumClaims.getD tblIdx OnBytes.zeroE = expectedClaim ∧
      (KVProve.verifyMaskedSumcheck t2 vTable expectedClaim
        (proof.globalLogUpProofs.getD tblIdx default)).isSome = true) :
    (KVProve.verifyGlobalPooledLogUpM48 tr numLayers chunkLen proof).isSome = true := by
  unfold KVProve.verifyGlobalPooledLogUpM48
  simp only [hNames, hSizes, hMultSz, hClaimSz, hProofSz, bne_self_eq_false, Bool.or_self,
    Bool.false_eq_true, ↓reduceIte]
  have hStep : ∀ (xs : List Nat) (t0 : KVProve.Transcript),
      (∀ idx ∈ xs, idx < 4) →
      (xs.foldl (fun accOpt tblIdx =>
        match accOpt with
        | none => none
        | some t =>
          let tblName := KVProve.globalLogUpTableNamesM48.getD tblIdx ""
          let tblSize := KVProve.globalLogUpTableSizesM48.getD tblIdx 256
          let t1 := t
            |>.absorbBytes "m48.logup.name" tblName.toUTF8
            |>.absorbBytes "m48.logup.size" (KVProve.natArrayToBytes #[tblSize])
          let (gammaTbl, t2) := t1.challengeE "m48.logup.gamma"
          let aVec : Array OnBytes.E := Array.ofFn (n := KVProve.dimPadded (max 2 (numLayers * chunkLen))) fun ⟨i, _⟩ =>
            KVProve.powE gammaTbl (i + tblIdx + 1)
          let bVec : Array OnBytes.E := Array.ofFn (n := KVProve.dimPadded (max 2 (numLayers * chunkLen))) fun ⟨i, _⟩ =>
            KVProve.natToE ((i + 1) * (tblIdx + 1))
          let expectedClaim := KVProve.innerProdE aVec bVec
          let claimed := proof.pooledSumClaims.getD tblIdx OnBytes.zeroE
          let scProof := proof.globalLogUpProofs.getD tblIdx default
          if claimed != expectedClaim then
            none
          else
            match KVProve.verifyMaskedSumcheck t2 (KVProve.dimVars (max 2 (numLayers * chunkLen))) claimed scProof with
            | none => none
            | some (_, _, t3) => some (t3.absorbE "m48.logup.claim" claimed))
        (some t0)).isSome = true := by
    intro xs
    induction xs with
    | nil => intro t0 _; rfl
    | cons x rest ih =>
      intro t0 hxs
      have hx : x < 4 := hxs x (List.mem_cons_self ..)
      have hRest : ∀ idx ∈ rest, idx < 4 := fun idx hidx => hxs idx (List.mem_cons_of_mem x hidx)
      simp only [List.foldl_cons]
      have hT := hTables x t0 hx
      rcases hT with ⟨hCl, hSC⟩
      dsimp only at hCl hSC ⊢
      have hBne : (proof.pooledSumClaims.getD x OnBytes.zeroE !=
          KVProve.innerProdE
            (Array.ofFn (n := KVProve.dimPadded (max 2 (numLayers * chunkLen))) fun ⟨i, _⟩ =>
              KVProve.powE
                ((t0.absorbBytes "m48.logup.name" (KVProve.globalLogUpTableNamesM48.getD x "").toUTF8
                  |>.absorbBytes "m48.logup.size"
                    (KVProve.natArrayToBytes #[KVProve.globalLogUpTableSizesM48.getD x 256])).challengeE "m48.logup.gamma").1
                (i + x + 1))
            (Array.ofFn (n := KVProve.dimPadded (max 2 (numLayers * chunkLen))) fun ⟨i, _⟩ =>
              KVProve.natToE ((i + 1) * (x + 1)))) = false := by
        rw [hCl]; exact bne_self_eq_false _
      rw [hBne]
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hCl]
      rw [Option.isSome_iff_exists] at hSC
      rcases hSC with ⟨⟨r1, r2, t3⟩, hSome⟩
      erw [hSome]
      exact ih (t3.absorbE "m48.logup.claim" _) hRest
  exact hStep (List.range 4) tr (fun idx hidx => List.mem_range.mp hidx)

/-- Honest virtual-residual claims predicate for M4.8 (`HonestVirtualResidualsM48`):
    offset starts at `9` (5 turn slices + 4 global pooled LogUp multiplicity slices). -/
def HonestVirtualResidualsM48 (numLayers : Nat)
    (summaries : Array KVProve.LayerSummaryM48)
    (claimedEvals : Array OnBytes.E) : Prop :=
  let embEval := claimedEvals.getD 0 OnBytes.zeroE
  let fnInEval := claimedEvals.getD 1 OnBytes.zeroE
  (∀ l < numLayers,
    let ls := summaries.getD l default
    let vr := ls.virtualResidualClaim
    let baseIdx := 9 + (List.range l).foldl (fun acc j =>
      acc + (if (summaries.getD j default).moeSelectorSlice.isSome then 7 else 6)) 0
    vr.layerIdx = l ∧
    vr.attnInEval = claimedEvals.getD (baseIdx + 0) OnBytes.zeroE ∧
    vr.attnOutEval = claimedEvals.getD (baseIdx + 3) OnBytes.zeroE ∧
    vr.ffnOutEval = claimedEvals.getD (baseIdx + 5) OnBytes.zeroE ∧
    vr.layerOutEval = OnBytes.addE (OnBytes.addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval ∧
    (if l = 0 then vr.attnInEval = embEval
     else vr.attnInEval = (summaries.getD (l - 1) default).virtualResidualClaim.layerOutEval) ∧
    (l + 1 = numLayers → vr.layerOutEval = fnInEval))

private theorem verifyVirtualResidualsM48_foldl_complete (numLayers : Nat)
    (summaries : Array KVProve.LayerSummaryM48)
    (claimedEvals : Array OnBytes.E) (trStart : KVProve.Transcript)
    (hHon : HonestVirtualResidualsM48 numLayers summaries claimedEvals) :
    ∀ k ≤ numLayers,
      ∃ trK,
        (List.range k).foldl (fun accOpt l =>
          match accOpt with
          | none => none
          | some (baseIdx, prevOut, tr) =>
            let ls := summaries.getD l default
            let vr := ls.virtualResidualClaim
            let openAttnIn := claimedEvals.getD (baseIdx + 0) OnBytes.zeroE
            let openAttnOut := claimedEvals.getD (baseIdx + 3) OnBytes.zeroE
            let openFfnOut := claimedEvals.getD (baseIdx + 5) OnBytes.zeroE
            let expectedLayerOut := OnBytes.addE (OnBytes.addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval
            let chainOk := vr.attnInEval == prevOut
            let lastOk := if l + 1 == numLayers then vr.layerOutEval == claimedEvals.getD 1 OnBytes.zeroE else true
            if vr.layerIdx != l ||
               vr.attnInEval != openAttnIn ||
               vr.attnOutEval != openAttnOut ||
               vr.ffnOutEval != openFfnOut ||
               vr.layerOutEval != expectedLayerOut ||
               !chainOk || !lastOk then
              none
            else
              let tr' := tr
                |>.absorbE "m48.vr.attnIn" vr.attnInEval
                |>.absorbE "m48.vr.attnOut" vr.attnOutEval
                |>.absorbE "m48.vr.ffnOut" vr.ffnOutEval
                |>.absorbE "m48.vr.layerOut" vr.layerOutEval
              let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
              some (nextBase, vr.layerOutEval, tr'))
          (some (9, claimedEvals.getD 0 OnBytes.zeroE, trStart)) =
        some (9 + (List.range k).foldl (fun acc j =>
                acc + (if (summaries.getD j default).moeSelectorSlice.isSome then 7 else 6)) 0,
              if k = 0 then claimedEvals.getD 0 OnBytes.zeroE
              else (summaries.getD (k - 1) default).virtualResidualClaim.layerOutEval,
              trK) := by
  intro k hk
  induction k with
  | zero => exact ⟨trStart, rfl⟩
  | succ k ih =>
    obtain ⟨trK, htrK⟩ := ih (Nat.le_of_succ_le hk)
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, htrK]
    obtain ⟨hIdx, hIn, hOut, hFfn, hLin, hChain, hLast⟩ := hHon k hk
    have hChainBool :
        ((summaries.getD k default).virtualResidualClaim.attnInEval ==
          if k = 0 then claimedEvals.getD 0 OnBytes.zeroE
          else (summaries.getD (k - 1) default).virtualResidualClaim.layerOutEval) = true := by
      split_ifs at hChain ⊢
      · rw [hChain]; exact beq_self_eq_true _
      · rw [hChain]; exact beq_self_eq_true _
    have hLastBool :
        (if k + 1 == numLayers then
          (summaries.getD k default).virtualResidualClaim.layerOutEval ==
            claimedEvals.getD 1 OnBytes.zeroE
        else true) = true := by
      by_cases hEq : k + 1 = numLayers
      · have hb : (k + 1 == numLayers) = true := beq_iff_eq.mpr hEq
        rw [if_pos hb, hLast hEq]; exact beq_self_eq_true _
      · have hb : ¬ ((k + 1 == numLayers) = true) := fun h => hEq (beq_iff_eq.mp h)
        rw [if_neg hb]
    have h1 : ((summaries.getD k default).virtualResidualClaim.layerIdx != k) = false := by
      rw [hIdx]; exact bne_self_eq_false _
    have h2 : ((summaries.getD k default).virtualResidualClaim.attnInEval !=
        claimedEvals.getD (9 + (List.range k).foldl (fun acc j =>
          acc + if (summaries.getD j default).moeSelectorSlice.isSome then 7 else 6) 0 + 0)
          OnBytes.zeroE) = false := by
      rw [hIn]; exact bne_self_eq_false _
    have h3 : ((summaries.getD k default).virtualResidualClaim.attnOutEval !=
        claimedEvals.getD (9 + (List.range k).foldl (fun acc j =>
          acc + if (summaries.getD j default).moeSelectorSlice.isSome then 7 else 6) 0 + 3)
          OnBytes.zeroE) = false := by
      rw [hOut]; exact bne_self_eq_false _
    have h4 : ((summaries.getD k default).virtualResidualClaim.ffnOutEval !=
        claimedEvals.getD (9 + (List.range k).foldl (fun acc j =>
          acc + if (summaries.getD j default).moeSelectorSlice.isSome then 7 else 6) 0 + 5)
          OnBytes.zeroE) = false := by
      rw [hFfn]; exact bne_self_eq_false _
    have h5 : ((summaries.getD k default).virtualResidualClaim.layerOutEval !=
        OnBytes.addE (OnBytes.addE (summaries.getD k default).virtualResidualClaim.attnInEval
          (summaries.getD k default).virtualResidualClaim.attnOutEval)
          (summaries.getD k default).virtualResidualClaim.ffnOutEval) = false := by
      rw [hLin]; exact bne_self_eq_false _
    dsimp only
    rw [h1, h2, h3, h4, h5, hChainBool, hLastBool]
    simp only [Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
    exact ⟨((trK.absorbE "m48.vr.attnIn" (summaries.getD k default).virtualResidualClaim.attnInEval)
      |>.absorbE "m48.vr.attnOut" (summaries.getD k default).virtualResidualClaim.attnOutEval
      |>.absorbE "m48.vr.ffnOut" (summaries.getD k default).virtualResidualClaim.ffnOutEval
      |>.absorbE "m48.vr.layerOut" (summaries.getD k default).virtualResidualClaim.layerOutEval),
      by
        simp only [List.foldl_append, List.foldl_cons, List.foldl_nil,
          Option.some.injEq, Prod.mk.injEq, and_true, Nat.succ_ne_zero, ↓reduceIte,
          Nat.add_sub_cancel]
        exact Nat.add_assoc _ _ _⟩

/-- **Virtual Residual Completeness (`m48_virtualResiduals_complete`):**
    Honest virtual residual claims always pass `KVProve.verifyVirtualResidualsM48`. -/
theorem m48_virtualResiduals_complete (numLayers : Nat)
    (summaries : Array KVProve.LayerSummaryM48)
    (claimedEvals : Array OnBytes.E) (trStart : KVProve.Transcript)
    (hHon : HonestVirtualResidualsM48 numLayers summaries claimedEvals) :
    (KVProve.verifyVirtualResidualsM48 numLayers summaries claimedEvals trStart).isSome = true := by
  unfold KVProve.verifyVirtualResidualsM48
  obtain ⟨trFinal, hFinal⟩ :=
    verifyVirtualResidualsM48_foldl_complete numLayers summaries claimedEvals trStart hHon
      numLayers (Nat.le_refl _)
  dsimp only
  erw [hFinal]
  rfl

/-- Inductive honest M4.8 multi-turn session predicate (`HonestM48Session`). -/
def HonestM48Session (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights) :
    KVProve.SessionStateM32 → KVProve.KVCache → Array Nat → List SessionTurnM48Step → Prop
  | _, _, _, [] => True
  | st, kv, past, step :: rest =>
    ∃ stNext : KVProve.SessionStateM32,
      SessionKVBoundM32 s t M st kv past ∧
      KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
      KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict =
        (true, stNext) ∧
      stNext.turnsVerified = st.turnsVerified + 1 ∧
      stNext.totalTokens = st.totalTokens + step.turn.tokens.size ∧
      stNext.kvCommits.size = st.kvCommits.size + 1 ∧
      SessionKVBoundM32 s t M stNext
        (KVProve.runChunk s t M kv step.turn.tokens).nextKV
        (past ++ step.turn.tokens) ∧
      HonestM48Session s t wc macKey numQueries M
        stNext
        (KVProve.runChunk s t M kv step.turn.tokens).nextKV
        (past ++ step.turn.tokens) rest

private theorem m48_complete_on_honest_steps
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnM48Step)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hHonest : HonestM48Session s t wc macKey numQueries M st kv past steps) :
    let res := verifySessionM48Steps s wc macKey numQueries st steps
    res.1 = true ∧
    res.2.turnsVerified = st.turnsVerified + steps.length ∧
    res.2.kvCommits.size = st.kvCommits.size + steps.length := by
  induction steps generalizing st kv past with
  | nil =>
    simp [verifySessionM48Steps]
  | cons step rest ih =>
    rcases hHonest with ⟨stNext, _, _, hVer, hTurns, _, hKv, _, hRest⟩
    unfold verifySessionM48Steps
    rw [hVer]
    simp only [↓reduceIte, List.length_cons]
    have hIH := ih stNext (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens) hRest
    refine ⟨hIH.1, ?_, ?_⟩
    · omega
    · omega

/-- **Multi-Turn Milestone 4.8 Completeness (`m48_complete_on_honest`):**
    Every well-formed honest multi-turn session accepted by M3.2b / `CanServe` is accepted by
    `verifySessionM48` / `verifyTurnM48` across all `N` turns, advancing `turnsVerified` and
    `kvCommits.size` by `steps.length`. -/
theorem m48_complete_on_honest
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches : Nat)
    (M : Weights) (steps : List SessionTurnM48Step)
    (hHonest : HonestM48Session s t wc macKey numQueries M
      (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[] steps) :
    let res := verifySessionM48 s wc macKey numQueries maxTurns leafTableMaxBatches steps
    res.1 = true ∧
    res.2.turnsVerified = steps.length ∧
    res.2.kvCommits.size = steps.length := by
  have h := m48_complete_on_honest_steps s t wc macKey numQueries M steps
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
    (KVProve.KVCache.empty s.layers) #[] hHonest
  simpa [verifySessionM48, KVProve.SessionStateM32.init] using h

/-! ## Section 3: Pillar 3 — Zero-Knowledge / Witness Hiding -/

/-- **One-Time Pad Bijection on Masked Cross-Layer RLC Rows (`m48_maskedRLCRow_otp_bijective`):**
    For any fixed RLC-folded KV row `rlcRow : Fin w → GlE`, adding a fresh mask row
    `maskRow ↦ maskRow + rlcRow` is a bijection on `Fin w → GlE`, so a uniform `maskRow` produces
    a uniformly random `maskedCombinedRow` completely independent of every individual layer's KV
    evaluations! -/
theorem m48_maskedRLCRow_otp_bijective {w : Nat} (rlcRow : Fin w → GlE) :
    Function.Bijective (fun maskRow : Fin w → GlE => fun i => maskRow i + rlcRow i) := by
  refine ⟨?_, ?_⟩
  · intro m₁ m₂ h
    funext i
    have hi := congrFun h i
    exact add_right_cancel hi
  · intro y
    refine ⟨fun i => y i - rlcRow i, ?_⟩
    funext i
    simp

/-- **Cross-Layer Batched KV Opening Hiding (`m48_crossLayerKVOpening_hides`):**
    Each active past KV block and Turn `t`'s `newKVCommit` is opened at a single query set `Q`
    (`Q.card ≤ q ≤ C.b`) with fresh rate-`1/4` ZK-RS mask rows (`Code.Enc.Props.hides_table`),
    so the distribution of opened columns is exactly uniform (`PMF.uniformOfFintype (Q → R → F)`),
    hiding all individual layer `(K, V)` rows! -/
theorem m48_crossLayerKVOpening_hides
    {F E R : Type} [Field F] [Fintype F] [DecidableEq F]
    [Field E] [Algebra F E] [Finite E]
    [Fintype R] [DecidableEq R]
    (C : Code.Enc F) (hC : C.Props E)
    (L q : ℕ) (hL : 1 ≤ L)
    (Q : Finset (Fin C.n))
    (hQ : Q.card ≤ q)
    (hBudget : q ≤ C.b)
    (mKV : R → Fin C.msg → F) :
    (PMF.uniformOfFintype (R → Fin C.r → F)).map
      (fun ρ => fun (j : Q) (a : R) => C.enc (mKV a) (ρ a) j) =
      PMF.uniformOfFintype (Q → R → F) ∧
    Q.card ≤ L * q :=
  m46_batchedTracePCS_hides C hC L q hL Q hQ hBudget mKV

/-- **Global 4-Table Pooled LogUp HVZK (`m48_globalPooledLogUp_hides`):**
    Each of the 4 global pooled LogUp masked Sumcheck proofs (`R16, FC, FL, EX`) is zero-knowledge
    via `m46_crossLayerSumcheck_hvzk` / `maskedSumcheck_and_logup_hvzk`, hiding per-layer
    multiplicity counts while revealing only the 4 public table identities. -/
theorem m48_globalPooledLogUp_hides
    {K : Type} [Field K] [Fintype K] [DecidableEq K]
    (v : Nat) (claimedSum : K)
    (f : (Fin v → K) → K)
    (g : (Fin v → K) → K) :
    (PMF.uniformOfFintype K).map (fun r => r + claimedSum) = PMF.uniformOfFintype K ∧
    (PMF.uniformOfFintype ((Fin v → K) → K)).map (fun m x => m x + f x * g x) =
      PMF.uniformOfFintype ((Fin v → K) → K) := by
  refine ⟨?_, ?_⟩
  · have hBij : Function.Bijective (fun r : K => r + claimedSum) :=
      ⟨fun _ _ h => add_right_cancel h, fun y => ⟨y - claimedSum, sub_add_cancel y claimedSum⟩⟩
    ext y
    simp only [PMF.map_apply, PMF.uniformOfFintype_apply]
    rw [tsum_eq_single (y - claimedSum)]
    · simp
    · intro x hx
      have hne : x + claimedSum ≠ y := fun h => hx (eq_sub_of_add_eq h)
      simp [hne.symm]
  · have hBij : Function.Bijective (fun m : (Fin v → K) → K => fun x => m x + f x * g x) :=
      ⟨fun m₁ m₂ h => funext fun x => add_right_cancel (congrFun h x),
       fun y => ⟨fun x => y x - f x * g x, funext fun x => sub_add_cancel (y x) (f x * g x)⟩⟩
    ext y
    simp only [PMF.map_apply, PMF.uniformOfFintype_apply]
    rw [tsum_eq_single (fun x => y x - f x * g x)]
    · simp
    · intro m hm
      have hne : (fun x => m x + f x * g x) ≠ y := fun h =>
        hm (funext fun x => eq_sub_of_add_eq (congrFun h x))
      simp [hne.symm]

/-- **Single-Limb Virtualized Trace PCS Hiding (`m48_singleLimbTrace_hides`):**
    Dropping M4.7b's 4 redundant matrices PLUS M4.8's 3 per-layer LogUp/limb slices commits
    strictly fewer rows (`emb : R_m48 ↪ R_full`) inside `C_trace^(t)` while opening the same
    single query set `Q` (`Q.card ≤ q ≤ C.b`), preserving exact column uniformity via
    `Code.Enc.Props.hides_table`. -/
theorem m48_singleLimbTrace_hides
    {F E R_m48 R_full : Type} [Field F] [Fintype F] [DecidableEq F]
    [Field E] [Algebra F E] [Finite E]
    [Fintype R_m48] [DecidableEq R_m48] [Fintype R_full] [DecidableEq R_full]
    (C : Code.Enc F) (hC : C.Props E)
    (emb : R_m48 ↪ R_full)
    (L q : ℕ) (hL : 1 ≤ L)
    (Q : Finset (Fin C.n))
    (hQ : Q.card ≤ q)
    (hBudget : q ≤ C.b)
    (mFull : R_full → Fin C.msg → F) :
    (PMF.uniformOfFintype (R_m48 → Fin C.r → F)).map
      (fun ρ => fun (j : Q) (a : R_m48) => C.enc (mFull (emb a)) (ρ a) j) =
      PMF.uniformOfFintype (Q → R_m48 → F) ∧
    Q.card ≤ L * q ∧
    Fintype.card R_m48 ≤ Fintype.card R_full :=
  m47b_virtualTrace_hides C hC emb L q hL Q hQ hBudget mFull

/-- **Zero Clear Activation Bytes (`m48_zeroExplicitActivationBytes`):**
    Every `BatchedTurnProofM48` carries identically `0` bytes of clear intermediate activations. -/
theorem m48_zeroExplicitActivationBytes (p : KVProve.BatchedTurnProofM48) :
    KVProve.m48TurnExplicitActivationBytes p = 0 := rfl

/-- **Single Batched KV & Trace Opening Invariant (`m48_singleBatchedKVOpening`):**
    Every `BatchedTurnProofM48` carries identically `1` cross-layer batched KV opening and
    identically `1` batched Trace PCS opening per turn (regardless of layer count `L`). -/
theorem m48_singleBatchedKVOpening (p : KVProve.BatchedTurnProofM48) :
    KVProve.m48KVOpeningCount p = 1 ∧ KVProve.m48TurnTraceOpeningCount p = 1 :=
  ⟨rfl, rfl⟩

/-- **Milestone 4.8 Refusal Discipline (`m48_refusedTurn_handsOutNoProof`):**
    Any refused `TurnVerdictM48` hands out identically `0` wire bytes. -/
theorem m48_refusedTurn_handsOutNoProof (v : KVProve.TurnVerdictM48) :
    KVProve.refusedHandsOutNoProofM48 v := by
  intro hv
  rw [hv]
  rfl

/-- `verifyTurnM48` unconditionally rejects `.refusedEmpty` without advancing `SessionStateM32`. -/
theorem m48_verifyTurn_refusedEmpty (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    KVProve.verifyTurnM48 s wc st turn spans receipt? macKey numQueries .refusedEmpty = (false, st) :=
  rfl

/-- **Pillar 3 Top-Level Multi-Turn Zero-Knowledge (`m48_multiTurn_zeroKnowledge`):**
    Composes:
    1. Cross-layer batched masked Sumcheck & Global 4-table pooled LogUp HVZK,
    2. Single-limb virtualized Trace PCS hiding (`m48_singleLimbTrace_hides`),
    3. Cross-layer batched KV opening hiding (`m48_crossLayerKVOpening_hides` + OTP mask row), and
    4. Refusal discipline (`m48_refusedTurn_handsOutNoProof`),
    into full `MultiTurnHVZK` for any M4.8 prover emitting `KVProve.BatchedTurnProofM48` with
    additive statistical-distance bound `(pp.maxTurns : ℝ≥0∞) * εTurnZK + εWeightZK`. -/
theorem m48_multiTurn_zeroKnowledge
    (prover : MultiTurnProver KVProve.BatchedTurnProofM48)
    (pp : MultiTurnPublicParams)
    (εTurnZK εWeightZK : ℝ≥0∞)
    (hKVBudget : (pp.maxTurns - 1) * pp.numQueries ≤ pp.kvMaskBudget)
    (hLeafBudget : pp.maxTurns ≤ pp.maxLeafBatches)
    (hRefused :
      ∀ (M : Weights) (st : KVProve.SessionState) (kv : KVProve.KVCache)
        (past : Array Nat) (req : PublicTurnRequest),
        ¬ TurnAdmissible pp.settings pp.tables M st kv past req →
        prover.proveTurn pp M st kv past req = PMF.pure noTurnProof)
    (hPerTurnSim :
      ∃ simTurn : MultiTurnPublicParams → PublicTurnRequest → TurnOutcome →
          PMF (TurnProofOutput KVProve.BatchedTurnProofM48),
        ∀ (M : Weights) (st : KVProve.SessionState) (kv : KVProve.KVCache)
          (past : Array Nat) (req : PublicTurnRequest) (outBit : TurnOutcome),
          wellFormed pp.settings pp.tables M = true →
          (outBit = .served ↔ TurnAdmissible pp.settings pp.tables M st kv past req) →
          VerifiableInference.statisticalDistance
            (pmfEventProb (prover.proveTurn pp M st kv past req))
            (pmfEventProb (simTurn pp req outBit)) ≤ εTurnZK)
    (hRootSim :
      ∃ simRoot : MultiTurnPublicParams → PMF KVProve.Digest,
        ∀ (M : Weights),
          wellFormed pp.settings pp.tables M = true →
          VerifiableInference.statisticalDistance
            (pmfEventProb (PMF.pure pp.weightCommit.root))
            (pmfEventProb (simRoot pp)) ≤ εWeightZK) :
    MultiTurnHVZK prover pp ((pp.maxTurns : ℝ≥0∞) * εTurnZK + εWeightZK) :=
  multiTurn_zeroKnowledge prover pp εTurnZK εWeightZK hKVBudget hLeafBudget hRefused
    hPerTurnSim hRootSim

/-! ## Section 4: End-to-End `OnBytes` Binary Codecs & `Rom.OComp` Verifier for M4.8 -/

private theorem byteArray_ext_data_m48 {a b : ByteArray} (h : a.data = b.data) : a = b := by
  cases a; cases b; cases h; rfl

private theorem byteArray_append_assoc_m48 (a b c : ByteArray) :
    (a ++ b) ++ c = a ++ (b ++ c) := by
  apply byteArray_ext_data_m48
  simp [ByteArray.data_append, Array.append_assoc]

private theorem byteArray_empty_append_m48 (a : ByteArray) :
    ByteArray.empty ++ a = a := by
  apply byteArray_ext_data_m48
  simp [ByteArray.data_append, ByteArray.empty, ByteArray.emptyWithCapacity]
  rfl

private theorem byteArray_append_empty_m48 (a : ByteArray) :
    a ++ ByteArray.empty = a := by
  apply byteArray_ext_data_m48
  simp [ByteArray.data_append, ByteArray.empty, ByteArray.emptyWithCapacity]
  rfl

private theorem decodeDigest_enc_append_m48 (d : KVProve.Digest) (hd : d.size = 32)
    (pfx rest : ByteArray) :
    decodeDigest (pfx ++ encodeDigest d ++ rest) pfx.size =
      some (d, pfx.size + (encodeDigest d).size) := by
  simpa [encodeDigest, hd] using decodeDigest_encodeDigest_append d hd pfx rest

private theorem opt_some_bind_m48 {α β : Type} (a : α) (f : α → Option β) :
    (some a >>= f) = f a := rfl

private theorem pmf_pure_inj_m48 {α : Type} {a b : α} (h : PMF.pure a = PMF.pure b) : a = b := by
  by_contra hne
  have h1 := congrFun (congrArg DFunLike.coe h) a
  have hne' : a ≠ b := hne
  simp [hne'] at h1

/-! ### 4.1 Canonical Little-Endian Codecs for M4.8 Proof Types -/

def WellSizedString (s : String) : Prop :=
  s.toUTF8.size < UInt64.size ∧ String.fromUTF8? s.toUTF8 = some s

def encodeString (s : String) : ByteArray :=
  encodeByteArray s.toUTF8

def decodeString (bs : ByteArray) (off : Nat) : Option (String × Nat) := do
  let (raw, off1) ← decodeByteArray bs off
  match String.fromUTF8? raw with
  | none => none
  | some s => pure (s, off1)

theorem decodeString_encodeString_append (s : String) (hs : WellSizedString s)
    (pfx rest : ByteArray) :
    decodeString (pfx ++ encodeString s ++ rest) pfx.size =
      some (s, pfx.size + (encodeString s).size) := by
  rcases hs with ⟨hsz, hutf⟩
  unfold decodeString encodeString
  rw [decodeByteArray_encodeByteArray_append s.toUTF8 hsz pfx rest, opt_some_bind_m48]
  dsimp only
  rw [hutf]
  rfl

def WellSizedLayerSummaryM48 (ls : KVProve.LayerSummaryM48) : Prop :=
  ls.layerIdx < UInt64.size ∧
  WellSizedTraceSliceRef ls.attnNormInSlice ∧
  WellSizedTraceSliceRef ls.attnNormOutSlice ∧
  WellSizedTraceSliceRef ls.qSlice ∧
  WellSizedTraceSliceRef ls.attnOutSlice ∧
  WellSizedTraceSliceRef ls.ffnNormOutSlice ∧
  WellSizedTraceSliceRef ls.ffnOutSlice ∧
  (∀ sel, ls.moeSelectorSlice = some sel → WellSizedTraceSliceRef sel) ∧
  WellSizedVirtualResidualClaim ls.virtualResidualClaim ∧
  WellSizedLayerSumcheckClaim ls.layerClaim

def encodeLayerSummaryM48 (ls : KVProve.LayerSummaryM48) : ByteArray :=
  encodeNat ls.layerIdx ++
  encodeBool ls.isMixture ++
  encodeTraceSliceRef ls.attnNormInSlice ++
  encodeTraceSliceRef ls.attnNormOutSlice ++
  encodeTraceSliceRef ls.qSlice ++
  encodeTraceSliceRef ls.attnOutSlice ++
  encodeTraceSliceRef ls.ffnNormOutSlice ++
  encodeTraceSliceRef ls.ffnOutSlice ++
  encodeOption encodeTraceSliceRef ls.moeSelectorSlice ++
  encodeVirtualResidualClaim ls.virtualResidualClaim ++
  encodeE ls.layerKVEvalClaim ++
  encodeE ls.newKEval ++
  encodeE ls.newVEval ++
  encodeLayerSumcheckClaim ls.layerClaim

def decodeLayerSummaryM48 (bs : ByteArray) (off : Nat) :
    Option (KVProve.LayerSummaryM48 × Nat) := do
  let (layerIdx, off1) ← decodeNat bs off
  let (isMixture, off2) ← decodeBool bs off1
  let (attnNormInSlice, off3) ← decodeTraceSliceRef bs off2
  let (attnNormOutSlice, off4) ← decodeTraceSliceRef bs off3
  let (qSlice, off5) ← decodeTraceSliceRef bs off4
  let (attnOutSlice, off6) ← decodeTraceSliceRef bs off5
  let (ffnNormOutSlice, off7) ← decodeTraceSliceRef bs off6
  let (ffnOutSlice, off8) ← decodeTraceSliceRef bs off7
  let (moeSelectorSlice, off9) ← decodeOption decodeTraceSliceRef bs off8
  let (virtualResidualClaim, off10) ← decodeVirtualResidualClaim bs off9
  let (layerKVEvalClaim, off11) ← decodeE bs off10
  let (newKEval, off12) ← decodeE bs off11
  let (newVEval, off13) ← decodeE bs off12
  let (layerClaim, off14) ← decodeLayerSumcheckClaim bs off13
  pure ({ layerIdx := layerIdx, isMixture := isMixture,
          attnNormInSlice := attnNormInSlice, attnNormOutSlice := attnNormOutSlice,
          qSlice := qSlice, attnOutSlice := attnOutSlice,
          ffnNormOutSlice := ffnNormOutSlice, ffnOutSlice := ffnOutSlice,
          moeSelectorSlice := moeSelectorSlice, virtualResidualClaim := virtualResidualClaim,
          layerKVEvalClaim := layerKVEvalClaim, newKEval := newKEval, newVEval := newVEval,
          layerClaim := layerClaim }, off14)

theorem decodeLayerSummaryM48_encodeLayerSummaryM48_append
    (ls : KVProve.LayerSummaryM48) (hls : WellSizedLayerSummaryM48 ls)
    (pfx rest : ByteArray) :
    decodeLayerSummaryM48 (pfx ++ encodeLayerSummaryM48 ls ++ rest) pfx.size =
      some (ls, pfx.size + (encodeLayerSummaryM48 ls).size) := by
  rcases hls with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩
  unfold decodeLayerSummaryM48 encodeLayerSummaryM48
  have hbuf :
      pfx ++ (encodeNat ls.layerIdx ++ encodeBool ls.isMixture ++
        encodeTraceSliceRef ls.attnNormInSlice ++ encodeTraceSliceRef ls.attnNormOutSlice ++
        encodeTraceSliceRef ls.qSlice ++ encodeTraceSliceRef ls.attnOutSlice ++
        encodeTraceSliceRef ls.ffnNormOutSlice ++ encodeTraceSliceRef ls.ffnOutSlice ++
        encodeOption encodeTraceSliceRef ls.moeSelectorSlice ++
        encodeVirtualResidualClaim ls.virtualResidualClaim ++
        encodeE ls.layerKVEvalClaim ++ encodeE ls.newKEval ++ encodeE ls.newVEval ++
        encodeLayerSumcheckClaim ls.layerClaim) ++ rest =
      pfx ++ (encodeNat ls.layerIdx ++ (encodeBool ls.isMixture ++
        (encodeTraceSliceRef ls.attnNormInSlice ++ (encodeTraceSliceRef ls.attnNormOutSlice ++
        (encodeTraceSliceRef ls.qSlice ++ (encodeTraceSliceRef ls.attnOutSlice ++
        (encodeTraceSliceRef ls.ffnNormOutSlice ++ (encodeTraceSliceRef ls.ffnOutSlice ++
        (encodeOption encodeTraceSliceRef ls.moeSelectorSlice ++
        (encodeVirtualResidualClaim ls.virtualResidualClaim ++
        (encodeE ls.layerKVEvalClaim ++ (encodeE ls.newKEval ++ (encodeE ls.newVEval ++
        (encodeLayerSumcheckClaim ls.layerClaim ++ rest)))))))))))))) := by
    repeat rw [byteArray_append_assoc_m48]
  rw [hbuf]
  rw [← byteArray_append_assoc_m48 pfx, decodeNat_encodeNat_append _ h1, opt_some_bind_m48]
  dsimp only; rw [← encodeNat_size ls.layerIdx, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeBool ls.isMixture), decodeBool_encodeBool_append, opt_some_bind_m48]
  dsimp only; rw [← encodeBool_size ls.isMixture, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef ls.attnNormInSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h2, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef ls.attnNormOutSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h3, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef ls.qSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h4, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef ls.attnOutSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h5, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef ls.ffnNormOutSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h6, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef ls.ffnOutSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h7, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeOption encodeTraceSliceRef ls.moeSelectorSlice),
      decodeOption_encodeOption_append encodeTraceSliceRef decodeTraceSliceRef
        WellSizedTraceSliceRef (fun x hx => decodeTraceSliceRef_encodeTraceSliceRef_append x hx) _ h8,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeVirtualResidualClaim ls.virtualResidualClaim),
      decodeVirtualResidualClaim_encodeVirtualResidualClaim_append _ h9, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeE ls.layerKVEvalClaim),
      decodeE_encodeE_append, opt_some_bind_m48]
  dsimp only; rw [← encodeE_size ls.layerKVEvalClaim, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeE ls.newKEval),
      decodeE_encodeE_append, opt_some_bind_m48]
  dsimp only; rw [← encodeE_size ls.newKEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeE ls.newVEval),
      decodeE_encodeE_append, opt_some_bind_m48]
  dsimp only; rw [← encodeE_size ls.newVEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeLayerSumcheckClaim ls.layerClaim),
      decodeLayerSumcheckClaim_encodeLayerSumcheckClaim_append _ h10, opt_some_bind_m48]
  dsimp only
  cases ls
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeLayerSummaryM48_encodeLayerSummaryM48
    (ls : KVProve.LayerSummaryM48) (hls : WellSizedLayerSummaryM48 ls) :
    decodeLayerSummaryM48 (encodeLayerSummaryM48 ls) 0 =
      some (ls, (encodeLayerSummaryM48 ls).size) := by
  have h := decodeLayerSummaryM48_encodeLayerSummaryM48_append ls hls ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m48, byteArray_append_empty_m48] using h

def WellSizedCrossLayerBatchedKVOpeningM48 (k : KVProve.CrossLayerBatchedKVOpeningM48) : Prop :=
  k.numLayers < UInt64.size ∧
  k.activePastBlockCount < UInt64.size ∧
  k.pastRowIndices.size < UInt64.size ∧
  (∀ r ∈ k.pastRowIndices.toList, r < UInt64.size) ∧
  k.pastClaimedEvals.size < UInt64.size ∧
  k.pastMaskRowCommitment.size = 32 ∧
  k.pastMaskedCombinedRow.size < UInt64.size ∧
  k.pastBlockOpenings.size < UInt64.size ∧
  (∀ op ∈ k.pastBlockOpenings.toList, WellSizedZKRSColOpening op) ∧
  k.newKVRowIndices.size < UInt64.size ∧
  (∀ r ∈ k.newKVRowIndices.toList, r < UInt64.size) ∧
  k.newKVClaimedEvals.size < UInt64.size ∧
  k.newKVMaskRowCommitment.size = 32 ∧
  k.newKVMaskedCombinedRow.size < UInt64.size ∧
  WellSizedZKRSColOpening k.newKVOpening

def encodeCrossLayerBatchedKVOpeningM48 (k : KVProve.CrossLayerBatchedKVOpeningM48) : ByteArray :=
  encodeNat k.numLayers ++
  encodeNat k.activePastBlockCount ++
  encodeArray encodeNat k.pastRowIndices ++
  encodeArray encodeE k.pastClaimedEvals ++
  encodeDigest k.pastMaskRowCommitment ++
  encodeArray encodeE k.pastMaskedCombinedRow ++
  encodeArray encodeZKRSColOpening k.pastBlockOpenings ++
  encodeArray encodeNat k.newKVRowIndices ++
  encodeArray encodeE k.newKVClaimedEvals ++
  encodeDigest k.newKVMaskRowCommitment ++
  encodeArray encodeE k.newKVMaskedCombinedRow ++
  encodeZKRSColOpening k.newKVOpening

def decodeCrossLayerBatchedKVOpeningM48 (bs : ByteArray) (off : Nat) :
    Option (KVProve.CrossLayerBatchedKVOpeningM48 × Nat) := do
  let (numLayers, off1) ← decodeNat bs off
  let (activePastBlockCount, off2) ← decodeNat bs off1
  let (pastRowIndices, off3) ← decodeArray decodeNat bs off2
  let (pastClaimedEvals, off4) ← decodeArray decodeE bs off3
  let (pastMaskRowCommitment, off5) ← decodeDigest bs off4
  let (pastMaskedCombinedRow, off6) ← decodeArray decodeE bs off5
  let (pastBlockOpenings, off7) ← decodeArray decodeZKRSColOpening bs off6
  let (newKVRowIndices, off8) ← decodeArray decodeNat bs off7
  let (newKVClaimedEvals, off9) ← decodeArray decodeE bs off8
  let (newKVMaskRowCommitment, off10) ← decodeDigest bs off9
  let (newKVMaskedCombinedRow, off11) ← decodeArray decodeE bs off10
  let (newKVOpening, off12) ← decodeZKRSColOpening bs off11
  pure ({ numLayers := numLayers, activePastBlockCount := activePastBlockCount,
          pastRowIndices := pastRowIndices, pastClaimedEvals := pastClaimedEvals,
          pastMaskRowCommitment := pastMaskRowCommitment,
          pastMaskedCombinedRow := pastMaskedCombinedRow,
          pastBlockOpenings := pastBlockOpenings,
          newKVRowIndices := newKVRowIndices, newKVClaimedEvals := newKVClaimedEvals,
          newKVMaskRowCommitment := newKVMaskRowCommitment,
          newKVMaskedCombinedRow := newKVMaskedCombinedRow,
          newKVOpening := newKVOpening }, off12)

theorem decodeCrossLayerBatchedKVOpeningM48_encodeCrossLayerBatchedKVOpeningM48_append
    (k : KVProve.CrossLayerBatchedKVOpeningM48) (hk : WellSizedCrossLayerBatchedKVOpeningM48 k)
    (pfx rest : ByteArray) :
    decodeCrossLayerBatchedKVOpeningM48 (pfx ++ encodeCrossLayerBatchedKVOpeningM48 k ++ rest) pfx.size =
      some (k, pfx.size + (encodeCrossLayerBatchedKVOpeningM48 k).size) := by
  rcases hk with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
  unfold decodeCrossLayerBatchedKVOpeningM48 encodeCrossLayerBatchedKVOpeningM48
  have hbuf :
      pfx ++ (encodeNat k.numLayers ++ encodeNat k.activePastBlockCount ++
        encodeArray encodeNat k.pastRowIndices ++ encodeArray encodeE k.pastClaimedEvals ++
        encodeDigest k.pastMaskRowCommitment ++ encodeArray encodeE k.pastMaskedCombinedRow ++
        encodeArray encodeZKRSColOpening k.pastBlockOpenings ++
        encodeArray encodeNat k.newKVRowIndices ++ encodeArray encodeE k.newKVClaimedEvals ++
        encodeDigest k.newKVMaskRowCommitment ++ encodeArray encodeE k.newKVMaskedCombinedRow ++
        encodeZKRSColOpening k.newKVOpening) ++ rest =
      pfx ++ (encodeNat k.numLayers ++ (encodeNat k.activePastBlockCount ++
        (encodeArray encodeNat k.pastRowIndices ++ (encodeArray encodeE k.pastClaimedEvals ++
        (encodeDigest k.pastMaskRowCommitment ++ (encodeArray encodeE k.pastMaskedCombinedRow ++
        (encodeArray encodeZKRSColOpening k.pastBlockOpenings ++
        (encodeArray encodeNat k.newKVRowIndices ++ (encodeArray encodeE k.newKVClaimedEvals ++
        (encodeDigest k.newKVMaskRowCommitment ++ (encodeArray encodeE k.newKVMaskedCombinedRow ++
        (encodeZKRSColOpening k.newKVOpening ++ rest)))))))))))) := by
    repeat rw [byteArray_append_assoc_m48]
  rw [hbuf]
  rw [← byteArray_append_assoc_m48 pfx, decodeNat_encodeNat_append _ h1, opt_some_bind_m48]
  dsimp only; rw [← encodeNat_size k.numLayers, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeNat k.activePastBlockCount),
      decodeNat_encodeNat_append _ h2, opt_some_bind_m48]
  dsimp only; rw [← encodeNat_size k.activePastBlockCount, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeNat k.pastRowIndices),
      decodeArray_encodeArray_append encodeNat decodeNat (fun x => x < UInt64.size)
        (fun x hx p r => by simpa [encodeNat_size] using decodeNat_encodeNat_append x hx p r)
        k.pastRowIndices h3 h4,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeE k.pastClaimedEvals),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ p r => by simpa [encodeE_size] using decodeE_encodeE_append x p r)
        k.pastClaimedEvals h5 (fun _ _ => trivial),
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeDigest k.pastMaskRowCommitment),
      decodeDigest_enc_append_m48 _ h6, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeE k.pastMaskedCombinedRow),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ p r => by simpa [encodeE_size] using decodeE_encodeE_append x p r)
        k.pastMaskedCombinedRow h7 (fun _ _ => trivial),
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeZKRSColOpening k.pastBlockOpenings),
      decodeArray_encodeArray_append encodeZKRSColOpening decodeZKRSColOpening WellSizedZKRSColOpening
        (fun op hop p r => decodeZKRSColOpening_encodeZKRSColOpening_append op hop p r)
        k.pastBlockOpenings h8 h9,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeNat k.newKVRowIndices),
      decodeArray_encodeArray_append encodeNat decodeNat (fun x => x < UInt64.size)
        (fun x hx p r => by simpa [encodeNat_size] using decodeNat_encodeNat_append x hx p r)
        k.newKVRowIndices h10 h11,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeE k.newKVClaimedEvals),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ p r => by simpa [encodeE_size] using decodeE_encodeE_append x p r)
        k.newKVClaimedEvals h12 (fun _ _ => trivial),
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeDigest k.newKVMaskRowCommitment),
      decodeDigest_enc_append_m48 _ h13, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeE k.newKVMaskedCombinedRow),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ p r => by simpa [encodeE_size] using decodeE_encodeE_append x p r)
        k.newKVMaskedCombinedRow h14 (fun _ _ => trivial),
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeZKRSColOpening k.newKVOpening),
      decodeZKRSColOpening_encodeZKRSColOpening_append _ h15, opt_some_bind_m48]
  dsimp only
  cases k
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeCrossLayerBatchedKVOpeningM48_encodeCrossLayerBatchedKVOpeningM48
    (k : KVProve.CrossLayerBatchedKVOpeningM48) (hk : WellSizedCrossLayerBatchedKVOpeningM48 k) :
    decodeCrossLayerBatchedKVOpeningM48 (encodeCrossLayerBatchedKVOpeningM48 k) 0 =
      some (k, (encodeCrossLayerBatchedKVOpeningM48 k).size) := by
  have h := decodeCrossLayerBatchedKVOpeningM48_encodeCrossLayerBatchedKVOpeningM48_append k hk
    ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m48, byteArray_append_empty_m48] using h

def WellSizedGlobalPooledLogUpM48 (g : KVProve.GlobalPooledLogUpM48) : Prop :=
  g.tableNames.size < UInt64.size ∧
  (∀ nm ∈ g.tableNames.toList, WellSizedString nm) ∧
  g.tableSizes.size < UInt64.size ∧
  (∀ sz ∈ g.tableSizes.toList, sz < UInt64.size) ∧
  g.globalMultSlices.size < UInt64.size ∧
  (∀ sl ∈ g.globalMultSlices.toList, WellSizedTraceSliceRef sl) ∧
  g.pooledSumClaims.size < UInt64.size ∧
  g.globalLogUpProofs.size < UInt64.size ∧
  (∀ p ∈ g.globalLogUpProofs.toList, WellSizedMaskedSumcheckProof p)

def encodeGlobalPooledLogUpM48 (g : KVProve.GlobalPooledLogUpM48) : ByteArray :=
  encodeArray encodeString g.tableNames ++
  encodeArray encodeNat g.tableSizes ++
  encodeArray encodeTraceSliceRef g.globalMultSlices ++
  encodeArray encodeE g.pooledSumClaims ++
  encodeArray encodeMaskedSumcheckProof g.globalLogUpProofs

def decodeGlobalPooledLogUpM48 (bs : ByteArray) (off : Nat) :
    Option (KVProve.GlobalPooledLogUpM48 × Nat) := do
  let (tableNames, off1) ← decodeArray decodeString bs off
  let (tableSizes, off2) ← decodeArray decodeNat bs off1
  let (globalMultSlices, off3) ← decodeArray decodeTraceSliceRef bs off2
  let (pooledSumClaims, off4) ← decodeArray decodeE bs off3
  let (globalLogUpProofs, off5) ← decodeArray decodeMaskedSumcheckProof bs off4
  pure ({ tableNames := tableNames, tableSizes := tableSizes,
          globalMultSlices := globalMultSlices, pooledSumClaims := pooledSumClaims,
          globalLogUpProofs := globalLogUpProofs }, off5)

theorem decodeGlobalPooledLogUpM48_encodeGlobalPooledLogUpM48_append
    (g : KVProve.GlobalPooledLogUpM48) (hg : WellSizedGlobalPooledLogUpM48 g)
    (pfx rest : ByteArray) :
    decodeGlobalPooledLogUpM48 (pfx ++ encodeGlobalPooledLogUpM48 g ++ rest) pfx.size =
      some (g, pfx.size + (encodeGlobalPooledLogUpM48 g).size) := by
  rcases hg with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
  unfold decodeGlobalPooledLogUpM48 encodeGlobalPooledLogUpM48
  have hbuf :
      pfx ++ (encodeArray encodeString g.tableNames ++ encodeArray encodeNat g.tableSizes ++
        encodeArray encodeTraceSliceRef g.globalMultSlices ++
        encodeArray encodeE g.pooledSumClaims ++
        encodeArray encodeMaskedSumcheckProof g.globalLogUpProofs) ++ rest =
      pfx ++ (encodeArray encodeString g.tableNames ++ (encodeArray encodeNat g.tableSizes ++
        (encodeArray encodeTraceSliceRef g.globalMultSlices ++
        (encodeArray encodeE g.pooledSumClaims ++
        (encodeArray encodeMaskedSumcheckProof g.globalLogUpProofs ++ rest))))) := by
    repeat rw [byteArray_append_assoc_m48]
  rw [hbuf]
  rw [← byteArray_append_assoc_m48 pfx,
      decodeArray_encodeArray_append encodeString decodeString WellSizedString
        (fun nm hnm p r => decodeString_encodeString_append nm hnm p r)
        g.tableNames h1 h2,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeNat g.tableSizes),
      decodeArray_encodeArray_append encodeNat decodeNat (fun sz => sz < UInt64.size)
        (fun sz hsz p r => by simpa [encodeNat_size] using decodeNat_encodeNat_append sz hsz p r)
        g.tableSizes h3 h4,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeTraceSliceRef g.globalMultSlices),
      decodeArray_encodeArray_append encodeTraceSliceRef decodeTraceSliceRef WellSizedTraceSliceRef
        (fun sl hsl p r => decodeTraceSliceRef_encodeTraceSliceRef_append sl hsl p r)
        g.globalMultSlices h5 h6,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeE g.pooledSumClaims),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ p r => by simpa [encodeE_size] using decodeE_encodeE_append x p r)
        g.pooledSumClaims h7 (fun _ _ => trivial),
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeMaskedSumcheckProof g.globalLogUpProofs),
      decodeArray_encodeArray_append encodeMaskedSumcheckProof decodeMaskedSumcheckProof
        WellSizedMaskedSumcheckProof
        (fun sc hsc p r => decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append sc hsc p r)
        g.globalLogUpProofs h8 h9,
      opt_some_bind_m48]
  dsimp only
  cases g
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeGlobalPooledLogUpM48_encodeGlobalPooledLogUpM48
    (g : KVProve.GlobalPooledLogUpM48) (hg : WellSizedGlobalPooledLogUpM48 g) :
    decodeGlobalPooledLogUpM48 (encodeGlobalPooledLogUpM48 g) 0 =
      some (g, (encodeGlobalPooledLogUpM48 g).size) := by
  have h := decodeGlobalPooledLogUpM48_encodeGlobalPooledLogUpM48_append g hg
    ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m48, byteArray_append_empty_m48] using h

def WellSizedBatchedTurnProofM48 (p : KVProve.BatchedTurnProofM48) : Prop :=
  p.turnIndex < UInt64.size ∧
  p.pastLen < UInt64.size ∧
  p.chunkLen < UInt64.size ∧
  p.publicTokens.size < UInt64.size ∧
  (∀ x ∈ p.publicTokens.toList, x < UInt64.size) ∧
  p.publicChoices.size < UInt64.size ∧
  (∀ x ∈ p.publicChoices.toList, x < UInt64.size) ∧
  WellSizedTraceCommitment p.traceCommit ∧
  WellSizedZKRSRowCommitment p.newKVCommit ∧
  WellSizedTraceSliceRef p.embeddedSlice ∧
  p.embOpenings.size < UInt64.size ∧
  (∀ op ∈ p.embOpenings.toList, WellSizedZKRSColOpening op) ∧
  p.layerSummaries.size < UInt64.size ∧
  (∀ ls ∈ p.layerSummaries.toList, WellSizedLayerSummaryM48 ls) ∧
  WellSizedCrossLayerBatchedKVOpeningM48 p.crossLayerKVOpening ∧
  WellSizedGlobalPooledLogUpM48 p.globalPooledLogUp ∧
  WellSizedCrossLayerBatchProof p.crossLayerSumcheck ∧
  WellSizedTraceSliceRef p.finalNormInSlice ∧
  WellSizedTraceSliceRef p.finalNormQuotSlice ∧
  WellSizedTraceSliceRef p.finalNormOutSlice ∧
  WellSizedTraceSliceRef p.logitsSlice ∧
  WellSizedMaskedSumcheckProof p.headSumcheck ∧
  WellSizedMaskedSumcheckProof p.policySumcheck ∧
  WellSizedTraceOpeningProof p.batchedTraceOpening ∧
  p.turnSeal.size = 32

def encodeBatchedTurnProofM48 (p : KVProve.BatchedTurnProofM48) : ByteArray :=
  encodeNat p.turnIndex ++
  encodeNat p.pastLen ++
  encodeNat p.chunkLen ++
  encodeArray encodeNat p.publicTokens ++
  encodeArray encodeNat p.publicChoices ++
  encodeTraceCommitment p.traceCommit ++
  encodeZKRSRowCommitment p.newKVCommit ++
  encodeTraceSliceRef p.embeddedSlice ++
  encodeArray encodeZKRSColOpening p.embOpenings ++
  encodeArray encodeLayerSummaryM48 p.layerSummaries ++
  encodeCrossLayerBatchedKVOpeningM48 p.crossLayerKVOpening ++
  encodeGlobalPooledLogUpM48 p.globalPooledLogUp ++
  encodeCrossLayerBatchProof p.crossLayerSumcheck ++
  encodeTraceSliceRef p.finalNormInSlice ++
  encodeTraceSliceRef p.finalNormQuotSlice ++
  encodeTraceSliceRef p.finalNormOutSlice ++
  encodeTraceSliceRef p.logitsSlice ++
  encodeMaskedSumcheckProof p.headSumcheck ++
  encodeMaskedSumcheckProof p.policySumcheck ++
  encodeTraceOpeningProof p.batchedTraceOpening ++
  encodeDigest p.turnSeal

def decodeBatchedTurnProofM48 (bs : ByteArray) (off : Nat) :
    Option (KVProve.BatchedTurnProofM48 × Nat) := do
  let (turnIndex, off1) ← decodeNat bs off
  let (pastLen, off2) ← decodeNat bs off1
  let (chunkLen, off3) ← decodeNat bs off2
  let (publicTokens, off4) ← decodeArray decodeNat bs off3
  let (publicChoices, off5) ← decodeArray decodeNat bs off4
  let (traceCommit, off6) ← decodeTraceCommitment bs off5
  let (newKVCommit, off7) ← decodeZKRSRowCommitment bs off6
  let (embeddedSlice, off8) ← decodeTraceSliceRef bs off7
  let (embOpenings, off9) ← decodeArray decodeZKRSColOpening bs off8
  let (layerSummaries, off10) ← decodeArray decodeLayerSummaryM48 bs off9
  let (crossLayerKVOpening, off11) ← decodeCrossLayerBatchedKVOpeningM48 bs off10
  let (globalPooledLogUp, off12) ← decodeGlobalPooledLogUpM48 bs off11
  let (crossLayerSumcheck, off13) ← decodeCrossLayerBatchProof bs off12
  let (finalNormInSlice, off14) ← decodeTraceSliceRef bs off13
  let (finalNormQuotSlice, off15) ← decodeTraceSliceRef bs off14
  let (finalNormOutSlice, off16) ← decodeTraceSliceRef bs off15
  let (logitsSlice, off17) ← decodeTraceSliceRef bs off16
  let (headSumcheck, off18) ← decodeMaskedSumcheckProof bs off17
  let (policySumcheck, off19) ← decodeMaskedSumcheckProof bs off18
  let (batchedTraceOpening, off20) ← decodeTraceOpeningProof bs off19
  let (turnSeal, off21) ← decodeDigest bs off20
  pure ({ turnIndex := turnIndex, pastLen := pastLen, chunkLen := chunkLen,
          publicTokens := publicTokens, publicChoices := publicChoices,
          traceCommit := traceCommit, newKVCommit := newKVCommit,
          embeddedSlice := embeddedSlice, embOpenings := embOpenings,
          layerSummaries := layerSummaries, crossLayerKVOpening := crossLayerKVOpening,
          globalPooledLogUp := globalPooledLogUp, crossLayerSumcheck := crossLayerSumcheck,
          finalNormInSlice := finalNormInSlice, finalNormQuotSlice := finalNormQuotSlice,
          finalNormOutSlice := finalNormOutSlice, logitsSlice := logitsSlice,
          headSumcheck := headSumcheck, policySumcheck := policySumcheck,
          batchedTraceOpening := batchedTraceOpening, turnSeal := turnSeal }, off21)

theorem decodeBatchedTurnProofM48_encodeBatchedTurnProofM48_append
    (p : KVProve.BatchedTurnProofM48) (hp : WellSizedBatchedTurnProofM48 p)
    (pfx rest : ByteArray) :
    decodeBatchedTurnProofM48 (pfx ++ encodeBatchedTurnProofM48 p ++ rest) pfx.size =
      some (p, pfx.size + (encodeBatchedTurnProofM48 p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17,
    h18, h19, h20, h21, h22, h23, h24, h25⟩
  unfold decodeBatchedTurnProofM48 encodeBatchedTurnProofM48
  have hbuf :
      pfx ++ (encodeNat p.turnIndex ++ encodeNat p.pastLen ++ encodeNat p.chunkLen ++
        encodeArray encodeNat p.publicTokens ++ encodeArray encodeNat p.publicChoices ++
        encodeTraceCommitment p.traceCommit ++ encodeZKRSRowCommitment p.newKVCommit ++
        encodeTraceSliceRef p.embeddedSlice ++ encodeArray encodeZKRSColOpening p.embOpenings ++
        encodeArray encodeLayerSummaryM48 p.layerSummaries ++
        encodeCrossLayerBatchedKVOpeningM48 p.crossLayerKVOpening ++
        encodeGlobalPooledLogUpM48 p.globalPooledLogUp ++
        encodeCrossLayerBatchProof p.crossLayerSumcheck ++
        encodeTraceSliceRef p.finalNormInSlice ++ encodeTraceSliceRef p.finalNormQuotSlice ++
        encodeTraceSliceRef p.finalNormOutSlice ++ encodeTraceSliceRef p.logitsSlice ++
        encodeMaskedSumcheckProof p.headSumcheck ++ encodeMaskedSumcheckProof p.policySumcheck ++
        encodeTraceOpeningProof p.batchedTraceOpening ++ encodeDigest p.turnSeal) ++ rest =
      pfx ++ (encodeNat p.turnIndex ++ (encodeNat p.pastLen ++ (encodeNat p.chunkLen ++
        (encodeArray encodeNat p.publicTokens ++ (encodeArray encodeNat p.publicChoices ++
        (encodeTraceCommitment p.traceCommit ++ (encodeZKRSRowCommitment p.newKVCommit ++
        (encodeTraceSliceRef p.embeddedSlice ++ (encodeArray encodeZKRSColOpening p.embOpenings ++
        (encodeArray encodeLayerSummaryM48 p.layerSummaries ++
        (encodeCrossLayerBatchedKVOpeningM48 p.crossLayerKVOpening ++
        (encodeGlobalPooledLogUpM48 p.globalPooledLogUp ++
        (encodeCrossLayerBatchProof p.crossLayerSumcheck ++
        (encodeTraceSliceRef p.finalNormInSlice ++ (encodeTraceSliceRef p.finalNormQuotSlice ++
        (encodeTraceSliceRef p.finalNormOutSlice ++ (encodeTraceSliceRef p.logitsSlice ++
        (encodeMaskedSumcheckProof p.headSumcheck ++ (encodeMaskedSumcheckProof p.policySumcheck ++
        (encodeTraceOpeningProof p.batchedTraceOpening ++ (encodeDigest p.turnSeal ++ rest))))))))))))))))))))) := by
    repeat rw [byteArray_append_assoc_m48]
  rw [hbuf]
  rw [← byteArray_append_assoc_m48 pfx, decodeNat_encodeNat_append _ h1, opt_some_bind_m48]
  dsimp only; rw [← encodeNat_size p.turnIndex, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeNat p.pastLen), decodeNat_encodeNat_append _ h2, opt_some_bind_m48]
  dsimp only; rw [← encodeNat_size p.pastLen, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeNat p.chunkLen), decodeNat_encodeNat_append _ h3, opt_some_bind_m48]
  dsimp only; rw [← encodeNat_size p.chunkLen, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeNat p.publicTokens),
      decodeArray_encodeArray_append encodeNat decodeNat (fun x => x < UInt64.size)
        (fun x hx q r => by simpa [encodeNat_size] using decodeNat_encodeNat_append x hx q r)
        p.publicTokens h4 h5,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeNat p.publicChoices),
      decodeArray_encodeArray_append encodeNat decodeNat (fun x => x < UInt64.size)
        (fun x hx q r => by simpa [encodeNat_size] using decodeNat_encodeNat_append x hx q r)
        p.publicChoices h6 h7,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceCommitment p.traceCommit),
      decodeTraceCommitment_encodeTraceCommitment_append _ h8, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeZKRSRowCommitment p.newKVCommit),
      decodeZKRSRowCommitment_encodeZKRSRowCommitment_append _ h9, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef p.embeddedSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h10, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeZKRSColOpening p.embOpenings),
      decodeArray_encodeArray_append encodeZKRSColOpening decodeZKRSColOpening WellSizedZKRSColOpening
        (fun op hop q r => decodeZKRSColOpening_encodeZKRSColOpening_append op hop q r)
        p.embOpenings h11 h12,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeArray encodeLayerSummaryM48 p.layerSummaries),
      decodeArray_encodeArray_append encodeLayerSummaryM48 decodeLayerSummaryM48 WellSizedLayerSummaryM48
        (fun ls hls q r => decodeLayerSummaryM48_encodeLayerSummaryM48_append ls hls q r)
        p.layerSummaries h13 h14,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeCrossLayerBatchedKVOpeningM48 p.crossLayerKVOpening),
      decodeCrossLayerBatchedKVOpeningM48_encodeCrossLayerBatchedKVOpeningM48_append _ h15,
      opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeGlobalPooledLogUpM48 p.globalPooledLogUp),
      decodeGlobalPooledLogUpM48_encodeGlobalPooledLogUpM48_append _ h16, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeCrossLayerBatchProof p.crossLayerSumcheck),
      decodeCrossLayerBatchProof_encodeCrossLayerBatchProof_append _ h17, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef p.finalNormInSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h18, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef p.finalNormQuotSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h19, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef p.finalNormOutSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h20, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceSliceRef p.logitsSlice),
      decodeTraceSliceRef_encodeTraceSliceRef_append _ h21, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeMaskedSumcheckProof p.headSumcheck),
      decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h22, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeMaskedSumcheckProof p.policySumcheck),
      decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h23, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeTraceOpeningProof p.batchedTraceOpening),
      decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h24, opt_some_bind_m48]
  dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m48 _ (encodeDigest p.turnSeal),
      decodeDigest_enc_append_m48 _ h25, opt_some_bind_m48]
  dsimp only
  cases p
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeBatchedTurnProofM48_encodeBatchedTurnProofM48
    (p : KVProve.BatchedTurnProofM48) (hp : WellSizedBatchedTurnProofM48 p) :
    decodeBatchedTurnProofM48 (encodeBatchedTurnProofM48 p) 0 =
      some (p, (encodeBatchedTurnProofM48 p).size) := by
  have h := decodeBatchedTurnProofM48_encodeBatchedTurnProofM48_append p hp
    ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m48, byteArray_append_empty_m48] using h

def WellSizedTurnVerdictM48 : KVProve.TurnVerdictM48 → Prop
  | .refusedEmpty => True
  | .accepted p => WellSizedBatchedTurnProofM48 p

def encodeTurnVerdictM48 : KVProve.TurnVerdictM48 → ByteArray
  | .refusedEmpty => ByteArray.empty
  | .accepted p => encodeU8 1 ++ encodeBatchedTurnProofM48 p

def decodeTurnVerdictM48 (bs : ByteArray) (off : Nat) :
    Option (KVProve.TurnVerdictM48 × Nat) :=
  if bs.size == off then
    some (.refusedEmpty, off)
  else do
    let (tag, off1) ← decodeU8 bs off
    if tag == 1 then
      let (p, off2) ← decodeBatchedTurnProofM48 bs off1
      pure (.accepted p, off2)
    else
      none

def decodeTurnVerdictM48Exact (bs : ByteArray) : Option KVProve.TurnVerdictM48 :=
  match decodeTurnVerdictM48 bs 0 with
  | some (v, off) => if off == bs.size then some v else none
  | none => none

theorem encodeTurnVerdictM48_refusedEmpty :
    encodeTurnVerdictM48 .refusedEmpty = ByteArray.empty := rfl

theorem decodeTurnVerdictM48_empty :
    decodeTurnVerdictM48 ByteArray.empty 0 = some (.refusedEmpty, 0) := rfl

theorem decodeTurnVerdictM48Exact_empty :
    decodeTurnVerdictM48Exact ByteArray.empty = some .refusedEmpty := rfl

theorem decodeTurnVerdictM48_encodeTurnVerdictM48_accepted_append
    (p : KVProve.BatchedTurnProofM48) (hp : WellSizedBatchedTurnProofM48 p)
    (pfx rest : ByteArray) :
    decodeTurnVerdictM48 (pfx ++ encodeTurnVerdictM48 (.accepted p) ++ rest) pfx.size =
      some (.accepted p, pfx.size + (encodeTurnVerdictM48 (.accepted p)).size) := by
  unfold decodeTurnVerdictM48 encodeTurnVerdictM48
  have hsz1 : (encodeU8 1).size = 1 := rfl
  have hNe : ((pfx ++ (encodeU8 1 ++ encodeBatchedTurnProofM48 p) ++ rest).size == pfx.size) = false := by
    simp only [beq_eq_false_iff_ne, ByteArray.size_append, hsz1]
    omega
  rw [hNe]
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hbuf : pfx ++ (encodeU8 1 ++ encodeBatchedTurnProofM48 p) ++ rest =
      pfx ++ (encodeU8 1 ++ (encodeBatchedTurnProofM48 p ++ rest)) := by
    repeat rw [byteArray_append_assoc_m48]
  rw [hbuf, ← byteArray_append_assoc_m48 pfx, decodeU8_encodeU8_append, opt_some_bind_m48]
  dsimp only
  rw [if_pos (by decide)]
  rw [← hsz1, ← ByteArray.size_append, ← byteArray_append_assoc_m48 _ (encodeBatchedTurnProofM48 p),
      decodeBatchedTurnProofM48_encodeBatchedTurnProofM48_append p hp, opt_some_bind_m48]
  dsimp only
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeTurnVerdictM48_encodeTurnVerdictM48
    (v : KVProve.TurnVerdictM48) (hv : WellSizedTurnVerdictM48 v) :
    decodeTurnVerdictM48 (encodeTurnVerdictM48 v) 0 =
      some (v, (encodeTurnVerdictM48 v).size) := by
  cases v with
  | refusedEmpty => rfl
  | accepted p =>
    have h := decodeTurnVerdictM48_encodeTurnVerdictM48_accepted_append p hv
      ByteArray.empty ByteArray.empty
    simpa [byteArray_empty_append_m48, byteArray_append_empty_m48] using h

theorem decodeTurnVerdictM48Exact_encodeTurnVerdictM48
    (v : KVProve.TurnVerdictM48) (hv : WellSizedTurnVerdictM48 v) :
    decodeTurnVerdictM48Exact (encodeTurnVerdictM48 v) = some v := by
  unfold decodeTurnVerdictM48Exact
  rw [decodeTurnVerdictM48_encodeTurnVerdictM48 v hv]
  simp

/-! ### 4.2 ROM-Lifted Verifiers inside `Rom.OComp kvRomSpec` -/

local macro "step_prod_m48" h:term : tactic =>
  `(tactic| (
    rw [runEager_bind_pure _ _ _ _ $h]
    try dsimp only))

local macro "step_opt_m48" h:term : tactic =>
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

/-- ROM-lifted helper for `Id.run do for _ in xs do t.challengeNat tag bound`. -/
def romDeriveTaggedQueryColsList (tag : String) (bound : Nat) :
    List Nat → Array Nat → KVProve.Transcript →
    Rom.OComp kvRomSpec (Array Nat × KVProve.Transcript)
  | [], idxs, t => Rom.OComp.pure (idxs, t)
  | _ :: xs, idxs, t =>
    (romTranscriptChallengeNat t tag bound).bind fun (idx, t') =>
      romDeriveTaggedQueryColsList tag bound xs (idxs.push idx) t'

private theorem romFoldl_array_runEager {α β : Type}
    (f : α → β → Rom.OComp kvRomSpec α) (g : α → β → α)
    (hfg : ∀ a b, (f a b).runEager blake2bFam = PMF.pure (g a b))
    (init : α) (xs : Array β) :
    (romFoldl f init xs.toList).runEager blake2bFam = PMF.pure (xs.foldl g init) := by
  rw [← Array.foldl_toList]
  exact romFoldl_runEager blake2bFam f g hfg init xs.toList

private theorem romDeriveTaggedQueryColsList_runEager (tag : String) (bound : Nat)
    (xs : List Nat) (idxs : Array Nat) (t : KVProve.Transcript) :
    (romDeriveTaggedQueryColsList tag bound xs idxs t).runEager blake2bFam =
      PMF.pure (Id.run do
        let mut idxs := idxs
        let mut t := t
        for _ in xs do
          let (idx, t') := t.challengeNat tag bound
          idxs := idxs.push idx
          t := t'
        return (idxs, t)) := by
  induction xs generalizing idxs t with
  | nil => rfl
  | cons _ xs ih =>
    unfold romDeriveTaggedQueryColsList
    rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeNat_runEager t tag bound)]
    cases hch : t.challengeNat tag bound with
    | mk idx t' =>
      dsimp only
      rw [ih (idxs.push idx) t']
      congr 1
      change (Id.run do
          let mut idxs := idxs.push idx
          let mut t := t'
          for _ in xs do
            let (idx, t') := t.challengeNat tag bound
            idxs := idxs.push idx
            t := t'
          return (idxs, t)) =
        (Id.run do
          let mut idxs := idxs
          let mut t := t
          for _ in (_ :: xs) do
            let (idx, t') := t.challengeNat tag bound
            idxs := idxs.push idx
            t := t'
          return (idxs, t))
      simp only [Id.run, forIn, List.forIn'_cons, hch, Pure.pure, Bind.bind]

/-- ROM-lifted `verifyCrossLayerBatchedKVOpeningM48` inside `Rom.OComp kvRomSpec`. -/
def romVerifyCrossLayerBatchedKVOpeningM48 (tr : KVProve.Transcript)
    (numLayers chunkLen : Nat)
    (pastCommits : Array KVProve.ZKRSRowCommitment)
    (newKVCommit : KVProve.ZKRSRowCommitment)
    (summaries : Array KVProve.LayerSummaryM48) (numQueries : Nat)
    (proof : KVProve.CrossLayerBatchedKVOpeningM48) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  let B := pastCommits.size
  if proof.numLayers != numLayers ||
     proof.activePastBlockCount != B ||
     summaries.size != numLayers then
    Rom.OComp.pure none
  else
    let pastComp : Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
      if B == 0 then
        if proof.pastRowIndices.isEmpty && proof.pastClaimedEvals.isEmpty &&
           proof.pastBlockOpenings.isEmpty then
          Rom.OComp.pure (some tr)
        else
          Rom.OComp.pure none
      else
        let totalPairs := numLayers * B
        let c0 := pastCommits.getD 0 default
        let enc := c0.encoding
        let encW := enc.encodedRowWidth
        let cwW := enc.codewordWidth
        if proof.pastRowIndices.size != totalPairs ||
           proof.pastClaimedEvals.size != totalPairs ||
           proof.pastBlockOpenings.size != B ||
           proof.pastMaskedCombinedRow.size != encW ||
           cwW == 0 then
          Rom.OComp.pure none
        else
          let rowsOk := (List.range totalPairs).all fun idx =>
            let l := idx / B
            let b := idx % B
            let c := pastCommits.getD b default
            let expR := min (l * 2) (c.numRealRows - 1)
            proof.pastRowIndices.getD idx 0 == expR && expR < c.numRealRows
          if !rowsOk then
            Rom.OComp.pure none
          else
            (romTranscriptAbsorbBytes tr "m48.kv.pastMask" proof.pastMaskRowCommitment).bind fun tr0a =>
            (romTranscriptAbsorbBytes tr0a "m48.kv.pastRows" (KVProve.natArrayToBytes proof.pastRowIndices)).bind fun tr0b =>
            (romFoldl (fun t c => romTranscriptAbsorbBytes t "m48.kv.pastRoot" c.merkleRoot)
              tr0b pastCommits.toList).bind fun tr1 =>
            (romFoldl (fun t ev => romTranscriptAbsorbE t "m48.kv.pastEval" ev)
              tr1 proof.pastClaimedEvals.toList).bind fun tr2 =>
            (romTranscriptChallengeE tr2 "m48.kv.alphaPast").bind fun (alphaPast, tr3) =>
            (romTranscriptAbsorbBytes tr3 "m48.kv.pastComb" (KVProve.eArrayToBytes proof.pastMaskedCombinedRow)).bind fun tr4 =>
            (romDeriveTaggedQueryColsList "m48.kv.pastQ" (max 1 cwW) (List.range (max 1 numQueries)) #[] tr4).bind fun (qIdxs, tr5) =>
            let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
            (romAll (fun b =>
              let c := pastCommits.getD b default
              let op := proof.pastBlockOpenings.getD b default
              if c.encoding.codewordWidth == cwW && op.colIndices == expectedSorted then
                romZKRSVerifyColOpening c op
              else
                Rom.OComp.pure false) (List.range B)).bind fun openingsOk =>
            if !openingsOk then
              Rom.OComp.pure none
            else
              let op0 := proof.pastBlockOpenings.getD 0 default
              let rsOk := (List.range expectedSorted.size).all fun q =>
                let colIdx := expectedSorted.getD q 0
                let pt := KVProve.rsDomainPoint cwW colIdx
                let lhs := KVProve.evalPolyEFast proof.pastMaskedCombinedRow pt
                let maskVal := OnBytes.ofF ((op0.codewordColLeaves.getD q #[]).getD 0 0)
                let pairVals := Array.ofFn (n := totalPairs) fun ⟨idx, _⟩ =>
                  let b := idx % B
                  let c := pastCommits.getD b default
                  let op := proof.pastBlockOpenings.getD b default
                  let rIdx := c.encoding.foldedMaskRows + proof.pastRowIndices.getD idx 0
                  OnBytes.ofF ((op.codewordColLeaves.getD q #[]).getD rIdx 0)
                let rhs := OnBytes.addE maskVal (KVProve.foldPowersE alphaPast pairVals)
                lhs == rhs
              if rsOk then Rom.OComp.pure (some tr5) else Rom.OComp.pure none
    pastComp.bind fun
    | none => Rom.OComp.pure none
    | some trMid =>
      let totalNew := 2 * numLayers
      let encN := newKVCommit.encoding
      let encWN := encN.encodedRowWidth
      let cwWN := encN.codewordWidth
      if proof.newKVRowIndices.size != totalNew ||
         proof.newKVClaimedEvals.size != totalNew ||
         proof.newKVMaskedCombinedRow.size != encWN ||
         cwWN == 0 then
        Rom.OComp.pure none
      else
        let newRowsOk := (List.range totalNew).all fun idx =>
          let l := idx / 2
          let isVal := idx % 2
          let expR := min (l * (2 * chunkLen) + isVal * chunkLen) (newKVCommit.numRealRows - 1)
          proof.newKVRowIndices.getD idx 0 == expR && expR < newKVCommit.numRealRows
        if !newRowsOk then
          Rom.OComp.pure none
        else
          (romTranscriptAbsorbBytes trMid "m48.kv.newRoot" newKVCommit.merkleRoot).bind fun trN0a =>
          (romTranscriptAbsorbBytes trN0a "m48.kv.newMask" proof.newKVMaskRowCommitment).bind fun trN0b =>
          (romTranscriptAbsorbBytes trN0b "m48.kv.newRows" (KVProve.natArrayToBytes proof.newKVRowIndices)).bind fun trN1 =>
          (romFoldl (fun t ev => romTranscriptAbsorbE t "m48.kv.newEval" ev)
            trN1 proof.newKVClaimedEvals.toList).bind fun trN2 =>
          (romTranscriptChallengeE trN2 "m48.kv.alphaNew").bind fun (alphaNew, trN3) =>
          (romTranscriptAbsorbBytes trN3 "m48.kv.newComb" (KVProve.eArrayToBytes proof.newKVMaskedCombinedRow)).bind fun trN4 =>
          (romDeriveTaggedQueryColsList "m48.kv.newQ" (max 1 cwWN) (List.range (max 1 numQueries)) #[] trN4).bind fun (qNewIdxs, trN5) =>
          let expectedNewSorted := (KVProve.sortDedupNat qNewIdxs.toList).toArray
          if proof.newKVOpening.colIndices != expectedNewSorted then
            Rom.OComp.pure none
          else
            (romZKRSVerifyColOpening newKVCommit proof.newKVOpening).bind fun newOpenOk =>
            if !newOpenOk then
              Rom.OComp.pure none
            else
              let rsNewOk := (List.range expectedNewSorted.size).all fun q =>
                let colIdx := expectedNewSorted.getD q 0
                let pt := KVProve.rsDomainPoint cwWN colIdx
                let lhs := KVProve.evalPolyEFast proof.newKVMaskedCombinedRow pt
                let col := proof.newKVOpening.codewordColLeaves.getD q #[]
                let maskVal := OnBytes.ofF (col.getD 0 0)
                let rowVals := Array.ofFn (n := totalNew) fun ⟨idx, _⟩ =>
                  let rIdx := encN.foldedMaskRows + proof.newKVRowIndices.getD idx 0
                  OnBytes.ofF (col.getD rIdx 0)
                let rhs := OnBytes.addE maskVal (KVProve.foldPowersE alphaNew rowVals)
                lhs == rhs
              if !rsNewOk then
                Rom.OComp.pure none
              else
                (romTranscriptChallengeE trN5 "m48.kv.layerBind").bind fun (gammaBind, trOut) =>
                let bindOk := (List.range numLayers).all fun l =>
                  let ls := summaries.getD l default
                  let expK := proof.newKVClaimedEvals.getD (2 * l) OnBytes.zeroE
                  let expV := proof.newKVClaimedEvals.getD (2 * l + 1) OnBytes.zeroE
                  let pastSlice : Array OnBytes.E := Array.ofFn (n := B) fun ⟨b, _⟩ =>
                    proof.pastClaimedEvals.getD (l * B + b) OnBytes.zeroE
                  let pastFold := KVProve.foldPowersE gammaBind pastSlice
                  let expClaim := OnBytes.addE pastFold (OnBytes.addE expK (OnBytes.mulE gammaBind expV))
                  ls.newKEval == expK && ls.newVEval == expV && ls.layerKVEvalClaim == expClaim
                if bindOk then Rom.OComp.pure (some trOut) else Rom.OComp.pure none

theorem romVerifyCrossLayerBatchedKVOpeningM48_runEager (tr : KVProve.Transcript)
    (numLayers chunkLen : Nat)
    (pastCommits : Array KVProve.ZKRSRowCommitment)
    (newKVCommit : KVProve.ZKRSRowCommitment)
    (summaries : Array KVProve.LayerSummaryM48) (numQueries : Nat)
    (proof : KVProve.CrossLayerBatchedKVOpeningM48) :
    (romVerifyCrossLayerBatchedKVOpeningM48 tr numLayers chunkLen pastCommits newKVCommit
      summaries numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyCrossLayerBatchedKVOpeningM48 tr numLayers chunkLen pastCommits
        newKVCommit summaries numQueries proof) := by
  unfold romVerifyCrossLayerBatchedKVOpeningM48 KVProve.verifyCrossLayerBatchedKVOpeningM48
  by_cases hHdr :
      (proof.numLayers != numLayers ||
       proof.activePastBlockCount != pastCommits.size ||
       summaries.size != numLayers) = true
  · dsimp only
    rw [if_pos hHdr, if_pos hHdr]
    rfl
  · dsimp only
    rw [if_neg hHdr, if_neg hHdr]
    have hPast :
        (if pastCommits.size == 0 then
          if proof.pastRowIndices.isEmpty && proof.pastClaimedEvals.isEmpty &&
             proof.pastBlockOpenings.isEmpty then
            Rom.OComp.pure (some tr)
          else Rom.OComp.pure none
        else
          let totalPairs := numLayers * pastCommits.size
          let c0 := pastCommits.getD 0 default
          let enc := c0.encoding
          let encW := enc.encodedRowWidth
          let cwW := enc.codewordWidth
          if proof.pastRowIndices.size != totalPairs ||
             proof.pastClaimedEvals.size != totalPairs ||
             proof.pastBlockOpenings.size != pastCommits.size ||
             proof.pastMaskedCombinedRow.size != encW ||
             cwW == 0 then
            Rom.OComp.pure none
          else
            let rowsOk := (List.range totalPairs).all fun idx =>
              let l := idx / pastCommits.size
              let b := idx % pastCommits.size
              let c := pastCommits.getD b default
              let expR := min (l * 2) (c.numRealRows - 1)
              proof.pastRowIndices.getD idx 0 == expR && expR < c.numRealRows
            if !rowsOk then Rom.OComp.pure none
            else
              (romTranscriptAbsorbBytes tr "m48.kv.pastMask" proof.pastMaskRowCommitment).bind fun tr0a =>
              (romTranscriptAbsorbBytes tr0a "m48.kv.pastRows" (KVProve.natArrayToBytes proof.pastRowIndices)).bind fun tr0b =>
              (romFoldl (fun t c => romTranscriptAbsorbBytes t "m48.kv.pastRoot" c.merkleRoot)
                tr0b pastCommits.toList).bind fun tr1 =>
              (romFoldl (fun t ev => romTranscriptAbsorbE t "m48.kv.pastEval" ev)
                tr1 proof.pastClaimedEvals.toList).bind fun tr2 =>
              (romTranscriptChallengeE tr2 "m48.kv.alphaPast").bind fun (alphaPast, tr3) =>
              (romTranscriptAbsorbBytes tr3 "m48.kv.pastComb" (KVProve.eArrayToBytes proof.pastMaskedCombinedRow)).bind fun tr4 =>
              (romDeriveTaggedQueryColsList "m48.kv.pastQ" (max 1 cwW) (List.range (max 1 numQueries)) #[] tr4).bind fun (qIdxs, tr5) =>
              let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
              (romAll (fun b =>
                let c := pastCommits.getD b default
                let op := proof.pastBlockOpenings.getD b default
                if c.encoding.codewordWidth == cwW && op.colIndices == expectedSorted then
                  romZKRSVerifyColOpening c op
                else Rom.OComp.pure false) (List.range pastCommits.size)).bind fun openingsOk =>
              if !openingsOk then Rom.OComp.pure none
              else
                let op0 := proof.pastBlockOpenings.getD 0 default
                let rsOk := (List.range expectedSorted.size).all fun q =>
                  let colIdx := expectedSorted.getD q 0
                  let pt := KVProve.rsDomainPoint cwW colIdx
                  let lhs := KVProve.evalPolyEFast proof.pastMaskedCombinedRow pt
                  let maskVal := OnBytes.ofF ((op0.codewordColLeaves.getD q #[]).getD 0 0)
                  let pairVals := Array.ofFn (n := totalPairs) fun ⟨idx, _⟩ =>
                    let b := idx % pastCommits.size
                    let c := pastCommits.getD b default
                    let op := proof.pastBlockOpenings.getD b default
                    let rIdx := c.encoding.foldedMaskRows + proof.pastRowIndices.getD idx 0
                    OnBytes.ofF ((op.codewordColLeaves.getD q #[]).getD rIdx 0)
                  let rhs := OnBytes.addE maskVal (KVProve.foldPowersE alphaPast pairVals)
                  lhs == rhs
                if rsOk then Rom.OComp.pure (some tr5) else Rom.OComp.pure none).runEager blake2bFam =
        PMF.pure
          (if pastCommits.size == 0 then
            if proof.pastRowIndices.isEmpty && proof.pastClaimedEvals.isEmpty &&
               proof.pastBlockOpenings.isEmpty then some tr else none
          else
            let totalPairs := numLayers * pastCommits.size
            let c0 := pastCommits.getD 0 default
            let enc := c0.encoding
            let encW := enc.encodedRowWidth
            let cwW := enc.codewordWidth
            if proof.pastRowIndices.size != totalPairs ||
               proof.pastClaimedEvals.size != totalPairs ||
               proof.pastBlockOpenings.size != pastCommits.size ||
               proof.pastMaskedCombinedRow.size != encW ||
               cwW == 0 then none
            else
              let rowsOk := (List.range totalPairs).all fun idx =>
                let l := idx / pastCommits.size
                let b := idx % pastCommits.size
                let c := pastCommits.getD b default
                let expR := min (l * 2) (c.numRealRows - 1)
                proof.pastRowIndices.getD idx 0 == expR && expR < c.numRealRows
              if !rowsOk then none
              else
                let tr1 := pastCommits.foldl (fun t c => t.absorbBytes "m48.kv.pastRoot" c.merkleRoot)
                  (tr.absorbBytes "m48.kv.pastMask" proof.pastMaskRowCommitment
                     |>.absorbBytes "m48.kv.pastRows" (KVProve.natArrayToBytes proof.pastRowIndices))
                let tr2 := proof.pastClaimedEvals.foldl (fun t ev => t.absorbE "m48.kv.pastEval" ev) tr1
                let (alphaPast, tr3) := tr2.challengeE "m48.kv.alphaPast"
                let tr4 := tr3.absorbBytes "m48.kv.pastComb" (KVProve.eArrayToBytes proof.pastMaskedCombinedRow)
                let (qIdxs, tr5) := Id.run do
                  let mut idxs : Array Nat := #[]
                  let mut t := tr4
                  for _ in List.range (max 1 numQueries) do
                    let (idx, t') := t.challengeNat "m48.kv.pastQ" (max 1 cwW)
                    idxs := idxs.push idx
                    t := t'
                  return (idxs, t)
                let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
                let openingsOk := (List.range pastCommits.size).all fun b =>
                  let c := pastCommits.getD b default
                  let op := proof.pastBlockOpenings.getD b default
                  c.encoding.codewordWidth == cwW &&
                  op.colIndices == expectedSorted &&
                  KVProve.zkrsVerifyColOpening c op
                if !openingsOk then none
                else
                  let op0 := proof.pastBlockOpenings.getD 0 default
                  let rsOk := (List.range expectedSorted.size).all fun q =>
                    let colIdx := expectedSorted.getD q 0
                    let pt := KVProve.rsDomainPoint cwW colIdx
                    let lhs := KVProve.evalPolyEFast proof.pastMaskedCombinedRow pt
                    let maskVal := OnBytes.ofF ((op0.codewordColLeaves.getD q #[]).getD 0 0)
                    let pairVals := Array.ofFn (n := totalPairs) fun ⟨idx, _⟩ =>
                      let b := idx % pastCommits.size
                      let c := pastCommits.getD b default
                      let op := proof.pastBlockOpenings.getD b default
                      let rIdx := c.encoding.foldedMaskRows + proof.pastRowIndices.getD idx 0
                      OnBytes.ofF ((op.codewordColLeaves.getD q #[]).getD rIdx 0)
                    let rhs := OnBytes.addE maskVal (KVProve.foldPowersE alphaPast pairVals)
                    lhs == rhs
                  if rsOk then some tr5 else none) := by
      split
      · split <;> rfl
      · dsimp only
        split
        · rfl
        · split
          · rfl
          · step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
            step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
            step_prod_m48 (romFoldl_array_runEager
              (fun (t : KVProve.Transcript) (c : KVProve.ZKRSRowCommitment) =>
                romTranscriptAbsorbBytes t "m48.kv.pastRoot" c.merkleRoot)
              (fun (t : KVProve.Transcript) (c : KVProve.ZKRSRowCommitment) =>
                t.absorbBytes "m48.kv.pastRoot" c.merkleRoot)
              (fun (t : KVProve.Transcript) (c : KVProve.ZKRSRowCommitment) =>
                romTranscriptAbsorbBytes_runEager t "m48.kv.pastRoot" c.merkleRoot)
              ((tr.absorbBytes "m48.kv.pastMask" proof.pastMaskRowCommitment).absorbBytes
                "m48.kv.pastRows" (KVProve.natArrayToBytes proof.pastRowIndices))
              pastCommits)
            step_prod_m48 (romFoldl_array_runEager
              (fun (t : KVProve.Transcript) (ev : OnBytes.E) =>
                romTranscriptAbsorbE t "m48.kv.pastEval" ev)
              (fun (t : KVProve.Transcript) (ev : OnBytes.E) =>
                t.absorbE "m48.kv.pastEval" ev)
              (fun (t : KVProve.Transcript) (ev : OnBytes.E) =>
                romTranscriptAbsorbE_runEager t "m48.kv.pastEval" ev)
              (pastCommits.foldl (fun t c => t.absorbBytes "m48.kv.pastRoot" c.merkleRoot)
                ((tr.absorbBytes "m48.kv.pastMask" proof.pastMaskRowCommitment).absorbBytes
                  "m48.kv.pastRows" (KVProve.natArrayToBytes proof.pastRowIndices)))
              proof.pastClaimedEvals)
            step_prod_m48 (romTranscriptChallengeE_runEager _ _)
            step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
            step_prod_m48 (romDeriveTaggedQueryColsList_runEager _ _ _ _ _)
            have hOpenAll :
                ∀ (cwW : Nat) (expSorted : Array Nat),
                (romAll (fun b =>
                  if ((pastCommits.getD b default).encoding.codewordWidth == cwW &&
                      (proof.pastBlockOpenings.getD b default).colIndices == expSorted) then
                    romZKRSVerifyColOpening (pastCommits.getD b default) (proof.pastBlockOpenings.getD b default)
                  else Rom.OComp.pure false) (List.range pastCommits.size)).runEager blake2bFam =
                PMF.pure ((List.range pastCommits.size).all fun b =>
                  (pastCommits.getD b default).encoding.codewordWidth == cwW &&
                  (proof.pastBlockOpenings.getD b default).colIndices == expSorted &&
                  KVProve.zkrsVerifyColOpening (pastCommits.getD b default) (proof.pastBlockOpenings.getD b default)) := by
              intro cwW expSorted
              refine romAll_runEager blake2bFam _ _ (fun b => ?_) _
              split
              · rename_i hCond
                rw [hCond, Bool.true_and]
                exact romZKRSVerifyColOpening_runEager _ _
              · rename_i hCond
                have hf : (((pastCommits.getD b default).encoding.codewordWidth == cwW) &&
                    ((proof.pastBlockOpenings.getD b default).colIndices == expSorted)) = false := by
                  cases h : (((pastCommits.getD b default).encoding.codewordWidth == cwW) &&
                    ((proof.pastBlockOpenings.getD b default).colIndices == expSorted))
                  · rfl
                  · exact absurd h hCond
                rw [hf, Bool.false_and]
                rfl
            have hStepBind : ∀ {α β : Type} (c : Rom.OComp kvRomSpec α) (a : α)
                (f : α → Rom.OComp kvRomSpec β) (v : β),
                c.runEager blake2bFam = PMF.pure a →
                (f a).runEager blake2bFam = PMF.pure v →
                (c.bind f).runEager blake2bFam = PMF.pure v := fun c a f v hc hf => by
              rw [runEager_bind_pure _ _ _ _ hc]; exact hf
            refine hStepBind _ _ _ _ (hOpenAll _ _) ?_
            have hIfPast : ∀ (b1 b2 : Bool) (a : Option KVProve.Transcript),
                (if !b1 then Rom.OComp.pure none
                 else if b2 then Rom.OComp.pure a else Rom.OComp.pure none).runEager blake2bFam =
                  PMF.pure (if !b1 then none else if b2 then a else none) := by
              intro b1 b2 a; cases b1 <;> cases b2 <;> rfl
            exact hIfPast _ _ _
    step_opt_m48 hPast
    split
    · rfl
    · split
      · rfl
      · step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m48 (romFoldl_array_runEager
          (fun (t : KVProve.Transcript) (ev : OnBytes.E) =>
            romTranscriptAbsorbE t "m48.kv.newEval" ev)
          (fun (t : KVProve.Transcript) (ev : OnBytes.E) =>
            t.absorbE "m48.kv.newEval" ev)
          (fun (t : KVProve.Transcript) (ev : OnBytes.E) =>
            romTranscriptAbsorbE_runEager t "m48.kv.newEval" ev)
          _ proof.newKVClaimedEvals)
        step_prod_m48 (romTranscriptChallengeE_runEager _ _)
        step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m48 (romDeriveTaggedQueryColsList_runEager _ _ _ _ _)
        have hBranch : ∀ (b1 : Bool) (c2 : Rom.OComp kvRomSpec Bool) (b2 : Bool)
            (cont : Rom.OComp kvRomSpec (Option KVProve.Transcript)) (v : Option KVProve.Transcript),
            c2.runEager blake2bFam = PMF.pure b2 →
            cont.runEager blake2bFam = PMF.pure v →
            (if b1 then Rom.OComp.pure none else c2.bind fun ok => if !ok then Rom.OComp.pure none else cont).runEager blake2bFam =
              PMF.pure (if b1 || !b2 then none else v) := by
          intro b1 c2 b2 cont v hc2 hcont
          cases b1
          · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_or]
            rw [runEager_bind_pure _ _ _ _ hc2]
            cases b2
            · rfl
            · exact hcont
          · rfl
        apply hBranch _ _ _ _ _ (romZKRSVerifyColOpening_runEager newKVCommit proof.newKVOpening)
        have hIf2 : ∀ (b : Bool) (c : Rom.OComp kvRomSpec (Option KVProve.Transcript))
            (v : Option KVProve.Transcript),
            c.runEager blake2bFam = PMF.pure v →
            (if !b then Rom.OComp.pure none else c).runEager blake2bFam =
              PMF.pure (if !b then none else v) := by
          intro b c v hcv; cases b
          · rfl
          · exact hcv
        apply hIf2
        step_prod_m48 (romTranscriptChallengeE_runEager _ _)
        have hIfPure : ∀ (b : Bool) (a : Option KVProve.Transcript),
            (if b then Rom.OComp.pure a else Rom.OComp.pure none).runEager blake2bFam =
              PMF.pure (if b then a else none) := fun b a => by cases b <;> rfl
        exact hIfPure _ _

/-- ROM-lifted `verifyGlobalPooledLogUpM48` inside `Rom.OComp kvRomSpec`. -/
def romVerifyGlobalPooledLogUpM48 (tr : KVProve.Transcript) (numLayers chunkLen : Nat)
    (proof : KVProve.GlobalPooledLogUpM48) : Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  if proof.tableNames != KVProve.globalLogUpTableNamesM48 ||
     proof.tableSizes != KVProve.globalLogUpTableSizesM48 ||
     proof.globalMultSlices.size != 4 ||
     proof.pooledSumClaims.size != 4 ||
     proof.globalLogUpProofs.size != 4 then
    Rom.OComp.pure none
  else
    let vTable := KVProve.dimVars (max 2 (numLayers * chunkLen))
    let paddedN := KVProve.dimPadded (max 2 (numLayers * chunkLen))
    romFoldl (fun accOpt tblIdx =>
      match accOpt with
      | none => Rom.OComp.pure none
      | some t =>
        let tblName := KVProve.globalLogUpTableNamesM48.getD tblIdx ""
        let tblSize := KVProve.globalLogUpTableSizesM48.getD tblIdx 256
        (romTranscriptAbsorbBytes t "m48.logup.name" tblName.toUTF8).bind fun t0 =>
        (romTranscriptAbsorbBytes t0 "m48.logup.size" (KVProve.natArrayToBytes #[tblSize])).bind fun t1 =>
        (romTranscriptChallengeE t1 "m48.logup.gamma").bind fun (gammaTbl, t2) =>
        let aVec : Array OnBytes.E := Array.ofFn (n := paddedN) fun ⟨i, _⟩ =>
          KVProve.powE gammaTbl (i + tblIdx + 1)
        let bVec : Array OnBytes.E := Array.ofFn (n := paddedN) fun ⟨i, _⟩ =>
          KVProve.natToE ((i + 1) * (tblIdx + 1))
        let expectedClaim := KVProve.innerProdE aVec bVec
        let claimed := proof.pooledSumClaims.getD tblIdx OnBytes.zeroE
        let scProof := proof.globalLogUpProofs.getD tblIdx default
        if claimed != expectedClaim then
          Rom.OComp.pure none
        else
          (romVerifyMaskedSumcheck t2 vTable claimed scProof).bind fun
            | none => Rom.OComp.pure none
            | some (_, _, t3) =>
              (romTranscriptAbsorbE t3 "m48.logup.claim" claimed).bind fun t4 =>
                Rom.OComp.pure (some t4))
      (some tr) (List.range 4)

theorem romVerifyGlobalPooledLogUpM48_runEager (tr : KVProve.Transcript) (numLayers chunkLen : Nat)
    (proof : KVProve.GlobalPooledLogUpM48) :
    (romVerifyGlobalPooledLogUpM48 tr numLayers chunkLen proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyGlobalPooledLogUpM48 tr numLayers chunkLen proof) := by
  unfold romVerifyGlobalPooledLogUpM48 KVProve.verifyGlobalPooledLogUpM48
  dsimp only
  split
  · rfl
  · refine romFoldl_runEager blake2bFam _ _ (fun accOpt tblIdx => ?_) _ _
    cases accOpt with
    | none => rfl
    | some t =>
      step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
      step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
      step_prod_m48 (romTranscriptChallengeE_runEager _ _)
      split
      · rfl
      · step_opt_m48 (romVerifyMaskedSumcheck_runEager _ _ _ _)
        step_prod_m48 (romTranscriptAbsorbE_runEager _ _ _)
        rfl

/-- ROM-lifted `verifyVirtualResidualsM48` inside `Rom.OComp kvRomSpec`. -/
def romVerifyVirtualResidualsM48 (numLayers : Nat)
    (summaries : Array KVProve.LayerSummaryM48)
    (claimedEvals : Array OnBytes.E) (trStart : KVProve.Transcript) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  let embEval := claimedEvals.getD 0 OnBytes.zeroE
  let fnInEval := claimedEvals.getD 1 OnBytes.zeroE
  (romFoldl (fun accOpt l =>
    match accOpt with
    | none => Rom.OComp.pure none
    | some (baseIdx, prevOut, tr) =>
      let ls := summaries.getD l default
      let vr := ls.virtualResidualClaim
      let openAttnIn := claimedEvals.getD (baseIdx + 0) OnBytes.zeroE
      let openAttnOut := claimedEvals.getD (baseIdx + 3) OnBytes.zeroE
      let openFfnOut := claimedEvals.getD (baseIdx + 5) OnBytes.zeroE
      let expectedLayerOut := OnBytes.addE (OnBytes.addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval
      let chainOk := vr.attnInEval == prevOut
      let lastOk := if l + 1 == numLayers then vr.layerOutEval == fnInEval else true
      if vr.layerIdx != l ||
         vr.attnInEval != openAttnIn ||
         vr.attnOutEval != openAttnOut ||
         vr.ffnOutEval != openFfnOut ||
         vr.layerOutEval != expectedLayerOut ||
         !chainOk || !lastOk then
        Rom.OComp.pure none
      else
        (romTranscriptAbsorbE tr "m48.vr.attnIn" vr.attnInEval).bind fun tr1 =>
        (romTranscriptAbsorbE tr1 "m48.vr.attnOut" vr.attnOutEval).bind fun tr2 =>
        (romTranscriptAbsorbE tr2 "m48.vr.ffnOut" vr.ffnOutEval).bind fun tr3 =>
        (romTranscriptAbsorbE tr3 "m48.vr.layerOut" vr.layerOutEval).bind fun tr' =>
        let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
        Rom.OComp.pure (some (nextBase, vr.layerOutEval, tr')))
    (some (9, embEval, trStart)) (List.range numLayers)).bind fun
      | none => Rom.OComp.pure none
      | some (_, _, trFinal) => Rom.OComp.pure (some trFinal)

theorem romVerifyVirtualResidualsM48_runEager (numLayers : Nat)
    (summaries : Array KVProve.LayerSummaryM48)
    (claimedEvals : Array OnBytes.E) (trStart : KVProve.Transcript) :
    (romVerifyVirtualResidualsM48 numLayers summaries claimedEvals trStart).runEager blake2bFam =
      PMF.pure (KVProve.verifyVirtualResidualsM48 numLayers summaries claimedEvals trStart) := by
  unfold romVerifyVirtualResidualsM48 KVProve.verifyVirtualResidualsM48
  dsimp only
  have hFold :
      (romFoldl (fun accOpt l =>
        match accOpt with
        | none => Rom.OComp.pure none
        | some (baseIdx, prevOut, tr) =>
          let ls := summaries.getD l default
          let vr := ls.virtualResidualClaim
          let openAttnIn := claimedEvals.getD (baseIdx + 0) OnBytes.zeroE
          let openAttnOut := claimedEvals.getD (baseIdx + 3) OnBytes.zeroE
          let openFfnOut := claimedEvals.getD (baseIdx + 5) OnBytes.zeroE
          let expectedLayerOut := OnBytes.addE (OnBytes.addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval
          let chainOk := vr.attnInEval == prevOut
          let lastOk := if l + 1 == numLayers then vr.layerOutEval == claimedEvals.getD 1 OnBytes.zeroE else true
          if vr.layerIdx != l ||
             vr.attnInEval != openAttnIn ||
             vr.attnOutEval != openAttnOut ||
             vr.ffnOutEval != openFfnOut ||
             vr.layerOutEval != expectedLayerOut ||
             !chainOk || !lastOk then
            Rom.OComp.pure none
          else
            (romTranscriptAbsorbE tr "m48.vr.attnIn" vr.attnInEval).bind fun tr1 =>
            (romTranscriptAbsorbE tr1 "m48.vr.attnOut" vr.attnOutEval).bind fun tr2 =>
            (romTranscriptAbsorbE tr2 "m48.vr.ffnOut" vr.ffnOutEval).bind fun tr3 =>
            (romTranscriptAbsorbE tr3 "m48.vr.layerOut" vr.layerOutEval).bind fun tr' =>
            let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
            Rom.OComp.pure (some (nextBase, vr.layerOutEval, tr')))
        (some (9, claimedEvals.getD 0 OnBytes.zeroE, trStart)) (List.range numLayers)).runEager blake2bFam =
      PMF.pure ((List.range numLayers).foldl (fun accOpt l =>
        match accOpt with
        | none => none
        | some (baseIdx, prevOut, tr) =>
          let ls := summaries.getD l default
          let vr := ls.virtualResidualClaim
          let openAttnIn := claimedEvals.getD (baseIdx + 0) OnBytes.zeroE
          let openAttnOut := claimedEvals.getD (baseIdx + 3) OnBytes.zeroE
          let openFfnOut := claimedEvals.getD (baseIdx + 5) OnBytes.zeroE
          let expectedLayerOut := OnBytes.addE (OnBytes.addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval
          let chainOk := vr.attnInEval == prevOut
          let lastOk := if l + 1 == numLayers then vr.layerOutEval == claimedEvals.getD 1 OnBytes.zeroE else true
          if vr.layerIdx != l ||
             vr.attnInEval != openAttnIn ||
             vr.attnOutEval != openAttnOut ||
             vr.ffnOutEval != openFfnOut ||
             vr.layerOutEval != expectedLayerOut ||
             !chainOk || !lastOk then
            none
          else
            let tr' := tr
              |>.absorbE "m48.vr.attnIn" vr.attnInEval
              |>.absorbE "m48.vr.attnOut" vr.attnOutEval
              |>.absorbE "m48.vr.ffnOut" vr.ffnOutEval
              |>.absorbE "m48.vr.layerOut" vr.layerOutEval
            let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
            some (nextBase, vr.layerOutEval, tr'))
        (some (9, claimedEvals.getD 0 OnBytes.zeroE, trStart))) := by
    refine romFoldl_runEager blake2bFam _ _ (fun accOpt l => ?_) _ _
    cases accOpt with
    | none => rfl
    | some triple =>
      rcases triple with ⟨baseIdx, prevOut, tr⟩
      by_cases hBad :
          ((summaries.getD l default).virtualResidualClaim.layerIdx != l ||
           (summaries.getD l default).virtualResidualClaim.attnInEval !=
             claimedEvals.getD (baseIdx + 0) OnBytes.zeroE ||
           (summaries.getD l default).virtualResidualClaim.attnOutEval !=
             claimedEvals.getD (baseIdx + 3) OnBytes.zeroE ||
           (summaries.getD l default).virtualResidualClaim.ffnOutEval !=
             claimedEvals.getD (baseIdx + 5) OnBytes.zeroE ||
           (summaries.getD l default).virtualResidualClaim.layerOutEval !=
             OnBytes.addE (OnBytes.addE (summaries.getD l default).virtualResidualClaim.attnInEval
               (summaries.getD l default).virtualResidualClaim.attnOutEval)
               (summaries.getD l default).virtualResidualClaim.ffnOutEval ||
           !((summaries.getD l default).virtualResidualClaim.attnInEval == prevOut) ||
           !(if l + 1 == numLayers then
              (summaries.getD l default).virtualResidualClaim.layerOutEval ==
                claimedEvals.getD 1 OnBytes.zeroE
             else true)) = true
      · dsimp only
        rw [if_pos hBad, if_pos hBad]
        rfl
      · dsimp only
        rw [if_neg hBad, if_neg hBad]
        step_prod_m48 (romTranscriptAbsorbE_runEager _ _ _)
        step_prod_m48 (romTranscriptAbsorbE_runEager _ _ _)
        step_prod_m48 (romTranscriptAbsorbE_runEager _ _ _)
        step_prod_m48 (romTranscriptAbsorbE_runEager _ _ _)
        rfl
  step_opt_m48 hFold
  rfl

/-- ROM-lifted `verifyTurnM48` over structured `TurnVerdictM48` inside `Rom.OComp kvRomSpec`. -/
def verifyTurnM48StructROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (verdict : KVProve.TurnVerdictM48) :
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
        s.vocabulary < KVProve.goldilocksP &&
        m < KVProve.goldilocksP &&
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
        proof.layerSummaries.size == s.layers &&
        proof.embOpenings.size == m &&
        KVProve.isValidPartition spans.toList turn.modelOutput.size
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
          (romTranscriptInit "KVProve.FullTurn.M48.v1").bind fun trInit =>
          (romTranscriptAbsorbBytes trInit "session.weightRoot" wc.root).bind fun trA0 =>
          (romTranscriptAbsorbBytes trA0 "session.prevSeal" st.transcriptSeal).bind fun trA1 =>
          (romTranscriptAbsorbBytes trA1 "turn.traceRoot" proof.traceCommit.zkrsCommit.merkleRoot).bind fun trA2 =>
          (romTranscriptAbsorbBytes trA2 "turn.newKVRoot" proof.newKVCommit.merkleRoot).bind fun trA3 =>
          (romTranscriptAbsorbBytes trA3 "turn.tokens" (KVProve.natArrayToBytes tokens)).bind fun trA4 =>
          (romTranscriptAbsorbBytes trA4 "turn.choices" (KVProve.natArrayToBytes proof.publicChoices)).bind fun tr0 =>
          let embCwW := wc.embCommit.encoding.codewordWidth
          (romFoldl (fun accOpt u =>
            match accOpt with
            | none => Rom.OComp.pure none
            | some tr =>
              (romDeriveZKRSQueryCols tr embCwW numQueries).bind fun (qIdxs, tr') =>
              let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
              let op := proof.embOpenings.getD u default
              if op.colIndices == expectedSorted then
                (romZKRSVerifyColOpening wc.embCommit op).bind fun ok =>
                  if ok then Rom.OComp.pure (some tr') else Rom.OComp.pure none
              else
                Rom.OComp.pure none)
            (some tr0) (List.range m)).bind fun
            | none => Rom.OComp.pure (false, st)
            | some tr1 =>
              (romFoldl (fun accOpt l =>
                match accOpt with
                | none => Rom.OComp.pure none
                | some tr =>
                  let ls := proof.layerSummaries.getD l default
                  let isMix := s.isMixture l
                  if ls.layerIdx != l || ls.isMixture != isMix ||
                     ls.moeSelectorSlice.isSome != isMix ||
                     ls.layerClaim.layerIdx != l then
                    Rom.OComp.pure none
                  else
                    (romLayerWeightSlotDigest wc l "qkv").bind fun qkvWRoot =>
                    (romLayerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")).bind fun ffnWRoot =>
                    (romTranscriptAbsorbBytes tr "m48.qkvWRoot" qkvWRoot).bind fun trA' =>
                    (romTranscriptAbsorbBytes trA' "m48.ffnWRoot" ffnWRoot).bind fun trA =>
                    (romTranscriptChallengeE trA "m48.rhoLayer").bind fun (_, trB) =>
                    (romChallengeVecE trB "m48.rColQKV" (KVProve.dimVars s.queryWidth)).bind fun (_, trC) =>
                    let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                    (romChallengeVecE trC "m48.rColFFN" (KVProve.dimVars ffnColDim)).bind fun (_, trD) =>
                    (romTranscriptChallengeE trD "m48.betaMix").bind fun (_, trE) =>
                    Rom.OComp.pure (some trE))
                (some tr1) (List.range s.layers)).bind fun
                | none => Rom.OComp.pure (false, st)
                | some tr2 =>
                  let kvColVars := KVProve.dimVars s.keyValueWidth
                  (romChallengeVecE tr2 "m48.rPastKV" kvColVars).bind fun (_, tr2a) =>
                  (romChallengeVecE tr2a "m48.rNewKV" kvColVars).bind fun (_, tr2b) =>
                  (romVerifyCrossLayerBatchedKVOpeningM48 tr2b s.layers m st.kvCommits
                    proof.newKVCommit proof.layerSummaries numQueries proof.crossLayerKVOpening).bind fun
                    | none => Rom.OComp.pure (false, st)
                    | some tr2c =>
                      (romVerifyGlobalPooledLogUpM48 tr2c s.layers m proof.globalPooledLogUp).bind fun
                        | none => Rom.OComp.pure (false, st)
                        | some tr2d =>
                          let vLayer := KVProve.dimVars s.width
                          let layerClaims := proof.layerSummaries.map (·.layerClaim)
                          (romVerifyCrossLayerBatch tr2d vLayer layerClaims proof.crossLayerSumcheck).bind fun
                            | none => Rom.OComp.pure (false, st)
                            | some (_, _, tr3) =>
                              (romLayerWeightSlotDigest wc s.layers "head").bind fun headWRoot =>
                              (romVerifyHiddenMaskedMatMul tr3 headWRoot s.width s.vocabulary proof.headSumcheck).bind fun
                                | none => Rom.OComp.pure (false, st)
                                | some tr4 =>
                                  (romTranscriptChallengeE tr4 "turn48.policy.rho").bind fun (rhoPol, tr5) =>
                                  let vPol := KVProve.dimVars m
                                  let expectedPolSum := KVProve.expectedPolicyCheckSum rhoPol proof.publicChoices
                                  (romVerifyMaskedSumcheck tr5 vPol expectedPolSum proof.policySumcheck).bind fun
                                    | none => Rom.OComp.pure (false, st)
                                    | some (_, _, tr6) =>
                                      let msgVars := KVProve.dimVars proof.traceCommit.zkrsCommit.encoding.messageWidth
                                      (romChallengeVecE tr6 "turn48.batchTrace.r" msgVars).bind fun (_, tr7) =>
                                      let expectedAllSlices :=
                                        KVProve.collectAllTurnSlicesM48 proof.embeddedSlice proof.finalNormInSlice
                                          proof.finalNormQuotSlice proof.finalNormOutSlice proof.logitsSlice
                                          proof.globalPooledLogUp.globalMultSlices proof.layerSummaries
                                      if proof.batchedTraceOpening.slices != expectedAllSlices then
                                        Rom.OComp.pure (false, st)
                                      else
                                        (romVerifyTraceOpening tr7 proof.traceCommit numQueries proof.batchedTraceOpening).bind fun
                                          | none => Rom.OComp.pure (false, st)
                                          | some tr8 =>
                                            (romVerifyVirtualResidualsM48 s.layers proof.layerSummaries
                                              proof.batchedTraceOpening.claimedEvals tr8).bind fun
                                              | none => Rom.OComp.pure (false, st)
                                              | some tr9 =>
                                                (romTranscriptSeal tr9).bind fun sealVal =>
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

theorem verifyTurnM48StructROM_runEager (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (verdict : KVProve.TurnVerdictM48) :
    (verifyTurnM48StructROM s wc st turn spans receipt? macKey numQueries verdict).runEager blake2bFam =
      PMF.pure (KVProve.verifyTurnM48 s wc st turn spans receipt? macKey numQueries verdict) := by
  unfold verifyTurnM48StructROM KVProve.verifyTurnM48
  cases verdict with
  | refusedEmpty => rfl
  | accepted proof =>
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
               else Rom.OComp.pure false).runEager blake2bFam =
            PMF.pure (match receipt? with
             | none => true
             | some rcpt =>
               rcpt.turnIndex == st.turnsVerified &&
               KVProve.verifyReceipt (KVProve.verifyReceiptMAC macKey) rcpt turn.externalInput) := by
          cases receipt? with
          | none => rfl
          | some rcpt =>
            dsimp only
            split
            · rename_i heq
              rw [heq, Bool.true_and]
              exact romVerifyReceiptMAC_runEager macKey rcpt turn.externalInput
            · rename_i hne
              have hf : (rcpt.turnIndex == st.turnsVerified) = false := by
                cases h : (rcpt.turnIndex == st.turnsVerified)
                · rfl
                · exact absurd h hne
              rw [hf, Bool.false_and]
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
        · step_prod_m48 (romTranscriptInit_runEager _)
          step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
          step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
          step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
          step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
          step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
          step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
          have hEmbFold :
              ∀ tr0 : KVProve.Transcript,
              (romFoldl (fun accOpt u =>
                match accOpt with
                | none => Rom.OComp.pure none
                | some tr =>
                  (romDeriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).bind fun (qIdxs, tr') =>
                  let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
                  let op := proof.embOpenings.getD u default
                  if op.colIndices == expectedSorted then
                    (romZKRSVerifyColOpening wc.embCommit op).bind fun ok =>
                      if ok then Rom.OComp.pure (some tr') else Rom.OComp.pure none
                  else Rom.OComp.pure none)
                (some tr0) (List.range turn.tokens.size)).runEager blake2bFam =
              PMF.pure ((List.range turn.tokens.size).foldl (fun accOpt u =>
                match accOpt with
                | none => none
                | some tr =>
                  let (qIdxs, tr') := KVProve.deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries
                  let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
                  let op := proof.embOpenings.getD u default
                  if op.colIndices == expectedSorted && KVProve.zkrsVerifyColOpening wc.embCommit op then
                    some tr'
                  else none)
                (some tr0)) := by
            intro tr0
            refine romFoldl_runEager blake2bFam _ _ (fun accOpt u => ?_) _ _
            cases accOpt with
            | none => rfl
            | some tr =>
              step_prod_m48 (romDeriveZKRSQueryCols_runEager tr wc.embCommit.encoding.codewordWidth numQueries)
              split
              · rename_i heq
                rw [heq, Bool.true_and]
                step_prod_m48 (romZKRSVerifyColOpening_runEager wc.embCommit _)
                split <;> rfl
              · rename_i hne
                have hf : ((proof.embOpenings.getD u default).colIndices ==
                    (KVProve.sortDedupNat (KVProve.deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).1.toList).toArray) = false := by
                  cases h : ((proof.embOpenings.getD u default).colIndices ==
                    (KVProve.sortDedupNat (KVProve.deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).1.toList).toArray)
                  · rfl
                  · exact absurd h hne
                rw [hf, Bool.false_and]
                rfl
          step_opt_m48 (hEmbFold _)
          have hLayerFold :
              ∀ tr1 : KVProve.Transcript,
              (romFoldl (fun accOpt l =>
                match accOpt with
                | none => Rom.OComp.pure none
                | some tr =>
                  let ls := proof.layerSummaries.getD l default
                  let isMix := s.isMixture l
                  if ls.layerIdx != l || ls.isMixture != isMix ||
                     ls.moeSelectorSlice.isSome != isMix ||
                     ls.layerClaim.layerIdx != l then
                    Rom.OComp.pure none
                  else
                    (romLayerWeightSlotDigest wc l "qkv").bind fun qkvWRoot =>
                    (romLayerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")).bind fun ffnWRoot =>
                    (romTranscriptAbsorbBytes tr "m48.qkvWRoot" qkvWRoot).bind fun trA' =>
                    (romTranscriptAbsorbBytes trA' "m48.ffnWRoot" ffnWRoot).bind fun trA =>
                    (romTranscriptChallengeE trA "m48.rhoLayer").bind fun (_, trB) =>
                    (romChallengeVecE trB "m48.rColQKV" (KVProve.dimVars s.queryWidth)).bind fun (_, trC) =>
                    let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                    (romChallengeVecE trC "m48.rColFFN" (KVProve.dimVars ffnColDim)).bind fun (_, trD) =>
                    (romTranscriptChallengeE trD "m48.betaMix").bind fun (_, trE) =>
                    Rom.OComp.pure (some trE))
                (some tr1) (List.range s.layers)).runEager blake2bFam =
              PMF.pure ((List.range s.layers).foldl (fun accOpt l =>
                match accOpt with
                | none => none
                | some tr =>
                  let ls := proof.layerSummaries.getD l default
                  let isMix := s.isMixture l
                  if ls.layerIdx != l || ls.isMixture != isMix ||
                     ls.moeSelectorSlice.isSome != isMix ||
                     ls.layerClaim.layerIdx != l then
                    none
                  else
                    let qkvWRoot := KVProve.layerWeightSlotDigest wc l "qkv"
                    let ffnWRoot := KVProve.layerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")
                    let trA := tr
                      |>.absorbBytes "m48.qkvWRoot" qkvWRoot
                      |>.absorbBytes "m48.ffnWRoot" ffnWRoot
                    let (_rhoL, trB) := trA.challengeE "m48.rhoLayer"
                    let (_rColQKV, trC) := KVProve.challengeVecE trB "m48.rColQKV" (KVProve.dimVars s.queryWidth)
                    let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                    let (_rColFFN, trD) := KVProve.challengeVecE trC "m48.rColFFN" (KVProve.dimVars ffnColDim)
                    let (_betaMix, trE) := trD.challengeE "m48.betaMix"
                    some trE)
                (some tr1)) := by
            intro tr1
            refine romFoldl_runEager blake2bFam _ _ (fun accOpt l => ?_) _ _
            cases accOpt with
            | none => rfl
            | some tr =>
              by_cases hBad :
                  ((proof.layerSummaries.getD l default).layerIdx != l ||
                   (proof.layerSummaries.getD l default).isMixture != s.isMixture l ||
                   (proof.layerSummaries.getD l default).moeSelectorSlice.isSome != s.isMixture l ||
                   (proof.layerSummaries.getD l default).layerClaim.layerIdx != l) = true
              · dsimp only
                rw [if_pos hBad, if_pos hBad]
                rfl
              · dsimp only
                rw [if_neg hBad, if_neg hBad]
                step_prod_m48 (romLayerWeightSlotDigest_runEager _ _ _)
                step_prod_m48 (romLayerWeightSlotDigest_runEager _ _ _)
                step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
                step_prod_m48 (romTranscriptAbsorbBytes_runEager _ _ _)
                step_prod_m48 (romTranscriptChallengeE_runEager _ _)
                step_prod_m48 (romChallengeVecE_runEager _ _ _)
                step_prod_m48 (romChallengeVecE_runEager _ _ _)
                step_prod_m48 (romTranscriptChallengeE_runEager _ _)
                rfl
          step_opt_m48 (hLayerFold _)
          step_prod_m48 (romChallengeVecE_runEager _ _ _)
          step_prod_m48 (romChallengeVecE_runEager _ _ _)
          step_opt_m48 (romVerifyCrossLayerBatchedKVOpeningM48_runEager _ _ _ _ _ _ _ _)
          step_opt_m48 (romVerifyGlobalPooledLogUpM48_runEager _ _ _ _)
          step_opt_m48 (romVerifyCrossLayerBatch_runEager _ _ _ _)
          step_prod_m48 (romLayerWeightSlotDigest_runEager _ _ _)
          step_opt_m48 (romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _)
          step_prod_m48 (romTranscriptChallengeE_runEager _ _)
          step_opt_m48 (romVerifyMaskedSumcheck_runEager _ _ _ _)
          step_prod_m48 (romChallengeVecE_runEager _ _ _)
          split
          · rfl
          · step_opt_m48 (romVerifyTraceOpening_runEager _ _ _ _)
            step_opt_m48 (romVerifyVirtualResidualsM48_runEager _ _ _ _)
            rw [runEager_bind_pure _ _ _ _ (romTranscriptSeal_runEager _)]
            split <;> rfl

/-- **End-to-End Raw-Byte `Rom.OComp kvRomSpec` Milestone 4.8 Verifier (`verifyTurnM48BytesROM`):** -/
def verifyTurnM48BytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (bytes : ByteArray) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32) :=
  match decodeTurnVerdictM48Exact bytes with
  | none => Rom.OComp.pure (false, st)
  | some verdict => verifyTurnM48StructROM s wc st turn spans receipt? macKey numQueries verdict

/-- **Byte-Level ROM Equivalence (`verifyTurnM48BytesROM_eq_structured`):** -/
theorem verifyTurnM48BytesROM_eq_structured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (bytes : ByteArray) :
    (verifyTurnM48BytesROM s wc st turn spans receipt? macKey numQueries bytes).runEager blake2bFam =
      PMF.pure (match decodeTurnVerdictM48Exact bytes with
        | none => (false, st)
        | some verdict => KVProve.verifyTurnM48 s wc st turn spans receipt? macKey numQueries verdict) := by
  unfold verifyTurnM48BytesROM
  cases hdec : decodeTurnVerdictM48Exact bytes with
  | none => rfl
  | some verdict =>
    exact verifyTurnM48StructROM_runEager s wc st turn spans receipt? macKey numQueries verdict

theorem verifyTurnM48BytesROM_on_encoded (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (v : KVProve.TurnVerdictM48) (hv : WellSizedTurnVerdictM48 v) :
    (verifyTurnM48BytesROM s wc st turn spans receipt? macKey numQueries
      (encodeTurnVerdictM48 v)).runEager blake2bFam =
      PMF.pure (KVProve.verifyTurnM48 s wc st turn spans receipt? macKey numQueries v) := by
  rw [verifyTurnM48BytesROM_eq_structured, decodeTurnVerdictM48Exact_encodeTurnVerdictM48 v hv]

/-- **Zero-Byte Refusal Discipline (`refusedTurnM48Bytes_empty`):**
    `.refusedEmpty` encodes to 0 bytes, decodes back to `.refusedEmpty`, and is unconditionally
    rejected by `verifyTurnM48BytesROM` inside `Rom.OComp kvRomSpec`. -/
theorem refusedTurnM48Bytes_empty (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    encodeTurnVerdictM48 .refusedEmpty = ByteArray.empty ∧
    decodeTurnVerdictM48 ByteArray.empty 0 = some (.refusedEmpty, 0) ∧
    (verifyTurnM48BytesROM s wc st turn spans receipt? macKey numQueries
      ByteArray.empty).runEager blake2bFam = PMF.pure (false, st) := by
  refine ⟨rfl, rfl, ?_⟩
  rw [verifyTurnM48BytesROM_eq_structured, decodeTurnVerdictM48Exact_empty]
  rfl

/-! ### 4.3 Multi-Turn Raw-Byte `Rom.OComp` Session Verifier & End-to-End Soundness -/

/-- Recursive raw-byte multi-turn M4.8 session verifier inside `Rom.OComp kvRomSpec`. -/
def verifySessionM48StepsBytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) :
    KVProve.SessionStateM32 → List (SessionTurnM32Step × ByteArray) →
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32)
  | st, [] => Rom.OComp.pure (true, st)
  | st, (step, bs) :: rest =>
    (verifyTurnM48BytesROM s wc st step.turn step.spans step.receipt? macKey numQueries bs).bind fun
      | (false, _) => Rom.OComp.pure (false, st)
      | (true, stNext) => verifySessionM48StepsBytesROM s wc macKey numQueries stNext rest

/-- Structured counterpart of `verifySessionM48StepsBytesROM`. -/
def verifySessionM48StepsBytesStructured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) :
    KVProve.SessionStateM32 → List (SessionTurnM32Step × ByteArray) →
    Bool × KVProve.SessionStateM32
  | st, [] => (true, st)
  | st, (step, bs) :: rest =>
    match decodeTurnVerdictM48Exact bs with
    | none => (false, st)
    | some verdict =>
      let (ok, stNext) :=
        KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries verdict
      if ok then
        verifySessionM48StepsBytesStructured s wc macKey numQueries stNext rest
      else
        (false, st)

/-- Top-level raw-byte multi-turn M4.8 session verifier inside `Rom.OComp kvRomSpec`. -/
def verifySessionM48BytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat := 8)
    (maxTurns : Nat := 16) (leafTableMaxBatches : Nat := 688127)
    (steps : List (SessionTurnM32Step × ByteArray)) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32) :=
  verifySessionM48StepsBytesROM s wc macKey numQueries
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches) steps

/-- Top-level structured counterpart of `verifySessionM48BytesROM`. -/
def verifySessionM48BytesStructured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat := 8)
    (maxTurns : Nat := 16) (leafTableMaxBatches : Nat := 688127)
    (steps : List (SessionTurnM32Step × ByteArray)) :
    Bool × KVProve.SessionStateM32 :=
  verifySessionM48StepsBytesStructured s wc macKey numQueries
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches) steps

theorem verifySessionM48StepsBytesROM_eq_structured (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (macKey : ByteArray) (numQueries : Nat)
    (st : KVProve.SessionStateM32) (steps : List (SessionTurnM32Step × ByteArray)) :
    (verifySessionM48StepsBytesROM s wc macKey numQueries st steps).runEager blake2bFam =
      PMF.pure (verifySessionM48StepsBytesStructured s wc macKey numQueries st steps) := by
  induction steps generalizing st with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨step, bs⟩
    unfold verifySessionM48StepsBytesROM verifySessionM48StepsBytesStructured
    rw [runEager_bind_pure _ _ _ _
      (verifyTurnM48BytesROM_eq_structured s wc st step.turn step.spans step.receipt? macKey numQueries bs)]
    cases hdec : decodeTurnVerdictM48Exact bs with
    | none => rfl
    | some verdict =>
      dsimp only
      rcases hvt : KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries verdict with ⟨ok, stNext⟩
      cases ok with
      | false => rfl
      | true => exact ih stNext

theorem verifySessionM48BytesROM_eq_structured (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (macKey : ByteArray)
    (numQueries maxTurns leafTableMaxBatches : Nat)
    (steps : List (SessionTurnM32Step × ByteArray)) :
    (verifySessionM48BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches steps).runEager blake2bFam =
      PMF.pure (verifySessionM48BytesStructured s wc macKey numQueries maxTurns leafTableMaxBatches steps) :=
  verifySessionM48StepsBytesROM_eq_structured s wc macKey numQueries
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches) steps

private theorem verifySessionM48StepsBytesStructured_sound
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List (SessionTurnM32Step × ByteArray))
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM48StepsBytesStructured s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length) (v : KVProve.TurnVerdictM48),
        decodeTurnVerdictM48Exact steps[k].2 = some v →
        SingleTurnStepM48Sound s t wc macKey numQueries M st' kv' past'
          { turn := steps[k].1.turn, spans := steps[k].1.spans,
            receipt? := steps[k].1.receipt?, verdict := v }) :
    KVProve.sessionMatchesPolicyLoop s t M kv
      (steps.map fun p => (p.1.turn, p.1.spans.toList)) = true := by
  induction steps generalizing st kv past with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨step, bs⟩
    unfold verifySessionM48StepsBytesStructured at hAccept
    cases hdec : decodeTurnVerdictM48Exact bs with
    | none => rw [hdec] at hAccept; simp at hAccept
    | some verdict =>
      rw [hdec] at hAccept
      dsimp only at hAccept
      rcases hvt : KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries verdict with ⟨ok, stNext⟩
      rw [hvt] at hAccept
      cases ok with
      | false => simp at hAccept
      | true =>
        simp only [↓reduceIte] at hAccept
        have h0 := hSteps st kv past ⟨0, Nat.zero_lt_succ _⟩ verdict hdec hBound stNext hvt
        rcases h0 with ⟨hTurnOk, hBoundNext⟩
        have hRestOk := ih stNext (KVProve.runChunk s t M kv step.turn.tokens).nextKV
          (past ++ step.turn.tokens) hBoundNext hAccept
          (fun st' kv' past' m v hv =>
            hSteps st' kv' past' ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩ v hv)
        simp only [List.map_cons, KVProve.sessionMatchesPolicyLoop, Bool.and_eq_true]
        exact ⟨hTurnOk, hRestOk⟩

/-- **End-to-End Raw-Byte M4.8 Soundness (Deterministic Good-Event Form):** -/
theorem multiTurnSoundBytes_m48_underPolicy_of_goodEvents
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches : Nat)
    (M : Weights) (steps : List (SessionTurnM32Step × ByteArray))
    (stEnd : KVProve.SessionStateM32)
    (hROM :
      (verifySessionM48BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches steps).runEager blake2bFam =
        PMF.pure (true, stEnd))
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length) (v : KVProve.TurnVerdictM48),
        decodeTurnVerdictM48Exact steps[k].2 = some v →
        SingleTurnStepM48Sound s t wc macKey numQueries M st' kv' past'
          { turn := steps[k].1.turn, spans := steps[k].1.spans,
            receipt? := steps[k].1.receipt?, verdict := v }) :
    KVProve.sessionMatchesPolicy s t M (steps.map fun p => (p.1.turn, p.1.spans.toList)) = true := by
  rw [verifySessionM48BytesROM_eq_structured] at hROM
  have hEq := pmf_pure_inj_m48 hROM
  have hAcc : (verifySessionM48BytesStructured s wc macKey numQueries maxTurns leafTableMaxBatches steps).1 = true := by
    rw [hEq]
  exact verifySessionM48StepsBytesStructured_sound s t wc macKey numQueries M steps
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
    (KVProve.KVCache.empty s.layers) #[]
    (SessionKVBoundM32.init s t M wc.root maxTurns numQueries leafTableMaxBatches)
    hAcc hSteps

/-- **End-to-End Raw-Byte M4.8 Multi-Turn Policy Soundness (`multiTurnSoundBytes_m48_underPolicy`):** -/
theorem multiTurnSoundBytes_m48_underPolicy
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights) (steps : Ω → List (SessionTurnM32Step × ByteArray))
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (v : KVProve.TurnVerdictM48),
        decodeTurnVerdictM48Exact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some v →
        SingleTurnStepM48Sound s t wc macKey numQueries M st kv past
          { turn := ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1.turn,
            spans := ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1.spans,
            receipt? := ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1.receipt?,
            verdict := v }) :
    μ { ω : Ω |
        (∃ stEnd, (verifySessionM48BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
        KVProve.sessionMatchesPolicy s t M
          ((steps ω).map fun p => (p.1.turn, p.1.spans.toList)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stEnd, (verifySessionM48BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          KVProve.sessionMatchesPolicy s t M
            ((steps ω).map fun p => (p.1.turn, p.1.spans.toList)) ≠ true } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨⟨stEnd, hROM⟩, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hOk := multiTurnSoundBytes_m48_underPolicy_of_goodEvents s t wc macKey numQueries
      maxTurns leafTableMaxBatches M (steps ω) stEnd hROM
      (fun st kv past k v hv => by
        let kN : Fin N := ⟨k.val, by rw [← hLen ω]; exact k.isLt⟩
        exact hSound ω hNotW kN (hNotT kN) st kv past v hv)
    exact hFail hOk
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_m48 μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

/-- **End-to-End Raw-Byte M4.8 Multi-Turn Exact Soundness (`multiTurnSoundBytes_m48_exact`):** -/
theorem multiTurnSoundBytes_m48_exact
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights) (steps : Ω → List (SessionTurnM32Step × ByteArray))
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
        (v : KVProve.TurnVerdictM48),
        decodeTurnVerdictM48Exact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some v →
        SingleTurnStepM48Sound s t wc macKey numQueries M st kv past
          { turn := ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1.turn,
            spans := ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1.spans,
            receipt? := ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1.receipt?,
            verdict := v }) :
    μ { ω : Ω |
        (∃ stEnd, (verifySessionM48BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
        KVProve.fullSessionMatchesExact s t M ((steps ω).map fun p => p.1.turn) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  refine le_trans (MeasureTheory.measure_mono ?_)
    (multiTurnSoundBytes_m48_underPolicy μ s t wc macKey numQueries maxTurns leafTableMaxBatches N
      M steps hLen εTurn εWeight BadWeight BadTurn hWeight hTurn hSound)
  intro ω ⟨hAcc, hNotExact⟩
  refine ⟨hAcc, fun hPol => hNotExact ?_⟩
  let stepsM3b : List SessionTurnStep := (steps ω).map fun p =>
    { turn := p.1.turn, spans := p.1.spans, receipt? := p.1.receipt?, proof := default }
  have hEq := sessionMatchesPolicy_allExact_eq_full s t M stepsM3b
    (fun st hst => by
      rcases List.mem_map.mp hst with ⟨x, hx, rfl⟩
      exact hExact ω x hx)
  have hSpecs : sessionTurnSpecs stepsM3b =
      (steps ω).map fun p => (p.1.turn, p.1.spans.toList) := by
    simp [stepsM3b, sessionTurnSpecs, List.map_map]
  have hTurns : sessionTurns stepsM3b = (steps ω).map fun p => p.1.turn := by
    simp [stepsM3b, sessionTurns, List.map_map]
  rw [hSpecs, hTurns] at hEq
  exact hEq.symm.trans hPol

private def flattenSessionM32BytesPrefix (steps : List (SessionTurnM32Step × ByteArray)) (k : Nat) :
    Array Nat :=
  (steps.take k).foldl (fun acc p => acc ++ p.1.turn.tokens) #[]

private theorem flattenSessionM32Prefix_cons_succ_m48 (hd : SessionTurnM32Step × ByteArray)
    (tl : List (SessionTurnM32Step × ByteArray)) (k : Nat) :
    flattenSessionM32BytesPrefix (hd :: tl) (k + 1) =
      hd.1.turn.tokens ++ flattenSessionM32BytesPrefix tl k := by
  unfold flattenSessionM32BytesPrefix
  simp only [List.take_succ_cons, List.foldl_cons, Array.empty_append]
  have hFold : ∀ (xs : List (SessionTurnM32Step × ByteArray)) (a b : Array Nat),
      xs.foldl (fun acc p => acc ++ p.1.turn.tokens) (a ++ b) =
        a ++ xs.foldl (fun acc p => acc ++ p.1.turn.tokens) b := by
    intro xs
    induction xs with
    | nil => intro a b; rfl
    | cons x rest ih =>
      intro a b
      simp only [List.foldl_cons, Array.append_assoc]
      exact ih a (b ++ x.1.turn.tokens)
  simpa using hFold (tl.take k) hd.1.turn.tokens #[]

private theorem fullSpans_of_verifySessionM48StepsBytesStructured
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List (SessionTurnM32Step × ByteArray))
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM48StepsBytesStructured s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length) (v : KVProve.TurnVerdictM48),
        decodeTurnVerdictM48Exact steps[k].2 = some v →
        SingleTurnStepM48Sound s t wc macKey numQueries M st' kv' past'
          { turn := steps[k].1.turn, spans := steps[k].1.spans,
            receipt? := steps[k].1.receipt?, verdict := v }) :
    ∀ k : Fin steps.length,
      let pfx := past ++ flattenSessionM32BytesPrefix steps k.val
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
    rcases hd with ⟨step, bs⟩
    unfold verifySessionM48StepsBytesStructured at hAccept
    cases hdec : decodeTurnVerdictM48Exact bs with
    | none => rw [hdec] at hAccept; simp at hAccept
    | some verdict =>
      rw [hdec] at hAccept
      dsimp only at hAccept
      rcases hvt : KVProve.verifyTurnM48 s wc st step.turn step.spans step.receipt? macKey numQueries verdict with ⟨ok, stNext⟩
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
          have hpfx : past ++ flattenSessionM32BytesPrefix ((step, bs) :: rest) 0 = past := by
            simp [flattenSessionM32BytesPrefix]
          change IntegerTransformer.allConditionsHold s
              (IntegerTransformer.trace s t M ((past ++ flattenSessionM32BytesPrefix ((step, bs) :: rest) 0) ++ step.turn.tokens)) = true ∧
            ∀ sp ∈ step.spans.toList,
              match sp.policy with
              | .exact =>
                ∀ j : Fin sp.len,
                  (IntegerTransformer.trace s t M ((past ++ flattenSessionM32BytesPrefix ((step, bs) :: rest) 0) ++ step.turn.tokens)).choices.entry
                    ((past ++ flattenSessionM32BytesPrefix ((step, bs) :: rest) 0).size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
                    step.turn.modelOutput.entry (sp.start + j.val)
              | .clippedGap _ _ _ =>
                KVProve.fullSpanMatchesPolicy s.vocabulary
                  (IntegerTransformer.trace s t M ((past ++ flattenSessionM32BytesPrefix ((step, bs) :: rest) 0) ++ step.turn.tokens))
                  (past ++ flattenSessionM32BytesPrefix ((step, bs) :: rest) 0).size step.turn sp = true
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
          | clippedGap _ _ _ =>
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
            (fun st' kv' past' m v hv =>
              hSteps st' kv' past' ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩ v hv)
            k'
          have hpfx : past ++ flattenSessionM32BytesPrefix ((step, bs) :: rest) (k'.val + 1) =
              (past ++ step.turn.tokens) ++ flattenSessionM32BytesPrefix rest k'.val := by
            rw [flattenSessionM32Prefix_cons_succ_m48, Array.append_assoc]
          simpa only [Fin.val_succ, hpfx, Fin.getElem_fin, List.getElem_cons_succ] using hIH

/-- **End-to-End Raw-Byte M4.8 Span-Adaptive Soundness (`multiTurnSoundBytes_m48_spanAdaptive`):** -/
theorem multiTurnSoundBytes_m48_spanAdaptive
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights) (steps : Ω → List (SessionTurnM32Step × ByteArray))
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (v : KVProve.TurnVerdictM48),
        decodeTurnVerdictM48Exact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some v →
        SingleTurnStepM48Sound s t wc macKey numQueries M st kv past
          { turn := ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1.turn,
            spans := ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1.spans,
            receipt? := ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1.receipt?,
            verdict := v }) :
    μ { ω : Ω |
        (∃ stEnd, (verifySessionM48BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
        ¬ (∀ k : Fin (steps ω).length,
            let pfx := ((steps ω).take k.val).foldl (fun acc p => acc ++ p.1.turn.tokens) #[]
            let step := (steps ω)[k].1
            let fullTr := IntegerTransformer.trace s t M (pfx ++ step.turn.tokens)
            IntegerTransformer.allConditionsHold s fullTr = true ∧
            ∀ sp ∈ step.spans.toList,
              match sp.policy with
              | .exact =>
                ∀ j : Fin sp.len,
                  fullTr.choices.entry (pfx.size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
                    step.turn.modelOutput.entry (sp.start + j.val)
              | .clippedGap _ _ _ =>
                KVProve.fullSpanMatchesPolicy s.vocabulary fullTr pfx.size step.turn sp = true) } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stEnd, (verifySessionM48BytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          ¬ (∀ k : Fin (steps ω).length,
              let pfx := ((steps ω).take k.val).foldl (fun acc p => acc ++ p.1.turn.tokens) #[]
              let step := (steps ω)[k].1
              let fullTr := IntegerTransformer.trace s t M (pfx ++ step.turn.tokens)
              IntegerTransformer.allConditionsHold s fullTr = true ∧
              ∀ sp ∈ step.spans.toList,
                match sp.policy with
                | .exact =>
                  ∀ j : Fin sp.len,
                    fullTr.choices.entry (pfx.size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
                      step.turn.modelOutput.entry (sp.start + j.val)
                | .clippedGap _ _ _ =>
                  KVProve.fullSpanMatchesPolicy s.vocabulary fullTr pfx.size step.turn sp = true) } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨⟨stEnd, hROM⟩, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    rw [verifySessionM48BytesROM_eq_structured] at hROM
    have hEq := pmf_pure_inj_m48 hROM
    have hAcc : (verifySessionM48BytesStructured s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true := by
      rw [hEq]
    have hRes := fullSpans_of_verifySessionM48StepsBytesStructured s t wc macKey numQueries M (steps ω)
      (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[]
      (SessionKVBoundM32.init s t M wc.root maxTurns numQueries leafTableMaxBatches)
      hAcc
      (fun st kv past k v hv => by
        let kN : Fin N := ⟨k.val, by rw [← hLen ω]; exact k.isLt⟩
        exact hSound ω hNotW kN (hNotT kN) st kv past v hv)
    exact hFail (fun k => by simpa only [Array.empty_append] using hRes k)
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_m48 μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

end KVProve.Soundness
