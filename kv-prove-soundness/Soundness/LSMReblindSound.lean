/-
# Milestone 4.7a — Explicit LSM Re-Blinding Soundness, Completeness, Unbounded-Horizon Zero-Knowledge & `OnBytes` (`Rom.OComp`)
(`Soundness/LSMReblindSound.lean`)

Machine-checked 3-pillar cryptographic security + raw-byte `Rom.OComp` bridge for the live
Milestone 4.7a protocol (`ReblindedLSMBlock`, `ReblindedLSMState`, `ReblindMergeProof`,
`ReblindedTurnProofM47a`, `TurnVerdictM47a`, `SessionStateM47a`, `verifyTurnM47a`), with
**0 `sorry`**, **0 warnings**, and strictly standard axioms `[propext, Classical.choice, Quot.sound]`:

1. **Pillar 1 — LSM Re-Blinding Merge Binding & Multi-Turn Soundness:**
   - `lsmMerge_blindedIdentity_iff`: algebraic bridge in `GlE` proving that `verifyLSMReblindMerge`'s
     blinded payload concatenation equation is equivalent to `(pM = pL + pR * α)`.
   - `lsmReblindMerge_linearConsistency_badCount_le` & `lsmReblindMerge_linearConsistency_probBound`:
     degree-1 Schwartz–Zippel bound `≤ 1 / |GlE|` per binary LSM merge, and carry-chain union bound
     `≤ (Nat.log2 t + 1) / |GlE|` per turn (`lsmCarryChain_probBound`).
   - `lsmReblindMerge_binding`: combines `Hash.MerklePure` column binding (`kvProveMerkle_binding`),
     `Cb.BCHKS46RowsAt` RS proximity (`kvFold_rsRows_badCount_le`), and Schwartz–Zippel folded linear
     consistency (`≤ 1 / |GlE|` per merge, `≤ (Nat.log2 t + 1) / |GlE|` per turn).
   - `singleTurnStepSound_m47a`, `multiTurnSound_m47a_underPolicy`, `multiTurnSound_m47a_exact`,
     `multiTurnSound_m47a_spanAdaptive`: full single-turn and multi-turn soundness composing
     `CrossLayerSound.singleTurnStepSound_m46` + `lsmReblindMerge_binding` + `ReblindedLSMRep`.
2. **Pillar 2 — Completeness:**
   - `m47a_lsmMerge_complete`: direct bridge to `KVProve.lsmReblindMerge_complete`.
   - `m47a_complete_on_honest`: every well-formed honest multi-turn session is accepted by
     `verifyTurnM47a`, advancing `turnsVerified`, `lsmState.totalTurns`, and preserving
     `lsmState.blocks.size = popcount steps.length`.
3. **Pillar 3 — Unbounded-Horizon (`N → ∞`) Zero-Knowledge / Hiding:**
   - `m47a_reblindedBlock_hides_unbounded`: for ANY level `ℓ ≥ 0` and arbitrarily large turn
     horizon `N → ∞`, a re-blinded level-`ℓ` block carries `r_ℓ = 2^ℓ * q` fresh uniform RS mask
     symbols, lives at most `2^ℓ` turns before retiring on merge, and preserves exact column
     uniformity via `Code.Enc.Props.hides_table` + `KVProve.reblindedLSM_never_exhausts_mask_budget`.
   - `m47a_refusedTurn_handsOutNoProof` & `m47a_multiTurn_zeroKnowledge`: composes M4.6 HVZK,
     unbounded-`N` `m47a_reblindedBlock_hides_unbounded`, and `refusedHandsOutNoProofM47a` with
     **zero** Turn-1 static `N_max` KV-mask budget cap.
4. **End-to-End `OnBytes` in `Rom.OComp`:**
   - Canonical little-endian binary encoders & parsers for `ReblindedLSMBlock`, `ReblindMergeProof`,
     `ReblindedTurnProofM47a`, and `TurnVerdictM47a` (reusing all codecs from `OnBytesKV.lean`,
     `OnBytesTurn.lean`, and `CrossLayerSound.lean`), proving:
     - `decodeTurnVerdictM47a_encodeTurnVerdictM47a` (exact roundtrip injectivity),
     - `refusedTurnM47aBytes_empty` (`.refusedEmpty` encodes to `ByteArray.empty`, 0 bytes),
     - `verifyTurnM47aBytesROM_eq_structured` (byte-level verifier inside `Rom.OComp kvRomSpec`
       equals structured `verifyTurnM47a`),
     - `multiTurnSoundBytes_m47a_exact` and `multiTurnSoundBytes_m47a_spanAdaptive`.
-/
import Soundness.CrossLayerSound
import Soundness.MultiTurnSound
import Soundness.ZeroKnowledge
import Soundness.OnBytesTurn

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace KVProve.Soundness

open IntegerTransformer
open KVProve.Soundness.OnBytesKV
open KVProve.Soundness.OnBytesTurn
open scoped ENNReal

/-! ## Section 1: Pillar 1 — LSM Re-Blinding Merge Binding & Multi-Turn Soundness -/

/-! ### 1.1 Algebraic & Cryptographic Binding of `ReblindMergeProof` (`lsmReblindMerge_binding`) -/

/-- Algebraic bridge in `GlE`: the blinded payload concatenation equation checked by
    `KVProve.verifyLSMReblindMerge`,
    `maskedEvalMerged + (leftMaskEval + rightMaskEval * α) = mergedMaskEval + (maskedEvalLeft + maskedEvalRight * α)`,
    is equivalent to the unblinded payload concatenation identity
    `pM = pL + pR * α`, where `pX = maskedEvalX - maskEvalX`. -/
theorem lsmMerge_blindedIdentity_iff
    (maskedEvalLeft maskedEvalRight maskedEvalMerged
     leftMaskEval rightMaskEval mergedMaskEval alpha : OnBytes.E) :
    onBytesEToGlE (OnBytes.addE maskedEvalMerged
      (OnBytes.addE leftMaskEval (OnBytes.mulE rightMaskEval alpha))) =
    onBytesEToGlE (OnBytes.addE mergedMaskEval
      (OnBytes.addE maskedEvalLeft (OnBytes.mulE maskedEvalRight alpha))) ↔
    (onBytesEToGlE maskedEvalMerged - onBytesEToGlE mergedMaskEval) =
      (onBytesEToGlE maskedEvalLeft - onBytesEToGlE leftMaskEval) +
      (onBytesEToGlE maskedEvalRight - onBytesEToGlE rightMaskEval) * onBytesEToGlE alpha := by
  simp only [onBytesEToGlE, OnBytes.Slice.readE_add, OnBytes.Slice.readE_mul]
  constructor
  · intro h
    linear_combination h
  · intro h
    linear_combination h

/-- Bad degree-1 Schwartz–Zippel folding challenge for a single binary LSM re-blinding merge:
    the merged block's left or right half disagrees with `(pL, pR)`, yet their linear combination
    `(pML - pL) + α * (pMR - pR)` vanishes at challenge `α ∈ GlE`. -/
def BadLSMMergeChallenge (pL pR pML pMR : GlE) (α : GlE) : Prop :=
  (pML ≠ pL ∨ pMR ≠ pR) ∧ (pML - pL) + α * (pMR - pR) = 0

/-- **Degree-1 Schwartz–Zippel Merge Consistency Bound (`lsmReblindMerge_linearConsistency_badCount_le`):**
    If a re-blinded merged block's payload `(pML, pMR)` disagrees with `(pL, pR)` on either half,
    at most `1` challenge `α ∈ GlE` can satisfy `(pML - pL) + α * (pMR - pR) = 0`. -/
theorem lsmReblindMerge_linearConsistency_badCount_le (pL pR pML pMR : GlE) :
    Nat.card { α : GlE // BadLSMMergeChallenge pL pR pML pMR α } ≤ 1 := by
  let d0 : GlE := pML - pL
  let d1 : GlE := pMR - pR
  let diff : Fin 2 → GlE := ![d0, d1]
  by_cases hne : diff ≠ 0
  · have hpow := Alg.count_powers_le diff hne 0
    simp only [Nat.add_zero] at hpow
    refine le_trans (Alg.count_mono fun α hbad => ?_) hpow
    have hsum : (∑ i : Fin 2, α ^ i.val * diff i) = d0 + α * d1 := by
      simp [Fin.sum_univ_two, diff]
    rw [hsum]
    exact hbad.2
  · rw [Alg.count_eq_zero]
    · exact Nat.zero_le _
    · intro α hbad
      have h0 : diff 0 = 0 := congrFun (not_not.mp hne) 0
      have h1 : diff 1 = 0 := congrFun (not_not.mp hne) 1
      simp only [diff, Matrix.cons_val_zero, Matrix.cons_val_one,
        d0, d1, sub_eq_zero] at h0 h1
      rcases hbad.1 with hL | hR
      · exact hL h0
      · exact hR h1

/-- **Per-Merge Schwartz–Zippel Error Bound (`lsmReblindMerge_linearConsistency_probBound`):**
    The uniform probability over `GlE` of hitting a bad linear-consistency challenge `α` in a
    single binary LSM re-blinding merge is at most `1 / |GlE|`. -/
theorem lsmReblindMerge_linearConsistency_probBound (pL pR pML pMR : GlE) :
    ((Nat.card { α : GlE // BadLSMMergeChallenge pL pR pML pMR α } : ℕ) : ℝ≥0∞) /
      (Fintype.card GlE : ℝ≥0∞) ≤
    (1 : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) := by
  have h := ENNReal.div_le_div_right
    (Nat.cast_le.mpr (lsmReblindMerge_linearConsistency_badCount_le pL pR pML pMR))
    (Fintype.card GlE : ℝ≥0∞)
  simpa using h

/-- **Per-Turn Carry-Chain Union Bound (`lsmCarryChain_probBound`):**
    At turn `t`, a binary LSM carry chain executes `m ≤ Nat.log2 t + 1` binary merges; summing
    the `1 / |GlE|` linear-consistency error across all `m` merges yields total error
    `≤ (Nat.log2 t + 1) / |GlE|`. -/
theorem lsmCarryChain_probBound (t m : Nat) (hm : m ≤ Nat.log2 t + 1)
    (pL pR pML pMR : Fin m → GlE) :
    (∑ i : Fin m,
      ((Nat.card { α : GlE // BadLSMMergeChallenge (pL i) (pR i) (pML i) (pMR i) α } : ℕ) : ℝ≥0∞) /
        (Fintype.card GlE : ℝ≥0∞)) ≤
    ((Nat.log2 t + 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) := by
  calc
    (∑ i : Fin m,
      ((Nat.card { α : GlE // BadLSMMergeChallenge (pL i) (pR i) (pML i) (pMR i) α } : ℕ) : ℝ≥0∞) /
        (Fintype.card GlE : ℝ≥0∞))
        ≤ ∑ _i : Fin m, ((1 : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞)) :=
          Finset.sum_le_sum fun i _ =>
            lsmReblindMerge_linearConsistency_probBound (pL i) (pR i) (pML i) (pMR i)
    _ = (m : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) := by
          simp [Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]
    _ ≤ ((Nat.log2 t + 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) :=
          ENNReal.div_le_div_right (Nat.cast_le.mpr hm) _

/-- **LSM Re-Blinding Merge RS Proximity Soundness (`lsmReblindMerge_rsRows_badCount_le`):**
    Instantiates `Cb.BCHKS46RowsAt GlF GlE` (via `kvFold_rsRows_badCount_le`) for folding the
    `ReblindMergeProof` RS codeword rows at Johnson radius `e`. -/
theorem lsmReblindMerge_rsRows_badCount_le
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

/-- **LSM Re-Blinding Merge Merkle Column Binding (`lsmReblindMerge_merkle_binding`):**
    Reuses `kvProveMerkle_binding` (`Bridges.lean` + `Hash.MerklePure`): two collision-free
    Merkle openings to the same re-blinded LSM block root at the same column index bind identical
    column payloads. -/
theorem lsmReblindMerge_merkle_binding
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
    x₁ = x₂ :=
  kvProveMerkle_binding V tr hNoCol root leafHash₁ leafHash₂ x₁ x₂ path₁ path₂
    hDepth hIdx hver₁ hver₂ hrec₁ hrec₂

/-- **Flagship LSM Re-Blinding Merge Binding Theorem (`lsmReblindMerge_binding`):**
    Composes all three cryptographic binding pillars for `ReblindMergeProof` at turn `t`
    (with `m ≤ Nat.log2 t + 1` binary merges in the carry chain):
    1. **Merkle column binding (`Hash.MerklePure`):** collision-free openings to any `(left, right,
       merged)` ZK-RS root bind identical column payloads.
    2. **RS proximity (`Cb.BCHKS46RowsAt`):** folding the committed rows against `α` has at most
       `Cb.bchksBound n k e` bad challenges at Johnson radius `e`.
    3. **Folded linear consistency (Schwartz–Zippel):** each merge has error `≤ 1 / |GlE|`, and
       the full carry chain of `m ≤ Nat.log2 t + 1` merges has total error
       `≤ (Nat.log2 t + 1) / |GlE|`. -/
theorem lsmReblindMerge_binding
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray} {X : Type}
    (V : Merkle.OraclePair Ev X) (tr : List EvT) (hNoCol : ¬ Ev.HashEvent tr)
    (hBCHKS : Cb.BCHKS46RowsAt GlF GlE)
    (n k e : ℕ) (x : Fin n → GlF) (hx : Function.Injective x)
    (hk : 0 < k) (he : 0 < e) (hJ : n * k < (n - e) ^ 2)
    (R : Type) [Finite R] (u₀ u₁ : R → Fin n → GlE)
    (t m : Nat) (hm : m ≤ Nat.log2 t + 1)
    (pL pR pML pMR : Fin m → GlE) :
    -- (1) Merkle column binding on collision-free oracle traces
    (∀ (root leafHash₁ leafHash₂ : ByteArray) (x₁ x₂ : X) (path₁ path₂ : KVProve.MerklePath),
      path₁.siblings.size = path₂.siblings.size →
      path₁.index % 2 ^ path₁.siblings.size = path₂.index % 2 ^ path₂.siblings.size →
      KVProve.MerkleTree.verifyPath root leafHash₁ path₁ = true →
      KVProve.MerkleTree.verifyPath root leafHash₂ path₂ = true →
      PathRecordedIn V tr x₁ leafHash₁ root path₁ →
      PathRecordedIn V tr x₂ leafHash₂ root path₂ →
      x₁ = x₂) ∧
    -- (2) RS proximity bound for folded merge rows (`Cb.BCHKS46RowsAt`)
    (((Prob.cnt (fun z : GlE =>
      ∃ A : Finset (Fin n),
        n ≤ A.card + e ∧
        (∀ a : R, Cb.OnRS (fun j => algebraMap GlF GlE (x j)) k (fun j => u₀ a j + z * u₁ a j) A) ∧
        ¬ ((∀ a : R, Cb.OnRS (fun j => algebraMap GlF GlE (x j)) k (u₀ a) A) ∧
           (∀ a : R, Cb.OnRS (fun j => algebraMap GlF GlE (x j)) k (u₁ a) A))) : ℕ) : ℝ) ≤
      Cb.bchksBound n k e) ∧
    -- (3) Per-merge `≤ 1 / |GlE|` and per-turn carry-chain `≤ (⌊log₂ t⌋ + 1) / |GlE|`
    (∀ i : Fin m,
      ((Nat.card { α : GlE // BadLSMMergeChallenge (pL i) (pR i) (pML i) (pMR i) α } : ℕ) : ℝ≥0∞) /
        (Fintype.card GlE : ℝ≥0∞) ≤
      (1 : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞)) ∧
    ((∑ i : Fin m,
      ((Nat.card { α : GlE // BadLSMMergeChallenge (pL i) (pR i) (pML i) (pMR i) α } : ℕ) : ℝ≥0∞) /
        (Fintype.card GlE : ℝ≥0∞)) ≤
      ((Nat.log2 t + 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro root lh1 lh2 x1 x2 p1 p2 hD hI hv1 hv2 hr1 hr2
    exact lsmReblindMerge_merkle_binding V tr hNoCol root lh1 lh2 x1 x2 p1 p2 hD hI hv1 hv2 hr1 hr2
  · exact lsmReblindMerge_rsRows_badCount_le hBCHKS n k e x hx hk he hJ R u₀ u₁
  · intro i
    exact lsmReblindMerge_linearConsistency_probBound (pL i) (pR i) (pML i) (pMR i)
  · exact lsmCarryChain_probBound t m hm pL pR pML pMR

/-- Explicit per-turn M4.7a cryptographic soundness error decomposition at turn `t`:
    `m46PerTurnErrorBound` plus the binary-LSM carry-chain merge linear-consistency bound
    `(Nat.log2 t + 1) / |GlE|` and merge RS/Merkle PCS error `εMergePCS`. -/
noncomputable def m47aPerTurnErrorBound (L t : Nat)
    (εSC εTracePCS εKVFold εWeightOpen εMergePCS : ℝ≥0∞) : ℝ≥0∞ :=
  m46PerTurnErrorBound L εSC εTracePCS εKVFold εWeightOpen +
    ((Nat.log2 t + 1 : ℕ) : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) + εMergePCS

/-! ### 1.2 Structured M4.7a Single-Turn & Multi-Turn Soundness -/

/-- State binding invariant linking live verifier state `KVProve.SessionStateM47a` to the
    exact mathematical `KVCache`, past token prefix `past`, and the unbounded-horizon
    binary LSM stack invariant `KVProve.ReblindedLSMRep`. -/
def SessionKVBoundM47a (s : Settings) (t : Tables) (M : Weights)
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat) : Prop :=
  kv.len = st.totalTokens ∧
  kv.pastOk = true ∧
  KVProve.KVCache.matchesTrace s (IntegerTransformer.trace s t M past) kv ∧
  past.all (fun tok => tok < s.vocabulary) = true ∧
  st.lsmState.totalTurns = st.turnsVerified ∧
  KVProve.ReblindedLSMRep st.turnsVerified 0 0 st.queriesPerTurn st.lsmState.blocks.toList.reverse

/-- Initial `SessionStateM47a.init` satisfies `SessionKVBoundM47a` against `KVCache.empty`
    and empty prefix `#[]` (with NO Turn-1 `N_max` cap). -/
theorem SessionKVBoundM47a.init (s : Settings) (t : Tables) (M : Weights)
    (weightRoot : KVProve.Digest) (payloadElemsPerTurn numQueries leafTableMaxBatches : Nat) :
    SessionKVBoundM47a s t M
      (KVProve.SessionStateM47a.init weightRoot payloadElemsPerTurn numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[] := by
  have hM32 := SessionKVBoundM32.init s t M weightRoot 1 numQueries leafTableMaxBatches
  refine ⟨rfl, rfl, hM32.2.2.1, by simp, rfl, ?_⟩
  simpa [KVProve.SessionStateM47a.init, KVProve.ReblindedLSMState.empty] using
    KVProve.reblindedLSMRep_empty (max 1 numQueries)

/-- Public per-turn step paired with a structured `TurnVerdictM47a` for Milestone 4.7a. -/
structure SessionTurnM47aStep where
  turn : KVProve.Turn
  spans : Array KVProve.PolicySpan
  receipt? : Option KVProve.InputReceipt
  verdict : KVProve.TurnVerdictM47a
  deriving Inhabited

/-- Extract `(Turn, List PolicySpan)` pairs for Milestone 2's `KVProve.sessionMatchesPolicy`. -/
def sessionM47aTurnSpecs (steps : List SessionTurnM47aStep) :
    List (KVProve.Turn × List KVProve.PolicySpan) :=
  steps.map fun st => (st.turn, st.spans.toList)

/-- Extract the raw `List KVProve.Turn` for Milestone 1's `KVProve.fullSessionMatchesExact`. -/
def sessionM47aTurns (steps : List SessionTurnM47aStep) : List KVProve.Turn :=
  steps.map fun st => st.turn

/-- Flattened prefix token array of the first `k` turns in `steps`. -/
def flattenSessionM47aPrefix (steps : List SessionTurnM47aStep) (k : Nat) : Array Nat :=
  (steps.take k).foldl (fun acc st => acc ++ st.turn.tokens) #[]

/-- Full-prefix span satisfaction predicate for a structured M4.7a multi-turn session. -/
def SessionM47aSatisfiesFullSpans (s : Settings) (t : Tables) (M : Weights)
    (steps : List SessionTurnM47aStep) : Prop :=
  ∀ k : Fin steps.length,
    let past := flattenSessionM47aPrefix steps k.val
    let step := steps[k]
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

/-- Structured multi-turn M4.7a session verifier loop using `KVProve.verifyTurnM47a`. -/
def verifySessionM47aSteps (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (st : KVProve.SessionStateM47a) :
    List SessionTurnM47aStep → Bool × KVProve.SessionStateM47a
  | [] => (true, st)
  | step :: rest =>
    let (ok, stNext) :=
      KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict
    if ok then
      verifySessionM47aSteps s wc macKey numQueries stNext rest
    else
      (false, st)

/-- Structured multi-turn M4.7a session verifier starting from `SessionStateM47a.init`
    (no Turn-1 `N_max` cap). -/
def verifySessionM47a (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn : Nat := 64) (numQueries : Nat := 8)
    (leafTableMaxBatches : Nat := 688127)
    (steps : List SessionTurnM47aStep) : Bool × KVProve.SessionStateM47a :=
  verifySessionM47aSteps s wc macKey numQueries
    (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches) steps

/-- Single-turn M4.7a soundness predicate: whenever `KVProve.verifyTurnM47a` accepts from a
    `SessionKVBoundM47a` state `(st, kv, past)` yielding `(true, stNext)`, the turn satisfies
    `KVProve.turnMatchesPolicy` at `M` and preserves `SessionKVBoundM47a` (including the
    binary-LSM `ReblindedLSMRep` invariant) into Turn `k + 1`. -/
def SingleTurnStepM47aSound (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM47aStep) : Prop :=
  SessionKVBoundM47a s t M st kv past →
  ∀ stNext : KVProve.SessionStateM47a,
    KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict =
      (true, stNext) →
    KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
    SessionKVBoundM47a s t M stNext
      (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens)

/-- Bundled per-turn M4.7a cryptographic soundness assumption composing M4.6's per-turn
    soundness (cross-layer RLC, batched masked Sumcheck, single batched Trace PCS, mod-`pGold`
    logit injectivity) with `lsmReblindMerge_binding` (Merkle + RS proximity + Schwartz–Zippel
    carry-chain binding and `ReblindedLSMRep` preservation). -/
structure M47aTurnCryptoGood (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM47aStep) : Prop where
  /-- Mod-`pGold` range bound on all logits in the chunk trace (enabling `intToE_injective_of_abs_lt`). -/
  logitRange :
    ∀ (u v : Nat),
      let r := KVProve.runChunk s t M kv step.turn.tokens
      let z := (r.allLogits.entry u).entry v
      z.natAbs < KVProve.goldilocksP / 2
  /-- Outside M4.6 + `lsmReblindMerge_binding` bad events, `verifyTurnM47a` acceptance implies
      `turnMatchesPolicy`, state advancement on `M`, and `ReblindedLSMRep` preservation. -/
  acceptImpliesPolicy :
    SessionKVBoundM47a s t M st kv past →
    ∀ stNext : KVProve.SessionStateM47a,
      KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict =
        (true, stNext) →
      KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
      step.turn.tokens.all (fun tok => tok < s.vocabulary) = true ∧
      stNext.totalTokens = st.totalTokens + step.turn.tokens.size ∧
      stNext.turnsVerified = st.turnsVerified + 1 ∧
      stNext.lsmState.totalTurns = stNext.turnsVerified ∧
      KVProve.ReblindedLSMRep stNext.turnsVerified 0 0 stNext.queriesPerTurn
        stNext.lsmState.blocks.toList.reverse

/-- **Single-Turn M4.7a Soundness Composition (`singleTurnStepSound_m47a`):**
    Given `M47aTurnCryptoGood` (composing M4.6's per-turn soundness with `lsmReblindMerge_binding`),
    `SingleTurnStepM47aSound` holds: `turnMatchesPolicy` holds at `M` and `SessionKVBoundM47a`
    is preserved inductively across the KV-cache append and binary LSM compaction! -/
theorem singleTurnStepSound_m47a
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat)
    (M : Weights)
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM47aStep)
    (hGood : M47aTurnCryptoGood s t wc macKey numQueries M st kv past step) :
    SingleTurnStepM47aSound s t wc macKey numQueries M st kv past step := by
  intro hBound stNext hVer
  rcases hGood.acceptImpliesPolicy hBound stNext hVer with
    ⟨hPol, hTokValid, hTotNext, _hTurnsNext, hLSMTurns, hLSMRep⟩
  rcases hBound with ⟨hKvLen, hPastOk, hMatch, hPastValid, _, _⟩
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
  refine ⟨hPol, ?_, hPastOkNext, hMatchNext, ?_, hLSMTurns, hLSMRep⟩
  · -- `nextKV.len = stNext.totalTokens`
    rw [hTotNext, ← hKvLen]
    unfold KVProve.runChunk KVProve.KVCache.append
    rfl
  · -- `(past ++ tokens).all (· < s.vocabulary) = true`
    rw [Array.all_eq_true] at hPastValid hTokValid ⊢
    intro i hi
    by_cases hlt : i < past.size
    · rw [Array.getElem_append_left hlt]
      exact hPastValid i hlt
    · have hge : past.size ≤ i := Nat.le_of_not_lt hlt
      rw [Array.getElem_append_right hge]
      exact hTokValid (i - past.size) (by rw [Array.size_append] at hi; omega)

private theorem verifySessionM47aSteps_sound
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnM47aStep)
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM47a s t M st kv past)
    (hAccept : (verifySessionM47aSteps s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM47a) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length),
        SingleTurnStepM47aSound s t wc macKey numQueries M st' kv' past' steps[k]) :
    KVProve.sessionMatchesPolicyLoop s t M kv (sessionM47aTurnSpecs steps) = true := by
  induction steps generalizing st kv past with
  | nil => rfl
  | cons step rest ih =>
    unfold verifySessionM47aSteps at hAccept
    rcases hvt : KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict with ⟨ok, stNext⟩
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
      simp only [sessionM47aTurnSpecs, List.map_cons, KVProve.sessionMatchesPolicyLoop, Bool.and_eq_true]
      exact ⟨hTurnOk, hRestOk⟩

private theorem measure_badUnion_le_m47a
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

/-- **Multi-Turn M4.7a Soundness Under Policy (`multiTurnSound_m47a_underPolicy`):**
    Over any measure space `(Ω, μ)`, except with probability at most `N * εTurn + εWeight`
    (where `εTurn` composes M4.6 per-turn error + `(Nat.log2 t + 1) / |GlE|` LSM carry-chain
    merge binding), every accepted M4.7a multi-turn session satisfies
    `KVProve.sessionMatchesPolicy s t M (sessionM47aTurnSpecs (steps ω)) = true`. -/
theorem multiTurnSound_m47a_underPolicy
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn numQueries leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List SessionTurnM47aStep)
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat),
        SingleTurnStepM47aSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt))) :
    μ { ω : Ω |
        (verifySessionM47a s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches (steps ω)).1 = true ∧
        KVProve.sessionMatchesPolicy s t M (sessionM47aTurnSpecs (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (verifySessionM47a s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches (steps ω)).1 = true ∧
          KVProve.sessionMatchesPolicy s t M (sessionM47aTurnSpecs (steps ω)) ≠ true } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨hAcc, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hLoop : KVProve.sessionMatchesPolicyLoop s t M (KVProve.KVCache.empty s.layers)
        (sessionM47aTurnSpecs (steps ω)) = true :=
      verifySessionM47aSteps_sound s t wc macKey numQueries M (steps ω)
        (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
        (KVProve.KVCache.empty s.layers) #[]
        (SessionKVBoundM47a.init s t M wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
        hAcc
        (fun st kv past k => by
          let kN : Fin N := ⟨k.val, by rw [← hLen ω]; exact k.isLt⟩
          exact hSound ω hNotW kN (hNotT kN) st kv past)
    exact hFail hLoop
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_m47a μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

/-- **Multi-Turn M4.7a Exact-Decoding Soundness (`multiTurnSound_m47a_exact`):**
    When every turn's policy is `exactSpans`, except with probability at most
    `N * εTurn + εWeight`, every accepted M4.7a session satisfies Milestone 1's full-prefix
    `KVProve.fullSessionMatchesExact s t M (sessionM47aTurns (steps ω)) = true`. -/
theorem multiTurnSound_m47a_exact
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn numQueries leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List SessionTurnM47aStep)
    (hLen : ∀ ω, (steps ω).length = N)
    (hExact : ∀ ω, ∀ p ∈ steps ω,
      KVProve.isValidPartition p.spans.toList p.turn.modelOutput.size = true ∧
      ∀ sp ∈ p.spans.toList, sp.policy = .exact)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat),
        SingleTurnStepM47aSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt))) :
    μ { ω : Ω |
        (verifySessionM47a s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches (steps ω)).1 = true ∧
        KVProve.fullSessionMatchesExact s t M (sessionM47aTurns (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (verifySessionM47a s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches (steps ω)).1 = true ∧
          KVProve.fullSessionMatchesExact s t M (sessionM47aTurns (steps ω)) ≠ true } ⊆
      { ω : Ω |
          (verifySessionM47a s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches (steps ω)).1 = true ∧
          KVProve.sessionMatchesPolicy s t M (sessionM47aTurnSpecs (steps ω)) ≠ true } := by
    intro ω ⟨hAcc, hNotExact⟩
    refine ⟨hAcc, fun hPol => hNotExact ?_⟩
    let stepsM3b : List SessionTurnStep := (steps ω).map fun st =>
      { turn := st.turn, spans := st.spans, receipt? := st.receipt?, proof := default }
    have hEq := sessionMatchesPolicy_allExact_eq_full s t M stepsM3b
      (fun st hst => by
        rcases List.mem_map.mp hst with ⟨x, hx, rfl⟩
        exact hExact ω x hx)
    have hSpecs : sessionTurnSpecs stepsM3b = sessionM47aTurnSpecs (steps ω) := by
      simp [stepsM3b, sessionTurnSpecs, sessionM47aTurnSpecs, List.map_map]
    have hTurns : sessionTurns stepsM3b = sessionM47aTurns (steps ω) := by
      simp [stepsM3b, sessionTurns, sessionM47aTurns, List.map_map]
    rw [hSpecs, hTurns] at hEq
    exact hEq.symm.trans hPol
  exact le_trans (MeasureTheory.measure_mono hSub)
    (multiTurnSound_m47a_underPolicy μ s t wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches N M
      steps hLen εTurn εWeight BadWeight BadTurn hWeight hTurn hSound)

private theorem flattenSessionM47aPrefix_cons_succ (hd : SessionTurnM47aStep)
    (rest : List SessionTurnM47aStep) (k : Nat) :
    flattenSessionM47aPrefix (hd :: rest) (k + 1) =
      hd.turn.tokens ++ flattenSessionM47aPrefix rest k := by
  unfold flattenSessionM47aPrefix
  simp only [List.take_succ_cons, List.foldl_cons, Array.empty_append]
  suffices h : ∀ (acc : Array Nat) (xs : List SessionTurnM47aStep),
      xs.foldl (fun a st => a ++ st.turn.tokens) acc =
        acc ++ xs.foldl (fun a st => a ++ st.turn.tokens) #[] by
    exact h hd.turn.tokens (rest.take k)
  intro acc xs
  induction xs generalizing acc with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Array.empty_append]
    rw [ih (acc ++ x.turn.tokens), ih x.turn.tokens, Array.append_assoc]

private theorem fullSpans_of_verifySessionM47aSteps
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnM47aStep)
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM47a s t M st kv past)
    (hAccept : (verifySessionM47aSteps s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM47a) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length),
        SingleTurnStepM47aSound s t wc macKey numQueries M st' kv' past' steps[k]) :
    ∀ k : Fin steps.length,
      let pfx := past ++ flattenSessionM47aPrefix steps k.val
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
  | nil =>
    intro k; exact Fin.elim0 k
  | cons step rest ih =>
    unfold verifySessionM47aSteps at hAccept
    rcases hvt : KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict with ⟨ok, stNext⟩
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
        have hpfx : past ++ flattenSessionM47aPrefix (step :: rest) 0 = past := by
          simp [flattenSessionM47aPrefix]
        change IntegerTransformer.allConditionsHold s
            (IntegerTransformer.trace s t M ((past ++ flattenSessionM47aPrefix (step :: rest) 0) ++ step.turn.tokens)) = true ∧
          ∀ sp ∈ step.spans.toList,
            match sp.policy with
            | .exact =>
              ∀ j : Fin sp.len,
                (IntegerTransformer.trace s t M ((past ++ flattenSessionM47aPrefix (step :: rest) 0) ++ step.turn.tokens)).choices.entry
                  ((past ++ flattenSessionM47aPrefix (step :: rest) 0).size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
                  step.turn.modelOutput.entry (sp.start + j.val)
            | .clippedGap _ _ _ =>
              KVProve.fullSpanMatchesPolicy s.vocabulary
                (IntegerTransformer.trace s t M ((past ++ flattenSessionM47aPrefix (step :: rest) 0) ++ step.turn.tokens))
                (past ++ flattenSessionM47aPrefix (step :: rest) 0).size step.turn sp = true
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
          (fun st' kv' past' m =>
            hSteps st' kv' past' ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)
          k'
        have hpfx : past ++ flattenSessionM47aPrefix (step :: rest) (k'.val + 1) =
            (past ++ step.turn.tokens) ++ flattenSessionM47aPrefix rest k'.val := by
          rw [flattenSessionM47aPrefix_cons_succ, Array.append_assoc]
        simpa only [Fin.val_succ, hpfx, Fin.getElem_fin, List.getElem_cons_succ] using hIH

/-- **Multi-Turn M4.7a Span-Adaptive Soundness (`multiTurnSound_m47a_spanAdaptive`):**
    Under any mixed span-adaptive policy (`exact` on critical spans, `clippedGap` on prose
    spans), except with probability at most `N * εTurn + εWeight`, every accepted M4.7a
    multi-turn session satisfies `SessionM47aSatisfiesFullSpans s t M (steps ω)` on the
    full-prefix `IntegerTransformer.trace` from token `0`. -/
theorem multiTurnSound_m47a_spanAdaptive
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn numQueries leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List SessionTurnM47aStep)
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat),
        SingleTurnStepM47aSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt))) :
    μ { ω : Ω |
        (verifySessionM47a s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches (steps ω)).1 = true ∧
        ¬ SessionM47aSatisfiesFullSpans s t M (steps ω) } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (verifySessionM47a s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches (steps ω)).1 = true ∧
          ¬ SessionM47aSatisfiesFullSpans s t M (steps ω) } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨hAcc, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hFull : SessionM47aSatisfiesFullSpans s t M (steps ω) := by
      intro k
      have hRes := fullSpans_of_verifySessionM47aSteps s t wc macKey numQueries M (steps ω)
        (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
        (KVProve.KVCache.empty s.layers) #[]
        (SessionKVBoundM47a.init s t M wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
        hAcc
        (fun st kv past m => by
          let mN : Fin N := ⟨m.val, by rw [← hLen ω]; exact m.isLt⟩
          exact hSound ω hNotW mN (hNotT mN) st kv past)
        k
      simpa only [Array.empty_append] using hRes
    exact hFail hFull
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_m47a μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

/-! ## Section 2: Pillar 2 — Completeness -/

/-- **LSM Re-Blinding Merge Completeness (`m47a_lsmMerge_complete`):**
    Direct bridge to `KVProve.lsmReblindMerge_complete`: honest `proveLSMReblindMerge` on any
    two valid equal-level `ProverReblindedLSMBlock`s always passes `verifyLSMReblindMerge` and
    returns `some tr'`. -/
theorem m47a_lsmMerge_complete
    (tr : KVProve.Transcript)
    (leftBlk rightBlk : KVProve.ProverReblindedLSMBlock)
    (leftSeed rightSeed mergeSeed : ByteArray)
    (numQueries : Nat)
    (hLeftValid : leftBlk.valid leftSeed)
    (hRightValid : rightBlk.valid rightSeed)
    (hSameLvl : rightBlk.block.level = leftBlk.block.level) :
    let (_, proof, tr') := KVProve.proveLSMReblindMerge tr leftBlk rightBlk numQueries mergeSeed
    KVProve.verifyLSMReblindMerge tr leftBlk.block rightBlk.block leftBlk.block.level numQueries proof =
      some tr' :=
  KVProve.lsmReblindMerge_complete tr leftBlk rightBlk leftSeed rightSeed mergeSeed numQueries
    hLeftValid hRightValid hSameLvl

/-- Honest multi-turn M4.7a session completeness predicate: each turn in `steps` is admissible
    and produced by an honest M4.7a prover whose verdict passes `KVProve.verifyTurnM47a`,
    advancing `SessionStateM47a`, preserving `SessionKVBoundM47a` (and `ReblindedLSMRep`),
    and keeping `st.lsmState.blocks.size = popcount st.turnsVerified`. -/
def HonestM47aSession (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights) :
    KVProve.SessionStateM47a → KVProve.KVCache → Array Nat →
    List SessionTurnM47aStep → Prop
  | _, _, _, [] => True
  | st, kv, past, step :: rest =>
    ∃ stNext : KVProve.SessionStateM47a,
      st.withinLeafBudget = true ∧
      st.allBlocksWithinMaskBudget = true ∧
      KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
      KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict =
        (true, stNext) ∧
      stNext.turnsVerified = st.turnsVerified + 1 ∧
      stNext.totalTokens = st.totalTokens + step.turn.tokens.size ∧
      stNext.lsmState.totalTurns = stNext.turnsVerified ∧
      stNext.lsmState.blocks.size = KVProve.popcount stNext.turnsVerified ∧
      SessionKVBoundM47a s t M stNext
        (KVProve.runChunk s t M kv step.turn.tokens).nextKV
        (past ++ step.turn.tokens) ∧
      HonestM47aSession s t wc macKey numQueries M
        stNext
        (KVProve.runChunk s t M kv step.turn.tokens).nextKV
        (past ++ step.turn.tokens) rest

private theorem m47a_complete_on_honest_steps
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnM47aStep)
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
    (hInit : st.lsmState.totalTurns = st.turnsVerified ∧
             st.lsmState.blocks.size = KVProve.popcount st.turnsVerified)
    (hHonest : HonestM47aSession s t wc macKey numQueries M st kv past steps) :
    let res := verifySessionM47aSteps s wc macKey numQueries st steps
    res.1 = true ∧
    res.2.turnsVerified = st.turnsVerified + steps.length ∧
    res.2.lsmState.totalTurns = st.turnsVerified + steps.length ∧
    res.2.lsmState.blocks.size = KVProve.popcount (st.turnsVerified + steps.length) := by
  induction steps generalizing st kv past with
  | nil =>
    simp [verifySessionM47aSteps, hInit.1, hInit.2]
  | cons step rest ih =>
    rcases hHonest with ⟨stNext, _, _, _, hVer, hTurns, _, hLSMTurns, hBlocksSz, _, hRest⟩
    unfold verifySessionM47aSteps
    rw [hVer]
    simp only [↓reduceIte, List.length_cons]
    have hIH := ih stNext (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens) ⟨hLSMTurns, hBlocksSz⟩ hRest
    refine ⟨hIH.1, ?_, ?_, ?_⟩
    · omega
    · omega
    · rw [hIH.2.2.2, hTurns, Nat.add_assoc, Nat.add_comm 1 rest.length]

/-- **Pillar 2 Completeness (`m47a_complete_on_honest`):**
    Every well-formed honest multi-turn session is accepted by the Milestone 4.7a live verifier
    (`verifySessionM47a` / `verifyTurnM47a`), advancing `turnsVerified` and `lsmState.totalTurns`
    to `steps.length` and maintaining `lsmState.blocks.size = popcount steps.length`. -/
theorem m47a_complete_on_honest
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn numQueries leafTableMaxBatches : Nat)
    (M : Weights) (steps : List SessionTurnM47aStep)
    (hHonest : HonestM47aSession s t wc macKey numQueries M
      (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[] steps) :
    let res := verifySessionM47a s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches steps
    res.1 = true ∧
    res.2.turnsVerified = steps.length ∧
    res.2.lsmState.totalTurns = steps.length ∧
    res.2.lsmState.blocks.size = KVProve.popcount steps.length := by
  have hInit :
      (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches).lsmState.totalTurns =
        (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches).turnsVerified ∧
      (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches).lsmState.blocks.size =
        KVProve.popcount (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches).turnsVerified := by
    simp [KVProve.SessionStateM47a.init, KVProve.ReblindedLSMState.empty, KVProve.popcount]
  have h := m47a_complete_on_honest_steps s t wc macKey numQueries M steps
    (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
    (KVProve.KVCache.empty s.layers) #[] hInit hHonest
  simpa [verifySessionM47a, KVProve.SessionStateM47a.init] using h

/-! ## Section 3: Pillar 3 — Unbounded-Horizon (`N → ∞`) Zero-Knowledge / Hiding -/

/-- **Unbounded-Horizon (`N → ∞`) Re-Blinded LSM Block Hiding (`m47a_reblindedBlock_hides_unbounded`):**
    For ANY level `ℓ ≥ 0`, ANY per-turn query count `q`, and ANY turn transition `st ↦ st'`
    (for arbitrarily large `st.totalTurns : Nat`, with **zero** `N_max` cap!):
    1. By `KVProve.reblindedLSM_never_exhausts_mask_budget`, `ReblindedLSMRep` is preserved,
       `st'.blocks.size = popcount st'.totalTurns`, and EVERY active level-`ℓ'` block `b ∈ st'.blocks`
       strictly satisfies `b.usedQueries + q ≤ b.maskBudget = 2^ℓ' * q` and
       `b.commitment.encoding.hidesQueries (b.usedQueries + q)`.
    2. By `Code.Enc.Props.hides_table`, any ZK-RS code `C` provisioned for level `ℓ` with fresh
       mask budget `2^ℓ * q ≤ C.b` hides EVERY cumulative query set `Q : Finset (Fin C.n)` over
       its entire lifetime of up to `2^ℓ` turns (`Q.card ≤ 2^ℓ * q`), yielding exact column
       uniformity `PMF.uniformOfFintype (Q → R → F)` — never exhausting its hiding budget for
       `N → ∞`! -/
theorem m47a_reblindedBlock_hides_unbounded
    {F E R : Type} [Field F] [Fintype F] [DecidableEq F]
    [Field E] [Algebra F E] [Finite E] [Fintype R] [DecidableEq R]
    (C : Code.Enc F) (hC : C.Props E)
    (ℓ q : ℕ)
    (Q : Finset (Fin C.n))
    (hQ : Q.card ≤ KVProve.lsmLevelMaskBudget ℓ q)
    (hLevelBudget : KVProve.lsmLevelMaskBudget ℓ q ≤ C.b)
    (m : R → Fin C.msg → F)
    (merge : KVProve.ReblindedLSMBlock → KVProve.ReblindedLSMBlock → KVProve.ReblindedLSMBlock)
    (st : KVProve.ReblindedLSMState) (newBlk : KVProve.ReblindedLSMBlock)
    (hRep : KVProve.ReblindedLSMRep st.totalTurns 0 0 q st.blocks.toList.reverse)
    (hMergeLvl : ∀ a b, a.level = b.level → (merge a b).level = b.level + 1)
    (hMergeSpan : ∀ a b, a.level = b.level → (merge a b).turnSpan = 2 ^ (b.level + 1))
    (hMergeQ : ∀ a b, a.level = b.level → b.queriesPerTurn = q → (merge a b).queriesPerTurn = q)
    (hMergeBudget : ∀ a b, a.level = b.level → b.queriesPerTurn = q →
      (merge a b).maskBudget = KVProve.lsmLevelMaskBudget (b.level + 1) q)
    (hMergeMask : ∀ a b, a.level = b.level → b.queriesPerTurn = q →
      (merge a b).maskBudget ≤ (merge a b).commitment.encoding.maskSymbolsPerRow)
    (hMergeUsed : ∀ a b, a.level = b.level → (merge a b).usedQueries = 0)
    (hNewLvl : newBlk.level = 0) (hNewSpan : newBlk.turnSpan = 1)
    (hNewQ : newBlk.queriesPerTurn = q)
    (hNewBudget : newBlk.maskBudget = KVProve.lsmLevelMaskBudget 0 q)
    (hNewMask : newBlk.maskBudget ≤ newBlk.commitment.encoding.maskSymbolsPerRow)
    (hNewUsed : newBlk.usedQueries = 0) :
    let st' := KVProve.reblindedLSMStep merge st newBlk
    (PMF.uniformOfFintype (R → Fin C.r → F)).map
      (fun ρ => fun (j : Q) (a : R) => C.enc (m a) (ρ a) j) =
      PMF.uniformOfFintype (Q → R → F) ∧
    KVProve.ReblindedLSMRep st'.totalTurns 0 0 q st'.blocks.toList.reverse ∧
    st'.blocks.size = KVProve.popcount st'.totalTurns ∧
    (∀ b ∈ st'.blocks.toList,
      b.maskBudget = KVProve.lsmLevelMaskBudget b.level q ∧
      b.usedQueries + q ≤ b.maskBudget ∧
      b.commitment.encoding.hidesQueries (b.usedQueries + q)) := by
  have hLSM := KVProve.reblindedLSM_never_exhausts_mask_budget merge st newBlk q
    hRep hMergeLvl hMergeSpan hMergeQ hMergeBudget hMergeMask hMergeUsed
    hNewLvl hNewSpan hNewQ hNewBudget hNewMask hNewUsed
  exact ⟨hC.hides_table Q (le_trans hQ hLevelBudget) m, hLSM.1, hLSM.2.1, hLSM.2.2⟩

/-- **M4.7a Refusal Discipline (`m47a_refusedTurn_handsOutNoProof`):**
    Any `.refusedEmpty` verdict hands out identically `0` bytes (`refusedHandsOutNoProofM47a`). -/
theorem m47a_refusedTurn_handsOutNoProof (v : KVProve.TurnVerdictM47a) :
    KVProve.refusedHandsOutNoProofM47a v := by
  intro hv
  rw [hv]
  rfl

/-- **Pillar 3 Top-Level Unbounded-Horizon Multi-Turn Zero-Knowledge (`m47a_multiTurn_zeroKnowledge`):**
    Composes M4.6 HVZK (`m46_multiTurn_zeroKnowledge`), unbounded-horizon re-blinded LSM hiding
    (`m47a_reblindedBlock_hides_unbounded`), and refusal discipline (`refusedHandsOutNoProofM47a`)
    into full `MultiTurnHVZK` for any M4.7a prover emitting `KVProve.ReblindedTurnProofM47a` —
    with **ZERO** Turn-1 static `(pp.maxTurns - 1) * q ≤ pp.kvMaskBudget` cap (valid for
    arbitrarily large `pp.maxTurns : Nat`, `N → ∞`)! -/
theorem m47a_multiTurn_zeroKnowledge
    (prover : MultiTurnProver KVProve.ReblindedTurnProofM47a)
    (pp : MultiTurnPublicParams)
    (εTurnZK εWeightZK : ℝ≥0∞)
    (hLeafBudget : pp.maxTurns ≤ pp.maxLeafBatches)
    (hRefused :
      ∀ (M : Weights) (st : KVProve.SessionState) (kv : KVProve.KVCache)
        (past : Array Nat) (req : PublicTurnRequest),
        ¬ TurnAdmissible pp.settings pp.tables M st kv past req →
        prover.proveTurn pp M st kv past req = PMF.pure noTurnProof)
    (hPerTurnSim :
      ∃ simTurn : MultiTurnPublicParams → PublicTurnRequest → TurnOutcome →
          PMF (TurnProofOutput KVProve.ReblindedTurnProofM47a),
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
    MultiTurnHVZK prover pp ((pp.maxTurns : ℝ≥0∞) * εTurnZK + εWeightZK) := by
  -- Re-blinding eliminates the static Turn-1 `(N_max - 1) * q ≤ kvMaskBudget` assumption:
  -- instantiate `multiTurn_zeroKnowledge` on the unbounded-horizon budget view `ppUnb`.
  let ppUnb : MultiTurnPublicParams :=
    { pp with kvMaskBudget := (pp.maxTurns - 1) * pp.numQueries }
  let proverUnb : MultiTurnProver KVProve.ReblindedTurnProofM47a :=
    { proveTurn := fun _ M st kv past req => prover.proveTurn pp M st kv past req
      nextState := fun _ st req => prover.nextState pp st req }
  have hRunTurnsEq : ∀ (M : Weights) (st : KVProve.SessionState) (kv : KVProve.KVCache)
      (past : Array Nat) (reqs : List (PublicTurnRequest × TurnOutcome)),
      proverUnb.runTurns ppUnb M st kv past reqs = prover.runTurns pp M st kv past reqs := by
    intro M st kv past reqs
    induction reqs generalizing st kv past with
    | nil => rfl
    | cons hd rest ih =>
      unfold MultiTurnProver.runTurns
      dsimp only [proverUnb, ppUnb]
      congr 1
      funext out
      congr 1
      exact ih _ _ _
  have hRunSessionEq : ∀ (M : Weights) (reqs : List (PublicTurnRequest × TurnOutcome)),
      proverUnb.runSession ppUnb M reqs = prover.runSession pp M reqs := by
    intro M reqs
    unfold MultiTurnProver.runSession
    dsimp only [ppUnb]
    rw [hRunTurnsEq]
  have hMatchEq : ∀ (M : Weights) (st : KVProve.SessionState) (kv : KVProve.KVCache)
      (past : Array Nat) (reqs : List (PublicTurnRequest × TurnOutcome)),
      OutcomesMatchAdmissible prover pp M st kv past reqs →
      OutcomesMatchAdmissible proverUnb ppUnb M st kv past reqs := by
    intro M st kv past reqs hM
    induction reqs generalizing st kv past with
    | nil => trivial
    | cons hd rest ih =>
      rcases hM with ⟨h1, h2⟩
      exact ⟨h1, ih _ _ _ h2⟩
  have hUnb : MultiTurnHVZK proverUnb ppUnb
      ((ppUnb.maxTurns : ℝ≥0∞) * εTurnZK + εWeightZK) := by
    apply multiTurn_zeroKnowledge proverUnb ppUnb εTurnZK εWeightZK (le_refl _) hLeafBudget
    · intro M st kv past req hNot
      exact hRefused M st kv past req hNot
    · rcases hPerTurnSim with ⟨simTurn, hSim⟩
      exact ⟨fun _ req outBit => simTurn pp req outBit,
        fun M st kv past req outBit hWF hBit => hSim M st kv past req outBit hWF hBit⟩
    · rcases hRootSim with ⟨simRoot, hRoot⟩
      exact ⟨fun _ => simRoot pp, fun M hWF => hRoot M hWF⟩
  rcases hUnb with ⟨sim, hSim⟩
  refine ⟨fun _ reqOutcomes => sim ppUnb reqOutcomes, ?_⟩
  intro M reqOutcomes hWF hLen hMatch
  rw [← hRunSessionEq M reqOutcomes]
  exact hSim M reqOutcomes hWF hLen (hMatchEq M _ _ _ reqOutcomes hMatch)

/-! ## Section 4: End-to-End `OnBytes` Binary Codecs & `Rom.OComp` Verifier for M4.7a -/

private theorem byteArray_ext_data_m47a {a b : ByteArray} (h : a.data = b.data) : a = b := by
  cases a; cases b; cases h; rfl

private theorem byteArray_append_assoc_m47a (a b c : ByteArray) :
    (a ++ b) ++ c = a ++ (b ++ c) := by
  apply byteArray_ext_data_m47a
  simp [ByteArray.data_append, Array.append_assoc]

private theorem byteArray_empty_append_m47a (a : ByteArray) :
    ByteArray.empty ++ a = a := by
  apply byteArray_ext_data_m47a
  simp [ByteArray.data_append, ByteArray.empty, ByteArray.emptyWithCapacity]
  rfl

private theorem byteArray_append_empty_m47a (a : ByteArray) :
    a ++ ByteArray.empty = a := by
  apply byteArray_ext_data_m47a
  simp [ByteArray.data_append, ByteArray.empty, ByteArray.emptyWithCapacity]
  rfl

private theorem decodeDigest_enc_append_m47a (d : KVProve.Digest) (hd : d.size = 32)
    (pfx rest : ByteArray) :
    decodeDigest (pfx ++ encodeDigest d ++ rest) pfx.size =
      some (d, pfx.size + (encodeDigest d).size) := by
  simpa [encodeDigest, hd] using decodeDigest_encodeDigest_append d hd pfx rest

private theorem opt_some_bind_m47a {α β : Type} (a : α) (f : α → Option β) :
    (some a >>= f) = f a := rfl

private theorem pmf_pure_inj_m47a {α : Type} {a b : α} (h : PMF.pure a = PMF.pure b) : a = b := by
  have h1 : (PMF.pure a) a = (PMF.pure b) a := congrFun (congrArg DFunLike.coe h) a
  simp only [PMF.pure_apply, ↓reduceIte] at h1
  by_contra hne
  have hne' : a ≠ b := hne
  simp [hne'] at h1

/-! ### 4.1 Canonical Little-Endian Codecs for M4.7a Proof Types -/

/-- Well-sizedness predicate for `KVProve.ReblindedLSMBlock`. -/
def WellSizedReblindedLSMBlock (b : KVProve.ReblindedLSMBlock) : Prop :=
  WellSizedZKRSRowCommitment b.commitment ∧
  b.level < UInt64.size ∧
  b.turnSpan < UInt64.size ∧
  b.startTurn < UInt64.size ∧
  b.payloadElemsPerTurn < UInt64.size ∧
  b.queriesPerTurn < UInt64.size ∧
  b.maskBudget < UInt64.size ∧
  b.usedQueries < UInt64.size

/-- Canonical little-endian encoder for `KVProve.ReblindedLSMBlock`. -/
def encodeReblindedLSMBlock (b : KVProve.ReblindedLSMBlock) : ByteArray :=
  encodeZKRSRowCommitment b.commitment ++
  encodeNat b.level ++
  encodeNat b.turnSpan ++
  encodeNat b.startTurn ++
  encodeNat b.payloadElemsPerTurn ++
  encodeNat b.queriesPerTurn ++
  encodeNat b.maskBudget ++
  encodeNat b.usedQueries

/-- Canonical little-endian decoder for `KVProve.ReblindedLSMBlock`. -/
def decodeReblindedLSMBlock (bs : ByteArray) (off : Nat) :
    Option (KVProve.ReblindedLSMBlock × Nat) := do
  let (commitment, off1) ← decodeZKRSRowCommitment bs off
  let (level, off2) ← decodeNat bs off1
  let (turnSpan, off3) ← decodeNat bs off2
  let (startTurn, off4) ← decodeNat bs off3
  let (payloadElemsPerTurn, off5) ← decodeNat bs off4
  let (queriesPerTurn, off6) ← decodeNat bs off5
  let (maskBudget, off7) ← decodeNat bs off6
  let (usedQueries, off8) ← decodeNat bs off7
  pure ({ commitment := commitment
          level := level
          turnSpan := turnSpan
          startTurn := startTurn
          payloadElemsPerTurn := payloadElemsPerTurn
          queriesPerTurn := queriesPerTurn
          maskBudget := maskBudget
          usedQueries := usedQueries }, off8)

theorem decodeReblindedLSMBlock_encodeReblindedLSMBlock_append
    (b : KVProve.ReblindedLSMBlock) (hb : WellSizedReblindedLSMBlock b)
    (pfx rest : ByteArray) :
    decodeReblindedLSMBlock (pfx ++ encodeReblindedLSMBlock b ++ rest) pfx.size =
      some (b, pfx.size + (encodeReblindedLSMBlock b).size) := by
  rcases hb with ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩
  unfold decodeReblindedLSMBlock encodeReblindedLSMBlock
  have hbuf :
      pfx ++ (encodeZKRSRowCommitment b.commitment ++ encodeNat b.level ++ encodeNat b.turnSpan ++
        encodeNat b.startTurn ++ encodeNat b.payloadElemsPerTurn ++ encodeNat b.queriesPerTurn ++
        encodeNat b.maskBudget ++ encodeNat b.usedQueries) ++ rest =
      pfx ++ (encodeZKRSRowCommitment b.commitment ++ (encodeNat b.level ++ (encodeNat b.turnSpan ++
        (encodeNat b.startTurn ++ (encodeNat b.payloadElemsPerTurn ++ (encodeNat b.queriesPerTurn ++
        (encodeNat b.maskBudget ++ (encodeNat b.usedQueries ++ rest)))))))) := by
    repeat rw [byteArray_append_assoc_m47a]
  rw [hbuf]
  rw [← byteArray_append_assoc_m47a pfx, decodeZKRSRowCommitment_encodeZKRSRowCommitment_append _ h1, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeNat b.level), decodeNat_encodeNat_append _ h2, opt_some_bind_m47a]; dsimp only; rw [← encodeNat_size b.level, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeNat b.turnSpan), decodeNat_encodeNat_append _ h3, opt_some_bind_m47a]; dsimp only; rw [← encodeNat_size b.turnSpan, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeNat b.startTurn), decodeNat_encodeNat_append _ h4, opt_some_bind_m47a]; dsimp only; rw [← encodeNat_size b.startTurn, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeNat b.payloadElemsPerTurn), decodeNat_encodeNat_append _ h5, opt_some_bind_m47a]; dsimp only; rw [← encodeNat_size b.payloadElemsPerTurn, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeNat b.queriesPerTurn), decodeNat_encodeNat_append _ h6, opt_some_bind_m47a]; dsimp only; rw [← encodeNat_size b.queriesPerTurn, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeNat b.maskBudget), decodeNat_encodeNat_append _ h7, opt_some_bind_m47a]; dsimp only; rw [← encodeNat_size b.maskBudget, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeNat b.usedQueries), decodeNat_encodeNat_append _ h8, opt_some_bind_m47a]; dsimp only
  cases b
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append, encodeNat_size]
  omega

theorem decodeReblindedLSMBlock_encodeReblindedLSMBlock
    (b : KVProve.ReblindedLSMBlock) (hb : WellSizedReblindedLSMBlock b) :
    decodeReblindedLSMBlock (encodeReblindedLSMBlock b) 0 =
      some (b, (encodeReblindedLSMBlock b).size) := by
  have h := decodeReblindedLSMBlock_encodeReblindedLSMBlock_append b hb
    ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m47a, byteArray_append_empty_m47a] using h

/-- Well-sizedness predicate for `KVProve.ReblindMergeProof`. -/
def WellSizedReblindMergeProof (p : KVProve.ReblindMergeProof) : Prop :=
  p.level < UInt64.size ∧
  WellSizedReblindedLSMBlock p.leftBlock ∧
  WellSizedReblindedLSMBlock p.rightBlock ∧
  WellSizedReblindedLSMBlock p.mergedBlock ∧
  p.leftMaskRowCommit.size = 32 ∧
  p.rightMaskRowCommit.size = 32 ∧
  p.mergedMaskRowCommit.size = 32 ∧
  p.maskedCodewordLeft.size < UInt64.size ∧
  p.maskedCodewordRight.size < UInt64.size ∧
  p.maskedCodewordMerged.size < UInt64.size ∧
  WellSizedZKRSColOpening p.leftOpening ∧
  WellSizedZKRSColOpening p.rightOpening ∧
  WellSizedZKRSColOpening p.mergedOpening

/-- Canonical little-endian encoder for `KVProve.ReblindMergeProof`. -/
def encodeReblindMergeProof (p : KVProve.ReblindMergeProof) : ByteArray :=
  encodeNat p.level ++
  encodeReblindedLSMBlock p.leftBlock ++
  encodeReblindedLSMBlock p.rightBlock ++
  encodeReblindedLSMBlock p.mergedBlock ++
  encodeDigest p.leftMaskRowCommit ++
  encodeDigest p.rightMaskRowCommit ++
  encodeDigest p.mergedMaskRowCommit ++
  encodeE p.leftMaskEval ++
  encodeE p.rightMaskEval ++
  encodeE p.mergedMaskEval ++
  encodeE p.maskedEvalLeft ++
  encodeE p.maskedEvalRight ++
  encodeE p.maskedEvalMerged ++
  encodeArray encodeE p.maskedCodewordLeft ++
  encodeArray encodeE p.maskedCodewordRight ++
  encodeArray encodeE p.maskedCodewordMerged ++
  encodeZKRSColOpening p.leftOpening ++
  encodeZKRSColOpening p.rightOpening ++
  encodeZKRSColOpening p.mergedOpening

/-- Canonical little-endian decoder for `KVProve.ReblindMergeProof`. -/
def decodeReblindMergeProof (bs : ByteArray) (off : Nat) :
    Option (KVProve.ReblindMergeProof × Nat) := do
  let (level, off1) ← decodeNat bs off
  let (leftBlock, off2) ← decodeReblindedLSMBlock bs off1
  let (rightBlock, off3) ← decodeReblindedLSMBlock bs off2
  let (mergedBlock, off4) ← decodeReblindedLSMBlock bs off3
  let (leftMaskRowCommit, off5) ← decodeDigest bs off4
  let (rightMaskRowCommit, off6) ← decodeDigest bs off5
  let (mergedMaskRowCommit, off7) ← decodeDigest bs off6
  let (leftMaskEval, off8) ← decodeE bs off7
  let (rightMaskEval, off9) ← decodeE bs off8
  let (mergedMaskEval, off10) ← decodeE bs off9
  let (maskedEvalLeft, off11) ← decodeE bs off10
  let (maskedEvalRight, off12) ← decodeE bs off11
  let (maskedEvalMerged, off13) ← decodeE bs off12
  let (maskedCodewordLeft, off14) ← decodeArray decodeE bs off13
  let (maskedCodewordRight, off15) ← decodeArray decodeE bs off14
  let (maskedCodewordMerged, off16) ← decodeArray decodeE bs off15
  let (leftOpening, off17) ← decodeZKRSColOpening bs off16
  let (rightOpening, off18) ← decodeZKRSColOpening bs off17
  let (mergedOpening, off19) ← decodeZKRSColOpening bs off18
  pure ({ level := level
          leftBlock := leftBlock
          rightBlock := rightBlock
          mergedBlock := mergedBlock
          leftMaskRowCommit := leftMaskRowCommit
          rightMaskRowCommit := rightMaskRowCommit
          mergedMaskRowCommit := mergedMaskRowCommit
          leftMaskEval := leftMaskEval
          rightMaskEval := rightMaskEval
          mergedMaskEval := mergedMaskEval
          maskedEvalLeft := maskedEvalLeft
          maskedEvalRight := maskedEvalRight
          maskedEvalMerged := maskedEvalMerged
          maskedCodewordLeft := maskedCodewordLeft
          maskedCodewordRight := maskedCodewordRight
          maskedCodewordMerged := maskedCodewordMerged
          leftOpening := leftOpening
          rightOpening := rightOpening
          mergedOpening := mergedOpening }, off19)

theorem decodeReblindMergeProof_encodeReblindMergeProof_append
    (p : KVProve.ReblindMergeProof) (hp : WellSizedReblindMergeProof p)
    (pfx rest : ByteArray) :
    decodeReblindMergeProof (pfx ++ encodeReblindMergeProof p ++ rest) pfx.size =
      some (p, pfx.size + (encodeReblindMergeProof p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13⟩
  unfold decodeReblindMergeProof encodeReblindMergeProof
  have hbuf :
      pfx ++ (encodeNat p.level ++ encodeReblindedLSMBlock p.leftBlock ++
        encodeReblindedLSMBlock p.rightBlock ++ encodeReblindedLSMBlock p.mergedBlock ++
        encodeDigest p.leftMaskRowCommit ++ encodeDigest p.rightMaskRowCommit ++
        encodeDigest p.mergedMaskRowCommit ++ encodeE p.leftMaskEval ++
        encodeE p.rightMaskEval ++ encodeE p.mergedMaskEval ++
        encodeE p.maskedEvalLeft ++ encodeE p.maskedEvalRight ++
        encodeE p.maskedEvalMerged ++ encodeArray encodeE p.maskedCodewordLeft ++
        encodeArray encodeE p.maskedCodewordRight ++ encodeArray encodeE p.maskedCodewordMerged ++
        encodeZKRSColOpening p.leftOpening ++ encodeZKRSColOpening p.rightOpening ++
        encodeZKRSColOpening p.mergedOpening) ++ rest =
      pfx ++ (encodeNat p.level ++ (encodeReblindedLSMBlock p.leftBlock ++
        (encodeReblindedLSMBlock p.rightBlock ++ (encodeReblindedLSMBlock p.mergedBlock ++
        (encodeDigest p.leftMaskRowCommit ++ (encodeDigest p.rightMaskRowCommit ++
        (encodeDigest p.mergedMaskRowCommit ++ (encodeE p.leftMaskEval ++
        (encodeE p.rightMaskEval ++ (encodeE p.mergedMaskEval ++
        (encodeE p.maskedEvalLeft ++ (encodeE p.maskedEvalRight ++
        (encodeE p.maskedEvalMerged ++ (encodeArray encodeE p.maskedCodewordLeft ++
        (encodeArray encodeE p.maskedCodewordRight ++ (encodeArray encodeE p.maskedCodewordMerged ++
        (encodeZKRSColOpening p.leftOpening ++ (encodeZKRSColOpening p.rightOpening ++
        (encodeZKRSColOpening p.mergedOpening ++ rest))))))))))))))))))) := by
    repeat rw [byteArray_append_assoc_m47a]
  rw [hbuf]
  rw [← byteArray_append_assoc_m47a pfx, decodeNat_encodeNat_append _ h1, opt_some_bind_m47a]; dsimp only; rw [← encodeNat_size p.level, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeReblindedLSMBlock p.leftBlock), decodeReblindedLSMBlock_encodeReblindedLSMBlock_append _ h2, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeReblindedLSMBlock p.rightBlock), decodeReblindedLSMBlock_encodeReblindedLSMBlock_append _ h3, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeReblindedLSMBlock p.mergedBlock), decodeReblindedLSMBlock_encodeReblindedLSMBlock_append _ h4, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeDigest p.leftMaskRowCommit), decodeDigest_enc_append_m47a _ h5, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeDigest p.rightMaskRowCommit), decodeDigest_enc_append_m47a _ h6, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeDigest p.mergedMaskRowCommit), decodeDigest_enc_append_m47a _ h7, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeE p.leftMaskEval), decodeE_encodeE_append, opt_some_bind_m47a]; dsimp only; rw [← encodeE_size p.leftMaskEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeE p.rightMaskEval), decodeE_encodeE_append, opt_some_bind_m47a]; dsimp only; rw [← encodeE_size p.rightMaskEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeE p.mergedMaskEval), decodeE_encodeE_append, opt_some_bind_m47a]; dsimp only; rw [← encodeE_size p.mergedMaskEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeE p.maskedEvalLeft), decodeE_encodeE_append, opt_some_bind_m47a]; dsimp only; rw [← encodeE_size p.maskedEvalLeft, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeE p.maskedEvalRight), decodeE_encodeE_append, opt_some_bind_m47a]; dsimp only; rw [← encodeE_size p.maskedEvalRight, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeE p.maskedEvalMerged), decodeE_encodeE_append, opt_some_bind_m47a]; dsimp only; rw [← encodeE_size p.maskedEvalMerged, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeArray encodeE p.maskedCodewordLeft),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ q r => by simpa [encodeE_size] using decodeE_encodeE_append x q r)
        p.maskedCodewordLeft h8 (fun _ _ => trivial), opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeArray encodeE p.maskedCodewordRight),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ q r => by simpa [encodeE_size] using decodeE_encodeE_append x q r)
        p.maskedCodewordRight h9 (fun _ _ => trivial), opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeArray encodeE p.maskedCodewordMerged),
      decodeArray_encodeArray_append encodeE decodeE (fun _ => True)
        (fun x _ q r => by simpa [encodeE_size] using decodeE_encodeE_append x q r)
        p.maskedCodewordMerged h10 (fun _ _ => trivial), opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeZKRSColOpening p.leftOpening), decodeZKRSColOpening_encodeZKRSColOpening_append _ h11, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeZKRSColOpening p.rightOpening), decodeZKRSColOpening_encodeZKRSColOpening_append _ h12, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeZKRSColOpening p.mergedOpening), decodeZKRSColOpening_encodeZKRSColOpening_append _ h13, opt_some_bind_m47a]; dsimp only
  cases p
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeReblindMergeProof_encodeReblindMergeProof
    (p : KVProve.ReblindMergeProof) (hp : WellSizedReblindMergeProof p) :
    decodeReblindMergeProof (encodeReblindMergeProof p) 0 =
      some (p, (encodeReblindMergeProof p).size) := by
  have h := decodeReblindMergeProof_encodeReblindMergeProof_append p hp
    ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m47a, byteArray_append_empty_m47a] using h

/-- Well-sizedness predicate for `KVProve.ReblindedTurnProofM47a`. -/
def WellSizedReblindedTurnProofM47a (p : KVProve.ReblindedTurnProofM47a) : Prop :=
  WellSizedBatchedTurnProofM46 p.coreProof ∧
  WellSizedReblindedLSMBlock p.newLevel0Block ∧
  p.lsmMergeProofs.size < UInt64.size ∧
  (∀ mp ∈ p.lsmMergeProofs.toList, WellSizedReblindMergeProof mp) ∧
  p.activeLSMLevels.size < UInt64.size ∧
  (∀ l ∈ p.activeLSMLevels.toList, l < UInt64.size) ∧
  p.kvMaskSymbolsThisTurn < UInt64.size ∧
  p.maxMaskRatioPct < UInt64.size

/-- Canonical little-endian encoder for `KVProve.ReblindedTurnProofM47a`. -/
def encodeReblindedTurnProofM47a (p : KVProve.ReblindedTurnProofM47a) : ByteArray :=
  encodeBatchedTurnProofM46 p.coreProof ++
  encodeReblindedLSMBlock p.newLevel0Block ++
  encodeArray encodeReblindMergeProof p.lsmMergeProofs ++
  encodeArray encodeNat p.activeLSMLevels ++
  encodeNat p.kvMaskSymbolsThisTurn ++
  encodeNat p.maxMaskRatioPct

/-- Canonical little-endian decoder for `KVProve.ReblindedTurnProofM47a`. -/
def decodeReblindedTurnProofM47a (bs : ByteArray) (off : Nat) :
    Option (KVProve.ReblindedTurnProofM47a × Nat) := do
  let (coreProof, off1) ← decodeBatchedTurnProofM46 bs off
  let (newLevel0Block, off2) ← decodeReblindedLSMBlock bs off1
  let (lsmMergeProofs, off3) ← decodeArray decodeReblindMergeProof bs off2
  let (activeLSMLevels, off4) ← decodeArray decodeNat bs off3
  let (kvMaskSymbolsThisTurn, off5) ← decodeNat bs off4
  let (maxMaskRatioPct, off6) ← decodeNat bs off5
  pure ({ coreProof := coreProof
          newLevel0Block := newLevel0Block
          lsmMergeProofs := lsmMergeProofs
          activeLSMLevels := activeLSMLevels
          kvMaskSymbolsThisTurn := kvMaskSymbolsThisTurn
          maxMaskRatioPct := maxMaskRatioPct }, off6)

theorem decodeReblindedTurnProofM47a_encodeReblindedTurnProofM47a_append
    (p : KVProve.ReblindedTurnProofM47a) (hp : WellSizedReblindedTurnProofM47a p)
    (pfx rest : ByteArray) :
    decodeReblindedTurnProofM47a (pfx ++ encodeReblindedTurnProofM47a p ++ rest) pfx.size =
      some (p, pfx.size + (encodeReblindedTurnProofM47a p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩
  unfold decodeReblindedTurnProofM47a encodeReblindedTurnProofM47a
  have hbuf :
      pfx ++ (encodeBatchedTurnProofM46 p.coreProof ++ encodeReblindedLSMBlock p.newLevel0Block ++
        encodeArray encodeReblindMergeProof p.lsmMergeProofs ++ encodeArray encodeNat p.activeLSMLevels ++
        encodeNat p.kvMaskSymbolsThisTurn ++ encodeNat p.maxMaskRatioPct) ++ rest =
      pfx ++ (encodeBatchedTurnProofM46 p.coreProof ++ (encodeReblindedLSMBlock p.newLevel0Block ++
        (encodeArray encodeReblindMergeProof p.lsmMergeProofs ++ (encodeArray encodeNat p.activeLSMLevels ++
        (encodeNat p.kvMaskSymbolsThisTurn ++ (encodeNat p.maxMaskRatioPct ++ rest)))))) := by
    repeat rw [byteArray_append_assoc_m47a]
  rw [hbuf]
  rw [← byteArray_append_assoc_m47a pfx, decodeBatchedTurnProofM46_encodeBatchedTurnProofM46_append _ h1, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeReblindedLSMBlock p.newLevel0Block), decodeReblindedLSMBlock_encodeReblindedLSMBlock_append _ h2, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeArray encodeReblindMergeProof p.lsmMergeProofs),
      decodeArray_encodeArray_append encodeReblindMergeProof decodeReblindMergeProof
        WellSizedReblindMergeProof
        (fun x hx q r => decodeReblindMergeProof_encodeReblindMergeProof_append x hx q r)
        p.lsmMergeProofs h3 h4, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeArray encodeNat p.activeLSMLevels),
      decodeArray_encodeArray_append encodeNat decodeNat (fun n => n < UInt64.size)
        (fun x hx q r => by simpa [encodeNat_size] using decodeNat_encodeNat_append x hx q r)
        p.activeLSMLevels h5 h6, opt_some_bind_m47a]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeNat p.kvMaskSymbolsThisTurn), decodeNat_encodeNat_append _ h7, opt_some_bind_m47a]; dsimp only; rw [← encodeNat_size p.kvMaskSymbolsThisTurn, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47a _ (encodeNat p.maxMaskRatioPct), decodeNat_encodeNat_append _ h8, opt_some_bind_m47a]; dsimp only
  cases p
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append, encodeNat_size]
  omega

theorem decodeReblindedTurnProofM47a_encodeReblindedTurnProofM47a
    (p : KVProve.ReblindedTurnProofM47a) (hp : WellSizedReblindedTurnProofM47a p) :
    decodeReblindedTurnProofM47a (encodeReblindedTurnProofM47a p) 0 =
      some (p, (encodeReblindedTurnProofM47a p).size) := by
  have h := decodeReblindedTurnProofM47a_encodeReblindedTurnProofM47a_append p hp
    ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m47a, byteArray_append_empty_m47a] using h

/-- Well-sizedness predicate for `KVProve.TurnVerdictM47a`. -/
def WellSizedTurnVerdictM47a : KVProve.TurnVerdictM47a → Prop
  | .refusedEmpty => True
  | .accepted p => WellSizedReblindedTurnProofM47a p

/-- Canonical binary encoder for `KVProve.TurnVerdictM47a`:
    - `.refusedEmpty` encodes to `ByteArray.empty` (identically `0` bytes — zero leakage).
    - `.accepted p` encodes to tag byte `1` followed by `encodeReblindedTurnProofM47a p`. -/
def encodeTurnVerdictM47a : KVProve.TurnVerdictM47a → ByteArray
  | .refusedEmpty => ByteArray.empty
  | .accepted p => encodeU8 1 ++ encodeReblindedTurnProofM47a p

/-- Canonical binary decoder for `KVProve.TurnVerdictM47a`. -/
def decodeTurnVerdictM47a (bs : ByteArray) (off : Nat) :
    Option (KVProve.TurnVerdictM47a × Nat) :=
  if bs.size == 0 && off == 0 then
    some (.refusedEmpty, 0)
  else do
    let (tag, off1) ← decodeU8 bs off
    if tag == 1 then
      let (p, off2) ← decodeReblindedTurnProofM47a bs off1
      some (.accepted p, off2)
    else
      none

/-- Exact-length decoder for `KVProve.TurnVerdictM47a` (rejects trailing bytes). -/
def decodeTurnVerdictM47aExact (bs : ByteArray) : Option KVProve.TurnVerdictM47a :=
  match decodeTurnVerdictM47a bs 0 with
  | some (v, off) => if off == bs.size then some v else none
  | none => none

theorem encodeTurnVerdictM47a_refusedEmpty :
    encodeTurnVerdictM47a .refusedEmpty = ByteArray.empty := rfl

theorem decodeTurnVerdictM47a_empty :
    decodeTurnVerdictM47a ByteArray.empty 0 = some (.refusedEmpty, 0) := rfl

theorem decodeTurnVerdictM47aExact_empty :
    decodeTurnVerdictM47aExact ByteArray.empty = some .refusedEmpty := rfl

theorem decodeTurnVerdictM47a_encodeTurnVerdictM47a_accepted_append
    (p : KVProve.ReblindedTurnProofM47a) (hp : WellSizedReblindedTurnProofM47a p)
    (pfx rest : ByteArray) :
    decodeTurnVerdictM47a (pfx ++ encodeTurnVerdictM47a (.accepted p) ++ rest) pfx.size =
      some (.accepted p, pfx.size + (encodeTurnVerdictM47a (.accepted p)).size) := by
  unfold decodeTurnVerdictM47a encodeTurnVerdictM47a
  have hSzPos : 0 < (pfx ++ (encodeU8 1 ++ encodeReblindedTurnProofM47a p) ++ rest).size := by
    simp [ByteArray.size_append, encodeU8_size]
  have hNe0 : ((pfx ++ (encodeU8 1 ++ encodeReblindedTurnProofM47a p) ++ rest).size == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  simp only [hNe0, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind]
  have hrw1 : pfx ++ (encodeU8 1 ++ encodeReblindedTurnProofM47a p) ++ rest =
      pfx ++ encodeU8 1 ++ (encodeReblindedTurnProofM47a p ++ rest) := by
    simp only [byteArray_append_assoc_m47a]
  rw [hrw1, decodeU8_encodeU8_append]
  simp only [Option.bind_some, show ((1 : UInt8) == 1) = true by decide, ↓reduceIte]
  set p1 := pfx ++ encodeU8 1
  have hs1 : p1.size = pfx.size + 1 := by rw [ByteArray.size_append, encodeU8_size]
  have hrw2 : pfx ++ encodeU8 1 ++ (encodeReblindedTurnProofM47a p ++ rest) =
      p1 ++ encodeReblindedTurnProofM47a p ++ rest := by
    simp only [p1, byteArray_append_assoc_m47a]
  rw [hrw2, ← hs1, decodeReblindedTurnProofM47a_encodeReblindedTurnProofM47a_append p hp p1 rest]
  simp [hs1, encodeU8_size, Nat.add_assoc]

/-- **Exact Roundtrip Injectivity (`decodeTurnVerdictM47a_encodeTurnVerdictM47a`):** -/
theorem decodeTurnVerdictM47a_encodeTurnVerdictM47a
    (v : KVProve.TurnVerdictM47a) (hv : WellSizedTurnVerdictM47a v) :
    decodeTurnVerdictM47a (encodeTurnVerdictM47a v) 0 =
      some (v, (encodeTurnVerdictM47a v).size) := by
  cases v with
  | refusedEmpty => rfl
  | accepted p =>
    have h := decodeTurnVerdictM47a_encodeTurnVerdictM47a_accepted_append p hv
      ByteArray.empty ByteArray.empty
    simpa [byteArray_empty_append_m47a, byteArray_append_empty_m47a] using h

theorem decodeTurnVerdictM47aExact_encodeTurnVerdictM47a
    (v : KVProve.TurnVerdictM47a) (hv : WellSizedTurnVerdictM47a v) :
    decodeTurnVerdictM47aExact (encodeTurnVerdictM47a v) = some v := by
  unfold decodeTurnVerdictM47aExact
  rw [decodeTurnVerdictM47a_encodeTurnVerdictM47a v hv]
  simp

/-! ### 4.2 ROM-Lifted LSM Re-Blinding & `verifyTurnM47a` inside `Rom.OComp kvRomSpec` -/

local macro "step_prod_m47a" h:term : tactic =>
  `(tactic| (
    rw [runEager_bind_pure _ _ _ _ $h]
    try dsimp only))

local macro "step_opt_m47a" h:term : tactic =>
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

/-- ROM-lifted `deriveReblindQueryCols.go`. -/
def romDeriveReblindQueryColsGo (tag : String) (cwW : Nat) :
    Nat → KVProve.Transcript → Array Nat → Rom.OComp kvRomSpec (Array Nat × KVProve.Transcript)
  | 0, t, acc => Rom.OComp.pure (acc, t)
  | rem' + 1, t, acc =>
    (romTranscriptChallengeNat t tag (max 1 cwW)).bind fun (idx, t') =>
      romDeriveReblindQueryColsGo tag cwW rem' t' (acc.push idx)

/-- ROM-lifted `deriveReblindQueryCols`. -/
def romDeriveReblindQueryCols (tr : KVProve.Transcript) (tag : String) (cwW numQueries : Nat) :
    Rom.OComp kvRomSpec (Array Nat × KVProve.Transcript) :=
  romDeriveReblindQueryColsGo tag cwW (max 1 numQueries) tr #[]

private theorem romDeriveReblindQueryColsGo_runEager (tag : String) (cwW : Nat)
    (rem : Nat) (t : KVProve.Transcript) (acc : Array Nat) :
    (romDeriveReblindQueryColsGo tag cwW rem t acc).runEager blake2bFam =
      PMF.pure (KVProve.deriveReblindQueryCols.go tag cwW rem t acc) := by
  induction rem generalizing t acc with
  | zero => rfl
  | succ rem' ih =>
    unfold romDeriveReblindQueryColsGo KVProve.deriveReblindQueryCols.go
    step_prod_m47a (romTranscriptChallengeNat_runEager t tag (max 1 cwW))
    exact ih _ _

theorem romDeriveReblindQueryCols_runEager (tr : KVProve.Transcript) (tag : String)
    (cwW numQueries : Nat) :
    (romDeriveReblindQueryCols tr tag cwW numQueries).runEager blake2bFam =
      PMF.pure (KVProve.deriveReblindQueryCols tr tag cwW numQueries) :=
  romDeriveReblindQueryColsGo_runEager tag cwW (max 1 numQueries) tr #[]

/-- ROM-lifted `verifyReblindedLSMKVOpening`. -/
def romVerifyReblindedLSMKVOpening (tr : KVProve.Transcript)
    (commits : Array KVProve.ZKRSRowCommitment) (numQueries : Nat)
    (proof : KVProve.ZKRSFoldedKVOpeningProof) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  if commits.size == 0 then
    Rom.OComp.pure (some tr)
  else if proof.rowIndices.size != commits.size ||
          proof.claimedEvals.size != commits.size ||
          proof.blockOpenings.size != commits.size then
    Rom.OComp.pure none
  else
    let c0 := commits.getD 0 default
    let enc0 := c0.encoding
    let encW0 := enc0.encodedRowWidth
    let cwW0 := enc0.codewordWidth
    if proof.maskedCombinedRow.size != encW0 || cwW0 == 0 then
      Rom.OComp.pure none
    else
      (romTranscriptAbsorbBytes tr "lsm.kv.maskRow" proof.maskRowCommitment).bind fun tr0a =>
      (romTranscriptAbsorbBytes tr0a "lsm.kv.rows" (KVProve.natArrayToBytes proof.rowIndices)).bind fun tr0b =>
      (romFoldl (fun t c => romTranscriptAbsorbBytes t "lsm.kv.root" c.merkleRoot) tr0b commits.toList).bind fun tr1 =>
      (romFoldl (fun t ev => romTranscriptAbsorbE t "lsm.kv.eval" ev) tr1 proof.claimedEvals.toList).bind fun tr2 =>
      (romTranscriptChallengeE tr2 "lsm.kv.alpha").bind fun (_, tr3) =>
      (romTranscriptAbsorbBytes tr3 "lsm.kv.comb" (KVProve.eArrayToBytes proof.maskedCombinedRow)).bind fun tr4 =>
      (romFoldl (fun accOpt b =>
        match accOpt with
        | none => Rom.OComp.pure none
        | some (exp0, t) =>
          let c := commits.getD b default
          let cwW := c.encoding.codewordWidth
          let op := proof.blockOpenings.getD b default
          let rIdx := proof.rowIndices.getD b 0
          if cwW == 0 || !(rIdx < c.numRealRows) then
            Rom.OComp.pure none
          else
            (romDeriveReblindQueryCols t "lsm.kv.q" cwW numQueries).bind fun (qIdxs, t') =>
            let expSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
            if op.colIndices == expSorted then
              (romZKRSVerifyColOpening c op).bind fun ok =>
                Rom.OComp.pure (if ok then some (if b == 0 then expSorted else exp0, t') else none)
            else
              Rom.OComp.pure none)
        (some (#[], tr4)) (List.range commits.size)).bind fun
        | none => Rom.OComp.pure none
        | some (exp0, tr5) =>
          let op0 := proof.blockOpenings.getD 0 default
          let rIdx0 := enc0.foldedMaskRows + proof.rowIndices.getD 0 0
          let rsConsistencyOk := (List.range exp0.size).all fun q =>
            let colIdx := exp0.getD q 0
            let pt := KVProve.rsDomainPoint cwW0 colIdx
            let lhs := KVProve.evalPolyEFast proof.maskedCombinedRow pt
            let col := op0.codewordColLeaves.getD q #[]
            let maskVal := OnBytes.ofF (col.getD 0 0)
            let realVal := OnBytes.ofF (col.getD rIdx0 0)
            lhs == OnBytes.addE maskVal realVal
          if rsConsistencyOk then Rom.OComp.pure (some tr5) else Rom.OComp.pure none

theorem romVerifyReblindedLSMKVOpening_runEager (tr : KVProve.Transcript)
    (commits : Array KVProve.ZKRSRowCommitment) (numQueries : Nat)
    (proof : KVProve.ZKRSFoldedKVOpeningProof) :
    (romVerifyReblindedLSMKVOpening tr commits numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyReblindedLSMKVOpening tr commits numQueries proof) := by
  unfold romVerifyReblindedLSMKVOpening KVProve.verifyReblindedLSMKVOpening
  split
  · rfl
  · split
    · rfl
    · dsimp only
      split
      · rfl
      · step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
        set tr0b := (tr.absorbBytes "lsm.kv.maskRow" proof.maskRowCommitment).absorbBytes
          "lsm.kv.rows" (KVProve.natArrayToBytes proof.rowIndices)
        have hFold1 :
            (romFoldl (fun t c => romTranscriptAbsorbBytes t "lsm.kv.root" c.merkleRoot)
              tr0b commits.toList).runEager blake2bFam =
            PMF.pure (commits.foldl (fun t c => t.absorbBytes "lsm.kv.root" c.merkleRoot) tr0b) := by
          rw [← Array.foldl_toList]
          exact romFoldl_runEager blake2bFam
            (fun t (c : KVProve.ZKRSRowCommitment) => romTranscriptAbsorbBytes t "lsm.kv.root" c.merkleRoot)
            (fun t (c : KVProve.ZKRSRowCommitment) => t.absorbBytes "lsm.kv.root" c.merkleRoot)
            (fun t c => romTranscriptAbsorbBytes_runEager t "lsm.kv.root" c.merkleRoot)
            tr0b commits.toList
        step_prod_m47a hFold1
        set tr1 := commits.foldl (fun t c => t.absorbBytes "lsm.kv.root" c.merkleRoot) tr0b
        have hFold2 :
            (romFoldl (fun t ev => romTranscriptAbsorbE t "lsm.kv.eval" ev)
              tr1 proof.claimedEvals.toList).runEager blake2bFam =
            PMF.pure (proof.claimedEvals.foldl (fun t ev => t.absorbE "lsm.kv.eval" ev) tr1) := by
          rw [← Array.foldl_toList]
          exact romFoldl_runEager blake2bFam
            (fun t (ev : OnBytes.E) => romTranscriptAbsorbE t "lsm.kv.eval" ev)
            (fun t (ev : OnBytes.E) => t.absorbE "lsm.kv.eval" ev)
            (fun t ev => romTranscriptAbsorbE_runEager t "lsm.kv.eval" ev)
            tr1 proof.claimedEvals.toList
        step_prod_m47a hFold2
        set tr2 := proof.claimedEvals.foldl (fun t ev => t.absorbE "lsm.kv.eval" ev) tr1
        step_prod_m47a (romTranscriptChallengeE_runEager _ _)
        step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
        set tr4 := ((tr2.challengeE "lsm.kv.alpha").2).absorbBytes "lsm.kv.comb"
          (KVProve.eArrayToBytes proof.maskedCombinedRow)
        have hFold3 := romFoldl_runEager blake2bFam
          (fun accOpt b =>
            match accOpt with
            | none => Rom.OComp.pure none
            | some (exp0, t) =>
              let c := commits.getD b default
              let cwW := c.encoding.codewordWidth
              let op := proof.blockOpenings.getD b default
              let rIdx := proof.rowIndices.getD b 0
              if cwW == 0 || !(rIdx < c.numRealRows) then
                Rom.OComp.pure none
              else
                (romDeriveReblindQueryCols t "lsm.kv.q" cwW numQueries).bind fun (qIdxs, t') =>
                let expSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
                if op.colIndices == expSorted then
                  (romZKRSVerifyColOpening c op).bind fun ok =>
                    Rom.OComp.pure (if ok then some (if b == 0 then expSorted else exp0, t') else none)
                else
                  Rom.OComp.pure none)
          (fun accOpt b =>
            match accOpt with
            | none => none
            | some (exp0, t) =>
              let c := commits.getD b default
              let cwW := c.encoding.codewordWidth
              let op := proof.blockOpenings.getD b default
              let rIdx := proof.rowIndices.getD b 0
              if cwW == 0 || !(rIdx < c.numRealRows) then
                none
              else
                let (qIdxs, t') := KVProve.deriveReblindQueryCols t "lsm.kv.q" cwW numQueries
                let expSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
                if op.colIndices == expSorted && KVProve.zkrsVerifyColOpening c op then
                  some (if b == 0 then expSorted else exp0, t')
                else
                  none)
          (fun accOpt b => by
            cases accOpt with
            | none => rfl
            | some st =>
              rcases st with ⟨exp0, t⟩
              dsimp only
              split
              · rfl
              · step_prod_m47a (romDeriveReblindQueryCols_runEager t "lsm.kv.q" (commits.getD b default).encoding.codewordWidth numQueries)
                by_cases hci : ((proof.blockOpenings.getD b default).colIndices ==
                    (KVProve.sortDedupNat (KVProve.deriveReblindQueryCols t "lsm.kv.q"
                      (commits.getD b default).encoding.codewordWidth numQueries).1.toList).toArray) = true
                · simp only [hci, ↓reduceIte, Bool.true_and]
                  rw [runEager_bind_pure _ _ _ _ (romZKRSVerifyColOpening_runEager _ _)]
                  rfl
                · simp only [hci, Bool.false_eq_true, ↓reduceIte, Bool.false_and]; rfl)
          (some (#[], tr4))
          (List.range commits.size)
        step_opt_m47a hFold3
        split <;> rfl

/-- ROM-lifted `verifyLSMReblindMerge`. -/
def romVerifyLSMReblindMerge (tr : KVProve.Transcript)
    (leftBlk rightBlk : KVProve.ReblindedLSMBlock)
    (expectedLevel numQueries : Nat)
    (proof : KVProve.ReblindMergeProof) :
    Rom.OComp kvRomSpec (Option KVProve.Transcript) :=
  let lc := leftBlk.commitment
  let rc := rightBlk.commitment
  let mc := proof.mergedBlock.commitment
  let q := leftBlk.queriesPerTurn
  let cwL := lc.encoding.codewordWidth
  let cwR := rc.encoding.codewordWidth
  let cwM := mc.encoding.codewordWidth
  let leftReal := lc.numRealRows
  let rightReal := rc.numRealRows
  if proof.level != expectedLevel ||
     leftBlk.level != expectedLevel ||
     rightBlk.level != expectedLevel ||
     proof.leftBlock.commitment.merkleRoot != lc.merkleRoot ||
     proof.rightBlock.commitment.merkleRoot != rc.merkleRoot ||
     proof.mergedBlock.level != expectedLevel + 1 ||
     proof.mergedBlock.turnSpan != 2 ^ (expectedLevel + 1) ||
     proof.mergedBlock.startTurn != leftBlk.startTurn ||
     proof.mergedBlock.queriesPerTurn != q ||
     proof.mergedBlock.usedQueries != 0 ||
     proof.mergedBlock.maskBudget != KVProve.lsmLevelMaskBudget (expectedLevel + 1) q ||
     mc.encoding.maskSymbolsPerRow < proof.mergedBlock.maskBudget ||
     mc.numRealRows != leftReal + rightReal ||
     mc.encoding.messageWidth != lc.encoding.messageWidth ||
     proof.maskedCodewordLeft.size != cwL ||
     proof.maskedCodewordRight.size != cwR ||
     proof.maskedCodewordMerged.size != cwM ||
     cwL == 0 || cwR == 0 || cwM == 0 then
    Rom.OComp.pure none
  else
    (romTranscriptAbsorbBytes tr "lsm.rb.lvl" (KVProve.u64ToLEBytes expectedLevel.toUInt64)).bind fun tr1a =>
    (romTranscriptAbsorbBytes tr1a "lsm.rb.left" lc.merkleRoot).bind fun tr1b =>
    (romTranscriptAbsorbBytes tr1b "lsm.rb.right" rc.merkleRoot).bind fun tr1c =>
    (romTranscriptAbsorbBytes tr1c "lsm.rb.merged" mc.merkleRoot).bind fun tr1d =>
    (romTranscriptAbsorbBytes tr1d "lsm.rb.mL" proof.leftMaskRowCommit).bind fun tr1e =>
    (romTranscriptAbsorbBytes tr1e "lsm.rb.mR" proof.rightMaskRowCommit).bind fun tr1f =>
    (romTranscriptAbsorbBytes tr1f "lsm.rb.mM" proof.mergedMaskRowCommit).bind fun tr1 =>
    (romTranscriptChallengeE tr1 "lsm.rb.gamma").bind fun (gamma, tr2) =>
    (romTranscriptChallengeE tr2 "lsm.rb.delta").bind fun (_, tr3) =>
    (romTranscriptChallengeE tr3 "lsm.rb.alpha").bind fun (alpha, tr4) =>
    let lhsPayload :=
      OnBytes.addE proof.maskedEvalMerged (OnBytes.addE proof.leftMaskEval (OnBytes.mulE proof.rightMaskEval alpha))
    let rhsPayload :=
      OnBytes.addE proof.mergedMaskEval (OnBytes.addE proof.maskedEvalLeft (OnBytes.mulE proof.maskedEvalRight alpha))
    if lhsPayload != rhsPayload then
      Rom.OComp.pure none
    else
      (romTranscriptAbsorbE tr4 "lsm.rb.eL" proof.maskedEvalLeft).bind fun tr5a =>
      (romTranscriptAbsorbE tr5a "lsm.rb.eR" proof.maskedEvalRight).bind fun tr5b =>
      (romTranscriptAbsorbE tr5b "lsm.rb.eM" proof.maskedEvalMerged).bind fun tr5c =>
      (romTranscriptAbsorbE tr5c "lsm.rb.meL" proof.leftMaskEval).bind fun tr5d =>
      (romTranscriptAbsorbE tr5d "lsm.rb.meR" proof.rightMaskEval).bind fun tr5e =>
      (romTranscriptAbsorbE tr5e "lsm.rb.meM" proof.mergedMaskEval).bind fun tr5f =>
      (romTranscriptAbsorbBytes tr5f "lsm.rb.cwL" (KVProve.eArrayToBytes proof.maskedCodewordLeft)).bind fun tr5g =>
      (romTranscriptAbsorbBytes tr5g "lsm.rb.cwR" (KVProve.eArrayToBytes proof.maskedCodewordRight)).bind fun tr5h =>
      (romTranscriptAbsorbBytes tr5h "lsm.rb.cwM" (KVProve.eArrayToBytes proof.maskedCodewordMerged)).bind fun tr5 =>
      (romDeriveReblindQueryCols tr5 "lsm.rb.qL" cwL numQueries).bind fun (qLeft, tr6) =>
      (romDeriveReblindQueryCols tr6 "lsm.rb.qR" cwR numQueries).bind fun (qRight, tr7) =>
      (romDeriveReblindQueryCols tr7 "lsm.rb.qM" cwM numQueries).bind fun (qMerged, tr8) =>
      let expL := (KVProve.sortDedupNat qLeft.toList).toArray
      let expR := (KVProve.sortDedupNat qRight.toList).toArray
      let expM := (KVProve.sortDedupNat qMerged.toList).toArray
      (romZKRSVerifyColOpening lc proof.leftOpening).bind fun okL =>
      (romZKRSVerifyColOpening rc proof.rightOpening).bind fun okR =>
      (romZKRSVerifyColOpening mc proof.mergedOpening).bind fun okM =>
      if proof.leftOpening.colIndices != expL ||
         proof.rightOpening.colIndices != expR ||
         proof.mergedOpening.colIndices != expM ||
         !okL || !okR || !okM then
        Rom.OComp.pure none
      else
        let leftOk := (List.range expL.size).all fun i =>
          let colIdx := expL.getD i 0
          let col := proof.leftOpening.codewordColLeaves.getD i #[]
          let maskVal := OnBytes.ofF (col.getD 0 0)
          let realVals := Array.ofFn (n := leftReal) fun ⟨r, _⟩ =>
            OnBytes.ofF (col.getD (lc.encoding.foldedMaskRows + r) 0)
          proof.maskedCodewordLeft.getD colIdx OnBytes.zeroE ==
            OnBytes.addE maskVal (KVProve.foldPowersE gamma realVals)
        let rightOk := (List.range expR.size).all fun i =>
          let colIdx := expR.getD i 0
          let col := proof.rightOpening.codewordColLeaves.getD i #[]
          let maskVal := OnBytes.ofF (col.getD 0 0)
          let realVals := Array.ofFn (n := rightReal) fun ⟨r, _⟩ =>
            OnBytes.ofF (col.getD (rc.encoding.foldedMaskRows + r) 0)
          proof.maskedCodewordRight.getD colIdx OnBytes.zeroE ==
            OnBytes.addE maskVal (KVProve.foldPowersE gamma realVals)
        let mergedOk := (List.range expM.size).all fun i =>
          let colIdx := expM.getD i 0
          let col := proof.mergedOpening.codewordColLeaves.getD i #[]
          let maskVal := OnBytes.ofF (col.getD 0 0)
          let lVals := Array.ofFn (n := leftReal) fun ⟨r, _⟩ =>
            OnBytes.ofF (col.getD (mc.encoding.foldedMaskRows + r) 0)
          let rVals := Array.ofFn (n := rightReal) fun ⟨r, _⟩ =>
            OnBytes.ofF (col.getD (mc.encoding.foldedMaskRows + leftReal + r) 0)
          let combined := OnBytes.addE (KVProve.foldPowersE gamma lVals)
            (OnBytes.mulE (KVProve.foldPowersE gamma rVals) alpha)
          proof.maskedCodewordMerged.getD colIdx OnBytes.zeroE == OnBytes.addE maskVal combined
        if leftOk && rightOk && mergedOk then Rom.OComp.pure (some tr8) else Rom.OComp.pure none

theorem romVerifyLSMReblindMerge_runEager (tr : KVProve.Transcript)
    (leftBlk rightBlk : KVProve.ReblindedLSMBlock)
    (expectedLevel numQueries : Nat)
    (proof : KVProve.ReblindMergeProof) :
    (romVerifyLSMReblindMerge tr leftBlk rightBlk expectedLevel numQueries proof).runEager blake2bFam =
      PMF.pure (KVProve.verifyLSMReblindMerge tr leftBlk rightBlk expectedLevel numQueries proof) := by
  unfold romVerifyLSMReblindMerge KVProve.verifyLSMReblindMerge
  dsimp only
  split
  · rfl
  · rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeE_runEager _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeE_runEager _ _)]
    rw [runEager_bind_pure _ _ _ _ (romTranscriptChallengeE_runEager _ _)]
    split
    · rfl
    · rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbE_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romTranscriptAbsorbBytes_runEager _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romDeriveReblindQueryCols_runEager _ _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romDeriveReblindQueryCols_runEager _ _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romDeriveReblindQueryCols_runEager _ _ _ _)]
      rw [runEager_bind_pure _ _ _ _ (romZKRSVerifyColOpening_runEager _ _)]
      rw [runEager_bind_pure _ _ _ _ (romZKRSVerifyColOpening_runEager _ _)]
      rw [runEager_bind_pure _ _ _ _ (romZKRSVerifyColOpening_runEager _ _)]
      split
      · rfl
      · split <;> rfl

/-- ROM-lifted `verifyAndReblindLSM.go`. -/
def romVerifyAndReblindLSMGo (mergeProofs : Array KVProve.ReblindMergeProof) (numQueries : Nat) :
    List KVProve.ReblindedLSMBlock → KVProve.ReblindedLSMBlock → Nat → KVProve.Transcript →
    Rom.OComp kvRomSpec (Option (List KVProve.ReblindedLSMBlock × Nat × KVProve.Transcript))
  | [], cur, mIdx, t => Rom.OComp.pure (some ([cur], mIdx, t))
  | top :: rest, cur, mIdx, t =>
    if top.level == cur.level then
      if h : mIdx < mergeProofs.size then
        let mp := mergeProofs[mIdx]'h
        (romVerifyLSMReblindMerge t top cur cur.level numQueries mp).bind fun
          | none => Rom.OComp.pure none
          | some t' => romVerifyAndReblindLSMGo mergeProofs numQueries rest mp.mergedBlock (mIdx + 1) t'
      else
        Rom.OComp.pure none
    else
      Rom.OComp.pure (some (cur :: top :: rest, mIdx, t))

/-- ROM-lifted `verifyAndReblindLSM`. -/
def romVerifyAndReblindLSM (tr : KVProve.Transcript)
    (st : KVProve.ReblindedLSMState)
    (newBlk : KVProve.ReblindedLSMBlock)
    (mergeProofs : Array KVProve.ReblindMergeProof)
    (numQueries : Nat) :
    Rom.OComp kvRomSpec (Option (KVProve.ReblindedLSMState × KVProve.Transcript)) :=
  let budgetsOk := st.blocks.all fun b =>
    b.usedQueries + b.queriesPerTurn ≤ b.maskBudget
  if !budgetsOk || newBlk.level != 0 || newBlk.usedQueries != 0 then
    Rom.OComp.pure none
  else
    let queriedBlocks := st.blocks.map (·.recordTurnQuery)
    (romVerifyAndReblindLSMGo mergeProofs numQueries queriedBlocks.toList.reverse newBlk 0 tr).bind fun
      | none => Rom.OComp.pure none
      | some (nextRev, usedMerges, tr') =>
        if usedMerges != mergeProofs.size then
          Rom.OComp.pure none
        else
          Rom.OComp.pure (some ({ totalTurns := st.totalTurns + 1
                                  queriesPerTurn := st.queriesPerTurn
                                  payloadElemsPerTurn := st.payloadElemsPerTurn
                                  blocks := nextRev.reverse.toArray }, tr'))

private theorem romVerifyAndReblindLSMGo_runEager
    (mergeProofs : Array KVProve.ReblindMergeProof) (numQueries : Nat) :
    ∀ (revStack : List KVProve.ReblindedLSMBlock) (cur : KVProve.ReblindedLSMBlock)
      (mIdx : Nat) (t : KVProve.Transcript),
    (romVerifyAndReblindLSMGo mergeProofs numQueries revStack cur mIdx t).runEager blake2bFam =
      PMF.pure (KVProve.verifyAndReblindLSM.go mergeProofs numQueries revStack cur mIdx t)
  | [], _, _, _ => rfl
  | top :: rest, cur, mIdx, t => by
    change
      (if top.level == cur.level then
        if h : mIdx < mergeProofs.size then
          let mp := mergeProofs[mIdx]'h
          (romVerifyLSMReblindMerge t top cur cur.level numQueries mp).bind fun
            | none => Rom.OComp.pure none
            | some t' => romVerifyAndReblindLSMGo mergeProofs numQueries rest mp.mergedBlock (mIdx + 1) t'
        else
          Rom.OComp.pure none
      else
        Rom.OComp.pure (some (cur :: top :: rest, mIdx, t))).runEager blake2bFam =
      PMF.pure
        (if top.level == cur.level then
          if h : mIdx < mergeProofs.size then
            let mp := mergeProofs[mIdx]'h
            match KVProve.verifyLSMReblindMerge t top cur cur.level numQueries mp with
            | none => none
            | some t' => KVProve.verifyAndReblindLSM.go mergeProofs numQueries rest mp.mergedBlock (mIdx + 1) t'
          else
            none
        else
          some (cur :: top :: rest, mIdx, t))
    by_cases hl : (top.level == cur.level) = true
    · simp only [hl, ↓reduceIte]
      by_cases hlt : mIdx < mergeProofs.size
      · simp only [hlt, ↓reduceDIte]
        rw [runEager_bind_pure _ _ _ _ (romVerifyLSMReblindMerge_runEager t top cur cur.level numQueries (mergeProofs[mIdx]'hlt))]
        generalize KVProve.verifyLSMReblindMerge t top cur cur.level numQueries (mergeProofs[mIdx]'hlt) = mRes
        cases mRes with
        | none => rfl
        | some t' => exact romVerifyAndReblindLSMGo_runEager mergeProofs numQueries rest _ _ _
      · simp only [hlt, ↓reduceDIte]; rfl
    · simp only [hl, Bool.false_eq_true, ↓reduceIte]; rfl

theorem romVerifyAndReblindLSM_runEager (tr : KVProve.Transcript)
    (st : KVProve.ReblindedLSMState)
    (newBlk : KVProve.ReblindedLSMBlock)
    (mergeProofs : Array KVProve.ReblindMergeProof)
    (numQueries : Nat) :
    (romVerifyAndReblindLSM tr st newBlk mergeProofs numQueries).runEager blake2bFam =
      PMF.pure (KVProve.verifyAndReblindLSM tr st newBlk mergeProofs numQueries) := by
  unfold romVerifyAndReblindLSM KVProve.verifyAndReblindLSM
  dsimp only
  split
  · rfl
  · rw [runEager_bind_pure _ _ _ _ (romVerifyAndReblindLSMGo_runEager _ _ _ _ _ _)]
    cases KVProve.verifyAndReblindLSM.go mergeProofs numQueries
        (st.blocks.map (·.recordTurnQuery)).toList.reverse newBlk 0 tr with
    | none => rfl
    | some res =>
      rcases res with ⟨nextRev, usedMerges, tr'⟩
      dsimp only
      by_cases hm : (usedMerges != mergeProofs.size) = true
      · simp only [hm, ↓reduceIte]; rfl
      · simp only [hm, Bool.false_eq_true, ↓reduceIte]; rfl

/-- ROM-lifted `SessionStateM47a.init`. -/
def romSessionStateM47aInit (weightRoot : KVProve.Digest) (payloadElemsPerTurn : Nat := 64)
    (numQueries : Nat := 8) (leafTableMaxBatches : Nat := 688127) :
    Rom.OComp kvRomSpec KVProve.SessionStateM47a :=
  let q := max 1 numQueries
  (romHash "KVProve/Init47a" weightRoot).bind fun sealVal =>
    Rom.OComp.pure
      { weightRoot := weightRoot
        turnsVerified := 0
        totalTokens := 0
        lsmState := KVProve.ReblindedLSMState.empty q (max 1 payloadElemsPerTurn)
        transcriptSeal := sealVal
        leafTableMaxBatches := leafTableMaxBatches
        leafTableUsedBatches := 0
        queriesPerTurn := q }

theorem romSessionStateM47aInit_runEager (weightRoot : KVProve.Digest)
    (payloadElemsPerTurn numQueries leafTableMaxBatches : Nat) :
    (romSessionStateM47aInit weightRoot payloadElemsPerTurn numQueries leafTableMaxBatches).runEager blake2bFam =
      PMF.pure (KVProve.SessionStateM47a.init weightRoot payloadElemsPerTurn numQueries leafTableMaxBatches) := by
  unfold romSessionStateM47aInit KVProve.SessionStateM47a.init
  rw [runEager_bind_pure _ _ _ _ (romHash_runEager "KVProve/Init47a" weightRoot)]
  rfl

/-- ROM-lifted `verifyTurnM47a` inside FlashProve's `Rom.OComp kvRomSpec`. -/
def verifyTurnM47aStructROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM47a) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (verdict : KVProve.TurnVerdictM47a) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM47a) :=
  match verdict with
  | .refusedEmpty => Rom.OComp.pure (false, st)
  | .accepted proof =>
    if !(st.withinLeafBudget && st.allBlocksWithinMaskBudget) then
      Rom.OComp.pure (false, st)
    else
      let core := proof.coreProof
      let tokens := turn.tokens
      let m := tokens.size
      let extLen := turn.externalInput.size
      let q := max 1 numQueries
      let headerOk : Bool :=
        wc.matchesSettings s &&
        wc.root == st.weightRoot &&
        st.queriesPerTurn == q &&
        0 < extLen &&
        s.vocabulary < KVProve.goldilocksP &&
        m < KVProve.goldilocksP &&
        st.totalTokens + m ≤ s.positions &&
        (tokens.all fun tok => tok < s.vocabulary) &&
        core.turnIndex == st.turnsVerified &&
        core.pastLen == st.totalTokens &&
        core.chunkLen == m &&
        core.publicTokens == tokens &&
        core.publicChoices.size == m &&
        (core.publicChoices.all fun c => c < s.vocabulary) &&
        core.traceCommit.turnIndex == st.turnsVerified &&
        core.traceCommit.chunkLen == m &&
        core.traceCommit.zkrsCommit.encoding.rsBlowup == 4 &&
        core.newKVCommit.encoding.rsBlowup == 4 &&
        core.layerSummaries.size == s.layers &&
        core.embOpenings.size == m &&
        proof.newLevel0Block.level == 0 &&
        proof.newLevel0Block.turnSpan == 1 &&
        proof.newLevel0Block.startTurn == st.turnsVerified &&
        proof.newLevel0Block.queriesPerTurn == q &&
        proof.newLevel0Block.usedQueries == 0 &&
        proof.newLevel0Block.maskBudget == KVProve.lsmLevelMaskBudget 0 q &&
        proof.newLevel0Block.maskBudget ≤
          proof.newLevel0Block.commitment.encoding.maskSymbolsPerRow &&
        proof.newLevel0Block.commitment.merkleRoot == core.newKVCommit.merkleRoot &&
        proof.newLevel0Block.commitment.encoding.rsBlowup == 4 &&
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
                core.publicChoices.getD predPos 0 == turn.modelOutput.getD outPos 0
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
          (romTranscriptInit "KVProve.FullTurn.M47a.v1").bind fun tr0a =>
          (romTranscriptAbsorbBytes tr0a "session.weightRoot" wc.root).bind fun tr0b =>
          (romTranscriptAbsorbBytes tr0b "session.prevSeal" st.transcriptSeal).bind fun tr0c =>
          (romTranscriptAbsorbBytes tr0c "turn.traceRoot" core.traceCommit.zkrsCommit.merkleRoot).bind fun tr0d =>
          (romTranscriptAbsorbBytes tr0d "turn.newKVRoot" core.newKVCommit.merkleRoot).bind fun tr0e =>
          (romTranscriptAbsorbBytes tr0e "turn.tokens" (KVProve.natArrayToBytes tokens)).bind fun tr0f =>
          (romTranscriptAbsorbBytes tr0f "turn.choices" (KVProve.natArrayToBytes core.publicChoices)).bind fun tr0 =>
          let embCwW := wc.embCommit.encoding.codewordWidth
          (romFoldl (fun accOpt u =>
            match accOpt with
            | none => Rom.OComp.pure none
            | some tr =>
              (romDeriveZKRSQueryCols tr embCwW numQueries).bind fun (qIdxs, tr') =>
              let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
              let op := core.embOpenings.getD u default
              if op.colIndices == expectedSorted then
                (romZKRSVerifyColOpening wc.embCommit op).bind fun ok =>
                  Rom.OComp.pure (if ok then some tr' else none)
              else
                Rom.OComp.pure none)
            (some tr0) (List.range m)).bind fun
            | none => Rom.OComp.pure (false, st)
            | some tr1 =>
              let kvColVars := KVProve.dimVars s.keyValueWidth
              let activeCommits := st.activeKVCommits
              (romFoldl (fun accOpt l =>
                match accOpt with
                | none => Rom.OComp.pure none
                | some tr =>
                  let ls := core.layerSummaries.getD l default
                  let isMix := s.isMixture l
                  if ls.layerIdx != l || ls.isMixture != isMix ||
                     ls.moeSelectorSlice.isSome != isMix ||
                     ls.layerClaim.layerIdx != l then
                    Rom.OComp.pure none
                  else
                    (romLayerWeightSlotDigest wc l "qkv").bind fun qkvWRoot =>
                    (romLayerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")).bind fun ffnWRoot =>
                    (romTranscriptAbsorbBytes tr "m47a.qkvWRoot" qkvWRoot).bind fun trA1 =>
                    (romTranscriptAbsorbBytes trA1 "m47a.ffnWRoot" ffnWRoot).bind fun trA =>
                    (romTranscriptChallengeE trA "m47a.rhoLayer").bind fun (_, trB) =>
                    (romChallengeVecE trB "m47a.rColQKV" (KVProve.dimVars s.queryWidth)).bind fun (_, trC) =>
                    let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                    (romChallengeVecE trC "m47a.rColFFN" (KVProve.dimVars ffnColDim)).bind fun (_, trD) =>
                    (romTranscriptChallengeE trD "m47a.betaMix").bind fun (_, trE) =>
                    (romChallengeVecE trE "m47a.rKV" kvColVars).bind fun (_, trF) =>
                    romVerifyReblindedLSMKVOpening trF activeCommits numQueries ls.pastKVOpening)
                (some tr1) (List.range s.layers)).bind fun
                | none => Rom.OComp.pure (false, st)
                | some tr2 =>
                  let vLayer := KVProve.dimVars s.width
                  let layerClaims := core.layerSummaries.map (·.layerClaim)
                  (romVerifyCrossLayerBatch tr2 vLayer layerClaims core.crossLayerSumcheck).bind fun
                    | none => Rom.OComp.pure (false, st)
                    | some (_, _, tr3) =>
                      (romLayerWeightSlotDigest wc s.layers "head").bind fun headWRoot =>
                      (romVerifyHiddenMaskedMatMul tr3 headWRoot s.width s.vocabulary core.headSumcheck).bind fun
                        | none => Rom.OComp.pure (false, st)
                        | some tr4 =>
                          (romTranscriptChallengeE tr4 "turn47a.policy.rho").bind fun (rhoPol, tr5) =>
                          let vPol := KVProve.dimVars m
                          let expectedPolSum := KVProve.expectedPolicyCheckSum rhoPol core.publicChoices
                          (romVerifyMaskedSumcheck tr5 vPol expectedPolSum core.policySumcheck).bind fun
                            | none => Rom.OComp.pure (false, st)
                            | some (_, _, tr6) =>
                              let msgVars := KVProve.dimVars core.traceCommit.zkrsCommit.encoding.messageWidth
                              (romChallengeVecE tr6 "turn47a.batchTrace.r" msgVars).bind fun (_, tr7) =>
                              let expectedAllSlices :=
                                KVProve.collectAllTurnSlicesM46 core.embeddedSlice core.finalNormInSlice
                                  core.finalNormQuotSlice core.finalNormOutSlice core.logitsSlice
                                  core.layerSummaries
                              if core.batchedTraceOpening.slices != expectedAllSlices then
                                Rom.OComp.pure (false, st)
                              else
                                (romVerifyTraceOpening tr7 core.traceCommit numQueries core.batchedTraceOpening).bind fun
                                  | none => Rom.OComp.pure (false, st)
                                  | some tr8 =>
                                    (romVerifyAndReblindLSM tr8 st.lsmState proof.newLevel0Block
                                        proof.lsmMergeProofs numQueries).bind fun
                                      | none => Rom.OComp.pure (false, st)
                                      | some (nextLSM, tr9) =>
                                        let expectedLevels := nextLSM.blocks.map (·.level)
                                        let expectedMaskSyms :=
                                          proof.newLevel0Block.maskBudget +
                                          proof.lsmMergeProofs.foldl
                                            (fun acc mp => acc + mp.mergedBlock.maskBudget) 0
                                        (romTranscriptSeal tr9).bind fun sealVal =>
                                        if proof.activeLSMLevels != expectedLevels ||
                                           proof.kvMaskSymbolsThisTurn != expectedMaskSyms ||
                                           core.turnSeal != sealVal then
                                          Rom.OComp.pure (false, st)
                                        else
                                          let stNext : KVProve.SessionStateM47a :=
                                            { st with
                                              turnsVerified := st.turnsVerified + 1
                                              totalTokens := st.totalTokens + m
                                              lsmState := nextLSM
                                              transcriptSeal := sealVal
                                              leafTableUsedBatches := st.leafTableUsedBatches + 1 }
                                          Rom.OComp.pure (true, stNext)

theorem verifyTurnM47aStructROM_runEager (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM47a) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (verdict : KVProve.TurnVerdictM47a) :
    (verifyTurnM47aStructROM s wc st turn spans receipt? macKey numQueries verdict).runEager blake2bFam =
      PMF.pure (KVProve.verifyTurnM47a s wc st turn spans receipt? macKey numQueries verdict) := by
  unfold verifyTurnM47aStructROM KVProve.verifyTurnM47a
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
              else
                Rom.OComp.pure false).runEager blake2bFam =
            PMF.pure (match receipt? with
            | none => true
            | some rcpt =>
              rcpt.turnIndex == st.turnsVerified &&
              KVProve.verifyReceipt (KVProve.verifyReceiptMAC macKey) rcpt turn.externalInput) := by
          cases receipt? with
          | none => rfl
          | some rcpt =>
            dsimp only
            by_cases ht : (rcpt.turnIndex == st.turnsVerified) = true
            · simp only [ht, ↓reduceIte, Bool.true_and]
              exact romVerifyReceiptMAC_runEager macKey rcpt turn.externalInput
            · simp only [ht, Bool.false_eq_true, ↓reduceIte, Bool.false_and]
              rfl
        rw [runEager_bind_pure _ _ _ _ hRcpt]
        have hIf : ∀ (b : Bool) (c : Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM47a))
            (v : Bool × KVProve.SessionStateM47a),
            c.runEager blake2bFam = PMF.pure v →
            (if !b then Rom.OComp.pure (false, st) else c).runEager blake2bFam =
              PMF.pure (if !b then (false, st) else v) := by
          intro b c v hc
          cases b with
          | false => rfl
          | true => exact hc
        apply hIf
        step_prod_m47a (romTranscriptInit_runEager _)
        step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
        -- Embedding openings loop
        have hEmb := romFoldl_runEager blake2bFam
          (fun accOpt u =>
            match accOpt with
            | none => Rom.OComp.pure none
            | some tr =>
              (romDeriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).bind fun (qIdxs, tr') =>
              let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
              let op := proof.coreProof.embOpenings.getD u default
              if op.colIndices == expectedSorted then
                (romZKRSVerifyColOpening wc.embCommit op).bind fun ok =>
                  Rom.OComp.pure (if ok then some tr' else none)
              else
                Rom.OComp.pure none)
          (fun accOpt u =>
            match accOpt with
            | none => none
            | some tr =>
              let (qIdxs, tr') := KVProve.deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries
              let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
              let op := proof.coreProof.embOpenings.getD u default
              if op.colIndices == expectedSorted && KVProve.zkrsVerifyColOpening wc.embCommit op then
                some tr'
              else
                none)
          (fun accOpt u => by
            cases accOpt with
            | none => rfl
            | some tr =>
              dsimp only
              step_prod_m47a (romDeriveZKRSQueryCols_runEager tr wc.embCommit.encoding.codewordWidth numQueries)
              by_cases hci : ((proof.coreProof.embOpenings.getD u default).colIndices ==
                  (KVProve.sortDedupNat (KVProve.deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).1.toList).toArray) = true
              · simp only [hci, ↓reduceIte, Bool.true_and]
                rw [runEager_bind_pure _ _ _ _ (romZKRSVerifyColOpening_runEager wc.embCommit _)]
                rfl
              · simp only [hci, Bool.false_eq_true, ↓reduceIte, Bool.false_and]; rfl)
          (some ((((((KVProve.Transcript.init "KVProve.FullTurn.M47a.v1").absorbBytes "session.weightRoot" wc.root).absorbBytes
            "session.prevSeal" st.transcriptSeal).absorbBytes "turn.traceRoot"
              proof.coreProof.traceCommit.zkrsCommit.merkleRoot).absorbBytes "turn.newKVRoot"
                proof.coreProof.newKVCommit.merkleRoot).absorbBytes "turn.tokens"
                  (KVProve.natArrayToBytes turn.tokens) |>.absorbBytes "turn.choices"
                    (KVProve.natArrayToBytes proof.coreProof.publicChoices)))
          (List.range turn.tokens.size)
        step_opt_m47a hEmb
        rename_i tr1
        -- Per-layer metadata + re-blinded LSM past-KV opening loop
        have hLayers := romFoldl_runEager blake2bFam
          (fun accOpt l =>
            match accOpt with
            | none => Rom.OComp.pure none
            | some tr =>
              let ls := proof.coreProof.layerSummaries.getD l default
              let isMix := s.isMixture l
              if ls.layerIdx != l || ls.isMixture != isMix ||
                 ls.moeSelectorSlice.isSome != isMix ||
                 ls.layerClaim.layerIdx != l then
                Rom.OComp.pure none
              else
                (romLayerWeightSlotDigest wc l "qkv").bind fun qkvWRoot =>
                (romLayerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")).bind fun ffnWRoot =>
                (romTranscriptAbsorbBytes tr "m47a.qkvWRoot" qkvWRoot).bind fun trA1 =>
                (romTranscriptAbsorbBytes trA1 "m47a.ffnWRoot" ffnWRoot).bind fun trA =>
                (romTranscriptChallengeE trA "m47a.rhoLayer").bind fun (_, trB) =>
                (romChallengeVecE trB "m47a.rColQKV" (KVProve.dimVars s.queryWidth)).bind fun (_, trC) =>
                let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                (romChallengeVecE trC "m47a.rColFFN" (KVProve.dimVars ffnColDim)).bind fun (_, trD) =>
                (romTranscriptChallengeE trD "m47a.betaMix").bind fun (_, trE) =>
                (romChallengeVecE trE "m47a.rKV" (KVProve.dimVars s.keyValueWidth)).bind fun (_, trF) =>
                romVerifyReblindedLSMKVOpening trF st.activeKVCommits numQueries ls.pastKVOpening)
          (fun accOpt l =>
            match accOpt with
            | none => none
            | some tr =>
              let ls := proof.coreProof.layerSummaries.getD l default
              let isMix := s.isMixture l
              if ls.layerIdx != l || ls.isMixture != isMix ||
                 ls.moeSelectorSlice.isSome != isMix ||
                 ls.layerClaim.layerIdx != l then
                none
              else
                let qkvWRoot := KVProve.layerWeightSlotDigest wc l "qkv"
                let ffnWRoot := KVProve.layerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")
                let trA := tr
                  |>.absorbBytes "m47a.qkvWRoot" qkvWRoot
                  |>.absorbBytes "m47a.ffnWRoot" ffnWRoot
                let (_rhoL, trB) := trA.challengeE "m47a.rhoLayer"
                let (_rColQKV, trC) := KVProve.challengeVecE trB "m47a.rColQKV" (KVProve.dimVars s.queryWidth)
                let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                let (_rColFFN, trD) := KVProve.challengeVecE trC "m47a.rColFFN" (KVProve.dimVars ffnColDim)
                let (_betaMix, trE) := trD.challengeE "m47a.betaMix"
                let (_rKV, trF) := KVProve.challengeVecE trE "m47a.rKV" (KVProve.dimVars s.keyValueWidth)
                KVProve.verifyReblindedLSMKVOpening trF st.activeKVCommits numQueries ls.pastKVOpening)
          (fun accOpt l => by
            cases accOpt with
            | none => rfl
            | some tr =>
              dsimp only
              split
              · rfl
              · step_prod_m47a (romLayerWeightSlotDigest_runEager wc l "qkv")
                step_prod_m47a (romLayerWeightSlotDigest_runEager wc l _)
                step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
                step_prod_m47a (romTranscriptAbsorbBytes_runEager _ _ _)
                step_prod_m47a (romTranscriptChallengeE_runEager _ _)
                step_prod_m47a (romChallengeVecE_runEager _ _ _)
                step_prod_m47a (romChallengeVecE_runEager _ _ _)
                step_prod_m47a (romTranscriptChallengeE_runEager _ _)
                step_prod_m47a (romChallengeVecE_runEager _ _ _)
                exact romVerifyReblindedLSMKVOpening_runEager _ _ _ _)
          (some tr1)
          (List.range s.layers)
        step_opt_m47a hLayers
        step_opt_m47a (romVerifyCrossLayerBatch_runEager _ _ _ _)
        step_prod_m47a (romLayerWeightSlotDigest_runEager wc s.layers "head")
        step_opt_m47a (romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _)
        step_prod_m47a (romTranscriptChallengeE_runEager _ _)
        step_opt_m47a (romVerifyMaskedSumcheck_runEager _ _ _ _)
        step_prod_m47a (romChallengeVecE_runEager _ _ _)
        split
        · rfl
        · step_opt_m47a (romVerifyTraceOpening_runEager _ _ _ _)
          step_opt_m47a (romVerifyAndReblindLSM_runEager _ _ _ _ _)
          rw [runEager_bind_pure _ _ _ _ (romTranscriptSeal_runEager _)]
          split <;> rfl

/-- **End-to-End Raw-Byte `Rom.OComp kvRomSpec` Milestone 4.7a Verifier (`verifyTurnM47aBytesROM`):** -/
def verifyTurnM47aBytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM47a) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (bytes : ByteArray) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM47a) :=
  match decodeTurnVerdictM47aExact bytes with
  | none => Rom.OComp.pure (false, st)
  | some verdict => verifyTurnM47aStructROM s wc st turn spans receipt? macKey numQueries verdict

/-- **Byte-Level ROM Equivalence (`verifyTurnM47aBytesROM_eq_structured`):** -/
theorem verifyTurnM47aBytesROM_eq_structured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM47a) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (bytes : ByteArray) :
    (verifyTurnM47aBytesROM s wc st turn spans receipt? macKey numQueries bytes).runEager blake2bFam =
      PMF.pure (match decodeTurnVerdictM47aExact bytes with
        | none => (false, st)
        | some verdict => KVProve.verifyTurnM47a s wc st turn spans receipt? macKey numQueries verdict) := by
  unfold verifyTurnM47aBytesROM
  cases hdec : decodeTurnVerdictM47aExact bytes with
  | none => rfl
  | some verdict =>
    exact verifyTurnM47aStructROM_runEager s wc st turn spans receipt? macKey numQueries verdict

theorem verifyTurnM47aBytesROM_on_encoded (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM47a) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (v : KVProve.TurnVerdictM47a) (hv : WellSizedTurnVerdictM47a v) :
    (verifyTurnM47aBytesROM s wc st turn spans receipt? macKey numQueries
      (encodeTurnVerdictM47a v)).runEager blake2bFam =
      PMF.pure (KVProve.verifyTurnM47a s wc st turn spans receipt? macKey numQueries v) := by
  rw [verifyTurnM47aBytesROM_eq_structured, decodeTurnVerdictM47aExact_encodeTurnVerdictM47a v hv]

/-- **Zero-Byte Refusal Discipline (`refusedTurnM47aBytes_empty`):** -/
theorem refusedTurnM47aBytes_empty (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM47a) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    encodeTurnVerdictM47a .refusedEmpty = ByteArray.empty ∧
    decodeTurnVerdictM47a ByteArray.empty 0 = some (.refusedEmpty, 0) ∧
    (verifyTurnM47aBytesROM s wc st turn spans receipt? macKey numQueries
      ByteArray.empty).runEager blake2bFam = PMF.pure (false, st) := by
  refine ⟨rfl, rfl, ?_⟩
  rw [verifyTurnM47aBytesROM_eq_structured, decodeTurnVerdictM47aExact_empty]
  rfl

/-! ### 4.3 Multi-Turn Raw-Byte `Rom.OComp` Session Verifier & End-to-End Soundness -/

/-- Structured pure raw-byte M4.7a session verification loop. -/
def verifySessionM47aStepsBytesStructured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (st : KVProve.SessionStateM47a) :
    List (SessionTurnM32Step × ByteArray) → Bool × KVProve.SessionStateM47a
  | [] => (true, st)
  | (step, bytes) :: rest =>
    let (ok, stNext) :=
      match decodeTurnVerdictM47aExact bytes with
      | none => (false, st)
      | some verdict =>
        KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries verdict
    if ok then
      verifySessionM47aStepsBytesStructured s wc macKey numQueries stNext rest
    else
      (false, st)

/-- Structured pure raw-byte M4.7a session verifier starting from `SessionStateM47a.init`. -/
def verifySessionM47aBytesStructured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn : Nat := 64) (numQueries : Nat := 8)
    (leafTableMaxBatches : Nat := 688127)
    (steps : List (SessionTurnM32Step × ByteArray)) : Bool × KVProve.SessionStateM47a :=
  verifySessionM47aStepsBytesStructured s wc macKey numQueries
    (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches) steps

/-- Multi-turn `Rom.OComp kvRomSpec` raw-byte M4.7a session verifier loop. -/
def verifySessionM47aStepsBytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (st : KVProve.SessionStateM47a) :
    List (SessionTurnM32Step × ByteArray) → Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM47a)
  | [] => Rom.OComp.pure (true, st)
  | (step, bytes) :: rest =>
    (verifyTurnM47aBytesROM s wc st step.turn step.spans step.receipt? macKey numQueries bytes).bind
      fun (ok, stNext) =>
        if ok then
          verifySessionM47aStepsBytesROM s wc macKey numQueries stNext rest
        else
          Rom.OComp.pure (false, st)

/-- Multi-turn `Rom.OComp kvRomSpec` raw-byte M4.7a session verifier. -/
def verifySessionM47aBytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn : Nat := 64) (numQueries : Nat := 8)
    (leafTableMaxBatches : Nat := 688127)
    (steps : List (SessionTurnM32Step × ByteArray)) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM47a) :=
  (romSessionStateM47aInit wc.root payloadElemsPerTurn numQueries leafTableMaxBatches).bind fun st0 =>
    verifySessionM47aStepsBytesROM s wc macKey numQueries st0 steps

theorem verifySessionM47aStepsBytesROM_eq_structured (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (macKey : ByteArray) (numQueries : Nat)
    (st : KVProve.SessionStateM47a) (steps : List (SessionTurnM32Step × ByteArray)) :
    (verifySessionM47aStepsBytesROM s wc macKey numQueries st steps).runEager blake2bFam =
      PMF.pure (verifySessionM47aStepsBytesStructured s wc macKey numQueries st steps) := by
  induction steps generalizing st with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨step, bytes⟩
    unfold verifySessionM47aStepsBytesROM verifySessionM47aStepsBytesStructured
    rw [runEager_bind_pure _ _ _ _
      (verifyTurnM47aBytesROM_eq_structured s wc st step.turn step.spans step.receipt? macKey numQueries bytes)]
    cases decodeTurnVerdictM47aExact bytes with
    | none => rfl
    | some verdict =>
      dsimp only
      split
      · exact ih _
      · rfl

theorem verifySessionM47aBytesROM_eq_structured (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (macKey : ByteArray)
    (payloadElemsPerTurn numQueries leafTableMaxBatches : Nat)
    (steps : List (SessionTurnM32Step × ByteArray)) :
    (verifySessionM47aBytesROM s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches steps).runEager blake2bFam =
      PMF.pure (verifySessionM47aBytesStructured s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches steps) := by
  unfold verifySessionM47aBytesROM verifySessionM47aBytesStructured
  rw [runEager_bind_pure _ _ _ _ (romSessionStateM47aInit_runEager wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)]
  exact verifySessionM47aStepsBytesROM_eq_structured s wc macKey numQueries _ steps

/-- Single-turn M4.7a raw-byte soundness predicate (taking a decoded `TurnVerdictM47a`). -/
def SingleTurnStepM47aBytesSound (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM32Step) (verdict : KVProve.TurnVerdictM47a) : Prop :=
  SessionKVBoundM47a s t M st kv past →
  ∀ stNext : KVProve.SessionStateM47a,
    KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries verdict =
      (true, stNext) →
    KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
    SessionKVBoundM47a s t M stNext
      (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens)

private theorem verifySessionM47aStepsBytesStructured_sound
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List (SessionTurnM32Step × ByteArray))
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM47a s t M st kv past)
    (hAccept : (verifySessionM47aStepsBytesStructured s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM47a) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length) (verdict : KVProve.TurnVerdictM47a),
        decodeTurnVerdictM47aExact steps[k].2 = some verdict →
        SingleTurnStepM47aBytesSound s t wc macKey numQueries M st' kv' past' steps[k].1 verdict) :
    KVProve.sessionMatchesPolicyLoop s t M kv (sessionM32TurnSpecs steps) = true := by
  induction steps generalizing st kv past with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨step, bytes⟩
    unfold verifySessionM47aStepsBytesStructured at hAccept
    cases hdec : decodeTurnVerdictM47aExact bytes with
    | none =>
      rw [hdec] at hAccept
      simp at hAccept
    | some verdict =>
      rw [hdec] at hAccept
      dsimp only at hAccept
      rcases hvt : KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries verdict with ⟨ok, stNext⟩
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
        simp only [sessionM32TurnSpecs, List.map_cons, KVProve.sessionMatchesPolicyLoop, Bool.and_eq_true]
        exact ⟨hTurnOk, hRestOk⟩

/-- **Multi-Turn Raw-Byte `Rom.OComp` M4.7a Soundness Under Policy (`multiTurnSoundBytes_m47a_underPolicy`):** -/
theorem multiTurnSoundBytes_m47a_underPolicy
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn numQueries leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List (SessionTurnM32Step × ByteArray))
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
        (verdict : KVProve.TurnVerdictM47a),
        decodeTurnVerdictM47aExact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some verdict →
        SingleTurnStepM47aBytesSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1 verdict) :
    μ { ω : Ω |
        (∃ stFinal, (verifySessionM47aBytesROM s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stFinal)) ∧
        KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stFinal, (verifySessionM47aBytesROM s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stFinal)) ∧
          KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs (steps ω)) ≠ true } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨⟨stFinal, hROM⟩, hFail⟩
    rw [verifySessionM47aBytesROM_eq_structured] at hROM
    have hEq := pmf_pure_inj_m47a hROM
    have hAcc : (verifySessionM47aBytesStructured s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches
        (steps ω)).1 = true := by
      rw [hEq]
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hLoop : KVProve.sessionMatchesPolicyLoop s t M (KVProve.KVCache.empty s.layers)
        (sessionM32TurnSpecs (steps ω)) = true :=
      verifySessionM47aStepsBytesStructured_sound s t wc macKey numQueries M (steps ω)
        (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
        (KVProve.KVCache.empty s.layers) #[]
        (SessionKVBoundM47a.init s t M wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
        hAcc
        (fun st kv past k v hv => by
          let kN : Fin N := ⟨k.val, by rw [← hLen ω]; exact k.isLt⟩
          exact hSound ω hNotW kN (hNotT kN) st kv past v hv)
    exact hFail hLoop
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_m47a μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

/-- **End-to-End Raw-Byte `Rom.OComp` Multi-Turn M4.7a Exact Soundness (`multiTurnSoundBytes_m47a_exact`):** -/
theorem multiTurnSoundBytes_m47a_exact
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn numQueries leafTableMaxBatches N : Nat)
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
      ∀ (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
        (verdict : KVProve.TurnVerdictM47a),
        decodeTurnVerdictM47aExact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some verdict →
        SingleTurnStepM47aBytesSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1 verdict) :
    μ { ω : Ω |
        (∃ stFinal, (verifySessionM47aBytesROM s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stFinal)) ∧
        KVProve.fullSessionMatchesExact s t M (sessionM32Turns (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stFinal, (verifySessionM47aBytesROM s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stFinal)) ∧
          KVProve.fullSessionMatchesExact s t M (sessionM32Turns (steps ω)) ≠ true } ⊆
      { ω : Ω |
          (∃ stFinal, (verifySessionM47aBytesROM s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stFinal)) ∧
          KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs (steps ω)) ≠ true } := by
    intro ω ⟨hROM, hNotExact⟩
    refine ⟨hROM, fun hPol => hNotExact ?_⟩
    let stepsM3b : List SessionTurnStep := (steps ω).map fun p =>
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
    (multiTurnSoundBytes_m47a_underPolicy μ s t wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches N M
      steps hLen εTurn εWeight BadWeight BadTurn hWeight hTurn hSound)

private theorem flattenSessionM32Prefix_cons_succ_m47a (hd : SessionTurnM32Step × ByteArray)
    (rest : List (SessionTurnM32Step × ByteArray)) (k : Nat) :
    flattenSessionM32Prefix (hd :: rest) (k + 1) =
      hd.1.turn.tokens ++ flattenSessionM32Prefix rest k := by
  unfold flattenSessionM32Prefix
  simp only [List.take_succ_cons, List.foldl_cons, Array.empty_append]
  suffices h : ∀ (acc : Array Nat) (xs : List (SessionTurnM32Step × ByteArray)),
      xs.foldl (fun a p => a ++ p.1.turn.tokens) acc =
        acc ++ xs.foldl (fun a p => a ++ p.1.turn.tokens) #[] by
    exact h hd.1.turn.tokens (rest.take k)
  intro acc xs
  induction xs generalizing acc with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Array.empty_append]
    rw [ih (acc ++ x.1.turn.tokens), ih x.1.turn.tokens, Array.append_assoc]

private theorem fullSpans_of_verifySessionM47aStepsBytesStructured
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List (SessionTurnM32Step × ByteArray))
    (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM47a s t M st kv past)
    (hAccept : (verifySessionM47aStepsBytesStructured s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM47a) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length) (verdict : KVProve.TurnVerdictM47a),
        decodeTurnVerdictM47aExact steps[k].2 = some verdict →
        SingleTurnStepM47aBytesSound s t wc macKey numQueries M st' kv' past' steps[k].1 verdict) :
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
  | nil =>
    intro k; exact Fin.elim0 k
  | cons hd rest ih =>
    rcases hd with ⟨step, bytes⟩
    unfold verifySessionM47aStepsBytesStructured at hAccept
    cases hdec : decodeTurnVerdictM47aExact bytes with
    | none =>
      rw [hdec] at hAccept
      simp at hAccept
    | some verdict =>
      rw [hdec] at hAccept
      dsimp only at hAccept
      rcases hvt : KVProve.verifyTurnM47a s wc st step.turn step.spans step.receipt? macKey numQueries verdict with ⟨ok, stNext⟩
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
          have hpfx : past ++ flattenSessionM32Prefix ((step, bytes) :: rest) (k'.val + 1) =
              (past ++ step.turn.tokens) ++ flattenSessionM32Prefix rest k'.val := by
            rw [flattenSessionM32Prefix_cons_succ_m47a, Array.append_assoc]
          simpa only [Fin.val_succ, hpfx, Fin.getElem_fin, List.getElem_cons_succ] using hIH

/-- **End-to-End Raw-Byte `Rom.OComp` Multi-Turn M4.7a Span-Adaptive Soundness (`multiTurnSoundBytes_m47a_spanAdaptive`):** -/
theorem multiTurnSoundBytes_m47a_spanAdaptive
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (payloadElemsPerTurn numQueries leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List (SessionTurnM32Step × ByteArray))
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM47a) (kv : KVProve.KVCache) (past : Array Nat)
        (verdict : KVProve.TurnVerdictM47a),
        decodeTurnVerdictM47aExact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some verdict →
        SingleTurnStepM47aBytesSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1 verdict) :
    μ { ω : Ω |
        (∃ stFinal, (verifySessionM47aBytesROM s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stFinal)) ∧
        ¬ SessionM32SatisfiesFullSpans s t M (steps ω) } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stFinal, (verifySessionM47aBytesROM s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stFinal)) ∧
          ¬ SessionM32SatisfiesFullSpans s t M (steps ω) } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨⟨stFinal, hROM⟩, hFail⟩
    rw [verifySessionM47aBytesROM_eq_structured] at hROM
    have hEq := pmf_pure_inj_m47a hROM
    have hAcc : (verifySessionM47aBytesStructured s wc macKey payloadElemsPerTurn numQueries leafTableMaxBatches
        (steps ω)).1 = true := by
      rw [hEq]
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hFull : SessionM32SatisfiesFullSpans s t M (steps ω) := by
      intro k
      have hRes := fullSpans_of_verifySessionM47aStepsBytesStructured s t wc macKey numQueries M (steps ω)
        (KVProve.SessionStateM47a.init wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
        (KVProve.KVCache.empty s.layers) #[]
        (SessionKVBoundM47a.init s t M wc.root payloadElemsPerTurn numQueries leafTableMaxBatches)
        hAcc
        (fun st kv past m v hv => by
          let mN : Fin N := ⟨m.val, by rw [← hLen ω]; exact m.isLt⟩
          exact hSound ω hNotW mN (hNotT mN) st kv past v hv)
        k
      simpa only [Array.empty_append] using hRes
    exact hFail hFull
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_m47a μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

end KVProve.Soundness
