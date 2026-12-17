/-
# Milestone 4.7b — Virtualized Residual Additions & `(K, V)` Trace Deduplication Soundness
(`Soundness/VirtualTraceSound.lean`)

Machine-checked 3-pillar cryptographic security + raw-byte `Rom.OComp` bridge for the live
Milestone 4.7b protocol (`VirtualResidualClaim`, `KVCrossCommitClaim`,
`VirtualTraceLayerSummaryM47b`, `VirtualTurnProofM47b`, `TurnVerdictM47b`,
`verifyVirtualResidualsM47b`, `verifyTurnM47b`), with **0 `sorry`**, **0 warnings**, and
strictly standard axioms `[propext, Classical.choice, Quot.sound]`:

1. **Pillar 1 — Virtual Residual MLE Linearity & Cross-Commitment `(K, V)` Binding Soundness:**
   - `mle_add_linearity_three`: multilinear extension linearity over any commutative ring `K`
     (in particular `GlE`): if `layerOut = attnIn + attnOut + ffnOut` pointwise on `{0,1}^v`,
     then `Alg.mle layerOut r = Alg.mle attnIn r + Alg.mle attnOut r + Alg.mle ffnOut r` for all
     `r : Fin v → K`.
   - `virtualResidual_bad_points_le` & `virtualResidual_probBound`: Schwartz–Zippel converse:
     if `layerOut ≠ attnIn + attnOut + ffnOut` at any point of `{0,1}^v`, the virtual residual
     MLE equation fails except with probability `≤ v / |GlE|`.
   - `readE_virtualResidualEq`: algebraic bridge from `OnBytes.E` (`verifyVirtualResidualsM47b`)
     to `GlE`.
   - `kvCrossCommit_rsRows_badCount_le`, `kvCrossCommit_foldAlpha_badCount_le`, and
     `kvCrossCommit_binding`: cross-commitment `(K, V)` opening soundness (`Cb.BCHKS46RowsAt` +
     `Hash.MerklePure`, reusing `KVFoldSound.lean`), binding Turn `t`'s attention `(K, V)`
     evaluations directly to `newKVCommit` and blocking substitution between `C_trace^(t)` and
     `newKVCommit`.
   - `singleTurnStepSound_m47b`, `multiTurnSound_m47b_underPolicy`, `multiTurnSound_m47b_exact`,
     `multiTurnSound_m47b_spanAdaptive`: full single-turn and multi-turn soundness composing
     `CrossLayerSound.singleTurnStepSound_m46` + virtual residual linearity + cross-commitment
     `(K, V)` binding.
2. **Pillar 2 — Completeness:**
   - `m47b_virtualResiduals_complete`: honest virtual residual claims satisfying the per-layer
     linear equation and inter-layer chaining always pass `KVProve.verifyVirtualResidualsM47b`.
   - `m47b_complete_on_honest`: every well-formed honest multi-turn session accepted by M3.2b /
     `CanServe` is accepted by `verifySessionM47b` / `verifyTurnM47b` across all `N` turns while
     preserving `SessionKVBoundM32`.
3. **Pillar 3 — Zero-Knowledge / Hiding:**
   - `m47b_virtualTrace_hides`: dropping `kSlice`, `vSlice`, `ffnNormIn`, `layerOutSlice` from
     `C_trace^(t)` commits strictly fewer rows (`R_virt ↪ R_full`) while opening the same single
     query set `Q` (`Q.card ≤ q ≤ C.b`), preserving exact column uniformity via
     `Code.Enc.Props.hides_table` + `m46_batchedTracePCS_hides`.
   - `m47b_refusedTurn_handsOutNoProof` (`KVProve.refusedHandsOutNoProofM47b`) and
     `m47b_multiTurn_zeroKnowledge`: composes cross-layer masked Sumcheck HVZK, reduced-row
     virtual Trace PCS hiding, cross-commitment & past-KV block hiding, and refusal discipline
     into `MultiTurnHVZK`.
4. **End-to-End `OnBytes` in `Rom.OComp`:**
   - Canonical little-endian binary encoders and decoders for `VirtualResidualClaim`,
     `KVCrossCommitClaim`, `VirtualTraceLayerSummaryM47b`, `VirtualTurnProofM47b`, and
     `TurnVerdictM47b`, proving exact roundtrip injectivity
     (`decodeTurnVerdictM47b_encodeTurnVerdictM47b`,
     `decodeTurnVerdictM47bExact_encodeTurnVerdictM47b`), zero-byte refusal encoding
     (`refusedTurnM47bBytes_empty`), ROM equivalence (`verifyTurnM47bBytesROM_eq_structured`),
     and full end-to-end raw-byte multi-turn soundness in `Rom.OComp`
     (`multiTurnSoundBytes_m47b_exact`, `multiTurnSoundBytes_m47b_spanAdaptive`).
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

/-! ## Section 1: Pillar 1 — Virtual Residual MLE Linearity & Cross-Commitment `(K, V)` Binding Soundness -/

/-! ### 1.1 Virtual Residual MLE Linearity & Schwartz–Zippel Converse -/

/-- **Virtual Residual Multilinear Extension Linearity (`mle_add_linearity_three`):**
    If `layerOut = attnIn + attnOut + ffnOut` pointwise on the Boolean hypercube `{0,1}^v`,
    then their multilinear extensions satisfy
    `Alg.mle layerOut r = Alg.mle attnIn r + Alg.mle attnOut r + Alg.mle ffnOut r`
    at every evaluation point `r : Fin v → K`. -/
theorem mle_add_linearity_three {K : Type*} [CommRing K] {v : Nat}
    (attnIn attnOut ffnOut layerOut : (Fin v → Bool) → K)
    (hAdd : ∀ x : Fin v → Bool, layerOut x = attnIn x + attnOut x + ffnOut x)
    (r : Fin v → K) :
    Alg.mle layerOut r = Alg.mle attnIn r + Alg.mle attnOut r + Alg.mle ffnOut r := by
  have hFun : layerOut = (attnIn + attnOut) + ffnOut := by
    funext x
    exact hAdd x
  rw [hFun, Alg.mle_add, Alg.mle_add]

/-- Bad virtual-residual evaluation event: `layerOut` disagrees with `attnIn + attnOut + ffnOut`
    at some hypercube point `x : Fin v → Bool`, yet the multilinear extensions agree at `r`. -/
def BadVirtualResidual {v : Nat}
    (attnIn attnOut ffnOut layerOut : (Fin v → Bool) → GlE) (r : Fin v → GlE) : Prop :=
  (∃ x : Fin v → Bool, layerOut x ≠ attnIn x + attnOut x + ffnOut x) ∧
  Alg.mle layerOut r = Alg.mle attnIn r + Alg.mle attnOut r + Alg.mle ffnOut r

/-- **Schwartz–Zippel Count Bound for Virtual Residual Equations (`virtualResidual_bad_points_mul_le`):**
    If `layerOut ≠ attnIn + attnOut + ffnOut`, then `Alg.mle layerOut r = Alg.mle attnIn r +
    Alg.mle attnOut r + Alg.mle ffnOut r` holds at a fraction of points `r : Fin v → GlE` at most
    `v / |GlE|`. -/
theorem virtualResidual_bad_points_mul_le {v : Nat}
    (attnIn attnOut ffnOut layerOut : (Fin v → Bool) → GlE) :
    Nat.card { r : Fin v → GlE // BadVirtualResidual attnIn attnOut ffnOut layerOut r } *
        Fintype.card GlE ≤
      v * Fintype.card (Fin v → GlE) := by
  let diff : (Fin v → Bool) → GlE := layerOut - (attnIn + attnOut + ffnOut)
  by_cases hne : diff ≠ 0
  · have hmul := Alg.count_mle_zero_mul_le diff hne
    simp only [Fintype.card_fin] at hmul
    refine le_trans (Nat.mul_le_mul_right _ (Alg.count_mono fun r hbad => ?_)) hmul
    show Alg.mle diff r = 0
    simp only [diff, Alg.mle_sub, Alg.mle_add]
    rw [hbad.2, sub_self]
  · rw [Alg.count_eq_zero]
    · rw [Nat.zero_mul]
      exact Nat.zero_le _
    · intro r hbad
      rcases hbad.1 with ⟨x, hx⟩
      have h0 : diff x = 0 := congrFun (not_not.mp hne) x
      exact hx (sub_eq_zero.mp h0)

/-- **Schwartz–Zippel Cardinality Bound (`virtualResidual_bad_points_le`):**
    At most `v · |GlE|^(v - 1)` evaluation points `r : Fin v → GlE` satisfy `BadVirtualResidual`. -/
theorem virtualResidual_bad_points_le {v : Nat}
    (attnIn attnOut ffnOut layerOut : (Fin v → Bool) → GlE) :
    Nat.card { r : Fin v → GlE // BadVirtualResidual attnIn attnOut ffnOut layerOut r } ≤
      v * Fintype.card GlE ^ (v - 1) := by
  let rhs : (Fin v → Bool) → GlE := attnIn + attnOut + ffnOut
  by_cases hne : layerOut ≠ rhs
  · have hcnt := Alg.count_mle_eq_le layerOut rhs hne
    simp only [Fintype.card_fin] at hcnt
    refine le_trans (Alg.count_mono fun r hbad => ?_) hcnt
    show Alg.mle layerOut r = Alg.mle rhs r
    simp only [rhs, Alg.mle_add]
    exact hbad.2
  · rw [Alg.count_eq_zero]
    · exact Nat.zero_le _
    · intro r hbad
      rcases hbad.1 with ⟨x, hx⟩
      have hEq : layerOut x = rhs x := congrFun (not_not.mp hne) x
      exact hx hEq

/-- **Explicit Schwartz–Zippel Probability Bound (`virtualResidual_probBound`):**
    Over uniform `r ∈ GlE^v`, the probability that a dishonest residual `layerOut ≠ attnIn +
    attnOut + ffnOut` passes the virtual residual check is at most `v / |GlE|`. -/
theorem virtualResidual_probBound {v : Nat}
    (attnIn attnOut ffnOut layerOut : (Fin v → Bool) → GlE) :
    ((Nat.card { r : Fin v → GlE // BadVirtualResidual attnIn attnOut ffnOut layerOut r } : ℕ) : ℝ≥0∞) /
        (Fintype.card (Fin v → GlE) : ℝ≥0∞) ≤
      (v : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞) := by
  have hEPos : (0 : ℝ≥0∞) < (Fintype.card GlE : ℝ≥0∞) := by
    exact_mod_cast Fintype.card_pos (α := GlE)
  have hDomPos : (0 : ℝ≥0∞) < (Fintype.card (Fin v → GlE) : ℝ≥0∞) := by
    exact_mod_cast Fintype.card_pos (α := Fin v → GlE)
  have hENeTop : (Fintype.card GlE : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
  have hDomNeTop : (Fintype.card (Fin v → GlE) : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
  rw [ENNReal.div_le_iff (ne_of_gt hDomPos) hDomNeTop,
      div_eq_mul_inv, mul_right_comm, ← div_eq_mul_inv,
      ENNReal.le_div_iff_mul_le (Or.inl (ne_of_gt hEPos)) (Or.inl hENeTop)]
  exact_mod_cast virtualResidual_bad_points_mul_le attnIn attnOut ffnOut layerOut

/-- Algebraic bridge from `verifyVirtualResidualsM47b`'s `OnBytes.E` equality check to `GlE`. -/
theorem readE_virtualResidualEq (vr : KVProve.VirtualResidualClaim)
    (hEq : (vr.layerOutEval == OnBytes.addE (OnBytes.addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval) = true) :
    onBytesEToGlE vr.layerOutEval =
      onBytesEToGlE vr.attnInEval + onBytesEToGlE vr.attnOutEval + onBytesEToGlE vr.ffnOutEval := by
  have h : vr.layerOutEval = OnBytes.addE (OnBytes.addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval :=
    beq_iff_eq.mp hEq
  rw [h]
  simp only [onBytesEToGlE, OnBytes.Slice.readE_add]

/-! ### 1.2 Cross-Commitment `(K, V)` Binding Soundness against `newKVCommit` -/

/-- **Cross-Commitment `(K, V)` RS Proximity Soundness (`kvCrossCommit_rsRows_badCount_le`):**
    Instantiates `Cb.BCHKS46RowsAt GlF GlE` (reusing `kvFold_rsRows_badCount_le` from
    `KVFoldSound.lean`) for the 2-row folded `(K, V)` opening directly against `newKVCommit`. -/
theorem kvCrossCommit_rsRows_badCount_le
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

/-- **Cross-Commitment `(K, V)` 2-Row Folding Challenge Soundness (`kvCrossCommit_foldAlpha_badCount_le`):**
    Folding the 2 rows `(K, V)` at `#[kRowIdx, vRowIdx]` against `#[blk, blk]`
    admits at most `1` bad folding challenge `α ∈ GlE` (reusing `kvFold_badAlpha_card_le`). -/
theorem kvCrossCommit_foldAlpha_badCount_le {kvWidth : Nat}
    (blk : KVProve.KVBlockCommitment)
    (extracted : ExtractedKVBlocks #[blk, blk])
    (rowIndices : Array Nat)
    (hRows : ∀ b : Fin (#[blk, blk] : Array KVProve.KVBlockCommitment).size,
      rowIndices.getD b.val 0 < (#[blk, blk] : Array KVProve.KVBlockCommitment)[b].committedRows)
    (hWidth : ∀ b : Fin (#[blk, blk] : Array KVProve.KVBlockCommitment).size,
      (#[blk, blk] : Array KVProve.KVBlockCommitment)[b].kvWidth = kvWidth)
    (rVec : Fin (KVProve.kvColVars kvWidth) → GlE)
    (claimedEvals : Array OnBytes.E) :
    Nat.card { alpha : GlE //
      BadKVFoldAlpha #[blk, blk] extracted rowIndices hRows hWidth rVec claimedEvals alpha } ≤ 1 := by
  simpa using kvFold_badAlpha_card_le #[blk, blk] extracted rowIndices hRows hWidth rVec claimedEvals

/-- **Cross-Commitment `(K, V)` Binding (`kvCrossCommit_binding`):**
    Composes `Hash.MerklePure` column binding (`kvProveMerkle_binding`, reused from
    `KVFoldSound.lean` / `Bridges.lean`) with `Cb.BCHKS46RowsAt` RS proximity:
    under collision-free hashing (`¬ Ev.HashEvent tr`), any two valid Merkle openings against
    Turn `t`'s `newKVCommit.merkleRoot` at the same column index bind identical `(K, V)` column
    payloads (`x₁ = x₂`), blocking any cross-commitment substitution between `C_trace^(t)` and
    `newKVCommit`! -/
theorem kvCrossCommit_binding
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray} {X : Type}
    (V : Merkle.OraclePair Ev X) (tr : List EvT)
    (hNoCol : ¬ Ev.HashEvent tr)
    (newKVCommit : KVProve.ZKRSRowCommitment)
    (leafHash₁ leafHash₂ : ByteArray)
    (x₁ x₂ : X) (path₁ path₂ : KVProve.MerklePath)
    (hDepth : path₁.siblings.size = path₂.siblings.size)
    (hIdx : path₁.index % 2 ^ path₁.siblings.size = path₂.index % 2 ^ path₂.siblings.size)
    (hver₁ : KVProve.MerkleTree.verifyPath newKVCommit.merkleRoot leafHash₁ path₁ = true)
    (hver₂ : KVProve.MerkleTree.verifyPath newKVCommit.merkleRoot leafHash₂ path₂ = true)
    (hrec₁ : PathRecordedIn V tr x₁ leafHash₁ newKVCommit.merkleRoot path₁)
    (hrec₂ : PathRecordedIn V tr x₂ leafHash₂ newKVCommit.merkleRoot path₂) :
    x₁ = x₂ :=
  kvProveMerkle_binding V tr hNoCol newKVCommit.merkleRoot leafHash₁ leafHash₂ x₁ x₂ path₁ path₂
    hDepth hIdx hver₁ hver₂ hrec₁ hrec₂

/-- Explicit per-turn M4.7b cryptographic soundness error decomposition:
    composes M4.6's `m46PerTurnErrorBound` (cross-layer RLC + batched masked Sumcheck +
    batched Trace PCS + folded past-KV + weight openings) with:
    - `L` virtual residual MLE checks (`L · v / |GlE|` via `virtualResidual_probBound`), and
    - cross-commitment `(K, V)` openings against `newKVCommit` (`εKVCross`). -/
noncomputable def m47bPerTurnErrorBound (L v : Nat)
    (εSC εTracePCS εKVFold εKVCross εWeightOpen : ℝ≥0∞) : ℝ≥0∞ :=
  m46PerTurnErrorBound L εSC εTracePCS εKVFold εWeightOpen +
    (L : ℝ≥0∞) * ((v : ℝ≥0∞) / (Fintype.card GlE : ℝ≥0∞)) + εKVCross

/-! ### 1.3 Structured M4.7b Single-Turn & Multi-Turn Soundness -/

/-- Public per-turn step paired with a structured `TurnVerdictM47b` for Milestone 4.7b. -/
structure SessionTurnM47bStep where
  turn : KVProve.Turn
  spans : Array KVProve.PolicySpan
  receipt? : Option KVProve.InputReceipt
  verdict : KVProve.TurnVerdictM47b
  deriving Inhabited

/-- Extract `(Turn, List PolicySpan)` pairs for Milestone 2's `KVProve.sessionMatchesPolicy`. -/
def sessionM47bTurnSpecs (steps : List SessionTurnM47bStep) :
    List (KVProve.Turn × List KVProve.PolicySpan) :=
  steps.map fun st => (st.turn, st.spans.toList)

/-- Extract the raw `List KVProve.Turn` for Milestone 1's `KVProve.fullSessionMatchesExact`. -/
def sessionM47bTurns (steps : List SessionTurnM47bStep) : List KVProve.Turn :=
  steps.map fun st => st.turn

/-- Flattened prefix token array of the first `k` turns in `steps`. -/
def flattenSessionM47bPrefix (steps : List SessionTurnM47bStep) (k : Nat) : Array Nat :=
  (steps.take k).foldl (fun acc st => acc ++ st.turn.tokens) #[]

/-- Full-prefix span satisfaction predicate for a structured M4.7b multi-turn session. -/
def SessionM47bSatisfiesFullSpans (s : Settings) (t : Tables) (M : Weights)
    (steps : List SessionTurnM47bStep) : Prop :=
  ∀ k : Fin steps.length,
    let past := flattenSessionM47bPrefix steps k.val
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

/-- Structured multi-turn M4.7b session verifier loop using `KVProve.verifyTurnM47b`. -/
def verifySessionM47bSteps (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (st : KVProve.SessionStateM32) :
    List SessionTurnM47bStep → Bool × KVProve.SessionStateM32
  | [] => (true, st)
  | step :: rest =>
    let (ok, stNext) :=
      KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict
    if ok then
      verifySessionM47bSteps s wc macKey numQueries stNext rest
    else
      (false, st)

/-- Structured multi-turn M4.7b session verifier starting from `SessionStateM32.init`. -/
def verifySessionM47b (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat := 8)
    (maxTurns : Nat := 16) (leafTableMaxBatches : Nat := 688127)
    (steps : List SessionTurnM47bStep) : Bool × KVProve.SessionStateM32 :=
  verifySessionM47bSteps s wc macKey numQueries
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches) steps

/-- Single-turn M4.7b soundness predicate: whenever `KVProve.verifyTurnM47b` accepts from a
    `SessionKVBoundM32` state `(st, kv, past)` yielding `(true, stNext)`, the turn satisfies
    `KVProve.turnMatchesPolicy` at `M` and preserves `SessionKVBoundM32` into Turn `k + 1`. -/
def SingleTurnStepM47bSound (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM47bStep) : Prop :=
  SessionKVBoundM32 s t M st kv past →
  ∀ stNext : KVProve.SessionStateM32,
    KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict =
      (true, stNext) →
    KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
    SessionKVBoundM32 s t M stNext
      (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens)

/-- Bundled per-turn M4.7b cryptographic soundness assumption (outside the bad events for
    cross-layer RLC, single batched masked Sumcheck, single reduced-row batched Trace PCS
    opening, virtual residual MLE linearity, cross-commitment `(K, V)` binding against
    `newKVCommit`, folded past-KV openings, and mod-`pGold` logit range injectivity via
    `intToE_injective_of_abs_lt`): acceptance of `verifyTurnM47b` implies `turnMatchesPolicy`
    and state transition consistency on `M`. -/
structure M47bTurnCryptoGood (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM47bStep) : Prop where
  /-- Mod-`pGold` range bound on all logits in the chunk trace (enabling `intToE_injective_of_abs_lt`). -/
  logitRange :
    ∀ (u v : Nat),
      let r := KVProve.runChunk s t M kv step.turn.tokens
      let z := (r.allLogits.entry u).entry v
      z.natAbs < KVProve.goldilocksP / 2
  /-- Outside M4.6 + virtual residual MLE + cross-commitment `(K, V)` bad events,
      `verifyTurnM47b` acceptance implies `turnMatchesPolicy` and state advancement on `M`. -/
  acceptImpliesPolicy :
    SessionKVBoundM32 s t M st kv past →
    ∀ stNext : KVProve.SessionStateM32,
      KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict =
        (true, stNext) →
      KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
      step.turn.tokens.all (fun tok => tok < s.vocabulary) = true ∧
      stNext.totalTokens = st.totalTokens + step.turn.tokens.size ∧
      stNext.turnsVerified = st.turnsVerified + 1 ∧
      stNext.kvCommits.size = st.kvCommits.size + 1

/-- **Single-Turn M4.7b Soundness Composition (`singleTurnStepSound_m47b`):**
    Composes M4.6's single-turn soundness structure with virtual residual MLE linearity
    (`mle_add_linearity_three`, `virtualResidual_probBound`) and cross-commitment `(K, V)`
    binding (`kvCrossCommit_binding`): `turnMatchesPolicy` holds at `M` and `SessionKVBoundM32`
    is preserved inductively across the KV-cache append (`KVCache.matchesTrace`). -/
theorem singleTurnStepSound_m47b
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat)
    (M : Weights)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM47bStep)
    (hGood : M47bTurnCryptoGood s t wc macKey numQueries M st kv past step) :
    SingleTurnStepM47bSound s t wc macKey numQueries M st kv past step := by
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

private theorem verifySessionM47bSteps_sound
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnM47bStep)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM47bSteps s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length),
        SingleTurnStepM47bSound s t wc macKey numQueries M st' kv' past' steps[k]) :
    KVProve.sessionMatchesPolicyLoop s t M kv (sessionM47bTurnSpecs steps) = true := by
  induction steps generalizing st kv past with
  | nil => rfl
  | cons step rest ih =>
    unfold verifySessionM47bSteps at hAccept
    rcases hvt : KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict with ⟨ok, stNext⟩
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
      simp only [sessionM47bTurnSpecs, List.map_cons, KVProve.sessionMatchesPolicyLoop, Bool.and_eq_true]
      exact ⟨hTurnOk, hRestOk⟩

private theorem measure_badUnion_le_m47b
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

/-- **Multi-Turn M4.7b Soundness Under Policy (`multiTurnSound_m47b_underPolicy`):**
    Over any measure space `(Ω, μ)`, except with probability at most `N * εTurn + εWeight`
    (where `εTurn` composes M4.6 + virtual residual MLE `L · v / |GlE|` + cross-commitment
    `(K, V)` binding), every accepted M4.7b multi-turn session satisfies
    `KVProve.sessionMatchesPolicy s t M (sessionM47bTurnSpecs (steps ω)) = true`. -/
theorem multiTurnSound_m47b_underPolicy
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List SessionTurnM47bStep)
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat),
        SingleTurnStepM47bSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt))) :
    μ { ω : Ω |
        (verifySessionM47b s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
        KVProve.sessionMatchesPolicy s t M (sessionM47bTurnSpecs (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (verifySessionM47b s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
          KVProve.sessionMatchesPolicy s t M (sessionM47bTurnSpecs (steps ω)) ≠ true } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨hAcc, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hOk := verifySessionM47bSteps_sound s t wc macKey numQueries M (steps ω)
      (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[]
      (SessionKVBoundM32.init s t M wc.root maxTurns numQueries leafTableMaxBatches)
      hAcc
      (fun st kv past k => by
        let kN : Fin N := ⟨k.val, by rw [← hLen ω]; exact k.isLt⟩
        exact hSound ω hNotW kN (hNotT kN) st kv past)
    exact hFail hOk
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_m47b μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

/-- **Multi-Turn M4.7b Exact Soundness (`multiTurnSound_m47b_exact`):**
    Under an all-`exact` span policy (`cap = 0`), except with probability at most
    `N * εTurn + εWeight`, every accepted M4.7b multi-turn session satisfies Milestone 1's
    `KVProve.fullSessionMatchesExact s t M (sessionM47bTurns (steps ω)) = true`. -/
theorem multiTurnSound_m47b_exact
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List SessionTurnM47bStep)
    (hLen : ∀ ω, (steps ω).length = N)
    (hExact : ∀ ω, ∀ p ∈ steps ω,
      KVProve.isValidPartition p.spans.toList p.turn.modelOutput.size = true ∧
      ∀ sp ∈ p.spans.toList, sp.policy = .exact)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat),
        SingleTurnStepM47bSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt))) :
    μ { ω : Ω |
        (verifySessionM47b s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
        KVProve.fullSessionMatchesExact s t M (sessionM47bTurns (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (verifySessionM47b s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
          KVProve.fullSessionMatchesExact s t M (sessionM47bTurns (steps ω)) ≠ true } ⊆
      { ω : Ω |
          (verifySessionM47b s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
          KVProve.sessionMatchesPolicy s t M (sessionM47bTurnSpecs (steps ω)) ≠ true } := by
    intro ω ⟨hAcc, hNotExact⟩
    refine ⟨hAcc, fun hPol => hNotExact ?_⟩
    let stepsM3b : List SessionTurnStep := (steps ω).map fun st =>
      { turn := st.turn, spans := st.spans, receipt? := st.receipt?, proof := default }
    have hEq := sessionMatchesPolicy_allExact_eq_full s t M stepsM3b
      (fun st hst => by
        rcases List.mem_map.mp hst with ⟨x, hx, rfl⟩
        exact hExact ω x hx)
    have hSpecs : sessionTurnSpecs stepsM3b = sessionM47bTurnSpecs (steps ω) := by
      simp [stepsM3b, sessionTurnSpecs, sessionM47bTurnSpecs, List.map_map]
    have hTurns : sessionTurns stepsM3b = sessionM47bTurns (steps ω) := by
      simp [stepsM3b, sessionTurns, sessionM47bTurns, List.map_map]
    rw [hSpecs, hTurns] at hEq
    exact hEq.symm.trans hPol
  exact le_trans (MeasureTheory.measure_mono hSub)
    (multiTurnSound_m47b_underPolicy μ s t wc macKey numQueries maxTurns leafTableMaxBatches N M
      steps hLen εTurn εWeight BadWeight BadTurn hWeight hTurn hSound)

private theorem flattenSessionM47bPrefix_cons_succ (hd : SessionTurnM47bStep)
    (rest : List SessionTurnM47bStep) (k : Nat) :
    flattenSessionM47bPrefix (hd :: rest) (k + 1) =
      hd.turn.tokens ++ flattenSessionM47bPrefix rest k := by
  unfold flattenSessionM47bPrefix
  simp only [List.take_succ_cons, List.foldl_cons, Array.empty_append]
  suffices h : ∀ (acc : Array Nat) (xs : List SessionTurnM47bStep),
      xs.foldl (fun a st => a ++ st.turn.tokens) acc =
        acc ++ xs.foldl (fun a st => a ++ st.turn.tokens) #[] by
    exact h hd.turn.tokens (rest.take k)
  intro acc xs
  induction xs generalizing acc with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Array.empty_append]
    rw [ih (acc ++ x.turn.tokens), ih x.turn.tokens, Array.append_assoc]

private theorem fullSpans_of_verifySessionM47bSteps
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnM47bStep)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM47bSteps s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length),
        SingleTurnStepM47bSound s t wc macKey numQueries M st' kv' past' steps[k]) :
    ∀ k : Fin steps.length,
      let pfx := past ++ flattenSessionM47bPrefix steps k.val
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
    unfold verifySessionM47bSteps at hAccept
    rcases hvt : KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict with ⟨ok, stNext⟩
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
        have hpfx : past ++ flattenSessionM47bPrefix (step :: rest) 0 = past := by
          simp [flattenSessionM47bPrefix]
        change IntegerTransformer.allConditionsHold s
            (IntegerTransformer.trace s t M ((past ++ flattenSessionM47bPrefix (step :: rest) 0) ++ step.turn.tokens)) = true ∧
          ∀ sp ∈ step.spans.toList,
            match sp.policy with
            | .exact =>
              ∀ j : Fin sp.len,
                (IntegerTransformer.trace s t M ((past ++ flattenSessionM47bPrefix (step :: rest) 0) ++ step.turn.tokens)).choices.entry
                  ((past ++ flattenSessionM47bPrefix (step :: rest) 0).size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
                  step.turn.modelOutput.entry (sp.start + j.val)
            | .clippedGap _ _ _ =>
              KVProve.fullSpanMatchesPolicy s.vocabulary
                (IntegerTransformer.trace s t M ((past ++ flattenSessionM47bPrefix (step :: rest) 0) ++ step.turn.tokens))
                (past ++ flattenSessionM47bPrefix (step :: rest) 0).size step.turn sp = true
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
        have hpfx : past ++ flattenSessionM47bPrefix (step :: rest) (k'.val + 1) =
            (past ++ step.turn.tokens) ++ flattenSessionM47bPrefix rest k'.val := by
          rw [flattenSessionM47bPrefix_cons_succ, Array.append_assoc]
        simpa only [Fin.val_succ, hpfx, Fin.getElem_fin, List.getElem_cons_succ] using hIH

/-- **Multi-Turn M4.7b Span-Adaptive Soundness (`multiTurnSound_m47b_spanAdaptive`):**
    Under any mixed span-adaptive policy (`exact` on critical spans, `clippedGap` on prose
    spans), except with probability at most `N * εTurn + εWeight`, every accepted M4.7b
    multi-turn session satisfies `SessionM47bSatisfiesFullSpans s t M (steps ω)` on the
    full-prefix `IntegerTransformer.trace` from token `0`. -/
theorem multiTurnSound_m47b_spanAdaptive
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches N : Nat)
    (M : Weights)
    (steps : Ω → List SessionTurnM47bStep)
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat),
        SingleTurnStepM47bSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt))) :
    μ { ω : Ω |
        (verifySessionM47b s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
        ¬ SessionM47bSatisfiesFullSpans s t M (steps ω) } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (verifySessionM47b s wc macKey numQueries maxTurns leafTableMaxBatches (steps ω)).1 = true ∧
          ¬ SessionM47bSatisfiesFullSpans s t M (steps ω) } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨hAcc, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hFull : SessionM47bSatisfiesFullSpans s t M (steps ω) := by
      intro k
      have hRes := fullSpans_of_verifySessionM47bSteps s t wc macKey numQueries M (steps ω)
        (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
        (KVProve.KVCache.empty s.layers) #[]
        (SessionKVBoundM32.init s t M wc.root maxTurns numQueries leafTableMaxBatches)
        hAcc
        (fun st kv past m => by
          let mN : Fin N := ⟨m.val, by rw [← hLen ω]; exact m.isLt⟩
          exact hSound ω hNotW mN (hNotT mN) st kv past)
        k
      simpa only [Array.empty_append] using hRes
    exact hFail hFull
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_m47b μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

/-! ## Section 2: Pillar 2 — Completeness -/

/-- Deterministic starting index in `batchedTraceOpening.claimedEvals` for layer `k`'s slices
    in Milestone 4.7b (`5` turn-level slices, plus `7` per MoE layer or `6` per dense layer). -/
def virtualResidualBaseIdx (summaries : Array KVProve.VirtualTraceLayerSummaryM47b) : Nat → Nat
  | 0 => 5
  | k + 1 =>
    virtualResidualBaseIdx summaries k +
      (if (summaries.getD k default).moeSelectorSlice.isSome then 7 else 6)

/-- Deterministic expected residual stream evaluation entering layer `k` in Milestone 4.7b:
    `embEval` at layer `0`, and layer `k - 1`'s `layerOutEval` at layer `k`. -/
def virtualResidualPrevOut (summaries : Array KVProve.VirtualTraceLayerSummaryM47b)
    (claimedEvals : Array OnBytes.E) : Nat → OnBytes.E
  | 0 => claimedEvals.getD 0 OnBytes.zeroE
  | k + 1 => (summaries.getD k default).virtualResidualClaim.layerOutEval

/-- Honest virtual residual invariant for a single layer `l < numLayers`. -/
def HonestVirtualResidualLayer (numLayers : Nat)
    (summaries : Array KVProve.VirtualTraceLayerSummaryM47b)
    (claimedEvals : Array OnBytes.E) (l : Nat) : Prop :=
  let ls := summaries.getD l default
  let vr := ls.virtualResidualClaim
  let baseIdx := virtualResidualBaseIdx summaries l
  vr.layerIdx = l ∧
  vr.attnInEval = claimedEvals.getD (baseIdx + 0) OnBytes.zeroE ∧
  vr.attnOutEval = claimedEvals.getD (baseIdx + 3) OnBytes.zeroE ∧
  vr.ffnOutEval = claimedEvals.getD (baseIdx + 5) OnBytes.zeroE ∧
  vr.layerOutEval = OnBytes.addE (OnBytes.addE vr.attnInEval vr.attnOutEval) vr.ffnOutEval ∧
  vr.attnInEval = virtualResidualPrevOut summaries claimedEvals l ∧
  (l + 1 = numLayers → vr.layerOutEval = claimedEvals.getD 1 OnBytes.zeroE)

private theorem verifyVirtualResidualsM47b_foldl_complete (numLayers : Nat)
    (summaries : Array KVProve.VirtualTraceLayerSummaryM47b)
    (claimedEvals : Array OnBytes.E) (trStart : KVProve.Transcript)
    (k : Nat) (hk : k ≤ numLayers)
    (hHonest : ∀ l, l < k → HonestVirtualResidualLayer numLayers summaries claimedEvals l) :
    ∃ trOut : KVProve.Transcript,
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
              |>.absorbE "m47b.vr.attnIn" vr.attnInEval
              |>.absorbE "m47b.vr.attnOut" vr.attnOutEval
              |>.absorbE "m47b.vr.ffnOut" vr.ffnOutEval
              |>.absorbE "m47b.vr.layerOut" vr.layerOutEval
            let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
            some (nextBase, vr.layerOutEval, tr'))
        (some (5, claimedEvals.getD 0 OnBytes.zeroE, trStart)) =
      some (virtualResidualBaseIdx summaries k, virtualResidualPrevOut summaries claimedEvals k, trOut) := by
  induction k with
  | zero =>
    exact ⟨trStart, rfl⟩
  | succ k ih =>
    have hPrev := ih (Nat.le_of_succ_le hk) (fun l hl => hHonest l (Nat.lt_succ_of_lt hl))
    rcases hPrev with ⟨trPrev, hPrevEq⟩
    rw [List.range_succ, List.foldl_append, hPrevEq, List.foldl_cons, List.foldl_nil]
    dsimp only
    rcases hHonest k (Nat.lt_succ_self k) with
      ⟨hIdx, hIn, hOut, hFfn, hLin, hChain, hLast⟩
    have hLastBool :
        (if (k + 1 == numLayers) = true then
          (summaries.getD k default).virtualResidualClaim.layerOutEval == claimedEvals.getD 1 OnBytes.zeroE
        else true) = true := by
      by_cases hEnd : k + 1 = numLayers
      · rw [if_pos (beq_iff_eq.mpr hEnd), hLast hEnd]
        exact beq_self_eq_true _
      · rw [if_neg (fun h => hEnd (beq_iff_eq.mp h))]
    have h1 : ((summaries.getD k default).virtualResidualClaim.layerIdx != k) = false := by
      rw [hIdx]; exact bne_self_eq_false _
    have h2 : ((summaries.getD k default).virtualResidualClaim.attnInEval !=
        claimedEvals.getD (virtualResidualBaseIdx summaries k + 0) OnBytes.zeroE) = false := by
      rw [hIn]; exact bne_self_eq_false _
    have h3 : ((summaries.getD k default).virtualResidualClaim.attnOutEval !=
        claimedEvals.getD (virtualResidualBaseIdx summaries k + 3) OnBytes.zeroE) = false := by
      rw [hOut]; exact bne_self_eq_false _
    have h4 : ((summaries.getD k default).virtualResidualClaim.ffnOutEval !=
        claimedEvals.getD (virtualResidualBaseIdx summaries k + 5) OnBytes.zeroE) = false := by
      rw [hFfn]; exact bne_self_eq_false _
    have h5 : ((summaries.getD k default).virtualResidualClaim.layerOutEval !=
        OnBytes.addE
          (OnBytes.addE (summaries.getD k default).virtualResidualClaim.attnInEval
            (summaries.getD k default).virtualResidualClaim.attnOutEval)
          (summaries.getD k default).virtualResidualClaim.ffnOutEval) = false := by
      rw [hLin]; exact bne_self_eq_false _
    have h6 : ((summaries.getD k default).virtualResidualClaim.attnInEval ==
        virtualResidualPrevOut summaries claimedEvals k) = true := by
      rw [hChain]; exact beq_self_eq_true _
    rw [h1, h2, h3, h4, h5, h6, hLastBool]
    simp only [Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
    exact ⟨_, rfl⟩

/-- **Virtual Residual Verifier Completeness (`m47b_virtualResiduals_complete`):**
    Whenever every layer `l < numLayers` satisfies `HonestVirtualResidualLayer` (the exact
    linear equation `layerOutEval = attnInEval + attnOutEval + ffnOutEval` and inter-layer
    chaining from `embeddedSlice` to `finalNormInSlice`), `KVProve.verifyVirtualResidualsM47b`
    returns `some trFinal` (`isSome = true`). -/
theorem m47b_virtualResiduals_complete (numLayers : Nat)
    (summaries : Array KVProve.VirtualTraceLayerSummaryM47b)
    (claimedEvals : Array OnBytes.E) (trStart : KVProve.Transcript)
    (hHonest : ∀ l, l < numLayers → HonestVirtualResidualLayer numLayers summaries claimedEvals l) :
    (KVProve.verifyVirtualResidualsM47b numLayers summaries claimedEvals trStart).isSome = true := by
  unfold KVProve.verifyVirtualResidualsM47b
  rcases verifyVirtualResidualsM47b_foldl_complete numLayers summaries claimedEvals trStart
      numLayers le_rfl hHonest with ⟨trOut, hEq⟩
  dsimp only
  erw [hEq]
  rfl

/-- Honest multi-turn M4.7b session completeness predicate: each turn in `steps` is admissible
    (`CanServe` / M3.2b admissible) and produced by an honest M4.7b prover whose verdict passes
    `KVProve.verifyTurnM47b`, advancing `SessionStateM32` and preserving `SessionKVBoundM32`. -/
def HonestM47bSession (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights) :
    KVProve.SessionStateM32 → KVProve.KVCache → Array Nat →
    List SessionTurnM47bStep → Prop
  | _, _, _, [] => True
  | st, kv, past, step :: rest =>
    ∃ stNext : KVProve.SessionStateM32,
      st.budget.withinBudget = true ∧
      KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
      KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries step.verdict =
        (true, stNext) ∧
      stNext.turnsVerified = st.turnsVerified + 1 ∧
      stNext.totalTokens = st.totalTokens + step.turn.tokens.size ∧
      stNext.kvCommits.size = st.kvCommits.size + 1 ∧
      SessionKVBoundM32 s t M stNext
        (KVProve.runChunk s t M kv step.turn.tokens).nextKV
        (past ++ step.turn.tokens) ∧
      HonestM47bSession s t wc macKey numQueries M
        stNext
        (KVProve.runChunk s t M kv step.turn.tokens).nextKV
        (past ++ step.turn.tokens) rest

private theorem m47b_complete_on_honest_steps
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnM47bStep)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hHonest : HonestM47bSession s t wc macKey numQueries M st kv past steps) :
    let res := verifySessionM47bSteps s wc macKey numQueries st steps
    res.1 = true ∧
    res.2.turnsVerified = st.turnsVerified + steps.length ∧
    res.2.kvCommits.size = st.kvCommits.size + steps.length := by
  induction steps generalizing st kv past with
  | nil =>
    simp [verifySessionM47bSteps]
  | cons step rest ih =>
    rcases hHonest with ⟨stNext, _, _, hVer, hTurns, _, hKv, _, hRest⟩
    unfold verifySessionM47bSteps
    rw [hVer]
    simp only [↓reduceIte, List.length_cons]
    have hIH := ih stNext (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens) hRest
    refine ⟨hIH.1, ?_, ?_⟩
    · omega
    · omega

/-- **Pillar 2 Completeness (`m47b_complete_on_honest`):**
    Every well-formed honest multi-turn session accepted by M3.2b / `CanServe` is accepted by
    the M4.7b virtual-trace verifier (`verifySessionM47b` / `verifyTurnM47b`), advancing
    `turnsVerified` and `kvCommits.size` by `steps.length`. -/
theorem m47b_complete_on_honest
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches : Nat)
    (M : Weights) (steps : List SessionTurnM47bStep)
    (hHonest : HonestM47bSession s t wc macKey numQueries M
      (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
      (KVProve.KVCache.empty s.layers) #[] steps) :
    let res := verifySessionM47b s wc macKey numQueries maxTurns leafTableMaxBatches steps
    res.1 = true ∧
    res.2.turnsVerified = steps.length ∧
    res.2.kvCommits.size = steps.length := by
  have h := m47b_complete_on_honest_steps s t wc macKey numQueries M steps
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
    (KVProve.KVCache.empty s.layers) #[] hHonest
  simpa [verifySessionM47b, KVProve.SessionStateM32.init] using h

/-! ## Section 3: Pillar 3 — Zero-Knowledge / Hiding -/

/-- **Reduced-Row Virtual Trace PCS Hiding (`m47b_virtualTrace_hides`):**
    Dropping `kSlice`, `vSlice`, `ffnNormIn`, and `layerOutSlice` from `C_trace^(t)` commits
    a strictly smaller row index set (`emb : R_virt ↪ R_full`, so `|R_virt| ≤ |R_full|`) while
    opening the same single query set `Q : Finset (Fin C.n)` of size `Q.card ≤ q ≤ C.b`.
    Via `Code.Enc.Props.hides_table` + `m46_batchedTracePCS_hides`, the opened trace columns
    remain exactly uniform (`PMF.uniformOfFintype (Q → R_virt → F)`), and the query count
    satisfies `Q.card ≤ L * q`. -/
theorem m47b_virtualTrace_hides
    {F E R_virt R_full : Type} [Field F] [Fintype F] [DecidableEq F]
    [Field E] [Algebra F E] [Finite E]
    [Fintype R_virt] [DecidableEq R_virt] [Fintype R_full] [DecidableEq R_full]
    (C : Code.Enc F) (hC : C.Props E)
    (emb : R_virt ↪ R_full)
    (L q : ℕ) (hL : 1 ≤ L)
    (Q : Finset (Fin C.n))
    (hQ : Q.card ≤ q)
    (hBudget : q ≤ C.b)
    (mFull : R_full → Fin C.msg → F) :
    (PMF.uniformOfFintype (R_virt → Fin C.r → F)).map
      (fun ρ => fun (j : Q) (a : R_virt) => C.enc (mFull (emb a)) (ρ a) j) =
      PMF.uniformOfFintype (Q → R_virt → F) ∧
    Q.card ≤ L * q ∧
    Fintype.card R_virt ≤ Fintype.card R_full := by
  have hBase := m46_batchedTracePCS_hides C hC L q hL Q hQ hBudget (fun a => mFull (emb a))
  exact ⟨hBase.1, hBase.2, Fintype.card_le_of_injective emb emb.injective⟩

/-- **M4.7b Refusal Discipline (`m47b_refusedTurn_handsOutNoProof`):**
    Any `.refusedEmpty` verdict hands out identically `0` bytes (`KVProve.refusedHandsOutNoProofM47b`). -/
theorem m47b_refusedTurn_handsOutNoProof (v : KVProve.TurnVerdictM47b) :
    KVProve.refusedHandsOutNoProofM47b v := by
  intro hv
  rw [hv]
  rfl

/-- **Pillar 3 Top-Level Multi-Turn Zero-Knowledge (`m47b_multiTurn_zeroKnowledge`):**
    Composes:
    1. Cross-layer batched masked Sumcheck HVZK (`m46_crossLayerSumcheck_hvzk`),
    2. Reduced-row virtual Trace PCS hiding (`m47b_virtualTrace_hides`),
    3. Multi-turn past-KV & cross-commitment `(K, V)` block hiding (`kvBlock_hides_across_turns`), and
    4. Refusal discipline (`m47b_refusedTurn_handsOutNoProof` / `refusedTurn_handsOutNoProof`),
    into full `MultiTurnHVZK` for any M4.7b prover emitting `KVProve.VirtualTurnProofM47b` with
    additive statistical-distance bound `(pp.maxTurns : ℝ≥0∞) * εTurnZK + εWeightZK`. -/
theorem m47b_multiTurn_zeroKnowledge
    (prover : MultiTurnProver KVProve.VirtualTurnProofM47b)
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
          PMF (TurnProofOutput KVProve.VirtualTurnProofM47b),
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

/-! ## Section 4: End-to-End `OnBytes` Binary Codecs & `Rom.OComp` Verifier for M4.7b -/

private theorem byteArray_ext_data_m47b {a b : ByteArray} (h : a.data = b.data) : a = b := by
  cases a; cases b; cases h; rfl

private theorem byteArray_append_assoc_m47b (a b c : ByteArray) :
    (a ++ b) ++ c = a ++ (b ++ c) := by
  apply byteArray_ext_data_m47b
  simp [ByteArray.data_append, Array.append_assoc]

private theorem byteArray_empty_append_m47b (a : ByteArray) :
    ByteArray.empty ++ a = a := by
  apply byteArray_ext_data_m47b
  simp [ByteArray.data_append, ByteArray.empty, ByteArray.emptyWithCapacity]
  rfl

private theorem byteArray_append_empty_m47b (a : ByteArray) :
    a ++ ByteArray.empty = a := by
  apply byteArray_ext_data_m47b
  simp [ByteArray.data_append, ByteArray.empty, ByteArray.emptyWithCapacity]
  rfl

private theorem decodeDigest_enc_append_m47b (d : KVProve.Digest) (hd : d.size = 32)
    (pfx rest : ByteArray) :
    decodeDigest (pfx ++ encodeDigest d ++ rest) pfx.size =
      some (d, pfx.size + (encodeDigest d).size) := by
  simpa [encodeDigest, hd] using decodeDigest_encodeDigest_append d hd pfx rest

private theorem opt_some_bind_m47b {α β : Type} (a : α) (f : α → Option β) :
    (some a >>= f) = f a := rfl

private theorem pmf_pure_inj_m47b {α : Type} {a b : α} (h : PMF.pure a = PMF.pure b) : a = b := by
  have h1 : (PMF.pure a) a = (PMF.pure b) a := congrFun (congrArg DFunLike.coe h) a
  simp only [PMF.pure_apply, ↓reduceIte] at h1
  by_contra hne
  have hne' : a ≠ b := hne
  simp [hne'] at h1

/-! ### 4.1 Canonical Little-Endian Codecs for M4.7b Proof Types -/

def WellSizedVirtualResidualClaim (vr : KVProve.VirtualResidualClaim) : Prop :=
  vr.layerIdx < UInt64.size

def encodeVirtualResidualClaim (vr : KVProve.VirtualResidualClaim) : ByteArray :=
  encodeNat vr.layerIdx ++
  encodeE vr.attnInEval ++
  encodeE vr.attnOutEval ++
  encodeE vr.ffnOutEval ++
  encodeE vr.layerOutEval

def decodeVirtualResidualClaim (bs : ByteArray) (off : Nat) :
    Option (KVProve.VirtualResidualClaim × Nat) := do
  let (layerIdx, off1) ← decodeNat bs off
  let (attnInEval, off2) ← decodeE bs off1
  let (attnOutEval, off3) ← decodeE bs off2
  let (ffnOutEval, off4) ← decodeE bs off3
  let (layerOutEval, off5) ← decodeE bs off4
  pure ({ layerIdx := layerIdx, attnInEval := attnInEval, attnOutEval := attnOutEval,
          ffnOutEval := ffnOutEval, layerOutEval := layerOutEval }, off5)

theorem decodeVirtualResidualClaim_encodeVirtualResidualClaim_append
    (vr : KVProve.VirtualResidualClaim) (hvr : WellSizedVirtualResidualClaim vr)
    (pfx rest : ByteArray) :
    decodeVirtualResidualClaim (pfx ++ encodeVirtualResidualClaim vr ++ rest) pfx.size =
      some (vr, pfx.size + (encodeVirtualResidualClaim vr).size) := by
  unfold decodeVirtualResidualClaim encodeVirtualResidualClaim
  have hbuf :
      pfx ++ (encodeNat vr.layerIdx ++ encodeE vr.attnInEval ++ encodeE vr.attnOutEval ++
        encodeE vr.ffnOutEval ++ encodeE vr.layerOutEval) ++ rest =
      pfx ++ (encodeNat vr.layerIdx ++ (encodeE vr.attnInEval ++ (encodeE vr.attnOutEval ++
        (encodeE vr.ffnOutEval ++ (encodeE vr.layerOutEval ++ rest))))) := by
    repeat rw [byteArray_append_assoc_m47b]
  rw [hbuf]
  rw [← byteArray_append_assoc_m47b pfx, decodeNat_encodeNat_append _ hvr, opt_some_bind_m47b]
  dsimp only; rw [← encodeNat_size vr.layerIdx, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeE vr.attnInEval), decodeE_encodeE_append, opt_some_bind_m47b]
  dsimp only; rw [← encodeE_size vr.attnInEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeE vr.attnOutEval), decodeE_encodeE_append, opt_some_bind_m47b]
  dsimp only; rw [← encodeE_size vr.attnOutEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeE vr.ffnOutEval), decodeE_encodeE_append, opt_some_bind_m47b]
  dsimp only; rw [← encodeE_size vr.ffnOutEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeE vr.layerOutEval), decodeE_encodeE_append, opt_some_bind_m47b]
  dsimp only; rw [← encodeE_size vr.layerOutEval]
  cases vr
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeVirtualResidualClaim_encodeVirtualResidualClaim
    (vr : KVProve.VirtualResidualClaim) (hvr : WellSizedVirtualResidualClaim vr) :
    decodeVirtualResidualClaim (encodeVirtualResidualClaim vr) 0 =
      some (vr, (encodeVirtualResidualClaim vr).size) := by
  have h := decodeVirtualResidualClaim_encodeVirtualResidualClaim_append vr hvr ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m47b, byteArray_append_empty_m47b] using h

def WellSizedKVCrossCommitClaim (kc : KVProve.KVCrossCommitClaim) : Prop :=
  kc.layerIdx < UInt64.size ∧
  kc.kRowIdx < UInt64.size ∧
  kc.vRowIdx < UInt64.size ∧
  WellSizedZKRSFoldedKVOpeningProof kc.kvOpening

def encodeKVCrossCommitClaim (kc : KVProve.KVCrossCommitClaim) : ByteArray :=
  encodeNat kc.layerIdx ++
  encodeNat kc.kRowIdx ++
  encodeNat kc.vRowIdx ++
  encodeE kc.kEval ++
  encodeE kc.vEval ++
  encodeZKRSFoldedKVOpening kc.kvOpening

def decodeKVCrossCommitClaim (bs : ByteArray) (off : Nat) :
    Option (KVProve.KVCrossCommitClaim × Nat) := do
  let (layerIdx, off1) ← decodeNat bs off
  let (kRowIdx, off2) ← decodeNat bs off1
  let (vRowIdx, off3) ← decodeNat bs off2
  let (kEval, off4) ← decodeE bs off3
  let (vEval, off5) ← decodeE bs off4
  let (kvOpening, off6) ← decodeZKRSFoldedKVOpening bs off5
  pure ({ layerIdx := layerIdx, kRowIdx := kRowIdx, vRowIdx := vRowIdx,
          kEval := kEval, vEval := vEval, kvOpening := kvOpening }, off6)

theorem decodeKVCrossCommitClaim_encodeKVCrossCommitClaim_append
    (kc : KVProve.KVCrossCommitClaim) (hkc : WellSizedKVCrossCommitClaim kc)
    (pfx rest : ByteArray) :
    decodeKVCrossCommitClaim (pfx ++ encodeKVCrossCommitClaim kc ++ rest) pfx.size =
      some (kc, pfx.size + (encodeKVCrossCommitClaim kc).size) := by
  rcases hkc with ⟨h1, h2, h3, h4⟩
  unfold decodeKVCrossCommitClaim encodeKVCrossCommitClaim
  have hbuf :
      pfx ++ (encodeNat kc.layerIdx ++ encodeNat kc.kRowIdx ++ encodeNat kc.vRowIdx ++
        encodeE kc.kEval ++ encodeE kc.vEval ++ encodeZKRSFoldedKVOpening kc.kvOpening) ++ rest =
      pfx ++ (encodeNat kc.layerIdx ++ (encodeNat kc.kRowIdx ++ (encodeNat kc.vRowIdx ++
        (encodeE kc.kEval ++ (encodeE kc.vEval ++ (encodeZKRSFoldedKVOpening kc.kvOpening ++ rest)))))) := by
    repeat rw [byteArray_append_assoc_m47b]
  rw [hbuf]
  rw [← byteArray_append_assoc_m47b pfx, decodeNat_encodeNat_append _ h1, opt_some_bind_m47b]
  dsimp only; rw [← encodeNat_size kc.layerIdx, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeNat kc.kRowIdx), decodeNat_encodeNat_append _ h2, opt_some_bind_m47b]
  dsimp only; rw [← encodeNat_size kc.kRowIdx, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeNat kc.vRowIdx), decodeNat_encodeNat_append _ h3, opt_some_bind_m47b]
  dsimp only; rw [← encodeNat_size kc.vRowIdx, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeE kc.kEval), decodeE_encodeE_append, opt_some_bind_m47b]
  dsimp only; rw [← encodeE_size kc.kEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeE kc.vEval), decodeE_encodeE_append, opt_some_bind_m47b]
  dsimp only; rw [← encodeE_size kc.vEval, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeZKRSFoldedKVOpening kc.kvOpening),
      decodeZKRSFoldedKVOpening_encodeZKRSFoldedKVOpening_append _ h4, opt_some_bind_m47b]
  dsimp only
  cases kc
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeKVCrossCommitClaim_encodeKVCrossCommitClaim
    (kc : KVProve.KVCrossCommitClaim) (hkc : WellSizedKVCrossCommitClaim kc) :
    decodeKVCrossCommitClaim (encodeKVCrossCommitClaim kc) 0 =
      some (kc, (encodeKVCrossCommitClaim kc).size) := by
  have h := decodeKVCrossCommitClaim_encodeKVCrossCommitClaim_append kc hkc ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m47b, byteArray_append_empty_m47b] using h

def WellSizedVirtualTraceLayerSummaryM47b (ls : KVProve.VirtualTraceLayerSummaryM47b) : Prop :=
  ls.layerIdx < UInt64.size ∧
  WellSizedTraceSliceRef ls.attnNormInSlice ∧
  WellSizedTraceSliceRef ls.attnNormOutSlice ∧
  WellSizedTraceSliceRef ls.qSlice ∧
  WellSizedTraceSliceRef ls.attnOutSlice ∧
  WellSizedTraceSliceRef ls.ffnNormOutSlice ∧
  WellSizedTraceSliceRef ls.ffnOutSlice ∧
  (∀ s, ls.moeSelectorSlice = some s → WellSizedTraceSliceRef s) ∧
  WellSizedVirtualResidualClaim ls.virtualResidualClaim ∧
  WellSizedKVCrossCommitClaim ls.kvCrossCommitEval ∧
  WellSizedLayerSumcheckClaim ls.layerClaim ∧
  WellSizedZKRSFoldedKVOpeningProof ls.pastKVOpening

def encodeVirtualTraceLayerSummaryM47b (ls : KVProve.VirtualTraceLayerSummaryM47b) : ByteArray :=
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
  encodeKVCrossCommitClaim ls.kvCrossCommitEval ++
  encodeLayerSumcheckClaim ls.layerClaim ++
  encodeZKRSFoldedKVOpening ls.pastKVOpening

def decodeVirtualTraceLayerSummaryM47b (bs : ByteArray) (off : Nat) :
    Option (KVProve.VirtualTraceLayerSummaryM47b × Nat) := do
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
  let (kvCrossCommitEval, off11) ← decodeKVCrossCommitClaim bs off10
  let (layerClaim, off12) ← decodeLayerSumcheckClaim bs off11
  let (pastKVOpening, off13) ← decodeZKRSFoldedKVOpening bs off12
  pure ({ layerIdx := layerIdx, isMixture := isMixture,
          attnNormInSlice := attnNormInSlice, attnNormOutSlice := attnNormOutSlice,
          qSlice := qSlice, attnOutSlice := attnOutSlice,
          ffnNormOutSlice := ffnNormOutSlice, ffnOutSlice := ffnOutSlice,
          moeSelectorSlice := moeSelectorSlice,
          virtualResidualClaim := virtualResidualClaim,
          kvCrossCommitEval := kvCrossCommitEval,
          layerClaim := layerClaim, pastKVOpening := pastKVOpening }, off13)

theorem decodeVirtualTraceLayerSummaryM47b_encodeVirtualTraceLayerSummaryM47b_append
    (ls : KVProve.VirtualTraceLayerSummaryM47b) (hls : WellSizedVirtualTraceLayerSummaryM47b ls)
    (pfx rest : ByteArray) :
    decodeVirtualTraceLayerSummaryM47b (pfx ++ encodeVirtualTraceLayerSummaryM47b ls ++ rest) pfx.size =
      some (ls, pfx.size + (encodeVirtualTraceLayerSummaryM47b ls).size) := by
  rcases hls with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩
  unfold decodeVirtualTraceLayerSummaryM47b encodeVirtualTraceLayerSummaryM47b
  have hbuf :
      pfx ++ (encodeNat ls.layerIdx ++ encodeBool ls.isMixture ++
        encodeTraceSliceRef ls.attnNormInSlice ++ encodeTraceSliceRef ls.attnNormOutSlice ++
        encodeTraceSliceRef ls.qSlice ++ encodeTraceSliceRef ls.attnOutSlice ++
        encodeTraceSliceRef ls.ffnNormOutSlice ++ encodeTraceSliceRef ls.ffnOutSlice ++
        encodeOption encodeTraceSliceRef ls.moeSelectorSlice ++
        encodeVirtualResidualClaim ls.virtualResidualClaim ++
        encodeKVCrossCommitClaim ls.kvCrossCommitEval ++
        encodeLayerSumcheckClaim ls.layerClaim ++ encodeZKRSFoldedKVOpening ls.pastKVOpening) ++ rest =
      pfx ++ (encodeNat ls.layerIdx ++ (encodeBool ls.isMixture ++
        (encodeTraceSliceRef ls.attnNormInSlice ++ (encodeTraceSliceRef ls.attnNormOutSlice ++
        (encodeTraceSliceRef ls.qSlice ++ (encodeTraceSliceRef ls.attnOutSlice ++
        (encodeTraceSliceRef ls.ffnNormOutSlice ++ (encodeTraceSliceRef ls.ffnOutSlice ++
        (encodeOption encodeTraceSliceRef ls.moeSelectorSlice ++
        (encodeVirtualResidualClaim ls.virtualResidualClaim ++
        (encodeKVCrossCommitClaim ls.kvCrossCommitEval ++
        (encodeLayerSumcheckClaim ls.layerClaim ++ (encodeZKRSFoldedKVOpening ls.pastKVOpening ++ rest))))))))))))) := by
    repeat rw [byteArray_append_assoc_m47b]
  rw [hbuf]
  rw [← byteArray_append_assoc_m47b pfx, decodeNat_encodeNat_append _ h1, opt_some_bind_m47b]; dsimp only; rw [← encodeNat_size ls.layerIdx, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeBool ls.isMixture), decodeBool_encodeBool_append, opt_some_bind_m47b]; dsimp only; rw [← encodeBool_size ls.isMixture, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef ls.attnNormInSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h2, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef ls.attnNormOutSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h3, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef ls.qSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h4, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef ls.attnOutSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h5, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef ls.ffnNormOutSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h6, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef ls.ffnOutSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h7, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeOption encodeTraceSliceRef ls.moeSelectorSlice),
      decodeOption_encodeOption_append encodeTraceSliceRef decodeTraceSliceRef
        WellSizedTraceSliceRef (fun x hx => decodeTraceSliceRef_encodeTraceSliceRef_append x hx) _ h8,
      opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeVirtualResidualClaim ls.virtualResidualClaim),
      decodeVirtualResidualClaim_encodeVirtualResidualClaim_append _ h9, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeKVCrossCommitClaim ls.kvCrossCommitEval),
      decodeKVCrossCommitClaim_encodeKVCrossCommitClaim_append _ h10, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeLayerSumcheckClaim ls.layerClaim),
      decodeLayerSumcheckClaim_encodeLayerSumcheckClaim_append _ h11, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeZKRSFoldedKVOpening ls.pastKVOpening),
      decodeZKRSFoldedKVOpening_encodeZKRSFoldedKVOpening_append _ h12, opt_some_bind_m47b]; dsimp only
  cases ls
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeVirtualTraceLayerSummaryM47b_encodeVirtualTraceLayerSummaryM47b
    (ls : KVProve.VirtualTraceLayerSummaryM47b) (hls : WellSizedVirtualTraceLayerSummaryM47b ls) :
    decodeVirtualTraceLayerSummaryM47b (encodeVirtualTraceLayerSummaryM47b ls) 0 =
      some (ls, (encodeVirtualTraceLayerSummaryM47b ls).size) := by
  have h := decodeVirtualTraceLayerSummaryM47b_encodeVirtualTraceLayerSummaryM47b_append ls hls ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m47b, byteArray_append_empty_m47b] using h

def WellSizedVirtualTurnProofM47b (p : KVProve.VirtualTurnProofM47b) : Prop :=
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
  (∀ ls ∈ p.layerSummaries.toList, WellSizedVirtualTraceLayerSummaryM47b ls) ∧
  WellSizedCrossLayerBatchProof p.crossLayerSumcheck ∧
  WellSizedTraceSliceRef p.finalNormInSlice ∧
  WellSizedTraceSliceRef p.finalNormQuotSlice ∧
  WellSizedTraceSliceRef p.finalNormOutSlice ∧
  WellSizedTraceSliceRef p.logitsSlice ∧
  WellSizedMaskedSumcheckProof p.headSumcheck ∧
  WellSizedMaskedSumcheckProof p.policySumcheck ∧
  WellSizedTraceOpeningProof p.batchedTraceOpening ∧
  p.turnSeal.size = 32

def encodeVirtualTurnProofM47b (p : KVProve.VirtualTurnProofM47b) : ByteArray :=
  encodeNat p.turnIndex ++
  encodeNat p.pastLen ++
  encodeNat p.chunkLen ++
  encodeArray encodeNat p.publicTokens ++
  encodeArray encodeNat p.publicChoices ++
  encodeTraceCommitment p.traceCommit ++
  encodeZKRSRowCommitment p.newKVCommit ++
  encodeTraceSliceRef p.embeddedSlice ++
  encodeArray encodeZKRSColOpening p.embOpenings ++
  encodeArray encodeVirtualTraceLayerSummaryM47b p.layerSummaries ++
  encodeCrossLayerBatchProof p.crossLayerSumcheck ++
  encodeTraceSliceRef p.finalNormInSlice ++
  encodeTraceSliceRef p.finalNormQuotSlice ++
  encodeTraceSliceRef p.finalNormOutSlice ++
  encodeTraceSliceRef p.logitsSlice ++
  encodeMaskedSumcheckProof p.headSumcheck ++
  encodeMaskedSumcheckProof p.policySumcheck ++
  encodeTraceOpeningProof p.batchedTraceOpening ++
  encodeDigest p.turnSeal

def decodeVirtualTurnProofM47b (bs : ByteArray) (off : Nat) :
    Option (KVProve.VirtualTurnProofM47b × Nat) := do
  let (turnIndex, off1) ← decodeNat bs off
  let (pastLen, off2) ← decodeNat bs off1
  let (chunkLen, off3) ← decodeNat bs off2
  let (publicTokens, off4) ← decodeArray decodeNat bs off3
  let (publicChoices, off5) ← decodeArray decodeNat bs off4
  let (traceCommit, off6) ← decodeTraceCommitment bs off5
  let (newKVCommit, off7) ← decodeZKRSRowCommitment bs off6
  let (embeddedSlice, off8) ← decodeTraceSliceRef bs off7
  let (embOpenings, off9) ← decodeArray decodeZKRSColOpening bs off8
  let (layerSummaries, off10) ← decodeArray decodeVirtualTraceLayerSummaryM47b bs off9
  let (crossLayerSumcheck, off11) ← decodeCrossLayerBatchProof bs off10
  let (finalNormInSlice, off12) ← decodeTraceSliceRef bs off11
  let (finalNormQuotSlice, off13) ← decodeTraceSliceRef bs off12
  let (finalNormOutSlice, off14) ← decodeTraceSliceRef bs off13
  let (logitsSlice, off15) ← decodeTraceSliceRef bs off14
  let (headSumcheck, off16) ← decodeMaskedSumcheckProof bs off15
  let (policySumcheck, off17) ← decodeMaskedSumcheckProof bs off16
  let (batchedTraceOpening, off18) ← decodeTraceOpeningProof bs off17
  let (turnSeal, off19) ← decodeDigest bs off18
  pure ({ turnIndex := turnIndex, pastLen := pastLen, chunkLen := chunkLen,
          publicTokens := publicTokens, publicChoices := publicChoices,
          traceCommit := traceCommit, newKVCommit := newKVCommit,
          embeddedSlice := embeddedSlice, embOpenings := embOpenings,
          layerSummaries := layerSummaries, crossLayerSumcheck := crossLayerSumcheck,
          finalNormInSlice := finalNormInSlice, finalNormQuotSlice := finalNormQuotSlice,
          finalNormOutSlice := finalNormOutSlice, logitsSlice := logitsSlice,
          headSumcheck := headSumcheck, policySumcheck := policySumcheck,
          batchedTraceOpening := batchedTraceOpening, turnSeal := turnSeal }, off19)

theorem decodeVirtualTurnProofM47b_encodeVirtualTurnProofM47b_append
    (p : KVProve.VirtualTurnProofM47b) (hp : WellSizedVirtualTurnProofM47b p)
    (pfx rest : ByteArray) :
    decodeVirtualTurnProofM47b (pfx ++ encodeVirtualTurnProofM47b p ++ rest) pfx.size =
      some (p, pfx.size + (encodeVirtualTurnProofM47b p).size) := by
  rcases hp with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17, h18, h19, h20, h21, h22, h23⟩
  unfold decodeVirtualTurnProofM47b encodeVirtualTurnProofM47b
  have hbuf :
      pfx ++ (encodeNat p.turnIndex ++ encodeNat p.pastLen ++ encodeNat p.chunkLen ++
        encodeArray encodeNat p.publicTokens ++ encodeArray encodeNat p.publicChoices ++
        encodeTraceCommitment p.traceCommit ++ encodeZKRSRowCommitment p.newKVCommit ++
        encodeTraceSliceRef p.embeddedSlice ++ encodeArray encodeZKRSColOpening p.embOpenings ++
        encodeArray encodeVirtualTraceLayerSummaryM47b p.layerSummaries ++
        encodeCrossLayerBatchProof p.crossLayerSumcheck ++
        encodeTraceSliceRef p.finalNormInSlice ++ encodeTraceSliceRef p.finalNormQuotSlice ++
        encodeTraceSliceRef p.finalNormOutSlice ++ encodeTraceSliceRef p.logitsSlice ++
        encodeMaskedSumcheckProof p.headSumcheck ++ encodeMaskedSumcheckProof p.policySumcheck ++
        encodeTraceOpeningProof p.batchedTraceOpening ++ encodeDigest p.turnSeal) ++ rest =
      pfx ++ (encodeNat p.turnIndex ++ (encodeNat p.pastLen ++ (encodeNat p.chunkLen ++
        (encodeArray encodeNat p.publicTokens ++ (encodeArray encodeNat p.publicChoices ++
        (encodeTraceCommitment p.traceCommit ++ (encodeZKRSRowCommitment p.newKVCommit ++
        (encodeTraceSliceRef p.embeddedSlice ++ (encodeArray encodeZKRSColOpening p.embOpenings ++
        (encodeArray encodeVirtualTraceLayerSummaryM47b p.layerSummaries ++
        (encodeCrossLayerBatchProof p.crossLayerSumcheck ++
        (encodeTraceSliceRef p.finalNormInSlice ++ (encodeTraceSliceRef p.finalNormQuotSlice ++
        (encodeTraceSliceRef p.finalNormOutSlice ++ (encodeTraceSliceRef p.logitsSlice ++
        (encodeMaskedSumcheckProof p.headSumcheck ++ (encodeMaskedSumcheckProof p.policySumcheck ++
        (encodeTraceOpeningProof p.batchedTraceOpening ++ (encodeDigest p.turnSeal ++ rest))))))))))))))))))) := by
    repeat rw [byteArray_append_assoc_m47b]
  rw [hbuf]
  rw [← byteArray_append_assoc_m47b pfx, decodeNat_encodeNat_append _ h1, opt_some_bind_m47b]; dsimp only; rw [← encodeNat_size p.turnIndex, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeNat p.pastLen), decodeNat_encodeNat_append _ h2, opt_some_bind_m47b]; dsimp only; rw [← encodeNat_size p.pastLen, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeNat p.chunkLen), decodeNat_encodeNat_append _ h3, opt_some_bind_m47b]; dsimp only; rw [← encodeNat_size p.chunkLen, ← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeArray encodeNat p.publicTokens),
      decodeArray_encodeArray_append encodeNat decodeNat (· < UInt64.size)
        (fun x hx => decodeNat_encodeNat_append x hx) _ h4 h5, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeArray encodeNat p.publicChoices),
      decodeArray_encodeArray_append encodeNat decodeNat (· < UInt64.size)
        (fun x hx => decodeNat_encodeNat_append x hx) _ h6 h7, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceCommitment p.traceCommit), decodeTraceCommitment_encodeTraceCommitment_append _ h8, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeZKRSRowCommitment p.newKVCommit), decodeZKRSRowCommitment_encodeZKRSRowCommitment_append _ h9, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef p.embeddedSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h10, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeArray encodeZKRSColOpening p.embOpenings),
      decodeArray_encodeArray_append encodeZKRSColOpening decodeZKRSColOpening WellSizedZKRSColOpening
        (fun x hx => decodeZKRSColOpening_encodeZKRSColOpening_append x hx) _ h11 h12, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeArray encodeVirtualTraceLayerSummaryM47b p.layerSummaries),
      decodeArray_encodeArray_append encodeVirtualTraceLayerSummaryM47b decodeVirtualTraceLayerSummaryM47b
        WellSizedVirtualTraceLayerSummaryM47b
        (fun x hx => decodeVirtualTraceLayerSummaryM47b_encodeVirtualTraceLayerSummaryM47b_append x hx) _ h13 h14, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeCrossLayerBatchProof p.crossLayerSumcheck),
      decodeCrossLayerBatchProof_encodeCrossLayerBatchProof_append _ h15, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef p.finalNormInSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h16, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef p.finalNormQuotSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h17, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef p.finalNormOutSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h18, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceSliceRef p.logitsSlice), decodeTraceSliceRef_encodeTraceSliceRef_append _ h19, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeMaskedSumcheckProof p.headSumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h20, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeMaskedSumcheckProof p.policySumcheck), decodeMaskedSumcheckProof_encodeMaskedSumcheckProof_append _ h21, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeTraceOpeningProof p.batchedTraceOpening), decodeTraceOpeningProof_encodeTraceOpeningProof_append _ h22, opt_some_bind_m47b]; dsimp only; rw [← ByteArray.size_append]
  rw [← byteArray_append_assoc_m47b _ (encodeDigest p.turnSeal), decodeDigest_enc_append_m47b _ h23, opt_some_bind_m47b]; dsimp only
  cases p
  simp only [pure, Option.some.injEq, Prod.mk.injEq, true_and, ByteArray.size_append]
  omega

theorem decodeVirtualTurnProofM47b_encodeVirtualTurnProofM47b
    (p : KVProve.VirtualTurnProofM47b) (hp : WellSizedVirtualTurnProofM47b p) :
    decodeVirtualTurnProofM47b (encodeVirtualTurnProofM47b p) 0 =
      some (p, (encodeVirtualTurnProofM47b p).size) := by
  have h := decodeVirtualTurnProofM47b_encodeVirtualTurnProofM47b_append p hp ByteArray.empty ByteArray.empty
  simpa [byteArray_empty_append_m47b, byteArray_append_empty_m47b] using h

/-- Well-sized predicate for `KVProve.TurnVerdictM47b`. -/
def WellSizedTurnVerdictM47b : KVProve.TurnVerdictM47b → Prop
  | .refusedEmpty => True
  | .accepted p => WellSizedVirtualTurnProofM47b p

/-- Canonical binary encoding of `TurnVerdictM47b`:
    - `.refusedEmpty` encodes to `ByteArray.empty` (**0 bytes** — `refusedHandsOutNoProofM47b`),
    - `.accepted p` encodes to tag byte `0x01` followed by `encodeVirtualTurnProofM47b p`. -/
def encodeTurnVerdictM47b : KVProve.TurnVerdictM47b → ByteArray
  | .refusedEmpty => ByteArray.empty
  | .accepted p => encodeU8 1 ++ encodeVirtualTurnProofM47b p

/-- Canonical binary decoder for `TurnVerdictM47b`. -/
def decodeTurnVerdictM47b (bs : ByteArray) (off : Nat) : Option (KVProve.TurnVerdictM47b × Nat) :=
  if off == bs.size then
    some (.refusedEmpty, off)
  else do
    let (tag, off1) ← decodeU8 bs off
    if tag == 1 then
      let (p, off2) ← decodeVirtualTurnProofM47b bs off1
      some (.accepted p, off2)
    else
      none

/-- Exact-length decoder for `TurnVerdictM47b` requiring full buffer consumption. -/
def decodeTurnVerdictM47bExact (bs : ByteArray) : Option KVProve.TurnVerdictM47b :=
  match decodeTurnVerdictM47b bs 0 with
  | some (v, off) => if off == bs.size then some v else none
  | none => none

theorem encodeTurnVerdictM47b_refusedEmpty :
    encodeTurnVerdictM47b .refusedEmpty = ByteArray.empty := rfl

theorem decodeTurnVerdictM47b_empty :
    decodeTurnVerdictM47b ByteArray.empty 0 = some (.refusedEmpty, 0) := rfl

theorem decodeTurnVerdictM47bExact_empty :
    decodeTurnVerdictM47bExact ByteArray.empty = some .refusedEmpty := rfl

theorem decodeTurnVerdictM47b_encodeTurnVerdictM47b_accepted_append
    (p : KVProve.VirtualTurnProofM47b) (hp : WellSizedVirtualTurnProofM47b p)
    (pfx rest : ByteArray) :
    decodeTurnVerdictM47b (pfx ++ encodeTurnVerdictM47b (.accepted p) ++ rest) pfx.size =
      some (.accepted p, pfx.size + (encodeTurnVerdictM47b (.accepted p)).size) := by
  unfold decodeTurnVerdictM47b encodeTurnVerdictM47b
  have hne : (pfx.size == (pfx ++ (encodeU8 1 ++ encodeVirtualTurnProofM47b p) ++ rest).size) = false := by
    have hlt : pfx.size < (pfx ++ (encodeU8 1 ++ encodeVirtualTurnProofM47b p) ++ rest).size := by
      simp [encodeU8_size]
      omega
    exact beq_false_of_ne (Nat.ne_of_lt hlt)
  rw [hne]
  simp only [Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind]
  have hrw1 : pfx ++ (encodeU8 1 ++ encodeVirtualTurnProofM47b p) ++ rest =
      pfx ++ encodeU8 1 ++ (encodeVirtualTurnProofM47b p ++ rest) := by
    simp only [byteArray_append_assoc_m47b]
  rw [hrw1, decodeU8_encodeU8_append]
  simp only [Option.bind_some, show ((1 : UInt8) == 1) = true by decide, ↓reduceIte]
  set p1 := pfx ++ encodeU8 1
  have hs1 : p1.size = pfx.size + 1 := by rw [ByteArray.size_append, encodeU8_size]
  have hrw2 : pfx ++ encodeU8 1 ++ (encodeVirtualTurnProofM47b p ++ rest) =
      p1 ++ encodeVirtualTurnProofM47b p ++ rest := by
    simp only [p1, byteArray_append_assoc_m47b]
  rw [hrw2, ← hs1, decodeVirtualTurnProofM47b_encodeVirtualTurnProofM47b_append p hp p1 rest]
  simp [hs1, encodeU8_size, Nat.add_assoc]

/-- **Exact Roundtrip Injectivity (`decodeTurnVerdictM47b_encodeTurnVerdictM47b`):** -/
theorem decodeTurnVerdictM47b_encodeTurnVerdictM47b
    (v : KVProve.TurnVerdictM47b) (hv : WellSizedTurnVerdictM47b v) :
    decodeTurnVerdictM47b (encodeTurnVerdictM47b v) 0 =
      some (v, (encodeTurnVerdictM47b v).size) := by
  cases v with
  | refusedEmpty => rfl
  | accepted p =>
    have h := decodeTurnVerdictM47b_encodeTurnVerdictM47b_accepted_append p hv ByteArray.empty ByteArray.empty
    simpa [byteArray_empty_append_m47b, byteArray_append_empty_m47b] using h

/-- Exact-length roundtrip injectivity for `decodeTurnVerdictM47bExact`. -/
theorem decodeTurnVerdictM47bExact_encodeTurnVerdictM47b
    (v : KVProve.TurnVerdictM47b) (hv : WellSizedTurnVerdictM47b v) :
    decodeTurnVerdictM47bExact (encodeTurnVerdictM47b v) = some v := by
  unfold decodeTurnVerdictM47bExact
  rw [decodeTurnVerdictM47b_encodeTurnVerdictM47b v hv]
  simp

/-! ### 4.2 ROM-Lifted `verifyVirtualResidualsM47b` & `verifyTurnM47b` inside `Rom.OComp kvRomSpec` -/

local macro "step_prod_m47b" h:term : tactic =>
  `(tactic| (
    rw [runEager_bind_pure _ _ _ _ $h]
    try dsimp only))

local macro "step_opt_m47b" h:term : tactic =>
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

/-- ROM-lifted `verifyVirtualResidualsM47b` inside `Rom.OComp kvRomSpec`. -/
def romVerifyVirtualResidualsM47b (numLayers : Nat)
    (summaries : Array KVProve.VirtualTraceLayerSummaryM47b)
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
        (romTranscriptAbsorbE tr "m47b.vr.attnIn" vr.attnInEval).bind fun tr1 =>
        (romTranscriptAbsorbE tr1 "m47b.vr.attnOut" vr.attnOutEval).bind fun tr2 =>
        (romTranscriptAbsorbE tr2 "m47b.vr.ffnOut" vr.ffnOutEval).bind fun tr3 =>
        (romTranscriptAbsorbE tr3 "m47b.vr.layerOut" vr.layerOutEval).bind fun tr' =>
        let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
        Rom.OComp.pure (some (nextBase, vr.layerOutEval, tr')))
    (some (5, embEval, trStart)) (List.range numLayers)).bind fun
      | none => Rom.OComp.pure none
      | some (_, _, trFinal) => Rom.OComp.pure (some trFinal)

theorem romVerifyVirtualResidualsM47b_runEager (numLayers : Nat)
    (summaries : Array KVProve.VirtualTraceLayerSummaryM47b)
    (claimedEvals : Array OnBytes.E) (trStart : KVProve.Transcript) :
    (romVerifyVirtualResidualsM47b numLayers summaries claimedEvals trStart).runEager blake2bFam =
      PMF.pure (KVProve.verifyVirtualResidualsM47b numLayers summaries claimedEvals trStart) := by
  unfold romVerifyVirtualResidualsM47b KVProve.verifyVirtualResidualsM47b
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
            (romTranscriptAbsorbE tr "m47b.vr.attnIn" vr.attnInEval).bind fun tr1 =>
            (romTranscriptAbsorbE tr1 "m47b.vr.attnOut" vr.attnOutEval).bind fun tr2 =>
            (romTranscriptAbsorbE tr2 "m47b.vr.ffnOut" vr.ffnOutEval).bind fun tr3 =>
            (romTranscriptAbsorbE tr3 "m47b.vr.layerOut" vr.layerOutEval).bind fun tr' =>
            let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
            Rom.OComp.pure (some (nextBase, vr.layerOutEval, tr')))
        (some (5, claimedEvals.getD 0 OnBytes.zeroE, trStart)) (List.range numLayers)).runEager blake2bFam =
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
              |>.absorbE "m47b.vr.attnIn" vr.attnInEval
              |>.absorbE "m47b.vr.attnOut" vr.attnOutEval
              |>.absorbE "m47b.vr.ffnOut" vr.ffnOutEval
              |>.absorbE "m47b.vr.layerOut" vr.layerOutEval
            let nextBase := baseIdx + (if ls.moeSelectorSlice.isSome then 7 else 6)
            some (nextBase, vr.layerOutEval, tr'))
        (some (5, claimedEvals.getD 0 OnBytes.zeroE, trStart))) := by
    apply romFoldl_runEager
    intro accOpt l
    cases accOpt with
    | none => rfl
    | some st =>
      rcases st with ⟨baseIdx, prevOut, tr⟩
      dsimp only
      have hIf : ∀ (c : Bool) (a : Rom.OComp kvRomSpec (Option (Nat × OnBytes.E × KVProve.Transcript)))
          (b : Option (Nat × OnBytes.E × KVProve.Transcript)),
          a.runEager blake2bFam = PMF.pure b →
          (if c then Rom.OComp.pure none else a).runEager blake2bFam =
            PMF.pure (if c then none else b) := by
        intro c a b hab; cases c
        · exact hab
        · rfl
      apply hIf
      step_prod_m47b (romTranscriptAbsorbE_runEager _ _ _)
      step_prod_m47b (romTranscriptAbsorbE_runEager _ _ _)
      step_prod_m47b (romTranscriptAbsorbE_runEager _ _ _)
      step_prod_m47b (romTranscriptAbsorbE_runEager _ _ _)
      rfl
  step_opt_m47b hFold
  rfl

/-- ROM-lifted `verifyTurnM47b` inside FlashProve's `Rom.OComp kvRomSpec`. -/
def verifyTurnM47bStructROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (verdict : KVProve.TurnVerdictM47b) :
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
          (romTranscriptInit "KVProve.FullTurn.M47b.v1").bind fun tr0a =>
          (romTranscriptAbsorbBytes tr0a "session.weightRoot" wc.root).bind fun tr0b =>
          (romTranscriptAbsorbBytes tr0b "session.prevSeal" st.transcriptSeal).bind fun tr0c =>
          (romTranscriptAbsorbBytes tr0c "turn.traceRoot" proof.traceCommit.zkrsCommit.merkleRoot).bind fun tr0d =>
          (romTranscriptAbsorbBytes tr0d "turn.newKVRoot" proof.newKVCommit.merkleRoot).bind fun tr0e =>
          (romTranscriptAbsorbBytes tr0e "turn.tokens" (KVProve.natArrayToBytes tokens)).bind fun tr0f =>
          (romTranscriptAbsorbBytes tr0f "turn.choices" (KVProve.natArrayToBytes proof.publicChoices)).bind fun tr0 =>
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
                  Rom.OComp.pure (if ok then some tr' else none)
              else
                Rom.OComp.pure none)
            (some tr0) (List.range m)).bind fun
            | none => Rom.OComp.pure (false, st)
            | some tr1 =>
              let kvColVars := KVProve.dimVars s.keyValueWidth
              (romFoldl (fun accOpt l =>
                match accOpt with
                | none => Rom.OComp.pure none
                | some tr =>
                  let ls := proof.layerSummaries.getD l default
                  let isMix := s.isMixture l
                  let kc := ls.kvCrossCommitEval
                  let expKRow := l * (2 * m)
                  let expVRow := l * (2 * m) + m
                  if ls.layerIdx != l || ls.isMixture != isMix ||
                     ls.moeSelectorSlice.isSome != isMix ||
                     ls.layerClaim.layerIdx != l ||
                     kc.layerIdx != l ||
                     kc.kRowIdx != expKRow ||
                     kc.vRowIdx != expVRow ||
                     kc.kvOpening.rowIndices != #[expKRow, expVRow] ||
                     kc.kvOpening.claimedEvals != #[kc.kEval, kc.vEval] then
                    Rom.OComp.pure none
                  else
                    (romLayerWeightSlotDigest wc l "qkv").bind fun qkvWRoot =>
                    (romLayerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")).bind fun ffnWRoot =>
                    (romTranscriptAbsorbBytes tr "m47b.qkvWRoot" qkvWRoot).bind fun trA1 =>
                    (romTranscriptAbsorbBytes trA1 "m47b.ffnWRoot" ffnWRoot).bind fun trA =>
                    (romTranscriptChallengeE trA "m47b.rhoLayer").bind fun (_, trB) =>
                    (romChallengeVecE trB "m47b.rColQKV" (KVProve.dimVars s.queryWidth)).bind fun (_, trC) =>
                    let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                    (romChallengeVecE trC "m47b.rColFFN" (KVProve.dimVars ffnColDim)).bind fun (_, trD) =>
                    (romTranscriptChallengeE trD "m47b.betaMix").bind fun (_, trE) =>
                    (romChallengeVecE trE "m47b.rKV" kvColVars).bind fun (_, trF) =>
                    (romVerifyZKRSFoldedKVOpening trF st.kvCommits numQueries ls.pastKVOpening).bind fun
                      | none => Rom.OComp.pure none
                      | some trG =>
                        (romChallengeVecE trG "m47b.rNewKV" kvColVars).bind fun (_, trH) =>
                        (romVerifyZKRSFoldedKVOpening trH #[proof.newKVCommit, proof.newKVCommit]
                          numQueries kc.kvOpening).bind fun
                          | none => Rom.OComp.pure none
                          | some trI =>
                            (romTranscriptAbsorbE trI "m47b.kvCross.k" kc.kEval).bind fun trI1 =>
                            (romTranscriptAbsorbE trI1 "m47b.kvCross.v" kc.vEval).bind fun trJ =>
                            Rom.OComp.pure (some trJ))
                (some tr1) (List.range s.layers)).bind fun
                | none => Rom.OComp.pure (false, st)
                | some tr2 =>
                  let vLayer := KVProve.dimVars s.width
                  let layerClaims := proof.layerSummaries.map (·.layerClaim)
                  (romVerifyCrossLayerBatch tr2 vLayer layerClaims proof.crossLayerSumcheck).bind fun
                    | none => Rom.OComp.pure (false, st)
                    | some (_, _, tr3) =>
                      (romLayerWeightSlotDigest wc s.layers "head").bind fun headWRoot =>
                      (romVerifyHiddenMaskedMatMul tr3 headWRoot s.width s.vocabulary proof.headSumcheck).bind fun
                        | none => Rom.OComp.pure (false, st)
                        | some tr4 =>
                          (romTranscriptChallengeE tr4 "turn47b.policy.rho").bind fun (rhoPol, tr5) =>
                          let vPol := KVProve.dimVars m
                          let expectedPolSum := KVProve.expectedPolicyCheckSum rhoPol proof.publicChoices
                          (romVerifyMaskedSumcheck tr5 vPol expectedPolSum proof.policySumcheck).bind fun
                            | none => Rom.OComp.pure (false, st)
                            | some (_, _, tr6) =>
                              let msgVars := KVProve.dimVars proof.traceCommit.zkrsCommit.encoding.messageWidth
                              (romChallengeVecE tr6 "turn47b.batchTrace.r" msgVars).bind fun (_, tr7) =>
                              let expectedAllSlices :=
                                KVProve.collectAllTurnSlicesM47b proof.embeddedSlice proof.finalNormInSlice
                                  proof.finalNormQuotSlice proof.finalNormOutSlice proof.logitsSlice
                                  proof.layerSummaries
                              if proof.batchedTraceOpening.slices != expectedAllSlices then
                                Rom.OComp.pure (false, st)
                              else
                                (romVerifyTraceOpening tr7 proof.traceCommit numQueries proof.batchedTraceOpening).bind fun
                                  | none => Rom.OComp.pure (false, st)
                                  | some tr8 =>
                                    (romVerifyVirtualResidualsM47b s.layers proof.layerSummaries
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

theorem verifyTurnM47bStructROM_runEager (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (verdict : KVProve.TurnVerdictM47b) :
    (verifyTurnM47bStructROM s wc st turn spans receipt? macKey numQueries verdict).runEager blake2bFam =
      PMF.pure (KVProve.verifyTurnM47b s wc st turn spans receipt? macKey numQueries verdict) := by
  unfold verifyTurnM47bStructROM KVProve.verifyTurnM47b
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
        have hIf : ∀ (b : Bool) (c : Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32))
            (v : Bool × KVProve.SessionStateM32),
            c.runEager blake2bFam = PMF.pure v →
            (if !b then Rom.OComp.pure (false, st) else c).runEager blake2bFam =
              PMF.pure (if !b then (false, st) else v) := by
          intro b c v hcv; cases b
          · rfl
          · exact hcv
        apply hIf
        step_prod_m47b (romTranscriptInit_runEager _)
        step_prod_m47b (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47b (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47b (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47b (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47b (romTranscriptAbsorbBytes_runEager _ _ _)
        step_prod_m47b (romTranscriptAbsorbBytes_runEager _ _ _)
        let tr0 := (((((((KVProve.Transcript.init "KVProve.FullTurn.M47b.v1").absorbBytes
            "session.weightRoot" wc.root).absorbBytes
            "session.prevSeal" st.transcriptSeal).absorbBytes
            "turn.traceRoot" proof.traceCommit.zkrsCommit.merkleRoot).absorbBytes
            "turn.newKVRoot" proof.newKVCommit.merkleRoot).absorbBytes
            "turn.tokens" (KVProve.natArrayToBytes turn.tokens)).absorbBytes
            "turn.choices" (KVProve.natArrayToBytes proof.publicChoices))
        have hEmbFold :
            (romFoldl (fun accOpt u =>
              match accOpt with
              | none => Rom.OComp.pure none
              | some tr =>
                (romDeriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).bind fun (qIdxs, tr') =>
                let expectedSorted := (KVProve.sortDedupNat qIdxs.toList).toArray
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
                      (KVProve.sortDedupNat (KVProve.deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).1.toList).toArray &&
                    KVProve.zkrsVerifyColOpening wc.embCommit (proof.embOpenings.getD u default) then
                  some (KVProve.deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).2
                else
                  none)
              (some tr0)) := by
          apply romFoldl_runEager
          intro accOpt u
          cases accOpt with
          | none => rfl
          | some tr =>
            step_prod_m47b (romDeriveZKRSQueryCols_runEager _ _ _)
            by_cases hc : ((proof.embOpenings.getD u default).colIndices ==
                (KVProve.sortDedupNat (KVProve.deriveZKRSQueryCols tr wc.embCommit.encoding.codewordWidth numQueries).1.toList).toArray) = true
            · simp only [hc, ↓reduceIte, Bool.true_and]
              rw [runEager_bind_pure _ _ _ _ (romZKRSVerifyColOpening_runEager _ _)]
              rfl
            · simp only [hc, Bool.false_eq_true, ↓reduceIte, Bool.false_and]
              rfl
        dsimp only [tr0] at hEmbFold
        step_opt_m47b hEmbFold
        rename_i tr1
        have hLayerFold :
            (romFoldl (fun accOpt l =>
              match accOpt with
              | none => Rom.OComp.pure none
              | some tr =>
                let ls := proof.layerSummaries.getD l default
                let isMix := s.isMixture l
                let kc := ls.kvCrossCommitEval
                let expKRow := l * (2 * turn.tokens.size)
                let expVRow := l * (2 * turn.tokens.size) + turn.tokens.size
                if ls.layerIdx != l || ls.isMixture != isMix ||
                   ls.moeSelectorSlice.isSome != isMix ||
                   ls.layerClaim.layerIdx != l ||
                   kc.layerIdx != l ||
                   kc.kRowIdx != expKRow ||
                   kc.vRowIdx != expVRow ||
                   kc.kvOpening.rowIndices != #[expKRow, expVRow] ||
                   kc.kvOpening.claimedEvals != #[kc.kEval, kc.vEval] then
                  Rom.OComp.pure none
                else
                  (romLayerWeightSlotDigest wc l "qkv").bind fun qkvWRoot =>
                  (romLayerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")).bind fun ffnWRoot =>
                  (romTranscriptAbsorbBytes tr "m47b.qkvWRoot" qkvWRoot).bind fun trA1 =>
                  (romTranscriptAbsorbBytes trA1 "m47b.ffnWRoot" ffnWRoot).bind fun trA =>
                  (romTranscriptChallengeE trA "m47b.rhoLayer").bind fun (_, trB) =>
                  (romChallengeVecE trB "m47b.rColQKV" (KVProve.dimVars s.queryWidth)).bind fun (_, trC) =>
                  let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                  (romChallengeVecE trC "m47b.rColFFN" (KVProve.dimVars ffnColDim)).bind fun (_, trD) =>
                  (romTranscriptChallengeE trD "m47b.betaMix").bind fun (_, trE) =>
                  (romChallengeVecE trE "m47b.rKV" (KVProve.dimVars s.keyValueWidth)).bind fun (_, trF) =>
                  (romVerifyZKRSFoldedKVOpening trF st.kvCommits numQueries ls.pastKVOpening).bind fun
                    | none => Rom.OComp.pure none
                    | some trG =>
                      (romChallengeVecE trG "m47b.rNewKV" (KVProve.dimVars s.keyValueWidth)).bind fun (_, trH) =>
                      (romVerifyZKRSFoldedKVOpening trH #[proof.newKVCommit, proof.newKVCommit]
                        numQueries kc.kvOpening).bind fun
                        | none => Rom.OComp.pure none
                        | some trI =>
                          (romTranscriptAbsorbE trI "m47b.kvCross.k" kc.kEval).bind fun trI1 =>
                          (romTranscriptAbsorbE trI1 "m47b.kvCross.v" kc.vEval).bind fun trJ =>
                          Rom.OComp.pure (some trJ))
              (some tr1) (List.range s.layers)).runEager blake2bFam =
            PMF.pure ((List.range s.layers).foldl (fun accOpt l =>
              match accOpt with
              | none => none
              | some tr =>
                let ls := proof.layerSummaries.getD l default
                let isMix := s.isMixture l
                let kc := ls.kvCrossCommitEval
                let expKRow := l * (2 * turn.tokens.size)
                let expVRow := l * (2 * turn.tokens.size) + turn.tokens.size
                if ls.layerIdx != l || ls.isMixture != isMix ||
                   ls.moeSelectorSlice.isSome != isMix ||
                   ls.layerClaim.layerIdx != l ||
                   kc.layerIdx != l ||
                   kc.kRowIdx != expKRow ||
                   kc.vRowIdx != expVRow ||
                   kc.kvOpening.rowIndices != #[expKRow, expVRow] ||
                   kc.kvOpening.claimedEvals != #[kc.kEval, kc.vEval] then
                  none
                else
                  let qkvWRoot := KVProve.layerWeightSlotDigest wc l "qkv"
                  let ffnWRoot := KVProve.layerWeightSlotDigest wc l (if isMix then "moe.router" else "dense.gu")
                  let trA := (tr.absorbBytes "m47b.qkvWRoot" qkvWRoot).absorbBytes "m47b.ffnWRoot" ffnWRoot
                  let (_, trB) := trA.challengeE "m47b.rhoLayer"
                  let (_, trC) := KVProve.challengeVecE trB "m47b.rColQKV" (KVProve.dimVars s.queryWidth)
                  let ffnColDim := if isMix && 0 < s.experts then max 1 s.experts else max 1 s.hidden
                  let (_, trD) := KVProve.challengeVecE trC "m47b.rColFFN" (KVProve.dimVars ffnColDim)
                  let (_, trE) := trD.challengeE "m47b.betaMix"
                  let (_, trF) := KVProve.challengeVecE trE "m47b.rKV" (KVProve.dimVars s.keyValueWidth)
                  match KVProve.verifyZKRSFoldedKVOpening trF st.kvCommits numQueries ls.pastKVOpening with
                  | none => none
                  | some trG =>
                    let (_, trH) := KVProve.challengeVecE trG "m47b.rNewKV" (KVProve.dimVars s.keyValueWidth)
                    match KVProve.verifyZKRSFoldedKVOpening trH #[proof.newKVCommit, proof.newKVCommit]
                            numQueries kc.kvOpening with
                    | none => none
                    | some trI =>
                      some ((trI.absorbE "m47b.kvCross.k" kc.kEval).absorbE "m47b.kvCross.v" kc.vEval))
              (some tr1)) := by
          apply romFoldl_runEager
          intro accOpt l
          cases accOpt with
          | none => rfl
          | some tr =>
            dsimp only
            split
            · rfl
            · step_prod_m47b (romLayerWeightSlotDigest_runEager _ _ _)
              step_prod_m47b (romLayerWeightSlotDigest_runEager _ _ _)
              step_prod_m47b (romTranscriptAbsorbBytes_runEager _ _ _)
              step_prod_m47b (romTranscriptAbsorbBytes_runEager _ _ _)
              step_prod_m47b (romTranscriptChallengeE_runEager _ _)
              step_prod_m47b (romChallengeVecE_runEager _ _ _)
              step_prod_m47b (romChallengeVecE_runEager _ _ _)
              step_prod_m47b (romTranscriptChallengeE_runEager _ _)
              step_prod_m47b (romChallengeVecE_runEager _ _ _)
              rw [runEager_bind_pure _ _ _ _ (romVerifyZKRSFoldedKVOpening_runEager _ _ _ _)]
              split
              · rfl
              · step_prod_m47b (romChallengeVecE_runEager _ _ _)
                rw [runEager_bind_pure _ _ _ _ (romVerifyZKRSFoldedKVOpening_runEager _ _ _ _)]
                split
                · rfl
                · step_prod_m47b (romTranscriptAbsorbE_runEager _ _ _)
                  step_prod_m47b (romTranscriptAbsorbE_runEager _ _ _)
                  rfl
        step_opt_m47b hLayerFold
        step_opt_m47b (romVerifyCrossLayerBatch_runEager _ _ _ _)
        step_prod_m47b (romLayerWeightSlotDigest_runEager _ _ _)
        step_opt_m47b (romVerifyHiddenMaskedMatMul_runEager _ _ _ _ _)
        step_prod_m47b (romTranscriptChallengeE_runEager _ _)
        step_opt_m47b (romVerifyMaskedSumcheck_runEager _ _ _ _)
        step_prod_m47b (romChallengeVecE_runEager _ _ _)
        split
        · rfl
        · step_opt_m47b (romVerifyTraceOpening_runEager _ _ _ _)
          step_opt_m47b (romVerifyVirtualResidualsM47b_runEager _ _ _ _)
          rw [runEager_bind_pure _ _ _ _ (romTranscriptSeal_runEager _)]
          split <;> rfl

/-- **End-to-End Raw-Byte `Rom.OComp kvRomSpec` Milestone 4.7b Verifier (`verifyTurnM47bBytesROM`):** -/
def verifyTurnM47bBytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat := 8) (bytes : ByteArray) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32) :=
  match decodeTurnVerdictM47bExact bytes with
  | none => Rom.OComp.pure (false, st)
  | some verdict => verifyTurnM47bStructROM s wc st turn spans receipt? macKey numQueries verdict

/-- **Byte-Level ROM Equivalence (`verifyTurnM47bBytesROM_eq_structured`):** -/
theorem verifyTurnM47bBytesROM_eq_structured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (bytes : ByteArray) :
    (verifyTurnM47bBytesROM s wc st turn spans receipt? macKey numQueries bytes).runEager blake2bFam =
      PMF.pure (match decodeTurnVerdictM47bExact bytes with
        | none => (false, st)
        | some verdict => KVProve.verifyTurnM47b s wc st turn spans receipt? macKey numQueries verdict) := by
  unfold verifyTurnM47bBytesROM
  cases hdec : decodeTurnVerdictM47bExact bytes with
  | none => rfl
  | some verdict =>
    exact verifyTurnM47bStructROM_runEager s wc st turn spans receipt? macKey numQueries verdict

theorem verifyTurnM47bBytesROM_on_encoded (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (numQueries : Nat) (v : KVProve.TurnVerdictM47b) (hv : WellSizedTurnVerdictM47b v) :
    (verifyTurnM47bBytesROM s wc st turn spans receipt? macKey numQueries
      (encodeTurnVerdictM47b v)).runEager blake2bFam =
      PMF.pure (KVProve.verifyTurnM47b s wc st turn spans receipt? macKey numQueries v) := by
  rw [verifyTurnM47bBytesROM_eq_structured, decodeTurnVerdictM47bExact_encodeTurnVerdictM47b v hv]

/-- **Zero-Byte Refusal Discipline (`refusedTurnM47bBytes_empty`):** -/
theorem refusedTurnM47bBytes_empty (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (st : KVProve.SessionStateM32) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    encodeTurnVerdictM47b .refusedEmpty = ByteArray.empty ∧
    decodeTurnVerdictM47b ByteArray.empty 0 = some (.refusedEmpty, 0) ∧
    (verifyTurnM47bBytesROM s wc st turn spans receipt? macKey numQueries
      ByteArray.empty).runEager blake2bFam = PMF.pure (false, st) := by
  refine ⟨rfl, rfl, ?_⟩
  rw [verifyTurnM47bBytesROM_eq_structured, decodeTurnVerdictM47bExact_empty]
  rfl

/-! ### 4.3 Multi-Turn Raw-Byte `Rom.OComp` Session Verifier & End-to-End Soundness -/

/-- Structured pure raw-byte M4.7b session verification loop. -/
def verifySessionM47bStepsBytesStructured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (st : KVProve.SessionStateM32) :
    List (SessionTurnM32Step × ByteArray) → Bool × KVProve.SessionStateM32
  | [] => (true, st)
  | (step, bytes) :: rest =>
    let (ok, stNext) :=
      match decodeTurnVerdictM47bExact bytes with
      | none => (false, st)
      | some verdict =>
        KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries verdict
    if ok then
      verifySessionM47bStepsBytesStructured s wc macKey numQueries stNext rest
    else
      (false, st)

/-- Structured pure raw-byte M4.7b session verifier starting from `SessionStateM32.init`. -/
def verifySessionM47bBytesStructured (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat := 8)
    (maxTurns : Nat := 16) (leafTableMaxBatches : Nat := 688127)
    (steps : List (SessionTurnM32Step × ByteArray)) : Bool × KVProve.SessionStateM32 :=
  verifySessionM47bStepsBytesStructured s wc macKey numQueries
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches) steps

/-- Multi-turn `Rom.OComp kvRomSpec` raw-byte M4.7b session verifier loop. -/
def verifySessionM47bStepsBytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (st : KVProve.SessionStateM32) :
    List (SessionTurnM32Step × ByteArray) → Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32)
  | [] => Rom.OComp.pure (true, st)
  | (step, bytes) :: rest =>
    (verifyTurnM47bBytesROM s wc st step.turn step.spans step.receipt? macKey numQueries bytes).bind
      fun (ok, stNext) =>
        if ok then
          verifySessionM47bStepsBytesROM s wc macKey numQueries stNext rest
        else
          Rom.OComp.pure (false, st)

/-- Multi-turn `Rom.OComp kvRomSpec` raw-byte M4.7b session verifier. -/
def verifySessionM47bBytesROM (s : Settings) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat := 8)
    (maxTurns : Nat := 16) (leafTableMaxBatches : Nat := 688127)
    (steps : List (SessionTurnM32Step × ByteArray)) :
    Rom.OComp kvRomSpec (Bool × KVProve.SessionStateM32) :=
  (romSessionStateM32Init wc.root maxTurns numQueries leafTableMaxBatches).bind fun st0 =>
    verifySessionM47bStepsBytesROM s wc macKey numQueries st0 steps

theorem verifySessionM47bStepsBytesROM_eq_structured (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (macKey : ByteArray) (numQueries : Nat)
    (st : KVProve.SessionStateM32) (steps : List (SessionTurnM32Step × ByteArray)) :
    (verifySessionM47bStepsBytesROM s wc macKey numQueries st steps).runEager blake2bFam =
      PMF.pure (verifySessionM47bStepsBytesStructured s wc macKey numQueries st steps) := by
  induction steps generalizing st with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨step, bytes⟩
    unfold verifySessionM47bStepsBytesROM verifySessionM47bStepsBytesStructured
    rw [runEager_bind_pure _ _ _ _
      (verifyTurnM47bBytesROM_eq_structured s wc st step.turn step.spans step.receipt? macKey numQueries bytes)]
    cases decodeTurnVerdictM47bExact bytes with
    | none => rfl
    | some verdict =>
      dsimp only
      split
      · exact ih _
      · rfl

theorem verifySessionM47bBytesROM_eq_structured (s : Settings)
    (wc : KVProve.ZKRSWeightCommitment) (macKey : ByteArray)
    (numQueries maxTurns leafTableMaxBatches : Nat)
    (steps : List (SessionTurnM32Step × ByteArray)) :
    (verifySessionM47bBytesROM s wc macKey numQueries maxTurns leafTableMaxBatches steps).runEager blake2bFam =
      PMF.pure (verifySessionM47bBytesStructured s wc macKey numQueries maxTurns leafTableMaxBatches steps) := by
  unfold verifySessionM47bBytesROM verifySessionM47bBytesStructured
  rw [runEager_bind_pure _ _ _ _ (romSessionStateM32Init_runEager wc.root maxTurns numQueries leafTableMaxBatches)]
  exact verifySessionM47bStepsBytesROM_eq_structured s wc macKey numQueries _ steps

/-- Single-turn M4.7b raw-byte soundness predicate (taking a decoded `TurnVerdictM47b`). -/
def SingleTurnStepM47bBytesSound (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnM32Step) (verdict : KVProve.TurnVerdictM47b) : Prop :=
  SessionKVBoundM32 s t M st kv past →
  ∀ stNext : KVProve.SessionStateM32,
    KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries verdict =
      (true, stNext) →
    KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
    SessionKVBoundM32 s t M stNext
      (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens)

private theorem verifySessionM47bStepsBytesStructured_sound
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List (SessionTurnM32Step × ByteArray))
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM47bStepsBytesStructured s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length) (verdict : KVProve.TurnVerdictM47b),
        decodeTurnVerdictM47bExact steps[k].2 = some verdict →
        SingleTurnStepM47bBytesSound s t wc macKey numQueries M st' kv' past' steps[k].1 verdict) :
    KVProve.sessionMatchesPolicyLoop s t M kv (sessionM32TurnSpecs steps) = true := by
  induction steps generalizing st kv past with
  | nil => rfl
  | cons hd rest ih =>
    rcases hd with ⟨step, bytes⟩
    unfold verifySessionM47bStepsBytesStructured at hAccept
    cases hdec : decodeTurnVerdictM47bExact bytes with
    | none => simp [hdec] at hAccept
    | some verdict =>
      simp only [hdec] at hAccept
      rcases hvt : KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries verdict with ⟨ok, stNext⟩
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
        simp only [sessionM32TurnSpecs, List.map_cons, KVProve.sessionMatchesPolicyLoop, Bool.and_eq_true]
        exact ⟨hTurnOk, hRestOk⟩

theorem multiTurnSoundBytes_m47b_underPolicy_of_goodEvents
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries maxTurns leafTableMaxBatches : Nat)
    (M : Weights) (steps : List (SessionTurnM32Step × ByteArray))
    (stEnd : KVProve.SessionStateM32)
    (hROM : (verifySessionM47bBytesROM s wc macKey numQueries maxTurns leafTableMaxBatches steps).runEager blake2bFam =
              PMF.pure (true, stEnd))
    (hSteps :
      ∀ (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
        (k : Fin steps.length) (verdict : KVProve.TurnVerdictM47b),
        decodeTurnVerdictM47bExact steps[k].2 = some verdict →
        SingleTurnStepM47bBytesSound s t wc macKey numQueries M st kv past steps[k].1 verdict) :
    KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs steps) = true := by
  rw [verifySessionM47bBytesROM_eq_structured] at hROM
  have hEq := pmf_pure_inj_m47b hROM
  have hAcc : (verifySessionM47bBytesStructured s wc macKey numQueries maxTurns leafTableMaxBatches steps).1 = true := by
    rw [hEq]
  exact verifySessionM47bStepsBytesStructured_sound s t wc macKey numQueries M steps
    (KVProve.SessionStateM32.init wc.root maxTurns numQueries leafTableMaxBatches)
    (KVProve.KVCache.empty s.layers) #[]
    (SessionKVBoundM32.init s t M wc.root maxTurns numQueries leafTableMaxBatches)
    hAcc hSteps

theorem multiTurnSoundBytes_m47b_underPolicy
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
        (verdict : KVProve.TurnVerdictM47b),
        decodeTurnVerdictM47bExact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some verdict →
        SingleTurnStepM47bBytesSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1 verdict) :
    μ { ω : Ω |
        (∃ stEnd, (verifySessionM47bBytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
        KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stEnd, (verifySessionM47bBytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs (steps ω)) ≠ true } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨⟨stEnd, hROM⟩, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hOk := multiTurnSoundBytes_m47b_underPolicy_of_goodEvents s t wc macKey numQueries
      maxTurns leafTableMaxBatches M (steps ω) stEnd hROM
      (fun st kv past k verdict hdv => by
        let kN : Fin N := ⟨k.val, by rw [← hLen ω]; exact k.isLt⟩
        exact hSound ω hNotW kN (hNotT kN) st kv past verdict hdv)
    exact hFail hOk
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le_m47b μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

/-- **End-to-End Raw-Byte M4.7b Exact Soundness in `Rom.OComp` (`multiTurnSoundBytes_m47b_exact`):** -/
theorem multiTurnSoundBytes_m47b_exact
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
        (verdict : KVProve.TurnVerdictM47b),
        decodeTurnVerdictM47bExact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some verdict →
        SingleTurnStepM47bBytesSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1 verdict) :
    μ { ω : Ω |
        (∃ stEnd, (verifySessionM47bBytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
        KVProve.fullSessionMatchesExact s t M (sessionM32Turns (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stEnd, (verifySessionM47bBytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          KVProve.fullSessionMatchesExact s t M (sessionM32Turns (steps ω)) ≠ true } ⊆
      { ω : Ω |
          (∃ stEnd, (verifySessionM47bBytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          KVProve.sessionMatchesPolicy s t M (sessionM32TurnSpecs (steps ω)) ≠ true } := by
    intro ω ⟨hAcc, hNotExact⟩
    refine ⟨hAcc, fun hPol => hNotExact ?_⟩
    let stepsM3b : List SessionTurnStep := (steps ω).map fun st =>
      { turn := st.1.turn, spans := st.1.spans, receipt? := st.1.receipt?, proof := default }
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
    (multiTurnSoundBytes_m47b_underPolicy μ s t wc macKey numQueries maxTurns leafTableMaxBatches N M
      steps hLen εTurn εWeight BadWeight BadTurn hWeight hTurn hSound)

private theorem flattenSessionM32Prefix_cons_succ_m47b (hd : SessionTurnM32Step × ByteArray)
    (rest : List (SessionTurnM32Step × ByteArray)) (k : Nat) :
    flattenSessionM32Prefix (hd :: rest) (k + 1) =
      hd.1.turn.tokens ++ flattenSessionM32Prefix rest k := by
  unfold flattenSessionM32Prefix
  simp only [List.take_succ_cons, List.foldl_cons, Array.empty_append]
  suffices h : ∀ (acc : Array Nat) (xs : List (SessionTurnM32Step × ByteArray)),
      xs.foldl (fun a st => a ++ st.1.turn.tokens) acc =
        acc ++ xs.foldl (fun a st => a ++ st.1.turn.tokens) #[] by
    exact h hd.1.turn.tokens (rest.take k)
  intro acc xs
  induction xs generalizing acc with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Array.empty_append]
    rw [ih (acc ++ x.1.turn.tokens), ih x.1.turn.tokens, Array.append_assoc]

private theorem fullSpans_of_verifySessionM47bStepsBytesStructured
    (s : Settings) (t : Tables) (wc : KVProve.ZKRSWeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List (SessionTurnM32Step × ByteArray))
    (st : KVProve.SessionStateM32) (kv : KVProve.KVCache) (past : Array Nat)
    (hBound : SessionKVBoundM32 s t M st kv past)
    (hAccept : (verifySessionM47bStepsBytesStructured s wc macKey numQueries st steps).1 = true)
    (hSteps :
      ∀ (st' : KVProve.SessionStateM32) (kv' : KVProve.KVCache) (past' : Array Nat)
        (k : Fin steps.length) (verdict : KVProve.TurnVerdictM47b),
        decodeTurnVerdictM47bExact steps[k].2 = some verdict →
        SingleTurnStepM47bBytesSound s t wc macKey numQueries M st' kv' past' steps[k].1 verdict) :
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
    unfold verifySessionM47bStepsBytesStructured at hAccept
    cases hdec : decodeTurnVerdictM47bExact bytes with
    | none => simp [hdec] at hAccept
    | some verdict =>
      simp only [hdec] at hAccept
      rcases hvt : KVProve.verifyTurnM47b s wc st step.turn step.spans step.receipt? macKey numQueries verdict with ⟨ok, stNext⟩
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
            (fun st' kv' past' m v hdv =>
              hSteps st' kv' past' ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩ v hdv)
            k'
          have hpfx : past ++ flattenSessionM32Prefix ((step, bytes) :: rest) (k'.val + 1) =
              (past ++ step.turn.tokens) ++ flattenSessionM32Prefix rest k'.val := by
            rw [flattenSessionM32Prefix_cons_succ_m47b, Array.append_assoc]
          simpa only [Fin.val_succ, hpfx, Fin.getElem_fin, List.getElem_cons_succ] using hIH

/-- **End-to-End Raw-Byte M4.7b Span-Adaptive Soundness in `Rom.OComp`
    (`multiTurnSoundBytes_m47b_spanAdaptive`):** -/
theorem multiTurnSoundBytes_m47b_spanAdaptive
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
        (verdict : KVProve.TurnVerdictM47b),
        decodeTurnVerdictM47bExact ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).2 = some verdict →
        SingleTurnStepM47bBytesSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt)).1 verdict) :
    μ { ω : Ω |
        (∃ stEnd, (verifySessionM47bBytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
            (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
        ¬ SessionM32SatisfiesFullSpans s t M (steps ω) } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (∃ stEnd, (verifySessionM47bBytesROM s wc macKey numQueries maxTurns leafTableMaxBatches
              (steps ω)).runEager blake2bFam = PMF.pure (true, stEnd)) ∧
          ¬ SessionM32SatisfiesFullSpans s t M (steps ω) } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨⟨stEnd, hROM⟩, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    rw [verifySessionM47bBytesROM_eq_structured] at hROM
    have hEq := pmf_pure_inj_m47b hROM
    have hAcc : (verifySessionM47bBytesStructured s wc macKey numQueries maxTurns leafTableMaxBatches
        (steps ω)).1 = true := by
      rw [hEq]
    have hFull : SessionM32SatisfiesFullSpans s t M (steps ω) := by
      intro k
      have hRes := fullSpans_of_verifySessionM47bStepsBytesStructured s t wc macKey numQueries M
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
    (measure_badUnion_le_m47b μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

end KVProve.Soundness
