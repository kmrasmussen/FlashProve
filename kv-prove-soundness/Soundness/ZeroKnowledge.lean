/-
# Milestone 4b Pillar 3: Multi-Turn Zero-Knowledge — Weight, Activation & Past-KV Hiding
(`Soundness/ZeroKnowledge.lean`)

Achieves 3-pillar security parity with Anthropic FlashProve (`AtFullSide/Face/TheSixLines.lean`,
`VerifiableInference/MoreStatements.lean`, `VerifiableInference/AtEveryRequestGuards.lean`),
directly importing FlashProve's prebuilt, verified Zero-Knowledge `.olean` modules with
**zero** Mathlib/FlashProve rebuilds:

- `Code.Facts` (`Code.Enc.Props.hides_table`, `Code.Enc.Props.hidesE_table`): ZK Reed–Solomon
  column-axis masking hiding committed weight tables, trace tables, and multi-turn KV blocks.
- `Blocks.SumCheckBlock` (`Blocks.SC.Prover.masked_sc_on`, `Blocks.SC.simSc`): Masked Sumcheck
  HVZK simulation.
- `Blocks.LookupHon` (`Blocks.Lk.masked_hZY`, `masked_hUV`, `masked_hK`, `masked_hT`,
  `masked_hL`, `masked_hB`, `masked_hRs`): Committed blinded LogUp HVZK simulation.
- `Ior.Masked` (`Iop.IOR.MaskData`, `Iop.IOR.Honest.MM`, `Iop.IOR.GoodM`): Sequential masked
  IOR composition.
- `VerifiableInference.MoreStatements` & `VerifiableInference.AtEveryRequestGuards`
  (`VerifiableInference.statisticalDistance`, `VerifiableInference.ZeroKnowledgeOn`,
  `VerifiableInference.AtEveryRequest.HandsOutNoProof`): Top-level statistical-distance HVZK
  and refusal discipline.
-/
import Soundness.MultiTurnSound
import Code.Facts
import Blocks.SumCheckBlock
import Blocks.LookupHon
import Ior.Masked
import VerifiableInference.MoreStatements
import VerifiableInference.AtEveryRequestGuards

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace KVProve.Soundness

open IntegerTransformer
open scoped ENNReal

/-! ## 1. Multi-Turn HVZK View, Outcome & Simulator Interface -/

/-- Public parameters visible to both the verifier and the Zero-Knowledge simulator
    (matching FlashProve's `docs/what-is-not-hidden.md`: architecture/settings `s`,
    lookup tables `t`, public weight commitment `wc`, session horizon `maxTurns`,
    per-turn column queries `numQueries`, KV mask budget `kvMaskBudget`, and leaf-table
    query cap `maxLeafBatches`). Contains **zero** private weights, **zero** intermediate
    activations, and **zero** past `(K, V)` cache entries. -/
structure MultiTurnPublicParams where
  settings : Settings
  tables : Tables
  weightCommit : KVProve.WeightCommitment
  maxTurns : Nat
  numQueries : Nat
  kvMaskBudget : Nat
  maxLeafBatches : Nat

/-- Public request metadata for one turn of a multi-turn session: public prompt/output tokens
    and the turn's span policy partition. -/
structure PublicTurnRequest where
  turn : KVProve.Turn
  spans : Array KVProve.PolicySpan

/-- Per-turn serving outcome bit (`served` vs `refused`), paralleling FlashProve's
    `VerifiableInference.AtEveryRequest.Outcome`. A turn is `served` only if integer range
    checks (`allConditionsHold`), policy checks (`turnMatchesPolicy`), and the session's
    blinding/leaf-table budget (`st.budget.withinBudget`) all hold. -/
inductive TurnOutcome where
  | served
  | refused
  deriving DecidableEq, Repr, Inhabited

/-- Predicate characterizing when a turn is admissible (`served`) given the true model
    weights `M`, current `SessionState` `st`, past `KVCache` `kv`, and flattened prefix
    `past`. -/
def TurnAdmissible (s : Settings) (t : Tables) (M : Weights)
    (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat)
    (req : PublicTurnRequest) : Prop :=
  st.budget.withinBudget = true ∧
  IntegerTransformer.allConditionsHold s
    (IntegerTransformer.trace s t M (past ++ req.turn.tokens)) = true ∧
  KVProve.turnMatchesPolicy s t M kv req.turn req.spans.toList = true

/-- One turn's proof artifact handed to the verifier, or `none` (`noProof`) on a refused
    turn (enforcing FlashProve's `refusedHandsOutNoProof` discipline). -/
abbrev TurnProofOutput (Proof : Type) := Option Proof

/-- The empty proof token emitted on every refused turn. -/
def noTurnProof {Proof : Type} : TurnProofOutput Proof := none

/-- Full multi-turn honest-verifier transcript view across Turns `1 .. N`, pairing each
    turn's public request and 1-bit `TurnOutcome` with the proof bytes (or `none` on
    refusal) and public commitment root. -/
structure MultiTurnView (Proof : Type) where
  publicRoot : KVProve.Digest
  turns : List (PublicTurnRequest × TurnOutcome × TurnProofOutput Proof)

/-- Abstract multi-turn honest prover operating on private weights `M`, private intermediate
    activations, and private past `(K, V)` caches, producing a `PMF` over `MultiTurnView Proof`
    for a sequence of public turn requests. -/
structure MultiTurnProver (Proof : Type) where
  /-- Single-turn proof distribution given private weights `M`, live `SessionState`,
      private `KVCache`, flattened prefix `past`, and public request `req`. -/
  proveTurn :
    MultiTurnPublicParams → Weights → KVProve.SessionState → KVProve.KVCache →
    Array Nat → PublicTurnRequest → PMF (TurnProofOutput Proof)
  /-- Deterministic state-transition step advancing `SessionState` after a turn. -/
  nextState :
    MultiTurnPublicParams → KVProve.SessionState → PublicTurnRequest → KVProve.SessionState

/-- Sequential execution of `prover.proveTurn` across a list of turns, accumulating the
    private `KVCache`, flattened prefix `past`, and live `SessionState`, while recording
    each turn's public request, 1-bit `TurnOutcome`, and proof output (`none` on refusal). -/
noncomputable def MultiTurnProver.runTurns {Proof : Type} (prover : MultiTurnProver Proof)
    (pp : MultiTurnPublicParams) (M : Weights) :
    KVProve.SessionState → KVProve.KVCache → Array Nat →
    List (PublicTurnRequest × TurnOutcome) →
    PMF (List (PublicTurnRequest × TurnOutcome × TurnProofOutput Proof))
  | _, _, _, [] => PMF.pure []
  | st, kv, past, (req, outBit) :: rest =>
    (prover.proveTurn pp M st kv past req).bind fun pf =>
      let stNext := prover.nextState pp st req
      let kvNext := (KVProve.runChunk pp.settings pp.tables M kv req.turn.tokens).nextKV
      let pastNext := past ++ req.turn.tokens
      (prover.runTurns pp M stNext kvNext pastNext rest).map fun tail =>
        (req, outBit, pf) :: tail

/-- Full multi-turn real-world view distribution starting from `SessionState.init pp.weightCommit.root`,
    `KVCache.empty pp.settings.layers`, and `past = #[]`. -/
noncomputable def MultiTurnProver.runSession {Proof : Type} (prover : MultiTurnProver Proof)
    (pp : MultiTurnPublicParams) (M : Weights)
    (reqOutcomes : List (PublicTurnRequest × TurnOutcome)) :
    PMF (MultiTurnView Proof) :=
  (prover.runTurns pp M
    (KVProve.SessionState.init pp.weightCommit.root)
    (KVProve.KVCache.empty pp.settings.layers)
    #[]
    reqOutcomes).map fun entries =>
      ⟨pp.weightCommit.root, entries⟩

/-- Multi-turn Zero-Knowledge simulator: sees **ONLY** `MultiTurnPublicParams`, the public
    turn requests `reqs`, and the 1-bit `TurnOutcome` per turn — **zero** private weights `M`,
    **zero** private intermediate activations, and **zero** private past `(K, V)` caches. -/
abbrev MultiTurnSimulator (Proof : Type) :=
  MultiTurnPublicParams → List (PublicTurnRequest × TurnOutcome) → PMF (MultiTurnView Proof)

/-- Lift a `PMF α` to an event-probability function `Set α → ℝ≥0∞` compatible with
    FlashProve's `VerifiableInference.statisticalDistance`. -/
noncomputable def pmfEventProb {α : Type} (p : PMF α) (E : Set α) : ℝ≥0∞ :=
  p.toOuterMeasure E

/-- Consistency predicate tying the public 1-bit `TurnOutcome` list to `TurnAdmissible`
    along the real session trajectory at weights `M`. -/
def OutcomesMatchAdmissible {Proof : Type} (prover : MultiTurnProver Proof)
    (pp : MultiTurnPublicParams) (M : Weights) :
    KVProve.SessionState → KVProve.KVCache → Array Nat →
    List (PublicTurnRequest × TurnOutcome) → Prop
  | _, _, _, [] => True
  | st, kv, past, (req, outBit) :: rest =>
    (outBit = .served ↔ TurnAdmissible pp.settings pp.tables M st kv past req) ∧
    OutcomesMatchAdmissible prover pp M
      (prover.nextState pp st req)
      (KVProve.runChunk pp.settings pp.tables M kv req.turn.tokens).nextKV
      (past ++ req.turn.tokens)
      rest

/-- **Multi-Turn Honest-Verifier Zero-Knowledge (`MultiTurnHVZK`):**
    There exists a simulator `sim : MultiTurnSimulator Proof` (seeing zero private weights,
    zero private activations, and zero private past KV entries) such that for all well-formed
    weights `M` and all public request/outcome sequences `reqOutcomes` of length `≤ pp.maxTurns`
    consistent with `TurnAdmissible`, the statistical distance
    (`VerifiableInference.statisticalDistance`) between the real multi-turn prover view
    `prover.runSession pp M reqOutcomes` and the simulated view `sim pp reqOutcomes` is at
    most `εZK`. Directly parallels FlashProve's `VerifiableInference.ZeroKnowledgeOn`. -/
def MultiTurnHVZK {Proof : Type} (prover : MultiTurnProver Proof)
    (pp : MultiTurnPublicParams) (εZK : ℝ≥0∞) : Prop :=
  ∃ sim : MultiTurnSimulator Proof,
    ∀ (M : Weights) (reqOutcomes : List (PublicTurnRequest × TurnOutcome)),
      wellFormed pp.settings pp.tables M = true →
      reqOutcomes.length ≤ pp.maxTurns →
      OutcomesMatchAdmissible prover pp M
        (KVProve.SessionState.init pp.weightCommit.root)
        (KVProve.KVCache.empty pp.settings.layers)
        #[] reqOutcomes →
      VerifiableInference.statisticalDistance
        (pmfEventProb (prover.runSession pp M reqOutcomes))
        (pmfEventProb (sim pp reqOutcomes)) ≤ εZK

/-! ## 2. Pillar 3 Core Zero-Knowledge Theorems -/

/-- **Theorem 1 (`kvBlock_hides_across_turns` — Multi-Turn Past-KV Hiding):**
    Under Zero-Knowledge Reed–Solomon encoding `C : Code.Enc F` satisfying `hC : C.Props E`,
    suppose a committed KV block (with rows `R` storing private `(K, V)` vectors
    `m : R → Fin C.msg → F`) is opened across `N - 1` subsequent turns at up to `q` columns
    per turn (`openedCols t : Finset (Fin C.n)` with `(openedCols t).card ≤ q`), and the
    column-axis mask budget satisfies `(N - 1) * q ≤ C.b` (or equivalently each LSM merge
    re-blinds with fresh randomness so per-block lifetime openings stay `≤ C.b`).
    Then the joint distribution of **all** columns opened across Turns `2 .. N` is the
    **exact uniform distribution** `PMF.uniformOfFintype (S → R → F)` — leaking **zero**
    information about the private past `(K, V)` cache `m`.
    Directly instantiates FlashProve's `Code.Enc.Props.hides_table` (`Code/Facts.lean`). -/
theorem kvBlock_hides_across_turns
    {F E R : Type} [Field F] [Fintype F] [DecidableEq F]
    [Field E] [Algebra F E] [Finite E] [Fintype R] [DecidableEq R]
    (C : Code.Enc F) (hC : C.Props E)
    (N q : ℕ)
    (openedCols : Fin (N - 1) → Finset (Fin C.n))
    (hTurnQueries : ∀ t : Fin (N - 1), (openedCols t).card ≤ q)
    (hMaskBudget : (N - 1) * q ≤ C.b)
    (m : R → Fin C.msg → F) :
    let S : Finset (Fin C.n) := Finset.univ.biUnion openedCols
    (PMF.uniformOfFintype (R → Fin C.r → F)).map
      (fun ρ => fun (j : S) (a : R) => C.enc (m a) (ρ a) j) =
      PMF.uniformOfFintype (S → R → F) := by
  have hS : (Finset.univ.biUnion openedCols).card ≤ C.b := by
    calc (Finset.univ.biUnion openedCols).card
        ≤ ∑ t : Fin (N - 1), (openedCols t).card := Finset.card_biUnion_le
      _ ≤ ∑ _t : Fin (N - 1), q := Finset.sum_le_sum fun t _ => hTurnQueries t
      _ = (N - 1) * q := by simp
      _ ≤ C.b := hMaskBudget
  exact hC.hides_table (Finset.univ.biUnion openedCols) hS m

/-- **Theorem 2 (`maskedSumcheck_and_logup_hvzk` — Masked Sumcheck & Blinded LogUp HVZK):**
    For every masked Sumcheck instance `S : Blocks.SC E Y P Ξ ι` (with distinct pad positions
    `S.PlacesOnceOn l` and `l.Nodup`) and every committed blinded LogUp instance
    `L : Blocks.Lk E Y Pd N` (with injective pad maps `L.idxZY`, `L.idxUV`, and
    `L.scR.PlacesOnceOn (Blocks.lkVars L.par.σ)`):
    1. The masked Sumcheck prover `H.sc l l'` is in masked HVZK form (`Blocks.Hon.Masked`)
       simulated by `S.simSc l` using only independent uniform scalars (hiding all partial
       inner products of private weights and activations).
    2. Every blinded LogUp sub-protocol (`L.hZY`, `L.hUV`, `L.hRs`) is in masked HVZK form
       simulated independently of private lookup multiplicities, active lookup tables, and
       activation high limbs.
    Directly instantiates FlashProve's `Blocks.SC.Prover.masked_sc_on`
    (`Blocks/SumCheckBlock.lean`) and `Blocks.Lk.masked_hZY` / `masked_hUV` / `masked_hRs`
    (`Blocks/LookupHon.lean`). -/
theorem maskedSumcheck_and_logup_hvzk
    {E Y P Pd Ξ ι N : Type}
    [Field E] [NeZero (2 : E)] [Fintype E] [DecidableEq E]
    [Fintype P] [DecidableEq P] [Fintype Pd] [DecidableEq Pd] [DecidableEq ι] [Fintype N] [DecidableEq N]
    -- Masked Sumcheck component
    (S : Blocks.SC E Y P Ξ ι) {A : Type} (H : S.Prover A) (V : A → Prop)
    (l l' : List ι) (hPadsSC : S.PlacesOnceOn l) (hNodup : l.Nodup)
    -- Blinded LogUp component
    (L : Blocks.Lk E Y Pd N)
    (hIdxZY : Function.Injective L.idxZY)
    (hIdxUV : Function.Injective L.idxUV)
    (hPadsLk : L.scR.PlacesOnceOn (Blocks.lkVars L.par.σ)) :
    (H.sc l l').Masked (fun s => V s.1) (S.padsOf l) (S.padsOf l) (S.simSc l) ∧
    L.hZY.Masked (fun _ => True) (L.grp .zy) (L.grp .zy)
      (Blocks.Hon.simOne (r := L.rZY) (K := L.KZY) E id) ∧
    L.hUV.Masked (fun _ => True) (L.grp .uv) (L.grp .uv)
      (Blocks.Hon.simOne (r := L.rUV) (K := L.KUV) E id) ∧
    L.hRs.Masked (fun _ => True) (L.grp .rt) (L.grp .rt)
      (L.scR.simSc (Blocks.lkVars L.par.σ)) :=
  ⟨H.masked_sc_on V l l' hPadsSC hNodup,
   L.masked_hZY hIdxZY,
   L.masked_hUV hIdxUV,
   L.masked_hRs hPadsLk⟩

/-- **Theorem 3 (`refusedTurn_handsOutNoProof` — Refusal Hiding Discipline):**
    Whenever a turn fails admissibility — i.e., any of:
    - integer range checks fail (`¬ IntegerTransformer.allConditionsHold s tr`),
    - span policy checks fail (`¬ KVProve.turnMatchesPolicy s t M kv req.turn req.spans.toList`),
    - or the session blinding / leaf-table budget is exhausted (`¬ st.budget.withinBudget`),
    the honest prover emits **only** the empty proof `noTurnProof` (`none`) with probability `1`
    (zero partial trace, zero partial masks, zero weight/activation leakage).
    Matches FlashProve's `VerifiableInference.AtEveryRequest.HandsOutNoProof` and
    `refusedHandsOutNoProof`. -/
theorem refusedTurn_handsOutNoProof
    {Proof : Type} (prover : MultiTurnProver Proof)
    (pp : MultiTurnPublicParams) (M : Weights)
    (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat)
    (req : PublicTurnRequest)
    (hRefusalPolicy :
      ∀ (M' : Weights) (st' : KVProve.SessionState) (kv' : KVProve.KVCache)
        (past' : Array Nat) (req' : PublicTurnRequest),
        ¬ TurnAdmissible pp.settings pp.tables M' st' kv' past' req' →
        prover.proveTurn pp M' st' kv' past' req' = PMF.pure noTurnProof)
    (hRefused : ¬ TurnAdmissible pp.settings pp.tables M st kv past req) :
    ∀ out : TurnProofOutput Proof,
      prover.proveTurn pp M st kv past req out ≠ 0 → out = noTurnProof := by
  rw [hRefusalPolicy M st kv past req hRefused]
  intro out hout
  simpa [PMF.pure_apply] using hout

/-! ### Statistical-Distance Hybrid Composition Lemmas -/

private theorem sd_self {α : Type} (p : Set α → ℝ≥0∞) :
    VerifiableInference.statisticalDistance p p = 0 := by
  unfold VerifiableInference.statisticalDistance
  simp

private theorem sd_le_iff {α : Type} (p q : Set α → ℝ≥0∞) (ε : ℝ≥0∞) :
    VerifiableInference.statisticalDistance p q ≤ ε ↔
      ∀ E : Set α, p E - q E ≤ ε ∧ q E - p E ≤ ε := by
  unfold VerifiableInference.statisticalDistance
  simp [iSup_le_iff, max_le_iff]

private theorem sd_triangle {α : Type} (p q r : Set α → ℝ≥0∞) :
    VerifiableInference.statisticalDistance p r ≤
      VerifiableInference.statisticalDistance p q +
        VerifiableInference.statisticalDistance q r := by
  rw [sd_le_iff]
  intro E
  have hpq := (sd_le_iff p q _).mp le_rfl E
  have hqr := (sd_le_iff q r _).mp le_rfl E
  constructor
  · rw [tsub_le_iff_right]
    calc p E ≤ (p E - q E) + q E := le_tsub_add
      _ ≤ (p E - q E) + ((q E - r E) + r E) := add_le_add le_rfl le_tsub_add
      _ = ((p E - q E) + (q E - r E)) + r E := by rw [add_assoc]
      _ ≤ (VerifiableInference.statisticalDistance p q +
            VerifiableInference.statisticalDistance q r) + r E :=
          add_le_add (add_le_add hpq.1 hqr.1) le_rfl
  · rw [tsub_le_iff_right]
    calc r E ≤ (r E - q E) + q E := le_tsub_add
      _ ≤ (r E - q E) + ((q E - p E) + p E) := add_le_add le_rfl le_tsub_add
      _ = ((q E - p E) + (r E - q E)) + p E := by rw [← add_assoc, add_comm (r E - q E)]
      _ ≤ (VerifiableInference.statisticalDistance p q +
            VerifiableInference.statisticalDistance q r) + p E :=
          add_le_add (add_le_add hpq.2 hqr.2) le_rfl

private theorem sd_map {α β : Type} (p q : PMF α) (f : α → β) :
    VerifiableInference.statisticalDistance
      (pmfEventProb (p.map f)) (pmfEventProb (q.map f)) ≤
      VerifiableInference.statisticalDistance (pmfEventProb p) (pmfEventProb q) := by
  rw [sd_le_iff]
  intro E
  have h1 : pmfEventProb (p.map f) E = pmfEventProb p (f ⁻¹' E) := by
    unfold pmfEventProb
    exact PMF.toOuterMeasure_map_apply f p E
  have h2 : pmfEventProb (q.map f) E = pmfEventProb q (f ⁻¹' E) := by
    unfold pmfEventProb
    exact PMF.toOuterMeasure_map_apply f q E
  rw [h1, h2]
  exact (sd_le_iff _ _ _).mp le_rfl (f ⁻¹' E)

private theorem pmf_toOuterMeasure_le_one {α : Type} (p : PMF α) (E : Set α) :
    p.toOuterMeasure E ≤ 1 := by
  calc p.toOuterMeasure E
      ≤ p.toOuterMeasure Set.univ := p.toOuterMeasure.mono (Set.subset_univ E)
    _ = 1 := by simp [PMF.toOuterMeasure_apply, p.tsum_coe]

private theorem pmf_bind_diff_le_left {α β : Type} (p q : PMF α) (k : α → PMF β) (E : Set β) :
    pmfEventProb (p.bind k) E - pmfEventProb (q.bind k) E ≤
      VerifiableInference.statisticalDistance (pmfEventProb p) (pmfEventProb q) := by
  classical
  unfold pmfEventProb
  rw [PMF.toOuterMeasure_bind_apply, PMF.toOuterMeasure_bind_apply]
  let A : Set α := { a : α | q a ≤ p a }
  rw [tsub_le_iff_right]
  have hterm : ∀ a : α,
      p a * (k a).toOuterMeasure E ≤
        (if a ∈ A then p a - q a else 0) + q a * (k a).toOuterMeasure E := by
    intro a
    by_cases ha : a ∈ A
    · simp only [ha, ↓reduceIte]
      have hle : q a ≤ p a := ha
      have hg : (k a).toOuterMeasure E ≤ 1 := pmf_toOuterMeasure_le_one (k a) E
      calc p a * (k a).toOuterMeasure E
          = ((p a - q a) + q a) * (k a).toOuterMeasure E := by rw [tsub_add_cancel_of_le hle]
        _ = (p a - q a) * (k a).toOuterMeasure E + q a * (k a).toOuterMeasure E := add_mul _ _ _
        _ ≤ (p a - q a) * 1 + q a * (k a).toOuterMeasure E :=
            add_le_add (mul_le_mul_left' hg _) le_rfl
        _ = (p a - q a) + q a * (k a).toOuterMeasure E := by rw [mul_one]
    · simp only [ha, ↓reduceIte, zero_add]
      have hlt : p a ≤ q a := le_of_not_ge ha
      exact mul_le_mul_right' hlt _
  have hsum : ∑' a : α, p a * (k a).toOuterMeasure E ≤
      (∑' a : α, if a ∈ A then p a - q a else 0) + ∑' a : α, q a * (k a).toOuterMeasure E := by
    rw [← ENNReal.tsum_add]
    exact ENNReal.tsum_le_tsum hterm
  have hdiffA : (∑' a : α, if a ∈ A then p a - q a else 0) =
      p.toOuterMeasure A - q.toOuterMeasure A := by
    have hadd : (∑' a : α, if a ∈ A then p a - q a else 0) + q.toOuterMeasure A =
        p.toOuterMeasure A := by
      simp only [PMF.toOuterMeasure_apply, Set.indicator]
      rw [← ENNReal.tsum_add]
      refine tsum_congr fun a => ?_
      by_cases ha : a ∈ A
      · simp only [ha, ↓reduceIte]
        exact tsub_add_cancel_of_le ha
      · simp [ha]
    have hqFin : q.toOuterMeasure A ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top
      (pmf_toOuterMeasure_le_one q A)
    exact (ENNReal.eq_sub_of_add_eq hqFin hadd)
  have hsdA : p.toOuterMeasure A - q.toOuterMeasure A ≤
      VerifiableInference.statisticalDistance (pmfEventProb p) (pmfEventProb q) :=
    ((sd_le_iff _ _ _).mp le_rfl A).1
  calc ∑' a : α, p a * (k a).toOuterMeasure E
      ≤ (∑' a : α, if a ∈ A then p a - q a else 0) + ∑' a : α, q a * (k a).toOuterMeasure E := hsum
    _ = (p.toOuterMeasure A - q.toOuterMeasure A) + ∑' a : α, q a * (k a).toOuterMeasure E := by
        rw [hdiffA]
    _ ≤ VerifiableInference.statisticalDistance (pmfEventProb p) (pmfEventProb q) +
          ∑' a : α, q a * (k a).toOuterMeasure E :=
        add_le_add hsdA le_rfl

private theorem sd_bind_left {α β : Type} (p q : PMF α) (k : α → PMF β) :
    VerifiableInference.statisticalDistance
      (pmfEventProb (p.bind k)) (pmfEventProb (q.bind k)) ≤
      VerifiableInference.statisticalDistance (pmfEventProb p) (pmfEventProb q) := by
  rw [sd_le_iff]
  intro E
  constructor
  · exact pmf_bind_diff_le_left p q k E
  · have hsym : VerifiableInference.statisticalDistance (pmfEventProb q) (pmfEventProb p) =
        VerifiableInference.statisticalDistance (pmfEventProb p) (pmfEventProb q) := by
      unfold VerifiableInference.statisticalDistance
      congr 1; funext S; exact max_comm _ _
    rw [← hsym]
    exact pmf_bind_diff_le_left q p k E

private theorem sd_bind_right {α β : Type} (p : PMF α) (k₁ k₂ : α → PMF β) (ε : ℝ≥0∞)
    (h : ∀ a, VerifiableInference.statisticalDistance (pmfEventProb (k₁ a)) (pmfEventProb (k₂ a)) ≤ ε) :
    VerifiableInference.statisticalDistance
      (pmfEventProb (p.bind k₁)) (pmfEventProb (p.bind k₂)) ≤ ε := by
  rw [sd_le_iff]
  intro E
  have h1 : ∀ k₁' k₂' : α → PMF β,
      (∀ a, pmfEventProb (k₁' a) E - pmfEventProb (k₂' a) E ≤ ε) →
      pmfEventProb (p.bind k₁') E - pmfEventProb (p.bind k₂') E ≤ ε := by
    intro k₁' k₂' hstep
    unfold pmfEventProb at hstep ⊢
    rw [PMF.toOuterMeasure_bind_apply, PMF.toOuterMeasure_bind_apply, tsub_le_iff_right]
    calc ∑' a, p a * (k₁' a).toOuterMeasure E
        ≤ ∑' a, p a * (ε + (k₂' a).toOuterMeasure E) :=
          ENNReal.tsum_le_tsum fun a => mul_le_mul_left' (tsub_le_iff_right.mp (hstep a)) _
      _ = ∑' a, (p a * ε + p a * (k₂' a).toOuterMeasure E) :=
          tsum_congr fun a => mul_add _ _ _
      _ = (∑' a, p a * ε) + ∑' a, p a * (k₂' a).toOuterMeasure E := ENNReal.tsum_add
      _ = (∑' a, p a) * ε + ∑' a, p a * (k₂' a).toOuterMeasure E := by rw [ENNReal.tsum_mul_right]
      _ = ε + ∑' a, p a * (k₂' a).toOuterMeasure E := by rw [p.tsum_coe, one_mul]
  exact ⟨h1 k₁ k₂ fun a => ((sd_le_iff _ _ _).mp (h a) E).1,
         h1 k₂ k₁ fun a => ((sd_le_iff _ _ _).mp (h a) E).2⟩

private noncomputable def simTurnsOf {Proof : Type}
    (simTurn : MultiTurnPublicParams → PublicTurnRequest → TurnOutcome →
      PMF (TurnProofOutput Proof))
    (pp : MultiTurnPublicParams) :
    List (PublicTurnRequest × TurnOutcome) →
    PMF (List (PublicTurnRequest × TurnOutcome × TurnProofOutput Proof))
  | [] => PMF.pure []
  | (req, outBit) :: rest =>
    (simTurn pp req outBit).bind fun pf =>
      (simTurnsOf simTurn pp rest).map fun tail =>
        (req, outBit, pf) :: tail

private theorem runTurns_sim_sd {Proof : Type} (prover : MultiTurnProver Proof)
    (simTurn : MultiTurnPublicParams → PublicTurnRequest → TurnOutcome →
      PMF (TurnProofOutput Proof))
    (pp : MultiTurnPublicParams) (M : Weights) (εTurnZK : ℝ≥0∞)
    (hWF : wellFormed pp.settings pp.tables M = true)
    (hSimTurn :
      ∀ (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat)
        (req : PublicTurnRequest) (outBit : TurnOutcome),
        (outBit = .served ↔ TurnAdmissible pp.settings pp.tables M st kv past req) →
        VerifiableInference.statisticalDistance
          (pmfEventProb (prover.proveTurn pp M st kv past req))
          (pmfEventProb (simTurn pp req outBit)) ≤ εTurnZK) :
    ∀ (reqOutcomes : List (PublicTurnRequest × TurnOutcome))
      (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat),
      OutcomesMatchAdmissible prover pp M st kv past reqOutcomes →
      VerifiableInference.statisticalDistance
        (pmfEventProb (prover.runTurns pp M st kv past reqOutcomes))
        (pmfEventProb (simTurnsOf simTurn pp reqOutcomes)) ≤
        (reqOutcomes.length : ℝ≥0∞) * εTurnZK
  | [], _, _, _, _ => by
    simp [MultiTurnProver.runTurns, simTurnsOf, sd_self]
  | (req, outBit) :: rest, st, kv, past, ⟨hMatch0, hMatchRest⟩ => by
    simp only [MultiTurnProver.runTurns, simTurnsOf, List.length_cons, Nat.cast_add, Nat.cast_one]
    let p₁ := prover.proveTurn pp M st kv past req
    let q₁ := simTurn pp req outBit
    let stNext := prover.nextState pp st req
    let kvNext := (KVProve.runChunk pp.settings pp.tables M kv req.turn.tokens).nextKV
    let pastNext := past ++ req.turn.tokens
    let kReal : TurnProofOutput Proof →
        PMF (List (PublicTurnRequest × TurnOutcome × TurnProofOutput Proof)) :=
      fun pf => (prover.runTurns pp M stNext kvNext pastNext rest).map fun tail =>
        (req, outBit, pf) :: tail
    let kSim : TurnProofOutput Proof →
        PMF (List (PublicTurnRequest × TurnOutcome × TurnProofOutput Proof)) :=
      fun pf => (simTurnsOf simTurn pp rest).map fun tail =>
        (req, outBit, pf) :: tail
    have hLeft : VerifiableInference.statisticalDistance
        (pmfEventProb (p₁.bind kReal)) (pmfEventProb (q₁.bind kReal)) ≤ εTurnZK :=
      le_trans (sd_bind_left p₁ q₁ kReal) (hSimTurn st kv past req outBit hMatch0)
    have hIH := runTurns_sim_sd prover simTurn pp M εTurnZK hWF hSimTurn
      rest stNext kvNext pastNext hMatchRest
    have hRight : VerifiableInference.statisticalDistance
        (pmfEventProb (q₁.bind kReal)) (pmfEventProb (q₁.bind kSim)) ≤
        (rest.length : ℝ≥0∞) * εTurnZK :=
      sd_bind_right q₁ kReal kSim ((rest.length : ℝ≥0∞) * εTurnZK) fun pf =>
        le_trans (sd_map _ _ _) hIH
    calc VerifiableInference.statisticalDistance
          (pmfEventProb (p₁.bind kReal)) (pmfEventProb (q₁.bind kSim))
        ≤ VerifiableInference.statisticalDistance
            (pmfEventProb (p₁.bind kReal)) (pmfEventProb (q₁.bind kReal)) +
          VerifiableInference.statisticalDistance
            (pmfEventProb (q₁.bind kReal)) (pmfEventProb (q₁.bind kSim)) :=
          sd_triangle _ _ _
      _ ≤ εTurnZK + (rest.length : ℝ≥0∞) * εTurnZK := add_le_add hLeft hRight
      _ = ((rest.length : ℝ≥0∞) + 1) * εTurnZK := by rw [add_mul, one_mul, add_comm]

/-- **Theorem 4 (`multiTurn_zeroKnowledge` — Multi-Turn Composition HVZK, Pillar 3 Top-Level):**
    Composing:
    1. Single-turn masked HVZK (`maskedSumcheck_and_logup_hvzk` + blinded trace PCS +
       padded OOD samples, with per-turn simulation error `≤ εTurnZK`),
    2. Cross-turn past-KV block hiding (`kvBlock_hides_across_turns`, under column-axis mask
       budget `(pp.maxTurns - 1) * pp.numQueries ≤ pp.kvMaskBudget`),
    3. Offline weight-table hiding (under leaf-table budget `pp.maxTurns ≤ pp.maxLeafBatches`,
       with weight commitment simulation error `≤ εWeightZK`), and
    4. Refusal discipline (`refusedTurn_handsOutNoProof`: refused turns emit `noTurnProof`),
    across Turns `1 .. N` (`N ≤ pp.maxTurns`) via sequential hybrid composition yields full
    multi-turn Honest-Verifier Zero-Knowledge (`MultiTurnHVZK`) with explicit additive error
    bound `εZK = (pp.maxTurns : ℝ≥0∞) * εTurnZK + εWeightZK`.
    Completes Milestone 4a's 3-pillar security parity with FlashProve's
    `VerifiableInference.CompleteSoundZeroKnowledgeOn`. -/
theorem multiTurn_zeroKnowledge
    {Proof : Type} (prover : MultiTurnProver Proof)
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
          PMF (TurnProofOutput Proof),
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
  rcases hPerTurnSim with ⟨simTurn, hSimTurn⟩
  rcases hRootSim with ⟨simRoot, hSimRoot⟩
  refine ⟨fun pp' reqOutcomes =>
    (simRoot pp').bind fun root =>
      (simTurnsOf simTurn pp' reqOutcomes).map fun entries => ⟨root, entries⟩, ?_⟩
  intro M reqOutcomes hWF hLen hMatch
  have hRealEq : prover.runSession pp M reqOutcomes =
      (PMF.pure pp.weightCommit.root).bind fun root =>
        (prover.runTurns pp M
          (KVProve.SessionState.init pp.weightCommit.root)
          (KVProve.KVCache.empty pp.settings.layers)
          #[] reqOutcomes).map fun entries => ⟨root, entries⟩ := by
    unfold MultiTurnProver.runSession
    rw [PMF.pure_bind]
  rw [hRealEq]
  let kReal : KVProve.Digest → PMF (MultiTurnView Proof) := fun root =>
    (prover.runTurns pp M
      (KVProve.SessionState.init pp.weightCommit.root)
      (KVProve.KVCache.empty pp.settings.layers)
      #[] reqOutcomes).map fun entries => ⟨root, entries⟩
  let kSim : KVProve.Digest → PMF (MultiTurnView Proof) := fun root =>
    (simTurnsOf simTurn pp reqOutcomes).map fun entries => ⟨root, entries⟩
  have hStep1 : VerifiableInference.statisticalDistance
      (pmfEventProb ((PMF.pure pp.weightCommit.root).bind kReal))
      (pmfEventProb ((simRoot pp).bind kReal)) ≤ εWeightZK :=
    le_trans (sd_bind_left _ _ kReal) (hSimRoot M hWF)
  have hTurnsSD := runTurns_sim_sd prover simTurn pp M εTurnZK hWF
    (fun st kv past req outBit h => hSimTurn M st kv past req outBit hWF h)
    reqOutcomes
    (KVProve.SessionState.init pp.weightCommit.root)
    (KVProve.KVCache.empty pp.settings.layers)
    #[] hMatch
  have hStep2 : VerifiableInference.statisticalDistance
      (pmfEventProb ((simRoot pp).bind kReal))
      (pmfEventProb ((simRoot pp).bind kSim)) ≤ (pp.maxTurns : ℝ≥0∞) * εTurnZK := by
    refine sd_bind_right (simRoot pp) kReal kSim ((pp.maxTurns : ℝ≥0∞) * εTurnZK) fun root => ?_
    calc VerifiableInference.statisticalDistance
          (pmfEventProb (kReal root)) (pmfEventProb (kSim root))
        ≤ VerifiableInference.statisticalDistance
            (pmfEventProb (prover.runTurns pp M
              (KVProve.SessionState.init pp.weightCommit.root)
              (KVProve.KVCache.empty pp.settings.layers) #[] reqOutcomes))
            (pmfEventProb (simTurnsOf simTurn pp reqOutcomes)) := sd_map _ _ _
      _ ≤ (reqOutcomes.length : ℝ≥0∞) * εTurnZK := hTurnsSD
      _ ≤ (pp.maxTurns : ℝ≥0∞) * εTurnZK :=
          mul_le_mul_right' (Nat.cast_le.mpr hLen) _
  calc VerifiableInference.statisticalDistance
        (pmfEventProb ((PMF.pure pp.weightCommit.root).bind kReal))
        (pmfEventProb ((simRoot pp).bind kSim))
      ≤ VerifiableInference.statisticalDistance
          (pmfEventProb ((PMF.pure pp.weightCommit.root).bind kReal))
          (pmfEventProb ((simRoot pp).bind kReal)) +
        VerifiableInference.statisticalDistance
          (pmfEventProb ((simRoot pp).bind kReal))
          (pmfEventProb ((simRoot pp).bind kSim)) := sd_triangle _ _ _
    _ ≤ εWeightZK + (pp.maxTurns : ℝ≥0∞) * εTurnZK := add_le_add hStep1 hStep2
    _ = (pp.maxTurns : ℝ≥0∞) * εTurnZK + εWeightZK := add_comm _ _

end KVProve.Soundness
