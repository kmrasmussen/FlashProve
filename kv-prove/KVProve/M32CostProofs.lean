import KVProve.Prover
import KVProve.M32Spec

/-!
# Milestone 3.2b — Extrinsic Cost & 3-Pillar Security-Parity Theorems (`KVProve/M32CostProofs.lean`)

Machine-checked **extrinsic Lean theorems** directly on the executable Milestone 3.2b prover
and verifier functions (`proveTurnM32`, `verifyTurnM32`, `commitTrace`, `commitZKRSKVBlock`)
confirming exact compliance with the frozen `M32Spec.lean` wire-format contracts and all 3
FlashProve security pillars (zero `sorry`, standard axioms only):
1. **`proveTurnM32_refusedHandsOutNoProof`:** Any refused verdict from `proveTurnM32` emits `0` bytes.
2. **`proveTurnM32_refused_when_budget_exhausted`:** Exhausted `BudgetState` returns `.refusedEmpty`
   (`0` bytes) and leaves `ProverStateM32` unchanged.
3. **`verifyTurnM32_rejects_refusedEmpty`:** `verifyTurnM32` always rejects `.refusedEmpty` and
   leaves `SessionStateM32` unchanged.
4. **`verifyTurnM32_rejects_exhausted_budget`:** `verifyTurnM32` always rejects when
   `st.budget.withinBudget = false` and leaves `SessionStateM32` unchanged.
5. **`proveTurnM32_zero_clear_activations`:** Every accepted `SuccinctTurnProof` from `proveTurnM32`
   carries `0` bytes of clear intermediate activations across the turn, final norm, and every layer.
6. **`commitTrace_hides_queries` & `commitTrace_blowup_four` & `commitTrace_soundness_distance_ge_two`:**
   `commitTrace` satisfies `M32Spec`'s ZK-RS column-hiding predicate (`hidesQueries numQueries`),
   rate-`1/4` blowup (`rsBlowup = 4`), and MDS distance `≥ 2`.
7. **`commitZKRSKVBlock_hides_session` & `commitZKRSKVBlock_soundness_distance_ge_two`:**
   `commitZKRSKVBlock` satisfies `M32Spec`'s multi-turn repeated-opening KV hiding predicate
   `hidesKVSession` and MDS distance `≥ 2`.
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Refusal Discipline & Budget-Gate Extrinsic Theorems -/

/-- **Extrinsic Theorem 1 (`proveTurnM32_refusedHandsOutNoProof`):**
    For all inputs, the `TurnVerdict` emitted by `proveTurnM32` satisfies FlashProve's
    `refusedHandsOutNoProof` contract (`0` bytes whenever refused). -/
theorem proveTurnM32_refusedHandsOutNoProof
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    refusedHandsOutNoProof
      (proveTurnM32 s t w pw ps turn spans receipt? macKey numQueries).1 := by
  intro hRef
  rw [hRef]
  rfl

/-- **Extrinsic Theorem 2 (`proveTurnM32_refused_when_budget_exhausted`):**
    Whenever `ps.session.budget.withinBudget = false`, `proveTurnM32` immediately returns
    `(.refusedEmpty, ps)` emitting `0` wire bytes and leaving `ps` unchanged. -/
theorem proveTurnM32_refused_when_budget_exhausted
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (hExhausted : ps.session.budget.withinBudget = false) :
    proveTurnM32 s t w pw ps turn spans receipt? macKey numQueries = (.refusedEmpty, ps) ∧
    turnVerdictBytes (proveTurnM32 s t w pw ps turn spans receipt? macKey numQueries).1 = 0 := by
  unfold proveTurnM32
  simp [hExhausted, turnVerdictBytes]

/-- **Extrinsic Theorem 3 (`verifyTurnM32_rejects_refusedEmpty`):**
    `verifyTurnM32` always rejects `.refusedEmpty` and leaves `SessionStateM32` unchanged. -/
theorem verifyTurnM32_rejects_refusedEmpty
    (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    verifyTurnM32 s wc st turn spans receipt? macKey numQueries .refusedEmpty = (false, st) :=
  rfl

/-- **Extrinsic Theorem 4 (`verifyTurnM32_rejects_exhausted_budget`):**
    Whenever `st.budget.withinBudget = false`, `verifyTurnM32` rejects **every** `TurnVerdict`
    and leaves `SessionStateM32` unchanged. -/
theorem verifyTurnM32_rejects_exhausted_budget
    (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (verdict : TurnVerdict)
    (hExhausted : st.budget.withinBudget = false) :
    verifyTurnM32 s wc st turn spans receipt? macKey numQueries verdict = (false, st) := by
  cases verdict with
  | refusedEmpty => rfl
  | accepted proof =>
    unfold verifyTurnM32
    simp [hExhausted]

/-! ## 2. Zero-Clear-Activation & ZK-RS Hiding/Soundness Extrinsic Theorems -/

/-- **Extrinsic Theorem 5 (`proveTurnM32_zero_clear_activations`):**
    Any accepted `SuccinctTurnProof` produced by `proveTurnM32` carries **0 bytes** of clear
    intermediate activations across the turn, final RMSNorm, and every transformer layer. -/
theorem proveTurnM32_zero_clear_activations
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (p : SuccinctTurnProof)
    (_hAcc : (proveTurnM32 s t w pw ps turn spans receipt? macKey numQueries).1 = .accepted p) :
    succinctTurnExplicitActivationBytes p = 0 ∧
    succinctRMSNormExplicitActivationBytes p.finalNorm = 0 ∧
    (∀ lp ∈ p.layerProofs.toList, succinctLayerExplicitActivationBytes lp = 0) :=
  ⟨rfl, rfl, fun _ _ => rfl⟩

/-- **Extrinsic Theorem 6 (`commitTrace_hides_queries`):**
    Every trace table committed by `commitTrace` satisfies `M32Spec`'s column-axis ZK-RS hiding
    predicate `hidesQueries numQueries`. -/
theorem commitTrace_hides_queries
    (turnIndex chunkLen numQueries : Nat) (tb : TraceTableBuilder) (traceSeed : ByteArray) :
    (commitTrace turnIndex chunkLen numQueries tb traceSeed).1.zkrsCommit.encoding.hidesQueries
      numQueries := by
  dsimp only [commitTrace, commitZKRSTable, canonicalTraceZKRSParams,
    ZKRSEncodingParams.hidesQueries]
  exact Nat.le_max_right 1 numQueries

/-- **Extrinsic Theorem 7 (`commitTrace_blowup_four`):**
    Every trace table committed by `commitTrace` uses canonical FlashProve rate-`1/4` RS encoding
    (`rsBlowup = 4`). -/
theorem commitTrace_blowup_four
    (turnIndex chunkLen numQueries : Nat) (tb : TraceTableBuilder) (traceSeed : ByteArray) :
    (commitTrace turnIndex chunkLen numQueries tb traceSeed).1.zkrsCommit.encoding.rsBlowup = 4 :=
  rfl

/-- **Extrinsic Theorem 8 (`commitTrace_soundness_distance_ge_two`):**
    Every trace table committed by `commitTrace` has exact MDS minimum codeword distance `≥ 2`
    (closing Milestone 3b's distance-1 unencoded column forgery flaw). -/
theorem commitTrace_soundness_distance_ge_two
    (turnIndex chunkLen numQueries : Nat) (tb : TraceTableBuilder) (traceSeed : ByteArray) :
    2 ≤ (commitTrace turnIndex chunkLen numQueries tb traceSeed).1.zkrsCommit.encoding.minDistance := by
  dsimp only [commitTrace, commitZKRSTable, canonicalTraceZKRSParams,
    ZKRSEncodingParams.minDistance, ZKRSEncodingParams.codewordWidth,
    ZKRSEncodingParams.encodedRowWidth]
  omega

/-- **Extrinsic Theorem 9 (`commitZKRSKVBlock_hides_session`):**
    Any KV block committed by `commitZKRSKVBlock` with `maskBudget ≥ (numTurns - 1) * queriesPerTurn`
    satisfies `M32Spec`'s multi-turn repeated-opening hiding predicate `hidesKVSession`. -/
theorem commitZKRSKVBlock_hides_session
    (newBlocks : Array LayerKV) (kvWidth maskBudget numTurns queriesPerTurn : Nat)
    (turnSeed : ByteArray)
    (hBudget : kvRepeatedOpeningMaskBudget numTurns queriesPerTurn ≤ maskBudget) :
    (commitZKRSKVBlock newBlocks kvWidth maskBudget turnSeed).1.encoding.hidesKVSession
      numTurns queriesPerTurn := by
  dsimp only [commitZKRSKVBlock, commitZKRSTable, ZKRSEncodingParams.hidesKVSession,
    ZKRSEncodingParams.hidesQueries]
  exact Nat.le_trans hBudget (Nat.le_max_right 1 maskBudget)

/-- **Extrinsic Theorem 10 (`commitZKRSKVBlock_soundness_distance_ge_two`):**
    Every KV block committed by `commitZKRSKVBlock` has exact MDS minimum codeword distance `≥ 2`. -/
theorem commitZKRSKVBlock_soundness_distance_ge_two
    (newBlocks : Array LayerKV) (kvWidth maskBudget : Nat) (turnSeed : ByteArray) :
    2 ≤ (commitZKRSKVBlock newBlocks kvWidth maskBudget turnSeed).1.encoding.minDistance := by
  dsimp only [commitZKRSKVBlock, commitZKRSTable, ZKRSEncodingParams.minDistance,
    ZKRSEncodingParams.codewordWidth, ZKRSEncodingParams.encodedRowWidth]
  omega

end KVProve
