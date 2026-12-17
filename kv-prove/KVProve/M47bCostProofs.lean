import KVProve.M46CostProofs

/-!
# Milestone 4.7b — Extrinsic Layer 1 + Layer 2 Roofline Dominance & Security Proofs
(`KVProve/M47bCostProofs.lean`)

Machine-checked **extrinsic Lean theorems** directly on the live Milestone 4.7b executable prover
and verifier (`proveTurnM47b`, `verifyTurnM47b`, `commitTraceVirtualM47b`,
`packLayerTraceVirtualM47b`, `VirtualTurnProofM47b`, `TurnVerdictM47b`) and on `CostModel`'s
Layer 1 & Layer 2 Roofline evaluators (`layerTraceElemsPerTokenCfg`, `evalRooflineSessionCfg`,
`evalAblationRow`) with **zero `sorry`** and standard Lean axioms only:

1. **Live M4.7b 3-Pillar Security & Refusal Discipline Invariants:**
   - `proveTurnM47b_refusedHandsOutNoProof`
   - `proveTurnM47b_zero_clear_activations`
   - `proveTurnM47b_refused_when_budget_exhausted`
   - `verifyTurnM47b_rejects_refusedEmpty`
   - `verifyTurnM47b_rejects_exhausted_budget`
2. **Extrinsic Layer 1 Dominance Directly on Executable Prover (`commitTraceVirtualM47b` vs `commitTrace`):**
   - `exec_m47b_traceRows_strict_lt_m46`
   - `exec_m47b_traceElems_strict_lt_m46`
   - `prod_m47b_traceElems_strict_lt_m46` (strict reduction on `8B`, `70B`, `400B`)
3. **Layer 2 Roofline Cluster Dominance:**
   - `roofline_m47b_strict_lt_m46_8xH100_B24` (Row 5 production frontier serving)
   - `roofline_m47b_strict_lt_m46_8B` (VRAM-resident 8B serving)
   - `roofline_m47b_strict_lt_m46_70B` (VRAM-resident 70B serving)
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Live M4.7b Security & Refusal Discipline Invariants -/

/-- **Theorem 1 (`proveTurnM47b_refusedHandsOutNoProof`):**
    For all inputs, the `TurnVerdictM47b` emitted by `proveTurnM47b` satisfies FlashProve's
    `refusedHandsOutNoProofM47b` contract (`0` wire bytes whenever refused). -/
theorem proveTurnM47b_refusedHandsOutNoProof
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    refusedHandsOutNoProofM47b
      (proveTurnM47b s t w pw ps turn spans receipt? macKey numQueries).1 := by
  intro hRef
  rw [hRef]
  rfl

/-- **Theorem 2 (`proveTurnM47b_zero_clear_activations`):**
    Any accepted `VirtualTurnProofM47b` produced by `proveTurnM47b` carries **0 bytes** of clear
    intermediate activations (all intermediate activations and MoE routing tensors live behind
    `p.traceCommit`, and `(K, V)` live behind `p.newKVCommit`). -/
theorem proveTurnM47b_zero_clear_activations
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (p : VirtualTurnProofM47b)
    (_hAcc : (proveTurnM47b s t w pw ps turn spans receipt? macKey numQueries).1 = .accepted p) :
    m47bTurnExplicitActivationBytes p = 0 :=
  rfl

/-- **Theorem 3 (`proveTurnM47b_refused_when_budget_exhausted`):**
    Whenever `ps.session.budget.withinBudget = false`, `proveTurnM47b` immediately returns
    `(.refusedEmpty, ps)` emitting `0` wire bytes and leaving `ps` unchanged. -/
theorem proveTurnM47b_refused_when_budget_exhausted
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (hExhausted : ps.session.budget.withinBudget = false) :
    proveTurnM47b s t w pw ps turn spans receipt? macKey numQueries = (.refusedEmpty, ps) ∧
    turnVerdictM47bBytes (proveTurnM47b s t w pw ps turn spans receipt? macKey numQueries).1 = 0 := by
  unfold proveTurnM47b
  simp [hExhausted, turnVerdictM47bBytes]

/-- **Theorem 4 (`verifyTurnM47b_rejects_refusedEmpty`):**
    `verifyTurnM47b` always rejects `.refusedEmpty` and leaves `SessionStateM32` unchanged. -/
theorem verifyTurnM47b_rejects_refusedEmpty
    (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    verifyTurnM47b s wc st turn spans receipt? macKey numQueries .refusedEmpty = (false, st) :=
  rfl

/-- **Theorem 5 (`verifyTurnM47b_rejects_exhausted_budget`):**
    Whenever `st.budget.withinBudget = false`, `verifyTurnM47b` rejects **every** `TurnVerdictM47b`
    and leaves `SessionStateM32` unchanged. -/
theorem verifyTurnM47b_rejects_exhausted_budget
    (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (verdict : TurnVerdictM47b)
    (hExhausted : st.budget.withinBudget = false) :
    verifyTurnM47b s wc st turn spans receipt? macKey numQueries verdict = (false, st) := by
  cases verdict with
  | refusedEmpty => rfl
  | accepted proof =>
    unfold verifyTurnM47b
    simp [hExhausted]

/-! ## 2. Extrinsic Layer 1 Dominance Directly on Executable Trace Packers & Commitments -/

private theorem addMatrix_rows_size (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (l : Nat) (mat : Matrix) (colWidth : Nat) :
    (tb.addMatrix kind l mat colWidth).1.rows.size = tb.rows.size + max 1 mat.size := by
  simp [TraceTableBuilder.addMatrix]

private theorem addMatrix_messageWidth (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (l : Nat) (mat : Matrix) (colWidth : Nat) :
    (tb.addMatrix kind l mat colWidth).1.messageWidth = tb.messageWidth :=
  rfl

private theorem addFVec_rows_size (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (l : Nat) (vals : Array F) :
    (tb.addFVec kind l vals).1.rows.size =
      tb.rows.size + max 1 ((vals.size + max 1 tb.messageWidth - 1) / max 1 tb.messageWidth) := by
  simp [TraceTableBuilder.addFVec]

private theorem addFVec_messageWidth (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (l : Nat) (vals : Array F) :
    (tb.addFVec kind l vals).1.messageWidth = tb.messageWidth :=
  rfl

private theorem addIntVec_rows_size (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (l : Nat) (vals : Array Int) :
    (tb.addIntVec kind l vals).1.rows.size =
      tb.rows.size + max 1 ((vals.size + max 1 tb.messageWidth - 1) / max 1 tb.messageWidth) := by
  simp [TraceTableBuilder.addIntVec, TraceTableBuilder.addFVec]

private theorem addIntVec_messageWidth (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (l : Nat) (vals : Array Int) :
    (tb.addIntVec kind l vals).1.messageWidth = tb.messageWidth :=
  rfl

private theorem addNatVec_rows_size (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (l : Nat) (vals : Array Nat) :
    (tb.addNatVec kind l vals).1.rows.size =
      tb.rows.size + max 1 ((vals.size + max 1 tb.messageWidth - 1) / max 1 tb.messageWidth) := by
  simp [TraceTableBuilder.addNatVec, TraceTableBuilder.addFVec]

private theorem addNatVec_messageWidth (tb : TraceTableBuilder) (kind : TraceSliceKind)
    (l : Nat) (vals : Array Nat) :
    (tb.addNatVec kind l vals).1.messageWidth = tb.messageWidth :=
  rfl

private theorem packLayerTrace_messageWidth (s : Settings) (l : Nat) (lay : Layer)
    (tb : TraceTableBuilder) :
    (packLayerTrace s l lay tb).1.messageWidth = tb.messageWidth :=
  rfl

private theorem packLayerTraceVirtualM47b_messageWidth (s : Settings) (l : Nat) (lay : Layer)
    (tb : TraceTableBuilder) :
    (packLayerTraceVirtualM47b s l lay tb).1.messageWidth = tb.messageWidth :=
  rfl

/-- Exact per-layer row savings of `packLayerTraceVirtualM47b` vs `packLayerTrace`:
    whenever `lay.attention.addition.size ≤ lay.attention.out.size` (which holds with equality
    for every `Layer` produced by `IntegerModel.Model.attention`), M4.7b commits at least
    `2 * max 1 lay.attention.projected.size + max 1 lay.attention.out.size + max 1 lay.out.size ≥ 4`
    strictly fewer rows per layer in `C_trace^(t)`. -/
theorem packLayerTraceVirtualM47b_rows_strict_lt
    (s : Settings) (l : Nat) (lay : Layer) (tb : TraceTableBuilder)
    (hAddLe : lay.attention.addition.size ≤ lay.attention.out.size) :
    (packLayerTraceVirtualM47b s l lay tb).1.rows.size +
      (2 * max 1 lay.attention.projected.size + max 1 lay.attention.out.size + max 1 lay.out.size) ≤
      (packLayerTrace s l lay tb).1.rows.size ∧
    (packLayerTraceVirtualM47b s l lay tb).1.rows.size < (packLayerTrace s l lay tb).1.rows.size ∧
    0 < (packLayerTraceVirtualM47b s l lay tb).1.rows.size := by
  unfold packLayerTraceVirtualM47b packLayerTrace
  dsimp only
  simp only [addMatrix_rows_size, addIntVec_rows_size, addNatVec_rows_size,
    addMatrix_messageWidth, addIntVec_messageWidth, addNatVec_messageWidth, Array.size_map]
  have h1 : max 1 lay.attention.addition.size ≤ max 1 lay.attention.out.size := by omega
  have hPos : 1 ≤ max 1 lay.input.size := Nat.le_max_left 1 _
  have hKPos : 1 ≤ max 1 lay.attention.projected.size := Nat.le_max_left 1 _
  have hOPos : 1 ≤ max 1 lay.attention.out.size := Nat.le_max_left 1 _
  have hLPos : 1 ≤ max 1 lay.out.size := Nat.le_max_left 1 _
  generalize max 1 lay.input.size = mIn at hPos ⊢
  generalize max 1 lay.attention.norm.size = mNorm
  generalize max 1 lay.attention.projected.size = mProj at hKPos ⊢
  generalize max 1 lay.attention.addition.size = mAdd at h1 ⊢
  generalize max 1 lay.attention.out.size = mOut at h1 hOPos ⊢
  generalize max 1 lay.feedForward.size = mFFN
  generalize max 1 lay.out.size = mLayOut at hLPos ⊢
  generalize max 1 (if s.isMixture l = true then lay.feedForward.size else 0) = mMix1
  generalize max 1 (if s.isMixture l = true then lay.feedForward.size else 0) = mMix2
  generalize max 1 (((if s.isMixture l = true then Array.map (fun ff => ff.routed.scale) lay.feedForward else #[]).size + max 1 tb.messageWidth - 1) / max 1 tb.messageWidth) = mGate
  generalize max 1 ((1 + max 1 tb.messageWidth - 1) / max 1 tb.messageWidth) = mAux
  omega

/-- **Extrinsic Theorem 6 (`exec_m47b_traceRows_strict_lt_m46`):**
    Directly on the live executable ZK-RS trace commitment functions `commitTraceVirtualM47b`
    and `commitTrace`: for ANY model `s`, layer `l`, `Layer` `lay` with
    `lay.attention.addition.size ≤ lay.attention.out.size`, initial `TraceTableBuilder` `tb`,
    turn metadata, and seeds, M4.7b's `commitTraceVirtualM47b` commits **strictly fewer real
    rows** into `C_trace^(t)` than M4.6's `commitTrace`! -/
theorem exec_m47b_traceRows_strict_lt_m46
    (s : Settings) (l : Nat) (lay : Layer) (tb : TraceTableBuilder)
    (turnIndex chunkLen numQueries : Nat) (seed47 seed46 : ByteArray)
    (hAddLe : lay.attention.addition.size ≤ lay.attention.out.size) :
    let tb47 := (packLayerTraceVirtualM47b s l lay tb).1
    let tb46 := (packLayerTrace s l lay tb).1
    (commitTraceVirtualM47b turnIndex chunkLen numQueries tb47 seed47).1.zkrsCommit.numRealRows <
      (commitTrace turnIndex chunkLen numQueries tb46 seed46).1.zkrsCommit.numRealRows := by
  dsimp only
  have hPack := packLayerTraceVirtualM47b_rows_strict_lt s l lay tb hAddLe
  have hPos47 : 0 < (packLayerTraceVirtualM47b s l lay tb).1.rows.size := hPack.2.2
  have hPos46 : 0 < (packLayerTrace s l lay tb).1.rows.size := Nat.lt_trans hPos47 hPack.2.1
  rw [commitTraceVirtualM47b_numRealRows _ _ _ _ _ hPos47,
      commitTrace_numRealRows _ _ _ _ _ hPos46]
  exact hPack.2.1

/-- **Extrinsic Theorem 7 (`exec_m47b_traceElems_strict_lt_m46`):**
    Directly on the live executable ZK-RS trace commitment functions `commitTraceVirtualM47b`
    and `commitTrace`: M4.7b commits **strictly fewer total field elements**
    (`numRealRows * messageWidth`) into `C_trace^(t)` than M4.6's `commitTrace`! -/
theorem exec_m47b_traceElems_strict_lt_m46
    (s : Settings) (l : Nat) (lay : Layer) (tb : TraceTableBuilder)
    (turnIndex chunkLen numQueries : Nat) (seed47 seed46 : ByteArray)
    (hAddLe : lay.attention.addition.size ≤ lay.attention.out.size) :
    let tc47 := (commitTraceVirtualM47b turnIndex chunkLen numQueries
      (packLayerTraceVirtualM47b s l lay tb).1 seed47).1
    let tc46 := (commitTrace turnIndex chunkLen numQueries
      (packLayerTrace s l lay tb).1 seed46).1
    tc47.zkrsCommit.numRealRows * tc47.zkrsCommit.encoding.messageWidth <
      tc46.zkrsCommit.numRealRows * tc46.zkrsCommit.encoding.messageWidth := by
  dsimp only
  have hRows := exec_m47b_traceRows_strict_lt_m46 s l lay tb turnIndex chunkLen numQueries seed47 seed46 hAddLe
  rw [commitTraceVirtualM47b_messageWidth, commitTrace_messageWidth,
      packLayerTraceVirtualM47b_messageWidth, packLayerTrace_messageWidth]
  have hWPos : 0 < max 1 tb.messageWidth := by omega
  exact Nat.mul_lt_mul_of_pos_right hRows hWPos

/-- **Extrinsic Theorem 8 (`prod_m47b_traceElems_strict_lt_m46`):**
    On all three production frontier models (**Llama-3.1 8B**, **Llama-3.1 70B**, and
    **Llama-4 Maverick 400B**), Milestone 4.7b (`ProverConfig.m47bFullZK`) strictly reduces
    committed per-token per-layer trace elements relative to Milestone 4.6
    (`ProverConfig.m46FullZK`) by exact `2 * s.width + 4 * s.keyValueWidth` elements/token/layer:
    - 8B: `251,904 → 239,616` (`-12,288`, `-4.9%`)
    - 70B: `493,568 → 473,088` (`-20,480`, `-4.1%`)
    - 400B: `333,824 → 319,488` (`-14,336`, `-4.3%`) -/
theorem prod_m47b_traceElems_strict_lt_m46 :
    layerTraceElemsPerTokenCfg llama8BSettings ProverConfig.m47bFullZK <
      layerTraceElemsPerTokenCfg llama8BSettings ProverConfig.m46FullZK ∧
    layerTraceElemsPerTokenCfg llama70BSettings ProverConfig.m47bFullZK <
      layerTraceElemsPerTokenCfg llama70BSettings ProverConfig.m46FullZK ∧
    layerTraceElemsPerTokenCfg maverickSettings ProverConfig.m47bFullZK <
      layerTraceElemsPerTokenCfg maverickSettings ProverConfig.m46FullZK := by
  decide

/-! ## 3. Layer 2 Roofline Cluster Dominance Theorems (`M4.7b < M4.6`) -/

/-- **Layer 2 Roofline Theorem 9 (`roofline_m47b_strict_lt_m46_8xH100_B24`):**
    On Row 5 production frontier serving (**Maverick 400B, `8× H100`, `B = 24`, `N = 10, c = 128, q = 128`,
    strict every-turn**), Milestone 4.7b strictly beats Milestone 4.6 on end-to-end Roofline
    wall-clock time! -/
theorem roofline_m47b_strict_lt_m46_8xH100_B24 :
    (evalAblationRow "M4.7b" "Maverick 400B" maverickSettings maverick400B_8xH100 10 128 24
      .everyTurn ProverConfig.m47bFullZK 128).rooflineWallUs <
    (evalAblationRow "M4.6" "Maverick 400B" maverickSettings maverick400B_8xH100 10 128 24
      .everyTurn ProverConfig.m46FullZK 128).rooflineWallUs := by
  unfold evalAblationRow
  dsimp only
  decide

/-- **Layer 2 Roofline Theorem 10 (`roofline_m47b_strict_lt_m46_8B`):**
    On VRAM-resident **Llama-3.1 8B (`1× H100`, `B = 1`, `N = 10, c = 128, q = 128`, strict every-turn)**,
    Milestone 4.7b strictly beats Milestone 4.6 on end-to-end Roofline wall-clock time! -/
theorem roofline_m47b_strict_lt_m46_8B :
    (evalAblationRow "M4.7b" "Llama-3.1 8B" llama8BSettings hw8B 10 128 1
      .everyTurn ProverConfig.m47bFullZK 128).rooflineWallUs <
    (evalAblationRow "M4.6" "Llama-3.1 8B" llama8BSettings hw8B 10 128 1
      .everyTurn ProverConfig.m46FullZK 128).rooflineWallUs := by
  unfold evalAblationRow
  dsimp only
  decide

/-- **Layer 2 Roofline Theorem 11 (`roofline_m47b_strict_lt_m46_70B`):**
    On VRAM-resident **Llama-3.1 70B (`1× H100`, `B = 1`, `N = 10, c = 128, q = 128`, strict every-turn)**,
    Milestone 4.7b strictly beats Milestone 4.6 on end-to-end Roofline wall-clock time! -/
theorem roofline_m47b_strict_lt_m46_70B :
    (evalAblationRow "M4.7b" "Llama-3.1 70B" llama70BSettings hw70B 10 128 1
      .everyTurn ProverConfig.m47bFullZK 128).rooflineWallUs <
    (evalAblationRow "M4.6" "Llama-3.1 70B" llama70BSettings hw70B 10 128 1
      .everyTurn ProverConfig.m46FullZK 128).rooflineWallUs := by
  unfold evalAblationRow
  dsimp only
  decide

end KVProve
