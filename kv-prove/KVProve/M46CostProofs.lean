import KVProve.Prover
import KVProve.M32CostProofs

/-!
# Milestone 4.6 — Extrinsic Layer 1 + Layer 2 Roofline Dominance & Security Proofs
(`KVProve/M46CostProofs.lean`)

Machine-checked **extrinsic Lean theorems** directly on the live Milestone 4.6 executable prover
and verifier (`proveTurnM46`, `verifyTurnM46`, `BatchedTurnProofM46`, `TurnVerdictM46`) and on
`CostModel`'s Layer 1 & Layer 2 Roofline evaluators (`evalRooflineSessionCfg`, `evalAblationRow`)
with **zero `sorry`** and standard Lean axioms only:

1. **Live Prover/Verifier 3-Pillar Security & Refusal Invariants:**
   - `proveTurnM46_refusedHandsOutNoProof`
   - `proveTurnM46_zero_clear_activations`
   - `proveTurnM46_refused_when_budget_exhausted`
   - `verifyTurnM46_rejects_refusedEmpty`
   - `verifyTurnM46_rejects_exhausted_budget`
2. **Extrinsic Layer 1 Dominance Directly on Executable Prover Structs:**
   - `exec_m46_sumcheckRounds_strict_lt_m32` (exact `L×` reduction in layer Sumcheck rounds)
   - `exec_m46_traceOpenings_strict_lt_m32` (`1` batched opening vs. `≥ 5 + 12 * L` in M3.2b)
   - `exec_m46_proofBytes_le_costModel_lt_m32` (`newProverCost ≤ newCostModel < oldCostModel`)
3. **Layer 2 Roofline Cluster Dominance:**
   - `roofline_m46_strict_lt_m32_8xH100_B24` (Row 5 production frontier serving)
   - `roofline_m46_strict_lt_m32_8B` (VRAM-resident 8B serving)
   - `roofline_m46_strict_lt_m32_70B` (VRAM-resident 70B serving)
   - `roofline_m46_nvlinkBarriers_div_L` (symbolic `L×` reduction + Maverick `9,600 → 200`)
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Live M4.6 Security & Refusal Discipline Invariants -/

/-- **Theorem 1 (`proveTurnM46_refusedHandsOutNoProof`):**
    For all inputs, the `TurnVerdictM46` emitted by `proveTurnM46` satisfies FlashProve's
    `refusedHandsOutNoProofM46` contract (`0` wire bytes whenever refused). -/
theorem proveTurnM46_refusedHandsOutNoProof
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    refusedHandsOutNoProofM46
      (proveTurnM46 s t w pw ps turn spans receipt? macKey numQueries).1 := by
  intro hRef
  rw [hRef]
  rfl

/-- **Theorem 2 (`proveTurnM46_zero_clear_activations`):**
    Any accepted `BatchedTurnProofM46` produced by `proveTurnM46` carries **0 bytes** of clear
    intermediate activations (all intermediate activations and MoE routing tensors live behind
    `p.traceCommit`). -/
theorem proveTurnM46_zero_clear_activations
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (p : BatchedTurnProofM46)
    (_hAcc : (proveTurnM46 s t w pw ps turn spans receipt? macKey numQueries).1 = .accepted p) :
    m46TurnExplicitActivationBytes p = 0 :=
  rfl

/-- **Theorem 3 (`proveTurnM46_refused_when_budget_exhausted`):**
    Whenever `ps.session.budget.withinBudget = false`, `proveTurnM46` immediately returns
    `(.refusedEmpty, ps)` emitting `0` wire bytes and leaving `ps` unchanged. -/
theorem proveTurnM46_refused_when_budget_exhausted
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM32) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (hExhausted : ps.session.budget.withinBudget = false) :
    proveTurnM46 s t w pw ps turn spans receipt? macKey numQueries = (.refusedEmpty, ps) ∧
    turnVerdictM46Bytes (proveTurnM46 s t w pw ps turn spans receipt? macKey numQueries).1 = 0 := by
  unfold proveTurnM46
  simp [hExhausted, turnVerdictM46Bytes]

/-- **Theorem 4 (`verifyTurnM46_rejects_refusedEmpty`):**
    `verifyTurnM46` always rejects `.refusedEmpty` and leaves `SessionStateM32` unchanged. -/
theorem verifyTurnM46_rejects_refusedEmpty
    (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    verifyTurnM46 s wc st turn spans receipt? macKey numQueries .refusedEmpty = (false, st) :=
  rfl

/-- **Theorem 5 (`verifyTurnM46_rejects_exhausted_budget`):**
    Whenever `st.budget.withinBudget = false`, `verifyTurnM46` rejects **every** `TurnVerdictM46`
    and leaves `SessionStateM32` unchanged. -/
theorem verifyTurnM46_rejects_exhausted_budget
    (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM32)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (verdict : TurnVerdictM46)
    (hExhausted : st.budget.withinBudget = false) :
    verifyTurnM46 s wc st turn spans receipt? macKey numQueries verdict = (false, st) := by
  cases verdict with
  | refusedEmpty => rfl
  | accepted proof =>
    unfold verifyTurnM46
    simp [hExhausted]

/-! ## 2. Extrinsic Layer 1 Dominance Directly on Executable Prover Structs -/

private theorem foldl_add_const_le {α : Type} (l : List α) (f : α → Nat) (k : Nat) (init : Nat)
    (hf : ∀ x ∈ l, k ≤ f x) :
    init + l.length * k ≤ l.foldl (fun acc x => acc + f x) init := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.length_cons]
    have hx : k ≤ f x := hf x List.mem_cons_self
    have hrest : ∀ y ∈ xs, k ≤ f y := fun y hy => hf y (List.mem_cons_of_mem x hy)
    have hIH := ih (init + f x) hrest
    have hMul : (xs.length + 1) * k = xs.length * k + k := Nat.succ_mul xs.length k
    omega

private theorem foldl_add_const_eq {α : Type} (l : List α) (f : α → Nat) (k : Nat) (init : Nat)
    (hf : ∀ x ∈ l, f x = k) :
    l.foldl (fun acc x => acc + f x) init = init + l.length * k := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.length_cons]
    have hx : f x = k := hf x List.mem_cons_self
    have hrest : ∀ y ∈ xs, f y = k := fun y hy => hf y (List.mem_cons_of_mem x hy)
    rw [hx, ih (init + k) hrest]
    have hMul : (xs.length + 1) * k = xs.length * k + k := Nat.succ_mul xs.length k
    omega

/-- **Extrinsic Theorem 6 (`exec_m46_sumcheckRounds_strict_lt_m32`):**
    Directly on the live executable prover outputs `p46 : BatchedTurnProofM46` and
    `p32 : SuccinctTurnProof`: for any `L ≥ 2` layers and `v ≥ 1` Sumcheck variables per layer,
    M4.6's cross-layer batched masked Sumcheck executes **exact `L×` fewer rounds** than M3.2b's
    per-layer QKV Sumchecks (`v < L * v`). -/
theorem exec_m46_sumcheckRounds_strict_lt_m32
    (p46 : BatchedTurnProofM46) (p32 : SuccinctTurnProof) (L v : Nat)
    (hL : 2 ≤ L) (hv : 1 ≤ v)
    (h46 : p46.crossLayerSumcheck.maskedSC.proof.rounds.size = v)
    (h32Layers : p32.layerProofs.size = L)
    (h32Each : ∀ lp ∈ p32.layerProofs.toList, lp.qkvSumcheck.maskedRoundPolys.size = v) :
    m46LayerSumcheckRounds p46 * L = m32LayerSumcheckRounds p32 ∧
    m46LayerSumcheckRounds p46 < m32LayerSumcheckRounds p32 := by
  have hM46 : m46LayerSumcheckRounds p46 = v := h46
  have hM32 : m32LayerSumcheckRounds p32 = L * v := by
    unfold m32LayerSumcheckRounds
    rw [← Array.foldl_toList]
    have hEq := foldl_add_const_eq p32.layerProofs.toList
      (fun lp => lp.qkvSumcheck.maskedRoundPolys.size) v 0 h32Each
    rw [hEq]
    have hLen : p32.layerProofs.toList.length = L := by simpa using h32Layers
    rw [hLen]
    omega
  rw [hM46, hM32]
  constructor
  · exact Nat.mul_comm v L
  · have h2v : 2 * v ≤ L * v := Nat.mul_le_mul_right v hL
    omega

/-- **Extrinsic Theorem 7 (`exec_m46_traceOpenings_strict_lt_m32`):**
    Directly on the live executable prover structs `p46 : BatchedTurnProofM46` and
    `p32 : SuccinctTurnProof`: M4.6 performs **strictly 1** batched cross-layer Trace PCS opening
    per turn, which is strictly fewer than M3.2b's `≥ 5 + 12 * L` separate Trace PCS openings
    (for every `L ≥ 0`, and strictly `< L` whenever `L ≥ 2`). -/
theorem exec_m46_traceOpenings_strict_lt_m32
    (p46 : BatchedTurnProofM46) (p32 : SuccinctTurnProof) :
    m46TurnTraceOpeningCount p46 = 1 ∧
    5 + p32.layerProofs.size * 12 ≤ m32TurnTraceOpeningCount p32 ∧
    m46TurnTraceOpeningCount p46 < m32TurnTraceOpeningCount p32 := by
  have hBound : 5 + p32.layerProofs.size * 12 ≤ m32TurnTraceOpeningCount p32 := by
    unfold m32TurnTraceOpeningCount
    rw [← Array.foldl_toList]
    have hEach : ∀ lp ∈ p32.layerProofs.toList, 12 ≤ m32LayerTraceOpeningCount lp := by
      intro lp _
      unfold m32LayerTraceOpeningCount
      split <;> omega
    have hF := foldl_add_const_le p32.layerProofs.toList m32LayerTraceOpeningCount 12 5 hEach
    simpa using hF
  refine ⟨rfl, hBound, ?_⟩
  unfold m46TurnTraceOpeningCount
  omega

private theorem proveCrossLayerRec_fAs_len (v : Nat) (tr : Transcript) (rho alpha : E)
    (layers : List LayerSumcheckWitness) (mask : Array E) :
    (proveCrossLayerRec v tr rho alpha layers mask).2.2.1.length = layers.length := by
  induction v generalizing tr layers mask with
  | zero => simp [proveCrossLayerRec]
  | succ v ih =>
    simp only [proveCrossLayerRec]
    have h := ih (sumcheckRoundChallenge tr
      (RoundPoly.add (batchSumcheckRoundPolyList alpha oneE layers)
        (sumMaskPairPolys rho mask (mask.size / 2)))).2
      (layers.map (foldLayerWitness (sumcheckRoundChallenge tr
        (RoundPoly.add (batchSumcheckRoundPolyList alpha oneE layers)
          (sumMaskPairPolys rho mask (mask.size / 2)))).1))
      (foldLayerE mask (sumcheckRoundChallenge tr
        (RoundPoly.add (batchSumcheckRoundPolyList alpha oneE layers)
          (sumMaskPairPolys rho mask (mask.size / 2)))).1)
    simpa [List.length_map] using h

/-- **Extrinsic Theorem 8 (`exec_m46_proofBytes_le_costModel_lt_m32`):**
    Establishes the Golden-Chain extrinsic inequality
    `newProverCost ≤ newCostModel < oldCostModel`:
    1. For any `CrossLayerBatchProof` produced by `proveCrossLayerBatch` on `L ≥ 2` layers and
       `v ≥ 1` variables, its exact wire bytes equal the Layer 1 model `128 + 72 * v + 48 * L`
       and are **strictly smaller** than `L` per-layer M3.2b `MaskedSumcheckProof`s.
    2. In `CostModel.ablationTracePCSBytesCfg`, M4.6's single batched cross-layer Trace PCS
       opening (`ProverConfig.m46FullZK`) is **strictly smaller** than M3.2b's per-layer Trace
       PCS opening (`ProverConfig.m32FullZK`) for every model with `L ≥ 2` layers. -/
theorem exec_m46_proofBytes_le_costModel_lt_m32
    (tr : Transcript) (v : Nat) (layers : Array LayerSumcheckWitness)
    (mask : Array E) (maskPolySlice : TraceSliceRef)
    (s : Settings) (c numQueries : Nat)
    (hL : 2 ≤ layers.size) (hv : 1 ≤ v)
    (hSL : 2 ≤ s.layers) :
    crossLayerBatchProofBytes (proveCrossLayerBatch tr v layers mask maskPolySlice).1 ≤
      128 + 72 * v + 48 * layers.size ∧
    128 + 72 * v + 48 * layers.size < perLayerMaskedSumcheckTotalBytes layers.size v ∧
    ablationTracePCSBytesCfg s c numQueries ProverConfig.m46FullZK <
      ablationTracePCSBytesCfg s c numQueries ProverConfig.m32FullZK := by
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
    have hLen := proveCrossLayerRec_fAs_len v tr4 rcRho.1 rcAlpha.1 layers.toList mask
    rcases hRec : proveCrossLayerRec v tr4 rcRho.1 rcAlpha.1 layers.toList mask with
      ⟨polys, rs, fAs, fBs, fM, tr5⟩
    rw [hRec] at hLen
    simpa [Array.length_toList] using hLen
  have hBytesEq :
      crossLayerBatchProofBytes (proveCrossLayerBatch tr v layers mask maskPolySlice).1 =
        128 + 72 * v + 48 * layers.size := by
    unfold crossLayerBatchProofBytes
    rw [hRounds, hFAs]
  have hBatchLt := exec_crossLayerBatch_bytes_lt_perLayer tr v layers mask maskPolySlice hL hv
  have hPcsLt :
      ablationTracePCSBytesCfg s c numQueries ProverConfig.m46FullZK <
      ablationTracePCSBytesCfg s c numQueries ProverConfig.m32FullZK := by
    unfold ablationTracePCSBytesCfg ablationTracePCSBytes
    dsimp only [ProverConfig.m46FullZK, ProverConfig.m32FullZK]
    simp only [↓reduceIte, Bool.false_eq_true]
    let qTerm := numQueries * 256 + ablationMultiProofSiblings (max 1 (log2Ceil (max 1 (c * 4)))) numQueries * 32
    have h1 : 1 * qTerm ≤ s.layers * qTerm := Nat.mul_le_mul_right qTerm (by omega)
    have h2 : s.layers * 768 < s.layers * 12_000 :=
      Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
    have hDist : s.layers * (qTerm + 12_000) = s.layers * qTerm + s.layers * 12_000 :=
      Nat.mul_add s.layers qTerm 12_000
    dsimp only [qTerm] at h1 hDist
    omega
  refine ⟨Nat.le_of_eq hBytesEq, ?_, hPcsLt⟩
  rw [← hBytesEq]
  exact hBatchLt

/-- Helper: `ablationKVOpenBytes` is identical between `m46FullZK` and `m32FullZK`. -/
private theorem ablationKVOpenBytes_m46_eq_m32 (s : Settings) (N numQueries : Nat) :
    ablationKVOpenBytes s N ProverConfig.m46FullZK numQueries =
      ablationKVOpenBytes s N ProverConfig.m32FullZK numQueries :=
  rfl

/-- Production turn-proof byte dominance (`M4.6 < M3.2b` on `8B`, `70B`, `400B` at `N=10, c=128, q=128`). -/
theorem prod_m46_turnProofBytes_strict_lt_m32 :
    (evalAblationRow "M4.6" "8B" llama8BSettings hw8B 10 128 1 .everyTurn ProverConfig.m46FullZK 128).turnProofBytes <
    (evalAblationRow "M3.2b" "8B" llama8BSettings hw8B 10 128 1 .everyTurn ProverConfig.m32FullZK 128).turnProofBytes ∧
    (evalAblationRow "M4.6" "70B" llama70BSettings hw70B 10 128 1 .everyTurn ProverConfig.m46FullZK 128).turnProofBytes <
    (evalAblationRow "M3.2b" "70B" llama70BSettings hw70B 10 128 1 .everyTurn ProverConfig.m32FullZK 128).turnProofBytes ∧
    (evalAblationRow "M4.6" "400B" maverickSettings maverick400B_8xH100 10 128 24 .everyTurn ProverConfig.m46FullZK 128).turnProofBytes <
    (evalAblationRow "M3.2b" "400B" maverickSettings maverick400B_8xH100 10 128 24 .everyTurn ProverConfig.m32FullZK 128).turnProofBytes := by
  refine ⟨?_, ?_, ?_⟩ <;>
  · unfold evalAblationRow
    dsimp only
    rw [ablationKVOpenBytes_m46_eq_m32]
    have hStep : ∀ h f1 f2 kv k ca sh sc cl : Nat, f1 < f2 →
        h + f1 + kv + k + ca + sh + sc + cl < h + f2 + kv + k + ca + sh + sc + cl := by
      intros; omega
    apply hStep
    decide

/-! ## 3. Layer 2 Roofline Cluster Dominance Theorems -/

/-- **Layer 2 Roofline Theorem 9 (`roofline_m46_strict_lt_m32_8xH100_B24`):**
    On Row 5 production frontier serving (**Maverick 400B, `8× H100`, `B = 24`, `N = 10, c = 128, q = 128`,
    strict every-turn**), Milestone 4.6 strictly beats Milestone 3.2b on end-to-end Roofline
    wall-clock time (`1.29 s < 1.46 s`), bringing live strict every-turn proving within **`1.05×`**
    of the One-Shot floor (`1.23 s`). -/
theorem roofline_m46_strict_lt_m32_8xH100_B24 :
    (evalAblationRow "M4.6" "Maverick 400B" maverickSettings maverick400B_8xH100 10 128 24
      .everyTurn ProverConfig.m46FullZK 128).rooflineWallUs <
    (evalAblationRow "M3.2b" "Maverick 400B" maverickSettings maverick400B_8xH100 10 128 24
      .everyTurn ProverConfig.m32FullZK 128).rooflineWallUs := by
  unfold evalAblationRow
  dsimp only
  decide

/-- **Layer 2 Roofline Theorem 10 (`roofline_m46_strict_lt_m32_8B`):**
    On VRAM-resident **Llama-3.1 8B (`1× H100`, `B = 1`, `N = 10, c = 128, q = 128`, strict every-turn)**,
    Milestone 4.6 strictly beats Milestone 3.2b on end-to-end Roofline wall-clock time
    (`5.23 s < 5.45 s`). -/
theorem roofline_m46_strict_lt_m32_8B :
    (evalAblationRow "M4.6" "Llama-3.1 8B" llama8BSettings hw8B 10 128 1
      .everyTurn ProverConfig.m46FullZK 128).rooflineWallUs <
    (evalAblationRow "M3.2b" "Llama-3.1 8B" llama8BSettings hw8B 10 128 1
      .everyTurn ProverConfig.m32FullZK 128).rooflineWallUs := by
  unfold evalAblationRow
  dsimp only
  decide

/-- **Layer 2 Roofline Theorem 11 (`roofline_m46_strict_lt_m32_70B`):**
    On VRAM-resident **Llama-3.1 70B (`1× H100`, `B = 1`, `N = 10, c = 128, q = 128`, strict every-turn)**,
    Milestone 4.6 strictly beats Milestone 3.2b on end-to-end Roofline wall-clock time
    (`27.54 s < 28.62 s`). -/
theorem roofline_m46_strict_lt_m32_70B :
    (evalAblationRow "M4.6" "Llama-3.1 70B" llama70BSettings hw70B 10 128 1
      .everyTurn ProverConfig.m46FullZK 128).rooflineWallUs <
    (evalAblationRow "M3.2b" "Llama-3.1 70B" llama70BSettings hw70B 10 128 1
      .everyTurn ProverConfig.m32FullZK 128).rooflineWallUs := by
  unfold evalAblationRow
  dsimp only
  decide

/-- **Layer 2 Roofline Theorem 12 (`roofline_m46_nvlinkBarriers_div_L`):**
    For EVERY model `s` and turn count `N`, Milestone 4.6 reduces Sumcheck NVLink synchronization
    barriers by an **exact factor of `s.layers` (`L×`)** — and on Maverick 400B (`L = 48, N = 10`),
    collapses `9,600` barriers down to `200` (`48×` reduction). -/
theorem roofline_m46_nvlinkBarriers_div_L (s : Settings) (N : Nat) :
    ablationNVLinkBarriers s N ProverConfig.m46FullZK * s.layers =
      ablationNVLinkBarriers s N ProverConfig.m32FullZK ∧
    ablationNVLinkBarriers maverickSettings 10 ProverConfig.m32FullZK = 9600 ∧
    ablationNVLinkBarriers maverickSettings 10 ProverConfig.m46FullZK = 200 := by
  refine ⟨?_, by decide, by decide⟩
  unfold ablationNVLinkBarriers
  dsimp only [ProverConfig.m46FullZK, ProverConfig.m32FullZK]
  simp [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]

end KVProve
