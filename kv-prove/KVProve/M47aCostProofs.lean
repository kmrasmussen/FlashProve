import KVProve.Prover
import KVProve.M46CostProofs

/-!
# Milestone 4.7a — Extrinsic Layer 1 + Layer 2 Roofline Dominance & Unbounded-Horizon Proofs
(`KVProve/M47aCostProofs.lean`)

Machine-checked **extrinsic Lean theorems** directly on the live Milestone 4.7a executable prover
and verifier (`proveTurnM47a`, `verifyTurnM47a`, `ReblindedTurnProofM47a`, `TurnVerdictM47a`,
`SessionStateM47a`) and on `CostModel`'s Layer 1 & Layer 2 Roofline evaluators (`evalAblationRow`)
with **zero `sorry`** and standard Lean axioms only:

1. **Live Prover/Verifier 3-Pillar Security & Refusal Invariants:**
   - `proveTurnM47a_refusedHandsOutNoProof`
   - `proveTurnM47a_zero_clear_activations`
   - `verifyTurnM47a_rejects_refusedEmpty`
   - `proveTurnM47a_refused_when_leafBudget_exhausted`
   - `verifyTurnM47a_rejects_exhausted_budget`
2. **Extrinsic Layer 1 Unbounded-Horizon & Dominance Proofs:**
   - `exec_m47a_maskBudget_never_exhausted` (unbounded `N → ∞`: zero `N_max` hard cap!)
   - `exec_m47a_maskRatio_const_unbounded` (exact `O(1)` constant ratio `q / D0` at every level `ℓ`)
   - `exec_m47a_totalMaskSymbols_strict_lt_static` (for `N ≥ 8, q ≥ 1`, exact `O(N q log N) < Θ(N² q)`)
3. **Layer 2 Roofline Long-Horizon Dominance (`N = 512, c = 128, q = 128`):**
   - `roofline_m47a_strict_lt_static_N512_8B`
   - `roofline_m47a_strict_lt_static_N512_70B`
   - `roofline_m47a_strict_lt_static_N512_400B_B24`
-/

namespace KVProve

open IntegerTransformer
open OnBytes

/-! ## 1. Live M4.7a Security & Refusal Discipline Invariants -/

/-- **Theorem 1 (`proveTurnM47a_refusedHandsOutNoProof`):**
    For all inputs, the `TurnVerdictM47a` emitted by `proveTurnM47a` satisfies FlashProve's
    `refusedHandsOutNoProofM47a` contract (`0` wire bytes whenever refused). -/
theorem proveTurnM47a_refusedHandsOutNoProof
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM47a) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    refusedHandsOutNoProofM47a
      (proveTurnM47a s t w pw ps turn spans receipt? macKey numQueries).1 := by
  intro hRef
  rw [hRef]
  rfl

/-- **Theorem 2 (`proveTurnM47a_zero_clear_activations`):**
    Any accepted `ReblindedTurnProofM47a` produced by `proveTurnM47a` carries **0 bytes** of clear
    intermediate activations (all intermediate activations and MoE routing tensors live behind
    `p.coreProof.traceCommit`). -/
theorem proveTurnM47a_zero_clear_activations
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM47a) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (p : ReblindedTurnProofM47a)
    (_hAcc : (proveTurnM47a s t w pw ps turn spans receipt? macKey numQueries).1 = .accepted p) :
    m47aTurnExplicitActivationBytes p = 0 :=
  rfl

/-- **Theorem 3 (`verifyTurnM47a_rejects_refusedEmpty`):**
    `verifyTurnM47a` always rejects `.refusedEmpty` and leaves `SessionStateM47a` unchanged. -/
theorem verifyTurnM47a_rejects_refusedEmpty
    (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM47a)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat) :
    verifyTurnM47a s wc st turn spans receipt? macKey numQueries .refusedEmpty = (false, st) :=
  rfl

/-- **Theorem 4 (`proveTurnM47a_refused_when_leafBudget_exhausted`):**
    Whenever `ps.session.withinLeafBudget = false`, `proveTurnM47a` immediately returns
    `(.refusedEmpty, ps)` emitting `0` wire bytes and leaving `ps` unchanged. -/
theorem proveTurnM47a_refused_when_leafBudget_exhausted
    (s : Settings) (t : Tables) (w : Weights) (pw : ProverZKRSWeights)
    (ps : ProverStateM47a) (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (hExhausted : ps.session.withinLeafBudget = false) :
    proveTurnM47a s t w pw ps turn spans receipt? macKey numQueries = (.refusedEmpty, ps) ∧
    turnVerdictM47aBytes (proveTurnM47a s t w pw ps turn spans receipt? macKey numQueries).1 = 0 := by
  unfold proveTurnM47a
  simp [hExhausted, turnVerdictM47aBytes]

/-- **Theorem 5 (`verifyTurnM47a_rejects_exhausted_budget`):**
    Whenever `st.withinLeafBudget = false`, `verifyTurnM47a` rejects **every** `TurnVerdictM47a`
    and leaves `SessionStateM47a` unchanged. -/
theorem verifyTurnM47a_rejects_exhausted_budget
    (s : Settings) (wc : ZKRSWeightCommitment) (st : SessionStateM47a)
    (turn : Turn) (spans : Array PolicySpan)
    (receipt? : Option InputReceipt) (macKey : ByteArray) (numQueries : Nat)
    (verdict : TurnVerdictM47a)
    (hExhausted : st.withinLeafBudget = false) :
    verifyTurnM47a s wc st turn spans receipt? macKey numQueries verdict = (false, st) := by
  cases verdict with
  | refusedEmpty => rfl
  | accepted proof =>
    unfold verifyTurnM47a
    simp [hExhausted]

/-! ## 2. Extrinsic Layer 1 Unbounded-Horizon & Mask-Symbol Dominance Proofs -/

/-- **Extrinsic Theorem 6 (`exec_m47a_maskBudget_never_exhausted` — Unbounded `N → ∞`):**
    Directly on `SessionStateM47a.lsmState` and `reblindedLSMStep`: for EVERY turn count
    `st.lsmState.totalTurns : Nat` (with **zero** Turn-1 `N_max` cap!), advancing the binary LSM
    re-blinding state preserves `ReblindedLSMRep`, keeps active roots at `popcount (t + 1)`, and
    guarantees that **every** active level-`ℓ` block satisfies `usedQueries + q ≤ maskBudget = 2^ℓ * q`
    and `commitment.encoding.hidesQueries (usedQueries + q)`. -/
theorem exec_m47a_maskBudget_never_exhausted
    (merge : ReblindedLSMBlock → ReblindedLSMBlock → ReblindedLSMBlock)
    (st : SessionStateM47a) (newBlk : ReblindedLSMBlock) (q : Nat)
    (hRep : ReblindedLSMRep st.lsmState.totalTurns 0 0 q st.lsmState.blocks.toList.reverse)
    (hMergeLvl : ∀ a b, a.level = b.level → (merge a b).level = b.level + 1)
    (hMergeSpan : ∀ a b, a.level = b.level → (merge a b).turnSpan = 2 ^ (b.level + 1))
    (hMergeQ : ∀ a b, a.level = b.level → b.queriesPerTurn = q → (merge a b).queriesPerTurn = q)
    (hMergeBudget : ∀ a b, a.level = b.level → b.queriesPerTurn = q →
      (merge a b).maskBudget = lsmLevelMaskBudget (b.level + 1) q)
    (hMergeMask : ∀ a b, a.level = b.level → b.queriesPerTurn = q →
      (merge a b).maskBudget ≤ (merge a b).commitment.encoding.maskSymbolsPerRow)
    (hMergeUsed : ∀ a b, a.level = b.level → (merge a b).usedQueries = 0)
    (hNewLvl : newBlk.level = 0) (hNewSpan : newBlk.turnSpan = 1)
    (hNewQ : newBlk.queriesPerTurn = q)
    (hNewBudget : newBlk.maskBudget = lsmLevelMaskBudget 0 q)
    (hNewMask : newBlk.maskBudget ≤ newBlk.commitment.encoding.maskSymbolsPerRow)
    (hNewUsed : newBlk.usedQueries = 0) :
    let lsm' := reblindedLSMStep merge st.lsmState newBlk
    ReblindedLSMRep lsm'.totalTurns 0 0 q lsm'.blocks.toList.reverse ∧
    lsm'.blocks.size = popcount lsm'.totalTurns ∧
    (∀ b ∈ lsm'.blocks.toList,
      b.maskBudget = lsmLevelMaskBudget b.level q ∧
      b.usedQueries + q ≤ b.maskBudget ∧
      b.commitment.encoding.hidesQueries (b.usedQueries + q)) :=
  reblindedLSM_never_exhausts_mask_budget merge st.lsmState newBlk q hRep
    hMergeLvl hMergeSpan hMergeQ hMergeBudget hMergeMask hMergeUsed
    hNewLvl hNewSpan hNewQ hNewBudget hNewMask hNewUsed

/-- **Extrinsic Theorem 7 (`exec_m47a_maskRatio_const_unbounded`):**
    At EVERY binary LSM level `ℓ` (independent of both `ℓ` and total turns `N → ∞`),
    the mask-to-payload ratio of a re-blinded level-`ℓ` block is identically constant `q / D0`
    (`O(1)`): `r_ℓ * D0 = q * payloadElems_ℓ` and `(scale * r_ℓ) / payloadElems_ℓ = (scale * q) / D0`. -/
theorem exec_m47a_maskRatio_const_unbounded (ℓ q D0 scale : Nat) :
    lsmLevelMaskBudget ℓ q * D0 = q * lsmLevelPayloadElems ℓ D0 ∧
    (scale * lsmLevelMaskBudget ℓ q) / lsmLevelPayloadElems ℓ D0 = (scale * q) / D0 :=
  reblindedLSM_mask_ratio_const ℓ q D0 scale

/-- Equivalence between `CostModel.costModelStaticKVMaskSymbols` and `LSMReblind.staticTotalMaskSymbols`. -/
theorem costModelStaticKVMaskSymbols_eq (N q : Nat) :
    costModelStaticKVMaskSymbols N q = staticTotalMaskSymbols N q :=
  rfl

/-- Equivalence between `CostModel.costModelReblindedKVMaskSymbols` and `LSMReblind.reblindedLSMTotalMaskSymbols`. -/
theorem costModelReblindedKVMaskSymbols_eq (N q : Nat) :
    costModelReblindedKVMaskSymbols N q = reblindedLSMTotalMaskSymbols N q :=
  rfl

/-- **Extrinsic Theorem 8 (`exec_m47a_totalMaskSymbols_strict_lt_static`):**
    For EVERY session length `N ≥ 8` and query budget `q ≥ 1`, total KV column-axis mask symbols
    written under M4.7a Explicit LSM Re-Blinding (`O(N q log N)`) are **strictly smaller** than
    under static lifetime masking (`Θ(N² q)`), in both `LSMReblind` and `CostModel`. -/
theorem exec_m47a_totalMaskSymbols_strict_lt_static (N q : Nat) (hN : 8 ≤ N) (hq : 1 ≤ q) :
    reblindedLSMTotalMaskSymbols N q ≤ N * (Nat.log2 N + 1) * q ∧
    reblindedLSMTotalMaskSymbols N q < staticTotalMaskSymbols N q ∧
    costModelReblindedKVMaskSymbols N q < costModelStaticKVMaskSymbols N q := by
  have hMain := reblindedLSM_beats_static_mask_asymptotic N 0 q
  have hUpper := hMain.2.1
  have hStrict := hMain.2.2 (by omega) hq
  exact ⟨hUpper, hStrict, hStrict⟩

/-! ## 3. Layer 2 Roofline Long-Horizon Dominance (`N = 512, c = 128, q = 128`) -/

/-- **Layer 2 Roofline Theorem 9 (`roofline_m47a_strict_lt_static_N512_8B`):**
    On **Llama-3.1 8B (`1× H100`, `B = 1`, `N = 512, c = 128, q = 128`, strict every-turn)**,
    Milestone 4.7a Explicit LSM Re-Blinding strictly beats Static M4.6 on end-to-end Roofline
    wall-clock time by eliminating the `+99.8%` KV-block RS/Merkle mask blowup. -/
theorem roofline_m47a_strict_lt_static_N512_8B :
    (evalAblationRow "M4.7a" "Llama-3.1 8B" llama8BSettings hw8B 512 128 1
      .everyTurn ProverConfig.m47aFullZK 128).rooflineWallUs <
    (evalAblationRow "M4.6" "Llama-3.1 8B" llama8BSettings hw8B 512 128 1
      .everyTurn ProverConfig.m46FullZK 128).rooflineWallUs := by
  unfold evalAblationRow
  dsimp only
  decide

/-- **Layer 2 Roofline Theorem 10 (`roofline_m47a_strict_lt_static_N512_70B`):**
    On **Llama-3.1 70B (`1× H100`, `B = 1`, `N = 512, c = 128, q = 128`, strict every-turn)**,
    Milestone 4.7a Explicit LSM Re-Blinding strictly beats Static M4.6 on end-to-end Roofline
    wall-clock time. -/
theorem roofline_m47a_strict_lt_static_N512_70B :
    (evalAblationRow "M4.7a" "Llama-3.1 70B" llama70BSettings hw70B 512 128 1
      .everyTurn ProverConfig.m47aFullZK 128).rooflineWallUs <
    (evalAblationRow "M4.6" "Llama-3.1 70B" llama70BSettings hw70B 512 128 1
      .everyTurn ProverConfig.m46FullZK 128).rooflineWallUs := by
  unfold evalAblationRow
  dsimp only
  decide

/-- **Layer 2 Roofline Theorem 11 (`roofline_m47a_strict_lt_static_N512_400B_B24`):**
    On **Llama-4 Maverick 400B (`8× H100`, `B = 24`, `N = 512, c = 128, q = 128`, strict every-turn)**,
    Milestone 4.7a Explicit LSM Re-Blinding strictly beats Static M4.6 on end-to-end Roofline
    wall-clock time. -/
theorem roofline_m47a_strict_lt_static_N512_400B_B24 :
    (evalAblationRow "M4.7a" "Maverick 400B" maverickSettings maverick400B_8xH100 512 128 24
      .everyTurn ProverConfig.m47aFullZK 128).rooflineWallUs <
    (evalAblationRow "M4.6" "Maverick 400B" maverickSettings maverick400B_8xH100 512 128 24
      .everyTurn ProverConfig.m46FullZK 128).rooflineWallUs := by
  unfold evalAblationRow
  dsimp only
  decide

end KVProve
