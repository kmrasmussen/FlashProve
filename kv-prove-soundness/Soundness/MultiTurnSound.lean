/-
# Milestone 4b: Multi-Turn Composition Soundness — Two-Layer Split (`Soundness/MultiTurnSound.lean`)

Mirrors FlashProve's two-layer soundness architecture (`SoundOfVerifyPolicy.lean` →
`SoundOfVerifyAt.lean`), composing single-turn cryptographic soundness across Turns `1 .. N`
(anchored to offline weight commitment `C_M` via `TypedOracleCompiler.Compile.Batch.Cms.cmsRA_binding_at`
and chained across turns via `SessionState.transcriptSeal` / `SessionState.kvBlocks` in the style
of `VerifiableInference.Desc.Plain.fold_chain`):

- **Layer 1 (`multiTurnSound_underPolicy`):** If `KVProve.verifyTurn` accepts Turns `1 .. N`
  under any generic `SpanPolicy` (and valid `InputReceipt`s), then except with probability
  `≤ N * εTurn + εWeight`, the flattened session satisfies `KVProve.sessionMatchesPolicy` at
  the unique extracted weights `M`.
- **Layer 2 (`multiTurnSound_exact` & `multiTurnSound_spanAdaptive`):** Corollaries plugging in
  Milestone 1's `KVProve.sessionMatchesExact_eq_full` and Milestone 2's
  `KVProve.turnMatchesPolicy_exact_iff`:
  - Under an all-`exact` policy, the entire multi-turn transcript matches
    `IntegerTransformer.model` on the flattened prefix from token `0`
    (`KVProve.fullSessionMatchesExact`).
  - Under a mixed span-adaptive policy, every critical (`SpanPolicy.exact`) span matches
    `IntegerTransformer.model` bit-for-bit on the full-prefix trace while every prose
    (`SpanPolicy.clippedGap`) span satisfies `KVProve.fullSpanMatchesPolicy`.
-/
import Soundness.KVFoldSound
import KVProve.Verifier
import KVProve.Equivalence
import KVProve.Policy

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace KVProve.Soundness

open IntegerTransformer
open scoped ENNReal

/-! ## 1. Multi-Turn Live-Verifier Session Transcript -/

/-- A single turn's public inputs, span policy partition, optional signed `InputReceipt`,
    and zero-trust `TurnProof` submitted to `KVProve.verifyTurn`. -/
structure SessionTurnStep where
  turn : KVProve.Turn
  spans : Array KVProve.PolicySpan
  receipt? : Option KVProve.InputReceipt
  proof : KVProve.TurnProof
  deriving Inhabited

/-- Run `KVProve.verifyTurn` sequentially across a list of turns, chaining `SessionState`
    (`transcriptSeal`, `kvBlocks`, `turnsVerified`, `totalTokens`, `budget`) and halting with
    `(false, st)` on the first rejected turn. -/
def verifySessionSteps (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (st : KVProve.SessionState) :
    List SessionTurnStep → Bool × KVProve.SessionState
  | [] => (true, st)
  | step :: rest =>
    let (ok, stNext) :=
      KVProve.verifyTurn s t wc st step.turn step.spans step.receipt? macKey step.proof numQueries
    if ok then
      verifySessionSteps s t wc macKey numQueries stNext rest
    else
      (false, st)

/-- Live-verifier multi-turn session verification starting from `SessionState.init wc.root`. -/
def verifySession (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (steps : List SessionTurnStep) :
    Bool × KVProve.SessionState :=
  verifySessionSteps s t wc macKey numQueries (KVProve.SessionState.init wc.root) steps

/-- Extract `(Turn, List PolicySpan)` pairs for Milestone 2's `KVProve.sessionMatchesPolicy`. -/
def sessionTurnSpecs (steps : List SessionTurnStep) :
    List (KVProve.Turn × List KVProve.PolicySpan) :=
  steps.map fun st => (st.turn, st.spans.toList)

/-- Extract the raw `List KVProve.Turn` for Milestone 1's `KVProve.sessionMatchesExact`
    and `KVProve.fullSessionMatchesExact`. -/
def sessionTurns (steps : List SessionTurnStep) : List KVProve.Turn :=
  steps.map fun st => st.turn

/-- Flattened prefix token array of the first `k` turns in `steps`. -/
def flattenSessionPrefix (steps : List SessionTurnStep) (k : Nat) : Array Nat :=
  (steps.take k).foldl (fun acc step => acc ++ step.turn.tokens) #[]

/-! ## 2. Cross-Turn State Invariant & Single-Turn Soundness Reduction -/

/-- Binding invariant connecting an `ExtractedKVBlocks` family (extracted from Bob's committed
    Merkle roots `kvBlocks`) to the mathematical `KVCache` `kv`: for every committed block `b`,
    layer `l`, key/value flag `isVal`, token offset `tok`, and column `c`, the committed matrix
    entry equals `kv.layers[l].(keys/values)[blk.startPos + tok][c]` under `onBytesEToGlE`. -/
def ExtractedKVBlocksMatchesCache (s : Settings)
    (kvBlocks : Array KVProve.KVBlockCommitment)
    (extracted : ExtractedKVBlocks kvBlocks) (kv : KVProve.KVCache) : Prop :=
  ∀ (b : Fin kvBlocks.size) (l : Fin s.layers) (isVal : Bool)
    (tok : Fin kvBlocks[b].tokenCount) (c : Fin s.keyValueWidth),
    kvBlocks[b].startPos + tok.val < kv.len ∧
    ∃ (hRow : KVProve.kvBlockRowIndex kvBlocks[b].tokenCount l.val isVal tok.val <
        kvBlocks[b].committedRows)
      (hCol : c.val < KVProve.kvPaddedWidth kvBlocks[b].kvWidth),
      let lkv := kv.layers.entry l.val
      let vec := (if isVal then lkv.values else lkv.keys).entry (kvBlocks[b].startPos + tok.val)
      onBytesEToGlE ((extracted b).rows ⟨_, hRow⟩ ⟨c.val, hCol⟩) =
        onBytesEToGlE (KVProve.intToE (vec.entry c.val))

/-- Inductive cross-turn state invariant connecting Bob's live `SessionState` to the true
    `KVCache` and flattened `past` token prefix of `IntegerTransformer.trace s t M past`.
    Parallels `VerifiableInference.Desc.Plain.fold_chain_keeps`'s step promise `on k`.
    Includes the `extracted ↔ kv` binding invariant for all committed past blocks `st.kvBlocks`. -/
def SessionKVBound (s : Settings) (t : Tables) (M : Weights)
    (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat) : Prop :=
  kv.len = st.totalTokens ∧
  kv.pastOk = true ∧
  KVProve.KVCache.matchesTrace s (IntegerTransformer.trace s t M past) kv ∧
  past.all (fun tok => tok < s.vocabulary) = true ∧
  st.turnsVerified = st.kvBlocks.size ∧
  ∃ (extracted : ExtractedKVBlocks st.kvBlocks),
    ExtractedKVBlocksMatchesCache s st.kvBlocks extracted kv

/-- Base case: `SessionKVBound` holds at Turn `0` for `SessionState.init wc.root`,
    `KVCache.empty s.layers`, and `past = #[]`. -/
theorem SessionKVBound.init (s : Settings) (t : Tables) (M : Weights) (root : KVProve.Digest) :
    SessionKVBound s t M (KVProve.SessionState.init root) (KVProve.KVCache.empty s.layers) #[] := by
  refine ⟨rfl, rfl, KVProve.KVCache.empty_matchesTrace s t M, by simp, rfl,
    ⟨fun b => Fin.elim0 b, fun b => Fin.elim0 b⟩⟩

/-- Single-turn soundness predicate (the per-step reduction chained across Turns `1 .. N`,
    backed by `Bridges.kvProveSumcheck_roundSoundness`, `Bridges.kvProveLogUp_soundness`,
    `KVFoldSound.kvFold_sound`, and `TypedOracleCompiler.Compile.Batch.Cms.cmsRA_binding_at`):
    whenever `KVProve.verifyTurn` accepts `step` from a `SessionKVBound` state `(st, kv, past)`
    and execution avoids the weight-binding bad event and turn-`k` bad event, `step` satisfies
    `KVProve.turnMatchesPolicy` at `M` and preserves `SessionKVBound` into Turn `k + 1`. -/
def SingleTurnStepSound (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnStep) : Prop :=
  SessionKVBound s t M st kv past →
  ∀ stNext : KVProve.SessionState,
    KVProve.verifyTurn s t wc st step.turn step.spans step.receipt? macKey step.proof numQueries =
      (true, stNext) →
    KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
    SessionKVBound s t M stNext
      (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (past ++ step.turn.tokens)

/-- Primitive Weight-Commitment Binding predicate for `wc` (`C_M`) and extracted weights `M`
    (discharged via `Bridges.kvProveMerkle_binding`, `Bridges.kvProveSumcheck_exists_badRound`,
    and `TypedOracleCompiler.Compile.Batch.Cms.cmsRA_binding_at`):
    1. Every accepted `verifyWeightRowOpening` on the embedding table binds `claimedRow` to the
       exact `M.embedding` row at `rowIdx`.
    2. Every accepted `verifyBatchMatMul` on any committed weight matrix `(kind, layer)` of shape
       `rows × cols` binds `Y = X · mat` (`Y[u][c] = ∑_r X[u][r] · mat[r][c]`, matching
       `IntegerTransformer.product`). -/
structure WeightCommitBound (s : Settings) (wc : KVProve.WeightCommitment)
    (numQueries : Nat) (M : Weights) : Prop where
  embeddingRowBound :
    ∀ (tr tr' : KVProve.Transcript) (rowIdx : Nat) (claimedRow : Array OnBytes.E)
      (proof : KVProve.WeightRowOpeningProof),
      KVProve.verifyWeightRowOpening tr wc
        (KVProve.weightMatrixIndex s.layers .embedding)
        s.vocabulary s.width rowIdx claimedRow numQueries proof = some tr' →
      claimedRow.size = s.width ∧
      ∀ c : Fin s.width,
        onBytesEToGlE (claimedRow.getD c.val OnBytes.zeroE) =
          onBytesEToGlE (KVProve.intToE ((M.embedding.entry rowIdx).entry c.val))
  batchMatMulBound :
    ∀ (kind : KVProve.WeightMatrixKind) (layer rows cols : Nat)
      (tr tr' : KVProve.Transcript) (X Y : Array (Array OnBytes.E))
      (proof : KVProve.BatchMatMulProof),
      KVProve.verifyBatchMatMul tr wc
        (KVProve.weightMatrixIndex s.layers kind layer)
        rows cols X Y numQueries proof = some tr' →
      ∀ (mat : Matrix),
        (match kind with
          | .embedding => mat = M.embedding
          | .wq        => mat = (M.perLayer.entry layer).query
          | .wk        => mat = (M.perLayer.entry layer).key
          | .wv        => mat = (M.perLayer.entry layer).value
          | .wo        => mat = (M.perLayer.entry layer).output
          | .wGate     => mat = (M.perLayer.entry layer).shared.gate
          | .wUp       => mat = (M.perLayer.entry layer).shared.up
          | .wDown     => mat = (M.perLayer.entry layer).shared.down
          | .head      => mat = M.head) →
        ∀ (u : Fin X.size) (c : Fin cols),
          onBytesEToGlE ((Y.getD u.val #[]).getD c.val OnBytes.zeroE) =
            ∑ r : Fin rows,
              onBytesEToGlE ((X.getD u.val #[]).getD r.val OnBytes.zeroE) *
              onBytesEToGlE (KVProve.intToE ((mat.entry r.val).entry c.val))

/-- Primitive Sumcheck soundness hypothesis for a single turn: every accepted
    `KVProve.verifySumcheck` invocation inside `step.proof` avoids `Alg.BadRound`
    (discharged via `Bridges.kvProveSumcheck_roundSoundness` and
    `Bridges.kvProveSumcheck_exists_badRound`). -/
def TurnSumchecksSound : Prop :=
  ∀ {v : ℕ} (g : (Fin v → GlE) → GlE), Alg.DegLE (fun _ => 2) g →
    ∀ (tr tr' : KVProve.Transcript) (claimedSum finalClaim : OnBytes.E)
      (proof : KVProve.SumcheckProof) (rs : Array OnBytes.E),
      KVProve.verifySumcheck tr v claimedSum proof = some (rs, finalClaim, tr') →
      (hrs : rs.size = v) →
      onBytesEToGlE finalClaim = g (fun i => onBytesEToGlE (rs[i.val]'(by omega))) →
      onBytesEToGlE claimedSum = ∑ x : Fin v → Bool, g (fun i => if x i then 1 else 0)

/-- Primitive LogUp soundness hypothesis for a single turn: every accepted
    `KVProve.verifyLogUp` invocation inside `step.proof` avoids `BadLogUpBeta` and
    `BadLogUpGamma` (discharged via `Bridges.kvProveLogUp_soundness`). -/
def TurnLookupsSound : Prop :=
  ∀ (tr tr' : KVProve.Transcript)
    (tablePairs lookupPairs : Array (OnBytes.E × OnBytes.E))
    (proof : KVProve.LogUpProof),
    KVProve.verifyLogUp tr tablePairs lookupPairs proof = some tr' →
    lookupPairs.size < Code.pGold →
    (∀ j : Fin tablePairs.size, proof.multiplicities.getD j.val 0 < Code.pGold) →
    ∀ i : Fin lookupPairs.size, ∃ j : Fin tablePairs.size,
      onBytesEToGlE lookupPairs[i].1 = onBytesEToGlE tablePairs[j].1 ∧
      onBytesEToGlE lookupPairs[i].2 = onBytesEToGlE tablePairs[j].2

/-- Primitive Folded Past-KV soundness hypothesis for a single turn: given extracted past
    blocks `extracted` committed in `st.kvBlocks` matching `kv`, every accepted
    `KVProve.verifyFoldedKVOpening` in `step.proof` avoids `Ev.HashEvent`, `BadKVQueryMiss`,
    and `BadKVFoldAlpha` (discharged via `KVFoldSound.kvFold_sound`). -/
def TurnKVFoldSound {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (romTr : List EvT)
    (st : KVProve.SessionState) (numQueries : Nat)
    (extracted : ExtractedKVBlocks st.kvBlocks) : Prop :=
  ¬ Ev.HashEvent romTr ∧
  ExtractedKVBlocks.CommittedIn V romTr st.kvBlocks extracted ∧
  ∀ (fsTr fsTr' : KVProve.Transcript) (r : Array OnBytes.E)
    (proof : KVProve.FoldedKVOpeningProof),
    KVProve.verifyFoldedKVOpening fsTr st.kvBlocks r numQueries proof = some fsTr' →
    FoldedOpeningRecordedIn V romTr st.kvBlocks proof →
    (hRows : ∀ b : Fin st.kvBlocks.size,
      proof.rowIndices.getD b.val 0 < st.kvBlocks[b].committedRows) →
    ∀ b : Fin st.kvBlocks.size,
      onBytesEToGlE (proof.claimedEvals.getD b.val OnBytes.zeroE) =
        evalMLEGlE ((extracted b).rowArr ⟨proof.rowIndices.getD b.val 0, hRows b⟩)
          (fun (i : Fin (KVProve.kvColVars st.kvBlocks[b].kvWidth)) =>
            OnBytes.Slice.readV r i.val)

/-- Field-injectivity range bounds (`|x| < goldilocksP / 2`) closing the mod-`pGold` wraparound
    counterexample on `proof.embedded`, `proof.logits`, and the true model outputs so that
    `onBytesEToGlE (intToE a) = onBytesEToGlE (intToE b)` implies `a = b` in `Int`. -/
structure TurnProofRangeBounded (s : Settings) (t : Tables) (M : Weights)
    (kv : KVProve.KVCache) (turn : KVProve.Turn) (proof : KVProve.TurnProof) : Prop where
  embeddedBounded :
    ∀ (u : Fin turn.tokens.size) (c : Fin s.width),
      ((proof.embedded.entry u.val).entry c.val).natAbs < KVProve.goldilocksP / 2 ∧
      ((M.embedding.entry (turn.tokens.getD u.val 0)).entry c.val).natAbs < KVProve.goldilocksP / 2
  logitsBounded :
    let res := KVProve.runChunk s t M kv turn.tokens
    ∀ (u : Fin turn.tokens.size) (v : Fin s.vocabulary),
      ((proof.logits.entry u.val).entry v.val).natAbs < KVProve.goldilocksP / 2 ∧
      ((res.allLogits.entry u.val).entry v.val).natAbs < KVProve.goldilocksP / 2

/-- ROM-recording & `< Code.pGold` LogUp size/multiplicity preconditions for `step.proof`. -/
structure TurnOpeningsAndLogUpSpec {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (romTr : List EvT)
    (st : KVProve.SessionState) (proof : KVProve.TurnProof) : Prop where
  crossScoreRecorded :
    ∀ (l : Fin proof.layerProofs.size) (idx : Fin proof.layerProofs[l].crossScoreProofs.size),
      FoldedOpeningRecordedIn V romTr st.kvBlocks
        proof.layerProofs[l].crossScoreProofs[idx].kvOpening
  crossValRecorded :
    ∀ (l : Fin proof.layerProofs.size) (idx : Fin proof.layerProofs[l].crossValRowProofs.size),
      FoldedOpeningRecordedIn V romTr st.kvBlocks
        proof.layerProofs[l].crossValRowProofs[idx].kvOpening
  newKVBindRecorded :
    ∀ (idx : Fin proof.newKVBind.rowOpenings.size),
      FoldedOpeningRecordedIn V romTr #[proof.newKVCommit]
        proof.newKVBind.rowOpenings[idx]
  logupBounds :
    ∀ (l : Fin proof.layerProofs.size),
      proof.layerProofs[l].exLogUp.multiplicities.all (· < Code.pGold) = true ∧
      proof.layerProofs[l].siluLogUp.logup.multiplicities.all (· < Code.pGold) = true

/-- Per-layer arithmetic + final RMSNorm + cross-turn (`γ`, `rValCol`) Schwartz–Zippel
    non-collision soundness for `step.proof`: when all layers and `finalNorm` pass
    `verifyLayerTurn` / `verifyRMSNormChunk` / `newKVBind` starting from the verified
    `proof.embedded` (matching `M.embedding` at `turn.tokens`), then:
    1. All 8 integer range conditions hold on the chunk (`chunkConditionsHold = true`),
    2. `proof.finalNorm.out` matches the mathematical `chunkFinalNorm.map (·.out)` in `s.width`,
    3. The newly committed block `proof.newKVCommit` extracts to a valid `ExtractedKVBlock`
       matching `newBlocks` across all layers, keys/values, tokens, and columns. -/
def TurnLayersAndNormSound (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (st : KVProve.SessionState) (kv : KVProve.KVCache) (M : Weights)
    (turn : KVProve.Turn) (proof : KVProve.TurnProof) (numQueries : Nat) : Prop :=
  ∀ (tr1 tr2 tr3 tr4 : KVProve.Transcript) (lastStream : Matrix) (newKVs : Array KVProve.LayerKV),
    (∀ (u : Fin turn.tokens.size) (c : Fin s.width),
      (proof.embedded.entry u.val).entry c.val =
        (M.embedding.entry (turn.tokens.getD u.val 0)).entry c.val) →
    (List.range s.layers).foldl (fun accOpt l =>
      match accOpt with
      | none => none
      | some (curStream, accKVs, tr) =>
        match KVProve.verifyLayerTurn s t wc st l curStream numQueries tr
                (proof.layerProofs.getD l default) with
        | none => none
        | some (nextStream, lkv, tr') => some (nextStream, accKVs.push lkv, tr'))
      (some (proof.embedded, #[], tr1)) = some (lastStream, newKVs, tr2) →
    KVProve.verifyRMSNormChunk tr3 s.finalBits s.finalShift s.finalEps
      lastStream proof.finalNorm = some tr4 →
    let embNew := turn.tokens.map fun tok => M.embedding.entry tok
    let (chunkLayers, newBlocks) := KVProve.firstLayersChunk s t M kv embNew s.layers
    let lastNew := streamAbove embNew chunkLayers
    let chunkFinalNorm := lastNew.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
    KVProve.chunkConditionsHold s chunkLayers chunkFinalNorm turn.tokens.size = true ∧
    proof.finalNorm.out.size = turn.tokens.size ∧
    (∀ (u : Fin turn.tokens.size),
      (chunkFinalNorm.entry u.val).out.size = s.width ∧
      ∀ (c : Fin s.width),
        (proof.finalNorm.out.entry u.val).entry c.val =
          ((chunkFinalNorm.entry u.val).out).entry c.val) ∧
    ∃ (ebNew : ExtractedKVBlock proof.newKVCommit),
      ∀ (l : Fin s.layers) (isVal : Bool) (tok : Fin proof.newKVCommit.tokenCount)
        (c : Fin s.keyValueWidth),
        ∃ (hRow : KVProve.kvBlockRowIndex proof.newKVCommit.tokenCount l.val isVal tok.val <
            proof.newKVCommit.committedRows)
          (hCol : c.val < KVProve.kvPaddedWidth proof.newKVCommit.kvWidth),
          let lkv := newBlocks.entry l.val
          let vec := (if isVal then lkv.values else lkv.keys).entry tok.val
          onBytesEToGlE (ebNew.rows ⟨_, hRow⟩ ⟨c.val, hCol⟩) =
            onBytesEToGlE (KVProve.intToE (vec.entry c.val))

/-! ### Field-Injectivity & `verifyTurn` Unpacking Helpers -/

private theorem goldilocksP_eq_pGold : KVProve.goldilocksP = Code.pGold := by
  unfold KVProve.goldilocksP Code.pGold; decide

private theorem toF_intToF (x : Int) :
    OnBytes.Slice.toF (KVProve.intToF x) = (x : GlF) := by
  unfold KVProve.intToF OnBytes.Slice.toF
  have hpEq : KVProve.goldilocksP = Code.pGold := goldilocksP_eq_pGold
  have hpLt : Code.pGold < 2 ^ 64 := by unfold Code.pGold; decide
  by_cases hx : x ≥ 0
  · simp only [hx, ↓reduceIte]
    have hmod : x.toNat % Code.pGold < UInt64.size := by
      have h1 : x.toNat % Code.pGold < Code.pGold := Nat.mod_lt _ (by unfold Code.pGold; decide)
      have h2 : Code.pGold < UInt64.size := by unfold Code.pGold; decide
      omega
    rw [hpEq]
    have hu : (UInt64.ofNat (x.toNat % Code.pGold)).toNat = x.toNat % Code.pGold := by
      rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt hmod]
    rw [hu]
    have hcast : ((x.toNat % Code.pGold : ℕ) : GlF) = (x.toNat : GlF) :=
      ZMod.natCast_mod x.toNat Code.pGold
    rw [hcast]
    have hxeq : (x.toNat : Int) = x := Int.toNat_of_nonneg hx
    conv_rhs => rw [← hxeq, Int.cast_natCast]
  · simp only [hx, ↓reduceIte]
    have hneg : 0 < -x := by omega
    have hnx : ((-x).toNat : Int) = -x := Int.toNat_of_nonneg (by omega)
    by_cases hr0 : (-x).toNat % KVProve.goldilocksP = 0
    · simp only [hr0, beq_self_eq_true, ↓reduceIte]
      change ((0 : UInt64).toNat : GlF) = (x : GlF)
      rw [hpEq] at hr0
      have hdvd : Code.pGold ∣ (-x).toNat := Nat.dvd_of_mod_eq_zero hr0
      have h0 : ((-x).toNat : GlF) = 0 := (ZMod.natCast_eq_zero_iff _ _).mpr hdvd
      have hxneg : (x : GlF) = -((-x).toNat : GlF) := by
        have : x = -((-x).toNat : Int) := by rw [hnx, neg_neg]
        conv_lhs => rw [this, Int.cast_neg, Int.cast_natCast]
      rw [hxneg, h0, neg_zero]
      simp
    · have hbf : ((-x).toNat % KVProve.goldilocksP == 0) = false := beq_false_of_ne hr0
      simp only [hbf, Bool.false_eq_true, ↓reduceIte]
      rw [hpEq] at hr0 ⊢
      set r := (-x).toNat % Code.pGold
      have hrPos : 0 < r := Nat.pos_of_ne_zero hr0
      have hrLt : r < Code.pGold := Nat.mod_lt _ (by unfold Code.pGold; decide)
      have hsubLt : Code.pGold - r < UInt64.size := by
        have h2 : Code.pGold < UInt64.size := by unfold Code.pGold; decide
        omega
      have hu : (UInt64.ofNat (Code.pGold - r)).toNat = Code.pGold - r := by
        rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt hsubLt]
      rw [hu]
      rw [Nat.cast_sub (le_of_lt hrLt), ZMod.natCast_self, zero_sub]
      have hrcast : (r : GlF) = ((-x).toNat : GlF) := ZMod.natCast_mod (-x).toNat Code.pGold
      rw [hrcast]
      have hxneg : (x : GlF) = -((-x).toNat : GlF) := by
        have : x = -((-x).toNat : Int) := by rw [hnx, neg_neg]
        conv_lhs => rw [this, Int.cast_neg, Int.cast_natCast]
      rw [hxneg]

private theorem readE_intToE (x : Int) :
    onBytesEToGlE (KVProve.intToE x) = (x : GlE) := by
  unfold KVProve.intToE onBytesEToGlE
  rw [OnBytes.Slice.readE_ofF, toF_intToF, map_intCast]

/-- Exact field-injectivity lemma closing the mod-`pGold` wraparound gap: if `|a|, |b| < pGold / 2`
    and `intToE a` equals `intToE b` under `onBytesEToGlE`, then `a = b` in `Int`. -/
theorem intToE_injective_of_abs_lt (a b : Int)
    (ha : a.natAbs < KVProve.goldilocksP / 2)
    (hb : b.natAbs < KVProve.goldilocksP / 2)
    (heq : onBytesEToGlE (KVProve.intToE a) = onBytesEToGlE (KVProve.intToE b)) :
    a = b := by
  have hF : (a : GlF) = (b : GlF) := by
    have hE : algebraMap GlF GlE (a : GlF) = algebraMap GlF GlE (b : GlF) := by
      rw [map_intCast, map_intCast, ← readE_intToE a, ← readE_intToE b, heq]
    exact (RingHom.injective (algebraMap GlF GlE)) hE
  have hsub : ((a - b : Int) : GlF) = 0 := by rw [Int.cast_sub, hF, sub_self]
  have hdvd : (Code.pGold : Int) ∣ (a - b) := (ZMod.intCast_zmod_eq_zero_iff_dvd (a - b) Code.pGold).mp hsub
  have hdvdNat : Code.pGold ∣ (a - b).natAbs := Int.natCast_dvd.mp hdvd
  have hlt : (a - b).natAbs < Code.pGold := by
    have hp : KVProve.goldilocksP = Code.pGold := goldilocksP_eq_pGold
    omega
  have hzero : (a - b).natAbs = 0 := Nat.eq_zero_of_dvd_of_lt hdvdNat hlt
  omega

private theorem sumOver_cast_GlE (n : ℕ) (f : ℕ → Int) :
    ((sumOver n f : Int) : GlE) = ∑ i : Fin n, ((f i.val : Int) : GlE) := by
  induction n with
  | zero => simp [sumOver]
  | succ n ih =>
    rw [sumOver, Int.cast_add, ih, Fin.sum_univ_castSucc]
    rfl

private theorem foldl_emb_all {α : Type} (f : α → Nat → Option α) :
    ∀ (l : List Nat) (init out : α),
      l.foldl (fun accOpt u => match accOpt with | none => none | some a => f a u) (some init) =
        some out →
      ∀ u ∈ l, ∃ a a', f a u = some a'
  | [], _, _, _, _, hu => nomatch hu
  | x :: xs, init, out, h, u, hu => by
    simp only [List.foldl_cons] at h
    cases hfx : f init x with
    | none =>
      rw [hfx] at h
      have hnone : ∀ (ys : List Nat),
          ys.foldl (fun accOpt u => match accOpt with | none => none | some a => f a u) none =
            none := by
        intro ys; induction ys with
        | nil => rfl
        | cons _ _ ih => exact ih
      rw [hnone] at h; cases h
    | some a1 =>
      rw [hfx] at h
      rcases List.mem_cons.mp hu with rfl | hmem
      · exact ⟨init, a1, hfx⟩
      · exact foldl_emb_all f xs a1 out h u hmem

private theorem verifyTurn_accept_spec
    (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (st : KVProve.SessionState) (turn : KVProve.Turn) (spans : Array KVProve.PolicySpan)
    (receipt? : Option KVProve.InputReceipt) (macKey : ByteArray)
    (proof : KVProve.TurnProof) (numQueries : Nat) (stNext : KVProve.SessionState)
    (hVer : KVProve.verifyTurn s t wc st turn spans receipt? macKey proof numQueries =
      (true, stNext)) :
    0 < turn.externalInput.size ∧
    st.totalTokens + turn.tokens.size ≤ s.positions ∧
    turn.tokens.all (fun tok => tok < s.vocabulary) = true ∧
    proof.embedded.size = turn.tokens.size ∧
    proof.logits.size = turn.tokens.size ∧
    proof.newKVCommit.startPos = st.totalTokens ∧
    proof.newKVCommit.tokenCount = turn.tokens.size ∧
    KVProve.isValidPartition spans.toList turn.modelOutput.size = true ∧
    (∀ u < turn.tokens.size, ∃ tr tr',
      KVProve.verifyWeightRowOpening tr wc (KVProve.weightMatrixIndex s.layers .embedding)
        s.vocabulary s.width (turn.tokens.getD u 0)
        ((proof.embedded.entry u).map KVProve.intToE) numQueries
        (proof.embOpenings.getD u default) = some tr') ∧
    (∃ (tr1 tr2 tr3 tr4 tr5 : KVProve.Transcript) (lastStream : Matrix) (newKVs : Array KVProve.LayerKV),
      (List.range s.layers).foldl (fun accOpt l =>
        match accOpt with
        | none => none
        | some (curStream, accKVs, tr) =>
          match KVProve.verifyLayerTurn s t wc st l curStream numQueries tr
                  (proof.layerProofs.getD l default) with
          | none => none
          | some (nextStream, lkv, tr') => some (nextStream, accKVs.push lkv, tr'))
        (some (proof.embedded, #[], tr1)) = some (lastStream, newKVs, tr2) ∧
      KVProve.verifyRMSNormChunk tr3 s.finalBits s.finalShift s.finalEps
        lastStream proof.finalNorm = some tr4 ∧
      KVProve.verifyBatchMatMul tr4 wc (KVProve.weightMatrixIndex s.layers .head)
        s.width s.vocabulary
        (KVProve.matrixToE proof.finalNorm.out) (KVProve.matrixToE proof.logits)
        numQueries proof.headProof = some tr5) ∧
    spans.toList.all (KVProve.spanMatchesProvedLogits s.vocabulary proof.logits turn) = true ∧
    stNext.turnsVerified = st.turnsVerified + 1 ∧
    stNext.totalTokens = st.totalTokens + turn.tokens.size ∧
    stNext.kvBlocks = st.kvBlocks.push proof.newKVCommit := by
  unfold KVProve.verifyTurn at hVer
  dsimp only at hVer
  set tokens := turn.tokens
  set m := tokens.size
  set headerOk : Bool :=
    wc.matchesSettings s &&
    st.weightCommitRoot == wc.root &&
    s.experts == 0 &&
    0 < turn.externalInput.size &&
    st.totalTokens + m ≤ s.positions &&
    (tokens.all fun tok => tok < s.vocabulary) &&
    proof.turnIndex == st.turnsVerified &&
    proof.pastLen == st.totalTokens &&
    proof.chunkLen == m &&
    proof.embedded.size == m &&
    proof.embOpenings.size == m &&
    proof.layerProofs.size == s.layers &&
    proof.logits.size == m &&
    KVProve.matrixInSignedGoldilocksRange proof.embedded &&
    KVProve.matrixInSignedGoldilocksRange proof.logits &&
    proof.newKVCommit.turnIndex == st.turnsVerified &&
    proof.newKVCommit.startPos == st.totalTokens &&
    proof.newKVCommit.tokenCount == m &&
    proof.newKVCommit.numLayers == s.layers &&
    proof.newKVCommit.kvWidth == s.keyValueWidth &&
    KVProve.isValidPartition spans.toList turn.modelOutput.size
  by_cases hHdr : (!headerOk) = true
  · rw [if_pos hHdr] at hVer; cases hVer
  · rw [if_neg hHdr] at hVer
    have hHdrT : headerOk = true := by simpa using hHdr
    simp only [headerOk, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hHdrT
    rcases hHdrT with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, hExtPos⟩, hPosLe⟩, hTokVoc⟩, _⟩, _⟩, _⟩, hEmbSz⟩, _⟩, _⟩, hLogSz⟩, _⟩, _⟩, _⟩, hStartPos⟩, hTokCnt⟩, _⟩, _⟩, hPart⟩
    set tr0 := (KVProve.Transcript.init "KVProve.FullTurn.v1")
      |>.absorbBytes "session.weightRoot" wc.root
      |>.absorbBytes "session.prevSeal" st.transcriptSeal
      |>.absorbBytes "turn.newKVRoot" proof.newKVCommit.merkleRoot
      |>.absorbBytes "turn.tokens" (KVProve.natArrayToBytes tokens)
    set embRes : Option KVProve.Transcript :=
      (List.range m).foldl (fun accOpt u =>
        match accOpt with
        | none => none
        | some tr =>
          let tok := tokens.getD u 0
          let rowE := (proof.embedded.entry u).map KVProve.intToE
          KVProve.verifyWeightRowOpening tr wc (KVProve.weightMatrixIndex s.layers .embedding)
            s.vocabulary s.width tok rowE numQueries (proof.embOpenings.getD u default))
        (some tr0)
    have hAfterRcpt :
        (match embRes with
        | none => (false, st)
        | some tr1 =>
          let layersRes : Option (Matrix × Array KVProve.LayerKV × KVProve.Transcript) :=
            (List.range s.layers).foldl (fun accOpt l =>
              match accOpt with
              | none => none
              | some (curStream, newKVs, tr) =>
                match KVProve.verifyLayerTurn s t wc st l curStream numQueries tr
                        (proof.layerProofs.getD l default) with
                | none => none
                | some (nextStream, lkv, tr') => some (nextStream, newKVs.push lkv, tr'))
              (some (proof.embedded, #[], tr1))
          match layersRes with
          | none => (false, st)
          | some (lastStream, newKVs, tr2) =>
            let colVars := KVProve.kvColVars s.keyValueWidth
            let paddedW := KVProve.kvPaddedWidth s.keyValueWidth
            let (rNewKV, tr2a) := KVProve.challengeVecE tr2 "turn.newKV.r" colVars
            let realRows := s.layers * 2 * m
            if proof.newKVBind.rowOpenings.size != realRows then
              (false, st)
            else
              let newKVArr : Array KVProve.KVBlockCommitment := #[proof.newKVCommit]
              let bindRes : Option KVProve.Transcript :=
                (List.range realRows).foldl (fun accOpt rIdx =>
                  match accOpt with
                  | none => none
                  | some tr =>
                    let op := proof.newKVBind.rowOpenings.getD rIdx default
                    let blockIdx := rIdx / m
                    let tokInBlock := rIdx % m
                    let l := blockIdx / 2
                    let isVal := blockIdx % 2 == 1
                    let lkv := newKVs.getD l default
                    let vec := (if isVal then lkv.values else lkv.keys).entry tokInBlock
                    let rowPad := Array.ofFn (n := paddedW) fun ⟨c, _⟩ =>
                      if c < s.keyValueWidth then KVProve.intToE (vec.entry c) else OnBytes.zeroE
                    let expectedEval := KVProve.evalMLE rowPad rNewKV
                    if op.rowIndices != #[rIdx] || op.claimedEvals != #[expectedEval] then
                      none
                    else
                      KVProve.verifyFoldedKVOpening tr newKVArr rNewKV numQueries op)
                  (some tr2a)
              match bindRes with
              | none => (false, st)
              | some tr3 =>
                match KVProve.verifyRMSNormChunk tr3 s.finalBits s.finalShift s.finalEps
                        lastStream proof.finalNorm with
                | none => (false, st)
                | some tr4 =>
                  match KVProve.verifyBatchMatMul tr4 wc (KVProve.weightMatrixIndex s.layers .head)
                          s.width s.vocabulary
                          (KVProve.matrixToE proof.finalNorm.out) (KVProve.matrixToE proof.logits)
                          numQueries proof.headProof with
                  | none => (false, st)
                  | some tr5 =>
                    let policyOk :=
                      spans.toList.all (KVProve.spanMatchesProvedLogits s.vocabulary proof.logits turn)
                    if !policyOk then
                      (false, st)
                    else
                      let sealVal := tr5.seal
                      if proof.turnSeal != sealVal then
                        (false, st)
                      else
                        let stNext' : KVProve.SessionState :=
                          { st with
                            turnsVerified := st.turnsVerified + 1
                            totalTokens := st.totalTokens + m
                            kvBlocks := st.kvBlocks.push proof.newKVCommit
                            transcriptSeal := sealVal
                            budget := st.budget.consumeLeafBatches 1 }
                        (true, stNext')) = (true, stNext) := by
      cases receipt? with
      | none => exact hVer
      | some rcpt =>
        by_cases hR : (!(rcpt.turnIndex == st.turnsVerified &&
            KVProve.verifyReceipt (KVProve.verifyReceiptMAC macKey) rcpt turn.externalInput)) = true
        · rw [if_pos hR] at hVer; cases hVer
        · rw [if_neg hR] at hVer; exact hVer
    clear hVer
    have hVer := hAfterRcpt
    clear hAfterRcpt
    cases hTriv : true with
    | false => cases hTriv
    | true =>
      cases hEmb : embRes with
      | none => rw [hEmb] at hVer; cases hVer
      | some tr1 =>
        rw [hEmb] at hVer
        dsimp only at hVer
        set layersRes : Option (Matrix × Array KVProve.LayerKV × KVProve.Transcript) :=
          (List.range s.layers).foldl (fun accOpt l =>
            match accOpt with
            | none => none
            | some (curStream, newKVs, tr) =>
              match KVProve.verifyLayerTurn s t wc st l curStream numQueries tr
                      (proof.layerProofs.getD l default) with
              | none => none
              | some (nextStream, lkv, tr') => some (nextStream, newKVs.push lkv, tr'))
            (some (proof.embedded, #[], tr1))
        cases hLyrs : layersRes with
        | none => rw [hLyrs] at hVer; cases hVer
        | some valLyrs =>
          rcases valLyrs with ⟨lastStream, newKVs, tr2⟩
          rw [hLyrs] at hVer
          dsimp only at hVer
          set colVars := KVProve.kvColVars s.keyValueWidth
          set paddedW := KVProve.kvPaddedWidth s.keyValueWidth
          set realRows := s.layers * 2 * m
          by_cases hBindSz : (proof.newKVBind.rowOpenings.size != realRows) = true
          · rw [if_pos hBindSz] at hVer; cases hVer
          · rw [if_neg hBindSz] at hVer
            split at hVer
            · cases hVer
            · rename_i tr3 _
              split at hVer
              · cases hVer
              · rename_i tr4 hNorm
                split at hVer
                · cases hVer
                · rename_i tr5 hHead
                  set policyOk := spans.toList.all
                    (KVProve.spanMatchesProvedLogits s.vocabulary proof.logits turn)
                  by_cases hPol : (!policyOk) = true
                  · rw [if_pos hPol] at hVer; cases hVer
                  · rw [if_neg hPol] at hVer
                    have hPolT : policyOk = true := by simpa using hPol
                    by_cases hSeal : (proof.turnSeal != tr5.seal) = true
                    · rw [if_pos hSeal] at hVer; cases hVer
                    · rw [if_neg hSeal] at hVer
                      injection hVer with _ hStEq
                      subst hStEq
                      refine ⟨hExtPos, hPosLe, hTokVoc, hEmbSz, hLogSz, hStartPos, hTokCnt, hPart,
                        ?_, ⟨tr1, tr2, tr3, tr4, tr5, lastStream, newKVs, hLyrs, hNorm, hHead⟩,
                        hPolT, rfl, rfl, rfl⟩
                      intro u hu
                      dsimp only [embRes] at hEmb
                      refine foldl_emb_all
                        (fun tr u =>
                          KVProve.verifyWeightRowOpening tr wc
                            (KVProve.weightMatrixIndex s.layers .embedding)
                            s.vocabulary s.width (tokens.getD u 0)
                            ((proof.embedded.entry u).map KVProve.intToE) numQueries
                            (proof.embOpenings.getD u default))
                        (List.range m) tr0 tr1 ?_ u (List.mem_range.mpr (show u < m from hu))
                      rw [← hEmb]
                      congr 1
                      funext accOpt v
                      cases accOpt <;> rfl

private theorem firstArgmax_lt (f : Nat → Int) : ∀ n, firstArgmax f (n + 1) < n + 1
  | 0 => by simp [firstArgmax]
  | n + 1 => by
    unfold firstArgmax
    dsimp only
    split
    · omega
    · have := firstArgmax_lt f n; omega

private theorem firstArgmax_congr (n : Nat) (f g : Nat → Int)
    (h : ∀ v < n, f v = g v) :
    firstArgmax f n = firstArgmax g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold firstArgmax
    dsimp only
    cases n with
    | zero => simp [firstArgmax]
    | succ k =>
      have hih := ih (fun v hv => h v (Nat.lt_succ_of_lt hv))
      have hbestLt : firstArgmax f (k + 1) < k + 1 := firstArgmax_lt f k
      rw [hih, h (k + 1) (Nat.lt_succ_self _), h (firstArgmax g (k + 1)) (by rw [← hih]; omega)]

private theorem streamAbove_firstLayersChunk_size (s : Settings) (t : Tables) (M : Weights)
    (kv : KVProve.KVCache) (embNew : Matrix) (n : Nat) :
    (streamAbove embNew (KVProve.firstLayersChunk s t M kv embNew n).1).size = embNew.size := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [KVProve.firstLayersChunk, KVProve.streamAbove_push, KVProve.layerChunk,
      KVProve.attentionChunk, Array.size_map, KVProve.tabulate_size, ih]

private theorem isValidPartitionFrom_mem_le :
    ∀ (pos totalLen : Nat) (spans : List KVProve.PolicySpan),
      KVProve.isValidPartitionFrom pos spans totalLen = true →
      ∀ sp ∈ spans, sp.start + sp.len ≤ totalLen
  | _, _, [], _, _, h => nomatch h
  | pos, totalLen, hd :: tl, h, sp, hmem => by
    unfold KVProve.isValidPartitionFrom at h
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨hStart, hRest⟩
    have hLe : ∀ p l, KVProve.isValidPartitionFrom p l totalLen = true → p ≤ totalLen := by
      intro p l hl
      induction l generalizing p with
      | nil =>
        unfold KVProve.isValidPartitionFrom at hl
        exact Nat.le_of_eq (beq_iff_eq.mp hl)
      | cons a b ih =>
        unfold KVProve.isValidPartitionFrom at hl
        simp only [Bool.and_eq_true, beq_iff_eq] at hl
        have := ih (p + a.len) hl.2
        omega
    rcases List.mem_cons.mp hmem with rfl | htl
    · have := hLe (pos + sp.len) tl hRest
      omega
    · exact isValidPartitionFrom_mem_le (pos + hd.len) totalLen tl hRest sp htl

private theorem spanMatchesProvedLogits_eq_spanMatchesPolicy
    (s : Settings) (t : Tables) (M : Weights) (kv : KVProve.KVCache)
    (turn : KVProve.Turn) (logits : Matrix) (sp : KVProve.PolicySpan)
    (hExtPos : 0 < turn.externalInput.size)
    (hTokVoc : turn.tokens.all (fun tok => tok < s.vocabulary) = true)
    (hPart : sp.start + sp.len ≤ turn.modelOutput.size)
    (hLogits : ∀ (u : Fin turn.tokens.size) (v : Fin s.vocabulary),
      (logits.entry u.val).entry v.val =
        ((KVProve.runChunk s t M kv turn.tokens).allLogits.entry u.val).entry v.val) :
    KVProve.spanMatchesProvedLogits s.vocabulary logits turn sp =
      KVProve.spanMatchesPolicy s.vocabulary (KVProve.runChunk s t M kv turn.tokens) turn sp := by
  have hPosLt : ∀ j < sp.len, turn.externalInput.size - 1 + (sp.start + j) < turn.tokens.size := by
    intro j hj
    unfold KVProve.Turn.tokens
    simp only [Array.size_append]
    omega
  cases hpol : sp.policy with
  | exact =>
    simp only [KVProve.spanMatchesProvedLogits, KVProve.spanMatchesPolicy, hpol]
    apply KVProve.List.all_congr_mem
    intro j hj
    have hjlt : j < sp.len := List.mem_range.mp hj
    have hpos := hPosLt j hjlt
    have hChoice : (KVProve.runChunk s t M kv turn.tokens).allChoices.entry
        (turn.externalInput.size - 1 + (sp.start + j)) =
        firstArgmax (fun v =>
          ((KVProve.runChunk s t M kv turn.tokens).allLogits.entry
            (turn.externalInput.size - 1 + (sp.start + j))).entry v) s.vocabulary := by
      unfold KVProve.runChunk
      dsimp only
      exact KVProve.Array.entry_map _ _ _ (by simp [streamAbove_firstLayersChunk_size, hpos])
    rw [hChoice]
    congr 1
    exact firstArgmax_congr s.vocabulary _ _ fun v hv => hLogits ⟨_, hpos⟩ ⟨v, hv⟩
  | clippedGap C theta cap =>
    simp only [KVProve.spanMatchesProvedLogits, KVProve.spanMatchesPolicy, hpol]
    have hCosts :
        (List.range sp.len).map (fun j =>
          let k := sp.start + j
          let pos := turn.externalInput.size - 1 + k
          KVProve.tokenCost s.vocabulary (logits.entry pos) (turn.modelOutput.entry k)) =
        (List.range sp.len).map (fun j =>
          let k := sp.start + j
          let pos := turn.externalInput.size - 1 + k
          KVProve.tokenCost s.vocabulary
            ((KVProve.runChunk s t M kv turn.tokens).allLogits.entry pos)
            (turn.modelOutput.entry k)) := by
      refine List.map_congr_left fun j hj => ?_
      dsimp only
      have hjlt : j < sp.len := List.mem_range.mp hj
      have hpos := hPosLt j hjlt
      unfold KVProve.tokenCost KVProve.logitGap
      have hTokLt : turn.modelOutput.entry (sp.start + j) < s.vocabulary := by
        have hOutAll : turn.modelOutput.all (fun tok => tok < s.vocabulary) = true := by
          unfold KVProve.Turn.tokens at hTokVoc
          rw [KVProve.Array.all_append_eq, Bool.and_eq_true] at hTokVoc
          exact hTokVoc.2
        have hkLt : sp.start + j < turn.modelOutput.size := by omega
        have hall := Array.all_eq_true.mp hOutAll (sp.start + j) hkLt
        rw [KVProve.Array.entry_eq_getElem _ _ hkLt]
        exact decide_eq_true_eq.mp hall
      by_cases hV : s.vocabulary = 0
      · omega
      · congr 1
        exact KVProve.maxUpTo_congr _ _ (s.vocabulary - 1) fun v hv => by
          rw [hLogits ⟨_, hpos⟩ ⟨v, by omega⟩, hLogits ⟨_, hpos⟩ ⟨_, hTokLt⟩]
    rw [hCosts]

private theorem readE_intToE_zero :
    onBytesEToGlE (KVProve.intToE 0) = onBytesEToGlE OnBytes.zeroE := by
  rw [readE_intToE]
  simp [onBytesEToGlE, OnBytes.Slice.readE_zero]

private theorem readE_map_intToE_getD (row : IntegerVector) (c : Nat) :
    onBytesEToGlE ((row.map KVProve.intToE).getD c OnBytes.zeroE) =
      onBytesEToGlE (KVProve.intToE (row.entry c)) := by
  by_cases hc : c < row.size
  · have hget : (row.map KVProve.intToE).getD c OnBytes.zeroE = KVProve.intToE (row[c]'hc) := by
      simp [Array.getD, hc]
    rw [hget, KVProve.Array.entry_eq_getElem _ _ hc]
  · have hget : (row.map KVProve.intToE).getD c OnBytes.zeroE = OnBytes.zeroE := by
      simp [Array.getD, hc]
    have h0 : row.entry c = 0 := by unfold Array.entry; simp [Array.getD, hc]
    rw [hget, h0, readE_intToE_zero]

private theorem readE_matrixToE_getD (mat : Matrix) (u c : Nat) :
    onBytesEToGlE (((KVProve.matrixToE mat).getD u #[]).getD c OnBytes.zeroE) =
      onBytesEToGlE (KVProve.intToE ((mat.entry u).entry c)) := by
  by_cases hu : u < mat.size
  · have hu' : u < (KVProve.matrixToE mat).size := by simp [KVProve.matrixToE, hu]
    have hrow : (KVProve.matrixToE mat).getD u #[] = (mat.entry u).map KVProve.intToE := by
      simp [Array.getD, KVProve.matrixToE, hu, KVProve.Array.entry_eq_getElem _ _ hu]
    rw [hrow]
    exact readE_map_intToE_getD (mat.entry u) c
  · have hu' : ¬ (u < (KVProve.matrixToE mat).size) := by simp [KVProve.matrixToE, hu]
    have hrow : (KVProve.matrixToE mat).getD u #[] = #[] := by simp [Array.getD, hu']
    have h0 : mat.entry u = #[] := by
      unfold Array.entry
      rw [Array.getD, dif_neg hu]
      rfl
    have h0c : (#[] : IntegerVector).entry c = 0 := by unfold Array.entry; simp [Array.getD]
    have hnil : (#[] : Array OnBytes.E).getD c OnBytes.zeroE = OnBytes.zeroE := by simp [Array.getD]
    rw [hrow, hnil, h0, h0c, readE_intToE_zero]

private theorem extracted_push_row_eq {blk₁ blk₂ : KVProve.KVBlockCommitment} (h : blk₁ = blk₂)
    (eb : ExtractedKVBlock blk₁) (r c : Nat)
    (hr₁ : r < blk₁.committedRows) (hc₁ : c < KVProve.kvPaddedWidth blk₁.kvWidth)
    (hr₂ : r < blk₂.committedRows) (hc₂ : c < KVProve.kvPaddedWidth blk₂.kvWidth) :
    (h ▸ eb).rows ⟨r, hr₂⟩ ⟨c, hc₂⟩ = eb.rows ⟨r, hr₁⟩ ⟨c, hc₁⟩ := by
  subst h; rfl

/-- **Single-Turn Soundness Reduction (`singleTurnStepSound_of_primitives`):**
    Derives `SingleTurnStepSound` from the Milestone 4 primitive soundness layers and the
    audited preconditions:
    1. Weight-commitment binding (`WeightCommitBound`, via `Bridges.kvProveMerkle_binding`
       and `cmsRA_binding_at`),
    2. Sumcheck soundness (`TurnSumchecksSound`, via `Bridges.kvProveSumcheck_roundSoundness`
       and `Bridges.kvProveSumcheck_exists_badRound`),
    3. LogUp lookup soundness (`TurnLookupsSound`, via `Bridges.kvProveLogUp_soundness`),
    4. Folded past-KV opening soundness (`TurnKVFoldSound`, via `KVFoldSound.kvFold_sound`
       and `Bridges.kvProveMerkle_binding`),
    5. `extracted ↔ kv` cache binding (`ExtractedKVBlocksMatchesCache`),
    6. Field-injectivity range bounds (`TurnProofRangeBounded`, closing mod-`pGold` wraparound),
    7. ROM recording & LogUp size bounds (`TurnOpeningsAndLogUpSpec`),
    8. Per-layer + final RMSNorm + `newKVBind` arithmetic & challenge non-collision soundness
       (`TurnLayersAndNormSound`). -/
theorem singleTurnStepSound_of_primitives
    {EvT : Type} {Ev : Merkle.Events EvT ByteArray}
    (V : Merkle.OraclePair Ev KVLeafPreimage) (romTr : List EvT)
    (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (hWF : wellFormed s t M = true)
    (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat)
    (step : SessionTurnStep)
    (extracted : ExtractedKVBlocks st.kvBlocks)
    (hWeights : WeightCommitBound s wc numQueries M)
    (hSumcheck : TurnSumchecksSound)
    (hLookup : TurnLookupsSound)
    (hKVFold : TurnKVFoldSound V romTr st numQueries extracted)
    (hKVMatch : ExtractedKVBlocksMatchesCache s st.kvBlocks extracted kv)
    (hRange : TurnProofRangeBounded s t M kv step.turn step.proof)
    (hRecOpenings : TurnOpeningsAndLogUpSpec V romTr st step.proof)
    (hTurnArith : TurnLayersAndNormSound s t wc st kv M step.turn step.proof numQueries) :
    SingleTurnStepSound s t wc macKey numQueries M st kv past step := by
  intro hBound stNext hVer
  have hSpec := verifyTurn_accept_spec s t wc st step.turn step.spans step.receipt? macKey
    step.proof numQueries stNext hVer
  rcases hSpec with ⟨hExtPos, hPosLe, hTokVoc, hEmbSz, hLogSz, hStartPos, hTokCnt, hPart,
    hEmbOpen, ⟨tr1, tr2, tr3, tr4, tr5, lastStream, newKVs, hLyrs, hNorm, hHead⟩,
    hPolOk, hTurnsNext, hTotNext, hBlocksNext⟩
  -- 1. Embedding rows match `M.embedding` in `Int` via `WeightCommitBound` + `intToE_injective_of_abs_lt`
  have hEmbEq : ∀ (u : Fin step.turn.tokens.size) (c : Fin s.width),
      (step.proof.embedded.entry u.val).entry c.val =
        (M.embedding.entry (step.turn.tokens.getD u.val 0)).entry c.val := by
    intro u c
    obtain ⟨trE, trE', hOpen⟩ := hEmbOpen u.val u.isLt
    obtain ⟨hRowSz, hRowEq⟩ := hWeights.embeddingRowBound trE trE'
      (step.turn.tokens.getD u.val 0) ((step.proof.embedded.entry u.val).map KVProve.intToE)
      (step.proof.embOpenings.getD u.val default) hOpen
    have hEntryE := hRowEq c
    rw [readE_map_intToE_getD] at hEntryE
    exact intToE_injective_of_abs_lt _ _
      (hRange.embeddedBounded u c).1 (hRange.embeddedBounded u c).2 hEntryE
  -- 2. Layers + Final RMSNorm + newKVCommit soundness
  have hArith := hTurnArith tr1 tr2 tr3 tr4 lastStream newKVs hEmbEq hLyrs hNorm
  dsimp only at hArith
  rcases hArith with ⟨hChunkOk, hNormOutSz, hNormOutEq, ⟨ebNew, hEbNew⟩⟩
  -- 3. Head MatMul binding → exact `Int` logit equality via `WeightCommitBound` + `intToE_injective_of_abs_lt`
  have hLogitsEq : ∀ (u : Fin step.turn.tokens.size) (v : Fin s.vocabulary),
      (step.proof.logits.entry u.val).entry v.val =
        ((KVProve.runChunk s t M kv step.turn.tokens).allLogits.entry u.val).entry v.val := by
    intro u v
    have hHeadBound := hWeights.batchMatMulBound .head 0 s.width s.vocabulary tr4 tr5
      (KVProve.matrixToE step.proof.finalNorm.out) (KVProve.matrixToE step.proof.logits)
      step.proof.headProof hHead M.head rfl
    have huX : u.val < (KVProve.matrixToE step.proof.finalNorm.out).size := by
      simp [KVProve.matrixToE, hNormOutSz, u.isLt]
    have hRowE := hHeadBound ⟨u.val, huX⟩ v
    rw [readE_matrixToE_getD] at hRowE
    have hRHS :
        (∑ r : Fin s.width,
          onBytesEToGlE (((KVProve.matrixToE step.proof.finalNorm.out).getD u.val #[]).getD r.val OnBytes.zeroE) *
          onBytesEToGlE (KVProve.intToE ((M.head.entry r.val).entry v.val))) =
        onBytesEToGlE (KVProve.intToE
          (((KVProve.runChunk s t M kv step.turn.tokens).allLogits.entry u.val).entry v.val)) := by
      have hLogitEntry :
          ((KVProve.runChunk s t M kv step.turn.tokens).allLogits.entry u.val).entry v.val =
            sumOver s.width fun r =>
              ((((streamAbove (step.turn.tokens.map fun tok => M.embedding.entry tok)
                    (KVProve.firstLayersChunk s t M kv
                      (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).1).map
                  fun row => rmsNorm s.finalBits s.finalShift s.finalEps row).entry u.val).out).entry r *
                (M.head.entry r).entry v.val := by
        unfold KVProve.runChunk
        dsimp only
        have hSzNorm : ((streamAbove (step.turn.tokens.map fun tok => M.embedding.entry tok)
            (KVProve.firstLayersChunk s t M kv
              (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).1).map
            fun row => rmsNorm s.finalBits s.finalShift s.finalEps row).size = step.turn.tokens.size := by
          simp [streamAbove_firstLayersChunk_size]
        rw [KVProve.Array.entry_map _ _ u.val (by rw [hSzNorm]; exact u.isLt)]
        unfold product
        rw [KVProve.tabulate_entry _ _ v.val v.isLt, (hNormOutEq u).1]
      rw [hLogitEntry, readE_intToE, sumOver_cast_GlE]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [readE_matrixToE_getD, (hNormOutEq u).2 r, readE_intToE, readE_intToE, Int.cast_mul]
    rw [hRHS] at hRowE
    exact intToE_injective_of_abs_lt _ _
      (hRange.logitsBounded u v).1 (hRange.logitsBounded u v).2 hRowE
  -- 4. Policy acceptance: `turnMatchesPolicy = true`
  have hSpansPol :
      step.spans.toList.all
        (KVProve.spanMatchesPolicy s.vocabulary (KVProve.runChunk s t M kv step.turn.tokens) step.turn) = true := by
    rw [← hPolOk]
    symm
    apply KVProve.List.all_congr_mem
    intro sp hsp
    have hspLe : sp.start + sp.len ≤ step.turn.modelOutput.size :=
      isValidPartitionFrom_mem_le 0 step.turn.modelOutput.size step.spans.toList hPart sp hsp
    exact spanMatchesProvedLogits_eq_spanMatchesPolicy s t M kv step.turn step.proof.logits sp
      hExtPos hTokVoc hspLe hLogitsEq
  have hPastOkNext : (KVProve.runChunk s t M kv step.turn.tokens).nextKV.pastOk = true := by
    unfold KVProve.runChunk KVProve.KVCache.append
    dsimp only
    rw [hBound.2.1, hChunkOk]
    rfl
  have hLenNext : (KVProve.runChunk s t M kv step.turn.tokens).nextKV.len =
      st.totalTokens + step.turn.tokens.size := by
    unfold KVProve.runChunk KVProve.KVCache.append
    dsimp only
    rw [hBound.1]
  have hTurnMatches : KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true := by
    unfold KVProve.turnMatchesPolicy
    dsimp only
    simp only [hWF, hExtPos, hLenNext, hPosLe, hTokVoc, hPastOkNext, hPart, hSpansPol,
      decide_true, Bool.and_self]
  -- 5. Preserve `SessionKVBound` into Turn `k + 1`
  have hTokPos : 0 < step.turn.tokens.size := by
    unfold KVProve.Turn.tokens
    simp only [Array.size_append]
    omega
  have hRunModel := KVProve.runChunk_eq_model s t M past step.turn.tokens kv
    hBound.2.2.1 hTokPos hBound.2.2.2.1
  have hAllVocNext : (past ++ step.turn.tokens).all (fun tok => tok < s.vocabulary) = true := by
    rw [KVProve.Array.all_append_eq, hBound.2.2.2.1, hTokVoc]
    rfl
  have hTurnsEq : stNext.turnsVerified = stNext.kvBlocks.size := by
    rw [hTurnsNext, hBlocksNext, Array.size_push, hBound.2.2.2.2.1]
  -- Extend `ExtractedKVBlocksMatchesCache` with `ebNew` on `st.kvBlocks.push step.proof.newKVCommit`
  have hExtNext : ∃ (extNext : ExtractedKVBlocks stNext.kvBlocks),
      ExtractedKVBlocksMatchesCache s stNext.kvBlocks extNext
        (KVProve.runChunk s t M kv step.turn.tokens).nextKV := by
    let extPush : ExtractedKVBlocks (st.kvBlocks.push step.proof.newKVCommit) := fun b =>
      if hlt : b.val < st.kvBlocks.size then
        have hEqBlk : st.kvBlocks[b.val]'hlt = (st.kvBlocks.push step.proof.newKVCommit)[b] := by
          simp [Array.getElem_push_lt hlt]
        hEqBlk ▸ extracted ⟨b.val, hlt⟩
      else
        have hEqIdx : b.val = st.kvBlocks.size := by
          have hb : b.val < st.kvBlocks.size + 1 := by simpa only [Array.size_push] using b.isLt
          omega
        have hEqBlk : step.proof.newKVCommit = (st.kvBlocks.push step.proof.newKVCommit)[b] := by
          simp [hEqIdx]
        hEqBlk ▸ ebNew
    have hMatchPush : ExtractedKVBlocksMatchesCache s (st.kvBlocks.push step.proof.newKVCommit)
        extPush (KVProve.runChunk s t M kv step.turn.tokens).nextKV := by
      intro b l isVal tok c
      have hLayersSz : kv.layers.size = s.layers := hBound.2.2.1.2.1
      have hOldLen : (kv.layers.entry l.val).keys.size = kv.len ∧
          (kv.layers.entry l.val).values.size = kv.len := by
        have hm := hBound.2.2.1.2.2.1 l.val l.isLt
        have hPastLen : kv.len = past.size := by simpa [IntegerTransformer.trace] using hBound.2.2.1.1
        have hProj : ((IntegerTransformer.trace s t M past).layer.entry l.val).attention.projected.size =
            past.size := by
          have hAll : ∀ (n k : Nat), k < n →
              ((firstLayers s t M (past.map fun tok => M.embedding.entry tok) n).entry k).attention.projected.size =
                past.size := by
            intro n
            induction n with
            | zero => intro k hk; omega
            | succ n ih =>
              intro k hk
              by_cases hkn : k < n
              · rw [KVProve.firstLayers_entry_lt s t M _ n k hkn]
                exact ih k hkn
              · have hkeq : k = n := by omega
                subst hkeq
                unfold firstLayers
                dsimp only
                rw [KVProve.Array.entry_push_eq' _ _ k (KVProve.firstLayers_size s t M _ k)]
                have h1 := KVProve.attention_projected_size s (s.perLayer.entry k) t (M.perLayer.entry k)
                  (streamAbove (past.map fun tok => M.embedding.entry tok)
                    (firstLayers s t M (past.map fun tok => M.embedding.entry tok) k))
                have h2 := KVProve.streamAbove_firstLayers_size s t M
                  (past.map fun tok => M.embedding.entry tok) k
                exact (h1.trans h2).trans (Array.size_map ..)
          exact hAll s.layers l.val l.isLt
        exact ⟨by rw [hm.1, Array.size_map, hProj, hPastLen],
               by rw [hm.2, Array.size_map, hProj, hPastLen]⟩
      have hLyrEntry :
          ((KVProve.runChunk s t M kv step.turn.tokens).nextKV.layers.entry l.val) =
            { keys := (kv.layers.entry l.val).keys ++
                ((KVProve.firstLayersChunk s t M kv
                  (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).2.entry l.val).keys
              values := (kv.layers.entry l.val).values ++
                ((KVProve.firstLayersChunk s t M kv
                  (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).2.entry l.val).values } := by
        unfold KVProve.runChunk KVProve.KVCache.append
        dsimp only
        exact KVProve.tabulate_entry _ _ l.val (by rw [hLayersSz]; exact l.isLt)
      by_cases hlt : b.val < st.kvBlocks.size
      · have hEqBlk : st.kvBlocks[b.val]'hlt = (st.kvBlocks.push step.proof.newKVCommit)[b] := by
          simp [Array.getElem_push_lt hlt]
        have hTokEq := congrArg KVProve.KVBlockCommitment.tokenCount hEqBlk.symm
        have hRowsEq := congrArg KVProve.KVBlockCommitment.committedRows hEqBlk.symm
        have hWidthEq := congrArg KVProve.KVBlockCommitment.kvWidth hEqBlk.symm
        have hStartEq := congrArg KVProve.KVBlockCommitment.startPos hEqBlk.symm
        have hTokOld : tok.val < (st.kvBlocks[b.val]'hlt).tokenCount := by
          have := tok.isLt; omega
        have hPrev := hKVMatch ⟨b.val, hlt⟩ l isVal ⟨tok.val, hTokOld⟩ c
        rcases hPrev with ⟨hStartLt, hRow, hCol, hValEq⟩
        have hIdxEq : KVProve.kvBlockRowIndex (st.kvBlocks.push step.proof.newKVCommit)[b].tokenCount l.val isVal tok.val =
            KVProve.kvBlockRowIndex (st.kvBlocks[b.val]'hlt).tokenCount l.val isVal tok.val :=
          congrArg (fun n => KVProve.kvBlockRowIndex n l.val isVal tok.val) hTokEq
        have hRow' : KVProve.kvBlockRowIndex (st.kvBlocks.push step.proof.newKVCommit)[b].tokenCount l.val isVal tok.val <
            (st.kvBlocks.push step.proof.newKVCommit)[b].committedRows := by
          rw [hIdxEq, hRowsEq]; exact hRow
        have hCol' : c.val < KVProve.kvPaddedWidth (st.kvBlocks.push step.proof.newKVCommit)[b].kvWidth := by
          rw [hWidthEq]; exact hCol
        refine ⟨by rw [hLenNext, hStartEq, ← hBound.1]; exact Nat.lt_of_lt_of_le hStartLt (Nat.le_add_right _ _), hRow', hCol', ?_⟩
        dsimp only
        rw [hLyrEntry, hStartEq]
        have hAppEntry :
            (if isVal then
              (kv.layers.entry l.val).values ++
                ((KVProve.firstLayersChunk s t M kv
                  (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).2.entry l.val).values
             else
              (kv.layers.entry l.val).keys ++
                ((KVProve.firstLayersChunk s t M kv
                  (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).2.entry l.val).keys).entry
              ((st.kvBlocks[b.val]'hlt).startPos + tok.val) =
            (if isVal then (kv.layers.entry l.val).values else (kv.layers.entry l.val).keys).entry
              ((st.kvBlocks[b.val]'hlt).startPos + tok.val) := by
          cases isVal
          · exact KVProve.Array.entry_append_left _ _ _ (by rw [hOldLen.1]; exact hStartLt)
          · exact KVProve.Array.entry_append_left _ _ _ (by rw [hOldLen.2]; exact hStartLt)
        rw [hAppEntry]
        have hExtEq : (extPush b).rows ⟨KVProve.kvBlockRowIndex (st.kvBlocks.push step.proof.newKVCommit)[b].tokenCount l.val isVal tok.val, hRow'⟩ ⟨c.val, hCol'⟩ =
            (extracted ⟨b.val, hlt⟩).rows ⟨KVProve.kvBlockRowIndex (st.kvBlocks[b.val]'hlt).tokenCount l.val isVal tok.val, hRow⟩ ⟨c.val, hCol⟩ := by
          dsimp only [extPush]
          rw [dif_pos hlt]
          have h1 : (hEqBlk ▸ extracted ⟨b.val, hlt⟩).rows
              ⟨KVProve.kvBlockRowIndex (st.kvBlocks.push step.proof.newKVCommit)[b].tokenCount l.val isVal tok.val, hRow'⟩
              ⟨c.val, hCol'⟩ =
            (hEqBlk ▸ extracted ⟨b.val, hlt⟩).rows
              ⟨KVProve.kvBlockRowIndex (st.kvBlocks[b.val]'hlt).tokenCount l.val isVal tok.val, hIdxEq ▸ hRow'⟩
              ⟨c.val, hCol'⟩ := by
            congr 1; exact Fin.ext hIdxEq
          rw [h1]
          exact extracted_push_row_eq hEqBlk (extracted ⟨b.val, hlt⟩) _ c.val hRow hCol (hIdxEq ▸ hRow') hCol'
        simpa only [hExtEq] using hValEq
      · have hEqIdx : b.val = st.kvBlocks.size := by
          have hb : b.val < st.kvBlocks.size + 1 := by simpa only [Array.size_push] using b.isLt
          omega
        have hEqBlk : step.proof.newKVCommit = (st.kvBlocks.push step.proof.newKVCommit)[b] := by
          simp [hEqIdx]
        have hTokEq := congrArg KVProve.KVBlockCommitment.tokenCount hEqBlk.symm
        have hRowsEq := congrArg KVProve.KVBlockCommitment.committedRows hEqBlk.symm
        have hWidthEq := congrArg KVProve.KVBlockCommitment.kvWidth hEqBlk.symm
        have hStartEq : (st.kvBlocks.push step.proof.newKVCommit)[b].startPos = st.totalTokens := by
          rw [congrArg KVProve.KVBlockCommitment.startPos hEqBlk.symm, hStartPos]
        have hTokNew : tok.val < step.proof.newKVCommit.tokenCount := by
          have := tok.isLt; omega
        have hNew := hEbNew l isVal ⟨tok.val, hTokNew⟩ c
        rcases hNew with ⟨hRow, hCol, hValEq⟩
        have hIdxEq : KVProve.kvBlockRowIndex (st.kvBlocks.push step.proof.newKVCommit)[b].tokenCount l.val isVal tok.val =
            KVProve.kvBlockRowIndex step.proof.newKVCommit.tokenCount l.val isVal tok.val :=
          congrArg (fun n => KVProve.kvBlockRowIndex n l.val isVal tok.val) hTokEq
        have hRow' : KVProve.kvBlockRowIndex (st.kvBlocks.push step.proof.newKVCommit)[b].tokenCount l.val isVal tok.val <
            (st.kvBlocks.push step.proof.newKVCommit)[b].committedRows := by
          rw [hIdxEq, hRowsEq]; exact hRow
        have hCol' : c.val < KVProve.kvPaddedWidth (st.kvBlocks.push step.proof.newKVCommit)[b].kvWidth := by
          rw [hWidthEq]; exact hCol
        refine ⟨by rw [hLenNext, hStartEq]; rw [hTokCnt] at hTokNew; omega, hRow', hCol', ?_⟩
        dsimp only
        rw [hLyrEntry, hStartEq]
        have hAppEntry :
            (if isVal then
              (kv.layers.entry l.val).values ++
                ((KVProve.firstLayersChunk s t M kv
                  (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).2.entry l.val).values
             else
              (kv.layers.entry l.val).keys ++
                ((KVProve.firstLayersChunk s t M kv
                  (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).2.entry l.val).keys).entry
              (st.totalTokens + tok.val) =
            (if isVal then
              ((KVProve.firstLayersChunk s t M kv
                (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).2.entry l.val).values
             else
              ((KVProve.firstLayersChunk s t M kv
                (step.turn.tokens.map fun tok => M.embedding.entry tok) s.layers).2.entry l.val).keys).entry tok.val := by
          cases isVal
          · rw [← hBound.1, ← hOldLen.1]; exact KVProve.Array.entry_append_add _ _ _
          · rw [← hBound.1, ← hOldLen.2]; exact KVProve.Array.entry_append_add _ _ _
        rw [hAppEntry]
        have hExtEq : (extPush b).rows ⟨KVProve.kvBlockRowIndex (st.kvBlocks.push step.proof.newKVCommit)[b].tokenCount l.val isVal tok.val, hRow'⟩ ⟨c.val, hCol'⟩ =
            ebNew.rows ⟨KVProve.kvBlockRowIndex step.proof.newKVCommit.tokenCount l.val isVal tok.val, hRow⟩ ⟨c.val, hCol⟩ := by
          dsimp only [extPush]
          rw [dif_neg hlt]
          have h1 : (hEqBlk ▸ ebNew).rows
              ⟨KVProve.kvBlockRowIndex (st.kvBlocks.push step.proof.newKVCommit)[b].tokenCount l.val isVal tok.val, hRow'⟩
              ⟨c.val, hCol'⟩ =
            (hEqBlk ▸ ebNew).rows
              ⟨KVProve.kvBlockRowIndex step.proof.newKVCommit.tokenCount l.val isVal tok.val, hIdxEq ▸ hRow'⟩
              ⟨c.val, hCol'⟩ := by
            congr 1; exact Fin.ext hIdxEq
          rw [h1]
          exact extracted_push_row_eq hEqBlk ebNew _ c.val hRow hCol (hIdxEq ▸ hRow') hCol'
        simpa only [hExtEq] using hValEq
    rw [hBlocksNext]
    exact ⟨extPush, hMatchPush⟩
  exact ⟨hTurnMatches,
    ⟨by rw [hLenNext, hTotNext], hPastOkNext, hRunModel.2.1, hAllVocNext, hTurnsEq, hExtNext⟩⟩

/-- Explicit multi-turn soundness error bound `N * εTurn + εWeight` in `ℝ≥0∞`. -/
noncomputable def multiTurnErrorBound (N : ℕ) (εTurn εWeight : ℝ≥0∞) : ℝ≥0∞ :=
  (N : ℝ≥0∞) * εTurn + εWeight

/-! ## 3. Layer 1 — Multi-Turn Soundness Under Any Generic `SpanPolicy`
    (Mirrors FlashProve's `SoundOfVerifyPolicy.lean`) -/

private theorem verifySessionSteps_sound
    (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights) :
    ∀ (steps : List SessionTurnStep) (st : KVProve.SessionState)
      (kv : KVProve.KVCache) (past : Array Nat),
      SessionKVBound s t M st kv past →
      (verifySessionSteps s t wc macKey numQueries st steps).1 = true →
      (∀ (st' : KVProve.SessionState) (kv' : KVProve.KVCache) (past' : Array Nat)
          (k : Fin steps.length),
          SingleTurnStepSound s t wc macKey numQueries M st' kv' past' steps[k]) →
      KVProve.sessionMatchesPolicyLoop s t M kv (sessionTurnSpecs steps) = true
  | [], _, _, _, _, _, _ => rfl
  | step :: rest, st, kv, past, hBound, hAcc, hSteps => by
    unfold verifySessionSteps at hAcc
    dsimp only at hAcc
    cases hVer : KVProve.verifyTurn s t wc st step.turn step.spans step.receipt? macKey step.proof numQueries with
    | mk ok stNext =>
      rw [hVer] at hAcc
      cases ok with
      | false => simp at hAcc
      | true =>
        simp only [↓reduceIte] at hAcc
        have hStep0 : KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
            SessionKVBound s t M stNext
              (KVProve.runChunk s t M kv step.turn.tokens).nextKV
              (past ++ step.turn.tokens) :=
          hSteps st kv past ⟨0, Nat.zero_lt_succ _⟩ hBound stNext hVer
        rcases hStep0 with ⟨hTurnPol, hBoundNext⟩
        have hRest := verifySessionSteps_sound s t wc macKey numQueries M rest stNext
          (KVProve.runChunk s t M kv step.turn.tokens).nextKV (past ++ step.turn.tokens)
          hBoundNext hAcc (fun st' kv' past' k => hSteps st' kv' past' ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩)
        simp only [sessionTurnSpecs, List.map_cons]
        unfold KVProve.sessionMatchesPolicyLoop
        dsimp only
        change (KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList &&
          KVProve.sessionMatchesPolicyLoop s t M (KVProve.runChunk s t M kv step.turn.tokens).nextKV
            (sessionTurnSpecs rest)) = true
        rw [hTurnPol, hRest]
        rfl

/-- **Deterministic Chain-Composition Lemma (`multiTurnSound_underPolicy_of_goodEvents`):**
    Chaining `SingleTurnStepSound` across Turns `1 .. N` (mirroring
    `VerifiableInference.Desc.Plain.fold_chain_keeps`): if `verifySession` accepts and every
    turn `k < steps.length` satisfies `SingleTurnStepSound`, then the entire session satisfies
    `KVProve.sessionMatchesPolicy s t M (sessionTurnSpecs steps) = true`. -/
theorem multiTurnSound_underPolicy_of_goodEvents
    (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights)
    (steps : List SessionTurnStep)
    (hAccept : (verifySession s t wc macKey numQueries steps).1 = true)
    (hSteps :
      ∀ (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat)
        (k : Fin steps.length),
        SingleTurnStepSound s t wc macKey numQueries M st kv past steps[k]) :
    KVProve.sessionMatchesPolicy s t M (sessionTurnSpecs steps) = true :=
  verifySessionSteps_sound s t wc macKey numQueries M steps
    (KVProve.SessionState.init wc.root) (KVProve.KVCache.empty s.layers) #[]
    (SessionKVBound.init s t M wc.root) hAccept hSteps

private theorem measure_badUnion_le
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

/-- **Layer 1 Main Theorem (`multiTurnSound_underPolicy`):**
    Over any measure space `(Ω, μ)` modeling the ROM / Fiat–Shamir randomness, let `M` be the
    unique extracted model weights anchored to `wc.root` (`C_M`, via `cmsRA_binding_at`).
    If:
    1. `μ BadWeight ≤ εWeight` (weight-commitment binding failure probability),
    2. `∀ k : Fin N, μ (BadTurn k) ≤ εTurn` (per-turn Sumcheck + LogUp + Folded-KV + Merkle
       soundness error), and
    3. Outside `BadWeight ∪ BadTurn k`, Turn `k` satisfies `SingleTurnStepSound` at `M`,
    then the probability that `verifySession` accepts all `N` turns while
    `KVProve.sessionMatchesPolicy s t M (sessionTurnSpecs (steps ω))` fails is at most
    `N * εTurn + εWeight`. -/
theorem multiTurnSound_underPolicy
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries N : Nat)
    (M : Weights) (hWF : wellFormed s t M = true)
    (steps : Ω → List SessionTurnStep)
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat),
        SingleTurnStepSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt))) :
    μ { ω : Ω |
        (verifySession s t wc macKey numQueries (steps ω)).1 = true ∧
        KVProve.sessionMatchesPolicy s t M (sessionTurnSpecs (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (verifySession s t wc macKey numQueries (steps ω)).1 = true ∧
          KVProve.sessionMatchesPolicy s t M (sessionTurnSpecs (steps ω)) ≠ true } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨hAcc, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hOk := multiTurnSound_underPolicy_of_goodEvents s t wc macKey numQueries M (steps ω) hAcc
      (fun st kv past k => by
        let kN : Fin N := ⟨k.val, by rw [← hLen ω]; exact k.isLt⟩
        exact hSound ω hNotW kN (hNotT kN) st kv past)
    exact hFail hOk
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

/-! ## 4. Layer 2 — Exact & Span-Adaptive Corollaries
    (Mirrors FlashProve's `SoundOfVerifyAt.lean`) -/

private theorem sessionMatchesPolicyLoop_allExact_eq
    (s : Settings) (t : Tables) (M : Weights) :
    ∀ (steps : List SessionTurnStep) (kv : KVProve.KVCache),
      (∀ step ∈ steps,
        KVProve.isValidPartition step.spans.toList step.turn.modelOutput.size = true ∧
        ∀ sp ∈ step.spans.toList, sp.policy = .exact) →
      KVProve.sessionMatchesPolicyLoop s t M kv (sessionTurnSpecs steps) =
        KVProve.sessionMatchesExactLoop s t M kv (sessionTurns steps)
  | [], _, _ => rfl
  | step :: rest, kv, hAll => by
    have h0 := hAll step (List.mem_cons_self ..)
    have hRest := sessionMatchesPolicyLoop_allExact_eq s t M rest
      (KVProve.runChunk s t M kv step.turn.tokens).nextKV
      (fun st hst => hAll st (List.mem_cons_of_mem _ hst))
    simp only [sessionTurnSpecs, sessionTurns, List.map_cons]
    unfold KVProve.sessionMatchesPolicyLoop KVProve.sessionMatchesExactLoop
    dsimp only
    change (KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList &&
      KVProve.sessionMatchesPolicyLoop s t M (KVProve.runChunk s t M kv step.turn.tokens).nextKV
        (sessionTurnSpecs rest)) =
      (KVProve.turnMatchesExact s t M kv step.turn &&
      KVProve.sessionMatchesExactLoop s t M (KVProve.runChunk s t M kv step.turn.tokens).nextKV
        (sessionTurns rest))
    rw [KVProve.turnMatchesPolicy_exact_iff s t M kv step.turn step.spans.toList h0.1 h0.2, hRest]

/-- Policy-to-Exact Bridge: whenever every turn's `spans` validly partitions `modelOutput`
    using only `SpanPolicy.exact`, `KVProve.sessionMatchesPolicy` equals Milestone 1's
    full-prefix `KVProve.fullSessionMatchesExact` (combining `KVProve.turnMatchesPolicy_exact_iff`
    and `KVProve.sessionMatchesExact_eq_full`). -/
theorem sessionMatchesPolicy_allExact_eq_full
    (s : Settings) (t : Tables) (M : Weights) (steps : List SessionTurnStep)
    (hAllExact : ∀ step ∈ steps,
      KVProve.isValidPartition step.spans.toList step.turn.modelOutput.size = true ∧
      ∀ sp ∈ step.spans.toList, sp.policy = .exact) :
    KVProve.sessionMatchesPolicy s t M (sessionTurnSpecs steps) =
      KVProve.fullSessionMatchesExact s t M (sessionTurns steps) := by
  unfold KVProve.sessionMatchesPolicy
  rw [sessionMatchesPolicyLoop_allExact_eq s t M steps (KVProve.KVCache.empty s.layers) hAllExact]
  exact KVProve.sessionMatchesExact_eq_full s t M (sessionTurns steps)

/-- Complement to Milestone 1's `runChunk_eq_model`: `runChunk`'s `allLogits` is the exact
    suffix of `(IntegerTransformer.trace s t M (past ++ newTokens)).logits`. -/
theorem runChunk_allLogits_eq
    (s : Settings) (t : Tables) (M : Weights)
    (past newTokens : Array Nat) (kv : KVProve.KVCache)
    (hMatch : KVProve.KVCache.matchesTrace s (IntegerTransformer.trace s t M past) kv) :
    (IntegerTransformer.trace s t M (past ++ newTokens)).logits =
      (IntegerTransformer.trace s t M past).logits ++
        (KVProve.runChunk s t M kv newTokens).allLogits := by
  have hLayers := KVProve.firstLayersChunk_eq s t M past kv
    (newTokens.map fun token => M.embedding.entry token) s.layers (Nat.le_refl _) hMatch
  rcases hLayers with ⟨_, _, hStream, _⟩
  simp only [IntegerTransformer.trace, KVProve.runChunk]
  rw [Array.map_append, hStream, Array.map_append, Array.map_append]

/-- Full-prefix span-adaptive guarantee across a multi-turn session: for every turn `k < N`
    with flattened prefix `past_k` and full-prefix trace `tr_k` from token `0`:
    - Every critical (`SpanPolicy.exact`) span matches `IntegerTransformer.model` bit-for-bit
      on every output token in the span.
    - Every prose (`SpanPolicy.clippedGap C theta cap`) span satisfies FlashProve's
      `fullSpanMatchesPolicy` on `tr_k`. -/
def SessionSatisfiesFullSpans (s : Settings) (t : Tables) (M : Weights)
    (steps : List SessionTurnStep) : Prop :=
  ∀ (k : Fin steps.length),
    let step := steps[k]
    let past := flattenSessionPrefix steps k.val
    let tr := IntegerTransformer.trace s t M (past ++ step.turn.tokens)
    IntegerTransformer.allConditionsHold s tr = true ∧
    ∀ sp ∈ step.spans.toList,
      match sp.policy with
      | .exact =>
        ∀ j : Fin sp.len,
          tr.choices.entry (past.size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
            step.turn.modelOutput.entry (sp.start + j.val)
      | .clippedGap _ _ _ =>
        KVProve.fullSpanMatchesPolicy s.vocabulary tr past.size step.turn sp = true

/-- **Layer 2 Corollary A (`multiTurnSound_exact`):**
    Under an all-`exact` policy across Turns `1 .. N`, except with probability at most
    `N * εTurn + εWeight`, every accepted multi-turn session satisfies
    `KVProve.fullSessionMatchesExact s t M (sessionTurns (steps ω)) = true` — i.e., matches
    `IntegerTransformer.model` bit-for-bit on the flattened prefix from token `0`. -/
theorem multiTurnSound_exact
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries N : Nat)
    (M : Weights) (hWF : wellFormed s t M = true)
    (steps : Ω → List SessionTurnStep)
    (hLen : ∀ ω, (steps ω).length = N)
    (hAllExact : ∀ ω, ∀ step ∈ steps ω,
      KVProve.isValidPartition step.spans.toList step.turn.modelOutput.size = true ∧
      ∀ sp ∈ step.spans.toList, sp.policy = .exact)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat),
        SingleTurnStepSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt))) :
    μ { ω : Ω |
        (verifySession s t wc macKey numQueries (steps ω)).1 = true ∧
        KVProve.fullSessionMatchesExact s t M (sessionTurns (steps ω)) ≠ true } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hEqSet :
      { ω : Ω |
          (verifySession s t wc macKey numQueries (steps ω)).1 = true ∧
          KVProve.fullSessionMatchesExact s t M (sessionTurns (steps ω)) ≠ true } =
      { ω : Ω |
          (verifySession s t wc macKey numQueries (steps ω)).1 = true ∧
          KVProve.sessionMatchesPolicy s t M (sessionTurnSpecs (steps ω)) ≠ true } := by
    ext ω
    simp only [Set.mem_setOf_eq, sessionMatchesPolicy_allExact_eq_full s t M (steps ω) (hAllExact ω)]
  rw [hEqSet]
  exact multiTurnSound_underPolicy μ s t wc macKey numQueries N M hWF steps hLen
    εTurn εWeight BadWeight BadTurn hWeight hTurn hSound

private theorem foldl_append_tokens_shift (acc : Array Nat) (xs : List SessionTurnStep) :
    xs.foldl (fun a step => a ++ step.turn.tokens) acc =
      acc ++ xs.foldl (fun a step => a ++ step.turn.tokens) #[] := by
  induction xs generalizing acc with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons, Array.empty_append]
    rw [ih (acc ++ hd.turn.tokens), ih hd.turn.tokens, Array.append_assoc]

private theorem flattenSessionPrefix_cons_succ (hd : SessionTurnStep) (tl : List SessionTurnStep) (k : Nat) :
    flattenSessionPrefix (hd :: tl) (k + 1) =
      hd.turn.tokens ++ flattenSessionPrefix tl k := by
  unfold flattenSessionPrefix
  simp only [List.take_succ_cons, List.foldl_cons, Array.empty_append]
  exact foldl_append_tokens_shift hd.turn.tokens (tl.take k)

private theorem fullSpans_of_verifySessionSteps
    (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries : Nat) (M : Weights) :
    ∀ (steps : List SessionTurnStep) (st : KVProve.SessionState)
      (kv : KVProve.KVCache) (past : Array Nat),
      SessionKVBound s t M st kv past →
      (verifySessionSteps s t wc macKey numQueries st steps).1 = true →
      (∀ (st' : KVProve.SessionState) (kv' : KVProve.KVCache) (past' : Array Nat)
          (k : Fin steps.length),
          SingleTurnStepSound s t wc macKey numQueries M st' kv' past' steps[k]) →
      ∀ (k : Fin steps.length),
        let step := steps[k]
        let pfx := past ++ flattenSessionPrefix steps k.val
        let tr := IntegerTransformer.trace s t M (pfx ++ step.turn.tokens)
        IntegerTransformer.allConditionsHold s tr = true ∧
        ∀ sp ∈ step.spans.toList,
          match sp.policy with
          | .exact =>
            ∀ j : Fin sp.len,
              tr.choices.entry (pfx.size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
                step.turn.modelOutput.entry (sp.start + j.val)
          | .clippedGap _ _ _ =>
            KVProve.fullSpanMatchesPolicy s.vocabulary tr pfx.size step.turn sp = true
  | [], _, _, _, _, _, _, k => Fin.elim0 k
  | step :: rest, st, kv, past, hBound, hAcc, hSteps, k => by
    unfold verifySessionSteps at hAcc
    dsimp only at hAcc
    cases hVer : KVProve.verifyTurn s t wc st step.turn step.spans step.receipt? macKey step.proof numQueries with
    | mk ok stNext =>
      rw [hVer] at hAcc
      cases ok with
      | false => simp at hAcc
      | true =>
        simp only [↓reduceIte] at hAcc
        have hStep0 : KVProve.turnMatchesPolicy s t M kv step.turn step.spans.toList = true ∧
            SessionKVBound s t M stNext
              (KVProve.runChunk s t M kv step.turn.tokens).nextKV
              (past ++ step.turn.tokens) :=
          hSteps st kv past ⟨0, Nat.zero_lt_succ _⟩ hBound stNext hVer
        rcases hStep0 with ⟨hTurnPol, hBoundNext⟩
        cases k using Fin.cases with
        | zero =>
          have hpfx : past ++ flattenSessionPrefix (step :: rest) 0 = past := by
            simp [flattenSessionPrefix]
          change IntegerTransformer.allConditionsHold s
              (IntegerTransformer.trace s t M ((past ++ flattenSessionPrefix (step :: rest) 0) ++ step.turn.tokens)) = true ∧
            ∀ sp ∈ step.spans.toList,
              match sp.policy with
              | .exact =>
                ∀ j : Fin sp.len,
                  (IntegerTransformer.trace s t M ((past ++ flattenSessionPrefix (step :: rest) 0) ++ step.turn.tokens)).choices.entry
                    ((past ++ flattenSessionPrefix (step :: rest) 0).size + step.turn.externalInput.size - 1 + (sp.start + j.val)) =
                    step.turn.modelOutput.entry (sp.start + j.val)
              | .clippedGap _ _ _ =>
                KVProve.fullSpanMatchesPolicy s.vocabulary
                  (IntegerTransformer.trace s t M ((past ++ flattenSessionPrefix (step :: rest) 0) ++ step.turn.tokens))
                  (past ++ flattenSessionPrefix (step :: rest) 0).size step.turn sp = true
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
          | clippedGap C theta cap =>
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
          have hIH := fullSpans_of_verifySessionSteps s t wc macKey numQueries M rest stNext
            (KVProve.runChunk s t M kv step.turn.tokens).nextKV (past ++ step.turn.tokens)
            hBoundNext hAcc
            (fun st' kv' past' m => hSteps st' kv' past' ⟨m.val + 1, Nat.succ_lt_succ m.isLt⟩)
            k'
          have hpfx : past ++ flattenSessionPrefix (step :: rest) (k'.val + 1) =
              (past ++ step.turn.tokens) ++ flattenSessionPrefix rest k'.val := by
            rw [flattenSessionPrefix_cons_succ, Array.append_assoc]
          simpa only [Fin.val_succ, hpfx, List.getElem_cons_succ] using hIH

/-- **Layer 2 Corollary B (`multiTurnSound_spanAdaptive`):**
    Under any mixed span-adaptive policy (e.g., `SpanPolicy.exact` on critical `<tool_call>`
    spans and `SpanPolicy.clippedGap C theta cap` on prose spans), except with probability
    at most `N * εTurn + εWeight`, every accepted multi-turn session satisfies
    `SessionSatisfiesFullSpans s t M (steps ω)`: every critical span matches
    `IntegerTransformer.model` bit-for-bit on the full-prefix trace from token `0`, while
    every prose span satisfies `clippedGap` (`fullSpanMatchesPolicy`). -/
theorem multiTurnSound_spanAdaptive
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (s : Settings) (t : Tables) (wc : KVProve.WeightCommitment)
    (macKey : ByteArray) (numQueries N : Nat)
    (M : Weights) (hWF : wellFormed s t M = true)
    (steps : Ω → List SessionTurnStep)
    (hLen : ∀ ω, (steps ω).length = N)
    (εTurn εWeight : ℝ≥0∞)
    (BadWeight : Set Ω) (BadTurn : Fin N → Set Ω)
    (hWeight : μ BadWeight ≤ εWeight)
    (hTurn : ∀ k : Fin N, μ (BadTurn k) ≤ εTurn)
    (hSound : ∀ ω, ω ∉ BadWeight → ∀ (k : Fin N), ω ∉ BadTurn k →
      ∀ (st : KVProve.SessionState) (kv : KVProve.KVCache) (past : Array Nat),
        SingleTurnStepSound s t wc macKey numQueries M st kv past
          ((steps ω)[k.val]'(by rw [hLen ω]; exact k.isLt))) :
    μ { ω : Ω |
        (verifySession s t wc macKey numQueries (steps ω)).1 = true ∧
        ¬ SessionSatisfiesFullSpans s t M (steps ω) } ≤
      multiTurnErrorBound N εTurn εWeight := by
  have hSub :
      { ω : Ω |
          (verifySession s t wc macKey numQueries (steps ω)).1 = true ∧
          ¬ SessionSatisfiesFullSpans s t M (steps ω) } ⊆
      BadWeight ∪ ⋃ k : Fin N, BadTurn k := by
    intro ω ⟨hAcc, hFail⟩
    by_contra hNotBad
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists] at hNotBad
    rcases hNotBad with ⟨hNotW, hNotT⟩
    have hFull : SessionSatisfiesFullSpans s t M (steps ω) := by
      intro k
      have hRes := fullSpans_of_verifySessionSteps s t wc macKey numQueries M (steps ω)
        (KVProve.SessionState.init wc.root) (KVProve.KVCache.empty s.layers) #[]
        (SessionKVBound.init s t M wc.root) hAcc
        (fun st kv past m => by
          let mN : Fin N := ⟨m.val, by rw [← hLen ω]; exact m.isLt⟩
          exact hSound ω hNotW mN (hNotT mN) st kv past)
        k
      simpa only [Array.empty_append] using hRes
    exact hFail hFull
  exact le_trans (MeasureTheory.measure_mono hSub)
    (measure_badUnion_le μ εTurn εWeight BadWeight BadTurn hWeight hTurn)

end KVProve.Soundness
