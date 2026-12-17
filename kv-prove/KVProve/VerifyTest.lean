import KVProve

/-!
# Milestone 3b End-to-End Zero-Trust Prover & Verifier Test Suite (`kv-verify-test`)

Tests the complete zero-trust multi-turn protocol on a tiny synthetic Dense GQA model
(`L = 2, d = 8, H = 2, Gk = 1, dh = 4, hidden = 16, V = 16`):

1. **Honest Session (a):** 3-turn all-`exact` policy — verifies `accept = true` on every turn
   using `verifyTurn` (zero weights, zero raw KV cache, zero trace), prints wall-clock runtime
   and `ExactCounters` vs. `CostModel`.
2. **Honest Session (b):** 3-turn mixed `clippedGap` + `exact` span-adaptive policy with signed
   BLAKE2b `InputReceipt` — verifies `accept = true` on every turn.
3. **Full 7-Vector Adversarial Rejection Suite (ALL 7 MUST return `accept = false` and leave
   `SessionState` unchanged):**
   1. Forged output token inside an `exact` (`cap = 0`) span.
   2. Tampered model weight (prover runs with modified `W'` against honest `C_M`).
   3. Tampered FFN / RMSNorm intermediate activation inside a layer.
   4. Tampered past KV entry in Turn 1 (caught on Turn 3 by folded KV opening).
   5. Swapped KV block root in `SessionState`.
   6. Corrupted Sumcheck round polynomial coefficient.
   7. Invalid `InputReceipt` MAC / mismatched payload.
-/

open IntegerTransformer
open OnBytes
open KVProve

#print axioms KVProve.logup_complete
#print axioms KVProve.sumcheck_complete
#print axioms KVProve.merkle_verifyPath_complete
#print axioms KVProve.merkle_verifyMultiProof_complete
#print axioms KVProve.compactKVState_blocks_eq_popcount
#print axioms KVProve.compactKVState_blocks_le_log2
#print axioms KVProve.fLeafFoldedKVOpening_bytes_le_m31Spec
#print axioms KVProve.fLeafFoldedKVOpening_bytes_strict_lt_m3b
#print axioms KVProve.commitFLeafKVBlock_rows_eq
#print axioms KVProve.m3bBaseline_activePastKVBlocks_eq_pastBlocks
#print axioms KVProve.m3bBaseline_merkleHashes_mono_in_pastBlocks
#print axioms KVProve.m3bBaseline_pastKVOpeningBytes_mono_in_pastBlocks
#print axioms KVProve.prodUncompacted_kvOpeningBytes_mono_in_t
#print axioms KVProve.zkrs_verifyOpening_complete
#print axioms KVProve.traceCommit_verifyOpening_complete
#print axioms KVProve.maskedSumcheckCore_complete
#print axioms KVProve.maskedSumcheck_complete
#print axioms KVProve.proveTurnM32_refusedHandsOutNoProof
#print axioms KVProve.proveTurnM32_refused_when_budget_exhausted
#print axioms KVProve.verifyTurnM32_rejects_refusedEmpty
#print axioms KVProve.verifyTurnM32_rejects_exhausted_budget
#print axioms KVProve.proveTurnM32_zero_clear_activations
#print axioms KVProve.commitTrace_hides_queries
#print axioms KVProve.commitTrace_blowup_four
#print axioms KVProve.commitTrace_soundness_distance_ge_two
#print axioms KVProve.commitZKRSKVBlock_hides_session
#print axioms KVProve.commitZKRSKVBlock_soundness_distance_ge_two
-- Milestone 4.6 Extrinsic Cost, Roofline & Asymptotics Axioms
#print axioms KVProve.proveTurnM46_refusedHandsOutNoProof
#print axioms KVProve.proveTurnM46_zero_clear_activations
#print axioms KVProve.proveTurnM46_refused_when_budget_exhausted
#print axioms KVProve.verifyTurnM46_rejects_refusedEmpty
#print axioms KVProve.verifyTurnM46_rejects_exhausted_budget
#print axioms KVProve.exec_m46_sumcheckRounds_strict_lt_m32
#print axioms KVProve.exec_m46_traceOpenings_strict_lt_m32
#print axioms KVProve.exec_m46_proofBytes_le_costModel_lt_m32
#print axioms KVProve.prod_m46_turnProofBytes_strict_lt_m32
#print axioms KVProve.roofline_m46_strict_lt_m32_8xH100_B24
#print axioms KVProve.roofline_m46_strict_lt_m32_8B
#print axioms KVProve.roofline_m46_strict_lt_m32_70B
#print axioms KVProve.roofline_m46_nvlinkBarriers_div_L
#print axioms KVProve.m46_sumcheckRounds_asymptotic_depth_L
#print axioms KVProve.m46_nvlinkBarriers_asymptotic_depth_L
#print axioms KVProve.m46_batchedTracePCS_depth_asymptotic
#print axioms KVProve.exec_proveTurnM46_asymptotic_composition
-- Milestone 4.7a Extrinsic Cost, Roofline & Unbounded-Horizon Asymptotics Axioms
#print axioms KVProve.proveTurnM47a_refusedHandsOutNoProof
#print axioms KVProve.proveTurnM47a_zero_clear_activations
#print axioms KVProve.verifyTurnM47a_rejects_refusedEmpty
#print axioms KVProve.proveTurnM47a_refused_when_leafBudget_exhausted
#print axioms KVProve.verifyTurnM47a_rejects_exhausted_budget
#print axioms KVProve.exec_m47a_maskBudget_never_exhausted
#print axioms KVProve.exec_m47a_maskRatio_const_unbounded
#print axioms KVProve.exec_m47a_totalMaskSymbols_strict_lt_static
#print axioms KVProve.roofline_m47a_strict_lt_static_N512_8B
#print axioms KVProve.roofline_m47a_strict_lt_static_N512_70B
#print axioms KVProve.roofline_m47a_strict_lt_static_N512_400B_B24
#print axioms KVProve.m47a_static_kvMask_quadratic
#print axioms KVProve.m47a_reblinded_kvMask_nlogn
#print axioms KVProve.m47a_reblinded_maskRatio_O1
#print axioms KVProve.exec_proveTurnM47a_asymptotic_composition

-- Milestone 4.7b Extrinsic Cost, Roofline & Asymptotics Axioms
#print axioms KVProve.proveTurnM47b_refusedHandsOutNoProof
#print axioms KVProve.proveTurnM47b_zero_clear_activations
#print axioms KVProve.proveTurnM47b_refused_when_budget_exhausted
#print axioms KVProve.verifyTurnM47b_rejects_refusedEmpty
#print axioms KVProve.verifyTurnM47b_rejects_exhausted_budget
#print axioms KVProve.packLayerTraceVirtualM47b_rows_strict_lt
#print axioms KVProve.exec_m47b_traceRows_strict_lt_m46
#print axioms KVProve.exec_m47b_traceElems_strict_lt_m46
#print axioms KVProve.prod_m47b_traceElems_strict_lt_m46
#print axioms KVProve.roofline_m47b_strict_lt_m46_8xH100_B24
#print axioms KVProve.roofline_m47b_strict_lt_m46_8B
#print axioms KVProve.roofline_m47b_strict_lt_m46_70B
#print axioms KVProve.m47b_classification_is_constantFactor
#print axioms KVProve.m47b_traceElems_constant_factor_strict_lt
#print axioms KVProve.exec_proveTurnM47b_constant_factor_composition

-- Milestone 4.8 Extrinsic Cost, Roofline & Asymptotics Axioms
#print axioms KVProve.proveTurnM48_refusedHandsOutNoProof
#print axioms KVProve.proveTurnM48_zero_clear_activations
#print axioms KVProve.proveTurnM48_refused_when_budget_exhausted
#print axioms KVProve.verifyTurnM48_rejects_refusedEmpty
#print axioms KVProve.verifyTurnM48_rejects_exhausted_budget
#print axioms KVProve.exec_m48_kvOpenings_strict_lt_m47b
#print axioms KVProve.exec_m48_logupTables_strict_lt_m47b
#print axioms KVProve.exec_m48_traceRows_strict_lt_m47b
#print axioms KVProve.prod_m48_traceElems_strict_lt_m47b
#print axioms KVProve.prod_m48_kvOpenBytes_strict_lt_m47b
#print axioms KVProve.prod_m48_turnProofBytes_strict_lt_m47b
#print axioms KVProve.roofline_m48_strict_lt_m47b_8xH100_B24
#print axioms KVProve.roofline_m48_strict_lt_m47b_8B
#print axioms KVProve.roofline_m48_strict_lt_m47b_70B
#print axioms KVProve.m48_kvOpen_depth_asymptotic
#print axioms KVProve.m48_globalLogUp_depth_asymptotic
#print axioms KVProve.m48_singleLimb_constantFactor_strict_lt
#print axioms KVProve.exec_proveTurnM48_asymptotic_composition

namespace KVProveVerifyTest

/-! ## 1. Synthetic Dense GQA Model Fixture (`L=2, d=8, H=2, Gk=1, dh=4, hidden=16, V=16`) -/

def mkMatrix (rows cols seed : Nat) : Matrix :=
  tabulate rows fun r =>
    tabulate cols fun c =>
      Int.ofNat ((r * 7 + c * 11 + seed * 5 + 3) % 13) - 6

def mkGatedWeights (d h seed : Nat) : GatedWeights :=
  { gate := mkMatrix d h (seed + 1)
    up := mkMatrix d h (seed + 2)
    down := mkMatrix h d (seed + 3) }

def mkLayerSettings (rotary : Bool) : LayerSettings :=
  { attentionBits := 16, attentionShift := 8, attentionEps := 1
    queryShift := 6, keyShift := 6, valueShift := 4, rotary := rotary
    softmaxShift := 4, outputShift := 4
    feedForwardBits := 16, feedForwardShift := 8, feedForwardEps := 1
    gateShift := 4, upShift := 4, downShift := 6
    routerShift := 4, routedGateShift := 4, routedUpShift := 4 }

def mkSettings : Settings :=
  { positions := 16, layers := 2, width := 8, queryHeads := 2, keyValueHeads := 1
    headDim := 4, hidden := 16, expertHidden := 8, experts := 0
    vocabulary := 16, rotaryScale := 6, finalEps := 1, finalBits := 16, finalShift := 8
    perLayer := #[mkLayerSettings true, mkLayerSettings false] }

def mkTables (positions headDim : Nat) : Tables :=
  let half := headDim / 2
  let cosine := tabulate positions fun t =>
    tabulate half fun i => 64 - Int.ofNat (((t + 1) * (i + 1)) % 17)
  let sine := tabulate positions fun t =>
    tabulate half fun i => Int.ofNat (((t * 3 + i * 5) % 23)) - 11
  let exponential : IntegerVector :=
    #[4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
  let silu : KeyedTable :=
    { lowestKey := -32768
      entries := tabulate 65536 fun idx =>
        let k : Int := Int.ofNat idx - 32768
        if k ≤ 0 then 0 else min (k / 64) 64 }
  let sigmoid : KeyedTable :=
    { lowestKey := -16384
      entries := tabulate 32768 fun idx =>
        let k : Int := Int.ofNat idx - 16384
        clamp (32768 + k) 65535 }
  { cosine, sine, exponential, silu, sigmoid }

def mkLayerWeights (s : Settings) (seed : Nat) : LayerWeights :=
  { query := mkMatrix s.width s.queryWidth (seed + 10)
    key := mkMatrix s.width s.keyValueWidth (seed + 20)
    value := mkMatrix s.width s.keyValueWidth (seed + 30)
    output := mkMatrix s.queryWidth s.width (seed + 40)
    shared := mkGatedWeights s.width s.hidden (seed + 50)
    router := #[]
    routed := #[] }

def mkWeights (s : Settings) : Weights :=
  { embedding := mkMatrix s.vocabulary s.width 1
    perLayer := tabulate s.layers fun l => mkLayerWeights s (100 * (l + 1))
    head := mkMatrix s.width s.vocabulary 999 }

/-- Autoregressively generate `numOut` greedy output tokens following `extInput` from `kv`. -/
def generateGreedyTurn (s : Settings) (t : Tables) (w : Weights) (kv : KVCache)
    (extInput : Array Nat) (numOut : Nat) : Option (Turn × KVCache) := Id.run do
  let mut curKV := kv
  let res0 := runChunk s t w curKV extInput
  let mut nextTok? := res0.nextToken?
  curKV := res0.nextKV
  let mut out : Array Nat := #[]
  for _ in List.range numOut do
    match nextTok? with
    | none => return none
    | some tok =>
      out := out.push tok
      let res := runChunk s t w curKV #[tok]
      nextTok? := res.nextToken?
      curKV := res.nextKV
  return some ({ externalInput := extInput, modelOutput := out }, curKV)

/-- Format first 8 bytes of a 32-byte digest as hex. -/
def digestShortHex (d : ByteArray) : String :=
  let hexDigit (n : Nat) : Char :=
    if n < 10 then Char.ofNat (48 + n) else Char.ofNat (87 + n)
  let n := min 8 d.size
  (List.range n).foldl (fun acc i =>
    let b := (d.get! i).toNat
    acc.push (hexDigit (b / 16)) |>.push (hexDigit (b % 16))) ""

/-- Perturb a single weight entry `w.perLayer[0].shared.gate[0][0]` by `+1`. -/
def tamperWeightMatrix (w : Weights) : Weights :=
  let lw0 := w.perLayer[0]!
  let gate0 := lw0.shared.gate
  let row0 := gate0[0]!
  let badRow0 := row0.set! 0 (row0[0]! + 1)
  let badGate := gate0.set! 0 badRow0
  let badShared := { lw0.shared with gate := badGate }
  let badLw0 := { lw0 with shared := badShared }
  { w with perLayer := w.perLayer.set! 0 badLw0 }

/-! ## 2. Main Test Runner -/

def runVerifyTests : IO UInt32 := do
  IO.println "================================================================================"
  IO.println "MILESTONE 3b: FULL-MODEL ZERO-TRUST PROVER & LIVE LEAN VERIFIER TEST SUITE"
  IO.println "================================================================================"

  let s := mkSettings
  let tables := mkTables 16 4
  let weights := mkWeights s
  if !wellFormed s tables weights then
    IO.println "FAIL: dense GQA fixture is not wellFormed"
    return 1

  -- Offline phase: commit all 16 model weight matrices into a single 32-byte Merkle root C_M
  let tCommitStart ← IO.monoMsNow
  let (wc, pw) := commitWeights s weights
  let tCommitEnd ← IO.monoMsNow
  IO.println s!"\n[0] Offline Weight Commitment (C_M)"
  IO.println s!"    matrices={wc.matrixCount}, C_M={digestShortHex wc.root}.., commitTime={tCommitEnd - tCommitStart} ms"

  let macKey : ByteArray := blake2bHash "KVProve/TestKey" "tool-mac-secret-key-m3b".toUTF8
  let extInputs : Array (Array Nat) := #[#[1, 2], #[3, 4], #[5, 6]]

  -- Pre-generate 3 honest greedy turns (2 external + 2 output = 4 tokens/turn, total 12 ≤ 16)
  let mut genKV := KVCache.empty s.layers
  let mut honestTurns : Array Turn := #[]
  for idx in List.range extInputs.size do
    match generateGreedyTurn s tables weights genKV extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: generateGreedyTurn failed on turn {idx + 1}"
      return 1
    | some (turn, nextKV) =>
      honestTurns := honestTurns.push turn
      genKV := nextKV

  -- ============================================================================
  -- [1] Honest End-to-End 3-Turn Session (a): All-Exact Policy
  -- ============================================================================
  IO.println "\n[1] Honest 3-Turn Zero-Trust Session (a): All-Exact Policy (cap = 0)"
  let mut psA := ProverState.init s wc
  let mut stA := SessionState.init wc.root
  let mut totalProveMsA : Nat := 0
  let mut totalVerifyMsA : Nat := 0
  let mut totalRoundsA : Nat := 0
  let mut totalHashesA : Nat := 0
  let mut totalLogupsA : Nat := 0
  let mut totalBytesA : Nat := 0

  -- Save Turn 3 artifacts for the 7-vector adversarial suite
  let mut psBeforeT3 : ProverState := psA
  let mut stBeforeT3 : SessionState := stA
  let mut proofT3 : TurnProof := default
  let mut turnT3 : Turn := default
  let mut spansT3 : Array PolicySpan := #[]
  let mut rcptT3 : InputReceipt := default

  for t in List.range honestTurns.size do
    let turn := honestTurns[t]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let t0 ← IO.monoMsNow
    match proveTurn s tables weights pw psA turn spans none macKey with
    | none =>
      IO.println s!"  Turn {t + 1}: proveTurn returned none (FAIL)"
      return 1
    | some (proof, psNext, ctrs) =>
      let t1 ← IO.monoMsNow
      let (ok, stNext) := verifyTurn s tables wc stA turn spans none macKey proof
      let t2 ← IO.monoMsNow
      if !ok then
        IO.println s!"  Turn {t + 1}: verifyTurn REJECTED honest proof (FAIL)"
        return 1
      let pMs := t1 - t0
      let vMs := t2 - t1
      totalProveMsA := totalProveMsA + pMs
      totalVerifyMsA := totalVerifyMsA + vMs
      totalRoundsA := totalRoundsA + ctrs.sumcheckRounds
      totalHashesA := totalHashesA + ctrs.merkleHashes
      totalLogupsA := totalLogupsA + ctrs.logupEntries
      totalBytesA := totalBytesA + ctrs.proofBytes
      let activeSizes := measureActiveTableSizes proof
      let pred := m3bBaselineTurnCost s stA.kvBlocks.size turn.tokens.size
        tables.exponential.size 4 16 activeSizes ProverConfig.m3bBaseline
      let lockActiveOk := ctrs.activePastKVBlocks == pred.activePastKVBlocks
      let lockKVRowsOk := ctrs.kvRowsCommitted == pred.kvRowsCommitted
      let lockRoundsOk := ctrs.sumcheckRounds == pred.sumcheckRounds
      let lockHashesOk := ctrs.merkleHashes == pred.merkleHashes
      let lockLogupsOk := ctrs.logupEntries == pred.logupEntries
      let lockBytesOk  := ctrs.proofBytes == pred.proofBytes
      let allLockOk := lockActiveOk && lockKVRowsOk && lockRoundsOk &&
        lockHashesOk && lockLogupsOk && lockBytesOk
      IO.println s!"  Turn {t + 1} (chunk={turn.tokens.size}, past={stA.totalTokens}, pastBlks={stA.kvBlocks.size}): accept={ok}, prove={pMs}ms, verify={vMs}ms"
      IO.println s!"    counters: activePast={ctrs.activePastKVBlocks}, kvRows={ctrs.kvRowsCommitted}, scRounds={ctrs.sumcheckRounds}, merkleHashes={ctrs.merkleHashes}, logupEntries={ctrs.logupEntries}, proofBytes={ctrs.proofBytes}"
      IO.println s!"    baseline: activePast={pred.activePastKVBlocks}, kvRows={pred.kvRowsCommitted}, scRounds={pred.sumcheckRounds} (det={pred.deterministicSumcheckRounds}+act={pred.activeTableSumcheckRounds}), merkleHashes={pred.merkleHashes} (pastKV={pred.pastKVOpeningHashes}), logupEntries={pred.logupEntries}, proofBytes={pred.proofBytes} (det={pred.deterministicProofBytes}+act={pred.activeTableProofBytes}, pastKV={pred.pastKVOpeningBytes}) | EXACT_LOCK={if allLockOk then "PASS" else "FAIL"}"
      IO.println s!"    state   : kvRoot={digestShortHex proof.newKVCommit.merkleRoot}.., seal={digestShortHex stNext.transcriptSeal}.."
      if !allLockOk then
        IO.println s!"  FAIL: Milestone 3.05 baseline lock-in mismatch on Turn {t + 1}: active={lockActiveOk}, kvRows={lockKVRowsOk}, rounds={lockRoundsOk}, hashes={lockHashesOk}, logups={lockLogupsOk}, bytes={lockBytesOk}"
        return 1
      psA := psNext
      stA := stNext

  -- Cross-check ExactCounters vs. CostModel
  let expectedKVRowsPerTurn := s.layers * 2 * 4 + 4  -- 2 layers * 2 (K,V) * 4 tokens + 4 blinding rows = 20
  let incTrace := incrementalFullLayerTrace s 3 4
  let naiveTrace := naiveFullLayerTrace s 3 4
  let incAttn := incrementalAttnOps s 3 4
  let naiveAttn := naiveAttnOps s 3 4
  IO.println s!"  Summary (a): totalProve={totalProveMsA}ms, totalVerify={totalVerifyMsA}ms, totalScRounds={totalRoundsA}, totalHashes={totalHashesA}, totalLogups={totalLogupsA}, totalBytes={totalBytesA}"
  IO.println s!"  CostModel check: kvRows/turn={expectedKVRowsPerTurn} (exact match), incTrace={incTrace} vs naiveTrace={naiveTrace} (2.0x savings), incAttn={incAttn} vs naiveAttn={naiveAttn}"
  if stA.kvBlocks[0]!.committedRows != expectedKVRowsPerTurn then
    IO.println "FAIL: committedRows mismatch vs CostModel"
    return 1

  -- ============================================================================
  -- [2] Honest End-to-End 3-Turn Session (b): Mixed clippedGap + exact + InputReceipt
  -- ============================================================================
  IO.println "\n[2] Honest 3-Turn Zero-Trust Session (b): Mixed clippedGap + exact + Signed InputReceipt"
  let mut psB := ProverState.init s wc (blake2bHash "KVProve/SessSeed" "session-b-seed".toUTF8)
  let mut stB := SessionState.init wc.root

  for t in List.range honestTurns.size do
    let turn := honestTurns[t]!
    -- Span 0 (prose, len 1): clippedGap; Span 1 (critical action, len 1): exact (cap = 0)
    let spans : Array PolicySpan :=
      #[{ start := 0, len := 1, policy := SpanPolicy.flashProveGap },
        { start := 1, len := 1, policy := .exact }]
    let argsHash := blake2bHash "KVProve/Args" (s!"tool-call-turn-{t}").toUTF8
    let rcpt := signReceiptMAC macKey t argsHash "tool-gateway-v1" turn.externalInput
    let t0 ← IO.monoMsNow
    match proveTurn s tables weights pw psB turn spans (some rcpt) macKey with
    | none =>
      IO.println s!"  Turn {t + 1}: proveTurn returned none (FAIL)"
      return 1
    | some (proof, psNext, ctrs) =>
      let t1 ← IO.monoMsNow
      let (ok, stNext) := verifyTurn s tables wc stB turn spans (some rcpt) macKey proof
      let t2 ← IO.monoMsNow
      if !ok then
        IO.println s!"  Turn {t + 1}: verifyTurn REJECTED honest mixed-policy proof (FAIL)"
        return 1
      if t == 2 then
        psBeforeT3 := psB
        stBeforeT3 := stB
        proofT3 := proof
        turnT3 := turn
        spansT3 := spans
        rcptT3 := rcpt
      IO.println s!"  Turn {t + 1} (mixed policy + receipt): accept={ok}, prove={t1 - t0}ms, verify={t2 - t1}ms, proofBytes={ctrs.proofBytes}, seal={digestShortHex stNext.transcriptSeal}.."
      psB := psNext
      stB := stNext

  -- ============================================================================
  -- [3] Full 7-Vector Adversarial Rejection Suite (ALL 7 MUST REJECT)
  -- ============================================================================
  IO.println "\n[3] Full 7-Vector Adversarial Rejection Suite (on Turn 3 with 2 committed past KV blocks)"

  -- Attack 1: Forged output token inside an `exact` (cap = 0) span
  let forgedOut1 := turnT3.modelOutput.set! 1 ((turnT3.modelOutput[1]! + 1) % s.vocabulary)
  let forgedTurn1 : Turn := { turnT3 with modelOutput := forgedOut1 }
  let (ok1, st1) := verifyTurn s tables wc stBeforeT3 forgedTurn1 spansT3 (some rcptT3) macKey proofT3
  let unchanged1 := st1.turnsVerified == stBeforeT3.turnsVerified
  IO.println s!"  Attack 1 (Forged token in exact span)      : accept={ok1}, stateUnchanged={unchanged1} -> {if !ok1 && unchanged1 then "REJECTED (PASS)" else "FAIL"}"
  if ok1 || !unchanged1 then return 1

  -- Attack 2: Tampered model weight (prover runs with modified W' against honest C_M!)
  let tamperedW := tamperWeightMatrix weights
  let (_, tamperedPW) := commitWeights s tamperedW
  -- Keep the same Turn 3 tokens; prover tries to prove using tamperedW & tamperedPW
  -- Even if prover runs with tamperedW (we build a turn valid under tamperedW or use tamperedPW),
  -- Bob verifies against the HONEST `wc` (C_M)!
  let badTurn2Opt := generateGreedyTurn s tables tamperedW psBeforeT3.kv turnT3.externalInput 2
  let badTurn2 := match badTurn2Opt with | some (tr, _) => tr | none => turnT3
  let psBadW : ProverState :=
    { psBeforeT3 with session := { psBeforeT3.session with weightCommitRoot := tamperedPW.commitment.root } }
  let ok2 :=
    match proveTurn s tables tamperedW tamperedPW psBadW badTurn2 spansT3 (some rcptT3) macKey with
    | none => false
    | some (badProof2, _, _) =>
      (verifyTurn s tables wc stBeforeT3 badTurn2 spansT3 (some rcptT3) macKey badProof2).1
  IO.println s!"  Attack 2 (Tampered model weight W' vs C_M) : accept={ok2} -> {if !ok2 then "REJECTED (PASS)" else "FAIL"}"
  if ok2 then return 1

  -- Attack 3: Tampered FFN / RMSNorm intermediate activation inside a layer
  let lp0 := proofT3.layerProofs[0]!
  let act0 := lp0.activation[0]!
  let badAct0 := act0.set! 0 (act0[0]! + 1)
  let badLp0 : LayerTurnProof := { lp0 with activation := lp0.activation.set! 0 badAct0 }
  let badProof3a : TurnProof := { proofT3 with layerProofs := proofT3.layerProofs.set! 0 badLp0 }
  let (ok3a, _) := verifyTurn s tables wc stBeforeT3 turnT3 spansT3 (some rcptT3) macKey badProof3a
  let normOut0 := lp0.ffnNorm.out[0]!
  let badNormOut0 := normOut0.set! 0 (normOut0[0]! + 1)
  let badFfnNorm : RMSNormProof := { lp0.ffnNorm with out := lp0.ffnNorm.out.set! 0 badNormOut0 }
  let badLp0b : LayerTurnProof := { lp0 with ffnNorm := badFfnNorm }
  let badProof3b : TurnProof := { proofT3 with layerProofs := proofT3.layerProofs.set! 0 badLp0b }
  let (ok3b, _) := verifyTurn s tables wc stBeforeT3 turnT3 spansT3 (some rcptT3) macKey badProof3b
  let ok3 := ok3a || ok3b
  IO.println s!"  Attack 3 (Tampered FFN/RMSNorm activation) : accept={ok3} (ffn={ok3a}, norm={ok3b}) -> {if !ok3 then "REJECTED (PASS)" else "FAIL"}"
  if ok3 then return 1

  -- Attack 4: Tampered past KV entry in Turn 1 (caught on Turn 3 by folded KV opening)
  let blk0 := psBeforeT3.warmBlocks[0]!
  let row0 := blk0.rows[0]!
  let badVal4 := addE (row0[0]!) oneE
  let badBlk0 : ProverKVBlock :=
    { blk0 with
      rows := blk0.rows.set! 0 (row0.set! 0 badVal4)
      cols := blk0.cols.set! 0 ((blk0.cols[0]!).set! 0 badVal4) }
  let psTamperedKV : ProverState :=
    { psBeforeT3 with warmBlocks := psBeforeT3.warmBlocks.set! 0 badBlk0 }
  let ok4 :=
    match proveTurn s tables weights pw psTamperedKV turnT3 spansT3 (some rcptT3) macKey with
    | none => false
    | some (badProof4, _, _) =>
      (verifyTurn s tables wc stBeforeT3 turnT3 spansT3 (some rcptT3) macKey badProof4).1
  IO.println s!"  Attack 4 (Tampered past KV entry in T1)    : accept={ok4} -> {if !ok4 then "REJECTED (PASS)" else "FAIL"}"
  if ok4 then return 1

  -- Attack 5: Swapped KV block root in SessionState
  let swappedBlks := #[stBeforeT3.kvBlocks[1]!, stBeforeT3.kvBlocks[0]!]
  let stSwapped : SessionState := { stBeforeT3 with kvBlocks := swappedBlks }
  let (ok5, _) := verifyTurn s tables wc stSwapped turnT3 spansT3 (some rcptT3) macKey proofT3
  IO.println s!"  Attack 5 (Swapped KV block root in state)  : accept={ok5} -> {if !ok5 then "REJECTED (PASS)" else "FAIL"}"
  if ok5 then return 1

  -- Attack 6: Corrupted Sumcheck round polynomial coefficient
  let wqSC := lp0.wqProof.sumcheck
  let r0 := wqSC.rounds[0]!
  let badWqSC : SumcheckProof := { rounds := wqSC.rounds.set! 0 { r0 with c0 := addE r0.c0 oneE } }
  let badLp6 : LayerTurnProof := { lp0 with wqProof := { lp0.wqProof with sumcheck := badWqSC } }
  let badProof6 : TurnProof := { proofT3 with layerProofs := proofT3.layerProofs.set! 0 badLp6 }
  let (ok6, _) := verifyTurn s tables wc stBeforeT3 turnT3 spansT3 (some rcptT3) macKey badProof6
  IO.println s!"  Attack 6 (Corrupted Sumcheck round poly)   : accept={ok6} -> {if !ok6 then "REJECTED (PASS)" else "FAIL"}"
  if ok6 then return 1

  -- Attack 7: Invalid InputReceipt MAC / mismatched payload
  let badRcpt7a : InputReceipt :=
    { rcptT3 with signature := blake2bHash "KVProve/Fake" "forged-mac-signature".toUTF8 }
  let (ok7a, _) := verifyTurn s tables wc stBeforeT3 turnT3 spansT3 (some badRcpt7a) macKey proofT3
  let badTurn7b : Turn := { turnT3 with externalInput := #[0, 0] }
  let (ok7b, _) := verifyTurn s tables wc stBeforeT3 badTurn7b spansT3 (some rcptT3) macKey proofT3
  let ok7 := ok7a || ok7b
  IO.println s!"  Attack 7 (Invalid InputReceipt MAC/payload): accept={ok7} (badMac={ok7a}, badPayload={ok7b}) -> {if !ok7 then "REJECTED (PASS)" else "FAIL"}"
  if ok7 then return 1

  -- ============================================================================
  -- [4] Milestone 3.1b: Merkle Multiproof Self-Test + 9-Turn Side-by-Side (M3b vs M3.1b) + Attack 8
  -- ============================================================================
  IO.println "\n================================================================================"
  IO.println "MILESTONE 3.1b: LSM COMPACTION + F-NATIVE 8B LEAVES + RLC-FUSED PROJECTIONS"
  IO.println "================================================================================"

  -- [4a] Deduplicated Merkle Multiproof verification & savings check (depth 4 = 16 leaves, 6 queries)
  let mpLeaves : Array ByteArray := Array.ofFn (n := 16) fun ⟨i, _⟩ =>
    (s!"col-leaf-payload-{i}").toUTF8
  let mpTree := MerkleTree.build mpLeaves
  let qIdxs : Array Nat := #[1, 0, 5, 4, 12, 13]
  let mp := mpTree.openMulti qIdxs
  let mpLeafHashes := mp.leafIndices.map fun idx =>
    merkleHashLeaf idx (mpLeaves.getD idx ByteArray.empty)
  let mpOk := MerkleTree.verifyMultiProof mpTree.root mpLeafHashes mp
  let badLeafHashes := mpLeafHashes.set! 0 (blake2bHash "KVProve/Fake" "bad-leaf".toUTF8)
  let mpBadOk := MerkleTree.verifyMultiProof mpTree.root badLeafHashes mp
  let indivSibs := mp.leafIndices.size * mpTree.depth
  IO.println s!"\n[4a] Deduplicated Merkle Multiproof (16 leaves, depth={mpTree.depth}, {mp.leafIndices.size} queries):"
  IO.println s!"    honestVerify={mpOk}, tamperedReject={!mpBadOk}, siblings={mp.siblings.size} vs individual={indivSibs} (saved {indivSibs - mp.siblings.size} digests)"
  if !mpOk || mpBadOk || !(mp.siblings.size < indivSibs) then
    IO.println "FAIL: MerkleMultiProof check failed"
    return 1

  -- [4b] 9-Turn Side-by-Side Comparison (Tiny GQA, positions = 40, 4 tokens/turn = 36 tokens)
  -- Turns 1..8 show LSM compaction collapsing 8 turns into 1 active root; Turn 9 opens that 1 root!
  let s9 : Settings := { mkSettings with positions := 40 }
  let tables9 := mkTables 40 4
  let weights9 := mkWeights s9
  if !wellFormed s9 tables9 weights9 then
    IO.println "FAIL: 9-turn Tiny GQA fixture is not wellFormed"
    return 1
  let (wc9, pw9) := commitWeights s9 weights9

  let extInputs9 : Array (Array Nat) :=
    #[#[1, 2], #[3, 4], #[5, 6], #[7, 8], #[9, 10], #[11, 12], #[13, 14], #[15, 0], #[2, 3]]
  let mut genKV9 := KVCache.empty s9.layers
  let mut turns9 : Array Turn := #[]
  for idx in List.range extInputs9.size do
    match generateGreedyTurn s9 tables9 weights9 genKV9 extInputs9[idx]! 2 with
    | none =>
      IO.println s!"FAIL: generateGreedyTurn failed on 9-turn fixture turn {idx + 1}"
      return 1
    | some (turn, nextKV) =>
      turns9 := turns9.push turn
      genKV9 := nextKV

  IO.println "\n[4b] 9-Turn Zero-Trust Comparison: Milestone 3b (Uncompacted/E24/7-MM) vs Milestone 3.1b (LSM/F8/4-MM)"
  IO.println "  Turn | M3b Roots -> M3.1 Roots | Merges | M3b Bytes  -> M3.1 Bytes  (Delta)   | M3b Hashes -> M3.1 Hashes | M3.1 Spec Bytes"
  IO.println "  -----+-------------------------+--------+-------------------------------------+---------------------------+----------------"

  let mut psM3b := ProverState.init s9 wc9
  let mut stM3b := SessionState.init wc9.root
  let mut psM31 := ProverStateM31.init s9 wc9
  let mut stM31 := SessionStateM31.init wc9.root
  let mut sumM3bBytes : Nat := 0
  let mut sumM31Bytes : Nat := 0
  let mut sumM3bHashes : Nat := 0
  let mut sumM31Hashes : Nat := 0

  -- Save Turn 8 (3 cascading merges: 4+2+1+1 -> 8) for Attack 8 (tampered LSM compaction merge)
  let mut stBeforeT8M31 : SessionStateM31 := stM31
  let mut proofT8M31 : TurnProofM31 := default
  let mut turnT8 : Turn := default
  let mut spansT8 : Array PolicySpan := #[]

  for t in List.range turns9.size do
    let turn := turns9[t]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    -- Run Milestone 3b baseline
    match proveTurn s9 tables9 weights9 pw9 psM3b turn spans none macKey with
    | none =>
      IO.println s!"FAIL: proveTurn (M3b) failed on Turn {t + 1}"
      return 1
    | some (p3b, psM3bNext, c3b) =>
      let (ok3b, stM3bNext) := verifyTurn s9 tables9 wc9 stM3b turn spans none macKey p3b
      if !ok3b then
        IO.println s!"FAIL: verifyTurn (M3b) rejected Turn {t + 1}"
        return 1
      -- Run Milestone 3.1b optimized
      match proveTurnM31 s9 tables9 weights9 pw9 psM31 turn spans none macKey with
      | none =>
        IO.println s!"FAIL: proveTurnM31 failed on Turn {t + 1}"
        return 1
      | some (p31, psM31Next, c31) =>
        let (ok31, stM31Next) := verifyTurnM31 s9 tables9 wc9 stM31 turn spans none macKey p31
        if !ok31 then
          IO.println s!"FAIL: verifyTurnM31 rejected honest Turn {t + 1}"
          return 1
        if t == 7 then
          stBeforeT8M31 := stM31
          proofT8M31 := p31
          turnT8 := turn
          spansT8 := spans
        sumM3bBytes := sumM3bBytes + c3b.proofBytes
        sumM31Bytes := sumM31Bytes + c31.proofBytes
        sumM3bHashes := sumM3bHashes + c3b.merkleHashes
        sumM31Hashes := sumM31Hashes + c31.merkleHashes
        let specSummary := m31TurnSummary s9 t turn.tokens.size tables9.exponential.size 4 16
        let savedPct10 :=
          if c3b.proofBytes == 0 then 0
          else if c31.proofBytes ≤ c3b.proofBytes then
            ((c3b.proofBytes - c31.proofBytes) * 1000) / c3b.proofBytes
          else 0
        IO.println s!"  T{t + 1}   | {c3b.activePastKVBlocks} -> {c31.activePastKVBlocks} (after: {stM3bNext.kvBlocks.size} -> {stM31Next.kvState.blocks.size}) | {p31.compactionMerges.size}      | {c3b.proofBytes} -> {c31.proofBytes} (-{savedPct10 / 10}.{savedPct10 % 10}%) | {c3b.merkleHashes} -> {c31.merkleHashes} | {specSummary.m31TurnProofBytes}"
        -- Verify strict improvements on every turn `t ≥ 1` (Turn 2+) and exact LSM root count
        if stM31Next.kvState.blocks.size != popcount (t + 1) then
          IO.println s!"FAIL: LSM active root count mismatch after Turn {t + 1}: got {stM31Next.kvState.blocks.size}, expected {popcount (t + 1)}"
          return 1
        if c31.proofBytes ≥ c3b.proofBytes then
          IO.println s!"FAIL: M3.1b proofBytes ({c31.proofBytes}) not strictly < M3b ({c3b.proofBytes}) on Turn {t + 1}"
          return 1
        if t ≥ 2 && c31.merkleHashes ≥ c3b.merkleHashes then
          IO.println s!"FAIL: M3.1b merkleHashes ({c31.merkleHashes}) not strictly < M3b ({c3b.merkleHashes}) on Turn {t + 1}"
          return 1
        psM3b := psM3bNext
        stM3b := stM3bNext
        psM31 := psM31Next
        stM31 := stM31Next

  let totSavedPct10 := ((sumM3bBytes - sumM31Bytes) * 1000) / sumM3bBytes
  let totHashPct10 := ((sumM3bHashes - sumM31Hashes) * 1000) / sumM3bHashes
  IO.println s!"  9-Turn Totals: proofBytes {sumM3bBytes} -> {sumM31Bytes} (-{totSavedPct10 / 10}.{totSavedPct10 % 10}%), merkleHashes {sumM3bHashes} -> {sumM31Hashes} (-{totHashPct10 / 10}.{totHashPct10 % 10}%)"

  -- [4c] Attack 8: Tampered KV entry during LSM compaction merge (on Turn 8 with 3 cascading merges)
  IO.println "\n[4c] Attack 8: Tampered KV Entry During Binary LSM Compaction Merge (Turn 8)"
  if proofT8M31.compactionMerges.size != 3 then
    IO.println s!"FAIL: expected 3 cascading merges on Turn 8, got {proofT8M31.compactionMerges.size}"
    return 1
  let mp0 := proofT8M31.compactionMerges[0]!
  -- Attack 8a: Tamper with a base-field KV leaf entry in the merged block column opening
  let op0 := mp0.colOpenings[0]!
  let mergedCol := op0.blockCols[2]!
  let badMergedCol := mergedCol.set! 0 (addF (mergedCol[0]!) 1)
  let badOp0 : FLeafColOpening := { op0 with blockCols := op0.blockCols.set! 2 badMergedCol }
  let badMp0a : KVCompactionMergeProof := { mp0 with colOpenings := mp0.colOpenings.set! 0 badOp0 }
  let badProof8a : TurnProofM31 :=
    { proofT8M31 with compactionMerges := proofT8M31.compactionMerges.set! 0 badMp0a }
  let (ok8a, st8a) := verifyTurnM31 s9 tables9 wc9 stBeforeT8M31 turnT8 spansT8 none macKey badProof8a
  -- Attack 8b: Tamper with claimedMergedEval (claiming altered merged block polynomial)
  let badMp0b : KVCompactionMergeProof := { mp0 with claimedMergedEval := addE mp0.claimedMergedEval oneE }
  let badProof8b : TurnProofM31 :=
    { proofT8M31 with compactionMerges := proofT8M31.compactionMerges.set! 0 badMp0b }
  let (ok8b, st8b) := verifyTurnM31 s9 tables9 wc9 stBeforeT8M31 turnT8 spansT8 none macKey badProof8b
  let ok8 := ok8a || ok8b
  let unchanged8 :=
    st8a.turnsVerified == stBeforeT8M31.turnsVerified &&
    st8b.turnsVerified == stBeforeT8M31.turnsVerified
  IO.println s!"  Attack 8 (Tampered KV entry in LSM merge)  : accept={ok8} (badLeaf={ok8a}, badEval={ok8b}), stateUnchanged={unchanged8} -> {if !ok8 && unchanged8 then "REJECTED (PASS)" else "FAIL"}"
  if ok8 || !unchanged8 then return 1

  return 0

/-! ## 3. Milestone 3.2b Full 3-Pillar Security-Parity Test Suite -/

def runM32Tests : IO UInt32 := do
  let s := mkSettings
  let tables := mkTables 16 4
  let weights := mkWeights s
  let macKey : ByteArray := blake2bHash "KVProve/TestKey" "tool-mac-secret-key-m3b".toUTF8
  let extInputs : Array (Array Nat) := #[#[1, 2], #[3, 4], #[5, 6]]
  let mut genKV := KVCache.empty s.layers
  let mut honestTurns : Array Turn := #[]
  for idx in List.range extInputs.size do
    match generateGreedyTurn s tables weights genKV extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: generateGreedyTurn failed on turn {idx + 1}"
      return 1
    | some (turn, nextKV) =>
      honestTurns := honestTurns.push turn
      genKV := nextKV

  -- ============================================================================
  -- [5] Milestone 3.2b: Full 3-Pillar FlashProve Security-Parity Suite
  --     (ZK-RS Encoding, Blinded Trace PCS, Masked Sumcheck/LogUp, Hidden MoE,
  --      Refusal/Budget Discipline & Attacks 9-10 -> 10/10 Adversarial Rejections)
  -- ============================================================================
  IO.println "\n================================================================================"
  IO.println "MILESTONE 3.2b: FULL 3-PILLAR ZK-RS TRACE PCS, HIDDEN MoE & REFUSAL SUITE"
  IO.println "================================================================================"

  -- [5a] Honest 3-Turn Dense GQA (`experts = 0`) under `proveTurnM32` / `verifyTurnM32`
  IO.println "\n[5a] Honest 3-Turn Dense GQA (experts = 0) — ZK-RS Trace PCS & Masked Sumcheck/LogUp"
  let (wc32D, pw32D) := commitZKRSWeights s weights 24
  let mut ps32D := ProverStateM32.init s wc32D 4 4
  let mut st32D := SessionStateM32.init wc32D.root 4 4
  let mut savedDenseProof : SuccinctTurnProof := default
  let mut savedDenseStBefore : SessionStateM32 := st32D
  let mut savedDenseTurn : Turn := default
  let mut savedDenseSpans : Array PolicySpan := #[]
  for idx in List.range honestTurns.size do
    let turn := honestTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (verdict, psNext) := proveTurnM32 s tables weights pw32D ps32D turn spans none macKey 4
    match verdict with
    | .refusedEmpty =>
      IO.println s!"FAIL: proveTurnM32 (Dense) unexpectedly refused Turn {idx + 1}"
      return 1
    | .accepted p =>
      let (ok, stNext) := verifyTurnM32 s wc32D st32D turn spans none macKey 4 verdict
      if !ok then
        IO.println s!"FAIL: verifyTurnM32 (Dense) rejected honest Turn {idx + 1}"
        return 1
      if succinctTurnExplicitActivationBytes p != 0 then
        IO.println "FAIL: Dense SuccinctTurnProof had non-zero clear activations"
        return 1
      if idx == 1 then
        savedDenseProof := p
        savedDenseStBefore := st32D
        savedDenseTurn := turn
        savedDenseSpans := spans
      IO.println s!"  Dense T{idx + 1}: accept={ok}, clearActBytes={succinctTurnExplicitActivationBytes p}, rsBlowup={p.traceCommit.zkrsCommit.encoding.rsBlowup}, kvUsedQ={stNext.budget.kvBlockUsedQueries}/{stNext.budget.kvBlockMaskBudget}, verdictBytes={turnVerdictBytes verdict} -> PASS"
      ps32D := psNext
      st32D := stNext

  -- [5b] Honest 3-Turn MoE (`experts = 2`, `isMixture 1 = true`) under `proveTurnM32` / `verifyTurnM32`
  IO.println "\n[5b] Honest 3-Turn MoE (experts = 2, isMixture 1 = true) — Hidden MoE Router & Expert FFN"
  let sMoE : Settings := { s with experts := 2, expertHidden := 8 }
  let mkMoELw (l seed : Nat) : LayerWeights :=
    let isMix := sMoE.isMixture l
    let shH := if isMix then sMoE.expertHidden else sMoE.hidden
    { query := mkMatrix sMoE.width sMoE.queryWidth (seed + 10)
      key := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 20)
      value := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 30)
      output := mkMatrix sMoE.queryWidth sMoE.width (seed + 40)
      shared := mkGatedWeights sMoE.width shH (seed + 50)
      router := if isMix then mkMatrix sMoE.width sMoE.experts (seed + 60) else #[]
      routed := if isMix then
          tabulate sMoE.experts fun e =>
            mkGatedWeights sMoE.width sMoE.expertHidden (seed + 70 + e * 10)
        else #[] }
  let weightsMoE : Weights :=
    { embedding := mkMatrix sMoE.vocabulary sMoE.width 1
      perLayer := tabulate sMoE.layers fun l => mkMoELw l (100 * (l + 1))
      head := mkMatrix sMoE.width sMoE.vocabulary 999 }
  if !wellFormed sMoE tables weightsMoE then
    IO.println "FAIL: MoE fixture is not wellFormed"
    return 1
  let mut genKVMoE := KVCache.empty sMoE.layers
  let mut moeTurns : Array Turn := #[]
  for idx in List.range extInputs.size do
    match generateGreedyTurn sMoE tables weightsMoE genKVMoE extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: generateGreedyTurn (MoE) failed on turn {idx + 1}"
      return 1
    | some (turn, nextKV) =>
      moeTurns := moeTurns.push turn
      genKVMoE := nextKV
  let (wc32M, pw32M) := commitZKRSWeights sMoE weightsMoE 24
  let mut ps32M := ProverStateM32.init sMoE wc32M 4 4
  let mut st32M := SessionStateM32.init wc32M.root 4 4
  let mut savedMoEProof : SuccinctTurnProof := default
  let mut savedMoEStBefore : SessionStateM32 := st32M
  let mut savedMoETurn : Turn := default
  let mut savedMoESpans : Array PolicySpan := #[]
  for idx in List.range moeTurns.size do
    let turn := moeTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (verdict, psNext) := proveTurnM32 sMoE tables weightsMoE pw32M ps32M turn spans none macKey 4
    match verdict with
    | .refusedEmpty =>
      IO.println s!"FAIL: proveTurnM32 (MoE) unexpectedly refused Turn {idx + 1}"
      return 1
    | .accepted p =>
      let (ok, stNext) := verifyTurnM32 sMoE wc32M st32M turn spans none macKey 4 verdict
      if !ok then
        IO.println s!"FAIL: verifyTurnM32 (MoE) rejected honest Turn {idx + 1}"
        return 1
      let lp1 := p.layerProofs.getD 1 default
      if !lp1.isMixture || lp1.moeRouter.isNone || lp1.moeExpertFFN.isNone then
        IO.println "FAIL: MoE layer 1 did not emit HiddenMoERouterProof + HiddenMoEExpertFFNProof"
        return 1
      if idx == 1 then
        savedMoEProof := p
        savedMoEStBefore := st32M
        savedMoETurn := turn
        savedMoESpans := spans
      IO.println s!"  MoE   T{idx + 1}: accept={ok}, layer1.isMixture={lp1.isMixture}, clearActBytes={succinctTurnExplicitActivationBytes p}, verdictBytes={turnVerdictBytes verdict} -> PASS"
      ps32M := psNext
      st32M := stNext

  -- [5c] Refusal Discipline Test (`refusedHandsOutNoProof` + Exhausted `BudgetState`)
  IO.println "\n[5c] Refusal Discipline & Enforced Budget Gate (`refusedHandsOutNoProof`)"
  let exhaustedBudget : BudgetState :=
    { st32D.budget with kvBlockUsedQueries := st32D.budget.kvBlockMaskBudget }
  let psExhausted : ProverStateM32 :=
    { ps32D with session := { ps32D.session with budget := exhaustedBudget } }
  let stExhausted : SessionStateM32 := { st32D with budget := exhaustedBudget }
  let (refVerdict1, _) :=
    proveTurnM32 s tables weights pw32D psExhausted savedDenseTurn savedDenseSpans none macKey 4
  let (verRef1, _) :=
    verifyTurnM32 s wc32D stExhausted savedDenseTurn savedDenseSpans none macKey 4 refVerdict1
  let (verExhaustedAccepted, _) :=
    verifyTurnM32 s wc32D stExhausted savedDenseTurn savedDenseSpans none macKey 4
      (.accepted savedDenseProof)
  -- Refusal on policy mismatch / forged token
  let badTurnRef : Turn :=
    { savedDenseTurn with
      modelOutput := savedDenseTurn.modelOutput.set! 0
        ((savedDenseTurn.modelOutput[0]! + 1) % s.vocabulary) }
  let (refVerdict2, _) :=
    proveTurnM32 s tables weights pw32D ps32D badTurnRef savedDenseSpans none macKey 4
  let refOk :=
    turnVerdictBytes refVerdict1 == 0 &&
    turnVerdictBytes refVerdict2 == 0 &&
    !verRef1 && !verExhaustedAccepted
  IO.println s!"  Budget exhausted refusal : bytes={turnVerdictBytes refVerdict1}, verifyRefused={verRef1}, verifyAcceptedOnExhausted={verExhaustedAccepted}"
  IO.println s!"  Policy mismatch refusal  : bytes={turnVerdictBytes refVerdict2} -> {if refOk then "PASS (0 bytes handed out)" else "FAIL"}"
  if !refOk then return 1

  -- [5d] Attack 9: Hidden Activation Tampering Inside `C_trace^(t)` / RS Codeword Forgery
  IO.println "\n[5d] Attacks 9 & 10 (Completing 10/10 Adversarial Rejection Suite)"
  let lp0 := savedDenseProof.layerProofs[0]!
  -- Attack 9a: Tamper with `maskedCombinedRow[0]` in `layerTraceOpening`
  let badComb9a := lp0.layerTraceOpening.maskedCombinedRow.set! 0
    (addE (lp0.layerTraceOpening.maskedCombinedRow[0]!) oneE)
  let badOpen9a : TraceOpeningProof := { lp0.layerTraceOpening with maskedCombinedRow := badComb9a }
  let badLp9a : SuccinctLayerTurnProof := { lp0 with layerTraceOpening := badOpen9a }
  let badProof9a : SuccinctTurnProof :=
    { savedDenseProof with layerProofs := savedDenseProof.layerProofs.set! 0 badLp9a }
  let (ok9a, st9a) :=
    verifyTurnM32 s wc32D savedDenseStBefore savedDenseTurn savedDenseSpans none macKey 4
      (.accepted badProof9a)
  -- Attack 9b: Tamper with an RS codeword column leaf in `layerTraceOpening.colOpening`
  let leaf0 := lp0.layerTraceOpening.colOpening.codewordColLeaves[0]!
  let badLeaf0 := leaf0.set! 0 (addF (leaf0[0]!) 1)
  let badColOp9b : ZKRSColOpening :=
    { lp0.layerTraceOpening.colOpening with
      codewordColLeaves := lp0.layerTraceOpening.colOpening.codewordColLeaves.set! 0 badLeaf0 }
  let badOpen9b : TraceOpeningProof := { lp0.layerTraceOpening with colOpening := badColOp9b }
  let badLp9b : SuccinctLayerTurnProof := { lp0 with layerTraceOpening := badOpen9b }
  let badProof9b : SuccinctTurnProof :=
    { savedDenseProof with layerProofs := savedDenseProof.layerProofs.set! 0 badLp9b }
  let (ok9b, st9b) :=
    verifyTurnM32 s wc32D savedDenseStBefore savedDenseTurn savedDenseSpans none macKey 4
      (.accepted badProof9b)
  let ok9 := ok9a || ok9b
  let unchanged9 :=
    st9a.turnsVerified == savedDenseStBefore.turnsVerified &&
    st9b.turnsVerified == savedDenseStBefore.turnsVerified
  IO.println s!"  Attack 9 (Hidden trace / RS codeword forgery): accept={ok9} (badComb={ok9a}, badLeaf={ok9b}), stateUnchanged={unchanged9} -> {if !ok9 && unchanged9 then "REJECTED (PASS)" else "FAIL"}"
  if ok9 || !unchanged9 then return 1

  -- Attack 10: MoE Router / Expert Substitution Tampering
  let mlp1 := savedMoEProof.layerProofs[1]!
  -- Attack 10a: Tamper with `moeRouter.topKSelectionSumcheck.maskedClaim` (router forgery)
  let rtr := mlp1.moeRouter.get!
  let badTopK : MaskedSumcheckProof :=
    { rtr.topKSelectionSumcheck with maskedClaim := addE rtr.topKSelectionSumcheck.maskedClaim oneE }
  let badRtr : HiddenMoERouterProof := { rtr with topKSelectionSumcheck := badTopK }
  let badMlp10a : SuccinctLayerTurnProof := { mlp1 with moeRouter := some badRtr }
  let badProof10a : SuccinctTurnProof :=
    { savedMoEProof with layerProofs := savedMoEProof.layerProofs.set! 1 badMlp10a }
  let (ok10a, st10a) :=
    verifyTurnM32 sMoE wc32M savedMoEStBefore savedMoETurn savedMoESpans none macKey 4
      (.accepted badProof10a)
  -- Attack 10b: Tamper with `moeExpertFFN.activeExperts[0].gateUpSumcheck` (expert substitution)
  let mffn := mlp1.moeExpertFFN.get!
  let exp0 := mffn.activeExperts[0]!
  let badGUSC : MaskedSumcheckProof :=
    { exp0.gateUpSumcheck with finalMaskedEvalA := addE exp0.gateUpSumcheck.finalMaskedEvalA oneE }
  let badExp0 : HiddenSingleExpertFFNProof := { exp0 with gateUpSumcheck := badGUSC }
  let badMffn : HiddenMoEExpertFFNProof :=
    { mffn with activeExperts := mffn.activeExperts.set! 0 badExp0 }
  let badMlp10b : SuccinctLayerTurnProof := { mlp1 with moeExpertFFN := some badMffn }
  let badProof10b : SuccinctTurnProof :=
    { savedMoEProof with layerProofs := savedMoEProof.layerProofs.set! 1 badMlp10b }
  let (ok10b, st10b) :=
    verifyTurnM32 sMoE wc32M savedMoEStBefore savedMoETurn savedMoESpans none macKey 4
      (.accepted badProof10b)
  let ok10 := ok10a || ok10b
  let unchanged10 :=
    st10a.turnsVerified == savedMoEStBefore.turnsVerified &&
    st10b.turnsVerified == savedMoEStBefore.turnsVerified
  IO.println s!"  Attack 10 (MoE router / expert substitution) : accept={ok10} (badRouter={ok10a}, badExpert={ok10b}), stateUnchanged={unchanged10} -> {if !ok10 && unchanged10 then "REJECTED (PASS)" else "FAIL"}"
  if ok10 || !unchanged10 then return 1

  -- Attack 11: Mod-pGold Logit Wraparound Forgery (caught by Milestone 4b Lean proofs!)
  -- 11a: M3b `verifyTurn` — add `goldilocksP` to `proof.logits[predPos][fakeTok]` (leaves `matrixToE`
  --      identical mod `goldilocksP`!) and forge `turn.modelOutput[0] := fakeTok`
  let (wcM3b, pwM3b) := commitWeights s weights
  let psM3b0 := ProverState.init s wcM3b
  let stM3b0 := SessionState.init wcM3b.root
  let t0 := honestTurns[0]!
  let sp0 : Array PolicySpan := (PolicySpan.allExact t0.modelOutput.size).toArray
  let ok11a : Bool :=
    match proveTurn s tables weights pwM3b psM3b0 t0 sp0 none macKey with
    | none => true
    | some (p0, _, _) =>
      let predPos := t0.externalInput.size - 1
      let realTok := t0.modelOutput[0]!
      let fakeTok := (realTok + 1) % s.vocabulary
      let row := p0.logits[predPos]!
      let wrappedRow := row.set! fakeTok (row[fakeTok]! + Int.ofNat goldilocksP)
      let badLogits := p0.logits.set! predPos wrappedRow
      let badProof11a : TurnProof := { p0 with logits := badLogits }
      let badTurn11a : Turn := { t0 with modelOutput := t0.modelOutput.set! 0 fakeTok }
      (verifyTurn s tables wcM3b stM3b0 badTurn11a sp0 none macKey badProof11a).1
  -- 11b: M3.2b `verifyTurnM32` — forge `publicChoices[predPos] := fakeTok` & `modelOutput[0] := fakeTok`
  --      while keeping `headSumcheck` / `logitsSlice` unchanged mod `goldilocksP`
  let predPos11b := savedDenseTurn.externalInput.size - 1
  let realTok11b := savedDenseTurn.modelOutput[0]!
  let fakeTok11b := (realTok11b + 1) % s.vocabulary
  let badTurn11b : Turn :=
    { savedDenseTurn with modelOutput := savedDenseTurn.modelOutput.set! 0 fakeTok11b }
  let badProof11b : SuccinctTurnProof :=
    { savedDenseProof with
      publicChoices := savedDenseProof.publicChoices.set! predPos11b fakeTok11b }
  let (ok11b, st11b) :=
    verifyTurnM32 s wc32D savedDenseStBefore badTurn11b savedDenseSpans none macKey 4
      (.accepted badProof11b)
  let ok11 := ok11a || ok11b
  let unchanged11 := st11b.turnsVerified == savedDenseStBefore.turnsVerified
  IO.println s!"  Attack 11 (Mod-pGold logit wraparound)       : accept={ok11} (m3bWrap={ok11a}, m32Wrap={ok11b}), stateUnchanged={unchanged11} -> {if !ok11 && unchanged11 then "REJECTED (PASS)" else "FAIL"}"
  if ok11 || !unchanged11 then return 1

  IO.println "\nALL MILESTONE 3b + 3.1b + 3.2b TESTS PASSED (Dense GQA + Hidden MoE + Refusal Discipline + 11/11 Adversarial Rejections)!"
  return 0

/-! ## 6. Milestone 4.6 Flagship End-to-End Live Test Suite (Dense GQA + Hidden MoE + Attack 12) -/

def runM46Tests : IO UInt32 := do
  IO.println "\n================================================================================"
  IO.println "MILESTONE 4.6: FLAGSHIP END-TO-END LIVE TEST (Cross-Layer Batched SC + Trace PCS)"
  IO.println "================================================================================"
  let s := mkSettings
  let tables := mkTables 16 4
  let weights := mkWeights s
  let macKey : ByteArray := blake2bHash "KVProve/TestKey" "m46-test-mac-key".toUTF8
  let extInputs : Array (Array Nat) := #[#[1, 2], #[3, 4], #[5, 6]]
  let mut genKV := KVCache.empty s.layers
  let mut honestTurns : Array Turn := #[]
  for idx in List.range extInputs.size do
    match generateGreedyTurn s tables weights genKV extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: generateGreedyTurn (Dense M4.6) failed on turn {idx + 1}"
      return 1
    | some (turn, nextKV) =>
      honestTurns := honestTurns.push turn
      genKV := nextKV
  let (wcD, pwD) := commitZKRSWeights s weights 24

  -- [6a] Dense GQA: Live Side-by-Side M3.2b (Before) vs. M4.6 (After)
  IO.println "\n[6a] Dense GQA (L=2, d=8): Live M3.2b (Before) vs. M4.6 (After)"
  let mut ps32D := ProverStateM32.init s wcD 4 4
  let mut st32D := SessionStateM32.init wcD.root 4 4
  let mut ps46D := ProverStateM32.init s wcD 4 4
  let mut st46D := SessionStateM32.init wcD.root 4 4
  let mut savedM46Proof : BatchedTurnProofM46 := default
  let mut savedM46StBefore : SessionStateM32 := st46D
  let mut savedM46Turn : Turn := default
  let mut savedM46Spans : Array PolicySpan := #[]
  for idx in List.range honestTurns.size do
    let turn := honestTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (v32, ps32Next) := proveTurnM32 s tables weights pwD ps32D turn spans none macKey 4
    let (v46, ps46Next) := proveTurnM46 s tables weights pwD ps46D turn spans none macKey 4
    match v32, v46 with
    | .accepted p32, .accepted p46 =>
      let (ok32, st32Next) := verifyTurnM32 s wcD st32D turn spans none macKey 4 v32
      let (ok46, st46Next) := verifyTurnM46 s wcD st46D turn spans none macKey 4 v46
      if !ok32 || !ok46 then
        IO.println s!"FAIL: Dense M4.6/M3.2b verification failed on Turn {idx + 1} (ok32={ok32}, ok46={ok46})"
        return 1
      let b32 := succinctTurnProofFullBytes p32
      let b46 := batchedTurnProofM46Bytes p46
      let r32 := m32LayerSumcheckRounds p32
      let r46 := m46LayerSumcheckRounds p46
      let t32 := m32TurnTraceOpeningCount p32
      let t46 := m46TurnTraceOpeningCount p46
      if !(b46 < b32 && r46 < r32 && t46 < t32 && m46TurnExplicitActivationBytes p46 == 0) then
        IO.println s!"FAIL: M4.6 Dense did not strictly dominate M3.2b on Turn {idx + 1}"
        return 1
      if idx == 1 then
        savedM46Proof := p46
        savedM46StBefore := st46D
        savedM46Turn := turn
        savedM46Spans := spans
      IO.println s!"  Dense T{idx + 1}: accept={ok46} | bytes: {b32} -> {b46} B | layerSC rounds: {r32} -> {r46} | traceOpenings: {t32} -> {t46} | clearAct={m46TurnExplicitActivationBytes p46} B -> PASS"
      ps32D := ps32Next
      st32D := st32Next
      ps46D := ps46Next
      st46D := st46Next
    | _, _ =>
      IO.println s!"FAIL: Unexpected refusal on honest Dense Turn {idx + 1}"
      return 1

  -- [6b] Hidden MoE: Live Side-by-Side M3.2b (Before) vs. M4.6 (After)
  IO.println "\n[6b] Hidden MoE (L=2, experts=2): Live M3.2b (Before) vs. M4.6 (After)"
  let sMoE : Settings := { s with experts := 2, expertHidden := 8 }
  let mkMoELw (l seed : Nat) : LayerWeights :=
    let isMix := sMoE.isMixture l
    let shH := if isMix then sMoE.expertHidden else sMoE.hidden
    { query := mkMatrix sMoE.width sMoE.queryWidth (seed + 10)
      key := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 20)
      value := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 30)
      output := mkMatrix sMoE.queryWidth sMoE.width (seed + 40)
      shared := mkGatedWeights sMoE.width shH (seed + 50)
      router := if isMix then mkMatrix sMoE.width sMoE.experts (seed + 60) else #[]
      routed := if isMix then
          tabulate sMoE.experts fun e =>
            mkGatedWeights sMoE.width sMoE.expertHidden (seed + 70 + e * 10)
        else #[] }
  let weightsMoE : Weights :=
    { embedding := mkMatrix sMoE.vocabulary sMoE.width 1
      perLayer := tabulate sMoE.layers fun l => mkMoELw l (100 * (l + 1))
      head := mkMatrix sMoE.width sMoE.vocabulary 999 }
  let mut genKVMoE := KVCache.empty sMoE.layers
  let mut moeTurns : Array Turn := #[]
  for idx in List.range 2 do
    match generateGreedyTurn sMoE tables weightsMoE genKVMoE extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: generateGreedyTurn (MoE M4.6) failed on turn {idx + 1}"
      return 1
    | some (turn, nextKV) =>
      moeTurns := moeTurns.push turn
      genKVMoE := nextKV
  let (wcM, pwM) := commitZKRSWeights sMoE weightsMoE 24
  let mut ps32M := ProverStateM32.init sMoE wcM 4 4
  let mut st32M := SessionStateM32.init wcM.root 4 4
  let mut ps46M := ProverStateM32.init sMoE wcM 4 4
  let mut st46M := SessionStateM32.init wcM.root 4 4
  for idx in List.range moeTurns.size do
    let turn := moeTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (v32, ps32Next) := proveTurnM32 sMoE tables weightsMoE pwM ps32M turn spans none macKey 4
    let (v46, ps46Next) := proveTurnM46 sMoE tables weightsMoE pwM ps46M turn spans none macKey 4
    match v32, v46 with
    | .accepted p32, .accepted p46 =>
      let (ok32, st32Next) := verifyTurnM32 sMoE wcM st32M turn spans none macKey 4 v32
      let (ok46, st46Next) := verifyTurnM46 sMoE wcM st46M turn spans none macKey 4 v46
      let ls1 := p46.layerSummaries.getD 1 default
      if !ok32 || !ok46 || !ls1.isMixture || ls1.moeSelectorSlice.isNone then
        IO.println s!"FAIL: MoE M4.6 verification failed on Turn {idx + 1}"
        return 1
      let b32 := succinctTurnProofFullBytes p32
      let b46 := batchedTurnProofM46Bytes p46
      let r32 := m32LayerSumcheckRounds p32
      let r46 := m46LayerSumcheckRounds p46
      let t32 := m32TurnTraceOpeningCount p32
      let t46 := m46TurnTraceOpeningCount p46
      if !(b46 < b32 && r46 < r32 && t46 < t32 && m46TurnExplicitActivationBytes p46 == 0) then
        IO.println s!"FAIL: M4.6 MoE did not strictly dominate M3.2b on Turn {idx + 1}"
        return 1
      IO.println s!"  MoE   T{idx + 1}: accept={ok46} | bytes: {b32} -> {b46} B | layerSC rounds: {r32} -> {r46} | traceOpenings: {t32} -> {t46} | clearAct={m46TurnExplicitActivationBytes p46} B -> PASS"
      ps32M := ps32Next
      st32M := st32Next
      ps46M := ps46Next
      st46M := st46Next
    | _, _ =>
      IO.println s!"FAIL: Unexpected refusal on honest MoE Turn {idx + 1}"
      return 1

  -- [6c] M4.6 Refusal Discipline (`refusedHandsOutNoProofM46`)
  let exhaustedBudget46 : BudgetState :=
    { st46D.budget with kvBlockUsedQueries := st46D.budget.kvBlockMaskBudget }
  let psEx46 : ProverStateM32 :=
    { ps46D with session := { ps46D.session with budget := exhaustedBudget46 } }
  let stEx46 : SessionStateM32 := { st46D with budget := exhaustedBudget46 }
  let (refV46, _) := proveTurnM46 s tables weights pwD psEx46 savedM46Turn savedM46Spans none macKey 4
  let (verRef46, _) := verifyTurnM46 s wcD stEx46 savedM46Turn savedM46Spans none macKey 4 refV46
  let (verAccEx46, _) := verifyTurnM46 s wcD stEx46 savedM46Turn savedM46Spans none macKey 4 (.accepted savedM46Proof)
  if turnVerdictM46Bytes refV46 != 0 || verRef46 || verAccEx46 then
    IO.println "FAIL: M4.6 refusal discipline check failed"
    return 1
  IO.println s!"\n[6c] M4.6 Refusal Discipline: bytes={turnVerdictM46Bytes refV46}, verifyRefused={verRef46}, verifyExhausted={verAccEx46} -> PASS"

  -- [6d] Attack 12: Cross-Layer RLC Tampering & Batched Trace PCS Opening Forgery
  IO.println "\n[6d] Attack 12 (Completing 12/12 Adversarial Rejection Suite)"
  -- 12a: Tamper with `crossLayerSumcheck.combinedClaim`
  let badCL12a : CrossLayerBatchProof :=
    { savedM46Proof.crossLayerSumcheck with
      combinedClaim := addE savedM46Proof.crossLayerSumcheck.combinedClaim oneE }
  let badProof12a : BatchedTurnProofM46 := { savedM46Proof with crossLayerSumcheck := badCL12a }
  let (ok12a, st12a) :=
    verifyTurnM46 s wcD savedM46StBefore savedM46Turn savedM46Spans none macKey 4 (.accepted badProof12a)
  -- 12b: Tamper with `crossLayerSumcheck.finalLayerEvalsA[0]`
  let badEvalA := savedM46Proof.crossLayerSumcheck.finalLayerEvalsA.set! 0
    (addE (savedM46Proof.crossLayerSumcheck.finalLayerEvalsA[0]!) oneE)
  let badCL12b : CrossLayerBatchProof :=
    { savedM46Proof.crossLayerSumcheck with finalLayerEvalsA := badEvalA }
  let badProof12b : BatchedTurnProofM46 := { savedM46Proof with crossLayerSumcheck := badCL12b }
  let (ok12b, st12b) :=
    verifyTurnM46 s wcD savedM46StBefore savedM46Turn savedM46Spans none macKey 4 (.accepted badProof12b)
  -- 12c: Tamper with `batchedTraceOpening.maskedCombinedRow[0]`
  let badComb12c := savedM46Proof.batchedTraceOpening.maskedCombinedRow.set! 0
    (addE (savedM46Proof.batchedTraceOpening.maskedCombinedRow[0]!) oneE)
  let badOpen12c : TraceOpeningProof :=
    { savedM46Proof.batchedTraceOpening with maskedCombinedRow := badComb12c }
  let badProof12c : BatchedTurnProofM46 := { savedM46Proof with batchedTraceOpening := badOpen12c }
  let (ok12c, st12c) :=
    verifyTurnM46 s wcD savedM46StBefore savedM46Turn savedM46Spans none macKey 4 (.accepted badProof12c)
  -- 12d: Tamper with `batchedTraceOpening.colOpening.codewordColLeaves[0][0]`
  let leaf12 := savedM46Proof.batchedTraceOpening.colOpening.codewordColLeaves[0]!
  let badLeaf12 := leaf12.set! 0 (addF (leaf12[0]!) 1)
  let badCol12d : ZKRSColOpening :=
    { savedM46Proof.batchedTraceOpening.colOpening with
      codewordColLeaves := savedM46Proof.batchedTraceOpening.colOpening.codewordColLeaves.set! 0 badLeaf12 }
  let badOpen12d : TraceOpeningProof :=
    { savedM46Proof.batchedTraceOpening with colOpening := badCol12d }
  let badProof12d : BatchedTurnProofM46 := { savedM46Proof with batchedTraceOpening := badOpen12d }
  let (ok12d, st12d) :=
    verifyTurnM46 s wcD savedM46StBefore savedM46Turn savedM46Spans none macKey 4 (.accepted badProof12d)
  let ok12 := ok12a || ok12b || ok12c || ok12d
  let unchanged12 :=
    st12a.turnsVerified == savedM46StBefore.turnsVerified &&
    st12b.turnsVerified == savedM46StBefore.turnsVerified &&
    st12c.turnsVerified == savedM46StBefore.turnsVerified &&
    st12d.turnsVerified == savedM46StBefore.turnsVerified
  IO.println s!"  Attack 12 (Cross-Layer RLC & Batched Trace PCS forgery): accept={ok12} (badRLC={ok12a}, badEval={ok12b}, badComb={ok12c}, badLeaf={ok12d}), stateUnchanged={unchanged12} -> {if !ok12 && unchanged12 then "REJECTED (PASS)" else "FAIL"}"
  if ok12 || !unchanged12 then return 1

  IO.println "\nALL MILESTONE 4.6 TESTS PASSED (Live Dense GQA + Hidden MoE + Refusal Discipline + 12/12 Adversarial Rejections)!"
  return 0

/-! ## 7. Milestone 4.7a End-to-End Live Test (Explicit LSM Re-Blinding, 5-Turn Binary Merges + Attack 13a) -/

def runM47aTests : IO UInt32 := do
  IO.println "\n================================================================================"
  IO.println "MILESTONE 4.7a: FLAGSHIP END-TO-END LIVE TEST (Explicit LSM Re-Blinding, N -> inf)"
  IO.println "================================================================================"
  let s : Settings := { mkSettings with positions := 32 }
  let tables := mkTables 32 4
  let weights := mkWeights s
  let macKey := "kv-prove-m47a-test-mac-key".toUTF8
  let extInputs : Array (Array Nat) := #[#[1, 2], #[3, 4], #[5, 6], #[7, 8], #[9, 10]]
  let q : Nat := 4
  let d0 : Nat := s.layers * 2 * 4 * s.keyValueWidth

  -- Generate 5 honest Dense GQA turns (exercising binary LSM merges at Turn 2 & Turn 4!)
  let mut genKV := KVCache.empty s.layers
  let mut denseTurns : Array Turn := #[]
  for idx in List.range extInputs.size do
    match generateGreedyTurn s tables weights genKV extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: generateGreedyTurn (Dense M4.7a) failed on turn {idx + 1}"
      return 1
    | some (turn, nextKV) =>
      denseTurns := denseTurns.push turn
      genKV := nextKV
  let (wcD, pwD) := commitZKRSWeights s weights 24

  -- [7a] 5-Turn Dense GQA with Explicit LSM Re-Blinding (merges at T2 & T4!)
  IO.println "\n[7a] Dense GQA (L=2, d=8, 5 turns, q=4): Live M4.7a Explicit LSM Re-Blinding"
  let mut ps47D := ProverStateM47a.init s wcD d0 q
  let mut st47D := SessionStateM47a.init wcD.root d0 q
  let mut savedT2Proof : ReblindedTurnProofM47a := default
  let mut savedT2StBefore : SessionStateM47a := st47D
  let mut savedT2Turn : Turn := default
  let mut savedT2Spans : Array PolicySpan := #[]
  let mut totalReblindMaskSymsD : Nat := 0
  let mut totalMergesD : Nat := 0
  for idx in List.range denseTurns.size do
    let turn := denseTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (v47, psNext) := proveTurnM47a s tables weights pwD ps47D turn spans none macKey q
    match v47 with
    | .accepted p47 =>
      let (ok47, stNext) := verifyTurnM47a s wcD st47D turn spans none macKey q v47
      if !ok47 || m47aTurnExplicitActivationBytes p47 != 0 then
        IO.println s!"FAIL: Dense M4.7a verification failed on Turn {idx + 1}"
        return 1
      if idx == 1 then
        savedT2Proof := p47
        savedT2StBefore := st47D
        savedT2Turn := turn
        savedT2Spans := spans
      totalReblindMaskSymsD := totalReblindMaskSymsD + m47aKVMaskSymbols p47
      totalMergesD := totalMergesD + p47.lsmMergeProofs.size
      let staticPerTurn := (denseTurns.size - 1) * q
      IO.println s!"  Dense T{idx + 1}: accept={ok47} | merges={p47.lsmMergeProofs.size} | activeLevels={p47.activeLSMLevels.toList} | maskSyms(stat->reb)={staticPerTurn}->{m47aKVMaskSymbols p47} | proof={reblindedTurnProofM47aBytes p47} B | clearAct={m47aTurnExplicitActivationBytes p47} B -> PASS"
      ps47D := psNext
      st47D := stNext
    | .refusedEmpty =>
      IO.println s!"FAIL: Unexpected refusal on honest Dense M4.7a Turn {idx + 1}"
      return 1
  if totalMergesD != 3 || st47D.lsmState.blocks.size != 2 then
    IO.println s!"FAIL: Expected 3 binary LSM merges (T2:1, T4:2) and 2 active blocks after T5, got merges={totalMergesD}, blocks={st47D.lsmState.blocks.size}"
    return 1
  IO.println s!"  Dense 5-turn summary: totalMerges={totalMergesD} (T2:1, T4:2), staticMaskSyms={staticTotalMaskSymbols 5 q}, reblindMaskSyms={totalReblindMaskSymsD} -> PASS"

  -- [7b] 5-Turn Hidden MoE with Explicit LSM Re-Blinding (merges at T2 & T4!)
  IO.println "\n[7b] Hidden MoE (L=2, experts=2, 5 turns, q=4): Live M4.7a Explicit LSM Re-Blinding"
  let sMoE : Settings := { s with experts := 2, expertHidden := 8 }
  let mkMoELw (l seed : Nat) : LayerWeights :=
    let isMix := sMoE.isMixture l
    let shH := if isMix then sMoE.expertHidden else sMoE.hidden
    { query := mkMatrix sMoE.width sMoE.queryWidth (seed + 10)
      key := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 20)
      value := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 30)
      output := mkMatrix sMoE.queryWidth sMoE.width (seed + 40)
      shared := mkGatedWeights sMoE.width shH (seed + 50)
      router := if isMix then mkMatrix sMoE.width sMoE.experts (seed + 60) else #[]
      routed := if isMix then
          tabulate sMoE.experts fun e =>
            mkGatedWeights sMoE.width sMoE.expertHidden (seed + 70 + e * 10)
        else #[] }
  let weightsMoE : Weights :=
    { embedding := mkMatrix sMoE.vocabulary sMoE.width 1
      perLayer := tabulate sMoE.layers fun l => mkMoELw l (100 * (l + 1))
      head := mkMatrix sMoE.width sMoE.vocabulary 999 }
  let mut genKVMoE := KVCache.empty sMoE.layers
  let mut moeTurns : Array Turn := #[]
  for idx in List.range extInputs.size do
    match generateGreedyTurn sMoE tables weightsMoE genKVMoE extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: generateGreedyTurn (MoE M4.7a) failed on turn {idx + 1}"
      return 1
    | some (turn, nextKV) =>
      moeTurns := moeTurns.push turn
      genKVMoE := nextKV
  let (wcM, pwM) := commitZKRSWeights sMoE weightsMoE 24
  let mut ps47M := ProverStateM47a.init sMoE wcM d0 q
  let mut st47M := SessionStateM47a.init wcM.root d0 q
  let mut totalMergesM : Nat := 0
  for idx in List.range moeTurns.size do
    let turn := moeTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (v47, psNext) := proveTurnM47a sMoE tables weightsMoE pwM ps47M turn spans none macKey q
    match v47 with
    | .accepted p47 =>
      let (ok47, stNext) := verifyTurnM47a sMoE wcM st47M turn spans none macKey q v47
      let ls1 := p47.coreProof.layerSummaries.getD 1 default
      if !ok47 || !ls1.isMixture || ls1.moeSelectorSlice.isNone || m47aTurnExplicitActivationBytes p47 != 0 then
        IO.println s!"FAIL: MoE M4.7a verification failed on Turn {idx + 1}"
        return 1
      totalMergesM := totalMergesM + p47.lsmMergeProofs.size
      IO.println s!"  MoE   T{idx + 1}: accept={ok47} | merges={p47.lsmMergeProofs.size} | activeLevels={p47.activeLSMLevels.toList} | maskSyms={m47aKVMaskSymbols p47} | proof={reblindedTurnProofM47aBytes p47} B | clearAct={m47aTurnExplicitActivationBytes p47} B -> PASS"
      ps47M := psNext
      st47M := stNext
    | .refusedEmpty =>
      IO.println s!"FAIL: Unexpected refusal on honest MoE M4.7a Turn {idx + 1}"
      return 1
  if totalMergesM != 3 || st47M.lsmState.blocks.size != 2 then
    IO.println s!"FAIL: Expected 3 binary LSM merges on MoE, got {totalMergesM}"
    return 1

  -- [7c] M4.7a Refusal Discipline (`refusedHandsOutNoProofM47a`)
  let stEx47 : SessionStateM47a := { st47D with leafTableUsedBatches := st47D.leafTableMaxBatches }
  let psEx47 : ProverStateM47a := { ps47D with session := stEx47 }
  let (refV47, _) := proveTurnM47a s tables weights pwD psEx47 savedT2Turn savedT2Spans none macKey q
  let (verRef47, _) := verifyTurnM47a s wcD stEx47 savedT2Turn savedT2Spans none macKey q refV47
  let (verAccEx47, _) := verifyTurnM47a s wcD stEx47 savedT2Turn savedT2Spans none macKey q (.accepted savedT2Proof)
  if turnVerdictM47aBytes refV47 != 0 || verRef47 || verAccEx47 then
    IO.println "FAIL: M4.7a refusal discipline check failed"
    return 1
  IO.println s!"\n[7c] M4.7a Refusal Discipline: bytes={turnVerdictM47aBytes refV47}, verifyRefused={verRef47}, verifyExhausted={verAccEx47} -> PASS"

  -- [7d] Attack 13a: Stale-Mask Reuse & Forged LSM Merge Consistency Proof (13/13 Rejections!)
  IO.println "\n[7d] Attack 13a (Completing 13/13 Adversarial Rejection Suite)"
  let mp0 := savedT2Proof.lsmMergeProofs[0]!
  -- 13a-i: Stale-mask reuse (non-zero `usedQueries` on merged block instead of fresh `0`)
  let badMp1 := { mp0 with mergedBlock := { mp0.mergedBlock with usedQueries := q } }
  let badP1 := { savedT2Proof with lsmMergeProofs := #[badMp1] }
  let (ok13a1, st13a1) :=
    verifyTurnM47a s wcD savedT2StBefore savedT2Turn savedT2Spans none macKey q (.accepted badP1)
  -- 13a-ii: Forged LSM merge payload evaluation (`maskedEvalMerged` tampered)
  let badMp2 := { mp0 with maskedEvalMerged := addE mp0.maskedEvalMerged oneE }
  let badP2 := { savedT2Proof with lsmMergeProofs := #[badMp2] }
  let (ok13a2, st13a2) :=
    verifyTurnM47a s wcD savedT2StBefore savedT2Turn savedT2Spans none macKey q (.accepted badP2)
  -- 13a-iii: Forged LSM merge RS codeword column leaf
  let mLeaf := mp0.mergedOpening.codewordColLeaves[0]!
  let badMLeaf := mLeaf.set! 0 (addF (mLeaf[0]!) 1)
  let badMOpen : ZKRSColOpening :=
    { mp0.mergedOpening with
      codewordColLeaves := mp0.mergedOpening.codewordColLeaves.set! 0 badMLeaf }
  let badMp3 := { mp0 with mergedOpening := badMOpen }
  let badP3 := { savedT2Proof with lsmMergeProofs := #[badMp3] }
  let (ok13a3, st13a3) :=
    verifyTurnM47a s wcD savedT2StBefore savedT2Turn savedT2Spans none macKey q (.accepted badP3)
  -- 13a-iv: Dropped LSM merge proof on a carry-chain merge turn
  let badP4 := { savedT2Proof with lsmMergeProofs := #[] }
  let (ok13a4, st13a4) :=
    verifyTurnM47a s wcD savedT2StBefore savedT2Turn savedT2Spans none macKey q (.accepted badP4)
  let ok13a := ok13a1 || ok13a2 || ok13a3 || ok13a4
  let unchanged13a :=
    st13a1.turnsVerified == savedT2StBefore.turnsVerified &&
    st13a2.turnsVerified == savedT2StBefore.turnsVerified &&
    st13a3.turnsVerified == savedT2StBefore.turnsVerified &&
    st13a4.turnsVerified == savedT2StBefore.turnsVerified
  IO.println s!"  Attack 13a (Stale-mask reuse & forged LSM merge proof): accept={ok13a} (staleMask={ok13a1}, badPayload={ok13a2}, badLeaf={ok13a3}, droppedMerge={ok13a4}), stateUnchanged={unchanged13a} -> {if !ok13a && unchanged13a then "REJECTED (PASS)" else "FAIL"}"
  if ok13a || !unchanged13a then return 1

  IO.println "\nALL MILESTONE 4.7a TESTS PASSED (5-Turn Dense GQA + 5-Turn Hidden MoE + Binary LSM Merges + Refusal Discipline + 13/13 Adversarial Rejections)!"
  return 0


/-! ## 8. Milestone 4.7b — Live Flagship End-to-End Tests (M4.6 vs. M4.7b + Attack 13b) -/

def runM47bTests : IO UInt32 := do
  IO.println "\n================================================================================"
  IO.println "MILESTONE 4.7b LIVE FLAGSHIP TEST SUITE (Virtualized Residuals + (K, V) Dedup)"
  IO.println "================================================================================"
  let s := mkSettings
  let tables := mkTables 16 4
  let weights := mkWeights s
  let macKey : ByteArray := blake2bHash "KVProve/TestKey" "m47b-test-mac-key".toUTF8
  let extInputs : Array (Array Nat) := #[#[1, 2], #[3, 4]]

  let mut genKV := KVCache.empty s.layers
  let mut honestTurns : Array Turn := #[]
  for idx in List.range extInputs.size do
    match generateGreedyTurn s tables weights genKV extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: M4.7b Dense generation failed at Turn {idx + 1}"
      return 1
    | some (turn, kvNext) =>
      honestTurns := honestTurns.push turn
      genKV := kvNext

  let (wcD, pwD) := commitZKRSWeights s weights 24

  -- [7a] Dense GQA: Live Side-by-Side M4.6 (Before) vs. M4.7b (After)
  IO.println "\n[7a] Dense GQA (L=2, d=8): Live M4.6 (Before) vs. M4.7b (After)"
  let mut ps46D := ProverStateM32.init s wcD 4 4
  let mut st46D := SessionStateM32.init wcD.root 4 4
  let mut ps47D := ProverStateM32.init s wcD 4 4
  let mut st47D := SessionStateM32.init wcD.root 4 4
  let mut savedM47Proof : VirtualTurnProofM47b := default
  let mut savedM47StBefore : SessionStateM32 := st47D
  let mut savedM47Turn : Turn := default
  let mut savedM47Spans : Array PolicySpan := #[]
  let mut savedTurn0KVCommit : ZKRSRowCommitment := default
  for idx in List.range honestTurns.size do
    let turn := honestTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (v46, ps46Next) := proveTurnM46 s tables weights pwD ps46D turn spans none macKey 4
    let (v47, ps47Next) := proveTurnM47b s tables weights pwD ps47D turn spans none macKey 4
    match v46, v47 with
    | .accepted p46, .accepted p47 =>
      let (ok46, st46Next) := verifyTurnM46 s wcD st46D turn spans none macKey 4 v46
      let (ok47, st47Next) := verifyTurnM47b s wcD st47D turn spans none macKey 4 v47
      if !ok46 || !ok47 then
        IO.println s!"FAIL: Dense M4.7b/M4.6 verification failed on Turn {idx + 1} (ok46={ok46}, ok47={ok47})"
        return 1
      let rows46 := m46TraceRowsCommitted p46
      let rows47 := m47bTraceRowsCommitted p47
      let elems46 := m46TraceElemsCommitted p46
      let elems47 := m47bTraceElemsCommitted p47
      let b46 := batchedTurnProofM46Bytes p46
      let b47 := virtualTurnProofM47bBytes p47
      if !(rows47 < rows46 && elems47 < elems46 && m47bTurnExplicitActivationBytes p47 == 0) then
        IO.println s!"FAIL: M4.7b Dense did not strictly reduce committed trace rows/elems on Turn {idx + 1}"
        return 1
      if idx == 0 then
        savedTurn0KVCommit := p47.newKVCommit
      if idx == 1 then
        savedM47Proof := p47
        savedM47StBefore := st47D
        savedM47Turn := turn
        savedM47Spans := spans
      IO.println s!"  Dense T{idx + 1}: accept={ok47} | traceRows: {rows46} -> {rows47} | traceElems: {elems46} -> {elems47} | proofBytes: {b46} -> {b47} B | clearAct={m47bTurnExplicitActivationBytes p47} B -> PASS"
      ps46D := ps46Next
      st46D := st46Next
      ps47D := ps47Next
      st47D := st47Next
    | _, _ =>
      IO.println s!"FAIL: Unexpected refusal on honest Dense Turn {idx + 1}"
      return 1

  -- [7b] Hidden MoE: Live Side-by-Side M4.6 (Before) vs. M4.7b (After)
  IO.println "\n[7b] Hidden MoE (L=2, experts=2): Live M4.6 (Before) vs. M4.7b (After)"
  let sMoE : Settings := { s with experts := 2, expertHidden := 8 }
  let mkMoELw (l seed : Nat) : LayerWeights :=
    let isMix := sMoE.isMixture l
    let shH := if isMix then sMoE.expertHidden else sMoE.hidden
    { query := mkMatrix sMoE.width sMoE.queryWidth (seed + 10)
      key := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 20)
      value := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 30)
      output := mkMatrix sMoE.queryWidth sMoE.width (seed + 40)
      shared := mkGatedWeights sMoE.width shH (seed + 50)
      router := if isMix then mkMatrix sMoE.width sMoE.experts (seed + 60) else #[]
      routed := if isMix then
          tabulate sMoE.experts fun e =>
            mkGatedWeights sMoE.width sMoE.expertHidden (seed + 70 + e * 10)
        else #[] }
  let weightsMoE : Weights :=
    { embedding := mkMatrix sMoE.vocabulary sMoE.width 1
      perLayer := tabulate sMoE.layers fun l => mkMoELw l (100 * (l + 1))
      head := mkMatrix sMoE.width sMoE.vocabulary 999 }
  let mut genKVMoE := KVCache.empty sMoE.layers
  let mut moeTurns : Array Turn := #[]
  for idx in List.range 2 do
    match generateGreedyTurn sMoE tables weightsMoE genKVMoE extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: MoE M4.7b generation failed at Turn {idx + 1}"
      return 1
    | some (turn, kvNext) =>
      moeTurns := moeTurns.push turn
      genKVMoE := kvNext
  let (wcM, pwM) := commitZKRSWeights sMoE weightsMoE 24
  let mut ps46M := ProverStateM32.init sMoE wcM 4 4
  let mut st46M := SessionStateM32.init wcM.root 4 4
  let mut ps47M := ProverStateM32.init sMoE wcM 4 4
  let mut st47M := SessionStateM32.init wcM.root 4 4
  for idx in List.range moeTurns.size do
    let turn := moeTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (v46, ps46Next) := proveTurnM46 sMoE tables weightsMoE pwM ps46M turn spans none macKey 4
    let (v47, ps47Next) := proveTurnM47b sMoE tables weightsMoE pwM ps47M turn spans none macKey 4
    match v46, v47 with
    | .accepted p46, .accepted p47 =>
      let (ok46, st46Next) := verifyTurnM46 sMoE wcM st46M turn spans none macKey 4 v46
      let (ok47, st47Next) := verifyTurnM47b sMoE wcM st47M turn spans none macKey 4 v47
      let ls1 := p47.layerSummaries.getD 1 default
      if !ok46 || !ok47 || !ls1.isMixture || ls1.moeSelectorSlice.isNone then
        IO.println s!"FAIL: MoE M4.7b verification failed on Turn {idx + 1}"
        return 1
      let rows46 := m46TraceRowsCommitted p46
      let rows47 := m47bTraceRowsCommitted p47
      let elems46 := m46TraceElemsCommitted p46
      let elems47 := m47bTraceElemsCommitted p47
      let b46 := batchedTurnProofM46Bytes p46
      let b47 := virtualTurnProofM47bBytes p47
      if !(rows47 < rows46 && elems47 < elems46 && m47bTurnExplicitActivationBytes p47 == 0) then
        IO.println s!"FAIL: M4.7b MoE did not strictly reduce committed trace rows/elems on Turn {idx + 1}"
        return 1
      IO.println s!"  MoE   T{idx + 1}: accept={ok47} | traceRows: {rows46} -> {rows47} | traceElems: {elems46} -> {elems47} | proofBytes: {b46} -> {b47} B | clearAct={m47bTurnExplicitActivationBytes p47} B -> PASS"
      ps46M := ps46Next
      st46M := st46Next
      ps47M := ps47Next
      st47M := st47Next
    | _, _ =>
      IO.println s!"FAIL: Unexpected refusal on honest MoE Turn {idx + 1}"
      return 1

  -- [7c] M4.7b Refusal Discipline (`refusedHandsOutNoProofM47b`)
  let exhaustedBudget47 : BudgetState :=
    { st47D.budget with kvBlockUsedQueries := st47D.budget.kvBlockMaskBudget }
  let psEx47 : ProverStateM32 :=
    { ps47D with session := { ps47D.session with budget := exhaustedBudget47 } }
  let stEx47 : SessionStateM32 := { st47D with budget := exhaustedBudget47 }
  let (refV47, _) := proveTurnM47b s tables weights pwD psEx47 savedM47Turn savedM47Spans none macKey 4
  let (verRef47, _) := verifyTurnM47b s wcD stEx47 savedM47Turn savedM47Spans none macKey 4 refV47
  let (verAccEx47, _) := verifyTurnM47b s wcD stEx47 savedM47Turn savedM47Spans none macKey 4 (.accepted savedM47Proof)
  if turnVerdictM47bBytes refV47 != 0 || verRef47 || verAccEx47 then
    IO.println "FAIL: M4.7b refusal discipline check failed"
    return 1
  IO.println s!"\n[7c] M4.7b Refusal Discipline: bytes={turnVerdictM47bBytes refV47}, verifyRefused={verRef47}, verifyExhausted={verAccEx47} -> PASS"

  -- [7d] Attack 13b: Forged Virtual Residual Sum & Cross-Commitment (K, V) Substitution
  IO.println "\n[7d] Attack 13b (Completing 13/13 Adversarial Rejection Suite)"
  let ls0 := savedM47Proof.layerSummaries[0]!
  -- 13b-1: Forge `virtualResidualClaim.layerOutEval` (violating `layerOutEval = attnIn + attnOut + ffnOut`)
  let badVR1 : VirtualResidualClaim :=
    { ls0.virtualResidualClaim with layerOutEval := addE ls0.virtualResidualClaim.layerOutEval oneE }
  let badProof13a : VirtualTurnProofM47b :=
    { savedM47Proof with
      layerSummaries := savedM47Proof.layerSummaries.set! 0 { ls0 with virtualResidualClaim := badVR1 } }
  let (ok13a, st13a) :=
    verifyTurnM47b s wcD savedM47StBefore savedM47Turn savedM47Spans none macKey 4 (.accepted badProof13a)
  -- 13b-2: Forge `virtualResidualClaim.attnOutEval` & `layerOutEval` together (passes sum equation,
  --        but violates Trace PCS `claimedEvals` binding!)
  let badVR2 : VirtualResidualClaim :=
    { ls0.virtualResidualClaim with
      attnOutEval := addE ls0.virtualResidualClaim.attnOutEval oneE
      layerOutEval := addE ls0.virtualResidualClaim.layerOutEval oneE }
  let badProof13b : VirtualTurnProofM47b :=
    { savedM47Proof with
      layerSummaries := savedM47Proof.layerSummaries.set! 0 { ls0 with virtualResidualClaim := badVR2 } }
  let (ok13b, st13b) :=
    verifyTurnM47b s wcD savedM47StBefore savedM47Turn savedM47Spans none macKey 4 (.accepted badProof13b)
  -- 13b-3: Tamper with `kvCrossCommitEval.kEval` (cross-commitment K evaluation forgery)
  let badKC3 : KVCrossCommitClaim :=
    { ls0.kvCrossCommitEval with kEval := addE ls0.kvCrossCommitEval.kEval oneE }
  let badProof13c : VirtualTurnProofM47b :=
    { savedM47Proof with
      layerSummaries := savedM47Proof.layerSummaries.set! 0 { ls0 with kvCrossCommitEval := badKC3 } }
  let (ok13c, st13c) :=
    verifyTurnM47b s wcD savedM47StBefore savedM47Turn savedM47Spans none macKey 4 (.accepted badProof13c)
  -- 13b-4: Swap `newKVCommit` with Turn 0's `ZKRSRowCommitment` (cross-commitment substitution
  --        between `C_trace` and `newKVCommit`!)
  let badProof13d : VirtualTurnProofM47b :=
    { savedM47Proof with newKVCommit := savedTurn0KVCommit }
  let (ok13d, st13d) :=
    verifyTurnM47b s wcD savedM47StBefore savedM47Turn savedM47Spans none macKey 4 (.accepted badProof13d)
  let ok13 := ok13a || ok13b || ok13c || ok13d
  let unchanged13 :=
    st13a.turnsVerified == savedM47StBefore.turnsVerified &&
    st13b.turnsVerified == savedM47StBefore.turnsVerified &&
    st13c.turnsVerified == savedM47StBefore.turnsVerified &&
    st13d.turnsVerified == savedM47StBefore.turnsVerified
  IO.println s!"  Attack 13b (Forged virtual residual & cross-commit (K,V) substitution): accept={ok13} (badSum={ok13a}, badBind={ok13b}, badKEval={ok13c}, swapKVCommit={ok13d}), stateUnchanged={unchanged13} -> {if !ok13 && unchanged13 then "REJECTED (PASS)" else "FAIL"}"
  if ok13 || !unchanged13 then return 1

  IO.println "\nALL MILESTONE 4.7b TESTS PASSED (Live Dense GQA + Hidden MoE + Refusal Discipline + 13/13 Adversarial Rejections)!"
  return 0

/-- **Milestone 4.8 Live Flagship End-to-End Test Suite (`runM48Tests`):**
    1. Live side-by-side M4.7b (Before) vs. M4.8 (After) on Dense GQA (`L=2, d=8`):
       prints exact before→after KV openings (`L -> 1`), LogUp tables (`6*L -> 4`),
       committed trace rows/elems, proof bytes, and `clearAct = 0 B`.
    2. Live side-by-side M4.7b vs. M4.8 on Hidden MoE (`L=2, experts=2`).
    3. M4.8 Refusal Discipline (`refusedHandsOutNoProofM48`: 0 wire bytes on exhausted budget).
    4. **Attack 14** (Cross-Layer Batched KV Opening RLC forgery & Global Pooled LogUp table
       tampering) → **14/14 adversarial rejections!** -/
def runM48Tests : IO UInt32 := do
  IO.println "\n================================================================================"
  IO.println "MILESTONE 4.8 LIVE FLAGSHIP SUITE (Cross-Layer KV Batch + Native-F Single-Limb & Global LogUp)"
  IO.println "================================================================================"
  let s := mkSettings
  let tables := mkTables 16 4
  let weights := mkWeights s
  let macKey : ByteArray := blake2bHash "KVProve/TestKey" "m48-test-mac-key".toUTF8
  let extInputs : Array (Array Nat) := #[#[1, 2], #[3, 4]]

  let mut genKV := KVCache.empty s.layers
  let mut honestTurns : Array Turn := #[]
  for idx in List.range extInputs.size do
    match generateGreedyTurn s tables weights genKV extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: M4.8 Dense generation failed at Turn {idx + 1}"
      return 1
    | some (turn, kvNext) =>
      honestTurns := honestTurns.push turn
      genKV := kvNext

  let (wcD, pwD) := commitZKRSWeights s weights 24

  -- [8a] Dense GQA: Live Side-by-Side M4.7b (Before) vs. M4.8 (After)
  IO.println "\n[8a] Dense GQA (L=2, d=8): Live M4.7b (Before) vs. M4.8 (After)"
  let mut ps47D := ProverStateM32.init s wcD 4 4
  let mut st47D := SessionStateM32.init wcD.root 4 4
  let mut ps48D := ProverStateM32.init s wcD 4 4
  let mut st48D := SessionStateM32.init wcD.root 4 4
  let mut savedM48Proof : BatchedTurnProofM48 := default
  let mut savedM48StBefore : SessionStateM32 := st48D
  let mut savedM48Turn : Turn := default
  let mut savedM48Spans : Array PolicySpan := #[]
  for idx in List.range honestTurns.size do
    let turn := honestTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (v47, ps47Next) := proveTurnM47b s tables weights pwD ps47D turn spans none macKey 4
    let (v48, ps48Next) := proveTurnM48 s tables weights pwD ps48D turn spans none macKey 4
    match v47, v48 with
    | .accepted p47, .accepted p48 =>
      let (ok47, st47Next) := verifyTurnM47b s wcD st47D turn spans none macKey 4 v47
      let (ok48, st48Next) := verifyTurnM48 s wcD st48D turn spans none macKey 4 v48
      if !ok47 || !ok48 then
        IO.println s!"FAIL: Dense M4.8/M4.7b verification failed on Turn {idx + 1} (ok47={ok47}, ok48={ok48})"
        return 1
      let kv47 := m47bKVOpeningCount p47
      let kv48 := m48KVOpeningCount p48
      let log47 := 6 * s.layers
      let log48 := m48LogUpTableCount p48
      let rows47 := m47bTraceRowsCommitted p47
      let rows48 := m48TraceRowsCommitted p48
      let b47 := virtualTurnProofM47bBytes p47
      let b48 := batchedTurnProofM48Bytes p48
      if !(kv48 < kv47 && log48 < log47 && rows48 < rows47 && m48TurnExplicitActivationBytes p48 == 0) then
        IO.println s!"FAIL: M4.8 Dense did not strictly improve KV openings/LogUp/traceRows on Turn {idx + 1}"
        return 1
      if idx == 1 then
        savedM48Proof := p48
        savedM48StBefore := st48D
        savedM48Turn := turn
        savedM48Spans := spans
      IO.println s!"  Dense T{idx + 1}: accept={ok48} | kvOpenings: {kv47} -> {kv48} | logupTables: {log47} -> {log48} | traceRows: {rows47} -> {rows48} | proofBytes: {b47} -> {b48} B | clearAct={m48TurnExplicitActivationBytes p48} B -> PASS"
      ps47D := ps47Next
      st47D := st47Next
      ps48D := ps48Next
      st48D := st48Next
    | _, _ =>
      IO.println s!"FAIL: Unexpected refusal on honest Dense Turn {idx + 1}"
      return 1

  -- [8b] Hidden MoE: Live Side-by-Side M4.7b (Before) vs. M4.8 (After)
  IO.println "\n[8b] Hidden MoE (L=2, experts=2): Live M4.7b (Before) vs. M4.8 (After)"
  let sMoE : Settings := { s with experts := 2, expertHidden := 8 }
  let mkMoELw (l seed : Nat) : LayerWeights :=
    let isMix := sMoE.isMixture l
    let shH := if isMix then sMoE.expertHidden else sMoE.hidden
    { query := mkMatrix sMoE.width sMoE.queryWidth (seed + 10)
      key := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 20)
      value := mkMatrix sMoE.width sMoE.keyValueWidth (seed + 30)
      output := mkMatrix sMoE.queryWidth sMoE.width (seed + 40)
      shared := mkGatedWeights sMoE.width shH (seed + 50)
      router := if isMix then mkMatrix sMoE.width sMoE.experts (seed + 60) else #[]
      routed := if isMix then
          tabulate sMoE.experts fun e =>
            mkGatedWeights sMoE.width sMoE.expertHidden (seed + 70 + e * 10)
        else #[] }
  let weightsMoE : Weights :=
    { embedding := mkMatrix sMoE.vocabulary sMoE.width 1
      perLayer := tabulate sMoE.layers fun l => mkMoELw l (100 * (l + 1))
      head := mkMatrix sMoE.width sMoE.vocabulary 999 }
  let mut genKVMoE := KVCache.empty sMoE.layers
  let mut moeTurns : Array Turn := #[]
  for idx in List.range 2 do
    match generateGreedyTurn sMoE tables weightsMoE genKVMoE extInputs[idx]! 2 with
    | none =>
      IO.println s!"FAIL: MoE M4.8 generation failed at Turn {idx + 1}"
      return 1
    | some (turn, kvNext) =>
      moeTurns := moeTurns.push turn
      genKVMoE := kvNext
  let (wcM, pwM) := commitZKRSWeights sMoE weightsMoE 24
  let mut ps47M := ProverStateM32.init sMoE wcM 4 4
  let mut st47M := SessionStateM32.init wcM.root 4 4
  let mut ps48M := ProverStateM32.init sMoE wcM 4 4
  let mut st48M := SessionStateM32.init wcM.root 4 4
  for idx in List.range moeTurns.size do
    let turn := moeTurns[idx]!
    let spans : Array PolicySpan := (PolicySpan.allExact turn.modelOutput.size).toArray
    let (v47, ps47Next) := proveTurnM47b sMoE tables weightsMoE pwM ps47M turn spans none macKey 4
    let (v48, ps48Next) := proveTurnM48 sMoE tables weightsMoE pwM ps48M turn spans none macKey 4
    match v47, v48 with
    | .accepted p47, .accepted p48 =>
      let (ok47, st47Next) := verifyTurnM47b sMoE wcM st47M turn spans none macKey 4 v47
      let (ok48, st48Next) := verifyTurnM48 sMoE wcM st48M turn spans none macKey 4 v48
      let ls1 := p48.layerSummaries.getD 1 default
      if !ok47 || !ok48 || !ls1.isMixture || ls1.moeSelectorSlice.isNone then
        IO.println s!"FAIL: MoE M4.8 verification failed on Turn {idx + 1}"
        return 1
      let kv47 := m47bKVOpeningCount p47
      let kv48 := m48KVOpeningCount p48
      let log47 := 6 * sMoE.layers
      let log48 := m48LogUpTableCount p48
      let rows47 := m47bTraceRowsCommitted p47
      let rows48 := m48TraceRowsCommitted p48
      let b47 := virtualTurnProofM47bBytes p47
      let b48 := batchedTurnProofM48Bytes p48
      if !(kv48 < kv47 && log48 < log47 && rows48 < rows47 && m48TurnExplicitActivationBytes p48 == 0) then
        IO.println s!"FAIL: M4.8 MoE did not strictly improve KV openings/LogUp/traceRows on Turn {idx + 1}"
        return 1
      IO.println s!"  MoE   T{idx + 1}: accept={ok48} | kvOpenings: {kv47} -> {kv48} | logupTables: {log47} -> {log48} | traceRows: {rows47} -> {rows48} | proofBytes: {b47} -> {b48} B | clearAct={m48TurnExplicitActivationBytes p48} B -> PASS"
      ps47M := ps47Next
      st47M := st47Next
      ps48M := ps48Next
      st48M := st48Next
    | _, _ =>
      IO.println s!"FAIL: Unexpected refusal on honest MoE Turn {idx + 1}"
      return 1

  -- [8c] M4.8 Refusal Discipline (`refusedHandsOutNoProofM48`)
  let exhaustedBudget48 : BudgetState :=
    { st48D.budget with kvBlockUsedQueries := st48D.budget.kvBlockMaskBudget }
  let psEx48 : ProverStateM32 :=
    { ps48D with session := { ps48D.session with budget := exhaustedBudget48 } }
  let stEx48 : SessionStateM32 := { st48D with budget := exhaustedBudget48 }
  let (refV48, _) := proveTurnM48 s tables weights pwD psEx48 savedM48Turn savedM48Spans none macKey 4
  let (verRef48, _) := verifyTurnM48 s wcD stEx48 savedM48Turn savedM48Spans none macKey 4 refV48
  let (verAccEx48, _) := verifyTurnM48 s wcD stEx48 savedM48Turn savedM48Spans none macKey 4 (.accepted savedM48Proof)
  if turnVerdictM48Bytes refV48 != 0 || verRef48 || verAccEx48 then
    IO.println "FAIL: M4.8 refusal discipline check failed"
    return 1
  IO.println s!"\n[8c] M4.8 Refusal Discipline: bytes={turnVerdictM48Bytes refV48}, verifyRefused={verRef48}, verifyExhausted={verAccEx48} -> PASS"

  -- [8d] Attack 14: Cross-Layer Batched KV Opening RLC Forgery & Global Pooled LogUp Table Tampering
  IO.println "\n[8d] Attack 14 (Completing 14/14 Adversarial Rejection Suite)"
  -- 14-1: Forge `crossLayerKVOpening.pastMaskedCombinedRow[0]` (RLC-folded past-KV RS codeword forgery)
  let oldPastRow := savedM48Proof.crossLayerKVOpening.pastMaskedCombinedRow
  let badPastRow := oldPastRow.set! 0 (addE (oldPastRow.getD 0 zeroE) oneE)
  let badProof14a : BatchedTurnProofM48 :=
    { savedM48Proof with
      crossLayerKVOpening := { savedM48Proof.crossLayerKVOpening with pastMaskedCombinedRow := badPastRow } }
  let (ok14a, st14a) :=
    verifyTurnM48 s wcD savedM48StBefore savedM48Turn savedM48Spans none macKey 4 (.accepted badProof14a)
  -- 14-2: Forge `crossLayerKVOpening.newKVMaskedCombinedRow[0]` (RLC-folded new-KV RS codeword forgery)
  let oldNewRow := savedM48Proof.crossLayerKVOpening.newKVMaskedCombinedRow
  let badNewRow := oldNewRow.set! 0 (addE (oldNewRow.getD 0 zeroE) oneE)
  let badProof14b : BatchedTurnProofM48 :=
    { savedM48Proof with
      crossLayerKVOpening := { savedM48Proof.crossLayerKVOpening with newKVMaskedCombinedRow := badNewRow } }
  let (ok14b, st14b) :=
    verifyTurnM48 s wcD savedM48StBefore savedM48Turn savedM48Spans none macKey 4 (.accepted badProof14b)
  -- 14-3: Forge `layerSummaries[0].layerKVEvalClaim` (decoupling layer KV claim from batched opening)
  let ls0 := savedM48Proof.layerSummaries[0]!
  let badProof14c : BatchedTurnProofM48 :=
    { savedM48Proof with
      layerSummaries := savedM48Proof.layerSummaries.set! 0
        { ls0 with layerKVEvalClaim := addE ls0.layerKVEvalClaim oneE } }
  let (ok14c, st14c) :=
    verifyTurnM48 s wcD savedM48StBefore savedM48Turn savedM48Spans none macKey 4 (.accepted badProof14c)
  -- 14-4: Tamper with `globalPooledLogUp.pooledSumClaims[0]` (global pooled LogUp table claim forgery)
  let oldLogClaims := savedM48Proof.globalPooledLogUp.pooledSumClaims
  let badLogClaims := oldLogClaims.set! 0 (addE (oldLogClaims.getD 0 zeroE) oneE)
  let badProof14d : BatchedTurnProofM48 :=
    { savedM48Proof with
      globalPooledLogUp := { savedM48Proof.globalPooledLogUp with pooledSumClaims := badLogClaims } }
  let (ok14d, st14d) :=
    verifyTurnM48 s wcD savedM48StBefore savedM48Turn savedM48Spans none macKey 4 (.accepted badProof14d)
  -- 14-5: Tamper with `globalPooledLogUp.tableNames` (table substitution attack)
  let badProof14e : BatchedTurnProofM48 :=
    { savedM48Proof with
      globalPooledLogUp := { savedM48Proof.globalPooledLogUp with
        tableNames := #["R16", "FC", "FL", "EVIL"] } }
  let (ok14e, st14e) :=
    verifyTurnM48 s wcD savedM48StBefore savedM48Turn savedM48Spans none macKey 4 (.accepted badProof14e)
  let ok14 := ok14a || ok14b || ok14c || ok14d || ok14e
  let unchanged14 :=
    st14a.turnsVerified == savedM48StBefore.turnsVerified &&
    st14b.turnsVerified == savedM48StBefore.turnsVerified &&
    st14c.turnsVerified == savedM48StBefore.turnsVerified &&
    st14d.turnsVerified == savedM48StBefore.turnsVerified &&
    st14e.turnsVerified == savedM48StBefore.turnsVerified
  IO.println s!"  Attack 14 (Cross-Layer KV RLC forgery & Global LogUp tampering): accept={ok14} (badPastKV={ok14a}, badNewKV={ok14b}, badLayerKVBind={ok14c}, badLogUpClaim={ok14d}, badLogUpTbl={ok14e}), stateUnchanged={unchanged14} -> {if !ok14 && unchanged14 then "REJECTED (PASS)" else "FAIL"}"
  if ok14 || !unchanged14 then return 1

  IO.println "\nALL MILESTONE 4.8 TESTS PASSED (Live Dense GQA + Hidden MoE + Refusal Discipline + 14/14 Adversarial Rejections)!"
  return 0

end KVProveVerifyTest

def main : IO UInt32 := do
  let rc1 ← KVProveVerifyTest.runVerifyTests
  if rc1 != 0 then return rc1
  let rc2 ← KVProveVerifyTest.runM32Tests
  if rc2 != 0 then return rc2
  let rc3 ← KVProveVerifyTest.runM46Tests
  if rc3 != 0 then return rc3
  let rc4 ← KVProveVerifyTest.runM47aTests
  if rc4 != 0 then return rc4
  let rc5 ← KVProveVerifyTest.runM47bTests
  if rc5 != 0 then return rc5
  KVProveVerifyTest.runM48Tests
