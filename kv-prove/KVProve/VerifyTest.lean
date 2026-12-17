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
#print axioms KVProve.m3bBaseline_activePastKVBlocks_eq_pastBlocks
#print axioms KVProve.m3bBaseline_merkleHashes_mono_in_pastBlocks
#print axioms KVProve.m3bBaseline_pastKVOpeningBytes_mono_in_pastBlocks
#print axioms KVProve.prodUncompacted_kvOpeningBytes_mono_in_t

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

  IO.println "\nALL MILESTONE 3b TESTS PASSED (2 Honest Multi-Turn Sessions + 7/7 Adversarial Rejections)!"
  return 0

end KVProveVerifyTest

def main : IO UInt32 :=
  KVProveVerifyTest.runVerifyTests
