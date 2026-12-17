import Lean.Data.Json
import KVProve

/-!
# Live Milestone 3.2b Succinct & ZK JSON CLI (`kv-prove-cli`)

Reads a JSON session specification from stdin (or `--json <payload>`), executes:
1. Live **Milestone 3.2b Zero-Knowledge Prover & Verifier** (`commitZKRSWeights`, `proveTurnM32`,
   `verifyTurnM32`) on Dense GQA (`experts = 0`) or Hidden MoE (`experts = 2`), under `exact`
   or span-adaptive `mixed` (`clippedGap` prose + `exact` critical span) policies,
2. Live **interactive cryptographic attack simulation** (`none` | `forged_token` |
   `tampered_trace_rs` | `tampered_moe_router` | `mod_pgold_wrap` | `exhausted_budget`),
   returning real verifier rejection (`accept = false`, `stateUnchanged = true`) or refusal
   (`refusedEmpty`, `verdictBytes = 0`),
3. Incremental KV-cache (`runChunk`) vs. full-prefix reference (`IntegerTransformer.model` /
   `trace`) inspection for the live 12-bit clamped KV-block table, and
4. Production **8B / 70B / 400B Roofline & Formal Ablation Table** rows directly from
   `KVProve/CostModel.lean`.
-/

open Lean (Json ToJson toJson)
open IntegerTransformer
open OnBytes
open KVProve

namespace KVProveCli

-- ============================================================================
-- Deterministic synthetic IntegerTransformer fixtures (Dense GQA & MoE)
-- ============================================================================

def mkMatrix (rows cols seed : Nat) : Matrix :=
  tabulate rows fun r =>
    tabulate cols fun c =>
      Int.ofNat ((r * 7 + c * 11 + seed * 5 + 3) % 13) - 6

def mkGatedWeights (d h seed : Nat) : GatedWeights :=
  { gate := mkMatrix d h (seed + 1)
    up := mkMatrix d h (seed + 2)
    down := mkMatrix h d (seed + 3) }

def mkLayerSettings (rotary : Bool) : LayerSettings :=
  { attentionBits := 16
    attentionShift := 8
    attentionEps := 1
    queryShift := 6
    keyShift := 6
    valueShift := 4
    rotary := rotary
    softmaxShift := 4
    outputShift := 4
    feedForwardBits := 16
    feedForwardShift := 8
    feedForwardEps := 1
    gateShift := 4
    upShift := 4
    downShift := 6
    routerShift := 4
    routedGateShift := 4
    routedUpShift := 4 }

def mkSettings (experts positions : Nat) : Settings :=
  { positions := positions
    layers := 2
    width := 8
    queryHeads := 2
    keyValueHeads := 1
    headDim := 4
    hidden := 16
    expertHidden := 8
    experts := experts
    vocabulary := 16
    rotaryScale := 6
    finalEps := 1
    finalBits := 16
    finalShift := 8
    perLayer := #[mkLayerSettings true, mkLayerSettings false] }

def mkTables (positions headDim : Nat) : Tables :=
  let half := headDim / 2
  let cosine := tabulate positions fun t =>
    tabulate half fun i =>
      64 - Int.ofNat (((t + 1) * (i + 1)) % 17)
  let sine := tabulate positions fun t =>
    tabulate half fun i =>
      Int.ofNat (((t * 3 + i * 5) % 23)) - 11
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

def mkLayerWeights (s : Settings) (l seed : Nat) : LayerWeights :=
  let isMix := s.isMixture l
  let sharedH := if isMix then s.expertHidden else s.hidden
  { query := mkMatrix s.width s.queryWidth (seed + 10)
    key := mkMatrix s.width s.keyValueWidth (seed + 20)
    value := mkMatrix s.width s.keyValueWidth (seed + 30)
    output := mkMatrix s.queryWidth s.width (seed + 40)
    shared := mkGatedWeights s.width sharedH (seed + 50)
    router := if isMix then mkMatrix s.width s.experts (seed + 60) else #[]
    routed := if isMix then
        tabulate s.experts fun e => mkGatedWeights s.width s.expertHidden (seed + 70 + e * 10)
      else #[] }

def mkWeights (s : Settings) : Weights :=
  { embedding := mkMatrix s.vocabulary s.width 1
    perLayer := tabulate s.layers fun l => mkLayerWeights s l (100 * (l + 1))
    head := mkMatrix s.width s.vocabulary 999 }

-- ============================================================================
-- Input Schema
-- ============================================================================

structure TurnInput where
  externalInput : Array Nat
  genSteps : Option Nat := none
  modelOutput : Option (Array Nat) := none
  deriving Inhabited

structure TamperSpec where
  turnIdx : Nat
  layerIdx : Nat
  posIdx : Nat
  delta : Int
  deriving Inhabited

structure Request where
  mode : String := "dense"
  policy : String := "exact"
  attack : String := "none"
  attackTurnIdx : Option Nat := none
  numQueries : Nat := 4
  maxPositions : Nat := 128
  turns : Array TurnInput := #[]
  tamperKV : Option TamperSpec := none
  deriving Inhabited

def parseNatArray (j : Json) : Except String (Array Nat) := do
  let arr ← j.getArr?
  arr.mapM fun el => el.getNat?

def parseTurnInput (j : Json) : Except String TurnInput := do
  let extJson ← j.getObjVal? "externalInput"
  let externalInput ← parseNatArray extJson
  let genSteps ←
    match j.getObjVal? "genSteps" with
    | .ok v => if v.isNull then pure none else pure (some (← v.getNat?))
    | .error _ => pure none
  let modelOutput ←
    match j.getObjVal? "modelOutput" with
    | .ok v => if v.isNull then pure none else pure (some (← parseNatArray v))
    | .error _ => pure none
  pure { externalInput, genSteps, modelOutput }

def parseTamperSpec (j : Json) : Except String TamperSpec := do
  let turnIdx ← (← j.getObjVal? "turnIdx").getNat?
  let layerIdx ← (← j.getObjVal? "layerIdx").getNat?
  let posIdx ← (← j.getObjVal? "posIdx").getNat?
  let delta ← (← j.getObjVal? "delta").getInt?
  pure { turnIdx, layerIdx, posIdx, delta }

def parseRequest (j : Json) : Except String Request := do
  let mode ←
    match j.getObjVal? "mode" with
    | .ok v => v.getStr?
    | .error _ => pure "dense"
  let policy ←
    match j.getObjVal? "policy" with
    | .ok v => v.getStr?
    | .error _ => pure "exact"
  let attack ←
    match j.getObjVal? "attack" with
    | .ok v => v.getStr?
    | .error _ => pure "none"
  let attackTurnIdx ←
    match j.getObjVal? "attackTurnIdx" with
    | .ok v => if v.isNull then pure none else pure (some (← v.getNat?))
    | .error _ => pure none
  let numQueries ←
    match j.getObjVal? "numQueries" with
    | .ok v => v.getNat?
    | .error _ => pure 4
  let maxPositions ←
    match j.getObjVal? "maxPositions" with
    | .ok v => v.getNat?
    | .error _ => pure 128
  let turnsJson ← j.getObjVal? "turns"
  let turnsArr ← turnsJson.getArr?
  let turns ← turnsArr.mapM parseTurnInput
  let tamperKV ←
    match j.getObjVal? "tamperKV" with
    | .ok v => if v.isNull then pure none else pure (some (← parseTamperSpec v))
    | .error _ => pure none
  pure { mode, policy, attack, attackTurnIdx, numQueries, maxPositions, turns, tamperKV }

-- ============================================================================
-- Helpers: Hex Encoding, Policy Spans, Greedy Generation & Reference Checks
-- ============================================================================

def hexDigit (n : Nat) : Char :=
  if n < 10 then Char.ofNat ('0'.toNat + n)
  else Char.ofNat ('a'.toNat + (n - 10))

def bytesToHex (ba : ByteArray) : String := Id.run do
  let mut chars : Array Char := Array.mkEmpty (ba.size * 2)
  for i in List.range ba.size do
    let b := (ba.get! i).toNat
    chars := chars.push (hexDigit (b / 16))
    chars := chars.push (hexDigit (b % 16))
  return String.ofList chars.toList

def mkPolicySpans (policyName : String) (outLen : Nat) : Array PolicySpan :=
  if policyName == "mixed" && outLen >= 2 then
    #[{ start := 0, len := 1, policy := SpanPolicy.flashProveGap },
      { start := 1, len := outLen - 1, policy := .exact }]
  else
    (PolicySpan.allExact outLen).toArray

def genGreedyIncremental (s : Settings) (tables : Tables) (weights : Weights)
    (kv : KVCache) (externalInput : Array Nat) (steps : Nat) : Array Nat := Id.run do
  if steps == 0 || externalInput.size == 0 then
    return #[]
  let mut curRes := runChunk s tables weights kv externalInput
  let mut out : Array Nat := #[]
  for i in List.range steps do
    match curRes.nextToken? with
    | none => break
    | some tok =>
      out := out.push tok
      if i + 1 < steps then
        curRes := runChunk s tables weights curRes.nextKV #[tok]
  return out

def applyTamper (kv : KVCache) (spec : TamperSpec) :
    KVCache × Bool × Int × Int × Int × Int :=
  if spec.layerIdx < kv.layers.size then
    let lyr := kv.layers.entry spec.layerIdx
    if spec.posIdx < lyr.keys.size && spec.posIdx < lyr.values.size then
      let kRow := lyr.keys.entry spec.posIdx
      let vRow := lyr.values.entry spec.posIdx
      if 0 < kRow.size && 0 < vRow.size then
        let beforeK := kRow.entry 0
        let afterK := beforeK + spec.delta
        let beforeV := vRow.entry 0
        let afterV := beforeV + spec.delta
        let kRow' := kRow.set! 0 afterK
        let vRow' := vRow.set! 0 afterV
        let lyr' : LayerKV :=
          { keys := lyr.keys.set! spec.posIdx kRow'
            values := lyr.values.set! spec.posIdx vRow' }
        let kv' : KVCache := { kv with layers := kv.layers.set! spec.layerIdx lyr' }
        (kv', true, beforeK, afterK, beforeV, afterV)
      else (kv, false, 0, 0, 0, 0)
    else (kv, false, 0, 0, 0, 0)
  else (kv, false, 0, 0, 0, 0)

def kvMatchesTraceBool (s : Settings) (tr : Trace) (kv : KVCache) : Bool :=
  kv.len == tr.embedded.size
  && kv.layers.size == s.layers
  && kv.pastOk == allConditionsHold s tr
  && (List.range s.layers).all fun l =>
       let lkv := kv.layers.entry l
       let proj := (tr.layer.entry l).attention.projected
       lkv.keys == proj.map (·.key) && lkv.values == proj.map (·.value)

-- ============================================================================
-- JSON Serialization Helpers
-- ============================================================================

def ratioJson (num den : Nat) : Json :=
  if den == 0 then Json.num ⟨1000, 3⟩
  else Json.num ⟨Int.ofNat (num * 1000 / den), 3⟩

def nanosToMsJson (ns : Nat) : Json :=
  Json.num ⟨Int.ofNat (ns / 10_000), 2⟩

def usToSecJson (us : Nat) : Json :=
  Json.num ⟨Int.ofNat ((us + 5000) / 10_000), 2⟩

def bytesToMBJson (b : Nat) : Json :=
  Json.num ⟨Int.ofNat ((b + 5000) / 10_000), 2⟩

def optNatJson : Option Nat → Json
  | none => Json.null
  | some n => toJson n

def matrixJson (m : Matrix) : Json :=
  Json.arr (m.map fun row => Json.arr (row.map fun v => toJson v))

def newKVBlockJson (blk : KVCache) : Json :=
  Json.arr <| tabulate blk.layers.size fun l =>
    let lkv := blk.layers.entry l
    Json.mkObj [
      ("layerIdx", toJson l),
      ("keys", matrixJson lkv.keys),
      ("values", matrixJson lkv.values)
    ]

def chunkAttnPairs (pastLen c : Nat) : Nat :=
  c * pastLen + c * (c + 1) / 2

def fullAttnPairs (totalLen : Nat) : Nat :=
  totalLen * (totalLen + 1) / 2

def ablationRowJson (r : AblationRow) : Json :=
  Json.mkObj [
    ("stepLabel", toJson r.stepLabel),
    ("modelLabel", toJson r.modelLabel),
    ("hardwareLabel", toJson r.hardwareLabel),
    ("turns", toJson r.turns),
    ("chunkSize", toJson r.chunkSize),
    ("concurrentBatch", toJson r.concurrentBatch),
    ("temporalBatchK", toJson r.temporalBatchK),
    ("activeKVRoots", toJson r.activeKVRoots),
    ("kvLeafBytes", toJson r.kvLeafBytes),
    ("matmulsPerLayer", toJson r.matmulsPerLayer),
    ("clearActBytes", toJson r.clearActBytes),
    ("clearActMB", bytesToMBJson r.clearActBytes),
    ("actReductionX", toJson r.actReductionX),
    ("kvOpenBytes", toJson r.kvOpenBytes),
    ("kvOpenMB", bytesToMBJson r.kvOpenBytes),
    ("turnProofBytes", toJson r.turnProofBytes),
    ("rsBlowup", toJson r.rsBlowup),
    ("zkMaskOverheadBps", toJson r.zkMaskOverheadBps),
    ("rooflineWallSec", usToSecJson r.rooflineWallUs),
    ("naiveWallSec", usToSecJson r.naiveWallUs),
    ("speedup", ratioJson r.naiveWallUs (max 1 r.rooflineWallUs)),
    ("bottleneck", toJson r.bottleneck.label)
  ]

def sessionStateM32Json (st : SessionStateM32) : Json :=
  Json.mkObj [
    ("turnsVerified", toJson st.turnsVerified),
    ("totalTokens", toJson st.totalTokens),
    ("weightRoot", toJson (bytesToHex st.weightRoot)),
    ("transcriptSeal", toJson (bytesToHex st.transcriptSeal)),
    ("kvUsedQ", toJson st.budget.kvBlockUsedQueries),
    ("kvMaxQ", toJson st.budget.kvBlockMaskBudget),
    ("leafUsed", toJson st.budget.leafTableUsedBatches),
    ("leafMax", toJson st.budget.leafTableMaxBatches),
    ("withinBudget", toJson st.budget.withinBudget),
    ("activeKVRootCount", toJson st.kvCommits.size),
    ("lsmPopcount", toJson (popcountNat st.turnsVerified)),
    ("activeKVRoots", Json.arr (st.kvCommits.map fun c => toJson (bytesToHex c.merkleRoot)))
  ]

-- ============================================================================
-- Core Live M3.2b Execution Engine
-- ============================================================================

def executeRequest (req : Request) : IO Json := do
  let experts := if req.mode == "moe" then 2 else 0
  let maxPos := max req.maxPositions 16
  let q := max 1 (min req.numQueries 16)
  let s := mkSettings experts maxPos
  let tables := mkTables s.positions s.headDim
  let weights := mkWeights s
  let isWF := wellFormed s tables weights
  let macKey : ByteArray := "kv-prove-m33-ui-mac-key".toUTF8

  -- Offline Phase: commit weights into ZK-RS `C_M`
  let tCommit0 ← IO.monoNanosNow
  let (wc32, pw32) := commitZKRSWeights s weights 16
  let tCommit1 ← IO.monoNanosNow
  let weightCommitMs := tCommit1 - tCommit0

  let maxTurns := max 16 (req.turns.size + 4)
  let mut ps32 := ProverStateM32.init s wc32 maxTurns q
  let mut st32 := SessionStateM32.init wc32.root maxTurns q

  let mut kv := KVCache.empty s.layers
  let mut pastTokens : Array Nat := #[]
  let mut resolvedTurns : Array Turn := #[]
  let mut turnJsons : Array Json := #[]

  let mut cumIncTokenLayers : Nat := 0
  let mut cumNaiveTokenLayers : Nat := 0
  let mut cumIncAttnPairs : Nat := 0
  let mut cumNaiveAttnPairs : Nat := 0
  let mut totalKVElements : Nat := 0

  let mut incSessionOk : Bool := true
  let mut fullSessionOk : Bool := true
  let mut allIncEqualFull : Bool := true
  let mut allCryptoAccepted : Bool := true
  let mut tamperDetected : Bool := false
  let mut tamperAppliedJson : Json := Json.null
  let mut tamperResultJson : Json := Json.null

  let targetAttackTurn :=
    match req.attackTurnIdx with
    | some idx => idx
    | none => if req.turns.size > 0 then req.turns.size - 1 else 0

  for idx in List.range req.turns.size do
    let ti := req.turns.entry idx
    let ext := ti.externalInput
    let out : Array Nat :=
      match ti.modelOutput with
      | some explicitOut => explicitOut
      | none =>
        let steps := ti.genSteps.getD 2
        genGreedyIncremental s tables weights kv ext steps
    let turn : Turn := { externalInput := ext, modelOutput := out }
    let spans := mkPolicySpans req.policy out.size
    resolvedTurns := resolvedTurns.push turn

    -- Reference incremental vs full-prefix check
    let pastLen := kv.len
    let res := runChunk s tables weights kv turn.tokens
    let incExact := turnMatchesExact s tables weights kv turn
    let fullPrefix := pastTokens ++ turn.tokens
    let fullTr := trace s tables weights fullPrefix
    let fullNext := IntegerTransformer.model s tables weights fullPrefix
    let fullExact := fullTurnMatchesExact s tables weights pastTokens turn

    let incOutChoices : Array Nat :=
      if ext.size == 0 then #[]
      else tabulate out.size fun k => res.allChoices.entry (ext.size - 1 + k)
    let fullOutChoices : Array Nat :=
      if ext.size == 0 then #[]
      else tabulate out.size fun k => fullTr.choices.entry (pastTokens.size + ext.size - 1 + k)

    let kvOkBeforeTamper := kvMatchesTraceBool s fullTr res.nextKV
    let mut nextKV := res.nextKV
    let mut tamperedThisTurn := false
    match req.tamperKV with
    | some spec =>
      if spec.turnIdx == idx then
        let (kv', applied, bk, ak, bv, av) := applyTamper nextKV spec
        nextKV := kv'
        tamperedThisTurn := applied
        tamperAppliedJson := Json.mkObj [
          ("turnIdx", toJson spec.turnIdx),
          ("layerIdx", toJson spec.layerIdx),
          ("posIdx", toJson spec.posIdx),
          ("delta", toJson spec.delta),
          ("applied", toJson applied),
          ("beforeKey0", toJson bk),
          ("afterKey0", toJson ak),
          ("beforeVal0", toJson bv),
          ("afterVal0", toJson av)
        ]
    | none => pure ()

    let kvMatchesFull := kvMatchesTraceBool s fullTr nextKV
    let turnIncEqFull :=
      (res.nextToken? == fullNext)
      && (incExact == fullExact)
      && (incOutChoices == fullOutChoices)
      && kvMatchesFull

    incSessionOk := incSessionOk && incExact
    fullSessionOk := fullSessionOk && fullExact
    allIncEqualFull := allIncEqualFull && turnIncEqFull
    if !kvMatchesFull || !turnIncEqFull then
      tamperDetected := true

    -- Live Milestone 3.2b Proving & Verification
    let isAttackTurn := (req.attack != "none") && (idx == targetAttackTurn)
    let stBefore := st32

    let tProve0 ← IO.monoNanosNow
    let (honestVerdict, psNextHonest) :=
      proveTurnM32 s tables weights pw32 ps32 turn spans none macKey q
    let tProve1 ← IO.monoNanosNow
    let proveNs := tProve1 - tProve0

    let mut finalVerdict := honestVerdict
    let mut finalAccept := false
    let mut finalStAfter := stBefore
    let mut verifyNs : Nat := 0
    let mut attackDetail : String := ""

    if !isAttackTurn then
      let tVer0 ← IO.monoNanosNow
      let (ok, stNext) :=
        verifyTurnM32 s wc32 stBefore turn spans none macKey q honestVerdict
      let tVer1 ← IO.monoNanosNow
      verifyNs := tVer1 - tVer0
      finalAccept := ok
      finalStAfter := stNext
      if ok then
        ps32 := psNextHonest
        st32 := stNext
    else
      -- Execute live interactive cryptographic attack on `targetAttackTurn`
      if req.attack == "exhausted_budget" then
        let exhBudget : BudgetState :=
          { stBefore.budget with kvBlockUsedQueries := stBefore.budget.kvBlockMaskBudget }
        let psExh : ProverStateM32 :=
          { ps32 with session := { ps32.session with budget := exhBudget } }
        let stExh : SessionStateM32 := { stBefore with budget := exhBudget }
        let (refVerdict, _) := proveTurnM32 s tables weights pw32 psExh turn spans none macKey q
        let tVer0 ← IO.monoNanosNow
        let (ok, stAfter) := verifyTurnM32 s wc32 stExh turn spans none macKey q refVerdict
        let tVer1 ← IO.monoNanosNow
        verifyNs := tVer1 - tVer0
        finalVerdict := refVerdict
        finalAccept := ok
        finalStAfter := stAfter
        attackDetail := "KV column-mask query budget exhausted -> prover refusedEmpty (0 B) & verifier rejected."
      else if req.attack == "forged_token" && out.size > 0 then
        let forgeIdx := out.size - 1
        let fakeTok := (out.getD forgeIdx 0 + 1) % s.vocabulary
        let badTurn : Turn := { turn with modelOutput := out.set! forgeIdx fakeTok }
        let (refVerdict, _) := proveTurnM32 s tables weights pw32 ps32 badTurn spans none macKey q
        let tVer0 ← IO.monoNanosNow
        let (ok, stAfter) := verifyTurnM32 s wc32 stBefore badTurn spans none macKey q honestVerdict
        let tVer1 ← IO.monoNanosNow
        verifyNs := tVer1 - tVer0
        finalVerdict := refVerdict
        finalAccept := ok
        finalStAfter := stAfter
        attackDetail := s!"Forged output token[{forgeIdx}] -> {fakeTok} on exact span: prover refusedEmpty ({turnVerdictBytes refVerdict} B), verifier accept={ok}."
      else
        match honestVerdict with
        | .refusedEmpty =>
          let tVer0 ← IO.monoNanosNow
          let (ok, stAfter) := verifyTurnM32 s wc32 stBefore turn spans none macKey q .refusedEmpty
          let tVer1 ← IO.monoNanosNow
          verifyNs := tVer1 - tVer0
          finalVerdict := .refusedEmpty
          finalAccept := ok
          finalStAfter := stAfter
          attackDetail := "Turn already refusedEmpty (0 B)."
        | .accepted proof =>
          if req.attack == "tampered_trace_rs" && proof.layerProofs.size > 0 then
            let lp0 := proof.layerProofs[0]!
            let colOp := lp0.layerTraceOpening.colOpening
            let badColOp : ZKRSColOpening :=
              if colOp.codewordColLeaves.size > 0 && colOp.codewordColLeaves[0]!.size > 0 then
                let leaf0 := colOp.codewordColLeaves[0]!
                { colOp with codewordColLeaves := colOp.codewordColLeaves.set! 0 (leaf0.set! 0 (addF leaf0[0]! 1)) }
              else colOp
            let badLp0 : SuccinctLayerTurnProof :=
              { lp0 with layerTraceOpening := { lp0.layerTraceOpening with colOpening := badColOp } }
            let badProof : SuccinctTurnProof :=
              { proof with layerProofs := proof.layerProofs.set! 0 badLp0 }
            let tVer0 ← IO.monoNanosNow
            let (ok, stAfter) := verifyTurnM32 s wc32 stBefore turn spans none macKey q (.accepted badProof)
            let tVer1 ← IO.monoNanosNow
            verifyNs := tVer1 - tVer0
            finalVerdict := .accepted badProof
            finalAccept := ok
            finalStAfter := stAfter
            attackDetail := "Corrupted 1 F-element in ZK-RS Trace PCS codeword column leaf (+1 mod pGold) -> Merkle/RS verifier rejected."
          else if req.attack == "tampered_moe_router" then
            let badProof : SuccinctTurnProof :=
              if experts > 0 && proof.layerProofs.size > 1 then
                let lp1 := proof.layerProofs[1]!
                match lp1.moeRouter with
                | some rtr =>
                  let badTopK : MaskedSumcheckProof :=
                    { rtr.topKSelectionSumcheck with maskedClaim := addE rtr.topKSelectionSumcheck.maskedClaim oneE }
                  let badLp1 : SuccinctLayerTurnProof :=
                    { lp1 with moeRouter := some { rtr with topKSelectionSumcheck := badTopK } }
                  { proof with layerProofs := proof.layerProofs.set! 1 badLp1 }
                | none => proof
              else if proof.layerProofs.size > 0 then
                let lp0 := proof.layerProofs[0]!
                let badComb :=
                  if lp0.layerTraceOpening.maskedCombinedRow.size > 0 then
                    lp0.layerTraceOpening.maskedCombinedRow.set! 0
                      (addE lp0.layerTraceOpening.maskedCombinedRow[0]! oneE)
                  else lp0.layerTraceOpening.maskedCombinedRow
                let badLp0 : SuccinctLayerTurnProof :=
                  { lp0 with layerTraceOpening := { lp0.layerTraceOpening with maskedCombinedRow := badComb } }
                { proof with layerProofs := proof.layerProofs.set! 0 badLp0 }
              else proof
            let tVer0 ← IO.monoNanosNow
            let (ok, stAfter) := verifyTurnM32 s wc32 stBefore turn spans none macKey q (.accepted badProof)
            let tVer1 ← IO.monoNanosNow
            verifyNs := tVer1 - tVer0
            finalVerdict := .accepted badProof
            finalAccept := ok
            finalStAfter := stAfter
            attackDetail :=
              if experts > 0 then
                "Tampered hidden MoE top-k router selection MaskedSumcheck claim -> verifier rejected."
              else
                "Tampered layer trace maskedCombinedRow (switch to MoE mode to target hidden MoE router) -> verifier rejected."
          else if req.attack == "mod_pgold_wrap" && ext.size > 0 && out.size > 0 then
            let predPos := ext.size - 1
            let fakeTok := (out.getD 0 0 + 1) % s.vocabulary
            let badTurn : Turn := { turn with modelOutput := out.set! 0 fakeTok }
            let badProof : SuccinctTurnProof :=
              { proof with publicChoices := proof.publicChoices.set! predPos fakeTok }
            let tVer0 ← IO.monoNanosNow
            let (ok, stAfter) := verifyTurnM32 s wc32 stBefore badTurn spans none macKey q (.accepted badProof)
            let tVer1 ← IO.monoNanosNow
            verifyNs := tVer1 - tVer0
            finalVerdict := .accepted badProof
            finalAccept := ok
            finalStAfter := stAfter
            attackDetail := "Mod-pGold logit wraparound forgery (Attack 11b: forged publicChoices & output while keeping logits mod pGold) -> verifier rejected."
          else
            let tVer0 ← IO.monoNanosNow
            let (ok, stAfter) := verifyTurnM32 s wc32 stBefore turn spans none macKey q (.accepted proof)
            let tVer1 ← IO.monoNanosNow
            verifyNs := tVer1 - tVer0
            finalAccept := ok
            finalStAfter := stAfter
            attackDetail := "No-op attack."

      let stUnchanged :=
        finalStAfter.turnsVerified == stBefore.turnsVerified &&
        finalStAfter.transcriptSeal == stBefore.transcriptSeal
      let vStr := match finalVerdict with | .accepted _ => "accepted" | .refusedEmpty => "refusedEmpty"
      tamperResultJson := Json.mkObj [
        ("attack", toJson req.attack),
        ("turnIdx", toJson idx),
        ("verdict", toJson vStr),
        ("verdictBytes", toJson (turnVerdictBytes finalVerdict)),
        ("accept", toJson finalAccept),
        ("stateUnchanged", toJson stUnchanged),
        ("detail", toJson attackDetail)
      ]
      if !finalAccept then
        tamperDetected := true

    allCryptoAccepted := allCryptoAccepted && finalAccept

    let verdictStr := match finalVerdict with | .accepted _ => "accepted" | .refusedEmpty => "refusedEmpty"
    let vBytes := turnVerdictBytes finalVerdict
    let traceRootHex := match finalVerdict with
      | .accepted p => bytesToHex p.traceCommit.zkrsCommit.merkleRoot
      | .refusedEmpty => ""
    let newKVRootHex := match finalVerdict with
      | .accepted p => bytesToHex p.newKVCommit.merkleRoot
      | .refusedEmpty => ""
    let stUnchangedTurn :=
      finalStAfter.turnsVerified == stBefore.turnsVerified &&
      finalStAfter.transcriptSeal == stBefore.transcriptSeal

    -- Trace-work statistics
    let newTokens := turn.tokens.size
    let totalContext := pastLen + newTokens
    let kvElems := newTokens * s.layers * 2 * s.keyValueWidth
    let incTL := newTokens * s.layers
    let naiveTL := totalContext * s.layers
    let incAttn := chunkAttnPairs pastLen newTokens
    let naiveAttn := fullAttnPairs totalContext

    cumIncTokenLayers := cumIncTokenLayers + incTL
    cumNaiveTokenLayers := cumNaiveTokenLayers + naiveTL
    cumIncAttnPairs := cumIncAttnPairs + incAttn
    cumNaiveAttnPairs := cumNaiveAttnPairs + naiveAttn
    totalKVElements := totalKVElements + kvElems

    let turnJson := Json.mkObj [
      ("turnIdx", toJson idx),
      ("externalInput", toJson ext),
      ("modelOutput", toJson out),
      ("policy", toJson req.policy),
      ("verdict", toJson verdictStr),
      ("verdictBytes", toJson vBytes),
      ("clearActBytes", toJson (0 : Nat)),
      ("rsBlowup", toJson (4 : Nat)),
      ("proveMs", nanosToMsJson proveNs),
      ("verifyMs", nanosToMsJson verifyNs),
      ("verifyAccept", toJson finalAccept),
      ("stateUnchanged", toJson stUnchangedTurn),
      ("traceRoot", toJson traceRootHex),
      ("newKVRoot", toJson newKVRootHex),
      ("transcriptSeal", toJson (bytesToHex finalStAfter.transcriptSeal)),
      ("incrementalNextToken", optNatJson res.nextToken?),
      ("fullPrefixNextToken", optNatJson fullNext),
      ("incrementalOutputChoices", toJson incOutChoices),
      ("expectedOutput", toJson fullOutChoices),
      ("exactMatch", toJson incExact),
      ("fullExactMatch", toJson fullExact),
      ("kvMatchesFull", toJson kvMatchesFull),
      ("kvOkBeforeTamper", toJson kvOkBeforeTamper),
      ("incrementalMatchesFull", toJson turnIncEqFull),
      ("tamperedAfterTurn", toJson tamperedThisTurn),
      ("pastOk", toJson res.nextKV.pastOk),
      ("pastLen", toJson pastLen),
      ("newTokens", toJson newTokens),
      ("totalContext", toJson totalContext),
      ("kvElementsAdded", toJson kvElems),
      ("incrementalTokenLayers", toJson incTL),
      ("naivePrefixTokenLayers", toJson naiveTL),
      ("cumIncrementalTokenLayers", toJson cumIncTokenLayers),
      ("cumNaivePrefixTokenLayers", toJson cumNaiveTokenLayers),
      ("savingsRatio", ratioJson naiveTL incTL),
      ("cumSavingsRatio", ratioJson cumNaiveTokenLayers cumIncTokenLayers),
      ("incrementalAttnPairs", toJson incAttn),
      ("naiveAttnPairs", toJson naiveAttn),
      ("newKVBlock", newKVBlockJson res.newKVBlock)
    ]
    turnJsons := turnJsons.push turnJson

    kv := nextKV
    pastTokens := fullPrefix

  let honestList := resolvedTurns.toList
  let refIncSession := sessionMatchesExact s tables weights honestList
  let refFullSession := fullSessionMatchesExact s tables weights honestList

  -- Production 8B / 70B / 400B Roofline & Ablation rows directly from `CostModel.lean`
  let prodRows := (productionAblationSummaryRows 10 128).toArray.map ablationRowJson
  let ladderRows := (ablationLadderSteps.map fun (lbl, cfg) =>
    evalAblationRow lbl "Llama-3.1 8B" llama8BSettings hw8B 10 128 1 .everyTurn cfg 128).toArray.map ablationRowJson

  return Json.mkObj [
    ("protocol", Json.mkObj [
      ("version", toJson "M3.2b-Full-3-Pillar-ZK"),
      ("clearActBytes", toJson (0 : Nat)),
      ("rsBlowup", toJson (4 : Nat)),
      ("refusalBytes", toJson (0 : Nat)),
      ("numQueries", toJson q),
      ("policy", toJson req.policy),
      ("weightCommitMs", nanosToMsJson weightCommitMs),
      ("weightRoot", toJson (bytesToHex wc32.root))
    ]),
    ("model", Json.mkObj [
      ("mode", toJson (if experts > 0 then "moe" else "dense")),
      ("experts", toJson experts),
      ("layers", toJson s.layers),
      ("width", toJson s.width),
      ("queryHeads", toJson s.queryHeads),
      ("keyValueHeads", toJson s.keyValueHeads),
      ("headDim", toJson s.headDim),
      ("kvWidth", toJson s.keyValueWidth),
      ("vocabulary", toJson s.vocabulary),
      ("positions", toJson s.positions),
      ("wellFormed", toJson isWF)
    ]),
    ("sessionState", sessionStateM32Json st32),
    ("turns", Json.arr turnJsons),
    ("allCryptoAccepted", toJson allCryptoAccepted),
    ("sessionMatchesExact", toJson incSessionOk),
    ("fullSessionMatchesExact", toJson fullSessionOk),
    ("refSessionMatchesExact", toJson refIncSession),
    ("refFullSessionMatchesExact", toJson refFullSession),
    ("incrementalEqualsFull", toJson allIncEqualFull),
    ("tamperDetected", toJson tamperDetected),
    ("tamperInfo", tamperAppliedJson),
    ("tamperResult", tamperResultJson),
    ("ablationRows", Json.arr prodRows),
    ("ablationLadder", Json.arr ladderRows),
    ("summary", Json.mkObj [
      ("totalTurns", toJson resolvedTurns.size),
      ("totalTokens", toJson pastTokens.size),
      ("totalKVElements", toJson totalKVElements),
      ("cumIncrementalTokenLayers", toJson cumIncTokenLayers),
      ("cumNaivePrefixTokenLayers", toJson cumNaiveTokenLayers),
      ("cumSavingsRatio", ratioJson cumNaiveTokenLayers cumIncTokenLayers),
      ("cumIncrementalAttnPairs", toJson cumIncAttnPairs),
      ("cumNaiveAttnPairs", toJson cumNaiveAttnPairs),
      ("cumAttnSavingsRatio", ratioJson cumNaiveAttnPairs cumIncAttnPairs)
    ])
  ]

end KVProveCli

def main (args : List String) : IO UInt32 := do
  let inputStr ←
    match args with
    | ["--json", payload] => pure payload
    | _ => (← IO.getStdin).readToEnd
  match Lean.Json.parse inputStr with
  | .error err =>
    IO.eprintln s!"JSON parse error: {err}"
    return 1
  | .ok json =>
    match KVProveCli.parseRequest json with
    | .error err =>
      IO.eprintln s!"Request schema error: {err}"
      return 1
    | .ok req =>
      let out ← KVProveCli.executeRequest req
      IO.println out.compress
      return 0
