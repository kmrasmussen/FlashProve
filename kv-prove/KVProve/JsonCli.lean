import Lean.Data.Json
import KVProve

/-!
# JSON CLI for Incremental Multi-Turn Verifiable LLM Inference (`kv-prove-cli`)

Reads a JSON session specification from stdin (or `--json <payload>`), executes BOTH:
1. The incremental KV-cache path (`runChunk` / `turnMatchesExact` / `sessionMatchesExact`),
   optionally with a simulated KV-cache tampering attack (`tamperKV`), and
2. The full-prefix reference path (`IntegerTransformer.model` / `IntegerTransformer.trace` /
   `fullTurnMatchesExact` / `fullSessionMatchesExact`).

Emits structured JSON with per-turn verification verdicts, clamped 12-bit `newKVBlock`
keys/values per layer, exact trace-work & attention-pair savings vs. naive repeated
FlashProve, and any detected forgery or KV-tamper divergence.
-/

open Lean (Json ToJson FromJson toJson fromJson?)
open IntegerTransformer
open KVProve

namespace KVProveCli

-- ============================================================================
-- Deterministic synthetic IntegerTransformer fixtures (Dense GQA & MoE)
-- Mirrors KVProve.Main with configurable `positions` (default 128 for chat UI).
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
  pure { mode, maxPositions, turns, tamperKV }

-- ============================================================================
-- Incremental Greedy Generation & Tampering Helpers
-- ============================================================================

/-- Generate `steps` greedy tokens incrementally via `runChunk` starting from `kv` after
    feeding `externalInput`. -/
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

/-- Corrupt a single cached KV position `(layerIdx, posIdx)` by adding `delta` to
    coordinate 0 of both `keys[posIdx]` and `values[posIdx]`. Returns the tampered
    cache plus `(applied, beforeKey0, afterKey0, beforeVal0, afterVal0)`. -/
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
      else
        (kv, false, 0, 0, 0, 0)
    else
      (kv, false, 0, 0, 0, 0)
  else
    (kv, false, 0, 0, 0, 0)

/-- Executable check that `kv` matches the full-prefix `Trace` across all layers and positions. -/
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

/-- Exact causal attention pairs computed by a chunk of length `c` starting at `pastLen`:
    `∑_{u=0}^{c-1} (pastLen + u + 1)`. -/
def chunkAttnPairs (pastLen c : Nat) : Nat :=
  c * pastLen + c * (c + 1) / 2

/-- Exact causal attention pairs computed by a full-prefix pass of length `totalLen`:
    `totalLen * (totalLen + 1) / 2`. -/
def fullAttnPairs (totalLen : Nat) : Nat :=
  totalLen * (totalLen + 1) / 2

-- ============================================================================
-- Core Execution Engine
-- ============================================================================

def executeRequest (req : Request) : Json := Id.run do
  let experts := if req.mode == "moe" then 2 else 0
  let maxPos := max req.maxPositions 16
  let s := mkSettings experts maxPos
  let tables := mkTables s.positions s.headDim
  let weights := mkWeights s
  let isWF := wellFormed s tables weights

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
  let mut tamperDetected : Bool := false
  let mut tamperAppliedJson : Json := Json.null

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
    resolvedTurns := resolvedTurns.push turn

    let pastLen := kv.len
    let res := runChunk s tables weights kv turn.tokens
    let incExact := turnMatchesExact s tables weights kv turn
    let fullPrefix := pastTokens ++ turn.tokens
    let fullTr := trace s tables weights fullPrefix
    let fullNext := IntegerTransformer.model s tables weights fullPrefix
    let fullExact := fullTurnMatchesExact s tables weights pastTokens turn

    -- Extract expected (full-prefix) and incremental choices at output positions
    let incOutChoices : Array Nat :=
      if ext.size == 0 then #[]
      else tabulate out.size fun k => res.allChoices.entry (ext.size - 1 + k)
    let fullOutChoices : Array Nat :=
      if ext.size == 0 then #[]
      else tabulate out.size fun k => fullTr.choices.entry (pastTokens.size + ext.size - 1 + k)

    -- Check KV cache equality before any post-turn tampering
    let kvOkBeforeTamper := kvMatchesTraceBool s fullTr res.nextKV

    -- Apply optional KV tamper right after `tamper.turnIdx` commits its KV block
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

  -- Cross-check against Milestone 1's top-level session functions on the honest turn list
  let honestList := resolvedTurns.toList
  let refIncSession := sessionMatchesExact s tables weights honestList
  let refFullSession := fullSessionMatchesExact s tables weights honestList

  Json.mkObj [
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
    ("turns", Json.arr turnJsons),
    ("sessionMatchesExact", toJson incSessionOk),
    ("fullSessionMatchesExact", toJson fullSessionOk),
    ("refSessionMatchesExact", toJson refIncSession),
    ("refFullSessionMatchesExact", toJson refFullSession),
    ("incrementalEqualsFull", toJson allIncEqualFull),
    ("tamperDetected", toJson tamperDetected),
    ("tamperInfo", tamperAppliedJson),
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
      let out := KVProveCli.executeRequest req
      IO.println out.compress
      return 0
