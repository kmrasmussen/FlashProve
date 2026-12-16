import KVProve

/-!
# Executable Smoke Tests for `KVProve`

Constructs two small synthetic `IntegerTransformer` fixtures satisfying `wellFormed = true`:
1. Dense GQA (`layers = 2, width = 8, queryHeads = 2, keyValueHeads = 1, headDim = 4,
   hidden = 16, vocabulary = 16, experts = 0, positions = 16`).
2. MoE (`experts = 2, expertHidden = 8`, exercising `isMixture 1 = true`).

Runs:
- 3-turn incremental vs. full-prefix `IntegerTransformer.model` checks on both dense GQA and MoE.
- Multi-turn `Turn` / `sessionMatchesExact` honest + forged-token checks.
- Negative range-condition overflow test where Turn 1 succeeds and Turn 2 overflows, confirming
  both `runChunk` and `IntegerTransformer.model` return `none` on Turn 2 and Turn 3.
-/

open IntegerTransformer
open KVProve

namespace KVProveTest

/-- Deterministic small signed matrix `rows × cols` with entries in `[-6, 6]`. -/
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

def mkSettings (experts : Nat) : Settings :=
  { positions := 16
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
  -- Simple position-dependent rotary entries scaled by ~2^6 = 64
  let cosine := tabulate positions fun t =>
    tabulate half fun i =>
      64 - Int.ofNat (((t + 1) * (i + 1)) % 17)
  let sine := tabulate positions fun t =>
    tabulate half fun i =>
      Int.ofNat (((t * 3 + i * 5) % 23)) - 11
  let exponential : IntegerVector :=
    #[4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
  -- Cover [-32768, 32767] for SiLU (65536 entries)
  let silu : KeyedTable :=
    { lowestKey := -32768
      entries := tabulate 65536 fun idx =>
        let k : Int := Int.ofNat idx - 32768
        if k ≤ 0 then 0 else min (k / 64) 64 }
  -- Cover [-16384, 16383] for Sigmoid (32768 entries)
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

/-- Generate `n` greedy tokens autoregressively starting from `prefixToks` using `model`. -/
def genGreedy (s : Settings) (tables : Tables) (weights : Weights)
    (prefixToks : Array Nat) : Nat → Option (Array Nat)
  | 0 => some #[]
  | n + 1 =>
    match IntegerTransformer.model s tables weights prefixToks with
    | none => none
    | some tok =>
      match genGreedy s tables weights (prefixToks.push tok) n with
      | none => none
      | some rest => some (#[tok] ++ rest)

def runTestSuite : IO UInt32 := do
  let tables := mkTables 16 4
  let turns : List (Array Nat) := [#[1, 2, 3], #[4, 5], #[6, 7, 8]]

  -- 1. Dense GQA 3-turn test
  let sDense := mkSettings 0
  let wDense := mkWeights sDense
  if !wellFormed sDense tables wDense then
    IO.println "FAIL: dense GQA fixture is not wellFormed"
    return 1
  let resDense := runTurns sDense tables wDense turns
  IO.println s!"[Dense GQA] wellFormed=true, turns={resDense.size}"
  for k in List.range turns.length do
    let pref := flattenTurns (turns.take (k + 1))
    let inc := (resDense.entry k).nextToken?
    let full := IntegerTransformer.model sDense tables wDense pref
    IO.println s!"  turn {k + 1} (len={pref.size}): incremental={inc}, full={full}"
    if inc != full || inc.isNone then
      IO.println s!"FAIL: dense GQA mismatch or none on turn {k + 1}"
      return 1

  -- 2. MoE (experts = 2) 3-turn test
  let sMoE := mkSettings 2
  let wMoE := mkWeights sMoE
  if !wellFormed sMoE tables wMoE then
    IO.println "FAIL: MoE fixture is not wellFormed"
    return 1
  let resMoE := runTurns sMoE tables wMoE turns
  IO.println s!"[MoE experts=2] wellFormed=true, isMixture(1)={sMoE.isMixture 1}, turns={resMoE.size}"
  for k in List.range turns.length do
    let pref := flattenTurns (turns.take (k + 1))
    let inc := (resMoE.entry k).nextToken?
    let full := IntegerTransformer.model sMoE tables wMoE pref
    IO.println s!"  turn {k + 1} (len={pref.size}): incremental={inc}, full={full}"
    if inc != full || inc.isNone then
      IO.println s!"FAIL: MoE mismatch or none on turn {k + 1}"
      return 1

  -- 3. Turn-level & multi-turn session claim test (honest + forged)
  let ext1 : Array Nat := #[1, 2]
  let some out1 := genGreedy sDense tables wDense ext1 2
    | do IO.println "FAIL: could not generate turn 1 greedy output"; return 1
  let t1 : Turn := { externalInput := ext1, modelOutput := out1 }
  let ext2 : Array Nat := #[3, 4]
  let some out2 := genGreedy sDense tables wDense (t1.tokens ++ ext2) 2
    | do IO.println "FAIL: could not generate turn 2 greedy output"; return 1
  let t2 : Turn := { externalInput := ext2, modelOutput := out2 }
  let ext3 : Array Nat := #[5]
  let some out3 := genGreedy sDense tables wDense (t1.tokens ++ t2.tokens ++ ext3) 2
    | do IO.println "FAIL: could not generate turn 3 greedy output"; return 1
  let t3 : Turn := { externalInput := ext3, modelOutput := out3 }
  let honestSession : List Turn := [t1, t2, t3]
  let incHonest := sessionMatchesExact sDense tables wDense honestSession
  let fullHonest := fullSessionMatchesExact sDense tables wDense honestSession
  IO.println s!"[Session Honest] incremental={incHonest}, full={fullHonest}"
  if !incHonest || !fullHonest then
    IO.println "FAIL: honest session should pass"
    return 1
  let forgedOut2 := out2.set! 0 ((out2.entry 0 + 1) % sDense.vocabulary)
  let forgedSession : List Turn := [t1, { externalInput := ext2, modelOutput := forgedOut2 }, t3]
  let incForged := sessionMatchesExact sDense tables wDense forgedSession
  let fullForged := fullSessionMatchesExact sDense tables wDense forgedSession
  IO.println s!"[Session Forged] incremental={incForged}, full={fullForged}"
  if incForged || fullForged then
    IO.println "FAIL: forged session should fail"
    return 1

  -- 4. Negative range-condition overflow test:
  --    Token 5 (first appearing in Turn 2) gets an enormous embedding row >= 2^40 so
  --    sumSquares >= 2^80 > 2^78, failing condition 1 (`normOk`) on Turn 2.
  let hugeVal : Int := (2 : Int) ^ 40
  let badEmb := wDense.embedding.set! 5 (tabulate sDense.width fun _ => hugeVal)
  let wOverflow : Weights := { wDense with embedding := badEmb }
  if !wellFormed sDense tables wOverflow then
    IO.println "FAIL: overflow fixture should still be wellFormed"
    return 1
  let resOver := runTurns sDense tables wOverflow turns
  IO.println s!"[Range Overflow Test] wellFormed=true"
  for k in List.range turns.length do
    let pref := flattenTurns (turns.take (k + 1))
    let inc := (resOver.entry k).nextToken?
    let full := IntegerTransformer.model sDense tables wOverflow pref
    IO.println s!"  turn {k + 1} (len={pref.size}): incremental={inc}, full={full}, pastOk={(resOver.entry k).nextKV.pastOk}"
    if inc != full then
      IO.println s!"FAIL: overflow test mismatch on turn {k + 1}"
      return 1
  if (resOver.entry 0).nextToken?.isNone then
    IO.println "FAIL: overflow test turn 1 should succeed"
    return 1
  if (resOver.entry 1).nextToken?.isSome || (resOver.entry 2).nextToken?.isSome then
    IO.println "FAIL: overflow test turns 2 & 3 should return none"
    return 1

  IO.println "ALL TESTS PASSED."
  return 0

end KVProveTest

def main : IO UInt32 :=
  KVProveTest.runTestSuite
