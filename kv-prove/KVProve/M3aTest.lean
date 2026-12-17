import KVProve

/-!
# Milestone 3a End-to-End & Adversarial Test Suite (`kv-m3a-test`)

Tests the cryptographic core, Goldilocks multilinear Sumcheck, blinded `perTurn` KV-block
commitments, folded past-KV openings, cross-turn attention proving/verifying on real
`firstLayersChunk` / `runChunk` outputs from the tiny synthetic Dense GQA model, and
concrete BLAKE2b `InputReceipt` MACs:

1. Honest 3-turn Dense GQA cross-turn attention + folded KV opening accepts (`PASS`).
2. All 4 adversarial attacks MUST be rejected (`accept = false`):
   - (a) Tampered past KV entry
   - (b) Swapped KV block root
   - (c) Corrupted Sumcheck round polynomial
   - (d) Invalid `InputReceipt` MAC
-/

open IntegerTransformer
open OnBytes
open KVProve

#print axioms KVProve.merkle_verifyPath_complete
#print axioms KVProve.sumcheck_complete

namespace KVProveM3aTest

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

def mkSettings (experts : Nat) : Settings :=
  { positions := 16, layers := 2, width := 8, queryHeads := 2, keyValueHeads := 1
    headDim := 4, hidden := 16, expertHidden := 8, experts := experts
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

/-- Format first 8 bytes of a 32-byte digest as hex for readable logs. -/
def digestShortHex (d : ByteArray) : String :=
  let hexDigit (n : Nat) : Char :=
    if n < 10 then Char.ofNat (48 + n) else Char.ofNat (87 + n)
  let n := min 8 d.size
  (List.range n).foldl (fun acc i =>
    let b := (d.get! i).toNat
    acc.push (hexDigit (b / 16)) |>.push (hexDigit (b % 16))) ""

/-- Run the Milestone 3a honest + 4-attack adversarial suite. -/
def runM3aTests : IO UInt32 := do
  IO.println "================================================================================"
  IO.println "MILESTONE 3a: CRYPTOGRAPHIC CORE, SUMCHECK & FOLDED KV-CACHE SEAM TEST SUITE"
  IO.println "================================================================================"

  -- 1. Build tiny synthetic Dense GQA fixture (L=2, d=8, H=2, Gk=1, dh=4, hidden=16, V=16)
  let s := mkSettings 0
  let tables := mkTables 16 4
  let weights := mkWeights s
  if !wellFormed s tables weights then
    IO.println "FAIL: dense GQA fixture is not wellFormed"
    return 1

  let macKey : ByteArray := blake2bHash "KVProve/TestKey" "tool-mac-secret-key-v1".toUTF8
  let receiptVerifier := verifyReceiptMAC macKey
  let weightRoot : Digest := blake2bHash "KVProve/Weights" "synthetic-dense-gqa-v1".toUTF8

  let turns : Array (Array Nat) := #[#[1, 2, 3], #[4, 5], #[6, 7, 8]]
  let mut st : SessionState := SessionState.init weightRoot
  let mut pastKV : KVCache := KVCache.empty s.layers
  let mut warmBlocks : Array ProverKVBlock := #[]

  -- Keep Turn 3 artifacts for adversarial attack tests
  let mut stBeforeT3 : SessionState := st
  let mut pastKVBeforeT3 : KVCache := pastKV
  let mut warmBeforeT3 : Array ProverKVBlock := #[]
  let mut layersT3 : Array Layer := #[]
  let mut newBlksT3 : Array LayerKV := #[]
  let mut proofT3 : AttnTurnProof := default
  let mut pubT3 : AttnTurnPublic := default
  let mut rcptT3 : InputReceipt := default

  IO.println "\n[1] Honest 3-Turn Dense GQA Cross-Turn Attention + Folded KV Opening"
  for t in List.range turns.size do
    let chunk := turns[t]!
    let embNew := chunk.map fun tok => weights.embedding.entry tok
    let (chunkLayers, newBlocks) := firstLayersChunk s tables weights pastKV embNew s.layers
    let res := runChunk s tables weights pastKV chunk
    if res.nextToken?.isNone then
      IO.println s!"FAIL: runChunk returned none on turn {t + 1}"
      return 1
    let argsHash := blake2bHash "KVProve/Args" (s!"turn-{t}-args").toUTF8
    let rcpt := signReceiptMAC macKey t argsHash "tool-exec-v1" chunk
    let turnSeed := blake2bHash "KVProve/Seed" (s!"fresh-turn-seed-{t}").toUTF8
    let (proof, newProverBlk, pub) :=
      proveAttnTurn s st pastKV warmBlocks chunkLayers newBlocks chunk chunk.size
        turnSeed (some rcpt) (blindingRows := 4) (numQueries := 8)

    -- Save Turn 3 inputs/outputs before advancing state
    if t == 2 then
      stBeforeT3 := st
      pastKVBeforeT3 := pastKV
      warmBeforeT3 := warmBlocks
      layersT3 := chunkLayers
      newBlksT3 := newBlocks
      proofT3 := proof
      pubT3 := pub
      rcptT3 := rcpt

    -- Verify against real `attendHeadKV` scores on turns with past blocks
    if warmBlocks.size > 0 then
      let sp0 := proof.scoreProofs[0]!
      let hd0 := ((chunkLayers.entry sp0.layer).attention.heads.entry sp0.queryPos).entry sp0.head
      let expectedS0 := intToE (hd0.scores.entry 0)
      if sp0.claimedScores[0]! != expectedS0 then
        IO.println s!"FAIL: score[0] mismatch vs attendHeadKV on turn {t + 1}"
        return 1

    match verifyAttnTurn s st pub proof receiptVerifier (numQueries := 8) with
    | none =>
      IO.println s!"  Turn {t + 1}: REJECTED (UNEXPECTED FAIL)"
      return 1
    | some stNext =>
      IO.println s!"  Turn {t + 1} (chunk={chunk.size}, past={st.totalTokens}, pastBlks={st.kvBlocks.size}): scoreProofs={proof.scoreProofs.size}, valMixProofs={proof.valueMixProofs.size}, root={digestShortHex proof.newKVCommit.merkleRoot}.., seal={digestShortHex stNext.transcriptSeal}.. -> PASS"
      st := stNext
      pastKV := res.nextKV
      warmBlocks := warmBlocks.push newProverBlk

  -- 2. Adversarial Attack Suite (all 4 MUST return accept = false)
  IO.println "\n[2] Adversarial Attack Suite (on Turn 3 with 2 committed past KV blocks)"

  -- Attack (a): Tampered past KV entry
  -- Corrupt entry (row 0, col 0) inside Alice's warm block 0 while Bob still holds the honest root!
  let blk0 := warmBeforeT3[0]!
  let row0 := blk0.rows[0]!
  let badVal := addE (row0[0]!) oneE
  let badRow0 := row0.set! 0 badVal
  let badRows := blk0.rows.set! 0 badRow0
  let col0 := blk0.cols[0]!
  let badCol0 := col0.set! 0 badVal
  let badCols := blk0.cols.set! 0 badCol0
  let tamperedBlk0 : ProverKVBlock := { blk0 with rows := badRows, cols := badCols }
  let tamperedWarm := warmBeforeT3.set! 0 tamperedBlk0
  let turnSeedT3 := blake2bHash "KVProve/Seed" "fresh-turn-seed-2".toUTF8
  let (proofAttackA, _, pubAttackA) :=
    proveAttnTurn s stBeforeT3 pastKVBeforeT3 tamperedWarm layersT3 newBlksT3
      turns[2]! turns[2]!.size turnSeedT3 (some rcptT3) (blindingRows := 4) (numQueries := 8)
  let acceptA := (verifyAttnTurn s stBeforeT3 pubAttackA proofAttackA receiptVerifier 8).isSome
  IO.println s!"  Attack (a) Tampered past KV entry       : accept={acceptA} -> {if !acceptA then "REJECTED (PASS)" else "ACCEPTED (FAIL)"}"
  if acceptA then return 1

  -- Attack (b): Swapped KV block root in Bob's SessionState
  let swappedBlks := #[stBeforeT3.kvBlocks[1]!, stBeforeT3.kvBlocks[0]!]
  let stSwapped : SessionState := { stBeforeT3 with kvBlocks := swappedBlks }
  let acceptB := (verifyAttnTurn s stSwapped pubT3 proofT3 receiptVerifier 8).isSome
  IO.println s!"  Attack (b) Swapped KV block root        : accept={acceptB} -> {if !acceptB then "REJECTED (PASS)" else "ACCEPTED (FAIL)"}"
  if acceptB then return 1

  -- Attack (c): Corrupted Sumcheck round polynomial
  let sp0 := proofT3.scoreProofs[0]!
  let r0 := sp0.sumcheck.rounds[0]!
  let badR0 : RoundPoly := { r0 with c0 := addE r0.c0 oneE }
  let badSC : SumcheckProof := { rounds := sp0.sumcheck.rounds.set! 0 badR0 }
  let badSP0 : CrossScoreStepProof := { sp0 with sumcheck := badSC }
  let proofAttackC : AttnTurnProof :=
    { proofT3 with scoreProofs := proofT3.scoreProofs.set! 0 badSP0 }
  let acceptC := (verifyAttnTurn s stBeforeT3 pubT3 proofAttackC receiptVerifier 8).isSome
  IO.println s!"  Attack (c) Corrupted Sumcheck round poly: accept={acceptC} -> {if !acceptC then "REJECTED (PASS)" else "ACCEPTED (FAIL)"}"
  if acceptC then return 1

  -- Attack (d): Invalid InputReceipt MAC
  let badSig := blake2bHash "KVProve/Fake" "forged-mac-signature".toUTF8
  let badRcpt : InputReceipt := { rcptT3 with signature := badSig }
  let proofAttackD : AttnTurnProof := { proofT3 with receipt? := some badRcpt }
  let acceptD := (verifyAttnTurn s stBeforeT3 pubT3 proofAttackD receiptVerifier 8).isSome
  IO.println s!"  Attack (d) Invalid InputReceipt MAC     : accept={acceptD} -> {if !acceptD then "REJECTED (PASS)" else "ACCEPTED (FAIL)"}"
  if acceptD then return 1

  IO.println "\nALL MILESTONE 3a TESTS PASSED (Honest 3-turn + 4/4 Adversarial Rejections)."
  return 0

end KVProveM3aTest

def main : IO UInt32 :=
  KVProveM3aTest.runM3aTests
