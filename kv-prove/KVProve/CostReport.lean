import KVProve.CostModel

/-!
# Cost Model Calibration & Comparative Report Executable (`kv-cost-report`)

1. Runs a **calibration sanity check** on Llama-4 Maverick 400B (`N = 1, c = 1024`) verifying
   `batch = 1` (~58.8 s), `batch = 8` (~13.4 s/req), `batch = 24` (~9.2 s/req), and proof size
   (~18.78 MB) match FlashProve's `docs/figures.tsv` within tight tolerance.
2. Prints comparison tables for **Tiny GQA**, **Llama-3.1 8B** (VRAM-resident),
   **Llama-3.1 70B** (VRAM-resident), and **Llama-4 Maverick 400B** (232 GB PCIe-streamed)
   across `N ∈ {1, 2, 5, 10, 20}`, `c ∈ {16, 64, 128, 256}`, `batch ∈ {1, 8, 24}`,
   `KVLayout` (`perTurn` vs. `paged`), `KVOpeningMode` (`perBlock` vs. `folded`), and
   `WeightOpenMode` (`temporalBatch k` for `k ∈ {1, 5, 10}`).
-/

open IntegerTransformer
open KVProve

namespace KVProveReport

/-- Format integer `val / 100` with 2 decimal places (e.g. `1878 -> "18.78"`). -/
def fmtFixed2 (centi : Nat) : String :=
  let whole := centi / 100
  let frac := centi % 100
  let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
  s!"{whole}.{fracStr}"

/-- Format microseconds as seconds with 2 decimal places (`58796000 -> "58.79"`). -/
def fmtUsAsSec (us : Nat) : String :=
  fmtFixed2 ((us + 5000) / 10000)

/-- Format bytes as MB (10^6 bytes, matching `docs/figures.tsv`) with 2 decimal places. -/
def fmtBytesAsMB (b : Nat) : String :=
  fmtFixed2 ((b + 5000) / 10000)

/-- Format ratio `num / den` as `X.XXx` (returns `"--"` if `den == 0`). -/
def fmtRatio (num den : Nat) : String :=
  if den == 0 then "--" else fmtFixed2 ((num * 100 + den / 2) / den) ++ "x"

/-- Format percentage `num / den` as `XX.X%`. -/
def fmtPct1 (num den : Nat) : String :=
  if den == 0 then "0.0%"
  else
    let tenths := (num * 1000 + den / 2) / den
    s!"{tenths / 10}.{tenths % 10}%"

/-- Left-pad string to width `w`. -/
def padL (w : Nat) (s : String) : String :=
  if s.length >= w then s else String.ofList (List.replicate (w - s.length) ' ') ++ s

/-- Right-pad string to width `w`. -/
def padR (w : Nat) (s : String) : String :=
  if s.length >= w then s else s ++ String.ofList (List.replicate (w - s.length) ' ')

/-- Find the smallest `N ∈ [1..maxN]` where Incremental beats Naive on wall-clock time. -/
def wallCrossoverTurn (s : Settings) (hw : HardwareProfile) (c B : Nat)
    (layout : KVLayout) (kvOpen : KVOpeningMode) (wMode : WeightOpenMode)
    (maxN : Nat := 20) : Option Nat :=
  (List.range maxN).findSome? fun idx =>
    let N := idx + 1
    let sched : TurnSchedule :=
      { turns := N, chunkSize := c, concurrentBatch := B,
        kvLayout := layout, kvOpenMode := kvOpen, weightOpenMode := wMode }
    let naive := evalNaive s hw sched
    let inc := evalIncremental s hw sched
    if inc.totalWallUs < naive.totalWallUs then some N else none

/-- Find the smallest `N ∈ [1..maxN]` where Incremental beats Naive on total trace+KV elements. -/
def traceCrossoverTurn (s : Settings) (c : Nat) (layout : KVLayout)
    (budget : BlindingBudget := BlindingBudget.flashProveDefault) (maxN : Nat := 20) : Option Nat :=
  (List.range maxN).findSome? fun idx =>
    let N := idx + 1
    let naiveE := naiveFullLayerTrace s N c
    let incE := incrementalFullLayerTrace s N c + incrementalKVCommittedElems s N c layout budget
    if incE < naiveE then some N else none

def runCalibrationCheck : IO Bool := do
  IO.println "================================================================================"
  IO.println "1. CALIBRATION SANITY CHECK (Llama-4 Maverick 400B, N=1, c=1024 vs docs/figures.tsv)"
  IO.println "================================================================================"
  let s := maverickSettings
  let hw := hw400B
  let sched1 : TurnSchedule := { turns := 1, chunkSize := 1024, concurrentBatch := 1 }
  let sched8 : TurnSchedule := { turns := 1, chunkSize := 1024, concurrentBatch := 8 }
  let sched24 : TurnSchedule := { turns := 1, chunkSize := 1024, concurrentBatch := 24 }
  let c1 := evalNaive s hw sched1
  let c8 := evalNaive s hw sched8
  let c24 := evalNaive s hw sched24
  let r1 := evalRooflineNaive s hw sched1
  let r8 := evalRooflineNaive s hw sched8
  let r24 := evalRooflineNaive s hw sched24
  let ok1 := (c1.totalWallUs >= 58_000_000) && (c1.totalWallUs <= 59_600_000)
  let ok8 := (c8.totalWallUs >= 13_000_000) && (c8.totalWallUs <= 14_000_000)
  let ok24 := (c24.totalWallUs >= 9_000_000) && (c24.totalWallUs <= 9_400_000)
  let okPf := (c1.lastTurnProofBytes >= 18_680_000) && (c1.lastTurnProofBytes <= 18_880_000)
  let okR1 := (r1.totalWallUs >= 58_200_000) && (r1.totalWallUs <= 59_400_000)
  let okR8 := (r8.totalWallUs >= 13_280_000) && (r8.totalWallUs <= 13_550_000)
  let okR24 := (r24.totalWallUs >= 9_110_000) && (r24.totalWallUs <= 9_300_000)
  IO.println s!"  batch=1  wall time : linear = {fmtUsAsSec c1.totalWallUs} s | roofline = {fmtUsAsSec r1.totalWallUs} s | figures.tsv = 58.80 s | pass={ok1 && okR1}"
  IO.println s!"  batch=8  wall time : linear = {fmtUsAsSec c8.totalWallUs} s | roofline = {fmtUsAsSec r8.totalWallUs} s | figures.tsv = 13.41 s | pass={ok8 && okR8}"
  IO.println s!"  batch=24 wall time : linear = {fmtUsAsSec c24.totalWallUs} s | roofline = {fmtUsAsSec r24.totalWallUs} s | figures.tsv =  9.21 s | pass={ok24 && okR24}"
  IO.println s!"  proof size         : model  = {fmtBytesAsMB c1.lastTurnProofBytes} MB                       | figures.tsv = 18.78 MB | pass={okPf}"
  IO.println s!"  commit time (ref)  : {calCommitTime400BMs / 60000}m {(calCommitTime400BMs % 60000) / 1000}s | leaf-table budget = {calLeafTableBatches} batches/leaf"
  let allOk := ok1 && ok8 && ok24 && okPf && okR1 && okR8 && okR24
  IO.println s!"  CALIBRATION STATUS : {if allOk then "PASS" else "FAIL"}\n"
  return allOk

def printGQAAndBlindingTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "2. GQA KV-TO-TRACE FRACTION & SHORT-CHUNK BLINDING/PADDING OVERHEAD"
  IO.println "================================================================================"
  let models : List (String × Settings) :=
    [("Tiny GQA (2L)", tinyGQASettings),
     ("Llama-3.1 8B (32L)", llama8BSettings),
     ("Llama-3.1 70B (80L)", llama70BSettings),
     ("Maverick 400B (48L)", maverickSettings)]
  IO.println (padR 22 "Model" ++ padL 10 "GQA H:Gk" ++ padL 12 "KV/Layer" ++
    padL 12 "Trace/Layer" ++ padL 10 "KV/Trace" ++ padL 12 "Xover(c=16)" ++ padL 12 "Xover(c=128)")
  for (name, s) in models do
    let kvL := kvElemsPerTokenLayer s
    let trL := layerTraceElemsPerToken s
    let x16 := match traceCrossoverTurn s 16 .perTurn with | some n => s!"N={n}" | none => ">20"
    let x128 := match traceCrossoverTurn s 128 .perTurn with | some n => s!"N={n}" | none => ">20"
    IO.println (padR 22 name ++ padL 10 s!"{s.queryHeads}:{s.keyValueHeads}" ++
      padL 12 s!"{kvL}" ++ padL 12 s!"{trL}" ++ padL 10 (fmtPct1 kvL trL) ++
      padL 12 x16 ++ padL 12 x128)
  IO.println ""
  IO.println "  Short-chunk blinding/padding overhead (blindingRows = 64, Maverick 400B):"
  IO.println ("  " ++ padR 10 "Chunk c" ++ padL 14 "perTurn Rows" ++ padL 14 "perTurn KV/Tr" ++
    padL 14 "paged64 Rows" ++ padL 14 "paged128 Rows" ++ padL 14 "Blinding/Raw")
  let b := BlindingBudget.flashProveDefault
  for c in [16, 64, 128, 256] do
    let rPT := kvCommittedRowsPerTurn c .perTurn b
    let rP64 := kvCommittedRowsPerTurn c (.paged 64) b
    let rP128 := kvCommittedRowsPerTurn c (.paged 128) b
    let kvE := incrementalKVCommittedElems maverickSettings 1 c .perTurn b
    let trE := incrementalFullLayerTrace maverickSettings 1 c
    let rawE := incrementalKVRawElems maverickSettings 1 c
    IO.println ("  " ++ padR 10 s!"c={c}" ++ padL 14 s!"{rPT}" ++ padL 14 (fmtPct1 kvE trE) ++
      padL 14 s!"{rP64}" ++ padL 14 s!"{rP128}" ++ padL 14 (fmtPct1 (kvE - rawE) rawE))
  IO.println ""

def printMultiTurnTable (title : String) (s : Settings) (hw : HardwareProfile)
    (c : Nat) (batches : List Nat) : IO Unit := do
  IO.println s!"--- {title} (c={c}, KV=perTurn+folded, Weights=everyTurn) ---"
  IO.println (padR 8 "Batch" ++ padL 5 "N" ++ padL 12 "Naive(s)" ++ padL 12 "Inc(s)" ++
    padL 12 "OneShot(s)" ++ padL 10 "Speedup" ++ padL 11 "Trace+KV%" ++
    padL 11 "WtOpen%" ++ padL 10 "Proof(MB)")
  for B in batches do
    for N in [1, 2, 5, 10, 20] do
      let sched : TurnSchedule :=
        { turns := N, chunkSize := c, concurrentBatch := B,
          kvLayout := .perTurn, kvOpenMode := .folded, weightOpenMode := .everyTurn }
      let naive := evalNaive s hw sched
      let inc := evalIncremental s hw sched
      let one := evalOneShot s hw sched
      IO.println (padR 8 s!"B={B}" ++ padL 5 s!"{N}" ++
        padL 12 (fmtUsAsSec naive.totalWallUs) ++
        padL 12 (fmtUsAsSec inc.totalWallUs) ++
        padL 12 (fmtUsAsSec one.totalWallUs) ++
        padL 10 (fmtRatio naive.totalWallUs inc.totalWallUs) ++
        padL 11 (fmtPct1 inc.traceAndKVWallUs inc.totalWallUs) ++
        padL 11 (fmtPct1 inc.weightOpenWallUs inc.totalWallUs) ++
        padL 10 (fmtBytesAsMB inc.lastTurnProofBytes))
    let xover := match wallCrossoverTurn s hw c B .perTurn .folded .everyTurn with
      | some n => s!"N={n}"
      | none => ">20"
    IO.println s!"  -> Wall-clock crossover (B={B}, c={c}): {xover}"
  IO.println ""

def printTemporalBatchTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "4. TEMPORAL WEIGHT-OPENING BATCHING (N=10, c=128, k ∈ {1, 5, 10})"
  IO.println "================================================================================"
  IO.println (padR 22 "Model / Batch" ++ padL 6 "k" ++ padL 9 "WtOpens" ++
    padL 12 "Naive(s)" ++ padL 12 "Inc(s)" ++ padL 12 "OneShot(s)" ++
    padL 10 "Speedup" ++ padL 11 "WtOpen%" ++ padL 11 "LeafUsed%")
  let configs : List (String × Settings × HardwareProfile × Nat) :=
    [("Maverick 1xH100 B=1", maverickSettings, maverick400B_1xH100, 1),
     ("Maverick 1xH100 B=8", maverickSettings, maverick400B_1xH100, 8),
     ("Maverick 1xH100 B=24", maverickSettings, maverick400B_1xH100, 24),
     ("Maverick 8xH100 B=1", maverickSettings, maverick400B_8xH100, 1),
     ("Maverick 8xH100 B=24", maverickSettings, maverick400B_8xH100, 24),
     ("Llama-3.1 70B B=1", llama70BSettings, hw70B, 1),
     ("Llama-3.1 8B  B=1", llama8BSettings, hw8B, 1)]
  for (label, s, hw, B) in configs do
    for k in [1, 5, 10] do
      let wMode := if k == 1 then WeightOpenMode.everyTurn else WeightOpenMode.temporalBatch k
      let sched : TurnSchedule :=
        { turns := 10, chunkSize := 128, concurrentBatch := B,
          kvLayout := .perTurn, kvOpenMode := .folded, weightOpenMode := wMode }
      let naive := evalNaive s hw sched
      let inc := evalIncremental s hw sched
      let one := evalOneShot s hw sched
      IO.println (padR 22 label ++ padL 6 s!"k={k}" ++ padL 9 s!"{inc.weightOpenings}" ++
        padL 12 (fmtUsAsSec naive.totalWallUs) ++
        padL 12 (fmtUsAsSec inc.totalWallUs) ++
        padL 12 (fmtUsAsSec one.totalWallUs) ++
        padL 10 (fmtRatio naive.totalWallUs inc.totalWallUs) ++
        padL 11 (fmtPct1 inc.weightOpenWallUs inc.totalWallUs) ++
        padL 11 (fmtPct1 inc.leafBatchesConsumed calLeafTableBatches))
  IO.println ""

def printProofSizeTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "5. PROOF-SIZE SCALING: FOLDED O(1) vs. PER-BLOCK O(t) (c=128, everyTurn)"
  IO.println "================================================================================"
  IO.println (padR 18 "Model" ++ padL 5 "N" ++ padL 14 "NaiveLast(MB)" ++
    padL 15 "FoldedLast(MB)" ++ padL 17 "PerBlockLast(MB)" ++ padL 15 "FoldedBound(MB)")
  let models : List (String × Settings) :=
    [("Llama-3.1 8B", llama8BSettings),
     ("Llama-3.1 70B", llama70BSettings),
     ("Maverick 400B", maverickSettings)]
  for (name, s) in models do
    let bound := foldedProofSizeBound s 128
    for N in [1, 2, 5, 10, 20] do
      let naiveB := flashProveProofBytes s (N * 128)
      let foldedB := (incrementalTurnProofShape s 128 (N - 1) .perTurn .folded .everyTurn).totalBytes
      let perBlkB := (incrementalTurnProofShape s 128 (N - 1) .perTurn .perBlock .everyTurn).totalBytes
      IO.println (padR 18 name ++ padL 5 s!"{N}" ++
        padL 14 (fmtBytesAsMB naiveB) ++
        padL 15 (fmtBytesAsMB foldedB) ++
        padL 17 (fmtBytesAsMB perBlkB) ++
        padL 15 (fmtBytesAsMB bound))
  IO.println ""

def printChunkSweepTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "6. CHUNK-SIZE SWEEP (N=10, c ∈ {16, 64, 128, 256}, folded, everyTurn)"
  IO.println "================================================================================"
  IO.println (padR 22 "Model / Batch" ++ padL 7 "c" ++ padL 12 "Naive(s)" ++
    padL 12 "Inc(s)" ++ padL 10 "Speedup" ++ padL 12 "KV/Trace%" ++ padL 11 "WtOpen%")
  let configs : List (String × Settings × HardwareProfile × Nat) :=
    [("Llama-3.1 8B  B=1", llama8BSettings, hw8B, 1),
     ("Llama-3.1 70B B=1", llama70BSettings, hw70B, 1),
     ("Maverick 1xH100 B=1", maverickSettings, maverick400B_1xH100, 1),
     ("Maverick 1xH100 B=24", maverickSettings, maverick400B_1xH100, 24),
     ("Maverick 8xH100 B=1", maverickSettings, maverick400B_8xH100, 1),
     ("Maverick 8xH100 B=24", maverickSettings, maverick400B_8xH100, 24)]
  for (label, s, hw, B) in configs do
    for c in [16, 64, 128, 256] do
      let sched : TurnSchedule :=
        { turns := 10, chunkSize := c, concurrentBatch := B,
          kvLayout := .perTurn, kvOpenMode := .folded, weightOpenMode := .everyTurn }
      let naive := evalNaive s hw sched
      let inc := evalIncremental s hw sched
      IO.println (padR 22 label ++ padL 7 s!"c={c}" ++
        padL 12 (fmtUsAsSec naive.totalWallUs) ++
        padL 12 (fmtUsAsSec inc.totalWallUs) ++
        padL 10 (fmtRatio naive.totalWallUs inc.totalWallUs) ++
        padL 12 (fmtPct1 inc.kvCommittedElems inc.traceElems) ++
        padL 11 (fmtPct1 inc.weightOpenWallUs inc.totalWallUs))
  IO.println ""

def printLockedBaselineTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "7. MILESTONE 3b LOCKED BASELINE (ProverConfig.m3bBaseline, Exact Algebraic Counts)"
  IO.println "================================================================================"
  IO.println "  Config: kvCompaction=uncompacted, kvLeafEncoding=extE24 (24B), matmulBatch=separate7,"
  IO.println "          merkleOpen=individual, activationMode=explicitInProof"
  IO.println ""
  IO.println "  (a) Tiny Synthetic GQA (L=2, d=8, H=2, Gk=1, dh=4, hidden=16, V=16, c=4, blind=4, q=16):"
  IO.println ("  " ++ padR 7 "Turn" ++ padL 11 "ActivePast" ++ padL 8 "KVRows" ++
    padL 12 "DetScRounds" ++ padL 13 "MerkleHashes" ++ padL 13 "PastKVHashes" ++
    padL 13 "LogUpEntries" ++ padL 13 "DetProof(B)" ++ padL 13 "PastKV(B)")
  for t in [0, 1, 2] do
    let c := m3bBaselineTurnCost tinyGQASettings t 4 13 4 16 #[] ProverConfig.m3bBaseline
    IO.println ("  " ++ padR 7 s!"T={t + 1}" ++
      padL 11 s!"{c.activePastKVBlocks}" ++
      padL 8 s!"{c.kvRowsCommitted}" ++
      padL 12 s!"{c.deterministicSumcheckRounds}" ++
      padL 13 s!"{c.merkleHashes}" ++
      padL 13 s!"{c.pastKVOpeningHashes}" ++
      padL 13 s!"{c.logupEntries}" ++
      padL 13 s!"{c.deterministicProofBytes}" ++
      padL 13 s!"{c.pastKVOpeningBytes}")
  IO.println "  (Note: data-dependent ActiveTableLogUp sizes add exact `20*a + 72*log2Ceil a` B per active table.)"
  IO.println ""
  IO.println "  (b) Production 8B / 70B / 400B Uncompacted O(t) Past-KV Merkle-Path Term (c=128, q=16):"
  IO.println ("  " ++ padR 18 "Model" ++ padL 5 "N" ++ padL 11 "ActivePast" ++
    padL 15 "IdealFold(MB)" ++ padL 16 "Uncompacted(MB)" ++ padL 16 "PastMerkle(KB)")
  let prodModels : List (String × Settings) :=
    [("Llama-3.1 8B", llama8BSettings),
     ("Llama-3.1 70B", llama70BSettings),
     ("Maverick 400B", maverickSettings)]
  for (name, s) in prodModels do
    for N in [1, 5, 10, 20] do
      let t := N - 1
      let ideal := incrementalTurnProofShape s 128 t .perTurn .folded .everyTurn
      let uncomp := incrementalTurnProofShapeCfg s 128 t .perTurn .folded .everyTurn
        ProverConfig.m3bBaseline 16
      let extraKB := (uncomp.kvOpeningBytes - ideal.kvOpeningBytes + 500) / 1000
      IO.println ("  " ++ padR 18 name ++ padL 5 s!"{N}" ++
        padL 11 s!"{activePastKVBlocks t .uncompacted}" ++
        padL 15 (fmtBytesAsMB ideal.totalBytes) ++
        padL 16 (fmtBytesAsMB uncomp.totalBytes) ++
        padL 16 s!"{extraKB}")
  IO.println ""

def printRooflineStageRow (fitsVRAM : Bool) (st : RooflineStageCost) : IO Unit := do
  let isPCIeStage := st.stageName == "weightOpen" && !fitsVRAM
  let hbmUs := if isPCIeStage then 0 else st.bandwidthUs
  let pcieUs := if isPCIeStage then st.bandwidthUs else 0
  IO.println ("    " ++ padR 12 st.stageName ++
    padL 12 (fmtUsAsSec st.computeUs) ++
    padL 12 (fmtUsAsSec hbmUs) ++
    padL 12 (fmtUsAsSec pcieUs) ++
    padL 14 (fmtUsAsSec st.commUs) ++
    padL 12 (fmtUsAsSec st.totalUs) ++
    padL 14 st.bottleneck.label)

def printRooflineClusterTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "8. ROOFLINE & MULTI-GPU CLUSTER BREAKDOWN (Layer 2, N=10, c=128, Incremental KV)"
  IO.println "================================================================================"
  IO.println "  Hardware ceilings: H100 SXM5 HBM3=3350 GB/s/GPU, PCIe Gen5=64 GB/s,"
  IO.println "                     NVLink 4.0=900 GB/s/GPU, Sumcheck barrier=15 us (numGPUs>1)"
  IO.println ""
  IO.println "  (a) Session-Level Roofline Summary (N=10, c=128, perTurn+folded):"
  IO.println ("  " ++ padR 27 "Cluster / Batch / k" ++ padL 5 "GPUs" ++
    padL 11 "Compute(s)" ++ padL 10 "HBM3(s)" ++ padL 10 "PCIe(s)" ++
    padL 12 "NVLink(s)" ++ padL 11 "Total(s)" ++ padL 14 "Bottleneck")
  let summaryConfigs : List (String × Settings × HardwareProfile × Nat × WeightOpenMode) :=
    [("Llama-3.1 8B  1xH100 B=1", llama8BSettings, hw8B, 1, .everyTurn),
     ("Llama-3.1 70B 1xH100 B=1", llama70BSettings, hw70B, 1, .everyTurn),
     ("Maverick 400B 1xH100 B=1", maverickSettings, maverick400B_1xH100, 1, .everyTurn),
     ("Maverick 400B 1xH100 B=24", maverickSettings, maverick400B_1xH100, 24, .everyTurn),
     ("Maverick 400B 1xH100 k=10", maverickSettings, maverick400B_1xH100, 1, .temporalBatch 10),
     ("Maverick 400B 8xH100 B=1", maverickSettings, maverick400B_8xH100, 1, .everyTurn),
     ("Maverick 400B 8xH100 B=24", maverickSettings, maverick400B_8xH100, 24, .everyTurn)]
  for (label, s, hw, B, wMode) in summaryConfigs do
    let sched : TurnSchedule :=
      { turns := 10, chunkSize := 128, concurrentBatch := B,
        kvLayout := .perTurn, kvOpenMode := .folded, weightOpenMode := wMode }
    let r := evalRooflineIncremental s hw sched
    IO.println ("  " ++ padR 27 label ++ padL 5 s!"{r.numGPUs}" ++
      padL 11 (fmtUsAsSec r.totalComputeUs) ++
      padL 10 (fmtUsAsSec r.totalHbmUs) ++
      padL 10 (fmtUsAsSec r.totalPcieUs) ++
      padL 12 (fmtUsAsSec r.totalCommUs) ++
      padL 11 (fmtUsAsSec r.totalWallUs) ++
      padL 14 r.dominantBottleneck.label)
  IO.println ""
  IO.println "  (b) Per-Stage Roofline Breakdown (N=10, c=128, B=1, everyTurn):"
  let detailConfigs : List (String × Settings × HardwareProfile) :=
    [("Llama-3.1 8B (1x H100, 5GB VRAM)", llama8BSettings, hw8B),
     ("Llama-3.1 70B (1x H100, 38GB VRAM)", llama70BSettings, hw70B),
     ("Maverick 400B (1x H100, 232GB PCIe)", maverickSettings, maverick400B_1xH100),
     ("Maverick 400B (8x H100, 232GB VRAM)", maverickSettings, maverick400B_8xH100)]
  for (label, s, hw) in detailConfigs do
    let sched : TurnSchedule :=
      { turns := 10, chunkSize := 128, concurrentBatch := 1,
        kvLayout := .perTurn, kvOpenMode := .folded, weightOpenMode := .everyTurn }
    let r := evalRooflineIncremental s hw sched
    IO.println s!"  --- {label} | Total={fmtUsAsSec r.totalWallUs} s | Dominant={r.dominantBottleneck.label} ---"
    IO.println ("    " ++ padR 12 "Stage" ++ padL 12 "Compute(s)" ++ padL 12 "HBM3(s)" ++
      padL 12 "PCIe(s)" ++ padL 14 "NVLink+Sync(s)" ++ padL 12 "Total(s)" ++ padL 14 "Bottleneck")
    printRooflineStageRow r.fitsInVRAM r.rsEncode
    printRooflineStageRow r.fitsInVRAM r.merkleHash
    printRooflineStageRow r.fitsInVRAM r.sumcheck
    printRooflineStageRow r.fitsInVRAM r.weightOpen
    printRooflineStageRow r.fitsInVRAM r.kvOpen
  IO.println ""

def fmtActReduction (x : Nat) : String :=
  if x <= 1 then "1x" else s!"{x}x"

def printFormalAblationTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "9. FORMAL ABLATION TABLE (Layer 1 Attribution + Layer 2 Roofline Interactions)"
  IO.println "================================================================================"
  IO.println "  (a) Step-by-Step Optimization Ladder (Llama-3.1 8B, N=10, c=128, 1xH100 B=1, q=128):"
  IO.println ("  " ++ padR 35 "Optimization Step" ++ padL 6 "Roots" ++ padL 5 "Leaf" ++
    padL 4 "MM" ++ padL 7 "Rounds" ++ padL 9 "Barriers" ++ padL 10 "Turn(MB)" ++
    padL 11 "Clear(MB)" ++ padL 9 "Wall(s)" ++ padL 9 "Speedup" ++ padL 11 "Bottleneck")
  for (label, cfg) in ablationLadderSteps do
    let r := evalAblationRow label "Llama-3.1 8B" llama8BSettings hw8B 10 128 1 .everyTurn cfg 128
    IO.println ("  " ++ padR 35 r.stepLabel ++
      padL 6 s!"{r.activeKVRoots}" ++
      padL 5 s!"{r.kvLeafBytes}B" ++
      padL 4 s!"{r.matmulsPerLayer}" ++
      padL 7 s!"{r.sumcheckRoundsPerTurn}" ++
      padL 9 s!"{r.nvlinkBarriers}" ++
      padL 10 (fmtBytesAsMB r.turnProofBytes) ++
      padL 11 (fmtBytesAsMB r.clearActBytes) ++
      padL 9 (fmtUsAsSec r.rooflineWallUs) ++
      padL 9 (fmtRatio r.naiveWallUs r.rooflineWallUs) ++
      padL 11 r.bottleneck.label)
  IO.println ""
  IO.println "  M4.7b & M4.8 Per-Token Trace Element & Cross-Layer KV-Open Breakdown (N=10, q=128):"
  for (mName, s) in [("Llama-3.1 8B", llama8BSettings), ("Llama-3.1 70B", llama70BSettings), ("Maverick 400B", maverickSettings)] do
    let baseE := layerTraceElemsPerToken s
    let m47bE := layerTraceElemsPerTokenCfg s ProverConfig.m47bFullZK
    let m48E := layerTraceElemsPerTokenCfg s ProverConfig.m48FullZK
    let kv47bB := ablationKVOpenBytes s 10 ProverConfig.m47bFullZK 128
    let kv48B := ablationKVOpenBytes s 10 ProverConfig.m48FullZK 128
    let kvBar47 := ablationKVOpenNVLinkBarriers s 10 ProverConfig.m47bFullZK
    let kvBar48 := ablationKVOpenNVLinkBarriers s 10 ProverConfig.m48FullZK
    IO.println s!"    {padR 15 mName}: traceElems {baseE} -> M4.7b={m47bE} -> M4.8={m48E} (-{fmtPct1 (m47bE - m48E) m47bE}) | kvOpen {fmtBytesAsMB kv47bB}->{fmtBytesAsMB kv48B} MB ({fmtRatio kv47bB kv48B}) | kvBarriers {kvBar47}->{kvBar48}"
  IO.println ""
  IO.println "  (b) Long-Horizon Turn 65 Ablation (past=64 -> 1 LSM root, c=128, q=128):"
  IO.println ("  " ++ padR 16 "Model" ++ padL 12 "M3b KV(MB)" ++ padL 13 "M3.2b KV(MB)" ++
    padL 10 "KV Drop" ++ padL 13 "ClearAct(MB)" ++ padL 10 "ActRed" ++ padL 11 "ZKMask%")
  let prodModels : List (String × Settings × HardwareProfile) :=
    [("Llama-3.1 8B", llama8BSettings, hw8B),
     ("Llama-3.1 70B", llama70BSettings, hw70B),
     ("Maverick 400B", maverickSettings, maverick400B_8xH100)]
  for (mName, s, hw) in prodModels do
    let rBase := evalAblationRow "M3b" mName s hw 65 128 1 .everyTurn ProverConfig.m3bBaseline 128
    let rZK := evalAblationRow "M3.2b" mName s hw 65 128 1 .everyTurn ProverConfig.m32FullZK 128
    IO.println ("  " ++ padR 16 mName ++
      padL 12 (fmtBytesAsMB rBase.kvOpenBytes) ++
      padL 13 (fmtBytesAsMB rZK.kvOpenBytes) ++
      padL 10 (fmtRatio rBase.kvOpenBytes rZK.kvOpenBytes) ++
      padL 13 (fmtBytesAsMB rZK.clearActBytes) ++
      padL 10 (fmtActReduction rZK.actReductionX) ++
      padL 11 (fmtPct1 rZK.zkMaskOverheadBps 10_000))
  IO.println ""
  IO.println "  (c) Layer 2 Roofline & Hardware Interactions (ProverConfig.m32FullZK, N=10, c=128, q=128):"
  IO.println ("  " ++ padR 44 "Model / Regime" ++ padL 5 "B" ++ padL 4 "k" ++
    padL 10 "Clear(B)" ++ padL 9 "ActRed" ++ padL 11 "Naive(s)" ++
    padL 11 "M3.2b(s)" ++ padL 10 "Speedup" ++ padL 11 "Bottleneck")
  for r in productionAblationSummaryRows 10 128 do
    IO.println ("  " ++ padR 44 s!"{r.modelLabel}: {r.stepLabel}" ++
      padL 5 s!"{r.concurrentBatch}" ++
      padL 4 s!"{r.temporalBatchK}" ++
      padL 10 s!"{r.clearActBytes}" ++
      padL 9 (fmtActReduction r.actReductionX) ++
      padL 11 (fmtUsAsSec r.naiveWallUs) ++
      padL 11 (fmtUsAsSec r.rooflineWallUs) ++
      padL 10 (fmtRatio r.naiveWallUs r.rooflineWallUs) ++
      padL 11 r.bottleneck.label)
  IO.println ""

def printFiveRegimeScoreboard : IO Unit := do
  IO.println "================================================================================"
  IO.println "10. APPLES-TO-APPLES 5-REGIME SCOREBOARD (OneSh(FP) | OneSh(+F2) | M4.7b | M4.8a | M4.8 | Naive)"
  IO.println "    Strict Every-Turn (Zero Policy Relaxation), N=10, c=128, q=128"
  IO.println "================================================================================"
  IO.println ("  " ++ padR 28 "Regime" ++ padL 10 "OneSh(FP)" ++ padL 11 "OneSh(+F2)" ++
    padL 9 "M4.7b" ++ padL 9 "M4.8a" ++ padL 9 "M4.8" ++ padL 10 "Naive" ++
    padL 13 "M4.8/One(FP)" ++ padL 13 "M4.8/One(F2)" ++ padL 11 "Naive/M4.8" ++ padL 13 "Proof(MB)")
  for row in evalFiveRegimeScoreboard 10 128 128 do
    IO.println ("  " ++ padR 28 row.regimeLabel ++
      padL 10 (fmtUsAsSec row.oneShotWallUs) ++
      padL 11 (fmtUsAsSec row.oneShotF2WallUs) ++
      padL 9 (fmtUsAsSec row.m47bWallUs) ++
      padL 9 (fmtUsAsSec row.m48aWallUs) ++
      padL 9 (fmtUsAsSec row.m48WallUs) ++
      padL 10 (fmtUsAsSec row.naiveWallUs) ++
      padL 13 (fmtRatio row.m48WallUs row.oneShotWallUs) ++
      padL 13 (fmtRatio row.m48WallUs row.oneShotF2WallUs) ++
      padL 11 (fmtRatio row.naiveWallUs row.m48WallUs) ++
      padL 13 s!"{fmtBytesAsMB row.m47bTurnProofBytes}->{fmtBytesAsMB row.m48TurnProofBytes}")
  IO.println ""

def printLongHorizonReblindTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "11. LONG-HORIZON UNBOUNDED STREAMING SCALING (N = 10, 65, 256, 512, c=128, q=128)"
  IO.println "    Before (Static M4.6) -> After (Explicit LSM Re-Blinding M4.7a, N -> inf)"
  IO.println "================================================================================"
  IO.println ("  " ++ padR 26 "Model / Cluster" ++ padL 5 "N" ++
    padL 11 "StatMask%" ++ padL 11 "RebMask%" ++
    padL 13 "StatMaskSym" ++ padL 13 "RebMaskSym" ++
    padL 11 "StatWall" ++ padL 11 "RebWall" ++ padL 12 "BlowupSaved")
  for row in evalLongHorizonReblindTable 128 128 do
    IO.println ("  " ++ padR 26 row.modelLabel ++
      padL 5 s!"{row.turns}" ++
      padL 11 (fmtPct1 row.staticMaskBps 10_000) ++
      padL 11 (fmtPct1 row.reblindMaskBps 10_000) ++
      padL 13 s!"{row.staticKVMaskSymbols}" ++
      padL 13 s!"{row.reblindKVMaskSymbols}" ++
      padL 11 s!"{fmtUsAsSec row.staticWallUs}s" ++
      padL 11 s!"{fmtUsAsSec row.reblindWallUs}s" ++
      padL 12 (fmtPct1 row.kvBlowupSavedBps 10_000))
  IO.println ""

def fmtMsAsSec (ms : Nat) : String :=
  fmtFixed2 ((ms + 5) / 10)

def fmtErrPct1 (pred actual : Nat) : String :=
  if actual == 0 then "--"
  else
    let diff := if pred ≥ actual then pred - actual else actual - pred
    fmtPct1 diff actual

def printRTX4090CalibrationAndPredictions : IO Unit := do
  IO.println "================================================================================"
  IO.println "14. REAL-SILICON RTX 4090 STAGE-DECOMPOSED CALIBRATION & RUNS #35-#36 VALIDATION"
  IO.println "    Hardware: RTX 4090 (sm_89, 128 SMs, 945 GB/s GDDR6X, 24.5 GB VRAM)"
  IO.println "    Anchors:  Runs #25, #28, #31-#36 (128-bit sec, unmodified cp_prove + Part 2)"
  IO.println "================================================================================"
  IO.println "  (a) Predicted vs. Real RTX 4090 Calibration Table (17 Empirical Anchors):"
  IO.println ("  " ++ padR 29 "Anchor (Run #)" ++
    padL 9 "PredPure" ++ padL 9 "RealPure" ++ padL 7 "Err%" ++
    padL 9 "PredWall" ++ padL 9 "RealWall" ++ padL 7 "Err%" ++
    padL 9 "PredVRAM" ++ padL 9 "RealVRAM" ++ padL 7 "Err%")
  let anchors : List (String × CalibratedModelSpec × Nat × CalibratedProverConfig × Nat × Nat × Nat) :=
    [("Small T=64 (Run25/31/33)",   specRTXSmall,   64,  {}, 924, 2873, 4878),
     ("Small T=64 (-spool Run33)",  specRTXSmall,   64,  { spoolMode := true }, 775, 775, 4890),
     ("Small T=128 (Run31)",        specRTXSmall,   128, {}, 944, 2860, 4880),
     ("Small T=256 (Run31)",        specRTXSmall,   256, {}, 1066, 2990, 5400),
     ("Small T=512 (Run31)",        specRTXSmall,   512, {}, 1183, 3100, 5800),
     ("125M T=64 (Run32)",          specRTX125M,    64,  {}, 1192, 3400, 5410),
     ("500M T=64 (Run32)",          specRTX500M,    64,  {}, 1776, 4450, 6650),
     ("Llama-1B T=64 (Run32)",      specRTXLlama1B, 64,  {}, 2781, 6450, 6920),
     ("Llama-1B T=64 (-spool R33)", specRTXLlama1B, 64,  { spoolMode := true }, 2583, 2583, 6936),
     ("Llama-1B T=128 (Run32)",     specRTXLlama1B, 128, {}, 3791, 7500, 9170),
     ("Llama-1B T=128 (-spool R33)",specRTXLlama1B, 128, { spoolMode := true }, 3642, 3642, 9186),
     ("Llama-1B T=256 (R33 fast)",  specRTXLlama1B, 256, { fastForwardPath := true }, 2801, 6618, 11726),
     ("1.8B T=64 (Run32)",          specRTX1_8B,    64,  {}, 3847, 8210, 6930),
     ("Small T=64 B=1 (Run28)",     specRTXSmall,   64,  { batchSize := 1 }, 922, 0, 5114),
     ("Small T=64 B=2 (Run28)",     specRTXSmall,   64,  { batchSize := 2 }, 1495, 0, 5127),
     ("Small T=64 B=4 (Run28)",     specRTXSmall,   64,  { batchSize := 4 }, 2508, 0, 5160),
     ("Small T=64 B=8 (Run28)",     specRTXSmall,   64,  { batchSize := 8 }, 4744, 0, 5194)]
  for (label, spec, tok, cfg, rPure, rWall, rVram) in anchors do
    let r := evalCalibratedProver stageCostRTX4090 spec tok cfg
    let wallPredStr := if rWall == 0 then "--" else s!"{r.totalWallMs}ms"
    let wallRealStr := if rWall == 0 then "--" else s!"{rWall}ms"
    let wallErrStr  := if rWall == 0 then "--" else fmtErrPct1 r.totalWallMs rWall
    IO.println ("  " ++ padR 29 label ++
      padL 9 s!"{r.pureProveBatchMs}ms" ++ padL 9 s!"{rPure}ms" ++ padL 7 (fmtErrPct1 r.pureProveBatchMs rPure) ++
      padL 9 wallPredStr ++ padL 9 wallRealStr ++ padL 7 wallErrStr ++
      padL 9 s!"{r.vramMB}M" ++ padL 9 s!"{rVram}M" ++ padL 7 (fmtErrPct1 r.vramMB rVram))
  IO.println ""
  IO.println "  (b) Physical Stage Breakdown (Predicted ms vs. Run #33 -measure):"
  IO.println ("  " ++ padR 27 "Config" ++ padL 9 "Startup" ++ padL 7 "PoW" ++
    padL 8 "WtOpen" ++ padL 8 "Tables" ++ padL 8 "Frame" ++ padL 9 "Closing" ++
    padL 7 "Attn" ++ padL 7 "Fwd" ++ padL 9 "PureTot")
  let stageRows : List (String × CalibratedModelSpec × Nat × CalibratedProverConfig) :=
    [("Small T=64 (1-shot)",       specRTXSmall,   64,  {}),
     ("Small T=64 (-spool)",       specRTXSmall,   64,  { spoolMode := true }),
     ("Llama-1B T=64 (-spool)",    specRTXLlama1B, 64,  { spoolMode := true }),
     ("Llama-1B T=128 (-spool)",   specRTXLlama1B, 128, { spoolMode := true }),
     ("Llama-1B T=256 (cuBLAS)",   specRTXLlama1B, 256, { fastForwardPath := true })]
  for (label, spec, tok, cfg) in stageRows do
    let r := evalCalibratedProver stageCostRTX4090 spec tok cfg
    IO.println ("  " ++ padR 27 label ++
      padL 9 s!"{r.startupMs}" ++
      padL 7 s!"{r.powMs}" ++
      padL 8 s!"{r.sharedWeightOpenMs}" ++
      padL 8 s!"{r.tablesMs}" ++
      padL 8 s!"{r.frameFixedMs}" ++
      padL 9 s!"{r.perTokenClosingMs}" ++
      padL 7 s!"{r.attentionMs}" ++
      padL 7 s!"{r.forwardMs}" ++
      padL 9 s!"{r.pureProveBatchMs}")
  IO.println ""
  IO.println "  (c) Pre-Registered Single-Turn Llama-1B Predictions on RTX 4090 (T = 64..512):"
  IO.println ("  " ++ padR 8 "Tokens" ++
    padL 12 "(a) Cold(s)" ++ padL 13 "(b) Spool(s)" ++ padL 16 "(c) Spool+GEMM" ++
    padL 11 "Spd(a/c)" ++ padL 12 "VRAM(MiB)" ++ padL 9 "Fits24G")
  for T in [64, 128, 256, 512] do
    let rA := evalCalibratedProver stageCostRTX4090 specRTXLlama1B T
      { spoolMode := false, fastForwardPath := decide (T ≥ 256) }
    let rB := evalCalibratedProver stageCostRTX4090 specRTXLlama1B T
      { spoolMode := true,  fastForwardPath := decide (T ≥ 256) }
    let rC := evalCalibratedProver stageCostRTX4090 specRTXLlama1B T
      { spoolMode := true,  fastForwardPath := true }
    IO.println ("  " ++ padR 8 s!"T={T}" ++
      padL 12 (fmtMsAsSec rA.totalWallMs) ++
      padL 13 (fmtMsAsSec rB.totalWallMs) ++
      padL 16 s!"{fmtMsAsSec rC.totalWallMs} s" ++
      padL 11 (fmtRatio rA.totalWallMs rC.totalWallMs) ++
      padL 12 s!"{rC.vramMB}" ++
      padL 9 s!"{rC.fitsVRAM}")
  IO.println ""
  IO.println "  (d) Pre-Registered Phase 3B-3D Multi-Turn Predictions (Llama-1B, c=64, N=1..10):"
  IO.println ("  " ++ padR 5 "N" ++ padL 7 "Toks" ++
    padL 12 "(a) Cold(s)" ++ padL 13 "(b) Spool(s)" ++ padL 14 "(c) +cuBLAS" ++
    padL 15 "(d) +IncrKV(s)" ++ padL 10 "Spd(c/d)" ++ padL 10 "Spd(a/d)" ++
    padL 17 "VRAM Naive->Incr")
  for N in [1, 2, 4, 6, 8, 10] do
    let row := evalPreRegisteredMultiTurn stageCostRTX4090 specRTXLlama1B N 64
    IO.println ("  " ++ padR 5 s!"{N}" ++ padL 7 s!"{row.totalTokens}" ++
      padL 12 (fmtMsAsSec row.coldNaiveWallMs) ++
      padL 13 (fmtMsAsSec row.spoolNaiveWallMs) ++
      padL 14 (fmtMsAsSec row.spoolFastNaiveWallMs) ++
      padL 15 (fmtMsAsSec row.spoolFastIncrWallMs) ++
      padL 10 (fmtRatio row.spoolFastNaiveWallMs row.spoolFastIncrWallMs) ++
      padL 10 (fmtRatio row.coldNaiveWallMs row.spoolFastIncrWallMs) ++
      padL 17 s!"{row.naivePeakVRAM_MB}->{row.incrPeakVRAM_MB}M")
  IO.println ""
  IO.println "  (e) Run #35 & Run #36 Validation Scorecard (Fair Tensor-Core T=64..512 & Part 2 Rect-Attn P=0..192):"
  IO.println ("  " ++ padR 34 "Validation Anchor (Run #)" ++
    padL 9 "PredPure" ++ padL 9 "RealPure" ++ padL 7 "Err%" ++
    padL 9 "PredVRAM" ++ padL 9 "RealVRAM" ++ padL 7 "Err%")
  let valAnchors : List (String × Nat × CalibratedProverConfig × Nat × Nat) :=
    [("Run35A Llama-1B T=64 (-spool)",    64,  { spoolMode := true, fastForwardPath := true }, 1709, 6936),
     ("Run35A Llama-1B T=128 (-spool)",   128, { spoolMode := true, fastForwardPath := true }, 1933, 9186),
     ("Run35A Llama-1B T=256 (-spool)",   256, { spoolMode := true, fastForwardPath := true }, 2597, 11742),
     ("Run35A Llama-1B T=512 (-spool)",   512, { spoolMode := true, fastForwardPath := true }, 4878, 17092),
     ("Run36 Part2 Llama-1B P=0 (c=64)",  64,  { fastForwardPath := true, incrementalKV := true, pastTokens := 0 },   1968, 7245),
     ("Run36 Part2 Llama-1B P=64 (c=64)", 64,  { fastForwardPath := true, incrementalKV := true, pastTokens := 64 },  1960, 7255),
     ("Run36 Part2 Llama-1B P=128 (c=64)",64,  { fastForwardPath := true, incrementalKV := true, pastTokens := 128 }, 2089, 7266),
     ("Run36 Part2 Llama-1B P=192 (c=64)",64,  { fastForwardPath := true, incrementalKV := true, pastTokens := 192 }, 2132, 7276)]
  for (label, tok, cfg, rPure, rVram) in valAnchors do
    let r := evalCalibratedProver stageCostRTX4090 specRTXLlama1B tok cfg
    IO.println ("  " ++ padR 34 label ++
      padL 9 s!"{r.pureProveBatchMs}ms" ++ padL 9 s!"{rPure}ms" ++ padL 7 (fmtErrPct1 r.pureProveBatchMs rPure) ++
      padL 9 s!"{r.vramMB}M" ++ padL 9 s!"{rVram}M" ++ padL 7 (fmtErrPct1 r.vramMB rVram))
  IO.println ""

def printH100PreRegisteredTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "15. PRE-REGISTERED 1x H100 80 GB SXM5 PREDICTIONS (stageCostH100_SXM5)"
  IO.println "    Hardware: 1x H100 80 GB SXM5 (sm_90a, 132 SMs, 3350 GB/s HBM3, 81,559 MiB)"
  IO.println "    Anchors:  Published docs/figures.tsv Maverick 400B (B=1, 8, 24) + RTX 4090 scaling"
  IO.println "================================================================================"
  IO.println "  (a) Cross-Anchor Verification vs. Published docs/figures.tsv (Maverick 400B, T=1024):"
  IO.println ("  " ++ padR 30 "Metric (Maverick 400B)" ++
    padL 12 "Predicted" ++ padL 12 "Published" ++ padL 9 "Err%")
  let m400b1  := evalCalibratedProver stageCostH100_SXM5 specH100Maverick400B 1024 { spoolMode := true, fastForwardPath := true, batchSize := 1 }
  let m400b8  := evalCalibratedProver stageCostH100_SXM5 specH100Maverick400B 1024 { spoolMode := true, fastForwardPath := true, batchSize := 8 }
  let m400b24 := evalCalibratedProver stageCostH100_SXM5 specH100Maverick400B 1024 { spoolMode := true, fastForwardPath := true, batchSize := 24 }
  let h100Anchors : List (String × Nat × Nat) :=
    [("sec-per-request-1  (B=1)",  m400b1.pureProvePerReqMs,  58_796),
     ("sec-per-request-8  (B=8)",  m400b8.pureProvePerReqMs,  13_413),
     ("sec-per-request-24 (B=24)", m400b24.pureProvePerReqMs,  9_206),
     ("First-Chain perReqMs",      m400b1.perReqMs,            7_050)]
  for (label, pred, pub) in h100Anchors do
    IO.println ("  " ++ padR 30 label ++
      padL 12 s!"{pred}ms" ++ padL 12 s!"{pub}ms" ++ padL 9 (fmtErrPct1 pred pub))
  IO.println ""
  IO.println "  (b) Pre-Registered Llama-8B Single-Turn Warm -spool Scaling on 1x H100 (T = 64..2048):"
  IO.println ("  " ++ padR 8 "Tokens" ++
    padL 12 "B=1(ms)" ++ padL 12 "B=8(ms/r)" ++ padL 13 "VRAM(MiB)" ++ padL 10 "Fits80G")
  for T in [64, 128, 256, 512, 1024, 2048] do
    let r1 := evalCalibratedProver stageCostH100_SXM5 specH100Llama8B T { spoolMode := true, fastForwardPath := true, batchSize := 1 }
    let r8 := evalCalibratedProver stageCostH100_SXM5 specH100Llama8B T { spoolMode := true, fastForwardPath := true, batchSize := 8 }
    let fitsStr := if r1.fitsVRAM then "YES" else "NO (OOM)"
    IO.println ("  " ++ padR 8 s!"T={T}" ++
      padL 12 s!"{r1.pureProvePerReqMs}" ++
      padL 12 s!"{r8.pureProvePerReqMs}" ++
      padL 13 s!"{r1.vramMB}" ++
      padL 10 fitsStr)
  IO.println ""
  IO.println "  (c) Pre-Registered Llama-8B Multi-Turn on 1x H100 (Naive vs. Incremental vs. One-Shot):"
  IO.println ("  " ++ padR 22 "Schedule" ++ padL 4 "B" ++
    padL 11 "Incr(s)" ++ padL 11 "Naive(s)" ++ padL 10 "Speedup" ++
    padL 11 "1-Shot(s)" ++ padL 18 "VRAM Inc->Naive")
  let h100Scheds : List (String × Nat × Nat × Nat) :=
    [("N=4,  c=128 (T=512)",  4,  128, 1),
     ("N=4,  c=128 (T=512)",  4,  128, 8),
     ("N=8,  c=128 (T=1024)", 8,  128, 1),
     ("N=8,  c=128 (T=1024)", 8,  128, 8),
     ("N=8,  c=64  (T=512)",  8,  64,  8),
     ("N=16, c=64  (T=1024)", 16, 64,  8),
     ("N=16, c=128 (T=2048)", 16, 128, 8)]
  for (label, N, c, B) in h100Scheds do
    let row := evalPreRegisteredMultiTurn stageCostH100_SXM5 specH100Llama8B N c B
    let oneShot := evalCalibratedProver stageCostH100_SXM5 specH100Llama8B (N * c)
      { spoolMode := true, fastForwardPath := true, batchSize := B }
    let naiveStr := if row.naivePeakVRAM_MB ≤ stageCostH100_SXM5.vramCapacityMB
                    then fmtMsAsSec row.spoolFastNaiveWallMs else "OOM"
    let spdStr := if row.naivePeakVRAM_MB ≤ stageCostH100_SXM5.vramCapacityMB
                  then fmtRatio row.spoolFastNaiveWallMs row.spoolFastIncrWallMs else "inf(OOM)"
    let osStr := if oneShot.fitsVRAM then fmtMsAsSec oneShot.pureProvePerReqMs else "OOM"
    IO.println ("  " ++ padR 22 label ++ padL 4 s!"{B}" ++
      padL 11 (fmtMsAsSec row.spoolFastIncrWallMs) ++
      padL 11 naiveStr ++
      padL 10 spdStr ++
      padL 11 osStr ++
      padL 18 s!"{row.incrPeakVRAM_MB}->{row.naivePeakVRAM_MB}M")
  IO.println ""

def fmtTenths1 (tenths : Nat) : String :=
  s!"{tenths / 10}.{tenths % 10}"

def printSensitivitySweepTable : IO Unit := do
  IO.println "================================================================================"
  IO.println "12. REVIEWER-PROOF 2D SENSITIVITY SWEEP (c ∈ {16,32,64,128,256} x N ∈ {1,5,10,50,100,256})"
  IO.println "    M4.8 vs. One-Shot(FP) vs. One-Shot(+F2) vs. Naive (Strict Every-Turn, q=128)"
  IO.println "================================================================================"
  for (label, s, hw, B) in sensitivityRegimes do
    IO.println s!"  --- {label} ({hw.name}) ---"
    IO.println ("  " ++ padR 5 "c" ++ padL 5 "N" ++ padL 11 "OneSh(FP)" ++
      padL 11 "OneSh(+F2)" ++ padL 10 "M4.8(s)" ++ padL 11 "Naive(s)" ++
      padL 11 "M4.8/FP" ++ padL 11 "M4.8/F2" ++ padL 12 "Naive/M4.8" ++
      padL 10 "Proof(MB)" ++ padL 11 "Bottleneck")
    for c in sensitivityChunkGrid do
      for N in sensitivityTurnGrid do
        let row := evalSensitivityPoint label s hw B N c 128
        IO.println ("  " ++ padR 5 s!"{c}" ++
          padL 5 s!"{N}" ++
          padL 11 (fmtUsAsSec row.oneShotFPWallUs) ++
          padL 11 (fmtUsAsSec row.oneShotF2WallUs) ++
          padL 10 (fmtUsAsSec row.m48WallUs) ++
          padL 11 (fmtUsAsSec row.naiveWallUs) ++
          padL 11 (fmtRatio row.m48WallUs row.oneShotFPWallUs) ++
          padL 11 (fmtRatio row.m48WallUs row.oneShotF2WallUs) ++
          padL 12 (fmtRatio row.naiveWallUs row.m48WallUs) ++
          padL 10 (fmtBytesAsMB row.m48TurnProofBytes) ++
          padL 11 row.bottleneck.label)
    IO.println ""

def printMultiGPUCrossCalibration : IO Bool := do
  IO.println "================================================================================"
  IO.println "13. MULTI-GPU HARDWARE CROSS-CALIBRATION (H100 docs/figures.tsv + NVIDIA L4 Silicon)"
  IO.println "================================================================================"
  IO.println "  (a) Unified Hardware Scaling Profile (CostModel.lean <-> CoDesignModel.lean):"
  IO.println ("  " ++ padR 24 "GPU Profile" ++ padL 7 "SMs" ++ padL 11 "FP32(TF)" ++
    padL 11 "DRAM(GB/s)" ++ padL 9 "VRAM(GB)" ++ padL 12 "RS(Gops/s)" ++
    padL 13 "Merkle(GH/s)" ++ padL 12 "SC(Gops/s)")
  IO.println ("  " ++ padR 24 "NVIDIA H100 SXM5 (1x)" ++
    padL 7 s!"{h100SMCount}" ++
    padL 11 (fmtTenths1 (h100PeakGFLOPs / 100)) ++
    padL 11 s!"{hwH100_1x.hbmGBsPerGPU}" ++
    padL 9 s!"{hwH100_1x.vramGB}" ++
    padL 12 s!"{hwH100_1x.rsOpsPerUsPerGPU / 1000}" ++
    padL 13 (fmtTenths1 (hwH100_1x.merkleHashesPerUsPerGPU / 100)) ++
    padL 12 s!"{hwH100_1x.sumcheckOpsPerUsPerGPU / 1000}")
  IO.println ("  " ++ padR 24 "NVIDIA L4 sm_89 (1x)" ++
    padL 7 s!"{l4SMCount}" ++
    padL 11 (fmtTenths1 (l4PeakGFLOPs / 100)) ++
    padL 11 s!"{hwL4_1x.hbmGBsPerGPU}" ++
    padL 9 s!"{hwL4_1x.vramGB}" ++
    padL 12 s!"{hwL4_1x.rsOpsPerUsPerGPU / 1000}" ++
    padL 13 (fmtTenths1 (hwL4_1x.merkleHashesPerUsPerGPU / 100)) ++
    padL 12 s!"{hwL4_1x.sumcheckOpsPerUsPerGPU / 1000}")
  IO.println ("  " ++ padR 24 "H100 / L4 Ratio" ++
    padL 7 (fmtRatio h100SMCount l4SMCount) ++
    padL 11 (fmtRatio h100PeakGFLOPs l4PeakGFLOPs) ++
    padL 11 (fmtRatio hwH100_1x.hbmGBsPerGPU hwL4_1x.hbmGBsPerGPU) ++
    padL 9 (fmtRatio hwH100_1x.vramGB hwL4_1x.vramGB) ++
    padL 12 (fmtRatio hwH100_1x.rsOpsPerUsPerGPU hwL4_1x.rsOpsPerUsPerGPU) ++
    padL 13 (fmtRatio hwH100_1x.merkleHashesPerUsPerGPU hwL4_1x.merkleHashesPerUsPerGPU) ++
    padL 12 (fmtRatio hwH100_1x.sumcheckOpsPerUsPerGPU hwL4_1x.sumcheckOpsPerUsPerGPU))
  IO.println ""
  IO.println "  (b) NVIDIA L4 (sm_89) Silicon Cross-Calibration Anchors (Runs #12b, #16, #18):"
  IO.println ("  " ++ padR 29 "Anchor" ++ padL 10 "Run" ++ padL 12 "Predicted" ++
    padL 12 "Measured" ++ padL 10 "RelErr" ++ padL 9 "Tol" ++ padL 8 "Status")
  for a in evalL4SiliconCrossCalibration do
    let diff := if a.measuredTenths ≤ a.predictedTenths then
      a.predictedTenths - a.measuredTenths else a.measuredTenths - a.predictedTenths
    let ok := decide (withinRelPermille a.predictedTenths a.measuredTenths a.tolPermille)
    IO.println ("  " ++ padR 29 a.anchorLabel ++
      padL 10 a.runRef ++
      padL 12 s!"{fmtTenths1 a.predictedTenths} {a.unit}" ++
      padL 12 s!"{fmtTenths1 a.measuredTenths} {a.unit}" ++
      padL 10 (fmtPct1 diff a.measuredTenths) ++
      padL 9 (fmtPct1 a.tolPermille 1000) ++
      padL 8 (if ok then "PASS" else "FAIL"))
  let l4Ok := l4CrossCalibrationPass
  IO.println ""
  IO.println "  (c) H100 vs. L4 End-to-End M4.8 Scaling Check (Llama-3.1 8B, c=128, B=1, q=128):"
  IO.println ("  " ++ padR 6 "N" ++ padL 13 "1xH100 M4.8" ++ padL 13 "1xL4 M4.8" ++
    padL 12 "L4 / H100" ++ padL 18 "1xL4 Naive/M4.8")
  for N in [1, 10, 50, 100, 256] do
    let h := evalSensitivityPoint "H100" llama8BSettings hwH100_1x 1 N 128
    let l := evalSensitivityPoint "L4" llama8BSettings hwL4_1x 1 N 128
    IO.println ("  " ++ padR 6 s!"N={N}" ++
      padL 13 s!"{fmtUsAsSec h.m48WallUs} s" ++
      padL 13 s!"{fmtUsAsSec l.m48WallUs} s" ++
      padL 12 (fmtRatio l.m48WallUs h.m48WallUs) ++
      padL 18 (fmtRatio l.naiveWallUs l.m48WallUs))
  IO.println s!"\n  L4 CALIBRATION STATUS : {if l4Ok then "PASS" else "FAIL"}\n"
  return l4Ok

def runReport : IO UInt32 := do
  let calOk ← runCalibrationCheck
  if !calOk then
    IO.println "ERROR: Calibration sanity check failed!"
    return 1
  printGQAAndBlindingTable
  IO.println "================================================================================"
  IO.println "3. MULTI-TURN WALL-CLOCK COMPARISON (Naive vs. Incremental KV vs. Post-hoc One-Shot)"
  IO.println "================================================================================"
  printMultiTurnTable "Tiny GQA (2L, VRAM)" tinyGQASettings hwTiny 128 [1]
  printMultiTurnTable "Llama-3.1 8B (32L, 5GB VRAM)" llama8BSettings hw8B 128 [1, 8, 24]
  printMultiTurnTable "Llama-3.1 70B (80L, 38GB VRAM)" llama70BSettings hw70B 128 [1, 8, 24]
  printMultiTurnTable "Llama-4 Maverick 400B (48L, 1x H100 232GB PCIe)" maverickSettings maverick400B_1xH100 128 [1, 8, 24]
  printMultiTurnTable "Llama-4 Maverick 400B (48L, 8x H100 640GB VRAM)" maverickSettings maverick400B_8xH100 128 [1, 8, 24]
  printTemporalBatchTable
  printProofSizeTable
  printChunkSweepTable
  printLockedBaselineTable
  printRooflineClusterTable
  printFormalAblationTable
  printFiveRegimeScoreboard
  printLongHorizonReblindTable
  printSensitivitySweepTable
  let l4Ok ← printMultiGPUCrossCalibration
  if !l4Ok then
    IO.println "ERROR: L4 silicon cross-calibration failed!"
    return 1
  printRTX4090CalibrationAndPredictions
  printH100PreRegisteredTable
  return 0

end KVProveReport

def main : IO UInt32 :=
  KVProveReport.runReport
