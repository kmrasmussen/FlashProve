import KVProve.Protocol

/-!
# Protocol-Linked Analytical Cost Model (`KVProve/CostModel.lean`)

Exact integer-typed (`Nat`) analytical cost model defined directly over `IntegerTransformer.Settings`,
`TurnSchedule`, and `HardwareProfile`, anchored to:
- FlashProve's Mathlib-free layout and proof-size modules (`OnBytes/Model/LayerLayout.lean`,
  `AttentionPlan.lean`, `RoundSizes.lean`, `OnBytes/Params/ProofLayout.lean`), and
- FlashProve's empirical H100 baselines in `docs/figures.tsv` (`batch=1`: 58.796 s,
  `batch=8`: 13.413 s/req, `batch=24`: 9.206 s/req, proof: 18.78 MB, commit: 38m 43.77s,
  `688,127` batches/leaf table, 232.13 GB 4-bit weights).

Compares three schemes:
1. **Naive repeated FlashProve** (re-proving from token `0` on every turn `t = 1 .. N`)
2. **Incremental Committed KV-Cache** (across `perTurn`/`paged`, `perBlock`/`folded`,
   `everyTurn`/`temporalBatch k`)
3. **Post-hoc One-Shot** (reference floor: one proof over all `N * c` tokens after the session)

Machine-checked theorems (zero `sorry`, zero Mathlib, standard axioms only):
- `incremental_trace_le_naive` & `incremental_trace_lt_naive`
- `folded_proofSize_const_in_t` & `folded_proofSize_le_perBlock`
- `kv_fraction_bound` & `kv_fraction_bound_standard`
-/

namespace KVProve

open IntegerTransformer

/-! ## 1. Utility Arithmetic -/

/-- Ceiling of `log2 n` for `n : Nat` (`log2Ceil 0 = 0`, `log2Ceil 1 = 0`, `log2Ceil 2 = 1`, ...). -/
def log2Ceil (n : Nat) : Nat :=
  if n ≤ 1 then 0 else Nat.log2 (n - 1) + 1

/-- Ceiling division `⌈a / b⌉` (returns `0` if `b = 0`). -/
def ceilDiv (a b : Nat) : Nat :=
  if b == 0 then 0 else (a + b - 1) / b

/-- Triangular number `1 + 2 + ... + N = N * (N + 1) / 2`. -/
def triSum (N : Nat) : Nat :=
  N * (N + 1) / 2

/-- Sum of squares `1^2 + 2^2 + ... + N^2 = N * (N + 1) * (2 * N + 1) / 6`. -/
def sqSum (N : Nat) : Nat :=
  N * (N + 1) * (2 * N + 1) / 6

/-! ## 2. Schedule & Hardware Profile -/

/-- Multi-turn workload and protocol configuration. -/
structure TurnSchedule where
  /-- Number of sequential turns `N ≥ 1`. -/
  turns : Nat
  /-- New tokens added per turn `c ≥ 1` (`externalInput + modelOutput`). -/
  chunkSize : Nat
  /-- Concurrent sessions batched together in FlashProve's Shared Chain (`B ∈ {1, 8, 24}`). -/
  concurrentBatch : Nat := 1
  kvLayout : KVLayout := .perTurn
  kvOpenMode : KVOpeningMode := .folded
  weightOpenMode : WeightOpenMode := .everyTurn
  budget : BlindingBudget := BlindingBudget.flashProveDefault
  deriving Repr, DecidableEq

/-- Hardware and model-residency profile (80 GB H100 VRAM-resident vs. 232 GB PCIe-streamed). -/
structure HardwareProfile where
  name : String
  /-- GPU VRAM capacity in GB (80 for H100 80 GB). -/
  vramGB : Nat := 80
  /-- Quantized 4-bit weight file size in GB (`232` for Maverick 400B in `docs/figures.tsv`). -/
  modelWeightGB : Nat
  /-- Effective PCIe host→GPU streaming bandwidth in GB/s. -/
  pcieBandwidthGBps : Nat := 32
  /-- GPU HBM3 bandwidth in GB/s (3350 for H100 SXM). -/
  vramBandwidthGBps : Nat := 3350
  deriving Repr, DecidableEq

/-- Whether the model's quantized weights fit inside GPU VRAM without CPU→GPU PCIe streaming. -/
def HardwareProfile.fitsInVRAM (hw : HardwareProfile) : Bool :=
  decide (hw.modelWeightGB ≤ hw.vramGB)

/-! ## 3. FlashProve Empirical Calibration Constants (`docs/figures.tsv`) -/

/-- Reference Maverick 400B settings (matching `IntegerModel/Model.lean` and `docs/figures.tsv`). -/
def maverickSettings : Settings :=
  { positions := 8192
    layers := 48
    width := 5120
    queryHeads := 40
    keyValueHeads := 8
    headDim := 128
    hidden := 16384
    expertHidden := 8192
    experts := 128
    vocabulary := 202048
    rotaryScale := 12
    finalEps := 1
    finalBits := 16
    finalShift := 8
    perLayer := #[] }

/-- Llama-3.1 8B settings (dense GQA 1:4, VRAM-resident on 80 GB H100). -/
def llama8BSettings : Settings :=
  { positions := 8192
    layers := 32
    width := 4096
    queryHeads := 32
    keyValueHeads := 8
    headDim := 128
    hidden := 14336
    expertHidden := 0
    experts := 0
    vocabulary := 128256
    rotaryScale := 12
    finalEps := 1
    finalBits := 16
    finalShift := 8
    perLayer := #[] }

/-- Llama-3.1 70B settings (dense GQA 1:8, VRAM-resident on 80 GB H100). -/
def llama70BSettings : Settings :=
  { positions := 8192
    layers := 80
    width := 8192
    queryHeads := 64
    keyValueHeads := 8
    headDim := 128
    hidden := 28672
    expertHidden := 0
    experts := 0
    vocabulary := 128256
    rotaryScale := 12
    finalEps := 1
    finalBits := 16
    finalShift := 8
    perLayer := #[] }

/-- Tiny synthetic GQA settings (Milestone 1 / Milestone 3 local CPU testbed). -/
def tinyGQASettings : Settings :=
  { positions := 1024
    layers := 2
    width := 8
    queryHeads := 2
    keyValueHeads := 1
    headDim := 4
    hidden := 16
    expertHidden := 0
    experts := 0
    vocabulary := 16
    rotaryScale := 6
    finalEps := 1
    finalBits := 16
    finalShift := 8
    perLayer := #[] }

def hwTiny : HardwareProfile := { name := "H100 80GB (Tiny, VRAM)", modelWeightGB := 0 }
def hw8B : HardwareProfile := { name := "H100 80GB (8B, 5GB VRAM)", modelWeightGB := 5 }
def hw70B : HardwareProfile := { name := "H100 80GB (70B, 38GB VRAM)", modelWeightGB := 38 }
def hw400B : HardwareProfile := { name := "1x H100 80GB (400B, 232GB PCIe)", modelWeightGB := 232 }
/-- Maverick 400B on a single 80 GB H100 (232 GB weights streamed over PCIe). -/
def maverick400B_1xH100 : HardwareProfile := hw400B
/-- Maverick 400B on an 8× H100 640 GB node (232 GB weights fully VRAM-resident, zero PCIe streaming). -/
def maverick400B_8xH100 : HardwareProfile :=
  { name := "8x H100 640GB (400B, 232GB VRAM)", vramGB := 640, modelWeightGB := 232 }

/-- Empirical calibration constants from FlashProve `docs/figures.tsv`:
    - `sec-per-request-1` = 58.796 s = 51.746 s (weight opening) + 7.050 s (trace + attention)
    - `sec-per-request-24` = 9.206 s/req = 51.746 / 24 + 7.050 s
    - `commit-time-drawn` = 38m 43.77s = 2,323,770 ms
    - `proof-size-mean` = 18.78 MB
    - `batches-per-leaf-table` = 688,127 -/
def calWeightOpen400BUs : Nat := 51_746_000
def calTrace400BUs : Nat := 6_000_000
def calAttn400BUs : Nat := 1_050_000
def calVramWeightOpenPerGBUs : Nat := 15_000
def calCommitTime400BMs : Nat := 2_323_770
def calLeafTableBatches : Nat := 688_127

/-! ## 4. Per-Token Trace & KV-Cache Element Counts (Anchored to `OnBytes/Model/LayerLayout.lean`) -/

/-- Committed witness trace elements per token per layer, anchored directly to FlashProve's
    `OnBytes.Model.Layer.tensorAsks`:
    - FFN tensors (`g0/gc/gi, s, u, rg, ru`): `8 * hidden`
    - Residual stream, norms, output/down projections (`xs, ro, rd, aw, ra, mw, rm, a, m`): `24 * width`
    - Query/attention-output projections (`qkw_q, rqk_q, q, o`): `7 * queryWidth`
    - Key/value projections (`qkw_k, rqk_k, vw, rv, kx, v`): `10 * keyValueWidth`
    - MoE router & gate clamp (`gh, lr, rl, sel, ly, l3`) when `experts > 0`: `2 * hidden + 8 * experts` -/
def layerTraceElemsPerToken (s : Settings) : Nat :=
  8 * s.hidden + 24 * s.width + 7 * s.queryWidth + 10 * s.keyValueWidth +
    (if 0 < s.experts then 2 * s.hidden + 8 * s.experts else 0)

/-- Committed KV-cache elements per token per layer (`kx` + `v`, 2 limbs each in `qa` of
    `OnBytes.Model.Layer.tensorAsks`): `4 * keyValueWidth`. -/
def kvElemsPerTokenLayer (s : Settings) : Nat :=
  4 * s.keyValueWidth

/-- Reference Maverick 400B full-layer trace elements at `T = 1024`. -/
def refTraceElems400B : Nat :=
  maverickSettings.layers * layerTraceElemsPerToken maverickSettings * 1024

/-- Reference Maverick 400B causal attention ops (`L * dq * T*(T+1)/2`) at `T = 1024`. -/
def refAttnOps400B : Nat :=
  maverickSettings.layers * maverickSettings.queryWidth * triSum 1024

/-! ## 5. Exact Workload & Work Formulas Across All Three Schemes -/

/-- Total full-layer trace elements across `N` turns of `c` tokens under **Naive repeated FlashProve**
    (`∑_{t=1}^N t * c = (N*(N+1)/2) * c`). -/
def naiveFullLayerTrace (s : Settings) (N c : Nat) : Nat :=
  triSum N * c * s.layers * layerTraceElemsPerToken s

/-- Total full-layer trace elements across `N` turns of `c` tokens under **Incremental KV-Cache**
    (`∑_{t=1}^N c = N * c`). -/
def incrementalFullLayerTrace (s : Settings) (N c : Nat) : Nat :=
  N * c * s.layers * layerTraceElemsPerToken s

/-- Total full-layer trace elements under **Post-hoc One-Shot** (`N * c` tokens proved once). -/
def oneShotFullLayerTrace (s : Settings) (N c : Nat) : Nat :=
  N * c * s.layers * layerTraceElemsPerToken s

/-- Causal attention pair-ops (`L * dq * pairs`) for one chunk of `c` tokens after `past` tokens. -/
def chunkAttnOps (s : Settings) (past c : Nat) : Nat :=
  s.layers * s.queryWidth * (c * past + triSum c)

/-- Total causal attention pair-ops across `N` turns under **Naive repeated FlashProve**
    (`∑_{t=1}^N (t*c)*(t*c+1)/2`). -/
def naiveAttnOps (s : Settings) (N c : Nat) : Nat :=
  let totalPairs := (c * c * sqSum N + c * triSum N) / 2
  s.layers * s.queryWidth * totalPairs

/-- Total causal attention pair-ops across `N` turns under **Incremental KV-Cache**
    (each token attends to all prior tokens once: identical total pairs to one-shot `triSum (N * c)`!). -/
def incrementalAttnOps (s : Settings) (N c : Nat) : Nat :=
  s.layers * s.queryWidth * triSum (N * c)

/-- Total causal attention pair-ops under **Post-hoc One-Shot**. -/
def oneShotAttnOps (s : Settings) (N c : Nat) : Nat :=
  s.layers * s.queryWidth * triSum (N * c)

/-- Number of committed rows (real tokens + layout padding + random blinding rows) for one turn's
    KV block under `layout` and `budget`. -/
def kvCommittedRowsPerTurn (c : Nat) (layout : KVLayout) (budget : BlindingBudget) : Nat :=
  match layout with
  | .perTurn => c + budget.kvMaskRowsPerBlock
  | .paged pageSize =>
    let p := max 1 pageSize
    let pages := ceilDiv c p
    pages * (p + budget.kvMaskRowsPerBlock)

/-- Number of past KV blocks already committed before Turn `t` (0-indexed: `t = 0` has `0` past blocks). -/
def pastBlockCountAt (t c : Nat) (layout : KVLayout) : Nat :=
  match layout with
  | .perTurn => t
  | .paged pageSize =>
    let p := max 1 pageSize
    t * ceilDiv c p

/-- Total committed KV-block elements (including layout padding & blinding rows) across `N` turns. -/
def incrementalKVCommittedElems (s : Settings) (N c : Nat)
    (layout : KVLayout) (budget : BlindingBudget) : Nat :=
  N * kvCommittedRowsPerTurn c layout budget * s.layers * kvElemsPerTokenLayer s

/-- Total raw (unpadded, unblinded) KV elements across `N` turns. -/
def incrementalKVRawElems (s : Settings) (N c : Nat) : Nat :=
  N * c * s.layers * kvElemsPerTokenLayer s

/-- RS encoding operations (`elems * blowup * log2(rows * blowup)`) for a matrix of `rows` rows
    and `elems` total elements. -/
def rsEncodingOps (elems rows : Nat) (budget : BlindingBudget) : Nat :=
  let codeLen := rows * budget.rsBlowup
  elems * budget.rsBlowup * max 1 (log2Ceil codeLen)

/-- BLAKE2b-256 Merkle tree hashes (`2 * leaves`, packing 8 field elements = 64B per leaf). -/
def blake2bMerkleHashes (elems : Nat) (budget : BlindingBudget) : Nat :=
  let leaves := ceilDiv (elems * budget.rsBlowup) 8
  2 * leaves

/-- Multilinear sumcheck field operations (≈ 8 field ops per trace element + 4 per attention pair-op). -/
def sumcheckFieldOps (traceElems attnOps : Nat) : Nat :=
  8 * traceElems + 4 * attnOps

/-! ## 6. Proof-Size Model (Anchored to `ProofLayout.lean` & `18.78 MB` in `docs/figures.tsv`) -/

/-- FlashProve header bytes (`OnBytes/Params/ProofLayout.lean`: 4 + 4 + 4 = 12 bytes). -/
def headerBytes : Nat := 12

/-- First Chain bytes for a chunk of `c` tokens (calibrated to `14.40 MB` on Maverick `L=48, c=1024`). -/
def firstChainBytes (s : Settings) (c : Nat) : Nat :=
  s.layers * (10 + log2Ceil (max 1 c)) * 15_000

/-- Shared Chain weight-opening bytes (calibrated to `3.90 MB` on Maverick `L=48`). -/
def sharedChainBytes (s : Settings) : Nat :=
  1_500_000 + s.layers * 50_000

/-- Second Chain proximity/smallness opening bytes (calibrated to `0.48 MB` on Maverick `L=48`). -/
def secondChainBytes (s : Settings) : Nat :=
  s.layers * 10_000

/-- Single-turn baseline FlashProve proof size in bytes (e.g. `18,780,012 B = 18.78 MB` on Maverick `c=1024`). -/
def flashProveProofBytes (s : Settings) (c : Nat) : Nat :=
  headerBytes + firstChainBytes s c + sharedChainBytes s + secondChainBytes s

/-- KV-block commitment header bytes (32B Merkle root + 32B salt digest + 64B metadata). -/
def kvCommitHeaderBytes : Nat := 128

/-- Opening proof bytes for a single KV block (or a single folded batched KV opening). -/
def singleKVOpenBytes (s : Settings) : Nat :=
  s.layers * 4_000

/-- Cross-turn attention sumcheck proof bytes on Turn `t` (bounded by `log2Ceil s.positions`). -/
def crossAttnSumcheckBytes (s : Settings) (pastTokens : Nat) : Nat :=
  let rounds := min (log2Ceil (max 1 pastTokens)) (log2Ceil (max 1 s.positions))
  s.layers * rounds * 64

/-- Construct the exact `TurnProofShape` for Turn `t` (0-indexed) of an incremental session. -/
def incrementalTurnProofShape (s : Settings) (c t : Nat)
    (layout : KVLayout) (kvOpen : KVOpeningMode) (wMode : WeightOpenMode) : TurnProofShape :=
  let pastToks := t * c
  let pastBlks := pastBlockCountAt t c layout
  let opensW := wMode.opensAtTurn t
  let kvOpenB := match kvOpen with
    | .folded => singleKVOpenBytes s
    | .perBlock => pastBlks * singleKVOpenBytes s
  { turnIndex := t
    chunkTokens := c
    pastTokens := pastToks
    pastBlockCount := pastBlks
    kvLayout := layout
    kvOpenMode := kvOpen
    weightOpenMode := wMode
    opensWeightsThisTurn := opensW
    headerBytes := headerBytes
    firstChainBytes := firstChainBytes s c
    kvCommitBytes := kvCommitHeaderBytes
    kvOpeningBytes := kvOpenB
    crossAttnSumcheckBytes := crossAttnSumcheckBytes s pastToks
    sharedChainBytes := if opensW then sharedChainBytes s else 2048
    secondChainBytes := secondChainBytes s }

/-- Turn-independent upper bound on per-turn proof size under `KVOpeningMode.folded`. -/
def foldedProofSizeBound (s : Settings) (c : Nat) : Nat :=
  headerBytes + firstChainBytes s c + kvCommitHeaderBytes + singleKVOpenBytes s +
    s.layers * log2Ceil (max 1 s.positions) * 64 + sharedChainBytes s + secondChainBytes s

/-- Total proof bytes summed across all `N` turns `t = 0 .. N - 1` under Incremental KV-Cache. -/
def incrementalTotalProofBytes (s : Settings) (sched : TurnSchedule) : Nat :=
  (List.range sched.turns).foldl
    (fun acc t =>
      acc + (incrementalTurnProofShape s sched.chunkSize t
        sched.kvLayout sched.kvOpenMode sched.weightOpenMode).totalBytes)
    0

/-- Total proof bytes across all `N` turns under Naive repeated FlashProve. -/
def naiveTotalProofBytes (s : Settings) (N c : Nat) : Nat :=
  (List.range N).foldl (fun acc t => acc + flashProveProofBytes s ((t + 1) * c)) 0

/-! ## 7. Calibrated H100 Wall-Clock Time Model (Microseconds `us`) -/

/-- Fixed weight-opening wall-clock time per Shared Chain batch in microseconds.
    - PCIe-streamed (`modelWeightGB > vramGB`): anchored to `51.746 s` at 232 GB (`docs/figures.tsv`).
    - VRAM-resident (`modelWeightGB ≤ vramGB`): HBM3 + GPU opening at `15 ms/GB` (min `1 ms`). -/
def weightOpenBatchUs (hw : HardwareProfile) : Nat :=
  if hw.fitsInVRAM then
    max 1_000 (hw.modelWeightGB * calVramWeightOpenPerGBUs)
  else
    (hw.modelWeightGB * calWeightOpen400BUs) / 232

/-- Prover trace + RS + Merkle + lookup time in microseconds for `elems` committed elements. -/
def traceTimeUs (elems : Nat) : Nat :=
  (elems * calTrace400BUs) / refTraceElems400B

/-- Prover causal-attention time in microseconds for `ops` attention pair-ops. -/
def attnTimeUs (ops : Nat) : Nat :=
  (ops * calAttn400BUs) / refAttnOps400B

/-- Summary metrics for a full `N`-turn session under one proving scheme. -/
structure SessionCost where
  schemeName : String
  traceElems : Nat
  kvCommittedElems : Nat
  kvRawElems : Nat
  attnOps : Nat
  rsOps : Nat
  merkleHashes : Nat
  sumcheckOps : Nat
  weightOpenings : Nat
  leafBatchesConsumed : Nat
  totalProofBytes : Nat
  lastTurnProofBytes : Nat
  /-- Amortized wall-clock time for this session in microseconds (accounting for `concurrentBatch`). -/
  totalWallUs : Nat
  /-- Portion of `totalWallUs` spent on trace + attention + KV (non-weight-opening). -/
  traceAndKVWallUs : Nat
  /-- Portion of `totalWallUs` spent on weight-table openings. -/
  weightOpenWallUs : Nat
  deriving Repr

/-- Number of Shared Chain weight-table openings across `N` turns under `wMode`. -/
def countWeightOpenings (N : Nat) (wMode : WeightOpenMode) : Nat :=
  match wMode with
  | .everyTurn => N
  | .temporalBatch k => ceilDiv N (max 1 k)

/-- Compute full `SessionCost` for **Naive repeated FlashProve** (re-proving `1*c, 2*c, ..., N*c`). -/
def evalNaive (s : Settings) (hw : HardwareProfile) (sched : TurnSchedule) : SessionCost :=
  let N := sched.turns
  let c := sched.chunkSize
  let B := max 1 sched.concurrentBatch
  let trElems := naiveFullLayerTrace s N c
  let aOps := naiveAttnOps s N c
  let wOpens := N
  let trUs := traceTimeUs trElems + attnTimeUs aOps
  let wUs := (wOpens * weightOpenBatchUs hw) / B
  { schemeName := "Naive FlashProve"
    traceElems := trElems
    kvCommittedElems := 0
    kvRawElems := 0
    attnOps := aOps
    rsOps := rsEncodingOps trElems (triSum N * c) sched.budget
    merkleHashes := blake2bMerkleHashes trElems sched.budget
    sumcheckOps := sumcheckFieldOps trElems aOps
    weightOpenings := wOpens
    leafBatchesConsumed := wOpens
    totalProofBytes := naiveTotalProofBytes s N c
    lastTurnProofBytes := if N == 0 then 0 else flashProveProofBytes s (N * c)
    totalWallUs := trUs + wUs
    traceAndKVWallUs := trUs
    weightOpenWallUs := wUs }

/-- Compute full `SessionCost` for **Incremental Committed KV-Cache**. -/
def evalIncremental (s : Settings) (hw : HardwareProfile) (sched : TurnSchedule) : SessionCost :=
  let N := sched.turns
  let c := sched.chunkSize
  let B := max 1 sched.concurrentBatch
  let trElems := incrementalFullLayerTrace s N c
  let kvElems := incrementalKVCommittedElems s N c sched.kvLayout sched.budget
  let kvRaw := incrementalKVRawElems s N c
  let aOps := incrementalAttnOps s N c
  let wOpens := countWeightOpenings N sched.weightOpenMode
  -- Past-KV opening prover overhead: O(1) per turn under folded, O(t) under perBlock
  let totalOpenSteps := match sched.kvOpenMode with
    | .folded => N
    | .perBlock => (List.range N).foldl (fun acc t => acc + pastBlockCountAt t c sched.kvLayout) 0
  let kvOpenUs := totalOpenSteps * (s.layers * 150) -- ~7.2 ms per folded opening on 48 layers
  let trUs := traceTimeUs (trElems + kvElems) + attnTimeUs aOps + kvOpenUs
  let wUs := (wOpens * weightOpenBatchUs hw) / B
  let lastProof :=
    if N == 0 then 0
    else (incrementalTurnProofShape s c (N - 1)
            sched.kvLayout sched.kvOpenMode sched.weightOpenMode).totalBytes
  { schemeName := "Incremental KV"
    traceElems := trElems
    kvCommittedElems := kvElems
    kvRawElems := kvRaw
    attnOps := aOps
    rsOps := rsEncodingOps trElems (N * c) sched.budget +
             rsEncodingOps kvElems (N * kvCommittedRowsPerTurn c sched.kvLayout sched.budget) sched.budget
    merkleHashes := blake2bMerkleHashes (trElems + kvElems) sched.budget
    sumcheckOps := sumcheckFieldOps (trElems + kvElems) aOps
    weightOpenings := wOpens
    leafBatchesConsumed := wOpens
    totalProofBytes := incrementalTotalProofBytes s sched
    lastTurnProofBytes := lastProof
    totalWallUs := trUs + wUs
    traceAndKVWallUs := trUs
    weightOpenWallUs := wUs }

/-- Compute full `SessionCost` for **Post-hoc One-Shot** (reference floor: 1 proof on `N * c` tokens). -/
def evalOneShot (s : Settings) (hw : HardwareProfile) (sched : TurnSchedule) : SessionCost :=
  let N := sched.turns
  let c := sched.chunkSize
  let B := max 1 sched.concurrentBatch
  let trElems := oneShotFullLayerTrace s N c
  let aOps := oneShotAttnOps s N c
  let wOpens := if N == 0 then 0 else 1
  let trUs := traceTimeUs trElems + attnTimeUs aOps
  let wUs := (wOpens * weightOpenBatchUs hw) / B
  let pf := if N == 0 then 0 else flashProveProofBytes s (N * c)
  { schemeName := "Post-hoc One-Shot"
    traceElems := trElems
    kvCommittedElems := 0
    kvRawElems := 0
    attnOps := aOps
    rsOps := rsEncodingOps trElems (N * c) sched.budget
    merkleHashes := blake2bMerkleHashes trElems sched.budget
    sumcheckOps := sumcheckFieldOps trElems aOps
    weightOpenings := wOpens
    leafBatchesConsumed := wOpens
    totalProofBytes := pf
    lastTurnProofBytes := pf
    totalWallUs := trUs + wUs
    traceAndKVWallUs := trUs
    weightOpenWallUs := wUs }

/-! ## 8. Machine-Checked Theorems (Zero `sorry`, Standard Axioms Only) -/

private theorem le_triSum (N : Nat) : N ≤ triSum N := by
  unfold triSum
  cases N with
  | zero => simp
  | succ k =>
    have h2 : 2 * (k + 1) ≤ (k + 1) * (k + 1 + 1) := by
      have : 2 ≤ k + 1 + 1 := by omega
      exact Nat.mul_le_mul_left (k + 1) this |> fun h => by
        simpa [Nat.mul_comm] using h
    omega

private theorem lt_triSum (N : Nat) (hN : 2 ≤ N) : N < triSum N := by
  unfold triSum
  have h1 : 3 ≤ N + 1 := by omega
  have h2 : 2 * N + 2 ≤ N * (N + 1) := by
    have h3 : 3 * N ≤ N * (N + 1) := by
      simpa [Nat.mul_comm] using Nat.mul_le_mul_left N h1
    omega
  omega

/-- **Theorem 1 (`incremental_trace_le_naive`):** For any model `s`, chunk size `c`, and
    turn count `N ≥ 1`, total full-layer activation trace work under Incremental KV-Cache is
    at most that of Naive repeated FlashProve. -/
theorem incremental_trace_le_naive (s : Settings) (N c : Nat) (_hN : 1 ≤ N) :
    incrementalFullLayerTrace s N c ≤ naiveFullLayerTrace s N c := by
  unfold incrementalFullLayerTrace naiveFullLayerTrace
  have hTri : N ≤ triSum N := le_triSum N
  exact Nat.mul_le_mul_right (layerTraceElemsPerToken s)
    (Nat.mul_le_mul_right s.layers (Nat.mul_le_mul_right c hTri))

/-- **Strict Corollary (`incremental_trace_lt_naive`):** For `N ≥ 2` and positive `c`, `layers`,
    and `layerTraceElemsPerToken`, incremental full-layer trace work is strictly smaller than
    naive repeated FlashProve. -/
theorem incremental_trace_lt_naive (s : Settings) (N c : Nat)
    (hN : 2 ≤ N) (hc : 0 < c) (hL : 0 < s.layers) (hT : 0 < layerTraceElemsPerToken s) :
    incrementalFullLayerTrace s N c < naiveFullLayerTrace s N c := by
  unfold incrementalFullLayerTrace naiveFullLayerTrace
  have hTri : N < triSum N := lt_triSum N hN
  have h1 : N * c < triSum N * c := Nat.mul_lt_mul_of_pos_right hTri hc
  have h2 : N * c * s.layers < triSum N * c * s.layers := Nat.mul_lt_mul_of_pos_right h1 hL
  exact Nat.mul_lt_mul_of_pos_right h2 hT

/-- **Theorem 2 (`folded_proofSize_const_in_t`):** Under `KVOpeningMode.folded`, the per-turn
    proof size at any turn index `t` is bounded above by `foldedProofSizeBound s c`, which is
    strictly independent of `t`. -/
theorem folded_proofSize_const_in_t (s : Settings) (c t : Nat)
    (layout : KVLayout) (wMode : WeightOpenMode) :
    (incrementalTurnProofShape s c t layout .folded wMode).totalBytes ≤
      foldedProofSizeBound s c := by
  unfold incrementalTurnProofShape TurnProofShape.totalBytes foldedProofSizeBound
  unfold crossAttnSumcheckBytes sharedChainBytes
  dsimp only
  have hMin : min (log2Ceil (max 1 (t * c))) (log2Ceil (max 1 s.positions)) ≤
      log2Ceil (max 1 s.positions) := Nat.min_le_right _ _
  have hAttn : s.layers * min (log2Ceil (max 1 (t * c))) (log2Ceil (max 1 s.positions)) * 64 ≤
      s.layers * log2Ceil (max 1 s.positions) * 64 :=
    Nat.mul_le_mul_right 64 (Nat.mul_le_mul_left s.layers hMin)
  have hShared : (if wMode.opensAtTurn t = true then 1_500_000 + s.layers * 50_000 else 2048) ≤
      1_500_000 + s.layers * 50_000 := by
    split <;> omega
  omega

/-- **Corollary (`folded_proofSize_le_perBlock`):** Once at least one past KV block exists,
    folded KV openings produce proofs no larger than per-block openings. -/
theorem folded_proofSize_le_perBlock (s : Settings) (c t : Nat)
    (layout : KVLayout) (wMode : WeightOpenMode)
    (hPast : 1 ≤ pastBlockCountAt t c layout) :
    (incrementalTurnProofShape s c t layout .folded wMode).totalBytes ≤
      (incrementalTurnProofShape s c t layout .perBlock wMode).totalBytes := by
  unfold incrementalTurnProofShape TurnProofShape.totalBytes
  dsimp only
  have hOpen : singleKVOpenBytes s ≤ pastBlockCountAt t c layout * singleKVOpenBytes s := by
    simpa [Nat.one_mul] using Nat.mul_le_mul_right (singleKVOpenBytes s) hPast
  omega

/-- **Theorem 3 (`kv_fraction_bound`):** Unconditional exact KV-to-trace ratio bound in terms of
    the GQA head counts `keyValueHeads` and `queryHeads`:
    `kvElemsPerTokenLayer s / layerTraceElemsPerToken s ≤ (4 * Gk) / (7 * H + 10 * Gk)`. -/
theorem kv_fraction_bound (s : Settings) :
    kvElemsPerTokenLayer s * (7 * s.queryHeads + 10 * s.keyValueHeads) ≤
      4 * s.keyValueHeads * layerTraceElemsPerToken s := by
  unfold kvElemsPerTokenLayer layerTraceElemsPerToken Settings.queryWidth Settings.keyValueWidth
  have hLower :
      7 * (s.queryHeads * s.headDim) + 10 * (s.keyValueHeads * s.headDim) ≤
      8 * s.hidden + 24 * s.width + 7 * (s.queryHeads * s.headDim) +
        10 * (s.keyValueHeads * s.headDim) +
        (if 0 < s.experts then 2 * s.hidden + 8 * s.experts else 0) := by
    omega
  have hMul := Nat.mul_le_mul_left (4 * s.keyValueHeads) hLower
  have hEq :
      4 * (s.keyValueHeads * s.headDim) * (7 * s.queryHeads + 10 * s.keyValueHeads) =
      4 * s.keyValueHeads * (7 * (s.queryHeads * s.headDim) + 10 * (s.keyValueHeads * s.headDim)) := by
    simp only [Nat.mul_add]
    have h1 : 4 * (s.keyValueHeads * s.headDim) * (7 * s.queryHeads) =
        4 * s.keyValueHeads * (7 * (s.queryHeads * s.headDim)) := by
      simp only [Nat.mul_assoc]
      rw [Nat.mul_left_comm s.headDim 7 (s.queryHeads)]
      rw [Nat.mul_comm s.headDim s.queryHeads]
    have h2 : 4 * (s.keyValueHeads * s.headDim) * (10 * s.keyValueHeads) =
        4 * s.keyValueHeads * (10 * (s.keyValueHeads * s.headDim)) := by
      simp only [Nat.mul_assoc]
      rw [Nat.mul_left_comm s.headDim 10 s.keyValueHeads]
      rw [Nat.mul_comm s.headDim s.keyValueHeads]
    omega
  rw [hEq]
  exact hMul

/-- **Tighter GQA Bound (`kv_fraction_bound_standard`):** For standard transformers where
    `width = queryWidth` and `hidden ≥ 2 * width`, the KV-to-trace fraction satisfies:
    `kvElemsPerTokenLayer s / layerTraceElemsPerToken s ≤ (4 * Gk) / (47 * H + 10 * Gk)`
    (≤ 2.02% for GQA 1:4, ≤ 1.63% for GQA 1:5, ≤ 1.04% for GQA 1:8). -/
theorem kv_fraction_bound_standard (s : Settings)
    (hWidth : s.width = s.queryWidth) (hHidden : 2 * s.width ≤ s.hidden) :
    kvElemsPerTokenLayer s * (47 * s.queryHeads + 10 * s.keyValueHeads) ≤
      4 * s.keyValueHeads * layerTraceElemsPerToken s := by
  unfold kvElemsPerTokenLayer layerTraceElemsPerToken
  rw [hWidth] at hHidden ⊢
  unfold Settings.queryWidth at hHidden ⊢
  unfold Settings.keyValueWidth
  have hLower :
      47 * (s.queryHeads * s.headDim) + 10 * (s.keyValueHeads * s.headDim) ≤
      8 * s.hidden + 24 * (s.queryHeads * s.headDim) + 7 * (s.queryHeads * s.headDim) +
        10 * (s.keyValueHeads * s.headDim) +
        (if 0 < s.experts then 2 * s.hidden + 8 * s.experts else 0) := by
    omega
  have hMul := Nat.mul_le_mul_left (4 * s.keyValueHeads) hLower
  have hEq :
      4 * (s.keyValueHeads * s.headDim) * (47 * s.queryHeads + 10 * s.keyValueHeads) =
      4 * s.keyValueHeads * (47 * (s.queryHeads * s.headDim) + 10 * (s.keyValueHeads * s.headDim)) := by
    simp only [Nat.mul_add]
    have h1 : 4 * (s.keyValueHeads * s.headDim) * (47 * s.queryHeads) =
        4 * s.keyValueHeads * (47 * (s.queryHeads * s.headDim)) := by
      simp only [Nat.mul_assoc]
      rw [Nat.mul_left_comm s.headDim 47 s.queryHeads]
      rw [Nat.mul_comm s.headDim s.queryHeads]
    have h2 : 4 * (s.keyValueHeads * s.headDim) * (10 * s.keyValueHeads) =
        4 * s.keyValueHeads * (10 * (s.keyValueHeads * s.headDim)) := by
      simp only [Nat.mul_assoc]
      rw [Nat.mul_left_comm s.headDim 10 s.keyValueHeads]
      rw [Nat.mul_comm s.headDim s.keyValueHeads]
    omega
  rw [hEq]
  exact hMul

end KVProve
