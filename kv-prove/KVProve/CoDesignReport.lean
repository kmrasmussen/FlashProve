import KVProve.CoDesignModel

/-!
# Project 2 Multi-GPU Co-Design Calibration & Prediction Report (`p2-codesign-report`)

Prints:
- **Section 1:** NVIDIA L4 Silicon Calibration Check (Predicted vs. Measured across all
  5 cuBLAS FP16 Pareto points + 3 Roofline stage points, printing `L4 CALIBRATION STATUS : PASS`),
- **Section 2:** Falsifiable Cross-GPU Pre-Registered Predictions for **RTX 4090**,
  **RTX 5090**, and **NVIDIA H100 SXM5** (full SM-split Pareto frontier + Stage-Aware eligibility),
- **Section 3:** End-to-End 3-KPI Table (**Serving `tok/s` | Post-Answer Proof Wait (ms) |
  Total Turn (ms) | Billed GPU-s Saved**) for `8B` (L4 / 4090 / 5090 / H100) and `400B 8×H100 B=24`.
-/

open KVProve.CoDesign

namespace KVProveCoDesignReport

/-- Format permille integer (`1590 -> "1.590x"`). -/
def fmtPermilleX (m : Nat) : String :=
  let whole := m / 1000
  let frac := m % 1000
  let fracStr :=
    if frac < 10 then s!"00{frac}"
    else if frac < 100 then s!"0{frac}"
    else s!"{frac}"
  s!"{whole}.{fracStr}x"

/-- Format tenths integer (`495 -> "49.5"`). -/
def fmtTenths (t : Nat) : String :=
  s!"{t / 10}.{t % 10}"

/-- Format permille as percentage with 1 decimal place (`125 -> "12.5%"`). -/
def fmtPermillePct (m : Nat) : String :=
  s!"{m / 10}.{m % 10}%"

/-- Compute relative error in permille (`|pred - meas| * 1000 / meas`). -/
def relErrPermille (pred meas : Nat) : Nat :=
  if meas == 0 then 0
  else
    let diff := if meas ≤ pred then pred - meas else meas - pred
    (diff * 1000 + meas / 2) / meas

/-- Left-pad string to width `w`. -/
def padL (w : Nat) (s : String) : String :=
  if s.length >= w then s else String.ofList (List.replicate (w - s.length) ' ') ++ s

/-- Right-pad string to width `w`. -/
def padR (w : Nat) (s : String) : String :=
  if s.length >= w then s else s ++ String.ofList (List.replicate (w - s.length) ' ')

def runL4CalibrationCheck : IO Bool := do
  IO.println "===================================================================================================="
  IO.println "SECTION 1: NVIDIA L4 SILICON CALIBRATION CHECK (Predicted vs. Measured Runs #3-#5, sm_89 58 SMs)"
  IO.println "===================================================================================================="
  IO.println (padR 34 "Benchmark Point" ++ padL 10 "Pred a" ++ padL 10 "Meas a" ++
    padL 10 "Pred n" ++ padL 10 "Meas n" ++ padL 10 "Pred Eff" ++ padL 10 "Meas Eff" ++ padL 8 "Err")
  IO.println (String.ofList (List.replicate 102 '-'))
  let allPts := l4ParetoPoints ++ l4StageRooflinePoints
  let mut allPass := true
  for pt in allPts do
    let pa := predictAlphaDecPermille gpuL4 pt.stage pt.decSMs
    let pe := predictEtaPrvPermille gpuL4 pt.stage pt.decSMs
    let pEff := predictCombinedEffPermille gpuL4 pt.stage pt.decSMs
    let err := relErrPermille pEff pt.measuredEffPermille
    let ok := decide (withinPermilleError pEff pt.measuredEffPermille 100)
    if !ok then allPass := false
    IO.println (padR 34 pt.label ++
      padL 10 (fmtPermilleX pa) ++ padL 10 (fmtPermilleX pt.measuredAlphaPermille) ++
      padL 10 (fmtPermilleX pe) ++ padL 10 (fmtPermilleX pt.measuredEtaPermille) ++
      padL 10 (fmtPermilleX pEff) ++ padL 10 (fmtPermilleX pt.measuredEffPermille) ++
      padL 8 (fmtPermillePct err))
  IO.println ""
  IO.println s!"  Empirical Naive Dual Streams vs. GreenCtx (L4): eta {fmtPermilleX l4NaiveDualStreamsEta} -> {fmtPermilleX l4GreenCtxEmpiricalEta} (>12x), Eff {fmtPermilleX l4NaiveDualStreamsEff} -> {fmtPermilleX l4GreenCtxEmpiricalEff}"
  IO.println s!"  L4 CALIBRATION STATUS : {if allPass then "PASS" else "FAIL"}\n"
  return allPass

def printCrossGPUPredictions : IO Unit := do
  IO.println "===================================================================================================="
  IO.println "SECTION 2: FALSIFIABLE CROSS-GPU PRE-REGISTERED PREDICTIONS (RTX 4090 / RTX 5090 / H100 SXM5)"
  IO.println "===================================================================================================="
  IO.println "  [2A] Stage-Aware Roofline Eligibility (I_stage > R_GPU):"
  IO.println (padR 22 "GPU" ++ padL 8 "Arch" ++ padL 6 "SMs" ++ padL 9 "BW GB/s" ++
    padL 8 "Ridge" ++ padL 12 "RS NTT(60)" ++ padL 13 "BLAKE2b(250)" ++ padL 14 "Sumcheck(400)" ++ padL 11 "WtOpen(4)")
  IO.println (String.ofList (List.replicate 103 '-'))
  let gpus : List GPUCoDesignProfile := [gpuL4, gpuRTX4090, gpuRTX5090, gpuH100]
  for g in gpus do
    let elig (st : ZKStageKind) : String :=
      if stageEligibleForCoSchedule g st then "CO-SCHED" else "SKIP(DRAM)"
    IO.println (padR 22 g.name ++ padL 8 g.arch ++ padL 6 s!"{g.smCount}" ++
      padL 9 s!"{g.sustainedBW_GBs}" ++ padL 8 s!"{g.ridgeOpsPerByte}" ++
      padL 12 (elig .rsNTT) ++ padL 13 (elig .blake2bMerkle) ++
      padL 14 (elig .sumcheckALU) ++ padL 11 (elig .weightOpen))
  IO.println ""
  IO.println "  [2B] Pre-Registered SM-Split Pareto Frontiers (Dec/Prv SMs -> alpha_dec, eta_prv, Eff):"
  let gpuSplits : List (GPUCoDesignProfile × List Nat) :=
    [ (gpuRTX4090, [16, 24, 32, 48, 64]),
      (gpuRTX5090, [20, 28, 40, 60, 84]),
      (gpuH100,    [16, 24, 32, 48, 64]) ]
  for (g, splits) in gpuSplits do
    IO.println s!"\n  >> {g.name} ({g.arch}, {g.smCount} SMs, {g.sustainedBW_GBs} GB/s, ridge={g.ridgeOpsPerByte} ops/B, sat={g.decodeSatSMs} SMs):"
    IO.println (padR 14 "SM Split" ++
      padL 12 "NTT a" ++ padL 10 "NTT Eff" ++
      padL 12 "B2b a" ++ padL 10 "B2b n" ++ padL 10 "B2b Eff" ++
      padL 12 "Sum a" ++ padL 10 "Sum Eff")
    IO.println (String.ofList (List.replicate 90 '-'))
    for d in splits do
      let p := proverSMs g d
      let nttA := predictAlphaDecPermille g .rsNTT d
      let nttE := predictCombinedEffPermille g .rsNTT d
      let b2bA := predictAlphaDecPermille g .blake2bMerkle d
      let b2bN := predictEtaPrvPermille g .blake2bMerkle d
      let b2bE := predictCombinedEffPermille g .blake2bMerkle d
      let sumA := predictAlphaDecPermille g .sumcheckALU d
      let sumE := predictCombinedEffPermille g .sumcheckALU d
      IO.println (padR 14 s!"{d}/{p}" ++
        padL 12 (fmtPermilleX nttA) ++ padL 10 (fmtPermilleX nttE) ++
        padL 12 (fmtPermilleX b2bA) ++ padL 10 (fmtPermilleX b2bN) ++ padL 10 (fmtPermilleX b2bE) ++
        padL 12 (fmtPermilleX sumA) ++ padL 10 (fmtPermilleX sumE))
  IO.println ""

def modeLabel : CoScheduleMode → String
  | .sequential => "Sequential"
  | .naiveAllStageGreenCtx => "Blind GreenCtx"
  | .stageAwareGreenCtx => "Stage-Aware GC"

def printEndToEndKPITable : IO Unit := do
  IO.println "===================================================================================================="
  IO.println "SECTION 3: END-TO-END 3-KPI TABLE (Serving tok/s | Post-Answer Wait | Total Turn | Billed GPU-s Saved)"
  IO.println "===================================================================================================="
  let cases : List (GPUCoDesignProfile × CoDesignWorkload × Nat) :=
    [ (gpuL4,      workload8B_L4,       16),
      (gpuRTX4090, workload8B_4090,     24),
      (gpuRTX5090, workload8B_5090,     28),
      (gpuH100,    workload8B_H100,     24),
      (gpuH100,    workload400B_8xH100, 24) ]
  IO.println (padR 38 "Workload & Policy" ++ padL 13 "Serving tok/s" ++
    padL 15 "Post-Ans Wait" ++ padL 13 "Total Turn" ++ padL 14 "Billed Saved")
  IO.println (String.ofList (List.replicate 93 '-'))
  for (g, w, decSMs) in cases do
    IO.println s!"  {w.name} [split {decSMs}/{proverSMs g decSMs} SMs]"
    for mode in [CoScheduleMode.sequential, .naiveAllStageGreenCtx, .stageAwareGreenCtx] do
      let k := evalCoDesignTurnKPIs g w mode decSMs
      IO.println (padR 38 ("    " ++ modeLabel mode) ++
        padL 13 (fmtTenths k.servingTokPerSecX10) ++
        padL 15 s!"{k.postAnswerWaitMs} ms" ++
        padL 13 s!"{k.totalTurnMs} ms" ++
        padL 14 (fmtPermillePct k.billedSavingsPermille))
  IO.println ""

end KVProveCoDesignReport

def main : IO Unit := do
  let ok ← KVProveCoDesignReport.runL4CalibrationCheck
  KVProveCoDesignReport.printCrossGPUPredictions
  KVProveCoDesignReport.printEndToEndKPITable
  if !ok then
    throw (IO.userError "L4 calibration check failed!")
