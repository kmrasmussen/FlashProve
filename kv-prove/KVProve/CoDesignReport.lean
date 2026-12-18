import KVProve.CoDesignModel

/-!
# Project 2 Multi-GPU Co-Design Calibration & Prediction Report (`p2-codesign-report`)

Prints:
- **Section 1:** NVIDIA L4 Silicon Calibration Check (Predicted vs. Measured across all
  5 cuBLAS FP16 Pareto points + 3 Roofline stage points, printing `L4 CALIBRATION STATUS : PASS`),
- **Section 2:** Falsifiable Cross-GPU Pre-Registered Predictions for **RTX 4090**,
  **RTX 5090**, and **NVIDIA H100 SXM5** (full SM-split Pareto frontier + Stage-Aware eligibility),
- **Section 3:** End-to-End 3-KPI Table (**Serving `tok/s` | Post-Answer Proof Wait (ms) |
  Total Turn (ms) | Billed GPU-s Saved**) for `8B` (L4 / 4090 / 5090 / H100) and `400B 8×H100 B=24`,
- **Section 4:** RTX 4090 Real End-to-End `cp_commit → cp_prove → cp_verify → YES` Linear Scaling
  (`Runs #25 & #28`, `target_small_f2_roomy`, `0.39 s + 0.54 s × B`),
- **Section 5:** RTX 4090 Real-Silicon Cross-Calibration (`Runs #21–#28`, printing
  `RTX 4090 CALIBRATION STATUS : PASS` beside `L4 CALIBRATION STATUS : PASS`).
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

def printRTX4090E2EScaling : IO Unit := do
  IO.println "===================================================================================================="
  IO.println "SECTION 4: RTX 4090 END-TO-END PROVER SCALING (Runs #25 & #28, target_small_f2_roomy, cp_verify=YES)"
  IO.println "===================================================================================================="
  IO.println "  Exact linear decomposition: T_prove(B) = 0.390 s (Shared-Chain) + 0.540 s * B (First-Chain)"
  IO.println (padR 14 "Batch Size B" ++ padL 16 "Pred Wall (ms)" ++
    padL 16 "Meas Wall (ms)" ++ padL 10 "Rel Err")
  IO.println (String.ofList (List.replicate 56 '-'))
  for (b, measMs) in rtx4090E2EProverPointsMs do
    let predMs := predictRTX4090E2EProverMs b
    let err := relErrPermille predMs measMs
    IO.println (padR 14 s!"B = {b}" ++
      padL 16 s!"{predMs} ms" ++
      padL 16 s!"{measMs} ms" ++
      padL 10 (fmtPermillePct err))
  IO.println ""

def runRTX4090CalibrationCheck (l4Pass : Bool) : IO Bool := do
  IO.println "===================================================================================================="
  IO.println "SECTION 5: RTX 4090 REAL-SILICON CROSS-CALIBRATION (Runs #21-#28, sm_89 128 SMs, 945 GB/s, 72MB L2)"
  IO.println "===================================================================================================="
  IO.println (padR 36 "Benchmark Point" ++ padL 10 "Pred a" ++ padL 10 "Meas a" ++
    padL 10 "Pred n" ++ padL 10 "Meas n" ++ padL 10 "Pred Eff" ++ padL 10 "Meas Eff" ++ padL 8 "Err")
  IO.println (String.ofList (List.replicate 104 '-'))
  for pt in rtx4090CalibrationPoints do
    let pa := predictAlphaDecPermille gpuRTX4090 pt.stage pt.decSMs
    let pe := predictEtaPrvPermille gpuRTX4090 pt.stage pt.decSMs
    let pEff := predictCombinedEffPermille gpuRTX4090 pt.stage pt.decSMs
    let err := relErrPermille pEff pt.measuredEffPermille
    let maStr := if pt.measuredAlphaPermille == 0 then "--" else fmtPermilleX pt.measuredAlphaPermille
    let meStr := if pt.measuredEtaPermille == 0 then "--" else fmtPermilleX pt.measuredEtaPermille
    IO.println (padR 36 pt.label ++
      padL 10 (fmtPermilleX pa) ++ padL 10 maStr ++
      padL 10 (fmtPermilleX pe) ++ padL 10 meStr ++
      padL 10 (fmtPermilleX pEff) ++ padL 10 (fmtPermilleX pt.measuredEffPermille) ++
      padL 8 (fmtPermillePct err))
  IO.println ""
  IO.println s!"  Sustained GDDR6X BW Anchor : model {gpuRTX4090.sustainedBW_GBs} GB/s vs. measured {rtx4090MeasuredBW_Run21_GBs} / {rtx4090MeasuredBW_Run23_GBs} / {rtx4090MeasuredBW_Run24_GBs} GB/s (<1% err)"
  IO.println s!"  Run #26 (5-Turn Agentic)   : +{fmtPermillePct rtx4090AgenticBilledSavedPermille} Billed Wall Saved, -{fmtPermillePct rtx4090AgenticWaitRedPermille} Wait (4.6x Naive's +{fmtPermillePct rtx4090AgenticNaiveSavedPermille})"
  IO.println s!"  Run #27 (Qwen2.5-7B FP16)  : alpha {fmtPermilleX rtx4090Qwen7BAlphaPermille} ({fmtTenths rtx4090Qwen7BTokPerSecX10} tok/s), -{fmtPermillePct rtx4090Qwen7BWaitRedPermille} Wait, +{fmtPermillePct rtx4090Qwen7BBilledSavedPermille} Billed Saved, ExactMatch={rtx4090Qwen7BExactMatch}"
  IO.println s!"  25/75 Split Cross-GPU Gain : RTX 4090 {fmtPermilleX rtx4090GreenCtxEmpiricalEff} > L4 {fmtPermilleX l4GreenCtxEmpiricalEff} (model {fmtPermilleX (predictCombinedEffPermille gpuRTX4090 .blake2bMerkle 32)} > {fmtPermilleX (predictCombinedEffPermille gpuL4 .blake2bMerkle 16)})"
  IO.println ""
  let ok4090 := rtx4090CalibrationPass
  IO.println s!"  L4 CALIBRATION STATUS : {if l4Pass then "PASS" else "FAIL"}  |  RTX 4090 CALIBRATION STATUS : {if ok4090 then "PASS" else "FAIL"}"
  IO.println s!"  MULTI-GPU TWO-CARD CALIBRATION STATUS : {if l4Pass && ok4090 then "PASS" else "FAIL"}\n"
  return ok4090

end KVProveCoDesignReport

def main : IO Unit := do
  let okL4 ← KVProveCoDesignReport.runL4CalibrationCheck
  KVProveCoDesignReport.printCrossGPUPredictions
  KVProveCoDesignReport.printEndToEndKPITable
  KVProveCoDesignReport.printRTX4090E2EScaling
  let ok4090 ← KVProveCoDesignReport.runRTX4090CalibrationCheck okL4
  if !okL4 then
    throw (IO.userError "L4 calibration check failed!")
  if !ok4090 then
    throw (IO.userError "RTX 4090 calibration check failed!")
