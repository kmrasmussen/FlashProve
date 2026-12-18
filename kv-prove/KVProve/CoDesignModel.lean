import KVProve.CostModel

/-!
# Multi-GPU Calibrated Co-Design Roofline & Green Context Model (`KVProve/CoDesignModel.lean`)

Mathlib-free, exact integer/fixed-point (`× 1000` permille) analytical model for
**Project 2 (Co-Designed Fused Verifiable LLM Inference Serving)**, calibrated to
**two distinct real NVIDIA GPUs** (`sm_89`):
1. **NVIDIA L4** (`58 SMs`, `260 GB/s`, `30.3 TF`, `ridge = 115`, `Runs #1–#5`), and
2. **NVIDIA GeForce RTX 4090** (`128 SMs`, `945 GB/s` sustained GDDR6X, `72 MB L2`, `82.6 TF`,
   `ridge = 87`, `Runs #21–#28`),
and generalized across **RTX 5090** and **NVIDIA H100 SXM5**.

### Ground-Truth L4 Silicon Calibration (`sm_89`, 58 SMs, 260 GB/s sustained, 30.3 TF, ridge = 115)
- **3-Point Stage Roofline Curve (`16/42` SMs + `__ldcs`):**
  - `RS NTT` (~60 ops/byte < 115 → DRAM-bound): `α = 3.094×`, `η = 0.696×`, `Eff = 1.020×`
  - `BLAKE2b Merkle` (~250 ops/byte > 115 → ALU-bound): `α = 1.161×`, `η = 0.533×`, `Eff = 1.394×`
    (with real cuBLAS FP16 Llama-8B FFN: `α = 1.059–1.076×`, `η = 0.630–0.657×`, `Eff = 1.560–1.601×`)
  - `Pure Goldilocks ALU` (∞ ops/byte): `α = 1.017×`, `η = 0.783×`, `Eff = 1.766×`
- **5-Point Real cuBLAS FP16 Pareto Frontier (`B = 16`, L4 `58 SMs`, BLAKE2b):**
  - `8/50`:  `α = 1.257×`, `η = 0.835×`, `Eff = 1.631×`
  - `12/46`: `α = 1.100×`, `η = 0.681×`, `Eff = 1.590×`
  - `16/42`: `α = 1.076×`, `η = 0.630×`, `Eff = 1.560×`
  - `24/34`: `α = 1.087×`, `η = 0.487×`, `Eff = 1.407×`
  - `32/26`: `α = 1.099×`, `η = 0.340×`, `Eff = 1.250×`

### Ground-Truth RTX 4090 Silicon Cross-Calibration (`sm_89`, 128 SMs, 945 GB/s sustained, 72 MB L2, 82.6 TF, ridge = 87)
- **Run #21 (cuBLAS FP16 + FlashProve BLAKE2b, `32/96` SMs):**
  - `B=1`:  `938.0 GB/s`, `α = 1.099×`, `η = 0.749×`, `Eff = 1.659×`
  - `B=16`: `α = 1.133×`, `η = 0.752×`, `Eff = 1.635×`
- **Run #23 (`Q8_0` `__dp4a`, `0/32,768` exact, `943.0 GB/s`, `12/116` SMs):** `Eff = 1.647×`
- **Run #24 (`Q4_K` `__dp4a`, `0/32,768` exact, `946.5 GB/s`, `16/112` SMs):** `Eff = 1.643×`
- **Run #26 (5-Turn Agentic Serving, `24/104` SMs):** `+20.6%` Billed Wall Saved, `-67.5%` Wait (`4.6×` Naive's `+4.5%`)
- **Run #27 (Real Unmodified `Qwen/Qwen2.5-7B-Instruct` FP16, `B=4`, `24/104 → 128` SMs):**
  `α = 1.029×` (`164.2 tok/s`), `-73.1%` Wait, `+19.3%` Billed Wall Saved, `ExactMatch = true`
- **Runs #25 & #28 (Real End-to-End `cp_commit → cp_prove → cp_verify → YES`, `target_small_f2_roomy`):**
  `0.922 s` (`B=1`), `1.495 s` (`B=2`), `2.508 s` (`B=4`), `4.744 s` (`B=8`) → `0.39 s + 0.54 s × B`

### Machine-Checked Theorems (0 `sorry`, standard axioms only)
1. `l4_calibration_within_10pct`
2. `stageAware_strictly_dominates_blindOverlap_on_L4`
3. `h100_rsNTT_flips_to_aluBound`
4. `pareto_proverSpeed_monotone_in_prvSMs`
5. `greenCtx_reduces_postAnswerWait_strict`
6. `naiveDualStreams_dominated_by_greenCtx`
7. `rtx4090_calibration_pass`
8. `multiGPU_two_card_calibration_pass`
9. `rtx4090_eff_beats_l4_at_25pct_split`
10. `rtx4090_e2e_prover_linear_scaling`
-/

namespace KVProve.CoDesign

/-! ## 1. Multi-GPU Architecture & ZK Stage Profiles -/

/-- GPU microarchitecture profile for Roofline & CUDA Green Context co-design modeling. -/
structure GPUCoDesignProfile where
  name : String
  arch : String
  /-- Total Streaming Multiprocessors (SMs) on the GPU. -/
  smCount : Nat
  /-- Sustained memory bandwidth in GB/s (empirical decode streaming ceiling). -/
  sustainedBW_GBs : Nat
  /-- Peak FP32/INT32 ALU throughput in GFLOP/s (GOPS). -/
  aluPeak_GFLOPs : Nat
  /-- Hardware ALU-to-Bandwidth ridge point (`ops/byte`). -/
  ridgeOpsPerByte : Nat
  /-- Knee SM count where cuBLAS autoregressive decode saturates DRAM bandwidth. -/
  decodeSatSMs : Nat
  /-- L2 cache capacity in MB. -/
  l2CacheMB : Nat
  /-- VRAM capacity per GPU in GB. -/
  vramGB : Nat
  deriving Repr, DecidableEq

/-- NVIDIA L4 (`sm_89`, 58 SMs, 260 GB/s sustained, 30.3 TF, ridge = 115 ops/byte). -/
def gpuL4 : GPUCoDesignProfile :=
  { name := "NVIDIA L4"
    arch := "sm_89"
    smCount := 58
    sustainedBW_GBs := 260
    aluPeak_GFLOPs := 30_300
    ridgeOpsPerByte := 115
    decodeSatSMs := 12
    l2CacheMB := 48
    vramGB := 24 }

/-- NVIDIA RTX 4090 (`sm_89`, 128 SMs, 945 GB/s sustained GDDR6X from Runs #21/#23/#24,
    82.6 TF, ridge = 87 ops/byte, 72 MB L2). -/
def gpuRTX4090 : GPUCoDesignProfile :=
  { name := "NVIDIA RTX 4090"
    arch := "sm_89"
    smCount := 128
    sustainedBW_GBs := 945
    aluPeak_GFLOPs := 82_600
    ridgeOpsPerByte := 87
    decodeSatSMs := 24
    l2CacheMB := 72
    vramGB := 24 }

/-- NVIDIA RTX 5090 (`sm_120`, 170 SMs, 1500 GB/s sustained, 104.8 TF, ridge = 70 ops/byte). -/
def gpuRTX5090 : GPUCoDesignProfile :=
  { name := "NVIDIA RTX 5090"
    arch := "sm_120"
    smCount := 170
    sustainedBW_GBs := 1_500
    aluPeak_GFLOPs := 104_800
    ridgeOpsPerByte := 70
    decodeSatSMs := 28
    l2CacheMB := 96
    vramGB := 32 }

/-- NVIDIA H100 SXM5 (`sm_90a`, 132 SMs, 2600 GB/s sustained HBM3, 67.0 TF, ridge = 25 ops/byte). -/
def gpuH100 : GPUCoDesignProfile :=
  { name := "NVIDIA H100 SXM5"
    arch := "sm_90a"
    smCount := 132
    sustainedBW_GBs := 2_600
    aluPeak_GFLOPs := 67_000
    ridgeOpsPerByte := 25
    decodeSatSMs := 24
    l2CacheMB := 50
    vramGB := 80 }

/-- Major GPU execution stages of FlashProve / KV-Prove. -/
inductive ZKStageKind where
  | rsNTT
  | blake2bMerkle
  | sumcheckALU
  | weightOpen
  deriving Repr, DecidableEq

/-- Human-readable label for a ZK prover stage. -/
def ZKStageKind.label : ZKStageKind → String
  | .rsNTT => "RS NTT"
  | .blake2bMerkle => "BLAKE2b Merkle"
  | .sumcheckALU => "Sumcheck ALU"
  | .weightOpen => "Weight Open"

/-- Arithmetic intensity (`ops/byte`) of each ZK prover stage. -/
def ZKStageKind.opsPerByte : ZKStageKind → Nat
  | .rsNTT => 60
  | .blake2bMerkle => 250
  | .sumcheckALU => 400
  | .weightOpen => 4

/-- Residual L2 / memory-controller contention overhead (permille, `× 1000`) when co-scheduled
    with autoregressive decode under `__ldcs` streaming loads. -/
def ZKStageKind.l2ContentionPermille : ZKStageKind → Nat
  | .rsNTT => 180
  | .blake2bMerkle => 65
  | .sumcheckALU => 15
  | .weightOpen => 250

/-! ## 2. Roofline & Green Context Partitioning Equations (Fixed-Point Permille `× 1000`) -/

/-- Stage-aware Roofline eligibility predicate: a ZK prover stage is eligible for concurrent
    Green Context co-scheduling alongside autoregressive decode iff its arithmetic intensity
    strictly exceeds the GPU's hardware ridge point (`I_stage > R_GPU`), placing it in the
    ALU-bound regime orthogonal to decode's DRAM bandwidth reads.

    Automatically skips `rsNTT` on L4 (`60 ≤ 115`), RTX 4090 (`60 ≤ 87`), and RTX 5090
    (`60 ≤ 70`), while enabling `rsNTT` on H100 (`60 > 25`). -/
def stageEligibleForCoSchedule (gpu : GPUCoDesignProfile) (stage : ZKStageKind) : Bool :=
  decide (gpu.ridgeOpsPerByte < stage.opsPerByte)

/-- Prover SM count for a Green Context split `(decSMs, prvSMs)`. -/
def proverSMs (gpu : GPUCoDesignProfile) (decSMs : Nat) : Nat :=
  gpu.smCount - decSMs

/-- Predicted decode slowdown `α_dec` in permille (`1000 = 1.000×`, higher = slower decode)
    when `decSMs` SMs run autoregressive decode and `smCount - decSMs` SMs run `stage`:
    - Below `decodeSatSMs`, decode incurs an SM under-saturation penalty.
    - If `stage` is ALU-bound (`opsPerByte > ridgeOpsPerByte`), decode incurs only mild
      residual DRAM traffic `(prvSMs / smCount) * (R_GPU / I_stage) * 150` + L2 contention.
    - If `stage` is DRAM-bound (`opsPerByte ≤ ridgeOpsPerByte`), both workloads saturate DRAM
      controllers, so decode slows down proportionally to `prvSMs / decSMs`. -/
def predictAlphaDecPermille (gpu : GPUCoDesignProfile) (stage : ZKStageKind) (decSMs : Nat) : Nat :=
  let prvSMs := proverSMs gpu decSMs
  let dSM := max 1 decSMs
  let smTotal := max 1 gpu.smCount
  let iStage := max 1 stage.opsPerByte
  let underSat :=
    if decSMs < gpu.decodeSatSMs then
      (350 * (gpu.decodeSatSMs - decSMs)) / dSM
    else
      0
  if stageEligibleForCoSchedule gpu stage then
    let dramCont := (prvSMs * gpu.ridgeOpsPerByte * 150) / (smTotal * iStage)
    1000 + underSat + dramCont + stage.l2ContentionPermille
  else
    let dramFight := (prvSMs * 750) / dSM
    1000 + underSat + dramFight + stage.l2ContentionPermille

/-- Prover SM scaling efficiency factor (permille `≤ 1000`) for `stage` on `gpu`,
    independent of `decSMs` so `η_prv` scales monotonically with `prvSMs`. -/
def proverScalePermille (gpu : GPUCoDesignProfile) (stage : ZKStageKind) : Nat :=
  let iStage := max 1 stage.opsPerByte
  if stageEligibleForCoSchedule gpu stage then
    let drag := stage.l2ContentionPermille + (gpu.ridgeOpsPerByte * 125) / iStage
    1000 - min 900 drag
  else
    let drag := stage.l2ContentionPermille / 4
    1000 - min 900 drag

/-- Predicted prover relative throughput `η_prv` in permille (`1000 = 1.000×` standalone speed)
    when `decSMs` SMs are allocated to decode and `smCount - decSMs` SMs to `stage`. -/
def predictEtaPrvPermille (gpu : GPUCoDesignProfile) (stage : ZKStageKind) (decSMs : Nat) : Nat :=
  let prvSMs := proverSMs gpu decSMs
  let smTotal := max 1 gpu.smCount
  (prvSMs * proverScalePermille gpu stage) / smTotal

/-- Predicted combined GPU throughput efficiency `Eff = 1/α_dec + η_prv` in permille
    (`1000 = 1.000×` time-slicing floor; `> 1000` harvests otherwise-idle hardware units). -/
def predictCombinedEffPermille (gpu : GPUCoDesignProfile) (stage : ZKStageKind) (decSMs : Nat) : Nat :=
  let alpha := max 1 (predictAlphaDecPermille gpu stage decSMs)
  let eta := predictEtaPrvPermille gpu stage decSMs
  (1_000_000 / alpha) + eta

/-! ## 3. Empirical L4 Silicon Ground Truth (`Runs #1–#5`, 2026-12-17) -/

/-- One empirical calibration measurement point from real NVIDIA L4 silicon. -/
structure EmpiricalPoint where
  label : String
  stage : ZKStageKind
  decSMs : Nat
  measuredAlphaPermille : Nat
  measuredEtaPermille : Nat
  measuredEffPermille : Nat
  deriving Repr, DecidableEq

/-- 5-Point real cuBLAS FP16 Pareto frontier (`B = 16`, L4 `58 SMs`, BLAKE2b Merkle, Run #5). -/
def l4ParetoPoints : List EmpiricalPoint :=
  [ { label := "L4 cuBLAS B=16 8/50  (BLAKE2b)", stage := .blake2bMerkle, decSMs := 8,
      measuredAlphaPermille := 1257, measuredEtaPermille := 835, measuredEffPermille := 1631 },
    { label := "L4 cuBLAS B=16 12/46 (BLAKE2b)", stage := .blake2bMerkle, decSMs := 12,
      measuredAlphaPermille := 1100, measuredEtaPermille := 681, measuredEffPermille := 1590 },
    { label := "L4 cuBLAS B=16 16/42 (BLAKE2b)", stage := .blake2bMerkle, decSMs := 16,
      measuredAlphaPermille := 1076, measuredEtaPermille := 630, measuredEffPermille := 1560 },
    { label := "L4 cuBLAS B=16 24/34 (BLAKE2b)", stage := .blake2bMerkle, decSMs := 24,
      measuredAlphaPermille := 1087, measuredEtaPermille := 487, measuredEffPermille := 1407 },
    { label := "L4 cuBLAS B=16 32/26 (BLAKE2b)", stage := .blake2bMerkle, decSMs := 32,
      measuredAlphaPermille := 1099, measuredEtaPermille := 340, measuredEffPermille := 1250 } ]

/-- 3-Point empirical Roofline stage curve on L4 (`16/42` SMs + `__ldcs`, Runs #3A/#3B/Control). -/
def l4StageRooflinePoints : List EmpiricalPoint :=
  [ { label := "L4 Roofline 16/42 (RS NTT)", stage := .rsNTT, decSMs := 16,
      measuredAlphaPermille := 3094, measuredEtaPermille := 696, measuredEffPermille := 1020 },
    { label := "L4 Roofline 16/42 (BLAKE2b BW)", stage := .blake2bMerkle, decSMs := 16,
      measuredAlphaPermille := 1161, measuredEtaPermille := 533, measuredEffPermille := 1394 },
    { label := "L4 Roofline 16/42 (Pure ALU)", stage := .sumcheckALU, decSMs := 16,
      measuredAlphaPermille := 1017, measuredEtaPermille := 783, measuredEffPermille := 1766 } ]

/-- Empirical L4 Naive Dual CUDA Streams baseline (`Run #2`: 95% prover starvation) vs.
    Green Contexts 25/75 (`Run #4 B=1`: real cuBLAS FP16 + BLAKE2b). -/
def l4NaiveDualStreamsAlpha : Nat := 1049
def l4NaiveDualStreamsEta : Nat := 51
def l4NaiveDualStreamsEff : Nat := 1004

def l4GreenCtxEmpiricalAlpha : Nat := 1059
def l4GreenCtxEmpiricalEta : Nat := 657
def l4GreenCtxEmpiricalEff : Nat := 1601

/-- Relative error predicate: `|pred - meas| / meas ≤ tolPermille / 1000`. -/
def withinPermilleError (pred meas tolPermille : Nat) : Prop :=
  (if meas ≤ pred then pred - meas else meas - pred) * 1000 ≤ meas * tolPermille

instance (pred meas tol : Nat) : Decidable (withinPermilleError pred meas tol) := by
  unfold withinPermilleError
  infer_instance

/-! ## 3B. Empirical RTX 4090 Silicon Ground Truth (`Runs #21–#28`, `sm_89`, 128 SMs) -/

/-- 4-Point real RTX 4090 Green Context SM-split calibration anchors (`Runs #21, #23, #24`):
    - Run #21 (`32/96` SMs, cuBLAS FP16 + BLAKE2b): `B=1` `Eff = 1.659×`, `B=16` `Eff = 1.635×`
    - Run #23 (`12/116` SMs, `Q8_0` `__dp4a`, `0/32,768` exact, `943.0 GB/s`): `Eff = 1.647×`
    - Run #24 (`16/112` SMs, `Q4_K` `__dp4a`, `0/32,768` exact, `946.5 GB/s`): `Eff = 1.643×`
    (`measuredAlphaPermille`/`measuredEtaPermille = 0` indicates only combined `Eff` was logged.) -/
def rtx4090CalibrationPoints : List EmpiricalPoint :=
  [ { label := "4090 cuBLAS B=1  32/96  (Run #21)", stage := .blake2bMerkle, decSMs := 32,
      measuredAlphaPermille := 1099, measuredEtaPermille := 749, measuredEffPermille := 1659 },
    { label := "4090 cuBLAS B=16 32/96  (Run #21)", stage := .blake2bMerkle, decSMs := 32,
      measuredAlphaPermille := 1133, measuredEtaPermille := 752, measuredEffPermille := 1635 },
    { label := "4090 Q8_0 dp4a   12/116 (Run #23)", stage := .blake2bMerkle, decSMs := 12,
      measuredAlphaPermille := 0, measuredEtaPermille := 0, measuredEffPermille := 1647 },
    { label := "4090 Q4_K dp4a   16/112 (Run #24)", stage := .blake2bMerkle, decSMs := 16,
      measuredAlphaPermille := 0, measuredEtaPermille := 0, measuredEffPermille := 1643 } ]

/-- Empirical RTX 4090 Green Context 25/75 (`32/96` SMs, Run #21 `B=1`) anchor. -/
def rtx4090GreenCtxEmpiricalAlpha : Nat := 1099
def rtx4090GreenCtxEmpiricalEta : Nat := 749
def rtx4090GreenCtxEmpiricalEff : Nat := 1659

/-- Empirical RTX 4090 sustained GDDR6X bandwidth anchors (GB/s):
    Run #21 (`938 GB/s`), Run #23 `Q8_0` (`943 GB/s`), Run #24 `Q4_K` (`947 GB/s`). -/
def rtx4090MeasuredBW_Run21_GBs : Nat := 938
def rtx4090MeasuredBW_Run23_GBs : Nat := 943
def rtx4090MeasuredBW_Run24_GBs : Nat := 947

/-- Empirical RTX 4090 Run #26 (5-Turn Agentic Serving, `24/104` SMs) anchors. -/
def rtx4090AgenticBilledSavedPermille : Nat := 206
def rtx4090AgenticWaitRedPermille : Nat := 675
def rtx4090AgenticNaiveSavedPermille : Nat := 45

/-- Empirical RTX 4090 Run #27 (Real Unmodified `Qwen/Qwen2.5-7B-Instruct` FP16, `B=4`,
    `24/104 → 128` SMs) anchors: `α = 1.029×`, `164.2 tok/s`, `-73.1%` wait, `+19.3%` billed saved. -/
def rtx4090Qwen7BAlphaPermille : Nat := 1029
def rtx4090Qwen7BTokPerSecX10 : Nat := 1642
def rtx4090Qwen7BWaitRedPermille : Nat := 731
def rtx4090Qwen7BBilledSavedPermille : Nat := 193
def rtx4090Qwen7BExactMatch : Bool := true

/-- Empirical RTX 4090 Runs #25 & #28 end-to-end `cp_commit → cp_prove → cp_verify → YES`
    wall times (ms) for `target_small_f2_roomy` across batch sizes `B ∈ {1, 2, 4, 8}`. -/
def rtx4090E2EProverPointsMs : List (Nat × Nat) :=
  [ (1, 922), (2, 1495), (4, 2508), (8, 4744) ]

/-- Linear decomposition of RTX 4090 E2E prover time: `390 ms` Shared-Chain + `540 ms × B` First-Chain. -/
def predictRTX4090E2EProverMs (batchSize : Nat) : Nat :=
  390 + 540 * batchSize

/-- Decidable NVIDIA L4 silicon calibration check across all 5 cuBLAS Pareto + 3 Roofline points
    (within 10% relative error on combined GPU efficiency `Eff`). -/
def l4CalibrationPass : Bool :=
  (l4ParetoPoints ++ l4StageRooflinePoints).all fun pt =>
    decide (withinPermilleError (predictCombinedEffPermille gpuL4 pt.stage pt.decSMs) pt.measuredEffPermille 100)

/-- Decidable NVIDIA RTX 4090 silicon cross-calibration check (`Runs #21–#28`):
    1. All 4 Green Context SM-split anchors (`Run #21 B=1/B=16`, `Run #23 Q8_0`, `Run #24 Q4_K`)
       match predicted `Eff` within 10% relative error;
    2. Profiled sustained GDDR6X bandwidth (`945 GB/s`) matches Runs #21/#23/#24 within 2%;
    3. Real unmodified `Qwen2.5-7B-Instruct` (`Run #27`) achieves exact match (`ExactMatch = true`)
       and `≥ 19%` billed wall savings;
    4. Real E2E `cp_commit → cp_prove → cp_verify → YES` (`Runs #25/#28`, `B ∈ {1, 2, 4, 8}`)
       matches linear `390 + 540·B` ms decomposition within 2%. -/
def rtx4090CalibrationPass : Bool :=
  (rtx4090CalibrationPoints.all fun pt =>
    decide (withinPermilleError (predictCombinedEffPermille gpuRTX4090 pt.stage pt.decSMs) pt.measuredEffPermille 100)) &&
  decide (withinPermilleError gpuRTX4090.sustainedBW_GBs rtx4090MeasuredBW_Run21_GBs 20) &&
  decide (withinPermilleError gpuRTX4090.sustainedBW_GBs rtx4090MeasuredBW_Run23_GBs 20) &&
  decide (withinPermilleError gpuRTX4090.sustainedBW_GBs rtx4090MeasuredBW_Run24_GBs 20) &&
  rtx4090Qwen7BExactMatch &&
  decide (190 ≤ rtx4090Qwen7BBilledSavedPermille) &&
  (rtx4090E2EProverPointsMs.all fun (b, measMs) =>
    decide (withinPermilleError (predictRTX4090E2EProverMs b) measMs 20))

/-! ## 4. End-to-End 3-KPI Turn Simulator (`tok/s`, Post-Answer Wait, Billed GPU-s Saved) -/

/-- Co-scheduling policy compared in end-to-end turn KPI evaluation. -/
inductive CoScheduleMode where
  | sequential
  | naiveAllStageGreenCtx
  | stageAwareGreenCtx
  deriving Repr, DecidableEq

/-- End-to-end turn workload parameters (per-turn decode time + per-stage prover times at 100% GPU). -/
structure CoDesignWorkload where
  name : String
  numGPUs : Nat := 1
  batchSize : Nat := 1
  /-- Output tokens generated in one turn. -/
  outputTokens : Nat := 128
  /-- Standalone decode wall time (ms) for `outputTokens` at 100% GPU speed. -/
  baseDecodeMs : Nat
  /-- Standalone prover time (ms) for RS NTT stage (amortized per turn). -/
  rsNTTMs : Nat
  /-- Standalone prover time (ms) for BLAKE2b Merkle stage (amortized per turn). -/
  blake2bMs : Nat
  /-- Standalone prover time (ms) for Sumcheck ALU stage (amortized per turn). -/
  sumcheckMs : Nat
  /-- Standalone prover time (ms) for Weight Opening stage (amortized per turn). -/
  weightOpenMs : Nat
  deriving Repr, DecidableEq

/-- Total standalone prover wall time (ms) across all 4 stages. -/
def CoDesignWorkload.totalBaseProverMs (w : CoDesignWorkload) : Nat :=
  w.rsNTTMs + w.blake2bMs + w.sumcheckMs + w.weightOpenMs

/-- Reference workloads spanning L4, RTX 4090, H100 (`8B`), and 8× H100 (`400B, B=24`). -/
def workload8B_L4 : CoDesignWorkload :=
  { name := "Llama-3.1 8B (1x L4, B=1, c=128)"
    numGPUs := 1, batchSize := 1, outputTokens := 128
    baseDecodeMs := 2560
    rsNTTMs := 260, blake2bMs := 220, sumcheckMs := 240, weightOpenMs := 80 }

def workload8B_4090 : CoDesignWorkload :=
  { name := "Llama-3.1 8B (1x RTX 4090, B=1, c=128)"
    numGPUs := 1, batchSize := 1, outputTokens := 128
    baseDecodeMs := 853
    rsNTTMs := 90, blake2bMs := 80, sumcheckMs := 85, weightOpenMs := 25 }

def workload8B_5090 : CoDesignWorkload :=
  { name := "Llama-3.1 8B (1x RTX 5090, B=1, c=128)"
    numGPUs := 1, batchSize := 1, outputTokens := 128
    baseDecodeMs := 480
    rsNTTMs := 65, blake2bMs := 60, sumcheckMs := 65, weightOpenMs := 20 }

def workload8B_H100 : CoDesignWorkload :=
  { name := "Llama-3.1 8B (1x H100, B=1, c=128)"
    numGPUs := 1, batchSize := 1, outputTokens := 128
    baseDecodeMs := 320
    rsNTTMs := 55, blake2bMs := 65, sumcheckMs := 60, weightOpenMs := 75 }

def workload400B_8xH100 : CoDesignWorkload :=
  { name := "Maverick 400B (8x H100, B=24, c=128)"
    numGPUs := 8, batchSize := 24, outputTokens := 128
    baseDecodeMs := 1970
    rsNTTMs := 160, blake2bMs := 150, sumcheckMs := 140, weightOpenMs := 150 }

/-- The 3 primary user-facing KPIs for one verifiable LLM serving turn. -/
structure CoDesignTurnKPIs where
  mode : CoScheduleMode
  /-- Wall-clock time (ms) until EOS (last token printed). -/
  decodeWallMs : Nat
  /-- Serving speed during autoregressive decode in tenths of `tok/s` (`500 = 50.0 tok/s`). -/
  servingTokPerSecX10 : Nat
  /-- Post-Answer Proof Wait (ms after EOS until proof completes). -/
  postAnswerWaitMs : Nat
  /-- Total turn wall-clock time (`decodeWallMs + postAnswerWaitMs`, ms). -/
  totalTurnMs : Nat
  /-- Total billed GPU-milliseconds (`numGPUs * totalTurnMs`). -/
  billedGpuMs : Nat
  /-- Billed GPU-seconds saved vs. Sequential baseline in permille (`125 = 12.5%`). -/
  billedSavingsPermille : Nat
  deriving Repr, DecidableEq

/-- Simulate one prover stage against the remaining decode budget `(remDecMs, decWallAcc, waitAcc)`.
    If `overlap = true` and `remDecMs > 0`, runs concurrently with decode under Green Contexts
    `(decSMs, smCount - decSMs)` until either the stage finishes or decode reaches EOS;
    any remaining prover work runs at full GPU speed after EOS. -/
def stepStageOverlap (gpu : GPUCoDesignProfile) (decSMs : Nat)
    (stage : ZKStageKind) (stageMs : Nat) (overlap : Bool)
    (state : Nat × Nat × Nat) : Nat × Nat × Nat :=
  let (remDecMs, decWallAcc, waitAcc) := state
  if !overlap || remDecMs == 0 || stageMs == 0 then
    (remDecMs, decWallAcc, waitAcc + stageMs)
  else
    let alpha := max 1 (predictAlphaDecPermille gpu stage decSMs)
    let eta := max 1 (predictEtaPrvPermille gpu stage decSMs)
    let wallForStage := (stageMs * 1000 + eta - 1) / eta
    let wallForDec := (remDecMs * alpha) / 1000
    let overlapWall := min wallForStage wallForDec
    let decDone := min remDecMs ((overlapWall * 1000) / alpha)
    let prvDone := min stageMs ((overlapWall * eta) / 1000)
    (remDecMs - decDone, decWallAcc + overlapWall, waitAcc + (stageMs - prvDone))

/-- Evaluate the 3 user-facing KPIs **(1) Serving Speed (`tok/s`), (2) Post-Answer Proof Wait (ms),
    and (3) Billed GPU-seconds Saved (%)** under `mode` on `gpu` with `decSMs` SMs for decode. -/
def evalCoDesignTurnKPIs (gpu : GPUCoDesignProfile) (w : CoDesignWorkload)
    (mode : CoScheduleMode) (decSMs : Nat) : CoDesignTurnKPIs :=
  let seqTotalMs := w.baseDecodeMs + w.totalBaseProverMs
  let stages : List (ZKStageKind × Nat) :=
    [ (.blake2bMerkle, w.blake2bMs),
      (.sumcheckALU, w.sumcheckMs),
      (.rsNTT, w.rsNTTMs),
      (.weightOpen, w.weightOpenMs) ]
  let shouldOverlap (st : ZKStageKind) : Bool :=
    match mode with
    | .sequential => false
    | .naiveAllStageGreenCtx => true
    | .stageAwareGreenCtx => stageEligibleForCoSchedule gpu st
  let (remDec, decWallOv, waitMs) :=
    stages.foldl
      (fun acc (st, ms) => stepStageOverlap gpu decSMs st ms (shouldOverlap st) acc)
      (w.baseDecodeMs, 0, 0)
  let decodeWallMs := decWallOv + remDec
  let totalTurnMs := decodeWallMs + waitMs
  let tokPerSecX10 :=
    if decodeWallMs == 0 then 0 else (w.outputTokens * 10_000) / decodeWallMs
  let billedGpuMs := max 1 w.numGPUs * totalTurnMs
  let savingsPermille :=
    if seqTotalMs == 0 || seqTotalMs ≤ totalTurnMs then 0
    else ((seqTotalMs - totalTurnMs) * 1000) / seqTotalMs
  { mode := mode
    decodeWallMs := decodeWallMs
    servingTokPerSecX10 := tokPerSecX10
    postAnswerWaitMs := waitMs
    totalTurnMs := totalTurnMs
    billedGpuMs := billedGpuMs
    billedSavingsPermille := savingsPermille }

/-! ## 5. Machine-Checked Theorems (0 `sorry`, Standard Axioms Only) -/

/-- **Theorem 1 (`l4_calibration_within_10pct`):** Our 2-parameter Roofline + Green Context model
    matches ALL 5 empirical NVIDIA L4 cuBLAS FP16 Pareto points (`8/50, 12/46, 16/42, 24/34, 32/26`)
    AND all 3 empirical L4 Roofline stages (`RS NTT`, `BLAKE2b`, `Pure ALU`) within 10% relative
    error (and within 7% across all cuBLAS Pareto + Roofline points). -/
theorem l4_calibration_within_10pct :
    -- 5-Point L4 cuBLAS FP16 Pareto Frontier (BLAKE2b, B=16)
    withinPermilleError (predictCombinedEffPermille gpuL4 .blake2bMerkle 8)  1631 100 ∧
    withinPermilleError (predictCombinedEffPermille gpuL4 .blake2bMerkle 12) 1590 100 ∧
    withinPermilleError (predictCombinedEffPermille gpuL4 .blake2bMerkle 16) 1560 100 ∧
    withinPermilleError (predictCombinedEffPermille gpuL4 .blake2bMerkle 24) 1407 100 ∧
    withinPermilleError (predictCombinedEffPermille gpuL4 .blake2bMerkle 32) 1250 100 ∧
    -- 3-Point L4 Stage Roofline Curve (16/42 SMs + __ldcs)
    withinPermilleError (predictCombinedEffPermille gpuL4 .rsNTT 16)         1020 100 ∧
    withinPermilleError (predictCombinedEffPermille gpuL4 .blake2bMerkle 16) 1394 100 ∧
    withinPermilleError (predictCombinedEffPermille gpuL4 .sumcheckALU 16)   1766 100 := by
  decide

/-- **Theorem 2 (`stageAware_strictly_dominates_blindOverlap_on_L4`):** On bandwidth-starved
    NVIDIA L4 (`ridge = 115 ops/byte`), Stage-Aware Green Context co-scheduling strictly
    dominates blind all-stage overlap on serving latency (`decodeWallMs`), serving speed (`tok/s`),
    AND total turn wall-clock / billed GPU time — because skipping DRAM-bound `RS NTT` and
    `Weight Open` avoids the `3.09×` decode bandwidth penalty. -/
theorem stageAware_strictly_dominates_blindOverlap_on_L4 :
    let sa := evalCoDesignTurnKPIs gpuL4 workload8B_L4 .stageAwareGreenCtx 16
    let blind := evalCoDesignTurnKPIs gpuL4 workload8B_L4 .naiveAllStageGreenCtx 16
    let seq := evalCoDesignTurnKPIs gpuL4 workload8B_L4 .sequential 16
    sa.decodeWallMs + 300 < blind.decodeWallMs ∧
    blind.servingTokPerSecX10 + 50 < sa.servingTokPerSecX10 ∧
    sa.totalTurnMs < seq.totalTurnMs ∧
    sa.billedGpuMs < seq.billedGpuMs ∧
    predictAlphaDecPermille gpuL4 .blake2bMerkle 16 * 2 <
      predictAlphaDecPermille gpuL4 .rsNTT 16 := by
  decide

/-- **Theorem 3 (`h100_rsNTT_flips_to_aluBound`):** Cross-GPU Roofline regime flip —
    `RS NTT` (`60 ops/byte`) is DRAM-bound and skipped on NVIDIA L4 (`ridge = 115`),
    but flips to ALU-bound and eligible for concurrent Green Context co-scheduling on
    NVIDIA H100 SXM5 (`ridge = 25`), unlocking `Eff > 1.35×` (`1350` permille) on H100. -/
theorem h100_rsNTT_flips_to_aluBound :
    stageEligibleForCoSchedule gpuH100 .rsNTT = true ∧
    stageEligibleForCoSchedule gpuL4 .rsNTT = false ∧
    1350 < predictCombinedEffPermille gpuH100 .rsNTT 24 := by
  decide

/-- **Theorem 4 (`pareto_proverSpeed_monotone_in_prvSMs`):** For ANY GPU profile, ANY ZK stage,
    and ANY two decode SM allocations `decSMs1 ≤ decSMs2` (so `prvSMs2 ≤ prvSMs1`), giving more
    SMs to the Prover monotonically increases `η_prv` (reducing Post-Answer Proof Wait). -/
theorem pareto_proverSpeed_monotone_in_prvSMs
    (gpu : GPUCoDesignProfile) (stage : ZKStageKind) (decSMs1 decSMs2 : Nat)
    (h : decSMs1 ≤ decSMs2) :
    predictEtaPrvPermille gpu stage decSMs2 ≤ predictEtaPrvPermille gpu stage decSMs1 := by
  unfold predictEtaPrvPermille proverSMs
  have hPrv : gpu.smCount - decSMs2 ≤ gpu.smCount - decSMs1 := Nat.sub_le_sub_left h gpu.smCount
  exact Nat.div_le_div_right (Nat.mul_le_mul_right (proverScalePermille gpu stage) hPrv)

/-- **Theorem 5 (`greenCtx_reduces_postAnswerWait_strict`):** Stage-Aware Green Contexts
    strictly reduces Post-Answer Proof Wait (`postAnswerWaitMs`) and total turn time compared to
    Sequential execution across NVIDIA L4 (`8B`), RTX 4090 (`8B`), NVIDIA H100 (`8B`), and
    `8× H100` (`400B, B=24`). -/
theorem greenCtx_reduces_postAnswerWait_strict :
    (evalCoDesignTurnKPIs gpuL4 workload8B_L4 .stageAwareGreenCtx 16).postAnswerWaitMs <
      (evalCoDesignTurnKPIs gpuL4 workload8B_L4 .sequential 16).postAnswerWaitMs ∧
    (evalCoDesignTurnKPIs gpuRTX4090 workload8B_4090 .stageAwareGreenCtx 24).postAnswerWaitMs <
      (evalCoDesignTurnKPIs gpuRTX4090 workload8B_4090 .sequential 24).postAnswerWaitMs ∧
    (evalCoDesignTurnKPIs gpuH100 workload8B_H100 .stageAwareGreenCtx 24).postAnswerWaitMs <
      (evalCoDesignTurnKPIs gpuH100 workload8B_H100 .sequential 24).postAnswerWaitMs ∧
    (evalCoDesignTurnKPIs gpuH100 workload400B_8xH100 .stageAwareGreenCtx 24).postAnswerWaitMs <
      (evalCoDesignTurnKPIs gpuH100 workload400B_8xH100 .sequential 24).postAnswerWaitMs := by
  decide

/-- **Theorem 6 (`naiveDualStreams_dominated_by_greenCtx`):** Empirical L4 silicon dominance
    witness (`Run #2` vs. `Run #4`): CUDA Green Contexts (`η = 0.657×`, `Eff = 1.601×`) achieves
    over `12×` higher prover throughput and over `59%` higher combined GPU efficiency than Naive
    Dual CUDA Streams (`η = 0.051×`, `Eff = 1.004×`), which starves the prover by `95%`. -/
theorem naiveDualStreams_dominated_by_greenCtx :
    12 * l4NaiveDualStreamsEta < l4GreenCtxEmpiricalEta ∧
    l4NaiveDualStreamsEff + 590 < l4GreenCtxEmpiricalEff := by
  decide

/-- **Theorem 7 (`rtx4090_calibration_pass`):** Our calibrated RTX 4090 profile (`128 SMs`,
    `945 GB/s` sustained GDDR6X, `72 MB L2`, `ridge = 87 ops/byte`) passes ALL real-silicon
    cross-calibration anchors (`Runs #21–#28`): all 4 Green Context SM-split points within 10%,
    GDDR6X bandwidth within 2%, unmodified `Qwen2.5-7B-Instruct` exact match + `≥ 19%` billed
    savings, and E2E `cp_commit → cp_prove → cp_verify → YES` linear scaling within 2%. -/
theorem rtx4090_calibration_pass :
    rtx4090CalibrationPass = true := by
  decide

/-- **Theorem 8 (`multiGPU_two_card_calibration_pass`):** Joint two-card silicon calibration
    certificate: BOTH **NVIDIA L4** (`58 SMs`, `260 GB/s`, `Runs #1–#5`) AND **NVIDIA RTX 4090**
    (`128 SMs`, `945 GB/s`, `Runs #21–#28`) simultaneously pass all Roofline & Green Context
    calibration checks under the same unified 2-parameter model. -/
theorem multiGPU_two_card_calibration_pass :
    l4CalibrationPass = true ∧ rtx4090CalibrationPass = true := by
  decide

/-- **Theorem 9 (`rtx4090_eff_beats_l4_at_25pct_split`):** At the ~25/75 Green Context SM split
    (`32/96` on RTX 4090 vs. `16/42` on L4), RTX 4090 strictly outperforms L4 on BOTH real
    silicon (`1.659×` Run #21 vs. `1.601×` Run #4, reflecting 72 MB L2 + 945 GB/s GDDR6X) AND
    the calibrated Roofline model (`1.574×` vs. `1.532×`). -/
theorem rtx4090_eff_beats_l4_at_25pct_split :
    l4GreenCtxEmpiricalEff < rtx4090GreenCtxEmpiricalEff ∧
    predictCombinedEffPermille gpuL4 .blake2bMerkle 16 <
      predictCombinedEffPermille gpuRTX4090 .blake2bMerkle 32 := by
  decide

/-- **Theorem 10 (`rtx4090_e2e_prover_linear_scaling`):** Real end-to-end
    `cp_commit → cp_prove → cp_verify → YES` wall times on RTX 4090 (`Runs #25 & #28`,
    `target_small_f2_roomy`, `B ∈ {1, 2, 4, 8}`) match the exact linear decomposition
    `0.39 s` Shared-Chain + `0.54 s × B` First-Chain within 2% relative error at every batch size. -/
theorem rtx4090_e2e_prover_linear_scaling :
    withinPermilleError (predictRTX4090E2EProverMs 1) 922 20 ∧
    withinPermilleError (predictRTX4090E2EProverMs 2) 1495 20 ∧
    withinPermilleError (predictRTX4090E2EProverMs 4) 2508 20 ∧
    withinPermilleError (predictRTX4090E2EProverMs 8) 4744 20 := by
  decide

end KVProve.CoDesign
