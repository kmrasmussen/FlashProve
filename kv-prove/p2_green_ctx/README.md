# Project 2 Milestone `P2-M3`: Stage-Aware Dynamic Two-Phase CUDA Green Context Scheduler

Reusable CUDA 12.4+ Green Context runtime, Roofline-guided stage scheduler, and zero-rewrite PyTorch / vLLM stream-injection hooks for co-designed verifiable LLM inference serving (`FlashProve` / `KV-Prove`).

## Silicon Validation Summary (NVIDIA L4 `sm_89`, Runs #1–#14)

- **Naive dual CUDA streams** starve the ZK prover (`0.025×–0.051×` speed) or regress total billed wall time (`-0.6%` on `Qwen2.5-3B`).
- **Stage-Aware Dynamic Two-Phase CUDA Green Contexts** (`cuDevSmResourceSplitByCount` + `cuGreenCtxCreate` + `cuGreenCtxStreamCreate` wrapped via `torch.cuda.ExternalStream`):
  - **Unmodified HuggingFace `Qwen2.5-3B-Instruct`**: `+12.9%` billed GPU wall saved, `-60.7%` post-answer proof wait, `ExactMatch=True`.
  - **Unmodified HuggingFace `Qwen2.5-7B-Instruct`**: `+12.2%` billed GPU wall saved, `-61.0%` post-answer proof wait, `α = 1.064×`, `ExactMatch=True`.

## Architecture

| File | Role |
|---|---|
| `green_ctx_runtime.cu` | C++17/CUDA Driver API shared library (`libkvprove_greenctx.so`) exposing `kvp_green_ctx_create`, `kvp_green_ctx_destroy`, `kvp_green_ctx_get_streams`, and `kvp_device_roofline_info`. |
| `Makefile` | Builds `libkvprove_greenctx.so` (`CUDA_ARCH=sm_89` by default; supports `sm_90a`, `sm_120`, etc.). |
| `scheduler.py` | `StageAwareGreenCtxScheduler`, Roofline eligibility (`should_overlap`), Dynamic Two-Phase promotion (`with scheduler.decode_step():`), KPI telemetry accounting, `CudaGreenCtxBackend`, and zero-GPU `MockGreenCtxBackend`. |
| `vllm_hook.py` | Zero-rewrite `VerifiableServingSession` (HuggingFace `AutoModelForCausalLM`) and reversible `patch_vllm_decode_stream` / `vllm_decode_hook` adapters for `vLLM` worker decode loops. |
| `test_p2_m3_scheduler.py` | Zero-GPU unit test suite covering Roofline eligibility, promotion state machine & barriers, telemetry formulas, and PyTorch/vLLM hooks. |

## Roofline Stage Eligibility (Matching `KVProve/CoDesignModel.lean`)

A prover stage is co-scheduled on `st_prv` concurrently with decode on `st_dec` iff `I_stage > R_GPU`:

| ZK Prover Stage | Intensity (`ops/B`) | L4 (`R=115`) | RTX 4090 (`R=101`) | RTX 5090 (`R=70`) | H100 (`R=25`) |
|---|---:|:---:|:---:|:---:|:---:|
| `Sumcheck ALU` | 400 | Overlap | Overlap | Overlap | Overlap |
| `BLAKE2b Merkle` | 250 | Overlap | Overlap | Overlap | Overlap |
| `RS NTT` | 60 | Defer (`full_st`) | Defer (`full_st`) | Defer (`full_st`) | **Overlap** |
| `Weight Open` | 4 | Defer (`full_st`) | Defer (`full_st`) | Defer (`full_st`) | Defer (`full_st`) |

## Build (CUDA 12.4+ Host)

```bash
make -C kv-prove/p2_green_ctx                  # sm_89 (L4 / RTX 4090)
make -C kv-prove/p2_green_ctx CUDA_ARCH=sm_90a # H100 SXM5
```

## Quick Usage

### 1. Direct Scheduler Loop

```python
from p2_green_ctx import StageAwareGreenCtxScheduler, ZKStage

with StageAwareGreenCtxScheduler(device_id=0, req_dec_sms=16) as sched:
    sched.begin_turn(prefill_stream=sched.full_stream)
    sched.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, run_blake)
    sched.submit_prover_stage("sumcheck", ZKStage.SUMCHECK_ALU, run_sumcheck)
    sched.submit_prover_stage("rs_ntt", ZKStage.RS_NTT, run_rs_ntt)

    for _ in range(max_new_tokens):
        with sched.decode_step():
            out = model(input_ids=cur, past_key_values=cache, use_cache=True)
            cur = out.logits[:, -1:, :].argmax(dim=-1)

    telemetry = sched.finish_turn()
```

### 2. Zero-Rewrite vLLM Worker Hook

```python
from p2_green_ctx import StageAwareGreenCtxScheduler, ZKStage, patch_vllm_decode_stream

with StageAwareGreenCtxScheduler(device_id=0, req_dec_sms=16) as sched:
    with patch_vllm_decode_stream(vllm_worker, sched):
        sched.begin_turn()
        sched.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, run_blake)
        sched.submit_prover_stage("rs_ntt", ZKStage.RS_NTT, run_rs_ntt)
        for req in decode_steps:
            vllm_worker.execute_model(req)
        telemetry = sched.finish_turn()
```

## Running Tests (Zero-GPU Required)

```bash
python3 kv-prove/p2_green_ctx/test_p2_m3_scheduler.py
```
