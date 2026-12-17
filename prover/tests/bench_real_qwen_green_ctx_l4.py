#!/usr/bin/env python3
"""
Run #13: REAL Open-Weights HuggingFace LLM (Qwen/Qwen2.5-3B-Instruct, 3B params, 36 layers, FP16)
generating real text + <tool_call> output via unmodified AutoModelForCausalLM + KV Cache,
co-scheduled with FlashProve BLAKE2b + Goldilocks Ext3 Sumcheck + RS-NTT via zero-rewrite
Dynamic Two-Phase CUDA Green Contexts on NVIDIA L4 (sm_89).

Verifies:
  1. 100% bit-for-bit identical token generation between Isolated and GreenCtx concurrent runs.
  2. Real end-to-end serving tok/s, Post-Answer Proof Wait, and Billed GPU-s Saved on real weights.
"""
import ctypes, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

assert torch.cuda.is_available()
torch.cuda.init()
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
print(f"=== Run #13: Real {MODEL_ID} (FP16) + Dynamic Two-Phase GreenCtx (L4) ===")
print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

# Reuse compiled Run #12 library (contains create_green_streams, launch_blake, launch_sc, launch_ntt)
so_path = "/tmp/libfp_run12.so"
lib = ctypes.CDLL(so_path)
lib.create_green_streams.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
lib.launch_blake.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
lib.launch_sc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
lib.launch_ntt.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]

t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to("cuda").eval()
print(f"Loaded {MODEL_ID} in {time.time()-t0:.1f}s | VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# Real agentic tool-calling prompt
prompt = (
    "<|im_start|>system\nYou are a helpful financial assistant. When you need to compute an amount, "
    "emit a tool call wrapped in <tool_call>{\"name\": \"calculator\", \"expr\": \"...\"}</tool_call>.<|im_end|>\n"
    "<|im_start|>user\nCompute 15% of 48000 USD using the calculator tool and explain briefly.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
B = 4  # Batch of 4 concurrent agentic requests
input_ids = inputs["input_ids"].repeat(B, 1)

# Prover buffers
n_subtrees = 8192
d_bin  = torch.randint(0, 255, (n_subtrees * 1024 * 32,), dtype=torch.uint8, device="cuda")
d_bout = torch.empty((n_subtrees * 32,), dtype=torch.uint8, device="cuda")
n_pairs = 1 << 20
d_P = torch.randint(0, 255, (2 * n_pairs * 24,), dtype=torch.uint8, device="cuda")
d_Q = torch.randint(0, 255, (2 * n_pairs * 24,), dtype=torch.uint8, device="cuda")
d_sout = torch.empty((4096 * 24,), dtype=torch.uint8, device="cuda")
ntt_elems = 1 << 23
d_ntt = torch.randint(0, 255, (ntt_elems * 8,), dtype=torch.uint8, device="cuda")

def run_alu_stage(stream, blake_reps, sc_reps, sc_blocks):
    ptr = stream.cuda_stream
    for _ in range(blake_reps):
        lib.launch_blake(d_bin.data_ptr(), d_bout.data_ptr(), n_subtrees, ptr)
    for _ in range(sc_reps):
        lib.launch_sc(d_P.data_ptr(), d_Q.data_ptr(), d_sout.data_ptr(), n_pairs, 40, sc_blocks, ptr)

def run_ntt_stage(stream, ntt_stages):
    lib.launch_ntt(d_ntt.data_ptr(), ntt_elems, ntt_stages, stream.cuda_stream)

full_st = torch.cuda.Stream()
naive_st = torch.cuda.Stream()
max_new_tokens = 32
blake_reps, sc_reps, ntt_stages = 40, 40, 320  # Realistic ~58% ALU / ~42% DRAM FlashProve ratio

@torch.inference_mode()
def run_prefill(stream):
    with torch.cuda.stream(stream):
        cache = DynamicCache()
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    stream.synchronize()
    return next_tok, cache

@torch.inference_mode()
def decode_steps_isolated(next_tok, cache, stream, n_steps):
    gen = [next_tok[0].item()]
    cur = next_tok
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(stream)
    with torch.cuda.stream(stream):
        for _ in range(n_steps - 1):
            out = model(input_ids=cur, past_key_values=cache, use_cache=True)
            cur = out.logits[:, -1:, :].argmax(dim=-1)
            gen.append(cur[0].item())
    e.record(stream); e.synchronize()
    return gen, s.elapsed_time(e)

# Warmup
nt, ca = run_prefill(full_st)
_, _ = decode_steps_isolated(nt, ca, full_st, 4)
run_alu_stage(full_st, 2, 2, 58 * 4); run_ntt_stage(full_st, 2)
torch.cuda.synchronize()

# Isolated prover stage timings
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
s.record(full_st); run_alu_stage(full_st, blake_reps, sc_reps, 58 * 4); e.record(full_st); e.synchronize()
t_alu_iso = s.elapsed_time(e)
s.record(full_st); run_ntt_stage(full_st, ntt_stages); e.record(full_st); e.synchronize()
t_ntt_iso = s.elapsed_time(e)
print(f"Isolated Prover (58 SMs): ALU = {t_alu_iso:.1f} ms ({100*t_alu_iso/(t_alu_iso+t_ntt_iso):.1f}%) | DRAM RS-NTT = {t_ntt_iso:.1f} ms ({100*t_ntt_iso/(t_alu_iso+t_ntt_iso):.1f}%) | Total = {t_alu_iso+t_ntt_iso:.1f} ms")

# [A] Sequential Baseline
nt, ca = run_prefill(full_st)
gen_iso, t_dec_iso = decode_steps_isolated(nt, ca, full_st, max_new_tokens)
t_seq_wall = t_dec_iso + t_alu_iso + t_ntt_iso
t_seq_wait = t_alu_iso + t_ntt_iso
text_iso = tokenizer.decode(gen_iso, skip_special_tokens=False)
print(f"\nGenerated sample (B={B}, 32 tokens): {text_iso!r}")
print(f"[A] SEQUENTIAL (58 SMs, B={B}):        Decode = {t_dec_iso:.1f} ms ({B*max_new_tokens*1000/t_dec_iso:.1f} tok/s) | Wait = {t_seq_wait:.1f} ms | Billed Wall = {t_seq_wall:.1f} ms")

# [B] Naive Dual-Stream
nt, ca = run_prefill(full_st)
s0, e_dec, e_end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
s0.record(naive_st)
run_alu_stage(naive_st, blake_reps, sc_reps, 58 * 4)
cur = nt; gen_naive = [cur[0].item()]
with torch.inference_mode():
    with torch.cuda.stream(full_st):
        for _ in range(max_new_tokens - 1):
            out = model(input_ids=cur, past_key_values=ca, use_cache=True)
            cur = out.logits[:, -1:, :].argmax(dim=-1)
            gen_naive.append(cur[0].item())
e_dec.record(full_st)
full_st.wait_stream(naive_st)
run_ntt_stage(full_st, ntt_stages)
e_end.record(full_st); torch.cuda.synchronize()
t_nd_dec = s0.elapsed_time(e_dec)
t_nd_wall = s0.elapsed_time(e_end)
t_nd_wait = max(0.0, t_nd_wall - t_nd_dec)
print(f"[B] NAIVE DUAL-STREAM (B={B}):         Decode = {t_nd_dec:.1f} ms ({B*max_new_tokens*1000/t_nd_dec:.1f} tok/s) | Wait = {t_nd_wait:.1f} ms | Billed Wall = {t_nd_wall:.1f} ms | Saved = {100*(1-t_nd_wall/t_seq_wall):+.1f}% | ExactMatch={gen_naive==gen_iso}")

# [C] Dynamic Two-Phase Green Contexts (16/42 and 24/34 SMs)
for req_sm in [16, 24]:
    dp, pp = ctypes.c_uint64(), ctypes.c_uint64()
    ds, ps = ctypes.c_uint(), ctypes.c_uint()
    assert lib.create_green_streams(req_sm, ctypes.byref(dp), ctypes.byref(pp), ctypes.byref(ds), ctypes.byref(ps)) == 0
    st_dec = torch.cuda.ExternalStream(dp.value)
    st_prv = torch.cuda.ExternalStream(pp.value)

    nt, ca = run_prefill(full_st)
    st_dec.wait_stream(full_st)
    s0, e_dec, e_alu, e_end = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    s0.record(st_prv)
    run_alu_stage(st_prv, blake_reps, sc_reps, ps.value * 4)
    e_alu.record(st_prv)

    cur = nt; gen_gc = [cur[0].item()]
    promoted = False; sw = max_new_tokens
    with torch.inference_mode():
        for step in range(max_new_tokens - 1):
            if not promoted and step > 0 and e_alu.query():
                promoted = True; sw = step
                full_st.wait_stream(st_dec)
            active_st = full_st if promoted else st_dec
            with torch.cuda.stream(active_st):
                out = model(input_ids=cur, past_key_values=ca, use_cache=True)
                cur = out.logits[:, -1:, :].argmax(dim=-1)
                gen_gc.append(cur[0].item())
    if promoted:
        e_dec.record(full_st)
    else:
        e_dec.record(st_dec)
        full_st.wait_stream(st_dec)
    full_st.wait_stream(st_prv)
    run_ntt_stage(full_st, ntt_stages)
    e_end.record(full_st); torch.cuda.synchronize()
    t_gc_dec = s0.elapsed_time(e_dec)
    t_gc_wall = s0.elapsed_time(e_end)
    t_gc_wait = max(0.0, t_gc_wall - t_gc_dec)
    wait_red = 100.0 * (1.0 - t_gc_wait / t_seq_wait)
    wall_save = 100.0 * (1.0 - t_gc_wall / t_seq_wall)
    print(f"[C] DYN GREENCTX ({ds.value}/{ps.value} SM, B={B}):     Decode = {t_gc_dec:.1f} ms ({B*max_new_tokens*1000/t_gc_dec:.1f} tok/s, a={t_gc_dec/t_dec_iso:.3f}x) | Wait = {t_gc_wait:.1f} ms (-{wait_red:.1f}%) | Billed Wall = {t_gc_wall:.1f} ms | Saved = {wall_save:+.1f}% | Switch={sw}/{max_new_tokens} | ExactMatch={gen_gc==gen_iso}")

print("REAL_QWEN3B_RUN13_DONE")
