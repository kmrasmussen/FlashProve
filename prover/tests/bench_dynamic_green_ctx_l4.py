#!/usr/bin/env python3
"""
Run #10: Dynamic Two-Phase Green Context Scheduler vs. Static Green Context on NVIDIA L4.
Fixes Run #9's work-ratio imbalance at B=4, 8, 16:
  - Phase 1 (prover active): decode runs on partitioned GreenCtx stream (ds SMs) concurrently
    with ALU prover (BLAKE2b + Goldilocks Ext3 Sumcheck on ps SMs).
  - Phase 2 (prover finishes, detected via non-blocking CUDA event query between decode steps):
    decode immediately promotes to full-GPU stream (58 SMs) via zero-CPU-stall wait_stream!
"""
import ctypes, subprocess, torch, torch.nn.functional as F

assert torch.cuda.is_available()
torch.cuda.init()
print("=== Run #10: Dynamic Two-Phase vs Static Green Context Scheduler (L4) ===")
print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

so_path = "/tmp/libfp_run9.so"  # Reuse compiled Run #9 CUDA library (already on L4!)
lib = ctypes.CDLL(so_path)
lib.create_green_streams.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
lib.launch_blake.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
lib.launch_sc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]

W_qkv  = torch.randn(6144, 4096, dtype=torch.float16, device="cuda")
W_o    = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
W_gate = torch.randn(14336, 4096, dtype=torch.float16, device="cuda")
W_up   = torch.randn(14336, 4096, dtype=torch.float16, device="cuda")
W_down = torch.randn(4096, 14336, dtype=torch.float16, device="cuda")

n_subtrees = 8192
d_bin  = torch.randint(0, 255, (n_subtrees * 1024 * 32,), dtype=torch.uint8, device="cuda")
d_bout = torch.empty((n_subtrees * 32,), dtype=torch.uint8, device="cuda")
n_pairs = 1 << 20
d_P = torch.randint(0, 255, (2 * n_pairs * 24,), dtype=torch.uint8, device="cuda")
d_Q = torch.randint(0, 255, (2 * n_pairs * 24,), dtype=torch.uint8, device="cuda")
d_sout = torch.empty((4096 * 24,), dtype=torch.uint8, device="cuda")

def decode_one_step(x, k_cache, v_cache, stream, layers=16):
    B = x.shape[0]
    with torch.cuda.stream(stream):
        h = x
        for _ in range(layers):
            rms = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)
            hn = h * rms
            qkv = F.linear(hn, W_qkv)
            q = qkv[:, :4096].view(B, 32, 1, 128)
            k = k_cache.repeat_interleave(4, dim=1)
            v = v_cache.repeat_interleave(4, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v).view(B, 4096)
            h = h + F.linear(attn, W_o)
            rms2 = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)
            hn2 = h * rms2
            ffn = F.silu(F.linear(hn2, W_gate)) * F.linear(hn2, W_up)
            h = h + F.linear(ffn, W_down)
        return h

def run_alu_prover(stream, blake_reps, sc_reps, sc_blocks):
    ptr = stream.cuda_stream
    for _ in range(blake_reps):
        lib.launch_blake(d_bin.data_ptr(), d_bout.data_ptr(), n_subtrees, ptr)
    for _ in range(sc_reps):
        lib.launch_sc(d_P.data_ptr(), d_Q.data_ptr(), d_sout.data_ptr(), n_pairs, 40, sc_blocks, ptr)

full_st = torch.cuda.Stream()
steps = 16
blake_reps, sc_reps = 30, 30

# Isolated ALU prover
run_alu_prover(full_st, 2, 2, 58 * 4); full_st.synchronize()
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
s.record(full_st); run_alu_prover(full_st, blake_reps, sc_reps, 58 * 4); e.record(full_st); e.synchronize()
t_alu_iso = s.elapsed_time(e)
print(f"Isolated ALU Prover (58 SMs): {t_alu_iso:.1f} ms")

dp, pp = ctypes.c_uint64(), ctypes.c_uint64()
ds, ps = ctypes.c_uint(), ctypes.c_uint()
assert lib.create_green_streams(16, ctypes.byref(dp), ctypes.byref(pp), ctypes.byref(ds), ctypes.byref(ps)) == 0
st_dec = torch.cuda.ExternalStream(dp.value)
st_prv = torch.cuda.ExternalStream(pp.value)
print(f"Green Context Partition: {ds.value}/{ps.value} SMs (Dynamic promotes to 58 SMs when prover finishes)")
print(f"{'B':>3} | {'SeqWall':>8} | {'StaticWall':>10} | {'StatSave':>8} | {'DynWall':>8} | {'DynSave':>8} | {'DynWait':>7} | {'SwitchStep':>10}")

for B in [1, 4, 8, 16]:
    x = torch.randn(B, 4096, dtype=torch.float16, device="cuda")
    kc = torch.randn(B, 8, 512, 128, dtype=torch.float16, device="cuda")
    vc = torch.randn(B, 8, 512, 128, dtype=torch.float16, device="cuda")
    decode_one_step(x, kc, vc, full_st); decode_one_step(x, kc, vc, st_dec)
    run_alu_prover(st_prv, 2, 2, ps.value * 4)
    torch.cuda.synchronize()

    # 1. Sequential baseline
    s.record(full_st)
    for _ in range(steps): decode_one_step(x, kc, vc, full_st)
    e.record(full_st); e.synchronize()
    t_dec_iso = s.elapsed_time(e)
    t_seq = t_dec_iso + t_alu_iso

    # 2. Static Green Context (all 16 steps on 16 SMs)
    s_p, e_p = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s_d, e_d = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s_p.record(st_prv); run_alu_prover(st_prv, blake_reps, sc_reps, ps.value * 4); e_p.record(st_prv)
    s_d.record(st_dec)
    for _ in range(steps): decode_one_step(x, kc, vc, st_dec)
    e_d.record(st_dec)
    torch.cuda.synchronize()
    t_static = max(s_d.elapsed_time(e_d), s_p.elapsed_time(e_p))
    stat_save = 100.0 * (1.0 - t_static / t_seq)

    # 3. Dynamic Two-Phase Green Context (promote to full_st as soon as prover event completes!)
    s_p2, e_p2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s_d2, e_d2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s_p2.record(st_prv); run_alu_prover(st_prv, blake_reps, sc_reps, ps.value * 4); e_p2.record(st_prv)
    s_d2.record(st_dec)
    promoted = False
    switch_step = steps
    h = x
    for step in range(steps):
        if not promoted:
            if step > 0:
                # Non-blocking check after previous step's event? Wait for step-1 on st_dec only via stream order
                # To detect prover completion promptly without stalling GPU, check e_p2.query()!
                if e_p2.query():
                    promoted = True
                    switch_step = step
                    full_st.wait_stream(st_dec)
            if not promoted:
                h = decode_one_step(h, kc, vc, st_dec)
                # Pace CPU enqueue slightly so we don't enqueue all 16 steps into st_dec before GPU runs step 1!
                if step >= 1:
                    st_dec.synchronize()
            else:
                h = decode_one_step(h, kc, vc, full_st)
        else:
            h = decode_one_step(h, kc, vc, full_st)
    if promoted:
        e_d2.record(full_st)
    else:
        e_d2.record(st_dec)
    torch.cuda.synchronize()
    t_dyn_dec = s_d2.elapsed_time(e_d2)
    t_dyn_prv = s_p2.elapsed_time(e_p2)
    t_dyn = max(t_dyn_dec, t_dyn_prv)
    dyn_wait = max(0.0, t_dyn_prv - t_dyn_dec)
    dyn_save = 100.0 * (1.0 - t_dyn / t_seq)
    print(f"{B:>3} | {t_seq:>6.1f}ms | {t_static:>8.1f}ms | {stat_save:>7.1f}% | {t_dyn:>6.1f}ms | {dyn_save:>7.1f}% | {dyn_wait:>5.1f}ms | step {switch_step:>2}/{steps}")
    del x, kc, vc
    torch.cuda.empty_cache()

print("E2E_RUN10_DONE")
