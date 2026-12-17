#!/usr/bin/env python3
"""
Run #12: Full 5-Turn Agentic Verifiable Serving Benchmark (Project 2 End-to-End on NVIDIA L4).
Mirrors Milestone 5.5's 5-turn agentic trace (growing KV cache across turns: 256 -> 384 -> 512 -> 640 -> 768)
with ALL THREE real FlashProve prover stages:
  1. BLAKE2b Merkle hashing (ALU-bound -> overlaps decode on GreenCtx)
  2. Goldilocks Ext3 Sumcheck (ALU-bound -> overlaps decode on GreenCtx)
  3. Reed-Solomon NTT (DRAM-bound on L4 -> Stage-Aware scheduler runs on full 58 SMs after decode!)

Compares:
  (A) Sequential Baseline (58 SMs: Decode -> ALU Prover -> RS NTT)
  (B) Naive Dual-Stream (2 default streams: Decode + ALU Prover contend without SM partitioning)
  (C) Stage-Aware Dynamic Two-Phase Green Context (24/34 SMs & 16/42 SMs: Decode + ALU Prover
      concurrent, auto-promote decode to 58 SMs when ALU finishes, then RS NTT at full 58-SM BW).
"""
import ctypes, subprocess, torch, torch.nn.functional as F

assert torch.cuda.is_available()
torch.cuda.init()
print("=== Run #12: 5-Turn Agentic Verifiable Serving (All 3 Prover Stages: BLAKE2b + Ext3-SC + RS-NTT) ===")
print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

so_path = "/tmp/libfp_run12.so"
cu_src = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "common/blake2b_f.h"

using u64 = uint64_t;
constexpr u64 GL64_P = 0xFFFFFFFF00000001ULL;
struct Digest32 { uint32_t w[8]; };
struct Ext3 { u64 c0, c1, c2; };

__device__ __forceinline__ u64 gl_add(u64 a, u64 b) {
    u64 s = a + b; if (s < a || s >= GL64_P) s -= GL64_P; return s;
}
__device__ __forceinline__ u64 gl_sub(u64 a, u64 b) {
    return (a >= b) ? (a - b) : (GL64_P - (b - a));
}
__device__ __forceinline__ u64 gl_mul(u64 a, u64 b) {
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    u64 lo = (u64)prod, hi = (u64)(prod >> 64);
    u64 hi_lo = hi & 0xFFFFFFFFULL, hi_hi = hi >> 32;
    u64 r = gl_sub(lo, hi_hi);
    return gl_add(r, (hi_lo << 32) - hi_lo);
}
__device__ __forceinline__ Ext3 ext_add(Ext3 a, Ext3 b) {
    return {gl_add(a.c0, b.c0), gl_add(a.c1, b.c1), gl_add(a.c2, b.c2)};
}
__device__ __forceinline__ Ext3 ext_mul(Ext3 a, Ext3 b) {
    u64 a0b0=gl_mul(a.c0,b.c0), a0b1=gl_mul(a.c0,b.c1), a1b0=gl_mul(a.c1,b.c0);
    u64 a0b2=gl_mul(a.c0,b.c2), a1b1=gl_mul(a.c1,b.c1), a2b0=gl_mul(a.c2,b.c0);
    u64 a1b2=gl_mul(a.c1,b.c2), a2b1=gl_mul(a.c2,b.c1), a2b2=gl_mul(a.c2,b.c2);
    u64 x3=gl_add(a1b2,a2b1);
    return {gl_add(a0b0,gl_add(x3,x3)), gl_add(gl_add(a0b1,a1b0),gl_add(a2b2,a2b2)), gl_add(gl_add(a0b2,a1b1),a2b0)};
}

__global__ void k_fp_blake2b(const Digest32* __restrict__ in, Digest32* __restrict__ out, int n_subtrees) {
    __shared__ Digest32 smem[1024];
    int tree = blockIdx.x; if (tree >= n_subtrees) return;
    int tid = threadIdx.x;
    const Digest32* base = in + (size_t)tree * 1024;
    for (int i = tid; i < 1024; i += blockDim.x) smem[i] = base[i];
    __syncthreads();
    for (int stride = 512; stride >= 1; stride >>= 1) {
        for (int i = tid; i < stride; i += blockDim.x) {
            uint64_t h[8] = {
                0x6a09e667f2bdc928ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
            };
            uint64_t m[16] = {};
            const Digest32 &L = smem[2*i], &R = smem[2*i+1];
            for (int k = 0; k < 4; ++k) {
                m[k]   = ((uint64_t)L.w[2*k+1] << 32) | L.w[2*k];
                m[k+4] = ((uint64_t)R.w[2*k+1] << 32) | R.w[2*k];
            }
            f2b::F(h, m, 64, 0, true);
            Digest32 d;
            for (int k = 0; k < 4; ++k) {
                d.w[2*k] = (uint32_t)(h[k] & 0xFFFFFFFFULL); d.w[2*k+1] = (uint32_t)(h[k] >> 32);
            }
            smem[i] = d;
        }
        __syncthreads();
    }
    if (tid == 0) out[tree] = smem[0];
}

__global__ void k_fp_sumcheck(const Ext3* __restrict__ P, const Ext3* __restrict__ Q,
                              Ext3* __restrict__ out_poly, int n_pairs, int inner_rounds) {
    __shared__ Ext3 smem[256];
    int tid = threadIdx.x, gid = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    Ext3 acc = {0, 0, 0}, r = {0x123456789abcdef1ULL, 0x23456789abcdef01ULL, 0x3456789abcdef012ULL};
    for (int i = gid; i < n_pairs; i += stride) {
        Ext3 p0 = P[2*i], p1 = P[2*i+1], q0 = Q[2*i], q1 = Q[2*i+1];
        for (int k = 0; k < inner_rounds; ++k) {
            acc = ext_add(acc, ext_mul(p0, q0));
            acc = ext_add(acc, ext_mul(p1, q1));
            p0 = ext_add(p0, ext_mul(r, p1));
            q0 = ext_add(q0, ext_mul(r, q1));
        }
    }
    smem[tid] = acc; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) smem[tid] = ext_add(smem[tid], smem[tid+s]); __syncthreads(); }
    if (tid == 0) out_poly[blockIdx.x] = smem[0];
}

// Reed-Solomon radix-2 NTT butterfly pass over Goldilocks F_p (DRAM-bound stage on L4)
__global__ void k_fp_rs_ntt_stage(u64* __restrict__ data, int n_half, int m_half, u64 w_step) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_half) return;
    int group = gid / m_half;
    int pos   = gid % m_half;
    int i0 = group * (2 * m_half) + pos;
    int i1 = i0 + m_half;
    u64 u = data[i0], v = gl_mul(data[i1], w_step + (u64)pos);
    data[i0] = gl_add(u, v);
    data[i1] = gl_sub(u, v);
}

struct GreenPair { CUgreenCtx g_dec, g_prv; CUstream st_dec, st_prv; };
extern "C" int create_green_streams(unsigned int req_dec_sm, uint64_t* out_dec, uint64_t* out_prv,
                                    unsigned int* dec_sms, unsigned int* prv_sms) {
    CUdevice dev; if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return -1;
    CUdevResource full_res, split_res[2], rem_res;
    if (cuDeviceGetDevResource(dev, &full_res, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) return -2;
    unsigned int nb = 1;
    if (cuDevSmResourceSplitByCount(split_res, &nb, &full_res, &rem_res, 0, req_dec_sm) != CUDA_SUCCESS) return -3;
    CUdevResourceDesc d_dec, d_prv;
    if (cuDevResourceGenerateDesc(&d_dec, &split_res[0], 1) != CUDA_SUCCESS) return -4;
    if (cuDevResourceGenerateDesc(&d_prv, &rem_res, 1) != CUDA_SUCCESS) return -5;
    auto* gp = new GreenPair();
    if (cuGreenCtxCreate(&gp->g_dec, d_dec, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return -6;
    if (cuGreenCtxCreate(&gp->g_prv, d_prv, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return -7;
    if (cuGreenCtxStreamCreate(&gp->st_dec, gp->g_dec, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) return -8;
    if (cuGreenCtxStreamCreate(&gp->st_prv, gp->g_prv, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) return -9;
    *out_dec = (uint64_t)(uintptr_t)gp->st_dec; *out_prv = (uint64_t)(uintptr_t)gp->st_prv;
    *dec_sms = split_res[0].sm.smCount; *prv_sms = rem_res.sm.smCount;
    return 0;
}
extern "C" void launch_blake(void* in, void* out, int n, uint64_t st) {
    k_fp_blake2b<<<n, 128, 0, (cudaStream_t)(uintptr_t)st>>>((const Digest32*)in, (Digest32*)out, n);
}
extern "C" void launch_sc(void* P, void* Q, void* out, int n, int rounds, int blocks, uint64_t st) {
    k_fp_sumcheck<<<blocks, 256, 0, (cudaStream_t)(uintptr_t)st>>>((const Ext3*)P, (const Ext3*)Q, (Ext3*)out, n, rounds);
}
extern "C" void launch_ntt(void* data, int n_elems, int stages, uint64_t st) {
    int n_half = n_elems / 2;
    int blocks = (n_half + 255) / 256;
    for (int s = 0; s < stages; ++s) {
        int m_half = 1 << (s % 16);
        k_fp_rs_ntt_stage<<<blocks, 256, 0, (cudaStream_t)(uintptr_t)st>>>((u64*)data, n_half, m_half, 0x12345ULL + s);
    }
}
"""
with open("/tmp/fp_run12.cu", "w") as f:
    f.write(cu_src)
subprocess.check_call([
    "nvcc", "-O3", "-std=c++17", "-arch=sm_89", "-Xcompiler", "-fPIC", "-shared",
    "-I/workspace/FlashProve/prover", "/tmp/fp_run12.cu", "-o", so_path, "-lcuda"
])
lib = ctypes.CDLL(so_path)
lib.create_green_streams.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
lib.launch_blake.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
lib.launch_sc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
lib.launch_ntt.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]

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
ntt_elems = 1 << 23  # 64 MB Goldilocks array
d_ntt = torch.randint(0, 255, (ntt_elems * 8,), dtype=torch.uint8, device="cuda")

def decode_one_step(x, kc, vc, stream, layers=16):
    B = x.shape[0]
    with torch.cuda.stream(stream):
        h = x
        for _ in range(layers):
            rms = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)
            hn = h * rms
            qkv = F.linear(hn, W_qkv)
            q = qkv[:, :4096].view(B, 32, 1, 128)
            k = kc.repeat_interleave(4, dim=1)
            v = vc.repeat_interleave(4, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v).view(B, 4096)
            h = h + F.linear(attn, W_o)
            rms2 = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)
            hn2 = h * rms2
            ffn = F.silu(F.linear(hn2, W_gate)) * F.linear(hn2, W_up)
            h = h + F.linear(ffn, W_down)
        return h

def run_alu_stage(stream, blake_reps, sc_reps, sc_blocks):
    ptr = stream.cuda_stream
    for _ in range(blake_reps):
        lib.launch_blake(d_bin.data_ptr(), d_bout.data_ptr(), n_subtrees, ptr)
    for _ in range(sc_reps):
        lib.launch_sc(d_P.data_ptr(), d_Q.data_ptr(), d_sout.data_ptr(), n_pairs, 40, sc_blocks, ptr)

def run_ntt_stage(stream, ntt_stages):
    lib.launch_ntt(d_ntt.data_ptr(), ntt_elems, ntt_stages, stream.cuda_stream)

full_st = torch.cuda.Stream()
naive_prv_st = torch.cuda.Stream()

# Proportional to FlashProve real breakdown: ~57% ALU (BLAKE2b + Sumcheck), ~43% DRAM (RS NTT)
blake_reps, sc_reps, ntt_stages = 35, 35, 22
turn_kv_lens = [256, 384, 512, 640, 768]
steps_per_turn = 16
B = 4  # Realistic multi-tenant micro-batch on L4

# Warmup
x0 = torch.randn(B, 4096, dtype=torch.float16, device="cuda")
kc0 = torch.randn(B, 8, 256, 128, dtype=torch.float16, device="cuda")
vc0 = torch.randn(B, 8, 256, 128, dtype=torch.float16, device="cuda")
decode_one_step(x0, kc0, vc0, full_st)
run_alu_stage(full_st, 2, 2, 58 * 4)
run_ntt_stage(full_st, 2)
torch.cuda.synchronize()

# Measure isolated prover stage breakdown (58 SMs)
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
s.record(full_st); run_alu_stage(full_st, blake_reps, sc_reps, 58 * 4); e.record(full_st); e.synchronize()
t_alu_iso = s.elapsed_time(e)
s.record(full_st); run_ntt_stage(full_st, ntt_stages); e.record(full_st); e.synchronize()
t_ntt_iso = s.elapsed_time(e)
print(f"Per-Turn Prover Breakdown (58 SMs): ALU (BLAKE2b+Ext3-SC) = {t_alu_iso:.1f} ms ({100*t_alu_iso/(t_alu_iso+t_ntt_iso):.1f}%) | DRAM (RS-NTT) = {t_ntt_iso:.1f} ms ({100*t_ntt_iso/(t_alu_iso+t_ntt_iso):.1f}%) | Total Proof = {t_alu_iso+t_ntt_iso:.1f} ms\n")

# Create 24/34 and 16/42 Green Contexts
configs = []
for req_sm in [16, 24]:
    dp, pp = ctypes.c_uint64(), ctypes.c_uint64()
    ds, ps = ctypes.c_uint(), ctypes.c_uint()
    assert lib.create_green_streams(req_sm, ctypes.byref(dp), ctypes.byref(pp), ctypes.byref(ds), ctypes.byref(ps)) == 0
    configs.append((ds.value, ps.value, torch.cuda.ExternalStream(dp.value), torch.cuda.ExternalStream(pp.value)))

# 1. Sequential 5-Turn Session
seq_dec_tot, seq_wait_tot, seq_wall_tot = 0.0, 0.0, 0.0
for t, kv_len in enumerate(turn_kv_lens):
    kc = torch.randn(B, 8, kv_len, 128, dtype=torch.float16, device="cuda")
    vc = torch.randn(B, 8, kv_len, 128, dtype=torch.float16, device="cuda")
    s0, e_dec, e_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record(full_st)
    h = x0
    for _ in range(steps_per_turn): h = decode_one_step(h, kc, vc, full_st)
    e_dec.record(full_st)
    run_alu_stage(full_st, blake_reps, sc_reps, 58 * 4)
    run_ntt_stage(full_st, ntt_stages)
    e_end.record(full_st)
    torch.cuda.synchronize()
    td = s0.elapsed_time(e_dec)
    tw = e_dec.elapsed_time(e_end)
    seq_dec_tot += td; seq_wait_tot += tw; seq_wall_tot += (td + tw)
    del kc, vc
print(f"[A] SEQUENTIAL (58 SMs, 5 turns, B={B}): Decode = {seq_dec_tot:.1f} ms ({5*B*steps_per_turn*1000/seq_dec_tot:.1f} tok/s) | Post-Answer Wait = {seq_wait_tot:.1f} ms ({seq_wait_tot/5:.1f} ms/turn) | Total Billed Wall = {seq_wall_tot:.1f} ms")

# 2. Naive Dual-Stream (2 default streams)
nd_dec_tot, nd_wait_tot, nd_wall_tot = 0.0, 0.0, 0.0
for t, kv_len in enumerate(turn_kv_lens):
    kc = torch.randn(B, 8, kv_len, 128, dtype=torch.float16, device="cuda")
    vc = torch.randn(B, 8, kv_len, 128, dtype=torch.float16, device="cuda")
    s0, e_dec, e_alu, e_end = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    s0.record(naive_prv_st)
    run_alu_stage(naive_prv_st, blake_reps, sc_reps, 58 * 4)
    e_alu.record(naive_prv_st)
    h = x0
    for _ in range(steps_per_turn): h = decode_one_step(h, kc, vc, full_st)
    e_dec.record(full_st)
    full_st.wait_stream(naive_prv_st)
    run_ntt_stage(full_st, ntt_stages)
    e_end.record(full_st)
    torch.cuda.synchronize()
    td = s0.elapsed_time(e_dec)
    ttot = s0.elapsed_time(e_end)
    nd_dec_tot += td; nd_wait_tot += max(0.0, ttot - td); nd_wall_tot += ttot
    del kc, vc
print(f"[B] NAIVE DUAL-STREAM (5 turns, B={B}):  Decode = {nd_dec_tot:.1f} ms ({5*B*steps_per_turn*1000/nd_dec_tot:.1f} tok/s) | Post-Answer Wait = {nd_wait_tot:.1f} ms ({nd_wait_tot/5:.1f} ms/turn) | Total Billed Wall = {nd_wall_tot:.1f} ms | Saved = {100*(1-nd_wall_tot/seq_wall_tot):+.1f}%")

# 3. Stage-Aware Dynamic Two-Phase Green Context
for ds, ps, st_dec, st_prv in configs:
    gc_dec_tot, gc_wait_tot, gc_wall_tot = 0.0, 0.0, 0.0
    switches = []
    for t, kv_len in enumerate(turn_kv_lens):
        kc = torch.randn(B, 8, kv_len, 128, dtype=torch.float16, device="cuda")
        vc = torch.randn(B, 8, kv_len, 128, dtype=torch.float16, device="cuda")
        s0, e_dec, e_alu, e_end = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        s0.record(st_prv)
        run_alu_stage(st_prv, blake_reps, sc_reps, ps * 4)
        e_alu.record(st_prv)
        promoted = False
        sw = steps_per_turn
        h = x0
        for step in range(steps_per_turn):
            if not promoted and step > 0 and e_alu.query():
                promoted = True; sw = step
                full_st.wait_stream(st_dec)
            if not promoted:
                h = decode_one_step(h, kc, vc, st_dec)
                if step >= 1: st_dec.synchronize()
            else:
                h = decode_one_step(h, kc, vc, full_st)
        switches.append(sw)
        if promoted:
            e_dec.record(full_st)
        else:
            e_dec.record(st_dec)
            full_st.wait_stream(st_dec)
        full_st.wait_stream(st_prv)
        run_ntt_stage(full_st, ntt_stages)
        e_end.record(full_st)
        torch.cuda.synchronize()
        td = s0.elapsed_time(e_dec)
        ttot = s0.elapsed_time(e_end)
        gc_dec_tot += td; gc_wait_tot += max(0.0, ttot - td); gc_wall_tot += ttot
        del kc, vc
    wait_red = 100.0 * (1.0 - gc_wait_tot / seq_wait_tot)
    wall_save = 100.0 * (1.0 - gc_wall_tot / seq_wall_tot)
    print(f"[C] STAGE-AWARE DYN GREENCTX ({ds}/{ps} SM): Decode = {gc_dec_tot:.1f} ms ({5*B*steps_per_turn*1000/gc_dec_tot:.1f} tok/s, a={gc_dec_tot/seq_dec_tot:.3f}x) | Post-Answer Wait = {gc_wait_tot:.1f} ms ({gc_wait_tot/5:.1f} ms/turn, -{wait_red:.1f}%!) | Billed Wall = {gc_wall_tot:.1f} ms | Saved = {wall_save:+.1f}% | Switches={switches}")

print("E2E_5TURN_RUN12_DONE")
