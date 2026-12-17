#!/usr/bin/env python3
"""
Run #6: Zero-Rewrite PyTorch (vLLM-style) + FlashProve BLAKE2b via CUDA Green Contexts
Proves that standard PyTorch nn.Linear / SDPA kernels run unmodified inside a CUDA Green
Context via torch.cuda.ExternalStream(stream_ptr) alongside FlashProve's BLAKE2b prover.
"""
import ctypes, time, subprocess, os, sys
import torch

libcuda = ctypes.CDLL("libcuda.so.1")

CU_SUCCESS = 0
CU_DEV_RESOURCE_TYPE_SM = 1
CU_GREEN_CTX_DEFAULT_STREAM = 1
CU_STREAM_NON_BLOCKING = 1

class CUdevSmResource(ctypes.Structure):
    _fields_ = [
        ("smCount", ctypes.c_uint),
        ("smCoscheduledAlignment", ctypes.c_uint),
        ("flags", ctypes.c_uint),
    ]

class CUdevResourceUnion(ctypes.Union):
    _fields_ = [
        ("sm", CUdevSmResource),
        ("raw", ctypes.c_ubyte * 64),
    ]

class CUdevResource(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("_pad", ctypes.c_int),
        ("u", CUdevResourceUnion),
    ]

def cu_check(res, msg=""):
    if res != CU_SUCCESS:
        raise RuntimeError(f"CUDA driver error {res} at {msg}")

# Initialize CUDA via torch first, then grab CUdevice 0
assert torch.cuda.is_available(), "CUDA not available"
torch.cuda.init()
cu_check(libcuda.cuInit(0), "cuInit")
dev = ctypes.c_int(0)
cu_check(libcuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")

full_res = CUdevResource()
cu_check(libcuda.cuDeviceGetDevResource(dev, ctypes.byref(full_res), CU_DEV_RESOURCE_TYPE_SM), "GetDevResource")
total_sms = full_res.u.sm.smCount
print(f"=== Run #6: Zero-Rewrite PyTorch {torch.__version__} + FlashProve BLAKE2b Green Contexts ===")
print(f"GPU: {torch.cuda.get_device_name(0)} | Total SMs: {total_sms}")

# Compile tiny shared library for FlashProve BLAKE2b kernel callable from Python
so_path = "/tmp/libfp_blake2b.so"
cu_src = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include "common/blake2b_f.h"
struct Digest32 { uint32_t w[8]; };
__global__ void k_fp_blake2b(const Digest32* __restrict__ in, Digest32* __restrict__ out, int n_subtrees) {
    __shared__ Digest32 smem[1024];
    int tree = blockIdx.x;
    if (tree >= n_subtrees) return;
    int tid = threadIdx.x;
    const Digest32* base = in + (size_t)tree * 1024;
    for (int i = tid; i < 1024; i += blockDim.x) smem[i] = base[i];
    __syncthreads();
    for (int stride = 512; stride >= 1; stride >>= 1) {
        for (int i = tid; i < stride; i += blockDim.x) {
            uint64_t h[8] = {
                0x6a09e667f2bdc928ULL, 0xbb67ae8584caa73bULL,
                0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
                0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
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
                d.w[2*k]   = (uint32_t)(h[k] & 0xFFFFFFFFULL);
                d.w[2*k+1] = (uint32_t)(h[k] >> 32);
            }
            smem[i] = d;
        }
        __syncthreads();
    }
    if (tid == 0) out[tree] = smem[0];
}
extern "C" void launch_fp_blake2b(void* d_in, void* d_out, int n_subtrees, void* stream) {
    k_fp_blake2b<<<n_subtrees, 128, 0, (cudaStream_t)stream>>>((const Digest32*)d_in, (Digest32*)d_out, n_subtrees);
}
"""
with open("/tmp/fp_blake2b_py.cu", "w") as f:
    f.write(cu_src)
subprocess.check_call([
    "nvcc", "-O3", "-std=c++17", "-arch=sm_89", "-Xcompiler", "-fPIC", "-shared",
    "-I/workspace/FlashProve/prover", "/tmp/fp_blake2b_py.cu", "-o", so_path
])
libfp = ctypes.CDLL(so_path)
libfp.launch_fp_blake2b.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]

# Allocate real Llama-3.1 8B FP16 FFN weights & activations in PyTorch
W1 = torch.randn(14336, 4096, dtype=torch.float16, device="cuda") # 117.4 MB
n_subtrees = 8192
d_in = torch.randint(0, 255, (n_subtrees * 1024 * 32,), dtype=torch.uint8, device="cuda")
d_out = torch.empty((n_subtrees * 32,), dtype=torch.uint8, device="cuda")

def run_pytorch_decode(x, stream, calls=48):
    with torch.cuda.stream(stream):
        y = None
        for _ in range(calls):
            y = torch.nn.functional.linear(x, W1)
        return y

def time_pytorch(x, stream, reps=5):
    run_pytorch_decode(x, stream)
    stream.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(stream)
    for _ in range(reps):
        run_pytorch_decode(x, stream)
    e.record(stream)
    e.synchronize()
    return s.elapsed_time(e) / reps

def time_blake(stream, reps=5):
    ptr = stream.cuda_stream
    libfp.launch_fp_blake2b(d_in.data_ptr(), d_out.data_ptr(), n_subtrees, ptr)
    stream.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(stream)
    for _ in range(reps):
        libfp.launch_fp_blake2b(d_in.data_ptr(), d_out.data_ptr(), n_subtrees, ptr)
    e.record(stream)
    e.synchronize()
    return s.elapsed_time(e) / reps

full_stream = torch.cuda.Stream()

for dec_sm in [12, 16]:
    split_res = (CUdevResource * 2)()
    rem_res = CUdevResource()
    nb = ctypes.c_uint(1)
    cu_check(libcuda.cuDevSmResourceSplitByCount(
        split_res, ctypes.byref(nb), ctypes.byref(full_res), ctypes.byref(rem_res), 0, ctypes.c_uint(dec_sm)
    ), "Split")
    desc_dec, desc_prv = ctypes.c_void_p(), ctypes.c_void_p()
    cu_check(libcuda.cuDevResourceGenerateDesc(ctypes.byref(desc_dec), ctypes.byref(split_res[0]), 1), "GenDec")
    cu_check(libcuda.cuDevResourceGenerateDesc(ctypes.byref(desc_prv), ctypes.byref(rem_res), 1), "GenPrv")
    g_dec, g_prv = ctypes.c_void_p(), ctypes.c_void_p()
    cu_check(libcuda.cuGreenCtxCreate(ctypes.byref(g_dec), desc_dec, dev, CU_GREEN_CTX_DEFAULT_STREAM), "GDec")
    cu_check(libcuda.cuGreenCtxCreate(ctypes.byref(g_prv), desc_prv, dev, CU_GREEN_CTX_DEFAULT_STREAM), "GPrv")
    st_dec_ptr, st_prv_ptr = ctypes.c_void_p(), ctypes.c_void_p()
    cu_check(libcuda.cuGreenCtxStreamCreate(ctypes.byref(st_dec_ptr), g_dec, CU_STREAM_NON_BLOCKING, 0), "StDec")
    cu_check(libcuda.cuGreenCtxStreamCreate(ctypes.byref(st_prv_ptr), g_prv, CU_STREAM_NON_BLOCKING, 0), "StPrv")

    st_dec = torch.cuda.ExternalStream(st_dec_ptr.value)
    st_prv = torch.cuda.ExternalStream(st_prv_ptr.value)
    print(f"--- PyTorch ExternalStream GreenCtx: Decode={split_res[0].u.sm.smCount} SMs / Prover={rem_res.u.sm.smCount} SMs ---")

    for B in [1, 16]:
        x = torch.randn(B, 4096, dtype=torch.float16, device="cuda")
        dec_full = time_pytorch(x, full_stream, 4)
        prv_full = time_blake(full_stream, 4)

        # Concurrent: background prover while timing PyTorch nn.Linear
        for _ in range(12):
            libfp.launch_fp_blake2b(d_in.data_ptr(), d_out.data_ptr(), n_subtrees, st_prv.cuda_stream)
        dec_conc = time_pytorch(x, st_dec, 4)
        st_prv.synchronize()

        for _ in range(5):
            run_pytorch_decode(x, st_dec)
        prv_conc = time_blake(st_prv, 4)
        st_dec.synchronize()

        alpha = dec_conc / dec_full
        eta = prv_full / prv_conc
        eff = (1.0 / alpha) + eta
        print(f"  B={B:2d} | PyTorch Full={dec_full:.2f}ms | BLAKE2b Full={prv_full:.2f}ms | GreenCtx: dec={dec_conc:.2f}ms (a={alpha:.3f}x), prv={prv_conc:.2f}ms (e={eta:.3f}x) | Eff={eff:.3f}x")
print("PYTORCH_GREEN_CTX_RUN6_DONE")
