#!/usr/bin/env python3
"""
Run #6: Zero-Rewrite PyTorch (vLLM-style) + FlashProve BLAKE2b via CUDA Green Contexts
Proves that standard PyTorch nn.Linear kernels run unmodified inside a CUDA Green Context
via torch.cuda.ExternalStream(stream_ptr) alongside FlashProve's BLAKE2b prover.
"""
import ctypes, subprocess, torch

assert torch.cuda.is_available(), "CUDA not available"
torch.cuda.init()
print(f"=== Run #6: Zero-Rewrite PyTorch {torch.__version__} + FlashProve BLAKE2b Green Contexts ===")
print(f"GPU: {torch.cuda.get_device_name(0)}")

so_path = "/tmp/libfp_greenctx_py.so"
cu_src = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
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

struct GreenPair {
    CUgreenCtx g_dec, g_prv;
    CUstream st_dec, st_prv;
    unsigned int dec_sms, prv_sms;
};

extern "C" int create_green_streams(unsigned int req_dec_sm,
                                    uint64_t* out_dec_stream,
                                    uint64_t* out_prv_stream,
                                    unsigned int* out_dec_sms,
                                    unsigned int* out_prv_sms) {
    CUdevice dev;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return -1;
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
    *out_dec_stream = (uint64_t)(uintptr_t)gp->st_dec;
    *out_prv_stream = (uint64_t)(uintptr_t)gp->st_prv;
    *out_dec_sms = split_res[0].sm.smCount;
    *out_prv_sms = rem_res.sm.smCount;
    return 0;
}

extern "C" void launch_fp_blake2b(void* d_in, void* d_out, int n_subtrees, uint64_t stream_ptr) {
    k_fp_blake2b<<<n_subtrees, 128, 0, (cudaStream_t)(uintptr_t)stream_ptr>>>(
        (const Digest32*)d_in, (Digest32*)d_out, n_subtrees);
}
"""
with open("/tmp/fp_greenctx_py.cu", "w") as f:
    f.write(cu_src)
subprocess.check_call([
    "nvcc", "-O3", "-std=c++17", "-arch=sm_89", "-Xcompiler", "-fPIC", "-shared",
    "-I/workspace/FlashProve/prover", "/tmp/fp_greenctx_py.cu", "-o", so_path, "-lcuda"
])
lib = ctypes.CDLL(so_path)
lib.create_green_streams.argtypes = [
    ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)
]
lib.launch_fp_blake2b.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]

W1 = torch.randn(14336, 4096, dtype=torch.float16, device="cuda") # 117.4 MB Llama-8B FFN weight
n_subtrees = 8192
d_in = torch.randint(0, 255, (n_subtrees * 1024 * 32,), dtype=torch.uint8, device="cuda")
d_out = torch.empty((n_subtrees * 32,), dtype=torch.uint8, device="cuda")

def run_pytorch_decode(x, stream, calls=48):
    with torch.cuda.stream(stream):
        y = None
        for _ in range(calls):
            y = torch.nn.functional.linear(x, W1)
        return y

def time_pytorch(x, stream, reps=4):
    run_pytorch_decode(x, stream)
    stream.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(stream)
    for _ in range(reps):
        run_pytorch_decode(x, stream)
    e.record(stream)
    e.synchronize()
    return s.elapsed_time(e) / reps

def time_blake(stream, reps=4):
    ptr = stream.cuda_stream
    lib.launch_fp_blake2b(d_in.data_ptr(), d_out.data_ptr(), n_subtrees, ptr)
    stream.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(stream)
    for _ in range(reps):
        lib.launch_fp_blake2b(d_in.data_ptr(), d_out.data_ptr(), n_subtrees, ptr)
    e.record(stream)
    e.synchronize()
    return s.elapsed_time(e) / reps

full_stream = torch.cuda.Stream()

for req_sm in [12, 16]:
    dec_ptr, prv_ptr = ctypes.c_uint64(), ctypes.c_uint64()
    dec_sms, prv_sms = ctypes.c_uint(), ctypes.c_uint()
    rc = lib.create_green_streams(req_sm, ctypes.byref(dec_ptr), ctypes.byref(prv_ptr),
                                  ctypes.byref(dec_sms), ctypes.byref(prv_sms))
    assert rc == 0, f"create_green_streams failed: {rc}"
    st_dec = torch.cuda.ExternalStream(dec_ptr.value)
    st_prv = torch.cuda.ExternalStream(prv_ptr.value)
    print(f"--- PyTorch ExternalStream GreenCtx: Decode={dec_sms.value} SMs / Prover={prv_sms.value} SMs ---")

    for B in [1, 16]:
        x = torch.randn(B, 4096, dtype=torch.float16, device="cuda")
        dec_full = time_pytorch(x, full_stream, 4)
        prv_full = time_blake(full_stream, 4)

        for _ in range(12):
            lib.launch_fp_blake2b(d_in.data_ptr(), d_out.data_ptr(), n_subtrees, st_prv.cuda_stream)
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
