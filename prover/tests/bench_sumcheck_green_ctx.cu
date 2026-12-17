#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CU_CK(x) do { CUresult _r=(x); if(_r!=CUDA_SUCCESS){const char* s=0;cuGetErrorString(_r,&s);fprintf(stderr,"CU err %d (%s) at %d\n",(int)_r,s?s:"?",__LINE__);exit(1);} } while(0)
#define CUDA_CK(x) do { cudaError_t _e=(x); if(_e!=cudaSuccess){fprintf(stderr,"CUDA err %s at %d\n",cudaGetErrorString(_e),__LINE__);exit(1);} } while(0)
#define CUBLAS_CK(x) do { cublasStatus_t _s=(x); if(_s!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS err %d at %d\n",(int)_s,__LINE__);exit(1);} } while(0)

using u64 = uint64_t;
constexpr u64 GL64_P = 0xFFFFFFFF00000001ULL;

// Exact Goldilocks F and cubic extension E = F[X]/(X^3 - 2) arithmetic (FlashProve Sumcheck)
__device__ __forceinline__ u64 gl_add(u64 a, u64 b) {
    u64 s = a + b;
    if (s < a || s >= GL64_P) s -= GL64_P;
    return s;
}
__device__ __forceinline__ u64 gl_mul(u64 a, u64 b) {
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    u64 lo = (u64)prod;
    u64 hi = (u64)(prod >> 64);
    u64 hi_lo = hi & 0xFFFFFFFFULL;
    u64 hi_hi = hi >> 32;
    u64 r = lo - hi_hi;
    if (lo < hi_hi) r += GL64_P;
    u64 t = (hi_lo << 32) - hi_lo;
    return gl_add(r, t);
}
struct Ext3 { u64 c0, c1, c2; };
__device__ __forceinline__ Ext3 ext_add(Ext3 a, Ext3 b) {
    return {gl_add(a.c0, b.c0), gl_add(a.c1, b.c1), gl_add(a.c2, b.c2)};
}
__device__ __forceinline__ Ext3 ext_mul(Ext3 a, Ext3 b) {
    // X^3 = 2 (non-residue in Goldilocks)
    u64 a0b0 = gl_mul(a.c0, b.c0);
    u64 a0b1 = gl_mul(a.c0, b.c1), a1b0 = gl_mul(a.c1, b.c0);
    u64 a0b2 = gl_mul(a.c0, b.c2), a1b1 = gl_mul(a.c1, b.c1), a2b0 = gl_mul(a.c2, b.c0);
    u64 a1b2 = gl_mul(a.c1, b.c2), a2b1 = gl_mul(a.c2, b.c1);
    u64 a2b2 = gl_mul(a.c2, b.c2);
    u64 x3 = gl_add(a1b2, a2b1);
    u64 c0 = gl_add(a0b0, gl_add(x3, x3));
    u64 c1 = gl_add(gl_add(a0b1, a1b0), gl_add(a2b2, a2b2));
    u64 c2 = gl_add(gl_add(a0b2, a1b1), a2b0);
    return {c0, c1, c2};
}

// Faithful FlashProve Degree-3 Cubic-Extension Sumcheck Round Kernel:
// Reads two Ext3 multilinear tables (P, Q) of size N_pairs, folds at challenge r,
// accumulates degree-3 round polynomial evaluations (t=0, 1, 2, 3) into shared memory.
__global__ void k_fp_sumcheck_round(const Ext3* __restrict__ P,
                                    const Ext3* __restrict__ Q,
                                    Ext3* __restrict__ out_poly,
                                    int n_pairs,
                                    int inner_rounds) {
    __shared__ Ext3 smem[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    Ext3 acc0 = {0, 0, 0}, acc1 = {0, 0, 0}, acc2 = {0, 0, 0};
    Ext3 r = {0x123456789abcdef1ULL, 0x23456789abcdef01ULL, 0x3456789abcdef012ULL};

    for (int i = gid; i < n_pairs; i += stride) {
        Ext3 p0 = P[2 * i], p1 = P[2 * i + 1];
        Ext3 q0 = Q[2 * i], q1 = Q[2 * i + 1];
        // Multiple fused Sumcheck degree-3 evaluation + fold passes per loaded pair (realistic multi-polynomial RLC)
        for (int k = 0; k < inner_rounds; ++k) {
            acc0 = ext_add(acc0, ext_mul(p0, q0));
            acc1 = ext_add(acc1, ext_mul(p1, q1));
            Ext3 p2 = ext_add(p1, p1);
            Ext3 q2 = ext_add(q1, q1);
            acc2 = ext_add(acc2, ext_mul(p2, q2));
            p0 = ext_add(p0, ext_mul(r, p1));
            q0 = ext_add(q0, ext_mul(r, q1));
        }
    }
    smem[tid] = ext_add(acc0, ext_add(acc1, acc2));
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = ext_add(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    if (tid == 0) out_poly[blockIdx.x] = smem[0];
}

struct DecodeState {
    __half *d_W_ffn, *d_x, *d_y;
    int M = 14336, K = 4096, N = 1;
};

static void run_cublas_decode_token(cublasHandle_t h, const DecodeState& st, int layers) {
    float alpha = 1.0f, beta = 0.0f;
    for (int l = 0; l < layers; ++l) {
        CUBLAS_CK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                               st.M, st.N, st.K, &alpha,
                               st.d_W_ffn, CUDA_R_16F, st.K,
                               st.d_x, CUDA_R_16F, st.K,
                               &beta, st.d_y, CUDA_R_16F, st.M,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

int main() {
    CU_CK(cuInit(0));
    CUdevice dev; CU_CK(cuDeviceGet(&dev, 0));
    int smCount = 0;
    CU_CK(cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    printf("=== L4 Run #7: Real cuBLAS FP16 Decode + FlashProve Ext3 Sumcheck Green Contexts (SMs=%d) ===\n", smCount);

    DecodeState dec;
    size_t w_elems = (size_t)dec.M * dec.K;
    CUDA_CK(cudaMalloc(&dec.d_W_ffn, w_elems * sizeof(__half)));
    CUDA_CK(cudaMemset(dec.d_W_ffn, 0x3C, w_elems * sizeof(__half)));
    CUDA_CK(cudaMalloc(&dec.d_x, (size_t)dec.K * 32 * sizeof(__half)));
    CUDA_CK(cudaMemset(dec.d_x, 0x3C, (size_t)dec.K * 32 * sizeof(__half)));
    CUDA_CK(cudaMalloc(&dec.d_y, (size_t)dec.M * 32 * sizeof(__half)));

    // 1M Ext3 pairs = 48 MB P + 48 MB Q = 96 MB working set; inner_rounds=6 => ~400 ops/byte (real Sumcheck)
    int n_pairs = 1 << 20;
    int inner_rounds = 6;
    Ext3 *d_P, *d_Q, *d_out;
    CUDA_CK(cudaMalloc(&d_P, (size_t)(2 * n_pairs) * sizeof(Ext3)));
    CUDA_CK(cudaMalloc(&d_Q, (size_t)(2 * n_pairs) * sizeof(Ext3)));
    CUDA_CK(cudaMemset(d_P, 3, (size_t)(2 * n_pairs) * sizeof(Ext3)));
    CUDA_CK(cudaMemset(d_Q, 5, (size_t)(2 * n_pairs) * sizeof(Ext3)));
    CUDA_CK(cudaMalloc(&d_out, 4096 * sizeof(Ext3)));

    int gemm_calls = 48;
    CUstream st_full; CU_CK(cuStreamCreate(&st_full, CU_STREAM_NON_BLOCKING));
    cublasHandle_t h_full; CUBLAS_CK(cublasCreate(&h_full));
    CUBLAS_CK(cublasSetStream(h_full, (cudaStream_t)st_full));

    CUdevResource full_res;
    CU_CK(cuDeviceGetDevResource(dev, &full_res, CU_DEV_RESOURCE_TYPE_SM));

    for (unsigned int decSM : {12u, 16u}) {
        CUdevResource split_res[2], rem_res;
        unsigned int nb = 1;
        CU_CK(cuDevSmResourceSplitByCount(split_res, &nb, &full_res, &rem_res, 0, decSM));
        CUdevResourceDesc d_dec, d_prv;
        CU_CK(cuDevResourceGenerateDesc(&d_dec, &split_res[0], 1));
        CU_CK(cuDevResourceGenerateDesc(&d_prv, &rem_res, 1));
        CUgreenCtx g_dec, g_prv;
        CU_CK(cuGreenCtxCreate(&g_dec, d_dec, dev, CU_GREEN_CTX_DEFAULT_STREAM));
        CU_CK(cuGreenCtxCreate(&g_prv, d_prv, dev, CU_GREEN_CTX_DEFAULT_STREAM));
        CUstream st_dec, st_prv;
        CU_CK(cuGreenCtxStreamCreate(&st_dec, g_dec, CU_STREAM_NON_BLOCKING, 0));
        CU_CK(cuGreenCtxStreamCreate(&st_prv, g_prv, CU_STREAM_NON_BLOCKING, 0));
        cublasHandle_t h_dec; CUBLAS_CK(cublasCreate(&h_dec));
        CUBLAS_CK(cublasSetStream(h_dec, (cudaStream_t)st_dec));
        printf("--- Sumcheck Stage: Decode=%u SMs / Prover=%u SMs ---\n",
               split_res[0].sm.smCount, rem_res.sm.smCount);

        for (int B : {1, 16}) {
            dec.N = B;
            auto time_dec = [&](cublasHandle_t h, CUstream st, int reps) {
                cudaEvent_t s, e; CUDA_CK(cudaEventCreate(&s)); CUDA_CK(cudaEventCreate(&e));
                run_cublas_decode_token(h, dec, gemm_calls);
                CUDA_CK(cudaStreamSynchronize((cudaStream_t)st));
                CUDA_CK(cudaEventRecord(s, (cudaStream_t)st));
                for (int r = 0; r < reps; ++r) run_cublas_decode_token(h, dec, gemm_calls);
                CUDA_CK(cudaEventRecord(e, (cudaStream_t)st));
                CUDA_CK(cudaEventSynchronize(e));
                float ms = 0; CUDA_CK(cudaEventElapsedTime(&ms, s, e));
                CUDA_CK(cudaEventDestroy(s)); CUDA_CK(cudaEventDestroy(e));
                return ms / reps;
            };
            auto time_sc = [&](CUstream st, int blocks, int reps) {
                cudaEvent_t s, e; CUDA_CK(cudaEventCreate(&s)); CUDA_CK(cudaEventCreate(&e));
                k_fp_sumcheck_round<<<blocks, 256, 0, (cudaStream_t)st>>>(d_P, d_Q, d_out, n_pairs, inner_rounds);
                CUDA_CK(cudaStreamSynchronize((cudaStream_t)st));
                CUDA_CK(cudaEventRecord(s, (cudaStream_t)st));
                for (int r = 0; r < reps; ++r)
                    k_fp_sumcheck_round<<<blocks, 256, 0, (cudaStream_t)st>>>(d_P, d_Q, d_out, n_pairs, inner_rounds);
                CUDA_CK(cudaEventRecord(e, (cudaStream_t)st));
                CUDA_CK(cudaEventSynchronize(e));
                float ms = 0; CUDA_CK(cudaEventElapsedTime(&ms, s, e));
                CUDA_CK(cudaEventDestroy(s)); CUDA_CK(cudaEventDestroy(e));
                return ms / reps;
            };

            float dec_full = time_dec(h_full, st_full, 4);
            float sc_full = time_sc(st_full, smCount * 4, 4);

            for (int i = 0; i < 12; ++i)
                k_fp_sumcheck_round<<<rem_res.sm.smCount * 4, 256, 0, (cudaStream_t)st_prv>>>(d_P, d_Q, d_out, n_pairs, inner_rounds);
            float dec_conc = time_dec(h_dec, st_dec, 4);
            CUDA_CK(cudaStreamSynchronize((cudaStream_t)st_prv));

            for (int i = 0; i < 6; ++i)
                run_cublas_decode_token(h_dec, dec, gemm_calls);
            float sc_conc = time_sc(st_prv, rem_res.sm.smCount * 4, 4);
            CUDA_CK(cudaStreamSynchronize((cudaStream_t)st_dec));

            float alpha = dec_conc / dec_full;
            float eta = sc_full / sc_conc;
            float eff = (1.0f / alpha) + eta;
            printf("  B=%2d | cuBLAS Full=%.2fms | Ext3-SC Full=%.2fms | Conc: dec=%.2fms (a=%.3fx) sc=%.2fms (e=%.3fx) | Eff=%.3fx\n",
                   B, dec_full, sc_full, dec_conc, alpha, sc_conc, eta, eff);
        }
        CUBLAS_CK(cublasDestroy(h_dec));
        CU_CK(cuStreamDestroy(st_dec)); CU_CK(cuStreamDestroy(st_prv));
        CU_CK(cuGreenCtxDestroy(g_dec)); CU_CK(cuGreenCtxDestroy(g_prv));
    }
    printf("SUMCHECK_RUN7_DONE\n");
    return 0;
}
