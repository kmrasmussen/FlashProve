#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include "common/blake2b_f.h"

#define CU_CK(x) do { CUresult _r=(x); if(_r!=CUDA_SUCCESS){const char* s=0;cuGetErrorString(_r,&s);fprintf(stderr,"CU err %d (%s) at %d\n",(int)_r,s?s:"?",__LINE__);exit(1);} } while(0)
#define CUDA_CK(x) do { cudaError_t _e=(x); if(_e!=cudaSuccess){fprintf(stderr,"CUDA err %s at %d\n",cudaGetErrorString(_e),__LINE__);exit(1);} } while(0)
#define CUBLAS_CK(x) do { cublasStatus_t _s=(x); if(_s!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS err %d at %d\n",(int)_s,__LINE__);exit(1);} } while(0)

// Real FlashProve BLAKE2b Merkle subtree kernel (exact f2b::F compression, 32 KB SMEM/block)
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
    printf("=== L4 Real cuBLAS FP16 Decode + Real FlashProve BLAKE2b Green Contexts (SMs=%d) ===\n", smCount);

    DecodeState dec;
    size_t w_elems = (size_t)dec.M * dec.K; // 117.44 MB FP16 weight slab
    CUDA_CK(cudaMalloc(&dec.d_W_ffn, w_elems * sizeof(__half)));
    CUDA_CK(cudaMemset(dec.d_W_ffn, 0x3C, w_elems * sizeof(__half)));
    CUDA_CK(cudaMalloc(&dec.d_x, (size_t)dec.K * 32 * sizeof(__half)));
    CUDA_CK(cudaMemset(dec.d_x, 0x3C, (size_t)dec.K * 32 * sizeof(__half)));
    CUDA_CK(cudaMalloc(&dec.d_y, (size_t)dec.M * 32 * sizeof(__half)));

    int n_subtrees = 8192; // 256 MB BLAKE2b leaves
    Digest32 *d_in, *d_out;
    CUDA_CK(cudaMalloc(&d_in, (size_t)n_subtrees * 1024 * sizeof(Digest32)));
    CUDA_CK(cudaMemset(d_in, 7, (size_t)n_subtrees * 1024 * sizeof(Digest32)));
    CUDA_CK(cudaMalloc(&d_out, (size_t)n_subtrees * sizeof(Digest32)));

    int gemm_calls = 48; // 5.64 GB weight scan per decode step (Llama-3.1 8B equivalent)

    CUstream st_full; CU_CK(cuStreamCreate(&st_full, CU_STREAM_NON_BLOCKING));
    cublasHandle_t h_full; CUBLAS_CK(cublasCreate(&h_full));
    CUBLAS_CK(cublasSetStream(h_full, (cudaStream_t)st_full));

    CUdevResource full_res;
    CU_CK(cuDeviceGetDevResource(dev, &full_res, CU_DEV_RESOURCE_TYPE_SM));

    for (unsigned int decSM : {8u, 12u, 16u, 24u, 32u}) {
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
        printf("--- Pareto Point: Decode=%u SMs / Prover=%u SMs ---\n",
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
        auto time_prv = [&](CUstream st, int reps) {
            cudaEvent_t s, e; CUDA_CK(cudaEventCreate(&s)); CUDA_CK(cudaEventCreate(&e));
            k_fp_blake2b<<<n_subtrees, 128, 0, (cudaStream_t)st>>>(d_in, d_out, n_subtrees);
            CUDA_CK(cudaStreamSynchronize((cudaStream_t)st));
            CUDA_CK(cudaEventRecord(s, (cudaStream_t)st));
            for (int r = 0; r < reps; ++r)
                k_fp_blake2b<<<n_subtrees, 128, 0, (cudaStream_t)st>>>(d_in, d_out, n_subtrees);
            CUDA_CK(cudaEventRecord(e, (cudaStream_t)st));
            CUDA_CK(cudaEventSynchronize(e));
            float ms = 0; CUDA_CK(cudaEventElapsedTime(&ms, s, e));
            CUDA_CK(cudaEventDestroy(s)); CUDA_CK(cudaEventDestroy(e));
            return ms / reps;
        };

        float dec_full = time_dec(h_full, st_full, 5);
        float prv_full = time_prv(st_full, 5);
        float dec_16_alone = time_dec(h_dec, st_dec, 5);

        for (int i = 0; i < 12; ++i)
            k_fp_blake2b<<<n_subtrees, 128, 0, (cudaStream_t)st_prv>>>(d_in, d_out, n_subtrees);
        float dec_conc = time_dec(h_dec, st_dec, 4);
        CUDA_CK(cudaStreamSynchronize((cudaStream_t)st_prv));

        for (int i = 0; i < 6; ++i)
            run_cublas_decode_token(h_dec, dec, gemm_calls);
        float prv_conc = time_prv(st_prv, 4);
        CUDA_CK(cudaStreamSynchronize((cudaStream_t)st_dec));

        float alpha = dec_conc / dec_full;
        float eta = prv_full / prv_conc;
        float eff = (1.0f / alpha) + eta;
        printf("B=%2d | cuBLAS Full=%.2fms (%.1fGB/s) | 16SM-Alone=%.2fms (%.2fx) | BLAKE2b Full=%.2fms | Conc 16/42: dec=%.2fms (a=%.3fx) prv=%.2fms (e=%.3fx) | Eff=%.3fx\n",
               B, dec_full, (gemm_calls * 117.44f / 1000.0f) / (dec_full / 1000.0f),
               dec_16_alone, dec_16_alone / dec_full,
               prv_full, dec_conc, alpha, prv_conc, eta, eff);
    }
    }
    CUBLAS_CK(cublasDestroy(h_dec));
    CU_CK(cuStreamDestroy(st_dec)); CU_CK(cuStreamDestroy(st_prv));
    CU_CK(cuGreenCtxDestroy(g_dec)); CU_CK(cuGreenCtxDestroy(g_prv));
    }
    return 0;
}
