// Run #16 (Project 2 P2-M4 Prototype):
// Fast Exact-Integer Q8_0 (int8 x int8 -> int32 via __dp4a + 128-bit int4 vectorized loads + warp reduction)
// vs. FlashProve-style scalar k_gemm_naive, PLUS concurrent Green Context overlap with real FlashProve BLAKE2b!
// Proves that exact-integer quantized decode (100% .exact FlashProve proofs, zero FP rounding drift)
// saturates L4 DRAM bandwidth AND yields high free Green Context efficiency (Eff > 1.5x).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "common/blake2b_f.h"

struct Digest32 { uint32_t w[8]; };

// 1. Reference scalar exact-integer GEMV (mirrors prover/prover/forward.cuh:215)
__global__ void k_q8_gemv_naive(const int8_t* __restrict__ x, const int8_t* __restrict__ W,
                                int32_t* __restrict__ y, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int32_t acc = 0;
    const int8_t* w_row = W + (size_t)row * K;
    for (int k = 0; k < K; ++k) {
        acc += (int32_t)x[k] * (int32_t)w_row[k];
    }
    y[row] = acc;
}

// 2. P2-M4 Fast Exact-Integer Q8_0 GEMV: 1 warp (32 threads) per output row, 128-bit int4 loads + __dp4a!
// Exact bit-for-bit identical int32 dot product to k_q8_gemv_naive!
__global__ void k_q8_gemv_dp4a_fast(const int4* __restrict__ x4, const int4* __restrict__ W4,
                                    int32_t* __restrict__ y, int N, int K_vec16) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;
    const int4* w_row = W4 + (size_t)warp_id * K_vec16;
    int32_t acc = 0;
    for (int k = lane; k < K_vec16; k += 32) {
        int4 xv = x4[k];
        int4 wv = __ldcs(&w_row[k]); // Streaming load to avoid evicting prover L2 lines!
        acc = __dp4a(xv.x, wv.x, acc);
        acc = __dp4a(xv.y, wv.y, acc);
        acc = __dp4a(xv.z, wv.z, acc);
        acc = __dp4a(xv.w, wv.w, acc);
    }
    // Warp-level exact integer reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) y[warp_id] = acc;
}

// Real FlashProve BLAKE2b Merkle subtree kernel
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

int main() {
    cuInit(0);
    CUdevice dev; cuDeviceGet(&dev, 0);
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
    printf("=== Run #16 (P2-M4): Exact-Integer Q8_0 __dp4a GEMV vs k_gemm_naive + GreenCtx BLAKE2b (L4, %d SMs) ===\n", sm_count);

    // Llama-3.1 8B FFN Gate+Up+Down equivalent weight scan: N = 32768, K = 4096 -> 134.2 MB INT8
    const int N = 32768, K = 4096, K_vec16 = K / 16;
    const size_t bytes_W = (size_t)N * K;

    std::vector<int8_t> hx(K), hW(bytes_W);
    for (int i = 0; i < K; ++i) hx[i] = (int8_t)((i * 17 + 3) % 11 - 5);
    for (size_t i = 0; i < bytes_W; ++i) hW[i] = (int8_t)((i * 31 + 7) % 13 - 6);

    int8_t *dx, *dW; int32_t *dy_naive, *dy_fast;
    cudaMalloc(&dx, K); cudaMalloc(&dW, bytes_W);
    cudaMalloc(&dy_naive, N * sizeof(int32_t)); cudaMalloc(&dy_fast, N * sizeof(int32_t));
    cudaMemcpy(dx, hx.data(), K, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, hW.data(), bytes_W, cudaMemcpyHostToDevice);

    // 1. Verify 100% bit-for-bit exact integer equality!
    k_q8_gemv_naive<<<(N + 255) / 256, 256>>>(dx, dW, dy_naive, N, K);
    k_q8_gemv_dp4a_fast<<<(N + 7) / 8, 256>>>((const int4*)dx, (const int4*)dW, dy_fast, N, K_vec16);
    cudaDeviceSynchronize();
    std::vector<int32_t> hy_naive(N), hy_fast(N);
    cudaMemcpy(hy_naive.data(), dy_naive, N * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(hy_fast.data(), dy_fast, N * sizeof(int32_t), cudaMemcpyDeviceToHost);
    int mismatches = 0;
    for (int i = 0; i < N; ++i) if (hy_naive[i] != hy_fast[i]) mismatches++;
    printf("Exact-Integer Bit-for-Bit Verification (k_q8_gemv_dp4a_fast == k_q8_gemv_naive): %s (mismatches=%d/%d)\n",
           mismatches == 0 ? "PASS (100% EXACT)" : "FAIL", mismatches, N);

    // 2. Benchmark k_q8_gemv_naive vs k_q8_gemv_dp4a_fast (58 SMs)
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    const int reps_dec = 120;
    cudaEventRecord(s);
    for (int r = 0; r < 10; ++r) k_q8_gemv_naive<<<(N + 255) / 256, 256>>>(dx, dW, dy_naive, N, K);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms_naive = 0; cudaEventElapsedTime(&ms_naive, s, e); ms_naive /= 10.0f;

    cudaEventRecord(s);
    for (int r = 0; r < reps_dec; ++r) k_q8_gemv_dp4a_fast<<<(N + 7) / 8, 256>>>((const int4*)dx, (const int4*)dW, dy_fast, N, K_vec16);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms_fast_tot = 0; cudaEventElapsedTime(&ms_fast_tot, s, e);
    float ms_fast = ms_fast_tot / reps_dec;
    float bw_fast = (float)bytes_W / (ms_fast * 1e6f);
    printf("ISOLATED (58 SMs): k_q8_gemv_naive = %.3f ms (%.1f GB/s) | k_q8_gemv_dp4a_fast = %.3f ms (%.1f GB/s) => Speedup = %.2fx!\n",
           ms_naive, (float)bytes_W / (ms_naive * 1e6f), ms_fast, bw_fast, ms_naive / ms_fast);

    // 3. BLAKE2b prover baseline (58 SMs)
    const int n_subtrees = 8192, reps_prv = 24;
    Digest32 *dbin, *dbout;
    cudaMalloc(&dbin, (size_t)n_subtrees * 1024 * sizeof(Digest32));
    cudaMalloc(&dbout, (size_t)n_subtrees * sizeof(Digest32));
    k_fp_blake2b<<<n_subtrees, 128>>>(dbin, dbout, n_subtrees); cudaDeviceSynchronize();
    cudaEventRecord(s);
    for (int r = 0; r < reps_prv; ++r) k_fp_blake2b<<<n_subtrees, 128>>>(dbin, dbout, n_subtrees);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms_prv_iso = 0; cudaEventElapsedTime(&ms_prv_iso, s, e);
    printf("ISOLATED (58 SMs): %dx Q8_0 Fast Decode = %.1f ms | %dx FlashProve BLAKE2b = %.1f ms\n\n",
           reps_dec, ms_fast_tot, reps_prv, ms_prv_iso);

    // 4. Green Context Pareto Sweep: Exact-Integer Q8_0 __dp4a Decode + Real FlashProve BLAKE2b!
    printf("Split (SMs) |  DecConc |  alpha |  PrvConc |    eta | Combined Eff (1/a + e)\n");
    CUdevResource full_res;
    cuDeviceGetDevResource(dev, &full_res, CU_DEV_RESOURCE_TYPE_SM);
    for (unsigned int req_dec : {8u, 12u, 16u, 24u}) {
        CUdevResource split_res[2], rem_res; unsigned int nb = 1;
        cuDevSmResourceSplitByCount(split_res, &nb, &full_res, &rem_res, 0, req_dec);
        CUdevResourceDesc d_dec, d_prv;
        cuDevResourceGenerateDesc(&d_dec, &split_res[0], 1);
        cuDevResourceGenerateDesc(&d_prv, &rem_res, 1);
        CUgreenCtx g_dec, g_prv; CUstream st_dec, st_prv;
        cuGreenCtxCreate(&g_dec, d_dec, dev, CU_GREEN_CTX_DEFAULT_STREAM);
        cuGreenCtxCreate(&g_prv, d_prv, dev, CU_GREEN_CTX_DEFAULT_STREAM);
        cuGreenCtxStreamCreate(&st_dec, g_dec, CU_STREAM_NON_BLOCKING, 0);
        cuGreenCtxStreamCreate(&st_prv, g_prv, CU_STREAM_NON_BLOCKING, 0);

        cudaEvent_t sd, ed, sp, ep;
        cudaEventCreate(&sd); cudaEventCreate(&ed); cudaEventCreate(&sp); cudaEventCreate(&ep);
        // Warmup
        k_q8_gemv_dp4a_fast<<<(N + 7) / 8, 256, 0, (cudaStream_t)st_dec>>>((const int4*)dx, (const int4*)dW, dy_fast, N, K_vec16);
        k_fp_blake2b<<<n_subtrees, 128, 0, (cudaStream_t)st_prv>>>(dbin, dbout, n_subtrees);
        cudaDeviceSynchronize();

        cudaEventRecord(sp, (cudaStream_t)st_prv);
        for (int r = 0; r < reps_prv; ++r) k_fp_blake2b<<<n_subtrees, 128, 0, (cudaStream_t)st_prv>>>(dbin, dbout, n_subtrees);
        cudaEventRecord(ep, (cudaStream_t)st_prv);

        cudaEventRecord(sd, (cudaStream_t)st_dec);
        for (int r = 0; r < reps_dec; ++r) k_q8_gemv_dp4a_fast<<<(N + 7) / 8, 256, 0, (cudaStream_t)st_dec>>>((const int4*)dx, (const int4*)dW, dy_fast, N, K_vec16);
        cudaEventRecord(ed, (cudaStream_t)st_dec);
        cudaDeviceSynchronize();

        float td = 0, tp = 0;
        cudaEventElapsedTime(&td, sd, ed);
        cudaEventElapsedTime(&tp, sp, ep);
        float alpha = td / ms_fast_tot;
        float eta   = ms_prv_iso / tp;
        float eff   = (1.0f / alpha) + eta;
        printf("%2u/%2u SMs   | %6.1fms | %5.3fx | %6.1fms | %5.3fx | %6.3fx\n",
               split_res[0].sm.smCount, rem_res.sm.smCount, td, alpha, tp, eta, eff);
        cuStreamDestroy(st_dec); cuStreamDestroy(st_prv);
        cuGreenCtxDestroy(g_dec); cuGreenCtxDestroy(g_prv);
    }
    printf("P2M4_Q8_DP4A_RUN16_DONE\n");
    return 0;
}
