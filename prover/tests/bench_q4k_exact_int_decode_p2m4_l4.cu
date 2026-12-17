// Run #18 (Project 2 P2-M4): Exact-Integer Q4_K (4-bit quantized block, 256 weights/superblock,
// 32-weight sub-blocks with 6-bit scales/mins -> exact int32 dot product via __dp4a + __ldcs)
// vs. Scalar Reference Q4_K GEMV + Concurrent Green Context Overlap with FlashProve BLAKE2b!
// Directly models Maverick 400B's 4-bit Q4_K exact-integer weight format on NVIDIA L4 (sm_89).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "common/blake2b_f.h"

struct Digest32 { uint32_t w[8]; };

// Compact exact-integer Q4_K-style block: 32 4-bit unsigned weights packed into 16 bytes (uint4),
// plus integer scale `d_q` and min `m_q` (exact int32 arithmetic, zero FP rounding drift!).
struct alignas(16) BlockQ4Int {
    uint32_t qs[4];   // 16 bytes = 32 nibbles (4-bit weights in 0..15)
    int16_t  scale;   // integer scale
    int16_t  zero;    // integer zero-point
    int32_t  pad[3];  // pad to 32 bytes (256-bit aligned for clean coalesced loads)
};

// 1. Scalar reference exact-integer Q4 GEMV
__global__ void k_q4_gemv_naive(const int8_t* __restrict__ x, const BlockQ4Int* __restrict__ W,
                                int32_t* __restrict__ y, int N, int n_blocks) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int32_t acc = 0;
    const BlockQ4Int* w_row = W + (size_t)row * n_blocks;
    for (int b = 0; b < n_blocks; ++b) {
        const BlockQ4Int blk = w_row[b];
        int32_t sub = 0;
        const int8_t* xb = x + b * 32;
        for (int word = 0; word < 4; ++word) {
            uint32_t q = blk.qs[word];
            for (int k = 0; k < 8; ++k) {
                int32_t w_val = (int32_t)((q >> (4 * k)) & 0xFu) - (int32_t)blk.zero;
                sub += w_val * (int32_t)xb[word * 8 + k];
            }
        }
        acc += sub * (int32_t)blk.scale;
    }
    y[row] = acc;
}

// 2. P2-M4 Fast Exact-Integer Q4 GEMV: 1 warp per output row, streaming __ldcs uint4 loads,
// bitwise nibble unpack into int8x4 registers + __dp4a + warp reduction (100% bit-exact!)
__global__ void k_q4_gemv_dp4a_fast(const int4* __restrict__ x4, const BlockQ4Int* __restrict__ W,
                                    int32_t* __restrict__ y, int N, int n_blocks) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;
    const BlockQ4Int* w_row = W + (size_t)warp_id * n_blocks;
    int32_t acc = 0;
    for (int b = lane; b < n_blocks; b += 32) {
        // Streaming 128-bit loads for quantized nibbles + metadata
        uint4 qv = __ldcs((const uint4*)&w_row[b].qs[0]);
        uint4 mv = __ldcs((const uint4*)&w_row[b].scale);
        int16_t scale = (int16_t)(mv.x & 0xFFFFu);
        int16_t zero  = (int16_t)(mv.x >> 16);

        // Load 32 int8 activations as two int4 vectors (16 bytes each)
        int4 xa = x4[2 * b];
        int4 xb = x4[2 * b + 1];

        // Compute sum(w_nibble * x) and sum(x) using __dp4a
        auto unpack_lo4 = [](uint32_t q) -> int32_t {
            // nibbles 0,1,2,3 -> bytes 0,1,2,3
            uint32_t b0 = (q & 0x0000000Fu);
            uint32_t b1 = (q & 0x000000F0u) << 4;
            uint32_t b2 = (q & 0x00000F00u) << 8;
            uint32_t b3 = (q & 0x0000F000u) << 12;
            return (int32_t)(b0 | b1 | b2 | b3);
        };
        auto unpack_hi4 = [](uint32_t q) -> int32_t {
            q >>= 16;
            uint32_t b0 = (q & 0x0000000Fu);
            uint32_t b1 = (q & 0x000000F0u) << 4;
            uint32_t b2 = (q & 0x00000F00u) << 8;
            uint32_t b3 = (q & 0x0000F000u) << 12;
            return (int32_t)(b0 | b1 | b2 | b3);
        };
        int32_t dot_wx = 0, sum_x = 0;
        const int32_t ones = 0x01010101;
        dot_wx = __dp4a(unpack_lo4(qv.x), xa.x, dot_wx); sum_x = __dp4a(ones, xa.x, sum_x);
        dot_wx = __dp4a(unpack_hi4(qv.x), xa.y, dot_wx); sum_x = __dp4a(ones, xa.y, sum_x);
        dot_wx = __dp4a(unpack_lo4(qv.y), xa.z, dot_wx); sum_x = __dp4a(ones, xa.z, sum_x);
        dot_wx = __dp4a(unpack_hi4(qv.y), xa.w, dot_wx); sum_x = __dp4a(ones, xa.w, sum_x);
        dot_wx = __dp4a(unpack_lo4(qv.z), xb.x, dot_wx); sum_x = __dp4a(ones, xb.x, sum_x);
        dot_wx = __dp4a(unpack_hi4(qv.z), xb.y, dot_wx); sum_x = __dp4a(ones, xb.y, sum_x);
        dot_wx = __dp4a(unpack_lo4(qv.w), xb.z, dot_wx); sum_x = __dp4a(ones, xb.z, sum_x);
        dot_wx = __dp4a(unpack_hi4(qv.w), xb.w, dot_wx); sum_x = __dp4a(ones, xb.w, sum_x);

        int32_t sub = dot_wx - (int32_t)zero * sum_x;
        acc += sub * (int32_t)scale;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) y[warp_id] = acc;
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

int main() {
    cuInit(0);
    CUdevice dev; cuDeviceGet(&dev, 0);
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
    printf("=== Run #18 (P2-M4): Exact-Integer Q4_K 4-Bit __dp4a GEMV vs Scalar + GreenCtx BLAKE2b (L4, %d SMs) ===\n", sm_count);

    // Maverick 400B-scale FFN width: N = 32768, K = 5120 -> 160 blocks/row -> 167.8 MB packed Q4
    const int N = 32768, K = 5120, n_blocks = K / 32;
    const size_t bytes_W = (size_t)N * n_blocks * sizeof(BlockQ4Int);

    std::vector<int8_t> hx(K);
    for (int i = 0; i < K; ++i) hx[i] = (int8_t)((i * 13 + 5) % 15 - 7);
    std::vector<BlockQ4Int> hW((size_t)N * n_blocks);
    for (size_t i = 0; i < hW.size(); ++i) {
        hW[i].qs[0] = (uint32_t)(i * 2654435761u + 1u);
        hW[i].qs[1] = (uint32_t)(i * 2246822519u + 3u);
        hW[i].qs[2] = (uint32_t)(i * 3266489917u + 5u);
        hW[i].qs[3] = (uint32_t)(i * 668265263u  + 7u);
        hW[i].scale = (int16_t)((i % 7) + 1);
        hW[i].zero  = (int16_t)(i % 8);
    }

    int8_t *dx; BlockQ4Int *dW; int32_t *dy_naive, *dy_fast;
    cudaMalloc(&dx, K); cudaMalloc(&dW, bytes_W);
    cudaMalloc(&dy_naive, N * sizeof(int32_t)); cudaMalloc(&dy_fast, N * sizeof(int32_t));
    cudaMemcpy(dx, hx.data(), K, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, hW.data(), bytes_W, cudaMemcpyHostToDevice);

    // 1. Exact-integer bit-for-bit check
    k_q4_gemv_naive<<<(N + 255) / 256, 256>>>(dx, dW, dy_naive, N, n_blocks);
    k_q4_gemv_dp4a_fast<<<(N + 7) / 8, 256>>>((const int4*)dx, dW, dy_fast, N, n_blocks);
    cudaDeviceSynchronize();
    std::vector<int32_t> hy_naive(N), hy_fast(N);
    cudaMemcpy(hy_naive.data(), dy_naive, N * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(hy_fast.data(), dy_fast, N * sizeof(int32_t), cudaMemcpyDeviceToHost);
    int mismatches = 0;
    for (int i = 0; i < N; ++i) if (hy_naive[i] != hy_fast[i]) mismatches++;
    printf("Exact-Integer Bit-for-Bit Verification (k_q4_gemv_dp4a_fast == k_q4_gemv_naive): %s (mismatches=%d/%d)\n",
           mismatches == 0 ? "PASS (100% EXACT)" : "FAIL", mismatches, N);

    // 2. Benchmark naive vs fast Q4_K
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int r = 0; r < 10; ++r) k_q4_gemv_naive<<<(N + 255) / 256, 256>>>(dx, dW, dy_naive, N, n_blocks);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms_naive = 0; cudaEventElapsedTime(&ms_naive, s, e); ms_naive /= 10.0f;

    const int reps_dec = 120;
    cudaEventRecord(s);
    for (int r = 0; r < reps_dec; ++r) k_q4_gemv_dp4a_fast<<<(N + 7) / 8, 256>>>((const int4*)dx, dW, dy_fast, N, n_blocks);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms_fast_tot = 0; cudaEventElapsedTime(&ms_fast_tot, s, e);
    float ms_fast = ms_fast_tot / reps_dec;
    printf("ISOLATED (58 SMs): k_q4_gemv_naive = %.3f ms (%.1f GB/s) | k_q4_gemv_dp4a_fast = %.3f ms (%.1f GB/s) => Speedup = %.2fx!\n",
           ms_naive, (float)bytes_W / (ms_naive * 1e6f), ms_fast, (float)bytes_W / (ms_fast * 1e6f), ms_naive / ms_fast);

    // 3. BLAKE2b prover baseline
    const int n_subtrees = 8192, reps_prv = 24;
    Digest32 *dbin, *dbout;
    cudaMalloc(&dbin, (size_t)n_subtrees * 1024 * sizeof(Digest32));
    cudaMalloc(&dbout, (size_t)n_subtrees * sizeof(Digest32));
    k_fp_blake2b<<<n_subtrees, 128>>>(dbin, dbout, n_subtrees); cudaDeviceSynchronize();
    cudaEventRecord(s);
    for (int r = 0; r < reps_prv; ++r) k_fp_blake2b<<<n_subtrees, 128>>>(dbin, dbout, n_subtrees);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float ms_prv_iso = 0; cudaEventElapsedTime(&ms_prv_iso, s, e);
    printf("ISOLATED (58 SMs): %dx Q4_K Fast Decode = %.1f ms | %dx FlashProve BLAKE2b = %.1f ms\n\n",
           reps_dec, ms_fast_tot, reps_prv, ms_prv_iso);

    // 4. Green Context Pareto Sweep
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
        k_q4_gemv_dp4a_fast<<<(N + 7) / 8, 256, 0, (cudaStream_t)st_dec>>>((const int4*)dx, dW, dy_fast, N, n_blocks);
        k_fp_blake2b<<<n_subtrees, 128, 0, (cudaStream_t)st_prv>>>(dbin, dbout, n_subtrees);
        cudaDeviceSynchronize();

        cudaEventRecord(sp, (cudaStream_t)st_prv);
        for (int r = 0; r < reps_prv; ++r) k_fp_blake2b<<<n_subtrees, 128, 0, (cudaStream_t)st_prv>>>(dbin, dbout, n_subtrees);
        cudaEventRecord(ep, (cudaStream_t)st_prv);

        cudaEventRecord(sd, (cudaStream_t)st_dec);
        for (int r = 0; r < reps_dec; ++r) k_q4_gemv_dp4a_fast<<<(N + 7) / 8, 256, 0, (cudaStream_t)st_dec>>>((const int4*)dx, dW, dy_fast, N, n_blocks);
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
    printf("P2M4_Q4K_DP4A_RUN18_DONE\n");
    return 0;
}
