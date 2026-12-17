// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// Experiment 1: CUDA Green Contexts Overlap Benchmark Harness
// Empirically measures hardware contention (SM, SMEM, L2, DRAM) between:
//   - Workload A: Bandwidth-bound Llama-3.1 8B Q4_K weight-stream Decode GEMV (~4.5 GB)
//   - Workload B: Compute-bound FlashProve First-Chain Prover Proxy:
//       * Goldilocks RS NTT (k_strided_pass, ~36.2 KB SMEM/block, 4-layer W3 PTX groups)
//       * BLAKE2b Merkle Subtrees (k_subtrees, 32 KB SMEM/block, FlashProve common/blake2b_f.h)
//
// Compares:
//   1. Isolated Sequential (Decode then Prove on 100% SMs)
//   2. Naive Dual CUDA Streams (cudaStreamNonBlocking, unpartitioned SMs)
//   3. CUDA Green Contexts (cuGreenCtxCreate + cuDevSmResourceSplitByCount)
//      across Decode/Prover SM splits: 15/85, 25/75, 35/65, 50/50 (+ 25/75 with __ldcs)
//
// Compiles cleanly on CUDA 12.4+ (sm_89 / sm_90 / sm_120) with:
//   nvcc -O3 -std=c++17 -arch=sm_89 -Iprover prover/tests/bench_green_ctx_overlap.cu -o bench_green_ctx_overlap -lcuda

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/blake2b_f.h"

// -----------------------------------------------------------------------------
// Error-checking macros
// -----------------------------------------------------------------------------
#define CUDA_CK(call)                                                                     \
  do {                                                                                    \
    const cudaError_t err_ = (call);                                                      \
    if (err_ != cudaSuccess) {                                                            \
      std::fprintf(stderr, "CUDA Runtime error at %s:%d: %s (%d)\n", __FILE__, __LINE__,  \
                   cudaGetErrorString(err_), (int)err_);                                  \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

#define CU_CK(call)                                                                       \
  do {                                                                                    \
    const CUresult res_ = (call);                                                         \
    if (res_ != CUDA_SUCCESS) {                                                           \
      const char *name_ = nullptr, *msg_ = nullptr;                                       \
      cuGetErrorName(res_, &name_);                                                       \
      cuGetErrorString(res_, &msg_);                                                      \
      std::fprintf(stderr, "CUDA Driver error at %s:%d: %s (%s)\n", __FILE__, __LINE__,   \
                   name_ ? name_ : "?", msg_ ? msg_ : "?");                               \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

// =============================================================================
// WORKLOAD A: Bandwidth-Bound Llama-3.1 8B Q4_K Decode GEMV Proxy
// =============================================================================
// Llama-3.1 8B hidden dim d = 4096 => 16 Q4_K super-blocks of 256 weights = 16 * 144 B = 2304 B/row
// = 144 uint4 (16-byte) vectorized loads per row.
constexpr int DEC_K = 4096;
constexpr int DEC_ROW_BYTES = 16 * 144; // 2304 bytes per row
constexpr int DEC_ROW_UINT4 = DEC_ROW_BYTES / 16; // 144 uint4s per row
constexpr int DEC_THREADS = 256; // 8 warps per block

template <bool USE_LDCS>
__device__ __forceinline__ uint4 load_u4(const uint4 *ptr) {
  if constexpr (USE_LDCS) {
    return __ldcs(ptr);
  } else {
    return *ptr;
  }
}

template <bool USE_LDCS>
__global__ void k_decode_q4k_gemv(const uint4 *__restrict__ W,
                                  const float *__restrict__ x,
                                  float *__restrict__ y,
                                  int n_rows) {
  // Load activation vector x[0..4095] into shared memory (16 KB) so weight reads dominate DRAM.
  __shared__ float s_x[DEC_K];
  for (int i = threadIdx.x; i < DEC_K; i += DEC_THREADS) {
    s_x[i] = x[i];
  }
  __syncthreads();

  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = DEC_THREADS >> 5;
  const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
  const int total_warps = gridDim.x * warps_per_block;

  // Scale factors approximating Q4_K sub-block dequantization (non-FMA RN ops like FlashProve).
  constexpr float ds = 0.015625f;
  constexpr float dm = 0.125f;

  for (int row = global_warp; row < n_rows; row += total_warps) {
    const uint4 *row_ptr = W + (size_t)row * DEC_ROW_UINT4;
    float acc = 0.0f;

    // 144 uint4s per row -> coalesced warp-wide 16-byte loads.
    for (int i = lane; i < DEC_ROW_UINT4; i += 32) {
      const uint4 v = load_u4<USE_LDCS>(row_ptr + i);
      const int x_base = (i * 28) & (DEC_K - 32);

      // Unpack 4-bit nibbles from 4 uint32 words (32 nibbles = 32 weights per uint4).
      const u32 words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const u32 packed = words[w];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float q = (float)((packed >> (n * 4)) & 0xFu);
          const float w_deq = __fsub_rn(__fmul_rn(ds, q), dm);
          acc = __fmaf_rn(w_deq, s_x[x_base + w * 8 + n], acc);
        }
      }
    }

    // Warp reduction
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
      y[row] = acc;
    }
  }
}

// =============================================================================
// WORKLOAD B1: FlashProve Goldilocks RS NTT (k_strided_pass, ~36.2 KB SMEM/blk)
// =============================================================================
// Faithful standalone copy of FlashProve's Goldilocks 4-layer group butterfly
// (prover/field/transform_groups_gl64.cuh + prover/engine/encode_kernels.cuh)
// so it compiles on any CUDA 12.4+ toolkit without blocks/base.h's nvcc 13.2.86 gate.
namespace fp_ntt {

constexpr u64 GL64_P = 0xFFFFFFFF00000001ULL;
constexpr u32 GL64_E = 0xFFFFFFFFu;
constexpr int ENCODE_THREADS = 256;
constexpr int ENCODE_BLOCKS = 3;

__device__ __forceinline__ u64 gl64_canonical(u64 x) {
  return x >= GL64_P ? x - GL64_P : x;
}

__device__ __forceinline__ u64 gl64_mul(u64 a, u64 b) {
  const u64 lo = a * b;
  const u64 hi = __umul64hi(a, b);
  const u32 hi_lo = (u32)hi;
  const u32 hi_hi = (u32)(hi >> 32);
  u64 r = lo;
  // r -= hi_hi (mod p)
  const u64 borrow = (r < (u64)hi_hi) ? GL64_E : 0ULL;
  r = r - (u64)hi_hi - borrow;
  // r += hi_lo * (2^32 - 1) (mod p)
  const u64 add = (u64)hi_lo * (u64)GL64_E;
  const u64 s = r + add;
  const u64 carry = (s < r) ? GL64_E : 0ULL;
  return gl64_canonical(s + carry);
}

struct W3 {
  u32 l, h, k;
};

constexpr u32 BIAS = 33;

__device__ __forceinline__ W3 in(u64 x) {
  W3 r;
  asm("sub.cc.u32 %0, %3, %5;\n\t"
      "subc.cc.u32 %1, %4, %6;\n\t"
      "subc.u32 %2, %7, 0;"
      : "=&r"(r.l), "=&r"(r.h), "=&r"(r.k)
      : "r"((u32)x), "r"((u32)(x >> 32)),
        "n"((u32)((u64)BIAS * 0xFFFFFFFFull)),
        "n"((u32)(((u64)BIAS * 0xFFFFFFFFull) >> 32)),
        "n"(BIAS));
  return r;
}

__device__ __forceinline__ W3 plus(W3 a, W3 b) {
  W3 r;
  asm("add.cc.u32 %0, %3, %6;\n\t"
      "addc.cc.u32 %1, %4, %7;\n\t"
      "addc.u32 %2, %5, %8;"
      : "=&r"(r.l), "=&r"(r.h), "=&r"(r.k)
      : "r"(a.l), "r"(a.h), "r"(a.k), "r"(b.l), "r"(b.h), "r"(b.k));
  return r;
}

__device__ __forceinline__ W3 minus(W3 a, W3 b) {
  W3 r;
  asm("sub.cc.u32 %0, %3, %6;\n\t"
      "subc.cc.u32 %1, %4, %7;\n\t"
      "subc.u32 %2, %5, %8;"
      : "=&r"(r.l), "=&r"(r.h), "=&r"(r.k)
      : "r"(a.l), "r"(a.h), "r"(a.k), "r"(b.l), "r"(b.h), "r"(b.k));
  return r;
}

__device__ __forceinline__ W3 times(u64 t, u64 x) {
  const u32 a0 = (u32)t, a1 = (u32)(t >> 32), b0 = (u32)x, b1 = (u32)(x >> 32);
  u32 e0, e1, e2, e3, o0, o1, o2;
  asm("mul.lo.u32 %0, %7, %9;\n\t"
      "mul.hi.u32 %1, %7, %9;\n\t"
      "mul.lo.u32 %2, %8, %10;\n\t"
      "mul.hi.u32 %3, %8, %10;\n\t"
      "mul.lo.u32 %4, %7, %10;\n\t"
      "mul.hi.u32 %5, %7, %10;\n\t"
      "mad.lo.cc.u32 %4, %8, %9, %4;\n\t"
      "madc.hi.cc.u32 %5, %8, %9, %5;\n\t"
      "addc.u32 %6, 0, 0;\n\t"
      "add.cc.u32 %1, %1, %4;\n\t"
      "addc.cc.u32 %2, %2, %5;\n\t"
      "addc.u32 %3, %3, %6;"
      : "=&r"(e0), "=&r"(e1), "=&r"(e2), "=&r"(e3), "=&r"(o0), "=&r"(o1), "=&r"(o2)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
  W3 r;
  asm("mad.lo.cc.u32 %0, %5, 0xFFFFFFFF, %3;\n\t"
      "madc.hi.cc.u32 %1, %5, 0xFFFFFFFF, %4;\n\t"
      "addc.u32 %2, 0, 0;\n\t"
      "sub.cc.u32 %0, %0, %6;\n\t"
      "subc.cc.u32 %1, %1, 0;\n\t"
      "subc.u32 %2, %2, 0;"
      : "=&r"(r.l), "=&r"(r.h), "=&r"(r.k)
      : "r"(e0), "r"(e1), "r"(e2), "r"(e3));
  return r;
}

template <int S>
__device__ __forceinline__ W3 shifted(W3 x) {
  constexpr int q = S >> 5, r = S & 31;
  const int k = (int)x.k;
  const u32 y0 = x.l << r, y1 = __funnelshift_l(x.l, x.h, r), y2 = x.h >> (32 - r);
  long long L, H;
  if constexpr (q == 0) {
    const int t = (int)y2 + k * (1 << (S & 31));
    L = (long long)y0 - t;
    H = (long long)y1 + t;
  } else if constexpr (q == 1) {
    L = -(long long)y1 - (long long)y2 - (long long)k * (1 << (S & 31));
    H = (long long)y0 + (long long)y1;
  } else {
    const int t = (int)y2 + k * (1 << (S & 31));
    L = -(long long)y0 - (long long)y1;
    H = (long long)y0 - t;
  }
  H += L >> 32;
  return W3{(u32)L, (u32)H, (u32)(H >> 32)};
}

__device__ __forceinline__ u64 out(W3 z) {
  u32 l, h, c;
  asm("mad.lo.cc.u32 %0, %5, 0xFFFFFFFF, %3;\n\t"
      "madc.hi.cc.u32 %1, %5, 0xFFFFFFFF, %4;\n\t"
      "addc.u32 %2, 0, 0;\n\t"
      "mad.lo.cc.u32 %0, %2, 0xFFFFFFFF, %0;\n\t"
      "madc.hi.u32 %1, %2, 0xFFFFFFFF, %1;"
      : "=&r"(l), "=&r"(h), "=&r"(c)
      : "r"(z.l), "r"(z.h), "r"(z.k));
  return l | ((u64)h << 32);
}

__host__ __device__ constexpr int reversed_bits(int m, int d) {
  int r = 0;
  for (int i = 0; i < d; i++) r |= ((m >> i) & 1) << (d - 1 - i);
  return r;
}

template <int NL, int d, int j>
__device__ __forceinline__ void one_pair(W3 (&v)[16]) {
  constexpr int bit = 3 - d;
  if constexpr (!(j >> bit & 1)) {
    constexpr int m = (j >> (bit + 1)) & ((1 << d) - 1);
    constexpr int S = 96 * reversed_bits(m, d) >> d;
    constexpr int k = j | (1 << bit);
    const W3 a = v[j];
    W3 b = v[k];
    if constexpr (S != 0) b = shifted<S>(b);
    v[j] = plus(a, b);
    v[k] = minus(a, b);
  }
}

template <int NL, int d, int... J>
__device__ __forceinline__ void one_layer(W3 (&v)[16], std::integer_sequence<int, J...>) {
  (one_pair<NL, d, J>(v), ...);
}

template <int NL, int... Dd>
__device__ __forceinline__ void all_layers(W3 (&v)[16], std::integer_sequence<int, Dd...>) {
  (one_layer<NL, Dd>(v, std::make_integer_sequence<int, 16>{}), ...);
}

template <int NL>
__device__ __forceinline__ void group(u64 (&x)[16], const u64 *pw) {
  W3 v[16];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int idx = j >> (4 - NL);
    v[j] = idx ? times(pw[idx], x[j]) : in(x[j]);
  }
  all_layers<NL>(v, std::make_integer_sequence<int, NL>{});
#pragma unroll
  for (int j = 0; j < 16; j++) x[j] = out(v[j]);
}

template <int NL>
__device__ __forceinline__ void powers(u64 *pw, const u64 *heap, int d0, int pitch = 0) {
  for (int e = threadIdx.x; e < (1 << (d0 + NL)); e += (int)blockDim.x) {
    const u32 n0 = e >> NL;
    const u32 idx = e & ((1 << NL) - 1);
    const u32 node = (1u << d0) | n0;
    u64 v = 1;
#pragma unroll
    for (int b = 0; b < NL; b++) {
      if ((idx >> b) & 1) v = gl64_mul(v, heap[node << (NL - 1 - b)]);
    }
    pw[pitch ? n0 * pitch + idx : e] = v;
  }
}

__device__ __forceinline__ bool factor_at(const u64 *__restrict__ table, int log_n, int widest,
                                          u32 top, int x, u64 &t) {
  const int d = 31 - __clz(x);
  const int lm = log_n - 1 - (widest - d);
  if (lm < 0) return false;
  const u32 m = 1u << lm;
  t = table[m + (((top << d) + (x - (1 << d))) & (m - 1))];
  return true;
}

// Exact ~4.2 KB PassFactors<4, 16> matching FlashProve encode_kernels.cuh
template <int FIRST, int PITCH>
struct PassFactors {
  u64 powers_first[16];
  u64 powers_second[PITCH << FIRST];
  u64 heap[16 << FIRST];

  __device__ __forceinline__ void load(const u64 *__restrict__ table, int log_n, int widest, u32 top) {
    u64 t;
    for (int x = threadIdx.x; x < (16 << FIRST); x += ENCODE_THREADS) {
      if (x && factor_at(table, log_n, widest, top, x, t)) heap[x] = t;
    }
    __syncthreads();
    if constexpr (FIRST > 0) powers<FIRST>(powers_first, heap, 0);
    powers<4>(powers_second, heap, FIRST, PITCH == 16 ? 0 : PITCH);
  }
  __device__ __forceinline__ void first(u64 (&v)[16]) const {
    if constexpr (FIRST > 0) group<FIRST>(v, powers_first);
  }
  __device__ __forceinline__ void second(u64 (&v)[16], u32 root) const {
    group<4>(v, powers_second + root * PITCH);
  }
};

// Exact FlashProve k_strided_pass<4, 0>: 32 KB tile + 4.2 KB PassFactors = 36.2 KB SMEM/block
template <int B1>
__global__ __launch_bounds__(ENCODE_THREADS, ENCODE_BLOCKS)
void k_strided_pass_fp(u64 *__restrict__ work,
                       const u64 *__restrict__ table,
                       int log_n, int lo, int rows) {
  constexpr int BITS = B1 + 4;
  constexpr int LW = 8 - B1;
  constexpr int W = 1 << LW;
  __shared__ u64 tile[4096];
  __shared__ PassFactors<B1, 16> factors;

  const u32 tid = threadIdx.x;
  const u32 n = 1u << log_n;
  const u32 shift = (u32)(lo - LW);
  const u32 group_mask = shift ? ((1u << shift) - 1u) : 0u;
  const u32 grp = blockIdx.x & group_mask;
  const u32 top = blockIdx.x >> shift;
  const u32 origin = (top << (lo + BITS)) | (grp << LW);

  factors.load(table, log_n, lo + BITS - 1, top);
  const u32 g = tid >> 4, kl = tid & 15;
  const u32 jt2 = tid >> LW, kk2 = tid & (W - 1);
  u64 v[16];

  for (int r = blockIdx.y; r < rows; r += gridDim.y) {
    u64 *row = work + ((size_t)r << log_n);
    if constexpr (B1 > 0) {
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const u32 e = (j >> (4 - B1)) * 16 + g;
        const u32 kk = (j & ((1 << (4 - B1)) - 1)) * 16 + kl;
        v[j] = row[(origin | (e << lo) | kk) & (n - 1)];
      }
      __syncthreads();
      factors.first(v);
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const u32 e = (j >> (4 - B1)) * 16 + g;
        const u32 kk = (j & ((1 << (4 - B1)) - 1)) * 16 + kl;
        tile[e * W + kk] = v[j];
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 16; j++) {
        v[j] = tile[(jt2 * 16 + j) * W + kk2];
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; j++) {
        v[j] = row[(origin | (j << lo) | kk2) & (n - 1)];
      }
      __syncthreads();
    }
    factors.second(v, jt2);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const u32 x = origin | ((jt2 * 16 + j) << lo) | kk2;
      if (x < n) row[x] = v[j];
    }
  }
}

} // namespace fp_ntt

// =============================================================================
// WORKLOAD B2: FlashProve BLAKE2b Merkle Subtrees (k_subtrees, 32 KB SMEM/blk)
// =============================================================================
// Uses FlashProve's real f2b::F from prover/common/blake2b_f.h and matches
// prover/engine/tree.cuh's k_subtrees (1024 x 32 B = 32 KB SMEM/block, 128 threads, 4 blocks/SM).
namespace fp_tree {

struct Digest {
  u32 w[8];
};

constexpr unsigned TREE_LOWER_LEVELS = 10;
constexpr unsigned TREE_SUBTREE_THREADS = 128;

__device__ __forceinline__ Digest merkle_vertex(u64 tag_word, const Digest &left, const Digest &right) {
  // BLAKE2b-256 initial state (IV with h[0] ^= 0x01010020)
  uint64_t h[8] = {
      0x6a09e667f3bcc908ULL ^ 0x01010020ULL,
      0xbb67ae8584caa73bULL,
      0x3c6ef372fe94f82bULL,
      0xa54ff53a5f1d36f1ULL,
      0x510e527fade682d1ULL,
      0x9b05688c2b3e6c1fULL,
      0x1f83d9abfb41bd6bULL,
      0x5be0cd19137e2179ULL,
  };
  uint64_t m[16] = {};
  m[0] = tag_word;
  m[1] = 0ULL;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    m[2 + i] = (uint64_t)left.w[2 * i] | ((uint64_t)left.w[2 * i + 1] << 32);
    m[6 + i] = (uint64_t)right.w[2 * i] | ((uint64_t)right.w[2 * i + 1] << 32);
  }
  // 16 B label + 32 B left + 32 B right = 80 bytes in 1 compression
  f2b::F(h, m, 80ULL, 0ULL, true);
  Digest out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out.w[2 * i] = (u32)h[i];
    out.w[2 * i + 1] = (u32)(h[i] >> 32);
  }
  return out;
}

__global__ __launch_bounds__(TREE_SUBTREE_THREADS, 4)
void k_subtrees_fp(const Digest *__restrict__ bottom,
                   Digest *__restrict__ top,
                   u64 tag_word) {
  __shared__ Digest value[1u << TREE_LOWER_LEVELS]; // 1024 * 32 B = 32 KB SMEM/block
  const u64 above = blockIdx.x;
  for (u32 j = threadIdx.x; j < (1u << TREE_LOWER_LEVELS); j += blockDim.x) {
    value[j] = bottom[(above << TREE_LOWER_LEVELS) + j];
  }
  __syncthreads();

  for (unsigned e = TREE_LOWER_LEVELS; e-- > 0;) {
    for (u32 from = 0; from < (1u << e); from += blockDim.x) {
      const u32 j = from + threadIdx.x;
      const bool mine = j < (1u << e);
      Digest v;
      if (mine) {
        v = merkle_vertex(tag_word, value[2 * j], value[2 * j + 1]);
      }
      __syncthreads();
      if (mine) value[j] = v;
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) {
    top[above] = value[0];
  }
}

} // namespace fp_tree

// =============================================================================
// Benchmark Harness Infrastructure
// =============================================================================
struct BenchConfig {
  int weight_mb = 4500;    // Llama-3.1 8B Q4_K weight slab (~4.5 GB)
  int ntt_slabs = 16;      // 16 slabs x 16 rows x 2^20 Goldilocks elements
  int merkle_trees = 16;   // 16 trees x 2^20 leaves (1024 subtrees each)
  int dec_iters = 32;      // Timed decode tokens per measurement
  int prv_iters = 3;       // Timed prover units per measurement
  int turn_tokens = 128;   // Simulated output tokens per turn
  bool default_ldcs = false;
};

struct BenchBuffers {
  // Decode buffers
  uint4 *d_W = nullptr;
  float *d_x = nullptr;
  float *d_y = nullptr;
  int n_rows = 0;
  size_t weight_bytes = 0;

  // Prover RS NTT buffers (16 rows x 2^20 u64 = 128 MB)
  static constexpr int LOG_N = 20;
  static constexpr int SLAB_ROWS = 16;
  u64 *d_ntt_work = nullptr;
  u64 *d_ntt_table = nullptr;

  // Prover BLAKE2b Merkle buffers (2^20 leaves = 32 MB)
  fp_tree::Digest *d_tree_bottom = nullptr;
  fp_tree::Digest *d_tree_top = nullptr;
};

static void launch_decode_token(const BenchBuffers &buf, cudaStream_t stream, bool use_ldcs) {
  const int warps_per_block = DEC_THREADS / 32;
  const int grid = std::min((buf.n_rows + warps_per_block - 1) / warps_per_block, 65536);
  if (use_ldcs) {
    k_decode_q4k_gemv<true><<<grid, DEC_THREADS, 0, stream>>>(buf.d_W, buf.d_x, buf.d_y, buf.n_rows);
  } else {
    k_decode_q4k_gemv<false><<<grid, DEC_THREADS, 0, stream>>>(buf.d_W, buf.d_x, buf.d_y, buf.n_rows);
  }
  CUDA_CK(cudaGetLastError());
}

static void launch_prover_ntt(const BenchBuffers &buf, int ntt_slabs, cudaStream_t stream) {
  const u32 tiles = 1u << (BenchBuffers::LOG_N - 12); // 256
  const dim3 grid(tiles, 8); // 2048 blocks, 2 rows/block
  for (int s = 0; s < ntt_slabs; ++s) {
    // Pass 1: layers 19..12 (lo = 12)
    fp_ntt::k_strided_pass_fp<4><<<grid, fp_ntt::ENCODE_THREADS, 0, stream>>>(
        buf.d_ntt_work, buf.d_ntt_table, BenchBuffers::LOG_N, 12, BenchBuffers::SLAB_ROWS);
    // Pass 2: layers 11..4 (lo = 4)
    fp_ntt::k_strided_pass_fp<4><<<grid, fp_ntt::ENCODE_THREADS, 0, stream>>>(
        buf.d_ntt_work, buf.d_ntt_table, BenchBuffers::LOG_N, 4, BenchBuffers::SLAB_ROWS);
  }
  CUDA_CK(cudaGetLastError());
}

static void launch_prover_merkle(const BenchBuffers &buf, int merkle_trees, cudaStream_t stream) {
  const u32 num_subtrees = 1u << (BenchBuffers::LOG_N - fp_tree::TREE_LOWER_LEVELS); // 1024
  for (int t = 0; t < merkle_trees; ++t) {
    fp_tree::k_subtrees_fp<<<num_subtrees, fp_tree::TREE_SUBTREE_THREADS, 0, stream>>>(
        buf.d_tree_bottom, buf.d_tree_top, 0x00010002ULL + (u64)t);
  }
  CUDA_CK(cudaGetLastError());
}

static void launch_prover_unit(const BenchBuffers &buf, const BenchConfig &cfg, cudaStream_t stream) {
  // Interleave NTT and BLAKE2b subtrees (matching FlashProve's slab-by-slab First Chain)
  const int chunks = 4;
  const int ntt_per = std::max(1, cfg.ntt_slabs / chunks);
  const int tree_per = std::max(1, cfg.merkle_trees / chunks);
  int ntt_rem = cfg.ntt_slabs;
  int tree_rem = cfg.merkle_trees;
  for (int c = 0; c < chunks; ++c) {
    const int n_now = (c == chunks - 1) ? ntt_rem : std::min(ntt_per, ntt_rem);
    const int t_now = (c == chunks - 1) ? tree_rem : std::min(tree_per, tree_rem);
    if (n_now > 0) launch_prover_ntt(buf, n_now, stream);
    if (t_now > 0) launch_prover_merkle(buf, t_now, stream);
    ntt_rem -= n_now;
    tree_rem -= t_now;
  }
}

static double time_isolated_decode_ms(const BenchBuffers &buf, int iters, cudaStream_t stream, bool use_ldcs) {
  // Warmup
  for (int i = 0; i < 4; ++i) launch_decode_token(buf, stream, use_ldcs);
  CUDA_CK(cudaStreamSynchronize(stream));

  cudaEvent_t ev_s, ev_e;
  CUDA_CK(cudaEventCreate(&ev_s));
  CUDA_CK(cudaEventCreate(&ev_e));
  CUDA_CK(cudaEventRecord(ev_s, stream));
  for (int i = 0; i < iters; ++i) {
    launch_decode_token(buf, stream, use_ldcs);
  }
  CUDA_CK(cudaEventRecord(ev_e, stream));
  CUDA_CK(cudaStreamSynchronize(stream));
  float ms = 0.0f;
  CUDA_CK(cudaEventElapsedTime(&ms, ev_s, ev_e));
  CUDA_CK(cudaEventDestroy(ev_s));
  CUDA_CK(cudaEventDestroy(ev_e));
  return (double)ms / (double)iters;
}

static double time_isolated_prover_ms(const BenchBuffers &buf, const BenchConfig &cfg,
                                      int iters, cudaStream_t stream,
                                      double *out_ntt_ms = nullptr, double *out_merkle_ms = nullptr) {
  // Warmup
  launch_prover_unit(buf, cfg, stream);
  CUDA_CK(cudaStreamSynchronize(stream));

  cudaEvent_t ev_s, ev_e;
  CUDA_CK(cudaEventCreate(&ev_s));
  CUDA_CK(cudaEventCreate(&ev_e));

  if (out_ntt_ms) {
    CUDA_CK(cudaEventRecord(ev_s, stream));
    launch_prover_ntt(buf, cfg.ntt_slabs, stream);
    CUDA_CK(cudaEventRecord(ev_e, stream));
    CUDA_CK(cudaStreamSynchronize(stream));
    float ms = 0.0f;
    CUDA_CK(cudaEventElapsedTime(&ms, ev_s, ev_e));
    *out_ntt_ms = (double)ms;
  }
  if (out_merkle_ms) {
    CUDA_CK(cudaEventRecord(ev_s, stream));
    launch_prover_merkle(buf, cfg.merkle_trees, stream);
    CUDA_CK(cudaEventRecord(ev_e, stream));
    CUDA_CK(cudaStreamSynchronize(stream));
    float ms = 0.0f;
    CUDA_CK(cudaEventElapsedTime(&ms, ev_s, ev_e));
    *out_merkle_ms = (double)ms;
  }

  CUDA_CK(cudaEventRecord(ev_s, stream));
  for (int i = 0; i < iters; ++i) {
    launch_prover_unit(buf, cfg, stream);
  }
  CUDA_CK(cudaEventRecord(ev_e, stream));
  CUDA_CK(cudaStreamSynchronize(stream));
  float ms = 0.0f;
  CUDA_CK(cudaEventElapsedTime(&ms, ev_s, ev_e));
  CUDA_CK(cudaEventDestroy(ev_s));
  CUDA_CK(cudaEventDestroy(ev_e));
  return (double)ms / (double)iters;
}

// Steady-state concurrent measurement (zero tail-imbalance bias):
//   Phase 1: Background thread saturates stream_prv continuously while main thread times N decode tokens.
//   Phase 2: Background thread saturates stream_dec continuously while main thread times M prover units.
static void measure_concurrent_steady_state(const BenchBuffers &buf,
                                            const BenchConfig &cfg,
                                            cudaStream_t stream_dec,
                                            cudaStream_t stream_prv,
                                            bool use_ldcs,
                                            double &out_dec_ms_per_tok,
                                            double &out_prv_ms_per_unit) {
  // ---- Phase 1: Decode latency under 100% continuous Prover load ----
  {
    std::atomic<bool> stop_prv{false};
    std::atomic<bool> prv_running{false};
    std::thread bg_prv([&]() {
      CUDA_CK(cudaSetDevice(0));
      // Keep 2 small prover chunks in flight so stream_prv never starves
      cudaEvent_t ev[2];
      CUDA_CK(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
      CUDA_CK(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));
      int slot = 0;
      int launched = 0;
      while (!stop_prv.load(std::memory_order_relaxed)) {
        if (launched >= 2) {
          CUDA_CK(cudaEventSynchronize(ev[slot]));
        }
        launch_prover_ntt(buf, std::max(1, cfg.ntt_slabs / 4), stream_prv);
        launch_prover_merkle(buf, std::max(1, cfg.merkle_trees / 4), stream_prv);
        CUDA_CK(cudaEventRecord(ev[slot], stream_prv));
        if (launched == 0) prv_running.store(true, std::memory_order_release);
        slot ^= 1;
        ++launched;
      }
      CUDA_CK(cudaStreamSynchronize(stream_prv));
      CUDA_CK(cudaEventDestroy(ev[0]));
      CUDA_CK(cudaEventDestroy(ev[1]));
    });

    while (!prv_running.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    // Brief warmup on decode while prover is active
    for (int i = 0; i < 4; ++i) launch_decode_token(buf, stream_dec, use_ldcs);
    CUDA_CK(cudaStreamSynchronize(stream_dec));

    cudaEvent_t ev_s, ev_e;
    CUDA_CK(cudaEventCreate(&ev_s));
    CUDA_CK(cudaEventCreate(&ev_e));
    CUDA_CK(cudaEventRecord(ev_s, stream_dec));
    for (int i = 0; i < cfg.dec_iters; ++i) {
      launch_decode_token(buf, stream_dec, use_ldcs);
    }
    CUDA_CK(cudaEventRecord(ev_e, stream_dec));
    CUDA_CK(cudaStreamSynchronize(stream_dec));
    float ms = 0.0f;
    CUDA_CK(cudaEventElapsedTime(&ms, ev_s, ev_e));
    CUDA_CK(cudaEventDestroy(ev_s));
    CUDA_CK(cudaEventDestroy(ev_e));

    stop_prv.store(true, std::memory_order_release);
    bg_prv.join();
    out_dec_ms_per_tok = (double)ms / (double)cfg.dec_iters;
  }

  // ---- Phase 2: Prover latency under 100% continuous Decode load ----
  {
    std::atomic<bool> stop_dec{false};
    std::atomic<bool> dec_running{false};
    std::thread bg_dec([&]() {
      CUDA_CK(cudaSetDevice(0));
      cudaEvent_t ev[2];
      CUDA_CK(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
      CUDA_CK(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));
      int slot = 0;
      int launched = 0;
      while (!stop_dec.load(std::memory_order_relaxed)) {
        if (launched >= 2) {
          CUDA_CK(cudaEventSynchronize(ev[slot]));
        }
        for (int k = 0; k < 4; ++k) launch_decode_token(buf, stream_dec, use_ldcs);
        CUDA_CK(cudaEventRecord(ev[slot], stream_dec));
        if (launched == 0) dec_running.store(true, std::memory_order_release);
        slot ^= 1;
        ++launched;
      }
      CUDA_CK(cudaStreamSynchronize(stream_dec));
      CUDA_CK(cudaEventDestroy(ev[0]));
      CUDA_CK(cudaEventDestroy(ev[1]));
    });

    while (!dec_running.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    // Brief warmup on prover while decode is active
    launch_prover_ntt(buf, std::max(1, cfg.ntt_slabs / 4), stream_prv);
    CUDA_CK(cudaStreamSynchronize(stream_prv));

    cudaEvent_t ev_s, ev_e;
    CUDA_CK(cudaEventCreate(&ev_s));
    CUDA_CK(cudaEventCreate(&ev_e));
    CUDA_CK(cudaEventRecord(ev_s, stream_prv));
    for (int i = 0; i < cfg.prv_iters; ++i) {
      launch_prover_unit(buf, cfg, stream_prv);
    }
    CUDA_CK(cudaEventRecord(ev_e, stream_prv));
    CUDA_CK(cudaStreamSynchronize(stream_prv));
    float ms = 0.0f;
    CUDA_CK(cudaEventElapsedTime(&ms, ev_s, ev_e));
    CUDA_CK(cudaEventDestroy(ev_s));
    CUDA_CK(cudaEventDestroy(ev_e));

    stop_dec.store(true, std::memory_order_release);
    bg_dec.join();
    out_prv_ms_per_unit = (double)ms / (double)cfg.prv_iters;
  }
}

struct TurnMetrics {
  std::string label;
  std::string sm_split;
  double alpha_dec = 1.0;
  double eta_prv = 1.0;
  double serving_tok_s = 0.0;
  double post_ans_wait_ms = 0.0;
  double total_turn_ms = 0.0;
  double gpu_s_saved_pct = 0.0;
  double combined_eff = 1.0;
};

// Computes physically exact 128-token turn metrics under causal Intra-Turn Prefill-Proving Overlap
// (80% of turn proving is U^(t) prefill First Chain eligible for overlap; 20% is Y^(t) post-EOS tail).
static TurnMetrics compute_turn_metrics(const std::string &label,
                                        const std::string &sm_split,
                                        double t_dec_iso,
                                        double t_prv_iso,
                                        double t_dec_conc,
                                        double t_prv_conc,
                                        int turn_tokens,
                                        bool is_sequential) {
  TurnMetrics m;
  m.label = label;
  m.sm_split = sm_split;
  const double t_dec_turn_iso = (double)turn_tokens * t_dec_iso;
  const double t_seq = t_dec_turn_iso + t_prv_iso;

  if (is_sequential) {
    m.alpha_dec = 1.0;
    m.eta_prv = 1.0;
    m.serving_tok_s = 1000.0 / t_dec_iso;
    m.post_ans_wait_ms = t_prv_iso;
    m.total_turn_ms = t_seq;
    m.gpu_s_saved_pct = 0.0;
    m.combined_eff = 1.0;
    return m;
  }

  m.alpha_dec = t_dec_conc / t_dec_iso;
  m.eta_prv = t_prv_iso / t_prv_conc;
  m.combined_eff = (1.0 / m.alpha_dec) + m.eta_prv;

  // Causal overlap-eligible fraction (80% U^(t) prefill First Chain; 20% Y^(t) tail after EOS)
  constexpr double ELIG_FRAC = 0.80;
  const double t_prv_elig = ELIG_FRAC * t_prv_iso;
  const double t_dec_turn_conc = (double)turn_tokens * t_dec_conc;
  const double t_ov_needed = t_prv_elig / m.eta_prv;

  double t_decode_turn = 0.0;
  if (t_ov_needed <= t_dec_turn_conc) {
    // Prover finishes U^(t) BEFORE decode ends; remaining decode tokens run solo at 100% SMs!
    const double tok_ov = t_ov_needed / t_dec_conc;
    const double tok_solo = (double)turn_tokens - tok_ov;
    t_decode_turn = t_ov_needed + tok_solo * t_dec_iso;
    m.post_ans_wait_ms = (1.0 - ELIG_FRAC) * t_prv_iso;
  } else {
    // Prover runs throughout the entire decode window; remaining exposed work finishes at 100% SMs.
    const double t_hidden = m.eta_prv * t_dec_turn_conc;
    t_decode_turn = t_dec_turn_conc;
    m.post_ans_wait_ms = t_prv_iso - t_hidden;
  }

  m.serving_tok_s = (double)turn_tokens / (t_decode_turn / 1000.0);
  m.total_turn_ms = t_decode_turn + m.post_ans_wait_ms;
  m.gpu_s_saved_pct = 100.0 * (1.0 - m.total_turn_ms / t_seq);
  return m;
}

static void print_usage(const char *prog) {
  std::printf(
      "Usage: %s [options]\n"
      "  --weight-mb <int>     Decode weight slab size in MB (default: 4500, Llama-3.1 8B Q4_K)\n"
      "  --ntt-slabs <int>     Number of 16-row x 2^20 Goldilocks RS NTT slabs per prover unit (default: 16)\n"
      "  --merkle-trees <int>  Number of 2^20-leaf BLAKE2b Merkle trees per prover unit (default: 16)\n"
      "  --dec-iters <int>     Timed decode tokens per measurement (default: 32)\n"
      "  --prv-iters <int>     Timed prover units per measurement (default: 3)\n"
      "  --turn-tokens <int>   Output tokens per simulated turn (default: 128)\n"
      "  --ldcs                Use __ldcs streaming loads for all decode measurements\n"
      "  -h, --help            Show this message\n",
      prog);
}

int main(int argc, char **argv) {
  BenchConfig cfg;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--weight-mb") == 0 && i + 1 < argc) {
      cfg.weight_mb = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--ntt-slabs") == 0 && i + 1 < argc) {
      cfg.ntt_slabs = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--merkle-trees") == 0 && i + 1 < argc) {
      cfg.merkle_trees = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--dec-iters") == 0 && i + 1 < argc) {
      cfg.dec_iters = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--prv-iters") == 0 && i + 1 < argc) {
      cfg.prv_iters = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--turn-tokens") == 0 && i + 1 < argc) {
      cfg.turn_tokens = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--ldcs") == 0) {
      cfg.default_ldcs = true;
    } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      print_usage(argv[0]);
      return 2;
    }
  }

  // Initialize CUDA Runtime primary context first, then Driver API handle.
  CUDA_CK(cudaSetDevice(0));
  CUDA_CK(cudaFree(nullptr));
  CU_CK(cuInit(0));
  CUdevice cuDev = 0;
  CU_CK(cuDeviceGet(&cuDev, 0));

  int total_sms = 0;
  CU_CK(cuDeviceGetAttribute(&total_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cuDev));

  cudaDeviceProp prop{};
  CUDA_CK(cudaGetDeviceProperties(&prop, 0));
  int driver_ver = 0, runtime_ver = 0;
  CUDA_CK(cudaDriverGetVersion(&driver_ver));
  CUDA_CK(cudaRuntimeGetVersion(&runtime_ver));

  size_t free_vram = 0, total_vram = 0;
  CUDA_CK(cudaMemGetInfo(&free_vram, &total_vram));

  // Clamp weight_mb safely if GPU has limited VRAM (keep >= 1.5 GB headroom for prover + runtime)
  const size_t max_weight_bytes = (free_vram > 1600ULL * 1024 * 1024)
                                      ? (free_vram - 1600ULL * 1024 * 1024)
                                      : (free_vram / 2);
  size_t req_weight_bytes = (size_t)cfg.weight_mb * 1024ULL * 1024ULL;
  if (req_weight_bytes > max_weight_bytes) {
    req_weight_bytes = (max_weight_bytes / (1024ULL * 1024ULL)) * (1024ULL * 1024ULL);
    cfg.weight_mb = (int)(req_weight_bytes / (1024ULL * 1024ULL));
    std::printf("[Note] Clamped --weight-mb to %d MB to fit free VRAM.\n", cfg.weight_mb);
  }

  std::printf("================================================================================\n");
  std::printf("  FlashProve Exp 1: CUDA Green Contexts Overlap Benchmark (Decode + Prover)\n");
  std::printf("================================================================================\n");
  std::printf("GPU            : %s (sm_%d%d, %d SMs, %.1f GB VRAM)\n",
              prop.name, prop.major, prop.minor, total_sms, (double)total_vram / (1024.0 * 1024.0 * 1024.0));
  std::printf("CUDA Versions  : Driver %d.%d | Runtime %d.%d\n",
              driver_ver / 1000, (driver_ver % 1000) / 10,
              runtime_ver / 1000, (runtime_ver % 1000) / 10);
  std::printf("Workload A     : Q4_K Decode GEMV, %d MB weights (%.2f GB/tok), %s loads\n",
              cfg.weight_mb, (double)req_weight_bytes / 1e9, cfg.default_ldcs ? "__ldcs" : "default");
  std::printf("Workload B     : FlashProve RS NTT (%d slabs x 16x2^20) + BLAKE2b Merkle (%d trees x 2^20)\n",
              cfg.ntt_slabs, cfg.merkle_trees);

  // Inspect kernel resource usage (SMEM & regs)
  cudaFuncAttributes attr_dec{}, attr_ntt{}, attr_tree{};
  CUDA_CK(cudaFuncGetAttributes(&attr_dec, (const void *)k_decode_q4k_gemv<false>));
  CUDA_CK(cudaFuncGetAttributes(&attr_ntt, (const void *)fp_ntt::k_strided_pass_fp<4>));
  CUDA_CK(cudaFuncGetAttributes(&attr_tree, (const void *)fp_tree::k_subtrees_fp));
  std::printf("Kernel Footprint:\n");
  std::printf("  k_decode_q4k_gemv : %5zu B SMEM/blk, %3d regs/thr\n", attr_dec.sharedSizeBytes, attr_dec.numRegs);
  std::printf("  k_strided_pass_fp : %5zu B SMEM/blk, %3d regs/thr  (FlashProve RS NTT)\n", attr_ntt.sharedSizeBytes, attr_ntt.numRegs);
  std::printf("  k_subtrees_fp     : %5zu B SMEM/blk, %3d regs/thr  (FlashProve BLAKE2b)\n", attr_tree.sharedSizeBytes, attr_tree.numRegs);
  std::printf("--------------------------------------------------------------------------------\n");

  // Allocate device buffers
  BenchBuffers buf;
  buf.n_rows = (int)(req_weight_bytes / DEC_ROW_BYTES);
  buf.weight_bytes = (size_t)buf.n_rows * DEC_ROW_BYTES;
  CUDA_CK(cudaMalloc(&buf.d_W, buf.weight_bytes));
  CUDA_CK(cudaMalloc(&buf.d_x, DEC_K * sizeof(float)));
  CUDA_CK(cudaMalloc(&buf.d_y, (size_t)buf.n_rows * sizeof(float)));
  CUDA_CK(cudaMemset(buf.d_W, 0x5A, buf.weight_bytes));
  {
    std::vector<float> h_x(DEC_K);
    for (int i = 0; i < DEC_K; ++i) h_x[i] = 0.01f * (float)((i % 17) - 8);
    CUDA_CK(cudaMemcpy(buf.d_x, h_x.data(), DEC_K * sizeof(float), cudaMemcpyHostToDevice));
  }

  const size_t ntt_words = (size_t)BenchBuffers::SLAB_ROWS << BenchBuffers::LOG_N;
  const size_t table_words = (size_t)1 << BenchBuffers::LOG_N;
  CUDA_CK(cudaMalloc(&buf.d_ntt_work, ntt_words * sizeof(u64)));
  CUDA_CK(cudaMalloc(&buf.d_ntt_table, table_words * sizeof(u64)));
  {
    // Populate twiddle table with valid non-zero canonical Goldilocks field elements
    std::vector<u64> h_tab(table_words);
    u64 s = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < table_words; ++i) {
      s ^= s >> 12;
      s ^= s << 25;
      s ^= s >> 27;
      u64 v = (s * 0x2545F4914F6CDD1DULL) % fp_ntt::GL64_P;
      h_tab[i] = v ? v : 1ULL;
    }
    CUDA_CK(cudaMemcpy(buf.d_ntt_table, h_tab.data(), table_words * sizeof(u64), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemset(buf.d_ntt_work, 0x33, ntt_words * sizeof(u64)));
  }

  const size_t tree_leaves = (size_t)1 << BenchBuffers::LOG_N;
  const size_t tree_tops = (size_t)1 << (BenchBuffers::LOG_N - fp_tree::TREE_LOWER_LEVELS);
  CUDA_CK(cudaMalloc(&buf.d_tree_bottom, tree_leaves * sizeof(fp_tree::Digest)));
  CUDA_CK(cudaMalloc(&buf.d_tree_top, tree_tops * sizeof(fp_tree::Digest)));
  CUDA_CK(cudaMemset(buf.d_tree_bottom, 0xA5, tree_leaves * sizeof(fp_tree::Digest)));

  // Create regular non-blocking streams for Isolated & Naive Dual Streams
  cudaStream_t stream_dec_default = nullptr, stream_prv_default = nullptr;
  CUDA_CK(cudaStreamCreateWithFlags(&stream_dec_default, cudaStreamNonBlocking));
  CUDA_CK(cudaStreamCreateWithFlags(&stream_prv_default, cudaStreamNonBlocking));

  // 1. Isolated Baselines
  const double t_dec_iso = time_isolated_decode_ms(buf, cfg.dec_iters, stream_dec_default, cfg.default_ldcs);
  double t_ntt_iso = 0.0, t_merkle_iso = 0.0;
  const double t_prv_iso = time_isolated_prover_ms(buf, cfg, cfg.prv_iters, stream_prv_default,
                                                   &t_ntt_iso, &t_merkle_iso);
  const double dec_gb_s = ((double)buf.weight_bytes / 1e9) / (t_dec_iso / 1e3);

  std::printf("Isolated Baselines (100%% = %d SMs):\n", total_sms);
  std::printf("  Decode (1 tok)    : %7.2f ms/tok  | %6.1f tok/s | %6.1f GB/s sustained\n",
              t_dec_iso, 1000.0 / t_dec_iso, dec_gb_s);
  std::printf("  Prover (1 unit)   : %7.2f ms      | RS NTT: %.1f ms (%.0f%%) | BLAKE2b: %.1f ms (%.0f%%)\n",
              t_prv_iso, t_ntt_iso, 100.0 * t_ntt_iso / (t_ntt_iso + t_merkle_iso),
              t_merkle_iso, 100.0 * t_merkle_iso / (t_ntt_iso + t_merkle_iso));
  std::printf("  Sequential (%d t) : %7.1f ms      (Decode %.1f ms + Prover %.1f ms)\n",
              cfg.turn_tokens, cfg.turn_tokens * t_dec_iso + t_prv_iso,
              cfg.turn_tokens * t_dec_iso, t_prv_iso);
  std::printf("--------------------------------------------------------------------------------\n");

  std::vector<TurnMetrics> results;
  results.push_back(compute_turn_metrics("Sequential", std::to_string(total_sms) + "/0",
                                         t_dec_iso, t_prv_iso, t_dec_iso, t_prv_iso,
                                         cfg.turn_tokens, true));

  // 2. Naive Dual CUDA Streams (no SM partitioning)
  {
    double t_dec_conc = 0.0, t_prv_conc = 0.0;
    measure_concurrent_steady_state(buf, cfg, stream_dec_default, stream_prv_default,
                                    cfg.default_ldcs, t_dec_conc, t_prv_conc);
    results.push_back(compute_turn_metrics("Naive Dual Streams", "shared",
                                           t_dec_iso, t_prv_iso, t_dec_conc, t_prv_conc,
                                           cfg.turn_tokens, false));
  }

  // 3. CUDA Green Contexts Sweep (15/85, 25/75, 35/65, 50/50 + bonus 25/75 __ldcs)
  CUdevResource total_sm_res{};
  CUresult gctx_probe = cuDeviceGetDevResource(cuDev, &total_sm_res, CU_DEV_RESOURCE_TYPE_SM);
  bool green_ctx_ok = (gctx_probe == CUDA_SUCCESS);
  if (!green_ctx_ok) {
    const char *ename = nullptr;
    cuGetErrorName(gctx_probe, &ename);
    std::fprintf(stderr,
                 "[WARN] cuDeviceGetDevResource failed (%s). Requires CUDA 12.4+ Driver API.\n",
                 ename ? ename : "?");
  }

  TurnMetrics m_25_75{};
  bool has_25_75 = false;

  if (green_ctx_ok) {
    struct SplitSpec {
      const char *name;
      int pct_dec;
      bool use_ldcs;
      bool is_primary_25_75;
    };
    std::vector<SplitSpec> splits = {
        {"GreenCtx 15/85", 15, cfg.default_ldcs, false},
        {"GreenCtx 25/75", 25, cfg.default_ldcs, true},
        {"GreenCtx 35/65", 35, cfg.default_ldcs, false},
        {"GreenCtx 50/50", 50, cfg.default_ldcs, false},
    };
    if (!cfg.default_ldcs) {
      splits.push_back({"GreenCtx 25/75+ldcs", 25, true, false});
    }

    for (const auto &sp : splits) {
      unsigned int req_dec_sms = (unsigned int)std::max(4, (total_sms * sp.pct_dec + 50) / 100);
      CUdevResource dec_res{}, prv_res{};
      unsigned int nb_groups = 1;
      CUresult sres = cuDevSmResourceSplitByCount(&dec_res, &nb_groups, &total_sm_res,
                                                  &prv_res, 0, req_dec_sms);
      if (sres != CUDA_SUCCESS || nb_groups < 1 || prv_res.type == CU_DEV_RESOURCE_TYPE_INVALID ||
          prv_res.sm.smCount == 0) {
        std::fprintf(stderr, "[WARN] Skipping %s (SM split request %u SMs unsupported on %d SMs)\n",
                     sp.name, req_dec_sms, total_sms);
        continue;
      }

      CUdevResourceDesc dec_desc = nullptr, prv_desc = nullptr;
      CU_CK(cuDevResourceGenerateDesc(&dec_desc, &dec_res, 1));
      CU_CK(cuDevResourceGenerateDesc(&prv_desc, &prv_res, 1));

      CUgreenCtx dec_ctx = nullptr, prv_ctx = nullptr;
      CU_CK(cuGreenCtxCreate(&dec_ctx, dec_desc, cuDev, CU_GREEN_CTX_DEFAULT_STREAM));
      CU_CK(cuGreenCtxCreate(&prv_ctx, prv_desc, cuDev, CU_GREEN_CTX_DEFAULT_STREAM));

      CUstream cu_dec_stream = nullptr, cu_prv_stream = nullptr;
      CU_CK(cuGreenCtxStreamCreate(&cu_dec_stream, dec_ctx, CU_STREAM_NON_BLOCKING, 0));
      CU_CK(cuGreenCtxStreamCreate(&cu_prv_stream, prv_ctx, CU_STREAM_NON_BLOCKING, 0));

      double t_dec_conc = 0.0, t_prv_conc = 0.0;
      measure_concurrent_steady_state(buf, cfg,
                                      (cudaStream_t)cu_dec_stream, (cudaStream_t)cu_prv_stream,
                                      sp.use_ldcs, t_dec_conc, t_prv_conc);

      std::string sm_str = std::to_string(dec_res.sm.smCount) + "/" + std::to_string(prv_res.sm.smCount);
      TurnMetrics tm = compute_turn_metrics(sp.name, sm_str,
                                            t_dec_iso, t_prv_iso, t_dec_conc, t_prv_conc,
                                            cfg.turn_tokens, false);
      results.push_back(tm);
      if (sp.is_primary_25_75) {
        m_25_75 = tm;
        has_25_75 = true;
      }

      CU_CK(cuStreamDestroy(cu_dec_stream));
      CU_CK(cuStreamDestroy(cu_prv_stream));
      CU_CK(cuGreenCtxDestroy(dec_ctx));
      CU_CK(cuGreenCtxDestroy(prv_ctx));
    }
  }

  // Print Summary Table
  std::printf("\nResults (%d-token turn, 80%% causal overlap-eligible U^(t) First Chain):\n", cfg.turn_tokens);
  std::printf("%-20s | %-9s | %9s | %7s | %10s | %10s | %10s | %10s | %8s\n",
              "Mode", "SMs D/P", "alpha_dec", "eta_prv", "Serve t/s", "Wait (ms)",
              "Turn (ms)", "GPU-s Sav", "Eff");
  std::printf("---------------------+-----------+-----------+---------+------------+------------+------------+------------+---------\n");
  for (const auto &r : results) {
    std::printf("%-20s | %-9s | %8.3fx | %6.3fx | %10.1f | %10.1f | %10.1f | %9.1f%% | %7.3fx\n",
                r.label.c_str(), r.sm_split.c_str(), r.alpha_dec, r.eta_prv,
                r.serving_tok_s, r.post_ans_wait_ms, r.total_turn_ms,
                r.gpu_s_saved_pct, r.combined_eff);
  }
  std::printf("================================================================================\n");

  // Pre-Registered Hypothesis Verdict (from fused_inference_proving_architecture.md)
  if (has_25_75) {
    const double pred_alpha = 1.20;
    const double pred_eta = 0.64;
    const bool beat = (m_25_75.alpha_dec <= pred_alpha && m_25_75.eta_prv >= pred_eta);
    const bool pass = (m_25_75.alpha_dec <= 1.25 && m_25_75.eta_prv >= 0.55 && m_25_75.combined_eff >= 1.35);
    const char *verdict = beat ? "BEAT" : (pass ? "PASS" : "FALSIFIED");

    std::printf("PRE-REGISTERED HYPOTHESIS CHECK (GreenCtx 25/75, SMs %s):\n", m_25_75.sm_split.c_str());
    std::printf("  Predicted : alpha_dec = %.2fx, eta_prv = %.2fx  (Pass gate: alpha <= 1.25x, eta >= 0.55x, Eff >= 1.35x)\n",
                pred_alpha, pred_eta);
    std::printf("  Measured  : alpha_dec = %.3fx, eta_prv = %.3fx, Eff = %.3fx, Billed GPU-s Saved = %.1f%%\n",
                m_25_75.alpha_dec, m_25_75.eta_prv, m_25_75.combined_eff, m_25_75.gpu_s_saved_pct);
    std::printf("  VERDICT   : [%s]\n", verdict);
    std::printf("================================================================================\n");
  }

  // Cleanup
  CUDA_CK(cudaStreamDestroy(stream_dec_default));
  CUDA_CK(cudaStreamDestroy(stream_prv_default));
  CUDA_CK(cudaFree(buf.d_W));
  CUDA_CK(cudaFree(buf.d_x));
  CUDA_CK(cudaFree(buf.d_y));
  CUDA_CK(cudaFree(buf.d_ntt_work));
  CUDA_CK(cudaFree(buf.d_ntt_table));
  CUDA_CK(cudaFree(buf.d_tree_bottom));
  CUDA_CK(cudaFree(buf.d_tree_top));
  return 0;
}
