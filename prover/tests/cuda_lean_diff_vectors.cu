// Run #11 (Milestone 6-Diff): Real-Silicon CUDA <-> Lean Bit-for-Bit Differential Vector Generator.
// Runs on NVIDIA L4 (sm_89) using FlashProve's common/blake2b_f.h (f2b::F) and Goldilocks F_p /
// Ext3 = F_p[X]/(X^3 - 2) GPU kernels, emitting JSON vectors verified bit-for-bit by Lean 4 KVProve.
// Supports optional `--seed <uint64>` (default 0 reproduces the deterministic Run #11 edge-case suite;
// seed > 0 generates fresh randomized inputs via deterministic splitmix64 for multi-seed fuzzing).
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "common/blake2b_f.h"

using u64 = uint64_t;
using u8  = uint8_t;
constexpr u64 GL64_P = 0xFFFFFFFF00000001ULL;

struct Ext3 { u64 c0, c1, c2; };
struct Digest32 { u8 b[32]; };

__device__ __host__ __forceinline__ u64 gl_add(u64 a, u64 b) {
    unsigned __int128 s = (unsigned __int128)a + (unsigned __int128)b;
    if (s >= GL64_P) s -= GL64_P;
    return (u64)s;
}
__device__ __host__ __forceinline__ u64 gl_sub(u64 a, u64 b) {
    return (a >= b) ? (a - b) : (GL64_P - (b - a));
}
__device__ __host__ __forceinline__ u64 gl_mul(u64 a, u64 b) {
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    u64 lo = (u64)prod, hi = (u64)(prod >> 64);
    u64 hi_lo = hi & 0xFFFFFFFFULL, hi_hi = hi >> 32;
    u64 r = gl_sub(lo, hi_hi);
    u64 mid = (hi_lo << 32) - hi_lo; // hi_lo * (2^32 - 1) < p
    return gl_add(r, mid);
}
__device__ __host__ __forceinline__ Ext3 ext_add(Ext3 a, Ext3 b) {
    return {gl_add(a.c0, b.c0), gl_add(a.c1, b.c1), gl_add(a.c2, b.c2)};
}
__device__ __host__ __forceinline__ Ext3 ext_sub(Ext3 a, Ext3 b) {
    return {gl_sub(a.c0, b.c0), gl_sub(a.c1, b.c1), gl_sub(a.c2, b.c2)};
}
__device__ __host__ __forceinline__ Ext3 ext_mul(Ext3 a, Ext3 b) {
    u64 a0b0=gl_mul(a.c0,b.c0), a0b1=gl_mul(a.c0,b.c1), a1b0=gl_mul(a.c1,b.c0);
    u64 a0b2=gl_mul(a.c0,b.c2), a1b1=gl_mul(a.c1,b.c1), a2b0=gl_mul(a.c2,b.c0);
    u64 a1b2=gl_mul(a.c1,b.c2), a2b1=gl_mul(a.c2,b.c1), a2b2=gl_mul(a.c2,b.c2);
    u64 x3 = gl_add(a1b2, a2b1);
    u64 c0 = gl_add(a0b0, gl_add(x3, x3));
    u64 c1 = gl_add(gl_add(a0b1, a1b0), gl_add(a2b2, a2b2));
    u64 c2 = gl_add(gl_add(a0b2, a1b1), a2b0);
    return {c0, c1, c2};
}
__device__ __host__ __forceinline__ Ext3 fold_pair_e(Ext3 a, Ext3 b, Ext3 g) {
    return ext_add(a, ext_mul(g, ext_sub(b, a)));
}

// Standard RFC 7693 BLAKE2b-256 with personalization (<= 16 bytes), matching Fmt.blake2bF 32 empty pers msg
__device__ void gpu_blake2b_pers(const u8* pers, int pers_len, const u8* msg, int msg_len, u8 out[32]) {
    static constexpr u64 IV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    u64 h[8];
    for (int i = 0; i < 8; ++i) h[i] = IV[i];
    // Parameter block: outlen=32, keylen=0, fanout=1, depth=1 -> 0x01010020
    h[0] ^= 0x01010020ULL;
    // Personalization occupies bytes 48..63 of param block -> words h[6], h[7] little-endian
    u8 pbuf[16] = {};
    for (int i = 0; i < pers_len && i < 16; ++i) pbuf[i] = pers[i];
    u64 p6 = 0, p7 = 0;
    for (int i = 0; i < 8; ++i) {
        p6 |= ((u64)pbuf[i]) << (8 * i);
        p7 |= ((u64)pbuf[8 + i]) << (8 * i);
    }
    h[6] ^= p6;
    h[7] ^= p7;

    int offset = 0;
    if (msg_len == 0) {
        u64 m[16] = {};
        f2b::F(h, m, 0, 0, true);
    } else {
        while (offset < msg_len) {
            int chunk = msg_len - offset;
            bool last = (chunk <= 128);
            if (chunk > 128) chunk = 128;
            u8 blk[128] = {};
            for (int i = 0; i < chunk; ++i) blk[i] = msg[offset + i];
            u64 m[16];
            for (int i = 0; i < 16; ++i) {
                u64 w = 0;
                for (int j = 0; j < 8; ++j) w |= ((u64)blk[8 * i + j]) << (8 * j);
                m[i] = w;
            }
            offset += chunk;
            f2b::F(h, m, (u64)offset, 0, last);
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 8; ++j) out[8 * i + j] = (u8)((h[i] >> (8 * j)) & 0xFF);
    }
}

__global__ void k_test_fp(const u64* a, const u64* b, u64* out_add, u64* out_sub, u64* out_mul, int n) {
    int i = threadIdx.x;
    if (i < n) {
        out_add[i] = gl_add(a[i], b[i]);
        out_sub[i] = gl_sub(a[i], b[i]);
        out_mul[i] = gl_mul(a[i], b[i]);
    }
}

__global__ void k_test_ext3(const Ext3* a, const Ext3* b, const Ext3* g, Ext3* out_mul, Ext3* out_fold, int n) {
    int i = threadIdx.x;
    if (i < n) {
        out_mul[i]  = ext_mul(a[i], b[i]);
        out_fold[i] = fold_pair_e(a[i], b[i], g[i]);
    }
}

__global__ void k_test_mle(const Ext3* tbl_in, const Ext3* r, Ext3* out_val) {
    if (threadIdx.x != 0) return;
    Ext3 buf[16];
    for (int i = 0; i < 16; ++i) buf[i] = tbl_in[i];
    int len = 16;
    for (int rd = 0; rd < 4; ++rd) {
        for (int j = 0; j < len / 2; ++j) {
            buf[j] = fold_pair_e(buf[2 * j], buf[2 * j + 1], r[rd]);
        }
        len /= 2;
    }
    *out_val = buf[0];
}

__global__ void k_test_sumcheck_r0(const Ext3* P, const Ext3* Q, Ext3* out_g012) {
    if (threadIdx.x != 0) return;
    Ext3 g0 = {0,0,0}, g1 = {0,0,0}, g2 = {0,0,0};
    Ext3 two = {2,0,0};
    for (int j = 0; j < 8; ++j) {
        Ext3 p0 = P[2*j], p1 = P[2*j+1];
        Ext3 q0 = Q[2*j], q1 = Q[2*j+1];
        Ext3 p2 = fold_pair_e(p0, p1, two);
        Ext3 q2 = fold_pair_e(q0, q1, two);
        g0 = ext_add(g0, ext_mul(p0, q0));
        g1 = ext_add(g1, ext_mul(p1, q1));
        g2 = ext_add(g2, ext_mul(p2, q2));
    }
    out_g012[0] = g0; out_g012[1] = g1; out_g012[2] = g2;
}

__global__ void k_test_blake_and_merkle(
    const u8* init_msg, int init_msg_len,
    const u64* leaf_payloads,
    Digest32* out_hashes, Digest32* out_root, Digest32* out_path5) {
    if (threadIdx.x != 0) return;
    // 1. Named domain-separated hashes
    const char* p_init = "KVProve/Init";
    gpu_blake2b_pers((const u8*)p_init, 12, init_msg, init_msg_len, out_hashes[0].b);

    const char* p_seal = "KVProve/Seal";
    gpu_blake2b_pers((const u8*)p_seal, 12, out_hashes[0].b, 32, out_hashes[1].b);

    // 2. 16-leaf Merkle tree: leaf i has payload = 8-byte LE of leaf_payloads[i]
    // merkleHashLeaf i payload = blake2bHash "KVProve/Leaf" (u64ToLEBytes i ++ payload)
    const char* p_leaf = "KVProve/Leaf";
    const char* p_node = "KVProve/Node";
    Digest32 lvl[16];
    for (int i = 0; i < 16; ++i) {
        u8 buf[16];
        u64 idx = (u64)i;
        u64 pay = leaf_payloads[i];
        for (int j = 0; j < 8; ++j) {
            buf[j]     = (u8)((idx >> (8 * j)) & 0xFF);
            buf[8 + j] = (u8)((pay >> (8 * j)) & 0xFF);
        }
        gpu_blake2b_pers((const u8*)p_leaf, 12, buf, 16, lvl[i].b);
    }
    // Build 4 levels and record siblings for index 5 (binary 0101 -> sibs 4, 3, 0, 1)
    int idx = 5;
    int len = 16;
    for (int d = 0; d < 4; ++d) {
        int sib = (idx % 2 == 0) ? (idx + 1) : (idx - 1);
        out_path5[d] = lvl[sib];
        for (int j = 0; j < len / 2; ++j) {
            u8 pair[64];
            for (int k = 0; k < 32; ++k) {
                pair[k]      = lvl[2 * j].b[k];
                pair[32 + k] = lvl[2 * j + 1].b[k];
            }
            gpu_blake2b_pers((const u8*)p_node, 12, pair, 64, lvl[j].b);
        }
        idx /= 2;
        len /= 2;
    }
    *out_root = lvl[0];
}

static u64 sm64_next(u64& state) {
    u64 z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static u64 rng_fp(u64& state) {
    return sm64_next(state) % GL64_P;
}

static Ext3 rng_ext3(u64& state) {
    return {rng_fp(state), rng_fp(state), rng_fp(state)};
}

static void print_hex(const u8* b, int n) {
    putchar('"');
    for (int i = 0; i < n; ++i) printf("%02x", b[i]);
    putchar('"');
}

static void print_ext3(const Ext3& e) {
    printf("[%llu,%llu,%llu]",
           (unsigned long long)e.c0,
           (unsigned long long)e.c1,
           (unsigned long long)e.c2);
}

int main(int argc, char** argv) {
    u64 seed = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], nullptr, 10);
        } else if (strncmp(argv[i], "--seed=", 7) == 0) {
            seed = strtoull(argv[i] + 7, nullptr, 10);
        } else {
            fprintf(stderr, "Usage: %s [--seed <uint64>]\n", argv[0]);
            return 1;
        }
    }

    // Host inputs
    u64 ha[8], hb[8];
    Ext3 ea[4], eb[4], eg[4];
    Ext3 hP[16], hQ[16], hr[4];
    char init_msg[64];
    u64 leaf_payloads[16];

    if (seed == 0) {
        // Exact deterministic Run #11 edge-case vectors
        u64 def_ha[8] = {0, 1, GL64_P - 1, GL64_P - 2, 1ULL << 32, (1ULL << 32) - 1, 0x123456789abcdef1ULL, 0xfedcba9876543210ULL};
        u64 def_hb[8] = {0, GL64_P - 1, GL64_P - 1, 5, 1ULL << 32, GL64_P - 1, 0x0fedcba987654321ULL, 0x0123456789abcdefULL};
        for (int i = 0; i < 8; ++i) { ha[i] = def_ha[i]; hb[i] = def_hb[i]; }

        Ext3 def_ea[4] = {
            {1, 2, 3},
            {GL64_P - 1, GL64_P - 2, GL64_P - 3},
            {0x123456789abcdef1ULL, 0x23456789abcdef01ULL, 0x3456789abcdef012ULL},
            {1ULL << 32, (1ULL << 32) - 1, 0xdeadbeefcafebabeULL}
        };
        Ext3 def_eb[4] = {
            {4, 5, 6},
            {7, 8, 9},
            {0xfedcba9876543210ULL, 0xedcba9876543210fULL, 0xdcba9876543210feULL},
            {GL64_P - 1, 0, 1}
        };
        Ext3 def_eg[4] = {
            {10, 11, 12},
            {GL64_P - 1, 1, GL64_P - 2},
            {0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL, 0x3333333333333333ULL},
            {2, 3, 5}
        };
        for (int i = 0; i < 4; ++i) { ea[i] = def_ea[i]; eb[i] = def_eb[i]; eg[i] = def_eg[i]; hr[i] = def_eg[i]; }

        for (int i = 0; i < 16; ++i) {
            hP[i] = {(u64)(i + 1) * 1000003ULL, (u64)(i + 7) * 999983ULL, (u64)(i + 13) * 123457ULL};
            hQ[i] = {(u64)(17 - i) * 7654321ULL, (u64)(i + 3) * 111111ULL, (u64)(29 - i) * 65537ULL};
            leaf_payloads[i] = (u64)(1000 + i);
        }
        snprintf(init_msg, sizeof(init_msg), "M6-Diff-L4-Test");
    } else {
        // Deterministic splitmix64(seed) randomized fuzz vectors
        u64 rng = seed;
        for (int i = 0; i < 8; ++i) {
            ha[i] = rng_fp(rng);
            hb[i] = rng_fp(rng);
        }
        for (int i = 0; i < 4; ++i) {
            ea[i] = rng_ext3(rng);
            eb[i] = rng_ext3(rng);
            eg[i] = rng_ext3(rng);
        }
        for (int i = 0; i < 16; ++i) {
            hP[i] = rng_ext3(rng);
            hQ[i] = rng_ext3(rng);
        }
        for (int i = 0; i < 4; ++i) {
            hr[i] = rng_ext3(rng);
        }
        snprintf(init_msg, sizeof(init_msg), "M6-Diff-Seed-%llu", (unsigned long long)seed);
        for (int i = 0; i < 16; ++i) {
            leaf_payloads[i] = sm64_next(rng);
        }
    }
    int init_msg_len = (int)strlen(init_msg);

    // 1. F_p vectors
    u64 *da, *db, *dadd, *dsub, *dmul;
    cudaMalloc(&da, 64); cudaMalloc(&db, 64); cudaMalloc(&dadd, 64); cudaMalloc(&dsub, 64); cudaMalloc(&dmul, 64);
    cudaMemcpy(da, ha, 64, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, 64, cudaMemcpyHostToDevice);
    k_test_fp<<<1, 8>>>(da, db, dadd, dsub, dmul, 8);
    u64 hadd[8], hsub[8], hmul[8];
    cudaMemcpy(hadd, dadd, 64, cudaMemcpyDeviceToHost);
    cudaMemcpy(hsub, dsub, 64, cudaMemcpyDeviceToHost);
    cudaMemcpy(hmul, dmul, 64, cudaMemcpyDeviceToHost);

    // 2. Ext3 vectors
    Ext3 *dea, *deb, *deg, *demul, *defold;
    cudaMalloc(&dea, 4*sizeof(Ext3)); cudaMalloc(&deb, 4*sizeof(Ext3)); cudaMalloc(&deg, 4*sizeof(Ext3));
    cudaMalloc(&demul, 4*sizeof(Ext3)); cudaMalloc(&defold, 4*sizeof(Ext3));
    cudaMemcpy(dea, ea, 4*sizeof(Ext3), cudaMemcpyHostToDevice);
    cudaMemcpy(deb, eb, 4*sizeof(Ext3), cudaMemcpyHostToDevice);
    cudaMemcpy(deg, eg, 4*sizeof(Ext3), cudaMemcpyHostToDevice);
    k_test_ext3<<<1, 4>>>(dea, deb, deg, demul, defold, 4);
    Ext3 hemul[4], hefold[4];
    cudaMemcpy(hemul, demul, 4*sizeof(Ext3), cudaMemcpyDeviceToHost);
    cudaMemcpy(hefold, defold, 4*sizeof(Ext3), cudaMemcpyDeviceToHost);

    // 3. 16-element MLE + Sumcheck round-0
    Ext3 *dP, *dQ, *dr, *dmle, *dg012;
    cudaMalloc(&dP, 16*sizeof(Ext3)); cudaMalloc(&dQ, 16*sizeof(Ext3)); cudaMalloc(&dr, 4*sizeof(Ext3));
    cudaMalloc(&dmle, sizeof(Ext3)); cudaMalloc(&dg012, 3*sizeof(Ext3));
    cudaMemcpy(dP, hP, 16*sizeof(Ext3), cudaMemcpyHostToDevice);
    cudaMemcpy(dQ, hQ, 16*sizeof(Ext3), cudaMemcpyHostToDevice);
    cudaMemcpy(dr, hr, 4*sizeof(Ext3), cudaMemcpyHostToDevice);
    k_test_mle<<<1, 1>>>(dP, dr, dmle);
    k_test_sumcheck_r0<<<1, 1>>>(dP, dQ, dg012);
    Ext3 hmle, hg012[3];
    cudaMemcpy(&hmle, dmle, sizeof(Ext3), cudaMemcpyDeviceToHost);
    cudaMemcpy(hg012, dg012, 3*sizeof(Ext3), cudaMemcpyDeviceToHost);

    // 4. BLAKE2b + 16-leaf Merkle tree
    u8* d_init_msg;
    u64* d_leaf_payloads;
    Digest32 *dh, *droot, *dpath;
    cudaMalloc(&d_init_msg, (size_t)init_msg_len + 1);
    cudaMalloc(&d_leaf_payloads, 16*sizeof(u64));
    cudaMalloc(&dh, 2*sizeof(Digest32)); cudaMalloc(&droot, sizeof(Digest32)); cudaMalloc(&dpath, 4*sizeof(Digest32));
    cudaMemcpy(d_init_msg, init_msg, (size_t)init_msg_len + 1, cudaMemcpyHostToDevice);
    cudaMemcpy(d_leaf_payloads, leaf_payloads, 16*sizeof(u64), cudaMemcpyHostToDevice);
    k_test_blake_and_merkle<<<1, 1>>>(d_init_msg, init_msg_len, d_leaf_payloads, dh, droot, dpath);
    Digest32 hh[2], hroot, hpath[4];
    cudaMemcpy(hh, dh, 2*sizeof(Digest32), cudaMemcpyDeviceToHost);
    cudaMemcpy(&hroot, droot, sizeof(Digest32), cudaMemcpyDeviceToHost);
    cudaMemcpy(hpath, dpath, 4*sizeof(Digest32), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    // Emit complete self-contained JSON
    printf("{\n  \"gpu\": \"NVIDIA L4 (sm_89)\",\n");
    printf("  \"seed\": %llu,\n", (unsigned long long)seed);
    printf("  \"fp\": [\n");
    for (int i = 0; i < 8; ++i) {
        printf("    {\"a\": %llu, \"b\": %llu, \"add\": %llu, \"sub\": %llu, \"mul\": %llu}%s\n",
               (unsigned long long)ha[i], (unsigned long long)hb[i],
               (unsigned long long)hadd[i], (unsigned long long)hsub[i], (unsigned long long)hmul[i],
               i < 7 ? "," : "");
    }
    printf("  ],\n  \"ext3\": [\n");
    for (int i = 0; i < 4; ++i) {
        printf("    {\"a\": [%llu,%llu,%llu], \"b\": [%llu,%llu,%llu], \"g\": [%llu,%llu,%llu], \"mul\": [%llu,%llu,%llu], \"fold\": [%llu,%llu,%llu]}%s\n",
               (unsigned long long)ea[i].c0, (unsigned long long)ea[i].c1, (unsigned long long)ea[i].c2,
               (unsigned long long)eb[i].c0, (unsigned long long)eb[i].c1, (unsigned long long)eb[i].c2,
               (unsigned long long)eg[i].c0, (unsigned long long)eg[i].c1, (unsigned long long)eg[i].c2,
               (unsigned long long)hemul[i].c0, (unsigned long long)hemul[i].c1, (unsigned long long)hemul[i].c2,
               (unsigned long long)hefold[i].c0, (unsigned long long)hefold[i].c1, (unsigned long long)hefold[i].c2,
               i < 3 ? "," : "");
    }
    printf("  ],\n  \"P\": [");
    for (int i = 0; i < 16; ++i) { print_ext3(hP[i]); if (i < 15) printf(", "); }
    printf("],\n  \"Q\": [");
    for (int i = 0; i < 16; ++i) { print_ext3(hQ[i]); if (i < 15) printf(", "); }
    printf("],\n  \"r\": [");
    for (int i = 0; i < 4; ++i) { print_ext3(hr[i]); if (i < 3) printf(", "); }
    printf("],\n  \"mle_eval\": [%llu, %llu, %llu],\n",
           (unsigned long long)hmle.c0, (unsigned long long)hmle.c1, (unsigned long long)hmle.c2);
    printf("  \"sumcheck_r0\": [[%llu,%llu,%llu], [%llu,%llu,%llu], [%llu,%llu,%llu]],\n",
           (unsigned long long)hg012[0].c0, (unsigned long long)hg012[0].c1, (unsigned long long)hg012[0].c2,
           (unsigned long long)hg012[1].c0, (unsigned long long)hg012[1].c1, (unsigned long long)hg012[1].c2,
           (unsigned long long)hg012[2].c0, (unsigned long long)hg012[2].c1, (unsigned long long)hg012[2].c2);
    printf("  \"init_msg\": \"%s\",\n", init_msg);
    printf("  \"leaf_payloads\": [");
    for (int i = 0; i < 16; ++i) {
        printf("%llu%s", (unsigned long long)leaf_payloads[i], i < 15 ? ", " : "");
    }
    printf("],\n  \"blake2b_init\": "); print_hex(hh[0].b, 32); printf(",\n");
    printf("  \"blake2b_seal\": "); print_hex(hh[1].b, 32); printf(",\n");
    printf("  \"merkle16_root\": "); print_hex(hroot.b, 32); printf(",\n");
    printf("  \"merkle16_path5\": [");
    for (int d = 0; d < 4; ++d) { print_hex(hpath[d].b, 32); if (d < 3) printf(", "); }
    printf("]\n}\n");

    cudaFree(da); cudaFree(db); cudaFree(dadd); cudaFree(dsub); cudaFree(dmul);
    cudaFree(dea); cudaFree(deb); cudaFree(deg); cudaFree(demul); cudaFree(defold);
    cudaFree(dP); cudaFree(dQ); cudaFree(dr); cudaFree(dmle); cudaFree(dg012);
    cudaFree(d_init_msg); cudaFree(d_leaf_payloads); cudaFree(dh); cudaFree(droot); cudaFree(dpath);
    return 0;
}
