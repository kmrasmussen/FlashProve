// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Binary KV-cache checkpoint and BLAKE2b-256 hash chaining for incremental KV-Prove.
// Shared between cp_prove (CUDA) and cp_verify (C++).
#pragma once
#include "hash/blake2b_f.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace blk {

static constexpr char KV_CKPT_MAGIC[8] = {'K', 'V', 'P', 'R', 'V', '0', '0', '1'};
static constexpr size_t KV_HASH_BYTES = 32;

// Standard RFC 7693 BLAKE2b-256 (unkeyed, 32-byte digest) on host, matching Python
// hashlib.blake2b(data, digest_size=32) bit-for-bit.
inline void kv_blake2b_256_init(u64 h[8]) {
  h[0] = blake2b_IV0 ^ 0x01010020ULL; // fanout=1, depth=1, digest_len=32
  h[1] = blake2b_IV1;
  h[2] = blake2b_IV2;
  h[3] = blake2b_IV3;
  h[4] = blake2b_IV4;
  h[5] = blake2b_IV5;
  h[6] = blake2b_IV6;
  h[7] = blake2b_IV7;
}

struct KvBlake2b256 {
  u64 h[8];
  u8 buf[128];
  size_t buflen = 0;
  u64 t_low = 0;

  KvBlake2b256() {
    kv_blake2b_256_init(h);
    std::memset(buf, 0, sizeof(buf));
  }
  static inline u64 load64_le(const u8 *p) {
    u64 v = 0;
    for (int i = 0; i < 8; i++) v |= (u64)p[i] << (8 * i);
    return v;
  }
  void compress_block(const u8 blk_bytes[128], bool last) {
    u64 m[16];
    for (int i = 0; i < 16; i++) m[i] = load64_le(blk_bytes + 8 * i);
    Blake2bF::F(h, m, t_low, 0, last);
  }
  void update(const void *data, size_t len) {
    const u8 *p = static_cast<const u8 *>(data);
    while (len > 0) {
      if (buflen == 128) {
        t_low += 128;
        compress_block(buf, false);
        buflen = 0;
      }
      size_t take = 128 - buflen;
      if (take > len) take = len;
      std::memcpy(buf + buflen, p, take);
      buflen += take;
      p += take;
      len -= take;
    }
  }
  void update_u32(u32 v) {
    u8 b[4] = {(u8)(v & 0xff), (u8)((v >> 8) & 0xff), (u8)((v >> 16) & 0xff), (u8)((v >> 24) & 0xff)};
    update(b, 4);
  }
  void finish(u8 out[32]) {
    t_low += buflen;
    if (buflen < 128) std::memset(buf + buflen, 0, 128 - buflen);
    compress_block(buf, true);
    for (int i = 0; i < 4; i++) {
      for (int b = 0; b < 8; b++) out[8 * i + b] = (u8)((h[i] >> (8 * b)) & 0xff);
    }
  }
};

// Computes H_kv = BLAKE2b-256("kv-prove-state-v1" || L || dkv || P || K_bytes || V_bytes).
inline void kv_state_hash(u32 L, u32 dkv, u32 P, const int16_t *K, const int16_t *V, u8 out[32]) {
  static constexpr char DOMAIN[17] = {'k','v','-','p','r','o','v','e','-','s','t','a','t','e','-','v','1'};
  KvBlake2b256 h;
  h.update(DOMAIN, sizeof(DOMAIN));
  h.update_u32(L);
  h.update_u32(dkv);
  h.update_u32(P);
  const size_t nbytes = (size_t)L * P * dkv * sizeof(int16_t);
  if (nbytes > 0) {
    h.update(K, nbytes);
    h.update(V, nbytes);
  }
  h.finish(out);
}

struct KvCheckpoint {
  u32 L = 0;
  u32 dkv = 0;
  u32 P = 0;
  u8 H_kv[32] = {0};
  std::vector<int16_t> K; // [L][P][dkv]
  std::vector<int16_t> V; // [L][P][dkv]
};

inline bool kv_checkpoint_read(const std::string &path, KvCheckpoint &out, std::string &err) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) {
    err = "cannot open kv-in file: " + path;
    return false;
  }
  char magic[8];
  u32 hdr[4];
  u8 file_hash[32];
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, KV_CKPT_MAGIC, 8) != 0) {
    std::fclose(f);
    err = "kv-in bad magic";
    return false;
  }
  if (std::fread(hdr, 4, 4, f) != 4 || std::fread(file_hash, 1, 32, f) != 32) {
    std::fclose(f);
    err = "kv-in truncated header";
    return false;
  }
  out.L = hdr[0];
  out.dkv = hdr[1];
  out.P = hdr[2];
  const size_t n = (size_t)out.L * out.P * out.dkv;
  out.K.resize(n);
  out.V.resize(n);
  if (n > 0) {
    if (std::fread(out.K.data(), sizeof(int16_t), n, f) != n ||
        std::fread(out.V.data(), sizeof(int16_t), n, f) != n) {
      std::fclose(f);
      err = "kv-in truncated K/V payload";
      return false;
    }
  }
  std::fclose(f);
  u8 computed[32];
  kv_state_hash(out.L, out.dkv, out.P, out.K.data(), out.V.data(), computed);
  if (std::memcmp(computed, file_hash, 32) != 0) {
    err = "kv-in BLAKE2b hash mismatch (corrupted or tampered checkpoint)";
    return false;
  }
  std::memcpy(out.H_kv, file_hash, 32);
  return true;
}

inline bool kv_checkpoint_write(const std::string &path, KvCheckpoint &ckpt, std::string &err) {
  const size_t n = (size_t)ckpt.L * ckpt.P * ckpt.dkv;
  if (ckpt.K.size() != n || ckpt.V.size() != n) {
    err = "kv-out size mismatch";
    return false;
  }
  kv_state_hash(ckpt.L, ckpt.dkv, ckpt.P, ckpt.K.data(), ckpt.V.data(), ckpt.H_kv);
  FILE *f = std::fopen(path.c_str(), "wb");
  if (!f) {
    err = "cannot open kv-out file for write: " + path;
    return false;
  }
  u32 hdr[4] = {ckpt.L, ckpt.dkv, ckpt.P, 0u};
  bool ok = std::fwrite(KV_CKPT_MAGIC, 1, 8, f) == 8 &&
            std::fwrite(hdr, 4, 4, f) == 4 &&
            std::fwrite(ckpt.H_kv, 1, 32, f) == 32;
  if (ok && n > 0) {
    ok = std::fwrite(ckpt.K.data(), sizeof(int16_t), n, f) == n &&
         std::fwrite(ckpt.V.data(), sizeof(int16_t), n, f) == n;
  }
  std::fclose(f);
  if (!ok) {
    err = "kv-out write failed";
    return false;
  }
  return true;
}

inline std::vector<u8> kv_pack_first_bind(u64 pos_offset, const u8 H_kv_in[32]) {
  std::vector<u8> v(40);
  for (int b = 0; b < 8; b++) v[b] = (u8)((pos_offset >> (8 * b)) & 0xff);
  std::memcpy(v.data() + 8, H_kv_in, 32);
  return v;
}

inline std::vector<u8> kv_pack_second_bind(const u8 H_kv_out[32]) {
  return std::vector<u8>(H_kv_out, H_kv_out + 32);
}

inline bool kv_parse_hex32(const std::string &hex, u8 out[32]) {
  if (hex.size() != 64) return false;
  auto nyb = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  for (int i = 0; i < 32; i++) {
    int hi = nyb(hex[2 * i]), lo = nyb(hex[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = (u8)((hi << 4) | lo);
  }
  return true;
}

inline std::string kv_format_hex32(const u8 in[32]) {
  static constexpr char HEX[] = "0123456789abcdef";
  std::string s(64, '0');
  for (int i = 0; i < 32; i++) {
    s[2 * i] = HEX[(in[i] >> 4) & 0xf];
    s[2 * i + 1] = HEX[in[i] & 0xf];
  }
  return s;
}

} // namespace blk
