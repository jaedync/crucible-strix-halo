// Decode projections with F16 weights and up to 16 float rows (router gate, KDA f_a/g_a/beta, MLA index).
// One workgroup computes four outputs, one for each wave. The waves share the input tiles through LDS. The loads of the
// next tiles go out before the sums of the current ones, so a wave does not wait for memory once for each 512 bytes.
#pragma once

#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/cache_hints.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace crucible::glm5next {

// A tile is 256 input columns. A stage holds kTiles tiles for NT_CAP rows.
template <int NT_CAP>
struct Glm5NextF16Tiles {
  static_assert(NT_CAP == 1 || NT_CAP == 4 || NT_CAP == 8 || NT_CAP == 16);
  static constexpr int kTiles = NT_CAP <= 4 ? 4 : (NT_CAP == 8 ? 2 : 1);
  static constexpr int kVecs = kTiles * 64;
  static constexpr int kStride4 = kVecs + 1;  // one spare vector per row: no LDS bank conflicts between rows
  static constexpr int kShare = NT_CAP * kVecs / 128;
  static constexpr int kLdsVecs = NT_CAP * kStride4;

  // Adds the tiles of one weight row to acc in ascending order. A null w_row marks a wave without an output. Its sums
  // have no meaning. in_dim is a positive multiple of 256.
  __device__ __forceinline__ static void Sweep(const __half* w_row, const float* x, int in_dim, int nt, float4* s_x,
                                               int tid, float (&acc)[NT_CAP]) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int end = in_dim >> 8, lane = tid & 31;
    const uint32_t x_row = static_cast<uint32_t>(in_dim) * 4u, x_bytes = static_cast<uint32_t>(nt) * x_row;
    const uint64_t row = reinterpret_cast<uint64_t>(w_row);
    const uint32_t row_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(row));
    const uint32_t row_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(row >> 32));
    const auto* w_base = reinterpret_cast<const uint32_t*>((static_cast<uint64_t>(row_hi) << 32) | row_lo);
    const auto xr = StreamRsrc(reinterpret_cast<const uint32_t*>(x), x_bytes);
    const auto wr = StreamRsrc(w_base, w_base ? static_cast<uint32_t>(in_dim) * 2u : 0u);
    uint32_t x_at[kShare], lds_at[kShare];
#pragma unroll
    for (int q = 0; q < kShare; ++q) {
      const int idx = tid + q * 128, r = idx / kVecs, vec = idx % kVecs;
      x_at[q] = r < nt ? static_cast<uint32_t>(r) * x_row + static_cast<uint32_t>(vec) * 16u : x_bytes;
      lds_at[q] = static_cast<uint32_t>(r * kStride4 + vec);
    }
    U32x4 xs[kShare], ws[kTiles];
    auto load_x = [&](int tile) {
#pragma unroll
      for (int q = 0; q < kShare; ++q) xs[q] = LoadB128<kCacheDefault>(xr, x_at[q], tile * 1024);
    };
    auto load_w = [&](int j, int tile) {
      const int inside = tile + j < end ? tile + j : end - 1;
      ws[j] = LoadB128<kCacheSlcDlc>(wr, static_cast<uint32_t>(lane) * 16u, inside * 512);
    };
    load_x(0);
#pragma unroll
    for (int j = 0; j < kTiles; ++j) load_w(j, 0);
    for (int tile = 0; tile < end; tile += kTiles) {
      const bool more = tile + kTiles < end;
#pragma unroll
      for (int q = 0; q < kShare; ++q) *reinterpret_cast<U32x4*>(s_x + lds_at[q]) = xs[q];
      __builtin_amdgcn_sched_barrier(0);
      if (more) load_x(tile + kTiles);
      asm volatile("" ::: "memory");
      GemmGroupSync();
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        if (tile + j < end) Add(ws[j], s_x + j * 64 + (lane << 1), nt, acc);
        __builtin_amdgcn_sched_barrier(0);
        if (more) load_w(j, tile + kTiles);
        __builtin_amdgcn_sched_barrier(0);
      }
      asm volatile("" ::: "memory");
      GemmGroupSync();
    }
#endif
  }

 private:
  __device__ __forceinline__ static void Add(U32x4 w, const float4* s, int nt, float (&acc)[NT_CAP]) {
    const uint32_t bits[4] = {w.x, w.y, w.z, w.w};
    const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&bits[0]));
    const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&bits[1]));
    const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&bits[2]));
    const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&bits[3]));
#pragma unroll
    for (int i = 0; i < NT_CAP; ++i) {
      if (i >= nt) continue;
      const float4 u0 = s[i * kStride4], u1 = s[i * kStride4 + 1];
      acc[i] = fmaf(w01.x, u0.x, fmaf(w01.y, u0.y, fmaf(w23.x, u0.z, fmaf(w23.y, u0.w, acc[i]))));
      acc[i] = fmaf(w45.x, u1.x, fmaf(w45.y, u1.y, fmaf(w67.x, u1.z, fmaf(w67.y, u1.w, acc[i]))));
    }
  }
};

}  // namespace crucible::glm5next
