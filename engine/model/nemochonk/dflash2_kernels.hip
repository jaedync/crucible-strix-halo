// SPDX-License-Identifier: Apache-2.0
// Dedicated gfx1151 wave32 HIP compilation unit for NemoChonk DFlash 2 drafters:
//   - Coalesced tile-major Q4_G64, Q8_G64, and fast BF16 WMMA (RM=1,2,4) + exact BF16 GEMV
//   - EXL3 mul1 WHT-128 exact GEMV and streaming-load WMMA (RM=1,2,4)
//   - Zero-copy coalesced Q4 ScreenHead + fused wave-32 register Top-32 (full 262K / 64K / 32K + tail-prior)
//   - Batched multi-slot (C=1..8) DraftBlock, Fused QKV/GateUp, HIP-Graph-safe step kernels
//   - Adaptive per-step verify width M_t & confidence-gated tree pruning
//   - Wide-verify (M = 9..16) GDP/DSA tree helpers
// Compiled separately from nemochonk_backend.cc so every stock NemoChonk kernel keeps identical
// register counts, LDS, and zero scratch (verified by tools/kernel_regs.py compare --strict).
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "dflash2_gpu.h"
#include "../../exl3/exl3.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/common.h"
#include "../../gfx1151/prefill_wmma.h"
#include "../../layers/keyed_noise.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace crucible::nemochonk::dflash2_gpu {
namespace {

constexpr int kMaxHidden = kWidth;  // 3072 -> 12 floats per thread at 256 threads
constexpr int kNormPer = (kMaxHidden + 255) / 256;
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
using B16 = short __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float BlockSum256(float v, float* smem8) {
  v = crucible::WaveSum(v);
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) smem8[wave] = v;
  __syncthreads();
  const float t = lane < 8 ? smem8[lane] : 0.0f;
  return crucible::WaveSum(t);
}

__device__ __forceinline__ float SignedNibble(uint32_t word, int idx) {
  return float(int(word << (28 - idx * 4)) >> 28);
}

__device__ __forceinline__ float SignedByte(uint32_t word, int idx) {
  return float(int(word << (24 - idx * 8)) >> 24);
}

__device__ __forceinline__ bool BetterCand(float v, int id, float bv, int bid) {
  return v > bv || (v == bv && (bid < 0 || (id >= 0 && id < bid)));
}

// Inserts any active candidate beating lane 31 into a descending wave-32 sorted Top-32 register array.
__device__ __forceinline__ void InsertTop32Wave(float& tv, int& tid_reg, float cand_v, int cand_id, bool active,
                                                int lane) {
  const float min_v = __shfl(tv, 31);
  const int min_id = __shfl(tid_reg, 31);
  unsigned mask = __ballot(active && BetterCand(cand_v, cand_id, min_v, min_id));
  while (mask) {
    const int src = __ffs(mask) - 1;
    mask &= (mask - 1u);
    const float cv = __shfl(cand_v, src);
    const int cid = __shfl(cand_id, src);
    const float cur_min_v = __shfl(tv, 31);
    const int cur_min_id = __shfl(tid_reg, 31);
    if (!BetterCand(cv, cid, cur_min_v, cur_min_id)) continue;
    const unsigned ge_mask = __ballot(BetterCand(cv, cid, tv, tid_reg));
    const int ins = __ffs(ge_mask) - 1;
    const float prev_v = __shfl_up(tv, 1);
    const int prev_id = __shfl_up(tid_reg, 1);
    if (lane == ins) {
      tv = cv;
      tid_reg = cid;
    } else if (lane > ins) {
      tv = prev_v;
      tid_reg = prev_id;
    }
  }
}

// ---- Load-time Coalesced Tile-Major Packing (Q4_G64, Q8_G64, fast BF16) -----------------------
// Layout: [out_tile = out_dim/16][k_tile = in_dim/16][lane = 0..31] where lane = half*16 + lane16.
// Every wave reads one contiguous 128B (Q4), 256B (Q8), or 512B (BF16) burst with 0 wasted bytes!

template <bool Four>
__global__ void __launch_bounds__(32) PackG64TiledKernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ codes,
                                                         uint16_t* __restrict__ scales, int out_dim, int in_dim,
                                                         int* __restrict__ bad) {
  constexpr int limit = Four ? 7 : 127;
  const int g = int(blockIdx.x);
  const int row = int(blockIdx.y);
  const int lane = int(threadIdx.x);
  if (row >= out_dim) return;

  const size_t base = size_t(row) * size_t(in_dim) + size_t(g) * 64u + size_t(lane) * 2u;
  const float x = NemoDFlashBf16ToF32(src[base]);
  const float y = NemoDFlashBf16ToF32(src[base + 1u]);
  if (!isfinite(x) || !isfinite(y)) atomicExch(bad, 1);
  float peak = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
  for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
  const uint16_t sbits = NemoDFlashF32ToBf16(peak / float(limit));
  const float scale = NemoDFlashBf16ToF32(sbits);

  const int out_tile = row >> 4;
  const int lane16 = row & 15;
  const int GT = in_dim >> 6;
  const int KT = in_dim >> 4;
  if (lane == 0) {
    scales[(size_t(out_tile) * size_t(GT) + size_t(g)) * 16u + size_t(lane16)] = sbits;
  }
  const int qx = scale > 0.0f ? int(fminf(float(limit), fmaxf(float(-limit), rintf(x / scale)))) : 0;
  const int qy = scale > 0.0f ? int(fminf(float(limit), fmaxf(float(-limit), rintf(y / scale)))) : 0;

  const int sub = lane & 3;
  const int h = lane >> 2;  // 0..7 -> 4 sub-k-tiles x 2 halves
  const int k_tile = g * 4 + (h >> 1);
  const int half = h & 1;
  const size_t tile_idx = ((size_t(out_tile) * size_t(KT) + size_t(k_tile)) << 5) + size_t(half * 16 + lane16);

  if constexpr (Four) {
    const uint32_t byte = uint32_t((qx & 15) | ((qy & 15) << 4));
    const uint32_t b0 = byte;
    const uint32_t b1 = __shfl_xor(byte, 1);
    const uint32_t b2 = __shfl_xor(byte, 2);
    const uint32_t b3 = __shfl_xor(byte, 3);
    if (sub == 0) {
      reinterpret_cast<uint32_t*>(codes)[tile_idx] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
  } else {
    const uint32_t pair16 = uint32_t(uint8_t(int8_t(qx))) | (uint32_t(uint8_t(int8_t(qy))) << 8);
    const uint32_t p0 = pair16;
    const uint32_t p1 = __shfl_xor(pair16, 1);
    const uint32_t p2 = __shfl_xor(pair16, 2);
    const uint32_t p3 = __shfl_xor(pair16, 3);
    if (sub == 0) {
      reinterpret_cast<uint2*>(codes)[tile_idx] = make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));
    }
  }
}

__global__ void __launch_bounds__(32) PackBf16TiledKernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                                          int out_dim, int in_dim) {
  const int k_tile = int(blockIdx.x);
  const int out_tile = int(blockIdx.y);
  const int lane = int(threadIdx.x);
  const int half = lane >> 4;
  const int i = lane & 15;
  const int row = out_tile * 16 + i;
  const int k = k_tile * 16 + half * 8;
  const int KT = in_dim >> 4;
  if (row >= out_dim || k >= in_dim) return;
  const U32x4 v = *reinterpret_cast<const U32x4*>(src + size_t(row) * size_t(in_dim) + size_t(k));
  reinterpret_cast<U32x4*>(dst)[((size_t(out_tile) * size_t(KT) + size_t(k_tile)) << 5) + size_t(lane)] = v;
}

// ---- BF16 Exact GEMV, Row-Major BF16 WMMA, and Coalesced Tile-Major BF16/Q4/Q8 WMMA -----------

__global__ void __launch_bounds__(256) Bf16GemvKernel(const float* __restrict__ x, int rows,
                                                      const uint16_t* __restrict__ w, int out_dim, int in_dim,
                                                      float* __restrict__ out, int out_stride) {
  constexpr int kMaxR = 8;
  const int lane = threadIdx.x & 31;
  const int o = int(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (o >= out_dim) return;
  float acc[kMaxR] = {};
  const uint16_t* wr = w + size_t(o) * size_t(in_dim);
  const __amdgpu_buffer_rsrc_t wr_rsrc =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(wr), short(0), in_dim * 2, 0x31004000);
  for (int i = lane * 8; i < in_dim; i += 256) {
    const U32x4 raw = __builtin_amdgcn_raw_buffer_load_b128(wr_rsrc, uint32_t(i) * 2u, 0, 0);
    float wv[8];
    wv[0] = __uint_as_float(raw[0] << 16); wv[1] = __uint_as_float(raw[0] & 0xFFFF0000u);
    wv[2] = __uint_as_float(raw[1] << 16); wv[3] = __uint_as_float(raw[1] & 0xFFFF0000u);
    wv[4] = __uint_as_float(raw[2] << 16); wv[5] = __uint_as_float(raw[2] & 0xFFFF0000u);
    wv[6] = __uint_as_float(raw[3] << 16); wv[7] = __uint_as_float(raw[3] & 0xFFFF0000u);
#pragma unroll
    for (int r = 0; r < kMaxR; ++r) {
      if (r < rows) {
        const float4 xa = *reinterpret_cast<const float4*>(x + size_t(r) * in_dim + i);
        const float4 xb = *reinterpret_cast<const float4*>(x + size_t(r) * in_dim + i + 4);
        acc[r] = fmaf(xa.x, wv[0], fmaf(xa.y, wv[1], fmaf(xa.z, wv[2], fmaf(xa.w, wv[3], acc[r]))));
        acc[r] = fmaf(xb.x, wv[4], fmaf(xb.y, wv[5], fmaf(xb.z, wv[6], fmaf(xb.w, wv[7], acc[r]))));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kMaxR; ++r) {
    const float s = crucible::WaveSum(acc[r]);
    if (lane == 0 && r < rows) out[size_t(r) * out_stride + o] = NemoDFlashRoundBf16(s);
  }
}

template <int RM>
__global__ void __launch_bounds__(256) Bf16WmmaKernel(const float* __restrict__ x, int rows,
                                                      const uint16_t* __restrict__ w, int out_dim, int in_dim,
                                                      float* __restrict__ out, int out_stride) {
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, i = lane & 15;
  const int row0 = int(blockIdx.y) * (RM * 16), col = int(blockIdx.x) * 16 + i;
  const uint16_t* w_base = w + size_t(blockIdx.x * 16) * size_t(in_dim);
  const __amdgpu_buffer_rsrc_t w_rsrc =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(w_base), short(0), 16 * in_dim * 2, 0x31004000);
  const uint32_t w_row_off = uint32_t(i) * uint32_t(in_dim) * 2u;
  F8 acc[RM] = {};
  const int k0 = 16 * wave;
  if (k0 < in_dim) {
    U32x4 packed = __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, w_row_off + uint32_t(k0 + half * 8) * 2u, 0, 0);
    for (int k = k0; k < in_dim; k += 128) {
      const U32x4 cur_w = packed;
      const int k_next = k + 128;
      if (k_next < in_dim) {
        packed = __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, w_row_off + uint32_t(k_next + half * 8) * 2u, 0, 0);
      }
      B16 b = {};
      const uint32_t words[] = {cur_w[0], cur_w[1], cur_w[2], cur_w[3]};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned peer = __shfl_xor(words[j], 16);
        const unsigned lo = half ? peer : words[j], hi = half ? words[j] : peer;
        b[2 * j] = short(lo); b[2 * j + 1] = short(lo >> 16);
        b[2 * j + 8] = short(hi); b[2 * j + 9] = short(hi >> 16);
      }
#pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        const int r = row0 + rm * 16 + i;
        if (rm == 0 || row0 + rm * 16 < rows) {
          B16 a = {};
          if (r < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r) * in_dim + k);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float4 xv = x4[q];
              a[4 * q + 0] = short(NemoDFlashF32ToBf16(xv.x));
              a[4 * q + 1] = short(NemoDFlashF32ToBf16(xv.y));
              a[4 * q + 2] = short(NemoDFlashF32ToBf16(xv.z));
              a[4 * q + 3] = short(NemoDFlashF32ToBf16(xv.w));
            }
          }
          acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[rm]);
        }
      }
    }
  }
  __shared__ float partial[8][8][32];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    if (row0 + rm * 16 >= rows) break;
    if (rm > 0) __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) partial[wave][j][lane] = acc[rm][j];
    __syncthreads();
    const int r = row0 + rm * 16 + 2 * wave + half;
    if (r < rows && col < out_dim) {
      float sum = 0.0f;
#pragma unroll
      for (int p = 0; p < 8; ++p) sum += partial[p][wave][lane];
      out[size_t(r) * out_stride + col] = NemoDFlashRoundBf16(sum);
    }
  }
}

template <int RM>
__global__ void __launch_bounds__(256) Bf16WmmaTiledKernel(const float* __restrict__ x, int rows,
                                                           const uint16_t* __restrict__ w_tiled, int out_dim,
                                                           int in_dim, float* __restrict__ out, int out_stride) {
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, i = lane & 15;
  const int out_tile = int(blockIdx.x);
  const int row0 = int(blockIdx.y) * (RM * 16), col = out_tile * 16 + i;
  const int KT = in_dim >> 4;
  const U32x4* w_base = reinterpret_cast<const U32x4*>(w_tiled) + (size_t(out_tile) * size_t(KT) << 5);
  const auto w_rsrc = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(w_base), uint32_t(KT) * 512u);
  F8 acc[RM] = {};

  if (wave < KT) {
    U32x4 packed = __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, uint32_t((wave << 5) + lane) * 16u, 0, 4);
    for (int kt = wave; kt < KT; kt += 8) {
      const U32x4 cur_w = packed;
      const int kt_next = kt + 8;
      if (kt_next < KT) {
        packed = __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, uint32_t((kt_next << 5) + lane) * 16u, 0, 4);
      }
      B16 b = {};
      const uint32_t words[] = {cur_w[0], cur_w[1], cur_w[2], cur_w[3]};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned peer = __shfl_xor(words[j], 16);
        const unsigned lo = half ? peer : words[j], hi = half ? words[j] : peer;
        b[2 * j] = short(lo); b[2 * j + 1] = short(lo >> 16);
        b[2 * j + 8] = short(hi); b[2 * j + 9] = short(hi >> 16);
      }
      const int k = kt << 4;
#pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        const int r = row0 + rm * 16 + i;
        if (rm == 0 || row0 + rm * 16 < rows) {
          B16 a = {};
          if (r < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r) * in_dim + k);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float4 xv = x4[q];
              a[4 * q + 0] = short(__float_as_uint(xv.x) >> 16);
              a[4 * q + 1] = short(__float_as_uint(xv.y) >> 16);
              a[4 * q + 2] = short(__float_as_uint(xv.z) >> 16);
              a[4 * q + 3] = short(__float_as_uint(xv.w) >> 16);
            }
          }
          acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[rm]);
        }
      }
    }
  }
  __shared__ float partial[8][8][32];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    if (row0 + rm * 16 >= rows) break;
    if (rm > 0) __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) partial[wave][j][lane] = acc[rm][j];
    __syncthreads();
    const int r = row0 + rm * 16 + 2 * wave + half;
    if (r < rows && col < out_dim) {
      float sum = 0.0f;
#pragma unroll
      for (int p = 0; p < 8; ++p) sum += partial[p][wave][lane];
      out[size_t(r) * out_stride + col] = NemoDFlashRoundBf16(sum);
    }
  }
}

// Coalesced tile-major Q4_G64 / Q8_G64 WMMA (128B / 256B contiguous burst per wave, software-pipelined!).
template <bool Four, int RM>
__global__ void __launch_bounds__(256) G64WmmaTiledKernel(const float* __restrict__ x, int rows,
                                                          const uint8_t* __restrict__ codes,
                                                          const uint16_t* __restrict__ scales, int out_dim, int in_dim,
                                                          float* __restrict__ out, int out_stride) {
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, i = lane & 15;
  const int out_tile = int(blockIdx.x);
  const int row0 = int(blockIdx.y) * (RM * 16), col = out_tile * 16 + i;
  const int KT = in_dim >> 4;
  const int GT = in_dim >> 6;
  const uint16_t* sc_base = scales + size_t(out_tile) * size_t(GT) * 16u;
  F8 acc[RM] = {};

  if (wave < KT) {
    if constexpr (Four) {
      const uint32_t* c_base = reinterpret_cast<const uint32_t*>(codes) + (size_t(out_tile) * size_t(KT) << 5);
      const auto c_rsrc = crucible::StreamRsrc(c_base, uint32_t(KT) * 128u);
      uint32_t w_next = __builtin_amdgcn_raw_buffer_load_b32(c_rsrc, uint32_t((wave << 5) + lane) * 4u, 0, 4);
      uint16_t s_next = sc_base[size_t(wave >> 2) * 16u + size_t(i)];
      for (int kt = wave; kt < KT; kt += 8) {
        const uint32_t w32 = w_next;
        const float sc = NemoDFlashBf16ToF32(s_next);
        const int kt_next = kt + 8;
        if (kt_next < KT) {
          w_next = __builtin_amdgcn_raw_buffer_load_b32(c_rsrc, uint32_t((kt_next << 5) + lane) * 4u, 0, 4);
          s_next = sc_base[size_t(kt_next >> 2) * 16u + size_t(i)];
        }
        uint32_t packed_bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint16_t b0 = NemoDFlashF32ToBf16(SignedNibble(w32, 2 * j) * sc);
          const uint16_t b1 = NemoDFlashF32ToBf16(SignedNibble(w32, 2 * j + 1) * sc);
          packed_bf[j] = uint32_t(b0) | (uint32_t(b1) << 16);
        }
        B16 b = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const unsigned peer = __shfl_xor(packed_bf[j], 16);
          const unsigned lo = half ? peer : packed_bf[j], hi = half ? packed_bf[j] : peer;
          b[2 * j] = short(lo); b[2 * j + 1] = short(lo >> 16);
          b[2 * j + 8] = short(hi); b[2 * j + 9] = short(hi >> 16);
        }
        const int k = kt << 4;
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
          const int r = row0 + rm * 16 + i;
          if (rm == 0 || row0 + rm * 16 < rows) {
            B16 a = {};
            if (r < rows) {
              const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r) * in_dim + k);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float4 xv = x4[q];
                a[4 * q + 0] = short(__float_as_uint(xv.x) >> 16);
                a[4 * q + 1] = short(__float_as_uint(xv.y) >> 16);
                a[4 * q + 2] = short(__float_as_uint(xv.z) >> 16);
                a[4 * q + 3] = short(__float_as_uint(xv.w) >> 16);
              }
            }
            acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[rm]);
          }
        }
      }
    } else {
      using U32x2 = uint32_t __attribute__((ext_vector_type(2)));
      const uint32_t* c_base = reinterpret_cast<const uint32_t*>(codes) + (size_t(out_tile) * size_t(KT) << 6);
      const auto c_rsrc = crucible::StreamRsrc(c_base, uint32_t(KT) * 256u);
      U32x2 w_next = __builtin_amdgcn_raw_buffer_load_b64(c_rsrc, uint32_t((wave << 5) + lane) * 8u, 0, 4);
      uint16_t s_next = sc_base[size_t(wave >> 2) * 16u + size_t(i)];
      for (int kt = wave; kt < KT; kt += 8) {
        const U32x2 w64 = w_next;
        const float sc = NemoDFlashBf16ToF32(s_next);
        const int kt_next = kt + 8;
        if (kt_next < KT) {
          w_next = __builtin_amdgcn_raw_buffer_load_b64(c_rsrc, uint32_t((kt_next << 5) + lane) * 8u, 0, 4);
          s_next = sc_base[size_t(kt_next >> 2) * 16u + size_t(i)];
        }
        const uint32_t ws[2] = {w64[0], w64[1]};
        uint32_t packed_bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t ww = ws[j >> 1];
          const int sub = (j & 1) * 2;
          const uint16_t b0 = NemoDFlashF32ToBf16(SignedByte(ww, sub) * sc);
          const uint16_t b1 = NemoDFlashF32ToBf16(SignedByte(ww, sub + 1) * sc);
          packed_bf[j] = uint32_t(b0) | (uint32_t(b1) << 16);
        }
        B16 b = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const unsigned peer = __shfl_xor(packed_bf[j], 16);
          const unsigned lo = half ? peer : packed_bf[j], hi = half ? packed_bf[j] : peer;
          b[2 * j] = short(lo); b[2 * j + 1] = short(lo >> 16);
          b[2 * j + 8] = short(hi); b[2 * j + 9] = short(hi >> 16);
        }
        const int k = kt << 4;
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
          const int r = row0 + rm * 16 + i;
          if (rm == 0 || row0 + rm * 16 < rows) {
            B16 a = {};
            if (r < rows) {
              const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r) * in_dim + k);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float4 xv = x4[q];
                a[4 * q + 0] = short(__float_as_uint(xv.x) >> 16);
                a[4 * q + 1] = short(__float_as_uint(xv.y) >> 16);
                a[4 * q + 2] = short(__float_as_uint(xv.z) >> 16);
                a[4 * q + 3] = short(__float_as_uint(xv.w) >> 16);
              }
            }
            acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[rm]);
          }
        }
      }
    }
  }
  __shared__ float partial[8][8][32];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    if (row0 + rm * 16 >= rows) break;
    if (rm > 0) __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) partial[wave][j][lane] = acc[rm][j];
    __syncthreads();
    const int r = row0 + rm * 16 + 2 * wave + half;
    if (r < rows && col < out_dim) {
      float sum = 0.0f;
#pragma unroll
      for (int p = 0; p < 8; ++p) sum += partial[p][wave][lane];
      out[size_t(r) * out_stride + col] = NemoDFlashRoundBf16(sum);
    }
  }
}

// ---- Zero-Copy Coalesced Fused Q4 ScreenHead + Wave-32 Register Top-32 ------------------------
// Reads row-major Screen()->codes [vocab, width/2] in 100% coalesced 128B streaming bursts into
// double-buffered XOR-swizzled LDS, converts Q4 nibbles via hardware v_cvt_pkrtz_f16_f32, runs
// FP16 WMMA across RM*16 rows, and maintains wave-32 sorted Top-32 in registers (0 logit DRAM writes!).

__global__ void __launch_bounds__(256) Fp32ToF16Kernel(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                                       int total) {
  const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (i < total) {
    const float v = fmaxf(-65000.0f, fminf(65000.0f, src[i]));
    dst[i] = __half_as_ushort(__float2half_rn(v));
  }
}

__device__ __forceinline__ void UnpackQ4x16ToF16(uint2 raw, float sc, uint32_t p[8]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __half2 h0 = __float22half2_rn(make_float2(SignedNibble(raw.x, 2 * j) * sc,
                                                     SignedNibble(raw.x, 2 * j + 1) * sc));
    const __half2 h1 = __float22half2_rn(make_float2(SignedNibble(raw.y, 2 * j) * sc,
                                                     SignedNibble(raw.y, 2 * j + 1) * sc));
    p[j] = *reinterpret_cast<const uint32_t*>(&h0);
    p[j + 4] = *reinterpret_cast<const uint32_t*>(&h1);
  }
}

template <int RM>
__global__ void __launch_bounds__(256) FusedQ4ScreenTopKChunkKernel(
    const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales, int prefix_vocab, int width,
    const uint16_t* __restrict__ x_f16, int rows, int top_k, int prefix_chunks, int total_chunks, float out_mul,
    float softcap, int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) {
  __shared__ union {
    uint32_t b_tile[2][16][8][16];  // Double-buffered [buf][k_sub 0..15][dword 0..7][r16 ^ k_sub] = 16384 B
    float red[8][8][32];            // [wave 0..7][j 0..7][lane 0..31] = 8192 B
  } smem;

  const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, i = lane & 15;
  const int r16 = tid >> 4, c16 = tid & 15;
  const int ch = int(blockIdx.x);
  const int row0 = int(blockIdx.y) * (RM * 16);
  const int n_tiles = (prefix_vocab + 15) >> 4;
  const int tile_begin = (ch * n_tiles) / prefix_chunks;
  const int tile_end = ((ch + 1) * n_tiles) / prefix_chunks;
  const int code_stride = width >> 1;
  const int scale_stride = width >> 6;
  const int swz = r16 ^ c16;

  // Chunk-local streaming buffer resource (< 4 MB offset) keeps x_f16 hot in L1/L2 while streaming 402 MB codes.
  const int chunk_rows = max(0, min(prefix_vocab, tile_end << 4) - (tile_begin << 4));
  const uint8_t* chunk_codes = codes + size_t(tile_begin << 4) * size_t(code_stride);
  const auto codes_rsrc = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(chunk_codes),
                                               uint32_t(chunk_rows) * uint32_t(code_stride));

  float top_v0[RM], top_v1[RM];
  int top_id0[RM], top_id1[RM];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    top_v0[rm] = -INFINITY;
    top_v1[rm] = -INFINITY;
    top_id0[rm] = -1;
    top_id1[rm] = -1;
  }

  for (int tile = tile_begin; tile < tile_end; ++tile) {
    const int n0 = tile << 4;
    const int v_row = n0 + r16;
    const int local_row = (tile - tile_begin) * 16 + r16;
    const bool valid_row = v_row < prefix_vocab;
    const uint32_t row_byte_base = uint32_t(local_row) * uint32_t(code_stride);
    const size_t sc_row_base = size_t(v_row) * size_t(scale_stride);
    F8 acc[RM] = {};

    auto load_q4 = [&](int k0_arg, uint2& out_raw, float& out_sc) {
      const int k_c = k0_arg + (c16 << 4);
      if (valid_row && k_c < width) {
        const uint32_t off_b = row_byte_base + uint32_t(k_c >> 1);
        const auto raw2 = __builtin_amdgcn_raw_buffer_load_b64(codes_rsrc, off_b, 0, 4);
        out_raw = make_uint2(raw2[0], raw2[1]);
        out_sc = NemoDFlashBf16ToF32(scales[sc_row_base + size_t(k_c >> 6)]);
      } else {
        out_raw = make_uint2(0u, 0u);
        out_sc = 0.0f;
      }
    };

    // Prologue: load k0 = 0 into buffer 0.
    uint2 raw_cur;
    float sc_cur;
    load_q4(0, raw_cur, sc_cur);
    uint32_t p0[8];
    UnpackQ4x16ToF16(raw_cur, sc_cur, p0);
#pragma unroll
    for (int d = 0; d < 8; ++d) smem.b_tile[0][c16][d][swz] = p0[d];
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 < width; k0 += 256) {
      const int k_next = k0 + 256;
      uint2 raw_nxt = make_uint2(0u, 0u);
      float sc_nxt = 0.0f;
      if (k_next < width) load_q4(k_next, raw_nxt, sc_nxt);

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k_sub = wave * 2 + sub;
        const int k_cur = k0 + (k_sub << 4);
        if (k_cur < width) {
          crucible::GemmH16 b;
          uint32_t* bp = reinterpret_cast<uint32_t*>(&b);
          const int rswz = i ^ k_sub;
#pragma unroll
          for (int d = 0; d < 8; ++d) bp[d] = smem.b_tile[buf][k_sub][d][rswz];
#pragma unroll
          for (int rm = 0; rm < RM; ++rm) {
            const int r = row0 + rm * 16 + i;
            if (rm == 0 || row0 + rm * 16 < rows) {
              crucible::GemmH16 a = {};
              if (r < rows) {
                U32x4* ap = reinterpret_cast<U32x4*>(&a);
                const U32x4* xp = reinterpret_cast<const U32x4*>(x_f16 + size_t(r) * size_t(width) + size_t(k_cur));
                ap[0] = xp[0];
                ap[1] = xp[1];
              }
              acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rm]);
            }
          }
        }
      }

      if (k_next < width) {
        const int nxt_buf = buf ^ 1;
        uint32_t pn[8];
        UnpackQ4x16ToF16(raw_nxt, sc_nxt, pn);
#pragma unroll
        for (int d = 0; d < 8; ++d) smem.b_tile[nxt_buf][c16][d][swz] = pn[d];
        __syncthreads();
        buf = nxt_buf;
      }
    }
    __syncthreads();

    const int cand_id = n0 + i;
    const bool valid_col = cand_id < prefix_vocab;
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      if (row0 + rm * 16 >= rows) break;
      if (rm > 0) __syncthreads();
#pragma unroll
      for (int j = 0; j < 8; ++j) smem.red[wave][j][lane] = acc[rm][j];
      __syncthreads();
      float sum = 0.0f;
#pragma unroll
      for (int p = 0; p < 8; ++p) sum += smem.red[p][wave][lane];
      sum *= out_mul;
      if (softcap > 0.0f) sum = softcap * tanhf(sum / softcap);

      const int r_even = row0 + rm * 16 + 2 * wave;
      if (r_even < rows) {
        InsertTop32Wave(top_v0[rm], top_id0[rm], sum, cand_id, valid_col && (half == 0), lane);
      }
      if (r_even + 1 < rows) {
        InsertTop32Wave(top_v1[rm], top_id1[rm], sum, cand_id, valid_col && (half == 1), lane);
      }
    }
    __syncthreads();
  }

  if (lane < top_k) {
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      const int r_even = row0 + rm * 16 + 2 * wave;
      if (r_even < rows) {
        const size_t o0 = (size_t(r_even) * size_t(total_chunks) + size_t(ch)) * size_t(top_k) + size_t(lane);
        tmp_ids[o0] = top_id0[rm];
        tmp_vals[o0] = top_id0[rm] >= 0 ? top_v0[rm] : -INFINITY;
      }
      if (r_even + 1 < rows) {
        const size_t o1 = (size_t(r_even + 1) * size_t(total_chunks) + size_t(ch)) * size_t(top_k) + size_t(lane);
        tmp_ids[o1] = top_id1[rm];
        tmp_vals[o1] = top_id1[rm] >= 0 ? top_v1[rm] : -INFINITY;
      }
    }
  }
}

// Tail-prior screening chunks for band32/band64: picks top-1 per 32-token tail band from anchor target logits
// and scores only those selected rows via coalesced FP16 WMMA (40 WGs -> full 40-CU utilization!).
__global__ void __launch_bounds__(256) TailPriorQ4ScreenTopKChunkKernel(
    const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales, int prefix_vocab, int vocab, int width,
    const uint16_t* __restrict__ x_f16, int proposals_per_slot, int top_k, int prefix_chunks, int tail_chunks,
    float out_mul, float softcap, const BatchSlotDesc* __restrict__ descs, int* __restrict__ tmp_ids,
    float* __restrict__ tmp_vals) {
  __shared__ union {
    uint32_t b_tile[16][8][16];
    float red[8][8][32];
  } smem;
  __shared__ int sel_ids[16];

  const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, i = lane & 15;
  const int r16 = tid >> 4, c16 = tid & 15;
  const int ch_local = int(blockIdx.x);
  const int slot_idx = int(blockIdx.y);
  const int ch_out = prefix_chunks + ch_local;
  const int total_chunks = prefix_chunks + tail_chunks;
  const int row_base = slot_idx * proposals_per_slot;
  const float* prior = descs ? descs[slot_idx].prior : nullptr;

  float top_v0 = -INFINITY, top_v1 = -INFINITY;
  int top_id0 = -1, top_id1 = -1;

  if (prior != nullptr && vocab > prefix_vocab) {
    const int n_bands = (vocab - prefix_vocab) >> 5;
    const int band_begin = (ch_local * n_bands) / tail_chunks;
    const int band_end = ((ch_local + 1) * n_bands) / tail_chunks;
    const int code_stride = width >> 1;
    const int scale_stride = width >> 6;

    for (int b0 = band_begin; b0 < band_end; b0 += 16) {
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int idx16 = wave * 2 + pass;
        const int band = b0 + idx16;
        if (band < band_end) {
          const int tok = prefix_vocab + band * 32 + lane;
          float v = (tok < vocab) ? prior[tok] : -INFINITY;
          float peak = v;
#pragma unroll
          for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
          const unsigned m = __ballot(v == peak);
          const int win = m ? (__ffs(m) - 1) : 0;
          if (lane == 0) sel_ids[idx16] = prefix_vocab + band * 32 + win;
        } else if (lane == 0) {
          sel_ids[idx16] = -1;
        }
      }
      __syncthreads();

      F8 acc = {};
      for (int k0 = 0; k0 < width; k0 += 256) {
        const int v_row = sel_ids[r16];
        const int k_c = k0 + (c16 << 4);
        uint32_t p[8] = {};
        if (v_row >= 0 && v_row < vocab && k_c < width) {
          const uint2 raw = *reinterpret_cast<const uint2*>(
              codes + size_t(v_row) * size_t(code_stride) + size_t(k_c >> 1));
          const float sc = NemoDFlashBf16ToF32(scales[size_t(v_row) * size_t(scale_stride) + size_t(k_c >> 6)]);
          UnpackQ4x16ToF16(raw, sc, p);
        }
        const int swz = r16 ^ c16;
#pragma unroll
        for (int d = 0; d < 8; ++d) smem.b_tile[c16][d][swz] = p[d];
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int k_sub = wave * 2 + sub;
          const int k_cur = k0 + (k_sub << 4);
          if (k_cur < width) {
            crucible::GemmH16 b;
            uint32_t* bp = reinterpret_cast<uint32_t*>(&b);
            const int rswz = i ^ k_sub;
#pragma unroll
            for (int d = 0; d < 8; ++d) bp[d] = smem.b_tile[k_sub][d][rswz];
            crucible::GemmH16 a = {};
            if (i < proposals_per_slot) {
              U32x4* ap = reinterpret_cast<U32x4*>(&a);
              const U32x4* xp =
                  reinterpret_cast<const U32x4*>(x_f16 + size_t(row_base + i) * size_t(width) + size_t(k_cur));
              ap[0] = xp[0];
              ap[1] = xp[1];
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
          }
        }
        __syncthreads();
      }

#pragma unroll
      for (int j = 0; j < 8; ++j) smem.red[wave][j][lane] = acc[j];
      __syncthreads();
      float sum = 0.0f;
#pragma unroll
      for (int p = 0; p < 8; ++p) sum += smem.red[p][wave][lane];
      sum *= out_mul;
      if (softcap > 0.0f) sum = softcap * tanhf(sum / softcap);
      const int cid = sel_ids[i];
      const bool valid_col = cid >= 0;
      const int r_even = 2 * wave;
      if (r_even < proposals_per_slot) {
        InsertTop32Wave(top_v0, top_id0, sum, cid, valid_col && (half == 0), lane);
      }
      if (r_even + 1 < proposals_per_slot) {
        InsertTop32Wave(top_v1, top_id1, sum, cid, valid_col && (half == 1), lane);
      }
      __syncthreads();
    }
  }

  if (lane < top_k) {
    const int r_even = 2 * wave;
    if (r_even < proposals_per_slot) {
      const size_t o0 = (size_t(row_base + r_even) * size_t(total_chunks) + size_t(ch_out)) * size_t(top_k) +
                        size_t(lane);
      tmp_ids[o0] = top_id0;
      tmp_vals[o0] = top_id0 >= 0 ? top_v0 : -INFINITY;
    }
    if (r_even + 1 < proposals_per_slot) {
      const size_t o1 = (size_t(row_base + r_even + 1) * size_t(total_chunks) + size_t(ch_out)) * size_t(top_k) +
                        size_t(lane);
      tmp_ids[o1] = top_id1;
      tmp_vals[o1] = top_id1 >= 0 ? top_v1 : -INFINITY;
    }
  }
}

// ---- EXL3 mul1 WHT-128 input transform + exact GEMV + streaming-load 16/32/64-row WMMA --------

__global__ void __launch_bounds__(256) Exl3WhtInKernel(const float* __restrict__ x, const __half* __restrict__ suh,
                                                       int in_dim, int rows, __half* __restrict__ xh) {
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int c0 = int(blockIdx.x) * 128;
  const int r = int(blockIdx.y) * 8 + w;
  if (r >= rows) return;
  __half s_in[4];
  crucible::LinScaleLane(suh, c0 + lane * 4, s_in);
  float v[4];
  crucible::LinInLane(x + size_t(r) * in_dim + c0 + lane * 4, s_in, v);
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  const H4 h4 = {(_Float16)(v[0] * crucible::kHadNorm), (_Float16)(v[1] * crucible::kHadNorm),
                 (_Float16)(v[2] * crucible::kHadNorm), (_Float16)(v[3] * crucible::kHadNorm)};
  *reinterpret_cast<H4*>(xh + size_t(r) * in_dim + c0 + lane * 4) = h4;
}

template <int K>
__global__ void __launch_bounds__(256) Exl3GemvKernel(const uint32_t* __restrict__ tiles,
                                                      const __half* __restrict__ svh,
                                                      const __half* __restrict__ xh, int in_dim, int out_dim,
                                                      int out_stride, int rows, float* __restrict__ dst) {
  constexpr int kMaxR = 4;
  constexpr int T = crucible::TileDwords(K);
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int blk = int(blockIdx.x), r0 = int(blockIdx.y) * kMaxR;
  const int r_live = min(kMaxR, rows - r0);
  if (r_live <= 0) return;
  const int A = in_dim >> 4;
  const int b_tile = blk * 8 + w;
  const crucible::LaneWindow<K> win(lane);
  const int o0 = win.d0;
  const int o1 = (o0 + 1 < T) ? (o0 + 1) : (o0 + 1 - T);
  const int o2 = (o0 + 2 < T) ? (o0 + 2) : (o0 + 2 - T);
  const uint32_t* col_base = tiles + size_t(b_tile) * size_t(A) * size_t(T);

  float acc0[kMaxR] = {};
  float acc8[kMaxR] = {};
  const int r_in = 2 * (lane & 3);
  const int c_sub = lane >> 2;  // 0..7 -> owns columns c_sub and c_sub + 8
  for (int a = 0; a < A; ++a) {
    const uint32_t* tp = col_base + size_t(a) * size_t(T);
    const uint32_t w0 = tp[o0];
    const uint32_t w1 = tp[o1];
    const uint32_t w2 = (K >= 5) ? tp[o2] : 0u;
    __half2 p[4];
    crucible::DecodeLane<K, crucible::kMulTrue16>(w0, w1, w2, win.shift, p);
    const float2 p0 = __half22float2(p[0]);
    const float2 p1 = __half22float2(p[1]);
    const float2 p2 = __half22float2(p[2]);
    const float2 p3 = __half22float2(p[3]);
#pragma unroll
    for (int r = 0; r < kMaxR; ++r) {
      if (r < r_live) {
        const __half* xr = xh + size_t(r0 + r) * in_dim + a * 16;
        const float2 xlo = __half22float2(*reinterpret_cast<const __half2*>(xr + r_in));
        const float2 xhi = __half22float2(*reinterpret_cast<const __half2*>(xr + r_in + 8));
        acc0[r] = fmaf(p0.x, xlo.x, fmaf(p0.y, xlo.y, fmaf(p1.x, xhi.x, fmaf(p1.y, xhi.y, acc0[r]))));
        acc8[r] = fmaf(p2.x, xlo.x, fmaf(p2.y, xlo.y, fmaf(p3.x, xhi.x, fmaf(p3.y, xhi.y, acc8[r]))));
      }
    }
  }

  __shared__ float out_tile[kMaxR][128];
#pragma unroll
  for (int r = 0; r < kMaxR; ++r) {
    if (r < r_live) {
      float s0 = acc0[r], s8 = acc8[r];
      s0 += __shfl_xor(s0, 1);
      s0 += __shfl_xor(s0, 2);
      s8 += __shfl_xor(s8, 1);
      s8 += __shfl_xor(s8, 2);
      if ((lane & 3) == 0) {
        out_tile[r][w * 16 + c_sub] = s0;
        out_tile[r][w * 16 + c_sub + 8] = s8;
      }
    }
  }
  __syncthreads();
  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(svh, oc0, sv_h);
  if (w < r_live) {
    float v[4];
    crucible::LinOutLane(&out_tile[w][lane * 4], sv_h, v);
    float* d = dst + size_t(r0 + w) * out_stride + oc0;
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = NemoDFlashRoundBf16(v[i]);
  }
}

template <int RM>
union Exl3WmmaSmem {
  __half xs[RM * 16][128];
  float out_tile[16][132];
};

__device__ __forceinline__ int Exl3OutCol(int row, int col) { return col + (row & 3); }

template <int RM, int K>
__global__ void __launch_bounds__(256) Exl3WmmaKernel(const uint32_t* __restrict__ tiles,
                                                      const __half* __restrict__ svh,
                                                      const __half* __restrict__ xh_base, int in_dim, int out_dim,
                                                      int out_stride, int rows_total, float* __restrict__ dst_base) {
  __shared__ __align__(16) Exl3WmmaSmem<RM> smem;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, row16 = lane & 15;
  const int blk = int(blockIdx.x);
  const int r0 = int(blockIdx.y) * (RM * 16);
  const int rows = min(RM * 16, rows_total - r0);
  if (rows <= 0) return;

  const __half* src_xh = xh_base + size_t(r0) * size_t(in_dim);
  float* dst = dst_base + size_t(r0) * size_t(out_stride);
  const int A = in_dim >> 4;
  const int b_tile = blk * 8 + w;
  constexpr int T = crucible::TileDwords(K);
  const crucible::LaneWindow<K> win(lane);
  const uint32_t o0 = uint32_t(win.d0) * 4u;
  const uint32_t o1 = uint32_t((win.d0 + 1 < T) ? (win.d0 + 1) : (win.d0 + 1 - T)) * 4u;
  const uint32_t o2 = uint32_t((win.d0 + 2 < T) ? (win.d0 + 2) : (win.d0 + 2 - T)) * 4u;
  const uint32_t* col_base = tiles + size_t(b_tile) * size_t(A) * size_t(T);
  const auto tile_rsrc = crucible::StreamRsrc(col_base, uint32_t(A) * uint32_t(T) * 4u);

  const int r_in = tid >> 4, c8 = tid & 15, r_sw = row16 & 7;
  crucible::GemmF8 acc[RM] = {};

  for (int c0 = 0; c0 < in_dim; c0 += 128) {
    for (int r = r_in; r < rows; r += 16) {
      *reinterpret_cast<U32x4*>(&smem.xs[r][(c8 ^ (r & 7)) * 8]) =
          *reinterpret_cast<const U32x4*>(src_xh + size_t(r) * in_dim + c0 + c8 * 8);
    }
    __syncthreads();
    const int a_base = c0 >> 4;
    auto load = [&](int a_idx, uint32_t& lw0, uint32_t& lw1, uint32_t& lw2) {
      const uint32_t base_b = uint32_t(a_idx) * uint32_t(T) * 4u;
      lw0 = __builtin_amdgcn_raw_buffer_load_b32(tile_rsrc, base_b + o0, 0, 4);
      lw1 = __builtin_amdgcn_raw_buffer_load_b32(tile_rsrc, base_b + o1, 0, 4);
      lw2 = (K >= 5) ? __builtin_amdgcn_raw_buffer_load_b32(tile_rsrc, base_b + o2, 0, 4) : 0u;
    };
    uint32_t w0, w1, w2;
    load(a_base, w0, w1, w2);
#pragma unroll 1
    for (int sub_a = 0; sub_a < 8; ++sub_a) {
      uint32_t nw0 = 0u, nw1 = 0u, nw2 = 0u;
      if (sub_a + 1 < 8) load(a_base + sub_a + 1, nw0, nw1, nw2);
      __half2 p[4];
      crucible::DecodeLane<K, crucible::kMulTrue16>(w0, w1, w2, win.shift, p);
      const crucible::GemmH16 bw = crucible::GemmBFragment<false>(p, nullptr, lane);
      const int k_c0 = sub_a * 2;
      const int off0 = (k_c0 ^ r_sw) * 8;
      const int off1 = ((k_c0 + 1) ^ r_sw) * 8;
#pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        if (rm == 0 || rows > rm * 16) {
          const int rr = rm * 16 + row16;
          crucible::GemmH16 af = {};
          if (rr < rows) {
            U32x4* ap = reinterpret_cast<U32x4*>(&af);
            ap[0] = *reinterpret_cast<const U32x4*>(&smem.xs[rr][off0]);
            ap[1] = *reinterpret_cast<const U32x4*>(&smem.xs[rr][off1]);
          }
          acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bw, acc[rm]);
        }
      }
      w0 = nw0;
      w1 = nw1;
      w2 = nw2;
    }
    __syncthreads();
  }

  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(svh, oc0, sv_h);
#pragma unroll
  for (int h = 0; h < RM; ++h) {
    const int r_base = h * 16;
    if (r_base >= rows) break;
    if (h > 0) __syncthreads();
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = crucible::prefill::FragmentRow(z);
      smem.out_tile[row][Exl3OutCol(row, w * 16 + row16)] = acc[h][z];
    }
    __syncthreads();
    const int n_h = min(16, rows - r_base);
    for (int r = w; r < n_h; r += 8) {
      float v[4];
      crucible::LinOutLane(&smem.out_tile[r][Exl3OutCol(r, lane * 4)], sv_h, v);
      float* d = dst + size_t(r_base + r) * out_stride + oc0;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = NemoDFlashRoundBf16(v[i]);
    }
  }
}

// ---- Tap scatter / gather, Batched RMSNorm, Conv, RoPE, SWA/Full GQA --------------------------

__global__ void __launch_bounds__(256) ScatterTapKernel(const float* __restrict__ src_fp32,
                                                        uint16_t* __restrict__ dst_taps_bf16, int rows, int width,
                                                        int num_taps, int tap_slot, int dst_row_offset) {
  const int r = int(blockIdx.y);
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (r >= rows || c >= width) return;
  const size_t dst_off =
      (size_t(dst_row_offset + r) * size_t(num_taps) + size_t(tap_slot)) * size_t(width) + size_t(c);
  dst_taps_bf16[dst_off] = NemoDFlashF32ToBf16(src_fp32[size_t(r) * size_t(width) + size_t(c)]);
}

__global__ void __launch_bounds__(256) TapsBf16ToFp32Kernel(const uint16_t* __restrict__ src_bf16,
                                                            float* __restrict__ dst_fp32, int total_elems) {
  const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (i < total_elems) dst_fp32[i] = NemoDFlashBf16ToF32(src_bf16[i]);
}

__global__ void __launch_bounds__(256) GatherTapsBf16ToFp32Kernel(const uint16_t* __restrict__ src_bf16,
                                                                  int src_row_offset,
                                                                  const int* __restrict__ row_indices,
                                                                  float* __restrict__ dst_fp32, int count,
                                                                  int feat_width) {
  const int r = int(blockIdx.y);
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (r >= count || c >= feat_width) return;
  const int src_r = src_row_offset + row_indices[r];
  dst_fp32[size_t(r) * size_t(feat_width) + size_t(c)] =
      NemoDFlashBf16ToF32(src_bf16[size_t(src_r) * size_t(feat_width) + size_t(c)]);
}

__global__ void __launch_bounds__(256) EmbedInitNormBatchKernel(const uint16_t* __restrict__ emb_table,
                                                                const BatchSlotDesc* __restrict__ descs,
                                                                int mask_token, const uint16_t* __restrict__ norm_w,
                                                                int d, int block_size, float eps,
                                                                float* __restrict__ residual,
                                                                float* __restrict__ h_out) {
  __shared__ float smem[8];
  const int r = int(blockIdx.x);
  const int slot = int(blockIdx.y);
  const int row_idx = slot * block_size + r;
  const int tok = (r == 0) ? descs[slot].anchor_token : mask_token;
  const uint16_t* row = emb_table + size_t(tok) * size_t(d);
  float vals[kNormPer];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    vals[k] = 0.0f;
    if (c < d) {
      const float v = NemoDFlashBf16ToF32(row[c]);
      residual[size_t(row_idx) * d + c] = v;
      vals[k] = v;
      ss += v * v;
    }
  }
  const float inv = rsqrtf(BlockSum256(ss, smem) / float(d) + eps);
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    if (c < d) h_out[size_t(row_idx) * d + c] = NemoDFlashRoundBf16(vals[k] * inv * NemoDFlashBf16ToF32(norm_w[c]));
  }
}

__global__ void __launch_bounds__(256) RmsNormKernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                     int d, float eps, float* __restrict__ y) {
  __shared__ float smem[8];
  const float* xr = x + size_t(blockIdx.x) * d;
  float vals[kNormPer];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    vals[k] = (c < d) ? xr[c] : 0.0f;
    ss += vals[k] * vals[k];
  }
  const float inv = rsqrtf(BlockSum256(ss, smem) / float(d) + eps);
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    if (c < d) y[size_t(blockIdx.x) * d + c] = NemoDFlashRoundBf16(vals[k] * inv * NemoDFlashBf16ToF32(w[c]));
  }
}

__global__ void __launch_bounds__(256) ConvBatchKernel(const float* __restrict__ x, const float* __restrict__ proj,
                                                       const uint16_t* __restrict__ base, int side, int d,
                                                       int block_size, int taps, int group_size,
                                                       float* __restrict__ y) {
  const int t = int(blockIdx.y), slot = int(blockIdx.z);
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (c >= d) return;
  const int r0 = slot * block_size;
  const int row = r0 + t;
  const int groups = d / group_size, nc = 2 * taps * groups, grp = c / group_size;
  float acc = 0.0f;
  for (int tap = 0; tap < taps && tap <= t; ++tap) {
    const float delta = NemoDFlashRoundBf16(proj[size_t(row) * nc + size_t(side * taps * groups + tap * groups + grp)]);
    acc += (NemoDFlashBf16ToF32(base[size_t(side * taps + tap) * d + c]) + delta) * x[size_t(row - tap) * d + c];
  }
  y[size_t(row) * d + c] = NemoDFlashRoundBf16(acc);
}

__global__ void __launch_bounds__(256) ConvFinishAddNormBatchKernel(
    const float* __restrict__ x, const float* __restrict__ proj, const uint16_t* __restrict__ base,
    float* __restrict__ residual, const uint16_t* __restrict__ norm_w, int d, int block_size, int taps, int group_size,
    float eps, int row_begin, float* __restrict__ y_norm) {
  __shared__ float smem[8];
  const int local_out = int(blockIdx.x);
  const int slot = int(blockIdx.y);
  const int t = local_out + row_begin;
  const int row = slot * block_size + t;
  const int out_stride_rows = block_size - row_begin;
  const int out_row = slot * out_stride_rows + local_out;
  const int groups = d / group_size, nc = 2 * taps * groups;
  float vals[kNormPer];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    vals[k] = 0.0f;
    if (c < d) {
      const int grp = c / group_size;
      float acc = 0.0f;
      for (int tap = 0; tap < taps && tap <= t; ++tap) {
        const float delta = NemoDFlashRoundBf16(proj[size_t(row) * nc + size_t(taps * groups + tap * groups + grp)]);
        acc += (NemoDFlashBf16ToF32(base[size_t(taps + tap) * d + c]) + delta) * x[size_t(row - tap) * d + c];
      }
      const float s = NemoDFlashRoundBf16(NemoDFlashRoundBf16(acc) + residual[size_t(row) * d + c]);
      residual[size_t(row) * d + c] = s;
      vals[k] = s;
      ss += s * s;
    }
  }
  const float inv = rsqrtf(BlockSum256(ss, smem) / float(d) + eps);
#pragma unroll
  for (int k = 0; k < kNormPer; ++k) {
    const int c = k * 256 + int(threadIdx.x);
    if (c < d) y_norm[size_t(out_row) * d + c] = NemoDFlashRoundBf16(vals[k] * inv * NemoDFlashBf16ToF32(norm_w[c]));
  }
}

__device__ __forceinline__ void HeadNormOptionalRopeDev(float& a, float& b, bool live, const uint16_t* nw, int i,
                                                        int half, int head_dim, float eps, float theta, int pos,
                                                        bool apply_rope, float* smem2) {
  float ss = live ? a * a + b * b : 0.0f;
  ss = crucible::WaveSum(ss);
  if ((threadIdx.x & 31) == 0) smem2[threadIdx.x >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((smem2[0] + smem2[1]) / float(head_dim) + eps);
  if (!live) return;
  const float na = a * inv * NemoDFlashBf16ToF32(nw[i]);
  const float nb = b * inv * NemoDFlashBf16ToF32(nw[i + half]);
  if (!apply_rope) {
    a = na;
    b = nb;
    return;
  }
  const float inv_freq = 1.0f / powf(theta, float(2 * i) / float(head_dim));
  const float ang = float(pos) * inv_freq;
  const float cs = cosf(ang), sn = sinf(ang);
  a = na * cs - nb * sn;
  b = nb * cs + na * sn;
}

__global__ void __launch_bounds__(64) BlockQkNormRopeBatchKernel(float* __restrict__ qkv, int qkv_stride,
                                                                 const uint16_t* __restrict__ qn,
                                                                 const uint16_t* __restrict__ kn, int q_heads,
                                                                 int kv_heads, int head_dim, int block_size, float eps,
                                                                 float theta, const BatchSlotDesc* __restrict__ descs,
                                                                 bool apply_rope) {
  __shared__ float smem[2];
  const int bh = int(blockIdx.x), r = int(blockIdx.y), slot = int(blockIdx.z);
  const int i = int(threadIdx.x), half = head_dim / 2;
  const int row = slot * block_size + r;
  const bool is_k = bh >= q_heads;
  const int h = is_k ? bh - q_heads : bh;
  const int q_dim = q_heads * head_dim;
  float* p = qkv + size_t(row) * size_t(qkv_stride) + size_t(is_k ? (q_dim + h * head_dim) : (h * head_dim));
  const bool live = i < half;
  float a = live ? p[i] : 0.0f, b = live ? p[i + half] : 0.0f;
  const int pos = descs[slot].pos + r;
  HeadNormOptionalRopeDev(a, b, live, is_k ? kn : qn, i, half, head_dim, eps, theta, pos, apply_rope, smem);
  if (live) {
    p[i] = NemoDFlashRoundBf16(a);
    p[i + half] = NemoDFlashRoundBf16(b);
  }
}

__global__ void __launch_bounds__(64) CtxKvWriteKernel(const float* __restrict__ kv_in, int kv_stride,
                                                       const uint16_t* __restrict__ kn, int kv_heads, int head_dim,
                                                       float eps, float theta, int window, int pos0, bool apply_rope,
                                                       uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring) {
  __shared__ float smem[2];
  if (int(blockIdx.y) < int(gridDim.y) - window) return;
  const int h = int(blockIdx.x), r = int(blockIdx.y), i = int(threadIdx.x), half = head_dim / 2;
  const int kvd = kv_heads * head_dim;
  const bool live = i < half;
  const float* kr = kv_in + size_t(r) * size_t(kv_stride) + size_t(h) * head_dim;
  const float* vr = kv_in + size_t(r) * size_t(kv_stride) + size_t(kvd) + size_t(h) * head_dim;
  float a = live ? kr[i] : 0.0f, b = live ? kr[i + half] : 0.0f;
  const int pos = pos0 + r;
  HeadNormOptionalRopeDev(a, b, live, kn, i, half, head_dim, eps, theta, pos, apply_rope, smem);
  if (!live) return;
  const size_t off = size_t(pos % window) * kvd + size_t(h) * head_dim;
  k_ring[off + i] = NemoDFlashF32ToBf16(a);
  k_ring[off + i + half] = NemoDFlashF32ToBf16(b);
  v_ring[off + i] = NemoDFlashF32ToBf16(vr[i]);
  v_ring[off + i + half] = NemoDFlashF32ToBf16(vr[i + half]);
}

// Cooperative FlashAttention-style block attention: 8 waves/WG (8 query rows sharing 1 KV head),
// cooperatively loading 16 KV tokens per tile via coalesced 256B U32x4 bursts into 8 KiB LDS (20-30x faster!).
__global__ void __launch_bounds__(256) BlockAttnBatchKernel(const float* __restrict__ qkv, int qkv_stride,
                                                            const BatchSlotDesc* __restrict__ descs, int layer,
                                                            int q_heads, int kv_heads, int head_dim, int block_size,
                                                            int window, bool is_causal, float* __restrict__ out) {
  __shared__ uint16_t k_lds[16][128];
  __shared__ uint16_t v_lds[16][128];

  const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int t_tok = tid >> 4, t_seg = tid & 15;
  const int qh = int(blockIdx.x), r_base = int(blockIdx.y) * 8, slot = int(blockIdx.z);
  const int r = r_base + wave;
  const bool row_live = (r < block_size);
  const int kvh = qh / (q_heads / kv_heads), kvd = kv_heads * head_dim, q_dim = q_heads * head_dim;
  const int per = head_dim >> 5;  // 1..4
  const float scale = rsqrtf(float(head_dim));
  const int row0 = slot * block_size;
  const int row = row0 + r;

  const auto& desc = descs[slot];
  const uint16_t* k_ring = desc.k_ring[layer];
  const uint16_t* v_ring = desc.v_ring[layer];
  const int pos = desc.pos;
  const int ctx_rows = desc.ctx_rows[layer];

  float qv[4] = {}, acc[4] = {};
  if (row_live) {
    const float* qp = qkv + size_t(row) * size_t(qkv_stride) + size_t(qh) * head_dim + size_t(lane) * per;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < per) qv[j] = qp[j];
    }
  }

  float m = -INFINITY, l = 0.0f;
  auto step_lds = [&](int tk) {
    float d = 0.0f, vv[4] = {};
    if (per == 4) {
      const uint2 kw = *reinterpret_cast<const uint2*>(&k_lds[tk][lane * 4]);
      const uint2 vw = *reinterpret_cast<const uint2*>(&v_lds[tk][lane * 4]);
      const float k0 = __uint_as_float(kw.x << 16), k1 = __uint_as_float(kw.x & 0xFFFF0000u);
      const float k2 = __uint_as_float(kw.y << 16), k3 = __uint_as_float(kw.y & 0xFFFF0000u);
      d = fmaf(qv[0], k0, fmaf(qv[1], k1, fmaf(qv[2], k2, qv[3] * k3)));
      vv[0] = __uint_as_float(vw.x << 16);
      vv[1] = __uint_as_float(vw.x & 0xFFFF0000u);
      vv[2] = __uint_as_float(vw.y << 16);
      vv[3] = __uint_as_float(vw.y & 0xFFFF0000u);
    } else {
      const int off = lane * per;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < per) {
          d += qv[j] * NemoDFlashBf16ToF32(k_lds[tk][off + j]);
          vv[j] = NemoDFlashBf16ToF32(v_lds[tk][off + j]);
        }
      }
    }
    const float s = crucible::WaveSum(d) * scale;
    const float m_new = fmaxf(m, s);
    const float alpha = l > 0.0f ? __expf(m - m_new) : 0.0f;
    const float beta = __expf(s - m_new);
    l = fmaf(l, alpha, beta);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], alpha, beta * vv[j]);
    m = m_new;
  };

  const int wg_first = max(pos - ctx_rows, pos + r_base - window + 1);
  const int r_first = max(pos - ctx_rows, pos + r - window + 1);
  const int seg = head_dim >> 4;
  for (int p0 = wg_first; p0 < pos; p0 += 16) {
    const int tile_n = min(16, pos - p0);
    if (t_tok < tile_n) {
      const int p = p0 + t_tok;
      const size_t row_off = size_t(p % window) * size_t(kvd) + size_t(kvh) * size_t(head_dim) + size_t(t_seg) * seg;
      if (head_dim == 128) {
        *reinterpret_cast<U32x4*>(&k_lds[t_tok][t_seg * 8]) = *reinterpret_cast<const U32x4*>(k_ring + row_off);
        *reinterpret_cast<U32x4*>(&v_lds[t_tok][t_seg * 8]) = *reinterpret_cast<const U32x4*>(v_ring + row_off);
      } else {
        for (int j = 0; j < seg; ++j) {
          k_lds[t_tok][t_seg * seg + j] = k_ring[row_off + j];
          v_lds[t_tok][t_seg * seg + j] = v_ring[row_off + j];
        }
      }
    }
    __syncthreads();
    if (row_live) {
      for (int tk = 0; tk < tile_n; ++tk) {
        if (p0 + tk >= r_first) step_lds(tk);
      }
    }
    __syncthreads();
  }

  // Cooperative load of all block_size (<=16) self-KV rows into LDS (values are already BF16-rounded).
  if (t_tok < block_size) {
    const size_t base = size_t(row0 + t_tok) * size_t(qkv_stride) + size_t(q_dim) + size_t(kvh) * size_t(head_dim) +
                        size_t(t_seg) * seg;
    if (head_dim == 128) {
      const float4 ka = *reinterpret_cast<const float4*>(qkv + base);
      const float4 kb = *reinterpret_cast<const float4*>(qkv + base + 4);
      const float4 va = *reinterpret_cast<const float4*>(qkv + base + kvd);
      const float4 vb = *reinterpret_cast<const float4*>(qkv + base + kvd + 4);
      U32x4 kp = {
          (__float_as_uint(ka.x) >> 16) | (__float_as_uint(ka.y) & 0xFFFF0000u),
          (__float_as_uint(ka.z) >> 16) | (__float_as_uint(ka.w) & 0xFFFF0000u),
          (__float_as_uint(kb.x) >> 16) | (__float_as_uint(kb.y) & 0xFFFF0000u),
          (__float_as_uint(kb.z) >> 16) | (__float_as_uint(kb.w) & 0xFFFF0000u),
      };
      U32x4 vp = {
          (__float_as_uint(va.x) >> 16) | (__float_as_uint(va.y) & 0xFFFF0000u),
          (__float_as_uint(va.z) >> 16) | (__float_as_uint(va.w) & 0xFFFF0000u),
          (__float_as_uint(vb.x) >> 16) | (__float_as_uint(vb.y) & 0xFFFF0000u),
          (__float_as_uint(vb.z) >> 16) | (__float_as_uint(vb.w) & 0xFFFF0000u),
      };
      *reinterpret_cast<U32x4*>(&k_lds[t_tok][t_seg * 8]) = kp;
      *reinterpret_cast<U32x4*>(&v_lds[t_tok][t_seg * 8]) = vp;
    } else {
      for (int j = 0; j < seg; ++j) {
        k_lds[t_tok][t_seg * seg + j] = NemoDFlashF32ToBf16(qkv[base + j]);
        v_lds[t_tok][t_seg * seg + j] = NemoDFlashF32ToBf16(qkv[base + kvd + j]);
      }
    }
  }
  __syncthreads();

  if (row_live) {
    const int blk_end = is_causal ? (r + 1) : block_size;
    for (int jrow = 0; jrow < blk_end; ++jrow) step_lds(jrow);
    const float inv_l = 1.0f / l;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < per) out[(size_t(row) * q_heads + qh) * head_dim + lane * per + j] = NemoDFlashRoundBf16(acc[j] * inv_l);
    }
  }
}

__global__ void __launch_bounds__(256) SiluMulStridedKernel(const float* __restrict__ gate_up, int inter, int rows,
                                                            float* __restrict__ dst_gate) {
  const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (idx >= rows * inter) return;
  const int r = idx / inter;
  const int c = idx - r * inter;
  const float x = gate_up[size_t(r) * size_t(2 * inter) + size_t(c)];
  const float u = gate_up[size_t(r) * size_t(2 * inter) + size_t(inter + c)];
  dst_gate[idx] = NemoDFlashRoundBf16(x / (1.0f + __expf(-x)) * u);
}

__global__ void __launch_bounds__(256) ScaleSoftcapKernel(float* __restrict__ logits, int total, float mul,
                                                          float softcap) {
  const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (i >= total) return;
  float v = logits[i] * mul;
  if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
  logits[i] = v;
}

// ---- Top-32 selection (used by exact/Q8 head + merge stage of fused Q4 ScreenHead+TopK!) ------

__device__ __forceinline__ void BlockArgmax256(float& v, int& id, float* sv, int* si) {
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const float ov = __shfl_xor(v, m);
    const int oi = __shfl_xor(id, m);
    if (BetterCand(ov, oi, v, id)) {
      v = ov;
      id = oi;
    }
  }
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) {
    sv[wave] = v;
    si[wave] = id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w) {
      if (BetterCand(sv[w], si[w], sv[0], si[0])) {
        sv[0] = sv[w];
        si[0] = si[w];
      }
    }
  }
  __syncthreads();
  v = sv[0];
  id = si[0];
}

__global__ void __launch_bounds__(256) TopKChunkKernel(const float* __restrict__ logits, int vocab, int k,
                                                       int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int ch = int(blockIdx.x), r = int(blockIdx.y);
  const int chunk = (vocab + kPrefixTopKChunks - 1) / kPrefixTopKChunks;
  const int begin = ch * chunk, end = min(vocab, begin + chunk);
  const float* row = logits + size_t(r) * size_t(vocab);
  constexpr int kRegCap = 16;
  const bool use_reg = (end - begin) <= kRegCap * 256;
  float rvals[kRegCap];
  if (use_reg) {
#pragma unroll
    for (int t = 0; t < kRegCap; ++t) {
      const int i = begin + t * 256 + int(threadIdx.x);
      rvals[t] = (i < end) ? row[i] : -INFINITY;
    }
  }
  float prev_v = INFINITY;
  int prev_id = -1;
  bool have_prev = false;
  for (int j = 0; j < k; ++j) {
    float bv = -INFINITY;
    int bid = -1;
    if (!have_prev || prev_id >= 0) {
      if (use_reg) {
#pragma unroll
        for (int t = 0; t < kRegCap; ++t) {
          const int i = begin + t * 256 + int(threadIdx.x);
          if (i < end) {
            const float v = rvals[t];
            const bool after = !have_prev || v < prev_v || (v == prev_v && i > prev_id);
            if (after && BetterCand(v, i, bv, bid)) {
              bv = v;
              bid = i;
            }
          }
        }
      } else {
        for (int i = begin + int(threadIdx.x); i < end; i += 256) {
          const float v = row[i];
          const bool after = !have_prev || v < prev_v || (v == prev_v && i > prev_id);
          if (after && BetterCand(v, i, bv, bid)) {
            bv = v;
            bid = i;
          }
        }
      }
    }
    BlockArgmax256(bv, bid, sv, si);
    if (threadIdx.x == 0) {
      const size_t o = (size_t(r) * kPrefixTopKChunks + size_t(ch)) * size_t(k) + size_t(j);
      tmp_ids[o] = bid;
      tmp_vals[o] = bid >= 0 ? bv : -INFINITY;
    }
    prev_v = bv;
    prev_id = bid;
    have_prev = true;
  }
}

__global__ void __launch_bounds__(256) TopKMergeKernel(const int* __restrict__ tmp_ids,
                                                       const float* __restrict__ tmp_vals, int num_chunks, int k,
                                                       int* __restrict__ cand_ids, float* __restrict__ unary) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int r = int(blockIdx.x), m = num_chunks * k;
  const int* ids = tmp_ids + size_t(r) * size_t(m);
  const float* vals = tmp_vals + size_t(r) * size_t(m);
  float prev_v = INFINITY;
  int prev_id = -1;
  bool have_prev = false;
  for (int j = 0; j < k; ++j) {
    float bv = -INFINITY;
    int bid = -1;
    for (int i = int(threadIdx.x); i < m && (!have_prev || prev_id >= 0); i += 256) {
      const int id = ids[i];
      const float v = vals[i];
      if (id < 0) continue;
      const bool after = !have_prev || v < prev_v || (v == prev_v && id > prev_id);
      if (after && BetterCand(v, id, bv, bid)) {
        bv = v;
        bid = id;
      }
    }
    BlockArgmax256(bv, bid, sv, si);
    if (threadIdx.x == 0) {
      cand_ids[r * k + j] = bid >= 0 ? bid : 0;
      unary[r * k + j] = bid >= 0 ? bv : -INFINITY;
    }
    prev_v = bv;
    prev_id = bid;
    have_prev = true;
  }
}

// ---- GPU CandidateSelector: Adaptive Linear Walk (single & batched) + Confidence-Gated Tree ---

__device__ __forceinline__ void RunLinearWalkDevice(
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, const float* __restrict__ hproj,
    const int* __restrict__ cand_ids, const float* __restrict__ unary, int max_d, int k, int rank, int anchor,
    float softcap, double temperature, uint64_t seed, int pos, const AdaptiveVerifyCurve& curve,
    DraftLinearOut* __restrict__ out_slot) {
  __shared__ float smem[8];
  __shared__ float raw_sc[kDFlashMaxTopK];
  __shared__ int shared_pred;
  __shared__ float best_s;
  __shared__ int best_c;
  __shared__ int best_tok;
  __shared__ float p_cum;
  __shared__ float e_acc;
  __shared__ float best_tps;
  __shared__ int best_d;
  const int t = int(threadIdx.x);
  if (t == 0) {
    shared_pred = anchor;
    p_cum = 1.0f;
    e_acc = 1.0f;
    best_tps = -1.0f;
    best_d = max_d;
  }
  __syncthreads();

  for (int e = 0; e < max_d; ++e) {
    const int pred = shared_pred;
    const float ph = t < rank ? NemoDFlashRoundBf16(NemoDFlashBf16ToF32(pred_cb[size_t(pred) * rank + t]) *
                                                    hproj[size_t(e) * rank + t])
                              : 0.0f;
    if (t == 0) {
      best_s = -INFINITY;
      best_c = 0;
      best_tok = cand_ids[e * k];
    }
    __syncthreads();
    for (int c = 0; c < k; ++c) {
      const int cid = cand_ids[e * k + c];
      const float part = t < rank ? ph * NemoDFlashBf16ToF32(succ_cb[size_t(cid) * rank + t]) : 0.0f;
      const float dot = BlockSum256(part, smem);
      if (t == 0) {
        float raw = unary[e * k + c] + NemoDFlashRoundBf16(dot);
        if (softcap > 0.0f) raw = softcap * tanhf(raw / softcap);
        raw_sc[c] = raw;
        float sc = raw;
        if (temperature > 0.0 && isfinite(sc)) {
          const double u = crucible::sampling::KeyedUniform(seed, uint64_t(pos + 1 + e), cid);
          sc = float(double(sc) / temperature - log(-log(u)));
        }
        if (sc > best_s) {
          best_s = sc;
          best_c = c;
          best_tok = cid;
        }
      }
      __syncthreads();
    }
    if (t == 0) {
      out_slot->tokens[e] = best_tok;
      shared_pred = best_tok;
      if (curve.enabled) {
        float peak = -INFINITY;
        for (int c = 0; c < k; ++c) peak = fmaxf(peak, raw_sc[c]);
        const float pscale = (temperature > 0.0) ? float(1.0 / temperature) : curve.temp_scale;
        float den = 0.0f;
        float chosen_num = 0.0f;
        for (int c = 0; c < k; ++c) {
          const float wv = (isfinite(raw_sc[c]) && isfinite(peak)) ? expf((raw_sc[c] - peak) * pscale) : 0.0f;
          den += wv;
          if (c == best_c) chosen_num = wv;
        }
        const float pe = (den > 0.0f) ? (chosen_num / den) : 0.0f;
        p_cum *= pe;
        e_acc += p_cum;
        const int d_cur = e + 1;
        const int min_d = min(max(curve.min_d, 1), max_d);
        if (d_cur >= min_d) {
          const int m = d_cur + 1;
          const float denom = curve.draft_ms + curve.verify_ms[m];
          const float tps = (denom > 0.0f) ? (e_acc / denom) : 0.0f;
          if (tps > best_tps) {
            best_tps = tps;
            best_d = d_cur;
          }
        }
      }
    }
    __syncthreads();
  }
  if (t == 0) out_slot->count = curve.enabled ? best_d : max_d;
}

__global__ void __launch_bounds__(256) LinearWalkKernel(
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, const float* __restrict__ hproj,
    const int* __restrict__ cand_ids, const float* __restrict__ unary, int max_d, int k, int rank, int anchor,
    float softcap, double temperature, uint64_t seed, int pos, AdaptiveVerifyCurve curve,
    DraftLinearOut* __restrict__ out_dev) {
  RunLinearWalkDevice(pred_cb, succ_cb, hproj, cand_ids, unary, max_d, k, rank, anchor, softcap, temperature, seed, pos,
                      curve, out_dev);
}

__global__ void __launch_bounds__(256) LinearWalkBatchKernel(
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, const float* __restrict__ hproj,
    const int* __restrict__ cand_ids, const float* __restrict__ unary, int proposals_per_slot, int k, int rank,
    float softcap, const BatchSlotDesc* __restrict__ descs, AdaptiveVerifyCurve curve,
    DraftLinearOut* __restrict__ out_dev) {
  const int slot = int(blockIdx.x);
  const auto& d = descs[slot];
  const int max_d = min(max(d.max_d, 0), proposals_per_slot);
  const int row0 = slot * proposals_per_slot;
  RunLinearWalkDevice(pred_cb, succ_cb, hproj + size_t(row0) * rank, cand_ids + size_t(row0) * k,
                      unary + size_t(row0) * k, max_d, k, rank, d.anchor_token, softcap, d.temperature, d.seed, d.pos,
                      curve, out_dev + slot);
}

__global__ void __launch_bounds__(256) LinearWalkStepKernel(
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, const float* __restrict__ hproj,
    const int* __restrict__ cand_ids, const float* __restrict__ unary, int proposals_per_slot, int k, int rank,
    float softcap, const SingleStepArgs* __restrict__ args, DraftLinearOut* __restrict__ out_dev) {
  const auto& d = args->slot;
  const int max_d = min(max(d.max_d, 0), proposals_per_slot);
  RunLinearWalkDevice(pred_cb, succ_cb, hproj, cand_ids, unary, max_d, k, rank, d.anchor_token, softcap, d.temperature,
                      d.seed, d.pos, args->curve, out_dev);
}

__device__ __forceinline__ void RunPlanTreeDevice(
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, const float* __restrict__ hproj,
    const int* __restrict__ cand_ids, const float* __restrict__ unary, int proposals, int k, int rank, int vocab,
    float softcap, const GpuTreePlanParams& params,
    dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1>* __restrict__ out_tree) {
  struct FrontierNode {
    int tok;
    int parent;
    int slot;
    float cp;
    bool live;
  };
  constexpr int kFMax = 64;
  __shared__ float smem[8];
  __shared__ float cscore[kDFlashMaxTopK];
  __shared__ float cprob[kDFlashMaxTopK];
  __shared__ float prefix_e_acc[dflash::kBlockRows + 1];
  __shared__ FrontierNode frontier[kFMax];
  using TreeWinT = dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1>;
  __shared__ alignas(TreeWinT) uint8_t tree_raw[sizeof(TreeWinT)];
  auto& tree = *reinterpret_cast<TreeWinT*>(tree_raw);
  __shared__ int f_len, exp_tok, exp_row, exp_slot, done_flag;
  __shared__ float exp_cp;

  const int t = int(threadIdx.x);
  const int max_n = min(max(params.max_nodes, 0), min(proposals, dflash::kBlockRows - 1));
  if (t == 0) {
    for (int i = 0; i < dflash::kBlockRows; ++i) {
      tree.tokens[size_t(i)] = 0;
      tree.fork.parent[size_t(i)] = int8_t(i > 0 ? i - 1 : -1);
    }
    tree.fork.branched = false;
    tree.count = 1;
    tree.tokens[0] = params.anchor;
    prefix_e_acc[1] = 1.0f;
    f_len = 0;
    exp_tok = params.anchor;
    exp_row = 0;
    exp_slot = 0;
    exp_cp = 1.0f;
    done_flag = (max_n <= 0) ? 1 : 0;
  }
  __syncthreads();

  const float inv_t = params.temperature > 0.0 ? float(1.0 / params.temperature) : params.curve.temp_scale;

  for (int step = 0; step < max_n * 2; ++step) {
    if (done_flag) break;
    const int cur_tok = exp_tok;
    const int cur_slot = exp_slot;
    if (cur_tok >= 0 && cur_tok < vocab && cur_slot < proposals) {
      const float ph = t < rank ? NemoDFlashRoundBf16(NemoDFlashBf16ToF32(pred_cb[size_t(cur_tok) * rank + t]) *
                                                      hproj[size_t(cur_slot) * rank + t])
                                : 0.0f;
      for (int c = 0; c < k; ++c) {
        const int cid = cand_ids[cur_slot * k + c];
        const float part =
            (t < rank && cid >= 0 && cid < vocab) ? ph * NemoDFlashBf16ToF32(succ_cb[size_t(cid) * rank + t]) : 0.0f;
        const float dot = BlockSum256(part, smem);
        if (t == 0) {
          if (cid < 0 || cid >= vocab) {
            cscore[c] = -INFINITY;
          } else {
            float sc = unary[cur_slot * k + c] + NemoDFlashRoundBf16(dot);
            if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
            if (params.temperature > 0.0 && params.couple_noise && isfinite(sc)) {
              const double u = crucible::sampling::KeyedUniform(params.seed, uint64_t(params.pos + 1 + cur_slot), cid);
              sc = float(double(sc) / params.temperature - log(-log(u)));
            }
            cscore[c] = isfinite(sc) ? sc : -INFINITY;
          }
        }
        __syncthreads();
      }
      if (t == 0) {
        float best = -INFINITY;
        for (int c = 0; c < k; ++c) best = fmaxf(best, cscore[c]);
        const float prob_scale = (params.temperature > 0.0 && params.couple_noise) ? 0.7f : inv_t;
        float den = 0.0f;
        for (int c = 0; c < k; ++c) {
          cprob[c] = (isfinite(cscore[c]) && isfinite(best)) ? expf((cscore[c] - best) * prob_scale) : 0.0f;
          den += cprob[c];
        }
        if (den > 0.0f) {
          for (int c = 0; c < k; ++c) cprob[c] /= den;
        }
        const int bcap = min((exp_row == 0) ? params.root_branch : params.deep_branch, k);
        uint32_t picked = 0;
        for (int rk = 0; rk < bcap; ++rk) {
          float best_p = -1.0f;
          int best_c = -1;
          for (int c = 0; c < k; ++c) {
            if ((picked & (1u << c)) != 0u) continue;
            const int cid = cand_ids[cur_slot * k + c];
            if (cid >= 0 && cid < vocab && cprob[c] > best_p) {
              best_p = cprob[c];
              best_c = c;
            }
          }
          if (best_c < 0 || best_p <= 0.0f) break;
          picked |= (1u << best_c);
          const float cp = exp_cp * best_p;
          if (cp < params.min_prob && !(tree.count == 1 && f_len == 0 && rk == 0)) break;
          int ins = -1;
          for (int j = 0; j < f_len; ++j) {
            if (!frontier[j].live) {
              ins = j;
              break;
            }
          }
          if (ins < 0 && f_len < kFMax) ins = f_len++;
          if (ins < 0) {
            float worst = cp;
            for (int j = 0; j < kFMax; ++j) {
              if (frontier[j].live && frontier[j].cp < worst) {
                worst = frontier[j].cp;
                ins = j;
              }
            }
          }
          if (ins >= 0) {
            frontier[ins] = {cand_ids[cur_slot * k + best_c], exp_row, cur_slot, cp, true};
          }
        }
      }
    }
    __syncthreads();
    if (t == 0) {
      int best_j = -1;
      float best_cp = -1.0f;
      int best_slot = 999;
      for (int j = 0; j < f_len; ++j) {
        if (!frontier[j].live) continue;
        const auto& fn = frontier[j];
        if (fn.cp > best_cp || (fn.cp == best_cp && fn.slot < best_slot)) {
          best_cp = fn.cp;
          best_slot = fn.slot;
          best_j = j;
        }
      }
      if (best_j < 0) {
        done_flag = 1;
      } else {
        const FrontierNode chosen = frontier[best_j];
        frontier[best_j].live = false;
        bool dup = false;
        for (int i = 1; i < tree.count; ++i) {
          if (int(tree.fork.parent[size_t(i)]) == chosen.parent && tree.tokens[size_t(i)] == chosen.tok) {
            dup = true;
            break;
          }
        }
        if (dup) {
          exp_tok = -1;
        } else {
          const int new_row = tree.count;
          if (chosen.parent != new_row - 1) tree.fork.branched = true;
          tree.fork.parent[size_t(new_row)] = int8_t(chosen.parent);
          tree.tokens[size_t(new_row)] = chosen.tok;
          tree.count = new_row + 1;
          prefix_e_acc[tree.count] = prefix_e_acc[new_row] + chosen.cp;
          if (tree.count >= max_n + 1) {
            done_flag = 1;
          } else {
            exp_tok = chosen.tok;
            exp_row = new_row;
            exp_slot = chosen.slot + 1;
            exp_cp = chosen.cp;
          }
        }
      }
    }
    __syncthreads();
  }

  // Global optimal prefix truncation over the best-first tree using measured t_verify(m)!
  if (t == 0) {
    if (params.curve.enabled && tree.count > 1) {
      const int min_m = min(max(params.curve.min_d + 1, 2), tree.count);
      int best_m = tree.count;
      float best_tps = -1.0f;
      for (int m = min_m; m <= tree.count; ++m) {
        const float denom = params.curve.draft_ms + params.curve.verify_ms[m];
        const float tps = (denom > 0.0f) ? (prefix_e_acc[m] / denom) : 0.0f;
        if (tps > best_tps) {
          best_tps = tps;
          best_m = m;
        }
      }
      tree.count = best_m;
      bool br = false;
      for (int r = 1; r < tree.count; ++r) {
        if (int(tree.fork.parent[size_t(r)]) != r - 1) br = true;
      }
      tree.fork.branched = br;
    }
    *out_tree = tree;
  }
}

__global__ void __launch_bounds__(256) PlanTreeKernel(
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, const float* __restrict__ hproj,
    const int* __restrict__ cand_ids, const float* __restrict__ unary, int proposals, int k, int rank, int vocab,
    float softcap, GpuTreePlanParams params,
    dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1>* __restrict__ out_tree) {
  RunPlanTreeDevice(pred_cb, succ_cb, hproj, cand_ids, unary, proposals, k, rank, vocab, softcap, params, out_tree);
}

__global__ void __launch_bounds__(256) PlanTreeStepKernel(
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, const float* __restrict__ hproj,
    const int* __restrict__ cand_ids, const float* __restrict__ unary, int proposals, int k, int rank, int vocab,
    float softcap, const SingleStepArgs* __restrict__ args,
    dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1>* __restrict__ out_tree) {
  RunPlanTreeDevice(pred_cb, succ_cb, hproj, cand_ids, unary, proposals, k, rank, vocab, softcap, args->tree, out_tree);
}

// ---- Wide-Verify (m in 9..16) GDP Scan / Accept & DSA Tree16 Helpers -------------------------

template <bool Tree>
__global__ void __launch_bounds__(512) WideGdpScanKernel(int rows, kernels::GdpWeights weights, kernels::GdpRows io,
                                                         float* __restrict__ live_base,
                                                         float* __restrict__ saved_base, int layer,
                                                         DFlashTreeFork fork) {
  using namespace kernels::gdp_detail;
  constexpr int values = kValue / 16;  // 512 threads = 16 waves -> 4 values/wave
  __shared__ Head head;
  const int h = int(blockIdx.x), tid = int(threadIdx.x), wave = tid / 32, lane = tid % 32;
  const int v0 = wave * values;
  const int base = (h * kValue + v0) * kKey + lane;

  float* const live_layer = live_base + size_t(layer) * kernels::kGdpLiveFloats;
  float* const saved_layer = saved_base + size_t(layer) * kWideGdpWindowFloats;
  float* const saved_hist = saved_layer + size_t(kWideGdpRows) * size_t(kernels::kGdpMatrix);

  float state[values][4];
#pragma unroll
  for (int v = 0; v < values; ++v)
#pragma unroll
    for (int i = 0; i < 4; ++i) state[v][i] = live_layer[base + v * kKey + i * 32];

  const int first = wave == 0 ? h * kKey + lane
                    : wave < 4 ? kQ + (h * kSteps + wave - 1) * kKey + lane
                               : kQK + h * kSteps * kValue + tid - 128;
  const int stride = wave < 4 ? 32 : 48;
  Filter filters[4];
  if (tid < 176) {
#pragma unroll
    for (int i = 0; i < 4; ++i) filters[i].load(weights, live_layer + kernels::kGdpMatrix, first + i * stride);
  }
  const int pair = h * kValue + lane * 2;
  uint32_t norm = 0;
  if (wave == 6) norm = norm_pair(weights.o_norm, kernels::kGdpOutput, pair);
  float rate = 0.0f, bias = 0.0f;
  if (tid == 224) {
    rate = -expf(scalar(weights.a_log, kernels::kGdpHeads, h));
    bias = scalar(weights.dt_bias, kernels::kGdpHeads, h);
  }

  const bool separate = io.key != nullptr;
  for (int t = 0; t < rows; ++t) {
    if constexpr (Tree) {
      const int parent = fork.Parent(t);
      if (t > 0 && parent != t - 1) {
        const float* src = saved_layer + size_t(parent) * size_t(kernels::kGdpMatrix) + base;
#pragma unroll
        for (int v = 0; v < values; ++v)
#pragma unroll
          for (int i = 0; i < 4; ++i) state[v][i] = src[v * kKey + i * 32];
        if (tid < 176) {
          int s0, s1, s2;
          fork.HistorySlots(parent, s0, s1, s2);
          const float* h0 = saved_hist + size_t(s0) * size_t(kernels::kGdpChannels);
          const float* h1 = saved_hist + size_t(s1) * size_t(kernels::kGdpChannels);
          const float* h2 = saved_hist + size_t(s2) * size_t(kernels::kGdpChannels);
#pragma unroll
          for (int i = 0; i < 4; ++i) filters[i].load_rows(weights, h0, h1, h2, first + i * stride);
        }
      }
    }
    const float* x = io.qkv_gate + size_t(t) * size_t(io.qkv_stride);
    const float* logits = io.decay_beta + size_t(t) * size_t(io.logit_stride);
    if (tid == 224) {
      const float a = (separate ? bf(logits[h]) : logits[h]) + bias;
      const float dt = a > 20.f ? a : log1pf(expf(a));
      head.alpha = expf(rate * dt);
    }
    if (tid >= 225 && tid < 228) {
      const int j = h * kSteps + tid - 225;
      head.beta[tid - 225] =
          sigmoid(separate ? bf(io.beta[size_t(t) * kernels::kGdpHeads * kSteps + j]) : logits[kernels::kGdpHeads + j]);
    }
    float gate0 = 0.0f, gate1 = 0.0f;
    if (wave == 6) {
      gate0 = silu(separate ? bf(io.gate[size_t(t) * kernels::kGdpOutput + pair]) : x[kernels::kGdpChannels + pair]);
      gate1 =
          silu(separate ? bf(io.gate[size_t(t) * kernels::kGdpOutput + pair + 1]) : x[kernels::kGdpChannels + pair + 1]);
    }
    if (tid < 176) {
      float a[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = first + i * stride;
        float raw;
        if (!separate) raw = x[c];
        else if (wave == 0) raw = bf(x[c]);
        else if (wave < 4) raw = bf(io.key[size_t(t) * kQ * kSteps + c - kQ]);
        else raw = bf(io.value[size_t(t) * kernels::kGdpOutput * kSteps + c - kQK]);
        a[i] = filters[i].next(raw);
        if (t == 0) filters[i].save(saved_hist, c);
        else saved_hist[size_t(t + 2) * size_t(kernels::kGdpChannels) + c] = filters[i].latest;
      }
      if (wave < 4) {
        float inv = 1.f / sqrtf(gdp_dot(a, a) + 1e-6f);
        if (wave == 0) inv *= 0.08838834764831844f;
#pragma unroll
        for (int i = 0; i < 4; ++i) head.qk[wave][lane + i * 32] = a[i] * inv;
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) head.v[tid - 128 + i * 48] = a[i];
      }
    }
    __syncthreads();

#pragma unroll
    for (int v = 0; v < values; ++v)
#pragma unroll
      for (int i = 0; i < 4; ++i) state[v][i] *= head.alpha;
#pragma unroll
    for (int j = 0; j < kSteps; ++j) {
      float key[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) key[i] = head.qk[j + 1][lane + i * 32];
#pragma unroll
      for (int v = 0; v < values; ++v) {
        const float delta = (head.v[j * kValue + v0 + v] - gdp_dot(state[v], key)) * head.beta[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) state[v][i] = fmaf(delta, key[i], state[v][i]);
      }
    }
    float query[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) query[i] = head.qk[0][lane + i * 32];
#pragma unroll
    for (int v = 0; v < values; ++v) {
      const float y = gdp_dot(state[v], query);
      if (lane == 0) head.readout[v0 + v] = io.native ? kernels::format::Expand(kernels::format::Bfloat(y)) : y;
    }
    float* dst = saved_layer + size_t(t) * size_t(kernels::kGdpMatrix) + base;
#pragma unroll
    for (int v = 0; v < values; ++v)
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[v * kKey + i * 32] = state[v][i];
    __syncthreads();
    if (wave == 6) {
      const float y0 = head.readout[lane * 2] * gate0;
      const float y1 = head.readout[lane * 2 + 1] * gate1;
      const float inv = 1.f / sqrtf(wave_sum(y0 * y0 + y1 * y1) / kValue + kEps);
      float* y = io.output + size_t(t) * size_t(io.output_stride) + pair;
      const float a = y0 * inv * gdp_lo(norm), b = y1 * inv * gdp_hi(norm);
      y[0] = (io.native || separate) ? bf(a) : a;
      y[1] = (io.native || separate) ? bf(b) : b;
    }
  }
}

__global__ void __launch_bounds__(256) WideGdpAcceptKernel(float* __restrict__ live, const float* __restrict__ saved,
                                                           int last, int s0, int s1, int s2) {
  constexpr int matrix = kernels::kGdpMatrix, ch = kernels::kGdpChannels, words = matrix + 3 * ch;
  const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (i >= words) return;
  const float* layer = saved + size_t(blockIdx.y) * kWideGdpWindowFloats;
  if (i < matrix) {
    live[size_t(blockIdx.y) * size_t(words) + size_t(i)] = layer[size_t(last) * size_t(matrix) + size_t(i)];
  } else {
    const int rem = i - matrix;
    const int slot = rem < ch ? s0 : (rem < 2 * ch ? s1 : s2);
    live[size_t(blockIdx.y) * size_t(words) + size_t(i)] =
        layer[size_t(kWideGdpRows) * size_t(matrix) + size_t(slot) * size_t(ch) + size_t(rem % ch)];
  }
}

__global__ void __launch_bounds__(256) TreeIds16Kernel(int* __restrict__ ids, int count, int pos,
                                                       DFlashTreeFork fork) {
  const int i = int(blockIdx.x) * 256 + int(threadIdx.x), r = int(blockIdx.y);
  if (i < count) {
    const int key = fork.Key(r, i - pos);
    ids[size_t(r) * size_t(count) + size_t(i)] = (i >= pos && key < 0) ? -1 : pos + key;
  }
}

__global__ void __launch_bounds__(32) MaskSiblings16Kernel(float* __restrict__ scores, int context, int pos,
                                                           int row_offset, DFlashTreeFork fork) {
  const int local_r = int(blockIdx.x), row = row_offset + local_r, j = int(threadIdx.x);
  if (j < row && !fork.IsAncestor(j, row)) {
    scores[size_t(local_r) * size_t(context) + size_t(pos + j)] = -INFINITY;
  }
}

}  // namespace

// ---- External launch entrypoints --------------------------------------------------------------

void LaunchPackG64Tiled(const uint16_t* src_bf16, uint8_t* dst_codes, uint16_t* dst_scales, int out_dim, int in_dim,
                        bool four_bit, int* bad_flag, void* stream) {
  hipStream_t s = static_cast<hipStream_t>(stream);
  const dim3 grid(in_dim / 64, out_dim);
  if (four_bit) PackG64TiledKernel<true><<<grid, 32, 0, s>>>(src_bf16, dst_codes, dst_scales, out_dim, in_dim, bad_flag);
  else PackG64TiledKernel<false><<<grid, 32, 0, s>>>(src_bf16, dst_codes, dst_scales, out_dim, in_dim, bad_flag);
  CheckHip(hipGetLastError(), "LaunchPackG64Tiled");
}

void LaunchPackBf16Tiled(const uint16_t* src_bf16, uint16_t* dst_tiled, int out_dim, int in_dim, void* stream) {
  hipStream_t s = static_cast<hipStream_t>(stream);
  PackBf16TiledKernel<<<dim3(in_dim / 16, out_dim / 16), 32, 0, s>>>(src_bf16, dst_tiled, out_dim, in_dim);
  CheckHip(hipGetLastError(), "LaunchPackBf16Tiled");
}

void LaunchLinear(const GpuLinearRef& lin, const float* x, int rows, float* out, int out_stride,
                  uint16_t* exl3_xh, size_t exl3_xh_elems, bool force_exact, void* stream) {
  if (rows <= 0) return;
  const int os = out_stride > 0 ? out_stride : lin.out_dim;
  hipStream_t s = static_cast<hipStream_t>(stream);

  if (lin.storage == LinearStorage::kExl3) {
    const size_t need = size_t(rows) * size_t(lin.in_dim);
    if (need > exl3_xh_elems) {
      const int max_r = std::max(1, int(exl3_xh_elems / size_t(lin.in_dim)));
      for (int r0 = 0; r0 < rows; r0 += max_r) {
        const int chunk = std::min(max_r, rows - r0);
        LaunchLinear(lin, x + size_t(r0) * lin.in_dim, chunk, out + size_t(r0) * os, os, exl3_xh, exl3_xh_elems,
                     force_exact, stream);
      }
      return;
    }
    __half* xh = reinterpret_cast<__half*>(exl3_xh);
    const __half* suh = reinterpret_cast<const __half*>(lin.scales);
    const __half* svh = reinterpret_cast<const __half*>(lin.svh);
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(lin.data);
    Exl3WhtInKernel<<<dim3(lin.in_dim / 128, (rows + 7) / 8), 256, 0, s>>>(x, suh, lin.in_dim, rows, xh);
    CheckHip(hipGetLastError(), "Exl3WhtInKernel");
    const int nblks = lin.out_dim / 128;
    auto run_exl3 = [&]<int K>() {
      if (!force_exact && rows >= 5) {
        if (rows > 32) {
          Exl3WmmaKernel<4, K><<<dim3(nblks, (rows + 63) / 64), 256, 0, s>>>(tiles, svh, xh, lin.in_dim, lin.out_dim,
                                                                             os, rows, out);
        } else if (rows > 16) {
          Exl3WmmaKernel<2, K><<<dim3(nblks, (rows + 31) / 32), 256, 0, s>>>(tiles, svh, xh, lin.in_dim, lin.out_dim,
                                                                             os, rows, out);
        } else {
          Exl3WmmaKernel<1, K><<<dim3(nblks, (rows + 15) / 16), 256, 0, s>>>(tiles, svh, xh, lin.in_dim, lin.out_dim,
                                                                             os, rows, out);
        }
      } else {
        Exl3GemvKernel<K><<<dim3(nblks, (rows + 3) / 4), 256, 0, s>>>(tiles, svh, xh, lin.in_dim, lin.out_dim, os, rows,
                                                                      out);
      }
    };
    switch (lin.exl3_k) {
      case 8: run_exl3.template operator()<8>(); break;
      case 6: run_exl3.template operator()<6>(); break;
      case 5: run_exl3.template operator()<5>(); break;
      case 4: run_exl3.template operator()<4>(); break;
      case 3: run_exl3.template operator()<3>(); break;
      case 2: run_exl3.template operator()<2>(); break;
      default: throw std::invalid_argument("nemochonk dflash2: unsupported EXL3 K");
    }
    CheckHip(hipGetLastError(), "LaunchLinear EXL3");
    return;
  }

  if (lin.storage == LinearStorage::kQ4G64 || lin.storage == LinearStorage::kQ8G64) {
    const bool four = (lin.storage == LinearStorage::kQ4G64);
    const uint8_t* codes = reinterpret_cast<const uint8_t*>(lin.data);
    const int gx = lin.out_dim / 16;
    if (four) {
      if (rows > 32) {
        G64WmmaTiledKernel<true, 4><<<dim3(gx, (rows + 63) / 64), 256, 0, s>>>(x, rows, codes, lin.scales, lin.out_dim,
                                                                               lin.in_dim, out, os);
      } else if (rows > 16) {
        G64WmmaTiledKernel<true, 2><<<dim3(gx, (rows + 31) / 32), 256, 0, s>>>(x, rows, codes, lin.scales, lin.out_dim,
                                                                               lin.in_dim, out, os);
      } else {
        G64WmmaTiledKernel<true, 1><<<dim3(gx, (rows + 15) / 16), 256, 0, s>>>(x, rows, codes, lin.scales, lin.out_dim,
                                                                               lin.in_dim, out, os);
      }
    } else {
      if (rows > 32) {
        G64WmmaTiledKernel<false, 4><<<dim3(gx, (rows + 63) / 64), 256, 0, s>>>(x, rows, codes, lin.scales, lin.out_dim,
                                                                                lin.in_dim, out, os);
      } else if (rows > 16) {
        G64WmmaTiledKernel<false, 2><<<dim3(gx, (rows + 31) / 32), 256, 0, s>>>(x, rows, codes, lin.scales, lin.out_dim,
                                                                                lin.in_dim, out, os);
      } else {
        G64WmmaTiledKernel<false, 1><<<dim3(gx, (rows + 15) / 16), 256, 0, s>>>(x, rows, codes, lin.scales, lin.out_dim,
                                                                                lin.in_dim, out, os);
      }
    }
    CheckHip(hipGetLastError(), "LaunchLinear G64 Tiled");
    return;
  }

  if (lin.storage == LinearStorage::kBf16Tiled) {
    const uint16_t* bw = reinterpret_cast<const uint16_t*>(lin.data);
    const int gx = lin.out_dim / 16;
    if (rows > 32) {
      Bf16WmmaTiledKernel<4><<<dim3(gx, (rows + 63) / 64), 256, 0, s>>>(x, rows, bw, lin.out_dim, lin.in_dim, out, os);
    } else if (rows > 16) {
      Bf16WmmaTiledKernel<2><<<dim3(gx, (rows + 31) / 32), 256, 0, s>>>(x, rows, bw, lin.out_dim, lin.in_dim, out, os);
    } else {
      Bf16WmmaTiledKernel<1><<<dim3(gx, (rows + 15) / 16), 256, 0, s>>>(x, rows, bw, lin.out_dim, lin.in_dim, out, os);
    }
    CheckHip(hipGetLastError(), "LaunchLinear BF16 Tiled");
    return;
  }

  // Row-major BF16 (exact GEMV or small projections like sel_hidden_proj).
  const uint16_t* bw = reinterpret_cast<const uint16_t*>(lin.data);
  if (!force_exact && rows >= 4 && (lin.in_dim % 16) == 0 && (lin.out_dim % 16) == 0) {
    const int gx = lin.out_dim / 16;
    if (rows > 32) {
      Bf16WmmaKernel<4><<<dim3(gx, (rows + 63) / 64), 256, 0, s>>>(x, rows, bw, lin.out_dim, lin.in_dim, out, os);
    } else if (rows > 16) {
      Bf16WmmaKernel<2><<<dim3(gx, (rows + 31) / 32), 256, 0, s>>>(x, rows, bw, lin.out_dim, lin.in_dim, out, os);
    } else {
      Bf16WmmaKernel<1><<<dim3(gx, (rows + 15) / 16), 256, 0, s>>>(x, rows, bw, lin.out_dim, lin.in_dim, out, os);
    }
    CheckHip(hipGetLastError(), "LaunchLinear BF16 WMMA");
    return;
  }
  for (int r0 = 0; r0 < rows; r0 += 8) {
    const int chunk = std::min(8, rows - r0);
    Bf16GemvKernel<<<(lin.out_dim + 7) / 8, 256, 0, s>>>(x + size_t(r0) * lin.in_dim, chunk, bw, lin.out_dim,
                                                         lin.in_dim, out + size_t(r0) * os, os);
  }
  CheckHip(hipGetLastError(), "LaunchLinear BF16 GEMV");
}

void LaunchFusedQ4ScreenTopK(const uint8_t* codes, const uint16_t* scales, int vocab, int width,
                             const float* x_fp32, uint16_t* x_f16_scratch, int rows, int top_k,
                             float output_multiplier, float softcap, DFlashHeadMode head_mode,
                             const BatchSlotDesc* descs_dev, int num_slots, int proposals_per_slot,
                             int* tmp_ids, float* tmp_vals, int* cand_ids, float* unary, void* stream) {
  if (rows <= 0) return;
  hipStream_t s = static_cast<hipStream_t>(stream);
  const int total_x = rows * width;
  Fp32ToF16Kernel<<<(total_x + 255) / 256, 256, 0, s>>>(x_fp32, x_f16_scratch, total_x);
  CheckHip(hipGetLastError(), "Fp32ToF16Kernel");

  int prefix_vocab = vocab;
  bool use_tail = false;
  if (head_mode == DFlashHeadMode::kFusedQ4Band64) {
    prefix_vocab = std::min(vocab, 65536);
    use_tail = (vocab > prefix_vocab);
  } else if (head_mode == DFlashHeadMode::kFusedQ4Band32) {
    prefix_vocab = std::min(vocab, 32768);
    use_tail = (vocab > prefix_vocab);
  } else if (head_mode == DFlashHeadMode::kFusedQ4Band64Only) {
    prefix_vocab = std::min(vocab, 65536);
  } else if (head_mode == DFlashHeadMode::kFusedQ4Band32Only) {
    prefix_vocab = std::min(vocab, 32768);
  }

  const int n_tiles = (prefix_vocab + 15) / 16;
  const int prefix_chunks = std::min(kPrefixTopKChunks, std::max(1, n_tiles));
  const int n_tail_bands = use_tail ? ((vocab - prefix_vocab) >> 5) : 0;
  const int tail_chunks = use_tail ? std::min(kTailTopKChunks, std::max(1, (n_tail_bands + 15) / 16)) : 0;
  const int total_chunks = prefix_chunks + tail_chunks;

  if (rows > 16) {
    FusedQ4ScreenTopKChunkKernel<2><<<dim3(prefix_chunks, (rows + 31) / 32), 256, 0, s>>>(
        codes, scales, prefix_vocab, width, x_f16_scratch, rows, top_k, prefix_chunks, total_chunks,
        output_multiplier, softcap, tmp_ids, tmp_vals);
  } else {
    FusedQ4ScreenTopKChunkKernel<1><<<dim3(prefix_chunks, (rows + 15) / 16), 256, 0, s>>>(
        codes, scales, prefix_vocab, width, x_f16_scratch, rows, top_k, prefix_chunks, total_chunks,
        output_multiplier, softcap, tmp_ids, tmp_vals);
  }
  CheckHip(hipGetLastError(), "FusedQ4ScreenTopKChunkKernel");

  if (use_tail) {
    TailPriorQ4ScreenTopKChunkKernel<<<dim3(tail_chunks, num_slots), 256, 0, s>>>(
        codes, scales, prefix_vocab, vocab, width, x_f16_scratch, proposals_per_slot, top_k, prefix_chunks,
        tail_chunks, output_multiplier, softcap, descs_dev, tmp_ids, tmp_vals);
    CheckHip(hipGetLastError(), "TailPriorQ4ScreenTopKChunkKernel");
  }

  TopKMergeKernel<<<rows, 256, 0, s>>>(tmp_ids, tmp_vals, total_chunks, top_k, cand_ids, unary);
  CheckHip(hipGetLastError(), "TopKMergeKernel fused");
}

void LaunchScaleSoftcapLogits(float* logits, int rows, int vocab, float output_multiplier, float softcap,
                              void* stream) {
  if (rows <= 0 || (output_multiplier == 1.0f && !(softcap > 0.0f))) return;
  const int total = rows * vocab;
  ScaleSoftcapKernel<<<(total + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(
      logits, total, output_multiplier, softcap);
  CheckHip(hipGetLastError(), "LaunchScaleSoftcapLogits");
}

void LaunchScatterTap(const float* src_fp32, uint16_t* dst_taps_bf16, int rows, int width, int num_taps, int tap_slot,
                      int dst_row_offset, void* stream) {
  if (rows <= 0) return;
  ScatterTapKernel<<<dim3((width + 255) / 256, rows), 256, 0, static_cast<hipStream_t>(stream)>>>(
      src_fp32, dst_taps_bf16, rows, width, num_taps, tap_slot, dst_row_offset);
  CheckHip(hipGetLastError(), "LaunchScatterTap");
}

void LaunchGatherTapsBf16ToFp32(const uint16_t* src_taps_bf16, int src_row_offset, const int* row_indices,
                                float* dst_fp32, int count, int feat_width, void* stream) {
  if (count <= 0) return;
  GatherTapsBf16ToFp32Kernel<<<dim3((feat_width + 255) / 256, count), 256, 0, static_cast<hipStream_t>(stream)>>>(
      src_taps_bf16, src_row_offset, row_indices, dst_fp32, count, feat_width);
  CheckHip(hipGetLastError(), "LaunchGatherTapsBf16ToFp32");
}

void LaunchCommitContextFp32(const GpuWeightsRef& w, const float* feats_fp32, int count, int pos0, GpuKvSlotRef& slot,
                             const GpuWorkspaceRef& ws, bool force_exact, void* stream) {
  if (count <= 0) return;
  const auto& g = w.geom;
  const int KV = g.KvDim();
  hipStream_t s = static_cast<hipStream_t>(stream);
  const int chunk_max = ws.commit_chunk;
  for (int off = 0; off < count; off += chunk_max) {
    const int n = std::min(chunk_max, count - off);
    const float* fx = feats_fp32 + size_t(off) * size_t(g.FeatureWidth());
    LaunchLinear(w.fc, fx, n, ws.commit_ctx, g.hidden, ws.exl3_xh, ws.exl3_xh_elems, force_exact, stream);
    RmsNormKernel<<<n, 256, 0, s>>>(ws.commit_ctx, w.hidden_norm, g.hidden, g.rms_norm_eps, ws.commit_ctx);
    CheckHip(hipGetLastError(), "CommitContext hidden_norm");
    for (int l = 0; l < g.layers; ++l) {
      const auto& L = w.layers[size_t(l)];
      if (L.fused_qkv) {
        LaunchLinear(L.kv_proj, ws.commit_ctx, n, ws.commit_kv, 2 * KV, ws.exl3_xh, ws.exl3_xh_elems, force_exact,
                     stream);
      } else {
        LaunchLinear(L.k_proj, ws.commit_ctx, n, ws.commit_kv, 2 * KV, ws.exl3_xh, ws.exl3_xh_elems, force_exact,
                     stream);
        LaunchLinear(L.v_proj, ws.commit_ctx, n, ws.commit_kv + KV, 2 * KV, ws.exl3_xh, ws.exl3_xh_elems, force_exact,
                     stream);
      }
      CtxKvWriteKernel<<<dim3(g.kv_heads, n), 64, 0, s>>>(ws.commit_kv, 2 * KV, L.k_norm, g.kv_heads, g.head_dim,
                                                          g.rms_norm_eps, g.rope_theta, g.LayerWindow(l), pos0 + off,
                                                          !g.layer_no_rope[size_t(l)], slot.k_ring[size_t(l)],
                                                          slot.v_ring[size_t(l)]);
      CheckHip(hipGetLastError(), "CtxKvWriteKernel");
    }
  }
  int max_v = 0;
  for (int l = 0; l < g.layers; ++l) {
    const int prev = (slot.end == pos0) ? slot.layer_valid[size_t(l)] : 0;
    const int nv = std::min(g.LayerWindow(l), prev + count);
    slot.layer_valid[size_t(l)] = nv;
    if (nv > max_v) max_v = nv;
  }
  slot.valid = max_v;
  slot.end = pos0 + count;
}

void LaunchCommitContext(const GpuWeightsRef& w, const uint16_t* taps_bf16, int first_row, int count, int pos0,
                         GpuKvSlotRef& slot, const GpuWorkspaceRef& ws, bool force_exact, void* stream) {
  if (count <= 0) return;
  const auto& g = w.geom;
  hipStream_t s = static_cast<hipStream_t>(stream);
  const int fw = g.FeatureWidth();
  const int chunk_max = ws.commit_chunk;
  for (int off = 0; off < count; off += chunk_max) {
    const int n = std::min(chunk_max, count - off);
    const int total = n * fw;
    TapsBf16ToFp32Kernel<<<(total + 255) / 256, 256, 0, s>>>(taps_bf16 + size_t(first_row + off) * size_t(fw),
                                                             ws.commit_feats, total);
    CheckHip(hipGetLastError(), "TapsBf16ToFp32Kernel");
    LaunchCommitContextFp32(w, ws.commit_feats, n, pos0 + off, slot, ws, force_exact, stream);
  }
}

void LaunchDraftBlockBatch(const GpuWeightsRef& w, const BatchSlotDesc* descs_dev, int num_slots,
                           const uint16_t* target_embedding, const GpuWorkspaceRef& ws, bool force_exact,
                           void* stream) {
  if (num_slots <= 0) return;
  const auto& g = w.geom;
  const int Bk = g.block_size, D = g.hidden, Q = g.QDim(), KV = g.KvDim(), I = g.intermediate;
  const int NC = g.ConvProjOut();
  const int qkv_stride = Q + 2 * KV;
  const int total_rows = num_slots * Bk;
  hipStream_t s = static_cast<hipStream_t>(stream);

  EmbedInitNormBatchKernel<<<dim3(Bk, num_slots), 256, 0, s>>>(
      target_embedding, descs_dev, g.mask_token_id, w.layers[0].input_norm, D, Bk, g.rms_norm_eps, ws.residual, ws.h);
  CheckHip(hipGetLastError(), "EmbedInitNormBatchKernel");

  const uint16_t* prev_mlp_base = nullptr;
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    const bool apply_rope = !g.layer_no_rope[size_t(l)];
    if (l > 0) {
      ConvFinishAddNormBatchKernel<<<dim3(Bk, num_slots), 256, 0, s>>>(
          ws.m, ws.mlp_conv_proj, prev_mlp_base, ws.residual, L.input_norm, D, Bk, g.conv_taps, g.conv_group_size,
          g.rms_norm_eps, 0, ws.h);
      CheckHip(hipGetLastError(), "ConvFinishAddNormBatchKernel input");
    }
    LaunchLinear(L.attn_conv_proj, ws.h, total_rows, ws.conv_proj, NC, ws.exl3_xh, ws.exl3_xh_elems, force_exact,
                 stream);
    ConvBatchKernel<<<dim3((D + 255) / 256, Bk, num_slots), 256, 0, s>>>(
        ws.h, ws.conv_proj, L.attn_conv_base, 0, D, Bk, g.conv_taps, g.conv_group_size, ws.y);
    CheckHip(hipGetLastError(), "ConvBatchKernel attn side 0");

    if (L.fused_qkv) {
      LaunchLinear(L.qkv_proj, ws.y, total_rows, ws.qkv, qkv_stride, ws.exl3_xh, ws.exl3_xh_elems, force_exact, stream);
    } else {
      LaunchLinear(L.q_proj, ws.y, total_rows, ws.qkv, qkv_stride, ws.exl3_xh, ws.exl3_xh_elems, force_exact, stream);
      LaunchLinear(L.k_proj, ws.y, total_rows, ws.qkv + Q, qkv_stride, ws.exl3_xh, ws.exl3_xh_elems, force_exact,
                   stream);
      LaunchLinear(L.v_proj, ws.y, total_rows, ws.qkv + Q + KV, qkv_stride, ws.exl3_xh, ws.exl3_xh_elems, force_exact,
                   stream);
    }

    BlockQkNormRopeBatchKernel<<<dim3(g.q_heads + g.kv_heads, Bk, num_slots), 64, 0, s>>>(
        ws.qkv, qkv_stride, L.q_norm, L.k_norm, g.q_heads, g.kv_heads, g.head_dim, Bk, g.rms_norm_eps, g.rope_theta,
        descs_dev, apply_rope);
    CheckHip(hipGetLastError(), "BlockQkNormRopeBatchKernel");

    BlockAttnBatchKernel<<<dim3(g.q_heads, (Bk + 7) / 8, num_slots), 256, 0, s>>>(
        ws.qkv, qkv_stride, descs_dev, l, g.q_heads, g.kv_heads, g.head_dim, Bk, g.LayerWindow(l), g.is_causal, ws.att);
    CheckHip(hipGetLastError(), "BlockAttnBatchKernel");

    LaunchLinear(L.o_proj, ws.att, total_rows, ws.m, D, ws.exl3_xh, ws.exl3_xh_elems, force_exact, stream);
    ConvFinishAddNormBatchKernel<<<dim3(Bk, num_slots), 256, 0, s>>>(
        ws.m, ws.conv_proj, L.attn_conv_base, ws.residual, L.post_attn_norm, D, Bk, g.conv_taps, g.conv_group_size,
        g.rms_norm_eps, 0, ws.h);
    CheckHip(hipGetLastError(), "ConvFinishAddNormBatchKernel post_attn");

    LaunchLinear(L.mlp_conv_proj, ws.h, total_rows, ws.mlp_conv_proj, NC, ws.exl3_xh, ws.exl3_xh_elems, force_exact,
                 stream);
    ConvBatchKernel<<<dim3((D + 255) / 256, Bk, num_slots), 256, 0, s>>>(
        ws.h, ws.mlp_conv_proj, L.mlp_conv_base, 0, D, Bk, g.conv_taps, g.conv_group_size, ws.y);
    CheckHip(hipGetLastError(), "ConvBatchKernel mlp side 0");

    if (L.fused_gate_up) {
      LaunchLinear(L.gate_up_proj, ws.y, total_rows, ws.gate_up, 2 * I, ws.exl3_xh, ws.exl3_xh_elems, force_exact,
                   stream);
    } else {
      LaunchLinear(L.gate_proj, ws.y, total_rows, ws.gate_up, 2 * I, ws.exl3_xh, ws.exl3_xh_elems, force_exact, stream);
      LaunchLinear(L.up_proj, ws.y, total_rows, ws.gate_up + I, 2 * I, ws.exl3_xh, ws.exl3_xh_elems, force_exact,
                   stream);
    }
    SiluMulStridedKernel<<<(total_rows * I + 255) / 256, 256, 0, s>>>(ws.gate_up, I, total_rows, ws.gate);
    CheckHip(hipGetLastError(), "SiluMulStridedKernel");
    LaunchLinear(L.down_proj, ws.gate, total_rows, ws.m, D, ws.exl3_xh, ws.exl3_xh_elems, force_exact, stream);
    prev_mlp_base = L.mlp_conv_base;
  }

  // Final side-1 conv + residual add + final norm on proposal rows 1..Bk-1, packed contiguously [num_slots * P, D].
  ConvFinishAddNormBatchKernel<<<dim3(Bk - 1, num_slots), 256, 0, s>>>(
      ws.m, ws.mlp_conv_proj, prev_mlp_base, ws.residual, w.norm, D, Bk, g.conv_taps, g.conv_group_size, g.rms_norm_eps,
      1, ws.draft_out);
  CheckHip(hipGetLastError(), "ConvFinishAddNormBatchKernel final");
}

void LaunchDraftBlock(const GpuWeightsRef& w, const GpuKvSlotRef& slot, const uint16_t* target_embedding,
                      int anchor_token, int pos, const GpuWorkspaceRef& ws, bool force_exact, void* stream) {
  BatchSlotDesc desc{};
  desc.anchor_token = anchor_token;
  desc.pos = pos;
  desc.max_d = w.geom.Proposals();
  for (int l = 0; l < w.geom.layers; ++l) {
    desc.ctx_rows[l] = slot.RowsAtLayer(w.geom, l, pos);
    desc.k_ring[l] = slot.k_ring[size_t(l)];
    desc.v_ring[l] = slot.v_ring[size_t(l)];
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  CheckHip(hipMemcpyAsync(ws.batch_descs, &desc, sizeof(desc), hipMemcpyHostToDevice, s), "DraftBlock desc H2D");
  LaunchDraftBlockBatch(w, ws.batch_descs, 1, target_embedding, ws, force_exact, stream);
}

void LaunchTopK32(const float* logits, int rows, int vocab, int k, int* tmp_ids, float* tmp_vals, int* cand_ids,
                  float* unary, void* stream) {
  hipStream_t s = static_cast<hipStream_t>(stream);
  TopKChunkKernel<<<dim3(kPrefixTopKChunks, rows), 256, 0, s>>>(logits, vocab, k, tmp_ids, tmp_vals);
  CheckHip(hipGetLastError(), "TopKChunkKernel");
  TopKMergeKernel<<<rows, 256, 0, s>>>(tmp_ids, tmp_vals, kPrefixTopKChunks, k, cand_ids, unary);
  CheckHip(hipGetLastError(), "TopKMergeKernel");
}

void LaunchLinearWalk(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                      int proposals, int anchor, double temperature, uint64_t seed, int pos,
                      const AdaptiveVerifyCurve& curve, DraftLinearOut* out_dev, void* stream) {
  const auto& g = w.geom;
  LinearWalkKernel<<<1, 256, 0, static_cast<hipStream_t>(stream)>>>(
      w.sel_pred, w.sel_succ, hproj, cand_ids, unary, proposals, g.selector_top_k, g.selector_rank, anchor,
      g.final_logit_softcap, temperature, seed, pos, curve, out_dev);
  CheckHip(hipGetLastError(), "LinearWalkKernel");
}

void LaunchLinearWalkBatch(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                           const BatchSlotDesc* descs_dev, int num_slots, const AdaptiveVerifyCurve& curve,
                           DraftLinearOut* out_dev, void* stream) {
  if (num_slots <= 0) return;
  const auto& g = w.geom;
  LinearWalkBatchKernel<<<num_slots, 256, 0, static_cast<hipStream_t>(stream)>>>(
      w.sel_pred, w.sel_succ, hproj, cand_ids, unary, g.Proposals(), g.selector_top_k, g.selector_rank,
      g.final_logit_softcap, descs_dev, curve, out_dev);
  CheckHip(hipGetLastError(), "LinearWalkBatchKernel");
}

void LaunchLinearWalkStep(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                          const SingleStepArgs* args_dev, DraftLinearOut* out_dev, void* stream) {
  const auto& g = w.geom;
  LinearWalkStepKernel<<<1, 256, 0, static_cast<hipStream_t>(stream)>>>(
      w.sel_pred, w.sel_succ, hproj, cand_ids, unary, g.Proposals(), g.selector_top_k, g.selector_rank,
      g.final_logit_softcap, args_dev, out_dev);
  CheckHip(hipGetLastError(), "LinearWalkStepKernel");
}

void LaunchPlanTree(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                    const GpuTreePlanParams& params, void* out_tree_window_dev, void* stream) {
  const auto& g = w.geom;
  auto* dst = reinterpret_cast<dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1>*>(out_tree_window_dev);
  PlanTreeKernel<<<1, 256, 0, static_cast<hipStream_t>(stream)>>>(
      w.sel_pred, w.sel_succ, hproj, cand_ids, unary, g.Proposals(), g.selector_top_k, g.selector_rank, g.vocab,
      g.final_logit_softcap, params, dst);
  CheckHip(hipGetLastError(), "PlanTreeKernel");
}

void LaunchPlanTreeStep(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                        const SingleStepArgs* args_dev, void* out_tree_window_dev, void* stream) {
  const auto& g = w.geom;
  auto* dst = reinterpret_cast<dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1>*>(out_tree_window_dev);
  PlanTreeStepKernel<<<1, 256, 0, static_cast<hipStream_t>(stream)>>>(
      w.sel_pred, w.sel_succ, hproj, cand_ids, unary, g.Proposals(), g.selector_top_k, g.selector_rank, g.vocab,
      g.final_logit_softcap, args_dev, dst);
  CheckHip(hipGetLastError(), "PlanTreeStepKernel");
}

void LaunchWideGdpScan(int rows, kernels::GdpWeights weights, kernels::GdpRows io, float* live_base,
                       float* wide_saved_base, int layer, DFlashTreeFork fork, void* stream) {
  hipStream_t s = static_cast<hipStream_t>(stream);
  if (fork.Branched()) {
    WideGdpScanKernel<true><<<kernels::kGdpHeads, 512, 0, s>>>(rows, weights, io, live_base, wide_saved_base, layer,
                                                               fork);
  } else {
    WideGdpScanKernel<false><<<kernels::kGdpHeads, 512, 0, s>>>(rows, weights, io, live_base, wide_saved_base, layer,
                                                                fork);
  }
  CheckHip(hipGetLastError(), "LaunchWideGdpScan");
}

void LaunchWideGdpAccept(float* live_base, const float* wide_saved_base, int last, DFlashTreeFork fork, void* stream) {
  constexpr int words = kernels::kGdpMatrix + 3 * kernels::kGdpChannels;
  int s0 = 0, s1 = 0, s2 = 0;
  fork.HistorySlots(last, s0, s1, s2);
  WideGdpAcceptKernel<<<dim3((words + 255) / 256, kGdp), 256, 0, static_cast<hipStream_t>(stream)>>>(
      live_base, wide_saved_base, last, s0, s1, s2);
  CheckHip(hipGetLastError(), "LaunchWideGdpAccept");
}

void LaunchTreeIds16(int* ids, int count, int pos, int m, DFlashTreeFork fork, void* stream) {
  TreeIds16Kernel<<<dim3((count + 255) / 256, m), 256, 0, static_cast<hipStream_t>(stream)>>>(ids, count, pos, fork);
  CheckHip(hipGetLastError(), "LaunchTreeIds16");
}

void LaunchMaskSiblings16(float* scores, int context, int pos, int row_offset, int q_batch, DFlashTreeFork fork,
                          void* stream) {
  MaskSiblings16Kernel<<<q_batch, 32, 0, static_cast<hipStream_t>(stream)>>>(scores, context, pos, row_offset, fork);
  CheckHip(hipGetLastError(), "LaunchMaskSiblings16");
}

}  // namespace crucible::nemochonk::dflash2_gpu
