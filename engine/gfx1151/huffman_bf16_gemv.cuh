// Wave32 gfx1151 0-ULP BF16 Exponent-Huffman-in-LDS GEMV, Unpack, and Draft Kernels.
//
// Microarchitectural design (verified on Strix Halo gfx1151):
//   - Uniform SM stream uses nontemporal 64-bit loads (slc dlc) to avoid polluting L1/L2/MALL.
//   - Staggered per-lane Huffman refills use aux=0 (L0/L1/L2 cached) raw_buffer_load_b32 with per-wave
//     readfirstlane base + 32-bit voff += 128 (zero waterfall loops, zero 64-bit inner-loop math).
//   - Branchless OOB-sentinel (voff = rsrc_bytes with kBufferWord3 = 0x31004000) 2-deep prefetch pipeline
//     with __builtin_amdgcn_sched_barrier(0) eliminates divergent-branch vmcnt(0) stalls.
//   - BF16 -> FP32 reconstruction uses pre-shifted LUT ((exp8 << 23) | clen) + v_perm_b32 + v_bfi_b32 (2 VALU ops).
//   - Supports whole-row (rows_per_sb == 1) and multi-row superblocking (rows_per_sb > 1, K % 64 == 0).
//   - Bitwise row-invariant across R = 1..16 (same chunk order and WaveSum reduction for every row).
#pragma once

#include <cstdio>
#include <cstdlib>

#include "common.h"
#include "huffman_bf16_codec.h"

namespace crucible::huff_bf16 {

typedef unsigned int U32x2 __attribute__((ext_vector_type(2)));

// 2-instruction BF16 -> FP32 reconstruction from packed 4xSM dword + pre-shifted LUT entry ((exp8 << 23) | clen).
template <uint32_t PermSel>
__device__ __forceinline__ float ReconstructBf16F32(uint32_t sm_word, uint32_t lut_entry) {
  const uint32_t sm_hi = __builtin_amdgcn_perm(0u, sm_word, PermSel);
  uint32_t f32_bits;
  asm("v_bfi_b32 %0, 0x7f800000, %1, %2" : "=v"(f32_bits) : "v"(lut_entry), "v"(sm_hi));
  return __uint_as_float(f32_bits);
}

// Reconstruct raw BF16 uint16_t bit pattern from SM byte (placed via PermSel) and pre-shifted LUT entry.
template <uint32_t PermSel>
__device__ __forceinline__ uint16_t ReconstructBf16U16(uint32_t sm_word, uint32_t lut_entry) {
  const uint32_t sm_hi = __builtin_amdgcn_perm(0u, sm_word, PermSel);
  uint32_t f32_bits;
  asm("v_bfi_b32 %0, 0x7f800000, %1, %2" : "=v"(f32_bits) : "v"(lut_entry), "v"(sm_hi));
  return static_cast<uint16_t>(f32_bits >> 16);
}

__device__ __forceinline__ U32x2 LoadSmU32x2NT(const uint32_t* p) {
  return __builtin_nontemporal_load(reinterpret_cast<const U32x2*>(p));
}

template <bool HALF_X>
__device__ __forceinline__ float4 LoadXQuad(const void* x_ptr, size_t base_elem) {
  if constexpr (HALF_X) {
    const uint2 h4 = *reinterpret_cast<const uint2*>(static_cast<const __half*>(x_ptr) + base_elem);
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
    return make_float4(p0.x, p0.y, p1.x, p1.y);
  } else {
    return *reinterpret_cast<const float4*>(static_cast<const float*>(x_ptr) + base_elem);
  }
}

template <bool HALF_X>
__device__ __forceinline__ float2 LoadXPair(const void* x_ptr, size_t base_elem) {
  if constexpr (HALF_X) {
    const __half2 h2 = *reinterpret_cast<const __half2*>(static_cast<const __half*>(x_ptr) + base_elem);
    return __half22float2(h2);
  } else {
    return *reinterpret_cast<const float2*>(static_cast<const float*>(x_ptr) + base_elem);
  }
}

// Per-wave bitstream state for branchless OOB-sentinel 2-deep prefetch (aux=0 cached refills).
struct WaveBitReader {
  __amdgpu_buffer_rsrc_t h_rsrc;
  uint32_t rsrc_bytes;
  uint32_t voff;
  uint64_t bitbuf;
  uint32_t pref0;
  uint32_t pref1;
  uint32_t pend_w;
  int avail;
  bool pend_valid;

  __device__ __forceinline__ void Init(const uint32_t* huff_words, uint64_t huff_total_bytes, uint32_t w0_uniform,
                                       int lane) {
    const uint64_t sb_byte_off = static_cast<uint64_t>(w0_uniform) * 128ULL;
    const uint64_t rem_bytes = (huff_total_bytes > sb_byte_off) ? (huff_total_bytes - sb_byte_off) : 0ULL;
    rsrc_bytes = (rem_bytes > 0x7FFFFFFCULL) ? 0x7FFFFFFCu : static_cast<uint32_t>(rem_bytes);
    h_rsrc = StreamRsrc(huff_words + static_cast<size_t>(w0_uniform) * kWaveSize, rsrc_bytes);

    voff = static_cast<uint32_t>(lane * 4);
    const uint32_t hi_w = __builtin_amdgcn_raw_buffer_load_b32(h_rsrc, voff, 0u, kCacheDefault);
    const uint32_t lo_w = __builtin_amdgcn_raw_buffer_load_b32(h_rsrc, voff + 128u, 0u, kCacheDefault);
    pref0 = __builtin_amdgcn_raw_buffer_load_b32(h_rsrc, voff + 256u, 0u, kCacheDefault);
    pend_w = __builtin_amdgcn_raw_buffer_load_b32(h_rsrc, voff + 384u, 0u, kCacheDefault);
    pref1 = 0u;
    pend_valid = true;
    voff += 512u;
    bitbuf = (static_cast<uint64_t>(hi_w) << 32) | lo_w;
    avail = 64;
  }

  __device__ __forceinline__ void Refill() {
    __builtin_amdgcn_sched_barrier(0);
    pref1 = pend_valid ? pend_w : pref1;
    const bool need = (avail <= 32);
    const uint32_t sh = need ? static_cast<uint32_t>(32 - avail) : 0u;
    bitbuf |= need ? (static_cast<uint64_t>(pref0) << sh) : 0ULL;
    avail = need ? (avail + 32) : avail;
    pref0 = need ? pref1 : pref0;
    const uint32_t load_off = need ? voff : rsrc_bytes;
    voff = need ? (voff + 128u) : voff;
    pend_w = __builtin_amdgcn_raw_buffer_load_b32(h_rsrc, load_off, 0u, kCacheDefault);
    pend_valid = need;
  }

  __device__ __forceinline__ uint32_t NextEntryS1(const uint32_t* lds_lut) {
    constexpr uint32_t kPeekShift = 64 - kBf16LMax;
    const uint32_t entry = lds_lut[static_cast<uint32_t>(bitbuf >> kPeekShift)];
    const uint32_t clen = entry & 0xFu;
    bitbuf <<= clen;
    avail -= static_cast<int>(clen);
    return entry;
  }

  __device__ __forceinline__ uint32_t NextEntryS2(const uint32_t* lds_s1, const uint32_t* lds_s2) {
    constexpr uint32_t kShift1 = 64 - kBf16L1;
    constexpr uint32_t kShift2 = 64 - kBf16LMax;
    constexpr uint32_t kMask2 = (1u << (kBf16LMax - kBf16L1)) - 1u;
    uint32_t entry = lds_s1[static_cast<uint32_t>(bitbuf >> kShift1)];
    if (__builtin_expect((entry & 0x80000000u) != 0u, 0)) {
      const uint32_t sub = entry & 0x7FFFFFFFu;
      const uint32_t low = static_cast<uint32_t>(bitbuf >> kShift2) & kMask2;
      entry = lds_s2[sub + low];
    }
    const uint32_t clen = entry & 0xFu;
    bitbuf <<= clen;
    avail -= static_cast<int>(clen);
    return entry;
  }
};

template <int R_MAX, bool HALF_X, bool EXACT_R>
__device__ __forceinline__ void AccumPair(float w0, float w1, const void* x_ptr, int ldx, int k_off, int R,
                                          float (&acc)[R_MAX]) {
  if constexpr (EXACT_R) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      const float2 xp = LoadXPair<HALF_X>(x_ptr, static_cast<size_t>(r) * ldx + k_off);
      acc[r] = fmaf(w0, xp.x, acc[r]);
      acc[r] = fmaf(w1, xp.y, acc[r]);
    }
  } else {
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      const float2 xp = LoadXPair<HALF_X>(x_ptr, static_cast<size_t>(r) * ldx + k_off);
      acc[r] = fmaf(w0, xp.x, acc[r]);
      acc[r] = fmaf(w1, xp.y, acc[r]);
    }
  }
}

template <int R_MAX, bool RESIDUAL, bool EXACT_R>
__device__ __forceinline__ void StoreRowResult(float (&acc)[R_MAX], int R, int lane, int row, float* y, int ldy,
                                               const float* post, int out_hidden, int num_streams) {
  auto store_one = [&](int r) {
    const float v = WaveSum(acc[r]);
    if (lane == 0) {
      if constexpr (RESIDUAL) {
        const float* pr = post + static_cast<size_t>(r) * num_streams;
        for (int s = 0; s < num_streams; ++s) {
          y[static_cast<size_t>(r) * ldy + static_cast<size_t>(s) * out_hidden + row] += pr[s] * v;
        }
      } else {
        y[static_cast<size_t>(r) * ldy + row] = v;
      }
    }
  };
  if constexpr (EXACT_R) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) store_one(r);
  } else {
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      store_one(r);
    }
  }
}

// ---- Kernel 1: Whole-Row Single-Stage LUT (8 KiB LDS, 4 waves/WG = 8 WGs/CU) ----
template <int R_MAX, bool HALF_X, bool RESIDUAL>
__global__ void __launch_bounds__(128) Bf16HuffmanGemvS1Kernel(Bf16HuffmanDeviceView view,
                                                               const void* __restrict__ x_ptr, int ldx,
                                                               float* __restrict__ y, int ldy,
                                                               const float* __restrict__ post, int R,
                                                               int out_hidden, int num_streams) {
  constexpr bool kExact = (R_MAX <= 4);
  __shared__ uint32_t lds_lut[kBf16LutEntries];
  for (int i = threadIdx.x; i < kBf16LutEntries; i += blockDim.x) lds_lut[i] = view.lut_u32[i];
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 4 + wave;
  if (row >= view.M) return;

  const int n_chunks = view.K >> 8;
  const uint32_t* sm_row = view.sm_u32x2 + static_cast<size_t>(row) * static_cast<size_t>(n_chunks) * 64;
  const uint32_t w0 = __builtin_amdgcn_readfirstlane(view.sb_word_off[row]);

  WaveBitReader br;
  br.Init(view.huff_words, view.huff_total_bytes, w0, lane);

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;

  for (int g = 0; g < n_chunks; ++g) {
    const U32x2 sm2 = LoadSmU32x2NT(sm_row + (static_cast<size_t>(g) * 32 + lane) * 2);
    const int k_base = g * kBf16ChunkWeights + lane * 8;

    if constexpr (R_MAX == 1) {
      float4 x0, x1;
      if constexpr (HALF_X) {
        const uint4 xh4 = *reinterpret_cast<const uint4*>(static_cast<const __half*>(x_ptr) + k_base);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&xh4.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&xh4.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&xh4.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&xh4.w));
        x0 = make_float4(p0.x, p0.y, p1.x, p1.y);
        x1 = make_float4(p2.x, p2.y, p3.x, p3.y);
      } else {
        const float4* xv = reinterpret_cast<const float4*>(static_cast<const float*>(x_ptr) + k_base);
        x0 = xv[0];
        x1 = xv[1];
      }
      br.Refill();
      acc[0] = fmaf(ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS1(lds_lut)), x0.x, acc[0]);
      acc[0] = fmaf(ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS1(lds_lut)), x0.y, acc[0]);
      br.Refill();
      acc[0] = fmaf(ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS1(lds_lut)), x0.z, acc[0]);
      acc[0] = fmaf(ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS1(lds_lut)), x0.w, acc[0]);
      br.Refill();
      acc[0] = fmaf(ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS1(lds_lut)), x1.x, acc[0]);
      acc[0] = fmaf(ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS1(lds_lut)), x1.y, acc[0]);
      br.Refill();
      acc[0] = fmaf(ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS1(lds_lut)), x1.z, acc[0]);
      acc[0] = fmaf(ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS1(lds_lut)), x1.w, acc[0]);
    } else if constexpr (R_MAX <= 4) {
      // Vectorized 4-wide x prefetch hoisted outside br.Refill() halves global loads and preserves
      // 2-deep bitstream prefetch overlap for R = 2, 3, 4 (<= 62 VGPRs, 0 spills on gfx1151).
      float4 xa[R_MAX];
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) xa[r] = LoadXQuad<HALF_X>(x_ptr, static_cast<size_t>(r) * ldx + k_base);
      br.Refill();
      {
        const float w0v = ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS1(lds_lut));
        const float w1v = ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS1(lds_lut));
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          acc[r] = fmaf(w0v, xa[r].x, acc[r]);
          acc[r] = fmaf(w1v, xa[r].y, acc[r]);
        }
      }
      br.Refill();
      {
        const float w2v = ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS1(lds_lut));
        const float w3v = ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS1(lds_lut));
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          acc[r] = fmaf(w2v, xa[r].z, acc[r]);
          acc[r] = fmaf(w3v, xa[r].w, acc[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) xa[r] = LoadXQuad<HALF_X>(x_ptr, static_cast<size_t>(r) * ldx + k_base + 4);
      br.Refill();
      {
        const float w4v = ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS1(lds_lut));
        const float w5v = ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS1(lds_lut));
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          acc[r] = fmaf(w4v, xa[r].x, acc[r]);
          acc[r] = fmaf(w5v, xa[r].y, acc[r]);
        }
      }
      br.Refill();
      {
        const float w6v = ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS1(lds_lut));
        const float w7v = ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS1(lds_lut));
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          acc[r] = fmaf(w6v, xa[r].z, acc[r]);
          acc[r] = fmaf(w7v, xa[r].w, acc[r]);
        }
      }
    } else {
      br.Refill();
      {
        const float w0v = ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS1(lds_lut));
        const float w1v = ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS1(lds_lut));
        AccumPair<R_MAX, HALF_X, kExact>(w0v, w1v, x_ptr, ldx, k_base + 0, R, acc);
      }
      br.Refill();
      {
        const float w2v = ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS1(lds_lut));
        const float w3v = ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS1(lds_lut));
        AccumPair<R_MAX, HALF_X, kExact>(w2v, w3v, x_ptr, ldx, k_base + 2, R, acc);
      }
      br.Refill();
      {
        const float w4v = ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS1(lds_lut));
        const float w5v = ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS1(lds_lut));
        AccumPair<R_MAX, HALF_X, kExact>(w4v, w5v, x_ptr, ldx, k_base + 4, R, acc);
      }
      br.Refill();
      {
        const float w6v = ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS1(lds_lut));
        const float w7v = ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS1(lds_lut));
        AccumPair<R_MAX, HALF_X, kExact>(w6v, w7v, x_ptr, ldx, k_base + 6, R, acc);
      }
    }
  }

  StoreRowResult<R_MAX, RESIDUAL, kExact>(acc, R, lane, row, y, ldy, post, out_hidden, num_streams);
}

// ---- Kernel 2: Whole-Row Two-Stage Hierarchical LUT (5 KiB LDS, 4 waves/WG = 8 WGs/CU) ----
template <int R_MAX, bool HALF_X, bool RESIDUAL>
__global__ void __launch_bounds__(128) Bf16HuffmanGemvS2Kernel(Bf16HuffmanDeviceView view,
                                                               const void* __restrict__ x_ptr, int ldx,
                                                               float* __restrict__ y, int ldy,
                                                               const float* __restrict__ post, int R,
                                                               int out_hidden, int num_streams) {
  constexpr bool kExact = (R_MAX <= 4);
  __shared__ uint32_t lds_s1[kBf16S1Entries];
  __shared__ uint32_t lds_s2[kMaxBf16S2Entries];
  for (int i = threadIdx.x; i < kBf16S1Entries; i += blockDim.x) lds_s1[i] = view.s1_u32[i];
  for (int i = threadIdx.x; i < view.s2_len; i += blockDim.x) lds_s2[i] = view.s2_u32[i];
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 4 + wave;
  if (row >= view.M) return;

  const int n_chunks = view.K >> 8;
  const uint32_t* sm_row = view.sm_u32x2 + static_cast<size_t>(row) * static_cast<size_t>(n_chunks) * 64;
  const uint32_t w0 = __builtin_amdgcn_readfirstlane(view.sb_word_off[row]);

  WaveBitReader br;
  br.Init(view.huff_words, view.huff_total_bytes, w0, lane);

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;

  for (int g = 0; g < n_chunks; ++g) {
    const U32x2 sm2 = LoadSmU32x2NT(sm_row + (static_cast<size_t>(g) * 32 + lane) * 2);
    const int k_base = g * kBf16ChunkWeights + lane * 8;

    if constexpr (R_MAX == 1) {
      float4 x0, x1;
      if constexpr (HALF_X) {
        const uint4 xh4 = *reinterpret_cast<const uint4*>(static_cast<const __half*>(x_ptr) + k_base);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&xh4.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&xh4.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&xh4.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&xh4.w));
        x0 = make_float4(p0.x, p0.y, p1.x, p1.y);
        x1 = make_float4(p2.x, p2.y, p3.x, p3.y);
      } else {
        const float4* xv = reinterpret_cast<const float4*>(static_cast<const float*>(x_ptr) + k_base);
        x0 = xv[0];
        x1 = xv[1];
      }
      br.Refill();
      acc[0] = fmaf(ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2)), x0.x, acc[0]);
      acc[0] = fmaf(ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2)), x0.y, acc[0]);
      br.Refill();
      acc[0] = fmaf(ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2)), x0.z, acc[0]);
      acc[0] = fmaf(ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2)), x0.w, acc[0]);
      br.Refill();
      acc[0] = fmaf(ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2)), x1.x, acc[0]);
      acc[0] = fmaf(ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2)), x1.y, acc[0]);
      br.Refill();
      acc[0] = fmaf(ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2)), x1.z, acc[0]);
      acc[0] = fmaf(ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2)), x1.w, acc[0]);
    } else if constexpr (R_MAX <= 4) {
      float4 xa[R_MAX];
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) xa[r] = LoadXQuad<HALF_X>(x_ptr, static_cast<size_t>(r) * ldx + k_base);
      br.Refill();
      {
        const float w0v = ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2));
        const float w1v = ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2));
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          acc[r] = fmaf(w0v, xa[r].x, acc[r]);
          acc[r] = fmaf(w1v, xa[r].y, acc[r]);
        }
      }
      br.Refill();
      {
        const float w2v = ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2));
        const float w3v = ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2));
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          acc[r] = fmaf(w2v, xa[r].z, acc[r]);
          acc[r] = fmaf(w3v, xa[r].w, acc[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) xa[r] = LoadXQuad<HALF_X>(x_ptr, static_cast<size_t>(r) * ldx + k_base + 4);
      br.Refill();
      {
        const float w4v = ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2));
        const float w5v = ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2));
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          acc[r] = fmaf(w4v, xa[r].x, acc[r]);
          acc[r] = fmaf(w5v, xa[r].y, acc[r]);
        }
      }
      br.Refill();
      {
        const float w6v = ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2));
        const float w7v = ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2));
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          acc[r] = fmaf(w6v, xa[r].z, acc[r]);
          acc[r] = fmaf(w7v, xa[r].w, acc[r]);
        }
      }
    } else {
      br.Refill();
      {
        const float w0v = ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2));
        const float w1v = ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2));
        AccumPair<R_MAX, HALF_X, kExact>(w0v, w1v, x_ptr, ldx, k_base + 0, R, acc);
      }
      br.Refill();
      {
        const float w2v = ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2));
        const float w3v = ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS2(lds_s1, lds_s2));
        AccumPair<R_MAX, HALF_X, kExact>(w2v, w3v, x_ptr, ldx, k_base + 2, R, acc);
      }
      br.Refill();
      {
        const float w4v = ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2));
        const float w5v = ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2));
        AccumPair<R_MAX, HALF_X, kExact>(w4v, w5v, x_ptr, ldx, k_base + 4, R, acc);
      }
      br.Refill();
      {
        const float w6v = ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2));
        const float w7v = ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS2(lds_s1, lds_s2));
        AccumPair<R_MAX, HALF_X, kExact>(w6v, w7v, x_ptr, ldx, k_base + 6, R, acc);
      }
    }
  }

  StoreRowResult<R_MAX, RESIDUAL, kExact>(acc, R, lane, row, y, ldy, post, out_hidden, num_streams);
}

// ---- Kernel 3: Multi-Row Superblock GEMV (K = 256, 320, 512, 1024; K % 64 == 0) ----
template <int R_MAX, bool HALF_X, bool RESIDUAL, bool USE_S2>
__global__ void __launch_bounds__(128) Bf16HuffmanSuperblockGemvKernel(Bf16HuffmanDeviceView view,
                                                                       const void* __restrict__ x_ptr, int ldx,
                                                                       float* __restrict__ y, int ldy,
                                                                       const float* __restrict__ post, int R,
                                                                       int out_hidden, int num_streams) {
  constexpr bool kExact = (R_MAX <= 4);
  __shared__ uint32_t lds_lut[USE_S2 ? 1 : kBf16LutEntries];
  __shared__ uint32_t lds_s1[USE_S2 ? kBf16S1Entries : 1];
  __shared__ uint32_t lds_s2[USE_S2 ? kMaxBf16S2Entries : 1];
  if constexpr (USE_S2) {
    for (int i = threadIdx.x; i < kBf16S1Entries; i += blockDim.x) lds_s1[i] = view.s1_u32[i];
    for (int i = threadIdx.x; i < view.s2_len; i += blockDim.x) lds_s2[i] = view.s2_u32[i];
  } else {
    for (int i = threadIdx.x; i < kBf16LutEntries; i += blockDim.x) lds_lut[i] = view.lut_u32[i];
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int sb = blockIdx.x * 4 + wave;
  if (sb >= view.num_superblocks) return;

  const int n_full = view.K >> 8;
  const int tail_pl = (view.K & 255) >> 5;  // 0, 2, 4, or 6
  const uint32_t w0 = __builtin_amdgcn_readfirstlane(view.sb_word_off[sb]);

  WaveBitReader br;
  br.Init(view.huff_words, view.huff_total_bytes, w0, lane);

  auto next_entry = [&]() -> uint32_t {
    if constexpr (USE_S2) return br.NextEntryS2(lds_s1, lds_s2);
    else return br.NextEntryS1(lds_lut);
  };

  const int row0 = sb * view.rows_per_sb;
  const int row_end = (row0 + view.rows_per_sb < view.M) ? (row0 + view.rows_per_sb) : view.M;

  for (int row = row0; row < row_end; ++row) {
    float acc[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;

    const uint32_t* sm_row = view.sm_u32x2 + static_cast<size_t>(row) * static_cast<size_t>(n_full) * 64;
    for (int g = 0; g < n_full; ++g) {
      const U32x2 sm2 = LoadSmU32x2NT(sm_row + (static_cast<size_t>(g) * 32 + lane) * 2);
      const int k_base = g * kBf16ChunkWeights + lane * 8;

      br.Refill();
      {
        const float w0v = ReconstructBf16F32<0x00000404u>(sm2.x, next_entry());
        const float w1v = ReconstructBf16F32<0x01010404u>(sm2.x, next_entry());
        AccumPair<R_MAX, HALF_X, kExact>(w0v, w1v, x_ptr, ldx, k_base + 0, R, acc);
      }
      br.Refill();
      {
        const float w2v = ReconstructBf16F32<0x02020404u>(sm2.x, next_entry());
        const float w3v = ReconstructBf16F32<0x03030404u>(sm2.x, next_entry());
        AccumPair<R_MAX, HALF_X, kExact>(w2v, w3v, x_ptr, ldx, k_base + 2, R, acc);
      }
      br.Refill();
      {
        const float w4v = ReconstructBf16F32<0x00000404u>(sm2.y, next_entry());
        const float w5v = ReconstructBf16F32<0x01010404u>(sm2.y, next_entry());
        AccumPair<R_MAX, HALF_X, kExact>(w4v, w5v, x_ptr, ldx, k_base + 4, R, acc);
      }
      br.Refill();
      {
        const float w6v = ReconstructBf16F32<0x02020404u>(sm2.y, next_entry());
        const float w7v = ReconstructBf16F32<0x03030404u>(sm2.y, next_entry());
        AccumPair<R_MAX, HALF_X, kExact>(w6v, w7v, x_ptr, ldx, k_base + 6, R, acc);
      }
    }

    if (tail_pl > 0) {
      const uint8_t* tptr = view.sm_tail + (static_cast<size_t>(row) * kWaveSize + lane) * tail_pl;
      const int k_tail_base = n_full * kBf16ChunkWeights + lane * tail_pl;
      for (int p = 0; p < tail_pl; p += 2) {
        const uint32_t pair_sm = static_cast<uint32_t>(tptr[p]) | (static_cast<uint32_t>(tptr[p + 1]) << 8);
        br.Refill();
        const float wa = ReconstructBf16F32<0x00000404u>(pair_sm, next_entry());
        const float wb = ReconstructBf16F32<0x01010404u>(pair_sm, next_entry());
        AccumPair<R_MAX, HALF_X, kExact>(wa, wb, x_ptr, ldx, k_tail_base + p, R, acc);
      }
    }

    StoreRowResult<R_MAX, RESIDUAL, kExact>(acc, R, lane, row, y, ldy, post, out_hidden, num_streams);
  }
}

// ---- Kernel 4: Fast GPU Unpack (Bf16HuffmanDeviceView -> dense row-major uint16_t [M, K]) ----
__global__ void __launch_bounds__(128) Bf16HuffmanUnpackKernel(Bf16HuffmanDeviceView view,
                                                               uint16_t* __restrict__ dst) {
  __shared__ uint32_t lds_lut[kBf16LutEntries];
  for (int i = threadIdx.x; i < kBf16LutEntries; i += blockDim.x) lds_lut[i] = view.lut_u32[i];
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int sb = blockIdx.x * 4 + wave;
  if (sb >= view.num_superblocks) return;

  const int n_full = view.K >> 8;
  const int tail_pl = (view.K & 255) >> 5;
  const uint32_t w0 = __builtin_amdgcn_readfirstlane(view.sb_word_off[sb]);

  WaveBitReader br;
  br.Init(view.huff_words, view.huff_total_bytes, w0, lane);

  const int row0 = sb * view.rows_per_sb;
  const int row_end = (row0 + view.rows_per_sb < view.M) ? (row0 + view.rows_per_sb) : view.M;

  for (int row = row0; row < row_end; ++row) {
    uint16_t* drow = dst + static_cast<size_t>(row) * view.K;
    const uint32_t* sm_row = view.sm_u32x2 + static_cast<size_t>(row) * static_cast<size_t>(n_full) * 64;
    for (int g = 0; g < n_full; ++g) {
      const U32x2 sm2 = LoadSmU32x2NT(sm_row + (static_cast<size_t>(g) * 32 + lane) * 2);
      br.Refill();
      const uint16_t b0 = ReconstructBf16U16<0x00000404u>(sm2.x, br.NextEntryS1(lds_lut));
      const uint16_t b1 = ReconstructBf16U16<0x01010404u>(sm2.x, br.NextEntryS1(lds_lut));
      br.Refill();
      const uint16_t b2 = ReconstructBf16U16<0x02020404u>(sm2.x, br.NextEntryS1(lds_lut));
      const uint16_t b3 = ReconstructBf16U16<0x03030404u>(sm2.x, br.NextEntryS1(lds_lut));
      br.Refill();
      const uint16_t b4 = ReconstructBf16U16<0x00000404u>(sm2.y, br.NextEntryS1(lds_lut));
      const uint16_t b5 = ReconstructBf16U16<0x01010404u>(sm2.y, br.NextEntryS1(lds_lut));
      br.Refill();
      const uint16_t b6 = ReconstructBf16U16<0x02020404u>(sm2.y, br.NextEntryS1(lds_lut));
      const uint16_t b7 = ReconstructBf16U16<0x03030404u>(sm2.y, br.NextEntryS1(lds_lut));
      const uint4 out4 = make_uint4(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                                    static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16),
                                    static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16),
                                    static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16));
      *reinterpret_cast<uint4*>(drow + g * kBf16ChunkWeights + lane * 8) = out4;
    }
    if (tail_pl > 0) {
      const uint8_t* tptr = view.sm_tail + (static_cast<size_t>(row) * kWaveSize + lane) * tail_pl;
      uint16_t* dt = drow + n_full * kBf16ChunkWeights + lane * tail_pl;
      for (int p = 0; p < tail_pl; p += 2) {
        const uint32_t pair_sm = static_cast<uint32_t>(tptr[p]) | (static_cast<uint32_t>(tptr[p + 1]) << 8);
        br.Refill();
        dt[p + 0] = ReconstructBf16U16<0x00000404u>(pair_sm, br.NextEntryS1(lds_lut));
        dt[p + 1] = ReconstructBf16U16<0x01010404u>(pair_sm, br.NextEntryS1(lds_lut));
      }
    }
  }
}

// ---- Kernel 5: Block-Indexed Unpack (for Bf16DraftQuantHead on compressed lm_head, rows_per_sb == 1) ----
__global__ void __launch_bounds__(128) Bf16HuffmanUnpackBlocksKernel(Bf16HuffmanDeviceView view,
                                                                     const int* __restrict__ block_ids,
                                                                     int num_blocks, uint16_t* __restrict__ dst) {
  __shared__ uint32_t lds_lut[kBf16LutEntries];
  for (int i = threadIdx.x; i < kBf16LutEntries; i += blockDim.x) lds_lut[i] = view.lut_u32[i];
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int local_row = blockIdx.x * 4 + wave;
  if (local_row >= num_blocks * 128) return;

  const int b_idx = local_row >> 7;
  const int r_in_blk = local_row & 127;
  const int tok = block_ids[b_idx] * 128 + r_in_blk;
  if (tok >= view.M) return;

  const int n_chunks = view.K >> 8;
  const uint32_t* sm_row = view.sm_u32x2 + static_cast<size_t>(tok) * static_cast<size_t>(n_chunks) * 64;
  const uint32_t w0 = __builtin_amdgcn_readfirstlane(view.sb_word_off[tok]);

  WaveBitReader br;
  br.Init(view.huff_words, view.huff_total_bytes, w0, lane);

  uint16_t* drow = dst + static_cast<size_t>(local_row) * view.K;
  for (int g = 0; g < n_chunks; ++g) {
    const U32x2 sm2 = LoadSmU32x2NT(sm_row + (static_cast<size_t>(g) * 32 + lane) * 2);
    br.Refill();
    const uint16_t b0 = ReconstructBf16U16<0x00000404u>(sm2.x, br.NextEntryS1(lds_lut));
    const uint16_t b1 = ReconstructBf16U16<0x01010404u>(sm2.x, br.NextEntryS1(lds_lut));
    br.Refill();
    const uint16_t b2 = ReconstructBf16U16<0x02020404u>(sm2.x, br.NextEntryS1(lds_lut));
    const uint16_t b3 = ReconstructBf16U16<0x03030404u>(sm2.x, br.NextEntryS1(lds_lut));
    br.Refill();
    const uint16_t b4 = ReconstructBf16U16<0x00000404u>(sm2.y, br.NextEntryS1(lds_lut));
    const uint16_t b5 = ReconstructBf16U16<0x01010404u>(sm2.y, br.NextEntryS1(lds_lut));
    br.Refill();
    const uint16_t b6 = ReconstructBf16U16<0x02020404u>(sm2.y, br.NextEntryS1(lds_lut));
    const uint16_t b7 = ReconstructBf16U16<0x03030404u>(sm2.y, br.NextEntryS1(lds_lut));
    const uint4 out4 = make_uint4(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                                  static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16),
                                  static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16),
                                  static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16));
    *reinterpret_cast<uint4*>(drow + g * kBf16ChunkWeights + lane * 8) = out4;
  }
}

// ---- Kernel 6: Block- or Token-Indexed Draft Head GEMV (for LaunchBf16DraftLinear on compressed lm_head) ----
// When individual == false, `sel` holds 128-token block IDs (tok = sel[o >> 7] * 128 + (o & 127)).
// When individual == true (--draft-head dense), `sel` holds individual token IDs (tok = sel[o]).
// In both modes, outputs are written contiguously at y[r * ldy + o] to match LaunchBf16DraftLinear.
__global__ void __launch_bounds__(128) Bf16HuffmanDraftLinearKernel(Bf16HuffmanDeviceView view,
                                                                    const int* __restrict__ sel, int O_draft,
                                                                    const float* __restrict__ x, int ldx,
                                                                    float* __restrict__ y, int ldy, int R,
                                                                    bool individual) {
  __shared__ uint32_t lds_lut[kBf16LutEntries];
  for (int i = threadIdx.x; i < kBf16LutEntries; i += blockDim.x) lds_lut[i] = view.lut_u32[i];
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int local_o = blockIdx.x * 4 + wave;
  if (local_o >= O_draft) return;

  const int tok = individual ? sel[local_o] : (sel[local_o >> 7] * 128 + (local_o & 127));
  if (tok < 0 || tok >= view.M) return;

  const int n_chunks = view.K >> 8;
  const uint32_t* sm_row = view.sm_u32x2 + static_cast<size_t>(tok) * static_cast<size_t>(n_chunks) * 64;
  const uint32_t w0 = __builtin_amdgcn_readfirstlane(view.sb_word_off[tok]);

  WaveBitReader br;
  br.Init(view.huff_words, view.huff_total_bytes, w0, lane);

  for (int r0 = 0; r0 < R; ++r0) {
    // Re-init per row only if R > 1 (draft linear is R=1 in decode; for R > 1 reset reader cleanly).
    if (r0 > 0) br.Init(view.huff_words, view.huff_total_bytes, w0, lane);
    float acc = 0.0f;
    const float* xr = x + static_cast<size_t>(r0) * ldx;
    for (int g = 0; g < n_chunks; ++g) {
      const U32x2 sm2 = LoadSmU32x2NT(sm_row + (static_cast<size_t>(g) * 32 + lane) * 2);
      const int k_base = g * kBf16ChunkWeights + lane * 8;
      const float4 x0 = *reinterpret_cast<const float4*>(xr + k_base);
      const float4 x1 = *reinterpret_cast<const float4*>(xr + k_base + 4);

      br.Refill();
      acc = fmaf(ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS1(lds_lut)), x0.x, acc);
      acc = fmaf(ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS1(lds_lut)), x0.y, acc);
      br.Refill();
      acc = fmaf(ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS1(lds_lut)), x0.z, acc);
      acc = fmaf(ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS1(lds_lut)), x0.w, acc);
      br.Refill();
      acc = fmaf(ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS1(lds_lut)), x1.x, acc);
      acc = fmaf(ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS1(lds_lut)), x1.y, acc);
      br.Refill();
      acc = fmaf(ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS1(lds_lut)), x1.z, acc);
      acc = fmaf(ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS1(lds_lut)), x1.w, acc);
    }
    const float v = WaveSum(acc);
    if (lane == 0) y[static_cast<size_t>(r0) * ldy + local_o] = v;
  }
}

// ---- Kernel 7: Direct Rescore of Top-kDraftQBlocks for Bf16DraftQuantHead on compressed lm_head ----
__global__ void __launch_bounds__(128) Bf16HuffmanDraftQRescoreKernel(Bf16HuffmanDeviceView view,
                                                                      const __half* __restrict__ xh,
                                                                      const int* __restrict__ ids,
                                                                      const int* __restrict__ chosen, int k_blocks,
                                                                      int V, float* __restrict__ logits,
                                                                      float* __restrict__ rescored) {
  __shared__ uint32_t lds_lut[kBf16LutEntries];
  for (int i = threadIdx.x; i < kBf16LutEntries; i += blockDim.x) lds_lut[i] = view.lut_u32[i];
  __syncthreads();

  const int slot = blockIdx.y;
  const int r = blockIdx.z;
  const int head_blk = chosen[r * k_blocks + slot];
  if (head_blk < 0) return;

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row_in_blk = blockIdx.x * 4 + wave;
  if (row_in_blk >= 128) return;
  const int tok = ids[head_blk] * 128 + row_in_blk;
  if (tok >= view.M) return;

  const int n_chunks = view.K >> 8;
  const uint32_t* sm_row = view.sm_u32x2 + static_cast<size_t>(tok) * static_cast<size_t>(n_chunks) * 64;
  const uint32_t w0 = __builtin_amdgcn_readfirstlane(view.sb_word_off[tok]);

  WaveBitReader br;
  br.Init(view.huff_words, view.huff_total_bytes, w0, lane);

  const __half* x_row = xh + static_cast<size_t>(r) * view.K;
  float acc = 0.0f;
  for (int g = 0; g < n_chunks; ++g) {
    const U32x2 sm2 = LoadSmU32x2NT(sm_row + (static_cast<size_t>(g) * 32 + lane) * 2);
    const int k_base = g * kBf16ChunkWeights + lane * 8;
    const float2 p0 = LoadXPair<true>(x_row, k_base + 0);
    const float2 p1 = LoadXPair<true>(x_row, k_base + 2);
    const float2 p2 = LoadXPair<true>(x_row, k_base + 4);
    const float2 p3 = LoadXPair<true>(x_row, k_base + 6);

    br.Refill();
    acc = fmaf(ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS1(lds_lut)), p0.x, acc);
    acc = fmaf(ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS1(lds_lut)), p0.y, acc);
    br.Refill();
    acc = fmaf(ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS1(lds_lut)), p1.x, acc);
    acc = fmaf(ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS1(lds_lut)), p1.y, acc);
    br.Refill();
    acc = fmaf(ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS1(lds_lut)), p2.x, acc);
    acc = fmaf(ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS1(lds_lut)), p2.y, acc);
    br.Refill();
    acc = fmaf(ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS1(lds_lut)), p3.x, acc);
    acc = fmaf(ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS1(lds_lut)), p3.y, acc);
  }
  const float v = WaveSum(acc);
  if (lane == 0) {
    logits[static_cast<size_t>(r) * V + head_blk * 128 + row_in_blk] = v;
    rescored[static_cast<size_t>(r * k_blocks + slot) * 128 + row_in_blk] = v;
  }
}

// ---- Host Launch Wrappers ----

inline void LaunchBf16HuffmanUnpack(const Bf16HuffmanDeviceView& view, uint16_t* dst, hipStream_t stream = nullptr) {
  const int blocks = (view.num_superblocks + 3) / 4;
  Bf16HuffmanUnpackKernel<<<blocks, 128, 0, stream>>>(view, dst);
}

inline void LaunchBf16HuffmanUnpackBlocks(const Bf16HuffmanDeviceView& view, const int* block_ids, int num_blocks,
                                          uint16_t* dst, hipStream_t stream = nullptr) {
  const int blocks = (num_blocks * 128 + 3) / 4;
  Bf16HuffmanUnpackBlocksKernel<<<blocks, 128, 0, stream>>>(view, block_ids, num_blocks, dst);
}

inline void LaunchBf16HuffmanDraftLinear(const Bf16HuffmanDeviceView& view, const int* sel, int O_draft,
                                         const float* x, int ldx, float* y, int ldy, int R, bool individual,
                                         hipStream_t stream = nullptr) {
  if (O_draft <= 0 || R <= 0) return;
  const int blocks = (O_draft + 3) / 4;
  Bf16HuffmanDraftLinearKernel<<<blocks, 128, 0, stream>>>(view, sel, O_draft, x, ldx, y, ldy, R, individual);
}

template <bool HALF_X, bool RESIDUAL>
inline void LaunchBf16HuffmanGemvImpl(const Bf16HuffmanDeviceView& view, const void* x_ptr, int ldx, float* y, int ldy,
                                      const float* post, int R, int out_hidden, int num_streams, bool use_s2,
                                      hipStream_t stream) {
  const int blocks = (view.num_superblocks + 3) / 4;
  const bool whole_row = (view.rows_per_sb == 1) && ((view.K & 255) == 0);
  const size_t x_elem_bytes = HALF_X ? sizeof(__half) : sizeof(float);

  for (int r0 = 0; r0 < R; r0 += 16) {
    const int n = (R - r0 < 16) ? (R - r0) : 16;
    const void* xc = static_cast<const uint8_t*>(x_ptr) + static_cast<size_t>(r0) * ldx * x_elem_bytes;
    float* yc = y + static_cast<size_t>(r0) * ldy;
    const float* pc = post ? (post + static_cast<size_t>(r0) * num_streams) : nullptr;

    auto dispatch = [&]<int RM>() {
      if (whole_row) {
        if (use_s2) {
          Bf16HuffmanGemvS2Kernel<RM, HALF_X, RESIDUAL><<<blocks, 128, 0, stream>>>(
              view, xc, ldx, yc, ldy, pc, n, out_hidden, num_streams);
        } else {
          Bf16HuffmanGemvS1Kernel<RM, HALF_X, RESIDUAL><<<blocks, 128, 0, stream>>>(
              view, xc, ldx, yc, ldy, pc, n, out_hidden, num_streams);
        }
      } else {
        if (use_s2) {
          Bf16HuffmanSuperblockGemvKernel<RM, HALF_X, RESIDUAL, true><<<blocks, 128, 0, stream>>>(
              view, xc, ldx, yc, ldy, pc, n, out_hidden, num_streams);
        } else {
          Bf16HuffmanSuperblockGemvKernel<RM, HALF_X, RESIDUAL, false><<<blocks, 128, 0, stream>>>(
              view, xc, ldx, yc, ldy, pc, n, out_hidden, num_streams);
        }
      }
    };

    if (n == 1) dispatch.template operator()<1>();
    else if (n == 2) dispatch.template operator()<2>();
    else if (n == 3) dispatch.template operator()<3>();
    else if (n == 4) dispatch.template operator()<4>();
    else if (n <= 8) dispatch.template operator()<8>();
    else dispatch.template operator()<16>();
  }
}

inline void LaunchBf16HuffmanGemv(const Bf16HuffmanDeviceView& view, const void* x_ptr, int ldx, float* y, int ldy,
                                  const float* post, int R, bool half_x, bool residual, int out_hidden = 0,
                                  int num_streams = 4, bool use_s2 = false, hipStream_t stream = nullptr) {
  if (R <= 0) return;
  if (out_hidden == 0) out_hidden = view.M;
  if (residual && !IsValidBf16ResidualLayout(view.M, out_hidden, num_streams, ldy, post != nullptr)) {
    std::fprintf(stderr,
                 "FATAL LaunchBf16HuffmanGemv invalid residual layout: M=%d out_hidden=%d num_streams=%d ldy=%d post=%d\n",
                 view.M, out_hidden, num_streams, ldy, post != nullptr ? 1 : 0);
    std::abort();
  }
  if (half_x) {
    if (residual) LaunchBf16HuffmanGemvImpl<true, true>(view, x_ptr, ldx, y, ldy, post, R, out_hidden, num_streams, use_s2, stream);
    else LaunchBf16HuffmanGemvImpl<true, false>(view, x_ptr, ldx, y, ldy, post, R, out_hidden, num_streams, use_s2, stream);
  } else {
    if (residual) LaunchBf16HuffmanGemvImpl<false, true>(view, x_ptr, ldx, y, ldy, post, R, out_hidden, num_streams, use_s2, stream);
    else LaunchBf16HuffmanGemvImpl<false, false>(view, x_ptr, ldx, y, ldy, post, R, out_hidden, num_streams, use_s2, stream);
  }
}

}  // namespace crucible::huff_bf16
