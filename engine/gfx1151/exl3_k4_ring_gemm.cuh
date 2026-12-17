// Wave-specialized 1:7 Producer-Consumer LdsStreamRing EXL3 K=4 GEMM for gfx1151.
//
// 1 producer wave (s_setprio(2)) loads and decodes 4 EXL3 K=4 tiles (64 output cols x 16 K)
// into a 4 KiB double-buffered LDS ring while 7 consumer waves (s_setprio(0), 32 M-rows each ->
// 224 M-rows/WG) run 16x16x16 FP16->FP32 WMMA in lockstep with zero wasted waves and zero spills.
//
// Uses WeightAux = kCacheDefault (0) by default for multi-WG prefill weight reuse in L2/MALL.
#pragma once

#include "common.h"
#include "lds_stream_ring.h"

namespace crucible::exl3_ring_gemm {

using F8 = float __attribute__((ext_vector_type(8)));
using H16 = _Float16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ uint32_t Mul1True16(uint32_t x) {
  uint32_t hi, p;
  asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(hi) : "v"(x), "s"(0x83DC0000u));
  asm("v_mad_u32_u16 %0, %1.l, 0xd12d, %2" : "=v"(p) : "v"(x), "v"(hi));
  return p;
}

__device__ __forceinline__ uint32_t Mul1True16High(uint32_t x) {
  uint32_t hi, p;
  asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[1,1]" : "=v"(hi) : "v"(x), "s"(0x83DC0000u));
  asm("v_mad_u32_u16 %0, %1.h, 0xd12d, %2" : "=v"(p) : "v"(x), "v"(hi));
  return p;
}

__device__ __forceinline__ __half2 Mul1Pair(uint32_t p0, uint32_t p1) {
  const uint32_t s0 = __builtin_amdgcn_sad_u8(p0, 0u, 0x64006400u);
  const uint32_t packed = __builtin_amdgcn_sad_hi_u8(p1, 0u, s0);
  const __half2 h = *reinterpret_cast<const __half2*>(&packed);
  const __half2 inv = __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee));
  const __half2 bias = __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931));
  return __hfma2(h, inv, bias);
}

// Exact 4-window EXL3 K=4 lane decode (matches prefill_moe_tile.h TileDecodeFast<4> bit-for-bit).
// For K=4, K4LaneWindow always yields shift == 20 (32 - shift == 12).
// Window i holds state i in its high 16 bits and state i + 4 in its low 16 bits:
//   q[i] = alignbit(w0, w1, 12 - 4*i) for i = 0..2, q[3] = w1.
__device__ __forceinline__ void DecodeK4Lane(uint32_t w0, uint32_t w1, __half2 P[4]) {
  const uint32_t q[4] = {__builtin_amdgcn_alignbit(w0, w1, 12u),
                         __builtin_amdgcn_alignbit(w0, w1, 8u),
                         __builtin_amdgcn_alignbit(w0, w1, 4u),
                         w1};
  uint32_t p[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = Mul1True16High(q[i]);
    p[i + 4] = Mul1True16(q[i]);
  }
  P[0] = Mul1Pair(p[0], p[1]);
  P[1] = Mul1Pair(p[2], p[3]);
  P[2] = Mul1Pair(p[4], p[5]);
  P[3] = Mul1Pair(p[6], p[7]);
}

__device__ __forceinline__ void K4LaneWindow(int lane, int& d0, int& shift) {
  const int s = (8 * lane + 1) * 4 - 16;
  const int dw = (s - 1 >= 0) ? (s - 1) / 32 : -((32 - s) / 32);
  d0 = ((dw % 32) + 32) % 32;
  shift = s - dw * 32;
}

__device__ __forceinline__ void StoreTileToLds(const __half2 P[4], __half* tile_lds, int lane) {
  const int r0 = (lane & 3) * 2;
  const int c0 = lane >> 2;
  *reinterpret_cast<__half2*>(tile_lds + c0 * 16 + r0) = P[0];
  *reinterpret_cast<__half2*>(tile_lds + c0 * 16 + r0 + 8) = P[1];
  *reinterpret_cast<__half2*>(tile_lds + (c0 + 8) * 16 + r0) = P[2];
  *reinterpret_cast<__half2*>(tile_lds + (c0 + 8) * 16 + r0 + 8) = P[3];
}

// 1:Consumers (default 1:7) zero-spill EXL3 K=4 GEMM: C[M, N] = A[M, K] * dequant(tiles[N/16, K/16, 32])^T.
template <int Consumers = 7, int WeightAux = kCacheDefault>
__global__ void __launch_bounds__((Consumers + 1) * 32) Exl3K4RingGemmKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ A, float* __restrict__ C, int M, int N, int K) {
  static_assert(Consumers >= 1 && Consumers <= 7);
  static_assert(WeightAux == kCacheDefault || WeightAux == kCacheSlcDlc);
  using Ring = LdsStreamRing<2, 1, Consumers>;
  __shared__ Ring ring;
  __shared__ __half b_ring[2][4][256];  // 4,096 B

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  ring.Initialize(tid);
  __syncthreads();

  const int nb0 = blockIdx.x * 4;
  const int m_wg = blockIdx.y * (Consumers * 32);
  const int A_blks = K >> 4;
  const int NB = N >> 4;

  if (wave == 0) {
    __builtin_amdgcn_s_setprio(2);
    int d0, shift;
    K4LaneWindow(lane, d0, shift);
    const uint32_t o0 = static_cast<uint32_t>(d0 * 4);
    const uint32_t o1 = static_cast<uint32_t>(((d0 + 1) & 31) * 4);
    __amdgpu_buffer_rsrc_t trs[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const bool ok = (nb0 + c) < NB;
      const uint32_t rbytes = ok ? static_cast<uint32_t>(A_blks * 128) : 0u;
      const uint32_t* base = ok ? (tiles + static_cast<size_t>(nb0 + c) * A_blks * 32) : tiles;
      trs[c] = StreamRsrc(base, rbytes);
    }
    for (uint32_t a = 0; a < static_cast<uint32_t>(A_blks); ++a) {
      const uint32_t so = a * 128u;
      uint32_t w0[4], w1[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        w0[c] = __builtin_amdgcn_raw_buffer_load_b32(trs[c], o0, so, WeightAux);
        w1[c] = __builtin_amdgcn_raw_buffer_load_b32(trs[c], o1, so, WeightAux);
      }
      ring.WaitWritable(a);
      const uint32_t slot = a & 1u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        __half2 p[4];
        DecodeK4Lane(w0[c], w1[c], p);
        StoreTileToLds(p, &b_ring[slot][c][0], lane);
      }
      ring.Publish(a, lane);
    }
  } else {
    __builtin_amdgcn_s_setprio(0);
    const int cw = wave - 1;
    const int m0 = m_wg + cw * 32;
    F8 acc[2][4] = {};

    for (uint32_t a = 0; a < static_cast<uint32_t>(A_blks); ++a) {
      H16 af0 = {}, af1 = {};
      const int row0 = m0 + (lane & 15);
      const int row1 = m0 + 16 + (lane & 15);
      if (row0 < M) af0 = *reinterpret_cast<const H16*>(A + static_cast<size_t>(row0) * K + a * 16);
      if (row1 < M) af1 = *reinterpret_cast<const H16*>(A + static_cast<size_t>(row1) * K + a * 16);

      ring.WaitReady(a);
      const uint32_t slot = a & 1u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const H16 bf = *reinterpret_cast<const H16*>(&b_ring[slot][c][(lane & 15) * 16]);
        acc[0][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][c]);
        acc[1][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][c]);
      }
      ring.Release(a, lane);
    }

    const int col_in = lane & 15;
    const int par = lane >> 4;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col = (nb0 + c) * 16 + col_in;
      if (col >= N) continue;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int row = m0 + r * 16 + 2 * z + par;
          if (row < M) C[static_cast<size_t>(row) * N + col] = acc[r][c][z];
        }
      }
    }
  }
}

template <int Consumers = 7, int WeightAux = kCacheDefault>
inline void LaunchExl3K4RingGemm(const uint32_t* tiles, const __half* A, float* C, int M, int N, int K,
                                 hipStream_t stream = nullptr) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const dim3 grid((N + 63) / 64, (M + Consumers * 32 - 1) / (Consumers * 32));
  Exl3K4RingGemmKernel<Consumers, WeightAux><<<grid, (Consumers + 1) * 32, 0, stream>>>(tiles, A, C, M, N, K);
}

}  // namespace crucible::exl3_ring_gemm
