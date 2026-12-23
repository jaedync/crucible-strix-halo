// SPDX-License-Identifier: Apache-2.0
// Wave32 gfx1151 EXL3 mul1 (K in {2, 3, 4, 5, 6, 7, 8, 25, 35}) and dense BF16/FP32 linear kernels
// for Meta Muse-Glimmer-1.5-30B target and DFlash2 drafter.
//
// Paths:
//   - Exact mode (CRUCIBLE_EXACT=1) and small rows (R <= 8): pre-transformed WHT-128 + continuous PF=4
//     tile-prefetched GEMV (zero LDS in K-loop, works for arbitrary I including 19,968 and 33,280;
//     identical FP32 accumulation order across R=1,2,4,8 so serial, linear verify, and tree verify match).
//   - Fast B=1 split-K GEMV (!NumericsExact): splits K across S workgroups to saturate 40 CUs on small-O
//     matrices (Q/K/V/Gate, o_proj, mlp_down).
//   - Fast WMMA GEMM (!NumericsExact, R >= 9): pre-transformed WHT-128 + 16x16x16 FP16 WMMA with
//     RM=1 (R<=16 linear verify), RM=2 (R<=32 tree verify), RM=4 (R<=64 C=4 linear), RM=8 (R<=128 C=4 tree/prefill),
//     plus BF16 WMMA for dense BF16 matrices.
#pragma once

#include "../../exl3/exl3.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/common.h"
#include "../../gfx1151/prefill_wmma.h"
#include "../../layers/numerics.h"
#include "dflash_geometry.h"
#include "gpu_arena.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace crucible::muse_glimmer {

inline constexpr int kMaxBatchJobs = 4;  // Q+K+V+Gate (4) or mlp_gate+mlp_up (2) or single (1)

struct MuseExl3Job {
  const uint32_t* tiles = nullptr;
  const __half* suh = nullptr;
  const __half* svh = nullptr;
  const float* input = nullptr;
  float* output = nullptr;
  int k = 0;
  int out_dim = 0;
  int out_stride = 0;
  int first_blk = 0;
};

struct MuseExl3Batch {
  MuseExl3Job jobs[kMaxBatchJobs]{};
  int count = 0;
  int blocks = 0;
  int in_dim = 0;

  void Add(const MuseLinearRef& lin, const float* x, float* y, int out_stride = 0) {
    const int os = out_stride > 0 ? out_stride : lin.out_dim;
    if (count >= kMaxBatchJobs || (count && in_dim != lin.in_dim) || !lin.IsExl3() ||
        !IsSupportedGpuExl3K(lin.k) || !lin.suh || !lin.svh || !x || !y ||
        lin.in_dim <= 0 || (lin.in_dim % 128) != 0 || lin.out_dim <= 0 || (lin.out_dim % 128) != 0 ||
        os < lin.out_dim) {
      throw std::invalid_argument("muse_glimmer: invalid EXL3 projection batch entry");
    }
    in_dim = lin.in_dim;
    jobs[count++] = {lin.tiles, lin.suh, lin.svh, x, y, lin.k, lin.out_dim, os, blocks};
    blocks += lin.out_dim / 128;
  }
};

// Pre-transforms input rows x[0..rows) into FP16 WHT-128 xh[job][row][in_dim].
// Grid: (in_dim / 128, ceil(rows / 8), batch.count), Block: 256 (8 waves).
__global__ void __launch_bounds__(256) MuseExl3WhtInKernel(
    const MuseExl3Batch batch, int rows, __half* __restrict__ xh_base) {
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int c0 = int(blockIdx.x) * 128;
  const int r = int(blockIdx.y) * 8 + w;
  const int j = int(blockIdx.z);
  if (r >= rows || j >= batch.count) return;
  const auto& p = batch.jobs[j];
  __half s_in[4];
  crucible::LinScaleLane(p.suh, c0 + lane * 4, s_in);
  float v[4];
  crucible::LinInLane(p.input + size_t(r) * batch.in_dim + c0 + lane * 4, s_in, v);
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  const H4 h4 = {(_Float16)(v[0] * crucible::kHadNorm), (_Float16)(v[1] * crucible::kHadNorm),
                 (_Float16)(v[2] * crucible::kHadNorm), (_Float16)(v[3] * crucible::kHadNorm)};
  *reinterpret_cast<H4*>(xh_base + (size_t(j) * rows + size_t(r)) * batch.in_dim + c0 + lane * 4) = h4;
}

// ---- Exact & small-row continuous PF=4 EXL3 GEMV on pre-transformed xh ------------------------

template <int K, int R, bool RoundBf16Out, bool Stream>
__device__ __forceinline__ void MuseExl3GemvBody(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ svh,
    const __half* __restrict__ xh, float* __restrict__ dst,
    int I, int out_stride, int rows_live, int blk, float* __restrict__ out_smem) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int q = lane & 3;
  const int A = I >> 4;
  const int b = blk * 8 + wave;
  constexpr int T = crucible::TileDwords(K);
  constexpr int kCache = Stream ? crucible::DecodeStreamCacheHint(4) : 0;
  constexpr int PF = 4;
  const crucible::LaneWindow<K> win(lane);
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);
  const auto rs = crucible::StreamRsrc(tiles + size_t(b) * size_t(A) * size_t(T), uint32_t(A) * uint32_t(T) * 4u);

  auto load_tile = [&](int a_idx, uint32_t dst_w[3]) {
    const int so = a_idx * (T * 4);
    dst_w[0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, kCache);
    dst_w[1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, kCache);
    if constexpr (K >= 5) dst_w[2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, kCache);
    else dst_w[2] = 0u;
  };

  float acc[R][2];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = 0.0f;

  const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(xh);
  const size_t x_row_u32 = size_t(I) >> 1;

  uint32_t ring[PF][3];
#pragma unroll
  for (int f = 0; f < PF; ++f) {
    if (f < A) load_tile(f, ring[f]);
    else ring[f][0] = ring[f][1] = ring[f][2] = 0u;
  }

  for (int a0 = 0; a0 < A; a0 += PF) {
#pragma unroll
    for (int f = 0; f < PF; ++f) {
      const int a = a0 + f;
      if (a >= A) break;
      const uint32_t w0 = ring[f][0], w1 = ring[f][1], w2 = ring[f][2];
      if (a + PF < A) load_tile(a + PF, ring[f]);
      __half2 P[4];
      crucible::DecodeLane<K, crucible::kMulTrue16>(w0, w1, w2, win.shift, P);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r < rows_live) {
          const uint32_t* xr = x_u32 + size_t(r) * x_row_u32 + size_t(a) * 8u;
          const uint32_t xa = xr[q];
          const uint32_t xb = xr[4 + q];
          const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
          const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
          acc[r][0] = crucible::Dot2(P[0], ha, acc[r][0]);
          acc[r][0] = crucible::Dot2(P[1], hb, acc[r][0]);
          acc[r][1] = crucible::Dot2(P[2], ha, acc[r][1]);
          acc[r][1] = crucible::Dot2(P[3], hb, acc[r][1]);
        }
      }
    }
  }

  // Reduce across q = 0..3 and stage [R][128] into LDS for fused WHT-128 output transform.
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (r >= rows_live) break;
    float v0 = acc[r][0];
    v0 = v0 + __shfl_xor(v0, 1);
    v0 = v0 + __shfl_xor(v0, 2);
    float v1 = acc[r][1];
    v1 = v1 + __shfl_xor(v1, 1);
    v1 = v1 + __shfl_xor(v1, 2);
    if (q == 0) {
      const int col = wave * 16 + (lane >> 2);
      out_smem[r * 128 + col] = v0;
      out_smem[r * 128 + col + 8] = v1;
    }
  }
  __syncthreads();

  if (wave < rows_live) {
    const int oc0 = blk * 128 + lane * 4;
    __half sv_h[4];
    crucible::LinScaleLane(svh, oc0, sv_h);
    float v[4];
    crucible::LinOutLane(out_smem + wave * 128 + lane * 4, sv_h, v);
    float* d = dst + size_t(wave) * out_stride + oc0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      d[i] = RoundBf16Out ? DFlashRoundBf16(v[i]) : v[i];
    }
  }
}

template <int R, bool RoundBf16Out, bool Stream>
__device__ __forceinline__ void DispatchMuseExl3Gemv(
    int k, const uint32_t* tiles, const __half* svh, const __half* xh, float* dst,
    int I, int out_stride, int rows_live, int blk, float* out_smem) {
  if (k == 4) MuseExl3GemvBody<4, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_stride, rows_live, blk, out_smem);
  else if (k == 35) MuseExl3GemvBody<35, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_stride, rows_live, blk, out_smem);
  else if (k == 3) MuseExl3GemvBody<3, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_stride, rows_live, blk, out_smem);
  else if (k == 5) MuseExl3GemvBody<5, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_stride, rows_live, blk, out_smem);
  else if (k == 6) MuseExl3GemvBody<6, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_stride, rows_live, blk, out_smem);
  else if (k == 8) MuseExl3GemvBody<8, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_stride, rows_live, blk, out_smem);
  else if (k == 25) MuseExl3GemvBody<25, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_stride, rows_live, blk, out_smem);
  else if (k == 7) MuseExl3GemvBody<7, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_stride, rows_live, blk, out_smem);
  else if (k == 2) MuseExl3GemvBody<2, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_stride, rows_live, blk, out_smem);
}

template <int R, bool RoundBf16Out = false, bool Stream = false>
__global__ void __launch_bounds__(256) MuseExl3GemvProjKernel(
    const MuseExl3Batch batch, int rows_total, const __half* __restrict__ xh_base) {
  __shared__ float out_smem[R * 128];
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxBatchJobs; ++i) {
    if (i < batch.count && int(blockIdx.x) >= batch.jobs[i].first_blk) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = int(blockIdx.x) - p.first_blk;
  const int r0 = int(blockIdx.y) * R;
  const int rows_live = min(R, rows_total - r0);
  if (rows_live <= 0) return;
  DispatchMuseExl3Gemv<R, RoundBf16Out, Stream>(
      p.k, p.tiles, p.svh,
      xh_base + (size_t(index) * rows_total + size_t(r0)) * batch.in_dim,
      p.output + size_t(r0) * p.out_stride,
      batch.in_dim, p.out_stride, rows_live, blk, out_smem);
}

// ---- Fast Split-K B=1 EXL3 GEMV (!NumericsExact, saturates 40 CUs on small-O linears) ----------

template <int K>
__device__ __forceinline__ void MuseExl3Split1Body(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh,
    float* __restrict__ partial_blk, int I, int blk, int s, int splits) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q = lane & 3;
  const int A = I >> 4;
  const int a_begin = (A * s) / splits;
  const int a_end = (A * (s + 1)) / splits;
  const int span = a_end - a_begin;
  const int b = blk * 8 + wave;
  constexpr int T = crucible::TileDwords(K);
  constexpr int kCache = crucible::DecodeStreamCacheHint(4);
  constexpr int PF = 4;
  const crucible::LaneWindow<K> win(lane);
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);
  const auto rs = crucible::StreamRsrc(
      tiles + (size_t(b) * size_t(A) + size_t(a_begin)) * size_t(T), uint32_t(span) * uint32_t(T) * 4u);

  auto load_tile = [&](int rel_a, uint32_t dst_w[3]) {
    const int so = rel_a * (T * 4);
    dst_w[0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, kCache);
    dst_w[1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, kCache);
    if constexpr (K >= 5) dst_w[2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, kCache);
    else dst_w[2] = 0u;
  };

  float acc0 = 0.0f, acc1 = 0.0f;
  const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(xh);
  uint32_t ring[PF][3];
#pragma unroll
  for (int f = 0; f < PF; ++f) {
    if (f < span) load_tile(f, ring[f]);
    else ring[f][0] = ring[f][1] = ring[f][2] = 0u;
  }

  for (int rel0 = 0; rel0 < span; rel0 += PF) {
#pragma unroll
    for (int f = 0; f < PF; ++f) {
      const int rel = rel0 + f;
      if (rel >= span) break;
      const uint32_t w0 = ring[f][0], w1 = ring[f][1], w2 = ring[f][2];
      if (rel + PF < span) load_tile(rel + PF, ring[f]);
      __half2 P[4];
      crucible::DecodeLane<K, crucible::kMulTrue16>(w0, w1, w2, win.shift, P);
      const uint32_t* xr = x_u32 + size_t(a_begin + rel) * 8u;
      const uint32_t xa = xr[q], xb = xr[4 + q];
      const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
      const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
      acc0 = crucible::Dot2(P[0], ha, acc0);
      acc0 = crucible::Dot2(P[1], hb, acc0);
      acc1 = crucible::Dot2(P[2], ha, acc1);
      acc1 = crucible::Dot2(P[3], hb, acc1);
    }
  }
  acc0 += __shfl_xor(acc0, 1);
  acc0 += __shfl_xor(acc0, 2);
  acc1 += __shfl_xor(acc1, 1);
  acc1 += __shfl_xor(acc1, 2);
  if (q == 0) {
    const int col = wave * 16 + (lane >> 2);
    partial_blk[col] = acc0;
    partial_blk[col + 8] = acc1;
  }
}

__global__ void __launch_bounds__(256) MuseExl3Split1Kernel(
    const MuseExl3Batch batch, const __half* __restrict__ xh_base,
    float* __restrict__ partial, int splits) {
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxBatchJobs; ++i) {
    if (i < batch.count && int(blockIdx.x) >= batch.jobs[i].first_blk) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = int(blockIdx.x) - p.first_blk;
  const int s = int(blockIdx.y);
  const int total_o = batch.blocks * 128;
  float* pblk = partial + size_t(s) * total_o + size_t(blockIdx.x) * 128;
  const __half* xh = xh_base + size_t(index) * batch.in_dim;
  if (p.k == 4) MuseExl3Split1Body<4>(p.tiles, xh, pblk, batch.in_dim, blk, s, splits);
  else if (p.k == 35) MuseExl3Split1Body<35>(p.tiles, xh, pblk, batch.in_dim, blk, s, splits);
  else if (p.k == 3) MuseExl3Split1Body<3>(p.tiles, xh, pblk, batch.in_dim, blk, s, splits);
  else if (p.k == 5) MuseExl3Split1Body<5>(p.tiles, xh, pblk, batch.in_dim, blk, s, splits);
  else if (p.k == 6) MuseExl3Split1Body<6>(p.tiles, xh, pblk, batch.in_dim, blk, s, splits);
  else if (p.k == 8) MuseExl3Split1Body<8>(p.tiles, xh, pblk, batch.in_dim, blk, s, splits);
  else if (p.k == 25) MuseExl3Split1Body<25>(p.tiles, xh, pblk, batch.in_dim, blk, s, splits);
  else if (p.k == 7) MuseExl3Split1Body<7>(p.tiles, xh, pblk, batch.in_dim, blk, s, splits);
  else if (p.k == 2) MuseExl3Split1Body<2>(p.tiles, xh, pblk, batch.in_dim, blk, s, splits);
}

template <bool RoundBf16Out = false>
__global__ void __launch_bounds__(32) MuseExl3Split1ReduceKernel(
    const MuseExl3Batch batch, const float* __restrict__ partial, int splits) {
  const int gblk = int(blockIdx.x);
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxBatchJobs; ++i) {
    if (i < batch.count && gblk >= batch.jobs[i].first_blk) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = gblk - p.first_blk;
  const int lane = threadIdx.x & 31;
  const int total_o = batch.blocks * 128;
  const int gcol = gblk * 128 + lane * 4;
  float sum[4] = {};
  for (int s = 0; s < splits; ++s) {
    const float* sp = partial + size_t(s) * total_o + gcol;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] += sp[i];
  }
  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(p.svh, oc0, sv_h);
  float v[4];
  crucible::LinOutLaneAt(sum, sv_h, v, lane);
  float* d = p.output + oc0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = RoundBf16Out ? DFlashRoundBf16(v[i]) : v[i];
}

// ---- Fast Wave32 FP16 WMMA EXL3 GEMM (RM = 1, 2, 4, 8 -> 16, 32, 64, 128 rows) -----------------

__device__ __forceinline__ int MuseWmmaOutCol(int row, int col) {
  return col ^ ((row & 1) << 4);
}

template <int RM>
union MuseWmmaSmem {
  _Float16 xs[RM * 16][128];
  float out_tile[16][128];
};

template <int RM, int K, bool RoundBf16Out>
__device__ __forceinline__ void MuseExl3WmmaBody(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ svh,
    const __half* __restrict__ src_xh, float* __restrict__ dst,
    int I, int out_stride, int rows, int blk, MuseWmmaSmem<RM>& smem) {
  const int tid = threadIdx.x;
  const int w = tid >> 5, lane = tid & 31, row16 = lane & 15;
  const int A = I >> 4;
  const int b_tile = blk * 8 + w;
  constexpr int T = crucible::TileDwords(K);
  const crucible::LaneWindow<K> win(lane);
  const int o0 = win.d0;
  const int o1 = (o0 + 1 < T) ? (o0 + 1) : (o0 + 1 - T);
  const int o2 = (o0 + 2 < T) ? (o0 + 2) : (o0 + 2 - T);
  const uint32_t* tile_base = tiles + size_t(b_tile) * size_t(A) * size_t(T);
  auto load_tile = [&](int a_idx, uint32_t& lw0, uint32_t& lw1, uint32_t& lw2) {
    const uint32_t* tp = tile_base + size_t(a_idx) * size_t(T);
    lw0 = tp[o0];
    lw1 = tp[o1];
    if constexpr (K >= 5) lw2 = tp[o2];
    else lw2 = 0u;
  };

  typedef uint32_t U4 __attribute__((ext_vector_type(4)));
  const int r_in = tid >> 4;
  const int c8 = tid & 15;
  const int r_sw = row16 & 7;

  crucible::GemmF8 acc[RM] = {};
  for (int c0 = 0; c0 < I; c0 += 128) {
    for (int r = r_in; r < rows; r += 16) {
      *reinterpret_cast<U4*>(&smem.xs[r][(c8 ^ (r & 7)) * 8]) =
          *reinterpret_cast<const U4*>(src_xh + size_t(r) * I + c0 + c8 * 8);
    }
    __syncthreads();

    const int a_base = c0 >> 4;
    uint32_t w0, w1, w2;
    load_tile(a_base, w0, w1, w2);
#pragma unroll 1
    for (int sub_a = 0; sub_a < 8; ++sub_a) {
      uint32_t nw0 = 0u, nw1 = 0u, nw2 = 0u;
      if (sub_a + 1 < 8) load_tile(a_base + sub_a + 1, nw0, nw1, nw2);
      __half2 p[4];
      crucible::DecodeLane<K, crucible::kMulTrue16>(w0, w1, w2, win.shift, p);
      const crucible::GemmH16 bw = crucible::GemmBFragment<false>(p, nullptr, lane);
      const int k_c0 = sub_a * 2;
      const int k_c1 = k_c0 + 1;
      const int off0 = (k_c0 ^ r_sw) * 8;
      const int off1 = (k_c1 ^ r_sw) * 8;
#pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        if (rm == 0 || rows > rm * 16) {
          const int rr = rm * 16 + row16;
          crucible::GemmH16 af = {};
          if (rr < rows) {
            U4* ap = reinterpret_cast<U4*>(&af);
            ap[0] = *reinterpret_cast<const U4*>(&smem.xs[rr][off0]);
            ap[1] = *reinterpret_cast<const U4*>(&smem.xs[rr][off1]);
          }
          acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bw, acc[rm]);
          __builtin_amdgcn_sched_barrier(0);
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
      smem.out_tile[row][MuseWmmaOutCol(row, w * 16 + row16)] = acc[h][z];
    }
    __syncthreads();
    const int n_h = min(16, rows - r_base);
    for (int r = w; r < n_h; r += 8) {
      float v[4];
      crucible::LinOutLane(&smem.out_tile[r][MuseWmmaOutCol(r, lane * 4)], sv_h, v);
      float* d = dst + size_t(r_base + r) * out_stride + oc0;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = RoundBf16Out ? DFlashRoundBf16(v[i]) : v[i];
    }
  }
}

template <int RM, bool RoundBf16Out = false>
__global__ void __launch_bounds__(256) MuseExl3WmmaProjKernel(
    const MuseExl3Batch batch, int rows_total, const __half* __restrict__ xh_base) {
  __shared__ __align__(16) MuseWmmaSmem<RM> smem;
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxBatchJobs; ++i) {
    if (i < batch.count && int(blockIdx.x) >= batch.jobs[i].first_blk) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = int(blockIdx.x) - p.first_blk;
  const int r0 = int(blockIdx.y) * (RM * 16);
  const int rows = min(RM * 16, rows_total - r0);
  if (rows <= 0) return;
  const __half* xh = xh_base + (size_t(index) * rows_total + size_t(r0)) * batch.in_dim;
  float* dst = p.output + size_t(r0) * p.out_stride;
  if (p.k == 4) MuseExl3WmmaBody<RM, 4, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_stride, rows, blk, smem);
  else if (p.k == 35) MuseExl3WmmaBody<RM, 35, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_stride, rows, blk, smem);
  else if (p.k == 3) MuseExl3WmmaBody<RM, 3, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_stride, rows, blk, smem);
  else if (p.k == 5) MuseExl3WmmaBody<RM, 5, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_stride, rows, blk, smem);
  else if (p.k == 6) MuseExl3WmmaBody<RM, 6, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_stride, rows, blk, smem);
  else if (p.k == 8) MuseExl3WmmaBody<RM, 8, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_stride, rows, blk, smem);
  else if (p.k == 25) MuseExl3WmmaBody<RM, 25, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_stride, rows, blk, smem);
  else if (p.k == 7) MuseExl3WmmaBody<RM, 7, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_stride, rows, blk, smem);
  else if (p.k == 2) MuseExl3WmmaBody<RM, 2, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_stride, rows, blk, smem);
}

// ---- Dense BF16 and FP32 fallback kernels (exact GEMV + fast BF16 WMMA) -----------------------

template <bool RoundBf16Out = false>
__global__ void __launch_bounds__(256) MuseDenseBf16LinearKernel(
    const float* __restrict__ x, int rows, const uint16_t* __restrict__ w,
    int out_dim, int in_dim, float* __restrict__ out, int out_stride) {
  constexpr int kMaxR = 8;
  const int lane = threadIdx.x & 31;
  const int o = int(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (o >= out_dim) return;
  float acc[kMaxR] = {};
  const uint16_t* wr = w + size_t(o) * size_t(in_dim);
  using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
  const __amdgpu_buffer_rsrc_t wr_rsrc =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(wr), short(0), in_dim * 2, 0x31004000);
  for (int i = lane * 8; i < in_dim; i += 256) {
    const U32x4 raw = __builtin_amdgcn_raw_buffer_load_b128(wr_rsrc, uint32_t(i) * 2u, 0, 0);
    const uint4 u = make_uint4(raw[0], raw[1], raw[2], raw[3]);
    float wv[8];
    wv[0] = __uint_as_float(u.x << 16); wv[1] = __uint_as_float(u.x & 0xFFFF0000u);
    wv[2] = __uint_as_float(u.y << 16); wv[3] = __uint_as_float(u.y & 0xFFFF0000u);
    wv[4] = __uint_as_float(u.z << 16); wv[5] = __uint_as_float(u.z & 0xFFFF0000u);
    wv[6] = __uint_as_float(u.w << 16); wv[7] = __uint_as_float(u.w & 0xFFFF0000u);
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
    if (lane == 0 && r < rows) out[size_t(r) * out_stride + o] = RoundBf16Out ? DFlashRoundBf16(s) : s;
  }
}

template <int RM, bool RoundBf16Out = false>
__global__ void __launch_bounds__(256) MuseDenseBf16WmmaKernel(
    const float* __restrict__ x, int rows, const uint16_t* __restrict__ w,
    int out_dim, int in_dim, float* __restrict__ out, int out_stride) {
  using B16 = short __attribute__((ext_vector_type(16)));
  using F8 = float __attribute__((ext_vector_type(8)));
  using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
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
      out[size_t(r) * out_stride + col] = RoundBf16Out ? DFlashRoundBf16(sum) : sum;
    }
  }
}

template <bool RoundBf16Out = false>
__global__ void __launch_bounds__(256) MuseDenseF32LinearKernel(
    const float* __restrict__ x, int rows, const float* __restrict__ w,
    int out_dim, int in_dim, float* __restrict__ out, int out_stride) {
  const int lane = threadIdx.x & 31;
  const int o = int(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int r = int(blockIdx.y);
  if (o >= out_dim || r >= rows) return;
  const float* xr = x + size_t(r) * in_dim;
  const float* wr = w + size_t(o) * in_dim;
  float acc = 0.0f;
  for (int i = lane; i < in_dim; i += 32) acc = fmaf(xr[i], wr[i], acc);
  const float s = crucible::WaveSum(acc);
  if (lane == 0) out[size_t(r) * out_stride + o] = RoundBf16Out ? DFlashRoundBf16(s) : s;
}

// ---- Host launch helpers ----------------------------------------------------------------------

template <bool RoundBf16Out = false>
inline void LaunchMuseExl3Batch(const MuseExl3Batch& batch, int rows, __half* xh_scratch, size_t xh_cap_halves,
                                float* partial_scratch, size_t partial_cap_floats, hipStream_t stream,
                                bool force_exact = false) {
  if (batch.count <= 0 || rows <= 0 || !xh_scratch) {
    throw std::invalid_argument("muse_glimmer: invalid EXL3 batch launch arguments");
  }
  const size_t need_xh = size_t(batch.count) * size_t(rows) * size_t(batch.in_dim);
  if (need_xh > xh_cap_halves) {
    // Chunk along rows so xh_scratch never overflows.
    const int max_r = int(xh_cap_halves / (size_t(batch.count) * size_t(batch.in_dim)));
    if (max_r < 1) throw std::invalid_argument("muse_glimmer: EXL3 xh scratch too small for 1 row");
    for (int r0 = 0; r0 < rows; r0 += max_r) {
      const int chunk = std::min(max_r, rows - r0);
      MuseExl3Batch sub = batch;
      for (int i = 0; i < sub.count; ++i) {
        sub.jobs[i].input += size_t(r0) * size_t(sub.in_dim);
        sub.jobs[i].output += size_t(r0) * size_t(sub.jobs[i].out_stride);
      }
      LaunchMuseExl3Batch<RoundBf16Out>(sub, chunk, xh_scratch, xh_cap_halves, partial_scratch,
                                        partial_cap_floats, stream, force_exact);
    }
    return;
  }

  const bool exact = force_exact || crucible::NumericsExact();

  // Step 1: Pre-transform WHT-128 inputs once per matrix.
  MuseExl3WhtInKernel<<<dim3(batch.in_dim / 128, (rows + 7) / 8, batch.count), 256, 0, stream>>>(
      batch, rows, xh_scratch);
  HIP_OK(hipGetLastError());

  // Step 2: Fast Split-K for B=1 when output blocks under-saturate 40 CUs.
  if (!exact && rows == 1 && partial_scratch && batch.blocks < 160) {
    const int splits = (batch.blocks <= 68 && batch.in_dim >= 4096) ? 4
                     : (batch.blocks < 160 && batch.in_dim >= 2048) ? 2 : 1;
    const size_t need_p = size_t(splits) * size_t(batch.blocks) * 128u;
    if (splits >= 2 && need_p <= partial_cap_floats) {
      MuseExl3Split1Kernel<<<dim3(batch.blocks, splits), 256, 0, stream>>>(batch, xh_scratch, partial_scratch, splits);
      MuseExl3Split1ReduceKernel<RoundBf16Out><<<batch.blocks, 32, 0, stream>>>(batch, partial_scratch, splits);
      HIP_OK(hipGetLastError());
      return;
    }
  }

  // Step 3: Fast WMMA GEMM for R >= 9 (!NumericsExact): 16, 32, 64, 128-row tiles.
  if (!exact && rows >= 9) {
    if (rows > 64) {
      MuseExl3WmmaProjKernel<8, RoundBf16Out><<<dim3(batch.blocks, (rows + 127) / 128), 256, 0, stream>>>(
          batch, rows, xh_scratch);
    } else if (rows > 32) {
      MuseExl3WmmaProjKernel<4, RoundBf16Out><<<dim3(batch.blocks, (rows + 63) / 64), 256, 0, stream>>>(
          batch, rows, xh_scratch);
    } else if (rows > 16) {
      MuseExl3WmmaProjKernel<2, RoundBf16Out><<<dim3(batch.blocks, (rows + 31) / 32), 256, 0, stream>>>(
          batch, rows, xh_scratch);
    } else {
      MuseExl3WmmaProjKernel<1, RoundBf16Out><<<dim3(batch.blocks, (rows + 15) / 16), 256, 0, stream>>>(
          batch, rows, xh_scratch);
    }
    HIP_OK(hipGetLastError());
    return;
  }

  // Step 4: Exact / small-row GEMV (bit-identical across R=1, 2, 4, 8).
  if (rows == 1) {
    MuseExl3GemvProjKernel<1, RoundBf16Out, true><<<dim3(batch.blocks, 1), 256, 0, stream>>>(batch, 1, xh_scratch);
  } else if (rows == 2) {
    MuseExl3GemvProjKernel<2, RoundBf16Out, false><<<dim3(batch.blocks, 1), 256, 0, stream>>>(batch, 2, xh_scratch);
  } else if (rows <= 4) {
    MuseExl3GemvProjKernel<4, RoundBf16Out, false><<<dim3(batch.blocks, 1), 256, 0, stream>>>(batch, rows, xh_scratch);
  } else {
    MuseExl3GemvProjKernel<8, RoundBf16Out, false><<<dim3(batch.blocks, (rows + 7) / 8), 256, 0, stream>>>(
        batch, rows, xh_scratch);
  }
  HIP_OK(hipGetLastError());
}

template <bool RoundBf16Out = false>
inline void LaunchMuseDenseLinear(const MuseLinearRef& lin, const float* x, int rows, float* y, int out_stride,
                                  hipStream_t stream, bool force_exact = false) {
  const int os = out_stride > 0 ? out_stride : lin.out_dim;
  if (lin.dense_w) {
    MuseDenseF32LinearKernel<RoundBf16Out><<<dim3((lin.out_dim + 7) / 8, rows), 256, 0, stream>>>(
        x, rows, lin.dense_w, lin.out_dim, lin.in_dim, y, os);
    HIP_OK(hipGetLastError());
    return;
  }
  if (!lin.bf16_w) throw std::invalid_argument("muse_glimmer: empty dense linear weight");
  const bool exact = force_exact || crucible::NumericsExact();
  if (!exact && rows >= 4 && (lin.in_dim % 16) == 0 && (lin.out_dim % 16) == 0) {
    if (rows > 32) {
      MuseDenseBf16WmmaKernel<4, RoundBf16Out><<<dim3(lin.out_dim / 16, (rows + 63) / 64), 256, 0, stream>>>(
          x, rows, lin.bf16_w, lin.out_dim, lin.in_dim, y, os);
    } else if (rows > 16) {
      MuseDenseBf16WmmaKernel<2, RoundBf16Out><<<dim3(lin.out_dim / 16, (rows + 31) / 32), 256, 0, stream>>>(
          x, rows, lin.bf16_w, lin.out_dim, lin.in_dim, y, os);
    } else {
      MuseDenseBf16WmmaKernel<1, RoundBf16Out><<<dim3(lin.out_dim / 16, (rows + 15) / 16), 256, 0, stream>>>(
          x, rows, lin.bf16_w, lin.out_dim, lin.in_dim, y, os);
    }
    HIP_OK(hipGetLastError());
    return;
  }
  for (int r0 = 0; r0 < rows; r0 += 8) {
    const int chunk = std::min(8, rows - r0);
    MuseDenseBf16LinearKernel<RoundBf16Out><<<(lin.out_dim + 7) / 8, 256, 0, stream>>>(
        x + size_t(r0) * lin.in_dim, chunk, lin.bf16_w, lin.out_dim, lin.in_dim, y + size_t(r0) * os, os);
  }
  HIP_OK(hipGetLastError());
}

template <bool RoundBf16Out = false>
inline void LaunchMuseLinear(const MuseLinearRef& lin, const float* x, int rows, float* y, int out_stride,
                             __half* xh_scratch, size_t xh_cap_halves, float* partial_scratch,
                             size_t partial_cap_floats, hipStream_t stream, bool force_exact = false) {
  if (lin.IsExl3()) {
    MuseExl3Batch batch;
    batch.Add(lin, x, y, out_stride);
    LaunchMuseExl3Batch<RoundBf16Out>(batch, rows, xh_scratch, xh_cap_halves, partial_scratch,
                                      partial_cap_floats, stream, force_exact);
  } else {
    LaunchMuseDenseLinear<RoundBf16Out>(lin, x, rows, y, out_stride, stream, force_exact);
  }
}

}  // namespace crucible::muse_glimmer
