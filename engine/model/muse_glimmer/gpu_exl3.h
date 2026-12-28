// SPDX-License-Identifier: Apache-2.0
// Wave32 gfx1151 EXL3 mul1 (K in {2, 3, 4, 5, 6, 7, 8, 25, 35}) and dense BF16/FP32 linear kernels
// for Meta Muse-Glimmer-1.5-30B target and DFlash2 drafter.
//
// Paths:
//   - Exact mode (CRUCIBLE_EXACT=1) and rare/mixed-K small rows: pre-transformed WHT-128 + continuous
//     PF=4 tile-prefetched GEMV walking FrontTile or Crucible order in identical tile order (0 ULP).
//   - Fast FrontDecode (!NumericsExact, K in {3,35,4,5,6}, R = 1..4): fused single-launch inline
//     WHT-128 + coalesced b128/b64 kCacheSlcDlc FrontTile streaming + atomic last-split WHT-128 out.
//   - Fast FrontWmmaSplit (!NumericsExact, K in {3,35,4,5,6}, R = 5..32): shared-input packed WHT-128
//     + coalesced FrontTile 8-wave Split-K WMMA (0 K-loop barriers, saturates 40 CUs on R=16/32!).
//   - FrontWmmaSplitPair: two K halves for 33..64 rows when the packed splits fit.
//   - Fast FrontWmmaWide (!NumericsExact, K in {3,35,4,5,6}, R = 33..191): packed WHT-128 + 4-wave
//     NB=2 PrefillWideBody with fused WHT-128 output epilogue (low VGPR, 2x A reuse).
//   - Fast Expand + TileProduct (!NumericsExact, K in {3,35,4,5,6}, R >= 192): Expand-once to FP16 +
//     64x64-per-wave FP16 WMMA with fused WHT-128 output epilogue (gpu_exl3_panel.h).
#pragma once

#include "../../exl3/exl3.h"
#include "../../exl3/front_order.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../exl3/prefill_linear.h"
#include "../../gfx1151/cache_hints.h"
#include "../../gfx1151/common.h"
#include "../../gfx1151/dual_dot.h"
#include "../../gfx1151/prefill_wmma.h"
#include "../../layers/numerics.h"
#include "dflash_geometry.h"
#include "gpu_arena.h"
#include "gpu_exl3_panel.h"
#include "verify_plan.h"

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
  int front_s = 0;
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
    jobs[count++] = {lin.tiles, lin.suh, lin.svh, x, y, lin.k, lin.out_dim, os, blocks, lin.front_s};
    blocks += lin.out_dim / 128;
  }

  bool AllUniformFrontK() const noexcept {
    if (count <= 0) return false;
    const int k0 = jobs[0].k;
    const int s0 = jobs[0].front_s;
    if (!IsMuseFrontExl3K(k0) || s0 < 1) return false;
    if (((in_dim / 128) % s0) != 0) return false;
    for (int i = 1; i < count; ++i) {
      if (jobs[i].k != k0 || jobs[i].front_s != s0) return false;
    }
    return true;
  }

  bool AllSameInput() const noexcept {
    if (count <= 1) return true;
    for (int i = 1; i < count; ++i) {
      if (jobs[i].input != jobs[0].input) return false;
    }
    return true;
  }
};

// Pre-transforms input rows x[0..rows) into row-major FP16 WHT-128 xh[job][row][in_dim].
// Kept exact for CRUCIBLE_EXACT=1 and rare-K fallback.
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

// Shared-input packed WHT-128 transform for fast WMMA paths (!NumericsExact, R in [5..191]).
// Reads shared input x ONCE across all batch.count jobs and writes packed [job][I/16][rows][16] FP16.
// Grid: (in_dim / 128, ceil(rows / 8)), Block: 256 (8 waves).
__global__ void __launch_bounds__(256) MusePackWhtBatchKernel(
    const MuseExl3Batch batch, int rows, __half* __restrict__ xh_base, bool shared_input) {
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int c0 = int(blockIdx.x) * 128;
  const int r = int(blockIdx.y) * 8 + w;
  if (r >= rows) return;
  const int c = c0 + lane * 4;
  const int A = batch.in_dim >> 4;
  const size_t job_elems = size_t(A) * size_t(rows) * 16u;
  const size_t elem_off = (size_t(c >> 4) * size_t(rows) + size_t(r)) * 16u + size_t(c & 15);
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));

  float s_shared[4];
  if (shared_input) {
    const float4 v4 = *reinterpret_cast<const float4*>(batch.jobs[0].input + size_t(r) * batch.in_dim + c);
    s_shared[0] = v4.x; s_shared[1] = v4.y; s_shared[2] = v4.z; s_shared[3] = v4.w;
  }

  for (int j = 0; j < batch.count; ++j) {
    const auto& p = batch.jobs[j];
    float s[4];
    if (shared_input) {
#pragma unroll
      for (int i = 0; i < 4; ++i) s[i] = s_shared[i];
    } else {
      const float4 v4 = *reinterpret_cast<const float4*>(p.input + size_t(r) * batch.in_dim + c);
      s[0] = v4.x; s[1] = v4.y; s[2] = v4.z; s[3] = v4.w;
    }
    __half s_in[4];
    crucible::LinScaleLane(p.suh, c, s_in);
    float v[4];
    crucible::LinInLane<false, true>(s, s_in, v);
    const H4 h4 = {(_Float16)(v[0] * crucible::kHadNorm), (_Float16)(v[1] * crucible::kHadNorm),
                   (_Float16)(v[2] * crucible::kHadNorm), (_Float16)(v[3] * crucible::kHadNorm)};
    *reinterpret_cast<H4*>(xh_base + size_t(j) * job_elems + elem_off) = h4;
  }
}

// ---- Coalesced 4-tile FrontTile loader (shared by FrontDecode and FrontWmmaSplit) --------------

template <int K, int Depth>
struct MuseFrontWindow {
  using U4 = unsigned int __attribute__((ext_vector_type(4)));
  using U2 = unsigned int __attribute__((ext_vector_type(2)));
  static constexpr int kT = crucible::TileDwords(K);
  static constexpr int kWords = crucible::kFrontTiles * kT;
  static constexpr int kChunkBytes = kWords * 4;
  static constexpr int kU4Lanes = (kWords >= 128) ? 32 : (kWords / 4);
  static constexpr bool kHasHi32 = (K == 5);
  static constexpr bool kHasHi64 = (K == 6);

  __amdgpu_buffer_rsrc_t rs;
  uint32_t stride;
  uint32_t extent;
  U4 lo[Depth];
  uint32_t hi32[kHasHi32 ? Depth : 1];
  U2 hi64[kHasHi64 ? Depth : 1];

  __device__ __forceinline__ void Load(int step, int d, int lane) {
    const uint32_t step_off = uint32_t(step) * stride;
    if constexpr (kU4Lanes < 32) {
      const uint32_t voff = (lane < kU4Lanes) ? (uint32_t(lane) * 16u + step_off) : extent;
      lo[d] = crucible::LoadB128<crucible::kCacheSlcDlc>(rs, voff, 0);
    } else {
      lo[d] = crucible::LoadB128<crucible::kCacheSlcDlc>(rs, uint32_t(lane) * 16u + step_off, 0);
    }
    if constexpr (kHasHi32) {
      hi32[d] = __builtin_amdgcn_raw_buffer_load_b32(rs, uint32_t(lane) * 4u + step_off, 512,
                                                     crucible::kCacheSlcDlc);
    }
    if constexpr (kHasHi64) {
      hi64[d] = __builtin_amdgcn_raw_buffer_load_b64(rs, uint32_t(lane) * 8u + step_off, 512,
                                                     crucible::kCacheSlcDlc);
    }
    __builtin_amdgcn_sched_barrier(0);
  }

  __device__ __forceinline__ void StoreLds(int d, int lane, uint32_t* tile) const {
    if constexpr (kU4Lanes < 32) {
      if (lane < kU4Lanes) reinterpret_cast<U4*>(tile)[lane] = lo[d];
    } else {
      reinterpret_cast<U4*>(tile)[lane] = lo[d];
    }
    if constexpr (kHasHi32) tile[128 + lane] = hi32[d];
    if constexpr (kHasHi64) reinterpret_cast<U2*>(tile + 128)[lane] = hi64[d];
  }
};

// ---- Fast Fused Single-Launch 8-Wave FrontDecode (K in {3,35,4,5,6}, R = 1, 2, 4) --------------
// 8 waves = 256 threads own ALL 8 column blocks of one 128-col FrontTile chunk together (100%
// contiguous DRAM sweep, 205-228 GB/s!), inline WHT-128 into LDS xs, coalesced b128/b64 kCacheSlcDlc
// loads (Depth=2), direct LDS WHT-128 epilogue with zero partials/atomics when splits == 1 (lm_head),
// and atomic last-split reduction when splits > 1.
// Grid: batch.blocks * S, Block: 256 (8 waves). Dynamic LDS: max(R * span * 32, R * 512) bytes.
template <int K, int R, bool RoundBf16Out = false>
__global__ void __launch_bounds__(256) MuseFrontDecodeKernel(
    const MuseExl3Batch batch, int rows_live, int splits,
    float* __restrict__ partial, unsigned* __restrict__ done) {
  static_assert(R == 1 || R == 2 || R == 4);
  constexpr int kWaves = 8;
  constexpr int kDepth = 2;
  constexpr int T = crucible::TileDwords(K);
  constexpr int kWords = crucible::kFrontTiles * T;

  __shared__ __align__(16) uint32_t weight[kWaves][kWords];
  __shared__ int last;
  extern __shared__ __align__(16) uint32_t xs[];

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int split_id = int(blockIdx.x) / batch.blocks;
  const int gblk = int(blockIdx.x) - split_id * batch.blocks;

  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxBatchJobs; ++i) {
    if (i < batch.count && gblk >= batch.jobs[i].first_blk) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = gblk - p.first_blk;
  const int I = batch.in_dim;
  const int A = I >> 4;
  const int B = p.out_dim >> 4;
  const int span = A / splits;
  const int steps = span / crucible::kFrontTiles;
  const int col = blk * 8 + wave;

  // FrontTile contiguous chunk cursor: Tile(step) = (split_id * B + col) * 4 + step * (B * S * 4).
  const size_t first_tile = (size_t(split_id) * size_t(B) + size_t(col)) * size_t(crucible::kFrontTiles);
  const uint32_t stride_bytes = uint32_t(size_t(B) * size_t(splits) * size_t(crucible::kFrontTiles) * size_t(T) * 4u);
  const uint32_t extent_bytes = uint32_t(steps - 1) * stride_bytes + uint32_t(kWords) * 4u;
  const auto rs = crucible::StreamRsrc(p.tiles + first_tile * size_t(T), extent_bytes);
  MuseFrontWindow<K, kDepth> win{rs, stride_bytes, extent_bytes, {}, {}, {}};

  // Issue initial weight prefetches BEFORE inline WHT-128 so global loads overlap with WHT math.
  win.Load(0, 0, lane);
  win.Load(1, 1, lane);

  // Inline WHT-128 of split `split_id` directly from p.input into LDS xs[R][span * 16 halves].
  const int wht_blocks = span >> 3;
  const int c_split0 = split_id * (I / splits);
  for (int i = wave; i < R * wht_blocks; i += kWaves) {
    const int r = i / wht_blocks;
    const int wb = i - r * wht_blocks;
    const int c = c_split0 + wb * 128 + lane * 4;
    __half s_in[4];
    crucible::LinScaleLane(p.suh, c, s_in);
    float v[4];
    if (r < rows_live) {
      crucible::LinInLane<false, true>(p.input + size_t(r) * I + c, s_in, v);
    } else {
      v[0] = v[1] = v[2] = v[3] = 0.0f;
    }
    __half h4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h4[j] = __float2half(v[j] * crucible::kHadNorm);
    __builtin_memcpy(reinterpret_cast<__half*>(xs) + (size_t(r) * size_t(span) * 16u) + wb * 128 + lane * 4,
                     h4, sizeof(h4));
  }
  __syncthreads();

  uint32_t* tile = weight[wave];
  const crucible::LaneWindow<K> lw(lane);
  const int q = lane & 3;
  float acc[R][2];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = 0.0f;

#pragma unroll 1
  for (int s = 0; s < steps; s += kDepth) {
#pragma unroll
    for (int d = 0; d < kDepth; ++d) {
      if (s + d >= steps) break;
      __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      win.StoreLds(d, lane, tile);
      __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      win.Load(s + d + kDepth, d, lane);
#pragma unroll
      for (int f = 0; f < crucible::kFrontTiles; ++f) {
        const uint32_t* t = tile + f * T;
        __half2 p2[4];
        crucible::DecodeLane<K, crucible::kMulTrue16>(
            t[lw.d0], t[(lw.d0 + 1) % T], (K >= 5 ? t[(lw.d0 + 2) % T] : 0u), lw.shift, p2);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const auto* x = reinterpret_cast<const __half2*>(xs) +
                          (r * span + (s + d) * crucible::kFrontTiles + f) * 8 + q;
          crucible::DualDot2(p2, x[0], x[4], acc[r][0], acc[r][1]);
        }
      }
    }
  }

  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(p.svh, oc0, sv_h);

  // S == 1 fast path (e.g. lm_head): reuse xs LDS directly for WHT-128 output (0 partial traffic, 0 atomics).
  if (splits == 1) {
    __syncthreads();
    float* out_smem = reinterpret_cast<float*>(xs);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r >= rows_live) break;
      float v0 = acc[r][0];
      v0 += __shfl_xor(v0, 1);
      v0 += __shfl_xor(v0, 2);
      float v1 = acc[r][1];
      v1 += __shfl_xor(v1, 1);
      v1 += __shfl_xor(v1, 2);
      if (q == 0) {
        const int c128 = wave * 16 + (lane >> 2);
        out_smem[r * 128 + c128] = v0;
        out_smem[r * 128 + c128 + 8] = v1;
      }
    }
    __syncthreads();
    if (wave < rows_live) {
      float v[4];
      crucible::LinOutLaneAt(out_smem + wave * 128 + lane * 4, sv_h, v, lane);
      float* out = p.output + size_t(wave) * p.out_stride + oc0;
#pragma unroll
      for (int j = 0; j < 4; ++j) out[j] = RoundBf16Out ? DFlashRoundBf16(v[j]) : v[j];
    }
    return;
  }

  // S > 1 Split-K path: write all 128 columns of this split and reduce on the last split.
  const size_t total_o = size_t(batch.blocks) * 128u;
  const size_t col_base = size_t(gblk) * 128u + size_t(wave) * 16u + size_t(lane >> 2);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (r >= rows_live) break;
    float v0 = acc[r][0];
    v0 += __shfl_xor(v0, 1);
    v0 += __shfl_xor(v0, 2);
    float v1 = acc[r][1];
    v1 += __shfl_xor(v1, 1);
    v1 += __shfl_xor(v1, 2);
    if (q == 0) {
      float* dst_p = partial + (size_t(split_id) * size_t(rows_live) + size_t(r)) * total_o + col_base;
      dst_p[0] = v0;
      dst_p[8] = v1;
    }
  }

  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned* dc = done + gblk;
    last = (__hip_atomic_fetch_add(dc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == unsigned(splits - 1));
    if (last) __hip_atomic_store(dc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (last) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const size_t gcol = size_t(gblk) * 128u + size_t(lane * 4);
    if (wave < rows_live) {
      float sum[4] = {};
      for (int si = 0; si < splits; ++si) {
        const float* sp = partial + (size_t(si) * size_t(rows_live) + size_t(wave)) * total_o + gcol;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] += sp[j];
      }
      float v[4];
      crucible::LinOutLaneAt(sum, sv_h, v, lane);
      float* out = p.output + size_t(wave) * p.out_stride + oc0;
#pragma unroll
      for (int j = 0; j < 4; ++j) out[j] = RoundBf16Out ? DFlashRoundBf16(v[j]) : v[j];
    }
  }
}

// The last group reduces in split order, independent of which group finished first.
template <int RM, bool RoundBf16Out>
__device__ __forceinline__ void MuseFinishFrontSplit(
    const MuseExl3Job& p, int blocks, int gblk, int oc0, const __half* sv_h,
    int rows, int splits, int split_id, const crucible::GemmF8* acc, float* partial, unsigned* done) {
  __shared__ int last;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const size_t total_o = size_t(blocks) * 128u;
  float* p_split = partial + size_t(split_id) * size_t(rows) * total_o +
                   size_t(gblk) * 128u + size_t(wave) * 16u + size_t(lane & 15);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = r * 16 + 2 * z + (lane >> 4);
      if (row < rows) p_split[size_t(row) * total_o] = acc[r][z];
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned* dc = done + gblk;
    last = (__hip_atomic_fetch_add(dc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == unsigned(splits - 1));
    if (last) __hip_atomic_store(dc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (last) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const size_t gcol = size_t(gblk) * 128u + size_t(lane * 4);
    for (int r = wave; r < rows; r += 8) {
      float sum[4] = {};
      for (int si = 0; si < splits; ++si) {
        const float* sp = partial + (size_t(si) * size_t(rows) + size_t(r)) * total_o + gcol;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] += sp[j];
      }
      float v[4];
      crucible::LinOutLaneAt(sum, sv_h, v, lane);
      float* out = p.output + size_t(r) * p.out_stride + oc0;
#pragma unroll
      for (int j = 0; j < 4; ++j) out[j] = RoundBf16Out ? DFlashRoundBf16(v[j]) : v[j];
    }
  }
}

// Start at the first physical split of a contiguous K half. The stride
// between chunks still includes all physical splits of the packed matrix.
struct MuseFrontHalfColumns {
  int base;
  static constexpr int column_step = crucible::kFrontTiles;
  int extent;
  crucible::PrefillTileWalk walk;

  __device__ int Extent(int) const { return extent; }
  __device__ int Offset(int) {
    walk.Next();
    return walk.base;
  }
};

// Eight waves cover 128 columns. Each pair of groups reads a strip once
// across all 64 rows without staging another copy of the packed weights.
template <int K, bool RoundBf16Out>
__global__ void __launch_bounds__(256) MuseFrontWmmaSplitPairKernel(
    const MuseExl3Batch batch, int rows, const __half* __restrict__ xh,
    float* __restrict__ partial, unsigned* __restrict__ done) {
  __shared__ __align__(16) uint32_t stage[8 * crucible::kGemmWaveWords];
  const int part = int(blockIdx.x) & 1;
  const int gblk = int(blockIdx.x) >> 1;
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxBatchJobs; ++i) {
    if (i < batch.count && gblk >= batch.jobs[i].first_blk) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = gblk - p.first_blk;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int col = blk * 8 + wave;
  const int first = part * (p.front_s / 2);
  const int base = (first * (p.out_dim / 16) + col) * crucible::kFrontTiles;
  const size_t job_size = size_t(rows) * batch.in_dim;
  const auto* x = xh + index * job_size + part * (job_size / 2);
  crucible::Exl3GemmJob job{p.tiles, x, nullptr, nullptr, batch.in_dim, p.out_dim, rows, 1, K, rows, p.front_s};
  const MuseFrontHalfColumns columns{base, (job.I / 16) * (job.O / 16) - base, crucible::PrefillTileWalk(job)};
  job.I /= 2;
  crucible::GemmF8 acc[4];
  crucible::PrefillWideBody<K, 4, 1, true, false, false>(job, {0, 0, 0, blk * 8}, stage, acc, columns);
  const int oc0 = blk * 128 + (threadIdx.x & 31) * 4;
  __half sv_h[4];
  crucible::LinScaleLane(p.svh, oc0, sv_h);
  MuseFinishFrontSplit<4, RoundBf16Out>(p, batch.blocks, gblk, oc0, sv_h, rows, 2, part, acc, partial, done);
}

// ---- Fast Split-K FrontTile WMMA (K in {3,35,4,5,6}, RM = 1 for R=5..16, RM = 2 for R=17..32) --
// 8 waves = 128 output cols, coalesced FrontTile b128/b64 kCacheSlcDlc loads, packed [I/16][R][16] x,
// ZERO __syncthreads() in K-loop, direct LDS WHT-128 epilogue when S==1 or atomic Split-K reduce when S>1.
// Grid: batch.blocks * S, Block: 256.
template <int K, int RM, bool RoundBf16Out = false>
__global__ void __launch_bounds__(256) MuseFrontWmmaSplitKernel(
    const MuseExl3Batch batch, int rows, int splits, const __half* __restrict__ xh_base,
    float* __restrict__ partial, unsigned* __restrict__ done) {
  static_assert(RM == 1 || RM == 2);
  constexpr int T = crucible::TileDwords(K);
  constexpr int kWords = crucible::kFrontTiles * T;
  constexpr int kPad = 132;
  union Smem {
    struct {
      uint32_t w_chunk[8][kWords];
      uint32_t b_stage[8 * crucible::kGemmWaveWords];
    } kl;
    float out_stage[16][kPad];
  };
  __shared__ __align__(16) Smem smem;

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int split_id = int(blockIdx.x) / batch.blocks;
  const int gblk = int(blockIdx.x) - split_id * batch.blocks;

  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxBatchJobs; ++i) {
    if (i < batch.count && gblk >= batch.jobs[i].first_blk) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = gblk - p.first_blk;
  const int I = batch.in_dim;
  const int A = I >> 4;
  const int B = p.out_dim >> 4;
  const int span = A / splits;
  const int steps = span / crucible::kFrontTiles;
  const int b = blk * 8 + wave;

  const size_t first_tile = (size_t(split_id) * size_t(B) + size_t(b)) * size_t(crucible::kFrontTiles);
  const uint32_t stride_bytes = uint32_t(size_t(B) * size_t(splits) * size_t(crucible::kFrontTiles) * size_t(T) * 4u);
  const uint32_t extent_bytes = uint32_t(steps - 1) * stride_bytes + uint32_t(kWords) * 4u;
  const auto rs = crucible::StreamRsrc(p.tiles + first_tile * size_t(T), extent_bytes);
  MuseFrontWindow<K, 2> win{rs, stride_bytes, extent_bytes, {}, {}, {}};
  win.Load(0, 0, lane);
  win.Load(1, 1, lane);

  const size_t job_elems = size_t(A) * size_t(rows) * 16u;
  const uint32_t xbytes = uint32_t(job_elems * 2u);
  const auto xrs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(xh_base + size_t(index) * job_elems), xbytes);
  const int astep = rows * 32;
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = r * 16 + (lane & 15);
    xo[r] = (row < rows) ? uint32_t(row) * 32u : xbytes;
  }

  uint32_t* w_tile = smem.kl.w_chunk[wave];
  uint32_t* b_wave = smem.kl.b_stage + wave * crucible::kGemmWaveWords;
  const crucible::LaneWindow<K> lw(lane);
  crucible::GemmF8 acc[RM] = {};
  const int a_start = split_id * span;

#pragma unroll 1
  for (int step = 0; step < steps; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      if (step + d >= steps) break;
      __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      win.StoreLds(d, lane, w_tile);
      __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      win.Load(step + d + 2, d, lane);
#pragma unroll
      for (int f = 0; f < crucible::kFrontTiles; ++f) {
        const int a = a_start + (step + d) * crucible::kFrontTiles + f;
        crucible::GemmH16 afr[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r) {
          afr[r] = crucible::GemmAFragment<false>(xrs, xo[r], a, nullptr, 0, astep);
        }
        const uint32_t* t = w_tile + f * T;
        __half2 p2[4];
        crucible::DecodeLane<K, crucible::kMulTrue16>(
            t[lw.d0], t[(lw.d0 + 1) % T], (K >= 5 ? t[(lw.d0 + 2) % T] : 0u), lw.shift, p2);
        const crucible::GemmH16 bf = crucible::GemmBFragment<true>(p2, b_wave, lane);
#pragma unroll
        for (int r = 0; r < RM; ++r) {
          acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr[r], bf, acc[r]);
        }
      }
    }
  }

  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(p.svh, oc0, sv_h);

  // S == 1 fast path (e.g. lm_head): direct LDS WHT-128 epilogue with zero partial memory traffic.
  if (splits == 1) {
#pragma unroll
    for (int r = 0; r < RM; ++r) {
      const int r_base = r * 16;
      if (r_base >= rows) break;
      __syncthreads();
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        smem.out_stage[2 * z + (lane >> 4)][wave * 16 + (lane & 15)] = acc[r][z];
      }
      __syncthreads();
      const int n_r = min(16, rows - r_base);
      for (int lr = wave; lr < n_r; lr += 8) {
        float v[4];
        crucible::LinOutLaneAt(&smem.out_stage[lr][lane * 4], sv_h, v, lane);
        float* out = p.output + size_t(r_base + lr) * p.out_stride + oc0;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = RoundBf16Out ? DFlashRoundBf16(v[j]) : v[j];
      }
    }
    return;
  }

  MuseFinishFrontSplit<RM, RoundBf16Out>(p, batch.blocks, gblk, oc0, sv_h, rows, splits, split_id, acc, partial, done);
}

// ---- Fast Mid-Batch NB=2 FrontTile WMMA (K in {3,35,4,5,6}, RM = 2 or 4, R in [33..191]) ------
// 4 waves = 128 threads, NB = 2 column tiles per wave (128 output cols), 8.4 KB LDS, fused WHT-128 out.
// Flatten two RM=4 tiles into x. Other shapes use a 2D grid.
template <int K, int RM, bool RoundBf16Out = false>
__global__ void __launch_bounds__(128) MuseFrontWmmaWideKernel(
    const MuseExl3Batch batch, int rows, const __half* __restrict__ xh_base) {
  static_assert(RM == 2 || RM == 4);
  constexpr int kNB = 2;
  constexpr int kWaves = 4;
  constexpr int kPad = 132;
  __shared__ __align__(16) float stage[16 * kPad];

  // Adjacent groups share a weight strip for the two 64-row tree tiles.
  // PrefillWideBody uses cacheable weight loads (aux=0), unlike FrontDecode.
  const bool paired = RM == 4 && rows > 64 && rows <= 128;
  const int gblk = paired ? int(blockIdx.x) >> 1 : int(blockIdx.x);
  const int tile = paired ? int(blockIdx.x) & 1 : int(blockIdx.y);
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxBatchJobs; ++i) {
    if (i < batch.count && gblk >= batch.jobs[i].first_blk) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = gblk - p.first_blk;
  const int m0 = tile * (RM * 16);
  if (m0 >= rows) return;

  const size_t job_elems = size_t(batch.in_dim >> 4) * size_t(rows) * 16u;
  crucible::Exl3GemmJob ej{};
  ej.tiles = p.tiles;
  ej.x = xh_base + size_t(index) * job_elems;
  ej.partial = nullptr;
  ej.row_ids = nullptr;
  ej.I = batch.in_dim;
  ej.O = p.out_dim;
  ej.M = rows;
  ej.S = 1;
  ej.K = K;
  ej.Xrows = rows;
  ej.front_s = p.front_s;
  crucible::Exl3GemmItem eit{0, 0, m0, blk * 8};

  crucible::GemmF8 acc[kNB * RM];
  crucible::PrefillWideBody<K, RM, kNB, /*EARLY_A=*/true, /*SKIP=*/false, /*ORDER=*/false,
                            /*HALF_OUT=*/false, /*FRONT=*/true>(
      ej, eit, reinterpret_cast<uint32_t*>(stage), acc);

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(p.svh, oc0, sv_h);

#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row0 = m0 + r * 16;
    if (row0 >= rows) break;
    __syncthreads();
#pragma unroll
    for (int nb = 0; nb < kNB; ++nb) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        stage[(2 * z + (lane >> 4)) * kPad + (wave * kNB + nb) * 16 + (lane & 15)] = acc[nb * RM + r][z];
      }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 16 / kWaves; ++h) {
      const int lr = wave * (16 / kWaves) + h;
      const int row = row0 + lr;
      if (row >= rows) break;
      float v[4];
      crucible::LinOutLaneAt(&stage[lr * kPad + lane * 4], sv_h, v, lane);
      float* out = p.output + size_t(row) * p.out_stride + oc0;
#pragma unroll
      for (int j = 0; j < 4; ++j) out[j] = RoundBf16Out ? DFlashRoundBf16(v[j]) : v[j];
    }
  }
}

// ---- Exact & small-row continuous PF=4 EXL3 GEMV (0 ULP exact for FrontTile & Crucible) --------

template <int K, int R, bool RoundBf16Out, bool Stream>
__device__ __forceinline__ void MuseExl3GemvBody(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ svh,
    const __half* __restrict__ xh, float* __restrict__ dst,
    int I, int out_dim, int out_stride, int rows_live, int blk, int front_s, float* __restrict__ out_smem) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int q = lane & 3;
  const int A = I >> 4;
  const int B = out_dim >> 4;
  const int b = blk * 8 + wave;
  constexpr int T = crucible::TileDwords(K);
  constexpr int kCache = Stream ? crucible::DecodeStreamCacheHint(4) : 0;
  constexpr int PF = 4;
  const crucible::LaneWindow<K> win(lane);
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);

  const int span = front_s > 0 ? (A / front_s) : A;
  const int split_tiles = (B >> 3) * 32;
  const int jump_tiles = front_s * split_tiles;
  const size_t col_tile = front_s > 0 ? (size_t(blk) * 32u + size_t(wave) * 4u) : (size_t(b) * size_t(A));
  const uint32_t rs_bytes = front_s > 0
      ? uint32_t((size_t(A) * size_t(B) - col_tile) * size_t(T) * 4u)
      : uint32_t(size_t(A) * size_t(T) * 4u);
  const auto rs = crucible::StreamRsrc(tiles + col_tile * size_t(T), rs_bytes);

  auto load_tile = [&](int a_idx, uint32_t dst_w[3]) {
    size_t rel_tile = size_t(a_idx);
    if (front_s > 0) {
      const int si = a_idx / span;
      const int a2 = a_idx - si * span;
      rel_tile = size_t(a2 >> 2) * size_t(jump_tiles) + size_t(si) * size_t(split_tiles) + size_t(a2 & 3);
    }
    const int so = int(rel_tile * size_t(T) * 4u);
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
    int I, int out_dim, int out_stride, int rows_live, int blk, int front_s, float* out_smem) {
  if (k == 4) MuseExl3GemvBody<4, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_dim, out_stride, rows_live, blk, front_s, out_smem);
  else if (k == 35) MuseExl3GemvBody<35, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_dim, out_stride, rows_live, blk, front_s, out_smem);
  else if (k == 3) MuseExl3GemvBody<3, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_dim, out_stride, rows_live, blk, front_s, out_smem);
  else if (k == 5) MuseExl3GemvBody<5, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_dim, out_stride, rows_live, blk, front_s, out_smem);
  else if (k == 6) MuseExl3GemvBody<6, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_dim, out_stride, rows_live, blk, front_s, out_smem);
  else if (k == 8) MuseExl3GemvBody<8, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_dim, out_stride, rows_live, blk, front_s, out_smem);
  else if (k == 25) MuseExl3GemvBody<25, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_dim, out_stride, rows_live, blk, front_s, out_smem);
  else if (k == 7) MuseExl3GemvBody<7, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_dim, out_stride, rows_live, blk, front_s, out_smem);
  else if (k == 2) MuseExl3GemvBody<2, R, RoundBf16Out, Stream>(tiles, svh, xh, dst, I, out_dim, out_stride, rows_live, blk, front_s, out_smem);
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
      batch.in_dim, p.out_dim, p.out_stride, rows_live, blk, p.front_s, out_smem);
}

// ---- Generic fallback WMMA (for rare K in {2,25,7,8} or mixed-K synthetic batches) --------------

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
    int I, int out_dim, int out_stride, int rows, int blk, int front_s, MuseWmmaSmem<RM>& smem) {
  const int tid = threadIdx.x;
  const int w = tid >> 5, lane = tid & 31, row16 = lane & 15;
  const int A = I >> 4;
  const int B = out_dim >> 4;
  const int b_tile = blk * 8 + w;
  constexpr int T = crucible::TileDwords(K);
  const crucible::LaneWindow<K> win(lane);
  const int o0 = win.d0;
  const int o1 = (o0 + 1 < T) ? (o0 + 1) : (o0 + 1 - T);
  const int o2 = (o0 + 2 < T) ? (o0 + 2) : (o0 + 2 - T);
  const int span = front_s > 0 ? (A / front_s) : A;
  const int split_tiles = (B >> 3) * 32;
  const int jump_tiles = front_s * split_tiles;
  const size_t col_tile = front_s > 0 ? (size_t(blk) * 32u + size_t(w) * 4u) : (size_t(b_tile) * size_t(A));
  const uint32_t* tile_base = tiles + col_tile * size_t(T);
  auto load_tile = [&](int a_idx, uint32_t& lw0, uint32_t& lw1, uint32_t& lw2) {
    size_t rel_tile = size_t(a_idx);
    if (front_s > 0) {
      const int si = a_idx / span;
      const int a2 = a_idx - si * span;
      rel_tile = size_t(a2 >> 2) * size_t(jump_tiles) + size_t(si) * size_t(split_tiles) + size_t(a2 & 3);
    }
    const uint32_t* tp = tile_base + rel_tile * size_t(T);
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
  if (p.k == 4) MuseExl3WmmaBody<RM, 4, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_dim, p.out_stride, rows, blk, p.front_s, smem);
  else if (p.k == 35) MuseExl3WmmaBody<RM, 35, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_dim, p.out_stride, rows, blk, p.front_s, smem);
  else if (p.k == 3) MuseExl3WmmaBody<RM, 3, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_dim, p.out_stride, rows, blk, p.front_s, smem);
  else if (p.k == 5) MuseExl3WmmaBody<RM, 5, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_dim, p.out_stride, rows, blk, p.front_s, smem);
  else if (p.k == 6) MuseExl3WmmaBody<RM, 6, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_dim, p.out_stride, rows, blk, p.front_s, smem);
  else if (p.k == 8) MuseExl3WmmaBody<RM, 8, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_dim, p.out_stride, rows, blk, p.front_s, smem);
  else if (p.k == 25) MuseExl3WmmaBody<RM, 25, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_dim, p.out_stride, rows, blk, p.front_s, smem);
  else if (p.k == 7) MuseExl3WmmaBody<RM, 7, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_dim, p.out_stride, rows, blk, p.front_s, smem);
  else if (p.k == 2) MuseExl3WmmaBody<RM, 2, RoundBf16Out>(p.tiles, p.svh, xh, dst, batch.in_dim, p.out_dim, p.out_stride, rows, blk, p.front_s, smem);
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

// Each wave reuses four filters across eight patches. Retain the scalar FP32 reduction order.
// Both supported vision towers have a multiple of 32 output channels.
__global__ void __launch_bounds__(256) VisionPatchLinearKernel(
    const float* __restrict__ x, const float* __restrict__ weight, int rows, int hidden, float* __restrict__ out) {
  constexpr int width = VisionGeometry::patch_dim;
  const int lane = threadIdx.x & 31, row = blockIdx.y * 8, col = blockIdx.x * 32 + (threadIdx.x >> 5) * 4;
  float sums[8][4] = {};
#pragma unroll 2
  for (int k = lane; k < width; k += 32) {
    float w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = weight[(col + j) * width + k];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = x[min(row + i, rows - 1) * width + k];
#pragma unroll
      for (int j = 0; j < 4; ++j) sums[i][j] = fmaf(value, w[j], sums[i][j]);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float result = crucible::WaveSum(sums[i][j]);
      if (!lane && row + i < rows) out[(row + i) * hidden + col + j] = result;
    }
  }
}

// ---- Host launch helpers ----------------------------------------------------------------------

template <int K, bool RoundBf16Out>
inline void LaunchMuseFrontDecodeForK(const MuseExl3Batch& batch, int rows, int splits, size_t lds_bytes,
                                      float* partial, unsigned* done, hipStream_t stream) {
  const int grid = batch.blocks * splits;
  if (rows == 1) {
    MuseFrontDecodeKernel<K, 1, RoundBf16Out><<<grid, 256, lds_bytes, stream>>>(batch, 1, splits, partial, done);
  } else if (rows == 2) {
    MuseFrontDecodeKernel<K, 2, RoundBf16Out><<<grid, 256, lds_bytes, stream>>>(batch, 2, splits, partial, done);
  } else {
    MuseFrontDecodeKernel<K, 4, RoundBf16Out><<<grid, 256, lds_bytes, stream>>>(batch, rows, splits, partial, done);
  }
}

template <int K, bool RoundBf16Out>
inline void LaunchMuseFrontWmmaSplitForK(const MuseExl3Batch& batch, int rows, int splits,
                                         const __half* xh_scratch, float* partial, unsigned* done,
                                         hipStream_t stream) {
  const int grid = batch.blocks * splits;
  if (rows <= 16) {
    MuseFrontWmmaSplitKernel<K, 1, RoundBf16Out><<<grid, 256, 0, stream>>>(batch, rows, splits, xh_scratch, partial, done);
  } else {
    MuseFrontWmmaSplitKernel<K, 2, RoundBf16Out><<<grid, 256, 0, stream>>>(batch, rows, splits, xh_scratch, partial, done);
  }
}

template <int K, bool RoundBf16Out>
inline void LaunchMuseFrontWmmaWideForK(const MuseExl3Batch& batch, int rows, const __half* xh_scratch,
                                        hipStream_t stream) {
  if (rows <= 64 && batch.blocks <= 68) {
    MuseFrontWmmaWideKernel<K, 2, RoundBf16Out><<<dim3(batch.blocks, (rows + 31) / 32), 128, 0, stream>>>(
        batch, rows, xh_scratch);
  } else {
    const int tiles = (rows + 63) / 64;
    const dim3 grid = tiles == 2 ? dim3(2 * batch.blocks) : dim3(batch.blocks, tiles);
    MuseFrontWmmaWideKernel<K, 4, RoundBf16Out><<<grid, 128, 0, stream>>>(
        batch, rows, xh_scratch);
  }
}

template <bool RoundBf16Out = false>
inline void LaunchMuseExl3Batch(const MuseExl3Batch& batch, int rows, __half* xh_scratch, size_t xh_cap_halves,
                                float* partial_scratch, size_t partial_cap_floats, hipStream_t stream,
                                bool force_exact = false, unsigned* done_counters = nullptr, size_t done_cap = 0,
                                uint16_t* fp16_tile = nullptr) {
  if (batch.count <= 0 || rows <= 0 || !xh_scratch) {
    throw std::invalid_argument("muse_glimmer: invalid EXL3 batch launch arguments");
  }
  const bool exact = force_exact || crucible::NumericsExact();
  const bool front_fast = !exact && batch.AllUniformFrontK();

  // Path 1: Fast fused single-launch 8-wave FrontDecode for R = 1..4 (no WhtIn, no separate reduce!).
  if (front_fast && rows <= 4) {
    const int k = batch.jobs[0].k;
    const int splits = batch.jobs[0].front_s;
    const int r_tpl = (rows <= 2) ? rows : 4;
    const int span = (batch.in_dim >> 4) / splits;
    const size_t lds_bytes = std::max(size_t(r_tpl) * size_t(span) * 16u * sizeof(__half),
                                      size_t(r_tpl) * 128u * sizeof(float));
    const size_t static_lds = 8u * size_t(crucible::kFrontTiles) * size_t(crucible::TileDwords(k)) * 4u + 16u;
    const bool split_ok = (splits == 1) ||
        (partial_scratch && done_counters && done_cap >= size_t(batch.blocks) &&
         size_t(splits) * size_t(rows) * size_t(batch.blocks) * 128u <= partial_cap_floats);
    if (split_ok && lds_bytes + static_lds <= 65536u) {
      if (k == 4) LaunchMuseFrontDecodeForK<4, RoundBf16Out>(batch, rows, splits, lds_bytes, partial_scratch, done_counters, stream);
      else if (k == 35) LaunchMuseFrontDecodeForK<35, RoundBf16Out>(batch, rows, splits, lds_bytes, partial_scratch, done_counters, stream);
      else if (k == 5) LaunchMuseFrontDecodeForK<5, RoundBf16Out>(batch, rows, splits, lds_bytes, partial_scratch, done_counters, stream);
      else if (k == 3) LaunchMuseFrontDecodeForK<3, RoundBf16Out>(batch, rows, splits, lds_bytes, partial_scratch, done_counters, stream);
      else if (k == 6) LaunchMuseFrontDecodeForK<6, RoundBf16Out>(batch, rows, splits, lds_bytes, partial_scratch, done_counters, stream);
      HIP_OK(hipGetLastError());
      return;
    }
  }

  // Path 2: Fast Expand-once + 64x64-per-wave TileProduct for large prefill (R >= 192).
  if (front_fast && rows >= 192 && fp16_tile && batch.AllSameInput()) {
    const int panel_r = MusePanelRows(rows);
    const size_t need_panel = size_t(batch.count) * size_t(panel_r) * size_t(batch.in_dim);
    if (need_panel <= xh_cap_halves) {
      MusePanelInScales4 scales{};
      scales.count = batch.count;
      for (int j = 0; j < batch.count; ++j) scales.in_scales[j] = batch.jobs[j].suh;
      MusePackPanelBatchKernel<<<dim3(batch.in_dim / 128, panel_r / 16), 256, 0, stream>>>(
          batch.jobs[0].input, scales, reinterpret_cast<crucible::U32x4*>(xh_scratch), batch.in_dim, rows);
      HIP_OK(hipGetLastError());
      const size_t job_halves = size_t(panel_r) * size_t(batch.in_dim);
      for (int j = 0; j < batch.count; ++j) {
        const auto& p = batch.jobs[j];
        LaunchMuseExpandTileProduct<RoundBf16Out>(
            p.tiles, p.svh, p.k, p.front_s, batch.in_dim, p.out_dim, p.out_stride, rows,
            reinterpret_cast<const uint16_t*>(xh_scratch + size_t(j) * job_halves), fp16_tile, p.output, stream);
      }
      return;
    }
    // Count only complete panels when chunking the vision MLP. A single 128-row panel is
    // below the 192-row threshold, so keep the entire scratch area for smaller launches.
    const size_t panel = size_t(batch.count) * batch.in_dim * 128;
    if (xh_cap_halves >= 2 * panel) xh_cap_halves -= xh_cap_halves % panel;
  }

  // Chunk along rows if xh_scratch cannot hold all rows at once.
  const size_t need_xh = size_t(batch.count) * size_t(rows) * size_t(batch.in_dim);
  if (need_xh > xh_cap_halves) {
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
                                        partial_cap_floats, stream, force_exact, done_counters, done_cap, fp16_tile);
    }
    return;
  }

  // Path 3: Pack once. A capacity miss keeps the non-split FrontTile kernel,
  // including for a drafter workspace with less scratch than the target.
  if (front_fast && rows >= 5) {
    const int k = batch.jobs[0].k;
    const int front_s = batch.jobs[0].front_s;
    const size_t cap = partial_scratch ? partial_cap_floats : 0;
    const size_t counters = done_counters ? done_cap : 0;
    const bool can_split = rows <= 32 && (front_s == 1 ||
        (counters >= size_t(batch.blocks) && size_t(front_s) * rows * batch.blocks * 128u <= cap));
    const int pair = MuseVerifySplitCount(rows, batch.blocks, front_s, cap, counters);
    MusePackWhtBatchKernel<<<dim3(batch.in_dim / 128, (rows + 7) / 8), 256, 0, stream>>>(
        batch, rows, xh_scratch, batch.AllSameInput());
    HIP_OK(hipGetLastError());
    auto launch = [&]<int K>() {
      if (can_split) {
        LaunchMuseFrontWmmaSplitForK<K, RoundBf16Out>(
            batch, rows, front_s, xh_scratch, partial_scratch, done_counters, stream);
      } else if (pair) {
        MuseFrontWmmaSplitPairKernel<K, RoundBf16Out><<<batch.blocks * pair, 256, 0, stream>>>(
            batch, rows, xh_scratch, partial_scratch, done_counters);
      } else {
        LaunchMuseFrontWmmaWideForK<K, RoundBf16Out>(batch, rows, xh_scratch, stream);
      }
    };
    if (k == 4) launch.template operator()<4>();
    else if (k == 35) launch.template operator()<35>();
    else if (k == 5) launch.template operator()<5>();
    else if (k == 3) launch.template operator()<3>();
    else if (k == 6) launch.template operator()<6>();
    HIP_OK(hipGetLastError());
    return;
  }

  // Path 4: Exact mode (CRUCIBLE_EXACT=1) & rare/mixed-K fallback.
  MuseExl3WhtInKernel<<<dim3(batch.in_dim / 128, (rows + 7) / 8, batch.count), 256, 0, stream>>>(
      batch, rows, xh_scratch);
  HIP_OK(hipGetLastError());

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
                             size_t partial_cap_floats, hipStream_t stream, bool force_exact = false,
                             unsigned* done_counters = nullptr, size_t done_cap = 0, uint16_t* fp16_tile = nullptr) {
  if (lin.IsExl3()) {
    MuseExl3Batch batch;
    batch.Add(lin, x, y, out_stride);
    LaunchMuseExl3Batch<RoundBf16Out>(batch, rows, xh_scratch, xh_cap_halves, partial_scratch,
                                      partial_cap_floats, stream, force_exact, done_counters, done_cap, fp16_tile);
  } else {
    LaunchMuseDenseLinear<RoundBf16Out>(lin, x, rows, y, out_stride, stream, force_exact);
  }
}

}  // namespace crucible::muse_glimmer
