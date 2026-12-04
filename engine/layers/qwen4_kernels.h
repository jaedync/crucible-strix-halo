// Native gfx1151 kernels for Qwen4-35B-A3B-FP8:
// - BF16 dense decode GEMV (wave32 streaming LoadNT, float or __half input, store or HC residual)
// - BF16 dense prefill GEMM (native gfx1151 WMMA bf16 16x16x16, 64x64x32 LDS-tiled)
// - FP8 E4M3FN 128x128 block-scaled routed MoE (decode + WMMA prefill) + BF16 shared expert
// - FP8 E4M3FN scalar-scaled PLE n-gram gather (GPU-resident and host-gathered CRUCIBLE_PLE_HOST=1)
//
// Designed for zero scratch / zero VGPR spills on gfx1151 (verified with tools/kernel_regs.py).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "../gfx1151/common.h"
#include "../gfx1151/prefill_wmma.h"
#include "../model/flashnext/geometry.h"
#include "kernels/prefill_moe.h"
#include "qwen4_math.h"

namespace crucible::qwen4 {

using BF16x16 = short __attribute__((ext_vector_type(16)));
using H16 = prefill::H16;
using F8 = prefill::F8;

#if !defined(MODULAR_SKIP_SHARED_GLOBALS)

// ---- PLE FP8 gather (GPU-resident or host-gathered) --------------------------------------------

template <bool Packed = false>
__global__ void __launch_bounds__(kPleRowDim) PleFp8GatherKernel(const uint8_t* __restrict__ table,
                                                                 const int64_t* __restrict__ rows,
                                                                 float weight_scale,
                                                                 float* __restrict__ out) {
  const int hd = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  const size_t index = Packed ? (size_t)r * kPleHeads + hd : (size_t)rows[(size_t)r * kPleHeads + hd];
  const uint8_t code = table[index * kPleRowDim + i];
  out[(size_t)r * kHidden + hd * kPleRowDim + i] = RoundH(E4m3FnFiniteToF32(code) * weight_scale);
}

// Resident BF16 PLE gather (host-gathered already uses PleBf16GatherKernel in ops.h).
__global__ void __launch_bounds__(kPleRowDim) PleBf16ResidentGatherKernel(const uint16_t* __restrict__ table,
                                                                          const int64_t* __restrict__ rows,
                                                                          float* __restrict__ out) {
  const int hd = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  const size_t index = (size_t)rows[(size_t)r * kPleHeads + hd];
  out[(size_t)r * kHidden + hd * kPleRowDim + i] = RoundH(Bf16ToF32(table[index * kPleRowDim + i]));
}

// ---- BF16 dense decode GEMV --------------------------------------------------------------------
// y[r][o] = sum_i Bf16ToF32(W[o][i]) * x[r][i], with optional HC residual write-back:
//   H[r][s][o] += post[r][s] * y[r][o]  for s in [0, kStreams).
// One wave32 per output row, 8 waves (256 threads) per block. Stages up to 8 KB/row of x in LDS
// (2048 floats or 4096 __halfs; R_MAX=1 uses 8 KB -> 4 blocks/CU, R_MAX=4 uses 32 KB -> 2 blocks/CU)
// and issues 4-deep LoadNT(uint4) software prefetching so DRAM latency is hidden with zero spills.

template <int R_MAX, bool HALF_X>
__device__ __forceinline__ void Bf16AccumStep(const uint4 w4, const uint4 xs[R_MAX][512], int local_k, int lane,
                                              int R, float (&acc)[R_MAX]) {
  const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
  float wf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    wf[2 * i] = BitsToF32(wu[i] << 16);
    wf[2 * i + 1] = BitsToF32(wu[i] & 0xffff0000u);
  }
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    if constexpr (HALF_X) {
      const uint4 x4 = xs[r][(local_k >> 3) + lane];
      const __half* xh = reinterpret_cast<const __half*>(&x4);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[r] = fmaf(wf[i], __half2float(xh[i]), acc[r]);
    } else {
      const int idx4 = (local_k >> 2) + lane * 2;
      const float4 xa = *reinterpret_cast<const float4*>(&xs[r][idx4]);
      const float4 xb = *reinterpret_cast<const float4*>(&xs[r][idx4 + 1]);
      acc[r] = fmaf(wf[0], xa.x, acc[r]);
      acc[r] = fmaf(wf[1], xa.y, acc[r]);
      acc[r] = fmaf(wf[2], xa.z, acc[r]);
      acc[r] = fmaf(wf[3], xa.w, acc[r]);
      acc[r] = fmaf(wf[4], xb.x, acc[r]);
      acc[r] = fmaf(wf[5], xb.y, acc[r]);
      acc[r] = fmaf(wf[6], xb.z, acc[r]);
      acc[r] = fmaf(wf[7], xb.w, acc[r]);
    }
  }
}

template <int R_MAX, bool HALF_X, bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16GemvKernel(const uint16_t* __restrict__ W, int O, int I,
                                                      const void* __restrict__ x_ptr, int ldx,
                                                      float* __restrict__ y, int ldy,
                                                      const float* __restrict__ post, int R) {
  constexpr int kChunk = HALF_X ? 4096 : 2048;  // 8192 bytes per row in LDS
  __shared__ uint4 xs[R_MAX][512];

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const uint16_t* w_row = active ? (W + (size_t)o * I + lane * 8) : nullptr;

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  for (int k0 = 0; k0 < I; k0 += kChunk) {
    const int tile_len = (I - k0 < kChunk) ? (I - k0) : kChunk;
    const int vecs = (tile_len * (HALF_X ? 2 : 4)) >> 4;
    for (int r = 0; r < R; ++r) {
      const uint4* src = HALF_X
          ? reinterpret_cast<const uint4*>(static_cast<const __half*>(x_ptr) + (size_t)r * ldx + k0)
          : reinterpret_cast<const uint4*>(static_cast<const float*>(x_ptr) + (size_t)r * ldx + k0);
      for (int i = threadIdx.x; i < vecs; i += 256) xs[r][i] = src[i];
    }
    __syncthreads();

    if (active) {
      const int steps = tile_len >> 8;  // tile_len / 256 (2 for I=512, 8 for I=2048, 16 for I=4096)
      if ((steps & 3) == 0 && steps >= 4) {
        // Branch-free 4-deep ring body + epilogue (zero dynamic indexing -> SCRATCH=0, single basic block).
        uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0));
        uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 256));
        uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 512));
        uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 768));
        for (int s = 0; s < steps - 4; s += 4) {
          const int base_k = s * 256;
          const uint4 c0 = r0;
          r0 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + base_k + 1024));
          Bf16AccumStep<R_MAX, HALF_X>(c0, xs, base_k, lane, R, acc);

          const uint4 c1 = r1;
          r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + base_k + 1280));
          Bf16AccumStep<R_MAX, HALF_X>(c1, xs, base_k + 256, lane, R, acc);

          const uint4 c2 = r2;
          r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + base_k + 1536));
          Bf16AccumStep<R_MAX, HALF_X>(c2, xs, base_k + 512, lane, R, acc);

          const uint4 c3 = r3;
          r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + base_k + 1792));
          Bf16AccumStep<R_MAX, HALF_X>(c3, xs, base_k + 768, lane, R, acc);
        }
        const int tail_k = (steps - 4) * 256;
        Bf16AccumStep<R_MAX, HALF_X>(r0, xs, tail_k, lane, R, acc);
        Bf16AccumStep<R_MAX, HALF_X>(r1, xs, tail_k + 256, lane, R, acc);
        Bf16AccumStep<R_MAX, HALF_X>(r2, xs, tail_k + 512, lane, R, acc);
        Bf16AccumStep<R_MAX, HALF_X>(r3, xs, tail_k + 768, lane, R, acc);
      } else if (steps == 2) {
        // Fast path for I=512 (shared_expert down): issue both LoadNT upfront before wait.
        const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0));
        const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 256));
        Bf16AccumStep<R_MAX, HALF_X>(r0, xs, 0, lane, R, acc);
        Bf16AccumStep<R_MAX, HALF_X>(r1, xs, 256, lane, R, acc);
      } else {
        for (int s = 0; s < steps; ++s) {
          const uint4 c = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + s * 256));
          Bf16AccumStep<R_MAX, HALF_X>(c, xs, s * 256, lane, R, acc);
        }
      }
    }
    if (k0 + kChunk < I) __syncthreads();
  }

  if (!active) return;
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float v = WaveSum(acc[r]);
    if (lane == 0) {
      if constexpr (RESIDUAL) {
        const float* pr = post + (size_t)r * kStreams;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) y[(size_t)r * ldy + s * kHidden + o] += pr[s] * v;
      } else {
        y[(size_t)r * ldy + o] = v;
      }
    }
  }
}

// ---- Split-2 BF16 decode GEMV for O=2048, I=4096 (gdn_oproj, qsa_oproj) -------------------------
// 2 waves per output row (4 rows per 256-thread block -> 512 blocks = 4,096 waves on 40 CUs vs 256
// blocks). Each wave runs a fully unrolled 8-step 4-deep LoadNT ring (identical to Bf16FusedProj)
// and merges the two halves deterministically in LDS with zero atomics and zero scratch.
template <int R_MAX, bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16OprojSplit2Kernel(const uint16_t* __restrict__ W, int O,
                                                             const __half* __restrict__ x_ptr, int ldx,
                                                             float* __restrict__ y, int ldy,
                                                             const float* __restrict__ post, int R) {
  static_assert(kMixerOutWidth % 512 == 0);
  constexpr int kHalfK = kMixerOutWidth / 2;
  constexpr int kSteps = kHalfK / 256;
  static_assert(kSteps >= 4);
  __shared__ union {
    uint4 xs[R_MAX][512];
    float partial[4][2][R_MAX];
  } smem;

  for (int r = 0; r < R; ++r) {
    const uint4* src = reinterpret_cast<const uint4*>(x_ptr + (size_t)r * ldx);
    for (int i = threadIdx.x; i < kMixerOutWidth / 8; i += 256) smem.xs[r][i] = src[i];
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >> 1;  // 0..3
  const int half_id = wave & 1;      // 0: [0, kHalfK), 1: [kHalfK, kMixerOutWidth)
  const int o = blockIdx.x * 4 + row_in_blk;
  const bool active = (o < O);

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  if (active) {
    const int k_base = half_id * kHalfK;
    const uint16_t* w_row = W + (size_t)o * kMixerOutWidth + k_base + lane * 8;
    uint4 ring[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) ring[p] = LoadNT(reinterpret_cast<const uint4*>(w_row + p * 256));
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      const uint4 cur = ring[s & 3];
      if (s + 4 < kSteps) ring[s & 3] = LoadNT(reinterpret_cast<const uint4*>(w_row + (s + 4) * 256));
      Bf16AccumStep<R_MAX, true>(cur, smem.xs, k_base + s * 256, lane, R, acc);
    }
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      acc[r] = WaveSum(acc[r]);
    }
  }
  __syncthreads();
  if (active && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      smem.partial[row_in_blk][half_id][r] = acc[r];
    }
  }
  __syncthreads();

  if (active && half_id == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      const float v = smem.partial[row_in_blk][0][r] + smem.partial[row_in_blk][1][r];
      if constexpr (RESIDUAL) {
        const float* pr = post + (size_t)r * kStreams;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) y[(size_t)r * ldy + s * kHidden + o] += pr[s] * v;
      } else {
        y[(size_t)r * ldy + o] = v;
      }
    }
  }
}

// ---- Fused multi-output BF16 decode projection (e.g. GDN qkv+z, QSA q+k+v+idx) -----------------
// Stages x[R][kHidden] once in LDS and projects into N_OUT output matrices in a single launch.
template <int N_OUT>
struct Bf16ProjSpec {
  const uint16_t* W[N_OUT];
  float* y[N_OUT];
  int O[N_OUT];
  int cumO[N_OUT];
};

template <int R_MAX, int N_OUT>
__global__ void __launch_bounds__(256) Bf16FusedProjKernel(Bf16ProjSpec<N_OUT> spec,
                                                           const float* __restrict__ x, int ldx, int R) {
  __shared__ uint4 xs[R_MAX][512];
  for (int r = 0; r < R; ++r) {
    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)r * ldx);
    for (int i = threadIdx.x; i < kHidden / 4; i += 256) xs[r][i] = src[i];
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + wave;
  if (g >= spec.cumO[N_OUT - 1]) return;

  int idx = N_OUT - 1;
  int base = 0;
#pragma unroll
  for (int j = 0; j < N_OUT; ++j) {
    if (g < spec.cumO[j]) {
      idx = j;
      base = (j == 0) ? 0 : spec.cumO[j - 1];
      break;
    }
  }
  const int o = g - base;
  const uint16_t* w_row = spec.W[idx] + (size_t)o * kHidden + lane * 8;
  constexpr int kSteps = kHidden / 256;
  static_assert(kSteps >= 4 && kHidden % 256 == 0);

  uint4 ring[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) ring[p] = LoadNT(reinterpret_cast<const uint4*>(w_row + p * 256));

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const uint4 cur = ring[s & 3];
    if (s + 4 < kSteps) ring[s & 3] = LoadNT(reinterpret_cast<const uint4*>(w_row + (s + 4) * 256));
    Bf16AccumStep<R_MAX, false>(cur, xs, s * 256, lane, R, acc);
  }
  float* y_out = spec.y[idx];
  const int ldy = spec.O[idx];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float v = WaveSum(acc[r]);
    if (lane == 0) y_out[(size_t)r * ldy + o] = v;
  }
}

// ---- Fused BF16 shared-expert Gate + Up + SwiGLU -----------------------------------------------
// 4 waves/block (128 threads) gives 128 blocks for O=512 (3.2 blocks/CU vs 1.6) and reads x once.
template <int R_MAX>
__global__ void __launch_bounds__(128) Bf16GateUpSwigluKernel(const uint16_t* __restrict__ Wg,
                                                              const uint16_t* __restrict__ Wu, int O,
                                                              const float* __restrict__ x, int ldx,
                                                              float* __restrict__ mid, int ldm, int R) {
  __shared__ uint4 xs[R_MAX][512];
  for (int r = 0; r < R; ++r) {
    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)r * ldx);
    for (int i = threadIdx.x; i < kHidden / 4; i += 128) xs[r][i] = src[i];
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 4 + wave;
  if (o >= O) return;
  const uint16_t* wg_row = Wg + (size_t)o * kHidden + lane * 8;
  const uint16_t* wu_row = Wu + (size_t)o * kHidden + lane * 8;
  constexpr int kSteps = kHidden / 256;
  static_assert(kSteps >= 2 && kHidden % 256 == 0);

  uint4 rg[2], ru[2];
  rg[0] = LoadNT(reinterpret_cast<const uint4*>(wg_row));
  ru[0] = LoadNT(reinterpret_cast<const uint4*>(wu_row));
  rg[1] = LoadNT(reinterpret_cast<const uint4*>(wg_row + 256));
  ru[1] = LoadNT(reinterpret_cast<const uint4*>(wu_row + 256));

  float ag[R_MAX], au[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    ag[r] = 0.f;
    au[r] = 0.f;
  }

#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const uint4 cg = rg[s & 1];
    const uint4 cu = ru[s & 1];
    if (s + 2 < kSteps) {
      rg[s & 1] = LoadNT(reinterpret_cast<const uint4*>(wg_row + (s + 2) * 256));
      ru[s & 1] = LoadNT(reinterpret_cast<const uint4*>(wu_row + (s + 2) * 256));
    }
    Bf16AccumStep<R_MAX, false>(cg, xs, s * 256, lane, R, ag);
    Bf16AccumStep<R_MAX, false>(cu, xs, s * 256, lane, R, au);
  }
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float gv = WaveSum(ag[r]);
    const float uv = WaveSum(au[r]);
    if (lane == 0) mid[(size_t)r * ldm + o] = Silu(gv) * uv;
  }
}

// ---- BF16 dense prefill WMMA GEMM (native gfx1151 bf16 16x16x16) -------------------------------
// Tile: BM=64, BN=64, BK=32; 8 waves (256 threads): 4 M-waves x 2 N-waves, each wave owns 1x2 16x16
// output tiles (16x32 outputs = 16 VGPR accumulators). Shared memory: 10.24 KB (no bank conflicts).

template <bool HALF_X, bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16PrefillGemmKernel(const uint16_t* __restrict__ W, int O, int I,
                                                             const void* __restrict__ x_ptr, int ldx,
                                                             float* __restrict__ y, int ldy,
                                                             const float* __restrict__ post, int R) {
  constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
  __shared__ uint16_t As[BM][BK + PAD];
  __shared__ uint16_t Bs[BN][BK + PAD];

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int wm = wave >> 1;   // 0..3 (16 rows each)
  const int wn = wave & 1;    // 0..1 (32 cols each = 2 tiles of 16)
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;

  F8 c0 = {}, c1 = {};

  // Cooperative tile loader: 256 threads load 64x32 = 2048 elements = 8 elements per thread.
  const int lr = t >> 2;      // 0..63
  const int lc = (t & 3) * 8; // 0, 8, 16, 24

  for (int k0 = 0; k0 < I; k0 += BK) {
    // Load A tile [BM][BK] as BF16
    if (m0 + lr < R) {
      if constexpr (HALF_X) {
        const __half* xr = static_cast<const __half*>(x_ptr) + (size_t)(m0 + lr) * ldx + k0 + lc;
        const uint4 x4 = *reinterpret_cast<const uint4*>(xr);
        const __half* xh = reinterpret_cast<const __half*>(&x4);
#pragma unroll
        for (int i = 0; i < 8; ++i) As[lr][lc + i] = F32ToBf16(__half2float(xh[i]));
      } else {
        const float* xr = static_cast<const float*>(x_ptr) + (size_t)(m0 + lr) * ldx + k0 + lc;
        const float4 xa = *reinterpret_cast<const float4*>(xr);
        const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
        As[lr][lc + 0] = F32ToBf16(xa.x);
        As[lr][lc + 1] = F32ToBf16(xa.y);
        As[lr][lc + 2] = F32ToBf16(xa.z);
        As[lr][lc + 3] = F32ToBf16(xa.w);
        As[lr][lc + 4] = F32ToBf16(xb.x);
        As[lr][lc + 5] = F32ToBf16(xb.y);
        As[lr][lc + 6] = F32ToBf16(xb.z);
        As[lr][lc + 7] = F32ToBf16(xb.w);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) As[lr][lc + i] = 0;
    }

    // Load B tile [BN][BK] directly from BF16 weights
    if (n0 + lr < O) {
      const uint4 w4 = *reinterpret_cast<const uint4*>(W + (size_t)(n0 + lr) * I + k0 + lc);
      *reinterpret_cast<uint4*>(&Bs[lr][lc]) = w4;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) Bs[lr][lc + i] = 0;
    }

    __syncthreads();

    const int row_l = lane & 15;
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      const BF16x16 a_frag = *reinterpret_cast<const BF16x16*>(&As[wm * 16 + row_l][ks]);
      const BF16x16 b0_frag = *reinterpret_cast<const BF16x16*>(&Bs[(wn * 2 + 0) * 16 + row_l][ks]);
      const BF16x16 b1_frag = *reinterpret_cast<const BF16x16*>(&Bs[(wn * 2 + 1) * 16 + row_l][ks]);
      c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b0_frag, c0);
      c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b1_frag, c1);
    }

    __syncthreads();
  }

  const int col0 = n0 + (wn * 2 + 0) * 16 + (lane & 15);
  const int col1 = n0 + (wn * 2 + 1) * 16 + (lane & 15);
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = m0 + wm * 16 + prefill::FragmentRow(z);
    if (r >= R) continue;
    if constexpr (RESIDUAL) {
      const float* pr = post + (size_t)r * kStreams;
      if (col0 < O) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) y[(size_t)r * ldy + s * kHidden + col0] += pr[s] * c0[z];
      }
      if (col1 < O) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) y[(size_t)r * ldy + s * kHidden + col1] += pr[s] * c1[z];
      }
    } else {
      if (col0 < O) y[(size_t)r * ldy + col0] = c0[z];
      if (col1 < O) y[(size_t)r * ldy + col1] = c1[z];
    }
  }
}

// Host launcher for BF16 dense linear (decode GEMV for R <= 16, native BF16 WMMA GEMM for R > 16).
inline void LaunchBf16Linear(const uint16_t* W, int O, int I, const void* x_ptr, int ldx,
                             float* y, int ldy, const float* post, int R, bool half_x, bool residual,
                             hipStream_t stream = nullptr) {
  if (R <= 0) return;
  if (R > 16) {
    const dim3 grid((O + 63) / 64, (R + 63) / 64);
    if (half_x) {
      if (residual) Bf16PrefillGemmKernel<true, true><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, post, R);
      else Bf16PrefillGemmKernel<true, false><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, nullptr, R);
    } else {
      if (residual) Bf16PrefillGemmKernel<false, true><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, post, R);
      else Bf16PrefillGemmKernel<false, false><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, nullptr, R);
    }
    return;
  }
  if (half_x && I == kMixerOutWidth && O <= 4096) {
    const int sblocks = (O + 3) / 4;
    for (int r0 = 0; r0 < R; r0 += 4) {
      const int n = (R - r0 < 4) ? (R - r0) : 4;
      const __half* xr = static_cast<const __half*>(x_ptr) + (size_t)r0 * ldx;
      float* yr = y + (size_t)r0 * ldy;
      const float* pr = post ? post + (size_t)r0 * kStreams : nullptr;
      auto go_s = [&]<int RM>() {
        if (residual) Bf16OprojSplit2Kernel<RM, true><<<sblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, pr, n);
        else Bf16OprojSplit2Kernel<RM, false><<<sblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, nullptr, n);
      };
      if (n == 1) go_s.template operator()<1>();
      else if (n == 2) go_s.template operator()<2>();
      else if (n == 3) go_s.template operator()<3>();
      else go_s.template operator()<4>();
    }
    return;
  }
  const int blocks = (O + 7) / 8;
  const size_t x_elem = half_x ? sizeof(__half) : sizeof(float);
  for (int r0 = 0; r0 < R; r0 += 4) {
    const int n = (R - r0 < 4) ? (R - r0) : 4;
    const void* xr = static_cast<const uint8_t*>(x_ptr) + (size_t)r0 * ldx * x_elem;
    float* yr = y + (size_t)r0 * ldy;
    const float* pr = post ? post + (size_t)r0 * kStreams : nullptr;
    auto go = [&]<int RM>() {
      if (half_x) {
        if (residual) Bf16GemvKernel<RM, true, true><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, pr, n);
        else Bf16GemvKernel<RM, true, false><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, nullptr, n);
      } else {
        if (residual) Bf16GemvKernel<RM, false, true><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, pr, n);
        else Bf16GemvKernel<RM, false, false><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, nullptr, n);
      }
    };
    if (n == 1) go.template operator()<1>();
    else if (n == 2) go.template operator()<2>();
    else if (n == 3) go.template operator()<3>();
    else go.template operator()<4>();
  }
}

// Host launcher for 2-output fused BF16 decode projection (GDN qkv + z). Falls back to WMMA for R > 16.
inline void LaunchBf16FusedProj2(const uint16_t* W0, int O0, float* y0,
                                 const uint16_t* W1, int O1, float* y1,
                                 const float* x, int ldx, int R, hipStream_t stream = nullptr) {
  if (R <= 0) return;
  if (R > 16) {
    LaunchBf16Linear(W0, O0, kHidden, x, ldx, y0, O0, nullptr, R, false, false, stream);
    LaunchBf16Linear(W1, O1, kHidden, x, ldx, y1, O1, nullptr, R, false, false, stream);
    return;
  }
  const int total_o = O0 + O1;
  const int blocks = (total_o + 7) / 8;
  for (int r0 = 0; r0 < R; r0 += 4) {
    const int n = (R - r0 < 4) ? (R - r0) : 4;
    Bf16ProjSpec<2> spec{{W0, W1}, {y0 + (size_t)r0 * O0, y1 + (size_t)r0 * O1}, {O0, O1}, {O0, total_o}};
    const float* xr = x + (size_t)r0 * ldx;
    if (n == 1) Bf16FusedProjKernel<1, 2><<<blocks, 256, 0, stream>>>(spec, xr, ldx, n);
    else if (n == 2) Bf16FusedProjKernel<2, 2><<<blocks, 256, 0, stream>>>(spec, xr, ldx, n);
    else if (n == 3) Bf16FusedProjKernel<3, 2><<<blocks, 256, 0, stream>>>(spec, xr, ldx, n);
    else Bf16FusedProjKernel<4, 2><<<blocks, 256, 0, stream>>>(spec, xr, ldx, n);
  }
}

// Host launcher for 4-output fused BF16 decode projection (QSA q + k + v + idx). Falls back to WMMA for R > 16.
inline void LaunchBf16FusedProj4(const uint16_t* W0, int O0, float* y0,
                                 const uint16_t* W1, int O1, float* y1,
                                 const uint16_t* W2, int O2, float* y2,
                                 const uint16_t* W3, int O3, float* y3,
                                 const float* x, int ldx, int R, hipStream_t stream = nullptr) {
  if (R <= 0) return;
  if (R > 16) {
    LaunchBf16Linear(W0, O0, kHidden, x, ldx, y0, O0, nullptr, R, false, false, stream);
    LaunchBf16Linear(W1, O1, kHidden, x, ldx, y1, O1, nullptr, R, false, false, stream);
    LaunchBf16Linear(W2, O2, kHidden, x, ldx, y2, O2, nullptr, R, false, false, stream);
    LaunchBf16Linear(W3, O3, kHidden, x, ldx, y3, O3, nullptr, R, false, false, stream);
    return;
  }
  const int c0 = O0, c1 = c0 + O1, c2 = c1 + O2, total_o = c2 + O3;
  const int blocks = (total_o + 7) / 8;
  for (int r0 = 0; r0 < R; r0 += 4) {
    const int n = (R - r0 < 4) ? (R - r0) : 4;
    Bf16ProjSpec<4> spec{
        {W0, W1, W2, W3},
        {y0 + (size_t)r0 * O0, y1 + (size_t)r0 * O1, y2 + (size_t)r0 * O2, y3 + (size_t)r0 * O3},
        {O0, O1, O2, O3},
        {c0, c1, c2, total_o}};
    const float* xr = x + (size_t)r0 * ldx;
    if (n == 1) Bf16FusedProjKernel<1, 4><<<blocks, 256, 0, stream>>>(spec, xr, ldx, n);
    else if (n == 2) Bf16FusedProjKernel<2, 4><<<blocks, 256, 0, stream>>>(spec, xr, ldx, n);
    else if (n == 3) Bf16FusedProjKernel<3, 4><<<blocks, 256, 0, stream>>>(spec, xr, ldx, n);
    else Bf16FusedProjKernel<4, 4><<<blocks, 256, 0, stream>>>(spec, xr, ldx, n);
  }
}

// Host launcher for fused BF16 shared-expert Gate + Up + SwiGLU (R <= 16 decode).
inline void LaunchBf16GateUpSwiglu(const uint16_t* Wg, const uint16_t* Wu, int O,
                                   const float* x, int ldx, float* mid, int ldm, int R,
                                   hipStream_t stream = nullptr) {
  if (R <= 0) return;
  const int blocks = (O + 3) / 4;
  for (int r0 = 0; r0 < R; r0 += 4) {
    const int n = (R - r0 < 4) ? (R - r0) : 4;
    const float* xr = x + (size_t)r0 * ldx;
    float* mr = mid + (size_t)r0 * ldm;
    if (n == 1) Bf16GateUpSwigluKernel<1><<<blocks, 128, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
    else if (n == 2) Bf16GateUpSwigluKernel<2><<<blocks, 128, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
    else if (n == 3) Bf16GateUpSwigluKernel<3><<<blocks, 128, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
    else Bf16GateUpSwigluKernel<4><<<blocks, 128, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
  }
}

// ---- BF16 subset draft head GEMV (block-128 or individual token IDs, zero weight copy) ---------
// Reads only selected rows directly from m_.head.bf16 using 4-deep LoadNT(uint4) prefetching and
// LDS-staged x[R][kHidden] so memory latency is hidden with zero spills.
template <int R_MAX, bool INDIVIDUAL>
__global__ void __launch_bounds__(256) Bf16DraftGemvKernel(const uint16_t* __restrict__ W,
                                                           const int* __restrict__ sel, int V,
                                                           const float* __restrict__ x, int ldx,
                                                           float* __restrict__ logits, int ldy, int R) {
  __shared__ float xs[R_MAX][kHidden];
  for (int r = 0; r < R; ++r) {
    const float4* src = reinterpret_cast<const float4*>(x + (size_t)r * ldx);
    float4* dst = reinterpret_cast<float4*>(xs[r]);
    for (int i = threadIdx.x; i < kHidden / 4; i += 256) dst[i] = src[i];
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  if (o >= V) return;
  const int tok = INDIVIDUAL ? sel[o] : (sel[o >> 7] * 128 + (o & 127));
  const uint16_t* w_row = W + (size_t)tok * kHidden + lane * 8;
  constexpr int kSteps = kHidden / 256;
  static_assert(kSteps >= 4 && kHidden % 256 == 0);

  uint4 ring[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) ring[i] = LoadNT(reinterpret_cast<const uint4*>(w_row + i * 256));

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    const uint4 cur = ring[k & 3];
    if (k + 4 < kSteps) ring[k & 3] = LoadNT(reinterpret_cast<const uint4*>(w_row + (k + 4) * 256));
    const uint32_t wu[4] = {cur.x, cur.y, cur.z, cur.w};
    float wf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wf[2 * i] = BitsToF32(wu[i] << 16);
      wf[2 * i + 1] = BitsToF32(wu[i] & 0xffff0000u);
    }
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      const float4* xr = reinterpret_cast<const float4*>(xs[r] + k * 256 + lane * 8);
      const float4 xa = xr[0], xb = xr[1];
      acc[r] = fmaf(wf[0], xa.x, acc[r]);
      acc[r] = fmaf(wf[1], xa.y, acc[r]);
      acc[r] = fmaf(wf[2], xa.z, acc[r]);
      acc[r] = fmaf(wf[3], xa.w, acc[r]);
      acc[r] = fmaf(wf[4], xb.x, acc[r]);
      acc[r] = fmaf(wf[5], xb.y, acc[r]);
      acc[r] = fmaf(wf[6], xb.z, acc[r]);
      acc[r] = fmaf(wf[7], xb.w, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    const float v = WaveSum(acc[r]);
    if (lane == 0) logits[(size_t)r * ldy + o] = v;
  }
}

inline void LaunchBf16DraftLinear(const uint16_t* W, const int* sel, int V, const float* x, int ldx,
                                  float* logits, int ldy, int R, bool individual, hipStream_t stream = nullptr) {
  if (R <= 0 || V <= 0) return;
  const int blocks = (V + 7) / 8;
  for (int r0 = 0; r0 < R; r0 += 4) {
    const int n = (R - r0 < 4) ? (R - r0) : 4;
    const float* xr = x + (size_t)r0 * ldx;
    float* lr = logits + (size_t)r0 * ldy;
    auto go = [&]<int RM>() {
      if (individual) Bf16DraftGemvKernel<RM, true><<<blocks, 256, 0, stream>>>(W, sel, V, xr, ldx, lr, ldy, n);
      else Bf16DraftGemvKernel<RM, false><<<blocks, 256, 0, stream>>>(W, sel, V, xr, ldx, lr, ldy, n);
    };
    if (n == 1) go.template operator()<1>();
    else if (n == 2) go.template operator()<2>();
    else if (n == 3) go.template operator()<3>();
    else go.template operator()<4>();
  }
}

// ---- FP8 E4M3FN 128x128 block-scaled MoE decode (unique-expert grouped) ------------------------

// Groups sel[R * kTopK] by unique expert on 1 block of kExperts threads.
__global__ void __launch_bounds__(kExperts) Fp8MoeUniqueKernel(const int* __restrict__ sel, int R,
                                                               int* __restrict__ u_exp,
                                                               int* __restrict__ u_off,
                                                               int* __restrict__ u_rows,
                                                               int* __restrict__ slot_map,
                                                               int* __restrict__ num_unique) {
  __shared__ int cnt[kExperts];
  __shared__ int off[kExperts];
  __shared__ int uid[kExperts];
  const int e = threadIdx.x;
  const int total = R * kTopK;
  int c = 0;
  for (int i = 0; i < total; ++i) c += (sel[i] == e);
  cnt[e] = c;
  __syncthreads();
  if (e == 0) {
    int u = 0, s = 0;
    for (int i = 0; i < kExperts; ++i) {
      off[i] = s;
      if (cnt[i] > 0) {
        u_exp[u] = i;
        u_off[u] = s;
        uid[i] = u;
        ++u;
        s += cnt[i];
      } else {
        uid[i] = -1;
      }
    }
    u_off[u] = s;
    num_unique[0] = u;
  }
  __syncthreads();
  if (c > 0) {
    int pos = off[e];
    for (int i = 0; i < total; ++i) {
      if (sel[i] == e) {
        u_rows[pos] = i / kTopK;
        slot_map[i] = pos;
        ++pos;
      }
    }
  }
}

// Helper: dot product of 16 packed FP8 E4M3FN bytes (one uint4) with 16 floats using 1 KB LDS LUT.
__device__ __forceinline__ float Fp8Dot16Lut(const uint4 w4, const float* __restrict__ x16,
                                             const float* __restrict__ lut) {
  const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
  float s = 0.f;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float4 xv = *reinterpret_cast<const float4*>(x16 + g * 4);
    const uint32_t u = wu[g];
    s = fmaf(lut[u & 0xffu], xv.x, s);
    s = fmaf(lut[(u >> 8) & 0xffu], xv.y, s);
    s = fmaf(lut[(u >> 16) & 0xffu], xv.z, s);
    s = fmaf(lut[u >> 24], xv.w, s);
  }
  return s;
}

// Decode routed MoE Gate + Up + SiLU: 1 wave per output row o in [0, kMoeInter), 8 waves/block.
// Uses a 1 KB LDS E4M3FN lookup table, LDS-staged x[M_MAX][kHidden] (9 KB for M_MAX=1 -> 4 blocks/CU,
// 17 KB for M_MAX=2 -> 3 blocks/CU), and 2-deep LoadNT(uint4) prefetching across the 4 K-steps.
template <int M_MAX>
__global__ void __launch_bounds__(256) Fp8MoeDecodeGateUpKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                                const int* __restrict__ u_exp,
                                                                const int* __restrict__ u_off,
                                                                const int* __restrict__ u_rows,
                                                                const int* __restrict__ num_unique,
                                                                const float* __restrict__ x,
                                                                float* __restrict__ mid) {
  const int u = blockIdx.y;
  if (u >= num_unique[0]) return;
  __shared__ float e4m3_lut[256];
  __shared__ float xs[M_MAX][kHidden];
  e4m3_lut[threadIdx.x] = E4m3FnFiniteToF32(static_cast<uint8_t>(threadIdx.x));

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < kMoeInter);

  const int e = u_exp[u];
  const int s0 = u_off[u], s1 = u_off[u + 1];
  const int cnt = s1 - s0;
  const Fp8ExpertPtrs ep = experts[e];
  constexpr int kBlocks = Fp8Grid(kHidden);
  constexpr int kSteps = kHidden / 512;
  static_assert(kSteps >= 2 && kHidden % 512 == 0);
  const int sb = active ? (o / kFp8Block) : 0;
  const uint8_t* wg = active ? (ep.w[0] + (size_t)o * kHidden + lane * 16) : nullptr;
  const uint8_t* wu = active ? (ep.w[1] + (size_t)o * kHidden + lane * 16) : nullptr;
  const float* sg_row = ep.scale[0] + (size_t)sb * kBlocks;
  const float* su_row = ep.scale[1] + (size_t)sb * kBlocks;
  const int kb0 = lane >> 3;

  for (int m0 = 0; m0 < cnt; m0 += M_MAX) {
    const int nm = (cnt - m0 < M_MAX) ? (cnt - m0) : M_MAX;
    for (int m = 0; m < nm; ++m) {
      const int r = u_rows[s0 + m0 + m];
      const float4* src = reinterpret_cast<const float4*>(x + (size_t)r * kHidden);
      float4* dst = reinterpret_cast<float4*>(xs[m]);
      for (int i = threadIdx.x; i < kHidden / 4; i += 256) dst[i] = src[i];
    }
    __syncthreads();

    if (active) {
      float ag[M_MAX], au[M_MAX];
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        ag[m] = 0.f;
        au[m] = 0.f;
      }

      uint4 rg[2], ru[2];
      float sg[2], su[2];
      rg[0] = LoadNT(reinterpret_cast<const uint4*>(wg));
      ru[0] = LoadNT(reinterpret_cast<const uint4*>(wu));
      sg[0] = sg_row[kb0];
      su[0] = su_row[kb0];
      rg[1] = LoadNT(reinterpret_cast<const uint4*>(wg + 512));
      ru[1] = LoadNT(reinterpret_cast<const uint4*>(wu + 512));
      sg[1] = sg_row[kb0 + 4];
      su[1] = su_row[kb0 + 4];

#pragma unroll
      for (int s = 0; s < kSteps; ++s) {
        const uint4 cg = rg[s & 1];
        const uint4 cu = ru[s & 1];
        const float csg = sg[s & 1];
        const float csu = su[s & 1];
        if (s + 2 < kSteps) {
          const int nk = (s + 2) * 512;
          const int nkb = (s + 2) * 4 + kb0;
          rg[s & 1] = LoadNT(reinterpret_cast<const uint4*>(wg + nk));
          ru[s & 1] = LoadNT(reinterpret_cast<const uint4*>(wu + nk));
          sg[s & 1] = sg_row[nkb];
          su[s & 1] = su_row[nkb];
        }
        const int xoff = s * 512 + lane * 16;
#pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
          if (m >= nm) break;
          const float* xm = xs[m] + xoff;
          ag[m] = fmaf(Fp8Dot16Lut(cg, xm, e4m3_lut), csg, ag[m]);
          au[m] = fmaf(Fp8Dot16Lut(cu, xm, e4m3_lut), csu, au[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m >= nm) break;
        const float gv = WaveSum(ag[m]);
        const float uv = WaveSum(au[m]);
        if (lane == 0) mid[(size_t)(s0 + m0 + m) * kMoeInter + o] = Silu(gv) * uv;
      }
    }
    if (m0 + M_MAX < cnt) __syncthreads();
  }
}

// Decode routed MoE Down: [kHidden, kMoeInter] FP8 128x128 block-scaled.
// 1 KB LDS LUT + LDS-staged mid[M_MAX][kMoeInter] (3 KB for M_MAX=1, 9 KB for M_MAX=4 -> 4 blocks/CU)
// + 2 output rows per wave so both row loads issue back-to-back before wait.
template <int M_MAX>
__global__ void __launch_bounds__(256) Fp8MoeDecodeDownKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                              const int* __restrict__ u_exp,
                                                              const int* __restrict__ u_off,
                                                              const int* __restrict__ num_unique,
                                                              const float* __restrict__ mid,
                                                              float* __restrict__ dn) {
  const int u = blockIdx.y;
  if (u >= num_unique[0]) return;
  __shared__ float e4m3_lut[256];
  __shared__ float ms[M_MAX][kMoeInter];
  e4m3_lut[threadIdx.x] = E4m3FnFiniteToF32(static_cast<uint8_t>(threadIdx.x));

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o0 = blockIdx.x * 16 + wave;
  const int o1 = o0 + 8;
  const bool a0 = (o0 < kHidden);
  const bool a1 = (o1 < kHidden);

  const int e = u_exp[u];
  const int s0 = u_off[u], s1 = u_off[u + 1];
  const int cnt = s1 - s0;
  const Fp8ExpertPtrs ep = experts[e];
  constexpr int kBlocks = Fp8Grid(kMoeInter);
  const uint8_t* wd0 = a0 ? (ep.w[2] + (size_t)o0 * kMoeInter + lane * 16) : nullptr;
  const uint8_t* wd1 = a1 ? (ep.w[2] + (size_t)o1 * kMoeInter + lane * 16) : nullptr;
  const float* sd0_row = a0 ? (ep.scale[2] + (size_t)(o0 / kFp8Block) * kBlocks) : nullptr;
  const float* sd1_row = a1 ? (ep.scale[2] + (size_t)(o1 / kFp8Block) * kBlocks) : nullptr;
  const int kb0 = lane >> 3;

  for (int m0 = 0; m0 < cnt; m0 += M_MAX) {
    const int nm = (cnt - m0 < M_MAX) ? (cnt - m0) : M_MAX;
    for (int m = 0; m < nm; ++m) {
      const float4* src = reinterpret_cast<const float4*>(mid + (size_t)(s0 + m0 + m) * kMoeInter);
      float4* dst = reinterpret_cast<float4*>(ms[m]);
      for (int i = threadIdx.x; i < kMoeInter / 4; i += 256) dst[i] = src[i];
    }
    __syncthreads();

    if (a0) {
      float ad0[M_MAX], ad1[M_MAX];
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        ad0[m] = 0.f;
        ad1[m] = 0.f;
      }
      for (int k = 0; k < kMoeInter; k += 512) {
        const int kb = (k >> 7) + kb0;
        const uint4 d4_0 = LoadNT(reinterpret_cast<const uint4*>(wd0 + k));
        const float sd0 = sd0_row[kb];
        uint4 d4_1 = {};
        float sd1 = 0.f;
        if (a1) {
          d4_1 = LoadNT(reinterpret_cast<const uint4*>(wd1 + k));
          sd1 = sd1_row[kb];
        }
        const int moff = k + lane * 16;
#pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
          if (m >= nm) break;
          const float* mm = ms[m] + moff;
          ad0[m] = fmaf(Fp8Dot16Lut(d4_0, mm, e4m3_lut), sd0, ad0[m]);
          if (a1) ad1[m] = fmaf(Fp8Dot16Lut(d4_1, mm, e4m3_lut), sd1, ad1[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m >= nm) break;
        const float dv0 = WaveSum(ad0[m]);
        if (lane == 0) dn[(size_t)(s0 + m0 + m) * kHidden + o0] = dv0;
        if (a1) {
          const float dv1 = WaveSum(ad1[m]);
          if (lane == 0) dn[(size_t)(s0 + m0 + m) * kHidden + o1] = dv1;
        }
      }
    }
    if (m0 + M_MAX < cnt) __syncthreads();
  }
}

inline void LaunchFp8MoeDecode(const Fp8ExpertPtrs* experts, const int* u_exp, const int* u_off,
                               const int* u_rows, const int* num_unique, const float* x,
                               float* mid, float* dn, int max_u, int R, hipStream_t stream = nullptr) {
  const dim3 gu_grid((kMoeInter + 7) / 8, max_u);
  const dim3 dn_grid((kHidden + 15) / 16, max_u);
  if (R == 1) {
    Fp8MoeDecodeGateUpKernel<1><<<gu_grid, 256, 0, stream>>>(experts, u_exp, u_off, u_rows, num_unique, x, mid);
    Fp8MoeDecodeDownKernel<1><<<dn_grid, 256, 0, stream>>>(experts, u_exp, u_off, num_unique, mid, dn);
  } else {
    Fp8MoeDecodeGateUpKernel<2><<<gu_grid, 256, 0, stream>>>(experts, u_exp, u_off, u_rows, num_unique, x, mid);
    Fp8MoeDecodeDownKernel<4><<<dn_grid, 256, 0, stream>>>(experts, u_exp, u_off, num_unique, mid, dn);
  }
}

// Elementwise SwiGLU for BF16 shared expert: mid[i] = Silu(g[i]) * u[i].
__global__ void __launch_bounds__(256) SwigluKernel(const float* __restrict__ g, const float* __restrict__ u,
                                                    float* __restrict__ mid, size_t n) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n) mid[i] = Silu(g[i]) * u[i];
}

// Combine routed experts + shared expert into H (or abl_y when ABLATE=true).
template <bool ABLATE>
__global__ void __launch_bounds__(256) Fp8MoeCombineKernel(const float* __restrict__ dn,
                                                           const float* __restrict__ shared_dn,
                                                           const int* __restrict__ slot_map,
                                                           const float* __restrict__ wts,
                                                           const float* __restrict__ post,
                                                           float* __restrict__ out, int ldo, int R) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int r = blockIdx.y;
  if (d >= kHidden || r >= R) return;
  const float* wr = wts + (size_t)r * kSlots;
  float sum = wr[kTopK] * shared_dn[(size_t)r * kHidden + d];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int idx = slot_map[(size_t)r * kTopK + k];
    sum = fmaf(wr[k], dn[(size_t)idx * kHidden + d], sum);
  }
  if constexpr (ABLATE) {
    out[(size_t)r * ldo + d] = sum;
  } else {
    const float* pr = post + (size_t)r * kStreams;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) out[(size_t)r * ldo + s * kHidden + d] += pr[s] * sum;
  }
}

// ---- FP8 E4M3FN 128x128 block-scaled MoE prefill (WMMA 16x16x16) -------------------------------

struct Fp8PrefillTile {
  int expert;
  int start;  // offset in sorted pairs/row_ids
  int count;  // 1..16
  int n0;     // output column block start (multiple of 64)
};

// Plans 16-row x 64-col tiles for both GateUp (N=kMoeInter) and Down (N=kHidden).
__global__ void __launch_bounds__(256) Fp8MoePrefillPlanKernel(const int* __restrict__ offsets,
                                                               Fp8PrefillTile* __restrict__ gu_tiles,
                                                               Fp8PrefillTile* __restrict__ dn_tiles,
                                                               int* __restrict__ counts) {
  if (threadIdx.x != 0) return;
  int ng = 0, nd = 0;
  constexpr int kGuCols = (kMoeInter + 63) / 64;
  constexpr int kDnCols = (kHidden + 63) / 64;
  for (int e = 0; e < kExperts; ++e) {
    const int s0 = offsets[e], s1 = offsets[e + 1];
    for (int s = s0; s < s1; s += 16) {
      const int c = (s1 - s < 16) ? (s1 - s) : 16;
      for (int nb = 0; nb < kGuCols; ++nb) gu_tiles[ng++] = {e, s, c, nb * 64};
      for (int nb = 0; nb < kDnCols; ++nb) dn_tiles[nd++] = {e, s, c, nb * 64};
    }
  }
  counts[0] = ng;
  counts[1] = nd;
}

// Unpack 16 consecutive FP8 bytes into a BF16 WMMA fragment.
// Every finite E4M3FN value has <= 3 mantissa bits, so bits [15:0] of its IEEE FP32 encoding are 0
// and shifting right by 16 produces an exact BF16 code with full FP32 exponent range (no FP16 overflow).
__device__ __forceinline__ BF16x16 LoadFp8AsBf16x16(const uint8_t* p) {
  const uint4 q = *reinterpret_cast<const uint4*>(p);
  const uint32_t u[4] = {q.x, q.y, q.z, q.w};
  BF16x16 h;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    h[4 * g + 0] = static_cast<short>(F32ToBits(E4m3FnFiniteToF32(uint8_t(u[g]))) >> 16);
    h[4 * g + 1] = static_cast<short>(F32ToBits(E4m3FnFiniteToF32(uint8_t(u[g] >> 8))) >> 16);
    h[4 * g + 2] = static_cast<short>(F32ToBits(E4m3FnFiniteToF32(uint8_t(u[g] >> 16))) >> 16);
    h[4 * g + 3] = static_cast<short>(F32ToBits(E4m3FnFiniteToF32(uint8_t(u[g] >> 24))) >> 16);
  }
  return h;
}

// Prefill routed MoE Gate + Up + SiLU using native gfx1151 BF16 WMMA over 128-element FP8 scale blocks.
// 4 waves (128 threads) per block: wave w owns output cols [n0 + 16*w, n0 + 16*w + 16).
// Since 64 divides 128, every row in the wave shares a single scalar scale_inv[n0/128, kb].
__global__ void __launch_bounds__(128) Fp8MoePrefillGateUpKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                                 const Fp8PrefillTile* __restrict__ tiles,
                                                                 const int* __restrict__ tile_count,
                                                                 const int* __restrict__ row_ids,
                                                                 const float* __restrict__ x,
                                                                 float* __restrict__ mid) {
  __shared__ uint16_t As[16][128 + 8];
  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int row_l = lane & 15;
  const int total = tile_count[0];

  for (int tid = blockIdx.x; tid < total; tid += gridDim.x) {
    const Fp8PrefillTile tile = tiles[tid];
    const Fp8ExpertPtrs ep = experts[tile.expert];
    const int n_col = tile.n0 + wave * 16 + row_l;
    const int sb = tile.n0 / kFp8Block;
    const int k_blocks = Fp8Grid(kHidden);
    const bool valid_col = n_col < kMoeInter;
    const uint8_t* wg = valid_col ? (ep.w[0] + (size_t)n_col * kHidden) : nullptr;
    const uint8_t* wu = valid_col ? (ep.w[1] + (size_t)n_col * kHidden) : nullptr;
    const float* sg_row = ep.scale[0] + (size_t)sb * k_blocks;
    const float* su_row = ep.scale[1] + (size_t)sb * k_blocks;

    F8 ag = {}, au = {};
    for (int kb = 0; kb < k_blocks; ++kb) {
      const int k0 = kb * 128;
      for (int idx = t; idx < 16 * 32; idx += 128) {
        const int mr = idx >> 5;
        const int mc = (idx & 31) * 4;
        if (mr < tile.count) {
          const int r = row_ids[tile.start + mr];
          const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)r * kHidden + k0 + mc);
          As[mr][mc + 0] = F32ToBf16(xv.x);
          As[mr][mc + 1] = F32ToBf16(xv.y);
          As[mr][mc + 2] = F32ToBf16(xv.z);
          As[mr][mc + 3] = F32ToBf16(xv.w);
        } else {
          As[mr][mc + 0] = 0;
          As[mr][mc + 1] = 0;
          As[mr][mc + 2] = 0;
          As[mr][mc + 3] = 0;
        }
      }
      __syncthreads();

      F8 bg = {}, bu = {};
      if (valid_col) {
#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
          const BF16x16 a_frag = *reinterpret_cast<const BF16x16*>(&As[row_l][ks]);
          const BF16x16 g_frag = LoadFp8AsBf16x16(wg + k0 + ks);
          const BF16x16 u_frag = LoadFp8AsBf16x16(wu + k0 + ks);
          bg = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, g_frag, bg);
          bu = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, u_frag, bu);
        }
        const float sg = sg_row[kb];
        const float su = su_row[kb];
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          ag[z] = fmaf(bg[z], sg, ag[z]);
          au[z] = fmaf(bu[z], su, au[z]);
        }
      }
      __syncthreads();
    }

    if (valid_col) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int mr = prefill::FragmentRow(z);
        if (mr < tile.count) mid[(size_t)(tile.start + mr) * kMoeInter + n_col] = Silu(ag[z]) * au[z];
      }
    }
  }
}

// Prefill routed MoE Down using native gfx1151 BF16 WMMA over 128-element FP8 scale blocks.
__global__ void __launch_bounds__(128) Fp8MoePrefillDownKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                               const Fp8PrefillTile* __restrict__ tiles,
                                                               const int* __restrict__ tile_count,
                                                               const float* __restrict__ mid,
                                                               float* __restrict__ dn) {
  __shared__ uint16_t As[16][128 + 8];
  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int row_l = lane & 15;
  const int total = tile_count[0];

  for (int tid = blockIdx.x; tid < total; tid += gridDim.x) {
    const Fp8PrefillTile tile = tiles[tid];
    const Fp8ExpertPtrs ep = experts[tile.expert];
    const int n_col = tile.n0 + wave * 16 + row_l;
    const int sb = tile.n0 / kFp8Block;
    const int k_blocks = Fp8Grid(kMoeInter);
    const bool valid_col = n_col < kHidden;
    const uint8_t* wd = valid_col ? (ep.w[2] + (size_t)n_col * kMoeInter) : nullptr;
    const float* sd_row = ep.scale[2] + (size_t)sb * k_blocks;

    F8 ad = {};
    for (int kb = 0; kb < k_blocks; ++kb) {
      const int k0 = kb * 128;
      for (int idx = t; idx < 16 * 32; idx += 128) {
        const int mr = idx >> 5;
        const int mc = (idx & 31) * 4;
        if (mr < tile.count) {
          const float4 mv = *reinterpret_cast<const float4*>(mid + (size_t)(tile.start + mr) * kMoeInter + k0 + mc);
          As[mr][mc + 0] = F32ToBf16(mv.x);
          As[mr][mc + 1] = F32ToBf16(mv.y);
          As[mr][mc + 2] = F32ToBf16(mv.z);
          As[mr][mc + 3] = F32ToBf16(mv.w);
        } else {
          As[mr][mc + 0] = 0;
          As[mr][mc + 1] = 0;
          As[mr][mc + 2] = 0;
          As[mr][mc + 3] = 0;
        }
      }
      __syncthreads();

      F8 bd = {};
      if (valid_col) {
#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
          const BF16x16 a_frag = *reinterpret_cast<const BF16x16*>(&As[row_l][ks]);
          const BF16x16 d_frag = LoadFp8AsBf16x16(wd + k0 + ks);
          bd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, d_frag, bd);
        }
        const float sd = sd_row[kb];
#pragma unroll
        for (int z = 0; z < 8; ++z) ad[z] = fmaf(bd[z], sd, ad[z]);
      }
      __syncthreads();
    }

    if (valid_col) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int mr = prefill::FragmentRow(z);
        if (mr < tile.count) dn[(size_t)(tile.start + mr) * kHidden + n_col] = ad[z];
      }
    }
  }
}

// Inverse permutation for prefill MoE dispatch: inverse[pairs[i]] = i.
__global__ void __launch_bounds__(256) Fp8MoeInverseKernel(const int* __restrict__ pairs, int* __restrict__ inverse,
                                                           int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) inverse[pairs[i]] = i;
}

#endif  // !defined(MODULAR_SKIP_SHARED_GLOBALS)

}  // namespace crucible::qwen4
