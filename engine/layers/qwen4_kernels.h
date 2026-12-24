// Native gfx1151 kernels for Qwen4-35B-A3B-FP8:
// - BF16 dense decode GEMV (wave32 streaming LoadNT, float or __half input, store or HC residual)
// - BF16 dense prefill GEMM (native gfx1151 WMMA bf16 16x16x16, 64x64x32 LDS-tiled)
// - FP8 E4M3FN 128x128 block-scaled routed MoE (decode + WMMA prefill) + BF16 shared expert
// - FP8 E4M3FN scalar-scaled PLE n-gram gather (GPU-resident and host-gathered CRUCIBLE_PLE_HOST=1)
//
// Designed for zero scratch / zero VGPR spills on gfx1151 (verified with tools/kernel_regs.py).
#pragma once

#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "../exl3/lookahead.h"
#include "../gfx1151/common.h"
#if !defined(MODULAR_SKIP_SHARED_GLOBALS)
#include "../gfx1151/huffman_bf16_gemv.cuh"
#endif
#include "../gfx1151/prefill_wmma.h"
#include "../gfx1151/stride_pad.h"
#include "../model/flashnext/geometry.h"
#include "bf16_dispatch.h"
#include "kernels/prefill_moe.h"
#include "persistent_decode.h"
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

// Exact conversion of 8 RoundH-valued floats to 8 __halfs packed into one uint4 (zero rounding
// error for x_ produced by HcW2Kernel / HcMixKernel / HcQ8MixKernel). Halves LDS footprint (4 KB/row)
// and eliminates 2-way LDS bank conflicts on 16-byte loads.
__device__ __forceinline__ uint4 Float8ToHalfU4(const float* __restrict__ p) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  return make_uint4(__builtin_bit_cast(uint32_t, __floats2half2_rn(a.x, a.y)),
                    __builtin_bit_cast(uint32_t, __floats2half2_rn(a.z, a.w)),
                    __builtin_bit_cast(uint32_t, __floats2half2_rn(b.x, b.y)),
                    __builtin_bit_cast(uint32_t, __floats2half2_rn(b.z, b.w)));
}

template <int R_MAX, bool HALF_X, int CHUNK_U4 = 512, bool EXACT_R = false>
__device__ __forceinline__ void Bf16AccumStep(const uint4 w4, const uint4 xs[R_MAX][CHUNK_U4], int local_k, int lane,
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
    if constexpr (!EXACT_R) {
      if (r >= R) break;
    }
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

// ---- Split-4 BF16 decode GEMV for O=2048, I=4096 (gdn_oproj, qsa_oproj, R=1..4) ----------------
// 4 waves per output row (2 rows per 256-thread block -> 1,024 blocks = 8,192 waves on 40 CUs).
// Each wave reads 1,024 BF16 elements = 4 upfront LoadNT(uint4)s (straight-line, zero loop) and
// merges the 4 quarter-K partials deterministically in union LDS with zero atomics and zero scratch.
template <int R_MAX, bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16OprojSplit4Kernel(const uint16_t* __restrict__ W, int O,
                                                             const __half* __restrict__ x_ptr, int ldx,
                                                             float* __restrict__ y, int ldy,
                                                             const float* __restrict__ post, int R) {
  static_assert(kMixerOutWidth % 1024 == 0);
  constexpr int kQuarterK = kMixerOutWidth / 4;
  constexpr int kSteps = kQuarterK / 256;
  static_assert(kSteps == 4);
  __shared__ union {
    uint4 xs[R_MAX][512];
    float partial[2][4][R_MAX];
  } smem;

  for (int r = 0; r < R; ++r) {
    const uint4* src = reinterpret_cast<const uint4*>(x_ptr + (size_t)r * ldx);
    for (int i = threadIdx.x; i < kMixerOutWidth / 8; i += 256) smem.xs[r][i] = src[i];
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >> 2;  // 0..1
  const int q_id = wave & 3;         // 0..3
  const int o = blockIdx.x * 2 + row_in_blk;
  const bool active = (o < O);

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  if (active) {
    const int k_base = q_id * kQuarterK;
    const uint16_t* w_row = W + (size_t)o * kMixerOutWidth + k_base + lane * 8;
    const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
    const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
    const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + 512));
    const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + 768));
    Bf16AccumStep<R_MAX, true>(r0, smem.xs, k_base, lane, R, acc);
    Bf16AccumStep<R_MAX, true>(r1, smem.xs, k_base + 256, lane, R, acc);
    Bf16AccumStep<R_MAX, true>(r2, smem.xs, k_base + 512, lane, R, acc);
    Bf16AccumStep<R_MAX, true>(r3, smem.xs, k_base + 768, lane, R, acc);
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
      smem.partial[row_in_blk][q_id][r] = acc[r];
    }
  }
  __syncthreads();

  if (active && q_id == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      const float v = (smem.partial[row_in_blk][0][r] + smem.partial[row_in_blk][1][r]) +
                      (smem.partial[row_in_blk][2][r] + smem.partial[row_in_blk][3][r]);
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

// Single-pass R=5..8 Split-2 oproj (2 chunks of 2048 __halfs = 32 KB LDS -> 1 DRAM pass over W).
// Row invariance: wave half_id of chunk c reads K quarter q = 2c + half_id, the quarter that wave
// q reads in Bf16OprojSplit4Kernel. Each quarter keeps its own accumulator and the merge is (q0 + q1) + (q2 + q3), so
// a row of an R = 5..8 launch equals the R = 1..4 result bit for bit (tests/qwen4_batch_rows_test.hip).
template <bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16OprojSplit2Chunked8Kernel(const uint16_t* __restrict__ W, int O,
                                                                     const __half* __restrict__ x_ptr, int ldx,
                                                                     float* __restrict__ y, int ldy,
                                                                     const float* __restrict__ post, int R) {
  static_assert(kMixerOutWidth == 4096);
  __shared__ union {
    uint4 xs[8][256];  // 8 rows x 2048 __halfs = 32 KB
    float partial[4][4][8];  // [row_in_blk][K quarter][row]
  } smem;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >> 1;
  const int half_id = wave & 1;
  const int o = blockIdx.x * 4 + row_in_blk;
  const bool active = (o < O);

  float acc[2][8];  // [chunk][row]: one accumulator per K quarter
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[c][r] = 0.f;

#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int c_base = c * 2048;
    for (int r = 0; r < R; ++r) {
      const uint4* src = reinterpret_cast<const uint4*>(x_ptr + (size_t)r * ldx + c_base);
      smem.xs[r][threadIdx.x] = src[threadIdx.x];
    }
    __syncthreads();
    if (active) {
      const int local_base = half_id * 1024;
      const uint16_t* w_row = W + (size_t)o * kMixerOutWidth + c_base + local_base + lane * 8;
      const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
      const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
      const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + 512));
      const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + 768));
      Bf16AccumStep<8, true, 256>(r0, smem.xs, local_base, lane, R, acc[c]);
      Bf16AccumStep<8, true, 256>(r1, smem.xs, local_base + 256, lane, R, acc[c]);
      Bf16AccumStep<8, true, 256>(r2, smem.xs, local_base + 512, lane, R, acc[c]);
      Bf16AccumStep<8, true, 256>(r3, smem.xs, local_base + 768, lane, R, acc[c]);
    }
    __syncthreads();
  }

  if (active) {
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r >= R) break;
        acc[c][r] = WaveSum(acc[c][r]);
      }
    if (lane == 0) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (r >= R) break;
          smem.partial[row_in_blk][2 * c + half_id][r] = acc[c][r];
        }
    }
  }
  __syncthreads();
  if (active && half_id == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r >= R) break;
      const float v = (smem.partial[row_in_blk][0][r] + smem.partial[row_in_blk][1][r]) +
                      (smem.partial[row_in_blk][2][r] + smem.partial[row_in_blk][3][r]);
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

// Single-pass R=9..16 oproj (4 quarter-chunks of 1024 __halfs = 32 KB LDS -> 1x DRAM pass over W).
// 1 wave per output row (8 rows/block); per-quarter WaveSum + (q0+q1)+(q2+q3) is bitwise equal to Bf16OprojSplit4Kernel.
template <bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16OprojChunked16Kernel(const uint16_t* __restrict__ W, int O,
                                                                const __half* __restrict__ x_ptr, int ldx,
                                                                float* __restrict__ y, int ldy,
                                                                const float* __restrict__ post, int R) {
  static_assert(kMixerOutWidth == 4096);
  __shared__ uint4 xs[16][128];  // 16 rows x 1024 __halfs = 32 KB

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const int load_r = threadIdx.x >> 7;   // 0..1
  const int load_c = threadIdx.x & 127;  // 0..127

  float p01[16], p23[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    p01[r] = 0.f;
    p23[r] = 0.f;
  }

  for (int c = 0; c < 4; ++c) {
    const int c_base = c * 1024;
    for (int r0 = 0; r0 < R; r0 += 2) {
      const int rr = r0 + load_r;
      if (rr < R) {
        const uint4* src = reinterpret_cast<const uint4*>(x_ptr + (size_t)rr * ldx + c_base);
        xs[rr][load_c] = src[load_c];
      }
    }
    __syncthreads();
    if (active) {
      float acc[16];
#pragma unroll
      for (int r = 0; r < 16; ++r) acc[r] = 0.f;
      const uint16_t* w_row = W + (size_t)o * kMixerOutWidth + c_base + lane * 8;
      const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
      const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
      const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + 512));
      const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + 768));
      Bf16AccumStep<16, true, 128>(r0, xs, 0, lane, R, acc);
      Bf16AccumStep<16, true, 128>(r1, xs, 256, lane, R, acc);
      Bf16AccumStep<16, true, 128>(r2, xs, 512, lane, R, acc);
      Bf16AccumStep<16, true, 128>(r3, xs, 768, lane, R, acc);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        if (r < R) {
          const float qv = WaveSum(acc[r]);
          if (c == 0) {
            p01[r] = qv;
          } else if (c == 1) {
            p01[r] += qv;
          } else if (c == 2) {
            p23[r] = qv;
          } else if (lane == 0) {
            const float v = p01[r] + (p23[r] + qv);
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
    }
    if (c < 3) __syncthreads();
  }
}

// ---- Split-4 BF16 decode GEMV for square O=2048, I=2048 (mtp.fc_embedding / mtp.fc_hidden) ----
// 4 waves/row (2 rows/block -> 1,024 blocks vs 256 in Bf16GemvKernel), 2 upfront LoadNT(uint4)s,
// float LDS (8..32 KB for R=1..4) so R=4 (e.g. 4 streams of R=1 fh) completes in 1 DRAM pass!
template <int R_MAX>
__global__ void __launch_bounds__(256) Bf16SquareSplit4Kernel(const uint16_t* __restrict__ W, int O,
                                                              const float* __restrict__ x_ptr, int ldx,
                                                              float* __restrict__ y, int ldy, int R) {
  static_assert(kHidden == 2048 && R_MAX <= 4);
  __shared__ union {
    uint4 xs[R_MAX][512];  // R_MAX * 8 KB <= 32 KB
    float partial[2][4][R_MAX];
  } smem;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >> 2;
  const int q_id = wave & 3;
  const int o = blockIdx.x * 2 + row_in_blk;
  const bool active = (o < O);

  uint4 r0 = {}, r1 = {};
  const int k_base = q_id * 512;
  if (active) {
    const uint16_t* w_row = W + (size_t)o * kHidden + k_base + lane * 8;
    r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
    r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
  }

#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    const uint4* src = reinterpret_cast<const uint4*>(x_ptr + (size_t)r * ldx);
    smem.xs[r][threadIdx.x] = src[threadIdx.x];
    smem.xs[r][threadIdx.x + 256] = src[threadIdx.x + 256];
  }
  __syncthreads();

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  if (active) {
    Bf16AccumStep<R_MAX, false, 512, true>(r0, smem.xs, k_base, lane, R, acc);
    Bf16AccumStep<R_MAX, false, 512, true>(r1, smem.xs, k_base + 256, lane, R, acc);
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) acc[r] = WaveSum(acc[r]);
  }
  __syncthreads();
  if (active && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) smem.partial[row_in_blk][q_id][r] = acc[r];
  }
  __syncthreads();
  if (active && q_id == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      y[(size_t)r * ldy + o] = (smem.partial[row_in_blk][0][r] + smem.partial[row_in_blk][1][r]) +
                               (smem.partial[row_in_blk][2][r] + smem.partial[row_in_blk][3][r]);
    }
  }
}

// Single-pass R=5..8 Split-4 BF16 decode GEMV for square O=2048, I=2048 (DFlash2 q_proj / o_proj).
// Uses __half LDS staging (8 * 4 KB = 32 KB) so R=8 completes in 1 DRAM pass across 1,024 blocks.
__global__ void __launch_bounds__(256) Bf16SquareSplit4R8Kernel(const uint16_t* __restrict__ W, int O,
                                                                const float* __restrict__ x_ptr, int ldx,
                                                                float* __restrict__ y, int ldy, int R) {
  static_assert(kHidden == 2048);
  __shared__ union {
    uint4 xs[8][256];  // 8 rows x 2048 __halfs = 32 KB
    float partial[2][4][8];
  } smem;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >> 2;
  const int q_id = wave & 3;
  const int o = blockIdx.x * 2 + row_in_blk;
  const bool active = (o < O);

  uint4 r0 = {}, r1 = {};
  const int k_base = q_id * 512;
  if (active) {
    const uint16_t* w_row = W + (size_t)o * kHidden + k_base + lane * 8;
    r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
    r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
  }

  for (int r = 0; r < R; ++r) smem.xs[r][threadIdx.x] = Float8ToHalfU4(x_ptr + (size_t)r * ldx + threadIdx.x * 8);
  __syncthreads();

  float acc[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) acc[r] = 0.f;

  if (active) {
    Bf16AccumStep<8, true, 256>(r0, smem.xs, k_base, lane, R, acc);
    Bf16AccumStep<8, true, 256>(r1, smem.xs, k_base + 256, lane, R, acc);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r >= R) break;
      acc[r] = WaveSum(acc[r]);
    }
  }
  __syncthreads();
  if (active && lane == 0) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r >= R) break;
      smem.partial[row_in_blk][q_id][r] = acc[r];
    }
  }
  __syncthreads();
  if (active && q_id == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r >= R) break;
      y[(size_t)r * ldy + o] = (smem.partial[row_in_blk][0][r] + smem.partial[row_in_blk][1][r]) +
                               (smem.partial[row_in_blk][2][r] + smem.partial[row_in_blk][3][r]);
    }
  }
}

// Single-pass R=5..8 BF16 GEMV for float x with I multiple of 1024 (e.g. lm_head [248320, 2048]).
template <bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16GemvChunked8Kernel(const uint16_t* __restrict__ W, int O, int I,
                                                              const float* __restrict__ x_ptr, int ldx,
                                                              float* __restrict__ y, int ldy,
                                                              const float* __restrict__ post, int R) {
  __shared__ uint4 xs[8][256];  // 8 rows x 1024 floats = 32 KB
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const uint16_t* w_row = active ? (W + (size_t)o * I + lane * 8) : nullptr;

  float acc[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) acc[r] = 0.f;

  for (int k0 = 0; k0 < I; k0 += 1024) {
    for (int r = 0; r < R; ++r) {
      const uint4* src = reinterpret_cast<const uint4*>(x_ptr + (size_t)r * ldx + k0);
      xs[r][threadIdx.x] = src[threadIdx.x];
    }
    __syncthreads();
    if (active) {
      const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0));
      const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 256));
      const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 512));
      const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 768));
      Bf16AccumStep<8, false, 256>(r0, xs, 0, lane, R, acc);
      Bf16AccumStep<8, false, 256>(r1, xs, 256, lane, R, acc);
      Bf16AccumStep<8, false, 256>(r2, xs, 512, lane, R, acc);
      Bf16AccumStep<8, false, 256>(r3, xs, 768, lane, R, acc);
    }
    if (k0 + 1024 < I) __syncthreads();
  }

  if (!active) return;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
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

// ---- Fused multi-output BF16 decode projection (e.g. GDN qkv+z, QSA q+k+v+idx) -----------------
// Stages x[R][kHidden] once in LDS and projects into N_OUT output matrices in a single launch.
// Single-pass R=9..16 BF16 GEMV for float x and I % 512 == 0 (512-float chunks -> 32 KB LDS, 1x DRAM pass).
template <bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16GemvChunked16Kernel(const uint16_t* __restrict__ W, int O, int I,
                                                               const float* __restrict__ x_ptr, int ldx,
                                                               float* __restrict__ y, int ldy,
                                                               const float* __restrict__ post, int R) {
  __shared__ uint4 xs[16][128];  // 16 rows x 512 floats = 32 KB

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const int load_r = threadIdx.x >> 7;   // 0..1
  const int load_c = threadIdx.x & 127;  // 0..127

  float acc[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) acc[r] = 0.f;

  for (int k0 = 0; k0 < I; k0 += 512) {
    for (int r0 = 0; r0 < R; r0 += 2) {
      const int rr = r0 + load_r;
      if (rr < R) {
        const uint4* src = reinterpret_cast<const uint4*>(x_ptr + (size_t)rr * ldx + k0);
        xs[rr][load_c] = src[load_c];
      }
    }
    __syncthreads();
    if (active) {
      const uint16_t* w_row = W + (size_t)o * I + k0 + lane * 8;
      const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
      const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
      Bf16AccumStep<16, false, 128>(r0, xs, 0, lane, R, acc);
      Bf16AccumStep<16, false, 128>(r1, xs, 256, lane, R, acc);
    }
    __syncthreads();
  }

  if (!active) return;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if (r < R) {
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
}

template <int N_OUT>
struct Bf16ProjSpec {
  const uint16_t* W[N_OUT];
  float* y[N_OUT];
  int O[N_OUT];
  int cumO[N_OUT];
};

// ---- Fused multi-output BF16 decode projection (R=1..8, exact __half LDS staging) --------------
// x_ from HC mixer is already RoundH-quantized, so staging xs[R_MAX][256] as uint4 (8 __halfs) is
// bit-exact, halves LDS (4..32 KB for R=1..8 -> 2..4 blocks/CU with ZERO chunking!), halves
// ds_load_b128 traffic, and eliminates 2-way LDS bank conflicts.
template <int R_MAX, int N_OUT>
__global__ void __launch_bounds__(256) Bf16FusedProjKernel(Bf16ProjSpec<N_OUT> spec,
                                                           const float* __restrict__ x, int ldx, int R) {
  static_assert(kHidden == 2048);
  __shared__ uint4 xs[R_MAX][256];
  constexpr bool kExact = (R_MAX <= 4);
  if constexpr (kExact) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) xs[r][threadIdx.x] = Float8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
  } else {
    for (int r = 0; r < R; ++r) xs[r][threadIdx.x] = Float8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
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

  // Explicit 4-deep LoadNT ring (zero branches in K-loop for R=1..4 -> full 240 GB/s in MTP!).
  uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
  uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
  uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + 512));
  uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + 768));

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  const uint4 r4 = LoadNT(reinterpret_cast<const uint4*>(w_row + 1024));
  Bf16AccumStep<R_MAX, true, 256, kExact>(r0, xs, 0, lane, R, acc);
  const uint4 r5 = LoadNT(reinterpret_cast<const uint4*>(w_row + 1280));
  Bf16AccumStep<R_MAX, true, 256, kExact>(r1, xs, 256, lane, R, acc);
  const uint4 r6 = LoadNT(reinterpret_cast<const uint4*>(w_row + 1536));
  Bf16AccumStep<R_MAX, true, 256, kExact>(r2, xs, 512, lane, R, acc);
  const uint4 r7 = LoadNT(reinterpret_cast<const uint4*>(w_row + 1792));
  Bf16AccumStep<R_MAX, true, 256, kExact>(r3, xs, 768, lane, R, acc);
  Bf16AccumStep<R_MAX, true, 256, kExact>(r4, xs, 1024, lane, R, acc);
  Bf16AccumStep<R_MAX, true, 256, kExact>(r5, xs, 1280, lane, R, acc);
  Bf16AccumStep<R_MAX, true, 256, kExact>(r6, xs, 1536, lane, R, acc);
  Bf16AccumStep<R_MAX, true, 256, kExact>(r7, xs, 1792, lane, R, acc);

  float* y_out = spec.y[idx];
  const int ldy = spec.O[idx];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if constexpr (!kExact) {
      if (r >= R) break;
    }
    const float v = WaveSum(acc[r]);
    if (lane == 0) y_out[(size_t)r * ldy + o] = v;
  }
}

// Single-pass R=9..16 fused multi-output BF16 decode projection (2 chunks of 1024 __halfs = 32 KB LDS -> 1x DRAM pass).
template <int N_OUT>
__global__ void __launch_bounds__(256) Bf16FusedProjChunked16Kernel(Bf16ProjSpec<N_OUT> spec,
                                                                    const float* __restrict__ x, int ldx, int R) {
  static_assert(kHidden == 2048);
  __shared__ uint4 xs[16][128];  // 16 rows x 1024 __halfs = 32 KB

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + wave;
  const bool active = (g < spec.cumO[N_OUT - 1]);
  const int load_r = threadIdx.x >> 7;   // 0..1
  const int load_c = threadIdx.x & 127;  // 0..127

  int idx = N_OUT - 1;
  int base = 0;
  if (active) {
#pragma unroll
    for (int j = 0; j < N_OUT; ++j) {
      if (g < spec.cumO[j]) {
        idx = j;
        base = (j == 0) ? 0 : spec.cumO[j - 1];
        break;
      }
    }
  }
  const int o = g - base;
  const uint16_t* w_base = active ? (spec.W[idx] + (size_t)o * kHidden + lane * 8) : nullptr;

  float acc[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) acc[r] = 0.f;

  for (int c = 0; c < 2; ++c) {
    const int c_base = c * 1024;
    for (int r0 = 0; r0 < R; r0 += 2) {
      const int rr = r0 + load_r;
      if (rr < R) xs[rr][load_c] = Float8ToHalfU4(x + (size_t)rr * ldx + c_base + load_c * 8);
    }
    __syncthreads();
    if (active) {
      const uint16_t* w_row = w_base + c_base;
      const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
      const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
      const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + 512));
      const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + 768));
      Bf16AccumStep<16, true, 128>(r0, xs, 0, lane, R, acc);
      Bf16AccumStep<16, true, 128>(r1, xs, 256, lane, R, acc);
      Bf16AccumStep<16, true, 128>(r2, xs, 512, lane, R, acc);
      Bf16AccumStep<16, true, 128>(r3, xs, 768, lane, R, acc);
    }
    __syncthreads();
  }

  if (!active) return;
  float* y_out = spec.y[idx];
  const int ldy = spec.O[idx];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if (r < R) {
      const float v = WaveSum(acc[r]);
      if (lane == 0) y_out[(size_t)r * ldy + o] = v;
    }
  }
}

// Single-pass R=9..16 fused 2-output BF16 projection with exact 4-quarter (q0+q1)+(q2+q3) WaveSum order
// so shared-expert sg+su is bitwise equal to Bf16GateUpSwigluKernel<1..8> while keeping 1x DRAM pass.
__global__ void __launch_bounds__(256) Bf16FusedProj2Split4Chunked16Kernel(Bf16ProjSpec<2> spec,
                                                                           const float* __restrict__ x, int ldx,
                                                                           int R) {
  static_assert(kHidden == 2048);
  __shared__ uint4 xs[16][128];  // 16 rows x 1024 __halfs = 32 KB

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + wave;
  const bool active = (g < spec.cumO[1]);
  const int load_r = threadIdx.x >> 7;
  const int load_c = threadIdx.x & 127;

  const int idx = (g < spec.cumO[0]) ? 0 : 1;
  const int o = g - (idx ? spec.cumO[0] : 0);
  const uint16_t* w_base = active ? (spec.W[idx] + (size_t)o * kHidden + lane * 8) : nullptr;

  float p01[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) p01[r] = 0.f;

  // Chunk 0: quarters 0 (0..511) and 1 (512..1023)
  for (int r0 = 0; r0 < R; r0 += 2) {
    const int rr = r0 + load_r;
    if (rr < R) xs[rr][load_c] = Float8ToHalfU4(x + (size_t)rr * ldx + load_c * 8);
  }
  __syncthreads();
  if (active) {
    const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_base));
    const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_base + 256));
    const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_base + 512));
    const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_base + 768));
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.f;
    Bf16AccumStep<16, true, 128>(r0, xs, 0, lane, R, acc);
    Bf16AccumStep<16, true, 128>(r1, xs, 256, lane, R, acc);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (r < R) p01[r] = WaveSum(acc[r]);
      acc[r] = 0.f;
    }
    Bf16AccumStep<16, true, 128>(r2, xs, 512, lane, R, acc);
    Bf16AccumStep<16, true, 128>(r3, xs, 768, lane, R, acc);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (r < R) p01[r] += WaveSum(acc[r]);
    }
  }
  __syncthreads();

  // Chunk 1: quarters 2 (1024..1535) and 3 (1536..2047)
  for (int r0 = 0; r0 < R; r0 += 2) {
    const int rr = r0 + load_r;
    if (rr < R) xs[rr][load_c] = Float8ToHalfU4(x + (size_t)rr * ldx + 1024 + load_c * 8);
  }
  __syncthreads();
  if (!active) return;
  const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_base + 1024));
  const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_base + 1280));
  const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_base + 1536));
  const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_base + 1792));
  float acc[16], p2[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    acc[r] = 0.f;
    p2[r] = 0.f;
  }
  Bf16AccumStep<16, true, 128>(r0, xs, 0, lane, R, acc);
  Bf16AccumStep<16, true, 128>(r1, xs, 256, lane, R, acc);
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if (r < R) p2[r] = WaveSum(acc[r]);
    acc[r] = 0.f;
  }
  Bf16AccumStep<16, true, 128>(r2, xs, 512, lane, R, acc);
  Bf16AccumStep<16, true, 128>(r3, xs, 768, lane, R, acc);
  float* y_out = spec.y[idx];
  const int ldy = spec.O[idx];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if (r < R) {
      const float q3 = WaveSum(acc[r]);
      if (lane == 0) y_out[(size_t)r * ldy + o] = p01[r] + (p2[r] + q3);
    }
  }
}

// Single-pass R=9..16 BF16 lm_head GEMV (2 chunks of 1024 __halfs = 32 KB LDS -> 1x read of 1.0 GB lm_head).
__global__ void __launch_bounds__(256) Bf16HeadChunked16Kernel(const uint16_t* __restrict__ W, int O,
                                                               const float* __restrict__ x, int ldx,
                                                               float* __restrict__ y, int ldy, int R) {
  static_assert(kHidden == 2048);
  __shared__ uint4 xs[16][128];

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const int load_r = threadIdx.x >> 7;
  const int load_c = threadIdx.x & 127;
  const uint16_t* w_base = active ? (W + (size_t)o * kHidden + lane * 8) : nullptr;

  float acc[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) acc[r] = 0.f;

  for (int c = 0; c < 2; ++c) {
    const int c_base = c * 1024;
    for (int r0 = 0; r0 < R; r0 += 2) {
      const int rr = r0 + load_r;
      if (rr < R) xs[rr][load_c] = Float8ToHalfU4(x + (size_t)rr * ldx + c_base + load_c * 8);
    }
    __syncthreads();
    if (active) {
      const uint16_t* w_row = w_base + c_base;
      const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
      const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
      const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + 512));
      const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + 768));
      Bf16AccumStep<16, true, 128>(r0, xs, 0, lane, R, acc);
      Bf16AccumStep<16, true, 128>(r1, xs, 256, lane, R, acc);
      Bf16AccumStep<16, true, 128>(r2, xs, 512, lane, R, acc);
      Bf16AccumStep<16, true, 128>(r3, xs, 768, lane, R, acc);
    }
    __syncthreads();
  }

  if (!active) return;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if (r < R) {
      const float v = WaveSum(acc[r]);
      if (lane == 0) y[(size_t)r * ldy + o] = v;
    }
  }
}

// ---- BF16 lm_head decode GEMV (R=1..8, exact __half LDS staging, zero branches for R=1..4) -----
template <int R_MAX>
__global__ void __launch_bounds__(256) Bf16HeadGemvKernel(const uint16_t* __restrict__ W, int O,
                                                          const float* __restrict__ x, int ldx,
                                                          float* __restrict__ y, int ldy, int R) {
  static_assert(kHidden == 2048);
  constexpr bool kExact = (R_MAX <= 4);
  __shared__ uint4 xs[R_MAX][256];
  if constexpr (kExact) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) xs[r][threadIdx.x] = Float8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
  } else {
    for (int r = 0; r < R; ++r) xs[r][threadIdx.x] = Float8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  if (o >= O) return;
  const uint16_t* w_row = W + (size_t)o * kHidden + lane * 8;

  const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
  const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
  const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + 512));
  const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + 768));

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  const uint4 r4 = LoadNT(reinterpret_cast<const uint4*>(w_row + 1024));
  Bf16AccumStep<R_MAX, true, 256, kExact>(r0, xs, 0, lane, R, acc);
  const uint4 r5 = LoadNT(reinterpret_cast<const uint4*>(w_row + 1280));
  Bf16AccumStep<R_MAX, true, 256, kExact>(r1, xs, 256, lane, R, acc);
  const uint4 r6 = LoadNT(reinterpret_cast<const uint4*>(w_row + 1536));
  Bf16AccumStep<R_MAX, true, 256, kExact>(r2, xs, 512, lane, R, acc);
  const uint4 r7 = LoadNT(reinterpret_cast<const uint4*>(w_row + 1792));
  Bf16AccumStep<R_MAX, true, 256, kExact>(r3, xs, 768, lane, R, acc);
  Bf16AccumStep<R_MAX, true, 256, kExact>(r4, xs, 1024, lane, R, acc);
  Bf16AccumStep<R_MAX, true, 256, kExact>(r5, xs, 1280, lane, R, acc);
  Bf16AccumStep<R_MAX, true, 256, kExact>(r6, xs, 1536, lane, R, acc);
  Bf16AccumStep<R_MAX, true, 256, kExact>(r7, xs, 1792, lane, R, acc);

#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if constexpr (!kExact) {
      if (r >= R) break;
    }
    const float v = WaveSum(acc[r]);
    if (lane == 0) y[(size_t)r * ldy + o] = v;
  }
}

// ---- Fused BF16 shared-expert Gate + Up + SwiGLU (Split-4 Gate/Up, exact __half LDS, R=1..8) ---
// 1 output row per block (512 blocks = 12.8 blocks/CU): waves 0..3 compute 4 quarters of Gate,
// waves 4..7 compute 4 quarters of Up. Uses exact __half LDS (4..32 KB for R=1..8, zero chunking!).
template <int R_MAX>
__global__ void __launch_bounds__(256) Bf16GateUpSwigluKernel(const uint16_t* __restrict__ Wg,
                                                              const uint16_t* __restrict__ Wu, int O,
                                                              const float* __restrict__ x, int ldx,
                                                              float* __restrict__ mid, int ldm, int R) {
  static_assert(kHidden == 2048);
  __shared__ union {
    uint4 xs[R_MAX][256];
    float partial[2][4][R_MAX];
  } smem;

  for (int r = 0; r < R; ++r) smem.xs[r][threadIdx.x] = Float8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
  __syncthreads();

  const int o = blockIdx.x;
  if (o >= O) return;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int is_up = wave >> 2;  // 0: Gate, 1: Up
  const int q_id = wave & 3;    // 0..3 (512 elems each)
  const int k_base = q_id * 512;
  const uint16_t* w_row = (is_up ? Wu : Wg) + (size_t)o * kHidden + k_base + lane * 8;

  const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
  const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  Bf16AccumStep<R_MAX, true, 256>(r0, smem.xs, k_base, lane, R, acc);
  Bf16AccumStep<R_MAX, true, 256>(r1, smem.xs, k_base + 256, lane, R, acc);

#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    acc[r] = WaveSum(acc[r]);
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      smem.partial[is_up][q_id][r] = acc[r];
    }
  }
  __syncthreads();
  if (wave == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      const float gv = (smem.partial[0][0][r] + smem.partial[0][1][r]) +
                       (smem.partial[0][2][r] + smem.partial[0][3][r]);
      const float uv = (smem.partial[1][0][r] + smem.partial[1][1][r]) +
                       (smem.partial[1][2][r] + smem.partial[1][3][r]);
      mid[(size_t)r * ldm + o] = Silu(gv) * uv;
    }
  }
}

// 1-wave-per-row BF16 Gate + Up + SwiGLU for wide O >= 1024 at R=5..8 (DFlash2 MLP O=6144, I=2048).
// Launches O/8 = 768 blocks (8x fewer LDS x-loads and 1 sync instead of 3 vs Bf16GateUpSwigluKernel<8>).
__global__ void __launch_bounds__(256) Bf16GateUpSwigluRow8Kernel(const uint16_t* __restrict__ Wg,
                                                                  const uint16_t* __restrict__ Wu, int O,
                                                                  const float* __restrict__ x, int ldx,
                                                                  float* __restrict__ mid, int ldm, int R) {
  static_assert(kHidden == 2048);
  __shared__ uint4 xs[8][256];
  for (int r = 0; r < R; ++r) xs[r][threadIdx.x] = Float8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  if (o >= O) return;
  const uint16_t* wg_row = Wg + (size_t)o * kHidden + lane * 8;
  const uint16_t* wu_row = Wu + (size_t)o * kHidden + lane * 8;

  float acc_g[8], acc_u[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) acc_g[r] = 0.f, acc_u[r] = 0.f;

  // Stream gate then up with 4-deep LoadNT ring (keeps VGPRs low -> zero spills, full wave occupancy).
  {
    const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(wg_row));
    const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(wg_row + 256));
    const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(wg_row + 512));
    const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(wg_row + 768));
    const uint4 r4 = LoadNT(reinterpret_cast<const uint4*>(wg_row + 1024));
    Bf16AccumStep<8, true, 256>(r0, xs, 0, lane, R, acc_g);
    const uint4 r5 = LoadNT(reinterpret_cast<const uint4*>(wg_row + 1280));
    Bf16AccumStep<8, true, 256>(r1, xs, 256, lane, R, acc_g);
    const uint4 r6 = LoadNT(reinterpret_cast<const uint4*>(wg_row + 1536));
    Bf16AccumStep<8, true, 256>(r2, xs, 512, lane, R, acc_g);
    const uint4 r7 = LoadNT(reinterpret_cast<const uint4*>(wg_row + 1792));
    Bf16AccumStep<8, true, 256>(r3, xs, 768, lane, R, acc_g);
    Bf16AccumStep<8, true, 256>(r4, xs, 1024, lane, R, acc_g);
    Bf16AccumStep<8, true, 256>(r5, xs, 1280, lane, R, acc_g);
    Bf16AccumStep<8, true, 256>(r6, xs, 1536, lane, R, acc_g);
    Bf16AccumStep<8, true, 256>(r7, xs, 1792, lane, R, acc_g);
  }
  {
    const uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(wu_row));
    const uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(wu_row + 256));
    const uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(wu_row + 512));
    const uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(wu_row + 768));
    const uint4 r4 = LoadNT(reinterpret_cast<const uint4*>(wu_row + 1024));
    Bf16AccumStep<8, true, 256>(r0, xs, 0, lane, R, acc_u);
    const uint4 r5 = LoadNT(reinterpret_cast<const uint4*>(wu_row + 1280));
    Bf16AccumStep<8, true, 256>(r1, xs, 256, lane, R, acc_u);
    const uint4 r6 = LoadNT(reinterpret_cast<const uint4*>(wu_row + 1536));
    Bf16AccumStep<8, true, 256>(r2, xs, 512, lane, R, acc_u);
    const uint4 r7 = LoadNT(reinterpret_cast<const uint4*>(wu_row + 1792));
    Bf16AccumStep<8, true, 256>(r3, xs, 768, lane, R, acc_u);
    Bf16AccumStep<8, true, 256>(r4, xs, 1024, lane, R, acc_u);
    Bf16AccumStep<8, true, 256>(r5, xs, 1280, lane, R, acc_u);
    Bf16AccumStep<8, true, 256>(r6, xs, 1536, lane, R, acc_u);
    Bf16AccumStep<8, true, 256>(r7, xs, 1792, lane, R, acc_u);
  }

#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if (r >= R) break;
    const float gv = WaveSum(acc_g[r]);
    const float uv = WaveSum(acc_u[r]);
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

// High-intensity BF16 prefill WMMA GEMM: BM=64, BN=128, BK=32, 8 waves (256 threads).
// 2 M-waves (32 rows = 2 M-tiles) x 4 N-waves (32 cols = 2 N-tiles) = 4 WMMA tiles/wave (8 WMMAs per BK=32).
// M-major grid (blockIdx.x = M, blockIdx.y = N) keeps each 128-col W strip hot in L2 across all M-blocks.
// Uses cached W loads (no LoadNT), register-prefetched next-K loads, 15.36 KB LDS, ~107-123 VGPRs (high occupancy).
template <bool HALF_X, bool RESIDUAL>
__global__ void __launch_bounds__(256) Bf16PrefillGemm128Kernel(const uint16_t* __restrict__ W, int O, int I,
                                                                const void* __restrict__ x_ptr, int ldx,
                                                                float* __restrict__ y, int ldy,
                                                                const float* __restrict__ post, int R) {
  constexpr int BM = 64, BN = 128, BK = 32, PAD = 8;
  __shared__ uint16_t As[BM][BK + PAD];
  __shared__ uint16_t Bs[BN][BK + PAD];

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int wm = wave >> 2;  // 0..1 (32 rows = 2 M-tiles)
  const int wn = wave & 3;   // 0..3 (32 cols = 2 N-tiles)
  // Supertile along M (groups of 8 M-blocks = 512 rows, <= 4 MB A) so consecutive blocks share each
  // 128-col W strip in L2 while keeping A resident in the 32 MB MALL across all N-blocks.
  constexpr int kMGroup = 8;
  const int mb = gridDim.x, nb = gridDim.y;
  const int linear = blockIdx.y * mb + blockIdx.x;
  const int g = linear / (kMGroup * nb);
  const int g_mb = min(kMGroup, mb - g * kMGroup);
  const int rem = linear - g * kMGroup * nb;
  const int m0 = (g * kMGroup + (rem % g_mb)) * BM;
  const int n0 = (rem / g_mb) * BN;

  const int lr0 = t >> 2;       // 0..63
  const int lr1 = lr0 + 64;     // 64..127
  const int lc = (t & 3) * 8;   // 0, 8, 16, 24

  auto load_a8 = [&](int row, int k0) -> uint4 {
    if (m0 + row >= R) return uint4{0, 0, 0, 0};
    uint16_t tmp[8];
    if constexpr (HALF_X) {
      const __half* xr = static_cast<const __half*>(x_ptr) + (size_t)(m0 + row) * ldx + k0 + lc;
      const uint4 x4 = *reinterpret_cast<const uint4*>(xr);
      const __half* xh = reinterpret_cast<const __half*>(&x4);
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = F32ToBf16(__half2float(xh[i]));
    } else {
      const float* xr = static_cast<const float*>(x_ptr) + (size_t)(m0 + row) * ldx + k0 + lc;
      const float4 xa = *reinterpret_cast<const float4*>(xr);
      const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
      tmp[0] = F32ToBf16(xa.x);
      tmp[1] = F32ToBf16(xa.y);
      tmp[2] = F32ToBf16(xa.z);
      tmp[3] = F32ToBf16(xa.w);
      tmp[4] = F32ToBf16(xb.x);
      tmp[5] = F32ToBf16(xb.y);
      tmp[6] = F32ToBf16(xb.z);
      tmp[7] = F32ToBf16(xb.w);
    }
    uint4 out;
    __builtin_memcpy(&out, tmp, sizeof(out));
    return out;
  };
  auto load_b8 = [&](int row, int k0) -> uint4 {
    // Cached load: all M-blocks along blockIdx.x reuse this exact 128-col W strip from L2.
    if (n0 + row < O) return *reinterpret_cast<const uint4*>(W + (size_t)(n0 + row) * I + k0 + lc);
    return uint4{0, 0, 0, 0};
  };

  uint4 a_reg = load_a8(lr0, 0);
  uint4 b0_reg = load_b8(lr0, 0);
  uint4 b1_reg = load_b8(lr1, 0);
  *reinterpret_cast<uint4*>(&As[lr0][lc]) = a_reg;
  *reinterpret_cast<uint4*>(&Bs[lr0][lc]) = b0_reg;
  *reinterpret_cast<uint4*>(&Bs[lr1][lc]) = b1_reg;
  __syncthreads();

  F8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
  const int row_l = lane & 15;
  for (int k0 = 0; k0 < I; k0 += BK) {
    const bool has_next = (k0 + BK < I);
    if (has_next) {
      a_reg = load_a8(lr0, k0 + BK);
      b0_reg = load_b8(lr0, k0 + BK);
      b1_reg = load_b8(lr1, k0 + BK);
    }
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      const BF16x16 af0 = *reinterpret_cast<const BF16x16*>(&As[(wm * 2 + 0) * 16 + row_l][ks]);
      const BF16x16 af1 = *reinterpret_cast<const BF16x16*>(&As[(wm * 2 + 1) * 16 + row_l][ks]);
      const BF16x16 bf0 = *reinterpret_cast<const BF16x16*>(&Bs[(wn * 2 + 0) * 16 + row_l][ks]);
      c00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0, bf0, c00);
      c10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af1, bf0, c10);
      const BF16x16 bf1 = *reinterpret_cast<const BF16x16*>(&Bs[(wn * 2 + 1) * 16 + row_l][ks]);
      c01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0, bf1, c01);
      c11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af1, bf1, c11);
    }
    if (has_next) {
      __syncthreads();
      *reinterpret_cast<uint4*>(&As[lr0][lc]) = a_reg;
      *reinterpret_cast<uint4*>(&Bs[lr0][lc]) = b0_reg;
      *reinterpret_cast<uint4*>(&Bs[lr1][lc]) = b1_reg;
      __syncthreads();
    }
  }

  const int col0 = n0 + (wn * 2 + 0) * 16 + row_l;
  const int col1 = n0 + (wn * 2 + 1) * 16 + row_l;
  auto store_tile = [&](int mi, const F8& v0, const F8& v1) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = m0 + (wm * 2 + mi) * 16 + prefill::FragmentRow(z);
      if (r >= R) continue;
      if constexpr (RESIDUAL) {
        const float* pr = post + (size_t)r * kStreams;
        if (col0 < O) {
#pragma unroll
          for (int s = 0; s < kStreams; ++s) y[(size_t)r * ldy + s * kHidden + col0] += pr[s] * v0[z];
        }
        if (col1 < O) {
#pragma unroll
          for (int s = 0; s < kStreams; ++s) y[(size_t)r * ldy + s * kHidden + col1] += pr[s] * v1[z];
        }
      } else {
        if (col0 < O) y[(size_t)r * ldy + col0] = v0[z];
        if (col1 < O) y[(size_t)r * ldy + col1] = v1[z];
      }
    }
  };
  store_tile(0, c00, c01);
  store_tile(1, c10, c11);
}

// Host launcher for BF16 dense linear (100% coalesced GEMV for R <= 16, 64x64 / 64x128 WMMA for R > 16).
inline constexpr bool Bf16SquareShouldUseFp16R8(int O, int I, int R, bool half_x, bool residual,
                                                bool allow_square_fp16_r8) {
  return allow_square_fp16_r8 && !half_x && !residual && O == kHidden && I == kHidden && R == 8;
}

inline void LaunchBf16Linear(const uint16_t* W, int O, int I, const void* x_ptr, int ldx,
                             float* y, int ldy, const float* post, int R, bool half_x, bool residual,
                             hipStream_t stream = nullptr, bool allow_square_fp16_r8 = false,
                             bool exact_decode = false, bool bulk_prefill = false) {
  if (R <= 0) return;
  const ::crucible::Bf16LinearPath path = ::crucible::SelectBf16LinearPath(R, I, residual, exact_decode, bulk_prefill);
  if (path == ::crucible::Bf16LinearPath::kWmma128) {
    // M-major grid: blockIdx.x = M-tile, blockIdx.y = N-tile (keeps 128-col W strip hot in L2).
    const dim3 grid((R + 63) / 64, (O + 127) / 128);
    if (half_x) Bf16PrefillGemm128Kernel<true, false><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, nullptr, R);
    else Bf16PrefillGemm128Kernel<false, false><<<grid, 256, 0, stream>>>(W, O, I, x_ptr, ldx, y, ldy, nullptr, R);
    return;
  }
  if (path == ::crucible::Bf16LinearPath::kWmma64) {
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
  if (path == ::crucible::Bf16LinearPath::kGemvChunked16) {
    // Keep decode/verify R = 17..kPackedRows (and exact_decode callers) on bit-exact <=16-row GEMV passes.
    const size_t x_elem = half_x ? sizeof(__half) : sizeof(float);
    for (int r0 = 0; r0 < R; r0 += 16) {
      const int n = (R - r0 < 16) ? (R - r0) : 16;
      const void* xr = static_cast<const uint8_t*>(x_ptr) + (size_t)r0 * ldx * x_elem;
      float* yr = y + (size_t)r0 * ldy;
      const float* pr = post ? post + (size_t)r0 * kStreams : nullptr;
      LaunchBf16Linear(W, O, I, xr, ldx, yr, ldy, pr, n, half_x, residual, stream, allow_square_fp16_r8, true);
    }
    return;
  }
  if (half_x && I == kMixerOutWidth && O <= 4096) {
    if (R > 8) {
      const int blocks16 = (O + 7) / 8;
      const __half* xr = static_cast<const __half*>(x_ptr);
      if (residual) Bf16OprojChunked16Kernel<true><<<blocks16, 256, 0, stream>>>(W, O, xr, ldx, y, ldy, post, R);
      else Bf16OprojChunked16Kernel<false><<<blocks16, 256, 0, stream>>>(W, O, xr, ldx, y, ldy, nullptr, R);
      return;
    }
    for (int r0 = 0; r0 < R; r0 += 8) {
      const int n = (R - r0 < 8) ? (R - r0) : 8;
      const __half* xr = static_cast<const __half*>(x_ptr) + (size_t)r0 * ldx;
      float* yr = y + (size_t)r0 * ldy;
      const float* pr = post ? post + (size_t)r0 * kStreams : nullptr;
      if (n > 4) {
        const int sblocks = (O + 3) / 4;
        if (residual) Bf16OprojSplit2Chunked8Kernel<true><<<sblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, pr, n);
        else Bf16OprojSplit2Chunked8Kernel<false><<<sblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, nullptr, n);
      } else {
        const int qblocks = (O + 1) / 2;
        auto go_q = [&]<int RM>() {
          if (residual) Bf16OprojSplit4Kernel<RM, true><<<qblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, pr, n);
          else Bf16OprojSplit4Kernel<RM, false><<<qblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, nullptr, n);
        };
        if (n == 1) go_q.template operator()<1>();
        else if (n == 2) go_q.template operator()<2>();
        else if (n == 3) go_q.template operator()<3>();
        else go_q.template operator()<4>();
      }
    }
    return;
  }
  // Square O=2048, I=2048 (mtp.fc_embedding / mtp.fc_hidden / DFlash2 q_proj, o_proj): Split-4 -> 1,024 blocks.
  // Default: chunk by 4 rows with float LDS staging (Bf16SquareSplit4Kernel<1..4>) so plain float inputs such as
  // MtpPrepKernel's RMSNorm output mN_ stay bitwise row-invariant across R=1..16 (MtpSpans rows=1..4).
  // Opt-in (allow_square_fp16_r8): fixed R=8 callers (DFlash2 q_proj / o_proj) keep the single-pass v0.42.9 kernel.
  if (!half_x && !residual && O == kHidden && I == kHidden && R <= 16) {
    const int qblocks = (O + 1) / 2;
    if (Bf16SquareShouldUseFp16R8(O, I, R, half_x, residual, allow_square_fp16_r8)) {
      Bf16SquareSplit4R8Kernel<<<qblocks, 256, 0, stream>>>(W, O, static_cast<const float*>(x_ptr), ldx, y, ldy, 8);
      return;
    }
    for (int r0 = 0; r0 < R; r0 += 4) {
      const int n = (R - r0 < 4) ? (R - r0) : 4;
      const float* xr = static_cast<const float*>(x_ptr) + (size_t)r0 * ldx;
      float* yr = y + (size_t)r0 * ldy;
      if (n == 1) Bf16SquareSplit4Kernel<1><<<qblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, n);
      else if (n == 2) Bf16SquareSplit4Kernel<2><<<qblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, n);
      else if (n == 3) Bf16SquareSplit4Kernel<3><<<qblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, n);
      else Bf16SquareSplit4Kernel<4><<<qblocks, 256, 0, stream>>>(W, O, xr, ldx, yr, ldy, n);
    }
    return;
  }
  const int blocks = (O + 7) / 8;
  // lm_head reads RoundH-quantized x_ from HC mixer: use exact __half LDS staging (1x DRAM pass for R=1..16).
  if (!half_x && !residual && O == kVocab && I == kHidden) {
    const float* xr = static_cast<const float*>(x_ptr);
    if (R > 8) Bf16HeadChunked16Kernel<<<blocks, 256, 0, stream>>>(W, O, xr, ldx, y, ldy, R);
    else if (R == 1) Bf16HeadGemvKernel<1><<<blocks, 256, 0, stream>>>(W, O, xr, ldx, y, ldy, R);
    else if (R == 2) Bf16HeadGemvKernel<2><<<blocks, 256, 0, stream>>>(W, O, xr, ldx, y, ldy, R);
    else if (R == 3) Bf16HeadGemvKernel<3><<<blocks, 256, 0, stream>>>(W, O, xr, ldx, y, ldy, R);
    else if (R == 4) Bf16HeadGemvKernel<4><<<blocks, 256, 0, stream>>>(W, O, xr, ldx, y, ldy, R);
    else Bf16HeadGemvKernel<8><<<blocks, 256, 0, stream>>>(W, O, xr, ldx, y, ldy, R);
    return;
  }
  if (!half_x && (I % 512) == 0 && R > 8) {
    const float* xr = static_cast<const float*>(x_ptr);
    if (residual) Bf16GemvChunked16Kernel<true><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, y, ldy, post, R);
    else Bf16GemvChunked16Kernel<false><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, y, ldy, nullptr, R);
    return;
  }
  if (!half_x && (I % 1024) == 0 && R > 4) {
    for (int r0 = 0; r0 < R; r0 += 8) {
      const int n = (R - r0 < 8) ? (R - r0) : 8;
      const float* xr = static_cast<const float*>(x_ptr) + (size_t)r0 * ldx;
      float* yr = y + (size_t)r0 * ldy;
      const float* pr = post ? post + (size_t)r0 * kStreams : nullptr;
      if (n > 4) {
        if (residual) Bf16GemvChunked8Kernel<true><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, pr, n);
        else Bf16GemvChunked8Kernel<false><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, nullptr, n);
      } else {
        auto go_f = [&]<int RM>() {
          if (residual) Bf16GemvKernel<RM, false, true><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, pr, n);
          else Bf16GemvKernel<RM, false, false><<<blocks, 256, 0, stream>>>(W, O, I, xr, ldx, yr, ldy, nullptr, n);
        };
        if (n == 1) go_f.template operator()<1>();
        else if (n == 2) go_f.template operator()<2>();
        else if (n == 3) go_f.template operator()<3>();
        else go_f.template operator()<4>();
      }
    }
    return;
  }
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

// Host launcher for 2-output fused BF16 decode projection (GDN qkv + z, or shared sg + su).
// Chunks R > 16 into <=16-row GEMV passes so packed verify R = 17..32 stays bit-exact.
inline void LaunchBf16FusedProj2(const uint16_t* W0, int O0, float* y0,
                                 const uint16_t* W1, int O1, float* y1,
                                 const float* x, int ldx, int R, hipStream_t stream = nullptr) {
  if (R <= 0) return;
  if (R > ::crucible::kPackedRows) {
    LaunchBf16Linear(W0, O0, kHidden, x, ldx, y0, O0, nullptr, R, false, false, stream);
    LaunchBf16Linear(W1, O1, kHidden, x, ldx, y1, O1, nullptr, R, false, false, stream);
    return;
  }
  if (R > 16) {
    for (int r0 = 0; r0 < R; r0 += 16) {
      const int n = (R - r0 < 16) ? (R - r0) : 16;
      LaunchBf16FusedProj2(W0, O0, y0 + (size_t)r0 * O0, W1, O1, y1 + (size_t)r0 * O1,
                           x + (size_t)r0 * ldx, ldx, n, stream);
    }
    return;
  }
  const int total_o = O0 + O1;
  const int blocks = (total_o + 7) / 8;
  Bf16ProjSpec<2> spec{{W0, W1}, {y0, y1}, {O0, O1}, {O0, total_o}};
  if (R > 8) {
    Bf16FusedProjChunked16Kernel<2><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
    return;
  }
  if (R > 4) Bf16FusedProjKernel<8, 2><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
  else if (R == 1) Bf16FusedProjKernel<1, 2><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
  else if (R == 2) Bf16FusedProjKernel<2, 2><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
  else if (R == 3) Bf16FusedProjKernel<3, 2><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
  else Bf16FusedProjKernel<4, 2><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
}

// Host launcher for 2-output fused BF16 decode projection with exact 4-quarter sum order (shared sg + su, R > 8).
// Chunks R > 16 into <=16-row passes so packed verify R = 17..32 stays bit-exact without aborting.
inline void LaunchBf16FusedProj2Split4(const uint16_t* W0, int O0, float* y0,
                                       const uint16_t* W1, int O1, float* y1,
                                       const float* x, int ldx, int R, hipStream_t stream = nullptr) {
  if (R <= 0) return;
  const int total_o = O0 + O1;
  const int blocks = (total_o + 7) / 8;
  for (int r0 = 0; r0 < R; r0 += 16) {
    const int n = (R - r0 < 16) ? (R - r0) : 16;
    Bf16ProjSpec<2> spec{{W0, W1}, {y0 + (size_t)r0 * O0, y1 + (size_t)r0 * O1}, {O0, O1}, {O0, total_o}};
    Bf16FusedProj2Split4Chunked16Kernel<<<blocks, 256, 0, stream>>>(spec, x + (size_t)r0 * ldx, ldx, n);
  }
}

// Host launcher for 4-output fused BF16 decode projection (QSA q + k + v + idx).
// Chunks R > 16 into <=16-row GEMV passes so packed verify R = 17..32 stays bit-exact.
inline void LaunchBf16FusedProj4(const uint16_t* W0, int O0, float* y0,
                                 const uint16_t* W1, int O1, float* y1,
                                 const uint16_t* W2, int O2, float* y2,
                                 const uint16_t* W3, int O3, float* y3,
                                 const float* x, int ldx, int R, hipStream_t stream = nullptr) {
  if (R <= 0) return;
  if (R > ::crucible::kPackedRows) {
    LaunchBf16Linear(W0, O0, kHidden, x, ldx, y0, O0, nullptr, R, false, false, stream);
    LaunchBf16Linear(W1, O1, kHidden, x, ldx, y1, O1, nullptr, R, false, false, stream);
    LaunchBf16Linear(W2, O2, kHidden, x, ldx, y2, O2, nullptr, R, false, false, stream);
    LaunchBf16Linear(W3, O3, kHidden, x, ldx, y3, O3, nullptr, R, false, false, stream);
    return;
  }
  if (R > 16) {
    for (int r0 = 0; r0 < R; r0 += 16) {
      const int n = (R - r0 < 16) ? (R - r0) : 16;
      LaunchBf16FusedProj4(W0, O0, y0 + (size_t)r0 * O0, W1, O1, y1 + (size_t)r0 * O1,
                           W2, O2, y2 + (size_t)r0 * O2, W3, O3, y3 + (size_t)r0 * O3,
                           x + (size_t)r0 * ldx, ldx, n, stream);
    }
    return;
  }
  const int c0 = O0, c1 = c0 + O1, c2 = c1 + O2, total_o = c2 + O3;
  const int blocks = (total_o + 7) / 8;
  Bf16ProjSpec<4> spec{{W0, W1, W2, W3}, {y0, y1, y2, y3}, {O0, O1, O2, O3}, {c0, c1, c2, total_o}};
  if (R > 8) {
    Bf16FusedProjChunked16Kernel<4><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
    return;
  }
  if (R > 4) Bf16FusedProjKernel<8, 4><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
  else if (R == 1) Bf16FusedProjKernel<1, 4><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
  else if (R == 2) Bf16FusedProjKernel<2, 4><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
  else if (R == 3) Bf16FusedProjKernel<3, 4><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
  else Bf16FusedProjKernel<4, 4><<<blocks, 256, 0, stream>>>(spec, x, ldx, R);
}

// Host launcher for fused BF16 shared-expert Gate + Up + SwiGLU (512 blocks = 1 row/block).
inline void LaunchBf16GateUpSwiglu(const uint16_t* Wg, const uint16_t* Wu, int O,
                                   const float* x, int ldx, float* mid, int ldm, int R,
                                   hipStream_t stream = nullptr) {
  if (R <= 0) return;
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = (R - r0 < 8) ? (R - r0) : 8;
    const float* xr = x + (size_t)r0 * ldx;
    float* mr = mid + (size_t)r0 * ldm;
    if (n > 4) {
      if (O >= 1024) Bf16GateUpSwigluRow8Kernel<<<(O + 7) / 8, 256, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
      else Bf16GateUpSwigluKernel<8><<<O, 256, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
    }
    else if (n == 1) Bf16GateUpSwigluKernel<1><<<O, 256, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
    else if (n == 2) Bf16GateUpSwigluKernel<2><<<O, 256, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
    else if (n == 3) Bf16GateUpSwigluKernel<3><<<O, 256, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
    else Bf16GateUpSwigluKernel<4><<<O, 256, 0, stream>>>(Wg, Wu, O, xr, ldx, mr, ldm, n);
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

// Groups sel[R * top_k] by unique expert on 1 block of kExperts=256 threads via warp-parallel scan.
__global__ void __launch_bounds__(kExperts) Fp8MoeUniqueDynKernel(const int* __restrict__ sel, int R, int top_k,
                                                                  int* __restrict__ u_exp,
                                                                  int* __restrict__ u_off,
                                                                  int* __restrict__ u_rows,
                                                                  int* __restrict__ slot_map,
                                                                  int* __restrict__ num_unique) {
  static_assert(kExperts == 256);
  __shared__ int s_sel[kPackedRows * kMaxRuntimeMoeTopK];
  __shared__ int w_cnt[8];
  __shared__ int w_uni[8];
  const int e = threadIdx.x;
  const int total = R * top_k;
  if (R < 1 || R > kPackedRows || top_k < 1 || top_k > kMaxRuntimeMoeTopK) __builtin_trap();
  for (int i = e; i < total; i += kExperts) s_sel[i] = sel[i];
  __syncthreads();
  int my_cnt = 0;
  for (int i = 0; i < total; ++i) my_cnt += (s_sel[i] == e);
  const int my_uni = (my_cnt > 0) ? 1 : 0;
  const int wave = e >> 5;
  const int lane = e & 31;
  int c_inc = my_cnt;
  int u_inc = my_uni;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nc = __shfl_up(c_inc, d, 32);
    const int nu = __shfl_up(u_inc, d, 32);
    if (lane >= d) {
      c_inc += nc;
      u_inc += nu;
    }
  }
  if (lane == 31) {
    w_cnt[wave] = c_inc;
    w_uni[wave] = u_inc;
  }
  __syncthreads();
  if (e == 0) {
    int cs = 0, us = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int tc = w_cnt[w], tu = w_uni[w];
      w_cnt[w] = cs;
      w_uni[w] = us;
      cs += tc;
      us += tu;
    }
  }
  __syncthreads();
  const int off = w_cnt[wave] + (c_inc - my_cnt);
  const int uid = w_uni[wave] + (u_inc - my_uni);
  if (my_cnt > 0) {
    u_exp[uid] = e;
    u_off[uid] = off;
  }
  if (e == kExperts - 1) {
    u_off[uid + my_uni] = off + my_cnt;
    num_unique[0] = uid + my_uni;
  }
  if (my_cnt > 0) {
    int pos = off;
    for (int i = 0; i < total; ++i) {
      if (s_sel[i] == e) {
        u_rows[pos] = i / top_k;
        slot_map[i] = pos;
        ++pos;
      }
    }
  }
}

// Groups sel[R * kTopK] by unique expert on 1 block of kExperts=256 threads via warp-parallel scan.
__global__ void __launch_bounds__(kExperts) Fp8MoeUniqueKernel(const int* __restrict__ sel, int R,
                                                               int* __restrict__ u_exp,
                                                               int* __restrict__ u_off,
                                                               int* __restrict__ u_rows,
                                                               int* __restrict__ slot_map,
                                                               int* __restrict__ num_unique) {
  static_assert(kExperts == 256);
  __shared__ int s_sel[kPackedRows * kTopK];
  __shared__ int w_cnt[8];
  __shared__ int w_uni[8];
  const int e = threadIdx.x;
  const int total = R * kTopK;
  for (int i = e; i < total; i += kExperts) s_sel[i] = sel[i];
  __syncthreads();
  int my_cnt = 0;
  for (int i = 0; i < total; ++i) my_cnt += (s_sel[i] == e);
  const int my_uni = (my_cnt > 0) ? 1 : 0;
  const int wave = e >> 5;
  const int lane = e & 31;
  int c_inc = my_cnt;
  int u_inc = my_uni;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nc = __shfl_up(c_inc, d, 32);
    const int nu = __shfl_up(u_inc, d, 32);
    if (lane >= d) {
      c_inc += nc;
      u_inc += nu;
    }
  }
  if (lane == 31) {
    w_cnt[wave] = c_inc;
    w_uni[wave] = u_inc;
  }
  __syncthreads();
  if (e == 0) {
    int cs = 0, us = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int tc = w_cnt[w], tu = w_uni[w];
      w_cnt[w] = cs;
      w_uni[w] = us;
      cs += tc;
      us += tu;
    }
  }
  __syncthreads();
  const int off = w_cnt[wave] + (c_inc - my_cnt);
  const int uid = w_uni[wave] + (u_inc - my_uni);
  if (my_cnt > 0) {
    u_exp[uid] = e;
    u_off[uid] = off;
  }
  if (e == kExperts - 1) {
    u_off[uid + my_uni] = off + my_cnt;
    num_unique[0] = uid + my_uni;
  }
  if (my_cnt > 0) {
    int pos = off;
    for (int i = 0; i < total; ++i) {
      if (s_sel[i] == e) {
        u_rows[pos] = i / kTopK;
        slot_map[i] = pos;
        ++pos;
      }
    }
  }
}

// Fused MoeRoute + Fp8MoeUnique (1 block of kExperts=256 threads): computes exact top-k route,
// softmax weights, shared sigmoid gate, and unique-expert grouping via warp-parallel prefix sum.
__global__ void __launch_bounds__(kExperts) Fp8MoeRouteAndUniqueKernel(const float* __restrict__ logits, int R,
                                                                       int* __restrict__ sel,
                                                                       float* __restrict__ wts,
                                                                       int* __restrict__ u_exp,
                                                                       int* __restrict__ u_off,
                                                                       int* __restrict__ u_rows,
                                                                       int* __restrict__ slot_map,
                                                                       int* __restrict__ num_unique) {
  static_assert(kExperts == 256);
  __shared__ float lv[kExperts];
  __shared__ float sl[kTopK];
  __shared__ int s_sel[kMaxRows * kTopK];
  __shared__ int w_cnt[8];
  __shared__ int w_uni[8];

  const int e = threadIdx.x;
  int my_cnt = 0;
  for (int r = 0; r < R; ++r) {
    const float* lg = logits + (size_t)r * (kExperts + 1);
    const float v = lg[e];
    lv[e] = v;
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < kExperts; ++i) {
      const float o = lv[i];
      rank += (o > v) || (o == v && i < e);
    }
    if (rank < kTopK) {
      s_sel[r * kTopK + rank] = e;
      sel[r * kTopK + rank] = e;
      sl[rank] = v;
      ++my_cnt;
    }
    __syncthreads();
    if (e < kTopK) {
      float sum = 0.f;
      for (int k = 0; k < kTopK; ++k) sum += __expf(sl[k] - sl[0]);
      wts[r * kSlots + e] = __expf(sl[e] - sl[0]) / sum;
    }
    if (e == 0) wts[r * kSlots + kTopK] = Sigmoid(lg[kExperts]);
    if (r + 1 < R) __syncthreads();
  }

  // 2-step warp-parallel exclusive prefix sum on my_cnt and my_uni (zero 256-step serial loop).
  const int my_uni = (my_cnt > 0) ? 1 : 0;
  const int wave = e >> 5;
  const int lane = e & 31;
  int c_inc = my_cnt;
  int u_inc = my_uni;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nc = __shfl_up(c_inc, d, 32);
    const int nu = __shfl_up(u_inc, d, 32);
    if (lane >= d) {
      c_inc += nc;
      u_inc += nu;
    }
  }
  if (lane == 31) {
    w_cnt[wave] = c_inc;
    w_uni[wave] = u_inc;
  }
  __syncthreads();
  if (e == 0) {
    int cs = 0, us = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int tc = w_cnt[w], tu = w_uni[w];
      w_cnt[w] = cs;
      w_uni[w] = us;
      cs += tc;
      us += tu;
    }
  }
  __syncthreads();
  const int off = w_cnt[wave] + (c_inc - my_cnt);
  const int uid = w_uni[wave] + (u_inc - my_uni);
  if (my_cnt > 0) {
    u_exp[uid] = e;
    u_off[uid] = off;
  }
  if (e == kExperts - 1) {
    u_off[uid + my_uni] = off + my_cnt;
    num_unique[0] = uid + my_uni;
  }
  if (my_cnt > 0) {
    const int total = R * kTopK;
    int pos = off;
    for (int i = 0; i < total; ++i) {
      if (s_sel[i] == e) {
        u_rows[pos] = i / kTopK;
        slot_map[i] = pos;
        ++pos;
      }
    }
  }
}

// Fused MoeRouteDyn + Fp8MoeUniqueDyn (1 block of kExperts=256 threads): exact dynamic top_k
// + Eq. 4 alpha_norm routing and unique-expert grouping via warp-parallel prefix sum.
__global__ void __launch_bounds__(kExperts) Fp8MoeRouteAndUniqueDynKernel(
    const float* __restrict__ logits, int R, int top_k, int alpha_norm, int* __restrict__ sel,
    float* __restrict__ wts, int* __restrict__ u_exp, int* __restrict__ u_off, int* __restrict__ u_rows,
    int* __restrict__ slot_map, int* __restrict__ num_unique) {
  static_assert(kExperts == 256);
  __shared__ float lv[kExperts];
  __shared__ float sl[kMaxRuntimeMoeTopK];
  __shared__ int s_sel[kMaxRows * kMaxRuntimeMoeTopK];
  __shared__ int w_cnt[8];
  __shared__ int w_uni[8];

  const int denom_k = alpha_norm ? kTopK : top_k;
  const int need_k = top_k > denom_k ? top_k : denom_k;
  if (R < 1 || R > kMaxRows || top_k < 1 || need_k > kMaxRuntimeMoeTopK || need_k > kExperts) __builtin_trap();

  const int e = threadIdx.x;
  const int slots = top_k + 1;
  int my_cnt = 0;
  for (int r = 0; r < R; ++r) {
    const float* lg = logits + (size_t)r * (kExperts + 1);
    const float v = lg[e];
    if (e < need_k) sl[e] = 0.f;
    if (e < top_k) {
      s_sel[r * top_k + e] = 0;
      sel[(size_t)r * top_k + e] = 0;
    }
    lv[e] = v;
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < kExperts; ++i) {
      const float o = lv[i];
      rank += (o > v) || (o == v && i < e);
    }
    if (rank < need_k) {
      sl[rank] = v;
      if (rank < top_k) {
        s_sel[r * top_k + rank] = e;
        sel[(size_t)r * top_k + rank] = e;
        ++my_cnt;
      }
    }
    __syncthreads();
    if (e < top_k) {
      float sum = 0.f;
      for (int k = 0; k < denom_k; ++k) sum += __expf(sl[k] - sl[0]);
      wts[(size_t)r * slots + e] = __expf(sl[e] - sl[0]) / sum;
    }
    if (e == 0) wts[(size_t)r * slots + top_k] = Sigmoid(lg[kExperts]);
    if (r + 1 < R) __syncthreads();
  }

  const int my_uni = (my_cnt > 0) ? 1 : 0;
  const int wave = e >> 5;
  const int lane = e & 31;
  int c_inc = my_cnt;
  int u_inc = my_uni;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nc = __shfl_up(c_inc, d, 32);
    const int nu = __shfl_up(u_inc, d, 32);
    if (lane >= d) {
      c_inc += nc;
      u_inc += nu;
    }
  }
  if (lane == 31) {
    w_cnt[wave] = c_inc;
    w_uni[wave] = u_inc;
  }
  __syncthreads();
  if (e == 0) {
    int cs = 0, us = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int tc = w_cnt[w], tu = w_uni[w];
      w_cnt[w] = cs;
      w_uni[w] = us;
      cs += tc;
      us += tu;
    }
  }
  __syncthreads();
  const int off = w_cnt[wave] + (c_inc - my_cnt);
  const int uid = w_uni[wave] + (u_inc - my_uni);
  if (my_cnt > 0) {
    u_exp[uid] = e;
    u_off[uid] = off;
  }
  if (e == kExperts - 1) {
    u_off[uid + my_uni] = off + my_cnt;
    num_unique[0] = uid + my_uni;
  }
  if (my_cnt > 0) {
    const int total = R * top_k;
    int pos = off;
    for (int i = 0; i < total; ++i) {
      if (s_sel[i] == e) {
        u_rows[pos] = i / top_k;
        slot_map[i] = pos;
        ++pos;
      }
    }
  }
}

// Decode 16 packed FP8 bytes ONCE via 1 KB LDS LUT and give the unscaled dot of each of the nm <= M_MAX rows (the
// block scale goes into WaveSumScaled, as in the cnt == 1 path of Fp8MoeDecodeDownKernel).
template <int M_MAX, int X_STRIDE>
__device__ __forceinline__ void Fp8Dot16Lut(const uint4 w4, const float xs[M_MAX][X_STRIDE], int x_base,
                                            const float* __restrict__ lut, int nm, float (&dot)[M_MAX]) {
  const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
  float sub[M_MAX];
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) sub[m] = 0.f;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint32_t u = wu[g];
    const float w0 = lut[u & 0xffu];
    const float w1 = lut[(u >> 8) & 0xffu];
    const float w2 = lut[(u >> 16) & 0xffu];
    const float w3 = lut[u >> 24];
    const int xoff = x_base + g * 4;
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m >= nm) break;
      const float4 xv = *reinterpret_cast<const float4*>(xs[m] + xoff);
      sub[m] = fmaf(w0, xv.x, sub[m]);
      sub[m] = fmaf(w1, xv.y, sub[m]);
      sub[m] = fmaf(w2, xv.z, sub[m]);
      sub[m] = fmaf(w3, xv.w, sub[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) {
    if (m >= nm) break;
    dot[m] = sub[m];
  }
}

// WaveSum(a * s) with the first add fused: v = fmaf(a, s, p), where p is the rounded product a * s of lane ^ 1.
// v0.42.7 compiled WaveSum(ad * sd) of the cnt == 1 path of Fp8MoeDecodeDownKernel to this form (v_mul_f32,
// ds_bpermute_b32, v_fmac_f32). Both paths of that kernel use it, so a row keeps its bits when a peer row of the pass
// shares its expert, and R = 1 keeps the v0.42.7 bits (tests/qwen4_batch_rows_test.hip).
__device__ __forceinline__ float WaveSumScaled(float a, float s) {
  float v = fmaf(s, a, __shfl_xor(__fmul_rn(a, s), 1));
#pragma unroll
  for (int m = 2; m < 32; m <<= 1) v += __shfl_xor(v, m);
  return v;
}

// Decode 4 FP8 bytes at a time via 1 KB LDS LUT and accumulate across all nm <= M_MAX rows
// using bank-conflict-free exact __half LDS (4 VGPRs for weights instead of 16 -> stays <= 128 VGPRs!).
template <int M_MAX>
__device__ __forceinline__ void Fp8Accum16LutHalf(const uint4 w4, float scale, const uint4 xs_lo[M_MAX][128],
                                                  const uint4 xs_hi[M_MAX][128], int idx32,
                                                  const float* __restrict__ lut, int nm, float (&acc)[M_MAX]) {
  const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
  float sub[M_MAX];
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) sub[m] = 0.f;
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const uint32_t u = wu[g];
    const float w0 = lut[u & 0xffu];
    const float w1 = lut[(u >> 8) & 0xffu];
    const float w2 = lut[(u >> 16) & 0xffu];
    const float w3 = lut[u >> 24];
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m >= nm) break;
      const uint4 a4 = xs_lo[m][idx32];
      const __half* ah = reinterpret_cast<const __half*>(&a4) + g * 4;
      sub[m] = fmaf(w0, __half2float(ah[0]), sub[m]);
      sub[m] = fmaf(w1, __half2float(ah[1]), sub[m]);
      sub[m] = fmaf(w2, __half2float(ah[2]), sub[m]);
      sub[m] = fmaf(w3, __half2float(ah[3]), sub[m]);
    }
  }
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const uint32_t u = wu[2 + g];
    const float w0 = lut[u & 0xffu];
    const float w1 = lut[(u >> 8) & 0xffu];
    const float w2 = lut[(u >> 16) & 0xffu];
    const float w3 = lut[u >> 24];
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m >= nm) break;
      const uint4 b4 = xs_hi[m][idx32];
      const __half* bh = reinterpret_cast<const __half*>(&b4) + g * 4;
      sub[m] = fmaf(w0, __half2float(bh[0]), sub[m]);
      sub[m] = fmaf(w1, __half2float(bh[1]), sub[m]);
      sub[m] = fmaf(w2, __half2float(bh[2]), sub[m]);
      sub[m] = fmaf(w3, __half2float(bh[3]), sub[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) {
    if (m >= nm) break;
    acc[m] = fmaf(sub[m], scale, acc[m]);
  }
}

// Decode routed MoE Gate + Up + SiLU (Split-2: 128 x max_u = 1024 blocks, exact __half LDS).
// R=1: 5 KB LDS (4 blocks/CU); R>1: M_MAX=4, 17 KB LDS (3 blocks/CU), ZERO K-chunks, ALL 4 LoadNTs upfront!
template <int M_MAX>
__global__ void __launch_bounds__(256) Fp8MoeDecodeGateUpKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                                const int* __restrict__ u_exp,
                                                                const int* __restrict__ u_off,
                                                                const int* __restrict__ u_rows,
                                                                const int* __restrict__ num_unique,
                                                                const float* __restrict__ x,
                                                                float* __restrict__ mid) {
  static_assert(kHidden == 2048);
  const int u = blockIdx.y;
  if (u >= num_unique[0]) return;
  __shared__ float e4m3_lut[256];
  __shared__ union {
    struct {
      uint4 lo[M_MAX][128];
      uint4 hi[M_MAX][128];
    } xs;
    float partial[4][2][2][M_MAX];
  } smem;
  e4m3_lut[threadIdx.x] = E4m3FnFiniteToF32(static_cast<uint8_t>(threadIdx.x));

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >> 1;  // 0..3
  const int half_id = wave & 1;      // 0..1
  const int o = blockIdx.x * 4 + row_in_blk;
  const bool active = (o < kMoeInter);

  const int e = u_exp[u];
  const int s0 = u_off[u], s1 = u_off[u + 1];
  const int cnt = s1 - s0;
  const Fp8ExpertPtrs ep = experts[e];
  constexpr int kBlocks = Fp8Grid(kHidden);
  const int sb = active ? (o / kFp8Block) : 0;
  const uint8_t* wg = active ? (ep.w[0] + (size_t)o * kHidden + lane * 16) : nullptr;
  const uint8_t* wu = active ? (ep.w[1] + (size_t)o * kHidden + lane * 16) : nullptr;
  const float* sg_row = ep.scale[0] + (size_t)sb * kBlocks;
  const float* su_row = ep.scale[1] + (size_t)sb * kBlocks;
  const int kb0 = lane >> 3;
  const int k_base = half_id * 1024;
  const int kb_base = half_id * 8 + kb0;
  const int idx0 = half_id * 64 + lane;
  const int idx1 = idx0 + 32;

  for (int m0 = 0; m0 < cnt; m0 += M_MAX) {
    const int nm = (cnt - m0 < M_MAX) ? (cnt - m0) : M_MAX;
    // Issue ALL 4 LoadNT(uint4)s BEFORE copying xs into LDS so DRAM latency overlaps LDS staging!
    uint4 g0 = {}, u0 = {}, g1 = {}, u1 = {};
    float sg0 = 0.f, su0 = 0.f, sg1 = 0.f, su1 = 0.f;
    if (active) {
      g0 = LoadNT(reinterpret_cast<const uint4*>(wg + k_base));
      u0 = LoadNT(reinterpret_cast<const uint4*>(wu + k_base));
      g1 = LoadNT(reinterpret_cast<const uint4*>(wg + k_base + 512));
      u1 = LoadNT(reinterpret_cast<const uint4*>(wu + k_base + 512));
      sg0 = sg_row[kb_base];
      su0 = su_row[kb_base];
      sg1 = sg_row[kb_base + 4];
      su1 = su_row[kb_base + 4];
    }
    for (int m = 0; m < nm; ++m) {
      const int r = u_rows[s0 + m0 + m];
      const uint4 h4 = Float8ToHalfU4(x + (size_t)r * kHidden + threadIdx.x * 8);
      if ((threadIdx.x & 1) == 0) smem.xs.lo[m][threadIdx.x >> 1] = h4;
      else smem.xs.hi[m][threadIdx.x >> 1] = h4;
    }
    __syncthreads();

    float ag[M_MAX], au[M_MAX];
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      ag[m] = 0.f;
      au[m] = 0.f;
    }
    if (active) {
      Fp8Accum16LutHalf<M_MAX>(g0, sg0, smem.xs.lo, smem.xs.hi, idx0, e4m3_lut, nm, ag);
      Fp8Accum16LutHalf<M_MAX>(u0, su0, smem.xs.lo, smem.xs.hi, idx0, e4m3_lut, nm, au);
      Fp8Accum16LutHalf<M_MAX>(g1, sg1, smem.xs.lo, smem.xs.hi, idx1, e4m3_lut, nm, ag);
      Fp8Accum16LutHalf<M_MAX>(u1, su1, smem.xs.lo, smem.xs.hi, idx1, e4m3_lut, nm, au);
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m >= nm) break;
        ag[m] = WaveSum(ag[m]);
        au[m] = WaveSum(au[m]);
      }
    }
    __syncthreads();
    if (active && lane == 0) {
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m >= nm) break;
        smem.partial[row_in_blk][half_id][0][m] = ag[m];
        smem.partial[row_in_blk][half_id][1][m] = au[m];
      }
    }
    __syncthreads();
    if (active && half_id == 0 && lane == 0) {
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m >= nm) break;
        const float gv = smem.partial[row_in_blk][0][0][m] + smem.partial[row_in_blk][1][0][m];
        const float uv = smem.partial[row_in_blk][0][1][m] + smem.partial[row_in_blk][1][1][m];
        mid[(size_t)(s0 + m0 + m) * kMoeInter + o] = Silu(gv) * uv;
      }
    }
    if (m0 + M_MAX < cnt) __syncthreads();
  }
}

// Decode routed MoE Down: [kHidden, kMoeInter=512] FP8 128x128 block-scaled.
// 128 x max_u = 1,024 blocks (2 rows/wave), 1 KB LDS LUT decoded ONCE across all nm <= M_MAX rows.
template <int M_MAX>
__global__ void __launch_bounds__(256) Fp8MoeDecodeDownKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                              const int* __restrict__ u_exp,
                                                              const int* __restrict__ u_off,
                                                              const int* __restrict__ num_unique,
                                                              const float* __restrict__ mid,
                                                              float* __restrict__ dn) {
  static_assert(kMoeInter == 512);
  const int u = blockIdx.y;
  if (u >= num_unique[0]) return;
  __shared__ float e4m3_lut[256];
  __shared__ float ms[M_MAX][512];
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
  const int kb = lane >> 3;
  const uint8_t* wd0 = a0 ? (ep.w[2] + (size_t)o0 * kMoeInter + lane * 16) : nullptr;
  const uint8_t* wd1 = a1 ? (ep.w[2] + (size_t)o1 * kMoeInter + lane * 16) : nullptr;
  const float sd0 = a0 ? ep.scale[2][(size_t)(o0 / kFp8Block) * kBlocks + kb] : 0.f;
  const float sd1 = a1 ? ep.scale[2][(size_t)(o1 / kFp8Block) * kBlocks + kb] : 0.f;

  // Block-uniform cnt == 1 fast path (covers 100% of serial + ~85-90% of coding MTP unique experts).
  if (M_MAX == 1 || cnt == 1) {
    uint4 d0 = {}, d1 = {};
    if (a0) d0 = LoadNT(reinterpret_cast<const uint4*>(wd0));
    if (a1) d1 = LoadNT(reinterpret_cast<const uint4*>(wd1));
    if (threadIdx.x < 128) {
      reinterpret_cast<float4*>(ms[0])[threadIdx.x] =
          reinterpret_cast<const float4*>(mid + (size_t)s0 * kMoeInter)[threadIdx.x];
    }
    __syncthreads();
    float ad0 = 0.f, ad1 = 0.f;
    const uint32_t w0[4] = {d0.x, d0.y, d0.z, d0.w};
    const uint32_t w1[4] = {d1.x, d1.y, d1.z, d1.w};
    const float* mm = ms[0] + lane * 16;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float4 xv = *reinterpret_cast<const float4*>(mm + g * 4);
      if (a0) {
        const uint32_t uv = w0[g];
        ad0 = fmaf(e4m3_lut[uv & 0xffu], xv.x, ad0);
        ad0 = fmaf(e4m3_lut[(uv >> 8) & 0xffu], xv.y, ad0);
        ad0 = fmaf(e4m3_lut[(uv >> 16) & 0xffu], xv.z, ad0);
        ad0 = fmaf(e4m3_lut[uv >> 24], xv.w, ad0);
      }
      if (a1) {
        const uint32_t uv = w1[g];
        ad1 = fmaf(e4m3_lut[uv & 0xffu], xv.x, ad1);
        ad1 = fmaf(e4m3_lut[(uv >> 8) & 0xffu], xv.y, ad1);
        ad1 = fmaf(e4m3_lut[(uv >> 16) & 0xffu], xv.z, ad1);
        ad1 = fmaf(e4m3_lut[uv >> 24], xv.w, ad1);
      }
    }
    // The cnt > 1 path below uses the same WaveSumScaled: a row of an expert that a peer row shares keeps the bits
    // of this path (tests/qwen4_batch_rows_test.hip).
    if (a0) {
      const float dv0 = WaveSumScaled(ad0, sd0);
      if (lane == 0) dn[(size_t)s0 * kHidden + o0] = dv0;
    }
    if (a1) {
      const float dv1 = WaveSumScaled(ad1, sd1);
      if (lane == 0) dn[(size_t)s0 * kHidden + o1] = dv1;
    }
    return;
  }

  for (int m0 = 0; m0 < cnt; m0 += M_MAX) {
    const int nm = (cnt - m0 < M_MAX) ? (cnt - m0) : M_MAX;
    uint4 d0 = {}, d1 = {};
    if (a0) d0 = LoadNT(reinterpret_cast<const uint4*>(wd0));
    if (a1) d1 = LoadNT(reinterpret_cast<const uint4*>(wd1));
    for (int m = 0; m < nm; ++m) {
      const float4* src = reinterpret_cast<const float4*>(mid + (size_t)(s0 + m0 + m) * kMoeInter);
      float4* dst = reinterpret_cast<float4*>(ms[m]);
      if (threadIdx.x < 128) dst[threadIdx.x] = src[threadIdx.x];
    }
    __syncthreads();

    if (a0) {
      float ad0[M_MAX];
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) ad0[m] = 0.f;
      Fp8Dot16Lut<M_MAX, 512>(d0, ms, lane * 16, e4m3_lut, nm, ad0);
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m >= nm) break;
        const float dv0 = WaveSumScaled(ad0[m], sd0);
        if (lane == 0) dn[(size_t)(s0 + m0 + m) * kHidden + o0] = dv0;
      }
    }
    if (a1) {
      float ad1[M_MAX];
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) ad1[m] = 0.f;
      Fp8Dot16Lut<M_MAX, 512>(d1, ms, lane * 16, e4m3_lut, nm, ad1);
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m >= nm) break;
        const float dv1 = WaveSumScaled(ad1[m], sd1);
        if (lane == 0) dn[(size_t)(s0 + m0 + m) * kHidden + o1] = dv1;
      }
    }
    if (m0 + M_MAX < cnt) __syncthreads();
  }
}

inline void LaunchFp8MoeDecode(const Fp8ExpertPtrs* experts, const int* u_exp, const int* u_off,
                               const int* u_rows, const int* num_unique, const float* x,
                               float* mid, float* dn, int max_u, int R, hipStream_t stream = nullptr) {
  const dim3 gu_grid((kMoeInter + 3) / 4, max_u);
  const dim3 dn_grid((kHidden + 15) / 16, max_u);
  if (R == 1) {
    Fp8MoeDecodeGateUpKernel<1><<<gu_grid, 256, 0, stream>>>(experts, u_exp, u_off, u_rows, num_unique, x, mid);
    Fp8MoeDecodeDownKernel<1><<<dn_grid, 256, 0, stream>>>(experts, u_exp, u_off, num_unique, mid, dn);
  } else if (R == 2) {
    Fp8MoeDecodeGateUpKernel<2><<<gu_grid, 256, 0, stream>>>(experts, u_exp, u_off, u_rows, num_unique, x, mid);
    Fp8MoeDecodeDownKernel<2><<<dn_grid, 256, 0, stream>>>(experts, u_exp, u_off, num_unique, mid, dn);
  } else if (R <= 4) {
    Fp8MoeDecodeGateUpKernel<4><<<gu_grid, 256, 0, stream>>>(experts, u_exp, u_off, u_rows, num_unique, x, mid);
    Fp8MoeDecodeDownKernel<4><<<dn_grid, 256, 0, stream>>>(experts, u_exp, u_off, num_unique, mid, dn);
  } else {
    Fp8MoeDecodeGateUpKernel<7><<<gu_grid, 256, 0, stream>>>(experts, u_exp, u_off, u_rows, num_unique, x, mid);
    Fp8MoeDecodeDownKernel<8><<<dn_grid, 256, 0, stream>>>(experts, u_exp, u_off, num_unique, mid, dn);
  }
}

// Elementwise SwiGLU for BF16 shared expert: mid[i] = Silu(g[i]) * u[i]. Supports in-place mid == g.
__global__ void __launch_bounds__(256) SwigluKernel(const float* g, const float* __restrict__ u,
                                                    float* mid, size_t n) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n) mid[i] = Silu(g[i]) * u[i];
}

// Combine routed experts + shared expert into H (or abl_y when ABLATE=true) for runtime top_k.
template <bool ABLATE>
__global__ void __launch_bounds__(256) Fp8MoeCombineDynKernel(const float* __restrict__ dn,
                                                              const float* __restrict__ shared_dn,
                                                              const int* __restrict__ slot_map,
                                                              const float* __restrict__ wts,
                                                              const float* __restrict__ post,
                                                              float* __restrict__ out, int ldo, int R, int top_k) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int r = blockIdx.y;
  if (d >= kHidden || r >= R) return;
  const float* wr = wts + (size_t)r * (top_k + 1);
  float sum = wr[top_k] * shared_dn[(size_t)r * kHidden + d];
  for (int k = 0; k < top_k; ++k) {
    const int idx = slot_map[(size_t)r * top_k + k];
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
  int count;  // 1..64
  int n0;     // output column block start (multiple of 64)
};

// Plans 64-row x 64-col tiles partitioned into `num_bands` contiguous expert bands so each band's
// routed_mid stays <= ~8 MiB inside the 32 MiB MALL (0-ULP identical to single-band execution).
__global__ void __launch_bounds__(256) Fp8MoePrefillPlanBandsKernel(const int* __restrict__ offsets, int num_bands,
                                                                    Fp8PrefillTile* __restrict__ gu_tiles,
                                                                    Fp8PrefillTile* __restrict__ dn_tiles,
                                                                    int* __restrict__ gu_band_off,
                                                                    int* __restrict__ dn_band_off) {
  if (threadIdx.x != 0) return;
  int ng = 0, nd = 0;
  constexpr int kGuCols = (kMoeInter + 63) / 64;
  constexpr int kDnCols = (kHidden + 63) / 64;
  for (int b = 0; b < num_bands; ++b) {
    gu_band_off[b] = ng;
    dn_band_off[b] = nd;
    int e0 = 0, e1 = 0;
    ::crucible::Fp8MoeMallBandRange(b, num_bands, kExperts, e0, e1);
    for (int e = e0; e < e1; ++e) {
      const int s0 = offsets[e], s1 = offsets[e + 1];
      if (s0 >= s1) continue;
      for (int nb = 0; nb < kGuCols; ++nb) {
        for (int s = s0; s < s1; s += 64) {
          const int c = (s1 - s < 64) ? (s1 - s) : 64;
          gu_tiles[ng++] = {e, s, c, nb * 64};
        }
      }
      for (int nb = 0; nb < kDnCols; ++nb) {
        for (int s = s0; s < s1; s += 64) {
          const int c = (s1 - s < 64) ? (s1 - s) : 64;
          dn_tiles[nd++] = {e, s, c, nb * 64};
        }
      }
    }
  }
  gu_band_off[num_bands] = ng;
  dn_band_off[num_bands] = nd;
}

// Branchless bit-exact E4M3FN byte -> BF16 (matches F32ToBits(E4m3FnFiniteToF32(c)) >> 16 for all 256 codes).
__device__ __forceinline__ uint16_t E4m3FnFiniteToBf16(uint8_t c) {
  const uint32_t s = uint32_t(c & 0x80u) << 8;
  const uint32_t em = c & 0x7fu;
  const uint16_t norm = static_cast<uint16_t>(s | ((em + 0x3c0u) << 4));
  const uint16_t sub = static_cast<uint16_t>(s | (F32ToBits(static_cast<float>(em) * 0.001953125f) >> 16));
  return em < 8u ? sub : norm;
}

// Unpack 8 consecutive cached FP8 bytes into 8 BF16s (one uint4 for bank-conflict-free LDS staging).
__device__ __forceinline__ uint4 LoadFp8x8AsBf16U4(const uint8_t* p) {
  const uint2 q = *reinterpret_cast<const uint2*>(p);
  uint16_t h[8];
  h[0] = E4m3FnFiniteToBf16(static_cast<uint8_t>(q.x));
  h[1] = E4m3FnFiniteToBf16(static_cast<uint8_t>(q.x >> 8));
  h[2] = E4m3FnFiniteToBf16(static_cast<uint8_t>(q.x >> 16));
  h[3] = E4m3FnFiniteToBf16(static_cast<uint8_t>(q.x >> 24));
  h[4] = E4m3FnFiniteToBf16(static_cast<uint8_t>(q.y));
  h[5] = E4m3FnFiniteToBf16(static_cast<uint8_t>(q.y >> 8));
  h[6] = E4m3FnFiniteToBf16(static_cast<uint8_t>(q.y >> 16));
  h[7] = E4m3FnFiniteToBf16(static_cast<uint8_t>(q.y >> 24));
  uint4 out;
  __builtin_memcpy(&out, h, sizeof(out));
  return out;
}

// Prefill routed MoE Gate + Up + SiLU using native gfx1151 BF16 WMMA over 128-element FP8 scale blocks.
// BM=64, BN=64, BK=32, 8 waves (256 threads): 4 M-waves (16 rows each) x 2 N-waves (32 cols = 2 N-tiles).
// All 256 threads cooperatively unpack each 64x32 FP8 block ONCE with cached loads into LDS (15.36 KB total),
// eliminating 4x duplicate weight loads, LoadNT cache bypass, and LUT bank conflicts.
__global__ void __launch_bounds__(256) Fp8MoePrefillGateUpKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                                 const Fp8PrefillTile* __restrict__ tiles,
                                                                 const int* __restrict__ tile_count,
                                                                 const int* __restrict__ row_ids,
                                                                 const float* __restrict__ x,
                                                                 float* __restrict__ mid,
                                                                 const int* __restrict__ tile_begin = nullptr) {
  constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
  static_assert(kHidden % 128 == 0 && kMoeInter % 128 == 0);
  __shared__ uint16_t As[BM][BK + PAD];
  __shared__ uint16_t Bg[BN][BK + PAD];
  __shared__ uint16_t Bu[BN][BK + PAD];

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int wm = wave >> 1;   // 0..3 (16 rows each)
  const int wn = wave & 1;    // 0..1 (32 cols = 2 N-tiles)
  const int row_l = lane & 15;
  const int lr = t >> 2;          // 0..63
  const int lc = (t & 3) * 8;     // 0, 8, 16, 24
  const int t_start = tile_begin ? tile_begin[0] : 0;
  const int total = tile_count[0];

  for (int tid = t_start + blockIdx.x; tid < total; tid += gridDim.x) {
    const Fp8PrefillTile tile = tiles[tid];
    const Fp8ExpertPtrs ep = experts[tile.expert];
    const int sb = tile.n0 / kFp8Block;
    const int k_blocks = Fp8Grid(kHidden);
    const int col0 = tile.n0 + (wn * 2 + 0) * 16 + row_l;
    const int col1 = tile.n0 + (wn * 2 + 1) * 16 + row_l;
    const bool active_m = (wm * 16 < tile.count);
    const bool valid_b = (tile.n0 + lr < kMoeInter);
    const uint8_t* wg_row = valid_b ? (ep.w[0] + (size_t)(tile.n0 + lr) * kHidden) : nullptr;
    const uint8_t* wu_row = valid_b ? (ep.w[1] + (size_t)(tile.n0 + lr) * kHidden) : nullptr;
    const float* sg_row = ep.scale[0] + (size_t)sb * k_blocks;
    const float* su_row = ep.scale[1] + (size_t)sb * k_blocks;
    const int src_row = (lr < tile.count) ? row_ids[tile.start + lr] : -1;

    F8 ag0 = {}, ag1 = {}, au0 = {}, au1 = {};
    for (int kb = 0; kb < k_blocks; ++kb) {
      F8 bg0 = {}, bg1 = {}, bu0 = {}, bu1 = {};
      const int k_base = kb * 128;
#pragma unroll 1
      for (int k_sub = 0; k_sub < 128; k_sub += BK) {
        const int k_off = k_base + k_sub + lc;
        if (src_row >= 0) {
          const float* xr = x + (size_t)src_row * kHidden + k_off;
          const float4 xa = *reinterpret_cast<const float4*>(xr);
          const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
          uint16_t tmp[8] = {F32ToBf16(xa.x), F32ToBf16(xa.y), F32ToBf16(xa.z), F32ToBf16(xa.w),
                             F32ToBf16(xb.x), F32ToBf16(xb.y), F32ToBf16(xb.z), F32ToBf16(xb.w)};
          uint4 a4;
          __builtin_memcpy(&a4, tmp, sizeof(a4));
          *reinterpret_cast<uint4*>(&As[lr][lc]) = a4;
        } else {
          *reinterpret_cast<uint4*>(&As[lr][lc]) = uint4{0, 0, 0, 0};
        }
        if (valid_b) {
          *reinterpret_cast<uint4*>(&Bg[lr][lc]) = LoadFp8x8AsBf16U4(wg_row + k_off);
          *reinterpret_cast<uint4*>(&Bu[lr][lc]) = LoadFp8x8AsBf16U4(wu_row + k_off);
        } else {
          *reinterpret_cast<uint4*>(&Bg[lr][lc]) = uint4{0, 0, 0, 0};
          *reinterpret_cast<uint4*>(&Bu[lr][lc]) = uint4{0, 0, 0, 0};
        }
        __syncthreads();

        if (active_m) {
#pragma unroll
          for (int ks = 0; ks < BK; ks += 16) {
            const BF16x16 af = *reinterpret_cast<const BF16x16*>(&As[wm * 16 + row_l][ks]);
            const BF16x16 g0 = *reinterpret_cast<const BF16x16*>(&Bg[(wn * 2 + 0) * 16 + row_l][ks]);
            const BF16x16 g1 = *reinterpret_cast<const BF16x16*>(&Bg[(wn * 2 + 1) * 16 + row_l][ks]);
            bg0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, g0, bg0);
            bg1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, g1, bg1);
            const BF16x16 u0 = *reinterpret_cast<const BF16x16*>(&Bu[(wn * 2 + 0) * 16 + row_l][ks]);
            const BF16x16 u1 = *reinterpret_cast<const BF16x16*>(&Bu[(wn * 2 + 1) * 16 + row_l][ks]);
            bu0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, u0, bu0);
            bu1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, u1, bu1);
          }
        }
        __syncthreads();
      }
      if (active_m) {
        const float sg = sg_row[kb];
        const float su = su_row[kb];
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          ag0[z] = fmaf(bg0[z], sg, ag0[z]);
          ag1[z] = fmaf(bg1[z], sg, ag1[z]);
          au0[z] = fmaf(bu0[z], su, au0[z]);
          au1[z] = fmaf(bu1[z], su, au1[z]);
        }
      }
    }

    if (active_m) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int mr = wm * 16 + prefill::FragmentRow(z);
        if (mr < tile.count) {
          if (col0 < kMoeInter) mid[(size_t)(tile.start + mr) * kMoeInter + col0] = Silu(ag0[z]) * au0[z];
          if (col1 < kMoeInter) mid[(size_t)(tile.start + mr) * kMoeInter + col1] = Silu(ag1[z]) * au1[z];
        }
      }
    }
  }
}

// Prefill routed MoE Down using native gfx1151 BF16 WMMA over 128-element FP8 scale blocks.
// BM=64, BN=64, BK=32, 8 waves (256 threads): 4 M-waves x 2 N-waves, 10.24 KB LDS, cached FP8 loads.
__global__ void __launch_bounds__(256) Fp8MoePrefillDownKernel(const Fp8ExpertPtrs* __restrict__ experts,
                                                               const Fp8PrefillTile* __restrict__ tiles,
                                                               const int* __restrict__ tile_count,
                                                               const float* __restrict__ mid,
                                                               float* __restrict__ dn,
                                                               const int* __restrict__ tile_begin = nullptr) {
  constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
  static_assert(kHidden % 128 == 0 && kMoeInter % 128 == 0);
  __shared__ uint16_t As[BM][BK + PAD];
  __shared__ uint16_t Bd[BN][BK + PAD];

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int wm = wave >> 1;   // 0..3 (16 rows each)
  const int wn = wave & 1;    // 0..1 (32 cols = 2 N-tiles)
  const int row_l = lane & 15;
  const int lr = t >> 2;          // 0..63
  const int lc = (t & 3) * 8;     // 0, 8, 16, 24
  const int t_start = tile_begin ? tile_begin[0] : 0;
  const int total = tile_count[0];

  for (int tid = t_start + blockIdx.x; tid < total; tid += gridDim.x) {
    const Fp8PrefillTile tile = tiles[tid];
    const Fp8ExpertPtrs ep = experts[tile.expert];
    const int sb = tile.n0 / kFp8Block;
    const int k_blocks = Fp8Grid(kMoeInter);
    const int col0 = tile.n0 + (wn * 2 + 0) * 16 + row_l;
    const int col1 = tile.n0 + (wn * 2 + 1) * 16 + row_l;
    const bool active_m = (wm * 16 < tile.count);
    const bool valid_b = (tile.n0 + lr < kHidden);
    const uint8_t* wd_row = valid_b ? (ep.w[2] + (size_t)(tile.n0 + lr) * kMoeInter) : nullptr;
    const float* sd_row = ep.scale[2] + (size_t)sb * k_blocks;

    F8 ad0 = {}, ad1 = {};
    for (int kb = 0; kb < k_blocks; ++kb) {
      F8 bd0 = {}, bd1 = {};
      const int k_base = kb * 128;
#pragma unroll 1
      for (int k_sub = 0; k_sub < 128; k_sub += BK) {
        const int k_off = k_base + k_sub + lc;
        if (lr < tile.count) {
          const float* mr = mid + (size_t)(tile.start + lr) * kMoeInter + k_off;
          const float4 ma = *reinterpret_cast<const float4*>(mr);
          const float4 mb = *reinterpret_cast<const float4*>(mr + 4);
          uint16_t tmp[8] = {F32ToBf16(ma.x), F32ToBf16(ma.y), F32ToBf16(ma.z), F32ToBf16(ma.w),
                             F32ToBf16(mb.x), F32ToBf16(mb.y), F32ToBf16(mb.z), F32ToBf16(mb.w)};
          uint4 a4;
          __builtin_memcpy(&a4, tmp, sizeof(a4));
          *reinterpret_cast<uint4*>(&As[lr][lc]) = a4;
        } else {
          *reinterpret_cast<uint4*>(&As[lr][lc]) = uint4{0, 0, 0, 0};
        }
        if (valid_b) {
          *reinterpret_cast<uint4*>(&Bd[lr][lc]) = LoadFp8x8AsBf16U4(wd_row + k_off);
        } else {
          *reinterpret_cast<uint4*>(&Bd[lr][lc]) = uint4{0, 0, 0, 0};
        }
        __syncthreads();

        if (active_m) {
#pragma unroll
          for (int ks = 0; ks < BK; ks += 16) {
            const BF16x16 af = *reinterpret_cast<const BF16x16*>(&As[wm * 16 + row_l][ks]);
            const BF16x16 d0 = *reinterpret_cast<const BF16x16*>(&Bd[(wn * 2 + 0) * 16 + row_l][ks]);
            const BF16x16 d1 = *reinterpret_cast<const BF16x16*>(&Bd[(wn * 2 + 1) * 16 + row_l][ks]);
            bd0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, d0, bd0);
            bd1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, d1, bd1);
          }
        }
        __syncthreads();
      }
      if (active_m) {
        const float sd = sd_row[kb];
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          ad0[z] = fmaf(bd0[z], sd, ad0[z]);
          ad1[z] = fmaf(bd1[z], sd, ad1[z]);
        }
      }
    }

    if (active_m) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int mr = wm * 16 + prefill::FragmentRow(z);
        if (mr < tile.count) {
          if (col0 < kHidden) dn[(size_t)(tile.start + mr) * kHidden + col0] = ad0[z];
          if (col1 < kHidden) dn[(size_t)(tile.start + mr) * kHidden + col1] = ad1[z];
        }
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

// ---- Streaming INT8 VALU Hyper-Connections (reads hc.q8 directly, zero WMMA spin-wait) ---------
// Replaces HcW2Kernel's 16-row WMMA + cross-block atomic barrier on Qwen4 decode/MTP (R=1..8).
// Uses the exact Hc8Dequant (__builtin_amdgcn_perm) and exact HcWScratch part/pss buffers:
//   - HcQ8DotsKernel: 272 blocks (17 tiles x 4 streams x 4 K-chunks) x 4 waves, 512 B coalesced
//     LoadNT(uint4), broadcast H from LDS (0 bank conflicts), 4 upfront loads/wave.
//   - HcQ8MixKernel:  128 blocks (kHidden/16) x 8 waves (4 streams x 2 K-halves), 512 B coalesced
//     LoadNT(uint4), broadcast t from LDS (0 bank conflicts), 4 upfront loads/wave.

// 272-block (128-thread) INT8 HC dots kernel: masks off dead padded rows 260..271 in tile 16
// (-8.11 MB DRAM/step across 80 inject sites) and optionally publishes fnq progress to the lookahead helper.
// Bitwise identical to full-tile evaluation.
template <int R_MAX>
__global__ void __launch_bounds__(128) HcQ8DotsKernel(const uint8_t* __restrict__ fnq, int M,
                                                      const float* __restrict__ H,
                                                      float* __restrict__ part,
                                                      float* __restrict__ pss, int R,
                                                      bool publish = true) {
  static_assert(kHidden == 2048 && kWide == 8192 && kHc8FnGroup == 64);
  if (publish) PublishWeights(fnq);
  const int tile = blockIdx.x;
  const int s = blockIdx.y & 3;
  const int kc = blockIdx.y >> 2;
  const int t = threadIdx.x;
  const int w = t >> 5;
  const int lane = t & 31;
  const int half = lane >> 4;
  const int row = lane & 15;
  const int m = tile * 16 + row;
  const bool active = (m < M);
  const int k0 = kc * 512;

  __shared__ union {
    float hs[R_MAX][512];
    float partial[4][16][R_MAX];
  } smem;
  __shared__ float w_sq[4][R_MAX];

  const int j_base = s * 128 + kc * 32 + w * 8;
  const uint4* qp = reinterpret_cast<const uint4*>(fnq) + ((size_t)tile * (kWide / 16) + j_base) * 16;
  const _Float16* sp = reinterpret_cast<const _Float16*>(fnq + ::crucible::Hc8ScaleOffset(M, kWide)) +
                       (size_t)m * (kWide / kHc8FnGroup) + (j_base >> 2);
  _Float16 s0 = 0, s1 = 0;

  // Issue all 4 coalesced 512-byte LoadNT(uint4)s upfront for R_MAX <= 4 while H stages into LDS,
  // skipping dead padded rows m >= M in tile 16 (-8.11 MB DRAM/step).
  constexpr bool kExact = (R_MAX <= 4);
  uint4 q0 = {}, q1 = {}, q2 = {}, q3 = {};
  if (active) {
    s0 = sp[0];
    s1 = sp[1];
    q0 = LoadNT(qp + 0 * 16 + lane);
    q1 = LoadNT(qp + 2 * 16 + lane);
    if constexpr (kExact) {
      q2 = LoadNT(qp + 4 * 16 + lane);
      q3 = LoadNT(qp + 6 * 16 + lane);
    }
  }

  for (int r = 0; r < R; ++r) {
    const float4 fv = *reinterpret_cast<const float4*>(H + ((size_t)r * kStreams + s) * kHidden + k0 + t * 4);
    *reinterpret_cast<float4*>(&smem.hs[r][t * 4]) = fv;
    if (tile == 0) {
      float sq = fv.x * fv.x + fv.y * fv.y + fv.z * fv.z + fv.w * fv.w;
      sq = WaveSum(sq);
      if (lane == 0) w_sq[w][r] = sq;
    }
  }
  __syncthreads();

  if (tile == 0 && t < R) {
    pss[(kc * kStreams + s) * kHcWRows + t] = (w_sq[0][t] + w_sq[1][t]) + (w_sq[2][t] + w_sq[3][t]);
  }

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  auto accum_step = [&](const uint4 qv, _Float16 sc, int step_local) {
    const prefill::H16 wf = ::crucible::Hc8Dequant(qv, sc);
    const int base = w * 128 + (step_local * 2 + half) * 16;
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (!kExact) {
        if (r >= R) break;
      }
      const float* hr = smem.hs[r] + base;
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[r] = fmaf(static_cast<float>(wf[i]), hr[i], acc[r]);
    }
  };

  if (active) {
    if constexpr (kExact) {
      accum_step(q0, s0, 0);
      accum_step(q1, s0, 1);
      accum_step(q2, s1, 2);
      accum_step(q3, s1, 3);
    } else {
      uint4 cur = q0, nxt = q1;
#pragma nounroll
      for (int p = 0; p < 4; ++p) {
        uint4 pf = {};
        if (p + 2 < 4) pf = LoadNT(qp + (2 * (p + 2)) * 16 + lane);
        accum_step(cur, (p < 2) ? s0 : s1, p);
        cur = nxt;
        nxt = pf;
      }
    }
  }

#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    acc[r] += __shfl_xor(acc[r], 16);
  }
  __syncthreads();
  if (half == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      smem.partial[w][row][r] = acc[r];
    }
  }
  __syncthreads();
  if (w == 0 && half == 0 && active) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      const float v = (smem.partial[0][row][r] + smem.partial[1][row][r]) +
                      (smem.partial[2][row][r] + smem.partial[3][row][r]);
      part[((size_t)(kc * kStreams + s) * kHcWRows + r) * kHcWPad + m] = v;
    }
  }
}

template <int R_MAX>
__global__ void __launch_bounds__(256) HcQ8MixKernel(const uint8_t* __restrict__ upq,
                                                     const float* __restrict__ w1,
                                                     const float* __restrict__ part,
                                                     const float* __restrict__ pss, int M,
                                                     const float* __restrict__ H,
                                                     float* __restrict__ x,
                                                     float* __restrict__ post, int R,
                                                     bool publish = true) {
  static_assert(kHidden == 2048 && kRank == 256 && kHc8UpGroup == 32);
  if (publish) PublishWeights(upq);
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 31;
  const int s = wave & 3;
  const int kh = wave >> 2;
  const int half = lane >> 4;
  const int row = lane & 15;
  const int ut = s * (kHidden / 16) + b;

  __shared__ float inv[R_MAX][kStreams];
  __shared__ float ts[R_MAX][kRank];
  __shared__ float g_part[2][kStreams][16][R_MAX];

  // Issue ALL 4 coalesced 512-byte LoadNT(uint4)s of upq upfront while inv/ts compute!
  const uint4* qp = reinterpret_cast<const uint4*>(upq) + ((size_t)ut * (kRank / 16) + kh * 8) * 16;
  const uint4 q0 = LoadNT(qp + 0 * 16 + lane);
  const uint4 q1 = LoadNT(qp + 2 * 16 + lane);
  const uint4 q2 = LoadNT(qp + 4 * 16 + lane);
  const uint4 q3 = LoadNT(qp + 6 * 16 + lane);
  const _Float16* sp = reinterpret_cast<const _Float16*>(upq + ::crucible::Hc8ScaleOffset(kWide, kRank)) +
                       (size_t)(ut * 16 + row) * (kRank / kHc8UpGroup) + kh * 4;
  const _Float16 s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];

  if (t < R * kStreams) {
    const int r = t / kStreams, st = t % kStreams;
    float a = 0.f;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) a += pss[(kc * kStreams + st) * kHcWRows + r];
    inv[r][st] = rsqrtf(a / kHidden + kEps);
  }
  __syncthreads();

  for (int r = 0; r < R; ++r) {
    float a = 0.f;
#pragma unroll
    for (int st = 0; st < kStreams; ++st) {
      float sum = 0.f;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) sum += part[((size_t)(kc * kStreams + st) * kHcWRows + r) * kHcWPad + t];
      a += inv[r][st] * sum;
    }
    ts[r][t] = Silu(a * 0.25f);
  }
  if (b == 0 && post != nullptr && t < R * kStreams) {
    const int r = t / kStreams, st = t % kStreams;
    const int m_inj = kRank + st;
    float a = 0.f;
#pragma unroll
    for (int s2 = 0; s2 < kStreams; ++s2) {
      float sum = 0.f;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) sum += part[((size_t)(kc * kStreams + s2) * kHcWRows + r) * kHcWPad + m_inj];
      a += inv[r][s2] * sum;
    }
    post[r * kStreams + st] = 2.f * Sigmoid(a * 0.25f);
  }
  __syncthreads();

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  auto accum_up = [&](const uint4 qv, _Float16 sc, int p) {
    const prefill::H16 wf = ::crucible::Hc8Dequant(qv, sc);
    const int base = kh * 128 + (p * 2 + half) * 16;
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      const float* tr = ts[r] + base;
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[r] = fmaf(static_cast<float>(wf[i]), tr[i], acc[r]);
    }
  };

  accum_up(q0, s0, 0);
  accum_up(q1, s1, 1);
  accum_up(q2, s2, 2);
  accum_up(q3, s3, 3);

#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if (r >= R) break;
    acc[r] += __shfl_xor(acc[r], 16);
    if (half == 0) g_part[kh][s][row][r] = acc[r];
  }
  __syncthreads();

  if (wave == 0 && half == 0) {
    const int d = b * 16 + row;
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if (r >= R) break;
      float sum = 0.f;
#pragma unroll
      for (int st = 0; st < kStreams; ++st) {
        const float g = g_part[0][st][row][r] + g_part[1][st][row][r];
        sum += Sigmoid(g) * H[((size_t)r * kStreams + st) * kHidden + d] * inv[r][st] * w1[st * kHidden + d];
      }
      x[(size_t)r * kHidden + d] = RoundH(sum * 0.25f);
    }
  }
}

// Generalized 36/40-WG resident R=1..8 INT8 HC kernel (CRUCIBLE_PERSISTENT_DECODE=1, opt-in):
// Fuses HcQ8DotsKernel<R_MAX> + PersistentGridBarrier::Sync + HcQ8MixKernel<R_MAX> into one resident launch
// (36 WGs when lookahead=4, 40 WGs when lookahead=0, 32 WGs when lookahead=8), cutting 81 kernel launch
// boundaries/step across all 81 HC sites, publishing fnq/upq progress to the lookahead helper, skipping
// the 12 zero-padded dead rows in tile 16 (-8.11 MB DRAM/step), and keeping Phase 1 / Phase 2 LDS unioned.
// Bitwise identical (0.000000 max_abs_diff) to unfused HcQ8DotsKernel<R_MAX> + HcQ8MixKernel<R_MAX>.
template <int R_MAX>
__global__ void __launch_bounds__(256, 2) PersistentHcQ8Kernel(
    const uint8_t* __restrict__ fnq, const uint8_t* __restrict__ upq,
    const float* __restrict__ w1, int M, const float* __restrict__ H,
    float* __restrict__ part, float* __restrict__ pss,
    float* __restrict__ x, float* __restrict__ post, int R,
    ::crucible::persistent_decode::PersistentGridBarrier barrier, uint32_t target_gen) {
  static_assert(kHidden == 2048 && kWide == 8192 && kRank == 256 && kHc8FnGroup == 64 && kHc8UpGroup == 32);
  static_assert(R_MAX >= 1 && R_MAX <= ::crucible::persistent_decode::kPersistentHcQ8MaxRows);
  constexpr bool kExact = (R_MAX <= 4);
  PublishWeights(fnq);

  const int bid = blockIdx.x;
  const int grid_wgs = gridDim.x;
  const int t = threadIdx.x;
  const int sub = t >> 7;        // 0 or 1 (two 128-thread tile workers per WG in Phase 1)
  const int lt = t & 127;        // 0..127 inside each 4-wave worker
  const int w = lt >> 5;         // 0..3 wave inside worker
  const int lane = lt & 31;      // 0..31 lane
  const int half = lane >> 4;    // 0 or 1
  const int row = lane & 15;     // 0..15

  __shared__ union {
    struct {
      float hs[R_MAX][512];
      float w_sq[4][R_MAX];
      float partial[2][4][16][R_MAX];
    } p1;
    struct {
      float inv[R_MAX][kStreams];
      float ts[R_MAX][kRank];
      float g_part[2][kStreams][16][R_MAX];
    } p2;
  } smem;

  // ---- Phase 1: HcQ8Dots across grid_wgs resident WGs (16 primary + (grid_wgs - 16) helper WGs) ----
  const int tiles = (M + 15) / 16;
  const int full_pairs = tiles / 2;
  const bool has_tail = (tiles & 1) != 0;
  const int first_pairs = (grid_wgs <= 16 || full_pairs < 3) ? full_pairs : 3;
  const int per_ks_rem = full_pairs - first_pairs;
  const int total_rem = 16 * per_ks_rem;
  const _Float16* fn_scales = reinterpret_cast<const _Float16*>(fnq + ::crucible::Hc8ScaleOffset(M, kWide));

  auto stage_hs = [&](int ks, bool write_pss) {
    const int s_dot = ks & 3;
    const int kc_dot = ks >> 2;
    const int k0 = kc_dot * 512;
    if (write_pss) {
      if (sub == 0) {
        for (int r = 0; r < R; ++r) {
          const float4 fv = *reinterpret_cast<const float4*>(H + ((size_t)r * kStreams + s_dot) * kHidden + k0 + lt * 4);
          *reinterpret_cast<float4*>(&smem.p1.hs[r][lt * 4]) = fv;
          float sq = fv.x * fv.x + fv.y * fv.y + fv.z * fv.z + fv.w * fv.w;
          sq = WaveSum(sq);
          if (lane == 0) smem.p1.w_sq[w][r] = sq;
        }
      }
      __syncthreads();
      if (t < R) {
        pss[(kc_dot * kStreams + s_dot) * kHcWRows + t] =
            (smem.p1.w_sq[0][t] + smem.p1.w_sq[1][t]) + (smem.p1.w_sq[2][t] + smem.p1.w_sq[3][t]);
      }
    } else {
      const int total_f4 = R * 128;
      for (int idx = t; idx < total_f4; idx += 256) {
        const int r = idx >> 7;
        const int l4 = idx & 127;
        const float4 fv = *reinterpret_cast<const float4*>(H + ((size_t)r * kStreams + s_dot) * kHidden + k0 + l4 * 4);
        *reinterpret_cast<float4*>(&smem.p1.hs[r][l4 * 4]) = fv;
      }
      __syncthreads();
    }
  };

  auto load_pair_q = [&](int ks, int t0, int t1, uint4& oq0, uint4& oq1, uint4& oq2, uint4& oq3, _Float16& os0,
                         _Float16& os1, bool& oactive, int& om, const uint4*& oqp) {
    const int s_dot = ks & 3;
    const int kc_dot = ks >> 2;
    const int tile = (sub == 0) ? t0 : t1;
    om = tile * 16 + row;
    oactive = (tile >= 0 && tile < tiles && om < M);
    if (oactive) {
      const int j_base = s_dot * 128 + kc_dot * 32 + w * 8;
      oqp = reinterpret_cast<const uint4*>(fnq) + ((size_t)tile * (kWide / 16) + j_base) * 16;
      const _Float16* sp = fn_scales + (size_t)om * (kWide / kHc8FnGroup) + (j_base >> 2);
      os0 = sp[0];
      os1 = sp[1];
      oq0 = LoadNT(oqp + 0 * 16 + lane);
      oq1 = LoadNT(oqp + 2 * 16 + lane);
      if constexpr (kExact) {
        oq2 = LoadNT(oqp + 4 * 16 + lane);
        oq3 = LoadNT(oqp + 6 * 16 + lane);
      }
    }
  };

  {
    const bool primary = (bid < 16);
    const int rem_wgs = grid_wgs - 16;
    const int rem_id = bid - 16;
    const int start = primary ? 0 : (total_rem > 0 ? (rem_id * total_rem) / rem_wgs : 0);
    const int n_steps = primary ? (first_pairs + (has_tail ? 1 : 0))
                                : (total_rem > 0 ? ((rem_id + 1) * total_rem) / rem_wgs - start : 0);

    auto step_desc = [&](int st, int& ks, int& t0, int& t1) {
      if (primary) {
        ks = bid;
        if (st < first_pairs) {
          t0 = 2 * st;
          t1 = 2 * st + 1;
        } else {
          t0 = tiles - 1;
          t1 = -1;
        }
      } else {
        const int idx = start + st;
        ks = idx / per_ks_rem;
        const int p = first_pairs + (idx % per_ks_rem);
        t0 = 2 * p;
        t1 = 2 * p + 1;
      }
    };

    int cur_ks = -1;
    uint4 pq0 = {}, pq1 = {}, pq2 = {}, pq3 = {};
    _Float16 ps0 = 0, ps1 = 0;
    bool pactive = false;
    int pm = 0;
    const uint4* pqp = nullptr;
    if (n_steps > 0) {
      int ks0, t00, t01;
      step_desc(0, ks0, t00, t01);
      // Prefetch step 0's fnq weights BEFORE staging H so DRAM latency hides behind stage_hs + __syncthreads().
      load_pair_q(ks0, t00, t01, pq0, pq1, pq2, pq3, ps0, ps1, pactive, pm, pqp);
    }

#pragma nounroll
    for (int step = 0; step < n_steps; ++step) {
      int ks, t0, t1;
      step_desc(step, ks, t0, t1);
      const bool changed = (ks != cur_ks);
      if (changed) {
        stage_hs(ks, primary);
        cur_ks = ks;
      }

      // Software-pipeline step + 1's LoadNT upfront (for kExact R <= 4) so DRAM fetches overlap with compute + sync.
      uint4 nq0 = {}, nq1 = {}, nq2 = {}, nq3 = {};
      _Float16 ns0 = 0, ns1 = 0;
      bool nactive = false;
      int nm = 0;
      const uint4* nqp = nullptr;
      if constexpr (kExact) {
        if (step + 1 < n_steps) {
          int nks, nt0, nt1;
          step_desc(step + 1, nks, nt0, nt1);
          load_pair_q(nks, nt0, nt1, nq0, nq1, nq2, nq3, ns0, ns1, nactive, nm, nqp);
        }
      }

      const int s_dot = ks & 3;
      const int kc_dot = ks >> 2;
      float acc[R_MAX];
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

      if (pactive) {
        auto accum_step = [&](const uint4 qv, _Float16 sc, int step_local) {
          const prefill::H16 wf = ::crucible::Hc8Dequant(qv, sc);
          const int base = w * 128 + (step_local * 2 + half) * 16;
          if constexpr (kExact) {
#pragma unroll
            for (int r = 0; r < R_MAX; ++r) {
              int bv = base;
              asm volatile("" : "+v"(bv));
              const float* hr = smem.p1.hs[r] + bv;
#pragma unroll
              for (int i = 0; i < 16; ++i) acc[r] = fmaf(static_cast<float>(wf[i]), hr[i], acc[r]);
              __builtin_amdgcn_sched_barrier(0);
            }
          } else {
#pragma nounroll
            for (int r = 0; r < R; ++r) {
              const float* hr = smem.p1.hs[r] + base;
#pragma unroll
              for (int i = 0; i < 16; ++i) acc[r] = fmaf(static_cast<float>(wf[i]), hr[i], acc[r]);
              __builtin_amdgcn_sched_barrier(0);
            }
          }
        };

        if constexpr (kExact) {
          accum_step(pq0, ps0, 0);
          accum_step(pq1, ps0, 1);
          accum_step(pq2, ps1, 2);
          accum_step(pq3, ps1, 3);
        } else {
          uint4 cur = pq0, nxt = pq1;
#pragma nounroll
          for (int p = 0; p < 4; ++p) {
            uint4 pf = {};
            if (p + 2 < 4) pf = LoadNT(pqp + (2 * (p + 2)) * 16 + lane);
            accum_step(cur, (p < 2) ? ps0 : ps1, p);
            cur = nxt;
            nxt = pf;
          }
        }
      }

      if constexpr (!kExact) {
        if (step + 1 < n_steps) {
          int nks, nt0, nt1;
          step_desc(step + 1, nks, nt0, nt1);
          load_pair_q(nks, nt0, nt1, nq0, nq1, nq2, nq3, ns0, ns1, nactive, nm, nqp);
        }
      }

#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= R) break;
        }
        acc[r] += __shfl_xor(acc[r], 16);
      }
      if (!changed) __syncthreads();
      if (pactive && half == 0) {
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          if constexpr (!kExact) {
            if (r >= R) break;
          }
          smem.p1.partial[sub][w][row][r] = acc[r];
        }
      }
      __syncthreads();
      if (pactive && w == 0 && half == 0) {
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          if constexpr (!kExact) {
            if (r >= R) break;
          }
          const float v = (smem.p1.partial[sub][0][row][r] + smem.p1.partial[sub][1][row][r]) +
                          (smem.p1.partial[sub][2][row][r] + smem.p1.partial[sub][3][row][r]);
          part[((size_t)(kc_dot * kStreams + s_dot) * kHcWRows + r) * kHcWPad + pm] = v;
        }
      }

      pq0 = nq0;
      pq1 = nq1;
      pq2 = nq2;
      pq3 = nq3;
      ps0 = ns0;
      ps1 = ns1;
      pactive = nactive;
      pm = nm;
      pqp = nqp;
    }
  }

  // ---- On-chip grid barrier (GL0 cache invalidation + acquire fence) ----
  if (!barrier.Sync(target_gen)) return;
  PublishWeights(upq);

  // ---- Phase 2: HcQ8Mix across grid_wgs resident WGs (strided 128 output blocks, software-pipelined) ----
  const int wave = t >> 5;
  const int s_mix = wave & 3;
  const int kh = wave >> 2;
  const _Float16* up_scales = reinterpret_cast<const _Float16*>(upq + ::crucible::Hc8ScaleOffset(kWide, kRank));

  // Prefetch the first output block b = bid upfront while inv/ts/post compute.
  const int ut0 = s_mix * (kHidden / 16) + bid;
  const uint4* qp0 = reinterpret_cast<const uint4*>(upq) + ((size_t)ut0 * (kRank / 16) + kh * 8) * 16;
  uint4 q0 = LoadNT(qp0 + 0 * 16 + lane);
  uint4 q1 = LoadNT(qp0 + 2 * 16 + lane);
  uint4 q2 = LoadNT(qp0 + 4 * 16 + lane);
  uint4 q3 = LoadNT(qp0 + 6 * 16 + lane);
  const _Float16* sp0 = up_scales + (size_t)(ut0 * 16 + row) * (kRank / kHc8UpGroup) + kh * 4;
  _Float16 s0 = sp0[0], s1 = sp0[1], s2 = sp0[2], s3 = sp0[3];

  if (t < R * kStreams) {
    const int r = t / kStreams, st = t % kStreams;
    float a = 0.f;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) a += pss[(kc * kStreams + st) * kHcWRows + r];
    smem.p2.inv[r][st] = rsqrtf(a / kHidden + kEps);
  }
  __syncthreads();

  for (int r = 0; r < R; ++r) {
    float a = 0.f;
#pragma unroll
    for (int st = 0; st < kStreams; ++st) {
      float sum = 0.f;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) sum += part[((size_t)(kc * kStreams + st) * kHcWRows + r) * kHcWPad + t];
      a += smem.p2.inv[r][st] * sum;
    }
    smem.p2.ts[r][t] = Silu(a * 0.25f);
  }
  if (bid == 0 && post != nullptr && M >= kRank + kStreams && t < R * kStreams) {
    const int r = t / kStreams, st = t % kStreams;
    const int m_inj = kRank + st;
    float a = 0.f;
#pragma unroll
    for (int s2_i = 0; s2_i < kStreams; ++s2_i) {
      float sum = 0.f;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) sum += part[((size_t)(kc * kStreams + s2_i) * kHcWRows + r) * kHcWPad + m_inj];
      a += smem.p2.inv[r][s2_i] * sum;
    }
    post[r * kStreams + st] = 2.f * Sigmoid(a * 0.25f);
  }
  __syncthreads();

#pragma nounroll
  for (int b = bid; b < kHidden / 16; b += grid_wgs) {
    // Software-pipeline the next output block nb = b + grid_wgs while computing current block b.
    const int nb = b + grid_wgs;
    uint4 nq0 = {}, nq1 = {}, nq2 = {}, nq3 = {};
    _Float16 ns0 = 0, ns1 = 0, ns2 = 0, ns3 = 0;
    if constexpr (kExact) {
      if (nb < kHidden / 16) {
        const int ut = s_mix * (kHidden / 16) + nb;
        const uint4* qp = reinterpret_cast<const uint4*>(upq) + ((size_t)ut * (kRank / 16) + kh * 8) * 16;
        nq0 = LoadNT(qp + 0 * 16 + lane);
        nq1 = LoadNT(qp + 2 * 16 + lane);
        nq2 = LoadNT(qp + 4 * 16 + lane);
        nq3 = LoadNT(qp + 6 * 16 + lane);
        const _Float16* sp = up_scales + (size_t)(ut * 16 + row) * (kRank / kHc8UpGroup) + kh * 4;
        ns0 = sp[0];
        ns1 = sp[1];
        ns2 = sp[2];
        ns3 = sp[3];
      }
    }

    float acc[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

    auto accum_up = [&](const uint4 qv, _Float16 sc, int p) {
      const prefill::H16 wf = ::crucible::Hc8Dequant(qv, sc);
      const int base = kh * 128 + (p * 2 + half) * 16;
      if constexpr (kExact) {
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
          int bv = base;
          asm volatile("" : "+v"(bv));
          const float* tr = smem.p2.ts[r] + bv;
#pragma unroll
          for (int i = 0; i < 16; ++i) acc[r] = fmaf(static_cast<float>(wf[i]), tr[i], acc[r]);
          __builtin_amdgcn_sched_barrier(0);
        }
      } else {
#pragma nounroll
        for (int r = 0; r < R; ++r) {
          const float* tr = smem.p2.ts[r] + base;
#pragma unroll
          for (int i = 0; i < 16; ++i) acc[r] = fmaf(static_cast<float>(wf[i]), tr[i], acc[r]);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    };

    accum_up(q0, s0, 0);
    accum_up(q1, s1, 1);
    accum_up(q2, s2, 2);
    accum_up(q3, s3, 3);

    if constexpr (!kExact) {
      if (nb < kHidden / 16) {
        const int ut = s_mix * (kHidden / 16) + nb;
        const uint4* qp = reinterpret_cast<const uint4*>(upq) + ((size_t)ut * (kRank / 16) + kh * 8) * 16;
        nq0 = LoadNT(qp + 0 * 16 + lane);
        nq1 = LoadNT(qp + 2 * 16 + lane);
        nq2 = LoadNT(qp + 4 * 16 + lane);
        nq3 = LoadNT(qp + 6 * 16 + lane);
        const _Float16* sp = up_scales + (size_t)(ut * 16 + row) * (kRank / kHc8UpGroup) + kh * 4;
        ns0 = sp[0];
        ns1 = sp[1];
        ns2 = sp[2];
        ns3 = sp[3];
      }
    }

#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (!kExact) {
        if (r >= R) break;
      }
      acc[r] += __shfl_xor(acc[r], 16);
    }
    if (b != bid) __syncthreads();
    if (half == 0) {
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= R) break;
        }
        smem.p2.g_part[kh][s_mix][row][r] = acc[r];
      }
    }
    __syncthreads();

    if (wave == 0 && half == 0) {
      const int d = b * 16 + row;
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= R) break;
        }
        float sum = 0.f;
#pragma unroll
        for (int st = 0; st < kStreams; ++st) {
          const float g = smem.p2.g_part[0][st][row][r] + smem.p2.g_part[1][st][row][r];
          sum += Sigmoid(g) * H[((size_t)r * kStreams + st) * kHidden + d] * smem.p2.inv[r][st] *
                 w1[(size_t)st * kHidden + d];
        }
        x[(size_t)r * kHidden + d] = RoundH(sum * 0.25f);
      }
    }

    q0 = nq0;
    q1 = nq1;
    q2 = nq2;
    q3 = nq3;
    s0 = ns0;
    s1 = ns1;
    s2 = ns2;
    s3 = ns3;
  }
}

inline void LaunchPersistentHcQ8(const ::crucible::HcW8& q8, int M, const float* w1, const float* H, int R,
                                 float* x, float* post, const ::crucible::HcWScratch& sc,
                                 ::crucible::persistent_decode::PersistentGridBarrier barrier,
                                 uint32_t target_gen, hipStream_t stream = nullptr) {
  const unsigned wgs = barrier.expected_wgs;
  auto go = [&]<int RM>() {
    PersistentHcQ8Kernel<RM><<<wgs, 256, 0, stream>>>(q8.fn, q8.up, w1, M, H, sc.part, sc.pss, x, post, R, barrier,
                                                      target_gen);
  };
  if (R == 1) go.template operator()<1>();
  else if (R == 2) go.template operator()<2>();
  else if (R == 3) go.template operator()<3>();
  else if (R == 4) go.template operator()<4>();
  else go.template operator()<8>();
}

inline void LaunchPersistentHcQ8Rows(const ::crucible::HcW8& q8, int M, const float* w1, const float* H, int R,
                                     float* x, float* post, const ::crucible::HcWScratch& sc,
                                     ::crucible::persistent_decode::PersistentGridBarrier barrier,
                                     uint32_t& gen, hipStream_t stream = nullptr) {
  for (int r0 = 0; r0 < R; r0 += kMaxRows) {
    const int n = (R - r0 < kMaxRows) ? (R - r0) : kMaxRows;
    LaunchPersistentHcQ8(q8, M, w1, H + (size_t)r0 * kWide, n, x + (size_t)r0 * kHidden,
                         post ? post + (size_t)r0 * kStreams : nullptr, sc, barrier, ++gen, stream);
  }
}

inline void LaunchHcQ8Valu(const ::crucible::HcW8& q8, int M, const float* w1, const float* H, int R, float* x,
                           float* post, const ::crucible::HcWScratch& sc, hipStream_t stream = nullptr,
                           bool publish_dots = true, bool publish_mix = true) {
  const int tiles = (M + 15) / 16;
  const dim3 dgrid(tiles, kStreams * 4);
  const dim3 mgrid(kHidden / 16);
  auto go = [&]<int RM>() {
    HcQ8DotsKernel<RM><<<dgrid, 128, 0, stream>>>(q8.fn, M, H, sc.part, sc.pss, R, publish_dots);
    HcQ8MixKernel<RM><<<mgrid, 256, 0, stream>>>(q8.up, w1, sc.part, sc.pss, M, H, x, post, R, publish_mix);
  };
  if (R == 1) go.template operator()<1>();
  else if (R == 2) go.template operator()<2>();
  else if (R == 3) go.template operator()<3>();
  else if (R == 4) go.template operator()<4>();
  else go.template operator()<8>();
}

// The int8 HC read for any decode or verify pass (R = 1..kPackedRows): 8-row launches of LaunchHcQ8Valu, so every
// row has the R = 1 arithmetic at any R and any row offset (tests/qwen4_batch_rows_test.hip). The
// launches run in order on one stream, so they can share the scratch.
inline void LaunchHcQ8Rows(const ::crucible::HcW8& q8, int M, const float* w1, const float* H, int R, float* x,
                           float* post, const ::crucible::HcWScratch& sc, hipStream_t stream = nullptr,
                           bool publish_dots = true, bool publish_mix = true) {
  for (int r0 = 0; r0 < R; r0 += kMaxRows) {
    const int n = (R - r0 < kMaxRows) ? (R - r0) : kMaxRows;
    LaunchHcQ8Valu(q8, M, w1, H + (size_t)r0 * kWide, n, x + (size_t)r0 * kHidden,
                   post ? post + (size_t)r0 * kStreams : nullptr, sc, stream, publish_dots, publish_mix);
  }
}

// ---- Fused Shared-Expert Down (BF16 [2048, 512]) + MoE Combine (1-barrier, 256 blocks) ---------
template <int R_MAX, bool ABLATE, bool DYN_K = false>
__global__ void __launch_bounds__(256) Fp8MoeSharedDownCombineKernel(const uint16_t* __restrict__ Wsd,
                                                                     const float* __restrict__ sh_mid,
                                                                     const float* __restrict__ routed_dn,
                                                                     const int* __restrict__ slot_map,
                                                                     const float* __restrict__ wts,
                                                                     const float* __restrict__ post,
                                                                     float* __restrict__ out, int ldo, int R,
                                                                     float* __restrict__ ys = nullptr,
                                                                     int top_k = kTopK) {
  static_assert(kMoeInter == 512);
  constexpr bool kExact = (R_MAX <= 4);
  __shared__ uint4 xs[R_MAX][128];  // 2 KB/row (R=1: 2 KB, R=8: 16 KB -> 3-4 blocks/CU)

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d = blockIdx.x * 8 + wave;
  const bool active = (d < kHidden);

  uint4 r0 = {}, r1 = {};
  if (active) {
    const uint16_t* w_row = Wsd + (size_t)d * kMoeInter + lane * 8;
    r0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
    r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
  }

  for (int r = 0; r < R; ++r) {
    if (threadIdx.x < 128)
      xs[r][threadIdx.x] = reinterpret_cast<const uint4*>(sh_mid + (size_t)r * kMoeInter)[threadIdx.x];
  }
  __syncthreads();
  if (!active) return;

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;
  Bf16AccumStep<R_MAX, false, 128, kExact>(r0, xs, 0, lane, R, acc);
  Bf16AccumStep<R_MAX, false, 128, kExact>(r1, xs, 256, lane, R, acc);

#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    if constexpr (!kExact) {
      if (r >= R) break;
    }
    const float sh_dn = WaveSum(acc[r]);
    if (lane == 0) {
      float sum;
      if constexpr (!DYN_K) {
        const float* wr = wts + (size_t)r * kSlots;
        sum = wr[kTopK] * sh_dn;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          const int idx = slot_map[(size_t)r * kTopK + k];
          sum = fmaf(wr[k], routed_dn[(size_t)idx * kHidden + d], sum);
        }
      } else {
        const float* wr = wts + (size_t)r * (top_k + 1);
        sum = wr[top_k] * sh_dn;
        for (int k = 0; k < top_k; ++k) {
          const int idx = slot_map[(size_t)r * top_k + k];
          sum = fmaf(wr[k], routed_dn[(size_t)idx * kHidden + d], sum);
        }
      }
      if constexpr (ABLATE) {
        out[(size_t)r * ldo + d] = sum;
        // The extended ablation (ablation_ext_device.h) reads the shared output before its gate.
        if (ys) ys[(size_t)r * kHidden + d] = sh_dn;
      } else {
        const float* pr = post + (size_t)r * kStreams;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) out[(size_t)r * ldo + s * kHidden + d] += pr[s] * sum;
      }
    }
  }
}

inline void LaunchFp8MoeSharedDownCombine(const uint16_t* Wsd, const float* sh_mid, const float* routed_dn,
                                          const int* slot_map, const float* wts, const float* post, float* out,
                                          int ldo, int R, bool ablate, float* ys = nullptr,
                                          hipStream_t stream = nullptr, int top_k = kTopK) {
  const int blocks = (kHidden + 7) / 8;
  const bool dyn_k = (top_k != kTopK);
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = (R - r0 < 8) ? (R - r0) : 8;
    const float* sm = sh_mid + (size_t)r0 * kMoeInter;
    const int* smap = slot_map + (size_t)r0 * top_k;
    const float* wr = wts + (size_t)r0 * (top_k + 1);
    const float* pr = post ? post + (size_t)r0 * kStreams : nullptr;
    float* outr = out + (size_t)r0 * ldo;
    float* ysr = ys ? ys + (size_t)r0 * kHidden : nullptr;
    auto go = [&]<int RM>() {
      if (!dyn_k) {
        if (ablate)
          Fp8MoeSharedDownCombineKernel<RM, true, false><<<blocks, 256, 0, stream>>>(Wsd, sm, routed_dn, smap, wr,
                                                                                     nullptr, outr, ldo, n, ysr);
        else
          Fp8MoeSharedDownCombineKernel<RM, false, false><<<blocks, 256, 0, stream>>>(Wsd, sm, routed_dn, smap, wr, pr,
                                                                                      outr, ldo, n);
      } else {
        if (ablate)
          Fp8MoeSharedDownCombineKernel<RM, true, true><<<blocks, 256, 0, stream>>>(Wsd, sm, routed_dn, smap, wr,
                                                                                    nullptr, outr, ldo, n, ysr, top_k);
        else
          Fp8MoeSharedDownCombineKernel<RM, false, true><<<blocks, 256, 0, stream>>>(Wsd, sm, routed_dn, smap, wr, pr,
                                                                                     outr, ldo, n, nullptr, top_k);
      }
    };
    if (n == 1) go.template operator()<1>();
    else if (n == 2) go.template operator()<2>();
    else if (n == 3) go.template operator()<3>();
    else if (n == 4) go.template operator()<4>();
    else go.template operator()<8>();
  }
}

inline void LaunchBf16LinearView(const uint16_t* W, const ::crucible::huff_bf16::Bf16HuffmanDeviceView& huff,
                                 int O, int I, const void* x_ptr, int ldx, float* y, int ldy,
                                 const float* post, int R, bool half_x, bool residual,
                                 hipStream_t stream = nullptr, bool allow_square_fp16_r8 = false,
                                 bool exact_decode = false, uint16_t* unpack_scratch = nullptr,
                                 size_t unpack_cap_elems = 0, bool bulk_prefill = false) {
  if (R <= 0) return;
  const ::crucible::Bf16LinearPath path = ::crucible::SelectBf16LinearPath(R, I, residual, exact_decode, bulk_prefill);
  const bool want_wmma = (path == ::crucible::Bf16LinearPath::kWmma128 || path == ::crucible::Bf16LinearPath::kWmma64);
  const ::crucible::Bf16LinearViewAction action = ::crucible::SelectBf16LinearViewAction(
      W != nullptr, huff.Valid(), want_wmma, O, I, unpack_scratch != nullptr, unpack_cap_elems);
  if (action == ::crucible::Bf16LinearViewAction::kRawLinear) {
    LaunchBf16Linear(W, O, I, x_ptr, ldx, y, ldy, post, R, half_x, residual, stream, allow_square_fp16_r8,
                     exact_decode, bulk_prefill);
    return;
  }
  if (action == ::crucible::Bf16LinearViewAction::kUnpackThenWmma) {
    ::crucible::huff_bf16::LaunchBf16HuffmanUnpack(huff, unpack_scratch, stream);
    LaunchBf16Linear(unpack_scratch, O, I, x_ptr, ldx, y, ldy, post, R, half_x, residual, stream,
                     allow_square_fp16_r8, exact_decode, bulk_prefill);
    return;
  }
  ::crucible::huff_bf16::LaunchBf16HuffmanGemv(huff, x_ptr, ldx, y, ldy, post, R, half_x, residual, kHidden, kStreams,
                                               R > 4, stream);
}

inline void LaunchBf16DraftLinearView(const uint16_t* W, const ::crucible::huff_bf16::Bf16HuffmanDeviceView& huff,
                                      const int* sel, int O_draft, const float* x, int ldx, float* y, int ldy,
                                      int R, bool individual, hipStream_t stream = nullptr) {
  if (R <= 0) return;
  if (huff.Valid()) {
    ::crucible::huff_bf16::LaunchBf16HuffmanDraftLinear(huff, sel, O_draft, x, ldx, y, ldy, R, individual, stream);
    return;
  }
  LaunchBf16DraftLinear(W, sel, O_draft, x, ldx, y, ldy, R, individual, stream);
}

// ---- Fused Shared-Expert Down (BF16 Huffman-in-LDS [2048, 512], rows_per_sb = 8) + MoE Combine ---
template <int R_MAX, bool ABLATE, bool DYN_K = false>
__global__ void __launch_bounds__(128) Bf16HuffmanSharedDownCombineKernel(
    ::crucible::huff_bf16::Bf16HuffmanDeviceView sd_huff, const float* __restrict__ sh_mid,
    const float* __restrict__ routed_dn, const int* __restrict__ slot_map, const float* __restrict__ wts,
    const float* __restrict__ post, float* __restrict__ out, int ldo, int R, float* __restrict__ ys = nullptr,
    int top_k = kTopK) {
  static_assert(kMoeInter == 512);
  constexpr bool kExact = (R_MAX <= 4);
  __shared__ uint32_t lds_lut[::crucible::huff_bf16::kBf16LutEntries];
  for (int i = threadIdx.x; i < ::crucible::huff_bf16::kBf16LutEntries; i += blockDim.x) lds_lut[i] = sd_huff.lut_u32[i];
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int sb = blockIdx.x * 4 + wave;
  if (sb >= sd_huff.num_superblocks) return;

  const uint32_t w0 = __builtin_amdgcn_readfirstlane(sd_huff.sb_word_off[sb]);
  ::crucible::huff_bf16::WaveBitReader br;
  br.Init(sd_huff.huff_words, sd_huff.huff_total_bytes, w0, lane);

  const int row0 = sb * sd_huff.rows_per_sb;
  const int row_end = (row0 + sd_huff.rows_per_sb < kHidden) ? (row0 + sd_huff.rows_per_sb) : kHidden;

  for (int d = row0; d < row_end; ++d) {
    float acc[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

    const uint32_t* sm_row = sd_huff.sm_u32x2 + static_cast<size_t>(d) * 2 * 64;
    for (int g = 0; g < 2; ++g) {
      const ::crucible::huff_bf16::U32x2 sm2 =
          ::crucible::huff_bf16::LoadSmU32x2NT(sm_row + (static_cast<size_t>(g) * 32 + lane) * 2);
      const int k_base = g * 256 + lane * 8;
      br.Refill();
      {
        const float w0v = ::crucible::huff_bf16::ReconstructBf16F32<0x00000404u>(sm2.x, br.NextEntryS1(lds_lut));
        const float w1v = ::crucible::huff_bf16::ReconstructBf16F32<0x01010404u>(sm2.x, br.NextEntryS1(lds_lut));
        ::crucible::huff_bf16::AccumPair<R_MAX, false, kExact>(w0v, w1v, sh_mid, kMoeInter, k_base + 0, R, acc);
      }
      br.Refill();
      {
        const float w2v = ::crucible::huff_bf16::ReconstructBf16F32<0x02020404u>(sm2.x, br.NextEntryS1(lds_lut));
        const float w3v = ::crucible::huff_bf16::ReconstructBf16F32<0x03030404u>(sm2.x, br.NextEntryS1(lds_lut));
        ::crucible::huff_bf16::AccumPair<R_MAX, false, kExact>(w2v, w3v, sh_mid, kMoeInter, k_base + 2, R, acc);
      }
      br.Refill();
      {
        const float w4v = ::crucible::huff_bf16::ReconstructBf16F32<0x00000404u>(sm2.y, br.NextEntryS1(lds_lut));
        const float w5v = ::crucible::huff_bf16::ReconstructBf16F32<0x01010404u>(sm2.y, br.NextEntryS1(lds_lut));
        ::crucible::huff_bf16::AccumPair<R_MAX, false, kExact>(w4v, w5v, sh_mid, kMoeInter, k_base + 4, R, acc);
      }
      br.Refill();
      {
        const float w6v = ::crucible::huff_bf16::ReconstructBf16F32<0x02020404u>(sm2.y, br.NextEntryS1(lds_lut));
        const float w7v = ::crucible::huff_bf16::ReconstructBf16F32<0x03030404u>(sm2.y, br.NextEntryS1(lds_lut));
        ::crucible::huff_bf16::AccumPair<R_MAX, false, kExact>(w6v, w7v, sh_mid, kMoeInter, k_base + 6, R, acc);
      }
    }

    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (!kExact) {
        if (r >= R) break;
      }
      const float sh_dn = WaveSum(acc[r]);
      if (lane == 0) {
        float sum;
        if constexpr (!DYN_K) {
          const float* wr = wts + static_cast<size_t>(r) * kSlots;
          sum = wr[kTopK] * sh_dn;
#pragma unroll
          for (int k = 0; k < kTopK; ++k) {
            const int idx = slot_map[static_cast<size_t>(r) * kTopK + k];
            sum = fmaf(wr[k], routed_dn[static_cast<size_t>(idx) * kHidden + d], sum);
          }
        } else {
          const float* wr = wts + static_cast<size_t>(r) * (top_k + 1);
          sum = wr[top_k] * sh_dn;
          for (int k = 0; k < top_k; ++k) {
            const int idx = slot_map[static_cast<size_t>(r) * top_k + k];
            sum = fmaf(wr[k], routed_dn[static_cast<size_t>(idx) * kHidden + d], sum);
          }
        }
        if constexpr (ABLATE) {
          out[static_cast<size_t>(r) * ldo + d] = sum;
          if (ys) ys[static_cast<size_t>(r) * kHidden + d] = sh_dn;
        } else {
          const float* pr = post + static_cast<size_t>(r) * kStreams;
#pragma unroll
          for (int s = 0; s < kStreams; ++s) out[static_cast<size_t>(r) * ldo + s * kHidden + d] += pr[s] * sum;
        }
      }
    }
  }
}

inline void LaunchFp8MoeSharedDownCombineView(const uint16_t* Wsd,
                                              const ::crucible::huff_bf16::Bf16HuffmanDeviceView& sd_huff,
                                              const float* sh_mid, const float* routed_dn, const int* slot_map,
                                              const float* wts, const float* post, float* out, int ldo, int R,
                                              bool ablate, float* ys = nullptr, hipStream_t stream = nullptr,
                                              int top_k = kTopK) {
  if (!sd_huff.Valid()) {
    LaunchFp8MoeSharedDownCombine(Wsd, sh_mid, routed_dn, slot_map, wts, post, out, ldo, R, ablate, ys, stream, top_k);
    return;
  }
  const int blocks = (sd_huff.num_superblocks + 3) / 4;
  const bool dyn_k = (top_k != kTopK);
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = (R - r0 < 8) ? (R - r0) : 8;
    const float* sm = sh_mid + static_cast<size_t>(r0) * kMoeInter;
    const int* smap = slot_map + static_cast<size_t>(r0) * top_k;
    const float* wr = wts + static_cast<size_t>(r0) * (top_k + 1);
    const float* pr = post ? post + static_cast<size_t>(r0) * kStreams : nullptr;
    float* outr = out + static_cast<size_t>(r0) * ldo;
    float* ysr = ys ? ys + static_cast<size_t>(r0) * kHidden : nullptr;
    auto go = [&]<int RM>() {
      if (!dyn_k) {
        if (ablate)
          Bf16HuffmanSharedDownCombineKernel<RM, true, false><<<blocks, 128, 0, stream>>>(
              sd_huff, sm, routed_dn, smap, wr, nullptr, outr, ldo, n, ysr);
        else
          Bf16HuffmanSharedDownCombineKernel<RM, false, false><<<blocks, 128, 0, stream>>>(
              sd_huff, sm, routed_dn, smap, wr, pr, outr, ldo, n);
      } else {
        if (ablate)
          Bf16HuffmanSharedDownCombineKernel<RM, true, true><<<blocks, 128, 0, stream>>>(
              sd_huff, sm, routed_dn, smap, wr, nullptr, outr, ldo, n, ysr, top_k);
        else
          Bf16HuffmanSharedDownCombineKernel<RM, false, true><<<blocks, 128, 0, stream>>>(
              sd_huff, sm, routed_dn, smap, wr, pr, outr, ldo, n, nullptr, top_k);
      }
    };
    if (n == 1) go.template operator()<1>();
    else if (n == 2) go.template operator()<2>();
    else if (n == 3) go.template operator()<3>();
    else if (n == 4) go.template operator()<4>();
    else go.template operator()<8>();
  }
}

// ---- Split-4 FP16 MoE Router GEMV ([257, 2048], 129 blocks vs 33 in DenseGemvKernel) -----------
template <int R_MAX>
__global__ void __launch_bounds__(256) F16RouterSplit4Kernel(const __half* __restrict__ W, int O,
                                                             const float* __restrict__ x, int ldx,
                                                             float* __restrict__ y, int ldy, int R) {
  static_assert(kHidden == 2048);
  constexpr bool kExact = (R_MAX <= 4);
  // Consecutive blocks process the same weights for different eight-row slices.
  if constexpr (!kExact) {
    const int first = int(blockIdx.x) * R_MAX;
    x += size_t(first) * ldx;
    y += size_t(first) * ldy;
    R = min(R_MAX, R - first);
  }
  __shared__ union {
    uint4 xs[R_MAX][256];
    float partial[2][4][R_MAX];
  } smem;

  if constexpr (kExact) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) smem.xs[r][threadIdx.x] = Float8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
  } else {
    for (int r = 0; r < R; ++r) smem.xs[r][threadIdx.x] = Float8ToHalfU4(x + (size_t)r * ldx + threadIdx.x * 8);
  }
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >> 2;  // 0..1
  const int q_id = wave & 3;         // 0..3 (512 elems each)
  const int o = (kExact ? blockIdx.x : blockIdx.y) * 2 + row_in_blk;
  const bool active = (o < O);

  float acc[R_MAX];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) acc[r] = 0.f;

  if (active) {
    const int k_base = q_id * 512;
    const __half* w_row = W + (size_t)o * kHidden + k_base + lane * 8;
    const uint4 w0 = LoadNT(reinterpret_cast<const uint4*>(w_row));
    const uint4 w1 = LoadNT(reinterpret_cast<const uint4*>(w_row + 256));
    auto accum_f16 = [&](const uint4 w4, int local_k) {
      const __half* wh = reinterpret_cast<const __half*>(&w4);
      float wf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) wf[i] = __half2float(wh[i]);
#pragma unroll
      for (int r = 0; r < R_MAX; ++r) {
        if constexpr (!kExact) {
          if (r >= R) break;
        }
        const uint4 x4 = smem.xs[r][(local_k >> 3) + lane];
        const __half* xh = reinterpret_cast<const __half*>(&x4);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[r] = fmaf(wf[i], __half2float(xh[i]), acc[r]);
      }
    };
    accum_f16(w0, k_base);
    accum_f16(w1, k_base + 256);
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (!kExact) {
        if (r >= R) break;
      }
      acc[r] = WaveSum(acc[r]);
    }
  }
  __syncthreads();
  if (active && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (!kExact) {
        if (r >= R) break;
      }
      smem.partial[row_in_blk][q_id][r] = acc[r];
    }
  }
  __syncthreads();
  if (active && q_id == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      if constexpr (!kExact) {
        if (r >= R) break;
      }
      const float v = (smem.partial[row_in_blk][0][r] + smem.partial[row_in_blk][1][r]) +
                      (smem.partial[row_in_blk][2][r] + smem.partial[row_in_blk][3][r]);
      y[(size_t)r * ldy + o] = v;
    }
  }
}

inline void LaunchF16RouterSplit4(const __half* W, int O, const float* x, int ldx, float* y, int ldy, int R,
                                  hipStream_t stream = nullptr) {
  const int blocks = (O + 1) / 2;
  if (R <= 0) return;
  if (R == 1) F16RouterSplit4Kernel<1><<<blocks, 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 2) F16RouterSplit4Kernel<2><<<blocks, 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 3) F16RouterSplit4Kernel<3><<<blocks, 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else if (R == 4) F16RouterSplit4Kernel<4><<<blocks, 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
  else F16RouterSplit4Kernel<8><<<dim3((R + 7) / 8, blocks), 256, 0, stream>>>(W, O, x, ldx, y, ldy, R);
}

#endif  // !defined(MODULAR_SKIP_SHARED_GLOBALS)

}  // namespace crucible::qwen4
