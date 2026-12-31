// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_window.h"
#include "ops.h"
#include "flash_schema.h"
#include "../../gfx1151/cache_hints.h"
#include "../../gfx1151/common.h"

namespace crucible::nemochonk::flash {
// The unquantized gates, indexer and decay projections in both packs are
// FP16, not BF16. Keep FP32 accumulators and the wave32 reduction order.
static __global__ void __launch_bounds__(128) HalfProjection(
    float* y, const float* x, const __half* w, int in, int out) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= out) return;
  x += size_t(blockIdx.y) * in;
  y += size_t(blockIdx.y) * out;
  float sum = 0;
  for (int i = lane; i < in; i += 32) sum = fmaf(RoundBf(x[i]), __half2float(w[size_t(row) * in + i]), sum);
  for (int d = 16; d; d /= 2) sum += __shfl_xor(sum, d, 32);
  if (!lane) y[row] = sum;
}

// Coalesced 128-bit streaming weight loads (kCacheSlcDlc) with a wave-private LDS transpose and
// shared BF16-rounded inputs. For wide outputs and at most 8 rows. Keeps the lane-strided FP32 FMA
// and wave32 XOR reduction order of HalfProjection (0 ULP).
template <int R, int kWaves>
static __global__ void __launch_bounds__(kWaves * 32) HalfStreamKernel(
    float* y0, const float* x0, const __half* w, int out, int rows0) {
  constexpr int kThreads = kWaves * 32;
  constexpr int kTile = 256;
  static_assert(kDim % kTile == 0);
  const int t = threadIdx.x, wave = t >> 5, lane = t & 31;
  const int col = int(blockIdx.x) * kWaves + wave, row0 = int(blockIdx.y) * R, rows = min(R, rows0 - row0);
  const float* x = x0 + size_t(row0) * kDim;
  float* y = y0 + size_t(row0) * out;
  const bool active = col < out;
  const auto w_rs = StreamRsrc(reinterpret_cast<const uint32_t*>(w + size_t(active ? col : 0) * kDim), uint32_t(kDim * 2));

  __shared__ float sx[R][kTile];
  __shared__ uint16_t sw[kWaves][kTile];

  auto load_x = [&](int base) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const size_t xr = size_t(min(r, rows - 1)) * kDim + base;
#pragma unroll
      for (int i = t; i < kTile; i += kThreads) sx[r][i] = RoundBf(x[xr + i]);
    }
  };

  float acc[R] = {};
  U32x4 cur_w = active ? LoadB128<kCacheSlcDlc>(w_rs, uint32_t(lane * 16), 0u) : U32x4{};
  load_x(0);
  __syncthreads();

  for (int base = 0; base < kDim; base += kTile) {
    U32x4 next_w{};
    if (active && base + kTile < kDim)
      next_w = LoadB128<kCacheSlcDlc>(w_rs, uint32_t(lane * 16), uint32_t((base + kTile) * 2));
    if (active) {
      reinterpret_cast<U32x4*>(sw[wave])[lane] = cur_w;
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
      __builtin_amdgcn_wave_barrier();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
#pragma unroll
      for (int s = 0; s < kTile / 32; ++s) {
        const float wv = __half2float(__ushort_as_half(sw[wave][s * 32 + lane]));
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = fmaf(sx[r][s * 32 + lane], wv, acc[r]);
      }
    }
    if (base + kTile < kDim) {
      __syncthreads();
      load_x(base + kTile);
      __syncthreads();
      cur_w = next_w;
    }
  }

  if (!active) return;
#pragma unroll
  for (int d = 16; d; d >>= 1) {
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] += __shfl_xor(acc[r], d, 32);
  }
  if (lane) return;
#pragma unroll
  for (int r = 0; r < R; ++r)
    if (r < rows) y[size_t(r) * out + col] = acc[r];
}

// Exact tile of 16 rows and 8 outputs. Each wave owns two rows. Few outputs make load latency the
// limit, so one step covers 256 inputs and the next step loads into registers during the products.
// The lane-strided FP32 FMA and XOR reduction order is that of HalfProjection (0 ULP).
inline constexpr int kHalfStep = 256;

template <bool Pair>
static __global__ void __launch_bounds__(256) HalfTileKernel(
    float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
    const float* x, int in, int rows) {
  constexpr int kRowTile = 16, kCols = 8, kWaveRows = 2;
  __shared__ U32x4 sx[kRowTile][kHalfStep / 4];
  __shared__ U32x4 sw[kCols][kHalfStep / 8];
  const int t = int(threadIdx.x), lane = t & 31, wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const int first = int(blockIdx.y) * kRowTile, total = Pair ? out0 + out1 : out0;
  const int col0 = int(blockIdx.x) * kCols, wc = col0 + wave;
  const float* xp = x + size_t(min(first + (t >> 4), rows - 1)) * in + (t & 15) * 16;
  const bool ok = wc < total, second = Pair && wc >= out0;
  const __half* wp = (second ? w1 : w0) + (ok ? size_t(second ? wc - out0 : wc) * in : 0);
  const auto rsrc = StreamRsrc(reinterpret_cast<const uint32_t*>(wp), uint32_t(in * 2));
  U32x4 nx[4], nw;
  auto load = [&](int base) {
    nw = LoadB128<kCacheSlcDlc>(rsrc, uint32_t(lane * 16), uint32_t(base * 2));
#pragma unroll
    for (int i = 0; i < 4; ++i) __builtin_memcpy(&nx[i], xp + base + i * 4, 16);
  };
  const auto* weights = reinterpret_cast<const __half(*)[kHalfStep]>(sw);
  const auto* values = reinterpret_cast<const float(*)[kHalfStep]>(sx) + wave * kWaveRows;
  float acc[kWaveRows][kCols] = {};
  load(0);
#pragma unroll 1
  for (int base = 0; base < in; base += kHalfStep) {
    sw[wave][lane] = nw;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float v[4];
      __builtin_memcpy(v, &nx[i], sizeof(v));
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = RoundBf(v[j]);
      __builtin_memcpy(&sx[t >> 4][(t & 15) * 4 + i], v, sizeof(v));
    }
    if (base + kHalfStep < in) load(base + kHalfStep);
    window::LocalBarrier();
#pragma unroll
    for (int i = lane; i < kHalfStep; i += 32) {
      float wv[kCols];
#pragma unroll
      for (int c = 0; c < kCols; ++c) wv[c] = __half2float(weights[c][i]);
#pragma unroll
      for (int r = 0; r < kWaveRows; ++r) {
        const float xv = values[r][i];
#pragma unroll
        for (int c = 0; c < kCols; ++c) acc[r][c] = fmaf(xv, wv[c], acc[r][c]);
      }
    }
    window::LocalBarrier();
  }
#pragma unroll
  for (int r = 0; r < kWaveRows; ++r) {
    const int row = first + wave * kWaveRows + r;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      float s = acc[r][c];
#pragma unroll
      for (int d = 16; d; d >>= 1) s += __shfl_xor(s, d, 32);
      const int col = col0 + c;
      if (lane || row >= rows || col >= total) continue;
      const bool sec = Pair && col >= out0;
      (sec ? y1 : y0)[size_t(row) * (sec ? out1 : out0) + (sec ? col - out0 : col)] = s;
    }
  }
}

template <bool Pair>
inline void LaunchHalfTile(float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
                           const float* x, int in, int rows) {
  const int total = Pair ? out0 + out1 : out0;
  HalfTileKernel<Pair><<<dim3((total + 7) / 8, (rows + 15) / 16), 256>>>(y0, w0, out0, y1, w1, out1, x, in, rows);
  HIP_OK(hipGetLastError());
}

using Half16Vec = _Float16 __attribute__((ext_vector_type(16)));
using Float8Vec = float __attribute__((ext_vector_type(8)));
using Bf16Vec = short __attribute__((ext_vector_type(16)));

__device__ __forceinline__ uint16_t EncodeBf(float x) {
  const uint32_t u = __float_as_uint(x);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// WMMA tile of M rows and N outputs for prefill panels (non-exact fast path). One step covers S inputs, and the next step
// loads into registers during the products. The accumulation order is one 16-input product at a time.
// FP16 weights use BF16-rounded inputs in FP16. kBf keeps both operands in BF16 (w0 then holds BF16 bits).
template <int M, int N, int S, bool Pair, bool kBf>
static __global__ void __launch_bounds__(M == 64 ? 128 : 256) HalfPanelKernel(
    float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
    const float* x, int in, int rows) {
  constexpr int kThreads = M == 64 ? 128 : 256, kRowWaves = kThreads / 64, kSub = S / 8;
  constexpr int kRowGroups = M / (kRowWaves * 16), kColGroups = N / 32;
  constexpr int kALoads = M * kSub / kThreads, kBLoads = N * kSub / kThreads;
  static_assert(kALoads >= 1 && kBLoads >= 1 && kRowGroups >= 1);
  __shared__ U32x4 sa[kSub][M];
  __shared__ U32x4 sb[kSub][N];
  const int t = int(threadIdx.x), lane = t & 31, wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const int r0 = (wave >> 1) * kRowGroups * 16, c0 = (wave & 1) * kColGroups * 16;
  const int row_base = int(blockIdx.y) * M, col_base = int(blockIdx.x) * N;
  const int total = Pair ? out0 + out1 : out0, span = min(M, rows - row_base), sub = (t % kSub) * 8;
  const float* ap[kALoads];
#pragma unroll
  for (int i = 0; i < kALoads; ++i)
    ap[i] = x + size_t(row_base + min((t + i * kThreads) / kSub, span - 1)) * in + sub;
  const __half* bp[kBLoads];
#pragma unroll
  for (int i = 0; i < kBLoads; ++i) {
    const int c = min(col_base + (t + i * kThreads) / kSub, total - 1);
    const bool second = Pair && c >= out0;
    bp[i] = (second ? w1 : w0) + size_t(second ? c - out0 : c) * in + sub;
  }
  U32x4 na[kALoads][2], nb[kBLoads];
  auto load = [&](int base) {
#pragma unroll
    for (int i = 0; i < kBLoads; ++i) __builtin_memcpy(&nb[i], bp[i] + base, 16);
#pragma unroll
    for (int i = 0; i < kALoads; ++i) __builtin_memcpy(&na[i], ap[i] + base, 32);
  };
  Float8Vec acc[kRowGroups][kColGroups] = {};
  load(0);
#pragma unroll 1
  for (int base = 0; base < in; base += S) {
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      float v[8];
      uint16_t h[8];
      __builtin_memcpy(v, &na[i], sizeof(v));
#pragma unroll
      for (int u = 0; u < 8; ++u)
        h[u] = kBf ? EncodeBf(v[u]) : __half_as_ushort(__float2half_rn(fminf(fmaxf(RoundBf(v[u]), -65504.f), 65504.f)));
      __builtin_memcpy(&sa[t % kSub][(t + i * kThreads) / kSub], h, sizeof(h));
    }
#pragma unroll
    for (int i = 0; i < kBLoads; ++i) sb[t % kSub][(t + i * kThreads) / kSub] = nb[i];
    if (base + S < in) load(base + S);
    window::LocalBarrier();
#pragma unroll
    for (int p = 0; p < kSub; p += 2) {
      U32x4 b[kColGroups][2];
#pragma unroll
      for (int c = 0; c < kColGroups; ++c) {
        b[c][0] = sb[p][c0 + c * 16 + (lane & 15)];
        b[c][1] = sb[p + 1][c0 + c * 16 + (lane & 15)];
      }
#pragma unroll
      for (int g = 0; g < kRowGroups; ++g) {
        const int row = r0 + 16 * g + (lane & 15);
        const U32x4 a[2] = {sa[p][row], sa[p + 1][row]};
#pragma unroll
        for (int c = 0; c < kColGroups; ++c) {
          if constexpr (kBf)
            acc[g][c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                __builtin_bit_cast(Bf16Vec, a), __builtin_bit_cast(Bf16Vec, b[c]), acc[g][c]);
          else
            acc[g][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                __builtin_bit_cast(Half16Vec, a), __builtin_bit_cast(Half16Vec, b[c]), acc[g][c]);
        }
      }
    }
    window::LocalBarrier();
  }
#pragma unroll
  for (int i = 0; i < kRowGroups * 8; ++i) {
    const int r = r0 + 2 * i + (lane >> 4);
    if (r >= span) continue;
    const size_t row = size_t(row_base + r);
#pragma unroll
    for (int c = 0; c < kColGroups; ++c) {
      const int col = col_base + c0 + c * 16 + (lane & 15);
      if (col >= total) continue;
      const bool sec = Pair && col >= out0;
      (sec ? y1 : y0)[row * (sec ? out1 : out0) + (sec ? col - out0 : col)] = acc[i >> 3][c][i & 7];
    }
  }
}

template <int M, int N, int S, bool Pair, bool kBf>
inline void LaunchHalfPanel(float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
                            const float* x, int in, int rows) {
  HalfPanelKernel<M, N, S, Pair, kBf><<<dim3((out0 + out1 + N - 1) / N, (rows + M - 1) / M), M == 64 ? 128 : 256>>>(
      y0, w0, out0, y1, w1, out1, x, in, rows);
  HIP_OK(hipGetLastError());
}

// FP16 panel path. Small panels take narrow tiles to fill the GPU. Large ones share each read across more products.
template <bool Pair>
inline void ProjectHalfPanel(float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
                             const float* x, int in, int rows) {
  if (rows <= 128) LaunchHalfPanel<64, 32, 128, Pair, false>(y0, w0, out0, y1, w1, out1, x, in, rows);
  else if (rows >= 512 && out0 + out1 >= 1024)
    LaunchHalfPanel<256, 128, 32, Pair, false>(y0, w0, out0, y1, w1, out1, x, in, rows);
  else LaunchHalfPanel<64, 64, 128, Pair, false>(y0, w0, out0, y1, w1, out1, x, in, rows);
}

// Dense BF16 weights for prefill panels (non-exact fast path).
inline void ProjectBfPanel(float* y, const float* x, const uint16_t* w, int in, int out, int rows) {
  const auto* bits = reinterpret_cast<const __half*>(w);
  if (rows > 128 && out >= 1024) LaunchHalfPanel<256, 128, 32, false, true>(y, bits, out, nullptr, nullptr, 0, x, in, rows);
  else LaunchHalfPanel<128, 64, 64, false, true>(y, bits, out, nullptr, nullptr, 0, x, in, rows);
}

template <int R>
inline void LaunchHalfStream(float* y, const float* x, const __half* w, int out, int rows) {
  HalfStreamKernel<R, 8><<<dim3((out + 7) / 8, (rows + R - 1) / R), 256>>>(y, x, w, out, rows);
  HIP_OK(hipGetLastError());
}

inline void ProjectHalf(float* y, const float* x, const __half* w, int in, int out, int rows, bool fast = false) {
  if (fast && rows >= 32 && in % 128 == 0 && out >= 32) {
    ProjectHalfPanel<false>(y, w, out, nullptr, nullptr, 0, x, in, rows);
  } else if (in % kHalfStep == 0 && (rows > 8 || out <= 256)) {
    LaunchHalfTile<false>(y, w, out, nullptr, nullptr, 0, x, in, rows);
  } else if (in == kDim) {
    if (rows == 1) LaunchHalfStream<1>(y, x, w, out, rows);
    else if (rows == 2) LaunchHalfStream<2>(y, x, w, out, rows);
    else if (rows <= 4) LaunchHalfStream<4>(y, x, w, out, rows);
    else LaunchHalfStream<8>(y, x, w, out, rows);
  } else {
    HalfProjection<<<dim3((out + 3) / 4, rows), 128>>>(y, x, w, in, out);
    HIP_OK(hipGetLastError());
  }
}

inline void ProjectHalfPair(float* y0, const __half* w0, int out0, float* y1, const __half* w1, int out1,
                            const float* x, int rows, bool fast = false) {
  if (fast && rows >= 32) ProjectHalfPanel<true>(y0, w0, out0, y1, w1, out1, x, kDim, rows);
  else LaunchHalfTile<true>(y0, w0, out0, y1, w1, out1, x, kDim, rows);
}
}  // namespace crucible::nemochonk::flash
