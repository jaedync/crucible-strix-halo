// SPDX-License-Identifier: Apache-2.0
// FrontTile mul1. The caller owns the split plan, scratch and output mapping.
#pragma once
#include "prefill_linear.h"
#include <stdexcept>

namespace crucible::lin_fused {
// Keep the short one-row grid at four waves. More rows share the input
// transform across all eight column tiles and reuse each decoded pair.
template<int R> inline constexpr int kWaves = R == 1 ? 4 : 8;

template<int K, int R, class Store>
__global__ void __launch_bounds__(32 * kWaves<R>) FrontDecode(LinJob j, Store store) {
  constexpr int waves = kWaves<R>, parts = 8 / waves;
  constexpr int pf = R == 1 ? 8 : R <= 4 ? 4 : 2;
  extern __shared__ uint32_t xs[];
  const int item = blockIdx.x / j.S, group = item / parts;
  const GemvItem split{0, int(blockIdx.x % j.S), waves * item, waves};
  LinGemvBody<K, R, 0, true, true, kCbMul1, waves, pf>(j, split, xs, true);

  // The body ends with a block barrier. Reuse the activation buffer for
  // election. Only the last block reads partials, in ascending split order.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned* counter = j.done + group;
    xs[0] = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
            unsigned(parts * j.S - 1);
    if (xs[0]) __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  const int row = threadIdx.x / 32;
  if (xs[0] && row < R) {
    // Invalidate L0/L1 on consumer waves 1..R-1 before reading cross-workgroup partials.
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int col = 128 * group + 4 * (threadIdx.x & 31);
    float sum[4] = {};
    for (int s = 0; s < j.S; ++s) {
      const float* p = j.partial + (size_t(s) * R + row) * size_t(j.O) + col;
#pragma unroll
      for (int c = 0; c < 4; ++c) sum[c] += p[c];
    }
    float v[4];
    // Keep the five output WHT signs out of the weight loop's live registers.
    int lane = threadIdx.x & 31;
    asm volatile("" : "+v"(lane));
    LinOutLaneAt(sum, j.svh + col, v, lane);
#pragma unroll
    for (int c = 0; c < 4; ++c) store(row, col + c, v[c]);
  }
}

// Packed [I/16,R,16] input, without device job lists or allocations during capture.
static __global__ void PackInput(LinJob j) {
  const int row = blockIdx.y, c = 128 * blockIdx.x + 4 * (threadIdx.x & 31);
  float v[4];
  LinInLane<false, true>(j.src + size_t(row) * size_t(j.lds) + c, j.suh + c, v);
#pragma unroll
  for (int i = 0; i < 4; ++i) j.xh[PackedIndex(row, c + i, j.R)] = __float2half(v[i] * kHadNorm);
}

// Each wave decodes one column tile for two 16-row WMMA fragments. Stage
// one fragment at a time so the output WHT can cross column boundaries.
template<int K, class Store>
__global__ void __launch_bounds__(256) FrontPrefill(LinJob j, Store store) {
  __shared__ float stage[16 * kFusedPad];
  static_assert(8 * kGemmWaveWords <= 16 * kFusedPad);
  const int col = 128 * blockIdx.x, first = 32 * blockIdx.y;
  const Exl3GemmJob gemm{j.tiles, j.xh, nullptr, nullptr, j.I, j.O, j.R, 1, K, j.R, j.S};
  const Exl3GemmItem it{0, 0, first, col / 16};
  GemmF8 acc[2];
  PrefillWideBody<K, 2, 1, true, false, false, false, true>(gemm, it, reinterpret_cast<uint32_t*>(stage), acc);
  const int wave = threadIdx.x / 32, lane = threadIdx.x & 31;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int base = first + 16 * r;
    if (base >= j.R) break;
    __syncthreads();
#pragma unroll
    for (int z = 0; z < 8; ++z)
      stage[(2 * z + lane / 16) * kFusedPad + 16 * wave + lane % 16] = acc[r][z];
    __syncthreads();
    for (int i = wave; i < 16 && base + i < j.R; i += 8) {
      float v[4];
      LinOutLane<true>(stage + i * kFusedPad + 4 * lane, j.svh + col + 4 * lane, v);
#pragma unroll
      for (int c = 0; c < 4; ++c) store(base + i, col + 4 * lane + c, v[c]);
    }
  }
}

template<int K, int R = 1, class Store>
inline void Launch(const LinJob& j, Store store, hipStream_t stream, bool prefill = false) {
  if (prefill || j.R > 8) {
    PackInput<<<dim3(j.I / 128, j.R), 32, 0, stream>>>(j);
    HIP_OK(hipGetLastError());
    FrontPrefill<K><<<dim3(j.O / 128, (j.R + 31) / 32), 256, 0, stream>>>(j, store);
  } else if (j.R == R) {
    const size_t lds = R * (j.I / j.S) * sizeof(__half);
    const int blocks = j.S * (j.O / (16 * kWaves<R>));
    FrontDecode<K, R><<<blocks, 32 * kWaves<R>, lds, stream>>>(j, store);
  } else if constexpr (R < 8) {
    return Launch<K, R + 1>(j, store, stream, false);
  }
  HIP_OK(hipGetLastError());
}

// Decode needs partial[S,R,O] and zero-initialized done[O/128]. Prefill
// needs xh[R,I]. Scratch can overlap between calls on the same stream.
template<size_t N = 0, class Store>
inline void Apply(const LinJob& j, Store store, hipStream_t stream = nullptr, bool prefill = false) {
  constexpr int k = kFusedMul1K[N];
  if (j.K == k) {
    const bool use_prefill = prefill || j.R > 8;
    if (j.R < 1 || j.R > 65535 || j.I <= 0 || j.O <= 0 || j.O % 128 || j.S <= 0 || j.I % j.S ||
        (j.I / j.S) % 128 || j.I / j.S > 1024 || j.lds < j.I || !j.tiles || !j.suh || !j.svh ||
        !j.src || (use_prefill ? !j.xh : (!j.partial || !j.done)))
      throw std::invalid_argument("invalid fused mul1 shape");
    Launch<k>(j, store, stream, use_prefill);
  } else if constexpr (N + 1 < kFusedMul1K.size()) {
    Apply<N + 1>(j, store, stream, prefill);
  } else {
    throw std::invalid_argument("unsupported fused mul1 width");
  }
}
}  // namespace crucible::lin_fused
