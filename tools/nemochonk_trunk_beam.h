// SPDX-License-Identifier: Apache-2.0
// Wave32 port of tools/quantize_qwen4_mtp_exl3.py's mul1 fragment, beam and pack primitives.
// See NOTICE for the MIT ExLlamaV3 format reference. No Python or CUDA extension required.
#pragma once
#include "../engine/exl3/host_exl3.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocprim/block/block_sort.hpp>

namespace crucible::nemochonk::trunk {
// Eight waves own a 16x16 tile. Fragment order interleaves four input pairs and two columns.
inline constexpr int kBeam = 64, kThreads = 256;
__host__ __device__ constexpr int Row(int p) { return ((p >> 2) & 6) + (p & 1) + ((p & 2) << 2); }
__host__ __device__ constexpr int Col(int p) { return (p >> 5) + ((p & 4) << 1); }
__host__ __device__ constexpr int Fragment(int r, int c) {
  return (c & 7) * 32 + (r & 6) * 4 + (c >> 3) * 4 + ((r & 8) >> 2) + (r & 1);
}
template<int K> __host__ __device__ constexpr int Bits(int end) {
  return K == 35 ? 3 * end + end / 2 : K * end;
}
__device__ inline float Code(uint32_t state) {
  uint32_t p = (state & 65535u) * kMul1;
  uint32_t sum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
  return __half2float(__float2half_rn(fmaf(float(1024 + sum), __half2float(__ushort_as_half(0x1eee)),
                                           __half2float(__ushort_as_half(0xc931)))));
}
__device__ inline float WaveMin(float f) {
#pragma unroll
  for (int s = 16; s; s >>= 1) f = fminf(f, __shfl_xor(f, s));
  return f;
}

// Scale search samples a wrapped diagonal. The regular pass visits one input block per launch.
template<int K, bool Sample = false>
__global__ void Beam(const float* y, const float* original, const float* metric, int outputs,
                     float* q, float* error, uint32_t* trellis, int input_blocks = 0,
                     const float* scales = nullptr, float* loss = nullptr) {
  constexpr int words = TileDwords(K);
  int lane = threadIdx.x, b = blockIdx.x;
  int base = 16 * b;
  float scale = 1;
  if constexpr (Sample) {
    base = 16 * ((b * 37) % (outputs / 16)) + 16 * outputs * ((b * (input_blocks - 1)) / 15);
    scale = scales[blockIdx.y];
  }
  __shared__ float target[256];
  constexpr int groups = K == 3 ? 2 : 4;
  using Sort = rocprim::block_sort<uint64_t, kThreads, groups, rocprim::empty_type,
                                   rocprim::block_sort_algorithm::bitonic_sort>;
  __shared__ typename Sort::storage_type storage;
  __shared__ uint16_t path[256][kBeam];
  __shared__ uint8_t parent[256][kBeam];
  __shared__ int state[kBeam];
  __shared__ float cost[kBeam];
  __shared__ int seed;
  target[lane] = y[base + Row(lane) * outputs + Col(lane)] * scale;
  if (lane < kBeam) {
    state[lane] = 0;
    cost[lane] = lane == 0 ? 0.f : INFINITY;
  }
  if (!lane) seed = 0;
  __syncthreads();

  // Warm up on the last 16 weights. Fix the last 16 bits of the real pass to close the ring.
  for (int step = -16; step < 256; ++step) {
    if (!step) {
      if (!lane) seed = state[0];
      if (lane < kBeam) cost[lane] = lane == 0 ? 0.f : INFINITY;
      __syncthreads();
    }
    int p = step & 255, width = Bits<K>(p + 1) - Bits<K>(p);
    int rem = Bits<K>(256) - Bits<K>(step + 1);
    int fixed = step < 0 ? 0 : min(width, max(0, 16 - rem));
    int mask = (1 << fixed) - 1;
    int source = lane % kBeam, s = state[source];
    float prev = cost[source];
    int low = (seed >> (rem & 15)) & mask;
    // Sort nonnegative FP32 costs without dropping mantissa bits. Break ties by parent and state.
    uint64_t candidate[groups];
    constexpr int eval_groups = K == 5 ? 8 : groups;
#pragma unroll
    for (int j = 0; j < groups; ++j) {
      int symbol = lane / kBeam + 4 * j, next = ((s << width) | symbol) & 65535;
      float err = Code(next) - target[p];
      float value = ((symbol & mask) == low && symbol < (1 << width)) ? fmaf(err, err, prev) : INFINITY;
      candidate[j] = (uint64_t(__float_as_uint(value)) << 32) | (source << 16) | next;
    }
    if constexpr (eval_groups > groups) {
#pragma unroll
      for (int j = groups; j < eval_groups; ++j) {
        int symbol = lane / kBeam + 4 * j, next = ((s << width) | symbol) & 65535;
        float err = Code(next) - target[p];
        float value = ((symbol & mask) == low && symbol < (1 << width)) ? fmaf(err, err, prev) : INFINITY;
        uint64_t cand = (uint64_t(__float_as_uint(value)) << 32) | (source << 16) | next;
        int worst = 0;
#pragma unroll
        for (int g = 1; g < groups; ++g) if (candidate[g] > candidate[worst]) worst = g;
        if (cand < candidate[worst]) candidate[worst] = cand;
      }
    }
    Sort().sort(candidate, storage);
    if (lane < kBeam / groups) {
#pragma unroll
      for (int j = 0; j < groups; ++j) {
        int rank = lane * groups + j;
        auto key = candidate[j];
        state[rank] = key & 65535;
        cost[rank] = __uint_as_float(key >> 32);
        if (step >= 0) {
          path[p][rank] = uint16_t(key);
          parent[p][rank] = uint8_t(key >> 16);
        }
      }
    }
    __syncthreads();
  }
  // Finish every read of a row before replacing it with the traced paths.
  int cursor = lane % kBeam;
  for (int p = 255; p >= 0; --p) {
    uint16_t symbol = path[p][cursor];
    cursor = parent[p][cursor];
    __syncthreads();
    if (lane < kBeam) path[p][lane] = symbol;
  }
  __syncthreads();
  // Four lanes per closed path. Rescore with tr((Y-Q)^T D (Y-Q)) before feedback.
  int slot = lane / 4;
  float score = 0;
  for (int col = lane % 4; col < 16; col += 4) {
    float e[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      int p = Fragment(r, col);
      e[r] = target[p] - Code(path[p][slot]);
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      float weighted = e[r];
      if (metric) {
        weighted = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) weighted = fmaf(metric[r * 16 + j], e[j], weighted);
      }
      score = fmaf(e[r], weighted, score);
    }
  }
  score += __shfl_xor(score, 1);
  score += __shfl_xor(score, 2);
  if (lane % 4 == 0) cost[slot] = score;
  __syncthreads();
  if (lane < 32) {
    int a = cost[lane] < cost[lane + 32] ? lane : lane + 32;
    float minimum = WaveMin(cost[a]);
    int winner = __ffs(static_cast<int>(__ballot(cost[a] == minimum))) - 1;
    int best = __shfl(a, winner);
    if (!lane) seed = best;
  }
  __syncthreads();
  int chosen = seed;
  float minimum = cost[chosen];
  if constexpr (Sample) {
    if (!lane) loss[blockIdx.y * 16 + b] = minimum / (scale * scale);
    return;
  }
  // Pack MSB first. A symbol can straddle a dword; the circular state is not stored separately.
  if (lane < words) {
    uint32_t word = 0;
    int first = lane * 32;
    int p0 = first * 8 / words;
    for (int p = p0; p < 256 && Bits<K>(p) < first + 32; ++p) {
      int end = Bits<K>(p + 1), width = end - Bits<K>(p), shift = first + 32 - end;
      if (end <= first) continue;
      uint32_t sym = path[p][chosen] & ((1u << width) - 1);
      word |= shift < 0 ? sym >> (-shift) : sym << shift;
    }
    trellis[b * words + lane] = word;
  }
  int i = base + Row(lane) * outputs + Col(lane);
  float v = Code(path[lane][chosen]);
  q[i] = v;
  error[i] = original[i] - v;
}
}  // namespace crucible::nemochonk::trunk
