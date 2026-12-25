// SPDX-License-Identifier: Apache-2.0
// Expert routes and expert inputs of a prompt pass, with one wave for each token row (gfx1151).
//
// gpu::RouteAndPrepare gives a row to 16 waves. They meet at 20 barriers, and 511 threads wait while one computes the
// ten mixture weights. Here a wave holds the 512 scores of its row in registers. It also writes the BF16 inputs of the
// experts directly, not FP32 values that a second kernel packs. The routes, their order, the weights and the inputs
// have the bits of gpu::RouteAndPrepare and TokenRows.
#pragma once

#include "panel.h"

namespace crucible::nemochonk::kernels::native_route {

constexpr int kExperts = linear::kExperts, kTop = linear::kTop, kLatent = w2::kOut;

__device__ __forceinline__ float Logistic(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float WaveMax(float v) {
#pragma unroll
  for (int d = 16; d; d /= 2) v = fmaxf(v, __shfl_xor(v, d, 32));
  return v;
}

__device__ __forceinline__ unsigned WaveMin(unsigned v) {
#pragma unroll
  for (int d = 16; d; d /= 2) v = min(v, __shfl_xor(v, d, 32));
  return v;
}

// A lane reads four adjacent floats of each block of 128.
constexpr int kBlock = 128, kEach = 4;

// The input of the experts: BF16 with one power-of-two scale for each 32 columns, as linear::InputValue<false>.
__device__ __forceinline__ void StoreInputs(const U32x4 (&x)[kLatent / kBlock], uint16_t* y, int lane) {
#pragma unroll
  for (int b = 0; b < kLatent / kBlock; ++b) {
    uint16_t v[kEach];
    int peak = 0;
#pragma unroll
    for (int z = 0; z < kEach; ++z) {
      v[z] = format::Bfloat(__uint_as_float(x[b][z]));
      peak = max(peak, int(v[z] & 0x7fff));
    }
#pragma unroll
    for (int d = 4; d; d /= 2) peak = max(peak, __shfl_xor(peak, d, 32));
#pragma unroll
    for (int z = 0; z < kEach; ++z) v[z] = linear::PrepareAtPeak(v[z], peak);
    *reinterpret_cast<uint64_t*>(y + b * kBlock + lane * kEach) =
        uint64_t(v[2] | uint32_t(v[3]) << 16) << 32 | (v[0] | uint32_t(v[1]) << 16);
  }
}

static __global__ void __launch_bounds__(128)
    RouteRows(const float* __restrict__ logits, const float* __restrict__ bias, const float* __restrict__ down,
              int* __restrict__ ids, float* __restrict__ weights, uint16_t* __restrict__ inputs, int rows) {
  constexpr int kScores = kExperts / 32, kBlocks = kExperts / kBlock;
  static_assert(kLatent % kBlock == 0 && kExperts % kBlock == 0 && kTop <= 32);
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  logits += size_t(row) * kExperts;
  down += size_t(row) * kLatent;
  U32x4 x[kLatent / kBlock], raw[kBlocks], offset[kBlocks];
#pragma unroll
  for (int b = 0; b < kLatent / kBlock; ++b) x[b] = reinterpret_cast<const U32x4*>(down)[b * 32 + lane];
#pragma unroll
  for (int b = 0; b < kBlocks; ++b) {
    raw[b] = reinterpret_cast<const U32x4*>(logits)[b * 32 + lane];
    offset[b] = reinterpret_cast<const U32x4*>(bias)[b * 32 + lane];
  }
  StoreInputs(x, inputs + size_t(row) * kLatent, lane);

  float score[kScores];
#pragma unroll
  for (int i = 0; i < kScores; ++i) {
    score[i] = Logistic(__uint_as_float(raw[i / kEach][i % kEach])) +
               __uint_as_float(offset[i / kEach][i % kEach]);
    if (isnan(score[i])) score[i] = -INFINITY;
  }
  // Each rank takes the highest score. The smallest ID wins a tie.
  unsigned own = 0;
#pragma unroll 1
  for (int rank = 0; rank < kTop; ++rank) {
    float best = score[0];
    unsigned at = 0;
#pragma unroll
    for (int i = 1; i < kScores; ++i) {
      const bool higher = score[i] > best;
      best = higher ? score[i] : best;
      at = higher ? unsigned(i) : at;
    }
    const unsigned mine = at / kEach * kBlock + unsigned(lane) * kEach + at % kEach;
    const unsigned winner = WaveMin(best == WaveMax(best) ? mine : ~0u);
    if (lane == rank) own = winner;
    const unsigned taken = winner == mine ? at : ~0u;
#pragma unroll
    for (int i = 0; i < kScores; ++i) score[i] = taken == unsigned(i) ? -INFINITY : score[i];
  }
  // The mixture weights do not include the bias. The sum keeps the order of the ranks.
  const float value = lane < kTop ? Logistic(logits[own]) : 0.f;
  float sum = 0;
#pragma unroll
  for (int i = 0; i < kTop; ++i)
    sum += __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(value), i));
  if (lane < kTop) {
    ids[size_t(row) * kTop + lane] = int(own);
    weights[size_t(row) * kTop + lane] = value / sum * 3.16f;
  }
}

// ids and weights: ten for each row. inputs: the token rows of ExpertFirstLaunch.
inline hipError_t Launch(const float* logits, const float* bias, const float* down, int* ids, float* weights,
                         uint16_t* inputs, int rows, hipStream_t stream = nullptr) {
  if (!logits || !bias || !down || !ids || !weights || !inputs || rows < 1) return hipErrorInvalidValue;
  RouteRows<<<(rows + 3) / 4, 128, 0, stream>>>(logits, bias, down, ids, weights, inputs, rows);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_route
