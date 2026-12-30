// DSpark confidence at step t uses token t, not the winner it proposes for t+1.
// The first low confidence ends the entire prefix. Later IDs are never verified.
#pragma once
#include "gpu_kernels.h"

namespace crucible::deepseekv41 {
namespace markov_detail {
constexpr int kRank = 256;
constexpr int kCandidatesPerWave = 8;
constexpr int kWaves = 4;

struct Winner {
  float value;
  int token;
  __device__ void Consider(float x, int id) {
    if (x > value || (x == value && id < token)) {
      value = x;
      token = id;
    }
  }
};

__device__ inline bool Kept(const float* confidence, int step) {
  for (int i = 0; i <= step; ++i)
    if (!(confidence[i] >= kDsv41DraftConfidence)) return false;
  return true;
}

// Keep the FP16 projection's sequence of eight FMAs per lane and its wave sum.
__global__ void __launch_bounds__(128) Project(const float* x, const __half* weights, const float* logits,
                                              int width, const float* confidence, int step, Winner* partial) {
  if (!Kept(confidence, step)) return;
  const int lane = threadIdx.x & 31;
  const int wave = blockIdx.x * kWaves + threadIdx.x / 32;
  const int stride = gridDim.x * kWaves;
  const float4 a = reinterpret_cast<const float4*>(x)[lane * 2];
  const float4 b = reinterpret_cast<const float4*>(x)[lane * 2 + 1];
  Winner best{-INFINITY, width};
  for (int id = wave; id < width; id += stride) {
    const uint4 raw = reinterpret_cast<const uint4*>(weights)[id * 32 + lane];
    const auto* pair = reinterpret_cast<const __half2*>(&raw);
    const float2 w0 = __half22float2(pair[0]), w1 = __half22float2(pair[1]);
    const float2 w2 = __half22float2(pair[2]), w3 = __half22float2(pair[3]);
    float s = fmaf(a.x, w0.x, 0.f);
    s = fmaf(a.y, w0.y, s);
    s = fmaf(a.z, w1.x, s);
    s = fmaf(a.w, w1.y, s);
    s = fmaf(b.x, w2.x, s);
    s = fmaf(b.y, w2.y, s);
    s = fmaf(b.z, w3.x, s);
    s = fmaf(b.w, w3.y, s);
    const float bias = Dsv41WaveSum(s);
    if (!lane) best.Consider(logits[id] + bias, id);
  }
  if (!lane) partial[wave] = best;
}

__global__ void __launch_bounds__(256) Finish(const Winner* partial, int count, int width, const float* confidence,
                                              int step, int* token) {
  if (!Kept(confidence, step)) {
    if (!threadIdx.x) *token = 0;
    return;
  }
  __shared__ Winner waves[8];
  Winner best{-INFINITY, width};
  for (int i = threadIdx.x; i < count; i += 256) best.Consider(partial[i].value, partial[i].token);
  for (int off = 16; off; off /= 2)
    best.Consider(__shfl_xor(best.value, off), __shfl_xor(best.token, off));
  if (!(threadIdx.x & 31)) waves[threadIdx.x / 32] = best;
  __syncthreads();
  if (!threadIdx.x) {
    for (const auto& w : waves) best.Consider(w.value, w.token);
    *token = best.token < width ? best.token : 0;
  }
}
}  // namespace markov_detail

inline void RunMarkovPrefix(const float* x, const __half* weights, const float* logits, int width,
                            const float* confidence, int step, float* scratch, int* token, hipStream_t stream) {
  using namespace markov_detail;
  constexpr int tile = kCandidatesPerWave * kWaves;
  const int blocks = (width + tile - 1) / tile;
  // Reuse the obsolete dense bias row. Each partial winner occupies two floats.
  if (blocks * kWaves * 2 > width) throw std::invalid_argument("Markov scratch is too small");
  auto* partial = reinterpret_cast<Winner*>(scratch);
  Project<<<blocks, 128, 0, stream>>>(x, weights, logits, width, confidence, step, partial);
  Finish<<<1, 256, 0, stream>>>(partial, blocks * kWaves, width, confidence, step, token);
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::deepseekv41
