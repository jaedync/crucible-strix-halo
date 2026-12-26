// Pipelined attention for the 128-channel Mini. Each wave keeps its own online softmax.
#pragma once

#include "../../gfx1151/common.h"
#include "arena_plan.h"

namespace crucible::inkling2 {

// Loads KV elements as the FP32 words that the attention arithmetic uses. A BF16 element is the high half of its word.
__device__ __forceinline__ float LoadKv(const float* p) { return *p; }
__device__ __forceinline__ float LoadKv(const uint16_t* p) { return __uint_as_float(uint32_t(*p) << 16); }
__device__ __forceinline__ float4 LoadKv4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 LoadKv4(const uint16_t* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                     __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}

struct AttentionWave {
  float peak = -INFINITY;
  float sum = 0;
  float4 output{};
};

template <int Keys, class Kv>
__device__ __forceinline__ void LoadAttentionKeys(float4 (&keys)[Keys], float4 (&values)[Keys],
                                                const Kv* k, const Kv* v, size_t stride) {
  const int lane = threadIdx.x & 31;
  // Issue independent reads before the dependent softmax updates. K keeps its original
  // lane layout for WaveSum. V channels are independent and can use a vector load.
#pragma unroll
  for (int i = 0; i < Keys; ++i) {
    const Kv* x = k + i * stride + lane;
    keys[i] = make_float4(LoadKv(x), LoadKv(x + 32), LoadKv(x + 64), LoadKv(x + 96));
    values[i] = LoadKv4(v + i * stride + 4 * lane);
  }
}

template <int Keys>
__device__ __forceinline__ void AttendLoadedKeys(AttentionWave& a, const float4& q, const float4 (&keys)[Keys],
                                              const float4 (&values)[Keys], const float* bias, int distance,
                                              int extent, float scale) {
  float scores[Keys];
#pragma unroll
  for (int i = 0; i < Keys; ++i) {
    float dot = 0;
    dot += q.x * keys[i].x;
    dot += q.y * keys[i].y;
    dot += q.z * keys[i].z;
    dot += q.w * keys[i].w;
    float sc = crucible::WaveSum(dot) * scale;
    const int dist = distance - 8 * i;
    if (dist < extent) sc += bias[dist];
    scores[i] = sc;
  }
#pragma unroll
  for (int i = 0; i < Keys; ++i) {
    const float peak = fmaxf(a.peak, scores[i]);
    const float alpha = a.sum > 0 ? expf(a.peak - peak) : 0;
    const float beta = expf(scores[i] - peak);
    a.sum = a.sum * alpha + beta;
    a.peak = peak;
    // The scalar kernel rounds beta * V before the FMA. Reassociation in the unrolled
    // loop can instead round the old output times alpha, changing the last bit.
    a.output.x = fmaf(a.output.x, alpha, beta * values[i].x);
    a.output.y = fmaf(a.output.y, alpha, beta * values[i].y);
    a.output.z = fmaf(a.output.z, alpha, beta * values[i].z);
    a.output.w = fmaf(a.output.w, alpha, beta * values[i].w);
  }
}

template <int Keys, class Kv>
__device__ __forceinline__ void AttendKeys(AttentionWave& a, const float4& q, const Kv* k, const Kv* v,
                                          size_t stride, const float* bias, int distance, int extent, float scale) {
  float4 keys[Keys], values[Keys];
  LoadAttentionKeys(keys, values, k, v, stride);
  AttendLoadedKeys(a, q, keys, values, bias, distance, extent, scale);
}

}  // namespace crucible::inkling2
