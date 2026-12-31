// Pipelined attention for the 128-channel Mini. Each wave keeps its own online softmax.
#pragma once

#include "../../gfx1151/common.h"
#include "../../gfx1151/wht128_dpp.h"
#include "arena_plan.h"

namespace crucible::inkling2 {

// Loads KV elements as the FP32 words that the attention arithmetic uses. A BF16 element is the high half of its word.
__device__ __forceinline__ float LoadKv(const float* p) { return *p; }
__device__ __forceinline__ float LoadKv(const uint16_t* p) { return __uint_as_float(uint32_t(*p) << 16); }
__device__ __forceinline__ float4 LoadKv4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 UnpackKv4(uint2 u) {
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                     __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}

__device__ __forceinline__ float4 LoadKv4(const uint16_t* p) {
  return UnpackKv4(*reinterpret_cast<const uint2*>(p));
}

struct AttentionWave {
  float peak = -INFINITY;
  float sum = 0;
  float4 output{};
};

__device__ __forceinline__ void AccumulateKey(AttentionWave& a, float score, float4 value) {
  const float peak = fmaxf(a.peak, score);
  const float alpha = a.sum > 0 ? expf(a.peak - peak) : 0;
  const float beta = expf(score - peak);
  a.sum = a.sum * alpha + beta;
  a.peak = peak;
  // The scalar kernel rounds beta * V before the FMA. Reassociation in the unrolled
  // loop can instead round the old output times alpha, changing the last bit.
  a.output.x = fmaf(a.output.x, alpha, beta * value.x);
  a.output.y = fmaf(a.output.y, alpha, beta * value.y);
  a.output.z = fmaf(a.output.z, alpha, beta * value.z);
  a.output.w = fmaf(a.output.w, alpha, beta * value.w);
}

// crucible::WaveSum with DPP lane moves in place of LDS permutes. The operand order and the result bits are the same.
// All 32 lanes must be active.
__device__ __forceinline__ float WaveSumDpp(float v) {
  v += crucible::XorLaneMov<1>(v);
  v += crucible::XorLaneMov<2>(v);
  v += crucible::XorLaneMov<4>(v);
  v += crucible::XorLaneMov<8>(v);
  return v + crucible::XorLaneMov<16>(v);
}

template <int Keys, class Kv>
__device__ __forceinline__ void AttendKeys(AttentionWave& a, const float4& q, const Kv* k, const Kv* v,
                                          size_t stride, const float* bias, int distance, int extent, float scale) {
  const int lane = threadIdx.x & 31;
  // Issue independent reads before the dependent softmax updates. K keeps its original
  // lane layout for WaveSum. V channels are independent and can use a vector load.
  float4 keys[Keys], values[Keys];
  float scores[Keys];
#pragma unroll
  for (int i = 0; i < Keys; ++i) {
    const Kv* x = k + i * stride + lane;
    keys[i] = make_float4(LoadKv(x), LoadKv(x + 32), LoadKv(x + 64), LoadKv(x + 96));
    values[i] = LoadKv4(v + i * stride + 4 * lane);
  }
#pragma unroll
  for (int i = 0; i < Keys; ++i) {
    float dot = 0;
    dot += q.x * keys[i].x;
    dot += q.y * keys[i].y;
    dot += q.z * keys[i].z;
    dot += q.w * keys[i].w;
    float sc = WaveSumDpp(dot) * scale;
    const int dist = distance - 8 * i;
    if (dist < extent) sc += bias[dist];
    scores[i] = sc;
  }
#pragma unroll
  for (int i = 0; i < Keys; ++i) {
    AccumulateKey(a, scores[i], values[i]);
  }
}

// Keys of one wave in a contiguous run, in ascending order. bias is indexed by the distance from the query.
template <class Kv>
__device__ __forceinline__ void AttendRun(AttentionWave& a, const float4& q, const Kv* k, const Kv* v, int count,
                                          size_t stride, const float* bias, int distance, int extent, float scale) {
  constexpr int kGroup = 8;
  int i = 0;
  for (; i + kGroup <= count; i += kGroup) {
    AttendKeys<kGroup>(a, q, k + i * stride, v + i * stride, stride, bias, distance - 8 * i, extent, scale);
  }
  for (; i < count; ++i) {
    AttendKeys<1>(a, q, k + i * stride, v + i * stride, stride, bias, distance - 8 * i, extent, scale);
  }
}

}  // namespace crucible::inkling2
