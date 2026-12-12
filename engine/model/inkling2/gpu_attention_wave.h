// Pipelined attention for the 128-channel Mini. Each wave keeps its own online softmax.
#pragma once

#include "../../gfx1151/common.h"
#include "arena_plan.h"

namespace crucible::inkling2 {

struct AttentionWave {
  float peak = -INFINITY;
  float sum = 0;
  float4 output{};
};

template <int Keys>
__device__ __forceinline__ void AttendKeys(AttentionWave& a, const float4& q, const float* k, const float* v,
                                          size_t stride, const float* bias, int distance, int extent, float scale) {
  const int lane = threadIdx.x & 31;
  // Issue independent reads before the dependent softmax updates. K keeps its original
  // lane layout for WaveSum. V channels are independent and can use a vector load.
  float4 keys[Keys], values[Keys];
  float scores[Keys];
#pragma unroll
  for (int i = 0; i < Keys; ++i) {
    const float* x = k + i * stride + lane;
    keys[i] = make_float4(x[0], x[32], x[64], x[96]);
    values[i] = reinterpret_cast<const float4*>(v + i * stride)[lane];
  }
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

}  // namespace crucible::inkling2
