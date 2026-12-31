// SPDX-License-Identifier: Apache-2.0
// Single-read register-cached LayerNorm and fused residual-add + LayerNorm for Muse-Glimmer vision.
#pragma once

#include "geometry.h"
#include "gpu_kernels.h"

namespace crucible::muse_glimmer {

// LayerNorm uses the population variance. Only the final perception RMSNorm omits centering and gain.
// Caches up to 6 floats/thread (d <= 1536) in registers to cut global x reads from 3x to 1x (0-ULP exact).
__global__ void __launch_bounds__(256) VisionNormKernel(const float* x, const float* gain, const float* bias,
                                                         int d, float* y) {
  __shared__ float scratch[8];
  const int tid = int(threadIdx.x);
  const size_t base = size_t(blockIdx.x) * size_t(d);
  constexpr int kMaxReg = 6;
  if (d <= 256 * kMaxReg) {
    float cached[kMaxReg];
    float mean = 0.0f;
    int k = 0;
    for (int j = tid; j < d; j += 256, ++k) {
      const float v = x[base + j];
      cached[k] = v;
      if (gain) mean += v;
    }
    if (gain) mean = MuseBlockSum256(mean, scratch) / float(d);
    float sum = 0.0f;
    k = 0;
    for (int j = tid; j < d; j += 256, ++k) {
      const float t = cached[k] - mean;
      sum = fmaf(t, t, sum);
    }
    const float inv = rsqrtf(MuseBlockSum256(sum, scratch) / float(d) + VisionGeometry::eps);
    k = 0;
    for (int j = tid; j < d; j += 256, ++k) {
      const float t = (cached[k] - mean) * inv;
      y[base + j] = gain ? fmaf(t, gain[j], bias[j]) : t;
    }
    return;
  }
  float mean = 0.0f, sum = 0.0f;
  if (gain) {
    for (int j = tid; j < d; j += 256) mean += x[base + j];
    mean = MuseBlockSum256(mean, scratch) / float(d);
  }
  for (int j = tid; j < d; j += 256) {
    const float t = x[base + j] - mean;
    sum = fmaf(t, t, sum);
  }
  const float inv = rsqrtf(MuseBlockSum256(sum, scratch) / float(d) + VisionGeometry::eps);
  for (int j = tid; j < d; j += 256) {
    const float t = (x[base + j] - mean) * inv;
    y[base + j] = gain ? fmaf(t, gain[j], bias[j]) : t;
  }
}

// Fused residual[i] += delta[i] + delta_bias[i % d] and register-cached LayerNorm(residual) -> y (0-ULP exact;
// informed by vllm-project/vllm #43021 layernorm_kernels.cu, Apache-2.0).
// Safe when delta == y because all delta reads complete before MuseBlockSum256 barriers and y stores.
__global__ void __launch_bounds__(256) VisionResidualNormKernel(
    const float* delta, const float* delta_bias, float* __restrict__ residual,
    const float* gain, const float* norm_bias, int d, float* y) {
  __shared__ float scratch[8];
  const int tid = int(threadIdx.x);
  const size_t base = size_t(blockIdx.x) * size_t(d);
  constexpr int kMaxReg = 6;
  if (d <= 256 * kMaxReg) {
    float cached[kMaxReg];
    float mean = 0.0f;
    int k = 0;
    for (int j = tid; j < d; j += 256, ++k) {
      const float val = delta[base + j] + (delta_bias ? delta_bias[j] : 0.0f);
      float updated = residual[base + j] + val;
      asm volatile("" : "+v"(updated));
      residual[base + j] = updated;
      cached[k] = updated;
      if (gain) mean += updated;
    }
    if (gain) mean = MuseBlockSum256(mean, scratch) / float(d);
    float sum = 0.0f;
    k = 0;
    for (int j = tid; j < d; j += 256, ++k) {
      const float t = cached[k] - mean;
      sum = fmaf(t, t, sum);
    }
    const float inv = rsqrtf(MuseBlockSum256(sum, scratch) / float(d) + VisionGeometry::eps);
    k = 0;
    for (int j = tid; j < d; j += 256, ++k) {
      const float t = (cached[k] - mean) * inv;
      y[base + j] = gain ? fmaf(t, gain[j], norm_bias[j]) : t;
    }
    return;
  }
  float mean = 0.0f, sum = 0.0f;
  for (int j = tid; j < d; j += 256) {
    const float val = delta[base + j] + (delta_bias ? delta_bias[j] : 0.0f);
    float updated = residual[base + j] + val;
    asm volatile("" : "+v"(updated));
    residual[base + j] = updated;
    if (gain) mean += updated;
  }
  if (gain) mean = MuseBlockSum256(mean, scratch) / float(d);
  for (int j = tid; j < d; j += 256) {
    const float t = residual[base + j] - mean;
    sum = fmaf(t, t, sum);
  }
  const float inv = rsqrtf(MuseBlockSum256(sum, scratch) / float(d) + VisionGeometry::eps);
  for (int j = tid; j < d; j += 256) {
    const float t = (residual[base + j] - mean) * inv;
    y[base + j] = gain ? fmaf(t, gain[j], norm_bias[j]) : t;
  }
}

}  // namespace crucible::muse_glimmer
