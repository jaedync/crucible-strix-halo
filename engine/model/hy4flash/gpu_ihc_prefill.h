// Fused iHC kernel for prefill passes with one split.
// Included from gpu_slice1_kernels.h inside crucible::hy4flash::compute.
#pragma once

struct IhcPrefillJob {
  float* streams;
  int stride;
  const float *fn, *base, *scale;
  const uint16_t* norm;
  float *post, *y;
  int y_stride;
  // Residual of the previous branch.
  const float *branch, *shared;
  int branch_stride, shared_stride;
  const uint16_t* post_norm;
};

// The sum order of BlockSum<256> for N values with one barrier. The caller
// synchronizes before it writes red again.
template <int N>
__device__ __forceinline__ void BlockSums(float (&v)[N], float (*red)[8]) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll
  for (int n = 0; n < N; ++n) {
    v[n] = WaveSum(v[n]);
    if (!lane) red[n][wave] = v[n];
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < N; ++n) {
    v[n] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[n] += red[n][i];
  }
}

// The stream rows of a long pass exceed the last-level cache. Keep a row in
// registers from the residual add to the mix, so that DRAM supplies it once.
// Every partial sum keeps the threads and the order of
// Hy4IhcPostNormResidualKernel, Hy4IhcProjectTileKernel and
// Hy4IhcFinalizePreMixRmsNormKernel.
template <bool Post, bool AddShared = false>
__global__ void __launch_bounds__(256) Hy4IhcPrefillKernel(IhcPrefillJob j) {
  static_assert(kHidden % 1024 == 0);
  constexpr int kStep = kHidden / 1024, kParts = kHcMult * kStep;
  const int tid = threadIdx.x, row = blockIdx.x;
  alignas(16) __shared__ float hidden[kHidden];
  __shared__ float red[kHcColumns][8];
  float* gates = j.post + row * kHcMult;
  if constexpr (Post) {
    float v[kPerThread], ss[1]{};
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int d = tid + i * 256;
      v[i] = j.branch[row * j.branch_stride + d];
      if constexpr (AddShared) v[i] += j.shared[row * j.shared_stride + d];
      ss[0] += v[i] * v[i];
    }
    BlockSums(ss, red);
    const float inv = InvNorm(ss[0], kHidden);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) hidden[tid + i * 256] = v[i] * inv * Hy4Bf16(j.post_norm[tid + i * 256]);
    __syncthreads();
  }

  float4 s[kParts];
  auto* x = reinterpret_cast<float4*>(j.streams + row * j.stride) + tid;
#pragma unroll
  for (int i = 0; i < kParts; ++i) {
    s[i] = x[i * 256];
    if constexpr (Post) {
      const float gate = gates[i / kStep];
      const float4 b = *reinterpret_cast<const float4*>(&hidden[4 * (tid + i % kStep * 256)]);
      s[i].x += gate * b.x;
      s[i].y += gate * b.y;
      s[i].z += gate * b.z;
      s[i].w += gate * b.w;
      x[i * 256] = s[i];
    }
  }

  float sum[kHcColumns]{};
  const auto* fn = reinterpret_cast<const float4*>(j.fn) + tid;
#pragma unroll
  for (int i = 0; i < kParts; ++i) {
#pragma unroll
    for (int c = 0; c < kHcColumns; ++c) {
      const float4 t = s[i], u = c ? fn[(c - 1) * (kFlat / 4) + i * 256] : t;
      sum[c] += (u.x * t.x + u.y * t.y) + (u.z * t.z + u.w * t.w);
      // Without a use here, the compiler loads all weights before the first sum.
      asm volatile("" : "+v"(sum[c]));
    }
  }
  BlockSums(sum, red);

  const float inv_flat = InvNorm(sum[0], kFlat);
  float4 mix[kStep]{};
#pragma unroll
  for (int c = 0; c < kHcMult; ++c) {
    const float pre = Logistic(sum[1 + c] * inv_flat * j.scale[0] + j.base[c]) + kIhcEps;
#pragma unroll
    for (int i = 0; i < kStep; ++i) {
      const float4 t = s[c * kStep + i];
      mix[i].x += pre * t.x;
      mix[i].y += pre * t.y;
      mix[i].z += pre * t.z;
      mix[i].w += pre * t.w;
    }
    if (tid == c) {
      const float z = sum[1 + kHcMult + c] * inv_flat * j.scale[1] + j.base[kHcMult + c];
      gates[c] = 2.f * Logistic(z) + kIhcEps;
    }
  }
#pragma unroll
  for (int i = 0; i < kStep; ++i) *reinterpret_cast<float4*>(&hidden[4 * (tid + i * 256)]) = mix[i];
  __syncthreads();
  float v[kPerThread], ss[1]{};
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    v[i] = hidden[tid + i * 256];
    ss[0] += v[i] * v[i];
  }
  BlockSums(ss, red);
  const float inv = InvNorm(ss[0], kHidden);
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int d = tid + i * 256;
    j.y[row * j.y_stride + d] = v[i] * inv * Hy4Bf16(j.norm[d]);
  }
}
