// SPDX-License-Identifier: Apache-2.0
// 0-ULP bit-exact fused residual, normalization, and MoE combine kernels for NemoChonk Flash.
#pragma once
#include "flash_schema.h"
#include "ops.h"

namespace crucible::nemochonk::flash::fused {
static_assert(kDim == 22 * vector_ops::kNormThreads);
static_assert(kRank == 6 * vector_ops::kNormThreads);

__device__ __forceinline__ uint16_t PackBf(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template <class T>
__device__ __forceinline__ float LoadWide(const T* p, int idx) {
  if constexpr (std::is_same_v<T, uint16_t>) return UnpackBf(p[idx]);
  else return p[idx];
}

template <class T>
__device__ __forceinline__ void StoreWide(T* p, int idx, float v) {
  if constexpr (std::is_same_v<T, uint16_t>) p[idx] = PackBf(v);
  else p[idx] = v;
}

template <bool Pair, class WideT = float>
static __global__ void __launch_bounds__(256) ReadNormKernel(
    float* __restrict__ dst0, const uint16_t* __restrict__ r0, const uint16_t* __restrict__ n0,
    float* __restrict__ dst1, const uint16_t* __restrict__ r1, const uint16_t* __restrict__ n1,
    const WideT* __restrict__ wide) {
  const int row = int(blockIdx.x), t = int(threadIdx.x);
  const WideT* wbase = wide + size_t(row) * 3u * kDim;
  float w0[3], w1[3];
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    w0[s] = RoundBf(vector_ops::Logistic(UnpackBf(r0[s])));
    if constexpr (Pair) w1[s] = RoundBf(vector_ops::Logistic(UnpackBf(r1[s])));
  }
  float v0[22], v1[22];
  float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
  for (int k = 0; k < 22; ++k) {
    const int c = k * 256 + t;
    const float s0 = LoadWide(wbase, c), s1 = LoadWide(wbase, kDim + c), s2 = LoadWide(wbase, 2 * kDim + c);
    float a0 = fmaf(s0, w0[0], 0.f);
    a0 = fmaf(s1, w0[1], a0);
    a0 = fmaf(s2, w0[2], a0);
    v0[k] = RoundBf(a0);
    ss0 = fmaf(v0[k], v0[k], ss0);
    if constexpr (Pair) {
      float a1 = fmaf(s0, w1[0], 0.f);
      a1 = fmaf(s1, w1[1], a1);
      a1 = fmaf(s2, w1[2], a1);
      v1[k] = RoundBf(a1);
      ss1 = fmaf(v1[k], v1[k], ss1);
    }
  }
  const float inv0 = 1.f / sqrtf(vector_ops::Sum(ss0) / float(kDim) + 1e-5f);
  float* out0 = dst0 + size_t(row) * kDim;
#pragma unroll
  for (int k = 0; k < 22; ++k) {
    const int c = k * 256 + t;
    out0[c] = RoundBf(fmaf(v0[k] * inv0, UnpackBf(n0[c]), 0.f));
  }
  if constexpr (Pair) {
    const float inv1 = 1.f / sqrtf(vector_ops::Sum(ss1) / float(kDim) + 1e-5f);
    float* out1 = dst1 + size_t(row) * kDim;
#pragma unroll
    for (int k = 0; k < 22; ++k) {
      const int c = k * 256 + t;
      out1[c] = RoundBf(fmaf(v1[k] * inv1, UnpackBf(n1[c]), 0.f));
    }
  }
}

// Fuse end-of-layer Round(+Routed Add)+Write with start-of-next-layer Read+Norm (and optional shortcut).
// Keeps updated 3-stream wide values in registers so wide is never re-read (0-ULP for float or BF16 wide).
template <bool HasRouted, bool Pair, class WideT = float>
static __global__ void __launch_bounds__(256) StepResidualNormKernel(
    WideT* __restrict__ wide, const float* __restrict__ upd, const float* __restrict__ routed,
    const uint16_t* __restrict__ w_logits, const uint16_t* __restrict__ ret_logits,
    float* __restrict__ dst0, const uint16_t* __restrict__ r0, const uint16_t* __restrict__ n0,
    float* __restrict__ dst1, const uint16_t* __restrict__ r1, const uint16_t* __restrict__ n1) {
  const int row = int(blockIdx.x), t = int(threadIdx.x);
  WideT* wbase = wide + size_t(row) * 3u * kDim;
  const float* ubase = upd + size_t(row) * kDim;
  const float* rbase = HasRouted ? (routed + size_t(row) * kDim) : nullptr;
  float keep[3], gain[3], w0[3], w1[3];
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    keep[s] = fmaf(-.1f, vector_ops::Logistic(-UnpackBf(ret_logits[s])), 1.f);
    gain[s] = 2.f * vector_ops::Logistic(UnpackBf(w_logits[s]));
    w0[s] = RoundBf(vector_ops::Logistic(UnpackBf(r0[s])));
    if constexpr (Pair) w1[s] = RoundBf(vector_ops::Logistic(UnpackBf(r1[s])));
  }
  float v0[22], v1[22];
  float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
  for (int k = 0; k < 22; ++k) {
    const int c = k * 256 + t;
    const float u = HasRouted ? (RoundBf(ubase[c]) + RoundBf(rbase[c])) : RoundBf(ubase[c]);
    const float s0 = RoundBf(fmaf(u, gain[0], LoadWide(wbase, c) * keep[0]));
    const float s1 = RoundBf(fmaf(u, gain[1], LoadWide(wbase, kDim + c) * keep[1]));
    const float s2 = RoundBf(fmaf(u, gain[2], LoadWide(wbase, 2 * kDim + c) * keep[2]));
    StoreWide(wbase, c, s0);
    StoreWide(wbase, kDim + c, s1);
    StoreWide(wbase, 2 * kDim + c, s2);
    float a0 = fmaf(s0, w0[0], 0.f);
    a0 = fmaf(s1, w0[1], a0);
    a0 = fmaf(s2, w0[2], a0);
    v0[k] = RoundBf(a0);
    ss0 = fmaf(v0[k], v0[k], ss0);
    if constexpr (Pair) {
      float a1 = fmaf(s0, w1[0], 0.f);
      a1 = fmaf(s1, w1[1], a1);
      a1 = fmaf(s2, w1[2], a1);
      v1[k] = RoundBf(a1);
      ss1 = fmaf(v1[k], v1[k], ss1);
    }
  }
  const float inv0 = 1.f / sqrtf(vector_ops::Sum(ss0) / float(kDim) + 1e-5f);
  float* out0 = dst0 + size_t(row) * kDim;
#pragma unroll
  for (int k = 0; k < 22; ++k) {
    const int c = k * 256 + t;
    out0[c] = RoundBf(fmaf(v0[k] * inv0, UnpackBf(n0[c]), 0.f));
  }
  if constexpr (Pair) {
    const float inv1 = 1.f / sqrtf(vector_ops::Sum(ss1) / float(kDim) + 1e-5f);
    float* out1 = dst1 + size_t(row) * kDim;
#pragma unroll
    for (int k = 0; k < 22; ++k) {
      const int c = k * 256 + t;
      out1[c] = RoundBf(fmaf(v1[k] * inv1, UnpackBf(n1[c]), 0.f));
    }
  }
}

// Fuse MoE Mix (kTop=10, width=kRank=1536) + native RMSNorm in registers (0-ULP for float or BF16 experts).
template <class ExpT = float>
static __global__ void __launch_bounds__(256) MixNormKernel(
    float* __restrict__ dst, const ExpT* __restrict__ experts,
    const float* __restrict__ mix, const uint16_t* __restrict__ norm_w) {
  const int row = int(blockIdx.x), t = int(threadIdx.x);
  float mw[kTop];
#pragma unroll
  for (int e = 0; e < kTop; ++e) mw[e] = mix[size_t(row) * kTop + e];
  const ExpT* ebase = experts + size_t(row) * kTop * kRank;
  float v[6];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int c = k * 256 + t;
    float sum = 0.f;
#pragma unroll
    for (int e = 0; e < kTop; ++e) {
      const float ev = std::is_same_v<ExpT, uint16_t> ? UnpackBf(ebase[size_t(e) * kRank + c])
                                                      : RoundBf(ebase[size_t(e) * kRank + c]);
      sum = fmaf(ev, mw[e], sum);
    }
    v[k] = RoundBf(sum);
    ss = fmaf(v[k], v[k], ss);
  }
  const float inv = 1.f / sqrtf(vector_ops::Sum(ss) / float(kRank) + 1e-5f);
  float* out = dst + size_t(row) * kRank;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int c = k * 256 + t;
    const float unit = RoundBf(v[k] * inv);
    out[c] = RoundBf(fmaf(unit, UnpackBf(norm_w[c]), 0.f));
  }
}

static __global__ void __launch_bounds__(256) RoundQkvKernel(
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v) {
  const size_t row = size_t(blockIdx.y);
  const int bx = int(blockIdx.x), t = int(threadIdx.x);
  const size_t qoff = row * 8192u + size_t(bx) * 256u + t;
  q[qoff] = RoundBf(q[qoff]);
  if (bx == 0) {
    const size_t koff = row * 256u + t;
    k[koff] = RoundBf(k[koff]);
  } else if (bx == 1) {
    const size_t voff = row * 256u + t;
    v[voff] = RoundBf(v[voff]);
  }
}

template <class WideT = float>
inline void ReadNorm(float* dst, const WideT* wide, const uint16_t* r, const uint16_t* n, int rows) {
  ReadNormKernel<false, WideT><<<rows, 256>>>(dst, r, n, nullptr, nullptr, nullptr, wide);
  HIP_OK(hipGetLastError());
}
template <class WideT = float>
inline void ReadNormPair(float* dst0, const uint16_t* r0, const uint16_t* n0,
                         float* dst1, const uint16_t* r1, const uint16_t* n1,
                         const WideT* wide, int rows) {
  ReadNormKernel<true, WideT><<<rows, 256>>>(dst0, r0, n0, dst1, r1, n1, wide);
  HIP_OK(hipGetLastError());
}
template <bool HasRouted, bool Pair, class WideT = float>
inline void StepResidualNorm(WideT* wide, const float* upd, const float* routed,
                             const uint16_t* wl, const uint16_t* rl,
                             float* dst0, const uint16_t* r0, const uint16_t* n0,
                             float* dst1, const uint16_t* r1, const uint16_t* n1, int rows) {
  StepResidualNormKernel<HasRouted, Pair, WideT><<<rows, 256>>>(
      wide, upd, routed, wl, rl, dst0, r0, n0, dst1, r1, n1);
  HIP_OK(hipGetLastError());
}
template <class ExpT = float>
inline void MixNorm(float* dst, const ExpT* experts, const float* mix, const uint16_t* norm_w, int rows) {
  MixNormKernel<ExpT><<<rows, 256>>>(dst, experts, mix, norm_w);
  HIP_OK(hipGetLastError());
}
static __global__ void __launch_bounds__(256) EmbedWide1Kernel(
    float* __restrict__ dst, const uint16_t* __restrict__ table, int token) {
  const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
  const float val = UnpackBf(table[size_t(token) * kDim + c]);
  dst[c] = val;
  dst[kDim + c] = val;
  dst[2 * kDim + c] = val;
}



// 0-ULP fused Round + LayerNorm(width=128) for DSA indexer k_norm (eliminates 12 launches/step).
static __global__ void __launch_bounds__(256) RoundLayerNorm128Kernel(
    float* __restrict__ ik, const uint16_t* __restrict__ weight, const uint16_t* __restrict__ bias) {
  const int row = int(blockIdx.x), t = int(threadIdx.x);
  const float xv = t < 128 ? RoundBf(ik[size_t(row) * 128 + t]) : 0.f;
  const float mean = vector_ops::Sum(xv) / 128.f;
  const float v = t < 128 ? (xv - mean) : 0.f;
  const float ss = t < 128 ? fmaf(v, v, 0.f) : 0.f;
  const float inv = 1.f / sqrtf(vector_ops::Sum(ss) / 128.f + 1e-6f);
  if (t < 128) ik[size_t(row) * 128 + t] = RoundBf(fmaf(v * inv, UnpackBf(weight[t]), UnpackBf(bias[t])));
}

static __global__ void __launch_bounds__(256) ActivateKernel(float* __restrict__ x, int n, bool native) {
  const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (i < n) vector_ops::Activate{x, native}(i);
}

inline void RoundQkv(float* q, float* k, float* v, int rows) {
  RoundQkvKernel<<<dim3(8192 / 256, rows), 256>>>(q, k, v);
  HIP_OK(hipGetLastError());
}
inline void EmbedWide1(float* dst, const uint16_t* table, int token) {
  EmbedWide1Kernel<<<kDim / 256, 256>>>(dst, table, token);
  HIP_OK(hipGetLastError());
}
inline void RoundLayerNorm128(float* ik, const uint16_t* weight, const uint16_t* bias, int rows) {
  RoundLayerNorm128Kernel<<<rows, 256>>>(ik, weight, bias);
  HIP_OK(hipGetLastError());
}
inline void Activate(float* x, int n, bool native = false) {
  ActivateKernel<<<(n + 255) / 256, 256>>>(x, n, native);
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::flash::fused
