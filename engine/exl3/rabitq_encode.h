// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rabitq_index.h"

namespace crucible::rabitq {
// Each round is a signed permutation followed by normalized 512-point
// transforms. Transposing the bands between rounds mixes all coordinates,
// including widths that are not powers of two. No zero padding or truncation.
__host__ __device__ inline float Sign(int round, int col) {
  unsigned u = 0x7b91dd31u + unsigned(round) * 0x9e3779b9u + unsigned(col);
  u = (u ^ (u >> 16)) * 0x7feb352du;
  u = (u ^ (u >> 15)) * 0x846ca68bu;
  return (u >> 31) ? -1.f : 1.f;
}

template<class T> __device__ __forceinline__ T Sum(T x) {
#pragma unroll
  for (int s = 16; s; s /= 2) x += __shfl_xor(x, s, 32);
  return x;
}

template<bool Max = false>
__device__ __forceinline__ float Reduce(float x) {
  __shared__ float partial[8];
  const int t = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int s = 16; s; s /= 2) {
      const float y = __shfl_xor(x, s, 32);
      x = Max ? fmaxf(x, y) : x + y;
    }
    if (i == 0) {
      if (!(t % 32)) partial[t / 32] = x;
      __syncthreads();
      x = t % 32 < 8 ? partial[t % 32] : (Max ? -INFINITY : 0.f);
      __syncthreads();
    }
  }
  return x;
}

template<class T>
static __global__ void Project(View v, const T* input, float* output) {
  const int j = blockIdx.x * 8 + threadIdx.x / 32, r = blockIdx.y;
  const int lane = threadIdx.x % 32;
  float sum = 0;
  for (int c = lane; c < v.dim; c += 32)
    sum = fmaf(float(input[r * v.dim + c]), v.basis[j * v.dim + c], sum);
  sum = Sum(sum);
  if (!lane) output[r * v.rank + j] = sum;
}

__device__ inline void Rotate(float* row, int d) {
  __shared__ float tmp[kMaxDim];
  const int t = threadIdx.x, bands = d / 512;
  for (int r = 0; r < 3; ++r) {
    for (int j = t; j < d; j += 256) {
      float x = Sign(r, j) * row[(j % bands) * 512 + j / bands];
#pragma unroll
      for (int s = 1; s < 32; s *= 2) {
        const float other = __shfl_xor(x, s, 32);
        x = j & s ? other - x : x + other;
      }
      tmp[j] = x;
    }
    __syncthreads();
#pragma unroll
    for (int s = 32; s < 512; s *= 2) {
      for (int k = t; k < d / 2; k += 256) {
        const int j = k + (k & -s);
        const float a = tmp[j], b = tmp[j + s];
        tmp[j] = a + b;
        tmp[j + s] = a - b;
      }
      __syncthreads();
    }
    for (int j = t; j < d; j += 256) row[j] = tmp[j] * 0.04419417382415922f;
    __syncthreads();
  }
}

__device__ inline void EncodeWeights(View v, const float* row, float ww, int id, Factors stats) {
  // Near the optimal uniform four-level threshold for a rotated Gaussian.
  // Fit the actual code's correlation, not a population average.
  const float boundary = .996f * sqrtf(ww / v.dim);
  float wc = 0, wc2 = 0, cc2 = 0;
  for (int j = threadIdx.x; j < v.dim; j += 256) {
    const float a = fabsf(row[j]);
    const bool outer = a > boundary, pos = row[j] >= 0;
    const unsigned high = __ballot(pos), low = __ballot(outer == pos);
    if (!(j % 32)) {
      const int idx = (id * v.dim + j) / 32;
      v.high[idx] = high;
      v.low[idx] = low;
    }
    wc += a;
    wc2 += outer ? 3 * a : a;
    cc2 += outer ? 9 : 1;
  }
  wc = Reduce(wc);
  wc2 = Reduce(wc2);
  cc2 = Reduce(cc2);
  if (threadIdx.x) return;
  // RaBitQ (2405.12497, eqs. 13-14): scaling the code by ||w||²/<w,c>
  // makes the estimation error perpendicular to w. The multiplier of ||x||
  // is the perpendicular length divided by sqrt(D-1), not the MSE scale.
  stats.alpha0 = wc > 0 ? ww / wc : 0;
  stats.alpha2 = wc2 > 0 ? ww / wc2 : 0;
  auto error = [=](float alpha, float cc) {
    return sqrtf(fmaxf(0.f, (alpha * alpha * cc - ww) / (v.dim - 1)));
  };
  stats.error0 = error(stats.alpha0, v.dim);
  stats.error2 = error(stats.alpha2, cc2);
  if (!isfinite(stats.alpha0 + stats.alpha2 + stats.error0 + stats.error2 + stats.projection_error + stats.norm))
    atomicExch(&v.packet->bad, 1);
  v.factors[id] = stats;
}

__device__ inline void EncodeQuery(View v, const float* row, float sub2, Factors stats) {
  float peak = 0;
  for (int j = threadIdx.x; j < v.dim; j += 256) peak = fmaxf(peak, fabsf(row[j]));
  const float step = Reduce<true>(peak) / 127;
  float sum = 0, error = 0;
  for (int j = threadIdx.x; j < v.dim; j += 256) {
    int value = 0;
    if (step > 0 && isfinite(row[j])) value = int(fminf(127, fmaxf(-127, rintf(row[j] / step))));
    sum += value;
    const float diff = row[j] - step * value;
    error += diff * diff;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const unsigned mask = __ballot(value & (1 << b));
      if (!(j % 32)) v.x->plane[b][j / 32] = mask;
    }
  }
  error = Reduce(error);
  sum = Reduce(sum);
  if (!threadIdx.x) {
    v.x->quantum = step;
    v.x->sum = int(sum);
    v.x->error = sqrtf(error);
    v.x->norm = stats.norm;
    v.x->residual = stats.residual;
    v.x->sub_norm = sqrtf(sub2);
    v.x->ordered_max = INT_MIN;
    v.x->cutoff = -INFINITY;
    if (!(stats.norm > 0) || !isfinite(stats.norm + error + sub2 + stats.residual)) atomicExch(&v.packet->bad, 1);
  }
}

template<bool Weight, class T>
static __global__ void __launch_bounds__(256) Deflate(View v, const T* input, const float* projected, int first) {
  __shared__ float row[kMaxDim], sub[kMaxRank];
  const int t = threadIdx.x, r = blockIdx.x, id = first + r;
  float err = 0, sub2 = 0, sub_peak = 0;
  Factors stats{};
  if (t < v.rank) {
    const float z = projected[r * v.rank + t];
    sub[t] = z;
    sub2 = z * z;
    sub_peak = fabsf(z);
  }
  __syncthreads();
  if constexpr (Weight) {
    // Quantize only the stored projection. Deflate with the original
    // coefficients and account for the entire rounding vector in Bound.
    const float scale = Reduce<true>(sub_peak) / 127;
    stats.projection_step = scale;
    if (t < v.rank) {
      const int code = scale > 0 ? int(fminf(127.f, fmaxf(-127.f, rintf(sub[t] / scale)))) : 0;
      v.projections[id * v.rank + t] = int8_t(code);
      const float diff = sub[t] - scale * code;
      err = diff * diff;
    }
  }
  float ww = 0, raw = 0;
  for (int j = t; j < v.dim; j += 256) {
    const float value = float(input[r * v.dim + j]);
    // Nano BF16 values can have a representable dot but a zero or
    // infinite FP32 square. Use the same safe interval as its dense guard.
    const unsigned magnitude = __float_as_uint(value) & 0x7fffffff;
    if (magnitude && (magnitude < 0x30800000 || magnitude > 0x4e800000)) atomicExch(&v.packet->bad, 1);
    raw = fmaf(value, value, raw);
    float z = value;
    for (int i = 0; i < v.rank; ++i) z = fmaf(-sub[i], v.basis[i * v.dim + j], z);
    ww = fmaf(z, z, ww);
    row[j] = z;
  }
  __syncthreads();
  Rotate(row, v.dim);
  ww = Reduce(ww);
  stats.norm = sqrtf(Reduce(raw));
  stats.residual = sqrtf(ww);
  if constexpr (Weight) {
    stats.projection_error = sqrtf(Reduce(err));
    EncodeWeights(v, row, ww, id, stats);
  } else {
    EncodeQuery(v, row, Reduce(sub2), stats);
  }
}

inline void Encode(View v, const float* rows, float* sub, int first, int n) {
  Project<<<dim3(v.rank / 8, n), 256>>>(v, rows, sub);
  Deflate<true><<<n, 256>>>(v, rows, sub, first);
  Check(hipGetLastError());
}

template<class T> inline void Start(View v, const T* x) {
  Check(hipMemsetAsync(v.packet, 0, offsetof(Packet, items)));
  Check(hipMemsetAsync(v.flags, 0, (v.rows / 128) * sizeof(int)));
  Project<<<v.rank / 8, 256>>>(v, x, v.x->sub);
  Deflate<false><<<1, 256>>>(v, x, v.x->sub, 0);
  Check(hipGetLastError());
}
}  // namespace crucible::rabitq
