// Experimental only. Quantization ties can drop true winners.
// GLM long prefill: screen pooled keys with signed INT4, then rank the survivors in BF16.
#pragma once

#include "../../engine/exl3/exl3.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/model/glm5next/gpu_mla_dsa_kernels.h"

namespace crucible::glm5next {

// The final 2048 IDs come from 512 full pools. A wider shortlist protects
// low-margin scores when the learned head weights have opposite signs.
inline constexpr int kDsaCandidates = 2048;
inline constexpr int kDsaCandidateStride = 4 * kDsaCandidates + 4;
struct alignas(16) DsaPackedRow { uint32_t word[16]; };

inline constexpr size_t DsaIu4Floats(size_t rows, size_t cols) {
  const size_t packed = (rows * 32 + cols) * (sizeof(DsaPackedRow) / sizeof(float) + 1);
  const size_t selected = rows * (kDsaCandidateStride + 1);
  return packed > selected ? packed : selected;
}

struct DsaIu4View {
  DsaPackedRow *q, *k;
  float *qw, *ks;

  DsaIu4View(float* storage, int rows, int cols)
      : q(reinterpret_cast<DsaPackedRow*>(storage)), k(q + size_t(rows) * 32),
        qw(reinterpret_cast<float*>(k + cols)), ks(qw + size_t(rows) * 32) {}
};

__global__ void __launch_bounds__(256) Glm5NextDsaPackIu4Kernel(
    const float* queries, const float* weights, const uint16_t* keys, int heads, int cols, DsaIu4View p) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= heads + cols) return;
  const bool query = row < heads;
  const int lane = threadIdx.x % 32;
  const int offset = (query ? row : row - heads) * 128 + lane * 4;
  float x[4], v[4];
  __half unit[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint16_t b = query ? DsaF32ToBf16(queries[offset + j]) : keys[offset + j];
    x[j] = DsaBf16ToF32(b);
    unit[j] = __float2half(1.0f);
  }
  // Unit output scales give an orthonormal WHT without rounding input to FP16.
  crucible::LinOutLaneAt(x, unit, v, lane);
  float peak = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int step = 16; step; step >>= 1) peak = fmaxf(peak, __shfl_xor(peak, step));
  const float scale = peak / 7.0f;
  if (lane == 0) {
    if (query) p.qw[row] = weights[row] * (scale / 64.0f);  // sqrt(128 * 32)
    else p.ks[row - heads] = scale;
  }
  uint32_t bits = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int code = scale > 0 && isfinite(scale) ? int(nearbyintf(v[j] / scale)) : 0;
    bits |= (uint32_t(code) & 15u) << (4 * j);
  }
  const uint32_t pair = bits | (__shfl_xor(bits, 1) << 16);
  if ((lane & 1) == 0) p.q[row].word[lane / 2] = pair;
}

// Each wave ranks two 16-key tiles with the same 32 heads. Clamp loads,
// not stores, so the last tile keeps both half-waves active for WMMA.
__global__ void __launch_bounds__(256) Glm5NextDsaScoreIu4Kernel(
    DsaIu4View p, int pos, size_t pitch, float* __restrict__ scores) {
#if defined(__HIP_DEVICE_COMPILE__)
  using I2 = int __attribute__((ext_vector_type(2)));
  using I8 = int __attribute__((ext_vector_type(8)));
  const int r = blockIdx.y, lane = threadIdx.x & 15, parity = (threadIdx.x >> 4) & 1;
  const int begin = blockIdx.x * 256 + (threadIdx.x >> 5) * 32;
  const int live = (pos + r + 4) / 4;
  if (begin >= live) return;
  float sums[2]{};
#pragma unroll
  for (int h = 0; h < 32; h += 16) {
    const int head = r * 32 + h;
    I8 dot[2]{};
#pragma unroll
    for (int d = 0; d < 16; d += 2) {
      const I2 a = *reinterpret_cast<const I2*>(p.q[head + lane].word + d);
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const int c = min(begin + lane + t * 16, live - 1);
        const I2 b = *reinterpret_cast<const I2*>(p.k[c].word + d);
        dot[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, dot[t], false);
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = p.qw[head + 2 * j + parity];
#pragma unroll
      for (int t = 0; t < 2; ++t) sums[t] = fmaf(float(max(0, dot[t][j])), w, sums[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int c = begin + lane + t * 16;
    const float sum = sums[t] + __shfl_xor(sums[t], 16);
    if (!parity && c < live) scores[size_t(r) * pitch + c] = sum * p.ks[c];
  }
#endif
}

__global__ void Glm5NextDsaClearPoolsKernel(float* scores, int pos, size_t stride) {
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < (pos + r + 1) / 4) scores[size_t(r) * stride + c] = -INFINITY;
}

// Each wave owns 16 complete pools. Preserve the BF16 reference's four
// head sums and addition order. The selector handles the partial tail separately.
__global__ void __launch_bounds__(256) Glm5NextDsaRefineKernel(
    const float* q, const float* weights, const uint16_t* keys, const int* ids, size_t pitch, float* scores) {
#if defined(__HIP_DEVICE_COMPILE__)
  using B16 = short __attribute__((ext_vector_type(16)));
  using F8 = float __attribute__((ext_vector_type(8)));
  const int r = blockIdx.y, tid = threadIdx.x, lane = tid & 15, parity = (tid >> 4) & 1;
  const int slot = blockIdx.x * 128 + (tid >> 5) * 16 + lane;
  const int col = ids[size_t(r) * kDsaCandidateStride + 4 * slot] / 4;
  alignas(16) __shared__ uint16_t query[32][136];
#pragma unroll
  for (int h = 0; h < 32; h += 8) {
    const int head = h + tid / 32, off = (tid & 31) * 4;
    const auto x = *reinterpret_cast<const float4*>(q + (r * 32 + head) * 128 + off);
    *reinterpret_cast<ushort4*>(&query[head][off]) = make_ushort4(
        DsaF32ToBf16(x.x), DsaF32ToBf16(x.y), DsaF32ToBf16(x.z), DsaF32ToBf16(x.w));
  }
  __syncthreads();
  F8 dot[2]{};
#pragma unroll
  for (int d = 0; d < 128; d += 16) {
    const B16 b = *reinterpret_cast<const B16*>(keys + col * 128 + d);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      B16 a;
      __builtin_memcpy(&a, &query[h * 16 + lane][d], sizeof(a));
      dot[h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, dot[h]);
    }
  }
  float sum[2]{};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float sc = dot[h][j] * rsqrtf(128.0f);
      const float w = weights[r * 32 + h * 16 + 2 * j + parity] * rsqrtf(32.0f);
      if (sc > 0.0f) sum[h] = fmaf(w, sc, sum[h]);
    }
  }
  const float a = sum[0] + __shfl_xor(sum[0], 16);
  const float b = __shfl_xor(sum[1], 16);
  if (!parity) scores[size_t(r) * pitch + col] = (a + sum[1]) + b;
#endif
}

inline void LaunchDsaScreen(DsaIu4View p, const float* q, const float* weights, const uint16_t* keys,
                            int rows, int pos, int cols, size_t pitch, float* scores, hipStream_t stream) {
  Glm5NextDsaPackIu4Kernel<<<(rows * 32 + cols + 7) / 8, 256, 0, stream>>>(q, weights, keys, rows * 32, cols, p);
  Glm5NextDsaScoreIu4Kernel<<<dim3((cols + 255) / 256, rows), 256, 0, stream>>>(p, pos, pitch, scores);
}

inline void LaunchDsaScores32(const float* q, const float* weights, const uint16_t* keys,
                              int rows, int pos, int pool, int cols, size_t pitch,
                              float* scores, float* scratch, hipStream_t stream) {
  if (rows < 1 || rows > 512 || pos < 0 || pool != 4 || cols < 1 || cols > kDsaPrefillMaxKeys / 4 || pitch < size_t(cols) ||
      size_t(cols) != (size_t(pos) + rows + pool - 1) / pool) {
    throw std::invalid_argument("invalid DSA score dimensions");
  }
  if (!scratch || pos / 4 < kDsaCandidates || cols < 4096 || crucible::NumericsExact()) {
    const dim3 grid((cols + 63) / 64, (rows + 7) / 8);
    Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8><<<grid, 256, 0, stream>>>(
        q, weights, keys, rows, pos, pool, cols, pitch, scores);
    return;
  }
  LaunchDsaScreen({scratch, rows, cols}, q, weights, keys, rows, pos, cols, pitch, scores, stream);
  // The packed operands are dead after screening. Reuse their allocation for the shortlist.
  int* ids = reinterpret_cast<int*>(scratch);
  Glm5NextDsaSelectPools4Kernel<<<rows, 256, 0, stream>>>(scores, pitch, rows, pos, 4 * kDsaCandidates,
      kDsaCandidateStride, ids, ids + size_t(rows) * kDsaCandidateStride);
  Glm5NextDsaClearPoolsKernel<<<dim3((cols + 255) / 256, rows), 256, 0, stream>>>(scores, pos, pitch);
  Glm5NextDsaRefineKernel<<<dim3(kDsaCandidates / 128, rows), 256, 0, stream>>>(q, weights, keys, ids, pitch, scores);
}

}  // namespace crucible::glm5next
