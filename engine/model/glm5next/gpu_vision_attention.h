// Full, non-causal attention for the flattened GLM image. Each query sees all patches.
#pragma once

#include "gpu_vision_dense.h"
#include "gpu_vision_kernels.h"

namespace crucible::glm5next::vision {
// Scale only the numerator. This power of two keeps small probabilities representable in FP16.
inline constexpr float kProbabilityScale = 32768.f;
inline constexpr float kLog2Scale = 1.4426950408889634f / 8.f;  // log2(e) / sqrt(64)

// Pack each 16-key tile as K[4][16][16], V^T[64][16]. The QKV projection is dead
// at this point. Even with the tail pad this fits in its three FP32 planes.
__global__ void __launch_bounds__(128) PackKv(const float* __restrict__ k, const float* __restrict__ v,
                                              int n, int heads, _Float16* __restrict__ packed) {
  __shared__ _Float16 vt[16][66];
  const int tid = threadIdx.x, row = tid / 8, dim = (tid % 8) * 8;
  const int t = blockIdx.x * 16 + row, h = blockIdx.y;
  auto* tile = packed + (size_t(h) * gridDim.x + blockIdx.x) * 2048;
  using H8 = _Float16 __attribute__((ext_vector_type(8)));
  H8 key = {}, val = {};
  if (t < n) {
    const size_t off = (size_t(t) * heads + h) * 64 + dim;
    key = __builtin_convertvector(*reinterpret_cast<const GemmF8*>(k + off), H8);
    val = __builtin_convertvector(*reinterpret_cast<const GemmF8*>(v + off), H8);
  }
  reinterpret_cast<H8*>(tile)[(dim / 16) * 32 + row * 2 + (tid & 1)] = key;
#pragma unroll
  for (int i = 0; i < 8; ++i) vt[row][dim + i] = val[i];
  GemmGroupSync();
  H8 out;
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = vt[(tid & 1) * 8 + i][tid >> 1];
  reinterpret_cast<H8*>(tile)[128 + tid] = out;
}

// As in Hy4VisBidirectionalAttnKernel, compute K Q^T and V^T P. Two lanes
// share a query. They exchange only a maximum, a mass, and the odd/even probabilities.
__global__ void __launch_bounds__(256) AttentionWmma(const float* __restrict__ query,
                                                      const GemmH16* __restrict__ kv, int n,
                                                      int heads, float* __restrict__ out) {
  __shared__ GemmH16 panel[2][256];
  const int tid = threadIdx.x, col = tid & 15, odd = (tid >> 4) & 1;
  const int t = blockIdx.x * 128 + (tid >> 5) * 16 + col, h = blockIdx.y;
  const int tiles = (n + 15) / 16;
  const auto* src = query + (size_t(min(t, n - 1)) * heads + h) * 64;
  GemmH16 q[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    using F16 = float __attribute__((ext_vector_type(16)));
    q[i] = __builtin_convertvector(reinterpret_cast<const F16*>(src)[i], GemmH16);
  }
  float peak = -INFINITY, denom = 0.f;
  GemmF8 value[4] = {};
  const auto* head = kv + size_t(h) * tiles * 128;
  panel[0][tid] = head[min(tid, tiles * 128 - 1)];
#pragma nounroll
  for (int base = 0; base < tiles; base += 2) {
    const int s = (base / 2) & 1;
    const GemmH16 next = head[min((base + 2) * 128 + tid, tiles * 128 - 1)];
    GemmGroupSync();
    GemmF8 scores[2] = {};
    float maximum = peak;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const GemmH16 key = panel[s][j * 128 + i * 16 + col];
        scores[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(key, q[i], scores[j]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int key = (base + j) * 16 + 2 * i + odd;
        scores[j][i] *= kLog2Scale;
        if (base * 16 + 32 > n && key >= n) scores[j][i] = -INFINITY;
        maximum = fmaxf(maximum, scores[j][i]);
      }
    }
    maximum = fmaxf(maximum, LaneXor<16>(maximum));
    const float alpha = exp2f(peak - maximum);
    peak = maximum;
    float mass = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      GemmH16 prob;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float p = exp2f(scores[j][i] - peak);
        const unsigned lo = __builtin_bit_cast(unsigned short, _Float16(p * kProbabilityScale));
        const unsigned hi = LaneXor<16>(lo);
        reinterpret_cast<unsigned*>(&prob)[i] = odd ? (lo << 16) | hi : (hi << 16) | lo;
        mass += p;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const GemmH16 val = panel[s][j * 128 + 64 + i * 16 + col];
        value[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(val, prob, j ? value[i] : value[i] * alpha);
      }
    }
    denom = denom * alpha + (mass + LaneXor<16>(mass));
    panel[s ^ 1][tid] = next;
  }
  if (t >= n) return;
  float* dst = out + (size_t(t) * heads + h) * 64;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int d = 0; d < 8; ++d) dst[16 * i + 2 * d + odd] = value[i][d] / (denom * kProbabilityScale);
  }
}

// A group of eight lanes owns four queries, four keys per lane and eight
// output channels per lane. Transpose Q and K once in LDS for outer products.
__global__ void __launch_bounds__(128) AttentionFp32(const float* __restrict__ q, const float* __restrict__ k,
                                                      const float* __restrict__ v, int n, int heads,
                                                      float* __restrict__ out) {
  __shared__ F4 qs[64][16], ks[64][8], vs[32][16];
  const int tid = threadIdx.x, h = blockIdx.y, qi = tid / 8, lane = tid & 7;
  const int start = blockIdx.x * 64, r = tid / 16, c = tid % 16;
#pragma unroll
  for (int i = 0; i < 64; i += 8) {
    const size_t off = (size_t(min(start + r + i, n - 1)) * heads + h) * 64;
    const F4 x = reinterpret_cast<const F4*>(q + off)[c];
#pragma unroll
    for (int z = 0; z < 4; ++z) reinterpret_cast<float*>(qs[4 * c + z])[r + i] = x[z];
  }
  F4 value[4][2] = {};
  float peak[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, denom[4] = {}, error[4] = {};
  for (int key = 0; key < n; key += 32) {
    GemmGroupSync();
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
      const size_t off = (size_t(min(key + r + i, n - 1)) * heads + h) * 64;
      const F4 x = reinterpret_cast<const F4*>(k + off)[c];
      vs[r + i][c] = reinterpret_cast<const F4*>(v + off)[c];
#pragma unroll
      for (int z = 0; z < 4; ++z) reinterpret_cast<float*>(ks[4 * c + z])[r + i] = x[z];
    }
    GemmGroupSync();
    F4 score[4] = {};
#pragma unroll 8
    for (int d = 0; d < 64; ++d) {
      const F4 a = qs[d][qi], b = ks[d][lane];
#pragma unroll
      for (int i = 0; i < 4; ++i) score[i] += a[i] * b;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float maximum = peak[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        score[i][j] = key + 4 * lane + j < n ? score[i][j] * kLog2Scale : -INFINITY;
        maximum = fmaxf(maximum, score[i][j]);
      }
      maximum = fmaxf(maximum, LaneXor<4>(maximum));
      maximum = fmaxf(maximum, LaneXor<2>(maximum));
      maximum = fmaxf(maximum, LaneXor<1>(maximum));
      const float alpha = exp2f(peak[i] - maximum);
      peak[i] = maximum;
      float mass = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        score[i][j] = exp2f(score[i][j] - maximum);
        mass += score[i][j];
      }
      const float prev = denom[i] * alpha, delta = mass - error[i] * alpha;
      denom[i] = prev + delta;
      error[i] = (denom[i] - prev) - delta;
      value[i][0] *= alpha;
      value[i][1] *= alpha;
    }
    // Sum the tile before adding it to a much larger running numerator.
    F4 tile[4][2] = {};
#pragma unroll 4
    for (int j = 0; j < 32; ++j) {
      const F4 a = vs[j][lane], b = vs[j][lane + 8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float prob = __shfl(score[i][j % 4], j / 4, 8);
        tile[i][0] += prob * a;
        tile[i][1] += prob * b;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      value[i][0] += tile[i][0];
      value[i][1] += tile[i][1];
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int t = start + qi * 4 + i;
    float sum = denom[i];
    sum += LaneXor<4>(sum);
    sum += LaneXor<2>(sum);
    sum += LaneXor<1>(sum);
    if (t < n) {
      auto* dst = reinterpret_cast<F4*>(out + (size_t(t) * heads + h) * 64);
      dst[lane] = value[i][0] / sum;
      dst[lane + 8] = value[i][1] / sum;
    }
  }
}

// Full bidirectional multi-head self-attention for vision patches [N, heads, head_dim] (head_dim <= 128).
// Online softmax with LDS-tiled K/V (8 waves/block = 8 queries/block, 16 K/V rows/tile = 16 KiB LDS).
// Grid: (ceil(N / 8), heads), Block: 256. SCRATCH=0.
__global__ void __launch_bounds__(256) AttentionVariableDim(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    int n, int heads, int head_dim, float* __restrict__ out) {
  constexpr int kQTile = 8;
  constexpr int kKvTile = 16;
  constexpr int kMaxD = 128;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = int(blockIdx.y);
  const int t = int(blockIdx.x) * kQTile + warp;
  const int hidden = heads * head_dim;
  const float scale = rsqrtf(float(head_dim));

  float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
  float o_reg[4] = {}, residual[4] = {};
  if (t < n) {
    const float* q_ptr = q + size_t(t) * size_t(hidden) + size_t(h * head_dim);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = lane + c * 32;
      if (d < head_dim) q_reg[c] = q_ptr[d];
    }
  }

  float m_val = -INFINITY;
  float l_val = 0.0f, correction = 0.0f;

  __shared__ float s_k[kKvTile][kMaxD];
  __shared__ float s_v[kKvTile][kMaxD];

  for (int kv_base = 0; kv_base < n; kv_base += kKvTile) {
    const int tile_len = min(kKvTile, n - kv_base);
    // Cooperative load of tile_len * head_dim elements by 256 threads.
    for (int idx = tid; idx < tile_len * head_dim; idx += 256) {
      const int r = idx / head_dim;
      const int d = idx - r * head_dim;
      const size_t off = size_t(kv_base + r) * size_t(hidden) + size_t(h * head_dim + d);
      s_k[r][d] = k[off];
      s_v[r][d] = v[off];
    }
    __syncthreads();

    if (t < n) {
      float score[kKvTile];
      float peak = m_val;
#pragma unroll
      for (int r = 0; r < kKvTile; ++r) {
        float dot = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int d = lane + c * 32;
          if (r < tile_len && d < head_dim) dot = fmaf(q_reg[c], s_k[r][d], dot);
        }
        score[r] = r < tile_len ? LaneSum(dot) * scale : -INFINITY;
        peak = fmaxf(peak, score[r]);
      }
      const float alpha = expf(m_val - peak);
      float mass = 0.f, tile[4] = {};
#pragma unroll
      for (int r = 0; r < kKvTile; ++r) {
        const float p = expf(score[r] - peak);
        mass += p;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int d = lane + c * 32;
          if (r < tile_len && d < head_dim) tile[c] += p * s_v[r][d];
        }
      }
      // Retain a long tail even when each term is less than one ULP of the peak mass.
      const float prev = l_val * alpha, delta = mass - correction * alpha;
      l_val = prev + delta;
      correction = (l_val - prev) - delta;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float scaled = o_reg[c] * alpha, update = tile[c] - residual[c] * alpha;
        o_reg[c] = scaled + update;
        residual[c] = (o_reg[c] - scaled) - update;
      }
      m_val = peak;
    }
    __syncthreads();
  }

  if (t < n) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float* o_ptr = out + size_t(t) * size_t(hidden) + size_t(h * head_dim);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int d = lane + c * 32;
      if (d < head_dim) o_ptr[d] = o_reg[c] * inv_l;
    }
  }
}
}  // namespace crucible::glm5next::vision

namespace crucible::glm5next {
inline void LaunchGlm5NextVisionAttention(const float* q, const float* k, const float* v, int n, int heads,
                                          int dim, float* pack, float* out, hipStream_t stream) {
  if (dim == 64 && n >= 8 && pack && !NumericsExact()) {
    vision::PackKv<<<dim3((n + 15) / 16, heads), 128, 0, stream>>>(k, v, n, heads, reinterpret_cast<_Float16*>(pack));
    HIP_OK(hipGetLastError());
    vision::AttentionWmma<<<dim3((n + 127) / 128, heads), 256, 0, stream>>>(
        q, reinterpret_cast<const GemmH16*>(pack), n, heads, out);
  } else if (dim == 64) {
    vision::AttentionFp32<<<dim3((n + 63) / 64, heads), 128, 0, stream>>>(q, k, v, n, heads, out);
  } else {
    vision::AttentionVariableDim<<<dim3((n + 7) / 8, heads), 256, 0, stream>>>(q, k, v, n, heads, dim, out);
  }
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::glm5next
