// SPDX-License-Identifier: Apache-2.0
// Tiled vision attention for the Muse-Glimmer tower: 16 heads of 96 dimensions, 13 global and 37 windowed layers.
#pragma once

#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/common.h"
#include "../../layers/numerics.h"
#include "gpu_lane_ops.h"
#include "state.h"

namespace crucible::muse_glimmer::vision {
using F4 = float __attribute__((ext_vector_type(4)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));

inline constexpr int kDim = 96, kFrags = kDim / 16;            // six 16-column WMMA fragments
inline constexpr int kKeyTile = 16, kQueryBlock = 128, kFp32Queries = 64;
inline constexpr int kTileH16 = 2 * kDim;                      // K[6][16][16], then V^T[96][16], as GemmH16
inline constexpr size_t kTileBytes = size_t(kTileH16) * sizeof(GemmH16);    // 6,144 bytes for 16 keys of one head
inline constexpr float kProbabilityScale = 32768.f;            // keeps small probabilities normal in FP16
inline constexpr float kLog2Scale = 1.4426950408889634f / 9.797958971132712f;  // log2(e) / sqrt(96)

inline constexpr size_t PackedBytes(int n, int heads) {
  return size_t((n + kKeyTile - 1) / kKeyTile) * size_t(heads) * kTileBytes;
}

// Pack 16 keys of one head as K[6][16][16] and V^T[96][16]. A head with a Q, K or V outside the FP16 range
// (or a NaN) sets wide[h]; the FP32 kernel then computes that head. LDS 3,136 bytes.
__global__ void __launch_bounds__(192) PackKv(const float* __restrict__ q, const float* __restrict__ k,
                                              const float* __restrict__ v, int n, int heads,
                                              _Float16* __restrict__ packed, int* __restrict__ wide) {
  __shared__ _Float16 vt[kKeyTile][kDim + 2];
  constexpr int groups = kDim / 8;
  const int tid = threadIdx.x, row = tid / groups, dim = (tid % groups) * 8;
  // Adjacent groups read neighboring heads of the same patches instead of striding by a full patch.
  const int t = blockIdx.y * kKeyTile + row, h = blockIdx.x;
  auto* tile = reinterpret_cast<H8*>(packed + (size_t(h) * gridDim.y + blockIdx.y) * (kTileBytes / 2));
  H8 key = {}, val = {};
  if (t < n) {
    const size_t off = (size_t(t) * heads + h) * kDim + dim;
    const GemmF8 qf = *reinterpret_cast<const GemmF8*>(q + off);
    const GemmF8 kf = *reinterpret_cast<const GemmF8*>(k + off), vf = *reinterpret_cast<const GemmF8*>(v + off);
    bool fits = true;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      fits &= fabsf(qf[i]) <= 65504.f && fabsf(kf[i]) <= 65504.f && fabsf(vf[i]) <= 65504.f;
    }
    if (!fits) atomicOr(wide + h, 1);
    key = __builtin_convertvector(kf, H8);
    val = __builtin_convertvector(vf, H8);
  }
  tile[(dim / 16) * 32 + row * 2 + (tid & 1)] = key;
#pragma unroll
  for (int i = 0; i < 8; ++i) vt[row][dim + i] = val[i];
  GemmGroupSync();
  H8 out;
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = vt[(tid & 1) * 8 + i][tid >> 1];
  tile[kDim * 2 + tid] = out;
}

// 128 queries of one head, 32 keys for each step. A windowed layer reads the tiles that cover the windows of the
// block and masks each key outside the window of its query, so both layer types share one packed layout.
// LDS 24,576 bytes: two panels of 32 keys (K and V^T).
template <bool Full>
__global__ void __launch_bounds__(256) AttentionWmma(const float* __restrict__ query,
                                                     const GemmH16* __restrict__ kv,
                                                     const VisionPatch* __restrict__ order, int n, int heads,
                                                     float* __restrict__ out, const int* __restrict__ wide) {
  __shared__ GemmH16 panel[2][2 * kTileH16];
  const int h = blockIdx.y;
  if (wide[h]) return;
  const int tid = threadIdx.x, col = tid & 15, odd = (tid >> 4) & 1;
  const int start = blockIdx.x * kQueryBlock, t = start + (tid >> 5) * 16 + col, row = min(t, n - 1);
  const int tiles = (n + kKeyTile - 1) / kKeyTile;
  const int lo = Full ? 0 : order[row].begin, hi = Full ? n : order[row].end;
  // Windows are contiguous and ascend, so the first and the last query give the range of the block.
  const int first = Full ? 0 : order[start].begin / kKeyTile;
  const int last = Full ? tiles : (order[min(start + kQueryBlock, n) - 1].end + kKeyTile - 1) / kKeyTile;
  const auto* src = query + (size_t(row) * heads + h) * kDim;
  GemmH16 q[kFrags];
#pragma unroll
  for (int i = 0; i < kFrags; ++i) {
    using F16 = float __attribute__((ext_vector_type(16)));
    q[i] = __builtin_convertvector(reinterpret_cast<const F16*>(src)[i], GemmH16);
  }
  float peak = -INFINITY, denom = 0.f;
  GemmF8 value[kFrags] = {};
  // Each lane moves 48 bytes: 256 x 48 = 12,288 bytes = one 32-key panel.
  const auto* head = reinterpret_cast<const H8*>(kv + size_t(h) * tiles * kTileH16);
  const int end = last * kTileH16 * 2;
  struct Lane { H8 x[3]; };
  auto fetch = [&](int tile) {
    Lane l;
#pragma unroll
    for (int i = 0; i < 3; ++i) l.x[i] = head[min(tile * kTileH16 * 2 + i * 256 + tid, end - 1)];
    return l;
  };
  auto stage = [&](int s, const Lane& l) {
#pragma unroll
    for (int i = 0; i < 3; ++i) reinterpret_cast<H8*>(panel[s])[i * 256 + tid] = l.x[i];
  };
  stage(0, fetch(first));
#pragma nounroll
  for (int base = first; base < last; base += 2) {
    const int s = ((base - first) / 2) & 1;
    const Lane next = fetch(min(base + 2, last - 1));
    GemmGroupSync();
    GemmF8 scores[2] = {};
    float maximum = peak;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int i = 0; i < kFrags; ++i) {
        const GemmH16 key = panel[s][j * kTileH16 + i * 16 + col];
        scores[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(key, q[i], scores[j]);
        __builtin_amdgcn_sched_barrier(0);  // Limit live fragments and register pressure.
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int key = (base + j) * kKeyTile + 2 * i + odd;
        const bool seen = key >= lo && key < hi && base + j < last;
        if (!seen) scores[j][i] = -INFINITY;
        maximum = fmaxf(maximum, scores[j][i]);
      }
    }
    maximum = fmaxf(maximum, LaneXor<16>(maximum));
    // A step can hold no key of this query's window. Then every weight is zero and the state stays.
    const bool none = maximum == -INFINITY;
    const float alpha = none ? 1.f : exp2f((peak - maximum) * kLog2Scale);
    float mass = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      GemmH16 prob;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float p = none ? 0.f : exp2f((scores[j][i] - maximum) * kLog2Scale);
        const unsigned a = __builtin_bit_cast(unsigned short, _Float16(p * kProbabilityScale));
        const unsigned b = LaneXor<16>(a);
        const unsigned pair = odd ? (a << 16) | b : (b << 16) | a;
        __builtin_memcpy(reinterpret_cast<char*>(&prob) + i * sizeof(pair), &pair, sizeof(pair));
        mass += p;
      }
#pragma unroll
      for (int i = 0; i < kFrags; ++i) {
        const GemmH16 val = panel[s][j * kTileH16 + kDim + i * 16 + col];
        value[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(val, prob, j ? value[i] : value[i] * alpha);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    denom = denom * alpha + (mass + LaneXor<16>(mass));
    peak = maximum;
    stage(s ^ 1, next);
  }
  if (t >= n) return;
  float* dst = out + (size_t(t) * heads + h) * kDim;
#pragma unroll
  for (int i = 0; i < kFrags; ++i) {
#pragma unroll
    for (int d = 0; d < 8; ++d) dst[16 * i + 2 * d + odd] = value[i][d] / (denom * kProbabilityScale);
  }
}

// FP32 tile: 64 queries and 32 keys. Eight lanes own four queries; each lane owns four keys and twelve channels.
// This is the exact vision baseline. Tile reductions can round differently from the old serial sum.
// Compensate both sums to retain long tails. A nonnull mask selects only heads outside FP16 range.
// LDS 49,152 bytes: Q^T 24,576, K^T 12,288, V 12,288.
template <bool Full>
__global__ void __launch_bounds__(128) AttentionFp32(const float* __restrict__ q, const float* __restrict__ k,
                                                     const float* __restrict__ v,
                                                     const VisionPatch* __restrict__ order, int n, int heads,
                                                     float* __restrict__ out, const int* __restrict__ only) {
  constexpr int kC4 = kDim / 4, kQueries = kFp32Queries, kKeys = 32;
  __shared__ F4 qs[kDim][kQueries / 4], ks[kDim][kKeys / 4], vs[kKeys][kC4];
  const int tid = threadIdx.x, h = blockIdx.y, qi = tid / 8, lane = tid & 7;
  if (only && !only[h]) return;
  const int start = blockIdx.x * kQueries;
#pragma unroll 1
  for (int idx = tid; idx < kQueries * kC4; idx += 128) {
    const int r = idx / kC4, c = idx % kC4;
    const F4 x = reinterpret_cast<const F4*>(q + (size_t(min(start + r, n - 1)) * heads + h) * kDim)[c];
#pragma unroll
    for (int z = 0; z < 4; ++z) reinterpret_cast<float*>(qs[4 * c + z])[r] = x[z];
  }
  int lo[4], hi[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = min(start + qi * 4 + i, n - 1);
    lo[i] = Full ? 0 : order[row].begin;
    hi[i] = Full ? n : order[row].end;
  }
  const int first = Full ? 0 : order[start].begin, last = Full ? n : order[min(start + kQueries, n) - 1].end;
  F4 value[4][3] = {}, correction[4][3] = {};
  float peak[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, denom[4] = {}, error[4] = {};
  for (int key = first; key < last; key += kKeys) {
    GemmGroupSync();
#pragma unroll 1
    for (int idx = tid; idx < kKeys * kC4; idx += 128) {
      const int r = idx / kC4, c = idx % kC4;
      const size_t off = (size_t(min(key + r, n - 1)) * heads + h) * kDim;
      const F4 x = reinterpret_cast<const F4*>(k + off)[c];
      vs[r][c] = reinterpret_cast<const F4*>(v + off)[c];
#pragma unroll
      for (int z = 0; z < 4; ++z) reinterpret_cast<float*>(ks[4 * c + z])[r] = x[z];
    }
    GemmGroupSync();
    F4 score[4] = {};
#pragma unroll 8
    for (int d = 0; d < kDim; ++d) {
      const F4 a = qs[d][qi], b = ks[d][lane];
#pragma unroll
      for (int i = 0; i < 4; ++i) score[i] += a[i] * b;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float maximum = peak[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int index = key + 4 * lane + j;
        if (index < lo[i] || index >= hi[i]) score[i][j] = -INFINITY;
        maximum = fmaxf(maximum, score[i][j]);
      }
      maximum = fmaxf(maximum, LaneXor<4>(maximum));
      maximum = fmaxf(maximum, LaneXor<2>(maximum));
      maximum = fmaxf(maximum, LaneXor<1>(maximum));
      // A visible tile of NaNs must reach the encoder's finite check. fmaxf alone can hide it.
      const bool none = !Full && key + kKeys <= lo[i];
      const float alpha = none ? 1.f : exp2f((peak[i] - maximum) * kLog2Scale);
      peak[i] = maximum;
      float mass = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        score[i][j] = none ? 0.f : exp2f((score[i][j] - maximum) * kLog2Scale);
        mass += score[i][j];
      }
      const float prev = denom[i] * alpha, delta = mass - error[i] * alpha;
      denom[i] = prev + delta;
      error[i] = (denom[i] - prev) - delta;
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        value[i][c] *= alpha;
        correction[i][c] *= alpha;
      }
    }
    F4 tile[4][3] = {};
#pragma unroll 2
    for (int j = 0; j < kKeys; ++j) {
      const F4 a = vs[j][lane], b = vs[j][lane + 8], c = vs[j][lane + 16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float prob = __shfl(score[i][j % 4], j / 4, 8);
        tile[i][0] += prob * a;
        tile[i][1] += prob * b;
        tile[i][2] += prob * c;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const F4 prev = value[i][c], delta = tile[i][c] - correction[i][c];
        value[i][c] = prev + delta;
        correction[i][c] = (value[i][c] - prev) - delta;
      }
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
      auto* dst = reinterpret_cast<F4*>(out + (size_t(t) * heads + h) * kDim);
#pragma unroll
      for (int c = 0; c < 3; ++c) dst[lane + 8 * c] = value[i][c] / sum;
    }
  }
}

// spare: device bytes after Q, K and V in VisionWorkspace::tmp. The next user of tmp is the output projection.
inline void LaunchAttention(const float* q, const float* k, const float* v, const VisionPatch* order, int n,
                            int heads, bool full, void* spare, size_t spare_bytes, float* out, bool exact,
                            hipStream_t stream) {
  const size_t packed = PackedBytes(n, heads);
  const bool fast = spare && !exact && !crucible::NumericsExact() && packed + heads * sizeof(int) <= spare_bytes;
  int* wide = nullptr;
  if (fast) {
    wide = reinterpret_cast<int*>(static_cast<char*>(spare) + packed);
    HIP_OK(hipMemsetAsync(wide, 0, heads * sizeof(int), stream));
    PackKv<<<dim3(heads, (n + kKeyTile - 1) / kKeyTile), 192, 0, stream>>>(
        q, k, v, n, heads, static_cast<_Float16*>(spare), wide);
    HIP_OK(hipGetLastError());
    const dim3 grid((n + kQueryBlock - 1) / kQueryBlock, heads);
    const auto* kv = static_cast<const GemmH16*>(spare);
    if (full) AttentionWmma<true><<<grid, 256, 0, stream>>>(q, kv, order, n, heads, out, wide);
    else AttentionWmma<false><<<grid, 256, 0, stream>>>(q, kv, order, n, heads, out, wide);
    HIP_OK(hipGetLastError());
  }
  const dim3 grid((n + kFp32Queries - 1) / kFp32Queries, heads);
  if (full) AttentionFp32<true><<<grid, 128, 0, stream>>>(q, k, v, order, n, heads, out, wide);
  else AttentionFp32<false><<<grid, 128, 0, stream>>>(q, k, v, order, n, heads, out, wide);
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::muse_glimmer::vision
