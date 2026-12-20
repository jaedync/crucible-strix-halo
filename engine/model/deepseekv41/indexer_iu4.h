// Orthonormal 128-point Hadamard-rotated symmetric INT4 Lightning Indexer for deepseek_v41.
// Uses RDNA3 v_wmma_i32_16x16x16_iu4_w32 at 32 keys per wave (256 keys per workgroup) on the default
// (non-exact) path, preserving exact FP32 scoring under CRUCIBLE_EXACT=1 and falling back per tile to
// Dsv41TiledIndexKernel whenever any query row or key block is non-finite or outside [1e-15, 1e15].
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#define DSV41_IU4_HD __host__ __device__
#else
#define DSV41_IU4_HD
#endif

namespace crucible::deepseekv41 {

inline constexpr int kIu4IndexHeads = 32;
inline constexpr int kIu4IndexHeadDim = 128;
inline constexpr int kIu4KeysPerWave = 32;
inline constexpr int kIu4KeysPerBlock = 256;
inline constexpr float kIu4QMax = 7.0f;
// Keep scale_q * scale_k = (amax_q/7) * (amax_k/7) strictly inside normal FP32 without overflow or subnormal flush.
inline constexpr float kIu4AmaxMin = 1e-15f;
inline constexpr float kIu4AmaxMax = 1e15f;

// Scratch words (FP32 units): 64 B (16 floats) of packed INT4 nibbles + 1 FP32 scale per vector,
// plus one fallback flag per 8-key tile and one per 32-head query row.
// At rows=8, keys=1,048,576: 17,961,224 floats (71,844,896 B = 68.52 MiB).
inline size_t Iu4IndexFloats(int rows, int keys) {
  if (rows <= 0 || keys <= 0) return 0u;
  const size_t vectors = static_cast<size_t>(rows) * static_cast<size_t>(kIu4IndexHeads) + static_cast<size_t>(keys);
  return vectors * 17u + (static_cast<size_t>(keys) + 7u) / 8u + static_cast<size_t>(rows);
}

inline bool UseIu4Index(int batch, int rows, int keys, size_t capacity) {
  return batch >= 16 && rows >= 8 && keys >= 128 && Iu4IndexFloats(rows, keys) <= capacity;
}

DSV41_IU4_HD inline bool Iu4AmaxNeedsFallback(float amax) {
  return !(amax >= 0.0f && amax <= kIu4AmaxMax) || (amax > 0.0f && amax < kIu4AmaxMin);
}

DSV41_IU4_HD inline uint16_t Iu4Pack4Nibbles(int q0, int q1, int q2, int q3) {
  return static_cast<uint16_t>((q0 & 0xF) | ((q1 & 0xF) << 4) | ((q2 & 0xF) << 8) | ((q3 & 0xF) << 12));
}

DSV41_IU4_HD inline int Iu4UnpackNibble(uint16_t packed, int idx) {
  const int u = (static_cast<int>(packed) >> (4 * idx)) & 0xF;
  return (u & 8) ? (u - 16) : u;
}

DSV41_IU4_HD inline uint16_t Iu4Quantize4(const float rot[4], float inv_scale) {
  int qv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float clamped = rot[i] * inv_scale;
    const float bounded = clamped < -kIu4QMax ? -kIu4QMax : (clamped > kIu4QMax ? kIu4QMax : clamped);
#if defined(__HIP_DEVICE_COMPILE__)
    qv[i] = static_cast<int>(rintf(bounded));
#else
    qv[i] = static_cast<int>(std::rint(bounded));
#endif
  }
  return Iu4Pack4Nibbles(qv[0], qv[1], qv[2], qv[3]);
}

}  // namespace crucible::deepseekv41

#if defined(__HIPCC__)

#include <stdexcept>
#include <string>

#include "tiled_index.h"

namespace crucible::deepseekv41 {

// Rotate each 128-element query head and compressed key via the orthonormal EXL3 128-point transform
// (crucible::LinOutLane<true> with unit half scales) and pack 4 signed INT4 nibbles per lane in natural
// little-endian order matching v_wmma_i32_16x16x16_iu4_w32 I2 fragments.
__global__ void __launch_bounds__(256) Dsv41PackIu4IndexKernel(
    const float* __restrict__ q, Dsv41KvBank k, int cols, uint16_t* __restrict__ codes, float* __restrict__ scales,
    int* __restrict__ bad) {
  const int tile = blockIdx.x;
  const int key_blocks = (cols + 7) / 8;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  __shared__ int invalid[8];
  const bool query = tile >= key_blocks;
  const int start = query ? (tile - key_blocks) * kIu4IndexHeads : tile * 8;
  const int n_iters = query ? kIu4IndexHeads : 8;
  const __half ones[4] = {__float2half(1.0f), __float2half(1.0f), __float2half(1.0f), __float2half(1.0f)};

  int fail = 0;
  for (int n = wave; n < n_iters; n += 8) {
    const int row = start + n;
    // Wave-uniform exit: all 32 lanes of a wave share (query, start, n, cols), keeping LinOutLane<true> full-wave.
    if (!query && row >= cols) break;
    const size_t dst = query ? (static_cast<size_t>(cols) + static_cast<size_t>(row)) : static_cast<size_t>(row);

    float val[4];
    if (query) {
      const float4 q4 = *reinterpret_cast<const float4*>(q + static_cast<size_t>(row) * 128u + lane * 4u);
      val[0] = q4.x;
      val[1] = q4.y;
      val[2] = q4.z;
      val[3] = q4.w;
    } else {
      const auto* key = k.Row<true>(row, 128);
#pragma unroll
      for (int i = 0; i < 4; ++i) val[i] = k.Load<true>(key, 128, lane * 4 + i);
    }

    int lane_fail = 0;
    int any_nonzero = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      lane_fail |= !isfinite(val[i]);
      any_nonzero |= (val[i] != 0.0f);
    }

    float rot[4];
    crucible::LinOutLane<true>(val, ones, rot);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      lane_fail |= !isfinite(rot[i]);
      amax = fmaxf(amax, fabsf(rot[i]));
    }
    amax = Dsv41WaveMax(amax);

    const int subnormal_flush = (__any(any_nonzero) && amax == 0.0f) ? 1 : 0;
    const int row_fail = __any(lane_fail) || subnormal_flush || Iu4AmaxNeedsFallback(amax);
    fail |= row_fail;

    const float scale = (row_fail || amax == 0.0f) ? 0.0f : (amax * (1.0f / kIu4QMax));
    const float inv = (row_fail || amax == 0.0f) ? 0.0f : (kIu4QMax / amax);
    codes[dst * 32u + static_cast<size_t>(lane)] = row_fail ? 0u : Iu4Quantize4(rot, inv);
    if (lane == 0) scales[dst] = scale;
  }

  const int wave_bad = __any(fail);
  if (lane == 0) invalid[wave] = wave_bad;
  __syncthreads();
  if (threadIdx.x == 0) {
    int any_bad = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) any_bad |= invalid[i];
    bad[tile] = any_bad;
  }
}

// 32 keys per wave (256 keys per workgroup) INT4 WMMA Lightning Indexer.
// Keeps aux=0 on all global loads so L1/L2 caches reuse query fragments across key tiles and keys across rows.
__global__ void __launch_bounds__(256) Dsv41Iu4IndexKernel(
    const uint8_t* __restrict__ data, const float* __restrict__ weights, const float* __restrict__ scales,
    const int* __restrict__ lengths, const uint8_t* __restrict__ mask, int cols, float scale,
    float* __restrict__ scores, int score_stride = 0, int mask_stride = 0) {
  using I2 = int __attribute__((ext_vector_type(2)));
  using I8 = int __attribute__((ext_vector_type(8)));

  const int row = blockIdx.y;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 15;
  const int parity = (threadIdx.x >> 4) & 1;
  const int first = blockIdx.x * kIu4KeysPerBlock + wave * kIu4KeysPerWave;
  if (first >= cols) return;

  const int len = lengths[row];
  const int c0 = first + lane;
  const int c1 = first + 16 + lane;
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : cols);
  const size_t m_stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : cols);
  const size_t s_row_off = static_cast<size_t>(row) * s_stride;
  const size_t m_row_off = static_cast<size_t>(row) * m_stride;
  if (first >= len) {
    if (!parity) {
      if (c0 < cols) scores[s_row_off + static_cast<size_t>(c0)] = -INFINITY;
      if (c1 < cols) scores[s_row_off + static_cast<size_t>(c1)] = -INFINITY;
    }
    return;
  }

  const int key0 = min(c0, cols - 1);
  const int key1 = min(c1, cols - 1);
  const size_t q_head_base = static_cast<size_t>(cols) + static_cast<size_t>(row) * 32u;
  const size_t q_base0 = (q_head_base + static_cast<size_t>(lane)) * 64u;
  const size_t q_base1 = (q_head_base + 16u + static_cast<size_t>(lane)) * 64u;
  const size_t k_base0 = static_cast<size_t>(key0) * 64u;
  const size_t k_base1 = static_cast<size_t>(key1) * 64u;

  I8 dot0[2] = {};
  I8 dot1[2] = {};
#pragma unroll
  for (int db = 0; db < 64; db += 8) {
    const auto b0 = *reinterpret_cast<const I2*>(data + k_base0 + db);
    const auto b1 = *reinterpret_cast<const I2*>(data + k_base1 + db);
    const auto a0 = *reinterpret_cast<const I2*>(data + q_base0 + db);
    const auto a1 = *reinterpret_cast<const I2*>(data + q_base1 + db);
    dot0[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b0, dot0[0], false);
    dot0[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b0, dot0[1], false);
    dot1[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b1, dot1[0], false);
    dot1[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b1, dot1[1], false);
  }

  const float ks0 = scales[static_cast<size_t>(key0)];
  const float ks1 = scales[static_cast<size_t>(key1)];
  float p0[4] = {};
  float p1[4] = {};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int head = row * 32 + h * 16 + 2 * j + parity;
      const float w = weights[head] * scale;
      const float qs = scales[static_cast<size_t>(cols) + static_cast<size_t>(head)];
      const float v0 = static_cast<float>(dot0[h][j]) * (ks0 * qs);
      const float v1 = static_cast<float>(dot1[h][j]) * (ks1 * qs);
      const float n0 = fmaf(v0, w, p0[j & 3]);
      const float n1 = fmaf(v1, w, p1[j & 3]);
      p0[j & 3] = v0 > 0.0f ? n0 : p0[j & 3];
      p1[j & 3] = v1 > 0.0f ? n1 : p1[j & 3];
    }
  }

  const float s0 = (p0[0] + p0[2]) + (p0[1] + p0[3]);
  const float s1 = (p1[0] + p1[2]) + (p1[1] + p1[3]);
  const float tot0 = s0 + __shfl_xor(s0, 16);
  const float tot1 = s1 + __shfl_xor(s1, 16);
  if (!parity) {
    if (c0 < cols) {
      const size_t soff0 = s_row_off + static_cast<size_t>(c0);
      const size_t moff0 = m_row_off + static_cast<size_t>(c0);
      scores[soff0] = (c0 < len && (!mask || mask[moff0])) ? tot0 : -INFINITY;
    }
    if (c1 < cols) {
      const size_t soff1 = s_row_off + static_cast<size_t>(c1);
      const size_t moff1 = m_row_off + static_cast<size_t>(c1);
      scores[soff1] = (c1 < len && (!mask || mask[moff1])) ? tot1 : -INFINITY;
    }
  }
}

inline void RunIu4Index(const float* q, const float* weights, Dsv41KvBank keys, const int* lengths,
                        const uint8_t* mask, int rows, int cols, float scale, float* scratch, float* scores,
                        hipStream_t stream, int score_stride = 0, int mask_stride = 0) {
  if (rows <= 0 || cols <= 0) return;
  const size_t vectors = static_cast<size_t>(rows) * static_cast<size_t>(kIu4IndexHeads) + static_cast<size_t>(cols);
  const int key_blocks = (cols + 7) / 8;
  auto* codes = reinterpret_cast<uint16_t*>(scratch);
  auto* scales = scratch + vectors * 16u;
  auto* fallback = reinterpret_cast<int*>(scales + vectors);

  auto check = [](const char* op) {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("deepseek_v41 iu4 indexer launch failed (") + op +
                               "): " + hipGetErrorString(err));
    }
  };

  hipLaunchKernelGGL(Dsv41PackIu4IndexKernel, dim3(static_cast<unsigned>(key_blocks + rows)), dim3(256), 0, stream,
                     q, keys, cols, codes, scales, fallback);
  check("PackIu4Index");
  hipLaunchKernelGGL(Dsv41Iu4IndexKernel,
                     dim3(static_cast<unsigned>((cols + kIu4KeysPerBlock - 1) / kIu4KeysPerBlock),
                          static_cast<unsigned>(rows)),
                     dim3(256), 0, stream, reinterpret_cast<const uint8_t*>(codes), weights, scales, lengths, mask,
                     cols, scale, scores, score_stride, mask_stride);
  check("Iu4Index");
  hipLaunchKernelGGL(Dsv41TiledIndexKernel, dim3(static_cast<unsigned>(key_blocks), static_cast<unsigned>(rows)),
                     dim3(256), 0, stream, q, weights, keys, lengths, mask, cols, scale, scores, fallback,
                     score_stride, mask_stride);
  check("Iu4IndexFallback");
}

}  // namespace crucible::deepseekv41

#endif  // defined(__HIPCC__)
