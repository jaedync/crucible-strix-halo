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

inline size_t Iu4CandIndexFloats(int rows, int end_comp, int max_cand_blocks) {
  if (rows <= 0 || end_comp <= 0 || max_cand_blocks <= 0) return 0u;
  const size_t num_blocks = (static_cast<size_t>(end_comp) + 7u) / 8u;
  const size_t max_u_blocks =
      std::min(num_blocks, static_cast<size_t>(rows) * static_cast<size_t>(max_cand_blocks));
  const size_t max_u_keys = max_u_blocks * 8u;
  const size_t vectors = static_cast<size_t>(rows) * static_cast<size_t>(kIu4IndexHeads) + max_u_keys;
  const size_t present_floats = (num_blocks + 3u) / 4u;
  const size_t hdr_floats = (present_floats + num_blocks + max_u_blocks + 4u + 3u) & ~size_t(3u);
  return hdr_floats + vectors * 17u + max_u_blocks + static_cast<size_t>(rows);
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
    int* __restrict__ bad, int tile_offset = 0, int* __restrict__ fallback_any = nullptr) {
  const int tile = static_cast<int>(blockIdx.x) + tile_offset;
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
    if (any_bad && fallback_any != nullptr) atomicOr(fallback_any, 1);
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

// Row-fastest INT4 WMMA Lightning Indexer (W5-38): blockIdx.x = row, blockIdx.y = key tile (grid-strided).
// Keeps each 16 KiB packed key tile hot in L1/L2/MALL across all query rows in the chunk. 0-ULP identical.
// Grid: (rows, ClampGridDimY((cols + 255) / 256)), Block: 256.
__global__ void __launch_bounds__(256) Dsv41Iu4IndexReuseKernel(
    const uint8_t* __restrict__ data, const float* __restrict__ weights, const float* __restrict__ scales,
    const int* __restrict__ lengths, const uint8_t* __restrict__ mask, int rows, int cols, float scale,
    float* __restrict__ scores, int score_stride = 0, int mask_stride = 0) {
  using I2 = int __attribute__((ext_vector_type(2)));
  using I8 = int __attribute__((ext_vector_type(8)));

  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 15;
  const int parity = (threadIdx.x >> 4) & 1;
  const int key_tiles = (cols + kIu4KeysPerBlock - 1) / kIu4KeysPerBlock;
  const int len = lengths[row];
  const size_t s_stride = static_cast<size_t>(score_stride > 0 ? score_stride : cols);
  const size_t m_stride = static_cast<size_t>(mask_stride > 0 ? mask_stride : cols);
  const size_t s_row_off = static_cast<size_t>(row) * s_stride;
  const size_t m_row_off = static_cast<size_t>(row) * m_stride;
  const size_t q_head_base = static_cast<size_t>(cols) + static_cast<size_t>(row) * 32u;
  const size_t q_base0 = (q_head_base + static_cast<size_t>(lane)) * 64u;
  const size_t q_base1 = (q_head_base + 16u + static_cast<size_t>(lane)) * 64u;

  for (int kt = static_cast<int>(blockIdx.y); kt < key_tiles; kt += static_cast<int>(gridDim.y)) {
    const int first = kt * kIu4KeysPerBlock + wave * kIu4KeysPerWave;
    if (first >= cols) continue;
    const int c0 = first + lane;
    const int c1 = first + 16 + lane;
    if (first >= len) {
      if (!parity) {
        if (c0 < cols) scores[s_row_off + static_cast<size_t>(c0)] = -INFINITY;
        if (c1 < cols) scores[s_row_off + static_cast<size_t>(c1)] = -INFINITY;
      }
      continue;
    }

    const int key0 = min(c0, cols - 1);
    const int key1 = min(c1, cols - 1);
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
}

// Candidate-only IU4 helpers (abs-2 Rank 3): mark, compact, pack, score, and fallback ONLY active candidate blocks.
__global__ void __launch_bounds__(256) Dsv41MarkCandBlocksKernel(
    const int* __restrict__ cand_blocks, const int* __restrict__ cand_counts, int cand_stride,
    int r0, int rows, int num_blocks, uint8_t* __restrict__ blk_present) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int cnt = cand_counts[r0 + row];
  const int* cblks = cand_blocks + static_cast<size_t>(r0 + row) * static_cast<size_t>(cand_stride);
  for (int j = static_cast<int>(threadIdx.x); j < cnt; j += 256) {
    const int b = cblks[j];
    if (b >= 0 && b < num_blocks) blk_present[b] = 1u;
  }
}

__global__ void __launch_bounds__(256) Dsv41CompactUniqueCandBlocksKernel(
    const uint8_t* __restrict__ blk_present, int num_blocks, int max_u_blocks,
    int* __restrict__ blk_map, int* __restrict__ unique_blks, int* __restrict__ meta) {
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ int s_warp[8];
  int total = 0;
  for (int base = 0; base < num_blocks; base += 256) {
    const int b = base + tid;
    const int ok = (b < num_blocks && blk_present[b] != 0u) ? 1 : 0;
    int chunk_tot = 0;
    const int inc = Dsv41BlockPrefixSum256(ok, s_warp, chunk_tot);
    if (ok) {
      const int u = total + inc - 1;
      if (u < max_u_blocks) {
        unique_blks[u] = b;
        blk_map[b] = u;
      }
    }
    total += chunk_tot;
  }
  if (tid == 0) {
    meta[0] = min(total, max_u_blocks);
    meta[1] = 0;  // key_any
    meta[2] = 0;  // query_any
  }
}

__global__ void __launch_bounds__(256) Dsv41PackIu4CandKeysKernel(
    Dsv41KvBank k, int cols, const int* __restrict__ unique_blks, const int* __restrict__ meta,
    uint16_t* __restrict__ codes, float* __restrict__ scales, int* __restrict__ key_bad, int* __restrict__ key_any) {
  const int u_cnt = meta[0];
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  __shared__ int invalid[8];
  const __half ones[4] = {__float2half(1.0f), __float2half(1.0f), __float2half(1.0f), __float2half(1.0f)};

  for (int u = static_cast<int>(blockIdx.x); u < u_cnt; u += static_cast<int>(gridDim.x)) {
    const int start = unique_blks[u] * 8;
    int fail = 0;
    for (int n = wave; n < 8; n += 8) {
      const int row = start + n;
      if (row >= cols) break;
      const size_t dst = static_cast<size_t>(u) * 8u + static_cast<size_t>(n);
      const auto* key = k.Row<true>(row, 128);
      float val[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) val[i] = k.Load<true>(key, 128, lane * 4 + i);
      int lane_fail = 0, any_nonzero = 0;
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
      key_bad[u] = any_bad;
      if (any_bad) atomicOr(key_any, 1);
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) Dsv41PackIu4CandQueriesKernel(
    const float* __restrict__ q, int max_u_keys, uint16_t* __restrict__ codes, float* __restrict__ scales,
    int* __restrict__ query_bad, int* __restrict__ query_any) {
  const int r = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  __shared__ int invalid[8];
  const __half ones[4] = {__float2half(1.0f), __float2half(1.0f), __float2half(1.0f), __float2half(1.0f)};
  const int start = r * kIu4IndexHeads;
  int fail = 0;
  for (int n = wave; n < kIu4IndexHeads; n += 8) {
    const int row = start + n;
    const size_t dst = static_cast<size_t>(max_u_keys) + static_cast<size_t>(row);
    const float4 q4 = *reinterpret_cast<const float4*>(q + static_cast<size_t>(row) * 128u + lane * 4u);
    float val[4] = {q4.x, q4.y, q4.z, q4.w};
    int lane_fail = 0, any_nonzero = 0;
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
    query_bad[r] = any_bad;
    if (any_bad) atomicOr(query_any, 1);
  }
}

// Candidate-only row-fastest INT4 WMMA scorer: 4 candidate blocks (32 keys) per wave, 32 candidate blocks/WG.
// Grid: (rows, ClampGridDimY((max_cand_blocks + 31) / 32)), Block: 256.
__global__ void __launch_bounds__(256) Dsv41Iu4CandIndexKernel(
    const uint8_t* __restrict__ data, const float* __restrict__ weights, const float* __restrict__ scales,
    const int* __restrict__ lengths, const int* __restrict__ cand_blocks, const int* __restrict__ cand_counts,
    const int* __restrict__ blk_map, int cand_stride, int r0, int rows, int max_cand_blocks, int max_u_keys,
    int end_comp, float scale, float* __restrict__ compact_scores, int compact_stride) {
  using I2 = int __attribute__((ext_vector_type(2)));
  using I8 = int __attribute__((ext_vector_type(8)));

  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 15;
  const int parity = (threadIdx.x >> 4) & 1;
  const int blk_tiles = (max_cand_blocks + 31) / 32;
  const int cnt = cand_counts[r0 + row];
  const int* cblks = cand_blocks + static_cast<size_t>(r0 + row) * static_cast<size_t>(cand_stride);
  const int len = min(end_comp, lengths[row]);
  const size_t s_row_off = static_cast<size_t>(row) * static_cast<size_t>(compact_stride);
  const size_t q_head_base = static_cast<size_t>(max_u_keys) + static_cast<size_t>(row) * 32u;
  const size_t q_base0 = (q_head_base + static_cast<size_t>(lane)) * 64u;
  const size_t q_base1 = (q_head_base + 16u + static_cast<size_t>(lane)) * 64u;

  for (int bt = static_cast<int>(blockIdx.y); bt < blk_tiles; bt += static_cast<int>(gridDim.y)) {
    const int b_first = bt * 32 + wave * 4;
    if (b_first >= max_cand_blocks) continue;
    const int bi0 = b_first + (lane >> 3);
    const int bi1 = b_first + 2 + (lane >> 3);
    const int sub = lane & 7;
    const int c_slot0 = bi0 * 8 + sub;
    const int c_slot1 = bi1 * 8 + sub;

    const int blk0 = (bi0 < cnt) ? cblks[bi0] : -1;
    const int blk1 = (bi1 < cnt) ? cblks[bi1] : -1;
    const int pos0 = (blk0 >= 0) ? (blk0 * 8 + sub) : end_comp;
    const int pos1 = (blk1 >= 0) ? (blk1 * 8 + sub) : end_comp;
    const bool valid0 = (pos0 < len);
    const bool valid1 = (pos1 < len);
    const int key0 = (blk0 >= 0 && pos0 < end_comp) ? (blk_map[blk0] * 8 + sub) : -1;
    const int key1 = (blk1 >= 0 && pos1 < end_comp) ? (blk_map[blk1] * 8 + sub) : -1;

    if (!__any(valid0 || valid1)) {
      if (!parity) {
        if (bi0 < max_cand_blocks) compact_scores[s_row_off + static_cast<size_t>(c_slot0)] = -INFINITY;
        if (bi1 < max_cand_blocks) compact_scores[s_row_off + static_cast<size_t>(c_slot1)] = -INFINITY;
      }
      continue;
    }

    const size_t k_base0 = (key0 >= 0) ? (static_cast<size_t>(key0) * 64u) : 0u;
    const size_t k_base1 = (key1 >= 0) ? (static_cast<size_t>(key1) * 64u) : 0u;
    I8 dot0[2] = {};
    I8 dot1[2] = {};
#pragma unroll
    for (int db = 0; db < 64; db += 8) {
      const I2 b0 = (key0 >= 0) ? *reinterpret_cast<const I2*>(data + k_base0 + db) : I2{0, 0};
      const I2 b1 = (key1 >= 0) ? *reinterpret_cast<const I2*>(data + k_base1 + db) : I2{0, 0};
      const auto a0 = *reinterpret_cast<const I2*>(data + q_base0 + db);
      const auto a1 = *reinterpret_cast<const I2*>(data + q_base1 + db);
      dot0[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b0, dot0[0], false);
      dot0[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b0, dot0[1], false);
      dot1[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b1, dot1[0], false);
      dot1[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b1, dot1[1], false);
    }

    const float ks0 = (key0 >= 0) ? scales[static_cast<size_t>(key0)] : 0.0f;
    const float ks1 = (key1 >= 0) ? scales[static_cast<size_t>(key1)] : 0.0f;
    float p0[4] = {};
    float p1[4] = {};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int head = row * 32 + h * 16 + 2 * j + parity;
        const float w = weights[head] * scale;
        const float qs = scales[static_cast<size_t>(max_u_keys) + static_cast<size_t>(head)];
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
      if (bi0 < max_cand_blocks) compact_scores[s_row_off + static_cast<size_t>(c_slot0)] = valid0 ? tot0 : -INFINITY;
      if (bi1 < max_cand_blocks) compact_scores[s_row_off + static_cast<size_t>(c_slot1)] = valid1 ? tot1 : -INFINITY;
    }
  }
}

__global__ void __launch_bounds__(256) Dsv41CandTiledIndexFallbackKernel(
    const float* __restrict__ q, const float* __restrict__ weights, Dsv41KvBank keys,
    const int* __restrict__ lengths, const int* __restrict__ cand_blocks, const int* __restrict__ cand_counts,
    const int* __restrict__ blk_map, const int* __restrict__ key_bad, const int* __restrict__ query_bad,
    const int* __restrict__ meta, int cand_stride, int r0, int rows, int max_cand_blocks, int end_comp, float scale,
    float* __restrict__ compact_scores, int compact_stride) {
  if ((meta[1] | meta[2]) == 0) return;
  constexpr int keys_per_tile = 8;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __shared__ float sums[8][keys_per_tile];

  for (int bi = static_cast<int>(blockIdx.x); bi < max_cand_blocks; bi += static_cast<int>(gridDim.x)) {
    for (int row = 0; row < rows; ++row) {
      const int cnt = cand_counts[r0 + row];
      if (bi >= cnt) continue;
      const int b = cand_blocks[static_cast<size_t>(r0 + row) * static_cast<size_t>(cand_stride) + bi];
      const int u = blk_map[b];
      if (key_bad[u] == 0 && query_bad[row] == 0) continue;
      const int first = b * keys_per_tile;
      const int rem = min(end_comp, lengths[row]) - first;
      const size_t s_off = static_cast<size_t>(row) * static_cast<size_t>(compact_stride) + static_cast<size_t>(bi) * 8u;
      if (rem <= 0) {
        if (threadIdx.x < keys_per_tile) compact_scores[s_off + threadIdx.x] = -INFINITY;
        continue;
      }
      float kv[keys_per_tile][4];
      float acc[keys_per_tile] = {};
      const auto* tile = keys.IndexTileBase(first);
#pragma unroll
      for (int i = 0; i < keys_per_tile; ++i) {
        const auto* key = i < rem ? keys.IndexTileRow(tile, first, i) : nullptr;
#pragma unroll
        for (int d = 0; d < 4; ++d) kv[i][d] = i < rem ? keys.Load<true>(key, 128, d * 32 + lane) : 0.0f;
      }
#pragma unroll
      for (int h = wave; h < 32; h += 8) {
        const float* src = q + (static_cast<size_t>(row) * 32u + static_cast<size_t>(h)) * 128u + lane;
        const float w = weights[static_cast<size_t>(row) * 32u + static_cast<size_t>(h)] * scale;
#pragma unroll
        for (int i = 0; i < keys_per_tile; ++i) {
          float dot = 0.0f;
#pragma unroll
          for (int d = 0; d < 4; ++d) dot = fmaf(src[d * 32], kv[i][d], dot);
          dot = Dsv41WaveSum(dot);
          if (dot > 0.0f) acc[i] = fmaf(dot, w, acc[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < keys_per_tile; ++i) {
        if (lane == 0) sums[wave][i] = acc[i];
      }
      __syncthreads();
      if (threadIdx.x < keys_per_tile) {
        const int i = static_cast<int>(threadIdx.x);
        const float even = (sums[0][i] + sums[4][i]) + (sums[2][i] + sums[6][i]);
        const float odd = (sums[1][i] + sums[5][i]) + (sums[3][i] + sums[7][i]);
        compact_scores[s_off + i] = (i < rem) ? (even + odd) : -INFINITY;
      }
      __syncthreads();
    }
  }
}

inline void RunIu4CandIndex(const float* q, const float* weights, Dsv41KvBank keys, const int* lengths,
                            const int* cand_blocks, const int* cand_counts, int cand_stride, int r0, int rows,
                            int max_cand_blocks, int end_comp, float scale, float* scratch, float* compact_scores,
                            int compact_stride, hipStream_t stream) {
  if (rows <= 0 || end_comp <= 0 || max_cand_blocks <= 0) return;
  const int num_blocks = (end_comp + 7) / 8;
  const int max_u_blocks = std::min(num_blocks, rows * max_cand_blocks);
  const int max_u_keys = max_u_blocks * 8;
  const size_t vectors = static_cast<size_t>(rows) * static_cast<size_t>(kIu4IndexHeads) +
                         static_cast<size_t>(max_u_keys);
  const size_t present_floats = (static_cast<size_t>(num_blocks) + 3u) / 4u;

  const size_t hdr_floats = (present_floats + static_cast<size_t>(num_blocks) +
                             static_cast<size_t>(max_u_blocks) + 4u + 3u) & ~size_t(3u);
  auto* blk_present = reinterpret_cast<uint8_t*>(scratch);
  auto* blk_map = reinterpret_cast<int*>(scratch + present_floats);
  auto* unique_blks = blk_map + num_blocks;
  auto* meta = unique_blks + max_u_blocks;
  auto* codes = reinterpret_cast<uint16_t*>(scratch + hdr_floats);
  auto* scales = scratch + hdr_floats + vectors * 16u;
  auto* key_bad = reinterpret_cast<int*>(scales + vectors);
  auto* query_bad = key_bad + max_u_blocks;

  auto check = [](const char* op) {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("deepseek_v41 iu4 cand indexer launch failed (") + op +
                               "): " + hipGetErrorString(err));
    }
  };

  if (hipMemsetAsync(blk_present, 0, static_cast<size_t>(num_blocks), stream) != hipSuccess) {
    throw std::runtime_error("deepseek_v41 iu4 cand indexer hipMemsetAsync failed");
  }
  hipLaunchKernelGGL(Dsv41MarkCandBlocksKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     cand_blocks, cand_counts, cand_stride, r0, rows, num_blocks, blk_present);
  check("MarkCandBlocks");
  hipLaunchKernelGGL(Dsv41CompactUniqueCandBlocksKernel, dim3(1), dim3(256), 0, stream,
                     blk_present, num_blocks, max_u_blocks, blk_map, unique_blks, meta);
  check("CompactUniqueCandBlocks");
  hipLaunchKernelGGL(Dsv41PackIu4CandKeysKernel, dim3(static_cast<unsigned>(std::min(max_u_blocks, 320))), dim3(256),
                     0, stream, keys, end_comp, unique_blks, meta, codes, scales, key_bad, meta + 1);
  check("PackIu4CandKeys");
  hipLaunchKernelGGL(Dsv41PackIu4CandQueriesKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     q, max_u_keys, codes, scales, query_bad, meta + 2);
  check("PackIu4CandQueries");
  const unsigned y_tiles = ClampGridDimY((static_cast<size_t>(max_cand_blocks) + 31u) / 32u);
  hipLaunchKernelGGL(Dsv41Iu4CandIndexKernel, dim3(static_cast<unsigned>(rows), y_tiles), dim3(256), 0, stream,
                     reinterpret_cast<const uint8_t*>(codes), weights, scales, lengths, cand_blocks, cand_counts,
                     blk_map, cand_stride, r0, rows, max_cand_blocks, max_u_keys, end_comp, scale, compact_scores,
                     compact_stride);
  check("Iu4CandIndex");
  hipLaunchKernelGGL(Dsv41CandTiledIndexFallbackKernel, dim3(static_cast<unsigned>(std::min(max_cand_blocks, 160))),
                     dim3(256), 0, stream, q, weights, keys, lengths, cand_blocks, cand_counts, blk_map, key_bad,
                     query_bad, meta, cand_stride, r0, rows, max_cand_blocks, end_comp, scale, compact_scores,
                     compact_stride);
  check("Iu4CandIndexFallback");
}

inline void RunIu4Index(const float* q, const float* weights, Dsv41KvBank keys, const int* lengths,
                        const uint8_t* mask, int rows, int cols, float scale, float* scratch, float* scores,
                        hipStream_t stream, int score_stride = 0, int mask_stride = 0, size_t scratch_cap = 0,
                        bool pack_keys = true, int max_rows_layout = 0) {
  if (rows <= 0 || cols <= 0) return;
  const int layout_rows = (max_rows_layout >= rows) ? max_rows_layout : rows;
  const size_t vectors =
      static_cast<size_t>(layout_rows) * static_cast<size_t>(kIu4IndexHeads) + static_cast<size_t>(cols);
  const int key_blocks = (cols + 7) / 8;
  auto* codes = reinterpret_cast<uint16_t*>(scratch);
  auto* scales = scratch + vectors * 16u;
  auto* fallback = reinterpret_cast<int*>(scales + vectors);
  const bool has_any_flags = (scratch_cap >= Iu4IndexFloats(layout_rows, cols) + 2u);
  int* key_any = has_any_flags ? (fallback + key_blocks + layout_rows) : nullptr;
  int* query_any = has_any_flags ? (key_any + 1) : nullptr;

  auto check = [](const char* op) {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("deepseek_v41 iu4 indexer launch failed (") + op +
                               "): " + hipGetErrorString(err));
    }
  };

  if (pack_keys) {
    if (has_any_flags) {
      if (hipMemsetAsync(key_any, 0, 2u * sizeof(int), stream) != hipSuccess) {
        throw std::runtime_error("deepseek_v41 iu4 indexer hipMemsetAsync failed");
      }
      hipLaunchKernelGGL(Dsv41PackIu4IndexKernel, dim3(static_cast<unsigned>(key_blocks)), dim3(256), 0, stream,
                         q, keys, cols, codes, scales, fallback, 0, key_any);
      check("PackIu4IndexKeys");
      hipLaunchKernelGGL(Dsv41PackIu4IndexKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                         q, keys, cols, codes, scales, fallback, key_blocks, query_any);
      check("PackIu4IndexQueries");
    } else {
      hipLaunchKernelGGL(Dsv41PackIu4IndexKernel, dim3(static_cast<unsigned>(key_blocks + rows)), dim3(256), 0, stream,
                         q, keys, cols, codes, scales, fallback, 0, nullptr);
      check("PackIu4Index");
    }
  } else {
    if (has_any_flags) {
      if (hipMemsetAsync(query_any, 0, sizeof(int), stream) != hipSuccess) {
        throw std::runtime_error("deepseek_v41 iu4 indexer hipMemsetAsync failed");
      }
    }
    hipLaunchKernelGGL(Dsv41PackIu4IndexKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                       q, keys, cols, codes, scales, fallback, key_blocks, query_any);
    check("PackIu4IndexQueriesReuse");
  }

  const unsigned y_tiles = ClampGridDimY((static_cast<size_t>(cols) + kIu4KeysPerBlock - 1u) / kIu4KeysPerBlock);
  hipLaunchKernelGGL(Dsv41Iu4IndexReuseKernel, dim3(static_cast<unsigned>(rows), y_tiles), dim3(256), 0, stream,
                     reinterpret_cast<const uint8_t*>(codes), weights, scales, lengths, mask, rows, cols, scale,
                     scores, score_stride, mask_stride);
  check("Iu4IndexReuse");
  hipLaunchKernelGGL(Dsv41TiledIndexFallbackPersistentKernel, dim3(static_cast<unsigned>(std::min(key_blocks, 160))),
                     dim3(256), 0, stream, q, weights, keys, lengths, mask, rows, cols, scale, scores, fallback,
                     score_stride, mask_stride, key_any, query_any);
  check("Iu4IndexFallbackPersistent");
}

}  // namespace crucible::deepseekv41

#endif  // defined(__HIPCC__)
