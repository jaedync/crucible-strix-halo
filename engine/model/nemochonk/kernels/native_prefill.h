// SPDX-License-Identifier: Apache-2.0
// Native lossless BF16 Huffman and MXFP8 TileProduct prefill kernels for NemoChonk Nano (gfx1151).
#pragma once

#include "g64.h"
#include "huffman_device.h"
#include "mxfp8.h"
#include "native_tile.h"
#include "short_prompt.h"

namespace crucible::nemochonk::kernels::native_prefill {

// Adapter for brief::LaunchDense<true> on short native MXFP8 prompts (m <= 64).
// Keeps strips in flight without writing an expanded weight matrix to DRAM.
struct Mx8Prefill {
  Mx8Matrix matrix;
  struct Raw {
    U32x4 values;
    uint8_t scale;
  };
  __device__ __forceinline__ Raw Read(size_t offset) const {
    if (matrix.striped) offset = mx8::StripOffset(unsigned(offset));
    U32x4 raw;
    __builtin_memcpy(&raw, matrix.values + offset, sizeof(raw));
    return Raw{raw, matrix.scales[offset / 32]};
  }
  __device__ __forceinline__ static linear::Short16 Decode(const Raw& r) {
    linear::Short16 b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto v = mx8::Expand4(r.values[i], r.scale);
#pragma unroll
      for (int j = 0; j < 4; ++j) b[i * 4 + j] = short(__float_as_uint(v[j]) >> 16);
    }
    return b;
  }
};

// Expand native MXFP8 (row-major or 64x128 striped) ONCE per chunk directly into
// TileProduct's 128-row-striped BF16 tile layout. Each 256-thread workgroup reads a
// 32-row x 128-col strip (100% coalesced 128B loads), transposes through 8 KiB
// bank-conflict-free LDS, and emits 512B coalesced wave stores.
template <bool Striped>
__global__ void __launch_bounds__(256) ExpandMx8Tile(Mx8Matrix matrix, uint16_t* __restrict__ dst) {
  __shared__ U32x4 smem[16][32];
  const unsigned t = threadIdx.x;
  const unsigned r = t >> 3;        // 0..31 within 32-row block
  const unsigned c = t & 7u;        // 0..7 (16-element chunk within 128-col strip)
  const unsigned kc = blockIdx.x;   // 0..k/128-1
  const unsigned rb = blockIdx.y;   // 0..n/32-1
  const unsigned k = unsigned(matrix.k);
  const unsigned row = rb * 32u + r;
  unsigned off = row * k + kc * 128u + c * 16u;
  if constexpr (Striped) off = mx8::StripOffset(off);

  const auto vr = StreamRsrc(reinterpret_cast<const uint32_t*>(matrix.values), unsigned(matrix.n) * k);
  const U32x4 raw = LoadB128<linear::kCold>(vr, off, 0);
  const uint8_t e = matrix.scales[off >> 5];

  U32x4 v[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto f = mx8::Expand4(raw[i], e);
    v[i >> 1][(i & 1) * 2 + 0] =
        __builtin_amdgcn_perm(__float_as_uint(f[1]), __float_as_uint(f[0]), 0x07060302u);
    v[i >> 1][(i & 1) * 2 + 1] =
        __builtin_amdgcn_perm(__float_as_uint(f[3]), __float_as_uint(f[2]), 0x07060302u);
  }

  smem[c * 2 + 0][r ^ c] = v[0];
  smem[c * 2 + 1][r ^ c] = v[1];
  linear::PanelSync();

  const unsigned sr = t & 31u;
  const unsigned sw = t >> 5;
  const unsigned tile = rb >> 2;
  const unsigned sub = rb & 3u;
  auto* d = reinterpret_cast<U32x4*>(dst) + (size_t(tile) * size_t(k >> 3) + size_t(kc * 16u)) * 128u +
            size_t(sub * 32u);
  d[size_t(sw) * 128u + sr] = smem[sw][sr ^ (sw >> 1)];
  d[size_t(sw + 8u) * 128u + sr] = smem[sw + 8u][sr ^ ((sw + 8u) >> 1)];
}

inline hipError_t ExpandMx8(Mx8Matrix matrix, uint16_t* tile, hipStream_t stream = nullptr) {
  if (!matrix.values || !matrix.scales || !tile || matrix.n <= 0 || matrix.k <= 0 ||
      matrix.n % 128 != 0 || matrix.k % 128 != 0 ||
      int64_t(matrix.n) * int64_t(matrix.k) > INT32_MAX ||
      (matrix.striped && matrix.k != 4096)) {
    return hipErrorInvalidValue;
  }
  const dim3 grid(unsigned(matrix.k / 128), unsigned(matrix.n / 32));
  if (matrix.striped) ExpandMx8Tile<true><<<grid, 256, 0, stream>>>(matrix, tile);
  else ExpandMx8Tile<false><<<grid, 256, 0, stream>>>(matrix, tile);
  return hipGetLastError();
}

// Expand row-major Q8_G64 (bits==8, !panel, k!=4096, e.g. MoE up 3072x768) directly into
// TileProduct's 128-row-striped BF16 layout using the same bank-conflict-free 8 KiB LDS transpose.
__global__ void __launch_bounds__(256) ExpandQ8Tile(g64::Matrix matrix, uint16_t* __restrict__ dst) {
  __shared__ U32x4 smem[16][32];
  const unsigned t = threadIdx.x;
  const unsigned r = t >> 3;
  const unsigned c = t & 7u;
  const unsigned kc = blockIdx.x;
  const unsigned rb = blockIdx.y;
  const unsigned k = unsigned(matrix.k);
  const unsigned row = rb * 32u + r;
  const unsigned off = row * k + kc * 128u + c * 16u;

  const auto vr = StreamRsrc(reinterpret_cast<const uint32_t*>(matrix.values), unsigned(matrix.n) * k);
  const U32x4 raw = LoadB128<linear::kCold>(vr, off, 0);
  const float scale = format::Expand(matrix.scales[off >> 6]);

  U32x4 v[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = raw[i];
    unsigned pair[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned bits = __float_as_uint(g64::Signed<false>(w, j) * scale);
      pair[j] = bits + 0x7fffu + ((bits >> 16) & 1u);
    }
    v[i >> 1][(i & 1) * 2 + 0] = __builtin_amdgcn_perm(pair[1], pair[0], 0x07060302u);
    v[i >> 1][(i & 1) * 2 + 1] = __builtin_amdgcn_perm(pair[3], pair[2], 0x07060302u);
  }

  smem[c * 2 + 0][r ^ c] = v[0];
  smem[c * 2 + 1][r ^ c] = v[1];
  linear::PanelSync();

  const unsigned sr = t & 31u;
  const unsigned sw = t >> 5;
  const unsigned tile = rb >> 2;
  const unsigned sub = rb & 3u;
  auto* d = reinterpret_cast<U32x4*>(dst) + (size_t(tile) * size_t(k >> 3) + size_t(kc * 16u)) * 128u +
            size_t(sub * 32u);
  d[size_t(sw) * 128u + sr] = smem[sw][sr ^ (sw >> 1)];
  d[size_t(sw + 8u) * 128u + sr] = smem[sw + 8u][sr ^ ((sw + 8u) >> 1)];
}

inline hipError_t ExpandQ8(g64::Matrix matrix, uint16_t* tile, hipStream_t stream = nullptr) {
  if (!matrix.values || !matrix.scales || !tile || matrix.bits != 8 || matrix.panel ||
      matrix.k == 4096 || matrix.n <= 0 || matrix.k <= 0 || matrix.n % 128 != 0 ||
      matrix.k % 128 != 0 || int64_t(matrix.n) * int64_t(matrix.k) > INT32_MAX) {
    return hipErrorInvalidValue;
  }
  const dim3 grid(unsigned(matrix.k / 128), unsigned(matrix.n / 32));
  ExpandQ8Tile<<<grid, 256, 0, stream>>>(matrix, tile);
  return hipGetLastError();
}

// Expand panel-layout Q8_G64 (bits==8, panel==true, k==3072, e.g. MoE down/gate and DSA ik)
// directly into TileProduct's 128-row-striped BF16 layout with unit-stride PanelOffset loads.
__global__ void __launch_bounds__(256) ExpandQ8PanelTile(g64::Matrix matrix, uint16_t* __restrict__ dst) {
  __shared__ U32x4 smem[16][32];
  const unsigned t = threadIdx.x;
  const unsigned c_sub = t >> 7;        // 0..1 (which 64-col sub-block in 128-col strip)
  const unsigned r = (t >> 2) & 31u;    // 0..31 within 32-row block
  const unsigned c_in = t & 3u;         // 0..3 (16-element chunk within 64-col strip)
  const unsigned c = (c_sub << 2) | c_in;
  const unsigned kc = blockIdx.x;       // 0..23 (3072 / 128)
  const unsigned rb = blockIdx.y;       // 0..n/32-1
  const unsigned off = rb * 32u * 3072u + kc * 4096u + t * 16u;

  const auto vr = StreamRsrc(reinterpret_cast<const uint32_t*>(matrix.values), unsigned(matrix.n) * 3072u);
  const U32x4 raw = LoadB128<linear::kCold>(vr, off, 0);
  const unsigned row = rb * 32u + r;
  const float scale = format::Expand(matrix.scales[row * 48u + kc * 2u + c_sub]);

  U32x4 v[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = raw[i];
    unsigned pair[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned bits = __float_as_uint(g64::Signed<false>(w, j) * scale);
      pair[j] = bits + 0x7fffu + ((bits >> 16) & 1u);
    }
    v[i >> 1][(i & 1) * 2 + 0] = __builtin_amdgcn_perm(pair[1], pair[0], 0x07060302u);
    v[i >> 1][(i & 1) * 2 + 1] = __builtin_amdgcn_perm(pair[3], pair[2], 0x07060302u);
  }

  smem[c * 2u + 0u][r ^ c] = v[0];
  smem[c * 2u + 1u][r ^ c] = v[1];
  linear::PanelSync();

  const unsigned sr = t & 31u;
  const unsigned sw = t >> 5;
  const unsigned tile = rb >> 2;
  const unsigned sub = rb & 3u;
  auto* d = reinterpret_cast<U32x4*>(dst) +
            (size_t(tile) * size_t(3072u >> 3) + size_t(kc * 16u)) * 128u + size_t(sub * 32u);
  d[size_t(sw) * 128u + sr] = smem[sw][sr ^ (sw >> 1)];
  d[size_t(sw + 8u) * 128u + sr] = smem[sw + 8u][sr ^ ((sw + 8u) >> 1)];
}

inline hipError_t ExpandQ8Panel(g64::Matrix matrix, uint16_t* tile, hipStream_t stream = nullptr) {
  if (!matrix.values || !matrix.scales || !tile || matrix.bits != 8 || !matrix.panel ||
      matrix.k != 3072 || matrix.n <= 0 || matrix.n % 128 != 0 ||
      int64_t(matrix.n) * int64_t(matrix.k) > INT32_MAX) {
    return hipErrorInvalidValue;
  }
  const dim3 grid(3072u / 128u, unsigned(matrix.n / 32));
  ExpandQ8PanelTile<<<grid, 256, 0, stream>>>(matrix, tile);
  return hipGetLastError();
}

// Expand a narrow row-major Q8_G64 matrix (e.g. DSA indexer weights_proj: 4 x 3072) to row-major BF16.
__global__ void __launch_bounds__(256) ExpandQ8RowsKernel(g64::Matrix matrix, uint16_t* __restrict__ dst,
                                                          unsigned count) {
  const unsigned i = blockIdx.x * 256u + threadIdx.x;
  if (i >= count) return;
  const float v = float(static_cast<int8_t>(matrix.values[i])) * format::Expand(matrix.scales[i >> 6]);
  dst[i] = format::Bfloat(v);
}

inline hipError_t ExpandQ8Rows(g64::Matrix matrix, uint16_t* dst, hipStream_t stream = nullptr) {
  if (!matrix.values || !matrix.scales || !dst || matrix.bits != 8 || matrix.panel ||
      matrix.k == 4096 || matrix.n <= 0 || matrix.k <= 0 || matrix.k % 64 != 0 ||
      int64_t(matrix.n) * int64_t(matrix.k) > INT32_MAX) {
    return hipErrorInvalidValue;
  }
  const unsigned count = unsigned(matrix.n) * unsigned(matrix.k);
  ExpandQ8RowsKernel<<<(count + 255u) / 256u, 256, 0, stream>>>(matrix, dst, count);
  return hipGetLastError();
}

inline hipError_t ProjectQ8Narrow(g64::Matrix matrix, const float* x, float* y, int rows, uint16_t* tile) {
  if (rows <= 0 || matrix.k != 3072 || !x || !y || !tile) return hipErrorInvalidValue;
  const auto status = ExpandQ8Rows(matrix, tile, nullptr);
  if (status != hipSuccess) return status;
  const dim3 grid((matrix.n + 127) / 128, (rows + 127) / 128);
  linear::DensePanelKernel<linear::DenseBf, true><<<grid, 256>>>(
      linear::DenseBf{tile}, x, y, rows, matrix.n, 3072, matrix.n);
  return hipGetLastError();
}

inline hipError_t ProjectMx8Short(Mx8Matrix matrix, const float* x, float* y, int rows) {
  if (!matrix.values || !matrix.scales || !x || !y || !brief::DenseFits(rows, matrix.k) || matrix.n <= 0)
    return hipErrorInvalidValue;
  return brief::LaunchDense<true>(Mx8Prefill{matrix}, x, y, rows, matrix.n, matrix.k);
}

inline hipError_t ProjectMx8Tiles(Mx8Matrix matrix, const uint16_t* packed, float* y, int rows,
                                  uint16_t* tile, bool preexpanded = false) {
  if (rows <= 0 || !packed || !y || !tile) return hipErrorInvalidValue;
  if (!preexpanded) {
    const auto status = ExpandMx8(matrix, tile);
    if (status != hipSuccess) return status;
  }
  if (rows >= 256 && (matrix.n >= 3072 || rows >= 4096))
    return native_tile::Launch<native_tile::Out::kRounded>(packed, tile, y, matrix.n, matrix.k, rows);
  return g64::MultiplyPanel<true>(packed, tile, y, matrix.n, matrix.k, rows);
}

// Fused DSA Q + K + V (4096 + 256 + 256 = 4608 x 3072) with fused Prepare + PackInput.
inline hipError_t ProjectMx8Attention(Mx8Matrix q, Mx8Matrix k, Mx8Matrix v, const float* x,
                                      float* yq, float* yk, float* yv, int rows,
                                      uint16_t* packed, uint16_t* tile) {
  if (rows <= 0 || q.n != 4096 || k.n != 256 || v.n != 256 || q.k != 3072 || k.k != 3072 || v.k != 3072 ||
      !x || !yq || !yk || !yv || !packed || !tile) {
    return hipErrorInvalidValue;
  }
  constexpr size_t query = size_t(4096) * 3072, narrow = size_t(256) * 3072;
  auto status = g64::PackInput<3072, true>(x, packed, rows);
  if (status != hipSuccess) return status;
  status = ExpandMx8(q, tile);
  if (status != hipSuccess) return status;
  status = ExpandMx8(k, tile + query);
  if (status != hipSuccess) return status;
  status = ExpandMx8(v, tile + query + narrow);
  if (status != hipSuccess) return status;
  return g64::MultiplyAttention(packed, tile, yq, yk, yv, rows);
}

// Fused Dense or Shared W1 -> W2 via packed BF16 intermediate (StoreActivated + dense_activation).
// Zero FP32 intermediate and zero extra InputKernel / PackInput round-trip.
inline hipError_t ProjectMx8DensePair(Mx8Matrix w1, Mx8Matrix w2, const float* x, float* y, int rows,
                                      uint16_t* packed, uint16_t* mid, uint16_t* tile_w1,
                                      uint16_t* tile_w2, const uint16_t* activation,
                                      bool w1_preexpanded = false, bool w2_preexpanded = false) {
  if (rows <= 0 || w1.k != 3072 || w2.n != 3072 || w1.n != w2.k ||
      (w1.n != 4096 && w1.n != linear::kMaxDenseK) || !x || !y || !packed || !mid ||
      !tile_w1 || !tile_w2 || !activation) {
    return hipErrorInvalidValue;
  }
  auto status = g64::PackInput<3072, true>(x, packed, rows);
  if (status != hipSuccess) return status;
  if (!w1_preexpanded) {
    status = ExpandMx8(w1, tile_w1);
    if (status != hipSuccess) return status;
  }
  status = native_tile::MultiplyActivatedPanel(packed, tile_w1, mid, w1.n, w1.k, rows, activation);
  if (status != hipSuccess) return status;
  if (!w2_preexpanded) {
    status = ExpandMx8(w2, tile_w2);
    if (status != hipSuccess) return status;
  }
  if (rows >= 256)
    return native_tile::Launch<native_tile::Out::kRounded>(mid, tile_w2, y, w2.n, w2.k, rows);
  return g64::MultiplyPanel<true>(mid, tile_w2, y, w2.n, w2.k, rows);
}

// Single-pass Wave32 BF16 Huffman decoder directly into TileProduct's 128-row-striped BF16 layout.
// Transposes 8 waves (8, 16, or 32 logical output rows for K = 3072, 1536, 768) through 16 KiB
// XOR-swizzled LDS so every global store emits full aligned 128B / 256B / 512B cache lines.
template <unsigned K>
__global__ void __launch_bounds__(huffman::kNemoThreads) ExpandHuffmanTile(
    const uint32_t* words, unsigned word_bytes, const huffman::Row* index,
    const U32x4* table, unsigned escape_bits, uint16_t* __restrict__ dst, unsigned count) {
  static_assert(K == 3072 || K == 1536 || K == 768);
  constexpr unsigned kPerGroup = huffman::kCols / K;
  constexpr unsigned kPlanes = K / 8;
  constexpr unsigned kBlockRows = huffman::kWaves * kPerGroup;
  constexpr unsigned kSlots = huffman::kStreams / kPerGroup;
  static_assert(128 % kBlockRows == 0);

  __shared__ uint32_t lut[huffman::kTableSize];
  __shared__ U32x4 smem[kSlots][32][kBlockRows];

  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 5;
  const unsigned lane = tid & 31u;
  const unsigned group = blockIdx.x * huffman::kWaves + wave;
  const auto data = StreamRsrc(words, word_bytes);
  const auto headers = StreamRsrc(reinterpret_cast<const uint32_t*>(index), count * sizeof(huffman::Row));
  const unsigned header = group * sizeof(huffman::Row);
  const auto start = LoadB128<huffman::kCold>(headers, header, 0);
  const auto lengths = __builtin_amdgcn_raw_buffer_load_b32(headers, header + 16u + lane * 4u, 0, huffman::kCold);

  const auto entry = table[tid];
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) lut[4u * tid + i] = entry[i];
  linear::PanelSync();

  const bool raw = (start[0] == start[1]);
  huffman::Window streams[huffman::kStreams];
  if (!raw) {
    const unsigned even = huffman::Exclusive(lengths & 0x00ff00ffu, lane);
    const unsigned odd = huffman::Exclusive((lengths >> 8) & 0x00ff00ffu, lane);
#pragma unroll
    for (unsigned g = 0; g < huffman::kStreams; ++g) {
      const unsigned bit = ((g % 2 ? odd : even) >> (g / 2 * 16)) & 65535u;
      streams[g] = __builtin_bit_cast(
          huffman::Window, LoadB128<huffman::kCold>(data, (start[g] + bit / 32u) * 4u, 0));
      streams[g].Advance(bit & 31u);
    }
  }

  const unsigned low_base = start[0] * 4u - huffman::kCols;
  const unsigned block_row = blockIdx.x * kBlockRows;
  const unsigned tile = block_row >> 7;
  const unsigned row_base = block_row & 127u;
  auto* d = reinterpret_cast<U32x4*>(dst) + size_t(tile) * size_t(kPlanes) * 128u + row_base;

#pragma unroll 1
  for (unsigned t = 0; t < huffman::kSlices; ++t) {
    if (t) linear::PanelSync();
    U32x4 low[2];
    if (!raw) {
      low[0] = LoadB128<huffman::kCold>(data, low_base + (2u * t * 32u + lane) * 16u, 0);
      low[1] = LoadB128<huffman::kCold>(data, low_base + ((2u * t + 1u) * 32u + lane) * 16u, 0);
    }
#pragma unroll
    for (unsigned g = 0; g < huffman::kStreams; ++g) {
      U32x4 vec;
      if (raw) {
        const unsigned col = ((g * huffman::kSlices + t) * 32u + lane) * 8u;
        vec = LoadB128<huffman::kCold>(data, start[0] * 4u + col * 2u, 0);
      } else {
        const uint32_t b0 = low[g >> 1][(g & 1u) * 2u + 0u];
        const uint32_t b1 = low[g >> 1][(g & 1u) * 2u + 1u];
        vec[0] = streams[g].Next(lut, escape_bits, b0, 0);
        vec[1] = streams[g].Next(lut, escape_bits, b0, 1);
        vec[2] = streams[g].Next(lut, escape_bits, b1, 0);
        vec[3] = streams[g].Next(lut, escape_bits, b1, 1);
      }
      if constexpr (K == 3072) {
        smem[g][lane][wave ^ (lane & 7u)] = vec;
      } else if constexpr (K == 1536) {
        const unsigned subrow = wave * 2u + (g >> 1);
        smem[g & 1u][lane][subrow ^ (lane & 7u)] = vec;
      } else {
        const unsigned subrow = wave * 4u + g;
        smem[0][lane][subrow ^ (lane & 7u)] = vec;
      }
    }
    linear::PanelSync();

    if constexpr (K == 3072) {
      const unsigned w = tid & 7u;
      const unsigned l = tid >> 3;
#pragma unroll
      for (unsigned g = 0; g < 4; ++g) {
        const unsigned p = (g * 3u + t) * 32u + l;
        d[size_t(p) * 128u + w] = smem[g][l][w ^ (l & 7u)];
      }
    } else if constexpr (K == 1536) {
      const unsigned sr = tid & 15u;
      const unsigned l0 = tid >> 4;
#pragma unroll
      for (unsigned gp = 0; gp < 2; ++gp) {
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
          const unsigned l = l0 + h * 16u;
          const unsigned p = (gp * 3u + t) * 32u + l;
          d[size_t(p) * 128u + sr] = smem[gp][l][sr ^ (l & 7u)];
        }
      }
    } else {
      const unsigned sr = tid & 31u;
      const unsigned l0 = tid >> 5;
#pragma unroll
      for (unsigned q = 0; q < 4; ++q) {
        const unsigned l = l0 + q * 8u;
        const unsigned p = t * 32u + l;
        d[size_t(p) * 128u + sr] = smem[0][l][sr ^ (l & 7u)];
      }
    }
  }
}

template <unsigned K>
inline hipError_t ExpandHuffman(huffman::View view, uint16_t* tile, hipStream_t stream = nullptr) {
  static_assert(K == 3072 || K == 1536 || K == 768);
  constexpr unsigned kPerGroup = huffman::kCols / K;
  if (!view.rows || view.rows > huffman::kMaxRows || view.rows % huffman::kWaves != 0 ||
      (view.rows * kPerGroup) % 128 != 0 || !view.words || !view.index || !view.table || !tile) {
    return hipErrorInvalidValue;
  }
  const unsigned blocks = view.rows / huffman::kWaves;
  ExpandHuffmanTile<K><<<blocks, huffman::kNemoThreads, 0, stream>>>(
      view.words, view.word_count * 4u, view.index, reinterpret_cast<const U32x4*>(view.table),
      view.escape_bits, tile, view.rows);
  return hipGetLastError();
}

template <unsigned K, bool Round>
inline hipError_t ProjectHuffmanTiles(huffman::View view, const uint16_t* packed, float* y, int rows,
                                      int n, uint16_t* tile, bool preexpanded = false) {
  static_assert(K == 3072 || K == 1536 || K == 768);
  if (rows <= 0 || n <= 0 || n % 128 != 0 || size_t(n) * K != size_t(view.rows) * huffman::kCols ||
      !packed || !y || !tile) {
    return hipErrorInvalidValue;
  }
  if (!preexpanded) {
    const auto status = ExpandHuffman<K>(view, tile);
    if (status != hipSuccess) return status;
  }
  return g64::MultiplyPanel<Round>(packed, tile, y, n, int(K), rows);
}

// Expand all four GDP input projections (Q=3072, K=9216, V=4608, gate=1536; total 18432 x 3072)
// into one contiguous TileProduct weight buffer and run one 256-row swizzled TileProduct launch.
inline constexpr size_t kGdpQRows = 3072;
inline constexpr size_t kGdpKRows = 9216;
inline constexpr size_t kGdpVRows = 4608;
inline constexpr size_t kGdpGateRows = 1536;
inline constexpr size_t kGdpVRowOffset = kGdpQRows + kGdpKRows;
inline constexpr size_t kGdpGateRowOffset = kGdpVRowOffset + kGdpVRows;
inline constexpr size_t kGdpTotalRows = kGdpGateRowOffset + kGdpGateRows;

inline hipError_t ProjectHuffmanGdpTiles(huffman::View q, huffman::View k, huffman::View v,
                                         huffman::View gate, const uint16_t* packed, void* y,
                                         int rows, uint16_t* tile, bool compact) {
  if (rows <= 0 || q.rows != kGdpQRows || k.rows != kGdpKRows || v.rows != kGdpVRows ||
      gate.rows != kGdpGateRows || !packed || !y || !tile) {
    return hipErrorInvalidValue;
  }
  auto status = ExpandHuffman<3072>(q, tile);
  if (status != hipSuccess) return status;
  status = ExpandHuffman<3072>(k, tile + kGdpQRows * 3072);
  if (status != hipSuccess) return status;
  status = ExpandHuffman<3072>(v, tile + kGdpVRowOffset * 3072);
  if (status != hipSuccess) return status;
  status = ExpandHuffman<3072>(gate, tile + kGdpGateRowOffset * 3072);
  if (status != hipSuccess) return status;
  if (compact)
    return g64::MultiplyTiles<256, true, true>(packed, tile, reinterpret_cast<uint16_t*>(y), int(kGdpTotalRows), 3072, rows);
  return g64::MultiplyTiles<256, true, false>(packed, tile, reinterpret_cast<float*>(y), int(kGdpTotalRows), 3072, rows);
}

// Reuse the packed 3072-wide BF16 GDP activation panel for native BF16 decay (24) + beta (72).
// Matches LogitPanel (g64.h) WMMA order without dequantizing from Q8.
template <bool Full>
static __global__ void __launch_bounds__(64) LogitPanelBf16(const uint16_t* __restrict__ w,
                                                            const uint16_t* __restrict__ x,
                                                            float* __restrict__ y, int rows) {
  using namespace linear;
  struct Stage {
    U32x4 in[4][64], weight[4][32];
  };
  __shared__ Stage stages[2];
  const int t = threadIdx.x, lane = t & 31, first = blockIdx.y * 64, col = blockIdx.x * 32;
  const auto* src = reinterpret_cast<const U32x4*>(x + size_t(first / 128) * 128 * 3072);
  Float8 acc[2][2] = {};
#pragma unroll 2
  for (int j = 0; j < 3072; j += 32) {
    auto& stage = stages[j / 32 % 2];
    U32x4 pair[2];
    __builtin_memcpy(pair, w + size_t(col + t / 2) * 3072 + j + (t & 1) * 16, sizeof(pair));
    stage.weight[(t & 1) * 2][t / 2] = pair[0];
    stage.weight[(t & 1) * 2 + 1][t / 2] = pair[1];
#pragma unroll
    for (int p = 0; p < 4; ++p) stage.in[p][t] = src[(j / 8 + p) * 128 + first % 128 + t];
    PanelSync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      const auto b0 = Join(stage.weight, lane & 15, p), b1 = Join(stage.weight, 16 + (lane & 15), p);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const auto u = Join(stage.in, (t / 32) * 32 + 16 * i + (lane & 15), p);
        acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(u, b0, acc[i][0]);
        acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(u, b1, acc[i][1]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int row = first + (t / 32) * 32 + 2 * i + (lane >> 4);
    if (!Full && row >= rows) continue;
#pragma unroll
    for (int h = 0; h < 2; ++h)
      y[size_t(row) * 96 + col + (lane & 15) + h * 16] = format::Expand(format::Bfloat(acc[i / 8][h][i % 8]));
  }
}

inline hipError_t ProjectHuffmanLogits(huffman::View decay, huffman::View beta,
                                       const uint16_t* packed, float* y, int rows, uint16_t* tile) {
  if (rows <= 0 || decay.rows != 24 || beta.rows != 72 || !packed || !y || !tile)
    return hipErrorInvalidValue;
  auto status = huffman::ExpandRows(decay, 0, 24, tile, nullptr);
  if (status != hipSuccess) return status;
  status = huffman::ExpandRows(beta, 0, 72, tile + size_t(24) * 3072, nullptr);
  if (status != hipSuccess) return status;
  const dim3 grid(3, (rows + 63) / 64);
  if (rows % 64 == 0) LogitPanelBf16<true><<<grid, 64>>>(tile, packed, y, rows);
  else LogitPanelBf16<false><<<grid, 64>>>(tile, packed, y, rows);
  return hipGetLastError();
}

// Tiny narrow BF16 Huffman projection (e.g. DSA indexer weights_proj: 4 x 3072).
inline hipError_t ProjectHuffmanNarrow(huffman::View view, const float* x, float* y, int rows,
                                       int n, uint16_t* tile) {
  if (rows <= 0 || n <= 0 || int(view.rows) != n || !x || !y || !tile) return hipErrorInvalidValue;
  const auto status = huffman::ExpandRows(view, 0, view.rows, tile, nullptr);
  if (status != hipSuccess) return status;
  const dim3 grid((n + 127) / 128, (rows + 127) / 128);
  linear::DensePanelKernel<linear::DenseBf, true><<<grid, 256>>>(linear::DenseBf{tile}, x, y, rows, n, 3072, n);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_prefill
