// SPDX-License-Identifier: Apache-2.0
// Single-pass lossless BF16 Huffman-to-WMMA short-prompt projection (gfx1151 Wave32).
// Decodes compressed BF16 weights once into LDS and multiplies m <= 64 input rows with BF16 WMMA,
// avoiding the full-matrix DRAM expand + read-back round-trip on short tails (m = 9..64).
#pragma once

#include "huffman_device.h"
#include "native_tile.h"

namespace crucible::nemochonk::kernels::native_huffman_brief {

namespace detail {

using crucible::LoadB128;
using crucible::StreamRsrc;
using linear::Float8;
using linear::Short16;

// Pad each 16-BF16 weight row to 9 dwords (coprime to 32) so both horizontal decode stores
// and vertical WMMA reads are free of LDS bank conflicts.
union BriefStage {
  struct {
    uint32_t lut[huffman::kTableSize];
    uint32_t w[16][16][9];
  } dec;
  float red[16][16][17];
};
static_assert(sizeof(BriefStage) <= 20480);

__global__ void __launch_bounds__(256)
    FloatToBf16Kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t count) {
  const size_t i = (size_t(blockIdx.x) * 256u + size_t(threadIdx.x)) * 4u;
  if (i + 4u <= count) {
    float v[4];
    __builtin_memcpy(v, src + i, 16);
    uint16_t b[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) b[j] = format::Bfloat(v[j]);
    __builtin_memcpy(dst + i, b, 8);
  } else {
    for (size_t j = i; j < count; ++j) dst[j] = format::Bfloat(src[j]);
  }
}

template <unsigned K>
__global__ void __launch_bounds__(256)
    UnpackPanelToRowMajorKernel(const uint16_t* __restrict__ panel, uint16_t* __restrict__ dst, int rows) {
  constexpr unsigned kVectors = K / 8u;
  const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  const size_t total = size_t(rows) * size_t(kVectors);
  if (idx >= total) return;
  const size_t r = idx / kVectors;
  const size_t c = idx % kVectors;
  const size_t src_idx = ((r >> 7) * size_t(kVectors) + c) * 128u + (r & 127u);
  reinterpret_cast<crucible::U32x4*>(dst)[idx] = reinterpret_cast<const crucible::U32x4*>(panel)[src_idx];
}

template <unsigned K, int M, native_tile::Out Kind, class Output>
__global__ void __launch_bounds__(512)
    HuffmanBriefKernel(const uint32_t* __restrict__ words, unsigned word_bytes,
                       const huffman::Row* __restrict__ index, const crucible::U32x4* __restrict__ table,
                       unsigned escape_bits, unsigned view_rows, const uint16_t* __restrict__ x_bf16,
                       Output* __restrict__ y, int rows, int n, int y_stride, int col_offset) {
  static_assert(K == 3072 || K == 1536 || K == 768);
  static_assert(M == 16 || M == 32 || M == 64);
  constexpr unsigned kPerGroup = huffman::kCols / K;
  constexpr int kGroups = M / 16;
  static_assert(!(K == 768 && M == 64));  // Cap K=768 at M<=32 to keep VGPRs well below spill limit.

  __shared__ BriefStage smem;

  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 5;
  const unsigned lane = tid & 31u;
  const unsigned l16 = lane & 15u;
  const unsigned row_base = blockIdx.y * unsigned(M);
  const int local_rows = min(M, rows - int(row_base));
  if (local_rows <= 0) return;

  const unsigned group = blockIdx.x * 16u + wave;
  const bool valid_group = group < view_rows;
  const auto data = StreamRsrc(words, word_bytes);
  const auto headers = StreamRsrc(reinterpret_cast<const uint32_t*>(index), view_rows * sizeof(huffman::Row));
  const unsigned header = (valid_group ? group : 0u) * sizeof(huffman::Row);
  const auto start = LoadB128<huffman::kCold>(headers, header, 0);
  const auto lengths = __builtin_amdgcn_raw_buffer_load_b32(headers, header + 16u + lane * 4u, 0, huffman::kCold);

  if (tid < 256u) {
    const auto entry = table[tid];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) smem.dec.lut[4u * tid + i] = entry[i];
  }
  linear::PanelSync();

  const bool raw = valid_group && (start[0] == start[1]);
  huffman::Window streams[huffman::kStreams];
  if (valid_group && !raw) {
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
  Float8 acc[kPerGroup][kGroups] = {};

#pragma unroll 1
  for (unsigned t = 0; t < huffman::kSlices; ++t) {
    crucible::U32x4 low[2];
    if (valid_group && !raw) {
      low[0] = LoadB128<huffman::kCold>(data, low_base + (2u * t * 32u + lane) * 16u, 0);
      low[1] = LoadB128<huffman::kCold>(data, low_base + ((2u * t + 1u) * 32u + lane) * 16u, 0);
    }
#pragma unroll
    for (unsigned g = 0; g < huffman::kStreams; ++g) {
      crucible::U32x4 vec{};
      if (valid_group) {
        if (raw) {
          const unsigned col = ((g * huffman::kSlices + t) * 32u + lane) * 8u;
          vec = LoadB128<huffman::kCold>(data, start[0] * 4u + col * 2u, 0);
        } else {
          const uint32_t b0 = low[g >> 1][(g & 1u) * 2u + 0u];
          const uint32_t b1 = low[g >> 1][(g & 1u) * 2u + 1u];
          vec[0] = streams[g].Next(smem.dec.lut, escape_bits, b0, 0);
          vec[1] = streams[g].Next(smem.dec.lut, escape_bits, b0, 1);
          vec[2] = streams[g].Next(smem.dec.lut, escape_bits, b1, 0);
          vec[3] = streams[g].Next(smem.dec.lut, escape_bits, b1, 1);
        }
      }
      __builtin_memcpy(&smem.dec.w[lane >> 1][wave][(lane & 1u) * 4u], &vec, 16);
      linear::PanelSync();

      unsigned k_col_base = 0;
      unsigned sub = 0;
      if constexpr (K == 3072) {
        k_col_base = (g * huffman::kSlices + t) * 256u;
        sub = 0;
      } else if constexpr (K == 1536) {
        k_col_base = ((g & 1u) * huffman::kSlices + t) * 256u;
        sub = g >> 1;
      } else {
        k_col_base = t * 256u;
        sub = g;
      }
      const unsigned k0 = k_col_base + wave * 16u;
      Short16 b_frag;
      __builtin_memcpy(&b_frag, &smem.dec.w[wave][l16][0], sizeof(b_frag));

#pragma unroll
      for (int mg = 0; mg < kGroups; ++mg) {
        const int mr = min(mg * 16 + int(l16), local_rows - 1);
        Short16 a_frag;
        __builtin_memcpy(&a_frag, x_bf16 + size_t(row_base + unsigned(mr)) * K + k0, sizeof(a_frag));
        acc[sub][mg] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc[sub][mg]);
      }
      linear::PanelSync();
    }
  }

#pragma unroll
  for (unsigned sub = 0; sub < kPerGroup; ++sub) {
#pragma unroll
    for (int mg = 0; mg < kGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        smem.red[wave][2 * i + int(lane >> 4)][l16] = acc[sub][mg][i];
      }
      linear::PanelSync();
      if (tid < 256u) {
        const int r_in = int(tid >> 4);
        const int c_in = int(tid & 15u);
        const int m_row = int(row_base) + mg * 16 + r_in;
        const int out_col = int((blockIdx.x * 16u + unsigned(c_in)) * kPerGroup + sub);
        if (m_row < rows && out_col < n) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 16; ++w) sum += smem.red[w][r_in][c_in];
          auto& dst = y[size_t(m_row) * size_t(y_stride) + size_t(col_offset + out_col)];
          if constexpr (Kind == native_tile::Out::kBf16) dst = format::Bfloat(sum);
          else if constexpr (Kind == native_tile::Out::kRounded) dst = format::Expand(format::Bfloat(sum));
          else dst = sum;
        }
      }
      linear::PanelSync();
    }
  }
}

}  // namespace detail

inline hipError_t PackRowMajorBf16(const float* x, uint16_t* dst, size_t count, hipStream_t stream = nullptr) {
  if (!x || !dst || count == 0) return hipErrorInvalidValue;
  const size_t blocks = (count + 1023u) / 1024u;
  detail::FloatToBf16Kernel<<<unsigned(blocks), 256, 0, stream>>>(x, dst, count);
  return hipGetLastError();
}

template <unsigned K>
inline hipError_t UnpackPanelToRowMajorBf16(const uint16_t* panel, uint16_t* dst, int rows,
                                            hipStream_t stream = nullptr) {
  static_assert(K % 8 == 0);
  if (!panel || !dst || rows <= 0) return hipErrorInvalidValue;
  const size_t total = size_t(rows) * size_t(K / 8u);
  const size_t blocks = (total + 255u) / 256u;
  detail::UnpackPanelToRowMajorKernel<K><<<unsigned(blocks), 256, 0, stream>>>(panel, dst, rows);
  return hipGetLastError();
}

template <unsigned K, native_tile::Out Kind, class Output>
inline hipError_t ProjectBf16Input(huffman::View view, const uint16_t* x_bf16, Output* y,
                                   int rows, int n, int y_stride = 0, int col_offset = 0,
                                   hipStream_t stream = nullptr) {
  static_assert(K == 3072 || K == 1536 || K == 768);
  constexpr unsigned kPerGroup = huffman::kCols / K;
  if (y_stride == 0) y_stride = n;
  if (rows <= 0 || rows > 64 || n <= 0 || !view.rows || view.rows > huffman::kMaxRows ||
      size_t(n) * K != size_t(view.rows) * huffman::kCols || !view.words || !view.index || !view.table ||
      !x_bf16 || !y || col_offset < 0 || col_offset + n > y_stride) {
    return hipErrorInvalidValue;
  }
  const unsigned bx = (view.rows + 15u) / 16u;
  auto launch = [&]<int M>() {
    const dim3 grid(bx, unsigned((rows + M - 1) / M));
    detail::HuffmanBriefKernel<K, M, Kind><<<grid, 512, 0, stream>>>(
        view.words, view.word_count * 4u, view.index, reinterpret_cast<const crucible::U32x4*>(view.table),
        view.escape_bits, view.rows, x_bf16, y, rows, n, y_stride, col_offset);
  };
  if (rows <= 16) launch.template operator()<16>();
  else if (rows <= 32 || K == 768) launch.template operator()<32>();
  else {
    if constexpr (K != 768) launch.template operator()<64>();
  }
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_huffman_brief
