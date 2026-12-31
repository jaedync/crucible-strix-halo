// WMMA prefill kernel for the dense FP16 and BF16 projections: router, Engram and indexer.
// Included from gpu_slice1_kernels.h inside crucible::hy4flash::compute.
#pragma once

using B16 = short __attribute__((ext_vector_type(16)));

// The high and residual halves of 16 FP32 source channels. Every column tile
// of a block uses the same split.
template <bool Bf>
struct DenseSplit {
  using Frag = std::conditional_t<Bf, B16, GemmH16>;
  Frag hi, lo;
  __device__ __forceinline__ DenseSplit(const float* x, float scale) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if constexpr (Bf) {
        const float v = x[i];
        hi[i] = Hy4BfBits(v);
        lo[i] = Hy4BfBits(v - Hy4Bf16(hi[i]));
      } else {
        const float scaled = x[i] * scale;
        hi[i] = _Float16(scaled);
        const float residual = scaled - float(hi[i]);
        lo[i] = _Float16(residual);
      }
    }
  }
  __device__ __forceinline__ GemmF8 Dot(Frag b) const {
    GemmF8 dot{};
    if constexpr (Bf) {
      dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo, b, dot);
      return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(hi, b, dot);
    } else {
      dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lo, b, dot);
      return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(hi, b, dot);
    }
  }
};

__global__ void __launch_bounds__(256) Hy4DenseScaleKernel(const float* x, int stride, int width, float* scales) {
  const int row = blockIdx.x;
  float peak = 0;
  for (int j = threadIdx.x; j < width; j += 256) peak = fmaxf(peak, fabsf(x[size_t(row) * stride + j]));
  __shared__ float maxima[8];
  for (int i = 16; i; i >>= 1) peak = fmaxf(peak, __shfl_xor(peak, i));
  if (!(threadIdx.x & 31)) maxima[threadIdx.x / 32] = peak;
  __syncthreads();
  if (!threadIdx.x) {
    for (float v : maxima) peak = fmaxf(peak, v);
    const int e = peak > 0 && isfinite(peak) ? min(126, 14 - ilogbf(peak)) : 0;
    scales[row] = ldexpf(1.f, e);
  }
}

// A block owns Tiles column tiles. Its waves run four independent K quarters
// to limit accumulated WMMA error on close router scores.
template <bool Bf, bool Router = false, int Tiles = 4>
__global__ void __launch_bounds__(128) Hy4DensePrefillKernel(
    Hy4DeviceLinear w, const float* src, int rows, int stride, float* dst, int out_stride, const float* scales) {
  static_assert(Tiles % 2 == 0);
  __shared__ GemmF8 part[4][Tiles][32];
  __shared__ unsigned guard[4][Tiles / 2];
  // 2D band supertile groups 8 row blocks (128 rows) so weights are reused 8x and source stays in L2/MALL.
  constexpr int kRowGroup = 8;
  const int n_cols = int(gridDim.x), n_rows = int(gridDim.y);
  const int linear = int(blockIdx.y) * n_cols + int(blockIdx.x);
  const int band = linear / (kRowGroup * n_cols);
  const int rem = linear - band * (kRowGroup * n_cols);
  const int band_rows = min(kRowGroup, n_rows - band * kRowGroup);
  const int col_blk = rem / band_rows;
  const int row_blk = band * kRowGroup + (rem - col_blk * band_rows);
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), lane = threadIdx.x % 32;
  const int col = col_blk * 16 * Tiles + (lane & 15);
  const int first = row_blk * 16, m = min(first + (lane & 15), rows - 1);
  const float scale = Bf ? 1.f : scales[m];
  const uint16_t* weights = Bf ? w.weight_bf16 : w.weight_f16;
  const float* own = src + size_t(m) * stride;
  unsigned risky[Tiles]{};
  GemmF8 acc[Tiles]{};
  for (int d = wave * 16; d < w.in_dim; d += 64) {
    const DenseSplit<Bf> x(own + d, scale);
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
      const int c = min(col + t * 16, w.logical_out - 1);
      const auto b = *reinterpret_cast<const typename DenseSplit<Bf>::Frag*>(weights + size_t(c) * w.in_dim + d);
      if constexpr (Router) {
        // With a scaled peak below 2^15, weights of 2^9 or more can cross
        // FP32's consecutive integer range. Test both FP16 exponents at once.
        const auto* packed = reinterpret_cast<const unsigned*>(&b);
#pragma unroll
        for (int i = 0; i < 8; ++i) risky[t] |= packed[i] & (packed[i] >> 1) & 0x20002000u;
      }
      acc[t] += x.Dot(b);
      __builtin_amdgcn_sched_barrier(0);
    }
  }
#pragma unroll
  for (int t = 0; t < Tiles; ++t) part[wave][t][lane] = acc[t];
  if constexpr (Router) {
#pragma unroll
    for (int p = 0; p < Tiles / 2; ++p) {
      const unsigned lo = __builtin_amdgcn_ballot_w32(risky[2 * p] != 0) & 0xffffu;
      const unsigned hi = __builtin_amdgcn_ballot_w32(risky[2 * p + 1] != 0) << 16;
      if (!lane) guard[wave][p] = lo | hi;
    }
  }
  __syncthreads();
#pragma unroll
  for (int p = 0; p < Tiles / 2; ++p) {
    const int t = 2 * p + wave / 2, c = col + t * 16;
    if (c >= w.logical_out) continue;
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const int i = z * 2 + (wave & 1), row = first + i * 2 + lane / 16;
      if (row < rows) {
        const float a = part[0][t][lane][i] + part[1][t][lane][i];
        const float b = part[2][t][lane][i] + part[3][t][lane][i];
        float value = Bf ? (a + b) : (a + b) / scales[row];
        if constexpr (Router) {
          const unsigned mask = guard[0][p] | guard[1][p] | guard[2][p] | guard[3][p];
          if ((mask >> (c & 31)) & 1u) {
            value = 0;
#pragma unroll 1
            for (int d = 0; d < kHidden; ++d) value += src[size_t(row) * stride + d] * Hy4Half(weights[c * kHidden + d]);
          }
        }
        dst[size_t(row) * out_stride + c] = value;
      }
    }
  }
}
