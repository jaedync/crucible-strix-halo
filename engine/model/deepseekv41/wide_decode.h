// Decode projections for one pass of up to 32 rows. Each wave streams one 16-column slab once and
// multiplies it with one or two 16-row WMMA tiles, so the DRAM traffic does not grow with the rows.
// The accumulation order depends on the column only: a row has the same bits at every batch size
// and in every batch position. CRUCIBLE_EXACT=1 never uses these kernels.
#pragma once

#include "gpu_kernels.h"
#include "prefill_policy.h"
#include "router_wmma.h"

namespace crucible::deepseekv41 {

inline constexpr int kDsv41WideStageStride = 132;  // 128 columns and a pad against LDS bank conflicts

template <int K, int RM>
inline constexpr int kDsv41WideLdsWords =
    (8 * 8 * TileDwords(K) + 8 * kGemmWaveWords) > (16 * RM * kDsv41WideStageStride)
        ? (8 * 8 * TileDwords(K) + 8 * kGemmWaveWords)
        : (16 * RM * kDsv41WideStageStride);

// The arguments match Dsv41Exl3FastGemvBody. Fused writes the final output, and a K split
// writes partial sums for the shared output transform.
template <int K, int RM, bool Fused>
__device__ __forceinline__ void Dsv41WideGemvBody(const uint32_t* tiles, const __half* out_scale, const __half* xh,
                                                  int in_dim, int out_dim, int rows, int g, int s, int S,
                                                  int round_bf16, int out_stride, int out_col_off, float* dst,
                                                  uint32_t* lds) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(K == 4 || K == 5 || K == 6);
  static_assert(RM == 1 || RM == 2);
  using B128 = uint32_t __attribute__((ext_vector_type(4)));
  using B64 = uint32_t __attribute__((ext_vector_type(2)));
  constexpr int kT = TileDwords(K);
  constexpr int kChunk = 8;
  constexpr int kChunkDwords = kChunk * kT;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int b = g * 8 + wave;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int span = __builtin_amdgcn_readfirstlane(A / S);
  const int a0 = s * span;
  const int n_chunks = span >> 3;
  if (b * 16 >= out_dim || n_chunks <= 0 || (span & 7) != 0) return;

  const LaneWindow<K> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT, d2 = (win.d0 + 2) % kT;
  const auto rs = StreamRsrc(
      Dsv41UniformPtr(tiles) + (static_cast<size_t>(b) * static_cast<size_t>(A) + static_cast<size_t>(a0)) * kT,
      static_cast<uint32_t>(span * kT * 4));
  // The input descriptor returns zero for the padding rows of the last tile.
  const uint32_t x_bytes = static_cast<uint32_t>(rows * in_dim * 2);
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(Dsv41UniformPtr(xh)), x_bytes);
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = r * 16 + (lane & 15);
    xo[r] = row < rows ? static_cast<uint32_t>(row * in_dim * 2) : x_bytes;
  }

  // Rotate the first chunk by wave, group and split to spread the DRAM channels.
  const int off = __builtin_amdgcn_readfirstlane((wave * 3 + g * 5 + s * 7) % n_chunks);
  auto chunk_at = [&](int c) { return c + off >= n_chunks ? c + off - n_chunks : c + off; };

  uint32_t* weights = lds + wave * kChunkDwords;
  uint32_t* fragment = lds + 8 * kChunkDwords + wave * kGemmWaveWords;
  B128 w0, w1, w2;
  B64 w2_half;
  auto load = [&](int c) {
    const int so = c * kChunkDwords * 4;
    w0 = LoadB128<kDsv41StreamOnceAux>(rs, lane * 16, so);
    w1 = LoadB128<kDsv41StreamOnceAux>(rs, (32 + lane) * 16, so);
    if constexpr (K == 5) w2_half = __builtin_amdgcn_raw_buffer_load_b64(rs, 1024 + lane * 8, so, kDsv41StreamOnceAux);
    if constexpr (K == 6) w2 = LoadB128<kDsv41StreamOnceAux>(rs, (64 + lane) * 16, so);
  };

  GemmF8 acc[RM] = {};
  load(chunk_at(0));
  for (int c = 0; c < n_chunks; ++c) {
    const int a_base = a0 + chunk_at(c) * kChunk;
    reinterpret_cast<B128*>(weights)[lane] = w0;
    reinterpret_cast<B128*>(weights)[32 + lane] = w1;
    if constexpr (K == 5) reinterpret_cast<B64*>(weights + 256)[lane] = w2_half;
    if constexpr (K == 6) reinterpret_cast<B128*>(weights)[64 + lane] = w2;
    GemmWaveSync();
    // Request the inputs of this chunk before the next weights: loads return in order.
    GemmH16 x[kChunk][RM];
#pragma unroll
    for (int f = 0; f < kChunk; ++f) {
#pragma unroll
      for (int r = 0; r < RM; ++r) x[f][r] = GemmAFragment<false>(xrs, xo[r], a_base + f, nullptr, 0);
    }
    if (c + 1 < n_chunks) load(chunk_at(c + 1));
#pragma unroll
    for (int f = 0; f < kChunk; ++f) {
      const uint32_t* tile = weights + f * kT;
      __half2 p[4];
      DecodeLane<K, kMulTrue16, kCbMul1>(tile[d0], tile[d1], K >= 5 ? tile[d2] : 0u, win.shift, p);
      const GemmH16 bf = GemmBFragment<true>(p, fragment, lane);
#pragma unroll
      for (int r = 0; r < RM; ++r) acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x[f][r], bf, acc[r]);
    }
    GemmWaveSync();
  }

  if constexpr (Fused) {
    __syncthreads();
    float* stage = reinterpret_cast<float*>(lds);
#pragma unroll
    for (int r = 0; r < RM; ++r) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        stage[(r * 16 + 2 * z + (lane >> 4)) * kDsv41WideStageStride + wave * 16 + (lane & 15)] = acc[r][z];
      }
    }
    __syncthreads();
    const int c0 = g * 128 + lane * 4;
    __half sc[4];
    LinScaleLane(Dsv41UniformPtr(out_scale), c0, sc);
    for (int r = wave; r < rows; r += 8) {
      float v[4];
      LinOutLane<true>(stage + r * kDsv41WideStageStride + lane * 4, sc, v);
      float* out = dst + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + out_col_off + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(v[i]) : v[i];
    }
  } else {
    float* part = dst + static_cast<size_t>(s) * static_cast<size_t>(rows) * static_cast<size_t>(out_dim);
#pragma unroll
    for (int r = 0; r < RM; ++r) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int row = r * 16 + 2 * z + (lane >> 4);
        if (row < rows) part[static_cast<size_t>(row) * static_cast<size_t>(out_dim) + b * 16 + (lane & 15)] = acc[r][z];
      }
    }
  }
#endif
}

// Grid: (out_dim / 128, S). Block: 256.
template <int K, int RM, bool Fused>
__global__ void __launch_bounds__(256)
Dsv41WideGemvKernel(const uint32_t* __restrict__ tiles, const __half* __restrict__ out_scale,
                    const __half* __restrict__ xh, int in_dim, int out_dim, int rows, int S, int round_bf16,
                    float* __restrict__ dst) {
  alignas(16) __shared__ uint32_t lds[kDsv41WideLdsWords<K, RM>];
  Dsv41WideGemvBody<K, RM, Fused>(tiles, out_scale, xh, in_dim, out_dim, rows, static_cast<int>(blockIdx.x),
                                  Fused ? 0 : static_cast<int>(blockIdx.y), Fused ? 1 : S, round_bf16, out_dim, 0, dst,
                                  lds);
}

// The grouped wo_a projection in one launch. Grid: (o_rank / 128, groups, S). Block: 256.
template <int K, int RM, bool Fused>
__global__ void __launch_bounds__(256)
Dsv41WideWoAKernel(const Dsv41DeviceLinear* __restrict__ wo_a, const __half* __restrict__ xh, int rows, int groups,
                   int grp_in, int o_rank, int S, float* __restrict__ dst) {
  alignas(16) __shared__ uint32_t lds[kDsv41WideLdsWords<K, RM>];
  const int grp = static_cast<int>(blockIdx.y);
  const Dsv41DeviceLinear lin = wo_a[grp];
  const size_t rows_sz = static_cast<size_t>(rows);
  float* out = Fused ? dst : dst + static_cast<size_t>(grp) * S * rows_sz * o_rank;
  Dsv41WideGemvBody<K, RM, Fused>(lin.tiles, lin.out_scale, xh + static_cast<size_t>(grp) * rows_sz * grp_in, grp_in,
                                  o_rank, rows, static_cast<int>(blockIdx.x), Fused ? 0 : static_cast<int>(blockIdx.z),
                                  Fused ? 1 : S, 1, groups * o_rank, grp * o_rank, out, lds);
}

// Engram embeddings are FP8 E4M3 values times a power of two from 2^-10 to 2^-5 in the released table.
// Each such value is exact in FP16. Grid: ceil(elements / 1024). Block: 256.
__global__ void __launch_bounds__(256)
Dsv41WideInputKernel(const float* __restrict__ x, size_t elements, __half* __restrict__ out) {
  const size_t base = static_cast<size_t>(blockIdx.x) * 1024 + threadIdx.x * 4;
#pragma unroll
  for (size_t i = base; i < base + 4; ++i) {
    if (i < elements) out[i] = __float2half(x[i]);
  }
}

// Dense F16 weights stored by output column. A wave streams 128 bytes of each of its 16 columns per chunk.
// Grid: out_dim / 128. Block: 256.
template <int RM>
__global__ void __launch_bounds__(256)
Dsv41WideF16Kernel(const __half* __restrict__ x, const __half* __restrict__ w, int rows, int in_dim, int out_dim,
                   int round_bf16, float* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
  using B128 = uint32_t __attribute__((ext_vector_type(4)));
  constexpr int kChunk = 64;                 // input elements per chunk: one cache line of each column
  constexpr int kStride = kChunk / 8 + 1;    // b128 per column, with a pad against LDS bank conflicts
  alignas(16) __shared__ B128 lds[8][16 * kStride];
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5));
  const int col0 = static_cast<int>(blockIdx.x) * 128 + wave * 16;
  const uint32_t col_bytes = static_cast<uint32_t>(in_dim * 2);
  const auto rs = StreamRsrc(reinterpret_cast<const uint32_t*>(Dsv41UniformPtr(w) + static_cast<size_t>(col0) * in_dim),
                             16 * col_bytes);
  const uint32_t x_bytes = static_cast<uint32_t>(rows) * col_bytes;
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(Dsv41UniformPtr(x)), x_bytes);
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = r * 16 + (lane & 15);
    xo[r] = row < rows ? static_cast<uint32_t>(row) * col_bytes : x_bytes;
  }
  const int n_chunks = in_dim / kChunk;
  const int off = __builtin_amdgcn_readfirstlane((wave * 5 + static_cast<int>(blockIdx.x) * 3) % n_chunks);
  auto chunk_at = [&](int c) { return c + off >= n_chunks ? c + off - n_chunks : c + off; };

  // Load q covers columns 4q to 4q+3. Eight lanes read one whole line.
  B128 v[4];
  auto load = [&](int c) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      v[q] = LoadB128<kDsv41StreamOnceAux>(rs, (q * 4 + (lane >> 3)) * col_bytes + (lane & 7) * 16, c * kChunk * 2);
    }
  };
  B128* mine = lds[wave];
  GemmF8 acc[RM] = {};
  load(chunk_at(0));
  for (int c = 0; c < n_chunks; ++c) {
    const int a_base = chunk_at(c) * (kChunk / 16);
#pragma unroll
    for (int q = 0; q < 4; ++q) mine[(q * 4 + (lane >> 3)) * kStride + (lane & 7)] = v[q];
    GemmWaveSync();
    GemmH16 af[kChunk / 16][RM];
#pragma unroll
    for (int f = 0; f < kChunk / 16; ++f) {
#pragma unroll
      for (int r = 0; r < RM; ++r) af[f][r] = GemmAFragment<false>(xrs, xo[r], a_base + f, nullptr, 0);
    }
    if (c + 1 < n_chunks) load(chunk_at(c + 1));
#pragma unroll
    for (int f = 0; f < kChunk / 16; ++f) {
      GemmH16 bf;
      auto* bp = reinterpret_cast<B128*>(&bf);
      bp[0] = mine[(lane & 15) * kStride + 2 * f];
      bp[1] = mine[(lane & 15) * kStride + 2 * f + 1];
#pragma unroll
      for (int r = 0; r < RM; ++r) acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[f][r], bf, acc[r]);
    }
    GemmWaveSync();
  }
#pragma unroll
  for (int r = 0; r < RM; ++r) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = r * 16 + 2 * z + (lane >> 4);
      if (row < rows) {
        out[static_cast<size_t>(row) * out_dim + col0 + (lane & 15)] = round_bf16 ? Dsv41RoundBf16(acc[r][z]) : acc[r][z];
      }
    }
  }
#endif
}

}  // namespace crucible::deepseekv41
