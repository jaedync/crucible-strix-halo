// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_linear_gpu.h"

namespace crucible::nemochonk::flash::packed {
// Interleave transformed input pairs in L1/MALL for R in {2, 3, 4, 8} rows so
// wide decode matrices stay at <= 12 KiB LDS (2 WG/CU) without duplicating weights
// or wasting padded rows on small batches (C=1 MTP-3, C=4 AR).
template <int Stride>
static __global__ void __launch_bounds__(Stride * 32) Pack(
    uint32_t* out, const float* x, const uint16_t* su, int in, int rows) {
  static_assert(Stride == 2 || Stride == 4 || Stride == 8);
  __shared__ uint32_t tile[Stride][64];
  const int t = int(threadIdx.x), lane = t & 31, r = t >> 5, c = 128 * int(blockIdx.x) + 4 * lane;
  const int row = int(blockIdx.y) * Stride + r;
  const int src = min(row, rows - 1);
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = x[size_t(src) * in + c + i];
  uint16_t encoded[4];
  exl3::TransformIn(v, su + c, encoded);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    uint32_t word;
    __builtin_memcpy(&word, encoded + 2 * j, sizeof(word));
    tile[r][2 * lane + j] = word;
  }
  __syncthreads();
  // Coalesced global stores: consecutive threads write consecutive Stride-interleaved words.
  const size_t base = (size_t(blockIdx.y) * (in / 2) + size_t(blockIdx.x) * 64) * Stride;
  constexpr int kThreads = Stride * 32;
  for (int idx = t; idx < 64 * Stride; idx += kThreads) {
    out[base + idx] = tile[idx % Stride][idx / Stride];
  }
}

template <int K, int R, int Stride>
__device__ __forceinline__ void ProductBlock(
    float* y, const uint32_t* x, const uint32_t* tiles, const uint16_t* sv,
    int in, int out, int rows, int col, int row_group) {
  static_assert((Stride == 2 && R == 2) || (Stride == 4 && (R == 3 || R == 4)));
  using U2 = uint32_t __attribute__((ext_vector_type(2)));
  using U4 = uint32_t __attribute__((ext_vector_type(4)));
  constexpr int T = TileDwords(K), PF = 4;
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), q = lane & 3;
  const int b = col / 16 + wave, blocks = in / 16;
  const LaneWindow<K> win(lane);
  const auto rs = StreamRsrc(tiles + size_t(b) * blocks * T, uint32_t(blocks * T * 4));
  const uint32_t* x_base = x + size_t(row_group) * (in / 2) * Stride;
  float lo[R][2] = {}, hi[R][2] = {};
  uint32_t words[PF][3];
  auto load = [&](int a, int f) {
#pragma unroll
    for (int j = 0; j < 3; j++)
      words[f][j] = __builtin_amdgcn_raw_buffer_load_b32(rs, 4 * ((win.d0 + j) % T) + a * T * 4, 0, kCacheSlcDlc);
  };
#pragma unroll
  for (int f = 0; f < PF; f++) load(f, f);
  for (int base = 0; base < blocks; base += PF) {
#pragma unroll
    for (int f = 0; f < PF; f++) {
      int a = base + f;
      uint32_t xa_arr[R], xb_arr[R];
      if constexpr (Stride == 2) {
        const auto* p2 = reinterpret_cast<const U2*>(x_base);
        const U2 v0 = p2[a * 8 + q], v1 = p2[a * 8 + q + 4];
        xa_arr[0] = v0[0]; xa_arr[1] = v0[1];
        xb_arr[0] = v1[0]; xb_arr[1] = v1[1];
      } else {
        const auto* p4 = reinterpret_cast<const U4*>(x_base);
        const U4 v0 = p4[a * 8 + q], v1 = p4[a * 8 + q + 4];
#pragma unroll
        for (int r = 0; r < R; r++) { xa_arr[r] = v0[r]; xb_arr[r] = v1[r]; }
      }
      __half2 p[4];
      DecodeLane<K, kMulMode>(words[f][0], words[f][1], words[f][2], win.shift, p);
      load(a + PF, f);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int r = 0; r < R; r++) {
        auto low = __builtin_bit_cast(__half2, xa_arr[r]);
        auto high = __builtin_bit_cast(__half2, xb_arr[r]);
        lo[r][0] = Dot2(p[0], low, lo[r][0]); hi[r][0] = Dot2(p[1], high, hi[r][0]);
        lo[r][1] = Dot2(p[2], low, lo[r][1]); hi[r][1] = Dot2(p[3], high, hi[r][1]);
      }
    }
  }
  __shared__ float partial[R][128];
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      float sum = lo[r][j] + hi[r][j];
      sum += __shfl_xor(sum, 1);
      sum += __shfl_xor(sum, 2);
      if (!q) partial[r][wave * 16 + (lane >> 2) + j * 8] = sum;
    }
  }
  __syncthreads();
  if (wave >= R || row_group * Stride + wave >= rows) return;
  float v[4];
  LinOutLane<false>(partial[wave] + 4 * lane, reinterpret_cast<const __half*>(sv + col + 4 * lane), v);
#pragma unroll
  for (int j = 0; j < 4; j++) y[(size_t(row_group) * Stride + wave) * out + col + 4 * lane + j] = v[j];
}

// Each wave owns one input phase across four output tiles. Consequently all
// 32 lanes read the same Pack<8> words, and each dual dot can use an SGPR.
using PhaseWords = uint32_t __attribute__((ext_vector_type(8)));
using PhaseInput = const PhaseWords __attribute__((address_space(4)))*;

template <int R>
__device__ __forceinline__ void StorePhases(float* y, const uint16_t* sv, int out, int rows, int col,
                                           int first, const float (&lo)[R][2], const float (&hi)[R][2]) {
  // Four rows per exchange keep LDS at 8 KiB. Match the two XOR shuffles
  // exactly: first add the low and high sums, then (q0 + q1) + (q2 + q3).
  __shared__ float sums[4][4][128];
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int q = wave & 3, c = (wave / 4 * 4 + lane / 8) * 16 + (lane & 7);
#pragma unroll
  for (int s = 0; s < R; s += 4) {
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int j = 0; j < 2; ++j) sums[r][q][c + j * 8] = lo[s + r][j] + hi[s + r][j];
    window::LocalBarrier();
    const int row = first + s + q;
    if (wave < 4 && row < rows) {
      float v[4], t[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int n = 4 * lane + j;
        t[j] = (sums[q][0][n] + sums[q][1][n]) + (sums[q][2][n] + sums[q][3][n]);
      }
      LinOutLane<false>(t, reinterpret_cast<const __half*>(sv + col + 4 * lane), v);
#pragma unroll
      for (int j = 0; j < 4; ++j) y[size_t(row) * out + col + 4 * lane + j] = v[j];
    }
    if (s + 4 < R) window::LocalBarrier();
  }
}

template <int R>
__device__ __forceinline__ void PhaseProduct(float* y, const uint32_t* x, const uint32_t* tiles,
                                           const uint16_t* sv, int in, int out, int rows, int col, int group) {
  static_assert(R == 12 || R == 16);
  constexpr int K = 35, T = TileDwords(K), PF = 2;
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int q = wave & 3, blocks = in / 16, b = col / 16 + (wave >> 2) * 4;
  const LaneWindow<K> win((lane & 7) * 4 + q);
  const auto rs = StreamRsrc(tiles + size_t(b) * blocks * T, uint32_t(4 * blocks * T * 4));
  const uint32_t skip = uint32_t((lane >> 3) * blocks * T * 4);
  uint32_t words[PF][3];
  auto load = [&](int a, int f) {
    // The other three waves reuse the cache lines. Include a in the bounded offset.
#pragma unroll
    for (int j = 0; j < 3; ++j)
      words[f][j] = __builtin_amdgcn_raw_buffer_load_b32(
          rs, skip + 4 * ((win.d0 + j) % T) + a * T * 4, 0, kCacheDefault);
  };
  const size_t stride = size_t(in / 2);
  const auto* px = reinterpret_cast<PhaseInput>(reinterpret_cast<uintptr_t>(x + size_t(group) * 16 * stride));
  PhaseWords xa[2], xb[2];
  auto fetch = [&](int a) {
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const auto* p = px + g * stride;
      xa[g] = p[a * 8 + q];
      xb[g] = p[a * 8 + q + 4];
    }
  };
  float lo[R][2] = {}, hi[R][2] = {};
#pragma unroll
  for (int f = 0; f < PF; ++f) load(f, f);
  fetch(0);
  for (int base = 0; base < blocks; base += PF) {
#pragma unroll
    for (int f = 0; f < PF; ++f) {
      const int a = base + f;
      __half2 p[4];
      DecodeLane<K, kMulMode>(words[f][0], words[f][1], words[f][2], win.shift, p);
      load(a + PF, f);
      const PhaseWords low[2] = {xa[0], xa[1]}, high[2] = {xb[0], xb[1]};
      fetch(a + 1 < blocks ? a + 1 : a);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const auto u = __builtin_bit_cast(__half2, uint32_t(low[r / 8][r % 8]));
        const auto v = __builtin_bit_cast(__half2, uint32_t(high[r / 8][r % 8]));
        lo[r][0] = Dot2(u, p[0], lo[r][0]); lo[r][1] = Dot2(u, p[2], lo[r][1]);
        hi[r][0] = Dot2(v, p[1], hi[r][0]); hi[r][1] = Dot2(v, p[3], hi[r][1]);
      }
    }
  }
  StorePhases(y, sv, out, rows, col, group * 16, lo, hi);
}

// 16-row packed Product (reads 2 consecutive Pack<8> groups per weight stream,
// halving DRAM weight reads for rows 9..16 and cutting by 1/3 for rows 17..32; 0-ULP bit-exact).
template <int K>
__device__ __forceinline__ void ProductBlock16(
    float* y, const uint32_t* x, const uint32_t* tiles, const uint16_t* sv,
    int in, int out, int rows, int col, int row_group16) {
  using U4 = uint32_t __attribute__((ext_vector_type(4)));
  constexpr int T = TileDwords(K), PF = 4;
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), q = lane & 3;
  const int b = col / 16 + wave, blocks = in / 16;
  const LaneWindow<K> win(lane);
  const auto rs = StreamRsrc(tiles + size_t(b) * blocks * T, uint32_t(blocks * T * 4));
  const size_t gwords = size_t(in / 2) * 8;
  const auto* p0 = reinterpret_cast<const U4*>(x + size_t(row_group16 * 2) * gwords);
  const auto* p1 = reinterpret_cast<const U4*>(x + size_t(row_group16 * 2 + 1) * gwords);
  float lo[16][2] = {}, hi[16][2] = {};
  uint32_t words[PF][3];
  auto load = [&](int a, int f) {
#pragma unroll
    for (int j = 0; j < 3; j++)
      words[f][j] = __builtin_amdgcn_raw_buffer_load_b32(rs, 4 * ((win.d0 + j) % T) + a * T * 4, 0, kCacheSlcDlc);
  };
#pragma unroll
  for (int f = 0; f < PF; f++) load(f, f);
  for (int base = 0; base < blocks; base += PF) {
#pragma unroll
    for (int f = 0; f < PF; f++) {
      const int a = base + f;
      __half2 p[4];
      DecodeLane<K, kMulMode>(words[f][0], words[f][1], words[f][2], win.shift, p);
      load(a + PF, f);
      __builtin_amdgcn_sched_barrier(0);
      const int off = a * 16 + q * 2;
      auto accum8 = [&](const U4* gp, int rbase) {
        const U4 va0 = gp[off], va1 = gp[off + 1], vb0 = gp[off + 8], vb1 = gp[off + 9];
        uint32_t xa[8], xb[8];
        __builtin_memcpy(xa, &va0, 16);
        __builtin_memcpy(xa + 4, &va1, 16);
        __builtin_memcpy(xb, &vb0, 16);
        __builtin_memcpy(xb + 4, &vb1, 16);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const auto low = __builtin_bit_cast(__half2, xa[r]), high = __builtin_bit_cast(__half2, xb[r]);
          lo[rbase + r][0] = Dot2(p[0], low, lo[rbase + r][0]); hi[rbase + r][0] = Dot2(p[1], high, hi[rbase + r][0]);
          lo[rbase + r][1] = Dot2(p[2], low, lo[rbase + r][1]); hi[rbase + r][1] = Dot2(p[3], high, hi[rbase + r][1]);
        }
      };
      accum8(p0, 0);
      accum8(p1, 8);
    }
  }
  __shared__ float partial[16][128];
#pragma unroll
  for (int r = 0; r < 16; ++r) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float sum = lo[r][j] + hi[r][j];
      sum += __shfl_xor(sum, 1);
      sum += __shfl_xor(sum, 2);
      if (!q) partial[r][wave * 16 + (lane >> 2) + j * 8] = sum;
    }
  }
  __syncthreads();
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int r = pass * 8 + wave;
    const int out_row = row_group16 * 16 + r;
    if (out_row < rows) {
      float v[4];
      LinOutLane<false>(partial[r] + 4 * lane, reinterpret_cast<const __half*>(sv + col + 4 * lane), v);
#pragma unroll
      for (int j = 0; j < 4; j++) y[size_t(out_row) * out + col + 4 * lane + j] = v[j];
    }
  }
}

// Five to eight rows: all waves share one input window.
template <int K>
__device__ __forceinline__ void ProductBlock8(
    float* y, const uint32_t* x, const uint32_t* tiles, const uint16_t* sv,
    int in, int out, int rows, int col, int row_group) {
  __shared__ __attribute__((aligned(16))) uint32_t input[2][window::kWindowWords];
  __shared__ float partial[8][128];
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), blocks = in / 16;
  window::SharedGemv<K, 8, 8, K == 6 ? 4 : 8>(tiles + size_t(col / 16 + wave) * blocks * TileDwords(K),
                                              x + size_t(row_group) * (in / 2) * 8, blocks, wave, lane, input, partial);
  window::LocalBarrier();
  if (row_group * 8 + wave >= rows) return;
  float v[4];
  LinOutLane<false>(partial[wave] + 4 * lane, reinterpret_cast<const __half*>(sv + col + 4 * lane), v);
#pragma unroll
  for (int j = 0; j < 4; j++) y[(size_t(row_group) * 8 + wave) * out + col + 4 * lane + j] = v[j];
}

template <int K, int R, int Stride>
__device__ __forceinline__ void ProductTile(
    float* y, const uint32_t* x, const uint32_t* tiles, const uint16_t* sv,
    int in, int out, int rows, int col, int row_group) {
  if constexpr (R == 8) ProductBlock8<K>(y, x, tiles, sv, in, out, rows, col, row_group);
  else ProductBlock<K, R, Stride>(y, x, tiles, sv, in, out, rows, col, row_group);
}

template <int K, int R, int Stride>
static __global__ void __launch_bounds__(256) Product(
    float* y, const uint32_t* x, const uint32_t* tiles, const uint16_t* sv, int in, int out, int rows) {
  ProductTile<K, R, Stride>(y, x, tiles, sv, in, out, rows, int(blockIdx.x) * 128, int(blockIdx.y));
}

template <int K, int R>
static __global__ void __launch_bounds__(256) Product16(
    float* y, const uint32_t* x, const uint32_t* tiles, const uint16_t* sv, int in, int out, int rows) {
  if constexpr (K == 35)
    PhaseProduct<R>(y, x, tiles, sv, in, out, rows, int(blockIdx.x) * 128, int(blockIdx.y));
  else
    ProductBlock16<K>(y, x, tiles, sv, in, out, rows, int(blockIdx.x) * 128, int(blockIdx.y));
}

// Use L1/MALL packed rows whenever LDS would overflow RowsPerGroup(in)
// (rows <= RowsPerGroup stay on zero-Pack LDS GEMV; rows > RowsPerGroup use packed Product/Product16).
inline bool Use(int rows, int in, int out) {
  return rows > linear_gpu::RowsPerGroup(in) && in >= 1536 && out >= 128;
}

template <int R, int Stride>
inline void LaunchPackedChunk(float* y, const float* x, const uint32_t* tiles, const uint16_t* su,
                              const uint16_t* sv, int rows, int in, int out, int k, uint32_t* scratch) {
  const int blocks = (rows + Stride - 1) / Stride;
  Pack<Stride><<<dim3(in / 128, blocks), Stride * 32>>>(scratch, x, su, in, rows);
  HIP_OK(hipGetLastError());
  auto run = [&]<int K>() {
    Product<K, R, Stride><<<dim3(out / 128, blocks), 256>>>(y, scratch, tiles, sv, in, out, rows);
    HIP_OK(hipGetLastError());
  };
  if (k == 35) run.template operator()<35>();
  else if (k == 6) run.template operator()<6>();
  else if (k == 5) run.template operator()<5>();
  else throw std::invalid_argument("invalid packed Flash bit rate");
}

inline void LaunchPacked16(float* y, const float* x, const uint32_t* tiles, const uint16_t* su,
                           const uint16_t* sv, int rows, int in, int out, int k, uint32_t* scratch) {
  const int blocks16 = (rows + 15) / 16;
  Pack<8><<<dim3(in / 128, blocks16 * 2), 8 * 32>>>(scratch, x, su, in, rows);
  HIP_OK(hipGetLastError());
  auto run = [&]<int K>() {
    if (K == 35 && rows <= 12)
      Product16<35, 12><<<dim3(out / 128, blocks16), 256>>>(y, scratch, tiles, sv, in, out, rows);
    else
      Product16<K, 16><<<dim3(out / 128, blocks16), 256>>>(y, scratch, tiles, sv, in, out, rows);
    HIP_OK(hipGetLastError());
  };
  if (k == 35) run.template operator()<35>();
  else if (k == 6) run.template operator()<6>();
  else if (k == 5) run.template operator()<5>();
  else throw std::invalid_argument("invalid packed16 Flash bit rate");
}

inline void Linear(float* y, const float* x, const uint32_t* tiles, const uint16_t* su, const uint16_t* sv,
                   int rows, int in, int out, int k, uint32_t* scratch) {
  linear_gpu::CheckShape(rows, in, out, k);
  if (!rows) return;
  if (!scratch || !x || !y || !tiles || !su || !sv || (k != 35 && k != 5 && k != 6))
    throw std::invalid_argument("invalid packed Flash projection");
  int done = 0;
  while (done < rows) {
    const int rem = rows - done;
    float* yp = y + size_t(done) * out;
    const float* xp = x + size_t(done) * in;
    if (rem >= 16) {
      const int n = (rem / 16) * 16;
      LaunchPacked16(yp, xp, tiles, su, sv, n, in, out, k, scratch);
      done += n;
    } else if (rem >= 9) {
      LaunchPacked16(yp, xp, tiles, su, sv, rem, in, out, k, scratch);
      done += rem;
    } else if (rem >= 5) {
      LaunchPackedChunk<8, 8>(yp, xp, tiles, su, sv, rem, in, out, k, scratch);
      done += rem;
    } else if (rem == 4) {
      LaunchPackedChunk<4, 4>(yp, xp, tiles, su, sv, 4, in, out, k, scratch);
      done += 4;
    } else if (rem == 3) {
      LaunchPackedChunk<3, 4>(yp, xp, tiles, su, sv, 3, in, out, k, scratch);
      done += 3;
    } else if (rem == 2 && Use(2, in, out)) {
      LaunchPackedChunk<2, 2>(yp, xp, tiles, su, sv, 2, in, out, k, scratch);
      done += 2;
    } else {
      GpuLinear(yp, xp, tiles, su, sv, rem, in, out, k, nullptr);
      done += rem;
    }
  }
}
}  // namespace crucible::nemochonk::flash::packed
