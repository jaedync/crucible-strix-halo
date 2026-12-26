// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mxfp8.h"
#include "panel_layout.h"
#include "short_prompt.h"

namespace crucible::nemochonk::kernels::g64 {
struct Matrix {
  uint8_t* values;
  uint16_t* scales;
  int n, k;
  bool panel = false;
  int bits = 8;
  int pitch = 0;  // Split vocabulary projections write slices of a full logit row.
  bool row_major = false;  // Contiguous per-row Q6 layout for output_tail random/band access.
};

// Keep one cache line of nibbles together. A verify wave visits four
// lines; a WMMA tile consumes four successive 32-element slices of each.
__device__ __forceinline__ unsigned LowOffset(unsigned row, unsigned j, int k) {
  return (row & ~31u) * k + (j / 128) * 4096 + (row & 31) * 128 + j % 128;
}

// A wave fits one 32-element block. Fit both end points with a signed
// scale so the larger extreme can use the additional negative code.
template <int Bits>
__global__ void PackLowGroups(const uint16_t* src, Matrix a, int* bad, uint8_t* extra) {
  constexpr int limit = 1 << (Bits - 1);
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= unsigned(a.n * a.k)) return;
  const float x = format::Expand(src[i]);
  if (!isfinite(x)) atomicExch(bad, 1);
  float peak = x;
#pragma unroll
  for (int d = 16; d; d /= 2) {
    const float v = __shfl_xor(peak, d, 32);
    if (fabsf(v) > fabsf(peak) || (fabsf(v) == fabsf(peak) && v < peak)) peak = v;
  }
  float best = 0, err = INFINITY;
  for (int iter = 0; iter < 9; ++iter) {
    const float trial = peak ? -peak / (limit - 1 + 0.25f * iter) : 1.f;
    const float q = fminf(limit - 1, fmaxf(-limit, rintf(x / trial)));
    float xy = x * q, xx = q * q;
#pragma unroll
    for (int d = 16; d; d /= 2) {
      xy += __shfl_xor(xy, d, 32);
      xx += __shfl_xor(xx, d, 32);
    }
    const float s = xx ? format::Expand(format::Bfloat(xy / xx)) : 0;
    const float diff = x - q * s;
    float mse = diff * diff;
#pragma unroll
    for (int d = 16; d; d /= 2) mse += __shfl_xor(mse, d, 32);
    if (mse < err) {
      best = s;
      err = mse;
    }
  }
  const int q = best ? int(fminf(limit - 1, fmaxf(-limit, rintf(x / best)))) : 0;
  if (!(i & 31)) a.scales[i / 32] = format::Bfloat(best);
  uint64_t word = uint64_t(q & ((1 << Bits) - 1)) << ((i & 7) * Bits);
#pragma unroll
  for (int d = 4; d; d /= 2) word |= __shfl_xor(word, d, 8);
  if (i & 7) return;
  const unsigned index = (a.row_major ? i : LowOffset(i / a.k, i % a.k, a.k)) / 8;
  reinterpret_cast<uint32_t*>(a.values)[index] = uint32_t(word);
  if constexpr (Bits == 5) extra[index] = word >> 32;
  if constexpr (Bits == 6) reinterpret_cast<uint16_t*>(extra)[index] = word >> 32;
}

inline hipError_t PackLow(const uint16_t* src, Matrix a, int* bad, uint8_t* extra) {
  if (!src || !a.values || !a.scales || !bad || (a.bits > 4 && !extra) || a.n <= 0 || a.k <= 0 ||
      a.n % 32 || a.k % 512 || a.bits < 4 || a.bits > 6 || int64_t(a.n) * a.k > INT32_MAX)
    return hipErrorInvalidValue;
  const int grid = a.n * a.k / 256;
  if (a.bits == 4) PackLowGroups<4><<<grid, 256>>>(src, a, bad, extra);
  if (a.bits == 5) PackLowGroups<5><<<grid, 256>>>(src, a, bad, extra);
  if (a.bits == 6) PackLowGroups<6><<<grid, 256>>>(src, a, bad, extra);
  return hipGetLastError();
}

// Sixteen codes use one aligned 64-bit load and, above four bits, a
// parallel 16- or 32-bit load. Only two codes cross a word boundary.
template <int Bits, bool Stream = false, bool Head = false>
struct Block {
  using PackedCodePair = unsigned __attribute__((ext_vector_type(2)));
  PackedCodePair lo;
  unsigned hi = 0;
  float scale;
  __device__ __forceinline__ Block(Matrix a, unsigned row, unsigned j) {
    // The Q4 screen has ordinary row-major codes and one scale per 64.
    static_assert(!Head || Bits == 4);
    const unsigned i = (Head || a.row_major ? row * a.k + j : LowOffset(row, j, a.k)) / 16;
    const auto* extra = a.values + unsigned(a.n * a.k) / 2;
    if constexpr (Stream) {
      // Decode visits each weight once. Keep the cache for shared inputs.
      const auto w = StreamRsrc(reinterpret_cast<const uint32_t*>(a.values), a.n * a.k / 2);
      lo = __builtin_amdgcn_raw_buffer_load_b64(w, i * 8, 0, linear::kCold);
      if constexpr (Bits == 6) {
        const auto e = StreamRsrc(reinterpret_cast<const uint32_t*>(extra), a.n * a.k / 4);
        hi = __builtin_amdgcn_raw_buffer_load_b32(e, i * 4, 0, linear::kCold);
      } else if constexpr (Bits == 5) {
        hi = reinterpret_cast<const uint16_t*>(extra)[i];
      }
    } else {
      lo = reinterpret_cast<const PackedCodePair*>(a.values)[i];
      if constexpr (Bits == 5) hi = reinterpret_cast<const uint16_t*>(extra)[i];
      if constexpr (Bits == 6) hi = reinterpret_cast<const uint32_t*>(extra)[i];
    }
    scale = format::Expand(a.scales[(row * a.k + j) / (Head ? 64 : 32)]);
  }
  __device__ __forceinline__ Block(PackedCodePair l, unsigned h, uint16_t s) : lo(l), hi(h), scale(format::Expand(s)) {}
  __device__ __forceinline__ float Value(int t) const {
    const unsigned offset = (t & 7) * Bits;
    const unsigned word = lo[t / 8];
    if (offset + Bits <= 32) return float(int(word << (32 - Bits - offset)) >> (32 - Bits));
    const unsigned tail = hi >> ((t / 8) * (Bits - 4) * 8);
    const unsigned v = offset >= 32 ? tail >> (offset - 32) : (word >> offset) | (tail << (32 - offset));
    return float(int(v << (32 - Bits)) >> (32 - Bits));
  }
};

template <int Bits>
struct LowPrefill {
  Matrix a;
  // The words of one block, before any conversion. Their loads can overlap.
  struct Raw { typename Block<Bits>::PackedCodePair lo; unsigned hi; uint16_t scale; };
  __device__ __forceinline__ Raw Read(size_t at) const {
    const unsigned i = (a.row_major ? unsigned(at) : LowOffset(unsigned(at) / a.k, unsigned(at) % a.k, a.k)) / 16;
    const auto* extra = a.values + unsigned(a.n * a.k) / 2;
    Raw r;
    r.lo = reinterpret_cast<const typename Block<Bits>::PackedCodePair*>(a.values)[i];
    if constexpr (Bits == 5) r.hi = reinterpret_cast<const uint16_t*>(extra)[i];
    if constexpr (Bits == 6) r.hi = reinterpret_cast<const uint32_t*>(extra)[i];
    r.scale = a.scales[at / 32];
    return r;
  }
  __device__ __forceinline__ static linear::Short16 Decode(const Raw& r) { return Round(Block<Bits>(r.lo, Bits == 4 ? 0 : r.hi, r.scale)); }
  __device__ __forceinline__ linear::Short16 operator()(size_t i) const {
    return Round(Block<Bits>(a, unsigned(i) / a.k, unsigned(i) % a.k));
  }
  __device__ __forceinline__ static linear::Short16 Round(const Block<Bits>& block) {
    linear::Short16 fragment;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const unsigned bits = __float_as_uint(block.Value(j) * block.scale);
      fragment[j] = short((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }
    return fragment;
  }
};

// Expand the matrix once rather than decoding it for every 128 rows.
// Both operands now have the same layout as the four LDS planes.
template <int Bits>
__global__ void ExpandTile(LowPrefill<Bits> source, uint16_t* dst, int k) {
  const unsigned t = blockIdx.x * 256 + threadIdx.x;
  const unsigned row = t % 128, col = t / 128, tile = col / (k / 16), j = col % (k / 16);
  const auto b = source((tile * 128 + row) * k + j * 16);
  U32x4 v[2];
  __builtin_memcpy(v, &b, sizeof(b));
  auto* d = reinterpret_cast<U32x4*>(dst);
  d[col * 256 + row] = v[0];
  d[col * 256 + 128 + row] = v[1];
}

// Coalesced expansion for LowOffset-packed Q4/Q5/Q6 matrices into TileProduct's 128-row-striped
// BF16 layout. Each 256-thread block reads one contiguous 32-row x 128-col LowOffset strip
// (unit-stride across lanes), transposes through 8 KiB XOR-swizzled LDS, and emits 512B stores.
template <int Bits>
__global__ void __launch_bounds__(256) ExpandTileCoalesced(Matrix a, uint16_t* __restrict__ dst) {
  __shared__ U32x4 smem[16][32];
  const unsigned t = threadIdx.x;
  const unsigned r = t >> 3;       // 0..31 within 32-row block
  const unsigned c = t & 7u;       // 0..7 (16-element group within 128-col strip)
  const unsigned kc = blockIdx.x;  // 0..k/128-1
  const unsigned rb = blockIdx.y;  // 0..n/32-1
  const unsigned k = unsigned(a.k);
  const unsigned total = unsigned(a.n) * k;
  const unsigned idx16 = ((rb * 32u * k + kc * 4096u) >> 4) + t;

  const auto lo_rsrc = StreamRsrc(reinterpret_cast<const uint32_t*>(a.values), total / 2u);
  const auto lo = __builtin_amdgcn_raw_buffer_load_b64(lo_rsrc, idx16 * 8u, 0, linear::kCold);
  unsigned hi = 0u;
  if constexpr (Bits == 5) {
    const auto* extra = a.values + total / 2u;
    hi = reinterpret_cast<const uint16_t*>(extra)[idx16];
  } else if constexpr (Bits == 6) {
    const auto* extra = a.values + total / 2u;
    const auto hi_rsrc = StreamRsrc(reinterpret_cast<const uint32_t*>(extra), total / 4u);
    hi = __builtin_amdgcn_raw_buffer_load_b32(hi_rsrc, idx16 * 4u, 0, linear::kCold);
  }
  const unsigned row = rb * 32u + r;
  const uint16_t scale_u16 = a.scales[(row * k + kc * 128u + c * 16u) >> 5];
  const auto frag = LowPrefill<Bits>::Round(Block<Bits>(lo, hi, scale_u16));

  U32x4 v[2];
  __builtin_memcpy(v, &frag, sizeof(frag));
  smem[c * 2u + 0u][r ^ c] = v[0];
  smem[c * 2u + 1u][r ^ c] = v[1];
  linear::PanelSync();

  const unsigned sr = t & 31u;
  const unsigned sw = t >> 5;
  const unsigned tile = rb >> 2;
  const unsigned sub = rb & 3u;
  auto* d = reinterpret_cast<U32x4*>(dst) +
            (size_t(tile) * size_t(k >> 3) + size_t(kc * 16u)) * 128u + size_t(sub * 32u);
  d[size_t(sw) * 128u + sr] = smem[sw][sr ^ (sw >> 1)];
  d[size_t(sw + 8u) * 128u + sr] = smem[sw + 8u][sr ^ ((sw + 8u) >> 1)];
}

// A wave computes 64 x 64 outputs. Adjacent blocks share weights across
// 512 rows. Issue the next global reads before WMMA on the current LDS
// stage. The final, unused prefetch falls outside each buffer descriptor.
// Split writes a stacked attention projection to separate Q, K and V rows.
template <int Rows, bool Round, bool Compact=false, bool Partial=false, bool Split=false,
          class Output, class Transform=std::nullptr_t>
__global__ void __launch_bounds__(Rows)
    TileProduct(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, Output* __restrict__ y, int n,
                int k, const uint16_t* activation = nullptr, int rows = 0, float* key = nullptr,
                float* value = nullptr, Transform transform = nullptr) {
  using namespace linear;
  constexpr bool trunk = !std::is_same_v<Transform, std::nullptr_t>;
  static_assert(Rows == 128 || Rows == 256);
  constexpr int group = 512 / Rows;
  __shared__ U32x4 a[Rows / 128][4][128], b[4][128];
  const auto [cx, ry] = ProductTile<Rows, Partial>(blockIdx.x, n / 128, rows);
  const int t = threadIdx.x, lane = t & 31;
  const int r0 = (t / 64) * 64, c0 = ((t / 32) & 1) * 64 + (lane & 15);
  const auto* in = reinterpret_cast<const uint32_t*>(x + ry * Rows * k);
  const auto x0 = StreamRsrc(in, 128 * k * 2);
  // A missing upper panel must not fetch past the packed allocation.
  const auto x1 = StreamRsrc(in + 128 * k / 2, Partial && ry * Rows + 128 >= rows ? 0 : 128 * k * 2);
  const auto wt = StreamRsrc(reinterpret_cast<const uint32_t*>(w + cx * 128 * k), 128 * k * 2);
  U32x4 ra[4], rb[group];
  auto read = [&](int j) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ra[i] = LoadB128<0>(i < group ? x0 : x1, (j * 512 + i % group * Rows + t) * 16, 0);
#pragma unroll
    for (int i = 0; i < group; ++i) rb[i] = LoadB128<0>(wt, (j * 512 + i * Rows + t) * 16, 0);
  };
  Float8 acc[4][4] = {};
  read(0);
#pragma unroll 1
  for (int j = 0; j < k / 32; ++j) {
    PanelSync();
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i / group][(t + i * Rows) % 512 / 128][t % 128] = ra[i];
#pragma unroll
    for (int i = 0; i < group; ++i) b[(t + i * Rows) / 128][t % 128] = rb[i];
    read(j + 1);
    PanelSync();
#pragma unroll
    for (int p = 0; p < 4; p += 2) {
      Short16 bb[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) bb[h] = Join(b, c0 + 16 * h, p);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const auto aa = Join(a[r0 / 128], r0 % 128 + 16 * i + (lane & 15), p);
#pragma unroll
        for (int h = 0; h < 4; ++h)
          if constexpr (trunk)
            acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                __builtin_bit_cast(Half16, aa), __builtin_bit_cast(Half16, bb[h]), acc[i][h]);
          else acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb[h], acc[i][h]);
      }
    }
  }
  if constexpr (trunk) {
    transform(acc, reinterpret_cast<float*>(a), y, key, value, ry * Rows + r0, cx * 128, rows);
  } else if constexpr (Compact) {
    static_assert(Round && std::is_same_v<Output, uint16_t>);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int r = ry * Rows + r0 + 2 * i + (lane >> 4);
      if (Partial && r >= rows) continue;
#pragma unroll
      for (int h = 0; h < 4; ++h)
        y[r * n + cx * 128 + c0 + h * 16] = format::Bfloat(acc[i / 8][h][i % 8]);
    }
  } else if constexpr (std::is_same_v<Output, uint16_t>) {
    // Each half-wave holds one MX group across two WMMA fragments.
    // W2 needs the whole transposed scratch panel. Zero input rows
    // remain zero through the bias-free W1 and its squared activation.
    static_assert(Rows == 128 && Round);
#pragma unroll
    for (int h = 0; h < 4; h += 2) {
      const int col = cx * 128 + c0 + h * 16;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int r = r0 + 2 * i + (lane >> 4);
        const int off = ry * 128 * n + (col / 8 * 128 + r) * 8 + col % 8;
        StoreActivated<16 * 128>(y + off, acc[i / 8][h][i % 8], acc[i / 8][h + 1][i % 8], activation);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  } else {
    float* dst = y + cx * 128;
    int pitch = n;
    if constexpr (Split) {
      constexpr int query = 4096 / 128, narrow = 256 / 128;
      pitch = cx < query ? 4096 : 256;
      if (cx >= query) dst = (cx < query + narrow ? key : value) + (cx - query) % narrow * 128;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int r = ry * Rows + r0 + 2 * i + (lane >> 4);
      if (Partial && r >= rows) continue;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float v = acc[i / 8][h][i % 8];
        dst[r * pitch + c0 + h * 16] = Round ? format::Expand(format::Bfloat(v)) : v;
      }
    }
  }
}

// Match Bfloat, including the sign and payload of a quieted NaN. Use a
// select instead of changing the execution mask for each output element.
__device__ __forceinline__ float GdpRound(float x) {
  const unsigned bits = __float_as_uint(x);
  const unsigned rounded = bits + 0x7fff + ((bits >> 16) & 1);
  return __uint_as_float(((bits & 0x7fffffff) > 0x7f800000 ? bits | 0x400000 : rounded) & 0xffff0000);
}

// LowPrefill<4> rounds the scaled signed codes to BF16. Keep the same
// rounding and pack two high halves with one byte permutation.
__device__ __forceinline__ U32x4 GdpUnpack(unsigned word, float scale) {
  U32x4 out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned pair[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int value = int(word << (28 - 4 * (2 * i + h))) >> 28;
      const unsigned bits = __float_as_uint(float(value) * scale);
      pair[h] = bits + 0x7fff + ((bits >> 16) & 1);
    }
    out[i] = __builtin_amdgcn_perm(pair[1], pair[0], 0x07060302u);
  }
  return out;
}

// Project a 256 x 128 tile without a global BF16 weight buffer. Each
// thread loads 32 weights for one of two K slices. Both slices stay in
// LDS while we stream one input slice at a time through the other 16 KiB.
template<bool Partial=false, class Output>
static __global__ void __launch_bounds__(256) GdpProduct(Matrix matrix, const uint16_t* __restrict__ x,
                                                        Output* __restrict__ y, int rows = 0) {
  using namespace linear;
  constexpr int k = 3072, n = 18432, Rows = 256;
  __shared__ U32x4 a[2][4][128], b[2][4][128];
  const auto [cx, ry] = ProductTile<Rows, Partial>(blockIdx.x, n / 128, rows);
  const int t = threadIdx.x, lane = t & 15;
  const int r0 = t / 64 * 64, c0 = (t / 32 % 2) * 64 + lane * 4;
  // A lane owns four adjacent output columns. Rotate the low bits to
  // avoid a four-way bank conflict on the strided column reads.
  auto bank = [](int col) { return col ^ ((col >> 3) & 3); };
  const auto* in = reinterpret_cast<const uint32_t*>(x + ry * 256 * k);
  const auto x0 = StreamRsrc(in, 128 * k * 2);
  // A missing upper panel must not fetch past the packed allocation.
  const auto x1 = StreamRsrc(in + 128 * k / 2, Partial && ry * Rows + 128 >= rows ? 0 : 128 * k * 2);
  U32x4 ra[4];
  auto read = [&](int j) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ra[i] = LoadB128<0>(i < 2 ? x0 : x1, (j * 512 + t + i % 2 * 256) * 16, 0);
  };
  Float8 acc[4][4] = {};
  // The two halves of a wave fetch adjacent groups for the same 16
  // columns. Prefetch the next pair while both current slices are in LDS.
  const int stripe = t / 32 * 16 + lane, half = t / 16 % 2;
  const int col = cx * 128 + stripe;
  U32x4 weights;
  float scale;
  auto readWeights = [&](int j) {
    const int start = (min(j, k / 32 - 2) + half) * 32;
    weights = reinterpret_cast<const U32x4*>(matrix.values)[LowOffset(col, start, k) / 32];
    scale = format::Expand(matrix.scales[(col * k + start) / 32]);
  };
  read(0);
  readWeights(0);
#pragma unroll 1
  for (int j = 0; j < k / 32; j += 2) {
    U32x4 rb[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) rb[i] = GdpUnpack(weights[i], scale);
#pragma unroll
    for (int slice = 0; slice < 2; ++slice) {
      PanelSync();
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i / 2][t / 128 + i % 2 * 2][t % 128] = ra[i];
      if (!slice) {
#pragma unroll
        for (int i = 0; i < 4; ++i) b[half][i][bank(stripe)] = rb[i];
        readWeights(j + 2);
      }
      read(j + slice + 1);
      PanelSync();
#pragma unroll
      for (int p = 0; p < 4; p += 2) {
        Short16 bb[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) bb[h] = Join(b[slice], bank(c0 + h), p);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const auto aa = Join(a[r0 / 128], r0 % 128 + 16 * i + lane, p);
#pragma unroll
          for (int h = 0; h < 4; ++h)
            acc[i][h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb[h], acc[i][h]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int r = ry * 256 + r0 + 2 * i + half;
    if (Partial && r >= rows) continue;
    mx8::Four out;
#pragma unroll
    for (int h = 0; h < 4; ++h) out[h] = GdpRound(acc[i / 8][h][i % 8]);
    auto* dst = y + r * n + cx * 128 + c0;
    if constexpr (std::is_same_v<Output, uint16_t>) {
      uint16_t packed[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) packed[h] = __float_as_uint(out[h]) >> 16;
      __builtin_memcpy(dst, packed, sizeof(packed));
    } else *reinterpret_cast<mx8::Four*>(dst) = out;
  }
}

// Specialize away bounds checks on the aligned path, including the epilogue.
template<int Rows, bool Round, bool Compact=false, class Output>
inline hipError_t MultiplyTiles(const uint16_t* x, const uint16_t* w, Output* y, int n, int k,
                                int rows, const uint16_t* activation = nullptr) {
  const int blocks = ((rows + Rows - 1) / Rows) * (n / 128);
  if (rows % 512 == 0)
    TileProduct<Rows, Round, Compact><<<blocks, Rows>>>(x, w, y, n, k, activation);
  else
    TileProduct<Rows, Round, Compact, true><<<blocks, Rows>>>(x, w, y, n, k, activation, rows);
  return hipGetLastError();
}

template<class Output>
inline hipError_t MultiplyGdp(Matrix a, const uint16_t* x, Output* y, int rows) {
  const int blocks = ((rows + 255) / 256) * (a.n / 128);
  if (rows % 512 == 0) GdpProduct<false><<<blocks, 256>>>(a, x, y);
  else GdpProduct<true><<<blocks, 256>>>(a, x, y, rows);
  return hipGetLastError();
}

// Expand a low-bit matrix once for all rows of a prompt pass.
inline hipError_t Expand(Matrix a, uint16_t* tile, hipStream_t stream = nullptr) {
  if (a.n <= 0 || a.n % 128 || a.bits < 4 || a.bits > 6) return hipErrorInvalidValue;
  if (!a.row_major && a.k > 0 && a.k % 128 == 0 && int64_t(a.n) * int64_t(a.k) <= INT32_MAX) {
    const dim3 grid(unsigned(a.k / 128), unsigned(a.n / 32));
    if (a.bits == 4)
      ExpandTileCoalesced<4><<<grid, 256, 0, stream>>>(a, tile);
    else if (a.bits == 5)
      ExpandTileCoalesced<5><<<grid, 256, 0, stream>>>(a, tile);
    else
      ExpandTileCoalesced<6><<<grid, 256, 0, stream>>>(a, tile);
    return hipGetLastError();
  }
  const int grid = a.n * a.k / 4096;
  if (a.bits == 4)
    ExpandTile<4><<<grid, 256, 0, stream>>>({a}, tile, a.k);
  else if (a.bits == 5)
    ExpandTile<5><<<grid, 256, 0, stream>>>({a}, tile, a.k);
  else
    ExpandTile<6><<<grid, 256, 0, stream>>>({a}, tile, a.k);
  return hipGetLastError();
}

// GDP uses the rounded projection only. Keep those BF16 bits through the
// scan, including when the weight expansion spans several prompt panels.
inline hipError_t ProjectGdpTiles(Matrix a, const uint16_t* packed, uint16_t* y, int rows,
                                  uint16_t* tile, bool direct) {
  if (a.bits != 4 || a.n != 18432 || a.k != 3072 || rows <= 0) return hipErrorInvalidValue;
  if (direct) return MultiplyGdp(a, packed, y, rows);
  const auto status = Expand(a, tile);
  if (status != hipSuccess) return status;
  return MultiplyTiles<256, true, true>(packed, tile, y, a.n, a.k, rows);
}

template <bool Round>
inline hipError_t MultiplyPanel(const uint16_t* packed, const uint16_t* tile, float* y, int n, int k, int rows) {
  // Smaller matrices need more independent blocks to fill all SIMD units.
  if (n <= 4096 && k <= 3072) return MultiplyTiles<128, Round>(packed, tile, y, n, k, rows);
  return MultiplyTiles<256, Round>(packed, tile, y, n, k, rows);
}

template <bool Round>
inline hipError_t ProjectTiles(Matrix a, const uint16_t* packed, float* y, int rows, uint16_t* tile) {
  // Longer batches amortize the separate expansion across more blocks.
  if (rows <= 0) return hipErrorInvalidValue;
  if (Round && rows <= 2048 && a.bits == 4 && a.n == 18432 && a.k == 3072)
    return MultiplyGdp(a, packed, y, rows);
  const auto status = Expand(a, tile);
  if (status != hipSuccess) return status;
  return MultiplyPanel<Round>(packed, tile, y, a.n, a.k, rows);
}

// Q, K and V share the packed input. One grid of 36 column tiles keeps the
// narrow K and V products busy beside Q.
inline hipError_t MultiplyAttention(const uint16_t* packed, const uint16_t* tile, float* q, float* key,
                                    float* value, int rows) {
  constexpr int n = 4608, k = 3072;
  if (rows <= 0 || !packed || !tile || !q || !key || !value) return hipErrorInvalidValue;
  const int blocks = (rows + 255) / 256 * (n / 128);
  if (rows % 512 == 0)
    TileProduct<256, true, false, false, true><<<blocks, 256>>>(packed, tile, q, n, k, nullptr, 0, key, value);
  else
    TileProduct<256, true, false, true, true><<<blocks, 256>>>(packed, tile, q, n, k, nullptr, rows, key, value);
  return hipGetLastError();
}

template <int Bits, bool Full=true>
__global__ void __launch_bounds__(256) LowPanel(Matrix a, const uint16_t* x, float* y, int rows) {
  __shared__ linear::PanelStage stages[2];
  const int first = blockIdx.y * 128;
  linear::PanelBody<128, 0, true, Full>(stages, linear::PanelDense<LowPrefill<Bits>>{{a}}, nullptr,
                                        x + first * a.k, y + first * a.n, min(rows-first,128), a.n, a.k, a.n, false);
}

// Give each row to one lane for a single masked store per column. The
// XOR partners of lane zero and its partial sums match Sum's descending
// shifts. Read lane zero, not the other copies with reversed operands.
template <int Rows>
__device__ __forceinline__ float DecodeRow(const float (&sums)[Rows], unsigned lane) {
  float result = 0;
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float x = sums[r];
    const int bits = __float_as_int(x);
    x += __int_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x168, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x164, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x162, 15, 15, true));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x161, 15, 15, true));
    const int total = __builtin_amdgcn_readfirstlane(__float_as_int(x));
    if (lane == unsigned(r)) result = __int_as_float(total);
  }
  return result;
}

// Four columns halve the input traffic on the wide Q4 projection and
// packed batches. Keep two for 32 rows to bound the accumulator count.
template <int Bits, int Rows, bool Packed = false>
inline constexpr int kLowCols = Rows == 1 ? 1 :
    (Packed ? Rows <= 16 : Bits == 4 && (Rows >= 3 && Rows <= 6)) ? 4 : 2;

// Unpack each weight once per wave. Stage up to four rows at a time for
// wide batches. Finish one row before the next to bound live FMA chains.
template <int Bits, int Rows, bool Packed = false, bool Compact = false, bool Head = false>
__device__ __forceinline__ void LowDot(Matrix a, const float* x, float* y, unsigned row, int rows, int stride,
                                       bool round, unsigned first = 0) {
  constexpr int cols = kLowCols<Bits, Rows, Packed>, bytes = Packed ? 2 : 4;
  // A mixed grid shares its VGPR allocation with all other paths.
  // Use shorter slices there without changing any FMA dependency.
  constexpr int slice = Compact ? (Rows%2 ? 1 : 2) : Rows > 6 ? 4 : Rows >= 5 ? 2 : (cols == 4 && Rows % 2 == 0 ? 2 : Rows);
  static_assert(Rows > 0 && Rows <= 32 && slice > 0 && slice <= 4);
  constexpr bool stream = Bits != 5 || Rows > 1;
  const unsigned k = a.k, lane = threadIdx.x & 31;
  const auto xr = StreamRsrc(reinterpret_cast<const uint32_t*>(x), rows * k * bytes);
  float sums[cols][Rows] = {};
#pragma unroll 1
  for (unsigned j = lane * 16; j < k; j += 512) {
    float weight[cols][16], scale[cols];
#pragma unroll
    for (int c = 0; c < cols; ++c) {
      const Block<Bits, stream, Head> block(a, row + c, j);
      scale[c] = block.scale;
#pragma unroll
      for (int i = 0; i < 16; ++i) weight[c][i] = block.Value(i);
    }
#pragma unroll
    for (int base = 0; base < Rows; base += slice) {
      if constexpr (Packed && cols == 4) __builtin_amdgcn_sched_barrier(0);
      if (base >= rows) continue;
      // The descriptor zero-fills the last partial slice. PackDecode places
      // each half of a 512-value BF16 strip in a contiguous wave load.
      U32x4 input[slice][bytes];
#pragma unroll
      for (int r = 0; r < slice; ++r) {
#pragma unroll
        for (int h = 0; h < bytes; ++h) {
          const unsigned off = Packed ? (j & ~511u) + 8 * (lane + 32 * h) : j + 4 * h;
          input[r][h] = LoadB128<0>(xr, ((base + r) * k + off) * bytes, 0);
        }
      }
      // Issue the whole slice before the first FMA consumes it.
      if constexpr (slice > 2 || cols == 4) __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int r = 0; r < slice; ++r) {
        float parts[cols][4] = {};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float v = Packed ? format::Expand(input[r][i / 8][i / 2 % 4] >> (i % 2 * 16))
                                 : __builtin_bit_cast(mx8::Four, input[r][i / 4])[i % 4];
#pragma unroll
          for (int c = 0; c < cols; ++c) parts[c][i % 4] = fmaf(weight[c][i], v, parts[c][i % 4]);
        }
#pragma unroll
        for (int c = 0; c < cols; ++c) {
          if (base + r < Rows) {
            const auto& p = parts[c];
            auto& sum = sums[c][base + r];
            sum = fmaf((p[0] + p[1]) + (p[2] + p[3]), scale[c], sum);
          }
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < cols; ++c) {
    const float v = Rows == 1 ? linear::Sum(sums[c][0]) : DecodeRow(sums[c], lane);
    if (lane < unsigned(rows)) y[lane * stride + row - first + c] = round ? format::Expand(format::Bfloat(v)) : v;
  }
}

template <int Bits, int Rows, bool Round>
__global__ void __launch_bounds__(linear::kNemoThreads) LowDecode(Matrix a, const float* x, float* y) {
  const unsigned row = (blockIdx.x * linear::kWaves + threadIdx.x / 32) * kLowCols<Bits, Rows>;
  LowDot<Bits, Rows>(a, x, y, row, Rows, a.pitch ? a.pitch : a.n, Round);
}

template <int Bits, bool Round>
inline hipError_t ProjectLow(Matrix a, const float* x, float* y, int rows, bool prefill) {
  auto launch = [&]<int R>() {
    const int blocks = a.n / (linear::kWaves * kLowCols<Bits, R>);
    LowDecode<Bits, R, Round><<<blocks, linear::kNemoThreads>>>(a, x, y);
  };
  switch (prefill ? 0 : rows) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
      launch.template operator()<3>();
      break;
    case 4:
      launch.template operator()<4>();
      break;
    case 5:
      launch.template operator()<5>();
      break;
    case 6:
      launch.template operator()<6>();
      break;
    default:
      if (brief::DenseFits(rows, a.k)) return brief::LaunchDense<Round>(LowPrefill<Bits>{a}, x, y, rows, a.n, a.k);
      linear::DensePanelKernel<LowPrefill<Bits>, Round><<<dim3((a.n + 127) / 128, (rows + 127) / 128), 256>>>(
          LowPrefill<Bits>{a}, x, y, rows, a.n, a.k, a.n);
  }
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::g64
