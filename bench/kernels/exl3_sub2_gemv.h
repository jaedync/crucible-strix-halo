// Bench-only gfx1151 mul1 kernels. Full wave32 groups, O divisible by 64, I a positive multiple of 128.
// Both paths consume the original column-block-major ring and accumulate tiles in increasing order.
#pragma once

#include "exl3_sub2.h"
#include "../../engine/exl3/kernels/exl3_gemm.h"

namespace crucible::sub2 {

enum class Mode { Probe, Chunk, High, Table };
constexpr int kWaves = 4;
constexpr int kChunk = 8;
constexpr int kStreamOnce = 6;  // slc dlc for weights only. Activations have cross-wave reuse.

__device__ __forceinline__ void Finish(float lo, float hi, int lane, float* out) {
  lo += __shfl_xor(lo, 1);
  lo += __shfl_xor(lo, 2);
  hi += __shfl_xor(hi, 1);
  hi += __shfl_xor(hi, 2);
  if ((lane & 3) == 0) {
    out[lane / 4] = lo;
    out[lane / 4 + 8] = hi;
  }
}

// Single-tile reference: one wave per column block, with two overlapping raw reads per lane.
template <int K>
__global__ void __launch_bounds__(128) Sub2Probe(const uint32_t* __restrict__ tiles, const __half2* __restrict__ x,
                                                float* __restrict__ y, int rows, int inputs) {
  constexpr int T = TileDwords(K);
  const int b = blockIdx.x * kWaves + __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  if (b * 16 >= rows) return;
  const int count = inputs / 16, lane = threadIdx.x & 31, q = lane & 3;
  const LaneWindow<K> win(lane);
  const auto rs = StreamRsrc(tiles + size_t(b) * count * T, count * T * 4);
  auto load = [&](int d, int a) {
    return __builtin_amdgcn_raw_buffer_load_b32(rs, d * 4, a * T * 4, kStreamOnce);
  };
  const int d1 = (win.d0 + 1) % T;
  uint32_t u = load(win.d0, 0), v = load(d1, 0);
  float lo = 0, hi = 0;
  auto consume = [&](int a) {
    __half2 p[4];
    DecodeLane<K, kMulTrue16>(u, v, 0, win.shift, p);
    DualDot2(p, x[a * 8 + q], x[a * 8 + q + 4], lo, hi);
  };
  for (int a = 0; a < count - 1; ++a) {
    const auto next_u = load(win.d0, a + 1), next_v = load(d1, a + 1);
    consume(a);
    u = next_u;
    v = next_v;
  }
  consume(count - 1);
  Finish(lo, hi, lane, y + b * 16);
}

template <int K, Mode M>
__device__ __forceinline__ void Decode(uint32_t u, uint32_t v, int shift,
                                       const typename PairTable<K>::Entry* lut, __half2 p[4]) {
  if constexpr (M == Mode::Chunk) {
    DecodeLane<K, kMulTrue16>(u, v, 0, shift, p);
  } else {
    const uint32_t word = AlignBit(u, v, 32 - shift);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (M == Mode::Table) {
        const auto pair = PairTable<K>::Products(lut, word >> (16 - Offset<K>(2 * j + 1)));
        p[j] = Mul1Pair(pair.x, pair.y);
      } else {
        // VOPD has a left shift in its Y slot. Select the upper half in both multiplies.
        const auto even = Mul1ProductHigh(word << Offset<K>(2 * j));
        const auto odd = Mul1ProductHigh(word << Offset<K>(2 * j + 1));
        p[j] = Mul1Pair(even, odd);
      }
    }
  }
}

// Each wave reads 2, 3 or 4 complete 128-byte lines. The odd line stays in bounds at K=1.5.
template <int K>
struct Packet {
  using U32x2 = uint32_t __attribute__((ext_vector_type(2)));
  static constexpr int words = kChunk * TileDwords(K);
  U32x4 quad;
  U32x2 pair;
  uint32_t tail;
  U32x2 activation;

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t rs, const __half2* x, int lane, int chunk) {
    const int offset = chunk * words * 4;
    if constexpr (K == 2) quad = LoadB128<kStreamOnce>(rs, lane * 16, offset);
    else pair = __builtin_amdgcn_raw_buffer_load_b64(rs, lane * 8, offset, kStreamOnce);
    if constexpr (K == 15) tail = __builtin_amdgcn_raw_buffer_load_b32(rs, lane * 4 + 256, offset, kStreamOnce);
    activation = reinterpret_cast<const U32x2*>(x)[chunk * 32 + lane];
  }

  __device__ __forceinline__ void Store(uint32_t* wt, uint32_t* xs, int lane) const {
    if constexpr (K == 2) reinterpret_cast<U32x4*>(wt)[lane] = quad;
    else reinterpret_cast<U32x2*>(wt)[lane] = pair;
    if constexpr (K == 15) wt[64 + lane] = tail;
    reinterpret_cast<U32x2*>(xs)[lane] = activation;
    GemmWaveSync();
  }
};

template <int K, Mode M>
__global__ void __launch_bounds__(128) Sub2Chunk(const uint32_t* __restrict__ tiles, const __half2* __restrict__ x,
                                                float* __restrict__ y, int inputs) {
  constexpr int T = TileDwords(K), W = kChunk * T, X = kChunk * 8;
  alignas(16) __shared__ uint32_t buf[kWaves][W + X];
  using Lut = PairTable<K>;
  __shared__ typename Lut::Entry lut[M == Mode::Table ? Lut::size : 1];
  if constexpr (M == Mode::Table) {
    for (unsigned i = threadIdx.x; i < Lut::size; i += kWaves * 32) lut[i] = Lut::Make(i);
    GemmGroupSync();
  }
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int b = blockIdx.x * kWaves + wave, chunks = inputs / (16 * kChunk);
  const auto rs = StreamRsrc(tiles + size_t(b) * chunks * W, chunks * W * 4);
  const LaneWindow<K> win(lane);
  uint32_t* wt = buf[wave];
  uint32_t* xs = wt + W;
  Packet<K> packet;
  packet.Load(rs, x, lane, 0);
  float lo = 0, hi = 0;
  for (int c = 0; c < chunks; ++c) {
    packet.Store(wt, xs, lane);
    if (c + 1 < chunks) packet.Load(rs, x, lane, c + 1);
#pragma unroll
    for (int f = 0; f < kChunk; ++f) {
      const uint32_t* src = wt + f * T;
      __half2 p[4];
      Decode<K, M>(src[win.d0], src[(win.d0 + 1) % T], win.shift, lut, p);
      const auto a = __builtin_bit_cast(__half2, xs[f * 8 + (lane & 3)]);
      const auto d = __builtin_bit_cast(__half2, xs[f * 8 + (lane & 3) + 4]);
      if constexpr (M == Mode::High) {
        // Put the common activation in different source slots to avoid a VOPD bank conflict.
        lo = Dot2(p[0], a, lo);
        hi = Dot2(a, p[2], hi);
        lo = Dot2(p[1], d, lo);
        hi = Dot2(d, p[3], hi);
      } else {
        DualDot2(p, a, d, lo, hi);
      }
    }
    GemmWaveSync();
  }
  Finish(lo, hi, lane, y + b * 16);
}

}  // namespace crucible::sub2
