// Bench-only gfx1151 mul1 kernels. Full wave32 groups, O divisible by 64, I a positive multiple of 128.
// Only Stripe changes the column-block-major layout. It requires O divisible by 512.
// All paths preserve the original tile order within each accumulation chain.
#pragma once

#include "exl3_sub2.h"
#include "../../engine/exl3/kernels/exl3_gemm.h"

namespace crucible::sub2 {

enum class Mode { Probe, Chunk, High, Table, Paired, Dual, Scheduled, Stripe };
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

// Issue all eight independent high products before the dependent multiply-adds.
// This uses the order from TileMulPairsSched (prefill_moe_tile.h), but keeps the
// constants in SGPRs instead of appending literals to the unrolled instructions.
__device__ __forceinline__ void ScheduledPairs(const uint32_t s[8], __half2 P[4]) {
  uint32_t t0, t1, t2, t3, t4, t5, t6, t7, o[4];
  asm("v_pk_mul_lo_u16 %[t0], %[s0], %[m] op_sel_hi:[1,1]\n\t"
      "v_pk_mul_lo_u16 %[t1], %[s1], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t2], %[s2], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t3], %[s3], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t4], %[s4], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t5], %[s5], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t6], %[s6], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t7], %[s7], %[m] op_sel_hi:[0,1]\n\t"
      "v_mad_u32_u16 %[t0], %[s0].h, %[mlo], %[t0]\n\t"
      "v_mad_u32_u16 %[t2], %[s2].l, %[mlo], %[t2]\n\t"
      "v_mad_u32_u16 %[t4], %[s4].l, %[mlo], %[t4]\n\t"
      "v_mad_u32_u16 %[t6], %[s6].l, %[mlo], %[t6]\n\t"
      "v_mad_u32_u16 %[t1], %[s1].l, %[mlo], %[t1]\n\t"
      "v_sad_u8 %[t0], %[t0], 0, %[base]\n\t"
      "v_mad_u32_u16 %[t3], %[s3].l, %[mlo], %[t3]\n\t"
      "v_sad_u8 %[t2], %[t2], 0, %[base]\n\t"
      "v_mad_u32_u16 %[t5], %[s5].l, %[mlo], %[t5]\n\t"
      "v_sad_u8 %[t4], %[t4], 0, %[base]\n\t"
      "v_mad_u32_u16 %[t7], %[s7].l, %[mlo], %[t7]\n\t"
      "v_sad_u8 %[t6], %[t6], 0, %[base]\n\t"
      "v_sad_hi_u8 %[t1], %[t1], 0, %[t0]\n\t"
      "v_sad_hi_u8 %[t3], %[t3], 0, %[t2]\n\t"
      "v_sad_hi_u8 %[t5], %[t5], 0, %[t4]\n\t"
      "v_sad_hi_u8 %[t7], %[t7], 0, %[t6]\n\t"
      "v_pk_fma_f16 %[o0], %[t1], %[inv], %[bias]\n\t"
      "v_pk_fma_f16 %[o1], %[t3], %[inv], %[bias]\n\t"
      "v_pk_fma_f16 %[o2], %[t5], %[inv], %[bias]\n\t"
      "v_pk_fma_f16 %[o3], %[t7], %[inv], %[bias]"
      : [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3), [t4] "=&v"(t4), [t5] "=&v"(t5),
        [t6] "=&v"(t6), [t7] "=&v"(t7), [o0] "=v"(o[0]), [o1] "=v"(o[1]), [o2] "=v"(o[2]), [o3] "=v"(o[3])
      : [s0] "v"(s[0]), [s1] "v"(s[1]), [s2] "v"(s[2]), [s3] "v"(s[3]), [s4] "v"(s[4]), [s5] "v"(s[5]),
        [s6] "v"(s[6]), [s7] "v"(s[7]), [m] "s"(kMul1 & 0xffff0000u), [inv] "s"(0x1eee1eeeu),
        [mlo] "s"(kMul1 & 65535u), [base] "s"(0x64006400u), [bias] "s"(0xc931c931u));
#pragma unroll
  for (int i = 0; i < 4; ++i) P[i] = __builtin_bit_cast(__half2, o[i]);
}

template <int K, Mode M>
__device__ __forceinline__ void OriginalTile(const uint32_t* src, const uint32_t* xs, int lane,
                                             const typename PairTable<K>::Entry* lut, float& lo, float& hi) {
  const LaneWindow<K> win(lane);
  constexpr int T = TileDwords(K);
  __half2 p[4];
  if constexpr (M == Mode::Scheduled || M == Mode::Stripe) {
    const uint32_t bits = AlignBit(src[win.d0], src[(win.d0 + 1) % T], 32 - win.shift);
    uint32_t states[8];
    states[0] = bits;
#pragma unroll
    for (int j = 1; j < 8; ++j) states[j] = bits >> (16 - Offset<K>(j));
    ScheduledPairs(states, p);
  } else {
    Decode<K, M>(src[win.d0], src[(win.d0 + 1) % T], win.shift, lut, p);
  }
  const auto a = __builtin_bit_cast(__half2, xs[lane & 3]);
  const auto d = __builtin_bit_cast(__half2, xs[(lane & 3) + 4]);
  if constexpr (M == Mode::High || M == Mode::Scheduled || M == Mode::Stripe) {
    // Put the common activation in different source slots to avoid a VOPD bank conflict.
    lo = Dot2(p[0], a, lo);
    hi = Dot2(a, p[2], hi);
    lo = Dot2(p[1], d, lo);
    hi = Dot2(d, p[3], hi);
  } else {
    DualDot2(p, a, d, lo, hi);
  }
}

// Both arms use exactly the same 32-bit modular product. Use scalar registers for
// the long literals to reduce instruction fetch in the eight-tile loop.
template <bool High>
__device__ __forceinline__ uint32_t ScalarProduct(uint32_t word) {
  uint32_t h, p;
  if constexpr (High) {
    asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(h) : "v"(word), "s"(kMul1 & 0xffff0000u));
    asm("v_mad_u32_u16 %0, %1.h, %2, %3" : "=v"(p) : "v"(word), "s"(kMul1 & 65535u), "v"(h));
  } else {
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(h) : "v"(word), "s"(kMul1 & 0xffff0000u));
    asm("v_mad_u32_u16 %0, %1.l, %2, %3" : "=v"(p) : "v"(word), "s"(kMul1 & 65535u), "v"(h));
  }
  return p;
}

__device__ __forceinline__ uint32_t ByteSums(uint32_t a, uint32_t b) {
  uint32_t s;
  asm("v_sad_u8 %0, %1, 0, %2" : "=v"(s) : "v"(a), "s"(0x64006400u));
  return __builtin_amdgcn_sad_hi_u8(b, 0u, s);
}

__device__ __forceinline__ uint32_t Normalize(uint32_t packed) {
  uint32_t h;
  asm("v_pk_fma_f16 %0, %1, %2, %3" : "=v"(h) : "v"(packed), "s"(0x1eee1eeeu), "s"(0xc931c931u));
  return h;
}

// Each pair issues two independent dot2 operations. The destinations have opposite
// parity and each source slot reads different VGPR banks. The compiler may need
// copies to reach these registers, so keep the unconstrained control as well.
__device__ __forceinline__ void Dual(uint32_t a, uint32_t b, uint32_t x, uint32_t y, float& lo, float& hi) {
  register float u asm("v40") = lo, v asm("v41") = hi;
  register uint32_t w0 asm("v44") = Normalize(a), w1 asm("v45") = Normalize(b);
  register uint32_t xa asm("v46") = x, xb asm("v47") = y;
  asm("v_dual_dot2acc_f32_f16 %0, %2, %4 :: v_dual_dot2acc_f32_f16 %1, %3, %5"
      : "+v"(u), "+v"(v) : "v"(w0), "v"(w1), "v"(xa), "v"(xb));
  lo = u;
  hi = v;
}

template <int K, Mode M>
__device__ __forceinline__ void PairedTile(const uint32_t* src, const uint32_t* xs, int lane,
                                           float& lo, float& hi) {
  using Window = PairedWindow<K>;
  uint32_t upper[4], lower[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const auto word = Window::Word(src, lane, j);
    upper[j] = ScalarProduct<true>(word);
    lower[j] = ScalarProduct<false>(word);
  }
  uint32_t p[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if constexpr (K == 15) {
      const auto even = __builtin_amdgcn_ds_bpermute(4 * Window::Peer(lane, j), lower[(j + 2) & 3]);
      p[j] = ByteSums(even, upper[j]);
    } else {
      const auto* values = j < 2 ? upper : lower;
      const int i = 2 * (j & 1);
      p[j] = ByteSums(values[i], values[i + 1]);
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const auto a = xs[4 * h + Window::First(lane)], b = xs[4 * h + Window::Second(lane)];
    if constexpr (M == Mode::Dual) {
      Dual(p[h], p[h + 2], a, b, lo, hi);
    } else {
      lo = Dot2(__builtin_bit_cast(__half2, Normalize(p[h])), __builtin_bit_cast(__half2, a), lo);
      hi = Dot2(__builtin_bit_cast(__half2, b), __builtin_bit_cast(__half2, Normalize(p[h + 2])), hi);
    }
  }
}

// Preserve the reference tree (q0 + q1) + (q2 + q3), including the order of each add.
template <int K>
__device__ __forceinline__ void PairedFinish(float a, float b, int lane, float* dst) {
  if constexpr (K == 1) {
    a += __shfl_xor(a, 1);
    b += __shfl_xor(b, 1);
    a += b;
  } else {
    a += b;
    a += __shfl_xor(a, 1);
  }
  if (!(lane & 1)) dst[(lane >> 2) + ((lane & 2) << 2)] = a;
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

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t rs, const __half2* x, int lane, int chunk, int stride) {
    const int offset = chunk * stride * words * 4;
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
  constexpr int stride = M == Mode::Stripe ? kStripe : 1;
  const size_t first = M == Mode::Stripe ? StripeBase(b, chunks) : size_t(b) * chunks;
  const auto rs = StreamRsrc(tiles + first * W, ((chunks - 1) * stride + 1) * W * 4);
  uint32_t* wt = buf[wave];
  uint32_t* xs = wt + W;
  Packet<K> packet;
  packet.Load(rs, x, lane, 0, stride);
  float lo = 0, hi = 0;
  for (int c = 0; c < chunks; ++c) {
    packet.Store(wt, xs, lane);
    if (c + 1 < chunks) packet.Load(rs, x, lane, c + 1, stride);
#pragma unroll
    for (int f = 0; f < kChunk; ++f) {
      const uint32_t* src = wt + f * T;
      if constexpr (M == Mode::Paired || M == Mode::Dual) {
        PairedTile<K, M>(src, xs + f * 8, lane, lo, hi);
      } else {
        OriginalTile<K, M>(src, xs + f * 8, lane, lut, lo, hi);
      }
    }
    GemmWaveSync();
  }
  if constexpr ((M == Mode::Paired || M == Mode::Dual) && K != 15) PairedFinish<K>(lo, hi, lane, y + b * 16);
  else Finish(lo, hi, lane, y + b * 16);
}

}  // namespace crucible::sub2
