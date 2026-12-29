// HcW2Kernel: the decode HC read of HcWmmaKernel (hc_wmma.h) with a new grid
// and the same arithmetic.
//
// - GT fn column tiles per dots block (HcWmmaKernel: 7). kHcWTiles / GT
//   column groups, so KS * kStreams * kHcWTiles / GT dots blocks (GT 3: 112,
//   GT 1: 336) for the same 336 dots waves. Each wave still owns one column
//   tile of one stream and K chunk and runs the same 40-step WMMA chain.
// - The mid phase runs in the last dots block of each column group, for the
//   columns of that group only. Every group sums the squares of its own
//   (stream, K chunk) slice into its own pss slot with the same code, so
//   every group gets the same bits of 1 / rms. The last group to finish
//   publishes `epoch`; the mix blocks wait for it as before.
// - FB 1: fn and up are the fragment-order copies (HcFragFnKernel and
//   HcFragUpKernel in prefill_hc.h, as bulk prefill makes them). A B
//   fragment load is then one 512-byte run instead of 16 row-strided 32-byte
//   pieces. FB 2: fn is the compact fragment order (HcFnCompactOrder): the
//   last row tile holds only its M - 16 * (M / 16) live rows, so fn keeps
//   M x kWide halves (the padded copy reads 12 zero rows per step of the
//   inject tail tile, +245 KB per site). up is the FB 1 copy (no tail). The
//   int8 blocks (Q8) are in fragment order already.
//
// KS, the K chunk sums, the WMMA chains, the high/low split and the epilogue
// do not change, and a WMMA output element depends only on its own A row and
// B column. So x and post are bitwise equal to HcWmmaKernel<KS, PF, Q8> for
// every R (bench/hc8.hip checks it).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <utility>

#include "hc_frag.h"
#include "hc_wmma.h"

namespace crucible {

template <int GT>
constexpr int HcW2Groups() {
  static_assert(GT > 0 && GT <= kHcWTiles);
  return (kHcWTiles + GT - 1) / GT;
}

template <int KS, int GT>
constexpr int HcW2DotsBlocks() { return KS * kStreams * HcW2Groups<GT>(); }

// pss floats: one [KS][kStreams][16] slot per column group.
template <int KS, int GT>
constexpr size_t HcW2PssFloats() { return (size_t)HcW2Groups<GT>() * KS * kStreams * kHcWRows; }

// count: one counter per column group, then the finished-groups counter.
template <int GT>
constexpr int HcW2Counters() { return HcW2Groups<GT>() + 1; }

#if !defined(MODULAR_BUILD) || defined(MODULAR_HC_TU)
// HcWDots with GT tiles per block, the pss slot of the block's group and
// the fragment-order read (FB). The staging, the square sums and the WMMA
// loop are the same text.
template <int KS, int PF, bool Q8, int GT, int FB>
__device__ __forceinline__ void HcW2Dots(int db, const __half* __restrict__ fn, int M,
                                         const float* __restrict__ H, int R, const HcWScratch& sc,
                                         unsigned char* smem, const uint8_t* __restrict__ fq) {
  constexpr int KC = kHidden / KS, STEPS = KC / 16, LD = HcWStride<KS>(), V = KC / 4;
  constexpr int NGR = HcW2Groups<GT>();
  static_assert(kHcWRows == 16 && STEPS % PF == 0 && kHcWRows * V % 256 == 0 && V % 16 == 0 && GT <= 8);
  _Float16* ahi = reinterpret_cast<_Float16*>(smem);
  _Float16* alo = ahi + R * LD;
  const int t = threadIdx.x, lane = t & 31, wave = t >> 5, row = lane & 15;
  const int ntg = db % NGR, s = (db / NGR) % kStreams, kc = db / (NGR * kStreams);
  const int nt = ntg * GT + wave;
  const bool work = wave < GT && nt * 16 < M;
  // Row-major: columns past M read column M - 1. Fragment order: the copy
  // has zero rows up to the tile edge. Neither is ever stored past M.
  const int m = min(nt * 16 + row, M - 1);
  // FB: tile nt, stream s, K tiles from kc * STEPS; one step is TR x 16
  // halves (TR = 16, or the live rows of the compact tail tile), a lane
  // reads row min(lane & 15, TR - 1) of it.
  const int TR = FB == 2 ? min(16, M - nt * 16) : 16;
  const int BS = FB ? TR : 1;
  const auto* bp =
      FB ? reinterpret_cast<const prefill::H16*>(
               fn + (size_t)nt * 16 * kWide +
               (((size_t)s * (kHidden / 16) + kc * STEPS) * TR + min(row, TR - 1)) * 16)
         : reinterpret_cast<const prefill::H16*>(fn + (size_t)m * kWide + s * kHidden + kc * KC);
  constexpr int G = kHc8FnGroup, NG = Q8 ? KC / G : 1;
  static_assert(!Q8 || (KC % G == 0 && G % 16 == 0));
  const int j0 = (s * kHidden + kc * KC) / 16;
  const uint4* qp = reinterpret_cast<const uint4*>(fq) + ((size_t)nt * (kWide / 16) + j0) * 16 + row;
  using Ring = std::conditional_t<Q8, uint4, prefill::H16>;
  Ring ring[PF];
  _Float16 sv[NG];
  if (work) {
    if constexpr (Q8) {
      const _Float16* sp = reinterpret_cast<const _Float16*>(fq + Hc8ScaleOffset(M, kWide)) +
                           (size_t)(nt * 16 + row) * (kWide / G) + j0 * 16 / G;
#pragma unroll
      for (int f = 0; f < PF; ++f) ring[f] = qp[f * 16];
#pragma unroll
      for (int g = 0; g < NG; ++g) sv[g] = sp[g];
    } else {
#pragma unroll
      for (int f = 0; f < PF; ++f) ring[f] = bp[f * BS];
    }
  }
  // Stage H into ahi/alo and compute square sums in one global read per row slice.
  // For R == 1, spread the V=160 float4 loads across 160 threads (5 waves) for full
  // MLP and stage raw float4 values in 2,560 B static LDS, then reduce in HcWDots's
  // exact (l + 16 * j) FMA order. For R >= 2, (r = t >> 4, l = t & 15) uses >= 32 threads
  // and keeps the exact reduction order in registers with zero extra barrier.
  const float* hs = H + s * kHidden + kc * KC;
  if (R == 1) {
    static_assert(V <= 256, "R == 1 single-pass loader maps one thread per float4");
    __shared__ float4 raw4[V];
    if (t < V) {
      const float4 v = *reinterpret_cast<const float4*>(hs + t * 4);
      const float f[4] = {v.x, v.y, v.z, v.w};
      typedef _Float16 H4 __attribute__((ext_vector_type(4)));
      H4 h4, l4;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        h4[e] = (_Float16)f[e];
        l4[e] = (_Float16)((f[e] - (float)h4[e]) * prefill::kResidualScale);
      }
      *reinterpret_cast<H4*>(ahi + t * 4) = h4;
      *reinterpret_cast<H4*>(alo + t * 4) = l4;
      raw4[t] = v;
    }
    __syncthreads();
    float sq = 0.f;
    if (t < 16) {
#pragma unroll
      for (int j = 0; j < V / 16; ++j) {
        const float4 r4 = raw4[t + 16 * j];
        sq += r4.x * r4.x;
        sq += r4.y * r4.y;
        sq += r4.z * r4.z;
        sq += r4.w * r4.w;
      }
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) sq += __shfl_xor(sq, o);
    if (t == 0) sc.pss[(ntg * KS + kc) * kStreams * kHcWRows + s * kHcWRows] = sq;
  } else {
    const int r = t >> 4, l = t & 15;
#if defined(__clang_major__) && __clang_major__ >= 24
    // Stage H in 2 batches of V/32 float4s (20 VGPRs instead of 40) with a
    // sched_barrier per step so clang 24 does not interleave all 10 fp16
    // conversions while ring[PF] (160 VGPRs) is live, keeping HcW2Kernel
    // <= 192 VGPRs (8 waves/SIMD vs 6 waves/SIMD at 240 VGPRs; bit-exact sq order).
    float sq = 0.f;
    if (r < R) {
      typedef _Float16 H4 __attribute__((ext_vector_type(4)));
      constexpr int kChunk = 2;
      static_assert((V / 16) % kChunk == 0);
#pragma unroll
      for (int b0 = 0; b0 < V / 16; b0 += kChunk) {
        float4 v[kChunk];
#pragma unroll
        for (int j = 0; j < kChunk; ++j)
          v[j] = *reinterpret_cast<const float4*>(hs + (size_t)r * kWide + (l + 16 * (b0 + j)) * 4);
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
          const int k4 = l + 16 * (b0 + j);
          const float f[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
          H4 h4, l4;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            h4[e] = (_Float16)f[e];
            l4[e] = (_Float16)((f[e] - (float)h4[e]) * prefill::kResidualScale);
            sq += f[e] * f[e];
          }
          *reinterpret_cast<H4*>(ahi + r * LD + k4 * 4) = h4;
          *reinterpret_cast<H4*>(alo + r * LD + k4 * 4) = l4;
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
#else
    float4 v[V / 16];
    if (r < R) {
#pragma unroll
      for (int j = 0; j < V / 16; ++j)
        v[j] = *reinterpret_cast<const float4*>(hs + (size_t)r * kWide + (l + 16 * j) * 4);
    }
    float sq = 0.f;
    if (r < R) {
      typedef _Float16 H4 __attribute__((ext_vector_type(4)));
#pragma unroll
      for (int j = 0; j < V / 16; ++j) {
        const int k4 = l + 16 * j;
        const float f[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
        H4 h4, l4;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          h4[e] = (_Float16)f[e];
          l4[e] = (_Float16)((f[e] - (float)h4[e]) * prefill::kResidualScale);
          sq += f[e] * f[e];
        }
        *reinterpret_cast<H4*>(ahi + r * LD + k4 * 4) = h4;
        *reinterpret_cast<H4*>(alo + r * LD + k4 * 4) = l4;
      }
    }
#endif
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) sq += __shfl_xor(sq, o);
    if (l == 0 && r < R) sc.pss[((ntg * KS + kc) * kStreams + s) * kHcWRows + r] = sq;
  }
  __syncthreads();
  if (!work) return;
  const int NT = (R + 7) >> 3, i7 = row & 7;
  const _Float16* ar = (row < 8 ? ahi : alo) + i7 * LD;
  const bool live0 = i7 < R, live1 = 8 + i7 < R;
  prefill::F8 acc[2] = {};
  if constexpr (Q8) {
#pragma unroll
    for (int st0 = 0; st0 < STEPS; st0 += PF) {
#pragma unroll
      for (int f = 0; f < PF; ++f) {
        const int st = st0 + f;
        const prefill::H16 b = Hc8Dequant(ring[f], sv[st * 16 / G]);
        prefill::H16 a0 = {};
        if (live0) a0 = *reinterpret_cast<const prefill::H16*>(ar + st * 16);
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0]);
        if (NT > 1) {
          prefill::H16 a1 = {};
          if (live1) a1 = *reinterpret_cast<const prefill::H16*>(ar + 8 * LD + st * 16);
          acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1]);
        }
        if (st + PF < STEPS) ring[f] = qp[(st + PF) * 16];
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  } else
  for (int st0 = 0; st0 < STEPS; st0 += PF) {
#pragma unroll
    for (int f = 0; f < PF; ++f) {
      const int st = st0 + f;
      prefill::H16 a0 = {};
      if (live0) a0 = *reinterpret_cast<const prefill::H16*>(ar + st * 16);
      acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, ring[f], acc[0]);
      if (NT > 1) {
        prefill::H16 a1 = {};
        if (live1) a1 = *reinterpret_cast<const prefill::H16*>(ar + 8 * LD + st * 16);
        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, ring[f], acc[1]);
      }
      ring[f] = bp[min(st + PF, STEPS - 1) * BS];
      __builtin_amdgcn_sched_barrier(0);
    }
  }
  float* out = sc.part + ((size_t)(kc * kStreams + s) * kHcWRows) * kHcWPad + nt * 16 + row;
#pragma unroll
  for (int t2 = 0; t2 < 2; ++t2) {
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const int r = 8 * t2 + prefill::FragmentRow(z);
      if (r < R) out[(size_t)r * kHcWPad] = acc[t2][z] + acc[t2][z + 4] * (1.f / prefill::kResidualScale);
    }
  }
}

// HcWMid for the columns [g * GT * 16, min(M, (g + 1) * GT * 16)) of group g,
// with 1 / rms from the group's own pss slot. Group 0 writes sc.inv for the
// mix (every group computes the same bits).
template <int KS, int GT>
__device__ __forceinline__ void HcW2Mid(int g, int M, int R, float* __restrict__ post, const HcWScratch& sc) {
  __shared__ float inv[kHcWRows][kStreams];
  const int t = threadIdx.x;
  const float* pss = sc.pss + (size_t)g * KS * kStreams * kHcWRows;
  if (t < R * kStreams) {
    const int r = t / kStreams, s = t % kStreams;
    float a = 0.f;
#pragma unroll
    for (int kc = 0; kc < KS; ++kc) a += pss[(kc * kStreams + s) * kHcWRows + r];
    inv[r][s] = rsqrtf(a / kHidden + kEps);
    if (g == 0) sc.inv[r * kStreams + s] = inv[r][s];
  }
  __syncthreads();
  const int m0 = g * GT * 16, MG = min(M, m0 + GT * 16) - m0;
  if (MG <= 0) return;
  constexpr int B = 4;
  for (int i0 = t; i0 < R * MG; i0 += B * blockDim.x) {
    float d[B][kStreams][KS];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const int i = i0 + b * blockDim.x;
      if (i >= R * MG) continue;
      const int r = i / MG, m = m0 + i - r * MG;
#pragma unroll
      for (int s = 0; s < kStreams; ++s)
#pragma unroll
        for (int kc = 0; kc < KS; ++kc)
          d[b][s][kc] = sc.part[((size_t)(kc * kStreams + s) * kHcWRows + r) * kHcWPad + m];
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const int i = i0 + b * blockDim.x;
      if (i >= R * MG) continue;
      const int r = i / MG, m = m0 + i - r * MG;
      float a = 0.f;
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        float sum = 0.f;
#pragma unroll
        for (int kc = 0; kc < KS; ++kc) sum += d[b][s][kc];
        a += inv[r][s] * sum;
      }
      if (m < kRank) {
        const float v = Silu(a * .25f);
        const __half h = __float2half(v);
        sc.thi[r * kRank + m] = h;
        if (!sc.hi_only) sc.tlo[r * kRank + m] = __float2half((v - __half2float(h)) * prefill::kResidualScale);
      } else if (post) {
        post[r * kStreams + m - kRank] = 2.f * Sigmoid(a * .25f);
      }
    }
  }
}

// HcWMix with the fragment-order up (FB) and MT column tiles of 16 hidden
// columns per block (HcWMix: 1). Each tile keeps its own WMMA chains and
// epilogue; the block loads the weights of all MT tiles before the wait and
// stages t once. Int8 keeps the codes in registers and rebuilds W' per tile.
template <bool Q8, int FB, int MT>
__device__ __forceinline__ void HcW2Mix(int b, const __half* __restrict__ up, const float* __restrict__ w1,
                                        const float* __restrict__ H, int R, float* __restrict__ x,
                                        const HcWScratch& sc, unsigned epoch, unsigned char* smem,
                                        const uint8_t* __restrict__ uq) {
  constexpr int STEPS = kHcWMixSteps, KT = kRank / 16;
  auto* ts = reinterpret_cast<prefill::H16*>(smem);
  float* g = reinterpret_cast<float*>(ts + 2 * R * KT);
  const int t = threadIdx.x, lane = t & 31, wave = t >> 5, row = lane & 15;
  const int s = wave & 3, kh = wave >> 2;
  constexpr int BS = FB ? 16 : 1;  // up has no tail tile
  constexpr int G = kHc8UpGroup, NG = STEPS * 16 / G;
  static_assert(STEPS * 16 % G == 0 && G % 16 == 0);
  prefill::H16 w[Q8 ? 1 : MT][STEPS];
  uint4 q[Q8 ? MT : 1][STEPS];
  _Float16 sv[MT][NG];
#pragma unroll
  for (int u = 0; u < MT; ++u) {
    const int d0 = (b * MT + u) * 16;
    if constexpr (Q8) {
      const size_t urow = (size_t)s * kHidden + d0;
      const uint4* qp = reinterpret_cast<const uint4*>(uq) + ((urow / 16) * (kRank / 16) + kh * STEPS) * 16 + row;
      const _Float16* sp = reinterpret_cast<const _Float16*>(uq + Hc8ScaleOffset(kWide, kRank)) +
                           (urow + row) * (kRank / G) + kh * NG;
#pragma unroll
      for (int st = 0; st < STEPS; ++st) q[u][st] = qp[st * 16];
#pragma unroll
      for (int gg = 0; gg < NG; ++gg) sv[u][gg] = sp[gg];
    } else {
      const auto* bp =
          FB ? reinterpret_cast<const prefill::H16*>(
                   up + ((((size_t)s * kHidden + d0) / 16 * (kRank / 16) + kh * STEPS) * 256 + row * 16))
             : reinterpret_cast<const prefill::H16*>(up + ((size_t)s * kHidden + d0 + row) * kRank) + kh * STEPS;
#pragma unroll
      for (int st = 0; st < STEPS; ++st) w[u][st] = bp[st * BS];
    }
  }
  // Int8 with MT 1 rebuilds W' before the wait, as HcWMix does.
  prefill::H16 w8[Q8 && MT == 1 ? STEPS : 1];
  if constexpr (Q8 && MT == 1) {
#pragma unroll
    for (int st = 0; st < STEPS; ++st) w8[st] = Hc8Dequant(q[0][st], sv[0][st * 16 / G]);
  }
  const int er = t >> 4, ec = t & 15;
  float hv[MT][kStreams], wv[MT][kStreams];
#pragma unroll
  for (int u = 0; u < MT; ++u) {
    const int d = (b * MT + u) * 16 + ec;
#pragma unroll
    for (int st = 0; st < kStreams; ++st) {
      wv[u][st] = w1[st * kHidden + d];
      hv[u][st] = er < R ? H[((size_t)er * kStreams + st) * kHidden + d] : 0.f;
    }
  }
  if (t == 0)
    while (__hip_atomic_load(sc.flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != epoch)
      __builtin_amdgcn_s_sleep(1);
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  float iv[kStreams];
#pragma unroll
  for (int st = 0; st < kStreams; ++st) iv[st] = er < R ? sc.inv[er * kStreams + st] : 0.f;
  static_assert(kHcWRows * KT <= 512);
  if (sc.hi_only) {
    // Stage thi only (no sc.tlo traffic): at most 16 * 20 = 320 fragments (at most 2 per thread).
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = t + 256 * j;
      if (i >= R * KT) break;
      ts[i] = *reinterpret_cast<const prefill::H16*>(sc.thi + i * 16);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int i = t + 256 * j;
      if (i >= 2 * R * KT) break;
      const int hl = i / (R * KT), rem = i - hl * R * KT;
      ts[i] = *reinterpret_cast<const prefill::H16*>((hl ? sc.tlo : sc.thi) + rem * 16);
    }
  }
  __syncthreads();
  const int NT = (R + 7) >> 3, i7 = row & 7;
  const prefill::H16* ar_hi = ts + row * KT + kh * STEPS;
  const prefill::H16* ar = ts + ((row < 8 ? 0 : R) + i7) * KT + kh * STEPS;
  const bool live_hi = row < R, live0 = i7 < R, live1 = 8 + i7 < R;
#pragma unroll
  for (int u = 0; u < MT; ++u) {
    if (sc.hi_only) {
      // Pack thi rows 0..15 directly into one 16x16 WMMA A-matrix (halves WMMAs for R = 9..16).
      prefill::F8 acc = {};
#pragma unroll
      for (int st = 0; st < STEPS; ++st) {
        prefill::H16 bw;
        if constexpr (!Q8) bw = w[u][st];
        else if constexpr (MT == 1) bw = w8[st];
        else bw = Hc8Dequant(q[u][st], sv[u][st * 16 / G]);
        prefill::H16 a0 = {};
        if (live_hi) a0 = ar_hi[st];
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bw, acc);
        __builtin_amdgcn_sched_barrier(0);
      }
      if (u > 0) __syncthreads();  // the epilogue of tile u - 1 has read g
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int r = prefill::FragmentRow(z);
        if (r < R) g[((kh * kStreams + s) * R + r) * 17 + row] = acc[z];
      }
    } else {
      prefill::F8 acc[2] = {};
#pragma unroll
      for (int st = 0; st < STEPS; ++st) {
        prefill::H16 bw;
        if constexpr (!Q8) bw = w[u][st];
        else if constexpr (MT == 1) bw = w8[st];
        else bw = Hc8Dequant(q[u][st], sv[u][st * 16 / G]);
        prefill::H16 a0 = {};
        if (live0) a0 = ar[st];
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bw, acc[0]);
        if (NT > 1) {
          prefill::H16 a1 = {};
          if (live1) a1 = ar[8 * KT + st];
          acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bw, acc[1]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
      if (u > 0) __syncthreads();  // the epilogue of tile u - 1 has read g
#pragma unroll
      for (int t2 = 0; t2 < 2; ++t2) {
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          const int r = 8 * t2 + prefill::FragmentRow(z);
          if (r < R)
            g[((kh * kStreams + s) * R + r) * 17 + row] = acc[t2][z] + acc[t2][z + 4] * (1.f / prefill::kResidualScale);
        }
      }
    }
    __syncthreads();
    if (er < R) {
      float v[kStreams];
#pragma unroll
      for (int st = 0; st < kStreams; ++st) {
        const float gs = g[(st * R + er) * 17 + ec] + g[((kStreams + st) * R + er) * 17 + ec];
        v[st] = Sigmoid(gs) * hv[u][st] * iv[st] * wv[u][st];
      }
      x[(size_t)er * kHidden + (b * MT + u) * 16 + ec] = RoundH(((v[0] + v[1]) + (v[2] + v[3])) * .25f);
    }
  }
}

// Launch with HcW2DotsBlocks<KS, GT>() + kHcWMixBlocks / MT blocks of 256 threads
// and HcWLds<KS>(R) bytes of dynamic LDS. sc.pss holds HcW2PssFloats<KS, GT>()
// floats and sc.count HcW2Counters<GT>() zeroed counters. FB: fn and up are
// the fragment-order copies (fn with its rows padded to kHcWPad).
template <int KS, int PF, bool Q8, int GT, int FB, int MT = 1>
__global__ void __launch_bounds__(256) HcW2Kernel(const __half* __restrict__ fn, int M,
                                                  const __half* __restrict__ up,
                                                  const float* __restrict__ w1,
                                                  const float* __restrict__ H, int R,
                                                  float* __restrict__ x, float* __restrict__ post,
                                                  HcWScratch sc, unsigned epoch, int first = 0,
                                                  HcW8 q8 = {}) {
  static_assert(!(Q8 && FB), "the int8 blocks are in fragment order already");
  static_assert(kHcWMixBlocks % MT == 0);
  constexpr int ND = HcW2DotsBlocks<KS, GT>(), NGR = HcW2Groups<GT>(), PER = KS * kStreams;
  extern __shared__ __attribute__((aligned(16))) unsigned char smem[];
  const int blk = blockIdx.x + first;
  if (blk >= ND) {
    HcW2Mix<Q8, FB, MT>(blk - ND, up, w1, H, R, x, sc, epoch, smem, q8.up);
    return;
  }
  __shared__ bool last;
  if constexpr (Q8) PublishWeights(q8.fn);
  else PublishWeights(fn);
  HcW2Dots<KS, PF, Q8, GT, FB>(blk, fn, M, H, R, sc, smem, q8.fn);
  __syncthreads();
  if constexpr (Q8) PublishWeights(q8.up);
  else PublishWeights(up);
  const int g = blk % NGR;
  if (threadIdx.x == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    last = __hip_atomic_fetch_add(sc.count + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == PER - 1;
  }
  __syncthreads();
  if (!last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  HcW2Mid<KS, GT>(g, M, R, post, sc);
  __syncthreads();
  if (threadIdx.x == 0) {
    sc.count[g] = 0;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    if (__hip_atomic_fetch_add(sc.count + NGR, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == NGR - 1) {
      sc.count[NGR] = 0;
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      __hip_atomic_store(sc.flag, epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}
#endif  // !MODULAR_BUILD || MODULAR_HC_TU

// Engine shape. The cold bench (bench/hc8.hip section 5, 2026-10-24) has fp16 FB 1 GT 1
// fastest at R = 1 to 8 (73.4 us against 82.4 at R = 1) and GT 3 at R = 16. In the engine the
// lookahead puts the HC weights in the MALL first, and a sweep with a knob in the engine (4.05,
// code prompt, 257 tokens) gave: R = 1 (serial, spec 0)
// GT 1 34.33 tok/s, GT 3 33.96, GT 7 33.60 (baseline 33.82); R = 2..8 (spec 7 verify) GT 1 92.33,
// GT 3 94.10, GT 7 94.17 (baseline 93.17). R = 9..16 keeps GT 3 from the bench (not swept).
// int8 GT 7 (GT 1 and GT 3 are slower than the old kernel). PF 10 and MT 2 are slower everywhere.
// The scratch fits the largest group count (GT 1).
constexpr int kHcW2Pf = kHidden / kHcWKs / 32, kHcW2Mt = 1, kHcW2GtMax = 1;
constexpr int kHcW2GtR1 = 1, kHcW2GtR8 = 7, kHcW2GtR16 = 3, kHcW2GtSplitRows = 8, kHcW2Gt8 = 7;

#if defined(QWEN4_MODEL_TARGET)
constexpr int kHcW32Ks = 8;  // KC = 256 -> 16 KiB LDS, 160 blocks (4 WGs/CU on 40 CUs)
#endif
#if defined(QWEN4_MODEL_TARGET) && (!defined(MODULAR_BUILD) || defined(MODULAR_HC_TU))
// Single-pass R = 17..32 int8 WMMA HC read (Qwen4 C=12..C=16 verify): reads q8.fn and q8.up once
// across all R rows with KS=8 (16 KiB LDS, 160 blocks), 2-stage software-pipelined LoadNT loads,
// and zero-padded LDS staging (branchless WMMA inner loop).
__global__ void __launch_bounds__(128) HcQ8Wmma32DotsKernel(
    const uint8_t* __restrict__ fnq, const uint8_t* __restrict__ upq, int M, const float* __restrict__ H, int R,
    float* __restrict__ part32, float* __restrict__ pss32) {
  static_assert(kHidden == 2048 && kStreams == 4 && kHcW32Ks == 8 && kHc8FnGroup == 64 && kRank == 256);
  constexpr int KC = kHidden / kHcW32Ks;  // 256 (16 K-steps = 4 scale groups of 64)
  constexpr int G = kHc8FnGroup;          // 64
  constexpr int GT = 4;                   // 4 column tiles/block -> 5 * 32 = 160 blocks (4 WGs/CU on 40 CUs, 16 KiB LDS)
  const int ntg = blockIdx.x;
  const int s = blockIdx.y & 3;
  const int kc = blockIdx.y >> 2;
  const int t = threadIdx.x;
  const int w = t >> 5, lane = t & 31, row = lane & 15;
  const int nt = ntg * GT + w;
  const int m = nt * 16 + row;
  const bool active = m < M;

  __shared__ __align__(16) _Float16 ahi[32][KC];

  if (ntg == 0) PublishWeights(fnq);

  // Stage 32 rows x 256 cols (2 rows in parallel, zero-padded for r >= R -> branchless WMMA loop).
  const int r_off = t >> 6;     // 0 or 1 (wave-uniform: waves 0,1 -> even r; waves 2,3 -> odd r)
  const int lane64 = t & 63;    // 0..63 (64 x float4 = 256 floats)
  const int w_pair = w & 1;     // 0 or 1 (2 waves per row)
  const int chunk = lane64 >> 1;  // 0..31 (each chunk = 8 _Float16 = 16 B)
  const int sub = lane64 & 1;     // 0..1 (4 _Float16 = 8 B)
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  const float* h_base = H + s * kHidden + kc * KC + lane64 * 4;
#pragma unroll 1
  for (int r = r_off; r < 32; r += 2) {
    H4 h4 = {(_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f};
    if (r < R) {
      const float4 v = *reinterpret_cast<const float4*>(h_base + (size_t)r * kWide);
      const float f0 = v.x, f1 = v.y, f2 = v.z, f3 = v.w;
      if (ntg == 0) {
        const float sq = WaveSum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
        if (lane == 0) pss32[((kc * kStreams + s) * 32 + r) * 2 + w_pair] = sq;
      }
      h4 = {(_Float16)f0, (_Float16)f1, (_Float16)f2, (_Float16)f3};
    }
    const int sc_c = chunk ^ (r & 7);
    *reinterpret_cast<H4*>(&ahi[r][sc_c * 8 + sub * 4]) = h4;
  }
  __syncthreads();

  // Wave-uniform exit for out-of-range tiles (nt >= 17); all 32 lanes of a live tile stay convergent for WMMA.
  if (nt * 16 >= M) return;

  // Each wave owns all 16 K-steps (4 scale groups) of its column tile nt -> zero cross-wave reduction.
  const int j_base = (s * kHidden + kc * KC) / 16;
  const uint4* qp = reinterpret_cast<const uint4*>(fnq) + ((size_t)nt * (kWide / 16) + j_base) * 16 + row;
  const _Float16* sp = reinterpret_cast<const _Float16*>(fnq + Hc8ScaleOffset(M, kWide)) +
                       (size_t)m * (kWide / G) + (j_base >> 2);
  const int r0_sw = row & 7;
  const int r1_sw = (16 + row) & 7;
  typedef unsigned U4 __attribute__((ext_vector_type(4)));

  _Float16 sv[4] = {};
  uint4 q_buf[2][4] = {};
  if (active) {
    const uint2 sraw = *reinterpret_cast<const uint2*>(sp);
    const _Float16* sh = reinterpret_cast<const _Float16*>(&sraw);
#pragma unroll
    for (int g = 0; g < 4; ++g) sv[g] = sh[g];
#pragma unroll
    for (int i = 0; i < 4; ++i) q_buf[0][i] = LoadNT(qp + i * 16);
  }

  prefill::F8 acc0 = {}, acc1 = {};
#pragma unroll
  for (int grp = 0; grp < 4; ++grp) {
    const int cur = grp & 1;
    const int nxt = cur ^ 1;
    if (grp + 1 < 4 && active) {
#pragma unroll
      for (int i = 0; i < 4; ++i) q_buf[nxt][i] = LoadNT(qp + ((grp + 1) * 4 + i) * 16);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int st = grp * 4 + i;
      const int c0 = st * 2;
      const int c1 = c0 + 1;
      const prefill::H16 bw = Hc8Dequant(q_buf[cur][i], sv[grp]);
      prefill::H16 af0, af1;
      U4* ap0 = reinterpret_cast<U4*>(&af0);
      ap0[0] = *reinterpret_cast<const U4*>(&ahi[row][(c0 ^ r0_sw) * 8]);
      ap0[1] = *reinterpret_cast<const U4*>(&ahi[row][(c1 ^ r0_sw) * 8]);
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bw, acc0);
      U4* ap1 = reinterpret_cast<U4*>(&af1);
      ap1[0] = *reinterpret_cast<const U4*>(&ahi[16 + row][(c0 ^ r1_sw) * 8]);
      ap1[1] = *reinterpret_cast<const U4*>(&ahi[16 + row][(c1 ^ r1_sw) * 8]);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bw, acc1);
      __builtin_amdgcn_sched_barrier(0);
    }
  }
  if (ntg == 0) PublishWeights(upq);

  if (active) {
    float* pbase = part32 + (size_t)(kc * kStreams + s) * 32 * kHcWPad + m;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = prefill::FragmentRow(z);
      if (rr < R) pbase[(size_t)rr * kHcWPad] = acc0[z];
      if (16 + rr < R) pbase[(size_t)(16 + rr) * kHcWPad] = acc1[z];
    }
  }
}

__global__ void __launch_bounds__(256) HcQ8Wmma32MidKernel(
    int M, int R, const float* __restrict__ part32, const float* __restrict__ pss32,
    float* __restrict__ inv32, __half* __restrict__ thi32, float* __restrict__ post) {
  static_assert(kRank == 256 && kStreams == 4 && kHcW32Ks == 8);
  constexpr int KS = kHcW32Ks;
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  __shared__ float inv_s[kStreams];
  if (t < kStreams) {
    float a = 0.f;
#pragma unroll
    for (int kc = 0; kc < KS; ++kc) {
#pragma unroll
      for (int w = 0; w < 2; ++w) a += pss32[((kc * kStreams + t) * 32 + r) * 2 + w];
    }
    const float iv = rsqrtf(a / kHidden + kEps);
    inv_s[t] = iv;
    inv32[r * kStreams + t] = iv;
  }
  __syncthreads();
  {
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      float sum = 0.f;
#pragma unroll
      for (int kc = 0; kc < KS; ++kc) sum += part32[((size_t)(kc * kStreams + s) * 32 + r) * kHcWPad + t];
      a += inv_s[s] * sum;
    }
    thi32[(size_t)r * kRank + t] = __float2half(Silu(a * 0.25f));
  }
  if (post && t < kStreams && kRank + t < M) {
    const int m = kRank + t;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      float sum = 0.f;
#pragma unroll
      for (int kc = 0; kc < KS; ++kc) sum += part32[((size_t)(kc * kStreams + s) * 32 + r) * kHcWPad + m];
      a += inv_s[s] * sum;
    }
    post[r * kStreams + t] = 2.f * Sigmoid(a * 0.25f);
  }
}

__global__ void __launch_bounds__(256) HcQ8Wmma32MixKernel(
    const uint8_t* __restrict__ upq, const float* __restrict__ w1, const float* __restrict__ H, int R,
    const float* __restrict__ inv32, const __half* __restrict__ thi32, float* __restrict__ x) {
  static_assert(kHidden == 2048 && kRank == 256 && kStreams == 4 && kHc8UpGroup == 32);
  constexpr int STEPS = kRank / 32;     // 8
  constexpr int G = kHc8UpGroup;        // 32
  constexpr int NG = (STEPS * 16) / G;  // 4
  const int b = blockIdx.x;             // 0..127 (128 blocks = 3.2 waves on 40 CUs, MT=1)
  const int t = threadIdx.x;
  const int wave = t >> 5, lane = t & 31, row = lane & 15;
  const int s = wave & 3, kh = wave >> 2;

  if (b == 0) PublishWeights(upq);

  __shared__ __align__(16) _Float16 ts[32][kRank];
  __shared__ float inv_s[32][kStreams];
  __shared__ float w1_s[kStreams][16];
  __shared__ float g[2][kStreams][16][17];

  const int live_chunks = R * (kRank / 8);
  for (int i = t; i < 32 * (kRank / 8); i += 256) {
    const int r = i >> 5;
    const int c = i & 31;
    const int sc_c = c ^ (r & 7);
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (i < live_chunks) val = reinterpret_cast<const uint4*>(thi32)[i];
    *reinterpret_cast<uint4*>(&ts[r][sc_c * 8]) = val;
  }
  if (t < R * kStreams) inv_s[t >> 2][t & 3] = inv32[t];
  if (t < kStreams * 16) {
    const int st = t >> 4, ec = t & 15;
    w1_s[st][ec] = w1[st * kHidden + b * 16 + ec];
  }
  __syncthreads();

  const int r0_sw = row & 7;
  const int r1_sw = (16 + row) & 7;
  const int er = t >> 4, ec = t & 15;
  typedef unsigned U4 __attribute__((ext_vector_type(4)));

  const int d0 = b * 16;
  const size_t urow = (size_t)s * kHidden + d0;
  const uint4* qp = reinterpret_cast<const uint4*>(upq) + ((urow / 16) * (kRank / 16) + kh * STEPS) * 16 + row;
  const _Float16* sp = reinterpret_cast<const _Float16*>(upq + Hc8ScaleOffset(kWide, kRank)) +
                       (urow + row) * (kRank / G) + kh * NG;

  const _Float16 sv0 = sp[0], sv1 = sp[1], sv2 = sp[2], sv3 = sp[3];
  uint4 qh0[4], qh1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) qh0[i] = LoadNT(qp + i * 16);
#pragma unroll
  for (int i = 0; i < 4; ++i) qh1[i] = LoadNT(qp + (4 + i) * 16);
  __builtin_amdgcn_sched_barrier(0);

  prefill::F8 acc0 = {}, acc1 = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c0 = kh * 16 + i * 2;
    const int c1 = c0 + 1;
    const prefill::H16 bw = Hc8Dequant(qh0[i], i < 2 ? sv0 : sv1);
    prefill::H16 af0, af1;
    U4* ap0 = reinterpret_cast<U4*>(&af0);
    ap0[0] = *reinterpret_cast<const U4*>(&ts[row][(c0 ^ r0_sw) * 8]);
    ap0[1] = *reinterpret_cast<const U4*>(&ts[row][(c1 ^ r0_sw) * 8]);
    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bw, acc0);
    U4* ap1 = reinterpret_cast<U4*>(&af1);
    ap1[0] = *reinterpret_cast<const U4*>(&ts[16 + row][(c0 ^ r1_sw) * 8]);
    ap1[1] = *reinterpret_cast<const U4*>(&ts[16 + row][(c1 ^ r1_sw) * 8]);
    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bw, acc1);
    __builtin_amdgcn_sched_barrier(0);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int st = 4 + i;
    const int c0 = kh * 16 + st * 2;
    const int c1 = c0 + 1;
    const prefill::H16 bw = Hc8Dequant(qh1[i], i < 2 ? sv2 : sv3);
    prefill::H16 af0, af1;
    U4* ap0 = reinterpret_cast<U4*>(&af0);
    ap0[0] = *reinterpret_cast<const U4*>(&ts[row][(c0 ^ r0_sw) * 8]);
    ap0[1] = *reinterpret_cast<const U4*>(&ts[row][(c1 ^ r0_sw) * 8]);
    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bw, acc0);
    U4* ap1 = reinterpret_cast<U4*>(&af1);
    ap1[0] = *reinterpret_cast<const U4*>(&ts[16 + row][(c0 ^ r1_sw) * 8]);
    ap1[1] = *reinterpret_cast<const U4*>(&ts[16 + row][(c1 ^ r1_sw) * 8]);
    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bw, acc1);
    __builtin_amdgcn_sched_barrier(0);
  }

  const int d = d0 + ec;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (h == 1) __syncthreads();
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = prefill::FragmentRow(z);
      g[kh][s][rr][row] = (h == 0) ? acc0[z] : acc1[z];
    }
    __syncthreads();
    const int r = h * 16 + er;
    if (r < R) {
      float v[kStreams];
#pragma unroll
      for (int st = 0; st < kStreams; ++st) {
        const float gs = g[0][st][er][ec] + g[1][st][er][ec];
        v[st] = Sigmoid(gs) * H[((size_t)r * kStreams + st) * kHidden + d] * inv_s[r][st] * w1_s[st][ec];
      }
      x[(size_t)r * kHidden + d] = RoundH(((v[0] + v[1]) + (v[2] + v[3])) * 0.25f);
    }
  }
}
#endif

#if !defined(QWEN4_MODEL_TARGET) && (!defined(MODULAR_BUILD) || defined(MODULAR_HC_TU))
// Non-Qwen4 (Flash-Next) single-pass INT8 WMMA HC decode fast path (R = 1..32):
// Replaces HcW2Kernel's 48-on-40 straggler spin-wait wave and cached weight loads with
// coalesced LoadNT Dots (skipping padded rows m >= M) -> Mid -> Mix kernels:
// 0 spills and 0-ULP batch-invariant WMMA arithmetic across all R = 1..32.
template <int ROW_TILES>
__global__ void __launch_bounds__(128) HcQ8WmmaDotsKernel(
    const uint8_t* __restrict__ fnq, const uint8_t* __restrict__ upq, int M, const float* __restrict__ H, int R,
    float* __restrict__ part32, float* __restrict__ pss32, bool publish = true) {
  constexpr int R_CAP = ROW_TILES * 16;
  constexpr int KC = kHidden / kHcWKs;
  constexpr int G = kHc8FnGroup;
  constexpr int kGrps = KC / G;
  constexpr int GT = 4;
  static_assert((ROW_TILES == 1 || ROW_TILES == 2) && KC % G == 0 && (KC / 8) % 8 == 0 && G == 64 &&
                kStreams == 4 && kHcWKs == 4);
  const int ntg = blockIdx.x;
  const int s = blockIdx.y & 3;
  const int kc = blockIdx.y >> 2;
  const int t = threadIdx.x;
  const int w = t >> 5, lane = t & 31, row = lane & 15;
  const int nt = ntg * GT + w;
  const int m = nt * 16 + row;
  const bool active = m < M;

  __shared__ __align__(16) _Float16 ahi[R_CAP][KC];

  if (publish && ntg == 0) PublishWeights(fnq);

  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  const float* h_base = H + s * kHidden + kc * KC;
  for (int r = 0; r < R; ++r) {
    float sq = 0.f;
#pragma unroll
    for (int idx = t; idx < KC / 4; idx += 128) {
      const float4 v = *reinterpret_cast<const float4*>(h_base + (size_t)r * kWide + idx * 4);
      const float f0 = v.x, f1 = v.y, f2 = v.z, f3 = v.w;
      if (ntg == 0) sq += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
      const H4 h4 = {(_Float16)f0, (_Float16)f1, (_Float16)f2, (_Float16)f3};
      const int chunk = idx >> 1, sub = idx & 1;
      const int sc_c = chunk ^ (r & 7);
      *reinterpret_cast<H4*>(&ahi[r][sc_c * 8 + sub * 4]) = h4;
    }
    if (ntg == 0) {
      sq = WaveSum(sq);
      if (lane == 0) pss32[((kc * kStreams + s) * 32 + r) * 4 + w] = sq;
    }
  }
  __syncthreads();

  if (nt * 16 >= M) return;

  const int j_base = (s * kHidden + kc * KC) / 16;
  const int half = lane >> 4;
  // Fragment-order fnq tiles are padded to full 16-row tiles, so pairs of adjacent K tiles
  // (2p, 2p+1) form contiguous 512 B blocks: lanes 0..15 load tile 2p and lanes 16..31 load
  // tile 2p+1 in one coalesced 512 B LoadNT (halving VMEM instructions and eliminating duplicate
  // half-wave NT traffic), then __shfl_xor(..., 16) broadcasts both tiles to all 32 lanes.
  const uint4* qp_base = reinterpret_cast<const uint4*>(fnq) + ((size_t)nt * (kWide / 16) + j_base) * 16;
  const _Float16* sp = reinterpret_cast<const _Float16*>(fnq + Hc8ScaleOffset(M, kWide)) +
                       (size_t)m * (kWide / G) + (j_base >> 2);
  const bool live0 = row < R;
  const bool live1 = (ROW_TILES == 2) && ((16 + row) < R);
  const int r0_sw = row & 7;
  const int r1_sw = (16 + row) & 7;
  typedef unsigned U4 __attribute__((ext_vector_type(4)));

  auto load_grp = [&](int grp, uint4& q01, uint4& q23, _Float16& sc) {
    if (active) {
      q01 = LoadNT(qp_base + (grp * 4 + 0) * 16 + lane);
      q23 = LoadNT(qp_base + (grp * 4 + 2) * 16 + lane);
      sc = sp[grp];
    } else {
      q01 = {};
      q23 = {};
      sc = (_Float16)0;
    }
  };
  auto split_pair = [&](uint4 qpair, uint4& qa, uint4& qb) {
    const uint32_t p0 = __shfl_xor(qpair.x, 16);
    const uint32_t p1 = __shfl_xor(qpair.y, 16);
    const uint32_t p2 = __shfl_xor(qpair.z, 16);
    const uint32_t p3 = __shfl_xor(qpair.w, 16);
    const uint4 peer = make_uint4(p0, p1, p2, p3);
    qa = half ? peer : qpair;
    qb = half ? qpair : peer;
  };

  uint4 c01 = {}, c23 = {};
  _Float16 s_cur = 0;
  load_grp(0, c01, c23, s_cur);

  prefill::F8 acc0 = {}, acc1 = {};
#pragma unroll 1
  for (int grp = 0; grp < kGrps; ++grp) {
    uint4 n01 = {}, n23 = {};
    _Float16 s_nxt = 0;
    if (grp + 1 < kGrps) load_grp(grp + 1, n01, n23, s_nxt);
    uint4 q_cur[4];
    split_pair(c01, q_cur[0], q_cur[1]);
    split_pair(c23, q_cur[2], q_cur[3]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int st = grp * 4 + i;
      const int c0 = st * 2;
      const int c1 = c0 + 1;
      const prefill::H16 bw = active ? Hc8Dequant(q_cur[i], s_cur) : prefill::H16{};
      prefill::H16 af0 = {};
      if (live0) {
        U4* ap = reinterpret_cast<U4*>(&af0);
        ap[0] = *reinterpret_cast<const U4*>(&ahi[row][(c0 ^ r0_sw) * 8]);
        ap[1] = *reinterpret_cast<const U4*>(&ahi[row][(c1 ^ r0_sw) * 8]);
      }
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bw, acc0);
      if constexpr (ROW_TILES == 2) {
        prefill::H16 af1 = {};
        if (live1) {
          U4* ap = reinterpret_cast<U4*>(&af1);
          ap[0] = *reinterpret_cast<const U4*>(&ahi[16 + row][(c0 ^ r1_sw) * 8]);
          ap[1] = *reinterpret_cast<const U4*>(&ahi[16 + row][(c1 ^ r1_sw) * 8]);
        }
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bw, acc1);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    c01 = n01;
    c23 = n23;
    s_cur = s_nxt;
  }
  if (publish && ntg == 0) PublishWeights(upq);

  if (active) {
    float* pbase = part32 + (size_t)(kc * kStreams + s) * 32 * kHcWPad + m;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = prefill::FragmentRow(z);
      if (rr < R) pbase[(size_t)rr * kHcWPad] = acc0[z];
      if constexpr (ROW_TILES == 2) {
        if (16 + rr < R) pbase[(size_t)(16 + rr) * kHcWPad] = acc1[z];
      }
    }
  }
}

__global__ void __launch_bounds__(256) HcQ8WmmaMidKernel(
    int M, int R, const float* __restrict__ part32, const float* __restrict__ pss32,
    float* __restrict__ inv32, __half* __restrict__ thi32, float* __restrict__ post) {
  constexpr int KS = kHcWKs;
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  __shared__ float inv_s[kStreams];
  if (t < kStreams) {
    float a = 0.f;
#pragma unroll
    for (int kc = 0; kc < KS; ++kc) {
#pragma unroll
      for (int w = 0; w < 4; ++w) a += pss32[((kc * kStreams + t) * 32 + r) * 4 + w];
    }
    const float iv = rsqrtf(a / kHidden + kEps);
    inv_s[t] = iv;
    inv32[r * kStreams + t] = iv;
  }
  __syncthreads();
  for (int j = t; j < kRank; j += 256) {
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      float sum = 0.f;
#pragma unroll
      for (int kc = 0; kc < KS; ++kc) sum += part32[((size_t)(kc * kStreams + s) * 32 + r) * kHcWPad + j];
      a += inv_s[s] * sum;
    }
    thi32[(size_t)r * kRank + j] = __float2half(Silu(a * 0.25f));
  }
  if (post && t < kStreams && kRank + t < M) {
    const int m = kRank + t;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      float sum = 0.f;
#pragma unroll
      for (int kc = 0; kc < KS; ++kc) sum += part32[((size_t)(kc * kStreams + s) * 32 + r) * kHcWPad + m];
      a += inv_s[s] * sum;
    }
    post[r * kStreams + t] = 2.f * Sigmoid(a * 0.25f);
  }
}

template <int ROW_TILES>
__global__ void __launch_bounds__(256) HcQ8WmmaMixKernel(
    const uint8_t* __restrict__ upq, const float* __restrict__ w1, const float* __restrict__ H, int R,
    const float* __restrict__ inv32, const __half* __restrict__ thi32, float* __restrict__ x, bool publish = true) {
  constexpr int R_CAP = ROW_TILES * 16;
  constexpr int STEPS = kRank / 32;
  constexpr int G = kHc8UpGroup;
  constexpr int NG = (STEPS * 16) / G;
  constexpr int kChunks = kRank / 8;
  static_assert((ROW_TILES == 1 || ROW_TILES == 2) && kRank % 64 == 0 && (kChunks % 8) == 0 && G == 32 && kStreams == 4);
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int wave = t >> 5, lane = t & 31, half = lane >> 4, row = lane & 15;
  const int s = wave & 3, kh = wave >> 2;

  if (publish && b == 0) PublishWeights(upq);

  // Prefetch the first coalesced 512 B upq tile pair while staging ts/inv_s/w1_s into LDS.
  const int d0 = b * 16;
  const size_t urow = (size_t)s * kHidden + d0;
  const uint4* qp_base = reinterpret_cast<const uint4*>(upq) + ((urow / 16) * (kRank / 16) + kh * STEPS) * 16;
  const _Float16* sp = reinterpret_cast<const _Float16*>(upq + Hc8ScaleOffset(kWide, kRank)) +
                       (urow + row) * (kRank / G) + kh * NG;
  uint4 q_cur = LoadNT(qp_base + lane);
  _Float16 s_cur = sp[0];

  __shared__ __align__(16) _Float16 ts[R_CAP][kRank];
  __shared__ float inv_s[R_CAP][kStreams];
  __shared__ float w1_s[kStreams][16];
  __shared__ float g[2][kStreams][16][17];

  for (int i = t; i < R * kChunks; i += 256) {
    const int r = i / kChunks;
    const int c = i - r * kChunks;
    const int sc_c = c ^ (r & 7);
    *reinterpret_cast<uint4*>(&ts[r][sc_c * 8]) = reinterpret_cast<const uint4*>(thi32)[i];
  }
  if (t < R * kStreams) inv_s[t >> 2][t & 3] = inv32[t];
  if (t < kStreams * 16) {
    const int st = t >> 4, ec = t & 15;
    w1_s[st][ec] = w1[st * kHidden + d0 + ec];
  }
  __syncthreads();

  const bool live0 = row < R;
  const bool live1 = (ROW_TILES == 2) && ((16 + row) < R);
  const int r0_sw = row & 7;
  const int r1_sw = (16 + row) & 7;
  const int er = t >> 4, ec = t & 15;
  typedef unsigned U4 __attribute__((ext_vector_type(4)));

  prefill::F8 acc0 = {}, acc1 = {};
#pragma unroll 1
  for (int gg = 0; gg < NG; ++gg) {
    uint4 q_nxt = {};
    _Float16 s_nxt = 0;
    if (gg + 1 < NG) {
      q_nxt = LoadNT(qp_base + ((gg + 1) * 2) * 16 + lane);
      s_nxt = sp[gg + 1];
    }
    const uint32_t p0 = __shfl_xor(q_cur.x, 16);
    const uint32_t p1 = __shfl_xor(q_cur.y, 16);
    const uint32_t p2 = __shfl_xor(q_cur.z, 16);
    const uint32_t p3 = __shfl_xor(q_cur.w, 16);
    const uint4 peer = make_uint4(p0, p1, p2, p3);
    const uint4 q0 = half ? peer : q_cur;
    const uint4 q1 = half ? q_cur : peer;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int st = gg * 2 + i;
      const int c0 = kh * (kChunks / 2) + st * 2;
      const int c1 = c0 + 1;
      const prefill::H16 bw = Hc8Dequant(i == 0 ? q0 : q1, s_cur);
      prefill::H16 af0 = {};
      if (live0) {
        U4* ap = reinterpret_cast<U4*>(&af0);
        ap[0] = *reinterpret_cast<const U4*>(&ts[row][(c0 ^ r0_sw) * 8]);
        ap[1] = *reinterpret_cast<const U4*>(&ts[row][(c1 ^ r0_sw) * 8]);
      }
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bw, acc0);
      if constexpr (ROW_TILES == 2) {
        prefill::H16 af1 = {};
        if (live1) {
          U4* ap = reinterpret_cast<U4*>(&af1);
          ap[0] = *reinterpret_cast<const U4*>(&ts[16 + row][(c0 ^ r1_sw) * 8]);
          ap[1] = *reinterpret_cast<const U4*>(&ts[16 + row][(c1 ^ r1_sw) * 8]);
        }
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bw, acc1);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    q_cur = q_nxt;
    s_cur = s_nxt;
  }

  const int d = d0 + ec;
#pragma unroll
  for (int h = 0; h < ROW_TILES; ++h) {
    if (h == 1) __syncthreads();
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int rr = prefill::FragmentRow(z);
      g[kh][s][rr][row] = (h == 0) ? acc0[z] : acc1[z];
    }
    __syncthreads();
    const int r = h * 16 + er;
    if (r < R) {
      float v[kStreams];
#pragma unroll
      for (int st = 0; st < kStreams; ++st) {
        const float gs = g[0][st][er][ec] + g[1][st][er][ec];
        v[st] = Sigmoid(gs) * H[((size_t)r * kStreams + st) * kHidden + d] * inv_s[r][st] * w1_s[st][ec];
      }
      x[(size_t)r * kHidden + d] = RoundH(((v[0] + v[1]) + (v[2] + v[3])) * 0.25f);
    }
  }
}
#endif

inline void HcW2Free(HcWScratch& sc) noexcept {
  auto release = [](auto*& ptr) noexcept {
    if (auto* p = std::exchange(ptr, nullptr)) HIP_OK_CLEANUP(hipFree(p));
  };
  release(sc.part);
  release(sc.pss);
  release(sc.inv);
  release(sc.thi);
  release(sc.tlo);
  release(sc.count);
  release(sc.flag);
  release(sc.part32);
  release(sc.pss32);
  release(sc.inv32);
  release(sc.thi32);
  sc.hi_only = false;
}

inline HcWScratch HcW2Alloc() {
  HcWScratch sc{};
  struct Guard {
    HcWScratch& sc;
    bool armed = true;
    ~Guard() { if (armed) HcW2Free(sc); }
  } guard{sc};
  sc.part = Scratch<float>(HcWPartFloats<kHcWKs>());
  sc.pss = Scratch<float>(HcW2PssFloats<kHcWKs, kHcW2GtMax>());
  sc.inv = Scratch<float>(kHcWRows * kStreams);
  sc.thi = Scratch<__half>((size_t)kHcWRows * kRank);
  sc.tlo = Scratch<__half>((size_t)kHcWRows * kRank);
  sc.count = Zeros<unsigned>(HcW2Counters<kHcW2GtMax>());
  sc.flag = Zeros<unsigned>(1);
#ifdef QWEN4_MODEL_TARGET
  sc.part32 = Scratch<float>((size_t)kHcW32Ks * kStreams * 32 * kHcWPad);
  sc.pss32 = Scratch<float>((size_t)kHcW32Ks * kStreams * 32 * 2);
#else
  sc.part32 = Scratch<float>((size_t)kHcWKs * kStreams * 32 * kHcWPad);
  sc.pss32 = Scratch<float>((size_t)kHcWKs * kStreams * 32 * 4);
#endif
  sc.inv32 = Scratch<float>(32 * kStreams);
  sc.thi32 = Scratch<__half>((size_t)32 * kRank);
  guard.armed = false;
  return sc;
}

#if defined(MODULAR_BUILD) && !defined(MODULAR_HC_TU)
void HcW2Launch(const __half* fn, const __half* fnf, int M, const __half* up, const __half* upf,
                const float* w1, const float* H, int R, float* x, float* post, const HcWScratch& sc,
                unsigned epoch, const HcW8& q8 = {});
#ifdef QWEN4_MODEL_TARGET
void HcQ8Wmma32Launch(int M, const float* w1, const float* H, int R, float* x, float* post,
                      const HcWScratch& sc, const HcW8& q8);
#else
void HcQ8Launch(int M, const float* w1, const float* H, int R, float* x, float* post,
                const HcWScratch& sc, const HcW8& q8, bool publish_dots = true, bool publish_mix = true);
#endif
void HcLookaheadInit(LookaheadState* s);
#else
template <int KS, int PF, bool Q8, int GT, int FB>
inline void HcW2Run(const __half* fn, int M, const __half* up, const float* w1, const float* H, int R, float* x,
                    float* post, const HcWScratch& sc, unsigned epoch, const HcW8& q8) {
  static_assert(HcW2Groups<GT>() <= HcW2Groups<kHcW2GtMax>(), "HcW2Alloc holds too few group slots");
  constexpr int G = HcW2DotsBlocks<KS, GT>() + kHcWMixBlocks / kHcW2Mt;
  HcW2Kernel<KS, PF, Q8, GT, FB, kHcW2Mt><<<G, 256, HcWLds<KS>(R)>>>(fn, M, up, w1, H, R, x, post, sc, epoch, 0, q8);
}

// HcWLaunch with HcW2Kernel: the same x and post bits. fnf and upf are the
// fragment-order copies (FB 1) or null (the row-major read). Every GT gives
// the same bits, so the choice by R does not change the tokens. The counters
// of a group are zero again at the end of each call, so calls with another
// GT can share the scratch.
#ifndef MODULAR_BUILD
inline
#endif
void HcW2Launch(const __half* fn, const __half* fnf, int M, const __half* up, const __half* upf,
                const float* w1, const float* H, int R, float* x, float* post, const HcWScratch& sc,
                unsigned epoch, const HcW8& q8 = {}) {
  if (q8.fn) {
#ifdef QWEN4_MODEL_TARGET
    // Qwen4 has 17 HC column tiles (kRank=256): GT=1 (272 dots blocks) beats Flash-Next's GT=7 (48 blocks, 7+7+3 tail).
    HcW2Run<kHcWKs, kHcW8Pf, true, 1, 0>(fn, M, up, w1, H, R, x, post, sc, epoch, q8);
#else
    HcW2Run<kHcWKs, kHcW8Pf, true, kHcW2Gt8, 0>(fn, M, up, w1, H, R, x, post, sc, epoch, q8);
#endif
  } else if (fnf && upf && R == 1)
    HcW2Run<kHcWKs, kHcW2Pf, false, kHcW2GtR1, 1>(fnf, M, upf, w1, H, R, x, post, sc, epoch, {});
  else if (fnf && upf && R <= kHcW2GtSplitRows)
    HcW2Run<kHcWKs, kHcW2Pf, false, kHcW2GtR8, 1>(fnf, M, upf, w1, H, R, x, post, sc, epoch, {});
  else if (fnf && upf)
    HcW2Run<kHcWKs, kHcW2Pf, false, kHcW2GtR16, 1>(fnf, M, upf, w1, H, R, x, post, sc, epoch, {});
  else
    HcW2Run<kHcWKs, kHcW2Pf, false, kHcW2GtR16, 0>(fn, M, up, w1, H, R, x, post, sc, epoch, {});
}
#ifdef QWEN4_MODEL_TARGET
#ifndef MODULAR_BUILD
inline
#endif
void HcQ8Wmma32Launch(int M, const float* w1, const float* H, int R, float* x, float* post,
                      const HcWScratch& sc, const HcW8& q8) {
  HcQ8Wmma32DotsKernel<<<dim3((kHcWTiles + 3) / 4, kStreams * kHcW32Ks), 128>>>(q8.fn, q8.up, M, H, R, sc.part32,
                                                                                sc.pss32);
  HcQ8Wmma32MidKernel<<<R, kRank>>>(M, R, sc.part32, sc.pss32, sc.inv32, sc.thi32, post);
  HcQ8Wmma32MixKernel<<<kHidden / 16, 256>>>(q8.up, w1, H, R, sc.inv32, sc.thi32, x);
}
#else
#ifndef MODULAR_BUILD
inline
#endif
void HcQ8Launch(int M, const float* w1, const float* H, int R, float* x, float* post,
                const HcWScratch& sc, const HcW8& q8, bool publish_dots = true, bool publish_mix = true) {
  if (R < 1 || R > 32) {
    std::fprintf(stderr, "HcQ8Launch supports R 1..32, got %d\n", R);
    std::abort();
  }
  const dim3 dgrid((kHcWTiles + 3) / 4, kStreams * kHcWKs);
  if (R <= 16) {
    HcQ8WmmaDotsKernel<1><<<dgrid, 128>>>(q8.fn, q8.up, M, H, R, sc.part32, sc.pss32, publish_dots);
    HcQ8WmmaMidKernel<<<R, 256>>>(M, R, sc.part32, sc.pss32, sc.inv32, sc.thi32, post);
    HcQ8WmmaMixKernel<1><<<kHidden / 16, 256>>>(q8.up, w1, H, R, sc.inv32, sc.thi32, x, publish_mix);
  } else {
    HcQ8WmmaDotsKernel<2><<<dgrid, 128>>>(q8.fn, q8.up, M, H, R, sc.part32, sc.pss32, publish_dots);
    HcQ8WmmaMidKernel<<<R, 256>>>(M, R, sc.part32, sc.pss32, sc.inv32, sc.thi32, post);
    HcQ8WmmaMixKernel<2><<<kHidden / 16, 256>>>(q8.up, w1, H, R, sc.inv32, sc.thi32, x, publish_mix);
  }
}
#endif
#endif

}  // namespace crucible
