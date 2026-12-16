// Low-bit draft head (CRUCIBLE_DRAFT_HEAD=q4 or q2). Drafts only: the trunk verifies
// every proposed token with its full EXL3 head, so this head changes the drafts and the speed, never the output.
//
// Per scored row, three kernels after the head's input transform (LinInKernel of the block head group):
//   DraftQGemvKernel     coarse logits of every retained token from a 4- or 2-bit copy of the head rows
//                        (draft_quant_host.h format), and the maximum of each 128-token block;
//   DraftQRescoreKernel  the kDraftQBlocks best blocks by coarse maximum, recomputed from the original EXL3 tiles
//                        (LinGemvBody of exl3.h on the engine-order block head, kDraftQSplits K splits);
//   DraftQChoiceKernel   the output transform of those blocks (LinOutLane), their logits into `logits` (so the sampled
//                        drafts read exact values for the best blocks), and the choice (DraftChoiceKernel's rule)
//                        over the recomputed logits only.
#pragma once

#include <algorithm>
#include <thread>
#include <vector>

#include "../exl3/exl3.h"
#include "../exl3/dense_rows.h"
#include "../gfx1151/prefill_wmma.h"
#include "draft_ops.h"
#include "draft_quant_host.h"

namespace crucible {

inline constexpr int kDraftQMaxRows = 16;   // scored rows of one pass (supports B=16 burst in 1 DRAM pass)
inline constexpr int kDraftQMaxBlocks = 2048;  // blocks of 128 tokens in a head (kVocab / 128 = 1940)

// Coarse logits: one workgroup per 128-token block, 16 rows per wave, P rows per wave step so that the 32 lanes read
// 5 uint4 each (the next step's loads are in flight during the dots). Each weight pair is unpacked once and used for
// all NR input rows (NR = n rounded up to 1, 2, 4 or 8; the rows past n are zero and not stored). xh: n rows of the
// transformed input (fp16). logits: [n][V]; maxima: [n][V / 128]. The strided row format (draft_quant_host.h) keeps
// the LDS reads of x conflict-free: lane c reads half2 word q * L + c.
template <int BITS, int NR>
__global__ void __launch_bounds__(256) DraftQGemvKernel(const uint4* __restrict__ words, const __half* __restrict__ scales,
                                                        const __half* __restrict__ xh, int n, int V,
                                                        float* __restrict__ logits, float* __restrict__ maxima) {
  constexpr int L = DraftQLoads(kHidden, BITS);  // uint4 per row
  constexpr int kLaneLoads = kHidden / 512;
  constexpr int kStepLoads = 32 * kLaneLoads;
  constexpr int P = kStepLoads / L, PPW = 16 / BITS, NS = 16 / P, H = kHidden / 2;
  static_assert(P * L == kStepLoads && 16 % P == 0 && NR <= 8);
  constexpr uint32_t kMask = ((1u << BITS) - 1) * 0x10001u;
  extern __shared__ uint32_t xs_raw[];  // [NR][kHidden / 2] half2 (the engine's one dynamic LDS name and type)
  const __half2* xs = reinterpret_cast<const __half2*>(xs_raw);
  __shared__ float wave_max[8][kDraftQMaxRows];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  for (int i = threadIdx.x; i < NR * H; i += 256) xs_raw[i] = i < n * H ? reinterpret_cast<const uint32_t*>(xh)[i] : 0u;
  __syncthreads();
  const __half2 bias = __float2half2_rn(1024.f), center = __float2half2_rn(DraftQCenter(BITS));
  float best[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) best[r] = -INFINITY;
  const int base = blockIdx.x * 128 + wave * 16;
  uint4 raw[kLaneLoads];
  float scale[kLaneLoads];
  auto load = [&](int step, uint4 (&w)[kLaneLoads], float (&sc)[kLaneLoads]) {
    const int row0 = base + step * P;
#pragma unroll
    for (int j = 0; j < kLaneLoads; ++j) {
      const int c = lane + 32 * j;
      w[j] = LoadNT(words + (size_t)row0 * L + c);
      sc[j] = __half2float(scales[(size_t)row0 * L + c]);
    }
  };
  load(0, raw, scale);
#pragma unroll 1
  for (int step = 0; step < NS; ++step) {
    // One row: the next step's loads fly during the dots. More rows: enough ALU work per load, and the registers of
    // the second set would spill.
    constexpr bool kAhead = NR == 1;
    uint4 next[kLaneLoads];
    float next_scale[kLaneLoads];
    if (kAhead && step + 1 < NS) load(step + 1, next, next_scale);
    const int row0 = base + step * P;
    float acc[NR][P];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
      for (int q = 0; q < P; ++q) acc[r][q] = 0.f;
#pragma unroll
    for (int j = 0; j < kLaneLoads; ++j) {
      const int c = lane + 32 * j, p = c / L, k = c % L;
      const uint32_t w4[4] = {raw[j].x, raw[j].y, raw[j].z, raw[j].w};
      float part[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) part[r] = 0.f;
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
        for (int jj = 0; jj < PPW; ++jj) {
          uint32_t h = ((w4[wi] >> (jj * BITS)) & kMask) | 0x64006400u;
          const __half2 v = __hsub2(__hsub2(*reinterpret_cast<__half2*>(&h), bias), center);
#pragma unroll
          for (int r = 0; r < NR; ++r) part[r] = Dot2(v, xs[r * H + (wi * PPW + jj) * L + k], part[r]);
        }
        // rocm10-retune: the row sums of rows >= n are dead, so the compiler sank every dot of a row into the store
        // branch `r < n` below and kept all x reads live until there (NR 8: 4.5 KB of scratch). The empty asm ends
        // each word's dots here. Same values, same order. Only the instances that spilled take it: <2, 1>, <4, 1>
        // and <4, 2> have no scratch and were 4 to 6% slower with it (bench/retune/rk.hip, Nov 23).
        if constexpr (NR >= (BITS == 2 ? 2 : 4)) {
#pragma unroll
          for (int r = 0; r < NR; ++r) asm volatile("" : "+v"(part[r]));
        }
        // Keeps the x reads of one word together: without it the scheduler hoists all of them and spills (NR > 1).
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int q = 0; q < P; ++q) acc[r][q] += p == q ? part[r] * scale[j] : 0.f;
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r >= n) break;
#pragma unroll
      for (int q = 0; q < P; ++q) {
        const float v = WaveSum(acc[r][q]);
        if (logits && lane == 0) logits[(size_t)r * V + row0 + q] = v;
        best[r] = fmaxf(best[r], v);
      }
    }
    if (step + 1 < NS) {
      if constexpr (kAhead) {
#pragma unroll
        for (int j = 0; j < kLaneLoads; ++j) raw[j] = next[j], scale[j] = next_scale[j];
      } else {
        load(step + 1, raw, scale);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < NR; ++r)
      if (r < n) wave_max[wave][r] = best[r];
  }
  __syncthreads();
  if (threadIdx.x < n) {
    float m = -INFINITY;
    for (int w = 0; w < 8; ++w) m = fmaxf(m, wave_max[w][threadIdx.x]);
    maxima[(size_t)threadIdx.x * (V / 128) + blockIdx.x] = m;
  }
}

__device__ __forceinline__ prefill::H16 DraftQ2Unpack16(uint32_t w, _Float16 sc) {
  typedef _Float16 H2 __attribute__((ext_vector_type(2)));
  const H2 bias = {(_Float16)1024.f, (_Float16)1024.f};
  const H2 center = {(_Float16)1.5f, (_Float16)1.5f};
  const H2 sc2 = {sc, sc};
  prefill::H16 out;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    const uint32_t raw = ((w >> (jj * 2)) & 0x00030003u) | 0x64006400u;
    const H2 v = ((__builtin_bit_cast(H2, raw) - bias) - center) * sc2;
    out[jj * 2 + 0] = v[0];
    out[jj * 2 + 1] = v[1];
  }
  return out;
}

// Fast coalesced vector-dot 2-bit coarse draft head for n = 1..2 (MTP-7 single-row drafting).
// Reads the exact same 512 B tile-paired layout as DraftQ2WmmaKernel with 5..11 KiB LDS,
// 1025.5*sum_x VALU-halved unpack, non-temporal scale loads, and optional coarse logits store.
template <int NR>
__global__ void __launch_bounds__(256) DraftQ2TileVecKernel(
    const uint4* __restrict__ words_t, const __half* __restrict__ scales_t,
    const __half* __restrict__ xh, int n, int V,
    float* __restrict__ logits, float* __restrict__ maxima) {
  static_assert(NR == 1 || NR == 2);
  constexpr int L = DraftQLoads(kHidden, 2);  // 32 on Qwen4, 40 on Flash-Next
  constexpr int kLPairs = L / 2;
  constexpr int H = kHidden / 2;
  __shared__ uint32_t xs_raw[NR * H];
  __shared__ float s_xsum[NR][L];
  __shared__ float wave_max[8][NR];
  const __half2* xs = reinterpret_cast<const __half2*>(xs_raw);

  const int t = threadIdx.x;
  const int wave = t >> 5, lane = t & 31, half = lane >> 4, r16 = lane & 15;
  const int tile = blockIdx.x * 8 + wave;
  for (int i = t; i < NR * H; i += 256) {
    xs_raw[i] = i < n * H ? reinterpret_cast<const uint32_t*>(xh)[i] : 0u;
  }
  __syncthreads();

  if (t < NR * L) {
    const int r = t / L;
    const int g = t - r * L;
    float s = 0.f;
    for (int p = 0; p < 32; ++p) {
      const float2 f = __half22float2(xs[r * H + p * L + g]);
      s += f.x + f.y;
    }
    s_xsum[r][g] = 1025.5f * s;
  }
  __syncthreads();

  const size_t tile_base = (size_t)tile * kLPairs;
  static_assert((kLPairs & 1) == 0);
  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;

  const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(scales_t);
  auto load_scale = [&](size_t idx) -> float {
    const uint16_t raw = __builtin_nontemporal_load(sc16 + idx);
    return __half2float(__builtin_bit_cast(__half, raw));
  };

  uint4 q0 = LoadNT(words_t + (tile_base + 0) * 32 + lane);
  uint4 q1 = LoadNT(words_t + (tile_base + 1) * 32 + lane);
  float s0 = load_scale((tile_base + 0) * 32 + lane);
  float s1 = load_scale((tile_base + 1) * 32 + lane);
#pragma unroll 1
  for (int gp = 0; gp < kLPairs; gp += 2) {
    uint4 n0 = make_uint4(0u, 0u, 0u, 0u), n1 = make_uint4(0u, 0u, 0u, 0u);
    float ns0 = 0.f, ns1 = 0.f;
    if (gp + 2 < kLPairs) {
      n0 = LoadNT(words_t + (tile_base + gp + 2) * 32 + lane);
      n1 = LoadNT(words_t + (tile_base + gp + 3) * 32 + lane);
      ns0 = load_scale((tile_base + gp + 2) * 32 + lane);
      ns1 = load_scale((tile_base + gp + 3) * 32 + lane);
    }
    const uint4 qs[2] = {q0, q1};
    const float ss[2] = {s0, s1};
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int g = (gp + u) * 2 + half;
      const uint32_t w4[4] = {qs[u].x, qs[u].y, qs[u].z, qs[u].w};
      float part[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) part[r] = -s_xsum[r][g];
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        uint32_t ww = w4[wi];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const uint32_t raw = (ww & 0x00030003u) | 0x64006400u;
          ww >>= 2;
          const __half2 v = *reinterpret_cast<const __half2*>(&raw);
#pragma unroll
          for (int r = 0; r < NR; ++r) part[r] = Dot2(v, xs[r * H + (wi * 8 + jj) * L + g], part[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < NR; ++r) acc[r] = fmaf(part[r], ss[u], acc[r]);
    }
    q0 = n0; q1 = n1;
    s0 = ns0; s1 = ns1;
  }

  const int tok = tile * 16 + r16;
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r < n) {
      const float val = acc[r] + __shfl_xor(acc[r], 16);
      if (logits && half == 0) logits[(size_t)r * V + tok] = val;
      float mx = val;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
      if (lane == 0) wave_max[wave][r] = mx;
    }
  }
  __syncthreads();
  if (t < n) {
    float m = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, wave_max[w][t]);
    maxima[(size_t)t * (V / 128) + blockIdx.x] = m;
  }
}

// Single-pass R = 3..16 FP16 WMMA 2-bit coarse draft head (both Qwen4 kHidden=2048 and Flash-Next kHidden=2560).
// Grid: (blocks_) of 256 threads (8 waves, 16 tokens/wave = 128 tokens/block, exact 16 KiB LDS -> 4 blocks/CU).
// Reads coalesced 512 B tile-paired words [(tile * (L/2) + gp) * 32 + lane] via LoadNT + __shfl_xor(16),
// lifting 98K head bandwidth from ~93 GB/s VALU to ~220+ GB/s and scoring n = 1..16 rows in one DRAM pass.
__global__ void __launch_bounds__(256) DraftQ2WmmaKernel(
    const uint4* __restrict__ words_t, const __half* __restrict__ scales_t,
    const __half* __restrict__ xh, int n, int V,
    float* __restrict__ logits, float* __restrict__ maxima) {
  constexpr int L = DraftQLoads(kHidden, 2);  // 32 on Qwen4, 40 on Flash-Next
  constexpr int kLPairs = L / 2;
  constexpr int kChunks = L / 8;              // 4 on Qwen4, 5 on Flash-Next (512 elements/chunk)
  static_assert(L % 8 == 0 && kDraftQMaxRows == 16);

  __shared__ __align__(16) _Float16 xs[16][512];  // exact 16,384 B LDS

  const int t = threadIdx.x;
  const int wave = t >> 5, lane = t & 31, half = lane >> 4, row = lane & 15;
  const int tile = blockIdx.x * 8 + wave;
  const int r_sw = row & 7;
  const bool live_a = row < n;
  const int g_local_st = t & 7;
  const int q_st = t >> 3;  // 0..31
  const int dst_e = g_local_st * 64 + 2 * q_st;
  const int st_c8 = dst_e >> 3;
  const int st_sub2 = (dst_e >> 1) & 3;
  typedef unsigned U4 __attribute__((ext_vector_type(4)));

  auto split_pair = [&](uint4 qpair, uint4& qa, uint4& qb) {
    const uint4 peer = make_uint4(__shfl_xor(qpair.x, 16), __shfl_xor(qpair.y, 16),
                                  __shfl_xor(qpair.z, 16), __shfl_xor(qpair.w, 16));
    qa = half ? peer : qpair;
    qb = half ? qpair : peer;
  };
  auto split_scale = [&](_Float16 s, _Float16& sa, _Float16& sb) {
    const uint16_t raw = __builtin_bit_cast(uint16_t, s);
    const uint16_t p = static_cast<uint16_t>(__shfl_xor(static_cast<uint32_t>(raw), 16));
    const _Float16 peer = __builtin_bit_cast(_Float16, p);
    sa = half ? peer : s;
    sb = half ? s : peer;
  };

  prefill::F8 acc = {};
  const size_t tile_base = (size_t)tile * kLPairs;

#pragma unroll 1
  for (int ch = 0; ch < kChunks; ++ch) {
    const int gp0 = ch * 4;
    uint4 q_cur = LoadNT(words_t + (tile_base + gp0) * 32 + lane);
    _Float16 s_cur = static_cast<_Float16>(scales_t[(tile_base + gp0) * 32 + lane]);

    if (ch > 0) __syncthreads();
    const int g_st = ch * 8 + g_local_st;
    const int pair_idx = q_st * L + g_st;
#pragma unroll 1
    for (int r = 0; r < n; ++r) {
      const uint32_t h2 = reinterpret_cast<const uint32_t*>(xh + (size_t)r * kHidden)[pair_idx];
      *reinterpret_cast<uint32_t*>(&xs[r][(st_c8 ^ (r & 7)) * 8 + st_sub2 * 2]) = h2;
    }
    __syncthreads();

#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
      uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
      _Float16 s_nxt = (_Float16)0.f;
      if (p + 1 < 4) {
        q_nxt = LoadNT(words_t + (tile_base + gp0 + p + 1) * 32 + lane);
        s_nxt = static_cast<_Float16>(scales_t[(tile_base + gp0 + p + 1) * 32 + lane]);
      }
      uint4 wa, wb;
      _Float16 sa, sb;
      split_pair(q_cur, wa, wb);
      split_scale(s_cur, sa, sb);
      const uint32_t words8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
      for (int idx = 0; idx < 8; ++idx) {
        const int gl = p * 2 + (idx >> 2);
        const int wi = idx & 3;
        const prefill::H16 bw = DraftQ2Unpack16(words8[idx], idx < 4 ? sa : sb);
        prefill::H16 af = {};
        if (live_a) {
          const int c0 = gl * 8 + wi * 2;
          U4* ap = reinterpret_cast<U4*>(&af);
          ap[0] = *reinterpret_cast<const U4*>(&xs[row][(c0 ^ r_sw) * 8]);
          ap[1] = *reinterpret_cast<const U4*>(&xs[row][((c0 + 1) ^ r_sw) * 8]);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bw, acc);
        __builtin_amdgcn_sched_barrier(0);
      }
      q_cur = q_nxt;
      s_cur = s_nxt;
    }
  }

  // Write logits and reduce per-row maximum across the 16 tokens of this wave.
  __syncthreads();
  float* wave_max = reinterpret_cast<float*>(&xs[0][0]);  // [8][16] = 512 B <= 16 KiB
  const int tok = blockIdx.x * 128 + wave * 16 + row;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = prefill::FragmentRow(z);
    if (r < n) {
      const float val = acc[z];
      if (logits) logits[(size_t)r * V + tok] = val;
      float mx = val;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
      if (row == 0) wave_max[wave * 16 + r] = mx;
    }
  }
  __syncthreads();
  if (t < n) {
    float m = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, wave_max[w * 16 + t]);
    maxima[(size_t)t * (V / 128) + blockIdx.x] = m;
  }
}

// Grid (n): selects the kDraftQBlocks best head blocks per row once (exact DraftQBefore order).
__global__ void __launch_bounds__(256) DraftQSelectTopBKernel(const float* __restrict__ maxima, int blocks,
                                                              int* __restrict__ chosen) {
  __shared__ float m[kDraftQMaxBlocks];
  __shared__ unsigned char taken[kDraftQMaxBlocks];
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
    m[i] = maxima[(size_t)r * blocks + i];
    taken[i] = 0;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    for (int slot = 0; slot < kDraftQBlocks; ++slot) {
      float bv = -INFINITY;
      int bi = -1;
      for (int j = lane; j < blocks; j += 32)
        if (!taken[j] && (bi < 0 || DraftQBefore(m[j], j, bv, bi))) bv = m[j], bi = j;
#pragma unroll
      for (int k = 1; k < 32; k <<= 1) {
        const float ov = __shfl_xor(bv, k);
        const int oi = __shfl_xor(bi, k);
        if (oi >= 0 && (bi < 0 || DraftQBefore(ov, oi, bv, bi))) bv = ov, bi = oi;
      }
      if (lane == 0) {
        chosen[r * kDraftQBlocks + slot] = bi;
        if (bi >= 0) taken[bi] = 1;
      }
      __builtin_amdgcn_wave_barrier();
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    }
  }
}

// Grid (kDraftQSplits, kDraftQBlocks, n): split s of the slot-th best block of row r, from the engine-order block
// head (`base`: tiles, I, K; xh = row 0). Reads preselected chosen[r * kDraftQBlocks + slot].
template <int K>
__global__ void __launch_bounds__(256) DraftQRescoreKernel(LinJob base, const int* __restrict__ chosen,
                                                           float* __restrict__ partial) {
  __shared__ uint32_t xs[(kHidden / 16 / kDraftQSplits) * 8];
  const int s = blockIdx.x, slot = blockIdx.y, r = blockIdx.z;
  const int block = chosen[r * kDraftQBlocks + slot];
  if (block < 0) return;
  LinJob job = base;
  job.tiles = base.tiles + (size_t)block * 128 * base.I * K / 32;
  job.xh = base.xh + (size_t)r * base.I;
  job.partial = partial + (size_t)(r * kDraftQBlocks + slot) * kDraftQSplits * 128;
  job.O = 128;
  job.S = kDraftQSplits;
  job.R = 1;
  job.cache_policy = 0;
  LinGemvBody<K, 1>(job, GemvItem{0, s, 0, 8}, xs, false);
}

// One workgroup per row r, one wave per rescored block: LinOutBlock's arithmetic (fixed split order, Wht128,
// kHadNorm * svh), optional scatter into logits[r * V + block * 128 + c], compact rescored[(r * kDraftQBlocks + wave) * 128],
// vocab block mapping into chosen_vocab, and DraftChoiceKernel's top-2 rule over the recomputed logits.
template <bool kNeedChoice = true>
__global__ void __launch_bounds__(256) DraftQChoiceKernel(const float* __restrict__ partial, const int* __restrict__ chosen,
                                                          const __half* __restrict__ svh, const int* __restrict__ ids,
                                                          int V, float* __restrict__ logits,
                                                          float* __restrict__ rescored, int* __restrict__ chosen_vocab,
                                                          DraftChoice* out) {
  static_assert(kDraftQBlocks == 8);
  __shared__ float best[8], second[8];
  __shared__ int tokens[8];
  const int r = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int block = chosen[r * kDraftQBlocks + wave];
  if (lane == 0 && chosen_vocab) chosen_vocab[r * kDraftQBlocks + wave] = (block >= 0) ? ids[block] : -1;
  float b = -INFINITY, s = -INFINITY;
  int id = 0;
  if (block >= 0) {
    const float* p = partial + (size_t)(r * kDraftQBlocks + wave) * kDraftQSplits * 128 + lane * 4;
    float sum[4], v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] = 0.f;
    for (int k = 0; k < kDraftQSplits; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i) sum[i] += p[k * 128 + i];
    __half scale[4];
    LinScaleLane(svh, block * 128 + lane * 4, scale);
    LinOutLane(sum, scale, v);  // LinOutBlock's split sum, Wht128 and kHadNorm * svh (0 + sum adds nothing)
    float* res_dst = rescored ? (rescored + (size_t)(r * kDraftQBlocks + wave) * 128 + lane * 4) : nullptr;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = block * 128 + lane * 4 + i;
      if (logits) logits[(size_t)r * V + c] = v[i];
      if (res_dst) res_dst[i] = v[i];
      if constexpr (kNeedChoice) {
        const int token = ids[block] * 128 + lane * 4 + i;
        if (v[i] > b || (v[i] == b && token < id)) {
          s = b;
          b = v[i];
          id = token;
        } else {
          s = fmaxf(s, v[i]);
        }
      }
    }
  }
  if constexpr (!kNeedChoice) return;
#pragma unroll
  for (int k = 1; k < 32; k <<= 1) {
    const float ob = __shfl_xor(b, k), os = __shfl_xor(s, k);
    const int oi = __shfl_xor(id, k);
    if (ob > b || (ob == b && oi < id)) {
      s = fmaxf(b, os);
      b = ob;
      id = oi;
    } else {
      s = fmaxf(s, ob);
    }
  }
  if (lane == 0) {
    best[wave] = b;
    second[wave] = s;
    tokens[wave] = id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    b = best[0];
    s = second[0];
    id = tokens[0];
    for (int w = 1; w < 8; ++w) {
      if (best[w] > b || (best[w] == b && tokens[w] < id)) {
        s = fmaxf(b, second[w]);
        b = best[w];
        id = tokens[w];
      } else {
        s = fmaxf(s, best[w]);
      }
    }
    out[r] = {id, b - s};
  }
}

// The low-bit copy of a block draft head and its scratch. Built once at load from the full EXL3 head (`head`, any
// tile order); `weights` is the engine-order block head (BlockDraftHead::Weights()) that the rescoring reads.
class DraftQuantHead {
 public:
  template <typename Linear>
  DraftQuantHead(const Linear& head, const Linear& weights, const std::vector<int>& blocks, int bits,
                 int cap_blocks = 0, bool use_wmma = false)
      : bits_(bits), blocks_((int)blocks.size()),
        cap_blocks_(cap_blocks > (int)blocks.size() ? std::min(cap_blocks, kDraftQMaxBlocks) : (int)blocks.size()),
        V_((int)blocks.size() * 128), K_(weights.K),
        wmma_q2_(use_wmma && bits == 2),
        tiles_(weights.tiles), svh_(weights.svh) {
#ifdef QWEN4_MODEL_TARGET
    const bool ok_k = (K_ >= 3 && K_ <= 8);
#else
    const bool ok_k = (K_ == 5 || K_ == 6 || K_ == 8);
#endif
    if ((bits != 4 && bits != 2) || head.I != kHidden || weights.I != kHidden || !ok_k ||
        head.K != K_ || blocks_ < 1 || cap_blocks_ > kDraftQMaxBlocks || weights.O != V_ || weights.front_s) {
      std::fprintf(stderr, "low-bit draft head needs a %d-input K%s block head of 1..%d blocks\n",
                   kHidden,
#ifdef QWEN4_MODEL_TARGET
                   "3..8",
#else
                   "5, K6, or K8",
#endif
                   kDraftQMaxBlocks);
      std::exit(2);
    }
    const int wpr = DraftQWords(kHidden, bits), ng = DraftQScales(kHidden, bits);
    HIP_OK(hipMalloc(&words_, (size_t)cap_blocks_ * 128 * wpr * sizeof(uint32_t)));
    HIP_OK(hipMalloc(&scales_, (size_t)cap_blocks_ * 128 * ng * sizeof(__half)));
    HIP_OK(hipMalloc(&maxima_, (size_t)kDraftQMaxRows * cap_blocks_ * sizeof(float)));
    HIP_OK(hipMalloc(&chosen_, (size_t)kDraftQMaxRows * kDraftQBlocks * sizeof(int)));
    HIP_OK(hipMalloc(&chosen_vocab_, (size_t)kDraftQMaxRows * kDraftQBlocks * sizeof(int)));
    HIP_OK(hipMalloc(&rescored_, (size_t)kDraftQMaxRows * kDraftQBlocks * 128 * sizeof(float)));
    HIP_OK(hipMalloc(&partial_, (size_t)kDraftQMaxRows * kDraftQBlocks * kDraftQSplits * 128 * sizeof(float)));
    QuantizeAndUpload(head, blocks.data(), blocks_, 0);
  }
  ~DraftQuantHead() {
    for (void* p : {(void*)words_, (void*)scales_, (void*)maxima_, (void*)chosen_,
                    (void*)chosen_vocab_, (void*)rescored_, (void*)partial_})
      if (p) HIP_OK_CLEANUP(hipFree(p));
  }
  DraftQuantHead(const DraftQuantHead&) = delete;
  DraftQuantHead& operator=(const DraftQuantHead&) = delete;

  template <typename Linear>
  bool AppendBlocks(const Linear& head, const int* new_blocks, int added) {
    if (added <= 0) return true;
    if (blocks_ + added > cap_blocks_) return false;
    QuantizeAndUpload(head, new_blocks, added, blocks_);
    blocks_ += added;
    V_ = blocks_ * 128;
    return true;
  }

  // Scores n rows (1..kMaxStreams) of the transformed input xh ([n][kHidden] fp16, the block head group's xh):
  // logits [n][Vocabulary()] (coarse, the rescored blocks exact) and one choice per row. ids: draft_blocks_.
  // For n > kDraftQMaxRows (8), chunks on the same stream with zero host sync and zero extra kernel scratch.
  void Score(const __half* xh, int n, float* logits, const int* ids, DraftChoice* choice, hipStream_t stream = nullptr) const {
    if (n < 1 || n > kMaxStreams) std::abort();
    for (int r0 = 0; r0 < n; r0 += kDraftQMaxRows) {
      const int chunk = std::min(kDraftQMaxRows, n - r0);
      const __half* xh_c = xh + (size_t)r0 * kHidden;
      float* log_c = logits ? (logits + (size_t)r0 * V_) : nullptr;
      DraftChoice* ch_c = choice ? choice + r0 : nullptr;
      Coarse(xh_c, chunk, log_c, stream);
      Rescore(xh_c, chunk, stream);
      Choose(chunk, log_c, ids, ch_c, stream);
    }
  }
  // The three passes of Score, public for the stage times of tests/draft_quant_test.hip.
  void Rescore(const __half* xh, int n, hipStream_t stream = nullptr) const {
    DraftQSelectTopBKernel<<<n, 256, 0, stream>>>(maxima_, blocks_, chosen_);
    LinJob base{};
    base.tiles = tiles_;
    base.xh = const_cast<__half*>(xh);
    base.I = kHidden;
    base.K = K_;
    const dim3 grid(kDraftQSplits, kDraftQBlocks, n);
    if (K_ == 8) DraftQRescoreKernel<8><<<grid, 256, 0, stream>>>(base, chosen_, partial_);
#ifdef QWEN4_MODEL_TARGET
    else if (K_ == 7) DraftQRescoreKernel<7><<<grid, 256, 0, stream>>>(base, chosen_, partial_);
    else if (K_ == 4) DraftQRescoreKernel<4><<<grid, 256, 0, stream>>>(base, chosen_, partial_);
    else if (K_ == 3) DraftQRescoreKernel<3><<<grid, 256, 0, stream>>>(base, chosen_, partial_);
#endif
    else if (K_ == 6) DraftQRescoreKernel<6><<<grid, 256, 0, stream>>>(base, chosen_, partial_);
    else if (K_ == 5) DraftQRescoreKernel<5><<<grid, 256, 0, stream>>>(base, chosen_, partial_);
    else std::abort();
  }
  void Choose(int n, float* logits, const int* ids, DraftChoice* choice, hipStream_t stream = nullptr) const {
    if (choice)
      DraftQChoiceKernel<true><<<n, 256, 0, stream>>>(partial_, chosen_, svh_, ids, V_, logits, rescored_, chosen_vocab_,
                                                      choice);
    else
      DraftQChoiceKernel<false><<<n, 256, 0, stream>>>(partial_, chosen_, svh_, ids, V_, logits, rescored_,
                                                       chosen_vocab_, nullptr);
  }
  // The coarse pass alone (DraftQGemvKernel): logits and block maxima of n rows.
  void Coarse(const __half* xh, int n, float* logits, hipStream_t stream = nullptr) const {
    if (bits_ == 4) Launch<4>(xh, n, logits, stream);
    else Launch<2>(xh, n, logits, stream);
  }
  int Vocabulary() const { return V_; }
  int Bits() const { return bits_; }
  // The last Score's rescored head blocks [n][kDraftQBlocks], vocab block IDs, compact rescored logits, and maxima.
  const int* Chosen() const { return chosen_; }
  const int* ChosenVocab() const { return chosen_vocab_; }
  const float* Rescored() const { return rescored_; }
  const float* Maxima() const { return maxima_; }
  // Device bytes of the low-bit copy (words and scales), as the load line prints them.
  size_t Bytes() const {
    return (size_t)V_ * (DraftQWords(kHidden, bits_) * sizeof(uint32_t) + DraftQScales(kHidden, bits_) * sizeof(_Float16));
  }

 private:
  template <typename Linear>
  void QuantizeAndUpload(const Linear& head, const int* block_ids, int nblocks, int dst_block0) {
    const int wpr = DraftQWords(kHidden, bits_), ng = DraftQScales(kHidden, bits_);
    const size_t n_rows = (size_t)nblocks * 128;
    std::vector<uint32_t> words(n_rows * wpr);
    std::vector<_Float16> scales(n_rows * ng);
    constexpr int kChunk = 32;  // blocks per decode pass: 21 MB of fp16 rows
    const int alloc_chunk = std::min(kChunk, nblocks);
    __half* dense;
    int* ids;
    HIP_OK(hipMalloc(&dense, (size_t)alloc_chunk * 128 * kHidden * sizeof(__half)));
    HIP_OK(hipMalloc(&ids, (size_t)alloc_chunk * sizeof(int)));
    std::vector<_Float16> host((size_t)alloc_chunk * 128 * kHidden);
    const int threads = std::clamp((int)std::thread::hardware_concurrency(), 1, 16);
    for (int c0 = 0; c0 < nblocks; c0 += alloc_chunk) {
      const int count = std::min(alloc_chunk, nblocks - c0);
      HIP_OK(hipMemcpy(ids, block_ids + c0, (size_t)count * sizeof(int), hipMemcpyHostToDevice));
      LaunchExl3DenseRows(K_, count, head.tiles, head.svh, ids, kHidden, head.O, head.front_s, dense);
      HIP_OK(hipGetLastError());
      HIP_OK(hipMemcpy(host.data(), dense, (size_t)count * 128 * kHidden * sizeof(__half), hipMemcpyDeviceToHost));
      const int rows = count * 128;
      std::vector<std::thread> pool;
      for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
          std::vector<float> w(kHidden);
          for (int i = t; i < rows; i += threads) {
            for (int e = 0; e < kHidden; ++e) w[e] = float(host[(size_t)i * kHidden + e]);
            const size_t row = (size_t)c0 * 128 + i;
            DraftQuantRow(w.data(), kHidden, bits_, words.data() + row * wpr, scales.data() + row * ng);
          }
        });
      for (auto& thread : pool) thread.join();
    }
    HIP_OK(hipFree(dense));
    HIP_OK(hipFree(ids));
    const size_t dst_row = (size_t)dst_block0 * 128;
    if (wmma_q2_) {
      // Reorder into coalesced 512 B WMMA tile-pairs: [tile][gp][lane 0..15=g0, 16..31=g1].
      const int L = DraftQLoads(kHidden, 2);
      const int LP = L / 2;
      const size_t n_tiles = n_rows / 16;
      std::vector<uint32_t> wt(n_rows * wpr);
      std::vector<_Float16> st(n_rows * ng);
      for (size_t tile = 0; tile < n_tiles; ++tile) {
        for (int gp = 0; gp < LP; ++gp) {
          for (int r16 = 0; r16 < 16; ++r16) {
            const size_t src_row = tile * 16 + r16;
            const size_t dst_g0 = (tile * LP + gp) * 32 + r16;
            const size_t dst_g1 = dst_g0 + 16;
            for (int k = 0; k < 4; ++k) {
              wt[dst_g0 * 4 + k] = words[(src_row * L + gp * 2 + 0) * 4 + k];
              wt[dst_g1 * 4 + k] = words[(src_row * L + gp * 2 + 1) * 4 + k];
            }
            st[dst_g0] = scales[src_row * L + gp * 2 + 0];
            st[dst_g1] = scales[src_row * L + gp * 2 + 1];
          }
        }
      }
      HIP_OK(hipMemcpy(words_ + dst_row * wpr, wt.data(), wt.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(scales_ + dst_row * ng, st.data(), st.size() * sizeof(_Float16), hipMemcpyHostToDevice));
    } else {
      HIP_OK(hipMemcpy(words_ + dst_row * wpr, words.data(), words.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(scales_ + dst_row * ng, scales.data(), scales.size() * sizeof(_Float16), hipMemcpyHostToDevice));
    }
  }

  template <int BITS>
  void Launch(const __half* xh, int n, float* logits, hipStream_t stream) const {
    const auto* w = reinterpret_cast<const uint4*>(words_);
    if constexpr (BITS == 2) {
      if (wmma_q2_) {
        for (int r0 = 0; r0 < n; r0 += kDraftQMaxRows) {
          const int cn = std::min(kDraftQMaxRows, n - r0);
          const __half* xh_c = xh + (size_t)r0 * kHidden;
          float* log_c = logits ? (logits + (size_t)r0 * V_) : nullptr;
          float* max_c = maxima_ + (size_t)r0 * blocks_;
          if (cn == 1) {
            DraftQ2TileVecKernel<1><<<blocks_, 256, 0, stream>>>(w, scales_, xh_c, cn, V_, log_c, max_c);
          } else if (cn == 2) {
            DraftQ2TileVecKernel<2><<<blocks_, 256, 0, stream>>>(w, scales_, xh_c, cn, V_, log_c, max_c);
          } else {
            DraftQ2WmmaKernel<<<blocks_, 256, 0, stream>>>(w, scales_, xh_c, cn, V_, log_c, max_c);
          }
        }
        return;
      }
    }
    for (int r0 = 0; r0 < n; r0 += 8) {
      const int cn = std::min(8, n - r0);
      const __half* xh_c = xh + (size_t)r0 * kHidden;
      float* log_c = logits ? (logits + (size_t)r0 * V_) : nullptr;
      float* max_c = maxima_ + (size_t)r0 * blocks_;
      const int rows = cn <= 1 ? 1 : cn <= 2 ? 2 : cn <= 4 ? 4 : 8;
      const size_t lds = (size_t)rows * kHidden * sizeof(__half);
      if (rows == 1) DraftQGemvKernel<BITS, 1><<<blocks_, 256, lds, stream>>>(w, scales_, xh_c, cn, V_, log_c, max_c);
      else if (rows == 2) DraftQGemvKernel<BITS, 2><<<blocks_, 256, lds, stream>>>(w, scales_, xh_c, cn, V_, log_c, max_c);
      else if (rows == 4) DraftQGemvKernel<BITS, 4><<<blocks_, 256, lds, stream>>>(w, scales_, xh_c, cn, V_, log_c, max_c);
      else DraftQGemvKernel<BITS, 8><<<blocks_, 256, lds, stream>>>(w, scales_, xh_c, cn, V_, log_c, max_c);
    }
  }

  int bits_, blocks_, cap_blocks_, V_, K_;
  bool wmma_q2_ = false;
  const uint32_t* tiles_;
  const __half* svh_;
  uint32_t* words_ = nullptr;
  __half* scales_ = nullptr;
  float* maxima_ = nullptr;
  int* chosen_ = nullptr;
  int* chosen_vocab_ = nullptr;
  float* rescored_ = nullptr;
  float* partial_ = nullptr;
};

}  // namespace crucible
