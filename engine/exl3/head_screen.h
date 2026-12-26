// GPU-quantized 2-bit front-ordered EXL3 lm_head screen + sparse exact EXL3 block-128 rescore.
// Lives inside engine/exl3/ to preserve the EXL3 format seam (Wht128 and svh stay in engine/exl3/).
// Off unconditionally under CRUCIBLE_EXACT=1, LoRA, grammar, logprobs, unrestricted top_k=0, or tight UMA.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "head_screen_policy.h"
#include "head_screen_confidence.h"
#include "../gfx1151/common.h"

#if !defined(MODULAR_BUILD) || defined(MODULAR_HEAD_SCREEN_TU)
#include "../gfx1151/prefill_wmma.h"
#include "exl3.h"
#include "front_order.h"
#endif

namespace crucible {

// Inkling keeps its K6 head in engine order. The physical stride includes 1,030 padding rows.
inline constexpr int kHeadScreenDimInkling2 = 36 * kHeadScreenGroupSize;
inline constexpr int kHeadScreenInkling2Tokens = 200058;
inline constexpr int kHeadScreenInkling2Stride = 201088;

constexpr bool HeadScreenSupportsEngineOrder(int I, int O, int K) {
  return I == kHeadScreenDimInkling2 && O == kHeadScreenInkling2Stride && K == 6;
}

// Modular launch wrappers (implemented in engine/exl3/head_screen_tu.hip when MODULAR_BUILD=1).
#if defined(MODULAR_BUILD) && !defined(MODULAR_HEAD_SCREEN_TU)
void LaunchBuildHeadScreenQ2(int K, const uint32_t* tiles, const __half* svh, int I, int O, int front_s,
                             uint4* words_t, __half* scales_t, hipStream_t stream = nullptr, float* blk_mse = nullptr);
void LaunchHeadScreenConfidence(const float* src, const __half* suh, __half* xh, const uint4* words,
                                const __half* scales, int R, int O, float* maxima, HeadScreenStats stats,
                                hipStream_t stream);
void LaunchHeadScreenQ2Coarse(int I, const uint4* words_t, const __half* scales_t, const __half* xh,
                              int R, int O, float* maxima, hipStream_t stream = nullptr);
void LaunchHeadScreenSelectTopB(const float* maxima, int n_blocks, int top_b, int R, int* chosen,
                                hipStream_t stream = nullptr);
void LaunchHeadScreenSparseRescore(int K, int I, const uint32_t* tiles, const __half* svh, const __half* xh,
                                   const int* chosen, int top_b, int R, int O,
                                   float* partial, unsigned* done, float* rescored, hipStream_t stream = nullptr);
void LaunchHeadScreenArgmax(const float* rescored, const int* chosen, int top_b, int R, int O, int* out_ids,
                            hipStream_t stream = nullptr);
void LaunchHeadScreenLinIn(const float* src, const __half* suh, __half* xh, int I, int R,
                           hipStream_t stream = nullptr);
#else

// Exact EXL3 input transform for R rows: xh[r] = fp16(WHT128(fp16(fp16(src[r]) * suh)) * kHadNorm).
// Empty argument packs keep the original kernel descriptors when confidence is off.
template <bool Conf = false, class... Extra>
__global__ void __launch_bounds__(Conf ? 512 : 256) HeadScreenLinInKernel(
    const float* __restrict__ src, const __half* __restrict__ suh, __half* __restrict__ xh, int I, int R,
    Extra... extra) {
  static_assert(sizeof...(Extra) == int(Conf));
  float* x_norm_sq{extra...};
  const int blocks = I >> 7;
  const int w = static_cast<int>(blockIdx.x) * (Conf ? 16 : 8) + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= R * blocks) return;
  const int r = w / blocks;
  const int blk = w - r * blocks;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int c0 = blk * 128 + lane * 4;
  const float* s = src + static_cast<size_t>(r) * I + c0;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = RoundH(RoundH(s[i]) * __half2float(suh[c0 + i]));
  Wht128(v);
  __half* d = xh + static_cast<size_t>(r) * I + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = __float2half(v[i] * kHadNorm);
  if constexpr (Conf) {
    // One workgroup per Qwen4 row. Use the actual rounded input to the Q2 dot.
    __shared__ float norms[16];
    float sq = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) sq = fmaf(float(d[i]), float(d[i]), sq);
    sq = deepconf::Sum32(sq);
    if (!lane) norms[blk] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
      const float sum = deepconf::Sum32(lane < 16 ? norms[lane] : 0.0f);
      if (!lane) x_norm_sq[r] = sum;
    }
  }
}

// GPU load-time 2-bit quantizer directly from front-ordered EXL3 tiles into front-ordered tile-paired layout
// [gp][tile][half*16 + r16]. No host weight matrix, 32 KiB LDS, ~62 ms on V=248,320 H=2048.
template <int K, bool Conf = false, class... Extra>
__global__ void __launch_bounds__(256) BuildHeadScreenQ2Kernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ svh,
    int I, int O, int front_s, uint4* __restrict__ out_words_t, __half* __restrict__ out_scales_t,
    Extra... extra) {
  static_assert(sizeof...(Extra) == int(Conf));
  float* blk_mse{extra...};
  constexpr int T = 8 * K;
  const int A = I >> 4;
  const int B = O >> 4;
  const int L = I >> 6;
  const size_t n_tiles = static_cast<size_t>(B);
  __shared__ float s_mat[128][64];  // 32 KiB FP32 LDS

  const int g = static_cast<int>(blockIdx.x);
  if (g * 128 >= O) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int q = lane & 3;
  const int sub_row = lane >> 2;
  const LaneWindow<K> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % T, d2 = (win.d0 + 2) % T;
  const int b = g * 8 + wave;

  float svh_lane[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    svh_lane[i] = kHadNorm * __half2float(svh[g * 128 + lane * 4 + i]);
  }

  float error_sum = 0;
  for (int grp = 0; grp < L; ++grp) {
    for (int da = 0; da < 4; ++da) {
      const int a = grp * 4 + da;
      const size_t tidx = front_s ? FrontTile(b, a, A, B, front_s) : static_cast<size_t>(b) * A + a;
      const uint32_t* tp = tiles + tidx * T;
      __half2 P[4];
      DecodeLane<K, kMulTrue16>(tp[d0], tp[d1], tp[d2], win.shift, P);
      const float2 f0 = __half22float2(P[0]);
      const float2 f1 = __half22float2(P[1]);
      const float2 f2 = __half22float2(P[2]);
      const float2 f3 = __half22float2(P[3]);
      const int r0 = wave * 16 + sub_row;
      const int c0 = da * 16 + q * 2;
      s_mat[r0][c0] = f0.x;
      s_mat[r0][c0 + 1] = f0.y;
      s_mat[r0][c0 + 8] = f1.x;
      s_mat[r0][c0 + 9] = f1.y;
      s_mat[r0 + 8][c0] = f2.x;
      s_mat[r0 + 8][c0 + 1] = f2.y;
      s_mat[r0 + 8][c0 + 8] = f3.x;
      s_mat[r0 + 8][c0 + 9] = f3.y;
    }
    __syncthreads();

    for (int ck = 0; ck < 8; ++ck) {
      const int col = wave * 8 + ck;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = s_mat[lane * 4 + i][col];
      Wht128(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) s_mat[lane * 4 + i][col] = v[i] * svh_lane[i];
    }
    __syncthreads();

    if (tid < 128) {
      float amax = 0.0f;
      for (int c = 0; c < 64; ++c) amax = fmaxf(amax, fabsf(s_mat[tid][c]));
      float best_s = 0.0f;
      float best_err = INFINITY;
      if (amax > 0.0f && isfinite(amax)) {
        for (int k = 0; k < 16; ++k) {
          const float s = __half2float(__float2half(amax / 1.5f * (1.0f - 0.03f * static_cast<float>(k))));
          if (!(s > 0.0f)) continue;
          const float inv_s = 1.0f / s;
          float err = 0.0f;
          for (int c = 0; c < 64; ++c) {
            const float xv = s_mat[tid][c];
            const float qv = fminf(fmaxf(rintf(xv * inv_s + 1.5f), 0.0f), 3.0f);
            const float d = xv - (qv - 1.5f) * s;
            err = fmaf(d, d, err);
          }
          if (err < best_err) {
            best_err = err;
            best_s = s;
          }
        }
      }
      uint32_t w4[4] = {0u, 0u, 0u, 0u};
      const float inv_best = best_s > 0.0f ? (1.0f / best_s) : 0.0f;
      for (int c = 0; c < 64; ++c) {
        const uint32_t qv = best_s > 0.0f
                                ? static_cast<uint32_t>(fminf(fmaxf(rintf(s_mat[tid][c] * inv_best + 1.5f), 0.0f), 3.0f))
                                : 2u;
        const int pair = c >> 1;
        const int wi = pair >> 3;
        const int jj = pair & 7;
        const int sh = (c & 1) * 16 + jj * 2;
        w4[wi] |= qv << sh;
      }
      const int tile = g * 8 + (tid >> 4);
      const int r16 = tid & 15;
      const int gp = grp >> 1;
      const int half = grp & 1;
      const size_t dst = (static_cast<size_t>(gp) * n_tiles + static_cast<size_t>(tile)) * 32u + half * 16 + r16;
      out_words_t[dst] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
      out_scales_t[dst] = __float2half(best_s);
      if constexpr (Conf) {
        // All candidate scales can round to zero. The reconstruction is then zero, not infinite error.
        if (best_s == 0.0f) {
          best_err = 0.0f;
          for (int c = 0; c < 64; ++c) best_err = fmaf(s_mat[tid][c], s_mat[tid][c], best_err);
        }
        error_sum += best_err;
      }
    }
    __syncthreads();
  }
  if constexpr (Conf) {
    // Keep the unnormalized sum over all 128 outputs. The input norm
    // and the division by 128 * H enter once in HeadScreenBlockStats.
    const float sum = deepconf::Sum32(error_sum);
    if (!lane) s_mat[0][wave] = sum;
    __syncthreads();
    if (!tid) blk_mse[g] = (s_mat[0][0] + s_mat[0][1]) + (s_mat[0][2] + s_mat[0][3]);
  }
}

// Fast front-ordered 2-bit screen GEMV for R = 1..2 (contiguous group-64, 1025.5*sum_x VALU-halved unpack).
// Achieves 221.8 GB/s cold on gfx1151 (0.645 ms on V=248,320 H=2048). SCRATCH=0.
template <int H, int NR, bool Conf = false, class... Extra>
__global__ void __launch_bounds__(256) HeadScreenQ2TileVecKernel(
    const uint4* __restrict__ words_t, const __half* __restrict__ scales_t,
    const __half* __restrict__ xh, int n, int V, float* __restrict__ maxima, Extra... extra) {
  static_assert(sizeof...(Extra) == int(Conf));
  HeadScreenStats stats{extra...};
  static_assert(NR == 1 || NR == 2);
  constexpr int L = H / 64;
  constexpr int kLPairs = L / 2;
  constexpr int H2 = H / 2;
  static_assert((kLPairs & 1) == 0);
  __shared__ uint32_t xs_raw[NR * H2];
  __shared__ float s_xsum[NR][L];
  __shared__ float wave_max[8][NR];
  const __half2* xs = reinterpret_cast<const __half2*>(xs_raw);

  const int t = static_cast<int>(threadIdx.x);
  const int wave = t >> 5, lane = t & 31, half = lane >> 4;
  const int tile = static_cast<int>(blockIdx.x) * 8 + wave;
  const size_t n_tiles = static_cast<size_t>(V >> 4);
  const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(xh);
  for (int i = t; i < NR * H2; i += 256) {
    const int r = i / H2;
    const int h2 = i - r * H2;
    const int grp = h2 >> 5;
    const int p = h2 & 31;
    xs_raw[r * H2 + p * L + grp] = (r < n) ? xh32[i] : 0u;
  }
  __syncthreads();

  if (t < NR * L) {
    const int r = t / L;
    const int grp = t - r * L;
    float s = 0.0f;
    for (int p = 0; p < 32; ++p) {
      const float2 f = __half22float2(xs[r * H2 + p * L + grp]);
      s += f.x + f.y;
    }
    s_xsum[r][grp] = 1025.5f * s;
  }
  __syncthreads();

  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

  const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(scales_t);
  auto load_scale = [&](size_t idx) -> float {
    const uint16_t raw = __builtin_nontemporal_load(sc16 + idx);
    return __half2float(__builtin_bit_cast(__half, raw));
  };

  uint4 q0 = LoadNT(words_t + (0u * n_tiles + static_cast<size_t>(tile)) * 32u + lane);
  uint4 q1 = LoadNT(words_t + (1u * n_tiles + static_cast<size_t>(tile)) * 32u + lane);
  float s0 = load_scale((0u * n_tiles + static_cast<size_t>(tile)) * 32u + lane);
  float s1 = load_scale((1u * n_tiles + static_cast<size_t>(tile)) * 32u + lane);
#pragma unroll 1
  for (int gp = 0; gp < kLPairs; gp += 2) {
    uint4 n0 = make_uint4(0u, 0u, 0u, 0u), n1 = make_uint4(0u, 0u, 0u, 0u);
    float ns0 = 0.0f, ns1 = 0.0f;
    if (gp + 2 < kLPairs) {
      const size_t i0 = (static_cast<size_t>(gp + 2) * n_tiles + static_cast<size_t>(tile)) * 32u + lane;
      const size_t i1 = (static_cast<size_t>(gp + 3) * n_tiles + static_cast<size_t>(tile)) * 32u + lane;
      n0 = LoadNT(words_t + i0);
      n1 = LoadNT(words_t + i1);
      ns0 = load_scale(i0);
      ns1 = load_scale(i1);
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
          for (int r = 0; r < NR; ++r) part[r] = Dot2(v, xs[r * H2 + (wi * 8 + jj) * L + g], part[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < NR; ++r) acc[r] = fmaf(part[r], ss[u], acc[r]);
    }
    q0 = n0;
    q1 = n1;
    s0 = ns0;
    s1 = ns1;
  }
  if constexpr (Conf) __syncthreads();  // xs_raw is now the wave summary buffer.

#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r < n) {
      const float val = acc[r] + __shfl_xor(acc[r], 16);
      if constexpr (Conf) {
        if (!half) HeadScreenHalfStats(val, r, reinterpret_cast<deepconf::Moments<float>*>(xs_raw));
        continue;
      }
      float mx = val;
      if constexpr (H == kHeadScreenDimInkling2) {
        if (tile * 16 + (lane & 15) >= kHeadScreenInkling2Tokens) mx = -INFINITY;
      }
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
      if (lane == 0) wave_max[wave][r] = mx;
    }
  }
  if constexpr (Conf) {
    HeadScreenBlockStats(reinterpret_cast<deepconf::Moments<float>*>(xs_raw), n, V >> 7, maxima, stats);
    return;
  }
  __syncthreads();
  if (t < n) {
    float m = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, wave_max[w][t]);
    maxima[static_cast<size_t>(t) * static_cast<size_t>(V >> 7) + blockIdx.x] = m;
  }
}

__device__ __forceinline__ prefill::H16 HeadScreenUnpackQ2_16(uint32_t w, _Float16 sc) {
  typedef _Float16 H2 __attribute__((ext_vector_type(2)));
  const H2 bias = {static_cast<_Float16>(1024.0f), static_cast<_Float16>(1024.0f)};
  const H2 center = {static_cast<_Float16>(1.5f), static_cast<_Float16>(1.5f)};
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

// Single-pass R = 3..16 FP16 WMMA front-ordered 2-bit screen (16 KiB LDS -> 4 WGs/CU). SCRATCH=0.
template <int H, bool Conf = false, class... Extra>
__global__ void __launch_bounds__(256) HeadScreenQ2WmmaKernel(
    const uint4* __restrict__ words_t, const __half* __restrict__ scales_t,
    const __half* __restrict__ xh, int n, int V, float* __restrict__ maxima, Extra... extra) {
  static_assert(sizeof...(Extra) == int(Conf));
  HeadScreenStats stats{extra...};
  constexpr int L = H / 64;
  // The final Inkling chunk contains four groups. Never read past the last input row or weight pair.
  constexpr int kChunks = (L + 7) / 8;
  static_assert(L % 4 == 0);
  __shared__ __align__(16) _Float16 xs[16][512];  // exact 16 KiB LDS

  const int t = static_cast<int>(threadIdx.x);
  const int wave = t >> 5, lane = t & 31, half = lane >> 4, row = lane & 15;
  const int tile = static_cast<int>(blockIdx.x) * 8 + wave;
  const size_t n_tiles = static_cast<size_t>(V >> 4);
  const int r_sw = row & 7;
  const bool live_a = row < n;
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
#pragma unroll 1
  for (int ch = 0; ch < kChunks; ++ch) {
    const int gp0 = ch * 4;
    const int pairs = L / 2 - gp0 < 4 ? L / 2 - gp0 : 4;
    const size_t idx0 = (static_cast<size_t>(gp0) * n_tiles + static_cast<size_t>(tile)) * 32u + lane;
    uint4 q_cur = LoadNT(words_t + idx0);
    _Float16 s_cur = static_cast<_Float16>(scales_t[idx0]);

    if (ch > 0) __syncthreads();
    const int c8 = t >> 2;
    const int sub2 = t & 3;
#pragma unroll 1
    for (int r = 0; r < n; ++r) {
      if (t >= pairs * 64) continue;
      const uint32_t h2 = reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(r) * H + ch * 512)[t];
      *reinterpret_cast<uint32_t*>(&xs[r][(c8 ^ (r & 7)) * 8 + sub2 * 2]) = h2;
    }
    __syncthreads();

#pragma unroll 1
    for (int p = 0; p < pairs; ++p) {
      uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
      _Float16 s_nxt = static_cast<_Float16>(0.0f);
      if (p + 1 < pairs) {
        const size_t inxt = (static_cast<size_t>(gp0 + p + 1) * n_tiles + static_cast<size_t>(tile)) * 32u + lane;
        q_nxt = LoadNT(words_t + inxt);
        s_nxt = static_cast<_Float16>(scales_t[inxt]);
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
        const prefill::H16 bw = HeadScreenUnpackQ2_16(words8[idx], idx < 4 ? sa : sb);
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

  __syncthreads();
  if constexpr (Conf) {
    auto* waves = reinterpret_cast<deepconf::Moments<float>*>(&xs[0][0]);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = prefill::FragmentRow(z);
      if (r < n) HeadScreenHalfStats(acc[z], r, waves);
    }
    HeadScreenBlockStats(waves, n, V >> 7, maxima, stats);
    return;
  }
  float* wave_max = reinterpret_cast<float*>(&xs[0][0]);
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int r = prefill::FragmentRow(z);
    if (r < n) {
      float mx = acc[z];
      if constexpr (H == kHeadScreenDimInkling2) {
        if (tile * 16 + row >= kHeadScreenInkling2Tokens) mx = -INFINITY;
      }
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
    maxima[static_cast<size_t>(t) * static_cast<size_t>(V >> 7) + blockIdx.x] = m;
  }
}

// Deterministic top-B block selector (1 workgroup per row, 256 threads). SCRATCH=0.
__global__ void __launch_bounds__(256) HeadScreenSelectTopBKernel(
    const float* __restrict__ maxima, int n_blocks, int top_b, int* __restrict__ chosen) {
  __shared__ float s_m[kHeadScreenMaxBlocks];
  __shared__ uint8_t s_used[kHeadScreenMaxBlocks];
  __shared__ float s_bv[8];
  __shared__ int s_bi[8];
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, wave = tid >> 5;
  const int nb = n_blocks < kHeadScreenMaxBlocks ? n_blocks : kHeadScreenMaxBlocks;
  for (int i = tid; i < nb; i += 256) {
    const float v = maxima[static_cast<size_t>(r) * n_blocks + i];
    s_m[i] = (v == v) ? v : -INFINITY;
    s_used[i] = 0u;
  }
  __syncthreads();
  for (int slot = 0; slot < top_b; ++slot) {
    float bv = -INFINITY;
    int bi = -1;
    for (int j = tid; j < nb; j += 256) {
      if (!s_used[j]) {
        const float v = s_m[j];
        if (bi < 0 || v > bv || (v == bv && j < bi)) {
          bv = v;
          bi = j;
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o);
      const int oi = __shfl_xor(bi, o);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_bv[wave] = bv;
      s_bi[wave] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fv = -INFINITY;
      int fi = -1;
      for (int w = 0; w < 8; ++w) {
        if (s_bi[w] >= 0 && (fi < 0 || s_bv[w] > fv || (s_bv[w] == fv && s_bi[w] < fi))) {
          fv = s_bv[w];
          fi = s_bi[w];
        }
      }
      chosen[r * top_b + slot] = fi;
      if (fi >= 0) s_used[fi] = 1u;
    }
    __syncthreads();
  }
}

// One selected engine-order block is a contiguous 128-output GEMV. Keep the full head's S=1
// accumulation order: a split sum can change the probabilities even if every selected ID matches.
__global__ void __launch_bounds__(256) HeadScreenEngineK6RescoreKernel(
    const uint32_t* tiles, const __half* svh, const __half* xh, const int* chosen, float* rescored) {
  constexpr int H = kHeadScreenDimInkling2;
  __shared__ uint32_t xs[H / 2];
  const int slot = blockIdx.y * gridDim.x + blockIdx.x;
  const int g = chosen[slot];
  if (g < 0) return;
  LinJob job{};
  job.tiles = tiles + static_cast<size_t>(g) * 8 * (H / 16) * (8 * 6);
  job.svh = svh + g * 128;
  job.xh = const_cast<__half*>(xh + blockIdx.y * H);
  job.partial = job.dst = rescored + slot * 128;
  job.I = H;
  job.O = job.ldd = 128;
  job.R = job.S = 1;
  job.epi = kEpiStore;
  LinGemvBody<6, 1, 4, false, true>(job, {0, 0, 0, 8}, xs);
  if (threadIdx.x < 32) LinWriteBlock(job, 0, 0);
}

// Sparse exact EXL3 block-128 rescore directly from front-ordered (S=1) lm_head tiles.
// Grid: (top_b, kHeadScreenSplits, R), Block: 256 threads. SCRATCH=0.
template <int K, int H>
__global__ void __launch_bounds__(256) HeadScreenSparseRescoreKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ svh, const __half* __restrict__ xh,
    const int* __restrict__ chosen, int top_b, int O,
    float* __restrict__ partial, unsigned* __restrict__ done, float* __restrict__ out_rescored) {
  constexpr int T = 8 * K;
  constexpr int A = H / 16;
  constexpr int kSplits = kHeadScreenSplits;
  constexpr int span = A / kSplits;
  static_assert(A % kSplits == 0 && (span % 4) == 0);
  __shared__ uint32_t xs[span * 8];
  __shared__ uint32_t is_last;

  const int slot = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.z);
  const int g = chosen[r * top_b + slot];
  if (g < 0 || g * 128 >= O) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const LaneWindow<K> win(lane);
  const int a0 = s * span;
  const uint32_t* xg = reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(r) * H) + a0 * 8;
  for (int i = tid; i < span * 8; i += 256) xs[i] = xg[i];
  __syncthreads();

  const int n_blocks = O >> 7;
  const int q0 = a0 >> 2;
  const size_t base_tile = (static_cast<size_t>(q0) * n_blocks + g) * 32u + wave * 4;
  const size_t chunk_stride_bytes = static_cast<size_t>(n_blocks) * 32u * T * 4u;
  const uint32_t rs_bytes = static_cast<uint32_t>(((static_cast<size_t>(span / 4 - 1) * n_blocks * 32u) + 4u) * T * 4u);
  const __amdgpu_buffer_rsrc_t rs = StreamRsrc(tiles + base_tile * T, rs_bytes);
  const int o0 = 4 * win.d0, o1 = 4 * ((win.d0 + 1) % T), o2 = 4 * ((win.d0 + 2) % T);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int a = 0; a < span; ++a) {
    const int so = static_cast<int>(static_cast<size_t>(a >> 2) * chunk_stride_bytes + static_cast<size_t>(a & 3) * T * 4u);
    const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, kCacheSlcDlc);
    const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, kCacheSlcDlc);
    const uint32_t w2 = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, kCacheSlcDlc);
    __half2 P[4];
    DecodeLane<K, kMulTrue16>(w0, w1, w2, win.shift, P);
    const uint32_t xa = xs[a * 8 + q];
    const uint32_t xb = xs[a * 8 + 4 + q];
    const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
    const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
    acc0 = Dot2(P[0], ha, acc0);
    acc0 = Dot2(P[1], hb, acc0);
    acc1 = Dot2(P[2], ha, acc1);
    acc1 = Dot2(P[3], hb, acc1);
  }
  acc0 += __shfl_xor(acc0, 1);
  acc0 += __shfl_xor(acc0, 2);
  acc1 += __shfl_xor(acc1, 1);
  acc1 += __shfl_xor(acc1, 2);

  const int done_idx = r * top_b + slot;
  float* part_slot = partial + static_cast<size_t>(done_idx) * kSplits * 128u;
  if (q == 0) {
    const int lcol = wave * 16 + (lane >> 2);
    part_slot[s * 128 + lcol] = acc0;
    part_slot[s * 128 + lcol + 8] = acc1;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const uint32_t last = (__hip_atomic_fetch_add(done + done_idx, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                           static_cast<unsigned>(kSplits - 1)) ? 1u : 0u;
    is_last = last;
    if (last) __hip_atomic_store(done + done_idx, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (is_last && wave == 0) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ss = 0; ss < kSplits; ++ss) {
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] += part_slot[ss * 128 + lane * 4 + i];
    }
    Wht128(v);
    const int c0 = g * 128 + lane * 4;
    float* dst = out_rescored + static_cast<size_t>(done_idx) * 128u + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = v[i] * kHadNorm * __half2float(svh[c0 + i]);
  }
}

// Exact argmax over rescored [top_b * 128] tokens per row; matches ArgmaxKernel nonfinite (-1) and lower-ID tie rules.
__global__ void __launch_bounds__(256) HeadScreenArgmaxKernel(
    const float* __restrict__ rescored, const int* __restrict__ chosen, int top_b, int O, int* __restrict__ out_ids) {
  __shared__ float s_v[8];
  __shared__ int s_i[8];
  __shared__ int s_bad[8];
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, wave = tid >> 5;
  const float* row = rescored + static_cast<size_t>(r) * top_b * 128u;
  float bv = -INFINITY;
  int bi = -1;
  int bad = 0;
  const int total = top_b * 128;
  for (int i = tid; i < total; i += 256) {
    const int slot = i >> 7;
    const int g = chosen[r * top_b + slot];
    if (g < 0) continue;
    const int tok = g * 128 + (i & 127);
    if (tok < O) {
      const float v = row[i];
      if (isnan(v) || v == INFINITY) {
        bad = 1;
      } else if (isfinite(v) && (bi < 0 || v > bv || (v == bv && tok < bi))) {
        bv = v;
        bi = tok;
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(bv, o);
    const int oi = __shfl_xor(bi, o);
    bad |= __shfl_xor(bad, o);
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    s_v[wave] = bv;
    s_i[wave] = bi;
    s_bad[wave] = bad;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -INFINITY;
    int fi = -1;
    int any_bad = 0;
    for (int w = 0; w < 8; ++w) {
      any_bad |= s_bad[w];
      if (s_i[w] >= 0 && (fi < 0 || s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi))) {
        fv = s_v[w];
        fi = s_i[w];
      }
    }
    out_ids[r] = any_bad ? -1 : fi;
  }
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchHeadScreenLinIn(const float* src, const __half* suh, __half* xh, int I, int R, hipStream_t stream) {
  const int waves = R * (I >> 7);
  HeadScreenLinInKernel<false><<<(waves + 7) / 8, 256, 0, stream>>>(src, suh, xh, I, R);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchHeadScreenConfidence(const float* src, const __half* suh, __half* xh, const uint4* words,
                                const __half* scales, int R, int O, float* maxima, HeadScreenStats stats,
                                hipStream_t stream) {
  constexpr int H = kHeadScreenDimQwen4;
  HeadScreenLinInKernel<true><<<R, 512, 0, stream>>>(src, suh, xh, H, R, stats.x_norm_sq);
  const int blocks = O >> 7;
  if (R == 1) HeadScreenQ2TileVecKernel<H, 1, true><<<blocks, 256, 0, stream>>>(words, scales, xh, R, O, maxima, stats);
  else if (R == 2) HeadScreenQ2TileVecKernel<H, 2, true><<<blocks, 256, 0, stream>>>(words, scales, xh, R, O, maxima, stats);
  else HeadScreenQ2WmmaKernel<H, true><<<blocks, 256, 0, stream>>>(words, scales, xh, R, O, maxima, stats);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchBuildHeadScreenQ2(int K, const uint32_t* tiles, const __half* svh, int I, int O, int front_s,
                             uint4* words_t, __half* scales_t, hipStream_t stream, float* blk_mse) {
  const int n_blocks = O >> 7;
  if (blk_mse) {
    auto launch = [&]<int Bits>() {
      BuildHeadScreenQ2Kernel<Bits, true><<<n_blocks, 256, 0, stream>>>(tiles, svh, I, O, front_s, words_t, scales_t, blk_mse);
    };
    if (K == 8) launch.template operator()<8>();
    else if (K == 7) launch.template operator()<7>();
    else if (K == 6) launch.template operator()<6>();
    else if (K == 5) launch.template operator()<5>();
    else std::abort();
    return;
  }
  if (K == 8) BuildHeadScreenQ2Kernel<8><<<n_blocks, 256, 0, stream>>>(tiles, svh, I, O, front_s, words_t, scales_t);
  else if (K == 7) BuildHeadScreenQ2Kernel<7><<<n_blocks, 256, 0, stream>>>(tiles, svh, I, O, front_s, words_t, scales_t);
  else if (K == 6) BuildHeadScreenQ2Kernel<6><<<n_blocks, 256, 0, stream>>>(tiles, svh, I, O, front_s, words_t, scales_t);
  else if (K == 5) BuildHeadScreenQ2Kernel<5><<<n_blocks, 256, 0, stream>>>(tiles, svh, I, O, front_s, words_t, scales_t);
  else std::abort();
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchHeadScreenQ2Coarse(int I, const uint4* words_t, const __half* scales_t, const __half* xh,
                              int R, int O, float* maxima, hipStream_t stream) {
  const int n_blocks = O >> 7;
  if (I == kHeadScreenDimQwen4) {
    if (R == 1) HeadScreenQ2TileVecKernel<kHeadScreenDimQwen4, 1><<<n_blocks, 256, 0, stream>>>(words_t, scales_t, xh, R, O, maxima);
    else if (R == 2) HeadScreenQ2TileVecKernel<kHeadScreenDimQwen4, 2><<<n_blocks, 256, 0, stream>>>(words_t, scales_t, xh, R, O, maxima);
    else HeadScreenQ2WmmaKernel<kHeadScreenDimQwen4><<<n_blocks, 256, 0, stream>>>(words_t, scales_t, xh, R, O, maxima);
  } else if (I == kHeadScreenDimInkling2) {
    if (R == 1) HeadScreenQ2TileVecKernel<kHeadScreenDimInkling2, 1><<<n_blocks, 256, 0, stream>>>(words_t, scales_t, xh, R, O, maxima);
    else if (R == 2) HeadScreenQ2TileVecKernel<kHeadScreenDimInkling2, 2><<<n_blocks, 256, 0, stream>>>(words_t, scales_t, xh, R, O, maxima);
    else HeadScreenQ2WmmaKernel<kHeadScreenDimInkling2><<<n_blocks, 256, 0, stream>>>(words_t, scales_t, xh, R, O, maxima);
  } else if (I == kHeadScreenDimFlashNext) {
    if (R == 1) HeadScreenQ2TileVecKernel<kHeadScreenDimFlashNext, 1><<<n_blocks, 256, 0, stream>>>(words_t, scales_t, xh, R, O, maxima);
    else if (R == 2) HeadScreenQ2TileVecKernel<kHeadScreenDimFlashNext, 2><<<n_blocks, 256, 0, stream>>>(words_t, scales_t, xh, R, O, maxima);
    else HeadScreenQ2WmmaKernel<kHeadScreenDimFlashNext><<<n_blocks, 256, 0, stream>>>(words_t, scales_t, xh, R, O, maxima);
  } else {
    std::abort();
  }
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchHeadScreenSelectTopB(const float* maxima, int n_blocks, int top_b, int R, int* chosen, hipStream_t stream) {
  HeadScreenSelectTopBKernel<<<R, 256, 0, stream>>>(maxima, n_blocks, top_b, chosen);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchHeadScreenSparseRescore(int K, int I, const uint32_t* tiles, const __half* svh, const __half* xh,
                                   const int* chosen, int top_b, int R, int O,
                                   float* partial, unsigned* done, float* rescored, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(top_b), static_cast<unsigned>(kHeadScreenSplits), static_cast<unsigned>(R));
  if (I == kHeadScreenDimQwen4) {
    if (K == 8) HeadScreenSparseRescoreKernel<8, kHeadScreenDimQwen4><<<grid, 256, 0, stream>>>(tiles, svh, xh, chosen, top_b, O, partial, done, rescored);
    else if (K == 7) HeadScreenSparseRescoreKernel<7, kHeadScreenDimQwen4><<<grid, 256, 0, stream>>>(tiles, svh, xh, chosen, top_b, O, partial, done, rescored);
    else if (K == 6) HeadScreenSparseRescoreKernel<6, kHeadScreenDimQwen4><<<grid, 256, 0, stream>>>(tiles, svh, xh, chosen, top_b, O, partial, done, rescored);
    else if (K == 5) HeadScreenSparseRescoreKernel<5, kHeadScreenDimQwen4><<<grid, 256, 0, stream>>>(tiles, svh, xh, chosen, top_b, O, partial, done, rescored);
    else std::abort();
  } else if (I == kHeadScreenDimInkling2 && K == 6) {
    HeadScreenEngineK6RescoreKernel<<<dim3(top_b, R), 256, 0, stream>>>(tiles, svh, xh, chosen, rescored);
  } else if (I == kHeadScreenDimFlashNext) {
    if (K == 8) HeadScreenSparseRescoreKernel<8, kHeadScreenDimFlashNext><<<grid, 256, 0, stream>>>(tiles, svh, xh, chosen, top_b, O, partial, done, rescored);
    else if (K == 7) HeadScreenSparseRescoreKernel<7, kHeadScreenDimFlashNext><<<grid, 256, 0, stream>>>(tiles, svh, xh, chosen, top_b, O, partial, done, rescored);
    else if (K == 6) HeadScreenSparseRescoreKernel<6, kHeadScreenDimFlashNext><<<grid, 256, 0, stream>>>(tiles, svh, xh, chosen, top_b, O, partial, done, rescored);
    else if (K == 5) HeadScreenSparseRescoreKernel<5, kHeadScreenDimFlashNext><<<grid, 256, 0, stream>>>(tiles, svh, xh, chosen, top_b, O, partial, done, rescored);
    else std::abort();
  } else {
    std::abort();
  }
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchHeadScreenArgmax(const float* rescored, const int* chosen, int top_b, int R, int O, int* out_ids,
                            hipStream_t stream) {
  HeadScreenArgmaxKernel<<<R, 256, 0, stream>>>(rescored, chosen, top_b, O, out_ids);
}
#endif

// Per-stream scratch workspace (~2.8 MB) so Engine::Head (stream 0) and AsyncHead (overlap stream)
// share read-only HeadScreenWeights without stream contention.
struct HeadScreenWorkspace {
  int I = 0;
  int O = 0;
  float* maxima = nullptr;
  int* chosen = nullptr;
  float* rescored = nullptr;
  float* partial = nullptr;
  unsigned* done = nullptr;
  float* x_saved = nullptr;
  bool active = false;
  int active_rows = 0;
  int active_top_b = 0;

  HeadScreenWorkspace() = default;
  HeadScreenWorkspace(const HeadScreenWorkspace&) = delete;
  HeadScreenWorkspace& operator=(const HeadScreenWorkspace&) = delete;

  void Init(int in_dim, int out_dim) {
    if (maxima) return;
    I = in_dim;
    O = out_dim;
    const size_t n_blocks = static_cast<size_t>(O / 128);
    auto alloc = [&](auto** ptr, size_t count) {
      if (hipMalloc(ptr, count * sizeof(**ptr)) != hipSuccess) {
        Release();
        throw std::bad_alloc();
      }
    };
    alloc(&maxima, static_cast<size_t>(kHeadScreenMaxRows) * n_blocks);
    alloc(&chosen, static_cast<size_t>(kHeadScreenMaxRows) * kHeadScreenMaxTopB);
    alloc(&rescored, static_cast<size_t>(kHeadScreenMaxRows) * kHeadScreenMaxTopB * 128u);
    alloc(&partial, static_cast<size_t>(kHeadScreenMaxRows) * kHeadScreenMaxTopB * kHeadScreenSplits * 128u);
    alloc(&done, static_cast<size_t>(kHeadScreenMaxRows) * kHeadScreenMaxTopB);
    alloc(&x_saved, static_cast<size_t>(kHeadScreenMaxRows) * static_cast<size_t>(I));
    if (hipMemset(done, 0, static_cast<size_t>(kHeadScreenMaxRows) * kHeadScreenMaxTopB * sizeof(unsigned)) != hipSuccess) {
      Release();
      throw std::bad_alloc();
    }
  }

  void Release() noexcept {
    for (void* p : {static_cast<void*>(maxima), static_cast<void*>(chosen), static_cast<void*>(rescored),
                    static_cast<void*>(partial), static_cast<void*>(done), static_cast<void*>(x_saved)}) {
      if (p) HIP_OK_CLEANUP(hipFree(p));
    }
    maxima = nullptr;
    chosen = nullptr;
    rescored = nullptr;
    partial = nullptr;
    done = nullptr;
    x_saved = nullptr;
    active = false;
    active_rows = 0;
    active_top_b = 0;
  }

  ~HeadScreenWorkspace() { Release(); }
};

// Shared read-only 2-bit front-ordered screen weights built on GPU at engine load (~62 ms, 143 MB on Qwen4).
class HeadScreenWeights {
 public:
  HeadScreenWeights(const uint32_t* tiles, const __half* suh, const __half* svh, int I, int O, int K, int front_s,
                    bool confidence = false)
      : tiles_(tiles), suh_(suh), svh_(svh), I_(I), O_(O), K_(K), front_s_(front_s) {
    if (!HeadScreenSupportsLinear(I_, O_, K_, front_s_) &&
        !(front_s_ == 0 && HeadScreenSupportsEngineOrder(I_, O_, K_))) {
      throw std::invalid_argument("unsupported lm_head geometry for 2-bit head screen");
    }
    // Screening can hide nonfinite logits outside the shortlist. Check both FP16 arrays before quantization.
    CheckScales(suh_, I_, confidence);
    CheckScales(svh_, O_, confidence);
    const size_t groups = static_cast<size_t>(I_ / kHeadScreenGroupSize);
    const size_t words_bytes = static_cast<size_t>(O_) * groups * sizeof(uint4);
    const size_t scales_bytes = static_cast<size_t>(O_) * groups * sizeof(__half);
    const size_t error_bytes = HeadScreenErrorBytes(I_, O_, confidence);
    if (hipMalloc(&words_t_, words_bytes) != hipSuccess || hipMalloc(&scales_t_, scales_bytes) != hipSuccess ||
        (error_bytes && hipMalloc(&blk_mse_, error_bytes) != hipSuccess)) {
      Release();
      throw std::bad_alloc();
    }
    LaunchBuildHeadScreenQ2(K_, tiles_, svh_, I_, O_, front_s_, words_t_, scales_t_, nullptr, blk_mse_);
    if (hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
      Release();
      throw std::runtime_error("GPU 2-bit head screen build failed");
    }
  }

  ~HeadScreenWeights() { Release(); }
  HeadScreenWeights(const HeadScreenWeights&) = delete;
  HeadScreenWeights& operator=(const HeadScreenWeights&) = delete;

  void Score(const float* x, __half* xh, int R, int top_b, int* out_ids,
             HeadScreenWorkspace& ws, hipStream_t stream = nullptr, DeepConfRow* confidence = nullptr,
             float* logits_scratch = nullptr) const {
    if (R < 1 || R > kHeadScreenMaxRows || top_b < 1 || top_b > kHeadScreenMaxTopB)
      throw std::invalid_argument("invalid head screen score dimensions");
    // Snapshot x before screening so lazy exact materialization stays valid even if Engine::x_ is overwritten.
    HIP_OK(hipMemcpyAsync(ws.x_saved, x, static_cast<size_t>(R) * static_cast<size_t>(I_) * sizeof(float),
                          hipMemcpyDeviceToDevice, stream));
    HeadScreenStats stats{};
    if (confidence) {
      if (!blk_mse_ || !logits_scratch || !out_ids) throw std::invalid_argument("missing confidence buffers");
      stats = {blk_mse_, logits_scratch, reinterpret_cast<deepconf::Moments<float>*>(logits_scratch + R)};
      LaunchHeadScreenConfidence(x, suh_, xh, words_t_, scales_t_, R, O_, ws.maxima, stats, stream);
    } else {
      LaunchHeadScreenLinIn(x, suh_, xh, I_, R, stream);
      LaunchHeadScreenQ2Coarse(I_, words_t_, scales_t_, xh, R, O_, ws.maxima, stream);
    }
    LaunchHeadScreenSelectTopB(ws.maxima, O_ >> 7, top_b, R, ws.chosen, stream);
    LaunchHeadScreenSparseRescore(K_, I_, tiles_, svh_, xh, ws.chosen, top_b, R, O_,
                                  ws.partial, ws.done, ws.rescored, stream);
    const int vocab = I_ == kHeadScreenDimInkling2 ? kHeadScreenInkling2Tokens : O_;
    if (confidence) {
      // The split partials are dead after rescore. Preserve the exact logits
      // and block mapping for the subsequent sampled shortlist.
      auto* tiles = reinterpret_cast<deepconf::TileSummary*>(ws.partial);
      deepconf::Launch(ws.rescored, top_b * 128, R, tiles, confidence, out_ids, stream, ws.chosen,
                       {stats.coarse, O_ >> 7, nullptr});
    } else if (out_ids) LaunchHeadScreenArgmax(ws.rescored, ws.chosen, top_b, R, vocab, out_ids, stream);
    ws.active = true;
    ws.active_rows = R;
    ws.active_top_b = top_b;
  }

  int I() const { return I_; }
  int O() const { return O_; }
  int K() const { return K_; }
  size_t WeightBytes() const { return HeadScreenWeightBytes(I_, O_) + HeadScreenErrorBytes(I_, O_, blk_mse_); }
  const float* BlockErrors() const { return blk_mse_; }

 private:
  static void CheckScales(const __half* values, size_t count, bool confidence) {
    std::vector<uint16_t> bits(count);
    HIP_OK(hipMemcpy(bits.data(), values, count * sizeof(uint16_t), hipMemcpyDeviceToHost));
    for (const uint16_t v : bits) {
      const auto magnitude = v & 0x7fffu;
      if (magnitude >= 0x7c00u) throw std::domain_error("nonfinite EXL3 lm_head scale");
      // A subnormal can flush to zero on the device and invalidate the screen error estimate.
      if (confidence && magnitude && magnitude < 0x0400u) throw std::domain_error("subnormal EXL3 lm_head scale");
    }
  }

  void Release() noexcept {
    if (words_t_) HIP_OK_CLEANUP(hipFree(words_t_));
    if (scales_t_) HIP_OK_CLEANUP(hipFree(scales_t_));
    if (blk_mse_) HIP_OK_CLEANUP(hipFree(blk_mse_));
    blk_mse_ = nullptr;
    words_t_ = nullptr;
    scales_t_ = nullptr;
  }

  const uint32_t* tiles_ = nullptr;
  const __half* suh_ = nullptr;
  const __half* svh_ = nullptr;
  int I_ = 0, O_ = 0, K_ = 0, front_s_ = 0;
  uint4* words_t_ = nullptr;
  __half* scales_t_ = nullptr;
  float* blk_mse_ = nullptr;
};

}  // namespace crucible
