// Fused 2-launch high+low FP16 WMMA INT8 hyper-connection read for Qwen4 (R = 1..16).
//
// Replaces scalar FP32 VALU HcQ8DotsKernel + HcQ8MixKernel on Qwen4 multi-row decode/verify
// (R = 7..16, !NumericsExact()) while preserving full FP32 precision via high/low residual
// splitting inside a single 16x16x16 WMMA tile:
//   - Rows 0..7 of each WMMA A-tile hold hi = fp16(v); rows 8..15 hold lo = fp16((v - hi) * 4096).
//   - For R <= 8 (ROW_TILES = 1), one WMMA per K-step computes both hi and lo with zero extra
//     WMMA instructions, <= 16 KiB LDS (4 blocks/CU -> all 80 dots blocks resident simultaneously),
//     and full FP32 accuracy (~1e-6 relative error vs VALU).
//   - For R = 9..16 (ROW_TILES = 2), two WMMAs per K-step cover rows 0..7 and 8..15 in one DRAM pass.
//   - Fuses Mid into the last finishing block of each column group ntg (5 groups of 4 tiles = 64 cols)
//     via atomic arrival on sc.count[ntg], keeping 2 kernel launches total per HC site (no Mid launch,
//     no spin-wait between Dots and Mix).
//   - Bitwise row-invariant across R = 1..16 (every row runs identical hi+lo WMMA arithmetic).
#pragma once

#include "hc_wmma2.h"

namespace crucible {

#if defined(QWEN4_MODEL_TARGET) && (!defined(MODULAR_BUILD) || defined(MODULAR_HC_TU))

template <int ROW_TILES>
__global__ void __launch_bounds__(192) HcQ8WmmaHiLoDotsMidKernel(
    const uint8_t* __restrict__ fnq, const uint8_t* __restrict__ upq, int M,
    const float* __restrict__ H, int R, float* __restrict__ post,
    HcWScratch sc, bool publish) {
  static_assert((ROW_TILES == 1 || ROW_TILES == 2) && kHidden == 2048 && kWide == 8192 &&
                kStreams == 4 && kRank == 256 && kHcWKs == 4 && kHc8FnGroup == 64 && kHcWRows == 16);
  constexpr int KS = kHcWKs;           // 4
  constexpr int KC = kHidden / KS;     // 512
  constexpr int G = kHc8FnGroup;       // 64
  constexpr int kGrps = KC / G;        // 8
  constexpr int GT = 6;                // 6 column tiles (96 cols) per dots block -> 3 groups (48 blocks)
  constexpr int PER = KS * kStreams;   // 16 blocks per column group ntg

  const int ntg = blockIdx.x;          // 0..2 (3 groups covering 17 tiles: 6 + 6 + 5)
  const int s = blockIdx.y & 3;
  const int kc = blockIdx.y >> 2;
  const int t = threadIdx.x;
  const int w = t >> 5, lane = t & 31, half = lane >> 4, row = lane & 15;
  const int nt = ntg * GT + w;
  const int m = nt * 16 + row;
  const bool tile_live = (nt * 16) < M;
  const bool active = m < M;

  // Bank-conflict-free hi+lo LDS: rows 0..7 = hi, rows 8..15 = lo for each 8-row tile.
  // ROW_TILES=1: exactly 16 KiB -> 4 blocks/CU; ROW_TILES=2: exactly 32 KiB -> 2 blocks/CU (all 80 blocks resident!).
  __shared__ __align__(16) _Float16 ahl[ROW_TILES][16][KC];

  if (publish && ntg == 0 && s == 0 && kc == 0 && t == 0) PublishWeights(fnq);

  // Prefetch group 0 of fnq while staging H into LDS (hides initial DRAM latency).
  const int j_base = (s * kHidden + kc * KC) / 16;
  const uint4* qp_base = reinterpret_cast<const uint4*>(fnq) + ((size_t)nt * (kWide / 16) + j_base) * 16;
  const _Float16* sp = reinterpret_cast<const _Float16*>(fnq + Hc8ScaleOffset(M, kWide)) +
                       (size_t)m * (kWide / G) + (j_base >> 2);

  auto load_grp = [&](int grp, uint4& q01, uint4& q23, _Float16& sc_v) {
    if (active) {
      q01 = LoadNT(qp_base + (grp * 4 + 0) * 16 + lane);
      q23 = LoadNT(qp_base + (grp * 4 + 2) * 16 + lane);
      sc_v = sp[grp];
    } else {
      q01 = make_uint4(0u, 0u, 0u, 0u);
      q23 = make_uint4(0u, 0u, 0u, 0u);
      sc_v = (_Float16)0.f;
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

  uint4 c01 = make_uint4(0u, 0u, 0u, 0u), c23 = make_uint4(0u, 0u, 0u, 0u);
  _Float16 s_cur = (_Float16)0.f;
  if (tile_live) load_grp(0, c01, c23, s_cur);

  // Stage H[0..R-1] into hi (0..7) and lo (8..15) rows; each of 128 threads loads 1 float4 = 512 floats.
  // Use sc.part32 (allocated 278K floats, unused for R <= 16) for the 4-wave square-sum scratch so
  // LDS stays exactly 16 KiB (ROW_TILES=1, 4 blocks/CU) and 32 KiB (ROW_TILES=2, 2 blocks/CU = all 80 blocks).
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  float* wsq_g = sc.part32 + ((ntg * KS + kc) * kStreams + s) * 64;  // [4 waves][16 rows]
  if (t < 128) {
    const float* h_base = H + s * kHidden + kc * KC + t * 4;
    const int chunk = t >> 1;  // 0..63 (each chunk = 8 _Float16 = 16 B)
    const int sub = t & 1;     // 0..1 (4 _Float16 = 8 B)
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
      const float4 v = *reinterpret_cast<const float4*>(h_base + (size_t)r * kWide);
      const float f0 = v.x, f1 = v.y, f2 = v.z, f3 = v.w;
      const float sq = WaveSum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
      if (lane == 0) wsq_g[w * 16 + r] = sq;
      const _Float16 h0 = (_Float16)f0, h1 = (_Float16)f1, h2 = (_Float16)f2, h3 = (_Float16)f3;
      const H4 hi4 = {h0, h1, h2, h3};
      const H4 lo4 = {
          (_Float16)((f0 - (float)h0) * prefill::kResidualScale),
          (_Float16)((f1 - (float)h1) * prefill::kResidualScale),
          (_Float16)((f2 - (float)h2) * prefill::kResidualScale),
          (_Float16)((f3 - (float)h3) * prefill::kResidualScale),
      };
      const int rt = r >> 3;
      const int rr = r & 7;
      const int sc_c = chunk ^ rr;
      *reinterpret_cast<H4*>(&ahl[rt][rr][sc_c * 8 + sub * 4]) = hi4;
      *reinterpret_cast<H4*>(&ahl[rt][8 + rr][sc_c * 8 + sub * 4]) = lo4;
    }
  }
  // Ensure every wave's global wsq_g store is visible to wave 0 on gfx1151 before reading.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

  if (t < R) {
    sc.pss[((ntg * KS + kc) * kStreams + s) * kHcWRows + t] =
        (wsq_g[0 * 16 + t] + wsq_g[1 * 16 + t]) + (wsq_g[2 * 16 + t] + wsq_g[3 * 16 + t]);
  }

  // Keep all 128 threads convergent past the WMMA phase so every wave participates in fused Mid.
  if (tile_live) {
    const int r_sw = row & 7;
    const bool live0 = r_sw < R;
    const bool live1 = (ROW_TILES == 2) && ((8 + r_sw) < R);
    typedef unsigned U4 __attribute__((ext_vector_type(4)));
    prefill::F8 acc0 = {}, acc1 = {};

#pragma unroll 1
    for (int grp = 0; grp < kGrps; ++grp) {
      uint4 n01 = make_uint4(0u, 0u, 0u, 0u), n23 = make_uint4(0u, 0u, 0u, 0u);
      _Float16 s_nxt = (_Float16)0.f;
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
          ap[0] = *reinterpret_cast<const U4*>(&ahl[0][row][(c0 ^ r_sw) * 8]);
          ap[1] = *reinterpret_cast<const U4*>(&ahl[0][row][(c1 ^ r_sw) * 8]);
        }
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bw, acc0);
        if constexpr (ROW_TILES == 2) {
          prefill::H16 af1 = {};
          if (live1) {
            U4* ap = reinterpret_cast<U4*>(&af1);
            ap[0] = *reinterpret_cast<const U4*>(&ahl[1][row][(c0 ^ r_sw) * 8]);
            ap[1] = *reinterpret_cast<const U4*>(&ahl[1][row][(c1 ^ r_sw) * 8]);
          }
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bw, acc1);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
      c01 = n01;
      c23 = n23;
      s_cur = s_nxt;
    }

    if (active) {
      float* pbase = sc.part + (size_t)(kc * kStreams + s) * kHcWRows * kHcWPad + m;
      constexpr float kInvRes = 1.f / prefill::kResidualScale;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const int rr = prefill::FragmentRow(z);
        if (rr < R) pbase[(size_t)rr * kHcWPad] = acc0[z] + acc0[z + 4] * kInvRes;
        if constexpr (ROW_TILES == 2) {
          if (8 + rr < R) pbase[(size_t)(8 + rr) * kHcWPad] = acc1[z] + acc1[z + 4] * kInvRes;
        }
      }
    }
  }

  // Drain every wave's global sc.part and sc.pss stores to L2 before t==0 signals arrival.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
  // Alias last flag in dead ahl[0][0][0] so total LDS stays exactly 16/32 KiB.
  unsigned* last_flag = reinterpret_cast<unsigned*>(&ahl[0][0][0]);
  if (t == 0) {
    *last_flag = (__hip_atomic_fetch_add(sc.count + ntg, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (PER - 1)) ? 1u : 0u;
  }
  __syncthreads();
  if (*last_flag == 0u) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  // Fused Mid for group ntg columns [m0, m0 + MG): writes sc.inv (ntg==0), sc.thi, sc.tlo, and post.
  float* inv_s = reinterpret_cast<float*>(&ahl[0][1][0]);
  const float* pss_g = sc.pss + (size_t)ntg * KS * kStreams * kHcWRows;
  if (t < R * kStreams) {
    const int r = t >> 2, st = t & 3;
    float a = 0.f;
#pragma unroll
    for (int kci = 0; kci < KS; ++kci) a += pss_g[(kci * kStreams + st) * kHcWRows + r];
    const float iv = rsqrtf(a / kHidden + kEps);
    inv_s[t] = iv;
    if (ntg == 0) sc.inv[t] = iv;
  }
  __syncthreads();

  const int m0 = ntg * GT * 16;
  const int MG = min(M, m0 + GT * 16) - m0;
  for (int idx = t; idx < R * MG; idx += 192) {
    const int r = idx / MG;
    const int col = m0 + (idx - r * MG);
    float a = 0.f;
#pragma unroll
    for (int st = 0; st < kStreams; ++st) {
      float sum = 0.f;
#pragma unroll
      for (int kci = 0; kci < KS; ++kci)
        sum += sc.part[((size_t)(kci * kStreams + st) * kHcWRows + r) * kHcWPad + col];
      a += inv_s[r * kStreams + st] * sum;
    }
    if (col < kRank) {
      const float v = Silu(a * 0.25f);
      const __half hv = __float2half(v);
      sc.thi[(size_t)r * kRank + col] = hv;
      sc.tlo[(size_t)r * kRank + col] = __float2half((v - __half2float(hv)) * prefill::kResidualScale);
    } else if (post) {
      post[r * kStreams + (col - kRank)] = 2.f * Sigmoid(a * 0.25f);
    }
  }
  __syncthreads();
  if (t == 0) sc.count[ntg] = 0u;
}

template <int ROW_TILES>
__global__ void __launch_bounds__(256) HcQ8WmmaHiLoMixKernel(
    const uint8_t* __restrict__ upq, const float* __restrict__ w1, const float* __restrict__ H, int R,
    const HcWScratch sc, float* __restrict__ x, bool publish) {
  static_assert((ROW_TILES == 1 || ROW_TILES == 2) && kHidden == 2048 && kRank == 256 &&
                kStreams == 4 && kHc8UpGroup == 32);
  constexpr int STEPS = kRank / 32;     // 8 K-tiles per half
  constexpr int G = kHc8UpGroup;        // 32
  constexpr int NG = (STEPS * 16) / G;  // 4 scale groups per half
  constexpr int kChunks = kRank / 8;    // 32 uint4 chunks per row
  const int b = blockIdx.x;             // 0..127
  const int t = threadIdx.x;
  const int wave = t >> 5, lane = t & 31, half = lane >> 4, row = lane & 15;
  const int s = wave & 3, kh = wave >> 2;

  if (publish && b == 0 && t == 0) PublishWeights(upq);

  // Prefetch first two coalesced 512 B upq tile pairs before LDS staging (hides DRAM latency).
  const int d0 = b * 16;
  const size_t urow = (size_t)s * kHidden + d0;
  const uint4* qp_base = reinterpret_cast<const uint4*>(upq) + ((urow / 16) * (kRank / 16) + kh * STEPS) * 16;
  const _Float16* sp = reinterpret_cast<const _Float16*>(upq + Hc8ScaleOffset(kWide, kRank)) +
                       (urow + row) * (kRank / G) + kh * NG;
  uint4 q_cur = LoadNT(qp_base + lane);
  _Float16 s_cur = sp[0];

  __shared__ __align__(16) _Float16 ts[ROW_TILES][16][kRank];
  __shared__ float inv_s[16][kStreams];
  __shared__ float w1_s[kStreams][16];
  __shared__ float g[2][kStreams][8][17];

  // Stage thi (rows 0..7) and tlo (rows 8..15) for each 8-row tile with zero bank conflicts.
  const int total_u4 = R * kChunks;
  for (int i = t; i < total_u4; i += 256) {
    const int r = i >> 5;
    const int c = i & 31;
    const int rt = r >> 3;
    const int rr = r & 7;
    const int sc_c = c ^ rr;
    *reinterpret_cast<uint4*>(&ts[rt][rr][sc_c * 8]) = reinterpret_cast<const uint4*>(sc.thi)[i];
    *reinterpret_cast<uint4*>(&ts[rt][8 + rr][sc_c * 8]) = reinterpret_cast<const uint4*>(sc.tlo)[i];
  }
  if (t < R * kStreams) inv_s[t >> 2][t & 3] = sc.inv[t];
  if (t < kStreams * 16) {
    const int st = t >> 4, ec = t & 15;
    w1_s[st][ec] = w1[st * kHidden + d0 + ec];
  }
  __syncthreads();

  const int r_sw = row & 7;
  const bool live0 = r_sw < R;
  const bool live1 = (ROW_TILES == 2) && ((8 + r_sw) < R);
  typedef unsigned U4 __attribute__((ext_vector_type(4)));

  prefill::F8 acc0 = {}, acc1 = {};
#pragma unroll 1
  for (int gg = 0; gg < NG; ++gg) {
    uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
    _Float16 s_nxt = (_Float16)0.f;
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
        ap[0] = *reinterpret_cast<const U4*>(&ts[0][row][(c0 ^ r_sw) * 8]);
        ap[1] = *reinterpret_cast<const U4*>(&ts[0][row][(c1 ^ r_sw) * 8]);
      }
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bw, acc0);
      if constexpr (ROW_TILES == 2) {
        prefill::H16 af1 = {};
        if (live1) {
          U4* ap = reinterpret_cast<U4*>(&af1);
          ap[0] = *reinterpret_cast<const U4*>(&ts[1][row][(c0 ^ r_sw) * 8]);
          ap[1] = *reinterpret_cast<const U4*>(&ts[1][row][(c1 ^ r_sw) * 8]);
        }
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bw, acc1);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    q_cur = q_nxt;
    s_cur = s_nxt;
  }

  constexpr float kInvRes = 1.f / prefill::kResidualScale;
  const int er = t >> 4, ec = t & 15;
  const int d = d0 + ec;
#pragma unroll
  for (int rt = 0; rt < ROW_TILES; ++rt) {
    if (rt == 1) __syncthreads();
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const int rr = prefill::FragmentRow(z);
      const float val = (rt == 0) ? (acc0[z] + acc0[z + 4] * kInvRes) : (acc1[z] + acc1[z + 4] * kInvRes);
      g[kh][s][rr][row] = val;
    }
    __syncthreads();
    if (er < 8) {
      const int r = rt * 8 + er;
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
}

#endif  // QWEN4_MODEL_TARGET && (!MODULAR_BUILD || MODULAR_HC_TU)

#if defined(QWEN4_MODEL_TARGET)
#if defined(MODULAR_BUILD) && !defined(MODULAR_HC_TU)
void HcQ8WmmaHiLoLaunch(int M, const float* w1, const float* H, int R, float* x, float* post,
                        const HcWScratch& sc, const HcW8& q8, bool publish_dots = true, bool publish_mix = true);
#else
#ifndef MODULAR_BUILD
inline
#endif
void HcQ8WmmaHiLoLaunch(int M, const float* w1, const float* H, int R, float* x, float* post,
                        const HcWScratch& sc, const HcW8& q8, bool publish_dots = true, bool publish_mix = true) {
  if (R < 1 || R > 16) {
    std::fprintf(stderr, "HcQ8WmmaHiLoLaunch supports R 1..16, got %d\n", R);
    std::abort();
  }
  const dim3 dgrid((kHcWTiles + 5) / 6, kStreams * kHcWKs);
  if (R <= 8) {
    HcQ8WmmaHiLoDotsMidKernel<1><<<dgrid, 192>>>(q8.fn, q8.up, M, H, R, post, sc, publish_dots);
    HcQ8WmmaHiLoMixKernel<1><<<kHidden / 16, 256>>>(q8.up, w1, H, R, sc, x, publish_mix);
  } else {
    HcQ8WmmaHiLoDotsMidKernel<2><<<dgrid, 192>>>(q8.fn, q8.up, M, H, R, post, sc, publish_dots);
    HcQ8WmmaHiLoMixKernel<2><<<kHidden / 16, 256>>>(q8.up, w1, H, R, sc, x, publish_mix);
  }
}
#endif
#endif  // QWEN4_MODEL_TARGET

}  // namespace crucible
