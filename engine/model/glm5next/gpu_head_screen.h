// One group-64 Q2 table serves MTP proposals and block-128 target selection.
#pragma once

#include "../../gfx1151/prefill_wmma.h"
#include "gpu_exl3_kernels.h"
#include "gpu_weights.h"

namespace crucible::glm5next::detail {

template <int H, int NR>
__global__ void __launch_bounds__(256) Glm5NextHeadQ2VecKernel(
    const uint4* __restrict__ words_t, const __half* __restrict__ scales_t,
    const __half* __restrict__ xh, int n, int V, float* __restrict__ maxima, float* __restrict__ draft) {
  static_assert(NR == 1 || NR == 2);
  constexpr int L = H / 64;
  constexpr int kLPairs = L / 2;
  constexpr int H2 = H / 2;
  static_assert((kLPairs & 1) == 0);
  __shared__ uint32_t xs_raw[NR * H2];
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

  // Subtract in half pairs before the dot. Cancelling 1025.5 * sum(x) in FP32 perturbs even a unit input.
  const __half2 bias = __float2half2_rn(1024.0f);
  const __half2 center = __float2half2_rn(1.5f);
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
      for (int r = 0; r < NR; ++r) part[r] = 0.f;
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        uint32_t ww = w4[wi];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const uint32_t raw = (ww & 0x00030003u) | 0x64006400u;
          ww >>= 2;
          const __half2 v = __hsub2(__hsub2(__builtin_bit_cast(__half2, raw), bias), center);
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

#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r < n) {
      const float val = acc[r] + LaneXor<16>(acc[r]);
      if (draft && half == 0) draft[size_t(r) * V + tile * 16 + lane] = val;
      float mx = val;
      mx = fmaxf(mx, LaneXor<1>(mx));
      mx = fmaxf(mx, LaneXor<2>(mx));
      mx = fmaxf(mx, LaneXor<4>(mx));
      mx = fmaxf(mx, LaneXor<8>(mx));
      if (lane == 0) wave_max[wave][r] = mx;
    }
  }
  __syncthreads();
  if (t < n) {
    float m = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, wave_max[w][t]);
    maxima[static_cast<size_t>(t) * static_cast<size_t>(V >> 7) + blockIdx.x] = m;
  }
}

__device__ __forceinline__ prefill::H16 UnpackGlm5Q2(uint32_t w, _Float16 sc) {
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

// Lane pairs share consecutive 64-value groups for one token. A wave owns the same tile of two consecutive blocks, and
// both read one copy of the input rows from LDS. Grid: ceil(V / 256).
__global__ void __launch_bounds__(256) Glm5NextHeadQ2WmmaKernel(
    const uint4* __restrict__ words_t, const __half* __restrict__ scales_t,
    const __half* __restrict__ xh, int n, int V, float* __restrict__ maxima, float* __restrict__ draft) {
  constexpr int H = 4096, L = H / 64;
  constexpr int kChunks = L / 8, kCols = 2;
  static_assert(L % 8 == 0);
  __shared__ __align__(16) _Float16 xs[16][512];  // exact 16 KiB LDS

  const int t = static_cast<int>(threadIdx.x);
  const int wave = t >> 5, lane = t & 31, half = lane >> 4, row = lane & 15;
  const size_t n_tiles = static_cast<size_t>(V >> 4);
  int block[kCols];
  size_t tile[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    // With an odd block count, each wave of the last workgroup repeats its tile and stores it twice.
    block[c] = min(static_cast<int>(blockIdx.x) * kCols + c, (V >> 7) - 1);
    tile[c] = static_cast<size_t>(block[c] * 8 + wave);
  }
  const int r_sw = row & 7;
  const bool live_a = row < n;
  typedef unsigned U4 __attribute__((ext_vector_type(4)));

  auto split_pair = [&](uint4 qpair, uint4& qa, uint4& qb) {
    const uint4 peer = make_uint4(LaneXor<16>(qpair.x), LaneXor<16>(qpair.y),
                                  LaneXor<16>(qpair.z), LaneXor<16>(qpair.w));
    qa = half ? peer : qpair;
    qb = half ? qpair : peer;
  };
  auto split_scale = [&](_Float16 s, _Float16& sa, _Float16& sb) {
    const uint16_t raw = __builtin_bit_cast(uint16_t, s);
    const uint16_t p = static_cast<uint16_t>(LaneXor<16>(static_cast<uint32_t>(raw)));
    const _Float16 peer = __builtin_bit_cast(_Float16, p);
    sa = half ? peer : s;
    sb = half ? s : peer;
  };

  auto load = [&](int gp, uint4 (&q)[kCols], _Float16 (&sc)[kCols]) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      const size_t i = (static_cast<size_t>(gp) * n_tiles + tile[c]) * 32u + lane;
      q[c] = LoadNT(words_t + i);
      sc[c] = static_cast<_Float16>(scales_t[i]);
    }
  };

  prefill::F8 acc[kCols] = {};
#pragma unroll 1
  for (int ch = 0; ch < kChunks; ++ch) {
    const int gp0 = ch * 4;
    uint4 q_cur[kCols];
    _Float16 s_cur[kCols];
    load(gp0, q_cur, s_cur);

    if (ch > 0) __syncthreads();
    const int c8 = t >> 2;
    const int sub2 = t & 3;
#pragma unroll 1
    for (int r = 0; r < n; ++r) {
      const uint32_t h2 = reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(r) * H + ch * 512)[t];
      *reinterpret_cast<uint32_t*>(&xs[r][(c8 ^ (r & 7)) * 8 + sub2 * 2]) = h2;
    }
    __syncthreads();

#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
      uint4 q_nxt[kCols] = {};
      _Float16 s_nxt[kCols] = {};
      if (p + 1 < 4) load(gp0 + p + 1, q_nxt, s_nxt);
      uint32_t words[kCols][8];
      _Float16 sa[kCols], sb[kCols];
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        uint4 wa, wb;
        split_pair(q_cur[c], wa, wb);
        split_scale(s_cur[c], sa[c], sb[c]);
        const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) words[c][i] = w8[i];
      }
#pragma unroll
      for (int idx = 0; idx < 8; ++idx) {
        const int gl = p * 2 + (idx >> 2);
        const int wi = idx & 3;
        prefill::H16 bw[kCols];
#pragma unroll
        for (int c = 0; c < kCols; ++c) bw[c] = UnpackGlm5Q2(words[c][idx], idx < 4 ? sa[c] : sb[c]);
        prefill::H16 af = {};
        if (live_a) {
          const int c0 = gl * 8 + wi * 2;
          U4* ap = reinterpret_cast<U4*>(&af);
          ap[0] = *reinterpret_cast<const U4*>(&xs[row][(c0 ^ r_sw) * 8]);
          ap[1] = *reinterpret_cast<const U4*>(&xs[row][((c0 + 1) ^ r_sw) * 8]);
        }
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bw[c], acc[c]);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        q_cur[c] = q_nxt[c];
        s_cur[c] = s_nxt[c];
      }
    }
  }

  __syncthreads();
  float* wave_max = reinterpret_cast<float*>(&xs[0][0]);
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = prefill::FragmentRow(z);
      if (r < n) {
        if (draft) draft[size_t(r) * V + tile[c] * 16 + row] = acc[c][z];
        float mx = acc[c][z];
        mx = fmaxf(mx, LaneXor<1>(mx));
        mx = fmaxf(mx, LaneXor<2>(mx));
        mx = fmaxf(mx, LaneXor<4>(mx));
        mx = fmaxf(mx, LaneXor<8>(mx));
        if (row == 0) wave_max[(c * 8 + wave) * 16 + r] = mx;
      }
    }
  }
  __syncthreads();
  if (t < n) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      float m = -INFINITY;
#pragma unroll
      for (int w = 0; w < 8; ++w) m = fmaxf(m, wave_max[(c * 8 + w) * 16 + t]);
      maxima[static_cast<size_t>(t) * static_cast<size_t>(V >> 7) + block[c]] = m;
    }
  }
}


// Maxima expire at block selection. Rescore uses the front of the partial buffer and reads IDs from its tail.
inline int* HeadQ2Chosen(const Glm5NextExl3Scratch& sc, int rows, int blocks = kGlm5DraftQ2TopBlocks) {
  return reinterpret_cast<int*>(sc.partial + sc.partial_elems - size_t(rows) * blocks);
}

// Draft selectors also use the coarse tail. Only target rows must exclude every unverified token.
__global__ void __launch_bounds__(256) Glm5NextMaskTargetKernel(float* logits, int count) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) logits[i] = -INFINITY;
}

inline void LaunchFrontHeadQ2(const uint4* words, const __half* scales, const __half* xh, int rows, int vocab,
                              float* maxima, float* tail, hipStream_t stream) {
  const dim3 grid(vocab / 128);
  if (rows == 1) {
    hipLaunchKernelGGL((Glm5NextHeadQ2VecKernel<4096, 1>), grid, dim3(256), 0, stream,
                       words, scales, xh, rows, vocab, maxima, tail);
  } else if (rows == 2) {
    hipLaunchKernelGGL((Glm5NextHeadQ2VecKernel<4096, 2>), grid, dim3(256), 0, stream,
                       words, scales, xh, rows, vocab, maxima, tail);
  } else {
    hipLaunchKernelGGL(Glm5NextHeadQ2WmmaKernel, dim3((vocab / 128 + 1) / 2), dim3(256), 0, stream,
                       words, scales, xh, rows, vocab, maxima, tail);
  }
}

inline bool LaunchGlm5NextHeadQ2(const Glm5NextDeviceWeights& dw, const float* input, int rows, int vocab,
                                 float* logits, Glm5NextExl3Scratch& sc, hipStream_t stream, int blocks) {
  const bool draft = blocks == kGlm5DraftQ2TopBlocks;
  if (!draft && !dw.FrontQ2()) return false;
  if (!draft && blocks != kHeadScreenTopBGreedy && blocks != kHeadScreenTopBSampled) return false;
  if (rows < 1 || rows > (draft ? 4 : kGlm5HeadScreenMaxRows) || rows > sc.exl3_r || vocab / 128 < blocks ||
      dw.draft_head_q2_vocab != vocab || !dw.draft_head_q2_words || !dw.draft_head_q2_scales ||
      !sc.xh || !sc.partial || !sc.done || NumericsExact()) return false;
  const auto& lm = dw.lm_head;
  const int groups = vocab / 128;
  const size_t selected = size_t(rows) * blocks;
  const size_t partial = selected * kHeadScreenSplits * 128;
  if (selected > sc.max_io / 128 || sc.partial_elems < selected + std::max(size_t(rows) * groups, partial)) return false;
  float* maxima = sc.partial;
  int* chosen = HeadQ2Chosen(sc, rows, blocks);
  hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3(rows * 4), dim3(256), 0, stream,
                     input, lm.suh, sc.xh, rows, lm.in_dim);
  if (dw.FrontQ2()) {
    LaunchFrontHeadQ2(dw.draft_head_q2_words, dw.draft_head_q2_scales, sc.xh, rows, vocab, maxima,
                      draft ? logits : nullptr, stream);
  } else {
    // Preserve the original MTP-only path when screening is off.
    const auto gemv = [&]<int N>() {
      hipLaunchKernelGGL(Glm5NextDraftQ2GemvKernel<N>, dim3(groups), dim3(256), N * 8192u, stream,
                         dw.draft_head_q2_words, dw.draft_head_q2_scales, sc.xh, vocab, logits, maxima);
    };
    switch (rows) {
      case 1: gemv.template operator()<1>(); break;
      case 2: gemv.template operator()<2>(); break;
      case 3: gemv.template operator()<3>(); break;
      case 4: gemv.template operator()<4>(); break;
    }
  }
  hipLaunchKernelGGL(Glm5NextDraftQ2TopKBlocksKernel, dim3(rows), dim3(256), 0, stream, maxima, groups, chosen, blocks);
  if (!draft) {
    const int count = rows * vocab;
    hipLaunchKernelGGL(Glm5NextMaskTargetKernel, dim3((count + 255) / 256), dim3(256), 0, stream, logits, count);
  }
  hipLaunchKernelGGL(Glm5NextDraftQ2RescoreK6Kernel, dim3(blocks, 4, rows), dim3(256), 2048u, stream,
                     lm.tiles, lm.svh, sc.xh, chosen, sc.partial, sc.done, logits, lm.in_dim, vocab);
  HIP_OK(hipGetLastError());
  return true;
}

inline void LaunchTargetHead(const Glm5NextDeviceWeights& dw, const float* input, int rows,
                             Glm5NextDeviceWorkspace& ws, hipStream_t stream, bool exact_decode) {
  const int vocab = dw.cfg.geom.vocab_size;
  if (UseGlm5NextTargetHead(dw.head_mode, ws.head_screen_hint, rows) &&
      LaunchGlm5NextHeadQ2(dw, input, rows, vocab, ws.logits, ws.exl3, stream,
                           HeadScreenTopBForHint(ws.head_screen_hint))) return;
  LaunchGlm5NextLinear(dw.lm_head, input, rows, vocab, ws.logits, ws.exl3, stream, exact_decode);
}

}  // namespace crucible::glm5next::detail
