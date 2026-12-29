// Column and key splits for Qwen4 and Flash-Next GDN verification (R = 1..16 per span).
//
// On Qwen4, GdnVerifyKernel runs 32 blocks (1/head) on 40 CUs with 4 state waves holding 128 VGPRs each
// (2 waves/SIMD), reaching only ~25 GB/s on the 2.1 MB/layer BF16 state (90.6 us/layer at R=8).
// Four column blocks per head give 128 blocks on Qwen4 and 192 on Flash-Next (48 heads,
// KH=10, kGdnVPerK=3). Each of the 8 waves owns 16 key rows x 32 value columns:
//   - Only 2 coalesced 512 B raw_buffer_load_b128 state loads per thread (issued before prep).
//   - Only 16 state VGPRs/thread (~64 VGPRs total -> 4 blocks/CU, all 128 blocks resident at once for R <= 8).
//   - Pipelined 1-LDS-barrier-per-row recurrence over KR = replay + R rows (up to 31 LDS rows).
//   - Last finishing column-block per (span, head) runs RMSNorm + Sigmoid(z) + Wht128 -> xh_out.
//   - Rows 13..15 of a span write hist_side: the 16-slot qkv ring keeps the 3 rows before the span.
//   - CRUCIBLE_EXACT=1 keeps GdnVerifyKernel / GdnKernel for 0-ULP reference parity.
#pragma once

#include <utility>

#include "../exl3/plans.h"
#include "gdn_verify.h"

namespace crucible {

struct GdnSplitScratch {
  float* y = nullptr;        // [kPackedRows][kGdnValueWidth] (512 or 768 KiB)
  float* yy = nullptr;       // [kPackedRows][kGdnHeads][4] per-col-block y^2 wave sums (16 or 24 KiB)
  unsigned* cnt = nullptr;   // [kMaxStreams][kGdnHeads] arrival counters (zeroed on exit)
  __half* xh_base = nullptr; // base of current forward's xh_out to compute packed span row0
};

inline void GdnSplitFree(GdnSplitScratch& sc) noexcept {
  if (float* p = std::exchange(sc.y, nullptr)) HIP_OK_CLEANUP(hipFree(p));
  if (float* p = std::exchange(sc.yy, nullptr)) HIP_OK_CLEANUP(hipFree(p));
  if (unsigned* p = std::exchange(sc.cnt, nullptr)) HIP_OK_CLEANUP(hipFree(p));
  sc.xh_base = nullptr;
}

inline GdnSplitScratch GdnSplitAlloc() {
  GdnSplitScratch sc;
  struct Guard {
    GdnSplitScratch& sc;
    bool armed = true;
    ~Guard() { if (armed) GdnSplitFree(sc); }
  } guard{sc};
  sc.y = Scratch<float>((size_t)kPackedRows * kGdnValueWidth);
  sc.yy = Scratch<float>((size_t)kPackedRows * kGdnHeads * 4);
  sc.cnt = Zeros<unsigned>((size_t)kMaxStreams * kGdnHeads);
  guard.armed = false;
  return sc;
}

template <int MAX_R>
struct alignas(16) GdnSplitLds {
  static constexpr int kMaxKr = 2 * MAX_R - 1;  // 15 for MAX_R=8, 31 for MAX_R=16
  float k[kMaxKr][kGdnDim];     // normalized k: replay [0..replay-1], forward [replay..KR-1]
  float q[MAX_R][kGdnDim];      // normalized + scaled q [0..R-1]
  float v[kMaxKr][32];          // this column-block's 32 value columns
  float dec[kMaxKr][2];         // decay, beta
  union {
    struct {
      float raw_qk[256];
      float red[4][8];
    } prep;
    float red[8][32];           // wave partial reduction scratch (shared for m then y)
  } u;
};
// Both families use 128 columns per head, so the LDS limits are independent of the head count.
static_assert(sizeof(GdnSplitLds<8>) <= 16384, "GdnSplitLds<8> must fit 16 KiB for 4 blocks/CU");
static_assert(sizeof(GdnSplitLds<16>) <= 32768, "GdnSplitLds<16> must fit 32 KiB for 2 blocks/CU");

template <int MAX_R, int CACHE = 0, bool STREAM_STORE = false, class Args = GdnArgs, class StateT = float>
__global__ void __launch_bounds__(256) GdnVerifySplitKernel(Args args, GdnSplitScratch sc) {
  static_assert(sizeof(StateT) == sizeof(float) || sizeof(StateT) == sizeof(uint16_t));
  static_assert(MAX_R == 8 || MAX_R == 16);
  constexpr bool kBf16State = sizeof(StateT) == sizeof(uint16_t);

  const GdnArgs a = GdnRowArgs(args, blockIdx.z);
  const int h = blockIdx.x;
  const int cb = blockIdx.y;  // 0..3 (32 value cols per block)
  const int bi = blockIdx.z;  // span index
  const int kh = h / kGdnVPerK;
  const int t = threadIdx.x;
  const int w = __builtin_amdgcn_readfirstlane(t >> 5);
  const int lane = t & 31;
  const int j_col = cb * 32 + lane;
  const int KR = a.replay + a.R;

  if (cb == 0 && bi == 0) PublishWeights(a.ab);

  // ---- Step 0: Issue coalesced 512 B state loads FIRST so they fly during row prep ----
  float S[16];
  GdnBf16x8 raw0{}, raw1{};
  const auto state_rs = StreamRsrc(
      reinterpret_cast<const uint32_t*>(reinterpret_cast<StateT*>(a.state) + (size_t)h * 128 * 128),
      128 * 128 * (kBf16State ? 2u : 4u));
  const int jo = j_col * (kBf16State ? 16 : 4);
  if constexpr (kBf16State) {
    raw0 = __builtin_amdgcn_raw_buffer_load_b128(state_rs, jo, w * 4096, CACHE);
    raw1 = __builtin_amdgcn_raw_buffer_load_b128(state_rs, jo + 2048, w * 4096, CACHE);
  } else {
#pragma unroll
    for (int ii = 0; ii < 16; ++ii) {
      const int k_idx = w * 16 + ii;
      S[ii] = __uint_as_float(
          __builtin_amdgcn_raw_buffer_load_b32(state_rs, jo + (k_idx & 7) * 512, (k_idx >> 3) * 4096, CACHE));
    }
  }

  __shared__ GdnSplitLds<MAX_R> L;

  // ---- Step 1: All 256 threads compute row prep (conv, q/k L2 norm, a/b proj, decay, beta) ----
  const int j128 = t & 127;
  const int hf = t >> 7;  // 0: q (0..127), 1: k (128..255)
  const int chqk = hf ? (kGdnKeyWidth + kh * 128 + j128) : (kh * 128 + j128);
  const int chv = 2 * kGdnKeyWidth + h * 128 + j_col;

  // Load replay rows from a.pend (zero DRAM loads when a.replay == 0).
  if (a.replay > 0) {
    for (int i = 0; i < a.replay; ++i) {
      const float* pe = a.pend + GdnPendAt<Args>(h, i);
      if (t < 128) L.k[i][t] = pe[t];
      if (w == 0) L.v[i][lane] = pe[128 + j_col];
      if (t < 2) L.dec[i][t] = pe[256 + t];
    }
  }

  float wqk[4], wv[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    wqk[u] = a.conv[(size_t)chqk * 4 + u];
    wv[u] = (w == 0) ? a.conv[(size_t)chv * 4 + u] : 0.f;
  }

  constexpr int KH = kHidden / 256;
  __half wa[KH], wb[KH];
  {
    const __half* pa = a.ab + (size_t)h * kHidden;
    const __half* pb = a.ab + (size_t)(kGdnHeads + h) * kHidden;
#pragma unroll
    for (int k = 0; k < KH; ++k) {
      wa[k] = pa[t + 256 * k];
      wb[k] = pb[t + 256 * k];
    }
  }

  const float A_neg = -__expf(a.A_log[h]);
  const float dtb = a.dt_bias[h];

  for (int r = 0; r < a.R; ++r) {
    const int p = a.pos0 + r;
    float cqk = 0.f, cvv = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int back = 3 - e;
      const int rr = r - back;
      if (rr >= 0 || p - back >= 0) {
        const float* src = rr >= 0 ? (a.qkv + (size_t)rr * kGdnQkvWidth)
                                   : (a.hist + (size_t)((p - back) & 15) * kGdnQkvWidth);
        cqk += wqk[e] * src[chqk];
        if (w == 0) cvv += wv[e] * src[chv];
      }
    }
    const float cqk_s = Silu(cqk);
    if (w == 0) L.v[a.replay + r][lane] = Silu(cvv);

    const float* xr = a.x + (size_t)r * kHidden;
    float pa_s = 0.f, pb_s = 0.f;
#pragma unroll
    for (int k = 0; k < KH; ++k) {
      const float xv = xr[t + 256 * k];
      pa_s += __half2float(wa[k]) * xv;
      pb_s += __half2float(wb[k]) * xv;
    }

    const float sqk = WaveSum(GdnVerifyOpaque(cqk_s * cqk_s));
    pa_s = WaveSum(pa_s);
    pb_s = WaveSum(pb_s);
    if (lane == 0) {
      L.u.prep.red[0][w] = hf ? 0.f : sqk;
      L.u.prep.red[1][w] = hf ? sqk : 0.f;
      L.u.prep.red[2][w] = pa_s;
      L.u.prep.red[3][w] = pb_s;
    }
    L.u.prep.raw_qk[t] = cqk_s;
    GdnVerifyBarrier();

    if (hf == 0) {
      L.q[r][j128] = L.u.prep.raw_qk[t] * rsqrtf(GdnVerifySum8(L.u.prep.red[0]) + kEps) * 0.08838834764831845f;
    } else {
      L.k[a.replay + r][j128] = L.u.prep.raw_qk[t] * rsqrtf(GdnVerifySum8(L.u.prep.red[1]) + kEps);
    }
    if (t == 0) {
      const float sp = GdnVerifySum8(L.u.prep.red[2]) + dtb;
      const float softplus = sp > 20.f ? sp : log1pf(expf(sp));
      L.dec[a.replay + r][0] = expf(A_neg * softplus);
      L.dec[a.replay + r][1] = Sigmoid(GdnVerifySum8(L.u.prep.red[3]));
    }
    if (r + 1 < a.R) GdnVerifyBarrier();
  }

  // Ensure L.k, L.q, L.v, L.dec are visible and u.prep is finished before recurrence starts.
  GdnVerifyBarrier();

  // Write each column-block's disjoint pending v slice now (k and dec are shared across cb=0..3
  // and written in Step 3 by is_last after all 4 blocks finish reading a.pend).
  for (int r = a.commit; r < a.R; ++r) {
    float* pe = a.pend + GdnPendAt<Args>(h, r - a.commit);
    const int i = a.replay + r;
    if (w == 0) pe[128 + j_col] = L.v[i][lane];
  }
  // Write qkv ring slots (rows >= 13 write to hist_side when set so 3 prior ring slots stay intact).
  for (int r = 0; r < a.R; ++r) {
    float* hs = (a.hist_side && r >= 13)
                    ? (a.hist_side + (size_t)(r - 13) * kGdnQkvWidth)
                    : (a.hist + (size_t)((a.pos0 + r) & 15) * kGdnQkvWidth);
    const float* qsrc = a.qkv + (size_t)r * kGdnQkvWidth;
    if (w == 0) hs[chv] = qsrc[chv];
    if (cb == 0 && (h % kGdnVPerK) == 0) hs[chqk] = qsrc[chqk];
  }

  // ---- Step 2: Unpack BF16 state and run key-split recurrence ----
  if constexpr (kBf16State) {
    UnpackBf16x8(raw0, S);
    UnpackBf16x8(raw1, S + 8);
  }

  const int row0 = sc.xh_base ? int((a.xh_out - sc.xh_base) / kGdnValueWidth) : 0;

#pragma unroll 1
  for (int i = 0; i < KR; ++i) {
    const float decay = L.dec[i][0];
    const float beta = L.dec[i][1];
    const float cv = L.v[i][lane];
    const float4* k4 = reinterpret_cast<const float4*>(L.k[i] + w * 16);
    float4 kv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) kv[c] = k4[c];

    float mw = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      S[4 * c + 0] *= decay; mw += S[4 * c + 0] * kv[c].x;
      S[4 * c + 1] *= decay; mw += S[4 * c + 1] * kv[c].y;
      S[4 * c + 2] *= decay; mw += S[4 * c + 2] * kv[c].z;
      S[4 * c + 3] *= decay; mw += S[4 * c + 3] * kv[c].w;
    }
    L.u.red[w][lane] = mw;
    GdnVerifyBarrier();

    const float m0 = (L.u.red[0][lane] + L.u.red[1][lane]) + (L.u.red[2][lane] + L.u.red[3][lane]);
    const float m1 = (L.u.red[4][lane] + L.u.red[5][lane]) + (L.u.red[6][lane] + L.u.red[7][lane]);
    const float delta = beta * (cv - (m0 + m1));

    const int r = i - a.replay;
    if (r >= 0) {
      const float4* q4 = reinterpret_cast<const float4*>(L.q[r] + w * 16);
      float yw = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 qv = q4[c];
        S[4 * c + 0] += kv[c].x * delta; yw += S[4 * c + 0] * qv.x;
        S[4 * c + 1] += kv[c].y * delta; yw += S[4 * c + 1] * qv.y;
        S[4 * c + 2] += kv[c].z * delta; yw += S[4 * c + 2] * qv.z;
        S[4 * c + 3] += kv[c].w * delta; yw += S[4 * c + 3] * qv.w;
      }
      GdnVerifyBarrier();  // all waves done reading L.u.red for m before writing y partials
      L.u.red[w][lane] = yw;
      GdnVerifyBarrier();
      if (w == 0) {
        const float y0 = (L.u.red[0][lane] + L.u.red[1][lane]) + (L.u.red[2][lane] + L.u.red[3][lane]);
        const float y1 = (L.u.red[4][lane] + L.u.red[5][lane]) + (L.u.red[6][lane] + L.u.red[7][lane]);
        const float yv = y0 + y1;
        sc.y[(size_t)(row0 + r) * kGdnValueWidth + h * 128 + j_col] = yv;
        const float sq = WaveSum(GdnVerifyOpaque(yv * yv));
        if (lane == 0) sc.yy[((size_t)(row0 + r) * kGdnHeads + h) * 4 + cb] = sq;
      }
      if (i + 1 < KR) GdnVerifyBarrier();  // wave 0 done reading L.u.red for y before next row's m
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        S[4 * c + 0] += kv[c].x * delta;
        S[4 * c + 1] += kv[c].y * delta;
        S[4 * c + 2] += kv[c].z * delta;
        S[4 * c + 3] += kv[c].w * delta;
      }
      if (i + 1 < KR) GdnVerifyBarrier();  // all waves done reading L.u.red for m before next row's m
    }

    if (r >= 0 && r == a.commit - 1) {
      if constexpr (kBf16State) {
        __builtin_amdgcn_raw_buffer_store_b128(PackBf16x8Rne(S), state_rs, jo, w * 4096,
                                               STREAM_STORE ? CACHE : 0);
        __builtin_amdgcn_raw_buffer_store_b128(PackBf16x8Rne(S + 8), state_rs, jo + 2048, w * 4096,
                                               STREAM_STORE ? CACHE : 0);
      } else {
#pragma unroll
        for (int ii = 0; ii < 16; ++ii) {
          const int k_idx = w * 16 + ii;
          __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(S[ii]), state_rs, jo + (k_idx & 7) * 512,
                                                (k_idx >> 3) * 4096, STREAM_STORE ? CACHE : 0);
        }
      }
    }
    if constexpr (kBf16State) {
      if (i < KR - 1) {
#pragma unroll
        for (int e = 0; e < 16; ++e) S[e] = RoundBf16Rne(S[e]);
      }
    }
  }

  // Drain every wave's global stores (state, hist, pend v, sc.y, sc.yy) to L2 before signaling arrival.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();

  // ---- Step 3: Last of the 4 column-blocks runs RMSNorm + Sigmoid(z) + Wht128 -> a.xh_out ----
  __shared__ bool is_last;
  if (t == 0) {
    is_last = __hip_atomic_fetch_add(sc.cnt + bi * kGdnHeads + h, 1u, __ATOMIC_ACQ_REL,
                                     __HIP_MEMORY_SCOPE_AGENT) == 3u;
  }
  __syncthreads();
  if (!is_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (t == 0) sc.cnt[bi * kGdnHeads + h] = 0u;

  // All 4 column-blocks finished reading a.pend before Step 3; write shared k and dec safely now.
  for (int r = a.commit; r < a.R; ++r) {
    float* pe = a.pend + GdnPendAt<Args>(h, r - a.commit);
    const int i = a.replay + r;
    if (t < 128) pe[t] = L.k[i][t];
    if (t < 2) pe[256 + t] = L.dec[i][t];
  }
  GdnVerifyBarrier();  // finish reading L.k before Step 3 reuses L.k[0..7] for o[w][128]

  // Reuse L.k[0..a.R-1][128] as per-row output scratch (all 8 waves run in parallel without reusing slots).
  float gv[4];
  __half sv[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) gv[m] = a.gamma[32 * m + lane];
#ifdef QWEN4_MODEL_TARGET
  if (a.suh_out) LinScaleLane(a.suh_out + h * 128, 4 * lane, sv);
#else
  LinScaleLane(a.suh_out + h * 128, 4 * lane, sv);
#endif

  for (int r = w; r < a.R; r += 8) {
    const float* yyp = sc.yy + ((size_t)(row0 + r) * kGdnHeads + h) * 4;
    const float yy = (yyp[0] + yyp[1]) + (yyp[2] + yyp[3]);
    const float inv_rms = rsqrtf(yy / 128.f + kEps);
    const float* yp = sc.y + (size_t)(row0 + r) * kGdnValueWidth + h * 128;
    const float* zp = a.z + (size_t)r * kGdnValueWidth + h * 128;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int idx = 32 * m + lane;
      const float yn = yp[idx] * inv_rms * gv[m];
      L.k[r][idx] = RoundH(yn * Sigmoid(zp[idx]));
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
    float o4[4], v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o4[i] = L.k[r][4 * lane + i];
    __half* d = a.xh_out + (size_t)r * kGdnValueWidth + h * 128 + lane * 4;
#ifdef QWEN4_MODEL_TARGET
    if (!a.suh_out) {
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = __float2half(o4[i]);
    } else {
      LinInLane(o4, sv, v);
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = GdnVerifyScaleHalf(v[i], kHadNorm);
    }
#else
    LinInLane(o4, sv, v);
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = GdnVerifyScaleHalf(v[i], kHadNorm);
#endif
  }
}

template <class Args>
inline void LaunchGdnVerifySplit(const Args& a, unsigned spans, int max_span_r, int max_span_kr,
                                 int state_cache, const GdnSplitScratch& sc, hipStream_t stream = 0,
                                 bool state_bf16 = false) {
  if (!GdnVerifySplitBoundsValid(spans, max_span_r, max_span_kr, sc.xh_base != nullptr)) {
    std::fprintf(stderr, "LaunchGdnVerifySplit invalid bounds: spans=%u max_r=%d max_kr=%d xh_base=%p\n",
                 spans, max_span_r, max_span_kr, static_cast<const void*>(sc.xh_base));
    std::abort();
  }
  const dim3 grid(kGdnHeads, 4, spans);
  const bool use16 = (max_span_r > 8) || (max_span_kr > 15);
  if (state_bf16) {
    if (use16) {
      if (state_cache == 6) GdnVerifySplitKernel<16, 4, true, Args, uint16_t><<<grid, 256, 0, stream>>>(a, sc);
      else if (state_cache == 4) GdnVerifySplitKernel<16, 4, false, Args, uint16_t><<<grid, 256, 0, stream>>>(a, sc);
      else GdnVerifySplitKernel<16, 0, false, Args, uint16_t><<<grid, 256, 0, stream>>>(a, sc);
    } else {
      if (state_cache == 6) GdnVerifySplitKernel<8, 4, true, Args, uint16_t><<<grid, 256, 0, stream>>>(a, sc);
      else if (state_cache == 4) GdnVerifySplitKernel<8, 4, false, Args, uint16_t><<<grid, 256, 0, stream>>>(a, sc);
      else GdnVerifySplitKernel<8, 0, false, Args, uint16_t><<<grid, 256, 0, stream>>>(a, sc);
    }
    return;
  }
  if (use16) {
    if (state_cache == 6) GdnVerifySplitKernel<16, 4, true, Args, float><<<grid, 256, 0, stream>>>(a, sc);
    else if (state_cache == 4) GdnVerifySplitKernel<16, 4, false, Args, float><<<grid, 256, 0, stream>>>(a, sc);
    else GdnVerifySplitKernel<16, 0, false, Args, float><<<grid, 256, 0, stream>>>(a, sc);
  } else {
    if (state_cache == 6) GdnVerifySplitKernel<8, 4, true, Args, float><<<grid, 256, 0, stream>>>(a, sc);
    else if (state_cache == 4) GdnVerifySplitKernel<8, 4, false, Args, float><<<grid, 256, 0, stream>>>(a, sc);
    else GdnVerifySplitKernel<8, 0, false, Args, float><<<grid, 256, 0, stream>>>(a, sc);
  }
}

}  // namespace crucible
