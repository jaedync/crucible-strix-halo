// GDN verification of packed passes with several spans (R = 1..16 per span): one block of 32 waves for each value head.
// The outputs are bitwise equal to GdnVerifySplitKernel. That kernel repeats the row prep in each of its four column
// blocks, which limits a packed pass. A solo pass gains nothing here: the lookahead helper fetches weights during GDN.
//   - Two coalesced 512 B raw_buffer_load_b128 state loads per thread start before row prep.
//   - Row prep splits by role: 8 waves for q and k, 8 for the decay projection, 8 for the beta projection, and 8 for v
//     and the replay rows. Each input is computed once per head.
//   - Each wave owns 16 key rows x 32 value columns. The recurrence has one barrier per LDS reduction (m, then y).
//   - Wave r runs RMSNorm + Sigmoid(z) + Wht128 -> xh_out for row r.
//   - At most 72 VGPRs and 64 KiB LDS per block, so two blocks fit on a WGP.
#pragma once

#include "../exl3/plans.h"
#include "gdn_strip.h"
#include "gdn_verify.h"

namespace crucible {

inline constexpr int kGdnHeadThreads = 1024;  // 32 waves for one value head

template <int MAX_R>
struct alignas(16) GdnHeadLds {
  static constexpr int kMaxKr = 2 * MAX_R - 1;  // 15 for MAX_R=8, 31 for MAX_R=16
  float k[kMaxKr][kGdnDim];     // normalized k: replay [0..replay-1], forward [replay..KR-1]
  float v[kMaxKr][kGdnDim];     // v; the output stage reuses the first R rows
  float q[MAX_R][kGdnDim];      // normalized and scaled q; the recurrence replaces row r with y
  float dec[kMaxKr][2];         // decay, beta
  float yy[MAX_R][4];           // y^2 wave sums
  // Two banks keep the partials of one step readable while the waves write
  // the next step, so one barrier per reduction is enough.
  union {
    float prep[MAX_R][3][8];    // row prep: q^2 and k^2, a and b wave sums
    float red[2][4][8][32];     // recurrence: m and y wave partials of each column block
  } u;
};
// Two blocks share the 128 KiB LDS and the 64 waves of a WGP.
static_assert(sizeof(GdnHeadLds<16>) <= 65536);

template <int MAX_R, int CACHE = 0, bool STREAM_STORE = false, class Args = GdnArgs, class StateT = float>
__global__ void __launch_bounds__(kGdnHeadThreads) GdnVerifyHeadKernel(Args args) {
  static_assert(sizeof(StateT) == sizeof(float) || sizeof(StateT) == sizeof(uint16_t));
  static_assert(MAX_R == 8 || MAX_R == 16);
  constexpr bool kBf16State = sizeof(StateT) == sizeof(uint16_t);

  const GdnArgs a = GdnRowArgs(args, blockIdx.y);
  const int h = blockIdx.x, kh = h / kGdnVPerK;
  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x >> 5)), lane = threadIdx.x & 31;
  const int cb = wave >> 3, w = wave & 7;      // state role: 32 value columns, 16 key rows
  const int j_col = cb * 32 + lane;
  const int t = threadIdx.x & 255;             // thread of one prep role
  const int KR = a.replay + a.R;

  if (cb == 0 && blockIdx.y == 0) PublishWeights(a.ab);

  // ---- Step 0: start the state loads first, so that they fly during row prep ----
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

  __shared__ GdnHeadLds<MAX_R> L;

  // ---- Step 1: row prep. Each group of 8 waves has one role: q and k conv, a, b, or v conv and replay ----
  const auto conv = [&](int ch, int r) {
    const float4 wc = *reinterpret_cast<const float4*>(a.conv + (size_t)ch * 4);
    const float tap[4] = {wc.x, wc.y, wc.z, wc.w};
    float c = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int rr = r - 3 + e, p = a.pos0 + rr;
      if (rr >= 0 || p >= 0)
        c += tap[e] * (rr >= 0 ? a.qkv + (size_t)rr * kGdnQkvWidth : a.hist + (size_t)(p & 15) * kGdnQkvWidth)[ch];
    }
    return Silu(c);
  };
  const int hf = t >> 7, j128 = t & 127;
  const int chqk = hf * kGdnKeyWidth + kh * 128 + j128, chv = 2 * kGdnKeyWidth + h * 128 + j128;
  if (cb == 0) {
    for (int r = 0; r < a.R; ++r) {
      const float c = conv(chqk, r);
      (hf ? L.k[a.replay + r] : L.q[r])[j128] = c;
      const float s = WaveSum(GdnVerifyOpaque(c * c));
      if (lane == 0) L.u.prep[r][0][w] = s;
    }
  } else if (cb < 3) {
    constexpr int KH = kHidden / 256;
    const __half* pw = a.ab + (size_t)((cb - 1) * kGdnHeads + h) * kHidden + t;
    __half wt[KH];
#pragma unroll
    for (int k = 0; k < KH; ++k) wt[k] = pw[256 * k];
    for (int r = 0; r < a.R; ++r) {
      const float* xr = a.x + (size_t)r * kHidden + t;
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < KH; ++k) s += __half2float(wt[k]) * xr[256 * k];
      s = WaveSum(s);
      if (lane == 0) L.u.prep[r][cb][w] = s;
    }
  } else if (w < 4) {
    for (int r = 0; r < a.R; ++r) L.v[a.replay + r][j128] = conv(chv, r);
  } else {
    for (int i = 0; i < a.replay; ++i) {
      const float* pe = a.pend + GdnPendAt<Args>(h, i);
      L.k[i][j128] = pe[j128];
      L.v[i][j128] = pe[128 + j128];
      if (w == 4 && lane < 2) L.dec[i][lane] = pe[256 + lane];
    }
  }
  GdnVerifyBarrier();
  if (cb == 0) {
    for (int r = 0; r < a.R; ++r) {
      const float* red = L.u.prep[r][0] + (w & 4);
      const float n = rsqrtf(((((0.f + red[0]) + red[1]) + red[2]) + red[3]) + kEps);
      if (hf == 0) L.q[r][j128] = L.q[r][j128] * n * 0.08838834764831845f;
      else L.k[a.replay + r][j128] = L.k[a.replay + r][j128] * n;
    }
  } else if (wave == 8 && lane < a.R) {
    const float sp = GdnVerifySum8(L.u.prep[lane][1]) + a.dt_bias[h];
    const float softplus = sp > 20.f ? sp : log1pf(expf(sp));
    L.dec[a.replay + lane][0] = expf(-__expf(a.A_log[h]) * softplus);
    L.dec[a.replay + lane][1] = Sigmoid(GdnVerifySum8(L.u.prep[lane][2]));
  } else if (cb >= 2) {
    // The replay rows are in LDS. Write the pending rows and the qkv ring (rows >= 13 go to hist_side when set,
    // so that the 3 ring rows before the span stay intact). Wave roles: q ring, k ring; v pending and ring.
    if (cb == 3 && w < 4) {
      for (int r = a.commit; r < a.R; ++r)
        a.pend[GdnPendAt<Args>(h, r - a.commit) + 128 + j128] = L.v[a.replay + r][j128];
    }
    if ((cb == 3 && w < 4) || (cb == 2 && h % kGdnVPerK == 0)) {
      const int ch = cb == 3 ? chv : chqk;
      for (int r = 0; r < a.R; ++r) {
        float* hs = a.hist_side && r >= 13 ? a.hist_side + (size_t)(r - 13) * kGdnQkvWidth
                                           : a.hist + (size_t)((a.pos0 + r) & 15) * kGdnQkvWidth;
        hs[ch] = a.qkv[(size_t)r * kGdnQkvWidth + ch];
      }
    }
  }
  GdnVerifyBarrier();
  if (cb == 0) {
    for (int r = a.commit; r < a.R; ++r) {
      float* pe = a.pend + GdnPendAt<Args>(h, r - a.commit);
      if (hf == 0) pe[j128] = L.k[a.replay + r][j128];
      else if (j128 < 2) pe[256 + j128] = L.dec[a.replay + r][j128];
    }
  }

  // ---- Step 2: unpack the BF16 state and run the key-split recurrence ----
  if constexpr (kBf16State) {
    UnpackBf16x8(raw0, S);
    UnpackBf16x8(raw1, S + 8);
  }

#pragma unroll 1
  for (int i = 0; i < KR; ++i) {
    const float decay = L.dec[i][0];
    const float beta = L.dec[i][1];
    const float cv = L.v[i][j_col];
    const float4* k4 = reinterpret_cast<const float4*>(L.k[i] + w * 16);
    float4 kv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) kv[c] = k4[c];

    const float mw = GdnStripDecay(S, kv, decay);
    // Replay rows alternate the banks. A forward row keeps m in the bank that
    // the last replay row left free and writes y to the other bank.
    const int bank = min(i, a.replay) & 1;
    const float (&mr)[8][32] = L.u.red[bank][cb];
    L.u.red[bank][cb][w][lane] = mw;
    GdnVerifyBarrier();

    const float m0 = (mr[0][lane] + mr[1][lane]) + (mr[2][lane] + mr[3][lane]);
    const float m1 = (mr[4][lane] + mr[5][lane]) + (mr[6][lane] + mr[7][lane]);
    const float delta = beta * (cv - (m0 + m1));

    const int r = i - a.replay;
    if (r >= 0) {
      const float4* q4 = reinterpret_cast<const float4*>(L.q[r] + w * 16);
      const float yw = GdnStripUpdate(S, kv, delta, q4);
      const float (&yr)[8][32] = L.u.red[bank ^ 1][cb];
      L.u.red[bank ^ 1][cb][w][lane] = yw;
      GdnVerifyBarrier();  // also ends the m and q reads, so the next row can write m and this row can store y
      if (w == 0) {
        const float y0 = (yr[0][lane] + yr[1][lane]) + (yr[2][lane] + yr[3][lane]);
        const float y1 = (yr[4][lane] + yr[5][lane]) + (yr[6][lane] + yr[7][lane]);
        const float yv = y0 + y1;
        L.q[r][j_col] = yv;
        const float sq = WaveSum(GdnVerifyOpaque(yv * yv));
        if (lane == 0) L.yy[r][cb] = sq;
      }
    } else {
      GdnStripUpdate(S, kv, delta);
    }

    if (r >= 0 && r == a.commit - 1) GdnStripStore<StateT, STREAM_STORE ? CACHE : 0>(S, state_rs, jo, w);
    if constexpr (kBf16State) {
      if (i < KR - 1) {
        // A finite m partial and a finite delta exclude NaN in this wave's new
        // state. Then the rounding needs no NaN select.
        const bool special = !__builtin_isfinite(mw) || !__builtin_isfinite(delta);
        if (__builtin_expect(__builtin_amdgcn_ballot_w32(special) != 0, 0)) {
#pragma unroll
          for (int e = 0; e < 16; ++e) S[e] = RoundBf16Rne(S[e]);
        } else {
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            const uint32_t u = __float_as_uint(S[e]);
            S[e] = __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
          }
        }
      }
    }
  }
  GdnVerifyBarrier();

  // ---- Step 3: wave r runs RMSNorm + Sigmoid(z) + Wht128 for row r -> a.xh_out ----
  if (wave >= a.R) return;
  const int r = wave;
  float gv[4];
  __half sv[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) gv[m] = a.gamma[32 * m + lane];
#ifdef QWEN4_MODEL_TARGET
  if (a.suh_out) LinScaleLane(a.suh_out + h * 128, 4 * lane, sv);
#else
  LinScaleLane(a.suh_out + h * 128, 4 * lane, sv);
#endif
  const float yy = (L.yy[r][0] + L.yy[r][1]) + (L.yy[r][2] + L.yy[r][3]);
  const float inv_rms = rsqrtf(yy / 128.f + kEps);
  const float* zp = a.z + (size_t)r * kGdnValueWidth + h * 128;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int idx = 32 * m + lane;
    const float yn = L.q[r][idx] * inv_rms * gv[m];
    L.v[r][idx] = RoundH(yn * Sigmoid(zp[idx]));
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
  float o4[4], v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) o4[i] = L.v[r][4 * lane + i];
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

}  // namespace crucible
