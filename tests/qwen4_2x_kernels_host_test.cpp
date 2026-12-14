// Pure-host C++20 unit tests verifying exact bit-level indexing, reduction order, and numerical
// invariants for the v0.44.26 Qwen4 2x structural breakthroughs:
//   1. MtpPrepKernel 256-thread vs 1024-thread exact bit-for-bit (0 ULP) BlockSum<1024> parity
//      on both Qwen4 (2048/8192) and Flash-Next (2560/10240).
//   2. HcQ8WmmaHiLo FP16 hi+lo residual splitting accuracy (<1e-6 rel_l2 even on 80x outliers).
//   3. DFlashQ4 coalesced 512 B WMMA tile-major layout + unpack bijection vs DFlashQ4GemvRefHost.
//   4. DraftQ2 coalesced 512 B tile-pair reorder + exact 2-sub FP16 unpack + xs staging bijection
//      vs DraftQDotRef for both Qwen4 (kHidden=2048) and Flash-Next (kHidden=2560), including AppendBlocks.
//   5. GdnVerifySplit ring-slot non-aliasing bound (R <= kSpecSpanMax = 13) and pend-write ordering.
//   6. DFlashSlidingAttnGqa causal window + Split-K online-softmax parity across R = 1..16.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../engine/runtime/draft_quant_host.h"
#include "../engine/runtime/qwen4_dflash2_quant.h"
#include "../engine/runtime/spec_span.h"

namespace {

using namespace crucible;
using namespace crucible::qwen4;

uint32_t FloatBits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

float BitsFloat(uint32_t u) {
  float x = 0.f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

// Exact host simulation of gfx1151 32-lane butterfly WaveSum (xor 16, 8, 4, 2, 1).
float SimWaveSum32(const float v[32]) {
  float cur[32];
  for (int i = 0; i < 32; ++i) cur[i] = v[i];
  for (int mask : {16, 8, 4, 2, 1}) {
    float nxt[32];
    for (int i = 0; i < 32; ++i) nxt[i] = cur[i] + cur[i ^ mask];
    for (int i = 0; i < 32; ++i) cur[i] = nxt[i];
  }
  return cur[0];
}

void TestMtpPrep256BitExact() {
  std::mt19937 rng(20260426);
  std::normal_distribution<float> nd(0.f, 3.5f);
  for (auto [hidden, wide] : std::array<std::pair<int, int>, 2>{{{2048, 8192}, {2560, 10240}}}) {
    std::vector<uint16_t> emb(hidden);
    std::vector<float> stack(wide);
    for (int i = 0; i < hidden; ++i) {
      float v = nd(rng);
      if (i % 97 == 0) v *= 40.f;  // outlier stress
      uint32_t u = FloatBits(v);
      emb[i] = uint16_t(u >> 16);
    }
    for (int i = 0; i < wide; ++i) {
      stack[i] = nd(rng) * ((i % 131 == 0) ? 50.f : 1.f);
    }

    // Reference 1024-thread BlockSum<1024> order: 32 waves of 32 lanes, summed in wave order 0..31.
    float ref_red_e[32]{}, ref_red_h[32]{};
    for (int wave = 0; wave < 32; ++wave) {
      float le[32]{}, lh[32]{};
      for (int lane = 0; lane < 32; ++lane) {
        const int t = wave * 32 + lane;
        float se = 0.f, sh = 0.f;
        for (int d = t; d < hidden; d += 1024) {
          const float v = BitsFloat(uint32_t(emb[d]) << 16);
          se += v * v;
        }
        for (int c = t; c < wide; c += 1024) sh += stack[c] * stack[c];
        le[lane] = se;
        lh[lane] = sh;
      }
      ref_red_e[wave] = SimWaveSum32(le);
      ref_red_h[wave] = SimWaveSum32(lh);
    }
    float ref_se = 0.f, ref_sh = 0.f;
    for (int i = 0; i < 32; ++i) {
      ref_se += ref_red_e[i];
      ref_sh += ref_red_h[i];
    }

    // New 256-thread MtpPrepKernel: 8 waves x 4 quarters -> red[q * 8 + w], summed 0..31.
    float got_red_e[32]{}, got_red_h[32]{};
    for (int q = 0; q < 4; ++q) {
      for (int w = 0; w < 8; ++w) {
        float le[32]{}, lh[32]{};
        for (int lane = 0; lane < 32; ++lane) {
          const int vt = (w * 32 + lane) + 256 * q;
          float se = 0.f, sh = 0.f;
          for (int d = vt; d < hidden; d += 1024) {
            const float v = BitsFloat(uint32_t(emb[d]) << 16);
            se += v * v;
          }
          for (int c = vt; c < wide; c += 1024) sh += stack[c] * stack[c];
          le[lane] = se;
          lh[lane] = sh;
        }
        got_red_e[q * 8 + w] = SimWaveSum32(le);
        got_red_h[q * 8 + w] = SimWaveSum32(lh);
      }
    }
    float got_se = 0.f, got_sh = 0.f;
    for (int i = 0; i < 32; ++i) {
      assert(FloatBits(got_red_e[i]) == FloatBits(ref_red_e[i]));
      assert(FloatBits(got_red_h[i]) == FloatBits(ref_red_h[i]));
      got_se += got_red_e[i];
      got_sh += got_red_h[i];
    }
    assert(FloatBits(got_se) == FloatBits(ref_se));
    assert(FloatBits(got_sh) == FloatBits(ref_sh));
  }
}

void TestHcHiLoSplitPrecision() {
  constexpr float kResScale = 4096.f;
  constexpr float kInvRes = 1.f / kResScale;
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.f, 1.f);
  constexpr int K = 2048, M = 64;
  std::vector<float> h(K);
  for (int i = 0; i < K; ++i) h[i] = nd(rng) * ((i % 257 == 0) ? 80.f : 1.f);  // 80x outlier channels
  double ref_sq = 0.0, hilo_err_sq = 0.0, hionly_err_sq = 0.0;
  for (int m = 0; m < M; ++m) {
    double ref = 0.0;
    float hi_acc = 0.f, lo_acc = 0.f;
    for (int i = 0; i < K; ++i) {
      const float w_h = DFlashFp16ToFloatHost(DFlashFloatToFp16Host(nd(rng) * 0.1f));
      ref += double(h[i]) * double(w_h);
      const float hh = DFlashFp16ToFloatHost(DFlashFloatToFp16Host(h[i]));
      const float hl = DFlashFp16ToFloatHost(DFlashFloatToFp16Host((h[i] - hh) * kResScale));
      hi_acc += hh * w_h;
      lo_acc += hl * w_h;
    }
    const float hi_lo = hi_acc + lo_acc * kInvRes;
    ref_sq += ref * ref;
    hilo_err_sq += (double(hi_lo) - ref) * (double(hi_lo) - ref);
    hionly_err_sq += (double(hi_acc) - ref) * (double(hi_acc) - ref);
  }
  const double rel_hilo = std::sqrt(hilo_err_sq / ref_sq);
  const double rel_hionly = std::sqrt(hionly_err_sq / ref_sq);
  assert(rel_hilo < 1e-6);
  assert(rel_hilo * 100.0 < rel_hionly);
}

void TestDFlashQ4TileMajorBijection() {
  constexpr int O = 32, I = 512, R = 13;
  constexpr int G = I / kDFlashQ4GroupSize;  // 8
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 0.3f);

  std::vector<uint16_t> w_bf16(size_t(O) * I);
  for (uint16_t& v : w_bf16) v = uint16_t(FloatBits(nd(rng)) >> 16);
  std::vector<float> x(size_t(R) * I);
  for (float& v : x) v = nd(rng);

  std::vector<uint32_t> row_w;
  std::vector<uint16_t> row_s;
  DFlashQ4QuantizeMatrixHost(w_bf16.data(), O, I, row_w, row_s);
  std::vector<float> y_ref(size_t(R) * O, 0.f);
  DFlashQ4GemvRefHost(row_w.data(), row_s.data(), x.data(), I, y_ref.data(), O, I, R, false);

  // Pack into exact coalesced 512 B WMMA tile-major layout matching DFlashQuantizeBf16ToQ4Kernel.
  assert(DFlashQ4WordsBytes(O, I) == size_t(O / 16) * G * 32 * 16);
  assert(DFlashQ4ScalesBytes(O, I) == size_t(O / 16) * G * 16 * 2);
  std::vector<std::array<uint32_t, 4>> tiled_w(size_t(O / 16) * G * 32);
  std::vector<uint16_t> tiled_s(size_t(O / 16) * G * 16);
  for (int row = 0; row < O; ++row) {
    const int tile = row >> 4, r16 = row & 15;
    for (int g = 0; g < G; ++g) {
      const size_t base_g = size_t(tile) * G + g;
      const uint32_t* p = row_w.data() + (size_t(row) * G + g) * 8;
      tiled_w[base_g * 32 + r16] = {p[0], p[1], p[2], p[3]};
      tiled_w[base_g * 32 + 16 + r16] = {p[4], p[5], p[6], p[7]};
      tiled_s[base_g * 16 + r16] = row_s[size_t(row) * G + g];
    }
  }

  // Simulate DFlashQ4WmmaKernel staging + swizzled LDS + 4-wave K-quarter WMMA reduction.
  double max_abs = 0.0, err_sq = 0.0, ref_sq = 0.0;
  for (int tile = 0; tile < O / 16; ++tile) {
    float acc[4][16][16]{};  // [wave][r][col16]
    // Stage x into swizzled FP16 LDS as[16][512]
    float as[16][512]{};
    for (int r = 0; r < R; ++r) {
      for (int t = 0; t < 128; ++t) {
        const int st_chunk = t >> 1, st_sub = t & 1;
        for (int e = 0; e < 4; ++e) {
          const float h = DFlashFp16ToFloatHost(DFlashFloatToFp16Host(x[size_t(r) * I + t * 4 + e]));
          as[r][(st_chunk ^ (r & 7)) * 8 + st_sub * 4 + e] = h;
        }
      }
    }
    for (int w = 0; w < 4; ++w) {
      const int g0 = w * 2;
      for (int col16 = 0; col16 < 16; ++col16) {
        const size_t tb = size_t(tile) * G;
        const float sa = DFlashFp16ToFloatHost(tiled_s[(tb + g0) * 16 + col16]);
        const float sb = DFlashFp16ToFloatHost(tiled_s[(tb + g0 + 1) * 16 + col16]);
        const auto qa0 = tiled_w[(tb + g0) * 32 + col16];
        const auto qa1 = tiled_w[(tb + g0) * 32 + 16 + col16];
        const auto qb0 = tiled_w[(tb + g0 + 1) * 32 + col16];
        const auto qb1 = tiled_w[(tb + g0 + 1) * 32 + 16 + col16];
        const std::array<std::pair<uint32_t, uint32_t>, 8> ktiles = {{
            {qa0[0], qa0[1]}, {qa0[2], qa0[3]}, {qa1[0], qa1[1]}, {qa1[2], qa1[3]},
            {qb0[0], qb0[1]}, {qb0[2], qb0[3]}, {qb1[0], qb1[1]}, {qb1[2], qb1[3]},
        }};
        for (int s = 0; s < 8; ++s) {
          float bw[16];
          DFlashQ4UnpackWordHost(ktiles[s].first, bw);
          DFlashQ4UnpackWordHost(ktiles[s].second, bw + 8);
          const float sc = (s < 4) ? sa : sb;
          for (int k = 0; k < 16; ++k) bw[k] = DFlashFp16ToFloatHost(DFlashFloatToFp16Host(bw[k] * sc));
          const int c0 = w * 16 + s * 2;
          for (int r = 0; r < R; ++r) {
            const int r_sw = r & 7;
            for (int k = 0; k < 8; ++k) {
              acc[w][r][col16] += as[r][(c0 ^ r_sw) * 8 + k] * bw[k];
              acc[w][r][col16] += as[r][((c0 + 1) ^ r_sw) * 8 + k] * bw[8 + k];
            }
          }
        }
      }
    }
    for (int r = 0; r < R; ++r) {
      for (int ec = 0; ec < 16; ++ec) {
        const float got = (acc[0][r][ec] + acc[1][r][ec]) + (acc[2][r][ec] + acc[3][r][ec]);
        const float ref = y_ref[size_t(r) * O + tile * 16 + ec];
        const double diff = double(got) - double(ref);
        max_abs = std::max(max_abs, std::fabs(diff));
        err_sq += diff * diff;
        ref_sq += double(ref) * double(ref);
      }
    }
  }
  const double rel_l2 = std::sqrt(err_sq / ref_sq);
  assert(rel_l2 < 1e-3 && max_abs < 5e-3);
}

void TestDraftQ2TilePairBijection() {
  // Verify DraftQ2Unpack16 two-subtraction FP16 exactness for all 4 possible 2-bit codes {0,1,2,3}.
  for (uint32_t q = 0; q < 4; ++q) {
    const uint16_t raw = uint16_t(0x6400u | q);
    const float step1 = DFlashFp16ToFloatHost(raw) - 1024.f;
    const float step2 = DFlashFp16ToFloatHost(DFlashFloatToFp16Host(step1)) - 1.5f;
    const float exact = float(q) - 1.5f;
    assert(step2 == exact);
  }

  // Test both Qwen4 (kHidden=2048, L=32) and Flash-Next (kHidden=2560, L=40) with AppendBlocks offset.
  std::mt19937 rng(98765);
  std::normal_distribution<float> nd(0.f, 0.25f);
  for (int hidden : {2048, 2560}) {
    const int L = DraftQLoads(hidden, 2);
    const int LP = L / 2;
    const int kChunks = L / 8;
    const int wpr = DraftQWords(hidden, 2);
    const int ng = DraftQScales(hidden, 2);
    constexpr int kBlocks = 2;  // simulate initial block 0 + AppendBlocks at dst_block0 = 1
    const int V = kBlocks * 128;

    std::vector<uint32_t> words(size_t(V) * wpr);
    std::vector<_Float16> scales(size_t(V) * ng);
    std::vector<float> row_w(hidden);
    for (int r = 0; r < V; ++r) {
      for (int e = 0; e < hidden; ++e) row_w[e] = nd(rng);
      DraftQuantRow(row_w.data(), hidden, 2, words.data() + size_t(r) * wpr, scales.data() + size_t(r) * ng);
    }

    // Reorder block-by-block exactly like QuantizeAndUpload (verifies AppendBlocks offset equality).
    std::vector<uint32_t> wt_dev(size_t(V) * wpr, 0u);
    std::vector<_Float16> st_dev(size_t(V) * ng, (_Float16)0.f);
    for (int b = 0; b < kBlocks; ++b) {
      const size_t dst_row = size_t(b) * 128;
      constexpr size_t n_tiles = 128 / 16;
      for (size_t tile = 0; tile < n_tiles; ++tile) {
        for (int gp = 0; gp < LP; ++gp) {
          for (int r16 = 0; r16 < 16; ++r16) {
            const size_t src_row = dst_row + tile * 16 + r16;
            const size_t dst_g0 = (tile * LP + gp) * 32 + r16;
            const size_t dst_g1 = dst_g0 + 16;
            for (int k = 0; k < 4; ++k) {
              wt_dev[dst_row * wpr + dst_g0 * 4 + k] = words[(src_row * L + gp * 2 + 0) * 4 + k];
              wt_dev[dst_row * wpr + dst_g1 * 4 + k] = words[(src_row * L + gp * 2 + 1) * 4 + k];
            }
            st_dev[dst_row * ng + dst_g0] = scales[src_row * L + gp * 2 + 0];
            st_dev[dst_row * ng + dst_g1] = scales[src_row * L + gp * 2 + 1];
          }
        }
      }
    }

    // Simulate DraftQ2WmmaKernel for n = 13 rows on tile 11 (inside block 1, appended!).
    constexpr int N = 13;
    std::vector<_Float16> xh(size_t(N) * hidden);
    for (_Float16& v : xh) v = (_Float16)nd(rng);
    const int tile = 11;  // block 1, wave 3
    float acc[N][16]{};
    const size_t tile_base = size_t(tile) * LP;
    for (int ch = 0; ch < kChunks; ++ch) {
      float xs[16][512]{};
      for (int r = 0; r < N; ++r) {
        for (int t = 0; t < 256; ++t) {
          const int g_local_st = t & 7, q_st = t >> 3;
          const int g_st = ch * 8 + g_local_st;
          const int pair_idx = q_st * L + g_st;
          const int dst_e = g_local_st * 64 + 2 * q_st;
          const int st_c8 = dst_e >> 3, st_sub2 = (dst_e >> 1) & 3;
          xs[r][(st_c8 ^ (r & 7)) * 8 + st_sub2 * 2 + 0] = float(xh[size_t(r) * hidden + 2 * pair_idx + 0]);
          xs[r][(st_c8 ^ (r & 7)) * 8 + st_sub2 * 2 + 1] = float(xh[size_t(r) * hidden + 2 * pair_idx + 1]);
        }
      }
      const int gp0 = ch * 4;
      for (int p = 0; p < 4; ++p) {
        for (int col16 = 0; col16 < 16; ++col16) {
          const size_t idx0 = (tile_base + gp0 + p) * 32 + col16;
          const size_t idx1 = idx0 + 16;
          const float sa = float(st_dev[idx0]);
          const float sb = float(st_dev[idx1]);
          uint32_t words8[8];
          for (int k = 0; k < 4; ++k) {
            words8[k] = wt_dev[idx0 * 4 + k];
            words8[4 + k] = wt_dev[idx1 * 4 + k];
          }
          for (int idx = 0; idx < 8; ++idx) {
            const int gl = p * 2 + (idx >> 2), wi = idx & 3;
            const float sc = (idx < 4) ? sa : sb;
            float bw[16];
            for (int jj = 0; jj < 8; ++jj) {
              const uint32_t q0 = (words8[idx] >> (jj * 2)) & 3u;
              const uint32_t q1 = (words8[idx] >> (16 + jj * 2)) & 3u;
              bw[2 * jj + 0] = DFlashFp16ToFloatHost(DFlashFloatToFp16Host((float(q0) - 1.5f) * sc));
              bw[2 * jj + 1] = DFlashFp16ToFloatHost(DFlashFloatToFp16Host((float(q1) - 1.5f) * sc));
            }
            const int c0 = gl * 8 + wi * 2;
            for (int r = 0; r < N; ++r) {
              const int r_sw = r & 7;
              for (int k = 0; k < 8; ++k) {
                acc[r][col16] += xs[r][(c0 ^ r_sw) * 8 + k] * bw[k];
                acc[r][col16] += xs[r][((c0 + 1) ^ r_sw) * 8 + k] * bw[8 + k];
              }
            }
          }
        }
      }
    }
    double max_diff = 0.0;
    for (int r = 0; r < N; ++r) {
      for (int col16 = 0; col16 < 16; ++col16) {
        const int tok = tile * 16 + col16;
        const float ref = DraftQDotRef(words.data() + size_t(tok) * wpr, scales.data() + size_t(tok) * ng,
                                       xh.data() + size_t(r) * hidden, hidden, 2);
        max_diff = std::max(max_diff, std::fabs(double(acc[r][col16] - ref)));
      }
    }
    assert(max_diff < 3e-2);
  }
}

void TestGdnHistRingNonAliasingBound() {
  // Confirm why GdnVerifySplit caps active forwards at R <= kSpecSpanMax (13):
  // 16-slot ring buffer reads up to 3 prior slots (pos0 - 3 .. pos0 - 1).
  static_assert(kSpecSpanMax == 13);
  for (int pos0 = 3; pos0 < 32; ++pos0) {
    for (int R = 1; R <= kSpecSpanMax; ++R) {
      bool read_slots[16]{};
      for (int r = 0; r < R; ++r) {
        for (int back = 1; back <= 3; ++back) {
          if (r - back < 0) read_slots[(pos0 + r - back) & 15] = true;
        }
      }
      for (int r = 0; r < R; ++r) assert(!read_slots[(pos0 + r) & 15]);
    }
    // And verify R = 14 WOULD alias (pos0 - 3) & 15 == (pos0 + 13) & 15.
    assert(((pos0 - 3) & 15) == ((pos0 + 13) & 15));
  }
}

void TestDFlashSlidingAttnGqaMath() {
  // Verify multi-row GQA tiling + Split-K online-softmax merge against scalar causal reference.
  std::mt19937 rng(5555);
  std::normal_distribution<float> nd(0.f, 0.3f);
  constexpr int kWin = 2048, kDim = 128, kSplits = 8;
  for (auto [end_ctx, rows] : std::array<std::pair<int, int>, 3>{{{0, 8}, {64, 13}, {300, 16}}}) {
    const int start_ctx = std::max(0, end_ctx - kWin);
    const bool split_out = (end_ctx - start_ctx) >= kDFlashAttnSplitMinWin;
    const int splits = split_out ? kSplits : 1;

    std::vector<float> Q(size_t(rows) * kDim), Kb(size_t(rows) * kDim), Vb(size_t(rows) * kDim);
    std::vector<float> Kc(size_t(kWin) * kDim), Vc(size_t(kWin) * kDim);
    for (float& v : Q) v = nd(rng);
    for (float& v : Kb) v = nd(rng);
    for (float& v : Vb) v = nd(rng);
    for (float& v : Kc) v = DFlashQuantRoundBf16Host(nd(rng));
    for (float& v : Vc) v = DFlashQuantRoundBf16Host(nd(rng));

    // Scalar reference per row r
    std::vector<float> y_ref(size_t(rows) * kDim, 0.f);
    for (int r = 0; r < rows; ++r) {
      const int sp = std::max(start_ctx, end_ctx + r - kWin + 1);
      float m = -INFINITY, l = 0.f;
      std::vector<float> acc(kDim, 0.f);
      auto step = [&](const float* k, const float* v) {
        float dot = 0.f;
        for (int d = 0; d < kDim; ++d) dot += Q[size_t(r) * kDim + d] * k[d];
        const float sc = dot * kDFlashAttnScaleLog2E;
        const float mn = std::max(m, sc);
        const float a = std::exp2(m - mn), b = std::exp2(sc - mn);
        l = l * a + b;
        for (int d = 0; d < kDim; ++d) acc[d] = acc[d] * a + b * v[d];
        m = mn;
      };
      for (int p = sp; p < end_ctx; ++p)
        step(Kc.data() + size_t(p & (kWin - 1)) * kDim, Vc.data() + size_t(p & (kWin - 1)) * kDim);
      for (int j = 0; j <= r; ++j)
        step(Kb.data() + size_t(j) * kDim, Vb.data() + size_t(j) * kDim);
      for (int d = 0; d < kDim; ++d) y_ref[size_t(r) * kDim + d] = acc[d] / l;
    }

    // Simulated DFlashSlidingAttnGqaKernel + DFlashSlidingAttnReduceKernel (4-row groups, splits)
    std::vector<float> y_got(size_t(rows) * kDim, 0.f);
    std::vector<float> p_acc(size_t(rows) * splits * kDim, 0.f);
    std::vector<float> p_ml(size_t(rows) * splits * 2, 0.f);
    for (int r0 = 0; r0 < rows; r0 += 4) {
      const int nr = std::min(4, rows - r0);
      int start_p[4];
      for (int u = 0; u < 4; ++u)
        start_p[u] = (u < nr) ? std::max(start_ctx, end_ctx + r0 + u - kWin + 1) : end_ctx;
      const int p_min = start_p[0];
      const int win_len = std::max(0, end_ctx - p_min);
      const int chunk = split_out ? ((win_len + splits - 1) / splits) : win_len;
      for (int s = 0; s < splits; ++s) {
        const int p0 = split_out ? (p_min + s * chunk) : p_min;
        const int p1 = split_out ? std::min(end_ctx, p0 + chunk) : end_ctx;
        float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float l[4] = {0.f, 0.f, 0.f, 0.f};
        float acc[4][kDim]{};
        auto step_u = [&](int u, const float* k, const float* v) {
          float dot = 0.f;
          for (int d = 0; d < kDim; ++d) dot += Q[size_t(r0 + u) * kDim + d] * k[d];
          const float sc = dot * kDFlashAttnScaleLog2E;
          const float mn = std::max(m[u], sc);
          const float a = std::exp2(m[u] - mn), b = std::exp2(sc - mn);
          l[u] = l[u] * a + b;
          for (int d = 0; d < kDim; ++d) acc[u][d] = acc[u][d] * a + b * v[d];
          m[u] = mn;
        };
        for (int p = p0; p < p1; ++p) {
          const float* k = Kc.data() + size_t(p & (kWin - 1)) * kDim;
          const float* v = Vc.data() + size_t(p & (kWin - 1)) * kDim;
          for (int u = 0; u < nr; ++u) if (p >= start_p[u]) step_u(u, k, v);
        }
        if (!split_out || s == splits - 1) {
          for (int j = 0; j < r0 + nr; ++j)
            for (int u = 0; u < nr; ++u)
              if (j <= r0 + u) step_u(u, Kb.data() + size_t(j) * kDim, Vb.data() + size_t(j) * kDim);
        }
        for (int u = 0; u < nr; ++u) {
          const int r = r0 + u;
          if (split_out) {
            const size_t idx = size_t(r) * splits + s;
            std::copy(acc[u], acc[u] + kDim, p_acc.data() + idx * kDim);
            p_ml[idx * 2 + 0] = m[u];
            p_ml[idx * 2 + 1] = l[u];
          } else {
            for (int d = 0; d < kDim; ++d) y_got[size_t(r) * kDim + d] = acc[u][d] / l[u];
          }
        }
      }
    }
    if (split_out) {
      for (int r = 0; r < rows; ++r) {
        float ma = -INFINITY;
        for (int s = 0; s < splits; ++s) ma = std::max(ma, p_ml[(size_t(r) * splits + s) * 2 + 0]);
        float la = 0.f;
        float acc[kDim]{};
        for (int s = 0; s < splits; ++s) {
          const size_t idx = size_t(r) * splits + s;
          const float ls = p_ml[idx * 2 + 1];
          if (ls != 0.f) {
            const float w = std::exp2(p_ml[idx * 2 + 0] - ma);
            la += ls * w;
            for (int d = 0; d < kDim; ++d) acc[d] += p_acc[idx * kDim + d] * w;
          }
        }
        for (int d = 0; d < kDim; ++d) y_got[size_t(r) * kDim + d] = acc[d] / la;
      }
    }
    double max_err = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) max_err = std::max(max_err, std::fabs(double(y_got[i] - y_ref[i])));
    assert(max_err < 1e-5);
  }
}

}  // namespace

int main() {
  TestMtpPrep256BitExact();
  TestHcHiLoSplitPrecision();
  TestDFlashQ4TileMajorBijection();
  TestDraftQ2TilePairBijection();
  TestGdnHistRingNonAliasingBound();
  TestDFlashSlidingAttnGqaMath();
  std::printf("qwen4_2x_kernels_host_test: ALL 6 CHECKS PASSED\n");
  return 0;
}
