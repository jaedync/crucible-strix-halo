// Pure-host CPU reference math unit tests for GLM-5.3-Flash (glm5_next):
//   1. 4-stream mHC Sinkhorn-Knopp doubly-stochastic convergence (< 1e-5) + dynamic pre/post-residual mixing
//   2. KDA causal conv4 + gate_lower_bound=-5.0 + exact equivalence of step-by-step vs WY chunkwise recurrence
//   3. OCP FP8 E4M3FN codec edge cases and per-token latent KV quantize/dequantize round-trip
//   4. NoPE MLA absorbed decode == decompressed prefill exactness (< 1e-5) on full & sparse DSA token sets
//   5. DSA pooled Lightning Indexer (interleaved RoPE, kpool=4 compression, always_select_tail, top-K selection)
//   6. MoE sigmoid + noaux_tc + norm_topk_prob + routed_scaling_factor=2.5 + swiglu_limit=10.0 + ungated shared expert + MTP
#include "../../engine/exl3/kernels/lane_window.h"
#include "../../engine/model/glm5next/cpu_ref.h"
#include "../../engine/model/glm5next/geometry.h"
#include "../../engine/model/glm5next/projection_policy.h"
#include "../../engine/model/glm5next/scratch_plan.h"
#include "dsa_long_cases.h"
#include "dsa_oracle.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace crucible::glm5next;

static int g_failures = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

static std::vector<float> MakeRand(size_t n, uint32_t seed, float scale = 0.5f) {
  std::vector<float> v(n);
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    v[i] = (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * scale;
  }
  return v;
}

static float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

static void TestMhcSinkhornAndMixing() {
  const int m = 4;
  const int iters = 20;
  const float eps = 1e-6f;

  // Test across realistic mHC logits: 20 Sinkhorn iterations reach doubly-stochastic < 1e-5.
  const std::vector<std::vector<float>> cases = {
      {2.0f, -1.0f, 0.5f, 0.1f, -0.4f, 3.0f, -0.2f, 0.7f, 0.3f, 0.2f, 1.5f, -0.8f, -1.2f, 0.4f, 0.9f, 2.5f},
      {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
      {1.5f, -0.5f, 0.2f, -0.1f, -0.3f, 1.8f, 0.4f, -0.6f, 0.1f, -0.2f, 1.6f, 0.3f, -0.4f, 0.5f, -0.7f, 1.9f},
  };
  for (const auto& logits : cases) {
    std::vector<float> p(m * m);
    SinkhornKnopp(logits.data(), m, iters, eps, p.data());
    for (int r = 0; r < m; ++r) {
      float rs = 0.0f;
      for (int c = 0; c < m; ++c) {
        CHECK(p[size_t(r * m + c)] > 0.0f);
        rs += p[size_t(r * m + c)];
      }
      CHECK(std::fabs(rs - 1.0f) < 1e-5f);
    }
    for (int c = 0; c < m; ++c) {
      float cs = 0.0f;
      for (int r = 0; r < m; ++r) cs += p[size_t(r * m + c)];
      CHECK(std::fabs(cs - 1.0f) < 1e-5f);
    }
  }

  // Extreme dynamic range (exp(6.2) ~ 493) converges monotonically and hits < 1e-5 with enough iterations.
  const std::vector<float> skewed = {4.0f, -2.0f, -1.0f, 0.0f, -1.0f, 3.5f, 0.5f, -2.0f,
                                     0.2f, -0.8f, 3.0f, 0.1f, -0.5f, 0.3f, -1.5f, 4.2f};
  std::vector<float> p_20(m * m), p_hi(m * m);
  SinkhornKnopp(skewed.data(), m, 20, eps, p_20.data());
  SinkhornKnopp(skewed.data(), m, 150, eps, p_hi.data());
  float max_err_20 = 0.0f, max_err_hi = 0.0f;
  for (int r = 0; r < m; ++r) {
    float rs20 = 0.0f, rshi = 0.0f;
    for (int c = 0; c < m; ++c) {
      rs20 += p_20[size_t(r * m + c)];
      rshi += p_hi[size_t(r * m + c)];
    }
    max_err_20 = std::max(max_err_20, std::fabs(rs20 - 1.0f));
    max_err_hi = std::max(max_err_hi, std::fabs(rshi - 1.0f));
  }
  CHECK(max_err_hi < max_err_20);
  CHECK(max_err_hi < 1e-5f);

  // Review H4 regression: extreme inter-row offset ([800, 0, 0, 0] vs [0, 0, 0, 0]) must NOT underflow
  // the non-extreme rows to 0.0 via global max subtraction; per-row max shift keeps every entry finite & positive!
  const std::vector<float> huge_row = {
      800.0f, 800.0f, 800.0f, 800.0f,
      0.0f,   0.0f,   0.0f,   0.0f,
      -500.0f,-500.0f,-500.0f,-500.0f,
      100.0f, 100.0f, 100.0f, 100.0f,
  };
  std::vector<float> p_huge(m * m);
  SinkhornKnopp(huge_row.data(), m, 20, eps, p_huge.data());
  for (int r = 0; r < m; ++r) {
    float rs = 0.0f;
    for (int c = 0; c < m; ++c) {
      CHECK(std::isfinite(p_huge[size_t(r * m + c)]) && p_huge[size_t(r * m + c)] > 0.2f);
      rs += p_huge[size_t(r * m + c)];
    }
    CHECK(std::fabs(rs - 1.0f) < 1e-5f);
  }

  // Dynamic mHC invariant: if all 4 streams are identical x and sublayer output is 0,
  // doubly-stochastic H_res preserves every stream to x!
  const int d = 16;
  const std::vector<float> x_single = MakeRand(d, 77, 1.0f);
  std::vector<float> streams(size_t(m * d));
  for (int s = 0; s < m; ++s) {
    std::copy(x_single.begin(), x_single.end(), streams.begin() + s * d);
  }
  const std::vector<float> hc_fn = MakeRand(size_t((2 * m + m * m) * m * d), 78, 0.2f);
  const float hc_scale[3] = {0.1f, 0.1f, 0.1f};
  const std::vector<float> hc_base = MakeRand(size_t(2 * m + m * m), 79, 0.5f);
  const MhcCoeffs c = MhcComputeDynamicCoeffs(streams.data(), m, d, hc_fn.data(), hc_scale, hc_base.data(), 20, 1e-6f, 1e-5f);
  std::vector<float> zero_sub(size_t(d), 0.0f);
  std::vector<float> out_streams(size_t(m * d));
  MhcPostResUpdate(streams.data(), zero_sub.data(), c.h_res.data(), c.h_post.data(), m, d, out_streams.data());
  CHECK(MaxAbsDiff(streams, out_streams) < 1e-4f);

  std::vector<float> pre(static_cast<size_t>(d));
  MhcPreMix(streams.data(), c.h_pre.data(), m, d, pre.data());
  const float sum_pre = std::accumulate(c.h_pre.begin(), c.h_pre.end(), 0.0f);
  for (int i = 0; i < d; ++i) {
    CHECK(std::fabs(pre[size_t(i)] - sum_pre * x_single[size_t(i)]) < 1e-5f);
  }
}

static void TestKdaStepEqualsChunkwise() {
  // 1. Verify gate_lower_bound = -5.0 clamping.
  CHECK(std::fabs(KdaLogDecay(100.0f, 2.0f, 0.0f, -5.0f) - (-5.0f)) < 1e-6f);
  CHECK(KdaLogDecay(-10.0f, 0.0f, 0.0f, -5.0f) <= 0.0f);
  CHECK(KdaLogDecay(-10.0f, 0.0f, 0.0f, -5.0f) > -5.0f);

  // 2. Verify causal conv4 streaming matches manual sliding window.
  const int C = 8;
  const int K = 4;
  const int T_conv = 10;
  const auto x_seq = MakeRand(size_t(T_conv * C), 101, 0.8f);
  const auto w_conv = MakeRand(size_t(C * K), 102, 0.4f);
  const auto b_conv = MakeRand(size_t(C), 103, 0.1f);
  std::vector<float> conv_state(size_t((K - 1) * C), 0.0f);
  for (int t = 0; t < T_conv; ++t) {
    std::vector<float> out_step(static_cast<size_t>(C));
    CausalShortConv1dStep(x_seq.data() + size_t(t * C), w_conv.data(), b_conv.data(), C, K, /*apply_silu=*/true,
                          conv_state.data(), out_step.data());
    for (int ch = 0; ch < C; ++ch) {
      double acc = b_conv[size_t(ch)];
      for (int k = 0; k < K; ++k) {
        const int src_t = t - (K - 1 - k);
        const double xv = src_t >= 0 ? double(x_seq[size_t(src_t * C + ch)]) : 0.0;
        acc += double(w_conv[size_t(ch * K + k)]) * xv;
      }
      CHECK(std::fabs(out_step[size_t(ch)] - Silu(float(acc))) < 1e-6f);
    }
  }

  // 3. Exact equivalence: step-by-step KdaRecurrentStep == WY KdaChunkwiseForward across arbitrary T and chunk sizes!
  const int T = 37;  // non-multiple of chunk sizes 8 and 16
  const int D = 16;
  const float scale = 1.0f / std::sqrt(float(D));
  auto Q = MakeRand(size_t(T * D), 201, 0.5f);
  auto K_mat = MakeRand(size_t(T * D), 202, 0.5f);
  auto V = MakeRand(size_t(T * D), 203, 0.5f);
  for (int t = 0; t < T; ++t) {
    L2Norm(Q.data() + size_t(t * D), D, 1e-6f, Q.data() + size_t(t * D));
    L2Norm(K_mat.data() + size_t(t * D), D, 1e-6f, K_mat.data() + size_t(t * D));
  }
  const auto f_raw = MakeRand(size_t(T * D), 204, 2.0f);
  std::vector<float> LogDecay(size_t(T * D));
  for (size_t i = 0; i < LogDecay.size(); ++i) {
    LogDecay[i] = KdaLogDecay(f_raw[i], -0.5f, 0.2f, -5.0f);
  }
  const auto b_raw = MakeRand(size_t(T), 205, 1.5f);
  std::vector<float> Beta(static_cast<size_t>(T));
  for (int t = 0; t < T; ++t) Beta[size_t(t)] = Sigmoid(b_raw[size_t(t)]);

  const auto S0 = MakeRand(size_t(D * D), 206, 0.25f);
  std::vector<float> S_step = S0;
  std::vector<float> Out_step(size_t(T * D));
  for (int t = 0; t < T; ++t) {
    KdaRecurrentStep(Q.data() + size_t(t * D), K_mat.data() + size_t(t * D), V.data() + size_t(t * D),
                     LogDecay.data() + size_t(t * D), Beta[size_t(t)], D, scale, S_step.data(),
                     Out_step.data() + size_t(t * D));
  }

  for (int chunk_size : {4, 8, 16, 37}) {
    std::vector<float> S_chunk = S0;
    std::vector<float> Out_chunk(size_t(T * D));
    KdaChunkwiseForward(Q.data(), K_mat.data(), V.data(), LogDecay.data(), Beta.data(), T, D, chunk_size, scale,
                        S_chunk.data(), Out_chunk.data());
    CHECK(MaxAbsDiff(Out_step, Out_chunk) < 1e-5f);
    CHECK(MaxAbsDiff(S_step, S_chunk) < 1e-5f);
  }
}

static void TestFp8LatentKvRoundTrip() {
  // Exact edge cases.
  CHECK(F32ToE4m3Fn(0.0f) == 0x00u);
  CHECK(F32ToE4m3Fn(-0.0f) == 0x80u);
  CHECK(E4m3FnToF32(0x7eu) == 448.0f);
  CHECK(E4m3FnToF32(0xfeu) == -448.0f);
  CHECK(F32ToE4m3Fn(1000.0f) == 0x7eu);
  CHECK(F32ToE4m3Fn(-1000.0f) == 0xfeu);
  CHECK(std::isnan(E4m3FnToF32(0x7fu)));
  CHECK(std::isnan(E4m3FnToF32(0xffu)));
  // Every non-NaN code round-trips bit-identically through F32 -> E4M3FN!
  for (int c = 0; c < 256; ++c) {
    if ((c & 0x7f) == 0x7f) continue;
    const float v = E4m3FnToF32(uint8_t(c));
    CHECK(F32ToE4m3Fn(v) == uint8_t(c));
  }

  // Dynamic latent KV round-trip at rank = 512.
  const int rank = 512;
  const auto latent = MakeRand(size_t(rank), 301, 2.5f);
  std::vector<uint8_t> codes(static_cast<size_t>(rank));
  float scale = 0.0f;
  QuantizeLatentKvFp8(latent.data(), rank, codes.data(), &scale);
  std::vector<float> restored(static_cast<size_t>(rank));
  DequantizeLatentKvFp8(codes.data(), scale, rank, restored.data());

  double dot = 0.0, na = 0.0, nb = 0.0, mse = 0.0;
  for (int i = 0; i < rank; ++i) {
    dot += double(latent[size_t(i)]) * double(restored[size_t(i)]);
    na += double(latent[size_t(i)]) * double(latent[size_t(i)]);
    nb += double(restored[size_t(i)]) * double(restored[size_t(i)]);
    const double d = double(latent[size_t(i)]) - double(restored[size_t(i)]);
    mse += d * d;
  }
  const double cos_sim = dot / std::sqrt(na * nb);
  const double rel_rmse = std::sqrt(mse / na);
  CHECK(cos_sim > 0.999);
  CHECK(rel_rmse < 0.03);
}

// Model the wave partitions and the ordered emit with scalar scans. DsaOracle
// ranks individual token IDs by score instead of using radix keys or waves.
static std::vector<int> SelectWaveTiles(const float* scores, int visible, int max_visible) {
  const auto shape = DsaPoolShape(max_visible);
  const int pools = visible / 4, waves = shape.threads / 32;
  CHECK(waves > 0 && waves <= 32 && pools <= shape.threads * shape.items);
  std::vector<uint32_t> keys(pools);
  for (int w = 0; w < waves; ++w) {
    const auto tile = DsaWaveTile(pools, shape.threads, w);
    for (int lane = 0; lane < 32; ++lane) {
      const int count = tile.Count(lane);
      CHECK(count <= shape.items);
      for (int i = 0; i < count; ++i) {
        const int b = tile.begin + lane + 32 * i;
        keys.at(b) = DsaFloatToOrderKey(scores[b]);
      }
    }
  }
  DsaRadixCut cut{0, 512};
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    unsigned hist[256]{};
    for (unsigned key : keys) if ((key & mask) == cut.key) ++hist[(key >> shift) & 255];
    unsigned inclusive = 0;
    for (int bin = 255; bin >= 0; --bin) {
      inclusive += hist[bin];
      if (cut.Advance(bin, shift, inclusive, hist[bin])) break;
    }
    mask |= 255u << shift;
  }
  std::vector<int> ids(2048, -1);
  unsigned greater = 0, equal = 0;
  for (int w = 0; w < waves; ++w) {
    const auto tile = DsaWaveTile(pools, shape.threads, w);
    unsigned slot = greater + std::min(equal, cut.remaining);
    for (int b = tile.begin; b < tile.end; ++b) {
      greater += keys[b] > cut.key;
      if (keys[b] > cut.key || (keys[b] == cut.key && equal++ < cut.remaining)) {
        for (int t = 0; t < 4; ++t) ids.at(4 * slot + t) = 4 * b + t;
        ++slot;
      }
    }
  }
  CHECK(greater + cut.remaining == 512 && equal >= cut.remaining);
  for (int t = 4 * pools; t < visible; ++t) ids.push_back(t);
  return ids;
}

static void TestLongDsaPrefill() {
  const auto& g = kGlm5NextFlash;
  std::mt19937 gen(5103);
  for (int keys : glm5next_test::kLongDsaLengths) {
    for (bool fast : {false, true}) {
      const auto plan = PlanDsaPrefill(g, 2048, 2048, keys, fast);
      CHECK(plan.batch == 512);
      CHECK(plan.expand == (fast && keys <= 196608));
      CHECK(plan.stride == DsaScorePitch((keys + 3) / 4));
      CHECK(plan.batch * (plan.stride + 2052 + 1) <= 2048u * 3 * g.KdaProjWidth());
    }
    for (int pattern = 0; pattern < glm5next_test::kDsaPatterns; ++pattern) {
      std::vector<float> scores((keys + 3) / 4);
      for (auto& s : scores) s = glm5next_test::DsaTestScore(gen, pattern);
      if (keys % 4) scores.back() = INFINITY;
      for (int visible : {keys - 3, keys}) {
        const auto expected = glm5next_test::DsaOracle(scores.data(), visible, 4, 2048, true);
        CHECK(SelectWaveTiles(scores.data(), visible, keys) == expected);
      }
    }
  }
  CHECK(DsaFloatToOrderKey(NAN) < DsaFloatToOrderKey(-INFINITY));
  CHECK(DsaPoolShape(262148).threads == 0);
  CHECK(PlanDsaPrefill(g, 2048, 2048, 196608, true).expand);
  CHECK(!PlanDsaPrefill(g, 2048, 2048, 196609, true).expand);
  CHECK(PlanDsaPrefill(g, 1024, 1024, 262144, true).batch == 256);
  CHECK(PlanDsaPrefill(g, 64, 64, 262144, true).batch == 64);
  CHECK(PlanDsaPrefill(kGlm5NextTiny, 2048, 2048, 32769, false).batch == 64);
}

// Explore every draft step across the dense boundary and different pool alignments.
static void TestSharedDsaPools() {
  for (int pool : {1, 2, 4, 8, 16}) {
    for (int budget : {pool, 2 * pool, 512 * pool}) {
      for (int pos = 1; pos <= budget + 2 * pool; ++pos) {
        for (int step = 0; step < 7; ++step) {
          const int visible = pos + step;
          for (bool partial : {false, true}) {
            const auto plan = PlanDsaPools(visible, pos, pool, budget, partial);
            const int start = pos - pos % pool;
            const int end = partial ? visible : visible - visible % pool;
            CHECK(plan.complete * pool == start);
            CHECK(plan.tail == end - start);
            CHECK(plan.Fits() == (visible - start < budget + pool));
            if (!plan.Fits()) continue;
            const int count = std::min(plan.complete, plan.ranked) * pool + plan.tail;
            CHECK(count <= DsaSelectionStride(budget, pool));
            CHECK(count == std::min(visible - visible % pool, budget) + (partial ? visible % pool : 0));
          }
        }
      }
    }
  }
}

static void TestDsaHistoryAndTail() {
  constexpr int pool = 4, budget = 2048;
  static_assert(DsaSelectionStride(budget, pool) == 2052);
  const float one = 1.0f;  // A single positive key component gives the exact score.
  std::mt19937 rng(3101);
  int cases = 0, mismatches = 0;
  for (int pos0 : {0, 2044, 2048, 4092, 32764}) {
    // Resume in the middle of a sequence. Give each query access to the same
    // backing store, including pools that are not complete at its position.
    for (int order = 0; order < 4; ++order) {
      std::vector<float> scores(static_cast<size_t>((pos0 + 8) / pool));
      std::iota(scores.begin(), scores.end(), 1.0f);
      if (order == 1) std::reverse(scores.begin(), scores.end());
      if (order == 2) std::shuffle(scores.begin(), scores.end(), rng);
      if (order == 3) std::fill(scores.begin(), scores.end(), 1.0f);
      for (int q = 0; q < 8; ++q) {
        const int visible = pos0 + q + 1;
        for (bool tail : {true, false}) {
          const auto expected = glm5next_test::DsaOracle(scores.data(), visible, pool, budget, tail);
          if (visible <= budget) {
            auto g = kGlm5NextFlash;
            g.index_kpool_always_select_tail = tail;
            CHECK(g.DsaDenseKeys(visible) == int(expected.size()));
          }
          const auto actual = DsaIndexerSelectTopK(&one, &one, scores.data(), 1, 1, visible - 1, pool, budget, tail);
          ++cases;
          if (actual != expected) {
            if (mismatches < 8) {
              std::fprintf(stderr, "DSA visible=%d order=%d tail=%d got=%zu expected=%zu\n", visible, order,
                           int(tail), actual.size(), expected.size());
            }
            ++mismatches;
          }
        }
      }
    }
  }
  std::printf("DSA physical key sets: %d/%d mismatches\n", mismatches, cases);
  CHECK(mismatches == 0);

  // At 2049 tokens the oldest 512 pools still fit. Only the last four history
  // positions carry a signal, so spending a pool on the tail erases it.
  std::vector<float> scores(513);
  std::iota(scores.rbegin(), scores.rend(), 1.0f);
  const auto ids = DsaIndexerSelectTopK(&one, &one, scores.data(), 1, 1, 2048, pool, budget, true);
  CHECK(ids.size() == 2049);
  std::vector<float> kv(2049, 0.0f);
  std::fill(kv.begin() + 2044, kv.begin() + 2048, 1.0f);
  const float margin = 8.0f;
  float out = 0;
  MlaAbsorbedDecode(&margin, kv.data(), &one, &one, 1, 1, 1, 1, ids, &out);
  CHECK(std::fabs(out - 4 * std::exp(8.0) / (2045 + 4 * std::exp(8.0))) < 1e-6);
}

static void TestMlaAbsorbedEqualsDecompressedAndDsaIndexer() {
  const int n_heads = 4;
  const int qk_dim = 16;
  const int v_dim = 16;
  const int kv_rank = 32;
  const int seq_len = 29;

  const auto q = MakeRand(size_t(n_heads * qk_dim), 401, 0.5f);
  const auto c_kv = MakeRand(size_t(seq_len * kv_rank), 402, 0.5f);
  const auto w_uk = MakeRand(size_t(n_heads * qk_dim * kv_rank), 403, 0.2f);
  const auto w_uv = MakeRand(size_t(n_heads * v_dim * kv_rank), 404, 0.2f);

  // Full causal sequence parity.
  std::vector<int> all_idx(static_cast<size_t>(seq_len));
  std::iota(all_idx.begin(), all_idx.end(), 0);
  std::vector<float> out_decomp(size_t(n_heads * v_dim));
  std::vector<float> out_absorb(size_t(n_heads * v_dim));
  MlaDecompressedAttention(q.data(), c_kv.data(), w_uk.data(), w_uv.data(), n_heads, qk_dim, v_dim, kv_rank, all_idx,
                           out_decomp.data());
  MlaAbsorbedDecode(q.data(), c_kv.data(), w_uk.data(), w_uv.data(), n_heads, qk_dim, v_dim, kv_rank, all_idx,
                    out_absorb.data());
  CHECK(MaxAbsDiff(out_decomp, out_absorb) < 1e-5f);

  // Interleaved RoPE norm preservation and adjacent pair rotation check.
  std::vector<float> r_in = MakeRand(16, 405, 1.0f);
  std::vector<float> r_rot = r_in;
  ApplyInterleavedRope(r_rot.data(), 16, /*pos=*/7, 10000.0f);
  for (int i = 0; i < 16; i += 2) {
    const float n0 = r_in[size_t(i)] * r_in[size_t(i)] + r_in[size_t(i + 1)] * r_in[size_t(i + 1)];
    const float n1 = r_rot[size_t(i)] * r_rot[size_t(i)] + r_rot[size_t(i + 1)] * r_rot[size_t(i + 1)];
    CHECK(std::fabs(n0 - n1) < 1e-5f);
  }

  // DSA pooled Lightning Indexer (kpool=4, always_select_tail=true, real sc_2.60bpw gate_scores [L, idx_dim]).
  const int idx_heads = 4;
  const int idx_dim = 16;
  const int hidden = 32;
  const int kpool = 4;
  const int n_blocks = (seq_len + kpool - 1) / kpool;  // 8 blocks; tail block 7 holds token 28 only
  const auto raw_k = MakeRand(size_t(seq_len * idx_dim), 406, 0.5f);
  const auto hidden_states = MakeRand(size_t(seq_len * hidden), 409, 0.5f);
  const auto compress_gate = MakeRand(size_t(idx_dim * hidden), 410, 0.25f);
  const auto ape = MakeRand(size_t(kpool * idx_dim), 407, 0.05f);
  std::vector<float> gate_scores(size_t(seq_len * idx_dim));
  for (int t = 0; t < seq_len; ++t) {
    MatVec(compress_gate.data(), hidden_states.data() + size_t(t * hidden), idx_dim, hidden,
           gate_scores.data() + size_t(t * idx_dim));
  }
  std::vector<float> k_pool(size_t(n_blocks * idx_dim));
  for (int b = 0; b < n_blocks; ++b) {
    const int t0 = b * kpool;
    const int cnt = std::min(kpool, seq_len - t0);
    DsaIndexerCompressBlock(raw_k.data() + size_t(t0 * idx_dim), gate_scores.data() + size_t(t0 * idx_dim),
                            ape.data(), cnt, idx_dim, k_pool.data() + size_t(b * idx_dim));
  }
  // Force tail block (block 7) to have strongly negative dot product so only always_select_tail keeps it.
  std::vector<float> q_idx(size_t(idx_heads * idx_dim), 1.0f);
  std::vector<float> w_proj(size_t(idx_heads), 1.0f);
  std::fill(k_pool.begin() + (n_blocks - 1) * idx_dim, k_pool.end(), -5.0f);
  // Make block 2 highest scoring.
  std::fill(k_pool.begin() + 2 * idx_dim, k_pool.begin() + 3 * idx_dim, 5.0f);

  const auto selected = DsaIndexerSelectTopK(q_idx.data(), w_proj.data(), k_pool.data(), idx_heads, idx_dim,
                                             /*query_pos=*/seq_len - 1, kpool, /*index_topk=*/8,
                                             /*always_select_tail=*/true);
  // Two complete pools plus the unfinished tail at position 28.
  CHECK(selected.size() == 9);
  CHECK(std::find(selected.begin(), selected.end(), 28) != selected.end());
  CHECK(std::find(selected.begin(), selected.end(), 8) != selected.end());
  CHECK(std::find(selected.begin(), selected.end(), 11) != selected.end());
  CHECK(std::is_sorted(selected.begin(), selected.end()));
  CHECK(selected.back() == 28);

  // Transformers rounds a non-aligned history budget down to whole pools.
  // The last pool is complete here, so it must compete with block 2.
  const auto selected_non_mult = DsaIndexerSelectTopK(q_idx.data(), w_proj.data(), k_pool.data(), idx_heads, idx_dim,
                                                      /*query_pos=*/27, kpool, /*index_topk=*/6,
                                                      /*always_select_tail=*/true);
  CHECK(selected_non_mult == std::vector<int>({8, 9, 10, 11}));

  // Sparse DSA-selected MLA absorbed == decompressed parity!
  MlaDecompressedAttention(q.data(), c_kv.data(), w_uk.data(), w_uv.data(), n_heads, qk_dim, v_dim, kv_rank, selected,
                           out_decomp.data());
  MlaAbsorbedDecode(q.data(), c_kv.data(), w_uk.data(), w_uv.data(), n_heads, qk_dim, v_dim, kv_rank, selected,
                    out_absorb.data());
  CHECK(MaxAbsDiff(out_decomp, out_absorb) < 1e-5f);
}

static void TestMoeRoutingClampedSwiGluSharedAndMtp() {
  // 1. ClampedSwiGlu limit=10.0 check.
  const float lim = 10.0f;
  CHECK(std::fabs(ClampedSwiGlu(1000.0f, 1000.0f, lim) - Silu(10.0f) * 10.0f) < 1e-5f);
  CHECK(std::fabs(ClampedSwiGlu(2.0f, -1000.0f, lim) - Silu(2.0f) * (-10.0f)) < 1e-5f);
  CHECK(std::fabs(ClampedSwiGlu(-100.0f, 5.0f, lim)) < 1e-6f);

  // 2. Sigmoid + noaux_tc + norm_topk_prob + routed_scaling_factor = 2.5.
  // Verify e_score_correction_bias changes selection while final weight uses UNBIASED sigmoid(logits).
  const std::vector<float> logits = {2.0f, 1.5f, 0.0f, -1.0f, 0.5f, -0.5f, 1.0f, -2.0f};
  const std::vector<float> bias = {0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // pushes expert 3 to top!
  const auto route = RouteMoeSigmoidNoAuxTc(logits.data(), bias.data(), 8, /*top_k=*/2, /*n_group=*/1,
                                            /*topk_group=*/1, /*norm_topk_prob=*/true, /*routed_scaling_factor=*/2.5f);
  CHECK(route.expert_ids.size() == 2);
  CHECK(route.expert_ids[0] == 3 && route.expert_ids[1] == 0);
  const float r3 = Sigmoid(-1.0f);
  const float r0 = Sigmoid(2.0f);
  const float exp_w0 = (r3 / (r3 + r0)) * 2.5f;
  const float exp_w1 = (r0 / (r3 + r0)) * 2.5f;
  CHECK(std::fabs(route.expert_weights[0] - exp_w0) < 1e-6f);
  CHECK(std::fabs(route.expert_weights[1] - exp_w1) < 1e-6f);
  CHECK(std::fabs((route.expert_weights[0] + route.expert_weights[1]) - 2.5f) < 1e-5f);

  // Review H3 regression: top_k > (n_experts / n_group) * topk_group must throw std::invalid_argument (never OOB!).
  {
    bool threw = false;
    try {
      (void)RouteMoeSigmoidNoAuxTc(logits.data(), bias.data(), 8, /*top_k=*/5, /*n_group=*/4,
                                   /*topk_group=*/2, /*norm_topk_prob=*/true, 2.5f);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  // 3. Full SparseMoeForward: verify ungated shared expert adds with weight 1.0.
  const int H = 16, I = 12, E = 8, K = 2;
  const auto x = MakeRand(H, 501, 0.5f);
  const auto rw = MakeRand(E * H, 502, 0.3f);
  const auto rb = MakeRand(E, 503, 0.1f);
  const auto eg = MakeRand(E * I * H, 504, 0.2f);
  const auto eu = MakeRand(E * I * H, 505, 0.2f);
  const auto ed = MakeRand(E * H * I, 506, 0.2f);
  const auto sg = MakeRand(I * H, 507, 0.2f);
  const auto su = MakeRand(I * H, 508, 0.2f);
  const auto sd = MakeRand(H * I, 509, 0.2f);

  SparseMoeWeightsRef w_no_shared{rw.data(), rb.data(), eg.data(), eu.data(), ed.data(), nullptr, nullptr, nullptr};
  SparseMoeWeightsRef w_with_shared{rw.data(), rb.data(), eg.data(), eu.data(), ed.data(), sg.data(), su.data(), sd.data()};
  std::vector<float> y_routed(H), y_both(H), y_shared(H);
  SparseMoeForward(x.data(), w_no_shared, H, I, E, K, 1, 1, true, 2.5f, 10.0f, y_routed.data());
  SparseMoeForward(x.data(), w_with_shared, H, I, E, K, 1, 1, true, 2.5f, 10.0f, y_both.data());
  DenseSwiGluMlp(x.data(), sg.data(), su.data(), sd.data(), H, I, 10.0f, y_shared.data());
  for (int i = 0; i < H; ++i) {
    CHECK(std::fabs(y_both[size_t(i)] - (y_routed[size_t(i)] + y_shared[size_t(i)])) < 1e-5f);
  }

  // 4. 1-layer NextN MTP block.
  const int V = 32;
  const auto emb = MakeRand(H, 601, 0.5f);
  const auto prev_h = MakeRand(H, 602, 0.5f);
  const std::vector<float> ones(H, 1.0f);
  const auto eh_proj = MakeRand(H * 2 * H, 603, 0.2f);
  const auto mg = MakeRand(I * H, 604, 0.2f);
  const auto mu = MakeRand(I * H, 605, 0.2f);
  const auto md = MakeRand(H * I, 606, 0.2f);
  const auto lm = MakeRand(V * H, 607, 0.2f);
  MtpBlockWeightsRef mw{ones.data(), ones.data(), eh_proj.data(), ones.data(),
                        mg.data(),   mu.data(),   md.data(),      ones.data(), lm.data()};
  std::vector<float> mtp_h(H), mtp_logits(V);
  MtpBlockForward(emb.data(), prev_h.data(), mw, H, I, V, 1e-5f, 10.0f, mtp_h.data(), mtp_logits.data());
  for (float v : mtp_logits) CHECK(std::isfinite(v));
}

// Exhaustive host verification that fast K=25 (w2-free alignbit(w0, w1, 30 - shift)), K=35, and K=6
// trellis state extraction used in Glm5NextTileDecodeSched<K> matches crucible::LaneStates<K> bit-for-bit!
static void TestFastExl3LaneStatesBitExact() {
  uint32_t seed = 0x20261211u;
  auto next_u32 = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return seed;
  };
  for (int trial = 0; trial < 256; ++trial) {
    const uint32_t w0 = next_u32();
    const uint32_t w1 = next_u32();
    const uint32_t w2 = next_u32();
    for (int lane = 0; lane < 32; ++lane) {
      // K=25: shift is always <= 30, so w2 is unused and st[7] == AlignBit(w0, w1, 30 - shift)!
      {
        const crucible::LaneWindow<25> win(lane);
        CHECK(win.shift >= 1 && win.shift <= 30);
        uint32_t ref[8];
        crucible::LaneStates<25>(w0, w1, w2, win.shift, ref);
        const uint32_t a0 = crucible::AlignBit(w0, w1, 32 - win.shift);
        uint32_t fast[8];
        fast[0] = a0;
        fast[1] = a0 >> 13;
        fast[2] = a0 >> 11;
        fast[3] = a0 >> 8;
        fast[4] = a0 >> 6;
        fast[5] = a0 >> 3;
        fast[6] = a0 >> 1;
        fast[7] = crucible::AlignBit(w0, w1, 30 - win.shift);
        CHECK(((fast[0] >> 16) & 0xFFFFu) == (ref[0] & 0xFFFFu));
        for (int j = 1; j < 8; ++j) CHECK((fast[j] & 0xFFFFu) == (ref[j] & 0xFFFFu));
      }
      // K=35: st[0].h == ref[0] and st[1..7].l == ref[1..7].
      {
        const crucible::LaneWindow<35> win(lane);
        uint32_t ref[8];
        crucible::LaneStates<35>(w0, w1, w2, win.shift, ref);
        const uint32_t a0 = crucible::AlignBit(w0, w1, 32 - win.shift);
        const uint32_t a1 = crucible::AlignBit(w1, w2, 32 - win.shift);
        uint32_t fast[8];
        fast[0] = a0;
        fast[1] = a0 >> 12;
        fast[2] = a0 >> 9;
        fast[3] = a0 >> 5;
        fast[4] = a0 >> 2;
        fast[5] = crucible::AlignBit(a0, a1, 30);
        fast[6] = crucible::AlignBit(a0, a1, 27);
        fast[7] = crucible::AlignBit(a0, a1, 23);
        CHECK(((fast[0] >> 16) & 0xFFFFu) == (ref[0] & 0xFFFFu));
        for (int j = 1; j < 8; ++j) CHECK((fast[j] & 0xFFFFu) == (ref[j] & 0xFFFFu));
      }
      // K=6: st[0].h == ref[0] and st[1..7].l == ref[1..7].
      {
        const crucible::LaneWindow<6> win(lane);
        uint32_t ref[8];
        crucible::LaneStates<6>(w0, w1, w2, win.shift, ref);
        const uint32_t a0 = crucible::AlignBit(w0, w1, 32 - win.shift);
        const uint32_t a1 = crucible::AlignBit(w1, w2, 32 - win.shift);
        uint32_t fast[8];
        fast[0] = a0;
        for (int j = 1; j < 8; ++j) {
          const int end = j * 6 + 16;
          fast[j] = (end <= 32) ? (a0 >> (32 - end)) : crucible::AlignBit(a0, a1, 64 - end);
        }
        CHECK(((fast[0] >> 16) & 0xFFFFu) == (ref[0] & 0xFFFFu));
        for (int j = 1; j < 8; ++j) CHECK((fast[j] & 0xFFFFu) == (ref[j] & 0xFFFFu));
      }
    }
  }
}

static void TestIndexerF16Dispatch() {
  unsetenv("CRUCIBLE_EXACT");
  CHECK(Glm5NextIndexerWmma(32, 4096, false));
  for (const char* mode : {"0", "1"}) {
    CHECK(setenv("CRUCIBLE_EXACT", mode, 1) == 0);
    for (int rows : {31, 32, 33, 256}) {
      CHECK(Glm5NextIndexerWmma(rows, 4096, false) == (rows >= 32 && *mode == '0'));
      CHECK(!Glm5NextIndexerWmma(rows, 4096, true));
      CHECK(!Glm5NextIndexerWmma(rows, 4095, false));
    }
  }
  unsetenv("CRUCIBLE_EXACT");
}

int main() {
  TestMhcSinkhornAndMixing();
  TestKdaStepEqualsChunkwise();
  TestFp8LatentKvRoundTrip();
  TestSharedDsaPools();
  TestDsaHistoryAndTail();
  TestLongDsaPrefill();
  TestMlaAbsorbedEqualsDecompressedAndDsaIndexer();
  TestMoeRoutingClampedSwiGluSharedAndMtp();
  TestFastExl3LaneStatesBitExact();
  TestIndexerF16Dispatch();
  if (g_failures != 0) {
    std::fprintf(stderr, "glm5next_math_ref_test: %d failures\n", g_failures);
    return 1;
  }
  std::printf("glm5next_math_ref_test: PASS (mHC + KDA step==chunk + FP8 E4M3 + MLA absorbed==decomp + DSA + MoE + MTP + EXL3 LaneStates)\n");
  return 0;
}
