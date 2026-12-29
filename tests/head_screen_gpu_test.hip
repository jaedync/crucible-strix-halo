// GPU parity tests for 2-bit EXL3 lm_head screening (engine/exl3/head_screen.h) and
// rescored shortlist packet selection (engine/runtime/sampling_topk_gpu.h).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "../engine/exl3/exl3.h"
#include "../engine/exl3/front_order.h"
#include "../engine/exl3/head_screen.h"
#include "../engine/runtime/sampling_topk_gpu.h"

namespace {

using namespace crucible;

uint32_t SplitMix32(uint64_t& s) {
  s += 0x9e3779b97f4a7c15ull;
  uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return static_cast<uint32_t>((z ^ (z >> 31)) & 0xffffffffu);
}

float RandUniform(uint64_t& s, float lo, float hi) {
  const float u = static_cast<float>(SplitMix32(s) & 0xffffffu) / static_cast<float>(0x1000000u);
  return lo + (hi - lo) * u;
}

template <class T>
T* DevAlloc(size_t n) {
  T* p = nullptr;
  HIP_OK(hipMalloc(&p, n * sizeof(T)));
  return p;
}

// Full EXL3 reference in the checkpoint layout, using the production input, GEMV and output transforms.
std::vector<float> ExactExl3Reference(const uint32_t* d_tiles, const __half* d_suh, const __half* d_svh,
                                      const float* d_x, int I, int O, int K, int R) {
  __half* d_xh = DevAlloc<__half>(static_cast<size_t>(R) * I);
  float* d_partial = DevAlloc<float>(static_cast<size_t>(R) * O);
  float* d_out = DevAlloc<float>(static_cast<size_t>(R) * O);
  LaunchHeadScreenLinIn(d_x, d_suh, d_xh, I, R, nullptr);

  // Use SparseRescore over all blocks (or compute per-block exact EXL3 directly via single-row LinGemvKernel).
  // Build a 1-job LinJob identical to Engine::Head.
  LinJob job{};
  job.tiles = d_tiles;
  job.suh = d_suh;
  job.svh = d_svh;
  job.src = d_x;
  job.xh = d_xh;
  job.partial = d_partial;
  job.dst = d_out;
  job.I = I;
  job.O = O;
  job.K = K;
  job.R = R;
  job.S = 1;
  job.lds = I;
  job.ldd = O;
  job.epi = kEpiStore;

  LinJob* d_job = DevAlloc<LinJob>(1);
  HIP_OK(hipMemcpy(d_job, &job, sizeof(LinJob), hipMemcpyHostToDevice));

  const int n_blocks = O / 128;
  std::vector<GemvItem> h_items(n_blocks);
  for (int g = 0; g < n_blocks; ++g) {
    h_items[g].job = 0;
    h_items[g].s = 0;
    h_items[g].b0 = g * 8;
    h_items[g].nb = 8;
  }
  GemvItem* d_items = DevAlloc<GemvItem>(n_blocks);
  HIP_OK(hipMemcpy(d_items, h_items.data(), sizeof(GemvItem) * n_blocks, hipMemcpyHostToDevice));

  std::vector<XfItem> h_out;
  for (int r = 0; r < R; ++r) {
    for (int g = 0; g < n_blocks; ++g) {
      h_out.push_back(XfItem{0, r, g});
    }
  }
  XfItem* d_out_items = DevAlloc<XfItem>(h_out.size());
  HIP_OK(hipMemcpy(d_out_items, h_out.data(), sizeof(XfItem) * h_out.size(), hipMemcpyHostToDevice));

  const size_t lds = static_cast<size_t>(R) * static_cast<size_t>(I) * sizeof(__half);
  auto project = [&]<bool Front>() {
    switch (R) {
      case 1: LinGemvKernel<1, kMaxWideDecodeK, Front><<<n_blocks, 256, lds>>>(d_job, d_items, n_blocks); break;
      case 2: LinGemvKernel<2, kMaxWideDecodeK, Front><<<n_blocks, 256, lds>>>(d_job, d_items, n_blocks); break;
      case 3: LinGemvKernel<3, kMaxWideDecodeK, Front><<<n_blocks, 256, lds>>>(d_job, d_items, n_blocks); break;
      case 4: LinGemvKernel<4, kMaxWideDecodeK, Front><<<n_blocks, 256, lds>>>(d_job, d_items, n_blocks); break;
      case 8: LinGemvKernel<8, kMaxWideDecodeK, Front><<<n_blocks, 256, lds>>>(d_job, d_items, n_blocks); break;
      default: std::abort();
    }
  };
  if (I == kHeadScreenDimInkling2) project.template operator()<false>();
  else project.template operator()<true>();
  LinOutKernel<<<(static_cast<int>(h_out.size()) + 7) / 8, 256>>>(d_job, d_out_items, static_cast<int>(h_out.size()));
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());

  std::vector<float> res(static_cast<size_t>(R) * O);
  HIP_OK(hipMemcpy(res.data(), d_out, sizeof(float) * res.size(), hipMemcpyDeviceToHost));

  HIP_OK(hipFree(d_out_items));
  HIP_OK(hipFree(d_items));
  HIP_OK(hipFree(d_job));
  HIP_OK(hipFree(d_out));
  HIP_OK(hipFree(d_partial));
  HIP_OK(hipFree(d_xh));
  return res;
}

void TestNonfiniteScales(const uint32_t* tiles, __half* suh, __half* svh, int I, int O, int K, int front_s) {
  for (__half* last : {suh + I - 1, svh + O - 1}) {
    __half saved;
    HIP_OK(hipMemcpy(&saved, last, sizeof(saved), hipMemcpyDeviceToHost));
    for (float value : {NAN, INFINITY, -INFINITY}) {
      const __half bad = __float2half(value);
      HIP_OK(hipMemcpy(last, &bad, sizeof(bad), hipMemcpyHostToDevice));
      bool rejected = false;
      try {
        HeadScreenWeights weights(tiles, suh, svh, I, O, K, front_s);
      } catch (const std::domain_error&) {
        rejected = true;
      }
      if (!rejected) {
        std::fprintf(stderr, "FAIL: head screen accepted a nonfinite %s scale\n", last == suh + I - 1 ? "input" : "output");
        std::exit(1);
      }
    }
    HIP_OK(hipMemcpy(last, &saved, sizeof(saved), hipMemcpyHostToDevice));
  }
}

void TestShape(int I, int O, int K) {
  std::printf("Testing H=%d O=%d K=%d...\n", I, O, K);
  uint64_t rng = 0x123456789abcdef0ull ^ (uint64_t(I) << 16) ^ uint64_t(K);
  const int n_blocks = O / 128;
  const int tile_words = 8 * K;
  const size_t n_tiles = static_cast<size_t>(I / 16) * static_cast<size_t>(O / 16);
  std::vector<uint32_t> h_tiles(n_tiles * tile_words);
  for (auto& w : h_tiles) w = SplitMix32(rng);

  std::vector<__half> h_suh(I), h_svh(O);
  for (int i = 0; i < I; ++i) h_suh[i] = __float2half((SplitMix32(rng) & 1) ? 1.0f : -1.0f);
  for (int o = 0; o < O; ++o) h_svh[o] = __float2half(RandUniform(rng, -0.5f, 0.5f));

  uint32_t* d_tiles = DevAlloc<uint32_t>(h_tiles.size());
  __half* d_suh = DevAlloc<__half>(I);
  __half* d_svh = DevAlloc<__half>(O);
  HIP_OK(hipMemcpy(d_tiles, h_tiles.data(), sizeof(uint32_t) * h_tiles.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_suh, h_suh.data(), sizeof(__half) * I, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_svh, h_svh.data(), sizeof(__half) * O, hipMemcpyHostToDevice));

  const int valid = I == kHeadScreenDimInkling2 ? 200058 : O;
  // Artificially large padding must not enter the coarse maxima or displace real candidates.
  if (valid != O) {
    std::fill(h_svh.begin() + valid, h_svh.end(), __float2half(16.0f));
    HIP_OK(hipMemcpy(d_svh, h_svh.data(), sizeof(__half) * O, hipMemcpyHostToDevice));
  }
  const int front_s = I == kHeadScreenDimInkling2 ? 0 : 1;
  TestNonfiniteScales(d_tiles, d_suh, d_svh, I, O, K, front_s);
  // Build the screen after restoring both finite scales.
  HeadScreenWeights weights(d_tiles, d_suh, d_svh, I, O, K, front_s);
  HeadScreenWorkspace ws;
  ws.Init(I, O);

  static_assert(kHeadScreenMaxRows == 32);
  std::vector<float> h_x(size_t(kHeadScreenMaxRows) * I);
  for (float& v : h_x) v = RandUniform(rng, -0.25f, 0.25f);
  float* d_x = DevAlloc<float>(h_x.size());
  __half* d_xh = DevAlloc<__half>(h_x.size());
  int* d_ids = DevAlloc<int>(kHeadScreenMaxRows);
  HIP_OK(hipMemcpy(d_x, h_x.data(), sizeof(float) * h_x.size(), hipMemcpyHostToDevice));

  // Both halves of a wide pass must match independent single-tile launches, even for a partial tail.
  std::vector<float> ref_max(size_t(kHeadScreenMaxRows) * n_blocks);
  for (int off : {0, 16}) {
    weights.Score(d_x + off * I, d_xh, 16, 64, d_ids, ws);
    HIP_OK(hipMemcpy(ref_max.data() + off * n_blocks, ws.maxima, 16 * n_blocks * sizeof(float), hipMemcpyDeviceToHost));
  }
  for (int R : {1, 2, 3, 4, 8, 16, 17, 24, 31, 32}) {
    const int top_b = (R <= 2) ? 32 : 64;
    weights.Score(d_x, d_xh, R, top_b, d_ids, ws, nullptr);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());

    // Copy back maxima, chosen, rescored, and ids.
    std::vector<float> h_max(static_cast<size_t>(R) * n_blocks);
    std::vector<int> h_chosen(static_cast<size_t>(R) * top_b);
    std::vector<float> h_rescored(static_cast<size_t>(R) * top_b * 128u);
    std::vector<int> h_ids(R);
    HIP_OK(hipMemcpy(h_max.data(), ws.maxima, sizeof(float) * h_max.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_chosen.data(), ws.chosen, sizeof(int) * h_chosen.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_rescored.data(), ws.rescored, sizeof(float) * h_rescored.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_ids.data(), d_ids, sizeof(int) * R, hipMemcpyDeviceToHost));

    if (R > 16 && std::memcmp(h_max.data(), ref_max.data(), h_max.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL Q2 maxima differ from 16-row tiles H=%d K=%d R=%d\n", I, K, R);
      std::exit(1);
    }
    // Verify SelectTopB matches CPU reference exactly.
    for (int r = 0; r < R; ++r) {
      for (int g = (valid + 127) / 128; g < n_blocks; ++g) {
        if (h_max[r * n_blocks + g] != -INFINITY) {
          std::fprintf(stderr, "FAIL: padding entered the head screen at block %d\n", g);
          std::exit(1);
        }
      }
      std::vector<int> ref(n_blocks);
      for (int g = 0; g < n_blocks; ++g) ref[g] = g;
      std::partial_sort(ref.begin(), ref.begin() + top_b, ref.end(), [&](int a, int b) {
        return HeadScreenBlockBefore(h_max[r * n_blocks + a], a, h_max[r * n_blocks + b], b);
      });
      for (int slot = 0; slot < top_b; ++slot) {
        if (h_chosen[r * top_b + slot] != ref[slot]) {
          std::fprintf(stderr, "FAIL SelectTopB H=%d K=%d R=%d r=%d slot=%d got=%d exp=%d\n",
                       I, K, R, r, slot, h_chosen[r * top_b + slot], ref[slot]);
          std::exit(1);
        }
      }
    }

    // Verify Argmax over rescored matches CPU reference exactly.
    for (int r = 0; r < R; ++r) {
      float bv = -std::numeric_limits<float>::infinity();
      int bi = -1;
      for (int slot = 0; slot < top_b; ++slot) {
        const int g = h_chosen[r * top_b + slot];
        for (int j = 0; j < 128; ++j) {
          const int tok = g * 128 + j;
          if (tok >= valid) continue;
          const float v = h_rescored[(r * top_b + slot) * 128 + j];
          if (bi < 0 || v > bv || (v == bv && tok < bi)) {
            bv = v;
            bi = tok;
          }
        }
      }
      if (h_ids[r] != bi) {
        std::fprintf(stderr, "FAIL Argmax H=%d K=%d R=%d r=%d got=%d exp=%d\n", I, K, R, r, h_ids[r], bi);
        std::exit(1);
      }
    }

    // Compare SparseRescore against production exact LinGemvKernel for R <= 8.
    if (R <= 8) {
      const auto ref_logits = ExactExl3Reference(d_tiles, d_suh, d_svh, d_x, I, O, K, R);
      float max_abs_err = 0.0f;
      for (int r = 0; r < R; ++r) {
        for (int slot = 0; slot < top_b; ++slot) {
          const int g = h_chosen[r * top_b + slot];
          for (int j = 0; j < 128; ++j) {
            const float got = h_rescored[(r * top_b + slot) * 128 + j];
            const float exp = ref_logits[static_cast<size_t>(r) * O + g * 128 + j];
            max_abs_err = std::max(max_abs_err, std::fabs(got - exp));
          }
        }
      }
      if (!(max_abs_err < 1e-4f) || (I == kHeadScreenDimInkling2 && max_abs_err != 0.0f)) {
        std::fprintf(stderr, "FAIL SparseRescore H=%d K=%d R=%d max_abs_err=%g\n", I, K, R, max_abs_err);
        std::exit(1);
      }
    }
  }

  HIP_OK(hipFree(d_ids));
  HIP_OK(hipFree(d_xh));
  HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_svh));
  HIP_OK(hipFree(d_suh));
  HIP_OK(hipFree(d_tiles));
}

void TestSelectTopBEdgeCases() {
  std::printf("Testing SelectTopB ties and NaN ordering...\n");
  constexpr int R = 3;
  constexpr int n_blocks = 256;
  constexpr int top_b = 32;
  std::vector<float> h_max(R * n_blocks, -10.0f);
  // Row 0: exact ties -> lower block ID must win.
  for (int g = 0; g < 64; ++g) h_max[0 * n_blocks + g * 4] = 5.0f;
  // Row 1: NaN values must sort after finite values.
  for (int g = 0; g < n_blocks; ++g) h_max[1 * n_blocks + g] = std::numeric_limits<float>::quiet_NaN();
  h_max[1 * n_blocks + 200] = -1e20f;
  h_max[1 * n_blocks + 5] = 0.0f;
  // Row 2: negative infinity mixed with finite values.
  for (int g = 0; g < n_blocks; ++g) h_max[2 * n_blocks + g] = -std::numeric_limits<float>::infinity();
  h_max[2 * n_blocks + 77] = -3.0f;

  float* d_max = DevAlloc<float>(h_max.size());
  int* d_chosen = DevAlloc<int>(R * top_b);
  HIP_OK(hipMemcpy(d_max, h_max.data(), sizeof(float) * h_max.size(), hipMemcpyHostToDevice));
  LaunchHeadScreenSelectTopB(d_max, n_blocks, top_b, R, d_chosen, nullptr);
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());

  std::vector<int> h_chosen(R * top_b);
  HIP_OK(hipMemcpy(h_chosen.data(), d_chosen, sizeof(int) * h_chosen.size(), hipMemcpyDeviceToHost));
  for (int r = 0; r < R; ++r) {
    std::vector<int> ref(n_blocks);
    for (int g = 0; g < n_blocks; ++g) ref[g] = g;
    std::partial_sort(ref.begin(), ref.begin() + top_b, ref.end(), [&](int a, int b) {
      return HeadScreenBlockBefore(h_max[r * n_blocks + a], a, h_max[r * n_blocks + b], b);
    });
    for (int s = 0; s < top_b; ++s) {
      if (h_chosen[r * top_b + s] != ref[s]) {
        std::fprintf(stderr, "FAIL SelectTopB edge r=%d s=%d got=%d exp=%d\n",
                     r, s, h_chosen[r * top_b + s], ref[s]);
        std::exit(1);
      }
    }
  }
  HIP_OK(hipFree(d_chosen));
  HIP_OK(hipFree(d_max));
}

void TestSelectRescoredAndArgmaxParity() {
  std::printf("Testing SelectRescoredPackets & Argmax parity (ties, margins, NaN)...\n");
  constexpr int R = 4;
  constexpr int top_b = 64;
  constexpr int n_cand = top_b * 128;
  constexpr int V = 248320;

  uint64_t rng = 0xfeedfacecafebeefull;
  std::vector<int> h_chosen(R * top_b);
  std::vector<float> h_rescored(R * n_cand);
  std::vector<float> h_full(static_cast<size_t>(R) * V, -1e9f);

  for (int r = 0; r < R; ++r) {
    // Pick distinct non-contiguous blocks with realistic peaked logit range: background [-25, -5] and
    // 96 distinct-shard peaks in [4.7, 18.0] so k=64 with margin=4.0 stays cleanly above the noise floor.
    for (int s = 0; s < top_b; ++s) {
      const int g = (s * 29 + r * 7) % (V / 128);
      h_chosen[r * top_b + s] = g;
      for (int j = 0; j < 128; ++j) {
        const float v = RandUniform(rng, -25.0f, -5.0f);
        h_rescored[(r * top_b + s) * 128 + j] = v;
        h_full[static_cast<size_t>(r) * V + g * 128 + j] = v;
      }
    }
    for (int p = 0; p < 96; ++p) {
      const int s = (p * 3 + r) % top_b;
      const int j = (p * 7 + 5) & 127;
      const int g = h_chosen[r * top_b + s];
      const float v = 18.0f - static_cast<float>(p) * 0.14f;
      h_rescored[(r * top_b + s) * 128 + j] = v;
      h_full[static_cast<size_t>(r) * V + g * 128 + j] = v;
    }
  }
  // Row 0: exact tie at peak -> lower token ID wins.
  const int g_lo = std::min(h_chosen[0], h_chosen[1]);
  const int g_hi = std::max(h_chosen[0], h_chosen[1]);
  const int s_lo = (h_chosen[0] == g_lo) ? 0 : 1;
  const int s_hi = (h_chosen[0] == g_hi) ? 0 : 1;
  h_rescored[(0 * top_b + s_lo) * 128 + 3] = 20.0f;
  h_rescored[(0 * top_b + s_hi) * 128 + 3] = 20.0f;
  h_full[0 * V + g_lo * 128 + 3] = 20.0f;
  h_full[0 * V + g_hi * 128 + 3] = 20.0f;

  // Row 3: NaN injection -> Argmax must return -1 and SelectRescoredPackets must set invalid=1.
  h_rescored[(3 * top_b + 5) * 128 + 17] = std::numeric_limits<float>::quiet_NaN();
  h_full[static_cast<size_t>(3) * V + h_chosen[3 * top_b + 5] * 128 + 17] = std::numeric_limits<float>::quiet_NaN();

  float* d_rescored = DevAlloc<float>(h_rescored.size());
  int* d_chosen = DevAlloc<int>(h_chosen.size());
  float* d_full = DevAlloc<float>(h_full.size());
  int* d_ids = DevAlloc<int>(R);
  HIP_OK(hipMemcpy(d_rescored, h_rescored.data(), sizeof(float) * h_rescored.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_chosen, h_chosen.data(), sizeof(int) * h_chosen.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_full, h_full.data(), sizeof(float) * h_full.size(), hipMemcpyHostToDevice));

  LaunchHeadScreenArgmax(d_rescored, d_chosen, top_b, R, V, d_ids, nullptr);
  HIP_OK(hipDeviceSynchronize());
  std::vector<int> h_ids(R);
  HIP_OK(hipMemcpy(h_ids.data(), d_ids, sizeof(int) * R, hipMemcpyDeviceToHost));
  if (h_ids[0] != g_lo * 128 + 3) {
    std::fprintf(stderr, "FAIL Argmax tie: got=%d exp=%d\n", h_ids[0], g_lo * 128 + 3);
    std::exit(1);
  }
  if (h_ids[3] != -1) {
    std::fprintf(stderr, "FAIL Argmax NaN: got=%d exp=-1\n", h_ids[3]);
    std::exit(1);
  }

  sampling::GpuShortlist shortlist;
  sampling::ShortlistRowSpecs specs{};
  specs.k[0] = 20; specs.margin[0] = 1.5f;
  specs.k[1] = 40; specs.margin[1] = 0.0f;
  specs.k[2] = 64; specs.margin[2] = 4.0f;
  specs.k[3] = 20; specs.margin[3] = 1.5f;

  const auto p_res = shortlist.SelectRescoredPackets(d_rescored, d_chosen, top_b, R, V, specs);
  const auto p_full = shortlist.SelectPackets(d_full, R, V, V, specs);
  if (p_res.size() != R || p_full.size() != R) {
    std::fprintf(stderr, "FAIL shortlist size mismatch\n");
    std::exit(1);
  }
  for (int r = 0; r < R; ++r) {
    if (p_res[r].invalid != p_full[r].invalid) {
      std::fprintf(stderr, "FAIL invalid mismatch r=%d res=%u full=%u\n", r, p_res[r].invalid, p_full[r].invalid);
      std::exit(1);
    }
    if (r == 3) {
      if (!p_res[r].invalid) {
        std::fprintf(stderr, "FAIL NaN row 3 not marked invalid\n");
        std::exit(1);
      }
      continue;
    }
    if (p_res[r].count < specs.k[r] || p_res[r].count > sampling::kShortlistCapacity) {
      std::fprintf(stderr, "FAIL invalid rescored count r=%d count=%d\n", r, p_res[r].count);
      std::exit(1);
    }
    // Every rescored token with value >= p_res[r].cutoff must appear in p_res[r].
    std::vector<std::pair<int, float>> got_items;
    for (int i = 0; i < p_res[r].count; ++i)
      got_items.emplace_back(p_res[r].items[i].token, p_res[r].items[i].value);
    std::sort(got_items.begin(), got_items.end());
    std::vector<std::pair<int, float>> exp_items;
    for (int s = 0; s < top_b; ++s) {
      const int g = h_chosen[r * top_b + s];
      for (int j = 0; j < 128; ++j) {
        const float v = h_rescored[(r * top_b + s) * 128 + j];
        if (v >= p_res[r].cutoff) exp_items.emplace_back(g * 128 + j, v);
      }
    }
    std::sort(exp_items.begin(), exp_items.end());
    if (got_items != exp_items) {
      std::fprintf(stderr, "FAIL rescored cutoff completeness r=%d got=%zu exp=%zu\n",
                   r, got_items.size(), exp_items.size());
      std::exit(1);
    }
    // Verify identical host sampling distribution and keyed draw vs full-vocab SelectPackets.
    sampling::Options opt{};
    opt.temperature = 0.7;
    opt.top_p = 0.80;
    opt.top_k = specs.k[r];
    opt.presence_penalty = (r == 0) ? 1.5 : 0.0;
    opt.seed = 42u + static_cast<uint64_t>(r);
    const int pen_tok = g_lo * 128 + 3;
    sampling::PenaltyHistory hist = (opt.presence_penalty > 0.0)
                                        ? sampling::PenaltyHistory(std::span<const int>(&pen_tok, 1), 1, V)
                                        : sampling::PenaltyHistory();
    const auto d_res = sampling::VerifyShortlistPacket(p_res[r], opt, hist);
    const auto d_full_p = sampling::VerifyShortlistPacket(p_full[r], opt, hist);
    if (!d_res || !d_full_p) {
      std::fprintf(stderr, "FAIL VerifyShortlistPacket uncertified r=%d\n", r);
      std::exit(1);
    }
    for (uint64_t pos = 0; pos < 16; ++pos) {
      if (d_res->KeyedSample(opt.seed, pos) != d_full_p->KeyedSample(opt.seed, pos)) {
        std::fprintf(stderr, "FAIL keyed sample mismatch r=%d pos=%llu\n", r, (unsigned long long)pos);
        std::exit(1);
      }
    }
  }

  HIP_OK(hipFree(d_ids));
  HIP_OK(hipFree(d_full));
  HIP_OK(hipFree(d_chosen));
  HIP_OK(hipFree(d_rescored));
}

}  // namespace

int main() {
  TestSelectTopBEdgeCases();
  TestSelectRescoredAndArgmaxParity();
  TestShape(2048, 16384, 8);
  TestShape(2048, 16384, 6);
  TestShape(2048, 16384, 5);
  TestShape(2560, 16384, 6);
  TestShape(3072, 120832, 6);
  static_assert(HeadScreenSupportsEngineOrder(2304, 201088, 6));
  static_assert(!HeadScreenSupportsEngineOrder(2304, 201024, 6));
  static_assert(!HeadScreenSupportsEngineOrder(2304, 201088, 8));
  TestShape(2304, 201088, 6);
  std::printf("ALL head_screen_gpu_test PASSED\n");
  return 0;
}
