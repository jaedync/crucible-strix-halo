// End-to-end gfx1151 GPU parity test for Inkling 2 Phase 2:
//   1. QuantEmbedding (mul1 1D trellis + 256-pt FWHT + embed_norm) GPU vs Host CPU
//   2. Crucible EXL3 mul1 K = 2, 3, 4, 5, 6, 7, 8 reuse + bounds rejection (K=1/9, stride, max_io)
//   3. 3-arena device weight allocation audit + Upload* fail-closed validation
//   4. Full Inkling2Tiny GPU vs Phase 1 CPU Oracle (cpu_forward.h):
//      - All 16 logical apps layer-by-layer + final logits (FP32 <= 1e-4, BF16 <= 1e-3)
//      - Prefill (T = 22) == incremental R = 1 == chunked R = 2 (C1 boundary repro!) == chunked R = 4
//      - Edge geometries: loop_passes == 1, sconv_kernel == 1, full_attn_stride == 1
//      - Fail-closed ForwardTokensGpu checks + st.pos preservation on error
#include "../../engine/model/inkling2/cpu_forward.h"
#include "../../engine/model/inkling2/gpu_forward.h"
#include "../../engine/model/inkling2/gpu_tree.h"
#include "../../engine/model/inkling2/gpu_forward_graph.h"
#include "../../engine/model/inkling2/gpu_mtp_state.h"
#include "../../engine/model/inkling2/gpu_slot_batch.h"
#include "../../engine/model/inkling2/quant_embed.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using namespace crucible::inkling2;

template <class Exc, class Fn>
static void AssertThrows(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Exc&) {
    threw = true;
  }
  assert(threw);
}

static float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    assert(std::isfinite(a[i]) && std::isfinite(b[i]));
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

static float RelL2Diff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = double(a[i]) - double(b[i]);
    num += d * d;
    den += double(b[i]) * double(b[i]);
  }
  return float(std::sqrt(num / std::max(den, 1e-30)));
}

static uint16_t F32ToF16Bits(float x) {
  const _Float16 h = static_cast<_Float16>(x);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

// ---------------------------------------------------------------------------
// Test 1: QuantEmbedding GPU vs Host CPU (K = 6 Mini hidden=2304 & K = 4 Tiny hidden=32)
// ---------------------------------------------------------------------------
static void TestQuantEmbeddingParity() {
  std::mt19937 rng(20261206u);
  for (auto [hidden, k, vocab] : std::vector<std::tuple<int, int, int>>{{2304, 6, 16}, {32, 4, 12}}) {
    const int groups = crucible::EmbedTrellisGroups(hidden);
    const int gwords = 1 + 16 * k;
    const size_t row_words = size_t(groups) * size_t(gwords);
    std::vector<uint16_t> trellis(size_t(vocab) * row_words);
    std::uniform_int_distribution<uint32_t> u16(0, 65535);
    std::uniform_real_distribution<float> scale_dist(0.05f, 0.4f);
    for (int v = 0; v < vocab; ++v) {
      for (int g = 0; g < groups; ++g) {
        uint16_t* gp = trellis.data() + size_t(v) * row_words + size_t(g) * size_t(gwords);
        gp[0] = F32ToF16Bits(scale_dist(rng));
        for (int w = 1; w < gwords; ++w) gp[w] = uint16_t(u16(rng));
      }
    }
    std::vector<uint16_t> signs_f16(size_t(groups * crucible::kEmbedGroupDim));
    for (auto& s : signs_f16) s = F32ToF16Bits((u16(rng) & 1u) ? 1.0f : -1.0f);

    std::uniform_real_distribution<float> norm_dist(0.5f, 1.5f);
    std::vector<float> embed_norm(static_cast<size_t>(hidden));
    for (float& x : embed_norm) x = norm_dist(rng);

    const QuantEmbedView view = MakeQuantEmbedView(
        reinterpret_cast<const uint8_t*>(trellis.data()), trellis.size() * sizeof(uint16_t),
        reinterpret_cast<const uint8_t*>(signs_f16.data()), signs_f16.size() * sizeof(uint16_t),
        vocab, hidden, k);

    const std::vector<int> tokens = {0, 3, vocab - 1, 5};
    const int R = int(tokens.size());
    std::vector<float> cpu_out(size_t(R * hidden));
    std::vector<float> raw(static_cast<size_t>(hidden));
    for (int t = 0; t < R; ++t) {
      DecodeQuantEmbedRowF32(view, tokens[size_t(t)], raw.data());
      ApplyEmbedNormF32(raw.data(), embed_norm.data(), hidden, 1e-6f, cpu_out.data() + size_t(t * hidden));
    }

    uint16_t* d_trellis = nullptr;
    float* d_signs = nullptr;
    float* d_norm = nullptr;
    int* d_toks = nullptr;
    float* d_out = nullptr;
    HIP_OK(hipMalloc(&d_trellis, trellis.size() * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&d_signs, view.signs_f32.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_norm, embed_norm.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_toks, tokens.size() * sizeof(int)));
    HIP_OK(hipMalloc(&d_out, cpu_out.size() * sizeof(float)));
    HIP_OK(hipMemcpy(d_trellis, trellis.data(), trellis.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_signs, view.signs_f32.data(), view.signs_f32.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_norm, embed_norm.data(), embed_norm.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_toks, tokens.data(), tokens.size() * sizeof(int), hipMemcpyHostToDevice));

    InklingQuantEmbedNormKernel<<<R, 256>>>(d_trellis, d_signs, d_norm, d_toks, R, hidden, groups, k, 1e-6f, false,
                                            d_out);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());

    std::vector<float> gpu_out(cpu_out.size());
    HIP_OK(hipMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipFree(d_trellis));
    HIP_OK(hipFree(d_signs));
    HIP_OK(hipFree(d_norm));
    HIP_OK(hipFree(d_toks));
    HIP_OK(hipFree(d_out));

    const float diff = MaxAbsDiff(gpu_out, cpu_out);
    std::printf("PASS: TestQuantEmbeddingParity (hidden=%d, K=%d) max_abs=%.3e\n", hidden, k, diff);
    assert(diff <= 1e-5f);
  }
}

// ---------------------------------------------------------------------------
// Test 2: Crucible EXL3 mul1 K = 2..8 reuse (host reference vs GPU LinGemv)
// ---------------------------------------------------------------------------
static void HostWht128(float* v) {
  for (int h = 1; h < 128; h <<= 1) {
    for (int base = 0; base < 128; base += 2 * h) {
      for (int j = 0; j < h; ++j) {
        const float a = v[base + j];
        const float b = v[base + h + j];
        v[base + j] = a + b;
        v[base + h + j] = a - b;
      }
    }
  }
  const float s = 1.0f / std::sqrt(128.0f);
  for (int i = 0; i < 128; ++i) v[i] *= s;
}

template <int K>
static void HostDecodeExl3TileMul1K(const uint32_t* tile_u32, float w16x16[16][16]) {
  const auto& cb = crucible::EmbedMul1Codebook();
  constexpr int T = 8 * K;
  for (int lane = 0; lane < 32; ++lane) {
    const crucible::LaneWindow<K> win(lane);
    const uint32_t w0 = tile_u32[win.d0];
    const uint32_t w1 = tile_u32[(win.d0 + 1) % T];
    const uint32_t w2 = tile_u32[(win.d0 + 2) % T];
    uint32_t st[8];
    crucible::LaneStates<K>(w0, w1, w2, win.shift, st);
    for (int e = 0; e < 8; ++e) {
      int row = 0, col = 0;
      crucible::TilePos(crucible::kCbMul1, 8 * lane + e, &row, &col);
      w16x16[row][col] = cb[st[e] & 0xFFFFu];
    }
  }
}

static void HostDecodeExl3TileMul1(const uint32_t* tile_u32, int k, float w16x16[16][16]) {
  switch (k) {
    case 2: HostDecodeExl3TileMul1K<2>(tile_u32, w16x16); return;
    case 3: HostDecodeExl3TileMul1K<3>(tile_u32, w16x16); return;
    case 4: HostDecodeExl3TileMul1K<4>(tile_u32, w16x16); return;
    case 5: HostDecodeExl3TileMul1K<5>(tile_u32, w16x16); return;
    case 6: HostDecodeExl3TileMul1K<6>(tile_u32, w16x16); return;
    case 7: HostDecodeExl3TileMul1K<7>(tile_u32, w16x16); return;
    case 8: HostDecodeExl3TileMul1K<8>(tile_u32, w16x16); return;
    default: assert(false);
  }
}

static void TestExl3Mul1Reuse() {
  constexpr int I = 256;
  constexpr int O = 128;
  constexpr int R = 11;
  std::mt19937 rng(991122u);
  std::uniform_int_distribution<uint32_t> u32(0, 0xFFFFFFFFu);
  std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

  Inkling2Geometry g = kInkling2Tiny;
  g.hidden = 256;
  g.unpadded_vocab = 128;
  g.vocab = 128;
  Inkling2DeviceWorkspace ws(g, R);

  // Test all 7 supported integer widths K = 2..8.
  for (int k : {2, 3, 4, 5, 6, 7, 8}) {
    const int A = I / 16, B = O / 16;
    const size_t t_dwords = size_t(8 * k);
    std::vector<uint32_t> raw_trellis(size_t(A * B) * t_dwords);
    for (auto& w : raw_trellis) w = u32(rng);

    std::vector<uint16_t> suh_f16(I), svh_f16(O);
    for (int i = 0; i < I; ++i) suh_f16[size_t(i)] = F32ToF16Bits((i & 1) ? 0.5f : -0.5f);
    for (int o = 0; o < O; ++o) svh_f16[size_t(o)] = F32ToF16Bits((o & 1) ? 0.25f : -0.25f);

    std::vector<float> x_host(size_t(R * I));
    for (float& v : x_host) v = fdist(rng);

    std::vector<float> w_full(size_t(I * O), 0.0f);
    for (int a = 0; a < A; ++a) {
      for (int b = 0; b < B; ++b) {
        float tile[16][16];
        HostDecodeExl3TileMul1(raw_trellis.data() + (size_t(a) * size_t(B) + size_t(b)) * t_dwords, k, tile);
        for (int r = 0; r < 16; ++r) {
          for (int c = 0; c < 16; ++c) {
            w_full[size_t(a * 16 + r) * size_t(O) + size_t(b * 16 + c)] = tile[r][c];
          }
        }
      }
    }
    std::vector<float> y_cpu(size_t(R * O), 0.0f);
    for (int r = 0; r < R; ++r) {
      std::vector<float> xh(I);
      for (int i = 0; i < I; ++i) {
        const float xf = float(static_cast<_Float16>(x_host[size_t(r * I + i)]));
        const float sf = crucible::EmbedF16ToF32(suh_f16[size_t(i)]);
        xh[size_t(i)] = float(static_cast<_Float16>(xf * sf));
      }
      for (int blk = 0; blk < I; blk += 128) HostWht128(xh.data() + blk);
      for (int i = 0; i < I; ++i) xh[size_t(i)] = float(static_cast<_Float16>(xh[size_t(i)]));
      std::vector<float> tmp(O, 0.0f);
      for (int o = 0; o < O; ++o) {
        float acc = 0.0f;
        for (int i = 0; i < I; ++i) acc += xh[size_t(i)] * w_full[size_t(i * O + o)];
        tmp[size_t(o)] = acc;
      }
      for (int blk = 0; blk < O; blk += 128) HostWht128(tmp.data() + blk);
      for (int o = 0; o < O; ++o) {
        y_cpu[size_t(r * O + o)] = tmp[size_t(o)] * crucible::EmbedF16ToF32(svh_f16[size_t(o)]);
      }
    }

    DeviceArena arena(Exl3MatrixBytes(I, O, k));
    const Inkling2LinearRef lin = UploadExl3LinearToArena(
        arena, reinterpret_cast<const uint8_t*>(raw_trellis.data()), suh_f16.data(), svh_f16.data(), I, O, k);

    float* d_x = nullptr;
    float* d_batch = nullptr;
    float* d_y1 = nullptr;
    HIP_OK(hipMalloc(&d_x, size_t(R * I) * sizeof(float)));
    HIP_OK(hipMalloc(&d_batch, size_t(R * O) * sizeof(float)));
    HIP_OK(hipMalloc(&d_y1, size_t(R * O) * sizeof(float)));
    HIP_OK(hipMemcpy(d_x, x_host.data(), size_t(R * I) * sizeof(float), hipMemcpyHostToDevice));

    LaunchInkling2Exl3Linear(lin, d_x, R, O, d_batch, ws);
    for (int r = 0; r < R; ++r) {
      LaunchInkling2Exl3Linear(lin, d_x + size_t(r * I), 1, O, d_y1 + size_t(r * O), ws);
    }
    HIP_OK(hipDeviceSynchronize());

    std::vector<float> batch_host(size_t(R * O)), y1_host(size_t(R * O));
    HIP_OK(hipMemcpy(batch_host.data(), d_batch, batch_host.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(y1_host.data(), d_y1, y1_host.size() * sizeof(float), hipMemcpyDeviceToHost));

    // An extra output column selects the separate input transform. Compare every tail row.
    std::vector<float> padded(R * (O + 1), -13.5f);
    DeviceArena extra(1 << 20);
    auto* pad = extra.UploadVector(padded);
    LaunchInkling2Exl3Linear(lin, d_x, R, O + 1, pad, ws);
    HIP_OK(hipMemcpy(padded.data(), pad, padded.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r) {
      assert(std::memcmp(batch_host.data() + r * O, padded.data() + r * (O + 1), O * sizeof(float)) == 0);
      assert(padded[r * (O + 1) + O] == -13.5f);
    }
    Exl3ProjectionBatch batch;
    std::vector<float> copies(5 * R * O);
    auto* dst = extra.UploadVector(copies);
    for (int i = 0; i < 5; ++i) batch.Add(lin, d_x, dst + i * R * O, I, O);
    AssertThrows<std::invalid_argument>([&] { batch.Add(lin, d_x, dst, I, O); });
    LaunchExl3Projections(batch, R, nullptr);
    HIP_OK(hipMemcpy(copies.data(), dst, copies.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 0; i < 5; ++i) {
      assert(std::memcmp(copies.data() + i * R * O, y1_host.data(), R * O * sizeof(float)) == 0);
    }

    // H3 / M2 negative tests on the first K iteration.
    if (k == 4) {
      Inkling2LinearRef bad_k1 = lin;
      bad_k1.k = 1;
      AssertThrows<std::invalid_argument>([&] { LaunchInkling2Exl3Linear(bad_k1, d_x, 1, O, d_y1, ws); });
      Inkling2LinearRef bad_k9 = lin;
      bad_k9.k = 9;
      AssertThrows<std::invalid_argument>([&] { LaunchInkling2Exl3Linear(bad_k9, d_x, 1, O, d_y1, ws); });
      AssertThrows<std::invalid_argument>([&] { LaunchInkling2Exl3Linear(lin, d_x, 1, O - 1, d_y1, ws); });
      Inkling2LinearRef bad_io = lin;
      bad_io.out_dim = int(ws.max_io + 128);
      AssertThrows<std::invalid_argument>([&] { LaunchInkling2Exl3Linear(bad_io, d_x, 1, bad_io.out_dim, d_y1, ws); });
      AssertThrows<std::invalid_argument>([&] {
        (void)UploadExl3LinearToArena(arena, reinterpret_cast<const uint8_t*>(raw_trellis.data()), nullptr,
                                      svh_f16.data(), I, O, 4);
      });
    }

    HIP_OK(hipFree(d_x));
    HIP_OK(hipFree(d_batch));
    HIP_OK(hipFree(d_y1));

    const float rel_cpu = RelL2Diff(batch_host, y_cpu);
    const float batch_diff = MaxAbsDiff(batch_host, y1_host);
    std::printf("PASS: TestExl3Mul1Reuse (K=%d, I=%d, O=%d) rel_vs_cpu=%.3e, batch_vs_R1=%.3e\n",
                k, I, O, rel_cpu, batch_diff);
    assert(rel_cpu <= 5e-4f);
    assert(batch_diff == 0.0f);
  }
}

// ---------------------------------------------------------------------------
// Synthetic deterministic weights generator for any valid Inkling2Geometry
// ---------------------------------------------------------------------------
static Inkling2Weights MakeSyntheticWeights(const Inkling2Geometry& g, uint32_t seed = 424242u) {
  std::mt19937 rng(seed);
  auto fill = [&](std::vector<float>& v, size_t n, float scale) {
    v.resize(n);
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& x : v) x = dist(rng);
  };
  auto fill_ones = [&](std::vector<float>& v, size_t n, float jitter) {
    v.resize(n);
    std::normal_distribution<float> dist(1.0f, jitter);
    for (float& x : v) x = dist(rng);
  };

  Inkling2Weights w;
  w.geom = g;
  const size_t d = size_t(g.hidden);
  const size_t q_dim = size_t(g.q_heads * g.head_dim);
  const size_t kv_dim = size_t(g.kv_heads * g.head_dim);
  const size_t r_dim = size_t(g.q_heads * g.d_rel);

  fill(w.embed, size_t(g.vocab) * d, 0.25f);
  fill_ones(w.embed_norm, d, 0.1f);
  fill_ones(w.final_norm, d, 0.1f);
  fill(w.output_query, d, 0.15f);
  if (g.loop_passes > 1) fill(w.message_query, size_t(g.LoopLen()) * 4 * d, 0.15f);
  fill(w.unembed, size_t(g.unpadded_vocab) * d, 0.12f);

  w.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    LayerWeights& lw = w.layers[size_t(l)];
    lw.is_full = g.IsFullAttn(l);
    lw.is_loop = g.IsLoopLayer(l);
    fill(lw.mlp_query, d, 0.15f);
    if (l > 0) fill(lw.attn_query, lw.is_full ? 3 * d : d, 0.15f);
    if (lw.is_full) {
      fill_ones(lw.q_input_norm, d, 0.1f);
      fill_ones(lw.k_input_norm, d, 0.1f);
      fill_ones(lw.v_input_norm, d, 0.1f);
      fill(lw.k_sconv_w, size_t(g.sconv_kernel) * kv_dim, 0.2f);
      fill(lw.k_sconv_dyn, size_t(g.kv_heads * g.sconv_kernel) * d, 0.1f);
      fill(lw.v_sconv_w, size_t(g.sconv_kernel) * kv_dim, 0.2f);
      fill(lw.v_sconv_dyn, size_t(g.kv_heads * g.sconv_kernel) * d, 0.1f);
    } else {
      fill_ones(lw.input_norm, d, 0.1f);
      fill(lw.k_sconv_w, kv_dim * size_t(g.sconv_kernel), 0.2f);
      fill(lw.v_sconv_w, kv_dim * size_t(g.sconv_kernel), 0.2f);
    }
    fill_ones(lw.mlp_norm, d, 0.1f);
    fill(lw.wq, q_dim * d, 0.15f);
    fill(lw.wk, kv_dim * d, 0.15f);
    fill(lw.wv, kv_dim * d, 0.15f);
    fill(lw.wo, d * q_dim, 0.15f);
    fill(lw.gate_attn, q_dim * d, 0.15f);
    fill(lw.wr, r_dim * d, 0.15f);
    fill(lw.sink_proj, size_t(g.q_heads) * d, 0.15f);
    fill_ones(lw.q_clip_s, q_dim, 0.1f);
    fill_ones(lw.rel_clip_s, r_dim, 0.1f);
    const int rel_ext = lw.is_full ? g.rel_extent : g.sliding_window;
    fill(lw.rel_proj, size_t(g.d_rel * rel_ext), 0.15f);
    fill(lw.post_attn_conv, d * size_t(g.sconv_kernel), 0.2f);
    fill(lw.post_mlp_conv, d * size_t(g.sconv_kernel), 0.2f);
    fill(lw.router_w, size_t(g.n_experts) * d, 0.2f);
    fill(lw.router_bias, size_t(g.n_experts), 0.05f);
    fill(lw.gate_up, size_t(g.n_experts) * size_t(2 * g.moe_inter) * d, 0.12f);
    fill(lw.down, size_t(g.n_experts) * d * size_t(g.moe_inter), 0.12f);
    if (lw.is_loop) {
      auto fill_ctrl = [&](MessageGateWeights& mg) {
        fill(mg.down, size_t(g.loop_gate_rank) * 2 * d, 0.12f);
        fill(mg.gain, d * size_t(g.loop_gate_rank), 0.12f);
        fill(mg.forget, d * size_t(g.loop_gate_rank), 0.12f);
      };
      fill_ctrl(lw.ctrl_q);
      fill_ctrl(lw.ctrl_k);
      fill_ctrl(lw.ctrl_v);
      fill_ctrl(lw.ctrl_mlp);
    }
  }
  return w;
}

// ---------------------------------------------------------------------------
// Test 3 & 4: 3-Arena Audit, C1 SWA Regressions, Full Inkling2Tiny Parity
// ---------------------------------------------------------------------------
static void TestInkling2TinyGpuParity() {
  const Inkling2Weights host_w = MakeSyntheticWeights(kInkling2Tiny);
  const Inkling2Geometry g = host_w.geom;

  // M2: UploadInkling2DenseWeights rejects truncated tensors and mismatched layer flags.
  {
    Inkling2Weights bad = host_w;
    bad.layers[0].wq.pop_back();
    AssertThrows<std::invalid_argument>([&] { (void)UploadInkling2DenseWeights(bad); });
  }
  {
    Inkling2Weights bad = host_w;
    bad.layers[0].is_full = !bad.layers[0].is_full;
    AssertThrows<std::invalid_argument>([&] { (void)UploadInkling2DenseWeights(bad); });
  }

  Inkling2DeviceWeights dev_w = UploadInkling2DenseWeights(host_w);

  assert(dev_w.AllocationCount() == size_t(g.layers) + 2);
  auto check_aligned = [](const void* p) {
    assert(p != nullptr);
    assert((reinterpret_cast<uintptr_t>(p) % kGpuWeightAlign) == 0);
  };
  check_aligned(dev_w.dense_embed);
  assert(dev_w.arena2_small_embed.Contains(dev_w.dense_embed));
  assert(dev_w.arena1_attn_head.Contains(dev_w.unembed.dense_w));
  for (int l = 0; l < g.layers; ++l) {
    check_aligned(dev_w.layers[size_t(l)].dense_gate_up);
    check_aligned(dev_w.layers[size_t(l)].wq.dense_w);
    check_aligned(dev_w.layers[size_t(l)].router_w.data);
    assert(dev_w.arena0_moe_layers[size_t(l)].Contains(dev_w.layers[size_t(l)].dense_gate_up));
    assert(dev_w.arena0_moe_layers[size_t(l)].Contains(dev_w.layers[size_t(l)].dense_down));
    assert(dev_w.arena1_attn_head.Contains(dev_w.layers[size_t(l)].wq.dense_w));
    assert(dev_w.arena2_small_embed.Contains(dev_w.layers[size_t(l)].router_w.data));
  }
  std::printf("PASS: Test3ArenaAuditAndUploadValidation (allocs=%zu)\n", dev_w.AllocationCount());

  // 22 tokens = 3.67x SWA wraparound (sliding_window=6) and crosses log_scale_n_floor=4.0.
  const std::vector<int> tokens = {1, 7, 13, 2, 19, 31, 5, 11, 23, 37, 4, 8, 15, 16, 20, 29, 3, 9, 14, 27, 33, 6};
  const int T = int(tokens.size());

  for (bool bf16_act : {false, true}) {
    std::vector<std::vector<float>> cpu_apps(size_t(g.LogicalApps()));
    const std::vector<float> cpu_logits = ForwardTokens(
        host_w, tokens, nullptr, bf16_act,
        [&](int app, const std::vector<float>& h) { cpu_apps[size_t(app)] = h; });

    // GPU Prefill (chunk_size = 22: crosses W=6 three times in one batch, C1 regression).
    Inkling2DeviceState gpu_st_prefill(g, 32);
    Inkling2DeviceWorkspace ws(g, T);
    std::vector<std::vector<float>> gpu_apps(size_t(g.LogicalApps()));
    const std::vector<float> gpu_logits_prefill = ForwardTokensGpu(
        dev_w, tokens, gpu_st_prefill, ws, bf16_act,
        [&](int app, const std::vector<float>& h) { gpu_apps[size_t(app)] = h; });
    assert(gpu_st_prefill.pos == T);
    // A previous request can leave data in the shared workspace. Check every
    // tap against the callback path, including after a wrap and a loop restart.
    Inkling2MtpDeviceWorkspace tap_ws(kInkling2TinyMtp, T);
    Inkling2DeviceState tap_state(g, 32);
    const auto tap_logits = ForwardTokensGpu(dev_w, tokens, tap_state, ws, bf16_act, nullptr, nullptr,
                                            ForwardLogitsMode::kAllRows, 0, &tap_ws);
    assert(tap_logits == gpu_logits_prefill);
    const auto& mg = tap_ws.geom;
    std::vector<float> taps(size_t(T) * mg.num_taps * g.hidden);
    HIP_OK(hipMemcpy(taps.data(), tap_ws.taps, taps.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int t = 0; t < T; ++t) {
      for (int k = 0; k < mg.num_taps; ++k) {
        const auto& expected = gpu_apps[mg.target_layer_ids[k] - 1];
        assert(!std::memcmp(expected.data() + size_t(t) * g.hidden,
                            taps.data() + (size_t(t) * mg.num_taps + k) * g.hidden, g.hidden * sizeof(float)));
      }
    }

    // DFlash needs the normalized output for every row, including prefill rows without logits.
    const auto& dg = kInkling2TinyDFlash;
    std::vector<float> normalized(size_t(T) * g.hidden);
    HIP_OK(hipMemcpy(normalized.data(), ws.h_next, normalized.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (auto mode : {ForwardLogitsMode::kSkipLogits, ForwardLogitsMode::kLastRowOnly, ForwardLogitsMode::kAllRows}) {
      Inkling2DeviceState ds(g, 32);
      HIP_OK(hipMemset(tap_ws.taps, 0xff, taps.size() * sizeof(float)));
      const DFlashTapBuffer capture{&dg, tap_ws.taps, T};
      const auto logits = ForwardTokensGpu(dev_w, tokens, ds, ws, bf16_act, nullptr, nullptr, mode, 0,
                                            nullptr, nullptr, capture);
      if (mode == ForwardLogitsMode::kSkipLogits) assert(logits.empty());
      if (mode == ForwardLogitsMode::kLastRowOnly) {
        assert(logits.size() == size_t(g.unpadded_vocab));
        assert(std::equal(logits.begin(), logits.end(), gpu_logits_prefill.end() - g.unpadded_vocab));
      }
      if (mode == ForwardLogitsMode::kAllRows) assert(logits == gpu_logits_prefill);
      HIP_OK(hipMemcpy(taps.data(), tap_ws.taps, taps.size() * sizeof(float), hipMemcpyDeviceToHost));
      for (int t = 0; t < T; ++t) {
        for (int i = 0; i < dg.num_taps; ++i) {
          const auto& ref = i == dg.num_taps - 1 ? normalized : gpu_apps[dg.target_layer_ids[i] - 1];
          assert(!std::memcmp(ref.data() + size_t(t) * g.hidden,
                              taps.data() + (size_t(t) * dg.num_taps + i) * g.hidden, g.hidden * sizeof(float)));
        }
      }
    }

    float worst_app_abs = 0.0f;
    float worst_app_rel = 0.0f;
    for (int a = 0; a < g.LogicalApps(); ++a) {
      const float d_abs = MaxAbsDiff(gpu_apps[size_t(a)], cpu_apps[size_t(a)]);
      const float d_rel = RelL2Diff(gpu_apps[size_t(a)], cpu_apps[size_t(a)]);
      worst_app_abs = std::max(worst_app_abs, d_abs);
      worst_app_rel = std::max(worst_app_rel, d_rel);
      if (!bf16_act) {
        assert(d_abs <= 1e-5f);
      } else {
        // 16 looped layers with 7-bit BF16 mantissa can flip 1-ULP midpoint ties on parallel sums.
        assert(d_rel <= 5e-2f);
      }
    }
    const float logit_abs = MaxAbsDiff(gpu_logits_prefill, cpu_logits);
    const float logit_rel = RelL2Diff(gpu_logits_prefill, cpu_logits);
    if (!bf16_act) {
      assert(logit_abs <= 1e-5f);
    } else {
      assert(logit_rel <= 3e-2f);
    }

    // GPU Incremental (chunk_size = 1), Chunk-2 (C1 pos0=5, n=2 boundary), and Chunk-4.
    float worst_chunk_eq = 0.0f;
    for (int csz : {1, 2, 4}) {
      Inkling2DeviceState st_c(g, 32);
      std::vector<float> out_c;
      out_c.reserve(gpu_logits_prefill.size());
      for (int off = 0; off < T; off += csz) {
        const int n = std::min(csz, T - off);
        std::vector<int> chunk(tokens.begin() + off, tokens.begin() + off + n);
        const std::vector<float> cl = ForwardTokensGpu(dev_w, chunk, st_c, ws, bf16_act);
        out_c.insert(out_c.end(), cl.begin(), cl.end());
      }
      assert(st_c.pos == T);
      const float eq = MaxAbsDiff(out_c, gpu_logits_prefill);
      worst_chunk_eq = std::max(worst_chunk_eq, eq);
      assert(eq == 0.0f);
    }

    // Explicit C1 repro: 5-token prefix followed by 2-token chunk at pos0=5 crossing W=6.
    {
      Inkling2DeviceState st_b(g, 32);
      std::vector<int> p0(tokens.begin(), tokens.begin() + 5);
      std::vector<int> p1(tokens.begin() + 5, tokens.begin() + 7);
      auto l0 = ForwardTokensGpu(dev_w, p0, st_b, ws, bf16_act);
      auto l1 = ForwardTokensGpu(dev_w, p1, st_b, ws, bf16_act);
      l0.insert(l0.end(), l1.begin(), l1.end());
      std::vector<float> ref7(gpu_logits_prefill.begin(), gpu_logits_prefill.begin() + ptrdiff_t(l0.size()));
      assert(MaxAbsDiff(l0, ref7) == 0.0f);
    }

    std::printf(
        "PASS: TestInkling2TinyGpuParity (bf16=%d) apps_abs=%.3e apps_rel=%.3e "
        "logits_abs=%.3e logits_rel=%.3e chunks(1,2,4,5+2)_vs_prefill=%.3e\n",
        int(bf16_act), worst_app_abs, worst_app_rel, logit_abs, logit_rel, worst_chunk_eq);
  }

  // H3 & M3: ForwardTokensGpu fail-closed checks + st.pos unchanged on exception.
  {
    Inkling2DeviceState st_err(g, 32);
    Inkling2DeviceWorkspace ws_err(g, 4);
    dev_w.quant_embed = true;
    dev_w.embed_k = 0;
    AssertThrows<std::invalid_argument>([&] { (void)ForwardTokensGpu(dev_w, {1, 2}, st_err, ws_err); });
    assert(st_err.pos == 0);
    dev_w.embed_k = 9;
    AssertThrows<std::invalid_argument>([&] { (void)ForwardTokensGpu(dev_w, {1, 2}, st_err, ws_err); });
    assert(st_err.pos == 0);
    dev_w.quant_embed = false;
    dev_w.unembed.out_dim = g.unpadded_vocab - 1;
    AssertThrows<std::invalid_argument>([&] { (void)ForwardTokensGpu(dev_w, {1, 2}, st_err, ws_err); });
    assert(st_err.pos == 0);
  }
  std::printf("PASS: TestForwardFailClosedAndPosPreservation\n");
}

// ---------------------------------------------------------------------------
// Test 5: Edge geometries (loop_passes=1, sconv_kernel=1, full_attn_stride=1)
// ---------------------------------------------------------------------------
static void TestEdgeGeometriesGpuParity() {
  const std::vector<int> toks = {1, 4, 9, 2, 15, 3, 7, 11, 6, 8};

  auto run_case = [&](const char* label, Inkling2Geometry g) {
    assert(g.IsValid());
    const Inkling2Weights hw = MakeSyntheticWeights(g, 777111u);
    const Inkling2DeviceWeights dw = UploadInkling2DenseWeights(hw);
    const std::vector<float> cpu = ForwardTokens(hw, toks, nullptr, false);
    Inkling2DeviceState st_pf(g, 16);
    Inkling2DeviceWorkspace ws(g, int(toks.size()));
    const std::vector<float> gpu_pf = ForwardTokensGpu(dw, toks, st_pf, ws, false);
    Inkling2DeviceState st_inc(g, 16);
    std::vector<float> gpu_inc;
    for (int tok : toks) {
      auto step = ForwardTokensGpu(dw, {tok}, st_inc, ws, false);
      gpu_inc.insert(gpu_inc.end(), step.begin(), step.end());
    }
    const float d_cpu = MaxAbsDiff(gpu_pf, cpu);
    const float d_inc = MaxAbsDiff(gpu_inc, gpu_pf);
    std::printf("PASS: TestEdgeGeometry (%s) vs_cpu=%.3e inc_vs_pf=%.3e\n", label, d_cpu, d_inc);
    assert(d_cpu <= 1e-4f);
    assert(d_inc <= 1e-5f);
  };

  {
    Inkling2Geometry g = kInkling2Tiny;
    g.loop_passes = 1;
    run_case("loop_passes=1", g);
  }
  // The first block of the loop is the restart input, not a previous-pass message.
  for (int blocks : {1, 3}) {
    Inkling2Geometry g = kInkling2Tiny;
    g.loop_end = g.loop_start + blocks * g.attn_res_block;
    g.loop_passes = 4;
    run_case(blocks == 1 ? "empty message history" : "two previous blocks", g);
  }
  {
    Inkling2Geometry g = kInkling2Tiny;
    g.sconv_kernel = 1;
    run_case("sconv_kernel=1", g);
  }
  {
    Inkling2Geometry g = kInkling2Tiny;
    g.full_attn_stride = 1;
    run_case("full_attn_stride=1", g);
  }
}

// ---------------------------------------------------------------------------
// Test 6: Phase 4A prefill ForwardLogitsMode::kSkipLogits + kLastRowOnly parity
// ---------------------------------------------------------------------------
static void TestPrefillSkipLogitsAndLastRowOnlyParity() {
  const auto& g = kInkling2Tiny;
  const Inkling2Weights hw = MakeSyntheticWeights(g, 20261208u);
  const Inkling2DeviceWeights dw = UploadInkling2DenseWeights(hw);
  const std::vector<int> toks = {3, 7, 11, 2, 15, 5, 9, 13, 4, 8, 12, 6};

  Inkling2DeviceState st_all(g, 32);
  Inkling2DeviceWorkspace ws(g, int(toks.size()));
  const std::vector<float> all_logits =
      ForwardTokensGpu(dw, toks, st_all, ws, /*bf16_act_rounding=*/false, nullptr, nullptr, ForwardLogitsMode::kAllRows);
  assert(all_logits.size() == toks.size() * size_t(g.unpadded_vocab));
  const std::vector<float> ref_last(all_logits.end() - std::ptrdiff_t(g.unpadded_vocab), all_logits.end());

  // Multi-chunk prefill with compact ws_prefill (max_logit_rows = 1, R1-M2):
  // chunk 0 uses kSkipLogits (returns empty, skips unembed/D2H),
  // chunk 1 uses kLastRowOnly (returns only [1, unpadded_vocab]).
  Inkling2DeviceState st_opt(g, 32);
  Inkling2DeviceWorkspace ws_compact(g, int(toks.size()), /*max_logit_r=*/1);
  assert(ws_compact.max_logit_rows == 1);
  const std::vector<int> c0(toks.begin(), toks.begin() + 7);
  const std::vector<int> c1(toks.begin() + 7, toks.end());
  bool saw_k_all_reject = false;
  try {
    (void)ForwardTokensGpu(dw, c0, st_opt, ws_compact, false, nullptr, nullptr, ForwardLogitsMode::kAllRows);
  } catch (const std::out_of_range&) {
    saw_k_all_reject = true;
  }
  assert(saw_k_all_reject);
  const std::vector<float> r0 =
      ForwardTokensGpu(dw, c0, st_opt, ws_compact, false, nullptr, nullptr, ForwardLogitsMode::kSkipLogits);
  assert(r0.empty());
  assert(st_opt.pos == 7);
  const std::vector<float> r1 =
      ForwardTokensGpu(dw, c1, st_opt, ws_compact, false, nullptr, nullptr, ForwardLogitsMode::kLastRowOnly);
  assert(r1.size() == size_t(g.unpadded_vocab));
  assert(st_opt.pos == int(toks.size()));

  const float diff = MaxAbsDiff(r1, ref_last);
  std::printf("PASS: TestPrefillSkipLogitsAndLastRowOnlyParity max_abs=%.3e\n", diff);
  assert(diff <= 1e-5f);
}

static void TestBf16Head() {
  constexpr int hidden = 2304, rows = 15, vocab = 265, stride = 384;
  std::mt19937 rng(31103);
  std::vector<float> x(rows * hidden), head(vocab * hidden), y(rows * stride), ref(y);
  std::vector<uint16_t> bits(head.size());
  for (float& a : x) a = float(int(rng() % 1000) - 500) / 321;
  for (size_t i = 0; i < bits.size(); ++i) {
    bits[i] = crucible::EmbedF32ToBf16Rne(float(int(rng() % 1000) - 500) / 3456);
    head[i] = detail::Bf16BitsToF32(bits[i]);
  }
  DeviceArena mem(5 << 20);
  const auto* input = mem.UploadVector(x);
  auto* out = mem.UploadVector(y);
  Inkling2LinearRef lin{};
  lin.in_dim = hidden;
  lin.out_dim = vocab;
  lin.dense_w = mem.UploadVector(head);
  for (int r = 0; r < rows; ++r) LaunchInklingDense(lin, input + r * hidden, 1, stride, out + r * stride, nullptr);
  HIP_OK(hipMemcpy(ref.data(), out, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipMemset(out, 0, y.size() * sizeof(float)));
  lin.dense_w = nullptr;
  lin.bf16_w = mem.UploadVector(bits);
  LaunchInklingDense(lin, input, rows, stride, out, nullptr);
  HIP_OK(hipMemcpy(y.data(), out, y.size() * sizeof(float), hipMemcpyDeviceToHost));
  assert(std::memcmp(ref.data(), y.data(), y.size() * sizeof(float)) == 0);
  DeviceArena fp16(5 << 20);
  for (size_t i = 0; i < bits.size(); ++i) {
    bits[i] = uint16_t(0x3000 + i % 1024);
    head[i] = crucible::EmbedF16ToF32(bits[i]);
  }
  lin.bf16_w = nullptr;
  lin.dense_w = fp16.UploadVector(head);
  for (int r = 0; r < rows; ++r) LaunchInklingDense(lin, input + r * hidden, 1, stride, out + r * stride, nullptr);
  HIP_OK(hipMemcpy(ref.data(), out, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipMemset(out, 0, y.size() * sizeof(float)));
  lin.dense_w = nullptr;
  lin.f16_w = reinterpret_cast<const __half*>(fp16.UploadVector(bits));
  LaunchInklingDense(lin, input, rows, stride, out, nullptr);
  HIP_OK(hipMemcpy(y.data(), out, y.size() * sizeof(float), hipMemcpyDeviceToHost));
  assert(std::memcmp(ref.data(), y.data(), y.size() * sizeof(float)) == 0);
  std::puts("PASS: BF16 and F16 match expanded FP32, including tail and padding");
}

static void TestBlockFp(int in) {
  // Cross the block and expert boundaries with unequal scales and non-monotonic routing.
  constexpr int out = 64, experts = 3, top_k = 2, tokens = 5, slots = tokens * top_k;
  const size_t n = experts * out * in;
  std::mt19937 rng(3019);
  for (bool nv : {true, false}) {
    std::vector<uint8_t> w(n / (nv ? 2 : 1)), scales(n / (nv ? 16 : 32));
    for (auto& b : w) {
      b = uint8_t(rng());
      if (!nv && (b & 127) == 127) b ^= 1;
    }
    for (auto& s : scales) s = nv ? uint8_t(rng() % 127) : uint8_t(105 + rng() % 44);
    std::vector<float> outer{1.f / 3, 0.013f, 0.7f}, dense(n), gu(n), x(slots * in);
    for (auto& v : x) v = float(int(rng() % 65536) - 32768) / 65536;
    for (int i = 0; i < experts; ++i) {
      const size_t base = i * out * in;
      if (nv) DequantizeNvfp4Expert(w.data() + base / 2, scales.data() + base / 16, outer[i], 1, out, in, dense.data() + base);
      else DequantizeMxfp8Expert(w.data() + base, scales.data() + base / 32, out, in, dense.data() + base);
    }
    DeinterleaveGateUp(dense.data(), experts, out, in, gu.data());
    DeviceArena mem(8 << 20);
    DeviceBlockFp packed{mem.UploadVector(w), mem.UploadVector(scales), nv ? mem.UploadVector(outer) : nullptr};
    const int* ids = mem.UploadVector(std::vector<int>{1, 0, 2, 1, 0, 2, 2, 0, 1, 2});
    const float* input = mem.UploadVector(x);
    std::vector<float> ref(slots * out), got(slots * out);
    float* y = mem.UploadVector(ref);
    for (bool down : {false, true}) {
      auto* weights = mem.UploadVector(down ? dense : gu);
      InklingDenseMoeLinearKernel<<<dim3(out / 8, slots), 256>>>(input, weights, ids, tokens, top_k, in, out, down, y);
      HIP_OK(hipMemcpy(ref.data(), y, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemset(y, 0, got.size() * sizeof(float)));
      LaunchBlockFp(packed, input, ids, slots, top_k, in, out, down, y, nullptr);
      HIP_OK(hipMemcpy(got.data(), y, got.size() * sizeof(float), hipMemcpyDeviceToHost));
      assert(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
      if (in % 128) continue;

      // Force an eight-row task followed by a different expert and a padded task.
      // With top_k=1 the dense reference reads the same gathered rows in both directions.
      const auto* ordered = mem.UploadVector(std::vector<int>{1, 1, 1, 1, 1, 1, 1, 1, 2, 2});
      const auto* tasks = mem.UploadVector(std::vector<ExpertGroup>{{1, 0, 8}, {2, 8, 2}, {}});
      InklingDenseMoeLinearKernel<<<dim3(out / 8, slots), 256>>>(input, weights, ordered, slots, 1, in, out, down, y);
      HIP_OK(hipGetLastError());
      HIP_OK(hipMemcpy(ref.data(), y, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemset(y, 0xff, got.size() * sizeof(float)));
      LaunchGroupedBlockFp(packed, input, tasks, 3, in, out, down, y, nullptr);
      HIP_OK(hipMemcpy(got.data(), y, got.size() * sizeof(float), hipMemcpyDeviceToHost));
      assert(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
    }
  }
  std::puts("PASS: packed NVFP4 and MXFP8 match dense FP32 for both projections");
}

static void TestExpertGroups() {
  const auto g = kInkling2Mini;
  constexpr int experts = 128, k = 8;
  std::mt19937 rng(384);
  DeviceArena arena(1 << 20);
  std::vector<int> ids(kMaxGroupedSlots), perm(ids.size()), inverse(ids.size());
  std::vector<ExpertGroup> tasks(ids.size());
  auto* dev_ids = arena.UploadVector(ids);
  auto* dev_perm = arena.UploadVector(perm);
  auto* dev_inverse = arena.UploadVector(inverse);
  auto* dev_tasks = arena.UploadVector(tasks);
  for (int tokens : {2, 3, 4, 5, 6, 7, 8, 11, 16, 128, 255, 512, 2048}) {
    const int slots = tokens * k;
    for (int mode : {0, 1, 2}) {
      for (int i = 0; i < slots; ++i) {
        ids[i] = mode == 0 ? i % k : mode == 1 ? i % experts : int(rng() % experts);
      }
      HIP_OK(hipMemcpy(dev_ids, ids.data(), slots * sizeof(int), hipMemcpyHostToDevice));
      for (bool wide : {true, false}) {
        const int bound = ExpertGroupBound(slots, g.n_experts, wide);
        const bool single_read = tokens <= 8 && wide;
        InklingMoeGroupKernel<<<1, 128, 0>>>(
            dev_ids, slots, wide, bound, dev_tasks, dev_perm, dev_inverse, single_read);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(tasks.data(), dev_tasks, bound * sizeof(ExpertGroup), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(perm.data(), dev_perm, slots * sizeof(int), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(inverse.data(), dev_inverse, slots * sizeof(int), hipMemcpyDeviceToHost));
        std::vector<int> seen(slots);
        for (int j = 0; j < bound; ++j) {
          const auto& t = tasks[j];
          if (!t.rows) continue;
          if (single_read) {
            assert(t.rows >= 1 && t.rows <= 8);
            if (mode == 0) assert(t.rows == tokens);
          } else {
            assert(t.rows == 1 || t.rows == 2 || t.rows == 4 || (wide && t.rows == 8));
          }
          assert(t.first >= 0 && t.first <= slots - t.rows);
          for (int r = t.first; r < t.first + t.rows; ++r) {
            const int s = perm[r];
            assert(s >= 0 && s < slots && inverse[s] == r && t.expert == ids[s]);
            ++seen[s];
          }
        }
        assert(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
      }
      // Also exercise InklingMoeGroupWmmaKernel for both max_rows=32 and max_rows=128 through slots=16384.
      for (int max_rows : {32, 128}) {
        const int bound = std::min(slots, (slots + (max_rows - 1) * g.n_experts) / max_rows + 1);
        InklingMoeGroupWmmaKernel<<<1, 128, 0>>>(
            dev_ids, slots, bound, max_rows, dev_tasks, dev_perm, dev_inverse);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(tasks.data(), dev_tasks, bound * sizeof(ExpertGroup), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(perm.data(), dev_perm, slots * sizeof(int), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(inverse.data(), dev_inverse, slots * sizeof(int), hipMemcpyDeviceToHost));
        std::vector<int> seen(slots);
        for (int j = 0; j < bound; ++j) {
          const auto& t = tasks[j];
          if (!t.rows) continue;
          assert(t.rows >= 1 && t.rows <= max_rows);
          assert(t.first >= 0 && t.first <= slots - t.rows);
          for (int r = t.first; r < t.first + t.rows; ++r) {
            const int s = perm[r];
            assert(s >= 0 && s < slots && inverse[s] == r && t.expert == ids[s]);
            ++seen[s];
          }
        }
        assert(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
      }
    }
  }
}

static std::vector<uint8_t> DeviceBytes(const void*, size_t);

// Reverse physical order so a linear read past the end of a page cannot reach the next logical row.
struct TestKvPages {
  Inkling2DeviceState& st;
  size_t bytes;
  DeviceArena storage;
  std::vector<uint8_t*> table;

  explicit TestKvPages(Inkling2DeviceState& state) : st(state) {
    if (!st.page_table) return;
    const auto& g = st.geom;
    bytes = size_t(g.TotalFullApps()) * 2 * 64 * g.kv_heads * g.head_dim * KvElemBytes(st.kv_format);
    const int count = (st.max_ctx + 63) / 64 + 1;
    storage = DeviceArena(count * bytes);
    HIP_OK(hipMemset(storage.base, 0, storage.capacity));
    for (int i = count - 1; i >= 0; --i) table.push_back(storage.base + i * bytes);
    Upload();
  }

  void Upload() {
    HIP_OK(hipMemcpy(st.page_table, table.data(), table.size() * sizeof(uint8_t*), hipMemcpyHostToDevice));
  }

  void RemapFirst() {
    HIP_OK(hipMemcpy(table.back(), table.front(), bytes, hipMemcpyDeviceToDevice));
    HIP_OK(hipMemset(table.front(), 0xff, bytes));
    std::swap(table.front(), table.back());
    Upload();
  }
};

// The last row is a deep lateral path. Compare every row on the path, the
// committed taps and subsequent serial logits after a sliding-ring wrap.
static void TestTreeCommit(bool paged) {
  auto g = kInkling2Tiny;
  if (paged) g.max_context = 96;
  const auto& dg = kInkling2TinyDFlash;
  const auto weights = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 361));
  crucible::dflash::Tree tree;
  tree.tokens[0] = 1;
  for (int r = 1; r < 32; ++r) tree.Add((r - 1) / 2, r + 1);
  const auto paths = crucible::dflash::Layout(tree);
  Inkling2DeviceWorkspace ws(g, 32);
  const size_t width = dg.FeatureWidth();
  DeviceArena taps(32 * width * sizeof(float)), oracle(32 * width * sizeof(float));
  for (auto fmt : {KvFormat::kF32, KvFormat::kBf16}) {
    Inkling2DeviceState actual(g, g.max_context, fmt, paged), serial(g, g.max_context, fmt);
    TestKvPages pages(actual);
    // Row 31 starts on the second page but commits at position 63.
    if (paged) actual.pos = serial.pos = 51;
    Inkling2VerifyStaging stage(g, 32, fmt);
    for (auto* st : {&actual, &serial}) (void)ForwardTokensGpu(weights, {7, 1, 2, 3, 4, 5, 6}, *st, ws, true);
    DFlashTapBuffer capture{&dg, reinterpret_cast<float*>(taps.base), 32};
    EnqueueTreeGpu(weights, tree, paths, actual, ws, stage, capture, nullptr);
    auto logits = FinishForwardTokensGpu(weights, 32, actual.pos, actual, ws, nullptr,
                                         ForwardLogitsMode::kAllRows, &stage);
    assert(actual.pos == (paged ? 58 : 7));
    const int keep = paths.depth[31] + 1;
    CompactTreeGpu(actual, stage, capture, paths, 31, nullptr);
    CommitVerifyPrefix(actual, stage, keep, nullptr);
    for (int j = 0; j < keep; ++j) {
      int r = paths.key[31][j];
      DFlashTapBuffer taps_row{&dg, reinterpret_cast<float*>(oracle.base) + j * width, 1};
      auto row = ForwardTokensGpu(weights, {tree.tokens[r]}, serial, ws, true, nullptr, nullptr,
                                  ForwardLogitsMode::kAllRows, 0, nullptr, nullptr, taps_row);
      assert(std::memcmp(row.data(), logits.data() + size_t(r) * row.size(), row.size() * sizeof(float)) == 0);
    }
    const size_t bytes = width * keep * sizeof(float);
    assert(DeviceBytes(taps.base, bytes) == DeviceBytes(oracle.base, bytes));
    for (int token : {2, 3, 4, 5}) {
      const auto a = ForwardTokensGpu(weights, {token}, actual, ws, true);
      const auto b = ForwardTokensGpu(weights, {token}, serial, ws, true);
      assert(a == b);
    }
  }
}

static void TestVerifyPrefix() {
  const auto g = kInkling2Tiny;
  const auto weights = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 142));
  const std::vector<int> drafts{3, 4, 5, 6, 7, 8, 9, 10};
  Inkling2DeviceWorkspace ws(g, 8);
  Inkling2VerifyStaging staging(g, 9);
  for (int kept = 1; kept <= 8; ++kept) {
    Inkling2DeviceState tested(g, 32), reference(g, 32);
    for (auto* st : {&tested, &reference}) (void)ForwardTokensGpu(weights, {1, 3, 4, 5, 6}, *st, ws, true);
    auto logits = ForwardTokensGpu(weights, drafts, tested, ws, true, nullptr, nullptr,
                                   ForwardLogitsMode::kAllRows, 0, nullptr, &staging);
    assert(tested.pos == 5);
    AssertThrows<std::logic_error>([&] { CommitVerifyPrefix(reference, staging, kept, nullptr); });
    CommitVerifyPrefix(tested, staging, kept, nullptr);
    AssertThrows<std::logic_error>([&] { CommitVerifyPrefix(tested, staging, kept, nullptr); });
    for (int i = 0; i < kept; ++i) {
      const auto row = ForwardTokensGpu(weights, {drafts[i]}, reference, ws, true);
      assert(std::equal(row.begin(), row.end(), logits.begin() + size_t(i) * g.unpadded_vocab));
    }
    assert(tested.pos == reference.pos);
    for (int token : {11, 12, 13, 14}) {
      const auto a = ForwardTokensGpu(weights, {token}, tested, ws, true);
      const auto b = ForwardTokensGpu(weights, {token}, reference, ws, true);
      assert(a == b);
    }
  }
}

static std::vector<uint8_t> DeviceBytes(const void* p, size_t n) {
  std::vector<uint8_t> out(n);
  if (n) HIP_OK(hipMemcpy(out.data(), p, n, hipMemcpyDeviceToHost));
  return out;
}

static void AssertSameState(const Inkling2DeviceState& a, const Inkling2DeviceState& b) {
  assert(a.pos == b.pos && a.kv_pool_bytes == b.kv_pool_bytes && a.conv_pool_bytes == b.conv_pool_bytes);
  assert(DeviceBytes(a.kv_arena.base, a.kv_pool_bytes) == DeviceBytes(b.kv_arena.base, b.kv_pool_bytes));
  assert(DeviceBytes(a.conv_arena.base, a.conv_pool_bytes) == DeviceBytes(b.conv_arena.base, b.conv_pool_bytes));
}

static void AssertSameBits(const std::vector<float>& a, const std::vector<float>& b, const char* what, int step) {
  if (a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0) return;
  std::fprintf(stderr, "graph replay differs from eager: %s step=%d sizes=%zu/%zu\n", what, step, a.size(), b.size());
  throw std::runtime_error("graph replay parity");
}

static void TestPagedGraphReplay() {
  auto g = kInkling2Tiny;
  g.max_context = 96;
  const auto dw = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 101));
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  for (auto fmt : {KvFormat::kF32, KvFormat::kBf16}) {
    Inkling2DeviceState a(g, 96, fmt, true), b(g, 96, fmt, true);
    Inkling2DeviceState ref_a(g, 96, fmt), ref_b(g, 96, fmt);
    TestKvPages pages_a(a), pages_b(b);
    Inkling2DeviceWorkspace ws(g, 8);
    Inkling2ForwardGraphs graphs(dw);
    a.pos = ref_a.pos = 60;
    b.pos = ref_b.pos = 63;
    HIP_OK(hipDeviceSynchronize());
    for (int step = 0; step < 4; ++step) {
      if (step == 1) {
        pages_a.RemapFirst();
        pages_b.RemapFirst();
      }
      const std::vector<int> one{5 + step}, two{2 + step, 14 - step};
      const auto expected = ForwardTokensGpu(dw, one, ref_a, ws, true, nullptr, stream);
      AssertSameBits(expected, graphs.Forward(dw, one, a, ws, true, stream), "paged AR", step);
      const auto batch = ForwardSlotBatchGpu(dw, two, {&ref_a, &ref_b}, ws, true, stream);
      AssertSameBits(batch, graphs.ForwardSlots(dw, two, {&a, &b}, ws, true, stream, ForwardLogitsMode::kAllRows),
                     "paged slots", step);
    }
    assert(graphs.Stats().captures == 2 && graphs.Stats().replays == 6);
    assert(DeviceBytes(a.kv_arena.base, a.kv_pool_bytes) == DeviceBytes(ref_a.kv_arena.base, a.kv_pool_bytes));
    const size_t row = size_t(g.kv_heads) * g.head_dim * KvElemBytes(fmt);
    int plane = 0;
    for (const auto& step : g.BuildSchedule()) {
      if (!step.is_full) continue;
      const auto& slot = ref_a.kv[step.cache_slot];
      for (const auto* dense : {slot.k, slot.v}) {
        for (int pos = 0; pos < a.pos; pos += 64) {
          const size_t n = std::min(64, a.pos - pos) * row;
          assert(DeviceBytes(pages_a.table[pos / 64] + plane * 64 * row, n) == DeviceBytes(dense + pos * row, n));
        }
        ++plane;
      }
    }
  }
  HIP_OK(hipStreamDestroy(stream));
}

// The packed state must hold the high halves of the FP32 state, whose low halves are zero.
static void AssertPackedState(const Inkling2DeviceState& full, const Inkling2DeviceState& packed) {
  assert(full.kv_format == KvFormat::kF32 && packed.kv_format == KvFormat::kBf16);
  assert(full.pos == packed.pos && full.kv_pool_bytes == 2 * packed.kv_pool_bytes);
  const auto a = DeviceBytes(full.kv_arena.base, full.kv_pool_bytes);
  const auto b = DeviceBytes(packed.kv_arena.base, packed.kv_pool_bytes);
  for (size_t i = 0; i < b.size(); i += 2) {
    assert(a[2 * i] == 0 && a[2 * i + 1] == 0);
    assert(a[2 * i + 2] == b[i] && a[2 * i + 3] == b[i + 1]);
  }
  assert(full.conv_pool_bytes == packed.conv_pool_bytes);
  assert(DeviceBytes(full.conv_arena.base, full.conv_pool_bytes) ==
         DeviceBytes(packed.conv_arena.base, packed.conv_pool_bytes));
}

// Packed BF16 rows against FP32 rows in one model: chunks, AR, verification with partial commits, slot batches and
// rollback. The state comparison after each step finds a stale ring row that the logits do not reach yet.
static void TestPackedKvParity() {
  const auto g = kInkling2Tiny;
  const auto dw = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 551));
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  std::mt19937 rng(20261222u);
  auto random_tokens = [&](int n) {
    std::vector<int> t(static_cast<size_t>(n));
    for (int& x : t) x = 3 + int(rng() % unsigned(g.vocab - 3));
    return t;
  };
  Inkling2DeviceWorkspace ws(g, 24);
  Inkling2ForwardGraphs graphs(dw);  // One cache for both formats: the key must keep them apart.
  Inkling2VerifyStaging stage_f(g, 8), stage_p(g, 8, KvFormat::kBf16);
  Inkling2DeviceState full(g, 96), packed(g, 96, KvFormat::kBf16);

  // Fail closed before a launch: unrounded values, a staging buffer of the other format, a typed read of the other one.
  AssertThrows<std::invalid_argument>([&] { (void)ForwardTokensGpu(dw, {1}, packed, ws, false); });
  AssertThrows<std::invalid_argument>([&] {
    (void)ForwardTokensGpu(dw, {1, 2}, packed, ws, true, nullptr, nullptr, ForwardLogitsMode::kAllRows, 0, nullptr,
                           &stage_f);
  });
  AssertThrows<std::invalid_argument>([&] {
    (void)graphs.Forward(dw, {1, 2}, packed, ws, true, stream, ForwardLogitsMode::kAllRows, nullptr, &stage_f);
  });
  AssertThrows<std::logic_error>([&] { (void)packed.kv[0].K<float>(); });
  AssertThrows<std::logic_error>([&] { (void)full.kv[0].K<uint16_t>(); });
  assert(packed.pos == 0);
  {
    // A refused format must not start a device copy or a stream capture.
    Inkling2DeviceState second(g, 96, KvFormat::kBf16);
    HIP_OK(hipMemset(ws.tokens, 0x5a, 4 * sizeof(int)));
    const auto before = DeviceBytes(ws.tokens, 4 * sizeof(int));
    AssertThrows<std::invalid_argument>([&] { (void)ForwardTokensGpu(dw, {1, 2}, packed, ws, false, nullptr, stream); });
    AssertThrows<std::invalid_argument>([&] { (void)graphs.Forward(dw, {1, 2}, packed, ws, false, stream); });
    AssertThrows<std::invalid_argument>([&] { (void)ForwardSlotBatchGpu(dw, {1, 2}, {&packed, &second}, ws, false, stream); });
    AssertThrows<std::invalid_argument>([&] {
      (void)graphs.ForwardSlots(dw, {1, 2}, {&packed, &second}, ws, false, stream, ForwardLogitsMode::kAllRows);
    });
    HIP_OK(hipStreamSynchronize(stream));
    if (DeviceBytes(ws.tokens, 4 * sizeof(int)) != before) throw std::runtime_error("a refused KV format changed ws.tokens");
    assert(graphs.Size() == 0 && packed.pos == 0 && second.pos == 0);
  }

  int step = 0;
  for (int n : {17, 1, 1, 5, 1, 9, 1, 1}) {
    const auto toks = random_tokens(n);
    AssertSameBits(graphs.Forward(dw, toks, full, ws, true, stream), graphs.Forward(dw, toks, packed, ws, true, stream),
                   "packed chunk", step++);
    HIP_OK(hipStreamSynchronize(stream));
    AssertPackedState(full, packed);
  }
  for (int n : {2, 8, 3, 8, 5, 4}) {
    const auto toks = random_tokens(n);
    const int keep = 1 + int(rng() % unsigned(n));
    const auto a = graphs.Forward(dw, toks, full, ws, true, stream, ForwardLogitsMode::kAllRows, nullptr, &stage_f);
    const auto b = graphs.Forward(dw, toks, packed, ws, true, stream, ForwardLogitsMode::kAllRows, nullptr, &stage_p);
    AssertSameBits(a, b, "packed verify", step++);
    CommitVerifyPrefix(full, stage_f, keep, stream);
    CommitVerifyPrefix(packed, stage_p, keep, stream);
    HIP_OK(hipStreamSynchronize(stream));
    AssertPackedState(full, packed);
  }
  {
    Inkling2DeviceRollbackBuffer log(g, 8, KvFormat::kBf16);
    log.Capture(packed, 8);
    const auto toks = random_tokens(8);
    const auto first = ForwardTokensGpu(dw, toks, packed, ws, true);
    log.RestorePreVerify(packed);  // Full layers keep the 8 rows after pos, so compare the states after the replay.
    AssertSameBits(first, ForwardTokensGpu(dw, toks, full, ws, true), "packed rollback", step++);
    AssertSameBits(first, ForwardTokensGpu(dw, toks, packed, ws, true), "packed rollback replay", step++);
    AssertPackedState(full, packed);
  }

  std::vector<std::unique_ptr<Inkling2DeviceState>> own;
  std::vector<Inkling2DeviceState*> fs, ps;
  std::vector<std::unique_ptr<Inkling2VerifyStaging>> stages;
  std::vector<Inkling2VerifyStaging*> sf, sp;
  for (int s = 0; s < 4; ++s) {
    for (KvFormat f : {KvFormat::kF32, KvFormat::kBf16}) {
      own.push_back(std::make_unique<Inkling2DeviceState>(g, 64 + s, f));
      stages.push_back(std::make_unique<Inkling2VerifyStaging>(g, 4, f));
      (f == KvFormat::kF32 ? fs : ps).push_back(own.back().get());
      (f == KvFormat::kF32 ? sf : sp).push_back(stages.back().get());
    }
    const auto prompt = random_tokens(1 + 5 * s);
    AssertSameBits(ForwardTokensGpu(dw, prompt, *fs.back(), ws, true), ForwardTokensGpu(dw, prompt, *ps.back(), ws, true),
                   "packed slot prompt", s);
  }
  AssertThrows<std::invalid_argument>([&] { (void)ForwardSlotBatchGpu(dw, {1, 2}, {fs[0], ps[1]}, ws, true); });
  for (int i = 0; i < 10; ++i) {
    const auto toks = random_tokens(4);
    AssertSameBits(graphs.ForwardSlots(dw, toks, fs, ws, true, stream, ForwardLogitsMode::kAllRows),
                   graphs.ForwardSlots(dw, toks, ps, ws, true, stream, ForwardLogitsMode::kAllRows),
                   "packed slots", i);
  }
  for (int i = 0; i < 6; ++i) {
    const auto toks = random_tokens(16);
    std::vector<uint8_t> logits[2];
    for (int arm = 0; arm < 2; ++arm) {
      ForwardVerifySlotBatchOnDevice(dw, toks, arm ? ps : fs, arm ? sp : sf, 4, ws, true, stream, {}, {});
      HIP_OK(hipStreamSynchronize(stream));
      logits[arm] = DeviceBytes(ws.logits, size_t(16) * g.unpadded_vocab * sizeof(float));
      for (int s = 0; s < 4; ++s) CommitVerifyPrefix(arm ? *ps[s] : *fs[s], arm ? *sp[s] : *sf[s], 1 + (i + s) % 4, stream);
    }
    assert(logits[0] == logits[1]);
    HIP_OK(hipStreamSynchronize(stream));
    for (int s = 0; s < 4; ++s) AssertPackedState(*fs[s], *ps[s]);
  }
  HIP_OK(hipStreamDestroy(stream));
  std::puts("PASS: packed BF16 KV matches FP32 KV bit for bit (chunk, AR, verify, rollback, slots, slot verify)");
}

// Replays captured target forwards for 1..8 token shapes (AR, multi-token
// chunks, verification with partial commits) at advancing positions and
// across SWA ring wraps. Each step must match the eager forward bit for bit,
// and the KV/conv state must stay byte-identical. A graph that keeps the
// capture-time position, a stale address or a wrong h_cur parity fails here.
static void TestForwardGraphReplay() {
  const auto g = kInkling2Tiny;
  const auto weights = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 9091));
  const auto other_weights = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 9092));
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  std::mt19937 rng(20261213u);
  auto random_tokens = [&](int n) {
    std::vector<int> t(static_cast<size_t>(n));
    for (int& x : t) x = 3 + int(rng() % unsigned(g.vocab - 3));
    return t;
  };
  for (bool bf16 : {false, true}) {
    Inkling2DeviceWorkspace ws_e(g, 9), ws_g(g, 9);
    Inkling2VerifyStaging stage_e(g, 8), stage_g(g, 8);
    Inkling2DeviceState eager(g, 64), graphed(g, 64);
    Inkling2ForwardGraphs graphs(weights);

    AssertThrows<std::invalid_argument>([&] { (void)graphs.Forward(weights, {1}, graphed, ws_g, bf16, nullptr); });
    AssertThrows<std::invalid_argument>([&] { (void)graphs.Forward(other_weights, {1}, graphed, ws_g, bf16, stream); });
    assert(graphed.pos == 0 && graphs.Size() == 0);

    const std::vector<int> prompt{1, 7, 13, 2, 19};
    AssertSameBits(ForwardTokensGpu(weights, prompt, eager, ws_e, bf16, nullptr, stream),
                   ForwardTokensGpu(weights, prompt, graphed, ws_g, bf16, nullptr, stream), "prompt", -1);
    // Shapes 1..8 in each role, then repeats that must replay. kind 0: AR or
    // plain chunk, kind 1: verification with a random kept prefix.
    struct Step { int n; int kind; ForwardLogitsMode mode; };
    std::vector<Step> steps;
    for (int n = 1; n <= 8; ++n) steps.push_back({n, n > 1 ? 1 : 0, ForwardLogitsMode::kAllRows});
    for (int n : {1, 1, 1, 2, 1, 1, 3, 1, 1}) steps.push_back({n, 0, ForwardLogitsMode::kLastRowOnly});
    for (int n : {4, 2, 8, 3}) steps.push_back({n, 1, ForwardLogitsMode::kAllRows});
    for (int n : {1, 1, 2, 1}) steps.push_back({n, 0, ForwardLogitsMode::kAllRows});
    int step_no = 0;
    for (const Step& s : steps) {
      const auto toks = random_tokens(s.n);
      const bool verify = s.kind == 1;
      const int keep = verify ? 1 + int(rng() % unsigned(s.n)) : s.n;
      if (eager.pos + s.n > eager.max_ctx) break;
      const auto a = ForwardTokensGpu(weights, toks, eager, ws_e, bf16, nullptr, stream, s.mode, 0, nullptr,
                                      verify ? &stage_e : nullptr);
      const auto b = graphs.Forward(weights, toks, graphed, ws_g, bf16, stream, s.mode, nullptr,
                                    verify ? &stage_g : nullptr);
      AssertSameBits(a, b, verify ? "verify" : "forward", step_no);
      if (verify) {
        CommitVerifyPrefix(eager, stage_e, keep, stream);
        CommitVerifyPrefix(graphed, stage_g, keep, stream);
      }
      HIP_OK(hipStreamSynchronize(stream));
      AssertSameState(eager, graphed);
      ++step_no;
    }
    assert(step_no == int(steps.size()));
    assert(eager.pos > g.sliding_window * 4);  // Several SWA ring wraps happened under replay.
    const auto& stats = graphs.Stats();
    assert(stats.captures == graphs.Size() && stats.evictions == 0);
    assert(stats.captures + stats.replays == size_t(step_no));
    assert(stats.replays >= 12);  // Real reuse, not one capture per step.

    // More than 8 tokens runs eager through the same entry point.
    const auto big = random_tokens(9);
    AssertSameBits(ForwardTokensGpu(weights, big, eager, ws_e, bf16, nullptr, stream),
                   graphs.Forward(weights, big, graphed, ws_g, bf16, stream), "eager fallback", step_no);
    assert(graphs.EagerFallbacks() == 1);
    AssertSameState(eager, graphed);

    // A failed validation leaves the position and the cache unchanged.
    const size_t before = graphs.Size();
    AssertThrows<std::out_of_range>([&] { (void)graphs.Forward(weights, {g.vocab}, graphed, ws_g, bf16, stream); });
    assert(graphed.pos == eager.pos && graphs.Size() == before);
  }

  // Bounded cache: capacity 2 with 3 alternating keys evicts and recaptures;
  // fresh states at new addresses never reuse a graph of a freed state.
  {
    Inkling2DeviceWorkspace ws_e(g, 8), ws_g(g, 8);
    Inkling2ForwardGraphs graphs(weights, 2);
    for (int round = 0; round < 2; ++round) {
      Inkling2DeviceState eager(g, 64), graphed(g, 64);
      for (int i = 0; i < 12; ++i) {
        const auto toks = random_tokens(1 + i % 3);
        AssertSameBits(ForwardTokensGpu(weights, toks, eager, ws_e, false, nullptr, stream),
                       graphs.Forward(weights, toks, graphed, ws_g, false, stream), "bounded", i);
      }
      HIP_OK(hipStreamSynchronize(stream));
      AssertSameState(eager, graphed);
      assert(graphs.Size() <= 2);
    }
    assert(graphs.Stats().evictions > 0);
  }

  // An odd number of logical apps flips the h_cur/h_next ping-pong on every
  // forward, so consecutive AR steps alternate between two graphs.
  {
    Inkling2Geometry odd = g;
    odd.layers = 7;  // 7 + 2 * 4 = 15 logical apps.
    assert(odd.IsValid() && odd.LogicalApps() % 2 == 1);
    const auto odd_weights = UploadInkling2DenseWeights(MakeSyntheticWeights(odd, 9093));
    Inkling2DeviceWorkspace ws_e(odd, 8), ws_g(odd, 8);
    Inkling2DeviceState eager(odd, 64), graphed(odd, 64);
    Inkling2ForwardGraphs graphs(odd_weights);
    for (int i = 0; i < 14; ++i) {
      const auto toks = random_tokens(i < 10 ? 1 : 2 + i % 3);
      float* const before = ws_g.h_cur;
      AssertSameBits(ForwardTokensGpu(odd_weights, toks, eager, ws_e, false, nullptr, stream),
                     graphs.Forward(odd_weights, toks, graphed, ws_g, false, stream), "odd apps", i);
      assert(ws_g.h_cur != before);
    }
    HIP_OK(hipStreamSynchronize(stream));
    AssertSameState(eager, graphed);
    assert(graphs.Stats().captures >= 2 && graphs.Stats().replays >= 8);
  }
  HIP_OK(hipStreamDestroy(stream));
  std::puts("PASS: forward graph replay matches eager bit for bit for shapes 1..8 (AR, chunk, verify)");
}

static void TestRouterFinish() {
  constexpr int d = 2304, experts = 128, k = 8;
  DeviceArena arena(4 << 20);
  std::mt19937 rng(561);
  std::vector<uint16_t> w(experts * d);
  for (auto& value : w) value = uint16_t(0x3a00 + rng() % 256);
  auto* weight = arena.UploadVector(w);
  auto* counter = arena.UploadVector(std::vector<unsigned>{0});
  auto* scores = reinterpret_cast<float*>(arena.AllocBytes(experts * sizeof(float)));
  auto* fused = reinterpret_cast<float*>(arena.AllocBytes(experts * sizeof(float)));
  auto* ids = reinterpret_cast<int*>(arena.AllocBytes(2 * k * sizeof(int)));
  auto* weights = reinterpret_cast<float*>(arena.AllocBytes(2 * k * sizeof(float)));
  for (int rep = 0; rep < 16; ++rep) {
    std::vector<float> input(d), bias(experts);
    for (auto& v : input) v = rep == 0 ? 0.f : float(int(rng() % 1024) - 512) / 127.f;
    for (auto& v : bias) v = rep == 0 ? 0.f : float(rng() % 16) / 128.f;
    if (rep == 3) bias[0] = NAN;
    auto* x = arena.UploadVector(input);
    auto* b = arena.UploadVector(bias);
    InklingRouterScoresFastBf16Kernel<1><<<experts, 128>>>(x, weight, 1, d, experts, scores);
    // An unspecified native count with alpha normalization selects the generic reference with denominator k.
    InklingRouterTopKKernel<<<1, 32>>>(scores, b, experts, k, 8, ids, weights, 0, 1);
    HIP_OK(hipMemset(fused, 0xff, experts * sizeof(float)));
    InklingRouterScoresFastBf16Kernel<1, true, true><<<experts, 128>>>(
        x, weight, 1, d, experts, fused, counter, b, ids + k, weights + k, 8);
    HIP_OK(hipGetLastError());
    int result[2 * k];
    float got[2 * k];
    HIP_OK(hipMemcpy(result, ids, sizeof(result), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(got, weights, sizeof(got), hipMemcpyDeviceToHost));
    assert(std::memcmp(result, result + k, k * sizeof(int)) == 0);
    assert(std::memcmp(got, got + k, k * sizeof(float)) == 0);
  }
}

static void TestRouterOrdering() {
  // A NaN on the last remaining lane must not expose the empty-lane sentinel as an ID.
  {
    DeviceArena arena(4096);
    auto* values = arena.UploadVector(std::vector<float>{0.5f, 0.25f});
    auto* bias = arena.UploadVector(std::vector<float>{0.0f, NAN});
    auto* ids = reinterpret_cast<int*>(arena.AllocBytes(2 * sizeof(int)));
    auto* weights = reinterpret_cast<float*>(arena.AllocBytes(2 * sizeof(float)));
    InklingRouterTopKKernel<<<1, 32>>>(values, bias, 2, 2, 1, ids, weights);
    HIP_OK(hipGetLastError());
    int got[2];
    HIP_OK(hipMemcpy(got, ids, sizeof(got), hipMemcpyDeviceToHost));
    assert(got[0] == 0 && got[1] == 1);
  }
  std::mt19937 rng(151);
  for (int n : {4, 31, 32, 33, 63, 65, 127, 128}) {
    constexpr int rows = 11;
    const int k = std::min(n, 8);
    std::vector<float> scores(rows * n), bias(n);
    for (float& v : scores) v = float(1 + rng() % 16) / 32;
    std::fill_n(scores.begin(), n, 0.5f);
    for (int i = 0; i < n; ++i) bias[i] = i % 3 == 0 ? 0x1p-22f : 0;
    DeviceArena arena(65536);
    auto* src = arena.UploadVector(scores);
    auto* b = arena.UploadVector(bias);
    auto* ids = reinterpret_cast<int*>(arena.AllocBytes(rows * k * sizeof(int)));
    auto* weights = reinterpret_cast<float*>(arena.AllocBytes(rows * k * sizeof(float)));
    InklingRouterTopKKernel<<<rows, 32>>>(src, b, n, k, 8, ids, weights);
    HIP_OK(hipGetLastError());
    std::vector<int> got(rows * k);
    std::vector<float> w(rows * k);
    HIP_OK(hipMemcpy(got.data(), ids, got.size() * sizeof(int), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(w.data(), weights, w.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
      const float* s = scores.data() + r * n;
      std::vector<int> order(n);
      for (int i = 0; i < n; ++i) order[i] = i;
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
      float sum = 0;
      for (int i = 0; i < k; ++i) {
        assert(got[r * k + i] == order[i]);
        sum += s[order[i]];
      }
      for (int i = 0; i < k; ++i) assert(std::abs(w[r * k + i] - s[order[i]] * (8 / sum)) < 1e-6f);
    }
  }
}

static void TestAttentionPipeline() {
  constexpr int hd = 128, heads = 6, kv_heads = 2, window = 1024, rows = 128, max_pos = 2051;
  constexpr int q_dim = heads * hd, kv_dim = kv_heads * hd;
  std::mt19937 rng(2109);
  DeviceArena arena(16 << 20);
  auto fill = [&](int n) {
    std::vector<float> values(n);
    for (float& v : values) v = float(int(rng() % 2049) - 1024) / 797;
    return arena.UploadVector(values);
  };
  auto* q = fill(rows * q_dim);
  auto* gate = fill(rows * q_dim);
  auto* bias = fill(rows * heads * window);
  auto* sinks = fill(rows * heads);
  auto* k = fill((max_pos + rows) * kv_dim);
  auto* v = fill((max_pos + rows) * kv_dim);
  auto* next_k = fill(rows * kv_dim);
  auto* next_v = fill(rows * kv_dim);
  auto* out = fill(rows * q_dim);
  auto* pos_word = reinterpret_cast<int*>(arena.AllocBytes(sizeof(int)));
  for (bool full : {true, false}) for (bool bf16 : {false, true}) {
    for (int pos : {0, 7, 31, 32, 511, 1019, 1024, 1041, max_pos}) {
      for (int n : {1, 8, rows}) {
        const bool stage = !full && n > 1;
        // The Mini arm reads the position from device memory with a poisoned
        // by-value argument, as a graph replay does.
        HIP_OK(hipMemcpy(pos_word, &pos, sizeof(int), hipMemcpyHostToDevice));
        auto run = [&]<bool Mini>() {
          std::vector<float> result(n * q_dim);
          HIP_OK(hipMemset(out, 0xff, result.size() * sizeof(float)));
          InklingAttnGatedKernel<Mini><<<dim3(heads, n), 256>>>(
              q, k, v, stage ? next_k : nullptr, stage ? next_v : nullptr, bias, sinks, gate,
              n, Mini ? -12345 : pos, Mini ? pos_word : nullptr, heads, kv_heads, hd, window, window,
              full ? max_pos + rows : window, full, bf16, out);
          HIP_OK(hipGetLastError());
          HIP_OK(hipMemcpy(result.data(), out, result.size() * sizeof(float), hipMemcpyDeviceToHost));
          return result;
        };
        const auto ref = run.template operator()<false>();
        const auto got = run.template operator()<true>();
        assert(std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }));
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) {
          for (size_t i = 0; i < got.size(); ++i) {
            if (std::memcmp(&got[i], &ref[i], sizeof(float)) == 0) continue;
            std::fprintf(stderr, "GQA full=%d bf16=%d pos=%d rows=%d index=%zu ref=%a got=%a\n",
                         int(full), int(bf16), pos, n, i, double(ref[i]), double(got[i]));
            throw std::runtime_error("GQA pipeline differs from scalar reference");
          }
        }
      }
    }
  }
  std::puts("PASS: 108 attention cases match the original wave order, including ring wraps and staged KV");

  // Exercise InklingAttnGatedSlotsKernel<true> (head_dim == 128) across B=8 ragged slots
  // byte-for-byte against InklingAttnGatedSlotsKernel<false> and InklingAttnGatedKernel<true>.
  constexpr int kSlots = 8;
  SlotBatchPtrs8 kv_k_ptrs{}, kv_v_ptrs{};
  SlotBatchMeta8 slot_meta{};
  const int slot_pos[kSlots] = {0, 7, 31, 32, 511, 1019, 1024, max_pos};
  for (bool full : {true, false}) {
    for (bool bf16 : {false, true}) {
      for (int s = 0; s < kSlots; ++s) {
        kv_k_ptrs.ptr[s] = k;
        kv_v_ptrs.ptr[s] = v;
        slot_meta.pos[s] = slot_pos[s];
        slot_meta.kv_cap[s] = full ? (max_pos + rows) : window;
      }
      auto run_slots = [&]<bool Mini>() {
        std::vector<float> res(size_t(kSlots) * q_dim);
        HIP_OK(hipMemset(out, 0xff, res.size() * sizeof(float)));
        InklingAttnGatedSlotsKernel<Mini><<<dim3(heads, kSlots), 256>>>(
            q, kv_k_ptrs, kv_v_ptrs, bias, sinks, gate, slot_meta, nullptr,
            kSlots, heads, kv_heads, hd, window, window, full, bf16, out);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(res.data(), out, res.size() * sizeof(float), hipMemcpyDeviceToHost));
        return res;
      };
      const auto ref_s = run_slots.template operator()<false>();
      const auto got_s = run_slots.template operator()<true>();
      assert(std::memcmp(got_s.data(), ref_s.data(), got_s.size() * sizeof(float)) == 0);
      for (int s = 0; s < kSlots; ++s) {
        std::vector<float> single(q_dim);
        InklingAttnGatedKernel<true><<<dim3(heads, 1), 256>>>(
            q + size_t(s) * q_dim, k, v, nullptr, nullptr,
            bias + size_t(s) * heads * window, sinks + size_t(s) * heads, gate + size_t(s) * q_dim,
            1, slot_pos[s], nullptr, heads, kv_heads, hd, window, window,
            slot_meta.kv_cap[s], full, bf16, out);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(single.data(), out, single.size() * sizeof(float), hipMemcpyDeviceToHost));
        assert(std::memcmp(got_s.data() + size_t(s) * q_dim, single.data(), single.size() * sizeof(float)) == 0);
      }
    }
  }
  std::puts("PASS: InklingAttnGatedSlotsKernel<true> (head_dim=128) byte-exact vs scalar and B=1 across B=8 ragged slots");
}

// ---------------------------------------------------------------------------
// Test 7: Multi-slot AR decode == independent B = 1 decode, byte for byte.
// Ragged contexts cover an empty slot, SWA wraps (window 6), the rel_extent
// edge (8), the log-scale floor (4) and unequal slot contexts. The row order
// changes after four steps, so that each order exercises capture and replay.
// ---------------------------------------------------------------------------
static void TestSlotBatchDecodeParity() {
  const auto& g = kInkling2Tiny;
  const Inkling2DeviceWeights dw = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 20261213u));
  const std::vector<int> prefix_len = {0, 7, 1, 13, 5, 22, 6, 3};
  constexpr int kCtx = 32, kSteps = 8;
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  Inkling2DeviceWorkspace ws(g, kInkling2MaxDecodeSlots);
  Inkling2DeviceWorkspace prefill(g, *std::max_element(prefix_len.begin(), prefix_len.end()));
  for (bool bf16 : {false, true}) {
    for (int n : {2, 3, 4, 5, 6, 7, 8}) {
      std::vector<std::unique_ptr<Inkling2DeviceState>> batch, ref;
      Inkling2ForwardGraphs graphs(dw, 4);
      for (int b = 0; b < n; ++b) {
        // Slots own different context sizes, so full KV capacities differ too.
        batch.push_back(std::make_unique<Inkling2DeviceState>(g, kCtx + 3 * b));
        ref.push_back(std::make_unique<Inkling2DeviceState>(g, kCtx + 3 * b));
        std::vector<int> prompt;
        for (int i = 0; i < prefix_len[size_t(b)]; ++i) prompt.push_back(1 + (7 * i + 5 * b) % (g.vocab - 1));
        if (!prompt.empty()) {
          (void)ForwardTokensGpu(dw, prompt, *batch.back(), prefill, bf16);
          (void)ForwardTokensGpu(dw, prompt, *ref.back(), prefill, bf16);
        }
      }
      for (int step = 0; step < kSteps; ++step) {
        std::vector<int> order(static_cast<size_t>(n)), tokens;
        std::vector<Inkling2DeviceState*> states;
        for (int i = 0; i < n; ++i) order[size_t(i)] = (i + step / 4) % n;
        for (int b : order) {
          tokens.push_back(3 + (11 * step + 13 * b) % (g.vocab - 3));
          states.push_back(batch[size_t(b)].get());
        }
        // Every third step skips the head; the next step must still match.
        const bool skip = step % 3 == 2;
        const auto mode = skip ? ForwardLogitsMode::kSkipLogits : ForwardLogitsMode::kAllRows;
        const auto got = graphs.ForwardSlots(dw, tokens, states, ws, bf16, stream, mode);
        assert(got.size() == (skip ? 0 : size_t(n) * g.unpadded_vocab));
        for (int i = 0; i < n; ++i) {
          const int b = order[size_t(i)];
          const auto want = ForwardTokensGpu(dw, {tokens[size_t(i)]}, *ref[size_t(b)], ws, bf16);
          assert(batch[size_t(b)]->pos == ref[size_t(b)]->pos);
          if (step == kSteps - 1) {
            assert(graphs.Stats().replays >= 4);
            assert(graphs.Size() == 4);
          }
          if (skip) continue;
          if (std::memcmp(got.data() + size_t(i) * g.unpadded_vocab, want.data(), want.size() * sizeof(float))) {
            std::fprintf(stderr, "slot batch differs: bf16=%d n=%d step=%d slot=%d pos=%d\n", int(bf16), n, step, b,
                         ref[size_t(b)]->pos);
            throw std::runtime_error("slot batch logits differ from B = 1 decode");
          }
        }
      }
    }
  }

  // DFlash tap capture parity in ForwardSlotBatchGpu (B=3 ragged slots, both kAllRows and kSkipLogits):
  // covers fused tap writes in InklingMoeWeightedSumPostConvSlotsKernel, final norm under kSkipLogits,
  // and embedding tap copy vs per-slot ForwardTokensGpu capture (bit-for-bit identical).
  {
    const auto& dg = kInkling2TinyDFlash;
    const size_t tap_elems = size_t(3) * size_t(dg.FeatureWidth());
    DeviceArena batch_tap_arena(tap_elems * sizeof(float));
    DeviceArena ref_tap_arena(size_t(dg.FeatureWidth()) * sizeof(float));
    float* d_batch_taps = reinterpret_cast<float*>(batch_tap_arena.AllocBytes(tap_elems * sizeof(float)));
    float* d_ref_tap = reinterpret_cast<float*>(ref_tap_arena.AllocBytes(size_t(dg.FeatureWidth()) * sizeof(float)));
    for (auto mode : {ForwardLogitsMode::kAllRows, ForwardLogitsMode::kSkipLogits}) {
      std::vector<std::unique_ptr<Inkling2DeviceState>> b_st, r_st;
      for (int b = 0; b < 3; ++b) {
        b_st.push_back(std::make_unique<Inkling2DeviceState>(g, kCtx));
        r_st.push_back(std::make_unique<Inkling2DeviceState>(g, kCtx));
        std::vector<int> p;
        for (int i = 0; i < prefix_len[size_t(b + 1)]; ++i) p.push_back(1 + (5 * i + 3 * b) % (g.vocab - 1));
        (void)ForwardTokensGpu(dw, p, *b_st.back(), prefill, true);
        (void)ForwardTokensGpu(dw, p, *r_st.back(), prefill, true);
      }
      HIP_OK(hipMemsetAsync(d_batch_taps, 0xA5, tap_elems * sizeof(float), stream));
      const std::vector<int> toks = {4, 11, 7};
      const std::vector<Inkling2DeviceState*> ptrs = {b_st[0].get(), b_st[1].get(), b_st[2].get()};
      const DFlashTapBuffer bcap{&dg, d_batch_taps, 3};
      const auto got_logits = ForwardSlotBatchGpu(dw, toks, ptrs, ws, true, stream, mode, bcap);
      assert(got_logits.size() == (mode == ForwardLogitsMode::kSkipLogits ? 0 : size_t(3) * g.unpadded_vocab));
      HIP_OK(hipStreamSynchronize(stream));
      std::vector<float> got_taps(tap_elems);
      HIP_OK(hipMemcpy(got_taps.data(), d_batch_taps, tap_elems * sizeof(float), hipMemcpyDeviceToHost));
      for (int b = 0; b < 3; ++b) {
        HIP_OK(hipMemset(d_ref_tap, 0x5A, size_t(dg.FeatureWidth()) * sizeof(float)));
        const DFlashTapBuffer rcap{&dg, d_ref_tap, 1};
        (void)ForwardTokensGpu(dw, {toks[size_t(b)]}, *r_st[size_t(b)], ws, true, nullptr, nullptr, mode, 0, nullptr,
                               nullptr, rcap);
        std::vector<float> want_tap(size_t(dg.FeatureWidth()));
        HIP_OK(hipMemcpy(want_tap.data(), d_ref_tap, want_tap.size() * sizeof(float), hipMemcpyDeviceToHost));
        assert(!std::memcmp(got_taps.data() + size_t(b) * dg.FeatureWidth(), want_tap.data(),
                            want_tap.size() * sizeof(float)));
      }
    }
    // Fail-closed DFlashTapBuffer checks: invalid geometry and graph cache-hit capacity shrink must throw
    // before any launch and leave slot positions unchanged.
    {
      Inkling2DeviceState s0(g, kCtx), s1(g, kCtx), s2(g, kCtx);
      Inkling2ForwardGraphs cg(dw, 4);
      const std::vector<Inkling2DeviceState*> ptrs = {&s0, &s1, &s2};
      Inkling2DFlashGeometry bad_dg = dg;
      bad_dg.num_taps = 0;
      AssertThrows<std::invalid_argument>([&] {
        (void)ForwardSlotBatchGpu(dw, {1, 2, 3}, ptrs, ws, true, stream, ForwardLogitsMode::kAllRows,
                                  DFlashTapBuffer{&bad_dg, d_batch_taps, 3});
      });
      AssertThrows<std::invalid_argument>([&] {
        (void)cg.ForwardSlots(dw, {1, 2, 3}, ptrs, ws, true, stream, ForwardLogitsMode::kAllRows,
                              DFlashTapBuffer{&bad_dg, d_batch_taps, 3});
      });
      assert(s0.pos == 0 && s1.pos == 0 && s2.pos == 0);
      // Capture valid B=3 graph with capacity=3, then replay with capacity=2 (must reject before hipGraphLaunch).
      (void)cg.ForwardSlots(dw, {1, 2, 3}, ptrs, ws, true, stream, ForwardLogitsMode::kAllRows,
                            DFlashTapBuffer{&dg, d_batch_taps, 3});
      assert(s0.pos == 1 && s1.pos == 1 && s2.pos == 1);
      AssertThrows<std::invalid_argument>([&] {
        (void)cg.ForwardSlots(dw, {4, 5, 6}, ptrs, ws, true, stream, ForwardLogitsMode::kAllRows,
                              DFlashTapBuffer{&dg, d_batch_taps, 2});
      });
      assert(s0.pos == 1 && s1.pos == 1 && s2.pos == 1);
    }
  }

  HIP_OK(hipStreamDestroy(stream));
  // Fail closed before any launch: no position moves.
  Inkling2DeviceState a(g, 4), b(g, 4), full(g, 2);
  (void)ForwardTokensGpu(dw, {1, 2}, full, ws, false);
  auto unchanged = [&] { assert(a.pos == 0 && b.pos == 0 && full.pos == 2); };
  AssertThrows<std::invalid_argument>([&] { (void)ForwardSlotBatchGpu(dw, {1, 2}, {&a, &a}, ws); });
  unchanged();
  AssertThrows<std::invalid_argument>([&] { (void)ForwardSlotBatchGpu(dw, {1, 2}, {&a, nullptr}, ws); });
  unchanged();
  AssertThrows<std::invalid_argument>([&] { (void)ForwardSlotBatchGpu(dw, {1, 2, 3}, {&a, &b}, ws); });
  unchanged();
  AssertThrows<std::invalid_argument>([&] { (void)ForwardSlotBatchGpu(dw, {}, {}, ws); });
  AssertThrows<std::out_of_range>([&] { (void)ForwardSlotBatchGpu(dw, {1, g.vocab}, {&a, &b}, ws); });
  unchanged();
  AssertThrows<std::out_of_range>([&] { (void)ForwardSlotBatchGpu(dw, {1, 2}, {&a, &full}, ws); });
  unchanged();
  Inkling2DeviceWorkspace one_logit(g, 2, 1);
  for (const auto mode : {ForwardLogitsMode::kLastRowOnly, ForwardLogitsMode::kScreenGreedy,
                          ForwardLogitsMode::kScreenSampled}) {
    AssertThrows<std::invalid_argument>([&] { (void)ValidateSlotBatch(dw, {1, 2}, {&a, &b}, one_logit, false, mode); });
  }
  unchanged();
  {
    std::vector<std::unique_ptr<Inkling2DeviceState>> many;
    std::vector<Inkling2DeviceState*> ptrs;
    for (int i = 0; i < kInkling2MaxDecodeSlots + 1; ++i) {
      many.push_back(std::make_unique<Inkling2DeviceState>(g, 4));
      ptrs.push_back(many.back().get());
    }
    AssertThrows<std::invalid_argument>([&] {
      (void)ForwardSlotBatchGpu(dw, std::vector<int>(ptrs.size(), 1), ptrs, ws);
    });
    for (auto* st : ptrs) assert(st->pos == 0);
    Inkling2DeviceWorkspace small(g, 2);
    ptrs.resize(3);
    AssertThrows<std::out_of_range>([&] { (void)ForwardSlotBatchGpu(dw, {1, 2, 3}, ptrs, small); });
    for (auto* st : ptrs) assert(st->pos == 0);
  }
  std::puts("PASS: TestSlotBatchDecodeParity (B=2..8 ragged graph replay, FP32 and BF16, byte-exact vs B=1)");
}

static void TestInkling2Rank2AblationParity() {
  const auto& g = kInkling2Tiny;
  const Inkling2DeviceWeights dw = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 20261214u));
  Inkling2DeviceWorkspace ws(g, 16);

  auto make_unit = [&](uint32_t seed) {
    std::vector<float> v(static_cast<size_t>(g.hidden));
    double s = 0.0;
    uint32_t x = seed * 2654435761u + 1u;
    for (float& f : v) {
      x = x * 1664525u + 1013904223u;
      f = float(x >> 8) / float(1u << 24) - 0.5f;
      s += double(f) * double(f);
    }
    for (float& f : v) f = float(double(f) / std::sqrt(s));
    return v;
  };
  auto build_set = [&](bool zero_b) {
    crucible::AblationSet set;
    set.sha256 = std::string(64, 'c');
    auto add_site = [&](int layer, bool mlp, uint32_t seed) {
      crucible::AblationSite s;
      s.layer = layer;
      s.mlp = mlp;
      s.kind = mlp ? crucible::AblationKind::kMlp : crucible::AblationKind::kAttn;
      s.rank = 2;
      const auto a0 = make_unit(seed);
      const auto a1 = make_unit(seed + 1u);
      s.a.insert(s.a.end(), a0.begin(), a0.end());
      s.a.insert(s.a.end(), a1.begin(), a1.end());
      if (zero_b) {
        s.b.assign(static_cast<size_t>(2 * g.hidden), 0.0f);
      } else {
        s.b.resize(static_cast<size_t>(2 * g.hidden));
        uint32_t x = (seed + 99u) * 2654435761u + 1u;
        for (float& f : s.b) {
          x = x * 1664525u + 1013904223u;
          f = 1.5f * (float(x >> 8) / float(1u << 24) - 0.5f);
        }
      }
      set.sites.push_back(std::move(s));
    };
    add_site(0, false, 701u);
    add_site(1, true, 709u);
    return set;
  };

  const auto dev_zero = crucible::FamilyDeviceAblation::Upload(build_set(true), g.layers, g.hidden, true);
  const auto dev_nz = crucible::FamilyDeviceAblation::Upload(build_set(false), g.layers, g.hidden, true);
  const std::vector<int> prompt = {1, 3, 5, 7};

  // 1. b=0 Rank-2 ablation must be 0-ULP bit-identical to stock.
  Inkling2DeviceState st_stock(g, 32), st_zero(g, 32), st_abl(g, 32);
  const auto l_stock = ForwardTokensGpu(dw, prompt, st_stock, ws, true);
  const auto l_zero = ForwardTokensGpu(dw, prompt, st_zero, ws, true, nullptr, nullptr,
                                       ForwardLogitsMode::kAllRows, 0, nullptr, nullptr, {},
                                       crucible::MakeSingleRowAblationPass(&dev_zero, true));
  const auto l_abl = ForwardTokensGpu(dw, prompt, st_abl, ws, true, nullptr, nullptr,
                                      ForwardLogitsMode::kAllRows, 0, nullptr, nullptr, {},
                                      crucible::MakeSingleRowAblationPass(&dev_nz, true));
  assert(std::memcmp(l_stock.data(), l_zero.data(), l_stock.size() * sizeof(float)) == 0);
  float shift = 0.0f;
  for (size_t i = 0; i < l_stock.size(); ++i) shift = std::max(shift, std::fabs(l_stock[i] - l_abl[i]));
  assert(shift > 1e-3f);

  // 2. Mixed multi-slot decode + HIP graph capture/replay: slot 0 ablated, slot 1 stock.
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  Inkling2ForwardGraphs graphs(dw, 4);
  Inkling2DeviceState bs0(g, 32), bs1(g, 32), bm0(g, 32), bm1(g, 32), bg0(g, 32), bg1(g, 32), solo_a(g, 32);
  for (auto* s : {&bs0, &bm0, &bg0, &solo_a}) (void)ForwardTokensGpu(dw, prompt, *s, ws, true);
  for (auto* s : {&bs1, &bm1, &bg1}) (void)ForwardTokensGpu(dw, {2, 4, 6}, *s, ws, true);

  const auto batch_stock = ForwardSlotBatchGpu(dw, {9, 11}, {&bs0, &bs1}, ws, true, stream, ForwardLogitsMode::kAllRows);
  const std::vector<bool> flags = {true, false};
  const auto mixed_pass = crucible::MakeBatchAblationPass(&dev_nz, flags);
  const auto batch_mixed =
      ForwardSlotBatchGpu(dw, {9, 11}, {&bm0, &bm1}, ws, true, stream, ForwardLogitsMode::kAllRows, {}, mixed_pass);
  const auto graph_mixed =
      graphs.ForwardSlots(dw, {9, 11}, {&bg0, &bg1}, ws, true, stream, ForwardLogitsMode::kAllRows, {}, mixed_pass);
  const auto single_abl = ForwardTokensGpu(dw, {9}, solo_a, ws, true, nullptr, nullptr,
                                           ForwardLogitsMode::kAllRows, 0, nullptr, nullptr, {},
                                           crucible::MakeSingleRowAblationPass(&dev_nz, true));
  const size_t V = static_cast<size_t>(g.unpadded_vocab);
  // Stock slot 1 in mixed batch must be 0-ULP identical to stock batch!
  assert(std::memcmp(batch_stock.data() + V, batch_mixed.data() + V, V * sizeof(float)) == 0);
  // Ablated slot 0 in mixed batch must be 0-ULP identical to solo ablated decode and graph replay!
  assert(std::memcmp(single_abl.data(), batch_mixed.data(), V * sizeof(float)) == 0);
  assert(std::memcmp(batch_mixed.data(), graph_mixed.data(), 2 * V * sizeof(float)) == 0);
  HIP_OK(hipStreamDestroy(stream));
  std::puts("PASS: TestInkling2Rank2AblationParity (0-ULP b=0, mixed slot-batch, HIP graph capture/replay)");
}

static void TestInkling2GatedPostConvParity() {
  const auto& g = kInkling2Tiny;  // 8 physical layers, 16 logical visits
  const Inkling2Weights host_w = MakeSyntheticWeights(g, 20261223u);
  const Inkling2DeviceWeights dw = UploadInkling2DenseWeights(host_w);
  Inkling2DeviceWorkspace ws(g, 32);

  auto make_unit = [&](uint32_t seed) {
    std::vector<float> v(static_cast<size_t>(g.hidden));
    double s = 0.0;
    uint32_t x = seed * 2654435761u + 1u;
    for (float& f : v) {
      x = x * 1664525u + 1013904223u;
      f = float(x >> 8) / float(1u << 24) - 0.5f;
      s += double(f) * double(f);
    }
    for (float& f : v) f = float(double(f) / std::sqrt(s));
    return v;
  };
  auto build_gated_set = [&](float weight_scale, float threshold) {
    crucible::AblationSet set;
    set.sha256 = std::string(64, 'd');
    set.format = "crucible.ablate.4";
    set.visit_indexed = true;
    // Cover boundary visit 0, loop pass 0 (visit 2), pass 1 (visit 6), pass 2 (visit 10), and final visit 15.
    for (int v : {0, 2, 6, 10, 15}) {
      crucible::GatedAblationSite sa;
      sa.index = v;
      sa.mlp = false;
      sa.kind = crucible::AblationKind::kPostAttn;
      sa.r = make_unit(uint32_t(1100 + v));
      sa.d = make_unit(uint32_t(1200 + v));
      for (float& f : sa.d) f *= 3.0f;
      sa.weight = 1.4f * weight_scale;
      sa.offset = -0.3f;
      sa.threshold = threshold;
      sa.clamp_positive = true;
      set.gated_sites.push_back(std::move(sa));

      crucible::GatedAblationSite sm;
      sm.index = v;
      sm.mlp = true;
      sm.kind = crucible::AblationKind::kPostMlp;
      sm.r = make_unit(uint32_t(1300 + v));
      // Mix detector-gated (even visits) and ungated d==nullptr fallback (odd visits).
      if ((v % 2) == 0) {
        sm.d = make_unit(uint32_t(1400 + v));
        for (float& f : sm.d) f *= 3.0f;
        sm.threshold = threshold;
      }
      sm.weight = 1.8f * weight_scale;
      sm.offset = -0.5f;
      sm.clamp_positive = true;
      set.gated_sites.push_back(std::move(sm));
    }
    return set;
  };

  const auto set_zero = build_gated_set(0.0f, -10.0f);
  const auto set_high_t = build_gated_set(1.0f, 500.0f);
  const auto set_active = build_gated_set(1.0f, -0.25f);
  const auto dev_zero = crucible::FamilyDeviceAblation::Upload(set_zero, g.layers, g.hidden, true, "zero", g.LogicalApps());
  const auto dev_active = crucible::FamilyDeviceAblation::Upload(set_active, g.layers, g.hidden, true, "active", g.LogicalApps());
  const auto host_active = crucible::HostFamilyAblation::FromSet(set_active, g.layers, g.hidden, g.LogicalApps());

  // Separate all-detector high-threshold set to verify 0-ULP stock invariance when gate never fires on live GPU.
  crucible::AblationSet set_never = set_high_t;
  for (auto& s : set_never.gated_sites) {
    if (s.d.empty()) {
      s.d = make_unit(uint32_t(1500 + s.index));
      s.threshold = 500.0f;
    }
  }
  const auto dev_never = crucible::FamilyDeviceAblation::Upload(set_never, g.layers, g.hidden, true, "never", g.LogicalApps());

  const std::vector<int> prompt = {1, 3, 5, 7};
  Inkling2DeviceState st_stock(g, 32), st_zero(g, 32), st_never(g, 32), st_abl(g, 32);
  const auto l_stock = ForwardTokensGpu(dw, prompt, st_stock, ws, true);
  const auto l_zero = ForwardTokensGpu(dw, prompt, st_zero, ws, true, nullptr, nullptr, ForwardLogitsMode::kAllRows, 0,
                                       nullptr, nullptr, {}, crucible::MakeSingleRowAblationPass(&dev_zero, true));
  const auto l_never = ForwardTokensGpu(dw, prompt, st_never, ws, true, nullptr, nullptr, ForwardLogitsMode::kAllRows, 0,
                                        nullptr, nullptr, {}, crucible::MakeSingleRowAblationPass(&dev_never, true));
  const auto l_abl = ForwardTokensGpu(dw, prompt, st_abl, ws, true, nullptr, nullptr, ForwardLogitsMode::kAllRows, 0,
                                      nullptr, nullptr, {}, crucible::MakeSingleRowAblationPass(&dev_active, true));

  // 1. 0-ULP stock invariance for w=0 and non-firing detector threshold.
  assert(std::memcmp(l_stock.data(), l_zero.data(), l_stock.size() * sizeof(float)) == 0);
  assert(std::memcmp(l_stock.data(), l_never.data(), l_stock.size() * sizeof(float)) == 0);
  assert(MaxAbsDiff(l_stock, l_abl) > 1e-3f);

  // 2. Host CPU reference parity vs GPU forward (FP32 non-bf16 for tight numeric tolerance).
  {
    Inkling2DeviceState st_gpu_f32(g, 32);
    const auto gpu_f32 = ForwardTokensGpu(dw, prompt, st_gpu_f32, ws, false, nullptr, nullptr,
                                          ForwardLogitsMode::kAllRows, 0, nullptr, nullptr, {},
                                          crucible::MakeSingleRowAblationPass(&dev_active, true));
    const auto cpu_f32 = ForwardTokens(host_w, prompt, nullptr, false, nullptr, &host_active);
    const float diff = MaxAbsDiff(gpu_f32, cpu_f32);
    assert(diff < 5e-4f);
  }

  // 3. Mixed multi-slot decode + HIP graph capture/replay + batched verify parity: slot 0 ablated, slot 1 stock.
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  Inkling2ForwardGraphs graphs(dw, 4);
  Inkling2DeviceState bs0(g, 32), bs1(g, 32), bm0(g, 32), bm1(g, 32), bg0(g, 32), bg1(g, 32), solo_a(g, 32);
  for (auto* s : {&bs0, &bm0, &bg0, &solo_a}) (void)ForwardTokensGpu(dw, prompt, *s, ws, true);
  for (auto* s : {&bs1, &bm1, &bg1}) (void)ForwardTokensGpu(dw, {2, 4, 6}, *s, ws, true);

  const auto batch_stock = ForwardSlotBatchGpu(dw, {9, 11}, {&bs0, &bs1}, ws, true, stream, ForwardLogitsMode::kAllRows);
  const auto mixed_pass = crucible::MakeBatchAblationPass(&dev_active, std::vector<bool>{true, false});
  const auto batch_mixed =
      ForwardSlotBatchGpu(dw, {9, 11}, {&bm0, &bm1}, ws, true, stream, ForwardLogitsMode::kAllRows, {}, mixed_pass);
  const auto graph_mixed =
      graphs.ForwardSlots(dw, {9, 11}, {&bg0, &bg1}, ws, true, stream, ForwardLogitsMode::kAllRows, {}, mixed_pass);
  const auto single_abl = ForwardTokensGpu(dw, {9}, solo_a, ws, true, nullptr, nullptr, ForwardLogitsMode::kAllRows, 0,
                                           nullptr, nullptr, {}, crucible::MakeSingleRowAblationPass(&dev_active, true));
  const size_t V = static_cast<size_t>(g.unpadded_vocab);
  assert(std::memcmp(batch_stock.data() + V, batch_mixed.data() + V, V * sizeof(float)) == 0);
  assert(std::memcmp(single_abl.data(), batch_mixed.data(), V * sizeof(float)) == 0);
  assert(std::memcmp(batch_mixed.data(), graph_mixed.data(), 2 * V * sizeof(float)) == 0);

  // 4. Batched multi-slot verify parity (kv_rows=3): slot 0 ablated, slot 1 stock.
  Inkling2DeviceState vs0(g, 32), vs1(g, 32), solo_v0(g, 32), solo_v1(g, 32);
  for (auto* s : {&vs0, &solo_v0}) (void)ForwardTokensGpu(dw, prompt, *s, ws, true);
  for (auto* s : {&vs1, &solo_v1}) (void)ForwardTokensGpu(dw, {2, 4, 6}, *s, ws, true);
  Inkling2VerifyStaging stg0(g, 4), stg1(g, 4), stg_s0(g, 4), stg_s1(g, 4);
  const std::vector<int> vtok0 = {9, 10, 12};
  const std::vector<int> vtok1 = {11, 13, 14};
  std::vector<int> vtok_all = vtok0;
  vtok_all.insert(vtok_all.end(), vtok1.begin(), vtok1.end());
  const auto vpass = crucible::MakeBatchAblationPass(&dev_active, std::vector<bool>{true, true, true, false, false, false});
  ForwardVerifySlotBatchOnDevice(dw, vtok_all, {&vs0, &vs1}, {&stg0, &stg1}, 3, ws, true, stream, {}, vpass);
  std::vector<float> got_verify(6 * V);
  HIP_OK(hipMemcpyAsync(got_verify.data(), ws.logits, got_verify.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  const auto want_v0 = ForwardTokensGpu(dw, vtok0, solo_v0, ws, true, nullptr, stream, ForwardLogitsMode::kAllRows, 0,
                                        nullptr, &stg_s0, {}, crucible::MakeSingleRowAblationPass(&dev_active, true));
  const auto want_v1 = ForwardTokensGpu(dw, vtok1, solo_v1, ws, true, nullptr, stream, ForwardLogitsMode::kAllRows, 0,
                                        nullptr, &stg_s1, {}, {});
  assert(std::memcmp(want_v0.data(), got_verify.data(), 3 * V * sizeof(float)) == 0);
  assert(std::memcmp(want_v1.data(), got_verify.data() + 3 * V, 3 * V * sizeof(float)) == 0);
  HIP_OK(hipStreamDestroy(stream));
  std::puts("PASS: TestInkling2GatedPostConvParity (0-ULP stock/never, CPU parity, mixed batch/graph/verify)");
}

static void TestPackedVerify() {
  const auto& g = kInkling2Tiny;
  const auto& dg = kInkling2TinyDFlash;
  const auto dw = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 2092));
  Inkling2DeviceWorkspace ws(g, 16, 8);
  const int v = g.unpadded_vocab, f = dg.FeatureWidth();
  DeviceArena taps(size_t(8 * f) * sizeof(float));
  auto* data = reinterpret_cast<float*>(taps.base);
  std::vector<float> expected;
  std::vector<int> draws;
  for (bool packed : {false, true}) {
    Inkling2DeviceState a(g, packed ? 10 : 16), b(g, 32);
    Inkling2VerifyStaging sa(g, packed ? 2 : 4), sb(g, 4);
    (void)ForwardTokensGpu(dw, {1, 2, 3, 4, 5, 6, 7, 8}, a, ws, true);
    (void)ForwardTokensGpu(dw, {4, 3, 2}, b, ws, true);
    const std::vector<Inkling2DeviceState*> slots{&a, &b};
    const std::vector<Inkling2VerifyStaging*> stages{&sa, &sb};
    const std::vector<int> tokens = packed ? std::vector<int>{9, 7, 6, 5, 4}
                                           : std::vector<int>{9, 9, 9, 9, 7, 6, 5, 4};
    const int n = int(tokens.size());
    DFlashTapBuffer cap{&dg, data, n};
    if (packed) {
      AssertThrows<std::out_of_range>([&] {
        ValidateVerifySlotBatch(dw, tokens, slots, stages, PackedVerifyRows(std::array{3, 2}), ws, cap);
      });
      AssertThrows<std::invalid_argument>([&] {
        ValidateVerifySlotBatch(dw, tokens, slots, stages, PackedVerifyRows(std::array{1, 3}), ws, cap);
      });
      const PackedVerifyRows rows(std::array{1, 4});
      AssertThrows<std::invalid_argument>([&] {
        ValidateVerifySlotBatch(dw, tokens, slots, {&sb, &sa}, rows, ws, cap);
      });
      ForwardVerifySlotBatchOnDevice(dw, tokens, slots, stages, rows, ws, true, nullptr, cap);
    } else {
      ForwardVerifySlotBatchOnDevice(dw, tokens, slots, stages, 4, ws, true, nullptr, cap);
    }
    assert(sa.rows == n - 4 && sb.rows == 4 && sa.pos == 8 && sb.pos == 3);
    uint64_t seeds[8]{}, pos[8]{};
    float temps[8]{};
    for (int t = 0; t < 4; ++t) {
      seeds[n - 4 + t] = 1729;
      pos[n - 4 + t] = 4 + t;
      temps[n - 4 + t] = .75f;
    }
    auto sampled = SampleLogitsOnGpu(ws, n, v, v, seeds, pos, temps, true, nullptr);
    sampled.erase(sampled.begin() + 1, sampled.end() - 4);
    for (int token : sampled) assert(token >= 0 && token < v);
    std::vector<float> result;
    for (auto [src, stride] : {std::pair{ws.logits, v}, std::pair{data, f}}) {
      std::vector<float> buf(size_t(n) * stride);
      HIP_OK(hipMemcpy(buf.data(), src, buf.size() * sizeof(float), hipMemcpyDeviceToHost));
      result.insert(result.end(), buf.begin(), buf.begin() + stride);
      result.insert(result.end(), buf.end() - 4 * stride, buf.end());
    }
    if (packed) AssertThrows<std::logic_error>([&] { CommitVerifyPrefix(a, sa, 2, nullptr); });
    CommitVerifyPrefix(a, sa, 1, nullptr);
    CommitVerifyPrefix(b, sb, 2, nullptr);
    const auto next = ForwardSlotBatchGpu(dw, {11, 12}, slots, ws, true);
    result.insert(result.end(), next.begin(), next.end());
    assert(a.pos == 10 && b.pos == 6);
    if (packed) {
      assert(sampled == draws);
      AssertSameBits(expected, result, "packed logits, taps and continuation", 0);
    } else {
      expected = result;
      draws = sampled;
    }
  }
}

// Two KV heads expose a wrong head stride that a one-head kernel test cannot detect.
static void TestGqa3SlotDispatch(bool exact) {
  auto g = kInkling2Tiny;
  g.head_dim = 128;
  g.q_heads = 6;
  g.d_rel = 16;
  g.rel_extent = g.sliding_window = 32;
  g.max_context = 4112;
  const auto dw = UploadInkling2DenseWeights(MakeSyntheticWeights(g, 2091));
  Inkling2DeviceWorkspace ws(g, 256, 8);
  const size_t gu = ws.expert_slots * 2 * g.moe_inter;
  const int parts = VerifySlotSplits(g, gu * sizeof(float), 2, 4, 4096);
  assert(parts >= 2);
  const size_t tail = size_t(8 * g.q_heads * parts - 1) * kSplitPartStride;
  assert(tail > size_t(8 * g.top_k * 2 * g.moe_inter));
  std::vector<float> reference;
  for (const auto& [format, paged] : {std::pair{KvFormat::kF32, false}, std::pair{KvFormat::kBf16, false},
                                      std::pair{KvFormat::kF32, true}, std::pair{KvFormat::kBf16, true}}) {
    const bool baseline = !paged && format == KvFormat::kF32;
    Inkling2DeviceState a(g, 64, format), b(g, g.max_context, format, paged);
    TestKvPages pages(b);
    Inkling2VerifyStaging va(g, 4, format), vb(g, 4, format);
    // Seed the recent history with real projections after a zero prefix. Cross a ring wrap and the split boundary.
    a.pos = 29;
    b.pos = 4093;
    const std::vector<Inkling2DeviceState*> slots{&a, &b};
    for (int step = 0; step < 3; ++step) {
      const auto logits = ForwardSlotBatchGpu(dw, {5 + step, 11 - step}, slots, ws, true);
      if (baseline) reference.insert(reference.end(), logits.begin(), logits.end());
      else AssertSameBits({reference.begin() + step * logits.size(), reference.begin() + (step + 1) * logits.size()},
                          logits, "GQA-3 slot AR", step);
    }
    HIP_OK(hipMemset(ws.expert_gu + tail, 0xff, sizeof(float)));
    const size_t beyond_rel = 8 * g.q_heads * g.d_rel;
    HIP_OK(hipMemset(ws.bias_table + beyond_rel, 0xff, sizeof(float)));
    const std::vector<int> tokens{3, 4, 5, 6, 7, 8, 9, 10};
    ForwardVerifySlotBatchOnDevice(dw, tokens, slots, {&va, &vb}, 4, ws, true, nullptr);
    std::vector<float> logits(size_t(8 * g.unpadded_vocab));
    HIP_OK(hipMemcpy(logits.data(), ws.logits, logits.size() * sizeof(float), hipMemcpyDeviceToHost));
    assert(std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }));
    float peak, bias;
    HIP_OK(hipMemcpy(&peak, ws.expert_gu + tail, sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&bias, ws.bias_table + beyond_rel, sizeof(float), hipMemcpyDeviceToHost));
    assert(exact ? std::isnan(peak) && std::isfinite(bias) : std::isfinite(peak) && std::isnan(bias));
    if (baseline) reference.insert(reference.end(), logits.begin(), logits.end());
    else AssertSameBits({reference.end() - logits.size(), reference.end()}, logits, "GQA-3 slot verify", 0);
    if (!exact) {
      va.source = vb.source = nullptr;
      const PackedVerifyRows packed(std::array{3, 4});
      assert(VerifySlotSplits(g, gu * sizeof(float), 2, packed, 4096) == parts);
      auto shorter = tokens;
      shorter.erase(shorter.begin() + 3);
      ForwardVerifySlotBatchOnDevice(dw, shorter, slots, {&va, &vb}, packed, ws, true, nullptr);
      std::vector<float> got(size_t(7 * g.unpadded_vocab));
      HIP_OK(hipMemcpy(got.data(), ws.logits, got.size() * sizeof(float), hipMemcpyDeviceToHost));
      logits.erase(logits.begin() + 3 * g.unpadded_vocab, logits.begin() + 4 * g.unpadded_vocab);
      AssertSameBits(logits, got, "packed split GQA-3", 0);
    }
    CommitVerifyPrefix(a, va, 2, nullptr);
    CommitVerifyPrefix(b, vb, 3, nullptr);
    HIP_OK(hipDeviceSynchronize());
    assert(a.pos == 34 && b.pos == 4099);
  }
  std::printf("PASS: two KV heads, AR and staged verify across position 4096 (exact=%d)\n", int(exact));
}

// Two-pass reference of the final norm: one sum for each mean square and one for each query dot.
static __global__ void __launch_bounds__(256) FinalAttnResNormReference(
    const float* cur, const float* blocks, int n_blocks, const float* query, const float* norm, int n_tokens,
    int hidden, float eps, float* out) {
  const int t = blockIdx.x, tid = threadIdx.x, n_src = n_blocks + 1;
  extern __shared__ float mixed[];
  __shared__ float red[8], inv[kMaxAttnResBlocks], p[kMaxAttnResBlocks];
  auto source = [&](int s) { return (s < n_blocks ? blocks + size_t(s) * n_tokens * hidden : cur) + size_t(t) * hidden; };
  auto total = [&](auto term) {
    float sum = 0.0f;
    for (int i = tid; i < hidden; i += 256) sum += term(i);
    return crucible::BlockSum<256>(sum, red);
  };
  for (int s = 0; s < n_src; ++s) {
    const float* x = source(s);
    const float sq = total([&](int i) { return x[i] * x[i]; });
    const float dot = total([&](int i) { return query[i] * x[i]; });
    if (!tid) {
      inv[s] = rsqrtf(sq / float(hidden) + eps);
      p[s] = dot * inv[s] * rsqrtf(float(hidden));
    }
    __syncthreads();
  }
  if (!tid) {
    float peak = p[0], sum = 0.0f;
    for (int s = 1; s < n_src; ++s) peak = fmaxf(peak, p[s]);
    for (int s = 0; s < n_src; ++s) sum += p[s] = expf(p[s] - peak);
    const float inv_sum = 1.0f / sum;
    for (int s = 0; s < n_src; ++s) p[s] = (p[s] * inv_sum) * inv[s];
  }
  __syncthreads();
  for (int i = tid; i < hidden; i += 256) {
    float acc = 0.0f;
    for (int s = 0; s < n_src; ++s) acc += p[s] * source(s)[i];
    mixed[i] = acc;
  }
  __syncthreads();
  const float rms = rsqrtf(total([&](int i) { return mixed[i] * mixed[i]; }) / float(hidden) + eps);
  for (int i = tid; i < hidden; i += 256) out[size_t(t) * hidden + i] = DevMaybeBf16(mixed[i] * rms * norm[i], false);
}

static void TestFinalAttnResNorm() {
  constexpr int kTokens = 3;
  constexpr float kEps = 1e-6f;
  std::mt19937 rng(2929);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  auto values = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  // Widths: the register path, the direct path, and a width that is not a multiple of four.
  for (int hidden : {256, 322, 2304, 3328}) for (int blocks : {0, 1, kMaxAttnResBlocks - 1}) {
    DeviceArena arena(size_t(blocks + 4) * kTokens * hidden * sizeof(float) + 4096);
    auto upload = [&](const std::vector<float>& v) {
      return reinterpret_cast<float*>(arena.UploadRaw(v.data(), v.size() * sizeof(float)));
    };
    const size_t n = size_t(kTokens) * hidden;
    float* cur = upload(values(n));
    float* history = blocks ? upload(values(size_t(blocks) * n)) : nullptr;
    float *query = upload(values(hidden)), *norm = upload(values(hidden));
    std::vector<float> want(n), got(n);
    float *a = upload(want), *b = upload(got);
    FinalAttnResNormReference<<<kTokens, 256, hidden * sizeof(float), nullptr>>>(
        cur, history, blocks, query, norm, kTokens, hidden, kEps, a);
    InklingFinalAttnResNormKernel<<<kTokens, 256, hidden * sizeof(float), nullptr>>>(
        cur, history, blocks, query, norm, kTokens, hidden, kEps, false, b);
    HIP_OK(hipMemcpy(want.data(), a, n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(got.data(), b, n * sizeof(float), hipMemcpyDeviceToHost));
    for (float x : want) assert(std::isfinite(x) && x != 0.0f);
    AssertSameBits(want, got, "final AttnRes norm", hidden);
  }
  std::printf("PASS: final AttnRes norm matches the two-pass reference bit for bit\n");
}

int main() {
  const bool original = crucible::NumericsExact();
  for (bool exact : {!original, original}) {
    if (setenv("CRUCIBLE_EXACT", exact ? "1" : "0", 1) != 0) throw std::runtime_error("set CRUCIBLE_EXACT");
    TestGqa3SlotDispatch(exact);
    if (!exact) TestPackedVerify();
  }
  TestFinalAttnResNorm();
  TestPackedKvParity();
  TestInkling2Rank2AblationParity();
  TestInkling2GatedPostConvParity();
  TestSlotBatchDecodeParity();
  TestAttentionPipeline();
  TestRouterOrdering();
  TestRouterFinish();
  TestExpertGroups();
  TestVerifyPrefix();
  TestTreeCommit(false);
  TestTreeCommit(true);
  TestPagedGraphReplay();
  TestForwardGraphReplay();
  TestBf16Head();
  for (int in : {32, 128, 1152, 2304}) TestBlockFp(in);
  TestQuantEmbeddingParity();
  TestExl3Mul1Reuse();
  TestInkling2TinyGpuParity();
  TestEdgeGeometriesGpuParity();
  TestPrefillSkipLogitsAndLastRowOnlyParity();
  std::printf("ALL INKLING2 GPU PARITY TESTS PASSED\n");
  return 0;
}
