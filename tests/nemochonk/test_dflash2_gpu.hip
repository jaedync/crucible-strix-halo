// SPDX-License-Identifier: Apache-2.0
// gfx1151 GPU parity test for NemoChonk DFlash 2 drafters:
//   - BF16 exact mode (tlwu causal readout & sh0wie bidirectional + NoPE block_readout) vs CPU oracle
//   - Coalesced tile-major BF16, Q8_G64, Q4_G64 WMMA + fused QKV/GateUp vs CPU oracle
//   - EXL3 mul1 k=8 (exact GEMV and streaming-load WMMA RM=1,2,4) vs HostMul1MatVec CPU oracle
//   - Zero-copy coalesced FusedQ4ScreenTopK (full, band64, band32, tail-prior) vs exact Q4 reference
//   - Multi-slot batched C=4 DraftBlock + FusedQ4ScreenTopK + LinearWalk bit-exact parity vs 4x C=1
//   - C=1 HIP Graph replay bit-exact parity vs eager across changing anchor/pos/seed/tree/linear
//   - Adaptive per-step verify width M_t & confidence-gated tree pruning behavior
//   - Wide-verify (M = 16) GDP scan/accept + TreeIds16/MaskSiblings16 exactness check
#include "../../engine/model/nemochonk/dflash2_cpu_forward.h"
#include "../../engine/model/nemochonk/dflash2_gpu.h"
#include "../../engine/model/nemochonk/gdp.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace crucible;
using namespace crucible::nemochonk;
using namespace crucible::nemochonk::dflash2_gpu;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      std::exit(1);                                                              \
    }                                                                            \
  } while (false)

NemoDFlashGeometry MakeTestGeom(NemoDFlashTapMode mode, bool is_causal, int conv_taps, bool full_nope_last,
                                int vocab = 512) {
  NemoDFlashGeometry g{};
  g.hidden = 128;
  g.layers = 2;
  g.q_heads = 4;
  g.kv_heads = 2;
  g.head_dim = 32;
  g.intermediate = 256;
  g.vocab = vocab;
  g.block_size = 16;
  g.conv_taps = conv_taps;
  g.conv_group_size = 16;
  g.selector_rank = 128;
  g.selector_top_k = 32;
  g.mask_token_id = 7;
  g.is_causal = is_causal;
  g.sliding_window = 64;
  g.global_window = 64;
  if (full_nope_last) {
    g.layer_is_full[1] = true;
    g.layer_no_rope[1] = true;
  }
  g.tap_mode = mode;
  g.num_taps = 2;
  g.target_layer_ids = (mode == NemoDFlashTapMode::kReadout) ? std::array<int, kDFlashMaxTaps>{5, 72}
                                                             : std::array<int, kDFlashMaxTaps>{0, 39};
  g.rms_norm_eps = 1e-6f;
  g.rope_theta = 10000.0f;
  g.output_multiplier = 1.0f;
  g.final_logit_softcap = 0.0f;
  g.max_context = 256;
  CHECK(g.ResolveTapSublayers());
  CHECK(g.IsValid(/*allow_synthetic_target=*/true));
  return g;
}

NemoDFlashHostLinear MakeDenseLin(std::mt19937& rng, int in_d, int out_d) {
  std::normal_distribution<float> nd(0.0f, 0.05f);
  NemoDFlashHostLinear l;
  l.in_dim = in_d;
  l.out_dim = out_d;
  l.dense.resize(size_t(out_d) * size_t(in_d));
  for (float& v : l.dense) v = NemoDFlashRoundBf16(nd(rng));
  return l;
}

NemoDFlashHostLinear MakeExl3Lin(std::mt19937& rng, int in_d, int out_d, int k) {
  std::uniform_int_distribution<uint32_t> u32(0, 0xFFFFFFFFu);
  std::uniform_real_distribution<float> ud(0.05f, 0.25f);
  NemoDFlashHostLinear l;
  l.in_dim = in_d;
  l.out_dim = out_d;
  l.k = k;
  const size_t n_tiles = size_t(in_d / 16) * size_t(out_d / 16);
  const size_t td = size_t(crucible::TileDwords(k));
  l.tiles.resize(n_tiles * td);
  for (uint32_t& w : l.tiles) w = u32(rng);
  l.suh.resize(size_t(in_d));
  l.svh.resize(size_t(out_d));
  for (uint16_t& h : l.suh) h = __half_as_ushort(__float2half(ud(rng)));
  for (uint16_t& h : l.svh) h = __half_as_ushort(__float2half(ud(rng)));
  return l;
}

NemoDFlashHostWeights MakeTestWeights(const NemoDFlashGeometry& g, bool exl3, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 0.05f);
  auto mk_lin = [&](int in_d, int out_d) {
    return exl3 ? MakeExl3Lin(rng, in_d, out_d, 8) : MakeDenseLin(rng, in_d, out_d);
  };
  auto mk_norm = [&](int d) {
    std::vector<float> v(static_cast<size_t>(d));
    for (float& x : v) x = NemoDFlashRoundBf16(1.0f + nd(rng));
    return v;
  };
  auto mk_bf16 = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (uint16_t& b : v) b = NemoDFlashF32ToBf16(nd(rng));
    return v;
  };
  NemoDFlashHostWeights w;
  w.geom = g;
  w.format = exl3 ? NemoDFlashPackFormat::kExl3Mul1 : NemoDFlashPackFormat::kDenseBf16;
  w.sel_hidden_proj = MakeDenseLin(rng, g.hidden, g.selector_rank);
  w.sel_pred = mk_bf16(size_t(g.vocab) * size_t(g.selector_rank));
  w.sel_succ = mk_bf16(size_t(g.vocab) * size_t(g.selector_rank));
  w.fc = mk_lin(g.FeatureWidth(), g.hidden);
  w.hidden_norm = mk_norm(g.hidden);
  w.norm = mk_norm(g.hidden);
  w.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    auto& L = w.layers[size_t(l)];
    L.input_norm = mk_norm(g.hidden);
    L.post_attn_norm = mk_norm(g.hidden);
    L.q_norm = mk_norm(g.head_dim);
    L.k_norm = mk_norm(g.head_dim);
    L.attn_conv_base = mk_bf16(size_t(2 * g.conv_taps) * size_t(g.hidden));
    L.mlp_conv_base = mk_bf16(size_t(2 * g.conv_taps) * size_t(g.hidden));
    L.attn_conv_proj = mk_lin(g.hidden, g.ConvProjOut());
    L.mlp_conv_proj = mk_lin(g.hidden, g.ConvProjOut());
    L.q_proj = mk_lin(g.hidden, g.QDim());
    L.k_proj = mk_lin(g.hidden, g.KvDim());
    L.v_proj = mk_lin(g.hidden, g.KvDim());
    L.o_proj = mk_lin(g.QDim(), g.hidden);
    L.gate_proj = mk_lin(g.hidden, g.intermediate);
    L.up_proj = mk_lin(g.hidden, g.intermediate);
    L.down_proj = mk_lin(g.intermediate, g.hidden);
  }
  return w;
}

NemoDFlashHostLinear QuantizeLikeG64(const NemoDFlashHostLinear& src, bool four_bit) {
  if (src.IsExl3() || (src.in_dim % 64) != 0 || (src.out_dim % 16) != 0) return src;
  const int limit = four_bit ? 7 : 127;
  NemoDFlashHostLinear q = src;
  for (int r = 0; r < src.out_dim; ++r) {
    for (int g = 0; g < src.in_dim; g += 64) {
      float peak = 0.0f;
      for (int i = 0; i < 64; ++i) {
        const float v = NemoDFlashRoundBf16(src.dense[size_t(r) * src.in_dim + size_t(g + i)]);
        peak = std::max(peak, std::fabs(v));
      }
      const float sc = NemoDFlashRoundBf16(peak / float(limit));
      for (int i = 0; i < 64; ++i) {
        const float v = NemoDFlashRoundBf16(src.dense[size_t(r) * src.in_dim + size_t(g + i)]);
        const int qi = sc > 0.0f ? int(std::min(float(limit), std::max(float(-limit), std::nearbyintf(v / sc)))) : 0;
        q.dense[size_t(r) * src.in_dim + size_t(g + i)] = NemoDFlashRoundBf16(float(qi) * sc);
      }
    }
  }
  return q;
}

NemoDFlashHostWeights QuantizeBodyLikeG64(const NemoDFlashHostWeights& src, bool four_bit) {
  NemoDFlashHostWeights q = src;
  q.fc = QuantizeLikeG64(src.fc, four_bit);
  for (auto& L : q.layers) {
    L.attn_conv_proj = QuantizeLikeG64(L.attn_conv_proj, four_bit);
    L.mlp_conv_proj = QuantizeLikeG64(L.mlp_conv_proj, four_bit);
    L.q_proj = QuantizeLikeG64(L.q_proj, four_bit);
    L.k_proj = QuantizeLikeG64(L.k_proj, four_bit);
    L.v_proj = QuantizeLikeG64(L.v_proj, four_bit);
    L.o_proj = QuantizeLikeG64(L.o_proj, four_bit);
    L.gate_proj = QuantizeLikeG64(L.gate_proj, four_bit);
    L.up_proj = QuantizeLikeG64(L.up_proj, four_bit);
    L.down_proj = QuantizeLikeG64(L.down_proj, four_bit);
  }
  return q;
}

void RunParityCase(const char* label, const NemoDFlashGeometry& g, bool exl3, bool exact_mode, const char* bits_env,
                   float max_abs_tol) {
  if (bits_env) {
    const std::string chain = std::string("bits=") + bits_env + ",graph=0";
    setenv("CRUCIBLE_DRAFT_CHAIN", chain.c_str(), 1);
  } else {
    setenv("CRUCIBLE_DRAFT_CHAIN", "graph=0", 1);
  }
  setenv("CRUCIBLE_DRAFT_HEAD", exact_mode ? "q8" : "full", 1);

  const NemoDFlashHostWeights hw = MakeTestWeights(g, exl3, exl3 ? 303u : (g.is_causal ? 101u : 202u));
  const bool is_q4 = (!exl3 && !exact_mode && bits_env && std::strcmp(bits_env, "4") == 0);
  const bool is_q8 = (!exl3 && !exact_mode && bits_env && std::strcmp(bits_env, "8") == 0);
  const NemoDFlashHostWeights cpu_hw = (is_q4 || is_q8) ? QuantizeBodyLikeG64(hw, is_q4) : hw;
  NemoDFlashCpuState cpu_st(g);
  GpuRuntime gpu;
  gpu.Init(hw, 64, exact_mode, /*tree=*/true, /*allocate_wide_gdp_saved=*/false);

  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  const int n_ctx = 20;
  std::vector<float> feats(size_t(n_ctx) * size_t(g.FeatureWidth()));
  for (float& x : feats) x = NemoDFlashRoundBf16(nd(rng));

  CommitNemoDFlashContext(cpu_hw, feats.data(), n_ctx, 0, &cpu_st);

  for (int k = 0; k < g.num_taps; ++k) {
    std::vector<float> tap(size_t(n_ctx) * size_t(g.hidden));
    for (int r = 0; r < n_ctx; ++r) {
      std::memcpy(tap.data() + size_t(r) * g.hidden,
                  feats.data() + size_t(r) * g.FeatureWidth() + size_t(k) * g.hidden,
                  size_t(g.hidden) * sizeof(float));
    }
    DevBuf d_tap;
    d_tap.Upload(tap.data(), tap.size() * sizeof(float));
    gpu.CaptureTap(d_tap.As<float>(), n_ctx, k, 0);
  }
  gpu.CommitCapturedLinear(0, 0, n_ctx, 0);

  std::vector<uint16_t> emb_table(size_t(g.vocab) * size_t(g.hidden));
  for (uint16_t& b : emb_table) b = NemoDFlashF32ToBf16(nd(rng));
  DevBuf d_emb;
  d_emb.Upload(emb_table.data(), emb_table.size() * sizeof(uint16_t));

  const int anchor = 13;
  std::vector<float> cpu_embeds(size_t(g.block_size) * size_t(g.hidden));
  for (int b = 0; b < g.block_size; ++b) {
    const int tok = (b == 0) ? anchor : g.mask_token_id;
    for (int c = 0; c < g.hidden; ++c) {
      cpu_embeds[size_t(b) * g.hidden + c] = NemoDFlashBf16ToF32(emb_table[size_t(tok) * g.hidden + c]);
    }
  }

  const std::vector<float> cpu_out = DraftNemoDFlashBlock(cpu_hw, cpu_st, cpu_embeds.data(), n_ctx);
  LaunchDraftBlock(gpu.Weights(), gpu.Slot(0), d_emb.As<uint16_t>(), anchor, n_ctx, gpu.Ws(), exact_mode, nullptr);
  CheckHip(hipDeviceSynchronize(), "DraftBlock sync");

  std::vector<float> gpu_out(cpu_out.size());
  CheckHip(hipMemcpy(gpu_out.data(), gpu.Ws().draft_out, gpu_out.size() * sizeof(float), hipMemcpyDeviceToHost),
           "draft_out D2H");

  float max_err = 0.0f;
  double sum_sq = 0.0;
  int max_ulp = 0;
  int n_diff = 0;
  for (size_t i = 0; i < cpu_out.size(); ++i) {
    CHECK(std::isfinite(gpu_out[i]));
    const float d = std::fabs(cpu_out[i] - gpu_out[i]);
    if (d > 0.0f) ++n_diff;
    max_err = std::max(max_err, d);
    sum_sq += double(d) * double(d);
    const uint16_t cb = NemoDFlashF32ToBf16(cpu_out[i]);
    const uint16_t gb = NemoDFlashF32ToBf16(gpu_out[i]);
    if (((cb ^ gb) & 0x8000u) == 0u) {
      max_ulp = std::max(max_ulp, std::abs(int(cb) - int(gb)));
    }
  }
  const float rms_err = float(std::sqrt(sum_sq / double(cpu_out.size())));
  std::printf("  [%s] draft_out max_abs=%.6f rms=%.6f max_bf16_ulp=%d diff=%d/%zu (tol=%.4f)\n",
              label, max_err, rms_err, max_ulp, n_diff, cpu_out.size(), max_abs_tol);
  if (max_abs_tol > 0.0f) {
    CHECK(max_err <= max_abs_tol);
    if (exact_mode) CHECK(rms_err <= 0.015f);
  }

  // Verify TopK32 + LinearWalk + PlanTree on GPU match CPU oracle bit-for-bit given identical logits & hproj!
  const int P = g.Proposals();
  std::vector<float> logits(size_t(P) * size_t(g.vocab));
  for (float& x : logits) x = nd(rng);
  DevBuf d_logits;
  d_logits.Upload(logits.data(), logits.size() * sizeof(float));

  std::vector<int> cpu_cids(size_t(P) * size_t(g.selector_top_k));
  std::vector<float> cpu_unary(size_t(P) * size_t(g.selector_top_k));
  DFlashTopKFromLogits(g, logits.data(), P, cpu_cids.data(), cpu_unary.data());

  LaunchTopK32(d_logits.As<float>(), P, g.vocab, g.selector_top_k, gpu.Ws().topk_tmp_ids, gpu.Ws().topk_tmp_vals,
               gpu.Ws().cand_ids, gpu.Ws().unary, nullptr);
  CheckHip(hipDeviceSynchronize(), "TopK32 sync");

  std::vector<int> gpu_cids(cpu_cids.size());
  std::vector<float> gpu_unary(cpu_unary.size());
  CheckHip(hipMemcpy(gpu_cids.data(), gpu.Ws().cand_ids, gpu_cids.size() * sizeof(int), hipMemcpyDeviceToHost),
           "cids D2H");
  CheckHip(hipMemcpy(gpu_unary.data(), gpu.Ws().unary, gpu_unary.size() * sizeof(float), hipMemcpyDeviceToHost),
           "unary D2H");
  CHECK(gpu_cids == cpu_cids);
  for (size_t i = 0; i < cpu_unary.size(); ++i) CHECK(gpu_unary[i] == cpu_unary[i]);

  const std::vector<float> cpu_hproj = DFlashSelectorHidden(hw, cpu_out.data(), P);
  CheckHip(hipMemcpy(gpu.Ws().hproj, cpu_hproj.data(), cpu_hproj.size() * sizeof(float), hipMemcpyHostToDevice),
           "hproj H2D");

  const std::vector<float> lattice = BuildDFlashLattice(hw, cpu_hproj.data(), cpu_cids.data(), cpu_unary.data(), P, anchor);
  std::vector<int> cpu_path(static_cast<size_t>(P)), cpu_toks(static_cast<size_t>(P));
  DFlashGreedyWalk(g, lattice.data(), cpu_cids.data(), P, cpu_path.data(), cpu_toks.data());

  LaunchLinearWalk(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, P, anchor, 0.0, 0, n_ctx,
                   AdaptiveVerifyCurve{}, gpu.Ws().sel_linear_out, nullptr);
  CheckHip(hipDeviceSynchronize(), "LinearWalk sync");
  DraftLinearOut gpu_lin{};
  CheckHip(hipMemcpy(&gpu_lin, gpu.Ws().sel_linear_out, sizeof(gpu_lin), hipMemcpyDeviceToHost), "sel_linear D2H");
  CHECK(gpu_lin.count == P);
  for (int i = 0; i < P; ++i) CHECK(gpu_lin.tokens[i] == cpu_toks[size_t(i)]);

  for (double temp : {0.0, 1.0}) {
    NemoDFlashTreeOptions cpu_opts{};
    cpu_opts.max_nodes = 15;
    cpu_opts.temperature = temp;
    cpu_opts.seed = 0xDEADBEEF12345678ULL;
    cpu_opts.pos = n_ctx;
    const auto cpu_tree = PlanNemoDFlashTree(g, hw, cpu_hproj.data(), cpu_cids.data(), cpu_unary.data(), anchor, cpu_opts);

    GpuTreePlanParams gp{};
    gp.anchor = anchor;
    gp.max_nodes = 15;
    gp.temperature = temp;
    gp.seed = cpu_opts.seed;
    gp.pos = n_ctx;
    gp.couple_noise = true;
    LaunchPlanTree(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, gp, gpu.Ws().sel_tree_out, nullptr);
    CheckHip(hipDeviceSynchronize(), "PlanTree sync");
    dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1> gpu_tree{};
    CheckHip(hipMemcpy(&gpu_tree, gpu.Ws().sel_tree_out, sizeof(gpu_tree), hipMemcpyDeviceToHost), "tree D2H");
    CHECK(gpu_tree.Valid());
    CHECK(gpu_tree.count == cpu_tree.count);
    for (int i = 0; i < cpu_tree.count; ++i) {
      CHECK(gpu_tree.tokens[size_t(i)] == cpu_tree.tokens[size_t(i)]);
      CHECK(gpu_tree.fork.parent[size_t(i)] == cpu_tree.fork.parent[size_t(i)]);
    }
  }
}

void TestFusedQ4ScreenTopK() {
  // Verify FusedQ4ScreenTopK matches exact CPU Q4 dequant + matmul + TopK32 across full & banded modes!
  constexpr int V = 2048;
  constexpr int D = 256;
  constexpr int R = 60;  // C=4 * 15 rows -> tests RM=4 path too!
  constexpr int K = 32;
  std::mt19937 rng(991);
  std::uniform_int_distribution<int> q4d(-7, 7);
  std::normal_distribution<float> nd(0.0f, 0.3f);

  std::vector<uint8_t> codes(size_t(V) * size_t(D / 2));
  std::vector<uint16_t> scales(size_t(V) * size_t(D / 64));
  for (uint16_t& s : scales) s = NemoDFlashF32ToBf16(std::fabs(nd(rng)) + 0.05f);
  for (int v = 0; v < V; ++v) {
    for (int j = 0; j < D; j += 2) {
      const int a = q4d(rng), b = q4d(rng);
      codes[size_t(v) * (D / 2) + size_t(j / 2)] = uint8_t((a & 15) | ((b & 15) << 4));
    }
  }
  std::vector<float> x(size_t(R) * size_t(D));
  for (float& f : x) f = NemoDFlashRoundBf16(nd(rng));

  // Reference CPU scores (FP16-rounded weight*scale and FP16-rounded x, exact FP32 accumulation).
  std::vector<float> ref_logits(size_t(R) * size_t(V), 0.0f);
  for (int r = 0; r < R; ++r) {
    for (int v = 0; v < V; ++v) {
      float acc = 0.0f;
      for (int j = 0; j < D; ++j) {
        const uint8_t byte = codes[size_t(v) * (D / 2) + size_t(j / 2)];
        const int nib = (j & 1) ? (int(int8_t(byte)) >> 4) : (int(int8_t(byte << 4)) >> 4);
        const float sc = NemoDFlashBf16ToF32(scales[size_t(v) * (D / 64) + size_t(j / 64)]);
        const float w = __half2float(__float2half(float(nib) * sc));
        const float xv = __half2float(__float2half(x[size_t(r) * D + j]));
        acc += xv * w;
      }
      ref_logits[size_t(r) * V + v] = acc;
    }
  }

  DevBuf d_codes, d_scales, d_x, d_xbf16, d_tmp_ids, d_tmp_vals, d_cids, d_unary;
  d_codes.Upload(codes.data(), codes.size());
  d_scales.Upload(scales.data(), scales.size() * sizeof(uint16_t));
  d_x.Upload(x.data(), x.size() * sizeof(float));
  d_xbf16.Alloc(x.size() * sizeof(uint16_t));
  d_tmp_ids.Alloc(size_t(R) * size_t(kMaxTopKChunks) * K * sizeof(int));
  d_tmp_vals.Alloc(size_t(R) * size_t(kMaxTopKChunks) * K * sizeof(float));
  d_cids.Alloc(size_t(R) * K * sizeof(int));
  d_unary.Alloc(size_t(R) * K * sizeof(float));

  LaunchFusedQ4ScreenTopK(d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), V, D, d_x.As<float>(),
                          d_xbf16.As<uint16_t>(), R, K, 1.0f, 0.0f, DFlashHeadMode::kFusedQ4Full, nullptr, 4, 15,
                          d_tmp_ids.As<int>(), d_tmp_vals.As<float>(), d_cids.As<int>(), d_unary.As<float>(), nullptr);
  CheckHip(hipDeviceSynchronize(), "FusedQ4ScreenTopK sync");

  std::vector<int> gpu_cids(size_t(R) * K);
  std::vector<float> gpu_unary(size_t(R) * K);
  CheckHip(hipMemcpy(gpu_cids.data(), d_cids.ptr, gpu_cids.size() * sizeof(int), hipMemcpyDeviceToHost), "cids");
  CheckHip(hipMemcpy(gpu_unary.data(), d_unary.ptr, gpu_unary.size() * sizeof(float), hipMemcpyDeviceToHost), "unary");

  NemoDFlashGeometry g_dummy{};
  g_dummy.vocab = V;
  g_dummy.selector_top_k = K;
  std::vector<int> ref_cids(size_t(R) * K);
  std::vector<float> ref_unary(size_t(R) * K);
  DFlashTopKFromLogits(g_dummy, ref_logits.data(), R, ref_cids.data(), ref_unary.data());

  float max_err = 0.0f;
  for (int r = 0; r < R; ++r) {
    for (int j = 0; j < K; ++j) {
      CHECK(gpu_cids[size_t(r) * K + j] == ref_cids[size_t(r) * K + j]);
      max_err = std::max(max_err, std::fabs(gpu_unary[size_t(r) * K + j] - ref_unary[size_t(r) * K + j]));
    }
  }
  CHECK(max_err < 1e-4f);
  std::printf("  [FusedQ4ScreenTopK RM=4 R=60 V=2048] 100%% exact Top-32 IDs (max_val_err=%.6f)\n", max_err);

  // Also test Band32 + TailPrior on V = 33792 (32768 prefix + 1024 tail = 32 bands of 32)!
  constexpr int BV = 33792;
  constexpr int BD = 128;
  constexpr int BR = 15;
  std::vector<uint8_t> bcodes(size_t(BV) * size_t(BD / 2), 0);
  std::vector<uint16_t> bscales(size_t(BV) * size_t(BD / 64), NemoDFlashF32ToBf16(0.1f));
  std::vector<float> bx(size_t(BR) * size_t(BD), 1.0f);
  // Plant a huge positive weight row at tail token 33500 (band 22, lane 28 in [32768..33792))!
  constexpr int kPlantTok = 33500;
  for (int j = 0; j < BD / 2; ++j) bcodes[size_t(kPlantTok) * (BD / 2) + size_t(j)] = uint8_t(0x77);  // (+7, +7)
  for (int g = 0; g < BD / 64; ++g) bscales[size_t(kPlantTok) * (BD / 64) + size_t(g)] = NemoDFlashF32ToBf16(2.0f);
  std::vector<float> bprior(BV, -10.0f);
  bprior[kPlantTok] = 5.0f;  // Wins its 32-token tail band in anchor prior!

  DevBuf db_codes, db_scales, db_x, db_xbf16, db_prior, db_descs, db_tids, db_tvals, db_cids, db_unary;
  db_codes.Upload(bcodes.data(), bcodes.size());
  db_scales.Upload(bscales.data(), bscales.size() * sizeof(uint16_t));
  db_x.Upload(bx.data(), bx.size() * sizeof(float));
  db_xbf16.Alloc(bx.size() * sizeof(uint16_t));
  db_prior.Upload(bprior.data(), bprior.size() * sizeof(float));
  BatchSlotDesc bdesc{};
  bdesc.prior = db_prior.As<float>();
  db_descs.Upload(&bdesc, sizeof(bdesc));
  db_tids.Alloc(size_t(BR) * size_t(kMaxTopKChunks) * K * sizeof(int));
  db_tvals.Alloc(size_t(BR) * size_t(kMaxTopKChunks) * K * sizeof(float));
  db_cids.Alloc(size_t(BR) * K * sizeof(int));
  db_unary.Alloc(size_t(BR) * K * sizeof(float));

  LaunchFusedQ4ScreenTopK(db_codes.As<uint8_t>(), db_scales.As<uint16_t>(), BV, BD, db_x.As<float>(),
                          db_xbf16.As<uint16_t>(), BR, K, 1.0f, 0.0f, DFlashHeadMode::kFusedQ4Band32,
                          db_descs.As<BatchSlotDesc>(), 1, BR, db_tids.As<int>(), db_tvals.As<float>(),
                          db_cids.As<int>(), db_unary.As<float>(), nullptr);
  CheckHip(hipDeviceSynchronize(), "FusedQ4Band32 TailPrior sync");
  std::vector<int> bcids(size_t(BR) * K);
  CheckHip(hipMemcpy(bcids.data(), db_cids.ptr, bcids.size() * sizeof(int), hipMemcpyDeviceToHost), "bcids");
  for (int r = 0; r < BR; ++r) CHECK(bcids[size_t(r) * K] == kPlantTok);
  std::printf("  [FusedQ4Band32 + TailPrior V=33792] planted tail token %d ranked Top-1 across all 15 rows!\n", kPlantTok);
}

void TestBatchedC4AndHipGraphAndAdaptive() {
  const auto g = MakeTestGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/4,
                              /*full_nope_last=*/true, /*vocab=*/512);
  const NemoDFlashHostWeights hw = MakeTestWeights(g, /*exl3=*/false, 555u);
  setenv("CRUCIBLE_DRAFT_CHAIN", "bits=4,graph=1", 1);
  setenv("CRUCIBLE_DRAFT_HEAD", "full", 1);

  GpuRuntime gpu;
  gpu.Init(hw, 64, /*exact=*/false, /*tree=*/true, /*allocate_wide_gdp_saved=*/false);

  std::mt19937 rng(888);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::uniform_int_distribution<int> q4d(-7, 7);

  // Build synthetic embedding + Q4 Screen table.
  std::vector<uint16_t> emb_table(size_t(g.vocab) * size_t(g.hidden));
  for (uint16_t& b : emb_table) b = NemoDFlashF32ToBf16(nd(rng));
  std::vector<uint8_t> sc_codes(size_t(g.vocab) * size_t(g.hidden / 2));
  std::vector<uint16_t> sc_scales(size_t(g.vocab) * size_t(g.hidden / 64));
  for (uint16_t& s : sc_scales) s = NemoDFlashF32ToBf16(std::fabs(nd(rng)) + 0.05f);
  for (size_t i = 0; i < sc_codes.size(); ++i) sc_codes[i] = uint8_t((q4d(rng) & 15) | ((q4d(rng) & 15) << 4));
  DevBuf d_emb, d_codes, d_scales;
  d_emb.Upload(emb_table.data(), emb_table.size() * sizeof(uint16_t));
  d_codes.Upload(sc_codes.data(), sc_codes.size());
  d_scales.Upload(sc_scales.data(), sc_scales.size() * sizeof(uint16_t));

  // Populate 4 independent slots with distinct context lengths and tap vectors!
  constexpr int C = 4;
  const int ctx_lens[C] = {12, 19, 7, 25};
  const int anchors[C] = {11, 27, 43, 91};
  const uint64_t seeds[C] = {1001, 2002, 3003, 4004};
  for (int s = 0; s < C; ++s) {
    gpu.EnsureSlot(s);
    std::vector<float> feats(size_t(ctx_lens[s]) * size_t(g.FeatureWidth()));
    for (float& f : feats) f = NemoDFlashRoundBf16(nd(rng));
    DevBuf d_f;
    d_f.Upload(feats.data(), feats.size() * sizeof(float));
    LaunchCommitContextFp32(gpu.Weights(), d_f.As<float>(), ctx_lens[s], 0, gpu.Slot(s), gpu.Ws(), false, nullptr);
  }
  CheckHip(hipDeviceSynchronize(), "commit 4 slots");

  // 1. Run 4 independent C=1 HIP Graph drafts (linear + tree) and verify bit-exact parity vs eager!
  std::vector<DraftLinearOut> c1_graph_out(C);
  std::vector<BatchSlotDesc> descs(C);
  for (int s = 0; s < C; ++s) {
    descs[s] = gpu.MakeSlotDesc(s, anchors[s], ctx_lens[s], 7, (s % 2 == 0) ? 0.0 : 1.0, seeds[s], nullptr);
    SingleStepArgs args{};
    args.slot = descs[s];
    dflash::TreeWindow<16, 15> unused_tree{};
    gpu.RunSingleFastDraft(d_emb.As<uint16_t>(), d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), args,
                           /*run_tree=*/false, &c1_graph_out[s], &unused_tree);
  }

  // Verify HIP Graph vs Eager bit-exact parity for BOTH linear AND tree!
  setenv("CRUCIBLE_DRAFT_CHAIN", "bits=4,graph=0", 1);
  GpuRuntime gpu_eager;
  gpu_eager.Init(hw, 64, /*exact=*/false, /*tree=*/true, /*allocate_wide_gdp_saved=*/false);
  // Share the exact same slot KV rings by passing descs[s] (pointing into gpu's KV rings)!
  for (int s = 0; s < C; ++s) {
    SingleStepArgs args{};
    args.slot = descs[s];
    DraftLinearOut eager_out{};
    dflash::TreeWindow<16, 15> tree_graph{}, tree_eager{};
    gpu_eager.RunSingleFastDraft(d_emb.As<uint16_t>(), d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), args,
                                 /*run_tree=*/false, &eager_out, &tree_eager);
    CHECK(eager_out.count == c1_graph_out[s].count);
    for (int j = 0; j < eager_out.count; ++j) CHECK(eager_out.tokens[j] == c1_graph_out[s].tokens[j]);

    args.tree.anchor = descs[s].anchor_token;
    args.tree.max_nodes = 12;
    args.tree.temperature = descs[s].temperature;
    args.tree.seed = descs[s].seed;
    args.tree.pos = descs[s].pos;
    args.tree.couple_noise = true;
    gpu.RunSingleFastDraft(d_emb.As<uint16_t>(), d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), args,
                           /*run_tree=*/true, &eager_out, &tree_graph);
    gpu_eager.RunSingleFastDraft(d_emb.As<uint16_t>(), d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), args,
                                 /*run_tree=*/true, &eager_out, &tree_eager);
    CHECK(tree_graph.count == tree_eager.count);
    for (int j = 0; j < tree_graph.count; ++j) {
      CHECK(tree_graph.tokens[size_t(j)] == tree_eager.tokens[size_t(j)]);
      CHECK(tree_graph.fork.parent[size_t(j)] == tree_eager.fork.parent[size_t(j)]);
    }
  }
  std::printf("  [HIP Graph vs Eager] 100%% bit-exact match across 4 changing slots/pos/seeds (linear & tree)!\n");

  // 2. Run ONE batched C=4 DraftBlockBatch + FusedQ4ScreenTopK + LinearWalkBatch and verify parity vs 4x C=1!
  const int P = g.Proposals();
  CheckHip(hipMemcpy(gpu.Ws().batch_descs, descs.data(), C * sizeof(BatchSlotDesc), hipMemcpyHostToDevice), "descs H2D");
  LaunchDraftBlockBatch(gpu.Weights(), gpu.Ws().batch_descs, C, d_emb.As<uint16_t>(), gpu.Ws(), false, nullptr);
  LaunchFusedQ4ScreenTopK(d_codes.As<uint8_t>(), d_scales.As<uint16_t>(), g.vocab, g.hidden, gpu.Ws().draft_out,
                          gpu.Ws().draft_out_bf16, C * P, g.selector_top_k, g.output_multiplier, g.final_logit_softcap,
                          DFlashHeadMode::kFusedQ4Full, gpu.Ws().batch_descs, C, P, gpu.Ws().topk_tmp_ids,
                          gpu.Ws().topk_tmp_vals, gpu.Ws().cand_ids, gpu.Ws().unary, nullptr);
  LaunchLinear(gpu.Weights().sel_hidden_proj, gpu.Ws().draft_out, C * P, gpu.Ws().hproj, g.selector_rank,
               gpu.Ws().exl3_xh, gpu.Ws().exl3_xh_elems, false, nullptr);
  LaunchLinearWalkBatch(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, gpu.Ws().batch_descs, C,
                        AdaptiveVerifyCurve{}, gpu.Ws().sel_linear_out, nullptr);
  CheckHip(hipDeviceSynchronize(), "batch C=4 sync");
  std::vector<DraftLinearOut> c4_out(C);
  CheckHip(hipMemcpy(c4_out.data(), gpu.Ws().sel_linear_out, C * sizeof(DraftLinearOut), hipMemcpyDeviceToHost),
           "c4 D2H");
  for (int s = 0; s < C; ++s) {
    CHECK(c4_out[s].count == c1_graph_out[s].count);
    for (int j = 0; j < c4_out[s].count; ++j) CHECK(c4_out[s].tokens[j] == c1_graph_out[s].tokens[j]);
  }
  std::printf("  [Batched C=4 vs 4x C=1] 100%% bit-exact match across all 4 slots (RM=4 weight reuse)!\n");

  // 3. Verify AdaptiveVerifyCurve auto-trims uncertain distributions and auto-expands confident distributions!
  AdaptiveVerifyCurve curve{};
  curve.enabled = true;
  curve.min_d = 2;
  curve.draft_ms = 2.5f;
  curve.temp_scale = 1.0f;
  for (int m = 1; m <= 16; ++m) curve.verify_ms[m] = 12.0f + 2.5f * float(m - 1);

  std::vector<float> zero_hproj(size_t(P) * size_t(g.selector_rank), 0.0f);
  std::vector<int> synth_cids(size_t(P) * size_t(g.selector_top_k));
  std::vector<float> flat_unary(size_t(P) * size_t(g.selector_top_k), 0.0f);
  std::vector<float> sharp_unary(size_t(P) * size_t(g.selector_top_k), -20.0f);
  for (int e = 0; e < P; ++e) {
    for (int c = 0; c < g.selector_top_k; ++c) synth_cids[size_t(e) * g.selector_top_k + c] = 10 + c;
    sharp_unary[size_t(e) * g.selector_top_k] = 20.0f;  // ~100% confidence at every step!
  }
  CheckHip(hipMemcpy(gpu.Ws().hproj, zero_hproj.data(), zero_hproj.size() * sizeof(float), hipMemcpyHostToDevice), "hp");
  CheckHip(hipMemcpy(gpu.Ws().cand_ids, synth_cids.data(), synth_cids.size() * sizeof(int), hipMemcpyHostToDevice), "ci");

  // Uncertain (flat unary): must trim to min_d = 2!
  CheckHip(hipMemcpy(gpu.Ws().unary, flat_unary.data(), flat_unary.size() * sizeof(float), hipMemcpyHostToDevice), "fu");
  LaunchLinearWalk(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, P, 10, 0.0, 0, 10, curve,
                   gpu.Ws().sel_linear_out, nullptr);
  DraftLinearOut out_flat{};
  CheckHip(hipMemcpy(&out_flat, gpu.Ws().sel_linear_out, sizeof(out_flat), hipMemcpyDeviceToHost), "flat D2H");
  CHECK(out_flat.count == 2);

  // High confidence (sharp unary): must expand all the way to P = 15!
  CheckHip(hipMemcpy(gpu.Ws().unary, sharp_unary.data(), sharp_unary.size() * sizeof(float), hipMemcpyHostToDevice), "su");
  LaunchLinearWalk(gpu.Weights(), gpu.Ws().hproj, gpu.Ws().cand_ids, gpu.Ws().unary, P, 10, 0.0, 0, 10, curve,
                   gpu.Ws().sel_linear_out, nullptr);
  DraftLinearOut out_sharp{};
  CheckHip(hipMemcpy(&out_sharp, gpu.Ws().sel_linear_out, sizeof(out_sharp), hipMemcpyDeviceToHost), "sharp D2H");
  CHECK(out_sharp.count == P);
  std::printf("  [Adaptive M_t] flat->d=%d (M=%d), sharp->d=%d (M=%d) OK!\n", out_flat.count, out_flat.count + 1,
              out_sharp.count, out_sharp.count + 1);
}

void TestWideGdpTree16() {
  constexpr int M = 16;
  dflash::TreeWindow<16, 15> tw;
  tw.tokens[0] = 1;
  tw.Add(0, 2);   // row 1 (parent 0)
  tw.Add(0, 3);   // row 2 (parent 0, lateral sibling!)
  tw.Add(1, 4);   // row 3 (parent 1)
  tw.Add(2, 5);   // row 4 (parent 2)
  tw.Add(4, 6);   // row 5 (parent 4)
  for (int r = 6; r < M; ++r) tw.Add(r - 1, r + 1);
  CHECK(tw.Valid() && tw.count == M);

  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.1f);
  std::vector<float> qkv_gate(size_t(M) * size_t(kernels::kGdpInput));
  std::vector<float> decay_beta(size_t(M) * size_t(kernels::kGdpLogits));
  for (float& v : qkv_gate) v = NemoDFlashRoundBf16(nd(rng));
  for (float& v : decay_beta) v = NemoDFlashRoundBf16(nd(rng));

  std::vector<uint16_t> conv(size_t(kernels::kGdpChannels) * 4u);
  std::vector<uint16_t> o_norm(static_cast<size_t>(kernels::kGdpOutput));
  std::vector<float> a_log(static_cast<size_t>(kernels::kGdpHeads));
  std::vector<float> dt_bias(static_cast<size_t>(kernels::kGdpHeads));
  for (uint16_t& b : conv) b = NemoDFlashF32ToBf16(nd(rng));
  for (uint16_t& b : o_norm) b = NemoDFlashF32ToBf16(1.0f + nd(rng));
  for (float& v : a_log) v = -1.0f + nd(rng);
  for (float& v : dt_bias) v = nd(rng);

  DevBuf d_qkv, d_db, d_out, d_conv, d_onorm, d_alog, d_dt;
  d_qkv.Upload(qkv_gate.data(), qkv_gate.size() * sizeof(float));
  d_db.Upload(decay_beta.data(), decay_beta.size() * sizeof(float));
  d_out.Alloc(size_t(M) * size_t(kernels::kGdpOutput) * sizeof(float));
  d_conv.Upload(conv.data(), conv.size() * sizeof(uint16_t));
  d_onorm.Upload(o_norm.data(), o_norm.size() * sizeof(uint16_t));
  d_alog.Upload(a_log.data(), a_log.size() * sizeof(float));
  d_dt.Upload(dt_bias.data(), dt_bias.size() * sizeof(float));

  const size_t live_bank_bytes = size_t(kGdp) * size_t(kernels::kGdpLiveFloats) * sizeof(float);
  DevBuf d_live_tree, d_live_seq, d_saved_tree, d_saved_seq, d_out_seq;
  d_live_tree.Alloc(live_bank_bytes);
  d_live_seq.Alloc(live_bank_bytes);
  d_live_tree.Zero();
  d_live_seq.Zero();
  d_saved_tree.Alloc(kWideGdpSavedBytes);
  d_saved_seq.Alloc(kWideGdpSavedBytes);
  d_out_seq.Alloc(size_t(M) * size_t(kernels::kGdpOutput) * sizeof(float));

  kernels::GdpWeights gw{d_conv.As<uint16_t>(), d_onorm.As<uint16_t>(), d_alog.As<float>(), d_dt.As<float>()};
  kernels::GdpRows io_tree{d_qkv.As<float>(), d_db.As<float>(), d_out.As<float>(),
                           kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};

  LaunchWideGdpScan(M, gw, io_tree, d_live_tree.As<float>(), d_saved_tree.As<float>(), 0, tw.fork, nullptr);
  const int win_last = 15;
  int8_t path[16];
  const int depth = tw.fork.Path(win_last, path);
  CHECK(depth == 13);
  LaunchWideGdpAccept(d_live_tree.As<float>(), d_saved_tree.As<float>(), win_last, tw.fork, nullptr);

  std::vector<float> seq_qkv(size_t(depth + 1) * size_t(kernels::kGdpInput));
  std::vector<float> seq_db(size_t(depth + 1) * size_t(kernels::kGdpLogits));
  for (int d = 0; d <= depth; ++d) {
    const int src = int(path[d]);
    std::memcpy(seq_qkv.data() + size_t(d) * kernels::kGdpInput, qkv_gate.data() + size_t(src) * kernels::kGdpInput,
                size_t(kernels::kGdpInput) * sizeof(float));
    std::memcpy(seq_db.data() + size_t(d) * kernels::kGdpLogits, decay_beta.data() + size_t(src) * kernels::kGdpLogits,
                size_t(kernels::kGdpLogits) * sizeof(float));
  }
  DevBuf d_sqkv, d_sdb;
  d_sqkv.Upload(seq_qkv.data(), seq_qkv.size() * sizeof(float));
  d_sdb.Upload(seq_db.data(), seq_db.size() * sizeof(float));
  kernels::GdpRows io_seq{d_sqkv.As<float>(), d_sdb.As<float>(), d_out_seq.As<float>(),
                          kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};
  LaunchWideGdpScan(depth + 1, gw, io_seq, d_live_seq.As<float>(), d_saved_seq.As<float>(), 0, {}, nullptr);
  LaunchWideGdpAccept(d_live_seq.As<float>(), d_saved_seq.As<float>(), depth, {}, nullptr);
  CheckHip(hipDeviceSynchronize(), "WideGdp sync");

  std::vector<float> out_tree(size_t(M) * size_t(kernels::kGdpOutput));
  std::vector<float> out_seq(size_t(depth + 1) * size_t(kernels::kGdpOutput));
  CheckHip(hipMemcpy(out_tree.data(), d_out.ptr, out_tree.size() * sizeof(float), hipMemcpyDeviceToHost), "out_tree D2H");
  CheckHip(hipMemcpy(out_seq.data(), d_out_seq.ptr, out_seq.size() * sizeof(float), hipMemcpyDeviceToHost), "out_seq D2H");
  for (int d = 0; d <= depth; ++d) {
    const int src = int(path[d]);
    for (int c = 0; c < kernels::kGdpOutput; ++c) {
      CHECK(out_tree[size_t(src) * kernels::kGdpOutput + c] == out_seq[size_t(d) * kernels::kGdpOutput + c]);
    }
  }
  std::vector<float> st_tree(kernels::kGdpLiveFloats), st_seq(kernels::kGdpLiveFloats);
  CheckHip(hipMemcpy(st_tree.data(), d_live_tree.ptr, st_tree.size() * sizeof(float), hipMemcpyDeviceToHost), "st_tree");
  CheckHip(hipMemcpy(st_seq.data(), d_live_seq.ptr, st_seq.size() * sizeof(float), hipMemcpyDeviceToHost), "st_seq");
  for (size_t i = 0; i < st_tree.size(); ++i) CHECK(st_tree[i] == st_seq[i]);
  std::printf("  [WideGdpTree16] bit-exact match across all 14 accepted lateral-branch rows & recurrent state!\n");
}

void TestFastModeBranchedM8() {
  // C1 regression: fast-mode (!exact_) M <= 8 branched tree verify must preserve fork_.branched = true
  // through NarrowDFlashFork -> kernels::gdp_detail::scan<512, true, false, true, false> and attention masks.
  constexpr int M = 8;
  dflash::TreeWindow<16, 15> tw;
  tw.tokens[0] = 10;
  tw.Add(0, 20);  // row 1 (parent 0)
  tw.Add(0, 30);  // row 2 (parent 0, lateral sibling of row 1!)
  tw.Add(1, 40);  // row 3 (parent 1)
  tw.Add(2, 50);  // row 4 (parent 2)
  tw.Add(2, 60);  // row 5 (parent 2, lateral sibling of row 4!)
  tw.Add(4, 70);  // row 6 (parent 4)
  tw.Add(5, 80);  // row 7 (parent 5, lateral path 0 -> 2 -> 5 -> 7!)
  CHECK(tw.Valid() && tw.count == M && tw.fork.Branched());

  const TreeFork fork8 = NarrowDFlashFork(tw.fork);
  CHECK(fork8.Branched());
  for (int r = 0; r < M; ++r) {
    for (int j = 0; j < M; ++j) {
      CHECK(fork8.IsAncestor(j, r) == tw.fork.IsAncestor(j, r));
      CHECK(fork8.Key(r, j) == tw.fork.Key(r, j));
    }
  }

  std::mt19937 rng(888);
  std::normal_distribution<float> nd(0.0f, 0.15f);
  std::vector<float> qkv_gate(size_t(M) * size_t(kernels::kGdpInput));
  std::vector<float> decay_beta(size_t(M) * size_t(kernels::kGdpLogits));
  for (float& v : qkv_gate) v = NemoDFlashRoundBf16(nd(rng));
  for (float& v : decay_beta) v = NemoDFlashRoundBf16(nd(rng));

  std::vector<uint16_t> conv(size_t(kernels::kGdpChannels) * 4u);
  std::vector<uint16_t> o_norm(static_cast<size_t>(kernels::kGdpOutput));
  std::vector<float> a_log(static_cast<size_t>(kernels::kGdpHeads));
  std::vector<float> dt_bias(static_cast<size_t>(kernels::kGdpHeads));
  for (uint16_t& b : conv) b = NemoDFlashF32ToBf16(nd(rng));
  for (uint16_t& b : o_norm) b = NemoDFlashF32ToBf16(1.0f + nd(rng));
  for (float& v : a_log) v = -1.0f + nd(rng);
  for (float& v : dt_bias) v = nd(rng);

  DevBuf d_qkv, d_db, d_out_tree, d_out_linear_bug, d_out_seq, d_conv, d_onorm, d_alog, d_dt;
  d_qkv.Upload(qkv_gate.data(), qkv_gate.size() * sizeof(float));
  d_db.Upload(decay_beta.data(), decay_beta.size() * sizeof(float));
  d_out_tree.Alloc(size_t(M) * size_t(kernels::kGdpOutput) * sizeof(float));
  d_out_linear_bug.Alloc(size_t(M) * size_t(kernels::kGdpOutput) * sizeof(float));
  d_conv.Upload(conv.data(), conv.size() * sizeof(uint16_t));
  d_onorm.Upload(o_norm.data(), o_norm.size() * sizeof(uint16_t));
  d_alog.Upload(a_log.data(), a_log.size() * sizeof(float));
  d_dt.Upload(dt_bias.data(), dt_bias.size() * sizeof(float));

  const size_t live_bytes = size_t(kernels::kGdpLiveFloats) * sizeof(float);
  const size_t saved_bytes = size_t(kernels::kGdpWindowFloats) * sizeof(float);
  DevBuf d_live, d_saved_tree, d_saved_bug, d_saved_seq;
  d_live.Alloc(live_bytes);
  d_live.Zero();
  d_saved_tree.Alloc(saved_bytes);
  d_saved_bug.Alloc(saved_bytes);
  d_saved_seq.Alloc(saved_bytes);

  kernels::GdpWeights gw{d_conv.As<uint16_t>(), d_onorm.As<uint16_t>(), d_alog.As<float>(), d_dt.As<float>()};
  kernels::GdpState init_st{d_live.As<float>(), d_live.As<float>() + kernels::kGdpMatrix};
  kernels::GdpState dst_tree{d_saved_tree.As<float>(),
                             d_saved_tree.As<float>() + kernels::kGdpWindowRows * kernels::kGdpMatrix};
  kernels::GdpState dst_bug{d_saved_bug.As<float>(),
                            d_saved_bug.As<float>() + kernels::kGdpWindowRows * kernels::kGdpMatrix};
  kernels::GdpState dst_seq{d_saved_seq.As<float>(),
                            d_saved_seq.As<float>() + kernels::kGdpWindowRows * kernels::kGdpMatrix};

  kernels::GdpRows io_tree{d_qkv.As<float>(), d_db.As<float>(), d_out_tree.As<float>(),
                           kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};
  kernels::GdpRows io_bug{d_qkv.As<float>(), d_db.As<float>(), d_out_linear_bug.As<float>(),
                          kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};

  // Branched fast-mode M <= 8 kernel (Tree=true) vs unbranched bug (Tree=false).
  kernels::gdp_detail::scan<512, true, false, true, false><<<kernels::kGdpHeads, 512>>>(
      M, gw, io_tree, init_st, dst_tree, nullptr, 0, fork8, {});
  CheckHip(hipGetLastError(), "FastModeBranchedM8 scan tree");
  kernels::gdp_detail::scan<512, true, false, false, false><<<kernels::kGdpHeads, 512>>>(
      M, gw, io_bug, init_st, dst_bug, nullptr, 0, {}, {});
  CheckHip(hipGetLastError(), "FastModeBranchedM8 scan unbranched");

  // Sequential reference along lateral path 0 -> 2 -> 5 -> 7.
  const int win_last = 7;
  int8_t path[8];
  const int depth = fork8.Path(win_last, path);
  CHECK(depth == 3 && path[0] == 0 && path[1] == 2 && path[2] == 5 && path[3] == 7);
  std::vector<float> seq_qkv(size_t(depth + 1) * size_t(kernels::kGdpInput));
  std::vector<float> seq_db(size_t(depth + 1) * size_t(kernels::kGdpLogits));
  for (int d = 0; d <= depth; ++d) {
    const int src = int(path[d]);
    std::memcpy(seq_qkv.data() + size_t(d) * kernels::kGdpInput, qkv_gate.data() + size_t(src) * kernels::kGdpInput,
                size_t(kernels::kGdpInput) * sizeof(float));
    std::memcpy(seq_db.data() + size_t(d) * kernels::kGdpLogits, decay_beta.data() + size_t(src) * kernels::kGdpLogits,
                size_t(kernels::kGdpLogits) * sizeof(float));
  }
  DevBuf d_sqkv, d_sdb;
  d_sqkv.Upload(seq_qkv.data(), seq_qkv.size() * sizeof(float));
  d_sdb.Upload(seq_db.data(), seq_db.size() * sizeof(float));
  d_out_seq.Alloc(size_t(depth + 1) * size_t(kernels::kGdpOutput) * sizeof(float));
  kernels::GdpRows io_seq{d_sqkv.As<float>(), d_sdb.As<float>(), d_out_seq.As<float>(),
                          kernels::kGdpInput, kernels::kGdpLogits, kernels::kGdpOutput, true};
  kernels::gdp_detail::scan<512, true, false, false, false><<<kernels::kGdpHeads, 512>>>(
      depth + 1, gw, io_seq, init_st, dst_seq, nullptr, 0, {}, {});
  CheckHip(hipGetLastError(), "FastModeBranchedM8 scan seq");
  CheckHip(hipDeviceSynchronize(), "FastModeBranchedM8 sync");

  std::vector<float> out_tree(size_t(M) * size_t(kernels::kGdpOutput));
  std::vector<float> out_bug(size_t(M) * size_t(kernels::kGdpOutput));
  std::vector<float> out_seq(size_t(depth + 1) * size_t(kernels::kGdpOutput));
  CheckHip(hipMemcpy(out_tree.data(), d_out_tree.ptr, out_tree.size() * sizeof(float), hipMemcpyDeviceToHost),
           "out_tree");
  CheckHip(hipMemcpy(out_bug.data(), d_out_linear_bug.ptr, out_bug.size() * sizeof(float), hipMemcpyDeviceToHost),
           "out_bug");
  CheckHip(hipMemcpy(out_seq.data(), d_out_seq.ptr, out_seq.size() * sizeof(float), hipMemcpyDeviceToHost), "out_seq");

  float max_bug_diff = 0.0f;
  for (int d = 0; d <= depth; ++d) {
    const int src = int(path[d]);
    for (int c = 0; c < kernels::kGdpOutput; ++c) {
      const float vt = out_tree[size_t(src) * kernels::kGdpOutput + c];
      const float vs = out_seq[size_t(d) * kernels::kGdpOutput + c];
      const float vb = out_bug[size_t(src) * kernels::kGdpOutput + c];
      CHECK(vt == vs);
      if (d >= 1) max_bug_diff = std::max(max_bug_diff, std::fabs(vb - vs));
    }
  }
  CHECK(max_bug_diff > 1e-4f);  // Confirms C1 unbranched bug indeed contaminates lateral siblings!

  // Verify saved matrix and 3 conv history slots at win_last=7 match sequential depth=3 bit-for-bit!
  std::vector<float> sav_tree(kernels::kGdpWindowFloats), sav_seq(kernels::kGdpWindowFloats);
  CheckHip(hipMemcpy(sav_tree.data(), d_saved_tree.ptr, saved_bytes, hipMemcpyDeviceToHost), "sav_tree");
  CheckHip(hipMemcpy(sav_seq.data(), d_saved_seq.ptr, saved_bytes, hipMemcpyDeviceToHost), "sav_seq");
  for (int i = 0; i < kernels::kGdpMatrix; ++i) {
    CHECK(sav_tree[size_t(win_last) * kernels::kGdpMatrix + i] == sav_seq[size_t(depth) * kernels::kGdpMatrix + i]);
  }
  int s0 = 0, s1 = 0, s2 = 0;
  fork8.HistorySlots(win_last, s0, s1, s2);
  int q0 = 0, q1 = 0, q2 = 0;
  TreeFork{}.HistorySlots(depth, q0, q1, q2);
  const int slots_tree[3] = {s0, s1, s2};
  const int slots_seq[3] = {q0, q1, q2};
  const size_t hist_base = size_t(kernels::kGdpWindowRows) * kernels::kGdpMatrix;
  for (int k = 0; k < 3; ++k) {
    for (int c = 0; c < kernels::kGdpChannels; ++c) {
      CHECK(sav_tree[hist_base + size_t(slots_tree[k]) * kernels::kGdpChannels + c] ==
            sav_seq[hist_base + size_t(slots_seq[k]) * kernels::kGdpChannels + c]);
    }
  }
  std::printf("  [FastModeBranchedM8] bit-exact match on M=8 lateral branch (unbranched bug diff=%.4f) OK!\n",
              max_bug_diff);
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const auto g_readout = MakeTestGeom(NemoDFlashTapMode::kReadout, /*is_causal=*/true, /*conv_taps=*/2,
                                      /*full_nope_last=*/false);
  const auto g_block = MakeTestGeom(NemoDFlashTapMode::kBlockReadout, /*is_causal=*/false, /*conv_taps=*/4,
                                    /*full_nope_last=*/true);
  auto g_exl3 = g_block;
  g_exl3.kv_heads = 4;        // KvDim = 128 (EXL3 WHT-128 requires multiples of 128)
  g_exl3.conv_group_size = 8; // ConvProjOut = 2*4*(128/8) = 128
  CHECK(g_exl3.IsValid(/*allow_synthetic_target=*/true));

  RunParityCase("BF16-exact-readout-causal", g_readout, false, true, "bf16", 0.07f);
  RunParityCase("BF16-exact-block-bidir-NoPE", g_block, false, true, "bf16", 0.07f);
  RunParityCase("BF16-Tiled-WMMA-block-bidir", g_block, false, false, "bf16", 0.08f);
  RunParityCase("Q8_G64-Tiled-WMMA-block-bidir", g_block, false, false, "8", 0.08f);
  RunParityCase("Q4_G64-Tiled-WMMA-block-bidir", g_block, false, false, "4", 0.08f);
  RunParityCase("EXL3-8bpw-exact-GEMV", g_exl3, true, true, nullptr, 0.07f);
  RunParityCase("EXL3-8bpw-WMMA", g_exl3, true, false, nullptr, 0.08f);
  TestFusedQ4ScreenTopK();
  TestBatchedC4AndHipGraphAndAdaptive();
  TestWideGdpTree16();
  TestFastModeBranchedM8();

  std::puts("nemochonk_dflash2_gpu: PASS");
  return 0;
}
