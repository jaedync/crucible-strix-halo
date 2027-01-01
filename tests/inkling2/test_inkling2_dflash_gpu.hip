// gfx1151 parity test for the Inkling 2 Mini DFlash 2 drafter kernels (engine/model/inkling2/gpu_dflash_kernels.h)
// against the host oracle (engine/model/inkling2/dflash_cpu_forward.h) on a small synthetic geometry with the
// Mini kernel constraints (head_dim % 32 == 0, dims % 8 == 0):
//   1. context commit (ring wraps): BF16 K/V ring within 1 BF16 ulp for >= 99% of entries
//   2. one draft block: final-norm proposal rows within tolerance
//   3. top-k candidates exact on the oracle hidden rows; lattice within 1e-3; greedy and sampled walks exact on
//      the oracle lattice (q rows within 1e-5)
#include "../../engine/model/inkling2/dflash_cpu_forward.h"
#include "../../engine/model/inkling2/gpu_dflash_kernels.h"
#include "../../engine/model/inkling2/gpu_dflash_runtime.h"
#include "../../engine/model/inkling2/gpu_forward.h"
#include "../../engine/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

using namespace crucible::inkling2;

static int g_fail = 0;
#define CHECK(c)                                                        \
  do {                                                                  \
    if (!(c)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                         \
    }                                                                   \
  } while (0)

static constexpr Inkling2DFlashGeometry kGpuTest = {
    .hidden = 256, .layers = 2, .q_heads = 4, .kv_heads = 2, .head_dim = 64, .intermediate = 512,
    .vocab = 3000, .unpadded_vocab = 2900, .block_size = 8, .conv_taps = 2, .conv_group_size = 16,
    .selector_rank = 64, .selector_top_k = 16, .mask_token_id = 2899, .sliding_window = 16, .num_taps = 4,
    .target_layer_ids = {2, 6, 10, 16, 0, 0, 0, 0}, .rms_norm_eps = 1e-6f, .rope_theta = 10000.0f,
    .final_logit_softcap = 30.0f, .max_context = 4096};
static_assert(kGpuTest.IsValid());

struct Rng {
  uint64_t s;
  float Next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return float((s >> 40) & 0xFFFFFF) / float(1 << 23) - 1.0f;
  }
};

static std::vector<uint16_t> RandBf16(size_t n, Rng& r, float scale, float offset = 0.0f) {
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = DFlashF32ToBf16(offset + scale * r.Next());
  return v;
}

static std::vector<void*> g_allocs;
template <class T>
static T* Alloc(size_t n) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, n * sizeof(T) + 16));
  HIP_OK(hipMemset(d, 0, n * sizeof(T) + 16));
  g_allocs.push_back(d);
  return d;
}
template <class T>
static T* Up(const std::vector<T>& h) {
  T* d = Alloc<T>(h.size());
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}
template <class T>
static std::vector<T> Down(const T* d, size_t n) {
  std::vector<T> h(n);
  HIP_OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

// Integer-valued inputs keep every partial exactly representable in FP32. Check all
// 16 fragment rows and the last short tile against the scalar CPU projection.
static void TestDFlashWmma() {
  constexpr int in = 144, out = 48;
  std::vector<uint16_t> w(in * out);
  for (size_t i = 0; i < w.size(); ++i) w[i] = DFlashF32ToBf16(float(int(i * 17 % 13) - 6));
  const auto* dw = Up(w);
  for (int rows : {1, 2, 7, 8, 15, 16, 17, 32, 33, 48, 56, 63, 64, 65}) {
    std::vector<float> x(rows * in), ref(rows * out);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i * 11 % 17) - 8);
    dflash_ops::Linear(x.data(), rows, w.data(), out, in, ref.data());
    auto* dx = Up(x);
    auto* dy = Alloc<float>(ref.size());
    LaunchDFlashWmma(dx, rows, dw, out, in, dy, nullptr);
    HIP_OK(hipDeviceSynchronize());
    CHECK(Down(dy, ref.size()) == ref);
  }
}

int main() {
  TestDFlashWmma();
  const auto g = kGpuTest;
  const int D = g.hidden, Bk = g.block_size, P = g.Proposals(), Q = g.QDim(), KV = g.KvDim(), I = g.intermediate;
  const int NC = g.ConvProjOut(), K = g.selector_top_k, R = g.selector_rank, HD = g.head_dim;
  Rng rng{42};
  Inkling2DFlashWeights w;
  w.geom = g;
  w.sel_hidden_proj = RandBf16(size_t(R) * D, rng, 0.1f);
  w.sel_pred = RandBf16(size_t(g.vocab) * R, rng, 0.5f);
  w.sel_succ = RandBf16(size_t(g.vocab) * R, rng, 0.5f);
  w.fc = RandBf16(size_t(D) * g.FeatureWidth(), rng, 0.05f);
  w.hidden_norm = RandBf16(D, rng, 0.1f, 1.0f);
  w.norm = RandBf16(D, rng, 0.1f, 1.0f);
  w.layers.resize(size_t(g.layers));
  for (auto& L : w.layers) {
    L.attn_conv_base = RandBf16(size_t(2 * g.conv_taps) * D, rng, 0.2f, 0.5f);
    L.attn_conv_proj = RandBf16(size_t(NC) * D, rng, 0.05f);
    L.input_norm = RandBf16(D, rng, 0.1f, 1.0f);
    L.down_proj = RandBf16(size_t(D) * I, rng, 0.05f);
    L.gate_proj = RandBf16(size_t(I) * D, rng, 0.08f);
    L.up_proj = RandBf16(size_t(I) * D, rng, 0.08f);
    L.mlp_conv_base = RandBf16(size_t(2 * g.conv_taps) * D, rng, 0.2f, 0.5f);
    L.mlp_conv_proj = RandBf16(size_t(NC) * D, rng, 0.05f);
    L.post_attn_norm = RandBf16(D, rng, 0.1f, 1.0f);
    L.k_norm = RandBf16(HD, rng, 0.1f, 1.0f);
    L.q_norm = RandBf16(HD, rng, 0.1f, 1.0f);
    L.k_proj = RandBf16(size_t(KV) * D, rng, 0.08f);
    L.v_proj = RandBf16(size_t(KV) * D, rng, 0.08f);
    L.q_proj = RandBf16(size_t(Q) * D, rng, 0.08f);
    L.o_proj = RandBf16(size_t(D) * Q, rng, 0.08f);
  }
  const int n_ctx = 20, pos = n_ctx;  // 20 > window 16: the ring wraps
  std::vector<float> feats(size_t(n_ctx) * g.FeatureWidth()), emb(size_t(Bk) * D);
  for (auto& f : feats) f = rng.Next();
  for (auto& e : emb) e = DFlashRoundBf16(rng.Next());

  // ---- CPU oracle.
  Inkling2DFlashState st(g);
  CommitDFlashContext(w, feats.data(), n_ctx, 0, &st);
  const auto hid_cpu = DraftDFlashBlock(w, st, emb.data(), pos);

  // ---- GPU: context commit.
  hipStream_t s = nullptr;
  float* d_feats = Up(feats);
  float* d_proj = Alloc<float>(size_t(n_ctx) * D);
  float* d_ctx = Alloc<float>(size_t(n_ctx) * D);
  float* d_k = Alloc<float>(size_t(n_ctx) * KV);
  float* d_v = Alloc<float>(size_t(n_ctx) * KV);
  uint16_t* d_fc = Up(w.fc);
  uint16_t* d_hn = Up(w.hidden_norm);
  struct DL {
    uint16_t *acb, *acp, *inn, *down, *gate, *up, *mcb, *mcp, *pan, *kn, *kp, *op, *qn, *qp, *vp, *kr, *vr;
  };
  std::vector<DL> dl(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    const auto& L = w.layers[size_t(l)];
    dl[size_t(l)] = {Up(L.attn_conv_base), Up(L.attn_conv_proj), Up(L.input_norm), Up(L.down_proj),
                     Up(L.gate_proj), Up(L.up_proj), Up(L.mlp_conv_base), Up(L.mlp_conv_proj),
                     Up(L.post_attn_norm), Up(L.k_norm), Up(L.k_proj), Up(L.o_proj), Up(L.q_norm), Up(L.q_proj),
                     Up(L.v_proj), Alloc<uint16_t>(size_t(g.sliding_window) * KV),
                     Alloc<uint16_t>(size_t(g.sliding_window) * KV)};
  }
  LaunchDFlashLinear(d_feats, n_ctx, d_fc, D, g.FeatureWidth(), d_proj, s, false);
  DFlashRmsNormKernel<<<n_ctx, 256, 0, s>>>(d_proj, d_hn, D, g.rms_norm_eps, d_ctx);
  for (int l = 0; l < g.layers; ++l) {
    const DL& L = dl[size_t(l)];
    LaunchDFlashLinear(d_ctx, n_ctx, L.kp, KV, D, d_k, s);
    LaunchDFlashLinear(d_ctx, n_ctx, L.vp, KV, D, d_v, s);
    DFlashCtxKvWriteKernel<<<dim3(g.kv_heads, n_ctx), 64, 0, s>>>(d_k, d_v, L.kn, g.kv_heads, HD, g.rms_norm_eps,
                                                                  g.rope_theta, g.sliding_window, 0, L.kr, L.vr);
  }
  HIP_OK(hipDeviceSynchronize());
  int ring_bad = 0;
  for (int l = 0; l < g.layers; ++l) {
    const auto kg = Down(dl[size_t(l)].kr, size_t(g.sliding_window) * KV);
    const auto vg = Down(dl[size_t(l)].vr, size_t(g.sliding_window) * KV);
    const size_t base = size_t(l) * g.sliding_window * KV;
    for (size_t i = 0; i < kg.size(); ++i) {
      if (std::abs(int(kg[i]) - int(st.k[base + i])) > 1 || std::abs(int(vg[i]) - int(st.v[base + i])) > 1) {
        ++ring_bad;
      }
    }
  }
  std::printf("ctx ring entries beyond 1 BF16 ulp: %d\n", ring_bad);
  CHECK(ring_bad <= int(0.01 * double(g.layers) * g.sliding_window * KV));

  // ---- GPU: draft block.
  float* d_res = Up(emb);
  float* d_h = Alloc<float>(size_t(Bk) * D);
  float* d_y = Alloc<float>(size_t(Bk) * D);
  float* d_m = Alloc<float>(size_t(Bk) * D);
  float* d_cp = Alloc<float>(size_t(Bk) * NC);
  float* d_mp = Alloc<float>(size_t(Bk) * NC);
  float* d_q = Alloc<float>(size_t(Bk) * Q);
  float* d_kb = Alloc<float>(size_t(Bk) * KV);
  float* d_vb = Alloc<float>(size_t(Bk) * KV);
  float* d_att = Alloc<float>(size_t(Bk) * Q);
  float* d_gate = Alloc<float>(size_t(Bk) * I);
  float* d_up = Alloc<float>(size_t(Bk) * I);
  float* d_out = Alloc<float>(size_t(P) * D);
  uint16_t* d_norm = Up(w.norm);
  const dim3 conv_grid((D + 255) / 256, Bk);
  DFlashRmsNormKernel<<<Bk, 256, 0, s>>>(d_res, dl[0].inn, D, g.rms_norm_eps, d_h);
  for (int l = 0; l < g.layers; ++l) {
    const DL& L = dl[size_t(l)];
    if (l > 0) {
      DFlashConvFinishAddNormKernel<<<Bk, 256, 0, s>>>(d_m, d_mp, dl[size_t(l - 1)].mcb, d_res, L.inn, D,
                                                       g.conv_taps, g.conv_group_size, g.rms_norm_eps, 0, d_h);
    }
    LaunchDFlashLinear(d_h, Bk, L.acp, NC, D, d_cp, s);
    DFlashConvKernel<<<conv_grid, 256, 0, s>>>(d_h, d_cp, L.acb, 0, D, g.conv_taps, g.conv_group_size, d_y);
    LaunchDFlashLinear(d_y, Bk, L.qp, Q, D, d_q, s);
    LaunchDFlashLinear(d_y, Bk, L.kp, KV, D, d_kb, s);
    LaunchDFlashLinear(d_y, Bk, L.vp, KV, D, d_vb, s);
    DFlashBlockQkNormRopeKernel<<<dim3(g.q_heads + g.kv_heads, Bk), 64, 0, s>>>(
        d_q, d_kb, L.qn, L.kn, g.q_heads, g.kv_heads, HD, g.rms_norm_eps, g.rope_theta, pos);
    DFlashBlockAttnKernel<<<dim3(g.q_heads, Bk), 32, 0, s>>>(d_q, L.kr, L.vr, d_kb, d_vb, g.q_heads, g.kv_heads, HD,
                                                             Bk, g.sliding_window, pos, st.RowsAt(pos), d_att);
    LaunchDFlashLinear(d_att, Bk, L.op, D, Q, d_m, s);
    DFlashConvFinishAddNormKernel<<<Bk, 256, 0, s>>>(d_m, d_cp, L.acb, d_res, L.pan, D, g.conv_taps,
                                                     g.conv_group_size, g.rms_norm_eps, 0, d_h);
    LaunchDFlashLinear(d_h, Bk, L.mcp, NC, D, d_mp, s);
    DFlashConvKernel<<<conv_grid, 256, 0, s>>>(d_h, d_mp, L.mcb, 0, D, g.conv_taps, g.conv_group_size, d_y);
    LaunchDFlashLinear(d_y, Bk, L.gate, I, D, d_gate, s);
    LaunchDFlashLinear(d_y, Bk, L.up, I, D, d_up, s);
    DFlashSiluMulKernel<<<(Bk * I + 255) / 256, 256, 0, s>>>(d_gate, d_up, Bk * I);
    LaunchDFlashLinear(d_gate, Bk, L.down, D, I, d_m, s);
  }
  DFlashConvFinishAddNormKernel<<<Bk - 1, 256, 0, s>>>(d_m, d_mp, dl[size_t(g.layers - 1)].mcb, d_res, d_norm, D,
                                                       g.conv_taps, g.conv_group_size, g.rms_norm_eps, 1, d_out);
  HIP_OK(hipDeviceSynchronize());
  const auto hid_gpu = Down(d_out, size_t(P) * D);
  double max_abs = 0.0;
  for (size_t i = 0; i < hid_gpu.size(); ++i) max_abs = std::fmax(max_abs, std::fabs(hid_gpu[i] - hid_cpu[i]));
  std::printf("draft block max |gpu - cpu| = %.6f\n", max_abs);
  CHECK(max_abs < 0.08);

  // ---- GPU: selector on the oracle hidden rows.
  std::vector<float> unembed_f(size_t(g.unpadded_vocab) * D);
  const auto unembed = RandBf16(size_t(g.vocab) * D, rng, 0.1f);
  for (size_t i = 0; i < unembed_f.size(); ++i) unembed_f[i] = DFlashBf16ToF32(unembed[i]);
  std::vector<int> cand(size_t(P) * K);
  std::vector<float> unary(cand.size());
  DFlashCandidates(g, unembed_f.data(), hid_cpu.data(), P, cand.data(), unary.data());
  const auto hproj = DFlashSelectorHidden(w, hid_cpu.data(), P);
  const int anchor = 17;
  const auto lat = BuildDFlashLattice(w, hproj.data(), cand.data(), unary.data(), P, anchor);

  float* d_hid = Up(hid_cpu);
  uint16_t* d_unembed = Up(unembed);
  float* d_logits = Alloc<float>(size_t(P) * g.unpadded_vocab);
  int* d_tmp_ids = Alloc<int>(size_t(P) * kDFlashTopKChunks * K);
  float* d_tmp_vals = Alloc<float>(size_t(P) * kDFlashTopKChunks * K);
  int* d_cand = Alloc<int>(size_t(P) * K);
  float* d_unary = Alloc<float>(size_t(P) * K);
  // The target head produces FP32 logits. The draft backbone rounds to BF16,
  // which can collapse distinct candidates into a tie before selection.
  Inkling2LinearRef head{};
  head.bf16_w = d_unembed;
  head.in_dim = D;
  head.out_dim = g.unpadded_vocab;
  LaunchInklingDense(head, d_hid, P, g.unpadded_vocab, d_logits, s);
  DFlashTopKChunkKernel<<<dim3(kDFlashTopKChunks, P), 256, 0, s>>>(d_logits, g.unpadded_vocab, g.unpadded_vocab, K,
                                                                    d_tmp_ids, d_tmp_vals);
  DFlashTopKMergeKernel<<<P, 256, 0, s>>>(d_tmp_ids, d_tmp_vals, K, d_cand, d_unary);
  HIP_OK(hipDeviceSynchronize());
  const auto cand_gpu = Down(d_cand, cand.size());
  int cand_mismatch = 0;
  for (size_t i = 0; i < cand.size(); ++i) cand_mismatch += cand_gpu[i] != cand[i];
  std::printf("top-k id mismatches: %d of %zu\n", cand_mismatch, cand.size());
  CHECK(cand_mismatch == 0);

  int* d_cand_ref = Up(cand);
  float* d_unary_ref = Up(unary);
  float* d_hproj = Up(hproj);
  uint16_t* d_pred = Up(w.sel_pred);
  uint16_t* d_succ = Up(w.sel_succ);
  float* d_lat = Alloc<float>(lat.size());
  DFlashLatticeKernel<<<dim3(K, P), 256, 0, s>>>(d_pred, d_succ, d_hproj, d_cand_ref, d_unary_ref, anchor, K, R,
                                                 g.final_logit_softcap, d_lat);
  HIP_OK(hipDeviceSynchronize());
  const auto lat_gpu = Down(d_lat, lat.size());
  double lat_err = 0.0;
  for (size_t i = 0; i < lat.size(); ++i) lat_err = std::fmax(lat_err, std::fabs(lat_gpu[i] - lat[i]));
  std::printf("lattice max |gpu - cpu| = %.6g\n", lat_err);
  CHECK(lat_err < 1e-3);

  float* d_lat_ref = Up(lat);
  std::vector<float> uni(static_cast<size_t>(P));
  for (auto& u : uni) u = 0.5f + 0.5f * rng.Next();
  float* d_uni = Up(uni);
  int* d_path = Alloc<int>(size_t(P));
  int* d_tok = Alloc<int>(size_t(P));
  float* d_qrows = Alloc<float>(size_t(P) * K);
  for (const float temp : {0.0f, 1.0f, 0.7f}) {
    std::vector<int> path(static_cast<size_t>(P)), tok(static_cast<size_t>(P));
    std::vector<float> qr(static_cast<size_t>(P) * K, 0.0f);
    if (temp > 0.0f) {
      DFlashSampleWalk(g, lat.data(), cand.data(), P, uni.data(), temp, path.data(), tok.data(), qr.data());
    } else {
      DFlashGreedyWalk(g, lat.data(), cand.data(), P, path.data(), tok.data());
    }
    DFlashWalkKernel<<<1, 32, 0, s>>>(d_lat_ref, d_cand_ref, P, K, d_uni, temp, d_path, d_tok, d_qrows);
    HIP_OK(hipDeviceSynchronize());
    CHECK(Down(d_tok, size_t(P)) == tok);
    CHECK(Down(d_path, size_t(P)) == path);
    if (temp > 0.0f) {
      const auto qg = Down(d_qrows, qr.size());
      for (size_t i = 0; i < qr.size(); ++i) CHECK(std::fabs(qg[i] - qr[i]) < 1e-5f);
    }
  }
  // Couple proposal noise to the target by token ID, not by the candidate rank.
  for (uint64_t seed = 0; seed < 64; ++seed) {
    const uint64_t start = 8190 + seed;
    crucible::sampling::Options opts;
    opts.temperature = seed % 2 ? 1.0 : 0.75;
    DFlashWalkKernel<<<1, 32, 0, s>>>(d_lat_ref, d_cand_ref, P, K, nullptr, float(opts.temperature),
                                      d_path, d_tok, d_qrows, seed, start);
    HIP_OK(hipDeviceSynchronize());
    const auto got = Down(d_tok, size_t(P));
    int prev = 0;
    for (int i = 0; i < P; ++i) {
      const auto ids = std::span(cand).subspan(i * K, K);
      const auto row = std::span(lat).subspan((i * K + prev) * K, K);
      const auto law = crucible::sampling::FromLogits(row, opts, ids);
      const int expected = law.KeyedSample(seed, start + i);
      CHECK(got[i] == expected);
      prev = int(std::find(ids.begin(), ids.end(), expected) - ids.begin());
    }
  }
  // H1 regression: all-NaN draft logits must sanitize missing candidate IDs instead of OOB faulting in DFlashLatticeKernel.
  {
    HIP_OK(hipMemsetAsync(d_logits, 0xFF, size_t(P) * size_t(g.unpadded_vocab) * sizeof(float), s));
    DFlashTopKChunkKernel<<<dim3(kDFlashTopKChunks, P), 256, 0, s>>>(d_logits, g.unpadded_vocab, g.unpadded_vocab, K,
                                                                      d_tmp_ids, d_tmp_vals);
    DFlashTopKMergeKernel<<<P, 256, 0, s>>>(d_tmp_ids, d_tmp_vals, K, d_cand, d_unary);
    DFlashLatticeKernel<<<dim3(K, P), 256, 0, s>>>(d_pred, d_succ, d_hproj, d_cand, d_unary, anchor, K, R,
                                                   g.final_logit_softcap, d_lat);
    DFlashWalkKernel<<<1, 32, 0, s>>>(d_lat, d_cand, P, K, nullptr, 1.0f, d_path, d_tok, d_qrows, 7, 1);
    HIP_OK(hipDeviceSynchronize());
    const auto nan_cands = Down(d_cand, cand.size());
    const auto nan_toks = Down(d_tok, size_t(P));
    for (int id : nan_cands) CHECK(id >= 0 && id < g.unpadded_vocab);
    for (int id : nan_toks) CHECK(id >= 0 && id < g.unpadded_vocab);
  }
  // Multi-slot ScatterDFlashTapsSlotsGpu + Inkling2DFlashDeviceState deferred staging/flush parity:
  // 8 slots (including nullptr skipped slots) must scatter [b, FeatureWidth] bit-for-bit, and
  // flushing 6 deferred rows in one CommitDFlashContextGpu under CRUCIBLE_EXACT=1 must match 6 serial
  // 1-row commits bit-for-bit in both KRing and VRing across all layers.
  {
    constexpr int kSlots = 8;
    const int F = g.FeatureWidth();
    std::vector<float*> dsts_vec(kSlots, nullptr);
    for (int b = 0; b < kSlots; ++b) {
      if (b == 2 || b == 5) continue;  // exercise null-slot skipping
      dsts_vec[b] = Alloc<float>(size_t(F));
      HIP_OK(hipMemsetAsync(dsts_vec[b], 0xA5, size_t(F) * sizeof(float), s));
    }
    ScatterDFlashTapsSlotsGpu(d_feats, dsts_vec, F, s);
    HIP_OK(hipDeviceSynchronize());
    for (int b = 0; b < kSlots; ++b) {
      if (!dsts_vec[b]) continue;
      const auto got = Down(dsts_vec[b], size_t(F));
      const std::vector<float> want(feats.begin() + long(size_t(b) * F), feats.begin() + long(size_t(b + 1) * F));
      CHECK(got == want);
    }

    // End-to-end deferred flush vs serial 1-row commits under CRUCIBLE_EXACT=1.
    // Note: gpu_dflash_runtime.h uses crucible::NumericsExact() -> DFlashBf16LinearKernel.
    setenv("CRUCIBLE_EXACT", "1", 1);
    Inkling2DFlashDeviceWeights dw_rt;
    dw_rt.geom = g;
    dw_rt.fc = d_fc;
    dw_rt.hidden_norm = d_hn;
    dw_rt.layers.resize(size_t(g.layers));
    for (int l = 0; l < g.layers; ++l) {
      dw_rt.layers[size_t(l)].k_proj = dl[size_t(l)].kp;
      dw_rt.layers[size_t(l)].v_proj = dl[size_t(l)].vp;
      dw_rt.layers[size_t(l)].k_norm = dl[size_t(l)].kn;
    }
    Inkling2DFlashDeviceWorkspace ws_rt(g, 32);
    Inkling2DFlashDeviceState st_deferred(g), st_serial(g);
    constexpr int kRows = 6, kPos0 = 3;
    for (int r = 0; r < kRows; ++r) {
      std::vector<float*> one_dst = {nullptr, st_deferred.EnsurePendingRow(kPos0 + r)};
      ScatterDFlashTapsSlotsGpu(d_feats + size_t(r) * F - size_t(F) * (r > 0 ? 1 : 0),
                                r > 0 ? one_dst : std::vector<float*>{st_deferred.pending_taps}, F, s);
    }
    CHECK(st_deferred.pending_count == kRows && st_deferred.pending_pos0 == kPos0);
    // Re-scatter cleanly from d_feats[0..kRows-1] into st_deferred.pending_taps rows 0..kRows-1.
    st_deferred.ClearPending();
    CHECK(st_deferred.pending_count == 0);
    for (int r = 0; r < kRows; ++r) {
      std::vector<float*> dst = {st_deferred.EnsurePendingRow(kPos0 + r)};
      ScatterDFlashTapsSlotsGpu(d_feats + size_t(r) * F, dst, F, s);
    }
    CommitDFlashContextGpu(dw_rt, st_deferred.pending_taps, st_deferred.pending_count, st_deferred.pending_pos0,
                           st_deferred, ws_rt, s);
    st_deferred.ClearPending();
    for (int r = 0; r < kRows; ++r) {
      CommitDFlashContextGpu(dw_rt, d_feats + size_t(r) * F, 1, kPos0 + r, st_serial, ws_rt, s);
    }
    HIP_OK(hipDeviceSynchronize());
    CHECK(st_deferred.end == st_serial.end && st_deferred.valid == st_serial.valid);
    const size_t ring_elems = size_t(g.sliding_window) * KV;
    for (int l = 0; l < g.layers; ++l) {
      CHECK(Down(st_deferred.KRing(l), ring_elems) == Down(st_serial.KRing(l), ring_elems));
      CHECK(Down(st_deferred.VRing(l), ring_elems) == Down(st_serial.VRing(l), ring_elems));
    }
    st_deferred.Reset();
    CHECK(st_deferred.end == 0 && st_deferred.valid == 0 && st_deferred.pending_count == 0);
    unsetenv("CRUCIBLE_EXACT");
  }
  // Batched Multi-Stream DFlash2 parity (B = 4 and B = 8): ProposeDFlashBatchGpu + CommitDFlashContextBatchGpu
  // with mixed positions across ring wraps, mixed greedy/sampled temperatures, and mixed max_tokens vs serial.
  {
    Inkling2DFlashDeviceWeights dw_b;
    dw_b.geom = g;
    dw_b.fc = d_fc;
    dw_b.hidden_norm = d_hn;
    dw_b.norm = d_norm;
    dw_b.sel_hidden_proj = Up(w.sel_hidden_proj);
    dw_b.sel_pred = d_pred;
    dw_b.sel_succ = d_succ;
    dw_b.layers.resize(size_t(g.layers));
    for (int l = 0; l < g.layers; ++l) {
      auto& L = dw_b.layers[size_t(l)];
      L.attn_conv_base = dl[size_t(l)].acb;
      L.attn_conv_proj = dl[size_t(l)].acp;
      L.input_norm = dl[size_t(l)].inn;
      L.down_proj = dl[size_t(l)].down;
      L.gate_proj = dl[size_t(l)].gate;
      L.up_proj = dl[size_t(l)].up;
      L.mlp_conv_base = dl[size_t(l)].mcb;
      L.mlp_conv_proj = dl[size_t(l)].mcp;
      L.post_attn_norm = dl[size_t(l)].pan;
      L.k_norm = dl[size_t(l)].kn;
      L.k_proj = dl[size_t(l)].kp;
      L.o_proj = dl[size_t(l)].op;
      L.q_norm = dl[size_t(l)].qn;
      L.q_proj = dl[size_t(l)].qp;
      L.v_proj = dl[size_t(l)].vp;
    }
    std::vector<float> dense_emb(size_t(g.vocab) * D);
    for (auto& v : dense_emb) v = DFlashRoundBf16(rng.Next() * 0.25f);
    std::vector<float> emb_norm(D, 1.0f);
    DFlashTargetHead th{};
    th.quant_embed = false;
    th.dense_embed = Up(dense_emb);
    th.embed_norm = Up(emb_norm);
    th.eps = g.rms_norm_eps;
    th.unembed = head;

    const int F = g.FeatureWidth();
    constexpr int kB = 8;
    constexpr int kKvRows = 8;
    std::vector<float> batch_taps(size_t(kB * kKvRows) * F);
    for (auto& v : batch_taps) v = rng.Next() * 0.5f;
    float* d_btaps = Up(batch_taps);

    Inkling2DFlashDeviceWorkspace ws_batch(g, 256, kB);
    Inkling2DFlashDeviceWorkspace ws_ser(g, 256, 1);
    std::vector<std::unique_ptr<Inkling2DFlashDeviceState>> st_b, st_s;
    for (int b = 0; b < kB; ++b) {
      st_b.push_back(std::make_unique<Inkling2DFlashDeviceState>(g));
      st_s.push_back(std::make_unique<Inkling2DFlashDeviceState>(g));
    }

    // Warm each slot to a distinct starting position (crossing sliding_window = 16).
    const int init_lens[kB] = {3, 7, 15, 16, 18, 20, 4, 17};
    for (int b = 0; b < kB; ++b) {
      CommitDFlashContextGpu(dw_b, d_feats, init_lens[b], 0, *st_b[b], ws_ser, s);
      CommitDFlashContextGpu(dw_b, d_feats, init_lens[b], 0, *st_s[b], ws_ser, s);
    }

    // Batched commit of varying accepted row counts (1..7) per slot vs serial commits.
    const int keep_counts[kB] = {2, 5, 7, 1, 4, 6, 3, 5};
    const PackedVerifyRows packed(std::array{3, 5, 8, 1, 4, 7, 3, 6});
    std::vector<DFlashBatchCommitReq> creqs;
    for (int b = 0; b < kB; ++b) {
      creqs.push_back({st_b[b].get(), packed.Base(b), init_lens[b], keep_counts[b]});
      CommitDFlashContextGpu(dw_b, d_btaps + size_t(packed.Base(b)) * F, keep_counts[b], init_lens[b], *st_s[b], ws_ser, s);
    }
    CommitDFlashContextBatchGpu(dw_b, d_btaps, creqs, ws_batch, s);
    HIP_OK(hipDeviceSynchronize());
    const size_t ring_elems = size_t(g.sliding_window) * KV;
    int batch_ring_bad = 0;
    for (int b = 0; b < kB; ++b) {
      CHECK(st_b[b]->end == st_s[b]->end && st_b[b]->valid == st_s[b]->valid);
      for (int l = 0; l < g.layers; ++l) {
        const auto kb = Down(st_b[b]->KRing(l), ring_elems), ks = Down(st_s[b]->KRing(l), ring_elems);
        const auto vb = Down(st_b[b]->VRing(l), ring_elems), vs = Down(st_s[b]->VRing(l), ring_elems);
        for (size_t i = 0; i < ring_elems; ++i) {
          if (std::abs(int(kb[i]) - int(ks[i])) > 1 || std::abs(int(vb[i]) - int(vs[i])) > 1) ++batch_ring_bad;
        }
      }
    }
    CHECK(batch_ring_bad <= int(0.01 * double(kB * g.layers) * ring_elems));

    // Batched proposal (B = 4 and B = 8) with mixed greedy/sampled temperatures & seeds vs serial.
    for (int sub_b : {4, 8}) {
      std::vector<DFlashBatchSlotReq> preqs;
      for (int b = 0; b < sub_b; ++b) {
        DFlashBatchSlotReq rq{};
        rq.state = st_s[b].get();  // identical rings to isolate ProposeDFlashBatchGpu parity
        rq.anchor_token = 17 + b * 31;
        rq.pos = init_lens[b] + keep_counts[b];
        rq.temperature = (b % 3 == 0) ? 0.0f : ((b % 3 == 1) ? 1.0f : 0.75f);
        rq.seed = 1000u + uint64_t(b);
        rq.max_tokens = 3 + (b % 5);
        preqs.push_back(rq);
      }
      const auto batch_props = ProposeDFlashBatchGpu(dw_b, th, nullptr, preqs, ws_batch, s);
      CHECK(int(batch_props.size()) == sub_b);
      DFlashConfidence confidence{};
      CHECK(ProposeDFlashBatchGpu(dw_b, th, nullptr, preqs, ws_batch, s, &confidence) == batch_props);
      const auto lattice = Down(ws_batch.lattice, size_t(sub_b * P * K * K));
      const auto ranks = Down(ws_batch.path, size_t(sub_b * P));
      const auto candidates = Down(ws_batch.cand, size_t(sub_b * P * K));
      for (int b = 0; b < sub_b; ++b) {
        for (int t = 0; t < preqs[b].max_tokens; ++t) {
          const int i = b * P + t, rank = ranks[i];
          CHECK(candidates[i * K + rank] == batch_props[b][t]);
          const float* row = lattice.data() + (i * K + (t ? ranks[i - 1] : 0)) * K;
          const float temp = preqs[b].temperature > 0 ? preqs[b].temperature : 1.f;
          double sum = 0;
          for (int j = 0; j < K; ++j) sum += std::exp(double(row[j] - row[rank]) / temp);
          CHECK(std::abs(confidence[i] - 1 / sum) < 1e-5);
        }
        DFlashProposeOptions opt;
        opt.temperature = preqs[b].temperature;
        opt.seed = preqs[b].seed;
        opt.max_tokens = preqs[b].max_tokens;
        const auto ser_prop =
            ProposeDFlashBlockGpu(dw_b, th, nullptr, *preqs[b].state, ws_ser, preqs[b].anchor_token, preqs[b].pos, opt, s);
        CHECK(batch_props[b] == ser_prop);
      }
    }

    // Large-vocab register-cached DFlashTopKChunkKernel parity (n = 100480 across all 32 chunks).
    constexpr int kBigVocab = 100480;
    std::vector<float> big_logits(kBigVocab);
    for (int i = 0; i < kBigVocab; ++i) big_logits[size_t(i)] = rng.Next() * 10.0f;
    // Plant deterministic distinct top-K spikes across different chunks & register cache slots.
    for (int j = 0; j < K; ++j) big_logits[size_t((j * 6131 + 17) % kBigVocab)] = 50.0f - float(j) * 0.5f;
    float* d_big = Up(big_logits);
    int* d_btmp_i = Alloc<int>(size_t(kDFlashTopKChunks) * K);
    float* d_btmp_v = Alloc<float>(size_t(kDFlashTopKChunks) * K);
    int* d_bcand = Alloc<int>(size_t(K));
    float* d_bunary = Alloc<float>(size_t(K));
    DFlashTopKChunkKernel<<<dim3(kDFlashTopKChunks, 1), 256, 0, s>>>(d_big, kBigVocab, kBigVocab, K, d_btmp_i, d_btmp_v);
    DFlashTopKMergeKernel<<<1, 256, 0, s>>>(d_btmp_i, d_btmp_v, K, d_bcand, d_bunary);
    HIP_OK(hipDeviceSynchronize());
    const auto got_big_c = Down(d_bcand, size_t(K));
    for (int j = 0; j < K; ++j) {
      CHECK(got_big_c[size_t(j)] == (j * 6131 + 17) % kBigVocab);
    }

    // Ties and repeated winners of one thread: value descending, then ID ascending, as in a host sort. The two sizes
    // take the register path and the direct path.
    for (int vocab : {kBigVocab, 220000}) for (int levels : {1, 3, 1000}) {
      std::vector<float> tied(static_cast<size_t>(vocab));
      for (float& v : tied) v = std::floor(rng.Next() * float(levels));
      for (int j = 0; j < 5; ++j) tied[size_t(256 * j + 7)] = 2000.0f - float(j / 2);
      std::vector<int> order(tied.size());
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
        return tied[size_t(a)] > tied[size_t(b)] || (tied[size_t(a)] == tied[size_t(b)] && a < b);
      });
      float* d_tied = Up(tied);
      DFlashTopKChunkKernel<<<dim3(kDFlashTopKChunks, 1), 256, 0, s>>>(d_tied, vocab, vocab, K, d_btmp_i, d_btmp_v);
      DFlashTopKMergeKernel<<<1, 256, 0, s>>>(d_btmp_i, d_btmp_v, K, d_bcand, d_bunary);
      HIP_OK(hipDeviceSynchronize());
      const auto ids = Down(d_bcand, size_t(K));
      const auto values = Down(d_bunary, size_t(K));
      for (size_t j = 0; j < size_t(K); ++j) CHECK(ids[j] == order[j] && values[j] == tied[size_t(order[j])]);
    }

    // Direct 0-ULP bitwise parity: cooperative row+GQA DFlashBlockAttn vs single-warp baseline at Mini shape.
    {
      constexpr int qh = 32, kvh = 8, max_hd = 128, max_bk = 11, win = 256, max_B = 4;
      constexpr int max_q = qh * max_hd, max_kv = kvh * max_hd;
      std::vector<float> h_q(size_t(max_B * max_bk) * max_q), h_kb(size_t(max_B * max_bk) * max_kv),
          h_vb(size_t(max_B * max_bk) * max_kv);
      for (auto& x : h_q) x = DFlashRoundBf16(rng.Next() * 0.4f);
      for (auto& x : h_kb) x = DFlashRoundBf16(rng.Next() * 0.4f);
      for (auto& x : h_vb) x = DFlashRoundBf16(rng.Next() * 0.4f);
      float* dq = Up(h_q);
      float* dkb = Up(h_kb);
      float* dvb = Up(h_vb);
      float* d_ref = Alloc<float>(h_q.size());
      float* d_got = Alloc<float>(h_q.size());
      DFlashBatchRings8 rings{};
      DFlashBatchMeta8 meta{};
      for (int b = 0; b < max_B; ++b) {
        auto rk = RandBf16(size_t(win) * max_kv, rng, 0.4f);
        auto rv = RandBf16(size_t(win) * max_kv, rng, 0.4f);
        rings.k[b] = Up(rk);
        rings.v[b] = Up(rv);
        meta.pos[b] = (b == 0) ? 0 : (b == 1 ? 17 : (b == 2 ? win : win + 73));
        meta.ctx_rows[b] = std::min(meta.pos[b], win);
      }
      // Single-slot parity for rows % 8 != 0 (bk = 5, 11) and bk = 8 across all ring states.
      for (int hd : {32, 64, 96, 128}) for (int bk : {5, 8, 11}) {
        const int q_dim = qh * hd, kv_dim = kvh * hd;
        for (int b = 0; b < max_B; ++b) {
          DFlashBlockAttnKernel<<<dim3(qh, bk), 32, 0, s>>>(
              dq + size_t(b * bk) * q_dim, rings.k[b], rings.v[b], dkb + size_t(b * bk) * kv_dim,
              dvb + size_t(b * bk) * kv_dim, qh, kvh, hd, bk, win, meta.pos[b], meta.ctx_rows[b], d_ref);
          LaunchDFlashBlockAttn(
              dq + size_t(b * bk) * q_dim, rings.k[b], rings.v[b], dkb + size_t(b * bk) * kv_dim,
              dvb + size_t(b * bk) * kv_dim, qh, kvh, hd, bk, win, meta.pos[b], meta.ctx_rows[b], d_got, s);
          HIP_OK(hipDeviceSynchronize());
          const auto vr = Down(d_ref, size_t(bk) * q_dim), vg = Down(d_got, size_t(bk) * q_dim);
          CHECK(std::memcmp(vr.data(), vg.data(), vr.size() * sizeof(float)) == 0);
        }
        // Batched parity for one and four streams.
        for (int B : {1, 4}) {
          const size_t elems = size_t(B * bk) * q_dim;
          DFlashBlockAttnBatchKernel<<<dim3(qh, B * bk), 32, 0, s>>>(
              dq, rings, dkb, dvb, qh, kvh, hd, bk, win, meta, d_ref);
          LaunchDFlashBlockAttnBatch(dq, rings, dkb, dvb, qh, kvh, hd, bk, B, win, meta, d_got, s);
          HIP_OK(hipDeviceSynchronize());
          const auto br = Down(d_ref, elems), bg = Down(d_got, elems);
          CHECK(std::memcmp(br.data(), bg.data(), elems * sizeof(float)) == 0);
        }
      }
      std::printf("PASS: DFlashBlockAttn cooperative row+GQA 0-ULP parity (32 heads, head_dim=32..128, bk=5,8,11, B=1,4)\n");
    }
    // One query head per KV head, and a short context at a wrapped ring position.
    {
      constexpr int heads = 8, hd = 128, bk = 8, win = 256, dim = heads * hd;
      auto rows = [&](size_t n) {
        std::vector<float> v(n * dim);
        for (auto& x : v) x = DFlashRoundBf16(rng.Next() * 0.4f);
        return Up(v);
      };
      const float *dq = rows(bk), *dkb = rows(bk), *dvb = rows(bk);
      const uint16_t* rk = Up(RandBf16(size_t(win) * dim, rng, 0.4f));
      const uint16_t* rv = Up(RandBf16(size_t(win) * dim, rng, 0.4f));
      float *d_ref = Alloc<float>(size_t(bk) * dim), *d_got = Alloc<float>(size_t(bk) * dim);
      for (auto [pos, ctx] : {std::pair{40, 40}, std::pair{300, 5}, std::pair{300, 17}, std::pair{700, 256}}) {
        DFlashBlockAttnKernel<<<dim3(heads, bk), 32, 0, s>>>(dq, rk, rv, dkb, dvb, heads, heads, hd, bk, win, pos, ctx,
                                                            d_ref);
        LaunchDFlashBlockAttn(dq, rk, rv, dkb, dvb, heads, heads, hd, bk, win, pos, ctx, d_got, s);
        HIP_OK(hipDeviceSynchronize());
        const auto vr = Down(d_ref, size_t(bk) * dim), vg = Down(d_got, size_t(bk) * dim);
        CHECK(std::memcmp(vr.data(), vg.data(), vr.size() * sizeof(float)) == 0);
      }
      std::printf("PASS: DFlashBlockAttn 0-ULP parity (one query head per KV head, short contexts)\n");
    }
    // The shared-read projection against the row-by-row kernel, at the context width and at row and column tails.
    {
      constexpr int max_in = 9216, max_out = 2304, max_rows = 67;
      std::vector<float> h_x(size_t(max_rows) * max_in);
      for (auto& x : h_x) x = rng.Next() * 0.7f;
      const float* dx = Up(h_x);
      const uint16_t* dw = Up(RandBf16(size_t(max_out) * max_in, rng, 0.1f));
      float* d_ref = Alloc<float>(size_t(max_rows) * max_out);
      float* d_got = Alloc<float>(size_t(max_rows + 1) * max_out);
      for (auto [in, out] : {std::pair{9216, 2304}, std::pair{2304, 1000}, std::pair{264, 17}, std::pair{40, 5}}) {
        for (int n : {1, 2, 5, 8, 9, 20, 32, 33, 48, max_rows}) {
          HIP_OK(hipMemset(d_got, 0xff, size_t(n + 1) * out * sizeof(float)));
          for (int r = 0; r < n; r += kDFlashLinRows) {
            DFlashBf16LinearKernel<<<(out + 7) / 8, 256, 0, s>>>(dx + size_t(r) * in, std::min(kDFlashLinRows, n - r), dw,
                                                               out, in, d_ref + size_t(r) * out, out);
          }
          LaunchDFlashLinear(dx, n, dw, out, in, d_got, s, false);
          HIP_OK(hipDeviceSynchronize());
          const auto vr = Down(d_ref, size_t(n) * out), vg = Down(d_got, size_t(n + 1) * out);
          CHECK(std::memcmp(vr.data(), vg.data(), vr.size() * sizeof(float)) == 0);
          // The row after the last one keeps its fill pattern.
          const std::vector<uint32_t> guard(size_t(out), 0xffffffffu);
          CHECK(std::memcmp(vg.data() + size_t(n) * out, guard.data(), guard.size() * sizeof(uint32_t)) == 0);
        }
      }
      std::printf("PASS: DFlashBf16LinearSharedKernel 0-ULP parity (rows=2..67, in=40..9216)\n");
    }
    std::printf("PASS: Batched DFlash2 (B=4,8 commit+propose) and 100K register-cached TopK parity\n");
  }
  for (void* p : g_allocs) HIP_OK(hipFree(p));
  if (g_fail) {
    std::fprintf(stderr, "%d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("inkling2_dflash_gpu_test: all checks passed\n");
  return 0;
}
