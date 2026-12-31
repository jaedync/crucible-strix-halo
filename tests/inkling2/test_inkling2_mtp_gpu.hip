// End-to-end gfx1151 GPU parity test for the Inkling 2 Mini DSpark MTP drafter.
// Compares WarmMtpContextGpu + ProposeMtpBlockGpu (engine/model/inkling2/gpu_mtp_kernels.h)
// against the verified Phase 3A host FP32 oracle (engine/model/inkling2/mtp_cpu_forward.h):
//   1. Bulk prefill warm (T = 10 > sliding_window = 6) vs incremental R = 1 warm parity (SWA wrap + full layer 1)
//   2. ProposeMtpBlockGpu vs ProposeMtpBlock exact draft tokens, step_logits (<= 1e-4), final_rnn_state (<= 1e-4)
//   3. Non-mutation guarantee on Inkling2MtpDeviceState during ProposeMtpBlockGpu
//   4. Anchor-token Markov dependency (changing anchor_token_id alters RNN state and draft outputs)
//   5. Fail-closed validation (anchor OOB, context overflow, geometry mismatch, null pointers)
#include "../../engine/model/inkling2/gpu_mtp_kernels.h"
#include "../../engine/model/inkling2/mtp_cpu_forward.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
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

static Inkling2MtpWeights BuildSyntheticMtpWeights(const Inkling2MtpGeometry& g) {
  std::mt19937 rng(20261208u);
  std::uniform_real_distribution<float> dist(-0.12f, 0.12f);
  std::uniform_real_distribution<float> norm_dist(0.8f, 1.2f);
  auto fill = [&](size_t n, bool norm = false) {
    std::vector<float> v(n);
    for (float& x : v) x = norm ? norm_dist(rng) : dist(rng);
    return v;
  };

  const size_t d = size_t(g.hidden);
  const size_t q_dim = size_t(g.q_heads * g.head_dim);
  const size_t kv_dim = size_t(g.kv_heads * g.head_dim);
  const size_t inter = size_t(g.intermediate);
  const size_t r = size_t(g.markov_rank);

  Inkling2MtpWeights w;
  w.geom = g;
  w.fuse_weight = fill(size_t(g.layers + 1) * size_t(g.num_taps));
  w.mask_embed = fill(d);
  w.final_norm = fill(d, true);
  w.markov_dflare_norm = fill(d, true);
  w.markov_w1 = fill(size_t(g.vocab) * r);
  w.rnn_proj_w = fill(size_t(g.RnnProjOutDim()) * size_t(g.RnnProjInDim()));
  w.rnn_proj_b = fill(size_t(g.RnnProjOutDim()));
  w.hidden_out_w = fill(d * r);
  w.hidden_out_b = fill(d);

  w.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    auto& lw = w.layers[size_t(l)];
    lw.input_layernorm = fill(d, true);
    lw.dflare_norm = fill(d, true);
    lw.post_attention_layernorm = fill(d, true);
    lw.q_norm = fill(size_t(g.head_dim), true);
    lw.k_norm = fill(size_t(g.head_dim), true);
    lw.k_norm_ctx = fill(size_t(g.head_dim), true);
    lw.q_proj = fill(q_dim * d);
    lw.k_proj = fill(kv_dim * d);
    lw.v_proj = fill(kv_dim * d);
    lw.o_proj = fill(d * q_dim);
    lw.k_proj_ctx = fill(kv_dim * d);
    lw.v_proj_ctx = fill(kv_dim * d);
    lw.gate_proj = fill(inter * d);
    lw.up_proj = fill(inter * d);
    lw.down_proj = fill(d * inter);
  }
  return w;
}

static void CheckRollback(KvFormat format) {
  const auto& g = kInkling2Tiny;
  const KvFormat other_format = format == KvFormat::kBf16 ? KvFormat::kF32 : KvFormat::kBf16;
  Inkling2DeviceState state(g, 32, format), other(g, 32, format), mixed(g, 32, other_format);
  Inkling2DeviceRollbackBuffer journal(g, 9, format);
  bool rejected = false;
  try {
    journal.Capture(mixed, 1);  // A journal of one format must not copy rows of the other one.
  } catch (const std::exception&) {
    rejected = true;
  }
  assert(rejected);
  for (int start : {0, g.sliding_window - 1, 2 * g.sliding_window + 1}) {
    for (int rows : {1, 3, 9}) {
      state.pos = start;
      const size_t row_bytes = size_t(g.kv_heads) * g.head_dim * KvElemBytes(format);
      std::vector<unsigned char> original(state.kv_pool_bytes), restored(state.kv_pool_bytes);
      for (size_t i = 0; i < original.size(); ++i) original[i] = static_cast<unsigned char>(i * 17 + i / 127);
      HIP_OK(hipMemcpy(state.kv_arena.base, original.data(), original.size(), hipMemcpyHostToDevice));
      HIP_OK(hipMemset(state.conv_arena.base, 42, state.conv_pool_bytes));
      journal.Capture(state, rows);
      for (auto& slot : state.kv) {
        if (!slot.is_sliding) continue;
        for (int i = 0; i < rows; ++i) {
          const size_t off = size_t((start + i) % slot.capacity) * row_bytes;
          HIP_OK(hipMemset(slot.k + off, 7, row_bytes));
          HIP_OK(hipMemset(slot.v + off, 8, row_bytes));
        }
      }
      HIP_OK(hipMemset(state.conv_arena.base, 9, state.conv_pool_bytes));
      state.pos += rows;
      other.pos = state.pos;
      AssertThrows<std::logic_error>([&] { journal.RestorePreVerify(other); });
      state.kv_format = other_format;
      AssertThrows<std::logic_error>([&] { journal.RestorePreVerify(state); });
      state.kv_format = format;
      journal.RestorePreVerify(state);
      assert(state.pos == start);
      HIP_OK(hipMemcpy(restored.data(), state.kv_arena.base, restored.size(), hipMemcpyDeviceToHost));
      assert(original == restored);
      restored.resize(state.conv_pool_bytes);
      HIP_OK(hipMemcpy(restored.data(), state.conv_arena.base, restored.size(), hipMemcpyDeviceToHost));
      assert(std::all_of(restored.begin(), restored.end(), [](auto x) { return x == 42; }));
      state.pos += rows;
      AssertThrows<std::logic_error>([&] { journal.RestorePreVerify(state); });
    }
  }
  state.pos = 31;
  AssertThrows<std::out_of_range>([&] { journal.Capture(state, 2); });
}


static void TestMtpBidirGqaSharedBitExact() {
  constexpr int kv_heads = 8, hd = 128, max_q_heads = 24, max_b = 8, win = 64, cap = 128;
  constexpr int kv_dim = kv_heads * hd;
  std::mt19937 rng(20261230u);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  auto mk = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  const auto h_q = mk(size_t(max_b) * max_q_heads * hd);
  const auto h_kk = mk(size_t(cap) * kv_dim);
  const auto h_kv = mk(size_t(cap) * kv_dim);
  const auto h_ks = mk(size_t(max_b) * kv_dim);
  const auto h_vs = mk(size_t(max_b) * kv_dim);
  const size_t part_elems = size_t(kMtpAttnSplits) * max_b * max_q_heads * (hd + 2);
  float *dq = nullptr, *dkk = nullptr, *dkv = nullptr, *dks = nullptr, *dvs = nullptr;
  float *d_ref = nullptr, *d_got = nullptr, *d_part = nullptr;
  HIP_OK(hipMalloc(&dq, h_q.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dkk, h_kk.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dkv, h_kv.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dks, h_ks.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dvs, h_vs.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_ref, h_q.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_got, h_q.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_part, part_elems * sizeof(float)));
  HIP_OK(hipMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dkk, h_kk.data(), h_kk.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dkv, h_kv.data(), h_kv.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dks, h_ks.data(), h_ks.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dvs, h_vs.data(), h_vs.size() * sizeof(float), hipMemcpyHostToDevice));

  for (int gqa : {2, 3}) {
    const int q_heads = kv_heads * gqa;
    for (int b : {3, 5, 8}) {
      const size_t elems = size_t(b) * q_heads * hd;
      std::vector<uint32_t> ref_bits(elems), got_bits(elems);
      for (bool is_local : {false, true}) {
        for (int pos : {0, 5, 19, 64, 120}) {
          InklingMtpBidirGqaKernel<<<dim3(q_heads, b), 256>>>(
              dq, dkk, dkv, dks, dvs, b, pos, q_heads, kv_heads, hd, win, is_local ? win : cap, is_local, d_ref);
          LaunchInklingMtpBidirGqa(
              dq, dkk, dkv, dks, dvs, b, pos, q_heads, kv_heads, hd, win, is_local ? win : cap, is_local, d_part, d_got, nullptr);
          HIP_OK(hipDeviceSynchronize());
          HIP_OK(hipMemcpy(ref_bits.data(), d_ref, elems * sizeof(uint32_t), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(got_bits.data(), d_got, elems * sizeof(uint32_t), hipMemcpyDeviceToHost));
          if (ref_bits != got_bits) {
            size_t first_bad = 0;
            for (; first_bad < elems; ++first_bad) if (ref_bits[first_bad] != got_bits[first_bad]) break;
            float rf, gf;
            std::memcpy(&rf, &ref_bits[first_bad], 4);
            std::memcpy(&gf, &got_bits[first_bad], 4);
            std::fprintf(stderr, "MTP GQA diff gqa=%d b=%d is_local=%d pos=%d idx=%zu ref=%a got=%a abs=%.3e\n",
                         gqa, b, int(is_local), pos, first_bad, double(rf), double(gf), double(std::fabs(rf - gf)));
            assert(ref_bits == got_bits);
          }
        }
      }
    }
  }
  for (float* p : {dq, dkk, dkv, dks, dvs, d_ref, d_got, d_part}) HIP_OK(hipFree(p));
  std::printf("PASS: InklingMtpBidirGqaShared 0-ULP bit-exact parity (gqa=2,3 kv=8 hd=128 b=3,5,8)\n");
}

int main() {
  CheckRollback(KvFormat::kF32);
  CheckRollback(KvFormat::kBf16);
  const auto& g = kInkling2TinyMtp;
  const Inkling2MtpWeights w = BuildSyntheticMtpWeights(g);
  const Inkling2MtpDeviceWeights dw = UploadInkling2MtpDenseWeights(w);

  std::mt19937 rng(777u);
  std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
  std::vector<float> embed_w(size_t(g.vocab) * size_t(g.hidden));
  std::vector<float> unembed_w(size_t(g.unpadded_vocab) * size_t(g.hidden));
  for (float& x : embed_w) x = dist(rng);
  for (float& x : unembed_w) x = dist(rng);

  DeviceArena aux_arena(Align256(embed_w.size() * sizeof(float)) + Align256(unembed_w.size() * sizeof(float)));
  const float* d_embed = aux_arena.UploadVector(embed_w);
  const float* d_unembed = aux_arena.UploadVector(unembed_w);

  Inkling2LinearRef unembed_ref;
  unembed_ref.in_dim = g.hidden;
  unembed_ref.out_dim = g.unpadded_vocab;
  unembed_ref.dense_w = d_unembed;

  const float softcap = 30.0f;
  auto cpu_embed = [&](int tok) {
    return std::vector<float>(embed_w.data() + size_t(tok) * size_t(g.hidden),
                              embed_w.data() + size_t(tok + 1) * size_t(g.hidden));
  };
  auto cpu_unembed = [&](const std::vector<float>& h) {
    std::vector<float> logits(size_t(g.unpadded_vocab), 0.0f);
    for (int v = 0; v < g.unpadded_vocab; ++v) {
      float acc = 0.0f;
      const float* row = unembed_w.data() + size_t(v) * size_t(g.hidden);
      for (int c = 0; c < g.hidden; ++c) acc += h[size_t(c)] * row[c];
      logits[size_t(v)] = softcap * std::tanh(acc / softcap);
    }
    return logits;
  };

  // Warm T = 10 tokens (> sliding_window = 6) to test SWA ring wrap on local layers [0, 2] + full layer 1.
  const int n_tok = 10;
  std::vector<float> taps(size_t(n_tok) * size_t(g.num_taps) * size_t(g.hidden));
  for (float& x : taps) x = dist(rng);

  // CPU oracle warm + propose.
  Inkling2MtpState cpu_st(g, /*max_ctx=*/32);
  WarmMtpContext(w, taps.data(), n_tok, &cpu_st);
  const MtpProposal p_cpu = ProposeMtpBlock(w, cpu_st, /*anchor_token_id=*/5, cpu_embed, cpu_unembed);

  // GPU bulk warm (chunked with max_warm_tokens = 4 to exercise chunk boundaries too) + propose.
  Inkling2MtpDeviceState gpu_bulk(g, /*max_ctx=*/32);
  Inkling2MtpDeviceWorkspace gpu_ws(g, /*max_warm_tokens=*/4);
  WarmMtpContextGpu(dw, taps.data(), n_tok, gpu_bulk, gpu_ws);
  assert(gpu_bulk.pos == n_tok);

  const MtpProposal p_gpu_bulk = ProposeMtpBlockGpu(
      dw, gpu_bulk, /*anchor_token_id=*/5, d_embed + size_t(5) * size_t(g.hidden), unembed_ref, softcap, gpu_ws);
  // Propose must NOT mutate state.
  assert(gpu_bulk.pos == n_tok);

  // GPU incremental R = 1 warm + propose.
  Inkling2MtpDeviceState gpu_inc(g, /*max_ctx=*/32);
  const size_t tok_stride = size_t(g.num_taps) * size_t(g.hidden);
  for (int t = 0; t < n_tok; ++t) {
    WarmMtpContextGpu(dw, taps.data() + size_t(t) * tok_stride, 1, gpu_inc, gpu_ws);
  }
  assert(gpu_inc.pos == n_tok);
  const MtpProposal p_gpu_inc = ProposeMtpBlockGpu(
      dw, gpu_inc, /*anchor_token_id=*/5, d_embed + size_t(5) * size_t(g.hidden), unembed_ref, softcap, gpu_ws);

  // A shorter request still uses the full bidirectional block, but only the requested Markov prefix.
  for (int depth = 1; depth < g.block_size; ++depth) {
    const auto prefix = ProposeMtpBlockGpu(dw, gpu_bulk, 5, d_embed + 5 * g.hidden,
                                           unembed_ref, softcap, gpu_ws, nullptr, false, nullptr, depth);
    assert(prefix.step_logits.empty());
    assert(prefix.draft_tokens.size() == size_t(depth));
    assert(std::equal(prefix.draft_tokens.begin(), prefix.draft_tokens.end(), p_gpu_bulk.draft_tokens.begin()));
  }
  Inkling2MtpDeviceState resident(g, 32);
  Inkling2MtpDeviceWorkspace tap_ws(g, n_tok);
  HIP_OK(hipMemcpy(tap_ws.taps, taps.data(), taps.size() * sizeof(float), hipMemcpyHostToDevice));
  WarmMtpContextGpu(dw, tap_ws.taps, n_tok, resident, tap_ws);
  auto from_device = ProposeMtpBlockGpu(dw, resident, 5, d_embed + 5 * g.hidden, unembed_ref, softcap, tap_ws);
  assert(from_device.step_logits == p_gpu_bulk.step_logits);
  assert(from_device.final_rnn_state == p_gpu_bulk.final_rnn_state);
  AssertThrows<std::out_of_range>([&] { WarmMtpContextGpu(dw, tap_ws.taps, n_tok + 1, resident, tap_ws); });
  assert(p_gpu_bulk.draft_tokens == p_cpu.draft_tokens);
  assert(p_gpu_inc.draft_tokens == p_cpu.draft_tokens);

  float max_logit_err_bulk = 0.0f;
  float max_logit_err_inc = 0.0f;
  for (size_t s = 0; s < p_cpu.step_logits.size(); ++s) {
    max_logit_err_bulk = std::max(max_logit_err_bulk, MaxAbsDiff(p_gpu_bulk.step_logits[s], p_cpu.step_logits[s]));
    max_logit_err_inc = std::max(max_logit_err_inc, MaxAbsDiff(p_gpu_inc.step_logits[s], p_cpu.step_logits[s]));
  }
  const float rnn_err_bulk = MaxAbsDiff(p_gpu_bulk.final_rnn_state, p_cpu.final_rnn_state);
  const float rnn_err_inc = MaxAbsDiff(p_gpu_inc.final_rnn_state, p_cpu.final_rnn_state);

  std::printf("MTP GPU parity: bulk_logit=%.3e inc_logit=%.3e bulk_rnn=%.3e inc_rnn=%.3e\n",
              max_logit_err_bulk, max_logit_err_inc, rnn_err_bulk, rnn_err_inc);
  assert(max_logit_err_bulk <= 1e-4f);
  assert(max_logit_err_inc <= 1e-4f);
  assert(rnn_err_bulk <= 1e-4f);
  assert(rnn_err_inc <= 1e-4f);

  // Anchor-token dependency check + capture_step_logits = false fast path.
  const MtpProposal p_cpu_alt = ProposeMtpBlock(w, cpu_st, /*anchor_token_id=*/9, cpu_embed, cpu_unembed);
  const MtpProposal p_gpu_alt = ProposeMtpBlockGpu(
      dw, gpu_bulk, /*anchor_token_id=*/9, d_embed + size_t(9) * size_t(g.hidden), unembed_ref, softcap, gpu_ws,
      nullptr, /*capture_step_logits=*/false);
  assert(p_gpu_alt.step_logits.empty());
  assert(p_gpu_alt.draft_tokens == p_cpu_alt.draft_tokens);
  assert(MaxAbsDiff(p_gpu_alt.final_rnn_state, p_cpu_alt.final_rnn_state) <= 1e-4f);

  // H1 + L1 regressions: padded dense unembed_ref out_dim > max_unembed_stride, out_stride < out_dim, and negative stride fail closed.
  assert(gpu_ws.max_unembed_stride >= std::max(g.vocab, g.unpadded_vocab));
  {
    Inkling2LinearRef oversized = unembed_ref;
    oversized.out_dim = gpu_ws.max_unembed_stride + 1;
    AssertThrows<std::invalid_argument>([&]() {
      (void)ProposeMtpBlockGpu(dw, gpu_bulk, 5, d_embed, oversized, softcap, gpu_ws);
    });
    AssertThrows<std::invalid_argument>([&]() {
      RunInkling2MtpLinear(unembed_ref, gpu_ws.h_eff, 1, unembed_ref.out_dim - 1, gpu_ws.logits, nullptr, nullptr);
    });
    AssertThrows<std::invalid_argument>([&]() {
      Inkling2MtpDeviceWorkspace bad_ws(g, 4, /*unembed_stride=*/-1);
      (void)bad_ws;
    });
  }

  // Fail-closed bounds checks.
  AssertThrows<std::out_of_range>([&]() {
    (void)ProposeMtpBlockGpu(dw, gpu_bulk, -1, d_embed, unembed_ref, softcap, gpu_ws);
  });
  AssertThrows<std::out_of_range>([&]() {
    (void)ProposeMtpBlockGpu(dw, gpu_bulk, g.vocab, d_embed, unembed_ref, softcap, gpu_ws);
  });
  AssertThrows<std::invalid_argument>([&]() {
    (void)ProposeMtpBlockGpu(dw, gpu_bulk, 5, nullptr, unembed_ref, softcap, gpu_ws);
  });
  Inkling2MtpDeviceState tiny_st(g, /*max_ctx=*/4);
  AssertThrows<std::out_of_range>([&]() { WarmMtpContextGpu(dw, taps.data(), 5, tiny_st, gpu_ws); });
  WarmMtpContextGpu(dw, taps.data(), 1, tiny_st, gpu_ws);
  AssertThrows<std::out_of_range>([&]() {
    (void)ProposeMtpBlockGpu(dw, tiny_st, 5, d_embed, unembed_ref, softcap, gpu_ws);
  });

  TestMtpBidirGqaSharedBitExact();
  std::printf("PASS: test_inkling2_mtp_gpu\n");
  return 0;
}
