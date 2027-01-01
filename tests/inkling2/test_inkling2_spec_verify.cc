// Host C++20 ASan+UBSan property & differential tests for Inkling 2 Mini DSpark MTP speculative decode,
// exact keyed-match verify (VerifyDraftRows), exact SWA KV + 48x4 short-conv state rollback (Inkling2RollbackLog),
// and 100% bit-exact token + state equivalence between spec=0 and spec=1..8 for greedy and seeded sampled generation.
#include "../../engine/ffi/inkling2_backend.h"
#include "../../engine/model/inkling2/cpu_forward.h"
#include "../../engine/model/inkling2/geometry.h"
#include "../../engine/model/inkling2/mtp_cpu_forward.h"
#include "../../engine/model/inkling2/mtp_geometry.h"
#include "../../engine/model/inkling2/spec_verify.h"
#include "../../engine/runtime/sampling.h"
#include "../../engine/runtime/sampling_penalty.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace crucible::inkling2;

static int g_failures = 0;

#define CHECK(cond)                                                                              \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

#define CHECK_THROWS(expr)                                                                       \
  do {                                                                                           \
    bool threw = false;                                                                          \
    try {                                                                                        \
      (void)(expr);                                                                              \
    } catch (const std::exception&) {                                                            \
      threw = true;                                                                              \
    }                                                                                            \
    if (!threw) {                                                                                \
      std::fprintf(stderr, "FAIL %s:%d: expected exception for %s\n", __FILE__, __LINE__, #expr); \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

static std::vector<float> MakeDetVec(size_t n, uint32_t seed, float scale = 0.05f) {
  std::vector<float> v(n);
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    v[i] = (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * scale;
  }
  return v;
}

static Inkling2Weights BuildTinyTargetWeights(uint32_t base_seed = 7) {
  const auto& g = kInkling2Tiny;
  Inkling2Weights w;
  w.geom = g;
  const int d = g.hidden;
  const int qd = g.q_heads * g.head_dim;
  const int kvd = g.kv_heads * g.head_dim;
  const int rd = g.q_heads * g.d_rel;

  w.embed = MakeDetVec(size_t(g.vocab) * size_t(d), base_seed + 1, 0.1f);
  w.embed_norm.assign(size_t(d), 1.0f);
  w.final_norm.assign(size_t(d), 1.0f);
  w.unembed = MakeDetVec(size_t(g.unpadded_vocab) * size_t(d), base_seed + 2, 0.1f);
  w.output_query = MakeDetVec(size_t(d), base_seed + 3, 0.05f);
  w.message_query = MakeDetVec(size_t(g.LoopLen()) * 4 * size_t(d), base_seed + 4, 0.05f);

  w.layers.resize(size_t(g.layers));
  for (int l = 0; l < g.layers; ++l) {
    auto& lw = w.layers[size_t(l)];
    lw.is_full = g.IsFullAttn(l);
    lw.is_loop = g.IsLoopLayer(l);
    const uint32_t s = base_seed + uint32_t(100 + l * 41);
    lw.mlp_query = MakeDetVec(size_t(d), s + 1);
    if (l > 0) {
      lw.attn_query = MakeDetVec(size_t(lw.is_full ? 3 * d : d), s + 2);
    }
    lw.wq = MakeDetVec(size_t(qd) * size_t(d), s + 3);
    lw.wk = MakeDetVec(size_t(kvd) * size_t(d), s + 4);
    lw.wv = MakeDetVec(size_t(kvd) * size_t(d), s + 5);
    lw.wo = MakeDetVec(size_t(d) * size_t(qd), s + 6);
    lw.gate_attn = MakeDetVec(size_t(qd) * size_t(d), s + 7);
    lw.wr = MakeDetVec(size_t(rd) * size_t(d), s + 8);
    lw.sink_proj = MakeDetVec(size_t(g.q_heads) * size_t(d), s + 9);
    lw.q_clip_s.assign(size_t(qd), 1.0f);
    lw.rel_clip_s.assign(size_t(rd), 1.0f);
    const int rel_ext = lw.is_full ? g.rel_extent : g.sliding_window;
    lw.rel_proj = MakeDetVec(size_t(g.d_rel) * size_t(rel_ext), s + 10);
    if (lw.is_full) {
      lw.k_sconv_w = MakeDetVec(size_t(g.sconv_kernel) * size_t(kvd), s + 11);
      lw.k_sconv_dyn = MakeDetVec(size_t(g.kv_heads * g.sconv_kernel) * size_t(d), s + 12);
      lw.v_sconv_w = MakeDetVec(size_t(g.sconv_kernel) * size_t(kvd), s + 13);
      lw.v_sconv_dyn = MakeDetVec(size_t(g.kv_heads * g.sconv_kernel) * size_t(d), s + 14);
      lw.q_input_norm.assign(size_t(d), 1.0f);
      lw.k_input_norm.assign(size_t(d), 1.0f);
      lw.v_input_norm.assign(size_t(d), 1.0f);
    } else {
      lw.k_sconv_w = MakeDetVec(size_t(kvd) * size_t(g.sconv_kernel), s + 11);
      lw.v_sconv_w = MakeDetVec(size_t(kvd) * size_t(g.sconv_kernel), s + 12);
      lw.input_norm.assign(size_t(d), 1.0f);
    }
    lw.post_attn_conv = MakeDetVec(size_t(d) * size_t(g.sconv_kernel), s + 15);
    lw.mlp_norm.assign(size_t(d), 1.0f);
    lw.post_mlp_conv = MakeDetVec(size_t(d) * size_t(g.sconv_kernel), s + 16);
    lw.router_w = MakeDetVec(size_t(g.n_experts) * size_t(d), s + 17);
    lw.router_bias = MakeDetVec(size_t(g.n_experts), s + 18);
    lw.gate_up = MakeDetVec(size_t(g.n_experts) * size_t(2 * g.moe_inter) * size_t(d), s + 19);
    lw.down = MakeDetVec(size_t(g.n_experts) * size_t(d) * size_t(g.moe_inter), s + 20);
    if (lw.is_loop) {
      auto make_ctrl = [&](uint32_t cs) {
        MessageGateWeights c;
        c.down = MakeDetVec(size_t(g.loop_gate_rank) * size_t(2 * d), cs);
        c.gain = MakeDetVec(size_t(d) * size_t(g.loop_gate_rank), cs + 1);
        c.forget = MakeDetVec(size_t(d) * size_t(g.loop_gate_rank), cs + 2);
        return c;
      };
      lw.ctrl_q = make_ctrl(s + 21);
      lw.ctrl_k = make_ctrl(s + 24);
      lw.ctrl_v = make_ctrl(s + 27);
      lw.ctrl_mlp = make_ctrl(s + 30);
    }
  }
  return w;
}

static Inkling2MtpWeights BuildTinyMtpWeights(int block_size, uint32_t base_seed = 900) {
  Inkling2MtpGeometry mg = kInkling2TinyMtp;
  mg.block_size = block_size;
  Inkling2MtpWeights mw;
  mw.geom = mg;
  const int d = mg.hidden;
  const int qd = mg.q_heads * mg.head_dim;
  const int kvd = mg.kv_heads * mg.head_dim;
  const int inter = mg.intermediate;
  const int r = mg.markov_rank;

  mw.fuse_weight = MakeDetVec(size_t(mg.layers + 1) * size_t(mg.num_taps), base_seed + 1, 0.2f);
  mw.mask_embed = MakeDetVec(size_t(d), base_seed + 2, 0.1f);
  mw.final_norm.assign(size_t(d), 1.0f);
  mw.layers.resize(size_t(mg.layers));
  for (int l = 0; l < mg.layers; ++l) {
    auto& lw = mw.layers[size_t(l)];
    const uint32_t s = base_seed + uint32_t(100 + l * 31);
    lw.input_layernorm.assign(size_t(d), 1.0f);
    lw.dflare_norm.assign(size_t(d), 1.0f);
    lw.post_attention_layernorm.assign(size_t(d), 1.0f);
    lw.q_norm.assign(size_t(mg.head_dim), 1.0f);
    lw.k_norm.assign(size_t(mg.head_dim), 1.0f);
    lw.k_norm_ctx.assign(size_t(mg.head_dim), 1.0f);
    lw.q_proj = MakeDetVec(size_t(qd) * size_t(d), s + 1);
    lw.k_proj = MakeDetVec(size_t(kvd) * size_t(d), s + 2);
    lw.v_proj = MakeDetVec(size_t(kvd) * size_t(d), s + 3);
    lw.o_proj = MakeDetVec(size_t(d) * size_t(qd), s + 4);
    lw.k_proj_ctx = MakeDetVec(size_t(kvd) * size_t(d), s + 5);
    lw.v_proj_ctx = MakeDetVec(size_t(kvd) * size_t(d), s + 6);
    lw.gate_proj = MakeDetVec(size_t(inter) * size_t(d), s + 7);
    lw.up_proj = MakeDetVec(size_t(inter) * size_t(d), s + 8);
    lw.down_proj = MakeDetVec(size_t(d) * size_t(inter), s + 9);
  }
  mw.markov_dflare_norm.assign(size_t(d), 1.0f);
  mw.markov_w1 = MakeDetVec(size_t(mg.vocab) * size_t(r), base_seed + 501, 0.1f);
  mw.rnn_proj_w = MakeDetVec(size_t(mg.RnnProjOutDim()) * size_t(mg.RnnProjInDim()), base_seed + 502, 0.05f);
  mw.rnn_proj_b = MakeDetVec(size_t(mg.RnnProjOutDim()), base_seed + 503, 0.02f);
  mw.hidden_out_w = MakeDetVec(size_t(d) * size_t(r), base_seed + 504, 0.05f);
  mw.hidden_out_b = MakeDetVec(size_t(d), base_seed + 505, 0.02f);
  return mw;
}

static int DrawToken(const float* row, int vocab, const crucible::sampling::Options& opts,
                     const crucible::sampling::PenaltyHistory& pen, uint64_t pos) {
  if (!opts.HostDraw()) {
    int best = 0;
    float bv = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) {
      if (row[i] > bv) {
        bv = row[i];
        best = i;
      }
    }
    return best;
  }
  return crucible::sampling::Draw(std::span<const float>(row, size_t(vocab)), opts, pen, pos);
}

static bool StatesBitEqual(const Inkling2State& a, const Inkling2State& b) {
  if (a.pos != b.pos || a.max_ctx != b.max_ctx || a.kv.size() != b.kv.size()) return false;
  for (size_t s = 0; s < a.kv.size(); ++s) {
    const AppKvCache& ka = a.kv[s];
    const AppKvCache& kb = b.kv[s];
    if (ka.is_sliding != kb.is_sliding || ka.capacity != kb.capacity || ka.kv_dim != kb.kv_dim) return false;
    if (ka.is_sliding) {
      if (ka.k != kb.k || ka.v != kb.v) return false;
    } else {
      const size_t active = size_t(a.pos) * size_t(ka.kv_dim);
      if (std::memcmp(ka.k.data(), kb.k.data(), active * sizeof(float)) != 0) return false;
      if (std::memcmp(ka.v.data(), kb.v.data(), active * sizeof(float)) != 0) return false;
    }
  }
  auto conv_eq = [](const std::vector<ConvRing>& ca, const std::vector<ConvRing>& cb) {
    if (ca.size() != cb.size()) return false;
    for (size_t i = 0; i < ca.size(); ++i) {
      if (ca[i].hist_len != cb[i].hist_len || ca[i].channels != cb[i].channels || ca[i].buf != cb[i].buf) return false;
    }
    return true;
  };
  return conv_eq(a.conv_k, b.conv_k) && conv_eq(a.conv_v, b.conv_v) && conv_eq(a.conv_attn, b.conv_attn) &&
         conv_eq(a.conv_mlp, b.conv_mlp);
}

struct GenResult {
  std::vector<int> tokens;
  Inkling2State state;
  int mtp_pos = 0;
  int64_t total_proposed = 0;
  int64_t total_accepted = 0;
};

enum class DraftMode { kRealMtp, kAllWrong, kPartialMatch, kAllMatch, kRandom };

// Runs either serial spec=0 or speculative spec=1..8 generation, optionally injecting adversarial drafts
// to exercise every accept/reject/bonus/wraparound branch.
static GenResult RunGeneration(
    const Inkling2Weights& w, const Inkling2MtpWeights& mw, const std::vector<int>& prompt, int max_tokens,
    int spec_depth, const crucible::sampling::Options& opts, const std::vector<int>& stop_ids,
    DraftMode draft_mode, const std::vector<int>* oracle_tokens = nullptr, uint32_t fuzz_seed = 1) {
  const int ctx = 64;
  const int vocab = w.geom.unpadded_vocab;
  Inkling2State st(w.geom, ctx);
  Inkling2MtpState mst(mw.geom, ctx);
  crucible::sampling::PenaltyHistory pen = crucible::sampling::RequestPenalties(prompt, opts, vocab);

  auto is_stop = [&](int tok) {
    return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
  };

  // Prefill + tap warm.
  Inkling2TapCollector prefill_taps(mw.geom, int(prompt.size()));
  auto prefill_cb = [&](int app_idx, const std::vector<float>& h) {
    prefill_taps.RecordApp(app_idx, h, 0, int(prompt.size()));
  };
  const std::vector<float> pl = ForwardTokens(w, prompt, &st, /*bf16_act_rounding=*/false, prefill_cb);
  WarmMtpContext(mw, prefill_taps.Data(), int(prompt.size()), &mst);

  GenResult out{{}, std::move(st), 0, 0, 0};
  const float* p_last = pl.data() + (prompt.size() - 1) * size_t(vocab);
  int tok0 = DrawToken(p_last, vocab, opts, pen, uint64_t(prompt.size()));
  if (pen.Active()) pen.Add(tok0);
  out.tokens.push_back(tok0);
  if (is_stop(tok0) || int(out.tokens.size()) >= max_tokens) {
    out.mtp_pos = mst.pos;
    return out;
  }

  uint32_t rng = fuzz_seed ? fuzz_seed : 1u;
  while (int(out.tokens.size()) < max_tokens) {
    const int remaining = max_tokens - int(out.tokens.size());
    if (spec_depth == 0) {
      Inkling2TapCollector t1(mw.geom, 1);
      auto cb = [&](int app_idx, const std::vector<float>& h) { t1.RecordApp(app_idx, h, 0, 1); };
      const std::vector<float> l =
          ForwardTokens(w, std::vector<int>{out.tokens.back()}, &out.state, false, cb);
      WarmMtpContext(mw, t1.Data(), 1, &mst);
      const int tok = DrawToken(l.data(), vocab, opts, pen, uint64_t(prompt.size() + out.tokens.size()));
      if (pen.Active()) pen.Add(tok);
      out.tokens.push_back(tok);
      if (is_stop(tok)) break;
    } else {
      std::vector<int> custom_drafts;
      const std::vector<int>* override_ptr = nullptr;
      if (draft_mode != DraftMode::kRealMtp && oracle_tokens != nullptr) {
        const size_t base_idx = out.tokens.size();
        custom_drafts.resize(size_t(spec_depth));
        for (int k = 0; k < spec_depth; ++k) {
          const int true_tok =
              (base_idx + size_t(k) < oracle_tokens->size()) ? (*oracle_tokens)[base_idx + size_t(k)] : 0;
          if (draft_mode == DraftMode::kAllWrong) {
            custom_drafts[size_t(k)] = (true_tok + 1) % vocab;
          } else if (draft_mode == DraftMode::kAllMatch) {
            custom_drafts[size_t(k)] = true_tok;
          } else if (draft_mode == DraftMode::kPartialMatch) {
            const int match_len = std::max(1, spec_depth / 2);
            custom_drafts[size_t(k)] = (k < match_len) ? true_tok : ((true_tok + 3) % vocab);
          } else {
            rng = rng * 1664525u + 1013904223u;
            custom_drafts[size_t(k)] = ((rng >> 24) & 1u) ? true_tok : int((rng >> 8) % uint32_t(vocab));
          }
        }
        override_ptr = &custom_drafts;
      }

      const uint64_t base_pos = uint64_t(prompt.size() + out.tokens.size());
      auto draw_row = [&](size_t row, const float* row_logits, int v) {
        return DrawToken(row_logits, v, opts, pen, base_pos + uint64_t(row));
      };
      auto add_prov = [&](int tok) {
        if (pen.Active()) pen.Add(tok);
      };
      auto rem_prov = [&](int tok) {
        if (pen.Active()) pen.Remove(tok);
      };
      const SpecVerifyResult res = SpeculativeStepCpu(
          w, &mw, out.state, &mst, out.tokens.back(), spec_depth, remaining, /*bf16_act_rounding=*/false,
          draw_row, add_prov, rem_prov, is_stop, nullptr, override_ptr);
      out.total_proposed += res.proposed;
      out.total_accepted += res.accepted_drafts;
      for (int tok : res.verified_tokens) {
        if (pen.Active()) pen.Add(tok);
        out.tokens.push_back(tok);
      }
      if (res.done) break;
    }
  }
  out.mtp_pos = mst.pos;
  return out;
}

static void TestGreedyBitExactEquivalence() {
  const Inkling2Weights w = BuildTinyTargetWeights(7);
  // block_size=9 lets spec=1..8 run real DSpark MTP proposals including 9 verify rows > sliding_window=6!
  const Inkling2MtpWeights mw9 = BuildTinyMtpWeights(/*block_size=*/9, 900);
  const Inkling2MtpWeights mw4 = BuildTinyMtpWeights(/*block_size=*/4, 950);

  const crucible::sampling::Options greedy;
  const std::vector<std::vector<int>> prompts = {
      {3, 5, 7},
      {1, 2, 4, 8, 16, 31, 9, 12},  // > sliding_window=6 before decode even starts
  };

  for (const auto& prompt : prompts) {
    const int max_tokens = 14;
    const GenResult ref = RunGeneration(w, mw9, prompt, max_tokens, /*spec_depth=*/0, greedy, {}, DraftMode::kRealMtp);
    CHECK(int(ref.tokens.size()) == max_tokens);

    for (int spec = 1; spec <= 8; ++spec) {
      // Real DSpark MTP (block_size=9 -> full depth up to 8, including SWA wraparound at spec=6,7,8).
      const GenResult real9 = RunGeneration(w, mw9, prompt, max_tokens, spec, greedy, {}, DraftMode::kRealMtp);
      CHECK(real9.tokens == ref.tokens);
      CHECK(StatesBitEqual(real9.state, ref.state));
      CHECK(real9.mtp_pos == real9.state.pos);

      // Real DSpark MTP with standard block_size=4 (spec > 3 must gracefully clamp to block_size - 1 = 3).
      const GenResult real4 = RunGeneration(w, mw4, prompt, max_tokens, spec, greedy, {}, DraftMode::kRealMtp);
      CHECK(real4.tokens == ref.tokens);
      CHECK(StatesBitEqual(real4.state, ref.state));
      CHECK(real4.mtp_pos == real4.state.pos);

      // Adversarial draft patterns: all-wrong (0 accepted, full rollback), partial-match, all-match (+bonus), random.
      for (DraftMode mode : {DraftMode::kAllWrong, DraftMode::kPartialMatch, DraftMode::kAllMatch, DraftMode::kRandom}) {
        const GenResult adv =
            RunGeneration(w, mw9, prompt, max_tokens, spec, greedy, {}, mode, &ref.tokens, uint32_t(spec * 37));
        CHECK(adv.tokens == ref.tokens);
        CHECK(StatesBitEqual(adv.state, ref.state));
        CHECK(adv.mtp_pos == adv.state.pos);
        if (mode == DraftMode::kAllWrong) CHECK(adv.total_accepted == 0);
        if (mode == DraftMode::kAllMatch) CHECK(adv.total_accepted > 0 && adv.total_accepted == adv.total_proposed);
      }
    }
  }
}

static void TestSampledBitExactEquivalencePropertySweep() {
  const Inkling2Weights w = BuildTinyTargetWeights(23);
  const Inkling2MtpWeights mw9 = BuildTinyMtpWeights(/*block_size=*/9, 1200);
  const std::vector<int> prompt = {2, 6, 11, 19, 4, 7, 13};
  const int max_tokens = 14;

  struct SampleCase {
    double temp;
    int top_k;
    double top_p;
    double min_p;
    uint64_t seed;
    double rep;
    double freq;
    double pres;
  };
  const std::vector<SampleCase> cases = {
      {0.3, 0, 1.0, 0.0, 101, 1.0, 0.0, 0.0},
      {0.8, 12, 0.95, 0.02, 202, 1.25, 0.3, 0.2},
      {1.4, 5, 0.70, 0.05, 303, 1.35, 0.4, 0.25},
      {0.9, 0, 0.90, 0.0, 404, 1.15, 0.0, 0.5},
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& c = cases[ci];
    crucible::sampling::Options opts;
    opts.temperature = c.temp;
    opts.top_k = c.top_k;
    opts.top_p = c.top_p;
    opts.min_p = c.min_p;
    opts.seed = c.seed;
    opts.repetition_penalty = c.rep;
    opts.frequency_penalty = c.freq;
    opts.presence_penalty = c.pres;

    const GenResult ref = RunGeneration(w, mw9, prompt, max_tokens, /*spec_depth=*/0, opts, {}, DraftMode::kRealMtp);
    CHECK(int(ref.tokens.size()) == max_tokens);

    for (int spec = 1; spec <= 8; ++spec) {
      const GenResult real = RunGeneration(w, mw9, prompt, max_tokens, spec, opts, {}, DraftMode::kRealMtp);
      CHECK(real.tokens == ref.tokens);
      CHECK(StatesBitEqual(real.state, ref.state));
      CHECK(real.mtp_pos == real.state.pos);

      for (DraftMode mode : {DraftMode::kAllWrong, DraftMode::kPartialMatch, DraftMode::kAllMatch, DraftMode::kRandom}) {
        const GenResult adv = RunGeneration(
            w, mw9, prompt, max_tokens, spec, opts, {}, mode, &ref.tokens, uint32_t((ci + 1) * 100 + spec));
        CHECK(adv.tokens == ref.tokens);
        CHECK(StatesBitEqual(adv.state, ref.state));
        CHECK(adv.mtp_pos == adv.state.pos);
      }
    }
  }
}

static void TestStopTokensMaxTokensAndNearCtxFallback() {
  const Inkling2Weights w = BuildTinyTargetWeights(51);
  const Inkling2MtpWeights mw9 = BuildTinyMtpWeights(/*block_size=*/9, 1500);
  const std::vector<int> prompt = {3, 5, 7};
  const crucible::sampling::Options greedy;
  const GenResult full_ref = RunGeneration(w, mw9, prompt, 12, 0, greedy, {}, DraftMode::kRealMtp);

  // Stop token at generated index 1 (row 0 of first spec step) and index 4 (mid-draft).
  for (size_t stop_idx : {size_t(1), size_t(4)}) {
    const int stop_tok = full_ref.tokens[stop_idx];
    const GenResult stop_ref = RunGeneration(w, mw9, prompt, 12, 0, greedy, {stop_tok}, DraftMode::kRealMtp);
    CHECK(stop_ref.tokens.back() == stop_tok);
    for (int spec : {1, 3, 8}) {
      for (DraftMode mode : {DraftMode::kRealMtp, DraftMode::kAllMatch, DraftMode::kAllWrong}) {
        const GenResult g = RunGeneration(w, mw9, prompt, 12, spec, greedy, {stop_tok}, mode, &stop_ref.tokens, 17);
        CHECK(g.tokens == stop_ref.tokens);
        CHECK(StatesBitEqual(g.state, stop_ref.state));
      }
    }
  }

  // Exact remaining_tokens == 1 and == 2 boundaries via VerifyDraftRows.
  const int vocab = w.geom.unpadded_vocab;
  std::vector<float> logits(4 * size_t(vocab), -1.0f);
  logits[0 * size_t(vocab) + 10] = 5.0f;
  logits[1 * size_t(vocab) + 11] = 5.0f;
  logits[2 * size_t(vocab) + 12] = 5.0f;
  logits[3 * size_t(vocab) + 13] = 5.0f;
  int eval_calls = 0;
  auto draw = [&](size_t row, const float* ptr, int v) {
    ++eval_calls;
    (void)row;
    int best = 0;
    for (int i = 1; i < v; ++i) {
      if (ptr[i] > ptr[best]) best = i;
    }
    return best;
  };
  auto noop = [](int) {};
  auto no_stop = [](int) { return false; };

  // remaining_tokens == 1 must evaluate only row 0 even when draft[0] matches.
  eval_calls = 0;
  const SpecVerifyResult r1 = VerifyDraftRows({10, 11, 12}, logits.data(), vocab, 1, draw, noop, noop, no_stop);
  CHECK(eval_calls == 1);
  CHECK(r1.verified_tokens == std::vector<int>({10}));
  CHECK(r1.accepted_drafts == 1);
  CHECK(r1.committed_rows == 1);
  CHECK(r1.done && !r1.stopped);

  // Stop token at row 0 stops immediately without calling draw on row 1.
  eval_calls = 0;
  const SpecVerifyResult rs =
      VerifyDraftRows({10, 11, 12}, logits.data(), vocab, 4, draw, noop, noop, [](int tok) { return tok == 10; });
  CHECK(eval_calls == 1);
  CHECK(rs.verified_tokens == std::vector<int>({10}));
  CHECK(rs.done && rs.stopped);

  // Near-max_ctx fallback: when target_state has only 2 slots left (< block_size=9), SpeculativeStepCpu must
  // gracefully fall back to 0 drafts (1-token forward) and succeed without throwing.
  Inkling2State tight_st(w.geom, 8);
  Inkling2MtpState tight_mst(mw9.geom, 8);
  const std::vector<int> p6 = {1, 2, 3, 4, 5, 6};
  Inkling2TapCollector t6(mw9.geom, 6);
  (void)ForwardTokens(w, p6, &tight_st, false, [&](int a, const std::vector<float>& h) { t6.RecordApp(a, h, 0, 6); });
  WarmMtpContext(mw9, t6.Data(), 6, &tight_mst);
  CHECK(tight_st.pos == 6 && tight_mst.pos == 6);
  const SpecVerifyResult near = SpeculativeStepCpu(
      w, &mw9, tight_st, &tight_mst, 7, /*spec_depth=*/4, /*remaining_tokens=*/5, false,
      [&](size_t, const float* ptr, int v) { return DrawToken(ptr, v, greedy, {}, 6); }, noop, noop, no_stop);
  CHECK(near.proposed == 0);
  CHECK(near.verified_tokens.size() == 1);
  CHECK(tight_st.pos == 7 && tight_mst.pos == 7);
}

static void TestExceptionSafetyAndBoundsChecks() {
  const int vocab = kInkling2Tiny.unpadded_vocab;
  crucible::sampling::Options opts;
  opts.repetition_penalty = 1.5;
  const std::vector<int> seed_prompt = {3, 5};
  crucible::sampling::PenaltyHistory pen = crucible::sampling::RequestPenalties(seed_prompt, opts, vocab);
  const int before_10 = pen.Count(10);

  // Row 0 matches draft 10 (adds provisional count), row 1 throws (e.g., NaN logit):
  // ProvisionalUndo must restore pen.Count(10) back to before_10!
  std::vector<float> logits(3 * size_t(vocab), 0.0f);
  bool threw = false;
  try {
    (void)VerifyDraftRows(
        {10, 11}, logits.data(), vocab, 3,
        [&](size_t row, const float*, int) -> int {
          if (row == 0) return 10;
          throw std::invalid_argument("synthetic nonfinite logit");
        },
        [&](int tok) { pen.Add(tok); },
        [&](int tok) { pen.Remove(tok); },
        [](int) { return false; });
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(pen.Count(10) == before_10);

  // Fail-closed bounds checks.
  Inkling2MtpGeometry bad_mg = kInkling2TinyMtp;
  bad_mg.block_size = 1;
  CHECK_THROWS(Inkling2TapCollector(bad_mg, 1));
  CHECK_THROWS(Inkling2TapCollector(kInkling2TinyMtp, -1));
  Inkling2TapCollector ok_tc(kInkling2TinyMtp, 2);
  CHECK_THROWS(ok_tc.RecordApp(kInkling2TinyMtp.target_layer_ids[0] - 1, std::vector<float>(1, 0.0f), 0, 1));
  CHECK_THROWS(ok_tc.RecordApp(kInkling2TinyMtp.target_layer_ids[0] - 1,
                               std::vector<float>(size_t(kInkling2TinyMtp.hidden), 0.0f), 2, 1));
  // R1-H2 regression: INT_MAX + 1 signed overflow must NOT bypass bounds check or trigger UB/OOB write.
  CHECK_THROWS(ok_tc.RecordApp(kInkling2TinyMtp.target_layer_ids[0] - 1,
                               std::vector<float>(size_t(kInkling2TinyMtp.hidden), 0.0f),
                               std::numeric_limits<int>::max(), 1));
  CHECK_THROWS(ok_tc.RecordApp(kInkling2TinyMtp.target_layer_ids[0] - 1,
                               std::vector<float>(size_t(kInkling2TinyMtp.hidden), 0.0f),
                               1, std::numeric_limits<int>::max()));

  // R1-L2 regression: SpeculativeStepCpu must reject incompatible MTP geometry before indexing target weights.
  {
    const Inkling2Weights tw = BuildTinyTargetWeights(61);
    Inkling2MtpWeights bad_mw = BuildTinyMtpWeights(4, 1600);
    bad_mw.geom.hidden = tw.geom.hidden * 2;
    Inkling2State tst(tw.geom, 16);
    Inkling2MtpState tmst(kInkling2TinyMtp, 16);
    auto dummy_d = [](size_t, const float*, int) { return 0; };
    auto noop_f = [](int) {};
    auto no_stop_f = [](int) { return false; };
    CHECK_THROWS(SpeculativeStepCpu(tw, &bad_mw, tst, &tmst, 1, 2, 4, false, dummy_d, noop_f, noop_f, no_stop_f));
  }

  Inkling2State st(kInkling2Tiny, 16);
  Inkling2RollbackLog rb;
  CHECK_THROWS(rb.CapturePreVerify(st, 0));
  CHECK_THROWS(rb.CapturePreVerify(st, kInkling2MaxSpecDrafts + 2));
  st.pos = st.max_ctx - 1;
  CHECK_THROWS(rb.CapturePreVerify(st, 2));
  st.pos = 0;
  rb.CapturePreVerify(st, 2);
  CHECK_THROWS(rb.RollbackToCommitted(st, 1));  // No convolution snapshots recorded yet.
  CHECK_THROWS(rb.RecordStep(st, 1));  // Missing step 0.
  CHECK_THROWS(rb.RecordStep(st, -1));
  CHECK_THROWS(rb.RecordStep(st, 2));
  CHECK_THROWS(rb.RollbackToCommitted(st, 0));
  CHECK_THROWS(rb.RollbackToCommitted(st, 3));

  auto dummy_draw = [](size_t, const float*, int) { return 0; };
  auto noop = [](int) {};
  auto no_stop = [](int) { return false; };
  CHECK_THROWS(VerifyDraftRows({1}, nullptr, vocab, 2, dummy_draw, noop, noop, no_stop));
  CHECK_THROWS(VerifyDraftRows({1}, logits.data(), 0, 2, dummy_draw, noop, noop, no_stop));
  CHECK_THROWS(VerifyDraftRows({1}, logits.data(), vocab, 0, dummy_draw, noop, noop, no_stop));
  CHECK_THROWS(VerifyDraftRows(std::vector<int>(size_t(kInkling2MaxSpecDrafts + 1), 1), logits.data(), vocab, 2,
                               dummy_draw, noop, noop, no_stop));
}

static void TestJournalCannotRewindAnotherSequence() {
  static_assert(!std::is_copy_constructible_v<Inkling2RollbackLog>);
  static_assert(!std::is_move_constructible_v<Inkling2RollbackLog>);
  const auto w = BuildTinyTargetWeights(71);
  Inkling2RollbackLog journal;
  for (int rows : {2, 4, kInkling2MaxSpecDrafts + 1}) {
    for (int kept = 1; kept <= rows; ++kept) {
      Inkling2State state(w.geom, rows + 2);
      journal.CapturePreVerify(state, rows);
      for (int i = 0; i < rows; ++i) {
        (void)ForwardTokens(w, {3}, &state, false);
        journal.RecordStep(state, i);
      }
      // A copy has the same position and dimensions, but belongs to another request.
      auto other = state;
      CHECK_THROWS(journal.RollbackToCommitted(other, 1));
      CHECK(StatesBitEqual(other, state));
      journal.RollbackToCommitted(state, kept);
      CHECK(state.pos == kept);
      // Reach the same position again with different tokens after a partial commit.
      for (int i = kept; i < rows; ++i) (void)ForwardTokens(w, {7}, &state, false);
      const auto before = state;
      CHECK_THROWS(journal.RollbackToCommitted(state, 1));
      CHECK(StatesBitEqual(before, state));
    }
  }
}

static void TestRoutedContinuation() {
  using namespace crucible::ffi::inkling2;
  constexpr int vocab = kInkling2Tiny.unpadded_vocab;
  auto continuation = [](int boundary) {
    return ParseInkling2ServeRequest(
        R"({"ids":[3,7,6,4,5],"max_tokens":5,"spec":3,"stop_ids":[],"penalty_prompt":1,"seed":19,)"
        R"("think_end_id":6,"tool_start_id":5,"tool_end_id":6,"in_tool_call":1,)"
        R"("tool_sampling":{"temperature":1,"presence_penalty":1.75},)"
        R"("think_moe_top_k":4,"think_moe_alpha_norm":1,"think_moe_end":)" + std::to_string(boundary) + "}",
        vocab);
  };
  CHECK_THROWS(continuation(6));
  const auto req = continuation(2);
  CHECK(req.tenant != crucible::kLocalTenant && req.tenant != continuation(5).tenant);
  const auto w = BuildTinyTargetWeights();
  const auto mtp = BuildTinyMtpWeights(4);
  auto routed = w;
  routed.geom.native_top_k = w.geom.top_k;
  routed.geom.top_k = 4;
  routed.geom.moe_alpha_norm = true;
  for (int split : {0, 2, 5}) {
    auto r = continuation(split);
    Inkling2State oracle(routed.geom, 32);
    auto expected = ForwardTokens(routed, {r.ids.begin(), r.ids.begin() + split}, &oracle);
    oracle.geom = w.geom;
    if (split < int(r.ids.size())) expected = ForwardTokens(w, {r.ids.begin() + split, r.ids.end()}, &oracle);
    expected.erase(expected.begin(), expected.end() - vocab);
    crucible::sampling::Options tool;
    tool.seed = 19;
    tool.temperature = 1;
    tool.presence_penalty = 1.75;
    const crucible::sampling::PenaltyHistory pen(r.ids, 1, vocab);
    const int token = DrawToken(expected.data(), vocab, tool, pen, r.ids.size());
    std::vector<float> logits;
    Inkling2HostSession session(w, 1, 32, &logits, &mtp);
    session.Open(1, r);
    if (split > 0 && split < int(r.ids.size())) CHECK(session.Prefill(1, {}, 0, {}).empty());
    CHECK(session.Prefill(1, {}, 0, {}).at(0).token == token);
    CHECK(logits == expected);
    session.Step({1});
    CHECK(logits == ForwardTokens(w, {token}, &oracle));
  }
}

static void TestRoutedMtpBoundary() {
  using namespace crucible::ffi::inkling2;
  const auto w = BuildTinyTargetWeights();
  const auto mtp = BuildTinyMtpWeights(4);
  auto routed = w;
  routed.geom.native_top_k = w.geom.top_k;
  routed.geom.top_k = 4;
  routed.geom.moe_alpha_norm = true;
  Inkling2State oracle(routed.geom, 32);
  const std::vector<int> prompt{3, 5, 7};
  const int vocab = w.geom.unpadded_vocab;
  const auto prefill = ForwardTokens(routed, prompt, &oracle);
  const int first = ArgMaxLogits(prefill.data() + prefill.size() - vocab, vocab);
  const auto thinking = ForwardTokens(routed, {first}, &oracle);
  auto penalized = thinking;
  penalized[first] -= 2;
  const int end = ArgMaxLogits(penalized.data(), vocab);
  CHECK(first != end);
  oracle.geom = w.geom;
  const auto output = ForwardTokens(w, {end}, &oracle);
  for (int max_tokens : {3, 8}) {
    std::vector<float> logits;
    Inkling2HostSession session(w, 1, 32, &logits, &mtp);
    auto req = ParseInkling2ServeRequest(
        R"({"ids":[3,5,7],"spec":3,"stop_ids":[],"in_thinking":1,"presence_penalty":2,)"
        R"("think_moe_top_k":4,"think_moe_alpha_norm":1,"think_end_id":)" + std::to_string(end) + "}", vocab);
    req.max_tokens = max_tokens;
    session.Open(1, req);
    CHECK(session.Prefill(1, {}, 0, {}).front().token == first);
    const auto step = session.VerifyStep({1});
    CHECK(step.size() == 1 && step.front().token == end && logits == thinking);
    auto tail = session.VerifyStep({1});
    if (max_tokens == 3) CHECK(logits == output);
    for (int i = 3; i < max_tokens && tail.back().kind != CRUCIBLE_EVENT_DONE; ++i) tail = session.VerifyStep({1});
    // A three-token run has no room to speculate after the switch. Longer runs must resume MTP.
    CHECK(tail.back().kind == CRUCIBLE_EVENT_DONE && tail.back().has_draft == (max_tokens > 3));
  }
}

static void TestMiniPrefillGrid() {
  using namespace crucible::ffi::inkling2;
  // Exercise the GPU chunk scheduler without allocating the Mini KV rings.
  struct Slot {
    Inkling2Geometry geom;
    Inkling2Route route;
    int pos = 0;
    Slot(const Inkling2Geometry& g, int) : geom(g) {}
  };
  auto req = ParseInkling2ServeRequest(
      R"({"ids":[3],"think_end_id":6,"think_moe_top_k":32,"think_moe_alpha_norm":true})",
      kInkling2Mini.unpadded_vocab);
  req.ids.resize(3000, 3);
  req.phases.think_moe_end = 1025;
  for (int k : {8, 32}) {
    req.phases.think_moe_top_k = k;
    Inkling2Request<Slot> r(1, 1, req, kInkling2Mini, 4096);
    const auto chunks = [k](auto& request) {
      std::vector<int> sizes;
      // A prior pass makes a timer reset detectable without a wall-clock threshold.
      request.prefill_seconds = 1.0;
      while (request.state.pos < int(request.req.ids.size())) {
        const double previous = request.prefill_seconds;
        request.PrefillChunk(2048, [&](const auto& ids, bool last) {
          CHECK(request.state.route.top_k == (request.state.pos < 1025 ? k : 8));
          CHECK(ids.size() * request.state.route.top_k <= kMaxGroupedSlots);
          request.state.pos += int(ids.size());
          CHECK(last == (size_t(request.state.pos) == request.req.ids.size()));
          sizes.push_back(int(ids.size()));
        });
        CHECK(request.prefill_seconds >= previous);
      }
      return sizes;
    };
    const bool exact = crucible::NumericsExact();
    const std::vector<int> native = exact ? std::vector<int>{2048, 952} : std::vector<int>{1280, 1280, 440};
    const std::vector<int> routed = exact ? std::vector<int>{512, 512, 1, 1975} : std::vector<int>{512, 512, 1, 1280, 695};
    CHECK(chunks(r) == (k == 8 ? native : routed));
    CHECK(r.state.route.top_k == 8 && !r.state.route.alpha_norm);

    // A restored prefix leaves the rest of the routed rows first. The recorded rows are the key of a cold prefill.
    Inkling2Request<Slot> restored(2, 2, req, kInkling2Mini, 4096);
    const auto rows = restored.PromptRows();
    restored.caching = true;
    restored.state.pos = 600;
    restored.kv_rows.assign(rows.begin(), rows.begin() + 600);
    const std::vector<int> tail = exact ? std::vector<int>{2048, 352} : std::vector<int>{1280, 1120};
    const std::vector<int> replay = exact ? std::vector<int>{425, 1975} : std::vector<int>{425, 1280, 695};
    CHECK(chunks(restored) == (k == 8 ? tail : replay));
    CHECK(rows.size() == 3000 && restored.kv_rows == rows);
  }
}

static void TestPhaseRequestPolicy() {
  using namespace crucible::ffi::inkling2;
  using Mode = ForwardLogitsMode;
  const auto req = ParseInkling2ServeRequest(
      R"({"ids":[3],"in_thinking":1,"think_end_id":6,"tool_start_id":5,"tool_end_id":6,"seed":19,)"
      R"("think_moe_top_k":4,"think_moe_alpha_norm":1,"output_sampling":{"temperature":1,"top_p":0.95,"top_k":20},)"
      R"("tool_sampling":{"temperature":0.6}})", kInkling2Tiny.unpadded_vocab);
  auto global = kInkling2Tiny;
  global.native_top_k = global.top_k;
  global.top_k = 1;
  global.moe_alpha_norm = true;
  Inkling2HostRequest r(1, 1, req, global, 16, nullptr);
  CHECK(r.MaySwitchRoute() && r.state.route.top_k == 4 && r.state.route.alpha_norm);
  CHECK(r.HeadMode(4, true) == Mode::kAllRows);
  const std::vector<int> drafts{5, 6, 5, 6, 5, 6};
  uint64_t seeds[7], positions[7];
  float temps[7];
  CHECK(r.FillVerifyParams(drafts, 7, seeds, positions, temps));
  CHECK(std::equal(temps, temps + 7, std::vector<float>{0, 0, 1, 0.6f, 1, 0.6f, 1}.begin()));
  for (int i = 0; i < 7; ++i) CHECK(seeds[i] == 19 && positions[i] == uint64_t(i + 1));
  CHECK(r.MaySwitchRoute());  // Predictions alone cannot commit a transition.
  r.Commit(6);
  CHECK(!r.MaySwitchRoute() && r.state.route.top_k == 2 && !r.state.route.alpha_norm);
  auto native = req;
  native.phases.think_moe_top_k = 2;
  native.phases.tool_sampling->temperature = 0;
  Inkling2HostRequest other(2, 2, native, kInkling2Tiny, 16, nullptr);
  CHECK(!other.MaySwitchRoute());
  Inkling2HostRequest stock(3, 3, {}, kInkling2Tiny, 16, nullptr);
  CHECK(other.state.route == stock.state.route);  // A native k must share the stock batch and graph.
  CHECK(other.HeadMode(4, true) == Mode::kScreenSampled);
  CHECK(other.HeadMode(4, false) == Mode::kAllRows);
  other.Commit(6);
  other.Commit(5);
  CHECK(other.HeadMode(4, true) == Mode::kScreenSampled);  // The span can return to Output.
}

// A speculative window that starts in penalized reasoning must use the same
// temperature precision as a serial draw after the close marker.
static void TestStablePhaseSampler() {
  using namespace crucible::ffi::inkling2;
  constexpr int vocab = kInkling2Tiny.unpadded_vocab;
  const auto req = ParseInkling2ServeRequest(
      R"({"ids":[3],"in_thinking":1,"think_end_id":6,"seed":2,"presence_penalty":1,)"
      R"("output_sampling":{"temperature":0.7,"presence_penalty":0}})", vocab);
  Inkling2HostRequest r(1, 1, req, kInkling2Tiny, 16, nullptr);
  const auto unpenalized = [](const auto& opt) { return !opt.Penalized(); };
  CHECK(!r.AllSamplers(unpenalized));
  r.Commit(7);
  r.Commit(6);
  CHECK(!r.AllSamplers(unpenalized));
  std::vector<float> row(vocab, -30.f);
  row[0] = 0;
  row[1] = -0.356715351343155f;
  CHECK(r.DrawRows()(0, row.data(), vocab) == 1);
  auto rounded = r.Active();
  rounded.temperature = float(rounded.temperature);
  CHECK(SampleInkling2Token(row.data(), vocab, rounded, r.penalties, 3) == 0);
}

static void TestPhasedVerification() {
  using namespace crucible::ffi::inkling2;
  constexpr int vocab = kInkling2Tiny.unpadded_vocab;
  // As on Mini, the thinking and tool phases share an end marker. Ignore the first tool marker.
  const auto req = ParseInkling2ServeRequest(
      R"({"ids":[3],"in_thinking":1,"think_end_id":6,"tool_start_id":5,"tool_end_id":6,)"
      R"("output_sampling":{"presence_penalty":-1},"tool_sampling":{"presence_penalty":0,"frequency_penalty":1}})",
      vocab);
  const std::vector<int> expected{5, 6, 5, 6, 5, 6, 7};
  std::vector<float> logits(expected.size() * vocab, -10.0f);
  for (size_t i = 0; i < expected.size(); ++i) {
    float* row = logits.data() + i * vocab;
    row[expected[i]] = 0;
    // Only output rewards the repeated 5. Only tool prefers the less frequent 6 to 5.
    if (i == 2 || i == 4) row[9] = 0.5f;
    if (i == 3 || i == 5) row[5] = 0.5f;
  }
  std::mt19937 rng(123);
  for (int trial = 0; trial < 128; ++trial) {
    Inkling2HostRequest r(1, 1, req, kInkling2Tiny, 16, nullptr);
    size_t offset = 0;
    while (offset < expected.size()) {
      std::vector<int> drafts(expected.begin() + offset, expected.end() - 1);
      const size_t matches = trial == 0 ? drafts.size() : rng() % (drafts.size() + 1);
      if (matches < drafts.size()) drafts[matches] = 9;
      const int prior_count = r.penalties.Count(5);
      const auto prior_phase = r.phase;
      const auto result = VerifyDraftRows(
          drafts, logits.data() + offset * vocab, vocab, int(expected.size() - offset), r.DrawRows(),
          [&](int t) { r.penalties.Add(t); }, [&](int t) { r.penalties.Remove(t); }, [](int) { return false; });
      CHECK(r.phase == prior_phase && r.penalties.Count(5) == prior_count);
      CHECK(result.accepted_drafts == int(matches));
      CHECK(std::equal(result.verified_tokens.begin(), result.verified_tokens.end(), expected.begin() + offset));
      for (int token : result.verified_tokens) r.Commit(token);
      offset += result.verified_tokens.size();
    }
    CHECK(r.penalties.Count(5) == 3 && r.penalties.Count(6) == 3);
  }
}

static void TestPackedVerification() {
  const PackedVerifyRows rows(std::array{1, 8, 2, 4});
  CHECK(rows.Total() == 15 && rows.Base(2) == 9 && rows.Width(0) == 1);
  for (int b = 0; b < 4; ++b) {
    for (int t = 0; t < rows.Width(b); ++t) CHECK(rows.Slot(rows.Base(b) + t) == b);
  }
  const PackedVerifyRows full(std::array{8, 8, 8, 8, 8, 8, 8, 8});
  CHECK(full.Total() == 64 && full.Slot(63) == 7 && full.Width(7) == 8);
  const size_t part = size_t(rows.Total()) * kInkling2Mini.q_heads * kSplitPartStride * sizeof(float);
  CHECK(VerifySlotSplits(kInkling2Mini, 2 * part - 1, 4, rows, 4096) == 0);
  CHECK(VerifySlotSplits(kInkling2Mini, 2 * part, 4, rows, 4096) == 2);
  CHECK(VerifySlotSplits(kInkling2Mini, 2 * part, 3, rows, 4096) == 0);
  CHECK_THROWS(PackedVerifyRows(std::array{1}));
  CHECK_THROWS(PackedVerifyRows(std::array{0, 2}));
  CHECK_THROWS(PackedVerifyRows(std::array{2, 9}));
  CHECK_THROWS(PackedVerifyRows(std::array{8, 8, 8, 8, 8, 8, 8, 8, 1}));

  DraftCalibration history;
  const std::array q{.8f, .7f, .6f};
  history.Observe(q, 1);
  CHECK(history.Predict(0, q[0]) > q[0] && history.Predict(1, q[1]) < q[1]);
  CHECK(history.Predict(2, q[2]) == q[2]);  // Censored after the first mismatch.
  history.Observe(std::span(q).first(1), 1);
  CHECK(history.trials[1] == 1);  // Full acceptance at the cap is not a rejection.
  CHECK_THROWS(history.Observe(q, 4));
  CHECK_THROWS(history.Observe(std::array<float, 8>{}, 0));
  DraftCalibration fresh;
  CHECK(fresh.Predict(0, q[0]) == q[0]);
  const auto stop = [](int tok) { return tok == 3; };
  const auto drafts = TrimSpecDrafts({2, 3, 4}, 3, 5, stop);
  CHECK(drafts.size() == 2 && drafts.back() == 3);
  PackedPlan plan;
  plan.Include(fresh, std::array{.001f, 1.f});
  plan.Include(fresh, std::array{1.f, .99f, .99f, 1.f}, true);  // Last candidate is STOP.
  plan.Include(fresh, std::array{1.f, std::numeric_limits<float>::quiet_NaN(), 1.f});
  plan.Include(fresh, {});
  const auto selected = plan.Choose(8);
  CHECK(selected.Width(0) == 1 && selected.Width(1) == 4 && selected.Width(2) == 2);
  CHECK(selected.Width(3) == 1 && selected.Total() == 8);
  CHECK_THROWS(plan.Include(fresh, std::array<float, 8>{}));
  PackedPlan empty;
  empty.Include(fresh, std::array{1.f}, true);
  empty.Include(fresh, std::array{1.1f});
  CHECK(empty.Choose(8).Total() == 2);
  CHECK(DraftStepBytes(16, 8) < DraftStepBytes(15, 8));  // EXL3 switches to WMMA.
  CHECK(DraftStepBytes(16, 8) > DraftStepBytes(16, 2));
  PackedPlan wide;
  for (int b = 0; b < 8; ++b) wide.Include(fresh, std::array{1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f});
  CHECK(wide.Choose(8).Total() == 64);
  CHECK_THROWS(wide.Include(fresh, {}));
  CHECK_THROWS(wide.Choose(0));
  const float logits[5]{};
  auto noop = [](int) {};
  const auto res = VerifyDraftRows({}, logits, 5, 1, [](size_t, const float*, int) { return 3; }, noop, noop, stop);
  CHECK(res.committed_rows == 1 && res.stopped && res.done && res.accepted_drafts == 0);
}

int main() {
  TestPackedVerification();
  TestMiniPrefillGrid();
  TestRoutedContinuation();
  TestRoutedMtpBoundary();
  TestPhaseRequestPolicy();
  TestStablePhaseSampler();
  TestPhasedVerification();
  TestJournalCannotRewindAnotherSequence();
  TestGreedyBitExactEquivalence();
  TestSampledBitExactEquivalencePropertySweep();
  TestStopTokensMaxTokensAndNearCtxFallback();
  TestExceptionSafetyAndBoundsChecks();
  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d assertions\n", g_failures);
    return 1;
  }
  std::printf("PASS: test_inkling2_spec_verify\n");
  return 0;
}
