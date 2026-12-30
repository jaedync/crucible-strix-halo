// Pure-host C++20 tests for DeepSeek-V4.1 DSpark 3-layer speculative drafter (dspark.h),
// fail-closed ValidateDeepseekV41Pack (stream_loader.h), zero-replay 0-ULP rollback across all acceptance counts
// (0..5) and sliding-window/ratio=2-compressor/Engram boundaries, and DeepseekV41HostSession SpecStep vs Step parity.
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/dspark.h"
#include "../../engine/model/deepseekv41/stream_loader.h"
#include "synthetic_ckpt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

static int Argmax(const std::vector<float>& logits, size_t off, size_t n) {
  int best = 0;
  float bv = logits[off];
  for (size_t i = 1; i < n; ++i) {
    if (logits[off + i] > bv) {
      bv = logits[off + i];
      best = static_cast<int>(i);
    }
  }
  return best;
}

// The synthetic confidence head is untrained. Limit 0 verifies every draft, so these tests exercise the verify pass.
static std::unique_ptr<crucible::ffi::SessionBackend> KeepAllDrafts(std::unique_ptr<crucible::ffi::SessionBackend> s) {
  dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41Session&>(*s).SetDraftConfidenceForTest(0.0f);
  return s;
}

static void RunRollbackCase(const std::string& ckpt_dir, const char* label) {
  const DeepseekV41Config cfg = LoadDeepseekV41Config(ckpt_dir);

  // 1. Validate fail-closed pack manifest (backbone + DSpark + ignores ape + excludes ngram_embedding).
  {
    st::Checkpoint ck(ckpt_dir);
    ValidateDeepseekV41Pack(ck, cfg, /*require_dspark=*/true);
  }

  // 2. Load host trunk + DSpark models.
  DeepseekV41HostWeights hw = LoadDeepseekV41HostCheckpoint(ckpt_dir);
  HostDsparkWeights dw = LoadHostDsparkWeightsFromDir(ckpt_dir, cfg);
  CHECK(dw.loaded);
  CHECK(dw.layers.size() == 3u);
  CHECK(dw.has_confidence);

  DeepseekV41CpuModel model(std::move(hw), 256);
  DeepseekV41DsparkCpuModel dspark(model, std::move(dw));
  const int V = cfg.geom.vocab_size;

  // Test across BOTH odd and even prompt lengths (crossing ratio=2 compressor boundaries & window wraps W=8!).
  for (int prompt_len : {9, 10}) {
    std::vector<int> prompt(static_cast<size_t>(prompt_len));
    for (int i = 0; i < prompt_len; ++i) prompt[static_cast<size_t>(i)] = (i * 13 + 7) % (V - 4) + 3;

    // Ground-truth pure AR reference for 14 steps.
    DeepseekV41CpuState ar_state = model.CreateState();
    std::vector<float> ar_logits = model.Forward(prompt, ar_state, /*full_logits=*/false);
    int ar_tok = Argmax(ar_logits, 0, static_cast<size_t>(V));
    std::vector<int> ar_tokens = {ar_tok};
    std::vector<std::vector<float>> ar_step_logits;
    for (int step = 0; step < 14; ++step) {
      std::vector<float> lg = model.Forward({ar_tok}, ar_state, false);
      ar_step_logits.push_back(lg);
      ar_tok = Argmax(lg, 0, static_cast<size_t>(V));
      ar_tokens.push_back(ar_tok);
    }

    // Speculative verify + forced partial acceptance for EVERY keep_steps in {0, 1, 2, 3, 4, 5, 6}:
    // Verify rollback produces 0-ULP bit-identical logits on subsequent AR continuation!
    for (int forced_keep = 0; forced_keep <= 6; ++forced_keep) {
      DeepseekV41CpuState sp_state = model.CreateState();
      DeepseekV41DsparkCpuState mtp_state = dspark.CreateState();
      std::vector<float> taps;
      std::vector<float> lg0 = model.Forward(prompt, sp_state, false, nullptr, &taps, nullptr);
      CHECK(std::memcmp(lg0.data(), ar_logits.data(), lg0.size() * sizeof(float)) == 0);
      dspark.UpdateKvFromTarget(taps, prompt_len, mtp_state);

      // Build a 6-token verify batch where the first `forced_keep` tokens match AR and the rest are forced mismatches.
      std::vector<int> verify_ids(6);
      for (int i = 0; i < 6; ++i) {
        if (i < forced_keep) {
          verify_ids[static_cast<size_t>(i)] = ar_tokens[static_cast<size_t>(i)];
        } else {
          verify_ids[static_cast<size_t>(i)] = (ar_tokens[static_cast<size_t>(i)] + 17) % (V - 4) + 3;
        }
      }
      // Exercise DSpark proposal (verify finite confidences, valid vocab ids, no mutation of mtp_state).
      const int pre_mtp_pos = mtp_state.pos;
      const DsparkProposal prop = dspark.ProposeBlock(ar_tokens[0], mtp_state, 5, 0.5f, /*exact_mode=*/true);
      CHECK(mtp_state.pos == pre_mtp_pos);
      CHECK(prop.draft_tokens.size() == 5u);
      CHECK(prop.confidences.size() == 5u);
      CHECK(prop.confidence_keep_len == 5);
      for (int d : prop.draft_tokens) CHECK(d >= 0 && d < V);
      for (float c : prop.confidences) CHECK(std::isfinite(c) && c >= 0.0f && c <= 1.0f);

      DeepseekV41CpuState::VerifyStepTrace trace;
      taps.clear();
      std::vector<float> v_logits = model.Forward(verify_ids, sp_state, /*full_logits=*/true, nullptr, &taps, &trace);
      // Every matching prefix row in verify_ids must match AR step logits bit-for-bit!
      for (int i = 0; i < forced_keep; ++i) {
        const float* got = v_logits.data() + static_cast<size_t>(i * V);
        const float* ref = ar_step_logits[static_cast<size_t>(i)].data();
        CHECK(std::memcmp(got, ref, static_cast<size_t>(V) * sizeof(float)) == 0);
      }

      // Roll back to `forced_keep` and run remaining AR steps to prove 0-ULP state identity across KV/compressor/Engram!
      sp_state.RestoreVerifyStep(trace, forced_keep, cfg);
      CHECK(sp_state.pos == prompt_len + forced_keep);
      if (forced_keep > 0) dspark.UpdateKvFromTarget(taps, forced_keep, mtp_state);
      CHECK(mtp_state.pos == prompt_len + forced_keep);

      for (int step = forced_keep; step < 14; ++step) {
        std::vector<float> lg = model.Forward({ar_tokens[static_cast<size_t>(step)]}, sp_state, false);
        const float* ref = ar_step_logits[static_cast<size_t>(step)].data();
        if (std::memcmp(lg.data(), ref, static_cast<size_t>(V) * sizeof(float)) != 0) {
          float max_diff = 0.0f;
          for (int v = 0; v < V; ++v) max_diff = std::max(max_diff, std::fabs(lg[v] - ref[v]));
          std::fprintf(stderr, "FAIL %s prompt=%d keep=%d step=%d max_diff=%g\n", label, prompt_len, forced_keep, step,
                       max_diff);
          ++g_failures;
          break;
        }
      }
    }
  }

  // 3. Test DeepseekV41HostEngine SpecStep / VerifyStep vs Step exact token identity (greedy + sampled + penalties).
  crucible::ffi::LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 128;
  lc.prefill_rows = 32;
  lc.mtp_window = 16;
  crucible::ffi::deepseekv41::DeepseekV41HostEngine eng(lc);
  crucible::ffi::SessionConfig sc;
  sc.slots = 2;
  auto sess = KeepAllDrafts(eng.CreateSession(sc));

  crucible::ffi::OpenRequest req;
  req.ids = {5, 11, 19, 23, 29, 31, 37, 41, 43, 47};
  req.max_tokens = 12;
  req.default_stop = false;
  req.temperature = 0.7;
  req.top_k = 16;
  req.top_p = 0.9;
  req.seed = 424242u;
  req.repetition_penalty = 1.15;
  req.presence_penalty = 0.2;
  req.spec = 5;

  (void)sess->Open(1, req);
  (void)sess->Open(2, req);
  std::vector<int> ar_out;
  std::vector<int> spec_out;
  auto collect = [](const crucible::ffi::Events& evs, std::vector<int>& dst, bool& done) {
    for (const auto& e : evs) {
      if (e.kind == CRUCIBLE_EVENT_TOKEN) dst.push_back(e.token);
      if (e.kind == CRUCIBLE_EVENT_DONE) done = true;
    }
  };
  bool ar_done = false;
  bool sp_done = false;
  collect(sess->Prefill(1, {}, 0, {}), ar_out, ar_done);
  collect(sess->Prefill(2, {}, 0, {}), spec_out, sp_done);
  while (!ar_done) collect(sess->Step({1}), ar_out, ar_done);
  while (!sp_done) collect(sess->VerifyStep({2}), spec_out, sp_done);
  CHECK(ar_out.size() == 12u);
  CHECK(spec_out == ar_out);
}

// Use tied target logits and a known Markov draft. A failed proposal must not move the phase or penalty counts.
static void RunPhaseCase(const std::string& ckpt_dir) {
  auto hw = LoadDeepseekV41HostCheckpoint(ckpt_dir);
  const auto cfg = hw.cfg;
  auto dw = LoadHostDsparkWeightsFromDir(ckpt_dir, cfg);
  std::fill(hw.head.weight_f32.begin(), hw.head.weight_f32.end(), 0.0f);
  std::fill(dw.markov_w1.begin(), dw.markov_w1.end(), 0.0f);
  std::fill(dw.markov_w2.weight_f32.begin(), dw.markov_w2.weight_f32.end(), 0.0f);
  // The target rejects the early think end (4 -> 2) and tool end (1 -> 0).
  // After 3, the draft matches 2 -> 1 -> 0 -> 1 -> 0.
  const int next[] = {1, 0, 1, 2, 2};
  const int rank = cfg.geom.dspark_markov_rank;
  for (int i = 0; i < 5; ++i) {
    dw.markov_w1[i * rank + i] = 1.0f;
    dw.markov_w2.weight_f32[next[i] * rank + i] = 1.0f;
  }
  auto model = std::make_shared<DeepseekV41CpuModel>(std::move(hw), 64);
  auto dspark = std::make_shared<DeepseekV41DsparkCpuModel>(*model, std::move(dw));
  crucible::ffi::deepseekv41::DeepseekV41HostSession session(cfg, model, dspark, 64, {}, 8);
  session.SetDraftConfidenceForTest(0.0f);
  crucible::ffi::OpenRequest req;
  req.ids = {5, 6, 7, 8};
  req.max_tokens = 11;
  req.default_stop = false;
  req.temperature = 1;
  req.top_k = 5;
  req.spec = 5;
  auto run = [&](bool verify) {
    session.Open(1, req);
    std::vector<int> tokens;
    std::vector<int> widths;
    for (int step = 0; step < req.max_tokens; ++step) {
      crucible::ffi::Events events;
      if (step == 0) events = session.Prefill(1, {}, 0, {});
      else if (!verify) events = session.Step({1});
      else if (step == 1) events = session.SpecStep(1);
      else events = session.VerifyStep({1});
      widths.push_back(0);
      for (const auto& e : events) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) {
          ++widths.back();
          tokens.push_back(e.token);
        } else if (e.kind == CRUCIBLE_EVENT_DONE) {
          if (verify) {
            CHECK(widths == std::vector<int>({1, 1, 1, 6, 2}));
            CHECK(e.has_draft && e.draft_proposed == 16 && e.draft_accepted == 6);
          }
          return tokens;
        }
      }
    }
    CHECK(false);
    return tokens;
  };
  CHECK(run(false) == std::vector<int>({4, 1, 3, 2, 0, 1, 1, 0, 3, 1, 3}));
  auto& p = req.phases;
  p.in_thinking = true;
  p.think_end_id = 2;
  p.tool_start_id = 1;
  p.tool_end_id = 0;
  p.output_sampling.emplace().frequency_penalty = -1;
  p.tool_sampling.emplace();
  // The first 1 stays in Thinking. After 2, Output rewards the most common token. Tool uses greedy ties.
  const std::vector<int> expected = {4, 1, 3, 2, 1, 0, 1, 0, 1, 0, 1};
  CHECK(run(false) == expected);
  CHECK(run(true) == expected);

  // Resume inside a tool call. Only the tool phase has a penalty. It sees the prior output, not just new tokens.
  p.in_thinking = false;
  p.in_tool_call = true;
  p.output_sampling.reset();
  p.tool_sampling->frequency_penalty = -1;
  p.tool_end_id = 3;
  req.ids = {9, 3, 3, 3};
  req.penalty_prompt = 1;
  req.max_tokens = 3;
  CHECK(run(false) == std::vector<int>({3, 1, 3}));

  // Out-of-range think_moe_top_k (> n_routed_experts) must fail closed.
  p.think_moe_top_k = cfg.geom.n_routed_experts + 1;
  try {
    session.Open(1, req);
    CHECK(false);
  } catch (const crucible::ffi::Failure& failure) {
    CHECK(failure.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
  }
}

// Confidence weights of zero give each draft a confidence of exactly 0.5. A limit at that value keeps the drafts and
// a higher limit cuts all of them in default mode. Exact mode verifies the full block at either limit.
static void RunConfidenceLimitCase(const std::string& ckpt_dir) {
  auto hw = LoadDeepseekV41HostCheckpoint(ckpt_dir);
  const auto cfg = hw.cfg;
  auto dw = LoadHostDsparkWeightsFromDir(ckpt_dir, cfg);
  std::fill(dw.confidence_proj.weight_f32.begin(), dw.confidence_proj.weight_f32.end(), 0.0f);
  auto model = std::make_shared<DeepseekV41CpuModel>(std::move(hw), 64);
  auto dspark = std::make_shared<DeepseekV41DsparkCpuModel>(*model, std::move(dw));
  crucible::ffi::OpenRequest req;
  req.ids = {5, 6, 7, 8};
  req.max_tokens = 10;
  req.default_stop = false;
  req.spec = 5;
  auto run = [&](float limit, bool batch, int64_t& proposed) {
    crucible::ffi::SessionConfig sc;
    sc.slots = batch ? 2 : 1;
    crucible::ffi::deepseekv41::DeepseekV41HostSession session(cfg, model, dspark, 64, sc, 8);
    session.SetDraftConfidenceForTest(limit);
    session.Open(1, req);
    // One request takes the single-request path, so the batch case needs a second one.
    if (batch) session.Open(2, req);
    std::vector<int> tokens;
    bool done = false;
    proposed = 0;
    for (int step = 0; step < req.max_tokens && !done; ++step) {
      const auto events = step == 0 ? session.Prefill(1, {}, 0, {})
                          : batch   ? session.VerifyStep({1, 2})
                                    : session.SpecStep(1);
      if (step == 0 && batch) session.Prefill(2, {}, 0, {});
      for (const auto& e : events) {
        if (e.request_id != 1) continue;
        if (e.kind == CRUCIBLE_EVENT_TOKEN) tokens.push_back(e.token);
        if (e.kind == CRUCIBLE_EVENT_DONE) {
          done = true;
          proposed = e.has_draft ? e.draft_proposed : 0;
        }
      }
    }
    CHECK(done);
    return tokens;
  };
  for (bool batch : {false, true}) {
    int64_t kept = 0, cut = 0;
    CHECK(run(0.5f, batch, kept) == run(0.51f, batch, cut));
    CHECK(kept > 0);
    CHECK(cut == (crucible::NumericsExact() ? kept : 0));
  }
}

// Verify dynamic thinking-only MoE routing (think_moe_top_k + Eq. 4 alpha_norm):
// 1. Stock k == native_k (both alpha_norm=false and true) is 0-ULP bit-identical to default route.
// 2. Varying k in {1, 2, 4, 8} with alpha_norm=false vs true changes hidden states cleanly and matches CPU ref.
// 3. Thinking-only routing switches cleanly back to native_k at </think>, with spec=0 == spec=5 bit-exact!
// 4. Continuation replay with think_moe_end splits prefill at </think> and matches unbroken generation bit-for-bit!
static void RunThinkMoeRouteCase(const std::string& ckpt_dir) {
  auto hw = LoadDeepseekV41HostCheckpoint(ckpt_dir);
  const auto cfg = hw.cfg;
  auto dw = LoadHostDsparkWeightsFromDir(ckpt_dir, cfg);
  auto model = std::make_shared<DeepseekV41CpuModel>(std::move(hw), 128);
  auto dspark = std::make_shared<DeepseekV41DsparkCpuModel>(*model, std::move(dw));

  const std::vector<int> prompt = {5, 11, 19, 23, 29, 31, 37, 41};
  const int native_k = cfg.geom.num_experts_per_tok;  // 2
  const int n_routed = cfg.geom.n_routed_experts;     // 8

  auto eval_route = [&](Dsv41MoeRoute route) {
    DeepseekV41CpuState st = model->CreateState();
    return model->Forward(prompt, st, /*full_logits=*/false, nullptr, nullptr, nullptr, route);
  };
  const std::vector<float> base_logits = eval_route({});
  const std::vector<float> nat_false = eval_route({native_k, false});
  const std::vector<float> nat_true = eval_route({native_k, true});
  CHECK(std::memcmp(base_logits.data(), nat_false.data(), base_logits.size() * sizeof(float)) == 0);
  CHECK(std::memcmp(base_logits.data(), nat_true.data(), base_logits.size() * sizeof(float)) == 0);

  // Non-native k (1, 4, 8) and alpha_norm=false vs alpha_norm=true must produce finite, distinct logits.
  const std::vector<float> k1_renorm = eval_route({1, false});
  const std::vector<float> k1_alpha = eval_route({1, true});
  const std::vector<float> k4_renorm = eval_route({4, false});
  const std::vector<float> k4_alpha = eval_route({4, true});
  const std::vector<float> k8_alpha = eval_route({n_routed, true});
  for (const auto& v : {k1_renorm, k1_alpha, k4_renorm, k4_alpha, k8_alpha}) {
    CHECK(v.size() == base_logits.size());
    for (float x : v) CHECK(std::isfinite(x));
  }
  CHECK(std::memcmp(k1_renorm.data(), k1_alpha.data(), base_logits.size() * sizeof(float)) != 0);
  CHECK(std::memcmp(k4_renorm.data(), k4_alpha.data(), base_logits.size() * sizeof(float)) != 0);
  CHECK(std::memcmp(k4_alpha.data(), base_logits.data(), base_logits.size() * sizeof(float)) != 0);
  CHECK(std::memcmp(k8_alpha.data(), k4_alpha.data(), base_logits.size() * sizeof(float)) != 0);

  // Pick a think_end_id that actually appears in an unbroken greedy run with think_moe_top_k=4, alpha_norm=true,
  // then assert: (a) spec=0 and spec=5 match bit-for-bit across </think>; (b) Output phase tokens after </think>
  // switch back to native k=2; (c) continuation replay with think_moe_end matches unbroken run bit-for-bit!
  crucible::ffi::deepseekv41::DeepseekV41HostSession session(cfg, model, dspark, 128, {}, 4);
  session.SetDraftConfidenceForTest(0.0f);
  auto run_sess = [&](const crucible::ffi::OpenRequest& req, bool verify) {
    session.Open(1, req);
    std::vector<int> toks;
    bool done = false;
    auto ingest = [&](const crucible::ffi::Events& evs) {
      for (const auto& e : evs) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) toks.push_back(e.token);
        if (e.kind == CRUCIBLE_EVENT_DONE) done = true;
      }
    };
    size_t cur = 0;
    while (cur < req.ids.size()) ingest(session.PrefillChunk(1, cur));
    while (!done) ingest(verify ? session.VerifyStep({1}) : session.Step({1}));
    return toks;
  };

  // Probe a routed Thinking run (sampled so tokens are distinct) and pick the first unique token at index >= 1
  // as think_end_id so we test Thinking -> </think> -> Output routing transition across DSpark and continuation replay!
  crucible::ffi::OpenRequest probe;
  probe.ids = prompt;
  probe.max_tokens = 10;
  probe.default_stop = false;
  probe.temperature = 0.8;
  probe.top_k = 16;
  probe.seed = 424242u;
  probe.spec = 5;
  probe.phases.in_thinking = true;
  probe.phases.think_end_id = cfg.geom.vocab_size - 1;  // unlikely to hit during probe
  probe.phases.think_moe_top_k = 4;
  probe.phases.think_moe_alpha_norm = true;
  const std::vector<int> all_think = run_sess(probe, false);
  CHECK(all_think.size() == 10u);
  int close_idx = 0;
  for (int i = 1; i < 6; ++i) {
    if (std::find(all_think.begin(), all_think.begin() + i, all_think[static_cast<size_t>(i)]) ==
        all_think.begin() + i) {
      close_idx = i;
      break;
    }
  }
  const int close_tok = all_think[static_cast<size_t>(close_idx)];
  CHECK(close_idx >= 1);

  // Now run with think_end_id = close_tok: steps 0..close_idx run under k=4+alpha_norm, later steps switch to native k=2!
  crucible::ffi::OpenRequest routed = probe;
  routed.phases.think_end_id = close_tok;
  const std::vector<int> ar_routed = run_sess(routed, false);
  const std::vector<int> sp_routed = run_sess(routed, true);
  CHECK(ar_routed.size() == 10u);
  for (int i = 0; i <= close_idx; ++i) {
    CHECK(ar_routed[static_cast<size_t>(i)] == all_think[static_cast<size_t>(i)]);
  }
  CHECK(sp_routed == ar_routed);

  // Continuation replay: prompt + first (close_idx + 2) emitted tokens (close_tok is at index prompt.size() + close_idx).
  // Rows [0, prompt.size() + close_idx) ran under k=4+alpha_norm; close_tok and later rows ran under native k=2!
  const int prefix_gen = close_idx + 2;
  crucible::ffi::OpenRequest cont;
  cont.ids = prompt;
  cont.ids.insert(cont.ids.end(), ar_routed.begin(), ar_routed.begin() + prefix_gen);
  cont.max_tokens = 10 - prefix_gen;
  cont.default_stop = false;
  cont.temperature = probe.temperature;
  cont.top_k = probe.top_k;
  cont.seed = probe.seed;
  cont.spec = 5;
  cont.phases.in_thinking = false;
  cont.phases.think_end_id = close_tok;
  cont.phases.think_moe_top_k = 4;
  cont.phases.think_moe_alpha_norm = true;
  cont.phases.think_moe_end = static_cast<int>(prompt.size() + static_cast<size_t>(close_idx));
  const std::vector<int> cont_ar = run_sess(cont, false);
  const std::vector<int> cont_sp = run_sess(cont, true);
  const std::vector<int> expected_tail(ar_routed.begin() + prefix_gen, ar_routed.end());
  CHECK(cont_ar == expected_tail);
  CHECK(cont_sp == expected_tail);
}

// Multi-token DSML tool_sampling boundaries: switches sampler only after the full opening token sequence commits,
// leaves partial/false prefixes in Output, exits ToolCall after the full closing token sequence commits, and stays
// bit-identical across speculative DSpark rollbacks (spec=0 vs spec=5).
static void RunMultiTokenToolCase(const std::string& ckpt_dir) {
  auto hw = LoadDeepseekV41HostCheckpoint(ckpt_dir);
  const auto cfg = hw.cfg;
  auto dw = LoadHostDsparkWeightsFromDir(ckpt_dir, cfg);
  auto model = std::make_shared<DeepseekV41CpuModel>(std::move(hw), 128);
  auto dspark = std::make_shared<DeepseekV41DsparkCpuModel>(*model, std::move(dw));
  crucible::ffi::SessionConfig sc;
  sc.slots = 1;
  sc.cache_mib = 0;

  auto run_sess = [&](const crucible::ffi::OpenRequest& req, bool use_spec) -> std::vector<int> {
    crucible::ffi::deepseekv41::DeepseekV41HostSession sess(cfg, model, dspark, 64, sc, 16);
    sess.SetDraftConfidenceForTest(0.0f);
    CHECK(sess.Open(1, req).size() == 1u);
    std::vector<int> tokens;
    auto push = [&](const crucible::ffi::Events& evs) {
      for (const auto& ev : evs) {
        if (ev.kind == CRUCIBLE_EVENT_TOKEN) tokens.push_back(ev.token);
      }
    };
    size_t cursor = 0;
    while (cursor < req.ids.size()) push(sess.PrefillChunk(1, cursor));
    while (static_cast<int>(tokens.size()) < req.max_tokens) {
      push(use_spec ? sess.SpecStep(1) : sess.Step({1}));
    }
    return tokens;
  };

  const std::vector<int> prompt{11, 23, 37, 53};
  // Probe a deterministic sampled stream so tokens are distinct, then pick a unique 2-token opening sequence.
  crucible::ffi::OpenRequest base;
  base.ids = prompt;
  base.max_tokens = 14;
  base.default_stop = false;
  base.spec = 5;
  base.temperature = 0.85;
  base.top_k = 16;
  base.seed = 424242u;
  const std::vector<int> base_stream = run_sess(base, false);
  CHECK(base_stream.size() == 14u);
  int start_pos = -1;
  for (int i = 1; i + 1 < 8; ++i) {
    bool seen_before = false;
    for (int j = 0; j < i; ++j) {
      if (base_stream[static_cast<size_t>(j)] == base_stream[static_cast<size_t>(i)] &&
          base_stream[static_cast<size_t>(j + 1)] == base_stream[static_cast<size_t>(i + 1)]) {
        seen_before = true;
      }
    }
    if (!seen_before && base_stream[static_cast<size_t>(i)] != base_stream[static_cast<size_t>(i + 1)]) {
      start_pos = i;
      break;
    }
  }
  CHECK(start_pos >= 1);
  const std::vector<int> start_seq{base_stream[static_cast<size_t>(start_pos)],
                                   base_stream[static_cast<size_t>(start_pos + 1)]};
  std::vector<int> end_seq{base_stream[static_cast<size_t>(start_pos + 3)],
                           base_stream[static_cast<size_t>(start_pos + 4)]};
  if (end_seq == start_seq) end_seq[1] = (end_seq[1] + 1) % cfg.geom.vocab_size;

  // In Output: base sampled stream. Once start_seq commits at start_pos + 1, later steps switch to greedy tool_sampling.
  crucible::ffi::OpenRequest req = base;
  req.phases.tool_start_ids = start_seq;
  req.phases.tool_end_ids = end_seq;
  req.phases.tool_sampling = crucible::sampling::Options{.temperature = 0.0, .seed = 777};
  const std::vector<int> ar = run_sess(req, false);
  const std::vector<int> sp = run_sess(req, true);
  CHECK(ar.size() == 14u);
  for (int i = 0; i <= start_pos + 1; ++i) {
    CHECK(ar[static_cast<size_t>(i)] == base_stream[static_cast<size_t>(i)]);
  }
  CHECK(sp == ar);

  // Also test Thinking -> Output -> ToolCall -> Output with DSpark rollback across multiple seeds.
  crucible::ffi::OpenRequest full = base;
  full.temperature = 0.7;
  full.top_k = 12;
  full.seed = 9001;
  full.phases.in_thinking = true;
  full.phases.think_end_id = base_stream[0];
  full.phases.output_sampling = crucible::sampling::Options{.temperature = 0.4, .top_k = 8, .seed = 9001};
  full.phases.tool_start_ids = start_seq;
  full.phases.tool_end_ids = end_seq;
  full.phases.tool_sampling = crucible::sampling::Options{.temperature = 0.1, .top_k = 4, .seed = 9001};
  for (uint64_t seed : {11ULL, 29ULL, 71ULL, 137ULL}) {
    full.seed = seed;
    full.phases.output_sampling->seed = seed;
    full.phases.tool_sampling->seed = seed;
    const auto ar_full = run_sess(full, false);
    const auto sp_full = run_sess(full, true);
    CHECK(ar_full.size() == 14u);
    CHECK(sp_full == ar_full);
  }

  // A call in an open thought ends the thought and its expert route, with and without drafts. phase_sampling_test checks
  // where the drafts stop.
  crucible::ffi::OpenRequest thought = base;
  thought.phases.in_thinking = true;
  thought.phases.think_moe_top_k = cfg.geom.num_experts_per_tok == 1 ? 2 : 1;
  thought.phases.think_end_id = cfg.geom.vocab_size - 1;
  int calls = 0;
  for (uint64_t seed : {11ULL, 29ULL, 71ULL, 137ULL}) {
    thought.seed = seed;
    thought.phases.tool_start_ids.clear();
    thought.phases.tool_start_closes_thinking = false;
    const auto open_thought = run_sess(thought, false);
    for (const int at : {1, 3, 4, 6}) {
      thought.phases.tool_start_ids = {open_thought.begin() + at, open_thought.begin() + at + 2};
      if (std::find(open_thought.begin(), open_thought.end(), thought.phases.think_end_id) != open_thought.end()) continue;
      thought.phases.tool_start_closes_thinking = true;
      const auto ar_call = run_sess(thought, false);
      CHECK(run_sess(thought, true) == ar_call);
      CHECK(std::equal(ar_call.begin(), ar_call.begin() + 2, open_thought.begin()));
      calls += ar_call != open_thought;
    }
  }
  CHECK(calls > 0);
}

// Writes a valid 256-token ByteLevel tokenizer.json for synthetic DeepSeek-V4.1 checkpoints.
// Token layout: 0=BOS, 1=EOS (stop), 2=PAD, 3=</think>, 4=｜DSML｜, 5..98=printable ASCII 0x21..0x7e,
// 99=space (Ġ), 100=newline (Ċ), 101..255=2-char ASCII pairs.
static std::map<char, int> WriteSyntheticDsv41Tokenizer(const fs::path& ckpt_dir, std::vector<std::string>& id_to_text) {
  std::map<char, int> ascii_id;
  id_to_text.assign(256, "");
  auto esc = [](const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
      if (c == '"' || c == '\\') { out += '\\'; out += static_cast<char>(c); }
      else out += static_cast<char>(c);
    }
    out += '"';
    return out;
  };
  const std::vector<std::pair<int, std::string>> added = {
      {0, "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"},
      {1, "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"},
      {2, "<\xef\xbd\x9c\xe2\x96\x81pad\xe2\x96\x81\xef\xbd\x9c>"},
      {3, "</think>"},
      {4, "\xef\xbd\x9c" "DSML\xef\xbd\x9c"},
  };
  std::string vocab_json = "{";
  bool first = true;
  auto add_tok = [&](int id, const std::string& tok, const std::string& decoded) {
    if (!first) vocab_json += ",";
    first = false;
    vocab_json += esc(tok) + ":" + std::to_string(id);
    id_to_text[static_cast<size_t>(id)] = decoded;
  };
  for (const auto& [id, tok] : added) add_tok(id, tok, tok);
  int next_id = 5;
  for (int ch = 0x21; ch <= 0x7e; ++ch) {
    std::string s(1, static_cast<char>(ch));
    ascii_id[static_cast<char>(ch)] = next_id;
    add_tok(next_id++, s, s);
  }
  ascii_id[' '] = next_id;
  add_tok(next_id++, "\xc4\xa0", " ");
  ascii_id['\n'] = next_id;
  add_tok(next_id++, "\xc4\x8a", "\n");
  for (int a = 0; next_id < 256; ++a) {
    std::string s;
    s += static_cast<char>('a' + (a / 26));
    s += static_cast<char>('a' + (a % 26));
    add_tok(next_id++, s, s);
  }
  vocab_json += "}";

  std::string added_json = "[";
  for (size_t i = 0; i < added.size(); ++i) {
    if (i > 0) added_json += ",";
    added_json += "{\"id\":" + std::to_string(added[i].first) + ",\"content\":" + esc(added[i].second) +
                  ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}";
  }
  added_json += "]";

  std::ofstream out(ckpt_dir / "tokenizer.json");
  out << "{\"version\":\"1.0\",\"added_tokens\":" << added_json
      << ",\"model\":{\"type\":\"BPE\",\"vocab\":" << vocab_json << ",\"merges\":[]}}";
  return ascii_id;
}

static void RunLogprobsAndConstraintCase(const std::string& ckpt_dir) {
  std::vector<std::string> id_to_text;
  const auto ascii = WriteSyntheticDsv41Tokenizer(ckpt_dir, id_to_text);
  auto encode_ascii = [&](const std::string& s) {
    std::vector<int> ids;
    for (char c : s) ids.push_back(ascii.at(c));
    return ids;
  };

  crucible::ffi::LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 128;
  lc.prefill_rows = 16;
  lc.mtp_window = 128;
  auto eng = std::make_unique<crucible::ffi::deepseekv41::DeepseekV41HostEngine>(lc);
  crucible::ffi::SessionConfig sc;
  sc.slots = 1;
  sc.cache_mib = 0;

  // 1. Exact top_logprobs (FP64 log_softmax parity + pre-penalty invariance).
  {
    auto hw = LoadDeepseekV41HostCheckpoint(ckpt_dir);
    DeepseekV41CpuModel ref_model(std::move(hw), 128);
    DeepseekV41CpuState ref_st = ref_model.CreateState();
    const std::vector<int> prompt{11, 23, 37, 53};
    const std::vector<float> raw_logits = ref_model.Forward(prompt, ref_st, false);
    const auto expected_lp = crucible::TopLogprobs(raw_logits, 10);

    auto sess = KeepAllDrafts(eng->CreateSession(sc));
    crucible::ffi::OpenRequest req;
    req.ids = prompt;
    req.max_tokens = 1;
    req.temperature = 0.0;
    req.presence_penalty = 1.5;  // Must NOT alter reported top_logprobs!
    req.top_logprobs = 10;
    CHECK(sess->Open(1, req).size() == 1u);
    auto evs = sess->Prefill(1, {}, 0, {});
    bool saw_tok = false;
    for (const auto& ev : evs) {
      if (ev.kind == CRUCIBLE_EVENT_TOKEN) {
        saw_tok = true;
        CHECK(ev.logprobs.size() == 10u);
        for (size_t i = 0; i < 10; ++i) {
          CHECK(ev.logprobs[i].id == expected_lp[i].id);
          CHECK(std::fabs(ev.logprobs[i].logprob - expected_lp[i].logprob) <= 1e-6f);
        }
      }
    }
    CHECK(saw_tok);
  }

  // Helper to open a constrained request while polling past constraint_pending (as Rust batch scheduler does).
  auto open_wait = [](crucible::ffi::SessionBackend& sess, uint64_t rid, const crucible::ffi::OpenRequest& req) {
    for (int attempt = 0; attempt < 250; ++attempt) {
      try {
        return sess.Open(rid, req);
      } catch (const crucible::ffi::Failure& f) {
        if (std::string(f.what()).rfind("constraint_pending", 0) == 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          continue;
        }
        throw;
      }
    }
    throw std::runtime_error("timed out waiting for constraint compilation");
  };

  auto run_constrained = [&](const crucible::ffi::OpenRequest& req, bool use_spec,
                             std::optional<crucible::ConstraintCounts>& out_counts) {
    auto sess = KeepAllDrafts(eng->CreateSession(sc));
    CHECK(open_wait(*sess, 1, req).size() == 1u);
    std::vector<int> toks;
    bool done = false;
    auto ingest = [&](const crucible::ffi::Events& evs) {
      for (const auto& ev : evs) {
        if (ev.kind == CRUCIBLE_EVENT_TOKEN) toks.push_back(ev.token);
        if (ev.kind == CRUCIBLE_EVENT_DONE) {
          done = true;
          out_counts = ev.constraint_counts;
        }
      }
    };
    ingest(sess->Prefill(1, {}, 0, {}));
    while (!done) ingest(use_spec ? sess->SpecStep(1) : sess->Step({1}));
    return toks;
  };

  // 2. xgrammar json_schema + DSpark spec=0 vs spec=5 bit-exact parity (greedy AND sampled with penalties).
  const std::string schema =
      R"({"type":"object","properties":{"ok":{"type":"boolean"},"n":{"type":"integer"}},"required":["ok","n"],"additionalProperties":false})";
  for (bool sampled : {false, true}) {
    crucible::ffi::OpenRequest req;
    req.ids = {11, 23, 37, 53};
    req.max_tokens = 32;
    req.spec = 5;
    req.default_stop = true;
    req.temperature = sampled ? 0.8 : 0.0;
    req.top_k = sampled ? 32 : 0;
    req.presence_penalty = sampled ? 0.5 : 0.0;
    req.seed = 20261216ULL;
    req.constraint = crucible::ConstraintSpec{"json_schema", schema, false};

    std::optional<crucible::ConstraintCounts> ar_cnt, sp_cnt;
    const auto ar = run_constrained(req, false, ar_cnt);
    const auto sp = run_constrained(req, true, sp_cnt);
    CHECK(!ar.empty());
    CHECK(sp == ar);
    CHECK(ar_cnt.has_value() && ar_cnt->tokens == static_cast<long>(ar.size()));
    CHECK(sp_cnt.has_value() && sp_cnt->tokens == static_cast<long>(sp.size()));
    std::string text;
    for (int t : ar) {
      if (t != 1) text += id_to_text[static_cast<size_t>(t)];
    }
    CHECK(!text.empty() && text.front() == '{');
    if (ar.back() == 1) CHECK(text.back() == '}');
  }

  // 3. reasoning=true arms grammar after </think> (token 3) and constrains post-think output.
  {
    crucible::ffi::OpenRequest req;
    req.ids = {11, 23, 37, 3};  // ends right on </think>; replay with constraint_from = 3 arms immediately!
    req.max_tokens = 24;
    req.spec = 5;
    req.default_stop = true;
    req.constraint = crucible::ConstraintSpec{"json_object", "", true};
    req.constraint_from = 3;
    std::optional<crucible::ConstraintCounts> ar_cnt, sp_cnt;
    const auto ar = run_constrained(req, false, ar_cnt);
    const auto sp = run_constrained(req, true, sp_cnt);
    CHECK(!ar.empty() && sp == ar);
    std::string post_think;
    for (int t : ar) {
      if (t != 1) post_think += id_to_text[static_cast<size_t>(t)];
    }
    const size_t first_non_ws = post_think.find_first_not_of(" \n\r\t");
    CHECK(first_non_ws != std::string::npos && post_think[first_non_ws] == '{');
  }

  // 4. constraint_from valid continuation vs invalid replay refusal.
  {
    const auto partial = encode_ascii(R"({"ok":)");
    crucible::ffi::OpenRequest req;
    req.ids = {11, 23};
    req.constraint_from = static_cast<int>(req.ids.size());
    req.ids.insert(req.ids.end(), partial.begin(), partial.end());
    req.max_tokens = 16;
    req.spec = 0;
    req.default_stop = true;
    req.constraint = crucible::ConstraintSpec{"json_schema", schema, false};
    std::optional<crucible::ConstraintCounts> cnt;
    const auto out = run_constrained(req, false, cnt);
    CHECK(!out.empty());
    // Next token after `{"ok":` must start a boolean (`t` or `f`) or whitespace.
    const std::string first_s = id_to_text[static_cast<size_t>(out.front())];
    CHECK(first_s == "t" || first_s == "f" || first_s == " " || first_s == "\n");

    // Broken JSON prefix must be refused with constraint_replay.
    auto bad_sess = KeepAllDrafts(eng->CreateSession(sc));
    crucible::ffi::OpenRequest bad = req;
    bad.ids = {11, 23};
    bad.constraint_from = 2;
    const auto broken = encode_ascii("{{{");
    bad.ids.insert(bad.ids.end(), broken.begin(), broken.end());
    bool got_replay_err = false;
    try {
      (void)open_wait(*bad_sess, 2, bad);
    } catch (const crucible::ffi::Failure& f) {
      got_replay_err = std::string(f.what()).rfind("constraint_replay", 0) == 0;
    }
    CHECK(got_replay_err);
  }

  // 5. Regression M2 + L1: model.vocab fallback for </think>/｜DSML｜, reasoning fail-closed without </think>,
  //    and duplicate top-level batch command field rejection.
  {
    const fs::path vocab_only = fs::path(ckpt_dir) / "vocab_only_tokenizer.json";
    {
      std::ofstream out(vocab_only);
      out << R"({"version":"1.0","added_tokens":[],"model":{"type":"BPE","vocab":{"</think>":3,"\uFF5CDSML\uFF5C":4},"merges":[]}})";
    }
    int te = -1;
    int ds = -1;
    crucible::ffi::deepseekv41::Dsv41FindSpecialTokenIds(vocab_only.string(), 256, te, ds);
    CHECK(te == 3 && ds == 4);
    fs::remove(vocab_only);

    // Reasoning constraint must fail closed when neither think_end_id nor tokenizer.json supplies </think>.
    const fs::path no_think_dir = fs::path(ckpt_dir).parent_path() / "dense_no_think";
    fs::remove_all(no_think_dir);
    fs::create_directories(no_think_dir);
    for (const auto& entry : fs::directory_iterator(ckpt_dir)) {
      if (entry.path().filename() != "tokenizer.json") {
        fs::copy(entry.path(), no_think_dir / entry.path().filename(), fs::copy_options::recursive);
      }
    }
    {
      std::ofstream out(no_think_dir / "tokenizer.json");
      out << R"({"version":"1.0","added_tokens":[],"model":{"type":"BPE","vocab":{"<bos>":0,"<eos>":1,"a":2},"merges":[]}})";
    }
    crucible::ffi::LoadConfig nlc = lc;
    nlc.checkpoint = no_think_dir.string();
    auto no_think_eng = std::make_unique<crucible::ffi::deepseekv41::DeepseekV41HostEngine>(nlc);
    auto no_think_sess = no_think_eng->CreateSession(sc);
    crucible::ffi::OpenRequest rreq;
    rreq.ids = {11, 23};
    rreq.max_tokens = 8;
    rreq.default_stop = true;
    rreq.constraint = crucible::ConstraintSpec{"json_object", "", true};
    bool got_missing_think = false;
    try {
      (void)open_wait(*no_think_sess, 9, rreq);
    } catch (const crucible::ffi::Failure& f) {
      got_missing_think = std::string(f.what()) == "constraint_vocab: reasoning requires </think> token";
    }
    CHECK(got_missing_think);
    fs::remove_all(no_think_dir);

    // Duplicate top-level batch command field must fail with "duplicate batch command field".
    crucible::ffi::ServeConfig sv;
    sv.checkpoint = ckpt_dir;
    sv.args = {"--ctx", "64", "--streams", "1", "--prefill", "32"};
    std::vector<std::string> serve_lines;
    crucible::ffi::deepseekv41::DeepseekV41HostServe serve(
        sv, [&](std::string_view line) { serve_lines.emplace_back(line); });
    (void)serve.Command(R"({"op":"ping","op":"ping"})");
    bool saw_dup_err = false;
    for (const auto& l : serve_lines) {
      if (l.find("duplicate batch command field") != std::string::npos) saw_dup_err = true;
    }
    CHECK(saw_dup_err);
    (void)serve.Command(R"({"op":"shutdown"})");
    CHECK(serve.Finish() == 0);
  }
}

// #297: the kv_pool_release op of the serve loop.
static void RunKvPoolReleaseOpCase(const std::string& ckpt_dir) {
  using namespace crucible::ffi;
  struct Session final : SessionBackend {
    bool poisoned = false;
    SessionInfo Info() const override { return {1, 64, 32}; }
    bool Poisoned() const override { return poisoned; }
    Events Open(uint64_t, const OpenRequest&) override { return {}; }
    Events Prefill(uint64_t, const std::vector<uint64_t>&, int, const PartCallback&) override { return {}; }
    Events Step(const std::vector<uint64_t>&) override { return {}; }
    Events VerifyStep(const std::vector<uint64_t>&) override { return {}; }
    Events SpecStep(uint64_t) override { return {}; }
    void Settle() override {}
    void Close(uint64_t) override {}
    std::string KvPoolReleaseJson(uint32_t target) override {
      if (target == 256) poisoned = true;
      return poisoned ? std::string{} : R"({"target_segments":)" + std::to_string(target) + "}";
    }
  };
  struct Engine final : EngineBackend {
    EngineInfo Info() const override { return {256, 64, 32, 1, 2, 64}; }
    std::unique_ptr<SessionBackend> CreateSession(const SessionConfig&) override { return std::make_unique<Session>(); }
    void CopyLogits(int, int, float*) override {}
    int LogitRows() const override { return 0; }
  };
  ServeConfig sv;
  sv.checkpoint = ckpt_dir;
  sv.args = {"--ctx", "64", "--streams", "1", "--prefill", "32"};
  std::vector<std::string> lines;
  deepseekv41::DeepseekV41HostServe serve(
      sv, [&](std::string_view line) { lines.emplace_back(line); },
      [](const LoadConfig&, bool) { return std::make_unique<Engine>(); });
  lines.clear();
  CHECK(!serve.Command(R"({"op":"kv_pool_release","target_segments":2})"));
  CHECK(lines.size() == 2 && lines[0] == R"({"event":"kv_pool_release","data":{"target_segments":2}})");
  CHECK(lines[1].find(R"("event":"batch_end","op":"kv_pool_release")") != std::string::npos);
  for (const char* bad : {R"({"op":"kv_pool_release"})", R"({"op":"kv_pool_release","target_segments":257})",
                          R"({"op":"kv_pool_release","target_segments":2,"request_id":1})"}) {
    lines.clear();
    CHECK(!serve.Command(bad));
    CHECK(lines.size() == 2 && lines[0].find(R"("event":"error")") != std::string::npos);
  }
  // A release on a poisoned session ends the loop.
  lines.clear();
  CHECK(serve.Command(R"({"op":"kv_pool_release","target_segments":256})") == 1);
  CHECK(lines.size() == 2 && lines[0].find(R"("supported":false)") != std::string::npos);
  CHECK(serve.Finish() == 1);
}

static void RunSupportCase() {
  using namespace crucible;
  constexpr int vocab = 2048;
  ffi::OpenRequest req;
  req.ids = {1, 3};
  req.phases.tool_start_ids = {2, 3};
  req.phases.tool_end_ids = {4, 5};
  req.phases.tool_sampling = sampling::Options{.temperature = .5, .top_p = .9, .seed = 456};
  sampling::Options base{.temperature = 1, .top_p = .95, .seed = 123, .repetition_penalty = 1.2};
  ffi::deepseekv41::Dsv41Sampler sampler(req, base, vocab);
  sampling::HeadSupport packet{};
  packet.temperature = 1;
  packet.peak = 2;
  packet.count = 2;
  packet.items[0] = {1, 2};
  packet.items[1] = {8, 1.8f};
  struct MaskCounter : GrammarState {
    int masks = 0;
    bool Accept(int id) override { return id == 19; }
    void Rollback(int) override {}
    void FillMask(std::span<uint32_t> words) override { ++masks; words[0] = 1u << 19; }
    bool Terminated() const override { return false; }
  };
  auto counter = std::make_unique<MaskCounter>();
  auto* observed = counter.get();
  Constraint grammar(std::move(counter), vocab, 19, false);
  std::vector<float> scores(vocab, -20);
  scores[1] = 2;
  scores[8] = 1.8f;
  CHECK(!sampler.DrawSupport(req, packet, vocab, 0, &grammar));
  CHECK(sampler.DrawFull(req, scores, 0, &grammar) == 19);
  CHECK(observed->masks == 2 && grammar.counts.tokens == 1);
  const int ids[] = {2, 3, 4, 5, 0};
  for (int i = 0; i < 5; ++i) {
    std::vector<float> logits(vocab, -INFINITY);
    logits[1] = 2;
    logits[8] = 1.8f;
    auto token = sampler.DrawSupport(req, packet, vocab, i, nullptr);
    CHECK(token.has_value() == (i != 2 && i != 3));
    const auto& o = req.phases.Active(base, sampler.Phase());
    const auto ref = sampling::PenalizedDistribution(logits, o, sampler.history);
    const int actual = token ? *token : sampler.Draw(req, logits, i);
    CHECK(actual == ref.KeyedSample(o.seed, req.ids.size() + i));
    sampler.Commit(req.phases, ids[i]);
  }
}

static void RunGreedyDryCase() {
  using namespace crucible;
  ffi::OpenRequest req;
  req.ids = {0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1};
  req.phases.in_thinking = true;
  req.phases.think_end_id = 4;
  sampling::Options base{.penalty_prompt = 1};
  auto dry = base;
  dry.dry_multiplier = .8;
  dry.dry_allowed_length = 2;
  dry.dry_min_matches = 3;
  req.phases.thinking_sampling = dry;
  ffi::deepseekv41::Dsv41Sampler sampler(req, base, 5);
  const std::vector<int> proposed{2, 3};
  CHECK(sampler.history.GreedySpan(dry));
  CHECK(!sampler.history.GreedySpan(dry, proposed));
  CHECK(sampler.history.Count(2) == 3);
  sampler.Commit(req.phases, 2);
  std::vector<float> row{-10, .5f, -10, 1, -10};
  const int rescue = sampling::Draw(row, dry, sampler.history, req.ids.size() + 1);
  CHECK(rescue == 1 && sampler.Draw(req, row, 1) == rescue);
  sampler.Commit(req.phases, 4);
  row[3] = 1;
  CHECK(sampler.Draw(req, row, 2) == 3);
}

// CRU-H8: Dsv41FindSpecialTokenIds and Dsv41FindTokenizerJson must not hang on FIFOs or read >64 MiB.
static void RunBoundedTokenizerReadCase() {
  const fs::path dir = fs::temp_directory_path() / ("crucible_dsv41_tok_io_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);

  const fs::path blob = dir / "tok.blob";
  {
    std::ofstream out(blob);
    out << R"({"version":"1.0","added_tokens":[{"id":3,"content":"</think>"},{"id":4,"content":"\uFF5CDSML\uFF5C"}],"model":{"vocab":{}}})";
  }
  const fs::path tok = dir / "tokenizer.json";
  fs::create_symlink(blob, tok);
  int te = -1, ds = -1;
  crucible::ffi::deepseekv41::Dsv41FindSpecialTokenIds(tok.string(), 256, te, ds);
  CHECK(te == 3 && ds == 4);
  CHECK(crucible::ffi::deepseekv41::Dsv41FindTokenizerJson(dir.string()) == tok.string());
  fs::remove(tok);

  // FIFO must be surfaced by Dsv41FindTokenizerJson (so callers fail closed) and rejected immediately without hanging.
  CHECK(::mkfifo(tok.c_str(), 0600) == 0);
  CHECK(crucible::ffi::deepseekv41::Dsv41FindTokenizerJson(dir.string()) == tok.string());
  ::alarm(2);
  te = 99;
  ds = 99;
  crucible::ffi::deepseekv41::Dsv41FindSpecialTokenIds(tok.string(), 256, te, ds);
  ::alarm(0);
  CHECK(te == -1 && ds == -1);
  fs::remove(tok);

  // Directory and /dev/zero must fail immediately with (-1, -1).
  for (const fs::path& bad : {dir, fs::path("/dev/zero")}) {
    ::alarm(2);
    te = 99;
    ds = 99;
    crucible::ffi::deepseekv41::Dsv41FindSpecialTokenIds(bad.string(), 256, te, ds);
    ::alarm(0);
    CHECK(te == -1 && ds == -1);
  }

  // Oversize (>64 MiB) regular file must be rejected without allocating.
  { std::ofstream out(tok); out << "{}"; }
  fs::resize_file(tok, (uint64_t{64} << 20) + 1);
  te = 99;
  ds = 99;
  crucible::ffi::deepseekv41::Dsv41FindSpecialTokenIds(tok.string(), 256, te, ds);
  CHECK(te == -1 && ds == -1);
  fs::remove_all(dir);
}

int main() {
  RunGreedyDryCase();
  RunSupportCase();
  RunBoundedTokenizerReadCase();
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_dspark_" + std::to_string(::getpid()));
  fs::remove_all(base);

  // Test 1: Dense checkpoint with DSpark + Engram.
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = false;
    opt.include_dspark = true;
    opt.include_engram = true;
    test_util::BuildSyntheticCheckpoint(base / "dense", opt);
    RunRollbackCase((base / "dense").string(), "dense");
    RunPhaseCase((base / "dense").string());
    RunConfidenceLimitCase((base / "dense").string());
    RunThinkMoeRouteCase((base / "dense").string());
    RunMultiTokenToolCase((base / "dense").string());
    RunLogprobsAndConstraintCase((base / "dense").string());
    RunKvPoolReleaseOpCase((base / "dense").string());
  }

  // Test 2: EXL3 mul1 checkpoint (K=1.5/2/4/5/6 + wo_a.slice.{0,1}) with DSpark + Engram.
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = true;
    opt.include_dspark = true;
    opt.include_engram = true;
    opt.expert_k = 15;
    opt.shared_k = 2;
    opt.attn_k = 4;
    opt.wo_slice_k = 5;
    opt.head_k = 6;
    test_util::BuildSyntheticCheckpoint(base / "exl3", opt);
    RunRollbackCase((base / "exl3").string(), "exl3");
  }

  // Test 3 (Regression C4): n_shared_experts = 2 must not overflow gate/up/act buffers in cpu_ref or dspark.
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = false;
    opt.include_dspark = true;
    opt.include_engram = false;
    opt.n_shared_experts = 2;
    opt.seed = 20261216u;
    test_util::BuildSyntheticCheckpoint(base / "shared2", opt);
    RunRollbackCase((base / "shared2").string(), "shared2");
  }

  fs::remove_all(base);
  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_dspark_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_dspark_test: ALL PASS\n");
  return 0;
}
