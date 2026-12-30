// Pure-host C++20 TDD test suite for DeepSeek-V4.1 cross-slot batched decode (C = 1..4),
// batched DSpark verification & rollback, mixed AR + DSpark + phase routing batches,
// and randomized multi-turn sequential equivalence property/fuzz tests.
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/dspark.h"
#include "synthetic_ckpt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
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

// The synthetic confidence head is untrained. Limit 0 verifies every draft, so these tests exercise the verify pass.
static std::unique_ptr<crucible::ffi::SessionBackend> KeepAllDrafts(std::unique_ptr<crucible::ffi::SessionBackend> s) {
  dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41Session&>(*s).SetDraftConfidenceForTest(0.0f);
  return s;
}

static bool BitEqualF32(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

static int ArgmaxRow(const float* p, int n) {
  int best = 0;
  float bv = p[0];
  for (int i = 1; i < n; ++i) {
    if (p[i] > bv) {
      bv = p[i];
      best = i;
    }
  }
  return best;
}

static std::vector<int> MakePrompt(int len, int vocab, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<int> out(static_cast<size_t>(len));
  for (int i = 0; i < len; ++i) out[static_cast<size_t>(i)] = static_cast<int>(rng() % static_cast<uint32_t>(vocab - 4)) + 3;
  return out;
}

// 1. C = 1, 2, 3, 4 AR decode: 0-ULP logit parity vs sequential C = 1 across mixed prompt lengths,
//    window wraps (W=8), ratio=2 compressor boundaries, Engram DEAD=-1 prefix masks, native & BF16 modes.
static void TestArDecodeParity(const DeepseekV41CpuModel& model, const char* label) {
  const int V = model.Config().geom.vocab_size;
  const int prompt_lens[4] = {3, 9, 12, 17};

  for (int C : {1, 2, 3, 4}) {
    std::vector<DeepseekV41CpuState> ref_states;
    std::vector<DeepseekV41CpuState> bat_states;
    std::vector<int> cur_tok(static_cast<size_t>(C), 0);
    for (int b = 0; b < C; ++b) {
      ref_states.push_back(model.CreateState());
      bat_states.push_back(model.CreateState());
      const std::vector<int> prompt = MakePrompt(prompt_lens[b], V, 100u + static_cast<uint32_t>(b * 37));
      // Inject an image-mask span (DEAD=-1 in Engram history) on slot 1 to prove per-slot DEAD preservation.
      std::vector<uint8_t> img_mask(prompt.size(), 0u);
      const std::vector<uint8_t>* mask_ptr = nullptr;
      if (b == 1 && prompt.size() >= 6) {
        img_mask[2] = 1u;
        img_mask[3] = 1u;
        mask_ptr = &img_mask;
      }
      const std::vector<float> r_lg = model.Forward(prompt, ref_states[static_cast<size_t>(b)], false, mask_ptr);
      const std::vector<float> b_lg = model.Forward(prompt, bat_states[static_cast<size_t>(b)], false, mask_ptr);
      CHECK(BitEqualF32(r_lg, b_lg));
      cur_tok[static_cast<size_t>(b)] = ArgmaxRow(r_lg.data(), V);
    }

    for (int step = 0; step < 10; ++step) {
      std::vector<DeepseekV41CpuState*> bat_ptrs(static_cast<size_t>(C));
      for (int b = 0; b < C; ++b) bat_ptrs[static_cast<size_t>(b)] = &bat_states[static_cast<size_t>(b)];
      const std::vector<std::vector<float>> bat_logits = RunDsv41BatchedDecodeRef(model, bat_ptrs, cur_tok);
      CHECK(static_cast<int>(bat_logits.size()) == C);

      for (int b = 0; b < C; ++b) {
        const std::vector<float> ref_lg =
            model.Forward({cur_tok[static_cast<size_t>(b)]}, ref_states[static_cast<size_t>(b)], false);
        if (!BitEqualF32(bat_logits[static_cast<size_t>(b)], ref_lg)) {
          std::fprintf(stderr, "FAIL %s AR C=%d step=%d slot=%d logit mismatch\n", label, C, step, b);
          ++g_failures;
        }
        CHECK(bat_states[static_cast<size_t>(b)].pos == ref_states[static_cast<size_t>(b)].pos);
        cur_tok[static_cast<size_t>(b)] = ArgmaxRow(ref_lg.data(), V);
      }
    }
  }
}

// 2. C = 2, 3, 4 DSpark verify (spec = 3, 5) with independent partial accept lengths (0..5) and
//    per-slot rollback of KV, compressor, indexer, Engram, and DSpark state.
static void TestDsparkVerifyAndRollbackParity(const DeepseekV41CpuModel& model,
                                              const DeepseekV41DsparkCpuModel& dspark, const char* label) {
  const auto& cfg = model.Config();
  const int V = cfg.geom.vocab_size;
  const int prompt_lens[4] = {7, 10, 13, 16};
  const int spec_lens[4] = {5, 3, 5, 4};
  const int forced_accepts[4] = {0, 3, 2, 4};  // keep_steps = accept + 1 in [1..5], plus test keep=0 separately

  for (int C : {2, 3, 4}) {
    std::vector<DeepseekV41CpuState> ref_states;
    std::vector<DeepseekV41CpuState> bat_states;
    std::vector<DeepseekV41DsparkCpuState> ref_mtp;
    std::vector<DeepseekV41DsparkCpuState> bat_mtp;
    std::vector<std::vector<int>> ar_toks(static_cast<size_t>(C));
    std::vector<std::vector<std::vector<float>>> ar_step_logits(static_cast<size_t>(C));

    for (int b = 0; b < C; ++b) {
      ref_states.push_back(model.CreateState());
      bat_states.push_back(model.CreateState());
      ref_mtp.push_back(dspark.CreateState());
      bat_mtp.push_back(dspark.CreateState());
      const std::vector<int> prompt = MakePrompt(prompt_lens[b], V, 500u + static_cast<uint32_t>(b * 41));

      std::vector<float> ref_taps, bat_taps;
      const std::vector<float> r_lg =
          model.Forward(prompt, ref_states[static_cast<size_t>(b)], false, nullptr, &ref_taps);
      const std::vector<float> b_lg =
          model.Forward(prompt, bat_states[static_cast<size_t>(b)], false, nullptr, &bat_taps);
      CHECK(BitEqualF32(r_lg, b_lg));
      dspark.UpdateKvFromTarget(ref_taps, prompt_lens[b], ref_mtp[static_cast<size_t>(b)]);
      dspark.UpdateKvFromTarget(bat_taps, prompt_lens[b], bat_mtp[static_cast<size_t>(b)]);

      int tok = ArgmaxRow(r_lg.data(), V);
      ar_toks[static_cast<size_t>(b)].push_back(tok);
      // Generate ground-truth AR sequence for 14 steps using ref_states.
      DeepseekV41CpuState ar_copy = ref_states[static_cast<size_t>(b)];
      for (int s = 0; s < 14; ++s) {
        const std::vector<float> lg = model.Forward({tok}, ar_copy, false);
        ar_step_logits[static_cast<size_t>(b)].push_back(lg);
        tok = ArgmaxRow(lg.data(), V);
        ar_toks[static_cast<size_t>(b)].push_back(tok);
      }
    }

    // Check ProposeBlockBatch matches solo ProposeBlock 0-ULP (same draft tokens & exact confidences).
    std::vector<int> seeds(static_cast<size_t>(C));
    std::vector<const DeepseekV41DsparkCpuState*> mtp_ptrs(static_cast<size_t>(C));
    std::vector<int> max_d(static_cast<size_t>(C));
    for (int b = 0; b < C; ++b) {
      seeds[static_cast<size_t>(b)] = ar_toks[static_cast<size_t>(b)][0];
      mtp_ptrs[static_cast<size_t>(b)] = &bat_mtp[static_cast<size_t>(b)];
      max_d[static_cast<size_t>(b)] = spec_lens[b];
    }
    const std::vector<DsparkProposal> bat_props = dspark.ProposeBlockBatch(seeds, mtp_ptrs, max_d, 0.0f, true);
    CHECK(static_cast<int>(bat_props.size()) == C);
    for (int b = 0; b < C; ++b) {
      const DsparkProposal ref_prop =
          dspark.ProposeBlock(seeds[static_cast<size_t>(b)], ref_mtp[static_cast<size_t>(b)], max_d[static_cast<size_t>(b)],
                              0.0f, true);
      CHECK(bat_props[static_cast<size_t>(b)].draft_tokens == ref_prop.draft_tokens);
      CHECK(BitEqualF32(bat_props[static_cast<size_t>(b)].confidences, ref_prop.confidences));
      CHECK(bat_props[static_cast<size_t>(b)].confidence_keep_len == ref_prop.confidence_keep_len);
    }

    // Build heterogeneous verify inputs where each slot has a distinct spec length AND forced accept count.
    std::vector<Dsv41HostBatchSlot> vslots(static_cast<size_t>(C));
    std::vector<std::vector<float>> bat_taps(static_cast<size_t>(C));
    std::vector<DeepseekV41CpuState::VerifyStepTrace> bat_traces(static_cast<size_t>(C));
    std::vector<int> keep_per_slot(static_cast<size_t>(C));

    for (int b = 0; b < C; ++b) {
      const int k_draft = spec_lens[b];
      const int accept = std::min(forced_accepts[b], k_draft);
      keep_per_slot[static_cast<size_t>(b)] = accept + 1;
      vslots[static_cast<size_t>(b)].state = &bat_states[static_cast<size_t>(b)];
      vslots[static_cast<size_t>(b)].out_dspark_taps = &bat_taps[static_cast<size_t>(b)];
      vslots[static_cast<size_t>(b)].out_trace = &bat_traces[static_cast<size_t>(b)];
      vslots[static_cast<size_t>(b)].input_ids.resize(static_cast<size_t>(k_draft + 1));
      for (int i = 0; i <= k_draft; ++i) {
        if (i <= accept) {
          vslots[static_cast<size_t>(b)].input_ids[static_cast<size_t>(i)] = ar_toks[static_cast<size_t>(b)][static_cast<size_t>(i)];
        } else {
          vslots[static_cast<size_t>(b)].input_ids[static_cast<size_t>(i)] =
              (ar_toks[static_cast<size_t>(b)][static_cast<size_t>(i)] + 19) % (V - 4) + 3;
        }
      }
    }

    const std::vector<std::vector<float>> vlogits = RunDsv41BatchedVerifyRef(model, vslots);
    CHECK(static_cast<int>(vlogits.size()) == C);

    // Verify 0-ULP parity on every matching prefix row AND roll back each slot independently.
    std::vector<Dsv41HostDsparkUpdateSlot> upd_slots(static_cast<size_t>(C));
    for (int b = 0; b < C; ++b) {
      const int keep = keep_per_slot[static_cast<size_t>(b)];
      for (int i = 0; i < keep; ++i) {
        std::vector<float> got(vlogits[static_cast<size_t>(b)].begin() + static_cast<ptrdiff_t>(i * V),
                               vlogits[static_cast<size_t>(b)].begin() + static_cast<ptrdiff_t>((i + 1) * V));
        if (!BitEqualF32(got, ar_step_logits[static_cast<size_t>(b)][static_cast<size_t>(i)])) {
          std::fprintf(stderr, "FAIL %s Verify C=%d slot=%d row=%d logit mismatch\n", label, C, b, i);
          ++g_failures;
        }
      }
      bat_states[static_cast<size_t>(b)].RestoreVerifyStep(bat_traces[static_cast<size_t>(b)], keep, cfg);
      CHECK(bat_states[static_cast<size_t>(b)].pos == prompt_lens[b] + keep);
      upd_slots[static_cast<size_t>(b)] = {&bat_mtp[static_cast<size_t>(b)], &bat_taps[static_cast<size_t>(b)], keep};

      // Also advance ref_states + ref_mtp sequentially by `keep` AR steps to verify DSpark KV parity.
      for (int i = 0; i < keep; ++i) {
        std::vector<float> rtaps;
        (void)model.Forward({ar_toks[static_cast<size_t>(b)][static_cast<size_t>(i)]},
                            ref_states[static_cast<size_t>(b)], false, nullptr, &rtaps);
        dspark.UpdateKvFromTarget(rtaps, 1, ref_mtp[static_cast<size_t>(b)]);
      }
    }
    dspark.UpdateKvFromTargetBatched(upd_slots);

    // Post-rollback: verify next batched DSpark proposal AND 8 subsequent batched AR turns are 0-ULP identical!
    for (int b = 0; b < C; ++b) {
      const int keep = keep_per_slot[static_cast<size_t>(b)];
      seeds[static_cast<size_t>(b)] = ar_toks[static_cast<size_t>(b)][static_cast<size_t>(keep)];
      CHECK(bat_mtp[static_cast<size_t>(b)].pos == ref_mtp[static_cast<size_t>(b)].pos);
    }
    const std::vector<DsparkProposal> post_props = dspark.ProposeBlockBatch(seeds, mtp_ptrs, max_d, 0.0f, true);
    for (int b = 0; b < C; ++b) {
      const DsparkProposal ref_prop =
          dspark.ProposeBlock(seeds[static_cast<size_t>(b)], ref_mtp[static_cast<size_t>(b)],
                              max_d[static_cast<size_t>(b)], 0.0f, true);
      CHECK(post_props[static_cast<size_t>(b)].draft_tokens == ref_prop.draft_tokens);
      CHECK(BitEqualF32(post_props[static_cast<size_t>(b)].confidences, ref_prop.confidences));
    }

    for (int step = 0; step < 8; ++step) {
      std::vector<DeepseekV41CpuState*> bat_ptrs(static_cast<size_t>(C));
      std::vector<int> step_toks(static_cast<size_t>(C));
      for (int b = 0; b < C; ++b) {
        bat_ptrs[static_cast<size_t>(b)] = &bat_states[static_cast<size_t>(b)];
        step_toks[static_cast<size_t>(b)] = ar_toks[static_cast<size_t>(b)][static_cast<size_t>(keep_per_slot[static_cast<size_t>(b)] + step)];
      }
      const std::vector<std::vector<float>> lg_b = RunDsv41BatchedDecodeRef(model, bat_ptrs, step_toks);
      for (int b = 0; b < C; ++b) {
        const size_t idx = static_cast<size_t>(keep_per_slot[static_cast<size_t>(b)] + step);
        if (!BitEqualF32(lg_b[static_cast<size_t>(b)], ar_step_logits[static_cast<size_t>(b)][idx])) {
          std::fprintf(stderr, "FAIL %s PostRollback C=%d slot=%d step=%d logit mismatch\n", label, C, b, step);
          ++g_failures;
        }
      }
    }
  }
}

// 3. Mixed batch: heterogeneous MoE routing (think_moe_top_k + alpha_norm) + mixed AR/DSpark lengths +
//    different slot_context and prompt positions in both direct BatchedForward AND DeepseekV41HostSession.
static void TestMixedBatchAndSessionParity(const std::string& ckpt_dir, const DeepseekV41CpuModel& model) {
  const int V = model.Config().geom.vocab_size;

  // 3a. Direct BatchedForward with 4 different (top_k, alpha_norm) routes AND mixed row counts (1, 6, 1, 4).
  const Dsv41MoeRoute routes[4] = {
      {0, false},  // native k=2, alpha_norm=false
      {4, false},  // k=4, alpha_norm=false
      {6, true},   // k=6, alpha_norm=true (Eq. 4 denom Z_2)
      {3, true},   // k=3, alpha_norm=true
  };
  const int row_counts[4] = {1, 6, 1, 4};
  const int prompt_lens[4] = {5, 10, 13, 18};

  std::vector<DeepseekV41CpuState> ref_states;
  std::vector<DeepseekV41CpuState> bat_states;
  ref_states.reserve(4);
  bat_states.reserve(4);
  std::vector<Dsv41HostBatchSlot> slots(4);
  for (int b = 0; b < 4; ++b) {
    ref_states.push_back(model.CreateState());
    bat_states.push_back(model.CreateState());
    const std::vector<int> prompt = MakePrompt(prompt_lens[b], V, 900u + static_cast<uint32_t>(b * 29));
    (void)model.Forward(prompt, ref_states[static_cast<size_t>(b)], false, nullptr, nullptr, nullptr, routes[b]);
    (void)model.Forward(prompt, bat_states[static_cast<size_t>(b)], false, nullptr, nullptr, nullptr, routes[b]);
    slots[static_cast<size_t>(b)].input_ids = MakePrompt(row_counts[b], V, 1100u + static_cast<uint32_t>(b * 17));
    slots[static_cast<size_t>(b)].moe_route = routes[b];
  }
  for (int b = 0; b < 4; ++b) {
    slots[static_cast<size_t>(b)].state = &bat_states[static_cast<size_t>(b)];
  }
  const std::vector<std::vector<float>> bat_out = RunDsv41BatchedVerifyRef(model, slots);
  for (int b = 0; b < 4; ++b) {
    const std::vector<float> ref_out = model.Forward(
        slots[static_cast<size_t>(b)].input_ids, ref_states[static_cast<size_t>(b)], /*full_logits=*/true, nullptr,
        nullptr, nullptr, routes[b]);
    CHECK(BitEqualF32(bat_out[static_cast<size_t>(b)], ref_out));
  }

  // 3b. Full DeepseekV41HostSession mixed batch:
  //     Slot 0: greedy AR (spec=0), slot_context=64
  //     Slot 1: sampled DSpark spec=5, slot_context=128
  //     Slot 2: think_moe_top_k=6 + alpha_norm=true (Thinking phase), spec=4, slot_context=96
  //     Slot 3: sampled DSpark spec=3, slot_context=160
  crucible::ffi::LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 256;
  lc.prefill_rows = 32;
  auto engine = std::make_unique<crucible::ffi::deepseekv41::DeepseekV41HostEngine>(lc);

  crucible::ffi::SessionConfig sc;
  sc.slots = 4;
  sc.slot_contexts = {64, 128, 96, 160};
  auto bat_sess = KeepAllDrafts(engine->CreateSession(sc));

  std::vector<crucible::ffi::OpenRequest> reqs(4);
  reqs[0].ids = MakePrompt(7, V, 2001u);
  reqs[0].max_tokens = 12;
  reqs[0].temperature = 0.0;
  reqs[0].spec = 0;
  reqs[0].slot_context = 64;

  reqs[1].ids = MakePrompt(10, V, 2002u);
  reqs[1].max_tokens = 14;
  reqs[1].temperature = 0.8;
  reqs[1].top_k = 16;
  reqs[1].top_p = 0.9;
  reqs[1].seed = 777;
  reqs[1].spec = 5;
  reqs[1].slot_context = 128;

  reqs[2].ids = MakePrompt(13, V, 2003u);
  reqs[2].max_tokens = 14;
  reqs[2].temperature = 0.0;
  reqs[2].spec = 4;
  reqs[2].slot_context = 96;
  reqs[2].phases.in_thinking = true;
  reqs[2].phases.think_end_id = 3;
  reqs[2].phases.think_moe_top_k = 6;
  reqs[2].phases.think_moe_alpha_norm = true;

  reqs[3].ids = MakePrompt(16, V, 2004u);
  reqs[3].max_tokens = 12;
  reqs[3].temperature = 0.7;
  reqs[3].top_k = 20;
  reqs[3].repetition_penalty = 1.1;
  reqs[3].seed = 999;
  reqs[3].spec = 3;
  reqs[3].slot_context = 160;

  // Run 4 solo oracle sessions independently.
  std::vector<std::vector<int>> ref_tokens(4);
  std::vector<bool> ref_stopped(4, false);
  for (int b = 0; b < 4; ++b) {
    crucible::ffi::SessionConfig solo_sc;
    solo_sc.slots = 1;
    solo_sc.slot_contexts = {reqs[static_cast<size_t>(b)].slot_context};
    auto solo = KeepAllDrafts(engine->CreateSession(solo_sc));
    (void)solo->Open(1, reqs[static_cast<size_t>(b)]);
    bool done = false;
    auto collect = [&](const crucible::ffi::Events& evs) {
      for (const auto& ev : evs) {
        if (ev.kind == CRUCIBLE_EVENT_TOKEN) ref_tokens[static_cast<size_t>(b)].push_back(ev.token);
        if (ev.kind == CRUCIBLE_EVENT_DONE) {
          done = true;
          ref_stopped[static_cast<size_t>(b)] = ev.stopped;
        }
      }
    };
    collect(solo->Prefill(1, {}, 0, {}));
    while (!done) collect(reqs[static_cast<size_t>(b)].spec > 0 ? solo->VerifyStep({1}) : solo->Step({1}));
  }

  // Run all 4 concurrently through batched VerifyStep / Step.
  std::vector<std::vector<int>> bat_tokens(4);
  std::vector<bool> bat_done(4, false);
  std::vector<bool> bat_stopped(4, false);
  auto collect_bat = [&](const crucible::ffi::Events& evs) {
    for (const auto& ev : evs) {
      const size_t b = static_cast<size_t>(ev.request_id - 1);
      if (ev.kind == CRUCIBLE_EVENT_TOKEN) bat_tokens[b].push_back(ev.token);
      if (ev.kind == CRUCIBLE_EVENT_DONE) {
        bat_done[b] = true;
        bat_stopped[b] = ev.stopped;
      }
    }
  };
  for (int b = 0; b < 4; ++b) {
    (void)bat_sess->Open(static_cast<uint64_t>(b + 1), reqs[static_cast<size_t>(b)]);
    collect_bat(bat_sess->Prefill(static_cast<uint64_t>(b + 1), {}, 0, {}));
  }
  int guard = 0;
  while (std::any_of(bat_done.begin(), bat_done.end(), [](bool d) { return !d; }) && guard++ < 64) {
    std::vector<uint64_t> active;
    for (int b = 0; b < 4; ++b) {
      if (!bat_done[static_cast<size_t>(b)]) active.push_back(static_cast<uint64_t>(b + 1));
    }
    // Alternate VerifyStep and Step on even/odd rounds to test both paths in mixed mode.
    const auto events = (guard % 3 == 0) ? bat_sess->Step(active) : bat_sess->VerifyStep(active);
    if (guard == 1) {
      for (uint64_t id : {2, 3, 4}) {
        CHECK(std::ranges::any_of(events, [id](const auto& e) {
          return e.request_id == id && e.kind == CRUCIBLE_EVENT_TOKEN && e.has_draft && e.draft_steps == 1 &&
                 e.draft_proposed > 0 && e.draft_proposed >= e.draft_accepted;
        }));
      }
    }
    collect_bat(events);
  }
  for (int b = 0; b < 4; ++b) {
    CHECK(bat_done[static_cast<size_t>(b)]);
    CHECK(bat_tokens[static_cast<size_t>(b)] == ref_tokens[static_cast<size_t>(b)]);
    CHECK(bat_stopped[static_cast<size_t>(b)] == ref_stopped[static_cast<size_t>(b)]);
  }
}

// 4. Property / fuzz test: randomized C = 1..4 multi-turn schedules with arrivals, completions,
//    evictions, prefix caching, rollbacks, and mixed phases verifying exact sequential equivalence.
static void TestRandomizedPropertyFuzz(const std::string& ckpt_dir, int vocab, uint32_t seed, int rounds) {
  crucible::ffi::LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 256;
  lc.prefill_rows = 32;
  auto engine = std::make_unique<crucible::ffi::deepseekv41::DeepseekV41HostEngine>(lc);

  {
    std::mt19937 rng(seed);
    crucible::ffi::SessionConfig sc;
    sc.slots = 4;
    sc.slot_contexts = {64, 96, 128, 160};
    sc.cache_mib = 4;
    auto bat_sess = KeepAllDrafts(engine->CreateSession(sc));

    struct ActiveOracle {
      uint64_t id = 0;
      crucible::ffi::OpenRequest req;
      std::unique_ptr<crucible::ffi::SessionBackend> solo;
      std::vector<int> bat_tokens;
      std::vector<int> ref_tokens;
      bool bat_done = false;
      bool ref_done = false;
      bool bat_stopped = false;
      bool ref_stopped = false;
    };

    std::map<uint64_t, ActiveOracle> active;
    uint64_t next_id = 1;
    // Shared prefix pool so prefix-cache hits and slot-resume evictions trigger organically.
    const std::vector<int> shared_pfx = MakePrompt(10, vocab, seed + 1u);

    auto drain_solo = [](ActiveOracle& o, const crucible::ffi::Events& evs) {
      for (const auto& ev : evs) {
        if (ev.kind == CRUCIBLE_EVENT_TOKEN) o.ref_tokens.push_back(ev.token);
        if (ev.kind == CRUCIBLE_EVENT_DONE) {
          o.ref_done = true;
          o.ref_stopped = ev.stopped;
        }
      }
    };

    for (int round = 0; round < rounds; ++round) {
      // Randomly arrive new requests while slots are free.
      const int target_active = 1 + static_cast<int>(rng() % 4u);
      while (static_cast<int>(active.size()) < target_active && round < rounds - 6) {
        crucible::ffi::OpenRequest req;
        const bool use_pfx = (rng() % 2u) == 0u;
        const int tail_len = 2 + static_cast<int>(rng() % 10u);
        if (use_pfx) {
          req.ids = shared_pfx;
          const auto tail = MakePrompt(tail_len, vocab, rng());
          req.ids.insert(req.ids.end(), tail.begin(), tail.end());
          req.cache_control = "auto";
        } else {
          req.ids = MakePrompt(3 + tail_len, vocab, rng());
          req.cache_control = (rng() % 3u == 0u) ? "bypass" : "auto";
        }
        req.max_tokens = 2 + static_cast<int>(rng() % 12u);
        const int spec_choices[4] = {0, 1, 3, 5};
        req.spec = spec_choices[rng() % 4u];
        const bool sampled = (rng() % 2u) == 1u;
        if (sampled) {
          req.temperature = 0.6 + 0.4 * static_cast<double>(rng() % 3u) / 2.0;
          req.top_k = 10 + static_cast<int>(rng() % 20u);
          req.top_p = 0.9;
          req.seed = 100 + static_cast<int64_t>(rng() % 10000u);
          if ((rng() % 3u) == 0u) req.repetition_penalty = 1.08;
        } else {
          req.temperature = 0.0;
        }
        const int think_k_choices[4] = {0, 3, 4, 6};
        const int tk = think_k_choices[rng() % 4u];
        if (tk > 0) {
          req.phases.in_thinking = true;
          req.phases.think_end_id = 3;
          req.phases.think_moe_top_k = tk;
          req.phases.think_moe_alpha_norm = (rng() % 2u) == 1u;
        }

        const uint64_t id = next_id++;
        crucible::ffi::SessionConfig solo_sc;
        solo_sc.slots = 1;
        solo_sc.slot_contexts = {160};
        auto solo = KeepAllDrafts(engine->CreateSession(solo_sc));

        ActiveOracle o;
        o.id = id;
        o.req = req;
        o.solo = std::move(solo);

        // Open + prefill both batched session and solo oracle.
        (void)bat_sess->Open(id, req);
        (void)o.solo->Open(1, req);
        {
          const auto evs = bat_sess->Prefill(id, {}, 0, {});
          for (const auto& ev : evs) {
            if (ev.kind == CRUCIBLE_EVENT_TOKEN) o.bat_tokens.push_back(ev.token);
            if (ev.kind == CRUCIBLE_EVENT_DONE) {
              o.bat_done = true;
              o.bat_stopped = ev.stopped;
            }
          }
        }
        drain_solo(o, o.solo->Prefill(1, {}, 0, {}));
        // Finish solo oracle completely up front so we know the exact ground-truth token stream!
        while (!o.ref_done) {
          drain_solo(o, o.req.spec > 0 ? o.solo->VerifyStep({1}) : o.solo->Step({1}));
        }
        if (o.bat_done) {
          CHECK(o.bat_tokens == o.ref_tokens);
          CHECK(o.bat_stopped == o.ref_stopped);
        } else {
          active.emplace(id, std::move(o));
        }
      }

      if (active.empty()) continue;

      // Occasionally close a random active request early (eviction / cancellation).
      if (active.size() >= 2 && (rng() % 9u) == 0u) {
        auto it = active.begin();
        std::advance(it, static_cast<ptrdiff_t>(rng() % active.size()));
        // Prefix emitted so far must still match the oracle prefix bit-for-bit!
        const size_t n = it->second.bat_tokens.size();
        CHECK(n <= it->second.ref_tokens.size());
        CHECK(std::equal(it->second.bat_tokens.begin(), it->second.bat_tokens.end(), it->second.ref_tokens.begin()));
        bat_sess->Close(it->first);
        active.erase(it);
        if (active.empty()) continue;
      }

      // Pick a random non-empty subset (1..active.size()) in shuffled order.
      std::vector<uint64_t> ids;
      for (const auto& kv : active) ids.push_back(kv.first);
      std::shuffle(ids.begin(), ids.end(), rng);
      const size_t take = 1u + (rng() % ids.size());
      ids.resize(take);

      const bool use_verify = (rng() % 3u) != 0u;
      const auto evs = use_verify ? bat_sess->VerifyStep(ids) : bat_sess->Step(ids);

      for (const auto& ev : evs) {
        auto it = active.find(ev.request_id);
        CHECK(it != active.end());
        if (it == active.end()) continue;
        if (ev.kind == CRUCIBLE_EVENT_TOKEN) {
          it->second.bat_tokens.push_back(ev.token);
        } else if (ev.kind == CRUCIBLE_EVENT_DONE) {
          it->second.bat_done = true;
          it->second.bat_stopped = ev.stopped;
        }
      }
      for (auto it = active.begin(); it != active.end();) {
        if (it->second.bat_done) {
          CHECK(it->second.bat_tokens == it->second.ref_tokens);
          CHECK(it->second.bat_stopped == it->second.ref_stopped);
          it = active.erase(it);
        } else {
          ++it;
        }
      }
    }

    // Drain any remaining active requests.
    int drain_guard = 0;
    while (!active.empty() && drain_guard++ < 64) {
      std::vector<uint64_t> ids;
      for (const auto& kv : active) ids.push_back(kv.first);
      const auto evs = bat_sess->VerifyStep(ids);
      for (const auto& ev : evs) {
        auto it = active.find(ev.request_id);
        if (it == active.end()) continue;
        if (ev.kind == CRUCIBLE_EVENT_TOKEN) it->second.bat_tokens.push_back(ev.token);
        if (ev.kind == CRUCIBLE_EVENT_DONE) {
          it->second.bat_done = true;
          it->second.bat_stopped = ev.stopped;
        }
      }
      for (auto it = active.begin(); it != active.end();) {
        if (it->second.bat_done) {
          CHECK(it->second.bat_tokens == it->second.ref_tokens);
          CHECK(it->second.bat_stopped == it->second.ref_stopped);
          it = active.erase(it);
        } else {
          ++it;
        }
      }
    }
    CHECK(active.empty());
  }
}

// 5. Validation & boundary tests: empty batch, duplicate state pointers, duplicate request IDs, unprefilled requests.
static void TestValidationErrors(const std::string& ckpt_dir, const DeepseekV41CpuModel& model,
                                 const DeepseekV41DsparkCpuModel& dspark) {
  auto expect_throws = [](auto&& fn, const char* what) {
    bool threw = false;
    try {
      fn();
    } catch (const std::exception&) {
      threw = true;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL expected exception for %s\n", what);
      ++g_failures;
    }
  };

  auto st = model.CreateState();
  expect_throws([&] { (void)model.BatchedForward({}, false); }, "empty BatchedForward");
  expect_throws(
      [&] {
        std::vector<Dsv41HostBatchSlot> dup(2);
        dup[0].state = &st;
        dup[0].input_ids = {3};
        dup[1].state = &st;
        dup[1].input_ids = {4};
        (void)model.BatchedForward(dup, false);
      },
      "duplicate state ptr in BatchedForward");
  expect_throws(
      [&] {
        auto full_st = model.CreateState();
        full_st.pos = full_st.max_seq_len;
        auto st2 = model.CreateState();
        std::vector<Dsv41HostBatchSlot> ov(2);
        ov[0].state = &full_st;
        ov[0].input_ids = {3};
        ov[1].state = &st2;
        ov[1].input_ids = {4};
        (void)model.BatchedForward(ov, false);
      },
      "seq overflow at max_seq_len in BatchedForward");
  expect_throws(
      [&] {
        auto d1 = dspark.CreateState();
        d1.pos = model.MaxSeqLen();
        std::vector<float> dummy(1024, 0.0f);
        dspark.UpdateKvFromTargetBatched({{&d1, &dummy, std::numeric_limits<int>::max()}});
      },
      "INT_MAX n_rows overflow in UpdateKvFromTargetBatched");

  crucible::ffi::LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 128;
  lc.prefill_rows = 32;
  auto engine = std::make_unique<crucible::ffi::deepseekv41::DeepseekV41HostEngine>(lc);
  crucible::ffi::SessionConfig sc;
  sc.slots = 2;
  auto sess = KeepAllDrafts(engine->CreateSession(sc));
  crucible::ffi::OpenRequest req;
  req.ids = {3, 4, 5, 6};
  req.max_tokens = 4;
  (void)sess->Open(1, req);
  expect_throws([&] { (void)sess->Step({}); }, "empty Step");
  expect_throws([&] { (void)sess->VerifyStep({}); }, "empty VerifyStep");
  expect_throws([&] { (void)sess->Step({1}); }, "unprefilled Step");
  expect_throws([&] { (void)sess->VerifyStep({1}); }, "unprefilled VerifyStep");
  (void)sess->Prefill(1, {}, 0, {});
  expect_throws([&] { (void)sess->Step({1, 1}); }, "duplicate id in Step");
  expect_throws([&] { (void)sess->VerifyStep({1, 1}); }, "duplicate id in VerifyStep");
}

int main() {
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_batched_" + std::to_string(::getpid()));
  fs::remove_all(base);

  // Build both dense and EXL3 synthetic checkpoints (with Engram + DSpark).
  const fs::path dense_dir = base / "dense";
  const fs::path exl3_dir = base / "exl3";
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = false;
    opt.include_dspark = true;
    opt.include_engram = true;
    opt.seed = 20261216u;
    test_util::BuildSyntheticCheckpoint(dense_dir, opt);
  }
  {
    test_util::SyntheticCkptOptions opt;
    opt.use_exl3 = true;
    opt.expert_k = 15;
    opt.shared_k = 2;
    opt.attn_k = 4;
    opt.wo_slice_k = 5;
    opt.head_k = 6;
    opt.include_dspark = true;
    opt.include_engram = true;
    opt.seed = 20261217u;
    test_util::BuildSyntheticCheckpoint(exl3_dir, opt);
  }

  // Dense native + unquantized parity.
  {
    const auto cfg = LoadDeepseekV41Config(dense_dir.string());
    for (bool sim_quant : {true, false}) {
      auto hw = LoadDeepseekV41HostCheckpoint(dense_dir.string());
      auto dw = LoadHostDsparkWeightsFromDir(dense_dir.string(), cfg);
      DeepseekV41CpuModel model(std::move(hw), 256, sim_quant);
      DeepseekV41DsparkCpuModel dspark(model, std::move(dw), sim_quant);
      const char* lbl = sim_quant ? "dense_native" : "dense_bf16";
      TestArDecodeParity(model, lbl);
      TestDsparkVerifyAndRollbackParity(model, dspark, lbl);
    }
    TestRandomizedPropertyFuzz(dense_dir.string(), cfg.geom.vocab_size, 20261216u, 32);
  }

  // EXL3 native parity + mixed batch + randomized property/fuzz.
  {
    const auto cfg = LoadDeepseekV41Config(exl3_dir.string());
    auto hw = LoadDeepseekV41HostCheckpoint(exl3_dir.string());
    auto dw = LoadHostDsparkWeightsFromDir(exl3_dir.string(), cfg);
    DeepseekV41CpuModel model(std::move(hw), 256, /*simulate_act_quant=*/true);
    DeepseekV41DsparkCpuModel dspark(model, std::move(dw), /*simulate_act_quant=*/true);
    TestArDecodeParity(model, "exl3_native");
    TestDsparkVerifyAndRollbackParity(model, dspark, "exl3_native");
    TestMixedBatchAndSessionParity(exl3_dir.string(), model);
    TestRandomizedPropertyFuzz(exl3_dir.string(), cfg.geom.vocab_size, 31415927u, 14);
    TestValidationErrors(exl3_dir.string(), model, dspark);
  }

  fs::remove_all(base);
  if (g_failures > 0) {
    std::fprintf(stderr, "test_deepseekv41_batched: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_batched: PASS\n");
  return 0;
}
