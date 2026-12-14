// Pure-host C++20 tests for DeepSeek-V4.1 DSpark 3-layer speculative drafter (dspark.h),
// fail-closed ValidateDeepseekV41Pack (stream_loader.h), zero-replay 0-ULP rollback across all acceptance counts
// (0..5) and sliding-window/ratio=2-compressor/Engram boundaries, and DeepseekV41HostSession SpecStep vs Step parity.
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/dspark.h"
#include "../../engine/model/deepseekv41/stream_loader.h"
#include "synthetic_ckpt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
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
  auto sess = eng.CreateSession(sc);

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

int main() {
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
