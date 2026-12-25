// GPU test of prefix reuse after a routed thought (think_moe_top_k), on the real GLM session with a synthetic checkpoint.
// The tenant of a request names the experts of its thought (PhaseTenant). When the model closes the thought itself, the
// answer runs with the native experts, so its rows must not serve a later prompt of the tenant:
//   - a thought that closes: the next turn resumes before the close token, and its logits match a cold session.
//   - a thought that stays open, and a request with no route: the next turn resumes from the whole finished turn.
// TestRoutedThoughtSharesNoAnswerRows (test_glm5next_unified_kv.cc) checks the shared pages.
#include "gpu_session_fixture.h"

namespace {

constexpr int kPrompt = 70;      // one full KV page of 64 rows and a part of the next one
constexpr int kNewTokens = 200;  // the answer fills more than one page after the close
// Wrong rows must move the logits. At a gain of 4 they move them by 0.117, 4% of the route effect. At 1, 2, 3, 6 and 8
// the logits were the same with and without the wrong rows.
constexpr float kLinearGain = 4;
// Decoded rows and other prefill chunks give up to 0.0043 without any wrong row, 0.13% of the route effect.
constexpr float kRowTolerance = 0.01f;

OpenRequest ThinkingRequest(int spec, int route_k, int think_end) {
  OpenRequest request;
  std::mt19937 rng(7);
  for (int i = 0; i < kPrompt; ++i) request.ids.push_back(3 + int(rng() % 100));
  request.max_tokens = kNewTokens;
  request.default_stop = false;
  request.temperature = 1;
  request.seed = 41;
  request.spec = spec;
  request.phases.in_thinking = true;
  request.phases.think_end_id = think_end;
  request.phases.think_moe_top_k = route_k;
  return request;
}

SessionConfig Slots(int slots, size_t cache_mib, bool slot_checkpoints) {
  SessionConfig config;
  config.slots = slots;
  config.cache_mib = cache_mib;
  config.host_reserve_mib = 0;
  config.cache_probation = false;
  config.slot_checkpoints = slot_checkpoints;
  return config;
}

GpuTurnResult RunCold(EngineBackend& eng, const OpenRequest& request) {
  auto session = eng.CreateSession(Slots(1, 0, false));
  return RunGpuTurn(eng, dynamic_cast<Glm5NextSessionBase&>(*session), 1, request, {});
}

// Token choices for think_end_id. unused: the turn never samples it. late: the turn samples it first at row close.
struct CloseTokens {
  int unused = -1, late = -1, close = -1;
};
CloseTokens FindCloseTokens(EngineBackend& eng, int route_k) {
  for (int unused = 3; unused < 120; ++unused) {
    const auto tokens = RunCold(eng, ThinkingRequest(0, route_k, unused)).tokens;
    if (std::find(tokens.begin(), tokens.end(), unused) != tokens.end()) continue;
    for (int i = 64; i < 110; ++i) {
      if (std::find(tokens.begin(), tokens.begin() + i, tokens[size_t(i)]) == tokens.begin() + i)
        return {unused, tokens[size_t(i)], kPrompt + i};
    }
  }
  throw std::runtime_error("the probe turns give no close token");
}

float MaxDiff(const GpuTurnResult& a, const GpuTurnResult& b) {
  float diff = 0;
  for (size_t i = 0; i < a.prefill_logits.size(); ++i) diff = std::max(diff, std::fabs(a.prefill_logits[i] - b.prefill_logits[i]));
  return diff;
}

OpenRequest NextTurn(const OpenRequest& first, const GpuTurnResult& finished) {
  OpenRequest next = first;
  next.ids.insert(next.ids.end(), finished.tokens.begin(), finished.tokens.end());
  for (int token : {11, 12, 13, 14, 15}) next.ids.push_back(token);
  next.max_tokens = 4;
  return next;
}

// close: the row of the token that closes the thought, -1 when the whole turn has one route.
void CheckNextTurn(EngineBackend& eng, const char* name, const OpenRequest& first, int close, bool slot_checkpoints) {
  auto session = eng.CreateSession(Slots(2, 32, slot_checkpoints));
  auto& glm = dynamic_cast<Glm5NextSessionBase&>(*session);
  const auto finished = RunGpuTurn(eng, glm, 1, first, {});
  CHECK(finished.opened_cached == 0 && finished.tokens.size() == size_t(kNewTokens));
  const auto at = std::find(finished.tokens.begin(), finished.tokens.end(), first.phases.think_end_id);
  CHECK(close < 0 ? at == finished.tokens.end() : kPrompt + (at - finished.tokens.begin()) == close);

  const OpenRequest next = NextTurn(first, finished);
  const auto cold = RunCold(eng, next);
  OpenRequest unrouted = next;
  unrouted.phases.think_moe_top_k = first.phases.think_moe_top_k ? 0 : 1;
  const float route_effect = MaxDiff(cold, RunCold(eng, unrouted));
  const auto cached = RunGpuTurn(eng, glm, 2, next, {});
  const float diff = MaxDiff(cached, cold);
  std::printf("%s spec=%d checkpoints=%d: close=%d cached=%llu logit_diff=%.3g route_effect=%.3g\n", name, first.spec,
              slot_checkpoints, close, (unsigned long long)cached.opened_cached, double(diff), double(route_effect));
  CHECK(route_effect > 1 && diff < kRowTolerance * route_effect);
  const uint64_t whole = first.ids.size() + finished.tokens.size() - 1;  // no pass consumes the last token
  CHECK(close < 0 ? cached.opened_cached == whole : cached.opened_cached > 0 && cached.opened_cached <= uint64_t(close));
}

}  // namespace

int main() {
  try {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices <= 0) {
      std::fprintf(stderr, "test_glm5next_routed_thought_gpu: no HIP GPU visible\n");
      return 2;
    }
    ScopedDir tmp(fs::temp_directory_path() / ("crucible_glm5next_routed_thought_" + std::to_string(::getpid())));
    const fs::path checkpoint = tmp.path / "ckpt";
    const CheckpointOptions options{.max_positions = 1024, .linear_gain = kLinearGain, .second_moe_layer = true};
    WriteSyntheticExl3Checkpoint(checkpoint, options);
    LoadConfig load;
    load.checkpoint = checkpoint.string();
    load.context = options.max_positions;
    load.prefill_rows = 8;
    load.mtp_window = 16;
    auto eng = LoadEngineBackend(load);
    const auto routed = FindCloseTokens(*eng, 1), native = FindCloseTokens(*eng, 0);
    for (int spec : {0, 2}) {
      for (bool slot_checkpoints : {false, true}) {
        CheckNextTurn(*eng, "closed thought", ThinkingRequest(spec, 1, routed.late), routed.close, slot_checkpoints);
        CheckNextTurn(*eng, "open thought", ThinkingRequest(spec, 1, routed.unused), -1, slot_checkpoints);
        CheckNextTurn(*eng, "no route", ThinkingRequest(spec, 0, native.unused), -1, slot_checkpoints);
      }
    }
    if (g_failures) {
      std::fprintf(stderr, "test_glm5next_routed_thought_gpu: %d failures\n", g_failures);
      return 1;
    }
    std::printf("ALL test_glm5next_routed_thought_gpu PASSED (exact=%d)\n", crucible::NumericsExact() ? 1 : 0);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_glm5next_routed_thought_gpu FAILED: %s\n", e.what());
    return 1;
  }
}
