// GPU test of the prefix cache after a turn that ends inside a speculative pass, on the real GLM session with a synthetic
// checkpoint. The pass runs 1 + k rows and the target accepts n of the k drafts. The finished turn must leave the state
// after its 1 + n kept rows, so that the next turn resumes from the last consumed token:
//   - the turn stops with n == 0, 0 < n < k and n == k, or ends at max_tokens (always n == k).
//   - alone (SpecStep), beside a peer that goes on, and beside a peer that ends in the same pass (VerifyStep).
// The resumed logits match a cold session, and in exact mode they are the logits after the same turn without drafts.
// A bypass turn keeps nothing, and a turn whose routed thought closed keeps no row behind the close token.
#include "gpu_session_fixture.h"

#include <array>
#include <functional>
#include <map>

namespace {

constexpr int kNewTokens = 64;
// Decoded rows and prefill chunks round differently, as after a turn without drafts.
constexpr float kRowTolerance = 0.03f;

struct Turn {
  std::vector<int> tokens;
  std::vector<int> calls;  // tokens of each decode call
  std::vector<float> prefill_logits;
  uint64_t cached = 0;
  Event done;
};

struct End {
  OpenRequest request;
  int drafts = 0, accepted = 0;
  const char* Kind() const {
    if (!request.stop_ids.size()) return "max_tokens";
    return accepted == drafts ? "stop, all accepted" : accepted ? "stop, some accepted" : "stop, none accepted";
  }
};

using Session = std::unique_ptr<SessionBackend>;
using Requests = std::vector<OpenRequest>;

Session NewSession(EngineBackend& eng, int cache_mib) {
  SessionConfig config;
  config.slots = 2;
  config.cache_mib = cache_mib;
  config.host_reserve_mib = 0;
  config.cache_probation = false;
  return eng.CreateSession(config);
}

// Runs the requests side by side. VerifyStep takes SpecStep when one request is left.
std::vector<Turn> Run(EngineBackend& eng, SessionBackend& session, const Requests& requests) {
  static uint64_t next_id = 0;
  auto& glm = dynamic_cast<Glm5NextSessionBase&>(session);
  std::map<uint64_t, Turn> turns;
  std::vector<uint64_t> ids, live;
  const auto ingest = [&](const Events& events) {
    std::map<uint64_t, int> count;
    for (const auto& ev : events) {
      CHECK(ev.kind == CRUCIBLE_EVENT_TOKEN || ev.kind == CRUCIBLE_EVENT_DONE);
      auto& turn = turns.at(ev.request_id);
      CHECK(turn.done.kind == 0);
      if (ev.kind == CRUCIBLE_EVENT_TOKEN) turn.tokens.push_back(ev.token), ++count[ev.request_id];
      if (ev.kind == CRUCIBLE_EVENT_DONE) turn.done = ev, std::erase(live, ev.request_id);
    }
    return count;
  };
  for (const auto& request : requests) {
    const uint64_t id = ++next_id;
    ids.push_back(id), live.push_back(id);
    auto& turn = turns[id];
    turn.cached = glm.OpenWithImages(id, request, {}).at(0).cached_tokens;
    std::optional<size_t> cursor;
    while (!cursor || *cursor < request.ids.size()) ingest(glm.PrefillChunk(id, request.ids.size(), cursor));
    turn.prefill_logits.resize(size_t(eng.Info().vocab));
    eng.CopyLogits(0, 1, turn.prefill_logits.data());
  }
  while (!live.empty()) {
    for (const auto& [id, n] : ingest(glm.VerifyStep(std::vector(live)))) turns.at(id).calls.push_back(n);
  }
  std::vector<Turn> out;
  for (uint64_t id : ids) out.push_back(std::move(turns.at(id)));
  return out;
}

// Runs without the prefix cache: a bypass request restores nothing and keeps nothing.
Turn RunCold(EngineBackend& eng, SessionBackend& session, Requests requests) {
  for (auto& request : requests) request.cache_control = "bypass";
  Turn turn = Run(eng, session, requests)[0];
  CHECK(turn.cached == 0);
  return turn;
}

OpenRequest FirstTurn(int seed, int spec, int lookup) {
  OpenRequest request;
  std::mt19937 rng(static_cast<uint32_t>(seed));
  const int length = 56 + int(rng() % 24);
  for (int i = 0; i < length; ++i) request.ids.push_back(3 + int(rng() % 100));
  request.max_tokens = kNewTokens;
  request.default_stop = false;
  request.temperature = 1;
  request.top_k = 3;
  request.seed = uint64_t(seed);
  request.spec = spec;
  request.lookup = lookup;
  request.lookup_min = 2;
  return request;
}

OpenRequest WithoutDrafts(OpenRequest request) {
  request.spec = request.lookup = 0;
  return request;
}

OpenRequest NextTurn(const OpenRequest& first, const Turn& finished) {
  OpenRequest next = first;
  next.ids.insert(next.ids.end(), finished.tokens.begin(), finished.tokens.end());
  for (int token : {11, 12, 13, 14, 15}) next.ids.push_back(token);
  next.max_tokens = 16;
  next.stop_ids.clear();
  next.cache_control = "auto";
  return next;
}

float MaxDiff(const Turn& a, const Turn& b) {
  float diff = 0;
  for (size_t i = 0; i < a.prefill_logits.size(); ++i) diff = std::max(diff, std::fabs(a.prefill_logits[i] - b.prefill_logits[i]));
  return diff;
}

// The ends that a stop token or max_tokens can force on the passes of a turn, from row min_tokens on. run gives the turn
// of a request. The drafts of a pass are the difference between a turn that stops there and one that stops a pass before.
std::vector<End> FindEnds(const OpenRequest& request, const std::function<Turn(const OpenRequest&)>& run, int min_tokens = 0) {
  const Turn whole = run(request);
  std::vector<End> ends;
  std::optional<Turn> before;
  size_t end = whole.tokens.size();
  for (int n : whole.calls) end -= size_t(n);
  for (size_t c = 0; c + 1 < whole.calls.size(); ++c) {
    const int emitted = whole.calls[c];
    end += size_t(emitted);
    if (emitted > 1 && int(end) > min_tokens) {
      ends.push_back({request, emitted - 1, emitted - 1});
      ends.back().request.max_tokens = int(end);
    }
    const auto last = whole.tokens.begin() + std::ptrdiff_t(end) - 1;
    if (std::find(whole.tokens.begin(), last, *last) != last) {
      before.reset();
      continue;
    }
    OpenRequest stopping = request;
    stopping.stop_ids = {*last};
    Turn turn = run(stopping);
    CHECK(turn.done.stopped && std::equal(turn.tokens.begin(), turn.tokens.end(), whole.tokens.begin(), last + 1));
    if (before && int(end) > min_tokens && turn.calls.size() == before->calls.size() + 1) {
      const int drafts = int(turn.done.draft_proposed - before->done.draft_proposed);
      if (drafts > 0) ends.push_back({std::move(stopping), drafts, turn.calls.back() - 1});
    }
    before = std::move(turn);
  }
  return ends;
}

struct Coverage {
  std::map<std::string, int> kinds;
  int next_page = 0;  // turns whose last pass wrote rows of two pages
  float cold_diff = 0;
  void Print(const char* name) const {
    std::printf("%s: next_page=%d cold_diff=%.3g", name, next_page, double(cold_diff));
    for (const auto& [kind, count] : kinds) std::printf(" [%s: %d]", kind.c_str(), count);
    std::printf("\n");
  }
};

// The turn of finished ended. Its next turn must resume from every consumed token, with the state of a turn without drafts.
// session has the finished turn. The turn to compare with runs in cold_session.
void CheckResume(EngineBackend& eng, SessionBackend& session, SessionBackend& cold_session, const char* kind,
                 const OpenRequest& first, const Turn& finished, Coverage& coverage) {
  const OpenRequest next = NextTurn(first, finished);
  const uint64_t whole = first.ids.size() + finished.tokens.size() - 1;  // no pass consumes the last token
  const Turn warm = Run(eng, session, {next})[0], cold = RunCold(eng, cold_session, {next});
  const auto plain_session = NewSession(eng, 32);
  const Turn plain = Run(eng, *plain_session, {WithoutDrafts(first)})[0];
  const Turn plain_next = Run(eng, *plain_session, {WithoutDrafts(next)})[0];
  const float diff = MaxDiff(warm, cold);
  const bool same_state = warm.prefill_logits == plain_next.prefill_logits && warm.tokens == plain_next.tokens;
  const bool ok = warm.cached == whole && plain_next.cached == whole && finished.tokens == plain.tokens &&
                  diff < kRowTolerance && (same_state || !crucible::NumericsExact());
  CHECK(ok);
  if (!ok) {
    std::fprintf(stderr, "  %s: cached=%llu of %llu (no drafts: %llu) cold_diff=%.3g plain_diff=%.3g tokens=%d\n",
                 kind, (unsigned long long)warm.cached, (unsigned long long)whole, (unsigned long long)plain_next.cached,
                 double(diff), double(MaxDiff(warm, plain_next)), finished.tokens == plain.tokens);
  }
  coverage.cold_diff = std::max(coverage.cold_diff, diff);
  ++coverage.kinds[kind];
  coverage.next_page += (whole - 1) / 64 != (whole - uint64_t(finished.calls.back())) / 64;
}

OpenRequest Peer(OpenRequest request) {
  request.tenant[0] ^= 0x55;
  return request;
}

void CheckEnds(EngineBackend& eng, int spec, int lookup) {
  constexpr int kPerKind = 2, kSeeds = 40;
  const std::array kinds{"stop, none accepted", "stop, some accepted", "stop, all accepted", "max_tokens"};
  const size_t expected = spec > 1 || lookup > 1 ? kinds.size() : kinds.size() - 1;  // k == 1 has no part
  Coverage alone, beside, together;
  const auto cold = NewSession(eng, 32);
  const auto full = [&](const Coverage& c) {
    return c.kinds.size() >= expected && std::ranges::all_of(c.kinds, [](const auto& k) { return k.second >= kPerKind; });
  };
  for (int seed = 1; seed <= kSeeds && !(full(alone) && full(beside)); ++seed) {
    const OpenRequest first = FirstTurn(seed, spec, lookup);
    OpenRequest longer = Peer(FirstTurn(seed + 1000, spec, lookup));
    longer.max_tokens = kNewTokens + 16;
    for (const End& end : FindEnds(first, [&](const auto& r) { return RunCold(eng, *cold, {r}); })) {
      if (alone.kinds[end.Kind()] >= kPerKind) continue;
      const auto session = NewSession(eng, 32);
      const Turn turn = Run(eng, *session, {end.request})[0];
      CheckResume(eng, *session, *cold, end.Kind(), end.request, turn, alone);
      const auto twins_session = NewSession(eng, 32);
      const Requests twins{end.request, Peer(end.request)};
      const auto pair = Run(eng, *twins_session, twins);
      for (size_t i = 0; i < 2; ++i) CheckResume(eng, *twins_session, *cold, end.Kind(), twins[i], pair[i], together);
    }
    const auto with_peer = [&](const auto& r) { return RunCold(eng, *cold, {r, longer}); };
    for (const End& end : FindEnds(first, with_peer)) {
      if (beside.kinds[end.Kind()] >= kPerKind) continue;
      const auto session = NewSession(eng, 32);
      const auto pair = Run(eng, *session, {end.request, longer});
      CHECK(pair[0].calls.size() < pair[1].calls.size());
      CheckResume(eng, *session, *cold, end.Kind(), end.request, pair[0], beside);
      Coverage peer;
      CheckResume(eng, *session, *cold, "peer", longer, pair[1], peer);
    }
  }
  std::printf("spec=%d lookup=%d\n", spec, lookup);
  alone.Print("  alone"), beside.Print("  beside a longer turn"), together.Print("  two ends in one pass");
  CHECK(full(alone) && full(beside));
}

void CheckKeepsNothing(EngineBackend& eng) {
  OpenRequest first = FirstTurn(1, 3, 7);
  first.cache_control = "bypass";
  for (const auto& turns : {Requests{first}, Requests{first, first}}) {
    const auto session = NewSession(eng, 32);
    const Turn finished = Run(eng, *session, turns)[0];
    CHECK(finished.tokens == RunCold(eng, *session, {WithoutDrafts(first)}).tokens);
    CHECK(Run(eng, *session, {NextTurn(first, finished)})[0].cached == 0);
  }
}

// cache_mib 0 selects the default budget of the paged pool. It does not turn the cache off, with or without drafts.
void CheckDefaultBudget(EngineBackend& eng) {
  const OpenRequest first = FirstTurn(1, 3, 7);
  for (const auto& request : {first, WithoutDrafts(first)}) {
    const auto session = NewSession(eng, 0);
    const Turn finished = Run(eng, *session, {request})[0];
    CHECK(Run(eng, *session, {NextTurn(request, finished)})[0].cached == request.ids.size() + finished.tokens.size() - 1);
  }
}

// The answer after a routed thought runs with other experts than the tenant names. A pass that ends the turn there may
// publish no row behind the close token.
void CheckClosedThought(EngineBackend& eng) {
  constexpr int kClose = 12;
  int checked = 0;
  const auto cold_session = NewSession(eng, 32);
  const auto run = [&](const auto& r) { return RunCold(eng, *cold_session, {r}); };
  for (int seed = 1; seed <= 40 && checked < 4; ++seed) {
    OpenRequest first = FirstTurn(seed, 3, 7);
    first.phases.in_thinking = true;
    first.phases.think_moe_top_k = 1;
    first.phases.think_end_id = 2;  // the prompt has ids from 3 on
    const Turn open = run(first);
    const auto close = open.tokens.begin() + kClose;
    if (std::find(open.tokens.begin(), close, *close) != close) continue;
    first.phases.think_end_id = *close;
    for (const End& end : FindEnds(first, run, kClose + 2)) {
      if (++checked > 4) break;
      for (const auto& turns : {Requests{end.request}, Requests{end.request, Peer(end.request)}}) {
        const auto session = NewSession(eng, 32);
        const auto finished = Run(eng, *session, turns);
        for (size_t i = 0; i < turns.size(); ++i) {
          const OpenRequest next = NextTurn(turns[i], finished[i]);
          const Turn warm = Run(eng, *session, {next})[0], cold = run(next);
          const uint64_t limit = first.ids.size() + kClose;
          CHECK(warm.cached > 0 && warm.cached <= limit && MaxDiff(warm, cold) < kRowTolerance);
        }
      }
    }
  }
  std::printf("closed thought: %d ends\n", std::min(checked, 4));
  CHECK(checked >= 4);
}

}  // namespace

int main() {
  try {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices <= 0) {
      std::fprintf(stderr, "test_glm5next_spec_checkpoint_gpu: no HIP GPU visible\n");
      return 2;
    }
    ScopedDir tmp(fs::temp_directory_path() / ("crucible_glm5next_spec_checkpoint_" + std::to_string(::getpid())));
    const fs::path checkpoint = tmp.path / "ckpt";
    const CheckpointOptions options{.max_positions = 1024, .linear_gain = 4, .second_moe_layer = true};
    WriteSyntheticExl3Checkpoint(checkpoint, options);
    LoadConfig load;
    load.checkpoint = checkpoint.string();
    load.context = options.max_positions;
    load.prefill_rows = 32;
    load.mtp_window = 16;
    const auto eng = LoadEngineBackend(load);
    CheckEnds(*eng, /*spec=*/3, /*lookup=*/7);
    CheckEnds(*eng, /*spec=*/3, /*lookup=*/0);
    CheckKeepsNothing(*eng);
    CheckDefaultBudget(*eng);
    CheckClosedThought(*eng);
    if (g_failures) {
      std::fprintf(stderr, "test_glm5next_spec_checkpoint_gpu: %d failures\n", g_failures);
      return 1;
    }
    std::printf("ALL test_glm5next_spec_checkpoint_gpu PASSED (exact=%d)\n", crucible::NumericsExact() ? 1 : 0);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_glm5next_spec_checkpoint_gpu FAILED: %s\n", e.what());
    return 1;
  }
}
