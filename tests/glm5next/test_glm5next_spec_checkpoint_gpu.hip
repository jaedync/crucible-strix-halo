// GPU test of the prefix cache after a turn that ends inside a speculative pass, on the real GLM session with a synthetic
// checkpoint. The pass runs 1 + k rows and the target accepts n of the k drafts. The finished turn must leave the state
// after its 1 + n kept rows, so that the next turn resumes from the last consumed token:
//   - the turn stops with n == 0, 0 < n < k and n == k, or ends at max_tokens (always n == k).
//   - alone (SpecStep), beside a peer that goes on, and beside a peer that ends in the same pass (VerifyStep).
// The resumed logits match a cold session. In exact mode the next turn is the same as after two other ways to the same
// state: a turn without drafts, and a longer turn that the client closed there between two passes.
// A bypass turn keeps nothing, and a turn whose routed thought closed keeps no row behind the close token.
#include "gpu_session_fixture.h"

#include <array>
#include <functional>
#include <map>

namespace {

constexpr int kNewTokens = 48;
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
  bool next_page = false;  // the last pass writes rows of two pages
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

// Runs the requests side by side. VerifyStep takes SpecStep when one request is left. close_at: close each request
// after the pass that gives it this many tokens.
std::vector<Turn> Run(EngineBackend& eng, SessionBackend& session, const Requests& requests, size_t close_at = SIZE_MAX) {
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
    for (uint64_t id : std::vector(live)) {
      if (turns.at(id).tokens.size() >= close_at) glm.Close(id), std::erase(live, id);
    }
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
  request.lookup_min = 1;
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
  next.max_tokens = 40;
  next.stop_ids.clear();
  next.cache_control = "auto";
  return next;
}

float MaxDiff(const Turn& a, const Turn& b) {
  float diff = 0;
  for (size_t i = 0; i < a.prefill_logits.size(); ++i) diff = std::max(diff, std::fabs(a.prefill_logits[i] - b.prefill_logits[i]));
  return diff;
}

// Visits the ends that a stop token or max_tokens can force on the passes of a turn, from row min_tokens on. run gives the
// turn of a request, and want picks the passes by their number of tokens and next_page. The drafts of a pass are the difference between
// a turn that stops there and one that stops a pass before.
void VisitEnds(const OpenRequest& request, const std::function<Turn(const OpenRequest&)>& run, int min_tokens,
               const std::function<bool(int, bool)>& want, const std::function<void(End)>& visit) {
  const Turn whole = run(request);
  size_t end = whole.tokens.size();
  for (int n : whole.calls) end -= size_t(n);
  // The turn that stops on the token before position n, unless that token came earlier too.
  const auto stop_at = [&](size_t n) -> std::optional<std::pair<OpenRequest, Turn>> {
    const auto last = whole.tokens.begin() + std::ptrdiff_t(n) - 1;
    if (std::find(whole.tokens.begin(), last, *last) != last) return std::nullopt;
    OpenRequest stopping = request;
    stopping.stop_ids = {*last};
    Turn turn = run(stopping);
    CHECK(turn.done.stopped && std::equal(turn.tokens.begin(), turn.tokens.end(), whole.tokens.begin(), last + 1));
    return std::pair(std::move(stopping), std::move(turn));
  };
  for (size_t c = 0; c + 1 < whole.calls.size(); ++c) {
    const int emitted = whole.calls[c];
    const size_t before = end;
    end += size_t(emitted);
    const size_t row = request.ids.size() + end - 2;  // the last row that the pass keeps
    const bool next_page = row / 64 != (row + 1 - size_t(emitted)) / 64;
    if (c == 0 || int(end) <= min_tokens || !want(emitted, next_page)) continue;
    if (emitted > 1) {
      OpenRequest shorter = request;
      shorter.max_tokens = int(end);
      visit({std::move(shorter), emitted - 1, emitted - 1, next_page});
    }
    const auto previous = stop_at(before);
    auto last = previous ? stop_at(end) : std::nullopt;
    if (!last || last->second.calls.size() != previous->second.calls.size() + 1) continue;
    const int drafts = int(last->second.done.draft_proposed - previous->second.done.draft_proposed);
    if (drafts > 0) visit({std::move(last->first), drafts, last->second.calls.back() - 1, next_page});
  }
}

struct Coverage {
  std::map<std::string, int> kinds;
  int next_page = 0;  // turns whose last pass wrote rows of two pages
  int copied = 0;     // turns whose last pass had more drafts than spec allows, so they came from the prompt lookup
  int closed = 0;     // turns compared with a closed one
  float cold_diff = 0;
  void Print(const char* name) const {
    std::printf("%s: next_page=%d copied=%d closed=%d cold_diff=%.3g", name, next_page, copied, closed, double(cold_diff));
    for (const auto& [kind, count] : kinds) std::printf(" [%s: %d]", kind.c_str(), count);
    std::printf("\n");
  }
};

// The turn of finished ended. Its next turn must resume from every consumed token, with the state of a turn without drafts.
// session has the finished turn. The turn to compare with runs in cold_session.
void CheckResume(EngineBackend& eng, SessionBackend& session, SessionBackend& cold_session, const End& end,
                 const Turn& finished, Coverage& coverage) {
  const OpenRequest& first = end.request;
  const char* kind = end.Kind();
  const OpenRequest next = NextTurn(first, finished);
  const uint64_t whole = first.ids.size() + finished.tokens.size() - 1;  // no pass consumes the last token
  const Turn warm = Run(eng, session, {next})[0], cold = RunCold(eng, cold_session, {next});
  const auto plain_session = NewSession(eng, 32);
  const Turn plain = Run(eng, *plain_session, {WithoutDrafts(first)})[0];
  const Turn plain_next = Run(eng, *plain_session, {WithoutDrafts(next)})[0];
  OpenRequest longer = first;
  longer.stop_ids.clear();
  longer.max_tokens += 16;
  const auto closed_session = NewSession(eng, 32);
  const Turn closed = Run(eng, *closed_session, {longer}, finished.tokens.size())[0];
  if (closed.tokens == finished.tokens) {
    const Turn after = Run(eng, *closed_session, {next})[0];
    CHECK(after.cached == whole);
    // MTP rows change only the drafts, so compare the draft counts too. Small differences in the rows can stay hidden.
    if (crucible::NumericsExact()) {
      CHECK(warm.prefill_logits == after.prefill_logits && warm.tokens == after.tokens && warm.calls == after.calls);
      CHECK(warm.done.draft_proposed == after.done.draft_proposed && warm.done.draft_accepted == after.done.draft_accepted);
    }
    ++coverage.closed;
  }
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
  coverage.copied += end.drafts > first.spec;
  coverage.next_page += end.next_page;
}

OpenRequest Peer(OpenRequest request) {
  request.tenant[0] ^= 0x55;
  return request;
}

void CheckEnds(EngineBackend& eng, int spec, int lookup) {
  constexpr int kPerKind = 2, kSeeds = 40;
  const std::array kinds{"stop, none accepted", "stop, some accepted", "stop, all accepted", "max_tokens"};
  Coverage alone, beside, together;
  const auto cold = NewSession(eng, 32);
  const auto missing = [&](Coverage& c, const char* kind) { return c.kinds[kind] < kPerKind; };
  const auto wanted = [&](Coverage& c) {
    return [&](int emitted, bool next_page) {
      if (next_page && c.next_page == 0) return true;
      if (emitted == 1) return missing(c, kinds[0]);
      return missing(c, kinds[1]) || missing(c, kinds[2]) || missing(c, kinds[3]);
    };
  };
  const auto useful = [&](Coverage& c, const End& end) {
    return missing(c, end.Kind()) || (end.next_page && c.next_page == 0);
  };
  const auto full = [&](Coverage& c) {
    return c.next_page > 0 && std::ranges::none_of(kinds, [&](const char* k) { return missing(c, k); });
  };
  for (int seed = 1; seed <= kSeeds && !(full(alone) && full(beside)); ++seed) {
    const OpenRequest first = FirstTurn(seed, spec, lookup);
    OpenRequest longer = Peer(FirstTurn(seed + 1000, spec, lookup));
    longer.max_tokens = kNewTokens + 16;
    const auto solo = [&](const OpenRequest& r) { return RunCold(eng, *cold, {r}); };
    if (!full(alone)) VisitEnds(first, solo, 0, wanted(alone), [&](const End& end) {
      if (!useful(alone, end)) return;
      const auto session = NewSession(eng, 32);
      const Turn turn = Run(eng, *session, {end.request})[0];
      CheckResume(eng, *session, *cold, end, turn, alone);
      const auto twins_session = NewSession(eng, 32);
      const Requests twins{end.request, Peer(end.request)};
      const auto pair = Run(eng, *twins_session, twins);
      for (size_t i = 0; i < 2; ++i) {
        CheckResume(eng, *twins_session, *cold, {twins[i], end.drafts, end.accepted, end.next_page}, pair[i], together);
      }
    });
    const auto with_peer = [&](const OpenRequest& r) { return RunCold(eng, *cold, {r, longer}); };
    if (!full(beside)) VisitEnds(first, with_peer, 0, wanted(beside), [&](const End& end) {
      if (!useful(beside, end)) return;
      const auto session = NewSession(eng, 32);
      const auto pair = Run(eng, *session, {end.request, longer});
      CHECK(pair[0].calls.size() < pair[1].calls.size());
      CheckResume(eng, *session, *cold, end, pair[0], beside);
      Coverage peer;
      CheckResume(eng, *session, *cold, {longer}, pair[1], peer);
    });
  }
  std::printf("spec=%d lookup=%d\n", spec, lookup);
  alone.Print("  alone"), beside.Print("  beside a longer turn"), together.Print("  two ends in one pass");
  CHECK(full(alone) && full(beside) && alone.closed > 0 && beside.closed > 0);
  CHECK((alone.copied > 0 && beside.copied > 0) == (lookup > spec));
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
    VisitEnds(first, run, kClose + 2, [&](int, bool) { return checked < 4; }, [&](const End& end) {
      if (++checked > 4) return;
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
    });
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
    CheckEnds(*eng, /*spec=*/3, /*lookup=*/0);
    CheckEnds(*eng, /*spec=*/1, /*lookup=*/7);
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
