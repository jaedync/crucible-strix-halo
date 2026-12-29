// A sibling that forks its donor at the end of a shared prompt (BatchSession::Open with fork_from) against a cold run of
// the same request. The mock engine computes each row from the page bytes that the slot's bound table reaches and from the
// slot's recurrent state, so a shared tail that one sibling writes, a lost row or a stale state changes the output.
#include "batch_mock_engine.h"
#include "../engine/serve/batch_serve_loop.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>

using namespace crucible;

namespace {

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                                 \
    }                                                                               \
  } while (0)

constexpr uint32_t kSeed = 2166136261u;
uint32_t Mix(uint32_t hash, uint32_t value) { return (hash ^ (value + 1)) * 16777619u; }

// The recurrent state of a slot: a fold of its rows (GDN and PLE) and the raw rows of the open 4-row group.
struct Recurrent {
  uint32_t fold = kSeed;
  std::array<int, 4> raw{};
  size_t rows = 0;
  bool operator==(const Recurrent&) const = default;
};
constexpr size_t kStateBytes = sizeof(Recurrent), kPageBytes = kKvPageTokens * sizeof(int);

struct PagedSlab final : QsaKvSlabBackend {
  using Page = std::array<int, kKvPageTokens>;
  std::map<uint32_t, std::vector<Page>> segments;
  std::vector<Page> overflow;
  std::vector<std::vector<int>> bound;  // -1: the overflow page of the slot
  std::vector<Recurrent> state;
  uint32_t per_segment = 0;
  int copies = 0, state_copies = 0;
  bool refuse_state = false, fail_state = false;

  void ConfigureDynamic(uint32_t pages, uint32_t initial, uint32_t, int slots) override {
    per_segment = pages;
    overflow.resize(size_t(slots)), bound.resize(size_t(slots)), state.resize(size_t(slots));
    for (uint32_t s = 0; s < initial; ++s) TryAllocateKvSegment(s);
  }
  bool TryAllocateKvSegment(uint32_t id) override { return segments.emplace(id, std::vector<Page>(per_segment)).second; }
  void FreeKvSegment(uint32_t id) override { CHECK(segments.erase(id) == 1); }
  void BindSlotPages(int slot, std::span<const int32_t> pages, bool attach_overflow) override {
    bound.at(size_t(slot)).assign(pages.begin(), pages.end());
    if (attach_overflow) bound[size_t(slot)].push_back(-1);
  }
  Page& At(int32_t page) { return segments.at(uint32_t(page) / per_segment).at(uint32_t(page) % per_segment); }
  void CopyPageRows(int32_t dst, int dst_row, int32_t src, int src_row, int count) override {
    const Page from = At(src);
    std::copy_n(from.begin() + src_row, count, At(dst).begin() + dst_row);
    ++copies;
  }
  void CopyFromOverflow(int32_t dst, int slot, int count) override {
    std::copy_n(overflow.at(size_t(slot)).begin(), count, At(dst).begin());
  }
  void ExtractKvPage(int32_t page, uint8_t* host) override { std::memcpy(host, At(page).data(), kPageBytes); }
  void RestoreKvPage(int32_t page, const uint8_t* host) override { std::memcpy(At(page).data(), host, kPageBytes); }
  bool SaveRecurrentCheckpoint(int slot, uint8_t* host) override {
    std::memcpy(host, &state.at(size_t(slot)), kStateBytes);
    return true;
  }
  void RestoreRecurrentCheckpoint(int slot, const uint8_t* host) override {
    std::memcpy(&state.at(size_t(slot)), host, kStateBytes);
  }
  std::function<void(int, int)> on_copy;
  bool CopyRecurrentState(int dst, int src) override {
    if (fail_state) throw std::runtime_error("injected state copy failure");
    if (refuse_state) return false;
    state.at(size_t(dst)) = state.at(size_t(src));
    if (on_copy) on_copy(dst, src);
    ++state_copies;
    return true;
  }
  void Synchronize() override {}
  int& Row(int slot, size_t at) {
    const int32_t page = bound.at(size_t(slot)).at(at / kKvPageTokens);
    return (page < 0 ? overflow.at(size_t(slot)) : At(page))[at % kKvPageTokens];
  }
};

uint32_t RowHash(uint32_t kv, const Recurrent& state) {
  uint32_t hash = Mix(kv, state.fold);
  for (size_t i = 0; i < state.rows % 4; ++i) hash = Mix(hash, uint32_t(state.raw[i]));
  return hash ^ (hash >> 15);
}
void Advance(Recurrent& state, int id) {
  state.raw[state.rows++ % 4] = id;
  state.fold = Mix(state.fold, uint32_t(id));
}
std::vector<float> Scores(uint32_t hash) {
  std::vector<float> scores(16);
  for (uint32_t id = 0; id < 14; ++id) scores[id] = float(Mix(hash, id) % 1000) / 250.f;  // 14 and 15 stay free
  scores[14] = scores[15] = -50.f;
  return scores;
}
int Best(uint32_t hash) {
  const auto scores = Scores(hash);
  return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

struct ForkEngine : MockEngine {
  PagedSlab* slab = nullptr;
  std::vector<uint32_t> out;                     // the last pass's row hashes
  std::map<int, std::vector<uint32_t>> trace;    // per slot: the hash of each decoded or prefilled row
  int rows_run = 0, route = 0, resets = 0;
  // The 2-bit head screen: a screened pass can miss the best token. CopyLogits then runs the full head.
  bool screen = false;
  HeadScreenHint hint = HeadScreenHint::kTopK;
  std::vector<HeadScreenHint> prompt_hints;
  HeadScreenHint SetHeadScreenHint(HeadScreenHint next) { return std::exchange(hint, next); }
  int Greedy(uint32_t hash) const {
    const int best = Best(hash);
    return screen && hint == HeadScreenHint::kGreedy ? (best + 1) % 14 : best;
  }
  std::map<int, std::vector<std::pair<int, bool>>> routes;
  bool normalized = false;
  void SetPhaseRouting(int experts, bool alpha) { route = experts; normalized = alpha; }
  bool scores_on = false;
  bool ServeConfidenceReady() const { return true; }
  void SetServeConfidence(bool on) { scores_on = on; }
  double TokenConfidence(int row) const {
    CHECK(scores_on);
    return 1.0 + double(out.at(size_t(row)) % 1000) / 100;
  }
  void EnableProfile(bool) {}
  void Report(int) {}
  bool HasVision() const { return true; }
  void SetStreamRope(int, RopeMode) {}
  void SetStreamAblate(int, bool) {}
  void Reset() {
    MockEngine::Reset();
    slab->state.at(size_t(selected)) = {};
    trace[selected].clear();
    routes[selected].clear();
    ++resets;
  }
  void RestorePagedPrefixState(int slot, std::span<const int> prefix) { histories[slot].assign(prefix.begin(), prefix.end()); }
  int Row(int slot, int id) {
    auto& hist = histories[slot];
    Recurrent& state = slab->state.at(size_t(slot));
    CHECK(state.rows == hist.size());
    slab->Row(slot, hist.size()) = id;
    hist.push_back(id);
    Advance(state, id);
    uint32_t kv = kSeed;
    for (size_t at = 0; at < hist.size(); ++at) kv = Mix(kv, uint32_t(slab->Row(slot, at)));
    out.push_back(RowHash(Mix(kv, uint32_t(route)), state));
    trace[slot].push_back(out.back());
    routes[slot].emplace_back(route, normalized);
    ++rows_run;
    return Greedy(out.back());
  }
  std::vector<int> Forward(const int* ids, int rows, int, int) {
    out.clear();
    std::vector<int> greedy;
    for (int row = 0; row < rows; ++row) greedy.push_back(Row(selected, ids[row]));
    return greedy;
  }
  std::vector<int> Prefill(const int* ids, int rows, const std::string&, bool predict, const PrefillBetween* = nullptr, int = 0) {
    const auto greedy = Forward(ids, rows, 0, rows);
    if (predict) prompt_hints.push_back(hint);
    out = {out.back()};
    return predict ? std::vector<int>{greedy.back()} : std::vector<int>{};
  }
  std::vector<int> PrefillBatch(const std::vector<PrefillSpan>& spans) {
    std::vector<int> greedy;
    std::vector<uint32_t> last_rows;
    ++prefill_batch_calls;
    for (const auto& span : spans) {
      out.clear();
      int best = 0;
      for (int row = 0; row < span.rows; ++row) best = Row(span.stream, span.tokens[row]);
      greedy.push_back(best), last_rows.push_back(out.back());
    }
    out = last_rows;
    return greedy;
  }
  std::vector<int> ForwardBatch(const std::vector<int>& ids, const std::vector<int>& slots) {
    out.clear();
    std::vector<int> greedy;
    for (size_t row = 0; row < ids.size(); ++row) greedy.push_back(Row(slots[row], ids[row]));
    return greedy;
  }
  std::vector<int> ForwardVerifySpans(const std::vector<VerifySpan>& spans) {
    out.clear();
    std::vector<int> greedy;
    for (const auto& span : spans)
      for (const int id : span.tokens) greedy.push_back(Row(span.stream, id));
    return greedy;
  }
  std::vector<float> CopyLogits(int, int row = 0) const {
    ++copied_logits;
    return Scores(out.at(size_t(row)));
  }
};

// Drafts that are right three times in four. A rejected row leaves the slot's state at the last accepted row.
struct Drafts {
  struct State { int slot; ServeRequest request; std::vector<int> rows; Recurrent before; uint64_t position; };
  ForkEngine& engine;
  std::map<uint64_t, State> states;
  std::mt19937 rng{11};
  int opened_at_end = 0, forks = 0;
  std::vector<int> Propose(uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
    State& s = states.at(id);
    s.rows = {last};
    s.position = position;
    s.before = engine.slab->state.at(size_t(s.slot));
    auto hist = engine.histories.at(s.slot);
    while (s.rows.size() < std::min<size_t>(remaining, size_t(cap) + 1)) {
      Recurrent state;
      uint32_t kv = kSeed;
      hist.push_back(s.rows.back());
      for (const int token : hist) kv = Mix(kv, uint32_t(token)), Advance(state, token);
      s.rows.push_back(rng() % 4 ? Best(RowHash(Mix(kv, uint32_t(engine.route)), state)) : int(rng() % 14));
    }
    return s.rows;
  }
  std::vector<int> Accept(uint64_t id, int first, std::span<const int> greedy) {
    State& s = states.at(id);
    std::vector<int> out;
    for (size_t row = 0; row < s.rows.size(); ++row) {
      out.push_back(s.request.sampling.HostDraw()
                        ? sampling::Draw(engine.CopyLogits(1, first + int(row)), s.request.sampling,
                                         sampling::PenaltyHistory{}, s.position + row)
                        : greedy[row]);
      if (row + 1 < s.rows.size() && out.back() != s.rows[row + 1]) break;
    }
    const size_t rejected = s.rows.size() - out.size();
    auto& hist = engine.histories.at(s.slot);
    auto& trace = engine.trace.at(s.slot);
    hist.resize(hist.size() - rejected);
    trace.resize(trace.size() - rejected);
    Recurrent state = s.before;
    for (size_t row = 0; row < out.size(); ++row) Advance(state, s.rows[row]);
    engine.slab->state.at(size_t(s.slot)) = state;
    return out;
  }
  BatchSpecHooks Hooks() {
    BatchSpecHooks hooks;
    hooks.check = [](const ServeRequest&) { return std::string(); };
    hooks.open = [this](uint64_t id, int slot, const ServeRequest& r, size_t cached) {
      opened_at_end += cached == r.ids.size();
      states[id] = State{slot, r, {}, {}, 0};
    };
    hooks.fork = [this](uint64_t id, uint64_t donor) {
      CHECK(states.contains(id) && states.contains(donor) && states.at(id).slot != states.at(donor).slot);
      ++forks;
    };
    hooks.chunk = [](uint64_t, size_t, int, bool) {};
    hooks.chunk_stacks = [](uint64_t, size_t, int, int, bool) {};
    hooks.first = [](uint64_t, int) {};
    hooks.close = [this](uint64_t id) { states.erase(id); };
    hooks.replay = [](uint64_t) { return 0; };
    hooks.step = [this](uint64_t id, int last, size_t remaining, uint64_t position) {
      const auto rows = Propose(id, last, remaining, position, states.at(id).request.spec);
      return Accept(id, 0, engine.Forward(rows.data(), int(rows.size()), 0, 1));
    };
    hooks.propose = [this](uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
      return VerifySpan{-1, Propose(id, last, remaining, position, cap), 0, 1};
    };
    hooks.accept = [this](uint64_t id, int first, std::span<const int> greedy) { return Accept(id, first, greedy); };
    hooks.settle = [] {};
    return hooks;
  }
};

struct Stream {
  std::vector<int> tokens;
  std::vector<double> scores;
  std::vector<TokenLogprob> first;
  size_t cached = 0;
  bool done = false, paused = false;
};

struct Rig {
  PagedSlab slab;
  std::unique_ptr<QsaUnifiedKvController> pool;
  ForkEngine engine;
  Drafts drafts{engine, {}};
  BatchSession<ForkEngine> session;
  std::map<uint64_t, Stream> streams;
  static QsaKvPoolOptions Options(int slots, uint32_t pages, uint32_t segments) {
    QsaKvPoolOptions opts;
    opts.max_slots = slots;
    opts.pages_per_segment = pages;
    opts.min_segments = 1;
    opts.max_segments = segments;
    opts.page_payload_bytes = opts.page_budget_bytes = kPageBytes;
    opts.recurrent_checkpoint_bytes = kStateBytes;
    opts.cache_budget_bytes = 64 * kStateBytes;
    return opts;
  }
  explicit Rig(int slots = 4, uint32_t pages = 64, uint32_t segments = 1, int prefill = 64)
      : pool(std::make_unique<QsaUnifiedKvController>(slab, Options(slots, pages, segments))), session(Bind(engine), slots) {
    pool->SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
    engine.prefill_rows = prefill;
    session.SetSpecHooks(drafts.Hooks());
    session.SetUnifiedKvPool(pool.get());
    slab.on_copy = [this](int dst, int src) { engine.histories[dst] = engine.histories[src]; };
  }
  ForkEngine& Bind(ForkEngine& e) {
    e.slab = &slab;
    e.context = 1024;
    return e;
  }
  void Note(const std::vector<BatchEvent>& events) {
    for (const auto& event : events) {
      CHECK(!event.error);
      Stream& s = streams[event.request_id];
      if (event.token) {
        if (s.tokens.empty()) s.first = event.logprobs;
        s.tokens.push_back(*event.token);
        if (event.tok_conf) s.scores.push_back(*event.tok_conf);
      }
      s.done |= event.done;
      s.paused |= event.paused;
    }
    pool->Pool().CheckInvariants();
  }
  size_t Open(uint64_t id, const ServeRequest& request, BatchFork fork = {}) {
    streams[id] = {};
    const auto events = session.Open(id, request, true, fork);
    CHECK(events.size() == 1 && !events[0].token && events[0].prompt_tokens == request.ids.size());
    pool->Pool().CheckInvariants();
    return streams[id].cached = events[0].cached_tokens;
  }
  void Prefill(uint64_t id) {
    while (streams[id].tokens.empty() && !streams[id].paused) Note(session.Prefill(id));
  }
  // A donor at the end of its prompt.
  void Donor(uint64_t id, const ServeRequest& request, int children = 1) {
    Open(id, request, {.children = children});
    Prefill(id);
  }
  bool Live(uint64_t id) const { return !streams.at(id).done && !streams.at(id).paused; }
  void Step(std::vector<uint64_t> ids, bool verify = false) {
    std::erase_if(ids, [&](uint64_t id) { return !Live(id); });
    std::vector<uint64_t> plain;
    for (const uint64_t id : ids)
      if (verify || !drafts.states.contains(id)) plain.push_back(id);
      else Note(session.SpecStep(id));
    std::erase_if(plain, [&](uint64_t id) { return !Live(id); });
    if (!plain.empty()) Note(verify ? session.VerifyStep(plain) : session.Step(plain));
  }
  void Run(const std::vector<uint64_t>& ids, bool verify = false) {
    while (std::any_of(ids.begin(), ids.end(), [&](uint64_t id) { return Live(id); })) Step(ids, verify);
  }
};

ServeRequest Job(size_t prompt, int max_tokens = 24, uint64_t seed = 1, double temperature = .8) {
  ServeRequest request = Request(0, max_tokens, temperature, seed);
  request.ids.clear();
  for (size_t i = 0; i < prompt; ++i) request.ids.push_back(int((i * 7 + i / 5) % 14));
  return request;
}
ServeRequest Seeded(ServeRequest request, uint64_t seed) {
  request.sampling.seed = seed;
  return request;
}

struct ColdRun { Stream stream; std::vector<uint32_t> trace; };
ColdRun Cold(const ServeRequest& request, bool verify = false) {
  Rig rig(1);
  rig.Open(1, request);
  rig.Prefill(1);
  rig.Run({1}, verify);
  const auto& trace = rig.engine.trace.at(0);
  return {rig.streams.at(1), {trace.begin() + std::ptrdiff_t(request.ids.size()), trace.end()}};
}
void SameAsCold(const Stream& got, const ServeRequest& request, bool verify = false) {
  const ColdRun cold = Cold(request, verify);
  CHECK(got.done && got.tokens == cold.stream.tokens && got.first.size() == cold.stream.first.size());
  CHECK(got.scores == cold.stream.scores);
  for (size_t i = 0; i < got.first.size(); ++i)
    CHECK(got.first[i].id == cold.stream.first[i].id && got.first[i].logprob == cold.stream.first[i].logprob);
}

// Prompts on and off a page and a 4-row group, one to three siblings, greedy and sampled.
void TestSiblingsEqualColdRuns() {
  for (const size_t prompt : {1, 3, 40, 64, 65, 126, 128, 130, 192, 201})
    for (const int children : {1, 2, 3})
      for (const double temperature : {0., .8}) {
        Rig rig;
        const auto request = Job(prompt, 90, 1, temperature);
        rig.Donor(1, request, children);
        const int rows = rig.engine.rows_run;
        std::vector<uint64_t> ids{1};
        for (int child = 0; child < children; ++child) {
          const uint64_t id = uint64_t(2 + child);
          const auto active = rig.pool->Pool().Counts().active_unique_pages;
          CHECK(rig.Open(id, Seeded(request, id), {.from = 1}) == prompt);
          // Only an open tail page is copied; every full page is the donor's.
          CHECK(rig.pool->Pool().Counts().active_unique_pages == active + (prompt % kKvPageTokens ? 1 : 0));
          CHECK(rig.pool->Pool().ActiveSharedPageCount() == prompt / kKvPageTokens);
          const auto events = rig.session.Prefill(id);
          CHECK(events.size() == 1 && events[0].token);
          rig.Note(events);
          ids.push_back(id);
        }
        CHECK(rig.engine.rows_run == rows && rig.slab.state_copies == children);
        CHECK(rig.slab.copies == (prompt % kKvPageTokens ? children : 0));
        rig.Run(ids);
        for (const uint64_t id : ids) {
          const auto cold = Cold(Seeded(request, id));
          CHECK(rig.streams.at(id).done && rig.streams.at(id).tokens == cold.stream.tokens);
          // The hash of each decoded row covers its logits.
          const auto& trace = rig.engine.trace.at(int(id) - 1);
          CHECK(trace.size() >= cold.trace.size() &&
                std::equal(cold.trace.begin(), cold.trace.end(), trace.end() - std::ptrdiff_t(cold.trace.size())));
        }
        CHECK(rig.pool->Pool().Counts().active_unique_pages == 0 && rig.session.Active() == 0);
      }
}

void TestRouteBoundaries() {
  for (bool batch : {false, true}) {
    Rig rig;
    auto request = Job(129, 1);
    request.think_moe_top_k = 16;
    request.think_moe_alpha_norm = true;
    request.think_moe_start = 63;
    request.think_moe_end = 65;
    request.base_tenant = request.plain_tenant = request.tenant = detail::PromptRouteTenant(request);
    request.cache_breakpoints = {64};
    rig.Open(1, request);
    if (batch) {
      rig.Open(2, request);
      rig.Note(rig.session.PrefillBatch({1, 2}));
    } else {
      rig.Prefill(1);
    }
    for (int slot = 0; slot < (batch ? 2 : 1); ++slot) {
      const auto& routes = rig.engine.routes.at(slot);
      CHECK(routes.size() == request.ids.size());
      for (size_t i = 0; i < routes.size(); ++i) {
        const bool routed = i >= 63 && i < 65;
        CHECK(routes[i] == std::make_pair(routed ? 16 : kTopK, routed));
      }
    }
  }
}

void TestMixedRouteForks() {
  for (size_t n : {63, 64, 65, 128, 129}) {
    auto routed = [n](int k, size_t start) {
      auto r = Job(n, 73, k);
      r.in_thinking = r.think_moe_alpha_norm = true;
      r.think_end_id = 99;
      r.think_moe_top_k = k;
      r.think_moe_start = int64_t(start);
      r.crucible_confidence = true;
      r.base_tenant = r.plain_tenant = detail::PromptRouteTenant(r);
      r.tenant = RopeTenant(r.plain_tenant, r.rope);
      return r;
    };
    for (int leader : {10, 12, 14, 16}) {
      Rig rig;
      std::vector<ServeRequest> jobs{routed(leader, n)};
      rig.Donor(1, jobs.front(), 3);
      CHECK(rig.engine.route == kTopK);
      for (int k : {10, 12, 14, 16}) {
        if (k == leader) continue;
        jobs.push_back(routed(k, n));
        rig.engine.out.clear();  // A fork must use the donor's score, not a stale pass buffer.
        CHECK(rig.Open(jobs.size(), jobs.back(), {.from = 1}) == n);
        rig.Prefill(jobs.size());
      }
      CHECK(rig.engine.rows_run == int(n) && rig.slab.state_copies == 3);
      CHECK(rig.pool->Pool().ActiveSharedPageCount() == n / kKvPageTokens);
      CHECK(rig.slab.copies == (n % kKvPageTokens ? 3 : 0));
      rig.Run({4, 1, 3, 2});
      for (size_t i = 0; i < jobs.size(); ++i) {
        CHECK(rig.streams.at(i + 1).scores.size() == 73);
        SameAsCold(rig.streams.at(i + 1), jobs[i]);
      }
      CHECK(rig.pool->Pool().Counts().active_unique_pages == 0);
      CHECK(rig.pool->Pool().Counts().cold_cached_pages == n / kKvPageTokens);
    }
    for (const auto& [a, b] : {std::pair{n - 1, n}, {n, n - 1}, {n - 1, n - 1}, {size_t(0), n}}) {
      Rig rig;
      rig.Donor(1, routed(10, a));
      CHECK(rig.Open(2, routed(16, b), {.from = 1}) == 0);
      CHECK(rig.slab.state_copies == 0);
    }
  }
}

void TestFirstTokenScoresAndExactMode() {
  auto request = Job(70, 12, 1, 0);
  request.top_logprobs = 5;
  Rig rig;
  rig.Donor(1, request);
  CHECK(rig.Open(2, request, {.from = 1}) == 70);
  rig.Prefill(2);
  rig.Run({1, 2});
  CHECK(rig.streams.at(2).first.size() == 5);
  SameAsCold(rig.streams.at(2), request);
  setenv("CRUCIBLE_EXACT", "1", 1);
  Rig exact;
  const auto sampled = Job(70, 12);
  exact.Donor(1, sampled);
  CHECK(exact.Open(2, Seeded(sampled, 5), {.from = 1}) == 70);
  exact.Prefill(2);
  exact.Run({1, 2});
  SameAsCold(exact.streams.at(2), Seeded(sampled, 5));
  unsetenv("CRUCIBLE_EXACT");
}

// A donor runs its prompt with its own head hint. A greedy sibling takes the donor's greedy ID, also where the screen
// missed the best token, because a cold run misses it too. A sampled sibling draws from the full exact row.
void TestTheScreenedHead() {
  for (const double temperature : {0., .8}) {
    const auto request = Job(100, 30, 1, temperature);
    Rig rig, cold;
    rig.engine.screen = cold.engine.screen = true;
    rig.Donor(1, request);
    const auto row = Scores(rig.engine.trace.at(0).back());
    CHECK(rig.Open(2, Seeded(request, 6), {.from = 1}) == 100);
    rig.Prefill(2);
    const int first = rig.streams.at(2).tokens.at(0), best = Best(rig.engine.trace.at(0).back());
    if (temperature == 0) CHECK(first == rig.streams.at(1).tokens.at(0) && first == (best + 1) % 14);
    else CHECK(first == sampling::Draw(row, Seeded(request, 6).sampling, sampling::PenaltyHistory{}, 100));
    CHECK(rig.engine.copied_logits == 1);
    rig.Run({1, 2});
    cold.Open(1, request);
    cold.Prefill(1);
    cold.Run({1});
    CHECK(rig.engine.prompt_hints == cold.engine.prompt_hints);
    CHECK(rig.streams.at(1).tokens == cold.streams.at(1).tokens);
    cold.Open(2, [&] { auto r = Seeded(request, 6); r.cache_control = "bypass"; return r; }());
    cold.Prefill(2);
    cold.Run({2});
    CHECK(rig.streams.at(2).tokens == cold.streams.at(2).tokens);
  }
}

// The multi-slot prefill keeps the outputs of each donor in its batch.
void TestDonorsOfAPrefillBatch() {
  Rig rig;
  rig.engine.prefill_rows = 256;
  const auto a = Job(70), b = Seeded(Job(101), 9);
  rig.Open(1, a, {.children = 1});
  rig.Open(2, b, {.children = 1});
  rig.Note(rig.session.PrefillBatch({1, 2}));
  CHECK(rig.engine.prefill_batch_calls == 1);
  CHECK(rig.Open(3, Seeded(a, 3), {.from = 1}) == 70 && rig.Open(4, Seeded(b, 4), {.from = 2}) == 101);
  rig.Note(rig.session.PrefillBatch({3, 4}));
  rig.Run({1, 2, 3, 4});
  SameAsCold(rig.streams.at(1), a);
  SameAsCold(rig.streams.at(2), b);
  SameAsCold(rig.streams.at(3), Seeded(a, 3));
  SameAsCold(rig.streams.at(4), Seeded(b, 4));
}

void TestTheDonorLeavesFirst() {
  for (const size_t prompt : {100, 128}) {
    const auto request = Job(prompt, 80);
    for (const int when : {0, 1, 2}) {  // before the siblings' first tokens, before their steps, during them
      Rig rig;
      rig.Donor(1, request, 2);
      for (const uint64_t id : {2, 3}) CHECK(rig.Open(id, Seeded(request, id), {.from = 1}) == prompt);
      if (when == 0) rig.session.Close(1);
      for (const uint64_t id : {2, 3}) rig.Prefill(id);
      if (when == 1) rig.session.Close(1);
      for (int step = 0; step < 5; ++step) when == 2 ? rig.Step({1, 2, 3}) : rig.Step({2, 3});
      if (when == 2) rig.session.Close(1);
      // Another prompt takes the donor's slot and its freed tail.
      rig.Open(4, Job(90, 70, 4));
      rig.Prefill(4);
      rig.Run({2, 3, 4});
      SameAsCold(rig.streams.at(2), Seeded(request, 2));
      SameAsCold(rig.streams.at(3), Seeded(request, 3));
      SameAsCold(rig.streams.at(4), Job(90, 70, 4));
    }
  }
}

// A pool that cannot hold all siblings pauses the newest one. The others go on, and a paused one runs again as cold.
void TestPausesInAFullPool() {
  int paused = 0;
  for (const uint32_t pages : {6u, 7u, 8u}) {
    Rig rig(4, pages);
    const auto request = Job(130, 120);
    rig.Donor(1, request, 2);
    for (const uint64_t id : {2, 3}) {
      CHECK(rig.Open(id, Seeded(request, id), {.from = 1}) == 130);
      rig.Prefill(id);
    }
    rig.Run({1, 2, 3});
    CHECK(!rig.streams.at(1).paused);
    for (const uint64_t id : {1, 2, 3}) {
      const auto cold = Cold(Seeded(request, id));
      const auto& got = rig.streams.at(id).tokens;
      CHECK(got.size() <= cold.stream.tokens.size() && std::equal(got.begin(), got.end(), cold.stream.tokens.begin()));
      if (!rig.streams.at(id).paused) continue;
      ++paused;
      auto again = Seeded(request, id);
      again.ids.insert(again.ids.end(), got.begin(), got.end());
      again.max_tokens -= int(got.size());
      rig.Open(id + 10, again);
      rig.Prefill(id + 10);
      rig.Run({id + 10});
      CHECK(std::equal(rig.streams.at(id + 10).tokens.begin(), rig.streams.at(id + 10).tokens.end(),
                       cold.stream.tokens.begin() + std::ptrdiff_t(got.size())));
    }
  }
  CHECK(paused >= 2);
}

// The donor can be the newest request, so an older peer can pause it while its siblings are older or gone.
void TestTheDonorPausesForAnOlderPeer() {
  Rig rig(3, 5);
  const auto old = Job(60, 200, 3), request = Job(70, 100);
  rig.Open(9, old);
  rig.Prefill(9);
  rig.Donor(1, request);
  while (rig.Live(1)) rig.Step({9});
  CHECK(rig.streams.at(1).paused);
  // A paused donor is gone: its sibling opens as any other request.
  bool busy = false;
  try { busy = rig.Open(2, Seeded(request, 2), {.from = 1}) < 70; } catch (const RecoverableOpenError& error) {
    busy = std::string(error.what()).starts_with("kv_pool_busy:");
  }
  CHECK(busy && rig.slab.state_copies == 0 && !rig.session.Poisoned());
}

void TestSegmentsMoveBelowTheSiblings() {
  Rig rig(4, 4, 8);
  const auto big = Job(500, 40, 8), request = Job(150, 90);
  rig.Open(8, big);
  rig.Prefill(8);
  rig.Donor(1, request, 2);
  for (const uint64_t id : {2, 3}) {
    CHECK(rig.Open(id, Seeded(request, id), {.from = 1}) == 150);
    rig.Prefill(id);
  }
  rig.session.Close(8);
  const auto segments = rig.pool->Pool().AllocatedSegments();
  for (int step = 0; rig.Live(1) || rig.Live(2) || rig.Live(3); ++step) {
    rig.Step({1, 2, 3});
    if (step % 9 == 0) rig.pool->ShrinkTailSegmentNow(false);
    rig.pool->Pool().CheckInvariants();
  }
  CHECK(rig.pool->Pool().Stats().page_relocations > 0 && rig.pool->Pool().Stats().segment_shrinks > 0 && segments > 2);
  for (const uint64_t id : {1, 2, 3}) SameAsCold(rig.streams.at(id), Seeded(request, id));
}

// Each case opens a sibling that must run as a cold request: no state copy, and the tokens of a cold run.
void TestEveryMismatchOpensCold() {
  const auto base = Job(100, 10);
  const auto refused = [&](const std::string& name, ServeRequest donor, ServeRequest child, BatchFork hint = {.children = 1},
                           const std::function<void(Rig&)>& before = {}) {
    Rig rig;
    rig.Open(1, donor, hint);
    rig.Prefill(1);
    if (before) before(rig);
    const size_t cached = rig.Open(2, child, {.from = 1});
    if (rig.slab.state_copies || cached == child.ids.size()) std::fprintf(stderr, "case %s forked\n", name.c_str());
    CHECK(rig.slab.state_copies == 0 && cached < child.ids.size());
    rig.Prefill(2);
    if (child.images.empty() && !child.think_moe_top_k && !child.ablate) {
      rig.Run({2});
      SameAsCold(rig.streams.at(2), child);
    }
    CHECK(!rig.session.Poisoned());
  };
  const auto with = [&](const std::function<void(ServeRequest&)>& change) {
    auto request = base;
    change(request);
    return request;
  };
  refused("no hint", base, base, {});
  refused("ids", base, with([](auto& r) { r.ids.back() ^= 1; }));
  refused("shorter", base, with([](auto& r) { r.ids.pop_back(); }));
  refused("longer", base, with([](auto& r) { r.ids.push_back(3); }));
  refused("tenant", base, with([](auto& r) { r.tenant = r.wire_tenant = r.base_tenant = *ParseTenantHex(std::string(64, 'a')); }));
  refused("shared prefix", base, with([](auto& r) { r.shared_prefix_tokens = 64; }));
  refused("breakpoints", base, with([](auto& r) { r.cache_breakpoints = {64}; }));
  for (const char* control : {"bypass", "refresh"}) {
    const auto other = with([&](auto& r) { r.cache_control = control; });
    refused(control, base, other);
    refused(control, other, base);
    refused(control, other, other);
  }
  refused("draft", base, with([](auto& r) { r.spec = 3; }));
  refused("route", base, with([](auto& r) { r.think_moe_top_k = 12; r.think_end_id = 14; r.in_thinking = true; }));
  const auto routed = with([](auto& r) { r.think_moe_top_k = 12; r.think_end_id = 14; r.in_thinking = true; });
  refused("alpha", routed, with([](auto& r) { r.think_moe_top_k = 12; r.think_end_id = 14; r.in_thinking = r.think_moe_alpha_norm = true; }));
  refused("decoded", base, base, {.children = 1}, [](Rig& rig) { rig.Step({1}); });
  refused("closed", base, base, {.children = 1}, [](Rig& rig) { rig.session.Close(1); });
  refused("screen", base, with([](auto& r) { r.sampling.temperature = 0; }));
  const auto greedy = with([](auto& r) { r.sampling.temperature = 0; });
  refused("exact", greedy, with([](auto& r) { r.sampling.temperature = 0; r.top_logprobs = 5; }));
  refused("held", with([](auto& r) { r.pause_at = 1; }), base);
  refused("refused state", base, base, {.children = 1}, [](Rig& rig) { rig.slab.refuse_state = true; });
  // An unknown donor, and a donor whose prompt has not run.
  Rig rig;
  CHECK(rig.Open(2, base, {.from = 77}) == 0);
  rig.Open(3, Job(200), {.children = 1});
  CHECK(rig.Open(4, Job(200, 24, 2), {.from = 3}) == 0 && rig.slab.state_copies == 0);
}

void TestImagesMustMatch() {
  const auto path = "/proc/self/exe";
  auto request = Job(100, 6);
  ImageInput image;
  image.offset = 10, image.height = image.width = 64;
  image.digest = std::string(64, 'b');
  image.path = path;
  // The file check of an open needs a pixel file of the right size.
  char name[] = "/tmp/batch_fork_pixels_XXXXXX";
  const int fd = mkstemp(name);
  CHECK(fd >= 0 && ftruncate(fd, off_t(image.Bytes())) == 0);
  close(fd);
  image.path = name;
  request.images = {image};
  Rig same;
  same.Donor(1, request);
  CHECK(same.Open(2, Seeded(request, 2), {.from = 1}) == 100);
  for (const int change : {0, 1, 2}) {
    auto other = request;
    if (change == 0) other.images[0].digest = std::string(64, 'c');
    if (change == 1) other.images[0].offset = 11;
    if (change == 2) other.images.clear();
    Rig rig;
    rig.Donor(1, request);
    CHECK(rig.Open(2, other, {.from = 1}) < 100 && rig.slab.state_copies == 0);
  }
  unlink(name);
}

void TestAFullPoolAndAFailedCopy() {
  // The donor holds both pages, so the tail has no copy. The ordinary open then reports the full pool.
  Rig rig(2, 2);
  const auto request = Job(100, 8);
  rig.Donor(1, request);
  bool busy = false;
  try { rig.Open(2, Seeded(request, 2), {.from = 1}); } catch (const RecoverableOpenError& error) {
    busy = std::string(error.what()).starts_with("kv_pool_busy:");
  }
  CHECK(busy && !rig.session.Poisoned() && rig.session.Active() == 1);
  CHECK(rig.pool->Pool().ActiveSequenceCount() == 1 && !rig.pool->SlotActive(1));
  rig.pool->Pool().CheckInvariants();
  rig.Run({1});
  SameAsCold(rig.streams.at(1), request);

  // A failed device copy leaves an unknown slot state, so the session stops. The pool drops the lease first.
  Rig broken;
  broken.Donor(1, request);
  broken.slab.fail_state = true;
  bool failed = false;
  try { broken.Open(2, request, {.from = 1}); } catch (const std::runtime_error&) { failed = true; }
  CHECK(failed && broken.session.Poisoned() && broken.pool->Pool().ActiveSequenceCount() == 1);
  CHECK(!broken.pool->SlotActive(1) && broken.slab.bound.at(1).empty());
  broken.pool->Pool().CheckInvariants();

  // No free slot: the ordinary error.
  Rig small(1);
  small.Donor(1, request);
  bool full = false;
  try { small.Open(2, request, {.from = 1}); } catch (const std::invalid_argument&) { full = true; }
  CHECK(full && !small.session.Poisoned());
}

void TestSpeculativeSiblings() {
  for (const size_t prompt : {61, 64, 127, 150})
    for (const bool verify : {false, true}) {
      Rig rig;
      auto request = Job(prompt, 100);
      request.spec = 4;
      rig.Donor(1, request, 2);
      for (const uint64_t id : {2, 3}) {
        CHECK(rig.Open(id, Seeded(request, id), {.from = 1}) == prompt);
        rig.Prefill(id);
      }
      CHECK(rig.drafts.opened_at_end == 2 && rig.drafts.forks == 2);
      rig.Run({3, 1, 2}, verify);
      auto plain = request;
      plain.spec = 0;
      for (const uint64_t id : {1, 2, 3}) SameAsCold(rig.streams.at(id), Seeded(plain, id));
    }
}

// The donor keeps its logits row only until its first decode step, and only when siblings are due.
void TestThePlainPathIsUnchanged() {
  const auto request = Job(100, 6, 1, 0);
  Rig plain, donor;
  plain.Open(1, request);
  plain.Prefill(1);
  donor.Donor(1, request);
  CHECK(plain.engine.copied_logits == 0 && donor.engine.copied_logits == 1);
  plain.Run({1});
  donor.Run({1});
  CHECK(plain.engine.copied_logits == 0 && donor.engine.copied_logits == 1);
  CHECK(plain.streams.at(1).tokens == donor.streams.at(1).tokens);
  // Without a paged pool the fields change nothing.
  MockEngine engine;
  engine.prefill_rows = 12;
  BatchSession<MockEngine> session(engine, 2);
  auto simple = Request(3, 6);
  simple.ids.assign(20, 3);
  session.Open(1, simple, true, {.children = 1});
  while (session.Prefill(1).empty()) {}
  CHECK(engine.copied_logits == 0);
  CHECK(session.Open(2, simple, true, {.from = 1})[0].cached_tokens == 0);
}

// Opens, forks, steps, closes and pauses in a random order. Each emitted token must be the cold run's.
void TestRandomOrder() {
  std::mt19937 rng(97);
  int forks = 0, cold_opens = 0, pauses = 0, done = 0, refused = 0;
  for (int round = 0; round < 60; ++round) {
    Rig rig(5, 3 + rng() % 5, 1 + rng() % 4);
    std::map<uint64_t, ServeRequest> requests;
    uint64_t next = 0;
    const auto live = [&] {
      std::vector<uint64_t> ids;
      for (const auto& [id, request] : requests) if (rig.Live(id)) ids.push_back(id);
      return ids;
    };
    const auto open = [&](const ServeRequest& request, BatchFork fork) -> uint64_t {
      const uint64_t id = ++next;
      try {
        const size_t cached = rig.Open(id, request, fork);
        (cached == request.ids.size() ? forks : cold_opens) += 1;
      } catch (const std::invalid_argument&) {
        rig.streams.erase(id);
        ++refused;
        return 0;
      }
      requests[id] = request;
      return id;
    };
    for (int step = 0; step < 120; ++step) {
      const auto ids = live();
      const auto op = rng() % 20;
      if (ids.empty() || op == 0) {
        auto request = Job(1 + rng() % 200, 1 + int(rng() % 90), rng(), rng() % 3 ? .8 : 0);
        request.spec = rng() % 2 ? 3 : 0;
        const uint64_t donor = open(request, {.children = 2});
        if (!donor) continue;
        rig.Prefill(donor);
        for (int child = int(rng() % 4); child > 0; --child) {
          if (rng() % 8 == 0 && rig.Live(donor)) rig.Step({donor}, true);
          open(Seeded(request, rng()), {.from = donor});
        }
      } else if (op == 1) {
        const uint64_t id = ids[rng() % ids.size()];
        rig.session.Close(id);
        requests.erase(id);
        rig.streams.erase(id);
      } else if (op == 2) {
        rig.pool->ShrinkTailSegmentNow(rng() % 2);
      } else {
        std::vector<uint64_t> batch;
        for (const uint64_t id : ids) {
          if (rig.streams.at(id).tokens.empty()) rig.Prefill(id);
          else if (rng() % 4) batch.push_back(id);
        }
        rig.Step(batch, true);
      }
      rig.pool->Pool().CheckInvariants();
    }
    for (const auto& [id, request] : requests) {
      auto plain = request;
      plain.spec = 0;
      const auto cold = Cold(plain).stream.tokens;
      const auto& got = rig.streams.at(id).tokens;
      CHECK(got.size() <= cold.size() && std::equal(got.begin(), got.end(), cold.begin()));
      pauses += rig.streams.at(id).paused;
      done += rig.streams.at(id).done;
    }
    CHECK(!rig.session.Poisoned());
  }
  std::fprintf(stderr, "random order: %d forks, %d ordinary opens, %d refused, %d pauses, %d complete\n", forks, cold_opens,
               refused, pauses, done);
  CHECK(forks > 100 && cold_opens > 100 && pauses > 20 && done > 100);
}

void TestWire() {
  struct Lines : BatchServeOutput {
    std::vector<std::string> lines;
    void Line(std::string_view line) override { lines.emplace_back(line); }
    void Flush() override {}
  } out;
  Rig rig;
  BatchCommandLoop<ForkEngine> loop(rig.engine, rig.session, 1024, out);
  const auto send = [&](const std::string& line) {
    out.lines.clear();
    CHECK(loop.Handle(line, false));
    return out.lines;
  };
  const auto open = [&](int id, const std::string& envelope, int seed) {
    return send("{\"op\":\"open\",\"request_id\":" + std::to_string(id) + envelope +
                ",\"request\":{\"ids\":[1,2,3,4,5],\"max_tokens\":9,\"spec\":0,\"temperature\":0.8,\"seed\":" +
                std::to_string(seed) + "}}");
  };
  CHECK(open(7, ",\"fork_children\":1", 1)[0].find("\"cached_tokens\":0") != std::string::npos);
  CHECK(send(R"({"op":"prefill","request_id":7})")[0].find("\"event\":\"token\"") != std::string::npos);
  const auto opened = open(8, ",\"fork_from\":7", 2);
  CHECK(opened.size() == 2 &&
        opened[0] == R"({"event":"opened","request_id":8,"slot_generation":1,"slot_context":1024,"cached_tokens":5})");
  CHECK(send(R"({"op":"prefill","request_id":8})")[0].find("\"event\":\"token\",\"request_id\":8") != std::string::npos);
  CHECK(open(9, ",\"fork_from\":9", 2)[0].find("\"event\":\"error\"") != std::string::npos);
  CHECK(open(9, ",\"fork_from\":7,\"fork_children\":1", 2)[0].find("\"recoverable\":false") != std::string::npos);
  CHECK(!rig.session.Poisoned() && rig.session.Active() == 2);
  BatchReadyFields ready;
  const auto plain = BatchReadyLine(ready);
  CHECK(plain.find("fork") == std::string::npos);
  ready.fork = true;
  auto line = BatchReadyLine(ready);
  const std::string field = "\"fork\":true,";
  CHECK(line.find(field) != std::string::npos);
  line.erase(line.find(field), field.size());
  CHECK(line == plain);
  ready.fork_route_jitter = ready.confidence = true;
  line = BatchReadyLine(ready);
  CHECK(line.find(R"("confidence":1)") != std::string::npos);
  CHECK(line.find(R"("fork_route_jitter":true)") != std::string::npos);
  ready.fork = false;
  CHECK(BatchReadyLine(ready).find("fork") == std::string::npos);
}

// CRU-H14: OpenFork must run cache_.overwrite(slot) before engine_.Reset() and clear resident_[slot]
// (notifying cache_.release) even when ForkSlot subsequently returns false.
void TestOpenForkOverwriteAndFailedForkClearsResident() {
  // 1. Successful OpenFork calls cache_.overwrite(slot) strictly before engine_.Reset().
  {
    Rig rig(2, 16);
    std::vector<std::string> events;
    BatchCacheHooks hooks;
    hooks.overwrite = [&](int slot) { events.push_back("overwrite " + std::to_string(slot)); };
    rig.session.SetCacheHooks(hooks);
    const auto req = Job(100, 8);
    rig.Donor(1, req);
    const int resets_before = rig.engine.resets;
    events.clear();
    CHECK(rig.Open(2, Seeded(req, 2), {.from = 1}) == 100);
    CHECK(rig.engine.resets == resets_before + 1);
    CHECK(events.size() == 1 && events[0] == "overwrite 1");
  }

  // 2. Failed ForkSlot after OpenFork resets the device slot must not leave resident_[slot] stale.
  {
    Rig rig(2, 2);  // Only 2 pages total: donor holds both, so ForkSlot fails for the open tail.
    std::vector<std::pair<int, bool>> releases;
    std::vector<int> overwrites;
    BatchCacheHooks hooks;
    hooks.tail = [](const ServeRequest& r, std::span<const int> generated, int replay, BatchTailSource) {
      return std::optional<BatchResident>{{r.ids.size() + generated.size(), replay, false}};
    };
    hooks.release = [&](int slot, bool resumed) { releases.emplace_back(slot, resumed); };
    hooks.overwrite = [&](int slot) { overwrites.push_back(slot); };
    rig.session.SetCacheHooks(hooks);

    // Populate resident_[1] by finishing request 10 on slot 0 and request 11 on slot 1.
    const auto short_job = Job(30, 1);
    rig.Open(10, short_job);
    rig.Open(11, short_job);
    rig.Prefill(10);
    rig.Prefill(11);
    CHECK(rig.session.Active() == 0);  // Both slots finished and populated resident_[0], resident_[1].
    releases.clear();
    overwrites.clear();

    // Open donor request 1 on slot 0 (100 tokens = 2 pages -> fills the entire 2-page pool).
    const auto donor_req = Job(100, 8);
    rig.Donor(1, donor_req);
    releases.clear();
    overwrites.clear();

    // Attempt fork onto slot 1: OpenFork wipes slot 1, ForkSlot returns false (pool full), and the
    // fallback open throws RecoverableOpenError("kv_pool_busy").
    bool busy = false;
    try {
      rig.Open(2, Seeded(donor_req, 2), {.from = 1});
    } catch (const RecoverableOpenError& e) {
      busy = std::string(e.what()).starts_with("kv_pool_busy:");
    }
    CHECK(busy && !rig.session.Poisoned());
    CHECK(std::find(overwrites.begin(), overwrites.end(), 1) != overwrites.end());
    CHECK((releases == std::vector<std::pair<int, bool>>{{1, false}}));

    // Close donor and open a fresh request on slot 1: resident_[1] must already be empty, so
    // cache_.release must NOT fire a second time for slot 1.
    rig.session.Close(1);
    releases.clear();
    rig.Open(3, short_job);
    rig.Open(4, short_job);
    for (const auto& [slot, resumed] : releases) CHECK(slot != 1);
  }
}

}  // namespace

#ifndef BATCH_FORK_TEST_LIBRARY  // tests/formal/sched-fork-pd/engine_rules_probe.cpp uses the fake engine only
int main() {
  TestSiblingsEqualColdRuns();
  TestRouteBoundaries();
  TestMixedRouteForks();
  TestFirstTokenScoresAndExactMode();
  TestTheScreenedHead();
  TestDonorsOfAPrefillBatch();
  TestTheDonorLeavesFirst();
  TestPausesInAFullPool();
  TestTheDonorPausesForAnOlderPeer();
  TestSegmentsMoveBelowTheSiblings();
  TestEveryMismatchOpensCold();
  TestImagesMustMatch();
  TestAFullPoolAndAFailedCopy();
  TestSpeculativeSiblings();
  TestThePlainPathIsUnchanged();
  TestRandomOrder();
  TestWire();
  TestOpenForkOverwriteAndFailedForkClearsResident();
  std::puts("batch_fork_test: all tests pass");
}
#endif
