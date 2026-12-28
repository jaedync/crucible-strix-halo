// The fake engine, the fake speculative decoder and the reference model of serve_protocol_fuzz_test.cpp.
// The engine computes each row from the page bytes that the slot's bound table reaches, the slot's recurrent state and
// the expert route of every row. The reference model computes the same law from the request alone, so a lost, stale,
// shared or misrouted row, or a penalty history that is wrong by one token, changes a token.
#pragma once
#include "../engine/serve/batch_serve_loop.h"
#include "batch_mock_engine.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <utility>

namespace protocol_fuzz {
using namespace crucible;

inline thread_local uint64_t current_seed = 0;

#define CHECK(cond)                                                                               \
  do {                                                                                            \
    if (!(cond)) {                                                                                \
      std::fprintf(stderr, "%s:%d: seed %llu: CHECK failed: %s\n", __FILE__, __LINE__,            \
                   static_cast<unsigned long long>(protocol_fuzz::current_seed), #cond);          \
      std::abort();                                                                               \
    }                                                                                             \
  } while (0)

// The engine generates 0 to 13. 14 and 15 appear in prompts only.
inline constexpr int kIds = 16, kGenerated = 14, kStop = 10, kEndThink = 11, kToolStart = 12, kToolEnd = 13;
inline constexpr uint32_t kSeed = 2166136261u;
inline uint32_t Mix(uint32_t hash, uint32_t value) { return (hash ^ (value + 1)) * 16777619u; }

// A row's bytes name its token and the expert route that computed it. The process route 0 is the native one.
inline int RouteCode(int experts, bool alpha) { return (experts ? experts : kTopK) * 2 + int(alpha); }
inline int RouteOf(const ServeRequest& r, sampling::Phase phase) {
  return RouteCode(r.RouteK(phase, 0, kTopK), r.RouteAlpha(phase, false));
}
inline int Cell(int id, int route) { return id | route << 8; }

struct Recurrent {
  uint32_t fold = kSeed;
  std::array<int, 4> raw{};
  size_t rows = 0;
};
inline void Advance(Recurrent& state, int cell) {
  state.raw[state.rows++ % 4] = cell;
  state.fold = Mix(state.fold, uint32_t(cell));
}
inline uint32_t RowHash(uint32_t kv, const Recurrent& state) {
  uint32_t hash = Mix(kv, state.fold);
  for (size_t i = 0; i < state.rows % 4; ++i) hash = Mix(hash, uint32_t(state.raw[i]));
  return hash ^ (hash >> 15);
}
inline std::vector<float> Scores(uint32_t hash) {
  std::vector<float> scores(kIds, -50.f);
  for (uint32_t id = 0; id < uint32_t(kGenerated); ++id) scores[id] = float(Mix(hash, id) % 1000) / 250.f;
  return scores;
}
inline int Best(uint32_t hash) {
  const auto scores = Scores(hash);
  return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
}
// The target token of one row: the keyed law with the phase's settings.
inline int Target(uint32_t hash, const ServeRequest& r, sampling::Phase phase, const sampling::PenaltyHistory& history,
                  uint64_t position) {
  const sampling::Options& active = r.Active(r.sampling, phase);
  return active.HostDraw() ? sampling::Draw(Scores(hash), active, history, position) : Best(hash);
}

inline constexpr size_t kStateBytes = sizeof(Recurrent), kPageBytes = kKvPageTokens * sizeof(int);

struct Slab final : QsaKvSlabBackend {
  using Page = std::array<int, kKvPageTokens>;
  std::map<uint32_t, std::vector<Page>> segments;
  std::vector<Page> overflow;
  std::vector<std::vector<int>> bound;  // -1: the overflow page of the slot
  std::vector<Recurrent> state;
  // x4-tail with paged KV (Engine::PagedCutCopies): the state of `cut_slot` at row `cut_pos`, which its last launch
  // copied on the way (0: no copy).
  Recurrent cut;
  int cut_slot = -1;
  size_t cut_pos = 0;
  long cut_saves = 0;
  std::function<void(int, int)> on_copy;
  uint32_t per_segment = 0;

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
  // As Engine::SavePagedCut: the copy serves the slot and the position of its launch, once.
  bool SaveRecurrentCut(int slot, uint8_t* host, size_t token_pos) override {
    const bool sealed = cut_pos && cut_pos == token_pos && cut_slot == slot;
    cut_pos = 0;
    if (!sealed) return false;
    CHECK(cut.rows == token_pos);
    std::memcpy(host, &cut, kStateBytes);
    ++cut_saves;
    return true;
  }
  void RestoreRecurrentCheckpoint(int slot, const uint8_t* host) override {
    std::memcpy(&state.at(size_t(slot)), host, kStateBytes);
  }
  bool CopyRecurrentState(int dst, int src) override {
    state.at(size_t(dst)) = state.at(size_t(src));
    on_copy(dst, src);
    return true;
  }
  void Synchronize() override {}
  Page& PageOf(int slot, size_t row) {
    const int32_t page = bound.at(size_t(slot)).at(row / kKvPageTokens);
    return page < 0 ? overflow.at(size_t(slot)) : At(page);
  }
};

enum class Fault { None, BadToken, NanLogits };

struct Engine : MockEngine {
  Slab* slab = nullptr;
  std::vector<uint32_t> out;    // the row hashes of the last pass
  std::map<int, size_t> rows;   // per slot: the live rows
  int route = RouteCode(0, false), bad_token = -1;
  Fault fault = Fault::None;
  long rows_run = 0;
  // x4-tail: the spec of the next Prefill, as the engine holds it (Engine::SetPrefillJoin), and its buffer for the state
  // at a page cut.
  std::optional<PrefillJoinSpec> join;
  bool cut_buffer = false;

  void SetPrefillJoin(PrefillJoinSpec spec) {
    CHECK(join_rows > 0 && !join);
    join = std::move(spec);
  }
  bool PagedCutAvailable() const { return cut_buffer; }
  std::vector<PrefillCutCopy> PagedCutCopies(size_t token_pos) {
    slab->cut_slot = selected, slab->cut_pos = token_pos;
    return {{&slab->state.at(size_t(selected)), &slab->cut, kStateBytes}};
  }
  void SetPhaseRouting(int experts, bool alpha) { route = RouteCode(experts, alpha); }
  void EnableProfile(bool) {}
  void Report(int) {}
  int Length() const { return int(rows.at(selected)); }
  void Reset() { slab->state.at(size_t(selected)) = {}, rows[selected] = 0; }
  void RestorePagedPrefixState(int slot, std::span<const int> prefix) { rows[slot] = prefix.size(); }
  void Write(int slot, int id) {
    Recurrent& state = slab->state.at(size_t(slot));
    CHECK(state.rows == rows.at(slot) && state.rows < size_t(StreamCapacity(slot)));
    slab->PageOf(slot, state.rows)[state.rows % kKvPageTokens] = Cell(id, route);
    Advance(state, Cell(id, route));
    ++rows[slot], ++rows_run;
  }
  uint32_t Fold(int slot) const {
    const size_t live = rows.at(slot);
    uint32_t kv = kSeed;
    for (size_t at = 0; at < live; at += kKvPageTokens) {
      const Slab::Page& page = slab->PageOf(slot, at);
      for (size_t i = 0; i < std::min(live - at, size_t(kKvPageTokens)); ++i) kv = Mix(kv, uint32_t(page[i]));
    }
    return kv;
  }
  int Output(int slot) {
    out.push_back(RowHash(Fold(slot), slab->state.at(size_t(slot))));
    return fault == Fault::BadToken ? bad_token : Best(out.back());
  }
  int Row(int slot, int id) { return Write(slot, id), Output(slot); }

  std::vector<int> Forward(const int* ids, int count, int, int) {
    out.clear();
    std::vector<int> greedy;
    for (int row = 0; row < count; ++row) greedy.push_back(Row(selected, ids[row]));
    return greedy;
  }
  // The decode passes of the peers run in the middle of the chunk. One of them can take this slot's pages.
  // A joined launch fails here where Engine::BeginPrefillJoin stops the process, and it copies the state at its cut.
  std::vector<int> Prefill(const int* ids, int count, const std::string&, bool predict,
                           const PrefillBetween* between = nullptr, int = 0) {
    const int slot = selected;
    const PrefillJoinSpec spec = std::exchange(join, std::nullopt).value_or(PrefillJoinSpec{});
    const std::vector<std::pair<const void*, size_t>> spans{{&slab->state.at(size_t(slot)), kStateBytes}};
    CHECK(PrefillJoinValid(spec, count, prefill_rows, spans) && (!spec.pre || spec.start == rows.at(slot)));
    CHECK(!spec.cut || !between);
    for (int row = 0; row < count; ++row) {
      if (between && row == count / 2) {
        between->run();
        selected = slot;
        if (between->abort && *between->abort) return {};
      }
      Write(slot, ids[row]);
      if (row + 1 == spec.cut)
        for (const auto& copy : spec.copies) std::memcpy(copy.target, copy.source, copy.bytes);
    }
    out.clear();
    return predict ? std::vector<int>{Output(slot)} : std::vector<int>{};
  }
  std::vector<int> PrefillBatch(const std::vector<PrefillSpan>& spans) {
    out.clear();
    std::vector<int> greedy;
    for (const auto& span : spans) {
      for (int row = 0; row < span.rows; ++row) Write(span.stream, span.tokens[row]);
      greedy.push_back(Output(span.stream));
    }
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
    auto scores = Scores(out.at(size_t(row)));
    if (fault == Fault::NanLogits) scores[0] = std::numeric_limits<float>::quiet_NaN();
    return scores;
  }
};

// What the draws of a request can read from its penalty history.
inline std::vector<float> Fingerprint(const sampling::PenaltyHistory& history, const ServeRequest& r) {
  std::vector<float> print;
  if (!history.Active()) return print;
  for (const auto* options : {&r.sampling, r.thinking_sampling ? &*r.thinking_sampling : nullptr,
                              r.output_sampling ? &*r.output_sampling : nullptr, r.tool_sampling ? &*r.tool_sampling : nullptr})
    for (int id = 0; options && id < kIds; ++id) print.push_back(history.Penalize(1.f, id, *options));
  for (int id = 0; id < kIds; ++id) print.push_back(float(history.Count(id)));
  return print;
}

// One uninterrupted plain run of a request, without a batch, a pool or drafts.
struct Model {
  ServeRequest request;
  uint32_t kv = kSeed;
  Recurrent state;
  sampling::PenaltyHistory history;
  sampling::Phase phase;
  uint64_t position;
  int last = -1;
  std::optional<int> next;

  explicit Model(const ServeRequest& r)
      : request(r), history(sampling::RequestPenalties(r.ids, r.sampling, r, kIds)), phase(r.Initial()), position(r.ids.size()) {
    for (size_t at = 0; at < r.ids.size(); ++at)
      Row(r.ids[at], r.think_moe_end > int64_t(at) ? sampling::Phase::Thinking : r.Initial());
  }
  void Row(int id, sampling::Phase of) {
    const int cell = Cell(id, RouteOf(request, of));
    kv = Mix(kv, uint32_t(cell));
    Advance(state, cell);
  }
  int Expect() {
    if (next) return *next;
    if (last >= 0) Row(last, phase);
    next = Target(RowHash(kv, state), request, phase, history, position);
    return *next;
  }
  void Take(int token) {
    if (history.Active()) history.Add(token);
    phase = request.Next(phase, token);
    last = token, next.reset(), ++position;
  }
};

// The draft side of the session's hook contract, with the acceptance and the history rollback of the real decoder
// (sampling::MatchAcceptPhased, Phases::LimitDrafts, ProvisionalTokens). Drafts are right three times in four.
struct Drafts {
  struct State {
    int slot;
    ServeRequest request;
    sampling::PenaltyHistory history;
    sampling::Phase phase;
    uint64_t position;
    size_t warm;  // the prompt rows that the draft model has seen
    std::vector<int> rows;
    Recurrent before;
  };
  Engine& engine;
  std::mt19937 rng;
  std::map<uint64_t, State> states;
  long proposed = 0, accepted = 0, rejected = 0, rollbacks_on_throw = 0;

  static State Fresh(int slot, const ServeRequest& r, size_t warm) {
    return {slot, r, sampling::RequestPenalties(r.ids, r.sampling, r, kIds), r.Initial(), r.ids.size(), warm, {}, {}};
  }
  void Emit(State& s, int token) {
    if (s.history.Active()) s.history.Add(token);
    s.phase = s.request.Next(s.phase, token);
    ++s.position;
  }
  std::vector<int> Propose(uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
    State& s = states.at(id);
    CHECK(remaining >= 1 && s.position == position && s.warm == s.request.ids.size());
    s.before = engine.slab->state.at(size_t(s.slot));
    const auto kept = Fingerprint(s.history, s.request);
    std::vector<int> drafts, buckets;
    {
      sampling::ProvisionalTokens provisional(s.history);
      Recurrent state = s.before;
      uint32_t kv = engine.Fold(s.slot);
      auto phase = s.phase;
      const size_t most = std::min(remaining - 1, size_t(cap));
      for (int next = last; drafts.size() < most; next = drafts.back()) {
        kv = Mix(kv, uint32_t(Cell(next, engine.route)));
        Advance(state, Cell(next, engine.route));
        const int right = Target(RowHash(kv, state), s.request, phase, s.history, position + drafts.size());
        drafts.push_back(rng() % 4 ? right : int(rng() % uint32_t(kGenerated)));
        provisional.Add(drafts.back());
        phase = s.request.Next(phase, drafts.back());
      }
    }
    CHECK(Fingerprint(s.history, s.request) == kept);
    s.request.LimitDrafts(drafts, s.phase, kTopK, buckets);
    proposed += long(drafts.size());
    s.rows = {last};
    s.rows.insert(s.rows.end(), drafts.begin(), drafts.end());
    return s.rows;
  }
  std::vector<int> Accept(uint64_t id, int first, std::span<const int> greedy) {
    State& s = states.at(id);
    const auto kept = Fingerprint(s.history, s.request);
    std::vector<int> out;
    try {
      out = sampling::MatchAcceptPhased(std::span<const int>(s.rows).subspan(1), greedy, s.request.sampling, s.request,
                                        s.phase, s.position, {}, kIds,
                                        [&](int row) { return engine.CopyLogits(1, first + row); }, &s.history);
    } catch (...) {
      CHECK(Fingerprint(s.history, s.request) == kept);
      ++rollbacks_on_throw;
      throw;
    }
    CHECK(Fingerprint(s.history, s.request) == kept && !out.empty() && out.size() <= s.rows.size());
    accepted += long(out.size()) - 1, rejected += long(s.rows.size() - out.size());
    for (size_t row = 0; row < out.size(); ++row) {
      Advance(s.before, Cell(s.rows[row], engine.route));
      if (out[row] >= 0 && out[row] < kIds) Emit(s, out[row]);
    }
    engine.slab->state.at(size_t(s.slot)) = s.before;
    engine.rows.at(s.slot) = s.before.rows;
    return out;
  }
  void Warm(uint64_t id, size_t start, int count) {
    State& s = states.at(id);
    CHECK(s.warm == start && start + size_t(count) <= s.request.ids.size());
    s.warm += size_t(count);
  }
  BatchSpecHooks Hooks() {
    BatchSpecHooks hooks;
    hooks.check = [](const ServeRequest&) { return std::string(); };
    hooks.open = [this](uint64_t id, int slot, const ServeRequest& r, size_t cached) {
      CHECK(states.emplace(id, Fresh(slot, r, cached)).second);
    };
    hooks.extend = [this](uint64_t id, int slot, const ServeRequest& r, size_t live) {
      CHECK(states.at(id).slot == slot);
      states.at(id) = Fresh(slot, r, live);
    };
    hooks.fork = [this](uint64_t id, uint64_t donor) { CHECK(states.at(id).slot != states.at(donor).slot); };
    hooks.chunk = [this](uint64_t id, size_t start, int count, bool) { Warm(id, start, count); };
    hooks.chunk_stacks = [this](uint64_t id, size_t start, int count, int, bool) { Warm(id, start, count); };
    hooks.first = [this](uint64_t id, int token) {
      CHECK(states.at(id).warm == states.at(id).request.ids.size());
      Emit(states.at(id), token);
    };
    hooks.close = [this](uint64_t id) { CHECK(states.erase(id) == 1); };
    hooks.replay = [](uint64_t) { return 0; };
    hooks.commit = [](uint64_t, int) { return std::optional<int>(); };
    hooks.packed = [this](const std::vector<uint64_t>& ids, const std::vector<int>&, const std::vector<int>& tokens) {
      for (size_t i = 0; i < ids.size(); ++i) Emit(states.at(ids[i]), tokens[i]);
    };
    hooks.step = [this](uint64_t id, int last, size_t remaining, uint64_t position) {
      const auto rows = Propose(id, last, remaining, position, states.at(id).request.spec);
      return Accept(id, 0, engine.Forward(rows.data(), int(rows.size()), 0, 1));
    };
    hooks.propose = [this](uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
      return VerifySpan{-1, Propose(id, last, remaining, position, std::min(cap, states.at(id).request.spec)), 0, 1};
    };
    hooks.accept = [this](uint64_t id, int first, std::span<const int> greedy) { return Accept(id, first, greedy); };
    hooks.settle = [] {};
    return hooks;
  }
};
}  // namespace protocol_fuzz
