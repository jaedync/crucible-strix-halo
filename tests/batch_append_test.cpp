// A held request that goes on in its slot (BatchSession::Append) against a cold prefill of the same tokens. The greedy ID
// of the mock depends on every row of the slot, so a lost, repeated or stale row changes the output.
#include "batch_mock_engine.h"
#include "../engine/serve/batch_serve_loop.h"

#include <cstdio>
#include <cstdlib>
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

template <class F>
void Refused(F&& f, const std::string& text) {
  try {
    f();
  } catch (const RecoverableOpenError& error) {
    if (std::string(error.what()).find(text) == std::string::npos) std::fprintf(stderr, "refusal: %s\n", error.what());
    CHECK(std::string(error.what()).find(text) != std::string::npos);
    return;
  }
  CHECK(false);
}

struct HashEngine : MockEngine {
  std::map<int, int> pending;  // per slot: verified rows whose recurrent state the next pass must replay
  int rows_run = 0, route = 0;
  std::map<int, std::vector<int>> routes;  // per slot: the expert count of each live row
  void SetPhaseRouting(int experts, bool) { route = experts; }
  int Length() const {
    const auto found = histories.find(selected);
    return found == histories.end() ? 0 : int(found->second.size());
  }
  int Next(int slot) const {
    uint32_t hash = 2166136261u;
    for (const int id : histories.at(slot)) hash = (hash ^ uint32_t(id + 1)) * 16777619u;
    return int((hash >> 7) % 14);  // 14 and 15 stay free for the tests
  }
  void Row(int slot, int id) {
    CHECK(size_t(StreamCapacity(slot)) > histories[slot].size());
    histories[slot].push_back(id);
    routes[slot].push_back(route);
    last.push_back(Next(slot));
    ++rows_run;
  }
  void Reset() { MockEngine::Reset(); pending[selected] = 0; routes[selected].clear(); }
  std::vector<int> Forward(const int* ids, int rows, int replay, int) {
    CHECK(replay == pending[selected]);
    pending[selected] = 0;
    last.clear();
    replays.push_back(replay);
    for (int row = 0; row < rows; ++row) Row(selected, ids[row]);
    return last;
  }
  std::vector<int> Prefill(const int* ids, int rows, const std::string&, bool predict, const PrefillBetween* between = nullptr,
                           int = 0) {
    CHECK(pending[selected] == 0);
    const int slot = selected;
    if (between && InterleaveAllowed(rows, kMaxRows, true)) between->run();
    selected = slot;
    last.clear();
    for (int row = 0; row < rows; ++row) Row(slot, ids[row]);
    last = {last.back()};
    return predict ? last : std::vector<int>{};
  }
  std::vector<int> ForwardBatch(const std::vector<int>& ids, const std::vector<int>& slots) {
    last.clear();
    for (size_t row = 0; row < ids.size(); ++row) {
      CHECK(pending[slots[row]] == 0);
      Row(slots[row], ids[row]);
    }
    return last;
  }
  std::vector<int> ForwardVerifySpans(const std::vector<VerifySpan>& spans) {
    last.clear();
    for (const auto& span : spans) {
      CHECK(span.replay == pending[span.stream]);
      pending[span.stream] = 0;
      for (const int id : span.tokens) Row(span.stream, id);
    }
    return last;
  }
  // The accepted rows of a verify pass stay. A rejected row leaves state that the next pass replays. The pass before a
  // hold accepts all its rows, so some full passes leave such rows too: the append must hand them to its first pass.
  void Settle(int slot, size_t rows, bool rejected) {
    histories[slot].resize(rows);
    pending[slot] = rejected || rows % 3 == 0 ? 2 : 0;
  }
};

// Drafts that are right with a chance of 3 in 4. It checks the rule of the pause: no step passes `remaining` tokens.
struct FakeSpec {
  struct State { int slot; ServeRequest request; sampling::PenaltyHistory penalties; std::vector<int> rows; uint64_t position; };
  HashEngine& engine;
  std::map<uint64_t, State> states;
  std::mt19937 rng{7};
  int extended = 0;
  std::vector<int> Propose(uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
    State& s = states.at(id);
    CHECK(remaining >= 1);
    s.rows = {last};
    s.position = position;
    auto copy = engine;
    while (s.rows.size() < std::min<size_t>(remaining, size_t(cap) + 1)) {
      copy.histories[s.slot].push_back(s.rows.back());
      s.rows.push_back(rng() % 4 ? copy.Next(s.slot) : int(rng() % 14));
    }
    return s.rows;
  }
  std::vector<int> Accept(uint64_t id, int first, std::span<const int> greedy) {
    State& s = states.at(id);
    std::vector<int> out;
    for (size_t row = 0; row < s.rows.size(); ++row) {
      const auto logits = engine.CopyLogits(1, first + int(row));
      out.push_back(s.request.sampling.HostDraw()
                        ? sampling::Draw(logits, s.request.sampling, s.penalties, s.position + row) : greedy[row]);
      if (s.penalties.Active()) s.penalties.Add(out.back());
      if (row + 1 < s.rows.size() && out.back() != s.rows[row + 1]) break;
    }
    engine.Settle(s.slot, engine.histories[s.slot].size() - s.rows.size() + out.size(), out.size() < s.rows.size());
    return out;
  }
  BatchSpecHooks Hooks() {
    BatchSpecHooks hooks;
    hooks.check = [](const ServeRequest&) { return std::string(); };
    hooks.open = [this](uint64_t id, int slot, const ServeRequest& r, size_t) {
      states[id] = State{slot, r, sampling::RequestPenalties(r.ids, r.sampling, 16), {}, 0};
    };
    hooks.extend = [this](uint64_t id, int slot, const ServeRequest& r, size_t live) {
      CHECK(states.contains(id) && states.at(id).slot == slot && live + 1 < r.ids.size());
      ++extended;
      states[id] = State{slot, r, sampling::RequestPenalties(r.ids, r.sampling, 16), {}, 0};
    };
    hooks.chunk = [](uint64_t, size_t, int, bool) {};
    hooks.first = [this](uint64_t id, int token) {
      if (states.at(id).penalties.Active()) states.at(id).penalties.Add(token);
    };
    hooks.close = [this](uint64_t id) { states.erase(id); };
    hooks.replay = [this](uint64_t id) { return engine.pending[states.at(id).slot]; };
    hooks.step = [this](uint64_t id, int last, size_t remaining, uint64_t position) {
      const auto rows = Propose(id, last, remaining, position, states.at(id).request.spec);
      const auto greedy = engine.Forward(rows.data(), int(rows.size()), engine.pending[states.at(id).slot], 1);
      return Accept(id, 0, greedy);
    };
    hooks.propose = [this](uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
      const auto rows = Propose(id, last, remaining, position, cap);
      return VerifySpan{-1, rows, engine.pending[states.at(id).slot], 1};
    };
    hooks.accept = [this](uint64_t id, int first, std::span<const int> greedy) { return Accept(id, first, greedy); };
    hooks.settle = [] {};
    return hooks;
  }
};

struct Rig {
  HashEngine engine;
  FakeSpec spec{engine, {}};
  BatchSession<HashEngine> session;
  explicit Rig(int slots = 2, int prefill = 12) : session(engine, slots) {
    engine.prefill_rows = prefill;
    session.SetSpecHooks(spec.Hooks());
  }
  // Runs `ids` until each one ends or holds. Returns the tokens of each request.
  std::map<uint64_t, std::vector<int>> Run(std::vector<uint64_t> ids, std::vector<BatchEvent> events = {}, bool solo = false) {
    std::map<uint64_t, std::vector<int>> out;
    for (;;) {
      for (const auto& event : events) {
        CHECK(!event.error);
        if (event.token) out[event.request_id].push_back(*event.token);
        if (event.done || event.held) std::erase(ids, event.request_id);
        if (event.held) held.push_back(event.request_id);
      }
      if (ids.empty()) return out;
      events = solo && ids.size() == 1 && spec.states.contains(ids[0]) ? session.SpecStep(ids[0]) : session.VerifyStep(ids);
    }
  }
  std::vector<int> Prompt(uint64_t id, bool solo = false) {
    std::vector<BatchEvent> events;
    while (events.empty()) events = session.Prefill(id);
    return Run({id}, events, solo)[id];
  }
  std::vector<uint64_t> held;
};

std::vector<int> Cold(const ServeRequest& request, bool solo) {
  Rig rig(1);
  rig.session.Open(1, request, true);
  return rig.Prompt(1, solo);
}

void TestRandomTurnsEqualAColdPrefill() {
  std::mt19937 rng(20);
  int holds = 0, spec_turns = 0, replayed = 0;
  for (int turn = 0; turn < 3000; ++turn) {
    Rig rig(2, rng() % 2 ? 12 : 0);
    const auto pick = [&](int low, int high) { return low + int(rng() % uint32_t(high - low + 1)); };
    ServeRequest first;
    for (int n = pick(1, 20); n > 0; --n) first.ids.push_back(pick(0, 13));
    first.stop_ids = {15};
    first.spec = pick(0, 1) * pick(1, 4);
    first.pause_at = pick(1, 9);
    first.max_tokens = first.pause_at + pick(1, 8);
    if (pick(0, 1)) {
      first.sampling.temperature = .8;
      first.sampling.seed = rng();
    }
    if (pick(0, 2) == 0) first.sampling.presence_penalty = .5;
    // This penalty reads the prompt too: the append goes on with the history of the held request.
    if (pick(0, 2) == 0) first.sampling.repetition_penalty = 1.5;
    const bool solo = pick(0, 1);
    const auto opened = rig.session.Open(5, first, true);
    CHECK(opened.size() == 1);
    // A peer decodes in the same passes, before and after the hold.
    ServeRequest peer = Request(pick(0, 13), 30);
    if (pick(0, 1)) rig.session.Open(6, peer), rig.Run({6}, {}, false).size();
    const auto thought = rig.Prompt(5, solo);
    if (rig.held.empty()) {  // a drawn stop token
      CHECK(thought.back() == 15);
      continue;
    }
    ++holds;
    CHECK(rig.held == std::vector<uint64_t>{5} && thought.size() == size_t(first.pause_at));
    if (pick(0, 3) == 0) {
      // The thought ended: the request goes on with no row, as if it had no pause.
      const int rows = rig.engine.rows_run;
      rig.session.ReleaseHold(5);
      CHECK(rig.engine.rows_run == rows);
      const auto rest = rig.Run({5}, {}, solo)[5];
      auto whole = first;
      whole.pause_at = 0;
      auto all = thought;
      all.insert(all.end(), rest.begin(), rest.end());
      CHECK(all == Cold(whole, solo));
      continue;
    }
    ServeRequest next = first;
    next.pause_at = 0;
    next.ids.insert(next.ids.end(), thought.begin(), thought.end());
    const int added = pick(1, 14);
    for (int n = 0; n < added; ++n) next.ids.push_back(pick(0, 14));
    next.max_tokens = pick(1, 9);
    if (pick(0, 4) == 0) next.spec = next.spec ? 0 : 3;
    replayed += rig.engine.pending[0] != 0;
    spec_turns += first.spec > 0 && next.spec > 0;
    const int rows = rig.engine.rows_run;
    const auto events = rig.session.Append(5, next);
    CHECK(events.size() == 1 && events[0].slot_generation == opened[0].slot_generation && !events[0].token);
    CHECK(events[0].cached_tokens == first.ids.size() + thought.size() - 1);
    std::vector<BatchEvent> prompt;
    while (prompt.empty()) prompt = rig.session.Prefill(5);
    CHECK(rig.engine.rows_run == rows + added + 1);
    CHECK((rig.Run({5}, prompt, solo)[5]) == Cold(next, solo));
    CHECK(rig.session.Active() == 0 || rig.session.Active() == 1);
  }
  std::fprintf(stderr, "random turns: %d holds, %d appends with drafts, %d with rows to replay\n", holds, spec_turns, replayed);
  CHECK(holds > 1500 && spec_turns > 300 && replayed > 100);
}

void TestRefusalsKeepTheSlotHeld() {
  Rig rig(2);
  auto first = Request(3, 12);
  first.pause_at = 4;
  rig.session.Open(5, first, true);
  Refused([&] { rig.session.ReleaseHold(5); }, "held request");  // no prefill yet
  const auto thought = rig.Prompt(5);
  CHECK(thought.size() == 4);
  auto next = first;
  next.pause_at = 0;
  next.ids.insert(next.ids.end(), thought.begin(), thought.end());
  Refused([&] { rig.session.Append(5, next); }, "extend the tokens");
  next.ids.push_back(14);
  Refused([&] { rig.session.Append(6, next); }, "held request");
  auto bad = next;
  bad.ids[2] = (bad.ids[2] + 1) % 14;
  Refused([&] { rig.session.Append(5, bad); }, "extend the tokens");
  bad = next;
  bad.max_tokens = 64;
  Refused([&] { rig.session.Append(5, bad); }, "context");
  bad = next;
  bad.cache_control = "bypass";
  Refused([&] { rig.session.Append(5, bad); }, "cannot change");
  bad = next;
  bad.ids.push_back(kVocab);
  Refused([&] { rig.session.Append(5, bad); }, "token IDs");
  bad = next;
  bad.constraint = ConstraintSpec{"json_schema", "{}", false};
  Refused([&] { rig.session.Append(5, bad); }, "constraint");
  for (const auto& step : std::vector<std::function<void()>>{[&] { rig.session.Step({5}); }, [&] { rig.session.VerifyStep({5}); },
                                                              [&] { rig.session.Prefill(5); }}) {
    bool refused = false;
    try { step(); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused && !rig.session.Poisoned());
  }
  rig.session.Append(5, next);
  Refused([&] { rig.session.Append(5, next); }, "held request");
  CHECK(rig.Prompt(5) == Cold(next, false));
  CHECK(rig.session.Active() == 0);
  // A close frees a held slot, and the next request gets a new generation.
  const auto one = rig.session.Open(8, first, true);
  rig.Prompt(8);
  rig.session.Close(8);
  CHECK(rig.session.Active() == 0);
  auto fresh = first;
  fresh.pause_at = 0;
  CHECK(rig.session.Open(9, fresh, true)[0].slot_generation != 0 && one[0].slot_generation != 0);
  CHECK(rig.Prompt(9) == Cold(fresh, false));
}

// Rows that ran with one expert count must not belong to a request that names another one.
void TestAnAppendKeepsTheThinkingRoute() {
  Rig rig(1);
  // The request lines of the server: the parser puts the phases in the state tenant, and the close changes them.
  int end_id = 14;
  const auto wire = [&](const std::vector<int>& ids, const std::string& phases) {
    std::string line = R"({"ids":[)";
    for (size_t i = 0; i < ids.size(); ++i) line += (i ? "," : "") + std::to_string(ids[i]);
    return ParseServeRequest(line + R"(],"max_tokens":12,"spec":0,"think_moe_top_k":12,"think_end_id":)" +
                             std::to_string(end_id) + "," + phases + "}", 64);
  };
  const auto first = wire({3}, R"("in_thinking":1,"pause_at":4)");
  rig.session.Open(5, first, true);
  const auto thought = rig.Prompt(5);
  CHECK(thought.size() == 4 && rig.held.size() == 1);
  auto ids = first.ids;
  ids.insert(ids.end(), thought.begin(), thought.end());
  ids.push_back(14);
  const std::string closed = R"("in_thinking":0,"think_moe_end":)" + std::to_string(ids.size() - 1);
  const auto next = wire(ids, closed);
  CHECK(next.tenant != first.tenant);
  auto bad = wire(ids, closed + R"(,"tenant":")" + std::string(64, 'a') + "\"");
  Refused([&] { rig.session.Append(5, bad); }, "cannot change the tenant");
  bad = next;
  bad.think_moe_top_k = 16;
  Refused([&] { rig.session.Append(5, bad); }, "cannot change");
  bad = next;
  bad.think_moe_alpha_norm = !bad.think_moe_alpha_norm;
  Refused([&] { rig.session.Append(5, bad); }, "cannot change");
  bad = next;
  // The slot has 4 live rows: the prompt and all thought tokens but the last. One native row among them is too many.
  bad.think_moe_end = 3;
  Refused([&] { rig.session.Append(5, bad); }, "cannot change");
  rig.session.Append(5, next);
  CHECK(!rig.Prompt(5).empty());
  const auto& routes = rig.engine.routes.at(0);
  CHECK(routes.size() > ids.size());
  for (size_t row = 0; row < routes.size(); ++row) CHECK((routes[row] == 12) == (row < ids.size() - 1));

  // The boundary can be the first row that has not run.
  rig.session.Open(6, first, true);
  CHECK(rig.Prompt(6) == thought);
  rig.session.Append(6, wire(ids, R"("in_thinking":0,"think_moe_end":4)"));
  rig.Prompt(6);
  for (size_t row = 0; row < rig.engine.routes.at(0).size(); ++row) CHECK((rig.engine.routes.at(0)[row] == 12) == (row < 4));

  // The model ended its thought before the hold, so the last held row is native. No route of a new line fits.
  end_id = thought[1];
  CHECK(thought[0] != end_id);
  rig.session.Open(7, wire({3}, R"("in_thinking":1,"pause_at":4)"), true);
  CHECK(rig.Prompt(7) == thought);
  Refused([&] { rig.session.Append(7, wire(ids, R"("in_thinking":1)")); }, "cannot change");
  Refused([&] { rig.session.Append(7, wire(ids, closed)); }, "cannot change");
  rig.session.ReleaseHold(7);
}

// The slot points of the answer belong to another turn than those of the thought, as with a new request.
void TestAnAppendOwnsItsCheckpoints() {
  HashEngine engine;
  engine.prefill_rows = 12;
  std::vector<uint64_t> owners;
  BatchCacheHooks hooks;
  hooks.restore = [](const ServeRequest&) -> BatchRestore { return 0; };
  hooks.peek = [](const ServeRequest&) { return size_t(0); };
  hooks.checkpoint_save = [](int, int) {};
  hooks.checkpoint_load = [&](int slot, int, const SlotCheckpoint& point) {
    owners.push_back(point.owner);
    engine.histories[slot] = point.hist;
  };
  BatchSession<HashEngine> session(engine, 1);
  session.SetCacheHooks(hooks);
  const auto finish = [&](uint64_t id) {
    std::vector<int> out;
    for (;;) {
      auto events = out.empty() ? session.Prefill(id) : session.Step({id});
      for (const auto& event : events) {
        if (event.token) out.push_back(*event.token);
        if (event.done || event.held) return out;
      }
    }
  };
  auto first = Request(3, 12);
  first.ids.assign(20, 3);
  first.pause_at = 4;
  session.Open(5, first, true);
  const auto thought = finish(5);
  auto next = first;
  next.pause_at = 0;
  next.max_tokens = 2;
  next.ids.insert(next.ids.end(), thought.begin(), thought.end());
  next.ids.insert(next.ids.end(), 14, 14);
  session.Append(5, next);
  finish(5);
  next.ids.push_back(1);
  session.Open(6, next, true);
  finish(6);
  CHECK(owners.size() == 1 && owners[0] != 5);
}

void TestAStopEndsTheRequestAtItsPause() {
  auto first = Request(3, 12);
  first.stop_ids = {15};
  const auto tokens = Cold(first, false);
  first.pause_at = 3;
  first.stop_ids = {tokens[2]};
  Rig rig(1);
  rig.session.Open(1, first, true);
  rig.Prompt(1);
  CHECK(rig.held.empty() && rig.session.Active() == 0);
}

// A decoder that reaches its pause inside an interleaved chunk takes no later pass of the chunk.
void TestAnInterleavedDecoderHolds() {
  struct Passes : HashEngine {
    std::vector<int> Prefill(const int* ids, int rows, const std::string& name, bool predict,
                             const PrefillBetween* between = nullptr, int keep = 0) {
      const int slot = selected;
      if (between) for (int pass = 0; pass < 6; ++pass) between->run();
      selected = slot;
      return HashEngine::Prefill(ids, rows, name, predict, nullptr, keep);
    }
  } engine;
  engine.prefill_rows = 12;
  BatchSession<Passes> session(engine, 2);
  auto first = Request(3, 12);
  first.pause_at = 4;
  session.Open(1, first);
  auto prompt = Request(1, 3);
  prompt.ids.assign(20, 1);
  session.Open(2, prompt, true);
  std::vector<int> tokens;
  int holds = 0;
  session.Prefill(2, {1}, 8, [&](std::vector<BatchEvent> part) {
    CHECK(holds == 0);
    for (const auto& event : part) {
      CHECK(event.request_id == 1);
      if (event.token) tokens.push_back(*event.token);
      holds += event.held;
    }
  });
  CHECK(holds == 1 && tokens.size() == 3);
}

// A direct caller gets the checks of the request line, and exact mode takes no pause.
void TestThePauseIsChecked() {
  HashEngine engine;
  engine.prefill_rows = 12;
  BatchSession<HashEngine> session(engine, 1);
  auto request = Request(3, 6);
  for (const int pause : {-1, 6, 7}) {
    request.pause_at = pause;
    Refused([&] { session.Open(1, request, true); }, "pause_at must be positive and below max_tokens");
  }
  request.pause_at = 2;
  setenv("CRUCIBLE_EXACT", "1", 1);
  Refused([&] { session.Open(1, request, true); }, "pause_at needs the default numerics");
  unsetenv("CRUCIBLE_EXACT");
  session.Open(1, request, true);
  CHECK(session.Active() == 1);
}

void TestWire() {
  struct Lines : BatchServeOutput {
    std::vector<std::string> lines;
    void Line(std::string_view line) override { lines.emplace_back(line); }
    void Flush() override {}
  } out;
  struct Engine : HashEngine {
    void EnableProfile(bool) {}
    void Report(int) {}
  } engine;
  engine.prefill_rows = 12;
  BatchSession<Engine> session(engine, 2);
  BatchCommandLoop<Engine> loop(engine, session, 64, out);
  const auto send = [&](const std::string& line) {
    out.lines.clear();
    CHECK(loop.Handle(line, false));
    return out.lines;
  };
  const auto open = [&](const std::string& op, const std::string& ids, const std::string& extra) {
    return send("{\"op\":\"" + op + "\",\"request_id\":7,\"request\":{\"ids\":[" + ids + "],\"max_tokens\":9,\"spec\":0" + extra + "}}");
  };
  for (const char* bad : {",\"pause_at\":0", ",\"pause_at\":9", ",\"pause_at\":-1", ",\"pause_at\":\"3\""})
    CHECK(open("open", "1,2", bad)[0].find("\"event\":\"error\"") != std::string::npos);
  open("open", "1,2", ",\"pause_at\":2");
  const auto prompt = send(R"({"op":"prefill","request_id":7})");
  CHECK(prompt.size() == 2);
  const auto held = send(R"({"op":"step","request_ids":[7]})");
  CHECK(held.size() == 3 && held[1] == R"({"event":"held","request_id":7,"slot_generation":1})");
  const auto token = [](const std::string& line) { return line.substr(line.find("\"id\":") + 5, line.rfind('}') - line.find("\"id\":") - 5); };
  const std::string ids = "1,2," + token(prompt[0]) + "," + token(held[0]);
  const auto refused = open("append", ids, "");
  CHECK(refused.size() == 2 && refused[0].find("\"recoverable\":true") != std::string::npos);
  for (const char* bad : {R"({"op":"append"})", R"({"op":"append","request_id":0})", R"({"op":"append","request_id":7,"every":2})"})
    CHECK(send(bad)[0].find("append requires a positive request_id") != std::string::npos);
  const auto opened = open("append", ids + ",14", "");
  CHECK(opened.size() == 2 && opened[0] == R"({"event":"opened","request_id":7,"slot_generation":1,"slot_context":64,"cached_tokens":3})");
  CHECK(opened[1].find(R"("event":"batch_end","op":"append")") != std::string::npos);
  CHECK(send(R"({"op":"append","request_id":7})")[0].find("append needs a held request") != std::string::npos);
  CHECK(send(R"({"op":"prefill","request_id":7})")[0].find("\"event\":\"token\"") != std::string::npos);
  BatchReadyFields ready;
  CHECK(BatchReadyLine(ready).find("append") == std::string::npos);
  ready.append = true;
  CHECK(BatchReadyLine(ready).find(",\"append\":true,") != std::string::npos);
}

}  // namespace

int main() {
  TestRandomTurnsEqualAColdPrefill();
  TestRefusalsKeepTheSlotHeld();
  TestAnAppendKeepsTheThinkingRoute();
  TestAnAppendOwnsItsCheckpoints();
  TestAStopEndsTheRequestAtItsPause();
  TestAnInterleavedDecoderHolds();
  TestThePauseIsChecked();
  TestWire();
  std::puts("batch_append_test: all tests pass");
}
