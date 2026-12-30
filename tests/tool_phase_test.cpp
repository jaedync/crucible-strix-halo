#include "batch_mock_engine.h"
#include <cassert>
#include <random>

using namespace crucible;
using namespace crucible::sampling;

namespace {
void Reject(const std::string& fields) {
  try {
    ParseServeRequest(R"({"ids":[1],)" + fields + "}", 64);
    assert(false);
  } catch (const std::runtime_error&) {}
}

void TestProtocol() {
  const auto r = ParseServeRequest(R"({"ids":[1],"tool_sampling":{"top_k":2,"frequency_penalty":0.5},
    "output_sampling":{"temperature":0.7,"top_p":0.8},"temperature":1,"seed":34,"min_p":0.05,
    "in_thinking":1,"think_end_id":3,"tool_start_id":2,"tool_end_id":3,
    "think_moe_top_k":32,"think_moe_alpha_norm":true})", 64);
  const auto& tool = *r.tool_sampling;
  assert(tool.temperature == 0.7 && tool.top_p == 0.8 && tool.min_p == 0.05 && tool.seed == 34);
  assert(tool.frequency_penalty == 0.5 && tool.top_k == 2 && !r.output_sampling->Penalized());
  assert(r.RouteK(r.Initial(), 10, 8) == 32 && r.RouteAlpha(r.Initial(), false));
  assert(r.RouteK(Phase::Output, 10, 8) == 8 && !r.RouteAlpha(Phase::ToolCall, true));
  const auto resumed = ParseServeRequest(R"({"ids":[1,2],"tool_start_id":2,"tool_end_id":3,
      "in_tool_call":1,"tool_sampling":{},"top_k":4,"think_moe_top_k":1,"think_moe_end":1})", 64);
  assert(resumed.Initial() == Phase::ToolCall && resumed.tool_sampling->top_k == 4);
  for (auto field : {R"("tool_sampling":{})", R"("think_moe_top_k":0)", R"("think_moe_top_k":33)",
                     R"("think_moe_top_k":2,"think_moe_start":2)", R"("crucible_confidence":0)",
                     R"("think_moe_alpha_norm":1)", R"("think_moe_top_k":2,"think_moe_alpha_norm":2)",
                     R"("think_moe_top_k":4,"in_thinking":1)", R"("think_moe_top_k":2,"think_moe_end":2)",
                     R"("tool_sampling":{},"tool_start_id":2,"tool_end_id":2)", R"("in_tool_call":1)",
                     R"("tool_sampling":{},"tool_start_id":2,"tool_end_id":-1)",
                     R"("tool_start_id":1,"tool_end_id":2,"tool_sampling":{"seed":3})",
                     R"("tool_start_id":1,"tool_end_id":2,"tool_sampling":{"min_p":-0.1})",
                     R"("tool_start_id":1,"tool_end_id":2,"tool_sampling":{"top_p":1,"top_p":1})"}) Reject(field);
#ifdef QWEN4_MODEL_TARGET
  const auto routed = [](int k, int start) {
    return ParseServeRequest(R"({"ids":[1,2,3],"in_thinking":1,"think_end_id":4,"crucible_confidence":1,)"
                            R"("think_moe_top_k":)" + std::to_string(k) + R"(,"think_moe_start":)" +
                            std::to_string(start) + "}", 64);
  };
  assert(routed(10, 3).crucible_confidence && routed(10, 3).NativePrompt());
  assert(routed(10, 3).tenant == routed(16, 3).tenant);
  assert(routed(10, 3).tenant != routed(10, 2).tenant);
  assert(routed(10, 2).tenant != routed(16, 2).tenant);
  assert(routed(10, 1).tenant != routed(10, 2).tenant);
#else
  Reject(R"("think_moe_top_k":2,"think_moe_start":1)");
  Reject(R"("crucible_confidence":1)");
#endif
  auto p = static_cast<Phases>(r);
  assert(!p.Error(16, 31).empty());
  assert(PhaseTenant(kLocalTenant, {}) == kLocalTenant);
  auto key = PhaseTenant(kLocalTenant, p);
  assert(key != kLocalTenant);
  p.think_moe_alpha_norm = false;
  assert(key != PhaseTenant(kLocalTenant, p));
  p.think_moe_alpha_norm = true;
  --p.think_moe_top_k;
  assert(key != PhaseTenant(kLocalTenant, p));
}

// A scalar oracle commits exactly the accepted prefix. Every rejected suffix must leave phase and counts unchanged.
void TestRollback() {
  const auto r = ParseServeRequest(R"({"ids":[0],"in_thinking":1,"think_end_id":1,"tool_start_id":2,
      "tool_end_id":3,"think_moe_top_k":4,"think_moe_alpha_norm":1,"output_sampling":{"temperature":1,"top_k":1},
      "tool_sampling":{"presence_penalty":1}})", 64);
  std::mt19937 gen(913);
  constexpr int vocab = 8;
  for (int trial = 0; trial < 500; ++trial) {
    std::vector<int> tokens{2,3,1,2,4,3,2,4,3};
    for (int i = 0; i < 32; ++i) tokens.push_back(gen() % vocab);
    auto hist = RequestPenalties(r.ids, r.sampling, r, vocab);
    Phase phase = r.Initial();
    int state = 0, counts[vocab]{};
    for (size_t pos = 0; pos < tokens.size();) {
      const size_t n = std::min<size_t>(tokens.size() - pos, trial ? 1 + gen() % 16 : 16);
      std::vector<int> drafts(tokens.begin() + pos, tokens.begin() + pos + n - 1);
      const size_t accept = trial ? gen() % n : n - 1;
      if (accept < drafts.size()) drafts[accept] ^= 1;
      std::vector<float> scores(n * vocab);
      std::vector<int> greedy(n);
      int projected = state;
      for (size_t i = 0; i < n; ++i) {
        const int t = tokens[pos + i];
        greedy[i] = projected == 0 ? t : (t ^ 1);
        scores[i * vocab + t] = 10;
        if (projected == 0 && t == 1) projected = 1;
        else if (projected == 1 && t == 2) projected = 2;
        else if (projected == 2 && t == 3) projected = 1;
      }
      const auto result = MatchAcceptPhased(drafts, greedy, r.sampling, r, phase, pos, scores, vocab,
          [](int) -> std::vector<float> { throw std::logic_error("unexpected fallback"); }, &hist);
      assert(result.size() == accept + 1);
      for (int i = 0; i < vocab; ++i) assert(hist.Count(i) == counts[i]);
      for (int token : result) {
        assert(token == tokens[pos++]);
        const auto& expected = state == 0 ? r.sampling : state == 1 ? *r.output_sampling : *r.tool_sampling;
        assert(&r.Active(r.sampling, phase) == &expected);
        assert(r.RouteK(phase, 10, 8) == (state ? 8 : 4));
        assert(r.RouteAlpha(phase, false) == (state == 0));
        if (state == 0 && token == 1) state = 1;
        else if (state == 1 && token == 2) state = 2;
        else if (state == 2 && token == 3) state = 1;
        phase = r.Next(phase, token);
        hist.Add(token);
        ++counts[token];
      }
    }
  }
}
struct RoutedEngine : MockEngine {
  std::vector<std::pair<int, bool>> routes;
  std::vector<HeadScreenHint> hints;
  std::pair<int, bool> route{};
  HeadScreenHint hint = HeadScreenHint::kGreedy;
  HeadScreenHint SetHeadScreenHint(HeadScreenHint h) { return std::exchange(hint, h); }
  void SetPhaseRouting(int k, bool alpha) { route = {k, alpha}; }
  void Record() { routes.push_back(route); hints.push_back(hint); }
  std::vector<int> Forward(const int* ids, int n, int replay, int keep) {
    Record();
    return MockEngine::Forward(ids, n, replay, keep);
  }
  std::vector<int> ForwardBatch(const std::vector<int>& ids, const std::vector<int>& slots) {
    Record();
    return MockEngine::ForwardBatch(ids, slots);
  }
  std::vector<int> ForwardVerifySpans(const std::vector<VerifySpan>& spans) {
    Record();
    return MockEngine::ForwardVerifySpans(spans);
  }
};

void TestBatch() {
  RoutedEngine engine;
  BatchSession<RoutedEngine> session(engine, 2);
  auto req = ParseServeRequest(R"({"ids":[0],"spec":0,"max_tokens":6,"in_thinking":1,"think_end_id":2,
      "tool_start_id":3,"tool_end_id":5,"tool_sampling":{"temperature":1,"top_k":1},
      "think_moe_top_k":4,"think_moe_alpha_norm":1})", 64);
  const auto other = Request(6, 3);
  session.Open(1, req);
  session.Open(2, other);
  assert(session.PlanStepBuckets({1, 2}).size() == 2);
  assert(engine.hints.front() == HeadScreenHint::kExact);
  assert(engine.routes.front() == std::make_pair(4, true));
  assert(engine.routes.back() == std::make_pair(0, false));
  auto results = session.VerifyStep({1, 2});
  assert(results.at(0).token == 2 && results.at(1).token == 8);
  assert(engine.routes.size() == 4);
  assert(engine.routes[2] != engine.routes[3]);
  session.Close(2);
  for (int token : {3, 4, 5, 6}) {
    assert(session.Step({1}).front().token == token);
    assert(engine.routes.back() == std::make_pair(kTopK, false));
  }
  assert(engine.copied_logits == 2);
  const auto resume = ParseServeRequest(R"({"ids":[0,1,2,3],"spec":0,"max_tokens":1,
      "think_moe_top_k":4,"think_moe_end":2})", 64);
  Complete(session, 3, resume);
  assert(engine.routes[engine.routes.size() - 2] == std::make_pair(4, false));
  assert(engine.routes.back() == std::make_pair(kTopK, false));
  assert(engine.chunks[engine.chunks.size() - 2] == 2 && engine.chunks.back() == 2);
}

void TestBoundedPrefill() {
  RoutedEngine engine;
  engine.context = 2048;
  engine.prefill_rows = 1024;
  engine.launch_rows = 2048;
  BatchSession<RoutedEngine> session(engine, 1);
  auto req = ParseServeRequest(R"({"ids":[1],"spec":0,"max_tokens":1,"in_thinking":1,"think_end_id":2,
      "think_moe_top_k":32})", 2048);
  req.ids.resize(1152, 1);
  Complete(session, 1, req);
  assert((engine.chunks == std::vector<int>{-512, -512, -128}));
  engine.chunks.clear();
  req.think_moe_top_k = kTopK;
  Complete(session, 2, req);
  const auto native = std::exchange(engine.chunks, {});
  req.think_moe_top_k = 0;
  Complete(session, 3, req);
  assert(native == engine.chunks);
  // Replaying a forced close at native width must keep the exact same launch schedule.
  req.in_thinking = false;
  req.think_moe_top_k = kTopK;
  req.think_moe_end = 147;
  engine.chunks.clear();
  Complete(session, 4, req);
  assert(native == engine.chunks);
  // An engine with PhaseMoePrefillRows lifts -prime (k=12) chunks off the 512-row floor while still honoring think_moe_end.
  struct WidePhaseEngine : RoutedEngine {
    int PhaseMoePrefillRows(int width) const { return width == 12 ? 4096 : kPhaseMoePrefillRows; }
  };
  WidePhaseEngine wide_eng;
  wide_eng.context = 8192;
  wide_eng.prefill_rows = 4096;
  wide_eng.launch_rows = 8192;
  BatchSession<WidePhaseEngine> wide_sess(wide_eng, 1);
  auto prime = ParseServeRequest(R"({"ids":[1],"spec":0,"max_tokens":1,"in_thinking":1,"think_end_id":2,
      "think_moe_top_k":12})", 8192);
  prime.ids.resize(4096, 1);
  Complete(wide_sess, 1, prime);
  assert((wide_eng.chunks == std::vector<int>{-4096}));
  wide_eng.chunks.clear();
  prime.in_thinking = false;
  prime.think_moe_end = 1500;
  Complete(wide_sess, 2, prime);
  assert((wide_eng.chunks == std::vector<int>{-1500, -(4096 - 1500)}));
}

// The batch protocol requires a first token for each selected ID, even when a route splits its prefill.
void TestRoutedPrefillBatch() {
  RoutedEngine engine;
  engine.context = 2048;
  engine.prefill_rows = 1024;
  BatchSession<RoutedEngine> session(engine, 4);
  auto cold = Request(1, 3);
  cold.ids.assign(513, 1);
  cold.in_thinking = true;
  cold.think_end_id = 2;
  cold.think_moe_top_k = 4;
  auto resumed = Request(3, 3);
  resumed.ids.assign(48, 3);
  resumed.think_moe_top_k = 4;
  resumed.think_moe_end = 17;
  auto peer = Request(5, 3);
  peer.ids.assign(32, 5);
  session.Open(1, cold, true);
  session.Open(2, resumed, true);
  session.Open(3, peer, true);
  session.Open(4, peer, true);
  std::map<uint64_t, int> first;
  for (const auto& ev : session.PrefillBatch({1, 2, 3, 4})) {
    if (ev.token) assert(first.emplace(ev.request_id, *ev.token).second);
  }
  assert(first.size() == 4);
  assert(first.at(1) == 2 && first.at(2) == 4 && first.at(3) == 6 && first.at(4) == 6);
  assert(engine.histories.at(0) == cold.ids && engine.histories.at(1) == resumed.ids);
  assert(engine.prefill_batch_widths == std::vector<int>{64});
  assert(session.Step({1, 2, 3, 4}).size() == 4);
}

void TestRoutedTailReserve() {
  RoutedEngine engine;
  BatchSession<RoutedEngine> session(engine, 1);
  BatchCacheHooks cache;
  std::vector<size_t> expected;
  int saved = 0;
  cache.expect = [&](const ServeRequest&, int, size_t rows) { expected.push_back(rows); };
  cache.tail = [&](const ServeRequest&, std::span<const int>, int, BatchTailSource) -> std::optional<BatchResident> {
    ++saved;
    return std::nullopt;
  };
  session.SetCacheHooks(cache);
  auto routed = Request(1, 3);
  routed.in_thinking = true;
  routed.think_end_id = 2;
  routed.think_moe_top_k = 4;
  Complete(session, 1, routed);
  assert(expected.empty() && saved == 0);
  Complete(session, 2, Request(1, 3));
  assert((expected == std::vector<size_t>{4, 0}) && saved == 1);
}

void TestDraftBoundary() {
  Phases p;
  p.think_moe_top_k = 3;
  p.think_end_id = 9;
  const Options greedy{.temperature = 0};
  const auto close = p.Next(Phase::Thinking, p.think_end_id);
  assert(PhaseAllowsDraftLead(greedy, p, Phase::Thinking, Phase::Thinking));
  assert(!PhaseAllowsDraftLead(greedy, p, Phase::Thinking, close));
  assert(PhaseAllowsDraftLead(greedy, p, close, close));
  auto native = p;
  native.think_moe_top_k = kTopK;
  assert(PhaseAllowsDraftLead(greedy, native, Phase::Thinking, close));
  native.output_sampling = Options{.temperature = 0.5};
  assert(!PhaseAllowsDraftLead(greedy, native, Phase::Thinking, close));
  std::vector<int> draft{7,8,9,10};
  std::vector<int> buckets{1,2,3,4};
  p.LimitDrafts(draft, Phase::Output, kTopK, buckets);
  assert(draft.size() == 4 && buckets.size() == draft.size());
  p.LimitDrafts(draft, Phase::Thinking, kTopK, buckets);
  assert((draft == std::vector<int>{7,8}));
  assert((buckets == std::vector<int>{1,2}));
  for (int close_at = 0; close_at <= 8; ++close_at) {
    for (bool value_chain : {false, true}) {
      draft.assign(8, 7);
      if (close_at < 8) draft[close_at] = p.think_end_id;
      buckets.assign(value_chain ? 8 : 0, 1);
      p.LimitDrafts(draft, Phase::Thinking, kTopK, buckets);
      assert(draft.size() == size_t(close_at));
      assert(buckets.size() == (value_chain ? draft.size() : 0));
    }
  }
  p.tool_sampling = Options{.temperature = 1, .top_k = 20};
  ShortlistRowSpecs specs{};
  FillPhaseShortlist(specs, 0, {}, p, Phase::Thinking);
  assert(specs.k[0] == 20);
  p.output_sampling = Options{.temperature = 1, .top_k = 24};
  FillPhaseShortlist(specs, 1, {}, p, Phase::ToolCall);
  assert(specs.k[1] == 24);
}

void TestMultiTokenToolPhases() {
  // Default single-token engine parser (allow_multi_tool = false) must fail closed on tool_start_ids/tool_end_ids.
  Reject(R"("tool_sampling":{},"tool_start_ids":[10,11],"tool_end_ids":[12,13])");
  Reject(R"("tool_start_ids":[10,11])");

  auto parse_multi = [](const std::string& json) {
    PhaseParser parser;
    st::Scanner s(json, "multi-test", /*recover=*/true);
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string k = s.Str();
      s.Expect(':');
      assert(parser.Read(k, s));
      s.Separator('}');
    }
    s.Expect('}');
    Phases p;
    parser.Apply(p, Options{}, 64, 32, /*allow_multi_tool=*/true);
    return p;
  };

  // Valid multi-token sequences (overlapping prefix [10,11,10,12] and close [10,13,11]).
  const auto mp = parse_multi(
      R"({"in_thinking":1,"think_end_id":5,"tool_sampling":{"temperature":0.15},
          "tool_start_ids":[10,11,10,12],"tool_end_ids":[10,13,11]})");
  assert(mp.HasMultiTokenToolDelimiters());
  PhaseState st = mp.InitialState();
  assert(st.phase == Phase::Thinking && st.match_len == 0);
  // Tool start sequence during Thinking must be ignored completely.
  for (int t : {10, 11, 10, 12, 10, 11}) {
    st = mp.Step(st, t);
    assert(st.phase == Phase::Thinking && st.match_len == 0);
  }
  // </think> closes Thinking -> Output with match_len=0.
  st = mp.Step(st, 5);
  assert(st.phase == Phase::Output && st.match_len == 0);
  // Overlapping prefix [10, 11, 10, 11, 10, 12] must fall back via KMP and match on 12!
  st = mp.Step(st, 10); assert(st.phase == Phase::Output && st.match_len == 1);
  st = mp.Step(st, 11); assert(st.phase == Phase::Output && st.match_len == 2);
  st = mp.Step(st, 10); assert(st.phase == Phase::Output && st.match_len == 3);
  st = mp.Step(st, 11); assert(st.phase == Phase::Output && st.match_len == 2);
  st = mp.Step(st, 10); assert(st.phase == Phase::Output && st.match_len == 3);
  st = mp.Step(st, 9);  assert(st.phase == Phase::Output && st.match_len == 0);  // false prefix resets
  st = mp.Step(st, 10); assert(st.phase == Phase::Output && st.match_len == 1);
  st = mp.Step(st, 11); assert(st.phase == Phase::Output && st.match_len == 2);
  st = mp.Step(st, 10); assert(st.phase == Phase::Output && st.match_len == 3);
  st = mp.Step(st, 12); assert(st.phase == Phase::ToolCall && st.match_len == 0);
  // Inside ToolCall: false close [10, 10, 13, 9] stays in ToolCall; repeated [10, 10, 13, 11] closes!
  st = mp.Step(st, 10); assert(st.phase == Phase::ToolCall && st.match_len == 1);
  st = mp.Step(st, 10); assert(st.phase == Phase::ToolCall && st.match_len == 1);
  st = mp.Step(st, 13); assert(st.phase == Phase::ToolCall && st.match_len == 2);
  st = mp.Step(st, 9);  assert(st.phase == Phase::ToolCall && st.match_len == 0);
  st = mp.Step(st, 10); assert(st.phase == Phase::ToolCall && st.match_len == 1);
  st = mp.Step(st, 10); assert(st.phase == Phase::ToolCall && st.match_len == 1);
  st = mp.Step(st, 13); assert(st.phase == Phase::ToolCall && st.match_len == 2);
  st = mp.Step(st, 11); assert(st.phase == Phase::Output && st.match_len == 0);

  // Single-token compatibility: Step({p, 0}, tok) matches Next(p, tok) identically.
  const auto sp = parse_multi(
      R"({"in_thinking":1,"think_end_id":5,"tool_sampling":{"temperature":0.15},"tool_start_id":7,"tool_end_id":8})");
  assert(!sp.HasMultiTokenToolDelimiters());
  Phase p_old = sp.Initial();
  PhaseState s_new = sp.InitialState();
  for (int t : {7, 8, 5, 7, 9, 8, 7, 8}) {
    p_old = sp.Next(p_old, t);
    s_new = sp.Step(s_new, t);
    assert(s_new.phase == p_old && s_new.match_len == 0);
  }

  // DeepSeek-V4.1 BPE `">\n"` regression: `<｜DSML｜ calls` ([30, 128825, 10699]) and
  // `</｜DSML｜ calls` ([1718, 128825, 10699]) match both bare `>` (32) and merged `>\n` (1018)
  // without colliding with `<｜DSML｜ invoke>` ([30, 128825, 10700, ...]).
  {
    PhaseParser parser;
    const std::string json =
        R"({"in_thinking":1,"think_end_id":128799,"output_sampling":{"temperature":0.5},
            "tool_sampling":{"temperature":0.15},
            "tool_start_ids":[30,128825,10699],"tool_end_ids":[1718,128825,10699]})";
    st::Scanner s(json, "dsv41-bpe-test", /*recover=*/true);
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string k = s.Str();
      s.Expect(':');
      assert(parser.Read(k, s));
      s.Separator('}');
    }
    s.Expect('}');
    Phases dsv;
    parser.Apply(dsv, Options{.temperature = 0.6}, 129280, 32, /*allow_multi_tool=*/true);
    PhaseState dst = dsv.InitialState();
    assert(dst.phase == Phase::Thinking);
    dst = dsv.Step(dst, 128799);
    assert(dst.phase == Phase::Output && dst.match_len == 0);
    // `<｜DSML｜ invoke>\n` must NOT enter ToolCall.
    for (int t : {30, 128825, 10700, 1018}) {
      dst = dsv.Step(dst, t);
      assert(dst.phase == Phase::Output);
    }
    assert(dst.match_len == 0);
    // Both `>` (32) and BPE-merged `>\n` (1018) enter and exit ToolCall cleanly.
    for (int tail : {1018, 32}) {
      for (int t : {30, 128825}) {
        dst = dsv.Step(dst, t);
        assert(dst.phase == Phase::Output);
      }
      dst = dsv.Step(dst, 10699);
      assert(dst.phase == Phase::ToolCall && dst.match_len == 0);
      assert(dsv.Active(Options{.temperature = 0.6}, dst.phase).temperature == 0.15);
      dst = dsv.Step(dst, tail);
      assert(dst.phase == Phase::ToolCall && dst.match_len == 0);
      // `</｜DSML｜ invoke>\n` inside ToolCall must NOT exit ToolCall.
      for (int t : {1718, 128825, 10700, tail}) {
        dst = dsv.Step(dst, t);
        assert(dst.phase == Phase::ToolCall);
      }
      for (int t : {1718, 128825}) {
        dst = dsv.Step(dst, t);
        assert(dst.phase == Phase::ToolCall);
      }
      dst = dsv.Step(dst, 10699);
      assert(dst.phase == Phase::Output && dst.match_len == 0);
      assert(dsv.Active(Options{.temperature = 0.6}, dst.phase).temperature == 0.5);
      dst = dsv.Step(dst, tail);
      assert(dst.phase == Phase::Output && dst.match_len == 0);
    }
  }

  // Invalid multi-token inputs must be rejected even when allow_multi_tool = true.
  for (const std::string bad : {
           R"({"tool_sampling":{},"tool_start_ids":[],"tool_end_ids":[1,2]})",
           R"({"tool_sampling":{},"tool_start_ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17],"tool_end_ids":[1,2]})",
           R"({"tool_sampling":{},"tool_start_ids":[1,2],"tool_end_ids":[1,2]})",
           R"({"tool_sampling":{},"tool_start_ids":[1,64],"tool_end_ids":[2,3]})",
           R"({"tool_sampling":{},"tool_start_ids":[-1,2],"tool_end_ids":[2,3]})",
           R"({"tool_sampling":{},"tool_start_id":1,"tool_start_ids":[1,2],"tool_end_ids":[3,4]})",
           R"({"tool_sampling":{},"tool_start_ids":[1,2],"tool_end_id":3,"tool_end_ids":[3,4]})",
       }) {
    bool threw = false;
    try {
      (void)parse_multi(bad);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }
}
}  // namespace

int main() {
  TestProtocol();
  TestRollback();
  TestBatch();
  TestDraftBoundary();
  TestBoundedPrefill();
  TestRoutedPrefillBatch();
  TestRoutedTailReserve();
  TestMultiTokenToolPhases();
}
