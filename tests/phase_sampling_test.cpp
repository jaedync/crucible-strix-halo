// Phase-dependent thinking vs output sampling (issue #17): protocol parsing, ActiveSampling,
// boundary transition in one speculative span, penalty continuity, constrained interaction,
// spec=0 == spec=7 == packed16 keyed-sampling invariance, and zero overhead when unset.
#include "batch_mock_engine.h"
#include "../engine/serve/batched_serve_protocol.h"
#include "../engine/runtime/constraint_vocab.h"
#include <cassert>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace crucible;

namespace {
constexpr int kVocabMock = 16;
constexpr int kThinkEnd = 14;
constexpr int kStop = 15;

const std::vector<std::string> kTokens{"{", "\"", "k", "\":", "1", "2", ",", "}", " ", "a", "b", "[", "]", "x",
                                       "</think>", "<|end|>"};
const char* kSchema = R"({"type":"object","properties":{"k":{"type":"integer"}},"required":["k"],"additionalProperties":false})";

void Rejected(const std::string& line, const char* needle) {
  try {
    ParseServeRequest(line, 64);
    assert(false && "expected ParseServeRequest to throw");
  } catch (const std::runtime_error& error) {
    assert(std::string(error.what()).find(needle) != std::string::npos);
  }
}

void TestProtocolParsing() {
  // Omitted fields keep defaults and unset output_sampling.
  const auto plain = ParseServeRequest(R"({"ids":[1,2],"max_tokens":4,"spec":0})", 64);
  assert(!plain.output_sampling.has_value());
  assert(plain.think_end_id == -1);
  assert(!plain.in_thinking);

  // Key order invariance: output_sampling appearing before seed/top_k/top_p still inherits them.
  const auto reordered = ParseServeRequest(
      R"({"output_sampling":{"temperature":0.7,"presence_penalty":1.5},"ids":[1,2],"max_tokens":4,"spec":0,)"
      R"("temperature":1.0,"top_k":20,"top_p":0.95,"min_p":0.05,"seed":42,"think_end_id":248069,"in_thinking":1})",
      64);
  assert(reordered.output_sampling.has_value());
  assert(reordered.think_end_id == 248069);
  assert(reordered.in_thinking);
  assert(reordered.output_sampling->temperature == 0.7);
  assert(reordered.output_sampling->top_k == 20);
  assert(reordered.output_sampling->top_p == 0.95);
  assert(reordered.output_sampling->min_p == 0.05);
  assert(reordered.output_sampling->seed == 42);
  assert(reordered.output_sampling->presence_penalty == 1.5);
  assert(reordered.output_sampling->frequency_penalty == 0.0);
  assert(reordered.output_sampling->repetition_penalty == 1.0);

  // Explicit overrides inside output_sampling win over base fields.
  const auto full = ParseServeRequest(
      R"({"ids":[1,2],"max_tokens":4,"spec":0,"temperature":1.0,"top_k":40,"top_p":0.95,"seed":99,)"
      R"("output_sampling":{"temperature":0.0,"top_k":10,"top_p":0.8,"min_p":0.1,)"
      R"("presence_penalty":1.5,"frequency_penalty":0.25,"repetition_penalty":1.1},)"
      R"("think_end_id":248069,"in_thinking":0})",
      64);
  assert(full.output_sampling.has_value());
  assert(!full.in_thinking);
  assert(full.output_sampling->temperature == 0.0);
  assert(full.output_sampling->top_k == 10);
  assert(full.output_sampling->top_p == 0.8);
  assert(full.output_sampling->min_p == 0.1);
  assert(full.output_sampling->presence_penalty == 1.5);
  assert(full.output_sampling->frequency_penalty == 0.25);
  assert(full.output_sampling->repetition_penalty == 1.1);
  assert(full.output_sampling->seed == 99);

  // Explicit neutral penalties in output_sampling must override non-neutral thinking-phase penalties (review P-H1).
  const auto reset_pen = ParseServeRequest(
      R"({"ids":[1,2],"max_tokens":4,"spec":0,"temperature":1.0,"presence_penalty":1.5,"frequency_penalty":0.5,)"
      R"("repetition_penalty":1.2,"output_sampling":{"temperature":0.7,"top_k":0,"top_p":1.0,"min_p":0.0,)"
      R"("presence_penalty":0.0,"frequency_penalty":0.0,"repetition_penalty":1.0},"think_end_id":248069,"in_thinking":1})",
      64);
  assert(reset_pen.sampling.presence_penalty == 1.5 && reset_pen.sampling.frequency_penalty == 0.5 &&
         reset_pen.sampling.repetition_penalty == 1.2);
  assert(reset_pen.output_sampling.has_value());
  assert(reset_pen.output_sampling->presence_penalty == 0.0);
  assert(reset_pen.output_sampling->frequency_penalty == 0.0);
  assert(reset_pen.output_sampling->repetition_penalty == 1.0);
  assert(!reset_pen.output_sampling->Penalized());

  // Batch command wrapper accepts open with output_sampling.
  const auto cmd = ParseBatchCommand(
      R"({"op":"open","request_id":7,"request":{"ids":[1,2],"max_tokens":4,"spec":7,"temperature":1.0,)"
      R"("output_sampling":{"temperature":0.0},"think_end_id":248069,"in_thinking":1}})",
      64);
  assert(cmd.op == "open" && cmd.request && cmd.request->output_sampling.has_value());
  assert(cmd.request->output_sampling->temperature == 0.0 && cmd.request->think_end_id == 248069 &&
         cmd.request->in_thinking);

  // Validation rejections.
  Rejected(R"({"ids":[1],"output_sampling":{"temperature":-0.1},"think_end_id":14,"in_thinking":1})", "temperature");
  Rejected(R"({"ids":[1],"output_sampling":{"top_k":248321},"think_end_id":14,"in_thinking":1})", "top_k");
  Rejected(R"({"ids":[1],"output_sampling":{"top_p":1.5},"think_end_id":14,"in_thinking":1})", "top_p");
  Rejected(R"({"ids":[1],"output_sampling":{"min_p":-0.2},"think_end_id":14,"in_thinking":1})", "min_p");
  Rejected(R"({"ids":[1],"output_sampling":{"presence_penalty":3.0},"think_end_id":14,"in_thinking":1})",
           "presence_penalty");
  Rejected(R"({"ids":[1],"output_sampling":{"repetition_penalty":0.0},"think_end_id":14,"in_thinking":1})",
           "repetition_penalty");
  Rejected(R"({"ids":[1],"output_sampling":{"seed":5},"think_end_id":14,"in_thinking":1})", "unknown");
  Rejected(R"({"ids":[1],"output_sampling":{"temperature":0.5,"temperature":0.6}})", "duplicate");
  Rejected(R"({"ids":[1],"output_sampling":{"temperature":0.5},"in_thinking":1})", "think_end_id");
  Rejected(R"({"ids":[1],"output_sampling":{"temperature":0.5},"think_end_id":-1})", "think_end_id");
  Rejected(R"({"ids":[1],"output_sampling":{"temperature":0.5},"think_end_id":248320})", "think_end_id");
  Rejected(R"({"ids":[1],"output_sampling":{"temperature":0.5},"think_end_id":14,"in_thinking":2})", "in_thinking");
  Rejected(R"({"ids":[1],"max_tokens":1,"top_logprobs":2,"output_sampling":{"temperature":0.5}})", "top_logprobs");
}

void TestActiveSamplingHelper() {
  sampling::Options think;
  think.temperature = 1.0;
  think.top_p = 0.95;
  sampling::Options out;
  out.temperature = 0.0;
  out.presence_penalty = 1.5;
  sampling::Phases phases;
  assert(&phases.Active(think, sampling::Phase::Thinking) == &think);
  assert(&phases.Active(think, sampling::Phase::Output) == &think);
  phases.output_sampling = out;
  assert(&phases.Active(think, sampling::Phase::Thinking) == &think);
  assert(&phases.Active(think, sampling::Phase::Output) == &*phases.output_sampling);
}

// Fake speculative decoder mirroring BatchSpecDecoder's exact phase-dependent sampling calls:
// MatchAcceptPhased (unconstrained) and AcceptRows (constrained), plus Emit updating in_thinking and penalties.
struct PhasedSpec {
  struct SlotState {
    ServeRequest req;
    std::shared_ptr<Constraint> grammar;
    sampling::PenaltyHistory penalties;
    sampling::Phase phase{};
  };
  std::map<uint64_t, SlotState> states;
  std::map<uint64_t, std::pair<std::vector<int>, uint64_t>> pending;
  int draft_depth = 7;

  BatchSpecHooks Hooks(MockEngine& engine) {
    BatchSpecHooks hooks;
    hooks.check = [](const ServeRequest&) { return std::string(); };
    hooks.open = [this](uint64_t id, int, const ServeRequest& r, size_t) {
      SlotState s;
      s.req = r;
      s.grammar = r.grammar;
      s.phase = r.Initial();
      s.penalties = sampling::RequestPenalties(r.ids, r.sampling, r, kVocabMock);
      states[id] = std::move(s);
    };
    hooks.chunk = [](uint64_t, size_t, int, bool) {};
    hooks.first = [this](uint64_t id, int token) { Emit(states.at(id), std::span<const int>(&token, 1)); };
    hooks.step = [this, &engine](uint64_t id, int last, size_t remaining, uint64_t position) {
      const auto span = Propose(id, last, remaining, position, draft_depth);
      const auto greedy = engine.Forward(span.tokens.data(), int(span.tokens.size()), 0, 1);
      return Accept(engine, id, 0, greedy);
    };
    hooks.propose = [this](uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
      return Propose(id, last, remaining, position, std::min(cap, draft_depth));
    };
    hooks.accept = [this, &engine](uint64_t id, int first, std::span<const int> greedy) {
      return Accept(engine, id, first, greedy);
    };
    hooks.close = [this](uint64_t id) { states.erase(id); pending.erase(id); };
    hooks.settle = [] {};
    return hooks;
  }

  static void Emit(SlotState& s, std::span<const int> tokens) {
    for (const int token : tokens) {
      if (s.penalties.Active()) s.penalties.Add(token);
      s.phase = s.req.Next(s.phase, token);
    }
  }

  VerifySpan Propose(uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
    SlotState& s = states.at(id);
    std::vector<int> drafts;
    for (int k = 0; k < std::min<int>(cap, int(remaining) - 1); ++k)
      drafts.push_back(((drafts.empty() ? last : drafts.back()) + 1) % kVocabMock);
    if (s.grammar) CutDrafts(*s.grammar, drafts);
    std::vector<int> rows{last};
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    pending[id] = {rows, position};
    return VerifySpan{-1, rows, 0, 1};
  }

  std::vector<int> Accept(MockEngine& engine, uint64_t id, int first, std::span<const int> greedy) {
    SlotState& s = states.at(id);
    const auto& [rows, position] = pending.at(id);
    const auto& start_sampling = s.req.Active(s.req.sampling, s.phase);
    const bool pre_copy = !start_sampling.GreedyProposal();
    std::vector<float> logits;
    if (pre_copy) {
      for (size_t row = 0; row < rows.size(); ++row) {
        const auto one = engine.CopyLogits(1, first + int(row));
        logits.insert(logits.end(), one.begin(), one.end());
      }
    }
    const auto copy_row = [&](int row) { return engine.CopyLogits(1, first + row); };
    std::vector<int> verified;
    if (s.grammar) {
      verified = AcceptRows(s.grammar.get(), rows, greedy, s.req.sampling, position, logits, kVocabMock,
                            copy_row, &s.penalties, s.req, s.phase);
    } else {
      verified = sampling::MatchAcceptPhased(
          std::span<const int>(rows).subspan(1), greedy, s.req.sampling, s.req, s.phase, position, logits,
          kVocabMock, copy_row, &s.penalties, !pre_copy);
    }
    Emit(s, verified);
    return verified;
  }
};

std::vector<int> ExtractTokens(const std::vector<BatchEvent>& events, uint64_t id) {
  std::vector<int> out;
  for (const auto& e : events) if (e.request_id == id && e.token) out.push_back(*e.token);
  return out;
}

std::vector<int> RunMode(const ServeRequest& base, int spec_mode, int pass_rows, int* copy_count = nullptr,
                         ConstraintFactory factory = {}) {
  MockEngine engine;
  engine.prefill_rows = 4;
  BatchSession<MockEngine> session(engine, 4);
  if (factory) session.SetConstraintFactory(std::move(factory));
  if (pass_rows > kMaxRows) session.SetPassRows(pass_rows);
  PhasedSpec spec;
  spec.draft_depth = spec_mode > 0 ? spec_mode : 0;
  session.SetSpecHooks(spec.Hooks(engine));

  ServeRequest r = base;
  r.spec = spec_mode;
  std::vector<int> tokens;
  auto events = session.Open(1, r);
  auto append = [&](const std::vector<BatchEvent>& evs) {
    bool done = false;
    for (const auto& e : evs) {
      if (e.request_id == 1 && e.token) tokens.push_back(*e.token);
      if (e.request_id == 1 && e.done) done = true;
    }
    return done;
  };
  bool done = append(events);
  while (!done) {
    if (spec_mode == 0) done = append(session.Step({1}));
    else if (pass_rows > kMaxRows) done = append(session.VerifyStep({1}));
    else done = append(session.SpecStep(1));
  }
  if (copy_count) *copy_count = engine.copied_logits;
  return tokens;
}

void TestBoundaryTransitionInOneSpan() {
  // Start at token 12: greedy chain is [13, 14 (</think>), 15, 0, 1, 2, ...].
  // Thinking: greedy (T=0.0). Output: high temperature (T=2.0, seed=12345).
  // In a single 4-row verify span [12, 13, 14, 15], rows 0 and 1 (yielding 13 and 14) use greedy with ZERO
  // CopyLogits calls, row 1 emits </think>=14, and row 2 lazily copies logits and draws with output_sampling!
  MockEngine engine;
  const std::vector<int> input{12, 13, 14, 15};
  const auto greedy = engine.Forward(input.data(), int(input.size()), 0, 1);  // greedy = {13, 14, 15, 0}

  sampling::Options think;
  think.temperature = 0.0;
  think.seed = 12345;
  sampling::Options output;
  output.temperature = 2.0;
  output.seed = 12345;
  const std::optional<sampling::Options> out_opt = output;
  sampling::PenaltyHistory empty_penalties;

  int lazy_copies = 0;
  const auto verified = sampling::MatchAcceptPhased(
      std::span<const int>(input).subspan(1), greedy, think, sampling::Phases{.output_sampling=out_opt, .think_end_id=kThinkEnd}, sampling::Phase::Thinking,
      /*next=*/10, /*logits=*/{}, kVocabMock,
      [&](int row) {
        assert(row >= 2 && "rows before </think> must not copy logits");
        ++lazy_copies;
        return engine.CopyLogits(1, row);
      },
      &empty_penalties);

  // Row 0 -> 13 (matches draft 13), Row 1 -> 14 (</think>, matches draft 14), Row 2 -> sampled with output_sampling.
  assert(verified.size() >= 3);
  assert(verified[0] == 13 && verified[1] == 14);
  assert(lazy_copies >= 1);
  // Compare row 2 draw directly against sampling::Draw with output options at position 12.
  const auto row2_logits = engine.CopyLogits(1, 2);
  const int expected_row2 = sampling::Draw(row2_logits, output, empty_penalties, 12);
  assert(verified[2] == expected_row2);
}

void TestSpecInvarianceAcrossModes() {
  struct Case {
    const char* name;
    std::vector<int> ids;
    sampling::Options think;
    sampling::Options output;
    bool expect_diff_from_single_phase;
  };
  std::vector<Case> cases;
  {
    // 1. Sampled thinking (T=1.0) -> Greedy output (T=0.0).
    sampling::Options t, o;
    t.temperature = 1.0; t.top_p = 0.95; t.seed = 777;
    o.temperature = 0.0; o.seed = 777;
    cases.push_back({"sampled_to_greedy", {13}, t, o, true});
  }
  {
    // 2. Greedy thinking (T=0.0) -> Sampled output (T=1.5).
    sampling::Options t, o;
    t.temperature = 0.0; t.seed = 9001;
    o.temperature = 1.5; o.top_p = 0.95; o.seed = 9001;
    cases.push_back({"greedy_to_sampled", {11}, t, o, true});
  }
  {
    // 3. Neutral thinking (presence_penalty=0) -> Penalized output (presence_penalty=2.0).
    // Token 0 is prior output (penalty_prompt=1): after 13 -> 14 (</think>) -> 15, greedy peak 0 is penalized (-2.0)
    // so unemitted neighbor 1 (-1.0) wins instead of 0.
    sampling::Options t, o;
    t.temperature = 0.0; t.presence_penalty = 0.0; t.penalty_prompt = 1; t.seed = 42;
    o.temperature = 0.0; o.presence_penalty = 2.0; o.penalty_prompt = 1; o.seed = 42;
    cases.push_back({"penalty_continuity", {11, 0, 13}, t, o, true});
  }
  {
    // 4. Qwen4-like vendor thinking -> vendor non-thinking (T=1.0, top_p=0.95, pp=0 -> T=0.7, top_p=0.8, pp=1.5).
    sampling::Options t, o;
    t.temperature = 1.0; t.top_p = 0.95; t.top_k = 12; t.presence_penalty = 0.0; t.seed = 314159;
    o.temperature = 0.7; o.top_p = 0.8; o.top_k = 12; o.presence_penalty = 1.5; o.seed = 314159;
    cases.push_back({"vendor_thinking_to_non_thinking", {13}, t, o, true});
  }
  {
    // 5. First token emitted by prefill IS </think> (start_token=13 -> first greedy token is 14).
    sampling::Options t, o;
    t.temperature = 0.0; t.seed = 555;
    o.temperature = 1.8; o.seed = 555;
    cases.push_back({"first_token_is_think_end", {13}, t, o, true});
  }

  for (const auto& c : cases) {
    ServeRequest req = Request(c.ids.back(), 20, c.think.temperature, c.think.seed);
    req.ids = c.ids;
    req.sampling = c.think;
    req.output_sampling = c.output;
    req.think_end_id = kThinkEnd;
    req.in_thinking = true;

    const auto spec0 = RunMode(req, 0, kMaxRows);
    const auto spec7 = RunMode(req, 7, kMaxRows);
    const auto packed16 = RunMode(req, 7, kPackedRows);
    assert(spec0 == spec7);
    assert(spec0 == packed16);

    // Also verify packed multi-request VerifyStep with two concurrent requests gives identical tokens.
    {
      MockEngine engine;
      engine.prefill_rows = 4;
      BatchSession<MockEngine> session(engine, 4);
      session.SetPassRows(kPackedRows);
      PhasedSpec spec;
      spec.draft_depth = 7;
      session.SetSpecHooks(spec.Hooks(engine));
      ServeRequest r1 = req; r1.spec = 7;
      ServeRequest r2 = req; r2.spec = 7; r2.sampling.seed += 1; r2.output_sampling->seed += 1;
      std::map<uint64_t, std::vector<int>> got;
      std::set<uint64_t> live{1, 2};
      for (const uint64_t id : {uint64_t(1), uint64_t(2)}) {
        const auto evs = session.Open(id, id == 1 ? r1 : r2);
        for (const auto& e : evs) {
          if (e.token) got[e.request_id].push_back(*e.token);
          if (e.done) live.erase(e.request_id);
        }
      }
      while (!live.empty()) {
        std::vector<uint64_t> ids(live.begin(), live.end());
        const auto evs = session.VerifyStep(ids);
        for (const auto& e : evs) {
          if (e.token) got[e.request_id].push_back(*e.token);
          if (e.done) live.erase(e.request_id);
        }
      }
      assert(got[1] == spec0);
    }

    if (c.expect_diff_from_single_phase) {
      // Confirm the trajectory actually crossed </think> and that phase switch changed post-</think> output.
      if (std::find(spec0.begin(), spec0.end(), kThinkEnd) == spec0.end()) {
        std::fprintf(stderr, "case %s did not emit </think>\n", c.name);
        assert(false);
      }
      ServeRequest single = req;
      single.output_sampling.reset();
      single.in_thinking = false;
      single.think_end_id = -1;
      const auto single_out = RunMode(single, 0, kMaxRows);
      if (spec0 == single_out) {
        std::fprintf(stderr, "case %s had spec0 == single_out (len=%zu)\n", c.name, spec0.size());
        assert(false);
      }
    }
  }
}

void TestPenaltyContinuityExactness() {
  // 1. Direct phase-boundary penalty check in a single speculative span:
  // Prompt [11, 0, 13] with penalty_prompt=1 -> token 0 is prior output (count=1), token 1 is unemitted (count=0).
  // Thinking: presence_penalty=0.0, greedy. Output: presence_penalty=2.0, greedy.
  // Emits: 14 (</think>), 15, then greedy peak 0 gets 0.0 - 2.0 = -2.0 so unemitted neighbor 1 (-1.0) wins!
  // Meanwhile during thinking (row before </think>), presence_penalty=0.0 does NOT penalize prior output token 0.
  ServeRequest req = Request(13, 10, 0.0, 1);
  req.ids = {11, 0, 13};
  req.sampling.presence_penalty = 0.0;
  req.sampling.penalty_prompt = 1;
  sampling::Options out = req.sampling;
  out.presence_penalty = 2.0;
  req.output_sampling = out;
  req.think_end_id = kThinkEnd;
  req.in_thinking = true;

  const auto spec0 = RunMode(req, 0, kMaxRows);
  const auto spec7 = RunMode(req, 7, kMaxRows);
  const auto packed16 = RunMode(req, 7, kPackedRows);
  assert(spec0 == spec7 && spec0 == packed16);
  assert(spec0[0] == 14 && spec0[1] == 15 && spec0[2] == 1);

  // Also verify thinking phase does NOT apply output presence_penalty before </think>:
  // Start at 15 with prior output token 0 -> greedy next is 0, which stays 0 because in_thinking is true!
  ServeRequest pre_think = req;
  pre_think.ids = {11, 0, 15};
  pre_think.max_tokens = 2;
  const auto pre_out = RunMode(pre_think, 0, kMaxRows);
  assert(pre_out[0] == 0);
}

void TestConstrainedWithPhaseSampling() {
  auto vocab = MakeConstraintVocab(kTokens, kStop);
  ConstraintFactory factory = [vocab](const ConstraintSpec& spec) {
    return MakeConstraint(*vocab, spec, kThinkEnd);
  };
  ServeRequest req = Request(12, 16, 0.0, 2026);
  req.stop_ids = {kStop};
  req.constraint = ConstraintSpec{"json_schema", kSchema, /*reasoning=*/true};
  // Greedy neutral thinking -> sampled penalized output inside JSON schema!
  sampling::Options out;
  out.temperature = 0.8;
  out.top_p = 0.9;
  out.presence_penalty = 1.5;
  out.seed = 2026;
  req.output_sampling = out;
  req.think_end_id = kThinkEnd;
  req.in_thinking = true;

  auto guarded = req;
  guarded.thinking_sampling = DryPatch{}.Apply(req.sampling);
  guarded.max_tokens = 2;
  int copies = -1;
  for (int spec : {0, 7}) {
    const auto tokens = RunMode(guarded, spec, kMaxRows, &copies, factory);
    assert((tokens == std::vector<int>{13, kThinkEnd}) && copies == 0);
  }
  const auto spec0 = RunMode(req, 0, kMaxRows, nullptr, factory);
  const auto spec7 = RunMode(req, 7, kMaxRows, nullptr, factory);
  const auto packed16 = RunMode(req, 7, kPackedRows, nullptr, factory);
  assert(spec0 == spec7);
  assert(spec0 == packed16);
  // Every emitted token must be legal for a fresh grammar state.
  auto check = MakeConstraint(*vocab, *req.constraint, kThinkEnd);
  for (const int t : spec0) assert(check->Accept(t));
}

void TestDefaultUnsetZeroCopyOverhead() {
  // Without output_sampling, greedy generation performs ZERO CopyLogits transfers across spec=0 and spec=7.
  ServeRequest req = Request(10, 12, 0.0, 0);
  int copies_spec0 = -1, copies_spec7 = -1;
  const auto out0 = RunMode(req, 0, kMaxRows, &copies_spec0);
  const auto out7 = RunMode(req, 7, kMaxRows, &copies_spec7);
  assert(out0 == out7);
  assert(copies_spec0 == 0);
  assert(copies_spec7 == 0);
}

void TestGreedyThinkingDry() {
  auto req = Request(1, 10);
  req.in_thinking = true;
  req.think_end_id = kThinkEnd;
  const auto plain = RunMode(req, 0, kMaxRows);
  req.thinking_sampling = DryPatch{}.Apply(req.sampling);
  int copies = -1;
  assert(RunMode(req, 0, kMaxRows, &copies) == plain);
  assert(copies == 0);
  for (int width : {kMaxRows, kPackedRows}) {
    assert(RunMode(req, 7, width, &copies) == plain);
    assert(copies == 0);
  }
  assert(PhaseHeadScreenHint(req.sampling, req, req.Initial()) == HeadScreenHint::kGreedy);
  assert(PhaseAllowsDraftLead(req.sampling, req, req.Initial(), req.Initial()));

  // Draft 8 completes the third prior match. Screened ID 3 misses the full winner, 1.
  // Recompute from the full row: DRY lowers 1 below 2. Row 2 follows a rejection.
  auto history = sampling::RequestPenalties(req.ids, req.sampling, req, kVocabMock);
  for (int i = 0; i < 55; ++i) history.Add(1 + i % 8);
  const auto& dry = *req.thinking_sampling;
  assert(history.DryMaxPenalty(dry) == 0);
  const std::vector<int> drafts{8, 1}, screened{8, 3, 4};
  std::vector<float> full(kVocabMock, -10);
  full[1] = 1;
  full[2] = .5f;
  int rescue;
  {
    sampling::ProvisionalTokens prefix(history);
    prefix.Add(8);
    rescue = sampling::Draw(full, dry, history, 57);
    assert(rescue == 2);
  }
  copies = 0;
  const auto verified = sampling::MatchAcceptPhased(drafts, screened, req.sampling, req, req.Initial(), 56,
      {}, kVocabMock, [&](int row) { assert(row == 1); ++copies; return full; }, &history, true);
  assert((verified == std::vector<int>{8, rescue}));
  assert(copies == 1 && history.Count(8) == 6 && history.DryMaxPenalty(dry) == 0);

  // A committed close switches the next row to the output sampler, even on a screened pass.
  req.output_sampling = sampling::Options{.temperature = 1, .top_k = 1};
  assert(PhaseHeadScreenHint(req.sampling, req, req.Initial()) == HeadScreenHint::kTopK);
  const int closed[] = {kThinkEnd, 3};
  const auto after = sampling::MatchAcceptPhased(std::span(closed).first(1), closed, req.sampling, req,
      req.Initial(), 56, {}, kVocabMock, [&](int row) { assert(row == 1); return full; }, &history, true);
  assert((after == std::vector<int>{kThinkEnd, 1}));
}

void TestGuardedZeroId() {
  const auto dry = DryPatch{}.Apply({});
  sampling::PenaltyHistory history({}, 0, 2);
  const int greedy[] = {0};
  const auto run = [&](std::vector<float> logits) {
    return sampling::MatchAcceptPhased({}, greedy, dry, {}, sampling::Phase::Thinking, 0, {}, 2,
        [&](int row) { assert(row == 0); return logits; }, &history, true);
  };
  // The screened head can select ID zero even when another block holds a higher logit.
  assert(run({1, 2}) == std::vector<int>{0});
  assert(run({-INFINITY, 2}) == std::vector<int>{1});
  try {
    run({-INFINITY, -INFINITY});
    assert(false && "the native argmax uses zero for an all-masked row");
  } catch (const std::invalid_argument& error) {
    assert(std::string(error.what()) == "model logits have no finite value");
  }
}

void TestToolSamplingInSpans() {
  auto req = Request(11, 36);
  req.think_end_id = 14;
  req.in_thinking = true;
  req.tool_start_id = 15;
  req.tool_end_id = 3;
  req.tool_sampling = sampling::Options{.temperature = 1, .top_k = 3, .presence_penalty = 1.5};
  for (int seed = 1; seed <= 16; ++seed) {
    req.tool_sampling->seed = seed;
    const auto tokens = RunMode(req, 0, kMaxRows);
    assert(tokens == RunMode(req, 7, kMaxRows));
    assert(tokens == RunMode(req, 7, 16));
  }
}

void TestThinkingDryPhaseOnly() {
  // Parse thinking_dry via PhaseParser: active ONLY in Phase::Thinking, NEVER in Output or ToolCall.
  const auto req = ParseServeRequest(
      R"({"ids":[1,2],"max_tokens":4,"spec":0,"temperature":0.8,"top_k":20,"seed":77,)"
      R"("thinking_dry":{"multiplier":0.8,"base":1.75,"allowed_length":4,"range":256,"penalty_cap":12.0},)"
      R"("output_sampling":{"temperature":0.7},"tool_sampling":{"temperature":0.0},)"
      R"("think_end_id":14,"tool_start_id":15,"tool_end_id":3,"in_thinking":1})",
      64);
  assert(req.thinking_sampling.has_value());
  assert(req.thinking_sampling->DryActive());
  assert(req.thinking_sampling->dry_multiplier == 0.8);
  assert(req.thinking_sampling->dry_base == 1.75);
  assert(req.thinking_sampling->dry_allowed_length == 4);
  assert(req.thinking_sampling->dry_range == 256);
  assert(req.thinking_sampling->dry_penalty_cap == 12.0);
  assert(req.thinking_sampling->temperature == 0.8 && req.thinking_sampling->top_k == 20 &&
         req.thinking_sampling->seed == 77);
  // Output and ToolCall phases MUST have dry_multiplier == 0.
  assert(!req.sampling.DryActive());
  assert(req.output_sampling.has_value() && !req.output_sampling->DryActive());
  assert(req.tool_sampling.has_value() && !req.tool_sampling->DryActive());
  assert(req.Active(req.sampling, sampling::Phase::Thinking).DryActive());
  assert(!req.Active(req.sampling, sampling::Phase::Output).DryActive());
  assert(!req.Active(req.sampling, sampling::Phase::ToolCall).DryActive());

  // Reachable drops thinking_sampling immediately once phase leaves Thinking.
  bool saw_dry_in_think = false, saw_dry_in_output = false, saw_dry_in_tool = false;
  req.Reachable(req.sampling, sampling::Phase::Thinking, [&](const sampling::Options& o) { saw_dry_in_think |= o.DryActive(); });
  req.Reachable(req.sampling, sampling::Phase::Output, [&](const sampling::Options& o) { saw_dry_in_output |= o.DryActive(); });
  req.Reachable(req.sampling, sampling::Phase::ToolCall, [&](const sampling::Options& o) { saw_dry_in_tool |= o.DryActive(); });
  assert(saw_dry_in_think && !saw_dry_in_output && !saw_dry_in_tool);

  // Validation rejections for thinking_dry.
  Rejected(R"({"ids":[1],"thinking_dry":{"multiplier":-1},"think_end_id":14,"in_thinking":1})", "dry_multiplier");
  Rejected(R"({"ids":[1],"thinking_dry":{"base":0.5},"think_end_id":14,"in_thinking":1})", "dry_base");
  Rejected(R"({"ids":[1],"thinking_dry":{"allowed_length":0},"think_end_id":14,"in_thinking":1})", "dry_allowed_length");
  Rejected(R"({"ids":[1],"thinking_dry":{"range":99999},"think_end_id":14,"in_thinking":1})", "dry_range");
  Rejected(R"({"ids":[1],"thinking_dry":{"penalty_cap":99},"think_end_id":14,"in_thinking":1})", "dry_penalty_cap");
  Rejected(R"({"ids":[1],"thinking_dry":{"unknown":1},"think_end_id":14,"in_thinking":1})", "unknown thinking_dry");
  Rejected(R"({"ids":[1],"thinking_dry":{"multiplier":0.8,"multiplier":0.9},"think_end_id":14,"in_thinking":1})",
           "duplicate thinking_dry");
  Rejected(R"({"ids":[1],"thinking_dry":{"multiplier":0.8},"in_thinking":1})", "think_end_id");
  Rejected(R"({"ids":[1],"max_tokens":1,"top_logprobs":2,"thinking_dry":{"multiplier":0.8},"think_end_id":14,"in_thinking":1})",
           "top_logprobs");

  // End-to-end spec=0 == spec=7 == packed16 parity with thinking_dry transitioning across </think>.
  auto sreq = Request(7, 40);
  sreq.think_end_id = kThinkEnd;
  sreq.in_thinking = true;
  sreq.sampling.temperature = 0.8;
  sreq.sampling.top_k = 6;
  sampling::Options td = sreq.sampling;
  td.dry_multiplier = 1.0;
  td.dry_base = 1.75;
  td.dry_allowed_length = 2;
  td.dry_range = 64;
  td.dry_penalty_cap = 12.0;
  sreq.thinking_sampling = td;
  for (int seed = 1; seed <= 16; ++seed) {
    sreq.sampling.seed = seed;
    sreq.thinking_sampling->seed = seed;
    const auto out0 = RunMode(sreq, 0, kMaxRows);
    assert(out0 == RunMode(sreq, 7, kMaxRows));
    assert(out0 == RunMode(sreq, 7, 16));
  }
}

// How the reply parser of a family reads its markers (rust/crucible-chat/src). The server sends the two rules.
struct Markers {
  const char* family;
  std::vector<int> start, stop;
  bool start_closes_thinking, end_closes_tool;
  bool Single() const { return start.size() == 1 && stop.size() == 1; }
};
constexpr int kOpenThought = 0, kCloseThought = 1, kMarkerVocab = 10;
const std::vector<Markers> kFamilies{
    {"nemochonk", {2}, {4}, true, true},                 // [TOOL_CALLS] and </s>: nemochonk/output.rs
    {"deepseekv41", {2, 3, 5}, {4, 3, 5}, true, false},  // a DSML calls block: deepseekv41/dsml/prose.rs
    {"overlapping delimiters", {2, 2, 3}, {4, 2}, true, true},
    {"qwen4, flashnext, glm5next, hy4", {2}, {4}, false, false},  // thinking.rs
    {"inkling2", {2}, {kCloseThought}, false, false},             // <|end_message|> closes each body: inkling2.rs
};

std::string IdList(const std::vector<int>& ids) {
  std::string out;
  for (const int id : ids) out += (out.empty() ? "" : ",") + std::to_string(id);
  return "[" + out + "]";
}

// A request as crucible-server sends it. Each phase has its own seed, so a draw shows the phase that made it.
sampling::Phases WirePhases(const Markers& m, const sampling::Options& base, bool tool_sampling) {
  std::string line = R"({"in_thinking":1,"think_end_id":1,"output_sampling":{"temperature":1.5},)"
                     R"("thinking_dry":{"multiplier":2,"allowed_length":2,"range":64,"min_matches":1,"min_distinct":1})";
  if (tool_sampling) line += R"(,"tool_sampling":{"temperature":1,"presence_penalty":0.5})";
  line += m.start.size() == 1 ? R"(,"tool_start_id":)" + std::to_string(m.start[0]) : R"(,"tool_start_ids":)" + IdList(m.start);
  line += m.stop.size() == 1 ? R"(,"tool_end_id":)" + std::to_string(m.stop[0]) : R"(,"tool_end_ids":)" + IdList(m.stop);
  if (m.start_closes_thinking) line += R"(,"tool_start_closes_thinking":1)";
  if (m.end_closes_tool) line += R"(,"think_end_closes_tool":1)";
  line += "}";
  st::Scanner s(line);
  PhaseParser parser;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (!parser.Read(key, s)) throw std::runtime_error("unknown field " + key);
    s.Separator('}');
  }
  sampling::Phases p;
  parser.Apply(p, base, kMarkerVocab, 32, /*allow_multi_tool=*/true);
  p.output_sampling->seed = 2;
  if (p.tool_sampling) p.tool_sampling->seed = 3;
  return p;
}

// The phase after each prefix, from the whole text and with no match cursor. phases[i] is the phase of token i.
std::vector<sampling::Phase> PhasesOf(const Markers& m, bool tool_sampling, const std::vector<int>& tokens) {
  using enum sampling::Phase;
  std::vector<sampling::Phase> phases{Thinking};
  size_t from = 0;  // the first token after the last change of phase
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto ends_with = [&](const std::vector<int>& marker) {
      return i + 1 - from >= marker.size() && std::equal(marker.begin(), marker.end(), tokens.begin() + i + 1 - marker.size());
    };
    auto next = phases.back();
    const bool close = tokens[i] == kCloseThought;
    if (next == Thinking && close) next = Output;
    else if (next == Thinking && m.start_closes_thinking && ends_with(m.start)) next = tool_sampling ? ToolCall : Output;
    else if (next == Output && tool_sampling && ends_with(m.start)) next = ToolCall;
    else if (next == ToolCall && ((close && m.end_closes_tool) || ends_with(m.stop))) next = Output;
    if (next != phases.back()) from = i + 1;
    phases.push_back(next);
  }
  return phases;
}

std::vector<int> MarkerText(const Markers& m, std::mt19937& rng, size_t length) {
  std::vector<int> out{kOpenThought};
  while (out.size() < length) {
    switch (rng() % 8) {
      case 0: out.push_back(kOpenThought); break;
      case 1: out.push_back(kCloseThought); break;
      case 2: case 3: out.insert(out.end(), m.start.begin(), m.start.end()); break;
      case 4: out.insert(out.end(), m.stop.begin(), m.stop.end()); break;
      case 5: out.push_back(m.start[rng() % m.start.size()]); break;
      default: out.push_back(6 + int(rng() % 4));
    }
  }
  out.resize(length);
  return out;
}

// Any order of markers gives the phase of the reply parser, for each family, and a request that resumes there is valid.
void TestMarkerOrders() {
  using enum sampling::Phase;
  std::mt19937 rng(20261226);
  sampling::Options base;
  base.temperature = 1;
  for (const auto& m : kFamilies) {
    int calls_in_thinking = 0, closed_calls = 0, markers_in_thinking = 0;
    for (int round = 0; round < 4000; ++round) {
      const bool tool_sampling = round % 4 != 0;
      const auto p = WirePhases(m, base, tool_sampling);
      const auto tokens = MarkerText(m, rng, 1 + rng() % 48);
      const auto expected = PhasesOf(m, tool_sampling, tokens);
      auto state = p.InitialState();
      for (size_t i = 0; i < tokens.size(); ++i) {
        const auto before = state;
        state = p.Step(state, tokens[i]);
        assert(state.phase == expected[i + 1]);
        assert(p.Step(state, -1) == state);
        assert(!m.Single() || (p.Next(before.phase, tokens[i]) == state.phase && state.match_len == 0));
        // A thought never opens again, and only an open thought has the loop penalty.
        assert(state.phase != Thinking || before.phase == Thinking);
        assert(p.Active(base, state.phase).DryActive() == (state.phase == Thinking));
        assert(state.phase != ToolCall || p.tool_sampling);
        if (tokens[i] == kCloseThought) assert(state.phase == Output || (state.phase == ToolCall && !m.end_closes_tool));
        calls_in_thinking += before.phase == Thinking && state.phase == ToolCall;
        closed_calls += before.phase == ToolCall && tokens[i] == kCloseThought && state.phase == Output;
        markers_in_thinking += state.phase == Thinking && tokens[i] == m.start.back();

        auto resumed = p;
        resumed.in_thinking = state.phase == Thinking;
        resumed.in_tool_call = state.phase == ToolCall;
        resumed.tool_match_len = state.match_len;
        assert(resumed.Error(kMarkerVocab, 32, true).empty());
        assert(resumed.InitialState() == state);
      }
    }
    assert((calls_in_thinking > 100) == m.start_closes_thinking);
    assert((closed_calls > 100) == (m.end_closes_tool || m.stop[0] == kCloseThought));
    assert(markers_in_thinking > 100 || (m.Single() && m.start_closes_thinking));
  }
}

// The channels of nemochonk/output.rs. A group that opens in a thought is a rehearsal if [/THINK] follows, else a call.
void TestNemoChonkReplyChannels() {
  enum class Channel { Answer, Reasoning, Call };
  std::mt19937 rng(392);
  const auto& m = kFamilies[0];
  const auto p = WirePhases(m, {}, true);
  int unclosed_calls = 0, rehearsals = 0;
  for (int round = 0; round < 20000; ++round) {
    auto channel = Channel::Answer;
    bool in_thought = false, first_thought = true;
    auto phase = p.InitialState();
    for (const int token : MarkerText(m, rng, 2 + rng() % 40)) {
      const auto before = channel;
      if (token == m.stop[0]) {
        unclosed_calls += channel == Channel::Call && in_thought;
        break;
      }
      if (channel == Channel::Call) {
        if (token == kCloseThought && in_thought) channel = Channel::Answer;
        else if (token == kCloseThought || token == kOpenThought) break;  // invalid_control: the group fails
      } else if (token == kOpenThought) channel = Channel::Reasoning;
      else if (token == kCloseThought) channel = Channel::Answer;
      else if (token == m.start[0]) {
        in_thought = channel == Channel::Reasoning;
        channel = Channel::Call;
      }
      rehearsals += before == Channel::Call && channel == Channel::Answer;
      first_thought &= channel == Channel::Reasoning;
      phase = p.Step(phase, token);
      const auto want = channel == Channel::Call ? sampling::Phase::ToolCall
                        : first_thought          ? sampling::Phase::Thinking
                                                 : sampling::Phase::Output;
      assert(phase.phase == want);
    }
  }
  assert(unclosed_calls > 500 && rehearsals > 500);
}

// Drafts that are accepted, cut or refused around each marker give the tokens, the phase and the counts of serial output.
void TestSpeculationAcrossMarkers() {
  std::mt19937 rng(7);
  sampling::Options base;
  base.temperature = 1;
  base.seed = 1;
  for (const auto& m : kFamilies) {
    for (int round = 0; round < 400; ++round) {
      const bool tool_sampling = round % 4 != 0;
      const auto p = WirePhases(m, base, tool_sampling);
      const auto script = MarkerText(m, rng, 64);
      std::vector<std::vector<float>> logits;
      for (const int likely : script) {
        std::vector<float> row(kMarkerVocab);
        for (float& v : row) v = float(rng() % 100) / 50;
        row[size_t(likely)] += 5;
        logits.push_back(std::move(row));
      }
      std::vector<int> serial;
      auto plain = sampling::RequestPenalties(std::vector{kOpenThought}, base, p, kMarkerVocab);
      for (size_t n = 0; n < script.size(); ++n) {
        serial.push_back(sampling::Draw(logits[n], p.Active(base, PhasesOf(m, tool_sampling, serial).back()), plain, n));
        plain.Add(serial.back());
      }

      const auto expected = PhasesOf(m, tool_sampling, serial);
      auto history = sampling::RequestPenalties(std::vector{kOpenThought}, base, p, kMarkerVocab);
      auto state = p.InitialState();
      for (size_t at = 0; at < serial.size();) {
        const size_t rows = std::min<size_t>(serial.size() - at, 1 + rng() % 8);
        std::vector<int> drafts(serial.begin() + at, serial.begin() + at + rows - 1);
        for (int& draft : drafts) if (rng() % 8 == 0) draft = int(rng() % kMarkerVocab);
        std::vector<int> made;
        if (m.Single()) {
          std::vector<float> flat;
          for (size_t row = 0; row < rows; ++row) flat.insert(flat.end(), logits[at + row].begin(), logits[at + row].end());
          made = sampling::MatchAcceptPhased(drafts, std::vector<int>(rows), base, p, state.phase, at, flat, kMarkerVocab,
              [](int) -> std::vector<float> { throw std::logic_error("unexpected copy"); }, &history);
        } else {
          sampling::ProvisionalTokens prefix(history);
          auto ahead = state;
          for (size_t row = 0; row < rows; ++row) {
            made.push_back(sampling::Draw(logits[at + row], p.Active(base, ahead.phase), history, at + row));
            ahead = p.Step(ahead, made.back());
            if (row >= drafts.size() || drafts[row] != made.back()) break;
            prefix.Add(made.back());
          }
        }
        for (const int token : made) {
          assert(token == serial[at++]);
          state = p.Step(state, token);
          history.Add(token);
          assert(state.phase == expected[at]);
        }
      }
      for (int id = 0; id < kMarkerVocab; ++id) assert(history.Count(id) == plain.Count(id));
    }
  }
}

// One pass has one router. No kept draft can end a routed thought, and a draft before the marker stays.
void TestRoutedDraftsStopAtTheThoughtEnd() {
  std::mt19937 rng(14);
  for (const auto& m : kFamilies) {
    auto p = WirePhases(m, {}, true);
    p.think_moe_top_k = 4;
    int cut_at_tool = 0;
    for (int round = 0; round < 4000; ++round) {
      const auto tokens = MarkerText(m, rng, 24);
      auto state = p.InitialState();
      size_t at = 0;
      for (const size_t stop = rng() % 16; at < stop; ++at) state = p.Step(state, tokens[at]);
      std::vector<int> drafts(tokens.begin() + at, tokens.end()), buckets(drafts.size());
      const auto all = drafts;
      p.LimitDrafts(drafts, state.phase, 8, buckets);
      assert(std::equal(drafts.begin(), drafts.end(), all.begin()) && buckets.size() == drafts.size());
      if (state.phase != sampling::Phase::Thinking) {
        assert(drafts.size() == all.size());
        continue;
      }
      auto ahead = state;
      for (const int draft : drafts) {
        ahead = p.Step(ahead, draft);
        assert(ahead.phase == sampling::Phase::Thinking);
      }
      if (drafts.size() == all.size()) continue;
      const int next = all[drafts.size()];
      assert(next == kCloseThought || (m.start_closes_thinking && next == m.start.back()));
      assert(!m.Single() || p.Step(ahead, next).phase != sampling::Phase::Thinking);
      cut_at_tool += next != kCloseThought;
    }
    assert((cut_at_tool > 100) == m.start_closes_thinking);
  }
}

void TestThinkingToolMarkerProtocol() {
  const std::string head = R"({"ids":[1],"thinking_dry":{},)", ids = R"("in_thinking":1,"think_end_id":35,"tool_start_id":9)";
  const auto r = ParseServeRequest(head + ids + R"(,"tool_start_closes_thinking":1})", 64);
  assert(r.tool_start_closes_thinking && !r.think_end_closes_tool && !r.tool_sampling);
  // Without tool_sampling a call has the output settings.
  assert(r.Next(r.Initial(), 9) == sampling::Phase::Output);
  assert(!ParseServeRequest(head + ids + "}", 64).tool_start_closes_thinking);
  Rejected(head + ids + R"(,"tool_start_closes_thinking":2})", "tool_start_closes_thinking must be 0 or 1");
  Rejected(head + ids + R"(,"think_end_closes_tool":-1})", "think_end_closes_tool must be 0 or 1");
  const char* needs = "thinking tool markers require";
  for (const char* flag : {R"("tool_start_closes_thinking":1})", R"("think_end_closes_tool":1})"}) {
    Rejected(R"({"ids":[1],"tool_start_id":9,)" + std::string(flag), needs);
    Rejected(R"({"ids":[1],"think_end_id":35,)" + std::string(flag), needs);
    Rejected(R"({"ids":[1],"think_end_id":35,"tool_start_id":35,)" + std::string(flag), needs);
  }
  // A resume can split a tool start in a thought only if that tool start can end the thought.
  auto p = WirePhases(kFamilies[1], {}, false);
  p.tool_match_len = 2;
  assert(p.Error(kMarkerVocab, 32, true).empty() && p.Step(p.InitialState(), 5).phase == sampling::Phase::Output);
  p.tool_match_len = 3;
  assert(!p.Error(kMarkerVocab, 32, true).empty());
  p.tool_match_len = 2;
  p.tool_start_closes_thinking = false;
  assert(!p.Error(kMarkerVocab, 32, true).empty());
}

void TestReadyField() {
  assert(BatchReadyOutputSamplingField() ==
         R"(,"output_sampling":1,"tool_sampling":1,"thinking_dry":1,"think_moe_top_k_max":32)");
}

}  // namespace

int main() {
  TestProtocolParsing();
  TestActiveSamplingHelper();
  TestThinkingDryPhaseOnly();
  TestBoundaryTransitionInOneSpan();
  TestSpecInvarianceAcrossModes();
  TestPenaltyContinuityExactness();
  TestConstrainedWithPhaseSampling();
  TestDefaultUnsetZeroCopyOverhead();
  TestGreedyThinkingDry();
  TestGuardedZeroId();
  TestToolSamplingInSpans();
  TestMarkerOrders();
  TestNemoChonkReplyChannels();
  TestSpeculationAcrossMarkers();
  TestRoutedDraftsStopAtTheThoughtEnd();
  TestThinkingToolMarkerProtocol();
  TestReadyField();
  std::puts("PASS: phase_sampling_test");
  return 0;
}
