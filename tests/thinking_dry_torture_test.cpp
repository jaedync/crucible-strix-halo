// Hostile inputs for the thinking-only DRY penalty: text that repeats for a good reason must stay untouched, and an
// exact loop must meet the full penalty before the server's loop guard (512 tokens, or 4 periods) closes the thought.
#include "../engine/runtime/sampling_penalty.h"
#include "../engine/serve/phase_protocol.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace crucible;
using namespace crucible::sampling;

namespace {

constexpr int kVocab = 4096;
constexpr int kAllowed = 32, kMatches = 3, kStrong = kAllowed + 4;  // 0.8 * 1.75^4 = 7.5
constexpr int kVariety = 8;

// The options that a thinking request gets: the fields that crucible-server sends (thinking_loop.rs), the engine's
// own default for min_matches.
Options Served(const std::string& extra = "") {
  const std::string text = R"({"thinking_dry":{"multiplier":0.8,"base":1.75,"allowed_length":32,"range":1024,)"
                           R"("penalty_cap":12.0)" + extra + R"(},"think_end_id":14,"in_thinking":1})";
  st::Scanner s(text);
  PhaseParser parser;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (!parser.Read(key, s)) throw std::runtime_error("unknown field " + key);
    s.Separator('}');
  }
  Phases p;
  parser.Apply(p, Options{}, kVocab, 32);
  return *p.thinking_sampling;
}

PenaltyHistory Empty() { return PenaltyHistory(std::vector<int>{0}, 1, kVocab); }

// The largest penalty that any token gets while the stream is written.
float Worst(const std::vector<int>& stream, const Options& o) {
  PenaltyHistory h = Empty();
  float worst = 0;
  for (const int t : stream) {
    worst = std::max(worst, h.DryMaxPenalty(o));
    h.Add(t);
  }
  return std::max(worst, h.DryMaxPenalty(o));
}

struct Words {
  int next = 100;
  std::vector<int> Fresh(int n) {
    std::vector<int> out;
    for (int i = 0; i < n; ++i) out.push_back(next++);
    return out;
  }
};
void Append(std::vector<int>& to, const std::vector<int>& more) { to.insert(to.end(), more.begin(), more.end()); }

void WireDefaults() {
  const Options o = Served();
  assert(o.dry_allowed_length == kAllowed && o.dry_min_matches == kMatches && o.dry_range == 1024);
  assert(Served(R"(,"min_matches":2)").dry_min_matches == 2);
  for (const char* bad : {R"(,"min_matches":0)", R"(,"min_matches":5)"}) {
    bool refused = false;
    try { Served(bad); } catch (const std::runtime_error& e) {
      refused = std::string(e.what()) == "dry_min_matches must be in [1, 4]";
    }
    assert(refused);
  }
  assert(Options{}.dry_min_matches == 1 && Options{}.dry_min_distinct == 1);
  assert(o.dry_min_distinct == kVariety && Served(R"(,"min_distinct":2)").dry_min_distinct == 2);
  assert(!PenaltyHistory{}.GreedySpan(o));
  auto sampled = o;
  sampled.temperature = 1;
  assert(!Empty().GreedySpan(sampled));
  auto base = o;
  base.presence_penalty = -.5;
  assert(!Empty().GreedySpan(base));
}

// A direct caller can skip Options::Error(). A match count outside the table then gives no penalty and no bad read.
void UncheckedMatchCounts() {
  const std::vector<int> once = Words{}.Fresh(40);
  std::vector<int> loop;
  for (int i = 0; i < 8; ++i) Append(loop, once);
  Options o = Served();
  assert(Worst(loop, o) > 0.f);
  for (const int matches : {-1, 0, kDryMaxMatches + 1, 1 << 20}) {
    o.dry_min_matches = matches;
    assert(!o.Error(kVocab).empty() && Worst(loop, o) == 0.f);
  }
}

// Number grids, rules and padding have few different tokens. A wrong count in a grid breaks the answer, so the penalty
// never acts on them. The server's loop guard ends such a run after 2,048 tokens.
void GridsAndPadding() {
  const Options o = Served();
  Words w;
  std::vector<int> grid, literal, numbered, rule;
  for (int row = 0; row < 30; ++row) {
    // "0 0 0 ... 0" and a newline, 30 x 30
    for (int cell = 0; cell < 30; ++cell) Append(grid, {48, cell < 29 ? 32 : 10});
    // [0, 0, 0, ... 0], with 30 cells
    literal.push_back(91);
    for (int cell = 0; cell < 30; ++cell) Append(literal, {48, 44, 32});
    Append(literal, {93, 44, 10});
    // | <row> | 0 | 0 | ... |
    numbered.push_back(124); Append(numbered, w.Fresh(1));
    for (int cell = 0; cell < 20; ++cell) Append(numbered, {124, 48});
    numbered.push_back(10);
  }
  rule.assign(1500, 45);
  for (const auto* text : {&grid, &literal, &numbered, &rule}) assert(Worst(*text, o) == 0.f);
}

// Three verbatim copies of a text of any length stay untouched, so a model can quote its draft, count its words and
// quote it again. The fourth copy is the first that a penalty can reach, after 32 equal tokens.
void QuotedDrafts() {
  const Options o = Served();
  for (const int length : {8, 31, 33, 60, 120, 200, 300}) {
    Words w;
    const auto draft = w.Fresh(length);
    std::vector<int> stream;
    for (int copy = 0; copy < 3; ++copy) {
      Append(stream, draft);
      Append(stream, w.Fresh(12));  // the comment between two copies
    }
    assert(Worst(stream, o) == 0.f);
    Append(stream, draft);
    // A copy of 32 tokens or more has a position with 32 equal tokens behind it. Range 1024 holds the earlier copies.
    const bool reached = length > kAllowed && size_t(3 * (length + 12) + kAllowed) <= 1024;
    assert((Worst(stream, o) > 0.f) == reached);
  }
}

// Structure that repeats with new content between: the equal part is shorter than 32 tokens, so no row count matters.
void StructuredText() {
  const Options o = Served();
  Words w;
  std::vector<int> table, json, tests, count, acrostic;
  for (int row = 0; row < 60; ++row) {
    // | cell | cell | cell | newline
    for (int cell = 0; cell < 3; ++cell) { table.push_back(1); Append(table, w.Fresh(1)); }
    Append(table, {1, 2});
    // {"name": "<v>", "type": "<v>", "required": true},
    Append(json, {3, 4, 5, 6}); Append(json, w.Fresh(1)); Append(json, {7, 4, 8, 6}); Append(json, w.Fresh(1));
    Append(json, {7, 4, 9, 6, 10, 11, 7, 2});
    // def test_<n>(): assert f(<x>) == <y>, with 24 tokens of the same boilerplate
    for (int k = 0; k < 24; ++k) tests.push_back(20 + k);
    Append(tests, w.Fresh(2));
    // "word (n)" for a word count
    Append(count, w.Fresh(1)); count.push_back(12); count.push_back(50 + row % 10); count.push_back(13);
    // "Line n: " and a new line of a poem
    Append(acrostic, {60, 61, 62}); Append(acrostic, w.Fresh(7)); acrostic.push_back(2);
  }
  for (const auto* text : {&table, &json, &tests, &count, &acrostic}) assert(Worst(*text, o) == 0.f);
}

// An exact loop with 8 or more different tokens and period p gets its first penalty after 3p + 32 tokens and at least
// 7.5 after 3p + 36, for each period that the loop guard knows, and always before the guard.
void EveryLoopMeetsThePenaltyFirst() {
  const Options o = Served();
  for (int period = kVariety; period <= 256; ++period) {
    PenaltyHistory h = Empty();
    for (int i = 0; i < 100; ++i) h.Add(3000 + i);
    int first = 0, strong = 0;
    for (int n = 0; !strong; ++n) {
      const float pen = h.DryPenalty(100 + n % period, o);
      if (pen > 0 && !first) first = n;
      if (pen >= 7.f) strong = n;
      h.Add(100 + n % period);
    }
    assert(first == kMatches * period + kAllowed);
    assert(strong == kMatches * period + kStrong);
    assert(strong < std::max(512, 4 * period));
  }
}

// A model that prefers to go on with its loop by 9 nats leaves the loop with the penalty and stays in it without.
void ALoopingModelEscapes() {
  for (const int period : {8, 9, 16, 40, 97}) {
    for (const bool guarded : {false, true}) {
      Options o = guarded ? Served() : Options{};
      PenaltyHistory h = Empty();
      int looped = 0;
      for (int n = 0; n < 512; ++n) {
        std::vector<float> logits(kVocab, 0.f);
        logits[size_t(100 + n % period)] = 11.f;
        logits[2000] = 2.f;
        const int token = Draw(logits, o, h, uint64_t(n));
        if (token == 2000) break;
        h.Add(token);
        ++looped;
      }
      assert(guarded ? looped <= kMatches * period + kStrong + 2 : looped == 512);
    }
  }
}

// A second implementation of the rule: the penalty of the min_matches-th longest earlier match with the same next token.
float Oracle(const std::vector<int>& seq, int token, const Options& o) {
  const int n = int(seq.size()), start = std::max(0, n - o.dry_range);
  if (n < o.dry_allowed_length ||
      int(std::set<int>(seq.end() - o.dry_allowed_length, seq.end()).size()) < o.dry_min_distinct) return 0.f;
  std::vector<int> lengths;
  for (int j = start; j + 1 < n; ++j) {
    if (seq[size_t(j + 1)] != token) continue;
    int k = 0;
    while (j - k >= start && seq[size_t(j - k)] == seq[size_t(n - 1 - k)]) ++k;
    if (k >= o.dry_allowed_length) lengths.push_back(k);
  }
  if (int(lengths.size()) < o.dry_min_matches) return 0.f;
  std::sort(lengths.rbegin(), lengths.rend());
  const int length = lengths[size_t(o.dry_min_matches - 1)];
  return float(std::min(o.dry_penalty_cap, o.dry_multiplier * std::pow(o.dry_base, length - o.dry_allowed_length)));
}

// Random speculation: drafts that are accepted, cut and refused leave the same history as serial output.
void RollbackMatchesTheOracle() {
  std::mt19937 rng(20261224);
  for (int round = 0; round < 60; ++round) {
    Options o = Served();
    o.dry_min_matches = 1 + round % kDryMaxMatches;
    o.dry_allowed_length = 1 + int(rng() % 6);
    o.dry_range = 16 + int(rng() % 80);
    o.dry_min_distinct = 1 + int(rng() % 3);
    const int alphabet = 1 + int(rng() % 4);
    PenaltyHistory h = Empty();
    std::vector<int> seq;
    for (int step = 0; step < 150; ++step) {
      {
        std::vector<int> proposed;
        for (int k = int(rng() % 8); k > 0; --k) proposed.push_back(100 + int(rng() % uint32_t(alphabet)));
        auto prefix = seq;
        bool greedy = true;
        for (size_t row = 0; row <= proposed.size(); ++row) {
          for (int t = 100; t < 100 + alphabet; ++t) greedy &= Oracle(prefix, t, o) == 0;
          assert(h.GreedySpan(o, std::span(proposed).first(row)) == greedy);
          if (row < proposed.size()) prefix.push_back(proposed[row]);
        }
        ProvisionalTokens drafts(h);
        for (int t : proposed) drafts.Add(t);
        if (rng() % 2) h.DryMaxPenalty(o);  // the cache of a drafted history must not outlive the drafts
      }
      float worst = 0;
      for (int t = 100; t < 100 + alphabet; ++t) {
        const float want = Oracle(seq, t, o);
        assert(std::fabs(h.DryPenalty(t, o) - want) < 1e-5f);
        worst = std::max(worst, want);
      }
      assert(std::fabs(h.DryMaxPenalty(o) - worst) < 1e-5f);
      assert(h.GreedySpan(o) == (worst == 0));
      for (int k = 1 + int(rng() % 3); k > 0; --k) {
        const int t = 100 + int(rng() % uint32_t(alphabet));
        h.Add(t);
        seq.push_back(t);
      }
    }
  }
}

// The penalty ends with the thought, in the middle of a speculative burst too.
void AnswerIsNeverPenalized() {
  Phases p;
  p.thinking_sampling = Served();
  p.in_thinking = true;
  p.think_end_id = 14;
  Phase phase = p.Initial();
  assert(p.Active(Options{}, phase).DryActive());
  for (const int t : {100, 101, 14}) phase = p.Next(phase, t);
  assert(phase == Phase::Output && !p.Active(Options{}, phase).Penalized());
  // A later opening marker (a second NemoChonk thought) does not turn it on again.
  phase = p.Next(phase, 34);
  assert(!p.Active(Options{}, phase).Penalized());
}

// NemoChonk can call a tool from an open thought: [THINK] 34, [TOOL_CALLS] 9, a name, [ARGS] 32, the JSON, </s> 2. The
// arguments can repeat for a good reason, so they get the tool settings and no penalty, as they do after [/THINK] 35.
void CallInAnOpenThoughtIsNeverPenalized() {
  Phases p;
  p.thinking_sampling = Served();
  p.tool_sampling = Options{};
  p.output_sampling = Options{.temperature = 1};
  p.in_thinking = true;
  p.think_end_id = 35;
  p.tool_start_id = 9;
  p.tool_end_id = 2;
  // The family rules, as the engine reads them from the request.
  p.tool_start_closes_thinking = p.think_end_closes_tool = true;
  assert(p.Error(kVocab, 32).empty());

  const auto row = Words{}.Fresh(40);
  const auto worst = [&](const std::vector<int>& head) {
    PenaltyHistory h = Empty();
    Phase phase = p.Initial();
    float penalty = 0;
    auto stream = head;
    for (int copy = 0; copy < 8; ++copy) Append(stream, row);
    for (const int t : stream) {
      penalty = std::max(penalty, h.DryMaxPenalty(p.Active(Options{}, phase)));
      phase = p.Next(phase, t);
      h.Add(t);
    }
    return std::pair(penalty, phase);
  };
  assert(worst({34, 50, 9, 60, 32}) == std::pair(0.f, Phase::ToolCall));
  assert(worst({34, 50, 35, 9, 60, 32}) == std::pair(0.f, Phase::ToolCall));
  assert(worst({34, 50}).first > 7.f);  // the same text as a thought is a loop

  // A call that the model only rehearsed ends with the thought. The answer then has the output settings.
  for (const std::vector<int>& text : {std::vector{34, 9, 60, 35}, {34, 35, 34, 9, 60, 35}, {34, 9, 60, 35, 34, 9, 61, 35}}) {
    const auto [penalty, phase] = worst(text);
    assert(penalty == 0 && phase == Phase::Output && p.Active(Options{}, phase).temperature == 1);
  }

  // In a family that closes a thought only with its end tag, a tool marker in the thought is text (docs/SERVER.md).
  p.tool_start_closes_thinking = p.think_end_closes_tool = false;
  assert(worst({34, 50, 9, 60, 32}).first > 7.f);
  assert(worst({34, 50, 9, 60, 32}).second == Phase::Thinking);
}

}  // namespace

int main() {
  WireDefaults();
  UncheckedMatchCounts();
  QuotedDrafts();
  StructuredText();
  GridsAndPadding();
  EveryLoopMeetsThePenaltyFirst();
  ALoopingModelEscapes();
  RollbackMatchesTheOracle();
  AnswerIsNeverPenalized();
  CallInAnOpenThoughtIsNeverPenalized();
  std::printf("thinking_dry_torture_test: ok\n");
  return 0;
}
