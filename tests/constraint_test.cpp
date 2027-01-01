// Structured output: the grammar state (engine/runtime/constraint.h) on xgrammar 0.2.9 (constraint_vocab.h).
// A synthetic character vocabulary always runs. The real tokenizer runs when CRUCIBLE_TOKENIZER_JSON names it, or
// from the test machine copy of the checkpoint folder; otherwise that part prints SKIP.
#include "../engine/runtime/constraint_vocab.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace crucible;

namespace {
// Token i < 95 is chr(32 + i); 95 TAB, 96 newline, 97 the stop token, 98 the think end, 99 a two-character token.
constexpr int kTab = 95, kNewline = 96, kStop = 97, kThink = 98, kQuoteColon = 99;
std::vector<std::string> CharTokens() {
  std::vector<std::string> tokens;
  for (int c = 32; c < 127; ++c) tokens.push_back(std::string(1, char(c)));
  tokens.push_back("\t");
  tokens.push_back("\n");
  tokens.push_back("<|end|>");
  tokens.push_back("</think>");
  tokens.push_back("\":");
  return tokens;
}
int Id(char c) {
  assert(c >= 32 && c < 127);
  return c - 32;
}
std::vector<int> Ids(const std::string& text) {
  std::vector<int> ids;
  for (const char c : text) ids.push_back(c == '\t' ? kTab : c == '\n' ? kNewline : Id(c));
  return ids;
}
std::vector<uint32_t> Mask(Constraint& c) {
  std::vector<uint32_t> words;
  c.FillMask(words);
  return words;
}
const char* kPerson =
    R"({"type":"object","properties":{"name":{"type":"string"},"n":{"type":"integer"}},"required":["name","n"]})";

void Stream(ConstraintVocab& vocab) {
  auto c = MakeConstraint(vocab, {"json_schema", kPerson, false});
  assert(c->Armed() && !c->Terminated());
  for (const int id : Ids(R"({"name":"ab","n":12})")) assert(c->Accept(id));
  assert(c->Allows(kStop));
  assert(c->Accept(kStop));
  assert(c->Terminated());
  assert(!c->Allows(Id(' ')));
  std::puts("PASS: a schema stream is legal and ends on the stop token");
}

void Refused(ConstraintVocab& vocab) {
  auto c = MakeConstraint(vocab, {"json_schema", kPerson, false});
  assert(c->Accept(Id('{')));
  const auto before = Mask(*c);
  assert(!c->Accept(Id('x')));
  assert(!c->Allows(Id('x')));
  assert(!c->Allows(kStop));  // the stop token is legal only where the grammar accepts
  assert(Mask(*c) == before);
  assert(c->Accept(Id('"')));
  std::puts("PASS: a refused token returns false and changes nothing");
}

void Walk(ConstraintVocab& vocab) {
  auto c = MakeConstraint(vocab, {"json_schema", kPerson, false});
  for (const int id : Ids(R"({"name":"ab","n":)")) assert(c->Accept(id));
  const auto before = Mask(*c);
  const std::vector<int> drafts{Id('1'), Id('2'), Id('3'), Id('x'), Id('4')};
  assert(c->WalkDrafts(drafts) == 3);
  assert(Mask(*c) == before);
  std::vector<int> cut = drafts;
  assert(CutDrafts(*c, cut) == 2 && cut.size() == 3 && c->counts.cut_drafts == 2);
  assert(Mask(*c) == before);
  // Rollback of 8 restores the state: the next mask equals the mask before.
  for (const int id : Ids("1234567")) assert(c->Accept(id));
  assert(c->Accept(Id('}')));
  c->Rollback(8);
  assert(Mask(*c) == before);
  std::puts("PASS: the draft walk stops at the first illegal draft; rollback of 8 restores the mask");
}

// The defect of xgrammar 0.2.9 that the property prototype found (findings 4.2): a raw control character inside a
// string with minLength or maxLength. The vendored copy is patched.
void ControlCharacters(ConstraintVocab& vocab) {
  for (const char* schema : {R"({"type":"string","maxLength":40})", R"({"type":"string","minLength":1})",
                             R"({"type":"string"})", R"({"type":"string","minLength":1,"maxLength":3})"}) {
    auto c = MakeConstraint(vocab, {"json_schema", schema, false});
    assert(c->Accept(Id('"')) && c->Accept(Id('a')));
    assert(!c->Allows(kTab));
    assert(!c->Allows(kNewline));
    assert(c->Accept(Id('b')) && c->Accept(Id('"')) && c->Accept(kStop));
  }
  std::puts("PASS: no raw control character inside a length-bounded string");
}

void Thinking(ConstraintVocab& vocab) {
  auto c = MakeConstraint(vocab, {"json_schema", kPerson, true}, kThink);
  assert(!c->Armed());
  assert(c->Allows(Id('x')) && c->Allows(kStop));
  const auto all = Mask(*c);
  for (int t = 0; t < ConstraintVocabRows(vocab); ++t) assert(MaskAllows(all, t));
  assert(c->Accept(Id('x')) && c->Accept(Id('y')));
  assert(c->Accept(kThink) && c->Armed());
  assert(!c->Allows(Id('x')));
  assert(c->Allows(kNewline));  // the template's newlines after </think> are leading whitespace
  assert(c->Accept(Id('{')));
  // A rollback across the think end leaves the grammar again.
  c->Rollback(2);
  assert(!c->Armed() && c->Allows(Id('x')));
  assert(c->Accept(kThink) && c->Accept(Id('{')) && c->Accept(kQuoteColon) == false);
  // The draft walk arms in the middle of a chain.
  auto d = MakeConstraint(vocab, {"json_schema", kPerson, true}, kThink);
  assert(d->WalkDrafts(std::vector<int>{Id('a'), kThink, Id('{'), Id('x')}) == 3);
  assert(!d->Armed());
  std::puts("PASS: reasoning tokens are not masked; the grammar arms at the think end");
}

void JsonObject(ConstraintVocab& vocab) {
  auto c = MakeConstraint(vocab, {"json_object", "", false});
  assert(!c->Allows(Id('[')) && !c->Allows(Id('1')));
  for (const int id : Ids(R"({"a":[1,2],"b":{"c":null}})")) assert(c->Accept(id));
  assert(c->Accept(kStop));
  std::puts("PASS: json_object takes an object only");
}

void StructuralTag(ConstraintVocab& vocab) {
  // A call tag with the template's exact newlines and one enum parameter.
  const std::string tag = R"({"type":"structural_tag","format":{"type":"tag","begin":"<f>\n","content":)"
                          R"({"type":"or","elements":[{"type":"const_string","value":"m1"},{"type":"const_string","value":"m2"}]},)"
                          R"("end":"\n</f>"}})";
  auto c = MakeConstraint(vocab, {"structural_tag", tag, false});
  for (const int id : Ids("<f>\nm")) assert(c->Accept(id));
  assert(!c->Allows(Id('3')) && c->Allows(Id('2')));
  for (const int id : Ids("2\n</f>")) assert(c->Accept(id));
  assert(c->Accept(kStop));
  auto d = MakeConstraint(vocab, {"structural_tag", tag, false});
  for (const int id : Ids("<f>\n")) assert(d->Accept(id));
  assert(!d->Allows(Id(' ')) && !d->Allows(kNewline));  // no whitespace that the call parser refuses
  // Qwen4 </think><tool_call> with NO intervening newline: grammar arms on </think> and accepts <tool_call> directly.
  const std::string q4_tag =
      R"({"type":"structural_tag","format":{"type":"tag","begin":"<tool_call>\n<function=f>\n","content":)"
      R"({"type":"const_string","value":"<parameter=x>\n1\n</parameter>\n"},"end":"</function>\n</tool_call>"}})";
  auto qt = MakeConstraint(vocab, {"structural_tag", q4_tag, true}, kThink);
  assert(!qt->Armed());
  for (const int id : Ids("think")) assert(qt->Accept(id));
  assert(qt->Accept(kThink) && qt->Armed());
  // Immediate '<' of <tool_call> with zero newlines after </think>.
  for (const int id : Ids("<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"))
    assert(qt->Accept(id));
  assert(qt->Accept(kStop) && qt->Terminated());
  // Draft walk across </think><tool_call> boundary with rollback leaves state unarmed.
  auto qtw = MakeConstraint(vocab, {"structural_tag", q4_tag, true}, kThink);
  std::vector<int> span = Ids("ok");
  span.push_back(kThink);
  for (const int id : Ids("<tool_call>\n")) span.push_back(id);
  assert(qtw->WalkDrafts(span) == int(span.size()));
  assert(!qtw->Armed());
  std::puts("PASS: a structural tag keeps its exact newlines and allows </think><tool_call> without newline");
}

// Match the exact structural tag that the server sends for the public example.
constexpr char kVerdict[] =
    R"({"type":"structural_tag","format":{"type":"sequence","elements":[)"
    R"({"type":"any_text","excludes":["VERDICT: "]},{"type":"const_string","value":"VERDICT: "},)"
    R"({"type":"or","elements":[{"type":"const_string","value":"PASS"},{"type":"const_string","value":"FAIL"}]}]}})";

// Compare arbitrary draft cuts and rollbacks against the first literal occurrence, independent of the matcher.
void VerdictDrafts(ConstraintVocab& vocab) {
  std::mt19937 rng(283);
  constexpr std::string_view trigger = "VERDICT: ";
  for (int trial = 0; trial < 256; ++trial) {
    auto c = MakeConstraint(vocab, {"structural_tag", kVerdict, false});
    std::string text = "VVERDICT:\n";
    text += trigger.substr(0, rng() % trigger.size());
    text += trigger;
    text += rng() % 2 ? "PASS" : "FAIL";
    auto ids = Ids(text);
    ids.push_back(kStop);
    for (size_t i = 0; i < ids.size();) {
      const auto prefix = text.substr(0, i);
      const auto marker = prefix.find(trigger);
      const auto mask = Mask(*c);
      for (int t : {Id('P'), Id('F'), Id('X'), Id('S'), Id(' '), kStop}) {
        bool legal = t != kStop;
        if (marker != std::string::npos) {
          const auto suffix = prefix.substr(marker + trigger.size());
          const auto next = suffix + char(t + 32);
          legal = t == kStop ? suffix == "PASS" || suffix == "FAIL" :
              std::string_view("PASS").starts_with(next) || std::string_view("FAIL").starts_with(next);
        }
        assert(c->Allows(t) == legal && MaskAllows(mask, t) == legal);
      }
      const size_t width = std::min<size_t>(1 + rng() % 8, ids.size() - i);
      auto span = std::span(ids).subspan(i, width);
      assert(c->WalkDrafts(span) == int(width) && Mask(*c) == mask);
      for (int id : span) assert(c->Accept(id));
      const int back = int(rng() % width);
      c->Rollback(back);
      i += width - back;
    }
    assert(c->Terminated());
  }
  std::puts("PASS: 256 verdict draft and rollback schedules agree with the first-marker rule");
}

void TriggeredSuffix() {
  auto tokens = CharTokens();
  constexpr int partial = 100, pass = 101, conflict = 102, wrong = 103, other_stop = 104;
  tokens.insert(tokens.end(), {"notes\nVERD", "ICT: PASS", "ICT: PASS\nVERDICT: FAIL", "ICT: NONE", ""});
  auto vocab = MakeConstraintVocab(tokens, kStop);
  auto c = MakeConstraint(*vocab, {"structural_tag", kVerdict, false});
  assert(!c->Allows(kStop) && c->Accept(partial));
  const auto before = Mask(*c);
  assert(MaskAllows(before, pass) && !MaskAllows(before, conflict) && !MaskAllows(before, wrong));
  assert(!c->Accept(conflict) && !c->Accept(wrong));
  assert(c->WalkDrafts(std::vector<int>{pass, kStop, Id('V')}) == 2 && Mask(*c) == before);
  for (const int id : Ids("ICT: ")) assert(c->Accept(id));
  const auto suffix = Mask(*c);
  for (int t = 0; t < c->Vocab(); ++t) {
    const bool legal = t == Id('P') || t == Id('F');
    assert(MaskAllows(suffix, t) == legal && c->Allows(t) == legal);
  }
  assert(c->WalkDrafts(Ids("PASS|FAIL")) == 4 && Mask(*c) == suffix);
  for (const int id : Ids("FAIL")) assert(c->Accept(id));
  const auto done = Mask(*c);
  for (int t = 0; t < c->Vocab(); ++t) assert(MaskAllows(done, t) == (t == kStop));
  assert(c->Accept(kStop) && c->Terminated());
  c->Rollback(10);
  assert(Mask(*c) == before && c->Accept(pass) && c->Accept(kStop));

  const ConstraintSpec required{"structural_tag", kVerdict, true, true};
  auto thinking = MakeConstraint(*vocab, required, kThink);
  assert(thinking->counts.cache_hit && !thinking->Armed());
  for (auto [end, start] : {std::pair{kStop, -1}, std::pair{kThink, kStop}}) {
    bool rejected = false;
    try { MakeConstraint(*vocab, required, end, start); }
    catch (const ConstraintError& error) { rejected = std::string_view(error.what()).starts_with("constraint_stop:"); }
    assert(rejected);
  }
  assert(!thinking->ExcludeOtherStops(std::vector<int>{kStop, kThink}));
  for (const int id : Ids("VERDICT: MAYBE")) assert(thinking->Accept(id));
  const auto free = Mask(*thinking);
  for (int id : {kStop, other_stop}) {
    assert(!MaskAllows(free, id) && !thinking->Allows(id) && !thinking->Accept(id));
  }
  const std::vector<int> span{kThink, kNewline, kNewline, partial, pass, kStop};
  assert(thinking->WalkDrafts(span) == int(span.size()) && Mask(*thinking) == free);
  for (int id : span) assert(thinking->Accept(id));
  assert(thinking->Terminated());
  auto ordinary = MakeConstraint(*vocab, {"structural_tag", kVerdict, true}, kThink);
  assert(!ordinary->counts.cache_hit && ordinary->Allows(kStop));
  // The highest unmasked target is an early stop. Both samplers must choose the close token instead.
  for (double temperature : {0.0, 1.0}) {
    auto verify = MakeConstraint(*vocab, required, kThink);
    const std::vector<int> input{Id('x'), kThink, partial, pass, kStop, Id('V')};
    const std::vector<int> greedy(input.size(), kStop);
    const size_t rows = tokens.size();
    std::vector<float> logits(rows * input.size(), -100.0f);
    for (size_t r = 0; r + 1 < input.size(); ++r) {
      logits[r * rows + input[r + 1]] = 10;
      logits[r * rows + kStop] = 20;
    }
    sampling::Options options;
    options.temperature = temperature;
    options.top_k = 1;
    const auto verified = AcceptRows(verify.get(), input, greedy, options, 0, logits, rows,
        [](int) -> std::vector<float> { throw std::logic_error("unexpected logit copy"); });
    assert((verified == std::vector<int>{kThink, partial, pass, kStop}) && verify->Terminated());
  }
  std::puts("PASS: a triggered suffix requires one terminal choice, including across reasoning and draft rollback");
}

void Errors(ConstraintVocab& vocab) {
  for (const auto& spec : std::vector<ConstraintSpec>{{"json_schema", "{not json", false}, {"regex", "a", false},
                                                      {"structural_tag", R"({"type":"structural_tag"})", false},
                                                      {"structural_tag", R"({"type":"structural_tag","format":{"type":"any_text","excludes":[42]}})", false},
                                                      {"json_schema", R"({"type":"string","minLength":5,"maxLength":2})", false}}) {
    bool thrown = false;
    try { MakeConstraint(vocab, spec); } catch (const ConstraintError& error) {
      thrown = true;
      // Fixed messages: no part of the spec text.
      assert(std::string(error.what()).find("not json") == std::string::npos);
    }
    assert(thrown);
  }
  std::puts("PASS: a bad constraint gives a fixed-message ConstraintError");
}

void Cache(ConstraintVocab& vocab) {
  auto a = MakeConstraint(vocab, {"json_schema", kPerson, false});
  auto b = MakeConstraint(vocab, {"json_schema", kPerson, false});
  assert(b->counts.cache_hit == 1);
  assert(a->Accept(Id('{')) && !b->Allows(Id('x')) && b->Allows(Id('{')));  // two states of one grammar
  std::puts("PASS: a repeated spec uses the compiled grammar cache; each request has its own state");
}

void Argmax() {
  const std::vector<float> row{1, 3, 3, 2, -std::numeric_limits<float>::infinity()};
  std::vector<uint32_t> all{0x1f}, no1{0x1d}, only03{0x09}, only4{0x10}, none{0};
  assert(MaskedArgmax(row, all) == 1);
  assert(MaskedArgmax(row, no1) == 2);
  assert(MaskedArgmax(row, only03) == 3);
  assert(MaskedArgmax(row, only4) == 4);
  assert(MaskedArgmax(row, none) == -1);
  // Any NaN or +Inf legal logit throws "nonfinite model logits" (matching sampling::FromLogits).
  const auto expect_nonfinite = [](const std::vector<float>& logits, const std::vector<uint32_t>& mask) {
    bool threw = false;
    try { (void)MaskedArgmax(logits, mask); } catch (const std::invalid_argument& e) {
      threw = std::string(e.what()) == "nonfinite model logits";
    }
    assert(threw);
  };
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  expect_nonfinite({qnan, 100.f, 200.f}, {0x03u});
  expect_nonfinite({1.f, qnan, 200.f}, {0x03u});
  expect_nonfinite({1.f, pinf, 2.f}, {0x03u});
  expect_nonfinite({pinf, 1.f, 2.f}, {0x03u});
  std::puts("PASS: masked argmax keeps the device tie rule (lower ID) and rejects legal NaN/+Inf");
}

void Greedy(ConstraintVocab& vocab) {
  auto c = MakeConstraint(vocab, {"json_schema", kPerson, false});
  int copies = 0;
  std::vector<float> logits(size_t(ConstraintVocabRows(vocab)), 0);
  logits[size_t(Id('x'))] = 9;
  logits[size_t(Id('{'))] = 1;
  const auto row = [&] { ++copies; return logits; };
  assert(ChooseGreedy(*c, Id('x'), row) == Id('{') && copies == 1 && c->counts.refusals == 1);
  assert(ChooseGreedy(*c, Id('"'), row) == Id('"') && copies == 1 && c->counts.refusals == 1);
  assert(ChooseGreedy(*c, -1, row) == -1);  // a nonfinite row keeps the device's error
  std::puts("PASS: a legal device ID is kept with no copy; a refused one takes the masked argmax");
}

// Penalties, then the mask (ChoosePenalized): after "{" the grammar takes '"' and whitespace, never 'x'. A negative
// frequency and presence penalty lifts the output token 'x' over every legal ID, and the choice still takes a legal
// ID; a repetition penalty on '"' (in the prompt) makes the space win. Greedy and 2,000 keyed draws.
void PenaltyMask(ConstraintVocab& vocab) {
  const int rows = ConstraintVocabRows(vocab);
  std::vector<float> logits(size_t(rows), -4);
  logits[size_t(Id('x'))] = -1;
  logits[size_t(Id('"'))] = 3;
  logits[size_t(Id(' '))] = 2;
  sampling::Options o;
  o.frequency_penalty = -2;
  o.presence_penalty = -2;
  o.repetition_penalty = 2;
  const std::vector<int> ids{Id('"'), Id('x'), Id('x'), Id('x')};
  const sampling::PenaltyHistory history(ids, 1, rows);  // '"' is prompt; 'x' is output 3 times
  std::vector<float> penalized = logits;
  history.Apply(penalized, o);
  assert(penalized[size_t(Id('x'))] == 6 && penalized[size_t(Id('"'))] == 1.5f);  // -1 * 2 + 6 + 2; 3 / 2
  auto c = MakeConstraint(vocab, {"json_schema", kPerson, false});
  assert(c->Accept(Id('{')) && !c->Allows(Id('x')) && c->Allows(Id(' ')) && c->Allows(Id('"')));
  std::vector<uint32_t> mask = Mask(*c);
  assert(sampling::PenalizedArgmax(logits, o, history) == Id('x'));  // the unmasked choice is refused
  assert(ChoosePenalized(*c, logits, o, history, 4) == Id(' '));       // the masked argmax of the penalized row
  int legal = 0;
  for (uint64_t seed = 0; seed < 2000; ++seed) {
    auto s = MakeConstraint(vocab, {"json_schema", kPerson, false});
    assert(s->Accept(Id('{')));
    sampling::Options t = o;
    t.temperature = 1;
    t.seed = seed;
    const int token = ChoosePenalized(*s, logits, t, history, 4);
    assert(MaskAllows(mask, token) && token == MaskedKeyedDraw(penalized, t, mask, seed, 4));
    legal += token == Id(' ') || token == Id('"');
  }
  assert(legal > 1000);
  // Neutral options never take this path.
  bool thrown = false;
  try { ChoosePenalized(*c, logits, sampling::Options{}, history, 4); } catch (const std::logic_error&) { thrown = true; }
  assert(thrown);
  std::puts("PASS: penalties change the row first; the mask then keeps every choice legal (greedy and sampled)");
}

// A penalized verify span (AcceptRows with a history): row r counts the drafts before r as output, as a run without
// drafts does, and the history is the same again at the return.
void PenaltySpan(ConstraintVocab& vocab) {
  const size_t rows = size_t(ConstraintVocabRows(vocab));
  sampling::Options o;
  o.presence_penalty = 1.5;
  const std::vector<int> prompt{Id('a')};
  // Every row prefers '1' (3) over '2' (2): after one '1' is counted, the presence penalty makes '2' win.
  std::vector<float> logits(rows * 3, -8);
  for (size_t r = 0; r < 3; ++r) { logits[r * rows + size_t(Id('1'))] = 3; logits[r * rows + size_t(Id('2'))] = 2; }
  const auto no_copy = [](int) -> std::vector<float> { throw std::logic_error("a penalized span has every row"); };
  auto c = MakeConstraint(vocab, {"json_schema", R"({"type":"integer"})", false});
  sampling::PenaltyHistory history(prompt, 1, int(rows));
  const std::vector<int> input{Id('a'), Id('1'), Id('2')}, greedy{Id('1'), Id('1'), Id('1')};
  const auto verified = AcceptRows(c.get(), input, greedy, o, 1, logits, rows, no_copy, &history);
  assert((verified == std::vector<int>{Id('1'), Id('2'), Id('1')}));  // row 2 counts '1' and '2'
  assert(history.Count(Id('1')) == 0 && history.Count(Id('2')) == 0);
  // Without the history the neutral rule takes the device IDs.
  auto n = MakeConstraint(vocab, {"json_schema", R"({"type":"integer"})", false});
  sampling::Options neutral;
  assert((AcceptRows(n.get(), input, greedy, neutral, 1, logits, rows, no_copy) == std::vector<int>{Id('1'), Id('1')}));
  std::puts("PASS: a penalized verify span counts the drafts before each row and leaves the history as it was");
}

// Review H1: a verify span whose draft is the stop token at a complete document. The rows after an accepted stop
// are never masked or sampled: before the fix the row after it had no legal token and threw.
void StopDraft(ConstraintVocab& vocab) {
  const size_t rows = size_t(ConstraintVocabRows(vocab));
  const auto no_copy = [](int) -> std::vector<float> { throw std::logic_error("no row copy past the stop"); };
  for (const double temperature : {0.0, 1.0}) {
    sampling::Options o;
    o.temperature = temperature;
    o.seed = 3;
    for (const auto& input : {std::vector<int>{Id('1'), kStop}, std::vector<int>{Id('1'), kStop, Id(' ')}}) {
      auto c = MakeConstraint(vocab, {"json_schema", R"({"const":1})", false});
      assert(c->Accept(Id('1')));
      std::vector<int> drafts(input.begin() + 1, input.end());
      CutDrafts(*c, drafts);
      assert(drafts.size() == 1 && drafts[0] == kStop);  // the stop draft is legal; nothing after it is
      std::vector<int> greedy{kStop, Id(' '), Id('{')};
      greedy.resize(input.size());
      const std::vector<float> logits(rows * input.size(), 0);
      const auto verified = AcceptRows(c.get(), input, greedy, o, 0, logits, rows, no_copy);
      assert(verified == std::vector<int>{kStop} && c->Terminated());
    }
  }
  // In the reasoning phase the stop token ends the span too (the request ends there).
  auto r = MakeConstraint(vocab, {"json_schema", kPerson, true});
  sampling::Options greedy_options;
  const std::vector<int> input{Id('a'), kStop, Id('b')}, greedy{kStop, Id('b'), Id('c')};
  assert((AcceptRows(r.get(), input, greedy, greedy_options, 0, {}, rows, no_copy) == std::vector<int>{kStop}));
  std::puts("PASS: a verify span ends at an accepted stop draft (greedy, sampled, reasoning); no row after it runs");
}

// Mask first, then filters (top_k, top_p, min_p), then keyed race: matches FromLogits on masked logits on 10,000
// random rows and masks; when no truncation filter is active and the unmasked draw is legal, the unmasked draw matches.
void LazyDraw() {
  std::mt19937_64 rng(7);
  std::normal_distribution<float> normal(0, 2);
  int unfiltered_lazy = 0;
  for (int trial = 0; trial < 10000; ++trial) {
    const int vocab = 64;
    std::vector<float> logits(vocab);
    for (float& v : logits) v = normal(rng);
    std::vector<uint32_t> mask(2, 0);
    const double density = std::uniform_real_distribution<double>(0.02, 1.0)(rng);
    for (int t = 0; t < vocab; ++t)
      if (std::uniform_real_distribution<double>(0, 1)(rng) < density) mask[size_t(t) / 32] |= 1u << (t % 32);
    if (mask[0] == 0 && mask[1] == 0) mask[0] = 1;
    sampling::Options o;
    o.temperature = std::uniform_real_distribution<double>(0.3, 1.5)(rng);
    o.top_k = trial % 3 == 0 ? 8 : 0;
    o.top_p = trial % 4 == 0 ? 0.9 : 1;
    o.min_p = trial % 5 == 0 ? 0.05 : 0;
    const uint64_t seed = rng(), position = rng() % 100000;
    std::vector<float> masked = logits;
    for (int t = 0; t < vocab; ++t) if (!MaskAllows(mask, t)) masked[size_t(t)] = -std::numeric_limits<float>::infinity();
    const int expected = sampling::FromLogits(masked, o).KeyedSample(seed, position);
    assert(MaskedKeyedDraw(logits, o, mask, seed, position) == expected);
    if (o.top_k == 0 && o.top_p == 1 && o.min_p == 0) {
      const int drawn = sampling::FromLogits(logits, o).KeyedSample(seed, position);
      if (MaskAllows(mask, drawn)) { assert(drawn == expected); ++unfiltered_lazy; }
    }
  }
  assert(unfiltered_lazy > 500);
  // top_p=0.90: illegal mass 0.890 must not evict legal token 2 (0.019) next to legal token 1 (0.020).
  {
    std::vector<float> logits{std::log(0.890f), std::log(0.020f), std::log(0.019f)};
    for (int k = 0; k < 10; ++k) logits.push_back(std::log(0.0071f));
    const std::vector<uint32_t> mask{0b0110u};
    sampling::Options opt;
    opt.temperature = 1.0;
    opt.top_p = 0.90;
    int c1 = 0, c2 = 0;
    for (uint64_t s = 0; s < 10000; ++s) {
      const int tok = MaskedKeyedDraw(logits, opt, mask, s, 0);
      assert(tok == 1 || tok == 2);
      c1 += tok == 1;
      c2 += tok == 2;
    }
    assert(c1 > 4800 && c1 < 5500 && c2 > 4500 && c2 < 5200);
  }
  // min_p=0.05: continuous across the unmasked 0.05 threshold (no 50-point cliff).
  {
    const std::vector<uint32_t> mask{0b0110u};
    sampling::Options opt;
    opt.temperature = 1.0;
    opt.top_p = 1.0;
    opt.min_p = 0.05;
    const std::vector<float> logits_a{std::log(0.950f), std::log(0.0480f), std::log(0.0470f), std::log(0.001f)};
    const std::vector<float> logits_b{std::log(0.950f), std::log(0.0474f), std::log(0.0470f), std::log(0.001f)};
    int ca2 = 0, cb2 = 0;
    for (uint64_t s = 0; s < 10000; ++s) {
      ca2 += MaskedKeyedDraw(logits_a, opt, mask, s, 0) == 2;
      cb2 += MaskedKeyedDraw(logits_b, opt, mask, s, 0) == 2;
    }
    assert(ca2 > 4600 && ca2 < 5300 && cb2 > 4600 && cb2 < 5300);
  }
  // top_k=2: illegal tokens with larger logits do not crowd out legal tokens.
  {
    const std::vector<float> logits{10.f, 9.f, 1.f, 1.f};
    const std::vector<uint32_t> mask{0b1100u};
    sampling::Options opt;
    opt.temperature = 1.0;
    opt.top_k = 2;
    int c2 = 0, c3 = 0;
    for (uint64_t s = 0; s < 2000; ++s) {
      const int tok = MaskedKeyedDraw(logits, opt, mask, s, 0);
      assert(tok == 2 || tok == 3);
      c2 += tok == 2;
      c3 += tok == 3;
    }
    assert(c2 > 800 && c3 > 800);
  }
  // Nonfinite logits throw "nonfinite model logits"; empty or all -inf legal set returns -1.
  {
    sampling::Options opt;
    opt.temperature = 1.0;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    for (const auto& bad : {std::vector<float>{qnan, 1.f}, std::vector<float>{1.f, pinf}}) {
      bool threw = false;
      try { (void)MaskedKeyedDraw(bad, opt, std::vector<uint32_t>{0b11u}, 1, 0); }
      catch (const std::invalid_argument& e) { threw = std::string(e.what()) == "nonfinite model logits"; }
      assert(threw);
    }
    assert(MaskedKeyedDraw(std::vector<float>{ninf, 1.f}, opt, std::vector<uint32_t>{0b01u}, 1, 0) == -1);
    assert(MaskedKeyedDraw(std::vector<float>{1.f, 2.f}, opt, std::vector<uint32_t>{0u}, 1, 0) == -1);
  }
  std::printf("PASS: masked keyed draw masks before top_k/top_p/min_p on 10000 rows (%d unfiltered lazy)\n",
              unfiltered_lazy);
}
void ChooseKeyedFiltered(ConstraintVocab& vocab) {
  // After "{", both '"' and ' ' are legal while 'x' is illegal. With top_p=0.90 and illegal 'x' carrying 0.890 mass,
  // ChooseKeyed must match MaskedKeyedDraw on every seed (even when an unmasked draw would pick '"').
  const int rows = ConstraintVocabRows(vocab);
  std::vector<float> logits(size_t(rows), -30.f);
  logits[size_t(Id('x'))] = std::log(0.890f);
  logits[size_t(Id('"'))] = std::log(0.020f);
  logits[size_t(Id(' '))] = std::log(0.019f);
  for (int i = 0; i < 10; ++i) logits[size_t(Id('a' + i))] = std::log(0.0071f);
  sampling::Options opt;
  opt.temperature = 1.0;
  opt.top_p = 0.90;
  auto probe = MakeConstraint(vocab, {"json_schema", kPerson, false});
  assert(probe->Accept(Id('{')));
  const auto mask = Mask(*probe);
  int spaces = 0, quotes = 0;
  for (uint64_t s = 0; s < 1000; ++s) {
    auto c = MakeConstraint(vocab, {"json_schema", kPerson, false});
    assert(c->Accept(Id('{')));
    const int got = ChooseKeyed(*c, logits, opt, s, 0);
    const int want = MaskedKeyedDraw(logits, opt, mask, s, 0);
    assert(got == want);
    spaces += got == Id(' ');
    quotes += got == Id('"');
  }
  assert(spaces > 350 && quotes > 350);
  std::puts("PASS: ChooseKeyed with top_p masks before filtering and matches MaskedKeyedDraw");
}

// Reference mask-before-filter draw (copies legal finite logits and calls sampling::FromLogits) for bit-exact parity.
int ReferenceMaskedKeyedDraw(std::span<const float> logits, const sampling::Options& options,
                             std::span<const uint32_t> mask, uint64_t seed, uint64_t position) {
  std::vector<float> legal_logits;
  std::vector<int> legal_ids;
  for (size_t id = 0; id < logits.size(); ++id) {
    const float v = logits[id];
    if (std::isnan(v) || v == std::numeric_limits<float>::infinity())
      throw std::invalid_argument("nonfinite model logits");
    if (MaskAllows(mask, int(id)) && std::isfinite(v)) {
      legal_logits.push_back(v);
      legal_ids.push_back(int(id));
    }
  }
  if (legal_logits.empty()) return -1;
  return sampling::FromLogits(legal_logits, options, legal_ids).KeyedSample(seed, position);
}

// Grammar stub that counts FillMask calls and enforces an explicit bitmask.
class CountingMaskGrammar final : public GrammarState {
 public:
  explicit CountingMaskGrammar(std::vector<uint32_t> mask) : mask_(std::move(mask)) {}
  bool Accept(int token) override {
    ++accept_calls;
    if (!MaskAllows(mask_, token)) return false;
    ++accepted_;
    return true;
  }
  void Rollback(int tokens) override { accepted_ -= tokens; }
  void FillMask(std::span<uint32_t> words) override {
    ++fill_mask_calls;
    for (size_t i = 0; i < words.size(); ++i) words[i] = i < mask_.size() ? mask_[i] : 0u;
  }
  bool Terminated() const override { return false; }
  int fill_mask_calls = 0;
  int accept_calls = 0;

 private:
  std::vector<uint32_t> mask_;
  int accepted_ = 0;
};

void MaskedKeyedDrawBitExactProperty() {
  std::mt19937_64 rng(0xC0FFEE42ull);
  std::normal_distribution<float> normal(0.f, 2.f);
  const float ninf = -std::numeric_limits<float>::infinity();
  const float pinf = std::numeric_limits<float>::infinity();
  const float qnan = std::numeric_limits<float>::quiet_NaN();

  // 1. Counting fast-path regression test: armed + top_k > 0 where all global top-k tokens are legal (and >=1 extra
  //    legal finite token exists) must match ReferenceMaskedKeyedDraw without calling FillMask().
  {
    const int vocab = 64;
    std::vector<uint32_t> mask(2, ~0u);
    mask[1] &= ~(1u << 31);  // token 63 illegal, tokens 0..62 legal
    std::vector<float> logits(vocab, -5.f);
    for (int t = 0; t < 10; ++t) logits[size_t(t)] = 10.f - float(t) * 0.1f;
    logits[63] = -10.f;  // illegal token well below top-8
    sampling::Options opt;
    opt.temperature = 0.7;
    opt.top_p = 0.8;
    opt.top_k = 8;
    auto g = std::make_unique<CountingMaskGrammar>(mask);
    auto* raw = g.get();
    Constraint c(std::move(g), vocab, 62, false);
    for (uint64_t pos = 0; pos < 16; ++pos) {
      const int got = ChooseKeyed(c, logits, opt, 12345, pos);
      const int want = ReferenceMaskedKeyedDraw(logits, opt, mask, 12345, pos);
      assert(got == want);
    }
    assert(raw->fill_mask_calls == 0);
    assert(c.counts.fallback_us == 0.0);
  }

  // 2. When an illegal token enters the global top-k, ChooseKeyed must fall back to FillMask and stay bit-exact.
  {
    const int vocab = 64;
    std::vector<uint32_t> mask(2, ~0u);
    mask[0] &= ~(1u << 2);  // token 2 illegal
    std::vector<float> logits(vocab, -5.f);
    for (int t = 0; t < 12; ++t) logits[size_t(t)] = 10.f - float(t) * 0.1f;
    sampling::Options opt;
    opt.temperature = 0.7;
    opt.top_p = 0.8;
    opt.top_k = 8;
    auto g = std::make_unique<CountingMaskGrammar>(mask);
    auto* raw = g.get();
    Constraint c(std::move(g), vocab, 63, false);
    const int got = ChooseKeyed(c, logits, opt, 99, 7);
    const int want = ReferenceMaskedKeyedDraw(logits, opt, mask, 99, 7);
    assert(got == want && got != 2 && raw->fill_mask_calls == 1);
  }

  // 2b. Large top_k (> kFastTopKMax) must bypass the per-candidate Allows fast path and use FillMask directly,
  //     avoiding O(k^2) probe stalls while staying bit-identical (H1 regression test).
  {
    const int vocab = 256;
    std::vector<uint32_t> mask(size_t(vocab / 32), ~0u);
    std::vector<float> tied(size_t(vocab), 1.0f);
    sampling::Options opt;
    opt.temperature = 0.7;
    opt.top_p = 0.8;
    opt.top_k = 128;
    auto g = std::make_unique<CountingMaskGrammar>(mask);
    auto* raw = g.get();
    Constraint c(std::move(g), vocab, vocab - 1, false);
    const int got = ChooseKeyed(c, tied, opt, 42, 3);
    const int want = ReferenceMaskedKeyedDraw(tied, opt, mask, 42, 3);
    assert(got == want);
    assert(raw->fill_mask_calls == 1);
    assert(raw->accept_calls == 1);  // only the final chosen token commit; zero Allows() probes
  }

  // 2c. Full 248,320-vocab tied logits with top_k=100000 must stay bit-exact and skip per-candidate Allows probes.
  {
    const int vocab = 248320;
    std::vector<uint32_t> mask(size_t(vocab / 32), ~0u);
    std::vector<float> tied(size_t(vocab), 1.0f);
    sampling::Options opt;
    opt.temperature = 0.7;
    opt.top_p = 0.8;
    opt.top_k = 100000;
    auto g = std::make_unique<CountingMaskGrammar>(mask);
    auto* raw = g.get();
    Constraint c(std::move(g), vocab, 248046, false);
    const int got = ChooseKeyed(c, tied, opt, 7, 1);
    const int want = MaskedKeyedDraw(tied, opt, mask, 7, 1);
    assert(got == want);
    assert(raw->fill_mask_calls == 1);
    assert(raw->accept_calls == 1);
  }

  // 3. Adversarial edge cases: ties at top_k boundary, legal_count == top_k - 1 / top_k / top_k + 1,
  //    temperature == 0, short mask, pad bits set, -inf logits, and nonfinite logits on illegal tokens.
  {
    const std::vector<int> vocabs{1, 7, 31, 32, 33, 64, 97};
    for (const int vocab : vocabs) {
      // Exact ties across legal and illegal tokens.
      std::vector<float> tied(size_t(vocab), 1.5f);
      std::vector<uint32_t> mask(size_t(vocab + 31) / 32, ~0u);
      // Set pad bits deliberately to confirm MaskedKeyedDraw ignores bits past logits.size().
      if (vocab > 2) mask[0] &= ~(1u << 1);
      for (const int tk : {0, 1, 2, 4, vocab - 1, vocab, vocab + 5}) {
        for (const double tp : {0.5, 0.8, 1.0}) {
          for (const double mp : {0.0, 0.05}) {
            sampling::Options opt;
            opt.temperature = 0.7;
            opt.top_k = tk;
            opt.top_p = tp;
            opt.min_p = mp;
            assert(MaskedKeyedDraw(tied, opt, mask, 777, uint64_t(tk)) ==
                   ReferenceMaskedKeyedDraw(tied, opt, mask, 777, uint64_t(tk)));
          }
        }
      }
      // temperature == 0 with MaskedKeyedDraw
      sampling::Options greedy_opt;
      greedy_opt.temperature = 0.0;
      greedy_opt.top_k = 4;
      assert(MaskedKeyedDraw(tied, greedy_opt, mask, 1, 0) ==
             ReferenceMaskedKeyedDraw(tied, greedy_opt, mask, 1, 0));
    }

    // H1 regressions: rank-order summation parity when legal_count <= top_k or top_k >= logits.size() with top_p < 1.
    {
      // Repro A: legal_count == top_k < logits.size().
      const std::vector<float> logits_a{-36.1f, -36.1f, 0.0f, 0.0f, -10.0f};
      const std::vector<uint32_t> mask_a{0b01111u};
      const sampling::Options opt_a{.temperature = 1.0, .top_k = 4, .top_p = 0.5};
      const int want_a = ReferenceMaskedKeyedDraw(logits_a, opt_a, mask_a, 1, 0);
      const int got_a = MaskedKeyedDraw(logits_a, opt_a, mask_a, 1, 0);
      assert(got_a == want_a);
      Constraint ca(std::make_unique<CountingMaskGrammar>(mask_a), 5, 3, false);
      assert(ChooseKeyed(ca, logits_a, opt_a, 1, 0) == want_a);

      // Repro B: top_k == logits.size() and top_k > logits.size(), all tokens legal.
      const std::vector<float> logits_b{-36.1f, -36.1f, 0.0f, 0.0f};
      const std::vector<uint32_t> mask_b{0b1111u};
      for (const int tk : {4, 5}) {
        const sampling::Options opt_b{.temperature = 1.0, .top_k = tk, .top_p = 0.5};
        const int want_b = ReferenceMaskedKeyedDraw(logits_b, opt_b, mask_b, 1, 0);
        const int free_b = sampling::FromLogits(logits_b, opt_b).KeyedSample(1, 0);
        const int masked_b = MaskedKeyedDraw(logits_b, opt_b, mask_b, 1, 0);
        Constraint cb(std::make_unique<CountingMaskGrammar>(mask_b), 4, 3, false);
        const int armed_b = ChooseKeyed(cb, logits_b, opt_b, 1, 0);
        assert(free_b == want_b && masked_b == want_b && armed_b == want_b);
      }
    }

    // Nonfinite logits on ILLEGAL tokens must still throw "nonfinite model logits" even with top_k > 0.
    for (const float bad_val : {qnan, pinf}) {
      for (const int tk : {0, 1, 4}) {
        std::vector<float> logits(64, 1.0f);
        logits[50] = bad_val;  // illegal token well after top_k heap fills
        std::vector<uint32_t> mask{0xFFFFFFFFu, 0x00000000u};  // tokens 32..63 illegal
        sampling::Options opt;
        opt.temperature = 0.7;
        opt.top_k = tk;
        opt.top_p = 0.8;
        bool threw = false;
        try { (void)MaskedKeyedDraw(logits, opt, mask, 1, 0); }
        catch (const std::invalid_argument& e) { threw = std::string(e.what()) == "nonfinite model logits"; }
        assert(threw);
      }
    }

    // Short mask (fewer words than (vocab+31)/32) and mixed -inf logits.
    std::vector<float> logits(64, 2.0f);
    logits[0] = ninf;
    logits[3] = 5.0f;
    std::vector<uint32_t> short_mask{0b1001u};  // only tokens 0 (-inf) and 3 (5.0) legal; words >= 1 missing
    sampling::Options opt;
    opt.temperature = 0.7;
    opt.top_k = 2;
    assert(MaskedKeyedDraw(logits, opt, short_mask, 5, 1) == 3);
    short_mask[0] = 0b0001u;  // only -inf token 0 legal
    assert(MaskedKeyedDraw(logits, opt, short_mask, 5, 1) == -1);
  }

  // 4. 20,000 randomized property trials across densities, ties, -inf, top_k/top_p/min_p/temperature, and ChooseKeyed.
  const int ks[] = {0, 1, 2, 3, 5, 8, 16, 32, 64, 80};
  const double ps[] = {0.1, 0.5, 0.8, 0.95, 1.0};
  const double ms[] = {0.0, 0.02, 0.1, 0.5};
  for (int trial = 0; trial < 20000; ++trial) {
    const int vocab = (trial % 7 == 0) ? 33 : 64;
    std::vector<float> logits(static_cast<size_t>(vocab));
    const bool quantized_ties = (trial % 5 == 0);
    for (int t = 0; t < vocab; ++t) {
      if (trial % 11 == 0 && (rng() % 4 == 0)) logits[size_t(t)] = ninf;
      else logits[size_t(t)] = quantized_ties ? float(int(rng() % 7) - 3) : normal(rng);
    }
    std::vector<uint32_t> mask(size_t(vocab + 31) / 32, 0u);
    const int mode = trial % 6;
    if (mode == 0) {
      std::fill(mask.begin(), mask.end(), ~0u);
    } else if (mode == 1) {
      const int one = int(rng() % uint64_t(vocab));
      mask[size_t(one) / 32] |= 1u << (one % 32);
    } else if (mode == 2) {
      // Exact legal_count near top_k
      const int target = int(rng() % 10);
      for (int j = 0; j < target; ++j) {
        const int idx = int(rng() % uint64_t(vocab));
        mask[size_t(idx) / 32] |= 1u << (idx % 32);
      }
    } else {
      const double density = std::uniform_real_distribution<double>(0.01, 1.0)(rng);
      for (int t = 0; t < vocab; ++t)
        if (std::uniform_real_distribution<double>(0, 1)(rng) < density) mask[size_t(t) / 32] |= 1u << (t % 32);
    }
    // Preserve unmasked pad bits on half of trials with vocab % 32 != 0.
    if (vocab % 32 != 0 && (trial & 1)) mask.back() |= ~((1u << (vocab % 32)) - 1u);

    sampling::Options opt;
    opt.temperature = (trial % 17 == 0) ? 0.0 : std::uniform_real_distribution<double>(0.1, 1.8)(rng);
    opt.top_k = ks[trial % 10];
    opt.top_p = ps[(trial / 10) % 5];
    opt.min_p = ms[(trial / 50) % 4];
    const uint64_t seed = rng(), pos = rng() % 50000;

    const int want = ReferenceMaskedKeyedDraw(logits, opt, mask, seed, pos);
    const int got = MaskedKeyedDraw(logits, opt, mask, seed, pos);
    assert(got == want);

    if (trial < 2000 && opt.temperature > 0 && want >= 0) {
      std::vector<uint32_t> clean_mask = mask;
      if (vocab % 32 != 0) clean_mask.back() &= (1u << (vocab % 32)) - 1u;
      auto g = std::make_unique<CountingMaskGrammar>(clean_mask);
      Constraint c(std::move(g), vocab, vocab - 1, false);
      const int chosen = ChooseKeyed(c, logits, opt, seed, pos);
      assert(chosen == want);
    }
  }
  std::puts("PASS: MaskedKeyedDraw and ChooseKeyed bit-exact parity across 20,000+ trials and edge cases");
}

std::string RealTokenizer() {
  if (const char* path = std::getenv("CRUCIBLE_TOKENIZER_JSON")) return path;
  const char* home = std::getenv("HOME");
  const std::string local = std::string(home ? home : "") + "/.cache/mtp-slot/ckpt305/tokenizer.json";
  return std::filesystem::exists(local) ? local : "";
}
void Real() {
  const std::string path = RealTokenizer();
  if (path.empty()) { std::puts("SKIP: real tokenizer (set CRUCIBLE_TOKENIZER_JSON)"); return; }
  auto vocab = LoadConstraintVocab(path, 248320, 248046);
  assert(ConstraintVocabRows(*vocab) == 248320);
  const char* schema = R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},)"
                       R"("required":["name","age"],"additionalProperties":false})";
  auto c = MakeConstraint(*vocab, {"json_schema", schema, false});
  // {"name": "Ada", "age": 36} as the checkpoint's tokenizer encodes it.
  for (const int id : {4754, 591, 763, 328, 92055, 487, 328, 416, 763, 220, 18, 21, 92}) assert(c->Accept(id));
  assert(!c->Allows(248044) && !c->Allows(248319) && !c->Allows(248045));
  assert(c->Accept(248046) && c->Terminated());
  // The call tags are text; the other added tokens and the pad rows are never legal.
  auto any = MakeConstraint(*vocab, {"structural_tag",
      R"({"type":"structural_tag","format":{"type":"tag","begin":"<tool_call>","content":{"type":"any_text"},"end":"</tool_call>"}})", false});
  assert(any->Allows(248058) && !any->Allows(248069) && !any->Allows(248319));
  std::vector<uint32_t> mask;
  c = MakeConstraint(*vocab, {"json_schema", schema, false});
  c->FillMask(mask);
  assert(mask.size() == 248320 / 32 && MaskAllows(mask, 4754) && !MaskAllows(mask, 248046));
  // Qwen merges the final space of the marker with the entire label in both cases.
  auto verdict = MakeConstraint(*vocab, {"structural_tag", kVerdict, true, true});
  assert(!verdict->Free() && !verdict->Allows(248044) && !verdict->Allows(248046));
  for (int id : {248069, 271, 9592, 793, 13, 198, 3635, 35, 14376, 25}) assert(verdict->Accept(id));
  const auto boundary = Mask(*verdict);
  assert(MaskAllows(boundary, 32009) && MaskAllows(boundary, 49125) && !MaskAllows(boundary, 248046));
  for (int id : {32009, 49125}) {
    assert(verdict->Accept(id) && !verdict->Allows(198) && verdict->Accept(248046));
    verdict->Rollback(2);
    assert(Mask(*verdict) == boundary);
  }
  std::puts("PASS: real tokenizer: recorded stream, verdict boundary, stop token, added tokens and pad rows");
}
std::string Hy4Tokenizer() {
  if (const char* path = std::getenv("CRUCIBLE_HY4_TOKENIZER_JSON")) return path;
  const char* home = std::getenv("HOME");
  const std::string local = std::string(home ? home : "") + "/.cache/hy4-server/hf/tokenizer.json";
  return std::filesystem::exists(local) ? local : "";
}
// Hy4-flash (tencent/Hy4-flash tokenizer.json): the call tags of server/hy4_structured.py are text in a grammar, the
// reasoning phase ends at </think:opensource>, and <|hy_end:opensource|> is the stop token.
void Hy4Real() {
  const std::string path = Hy4Tokenizer();
  if (path.empty()) { std::puts("SKIP: Hy4-flash tokenizer (set CRUCIBLE_HY4_TOKENIZER_JSON)"); return; }
  const ConstraintFamily family = Hy4ConstraintFamily();
  assert(family.rows == 120832 && family.stop == 120025 && family.think_end == 120030);
  auto vocab = LoadConstraintVocab(path, family);
  assert(ConstraintVocabRows(*vocab) == 120832);
  const char* spec = R"({"type":"structural_tag","format":{"type":"sequence","elements":[)"
                     R"({"type":"const_string","value":"<tool_calls:opensource><tool_call:opensource>read"},)"
                     R"({"type":"tag","begin":"<arg_key:opensource>x</arg_key:opensource><arg_value:opensource>",)"
                     R"("content":{"type":"any_text"},"end":"</arg_value:opensource>"},)"
                     R"({"type":"const_string","value":"</tool_call:opensource></tool_calls:opensource>"}]}})";
  auto c = MakeConstraint(*vocab, {"structural_tag", spec, true}, family.think_end);
  assert(c->Allows(120035) && c->Allows(87));  // the reasoning phase: no mask
  assert(c->Accept(87) && c->Accept(120030));  // </think:opensource> arms the grammar
  assert(!c->Allows(87) && !c->Allows(120029) && !c->Allows(120025));
  for (const int id : {120035, 120033, 1629, 120040, 87, 120041, 120042, 816, 120043, 120034, 120036})
    assert(c->Accept(id));
  assert(c->Accept(120025) && c->Terminated());
  // The Qwen form of the loader keeps only the Qwen call tags: the Hy4 block tag is never legal there.
  auto qwen = LoadConstraintVocab(path, 120832, 120025);
  auto old = MakeConstraint(*qwen, {"structural_tag", spec, false});
  assert(!old->Allows(120035));
  std::puts("PASS: Hy4-flash tokenizer: call tags are text, </think:opensource> arms, <|hy_end|> stops");
}

long ReadRssAnonKiB(pid_t pid) {
  std::ifstream in("/proc/" + std::to_string(pid) + "/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("RssAnon:", 0) == 0) {
      long kb = -1;
      if (std::sscanf(line.c_str(), "RssAnon: %ld", &kb) == 1) return kb;
    }
  }
  return -1;
}

std::vector<pid_t> ListChildPids() {
  std::vector<pid_t> pids;
  for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
    std::ifstream in(entry.path() / "children");
    long pid = -1;
    while (in >> pid) {
      if (pid > 0) pids.push_back(pid_t(pid));
    }
  }
  return pids;
}

pid_t FindSpawnedChildPid(const std::vector<pid_t>& before) {
  for (const pid_t pid : ListChildPids()) {
    if (std::find(before.begin(), before.end(), pid) == before.end()) return pid;
  }
  return -1;
}

std::string BigToolsSchema(int n_tools) {
  std::ostringstream os;
  os << R"({"type":"object","additionalProperties":false,"required":["calls"],"properties":{"calls":{"type":"array","items":{"anyOf":[)";
  for (int i = 0; i < n_tools; ++i) {
    if (i) os << ",";
    os << R"({"type":"object","additionalProperties":false,"required":["name","arguments"],"properties":{"name":{"const":"tool_)"
       << i
       << R"("},"arguments":{"type":"object","additionalProperties":false,"required":["path","line"],"properties":{"path":{"type":"string"},"line":{"type":"integer"},"flag":{"type":"boolean"},"mode":{"type":"string","enum":["a","b","c","d"]}}}}})";
  }
  os << "]}}}}";
  return os.str();
}

// Compiling a large grammar must release transient serialized buffers in both the helper and parent processes
// rather than pinning tens of MiB of glibc high-water heap in RssAnon.
void HelperAndParentHeapReclaimed() {
  constexpr int kVocab = 248320;
  std::vector<std::string> tokens(kVocab);
  for (int i = 0; i < 128; ++i) tokens[i] = std::string(1, char(i));
  for (int i = 128; i < kVocab; ++i) tokens[i] = "tok_" + std::to_string(i);
  tokens[kVocab - 1] = "<|im_end|>";
  auto vocab = MakeConstraintVocab(tokens, kVocab - 1);
  tokens.clear();
  tokens.shrink_to_fit();

  const auto before_children = ListChildPids();
  const char* small = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})";
  auto c_small = MakeConstraint(*vocab, {"json_schema", small, false});
  assert(c_small->Allows(int('{')));
  const pid_t helper_pid = FindSpawnedChildPid(before_children);
  assert(helper_pid > 0);
  const long parent_before = ReadRssAnonKiB(getpid());
  const long helper_before = ReadRssAnonKiB(helper_pid);

  auto c_big = MakeConstraint(*vocab, {"json_schema", BigToolsSchema(23), false});
  assert(c_big->Allows(int('{')) && !c_big->Allows(kVocab - 1));
  const long parent_after = ReadRssAnonKiB(getpid());
  long helper_after = ReadRssAnonKiB(helper_pid);

#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
  bool has_asan = false;
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
  has_asan = true;
#endif
#endif
  if (!has_asan && parent_before > 0 && helper_before > 0 && parent_after > 0 && helper_after > 0) {
    // The helper trims right after WriteAll returns; wait briefly so heavy CPU load cannot race /proc.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (double(helper_after - helper_before) / 1024.0 >= 4.0 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      helper_after = ReadRssAnonKiB(helper_pid);
    }
    const double parent_delta_mib = double(parent_after - parent_before) / 1024.0;
    const double helper_delta_mib = double(helper_after - helper_before) / 1024.0;
    if (helper_delta_mib >= 4.0 || parent_delta_mib >= 25.0) {
      std::fprintf(stderr, "FAIL: heap retained after 23-tool compile: helper_delta=%.2f MiB, parent_delta=%.2f MiB\n",
                   helper_delta_mib, parent_delta_mib);
      std::abort();
    }
  }
#endif
  std::puts("PASS: helper and parent release transient grammar compile heap");
}
}  // namespace

// A grammar that takes each token until the stop token 2.
class EndsOnStop final : public GrammarState {
 public:
  bool Accept(int token) override {
    if (Terminated()) return false;
    tokens_.push_back(token);
    return true;
  }
  void Rollback(int tokens) override { tokens_.resize(tokens_.size() - size_t(tokens)); }
  void FillMask(std::span<uint32_t> words) override { std::fill(words.begin(), words.end(), ~0u); }
  bool Terminated() const override { return !tokens_.empty() && tokens_.back() == 2; }

 private:
  std::vector<int> tokens_;
};

void ImplicitThoughtBounds() {
  static constexpr int kVocab = 100, kStopId = 2, kText = 5, kCall = 9, kThinkOpen = 34, kThinkClose = 35;
  const auto open = [](int think_end, int think_start) {
    auto c = std::make_unique<Constraint>(std::make_unique<EndsOnStop>(), kVocab, kStopId, true, think_end, think_start);
    c->OnlyCalls(kCall, [] { return std::make_unique<EndsOnStop>(); });
    return c;
  };
  const auto agrees = [](Constraint& c) {
    const auto mask = Mask(c);
    assert(mask.size() == 4 && mask.back() >> (kVocab % 32) == 0);
    for (int t = 0; t < kVocab; ++t) assert(MaskAllows(mask, t) == c.Allows(t));
  };
  // A think token outside the vocabulary has no bit in the mask.
  for (const int outside : {-1, kVocab, 4096}) {
    auto in_call = open(outside, -1);
    assert(in_call->Accept(kCall));
    agrees(*in_call);
    auto in_prose = open(kThinkClose, outside);
    assert(in_prose->Accept(outside < 0 ? kThinkClose : kText) && in_prose->Armed());
    agrees(*in_prose);
  }
  // The stop token ends a reply also in a thought: nothing is legal after it, not even the think end.
  auto c = open(kThinkClose, kThinkOpen);
  for (const int id : {kThinkOpen, kCall, kText, kStopId}) assert(c->Accept(id));
  assert(c->Terminated() && !c->Accept(kThinkClose));
  agrees(*c);
  c->Rollback(1);
  assert(!c->Terminated() && c->Allows(kThinkClose));
  std::puts("PASS: an implicit constraint keeps think tokens in the vocabulary, and the stop token ends a thought call");
}

// A request line can hold implicit and require_answer together. The mask, Allows, Accept and the draft walk then refuse
// the same tokens: a masked choice cannot take the call start in a thought, so an unmasked choice must not take it.
void ImplicitCallsWithRequiredAnswer() {
  static constexpr int kVocab = 100, kStopId = 2, kText = 5, kCall = 9, kThinkOpen = 34, kThinkClose = 35;
  auto text = std::make_shared<std::vector<uint32_t>>((kVocab + 31) / 32, 0u);
  (*text)[kText / 32] |= 1u << (kText % 32);
  const auto open = [&](int think_start) {
    auto c = std::make_unique<Constraint>(std::make_unique<EndsOnStop>(), kVocab, kStopId, true, kThinkClose, think_start,
                                          0, text);
    c->OnlyCalls(kCall, [] { return std::make_unique<EndsOnStop>(); });
    return c;
  };
  const auto agrees = [](Constraint& c) {
    const auto mask = Mask(c);
    for (int t = 0; t < kVocab; ++t) {
      const bool legal = MaskAllows(mask, t);
      assert(c.Allows(t) == legal && c.WalkDrafts(std::vector<int>{t}) == int(legal));
    }
  };
  auto c = open(-1);
  agrees(*c);
  assert(!c->Accept(kCall) && !c->Armed() && c->counts.tokens == 0);
  for (const int id : {kText, kThinkClose, kText}) {
    assert(c->Accept(id));
    agrees(*c);
  }
  auto pending = open(kThinkOpen);
  assert(pending->Accept(kThinkOpen));
  agrees(*pending);
  std::puts("PASS: a required answer refuses the call start of an implicit constraint in each phase");
}

// The grammar of an implicit constraint can have no calls. The mask and Allows hold each token of the thought, so Accept
// must take the call start as text. A refusal leaves no token at a row that wants the call start, and the request ends.
void ImplicitGrammarWithoutCalls() {
  static constexpr int kVocab = 100, kStopId = 2, kText = 5, kCall = 9, kThinkOpen = 34, kThinkClose = 35;
  const auto grammar = [] { return std::make_unique<CountingMaskGrammar>(std::vector<uint32_t>{1u << kText, 0u, 0u, 0u}); };
  Constraint c(grammar(), kVocab, kStopId, true, kThinkClose, kThinkOpen);
  c.OnlyCalls(kCall, grammar);
  assert(c.Accept(kThinkOpen) && c.Free());
  std::vector<float> row(kVocab, 0.f);
  row[kCall] = 9.f;
  assert(ChooseGreedy(c, kCall, [&] { return std::span<const float>(row); }) == kCall && !c.DeadEnd());
  assert(c.Free() && c.counts.tokens == 0);
  for (const int id : {kText, kCall, kThinkClose}) assert(c.Allows(id) && c.WalkDrafts(std::vector<int>{id}) == 1);
  c.Rollback(1);
  assert(c.Free() && c.Accept(kThinkClose) && c.Armed() && !c.Allows(kCall) && c.Allows(kText));
  std::puts("PASS: a thought holds the call start as text when the grammar has no calls");
}

// CRU-H8: LoadConstraintVocab and LoadTekkenConstraintVocab must open with O_NONBLOCK, verify S_ISREG,
// follow valid Hugging Face snapshot symlinks, and enforce the 64 MiB byte cap without hanging or OOM.
void BoundedTokenizerFileReads() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("crucible_constraint_io_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);

  const std::string bpe_json = R"({"model":{"vocab":{"a":0,"<|end|>":1}},"added_tokens":[{"id":1,"content":"<|end|>"}]})";
  const std::string tekken_json =
      R"({"config":{"default_num_special_tokens":3},"special_tokens":[{"rank":2,"token_str":"</s>"}],)"
      R"("vocab":[{"rank":0,"token_bytes":"YQ=="}]})";

  // 1. Valid regular file and symlink (HF snapshot layout) both load cleanly.
  const fs::path bpe_file = dir / "tokenizer.json";
  const fs::path bpe_link = dir / "tokenizer_link.json";
  { std::ofstream out(bpe_file, std::ios::binary); out << bpe_json; }
  fs::create_symlink(bpe_file, bpe_link);
  assert(ConstraintVocabRows(*LoadConstraintVocab(bpe_file.string(), 4, 1)) == 4);
  assert(ConstraintVocabRows(*LoadConstraintVocab(bpe_link.string(), 4, 1)) == 4);

  const fs::path tek_file = dir / "tekken.json";
  const fs::path tek_link = dir / "tekken_link.json";
  { std::ofstream out(tek_file, std::ios::binary); out << tekken_json; }
  fs::create_symlink(tek_file, tek_link);
  assert(ConstraintVocabRows(*LoadTekkenConstraintVocab(tek_file.string(), 4, 2, {})) == 4);
  assert(ConstraintVocabRows(*LoadTekkenConstraintVocab(tek_link.string(), 4, 2, {})) == 4);

  const auto expect_refused = [](auto fn, std::string_view needle) {
    ::alarm(2);
    bool threw = false;
    std::string what;
    try {
      (void)fn();
    } catch (const ConstraintError& e) {
      threw = true;
      what = e.what();
    }
    ::alarm(0);
    assert(threw && what.find(needle) != std::string::npos);
  };

  // 2. FIFO, symlink to FIFO, directory, and /dev/zero must fail immediately without hanging.
  const fs::path fifo = dir / "tok.fifo";
  assert(::mkfifo(fifo.c_str(), 0600) == 0);
  const fs::path fifo_link = dir / "tok_fifo_link.json";
  fs::create_symlink(fifo, fifo_link);
  for (const fs::path& bad : {fifo, fifo_link, dir, fs::path("/dev/zero")}) {
    expect_refused([&] { return LoadConstraintVocab(bad.string(), 4, 1); }, "not a regular file");
    expect_refused([&] { return LoadTekkenConstraintVocab(bad.string(), 4, 2, {}); }, "not a regular file");
  }

  // 3. Valid JSON padded past 64 MiB must be rejected before parsing.
  constexpr size_t kLimit = size_t(64) << 20;
  const std::string pad(1 << 20, ' ');
  auto write_oversize = [&](const fs::path& path, const std::string& head) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << head;
    size_t rem = (kLimit + 1) - head.size();
    while (rem > 0) {
      const size_t n = std::min(rem, pad.size());
      out.write(pad.data(), std::streamsize(n));
      rem -= n;
    }
    assert(out.good());
  };
  const fs::path big_bpe = dir / "big_tokenizer.json";
  write_oversize(big_bpe, bpe_json);
  expect_refused([&] { return LoadConstraintVocab(big_bpe.string(), 4, 1); }, "64 MiB");
  fs::remove(big_bpe);

  const fs::path big_tek = dir / "big_tekken.json";
  write_oversize(big_tek, tekken_json);
  expect_refused([&] { return LoadTekkenConstraintVocab(big_tek.string(), 4, 2, {}); }, "64 MiB");
  fs::remove(big_tek);

  fs::remove_all(dir);
  std::puts("PASS: constraint vocab loaders reject FIFOs, non-regular files, and >64 MiB files immediately");
}

// Qwen/Qwen4-35B-A3B-FP8 and deepseek_v41 ship tokenizer.json only in tokenizer-compat/.
void TokenizerInCompatFolder() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("crucible_constraint_compat_" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir / "tokenizer-compat");
  const fs::path top = dir / "tokenizer.json", compat = dir / "tokenizer-compat" / "tokenizer.json";
  const auto load = [&](int rows) { return LoadConstraintVocab(FindTokenizerJson(dir.string()), rows, 1); };
  const auto refused = [&](std::string_view needle) {
    std::string what;
    ::alarm(2);
    try {
      (void)load(4);
    } catch (const ConstraintError& e) {
      what = e.what();
    }
    ::alarm(0);
    return what.find(needle) != std::string::npos;
  };

  assert(FindTokenizerJson(dir.string()).empty());
  assert(refused("does not open"));

  { std::ofstream(compat, std::ios::binary) << R"({"model":{"vocab":{"a":0,"<|end|>":1}}})"; }
  assert(FindTokenizerJson(dir.string()) == compat.string());
  assert(ConstraintVocabRows(*load(4)) == 4);

  // The file at the top of the folder wins. A broken one is refused, not replaced by the other copy.
  { std::ofstream(top, std::ios::binary) << "{}"; }
  assert(FindTokenizerJson(dir.string()) == top.string());
  assert(refused("no model vocabulary"));
  fs::remove(top);
  assert(::mkfifo(top.c_str(), 0600) == 0);
  assert(FindTokenizerJson(dir.string()) == top.string());
  assert(refused("not a regular file"));

  fs::remove_all(dir);
  std::puts("PASS: the constraint vocabulary loads from tokenizer-compat/tokenizer.json");
}

int main() {
  BoundedTokenizerFileReads();
  TokenizerInCompatFolder();
  assert(ConstraintLibraryVersion() == "xgrammar 0.2.9 crucible-1");
  auto vocab = MakeConstraintVocab(CharTokens(), kStop);
  assert(ConstraintVocabRows(*vocab) == 100);
  Stream(*vocab);
  Refused(*vocab);
  Walk(*vocab);
  ControlCharacters(*vocab);
  Thinking(*vocab);
  JsonObject(*vocab);
  StructuralTag(*vocab);
  TriggeredSuffix();
  VerdictDrafts(*vocab);
  Errors(*vocab);
  Cache(*vocab);
  Argmax();
  Greedy(*vocab);
  StopDraft(*vocab);
  PenaltyMask(*vocab);
  PenaltySpan(*vocab);
  LazyDraw();
  ChooseKeyedFiltered(*vocab);
  MaskedKeyedDrawBitExactProperty();
  Real();
  Hy4Real();
  HelperAndParentHeapReclaimed();
  ImplicitThoughtBounds();
  ImplicitCallsWithRequiredAnswer();
  ImplicitGrammarWithoutCalls();
  // High #1: Constraint with think_min_token > 0 masks control tokens < think_min_token (except think_end) during kInThink.
  {
    struct AcceptAny final : GrammarState {
      bool Accept(int) override { return true; }
      void Rollback(int) override {}
      void FillMask(std::span<uint32_t> words) override { std::fill(words.begin(), words.end(), ~0u); }
      bool Terminated() const override { return false; }
    };
    Constraint c(std::make_unique<AcceptAny>(), 128, 2, true, 35, 34, 64);
    assert(!c.Armed() && !c.Free());
    assert(c.Accept(34));
    assert(!c.Armed() && !c.Free());
    for (int bad : {0, 2, 9, 10, 32, 34, 63}) {
      assert(!c.Allows(bad) && !c.Accept(bad));
    }
    std::vector<uint32_t> mask;
    c.FillMask(mask);
    for (int bad : {0, 2, 9, 10, 32, 34, 63}) assert(!MaskAllows(mask, bad));
    assert(MaskAllows(mask, 35) && MaskAllows(mask, 64) && MaskAllows(mask, 127));
    assert(c.Accept(64) && c.Accept(35) && c.Armed());
  }
  std::puts("PASS: constraint");
}
