// The call grammars that the server adds for tools without a strict schema and tool_choice auto, compiled by the grammar
// library of the engine. A Rust test pins tests/data/nemochonk_tool_grammar to the builder
// (rust/crucible-server/src/structured/nemochonk.rs), so these are the specs of the serve path.
#include "../../engine/ffi/nemochonk_backend.h"
#include "../../engine/runtime/constraint_vocab.h"
#include "../../engine/runtime/constraint_forced.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>
using namespace crucible;
using nemochonk::kArgs, nemochonk::kEos, nemochonk::kThinkEnd, nemochonk::kThinkStart, nemochonk::kToolCalls;

namespace {
constexpr int kControls = 64, kRows = kControls + 256 + 8;
// Tokens of more than one byte: a mask must refuse each one that breaks the string in its middle.
const std::vector<std::string> kPieces = {";\n\n", "\n", "\"}", " \"S", "\\n", "\\\"", "{\"", "\": \""};

std::string Base64(std::string_view bytes) {
  static constexpr char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < bytes.size(); i += 3) {
    uint32_t group = 0;
    for (size_t k = 0; k < 3; ++k) group = group << 8 | (i + k < bytes.size() ? uint8_t(bytes[i + k]) : 0);
    for (size_t k = 0; k < 4; ++k) out += k <= bytes.size() - i ? kAlphabet[group >> (18 - 6 * k) & 63] : '=';
  }
  return out;
}

// A Tekken v15 vocabulary with the control tokens of NemoChonk, each byte, and kPieces.
std::shared_ptr<ConstraintVocab> Vocabulary() {
  const auto path = std::filesystem::temp_directory_path() / ("nemochonk_tool_grammar_" + std::to_string(getpid()) + ".json");
  {
    std::ofstream out(path);
    out << R"({"config":{"version":"v15","default_vocab_size":)" << kRows << R"(,"default_num_special_tokens":)" << kControls
        << R"(},"special_tokens":[)";
    for (int i = 0; i < kControls; ++i) {
      const char* text = i == kEos ? "</s>" : i == kToolCalls ? "[TOOL_CALLS]" : i == kArgs ? "[ARGS]"
                         : i == kThinkStart ? "[THINK]" : i == kThinkEnd ? "[/THINK]" : "<sp>";
      const bool control = i != kThinkStart && i != kThinkEnd;
      out << (i ? "," : "") << R"({"rank":)" << i << R"(,"token_str":")" << text << R"(","is_control":)"
          << (control ? "true" : "false") << "}";
    }
    out << R"(],"vocab":[)";
    for (int rank = 0; rank < kRows - kControls; ++rank) {
      const std::string bytes = rank < 256 ? std::string(1, char(rank)) : kPieces[size_t(rank - 256)];
      out << (rank ? "," : "") << R"({"rank":)" << rank << R"(,"token_bytes":")" << Base64(bytes) << R"("})";
    }
    out << "]}";
  }
  auto vocab = LoadTekkenConstraintVocab(path.string(), kRows, kEos, {kToolCalls, kArgs});
  std::filesystem::remove(path);
  return vocab;
}

std::string Spec(const std::string& name) {
  std::ifstream in(std::string(CRUCIBLE_REPO_ROOT) + "/tests/data/nemochonk_tool_grammar/" + name + ".json");
  std::stringstream text;
  text << in.rdbuf();
  assert(in && !text.str().empty());
  return text.str();
}

int Byte(char c) { return kControls + int(static_cast<unsigned char>(c)); }

// The output of a model: text, with the names of the control tokens.
std::vector<int> Tokens(std::string_view text) {
  static const std::vector<std::pair<std::string_view, int>> kNames = {
      {"[TOOL_CALLS]", kToolCalls}, {"[ARGS]", kArgs}, {"[THINK]", kThinkStart}, {"[/THINK]", kThinkEnd}, {"</s>", kEos}};
  std::vector<int> ids;
  while (!text.empty()) {
    bool control = false;
    for (const auto& [name, id] : kNames)
      if (text.starts_with(name)) {
        ids.push_back(id);
        text.remove_prefix(name.size());
        control = true;
        break;
      }
    if (control) continue;
    ids.push_back(Byte(text[0]));
    text.remove_prefix(1);
  }
  return ids;
}

struct Grammar {
  std::shared_ptr<ConstraintVocab> vocab;
  std::string spec;
  std::shared_ptr<Constraint> Open(bool reasoning, bool implicit = true) const {
    return MakeConstraint(*vocab, {"structural_tag", spec, reasoning, false, implicit}, kThinkEnd, kThinkStart);
  }
};

// The number of tokens before the first refusal. Allows, the mask and Accept must agree on each token.
size_t Legal(Constraint& c, const std::vector<int>& ids) {
  std::vector<uint32_t> mask;
  for (size_t i = 0; i < ids.size(); ++i) {
    c.FillMask(mask);
    const bool legal = c.Allows(ids[i]);
    assert(legal == MaskAllows(mask, ids[i]));
    if (c.Accept(ids[i]) != legal) assert(false);
    if (!legal) return i;
  }
  return ids.size();
}

void Accepts(const Grammar& g, std::string_view text, bool reasoning = true) {
  auto c = g.Open(reasoning);
  const auto ids = Tokens(text);
  if (const size_t legal = Legal(*c, ids); legal != ids.size()) {
    std::fprintf(stderr, "refused token %zu of a valid reply: %s\n", legal, std::string(text).c_str());
    assert(false);
  }
}

// The grammar takes "good" and refuses the first token of "bad" after it.
void Refuses(const Grammar& g, std::string_view good, std::string_view bad, bool reasoning = true) {
  auto c = g.Open(reasoning);
  assert(Legal(*c, Tokens(good)) == Tokens(good).size());
  assert(Legal(*c, Tokens(bad)) == 0);
}

// Regression: thinking, prose, and a call whose code has raw line feeds and quotes.
constexpr std::string_view kThought = "[THINK]The user wants the worker back. I check \"docker ps\" first.\n[/THINK]";
constexpr std::string_view kProse = "I'll recreate the worker and check the service.\n\n";
constexpr std::string_view kCall = "[TOOL_CALLS]codemode[ARGS]{\"code\": \"const command = `docker ps`;";

void TestTheMalformedCall(const Grammar& g) {
  const std::string before = std::string(kThought) + std::string(kProse) + std::string(kCall);
  Accepts(g, before + R"(\n\nconst result = await tools.bash({command}); return result.exit_code === 0 ? )"
                      R"(\"Service deployment is healthy\" : \"Service deployment failed\";"}</s>)");
  Refuses(g, before, "\n");
  auto c = g.Open(true);
  assert(Legal(*c, Tokens(before)) == Tokens(before).size());
  for (const std::string piece : {";\n\n", "\n"}) {
    const auto at = std::find(kPieces.begin(), kPieces.end(), piece) - kPieces.begin();
    assert(!c->Allows(kControls + 256 + int(at)));
  }
  // A quote ends the string. The text of the code cannot follow it.
  Refuses(g, before + "\\n return ok ? \"", "S");
  Refuses(g, before + "\\n return ok ? \" ", ":");
}

// A model that writes the malformed call, and that escapes a character only when the grammar refuses it.
void TestTheReplyStaysJson(const Grammar& g) {
  auto c = g.Open(true);
  const std::string before = std::string(kThought) + std::string(kProse) + std::string(kCall);
  std::vector<int> out;
  const auto write = [&](int want, int second) {
    std::vector<float> logits(kRows, -10.f);
    logits[size_t(want)] = 30.f;
    logits[size_t(second)] = 20.f;
    out.push_back(ChooseGreedy(*c, want, [&] { return logits; }));
    return out.back() == want;
  };
  for (const int id : Tokens(before + "\n\nconst ok = 1;\"}</s>")) {
    const bool refused = !write(id, Byte('\\'));
    if (refused && !write(Byte('n'), Byte('"'))) assert(false);
  }
  assert(c->Terminated() && c->counts.refusals == 2);
  assert(out == Tokens(before + R"(\n\nconst ok = 1;"}</s>)"));
}

void TestTheCallSyntax(const Grammar& g) {
  const std::string call = "[TOOL_CALLS]codemode[ARGS]{\"code\":\"1\"}";
  Refuses(g, "[THINK]a[/THINK]Text ", "[ARGS]");
  Refuses(g, "[TOOL_CALLS]", "bogus[ARGS]{}");
  Refuses(g, "[TOOL_CALLS]", "[ARGS]{}");
  Refuses(g, "[TOOL_CALLS]codemode", "2[ARGS]{}");
  Refuses(g, "[TOOL_CALLS]codemode", "{\"code\"");
  Refuses(g, "[TOOL_CALLS]codemode[ARGS]", "[1]");
  Refuses(g, "[TOOL_CALLS]codemode[ARGS]{\"code\":\"1\"", "</s>");
  Refuses(g, call, " and more text");
  Refuses(g, call, "}");
  for (const bool reasoning : {false, true}) {
    Accepts(g, "Plain prose with [ and { and \"quotes\"\n\n</s>", reasoning);
    Accepts(g, call + "</s>", reasoning);
    Accepts(g, "Text first. " + call + "[TOOL_CALLS]ls[ARGS]{}</s>", reasoning);
  }
}

// The grammar holds only the calls. A thought is free, also its control tokens.
void TestAThoughtIsFree(const Grammar& g) {
  auto c = g.Open(true);
  assert(!c->Free() && Legal(*c, Tokens("[THINK]I run it.[ARGS][THINK]")) == Tokens("[THINK]I run it.[ARGS][THINK]").size());
  assert(c->Free() && !c->Armed() && c->counts.tokens == 0);
  Accepts(g, "[THINK]a</s>");
  // The model can think again until it starts a call.
  Accepts(g, "Text [THINK]b[/THINK]more [THINK]c[/THINK][TOOL_CALLS]ls[ARGS]{}</s>");
  Accepts(g, "Text [THINK]b[/THINK]</s>", false);
  Refuses(g, "[TOOL_CALLS]ls[ARGS]{}", "[THINK]");
  Refuses(g, "[TOOL_CALLS]ls", "[THINK]");
  Refuses(g, "Text", "[/THINK]");
}

// The reply parser reads a call in an open thought as a call, unless the thought closes after it.
void TestACallInAThought(const Grammar& g) {
  const std::string call = "[TOOL_CALLS]codemode[ARGS]{\"code\": \"";
  for (const std::string closed : {"a\"}", "a", ""}) {
    Accepts(g, "[THINK]Maybe " + call + closed + "[/THINK]No. " + call + "b\"}</s>");
    Accepts(g, "[THINK]Maybe " + call + closed + "[/THINK][THINK]Or [TOOL_CALLS][/THINK]Done.</s>");
  }
  Accepts(g, "[THINK]I run it." + call + "a\"}</s>");
  Refuses(g, "[THINK]" + call, "\n");
  Refuses(g, "[THINK]" + call, "</s>");
  Refuses(g, "[THINK]" + call + "a\"}", " and");
  Refuses(g, "[THINK]" + call + "a\"}</s>", "[/THINK]");
  auto c = g.Open(true);
  assert(Legal(*c, Tokens("[THINK]I run it." + call + "a\"}</s>")) > 0 && c->Terminated());
  // A constraint that the client asked for keeps the call out of the thought.
  auto asked = g.Open(true, false);
  assert(Legal(*asked, Tokens("[THINK]I run it.")) == Tokens("[THINK]I run it.").size() && !asked->Free());
  for (const int id : {kToolCalls, kArgs, kThinkStart, kEos}) assert(!asked->Allows(id));
  assert(Legal(*asked, Tokens("[/THINK]Text ")) == Tokens("[/THINK]Text ").size() && !asked->Allows(kThinkStart));
}

// Compare the production Tekken sentinel mask and the target draw at each call boundary.
void TestForcedCall(const Grammar& g) {
  const auto ids = Tokens("[TOOL_CALLS]codemode[ARGS]{}[TOOL_CALLS]ls[ARGS]{}</s>");
  for (double temperature : {0., .75}) {
    auto full = g.Open(false, false), compact = g.Open(false, false);
    sampling::Options o;
    o.temperature = temperature;
    o.top_k = 5;
    o.seed = 720;
    o.presence_penalty = 1.5;
    sampling::PenaltyHistory h({}, 0, kRows);
    bool forced_args = false;
    for (size_t i = 0; i < ids.size(); ++i) {
      std::vector<int> drafts;
      auto plan = PlanConstraint(*compact, drafts, 7, {});
      assert(compact->counts.tokens == full->counts.tokens);
      auto& row = plan.front();
      assert(MaskAllows(row.mask, ids[i]));
      forced_args |= ids[i] == kArgs && row.Forced();
      std::vector<float> logits(kRows, -50.f);
      logits[ids[i]] = 8.f;
      for (int id : row.ids) row.values.push_back(logits[id]);
      const int expected = ChoosePenalized(*full, logits, o, h, i);
      const auto actual = DrawLegal(row, o, h, i);
      assert(expected == ids[i] && actual == expected && compact->Accept(*actual));
      h.Add(expected);
    }
    assert(forced_args && compact->Terminated() && full->Terminated());
  }
}

// Speculative decoding takes tokens back. In each order of phases, a rollback gives the masks of that place again.
void TestRollbackInAnyOrder(const Grammar& g) {
  std::mt19937 random(20261226);
  long back = 0;
  int seen[kControls] = {};
  for (int walk = 0; walk < 400; ++walk) {
    auto c = g.Open(walk % 4 != 0);
    std::vector<std::pair<std::vector<uint32_t>, long>> at;  // the mask and the counter before each token
    std::vector<uint32_t> mask;
    for (int step = 0; step < 60; ++step) {
      c->FillMask(mask);
      at.emplace_back(mask, c->counts.tokens);
      std::vector<int> legal, controls;
      for (int t = 0; t < kRows; ++t)
        if (MaskAllows(mask, t)) {
          legal.push_back(t);
          if (t == kToolCalls || t == kArgs || t == kThinkStart || t == kThinkEnd) controls.push_back(t);
        }
      if (legal.empty()) break;
      const auto& from = !controls.empty() && random() % 2 ? controls : legal;
      const int token = from[random() % from.size()];
      assert(c->Allows(token) && c->Accept(token));
      if (token < kControls) ++seen[token];
      if (random() % 3 == 0) {
        const int n = 1 + int(random() % std::min<size_t>(at.size(), 12));
        c->Rollback(n);
        at.resize(at.size() - size_t(n) + 1);
        c->FillMask(mask);
        assert(mask == at.back().first && c->counts.tokens == at.back().second);
        at.pop_back();
        back += n;
      }
    }
  }
  assert(back > 1000 && seen[kToolCalls] > 100 && seen[kArgs] > 10 && seen[kThinkStart] > 100 && seen[kThinkEnd] > 100);
}

// The schema of a loose tool is advice. Each JSON object is a legal argument, whatever the schema says.
void TestLooseArguments(const Grammar& g) {
  for (const char* arguments :
       {"{}", R"({"other": 1})", R"({"code": null, "x": [1, -2.5e+10, {"y": {}}, [], true, "\u00e9\\\/\t"]})",
        "{\n  \"code\": \"a\",\n  \"more\": [\n    1\n  ]\n}", "{ \"\" : \"caf\xc3\xa9 \xf0\x9f\x9a\x80\" }"})
    Accepts(g, std::string("[TOOL_CALLS]codemode[ARGS]") + arguments + "</s>");
}

// Tekken enables the XGrammar compiler cache in the helper. Check each UTF-8 byte on the first
// compile and when Crucible opens the compiled grammar again.
void TestCachedEnum(ConstraintVocab& vocab) {
  const ConstraintSpec spec{"json_schema", R"({"enum":["éclair"]})"};
  const auto ids = Tokens(R"("éclair"</s>)");
  for (int hit : {0, 1}) {
    auto c = MakeConstraint(vocab, spec, kThinkEnd, kThinkStart);
    assert(c->counts.cache_hit == hit);
    assert(Legal(*c, ids) == ids.size() && c->Terminated());
  }
}

void TestAStrictToolKeepsItsSchema(const Grammar& g) {
  Accepts(g, "[TOOL_CALLS]read[ARGS]{\"path\": \"a.py\", \"limit\": 3}[TOOL_CALLS]ls[ARGS]{\"any\": [1]}</s>");
  Refuses(g, "[TOOL_CALLS]read[ARGS]{\"path\": ", "3");
  Refuses(g, "[TOOL_CALLS]read[ARGS]{", "}");
  Refuses(g, "[TOOL_CALLS]ls[ARGS]{}[TOOL_CALLS]read[ARGS]{", "}");
}

// The names add little to the grammar. Without the shared JSON object, 64 tools hold 64 times the memory of one.
void TestManyToolsAreCheap(const std::string& two, const std::string& many) {
  size_t bytes[2] = {};
  for (int i = 0; i < 2; ++i) {
    Grammar g{Vocabulary(), i ? many : two};
    const auto c = g.Open(true);
    bytes[i] = ConstraintCacheBytes(*g.vocab);
    std::printf("%s tools: compile_us=%.0f bytes=%zu\n", i ? "64" : "2", c->counts.compile_us, bytes[i]);
  }
  assert(bytes[1] < 4 * bytes[0]);
}
}  // namespace

int main() {
  const auto vocab = Vocabulary();
  TestCachedEnum(*vocab);
  const Grammar loose{vocab, Spec("loose")}, mixed{vocab, Spec("mixed")}, one_call{vocab, Spec("one_call")};
  for (const Grammar* g : {&loose, &mixed, &one_call}) {
    TestTheMalformedCall(*g);
    TestTheReplyStaysJson(*g);
    TestLooseArguments(*g);
    TestAThoughtIsFree(*g);
    TestACallInAThought(*g);
    TestRollbackInAnyOrder(*g);
  }
  TestForcedCall(loose);
  TestTheCallSyntax(loose);
  TestTheCallSyntax(mixed);
  TestAStrictToolKeepsItsSchema(mixed);
  Refuses(one_call, "[TOOL_CALLS]codemode[ARGS]{}", "[TOOL_CALLS]ls[ARGS]{}");
  Accepts({vocab, Spec("loose_64")}, "[TOOL_CALLS]tool_63[ARGS]{\"a\": 1}[TOOL_CALLS]tool_6[ARGS]{}</s>");
  TestManyToolsAreCheap(Spec("loose"), Spec("loose_64"));
  std::puts("nemochonk tool grammar: ok");
}
