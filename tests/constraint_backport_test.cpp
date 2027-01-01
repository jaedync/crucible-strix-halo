// Upstream XGrammar changes that Crucible applies as patches (third_party/patches/xgrammar/0007 to 0012): every mask
// equals the mask of a matcher without cached masks, or what a matcher accepts token by token.
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {
constexpr int kMaxWhitespace = 16;

struct Vocab {
  std::vector<std::string> tokens;
  int stop = 0;
  xgrammar::TokenizerInfo info;

  explicit Vocab(std::vector<std::string> list)
      : tokens(WithStop(std::move(list))), stop(int(tokens.size()) - 1),
        info(tokens, xgrammar::VocabType::RAW, int(tokens.size()), std::vector<int32_t>{stop}, false) {}

 private:
  static std::vector<std::string> WithStop(std::vector<std::string> list) {
    list.push_back("<|end|>");
    return list;
  }
};

std::vector<std::string> AsciiTokens(const std::vector<std::string>& extra) {
  std::vector<std::string> tokens;
  for (int c = 32; c < 127; ++c) tokens.push_back(std::string(1, char(c)));
  tokens.push_back("\n");
  tokens.insert(tokens.end(), extra.begin(), extra.end());
  return tokens;
}

xgrammar::Grammar FromSchema(const std::string& schema) {
  return xgrammar::Grammar::FromJSONSchema(schema, true, std::nullopt, std::nullopt, true, kMaxWhitespace);
}

xgrammar::Grammar FromTag(const std::string& tag, const xgrammar::TokenizerInfo& info) {
  return std::get<xgrammar::Grammar>(xgrammar::Grammar::FromStructuralTag(tag, info));
}
bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// The mask of MATCHER, written to row INDEX of a batch. The other rows of the batch keep their content.
std::vector<uint32_t> Mask(xgrammar::GrammarMatcher& matcher, int rows, int index = 0, int batch = 1) {
  constexpr uint32_t kUnread = 0xA5A5A5A5u;  // the fill must not read these
  const auto width = size_t(xgrammar::GetBitmaskSize(rows));
  std::vector<uint32_t> words(width * size_t(batch), kUnread);
  int64_t shape[2] = {batch, int64_t(width)};
  DLTensor tensor{};
  tensor.data = words.data();
  tensor.device = DLDevice{kDLCPU, 0};
  tensor.ndim = 2;
  tensor.dtype = DLDataType{kDLInt, 32, 1};
  tensor.shape = shape;
  matcher.FillNextTokenBitmask(&tensor, index);
  const auto begin = words.begin() + std::ptrdiff_t(width) * index, end = begin + std::ptrdiff_t(width);
  const auto unread = [](uint32_t word) { return word == kUnread; };
  assert(std::all_of(words.begin(), begin, unread) && std::all_of(end, words.end(), unread));
  return {begin, end};
}

// A matcher at the same place without stored masks: a fork has no cached masks, and Rollback(0) drops the replay key
// that patch 2 copies into it.
xgrammar::GrammarMatcher FreshFork(const xgrammar::GrammarMatcher& matcher) {
  auto fresh = matcher.Fork();
  fresh.Rollback(0);
  return fresh;
}

// The mask that MATCHER fills equals the tokens that a fresh matcher at the same place accepts, in each row of a batch.
// AcceptToken reads no mask.
int CheckMask(xgrammar::GrammarMatcher& matcher, const Vocab& vocab, const std::string& where) {
  const int rows = int(vocab.tokens.size());
  const auto mask = Mask(matcher, rows);
  assert(mask == Mask(matcher, rows, 2, 3));
  for (int id = 0; id < rows; ++id) {
    auto probe = matcher.Fork();
    const bool direct = probe.AcceptToken(id);
    const bool masked = (mask[size_t(id) / 32] >> (id % 32)) & 1u;
    if (direct != masked) {
      std::printf("FAIL: after [%s] token [%s]: mask %d, matcher %d\n", where.c_str(), vocab.tokens[size_t(id)].c_str(),
                  int(masked), int(direct));
      assert(false);
    }
  }
  return rows;
}

int CheckPrefixes(const xgrammar::CompiledGrammar& grammar, const Vocab& vocab, const std::vector<std::string>& prefixes) {
  int checked = 0;
  for (const auto& prefix : prefixes) {
    xgrammar::GrammarMatcher matcher(grammar);
    assert(prefix.empty() || matcher.AcceptString(prefix));
    checked += CheckMask(matcher, vocab, prefix);
  }
  return checked;
}

bool Matches(const xgrammar::CompiledGrammar& grammar, const std::string& text) {
  xgrammar::GrammarMatcher matcher(grammar, std::nullopt, true);
  return matcher.AcceptString(text) && matcher.IsTerminated();
}

// Patch 9. When a parser state refuses a token, it refuses only the tokens that start with it. v0.2.9 also refuses a legal
// token that contains the refused token at a later position. Then the form of the grammar changes masks, so patches 10
// and 11 need patch 9.
void TrieSubtrees() {
  int checked = 0;
  const auto check = [&](const Vocab& vocab, const xgrammar::Grammar& grammar, const std::string& prefix, uint32_t legal) {
    const auto compiled = xgrammar::GrammarCompiler(vocab.info, 1, false).CompileGrammar(grammar);
    xgrammar::GrammarMatcher matcher(compiled);
    assert(prefix.empty() || matcher.AcceptString(prefix));
    // Token 1 contains token 0. LEGAL has one bit for each of them.
    const auto mask = Mask(matcher, int(vocab.tokens.size()));
    assert((mask[0] & 3u) == legal);
    checked += CheckMask(matcher, vocab, prefix);
  };
  check(Vocab({"ab", "cab"}), xgrammar::Grammar::FromEBNF("root ::= \"ac\" | \"cab\""), "", 2);
  check(Vocab({"ab", "bab"}), xgrammar::Grammar::FromEBNF("root ::= \"ax\" | \"bab\""), "", 2);
  check(Vocab({"ax", "axb", "c"}), xgrammar::Grammar::FromEBNF("root ::= \"c\""), "", 0);
  const std::string age = R"({"type":"integer","minimum":0,"maximum":120})";
  check(Vocab({"\"ab\":4", "\"name\":\n9,\n\n\"ab\":4,\t\"\"\n\n:7}"}),
        FromSchema("{\"type\":\"object\",\"properties\":{\"é\":" + age + ",\"name\":" + age + ",\"ab\":" + age + ",\"\":" + age +
                   "},\"required\":[\"ab\"],\"additionalProperties\":false}"),
        "{\"é\"\n\n:3,", 3);
  const Vocab tags({"<b", "<v><b"});
  const auto tag = [](const std::string& name) {
    return R"({"type":"tag","begin":"<","content":{"type":"const_string","value":")" + name + R"("},"end":">"})";
  };
  check(tags,
        FromTag(R"({"type":"structural_tag","format":{"type":"tags_with_separator","separator":"","at_least_one":true,)"
                R"("stop_after_first":false,"tags":[)" + tag("v") + "," + tag("b") + "]}}", tags.info),
        "", 3);
  std::printf("PASS: a refused token refuses only the tokens that start with it (%d mask bits)\n", checked);
}

// Patch 10. Every ordered subset of the properties is legal exactly when the schema allows it.
void OptionalProperties() {
  const Vocab vocab(AsciiTokens({"\"", "\",", "\"}", "\",\"", ",\"", ", \"", "\",\n\"", "\",\"p", "\": 1", "1,", "1}", "1,\"",
                                 "\",\"b", "\",\"z", "}}"}));
  xgrammar::GrammarCompiler compiler(vocab.info, 2, false);
  const std::vector<std::string> names = {"a", "b", "c", "d", "e"};
  int subsets = 0, checked = 0;
  for (const std::string required : {"", "b", "ad", "e", "abcde"}) {
    for (const int minimum : {0, 1, 2}) {
      for (const bool open : {false, true}) {
        std::string schema = R"({"type":"object","properties":{)", list;
        for (const auto& name : names) schema += (name == "a" ? "\"" : ",\"") + name + R"(":{"type":"integer"})";
        for (const char name : required) list += (list.empty() ? "\"" : ",\"") + std::string(1, name) + "\"";
        schema += "},\"required\":[" + list + "],\"minProperties\":" + std::to_string(minimum) +
                  ",\"additionalProperties\":" + (open ? "true}" : "false}");
        const auto source = FromSchema(schema);
        // "_next" holds what may follow the shared separator and quote. An open object keeps the form of v0.2.9.
        assert(Contains(source.ToString(), "_next") == (!open && minimum == 0 && required != "abcde"));
        const auto grammar = compiler.CompileGrammar(source);
        for (unsigned set = 0; set < 32; ++set, ++subsets) {
          std::string text = "{";
          int count = 0;
          bool complete = true;
          for (size_t i = 0; i < names.size(); ++i) {
            if (set >> i & 1u) {
              text += (count++ ? ",\"" : "\"") + names[i] + "\":1";
            } else {
              complete = complete && !Contains(required, names[i]);
            }
          }
          assert(Matches(grammar, text + "}") == (complete && count >= minimum));
          const bool with_other = Matches(grammar, text + (count ? ",\"z\":1}" : "\"z\":1}"));
          assert(with_other == (open && complete && count + 1 >= minimum));
        }
        if (required != "abcde") assert(!Matches(grammar, R"({"b":1,"a":1})"));
        checked += CheckPrefixes(grammar, vocab, {"", "{", "{\"", "{\"a\": 1", "{\"a\":1,", "{\"a\":1, \"b"});
      }
    }
  }
  std::printf("PASS: optional properties share the separator (%d subsets, %d mask bits)\n", subsets, checked);
}

// Masks of v0.2.9 that a wider patch 10 changes. A character class in a lookahead takes the first byte F0 of a UTF-8
// character, so there the form of the grammar decides a token that ends in F0.
void UnchangedForms() {
  const Vocab vocab({"\"\xf0"});
  xgrammar::GrammarCompiler compiler(vocab.info, 1, false);
  const std::string one = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":true})";
  const std::string two = R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["b"],)"
                          R"("minProperties":1,"additionalProperties":true})";
  int checked = 0;
  for (const auto& [schema, prefix] : {std::pair{one, R"({"a":1,")"}, std::pair{two, R"({"b":1,")"}}) {
    checked += CheckPrefixes(compiler.CompileGrammar(FromSchema(schema)), vocab, {prefix});
  }
  const Vocab next({",\"c\":1\xf0"});
  xgrammar::GrammarCompiler next_compiler(next.info, 1, false);
  const std::string closed = R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"},"c":{"type":"integer"}},)"
                             R"("required":["a","c"],"additionalProperties":false})";
  const auto unbounded = xgrammar::Grammar::FromJSONSchema(closed);
  assert(!Contains(unbounded.ToString(), "_next") && Contains(FromSchema(closed).ToString(), "_next"));
  for (const auto& grammar : {unbounded, FromSchema(closed)}) {
    checked += CheckPrefixes(next_compiler.CompileGrammar(grammar), next, {R"({"a":1)"});
  }
  std::printf("PASS: open objects and unbounded whitespace keep their form (%d mask bits)\n", checked);
}

// Patch 11. The shared begin text is one literal that the EBNF printer and parser keep.
void SharedTagPrefix() {
  const Vocab vocab(AsciiTokens({"<call>", "<call>re", "<call>read", "ad", "ready", "\n<call>", "</c>", "</c>\n", "é", "è", "\xc3",
                                 "\xa9", "\xa8", "<call>é", "<call>\xc3", "v</c>"}));
  xgrammar::GrammarCompiler compiler(vocab.info, 2, false);
  const auto tags = [](const std::vector<std::string>& names) {
    std::string list;
    for (const auto& name : names) {
      list += (list.empty() ? "" : ",") + (R"({"type":"tag","begin":"<call>)" + name) +
              R"(","content":{"type":"const_string","value":"v"},"end":"</c>"})";
    }
    return R"({"type":"structural_tag","format":{"type":"tags_with_separator","separator":"\n","at_least_one":true,)"
           R"("stop_after_first":false,"tags":[)" + list + "]}}";
  };
  int checked = 0;
  for (const auto& names : {std::vector<std::string>{"read", "ready", "re", "bash"}, std::vector<std::string>{"é", "è"}}) {
    const auto source = FromTag(tags(names), vocab.info);
    assert(Contains(source.ToString(), "tags_with_separator_suffixes"));
    const auto grammar = compiler.CompileGrammar(source);
    const auto printed = compiler.CompileGrammar(xgrammar::Grammar::FromEBNF(source.ToString()));
    for (const auto& name : names) {
      const std::string one = "<call>" + name + "v</c>";
      assert(Matches(grammar, one) && Matches(grammar, one + "\n" + one) && Matches(printed, one));
      checked += CheckPrefixes(grammar, vocab, {"", "<", "<call>", "<call>" + name, one, one + "\n", one + "\n<call>"});
    }
    assert(!Matches(grammar, "<call>v</c>") && !Matches(grammar, "<call>rv</c>"));
  }
  // A begin that is one token has no text to share.
  const auto with_token = FromTag(R"({"type":"structural_tag","format":{"type":"tags_with_separator","separator":"","at_least_one":true,)"
                                  R"("stop_after_first":false,"tags":[{"type":"tag","begin":"<call>é","content":{"type":"const_string",)"
                                  R"("value":"v"},"end":"</c>"},{"type":"tag","begin":{"type":"token","token":"<call>"},"content":)"
                                  R"({"type":"const_string","value":"v"},"end":"</c>"}]}})", vocab.info);
  assert(!Contains(with_token.ToString(), "tags_with_separator_suffixes"));
  checked += CheckPrefixes(compiler.CompileGrammar(with_token), vocab, {"", "<call>é"});
  // Before patch 12, the printer could emit "\xe9b" for "éb". The parser reads all hex digits after \x,
  // so splitting after é or between the following hex digits changed the language. Patch 11 still avoids
  // those splits. A NUL byte still ends the printed literal.
  for (const auto& names : {std::vector<std::string>{"éb", "éc"}, std::vector<std::string>{"éab", "éac"}}) {
    assert(Contains(FromTag(tags(names), vocab.info).ToString(), R"(("<call>" tags_with_separator_suffixes))"));
  }
  assert(Contains(FromTag(tags({"é-ab", "é-ac"}), vocab.info).ToString(), R"(-a" tags_with_separator_suffixes))"));
  const auto with_nul = FromTag(tags({"a\\u0000x", "a\\u0000y"}), vocab.info);
  assert(!Contains(with_nul.ToString(), "tags_with_separator_suffixes"));
  std::printf("PASS: separated tags share the begin prefix (%d mask bits)\n", checked);
}

// Patch 12. The compiler cache uses the printed EBNF as both its key and its input. If the printer
// emits \xe9c for the first two characters of éclair, the parser reads one character (U+0E9C).
void CachedLiterals() {
  const std::string legal = R"("éclair")", corrupt = "\"\u0e9clair\"";
  const Vocab vocab({legal, corrupt, "\"", "é", "clair", "\xc3", "\xa9"});
  const auto source = FromSchema(R"({"enum":["éclair"]})");
  for (bool cache : {false, true}) {
    xgrammar::GrammarCompiler compiler(vocab.info, 1, cache);
    for (int pass = 0; pass < 2; ++pass) {
      const auto grammar = compiler.CompileGrammar(source);
      assert(Matches(grammar, legal) && !Matches(grammar, corrupt));
      xgrammar::GrammarMatcher matcher(grammar);
      assert((Mask(matcher, int(vocab.tokens.size()))[0] & 3u) == 1u);
      CheckPrefixes(grammar, vocab, {"", "\"", "\"\xc3", "\"é"});
    }
    for (char digit : std::string("0123456789abcdefABCDEF")) {
      const std::string text = std::string("õ") + digit + "A0";
      const auto literal = xgrammar::Grammar::FromEBNF("root ::= \"" + text + "\"");
      assert(Matches(compiler.CompileGrammar(literal), text));
    }
    // An explicit variable-width escape still denotes one character.
    const auto long_hex = compiler.CompileGrammar(xgrammar::Grammar::FromEBNF(R"(root ::= "\xf5e")"));
    assert(Matches(long_hex, "\u0f5e") && !Matches(long_hex, "õe"));
  }
  std::puts("PASS: cached and uncached literals keep adjacent hex digits");
}

void PrintedEscapes() {
  for (const char* expression : {R"([\u00f5e])", R"([\u00f0-\u00f5e])", R"ebnf(Substring("\u00f5e"))ebnf",
                                 R"ebnf(Regex("\u00f5e"))ebnf", R"("\u0001A")", R"("\\xe9c")"}) {
    const auto printed = xgrammar::Grammar::FromEBNF(std::string("root ::= ") + expression).ToString();
    assert(xgrammar::Grammar::FromEBNF(printed).ToString() == printed);
  }
  const auto plain = xgrammar::Grammar::FromEBNF(R"(root ::= "ézé")");
  assert(Contains(plain.ToString(), R"(\xe9z\xe9)"));
  std::puts("PASS: EBNF escapes survive a second parse");
}

// Patch 8. The mask cache of a matcher is keyed by the parser configuration. The tokens that close a nested
// expression depend on its depth, so a mask of one depth must not come back at another. The depths lie on both
// sides of the size limit of the key.
void MaskCacheDepths() {
  std::vector<std::string> tokens = {"(", ")", "a", "b"};
  for (int count = 1; count < 97; ++count) tokens.push_back("a" + std::string(size_t(count), ')'));
  for (int count = 2; count < 65; ++count) tokens.push_back(std::string(size_t(count), ')'));
  const Vocab vocab(std::move(tokens));
  const auto grammar = xgrammar::GrammarCompiler(vocab.info, 2, false)
                           .CompileGrammar(xgrammar::Grammar::FromEBNF("root ::= expr\nexpr ::= \"(\" expr \")\" | [ab]+"));
  xgrammar::GrammarMatcher matcher(grammar);
  int checked = 0;
  for (const int depth : {7, 15, 16, 17, 32, 17, 16, 15, 7}) {
    matcher.Reset();
    const std::string prefix = std::string(size_t(depth), '(') + "a";
    assert(matcher.AcceptString(prefix));
    checked += CheckMask(matcher, vocab, prefix);
    checked += CheckMask(matcher, vocab, prefix);  // the second fill can come from the cache
  }
  // A counted repeat keeps its count in the parser state, at one grammar position. The reference is the mask of a
  // fresh fork, and AcceptToken at every 32nd count.
  // The compiler writes the last 128 repetitions out, so only longer tokens depend on the count.
  struct Repeat {
    std::string body, unit;
    int most;
  };
  for (const Repeat& repeat : {Repeat{"[ab]{2,200}", "a", 200}, Repeat{"[ab]{240,400}", "a", 400},
                               Repeat{"(\"ab\" | \"cd\"){250,400}", "ab", 400}}) {
    std::vector<std::string> runs = {"[", "]", "a", "b", "ab"};
    for (int count = 130; count < 260; ++count) {
      std::string run;
      for (int i = 0; i < count; ++i) run += repeat.unit;
      runs.push_back(run + "]");
    }
    const Vocab counted(std::move(runs));
    const int rows = int(counted.tokens.size());
    const auto compiled = xgrammar::GrammarCompiler(counted.info, 2, false)
                              .CompileGrammar(xgrammar::Grammar::FromEBNF("root ::= \"[\" " + repeat.body + " \"]\""));
    xgrammar::GrammarMatcher counter(compiled);
    assert(counter.AcceptString("["));
    int accepted = 0;
    do {
      auto fresh = FreshFork(counter);
      assert(Mask(counter, rows) == Mask(fresh, rows));
      checked += accepted % 32 ? rows : CheckMask(counter, counted, repeat.body);
      assert(accepted <= repeat.most);
    } while (counter.AcceptString(repeat.unit) && ++accepted);
    assert(accepted == repeat.most);
  }
  std::printf("PASS: cached masks follow the nesting depth and the repeat count (%d mask bits)\n", checked);
}

// Patch 7. Above 1000 accepted and 1000 rejected tokens a state stores its accepted tokens as a bitset, and the first
// such bitset is copied over the output.
void AcceptedBitset() {
  std::vector<std::string> tokens;
  for (int i = 0; i < 1100; ++i) {
    tokens.push_back("a" + std::to_string(i));
    tokens.push_back("z" + std::to_string(i));
  }
  const Vocab vocab(std::move(tokens));
  xgrammar::GrammarCompiler compiler(vocab.info, 2, false);
  int checked = 0;
  for (const char* text : {"root ::= \"a\" [0-9]+", "root ::= (\"a\" [0-9]+ | \"z\" [0-4]+)+"}) {
    const auto grammar = compiler.CompileGrammar(xgrammar::Grammar::FromEBNF(text));
    checked += CheckPrefixes(grammar, vocab, {"", "a1", "a10"});
  }
  std::printf("PASS: accepted bitsets go straight to the output (%d mask bits)\n", checked);
}

// Patch 8. The cache holds 32 masks and starts again when it is full. The 64 stacks of six brackets need one mask each,
// and the second pass fills them again after the cache started again.
void MaskCacheLimit() {
  constexpr int kDepth = 6;
  std::vector<std::string> closers = {""}, tokens = {"(", "[", ")", "]", "a", "b"};
  for (size_t at = 0; closers[at].size() < kDepth; ++at) {
    for (const char close : {')', ']'}) closers.push_back(closers[at] + close);
  }
  for (const auto& close : closers) tokens.push_back("aa" + close);
  const Vocab vocab(std::move(tokens));
  const int rows = int(vocab.tokens.size());
  const auto grammar = xgrammar::GrammarCompiler(vocab.info, 2, false)
                           .CompileGrammar(xgrammar::Grammar::FromEBNF(
                               "root ::= expr\nexpr ::= \"(\" expr \")\" | \"[\" expr \"]\" | [ab]+"));
  xgrammar::GrammarMatcher live(grammar);
  int masks = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (unsigned stack = 0; stack < 1u << kDepth; ++stack, ++masks) {
      std::string prefix;
      for (int bit = 0; bit < kDepth; ++bit) prefix += stack >> bit & 1u ? '[' : '(';
      live.Reset();
      assert(live.AcceptString(prefix + "a"));
      auto fresh = FreshFork(live);
      const auto mask = Mask(fresh, rows);
      assert(mask == Mask(live, rows, 1, 3) && mask == Mask(live, rows, 2, 3));  // the second fill is a cache hit
    }
  }
  std::printf("PASS: masks stay right when the cache is full (%d masks)\n", masks);
}

// One matcher keeps its cached masks through accepts, rollbacks and resets. A fresh fork has none.
void MaskCacheWalks() {
  std::vector<std::string> extra = {"\":", "\",", "\"}", "\"]", "\"],", "\"}}", "\"],\"", "\":\"", "\":[\"", "\\\"", "\\u00", "é", "\xc3"};
  for (const char* close : {"\"", "\",", "\"}", "\"]"}) {
    for (char c = 'a'; c <= 'z'; ++c) extra.push_back(std::string(1, c) + close);
  }
  const Vocab vocab(AsciiTokens(extra));
  const int rows = int(vocab.tokens.size());
  xgrammar::GrammarCompiler compiler(vocab.info, 2, false);
  const std::vector<std::string> schemas = {
      R"({"type":"object"})",
      R"({"type":"array","items":{"anyOf":[{"type":"string"},{"type":"object","properties":{"k":{"type":"string"},"l":{"type":"string","maxLength":9}}}]}})",
      R"({"type":"object","properties":{"u":{"type":"string","format":"email"},"v":{"type":"array","items":{"type":"string"}}},"required":["u","v"]})"};
  int masks = 0;
  for (size_t at = 0; at < schemas.size(); ++at) {
    const auto grammar = compiler.CompileGrammar(FromSchema(schemas[at]));
    xgrammar::GrammarMatcher live(grammar, std::nullopt, false, 32);
    for (unsigned seed = 0; seed < 12; ++seed) {
      std::mt19937 rng(1297 + seed);
      live.Reset();
      int history = 0;
      for (int step = 0; step < 90 && !live.IsTerminated(); ++step) {
        auto fresh = FreshFork(live);
        const auto mask = Mask(live, rows);
        assert(mask == Mask(fresh, rows));
        ++masks;
        if (step % 30 == 7) CheckMask(live, vocab, schemas[at]);
        std::vector<int> legal;
        for (int id = 0; id < rows; ++id) {
          if (id != vocab.stop && (mask[size_t(id) / 32] >> (id % 32)) & 1u) legal.push_back(id);
        }
        if (legal.empty()) break;
        assert(live.AcceptToken(legal[rng() % legal.size()]));
        history = std::min(history + 1, 32);
        if (rng() % 5 == 0) {
          const int count = 1 + int(rng() % unsigned(std::min(history, 4)));
          live.Rollback(count);
          history -= count;
        }
      }
    }
  }
  std::printf("PASS: a matcher with cached masks equals a fork without them (%d masks)\n", masks);
}
}  // namespace

int main() {
  TrieSubtrees();
  OptionalProperties();
  UnchangedForms();
  SharedTagPrefix();
  CachedLiterals();
  PrintedEscapes();
  AcceptedBitset();
  MaskCacheDepths();
  MaskCacheLimit();
  MaskCacheWalks();
  std::puts("PASS: constraint_backport");
}
