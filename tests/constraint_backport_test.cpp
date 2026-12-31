// Upstream XGrammar speedups that Crucible applies as patches (third_party/patches/xgrammar/0007 and 0008): every
// mask of the shorter paths equals the mask of a matcher without cached masks, or what it accepts token by token.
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
  // A counted repeat keeps its count in the parser state, at one grammar position. v0.2.9 refuses some legal tokens
  // here (a token that contains a refused token), so the reference is the mask of a fresh fork, not AcceptToken.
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
      checked += rows;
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
  AcceptedBitset();
  MaskCacheDepths();
  MaskCacheLimit();
  MaskCacheWalks();
  std::puts("PASS: constraint_backport");
}
