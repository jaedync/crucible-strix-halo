// Grammar compiler guard: a fault of the grammar compiler (crash, endless time,
// memory) is a ConstraintError for one request, never the end of the engine process. The compile runs in a helper
// process; this test process stands for the engine.
#include "../engine/runtime/constraint_batch.h"
#include "../engine/runtime/constraint_vocab.h"
#include <xgrammar/xgrammar.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <picojson.h>
#include <sstream>
#include <random>
#include <semaphore>
#include <signal.h>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace crucible;

namespace {
constexpr int kStop = 97;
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
int Id(char c) { return c - 32; }

// The code before the colon of a ConstraintError, or "" when the call did not throw one.
std::string Refusal(ConstraintVocab& vocab, const ConstraintSpec& spec) {
  try {
    MakeConstraint(vocab, spec);
  } catch (const ConstraintError& error) {
    const std::string text = error.what();
    return text.substr(0, text.find(':'));
  }
  return "";
}

void Works(ConstraintVocab& vocab) {
  auto c = MakeConstraint(vocab, {"json_schema", R"({"type":"string","pattern":"a+"})", false});
  for (const char ch : std::string("\"aa\"")) assert(c->Accept(Id(ch)));
  assert(c->Accept(kStop) && c->Terminated());
}

// Test 1 (grammar probe): 40,000 nested groups crash RegexIR::visit(Bracket) (fsm_builder.cc:955) with SIGSEGV.
void Nested40000(ConstraintVocab& vocab) {
  const std::string pattern = std::string(40000, '(') + "a" + std::string(40000, ')');
  const std::string schema = R"({"type":"string","pattern":")" + pattern + R"("})";
  assert(Refusal(vocab, {"json_schema", schema, false}) == "constraint_compile");
  // The engine (this process) lives, and the next request compiles.
  Works(vocab);
  assert(Refusal(vocab, {"json_schema", schema, false}) == "constraint_compile");
  Works(vocab);
  std::puts("PASS: 40,000 nested groups are a constraint_compile refusal, and the next request compiles");
}
using Clock = std::chrono::steady_clock;
double MsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// The full refusal text of a ConstraintError, or "".
std::string RefusalText(ConstraintVocab& vocab, const ConstraintSpec& spec) {
  try {
    MakeConstraint(vocab, spec);
  } catch (const ConstraintError& error) {
    return error.what();
  }
  return "";
}

// Before the first helper starts, make the write to its image fail once.
void RetryHelperImage(ConstraintVocab& vocab) {
  rlimit saved{};
  assert(getrlimit(RLIMIT_FSIZE, &saved) == 0);
  const auto handler = signal(SIGXFSZ, SIG_IGN);
  assert(handler != SIG_ERR);
  const rlimit limited{0, saved.rlim_max};
  assert(setrlimit(RLIMIT_FSIZE, &limited) == 0);
  const auto error = RefusalText(vocab, {"json_object", "", false});
  assert(setrlimit(RLIMIT_FSIZE, &saved) == 0);
  assert(signal(SIGXFSZ, handler) != SIG_ERR);
  assert(error == HelperMessage(HelperStatus::kHelper));
  assert(RefusalText(vocab, {"json_object", "", false}).empty());
}

// A compile over kHelperDeadlineMs is a constraint_limit refusal that names the deadline, within the deadline and 1 s.
// The slow spec takes over 300 s (grammar probe). "(a|b|c){1,5000}" was host-bound: 2.7 s on an idle machine, a pass.
void Deadline(ConstraintVocab& vocab) {
  const auto start = Clock::now();
  const std::string text = RefusalText(vocab, {"json_schema", R"({"type":"string","pattern":"[ab]{1,50000}x"})", false});
  const double ms = MsSince(start);
  assert(text.rfind("constraint_limit:", 0) == 0 && text.find("kHelperDeadlineMs = 5000") != std::string::npos);
  assert(ms >= kHelperDeadlineMs && ms < kHelperDeadlineMs + 1000);
  assert(LastHelperRun(vocab).status == HelperStatus::kTime);
  Works(vocab);
  std::printf("PASS: a compile over the deadline is refused after %.0f ms; the next request compiles\n", ms);
}

// The helper's first process ends (here: SIGKILL from outside): the next compile starts a new helper.
std::vector<pid_t> Children() {
  std::vector<pid_t> children;
  const std::string path = "/proc/" + std::to_string(getpid()) + "/task/" + std::to_string(getpid()) + "/children";
  FILE* file = std::fopen(path.c_str(), "r");
  if (!file) return children;
  long pid;
  while (std::fscanf(file, "%ld", &pid) == 1) children.push_back(pid_t(pid));
  std::fclose(file);
  return children;
}
CompileStatus AwaitCompile(ConstraintService& service, const ConstraintSpec& spec) {
  const auto deadline = Clock::now() + std::chrono::seconds(30);
  for (;;) {
    auto status = CompileConstraint(service, spec);
    if (status.state != CompileState::kCompiling) return status;
    assert(Clock::now() < deadline);
    std::this_thread::yield();
  }
}

void Restart(const std::shared_ptr<ConstraintVocab>& vocab) {
  Works(*vocab);
  const auto children = Children();
  assert(children.size() == 1);
  assert(kill(children.front(), SIGKILL) == 0);
  // Leave the child for HelperClient::Stop to reap, but make the failed exchange deterministic.
  siginfo_t info{};
  assert(waitid(P_PID, children.front(), &info, WEXITED | WNOWAIT) == 0);
  auto service = StartConstraintService([vocab] { return vocab; });
  const ConstraintSpec spec{"json_schema", R"({"type":"string","pattern":"b+"})", false};
  const auto failed = AwaitCompile(*service, spec);
  assert(failed.state == CompileState::kRefused && failed.message == HelperMessage(HelperStatus::kHelper));
  assert(CompileConstraint(*service, spec).state == CompileState::kCompiling);
  assert(AwaitCompile(*service, spec).state == CompileState::kReady);
  auto constraint = OpenCompiledConstraint(*service, spec);
  for (const char ch : std::string("\"bb\"")) assert(constraint->Accept(Id(ch)));
  assert(constraint->Accept(kStop) && constraint->Terminated());
  std::puts("PASS: the same schema compiles after a helper failure");
}

void CheckInvalid(const ConstraintSpec& bad, HelperStatus reason) {
  auto service = StartConstraintService([] { return MakeConstraintVocab(CharTokens(), kStop); });
  const auto failed = AwaitCompile(*service, bad);
  assert(failed.state == CompileState::kRefused && failed.message == HelperMessage(reason));
  const auto again = CompileConstraint(*service, bad);
  assert(again.state == CompileState::kRefused && again.message == failed.message);
  try {
    OpenCompiledConstraint(*service, bad);
    assert(false);
  } catch (const ConstraintError& error) {
    assert(failed.message == error.what());
  }
}

void RefusalCache() {
  CheckInvalid({"json_schema", "{not json"}, HelperStatus::kSchema);
  CheckInvalid({"json_schema", R"({"type":"string","format":1})"}, HelperStatus::kSchema);
  CheckInvalid({"json_schema", R"({"type":"string","format":)" + std::string(310, '9') + "}"}, HelperStatus::kSchema);
  CheckInvalid({"structural_tag", R"({"format":{"type":"grammar","syntax":"lark","grammar":"!"}})"}, HelperStatus::kTag);
  std::puts("PASS: invalid grammars stay refused on compile and open");
}

void UnrelatedLoaderError() {
  auto service = StartConstraintService([first = true]() mutable {
    auto vocab = MakeConstraintVocab(CharTokens(), kStop);
    if (first) {
      first = false;
      MakeConstraint(*vocab, {"json_schema", "{not json"});
    }
    return vocab;
  });
  const ConstraintSpec valid{"json_object", ""};
  const auto failed = AwaitCompile(*service, valid);
  assert(failed.state == CompileState::kRefused && failed.message == HelperMessage(HelperStatus::kHelper));
  assert(AwaitCompile(*service, valid).state == CompileState::kReady);
}

void OutstandingFailures() {
  // A full waiting queue and its continuations can complete before the first poll.
  constexpr int requests = 64 + 64;
  std::binary_semaphore started(0);
  auto service = StartConstraintService([&started, attempts = 0]() mutable {
    if (++attempts <= requests) {
      started.release();
      throw ConstraintError(HelperMessage(HelperStatus::kHelper));
    }
    return MakeConstraintVocab(CharTokens(), kStop);
  });
  std::vector<ConstraintSpec> specs;
  for (int i = 0; i < requests; ++i) {
    specs.push_back({"json_schema", "{\"const\":" + std::to_string(i) + "}"});
    assert(CompileConstraint(*service, specs.back()).state == CompileState::kCompiling);
    started.acquire();
  }
  // The next key must not displace a result that its caller has not received.
  const ConstraintSpec extra{"json_object", ""};
  assert(AwaitCompile(*service, extra).state == CompileState::kReady);
  std::shuffle(specs.begin(), specs.end(), std::mt19937(17));
  for (const auto& spec : specs) {
    const auto status = AwaitCompile(*service, spec);
    assert(status.state == CompileState::kRefused && status.message == HelperMessage(HelperStatus::kHelper));
    assert(AwaitCompile(*service, spec).state == CompileState::kReady);
  }
  std::puts("PASS: each outstanding failure reaches one poll, then the same grammar compiles");
}

// The factory of the serve loop answers as a compile and then an open: pending, a refusal, or a grammar of the cache.
void ServeFactory() {
  auto service = StartConstraintService([] { return MakeConstraintVocab(CharTokens(), kStop); });
  const auto open = ServeConstraintFactory(service);
  const auto refusal = [&](const ConstraintSpec& spec) -> std::string {
    try {
      open(spec);
    } catch (const ConstraintError& error) {
      return error.what();
    }
    return "";
  };
  const ConstraintSpec good{"json_schema", R"({"type":"string","pattern":"b+"})", false}, bad{"json_schema", "{not json"};
  assert(refusal({"json_schema", std::string(kMaxSpecBytes + 1, ' '), false}) ==
         "constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB");
  assert(refusal(good) == kPendingMessage && refusal(bad) == kPendingMessage);
  assert(AwaitCompile(*service, good).state == CompileState::kReady);
  // Another kind or prefix of the same text is another grammar.
  assert(refusal({"structural_tag", good.spec, false}) == kPendingMessage);
  assert(refusal({good.kind, good.spec, true}) == kPendingMessage);
  for (int turn = 0; turn < 2; ++turn) {
    const auto constraint = open(good);
    assert(constraint->counts.cache_hit == 1);
    for (const char ch : std::string("\"bb\"")) assert(constraint->Accept(Id(ch)));
    assert(constraint->Accept(kStop) && constraint->Terminated());
  }
  assert(AwaitCompile(*service, bad).state == CompileState::kRefused);
  assert(refusal(bad) == HelperMessage(HelperStatus::kSchema));
  std::puts("PASS: the serve factory answers as a compile and then an open");
}

void RetryLoad() {
  const ConstraintSpec warm{"json_schema", R"({"const":1})", false};
  auto service = StartConstraintService([warm, attempt = 0]() mutable {
    if (++attempt == 1) throw ConstraintError(kBusyMessage);
    if (attempt == 2) throw std::runtime_error("temporary failure");
    if (attempt == 3) throw ConstraintError(HelperMessage(HelperStatus::kHelper));
    auto vocab = MakeConstraintVocab(CharTokens(), kStop);
    MakeConstraint(*vocab, warm);
    return vocab;
  });
  const ConstraintSpec busy{"json_object", "", false};
  const ConstraintSpec runtime{"json_schema", R"({"type":"number"})", false};
  assert(CompileConstraint(*service, busy).state == CompileState::kCompiling);
  assert(CompileConstraint(*service, runtime).state == CompileState::kCompiling);
  assert(CompileConstraint(*service, warm).state == CompileState::kCompiling);
  // The worker runs in FIFO order. The successful load supplies one of the earlier grammars.
  assert(AwaitCompile(*service, {"json_schema", R"({"type":"boolean"})", false}).state == CompileState::kReady);
  assert(CompileConstraint(*service, warm).state == CompileState::kReady);
  assert(OpenCompiledConstraint(*service, warm)->Accept(Id('1')));
  const auto status = CompileConstraint(*service, runtime);
  assert(status.state == CompileState::kRefused && status.message == HelperMessage(HelperStatus::kHelper));
  try {
    OpenCompiledConstraint(*service, busy);
    assert(false);
  } catch (const ConstraintError& error) {
    assert(std::string(error.what()) == kBusyMessage);
  }
  assert(AwaitCompile(*service, busy).state == CompileState::kReady);
  assert(AwaitCompile(*service, runtime).state == CompileState::kReady);
  std::puts("PASS: busy and runtime errors affect one compile each");
}

// The masks of a grammar that the helper compiled and this process loaded equal the masks of the same grammar
// compiled in this process, along seeded random walks (the binary form keeps every mask).
std::vector<uint32_t> MatcherMask(xgrammar::GrammarMatcher& matcher, int rows) {
  std::vector<uint32_t> words(size_t(xgrammar::GetBitmaskSize(rows)));
  int64_t shape[1] = {int64_t(words.size())};
  DLTensor tensor{};
  tensor.data = words.data();
  tensor.device = DLDevice{kDLCPU, 0};
  tensor.ndim = 1;
  tensor.dtype = DLDataType{kDLInt, 32, 1};
  tensor.shape = shape;
  matcher.FillNextTokenBitmask(&tensor);
  if (rows % 32) words.back() &= (1u << (rows % 32)) - 1;
  return words;
}
int SameWalks(ConstraintVocab& vocab, const xgrammar::TokenizerInfo& info, const std::vector<uint8_t>& never,
              const std::vector<ConstraintSpec>& specs, int rows, int steps) {
  xgrammar::GrammarCompiler compiler(info, 8, false);
  int compared = 0;
  for (size_t s = 0; s < specs.size(); ++s) {
    const auto& spec = specs[s];
    xgrammar::Grammar grammar = spec.kind == "structural_tag"
        ? std::get<xgrammar::Grammar>(xgrammar::Grammar::FromStructuralTag(spec.spec))
        : xgrammar::Grammar::FromJSONSchema(spec.spec, true, std::nullopt, std::nullopt, true, kConstraintMaxWhitespace);
    xgrammar::GrammarMatcher local(compiler.CompileGrammar(grammar), std::nullopt, false, kConstraintRollback);
    auto loaded = MakeConstraint(vocab, spec);
    std::mt19937 random(uint32_t(17 + s));
    for (int step = 0; step < steps && !local.IsTerminated(); ++step) {
      const auto mine = MatcherMask(local, rows);
      std::vector<uint32_t> theirs;
      loaded->FillMask(theirs);
      assert(mine == theirs);
      ++compared;
      std::vector<int> legal;
      for (int t = 0; t < rows; ++t)
        if ((theirs[size_t(t) / 32] >> (t % 32) & 1u) && !never[size_t(t)]) legal.push_back(t);
      if (legal.empty()) break;
      const int pick = legal[random() % legal.size()];
      assert(local.AcceptToken(pick) && loaded->Accept(pick));
    }
  }
  return compared;
}
const std::vector<ConstraintSpec> kWalkSpecs = {
    {"json_schema", R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"tags":{"type":"array","items":{"enum":["a","b","c"]}},"zip":{"type":"string","pattern":"[0-9]{5}"}},"required":["name","age"]})", false},
    {"json_schema", R"({"type":"string","pattern":"[a-z]{2,40}x(ab|cd)*"})", false},
    {"json_schema", R"({"type":"array","items":{"anyOf":[{"type":"number"},{"type":"boolean"},{"type":"null"}]},"maxItems":5})", false},
    {"json_schema", R"({"type":"string","minLength":3,"maxLength":300})", false},
    {"json_schema", R"({"type":"object","properties":{"u":{"type":"string","format":"email"},"d":{"type":"string","format":"date-time"}},"required":["u","d"]})", false},
    {"structural_tag", R"({"type":"structural_tag","format":{"type":"tag","begin":"<a>","content":{"type":"json_schema","json_schema":{"type":"object","properties":{"k":{"type":"integer"}},"required":["k"]}},"end":"</a>"}})", false},
};
void RoundTrip(ConstraintVocab& vocab) {
  const auto tokens = CharTokens();
  xgrammar::TokenizerInfo info(tokens, xgrammar::VocabType::RAW, int(tokens.size()), std::vector<int32_t>{kStop}, false);
  std::vector<uint8_t> never(tokens.size(), 0);
  const int compared = SameWalks(vocab, info, never, kWalkSpecs, int(tokens.size()), 200);
  std::printf("PASS: loaded grammars give the masks of an in-process compile (%d masks, character vocabulary)\n", compared);
}

// A compiled reference keeps every repeat token in the original replay list. Exercise the
// boundary at every byte, including tokens that leave the repeat and consume part of its caller.
void RepeatMasks() {
  auto tokens = CharTokens();
  tokens.insert(tokens.end(), {"", "ab", "a\"", "b\"}", "ab\",", "aa_", "b\"aa", "\xe2", "\x82\xac", "\xff"});
  for (int i = 2; i <= 160; ++i) tokens.emplace_back(i, 'a');
  const int rows = int(tokens.size());
  auto vocab = MakeConstraintVocab(tokens, kStop);
  xgrammar::TokenizerInfo info(tokens, xgrammar::VocabType::RAW, rows, std::vector<int32_t>{kStop}, false);
  xgrammar::GrammarCompiler compiler(info, 1, false);
  std::mt19937 rng(891);
  for (const std::string pattern : {"^[ab]{159}$", "^[ab]{2,156}$", "^[ab]{145}ab$", "^(ab){150}$"}) {
    const ConstraintSpec spec{"json_schema", R"({"type":"string","pattern":")" + pattern + R"("})"};
    auto grammar = xgrammar::Grammar::FromJSONSchema(spec.spec, true, std::nullopt, std::nullopt, true,
                                                     kConstraintMaxWhitespace);
    xgrammar::GrammarMatcher original(compiler.CompileGrammar(grammar));
    auto loaded = MakeConstraint(*vocab, spec);
    std::vector<uint32_t> words;
    for (int i = 0; i < 165; ++i) {
      loaded->FillMask(words);
      original.Rollback(0);
      auto fresh = original.Fork();  // a fork has no cached masks
      assert(words == MatcherMask(fresh, rows));
      const int token = Id(i == 0 ? '"' : pattern[1] == '(' && i % 2 == 0 ? 'b' : 'a');
      if (!MaskAllows(words, token)) break;
      if (rng() % 3 == 0) {
        const int candidate = int(rng() % tokens.size());
        if (loaded->Accept(candidate)) loaded->Rollback(1);
        loaded->FillMask(words);
        original.Rollback(0);
        auto again = original.Fork();
        assert(words == MatcherMask(again, rows));
      }
      assert(original.AcceptToken(token) && loaded->Accept(token));
    }
  }
}

// A refused a! must not refuse the token a","a!, which closes the string and holds a part of the next key. The tokenizer
// of xgrammar v0.2.9 puts that token in the subtree of a! (patch 0009 repairs it). The token a$ is not a part of it.
void SubstringRange() {
  const ConstraintSpec spec{"json_schema",
      R"({"type":"object","properties":{"k":{"type":"string","pattern":"^[ab]{129}$"},)"
      R"("a!":{"type":"integer"}},"required":["k","a!"]})"};
  for (const std::string neighbor : {"a!", "a$"}) {
    auto tokens = CharTokens();
    tokens.insert(tokens.end(), {"aa", neighbor, "a\",\"a!"});
    const int rows = int(tokens.size());
    auto vocab = MakeConstraintVocab(tokens, kStop);
    auto c = MakeConstraint(*vocab, spec);
    xgrammar::TokenizerInfo info(tokens, xgrammar::VocabType::RAW, rows, std::vector<int32_t>{kStop}, false);
    const auto grammar = xgrammar::Grammar::FromJSONSchema(spec.spec, true, std::nullopt, std::nullopt, true,
                                                           kConstraintMaxWhitespace);
    xgrammar::GrammarMatcher original(xgrammar::GrammarCompiler(info, 1, false).CompileGrammar(grammar));
    for (char ch : std::string(R"({"k":")") + std::string(128, 'a')) {
      assert(original.AcceptToken(Id(ch)) && c->Accept(Id(ch)));
    }
    std::vector<uint32_t> words;
    c->FillMask(words);
    assert(words == MatcherMask(original, rows));
    assert(MaskAllows(words, rows - 1));
  }
}

// Force a fresh replay in the reference. Equal string bytes can have different legal
// continuations in an object key, an object value, or a nested collection.
void ReplayMasks() {
  auto tokens = CharTokens();
  tokens.insert(tokens.end(), {"\":", "\",", "\"}", "\"]", "\"],", "\"}}", "\"],\"", "\xe2", "\x82", "\xac"});
  const int rows = int(tokens.size());
  xgrammar::TokenizerInfo info(tokens, xgrammar::VocabType::RAW, rows, std::vector<int32_t>{kStop}, false);
  auto grammar = xgrammar::Grammar::FromJSONSchema(R"({"type":"object"})", true, std::nullopt, std::nullopt, true,
                                                   kConstraintMaxWhitespace);
  auto compiled = xgrammar::GrammarCompiler(info, 1, false).CompileGrammar(grammar);
  xgrammar::GrammarMatcher live(compiled), fresh(compiled);
  std::mt19937 rng(937);
  for (const std::string text : {R"({"a":["same","bb"],"nested":{"key":"same"}})", R"({"a":{"same":"same"}})"}) {
    live.Reset();
    fresh.Reset();
    for (size_t i = 0; i < text.size();) {
      fresh.Rollback(0);
      auto probe = fresh.Fork();  // a fork has no cached masks
      assert(MatcherMask(live, rows) == MatcherMask(probe, rows));
      if (i && rng() % 6 == 0) {
        int n = 1 + int(rng() % std::min<size_t>(i, 4));
        live.Rollback(n);
        fresh.Rollback(n);
        i -= size_t(n);
      } else {
        const int id = Id(text[i++]);
        assert(live.AcceptToken(id) && fresh.AcceptToken(id));
      }
    }
    assert(live.AcceptToken(kStop) && fresh.AcceptToken(kStop));
  }
}

std::string RealTokenizer() {
  if (const char* path = std::getenv("CRUCIBLE_TOKENIZER_JSON")) return path;
  const char* home = std::getenv("HOME");
  const std::string local = std::string(home ? home : "") + "/.cache/mtp-slot/ckpt305/tokenizer.json";
  return std::filesystem::exists(local) ? local : "";
}
// The real vocabulary uses the bitset masks (above 1000 accepted and rejected tokens), which the small one never
// makes. The in-process TokenizerInfo reads the file as LoadConstraintVocab does.
void RealRoundTrip() {
  const std::string path = RealTokenizer();
  if (path.empty()) { std::puts("SKIP: real tokenizer round trip (set CRUCIBLE_TOKENIZER_JSON)"); return; }
  constexpr int kRows = 248320, kRealStop = 248046;
  auto vocab = LoadConstraintVocab(path, kRows, kRealStop);
  std::ifstream in(path, std::ios::binary);
  std::ostringstream text;
  text << in.rdbuf();
  picojson::value root;
  assert(picojson::parse(root, text.str()).empty());
  std::vector<std::string> tokens(static_cast<size_t>(kRows));
  for (const auto& [token, id] : root.get("model").get("vocab").get<picojson::object>()) tokens[size_t(id.get<int64_t>())] = token;
  for (const auto& entry : root.get("added_tokens").get<picojson::array>()) {
    const int64_t id = entry.get("id").get<int64_t>();
    tokens[size_t(id)] = id == 248058 || id == 248059 || id == kRealStop ? entry.get("content").get<std::string>() : "";
  }
  xgrammar::TokenizerInfo info(tokens, xgrammar::VocabType::BYTE_LEVEL, kRows, std::vector<int32_t>{kRealStop}, false);
  std::vector<uint8_t> never(static_cast<size_t>(kRows), 1);
  for (int t = 0; t < kRows; ++t) never[size_t(t)] = tokens[size_t(t)].empty() && t != kRealStop;
  const int compared = SameWalks(*vocab, info, never, kWalkSpecs, kRows, 60);
  std::printf("PASS: loaded grammars give the masks of an in-process compile (%d masks, real tokenizer)\n", compared);
}

// The serve path: the compile runs on the service's worker, never on the caller (the serve loop). While a compile
// takes its full deadline, each state poll returns at once, a ready grammar opens at once, and the slow spec ends
// as a refusal for itself only.
void Service() {
  auto service = StartConstraintService([] { return MakeConstraintVocab(CharTokens(), kStop); });
  const ConstraintSpec fast{"json_schema", R"({"type":"string","pattern":"a+"})", false};
  const ConstraintSpec slow{"json_schema", R"({"type":"string","pattern":"[ab]{1,50000}x"})", false};
  bool pending = false;
  try {
    OpenCompiledConstraint(*service, fast);
  } catch (const ConstraintError& error) {
    pending = std::string(error.what()).rfind("constraint_pending:", 0) == 0;
  }
  assert(pending);
  auto start = Clock::now();
  while (CompileConstraint(*service, fast).state != CompileState::kReady) {
    assert(MsSince(start) < 30000);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  start = Clock::now();
  assert(CompileConstraint(*service, slow).state == CompileState::kCompiling);
  double worst_poll = 0, worst_step = 0;
  int passes = 0;
  CompileStatus status;
  for (;;) {
    auto t = Clock::now();
    status = CompileConstraint(*service, slow);
    worst_poll = std::max(worst_poll, MsSince(t));
    if (status.state != CompileState::kCompiling) break;
    // One "decode pass" of another session: open its ready grammar and take tokens.
    t = Clock::now();
    auto c = OpenCompiledConstraint(*service, fast);
    for (const char ch : std::string("\"aaa")) assert(c->Accept(Id(ch)));
    worst_step = std::max(worst_step, MsSince(t));
    ++passes;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const double ms = MsSince(start);
  assert(status.state == CompileState::kRefused && status.message.rfind("constraint_limit:", 0) == 0);
  assert(ms >= kHelperDeadlineMs - 50 && ms < kHelperDeadlineMs + 1500);
  assert(worst_poll < 5 && worst_step < 100 && passes > 100);
  // A timeout ends this attempt. The next request can queue the same grammar again.
  assert(CompileConstraint(*service, slow).state == CompileState::kCompiling);
  try {
    OpenCompiledConstraint(*service, slow);
    assert(false);
  } catch (const ConstraintError& error) {
    assert(std::string(error.what()) == kPendingMessage);
  }
  OpenCompiledConstraint(*service, fast);
  std::printf("PASS: a %.0f ms compile runs off the caller: %d passes, worst poll %.2f ms, worst pass %.2f ms\n", ms,
              passes, worst_poll, worst_step);
}

// A full queue refuses at once (constraint_busy) and never waits.
void Busy() {
  auto service = StartConstraintService([] { return MakeConstraintVocab(CharTokens(), kStop); });
  int busy = 0;
  for (int i = 0; i < int(kCompileQueue) + 4; ++i) {
    const ConstraintSpec spec{"json_schema", R"({"type":"string","pattern":"[ab]{1,50000}x)" + std::to_string(i) + R"("})", false};
    const auto start = Clock::now();
    const auto status = CompileConstraint(*service, spec);
    assert(MsSince(start) < 5);
    busy += status.state == CompileState::kRefused && status.message.rfind("constraint_busy:", 0) == 0;
  }
  assert(busy >= 3);
  std::printf("PASS: a full compile queue refuses at once (%d of %d)\n", busy, int(kCompileQueue) + 4);
}

// Constraints that the server added by itself fill only half of the queue: a request that needs its grammar has a place.
void ImplicitHalf() {
  auto service = StartConstraintService([] { return MakeConstraintVocab(CharTokens(), kStop); });
  const auto compile = [&](int i, bool implicit) {
    const std::string pattern = "[ab]{1,50000}x" + std::to_string(i);
    return CompileConstraint(*service, {"json_schema", R"({"type":"string","pattern":")" + pattern + R"("})", false, false, implicit});
  };
  int busy = 0;
  for (int i = 0; i < int(kCompileQueue); ++i) busy += compile(i, true).state == CompileState::kRefused;
  assert(busy >= int(kCompileQueue) / 2 - 1);
  assert(compile(int(kCompileQueue), false).state == CompileState::kCompiling);
  std::printf("PASS: implicit constraints leave places in the compile queue (%d of %d refused)\n", busy, int(kCompileQueue));
}
// Verify patches 0003-0004: bounded whole-rule Unicode XML repetitions preserve bit-exact masks
// against direct AcceptToken across DeepSeek V4.1 XML, Qwen XML, GLM XML, multi-caller shared
// rules, unbounded minLength, delimiter crossings, split UTF-8 bytes, and rollback.
void XmlBoundedRepeatParity() {
  std::vector<std::string> vocab;
  for (int c = 32; c < 127; ++c) vocab.push_back(std::string(1, char(c)));
  vocab.push_back("\t");
  vocab.push_back("\n");
  vocab.push_back("<|end|>");
  const int stop_id = int(vocab.size() - 1);
  // Multi-byte ASCII, XML delimiters, partial delimiters, whitespace-trailing, and UTF-8 tokens.
  const std::vector<std::string> extra = {
      "hello ", "world", "aaaaa", "a ", "  ", "<", "</", "</p", "</parameter>",
      "<parameter=summary>\n", "</arg_value>", "<arg_key>summary</arg_key><arg_value>",
      "<｜DSML｜ parameter name=\"summary\" string=\"true\">",
      "<｜DSML｜ parameter name=\"notes\" string=\"true\">",
      "</｜DSML｜ parameter>", "<｜", "</｜", "x</｜DSML｜ parameter>",
      "é", "雪", "🧊", std::string("\xC3", 1), std::string("\xA9", 1),
  };
  for (const auto& t : extra) vocab.push_back(t);
  const int rows = int(vocab.size());
  xgrammar::TokenizerInfo info(vocab, xgrammar::VocabType::RAW, rows, std::vector<int32_t>{stop_id}, false);
  xgrammar::GrammarCompiler compiler(info, 4, false);

  auto verify_mask_exact = [&](const xgrammar::CompiledGrammar& cg, const std::string& prefix, const char* label) {
    xgrammar::GrammarMatcher m(cg);
    assert(prefix.empty() || m.AcceptString(prefix));
    const int32_t words = xgrammar::GetBitmaskSize(rows);
    std::vector<uint32_t> mask(static_cast<size_t>(words), 0);
    int64_t shape[1] = {words};
    DLTensor t{};
    t.data = mask.data();
    t.device = DLDevice{kDLCPU, 0};
    t.ndim = 1;
    t.dtype = DLDataType{kDLInt, 32, 1};
    t.shape = shape;
    m.FillNextTokenBitmask(&t);
    for (int id = 0; id < rows; ++id) {
      xgrammar::GrammarMatcher probe(cg);
      assert(prefix.empty() || probe.AcceptString(prefix));
      const bool direct = probe.AcceptToken(id);
      const bool masked = (mask[size_t(id) / 32] >> (id % 32)) & 1u;
      if (direct != masked) {
        std::fprintf(stderr, "XML mask mismatch in %s at token %d (%s): direct=%d masked=%d\n",
                     label, id, vocab[size_t(id)].c_str(), int(direct), int(masked));
        std::abort();
      }
    }
  };

  // 1. DeepSeek V4.1 XML maxLength: 200 (interior, boundary-1, exact boundary, delimiter prefix, split UTF-8, rollback)
  {
    const std::string tag =
        R"({"type":"structural_tag","format":{"type":"json_schema","style":"deepseek_v4_1_xml","json_schema":{"type":"object","required":["summary"],"properties":{"summary":{"type":"string","minLength":1,"maxLength":200}}}}})";
    const auto cg = compiler.CompileStructuralTag(tag);
    const std::string open = "<｜DSML｜ parameter name=\"summary\" string=\"true\">";
    verify_mask_exact(cg, open + "hello ", "ds_xml_interior");
    verify_mask_exact(cg, open + std::string(198, 'a'), "ds_xml_near_bound");
    verify_mask_exact(cg, open + std::string(199, 'a'), "ds_xml_bound_minus1");
    verify_mask_exact(cg, open + std::string(200, 'a'), "ds_xml_at_bound");
    verify_mask_exact(cg, open + "abc</", "ds_xml_delim_prefix");
    verify_mask_exact(cg, open + std::string(199, 'a') + std::string("\xC3", 1), "ds_xml_split_utf8");

    // Verify rollback restores exact mask across boundary transition.
    xgrammar::GrammarMatcher m(cg);
    assert(m.AcceptString(open + std::string(198, 'a')));
    const int a_id = int('a' - 32);
    const int32_t words = xgrammar::GetBitmaskSize(rows);
    std::vector<uint32_t> before(static_cast<size_t>(words), 0), after(static_cast<size_t>(words), 0);
    int64_t shape[1] = {words};
    DLTensor tb{}, ta{};
    tb.data = before.data(); tb.device = DLDevice{kDLCPU, 0}; tb.ndim = 1; tb.dtype = DLDataType{kDLInt, 32, 1}; tb.shape = shape;
    ta.data = after.data(); ta.device = DLDevice{kDLCPU, 0}; ta.ndim = 1; ta.dtype = DLDataType{kDLInt, 32, 1}; ta.shape = shape;
    m.FillNextTokenBitmask(&tb);
    assert(m.AcceptToken(a_id));
    assert(m.AcceptToken(a_id));
    m.Rollback(2);
    m.FillNextTokenBitmask(&ta);
    assert(before == after);
  }

  // 2. DeepSeek V4.1 XML unbounded minLength: 150
  {
    const std::string tag =
        R"({"type":"structural_tag","format":{"type":"json_schema","style":"deepseek_v4_1_xml","json_schema":{"type":"object","required":["summary"],"properties":{"summary":{"type":"string","minLength":150}}}}})";
    const auto cg = compiler.CompileStructuralTag(tag);
    const std::string open = "<｜DSML｜ parameter name=\"summary\" string=\"true\">";
    verify_mask_exact(cg, open + std::string(149, 'x'), "ds_xml_min150_under");
    verify_mask_exact(cg, open + std::string(150, 'x'), "ds_xml_min150_met");
  }

  // 3. Multi-caller shared bounded rule (two properties sharing minLength: 1, maxLength: 160)
  {
    const std::string tag =
        R"({"type":"structural_tag","format":{"type":"json_schema","style":"deepseek_v4_1_xml","json_schema":{"type":"object","required":["summary","notes"],"properties":{"summary":{"type":"string","minLength":1,"maxLength":160},"notes":{"type":"string","minLength":1,"maxLength":160}}}}})";
    const auto cg = compiler.CompileStructuralTag(tag);
    const std::string open1 = "<｜DSML｜ parameter name=\"summary\" string=\"true\">";
    verify_mask_exact(cg, open1 + std::string(159, 'a'), "ds_xml_shared_1");
    verify_mask_exact(cg, open1 + "ok</｜DSML｜ parameter><｜DSML｜ parameter name=\"notes\" string=\"true\">" + std::string(159, 'b'),
                      "ds_xml_shared_2");
  }

  // 4. Qwen XML and GLM XML maxLength: 180 (with optional whitespace padding before closing tag)
  {
    const std::string qtag =
        R"({"type":"structural_tag","format":{"type":"json_schema","style":"qwen_xml","json_schema":{"type":"object","required":["summary"],"properties":{"summary":{"type":"string","minLength":1,"maxLength":180}}}}})";
    const auto qcg = compiler.CompileStructuralTag(qtag);
    verify_mask_exact(qcg, "<parameter=summary>\n" + std::string(179, 'q'), "qwen_xml_bound_minus1");
    verify_mask_exact(qcg, "<parameter=summary>\nhello ", "qwen_xml_padding");

    const std::string gtag =
        R"({"type":"structural_tag","format":{"type":"json_schema","style":"glm_xml","json_schema":{"type":"object","required":["summary"],"properties":{"summary":{"type":"string","minLength":1,"maxLength":180}}}}})";
    const auto gcg = compiler.CompileStructuralTag(gtag);
    verify_mask_exact(gcg, "<arg_key>summary</arg_key><arg_value>" + std::string(179, 'g'), "glm_xml_bound_minus1");
    verify_mask_exact(gcg, "<arg_key>summary</arg_key><arg_value>hello ", "glm_xml_padding");
  }
  std::puts("PASS: bounded XML literal-delimiter repeat bitsets match direct AcceptToken");
}

// Verify patch 0005: repetition bounds exceeding INT32_MAX are rejected cleanly during EBNF parsing.
void RepeatBoundOverflowRejected() {
  for (const char* ebnf : {"root ::= \"a\"{0,2147483648}", "root ::= \"a\"{2147483648,2147483648}"}) {
    bool threw = false;
    try {
      (void)xgrammar::Grammar::FromEBNF(ebnf);
    } catch (const std::exception&) {
      threw = true;
    }
    assert(threw);
  }
  std::puts("PASS: repetition bounds exceeding INT32_MAX are rejected");
}

// Verify patch 0006: ConfigurationDfa + parser-state reuse produces byte-identical compiled
// grammars across 1T and 8T and exact masks vs direct AcceptToken.
void CompileDfaAndReuseDeterminism() {
  const auto tokens = CharTokens();
  const int rows = int(tokens.size());
  xgrammar::TokenizerInfo info(tokens, xgrammar::VocabType::RAW, rows, std::vector<int32_t>{kStop}, false);
  const std::string schema =
      R"({"type":"object","additionalProperties":false,"required":["host","date","mode"],"properties":{"host":{"type":"string","pattern":"^[a-z0-9](?:[a-z0-9-]{0,15}[a-z0-9])?(?:\\.[a-z0-9](?:[a-z0-9-]{0,15}[a-z0-9])?){0,3}$"},"date":{"type":"string","pattern":"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},"mode":{"type":"string","enum":["alpha","beta","gamma","delta"]}}})";
  xgrammar::GrammarCompiler c1(info, 1, false);
  xgrammar::GrammarCompiler c8(info, 8, false);
  // Empty grammars have total_states == 0; multi-threaded compilation must not divide by zero.
  {
    const auto empty_ebnf = xgrammar::Grammar::FromEBNF(R"(root ::= "")");
    const auto e1 = c1.CompileGrammar(empty_ebnf);
    const auto e8 = c8.CompileGrammar(empty_ebnf);
    assert(e1.SerializeJSON() == e8.SerializeJSON());
    const std::string empty_tag = R"({"type":"structural_tag","format":{"type":"const_string","value":""}})";
    const auto t1 = c1.CompileStructuralTag(empty_tag);
    const auto t8 = c8.CompileStructuralTag(empty_tag);
    assert(t1.SerializeJSON() == t8.SerializeJSON());
  }

  const auto g1 = c1.CompileJSONSchema(schema, true, std::nullopt, std::nullopt, true, 16);
  const auto g8 = c8.CompileJSONSchema(schema, true, std::nullopt, std::nullopt, true, 16);
  assert(g1.SerializeJSON() == g8.SerializeJSON());

  for (const char* pfx : {R"({"host":")", R"({"host":"api.ex)", R"({"host":"a.b","date":"2026-12-)"}) {
    xgrammar::GrammarMatcher m(g8);
    assert(m.AcceptString(pfx));
    const int32_t words = xgrammar::GetBitmaskSize(rows);
    std::vector<uint32_t> mask(static_cast<size_t>(words), 0);
    int64_t shape[1] = {words};
    DLTensor t{};
    t.data = mask.data(); t.device = DLDevice{kDLCPU, 0}; t.ndim = 1; t.dtype = DLDataType{kDLInt, 32, 1}; t.shape = shape;
    m.FillNextTokenBitmask(&t);
    for (int id = 0; id < rows; ++id) {
      xgrammar::GrammarMatcher probe(g1);
      assert(probe.AcceptString(pfx));
      assert(probe.AcceptToken(id) == bool((mask[size_t(id) / 32] >> (id % 32)) & 1u));
    }
  }
  std::puts("PASS: ConfigurationDfa + parser reuse matches 1T/8T serialization and AcceptToken");
}

// Verify ConstraintBatchPool (FillConstraintMasks, LegalRowsBatch, RunConstraintBatch) produces
// bitwise identical masks and legal supports across C=1..16, null slots, nested calls, and errors.
void ParallelBatchMaskParity(ConstraintVocab& vocab) {
  const ConstraintSpec spec{"json_schema",
                            R"({"type":"object","required":["a","b"],"properties":{"a":{"type":"string"},"b":{"type":"integer"}}})",
                            false};
  const std::vector<std::string> prefixes = {"", "{", "{\"a\":\"", "{\"a\":\"hi\",\"b\":"};

  for (int C : {1, 2, 4, 8, 16}) {
    std::vector<std::shared_ptr<Constraint>> seq_c, par_c;
    std::vector<Constraint*> seq_p, par_p;
    for (int i = 0; i < C; ++i) {
      if (C >= 4 && i == C - 1) {
        seq_p.push_back(nullptr);
        par_p.push_back(nullptr);
        continue;
      }
      auto a = MakeConstraint(vocab, spec);
      auto b = MakeConstraint(vocab, spec);
      for (char ch : prefixes[size_t(i) % prefixes.size()]) {
        assert(a->Accept(Id(ch)));
        assert(b->Accept(Id(ch)));
      }
      // Exercise both uncalibrated first step and forced parallel path (LastFillUs >= 80 us).
      seq_c.push_back(a);
      par_c.push_back(b);
      seq_p.push_back(a.get());
      par_p.push_back(b.get());
    }

    for (int step = 0; step < 3; ++step) {
      if (step == 2) {
        for (Constraint* c : par_p) {
          if (c) c->SetLastFillUs(120.0);
        }
      }
      std::vector<std::vector<uint32_t>> seq_masks(static_cast<size_t>(C)), par_masks(static_cast<size_t>(C));
      for (int i = 0; i < C; ++i) {
        if (seq_p[size_t(i)]) {
          seq_p[size_t(i)]->FillMask(seq_masks[size_t(i)]);
        } else {
          // Pre-populate stale bits to verify FillConstraintMasks clears null slots on reused vectors.
          par_masks[size_t(i)] = {0xDEADBEEFu};
        }
      }
      FillConstraintMasks(par_p, par_masks);
      assert(par_masks.size() == size_t(C));
      for (int i = 0; i < C; ++i) {
        if (seq_p[size_t(i)]) {
          assert(par_masks[size_t(i)] == seq_masks[size_t(i)]);
        } else {
          assert(par_masks[size_t(i)].empty());
        }
      }

      if (step == 2) {
        for (Constraint* c : par_p) {
          if (c) c->SetLastFillUs(120.0);
        }
      }
      std::vector<ConstraintRow> seq_rows(static_cast<size_t>(C));
      for (int i = 0; i < C; ++i) {
        if (seq_p[size_t(i)]) seq_rows[size_t(i)] = LegalRow(*seq_p[size_t(i)]);
      }
      const auto par_rows = LegalRowsBatch(par_p);
      assert(par_rows.size() == size_t(C));
      for (int i = 0; i < C; ++i) {
        assert(par_rows[size_t(i)].mask == seq_rows[size_t(i)].mask);
        assert(par_rows[size_t(i)].ids == seq_rows[size_t(i)].ids);
      }
    }
  }

  // Nested RunConstraintBatch falls back inline without deadlock, and worker exceptions rethrow.
  std::atomic<int> nested_sum{0};
  RunConstraintBatch(4, [&](size_t i) {
    RunConstraintBatch(3, [&](size_t j) { nested_sum.fetch_add(int(i * 10 + j), std::memory_order_relaxed); });
  });
  assert(nested_sum.load() == (0 + 1 + 2) + (10 + 11 + 12) + (20 + 21 + 22) + (30 + 31 + 32));

  bool caught = false;
  try {
    RunConstraintBatch(4, [](size_t i) {
      if (i == 2) throw std::runtime_error("batch_boom");
    });
  } catch (const std::runtime_error& e) {
    caught = std::string(e.what()) == "batch_boom";
  }
  assert(caught);
  std::puts("PASS: ConstraintBatchPool matches sequential masks, legal rows, nesting, and errors");
}

}  // namespace

int main(int argc, char** argv) {
  {
    // The replacement helper exits with the service worker. Give later tests their own helper.
    auto vocab = MakeConstraintVocab(CharTokens(), kStop);
    RetryHelperImage(*vocab);
    Restart(vocab);
  }
  auto vocab = MakeConstraintVocab(CharTokens(), kStop);
  Works(*vocab);
  Nested40000(*vocab);
  RoundTrip(*vocab);
  RepeatMasks();
  SubstringRange();
  ReplayMasks();
  RefusalCache();
  ServeFactory();
  UnrelatedLoaderError();
  OutstandingFailures();
  RetryLoad();
  // The slow cases take one deadline each; CONSTRAINT_GUARD_FAST=1 skips them in an edit loop.
  if (!std::getenv("CONSTRAINT_GUARD_FAST")) {
    Deadline(*vocab);
    Service();
    Busy();
    ImplicitHalf();
  }
  XmlBoundedRepeatParity();
  RepeatBoundOverflowRejected();
  CompileDfaAndReuseDeterminism();
  ParallelBatchMaskParity(*vocab);
  RealRoundTrip();
  std::puts("PASS: constraint_guard");
}
