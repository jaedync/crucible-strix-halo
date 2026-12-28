// Hostile structured output specs. The server takes JSON schemas from API clients, and
// the engine compiles them on the serve loop (BatchSession::OpenConstraint). The contract that this test checks: for
// every spec, the compile returns a grammar or a ConstraintError within kDeadlineSeconds, and the process lives.
// Each spec runs in a child process, so a crash or a hang fails this one case and the test reports every case.
// RED on xgrammar 0.2.9 as vendored: a nested pattern overflows the stack in RegexIR::visit (fsm_builder.cc:955),
// and a 45-byte bounded repeat takes about 13 s.
// The last four checks run in this process: many specs from one client must not stop the compiles of other clients,
// and the caches must not hold the spec texts. Only an ASan build measures the live heap bytes.
#include "../engine/runtime/constraint_vocab.h"
#include <cassert>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <semaphore>
#include <string>
#include <thread>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#if defined(__SANITIZE_ADDRESS__)
extern "C" size_t __sanitizer_get_current_allocated_bytes();
#endif

using namespace crucible;

namespace {
// The helper's compile deadline (constraint_helper.h) and 2 s for the helper start and this child's own work.
constexpr unsigned kDeadlineSeconds = unsigned(kHelperDeadlineMs / 1000) + 2;
constexpr rlim_t kMemoryBytes = rlim_t(2) << 30;

#if defined(__SANITIZE_ADDRESS__)
constexpr bool kAsan = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr bool kAsan = true;
#else
constexpr bool kAsan = false;
#endif
#else
constexpr bool kAsan = false;
#endif

rlim_t AddressSpaceBytes() {
  std::ifstream statm("/proc/self/statm");
  uint64_t pages = 0;
  statm >> pages;
  return rlim_t(pages * uint64_t(sysconf(_SC_PAGESIZE)));
}

// The address-space cap of a case child. A normal build caps the child at kMemoryBytes in total. ASAN reserves terabytes
// of shadow and allocator space at start, so a total cap of 2 GiB makes each of its mmap calls fail. Under ASAN the child
// may add kMemoryBytes to what it has, the same rule as the runtime helper (constraint_xgr.cc, CompileChild).
rlim_t ChildMemoryCap() { return kAsan ? AddressSpaceBytes() + kMemoryBytes : kMemoryBytes; }

std::vector<std::string> CharTokens() {
  std::vector<std::string> tokens;
  for (int c = 32; c < 127; ++c) tokens.push_back(std::string(1, char(c)));
  tokens.push_back("\t");
  tokens.push_back("\n");
  tokens.push_back("<|end|>");
  return tokens;
}

std::string Repeat(const std::string& text, int count) {
  std::string out;
  out.reserve(text.size() * size_t(count));
  for (int i = 0; i < count; ++i) out += text;
  return out;
}

CompileStatus AwaitCompile(ConstraintService& service, const ConstraintSpec& spec) {
  for (;;) {
    auto status = CompileConstraint(service, spec);
    if (status.state != CompileState::kCompiling) return status;
    std::this_thread::yield();
  }
}

bool OversizedSpecRejectedPreQueue() {
  constexpr auto message = "constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB";
  const ConstraintSpec large{"json_schema", std::string(kMaxSpecBytes + 1, ' ')};
  auto vocab = MakeConstraintVocab(CharTokens(), 97);
  auto service = StartConstraintService([vocab] { return vocab; });
  const auto status = CompileConstraint(*service, large);
  if (status.state != CompileState::kRefused || status.message != message) return false;
  try {
    OpenCompiledConstraint(*service, large);
    return false;
  } catch (const ConstraintError& error) {
    if (std::string(error.what()) != message) return false;
  }
  try {
    MakeConstraint(*vocab, large);
    return false;
  } catch (const ConstraintError& error) {
    return std::string(error.what()) == message;
  }
}

ConstraintSpec NumberSchema(size_t i) {
  return {"json_schema", "{\"const\":" + std::to_string(i) + "}"};
}

bool UnpolledFailuresDoNotLockOutCompile() {
  std::binary_semaphore started(0), resume(0);
  const auto failure = HelperMessage(HelperStatus::kHelper);
  auto service = StartConstraintService([&, attempts = size_t{0}]() mutable {
    if (++attempts > kCompileCompletions + 2) return MakeConstraintVocab(CharTokens(), 97);
    started.release();
    if (attempts == 1) resume.acquire();
    throw ConstraintError(failure);
  });
  // Block the loader so both the running and the queued key get a poll before completion.
  const auto running = NumberSchema(0), queued = NumberSchema(1);
  assert(CompileConstraint(*service, running).state == CompileState::kCompiling);
  started.acquire();
  assert(CompileConstraint(*service, queued).state == CompileState::kCompiling);
  assert(CompileConstraint(*service, running).state == CompileState::kCompiling);
  assert(CompileConstraint(*service, queued).state == CompileState::kCompiling);
  resume.release();
  started.acquire();
  for (size_t i = 0; i < kCompileCompletions; ++i) {
    if (CompileConstraint(*service, NumberSchema(i + 2)).state != CompileState::kCompiling) return false;
    started.acquire();
  }
  // The successful load comes after all failed loads in FIFO order.
  if (AwaitCompile(*service, {"json_object", ""}).state != CompileState::kReady) return false;
  for (const auto& spec : {running, queued, NumberSchema(4)}) {
    const auto result = CompileConstraint(*service, spec);
    if (result.state != CompileState::kRefused || result.message != failure) return false;
  }
  return AwaitCompile(*service, NumberSchema(2)).state == CompileState::kReady &&
         AwaitCompile(*service, NumberSchema(3)).state == CompileState::kReady;
}

size_t LiveBytes() {
#if defined(__SANITIZE_ADDRESS__)
  return __sanitizer_get_current_allocated_bytes();
#else
  return 0;
#endif
}

bool WithinCacheBudget(size_t before) {
  constexpr size_t limit = size_t(16) << 20;
  const auto after = LiveBytes();
  if (before) std::printf("Live bytes before: %zu, after: %zu (limit: +%zu)\n", before, after, limit);
  return after < before + limit;
}

bool RefusalCacheDigestMemoryBound() {
  auto service = StartConstraintService([] { return MakeConstraintVocab(CharTokens(), 97); });
  const auto invalid = [](size_t i) {
    ConstraintSpec spec{"json_object", std::to_string(i)};
    spec.spec.resize(kMaxSpecBytes, ' ');
    return spec;
  };
  const size_t before = LiveBytes();
  for (size_t i = 0; i < kRefusalCacheEntries; ++i) {
    const auto status = AwaitCompile(*service, invalid(i));
    assert(status.state == CompileState::kRefused && status.message == HelperMessage(HelperStatus::kSpec));
  }
  const bool bounded = WithinCacheBudget(before);
  // A hit protects the first entry, so the next insertion evicts the second one.
  assert(CompileConstraint(*service, invalid(0)).state == CompileState::kRefused);
  assert(AwaitCompile(*service, invalid(kRefusalCacheEntries)).state == CompileState::kRefused);
  return bounded && CompileConstraint(*service, invalid(0)).state == CompileState::kRefused &&
         CompileConstraint(*service, invalid(1)).state == CompileState::kCompiling;
}

bool GrammarCacheDigestMemoryBoundAndDomainSeparation() {
  auto vocab = MakeConstraintVocab(CharTokens(), 97);
  const size_t before = LiveBytes();
  for (size_t i = 0; i < kGrammarCacheEntries; ++i) {
    auto spec = NumberSchema(i);
    spec.spec.resize(kMaxSpecBytes, ' ');
    assert(!MakeConstraint(*vocab, spec)->counts.cache_hit);
  }
  assert(ConstraintCacheEntries(*vocab) == kGrammarCacheEntries);
  const bool bounded = WithinCacheBudget(before);
  auto spec = NumberSchema(0);
  assert(!MakeConstraint(*vocab, spec)->counts.cache_hit);
  spec.reasoning = true;
  assert(!MakeConstraint(*vocab, spec)->counts.cache_hit);
  spec.require_answer = true;
  assert(MakeConstraint(*vocab, spec)->counts.cache_hit);
  // These fields concatenate to the same bytes as the original key without length framing.
  try {
    MakeConstraint(*vocab, {"json_schem", "a" + spec.spec});
    return false;
  } catch (const ConstraintError& error) {
    return bounded && std::string(error.what()) == HelperMessage(HelperStatus::kKind);
  }
}

struct Case {
  const char* name;
  ConstraintSpec spec;
};

// True when the child compiled the spec or refused it with a ConstraintError in time.
bool Survives(const Case& c, std::string& how) {
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid < 0) {
    how = "fork failed";
    return false;
  }
  if (pid == 0) {
    const rlim_t cap = ChildMemoryCap();
    rlimit memory{cap, cap};
    setrlimit(RLIMIT_AS, &memory);
    alarm(kDeadlineSeconds);
    try {
      auto vocab = MakeConstraintVocab(CharTokens(), 97);
      MakeConstraint(*vocab, c.spec);
    } catch (const ConstraintError&) {
    }
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return true;
  if (WIFSIGNALED(status))
    how = WTERMSIG(status) == SIGALRM ? "over the deadline" : std::string("signal ") + strsignal(WTERMSIG(status));
  else
    how = "exit " + std::to_string(WEXITSTATUS(status));
  return false;
}
}  // namespace

int main() {
  if (kAsan) std::puts("NOTE: ASAN build: each case child may add 2 GiB of address space to its start size (not 2 GiB in total)");
  const std::string nest = Repeat("(", 40000) + "a" + Repeat(")", 40000);
  const std::string star = Repeat("(", 20000) + "a" + Repeat(")*", 20000);
  const std::vector<Case> cases = {
      // The control: an ordinary pattern compiles.
      {"control pattern", {"json_schema", R"({"type":"string","pattern":"^[a-z]{1,16}$"})", false}},
      {"pattern nested 40000", {"json_schema", R"({"type":"string","pattern":")" + nest + R"("})", false}},
      {"pattern nested quantifiers 20000", {"json_schema", R"({"type":"string","pattern":")" + star + R"("})", false}},
      {"pattern in an object property",
       {"json_schema", R"({"type":"object","properties":{"q":{"type":"string","pattern":")" + nest + R"("}},"required":["q"]})",
        false}},
      {"pattern in a strict tool parameter (structural tag)",
       {"structural_tag",
        R"({"type":"structural_tag","format":{"type":"tag","begin":"<tool_call>\n<function=f>\n","content":{"type":"sequence","elements":[{"type":"sequence","elements":[{"type":"const_string","value":"<parameter=q>\n"},{"type":"json_schema","json_schema":{"type":"object","properties":{"r":{"type":"string","pattern":")" +
            nest + R"("}}},"max_whitespace_cnt":16},{"type":"const_string","value":"\n</parameter>\n"}]}]},"end":"</function>\n</tool_call>"}})",
        false}},
      {"bounded repeat (a|b|c){1,5000}", {"json_schema", R"({"type":"string","pattern":"(a|b|c){1,5000}"})", false}},
  };
  int failed = 0;
  for (const auto& c : cases) {
    std::string how;
    if (Survives(c, how)) {
      std::printf("PASS: hostile spec: %s\n", c.name);
    } else {
      std::printf("FAIL: hostile spec: %s (%s)\n", c.name, how.c_str());
      ++failed;
    }
  }
  const auto check = [&](const char* name, bool ok) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failed;
  };
  check("OversizedSpecRejectedPreQueue", OversizedSpecRejectedPreQueue());
  check("UnpolledFailuresDoNotLockOutCompile", UnpolledFailuresDoNotLockOutCompile());
  check("RefusalCacheDigestMemoryBound", RefusalCacheDigestMemoryBound());
  check("GrammarCacheDigestMemoryBoundAndDomainSeparation", GrammarCacheDigestMemoryBoundAndDomainSeparation());
  if (failed) {
    std::printf("FAIL: constraint_hostile: %d cases\n", failed);
    return 1;
  }
  std::puts("PASS: constraint_hostile");
}
