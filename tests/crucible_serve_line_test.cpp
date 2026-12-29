// The serve-line functions of the engine C ABI (crucible_serve_*, engine/ffi/crucible_c_api.h) on the CPU fake library,
// whose serve line relays to server/tests/fake_batch_engine.py (engine/ffi/serve_relay.cc). The checks: the line
// order, start failures and their exit statuses, the owner thread, reentrancy, argument checks, a poisoned loop, an
// engine that ends, a throwing sink, and a stop during work. Needs python3 (the fake engine uses the standard library).
#include "../engine/ffi/crucible_c_api.h"

#include <dirent.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <latch>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

thread_local long g_serve_alloc_left = -1;

[[gnu::noinline]] void* operator new(size_t bytes) {
  if (g_serve_alloc_left == 0) throw std::bad_alloc();
  if (g_serve_alloc_left > 0) --g_serve_alloc_left;
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}

[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  if (g_serve_alloc_left == 0) return nullptr;
  if (g_serve_alloc_left > 0) --g_serve_alloc_left;
  return std::malloc(bytes ? bytes : 1);
}

[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

#ifndef CRUCIBLE_REPO_ROOT
#error "the Makefile sets CRUCIBLE_REPO_ROOT"
#endif

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);  \
      std::abort();                                                                  \
    }                                                                                \
  } while (0)
#define CHECK_RC(expr, want)                                                                              \
  do {                                                                                                    \
    const int32_t rc_ = (expr);                                                                           \
    if (rc_ != (want)) {                                                                                  \
      std::fprintf(stderr, "%s:%d: %s returned %d, want %d (%s)\n", __FILE__, __LINE__, #expr, int(rc_), \
                   int(want), LastError().c_str());                                                       \
      std::abort();                                                                                       \
    }                                                                                                     \
  } while (0)

namespace {

std::string LastError() {
  const size_t n = crucible_last_error(nullptr, 0);
  std::string text(n + 1, '\0');
  crucible_last_error(text.data(), text.size());
  text.resize(n);
  return text;
}

// The stderr text (of this process and its children) while it lives, in a temporary file.
class StderrCapture {
 public:
  StderrCapture() {
    std::fflush(stderr);
    saved_ = dup(2);
    CHECK(saved_ >= 0);
    const int file = mkstemp(path_);
    CHECK(file >= 0);
    CHECK(dup2(file, 2) == 2);
    close(file);
  }
  std::string Take() {
    std::fflush(stderr);
    CHECK(dup2(saved_, 2) == 2);
    close(saved_);
    saved_ = -1;
    std::ifstream in(path_);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    unlink(path_);
    return text;
  }
  ~StderrCapture() {
    if (saved_ >= 0) Take();
  }

 private:
  char path_[32] = "/tmp/serve_line_stderr.XXXXXX";
  int saved_ = -1;
};

// The FAKE_* switches of one test: set before the start (the child copies the environment), removed after.
class Env {
 public:
  explicit Env(std::vector<std::pair<std::string, std::string>> values) : values_(std::move(values)) {
    CHECK(setenv("FAKE_SERVE_COMMAND", "python3 -I " CRUCIBLE_REPO_ROOT "/tests/fake_batch_engine.py", 1) == 0);
    for (const auto& [name, value] : values_) CHECK(setenv(name.c_str(), value.c_str(), 1) == 0);
  }
  ~Env() {
    for (const auto& value : values_) unsetenv(value.first.c_str());
    unsetenv("FAKE_SERVE_COMMAND");
  }

 private:
  std::vector<std::pair<std::string, std::string>> values_;
};

struct Lines {
  std::vector<std::string> lines;
  size_t mark = 0;
  bool nul_ok = true;
  // The lines since the last call.
  std::vector<std::string> Take() {
    std::vector<std::string> out(lines.begin() + long(mark), lines.end());
    mark = lines.size();
    return out;
  }
};

void Collect(const char* line, size_t length, void* user_data) {
  auto* lines = static_cast<Lines*>(user_data);
  lines->nul_ok &= line[length] == '\0' && std::strlen(line) == length;
  lines->lines.emplace_back(line, length);
}

bool Has(const std::string& line, const char* text) { return line.find(text) != std::string::npos; }

struct Args {
  std::vector<const char*> words;
  crucible_serve_cfg_t cfg{};
  explicit Args(std::vector<const char*> w = {"--streams", "2", "--ctx", "128"}) : words(std::move(w)) {
    cfg.struct_size = sizeof cfg;
    cfg.checkpoint = "/no/checkpoint";
    cfg.args = words.data();
    cfg.n_args = words.size();
  }
};

crucible_serve_t* Start(Lines& lines, const Args& args = Args()) {
  crucible_serve_t* serve = nullptr;
  int32_t exit_status = -1;
  CHECK_RC(crucible_serve_start(&args.cfg, Collect, &lines, &serve, &exit_status), CRUCIBLE_OK);
  CHECK(serve && exit_status == 0);
  return serve;
}

int32_t Command(crucible_serve_t* serve, const std::string& line) {
  return crucible_serve_command(serve, line.data(), line.size());
}

const std::string kOpen = R"({"op":"open","request_id":1,"request":{"ids":[1,2,3,4,5],"max_tokens":3,"spec":0}})";

void TestStartCommandStop() {
  Env env({{"FAKE_PING", "1"}, {"FAKE_PREFILL_ROWS", "2"}});
  Lines lines;
  crucible_serve_t* serve = Start(lines);
  auto got = lines.Take();
  CHECK(got.size() == 1 && Has(got[0], "\"event\": \"ready\"") && Has(got[0], "\"streams\": 2"));
  CHECK_RC(Command(serve, R"({"op":"ping"})"), CRUCIBLE_OK);
  got = lines.Take();
  CHECK(got.size() == 1 && Has(got[0], "\"batch_end\"") && Has(got[0], "\"ping\""));
  CHECK_RC(Command(serve, kOpen), CRUCIBLE_OK);
  got = lines.Take();
  CHECK(got.size() == 2 && Has(got[0], "\"opened\"") && Has(got[1], "\"op\": \"open\""));
  int prefills = 0;
  for (bool token = false; !token; ++prefills) {
    CHECK_RC(Command(serve, R"({"op":"prefill","request_id":1})"), CRUCIBLE_OK);
    got = lines.Take();
    CHECK(Has(got.back(), "\"batch_end\""));
    for (const auto& line : got) token |= Has(line, "\"token\"");
    CHECK(prefills < 5);
  }
  CHECK(prefills == 3);  // 5 prompt rows in chunks of 2
  bool done = false;
  while (!done) {
    CHECK_RC(Command(serve, R"({"op":"step","request_ids":[1]})"), CRUCIBLE_OK);
    for (const auto& line : lines.Take()) done |= Has(line, "\"done\"");
  }
  CHECK_RC(Command(serve, R"({"op":"open","request_id":2,"request":{"ids":[4],"max_tokens":3,"spec":0}})"),
           CRUCIBLE_OK);
  CHECK_RC(Command(serve, R"({"op":"close","request_id":2})"), CRUCIBLE_OK);
  got = lines.Take();
  CHECK(got.size() == 3 && Has(got[2], "\"op\": \"close\""));
  int32_t exit_status = -1;
  CHECK_RC(crucible_serve_stop(serve, &exit_status), CRUCIBLE_OK);
  CHECK(exit_status == 0);
  CHECK(lines.nul_ok);
  CHECK_RC(crucible_serve_stop(nullptr, &exit_status), CRUCIBLE_OK);
  CHECK(exit_status == 0);
}

void TestStartArgumentChecks() {
  Env env({});
  Lines lines;
  crucible_serve_t* serve = reinterpret_cast<crucible_serve_t*>(&lines);
  int32_t exit_status = -1;
  Args args;
  CHECK_RC(crucible_serve_start(nullptr, Collect, &lines, &serve, &exit_status), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(exit_status == 2);
  CHECK_RC(crucible_serve_start(&args.cfg, nullptr, &lines, &serve, &exit_status), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(serve == nullptr);
  for (const uint32_t size : {uint32_t(4), uint32_t(sizeof(crucible_serve_cfg_t) + 8)}) {
    Args sized;
    sized.cfg.struct_size = size;
    CHECK_RC(crucible_serve_start(&sized.cfg, Collect, &lines, &serve, &exit_status), CRUCIBLE_E_ABI);
  }
  Args no_streams({"--ctx", "128"});
  CHECK_RC(crucible_serve_start(&no_streams.cfg, Collect, &lines, &serve, &exit_status), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(exit_status == 2 && LastError().find("--streams") != std::string::npos);
  Args null_arg({"--streams", nullptr});
  CHECK_RC(crucible_serve_start(&null_arg.cfg, Collect, &lines, &serve, &exit_status), CRUCIBLE_E_INVALID_ARGUMENT);
  Args empty;
  empty.cfg.checkpoint = "";
  CHECK_RC(crucible_serve_start(&empty.cfg, Collect, &lines, &serve, &exit_status), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(lines.lines.empty());
  // NULL exit_status is allowed.
  CHECK_RC(crucible_serve_start(&no_streams.cfg, Collect, &lines, &serve, nullptr), CRUCIBLE_E_INVALID_ARGUMENT);
}

void TestStartFailures() {
  Lines lines;
  crucible_serve_t* serve = nullptr;
  int32_t exit_status = -1;
  Args args;
  {
    // The relay needs its command. The child shell reads it (engine/switches.h is the engine's only environment
    // reader): without it the shell says so on stderr and exits 2, as a CLI with a bad switch.
    CHECK(unsetenv("FAKE_SERVE_COMMAND") == 0);
    StderrCapture capture;
    const int32_t rc = crucible_serve_start(&args.cfg, Collect, &lines, &serve, &exit_status);
    const std::string stderr_text = capture.Take();  // before a CHECK, so that its message shows
    CHECK_RC(rc, CRUCIBLE_E_CONFIG);
    CHECK(serve == nullptr && exit_status == 2);
    CHECK(stderr_text.find("the fake serve line needs FAKE_SERVE_COMMAND") != std::string::npos);
    CHECK(lines.Take().empty());
  }
  {
    // An admission refusal: its line reaches the sink, then the start fails with the CLI's exit status 4.
    Env env({{"FAKE_ADMISSION_REFUSED", "1"}});
    CHECK_RC(crucible_serve_start(&args.cfg, Collect, &lines, &serve, &exit_status), CRUCIBLE_E_REFUSED);
    CHECK(serve == nullptr && exit_status == 4);
    const auto got = lines.Take();
    CHECK(got.size() == 1 && Has(got[0], "\"admission_refused\""));
  }
  {
    // An engine that ends before its ready event keeps its exit status.
    CHECK(setenv("FAKE_SERVE_COMMAND", "sh -c 'echo started; exit 3' sh", 1) == 0);
    CHECK_RC(crucible_serve_start(&args.cfg, Collect, &lines, &serve, &exit_status), CRUCIBLE_E_ENGINE);
    CHECK(serve == nullptr && exit_status == 3);
    CHECK(lines.Take() == std::vector<std::string>{"started"});
    CHECK(setenv("FAKE_SERVE_COMMAND", "sh -c 'exit 2' sh", 1) == 0);
    CHECK_RC(crucible_serve_start(&args.cfg, Collect, &lines, &serve, &exit_status), CRUCIBLE_E_CONFIG);
    CHECK(exit_status == 2);
    CHECK(unsetenv("FAKE_SERVE_COMMAND") == 0);
  }
}

void TestOwnerThreadAndArguments() {
  Env env({{"FAKE_PING", "1"}});
  Lines lines;
  crucible_serve_t* serve = Start(lines);
  lines.Take();
  int32_t command_rc = 0, stop_rc = 0, exit_status = 77;
  std::thread([&] {
    command_rc = Command(serve, R"({"op":"ping"})");
    stop_rc = crucible_serve_stop(serve, &exit_status);
  }).join();
  CHECK(command_rc == CRUCIBLE_E_WRONG_THREAD && stop_rc == CRUCIBLE_E_WRONG_THREAD);
  CHECK(exit_status == 77);  // the handle stays, and the exit status does not change
  CHECK(lines.Take().empty());
  CHECK_RC(crucible_serve_command(nullptr, "x", 1), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(crucible_serve_command(serve, nullptr, 3), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK_RC(Command(serve, "{\"op\":\"ping\"}\n{\"op\":\"ping\"}"), CRUCIBLE_E_INVALID_ARGUMENT);
  CHECK(lines.Take().empty());
  CHECK_RC(Command(serve, R"({"op":"ping"})"), CRUCIBLE_OK);  // the loop goes on after refused arguments
  CHECK(lines.Take().size() == 1);
  CHECK_RC(crucible_serve_stop(serve, &exit_status), CRUCIBLE_OK);
  CHECK(exit_status == 0);
}

struct Reentry {
  crucible_serve_t* serve = nullptr;
  int32_t command_rc = 0, stop_rc = 0, start_rc = 0;
  int calls = 0;
};

void CallBack(const char*, size_t, void* user_data) {
  auto* r = static_cast<Reentry*>(user_data);
  if (!r->serve) return;  // the ready line of the start
  ++r->calls;
  r->command_rc = crucible_serve_command(r->serve, "{}", 2);
  int32_t exit_status = 0;
  r->stop_rc = crucible_serve_stop(r->serve, &exit_status);
  Args args;
  crucible_serve_t* other = nullptr;
  r->start_rc = crucible_serve_start(&args.cfg, Collect, nullptr, &other, &exit_status);
}

void TestReentrantCallsAreRefused() {
  Env env({{"FAKE_PING", "1"}});
  Reentry r;
  Args args;
  crucible_serve_t* serve = nullptr;
  CHECK_RC(crucible_serve_start(&args.cfg, CallBack, &r, &serve, nullptr), CRUCIBLE_OK);
  r.serve = serve;
  CHECK_RC(Command(serve, R"({"op":"ping"})"), CRUCIBLE_OK);
  CHECK(r.calls == 1);
  CHECK(r.command_rc == CRUCIBLE_E_REENTRANT && r.stop_rc == CRUCIBLE_E_REENTRANT && r.start_rc == CRUCIBLE_E_REENTRANT);
  r.serve = nullptr;
  CHECK_RC(crucible_serve_stop(serve, nullptr), CRUCIBLE_OK);
}

// Nested operations on a sibling handle succeed inside another handle's sink, while the outer handle and
// crucible_serve_start remain guarded against reentrancy after the sibling returns.
void TestNestedSiblingServePreservesOuterReentrancyGuard() {
  Env env({{"FAKE_PING", "1"}});
  Lines sibling_lines;
  crucible_serve_t* sibling = Start(sibling_lines);
  sibling_lines.Take();
  struct Nested {
    crucible_serve_t* outer = nullptr;
    crucible_serve_t* sibling = nullptr;
    int32_t sib_cmd_rc = -99, sib_stop_rc = -99, sib_exit = -1;
    int32_t outer_cmd_rc = 0, outer_stop_rc = 0, start_rc = 0;
    int calls = 0;
  } nested;
  nested.sibling = sibling;
  auto sink = [](const char*, size_t, void* ud) {
    auto* n = static_cast<Nested*>(ud);
    if (!n->outer) return;  // ready line during outer start
    ++n->calls;
    n->sib_cmd_rc = Command(n->sibling, R"({"op":"ping"})");
    n->sib_stop_rc = crucible_serve_stop(n->sibling, &n->sib_exit);
    if (n->sib_stop_rc == CRUCIBLE_OK) n->sibling = nullptr;
    n->outer_cmd_rc = Command(n->outer, R"({"op":"ping"})");
    int32_t ignored_exit = 0;
    n->outer_stop_rc = crucible_serve_stop(n->outer, &ignored_exit);
    Args args;
    crucible_serve_t* third = nullptr;
    n->start_rc = crucible_serve_start(&args.cfg, Collect, nullptr, &third, &ignored_exit);
  };
  Args args;
  crucible_serve_t* outer = nullptr;
  CHECK_RC(crucible_serve_start(&args.cfg, sink, &nested, &outer, nullptr), CRUCIBLE_OK);
  nested.outer = outer;
  CHECK_RC(Command(outer, R"({"op":"ping"})"), CRUCIBLE_OK);
  nested.outer = nullptr;
  CHECK_RC(crucible_serve_stop(outer, nullptr), CRUCIBLE_OK);
  if (nested.sibling) CHECK_RC(crucible_serve_stop(nested.sibling, nullptr), CRUCIBLE_OK);
  CHECK(nested.calls == 1);
  CHECK(nested.sib_cmd_rc == CRUCIBLE_OK);
  CHECK(nested.sib_stop_rc == CRUCIBLE_OK && nested.sib_exit == 0);
  CHECK(sibling_lines.Take().size() == 1);
  CHECK(nested.outer_cmd_rc == CRUCIBLE_E_REENTRANT);
  CHECK(nested.outer_stop_rc == CRUCIBLE_E_REENTRANT);
  CHECK(nested.start_rc == CRUCIBLE_E_REENTRANT);
}

void TestPoisonedLoopEnds() {
  // A failed prompt end (#29): its error line comes after the batch_end of the prefill, and the engine exits 1.
  Env env({{"FAKE_SETTLE_ERROR", "1"}, {"FAKE_PING", "1"}});
  Lines lines;
  crucible_serve_t* serve = Start(lines);
  lines.Take();
  CHECK_RC(Command(serve, kOpen), CRUCIBLE_OK);
  CHECK_RC(Command(serve, R"({"op":"prefill","request_id":1})"), CRUCIBLE_OK);
  auto got = lines.Take();
  CHECK(Has(got.back(), "\"batch_end\""));
  // The relay sees the error line and the end of the engine at the next call (the pipe's order).
  CHECK_RC(Command(serve, R"({"op":"ping"})"), CRUCIBLE_E_POISONED);
  got = lines.Take();
  CHECK(got.size() == 1 && Has(got[0], "prompt end failed") && Has(got[0], "\"recoverable\": false"));
  CHECK_RC(Command(serve, R"({"op":"ping"})"), CRUCIBLE_E_POISONED);
  CHECK(lines.Take().empty());
  int32_t exit_status = -1;
  CHECK_RC(crucible_serve_stop(serve, &exit_status), CRUCIBLE_E_POISONED);
  CHECK(exit_status == 1);
}

void TestEngineThatEndsAfterReady() {
  Env env({{"FAKE_EXIT_AFTER_READY", "0"}});
  Lines lines;
  crucible_serve_t* serve = Start(lines);
  CHECK_RC(Command(serve, R"({"op":"ping"})"), CRUCIBLE_E_POISONED);
  int32_t exit_status = -1;
  CHECK_RC(crucible_serve_stop(serve, &exit_status), CRUCIBLE_E_POISONED);
  CHECK(exit_status == 1);
}

void TestRequestErrorEventKeepsTheLoop() {
  Env env({{"FAKE_REJECT_TOKEN", "5"}, {"FAKE_PING", "1"}});
  Lines lines;
  crucible_serve_t* serve = Start(lines);
  lines.Take();
  CHECK_RC(Command(serve, kOpen), CRUCIBLE_OK);
  const auto got = lines.Take();
  CHECK(got.size() == 2 && Has(got[0], "\"error\"") && Has(got[0], "fixture request rejected"));
  CHECK_RC(Command(serve, R"({"op":"ping"})"), CRUCIBLE_OK);
  CHECK_RC(crucible_serve_stop(serve, nullptr), CRUCIBLE_OK);
}

struct Thrower {
  Lines lines;
  bool thrown = false;
};

void ThrowOnBatchEnd(const char* line, size_t length, void* user_data) {
  auto* t = static_cast<Thrower*>(user_data);
  t->lines.lines.emplace_back(line, length);
  if (!t->thrown && Has(t->lines.lines.back(), "\"opened\"")) {
    t->thrown = true;
    throw std::runtime_error("sink failure");
  }
}

void TestThrowingSinkKeepsTheLoop() {
  Env env({{"FAKE_PING", "1"}});
  Thrower t;
  Args args;
  crucible_serve_t* serve = nullptr;
  CHECK_RC(crucible_serve_start(&args.cfg, ThrowOnBatchEnd, &t, &serve, nullptr), CRUCIBLE_OK);
  t.lines.Take();
  CHECK_RC(Command(serve, kOpen), CRUCIBLE_E_UNKNOWN);
  const auto got = t.lines.Take();  // every line of the command, also after the throw
  CHECK(got.size() == 2 && Has(got[1], "\"batch_end\""));
  CHECK_RC(Command(serve, R"({"op":"ping"})"), CRUCIBLE_OK);
  CHECK_RC(crucible_serve_stop(serve, nullptr), CRUCIBLE_OK);
}

// The sink holds the owner inside a live command. A timeout on another thread cannot free the handle.
void TestTimeoutDuringPrefill() {
  Env env({{"FAKE_PREFILL_ROWS", "2"}});
  struct Gate {
    std::latch in_pass{1}, resume{1};
    crucible_serve_t* serve = nullptr;
  } gate;
  std::thread owner([&] {
    Args args;
    auto sink = [](const char* data, size_t size, void* context) {
      const std::string line(data, size);
      if (!Has(line, "\"batch_end\"") || !Has(line, "\"prefill\"")) return;
      auto& sync = *static_cast<Gate*>(context);
      sync.in_pass.count_down();
      sync.resume.wait();
    };
    CHECK_RC(crucible_serve_start(&args.cfg, sink, &gate, &gate.serve, nullptr), CRUCIBLE_OK);
    CHECK_RC(Command(gate.serve, kOpen), CRUCIBLE_OK);
    CHECK_RC(Command(gate.serve, R"({"op":"prefill","request_id":1})"), CRUCIBLE_OK);
    CHECK_RC(crucible_serve_stop(gate.serve, nullptr), CRUCIBLE_OK);
  });
  gate.in_pass.wait();
  int32_t exit_status = -1;
  CHECK_RC(crucible_serve_stop(gate.serve, &exit_status), CRUCIBLE_E_WRONG_THREAD);
  CHECK(exit_status == -1);
  gate.resume.count_down();
  owner.join();
}

void TestStopDuringWork() {
  // Two requests mid-prefill and mid-decode: the stop ends the input, the engine flushes and exits 0.
  Env env({{"FAKE_PREFILL_ROWS", "2"}, {"FAKE_FLUSH_DELAY", "0.2"}});
  Lines lines;
  crucible_serve_t* serve = Start(lines);
  CHECK_RC(Command(serve, kOpen), CRUCIBLE_OK);
  CHECK_RC(Command(serve, R"({"op":"open","request_id":2,"request":{"ids":[7],"max_tokens":9,"spec":0}})"),
           CRUCIBLE_OK);
  CHECK_RC(Command(serve, R"({"op":"prefill","request_id":2})"), CRUCIBLE_OK);
  CHECK_RC(Command(serve, R"({"op":"prefill","request_id":1})"), CRUCIBLE_OK);
  CHECK_RC(Command(serve, R"({"op":"step","request_ids":[2]})"), CRUCIBLE_OK);
  lines.Take();
  int32_t exit_status = -1;
  CHECK_RC(crucible_serve_stop(serve, &exit_status), CRUCIBLE_OK);
  CHECK(exit_status == 0);
}

int CountOpenFds() {
  DIR* dir = opendir("/proc/self/fd");
  CHECK(dir != nullptr);
  int count = 0;
  while (readdir(dir) != nullptr) ++count;
  closedir(dir);
  return count;
}

// CRU-L1: OOM during RelayServe::Start must close both socketpair fds without leaking fds[1].
void TestRelayStartOomDoesNotLeakPipeFd() {
  Env env({{"FAKE_PING", "1"}});
  const int baseline_fds = CountOpenFds();
  Args args({"--streams", "1", "--ctx", "128", "--extra-long-flag-name-for-heap-alloc", "value-exceeding-sso-capacity"});
  bool saw_failure = false;
  for (long countdown = 0; countdown <= 20; ++countdown) {
    Lines lines;
    crucible_serve_t* serve = nullptr;
    int32_t exit_status = -1;
    g_serve_alloc_left = countdown;
    const int32_t rc = crucible_serve_start(&args.cfg, Collect, &lines, &serve, &exit_status);
    g_serve_alloc_left = -1;
    if (rc == CRUCIBLE_OK) {
      CHECK(serve != nullptr);
      CHECK_RC(crucible_serve_stop(serve, &exit_status), CRUCIBLE_OK);
    } else {
      saw_failure = true;
      CHECK(serve == nullptr);
    }
    CHECK(CountOpenFds() == baseline_fds);
  }
  CHECK(saw_failure);
}

// CRU-L1: RelayServe::ReadLine must cap line length instead of growing buffer_ without bound.
void TestRelayOversizedLineIsRejected() {
  // Emit ready, then write a 20 MiB line followed by batch_end; without a cap, Command would return CRUCIBLE_OK.
  CHECK(setenv("FAKE_SERVE_COMMAND",
               "python3 -I -c \"import sys; print('{\\\"event\\\":\\\"ready\\\"}', flush=True); "
               "sys.stdin.readline(); sys.stdout.write('x' * (20 * 1024 * 1024) + '\\n'); "
               "print('{\\\"event\\\":\\\"batch_end\\\",\\\"op\\\":\\\"ping\\\"}', flush=True); "
               "sys.stdin.readline()\"",
               1) == 0);
  Lines lines;
  crucible_serve_t* serve = Start(lines);
  lines.Take();
  const int32_t rc = Command(serve, R"({"op":"ping"})");
  CHECK_RC(rc, CRUCIBLE_E_POISONED);
  CHECK(LastError().find("limit") != std::string::npos || LastError().find("exceeded") != std::string::npos);
  int32_t exit_status = -1;
  CHECK_RC(crucible_serve_stop(serve, &exit_status), CRUCIBLE_E_POISONED);
  CHECK(exit_status != 0);
  CHECK(unsetenv("FAKE_SERVE_COMMAND") == 0);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  if (only == "l1-cap") {
    TestRelayOversizedLineIsRejected();
    return 0;
  }
  TestStartCommandStop();
  TestStartArgumentChecks();
  TestStartFailures();
  TestOwnerThreadAndArguments();
  TestReentrantCallsAreRefused();
  TestNestedSiblingServePreservesOuterReentrancyGuard();
  TestPoisonedLoopEnds();
  TestEngineThatEndsAfterReady();
  TestRequestErrorEventKeepsTheLoop();
  TestThrowingSinkKeepsTheLoop();
  TestTimeoutDuringPrefill();
  TestStopDuringWork();
  TestRelayStartOomDoesNotLeakPipeFd();
  TestRelayOversizedLineIsRejected();
  std::puts("crucible_serve_line_test: all tests pass");
  return 0;
}
