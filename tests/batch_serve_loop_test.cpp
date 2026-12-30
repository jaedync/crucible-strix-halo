// The batched serve loop after the serve-line refactor (engine/serve/batch_serve_loop.h) against the old CLI code
// (tests/batch_serve_loop_old.h, a verbatim copy of the old engine/serve/batched_serve.h blocks), on the CPU mock engine.
// The proof that the CLI's stdout and stderr did not change:
// - Both versions run the same command script through a ServeLineReader, with stdout and stderr replaced by streams
//   that record each write. stdout is fully buffered with a large buffer, so a recorded write is one fflush: equal
//   chunk lists mean equal bytes and equal flush points.
// - Timing numbers (engine_s and the *_seconds fields) are masked: they differ between any two runs.
// - The ready line, the admission refusal and the start error text are compared for several inputs.
// The engine setup (Start) needs the GPU; its lines are the same calls in the same order (engine/serve/batched_serve.h).
#include "batch_mock_engine.h"
#include "../engine/serve/batch_serve_loop.h"
#include "batch_serve_loop_old.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);  \
      std::abort();                                                                  \
    }                                                                                \
  } while (0)

namespace {

// The mock engine of the batch session tests plus the profile calls of the loop. poison_at: the Nth ForwardBatch call
// (a plain decode step) returns an invalid token, which poisons the session. fatal_at: the Nth ForwardBatch call
// reports a HIP failure (crucible::HipFailed), as HIP_OK does.
struct LoopEngine : MockEngine {
  int batch_calls = 0, poison_at = 0, fatal_at = 0;
  void EnableProfile(bool on) { std::fprintf(stderr, "mock profile on=%d\n", int(on)); }
  void Report(int every) { std::fprintf(stderr, "mock report every=%d\n", every); }
  std::vector<int> ForwardBatch(const std::vector<int>& ids, const std::vector<int>& slots) {
    ++batch_calls;
    if (batch_calls == fatal_at) crucible::HipFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "mock step");
    if (batch_calls == poison_at) forced_greedy = -1;
    return MockEngine::ForwardBatch(ids, slots);
  }
};

// A FILE whose writes are recorded. A write is one flush of the stream's buffer (or a full buffer).
struct Recorder {
  std::vector<std::string> writes;
  static ssize_t Write(void* cookie, const char* data, size_t size) {
    static_cast<Recorder*>(cookie)->writes.emplace_back(data, size);
    return ssize_t(size);
  }
  FILE* Open() {
    cookie_io_functions_t io{};
    io.write = &Recorder::Write;
    FILE* file = fopencookie(this, "w", io);
    CHECK(file);
    CHECK(setvbuf(file, nullptr, _IOFBF, size_t(1) << 24) == 0);  // larger than every script's output
    return file;
  }
  std::string All() const {
    std::string text;
    for (const auto& write : writes) text += write;
    return text;
  }
};

struct Captured {
  Recorder out, err;
  int status = -1;
};

// Runs f with stdout and stderr replaced by recorders (glibc's stdout and stderr are assignable).
template <class F>
Captured Capture(F&& f) {
  Captured result;
  FILE* const saved_out = stdout;
  FILE* const saved_err = stderr;
  stdout = result.out.Open();
  stderr = result.err.Open();
  try {
    result.status = f();
  } catch (...) {
    std::fclose(stdout);
    std::fclose(stderr);
    stdout = saved_out;
    stderr = saved_err;
    throw;
  }
  std::fclose(stdout);
  std::fclose(stderr);
  stdout = saved_out;
  stderr = saved_err;
  return result;
}

std::string Mask(const std::string& text) {
  static const std::regex timing(R"re("(engine_s|prefill_seconds|decode_seconds|restore_seconds|capture_seconds)":[-+0-9.eE]+)re");
  return std::regex_replace(text, timing, "\"$1\":T");
}

std::vector<std::string> Masked(const std::vector<std::string>& writes) {
  std::vector<std::string> out;
  for (const auto& write : writes) out.push_back(Mask(write));
  return out;
}

// An input file that holds the script (a memfd: no file on disk).
int ScriptFd(const std::vector<std::string>& lines, bool last_newline = true) {
  const int fd = memfd_create("serve-script", 0);
  CHECK(fd >= 0);
  std::string text;
  for (size_t i = 0; i < lines.size(); ++i) text += lines[i] + (i + 1 < lines.size() || last_newline ? "\n" : "");
  CHECK(write(fd, text.data(), text.size()) == ssize_t(text.size()));
  CHECK(lseek(fd, 0, SEEK_SET) == 0);
  return fd;
}

constexpr int kContext = 64;

struct Run {
  LoopEngine engine;
  crucible::BatchSession<LoopEngine> session;
  explicit Run(int poison_at = 0, int fatal_at = 0) : session(engine, 2) {
    engine.prefill_rows = 12;  // more than 8 rows: an interleaved prefill runs verify passes (InterleaveAllowed)
    engine.poison_at = poison_at;
    engine.fatal_at = fatal_at;
  }
};

Captured RunOld(const std::vector<std::string>& script, int poison_at, bool last_newline) {
  Run run(poison_at);
  const int fd = ScriptFd(script, last_newline);
  crucible::ServeLineReader reader(fd, crucible::ServeLineBytes(kContext));
  Captured result = Capture([&] { return old_serve::ServeLines(run.engine, run.session, kContext, reader); });
  close(fd);
  return result;
}

Captured RunNew(const std::vector<std::string>& script, int poison_at, bool last_newline) {
  Run run(poison_at);
  const int fd = ScriptFd(script, last_newline);
  crucible::ServeLineReader reader(fd, crucible::ServeLineBytes(kContext));
  Captured result = Capture([&] {
    crucible::StdoutServeOutput out;
    crucible::BatchCommandLoop<LoopEngine> loop(run.engine, run.session, kContext, out);
    return crucible::RunServeLines(reader, loop) ? 0 : 1;
  });
  close(fd);
  return result;
}

void CheckSame(const Captured& old_run, const Captured& new_run) {
  const auto old_out = Masked(old_run.out.writes), new_out = Masked(new_run.out.writes);
  if (old_out != new_out || old_run.err.All() != new_run.err.All() || old_run.status != new_run.status) {
    std::fprintf(stderr, "old status %d, new status %d\n--- old stdout (%zu writes)\n", old_run.status, new_run.status,
                 old_out.size());
    for (const auto& write : old_out) std::fprintf(stderr, "[%s]\n", write.c_str());
    std::fprintf(stderr, "--- new stdout (%zu writes)\n", new_out.size());
    for (const auto& write : new_out) std::fprintf(stderr, "[%s]\n", write.c_str());
    std::fprintf(stderr, "--- old stderr\n%s--- new stderr\n%s", old_run.err.All().c_str(), new_run.err.All().c_str());
    CHECK(false);
  }
}

std::string Open(int id, const std::string& ids, int max_tokens, const std::string& extra = "") {
  return "{\"op\":\"open\",\"request_id\":" + std::to_string(id) + ",\"request\":{\"ids\":[" + ids +
         "],\"max_tokens\":" + std::to_string(max_tokens) + ",\"spec\":0" + extra + "}}";
}

// Every op and every error path that the mock can reach.
std::vector<std::string> FullScript() {
  return {
      "{\"op\":\"ping\"}",
      Open(1, "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13", 8),
      Open(2, "3,4", 20),
      "{\"op\":\"prefill\",\"request_id\":2}",
      // An interleaved prefill: request 1's chunk with verify passes for request 2.
      "{\"op\":\"prefill\",\"request_id\":1,\"request_ids\":[2],\"every\":8}",
      "{\"op\":\"prefill\",\"request_id\":1}",
      "{\"op\":\"prefill\",\"request_id\":1}",
      "{\"op\":\"step\",\"request_ids\":[1,2]}",
      "{\"op\":\"verify_step\",\"request_ids\":[1,2]}",
      "{\"op\":\"verify_step\",\"request_ids\":[1]}",
      "{\"op\":\"verify_step\",\"request_ids\":[2]}",
      "{\"op\":\"verify_step\",\"request_ids\":[1,2]}",
      "{\"op\":\"spec_step\",\"request_id\":1}",
      "{\"op\":\"step\",\"request_ids\":[1,2]}",
      "{\"op\":\"step\",\"request_ids\":[1,2]}",
      "{\"op\":\"step\",\"request_ids\":[2]}",
      "{\"op\":\"close\",\"request_id\":1}",
      "{\"op\":\"close\",\"request_id\":99}",
      Open(3, "5", 1, ",\"top_logprobs\":2"),
      "{\"op\":\"prefill\",\"request_id\":3}",
      Open(6, "7,8", 3, ",\"temperature\":0.7,\"seed\":5"),
      "{\"op\":\"prefill\",\"request_id\":6}",
      "{\"op\":\"step\",\"request_ids\":[6]}",
      "{\"op\":\"step\",\"request_ids\":[6]}",
      Open(4, "1", 2, ",\"tenant\":\"bad tenant!\""),
      "{\"op\":\"stage\",\"request\":{\"ids\":[1,2],\"max_tokens\":1,\"spec\":0,\"tenant\":\"bad tenant!\"}}",
      "{\"op\":\"stage\",\"request\":{\"ids\":[1,2],\"max_tokens\":1,\"spec\":0}}",
      "{\"op\":\"nope\"}",
      "not json",
      "{\"op\":\"ping\",\"request_id\":1}",
      std::string(crucible::ServeLineBytes(kContext) + 5, 'x'),
      "",
      Open(5, "9,9,9", 2, ",\"stop_ids\":[11]"),
      "{\"op\":\"prefill\",\"request_id\":5}",
      "{\"op\":\"step\",\"request_ids\":[5]}",
      "{\"op\":\"ping\"}",
  };
}

void TestCommandLoopBytesMatchTheOldCode() {
  // CRUCIBLE_SERVE_PROFILE=2: the profile lines of verify_step (stderr) are part of the comparison.
  CHECK(setenv("CRUCIBLE_SERVE_PROFILE", "2", 1) == 0);
  for (const bool last_newline : {true, false}) {
    const auto script = FullScript();
    const Captured old_run = RunOld(script, 0, last_newline);
    const Captured new_run = RunNew(script, 0, last_newline);
    CheckSame(old_run, new_run);
    CHECK(new_run.status == 0);
    // The script reaches every kind of line (else the comparison proves less than it claims).
    const std::string out = new_run.out.All();
    for (const char* kind : {"\"event\":\"opened\"", "\"event\":\"token\"", "\"event\":\"done\"",
                             "\"event\":\"error\",\"error\"", "\"event\":\"batch_part\"", "\"event\":\"staged\"",
                             "\"cursor\":", "\"logprobs\":", "\"recoverable\":true", "\"recoverable\":false",
                             "\"op\":\"ping\"", "\"op\":\"close\"", "\"op\":\"verify_step\"", "\"op\":\"\""})
      if (out.find(kind) == std::string::npos) {
        std::fprintf(stderr, "the script output has no %s:\n%s", kind, out.c_str());
        CHECK(false);
      }
    if (new_run.err.All().find("mock report every=2") == std::string::npos) std::fprintf(stderr, "%s\n---\n%s", out.c_str(), new_run.err.All().c_str());
    CHECK(new_run.err.All().find("mock report every=2") != std::string::npos);
    CHECK(new_run.out.writes.size() > script.size());  // a flush per command, plus the interleaved parts
  }
  CHECK(unsetenv("CRUCIBLE_SERVE_PROFILE") == 0);
}

void TestPoisonedSessionStopsTheLoopAsBefore() {
  // The 2nd plain decode step returns an invalid token: the session is poisoned, the loop stops (exit status 1), and
  // the lines after it are not read.
  const std::vector<std::string> script = {
      Open(1, "1,2", 8), "{\"op\":\"prefill\",\"request_id\":1}", "{\"op\":\"step\",\"request_ids\":[1]}",
      "{\"op\":\"step\",\"request_ids\":[1]}", "{\"op\":\"ping\"}", "{\"op\":\"ping\"}"};
  const Captured old_run = RunOld(script, 2, true);
  const Captured new_run = RunNew(script, 2, true);
  CheckSame(old_run, new_run);
  CHECK(new_run.status == 1);
  CHECK(new_run.out.All().find("\"op\":\"ping\"") == std::string::npos);
}

// The ready event of the old printf and of BatchReadyLine.
struct ReadyEngine {
  int prefill_rows = 0, loop_passes = 0;
  bool ablate = false;
  int PrefillRows() const { return prefill_rows; }
  bool AblateRequests() const { return ablate; }
  bool LoopRequests() const { return loop_passes > 0; }
  int LoopMaxPasses() const { return loop_passes; }
};

void TestReadyLineNamesTheFork() {
  crucible::BatchReadyFields ready;
  ready.append = true;
  const std::string without = crucible::BatchReadyLine(ready);
  CHECK(without.find("fork") == std::string::npos);
  CHECK(without.find("cache_breakpoints") == std::string::npos);
  ready.fork = true;
  std::string with = crucible::BatchReadyLine(ready);
  const std::string field = R"("fork":true,)";
  const auto at = with.find(field);
  CHECK(at != std::string::npos);
  CHECK(with.erase(at, field.size()) == without);
  ready.kv_pool = true;
  const std::string paged = crucible::BatchReadyLine(ready);
  CHECK(paged.find(R"("kv_pool":true,"kv_pool_release":true,"cache_breakpoints":true)") != std::string::npos);
}

void TestReadyLineIncludesPeftLoraMetadata() {
  crucible::BatchReadyFields stock;
  const std::string stock_line = crucible::BatchReadyLine(stock);
  CHECK(stock_line.find("lora_sha256") == std::string::npos);
  CHECK(stock_line.find("lora_rank") == std::string::npos);
  CHECK(stock_line.find("lora_registered_modules") == std::string::npos);
  CHECK(stock_line.find("lora_active_modules") == std::string::npos);

  crucible::BatchReadyFields with_lora;
  with_lora.lora_sha256 = std::string(64, 'a');
  with_lora.lora_rank = 32;
  with_lora.lora_registered_modules = 190;
  with_lora.lora_active_modules = 80;
  const std::string lora_line = crucible::BatchReadyLine(with_lora);
  const std::string expected_fields =
      R"(,"lora_sha256":")" + with_lora.lora_sha256 +
      R"(","lora_rank":32,"lora_registered_modules":190,"lora_active_modules":80)";
  CHECK(lora_line.find(expected_fields) != std::string::npos);
  // Zero-delta adapter still exposes identity digest with active_modules == 0.
  with_lora.lora_active_modules = 0;
  const std::string zero_line = crucible::BatchReadyLine(with_lora);
  CHECK(zero_line.find(R"("lora_active_modules":0)") != std::string::npos);
}

void TestReadyLineMatchesTheOldCode() {
  int cases = 0;
  for (const bool disk : {false, true})
    for (const bool ablate : {false, true})
      for (const int loop_passes : {0, 3})
        for (const std::string fit : {std::string(), std::string("{\"step\":\"cache\",\"cache_mib\":12}")}) {
          ReadyEngine engine{4096, loop_passes, ablate};
          const int context = 262144, streams = 3;
          const std::string contexts = "262144,262144,8192";
          const Captured old_run = Capture([&] {
            old_serve::Ready(engine, context, streams, contexts, disk, fit);
            return 0;
          });
          const Captured new_run = Capture([&] {
            crucible::BatchReadyFields ready;
            ready.context = context;
            ready.streams = streams;
            ready.prefill_rows = engine.PrefillRows();
            ready.slot_contexts = contexts;
            ready.line_bytes = crucible::ServeLineBytes(context);
            ready.model = crucible::ReadyModelJson();
            ready.state_disk = disk;
            ready.ablate_request = engine.AblateRequests();
            ready.loop = engine.LoopRequests()
                ? (",\"loop_request\":1,\"loop_max_passes\":" + std::to_string(engine.LoopMaxPasses())) : "";
            ready.constraint = crucible::BatchReadyConstraintField();
            ready.output_sampling = crucible::BatchReadyOutputSamplingField();
            ready.fit = fit;
            crucible::StdoutServeOutput out;
            out.Line(crucible::BatchReadyLine(ready));
            out.Flush();
            return 0;
          });
          CHECK(new_run.out.writes.size() == 1);
          auto compatible = new_run;
          auto& line = compatible.out.writes.front();
          const std::string capability = R"("prefill_interleave":true,)";
          const auto pos = line.find(capability);
          CHECK(pos != std::string::npos);
          line.erase(pos, capability.size());
          CheckSame(old_run, compatible);
          ++cases;
        }
  CHECK(cases == 16);
}

void TestStartErrorsMatchTheOldCode() {
  const std::vector<std::function<int()>> bodies = {
      [] { return 0; },
      [] { return 2; },
      [] () -> int { throw crucible::AdmissionRefused("batch memory does not fit: \"x\"\nline two"); },
      [] () -> int { throw std::invalid_argument("--streams must be 1..8"); },
      [] () -> int { throw std::runtime_error("checkpoint error: missing"); },
  };
  for (const auto& body : bodies) {
    const Captured old_run = Capture([&] { return old_serve::Guard(body); });
    const Captured new_run = Capture([&] {
      crucible::StdoutServeOutput out;
      return crucible::BatchedServeGuard(out, body);
    });
    CheckSame(old_run, new_run);
  }
}

// New behavior for the C ABI (no CLI change): inside a FatalScope(kThrow) a HIP failure leaves Handle and the guard as
// a FatalError, with no error event and no batch_end (the CLI exits at that point).
void TestFatalErrorLeavesTheLoop() {
  Run run(0, 1);
  struct Lines : crucible::BatchServeOutput {
    std::vector<std::string> lines;
    void Line(std::string_view line) override { lines.emplace_back(line); }
    void Flush() override { lines.emplace_back("<flush>"); }
  } out;
  crucible::BatchCommandLoop<LoopEngine> loop(run.engine, run.session, kContext, out);
  CHECK(loop.Handle(Open(1, "1,2", 8), false));
  CHECK(loop.Handle("{\"op\":\"prefill\",\"request_id\":1}", false));
  const size_t before = out.lines.size();
  bool fatal = false;
  try {
    const crucible::FatalScope scope(crucible::FatalMode::kThrow);
    crucible::BatchedServeGuard(out, [&] { return loop.Handle("{\"op\":\"step\",\"request_ids\":[1]}", false) ? 0 : 1; });
  } catch (const crucible::FatalError& error) {
    fatal = error.Kind() == crucible::FatalKind::kDevice && error.ExitCode() == 1;
  }
  CHECK(fatal);
  CHECK(out.lines.size() == before);
}

void TestPdQueueControlIsPrivateAndStrict() {
  Run run;
  struct Lines : crucible::BatchServeOutput {
    std::vector<std::string> lines;
    bool fail_capacity = false;
    void Line(std::string_view line) override {
      if (fail_capacity && line.find("pd_capacity") != std::string_view::npos) throw std::bad_alloc();
      lines.emplace_back(line);
    }
    void Flush() override {}
  } out;
  crucible::BatchCommandLoop<LoopEngine> loop(run.engine, run.session, kContext, out);
  const std::string ticket(64, 'a');
  const auto command = [&](const std::string& op) {
    return R"({"op":")" + op + R"(","ticket":")" + ticket + (op == "pd_reserve" ? R"(","rows":7,"mtp":1})" : R"("})");
  };
  CHECK(loop.Handle(command("pd_reserve"), false));
  CHECK(out.lines.at(0).find("PD queue is disabled") != std::string::npos);
  out.lines.clear();
  crucible::BatchCacheHooks hooks;
  bool accepted = true;
  hooks.pd_reserve = [&](const std::string& t, size_t rows, bool mtp) { CHECK(t == ticket && rows == 7 && mtp); return accepted; };
  hooks.pd_cancel = [&](const std::string& t) { CHECK(t == ticket); accepted = false; };
  run.session.SetCacheHooks(std::move(hooks));
  CHECK(loop.Handle(command("pd_reserve"), false));
  CHECK(loop.Handle(command("pd_cancel"), false));
  CHECK(loop.Handle(command("pd_reserve"), false));
  CHECK(out.lines.size() == 5);
  CHECK(out.lines[0] == R"({"event":"pd_capacity","accepted":true})");
  CHECK(out.lines[1].find(R"("event":"batch_end","op":"pd_reserve")") != std::string::npos);
  CHECK(out.lines[2].find(R"("event":"batch_end","op":"pd_cancel")") != std::string::npos);
  CHECK(out.lines[3] == R"({"event":"pd_capacity","accepted":false})");
  accepted = true;
  out.fail_capacity = true;
  CHECK(loop.Handle(command("pd_reserve"), false));
  CHECK(!accepted);  // Sending the response failed after reservation. Roll it back.
  CHECK(out.lines[out.lines.size() - 2].find(R"("recoverable":true)") != std::string::npos);
  out.fail_capacity = false;
  for (const auto* bad : {R"({"op":"pd_reserve"})", R"({"op":"pd_cancel","ticket":"x"})",
                          R"({"op":"pd_cancel","ticket":42})", R"({"op":"pd_reserve","ticket":"a","job":1})"}) {
    CHECK(loop.Handle(bad, false));
    CHECK(out.lines[out.lines.size() - 2].find(R"("event":"error")") != std::string::npos);
  }
  CHECK(loop.Handle(std::string(R"({"op":"pd_reserve","ticket":")") + ticket + R"(","rows":0,"mtp":0})", false));
  CHECK(out.lines[out.lines.size()-2].find("invalid PD reservation rows") != std::string::npos);
  CHECK(loop.Handle(std::string(R"({"op":"pd_reserve","ticket":")") + ticket + R"(","rows":1,"mtp":2})", false));
  CHECK(out.lines[out.lines.size()-2].find("invalid PD reservation mtp") != std::string::npos);
  for (const auto& line : out.lines) CHECK(line.find(ticket) == std::string::npos);
}

}  // namespace

int main() {
  TestPdQueueControlIsPrivateAndStrict();
  TestCommandLoopBytesMatchTheOldCode();
  TestPoisonedSessionStopsTheLoopAsBefore();
  TestReadyLineMatchesTheOldCode();
  TestReadyLineNamesTheFork();
  TestReadyLineIncludesPeftLoraMetadata();
  TestStartErrorsMatchTheOldCode();
  TestFatalErrorLeavesTheLoop();
  std::puts("batch_serve_loop_test: all tests pass");
  return 0;
}
