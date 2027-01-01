// Deterministic fault-injection tests for engine/runtime/fatal.h and engine/ffi/crucible_c_api.cc.
// Covers OOM during HIP error handling (CRU-H7), OOM in ServeOperation and crucible_serve_stop (CRU-H8),
// OOM in crucible_session_open and interleaved prefill PART_END (CRU-M1), and load unwind HIP failures,
// stale TLS last_error, and callback reentrancy in load/start (CRU-M6).
#include "../engine/ffi/crucible_c_api.cc"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// ASan-safe std::malloc-forwarding thread-local OOM injector (negative disables injection).
thread_local long g_alloc_left = -1;
thread_local long g_alloc_failed = 0;

[[gnu::noinline]] void* operator new(size_t bytes) {
  if (g_alloc_left == 0) {
    ++g_alloc_failed;
    throw std::bad_alloc();
  }
  if (g_alloc_left > 0) --g_alloc_left;
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}

[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  if (g_alloc_left == 0) {
    ++g_alloc_failed;
    return nullptr;
  }
  if (g_alloc_left > 0) --g_alloc_left;
  return std::malloc(bytes ? bytes : 1);
}

[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      g_alloc_left = -1;                                                               \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);    \
      std::abort();                                                                    \
    }                                                                                  \
  } while (0)

#define CHECK_RC(expr, want)                                                                              \
  do {                                                                                                    \
    const int32_t rc_ = (expr);                                                                           \
    if (rc_ != (want)) {                                                                                  \
      g_alloc_left = -1;                                                                                  \
      std::fprintf(stderr, "%s:%d: %s returned %d, want %d (%s)\n", __FILE__, __LINE__, #expr, int(rc_), \
                   int(want), LastError().c_str());                                                       \
      std::abort();                                                                                       \
    }                                                                                                     \
  } while (0)

namespace {

struct OomGuard {
  explicit OomGuard(long countdown) { g_alloc_left = countdown; }
  ~OomGuard() { g_alloc_left = -1; }
  OomGuard(const OomGuard&) = delete;
  OomGuard& operator=(const OomGuard&) = delete;
};

std::string LastError() {
  const long saved = g_alloc_left;
  g_alloc_left = -1;
  const size_t n = crucible_last_error(nullptr, 0);
  std::string text(n + 1, '\0');
  crucible_last_error(text.data(), text.size());
  text.resize(n);
  g_alloc_left = saved;
  return text;
}

enum class FaultMode {
  kNone,
  kHipFailInStep,
  kLaunchFailInStep,
  kHipCleanupInStep,
  kHipFailAfterThrowInLoad,
  kHipFailInLoad,
  kHipFailInEngineFree,
  kLongExceptionInStep,
  kServeThrowInCommand,
  kServeBadAllocInFinish,
  kServeEmitLineInCommand,
  kServeEndsInCommand,
  kArmOomAfterBackendOpen,
};

struct FaultControl {
  FaultMode mode = FaultMode::kNone;
  long oom_before_hip = -1;
  std::atomic<int> live_serves{0};
  std::atomic<int> serve_finishes{0};
  int serve_exit = 0;
  bool serve_answers = false;  // kServeEndsInCommand gives its batch_end line first, as a shutdown command does
};

FaultControl g_ctrl;

class MockSession final : public crucible::ffi::SessionBackend {
 public:
  explicit MockSession(int slots) : slots_(slots) {}

  crucible::ffi::SessionInfo Info() const override { return {slots_, 64, 4, 4}; }
  bool Poisoned() const override { return false; }

  crucible::ffi::Events Open(uint64_t id, const crucible::ffi::OpenRequest&) override {
    if (active_.contains(id)) throw std::invalid_argument("duplicate request ID");
    if (int(active_.size()) >= slots_) throw std::invalid_argument("all sequence slots are in use");
    crucible::ffi::Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_context = 64;
    crucible::ffi::Events out;
    out.push_back(ev);
    active_.insert(id);
    if (g_ctrl.mode == FaultMode::kArmOomAfterBackendOpen) g_alloc_left = 0;
    return out;
  }

  crucible::ffi::Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int,
                                const crucible::ffi::PartCallback& part) override {
    if (!active_.contains(id)) throw std::invalid_argument("inactive request");
    if (!decoders.empty() && part) {
      crucible::ffi::Event tok;
      tok.kind = CRUCIBLE_EVENT_TOKEN;
      tok.request_id = decoders[0];
      tok.token = 42;
      part({tok});
    }
    return {};
  }

  crucible::ffi::Events Step(const std::vector<uint64_t>&) override {
    if (g_ctrl.mode == FaultMode::kLaunchFailInStep) {
      if (g_ctrl.oom_before_hip >= 0) g_alloc_left = g_ctrl.oom_before_hip;
      crucible::ThrowHipError("model", "mock_step_launch", "hipErrorIllegalAddress");
    }
    if (g_ctrl.mode == FaultMode::kHipFailInStep) {
      if (g_ctrl.oom_before_hip >= 0) g_alloc_left = g_ctrl.oom_before_hip;
      crucible::HipFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "mock_step_hip");
    }
    if (g_ctrl.mode == FaultMode::kHipCleanupInStep) {
      if (g_ctrl.oom_before_hip >= 0) g_alloc_left = g_ctrl.oom_before_hip;
      crucible::HipCleanupFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "mock_step_cleanup");
      return {};
    }
    if (g_ctrl.mode == FaultMode::kLongExceptionInStep) {
      std::runtime_error err("this is a long engine failure message exceeding standard SSO capacity by far");
      g_alloc_left = 0;
      throw err;
    }
    return {};
  }

  crucible::ffi::Events VerifyStep(const std::vector<uint64_t>&) override { return {}; }
  crucible::ffi::Events SpecStep(uint64_t) override { return {}; }
  void Settle() override {}
  void Close(uint64_t id) override {
    if (active_.erase(id) == 0) throw std::invalid_argument("close of inactive request");
  }

 private:
  int slots_ = 1;
  std::set<uint64_t> active_;
};

class MockEngine final : public crucible::ffi::EngineBackend {
 public:
  explicit MockEngine(bool fail_free) : fail_free_(fail_free) {}
  ~MockEngine() override {
    if (fail_free_) {
      crucible::HipCleanupFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "mock_engine_free");
    }
  }

  crucible::ffi::EngineInfo Info() const override {
    crucible::ffi::EngineInfo info;
    info.vocab = 100;
    info.context = 64;
    info.prefill_rows = 4;
    info.eos = 2;
    info.layers = 2;
    info.hidden = 8;
    info.fake = true;
    return info;
  }

  std::unique_ptr<crucible::ffi::SessionBackend> CreateSession(const crucible::ffi::SessionConfig& cfg) override {
    return std::make_unique<MockSession>(cfg.slots);
  }

  void CopyLogits(int, int rows, float* dst) override {
    std::fill_n(dst, size_t(rows) * 100u, 0.0f);
  }

  int LogitRows() const override { return 4; }

 private:
  bool fail_free_ = false;
};

class MockServe final : public crucible::ffi::ServeBackend {
 public:
  explicit MockServe(crucible::ffi::LineSink sink) : sink_(std::move(sink)) {
    ++g_ctrl.live_serves;
    sink_(R"({"event":"ready"})");
  }
  ~MockServe() override { --g_ctrl.live_serves; }

  std::optional<int> Command(std::string_view) override {
    if (g_ctrl.mode == FaultMode::kServeThrowInCommand) {
      std::runtime_error err("mock serve command failure exceeding SSO threshold for testing");
      g_alloc_left = 0;
      throw err;
    }
    if (g_ctrl.mode == FaultMode::kServeEmitLineInCommand) {
      sink_(R"({"event":"batch_end","op":"ping"})");
    }
    if (g_ctrl.mode == FaultMode::kServeEndsInCommand) {
      if (g_ctrl.serve_answers) sink_(R"({"event":"batch_end","op":"shutdown"})");
      return g_ctrl.serve_exit;
    }
    return std::nullopt;
  }

  int Finish() override {
    ++g_ctrl.serve_finishes;
    if (g_ctrl.mode == FaultMode::kServeBadAllocInFinish) {
      g_alloc_left = 0;
      throw std::bad_alloc();
    }
    return 0;
  }

 private:
  crucible::ffi::LineSink sink_;
};

crucible_load_cfg_t MakeLoadCfg(const char* ckpt = "mock") {
  crucible_load_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.checkpoint = ckpt;
  cfg.context = 64;
  cfg.prefill_rows = -1;
  cfg.mtp_window = -1;
  return cfg;
}

crucible_open_req_t MakeOpenReq(const std::vector<int>& ids) {
  crucible_open_req_t req{};
  req.struct_size = sizeof req;
  req.ids = ids.data();
  req.n_ids = ids.size();
  req.max_tokens = 4;
  req.stop_mode = CRUCIBLE_STOP_LIST;
  req.top_p = 1.0;
  req.repetition_penalty = 1.0;
  return req;
}

void NoopEventCb(const crucible_event_t*, void*) {}
void NoopLineCb(const char*, size_t, void*) {}

// CRU-H7: OOM inside HipFailed string formatting or MapException must still poison engine & session and return DEVICE.
void TestCruH7HipFailedOomPoisonsEngineAndSession() {
  // Normal throwing HipFailed (no OOM) must throw FatalError(kDevice) without changing RecordedDeviceFailures().
  {
    const unsigned long before = crucible::RecordedDeviceFailures();
    crucible::FatalScope scope(crucible::FatalMode::kThrow);
    bool caught = false;
    try {
      crucible::HipFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "mock_no_oom_hip");
    } catch (const crucible::FatalError& err) {
      caught = (err.Kind() == crucible::FatalKind::kDevice);
    }
    CHECK(caught);
    CHECK(crucible::RecordedDeviceFailures() == before);
  }

  // Include a successful allocation path, plus OOM during both error formatting and status mapping.
  const auto check_failure = [](FaultMode mode, long countdown) {
    g_ctrl.mode = FaultMode::kNone;
    g_ctrl.oom_before_hip = -1;
    crucible_load_cfg_t lcfg = MakeLoadCfg();
    crucible_engine_t* engine = nullptr;
    CHECK_RC(crucible_engine_load(&lcfg, &engine), CRUCIBLE_OK);
    crucible_session_cfg_t scfg{};
    scfg.struct_size = sizeof scfg;
    scfg.slots = 1;
    crucible_session_t* session = nullptr;
    CHECK_RC(crucible_session_create(engine, &scfg, &session), CRUCIBLE_OK);

    g_ctrl.mode = mode;
    g_ctrl.oom_before_hip = countdown;
    const uint64_t id = 1;
    int32_t rc = crucible_session_step(session, &id, 1, NoopEventCb, nullptr);
    g_alloc_left = -1;
    g_ctrl.mode = FaultMode::kNone;
    CHECK_RC(rc, CRUCIBLE_E_DEVICE);
    // Both session and engine must be poisoned after HIP failure despite OOM.
    CHECK_RC(crucible_session_step(session, &id, 1, NoopEventCb, nullptr), CRUCIBLE_E_POISONED);
    std::vector<float> logits(100, 0.0f);
    CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_POISONED);
    CHECK_RC(crucible_session_free(session), CRUCIBLE_OK);
    CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
  };
  for (long countdown = -1; countdown <= 6; ++countdown) {
    check_failure(FaultMode::kHipFailInStep, countdown);
    check_failure(FaultMode::kLaunchFailInStep, countdown);
  }

  // HipCleanupFailed under immediate OOM must also poison both session and engine and return CRUCIBLE_E_DEVICE.
  {
    g_ctrl.mode = FaultMode::kNone;
    crucible_load_cfg_t lcfg = MakeLoadCfg();
    crucible_engine_t* engine = nullptr;
    CHECK_RC(crucible_engine_load(&lcfg, &engine), CRUCIBLE_OK);
    crucible_session_cfg_t scfg{};
    scfg.struct_size = sizeof scfg;
    scfg.slots = 1;
    crucible_session_t* session = nullptr;
    CHECK_RC(crucible_session_create(engine, &scfg, &session), CRUCIBLE_OK);

    g_ctrl.mode = FaultMode::kHipCleanupInStep;
    g_ctrl.oom_before_hip = 0;
    const uint64_t id = 1;
    int32_t rc = crucible_session_step(session, &id, 1, NoopEventCb, nullptr);
    g_alloc_left = -1;
    g_ctrl.mode = FaultMode::kNone;
    CHECK_RC(rc, CRUCIBLE_E_DEVICE);
    CHECK_RC(crucible_session_step(session, &id, 1, NoopEventCb, nullptr), CRUCIBLE_E_POISONED);
    std::vector<float> logits(100, 0.0f);
    CHECK_RC(crucible_engine_copy_logits(engine, 0, 1, logits.data(), logits.size()), CRUCIBLE_E_POISONED);
    CHECK_RC(crucible_session_free(session), CRUCIBLE_OK);
    CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
  }
}

// CRU-H8: OOM in ServeOperation must still mark serve->ended, and OOM in crucible_serve_stop must preserve ownership.
void TestCruH8ServeOperationAndStopOom() {
  const char* args[] = {"--streams", "1"};
  crucible_serve_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.checkpoint = "mock";
  cfg.args = args;
  cfg.n_args = 2;

  // Part 1: ServeOperation OOM during catch formatting must still mark serve->ended and prevent Finish().
  {
    g_ctrl.mode = FaultMode::kNone;
    g_ctrl.serve_finishes = 0;
    crucible_serve_t* serve = nullptr;
    int32_t exit_status = -1;
    CHECK_RC(crucible_serve_start(&cfg, NoopLineCb, nullptr, &serve, &exit_status), CRUCIBLE_OK);
    CHECK(g_ctrl.live_serves.load() == 1);

    g_ctrl.mode = FaultMode::kServeThrowInCommand;
    int32_t rc = crucible_serve_command(serve, R"({"op":"ping"})", 13);
    g_alloc_left = -1;
    g_ctrl.mode = FaultMode::kNone;
    CHECK_RC(rc, CRUCIBLE_E_POISONED);

    // Subsequent command must see ended loop (CRUCIBLE_E_POISONED), not run again.
    CHECK_RC(crucible_serve_command(serve, R"({"op":"ping"})", 13), CRUCIBLE_E_POISONED);

    // Stop under OOM must still free serve, preserve exit_status == 1, and skip Finish().
    exit_status = -1;
    {
      OomGuard oom(0);
      rc = crucible_serve_stop(serve, &exit_status);
    }
    CHECK_RC(rc, CRUCIBLE_E_POISONED);
    CHECK(exit_status == 1);
    CHECK(g_ctrl.serve_finishes.load() == 0);
    CHECK(g_ctrl.live_serves.load() == 0);
  }

  // Part 2: Reentrant and wrong-thread crucible_serve_stop under OOM must not leak/corrupt stopped flag.
  {
    struct ReenterCtx {
      crucible_serve_t* serve = nullptr;
      int32_t stop_rc = 0;
      int32_t stop_exit = 77;
      bool ran = false;
    } ctx;
    auto sink = [](const char*, size_t, void* ud) {
      auto* c = static_cast<ReenterCtx*>(ud);
      if (!c->serve) return;
      c->ran = true;
      OomGuard oom(0);
      c->stop_rc = crucible_serve_stop(c->serve, &c->stop_exit);
    };
    g_ctrl.mode = FaultMode::kServeEmitLineInCommand;
    crucible_serve_t* serve = nullptr;
    CHECK_RC(crucible_serve_start(&cfg, sink, &ctx, &serve, nullptr), CRUCIBLE_OK);
    ctx.serve = serve;
    CHECK_RC(crucible_serve_command(serve, R"({"op":"ping"})", 13), CRUCIBLE_OK);
    CHECK(ctx.ran);
    CHECK_RC(ctx.stop_rc, CRUCIBLE_E_REENTRANT);
    CHECK(ctx.stop_exit == 77);
    CHECK(g_ctrl.live_serves.load() == 1);

    // Wrong-thread stop under OOM must return CRUCIBLE_E_WRONG_THREAD and leave exit_status untouched.
    int32_t wt_rc = 0;
    int32_t wt_exit = 88;
    std::thread([&] {
      OomGuard oom(0);
      wt_rc = crucible_serve_stop(serve, &wt_exit);
    }).join();
    CHECK_RC(wt_rc, CRUCIBLE_E_WRONG_THREAD);
    CHECK(wt_exit == 88);
    CHECK(g_ctrl.live_serves.load() == 1);

    // Normal stop where Finish() throws bad_alloc under OOM must free serve and return CRUCIBLE_E_POISONED.
    ctx.serve = nullptr;
    g_ctrl.mode = FaultMode::kServeBadAllocInFinish;
    int32_t exit_status = -1;
    int32_t stop_rc = crucible_serve_stop(serve, &exit_status);
    g_alloc_left = -1;
    g_ctrl.mode = FaultMode::kNone;
    CHECK_RC(stop_rc, CRUCIBLE_E_POISONED);
    CHECK(exit_status == 1);
    CHECK(g_ctrl.live_serves.load() == 0);
  }
}

// A loop that ended refuses every line, also a malformed one. A shutdown is no failure: the stop after it still flushes
// the states and reports success.
void TestCommandsOfAnEndedLoop() {
  const char* args[] = {"--streams", "1"};
  crucible_serve_cfg_t cfg{};
  cfg.struct_size = sizeof cfg;
  cfg.checkpoint = "mock";
  cfg.args = args;
  cfg.n_args = 2;
  // A shutdown, a poisoned session, and a loop that ended without an answer.
  const struct { int exit; bool answers; } ends[] = {{0, true}, {1, true}, {0, false}};
  for (const auto& [exit, answers] : ends) {
    const bool shutdown = exit == 0 && answers;
    g_ctrl.mode = FaultMode::kNone;
    g_ctrl.serve_finishes = 0;
    g_ctrl.serve_exit = exit;
    g_ctrl.serve_answers = answers;
    crucible_serve_t* serve = nullptr;
    CHECK_RC(crucible_serve_start(&cfg, NoopLineCb, nullptr, &serve, nullptr), CRUCIBLE_OK);
    CHECK_RC(crucible_serve_command(serve, "{\n}", 3), CRUCIBLE_E_INVALID_ARGUMENT);
    CHECK_RC(crucible_serve_command(serve, nullptr, 1), CRUCIBLE_E_INVALID_ARGUMENT);
    g_ctrl.mode = FaultMode::kServeEndsInCommand;
    CHECK_RC(crucible_serve_command(serve, "{}", 2), shutdown ? CRUCIBLE_OK : CRUCIBLE_E_POISONED);
    // The malformed lines come first: no valid line has to tell the handle that the loop ended.
    CHECK_RC(crucible_serve_command(serve, "{\n}", 3), CRUCIBLE_E_POISONED);
    CHECK((LastError().find("shutdown") != std::string::npos) == shutdown);
    CHECK_RC(crucible_serve_command(serve, nullptr, 1), CRUCIBLE_E_POISONED);
    CHECK_RC(crucible_serve_command(serve, "{}", 2), CRUCIBLE_E_POISONED);
    int32_t status = -1;
    CHECK_RC(crucible_serve_stop(serve, &status), shutdown ? CRUCIBLE_OK : CRUCIBLE_E_POISONED);
    CHECK(status == exit && g_ctrl.serve_finishes.load() == (shutdown ? 1 : 0) && g_ctrl.live_serves.load() == 0);
  }

  // A sink that throws in the shutdown command: the loop ended all the same, and the stop still flushes.
  g_ctrl.mode = FaultMode::kNone;
  g_ctrl.serve_finishes = g_ctrl.serve_exit = 0;
  g_ctrl.serve_answers = true;
  crucible_serve_t* serve = nullptr;
  const auto throwing = [](const char* line, size_t length, void*) {
    if (std::string_view(line, length).find("shutdown") != std::string_view::npos) throw std::runtime_error("sink");
  };
  CHECK_RC(crucible_serve_start(&cfg, throwing, nullptr, &serve, nullptr), CRUCIBLE_OK);
  g_ctrl.mode = FaultMode::kServeEndsInCommand;
  CHECK_RC(crucible_serve_command(serve, "{}", 2), CRUCIBLE_E_UNKNOWN);
  CHECK(LastError().find("ended the loop") != std::string::npos);
  CHECK_RC(crucible_serve_command(serve, "{}", 2), CRUCIBLE_E_POISONED);
  CHECK_RC(crucible_serve_stop(serve, nullptr), CRUCIBLE_OK);
  CHECK(g_ctrl.serve_finishes.load() == 1);
  g_ctrl.serve_answers = false;
  g_ctrl.mode = FaultMode::kNone;
}

// CRU-M1: OOM at session->active.insert must not leak slot 0; interleaved prefill PART_END must not heap-allocate.
void TestCruM1SessionOpenOomAndPrefillPartEnd() {
  g_ctrl.mode = FaultMode::kNone;
  crucible_load_cfg_t lcfg = MakeLoadCfg();
  crucible_engine_t* engine = nullptr;
  CHECK_RC(crucible_engine_load(&lcfg, &engine), CRUCIBLE_OK);
  crucible_session_cfg_t scfg{};
  scfg.struct_size = sizeof scfg;
  scfg.slots = 1;
  crucible_session_t* session = nullptr;
  CHECK_RC(crucible_session_create(engine, &scfg, &session), CRUCIBLE_OK);

  const std::vector<int> ids{1, 2, 3};
  const crucible_open_req_t req = MakeOpenReq(ids);
  // Direct CRU-M1 check: backend->Open succeeds and arms immediate OOM before returning; recording request_id in
  // session->active must perform zero heap allocations so open succeeds and slot 0 stays closable.
  {
    g_ctrl.mode = FaultMode::kArmOomAfterBackendOpen;
    int32_t rc = crucible_session_open(session, 1, &req, NoopEventCb, nullptr);
    g_alloc_left = -1;
    g_ctrl.mode = FaultMode::kNone;
    CHECK_RC(rc, CRUCIBLE_OK);
    CHECK_RC(crucible_session_close(session, 1), CRUCIBLE_OK);
    CHECK_RC(crucible_session_open(session, 2, &req, NoopEventCb, nullptr), CRUCIBLE_OK);
    CHECK_RC(crucible_session_close(session, 2), CRUCIBLE_OK);
  }

  // Full allocation countdown sweep across crucible_session_open: either OOM leaves slot 0 free on a usable session,
  // or rollback OOM fails closed by poisoning the session (never leaking an unclosable slot on an unpoisoned session).
  bool saw_oom = false;
  for (long countdown = 0; countdown <= 24; ++countdown) {
    int32_t rc = CRUCIBLE_OK;
    {
      OomGuard oom(countdown);
      rc = crucible_session_open(session, 1, &req, NoopEventCb, nullptr);
    }
    if (rc == CRUCIBLE_E_OUT_OF_MEMORY) {
      saw_oom = true;
      CHECK_RC(crucible_session_close(session, 1), CRUCIBLE_OK);
      CHECK_RC(crucible_session_open(session, 2, &req, NoopEventCb, nullptr), CRUCIBLE_OK);
      CHECK_RC(crucible_session_close(session, 2), CRUCIBLE_OK);
    } else if (rc == CRUCIBLE_E_POISONED) {
      saw_oom = true;
      CHECK_RC(crucible_session_free(session), CRUCIBLE_OK);
      CHECK_RC(crucible_session_create(engine, &scfg, &session), CRUCIBLE_OK);
    } else {
      CHECK_RC(rc, CRUCIBLE_OK);
      CHECK_RC(crucible_session_close(session, 1), CRUCIBLE_OK);
    }
  }
  CHECK(saw_oom);
  CHECK_RC(crucible_session_free(session), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);

  // Interleaved prefill PART_END delivery must perform zero heap allocations.
  CHECK_RC(crucible_engine_load(&lcfg, &engine), CRUCIBLE_OK);
  scfg.slots = 2;
  CHECK_RC(crucible_session_create(engine, &scfg, &session), CRUCIBLE_OK);
  CHECK_RC(crucible_session_open(session, 1, &req, NoopEventCb, nullptr), CRUCIBLE_OK);
  CHECK_RC(crucible_session_open(session, 2, &req, NoopEventCb, nullptr), CRUCIBLE_OK);
  struct PartCheck {
    bool saw_token = false;
    bool saw_part_end = false;
  } pcheck;
  auto part_cb = [](const crucible_event_t* ev, void* ud) {
    auto* p = static_cast<PartCheck*>(ud);
    if (ev->kind == CRUCIBLE_EVENT_TOKEN) {
      p->saw_token = true;
      // Arm OOM right before crucible_session_prefill emits CRUCIBLE_EVENT_PART_END.
      g_alloc_left = 0;
    } else if (ev->kind == CRUCIBLE_EVENT_PART_END) {
      p->saw_part_end = true;
      g_alloc_left = -1;
    }
  };
  const uint64_t decoder = 1;
  int32_t rc = crucible_session_prefill(session, 2, &decoder, 1, 2, part_cb, &pcheck);
  g_alloc_left = -1;
  CHECK_RC(rc, CRUCIBLE_OK);
  CHECK(pcheck.saw_token && pcheck.saw_part_end);
  CHECK_RC(crucible_session_free(session), CRUCIBLE_OK);
  CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
}

// CRU-M6: load unwind HIP failure, stale TLS last_error in Guarded/GuardedFree, and callback reentrancy for load/start.
void TestCruM6LoadUnwindStaleErrorAndCallbackReentrancy() {
  // 1. Unwind HIP failure during LoadEngineBackend must return CRUCIBLE_E_DEVICE, not CRUCIBLE_E_ENGINE.
  {
    g_ctrl.mode = FaultMode::kHipFailAfterThrowInLoad;
    crucible_load_cfg_t lcfg = MakeLoadCfg();
    crucible_engine_t* engine = nullptr;
    CHECK_RC(crucible_engine_load(&lcfg, &engine), CRUCIBLE_E_DEVICE);
    CHECK(engine == nullptr);
    const std::string err = LastError();
    CHECK(err.find("checkpoint corrupt") != std::string::npos);
    CHECK(err.find("HIP error") != std::string::npos);
    g_ctrl.mode = FaultMode::kNone;
  }

  // 2. HipFailed under OOM during LoadEngineBackend must return CRUCIBLE_E_DEVICE, not CRUCIBLE_E_OUT_OF_MEMORY.
  {
    g_ctrl.mode = FaultMode::kHipFailInLoad;
    crucible_load_cfg_t lcfg = MakeLoadCfg();
    crucible_engine_t* engine = nullptr;
    int32_t rc = CRUCIBLE_OK;
    {
      OomGuard oom(0);
      rc = crucible_engine_load(&lcfg, &engine);
    }
    g_ctrl.mode = FaultMode::kNone;
    // If OOM occurred before LoadEngineBackend (e.g. LoadConfig::checkpoint), sweep countdown to hit HipFailed.
    bool hit_hip = (rc == CRUCIBLE_E_DEVICE);
    for (long countdown = 0; countdown <= 8; ++countdown) {
      g_ctrl.mode = FaultMode::kHipFailInLoad;
      g_ctrl.oom_before_hip = countdown;
      rc = crucible_engine_load(&lcfg, &engine);
      g_alloc_left = -1;
      g_ctrl.mode = FaultMode::kNone;
      CHECK(engine == nullptr);
      CHECK_RC(rc, CRUCIBLE_E_DEVICE);
      hit_hip = true;
    }
    g_ctrl.oom_before_hip = -1;
    CHECK(hit_hip);
  }

  // 3. Guarded and GuardedFree under OOM must never retain a stale TLS last_error from an earlier call.
  {
    g_ctrl.mode = FaultMode::kNone;
    crucible_load_cfg_t lcfg = MakeLoadCfg();
    crucible_engine_t* engine = nullptr;
    CHECK_RC(crucible_engine_load(&lcfg, &engine), CRUCIBLE_OK);
    crucible_session_cfg_t scfg{};
    scfg.struct_size = sizeof scfg;
    scfg.slots = 1;
    crucible_session_t* session = nullptr;
    CHECK_RC(crucible_session_create(engine, &scfg, &session), CRUCIBLE_OK);

    // Seed TLS last_error with a distinctive stale message.
    crucible_load_cfg_t bad_cfg = MakeLoadCfg("");
    crucible_engine_t* bad_engine = nullptr;
    CHECK_RC(crucible_engine_load(&bad_cfg, &bad_engine), CRUCIBLE_E_INVALID_ARGUMENT);
    CHECK(LastError().find("checkpoint path is empty") != std::string::npos);

    // Trigger long exception under OOM in Guarded/MapException: stale message must be replaced.
    g_ctrl.mode = FaultMode::kLongExceptionInStep;
    const uint64_t id = 1;
    int32_t rc = crucible_session_step(session, &id, 1, NoopEventCb, nullptr);
    g_alloc_left = -1;
    g_ctrl.mode = FaultMode::kNone;
    CHECK(rc == CRUCIBLE_E_ENGINE);
    CHECK(LastError().find("checkpoint path is empty") == std::string::npos);
    CHECK(!LastError().empty());
    CHECK_RC(crucible_session_free(session), CRUCIBLE_OK);
    CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);

    // GuardedFree under OOM must also overwrite stale TLS last_error.
    g_ctrl.mode = FaultMode::kHipFailInEngineFree;
    CHECK_RC(crucible_engine_load(&lcfg, &engine), CRUCIBLE_OK);
    g_ctrl.mode = FaultMode::kNone;
    CHECK_RC(crucible_engine_load(&bad_cfg, &bad_engine), CRUCIBLE_E_INVALID_ARGUMENT);
    CHECK(LastError().find("checkpoint path is empty") != std::string::npos);
    {
      OomGuard oom(0);
      rc = crucible_engine_free(engine);
    }
    CHECK_RC(rc, CRUCIBLE_E_DEVICE);
    CHECK(LastError().find("checkpoint path is empty") == std::string::npos);
    CHECK(LastError().find("HIP error") != std::string::npos);
  }

  // 4. Reentrant crucible_engine_load and crucible_serve_start inside a session event callback must fail with REENTRANT.
  {
    g_ctrl.mode = FaultMode::kNone;
    crucible_load_cfg_t lcfg = MakeLoadCfg();
    crucible_engine_t* engine = nullptr;
    CHECK_RC(crucible_engine_load(&lcfg, &engine), CRUCIBLE_OK);
    crucible_session_cfg_t scfg{};
    scfg.struct_size = sizeof scfg;
    scfg.slots = 1;
    crucible_session_t* session = nullptr;
    CHECK_RC(crucible_session_create(engine, &scfg, &session), CRUCIBLE_OK);

    struct CbProbe {
      int32_t load_rc = 0;
      int32_t serve_rc = 0;
      crucible_engine_t* nested_engine = nullptr;
      crucible_serve_t* nested_serve = nullptr;
    } probe;
    auto cb = [](const crucible_event_t*, void* ud) {
      auto* p = static_cast<CbProbe*>(ud);
      crucible_load_cfg_t nested_lcfg = MakeLoadCfg();
      p->load_rc = crucible_engine_load(&nested_lcfg, &p->nested_engine);
      const char* sargs[] = {"--streams", "1"};
      crucible_serve_cfg_t nested_scfg{};
      nested_scfg.struct_size = sizeof nested_scfg;
      nested_scfg.checkpoint = "mock";
      nested_scfg.args = sargs;
      nested_scfg.n_args = 2;
      int32_t exit_status = -1;
      p->serve_rc = crucible_serve_start(&nested_scfg, NoopLineCb, nullptr, &p->nested_serve, &exit_status);
    };
    const std::vector<int> ids{1, 2};
    const crucible_open_req_t req = MakeOpenReq(ids);
    CHECK_RC(crucible_session_open(session, 1, &req, cb, &probe), CRUCIBLE_OK);
    if (probe.nested_engine) crucible_engine_free(probe.nested_engine);
    if (probe.nested_serve) crucible_serve_stop(probe.nested_serve, nullptr);
    CHECK_RC(probe.load_rc, CRUCIBLE_E_REENTRANT);
    CHECK_RC(probe.serve_rc, CRUCIBLE_E_REENTRANT);
    CHECK(probe.nested_engine == nullptr && probe.nested_serve == nullptr);
    CHECK_RC(crucible_session_free(session), CRUCIBLE_OK);
    CHECK_RC(crucible_engine_free(engine), CRUCIBLE_OK);
  }
}

}  // namespace

namespace crucible::ffi {

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig&) {
  if (g_ctrl.mode == FaultMode::kHipFailAfterThrowInLoad) {
    struct UnwindHipGuard {
      ~UnwindHipGuard() {
        crucible::HipCleanupFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "mock_load_unwind_cleanup");
      }
    } guard;
    throw Failure(CRUCIBLE_E_ENGINE, "checkpoint corrupt");
  }
  if (g_ctrl.mode == FaultMode::kHipFailInLoad) {
    if (g_ctrl.oom_before_hip >= 0) g_alloc_left = g_ctrl.oom_before_hip;
    crucible::HipFailed("hipErrorNoDevice", __FILE__, __LINE__, "mock_load_hip");
  }
  return std::make_unique<MockEngine>(g_ctrl.mode == FaultMode::kHipFailInEngineFree);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig&, LineSink sink) {
  return std::make_unique<MockServe>(std::move(sink));
}

}  // namespace crucible::ffi

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  if (only.empty() || only == "h7") TestCruH7HipFailedOomPoisonsEngineAndSession();
  if (only.empty() || only == "h8") TestCruH8ServeOperationAndStopOom();
  if (only.empty() || only == "ended") TestCommandsOfAnEndedLoop();
  if (only.empty() || only == "m1") TestCruM1SessionOpenOomAndPrefillPartEnd();
  if (only.empty() || only == "m6") TestCruM6LoadUnwindStaleErrorAndCallbackReentrancy();
  std::puts("crucible_c_api_fault_test: PASS");
  return 0;
}
