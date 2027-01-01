// The engine C ABI (crucible_c_api.h): handles, argument and struct checks, the owner thread, reentrancy and the
// mapping of C++ exceptions to status codes. The engine work is in a backend (backend.h). No exception leaves this
// file: every entry point runs its body inside Guarded(). Guarded also sets the fatal mode of the thread
// (runtime/fatal.h): a HIP failure or a bad switch throws FatalError instead of std::exit, and a free records them.
#include "crucible_c_api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../runtime/fatal.h"
#include "backend.h"

using crucible::ffi::Events;
using crucible::ffi::Failure;

struct crucible_engine {
  std::unique_ptr<crucible::ffi::EngineBackend> backend;
  uint64_t owner = 0;  // ThreadToken() of the loading thread
  bool in_call = false;
  bool has_session = false;
  bool poisoned = false;  // a device failure: the device state of the engine is uncertain
  int vocab = 0;
};

// A serve-line loop (crucible_serve_start). The backend's sink writes into line and calls the host's sink.
struct crucible_serve {
  std::unique_ptr<crucible::ffi::ServeBackend> backend;
  uint64_t owner = 0;  // ThreadToken() of the starting thread
  crucible_line_cb sink = nullptr;
  void* user_data = nullptr;
  std::string line;               // the NUL-terminated copy of the current line
  bool in_sink = false;           // true while this handle's sink is running on the owner thread
  bool sink_threw = false;        // during the current call
  int32_t ended = CRUCIBLE_OK;    // the status that ended the loop; CRUCIBLE_OK while it runs
  int exit_status = 0;            // the CLI's exit status once the loop ended
  bool shutdown = false;          // a shutdown command ended the loop: the stop still writes the states
  std::string ended_message;      // last_error of the end (empty when ended_fallback holds a static literal)
  const char* ended_fallback = "";
};

struct crucible_session {
  crucible_engine* engine = nullptr;
  std::unique_ptr<crucible::ffi::SessionBackend> backend;
  std::set<uint64_t> active;    // opened and not yet ended by a DONE or ERROR event or a close
  bool callback_threw = false;  // during the current call
  bool poisoned = false;        // a fatal error inside a call (crucible::FatalError)
};

namespace {

// Limits of the arguments that this layer checks before the backend sees them.
constexpr size_t kMaxPromptIds = size_t(1) << 20;  // the largest slot context (crucible_load_cfg_t.context)
constexpr size_t kMaxStopIds = 1024;
constexpr size_t kMaxStepIds = 16;                 // kMaxStreams of the engine
constexpr int kMaxContext = 1 << 20;
constexpr int kMaxPrefillRows = 4096;
constexpr int kMaxEvery = 47;                      // the layer interval limit of an interleaved prefill
constexpr int kMaxMtpWindow = 262144;
constexpr int kMaxSlots = 16;

struct LastErrorState {
  std::string dynamic;
  const char* fallback = "";  // non-owning static literal used when dynamic is empty (never allocates)
};

thread_local LastErrorState last_error_state;

void SetLastErrorStatic(const char* literal) noexcept {
  last_error_state.dynamic.clear();
  last_error_state.fallback = literal ? literal : "";
}

std::string_view LastErrorView() noexcept {
  if (!last_error_state.dynamic.empty()) return last_error_state.dynamic;
  return last_error_state.fallback ? std::string_view(last_error_state.fallback) : std::string_view();
}

void SetLastErrorCopy(const char* text, const char* fallback) noexcept {
  if (!text || !*text) {
    SetLastErrorStatic(fallback);
    return;
  }
  try {
    last_error_state.dynamic.assign(text);
    last_error_state.fallback = "";
  } catch (...) {
    SetLastErrorStatic(fallback);
  }
}

// Only for string literals (static storage duration); never allocates and never throws under OOM.
template <size_t N>
int32_t Fail(int32_t status, const char (&literal)[N]) noexcept {
  SetLastErrorStatic(literal);
  return status;
}

int32_t FailPrefixed(int32_t status, const char* prefix, std::string_view detail,
                     const char* oom_fallback) noexcept {
  try {
    std::string combined;
    combined.reserve(std::strlen(prefix) + detail.size());
    combined.append(prefix);
    combined.append(detail);
    last_error_state.dynamic = std::move(combined);
    last_error_state.fallback = "";
  } catch (...) {
    SetLastErrorStatic(oom_fallback);
  }
  return status;
}

int32_t FailSuffixed(int32_t status, std::string_view detail, const char* suffix,
                     const char* oom_fallback) noexcept {
  try {
    std::string combined;
    combined.reserve(detail.size() + std::strlen(suffix));
    combined.append(detail);
    combined.append(suffix);
    last_error_state.dynamic = std::move(combined);
    last_error_state.fallback = "";
  } catch (...) {
    SetLastErrorStatic(oom_fallback);
  }
  return status;
}

int32_t FailWithInt(int32_t status, const char* prefix, int value, const char* oom_fallback) noexcept {
  try {
    std::string combined(prefix);
    combined.append(std::to_string(value));
    last_error_state.dynamic = std::move(combined);
    last_error_state.fallback = "";
  } catch (...) {
    SetLastErrorStatic(oom_fallback);
  }
  return status;
}

// A token for each thread. Linux gives the std::thread::id of an ended thread to a new thread; a token is never reused.
uint64_t ThreadToken() noexcept {
  static std::atomic<uint64_t> next{0};
  thread_local const uint64_t token = ++next;
  return token;
}

// Status for an exception from engine work. Always overwrites TLS last_error without throwing, even under OOM.
int32_t MapException(std::exception_ptr error) noexcept {
  try {
    std::rethrow_exception(error);
  } catch (const crucible::FatalError& fatal) {
    switch (fatal.Kind()) {
      case crucible::FatalKind::kDevice:
        SetLastErrorCopy(fatal.what(), "HIP error (see stderr)");
        return CRUCIBLE_E_DEVICE;
      case crucible::FatalKind::kSwitch:
        SetLastErrorCopy(fatal.what(), "invalid CRUCIBLE_* configuration switch");
        return CRUCIBLE_E_CONFIG;
      case crucible::FatalKind::kLoad:
        SetLastErrorCopy(fatal.what(), "engine load failure");
        return CRUCIBLE_E_ENGINE;
    }
    SetLastErrorCopy(fatal.what(), "unknown fatal engine error");
    return CRUCIBLE_E_UNKNOWN;
  } catch (const Failure& failure) {
    SetLastErrorCopy(failure.what(), "engine failure");
    return failure.Status();
  } catch (const std::invalid_argument& failure) {
    SetLastErrorCopy(failure.what(), "invalid argument");
    return CRUCIBLE_E_INVALID_ARGUMENT;
  } catch (const std::bad_alloc&) {
    return Fail(CRUCIBLE_E_OUT_OF_MEMORY, "out of memory");
  } catch (const std::exception& failure) {
    SetLastErrorCopy(failure.what(), "engine failure");
    return CRUCIBLE_E_ENGINE;
  } catch (...) {
    return Fail(CRUCIBLE_E_UNKNOWN, "unknown C++ exception");
  }
}

// Runs body() and maps every exception; body returns CRUCIBLE_OK or a status from Fail(). Inside body a fatal engine
// error throws (FatalMode::kThrow) instead of ending the process.
template <class F>
int32_t Guarded(F&& body) noexcept {
  const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);
  try {
    return body();
  } catch (...) {
    return MapException(std::current_exception());
  }
}

// A free: destructors must not throw, so a HIP failure inside one is printed and counted (FatalMode::kRecord). The free
// completes; a counted failure makes it return CRUCIBLE_E_DEVICE.
template <class F>
int32_t GuardedFree(F&& body) noexcept {
  const unsigned long before = crucible::RecordedDeviceFailures();
  const int32_t rc = Guarded([&]() -> int32_t {
    const crucible::FatalScope record(crucible::FatalMode::kRecord);
    return body();
  });
  if (rc == CRUCIBLE_OK && crucible::RecordedDeviceFailures() != before) {
    return Fail(CRUCIBLE_E_DEVICE, "HIP error during the free (see stderr); the handle is freed");
  }
  return rc;
}

// struct_size must cover the version 1 layout and must not pass this library's struct.
template <class T>
bool SizeOk(uint32_t size, size_t v1) { return size >= v1 && size <= sizeof(T); }

#define ABI_V1_SIZE(type, last) (offsetof(type, last) + sizeof(((type*)nullptr)->last))

// No tail padding: a later version adds fields at the end, and padding bytes of an older caller hold no defined value.
static_assert(sizeof(crucible_load_cfg_t) == ABI_V1_SIZE(crucible_load_cfg_t, reserved));
static_assert(sizeof(crucible_engine_info_t) == ABI_V1_SIZE(crucible_engine_info_t, is_fake));
static_assert(sizeof(crucible_session_cfg_t) == ABI_V1_SIZE(crucible_session_cfg_t, fit));
static_assert(sizeof(crucible_session_info_t) == ABI_V1_SIZE(crucible_session_info_t, pass_rows));
static_assert(sizeof(crucible_open_req_t) == ABI_V1_SIZE(crucible_open_req_t, repetition_penalty));
static_assert(sizeof(crucible_event_t) == ABI_V1_SIZE(crucible_event_t, message));
static_assert(sizeof(crucible_serve_cfg_t) == ABI_V1_SIZE(crucible_serve_cfg_t, n_args));

// Writes an output struct: only the struct_size bytes of the caller's copy (checked by SizeOk before).
template <class T>
void WriteOut(T* out, T value) {
  value.struct_size = out->struct_size;
  std::memcpy(out, &value, std::min<size_t>(out->struct_size, sizeof(T)));
}

// Nesting count of active session event callbacks on this thread: callbacks must not reenter the C ABI.
thread_local size_t event_callback_depth = 0;

class EventCallbackGuard {
 public:
  EventCallbackGuard() noexcept { ++event_callback_depth; }
  ~EventCallbackGuard() { --event_callback_depth; }
  EventCallbackGuard(const EventCallbackGuard&) = delete;
  EventCallbackGuard& operator=(const EventCallbackGuard&) = delete;
};

// Enters an engine call: the owner thread, no nesting. Leaves on destruction.
class Entry {
 public:
  explicit Entry(crucible_engine* engine) noexcept : engine_(engine) {}
  int32_t Check() noexcept {
    if (engine_->owner != ThreadToken())
      return Fail(CRUCIBLE_E_WRONG_THREAD, "the engine belongs to the thread that loaded it");
    if (engine_->in_call || event_callback_depth > 0)
      return Fail(CRUCIBLE_E_REENTRANT, "a call from inside an event callback");
    engine_->in_call = true;
    entered_ = true;
    return CRUCIBLE_OK;
  }
  ~Entry() {
    if (entered_) engine_->in_call = false;
  }
  Entry(const Entry&) = delete;
  Entry& operator=(const Entry&) = delete;

 private:
  crucible_engine* engine_;
  bool entered_ = false;
};

crucible_event_t ToC(const crucible::ffi::Event& e) {
  crucible_event_t out{};
  out.struct_size = sizeof out;
  out.kind = e.kind == crucible::ffi::kEventPaused ? CRUCIBLE_EVENT_ERROR : e.kind;
  out.request_id = e.request_id;
  out.slot_generation = e.slot_generation;
  out.token = e.token;
  out.stopped = e.stopped ? 1 : 0;
  out.prompt_tokens = e.prompt_tokens;
  out.completion_tokens = e.completion_tokens;
  out.cached_tokens = e.cached_tokens;
  out.slot_context = e.slot_context;
  out.prefill_seconds = e.prefill_seconds;
  out.decode_seconds = e.decode_seconds;
  out.has_draft = e.has_draft ? 1 : 0;
  out.draft_proposed = e.draft_proposed;
  out.draft_accepted = e.draft_accepted;
  out.draft_steps = e.draft_steps;
  if (e.kind == crucible::ffi::kEventPaused) {
    out.message = e.message.empty() ? "request paused by KV pool preemption" : e.message.c_str();
  } else {
    out.message = e.kind == CRUCIBLE_EVENT_ERROR ? e.message.c_str() : nullptr;
  }
  return out;
}

// Delivers one event. A request that an event ends leaves the active set before its callback runs. An exception from
// the callback does not stop delivery (the backend state already moved on); the call then returns CRUCIBLE_E_UNKNOWN.
void DeliverOne(crucible_session* session, const crucible::ffi::Event& event, crucible_event_cb cb,
                void* user_data) noexcept {
  if (event.kind == CRUCIBLE_EVENT_DONE || event.kind == CRUCIBLE_EVENT_ERROR ||
      event.kind == crucible::ffi::kEventPaused)
    session->active.erase(event.request_id);
  const crucible_event_t c = ToC(event);
  const EventCallbackGuard guard;
  try {
    cb(&c, user_data);
  } catch (...) {
    session->callback_threw = true;
  }
}

void Deliver(crucible_session* session, const Events& events, crucible_event_cb cb, void* user_data) noexcept {
  for (const auto& event : events) DeliverOne(session, event, cb, user_data);
}

// The request IDs of a step: 1..16, unique, positive.
int32_t CheckIds(const uint64_t* ids, size_t n, std::vector<uint64_t>& out) {
  if (!ids || n == 0 || n > kMaxStepIds) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "a step takes 1 to 16 request IDs");
  out.assign(ids, ids + n);
  const std::set<uint64_t> unique(out.begin(), out.end());
  if (unique.size() != n || unique.contains(0))
    return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "step request IDs must be unique and positive");
  return CRUCIBLE_OK;
}

// Runs op (inside Guarded) for an engine and, when not NULL, a session. A device failure poisons both before any
// error formatting (noexcept): a HIP error that throws, one whose formatting OOMs, and one counted without a throw
// (HIP_OK_CLEANUP in a destructor, or HIP_OK while an earlier error unwinds the stack).
template <class F>
int32_t DeviceCall(crucible_engine* engine, crucible_session* session, F&& op) noexcept {
  const unsigned long recorded = crucible::RecordedDeviceFailures();
  const auto device_failed = [&]() noexcept {
    engine->poisoned = true;
    if (session) session->poisoned = true;
  };
  try {
    const int32_t rc = op();
    if (crucible::RecordedDeviceFailures() != recorded) {
      device_failed();
      return Fail(CRUCIBLE_E_DEVICE, "HIP error during the call (see stderr)");
    }
    return rc;
  } catch (const crucible::FatalError& fatal) {
    const bool device_recorded = crucible::RecordedDeviceFailures() != recorded;
    if (session) session->poisoned = true;
    if (fatal.Kind() == crucible::FatalKind::kDevice || device_recorded) device_failed();
    const int32_t rc = MapException(std::current_exception());
    if (fatal.Kind() != crucible::FatalKind::kDevice && device_recorded) {
      return FailSuffixed(CRUCIBLE_E_DEVICE, LastErrorView(),
                          "; then a HIP error during the cleanup (see stderr)",
                          "HIP error during the cleanup (see stderr)");
    }
    return rc;
  } catch (...) {
    const bool device_recorded = crucible::RecordedDeviceFailures() != recorded;
    if (device_recorded) device_failed();
    const int32_t rc = MapException(std::current_exception());
    if (device_recorded) {
      return FailSuffixed(CRUCIBLE_E_DEVICE, LastErrorView(),
                          "; then a HIP error during the cleanup (see stderr)",
                          "HIP error during the call (see stderr)");
    }
    if (session && (session->poisoned || session->backend->Poisoned()))
      return CRUCIBLE_E_POISONED;  // keeps the cause in last_error
    return rc;
  }
}

// A session call: the session, its engine, the owner thread, no nesting, not poisoned. Runs op() inside Guarded.
template <class F>
int32_t SessionCall(crucible_session_t* session, bool need_cb, crucible_event_cb cb, F&& op) {
  return Guarded([&]() -> int32_t {
    if (!session) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "session is NULL");
    if (need_cb && !cb) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "event callback is NULL");
    Entry entry(session->engine);
    if (const int32_t rc = entry.Check()) return rc;
    if (session->poisoned || session->engine->poisoned || session->backend->Poisoned())
      return Fail(CRUCIBLE_E_POISONED, "the session state is uncertain after an earlier failure; free the session");
    session->callback_threw = false;
    return DeviceCall(session->engine, session, [&]() -> int32_t {
      const int32_t rc = op();
      if (rc == CRUCIBLE_OK && session->callback_threw)
        return Fail(CRUCIBLE_E_UNKNOWN, "the event callback threw an exception (callbacks must not throw); every event "
                                        "of the call was delivered and the session stays usable");
      return rc;
    });
  });
}

int32_t CopyOpenRequest(const crucible_open_req_t* req, int vocab, crucible::ffi::OpenRequest& out) {
  if (!req) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "request is NULL");
  if (!SizeOk<crucible_open_req_t>(req->struct_size, ABI_V1_SIZE(crucible_open_req_t, repetition_penalty)))
    return Fail(CRUCIBLE_E_ABI, "crucible_open_req_t.struct_size does not match this library");
  if (req->n_ids == 0 || req->n_ids > kMaxPromptIds || !req->ids)
    return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "the prompt needs 1 to 1048576 token IDs");
  if (req->stop_mode != CRUCIBLE_STOP_DEFAULT && req->stop_mode != CRUCIBLE_STOP_LIST)
    return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "stop_mode must be CRUCIBLE_STOP_DEFAULT or CRUCIBLE_STOP_LIST");
  if (req->stop_mode == CRUCIBLE_STOP_LIST && (req->n_stop_ids > kMaxStopIds || (req->n_stop_ids && !req->stop_ids)))
    return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "stop_ids needs 0 to 1024 IDs and a pointer when not empty");
  if (req->stop_mode == CRUCIBLE_STOP_DEFAULT && (req->n_stop_ids || req->stop_ids))
    return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "CRUCIBLE_STOP_DEFAULT takes no stop_ids");
  out.ids.assign(req->ids, req->ids + req->n_ids);
  out.default_stop = req->stop_mode == CRUCIBLE_STOP_DEFAULT;
  if (!out.default_stop) out.stop_ids.assign(req->stop_ids, req->stop_ids + req->n_stop_ids);
  for (const int id : out.ids)
    if (id < 0 || id >= vocab) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "prompt token IDs must be in [0, vocab)");
  for (const int id : out.stop_ids)
    if (id < 0 || id >= vocab) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "stop IDs must be in [0, vocab)");
  if (req->max_tokens < 1) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "max_tokens must be positive");
  if (req->spec < 0 || req->spec > 7) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "spec must be in [0, 7]");
  for (const double value : {req->temperature, req->top_p, req->min_p, req->presence_penalty, req->frequency_penalty,
                             req->repetition_penalty})
    if (!std::isfinite(value)) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "sampling values must be finite");
  out.max_tokens = req->max_tokens;
  out.spec = req->spec;
  out.temperature = req->temperature;
  out.top_k = req->top_k;
  out.top_p = req->top_p;
  out.min_p = req->min_p;
  out.seed = req->seed;
  out.presence_penalty = req->presence_penalty;
  out.frequency_penalty = req->frequency_penalty;
  out.repetition_penalty = req->repetition_penalty;
  return CRUCIBLE_OK;
}

// Nesting count of active serve-line sinks on this thread: crucible_serve_start is refused while nonzero, and each
// handle's in_sink flag guards reentrant command/stop calls on that handle.
thread_local size_t serve_sink_depth = 0;

class ServeSinkGuard {
 public:
  explicit ServeSinkGuard(crucible_serve* serve) noexcept : serve_(serve), prev_in_sink_(serve->in_sink) {
    serve_->in_sink = true;
    ++serve_sink_depth;
  }
  ~ServeSinkGuard() {
    --serve_sink_depth;
    serve_->in_sink = prev_in_sink_;
  }
  ServeSinkGuard(const ServeSinkGuard&) = delete;
  ServeSinkGuard& operator=(const ServeSinkGuard&) = delete;

 private:
  crucible_serve* serve_;
  bool prev_in_sink_;
};

// Gives one line to the host's sink with a NUL after it. A throwing C++ sink does not stop the delivery (the loop state
// already moved on); the call reports it at its end.
void DeliverLine(crucible_serve* serve, std::string_view line) {
  serve->line.assign(line);
  const ServeSinkGuard guard(serve);
  try {
    serve->sink(serve->line.c_str(), serve->line.size(), serve->user_data);
  } catch (...) {
    serve->sink_threw = true;
  }
}

// The owner thread and no reentrant call on the same handle from inside a callback. Never allocates so
// crucible_serve_stop never throws OOM before marking stopped = false.
int32_t ServeEntry(const crucible_serve* serve) noexcept {
  if (serve->owner != ThreadToken())
    return Fail(CRUCIBLE_E_WRONG_THREAD, "the serve loop belongs to the thread that started it");
  if (serve->in_sink || event_callback_depth > 0)
    return Fail(CRUCIBLE_E_REENTRANT, "a serve-line call from inside the line sink");
  return CRUCIBLE_OK;
}

std::string_view EndedMessageView(const crucible_serve* serve) noexcept {
  if (!serve->ended_message.empty()) return serve->ended_message;
  return serve->ended_fallback ? std::string_view(serve->ended_fallback) : std::string_view();
}

void RestoreEndedLastError(crucible_serve* serve) noexcept {
  if (!serve->ended_message.empty()) {
    last_error_state.dynamic = std::move(serve->ended_message);
    last_error_state.fallback = "";
  } else {
    SetLastErrorStatic(serve->ended_fallback);
  }
}

// The CLI's exit status of a failure that left a serve backend.
int ExitStatusOf(std::exception_ptr error) noexcept {
  try {
    std::rethrow_exception(error);
  } catch (const crucible::ffi::ServeEnded& ended) {
    return ended.ExitStatus();
  } catch (const crucible::FatalError& fatal) {
    return fatal.ExitCode();
  } catch (...) {
    return 1;  // the CLI has no exit status for it (std::terminate); 1 is the status of an engine failure
  }
}

// Runs a serve-line operation of a started loop. A failure that leaves it marks serve->ended noexcept before any
// allocating error formatting: the C status of a fatal error, CRUCIBLE_E_POISONED for every other failure, and
// CRUCIBLE_E_DEVICE for a counted HIP failure. The exit status of the end is kept for crucible_serve_stop.
template <class F>
int32_t ServeOperation(crucible_serve* serve, F&& op) noexcept {
  const unsigned long recorded = crucible::RecordedDeviceFailures();
  const auto end = [&](int32_t status, int exit_status, const char* oom_fallback = "the serve loop ended") noexcept {
    serve->ended = status;
    serve->exit_status = exit_status;
    try {
      serve->ended_message.assign(LastErrorView());
      serve->ended_fallback = "";
    } catch (...) {
      serve->ended_message.clear();
      serve->ended_fallback = (last_error_state.fallback && *last_error_state.fallback) ? last_error_state.fallback
                                                                                         : oom_fallback;
    }
    return status;
  };
  int32_t rc = CRUCIBLE_OK;
  try {
    rc = op(end);
  } catch (...) {
    const std::exception_ptr error = std::current_exception();
    const bool device_recorded = crucible::RecordedDeviceFailures() != recorded;
    const int exit_status = ExitStatusOf(error);
    // Mark ended immediately so an allocation failure cannot leave a failed serve loop active.
    serve->ended = device_recorded ? CRUCIBLE_E_DEVICE : CRUCIBLE_E_POISONED;
    serve->exit_status = device_recorded ? 1 : exit_status;
    bool fatal = false;
    try {
      std::rethrow_exception(error);
    } catch (const crucible::FatalError&) {
      fatal = true;
    } catch (...) {
      fatal = false;
    }
    int32_t status = MapException(error);
    if (!fatal) status = FailPrefixed(CRUCIBLE_E_POISONED, "the serve loop ended: ", LastErrorView(), "the serve loop ended");
    if (device_recorded && status != CRUCIBLE_E_DEVICE) {
      status = FailSuffixed(CRUCIBLE_E_DEVICE, LastErrorView(),
                            "; then a HIP error during the cleanup (see stderr)",
                            "HIP error during the serve-line cleanup (see stderr)");
      return end(status, 1, "HIP error during the serve-line cleanup (see stderr)");
    }
    return end(status, exit_status, status == CRUCIBLE_E_DEVICE ? "HIP error (see stderr)" : "the serve loop ended");
  }
  if (crucible::RecordedDeviceFailures() != recorded && !serve->ended)
    return end(Fail(CRUCIBLE_E_DEVICE, "HIP error during the serve-line call (see stderr)"), 1,
               "HIP error during the serve-line call (see stderr)");
  return rc;
}

}  // namespace

extern "C" {

uint32_t crucible_abi_version(void) { return CRUCIBLE_ABI_VERSION; }

size_t crucible_last_error(char* buf, size_t cap) {
  const std::string_view text = LastErrorView();
  if (buf && cap) {
    size_t n = std::min(text.size(), cap - 1);
    // Do not end inside a UTF-8 sequence: step back over continuation bytes to the lead byte, and drop the lead byte
    // when its sequence does not fit.
    if (n < text.size()) {
      while (n > 0 && (static_cast<unsigned char>(text[n]) & 0xC0) == 0x80) --n;
    }
    std::memcpy(buf, text.data(), n);
    buf[n] = '\0';
  }
  return text.size();
}

int32_t crucible_engine_load(const crucible_load_cfg_t* cfg, crucible_engine_t** out) {
  return Guarded([&]() -> int32_t {
    if (out) *out = nullptr;
    if (event_callback_depth > 0 || serve_sink_depth > 0)
      return Fail(CRUCIBLE_E_REENTRANT, "a call from inside an event callback");
    if (!cfg || !out) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "cfg and out must not be NULL");
    if (!SizeOk<crucible_load_cfg_t>(cfg->struct_size, ABI_V1_SIZE(crucible_load_cfg_t, reserved)))
      return Fail(CRUCIBLE_E_ABI, "crucible_load_cfg_t.struct_size does not match this library");
    if (cfg->reserved != 0) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "crucible_load_cfg_t.reserved must be 0");
    if (!cfg->checkpoint || !*cfg->checkpoint) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "checkpoint path is empty");
    if (cfg->context < 1 || cfg->context > kMaxContext)
      return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "context must be in [1, 1048576]");
    if (cfg->prefill_rows < -1 || cfg->prefill_rows > kMaxPrefillRows)
      return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "prefill_rows must be -1 (automatic), 0 or up to 4096");
    if (cfg->mtp_window < -1 || cfg->mtp_window > kMaxMtpWindow)
      return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "mtp_window must be -1 (default) or in [0, 262144]");
    crucible::ffi::LoadConfig config;
    config.checkpoint = cfg->checkpoint;
    config.context = cfg->context;
    config.prefill_rows = cfg->prefill_rows;
    config.mtp_window = cfg->mtp_window;
    auto engine = std::make_unique<crucible_engine>();
    engine->owner = ThreadToken();
    const unsigned long recorded = crucible::RecordedDeviceFailures();
    try {
      engine->backend = crucible::ffi::LoadEngineBackend(config);
    } catch (...) {
      const std::exception_ptr error = std::current_exception();
      const int32_t status = MapException(error);
      if (crucible::RecordedDeviceFailures() != recorded && status != CRUCIBLE_E_DEVICE) {
        return FailSuffixed(CRUCIBLE_E_DEVICE, LastErrorView(),
                            "; then a HIP error during the cleanup (see stderr)",
                            "HIP error during the load cleanup (see stderr)");
      }
      return status;
    }
    // A counted HIP failure (a cleanup inside the load) leaves the device state uncertain: no engine.
    if (crucible::RecordedDeviceFailures() != recorded) {
      // Free the engine in record mode: its destructors run at a normal scope exit here, where a throw would end the
      // process.
      const crucible::FatalScope record(crucible::FatalMode::kRecord);
      engine.reset();
      return Fail(CRUCIBLE_E_DEVICE, "HIP error during the load (see stderr)");
    }
    engine->vocab = engine->backend->Info().vocab;
    *out = engine.release();
    return CRUCIBLE_OK;
  });
}

int32_t crucible_engine_get_info(const crucible_engine_t* engine, crucible_engine_info_t* out) {
  return Guarded([&]() -> int32_t {
    if (!engine || !out) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "engine and out must not be NULL");
    if (engine->owner != ThreadToken())
      return Fail(CRUCIBLE_E_WRONG_THREAD, "the engine belongs to the thread that loaded it");
    if (engine->in_call || event_callback_depth > 0)
      return Fail(CRUCIBLE_E_REENTRANT, "a call from inside an event callback");
    if (!SizeOk<crucible_engine_info_t>(out->struct_size, ABI_V1_SIZE(crucible_engine_info_t, is_fake)))
      return Fail(CRUCIBLE_E_ABI, "crucible_engine_info_t.struct_size does not match this library");
    const auto info = engine->backend->Info();
    crucible_engine_info_t value{};
    value.abi_version = CRUCIBLE_ABI_VERSION;
    value.vocab = info.vocab;
    value.context = info.context;
    value.prefill_rows = info.prefill_rows;
    value.eos = info.eos;
    value.layers = info.layers;
    value.hidden = info.hidden;
    value.is_fake = info.fake ? 1 : 0;
    WriteOut(out, value);
    return CRUCIBLE_OK;
  });
}

int32_t crucible_engine_free(crucible_engine_t* engine) {
  return GuardedFree([&]() -> int32_t {
    if (!engine) return CRUCIBLE_OK;
    {
      Entry entry(engine);
      if (const int32_t rc = entry.Check()) return rc;
      if (engine->has_session) return Fail(CRUCIBLE_E_BUSY, "free the session before its engine");
      engine->backend.reset();
    }
    delete engine;
    return CRUCIBLE_OK;
  });
}

int32_t crucible_engine_copy_logits(crucible_engine_t* engine, int32_t first_row, int32_t rows, float* dst,
                                    size_t dst_len) {
  return Guarded([&]() -> int32_t {
    if (!engine || !dst) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "engine and dst must not be NULL");
    Entry entry(engine);
    if (const int32_t rc = entry.Check()) return rc;
    if (engine->poisoned) return Fail(CRUCIBLE_E_POISONED, "the engine had a device failure; free it and load again");
    const int limit = engine->backend->LogitRows();
    if (first_row < 0 || rows < 1 || first_row >= limit || rows > limit - first_row)
      return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "logit rows must lie inside the last pass");
    const size_t need = size_t(rows) * size_t(engine->vocab);
    if (dst_len < need) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "dst holds fewer than rows * vocab floats");
    return DeviceCall(engine, nullptr, [&]() -> int32_t {
      engine->backend->CopyLogits(first_row, rows, dst);
      return CRUCIBLE_OK;
    });
  });
}

int32_t crucible_session_create(crucible_engine_t* engine, const crucible_session_cfg_t* cfg,
                                crucible_session_t** out) {
  return Guarded([&]() -> int32_t {
    if (!engine || !cfg || !out) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "engine, cfg and out must not be NULL");
    *out = nullptr;
    Entry entry(engine);
    if (const int32_t rc = entry.Check()) return rc;
    if (!SizeOk<crucible_session_cfg_t>(cfg->struct_size, ABI_V1_SIZE(crucible_session_cfg_t, fit)))
      return Fail(CRUCIBLE_E_ABI, "crucible_session_cfg_t.struct_size does not match this library");
    if (engine->has_session) return Fail(CRUCIBLE_E_BUSY, "the engine already has a session");
    if (engine->poisoned) return Fail(CRUCIBLE_E_POISONED, "the engine had a device failure; free it and load again");
    if (cfg->slots < 1 || cfg->slots > kMaxSlots) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "slots must be in [1, 16]");
    if (cfg->cache_mib != 0)
      return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "the conversation cache is not in ABI version 1; set cache_mib to 0");
    if (cfg->fit != 0 && cfg->fit != 1) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "fit must be 0 or 1");
    crucible::ffi::SessionConfig config;
    config.slots = cfg->slots;
    config.cache_mib = cfg->cache_mib;
    config.fit = cfg->fit == 1;
    auto session = std::make_unique<crucible_session>();
    session->engine = engine;
    const int32_t rc = DeviceCall(engine, nullptr, [&]() -> int32_t {
      session->backend = engine->backend->CreateSession(config);
      return CRUCIBLE_OK;
    });
    if (rc != CRUCIBLE_OK) {
      // A counted failure leaves a made session: free it in record mode (a throw from its destructors here would end
      // the process). The caller gets no handle.
      const crucible::FatalScope record(crucible::FatalMode::kRecord);
      session.reset();
      return rc;
    }
    engine->has_session = true;
    *out = session.release();
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_get_info(const crucible_session_t* session, crucible_session_info_t* out) {
  return Guarded([&]() -> int32_t {
    if (!session || !out) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "session and out must not be NULL");
    if (session->engine->owner != ThreadToken())
      return Fail(CRUCIBLE_E_WRONG_THREAD, "the engine belongs to the thread that loaded it");
    if (session->engine->in_call || event_callback_depth > 0)
      return Fail(CRUCIBLE_E_REENTRANT, "a call from inside an event callback");
    if (!SizeOk<crucible_session_info_t>(out->struct_size, ABI_V1_SIZE(crucible_session_info_t, pass_rows)))
      return Fail(CRUCIBLE_E_ABI, "crucible_session_info_t.struct_size does not match this library");
    const auto info = session->backend->Info();
    crucible_session_info_t value{};
    value.slots = info.slots;
    value.context = info.context;
    value.pass_rows = info.pass_rows;
    WriteOut(out, value);
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_free(crucible_session_t* session) {
  return GuardedFree([&]() -> int32_t {
    if (!session) return CRUCIBLE_OK;
    crucible_engine* engine = session->engine;
    Entry entry(engine);
    if (const int32_t rc = entry.Check()) return rc;
    std::unique_ptr<crucible_session> owned(session);
    const unsigned long recorded = crucible::RecordedDeviceFailures();
    owned->backend.reset();
    engine->has_session = false;
    // GuardedFree returns CRUCIBLE_E_DEVICE for the counted failure; the engine's device state is uncertain.
    if (crucible::RecordedDeviceFailures() != recorded) engine->poisoned = true;
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_open(crucible_session_t* session, uint64_t request_id, const crucible_open_req_t* req,
                              crucible_event_cb cb, void* user_data) {
  return SessionCall(session, true, cb, [&]() -> int32_t {
    if (request_id == 0) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "request_id must be positive");
    crucible::ffi::OpenRequest request;
    if (const int32_t rc = CopyOpenRequest(req, session->engine->vocab, request)) return rc;
    // Pre-allocate the std::set node before backend->Open so inserting request_id after Open cannot throw bad_alloc
    // and leak an unclosable backend slot.
    const bool was_active = session->active.contains(request_id);
    std::set<uint64_t> staged;
    auto active_node = staged.extract(staged.insert(request_id).first);
    Events events;
    try {
      events = session->backend->Open(request_id, request);
    } catch (const std::bad_alloc&) {
      if (!was_active) {
        // Roll back a backend slot admitted before a late OOM (for example constructing the returned Events vector).
        try {
          session->backend->Close(request_id);
        } catch (const std::invalid_argument&) {
          // Backend never admitted request_id before throwing bad_alloc; nothing to roll back.
          (void)was_active;
        } catch (...) {
          session->poisoned = true;
        }
      }
      throw;
    }
    session->active.insert(std::move(active_node));
    Deliver(session, events, cb, user_data);
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_prefill(crucible_session_t* session, uint64_t request_id, const uint64_t* decoders,
                                 size_t n_decoders, int32_t every, crucible_event_cb cb, void* user_data) {
  return SessionCall(session, true, cb, [&]() -> int32_t {
    if (request_id == 0) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "request_id must be positive");
    std::vector<uint64_t> ids;
    if (n_decoders) {
      if (const int32_t rc = CheckIds(decoders, n_decoders, ids)) return rc;
      if (every < 1 || every > kMaxEvery)
        return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "an interleaved prefill needs every in [1, 47]");
      for (const uint64_t id : ids)
        if (id == request_id) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "an interleaved prefill cannot decode its own request");
    } else if (decoders) {
      return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "decoders without a count");
    }
    struct PartContext {
      crucible_session* session;
      crucible_event_cb cb;
      void* user_data;
    } part_ctx{session, cb, user_data};
    crucible::ffi::PartCallback part;
    if (!ids.empty())
      part = [&part_ctx](const Events& events) {
        Deliver(part_ctx.session, events, part_ctx.cb, part_ctx.user_data);
        crucible::ffi::Event end;
        end.kind = CRUCIBLE_EVENT_PART_END;
        DeliverOne(part_ctx.session, end, part_ctx.cb, part_ctx.user_data);
      };
    Deliver(session, session->backend->Prefill(request_id, ids, ids.empty() ? 0 : every, part), cb, user_data);
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_prefill_batch(crucible_session_t* session, const uint64_t* request_ids, size_t n,
                                       crucible_event_cb cb, void* user_data) {
  return SessionCall(session, true, cb, [&]() -> int32_t {
    std::vector<uint64_t> ids;
    if (const int32_t rc = CheckIds(request_ids, n, ids)) return rc;
    Deliver(session, session->backend->PrefillBatch(ids), cb, user_data);
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_step(crucible_session_t* session, const uint64_t* request_ids, size_t n,
                              crucible_event_cb cb, void* user_data) {
  return SessionCall(session, true, cb, [&]() -> int32_t {
    std::vector<uint64_t> ids;
    if (const int32_t rc = CheckIds(request_ids, n, ids)) return rc;
    Deliver(session, session->backend->Step(ids), cb, user_data);
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_verify_step(crucible_session_t* session, const uint64_t* request_ids, size_t n,
                                     crucible_event_cb cb, void* user_data) {
  return SessionCall(session, true, cb, [&]() -> int32_t {
    std::vector<uint64_t> ids;
    if (const int32_t rc = CheckIds(request_ids, n, ids)) return rc;
    Deliver(session, session->backend->VerifyStep(ids), cb, user_data);
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_spec_step(crucible_session_t* session, uint64_t request_id, crucible_event_cb cb,
                                   void* user_data) {
  return SessionCall(session, true, cb, [&]() -> int32_t {
    if (request_id == 0) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "request_id must be positive");
    Deliver(session, session->backend->SpecStep(request_id), cb, user_data);
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_settle(crucible_session_t* session) {
  return SessionCall(session, false, nullptr, [&]() -> int32_t {
    session->backend->Settle();
    return CRUCIBLE_OK;
  });
}

int32_t crucible_session_close(crucible_session_t* session, uint64_t request_id) {
  return SessionCall(session, false, nullptr, [&]() -> int32_t {
    if (!session->active.contains(request_id)) return CRUCIBLE_OK;  // done, failed, closed or never opened
    session->backend->Close(request_id);
    session->active.erase(request_id);
    return CRUCIBLE_OK;
  });
}

int32_t crucible_serve_start(const crucible_serve_cfg_t* cfg, crucible_line_cb sink, void* user_data,
                             crucible_serve_t** out, int32_t* exit_status) {
  int exit = 2;  // the CLI's exit status of a bad option, until the backend runs
  const int32_t rc = Guarded([&]() -> int32_t {
    if (out) *out = nullptr;
    if (serve_sink_depth > 0 || event_callback_depth > 0)
      return Fail(CRUCIBLE_E_REENTRANT, "a serve-line call from inside the line sink");
    if (!cfg || !sink || !out) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "cfg, sink and out must not be NULL");
    if (!SizeOk<crucible_serve_cfg_t>(cfg->struct_size, ABI_V1_SIZE(crucible_serve_cfg_t, n_args)))
      return Fail(CRUCIBLE_E_ABI, "crucible_serve_cfg_t.struct_size does not match this library");
    if (!cfg->checkpoint || !*cfg->checkpoint) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "checkpoint path is empty");
    if (cfg->n_args && !cfg->args) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "args is NULL and n_args is not 0");
    crucible::ffi::ServeConfig config;
    config.checkpoint = cfg->checkpoint;
    bool streams = false;
    for (size_t i = 0; i < cfg->n_args; ++i) {
      if (!cfg->args[i]) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "an argument is NULL");
      config.args.emplace_back(cfg->args[i]);
      streams |= config.args.back() == "--streams";
    }
    // Without --streams the CLI runs the one-request serve loop (another protocol): the serve line is batched only.
    if (!streams) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "the serve-line arguments must hold --streams");
    auto serve = std::make_unique<crucible_serve>();
    serve->owner = ThreadToken();
    serve->sink = sink;
    serve->user_data = user_data;
    crucible_serve* const raw = serve.get();
    const unsigned long recorded = crucible::RecordedDeviceFailures();
    try {
      serve->backend =
          crucible::ffi::StartServeBackend(config, [raw](std::string_view line) { DeliverLine(raw, line); });
    } catch (...) {
      const std::exception_ptr error = std::current_exception();
      exit = ExitStatusOf(error);
      const int32_t status = MapException(error);
      if (crucible::RecordedDeviceFailures() != recorded && status != CRUCIBLE_E_DEVICE) {
        exit = 1;
        return FailSuffixed(CRUCIBLE_E_DEVICE, LastErrorView(),
                            "; then a HIP error during the cleanup (see stderr)",
                            "HIP error during the serve start cleanup (see stderr)");
      }
      return status;
    }
    // A counted HIP failure (a cleanup inside the start) or a throwing sink: no handle. Free the loop in record mode
    // (a throw from its destructors here would end the process).
    const bool device = crucible::RecordedDeviceFailures() != recorded;
    if (device || raw->sink_threw) {
      const crucible::FatalScope record(crucible::FatalMode::kRecord);
      serve.reset();
      exit = 1;
      if (device) return Fail(CRUCIBLE_E_DEVICE, "HIP error during the serve start (see stderr)");
      return Fail(CRUCIBLE_E_UNKNOWN, "the line sink threw an exception (sinks must not throw); the loop was stopped");
    }
    exit = 0;
    *out = serve.release();
    return CRUCIBLE_OK;
  });
  if (exit_status) *exit_status = rc == CRUCIBLE_OK ? 0 : exit;
  return rc;
}

int32_t crucible_serve_command(crucible_serve_t* serve, const char* line, size_t length) {
  return Guarded([&]() -> int32_t {
    if (!serve) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "serve is NULL");
    if (const int32_t rc = ServeEntry(serve)) return rc;
    // An ended loop reads no line, so its status goes before the checks of the line.
    if (serve->ended)
      return FailPrefixed(CRUCIBLE_E_POISONED, "the serve loop ended: ", EndedMessageView(serve),
                          "the serve loop ended");
    if (!line && length) return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "line is NULL and length is not 0");
    // The CLI splits its input at each newline: a newline here would be two commands in one call.
    if (length && std::memchr(line, '\n', length))
      return Fail(CRUCIBLE_E_INVALID_ARGUMENT, "a command line must not hold a newline");
    serve->sink_threw = false;
    serve->line.clear();
    bool shutdown = false;
    const int32_t status = ServeOperation(serve, [&](const auto& end) -> int32_t {
      const std::optional<int> exit = serve->backend->Command(std::string_view(line ? line : "", length));
      // Exit status 0 after an answered command: the command was a shutdown, and it succeeded.
      shutdown = exit == 0 && serve->line.starts_with(R"({"event":"batch_end")");
      if (exit && !shutdown)
        return end(Fail(CRUCIBLE_E_POISONED, "the session is poisoned and the serve loop ended (see its error line)"),
                   *exit);
      if (serve->sink_threw && shutdown)
        return Fail(CRUCIBLE_E_UNKNOWN, "the line sink threw an exception (sinks must not throw); every line of the "
                                        "call was delivered and the shutdown command ended the loop");
      if (serve->sink_threw)
        return Fail(CRUCIBLE_E_UNKNOWN, "the line sink threw an exception (sinks must not throw); every line of the "
                                        "call was delivered and the loop goes on");
      return CRUCIBLE_OK;
    });
    // A device failure during the command has ended the loop before this, and its status wins.
    if (shutdown && !serve->ended) {
      serve->shutdown = true;
      serve->ended = CRUCIBLE_E_POISONED;
      serve->ended_message.clear();
      serve->ended_fallback = "the shutdown command ended the serve loop";
    }
    return status;
  });
}

int32_t crucible_serve_stop(crucible_serve_t* serve, int32_t* exit_status) {
  int exit = 0;
  bool stopped = true;  // false: the handle stays and *exit_status keeps its value
  const int32_t rc = Guarded([&]() -> int32_t {
    if (!serve) return CRUCIBLE_OK;
    if (const int32_t rc = ServeEntry(serve)) {
      stopped = false;
      return rc;
    }
    std::unique_ptr<crucible_serve> owned(serve);
    // A loop that its shutdown command ended is healthy: it still writes its states, as the CLI does at its end.
    if (serve->shutdown) serve->ended = CRUCIBLE_OK;
    int32_t status = serve->ended;
    if (!serve->ended) {
      serve->sink_threw = false;
      status = ServeOperation(serve, [&](const auto& end) -> int32_t {
        const int finished = serve->backend->Finish();
        if (finished != 0)
          return end(FailWithInt(CRUCIBLE_E_POISONED, "the serve loop ended with exit status ", finished,
                                 "the serve loop ended with a nonzero exit status"),
                     finished);
        if (serve->sink_threw)
          return Fail(CRUCIBLE_E_UNKNOWN, "the line sink threw an exception (sinks must not throw); every line of the "
                                          "stop was delivered");
        return CRUCIBLE_OK;
      });
    } else {
      RestoreEndedLastError(serve);
    }
    exit = serve->exit_status;
    // Free in record mode: destructors must not throw. A counted HIP failure poisons nothing more (the handle is gone),
    // so it only changes the result.
    const unsigned long recorded = crucible::RecordedDeviceFailures();
    {
      const crucible::FatalScope record(crucible::FatalMode::kRecord);
      owned.reset();
    }
    if (crucible::RecordedDeviceFailures() != recorded) {
      if (exit == 0) exit = 1;
      return Fail(CRUCIBLE_E_DEVICE, "HIP error during the serve stop (see stderr); the handle is freed");
    }
    return status;
  });
  if (exit_status && stopped) *exit_status = exit;
  return rc;
}

}  // extern "C"
