// Fatal engine errors: a HIP runtime failure (HIP_OK), an invalid CRUCIBLE_* switch and a checkpoint load error.
// The CLI binaries print the message and exit with the old code, as before. A C ABI call (engine/ffi) runs inside a
// FatalScope, so the same failure throws FatalError and a host process (the Rust server) outlives it; the C layer
// maps FatalError to a status and poisons the session after a device failure.
// No HIP include: the CPU fake backend and the C++ tests use this header too.
#pragma once
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace crucible {

enum class FatalKind { kDevice, kSwitch, kLoad };

// What a fatal error does on the calling thread.
enum class FatalMode {
  kExit,    // print and exit (the default; the CLI binaries)
  kThrow,   // print and throw FatalError (a C ABI call)
  kRecord,  // print, count and continue (a C ABI free: destructors must not throw)
};

class FatalError : public std::runtime_error {
 public:
  FatalError(FatalKind kind, int exit_code, const std::string& message)
      : std::runtime_error(message), kind_(kind), exit_code_(exit_code) {}
  FatalKind Kind() const { return kind_; }
  int ExitCode() const { return exit_code_; }

 private:
  FatalKind kind_;
  int exit_code_;
};

namespace fatal_detail {
inline thread_local FatalMode mode = FatalMode::kExit;
inline thread_local unsigned long recorded = 0;  // device failures that did not throw (kRecord, or during unwinding)
// The counts of BackgroundDeviceFailures are static: a worker can outlive its owner thread, and an owner can still run at
// process exit. The owner threads take them in turn. A new owner reads from the value that it finds, so two owners share a
// count only if the older one, or its worker, still runs after 64 newer binds. A failure then also poisons the other engine.
inline constinit std::array<std::atomic_ulong, 64> background_counts{};
inline constinit std::atomic_uint background_owners = 0;
struct BackgroundOwner {
  std::atomic_ulong* count = nullptr;
  unsigned long start = 0;
};
inline constinit thread_local BackgroundOwner background{};
// A thread_local with a destructor calls __cxa_thread_atexit, and glibc then keeps a plugin mapped after dlclose until the
// thread ends.
static_assert(std::is_trivially_destructible_v<BackgroundOwner>);
static_assert(std::is_trivially_destructible_v<decltype(background_counts)>);  // read at process exit
}  // namespace fatal_detail

// Sets the mode of this thread for its lifetime and restores the earlier mode after.
class FatalScope {
 public:
  explicit FatalScope(FatalMode mode) : saved_(fatal_detail::mode) { fatal_detail::mode = mode; }
  ~FatalScope() { fatal_detail::mode = saved_; }
  FatalScope(const FatalScope&) = delete;
  FatalScope& operator=(const FatalScope&) = delete;

 private:
  FatalMode saved_;
};

inline FatalMode CurrentFatalMode() noexcept { return fatal_detail::mode; }
inline unsigned long RecordedDeviceFailures() noexcept {
  const auto& own = fatal_detail::background;
  return fatal_detail::recorded + (own.count ? own.count->load(std::memory_order_relaxed) - own.start : 0);
}

// Bind an asynchronous release to its owner at setup. The worker can outlive the owner's last
// explicit drain, so it needs a counter that stays valid even if the owner thread ends.
inline std::atomic_ulong* BackgroundDeviceFailures() noexcept {
  auto& own = fatal_detail::background;
  if (!own.count) {
    auto& counts = fatal_detail::background_counts;
    own.count = &counts[fatal_detail::background_owners.fetch_add(1, std::memory_order_relaxed) % counts.size()];
    own.start = own.count->load(std::memory_order_relaxed);
  }
  return own.count;
}

// Transfer a helper's failures to the thread that returns the C ABI status.
inline void RecordDeviceFailures(unsigned long count) noexcept { fatal_detail::recorded += count; }

// Like HipFailed, retain the count if formatting the device error runs out of memory.
[[noreturn]] [[gnu::cold]] inline void ThrowHipError(const char* context, const char* operation, const char* error) {
  // The CLI serve guard maps ordinary errors to status 2 and rethrows C ABI errors.
  const auto message = [&] { return std::string(context) + ": " + operation + ": " + error; };
  if (CurrentFatalMode() == FatalMode::kExit) throw std::runtime_error(message());
  ++fatal_detail::recorded;
  std::fprintf(stderr, "%s: %s: %s\n", context, operation, error);
  FatalError failure(FatalKind::kDevice, 1, message());
  --fatal_detail::recorded;
  throw failure;
}

// Prints message and a newline, then exits with exit_code or throws. A throw during stack unwinding would end the
// process (std::terminate), so then it exits as before.
[[noreturn]] [[gnu::cold]] [[gnu::noinline]] inline void Fatal(FatalKind kind, int exit_code,
                                                                 const std::string& message) {
  std::fprintf(stderr, "%s\n", message.c_str());
  if (fatal_detail::mode == FatalMode::kThrow && std::uncaught_exceptions() == 0)
    throw FatalError(kind, exit_code, message);
  std::exit(exit_code);
}

// An invalid CRUCIBLE_* switch value or switch combination (exit code 2 in the CLI unless the site used another).
[[noreturn]] inline void SwitchFatal(const std::string& message, int exit_code = 2) {
  Fatal(FatalKind::kSwitch, exit_code, message);
}

// A checkpoint or model file that the engine cannot load (exit code 1 in the CLI).
[[noreturn]] inline void LoadFatal(const std::string& message, int exit_code = 1) {
  Fatal(FatalKind::kLoad, exit_code, message);
}

// printf-style text for Fatal (the sites kept their old format strings).
[[gnu::format(printf, 1, 2)]] inline std::string FatalText(const char* format, ...) {
  va_list args;
  va_start(args, format);
  va_list copy;
  va_copy(copy, args);
  const int n = std::vsnprintf(nullptr, 0, format, copy);
  va_end(copy);
  std::string text(n > 0 ? size_t(n) : 0, '\0');
  if (n > 0) std::vsnprintf(text.data(), text.size() + 1, format, args);
  va_end(args);
  return text;
}

// A failed HIP call (HIP_OK). kExit: print and exit(1), as before. kThrow: increment recorded before any heap
// allocation so OOM during message formatting still signals a device failure, then decrement once FatalError(kDevice)
// is built to throw; during unwinding or in kRecord, keep the count incremented and return so cleanup completes.
[[gnu::cold]] [[gnu::noinline]] inline void HipFailed(const char* error_text, const char* file, int line,
                                                    const char* expression) {
  const FatalMode mode = fatal_detail::mode;
  if (mode != FatalMode::kExit) ++fatal_detail::recorded;
  std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", error_text, file, line, expression);
  if (mode == FatalMode::kExit) std::exit(1);
  if (mode == FatalMode::kThrow && std::uncaught_exceptions() == 0) {
    FatalError err(FatalKind::kDevice, 1,
                   "HIP error " + std::string(error_text) + " at " + file + ":" + std::to_string(line) + ": " +
                       expression);
    --fatal_detail::recorded;
    throw err;
  }
}

// A failed HIP call in a destructor or other cleanup (HIP_OK_CLEANUP). A destructor is noexcept, so a throw from one at
// a normal scope exit ends the process (std::terminate): this never throws. kExit: print and exit(1), as HIP_OK.
// kThrow and kRecord: count before printing; the C layer then returns CRUCIBLE_E_DEVICE and poisons the engine.
[[gnu::cold]] [[gnu::noinline]] inline void HipCleanupFailed(const char* error_text, const char* file, int line,
                                                           const char* expression) noexcept {
  if (fatal_detail::mode != FatalMode::kExit) ++fatal_detail::recorded;
  std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", error_text, file, line, expression);
  if (fatal_detail::mode == FatalMode::kExit) std::exit(1);
}

}  // namespace crucible
