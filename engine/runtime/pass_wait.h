// SPDX-License-Identifier: Apache-2.0
// The host sleeps while the device runs a long prompt pass.
//
// A blocking HIP wait keeps one CPU core busy until the device finishes the pass. On an APU with one shared package
// power budget, a sleeping host leaves about 1 W more power headroom for the GPU. Decode and verify steps do not use
// this wait, because a 200 us sleep can finish after the device.
//
// Leaf header (tools/layout.py LEAVES): includes only the standard library so host unit tests and every model family
// can include it without upward layering edges.
#pragma once

#include <chrono>
#include <thread>
#include <utility>

namespace crucible::runtime {

// Minimum token rows in one pass to enable host sleep-wait. Decode, verify, and small chunks stay below this limit.
inline constexpr int kLongPassMinRows = 256;

// Poll interval while the host waits for a long prompt pass to complete.
inline constexpr auto kPassWaitPollInterval = std::chrono::microseconds(200);

// Event contract:
// - Record() marks all work already queued on the default or bound stream.
// - Ready() returns true when the device has completed that work (and reports errors on failure).
// A stream-aware Event also provides RecordOn(Stream) for non-default streams.
template <class Event>
class PassWait {
 public:
  PassWait() = default;
  template <class... Args>
  explicit PassWait(Args&&... args) : event_(std::forward<Args>(args)...) {}

  PassWait(const PassWait&) = delete;
  PassWait& operator=(const PassWait&) = delete;
  PassWait(PassWait&& other) noexcept
      : event_(std::move(other.event_)), pending_(std::exchange(other.pending_, false)) {}
  PassWait& operator=(PassWait&& other) noexcept {
    if (this != &other) {
      event_ = std::move(other.event_);
      pending_ = std::exchange(other.pending_, false);
    }
    return *this;
  }

  // Set the wait state for the current pass. A short pass clears any pending wait from an earlier long pass.
  void Begin(bool long_pass) noexcept { pending_ = long_pass; }

  bool Pending() const noexcept { return pending_; }

  // Sleep until the queued device work is done if the active pass is a long pass. Return the number of sleeps.
  long Sleep() {
    if (!pending_) return 0;
    pending_ = false;
    event_.Record();
    return WaitLoop();
  }

  // Stream-aware Sleep: record on stream through event_.RecordOn(stream) when a long pass is pending.
  template <class Stream>
  long Sleep(Stream stream) {
    if (!pending_) return 0;
    pending_ = false;
    event_.RecordOn(stream);
    return WaitLoop();
  }

  // Pause an active long pass while another pass or mid-pass readback runs.
  // The host sleeps until the work queued before the pause is done, runs the inner work with pending_ cleared,
  // and restores the outer pending_ state on scope exit (including during stack unwinding).
  class Pause {
   public:
    explicit Pause(PassWait& wait) : wait_(wait), pending_(wait.pending_) { wait.Sleep(); }
    template <class Stream>
    Pause(PassWait& wait, Stream stream) : wait_(wait), pending_(wait.pending_) {
      wait.Sleep(stream);
    }
    Pause(const Pause&) = delete;
    Pause& operator=(const Pause&) = delete;
    ~Pause() { wait_.pending_ = pending_; }

   private:
    PassWait& wait_;
    const bool pending_;
  };

  Event& GetEvent() noexcept { return event_; }
  const Event& GetEvent() const noexcept { return event_; }

 private:
  long WaitLoop() {
    long sleeps = 0;
    while (!event_.Ready()) {
      std::this_thread::sleep_for(kPassWaitPollInterval);
      ++sleeps;
    }
    return sleeps;
  }

  Event event_{};
  bool pending_ = false;
};

#ifdef __HIPCC__
// Default HIP error policy using crucible::HipFailed and crucible::HipCleanupFailed (engine/runtime/fatal.h,
// matching the HIP_OK and HIP_OK_CLEANUP contract across all plugins). Under __HIPCC__, hipcc pre-includes
// <hip/hip_runtime.h> automatically; omitting an explicit <hip/...> include keeps this header a valid layout leaf.
struct HipErrorPolicy {
  static void Check(hipError_t status, const char* file, int line, const char* expr) {
    if (status != hipSuccess) crucible::HipFailed(hipGetErrorString(status), file, line, expr);
  }
  static void Cleanup(hipError_t status, const char* file, int line, const char* expr) noexcept {
    if (status != hipSuccess) crucible::HipCleanupFailed(hipGetErrorString(status), file, line, expr);
  }
};

template <class ErrorPolicy = HipErrorPolicy>
class BasicStreamEvent {
 public:
  explicit BasicStreamEvent(hipStream_t stream = nullptr) noexcept : stream_(stream) {}
  BasicStreamEvent(const BasicStreamEvent&) = delete;
  BasicStreamEvent& operator=(const BasicStreamEvent&) = delete;
  BasicStreamEvent(BasicStreamEvent&& other) noexcept
      : event_(std::exchange(other.event_, nullptr)), stream_(std::exchange(other.stream_, nullptr)) {}
  BasicStreamEvent& operator=(BasicStreamEvent&& other) noexcept {
    if (this != &other) {
      if (event_) ErrorPolicy::Cleanup(hipEventDestroy(event_), __FILE__, __LINE__, "hipEventDestroy(event_)");
      event_ = std::exchange(other.event_, nullptr);
      stream_ = std::exchange(other.stream_, nullptr);
    }
    return *this;
  }
  ~BasicStreamEvent() {
    if (event_) ErrorPolicy::Cleanup(hipEventDestroy(event_), __FILE__, __LINE__, "hipEventDestroy(event_)");
  }

  void SetStream(hipStream_t stream) noexcept { stream_ = stream; }
  hipStream_t Stream() const noexcept { return stream_; }

  void Record() { RecordOn(stream_); }
  void RecordOn(hipStream_t stream) {
    if (!event_) {
      ErrorPolicy::Check(hipEventCreateWithFlags(&event_, hipEventDisableTiming), __FILE__, __LINE__,
                         "hipEventCreateWithFlags(&event_, hipEventDisableTiming)");
      // Under FatalMode::kRecord, a create failure returns without throwing; do not pass a null event handle.
      if (!event_) return;
    }
    ErrorPolicy::Check(hipEventRecord(event_, stream), __FILE__, __LINE__, "hipEventRecord(event_, stream)");
  }
  bool Ready() const {
    if (!event_) return true;
    const hipError_t status = hipEventQuery(event_);
    if (status == hipErrorNotReady) return false;
    ErrorPolicy::Check(status, __FILE__, __LINE__, "hipEventQuery(event_)");
    return true;
  }

 private:
  hipEvent_t event_ = nullptr;
  hipStream_t stream_ = nullptr;
};

using StreamEvent = BasicStreamEvent<HipErrorPolicy>;
#endif

}  // namespace crucible::runtime
