// SPDX-License-Identifier: Apache-2.0
// The host sleeps while the device runs a long prompt pass.
//
// A HIP wait keeps one core busy until the device is done: 4.7 s for a prompt of 16,384 tokens. The cores and the GPU
// share one power budget, so a host that sleeps leaves about 1 W more for the GPU. A decode step does not use this
// wait, because a sleep can end up to 0.2 ms after the device.
// Host code can include this file (tests/nemochonk/test_prompt_pass.cc).
#pragma once

#ifdef __HIPCC__
#include "weights.h"
#endif

#include <chrono>
#include <thread>

namespace crucible::nemochonk {

// Event: Record() marks the work that the host has given to stream 0. Ready() is true when the device has done it.
template <class Event>
class PassWait {
 public:
  // Each pass sets the state, so a decode step cannot inherit the wait of a long pass before it.
  void Begin(bool long_pass) { pending_ = long_pass; }

  // Sleep until the work on stream 0 is done, if the last pass is a long one. Returns the number of sleeps.
  long Sleep() {
    if (!pending_) return 0;
    pending_ = false;
    event_.Record();
    long sleeps = 0;
    while (!event_.Ready()) {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      ++sleeps;
    }
    return sleeps;
  }

  // Other passes run between two layers of a long pass. The host sleeps until the layers before them are done.
  // Then the rest of the long pass has its wait again.
  class Pause {
   public:
    explicit Pause(PassWait& wait) : wait_(wait), pending_(wait.pending_) { wait.Sleep(); }
    Pause(const Pause&) = delete;
    Pause& operator=(const Pause&) = delete;
    ~Pause() { wait_.pending_ = pending_; }

   private:
    PassWait& wait_;
    const bool pending_;
  };

 private:
  Event event_;
  bool pending_ = false;
};

#ifdef __HIPCC__
class StreamEvent {
 public:
  StreamEvent() = default;
  StreamEvent(const StreamEvent&) = delete;
  StreamEvent& operator=(const StreamEvent&) = delete;
  ~StreamEvent() {
    if (event_) HIP_OK_CLEANUP(hipEventDestroy(event_));
  }
  void Record() {
    if (!event_) HIP_OK(hipEventCreateWithFlags(&event_, hipEventDisableTiming));
    HIP_OK(hipEventRecord(event_, nullptr));
  }
  bool Ready() const {
    const hipError_t status = hipEventQuery(event_);
    if (status == hipErrorNotReady) return false;
    HIP_OK(status);
    return true;
  }

 private:
  hipEvent_t event_ = nullptr;
};
#endif

}  // namespace crucible::nemochonk
