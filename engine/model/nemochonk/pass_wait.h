// SPDX-License-Identifier: Apache-2.0
// The host sleeps while the device runs a long prompt pass.
//
// A HIP wait keeps one core busy until the device is done: 4.7 s for a prompt of 16,384 tokens. The cores and the GPU
// share one power budget, so a host that sleeps leaves about 1 W more for the GPU. A decode step does not use this
// wait, because a sleep can end up to 0.2 ms after the device.
#pragma once

#include "../../gfx1151/sleep_wait.h"
#include "weights.h"

#include <chrono>
#include <thread>

namespace crucible::nemochonk {

class PassWait {
 public:
  PassWait() = default;
  PassWait(const PassWait&) = delete;
  PassWait& operator=(const PassWait&) = delete;
  ~PassWait() {
    if (event_) HIP_OK_CLEANUP(hipEventDestroy(event_));
  }

  // A long pass goes to stream 0.
  void Expect() { pending_ = true; }

  // Sleep until the work on stream 0 is done, if a long pass is part of it. Returns the number of sleeps.
  long Sleep() {
    if (!pending_) return 0;
    pending_ = false;
    if (!event_) HIP_OK(hipEventCreateWithFlags(&event_, hipEventDisableTiming));
    HIP_OK(hipEventRecord(event_, nullptr));
    return SleepUntil(
        [&] {
          const hipError_t status = hipEventQuery(event_);
          if (status == hipErrorNotReady) return false;
          HIP_OK(status);
          return true;
        },
        [] { std::this_thread::sleep_for(std::chrono::microseconds(200)); });
  }

 private:
  hipEvent_t event_ = nullptr;
  bool pending_ = false;
};

}  // namespace crucible::nemochonk
