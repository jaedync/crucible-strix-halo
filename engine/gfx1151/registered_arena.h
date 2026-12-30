#pragma once

#include <hip/hip_runtime.h>

#include "../runtime/fatal.h"
#include "uma_arena.h"

namespace crucible::uma {
// The GPU alias can differ from the CPU address. Keep it valid until the last
// transfer finishes, then release the HIP mapping before unmapping host pages.
class RegisteredArena {
 public:
  ~RegisteredArena() { Reset(); }
  bool Allocate(size_t bytes) noexcept {
    if (!host_.Allocate(bytes)) return false;
    auto status = hipHostRegister(host_.Data(), host_.Size(), hipHostRegisterDefault);
    if (status == hipSuccess) {
      registered_ = true;
      void* device = nullptr;
      status = hipHostGetDevicePointer(&device, host_.Data(), 0);
      if (status == hipSuccess && device) {
        device_ = static_cast<uint8_t*>(device);
        return true;
      }
    }
    const char* reason = status == hipSuccess ? "hipHostGetDevicePointer returned a null device pointer"
                                              : hipGetErrorString(status);
    std::fprintf(stderr, "UMA: HIP host mapping failed (%s). Using fallback memory.\n", reason);
    // An optional probe must not leave a sticky error for the next kernel.
    (void)hipGetLastError();
    Reset();
    return false;
  }
  void Reset() noexcept {
    if (registered_) {
      const auto status = hipHostUnregister(host_.Data());
      if (status != hipSuccess)
        HipCleanupFailed(hipGetErrorString(status), __FILE__, __LINE__, "hipHostUnregister");
      registered_ = false;
    }
    device_ = nullptr;
    host_.Reset();
  }
  uint8_t* Data() const noexcept { return host_.Data(); }
  uint8_t* Device() const noexcept { return device_; }
  size_t Size() const noexcept { return host_.Size(); }

 private:
  LockedArena host_;
  bool registered_ = false;
  uint8_t* device_ = nullptr;
};
}  // namespace crucible::uma
