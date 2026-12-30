// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "full_kv_storage.h"
#include "../gfx1151/common.h"
#include "../runtime/batch_admission.h"

namespace crucible::ffi {

class FullKvGpuMemory final : public FullKvMemory {
 public:
  explicit FullKvGpuMemory(hipStream_t stream) : stream_(stream) {}

  Allocation Allocate(size_t bytes) override {
    uint8_t* ptr = nullptr;
    const auto status = hipMalloc(&ptr, bytes);
    if (status == hipErrorOutOfMemory) {
      (void)hipGetLastError();  // Allow the coordinator to pause a newer lease.
      return {};
    }
    HIP_OK(status);
    return Allocation(ptr, [](uint8_t* p) { HIP_OK_CLEANUP(hipFree(p)); });
  }
  bool HasRoom(size_t bytes, uint64_t reserve) const override {
    if (!reserve) return true;
    const auto available = AvailableHostMemory().value_or(0);
    return available >= reserve && bytes <= available - reserve;
  }
  void Synchronize() override { HIP_OK(hipStreamSynchronize(stream_)); }
  void Copy(void* dst, const void* src, size_t bytes) override {
    HIP_OK(hipMemcpyWithStream(dst, src, bytes, hipMemcpyDefault, stream_));
  }
  void Transfer(KvPlanes p, uint8_t* host, bool restore) override {
    if (p.pitch == p.width) {
      if (restore) Copy(p.base, host, p.Bytes());
      else Copy(host, p.base, p.Bytes());
      return;
    }
    HIP_OK(hipMemcpy2DAsync(restore ? p.base : host, restore ? p.pitch : p.width,
                            restore ? host : p.base, restore ? p.width : p.pitch, p.width, p.count,
                            restore ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, stream_));
    Synchronize();  // The caller can free its host buffer immediately.
  }

 private:
  hipStream_t stream_;
};

}  // namespace crucible::ffi
