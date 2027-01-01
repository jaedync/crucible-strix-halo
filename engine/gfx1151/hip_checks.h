// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../runtime/fatal.h"
#ifndef HIP_OK_CLEANUP  // Host tests supply HIP stubs and the two check macros.
#include "common.h"
#endif

namespace crucible {

// These helpers already throw outside the C ABI. Keep the operation name and the HIP failure kind.
inline void CheckHipDevice(hipError_t status, const char* context, const char* operation) {
  if (status != hipSuccess) ThrowHipError(context, operation, hipGetErrorString(status));
}

// Declare after the host buffers: a pending async copy must finish before they leave scope.
class HipStreamSyncGuard {
 public:
  explicit HipStreamSyncGuard(hipStream_t stream) : stream_(stream) {}
  HipStreamSyncGuard(const HipStreamSyncGuard&) = delete;
  HipStreamSyncGuard& operator=(const HipStreamSyncGuard&) = delete;
  ~HipStreamSyncGuard() {
    if (armed_) HIP_OK_CLEANUP(hipStreamSynchronize(stream_));
  }
  void Dismiss() noexcept { armed_ = false; }

 private:
  hipStream_t stream_;
  bool armed_ = true;
};

// End capture once, even if recording throws. Keep ownership of any graph returned on failure.
class HipGraphCapture {
 public:
  explicit HipGraphCapture(hipStream_t stream) : stream_(stream) {
    HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
  }
  HipGraphCapture(const HipGraphCapture&) = delete;
  HipGraphCapture& operator=(const HipGraphCapture&) = delete;
  ~HipGraphCapture() {
    if (active_) HIP_OK_CLEANUP(hipStreamEndCapture(stream_, &graph_));
    if (graph_) HIP_OK_CLEANUP(hipGraphDestroy(graph_));
  }
  hipGraph_t Finish() {
    active_ = false;
    HIP_OK(hipStreamEndCapture(stream_, &graph_));
    return graph_;
  }

 private:
  hipStream_t stream_;
  hipGraph_t graph_ = nullptr;
  bool active_ = true;
};

}  // namespace crucible
