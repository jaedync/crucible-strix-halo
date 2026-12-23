// Pinned host staging buffer for the DeepSeek-V4.1 Engram prefetch, with a pageable fallback.
// It needs only the HIP host API, so the host unit test (tests/deepseekv41/test_deepseekv41_expert_store.cc) can run it.
#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include "../../runtime/fatal.h"

// Same contract as engine/gfx1151/common.h, repeated for the host test (as in expert_store.h).
#ifndef HIP_OK_CLEANUP
#define HIP_OK_CLEANUP(x)                                                                             \
  do {                                                                                                \
    hipError_t e_ = (x);                                                                              \
    if (e_ != hipSuccess) crucible::HipCleanupFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)
#endif

namespace crucible::deepseekv41 {

// RAII pinned host staging buffer with HIP_OK_CLEANUP teardown (falls back to pageable vector if hipHostMalloc fails).
struct Dsv41PinnedHostBuf {
  uint8_t* ptr = nullptr;
  size_t bytes = 0;
  bool pinned = false;
  std::vector<uint8_t> fallback;

  Dsv41PinnedHostBuf() = default;
  explicit Dsv41PinnedHostBuf(size_t n) { Resize(n); }
  ~Dsv41PinnedHostBuf() { Release(); }

  Dsv41PinnedHostBuf(const Dsv41PinnedHostBuf&) = delete;
  Dsv41PinnedHostBuf& operator=(const Dsv41PinnedHostBuf&) = delete;
  Dsv41PinnedHostBuf(Dsv41PinnedHostBuf&& o) noexcept
      : ptr(o.ptr), bytes(o.bytes), pinned(o.pinned), fallback(std::move(o.fallback)) {
    o.ptr = nullptr;
    o.bytes = 0;
    o.pinned = false;
    if (!pinned && !fallback.empty()) ptr = fallback.data();
  }
  Dsv41PinnedHostBuf& operator=(Dsv41PinnedHostBuf&& o) noexcept {
    if (this != &o) {
      Release();
      ptr = o.ptr;
      bytes = o.bytes;
      pinned = o.pinned;
      fallback = std::move(o.fallback);
      o.ptr = nullptr;
      o.bytes = 0;
      o.pinned = false;
      if (!pinned && !fallback.empty()) ptr = fallback.data();
    }
    return *this;
  }

  void Release() noexcept {
    if (pinned && ptr) {
      HIP_OK_CLEANUP(hipHostFree(ptr));
    }
    ptr = nullptr;
    bytes = 0;
    pinned = false;
    fallback.clear();
  }

  void Resize(size_t n) {
    if (n <= bytes && ptr != nullptr) return;
    Release();
    if (n == 0) return;
    void* p = nullptr;
    const hipError_t err = hipHostMalloc(&p, n, hipHostMallocDefault);
    if (err == hipSuccess && p != nullptr) {
      ptr = static_cast<uint8_t*>(p);
      bytes = n;
      pinned = true;
    } else {
      // ROCm keeps the failure as its sticky last error, and a later successful call does not clear it. Consume it
      // here, or the next hipGetLastError() check after a kernel launch fails the request for an error that this
      // fallback already handled.
      (void)hipGetLastError();
      LogFallbackOnce(n, err);
      fallback.resize(n);
      ptr = fallback.data();
      bytes = n;
      pinned = false;
    }
  }

 private:
  // One line for the process: the prefetch ring allocates several buffers, and each one can fail.
  static void LogFallbackOnce(size_t n, hipError_t err) {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) return;
    std::fprintf(stderr, "deepseekv41: hipHostMalloc(%zu bytes) failed (%s); staging buffers use pageable memory\n", n,
                 err == hipSuccess ? "null pointer" : hipGetErrorString(err));
  }
};

}  // namespace crucible::deepseekv41
