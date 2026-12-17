// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace fixture {
inline void Check(hipError_t e, const char* expr, int line) {
  if (e == hipSuccess) return;
  std::fprintf(stderr, "%s:%d: %s\n", expr, line, hipGetErrorString(e));
  std::exit(1);
}
#define NK_CHECK(expr) ::fixture::Check((expr), #expr, __LINE__)

template <typename T> struct Buffer {
  T* ptr = nullptr;
  size_t n;
  explicit Buffer(size_t count) : n(count) { NK_CHECK(hipMalloc(&ptr, n*sizeof(T))); }
  explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
    NK_CHECK(hipMemcpy(ptr, v.data(), n*sizeof(T), hipMemcpyHostToDevice));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { NK_CHECK(hipFree(ptr)); }
  std::vector<T> Get() const {
    std::vector<T> y(n);
    NK_CHECK(hipMemcpy(y.data(), ptr, n*sizeof(T), hipMemcpyDeviceToHost));
    return y;
  }
};
}  // namespace fixture
