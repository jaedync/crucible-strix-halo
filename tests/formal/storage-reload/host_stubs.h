// The device calls that state_disk.h names, on host memory, and a snapshot type for StateDisk. As tests/state_siblings_test.cpp.
#pragma once
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

template <class T>
int hipHostMalloc(T** out, size_t bytes) {
  *out = static_cast<T*>(std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096));
  return 0;
}
inline int hipHostFree(void* memory) { std::free(memory); return 0; }
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
inline int hipMemcpy(void* out, const void* in, size_t bytes, int) { std::memcpy(out, in, bytes); return 0; }
inline int hipStreamSynchronize(int) { return 0; }
#define HIP_OK(expr) assert((expr) == 0)
#define HIP_OK_CLEANUP(expr) HIP_OK(expr)
