// A CPU stand-in for the HIP names that engine/runtime/qsa_kv_slab.h uses. replay.py writes a copy of that header that
// includes this file and calls HostLaunch for each kernel launch. ASan and UBSan then watch the real slab class.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#define __global__ static
#define __launch_bounds__(threads)

struct dim3 {
  int x, y;
  explicit dim3(int nx = 0, int ny = 0) : x(nx), y(ny) {}
};
inline dim3 blockIdx, threadIdx;

using __half = uint16_t;

enum hipError_t { hipSuccess, hipErrorOutOfMemory };
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };

namespace host_hip {
inline size_t refuse_bytes = 0;  // an allocation of this size fails
inline void Check(hipError_t error, const char* call) {
  if (error != hipSuccess) throw std::runtime_error(std::string("device call failed: ") + call);
}
}  // namespace host_hip

#define HIP_OK(call) host_hip::Check(call, #call)
#define HIP_OK_CLEANUP(call) static_cast<void>(call)

template <class T>
hipError_t hipMalloc(T** out, size_t bytes) {
  if (bytes == host_hip::refuse_bytes) return hipErrorOutOfMemory;
  *out = static_cast<T*>(std::malloc(bytes));
  if (!*out) return hipErrorOutOfMemory;
  std::memset(static_cast<void*>(*out), 0xCD, bytes);
  return hipSuccess;
}
inline hipError_t hipFree(void* p) {
  std::free(p);
  return hipSuccess;
}
inline hipError_t hipMemset(void* p, int value, size_t bytes) {
  std::memset(p, value, bytes);
  return hipSuccess;
}
inline hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind) {
  std::memcpy(dst, src, bytes);
  return hipSuccess;
}
inline hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind, int) {
  return hipMemcpy(dst, src, bytes, kind);
}
inline hipError_t hipStreamSynchronize(int) { return hipSuccess; }
inline hipError_t hipGetLastError() { return hipSuccess; }

// The two slab kernels have no barrier and no shared memory, so a loop over the threads computes the same bytes.
template <class Kernel>
void HostLaunch(dim3 grid, int threads, Kernel kernel) {
  for (blockIdx.y = 0; blockIdx.y < grid.y; ++blockIdx.y)
    for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x)
      for (threadIdx.x = 0; threadIdx.x < threads; ++threadIdx.x) kernel();
}
