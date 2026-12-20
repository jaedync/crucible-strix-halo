#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_fp16.h>

// Minimal host-only HIP API for the DeepSeek-V4.1 expert-store unit test. The test supplies
// deterministic software implementations of these calls; no ROCm runtime is needed.
#define __host__
#define __device__
#define __forceinline__ inline

typedef int hipError_t;
constexpr hipError_t hipSuccess = 0;

enum hipMemcpyKind {
  hipMemcpyHostToDevice = 1,
  hipMemcpyDeviceToHost = 2,
  hipMemcpyDeviceToDevice = 3,
};

struct ihipStream_t;
struct ihipEvent_t;
typedef ihipStream_t* hipStream_t;
typedef ihipEvent_t* hipEvent_t;

#define hipStreamNonBlocking 0x1u
#define hipEventDisableTiming 0x2u
#define hipHostRegisterDefault 0x0u
#define hipHostMallocDefault 0x0u
#define hipDeviceAttributeIntegrated 1

hipError_t hipGetDevice(int* device);
hipError_t hipDeviceGetAttribute(int* value, int attribute, int device);

const char* hipGetErrorString(hipError_t error);
hipError_t hipMalloc(void** ptr, size_t bytes);
template <class T>
hipError_t hipMalloc(T** ptr, size_t bytes) {
  return hipMalloc(reinterpret_cast<void**>(ptr), bytes);
}
hipError_t hipFree(void* ptr);
hipError_t hipHostRegister(void* ptr, size_t bytes, unsigned int flags);
hipError_t hipHostUnregister(void* ptr);
hipError_t hipHostMalloc(void** ptr, size_t bytes, unsigned int flags);
hipError_t hipHostFree(void* ptr);
hipError_t hipHostGetDevicePointer(void** ptr, void* host_ptr, unsigned int flags);
hipError_t hipMemset(void* ptr, int value, size_t bytes);
hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind);
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind, hipStream_t stream);
hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int flags);
hipError_t hipStreamDestroy(hipStream_t stream);
hipError_t hipStreamSynchronize(hipStream_t stream);
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int flags);
hipError_t hipEventDestroy(hipEvent_t event);
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream);
hipError_t hipEventSynchronize(hipEvent_t event);
hipError_t hipGetLastError(void);
