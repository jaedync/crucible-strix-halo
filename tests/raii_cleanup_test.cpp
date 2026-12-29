// Host-only ASan+UBSan RAII and cleanup unit tests (no ROCm toolchain required).
// Directly tests production SpecSteps (engine/runtime/spec_steps.h), SnapshotChunkPool
// (engine/runtime/snapshot_bytes.h), nemochonk::Buffer (engine/model/nemochonk/weights.h),
// and FatalScope / HIP_OK_CLEANUP teardown contracts (engine/runtime/fatal.h).
#include "../engine/runtime/fatal.h"

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
constexpr hipError_t hipErrorMemoryAllocation = 2;
constexpr hipError_t hipErrorInvalidValue = 1;
using hipEvent_t = void*;
using hipStream_t = void*;

std::mutex g_mu;
std::unordered_set<void*> g_live_events;
std::unordered_map<void*, size_t> g_live_host;
std::atomic<uintptr_t> g_next_event{0x4000};
std::atomic<int> g_fail_event_create_after{-1};
std::atomic<int> g_fail_event_destroy_after{-1};
std::atomic<int> g_fail_host_free_after{-1};
std::atomic<int> g_double_destroys{0};
std::atomic<int> g_null_destroys{0};

bool ShouldTrigger(std::atomic<int>& counter) {
  int cur = counter.load(std::memory_order_relaxed);
  while (cur >= 0) {
    if (cur == 0) return true;
    if (counter.compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) return false;
  }
  return false;
}

void ResetMocks() {
  g_fail_event_create_after.store(-1, std::memory_order_relaxed);
  g_fail_event_destroy_after.store(-1, std::memory_order_relaxed);
  g_fail_host_free_after.store(-1, std::memory_order_relaxed);
  g_double_destroys.store(0, std::memory_order_relaxed);
  g_null_destroys.store(0, std::memory_order_relaxed);
}

const char* hipGetErrorString(hipError_t err) {
  return err == hipSuccess ? "hipSuccess" : "mockHipError";
}

hipError_t hipEventCreate(hipEvent_t* ev) {
  if (ShouldTrigger(g_fail_event_create_after)) return hipErrorMemoryAllocation;
  void* handle = reinterpret_cast<void*>(g_next_event.fetch_add(16, std::memory_order_relaxed));
  std::lock_guard<std::mutex> lk(g_mu);
  g_live_events.insert(handle);
  *ev = handle;
  return hipSuccess;
}

hipError_t hipEventDestroy(hipEvent_t ev) {
  if (!ev) {
    g_null_destroys.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidValue;
  }
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_live_events.erase(ev) != 1) {
      g_double_destroys.fetch_add(1, std::memory_order_relaxed);
      return hipErrorInvalidValue;
    }
  }
  return ShouldTrigger(g_fail_event_destroy_after) ? hipErrorInvalidValue : hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t, int) { return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
hipError_t hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) {
  *ms = 0.25f;
  return hipSuccess;
}

constexpr int hipMemcpyDeviceToHost = 0;
constexpr int hipMemcpyHostToDevice = 1;
hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, int) {
  if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
  return hipSuccess;
}
hipError_t hipStreamSynchronize(int) { return hipSuccess; }

hipError_t hipHostMalloc(uint8_t** out, size_t bytes) {
  void* p = std::malloc(bytes ? bytes : 1);
  if (!p) return hipErrorMemoryAllocation;
  std::lock_guard<std::mutex> lk(g_mu);
  g_live_host[p] = bytes;
  *out = static_cast<uint8_t*>(p);
  return hipSuccess;
}

hipError_t hipHostFree(void* p) {
  if (!p) return hipSuccess;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_live_host.erase(p) != 1) {
      g_double_destroys.fetch_add(1, std::memory_order_relaxed);
      return hipErrorInvalidValue;
    }
  }
  std::free(p);
  return ShouldTrigger(g_fail_host_free_after) ? hipErrorInvalidValue : hipSuccess;
}

double Now() { return 1.0; }

}  // namespace

#define HIP_OK(x)                                                                         \
  do {                                                                                    \
    hipError_t e_ = (x);                                                                  \
    if (e_ != hipSuccess) crucible::HipFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)

#define HIP_OK_CLEANUP(x)                                                                             \
  do {                                                                                                \
    hipError_t e_ = (x);                                                                              \
    if (e_ != hipSuccess) crucible::HipCleanupFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)

#include "../engine/runtime/spec_steps.h"
#include "../engine/runtime/snapshot_bytes.h"
#include "../engine/model/nemochonk/weights.h"

namespace {

size_t LiveEvents() {
  std::lock_guard<std::mutex> lk(g_mu);
  return g_live_events.size();
}

size_t LiveHostAllocs() {
  std::lock_guard<std::mutex> lk(g_mu);
  return g_live_host.size();
}

void TestSpecStepsLifecycleAndOom() {
  ResetMocks();
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);

  // 1. Enabling SpecSteps allocates 2 events; destroying it must release both.
  {
    SpecSteps steps;
    steps.Enable(true);
    assert(LiveEvents() == 2);
    steps.Begin();
    steps.End(SpecSteps::kVerify, 1);
    steps.StepDone();
    assert(steps.Steps() == 1);
  }
  assert(LiveEvents() == 0);
  assert(g_double_destroys.load() == 0);
  assert(g_null_destroys.load() == 0);

  // 2. Partial hipEventCreate failure on the 2nd event must free the 1st event without leaking.
  g_fail_event_create_after.store(1, std::memory_order_relaxed);
  {
    SpecSteps steps;
    bool threw = false;
    try {
      steps.Enable(true);
    } catch (const crucible::FatalError& err) {
      threw = (err.Kind() == crucible::FatalKind::kDevice);
    }
    assert(threw);
  }
  ResetMocks();
  assert(LiveEvents() == 0);
  assert(g_double_destroys.load() == 0);
  assert(g_null_destroys.load() == 0);

  // 3. Failing hipEventDestroy under FatalMode::kThrow must record failure without std::terminate().
  const unsigned long rec_before = crucible::RecordedDeviceFailures();
  g_fail_event_destroy_after.store(0, std::memory_order_relaxed);
  {
    SpecSteps steps;
    steps.Enable(true);
    assert(LiveEvents() == 2);
  }
  ResetMocks();
  assert(LiveEvents() == 0);
  assert(crucible::RecordedDeviceFailures() > rec_before);

  // 4. Move construction and move assignment (used by GenResult) must transfer event ownership cleanly.
  {
    SpecSteps first;
    first.Enable(true);
    assert(LiveEvents() == 2);
    SpecSteps moved(std::move(first));
    assert(LiveEvents() == 2);
    SpecSteps assigned;
    assigned.Enable(true);
    assert(LiveEvents() == 4);
    assigned = std::move(moved);
    assert(LiveEvents() == 2);
  }
  assert(LiveEvents() == 0);
  assert(g_double_destroys.load() == 0);
}

void TestSnapshotChunkPoolCleanup() {
  ResetMocks();
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  {
    crucible::SnapshotChunkPool pool;
    auto chunk = pool.Take();
    assert(chunk.host != nullptr);
    assert(LiveHostAllocs() == 1);
    pool.Give(chunk);
  }
  assert(LiveHostAllocs() == 0);
  assert(g_double_destroys.load() == 0);
}

void TestNemochonkBufferHostResetAndDestruction() {
  crucible::nemochonk::Buffer buf;
  buf.Allocate(4096);
  assert(buf.Data() != nullptr);
  buf.Reset();
  assert(buf.Data() == nullptr);
  buf.Reset();  // idempotent
  assert(buf.Data() == nullptr);
  assert(buf.TryAllocate(2048));
  assert(buf.Data() != nullptr);
}

}  // namespace

int main() {
  TestSpecStepsLifecycleAndOom();
  TestSnapshotChunkPoolCleanup();
  TestNemochonkBufferHostResetAndDestruction();
  std::puts("PASS: raii_cleanup_test");
  return 0;
}
