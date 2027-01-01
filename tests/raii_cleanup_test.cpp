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
#include <thread>
#include <sys/wait.h>
#include <unistd.h>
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

using hipGraph_t = void*;
constexpr int hipStreamCaptureModeThreadLocal = 1;
struct CaptureStub {
  int begin = 0, end = 0, destroy = 0, sync = 0;
  bool fail_begin = false, fail_end = false, fail_destroy = false;
  bool have_graph = true;
} capture;

hipError_t hipStreamSynchronize(hipStream_t stream) {
  assert(!stream);  // The default stream also needs a fence on unwind.
  ++capture.sync;
  return hipErrorInvalidValue;
}
hipError_t hipStreamBeginCapture(hipStream_t stream, int mode) {
  assert(stream == &capture && mode == hipStreamCaptureModeThreadLocal);
  ++capture.begin;
  return capture.fail_begin ? hipErrorInvalidValue : hipSuccess;
}
hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* graph) {
  assert(stream == &capture);
  ++capture.end;
  *graph = capture.have_graph ? &capture : nullptr;
  return capture.fail_end ? hipErrorInvalidValue : hipSuccess;
}
hipError_t hipGraphDestroy(hipGraph_t graph) {
  assert(graph == &capture);
  ++capture.destroy;
  return capture.fail_destroy ? hipErrorInvalidValue : hipSuccess;
}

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

#include "../engine/gfx1151/hip_checks.h"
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

void TestCliDeviceCheck() {
  // BatchedServeGuard maps an ordinary exception to CLI status 2, but forwards FatalError to the C ABI.
  assert(crucible::CurrentFatalMode() == crucible::FatalMode::kExit);
  try {
    crucible::CheckHipDevice(hipErrorInvalidValue, "MTP cache initialization failed", "hipMemset");
    assert(false);
  } catch (const crucible::FatalError&) {
    assert(false);
  } catch (const std::runtime_error& e) {
    assert(std::strstr(e.what(), "hipMemset"));
  }
}

void TestDeviceCheckAndSync() {
  using namespace crucible;
  const FatalScope scope(FatalMode::kThrow);
  const auto before = RecordedDeviceFailures();
  CheckHipDevice(hipSuccess, "model", "launch");
  try {
    HipStreamSyncGuard guard(nullptr);
    CheckHipDevice(hipErrorInvalidValue, "model", "badLaunch");
    assert(false);
  } catch (const FatalError& e) {
    assert(e.Kind() == FatalKind::kDevice && e.ExitCode() == 1);
    assert(std::strstr(e.what(), "model") && std::strstr(e.what(), "badLaunch"));
    assert(std::strstr(e.what(), "mockHipError"));
  }
  assert(capture.sync == 1 && RecordedDeviceFailures() == before + 1);
  {
    HipStreamSyncGuard guard(nullptr);
    guard.Dismiss();
  }
  assert(capture.sync == 1 && RecordedDeviceFailures() == before + 1);
}

void TestGraphCleanup() {
  using namespace crucible;
  const FatalScope scope(FatalMode::kThrow);
  // Even a failed end can return a graph. Release it once and preserve the first exception.
  for (bool emit_fails : {false, true}) {
    for (bool end_fails : {false, true}) {
      for (bool destroy_fails : {false, true}) {
        capture = {.fail_end = end_fails, .fail_destroy = destroy_fails};
        const auto before = RecordedDeviceFailures();
        try {
          HipGraphCapture graph(&capture);
          if (emit_fails) throw std::logic_error("emit");
          const auto handle = graph.Finish();
          assert(!end_fails && handle == &capture);
        } catch (const std::logic_error&) {
          assert(emit_fails);
        } catch (const FatalError& e) {
          assert(!emit_fails && end_fails && e.Kind() == FatalKind::kDevice);
        }
        assert(capture.begin == 1 && capture.end == 1 && capture.destroy == 1);
        assert(RecordedDeviceFailures() == before + (emit_fails && end_fails) + destroy_fails);
      }
    }
  }
  capture = {.fail_begin = true};
  try {
    HipGraphCapture graph(&capture);
    assert(false);
  } catch (const FatalError& e) {
    assert(e.Kind() == FatalKind::kDevice && !capture.end && !capture.destroy);
  }
  capture = {.fail_end = true, .have_graph = false};
  const auto before = RecordedDeviceFailures();
  { HipGraphCapture graph(&capture); }
  assert(capture.end == 1 && !capture.destroy && RecordedDeviceFailures() == before + 1);
}

void TestDiskWorkerCleanupTransfer() {
  ResetMocks();
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  for (bool stop_first : {false, true}) {
    crucible::SnapshotChunkPool pool;
    pool.SetPinnedLimit(0);
    const auto before = crucible::RecordedDeviceFailures();
    const auto chunk = pool.Take();
    g_fail_host_free_after = 0;
    // BatchPrefixCache stops the reserve before joining the disk writer.
    if (stop_first) pool.StopReserve();
    std::thread writer([&] {
      pool.Give(chunk);
      assert(crucible::CurrentFatalMode() == crucible::FatalMode::kExit);
    });
    writer.join();
    if (!stop_first) pool.StopReserve();
    assert(crucible::RecordedDeviceFailures() == before + 1);
    // A later engine on the same thread must not collect a stale failure.
    pool.SetPinnedLimit(0);
    pool.Reserve(0);
    assert(crucible::RecordedDeviceFailures() == before + 1);
    // A second engine can run without a reserve helper. Its failure must arrive inside an ABI call.
    const auto next = pool.Take();
    std::thread([&] { pool.Give(next); }).join();
    const auto start = crucible::RecordedDeviceFailures();
    pool.StopReserve();
    assert(crucible::RecordedDeviceFailures() == start + 1);
    assert(LiveHostAllocs() == 0);
  }
  ResetMocks();
}

// A thread_local with a destructor calls __cxa_thread_atexit, and glibc then keeps a plugin mapped after dlclose until that
// thread ends (test_fatal_plugin_unload.py closes a real library). This definition replaces the one of libstdc++.
std::atomic<int> g_thread_exit_hooks{0};
extern "C" int __cxa_thread_atexit_impl(void (*)(void*), void*, void*) noexcept;
extern "C" int __cxa_thread_atexit(void (*destroy)(void*), void* object, void* library) noexcept {
  ++g_thread_exit_hooks;
  return __cxa_thread_atexit_impl(destroy, object, library);
}

void TestOwnerCounters() {
  using namespace crucible;
  const int hooks = g_thread_exit_hooks;
  std::atomic_ulong *first = nullptr, *second = nullptr;
  std::thread([&] {
    assert(RecordedDeviceFailures() == 0);
    first = BackgroundDeviceFailures();
    assert(BackgroundDeviceFailures() == first);
    std::thread([&] {
      second = BackgroundDeviceFailures();
      first->fetch_add(1);
      assert(second != first && RecordedDeviceFailures() == 0);  // each owner reads its own count
    }).join();
    assert(RecordedDeviceFailures() == 1);
  }).join();
  // Both owners ended. A late worker can still write, and a new owner starts at zero.
  first->fetch_add(1);
  second->fetch_add(1);
  assert(*first == 2 && *second == 1);
  bool again = false;
  for (size_t owner = 0; owner < fatal_detail::background_counts.size(); ++owner) {
    std::thread([&] {
      auto* const count = BackgroundDeviceFailures();
      again |= count == first;  // the counts are used in turn
      assert(RecordedDeviceFailures() == 0);
      count->fetch_add(1);
      assert(RecordedDeviceFailures() == 1);
    }).join();
  }
  assert(again && g_thread_exit_hooks == hooks);
}

void TestReserveCleanupTransfer() {
  ResetMocks();
  // A CLI owner must exit on collection, not on the worker that failed to free a chunk.
  const pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    crucible::SnapshotChunkPool cli;
    cli.SetPinnedLimit(crucible::SnapshotChunkPool::kChunkBytes);
    g_fail_host_free_after = 0;
    cli.Reserve(crucible::SnapshotChunkPool::kChunkBytes, [&] {
      cli.SetPinnedLimit(0);
      return true;
    });
    while (cli.Filling()) std::this_thread::yield();
    cli.StopReserve();
    std::_Exit(0);
  }
  int status = 0;
  const auto waited = waitpid(child, &status, 0);
  assert(waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);

  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  crucible::SnapshotChunkPool pool;
  constexpr size_t chunk = crucible::SnapshotChunkPool::kChunkBytes;
  // Vary the point of failure and whether the owner collects the count before or during shutdown.
  for (int fail_after : {0, 1, 2}) {
    for (bool refresh : {false, true}) {
      const auto before = crucible::RecordedDeviceFailures();
      pool.SetPinnedLimit(2 * chunk);
      pool.Give(pool.Take());
      g_fail_host_free_after = fail_after;
      pool.Reserve(2 * chunk, [&] {
        // A lower limit during a pin forces both FreeExcess and the discard path on the helper.
        pool.SetPinnedLimit(0);
        return true;
      });
      while (pool.Filling()) std::this_thread::yield();
      assert(LiveHostAllocs() == 0);
      const auto expected = before + 2 - fail_after;
      if (refresh) {
        pool.Reserve(0);
        assert(crucible::RecordedDeviceFailures() == expected);
      }
      pool.StopReserve();
      assert(crucible::RecordedDeviceFailures() == expected);
      pool.StopReserve();
      assert(crucible::RecordedDeviceFailures() == expected);
      assert(crucible::CurrentFatalMode() == crucible::FatalMode::kThrow);
    }
  }
  assert(g_double_destroys == 0);
  ResetMocks();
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
  TestCliDeviceCheck();
  TestDeviceCheckAndSync();
  TestGraphCleanup();
  TestOwnerCounters();
  TestReserveCleanupTransfer();
  TestDiskWorkerCleanupTransfer();
  TestNemochonkBufferHostResetAndDestruction();
  std::puts("PASS: raii_cleanup_test");
  return 0;
}
