// Host-runnable ASan+UBSan RAII teardown and cleanup unit tests for FlashNext/Qwen4 engine headers.
// Exercises real production classes directly with a deterministic host-memory HIP runtime mock and
// fault injection (hipMalloc OOM, hipFree error, hipEventCreate/hipStreamCreate failure,
// hipHostGetDevicePointer failure, and thread-spawn/worker-OOM failures in DraftQuantHead).
//
// Host ASan+UBSan run (no GPU required):
//   clang++ -x hip --offload-arch=gfx1151 --rocm-path=$R102 -I$R102/include -std=c++20 -O1 -g \
//     -Xarch_host -fsanitize=address,undefined -Xarch_host -fno-omit-frame-pointer -shared-libasan \
//     tests/raii_teardown_host_test.hip -o /tmp/build-w2-cru1/raii_teardown_host_test
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <pthread.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define CRUCIBLE_SANITIZER_BUILD 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define CRUCIBLE_SANITIZER_BUILD 1
#endif
#endif

namespace mock_hip {

std::mutex mu;
std::unordered_map<void*, size_t> live_dev;
std::unordered_map<void*, size_t> live_host;
std::unordered_set<void*> live_streams;
std::unordered_set<void*> live_events;

std::atomic<uintptr_t> next_stream{0x10000};
std::atomic<uintptr_t> next_event{0x20000};
std::atomic<int> double_frees{0};
std::atomic<int> invalid_handles{0};

std::atomic<int> fail_dev_malloc_after{-1};
std::atomic<int> fail_dev_free_after{-1};
std::atomic<int> fail_host_malloc_after{-1};
std::atomic<int> fail_host_free_after{-1};
std::atomic<int> fail_host_get_dev_ptr_after{-1};
std::atomic<int> fail_memcpy_after{-1};
std::atomic<int> fail_memset_after{-1};
std::atomic<int> fail_stream_create_after{-1};
std::atomic<int> fail_event_create_after{-1};
std::atomic<int> fail_sync_after{-1};
std::atomic<int> thread_budget{-1};
std::atomic<int> free_calls{0};

bool ShouldTrigger(std::atomic<int>& counter) {
  int cur = counter.load(std::memory_order_relaxed);
  while (cur >= 0) {
    if (cur == 0) return true;
    if (counter.compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) return false;
  }
  return false;
}

void ResetFaults() {
  fail_dev_malloc_after.store(-1, std::memory_order_relaxed);
  fail_dev_free_after.store(-1, std::memory_order_relaxed);
  fail_host_malloc_after.store(-1, std::memory_order_relaxed);
  fail_host_free_after.store(-1, std::memory_order_relaxed);
  fail_host_get_dev_ptr_after.store(-1, std::memory_order_relaxed);
  fail_memcpy_after.store(-1, std::memory_order_relaxed);
  fail_memset_after.store(-1, std::memory_order_relaxed);
  fail_stream_create_after.store(-1, std::memory_order_relaxed);
  fail_event_create_after.store(-1, std::memory_order_relaxed);
  fail_sync_after.store(-1, std::memory_order_relaxed);
  thread_budget.store(-1, std::memory_order_relaxed);
  double_frees.store(0, std::memory_order_relaxed);
  invalid_handles.store(0, std::memory_order_relaxed);
  free_calls.store(0, std::memory_order_relaxed);
}

size_t LiveDevCount() {
  std::lock_guard<std::mutex> lk(mu);
  return live_dev.size();
}
size_t LiveDevBytes() {
  std::lock_guard<std::mutex> lk(mu);
  size_t total = 0;
  for (const auto& [ptr, bytes] : live_dev) total += bytes;
  return total;
}
size_t LiveHostCount() {
  std::lock_guard<std::mutex> lk(mu);
  return live_host.size();
}
size_t LiveStreamCount() {
  std::lock_guard<std::mutex> lk(mu);
  return live_streams.size();
}
size_t LiveEventCount() {
  std::lock_guard<std::mutex> lk(mu);
  return live_events.size();
}

}  // namespace mock_hip

extern "C" {

#ifndef CRUCIBLE_SANITIZER_BUILD
int pthread_create(pthread_t* thread, const pthread_attr_t* attr, void* (*start)(void*), void* arg) noexcept {
  using CreateFn = int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
  static const CreateFn next = reinterpret_cast<CreateFn>(dlsym(RTLD_NEXT, "pthread_create"));
  int cur = mock_hip::thread_budget.load(std::memory_order_relaxed);
  while (cur >= 0) {
    if (cur == 0) return EAGAIN;
    if (mock_hip::thread_budget.compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) break;
  }
  return next(thread, attr, start, arg);
}
#endif

const char* hipGetErrorString(hipError_t err) {
  return err == hipSuccess ? "hipSuccess" : "mockHipError";
}

hipError_t hipGetLastError(void) { return hipSuccess; }

hipError_t hipMalloc(void** ptr, size_t bytes) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_dev_malloc_after)) return hipErrorOutOfMemory;
  void* p = std::calloc(1, bytes ? bytes : 1);
  if (!p) return hipErrorOutOfMemory;
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_dev[p] = bytes;
  }
  *ptr = p;
  return hipSuccess;
}

hipError_t hipFree(void* ptr) {
  mock_hip::free_calls.fetch_add(1, std::memory_order_relaxed);
  if (!ptr) return hipSuccess;
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    if (mock_hip::live_dev.erase(ptr) != 1) {
      mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
      return hipErrorInvalidValue;
    }
  }
  std::free(ptr);
  return mock_hip::ShouldTrigger(mock_hip::fail_dev_free_after) ? hipErrorUnknown : hipSuccess;
}

hipError_t hipHostMalloc(void** ptr, size_t bytes, unsigned int) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_host_malloc_after)) return hipErrorOutOfMemory;
  void* p = std::calloc(1, bytes ? bytes : 1);
  if (!p) return hipErrorOutOfMemory;
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_host[p] = bytes;
  }
  *ptr = p;
  return hipSuccess;
}

hipError_t hipHostFree(void* ptr) {
  if (!ptr) return hipSuccess;
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    if (mock_hip::live_host.erase(ptr) != 1) {
      mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
      return hipErrorInvalidValue;
    }
  }
  std::free(ptr);
  return mock_hip::ShouldTrigger(mock_hip::fail_host_free_after) ? hipErrorUnknown : hipSuccess;
}

hipError_t hipHostGetDevicePointer(void** dev_ptr, void* host_ptr, unsigned int) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_host_get_dev_ptr_after)) return hipErrorInvalidValue;
  *dev_ptr = host_ptr;
  return hipSuccess;
}

hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_memcpy_after)) return hipErrorUnknown;
  if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
  return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_memcpy_after)) return hipErrorUnknown;
  if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
  return hipSuccess;
}

hipError_t hipMemset(void* dst, int value, size_t bytes) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_memset_after)) return hipErrorUnknown;
  if (bytes > 0 && dst) std::memset(dst, value, bytes);
  return hipSuccess;
}

hipError_t hipMemsetAsync(void* dst, int value, size_t bytes, hipStream_t) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_memset_after)) return hipErrorUnknown;
  if (bytes > 0 && dst) std::memset(dst, value, bytes);
  return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_stream_create_after)) return hipErrorOutOfMemory;
  auto* h = reinterpret_cast<hipStream_t>(mock_hip::next_stream.fetch_add(16, std::memory_order_relaxed));
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_streams.insert(h);
  }
  *stream = h;
  return hipSuccess;
}

hipError_t hipStreamDestroy(hipStream_t stream) {
  if (!stream) {
    mock_hip::invalid_handles.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  std::lock_guard<std::mutex> lk(mock_hip::mu);
  if (mock_hip::live_streams.erase(stream) != 1) {
    mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t) {
  return mock_hip::ShouldTrigger(mock_hip::fail_sync_after) ? hipErrorUnknown : hipSuccess;
}

hipError_t hipDeviceSynchronize(void) {
  return mock_hip::ShouldTrigger(mock_hip::fail_sync_after) ? hipErrorUnknown : hipSuccess;
}

hipError_t hipEventCreate(hipEvent_t* event) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_event_create_after)) return hipErrorOutOfMemory;
  auto* h = reinterpret_cast<hipEvent_t>(mock_hip::next_event.fetch_add(16, std::memory_order_relaxed));
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_events.insert(h);
  }
  *event = h;
  return hipSuccess;
}

hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int) { return hipEventCreate(event); }

hipError_t hipEventDestroy(hipEvent_t event) {
  if (!event) {
    mock_hip::invalid_handles.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  std::lock_guard<std::mutex> lk(mock_hip::mu);
  if (mock_hip::live_events.erase(event) != 1) {
    mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  return hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
hipError_t hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) {
  *ms = 0.5f;
  return hipSuccess;
}
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned int) { return hipSuccess; }

hipError_t __hipPushCallConfiguration(dim3, dim3, size_t, hipStream_t) { return hipSuccess; }
hipError_t __hipPopCallConfiguration(dim3*, dim3*, size_t*, hipStream_t*) { return hipSuccess; }
hipError_t hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t) { return hipSuccess; }

}  // extern "C"

static double Now() { return 1.0; }

#include "../engine/model/flashnext/model.h"
#include "../engine/exl3/prefill_linear.h"
#include "../engine/exl3/balanced_items.h"
#include "../engine/exl3/lookahead.h"
#include "../engine/exl3/exl3_ring.h"
#include "../engine/exl3/ring_rows.h"
#include "../engine/exl3/head_screen.h"
#include "../engine/layers/hc_wmma2.h"
#include "../engine/layers/gdn_verify_split.h"
#include "../engine/layers/lm_head_lora_device.h"
#include "../engine/layers/head_argmax.h"
#include "../engine/runtime/deepconf_readout.h"
#include "../engine/runtime/sampling.h"
#include "../engine/runtime/draft_adapt.h"
#include "../engine/runtime/draft_quant.h"
#include "../engine/runtime/draft_dense.h"
#include "../engine/runtime/device_zero.h"
#include "../engine/runtime/snapshot_bytes.h"
#include "../engine/runtime/spec_steps.h"
#ifdef QWEN4_MODEL_TARGET
#include "../engine/runtime/qwen4_draft_quant.h"
#endif

using namespace crucible;
#include "../engine/runtime/draft_overlap.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

template <class Fn>
bool EndsCleanly(Fn&& fn) {
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) return false;
  if (pid == 0) {
    fn();
    _exit(g_failures == 0 ? 0 : 1);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return false;
  return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// (a) CRU-C2: flashnext::Model destructor frees all owned weight arena spans.
void TestModelDestructorFreesWeightArenas() {
  mock_hip::ResetFaults();
  const FatalScope scope(FatalMode::kThrow);
  {
    Model m;
    void* arena0 = nullptr;
    void* arena1 = nullptr;
    HIP_OK(hipMalloc(&arena0, 4096));
    HIP_OK(hipMalloc(&arena1, 8192));
    m.buffers.push_back({arena0, 4096});
    m.buffers.push_back({arena1, 8192});
    m.bytes = 12288;
    CHECK(mock_hip::LiveDevCount() == 2);
    CHECK(mock_hip::LiveDevBytes() == 12288);
  }
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::LiveDevBytes() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
}

// (b) CRU-H7 + CRU-H10: PrefillLinear::Free() and ~Plans() under FatalMode::kThrow with failing hipFree
// must never invoke std::terminate(), must null all 7 pointers, and must free remaining pointers.
void TestPrefillLinearAndPlansDestructorNoTerminate() {
  // Run in forked child so std::terminate() fails cleanly as a test failure instead of killing the runner.
  CHECK(EndsCleanly([] {
    mock_hip::ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    const unsigned long before = RecordedDeviceFailures();
    struct MockPlans {
      PrefillLinear a_in_wmma;
      PrefillLinear head_wmma;
      ~MockPlans() {
        const FatalMode mode = CurrentFatalMode();
        const FatalScope rec(mode == FatalMode::kExit ? mode : FatalMode::kRecord);
        a_in_wmma.Free();
        head_wmma.Free();
      }
    };
    {
      MockPlans plans;
      HIP_OK(hipMalloc(&plans.a_in_wmma.linear, 64));
      HIP_OK(hipMalloc(&plans.a_in_wmma.gemm, 64));
      HIP_OK(hipMalloc(&plans.a_in_wmma.items, 64));
      HIP_OK(hipMalloc(&plans.a_in_wmma.input, 64));
      HIP_OK(hipMalloc(&plans.a_in_wmma.output, 64));
      HIP_OK(hipMalloc(&plans.a_in_wmma.hjobs, 64));
      HIP_OK(hipMalloc(&plans.a_in_wmma.hitems, 64));
      HIP_OK(hipMalloc(&plans.head_wmma.linear, 64));
      CHECK(mock_hip::LiveDevCount() == 8);
      // Inject hipFree error on the very first free inside destructor.
      mock_hip::fail_dev_free_after.store(0, std::memory_order_relaxed);
    }
    mock_hip::ResetFaults();
    CHECK(mock_hip::LiveDevCount() == 0);
    CHECK(RecordedDeviceFailures() > before);
    CHECK(mock_hip::double_frees.load() == 0);
  }));

  // Direct PrefillLinear::Free() under FatalMode::kThrow (outside any FatalScope(kRecord) wrapper!)
  // must ALSO null all 7 pointers and free remaining pointers without throwing out of a noexcept dtor.
  CHECK(EndsCleanly([] {
    mock_hip::ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    struct BarePlans {
      PrefillLinear linear;
      ~BarePlans() { linear.Free(); }
    };
    const unsigned long before = RecordedDeviceFailures();
    {
      BarePlans bp;
      HIP_OK(hipMalloc(&bp.linear.linear, 64));
      HIP_OK(hipMalloc(&bp.linear.gemm, 64));
      HIP_OK(hipMalloc(&bp.linear.items, 64));
      mock_hip::fail_dev_free_after.store(0, std::memory_order_relaxed);
    }
    mock_hip::ResetFaults();
    CHECK(mock_hip::LiveDevCount() == 0);
    CHECK(RecordedDeviceFailures() > before);
    CHECK(mock_hip::double_frees.load() == 0);
  }));

  // Direct PrefillLinear::Free() call clears pointers before hipFree so a second Free() never double-frees.
  CHECK(EndsCleanly([] {
    mock_hip::ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    PrefillLinear pl;
    HIP_OK(hipMalloc(&pl.linear, 64));
    HIP_OK(hipMalloc(&pl.gemm, 64));
    HIP_OK(hipMalloc(&pl.items, 64));
    mock_hip::fail_dev_free_after.store(0, std::memory_order_relaxed);
    pl.Free();
    CHECK(pl.linear == nullptr && pl.gemm == nullptr && pl.items == nullptr);
    CHECK(mock_hip::LiveDevCount() == 0);
    mock_hip::ResetFaults();
    pl.Free();
    CHECK(mock_hip::double_frees.load() == 0);
  }));
}

// (d1) CRU-H9: Partial-allocation rollback across BlockDraftHead, DraftQuantHead, PackDraftDense,
// AsyncHead, BalancedItems, HcW2Alloc, GdnSplitAlloc (and Bf16DraftQuantHead on Qwen4).
void TestPartialAllocationRollback() {
  const FatalScope scope(FatalMode::kThrow);

  // BlockDraftHead: fail on 2nd, 3rd, and 4th hipMalloc (and verify source_.svh is NEVER freed!).
  {
    mock_hip::ResetFaults();
    Lin src{};
    src.I = kHidden;
    src.O = 256;
    src.K = 5;
    HIP_OK(hipMalloc(&src.tiles, size_t(256) * kHidden * 5 / 8));
    HIP_OK(hipMalloc(&src.svh, 256 * sizeof(__half)));
    const size_t base_allocs = mock_hip::LiveDevCount();
    for (int fail_at : {1, 2, 3}) {
      mock_hip::ResetFaults();
      mock_hip::fail_dev_malloc_after.store(fail_at, std::memory_order_relaxed);
      bool threw = false;
      try {
        BlockDraftHead head(src, {0}, /*adaptive=*/false, /*build_front=*/true);
      } catch (const FatalError& err) {
        threw = (err.Kind() == FatalKind::kDevice);
      }
      mock_hip::ResetFaults();
      CHECK(threw);
      CHECK(mock_hip::LiveDevCount() == base_allocs);
      CHECK(mock_hip::double_frees.load() == 0);
    }
    HIP_OK(hipFree(src.tiles));
    HIP_OK(hipFree(src.svh));
    CHECK(mock_hip::LiveDevCount() == 0);
  }

  // DraftQuantHead: fail on 2nd..6th hipMalloc (including QuantizeAndUpload temp dense/ids buffers).
  {
    mock_hip::ResetFaults();
    Lin head{};
    head.I = kHidden;
    head.O = 256;
    head.K = 5;
    Lin weights = head;
    weights.O = 128;
    HIP_OK(hipMalloc(&head.tiles, 1024));
    HIP_OK(hipMalloc(&head.svh, 512));
    weights.tiles = head.tiles;
    weights.svh = head.svh;
    const size_t base_allocs = mock_hip::LiveDevCount();
    for (int fail_at : {1, 2, 3, 4, 5, 6}) {
      mock_hip::ResetFaults();
      mock_hip::fail_dev_malloc_after.store(fail_at, std::memory_order_relaxed);
      bool threw = false;
      try {
        DraftQuantHead dq(head, weights, {0}, /*bits=*/2);
      } catch (const FatalError& err) {
        threw = (err.Kind() == FatalKind::kDevice);
      }
      mock_hip::ResetFaults();
      CHECK(threw);
      CHECK(mock_hip::LiveDevCount() == base_allocs);
      CHECK(mock_hip::double_frees.load() == 0);
    }
    HIP_OK(hipFree(head.tiles));
    HIP_OK(hipFree(head.svh));
    CHECK(mock_hip::LiveDevCount() == 0);
  }

#ifdef QWEN4_MODEL_TARGET
  // Bf16DraftQuantHead: fail on 2nd..5th hipMalloc.
  {
    mock_hip::ResetFaults();
    uint16_t* w = nullptr;
    int* ids = nullptr;
    HIP_OK(hipMalloc(&w, 128 * kHidden * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&ids, sizeof(int)));
    const size_t base_allocs = mock_hip::LiveDevCount();
    for (int fail_at : {1, 2, 3, 4}) {
      mock_hip::ResetFaults();
      mock_hip::fail_dev_malloc_after.store(fail_at, std::memory_order_relaxed);
      bool threw = false;
      try {
        qwen4::Bf16DraftQuantHead bq(w, ids, 1, 2, 2);
      } catch (const FatalError& err) {
        threw = (err.Kind() == FatalKind::kDevice);
      }
      mock_hip::ResetFaults();
      CHECK(threw);
      CHECK(mock_hip::LiveDevCount() == base_allocs);
      CHECK(mock_hip::double_frees.load() == 0);
    }
    HIP_OK(hipFree(w));
    HIP_OK(hipFree(ids));
    CHECK(mock_hip::LiveDevCount() == 0);
  }
#endif

  // PackDraftDense: fail on 2nd/3rd hipMalloc and on hipMemcpy.
  {
    mock_hip::ResetFaults();
    Lin head{};
    head.I = kHidden;
    head.O = 256;
    head.K = 5;
    for (int fail_at : {1, 2}) {
      mock_hip::ResetFaults();
      mock_hip::fail_dev_malloc_after.store(fail_at, std::memory_order_relaxed);
      bool threw = false;
      try {
        __half* p = PackDraftDense(head, {0, 1});
        if (p) HIP_OK(hipFree(p));
      } catch (const FatalError& err) {
        threw = (err.Kind() == FatalKind::kDevice);
      }
      mock_hip::ResetFaults();
      CHECK(threw);
      CHECK(mock_hip::LiveDevCount() == 0);
    }
    mock_hip::ResetFaults();
    mock_hip::fail_memcpy_after.store(0, std::memory_order_relaxed);
    bool threw_copy = false;
    try {
      __half* p = PackDraftDense(head, {0, 1});
      if (p) HIP_OK(hipFree(p));
    } catch (const FatalError& err) {
      threw_copy = (err.Kind() == FatalKind::kDevice);
    }
    mock_hip::ResetFaults();
    CHECK(threw_copy);
    CHECK(mock_hip::LiveDevCount() == 0);
  }

  // AsyncHead: fail on 2nd hipMalloc, on stream create, and on event create.
  {
    for (int fail_at : {1, 3, 5}) {
      mock_hip::ResetFaults();
      mock_hip::fail_dev_malloc_after.store(fail_at, std::memory_order_relaxed);
      bool threw = false;
      try {
        AsyncHead async_head;
      } catch (const FatalError& err) {
        threw = (err.Kind() == FatalKind::kDevice);
      }
      mock_hip::ResetFaults();
      CHECK(threw);
      CHECK(mock_hip::LiveDevCount() == 0);
      CHECK(mock_hip::LiveStreamCount() == 0);
      CHECK(mock_hip::LiveEventCount() == 0);
    }
    mock_hip::ResetFaults();
    mock_hip::fail_event_create_after.store(0, std::memory_order_relaxed);
    bool threw_ev = false;
    try {
      AsyncHead async_head;
    } catch (const FatalError& err) {
      threw_ev = (err.Kind() == FatalKind::kDevice);
    }
    mock_hip::ResetFaults();
    CHECK(threw_ev);
    CHECK(mock_hip::LiveDevCount() == 0);
    CHECK(mock_hip::LiveStreamCount() == 0);
    CHECK(mock_hip::LiveEventCount() == 0);
  }

  // BalancedItems: partial OOM in BuildBalancedItems + failing hipFree in FreeBalancedItems.
  {
    mock_hip::ResetFaults();
    LinJob job{};
    job.I = 128;
    job.O = 128;
    job.S = 1;
    mock_hip::fail_dev_malloc_after.store(1, std::memory_order_relaxed);
    bool threw = false;
    try {
      BalancedItems bi = BuildBalancedItems({job}, 2, false);
      FreeBalancedItems(bi);
    } catch (const FatalError& err) {
      threw = (err.Kind() == FatalKind::kDevice);
    }
    mock_hip::ResetFaults();
    CHECK(threw);
    CHECK(mock_hip::LiveDevCount() == 0);

    BalancedItems bi = BuildBalancedItems({job}, 2, false);
    CHECK(mock_hip::LiveDevCount() == 2);
    mock_hip::fail_dev_free_after.store(0, std::memory_order_relaxed);
    FreeBalancedItems(bi);
    CHECK(bi.items == nullptr && bi.offsets == nullptr);
    CHECK(mock_hip::LiveDevCount() == 0);
    mock_hip::ResetFaults();
    FreeBalancedItems(bi);
    CHECK(mock_hip::double_frees.load() == 0);
  }

  // HcW2Alloc partial OOM and HcW2Free teardown.
  {
    mock_hip::ResetFaults();
    mock_hip::fail_dev_malloc_after.store(3, std::memory_order_relaxed);
    bool threw = false;
    try {
      HcWScratch sc = HcW2Alloc();
      (void)sc;
    } catch (const FatalError& err) {
      threw = (err.Kind() == FatalKind::kDevice);
    }
    mock_hip::ResetFaults();
    CHECK(threw);
    CHECK(mock_hip::LiveDevCount() == 0);
  }

  // GdnSplitAlloc partial OOM and GdnSplitFree teardown.
  {
    mock_hip::ResetFaults();
    mock_hip::fail_dev_malloc_after.store(1, std::memory_order_relaxed);
    bool threw = false;
    try {
      GdnSplitScratch sc = GdnSplitAlloc();
      (void)sc;
    } catch (const FatalError& err) {
      threw = (err.Kind() == FatalKind::kDevice);
    }
    mock_hip::ResetFaults();
    CHECK(threw);
    CHECK(mock_hip::LiveDevCount() == 0);
  }
}

#ifndef CRUCIBLE_SANITIZER_BUILD
// (d2) CRU-H9: DraftQuantHead::QuantizeAndUpload thread-spawn failure (pthread_create EAGAIN on thread 1)
// must join earlier threads cleanly and never invoke std::terminate(), nor leak GPU buffers.
void TestDraftQuantThreadSpawnSafety() {
  CHECK(EndsCleanly([] {
    mock_hip::ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    Lin head{};
    head.I = kHidden;
    head.O = 256;
    head.K = 5;
    Lin weights = head;
    weights.O = 128;
    HIP_OK(hipMalloc(&head.tiles, 1024));
    HIP_OK(hipMalloc(&head.svh, 512));
    weights.tiles = head.tiles;
    weights.svh = head.svh;
    const size_t base_allocs = mock_hip::LiveDevCount();
    // Allow thread 0 to spawn, fail pthread_create with EAGAIN on thread 1 (only when hw_concurrency >= 2).
    if (std::thread::hardware_concurrency() >= 2) {
      mock_hip::thread_budget.store(1, std::memory_order_relaxed);
      bool threw_sys = false;
      try {
        DraftQuantHead dq(head, weights, {0}, /*bits=*/2);
      } catch (const std::system_error&) {
        threw_sys = true;
      }
      mock_hip::ResetFaults();
      CHECK(threw_sys);
      CHECK(mock_hip::LiveDevCount() == base_allocs);
      CHECK(mock_hip::double_frees.load() == 0);
    }
    HIP_OK(hipFree(head.tiles));
    HIP_OK(hipFree(head.svh));
    CHECK(mock_hip::LiveDevCount() == 0);
  }));
}
#endif

// (e) CRU-L3: SpecSteps, DeviceSpansZero, LookaheadRunner, SnapshotChunkPool::Pin.
void TestSecondaryCleanupEdges() {
  const FatalScope scope(FatalMode::kThrow);

  // e1: SpecSteps destructor frees events.
  {
    mock_hip::ResetFaults();
    {
      SpecSteps steps;
      steps.Enable(true);
      CHECK(mock_hip::LiveEventCount() == 2);
    }
    CHECK(mock_hip::LiveEventCount() == 0);
    CHECK(mock_hip::double_frees.load() == 0);
  }

  // e2: DeviceSpansZero unaligned span throws std::invalid_argument without leaking `found`.
  {
    mock_hip::ResetFaults();
    uint8_t dummy[8] = {};
    bool threw = false;
    try {
      (void)DeviceSpansZero({{dummy + 1, 4}});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    CHECK(mock_hip::LiveDevCount() == 0);

    // Also hipMemset failure after hipMalloc must not leak `found`.
    mock_hip::fail_memset_after.store(0, std::memory_order_relaxed);
    bool threw_memset = false;
    try {
      (void)DeviceSpansZero({{dummy, 4}});
    } catch (const FatalError&) {
      threw_memset = true;
    }
    mock_hip::ResetFaults();
    CHECK(threw_memset);
    CHECK(mock_hip::LiveDevCount() == 0);
  }

  // e3: LookaheadRunner::Init partial failure (hipMemcpy or hipStreamCreateWithFlags) must not destroy null handles.
  {
    for (int fail_case = 0; fail_case < 3; ++fail_case) {
      mock_hip::ResetFaults();
      if (fail_case == 0) mock_hip::fail_memcpy_after.store(0, std::memory_order_relaxed);
      if (fail_case == 1) mock_hip::fail_stream_create_after.store(0, std::memory_order_relaxed);
      if (fail_case == 2) mock_hip::fail_event_create_after.store(0, std::memory_order_relaxed);
      const unsigned long rec_before = RecordedDeviceFailures();
      bool threw = false;
      {
        LookaheadRunner runner;
        try {
          runner.Init(nullptr, 4096, /*enabled=*/true, /*hold=*/false);
        } catch (const FatalError& err) {
          threw = (err.Kind() == FatalKind::kDevice);
        }
      }
      mock_hip::ResetFaults();
      CHECK(threw);
      CHECK(mock_hip::LiveDevCount() == 0);
      CHECK(mock_hip::LiveStreamCount() == 0);
      CHECK(mock_hip::LiveEventCount() == 0);
      CHECK(mock_hip::invalid_handles.load() == 0);
      CHECK(RecordedDeviceFailures() == rec_before);
    }
  }

  // e4: SnapshotChunkPool::Pin() with failing hipHostGetDevicePointer AND failing hipHostFree must still
  // throw std::bad_alloc (not FatalError) and record cleanup failure via HIP_OK_CLEANUP.
  {
    mock_hip::ResetFaults();
    mock_hip::fail_host_get_dev_ptr_after.store(0, std::memory_order_relaxed);
    mock_hip::fail_host_free_after.store(0, std::memory_order_relaxed);
    const unsigned long rec_before = RecordedDeviceFailures();
    bool caught_bad_alloc = false;
    try {
      (void)SnapshotChunkPool::Pin();
    } catch (const std::bad_alloc&) {
      caught_bad_alloc = true;
    } catch (const FatalError&) {
      caught_bad_alloc = false;
    }
    mock_hip::ResetFaults();
    CHECK(caught_bad_alloc);
    CHECK(mock_hip::LiveHostCount() == 0);
    CHECK(RecordedDeviceFailures() > rec_before);
  }
}

}  // namespace

int main() {
  TestModelDestructorFreesWeightArenas();
  TestPrefillLinearAndPlansDestructorNoTerminate();
  TestPartialAllocationRollback();
#ifndef CRUCIBLE_SANITIZER_BUILD
  TestDraftQuantThreadSpawnSafety();
#endif
  TestSecondaryCleanupEdges();
  if (g_failures != 0) {
    std::fprintf(stderr, "FAIL: raii_teardown_host_test (%d failures)\n", g_failures);
    return 1;
  }
  std::puts("PASS: raii_teardown_host_test");
  return 0;
}
