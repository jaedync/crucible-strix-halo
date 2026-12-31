// Host-runnable ASan+UBSan RAII teardown and cleanup unit tests for FlashNext/Qwen4 engine headers.
// Exercises real production classes directly with a deterministic host-memory HIP runtime mock and
// fault injection (hipMalloc OOM, hipFree error, hipEventCreate/hipStreamCreate failure,
// hipHostGetDevicePointer failure, and thread-spawn failures in DraftQuantHead).
//
// Host ASan+UBSan run (no GPU required):
//   clang++ -x hip --offload-arch=gfx1151 --rocm-path=$R102 -I$R102/include -std=c++20 -O1 -g \
//     -Xarch_host -fsanitize=address,undefined -Xarch_host -fno-omit-frame-pointer -shared-libasan \
//     tests/raii_teardown_host_test.hip -o /tmp/build-w2-cru1/raii_teardown_host_test
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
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
std::unordered_set<void*> virtual_dev_ptrs;
std::unordered_map<void*, size_t> live_host;
std::unordered_set<void*> live_streams;
std::unordered_set<void*> live_events;
std::unordered_set<void*> live_graph_execs;
std::vector<std::string> call_log;
bool virtual_dev_mode = false;
bool record_calls = false;
uintptr_t next_virtual_dev = 0x100000000000ULL;

std::atomic<uintptr_t> next_stream{0x10000};
std::atomic<uintptr_t> next_event{0x20000};
std::atomic<uintptr_t> next_graph_exec{0x30000};
std::atomic<int> double_frees{0};
std::atomic<int> invalid_handles{0};

void LogCall(const char* name) {
  std::lock_guard<std::mutex> lk(mu);
  if (record_calls) call_log.emplace_back(name);
}

void ClearCallLog(bool enable = true) {
  std::lock_guard<std::mutex> lk(mu);
  call_log.clear();
  record_calls = enable;
}

std::vector<std::string> SnapshotCallLog() {
  std::lock_guard<std::mutex> lk(mu);
  return call_log;
}

bool IsVirtualDevAddr(const void* ptr, size_t bytes, bool* in_live_span) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  std::lock_guard<std::mutex> lk(mu);
  if (virtual_dev_ptrs.empty()) {
    *in_live_span = false;
    return false;
  }
  for (void* base_ptr : virtual_dev_ptrs) {
    auto it = live_dev.find(base_ptr);
    if (it == live_dev.end()) continue;
    const uintptr_t base = reinterpret_cast<uintptr_t>(base_ptr);
    const size_t cap = it->second;
    if (addr >= base && addr - base <= cap && bytes <= cap - (addr - base)) {
      *in_live_span = true;
      return true;
    }
  }
  *in_live_span = false;
  return addr >= 0x100000000000ULL;
}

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
bool IsLiveDev(const void* ptr) {
  std::lock_guard<std::mutex> lk(mu);
  for (const auto& [p, bytes] : live_dev) {
    (void)bytes;
    if (p == ptr) return true;
  }
  return false;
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
  void* p = nullptr;
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    if (mock_hip::virtual_dev_mode) {
      const size_t aligned = ((bytes ? bytes : 1) + 4095u) & ~size_t(4095u);
      p = reinterpret_cast<void*>(mock_hip::next_virtual_dev);
      mock_hip::next_virtual_dev += aligned + 4096u;
      mock_hip::live_dev[p] = bytes;
      mock_hip::virtual_dev_ptrs.insert(p);
      *ptr = p;
      return hipSuccess;
    }
  }
  const size_t alloc_bytes = bytes ? bytes : 1;
  if (posix_memalign(&p, 256, alloc_bytes) != 0 || !p) return hipErrorOutOfMemory;
  std::memset(p, 0, alloc_bytes);
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_dev[p] = bytes;
  }
  *ptr = p;
  return hipSuccess;
}

hipError_t hipFree(void* ptr) {
  mock_hip::free_calls.fetch_add(1, std::memory_order_relaxed);
  mock_hip::LogCall("hipFree");
  if (!ptr) return hipSuccess;
  bool is_virtual = false;
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    if (mock_hip::live_dev.erase(ptr) != 1) {
      mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
      return hipErrorInvalidValue;
    }
    is_virtual = (mock_hip::virtual_dev_ptrs.erase(ptr) == 1);
  }
  if (!is_virtual) std::free(ptr);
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
  mock_hip::LogCall("hipHostFree");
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
  bool live_dst = false, live_src = false;
  if (mock_hip::IsVirtualDevAddr(dst, bytes, &live_dst)) return live_dst ? hipSuccess : hipErrorInvalidDevicePointer;
  if (mock_hip::IsVirtualDevAddr(src, bytes, &live_src)) return live_src ? hipSuccess : hipErrorInvalidDevicePointer;
  if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
  return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_memcpy_after)) return hipErrorUnknown;
  bool live_dst = false, live_src = false;
  if (mock_hip::IsVirtualDevAddr(dst, bytes, &live_dst)) return live_dst ? hipSuccess : hipErrorInvalidDevicePointer;
  if (mock_hip::IsVirtualDevAddr(src, bytes, &live_src)) return live_src ? hipSuccess : hipErrorInvalidDevicePointer;
  if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
  return hipSuccess;
}

hipError_t hipMemset(void* dst, int value, size_t bytes) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_memset_after)) return hipErrorUnknown;
  bool live_dst = false;
  if (mock_hip::IsVirtualDevAddr(dst, bytes, &live_dst)) return live_dst ? hipSuccess : hipErrorInvalidDevicePointer;
  if (bytes > 0 && dst) std::memset(dst, value, bytes);
  return hipSuccess;
}

hipError_t hipMemsetAsync(void* dst, int value, size_t bytes, hipStream_t) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_memset_after)) return hipErrorUnknown;
  bool live_dst = false;
  if (mock_hip::IsVirtualDevAddr(dst, bytes, &live_dst)) return live_dst ? hipSuccess : hipErrorInvalidDevicePointer;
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
  mock_hip::LogCall("hipStreamDestroy");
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
  mock_hip::LogCall("hipStreamSynchronize");
  return mock_hip::ShouldTrigger(mock_hip::fail_sync_after) ? hipErrorUnknown : hipSuccess;
}

hipError_t hipDeviceSynchronize(void) {
  mock_hip::LogCall("hipDeviceSynchronize");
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
  mock_hip::LogCall("hipEventDestroy");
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

hipError_t hipGraphExecDestroy(hipGraphExec_t exec) {
  mock_hip::LogCall("hipGraphExecDestroy");
  if (!exec) {
    mock_hip::invalid_handles.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  std::lock_guard<std::mutex> lk(mock_hip::mu);
  if (mock_hip::live_graph_execs.erase(exec) != 1) {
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
#include "../engine/layers/peft_lora_device.h"
#include "../engine/layers/head_argmax.h"
#include "../engine/layers/moe_shared_first.h"
#include "../engine/runtime/deepconf_readout.h"
#include "../engine/runtime/sampling.h"
#include "../engine/runtime/draft_ops.h"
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
    g_failures = 0;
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
// (d2) CRU-H9: DraftQuantHead helper thread-spawn failure in the constructor (pthread_create EAGAIN on thread 1)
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
    // Allow thread 0 to spawn, fail pthread_create with EAGAIN on thread 1 (the head starts hw_concurrency - 1).
    if (std::thread::hardware_concurrency() >= 3) {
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

// (d3) DraftQuantHead keeps its helper threads only while it can grow: they end with the append that fills the head, and
// with Release().
void TestDraftQuantHelpersEnd() {
  const FatalScope scope(FatalMode::kThrow);
  mock_hip::ResetFaults();
  const auto threads = [] {
    return std::distance(std::filesystem::directory_iterator("/proc/self/task"), std::filesystem::directory_iterator{});
  };
  // A joined thread can stay in /proc for a moment.
  const auto settles_at = [&](ptrdiff_t count) {
    for (int i = 0; i < 1000 && threads() != count; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return threads() == count;
  };
  const ptrdiff_t helpers = std::clamp((int)std::thread::hardware_concurrency(), 1, 16) - 1;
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
  const ptrdiff_t before = threads();
  const int block = 1;
  {
    DraftQuantHead grows(head, weights, {0}, /*bits=*/2, /*cap_blocks=*/3);
    CHECK(settles_at(before + helpers));
    CHECK(grows.AppendBlocks(head, &block, 1) && settles_at(before + helpers));
    CHECK(grows.AppendBlocks(head, &block, 1) && settles_at(before));
    CHECK(!grows.AppendBlocks(head, &block, 1) && grows.Vocabulary() == 3 * 128);
  }
  {
    DraftQuantHead released(head, weights, {0}, /*bits=*/2, /*cap_blocks=*/3);
    CHECK(settles_at(before + helpers));
    released.Release();
    CHECK(settles_at(before));
  }
  HIP_OK(hipFree(head.tiles));
  HIP_OK(hipFree(head.svh));
  CHECK(mock_hip::LiveDevCount() == 0);
}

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

#ifndef QWEN4_MODEL_TARGET
// Sparse synthetic FlashNext EXL3 checkpoint (overlapping zero regions, tiny disk footprint).
struct SyntheticFlashNextPack {
  std::filesystem::path root;
  SyntheticFlashNextPack() {
    const char* tmp_env = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp_env && *tmp_env ? tmp_env : "/tmp") + "/crucible-r1-c1-pack-XXXXXX";
    assert(mkdtemp(tmpl.data()) != nullptr);
    root = tmpl;

    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    uint64_t max_end = 4096;
    std::vector<std::string> names;
    auto elem_bytes = [](const std::string& dt) -> uint64_t {
      if (dt == "F16" || dt == "BF16" || dt == "I16") return 2;
      if (dt == "F32" || dt == "I32") return 4;
      if (dt == "I64") return 8;
      std::abort();
    };
    auto add_at = [&](const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                      uint64_t begin) {
      uint64_t elems = 1;
      for (int64_t d : shape) elems *= uint64_t(d);
      const uint64_t end = begin + elems * elem_bytes(dtype);
      if (end > max_end) max_end = end;
      if (!first) hdr << ",";
      first = false;
      hdr << "\"" << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
      for (size_t i = 0; i < shape.size(); ++i) hdr << (i ? "," : "") << shape[i];
      hdr << "],\"data_offsets\":[" << begin << "," << end << "]}";
      names.push_back(name);
    };
    auto add = [&](const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape) {
      add_at(name, dtype, shape, 4096);
    };
    auto add_exl3 = [&](const std::string& p, int I, int O, int K) {
      add(p + ".trellis", "I16", {I / 16, O / 16, K * 16});
      add(p + ".suh", "F16", {I});
      add(p + ".svh", "F16", {O});
      add_at(p + ".mul1", "I32", {}, 0);
    };
    auto add_hc = [&](const std::string& p, bool inject) {
      add(p + ".hc_norm.weight", "F16", {kWide});
      add(p + ".input_mix_weight_down.weight", "F16", {kRank, kWide});
      add(p + ".input_mix_weight_up.weight", "F16", {kWide, kRank});
      if (inject) add(p + ".block_inject_weight.weight", "F16", {kStreams, kWide});
    };
    auto add_layer = [&](const std::string& p, bool qsa) {
      add_hc(p + ".attn_hyper_connection", true);
      if (qsa) {
        add_exl3(p + ".self_attn.q_proj", kHidden, kQsaQWidth, 5);
        add_exl3(p + ".self_attn.k_proj", kHidden, kQsaKvWidth, 5);
        add_exl3(p + ".self_attn.v_proj", kHidden, kQsaKvWidth, 5);
        add_exl3(p + ".self_attn.indexer.index_qk_proj", kHidden, kQsaIdxWidth, 4);
        add_exl3(p + ".self_attn.o_proj", kQsaOutWidth, kHidden, 5);
        add(p + ".self_attn.q_norm.weight", "BF16", {kHeadDim});
        add(p + ".self_attn.k_norm.weight", "BF16", {kHeadDim});
        add(p + ".self_attn.indexer.q_layernorm.weight", "BF16", {kIdxDim});
        add(p + ".self_attn.indexer.k_layernorm.weight", "BF16", {kIdxDim});
      } else {
        add_exl3(p + ".linear_attn.in_proj_qkv", kHidden, kGdnQkvWidth, 5);
        add_exl3(p + ".linear_attn.in_proj_z", kHidden, kGdnValueWidth, 5);
        add_exl3(p + ".linear_attn.out_proj", kGdnValueWidth, kHidden, 5);
        add(p + ".linear_attn.in_proj_a.weight", "F16", {kGdnHeads, kHidden});
        add(p + ".linear_attn.in_proj_b.weight", "F16", {kGdnHeads, kHidden});
        add(p + ".linear_attn.conv1d.weight", "F16", {kGdnQkvWidth, 1, 4});
        add(p + ".linear_attn.A_log", "F32", {kGdnHeads});
        add(p + ".linear_attn.dt_bias", "F32", {kGdnHeads});
        add(p + ".linear_attn.norm.weight", "F32", {kGdnDim});
      }
      add_hc(p + ".mlp_hyper_connection", true);
      add(p + ".mlp.gate.weight", "F16", {kExperts, kHidden});
      add(p + ".mlp.shared_expert_gate.weight", "F16", {1, kHidden});
      add_exl3(p + ".mlp.shared_expert.gate_proj", kHidden, kMoeInter, 5);
      add_exl3(p + ".mlp.shared_expert.up_proj", kHidden, kMoeInter, 5);
      add_exl3(p + ".mlp.shared_expert.down_proj", kMoeInter, kHidden, 5);
      for (int e = 0; e < kExperts; ++e) {
        const std::string ep = p + ".mlp.experts." + std::to_string(e);
        add_exl3(ep + ".gate_proj", kHidden, kMoeInter, 3);
        add_exl3(ep + ".up_proj", kHidden, kMoeInter, 3);
        add_exl3(ep + ".down_proj", kMoeInter, kHidden, 3);
      }
    };
    add("model.language_model.embed_tokens.weight", "BF16", {kVocab, kHidden});
    add_exl3("lm_head", kHidden, kVocab, 5);
    add_hc("model.language_model.hyper_connection_mixer", false);
    for (int l = 0; l < kLayers; ++l)
      add_layer("model.language_model.layers." + std::to_string(l), IsQsa(l));

    const std::string ple = "model.language_model.layers.1.ple";
    add_at(ple + ".ple_embedding.ngram_embedding.layer_multipliers", "I64", {3}, 32);
    add_at(ple + ".ple_embedding.ngram_embedding.head_vocab_sizes", "I64", {kPleHeads}, 64);
    add_at(ple + ".ple_embedding.ngram_embedding.head_offsets", "I64", {kPleHeads}, 256);
    add(ple + ".ple_embedding.ngram_embedding.head_bias", "F16", {kPleHeads, kPleRowDim});
    add(ple + ".ple_embedding.ngram_embedding.trellis", "I16", {2048, (kPleRowDim / 16) * 4 + 1});
    add(ple + ".key_proj.weight", "F16", {kWide, kHidden});
    add(ple + ".value_proj.weight", "F16", {kHidden, kHidden});
    add(ple + ".norm_key.weight", "F16", {kWide});
    add(ple + ".norm_query.weight", "F16", {kWide});
    add(ple + ".norm_conv.weight", "F16", {kWide});
    add(ple + ".conv1d.weight", "F16", {kWide, 1, 4});

    add("mtp.pre_fc_norm_embedding.weight", "BF16", {kHidden});
    add("mtp.pre_fc_norm_hidden.weight", "F16", {kWide});
    add_exl3("mtp.fc_embedding", kHidden, kHidden, 5);
    add_exl3("mtp.fc_hidden", kHidden, kHidden, 5);
    add_hc("mtp.hyper_connection_mixer", false);
    add_layer("mtp.layers.0", true);

    hdr << "}";
    const std::string header = hdr.str();
    const uint64_t hlen = header.size();
    const std::filesystem::path sf = root / "model.safetensors";
    const int fd = open(sf.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    assert(fd >= 0);
    assert(write(fd, &hlen, 8) == 8);
    size_t done = 0;
    while (done < header.size()) {
      const ssize_t n = write(fd, header.data() + done, header.size() - done);
      assert(n > 0);
      done += size_t(n);
    }
    const uint64_t p0 = 8 + hlen;
    assert(ftruncate(fd, off_t(p0 + max_end)) == 0);
    const uint32_t mul1 = 0x83DCD12Du;
    assert(pwrite(fd, &mul1, sizeof(mul1), off_t(p0 + 0)) == ssize_t(sizeof(mul1)));
    int64_t vs[kPleHeads], offs[kPleHeads];
    for (int i = 0; i < kPleHeads; ++i) { vs[i] = 128; offs[i] = i * 128; }
    assert(pwrite(fd, vs, sizeof(vs), off_t(p0 + 64)) == ssize_t(sizeof(vs)));
    assert(pwrite(fd, offs, sizeof(offs), off_t(p0 + 256)) == ssize_t(sizeof(offs)));
    close(fd);

    std::ofstream idx(root / "model.safetensors.index.json", std::ios::binary);
    idx << "{\"weight_map\":{";
    for (size_t i = 0; i < names.size(); ++i) {
      if (i) idx << ",";
      idx << "\"" << names[i] << "\":\"model.safetensors\"";
    }
    idx << "}}";
    idx.close();
    assert(idx);
  }
  ~SyntheticFlashNextPack() { std::filesystem::remove_all(root); }
};

// R1-C1: Loader::Load(m, streaming=true) must preserve m.embed, m.static_base, and m.static_bytes,
// reload into the same Model without leaking prior arenas, and free every arena in ~Model().
void TestLoaderLoadPreservesEmbedAndStaticArena() {
  mock_hip::ResetFaults();
  const FatalScope scope(FatalMode::kThrow);
  struct VirtualModeGuard {
    VirtualModeGuard() {
      std::lock_guard<std::mutex> lk(mock_hip::mu);
      mock_hip::virtual_dev_mode = true;
    }
    ~VirtualModeGuard() {
      std::lock_guard<std::mutex> lk(mock_hip::mu);
      mock_hip::virtual_dev_mode = false;
    }
  } vguard;
  SyntheticFlashNextPack pack;
  {
    Model m;
    {
      Loader loader(pack.root.string(), /*vision=*/false);
      loader.Load(m, /*streaming=*/true);
      CHECK(m.embed != nullptr);
      CHECK(m.static_base != nullptr);
      CHECK(m.static_bytes > 0);
      CHECK(m.bytes > 0);
      CHECK(!m.buffers.empty());
      CHECK(mock_hip::LiveDevCount() == m.buffers.size());
    }
    const size_t first_bufs = m.buffers.size();
    {
      Loader loader2(pack.root.string(), /*vision=*/false);
      loader2.Load(m, /*streaming=*/false);
      CHECK(m.embed != nullptr);
      CHECK(m.static_base == nullptr);
      CHECK(m.static_bytes == 0);
      CHECK(m.bytes > 0);
      CHECK(!m.buffers.empty());
      // Prior streaming arenas must have been freed before committing the second load.
      CHECK(mock_hip::LiveDevCount() == m.buffers.size());
      CHECK(first_bufs > 0);
    }
  }
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::LiveHostCount() == 0);
  CHECK(mock_hip::LiveStreamCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
}
#endif

// R1-C3: PrefillLinear::Build() must preserve nin, count6, and nruns, clear old jobs on rebuild,
// and keep strong exception safety (no leak and intact prior plan) if a rebuild throws on OOM.
void TestPrefillLinearBuildPreservesCountsAndRebuild() {
  mock_hip::ResetFaults();
  const FatalScope scope(FatalMode::kThrow);
  auto make_job = [](int I, int O, int K, int R) {
    LinJob j{};
    j.I = I;
    j.O = O;
    j.K = K;
    j.R = R;
    j.S = 1;
    j.lds = I;
    return j;
  };
  float* fake_partial = reinterpret_cast<float*>(0x1000);
  __half* fake_xh = reinterpret_cast<__half*>(0x2000);
  const PrefillGemmShape packed{8, true};

  // 1. Split-K6 fused group (K4 + K6): must preserve nin > 0, count6 > 0, split == true, jobs.size() == 2.
  {
    PrefillLinear pl;
    pl.Build({make_job(256, 256, 4, 32), make_job(256, 256, 6, 32)}, packed, nullptr,
             fake_partial, 1 << 20, fake_xh, 1 << 20);
    CHECK(pl.fused);
    CHECK(pl.split);
    CHECK(pl.jobs.size() == 2);
    CHECK(pl.nin == 32 * (256 / 128) * 2);
    CHECK(pl.count > 0);
    CHECK(pl.count6 > 0 && pl.count6 < pl.count);
    CHECK(pl.nruns == 0);
    const size_t live_after_first = mock_hip::LiveDevCount();
    CHECK(live_after_first > 0);

    // 2. Rebuild on the SAME PrefillLinear with wide-mixed group (K4 + K7):
    // must NOT duplicate jobs, must free prior allocations, and must preserve nin > 0 and nruns == 2.
    pl.Build({make_job(256, 256, 4, 32), make_job(256, 256, 7, 32)}, packed, nullptr,
             fake_partial, 1 << 20, fake_xh, 1 << 20);
    CHECK(pl.fused);
    CHECK(pl.wide < 0);
    CHECK(pl.jobs.size() == 2);
    CHECK(pl.nin == 32 * (256 / 128) * 2);
    CHECK(pl.count > 0);
    CHECK(pl.nruns == 2);
    const size_t live_after_second = mock_hip::LiveDevCount();
    CHECK(live_after_second == live_after_first);

    // 3. OOM during a third Build() on the same PrefillLinear:
    // must leak zero allocations and preserve the valid second plan intact.
    mock_hip::fail_dev_malloc_after.store(2, std::memory_order_relaxed);
    bool threw = false;
    try {
      pl.Build({make_job(256, 256, 4, 32), make_job(256, 256, 6, 32)}, packed, nullptr,
               fake_partial, 1 << 20, fake_xh, 1 << 20);
    } catch (const FatalError& err) {
      threw = (err.Kind() == FatalKind::kDevice);
    }
    mock_hip::ResetFaults();
    CHECK(threw);
    CHECK(mock_hip::LiveDevCount() == live_after_second);
    CHECK(pl.jobs.size() == 2);
    CHECK(pl.nruns == 2);
    CHECK(pl.nin == 32 * (256 / 128) * 2);

    pl.Free();
    CHECK(mock_hip::LiveDevCount() == 0);
    CHECK(mock_hip::double_frees.load() == 0);
  }
}

// R1-H1: AsyncHead::Release() must synchronize stream_ BEFORE destroying stream_ or freeing buffers.
void TestAsyncHeadReleaseSyncsBeforeDestroyAndFree() {
  mock_hip::ResetFaults();
  const FatalScope scope(FatalMode::kThrow);
  {
    AsyncHead head;
    mock_hip::ClearCallLog(true);
  }
  const auto log = mock_hip::SnapshotCallLog();
  mock_hip::ClearCallLog(false);
  int idx_sync = -1;
  int idx_destroy = -1;
  int idx_first_free = -1;
  for (int i = 0; i < (int)log.size(); ++i) {
    if (log[size_t(i)] == "hipStreamSynchronize" && idx_sync < 0) idx_sync = i;
    if (log[size_t(i)] == "hipStreamDestroy" && idx_destroy < 0) idx_destroy = i;
    if (log[size_t(i)] == "hipFree" && idx_first_free < 0) idx_first_free = i;
  }
  CHECK(idx_sync >= 0);
  CHECK(idx_destroy > idx_sync);
  CHECK(idx_first_free > idx_sync);
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::LiveStreamCount() == 0);
  CHECK(mock_hip::LiveEventCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
}

// Harness including the real Build(), FreeDraftGroup(), ClearDraftGroups(), ReleaseDraftAndSideResources(),
// and ReleaseOwnedResources() methods from engine/runtime/batch_spec_forward.h directly.
struct EngineCleanupHarness {
  struct ExpertTable {};
  struct MockPleHost {
    std::exception_ptr err;
    std::exception_ptr Drain() noexcept { return std::exchange(err, nullptr); }
  };
  struct MockModel {
    Lin head{};
    struct MockLayer {
      struct MockExpert {
        int K[3] = {3, 3, 3};
      };
      struct MockMoe {
        std::vector<MockExpert> experts{1};
      } moe;
    } L[1];
    struct MockPle {
      std::shared_ptr<MockPleHost> host;
    } ple;
    std::vector<DeviceSpan> buffers;
    MockModel() {
      head.K = 5;
      L[0].moe.experts[0].K[0] = 3;
    }
    void Release() noexcept {
      for (const auto& s : std::exchange(buffers, {}))
        if (s.pointer) HIP_OK_CLEANUP(hipFree(const_cast<void*>(s.pointer)));
    }
  };
  struct MockDevHandle {
    void* ptr = nullptr;
    explicit MockDevHandle(size_t bytes = 64) { HIP_OK(hipMalloc(&ptr, bytes)); }
    ~MockDevHandle() {
      if (void* p = std::exchange(ptr, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    }
  };
#ifdef QWEN4_MODEL_TARGET
  struct MockDraftGraph {
    hipGraphExec_t exec = nullptr;
    void Arm() {
      exec = reinterpret_cast<hipGraphExec_t>(mock_hip::next_graph_exec.fetch_add(16, std::memory_order_relaxed));
      std::lock_guard<std::mutex> lk(mock_hip::mu);
      mock_hip::live_graph_execs.insert(exec);
    }
    void Clear() noexcept {
      if (hipGraphExec_t e = std::exchange(exec, nullptr)) HIP_OK_CLEANUP(hipGraphExecDestroy(e));
    }
    ~MockDraftGraph() { Clear(); }
  };
#endif
  struct MockPagedCut {
    uint8_t* ptr = nullptr;
  };
  bool HasPeftGpuResources() const noexcept {
    return peft_lora_.HasGpuAllocations() || peft_ab_delta_ != nullptr || peft_sh_x_ != nullptr ||
           peft_sh_g_ != nullptr || peft_sh_u_ != nullptr || peft_sh_mid_ != nullptr ||
           peft_sh_y_ != nullptr || peft_sh_w_ != nullptr;
  }
  void FreePeftScratch() noexcept {
    auto release = [](float*& slot) {
      if (float* p = std::exchange(slot, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    };
    release(peft_ab_delta_);
    release(peft_sh_x_);
    release(peft_sh_g_);
    release(peft_sh_u_);
    release(peft_sh_mid_);
    release(peft_sh_y_);
    release(peft_sh_w_);
  }

  template <class T>
  T* Upload(const std::vector<T>& v) {
    T* p = crucible::Upload(v);
    owned_allocs_.push_back(p);
    return p;
  }
  template <class T>
  T* Zeros(size_t n) {
    T* p = crucible::Zeros<T>(n);
    owned_allocs_.push_back(p);
    return p;
  }
  void BuildExpertTable(ExpertTable&, Group&, const std::vector<GemvItem>&, int, int, int) {}

  struct MockLayerPlan {
    Group sh_gu;
    Group sh_dn;
  };
  struct MockPlans {
    std::array<MockLayerPlan, 2> L;
    ~MockPlans() {
      for (auto& layer : L) {
        if (LinJob* p = std::exchange(layer.sh_gu.d_jobs, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        if (GemvItem* p = std::exchange(layer.sh_gu.d_items, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        if (XfItem* p = std::exchange(layer.sh_gu.d_in, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        if (XfItem* p = std::exchange(layer.sh_gu.d_out, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        if (LinJob* p = std::exchange(layer.sh_dn.d_jobs, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        if (GemvItem* p = std::exchange(layer.sh_dn.d_items, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        if (XfItem* p = std::exchange(layer.sh_dn.d_in, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        if (XfItem* p = std::exchange(layer.sh_dn.d_out, nullptr)) HIP_OK_CLEANUP(hipFree(p));
      }
    }
  };
  void ReleaseSharedFallbackPlans() noexcept {
    for (auto& [r, plan] : plans_) {
      if (!plan) continue;
      for (auto& layer : plan->L) {
        FreeDraftGroup(layer.sh_gu);
        FreeDraftGroup(layer.sh_dn);
      }
    }
  }

  MockModel m_;
  std::vector<void*> owned_allocs_;
  std::vector<DeviceSpan> buffers_;
  std::map<int, std::unique_ptr<MockPlans>> plans_;
  std::map<int, int> prefill_plans_;
  size_t prefill_plan_bytes_ = 0;
  std::map<int, int> mtp_prefill_plans_;
  std::map<int, std::array<BalancedItems, 2>> pgdn_items_;
  std::vector<std::unique_ptr<MockDevHandle>> sequences_;
  MockDevHandle* sequence_ = nullptr;
  std::vector<MockDevHandle> loop_banks_;
  std::map<int, void*> expert_items_;
  MockPagedCut paged_cut_{};
  __half* draft_dense_ = nullptr;
  int* draft_dense_blocks_ = nullptr;
  const int* draft_blocks_ = nullptr;
  Group draft_group_{};
  std::array<std::unique_ptr<Group>, 8> draft_groups_{};
  float* gdn_side_ = nullptr;
  size_t gdn_side_slots_ = 0;
  float* qsa_raw_side_ = nullptr;
  size_t qsa_raw_side_slots_ = 0;
  float* dump_pack_ = nullptr;
  size_t dump_pack_floats_ = 0;
  HcWScratch hcw_{};
  GdnSplitScratch gdn_split_{};
  std::vector<std::pair<hipEvent_t, std::string>> marks_;
  hipEvent_t lead_ready_ = nullptr;
  DraftChoice* choice_lead_ = nullptr;
  crucible::PeftLoraGpuStorage peft_lora_{};
  float* peft_ab_delta_ = nullptr;
  float* peft_sh_x_ = nullptr;
  float* peft_sh_g_ = nullptr;
  float* peft_sh_u_ = nullptr;
  float* peft_sh_mid_ = nullptr;
  float* peft_sh_y_ = nullptr;
  float* peft_sh_w_ = nullptr;
  std::unique_ptr<AsyncHead> overlap_;
  std::unique_ptr<MockDevHandle> draft_q_;
  std::unique_ptr<MockDevHandle> block_head_;
  std::unique_ptr<MockDevHandle> vision_;
  std::unique_ptr<MockDevHandle> paged_kv_ctrl_;
  std::unique_ptr<MockDevHandle> paged_kv_slab_;
  std::unique_ptr<MockDevHandle> head_screen_;
  LookaheadRunner lookahead_;
  FILE* route_dump_ = nullptr;
  float* partial_ = reinterpret_cast<float*>(0x1000);
  size_t partial_capacity_ = 1 << 22;
  __half* xh_ = reinterpret_cast<__half*>(0x2000);
  size_t xh_capacity_ = 1 << 22;
  bool phase_routing_ = false;
#ifdef QWEN4_MODEL_TARGET
  MockDraftGraph draft_graph_;
  std::unique_ptr<MockDevHandle> dflash2_;
  std::unique_ptr<MockDevHandle> bf16_draft_q_;
  int* bf16_draft_blocks_dev_ = nullptr;
#endif

#define BATCH_SPEC_CLEANUP_ONLY_TEST 1
#include "../engine/runtime/batch_spec_forward.h"
#undef BATCH_SPEC_CLEANUP_ONLY_TEST

  ~EngineCleanupHarness() { ReleaseOwnedResources(); }
};

// R1-C2 + R1-L1: Real Engine::Build(..., /*tracked=*/false) must preserve g.jobs on initial build and rebuild,
// free prior buffers on rebuild, and roll back cleanly on OOM.
void TestEngineBuildUntrackedPreservesJobsAndRollback() {
  mock_hip::ResetFaults();
  const FatalScope scope(FatalMode::kThrow);
  {
    EngineCleanupHarness eng;
    LinJob j{};
    j.I = kHidden;
    j.O = 256;
    j.K = 5;
    j.R = 1;
    j.S = 1;
    j.dst = reinterpret_cast<float*>(0x4000);
    j.lds = kHidden;

    std::vector<LinJob> jobs = {j};
    std::vector<GemvItem> items = {{0, 0, 0, 8}, {0, 0, 8, 8}};
    std::vector<XfItem> in = {{0, 0, 0}}, out = {{0, 0, 0}};
    auto commit = [&](Group& g) {
      eng.CommitBuiltGroup(g, jobs, items, in, out, /*R=*/1, /*maxspan=*/kHidden / 16, /*loaded_front=*/false,
                           /*need_xf=*/true, /*item_blocks=*/8, /*shared_job=*/-1, /*experts=*/nullptr,
                           /*pass_rows=*/0, /*stride=*/0, /*tracked=*/false);
    };

    commit(eng.draft_group_);
    CHECK(eng.draft_group_.jobs.size() == 1);
    CHECK(eng.draft_group_.d_jobs != nullptr);
    const size_t after_first = mock_hip::LiveDevCount();
    CHECK(after_first == 4);

    // Rebuild on same Group: must free prior 4 buffers, allocate 4 new ones, and keep jobs.size() == 1.
    commit(eng.draft_group_);
    CHECK(eng.draft_group_.jobs.size() == 1);
    CHECK(eng.draft_group_.d_jobs != nullptr);
    CHECK(mock_hip::LiveDevCount() == after_first);

    // OOM on second upload during untracked Build: must free partial buffers and clear jobs.
    mock_hip::fail_dev_malloc_after.store(1, std::memory_order_relaxed);
    bool threw = false;
    try {
      commit(eng.draft_group_);
    } catch (const FatalError& err) {
      threw = (err.Kind() == FatalKind::kDevice);
    }
    mock_hip::ResetFaults();
    CHECK(threw);
    CHECK(eng.draft_group_.d_jobs == nullptr);
    CHECK(eng.draft_group_.jobs.empty());
    CHECK(mock_hip::LiveDevCount() == 0);

    // ClearDraftGroups frees both draft_group_ and draft_groups_[2].
    commit(eng.draft_group_);
    eng.draft_groups_[2] = std::make_unique<Group>();
    commit(*eng.draft_groups_[2]);
    CHECK(eng.draft_groups_[2]->jobs.size() == 1);
    eng.ClearDraftGroups();
    CHECK(eng.draft_group_.d_jobs == nullptr && eng.draft_group_.jobs.empty());
    CHECK(eng.draft_groups_[2] == nullptr);
    CHECK(mock_hip::LiveDevCount() == 0);
  }
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
}

// R1-H1 + R1-M1: Real Engine::ReleaseOwnedResources() must sync the device BEFORE destroying graphs,
// streams, events, or GPU buffers, must detect non-buffer GPU handles (lead_ready_, marks_, peft_lora_,
// draft_groups_), and must catch non-std::exception errors from m_.ple.host->Drain() without std::terminate().
static crucible::PeftLoraHost MakeTinyActivePeftHost() {
  crucible::PeftLoraHost host;
  host.cfg.r = 4;
  host.cfg.scale = 1.f;
  host.geom = {2, 2, 16, 32, 16, 2, 32, 16, 16, 4, 16, 32};
  host.sha256 = std::string(64, 'a');
  host.trunk.resize(static_cast<size_t>(host.geom.num_layers) * crucible::kPeftLoraTrunkTargetCount);
  host.layer_active_mask.assign(2, 0u);
  auto& mod = host.trunk[static_cast<size_t>(crucible::PeftLoraTarget::kGdnOut)];
  mod.layer = 0;
  mod.target = crucible::PeftLoraTarget::kGdnOut;
  mod.rank = 4;
  mod.in_dim = 16;
  mod.out_dim = 16;
  mod.scale = 1.f;
  mod.registered = true;
  mod.active = true;
  mod.a_is_bf16 = false;
  mod.b_is_bf16 = false;
  mod.a_f32.assign(64, 0.25f);
  mod.b_f32_t.assign(64, 0.25f);
  host.registered_modules = 1;
  host.active_modules = 1;
  host.has_trunk_targets = true;
  host.layer_active_mask[0] = 1u << static_cast<unsigned>(crucible::PeftLoraTarget::kGdnOut);
  return host;
}

void TestEngineReleaseOwnedResourcesSyncOrderAndCatchAll() {
  const crucible::PeftLoraHost active_peft = MakeTinyActivePeftHost();
  // Case 1: Full active subcomponents -> hipDeviceSynchronize strictly precedes every destroy/free.
  mock_hip::ResetFaults();
  const FatalScope scope(FatalMode::kThrow);
  {
    EngineCleanupHarness eng;
    eng.lookahead_.Init(nullptr, 4096, /*enabled=*/true, /*hold=*/false);
    eng.overlap_ = std::make_unique<AsyncHead>();
    eng.vision_ = std::make_unique<EngineCleanupHarness::MockDevHandle>(64);
    eng.paged_kv_slab_ = std::make_unique<EngineCleanupHarness::MockDevHandle>(64);
#ifdef QWEN4_MODEL_TARGET
    eng.draft_graph_.Arm();
    eng.dflash2_ = std::make_unique<EngineCleanupHarness::MockDevHandle>(64);
    eng.bf16_draft_q_ = std::make_unique<EngineCleanupHarness::MockDevHandle>(64);
#endif
    eng.peft_lora_.Load(active_peft, 8);
    HIP_OK(hipMalloc(&eng.peft_ab_delta_, 64));
    HIP_OK(hipEventCreateWithFlags(&eng.lead_ready_, hipEventDisableTiming));
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&eng.choice_lead_), sizeof(DraftChoice), 0));
    hipEvent_t mark = nullptr;
    HIP_OK(hipEventCreate(&mark));
    eng.marks_.push_back({mark, "step"});
    mock_hip::ClearCallLog(true);
  }
  {
    const auto log = mock_hip::SnapshotCallLog();
    mock_hip::ClearCallLog(false);
    int idx_dev_sync = -1;
    int idx_first_destroy = -1;
    for (int i = 0; i < (int)log.size(); ++i) {
      if (log[size_t(i)] == "hipDeviceSynchronize" && idx_dev_sync < 0) idx_dev_sync = i;
      if ((log[size_t(i)] == "hipGraphExecDestroy" || log[size_t(i)] == "hipStreamDestroy" ||
           log[size_t(i)] == "hipEventDestroy" || log[size_t(i)] == "hipFree" ||
           log[size_t(i)] == "hipHostFree") &&
          idx_first_destroy < 0) {
        idx_first_destroy = i;
      }
    }
    CHECK(idx_dev_sync >= 0);
    CHECK(idx_first_destroy > idx_dev_sync);
    CHECK(mock_hip::LiveDevCount() == 0);
    CHECK(mock_hip::LiveHostCount() == 0);
    CHECK(mock_hip::LiveStreamCount() == 0);
    CHECK(mock_hip::LiveEventCount() == 0);
    CHECK(mock_hip::double_frees.load() == 0);
  }

  // Case 2: Only lead_ready_, marks_, peft_lora_, and draft_groups_[2] present (no m_.buffers / owned_allocs_)
  // -> must STILL trigger hipDeviceSynchronize before destroying/freeing them.
  mock_hip::ResetFaults();
  {
    EngineCleanupHarness eng;
    eng.peft_lora_.Load(active_peft, 8);
    HIP_OK(hipEventCreateWithFlags(&eng.lead_ready_, hipEventDisableTiming));
    eng.draft_groups_[2] = std::make_unique<Group>();
    HIP_OK(hipMalloc(&eng.draft_groups_[2]->d_jobs, 64));
    mock_hip::ClearCallLog(true);
  }
  {
    const auto log = mock_hip::SnapshotCallLog();
    mock_hip::ClearCallLog(false);
    int idx_dev_sync = -1;
    int idx_first_destroy = -1;
    for (int i = 0; i < (int)log.size(); ++i) {
      if (log[size_t(i)] == "hipDeviceSynchronize" && idx_dev_sync < 0) idx_dev_sync = i;
      if ((log[size_t(i)] == "hipEventDestroy" || log[size_t(i)] == "hipFree") && idx_first_destroy < 0) {
        idx_first_destroy = i;
      }
    }
    CHECK(idx_dev_sync >= 0);
    CHECK(idx_first_destroy > idx_dev_sync);
    CHECK(mock_hip::LiveDevCount() == 0);
    CHECK(mock_hip::LiveEventCount() == 0);
  }

  // Case 2b: Only peft_lora_ present (no other GPU resources) -> allocates 1 contiguous 64-byte-aligned arena
  // and syncs before freeing it. Also verify mock_hip::hipMalloc 64B alignment across varied small sizes (M2),
  // arena-relative offsets, and OOM / H2D copy failure rollback with zero leaks.
  mock_hip::ResetFaults();
  {
    std::vector<void*> probe_ptrs;
    for (size_t sz : {size_t(16), size_t(24), size_t(32), size_t(48), size_t(64), size_t(80), size_t(96)}) {
      void* p = nullptr;
      CHECK(hipMalloc(&p, sz) == hipSuccess && p != nullptr);
      CHECK((reinterpret_cast<uintptr_t>(p) & (crucible::kPeftLoraArenaAlign - 1)) == 0u);
      probe_ptrs.push_back(p);
    }
    for (void* p : probe_ptrs) CHECK(hipFree(p) == hipSuccess);
    CHECK(mock_hip::LiveDevCount() == 0);
  }
  {
    EngineCleanupHarness eng;
    eng.peft_lora_.Load(active_peft, 8);
    CHECK(eng.peft_lora_.HasGpuAllocations());
    CHECK(mock_hip::LiveDevCount() == 1);
    const crucible::PeftLoraDev* d = eng.peft_lora_.Find(0, crucible::PeftLoraTarget::kGdnOut);
    CHECK(d != nullptr && d->a_hilo != nullptr && d->b_f32_t != nullptr && eng.peft_lora_.Mid() != nullptr);
    const uintptr_t a_addr = reinterpret_cast<uintptr_t>(d->a_hilo);
    const uintptr_t b_addr = reinterpret_cast<uintptr_t>(d->b_f32_t);
    const uintptr_t m_addr = reinterpret_cast<uintptr_t>(eng.peft_lora_.Mid());
    CHECK((a_addr & (crucible::kPeftLoraArenaAlign - 1)) == 0u);
    CHECK((b_addr & (crucible::kPeftLoraArenaAlign - 1)) == 0u);
    CHECK((m_addr & (crucible::kPeftLoraArenaAlign - 1)) == 0u);
    CHECK(((b_addr - a_addr) & (crucible::kPeftLoraArenaAlign - 1)) == 0u);
    CHECK(((m_addr - a_addr) & (crucible::kPeftLoraArenaAlign - 1)) == 0u);
    // Exact mode (allow_hilo_pack = false) must retain exact FP32 a_f32 instead of packing a_hilo.
    eng.peft_lora_.Load(active_peft, 8, nullptr, nullptr, crucible::PeftLoraHipAllocOps::Default(), false);
    const crucible::PeftLoraDev* d_exact = eng.peft_lora_.Find(0, crucible::PeftLoraTarget::kGdnOut);
    CHECK(d_exact != nullptr && d_exact->a_f32 != nullptr && d_exact->a_hilo == nullptr);
    mock_hip::ClearCallLog(true);
  }
  {
    const auto log = mock_hip::SnapshotCallLog();
    mock_hip::ClearCallLog(false);
    int idx_dev_sync = -1, idx_first_free = -1;
    for (int i = 0; i < (int)log.size(); ++i) {
      if (log[size_t(i)] == "hipDeviceSynchronize" && idx_dev_sync < 0) idx_dev_sync = i;
      if (log[size_t(i)] == "hipFree" && idx_first_free < 0) idx_first_free = i;
    }
    CHECK(idx_dev_sync >= 0 && idx_first_free > idx_dev_sync);
    CHECK(mock_hip::LiveDevCount() == 0 && mock_hip::double_frees.load() == 0);
  }
  for (int fault_kind = 0; fault_kind < 2; ++fault_kind) {
    mock_hip::ResetFaults();
    if (fault_kind == 0) mock_hip::fail_dev_malloc_after.store(0);
    else mock_hip::fail_memcpy_after.store(0);
    crucible::PeftLoraGpuStorage gpu;
    bool threw = false;
    try {
      gpu.Load(active_peft, 8);
    } catch (const FatalError& err) {
      threw = (err.Kind() == FatalKind::kDevice);
    }
    CHECK(threw && !gpu.HasGpuAllocations() && gpu.ArenaBytes() == 0 && gpu.Mid() == nullptr);
    CHECK(mock_hip::LiveDevCount() == 0 && mock_hip::double_frees.load() == 0);
  }

  // Case 2c: Fail-closed guards on PeftLoraGpuStorage::Load (mismatched rotated_trunk_a size)
  // and LaunchPeftLoraProjBAdd (kAddF32 with non-null w_gate).
  mock_hip::ResetFaults();
  {
    crucible::PeftLoraGpuStorage gpu;
    std::vector<std::vector<float>> bad_rot(1);  // host.trunk.size() is 26, not 1
    bool threw_rot = false;
    try {
      gpu.Load(active_peft, 8, &bad_rot);
    } catch (const FatalError& err) {
      threw_rot = (err.Kind() == FatalKind::kDevice);
    }
    CHECK(threw_rot && !gpu.HasGpuAllocations() && mock_hip::LiveDevCount() == 0);

    gpu.Load(active_peft, 8);
    const crucible::PeftLoraDev* dev = gpu.Find(0, crucible::PeftLoraTarget::kGdnOut);
    CHECK(dev != nullptr);
    float dummy_buf[64] = {};
    float gate_w[4] = {1.f, 1.f, 1.f, 1.f};
    bool threw_gate = false;
    try {
      crucible::LaunchPeftLoraProjBAdd(*dev, dummy_buf, dummy_buf, 16, 4, crucible::PeftLoraEpilogue::kAddF32,
                                       nullptr, gate_w, 1, 0);
    } catch (const FatalError& err) {
      threw_gate = (err.Kind() == FatalKind::kDevice);
    }
    CHECK(threw_gate);
    gpu.Free();
    CHECK(mock_hip::LiveDevCount() == 0);
  }

  // Case 3 (R1-M1): Non-std::exception from m_.ple.host->Drain() must be caught by catch (...) in noexcept teardown.
  CHECK(EndsCleanly([] {
    mock_hip::ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    {
      EngineCleanupHarness eng;
      eng.m_.ple.host = std::make_shared<EngineCleanupHarness::MockPleHost>();
      eng.m_.ple.host->err = std::make_exception_ptr(42);
      eng.peft_lora_.Load(MakeTinyActivePeftHost(), 8);
    }
    CHECK(mock_hip::LiveDevCount() == 0);
    CHECK(mock_hip::double_frees.load() == 0);
  }));
}

}  // namespace

// R1-H1: Reloading PEFT LoRA with EXL3 shared-expert fallback must free old sh_gu/sh_dn before
// FreePeftScratch() and rebuild untracked sh_gu/sh_dn pointing to live peft_sh_* with zero UAF
// and zero owned_allocs_ leak across reload, unload, and teardown.
void TestPeftSharedFallbackReloadNoUafOrLeak() {
  mock_hip::ResetFaults();
  const FatalScope scope(FatalMode::kThrow);
  {
    EngineCleanupHarness eng;
    eng.plans_[1] = std::make_unique<EngineCleanupHarness::MockPlans>();

    auto build_fallback = [&]() {
      eng.peft_sh_x_ = crucible::Zeros<float>(kHidden);
      eng.peft_sh_g_ = crucible::Zeros<float>(kMoeInter);
      eng.peft_sh_u_ = crucible::Zeros<float>(kMoeInter);
      eng.peft_sh_mid_ = crucible::Zeros<float>(kMoeInter);
      eng.peft_sh_y_ = crucible::Zeros<float>(kHidden);
      eng.peft_sh_w_ = crucible::Zeros<float>(1);

      LinJob sg{}, su{}, sd{};
      sg.I = kHidden; sg.O = kMoeInter; sg.K = 5; sg.R = 1; sg.S = 1;
      sg.src = eng.peft_sh_x_; sg.dst = eng.peft_sh_g_; sg.lds = kHidden; sg.ldd = kMoeInter;
      su = sg; su.dst = eng.peft_sh_u_;
      sd.I = kMoeInter; sd.O = kHidden; sd.K = 5; sd.R = 1; sd.S = 1;
      sd.src = eng.peft_sh_mid_; sd.dst = eng.peft_sh_y_; sd.lds = kMoeInter; sd.ldd = kHidden;

      std::vector<GemvItem> items = {{0, 0, 0, 8}};
      std::vector<XfItem> xf = {{0, 0, 0}};
      auto& layer = eng.plans_[1]->L[0];
      eng.CommitBuiltGroup(layer.sh_gu, {sg, su}, items, xf, xf, 1, kHidden / 16, false, true, 8, -1, nullptr, 0, 0,
                           /*tracked=*/false);
      eng.CommitBuiltGroup(layer.sh_dn, {sd}, items, xf, xf, 1, kMoeInter / 16, false, true, 8, -1, nullptr, 0, 0,
                           /*tracked=*/false);
    };

    // Load adapter A with shared fallback.
    build_fallback();
    const float* old_x = eng.peft_sh_x_;
    const float* old_y = eng.peft_sh_y_;
    const size_t live_after_a = mock_hip::LiveDevCount();
    CHECK(eng.owned_allocs_.empty());
    CHECK(mock_hip::IsLiveDev(old_x) && mock_hip::IsLiveDev(old_y));
    CHECK(eng.plans_[1]->L[0].sh_gu.d_jobs != nullptr && eng.plans_[1]->L[0].sh_dn.d_jobs != nullptr);

    // Reload adapter B: sync -> clear sh_gu/sh_dn -> free old scratch -> rebuild untracked sh_gu/sh_dn.
    HIP_OK(hipDeviceSynchronize());
    eng.ReleaseSharedFallbackPlans();
    eng.FreePeftScratch();
    CHECK(!mock_hip::IsLiveDev(old_x) && !mock_hip::IsLiveDev(old_y));
    CHECK(eng.plans_[1]->L[0].sh_gu.d_jobs == nullptr && eng.plans_[1]->L[0].sh_gu.jobs.empty());
    CHECK(mock_hip::LiveDevCount() == 0);

    build_fallback();
    CHECK(eng.owned_allocs_.empty());
    CHECK(mock_hip::LiveDevCount() == live_after_a);
    // Verify uploaded device LinJob pointers reference LIVE adapter B scratch, never freed adapter A scratch.
    LinJob dev_gu[2]{};
    LinJob dev_dn{};
    HIP_OK(hipMemcpy(dev_gu, eng.plans_[1]->L[0].sh_gu.d_jobs, sizeof(dev_gu), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&dev_dn, eng.plans_[1]->L[0].sh_dn.d_jobs, sizeof(dev_dn), hipMemcpyDeviceToHost));
    CHECK(dev_gu[0].src == eng.peft_sh_x_ && mock_hip::IsLiveDev(dev_gu[0].src));
    CHECK(dev_gu[0].dst == eng.peft_sh_g_ && mock_hip::IsLiveDev(dev_gu[0].dst));
    CHECK(dev_gu[1].dst == eng.peft_sh_u_ && mock_hip::IsLiveDev(dev_gu[1].dst));
    CHECK(dev_dn.src == eng.peft_sh_mid_ && mock_hip::IsLiveDev(dev_dn.src));
    CHECK(dev_dn.dst == eng.peft_sh_y_ && mock_hip::IsLiveDev(dev_dn.dst));

    // Unload adapter: ReleaseOwnedResources() must sync BEFORE freeing sh_gu/sh_dn and peft_sh_*.
    mock_hip::ClearCallLog(true);
  }
  const auto log = mock_hip::SnapshotCallLog();
  mock_hip::ClearCallLog(false);
  int idx_dev_sync = -1, idx_first_free = -1;
  for (int i = 0; i < (int)log.size(); ++i) {
    if (log[size_t(i)] == "hipDeviceSynchronize" && idx_dev_sync < 0) idx_dev_sync = i;
    if (log[size_t(i)] == "hipFree" && idx_first_free < 0) idx_first_free = i;
  }
  CHECK(idx_dev_sync >= 0 && idx_first_free > idx_dev_sync);
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
}

int main() {
  TestDraftQuantHelpersEnd();  // first: it counts the threads of the process
  TestModelDestructorFreesWeightArenas();
#ifndef QWEN4_MODEL_TARGET
  TestLoaderLoadPreservesEmbedAndStaticArena();
#endif
  TestPrefillLinearAndPlansDestructorNoTerminate();
  TestPrefillLinearBuildPreservesCountsAndRebuild();
  TestPartialAllocationRollback();
#ifndef CRUCIBLE_SANITIZER_BUILD
  TestDraftQuantThreadSpawnSafety();
#endif
  TestAsyncHeadReleaseSyncsBeforeDestroyAndFree();
  TestEngineBuildUntrackedPreservesJobsAndRollback();
  TestPeftSharedFallbackReloadNoUafOrLeak();
  TestEngineReleaseOwnedResourcesSyncOrderAndCatchAll();
  TestSecondaryCleanupEdges();
  if (g_failures != 0) {
    std::fprintf(stderr, "FAIL: raii_teardown_host_test (%d failures)\n", g_failures);
    return 1;
  }
  std::puts("PASS: raii_teardown_host_test");
  return 0;
}
