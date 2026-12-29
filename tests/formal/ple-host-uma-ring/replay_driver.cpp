// CPU conformance replay driver for engine/gfx1151/uma_ring.h and
// engine/model/flashnext/ple_host.h against Quint ITF traces.
//
// Build with -fno-access-control -finstrument-functions -rdynamic -ldl
// under ASan+UBSan or TSan. Zero edits to production headers are required.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include <engine/gfx1151/uma_ring.h>
#include <engine/model/flashnext/ple_host.h>

#define NOINST __attribute__((no_instrument_function))

namespace {

using crucible::GatherPool;
using crucible::PleDrainGuard;
using crucible::PleHostTable;
using crucible::PleSegment;
using crucible::uma::kUmaErrProducer;
using crucible::uma::kUmaErrTimeout;
using crucible::uma::UmaRingConfig;
using crucible::uma::UmaRingState;
using crucible::uma::UmaRingStatus;
using crucible::uma::UmaSeqReached;
using crucible::uma::UmaWaitPoll;

constexpr int kSlots = 2;
constexpr size_t kRowBytes = 64;
constexpr size_t kGatherRows = PleHostTable::kFetchParMin;  // 160 -> 2 parts with limit=2
constexpr int64_t kTotalRows = 512;
constexpr int kExitMismatch = 42;
constexpr auto kWakeTimeout = std::chrono::seconds(5);

enum class ThreadRole { Other, Front, Worker, Hint, Drainer, DirectCaller };

enum class HookKind : uint8_t {
  None = 0,
  FrontLoop,
  GatherPoolLoop,
  HintLoop,
  Gather,
  FetchPart,
  HintLimited,
  DrainOneSent,
  HintRow,
  RaiseTo,
  UniqueLockCtor,
  DequePushBack,
  DequePopFront,
  DequeClear,
};

thread_local ThreadRole tls_role = ThreadRole::Other;
thread_local bool tls_in_hook = false;
thread_local bool tls_in_hint_limited = false;
thread_local bool tls_in_hintrow = false;

struct HookGuard {
  NOINST HookGuard() { tls_in_hook = true; }
  NOINST ~HookGuard() { tls_in_hook = false; }
};

struct StepRow {
  std::string label;
  int step = 0;
  std::string action;
  int part_pick = -1;
  std::string f_pc;
  int f_jobs = 0;
  int f_parts_mask = 0;
  std::string f_closing;
  std::string f_duplicate;
  std::string g_pc;
  int g_old = 0;
  int ready0 = 0;
  int ready1 = 0;
  int g_sample = 0;
  std::string g_err;
  std::string g_result;
  int g_raced = 0;
  std::string h_pc;
  int h_batch = 0;
  int h_left = 0;
  int h_sent = 0;
  int h_out = 0;
  int h_conflict = 0;
  std::string pool;
};

struct LiveCounts {
  int traces = 0;
  int states = 0;
  int pause_conflicts = 0;
  int clear_overlimit = 0;
  int pool_joined = 0;
};

[[noreturn]] NOINST void FailMismatch(const std::string& label, int step, const std::string& action,
                                      const std::string& detail) {
  std::fprintf(stderr, "MISMATCH %s:%d %s: %s\n", label.c_str(), step, action.c_str(), detail.c_str());
  std::fflush(stderr);
  std::_Exit(kExitMismatch);
}

NOINST std::string ErrName(uint32_t code) {
  if (code == 0u) return "clear";
  if (code == kUmaErrProducer) return "producer";
  if (code == kUmaErrTimeout) return "timeout";
  return "other";
}

NOINST HookKind ClassifySymbol(const char* sym) {
  if (!sym || std::strstr(sym, "EUl") != nullptr) return HookKind::None;
  if (std::strncmp(sym, "_ZN8crucible12PleHostTable", 26) == 0) {
    const char* tail = sym + 26;
    if (std::strcmp(tail, "9FrontLoopEv") == 0) return HookKind::FrontLoop;
    if (std::strcmp(tail, "8HintLoopEv") == 0) return HookKind::HintLoop;
    if (std::strncmp(tail, "6GatherE", 8) == 0) return HookKind::Gather;
    if (std::strncmp(tail, "9FetchPartE", 11) == 0) return HookKind::FetchPart;
    if (std::strncmp(tail, "11HintLimitedE", 14) == 0) return HookKind::HintLimited;
    if (std::strncmp(tail, "7RaiseToE", 9) == 0) return HookKind::RaiseTo;
    return HookKind::None;
  }
  if (std::strncmp(sym, "_ZNK8crucible12PleHostTable", 27) == 0) {
    const char* tail = sym + 27;
    if (std::strncmp(tail, "12DrainOneSentE", 15) == 0) return HookKind::DrainOneSent;
    if (std::strncmp(tail, "7HintRowE", 9) == 0) return HookKind::HintRow;
    return HookKind::None;
  }
  if (std::strcmp(sym, "_ZN8crucible10GatherPool4LoopEi") == 0) return HookKind::GatherPoolLoop;
  if (std::strncmp(sym, "_ZNSt11unique_lockISt5mutexEC", 29) == 0) return HookKind::UniqueLockCtor;
  if (std::strncmp(sym, "_ZNSt5dequeIlSaIlEE", 19) == 0) {
    const char* tail = sym + 19;
    if (std::strncmp(tail, "9push_backE", 11) == 0) return HookKind::DequePushBack;
    if (std::strcmp(tail, "9pop_frontEv") == 0) return HookKind::DequePopFront;
    if (std::strcmp(tail, "5clearEv") == 0) return HookKind::DequeClear;
  }
  return HookKind::None;
}

NOINST HookKind LookupHook(void* fn) {
  constexpr size_t kTlsSlots = 128;
  struct Entry {
    void* fn = nullptr;
    HookKind kind = HookKind::None;
  };
  thread_local Entry tls_cache[kTlsSlots];
  const size_t idx = (reinterpret_cast<uintptr_t>(fn) >> 4) & (kTlsSlots - 1);
  if (tls_cache[idx].fn == fn) return tls_cache[idx].kind;

  static std::mutex mu;
  static std::unordered_map<void*, HookKind> global_cache;
  HookKind kind = HookKind::None;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = global_cache.find(fn);
    if (it != global_cache.end()) {
      kind = it->second;
    } else {
      Dl_info info{};
      if (::dladdr(fn, &info) && info.dli_sname) kind = ClassifySymbol(info.dli_sname);
      global_cache.emplace(fn, kind);
    }
  }
  tls_cache[idx] = {fn, kind};
  return kind;
}

// Forward declaration of the per-trace synchronization controller.
struct TraceController;
TraceController* g_ctrl = nullptr;

NOINST TraceController* LoadCtrl() { return __atomic_load_n(&g_ctrl, __ATOMIC_ACQUIRE); }
NOINST void StoreCtrl(TraceController* ptr) { __atomic_store_n(&g_ctrl, ptr, __ATOMIC_RELEASE); }

struct TraceController {
  std::mutex mu;
  std::condition_variable cv;
  bool aborting = false;

  // Target object addresses for surgical CV matching.
  const void* pool_done_cv = nullptr;
  const void* pause_cv = nullptr;
  const void* hint_wake_cv = nullptr;
  const void* front_finished_cv = nullptr;
  const void* direct_done_cv = nullptr;
  PleHostTable* table_ptr = nullptr;

  // FrontLoop / GatherPool gates.
  bool front_at_gather_enter = false;
  bool front_go_gather_enter = false;
  bool front_expect_fail = false;
  bool front_unexpected_parts = false;
  bool front_at_gather_exit = false;
  bool front_go_gather_exit = false;
  bool front_at_catch_end = false;
  bool front_go_catch_end = false;
  bool front_waiting_pool_done = false;
  bool part_at_enter[2] = {false, false};
  bool part_go_enter[2] = {false, false};
  bool part_at_exit[2] = {false, false};
  bool part_go_exit[2] = {false, false};

  // HintLoop / HintLimited gates.
  bool hint_step_mode = false;
  bool hint_at_check = false;
  bool hint_go_check = false;
  bool hint_at_limited_exit = false;
  bool hint_go_limited_exit = false;
  bool hint_at_hintrow_enter = false;
  bool hint_go_hintrow_enter = false;
  bool hint_at_drain_enter = false;
  bool hint_go_drain_enter = false;
  bool hint_at_pause_wait = false;
  bool hint_reserved_row = false;
  bool hint_saw_pop_front = false;
  bool hint_idle_waiting = false;
  bool hint_loop_exited = false;
  bool hint_stopping = false;
  bool hint_ignored_stop = false;

  // Real observable audit state for HintLoop / HintLimited.
  int real_sent = 0;
  int real_out = 0;
  bool real_conflict = false;

  // Drainer and direct GatherPool::Run probe state.
  bool drainer_waiting_finished = false;
  bool drainer_returned = false;
  bool direct_waiting_done = false;
  bool direct_caught = false;

  NOINST void ResetFrontForJob() {
    std::lock_guard<std::mutex> lk(mu);
    front_at_gather_enter = false;
    front_go_gather_enter = false;
    front_expect_fail = false;
    front_unexpected_parts = false;
    front_at_gather_exit = false;
    front_go_gather_exit = false;
    front_at_catch_end = false;
    front_go_catch_end = false;
    front_waiting_pool_done = false;
    for (int k = 0; k < 2; ++k) {
      part_at_enter[k] = false;
      part_go_enter[k] = false;
      part_at_exit[k] = false;
      part_go_exit[k] = false;
    }
  }

  NOINST void ReleaseAllForAbort() {
    std::lock_guard<std::mutex> lk(mu);
    aborting = true;
    front_go_gather_enter = true;
    front_go_gather_exit = true;
    front_go_catch_end = true;
    for (int k = 0; k < 2; ++k) {
      part_go_enter[k] = true;
      part_go_exit[k] = true;
    }
    hint_go_check = true;
    hint_go_limited_exit = true;
    hint_go_hintrow_enter = true;
    hint_go_drain_enter = true;
    cv.notify_all();
  }

  NOINST void OnGatherEnter() {
    std::unique_lock<std::mutex> lk(mu);
    if (aborting) return;
    front_at_gather_enter = true;
    cv.notify_all();
    cv.wait(lk, [this]() NOINST { return aborting || front_go_gather_enter; });
    front_go_gather_enter = false;
  }

  NOINST void OnGatherExit() {
    std::unique_lock<std::mutex> lk(mu);
    if (aborting || front_expect_fail) return;
    front_at_gather_exit = true;
    cv.notify_all();
    cv.wait(lk, [this]() NOINST { return aborting || front_go_gather_exit; });
    front_go_gather_exit = false;
  }

  NOINST void OnFrontCatchEnd() {
    std::unique_lock<std::mutex> lk(mu);
    if (aborting) return;
    front_at_catch_end = true;
    cv.notify_all();
    cv.wait(lk, [this]() NOINST { return aborting || front_go_catch_end; });
    front_go_catch_end = false;
  }

  NOINST void OnFetchPartEnter(int k) {
    std::unique_lock<std::mutex> lk(mu);
    if (aborting) return;
    if (front_expect_fail) {
      front_unexpected_parts = true;
      cv.notify_all();
      return;
    }
    part_at_enter[k] = true;
    cv.notify_all();
    cv.wait(lk, [this, k]() NOINST { return aborting || part_go_enter[k]; });
    part_go_enter[k] = false;
  }

  NOINST void OnFetchPartExit(int k) {
    std::unique_lock<std::mutex> lk(mu);
    if (aborting || front_expect_fail) return;
    part_at_exit[k] = true;
    cv.notify_all();
    cv.wait(lk, [this, k]() NOINST { return aborting || part_go_exit[k]; });
    part_go_exit[k] = false;
  }

  NOINST void OnHintCheckBoundary() {
    std::unique_lock<std::mutex> lk(mu);
    if (aborting || hint_stopping || !hint_step_mode) return;
    hint_at_check = true;
    cv.notify_all();
    cv.wait(lk, [this]() NOINST { return aborting || hint_stopping || hint_go_check; });
    hint_at_check = false;
    hint_go_check = false;
  }

  NOINST void OnHintLimitedExit() {
    std::unique_lock<std::mutex> lk(mu);
    if (aborting || hint_stopping || !hint_step_mode) return;
    hint_at_limited_exit = true;
    cv.notify_all();
    cv.wait(lk, [this]() NOINST { return aborting || hint_stopping || hint_go_limited_exit; });
    hint_at_limited_exit = false;
    hint_go_limited_exit = false;
  }

  NOINST void OnDequePushBackExit() {
    std::lock_guard<std::mutex> lk(mu);
    if (aborting || hint_stopping) return;
    hint_reserved_row = true;
  }

  NOINST void OnHintRowEnter() {
    std::unique_lock<std::mutex> lk(mu);
    if (aborting) return;
    if (hint_stopping) {
      hint_ignored_stop = true;
      cv.notify_all();
      return;
    }
    if (!hint_step_mode) return;
    hint_at_hintrow_enter = true;
    cv.notify_all();
    cv.wait(lk, [this]() NOINST { return aborting || hint_stopping || hint_go_hintrow_enter; });
    hint_at_hintrow_enter = false;
    hint_go_hintrow_enter = false;
  }

  NOINST void OnHintMadvise() {
    std::lock_guard<std::mutex> lk(mu);
    if (aborting || hint_stopping) return;
    if (table_ptr && table_ptr->gathers_.load(std::memory_order_acquire) > 0) {
      real_conflict = true;
    }
    ++real_out;
  }

  NOINST void OnDrainOneSentEnter() {
    std::unique_lock<std::mutex> lk(mu);
    if (aborting) return;
    if (hint_stopping) {
      hint_ignored_stop = true;
      cv.notify_all();
      return;
    }
    if (!hint_step_mode) return;
    hint_saw_pop_front = false;
    hint_at_drain_enter = true;
    cv.notify_all();
    cv.wait(lk, [this]() NOINST { return aborting || hint_stopping || hint_go_drain_enter; });
    hint_at_drain_enter = false;
    hint_go_drain_enter = false;
    if (!aborting && !hint_stopping && table_ptr && table_ptr->gathers_.load(std::memory_order_acquire) > 0) {
      real_conflict = true;
    }
  }

  NOINST void OnHintRaiseToExit() {
    std::lock_guard<std::mutex> lk(mu);
    if (aborting || hint_stopping) return;
    if (hint_reserved_row) {
      ++real_sent;
      hint_reserved_row = false;
    }
  }

  NOINST void OnDequePopFrontExit() {
    std::lock_guard<std::mutex> lk(mu);
    if (aborting || hint_stopping) return;
    hint_saw_pop_front = true;
    --real_sent;
    --real_out;
  }

  NOINST void OnDequeClearEnter() {
    std::lock_guard<std::mutex> lk(mu);
    if (aborting || hint_stopping) return;
    real_sent = 0;
    cv.notify_all();
  }

  NOINST void OnHintLoopExit() {
    std::lock_guard<std::mutex> lk(mu);
    hint_loop_exited = true;
    cv.notify_all();
  }

  NOINST void OnCvWait(const void* cv_addr) {
    std::lock_guard<std::mutex> lk(mu);
    if (aborting) return;
    if (tls_role == ThreadRole::Hint && cv_addr == pause_cv) {
      hint_at_pause_wait = true;
      cv.notify_all();
    } else if (tls_role == ThreadRole::Hint && cv_addr == hint_wake_cv) {
      hint_idle_waiting = true;
      cv.notify_all();
    } else if (tls_role == ThreadRole::Front && cv_addr == pool_done_cv) {
      front_waiting_pool_done = true;
      cv.notify_all();
    } else if (tls_role == ThreadRole::Drainer && cv_addr == front_finished_cv) {
      drainer_waiting_finished = true;
      cv.notify_all();
    } else if (tls_role == ThreadRole::DirectCaller && cv_addr == direct_done_cv) {
      direct_waiting_done = true;
      cv.notify_all();
    }
  }
};

}  // namespace

extern "C" NOINST void __cyg_profile_func_enter(void* fn, void*) {
  if (tls_in_hook) return;
  TraceController* ctrl = LoadCtrl();
  if (!ctrl) return;
  HookGuard guard;
  const HookKind kind = LookupHook(fn);
  if (kind == HookKind::None) return;
  if (kind == HookKind::FrontLoop) {
    tls_role = ThreadRole::Front;
    return;
  }
  if (kind == HookKind::GatherPoolLoop) {
    tls_role = ThreadRole::Worker;
    return;
  }
  if (kind == HookKind::HintLoop) {
    tls_role = ThreadRole::Hint;
    return;
  }
  if (tls_role == ThreadRole::Front) {
    if (kind == HookKind::Gather) ctrl->OnGatherEnter();
    else if (kind == HookKind::FetchPart) ctrl->OnFetchPartEnter(0);
  } else if (tls_role == ThreadRole::Worker) {
    if (kind == HookKind::FetchPart) ctrl->OnFetchPartEnter(1);
  } else if (tls_role == ThreadRole::Hint) {
    if (kind == HookKind::HintLimited) {
      tls_in_hint_limited = true;
    } else if (kind == HookKind::UniqueLockCtor && tls_in_hint_limited) {
      ctrl->OnHintCheckBoundary();
    } else if (kind == HookKind::HintRow) {
      tls_in_hintrow = true;
      ctrl->OnHintRowEnter();
    } else if (kind == HookKind::DrainOneSent) {
      ctrl->OnDrainOneSentEnter();
    } else if (kind == HookKind::DequeClear) {
      ctrl->OnDequeClearEnter();
    }
  }
}

extern "C" NOINST void __cyg_profile_func_exit(void* fn, void*) {
  if (tls_in_hook) return;
  TraceController* ctrl = LoadCtrl();
  if (!ctrl) return;
  HookGuard guard;
  const HookKind kind = LookupHook(fn);
  if (kind == HookKind::None) return;
  if (kind == HookKind::FrontLoop || kind == HookKind::GatherPoolLoop || kind == HookKind::HintLoop) {
    if (kind == HookKind::HintLoop) ctrl->OnHintLoopExit();
    tls_role = ThreadRole::Other;
    return;
  }
  if (tls_role == ThreadRole::Front) {
    if (kind == HookKind::Gather) ctrl->OnGatherExit();
    else if (kind == HookKind::FetchPart) ctrl->OnFetchPartExit(0);
  } else if (tls_role == ThreadRole::Worker) {
    if (kind == HookKind::FetchPart) ctrl->OnFetchPartExit(1);
  } else if (tls_role == ThreadRole::Hint) {
    if (kind == HookKind::HintRow) tls_in_hintrow = false;
    else if (kind == HookKind::HintLimited) {
      tls_in_hint_limited = false;
      ctrl->OnHintLimitedExit();
    } else if (kind == HookKind::DequePushBack && tls_in_hint_limited) {
      ctrl->OnDequePushBackExit();
    } else if (kind == HookKind::RaiseTo && tls_in_hint_limited) {
      ctrl->OnHintRaiseToExit();
    } else if (kind == HookKind::DequePopFront) {
      ctrl->OnDequePopFrontExit();
    }
  }
}

extern "C" NOINST int madvise(void* addr, size_t len, int advice) noexcept {
  static const auto real =
      reinterpret_cast<int (*)(void*, size_t, int)>(::dlsym(RTLD_NEXT, "madvise"));
  if (!tls_in_hook && tls_role == ThreadRole::Hint && tls_in_hintrow && advice == MADV_WILLNEED) {
    if (TraceController* ctrl = LoadCtrl()) {
      HookGuard guard;
      ctrl->OnHintMadvise();
    }
  }
  return real(addr, len, advice);
}

extern "C" NOINST void __cxa_end_catch() {
  static const auto real = reinterpret_cast<void (*)()>(::dlsym(RTLD_NEXT, "__cxa_end_catch"));
  real();
  if (!tls_in_hook && tls_role == ThreadRole::Front) {
    if (TraceController* ctrl = LoadCtrl()) {
      HookGuard guard;
      ctrl->OnFrontCatchEnd();
    }
  }
}

extern "C" NOINST void _ZNSt18condition_variable4waitERSt11unique_lockISt5mutexE(void* cv_obj, void* lk) {
  static const auto real = reinterpret_cast<void (*)(void*, void*)>(
      ::dlsym(RTLD_NEXT, "_ZNSt18condition_variable4waitERSt11unique_lockISt5mutexE"));
  if (!tls_in_hook && tls_role != ThreadRole::Other) {
    if (TraceController* ctrl = LoadCtrl()) {
      HookGuard guard;
      ctrl->OnCvWait(cv_obj);
    }
  }
  real(cv_obj, lk);
}

namespace {

// Consumer thread running the real UmaWaitPoll with step-by-step gates.
struct GpuConsumer {
  std::mutex mu;
  std::condition_variable cv;
  std::thread thr;
  bool aborting = false;
  bool at_seq = false;
  bool go_seq = false;
  bool at_err = false;
  bool go_err = false;
  bool at_cas = false;
  bool go_cas = false;
  bool done = false;
  uint32_t observed_seq = 0;
  uint32_t poll_result = 0;
  bool cas_raced = false;

  NOINST void Start(uint32_t* ready_ptr, uint32_t* err_ptr, uint32_t target) {
    Stop();
    {
      std::lock_guard<std::mutex> lk(mu);
      aborting = false;
      at_seq = go_seq = at_err = go_err = at_cas = go_cas = done = false;
      observed_seq = 0;
      poll_result = 0;
      cas_raced = false;
    }
    thr = std::thread([this, ready_ptr, err_ptr, target]() NOINST {
      auto load_seq = [this, ready_ptr]() NOINST -> uint32_t {
        {
          std::unique_lock<std::mutex> lk(mu);
          at_seq = true;
          cv.notify_all();
          cv.wait(lk, [this]() NOINST { return aborting || go_seq; });
          at_seq = false;
          go_seq = false;
          if (aborting) return 0u;
        }
        const uint32_t s = std::atomic_ref<uint32_t>(*ready_ptr).load(std::memory_order_acquire);
        std::lock_guard<std::mutex> lk(mu);
        observed_seq = s;
        return s;
      };
      auto load_err = [this, err_ptr]() NOINST -> uint32_t {
        {
          std::unique_lock<std::mutex> lk(mu);
          at_err = true;
          cv.notify_all();
          cv.wait(lk, [this]() NOINST { return aborting || go_err; });
          at_err = false;
          go_err = false;
          if (aborting) return kUmaErrTimeout;
        }
        return std::atomic_ref<uint32_t>(*err_ptr).load(std::memory_order_acquire);
      };
      auto cas_err = [this, err_ptr](uint32_t& expected, uint32_t desired) NOINST -> bool {
        {
          std::unique_lock<std::mutex> lk(mu);
          at_cas = true;
          cv.notify_all();
          cv.wait(lk, [this]() NOINST { return aborting || go_cas; });
          at_cas = false;
          go_cas = false;
          if (aborting) return false;
        }
        const bool ok = std::atomic_ref<uint32_t>(*err_ptr).compare_exchange_strong(
            expected, desired, std::memory_order_acq_rel, std::memory_order_acquire);
        if (!ok && expected == kUmaErrProducer) {
          std::lock_guard<std::mutex> lk(mu);
          cas_raced = true;
        }
        return ok;
      };
      auto on_spin = []() NOINST {};
      const uint32_t res = UmaWaitPoll(load_seq, load_err, cas_err, target, 1u, on_spin);
      std::lock_guard<std::mutex> lk(mu);
      poll_result = res;
      done = true;
      cv.notify_all();
    });
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [this]() NOINST { return at_seq || done; });
  }

  NOINST void Stop() {
    if (!thr.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      aborting = true;
      go_seq = go_err = go_cas = true;
    }
    cv.notify_all();
    thr.join();
  }

  NOINST ~GpuConsumer() { Stop(); }
};

// Direct GatherPool::Run(callback) harness for pool != "off" traces (post-PR #589 join-on-throw).
struct DirectPoolRunner {
  TraceController ctrl;
  std::unique_ptr<GatherPool> pool;
  std::thread caller_thr;
  std::mutex mu;
  std::condition_variable cv;
  bool caller_entered = false;
  bool worker_entered = false;
  bool go_caller_throw = false;
  bool go_worker_run = false;
  bool worker_finished = false;
  std::atomic<bool> caller_alive{true};
  std::atomic<bool> worker_saw_expired{false};
  std::function<void(int)> callback;
  std::string state = "new";

  NOINST DirectPoolRunner() : pool(std::make_unique<GatherPool>(1)) {
    ctrl.direct_done_cv = &pool->done_;
    StoreCtrl(&ctrl);
  }

  NOINST void Step(const StepRow& row, LiveCounts& counts) {
    if (row.action == "init" || row.action == "idle") {
      CheckState(row);
      return;
    }
    if (row.action == "runPool") {
      callback = [this](int part) NOINST {
        if (part == 0) {
          std::unique_lock<std::mutex> lk(mu);
          caller_entered = true;
          cv.notify_all();
          cv.wait(lk, [this]() NOINST { return go_caller_throw; });
          throw std::runtime_error("direct_pool_part0_throw");
        }
        {
          std::unique_lock<std::mutex> lk(mu);
          worker_entered = true;
          cv.notify_all();
          cv.wait(lk, [this]() NOINST { return go_worker_run; });
        }
        if (!caller_alive.load(std::memory_order_acquire)) {
          worker_saw_expired.store(true, std::memory_order_release);
        }
        std::lock_guard<std::mutex> lk(mu);
        worker_finished = true;
        cv.notify_all();
      };
      caller_thr = std::thread([this]() NOINST {
        tls_role = ThreadRole::DirectCaller;
        try {
          pool->Run(callback);
        } catch (const std::runtime_error&) {
          caller_alive.store(false, std::memory_order_release);
          std::lock_guard<std::mutex> lk(ctrl.mu);
          ctrl.direct_caught = true;
          ctrl.cv.notify_all();
        }
        tls_role = ThreadRole::Other;
      });
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [this]() NOINST { return caller_entered && worker_entered; });
      state = "pending";
      CheckState(row);
      return;
    }
    if (row.action == "throwCaller") {
      bool was_worker_done = false;
      {
        std::lock_guard<std::mutex> lk(mu);
        was_worker_done = worker_finished;
        go_caller_throw = true;
      }
      cv.notify_all();
      if (was_worker_done) {
        std::unique_lock<std::mutex> clk(ctrl.mu);
        ctrl.cv.wait(clk, [this]() NOINST { return ctrl.direct_caught; });
        state = "returned";
      } else {
        bool waited_done = false;
        bool caught_early = false;
        {
          std::unique_lock<std::mutex> clk(ctrl.mu);
          ctrl.cv.wait(clk, [this]() NOINST { return ctrl.direct_waiting_done || ctrl.direct_caught; });
          waited_done = ctrl.direct_waiting_done;
          caught_early = ctrl.direct_caught;
        }
        int pending = 0;
        {
          std::lock_guard<std::mutex> plk(pool->mu_);
          pending = pool->pending_;
        }
        if (caught_early) {
          state = "escaped";
        } else if (waited_done && pending > 0) {
          state = "waiting";
        } else {
          FailMismatch(row.label, row.step, row.action, "unexpected GatherPool wait state after throw");
        }
      }
      CheckState(row);
      return;
    }
    if (row.action == "invokeWorker") {
      const bool was_waiting = (state == "waiting");
      const bool was_escaped = (state == "escaped");
      {
        std::lock_guard<std::mutex> lk(mu);
        go_worker_run = true;
      }
      cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this]() NOINST { return worker_finished; });
      }
      if (was_waiting) {
        // Do not wait on pool->done_ here: GatherPool::Loop calls done_.notify_one(),
        // so caller_thr must be the sole waiter on pool->done_.
        std::unique_lock<std::mutex> clk(ctrl.mu);
        ctrl.cv.wait(clk, [this]() NOINST { return ctrl.direct_caught; });
        if (worker_saw_expired.load(std::memory_order_acquire)) {
          FailMismatch(row.label, row.step, row.action, "worker observed expired caller frame after join-on-throw");
        }
        state = "returned";
        ++counts.pool_joined;
      } else {
        {
          std::unique_lock<std::mutex> plk(pool->mu_);
          pool->done_.wait(plk, [this]() NOINST { return pool->pending_ == 0; });
        }
        state = was_escaped ? "expired" : "workerDone";
      }
      CheckState(row);
      return;
    }
    FailMismatch(row.label, row.step, row.action, "unexpected action in direct pool mode");
  }

  NOINST void CheckState(const StepRow& row) const {
    if (state != row.pool) {
      FailMismatch(row.label, row.step, row.action, "pool=" + state + " want=" + row.pool);
    }
  }

  NOINST ~DirectPoolRunner() {
    {
      std::lock_guard<std::mutex> lk(mu);
      go_caller_throw = true;
      go_worker_run = true;
    }
    cv.notify_all();
    if (caller_thr.joinable()) caller_thr.join();
    StoreCtrl(nullptr);
    pool.reset();
  }
};

struct RingSlotStorage {
  std::vector<uint8_t> slots[kSlots];
  alignas(4) uint32_t ready[kSlots] = {0u, 0u};
  alignas(4) uint32_t error_flag = 0u;
  UmaRingState state{UmaRingConfig{kSlots, kGatherRows * kRowBytes}};
  GpuConsumer consumer;

  NOINST RingSlotStorage() {
    for (int s = 0; s < kSlots; ++s) slots[s].assign(kGatherRows * kRowBytes, 0u);
    state.SetNextSeqForTest(0xFFFFFFFFu);
    std::atomic_ref<uint32_t>(ready[0]).store(static_cast<uint32_t>(int32_t(-3)), std::memory_order_relaxed);
    std::atomic_ref<uint32_t>(ready[1]).store(static_cast<uint32_t>(int32_t(-2)), std::memory_order_relaxed);
    state.MarkPublished(0, static_cast<uint32_t>(int32_t(-3)));
    state.MarkPublished(1, static_cast<uint32_t>(int32_t(-2)));
  }
};

struct FullSubsystemRunner {
  const std::string& file_path;
  const std::vector<uint8_t>& file_bytes;
  TraceController ctrl;
  std::shared_ptr<PleHostTable> table;
  std::unique_ptr<std::vector<int64_t>> ple_host_rows;
  std::unique_ptr<RingSlotStorage> ring;
  std::unique_ptr<PleDrainGuard> drain_guard;

  // Mirrored local control variables verified against real objects every step.
  int old_events = kSlots;
  int cur_slot = -1;
  uint32_t cur_seq = 0;
  int jobs_started = 0;
  int parts_mask = 0;
  std::string duplicate = "none";
  std::string closing = "open";
  std::string gpu_pc = "off";
  uint32_t gpu_result = 0u;
  int32_t gpu_sample = -3;
  bool gpu_raced = false;
  int hint_batch = 0;
  int hint_left = 0;
  std::string hint_pc = "idle";
  bool counted_conflict = false;
  bool counted_overlimit = false;

  NOINST FullSubsystemRunner(const std::string& path, const std::vector<uint8_t>& bytes)
      : file_path(path), file_bytes(bytes) {
    table = std::make_shared<PleHostTable>(file_path, kRowBytes, std::vector<PleSegment>{{0, kTotalRows, 0, 0}});
    table->SetFetch(2, 2);
    ctrl.table_ptr = table.get();
    ctrl.pause_cv = &table->pause_cv_;
    ctrl.hint_wake_cv = &table->hint_wake_;
    ctrl.front_finished_cv = &table->front_finished_;
    ctrl.hint_step_mode = true;
    // Publish controller before spawning GatherPool workers so Loop() sets tls_role = Worker.
    StoreCtrl(&ctrl);
    table->pool_ = std::make_unique<GatherPool>(1);
    {
      std::lock_guard<std::mutex> lk(ctrl.mu);
      ctrl.pool_done_cv = &table->pool_->done_;
    }
    ple_host_rows = std::make_unique<std::vector<int64_t>>(kGatherRows, 0);
    for (size_t i = 0; i < kGatherRows; ++i) (*ple_host_rows)[i] = static_cast<int64_t>(i);
    ring = std::make_unique<RingSlotStorage>();
    drain_guard = std::make_unique<PleDrainGuard>(&table);
  }

  NOINST ~FullSubsystemRunner() {
    ctrl.ReleaseAllForAbort();
    if (ring) ring->consumer.Stop();
    drain_guard.reset();
    if (table) {
      {
        std::lock_guard<std::mutex> lk(table->front_mu_);
        table->front_stop_ = true;
      }
      table->front_wake_.notify_all();
      if (table->front_.joinable()) table->front_.join();
      table->StopHints();
      if (table->hint_.joinable()) table->hint_.join();
      table.reset();
    }
    StoreCtrl(nullptr);
    ring.reset();
    ple_host_rows.reset();
  }

  NOINST void CheckWrapSafe(const StepRow& row) const {
    if (jobs_started != 2) return;
    for (int32_t a = -3; a <= 0; ++a) {
      for (int32_t b = -3; b <= 0; ++b) {
        const bool got = UmaSeqReached(static_cast<uint32_t>(a), static_cast<uint32_t>(b));
        if (got != (a >= b)) {
          FailMismatch(row.label, row.step, row.action,
                       "UmaSeqReached(" + std::to_string(a) + "," + std::to_string(b) + ") mismatch");
        }
      }
    }
  }

  NOINST void VerifyState(const StepRow& row, LiveCounts& counts) {
    if (jobs_started != row.f_jobs) {
      FailMismatch(row.label, row.step, row.action, "jobs mismatch");
    }
    if (parts_mask != row.f_parts_mask) {
      FailMismatch(row.label, row.step, row.action, "parts_mask mismatch");
    }
    if (closing != row.f_closing) {
      FailMismatch(row.label, row.step, row.action, "closing=" + closing + " want=" + row.f_closing);
    }
    if (duplicate != row.f_duplicate) {
      FailMismatch(row.label, row.step, row.action, "duplicate=" + duplicate + " want=" + row.f_duplicate);
    }
    if (gpu_pc != row.g_pc) {
      FailMismatch(row.label, row.step, row.action, "g.pc=" + gpu_pc + " want=" + row.g_pc);
    }
    if (old_events != row.g_old) {
      FailMismatch(row.label, row.step, row.action, "g.old mismatch");
    }
    if (ring) {
      const int32_t r0 = static_cast<int32_t>(std::atomic_ref<uint32_t>(ring->ready[0]).load(std::memory_order_acquire));
      const int32_t r1 = static_cast<int32_t>(std::atomic_ref<uint32_t>(ring->ready[1]).load(std::memory_order_acquire));
      if (r0 != row.ready0 || r1 != row.ready1) {
        FailMismatch(row.label, row.step, row.action,
                     "ready=(" + std::to_string(r0) + "," + std::to_string(r1) + ") want=(" +
                         std::to_string(row.ready0) + "," + std::to_string(row.ready1) + ")");
      }
      const std::string err_s = ErrName(std::atomic_ref<uint32_t>(ring->error_flag).load(std::memory_order_acquire));
      if (err_s != row.g_err) {
        FailMismatch(row.label, row.step, row.action, "g.err=" + err_s + " want=" + row.g_err);
      }
    }
    if (gpu_sample != row.g_sample) {
      FailMismatch(row.label, row.step, row.action, "g.sample mismatch");
    }
    if (ErrName(gpu_result) != row.g_result) {
      FailMismatch(row.label, row.step, row.action, "g.result=" + ErrName(gpu_result) + " want=" + row.g_result);
    }
    if (static_cast<int>(gpu_raced) != row.g_raced) {
      FailMismatch(row.label, row.step, row.action, "g.raced mismatch");
    }
    if (table) {
      const bool expect_paused = (row.f_pc == "parts");
      const int gval = table->gathers_.load(std::memory_order_acquire);
      if ((gval > 0) != expect_paused) {
        FailMismatch(row.label, row.step, row.action,
                     "gathers_=" + std::to_string(gval) + " expect_paused=" + std::to_string(expect_paused));
      }
    }
    {
      std::lock_guard<std::mutex> lk(ctrl.mu);
      if (hint_pc != row.h_pc || hint_batch != row.h_batch || hint_left != row.h_left) {
        FailMismatch(row.label, row.step, row.action, "h.pc/batch/left mismatch");
      }
      if (ctrl.real_sent != row.h_sent) {
        FailMismatch(row.label, row.step, row.action,
                     "h.sent=" + std::to_string(ctrl.real_sent) + " want=" + std::to_string(row.h_sent));
      }
      if (ctrl.real_out != row.h_out) {
        FailMismatch(row.label, row.step, row.action,
                     "h.out=" + std::to_string(ctrl.real_out) + " want=" + std::to_string(row.h_out));
      }
      if (static_cast<int>(ctrl.real_conflict) != row.h_conflict) {
        FailMismatch(row.label, row.step, row.action,
                     "h.conflict=" + std::to_string(ctrl.real_conflict) + " want=" + std::to_string(row.h_conflict));
      }
      if (ctrl.real_conflict && !counted_conflict) {
        counted_conflict = true;
        ++counts.pause_conflicts;
      }
      if (ctrl.real_out > 2 && !counted_overlimit) {
        counted_overlimit = true;
        ++counts.clear_overlimit;
      }
    }
    CheckWrapSafe(row);
  }

  NOINST void Step(const StepRow& row, LiveCounts& counts) {
    const std::string& act = row.action;
    if (act == "init" || act == "idle") {
      VerifyState(row, counts);
      return;
    }
    if (act == "priorConsumed") {
      --old_events;
    } else if (act == "start") {
      int s = -1;
      uint32_t q = 0;
      const UmaRingStatus st = ring->state.AcquireNext(kGatherRows * kRowBytes, &s, &q);
      if (st != UmaRingStatus::kOk) {
        FailMismatch(row.label, row.step, act, "UmaRingState::AcquireNext failed");
      }
      cur_slot = s;
      cur_seq = q;
      ++jobs_started;
      duplicate = "none";
      gpu_pc = "off";
      for (size_t i = 0; i < kGatherRows; ++i) (*ple_host_rows)[i] = static_cast<int64_t>(i);
      ctrl.ResetFrontForJob();
      table->Start(ple_host_rows->data(), ple_host_rows->size(), ring->slots[cur_slot].data(),
                   &ring->ready[cur_slot], cur_seq, &ring->error_flag);
      std::unique_lock<std::mutex> lk(ctrl.mu);
      ctrl.cv.wait(lk, [this]() NOINST { return ctrl.front_at_gather_enter; });
    } else if (act == "tryAgain") {
      bool refused = false;
      try {
        table->Start(ple_host_rows->data(), 1, ring->slots[cur_slot].data());
      } catch (const std::logic_error&) {
        refused = true;
      }
      duplicate = refused ? "refused" : "accepted";
    } else if (act == "enterParts") {
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        ctrl.front_expect_fail = false;
        ctrl.front_at_gather_enter = false;
        ctrl.front_go_gather_enter = true;
      }
      ctrl.cv.notify_all();
      std::unique_lock<std::mutex> lk(ctrl.mu);
      ctrl.cv.wait(lk, [this]() NOINST { return ctrl.part_at_enter[0] && ctrl.part_at_enter[1]; });
      parts_mask = 3;
    } else if (act == "copyPart") {
      const int k = row.part_pick;
      if (k != 0 && k != 1) FailMismatch(row.label, row.step, act, "invalid part pick");
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        ctrl.part_at_enter[k] = false;
        ctrl.part_go_enter[k] = true;
      }
      ctrl.cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(ctrl.mu);
        ctrl.cv.wait(lk, [this, k]() NOINST { return ctrl.part_at_exit[k]; });
      }
      // Verify copied bytes for this half match the backing checkpoint bytes.
      const size_t begin = kGatherRows * static_cast<size_t>(k) / 2;
      const size_t end = kGatherRows * static_cast<size_t>(k + 1) / 2;
      const size_t off = begin * kRowBytes;
      const size_t bytes = (end - begin) * kRowBytes;
      if (std::memcmp(ring->slots[cur_slot].data() + off, file_bytes.data() + off, bytes) != 0) {
        FailMismatch(row.label, row.step, act, "gathered bytes do not match backing file");
      }
      parts_mask &= ~(1 << k);
    } else if (act == "leaveParts") {
      // Release part 0 first to prove GatherPool::Run waits on done_.wait while part 1 is still active.
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        ctrl.part_at_exit[0] = false;
        ctrl.part_go_exit[0] = true;
      }
      ctrl.cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(ctrl.mu);
        ctrl.cv.wait(lk, [this]() NOINST { return ctrl.front_waiting_pool_done || ctrl.front_at_gather_exit; });
        const bool escaped = ctrl.front_at_gather_exit && !ctrl.front_waiting_pool_done;
        ctrl.part_at_exit[1] = false;
        ctrl.part_go_exit[1] = true;
        ctrl.cv.notify_all();
        if (escaped) {
          FailMismatch(row.label, row.step, act, "GatherPool::Run returned without waiting for part 1");
        }
        ctrl.cv.wait(lk, [this]() NOINST { return ctrl.front_at_gather_exit; });
      }
    } else if (act == "failRows") {
      (*ple_host_rows)[0] = -1;
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        ctrl.front_expect_fail = true;
        ctrl.front_at_gather_enter = false;
        ctrl.front_go_gather_enter = true;
      }
      ctrl.cv.notify_all();
      std::unique_lock<std::mutex> lk(ctrl.mu);
      ctrl.cv.wait(lk, [this]() NOINST { return ctrl.front_at_catch_end || ctrl.front_unexpected_parts; });
      if (ctrl.front_unexpected_parts) {
        FailMismatch(row.label, row.step, act, "Gather did not reject invalid row index");
      }
    } else if (act == "publish") {
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        if (ctrl.front_at_gather_exit) {
          ctrl.front_at_gather_exit = false;
          ctrl.front_go_gather_exit = true;
        }
        if (ctrl.front_at_catch_end) {
          ctrl.front_at_catch_end = false;
          ctrl.front_go_catch_end = true;
        }
      }
      ctrl.cv.notify_all();
      {
        std::unique_lock<std::mutex> flk(table->front_mu_);
        table->front_finished_.wait(flk, [this]() NOINST { return table->front_done_; });
      }
      ring->state.MarkPublished(cur_slot, cur_seq);
    } else if (act == "enqueue") {
      const uint32_t err = std::atomic_ref<uint32_t>(ring->error_flag).load(std::memory_order_acquire);
      if (err != 0u) {
        ring->state.MarkError(err);
        int ds = -1;
        uint32_t dq = 0;
        if (ring->state.AcquireNext(1, &ds, &dq) != UmaRingStatus::kError) {
          FailMismatch(row.label, row.step, act, "UmaRingState::AcquireNext did not fail closed after MarkError");
        }
        gpu_pc = "rejected";
      } else {
        ring->consumer.Start(&ring->ready[cur_slot], &ring->error_flag, cur_seq);
        gpu_pc = "queued";
      }
    } else if (act == "loadSeq") {
      {
        std::lock_guard<std::mutex> lk(ring->consumer.mu);
        ring->consumer.go_seq = true;
      }
      ring->consumer.cv.notify_all();
      std::unique_lock<std::mutex> lk(ring->consumer.mu);
      ring->consumer.cv.wait(lk, [this]() NOINST { return ring->consumer.at_err || ring->consumer.done; });
      gpu_sample = static_cast<int32_t>(ring->consumer.observed_seq);
      gpu_pc = "sampled";
    } else if (act == "loadError") {
      {
        std::lock_guard<std::mutex> lk(ring->consumer.mu);
        ring->consumer.go_err = true;
      }
      ring->consumer.cv.notify_all();
      std::unique_lock<std::mutex> lk(ring->consumer.mu);
      ring->consumer.cv.wait(lk, [this]() NOINST { return ring->consumer.at_cas || ring->consumer.done; });
      if (ring->consumer.at_cas) {
        gpu_pc = "cas";
        gpu_result = 0u;
      } else {
        gpu_result = ring->consumer.poll_result;
        gpu_pc = (gpu_result != 0u) ? "trap" : "read";
      }
    } else if (act == "timeoutCas") {
      {
        std::lock_guard<std::mutex> lk(ring->consumer.mu);
        ring->consumer.go_cas = true;
      }
      ring->consumer.cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(ring->consumer.mu);
        ring->consumer.cv.wait(lk, [this]() NOINST { return ring->consumer.done; });
        gpu_result = ring->consumer.poll_result;
        gpu_raced = ring->consumer.cas_raced;
      }
      ring->consumer.Stop();
      gpu_pc = (gpu_result != 0u) ? "trap" : "read";
    } else if (act == "consume") {
      ring->consumer.Stop();
      const size_t bytes = kGatherRows * kRowBytes;
      if (std::memcmp(ring->slots[cur_slot].data(), file_bytes.data(), bytes) != 0) {
        FailMismatch(row.label, row.step, act, "GPU consumer read corrupt slot bytes");
      }
      gpu_pc = "consumed";
    } else if (act == "finish") {
      if (closing == "guard") {
        drain_guard.reset();
      } else {
        try {
          table->Wait();
        } catch (const std::out_of_range&) {
          // Expected when failRows threw inside Gather (engine.hip:3898).
        }
      }
      std::lock_guard<std::mutex> flk(table->front_mu_);
      if (table->front_job_) {
        FailMismatch(row.label, row.step, act, "front_job_ stayed true after Wait/Drain");
      }
    } else if (act == "shutdown") {
      closing = "guard";
    } else if (act == "freeRows") {
      drain_guard.reset();
      {
        std::lock_guard<std::mutex> flk(table->front_mu_);
        if (table->front_job_ || table->front_running_) {
          FailMismatch(row.label, row.step, act, "front still active before freeing ple_host_rows_");
        }
      }
      ple_host_rows.reset();
      closing = "rows";
    } else if (act == "freeRing") {
      ring->consumer.Stop();
      ring.reset();
      closing = "ring";
    } else if (act == "stopHint") {
      {
        std::lock_guard<std::mutex> lk(table->front_mu_);
        table->front_stop_ = true;
      }
      table->front_wake_.notify_all();
      if (table->front_.joinable()) table->front_.join();
      table->StopHints();
      closing = "stop";
    } else if (act == "joinHint") {
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        ctrl.hint_stopping = true;
        ctrl.hint_go_check = true;
        ctrl.hint_go_limited_exit = true;
        ctrl.hint_go_hintrow_enter = true;
        ctrl.hint_go_drain_enter = true;
      }
      ctrl.cv.notify_all();
      if (table->hint_.joinable()) table->hint_.join();
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        if (ctrl.hint_ignored_stop) {
          FailMismatch(row.label, row.step, act, "HintLimited ignored hint_stop_");
        }
      }
      closing = "hint";
    } else if (act == "joinPool") {
      table.reset();
      closing = "joined";
    } else if (act == "hint") {
      ++hint_batch;
      hint_left = 2;
      const int64_t r0 = static_cast<int64_t>(hint_batch * 2);
      const int64_t r1 = r0 + 1;
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        ctrl.hint_idle_waiting = false;
      }
      table->Hint({r0, r1});
      if (hint_pc == "boundary") {
        {
          std::lock_guard<std::mutex> lk(ctrl.mu);
          ctrl.hint_go_limited_exit = true;
        }
        ctrl.cv.notify_all();
      }
      std::unique_lock<std::mutex> lk(ctrl.mu);
      ctrl.cv.wait(lk, [this]() NOINST { return ctrl.hint_at_check; });
      hint_pc = "check";
    } else if (act == "emptyQueue") {
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        ctrl.hint_idle_waiting = false;
        ctrl.hint_go_limited_exit = true;
      }
      ctrl.cv.notify_all();
      std::unique_lock<std::mutex> lk(ctrl.mu);
      ctrl.cv.wait(lk, [this]() NOINST { return ctrl.hint_idle_waiting || ctrl.hint_loop_exited; });
      hint_pc = "idle";
    } else if (act == "checkPause") {
      const uint64_t waits_before = table->stats_.hint_waits.load(std::memory_order_acquire);
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        if (!ctrl.hint_at_check) {
          FailMismatch(row.label, row.step, act, "hint thread not paused at check boundary");
        }
        ctrl.hint_at_pause_wait = false;
        ctrl.hint_reserved_row = false;
        ctrl.hint_go_check = true;
      }
      ctrl.cv.notify_all();
      std::unique_lock<std::mutex> lk(ctrl.mu);
      ctrl.cv.wait(lk, [this]() NOINST {
        return ctrl.hint_at_pause_wait || ctrl.hint_at_hintrow_enter || ctrl.hint_at_drain_enter;
      });
      if (ctrl.hint_at_pause_wait) {
        const uint64_t waits_after = table->stats_.hint_waits.load(std::memory_order_acquire);
        if (waits_after != waits_before + 1) {
          FailMismatch(row.label, row.step, act, "hint_waits did not increment on pause");
        }
        hint_pc = "wait";
      } else {
        const bool is_hintrow = ctrl.hint_at_hintrow_enter;
        const bool reserved = ctrl.hint_reserved_row;
        lk.unlock();
        if (table->pause_mu_.try_lock()) {
          table->pause_mu_.unlock();
          FailMismatch(row.label, row.step, act,
                       is_hintrow ? "pause_mu_ unlocked before HintRow" : "pause_mu_ unlocked before DrainOneSent");
        }
        if (is_hintrow && !reserved) {
          FailMismatch(row.label, row.step, act, "HintRow entered without prior sent.push_back");
        }
        hint_pc = "grant";
      }
    } else if (act == "wake") {
      std::unique_lock<std::mutex> lk(ctrl.mu);
      const bool woke = ctrl.cv.wait_for(lk, kWakeTimeout, [this]() NOINST { return ctrl.hint_at_check; });
      if (!woke) {
        FailMismatch(row.label, row.step, act, "HintLimited stayed blocked in pause_cv_.wait after HintPause exit");
      }
      ctrl.hint_at_pause_wait = false;
      hint_pc = "check";
    } else if (act == "drainOneSent") {
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        if (!ctrl.hint_at_drain_enter) {
          FailMismatch(row.label, row.step, act, "hint thread did not enter DrainOneSent branch");
        }
        ctrl.hint_go_drain_enter = true;
      }
      ctrl.cv.notify_all();
      std::unique_lock<std::mutex> lk(ctrl.mu);
      ctrl.cv.wait(lk, [this]() NOINST { return ctrl.hint_at_check; });
      if (!ctrl.hint_saw_pop_front) {
        FailMismatch(row.label, row.step, act, "DrainOneSent did not pop_front oldest sent row");
      }
      hint_pc = "check";
    } else if (act == "hintRow") {
      const uint64_t rows_before = table->stats_.hint_rows.load(std::memory_order_acquire);
      const bool last_in_batch = (hint_left == 1);
      {
        std::lock_guard<std::mutex> lk(ctrl.mu);
        if (!ctrl.hint_at_hintrow_enter) {
          FailMismatch(row.label, row.step, act, "hint thread did not enter HintRow branch");
        }
        ctrl.hint_go_hintrow_enter = true;
      }
      ctrl.cv.notify_all();
      std::unique_lock<std::mutex> lk(ctrl.mu);
      if (last_in_batch) {
        ctrl.cv.wait(lk, [this]() NOINST { return ctrl.hint_at_limited_exit; });
        hint_pc = "boundary";
      } else {
        ctrl.cv.wait(lk, [this]() NOINST { return ctrl.hint_at_check; });
        hint_pc = "check";
      }
      --hint_left;
      const uint64_t rows_after = table->stats_.hint_rows.load(std::memory_order_acquire);
      if (rows_after != rows_before + 1) {
        FailMismatch(row.label, row.step, act, "hint_rows did not increment on hintRow");
      }
    } else {
      FailMismatch(row.label, row.step, act, "unknown action");
    }
    VerifyState(row, counts);
  }
};

// Verify PleDrainGuard blocks while front_done_ is false and UmaRingState::MarkError preserves first error.
NOINST void RunExtraHeaderChecks(const std::string& file_path) {
  {
    UmaRingState st(UmaRingConfig{kSlots, 64});
    st.MarkError(kUmaErrProducer);
    st.MarkError(kUmaErrTimeout);
    if (st.ErrorCode() != kUmaErrProducer) {
      FailMismatch("extra", 0, "markError", "MarkError overwrote first error code");
    }
    int slot = -1;
    uint32_t seq = 0;
    if (st.AcquireNext(1, &slot, &seq) != UmaRingStatus::kError) {
      FailMismatch("extra", 1, "acquireError", "AcquireNext succeeded on poisoned ring");
    }
  }
  {
    TraceController ctrl;
    auto table = std::make_shared<PleHostTable>(file_path, kRowBytes, std::vector<PleSegment>{{0, kTotalRows, 0, 0}});
    table->SetFetch(2, 2);
    ctrl.table_ptr = table.get();
    ctrl.front_finished_cv = &table->front_finished_;
    StoreCtrl(&ctrl);
    table->pool_ = std::make_unique<GatherPool>(1);
    {
      std::lock_guard<std::mutex> lk(ctrl.mu);
      ctrl.pool_done_cv = &table->pool_->done_;
    }

    std::vector<int64_t> rows(16, 0);
    std::vector<uint8_t> out(16 * kRowBytes, 0);
    table->Start(rows.data(), rows.size(), out.data());
    {
      std::unique_lock<std::mutex> lk(ctrl.mu);
      ctrl.cv.wait(lk, [&ctrl]() NOINST { return ctrl.front_at_gather_enter; });
    }
    std::thread drainer([&table, &ctrl]() NOINST {
      tls_role = ThreadRole::Drainer;
      {
        PleDrainGuard guard(&table);
      }
      tls_role = ThreadRole::Other;
      std::lock_guard<std::mutex> lk(ctrl.mu);
      ctrl.drainer_returned = true;
      ctrl.cv.notify_all();
    });
    bool waited = false;
    {
      std::unique_lock<std::mutex> lk(ctrl.mu);
      ctrl.cv.wait(lk, [&ctrl]() NOINST { return ctrl.drainer_waiting_finished || ctrl.drainer_returned; });
      waited = ctrl.drainer_waiting_finished && !ctrl.drainer_returned;
    }
    ctrl.ReleaseAllForAbort();
    drainer.join();
    table.reset();
    StoreCtrl(nullptr);
    if (!waited) {
      FailMismatch("extra", 2, "drainGuard", "PleDrainGuard::Drain returned before front_done_");
    }
  }
  // Exercise ~PleHostTable() directly while both front_ and hint_ threads are joinable (ple_host.h:286-295).
  {
    auto table = std::make_shared<PleHostTable>(file_path, kRowBytes, std::vector<PleSegment>{{0, kTotalRows, 0, 0}});
    table->SetFetch(2, 2);
    table->Hint({0, 1, 2, 3});
    std::vector<int64_t> rows(16, 0);
    std::vector<uint8_t> out(16 * kRowBytes, 0);
    table->Start(rows.data(), rows.size(), out.data());
    table->Wait();
    if (!table->front_.joinable() || !table->hint_.joinable()) {
      FailMismatch("extra", 3, "dtorJoin", "front_ and hint_ must be joinable before ~PleHostTable()");
    }
    table.reset();
  }
  // Exercise StopHints() while HintLimited is blocked in pause_cv_.wait with an active HintPause.
  {
    TraceController ctrl;
    auto table = std::make_shared<PleHostTable>(file_path, kRowBytes, std::vector<PleSegment>{{0, kTotalRows, 0, 0}});
    table->SetFetch(2, 2);
    ctrl.table_ptr = table.get();
    ctrl.pause_cv = &table->pause_cv_;
    ctrl.hint_wake_cv = &table->hint_wake_;
    StoreCtrl(&ctrl);
    {
      PleHostTable::HintPause pause(*table);
      table->Hint({0, 1});
      {
        std::unique_lock<std::mutex> lk(ctrl.mu);
        const bool paused = ctrl.cv.wait_for(lk, kWakeTimeout, [&ctrl]() NOINST { return ctrl.hint_at_pause_wait; });
        if (!paused) {
          FailMismatch("extra", 4, "stopWhilePaused", "HintLimited did not enter pause_cv_.wait");
        }
      }
      table->StopHints();
      bool exited = false;
      {
        std::unique_lock<std::mutex> lk(ctrl.mu);
        exited = ctrl.cv.wait_for(lk, std::chrono::seconds(3), [&ctrl]() NOINST { return ctrl.hint_loop_exited; });
      }
      if (!exited) {
        FailMismatch("extra", 4, "stopWhilePaused", "StopHints did not wake HintLimited from pause_cv_.wait");
      }
    }
    table.reset();
    StoreCtrl(nullptr);
  }
}

// Verify post-PR #589 GatherPool::Run joins worker before rethrowing caller exception (ple_host.h:117-134).
NOINST int RunJoinOnThrowCheck() {
  TraceController ctrl;
  std::mutex mu;
  std::condition_variable cv;
  bool worker_ready = false;
  bool go_worker = false;
  int observed_val = 0;
  std::unique_ptr<int> captured_payload = std::make_unique<int>(0x1357);
  int* raw_payload = captured_payload.get();
  std::function<void(int)> job = [&](int part) NOINST {
    if (part == 0) {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&]() NOINST { return worker_ready; });
      throw std::runtime_error("join_on_throw_part0");
    }
    {
      std::unique_lock<std::mutex> lk(mu);
      worker_ready = true;
      cv.notify_all();
      cv.wait(lk, [&]() NOINST { return go_worker; });
    }
    observed_val = *raw_payload;
  };
  GatherPool pool(1);
  ctrl.direct_done_cv = &pool.done_;
  StoreCtrl(&ctrl);
  std::thread releaser([&]() NOINST {
    {
      std::unique_lock<std::mutex> clk(ctrl.mu);
      ctrl.cv.wait(clk, [&]() NOINST { return ctrl.direct_waiting_done || ctrl.direct_caught; });
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      go_worker = true;
    }
    cv.notify_all();
  });
  bool caught = false;
  tls_role = ThreadRole::DirectCaller;
  try {
    pool.Run(job);
  } catch (const std::runtime_error&) {
    caught = true;
    captured_payload.reset();
    std::lock_guard<std::mutex> clk(ctrl.mu);
    ctrl.direct_caught = true;
    ctrl.cv.notify_all();
  }
  tls_role = ThreadRole::Other;
  releaser.join();
  StoreCtrl(nullptr);
  if (!caught || !ctrl.direct_waiting_done || observed_val != 0x1357) {
    std::fprintf(stderr, "FAIL join_on_throw: caught=%d waited=%d observed=0x%x\n",
                 int(caught), int(ctrl.direct_waiting_done), observed_val);
    return 1;
  }
  std::printf("PASS join_on_throw: GatherPool::Run joined worker before unwinding (payload=0x%x)\n", observed_val);
  return 0;
}

NOINST bool ParseRow(const std::string& line, StepRow& out) {
  std::istringstream in(line);
  return bool(in >> out.label >> out.step >> out.action >> out.part_pick >> out.f_pc >> out.f_jobs >>
              out.f_parts_mask >> out.f_closing >> out.f_duplicate >> out.g_pc >> out.g_old >> out.ready0 >>
              out.ready1 >> out.g_sample >> out.g_err >> out.g_result >> out.g_raced >> out.h_pc >> out.h_batch >>
              out.h_left >> out.h_sent >> out.h_out >> out.h_conflict >> out.pool);
}

}  // namespace

NOINST int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--verify-join-on-throw") {
    return RunJoinOnThrowCheck();
  }
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <scratch-dir> | --verify-join-on-throw\n", argv[0]);
    return 2;
  }
  const std::string file_path = std::string(argv[1]) + "/ple_backing.bin";
  std::vector<uint8_t> file_bytes(static_cast<size_t>(kTotalRows) * kRowBytes);
  for (size_t i = 0; i < file_bytes.size(); ++i) {
    file_bytes[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
  }
  {
    const int fd = ::open(file_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
      std::fprintf(stderr, "cannot create backing file %s\n", file_path.c_str());
      return 2;
    }
    const ssize_t wrote = ::write(fd, file_bytes.data(), file_bytes.size());
    ::close(fd);
    if (wrote != static_cast<ssize_t>(file_bytes.size())) {
      std::fprintf(stderr, "short write to backing file %s\n", file_path.c_str());
      return 2;
    }
  }

  LiveCounts counts;
  std::unique_ptr<DirectPoolRunner> direct;
  std::unique_ptr<FullSubsystemRunner> full;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    StepRow row;
    if (!ParseRow(line, row)) {
      std::fprintf(stderr, "bad wire line: %s\n", line.c_str());
      return 2;
    }
    if (row.step == 0) {
      direct.reset();
      full.reset();
      ++counts.traces;
      if (row.pool != "off") direct = std::make_unique<DirectPoolRunner>();
      else full = std::make_unique<FullSubsystemRunner>(file_path, file_bytes);
    }
    if (direct) direct->Step(row, counts);
    else full->Step(row, counts);
    ++counts.states;
  }
  direct.reset();
  full.reset();

  RunExtraHeaderChecks(file_path);
  ::unlink(file_path.c_str());

  std::printf("PASS traces=%d states=%d live_repro(pool_joined=%d pause_conflicts=%d clear_overlimit=%d)\n",
              counts.traces, counts.states, counts.pool_joined, counts.pause_conflicts, counts.clear_overlimit);
  return 0;
}
