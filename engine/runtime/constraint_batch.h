// Parallel mask fill and target planning across independent Constraint instances.
// Keeps one persistent worker pool with per-worker atomic wakeup and a 64-bit epoch/reader gate
// so batched constrained steps avoid thread churn, shared-mutex contention, and use-after-return.
#pragma once
#include "constraint_forced.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace crucible {
namespace constraint_detail {

// Parallelize a FillMask/LegalRow batch only when Amdahl's parallelizable excess (total - max)
// clears the OS wakeup floor, so fast cached or single-straggler batches run inline with zero regression.
inline constexpr double kMinParallelExcessUs = 80.0;
inline constexpr double kTargetUsPerWorker = 45.0;

inline void CpuRelax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

// Persistent worker pool shared across batch constraint operations. Lazy-starts workers on the
// first multi-item batch so single-stream sessions allocate zero background threads.
class ConstraintBatchPool {
 public:
  static ConstraintBatchPool& Instance() {
    static ConstraintBatchPool pool;
    return pool;
  }

  template <class Fn>
  void Run(size_t count, Fn&& fn, size_t max_threads = 0) {
    if (count == 0) return;
    const size_t cap = max_threads > 0 ? std::min(max_workers_, max_threads - 1) : max_workers_;
    if (count == 1 || cap == 0) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    // Fall back inline if a nested or concurrent caller already holds the pool.
    if (busy_.exchange(true, std::memory_order_acquire)) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    struct BusyGuard {
      std::atomic<bool>& flag;
      ~BusyGuard() { flag.store(false, std::memory_order_release); }
    } busy_guard{busy_};

    const size_t n_wake = std::min(cap, count - 1);
    EnsureWorkers(n_wake);

    struct State {
      Fn& fn;
      std::exception_ptr err;
      std::mutex err_mu;
      void Call(size_t idx) {
        try {
          fn(idx);
        } catch (...) {
          std::lock_guard<std::mutex> g(err_mu);
          if (!err) err = std::current_exception();
        }
      }
    } state{fn, nullptr, {}};

    auto thunk = [](void* ctx, size_t idx) { static_cast<State*>(ctx)->Call(idx); };

    job_thunk_ = thunk;
    job_ctx_ = &state;
    job_count_ = count;
    next_idx_.store(0, std::memory_order_relaxed);
    remaining_.store(count, std::memory_order_relaxed);
    caller_waiting_.store(false, std::memory_order_relaxed);

    // Publish open odd epoch in high 32 bits with 0 active readers in low 32 bits.
    // All prior writes to job_* happen-before workers that successfully acquire this epoch.
    const uint32_t open_epoch = next_epoch_;
    next_epoch_ += 2;
    if (next_epoch_ == 0) next_epoch_ = 1;
    job_state_.store(static_cast<uint64_t>(open_epoch) << 32, std::memory_order_release);

    // Wake only the n_wake workers needed for this batch. seq_cst pairs with WorkerLoop's
    // sleeping=true -> target_epoch load so no wakeup can be lost.
    for (size_t w = 0; w < n_wake; ++w) {
      WorkerSlot& slot = *slots_[w];
      slot.target_epoch.store(open_epoch, std::memory_order_seq_cst);
      if (slot.sleeping.load(std::memory_order_seq_cst)) {
        slot.target_epoch.notify_one();
      }
    }

    DrainLocal(thunk, &state, count);

    // Wait for all items to finish: brief spin first, then seq_cst Dekker futex wait.
    while (remaining_.load(std::memory_order_acquire) != 0) {
      size_t rem = remaining_.load(std::memory_order_acquire);
      for (int spin = 0; spin < 512 && rem != 0; ++spin) {
        CpuRelax();
        rem = remaining_.load(std::memory_order_acquire);
      }
      if (rem == 0) break;
      caller_waiting_.store(true, std::memory_order_seq_cst);
      rem = remaining_.load(std::memory_order_seq_cst);
      if (rem != 0) {
        remaining_.wait(rem, std::memory_order_acquire);
      }
      caller_waiting_.store(false, std::memory_order_relaxed);
    }

    // Close the epoch (odd -> even) so late-waking workers never touch job_* or stack state.
    // Then wait for any worker already inside DrainLocal to exit (usually 0 or a few ns).
    uint64_t closed = job_state_.fetch_add(1ULL << 32, std::memory_order_acq_rel) + (1ULL << 32);
    while ((closed & 0xFFFFFFFFULL) != 0) {
      CpuRelax();
      closed = job_state_.load(std::memory_order_acquire);
    }

    job_thunk_ = nullptr;
    job_ctx_ = nullptr;
    job_count_ = 0;
    if (state.err) std::rethrow_exception(state.err);
  }

 private:
  using Thunk = void (*)(void*, size_t);

  struct alignas(64) WorkerSlot {
    std::atomic<uint32_t> target_epoch{0};
    std::atomic<bool> sleeping{false};
  };

  ConstraintBatchPool() {
    const unsigned hw = std::thread::hardware_concurrency();
    // Cap at 7 background workers (8 total threads with caller) to stay on fast cores and keep
    // wakeup latency low for small and medium decode batches.
    max_workers_ = hw > 1 ? std::min<size_t>(size_t(hw - 1), 7) : 0;
  }

  ~ConstraintBatchPool() {
    stop_.store(true, std::memory_order_seq_cst);
    for (auto& slot : slots_) {
      slot->target_epoch.fetch_add(1, std::memory_order_seq_cst);
      slot->target_epoch.notify_one();
    }
    for (std::thread& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  ConstraintBatchPool(const ConstraintBatchPool&) = delete;
  ConstraintBatchPool& operator=(const ConstraintBatchPool&) = delete;

  void EnsureWorkers(size_t needed) {
    if (workers_.size() >= needed) return;
    slots_.reserve(needed);
    workers_.reserve(needed);
    while (workers_.size() < needed) {
      auto slot = std::make_unique<WorkerSlot>();
      WorkerSlot* raw = slot.get();
      workers_.emplace_back([this, raw] { WorkerLoop(raw); });
      slots_.push_back(std::move(slot));
    }
  }

  bool TryEnterEpoch(uint32_t epoch) noexcept {
    uint64_t cur = job_state_.load(std::memory_order_acquire);
    for (;;) {
      if (static_cast<uint32_t>(cur >> 32) != epoch) return false;
      if (job_state_.compare_exchange_weak(cur, cur + 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
        return true;
      }
    }
  }

  void LeaveEpoch() noexcept { job_state_.fetch_sub(1, std::memory_order_release); }

  void DrainLocal(Thunk thunk, void* ctx, size_t count) {
    for (;;) {
      const size_t i = next_idx_.fetch_add(1, std::memory_order_relaxed);
      if (i >= count) break;
      thunk(ctx, i);
      if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
        if (caller_waiting_.load(std::memory_order_seq_cst)) {
          remaining_.notify_one();
        }
      }
    }
  }

  void WorkerLoop(WorkerSlot* slot) {
    uint32_t seen = 0;
    for (;;) {
      // Short spin catches back-to-back speculative steps without futex sleep, then blocks at 0% CPU.
      uint32_t cur = slot->target_epoch.load(std::memory_order_acquire);
      if (cur == seen) {
        for (int spin = 0; spin < 1024 && cur == seen; ++spin) {
          CpuRelax();
          cur = slot->target_epoch.load(std::memory_order_acquire);
        }
      }
      while (cur == seen) {
        if (stop_.load(std::memory_order_acquire)) return;
        slot->sleeping.store(true, std::memory_order_seq_cst);
        cur = slot->target_epoch.load(std::memory_order_seq_cst);
        if (cur == seen && !stop_.load(std::memory_order_seq_cst)) {
          slot->target_epoch.wait(seen, std::memory_order_acquire);
          cur = slot->target_epoch.load(std::memory_order_acquire);
        }
        slot->sleeping.store(false, std::memory_order_relaxed);
      }
      if (stop_.load(std::memory_order_acquire)) return;
      seen = cur;
      if (!TryEnterEpoch(cur)) continue;
      const Thunk thunk = job_thunk_;
      void* const ctx = job_ctx_;
      const size_t count = job_count_;
      if (thunk != nullptr) {
        DrainLocal(thunk, ctx, count);
      }
      LeaveEpoch();
    }
  }

  size_t max_workers_ = 0;
  uint32_t next_epoch_ = 1;
  std::atomic<bool> busy_{false};
  std::atomic<bool> stop_{false};
  std::vector<std::unique_ptr<WorkerSlot>> slots_;
  std::vector<std::thread> workers_;
  Thunk job_thunk_ = nullptr;
  void* job_ctx_ = nullptr;
  size_t job_count_ = 0;
  alignas(64) std::atomic<uint64_t> job_state_{0};
  alignas(64) std::atomic<size_t> next_idx_{0};
  alignas(64) std::atomic<size_t> remaining_{0};
  std::atomic<bool> caller_waiting_{false};
};

// Decides thread count for a batch of active constraints and applies LPT ordering (slowest item
// at index 0 so the already-awake caller thread starts it immediately with zero wakeup delay).
inline size_t PlanParallelThreads(std::span<Constraint* const> constraints,
                                  std::vector<size_t>& active) {
  if (active.size() <= 1) return 1;
  double total_us = 0.0;
  double max_us = 0.0;
  size_t unknown = 0;
  for (size_t slot : active) {
    const double last = constraints[slot]->LastFillUs();
    if (last < 0.0) {
      ++unknown;
    } else {
      total_us += last;
      max_us = std::max(max_us, last);
    }
  }
  if (unknown > 0) {
    // Calibrate on the first step inline so fast batches never pay worker thread startup.
    return 1;
  }
  const double excess_us = total_us - max_us;
  if (excess_us < kMinParallelExcessUs) return 1;
  std::sort(active.begin(), active.end(), [&](size_t a, size_t b) {
    return constraints[a]->LastFillUs() > constraints[b]->LastFillUs();
  });
  const double denom = std::max(max_us, kTargetUsPerWorker);
  const size_t wanted = static_cast<size_t>((total_us + denom - 1e-6) / denom);
  return std::clamp<size_t>(wanted, 2, active.size());
}

}  // namespace constraint_detail

// Runs fn(0..count-1) across independent request grammar states in parallel.
template <class Fn>
inline void RunConstraintBatch(size_t count, Fn&& fn, size_t max_threads = 0) {
  constraint_detail::ConstraintBatchPool::Instance().Run(count, std::forward<Fn>(fn), max_threads);
}

// Runs fn(slot) for each non-null constraint in constraints, using Amdahl excess gating and LPT
// ordering so small fast batches run inline and multi-item heavy batches parallelize cleanly.
template <class Fn>
inline void RunConstraintBatchAdaptive(std::span<Constraint* const> constraints, Fn&& fn) {
  std::vector<size_t> active;
  active.reserve(constraints.size());
  for (size_t i = 0; i < constraints.size(); ++i) {
    if (constraints[i]) active.push_back(i);
  }
  if (active.empty()) return;
  auto work = [&](size_t idx) {
    const size_t slot = active[idx];
    const auto t0 = std::chrono::steady_clock::now();
    fn(slot);
    const double us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    constraints[slot]->SetLastFillUs(us);
  };
  const size_t threads = constraint_detail::PlanParallelThreads(constraints, active);
  if (threads > 1) {
    RunConstraintBatch(active.size(), work, threads);
  } else {
    for (size_t i = 0; i < active.size(); ++i) work(i);
  }
}

// Fills next-token masks for each non-null constraint in parallel when batch work warrants wakeup.
// Caller owns distinct Constraint instances (one per request) and receives one mask per slot.
inline void FillConstraintMasks(std::span<Constraint* const> constraints,
                                std::vector<std::vector<uint32_t>>& masks) {
  masks.resize(constraints.size());
  std::vector<size_t> active;
  active.reserve(constraints.size());
  for (size_t i = 0; i < constraints.size(); ++i) {
    if (constraints[i]) {
      active.push_back(i);
    } else {
      masks[i].clear();
    }
  }
  if (active.empty()) return;
  auto work = [&](size_t idx) {
    const size_t slot = active[idx];
    const auto t0 = std::chrono::steady_clock::now();
    constraints[slot]->FillMask(masks[slot]);
    const double us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    constraints[slot]->SetLastFillUs(us);
  };
  const size_t threads = constraint_detail::PlanParallelThreads(constraints, active);
  if (threads > 1) {
    RunConstraintBatch(active.size(), work, threads);
  } else {
    for (size_t i = 0; i < active.size(); ++i) work(i);
  }
}

// Computes LegalRow for each non-null constraint in parallel when batch work warrants wakeup.
inline std::vector<ConstraintRow> LegalRowsBatch(std::span<Constraint* const> constraints) {
  std::vector<ConstraintRow> rows(constraints.size());
  std::vector<size_t> active;
  active.reserve(constraints.size());
  for (size_t i = 0; i < constraints.size(); ++i) {
    if (constraints[i]) active.push_back(i);
  }
  if (active.empty()) return rows;
  auto work = [&](size_t idx) {
    const size_t slot = active[idx];
    const auto t0 = std::chrono::steady_clock::now();
    rows[slot] = LegalRow(*constraints[slot]);
    const double us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    constraints[slot]->SetLastFillUs(us);
  };
  const size_t threads = constraint_detail::PlanParallelThreads(constraints, active);
  if (threads > 1) {
    RunConstraintBatch(active.size(), work, threads);
  } else {
    for (size_t i = 0; i < active.size(); ++i) work(i);
  }
  return rows;
}

}  // namespace crucible
