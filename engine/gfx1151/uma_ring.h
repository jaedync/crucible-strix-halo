// UMA zero-copy coherent CPU/GPU ring for gfx1151.
//
// Eliminates hipMemcpyAsync and host-side blocking stalls when handing CPU-prepared
// decode inputs (PLE host gather rows, xgrammar bitmasks) to the GPU on unified memory
// APUs. Producer writes into a coherent mapped host slot and publishes a wrap-safe
// uint32_t sequence number with release semantics; the GPU polls with system-scope
// acquire semantics and invalidates GL0 before reading directly from the mapped slot.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef __HIPCC__
#include "common.h"
#define UMA_RING_HD __host__ __device__ __forceinline__
#else
#define UMA_RING_HD inline
#endif

namespace crucible {
namespace uma {

inline constexpr int kUmaDefaultSlots = 2;
inline constexpr uint32_t kUmaWaitMaxPolls = 1u << 26;
inline constexpr uint32_t kUmaErrTimeout = 0xDEAD0010u;
inline constexpr uint32_t kUmaErrProducer = 0xDEAD0011u;

enum class UmaRingStatus : int {
  kOk = 0,
  kInvalidSlots = 1,
  kInvalidCapacity = 2,
  kInvalidCount = 3,
  kCapacityExceeded = 4,
  kError = 5,
};

struct UmaRingConfig {
  int slots = kUmaDefaultSlots;
  size_t slot_capacity = 0;

  constexpr UmaRingStatus Validate() const {
    if (slots < 2) return UmaRingStatus::kInvalidSlots;
    if (slot_capacity == 0) return UmaRingStatus::kInvalidCapacity;
    return UmaRingStatus::kOk;
  }
};

// Wrap-safe sequence comparison across uint32_t rollover (valid for gaps < 2^31).
UMA_RING_HD bool UmaSeqReached(uint32_t current, uint32_t target) {
  return static_cast<int32_t>(current - target) >= 0;
}

// The producer publishes the sequence even on failure. Load the error after
// the sequence acquire so a ready slot cannot hide the preceding error store.
template <class LoadSeq, class LoadErr, class CasErr, class OnSpin>
UMA_RING_HD uint32_t UmaWaitPoll(LoadSeq load_seq, LoadErr load_err, CasErr cas_err,
                                  uint32_t target_seq, uint32_t max_polls, OnSpin on_spin) {
  uint32_t polls = 0;
  for (;;) {
    const uint32_t seq = load_seq();
    const uint32_t err = load_err();
    if (err != 0u || UmaSeqReached(seq, target_seq)) return err;
    if (++polls >= max_polls) {
      // A strong CAS returns the competing error in expected on failure.
      uint32_t expected = 0u;
      return cas_err(expected, kUmaErrTimeout) ? kUmaErrTimeout : expected;
    }
    on_spin();
  }
}

// Pure host state machine (unit-tested without HIP).
class UmaRingState {
 public:
  explicit UmaRingState(UmaRingConfig cfg) : cfg_(cfg), published_(static_cast<size_t>(cfg.slots > 0 ? cfg.slots : 0), 0u) {}

  void MarkError(uint32_t err) {
    if (error_ == 0u) error_ = err;
  }
  uint32_t ErrorCode() const { return error_; }

  UmaRingStatus AcquireNext(size_t count, int* out_slot, uint32_t* out_seq) {
    if (error_ != 0u) return UmaRingStatus::kError;
    if (cfg_.Validate() != UmaRingStatus::kOk) return cfg_.Validate();
    if (count == 0) return UmaRingStatus::kInvalidCount;
    if (count > cfg_.slot_capacity) return UmaRingStatus::kCapacityExceeded;
    const int slot = next_slot_;
    next_slot_ = (next_slot_ + 1) % cfg_.slots;
    const uint32_t seq = next_seq_++;
    if (out_slot) *out_slot = slot;
    if (out_seq) *out_seq = seq;
    return UmaRingStatus::kOk;
  }

  void MarkPublished(int slot, uint32_t seq) {
    published_[static_cast<size_t>(slot)] = seq;
  }

  uint32_t PublishedSeq(int slot) const {
    return published_[static_cast<size_t>(slot)];
  }

  void SetNextSeqForTest(uint32_t seq) {
    next_seq_ = seq;
    for (auto& p : published_) p = seq - 1u;
  }
  const UmaRingConfig& Config() const { return cfg_; }

 private:
  UmaRingConfig cfg_;
  std::vector<uint32_t> published_;
  int next_slot_ = 0;
  uint32_t next_seq_ = 1u;
  uint32_t error_ = 0u;
};

#if defined(__HIPCC__) && !defined(MODULAR_SKIP_SHARED_GLOBALS)
// Single-thread coherent system-scope acquire wait before zero-copy GPU consumption.
__global__ void __launch_bounds__(32) UmaWaitKernel(const uint32_t* __restrict__ ready_seq,
                                                    uint32_t target_seq,
                                                    uint32_t* __restrict__ error_flag) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  [[maybe_unused]] const uint32_t err = UmaWaitPoll(
      [=] { return __hip_atomic_load(ready_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); },
      [=] { return error_flag ? __hip_atomic_load(error_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) : 0u; },
      [=](uint32_t& expected, uint32_t desired) {
        return !error_flag || __hip_atomic_compare_exchange_strong(
            error_flag, &expected, desired, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
      },
      target_seq, kUmaWaitMaxPolls, [] { __builtin_amdgcn_s_sleep(1); });
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
  asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
  // A normal return would let queued gathers read an incomplete slot.
  if (err != 0u) __builtin_trap();
#endif
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchUmaWait(const uint32_t* dev_ready_seq, uint32_t target_seq, uint32_t* dev_error_flag, hipStream_t stream) {
  UmaWaitKernel<<<1, 32, 0, stream>>>(dev_ready_seq, target_seq, dev_error_flag);
}
#elif defined(__HIPCC__)
void LaunchUmaWait(const uint32_t* dev_ready_seq, uint32_t target_seq, uint32_t* dev_error_flag, hipStream_t stream);
#endif

#ifdef __HIPCC__
// Coherent mapped host ping-pong ring for zero-copy CPU->GPU handoff on Strix Halo UMA.
template <typename T, int kSlots = kUmaDefaultSlots>
class UmaCoherentRing {
 public:
  static_assert(kSlots >= 2, "ping-pong ring requires at least 2 slots");

  explicit UmaCoherentRing(size_t slot_capacity) : state_(UmaRingConfig{kSlots, slot_capacity}), cap_(slot_capacity) {
    if (state_.Config().Validate() != UmaRingStatus::kOk) {
      std::fprintf(stderr, "UmaCoherentRing: invalid capacity %zu\n", slot_capacity);
      std::abort();
    }
    const unsigned flags = hipHostMallocMapped | hipHostMallocCoherent;
    for (int s = 0; s < kSlots; ++s) {
      HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&slots_[s].host), sizeof(T) * cap_, flags));
      HIP_OK(hipHostGetDevicePointer(reinterpret_cast<void**>(&slots_[s].dev), slots_[s].host, 0));
      HIP_OK(hipEventCreateWithFlags(&slots_[s].consumed, hipEventDisableTiming));
    }
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&ctrl_host_), sizeof(uint32_t) * (kSlots + 1), flags));
    HIP_OK(hipHostGetDevicePointer(reinterpret_cast<void**>(&ctrl_dev_), ctrl_host_, 0));
    for (int i = 0; i < kSlots + 1; ++i) ctrl_host_[i] = 0u;
  }

  ~UmaCoherentRing() {
    for (int s = 0; s < kSlots; ++s) {
      if (slots_[s].pending) HIP_OK_CLEANUP(hipEventSynchronize(slots_[s].consumed));
      if (slots_[s].consumed) HIP_OK_CLEANUP(hipEventDestroy(slots_[s].consumed));
      if (slots_[s].host) HIP_OK_CLEANUP(hipHostFree(slots_[s].host));
    }
    if (ctrl_host_) HIP_OK_CLEANUP(hipHostFree(ctrl_host_));
  }

  UmaCoherentRing(const UmaCoherentRing&) = delete;
  UmaCoherentRing& operator=(const UmaCoherentRing&) = delete;

  // Acquires the next ring slot, waiting only for prior GPU consumption of that slot.
  T* BeginSlot(size_t count, int* out_slot, uint32_t* out_seq) {
    CheckError();
    int slot = 0;
    uint32_t seq = 0;
    const UmaRingStatus st = state_.AcquireNext(count, &slot, &seq);
    if (st != UmaRingStatus::kOk) {
      if (st == UmaRingStatus::kInvalidCount) {
        std::fprintf(stderr, "UmaCoherentRing: invalid count 0\n");
      } else {
        std::fprintf(stderr, "UmaCoherentRing: request %zu exceeds slot capacity %zu\n", count, cap_);
      }
      std::abort();
    }
    if (slots_[slot].pending) {
      HIP_OK(hipEventSynchronize(slots_[slot].consumed));
      slots_[slot].pending = false;
    }
    *out_slot = slot;
    *out_seq = seq;
    return slots_[slot].host;
  }

  // Returns coherent host pointer for async producer release-publish.
  uint32_t* ReadyHostPtr(int slot) { return ctrl_host_ + slot; }
  uint32_t* ErrorHostPtr() { return ctrl_host_ + kSlots; }

  // Synchronous host publish (for callers that already filled the slot on the caller thread).
  void PublishSlot(int slot, uint32_t seq) {
    state_.MarkPublished(slot, seq);
    __atomic_store_n(ctrl_host_ + slot, seq, __ATOMIC_RELEASE);
  }

  // Enqueues non-blocking device-side coherent wait and returns zero-copy device pointer.
  // Records the slot event immediately so destructor synchronization never races with UmaWaitKernel.
  const T* EnqueueWaitAndGetDevicePtr(int slot, uint32_t seq, hipStream_t stream = 0) {
    CheckError();
    LaunchUmaWait(ctrl_dev_ + slot, seq, ctrl_dev_ + kSlots, stream);
    HIP_OK(hipEventRecord(slots_[slot].consumed, stream));
    slots_[slot].pending = true;
    return slots_[slot].dev;
  }

  void RecordConsumed(int slot, hipStream_t stream = 0) {
    HIP_OK(hipEventRecord(slots_[slot].consumed, stream));
    slots_[slot].pending = true;
  }

  uint32_t ErrorFlag() const {
    return __atomic_load_n(ctrl_host_ + kSlots, __ATOMIC_ACQUIRE);
  }

  size_t Capacity() const { return cap_; }

 private:
  void CheckError() {
    const uint32_t err = ErrorFlag();
    if (err == 0u) return;
    state_.MarkError(err);
    std::fprintf(stderr, "UmaCoherentRing: error=0x%x\n", state_.ErrorCode());
    std::abort();
  }

  struct Slot {
    T* host = nullptr;
    T* dev = nullptr;
    hipEvent_t consumed{};
    bool pending = false;
  };
  UmaRingState state_;
  size_t cap_ = 0;
  Slot slots_[kSlots];
  uint32_t* ctrl_host_ = nullptr;
  uint32_t* ctrl_dev_ = nullptr;
};
#endif  // __HIPCC__

}  // namespace uma
}  // namespace crucible
