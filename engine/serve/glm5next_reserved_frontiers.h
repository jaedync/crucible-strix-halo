// Fixed-capacity transient checkpoints. Keys and device copies share the prepaid buffers.
#pragma once

// The CPU test supplies a host snapshot with an interruptible copy.
#if defined(__HIPCC__) || defined(__HIP__)
#include "../model/glm5next/prefix_snapshot.h"
#endif
#include "../runtime/batch_admission.h"
#include "batch_conversation_cache.h"

#include <array>
#include <cstring>

namespace crucible::glm5next {
class ReservedFrontiers {
 public:
  ReservedFrontiers(bool enabled, size_t budget, uint64_t host_reserve) {
    if (!enabled || !budget) return;
    // Keep at least a quarter of the cache budget for the regular shared-frontier policy.
    capacity_ = (budget / 8 * 3) & ~size_t(4095);
    const size_t total = capacity_ * slots_.size();
    const auto available = AvailableHostMemory();
    if (!capacity_ || !available || *available < host_reserve || *available - host_reserve < total) return;
    if (hipHostMalloc(&storage_, total) != hipSuccess) {
      (void)hipGetLastError();
      storage_ = nullptr;
      return;
    }
  }
  ReservedFrontiers(const ReservedFrontiers&) = delete;
  ReservedFrontiers& operator=(const ReservedFrontiers&) = delete;
  ~ReservedFrontiers() {
    if (storage_) HIP_OK_CLEANUP(hipHostFree(storage_));
  }

  size_t ReservedBytes() const { return storage_ ? slots_.size() * capacity_ : 0; }
  size_t UsedBytes() const {
    size_t used = 0;
    for (const auto& slot : slots_) used += slot.bytes;
    return used;
  }

  // Bypass and image eligibility are checked by the caller. A restore always leaves logits to compute.
  struct Hit {
    size_t index = 0, length = 0;
  };

  Hit Find(std::span<const int> ids, const ConversationPolicy& policy, bool needs_mtp) const {
    Hit best;
    if (ids.empty() || !storage_) return best;
    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto& slot = slots_[i];
      if (!slot.bytes || slot.length <= best.length || slot.policy != policy ||
          (needs_mtp && !slot.resume.have_carry)) continue;
      if (BatchCacheConsumerCompatible(slot.resume, ids.size(), 0, ids.size() - 1, policy.prefill_rows) &&
          std::memcmp(Buffer(i), ids.data(), slot.length * sizeof(int)) == 0) best = {i, slot.length};
    }
    return best;
  }

  void Restore(Glm5NextDeviceState& state, Hit hit) {
    auto& slot = slots_[hit.index];
    PrefixSnapshot::RestoreFrom(state, int(hit.length), slot.mtp_warmed, Buffer(hit.index) + hit.length * sizeof(int));
    slot.access = ++clock_;
  }

  bool Save(const Glm5NextDeviceState& state, std::span<const int> key, const ConversationPolicy& policy,
            bool with_mtp, size_t payload) {
    if (!storage_ || key.empty() || key.size() != size_t(state.pos) || key.size_bytes() > capacity_ ||
        payload > capacity_ - key.size_bytes()) return false;
    auto resume = BatchFrontierResume(key.size(), 0);
    if (with_mtp) {
      resume.have_carry = true;
      resume.mpos = state.mtp_warmed_pos;
    }
    if (!BatchCacheMtpState(resume)) return false;

    // Advance the deepest matching branch in place. Otherwise replace the least recently used.
    size_t target = 0, longest = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto& slot = slots_[i];
      if (slot.bytes && slot.length <= key.size() && slot.length > longest && slot.policy == policy &&
          std::memcmp(Buffer(i), key.data(), slot.length * sizeof(int)) == 0) {
        target = i;
        longest = slot.length;
      } else if (!longest && slot.access < slots_[target].access) {
        target = i;
      }
    }
    auto& slot = slots_[target];
    slot.bytes = 0;  // A transfer error must never publish a partially written checkpoint.
    slot.access = 0;  // Reuse an interrupted save before evicting another branch.
    std::memcpy(Buffer(target), key.data(), key.size_bytes());
    PrefixSnapshot::SaveTo(state, Buffer(target) + key.size_bytes());
    slot.policy = policy;
    slot.resume = std::move(resume);
    slot.length = key.size();
    slot.mtp_warmed = state.mtp_warmed_pos;
    slot.access = ++clock_;
    slot.bytes = key.size_bytes() + payload;
    return true;
  }

 private:
  struct Slot {
    ConversationPolicy policy;
    ConversationResume resume;
    size_t length = 0, bytes = 0;
    int mtp_warmed = 0;
    uint64_t access = 0;
  };
  uint8_t* Buffer(size_t index) const { return storage_ + index * capacity_; }
  std::array<Slot, 2> slots_;
  size_t capacity_ = 0;
  uint64_t clock_ = 0;
  uint8_t* storage_ = nullptr;
};
}  // namespace crucible::glm5next
