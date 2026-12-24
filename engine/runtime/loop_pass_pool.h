// Host-only C++20 pooled pass-bank manager for looped recurrent-depth requests (zero HIP dependency).
// Decouples extra-pass KV/GDN state ownership from sequence slot count so all N base slots stay
// allocated for stock/abliterated traffic while a fixed pre-allocated pool of K extra-pass banks
// is dynamically leased to active looped requests and kept idle-resident for instant slot resume
// until reclaimed in strict LRU order.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../gfx1151/limits.h"
#include "../layers/cache_storage.h"
#include "../model/flashnext/fixed_state.h"
#include "../model/flashnext/geometry.h"
#include "addon_pipeline.h"
#include "spec_span.h"

namespace crucible {

inline constexpr const char* kLoopBanksBusyMessage = "loop pass banks are busy; wait for an active looped request to finish";

// Extra pass banks needed for a request with `loop_passes` passes (0 for stock or T=1 coda-only).
inline constexpr int LoopPassesToBanks(int loop_passes) noexcept {
  return loop_passes >= 2 ? (loop_passes - 1) : 0;
}

// Exact device bytes of one extra loop pass over [core_start, core_end) at `bank_ctx`.
// Mirrors SequenceState::ServeBytes delta for one extra pass so admission accounting stays exact.
inline size_t LoopBankBytes(int bank_ctx, bool compact, size_t pend_bytes,
                            int core_start = kAddonDefaultCoreStart,
                            int core_end = kAddonDefaultCoreEnd,
                            bool pool_bf16 = kQsaPoolBf16,
                            int kv_layout = kQsaKvLayoutFp16) {
  if (core_start < 0 || core_end <= core_start || core_end > kLayers)
    throw std::invalid_argument("LoopBankBytes: core bounds out of range");
  int qsa_layers = 0;
  int gdn_layers = 0;
  for (int l = core_start; l < core_end; ++l) (IsQsa(l) ? qsa_layers : gdn_layers)++;
  const auto qsa = QsaCacheBytes(bank_ctx, compact, pool_bf16, kv_layout);
  const size_t qsa_layer_bytes = qsa[0] + qsa[1] + qsa[2] + qsa[3];
  const size_t gdn_layer_bytes = kGdnStateBytes + kGdnHistBytes + pend_bytes;
  return size_t(qsa_layers) * qsa_layer_bytes + size_t(gdn_layers) * gdn_layer_bytes;
}

inline size_t LoopBankBytes(int bank_ctx, bool compact,
                            int core_start = kAddonDefaultCoreStart,
                            int core_end = kAddonDefaultCoreEnd,
                            bool pool_bf16 = kQsaPoolBf16,
                            int kv_layout = kQsaKvLayoutFp16) {
  // Pending GDN row width kPend == 258 floats per (head, row) in engine/layers/ops.h (pinned in fixed_state_bytes_test.cpp).
  constexpr size_t kHostPendWidth = 258;
  const size_t pend_bytes = sizeof(float) * kGdnHeads * SpecPendRows(SpecSpanRows()) * kHostPendWidth;
  return LoopBankBytes(bank_ctx, compact, pend_bytes, core_start, core_end, pool_bf16, kv_layout);
}

// Two-tier (active-pinned vs idle-resident LRU-reclaimable) lease manager over a fixed bank pool.
class LoopPassPool {
 public:
  enum class Status { kOk, kImpossible, kBusy };

  struct ReclaimPlan {
    Status status = Status::kOk;
    // Idle-resident slots (excluding target slot), in strict LRU order, to reclaim before binding.
    std::vector<int> victims;
  };

  struct BindResult {
    bool reused = false;
    std::vector<int> detached;
    std::vector<int> attached;
  };

  LoopPassPool(int slots, int total_banks, int bank_ctx)
      : slots_(slots), total_banks_(total_banks), bank_ctx_(bank_ctx), slot_state_(size_t(std::max(0, slots))) {
    if (slots < 1) throw std::invalid_argument("LoopPassPool: slots must be positive");
    if (total_banks < 0) throw std::invalid_argument("LoopPassPool: total_banks must be non-negative");
    if (total_banks > 0 && bank_ctx < 1) throw std::invalid_argument("LoopPassPool: bank_ctx must be positive");
    free_banks_.reserve(size_t(total_banks));
    // Push in reverse so popping from back hands out bank 0, 1, 2... deterministically.
    for (int id = total_banks - 1; id >= 0; --id) free_banks_.push_back(id);
  }

  int Slots() const noexcept { return slots_; }
  int TotalBanks() const noexcept { return total_banks_; }
  int BankContext() const noexcept { return bank_ctx_; }
  bool Enabled() const noexcept { return total_banks_ > 0; }
  int FreeCount() const noexcept { return int(free_banks_.size()); }

  int ActiveBankCount() const noexcept {
    int n = 0;
    for (const auto& s : slot_state_)
      if (s.active) n += int(s.banks.size());
    return n;
  }

  int IdleResidentBankCount() const noexcept {
    int n = 0;
    for (const auto& s : slot_state_)
      if (!s.active) n += int(s.banks.size());
    return n;
  }

  const std::vector<int>& SlotBanks(int slot) const {
    CheckSlot(slot);
    return slot_state_[size_t(slot)].banks;
  }

  bool SlotActive(int slot) const {
    CheckSlot(slot);
    return slot_state_[size_t(slot)].active;
  }

  ReclaimPlan PlanReclaim(int target_slot, int loop_passes) const {
    CheckSlot(target_slot);
    if (slot_state_[size_t(target_slot)].active)
      throw std::logic_error("LoopPassPool::PlanReclaim: target slot is already active");
    const int need = LoopPassesToBanks(loop_passes);
    if (need == 0) return {Status::kOk, {}};
    if (need > total_banks_) return {Status::kImpossible, {}};

    int available = int(free_banks_.size()) + int(slot_state_[size_t(target_slot)].banks.size());
    if (available >= need) return {Status::kOk, {}};

    struct Candidate {
      uint64_t tick;
      int slot;
      int count;
    };
    std::vector<Candidate> idle;
    for (int s = 0; s < slots_; ++s) {
      if (s == target_slot) continue;
      const auto& st = slot_state_[size_t(s)];
      if (!st.active && !st.banks.empty()) idle.push_back({st.idle_tick, s, int(st.banks.size())});
    }
    std::sort(idle.begin(), idle.end(), [](const Candidate& a, const Candidate& b) {
      return a.tick != b.tick ? a.tick < b.tick : a.slot < b.slot;
    });

    std::vector<int> victims;
    for (const auto& c : idle) {
      victims.push_back(c.slot);
      available += c.count;
      if (available >= need) return {Status::kOk, std::move(victims)};
    }
    return {Status::kBusy, {}};
  }

  std::vector<int> ReclaimIdleSlot(int slot) {
    CheckSlot(slot);
    auto& st = slot_state_[size_t(slot)];
    if (st.active) throw std::logic_error("LoopPassPool::ReclaimIdleSlot: cannot reclaim active slot");
    std::vector<int> detached = std::move(st.banks);
    st.banks.clear();
    for (auto it = detached.rbegin(); it != detached.rend(); ++it) free_banks_.push_back(*it);
    return detached;
  }

  BindResult BindSlot(int slot, int loop_passes, bool keep_existing_if_same_count) {
    CheckSlot(slot);
    auto& st = slot_state_[size_t(slot)];
    if (st.active) throw std::logic_error("LoopPassPool::BindSlot: slot is already active");
    const int need = LoopPassesToBanks(loop_passes);
    if (need > total_banks_) throw std::invalid_argument("LoopPassPool::BindSlot: exceeds total banks");

    BindResult result;
    if (keep_existing_if_same_count && int(st.banks.size()) == need) {
      st.active = true;
      result.reused = true;
      result.attached = st.banks;
      return result;
    }

    const int available = int(free_banks_.size()) + int(st.banks.size());
    if (available < need) throw std::runtime_error(kLoopBanksBusyMessage);

    result.detached = std::move(st.banks);
    st.banks.clear();
    for (auto it = result.detached.rbegin(); it != result.detached.rend(); ++it) free_banks_.push_back(*it);

    st.banks.reserve(size_t(need));
    for (int i = 0; i < need; ++i) {
      st.banks.push_back(free_banks_.back());
      free_banks_.pop_back();
    }
    st.active = true;
    result.reused = false;
    result.attached = st.banks;
    return result;
  }

  void MarkSlotIdle(int slot) {
    CheckSlot(slot);
    auto& st = slot_state_[size_t(slot)];
    st.active = false;
    st.idle_tick = ++tick_;
  }

  // Verifies conservation and uniqueness of every bank ID across free list and all slots.
  void CheckInvariants() const {
    std::vector<int> seen(size_t(total_banks_), 0);
    int counted = 0;
    for (int id : free_banks_) {
      if (id < 0 || id >= total_banks_) throw std::logic_error("LoopPassPool: free bank ID out of range");
      if (++seen[size_t(id)] != 1) throw std::logic_error("LoopPassPool: duplicate free bank ID");
      ++counted;
    }
    for (const auto& st : slot_state_) {
      for (int id : st.banks) {
        if (id < 0 || id >= total_banks_) throw std::logic_error("LoopPassPool: slot bank ID out of range");
        if (++seen[size_t(id)] != 1) throw std::logic_error("LoopPassPool: bank ID double-assigned");
        ++counted;
      }
    }
    if (counted != total_banks_) throw std::logic_error("LoopPassPool: bank conservation violated");
  }

 private:
  struct SlotState {
    std::vector<int> banks;
    bool active = false;
    uint64_t idle_tick = 0;
  };

  void CheckSlot(int slot) const {
    if (slot < 0 || slot >= slots_) throw std::out_of_range("LoopPassPool: slot out of range");
  }

  int slots_ = 0;
  int total_banks_ = 0;
  int bank_ctx_ = 0;
  uint64_t tick_ = 0;
  std::vector<int> free_banks_;
  std::vector<SlotState> slot_state_;
};

}  // namespace crucible
