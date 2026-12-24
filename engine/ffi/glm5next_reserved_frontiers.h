// Single device worker. Only the current owner can extend a slot's history.
#pragma once

#include "../model/glm5next/prefix_snapshot.h"
#include "../model/glm5next/vision_cache.h"
#include "../runtime/conversation_resume.h"
#include "../serve/batch_conversation_cache.h"

#include <cstring>
#include <span>

namespace crucible::glm5next {

// Compute cache frontiers for GLM-5.3-Flash, clamping any mid-image grid point cleanly down to the
// nearest grid multiple that does not cut inside any image span. Zero extra work for text-only prompts.
inline std::vector<CacheFrontier> Glm5NextCacheFrontiers(size_t length, size_t boundary, int rows, size_t shared,
                                                         std::span<const Glm5NextImageInput> images,
                                                         const Glm5NextVisionGeometry& vg) {
  std::vector<CacheFrontier> raw = BatchCacheFrontiers(length, boundary, rows, shared);
  if (images.empty() || rows <= 0 || !vg.IsValid()) return raw;
  std::vector<CacheFrontier> out;
  out.reserve(raw.size());
  for (CacheFrontier f : raw) {
    size_t pos = f.position;
    while (pos > 0) {
      const size_t clamped = ClampGlm5NextCachedTokens(pos, images, vg);
      const size_t aligned = (clamped / size_t(rows)) * size_t(rows);
      if (aligned == pos) break;
      pos = aligned;
    }
    if (pos == 0) continue;
    auto it = std::find_if(out.begin(), out.end(), [&](const CacheFrontier& e) { return e.position == pos; });
    if (it == out.end()) {
      out.push_back({pos, f.retention, f.speculative});
    } else {
      if (f.retention == CacheRetention::Shared) it->retention = CacheRetention::Shared;
      if (!f.speculative) it->speculative = false;
    }
  }
  std::sort(out.begin(), out.end(), [](const CacheFrontier& a, const CacheFrontier& b) {
    return a.position < b.position;
  });
  return out;
}
struct SlotCheckpointPlan {
  size_t device = 0, cut_capacity = 0, cuts = 0, reserved = 0;
};

inline SlotCheckpointPlan PlanSlotCheckpoints(const Glm5NextConfig& cfg, const std::vector<int>& contexts,
                                              size_t budget) {
  if (contexts.empty()) throw std::invalid_argument("glm5next: empty slot plan");
  SlotCheckpointPlan plan;
  for (int ctx : contexts)
    plan.device = CheckedAddBytes(plan.device, ComputeGlm5NextDeviceStateAllocBytes(cfg, ctx));
  // A one-row allocation bounds all fixed regions plus one incomplete block per index.
  const size_t fixed = ComputeGlm5NextDeviceStateAllocBytes(cfg, 1);
  const size_t key = CheckedMulBytes(*std::max_element(contexts.begin(), contexts.end()), sizeof(int));
  const size_t logits = CheckedMulBytes(cfg.geom.vocab_size, sizeof(float));
  plan.cut_capacity = Align256(CheckedAddBytes(fixed, CheckedAddBytes(key, logits)));
  const size_t group = CheckedMulBytes(plan.cut_capacity, contexts.size());
  // Keep the last grid cut and the exact end together. Leave at least a quarter for shared prefixes.
  plan.cuts = std::min<size_t>(3, (budget / 4 * 3) / group);
  if (plan.cuts < 2) plan.cuts = 0;
  plan.reserved = CheckedMulBytes(plan.cuts, group);
  return plan;
}

template<class State, class Buffer>
class ReservedFrontiers {
  struct Cut {
    uint8_t* data = nullptr;
    size_t length = 0, bytes = 0;
    int warmed = 0;
    bool mtp = false, end = false;
    std::vector<Glm5NextCachedImageMeta> images;

    bool Matches(std::span<const int> ids, int grid, bool needs_mtp,
                 std::span<const Glm5NextCachedImageMeta> req_images = {}) const {
      if (!length || length > ids.size() || (needs_mtp && !mtp)) return false;
      // Partial chunks have different arithmetic shapes on extension. Only replay their logits.
      if (length == ids.size() ? !end : length % size_t(grid) != 0) return false;
      if (std::memcmp(data, ids.data(), length * sizeof(int)) != 0) return false;
      if (ClampGlm5NextCachedTokens(length, req_images) != length) return false;
      return Glm5NextCachedImageMetaPrefixMatch(images, req_images, length);
    }
  };

 public:
  struct Slot {
    int context = 0;
    size_t capacity = 0;
    uint64_t access = 0;
    bool busy = false;
    ConversationPolicy policy;
    std::unique_ptr<State> state;
    std::vector<Cut> cuts;
    std::span<const float> logits;

    void Truncate(size_t position) {
      logits = {};
      for (auto& cut : cuts) {
        if (cut.length > position) {
          cut.length = cut.bytes = 0;
          cut.images.clear();
        }
      }
    }

    void Restore(const Cut& cut, bool exact) {
      const size_t key_bytes = cut.length * sizeof(int);
      if (exact) logits = {reinterpret_cast<const float*>(cut.data + key_bytes), size_t(state->cfg.geom.vocab_size)};
      const size_t offset = key_bytes + (cut.end ? state->cfg.geom.vocab_size * sizeof(float) : 0);
      PrefixSnapshot::RestoreFrom(*state, int(cut.length), cut.warmed, cut.data + offset, true);
    }

    bool Save(std::span<const int> ids, const ConversationPolicy& producer, bool mtp,
              std::span<const float> end_logits, std::span<const Glm5NextCachedImageMeta> cut_images = {}) {
      if (cuts.empty() || ids.empty() || policy != producer || ids.size() != size_t(state->pos) ||
          ids.size() > size_t(state->max_ctx) || policy.prefill_rows <= 0) return false;
      if (mtp && state->mtp_warmed_pos != state->pos - 1) return false;
      if (end_logits.empty() ? ids.size() % size_t(policy.prefill_rows) != 0 :
          end_logits.size() != size_t(state->cfg.geom.vocab_size)) return false;
      if (ClampGlm5NextCachedTokens(ids.size(), cut_images) != ids.size()) return false;
      std::vector<Glm5NextCachedImageMeta> saved_images;
      if (!cut_images.empty()) {
        for (const auto& m : cut_images) {
          if (m.offset < 0 || m.end <= m.offset || !IsValidGlm5NextHex64(m.digest)) return false;
          if (size_t(m.offset) >= ids.size()) break;
          if (size_t(m.end) > ids.size()) return false;
          saved_images.push_back({m.offset, m.end, m.height, m.width, LowercaseGlm5NextHex(m.digest)});
        }
      }
      const size_t header = CheckedAddBytes(ids.size_bytes(), end_logits.size_bytes());
      const size_t bytes = CheckedAddBytes(header, PrefixSnapshot::Bytes(*state, true));
      if (bytes > capacity) return false;
      auto* target = &cuts.front();
      for (auto& cut : cuts) {
        if (cut.length == ids.size()) { target = &cut; break; }
        if (cut.length < target->length) target = &cut;
      }
      // Publish only after the last transfer succeeds.
      target->bytes = target->length = 0;
      target->images.clear();
      std::memcpy(target->data, ids.data(), ids.size_bytes());
      if (!end_logits.empty()) std::memcpy(target->data + ids.size_bytes(), end_logits.data(), end_logits.size_bytes());
      PrefixSnapshot::SaveTo(*state, target->data + header, true);
      target->length = ids.size();
      target->bytes = bytes;
      target->warmed = state->mtp_warmed_pos;
      target->mtp = mtp;
      target->end = !end_logits.empty();
      target->images = std::move(saved_images);
      return true;
    }
  };

  struct Release {
    void operator()(Slot* slot) const noexcept {
      slot->busy = false;
      slot->logits = {};
      for (const auto& cut : slot->cuts) if (cut.length) return;
      slot->state.reset();
    }
  };
  using Lease = std::unique_ptr<Slot, Release>;

  ReservedFrontiers(const Glm5NextConfig& cfg, const std::vector<int>& contexts, size_t budget,
                    uint64_t reserve, uint64_t available, bool fixed_contexts = true)
      : cfg_(cfg), plan_(PlanSlotCheckpoints(cfg, contexts, budget)), slots_(contexts.size()) {
    for (size_t i = 0; i < slots_.size(); ++i) slots_[i].context = fixed_contexts ? contexts[i] : 0;
    if (!plan_.reserved || available < reserve || available - reserve < plan_.device ||
        available - reserve - plan_.device < plan_.reserved) return;
    auto* next = buffer_.Allocate(plan_.reserved);
    if (!next) return;
    for (auto& slot : slots_) {
      slot.capacity = plan_.cut_capacity;
      for (size_t i = 0; i < plan_.cuts; ++i) {
        Cut cut;
        cut.data = next;
        slot.cuts.push_back(std::move(cut));
        next += slot.capacity;
      }
    }
    reserved_ = plan_.reserved;
  }

  size_t ReservedBytes() const { return reserved_; }
  size_t UsedBytes() const {
    size_t used = 0;
    for (const auto& slot : slots_) for (const auto& cut : slot.cuts) used += cut.bytes;
    return used;
  }
  size_t DeviceBytes() const {
    size_t used = 0;
    for (const auto& slot : slots_) if (slot.state) used += slot.state->total_bytes;
    return used;
  }
  size_t PendingBytes() const { return plan_.device - DeviceBytes(); }

  // Read-only lookup of the longest matching reserved slot cut without taking a lease or mutating state.
  // Optional ignore_busy allows AttachImages to include the caller's own slot before releasing its lease.
  size_t PeekMatchLength(int ctx, std::span<const int> ids, const ConversationPolicy& policy, bool needs_mtp,
                         size_t host_hit = 0, std::span<const Glm5NextCachedImageMeta> req_images = {},
                         const Slot* ignore_busy = nullptr) const {
    if (ids.empty() || policy.prefill_rows <= 0) return 0;
    size_t best_len = 0;
    for (const auto& slot : slots_) {
      if ((slot.busy && &slot != ignore_busy) || (slot.context && slot.context != ctx)) continue;
      if (!slot.state || slot.state->max_ctx != ctx || slot.policy != policy) continue;
      for (const auto& cut : slot.cuts) {
        if (cut.length < host_hit || cut.length <= best_len) continue;
        if (cut.Matches(ids, policy.prefill_rows, needs_mtp, req_images)) best_len = cut.length;
      }
    }
    return best_len;
  }

  Lease Acquire(int ctx, std::span<const int> ids, const ConversationPolicy& policy, bool needs_mtp,
                size_t host_hit = 0, std::span<const Glm5NextCachedImageMeta> req_images = {}) {
    Slot* victim = nullptr;
    uint64_t victim_eff = 0;
    Slot* owner = nullptr;
    const Cut* best = nullptr;
    for (auto& slot : slots_) {
      if (slot.busy || (slot.context && slot.context != ctx)) continue;
      size_t slot_tokens = 0;
      for (const auto& cut : slot.cuts) slot_tokens = std::max(slot_tokens, cut.length);
      const uint64_t eff_access = slot.access + std::min<uint64_t>(slot_tokens / 32768u, 8u) * 8u;
      if (!victim || (!slot.state && victim->state) ||
          (bool(slot.state) == bool(victim->state) && eff_access < victim_eff)) {
        victim = &slot;
        victim_eff = eff_access;
      }
      if (!slot.state || slot.state->max_ctx != ctx || slot.policy != policy || policy.prefill_rows <= 0) continue;
      for (const auto& cut : slot.cuts) {
        if (cut.length < host_hit || (best && cut.length <= best->length)) continue;
        if (cut.Matches(ids, policy.prefill_rows, needs_mtp, req_images)) { best = &cut; owner = &slot; }
      }
    }
    if (!victim) throw std::logic_error("glm5next: no free slot for context");
    Lease lease(owner ? owner : victim);
    lease->busy = true;
    lease->access = ++clock_;
    // Drop poisoned descendants before a suffix, cold reset or portable restore can overwrite rows.
    lease->Truncate(best ? best->length : 0);
    if (best) {
      lease->Restore(*best, best->length == ids.size());
    } else {
      lease->policy = policy;
      if (lease->state && lease->state->max_ctx != ctx) lease->state.reset();
      if (lease->state) lease->state->Reset();
      else lease->state = std::make_unique<State>(cfg_, ctx);
    }
    return lease;
  }

 private:
  const Glm5NextConfig& cfg_;
  SlotCheckpointPlan plan_;
  Buffer buffer_;
  std::vector<Slot> slots_;
  size_t reserved_ = 0;
  uint64_t clock_ = 0;
};
}  // namespace crucible::glm5next
