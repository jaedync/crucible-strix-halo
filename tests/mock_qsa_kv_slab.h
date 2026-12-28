// CPU backend for tests of QsaUnifiedKvController: pages and recurrent state in host memory, with injected faults.
#pragma once

#include "../engine/runtime/qwen4_kv_pool.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#define CHECK(cond)                                                                              \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
      std::abort();                                                                              \
    }                                                                                            \
  } while (0)

namespace crucible {

inline std::vector<int32_t> MakeTokens(int32_t start, size_t count) {
  std::vector<int32_t> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = start + static_cast<int32_t>(i);
  return out;
}

// Deterministic in-memory mock GPU slab that validates GPU page encoding, ordering of
// Synchronize() BEFORE FreeKvSegment(), OOM rollback, and byte-exact page copy/spill/reload.
class MockQsaKvSlab final : public QsaKvSlabBackend {
 public:
  MockQsaKvSlab(size_t page_bytes, size_t gdn_bytes, int slots)
      : page_bytes_(page_bytes), gdn_bytes_(gdn_bytes), slot_gdn_(size_t(slots), std::vector<uint8_t>(gdn_bytes, 0)),
        slot_bound_pages_(size_t(slots)) {}

  void ConfigureDynamic(uint32_t pages_per_seg, uint32_t initial_segs, uint32_t max_segs, int max_slots) override {
    pages_per_seg_ = pages_per_seg;
    max_segs_ = max_segs;
    max_slots_ = max_slots;
    segments_.clear();
    overflow_.assign(size_t(max_slots), std::vector<uint8_t>(page_bytes_, 0));
    for (uint32_t s = 0; s < initial_segs; ++s) {
      CHECK(TryAllocateKvSegment(s));
    }
  }

  bool TryAllocateKvSegment(uint32_t seg_id) override {
    if (fail_next_alloc_) {
      fail_next_alloc_ = false;
      return false;
    }
    if (seg_id >= max_segs_ || segments_.contains(seg_id)) return false;
    segments_[seg_id] = std::vector<std::vector<uint8_t>>(pages_per_seg_, std::vector<uint8_t>(page_bytes_, 0));
    ++alloc_calls;
    return true;
  }

  void FreeKvSegment(uint32_t seg_id) override {
    CHECK(synced_since_last_copy_);  // Phase 2C H3: MUST synchronize BEFORE hipFree!
    CHECK(segments_.contains(seg_id));
    ThrowOnce(fail_next_free_, "injected segment free failure");
    segments_.erase(seg_id);
    ++free_calls;
  }

  void BindSlotPages(int slot, std::span<const int32_t> pool_page_ids, bool attach_overflow) override {
    slot_bound_pages_.at(size_t(slot)).assign(pool_page_ids.begin(), pool_page_ids.end());
    if (attach_overflow) {
      slot_bound_pages_.at(size_t(slot)).push_back(OverflowPageId(slot));
    }
    ++bind_calls;
    bind_bytes += slot_bound_pages_.at(size_t(slot)).size() * sizeof(int32_t);
    ThrowOnce(fail_next_bind_, "injected page upload failure");
    if (!pool_page_ids.empty()) ThrowOnce(fail_next_upload_, "injected page upload failure");
  }

  void CopyPageRows(int32_t dst_pool_pid, int dst_slot, int32_t src_pool_pid, int src_slot, int count) override {
    CHECK(count > 0 && dst_slot >= 0 && src_slot >= 0 && dst_slot + count <= int(kKvPageTokens) &&
          src_slot + count <= int(kKvPageTokens));
    auto& dst = PageBytesRef(dst_pool_pid);
    const auto& src = PageBytesRef(src_pool_pid);
    const size_t row_bytes = page_bytes_ / kKvPageTokens;
    std::memcpy(dst.data() + size_t(dst_slot) * row_bytes, src.data() + size_t(src_slot) * row_bytes,
                size_t(count) * row_bytes);
    synced_since_last_copy_ = false;
    ++copy_calls;
  }

  void CopyFromOverflow(int32_t dst_pool_pid, int slot, int count) override {
    CHECK(count > 0 && count <= int(kKvPageTokens));
    auto& dst = PageBytesRef(dst_pool_pid);
    const auto& src = overflow_.at(size_t(slot));
    const size_t row_bytes = page_bytes_ / kKvPageTokens;
    std::memcpy(dst.data(), src.data(), size_t(count) * row_bytes);
    synced_since_last_copy_ = false;
    ++overflow_promote_calls;
  }

  void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) override {
    ThrowOnce(fail_next_extract_, "injected page read failure");
    const auto& src = PageBytesRef(pool_pid);
    std::memcpy(dst_host, src.data(), page_bytes_);
    ++extract_calls;
  }

  void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) override {
    if (fail_second_restore && restore_calls == 1) throw std::runtime_error("page copy failed");
    auto& dst = PageBytesRef(pool_pid);
    std::memcpy(dst.data(), src_host, page_bytes_);
    ++restore_calls;
  }

  bool SaveRecurrentCheckpoint(int slot, uint8_t* dst_host) override {
    if (refuse_next_save_gdn_) {
      refuse_next_save_gdn_ = false;
      return false;
    }
    const auto& g = slot_gdn_.at(size_t(slot));
    last_save_target_byte = dst_host[0];
    std::memcpy(dst_host, g.data(), gdn_bytes_);
    ++save_gdn_calls;
    return true;
  }

  // As Engine::SavePagedCut: the copy serves the position that the engine sealed, once.
  bool SaveRecurrentCut(int, uint8_t* dst_host, size_t token_pos) override {
    if (!cut || !cut_pos || std::exchange(cut_pos, size_t(0)) != token_pos) return false;
    std::memcpy(dst_host, cut, gdn_bytes_);
    ++save_cut_calls;
    return true;
  }

  void RestoreRecurrentCheckpoint(int slot, const uint8_t* src_host) override {
    if (fail_checkpoint_restore) throw std::runtime_error("checkpoint copy failed");
    auto& g = slot_gdn_.at(size_t(slot));
    std::memcpy(g.data(), src_host, gdn_bytes_);
    ++restore_gdn_calls;
  }

  bool CopyRecurrentState(int dst_slot, int src_slot) override {
    if (fail_state_copy) throw std::runtime_error("state copy failed");
    if (refuse_state_copy) return false;
    slot_gdn_.at(size_t(dst_slot)) = slot_gdn_.at(size_t(src_slot));
    return true;
  }

  void Synchronize() override {
    synced_since_last_copy_ = true;
    ++sync_calls;
  }

  // Test helpers to stamp deterministic patterns into pages and recurrent state.
  void WriteRow(int slot, size_t pos, uint8_t value) {
    CHECK(page_bytes_ == kKvPageTokens);
    const auto pid = BoundPages(slot).at(pos / kKvPageTokens);
    auto& page = pid == OverflowPageId(slot) ? overflow_.at(size_t(slot)) : PageBytesRef(pid);
    page[pos % kKvPageTokens] = value;
  }
  void StampPage(int32_t pool_pid, uint8_t tag) {
    auto& p = PageBytesRef(pool_pid);
    for (size_t i = 0; i < p.size(); ++i) p[i] = static_cast<uint8_t>((tag + i * 13) & 0xff);
  }
  void StampOverflow(int slot, uint8_t tag) {
    auto& p = overflow_.at(size_t(slot));
    for (size_t i = 0; i < p.size(); ++i) p[i] = static_cast<uint8_t>((tag + i * 7) & 0xff);
  }
  void StampGdn(int slot, uint8_t tag) {
    auto& g = slot_gdn_.at(size_t(slot));
    for (size_t i = 0; i < g.size(); ++i) g[i] = static_cast<uint8_t>((tag + i * 5) & 0xff);
  }
  const std::vector<uint8_t>& ReadPage(int32_t pool_pid) { return PageBytesRef(pool_pid); }
  const std::vector<uint8_t>& ReadGdn(int slot) const { return slot_gdn_.at(size_t(slot)); }
  const std::vector<int32_t>& BoundPages(int slot) const { return slot_bound_pages_.at(size_t(slot)); }

  bool fail_next_alloc_ = false;
  bool fail_second_restore = false, fail_checkpoint_restore = false;
  bool fail_next_bind_ = false;
  bool fail_next_upload_ = false;  // an empty table needs no upload, so it cannot fail
  bool fail_next_free_ = false, fail_next_extract_ = false;
  bool fail_state_copy = false, refuse_state_copy = false;
  size_t bind_bytes = 0;
  bool refuse_next_save_gdn_ = false;
  const uint8_t* cut = nullptr;  // the engine's copy of the state inside its last launch (PagedCutCopies)
  size_t cut_pos = 0;            // the position that the copy holds (0: none)
  int save_cut_calls = 0;
  int last_save_target_byte = -1;  // the first byte of the save target before the copy
  bool synced_since_last_copy_ = true;
  int alloc_calls = 0, free_calls = 0, bind_calls = 0, copy_calls = 0, overflow_promote_calls = 0;
  int extract_calls = 0, restore_calls = 0, save_gdn_calls = 0, restore_gdn_calls = 0, sync_calls = 0;

 private:
  static void ThrowOnce(bool& fault, const char* message) {
    if (std::exchange(fault, false)) throw std::runtime_error(message);
  }

  int32_t OverflowPageId(int slot) const noexcept {
    return int32_t((kQsaOverflowSegId << kQsaSegShift) | uint32_t(slot));
  }

  std::vector<uint8_t>& PageBytesRef(int32_t pool_pid) {
    CHECK(pool_pid >= 0 && pages_per_seg_ > 0);
    const uint32_t seg = uint32_t(pool_pid) / pages_per_seg_;
    const uint32_t loc = uint32_t(pool_pid) % pages_per_seg_;
    CHECK(segments_.contains(seg) && loc < pages_per_seg_);
    return segments_.at(seg).at(loc);
  }

  size_t page_bytes_ = 0;
  size_t gdn_bytes_ = 0;
  uint32_t pages_per_seg_ = 0;
  uint32_t max_segs_ = 0;
  int max_slots_ = 0;
  std::map<uint32_t, std::vector<std::vector<uint8_t>>> segments_;
  std::vector<std::vector<uint8_t>> overflow_;
  std::vector<std::vector<uint8_t>> slot_gdn_;
  std::vector<std::vector<int32_t>> slot_bound_pages_;
};

inline void CheckBinding(const QsaUnifiedKvController& ctrl, const MockQsaKvSlab& slab, int slot) {
  auto expected = ctrl.SlotPages(slot);
  if (ctrl.SlotActive(slot)) expected.push_back(int32_t((kQsaOverflowSegId << kQsaSegShift) | uint32_t(slot)));
  CHECK(slab.BoundPages(slot) == expected);
}

}  // namespace crucible
