// SPDX-License-Identifier: Apache-2.0
// Physical pages are contiguous [full visit][K/V][64][channels]. A graph captures the
// address of a request's table. Relocation changes entries, never the table address.
#pragma once

#include "../runtime/paged_kv_coordinator.h"
#include "backend.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace crucible::ffi {

struct FullKvLayout {
  std::string_view family;
  uint32_t pages_per_segment;
  size_t planes, row_bytes, sliding_planes, window, convolution;

  size_t PageBytes(size_t rows) const { return rows * planes * row_bytes; }
  // A sliding-only model needs an addressable page for prefix metadata, but no tail rows.
  size_t PageBytes() const { return std::max<size_t>(1, PageBytes(kKvPageTokens)); }
  size_t FixedBytes(size_t rows) const { return std::min(rows, window) * sliding_planes * row_bytes + convolution; }
};

// A plane can be a sliding ring, a convolution history, or the live part of a page.
struct KvPlanes {
  uint8_t* base;
  size_t pitch, width, count;
  size_t Bytes() const { return width * count; }
};

class FullKvMemory {
 public:
  using Allocation = std::shared_ptr<uint8_t>;
  virtual ~FullKvMemory() = default;
  virtual Allocation Allocate(size_t bytes) {
    return Allocation(new (std::nothrow) uint8_t[bytes], std::default_delete<uint8_t[]>());
  }
  virtual std::optional<uint64_t> AvailableHostBytes() const { return std::nullopt; }
  virtual bool HasRoom(size_t bytes, uint64_t reserve) const {
    if (!reserve) return true;
    const auto available = AvailableHostBytes();
    return !available || (*available >= reserve && bytes <= *available - reserve);
  }
  virtual void Synchronize() {}
  virtual void Copy(void* dst, const void* src, size_t bytes) { std::memcpy(dst, src, bytes); }
  virtual void Transfer(KvPlanes block, uint8_t* host, bool restore) {
    for (size_t i = 0; i < block.count; ++i) {
      auto* live = block.base + i * block.pitch;
      auto* packed = host + i * block.width;
      if (restore) std::memcpy(live, packed, block.width);
      else std::memcpy(packed, live, block.width);
    }
  }
};

struct FullKvTail {
  std::optional<PageKey> last_full_key;
  StateTenant tenant;
  size_t tokens, charge;
  std::vector<int> suffix;
  std::vector<uint8_t> state;
  std::vector<uint8_t> draft{};
  int draft_rows = 0;
  CheckpointRecord record{};
  size_t TokenCount() const { return tokens; }
  std::span<const int> Suffix() const { return suffix; }
};

class FullKvStorage {
  struct Table {
    uint8_t** target = nullptr;
    size_t capacity = 0;
    std::vector<uint8_t*> mirror;
  };

 public:
  using OffGridEntry = FullKvTail;
  static constexpr std::string_view kFamilyLabel = "full attention", kBypassTag = "full-kv-private-v1";
  static constexpr bool kBindOnGrowthOnly = true;

  FullKvStorage(FullKvLayout layout, const KvSegmentControllerConfig& c, std::unique_ptr<FullKvMemory> memory)
      : layout_(layout), memory_(std::move(memory)), segment_pages_(c.pages_per_segment),
        segments_(c.max_segments), tables_(c.max_active_sequences) {
    const size_t scratch = tables_.size() * layout_.PageBytes();
    if (!memory_->HasRoom(scratch + c.initial_segments * c.segment_alloc_bytes, c.reserve_bytes))
      throw Failure(CRUCIBLE_E_REFUSED, "initial KV segments exceed the host reserve");
    overflow_ = memory_->Allocate(scratch);
    if (!overflow_) throw Failure(CRUCIBLE_E_REFUSED, "cannot allocate private KV overflow pages");
    for (uint32_t i = 0; i < c.initial_segments; ++i) {
      if (!TryAllocateSegment(i)) throw Failure(CRUCIBLE_E_REFUSED, "cannot allocate initial KV segments");
    }
  }

  bool TryAllocateSegment(uint32_t segment) {
    auto& ptr = segments_.at(segment);
    if (!ptr) ptr = memory_->Allocate(segment_pages_ * layout_.PageBytes());
    return bool(ptr);
  }
  void FreeSegment(uint32_t segment) { segments_.at(segment).reset(); }
  std::optional<uint64_t> AvailableHostBytes() const { return memory_->AvailableHostBytes(); }
  bool HasRoom(size_t bytes, uint64_t reserve) const { return memory_->HasRoom(bytes, reserve); }
  void Synchronize() { memory_->Synchronize(); }
  void Connect(int slot, uint8_t** table, int context) {
    if (!table || context <= 0) throw std::logic_error("invalid KV table");
    tables_.at(slot) = {table, KvPagePool::PagesForTokens(context), {}};
  }

  void BindSlotPages(int slot, std::span<const int32_t> pages) {
    auto& t = tables_.at(slot);
    if (pages.empty()) {
      t.mirror.clear();  // A failed restore can reattach this same table before Open returns.
      return;
    }
    if (pages.size() > t.capacity) throw std::logic_error("KV table overflow");
    const size_t n = pages.size() + 1;
    size_t first = n, last = 0;
    t.mirror.resize(n);
    for (size_t i = 0; i < n; ++i) {
      auto* ptr = i == pages.size() ? Overflow(slot) : Page(pages[i]);
      if (ptr == t.mirror[i]) continue;
      t.mirror[i] = ptr;
      first = std::min(first, i);
      last = i + 1;
    }
    if (last > first) memory_->Copy(t.target + first, t.mirror.data() + first, (last - first) * sizeof(uint8_t*));
  }

  void CopyRelocatedPage(int32_t dst, int32_t src, int) {
    memory_->Copy(Page(dst), Page(src), layout_.PageBytes());
  }
  void CopyOverflowToPage(int slot, int32_t dst, int) {
    // The destination is a fresh private page. Uncommitted rows are never read before overwrite.
    memory_->Copy(Page(dst), Overflow(slot), layout_.PageBytes());
  }
  void OnDecodeCowCopy(const CowCopyDesc&) {
    throw std::logic_error("full attention: shared writable tail");
  }
  void ExtractKvPage(int32_t page, uint8_t* dst) {
    if (!layout_.planes) *dst = 0;
    else memory_->Copy(dst, Page(page), layout_.PageBytes());
  }
  void RestoreKvPage(int32_t page, const uint8_t* src) { memory_->Copy(Page(page), src, layout_.PageBytes()); }

  void Transfer(std::span<const KvPlanes> planes, std::span<uint8_t> bytes, bool restore, size_t skip = 0) {
    for (const auto& block : planes) {
      if (!block.Bytes()) continue;
      const size_t used = (block.width + skip) * block.count;
      if (!block.base || block.width > block.pitch || used > bytes.size())
        throw std::logic_error("invalid KV checkpoint plane");
      if (skip) {
        for (size_t i = 0; i < block.count; ++i)
          memory_->Copy(block.base + i * block.pitch, bytes.data() + i * (block.width + skip), block.width);
      } else {
        memory_->Transfer(block, bytes.data(), restore);
      }
      bytes = bytes.subspan(used);
    }
    if (!bytes.empty()) throw std::logic_error("invalid KV checkpoint length");
  }
  KvPlanes Tail(int32_t page, size_t rows) {
    return {Page(page), kKvPageTokens * layout_.row_bytes, rows * layout_.row_bytes, layout_.planes};
  }

 private:
  uint8_t* Overflow(int slot) { return overflow_.get() + size_t(slot) * layout_.PageBytes(); }
  uint8_t* Page(int32_t page) {
    auto* base = segments_.at(size_t(page) / segment_pages_).get();
    if (!base) throw std::logic_error("missing full-attention segment");
    return base + (size_t(page) % segment_pages_) * layout_.PageBytes();
  }

  FullKvLayout layout_;
  std::unique_ptr<FullKvMemory> memory_;
  size_t segment_pages_;
  std::vector<FullKvMemory::Allocation> segments_;
  std::vector<Table> tables_;
  FullKvMemory::Allocation overflow_;
};

}  // namespace crucible::ffi
