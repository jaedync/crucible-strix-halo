#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace crucible::engram {

// Keep immutable Engram rows, not whole SSD pages (MIT gufo-org/gufo#2047).
// Store each way separately so sparse fills touch only part of the slab.
template <size_t RowPayloadBytes, class Payload = std::array<uint8_t, RowPayloadBytes>,
          size_t BudgetBytes = 254u << 20>
class RawRowCache {
 public:
  using Row = Payload;
  static_assert(RowPayloadBytes == sizeof(Row) && std::is_trivially_copyable_v<Row>);
  static constexpr size_t kWays = 4;
  static constexpr size_t kStripes = 4096;

 private:
  struct Entry {
    int64_t row;
    int layer;
    Row bytes;
  };
  struct Set {
    uint8_t used, next;
  };
  static constexpr size_t kOverhead = kStripes * sizeof(std::mutex) + alignof(Entry) - 1;
  static_assert(BudgetBytes > kOverhead);

 public:
  static constexpr size_t kSets = (BudgetBytes - kOverhead) / (kWays * sizeof(Entry) + sizeof(Set));
  static_assert(kSets > 0);

  // A null destination checks a hint without copying data or counting a hit.
  bool Find(int layer, int64_t row, Row* dst) {
    const size_t set = Index(layer, row);
    std::lock_guard guard(locks_[set % kStripes]);
    const auto* entry = Probe(set, layer, row);
    if (!entry) return false;
    if (dst) *dst = entry->bytes;
    return true;
  }

  void Insert(int layer, int64_t row, const Row& bytes) {
    const size_t set = Index(layer, row);
    std::lock_guard guard(locks_[set % kStripes]);
    // Workers do not hold locks across pread. Another miss can finish first.
    if (Probe(set, layer, row)) return;
    auto& state = sets_[set];
    entries_[state.next][set] = {row, layer, bytes};
    state.next = (state.next + 1) % kWays;
    if (state.used < kWays) ++state.used;
  }

 private:
  static size_t Index(int layer, int64_t row) noexcept {
    return (static_cast<uint64_t>(row) + static_cast<uint64_t>(layer) * 0x9e3779b9u) % kSets;
  }

  const Entry* Probe(size_t set, int layer, int64_t row) const noexcept {
    for (unsigned way = 0; way < sets_[set].used; ++way) {
      const auto& entry = entries_[way][set];
      if (entry.row == row && entry.layer == layer) return &entry;
    }
    return nullptr;
  }

  std::mutex locks_[kStripes];
  Set sets_[kSets]{};
  Entry entries_[kWays][kSets];  // Only read ways below used. Do not zero the slab at Open.
};

}  // namespace crucible::engram
