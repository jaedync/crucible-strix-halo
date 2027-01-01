// Bounded least-recently-used cache for instantiated forward graphs.
// Pure host C++ (no HIP), so CPU CI tests the key and eviction rules.
//
// A key holds every device base address that a captured graph bakes into its
// kernel arguments. A lookup therefore matches only when the live objects hold
// the same allocations, with the same layout, as at capture time.
#pragma once

#include "geometry.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <stdexcept>
#include <utility>

namespace crucible::inkling2 {

inline constexpr int kMaxGraphForwardTokens = 8;      // AR (1) and verify (2..8) shapes.
inline constexpr size_t kDefaultMaxForwardGraphs = 32;  // 8 shapes x 2 h_cur parities x 2 modes.

struct ForwardGraphKey {
  int n_tokens = 0;
  int logits_mode = 0;
  int kv_splits = 0;
  Inkling2Route route;  // The router and expert launches capture the active count and normalization.
  bool bf16_act = false;
  int kv_elem_bytes = 4;      // Selects the KV kernels and fixes the row offsets inside the KV arena.
  bool numerics_exact = false;
  uintptr_t weights = 0;      // Inkling2DeviceWeights identity (bound at construction).
  uintptr_t kv_base = 0;      // Inkling2DeviceState::kv_arena.base
  uintptr_t page_table = 0;   // The entries can change between launches.
  uintptr_t conv_base = 0;    // Inkling2DeviceState::conv_arena.base
  int max_ctx = 0;            // Fixes the slot offsets inside both state arenas.
  uintptr_t ws_base = 0;      // Inkling2DeviceWorkspace::pool_arena.base
  uintptr_t screen = 0;       // The table and scratch allocations stay fixed for this screen.
  int ws_max_tokens = 0;      // Fixes the buffer offsets inside the workspace pool.
  int ws_max_logit_rows = 0;
  uintptr_t h_cur = 0;        // Start parity of the h_cur/h_next ping-pong.
  uintptr_t h_next = 0;
  uintptr_t draft_rows = 0;
  int draft_num_taps = 0;
  std::array<int, 8> draft_tap_ids = {};
  uintptr_t taps = 0;         // MTP tap buffer, or 0.
  uintptr_t verify_conv = 0;  // Verification staging arenas, or 0.
  uintptr_t verify_swa = 0;
  int verify_rows = 0;
  uintptr_t pos_dev = 0;      // Device position word that the graph reads.
  uintptr_t lookahead_progress = 0;  // Device cursor that the graph advances, or 0 when disabled.
  uintptr_t ablate = 0;       // FamilyDeviceAblation identity, or 0 when disabled/stock.
  uint64_t ablate_stock_mask = 0;

  // Ordered allocations and capacities distinguish ragged slot groups from one sequence.
  std::array<uintptr_t, kMaxGraphForwardTokens> slot_kv{}, slot_conv{}, slot_page_table{};
  std::array<int, kMaxGraphForwardTokens> slot_ctx{}, slot_splits{};

  friend bool operator==(const ForwardGraphKey&, const ForwardGraphKey&) = default;
};

// Graph exec handles are opaque pointers. The cache owns each handle and
// calls the destroy function exactly once: on eviction, Clear() or destruction.
template <class Handle, class Extra>
class BoundedGraphCache {
 public:
  struct CachedGraph {
    ForwardGraphKey key;
    Handle handle;
    Extra extra;
  };
  struct Stats {
    size_t captures = 0;
    size_t replays = 0;
    size_t evictions = 0;
  };

  BoundedGraphCache(size_t capacity, std::function<void(Handle)> destroy)
      : capacity_(capacity), destroy_(std::move(destroy)) {
    if (capacity_ == 0 || !destroy_) throw std::invalid_argument("inkling2: graph cache needs capacity and destroy");
  }
  BoundedGraphCache(const BoundedGraphCache&) = delete;
  BoundedGraphCache& operator=(const BoundedGraphCache&) = delete;
  ~BoundedGraphCache() { Clear(); }

  // Returns the entry and marks it most recently used, or nullptr.
  CachedGraph* Find(const ForwardGraphKey& key) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->key == key) {
        entries_.splice(entries_.begin(), entries_, it);
        ++stats_.replays;
        return &entries_.front();
      }
    }
    return nullptr;
  }

  // Takes ownership of `handle`. Evicts the least recently used entry when full.
  CachedGraph& Insert(const ForwardGraphKey& key, Handle handle, Extra extra) {
    for (const CachedGraph& e : entries_) {
      if (e.key == key) {
        destroy_(handle);
        throw std::logic_error("inkling2: duplicate forward graph key");
      }
    }
    while (entries_.size() >= capacity_) {
      destroy_(entries_.back().handle);
      entries_.pop_back();
      ++stats_.evictions;
    }
    entries_.push_front(CachedGraph{key, handle, std::move(extra)});
    ++stats_.captures;
    return entries_.front();
  }

  void Clear() {
    for (CachedGraph& e : entries_) destroy_(e.handle);
    entries_.clear();
  }

  size_t size() const { return entries_.size(); }
  size_t capacity() const { return capacity_; }
  const Stats& stats() const { return stats_; }

 private:
  size_t capacity_;
  std::function<void(Handle)> destroy_;
  std::list<CachedGraph> entries_;
  Stats stats_;
};

}  // namespace crucible::inkling2
