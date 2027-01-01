// SPDX-License-Identifier: Apache-2.0
// Pure-host bounded LRU cache for HIP forward and DFlash2 graphs in Muse-Glimmer-1.5-30B.
// Zero HIP dependency so CPU unit tests verify key equality, LRU eviction, and state invalidation.
#pragma once

#include "dflash_geometry.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <stdexcept>
#include <utility>

namespace crucible::muse_glimmer {

inline constexpr int kMaxGraphSlots = 8;
inline constexpr int kMaxGraphRowsPerSlot = 32;  // covers AR (1), linear DFlash2 (<=16), 31-node tree (<=32)
inline constexpr size_t kDefaultMaxForwardGraphs = 48;
inline constexpr size_t kDefaultMaxDFlashGraphs = 16;

// Quantizes long-context B=1 split-KV count into 4 stable buckets so one captured graph
// covers thousands of consecutive decode positions without re-capturing.
inline constexpr int MuseGraphKvSplitBucket(int k_len) noexcept {
  if (k_len < 1024) return 0;
  if (k_len < 2048) return 4;
  if (k_len < 4096) return 8;
  return 16;
}

struct MuseForwardGraphKey {
  bool is_slots = false;
  int n_slots = 1;
  int rows_per_slot = 1;
  int packed_rows = 0;  // Graph grid depends on the sum, offsets live in SlotMeta8.
  int logits_mode = 0;
  bool bf16_act = false;
  int kv_elem_bytes = 2;
  bool numerics_exact = false;
  int kv_splits = 0;  // single-slot R=1 bucket: 0, 4, 8, or 16
  bool has_stage = false;
  bool has_tree = false;
  uintptr_t weights = 0;
  uintptr_t ws_base = 0;
  int ws_max_tokens = 0;
  int ws_max_logit_rows = 0;
  uintptr_t taps_rows = 0;
  int draft_num_taps = 0;
  std::array<int, kDFlashMaxTaps> draft_tap_ids = {};
  uintptr_t pos_dev = 0;   // single-slot device pos0 word
  uintptr_t meta_dev = 0;  // multi-slot device SlotMeta8 struct

  // Per-slot device arenas and capacities baked into kernel arguments.
  std::array<uintptr_t, kMaxGraphSlots> slot_kv = {};
  std::array<uintptr_t, kMaxGraphSlots> slot_page_table = {};
  std::array<uintptr_t, kMaxGraphSlots> slot_stage = {};
  std::array<int, kMaxGraphSlots> slot_max_ctx = {};
  std::array<int, kMaxGraphSlots> slot_swa_cap = {};
  std::array<int, kMaxGraphSlots> slot_stage_max_rows = {};

  friend bool operator==(const MuseForwardGraphKey&, const MuseForwardGraphKey&) = default;
};

struct MuseDFlashGraphKey {
  int batch = 1;
  int block_size = 16;
  bool numerics_exact = false;
  uintptr_t draft_weights = 0;
  uintptr_t target_weights = 0;
  uintptr_t draft_ws_base = 0;
  uintptr_t target_ws_base = 0;
  uintptr_t meta_dev = 0;
  std::array<uintptr_t, kMaxGraphSlots> ring_arena = {};

  friend bool operator==(const MuseDFlashGraphKey&, const MuseDFlashGraphKey&) = default;
};

template <class Key, class Handle>
class MuseBoundedGraphCache {
 public:
  struct CachedGraph {
    Key key;
    Handle handle;
  };
  struct Stats {
    size_t captures = 0;
    size_t replays = 0;
    size_t evictions = 0;
    size_t invalidations = 0;
  };

  MuseBoundedGraphCache(size_t capacity, std::function<void(Handle)> destroy)
      : capacity_(capacity), destroy_(std::move(destroy)) {
    if (capacity_ == 0 || !destroy_) {
      throw std::invalid_argument("muse_glimmer: graph cache requires positive capacity and destroy callback");
    }
  }
  MuseBoundedGraphCache(const MuseBoundedGraphCache&) = delete;
  MuseBoundedGraphCache& operator=(const MuseBoundedGraphCache&) = delete;
  ~MuseBoundedGraphCache() { Clear(); }

  CachedGraph* Find(const Key& key) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->key == key) {
        entries_.splice(entries_.begin(), entries_, it);
        ++stats_.replays;
        return &entries_.front();
      }
    }
    return nullptr;
  }

  CachedGraph& Insert(const Key& key, Handle handle) {
    for (const auto& e : entries_) {
      if (e.key == key) {
        destroy_(handle);
        throw std::logic_error("muse_glimmer: duplicate graph cache key");
      }
    }
    while (entries_.size() >= capacity_) {
      destroy_(entries_.back().handle);
      entries_.pop_back();
      ++stats_.evictions;
    }
    entries_.push_front(CachedGraph{key, handle});
    ++stats_.captures;
    return entries_.front();
  }

  template <class Pred>
  size_t EvictIf(Pred&& pred) {
    size_t removed = 0;
    for (auto it = entries_.begin(); it != entries_.end();) {
      if (pred(it->key)) {
        destroy_(it->handle);
        it = entries_.erase(it);
        ++removed;
        ++stats_.invalidations;
      } else {
        ++it;
      }
    }
    return removed;
  }

  void Clear() {
    for (auto& e : entries_) destroy_(e.handle);
    entries_.clear();
  }

  size_t size() const noexcept { return entries_.size(); }
  size_t capacity() const noexcept { return capacity_; }
  const Stats& stats() const noexcept { return stats_; }

 private:
  size_t capacity_;
  std::function<void(Handle)> destroy_;
  std::list<CachedGraph> entries_;
  Stats stats_;
};

}  // namespace crucible::muse_glimmer
