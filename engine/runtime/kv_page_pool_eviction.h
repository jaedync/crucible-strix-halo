// Cold-leaf selection for demand allocations in the unified KV pool.
#pragma once

#include "kv_page_pool.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>

namespace crucible {

inline KvPagePool::CheckpointRetention KvPagePool::Retention(const TreeNode& node) const {
  if (!node.gdp_checkpoint) return CheckpointRetention::Missing;
  if (!checkpoint_retention_) return CheckpointRetention::Resident;
  return checkpoint_retention_(node.gdp_checkpoint->checkpoint_id);
}

// Price the suffix back to the previous checkpoint. A branch or an active
// lease still needs the common pages. Bound the walk to 65,536 tokens.
// `states` holds the partial states for all prices of one victim, from the first price that needs them.
inline double KvPagePool::RecoveryPrice(uint32_t node_id, bool grid, const TailCharge& tails,
                                        std::optional<TailStates>& states) const {
  const auto& leaf = nodes_[node_id];
  constexpr size_t kMaxPages = 1024;
  std::array<uint32_t, kMaxPages> path;
  path[0] = node_id;
  size_t pages = 1, exclusive = 1;
  for (auto at = leaf.parent; at != kInvalidTreeNode && pages < kMaxPages; at = nodes_[at].parent) {
    const auto& parent = nodes_[at];
    if (Retention(parent) != CheckpointRetention::Missing) break;
    if (exclusive == pages && parent.children.size() == 1 && !pages_[parent.page_id].active_ref) ++exclusive;
    path[pages++] = at;
  }
  size_t rows = pages * kKvPageTokens;
  if (list_tail_states_ && pages > 1) {
    if (!states) list_tail_states_(states.emplace());
    const size_t depth = grid ? leaf.gdp_checkpoint->token_pos / kKvPageTokens : tails.full_pages;
    for (TailState& state : *states) {
      if (state.full_pages >= depth || depth - state.full_pages >= pages) continue;
      const size_t distance = depth - state.full_pages;
      if (!state.node) state.node = FindNode(*state.last_full_key);
      if (*state.node != path[distance]) continue;
      exclusive = std::min(exclusive, distance);
      // A longer suffix would read past the tokens of the page.
      if (state.suffix.size() < kKvPageTokens &&
          std::equal(state.suffix.begin(), state.suffix.end(), nodes_[path[distance - 1]].tokens.begin())) {
        rows = std::min(rows, distance * kKvPageTokens - state.suffix.size());
      }
    }
  }
  // Each off-grid continuation also loses its restore point when its last full page leaves.
  const double bytes = double(exclusive) * double(PageBytes()) + tails.bytes +
                       (grid ? double(leaf.gdp_checkpoint->bytes) : 0.0);
  const double work = double(rows) * double(tails.count + grid) + double(tails.suffix_rows);
  return work / std::max(1.0, bytes);
}

// Look for a leaf that costs no replay before walking any ancestors. Under
// pressure a single checkpoint can stay at the front for many allocations
// while the pool releases the pages of a different conversation behind it.
inline std::list<uint32_t>::iterator KvPagePool::AllocationVictim(std::list<uint32_t>& leaves) const {
  auto victim = leaves.begin();
  const auto& first = nodes_[*victim];
  if (leaves.size() == 1 || pages_[first.page_id].expired) return victim;
  if (!tail_charge_ && !first.hot_large && !first.gdp_checkpoint) return victim;

  struct Candidate {
    std::list<uint32_t>::iterator it;
    bool grid;
    TailCharge tails;
  };
  constexpr size_t kLookahead = 32;
  std::array<Candidate, kLookahead + 1> candidates;
  size_t count = 0;
  bool only_hinted = true;
  auto free_hint = leaves.end();
  auto it = victim;
  for (size_t i = 0; i <= kLookahead && it != leaves.end(); ++i, ++it) {
    const auto& leaf = nodes_[*it];
    const auto retention = Retention(leaf);
    const bool hinted = leaf.hot_large || retention == CheckpointRetention::Shared;
    if (hinted && (!only_hinted || free_hint != leaves.end())) continue;
    if (!hinted && only_hinted) {
      count = 0;  // A hint protects a leaf only if there is another choice.
      only_hinted = false;
    }
    const bool grid = retention != CheckpointRetention::Missing;
    const auto tails = tail_charge_ ? tail_charge_(leaf.key) : TailCharge{};
    if (!grid && !tails.count) {
      if (!hinted) return it;
      free_hint = it;
      continue;
    }
    candidates[count++] = {it, grid, tails};
  }

  if (only_hinted && free_hint != leaves.end()) return free_hint;
  if (count == 1) return candidates[0].it;
  double best = std::numeric_limits<double>::infinity();
  std::optional<TailStates> states;
  for (size_t i = 0; i < count; ++i) {
    const auto& c = candidates[i];
    const double price = RecoveryPrice(*c.it, c.grid, c.tails, states);
    if (price < best) {
      best = price;
      victim = c.it;
    }
  }
  return victim;
}

inline EvictResult KvPagePool::EvictOneColdLeaf(PoolClock clock, bool allow_spill, EvictOrder order) {
  EvictResult out;
  if (ColdLeafCount() == 0) return out;
  out.from_probation = NextVictimIsUnproven(order);
  auto& leaves = out.from_probation ? probation_leaves_ : protected_leaves_;
  auto victim = order == EvictOrder::LeastRecentlyUsed ? leaves.begin() : AllocationVictim(leaves);
  const uint32_t node_id = *victim;
  if (allow_spill) {
    const auto& checkpoint = nodes_[node_id].gdp_checkpoint;
    // Background eviction can wait for checkpoint space. Urgent allocation remains nonblocking.
    if (checkpoint && spill_budget_.CheckpointQueueBusy(checkpoint->bytes)) {
      QueueWriteThrough(node_id);
      return EvictResult{};
    }
  }
  const LeafGap gap{out.from_probation ? EvictionTier::Probation : EvictionTier::Protected, leaves.erase(victim)};
  ++(out.from_probation ? stats_.probation_evictions : stats_.protected_evictions);

  TreeNode& node = nodes_[node_id];
  node.in_eviction_list = EvictionTier::None;
  const int32_t page_id = node.page_id;
  const PageKey key = node.key;
  out.evicted_gdp_checkpoint = DetachColdLeafNode(node_id, gap);

  PageDesc& page = pages_[static_cast<size_t>(page_id)];
  page.tree_node = kInvalidTreeNode;
  page.partial_len = 0;

  out.evicted = true;
  out.page_id = page_id;
  ++stats_.cold_evictions;

  if (!allow_spill) {
    TransitionColdToFree(page_id);
    out.bypassed_spill = true;
    ++stats_.urgent_spill_bypasses;
    return out;
  }

  SpillTicket ticket;
  const SpillDecision decision =
      spill_budget_.TryEnqueue(config_.page_bytes, clock.now_s, clock.day_id, clock.nvme_temp_c, ticket);
  out.spill_decision = decision;

  if (decision == SpillDecision::Enqueue) {
    ClearColdAge(page_id);
    page.state = PageState::Spilling;
    --counts_.cold_cached_pages;
    ++counts_.spilling_pages;
    SegmentDesc& seg = SegmentForPage(page_id);
    --seg.pages_cold;
    ++seg.pages_spilling;
    spilling_.emplace(page_id, SpillingEntry{key, ticket});
    enqueued_spills_.push_back(EnqueuedSpillDesc{page_id, key, out.evicted_gdp_checkpoint, !out.from_probation});
    ++stats_.spills_enqueued;
  } else {
    TransitionColdToFree(page_id);
  }
  return out;
}

}  // namespace crucible
