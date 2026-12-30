// Cold-leaf selection for demand allocations in the unified KV pool.
#pragma once

#include "kv_page_pool.h"

namespace crucible {

inline KvPagePool::CheckpointRetention KvPagePool::Retention(const TreeNode& node) const {
  if (!node.gdp_checkpoint) return CheckpointRetention::Missing;
  if (!checkpoint_retention_) return CheckpointRetention::Resident;
  return checkpoint_retention_(node.gdp_checkpoint->checkpoint_id);
}

// Within one model, replay time is proportional to rows. Price the marginal suffix, not the
// entire prompt. Another branch or an active lease still needs the common pages. Bound both
// walks so a long chat cannot add an unbounded scan to every demand allocation.
inline std::pair<bool, double> KvPagePool::RecoveryPrice(const TreeNode& leaf) const {
  const auto retention = Retention(leaf);
  const bool grid = retention != CheckpointRetention::Missing;
  const auto tails = tail_charge_ ? tail_charge_(leaf.key) : TailCharge{};
  if (!grid && !tails.count) return {leaf.hot_large, 0.0};
  constexpr size_t kMaxPages = 128;
  size_t pages = 1, exclusive = 1;
  for (auto at = leaf.parent; at != kInvalidTreeNode && pages < kMaxPages; at = nodes_[at].parent) {
    const auto& parent = nodes_[at];
    if (Retention(parent) != CheckpointRetention::Missing) break;
    if (exclusive == pages && parent.children.size() == 1 && !pages_[parent.page_id].active_ref) ++exclusive;
    ++pages;
  }
  // Each off-grid continuation also loses its restore point when its last full page leaves.
  const double bytes = double(exclusive) * double(PageBytes()) + tails.bytes +
                       (grid ? double(leaf.gdp_checkpoint->bytes) : 0.0);
  const double work = double(pages * kKvPageTokens) * double(tails.count + grid) + double(tails.suffix_rows);
  return {leaf.hot_large || retention == CheckpointRetention::Shared, work / std::max(1.0, bytes)};
}

// Leaf-only eviction preserves every ancestor of a shared checkpoint. Hints are preferences,
// not pins: a full pool must still make progress when every leaf has a queued consumer.
inline std::list<uint32_t>::iterator KvPagePool::AllocationVictim(std::list<uint32_t>& leaves) const {
  auto victim = leaves.begin();
  const auto& first = nodes_[*victim];
  if (pages_[first.page_id].expired || (!tail_charge_ && !first.hot_large && !first.gdp_checkpoint)) return victim;
  auto best = RecoveryPrice(first);
  auto next = victim;
  constexpr int kLookahead = 32;
  for (int i = 0; i < kLookahead && ++next != leaves.end(); ++i) {
    if (!best.first && best.second == 0) break;
    const auto price = RecoveryPrice(nodes_[*next]);
    if (price < best) {
      best = price;
      victim = next;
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
  leaves.erase(victim);
  ++(out.from_probation ? stats_.probation_evictions : stats_.protected_evictions);

  TreeNode& node = nodes_[node_id];
  node.in_eviction_list = EvictionTier::None;
  const int32_t page_id = node.page_id;
  const PageKey key = node.key;
  out.evicted_gdp_checkpoint = DetachColdLeafNode(node_id);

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
