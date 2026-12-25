// KvPagePool members: dynamic segment expansion, idle cold expiration, tail retirement, and relocation.
#pragma once

#include "kv_page_pool.h"

namespace crucible {

inline bool KvPagePool::CanIdleShrinkTailSegment() const noexcept {
  if (!WithinIdleShrinkCap() || retiring_seg_) return false;
  const auto& tail = segments_.back();
  if (tail.pages_cold != tail.pages_expired) return false;
  // In-flight spills can leave too few free destinations. Never evict a prefix to relocate active pages.
  return counts_.free_pages - tail.pages_free >= tail.pages_active;
}

// #297: marks the cold pages that no request used for cold_max_idle_seconds. Marked pages stay cached until idle
// contraction or an allocation needs them. The age counts from the first call that sees the page cold, so a page
// never expires early. The scan reads each page, so it runs at most once a second.
inline void KvPagePool::ExpireColdPages(double now_s) noexcept {
  if (config_.cold_max_idle_seconds <= 0.0 || now_s - last_expire_scan_s_ < 1.0) return;
  last_expire_scan_s_ = now_s;
  for (size_t pid = 0; pid < pages_.size(); ++pid) {
    PageDesc& page = pages_[pid];
    if (page.state != PageState::ColdCached || page.expired) continue;
    if (page.cold_since_s < 0.0) page.cold_since_s = now_s;
    if (now_s - page.cold_since_s < config_.cold_max_idle_seconds) continue;
    page.expired = true;
    ++expired_cold_pages_;
    ++SegmentForPage(static_cast<int32_t>(pid)).pages_expired;
  }
}

inline bool KvPagePool::CanShrinkTailSegment() const noexcept {
  if (retiring_seg_.has_value()) return false;
  if (segments_.size() <= min_segments_) return false;
  const uint32_t tail_id = static_cast<uint32_t>(segments_.size()) - 1;
  const uint32_t remaining_cap = tail_id * pages_per_segment_;
  const uint32_t spilling_outside_tail = counts_.spilling_pages >= segments_[tail_id].pages_spilling
                                             ? counts_.spilling_pages - segments_[tail_id].pages_spilling
                                             : 0;
  return uint64_t(counts_.active_unique_pages) + uint64_t(spilling_outside_tail) <= uint64_t(remaining_cap);
}

// Begins retiring the highest active segment: freezes allocations to it, evicts cold subtrees
// touching it (spilling cold leaves in the retiring segment if allow_spill_cold), and relocates
// every active page in it to non-retiring segments. Caller must execute GPU copies for
// res.relocations, rebind res.remapped_seq_ids, synchronize GPU, and then call FinalizeShrinkTailSegment.
inline ShrinkResult KvPagePool::BeginShrinkTailSegment(PoolClock clock, bool allow_spill_cold, ShrinkReason reason) {
  ShrinkResult res;
  if (!CanShrinkTailSegment() || (reason == ShrinkReason::Idle && !CanIdleShrinkTailSegment())) return res;
  const uint64_t before = stats_.cold_evictions;
  const uint32_t tail_id = TailSegmentId();
  segments_[tail_id].state = SegmentState::Retiring;
  retiring_seg_ = tail_id;
  res.started = true;
  res.segment_id = tail_id;

  const int32_t seg_begin = static_cast<int32_t>(tail_id * pages_per_segment_);
  const int32_t seg_end = seg_begin + static_cast<int32_t>(pages_per_segment_);

  // Step 1: Evict all ColdCached pages residing in the retiring segment (bottom-up subtree detach).
  for (int32_t pid = seg_begin; pid < seg_end; ++pid) {
    if (pages_[static_cast<size_t>(pid)].state != PageState::ColdCached) continue;
    const uint32_t nid = pages_[static_cast<size_t>(pid)].tree_node;
    if (nid != kInvalidTreeNode) {
      EvictColdSubtree(nid, tail_id, clock, allow_spill_cold);
    }
  }

  // Step 2: Relocate every Active page in the retiring segment into free pages in segments < tail_id.
  std::unordered_set<uint64_t> remapped_set;
  for (int32_t src_pid = seg_begin; src_pid < seg_end; ++src_pid) {
    if (pages_[static_cast<size_t>(src_pid)].state != PageState::Active) continue;
    const int32_t dst_pid = AllocateOneFreePageOutsideRetiring(clock);
    if (dst_pid == kInvalidPageId) {
      // Should never happen because CanShrinkTailSegment verified active + spilling_outside <= remaining_cap.
      break;
    }
    RelocateActivePage(src_pid, dst_pid, remapped_set);
    res.relocations.push_back(PageRelocationDesc{src_pid, dst_pid, kKvPageTokens});
  }
  res.remapped_seq_ids.assign(remapped_set.begin(), remapped_set.end());
  std::sort(res.remapped_seq_ids.begin(), res.remapped_seq_ids.end());

  const SegmentDesc& tail = segments_[tail_id];
  res.ready_to_finalize = (tail.pages_active == 0 && tail.pages_cold == 0 && tail.pages_spilling == 0 &&
                           tail.pages_free == pages_per_segment_);
  // Count descendants in other segments and any cold victims needed for relocation.
  res.cold_pages_evicted = static_cast<uint32_t>(stats_.cold_evictions - before);
  if (res.cold_pages_evicted) RecordShrinkEvictions(res, reason, clock.now_s);
  return res;
}

// Completes tail segment contraction after GPU relocation sync and async spill drain.
inline bool KvPagePool::FinalizeShrinkTailSegment(uint32_t segment_id) {
  if (!retiring_seg_.has_value() || *retiring_seg_ != segment_id) return false;
  if (segments_.empty() || segment_id != segments_.size() - 1) return false;
  const SegmentDesc& tail = segments_[segment_id];
  if (tail.pages_active != 0 || tail.pages_cold != 0 || tail.pages_spilling != 0 ||
      tail.pages_free != pages_per_segment_) {
    return false;
  }
  counts_.total_pages -= pages_per_segment_;
  counts_.free_pages -= pages_per_segment_;
  pages_.resize(counts_.total_pages);
  segments_.pop_back();
  retiring_seg_.reset();
  ++stats_.segment_shrinks;
  return true;
}

inline std::vector<SegmentSnapshot> KvPagePool::SegmentSnapshots() const {
  std::vector<SegmentSnapshot> out;
  out.reserve(segments_.size());
  for (uint32_t i = 0; i < segments_.size(); ++i) {
    const SegmentDesc& seg = segments_[i];
    uint32_t shared = 0;
    const uint32_t base = i * pages_per_segment_;
    for (uint32_t off = 0; off < pages_per_segment_; ++off) {
      const PageDesc& p = pages_[base + off];
      if (p.state == PageState::Active && p.active_ref > 1) ++shared;
    }
    out.push_back(SegmentSnapshot{
        i, seg.state, pages_per_segment_, seg.pages_active, shared, seg.pages_cold, seg.pages_spilling, seg.pages_free,
    });
  }
  return out;
}

inline uint32_t KvPagePool::AppendSegmentInternal(bool count_as_expand) {
  const uint32_t seg_id = static_cast<uint32_t>(segments_.size());
  const uint32_t base = seg_id * pages_per_segment_;
  pages_.resize(base + pages_per_segment_);
  SegmentDesc seg;
  seg.state = SegmentState::Active;
  seg.pages_free = pages_per_segment_;
  seg.free_list.reserve(pages_per_segment_);
  for (int32_t id = static_cast<int32_t>(base + pages_per_segment_) - 1; id >= static_cast<int32_t>(base); --id) {
    pages_[static_cast<size_t>(id)].state = PageState::Free;
    seg.free_list.push_back(id);
  }
  segments_.push_back(std::move(seg));
  counts_.total_pages += pages_per_segment_;
  counts_.free_pages += pages_per_segment_;
  if (count_as_expand) ++stats_.segment_expands;
  return seg_id;
}

inline void KvPagePool::RecordShrinkEvictions(const ShrinkResult& res, ShrinkReason reason, double now_s) {
  if (reason == ShrinkReason::Pressure) stats_.pressure_shrink_evicted_pages += res.cold_pages_evicted;
  if (reason == ShrinkReason::Idle) stats_.idle_shrink_evicted_pages += res.cold_pages_evicted;
  constexpr double kLogIntervalSeconds = 30.0;
  if (now_s - last_shrink_log_s_ < kLogIntervalSeconds) return;
  last_shrink_log_s_ = now_s;
  const char* label = reason == ShrinkReason::Pressure ? "pressure" : reason == ShrinkReason::Idle ? "idle" : "manual";
  std::fprintf(stderr, "kv_pool: shrink evicted %u cold pages (~%llu tokens) from segment %u "
                       "(reason=%s, cold_remaining=%u, segments=%u)\n",
               res.cold_pages_evicted, static_cast<unsigned long long>(res.cold_pages_evicted) * kKvPageTokens,
               res.segment_id, label, counts_.cold_cached_pages, AllocatedSegments() - 1);
}

inline void KvPagePool::EvictColdSubtree(uint32_t node_id, uint32_t retiring_seg_id, PoolClock clock,
                                         bool allow_spill_retiring) {
  if (node_id == kInvalidTreeNode || !nodes_[node_id].alive) return;
  // Post-order detach all cold children first so this node becomes a leaf.
  while (!nodes_[node_id].children.empty()) {
    const uint32_t child = nodes_[node_id].children.back();
    EvictColdSubtree(child, retiring_seg_id, clock, allow_spill_retiring);
  }
  TreeNode& node = nodes_[node_id];
  if (!node.alive) return;
  const int32_t page_id = node.page_id;
  PageDesc& page = pages_[static_cast<size_t>(page_id)];
  if (page.state != PageState::ColdCached) return;

  const bool is_protected = node.proven;
  RemoveFromEvictionList(node_id);
  const PageKey key = node.key;
  const auto evicted_ckpt = DetachColdLeafNode(node_id);
  page.tree_node = kInvalidTreeNode;
  page.partial_len = 0;
  ++stats_.cold_evictions;

  const bool in_retiring = (SegmentIndex(page_id) == retiring_seg_id);
  if (in_retiring && allow_spill_retiring) {
    SpillTicket ticket;
    const SpillDecision decision =
        spill_budget_.TryEnqueue(config_.page_bytes, clock.now_s, clock.day_id, clock.nvme_temp_c, ticket);
    if (decision == SpillDecision::Enqueue) {
      ClearColdAge(page_id);
      page.state = PageState::Spilling;
      --counts_.cold_cached_pages;
      ++counts_.spilling_pages;
      SegmentDesc& seg = SegmentForPage(page_id);
      --seg.pages_cold;
      ++seg.pages_spilling;
      spilling_.emplace(page_id, SpillingEntry{key, ticket});
      enqueued_spills_.push_back(EnqueuedSpillDesc{page_id, key, evicted_ckpt, is_protected});
      ++stats_.spills_enqueued;
      return;
    }
  }
  TransitionColdToFree(page_id);
}

inline int32_t KvPagePool::PopLowestFreePage() noexcept {
  for (uint32_t s = 0; s < segments_.size(); ++s) {
    SegmentDesc& seg = segments_[s];
    if (seg.state != SegmentState::Active || seg.free_list.empty()) continue;
    const int32_t pid = seg.free_list.back();
    seg.free_list.pop_back();
    --seg.pages_free;
    return pid;
  }
  return kInvalidPageId;
}

inline int32_t KvPagePool::AllocateOneFreePageOutsideRetiring(PoolClock clock) {
  while (AllocatableFreePages() == 0 && ColdLeafCount() > 0) {
    EvictOneColdLeaf(clock, /*allow_spill=*/false);
  }
  const int32_t dst_pid = PopLowestFreePage();
  if (dst_pid == kInvalidPageId) return kInvalidPageId;
  --counts_.free_pages;
  ++counts_.active_unique_pages;
  ++SegmentForPage(dst_pid).pages_active;
  return dst_pid;
}

inline void KvPagePool::RelocateActivePage(int32_t src_pid, int32_t dst_pid,
                                           std::unordered_set<uint64_t>& remapped_set) {
  PageDesc& src = pages_[static_cast<size_t>(src_pid)];
  PageDesc& dst = pages_[static_cast<size_t>(dst_pid)];
  dst = src;
  if (dst.tree_node != kInvalidTreeNode) {
    nodes_[dst.tree_node].page_id = dst_pid;
  }
  for (auto& [seq_id, seq] : sequences_) {
    for (int32_t& pid : seq.page_ids) {
      if (pid == src_pid) {
        pid = dst_pid;
        seq.mapping_generation = ++mapping_nonce_;
        remapped_set.insert(seq_id);
      }
    }
  }
  src.state = PageState::Free;
  src.active_ref = 0;
  src.tree_node = kInvalidTreeNode;
  src.partial_len = 0;
  SegmentDesc& src_seg = SegmentForPage(src_pid);
  --src_seg.pages_active;
  ++src_seg.pages_free;
  src_seg.free_list.push_back(src_pid);
  --counts_.active_unique_pages;
  ++counts_.free_pages;
  ++stats_.page_relocations;
}

}  // namespace crucible
