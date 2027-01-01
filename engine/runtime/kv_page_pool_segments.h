// KvPagePool members: dynamic segment expansion, idle cold expiration, tail retirement, and relocation.
#pragma once

#include "kv_page_pool.h"

namespace crucible {

inline bool KvPagePool::CanIdleShrinkTailSegment() const noexcept {
  if (!WithinIdleShrinkCap() || retiring_seg_) return false;
  const auto& tail = segments_.back();
  // The active pages and the usable cold pages of the tail move. Only free pages and expired pages give them room: idle
  // contraction never evicts a usable prefix. In-flight spills can leave too little room.
  const uint32_t room = counts_.free_pages - tail.pages_free + expired_cold_pages_ - tail.pages_expired;
  return room >= tail.pages_active + tail.pages_cold - tail.pages_expired;
}

// The cold pages in the order of their ids. The counts of a segment say how many it holds, so the scan does not read a
// segment without one and leaves a segment after its last one. The caller can expire the page that Next gave.
struct KvPagePool::ColdPageScan {
  KvPagePool& pool;
  bool with_expired;
  size_t pid = 0;  // of the last page that Next gave
  size_t next = 0, segment = 0;
  size_t segment_end = 0;  // of the current segment
  uint32_t left = 0;       // pages to give before the scan leaves the current segment

  bool Next() noexcept {
    for (;;) {
      for (; left > 0 && next < segment_end; ++next) {
        const PageDesc& page = pool.pages_[next];
        if (page.state != PageState::ColdCached || (page.expired && !with_expired)) continue;
        --left;
        pid = next++;
        return true;
      }
      if (segment == pool.segments_.size()) return false;
      const SegmentDesc& seg = pool.segments_[segment];
      left = seg.pages_cold - (with_expired ? 0 : seg.pages_expired);
      next = segment++ * pool.pages_per_segment_;
      segment_end = next + pool.pages_per_segment_;
    }
  }
};

// Expires at once the cold pages that no request can resume from: a resume needs a stored checkpoint at or after the page.
// stored(checkpoint_id): the host still has the payload. off_grid_nodes: the last full page of each off-grid checkpoint.
// A prompt matches the same tokens before and after an eviction of these pages. At most one scan a second.
// Do not call it with a spill store. The disk can hold a checkpoint after a page that has nothing in RAM after it, and a
// page that a request computes again does not know what the disk has after it.
template <class Stored>
inline uint32_t KvPagePool::ExpireStrandedPages(double now_s, std::span<const uint32_t> off_grid_nodes, Stored&& stored) {
  if (now_s - last_stranded_scan_s_ < 1.0) return 0;
  last_stranded_scan_s_ = now_s;
  ++reach_scan_;
  // Each node gets its mark once, so all walks together read each node once.
  const auto reach = [&](uint32_t id) {
    for (; id != kInvalidTreeNode && nodes_[id].reach_mark != reach_scan_; id = nodes_[id].parent) {
      nodes_[id].reach_mark = reach_scan_;
    }
  };
  for (const uint32_t id : off_grid_nodes) {
    if (id < nodes_.size() && nodes_[id].alive) reach(id);
  }
  for (uint32_t id = 0; id < nodes_.size(); ++id) {
    const TreeNode& node = nodes_[id];
    if (!node.alive || node.reach_mark == reach_scan_) continue;
    if (node.gdp_checkpoint && stored(node.gdp_checkpoint->checkpoint_id)) reach(id);
  }
  uint32_t found = 0;
  for (ColdPageScan scan{*this, /*with_expired=*/true}; scan.Next();) {
    const size_t pid = scan.pid;
    PageDesc& page = pages_[pid];
    if (page.state != PageState::ColdCached || nodes_[page.tree_node].reach_mark == reach_scan_) continue;
    if (!page.expired) {
      if (page.cold_since_s < 0.0) page.cold_since_s = now_s;
      page.expired = true;
      ++expired_cold_pages_;
      ++SegmentForPage(static_cast<int32_t>(pid)).pages_expired;
      ++found;
    }
    // First in the eviction order, so that an allocation also takes these pages before a usable one. Each descendant is
    // stranded too, also one that expired by age, so no page gets an older use than its descendant for longer than this loop.
    TreeNode& node = nodes_[page.tree_node];
    if (node.last_use == 0 && !node.proven) continue;
    RemoveFromEvictionList(page.tree_node);
    node.last_use = 0;
    node.proven = false;
    AddToEvictionListIfColdLeaf(page.tree_node);
  }
  return found;
}

// #297: marks the cold pages that no request used for cold_max_idle_seconds. Marked pages stay cached until idle
// contraction or an allocation needs them. The age counts from the first call that sees the page cold, so a page
// never expires early. The scan reads many pages, so it runs at most once a second.
inline void KvPagePool::ExpireColdPages(double now_s) noexcept {
  if (config_.cold_max_idle_seconds <= 0.0 || now_s - last_expire_scan_s_ < 1.0) return;
  last_expire_scan_s_ = now_s;
  for (ColdPageScan scan{*this, /*with_expired=*/false}; scan.Next();) {
    const size_t pid = scan.pid;
    PageDesc& page = pages_[pid];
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

// Begins retiring the highest active segment: freezes allocations to it, and relocates its active and
// cold pages to non-retiring segments. Cold pages without room there leave the pool. With allow_spill_cold,
// the cold pages of the segment go to disk in place of a move. Caller must execute GPU copies for
// res.relocations, rebind res.remapped_seq_ids, synchronize GPU, and then call FinalizeShrinkTailSegment.
inline ShrinkResult KvPagePool::BeginShrinkTailSegment(PoolClock clock, bool allow_spill_cold, ShrinkReason reason) {
  ShrinkResult res;
  if (!CanShrinkTailSegment() || (reason == ShrinkReason::Idle && !CanIdleShrinkTailSegment())) return res;
  const uint64_t before = stats_.cold_evictions;
  const uint32_t tail_id = TailSegmentId();
  const int32_t seg_begin = static_cast<int32_t>(tail_id * pages_per_segment_);
  const int32_t seg_end = seg_begin + static_cast<int32_t>(pages_per_segment_);
  // Each destination is outside the tail. The page tables stay at fixed addresses throughout
  // retirement. Keep sequence order within each source page for identical generation numbers.
  // One array holds the bindings of all pages: those of page p of the tail are at ends[p] .. ends[p + 1].
  struct Binding { ActiveSequence* seq; int32_t* page; };
  std::vector<Binding> bindings;
  std::vector<uint32_t> ends;
  if (segments_[tail_id].pages_active) {
    ends.resize(size_t(pages_per_segment_) + 1);
    const auto in_tail = [&](auto&& bind) {
      for (auto& [id, seq] : sequences_)
        for (int32_t& pid : seq.page_ids)
          if (const uint32_t at = uint32_t(pid - seg_begin); at < pages_per_segment_) bind(seq, pid, ends[at + 1]);
    };
    in_tail([](ActiveSequence&, int32_t&, uint32_t& count) { ++count; });
    // Each count becomes the start of its page. The second pass then moves it to the end.
    uint32_t total = 0;
    for (uint32_t& count : ends) total += std::exchange(count, total);
    bindings.resize(total);
    in_tail([&](ActiveSequence& seq, int32_t& pid, uint32_t& next) { bindings[next++] = {&seq, &pid}; });
  }
  segments_[tail_id].state = SegmentState::Retiring;
  retiring_seg_ = tail_id;
  res.started = true;
  res.segment_id = tail_id;

  // Step 1: expired pages of the retiring segment leave with their descendants, which are expired too. With a disk write,
  // each cold page of the segment leaves (bottom-up subtree detach).
  const auto evict_from = [&](int32_t pid, bool any_cold) {
    const PageDesc& page = pages_[static_cast<size_t>(pid)];
    if (page.state != PageState::ColdCached || !(any_cold || page.expired)) return false;
    EvictColdSubtree(page.tree_node, tail_id, clock, allow_spill_cold);
    return true;
  };
  for (int32_t pid = seg_begin; pid < seg_end; ++pid) evict_from(pid, allow_spill_cold);

  // The other cold pages move, as the active ones do. The pool gives up only the pages that have no room: expired pages
  // first, then the least recently used ones of the whole pool, wherever they are.
  const SegmentDesc& retiring = segments_[tail_id];
  int32_t next_expired = 0;
  while (AllocatableFreePages() < retiring.pages_active + retiring.pages_cold) {
    bool evicted = false;
    while (!evicted && expired_cold_pages_ > 0 && next_expired < seg_begin) evicted = evict_from(next_expired++, false);
    if (evicted) continue;
    if (reason == ShrinkReason::Idle) break;
    if (!EvictOneColdLeaf(clock, /*allow_spill=*/false, EvictOrder::LeastRecentlyUsed).evicted) break;
  }

  // Step 2: Relocate every Active page in the retiring segment into free pages in segments < tail_id.
  // A sequence gets a newer generation with its first moved page, so each ID enters the list once.
  const uint64_t generation_before = mapping_nonce_;
  res.relocations.reserve(size_t(retiring.pages_active) + retiring.pages_cold);
  for (int32_t src_pid = seg_begin; src_pid < seg_end; ++src_pid) {
    if (pages_[static_cast<size_t>(src_pid)].state != PageState::Active) continue;
    const int32_t dst_pid = AllocateOneFreePageOutsideRetiring(clock);
    if (dst_pid == kInvalidPageId) {
      // Should never happen because CanShrinkTailSegment verified active + spilling_outside <= remaining_cap.
      break;
    }
    RelocateActivePage(src_pid, dst_pid);
    const size_t tail_page = size_t(src_pid - seg_begin);
    for (size_t at = ends[tail_page]; at < ends[tail_page + 1]; ++at) {
      const auto& [seq, page] = bindings[at];
      if (seq->mapping_generation <= generation_before) res.remapped_seq_ids.push_back(seq->request_id);
      *page = dst_pid;
      seq->mapping_generation = ++mapping_nonce_;
    }
    res.relocations.push_back(PageRelocationDesc{src_pid, dst_pid, kKvPageTokens});
  }
  for (int32_t src_pid = seg_begin; src_pid < seg_end; ++src_pid) {
    if (pages_[static_cast<size_t>(src_pid)].state != PageState::ColdCached) continue;
    if (AllocatableFreePages() == 0) {  // Unreachable while the loop above holds. Never leave a page behind.
      evict_from(src_pid, /*any_cold=*/true);
      continue;
    }
    const int32_t dst_pid = PopLowestFreePage();
    RelocateColdPage(src_pid, dst_pid);
    res.relocations.push_back(PageRelocationDesc{src_pid, dst_pid, kKvPageTokens});
  }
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

// Post-order: each page leaves after its descendants. A conversation can have thousands of pages in one chain, so this is a
// loop: a recursive call for each page overflows the 2 MiB stack of a server thread.
inline void KvPagePool::EvictColdSubtree(uint32_t root, uint32_t retiring_seg_id, PoolClock clock,
                                         bool allow_spill_retiring) {
  if (root == kInvalidTreeNode || !nodes_[root].alive) return;
  for (uint32_t id = root;;) {
    while (!nodes_[id].children.empty()) id = nodes_[id].children.back();
    const uint32_t parent = nodes_[id].parent;
    if (pages_[static_cast<size_t>(nodes_[id].page_id)].state != PageState::ColdCached) return;
    EvictColdLeafOfSegment(id, retiring_seg_id, clock, allow_spill_retiring);
    if (id == root) return;
    id = parent;
  }
}

inline void KvPagePool::EvictColdLeafOfSegment(uint32_t node_id, uint32_t retiring_seg_id, PoolClock clock,
                                               bool allow_spill_retiring) {
  const TreeNode& node = nodes_[node_id];
  const int32_t page_id = node.page_id;
  PageDesc& page = pages_[static_cast<size_t>(page_id)];
  const bool is_protected = node.proven;
  const LeafGap gap = RemoveFromEvictionList(node_id);
  const PageKey key = node.key;
  const auto evicted_ckpt = DetachColdLeafNode(node_id, gap);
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

inline void KvPagePool::RelocateActivePage(int32_t src_pid, int32_t dst_pid) {
  PageDesc& src = pages_[static_cast<size_t>(src_pid)];
  PageDesc& dst = pages_[static_cast<size_t>(dst_pid)];
  dst = src;
  if (dst.tree_node != kInvalidTreeNode) {
    nodes_[dst.tree_node].page_id = dst_pid;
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

// Moves a cached page that no sequence reads. The totals stay the same: one free page takes the place of another.
inline void KvPagePool::RelocateColdPage(int32_t src_pid, int32_t dst_pid) {
  PageDesc& src = pages_[static_cast<size_t>(src_pid)];
  PageDesc& dst = pages_[static_cast<size_t>(dst_pid)];
  dst = src;
  nodes_[dst.tree_node].page_id = dst_pid;
  src = PageDesc{};
  SegmentDesc& from = SegmentForPage(src_pid);
  SegmentDesc& to = SegmentForPage(dst_pid);
  --from.pages_cold, ++to.pages_cold;
  if (dst.expired) --from.pages_expired, ++to.pages_expired;
  ++from.pages_free;
  from.free_list.push_back(src_pid);
  ++stats_.page_relocations;
}

}  // namespace crucible
