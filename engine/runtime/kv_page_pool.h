// Unified dynamic paged KV pool, refcounted prefix page tree, and strict FIFO admission controller.
// CPU-testable foundation for dynamic UMA KV allocation (Phase 2A) with a GPU PageTableView for Phase 2B.
#pragma once

#include "kv_page_pool_types.h"

#include <cstdio>
#include <deque>
#include <functional>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace crucible {

class KvPagePool {
 public:
  struct ActiveSequenceView {
    uint64_t request_id = 0;
    uint64_t admit_order = 0;
    StateTenant tenant = kLocalTenant;
    size_t token_count = 0;
    size_t page_count = 0;
    uint32_t partial_tokens = 0;
  };

  explicit KvPagePool(KvPagePoolConfig config) : config_(config), spill_budget_(config.spill) {
    if (config_.pages_per_segment > 0) {
      if (config_.min_segments == 0 || config_.max_segments < config_.min_segments ||
          config_.max_segments > kKvMaxSegments) {
        throw std::invalid_argument("KvPagePool invalid dynamic segment bounds");
      }
      const uint32_t init_segs = config_.initial_segments > 0 ? config_.initial_segments : config_.min_segments;
      if (init_segs < config_.min_segments || init_segs > config_.max_segments) {
        throw std::invalid_argument("KvPagePool initial_segments out of [min_segments, max_segments]");
      }
      if (uint64_t(config_.max_segments) * uint64_t(config_.pages_per_segment) >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("KvPagePool max segment pages exceed INT32_MAX");
      }
      pages_per_segment_ = config_.pages_per_segment;
      min_segments_ = config_.min_segments;
      max_segments_ = config_.max_segments;
      config_.total_pages = init_segs * pages_per_segment_;
      for (uint32_t s = 0; s < init_segs; ++s) {
        AppendSegmentInternal(/*count_as_expand=*/false);
      }
    } else {
      if (config_.total_pages == 0 ||
          config_.total_pages > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("KvPagePool total_pages must be in [1, INT32_MAX]");
      }
      pages_per_segment_ = config_.total_pages;
      min_segments_ = 1;
      max_segments_ = 1;
      AppendSegmentInternal(/*count_as_expand=*/false);
    }
  }

  uint32_t TotalPages() const noexcept { return counts_.total_pages; }
  uint32_t MaxTotalPages() const noexcept { return max_segments_ * pages_per_segment_; }
  uint32_t PagesPerSegment() const noexcept { return pages_per_segment_; }
  uint32_t AllocatedSegments() const noexcept { return static_cast<uint32_t>(segments_.size()); }
  uint32_t MinSegments() const noexcept { return min_segments_; }
  uint32_t MaxSegments() const noexcept { return max_segments_; }
  std::optional<uint32_t> RetiringSegmentId() const noexcept { return retiring_seg_; }
  bool HasRetiringSegment() const noexcept { return retiring_seg_.has_value(); }
  uint32_t NextExpandSegmentId() const noexcept { return static_cast<uint32_t>(segments_.size()); }
  bool CanFinalizeRetiringSegment() const noexcept {
    if (!retiring_seg_.has_value() || segments_.empty() || *retiring_seg_ != segments_.size() - 1) return false;
    const SegmentDesc& tail = segments_[*retiring_seg_];
    return tail.pages_active == 0 && tail.pages_cold == 0 && tail.pages_spilling == 0 &&
           tail.pages_free == pages_per_segment_;
  }
  uint64_t PageBytes() const noexcept { return config_.page_bytes; }
  uint32_t MaxActiveSequences() const noexcept { return config_.max_active_sequences; }
  PoolCounts Counts() const noexcept { return counts_; }
  const PoolStats& Stats() const noexcept { return stats_; }
  const SpillBudget& GetSpillBudget() const noexcept { return spill_budget_; }
  size_t ActiveSequenceCount() const noexcept { return sequences_.size(); }
  size_t ColdLeafCount() const noexcept { return probation_leaves_.size() + protected_leaves_.size(); }
  size_t ProbationLeafCount() const noexcept { return probation_leaves_.size(); }
  size_t ProtectedLeafCount() const noexcept { return protected_leaves_.size(); }
  size_t GdpCheckpointCount() const noexcept { return gdp_checkpoint_count_; }
  uint64_t GdpCheckpointBytes() const noexcept { return gdp_checkpoint_bytes_; }

  uint32_t AllocatableFreePages() const noexcept {
    if (!retiring_seg_.has_value()) return counts_.free_pages;
    const uint32_t retiring_free = segments_[*retiring_seg_].pages_free;
    return counts_.free_pages >= retiring_free ? counts_.free_pages - retiring_free : 0;
  }

  bool CanExpandSegment() const noexcept {
    return !retiring_seg_.has_value() && segments_.size() < max_segments_;
  }

  std::optional<uint32_t> ExpandSegment() {
    if (!CanExpandSegment()) return std::nullopt;
    const uint32_t seg_id = AppendSegmentInternal(/*count_as_expand=*/true);
    return seg_id;
  }

  uint32_t TailSegmentId() const noexcept { return segments_.empty() ? 0 : AllocatedSegments() - 1; }
  uint32_t TailSegmentColdPages() const noexcept { return segments_.empty() ? 0 : segments_.back().pages_cold; }

  // The timer and the retirement decision must use the same occupancy threshold (#176).
  bool WithinIdleShrinkCap() const noexcept {
    const uint32_t occupied = counts_.active_unique_pages + counts_.cold_cached_pages - expired_cold_pages_;
    return AllocatedSegments() > min_segments_ && occupied <= TailSegmentId() * pages_per_segment_ / 2;
  }

  // kv_page_pool_segments.h: dynamic segment expansion, idle expiration, tail retirement, and relocation.
  inline bool CanIdleShrinkTailSegment() const noexcept;
  bool IdleShrinkReleasesAll() const noexcept { return config_.cold_max_idle_seconds > 0.0 && sequences_.empty(); }
  uint32_t ExpiredColdPages() const noexcept { return expired_cold_pages_; }
  inline void ExpireColdPages(double now_s) noexcept;
  template <class Stored>
  inline uint32_t ExpireStrandedPages(double now_s, std::span<const uint32_t> off_grid_nodes, Stored&& stored);
  inline bool CanShrinkTailSegment() const noexcept;
  inline ShrinkResult BeginShrinkTailSegment(PoolClock clock, bool allow_spill_cold,
                                             ShrinkReason reason = ShrinkReason::Manual);
  inline bool FinalizeShrinkTailSegment(uint32_t segment_id);
  inline std::vector<SegmentSnapshot> SegmentSnapshots() const;

  uint32_t ActiveSharedPageCount() const noexcept {
    uint32_t shared = 0;
    for (const auto& p : pages_) {
      if (p.state == PageState::Active && p.active_ref > 1) ++shared;
    }
    return shared;
  }

  uint64_t DedupSavedTokens() const noexcept {
    uint64_t saved_pages = 0;
    for (const auto& p : pages_) {
      if (p.state == PageState::Active && p.active_ref > 1) {
        saved_pages += uint64_t(p.active_ref - 1);
      }
    }
    return saved_pages * uint64_t(kKvPageTokens);
  }

  // Returns (probation_pages, protected_pages) across all ColdCached pages.
  std::pair<uint32_t, uint32_t> ColdTierPageCounts() const noexcept {
    uint32_t probation = 0, prot = 0;
    for (const auto& p : pages_) {
      if (p.state != PageState::ColdCached || p.tree_node == kInvalidTreeNode) continue;
      if (nodes_[p.tree_node].proven) ++prot;
      else ++probation;
    }
    return {probation, prot};
  }

  SequencePageBreakdown GetSequencePageBreakdown(uint64_t seq_id) const noexcept {
    SequencePageBreakdown out;
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return out;
    for (int32_t pid : it->second.page_ids) {
      if (pid < 0 || static_cast<uint32_t>(pid) >= counts_.total_pages) continue;
      if (pages_[static_cast<size_t>(pid)].active_ref > 1) ++out.shared_prefix_pages;
      else ++out.private_pages;
    }
    return out;
  }

  bool HasSequence(uint64_t seq_id) const noexcept { return sequences_.contains(seq_id); }

  PageState GetPageState(int32_t page_id) const {
    if (page_id < 0 || static_cast<uint32_t>(page_id) >= counts_.total_pages) {
      throw std::out_of_range("KvPagePool page_id out of range");
    }
    return pages_[static_cast<size_t>(page_id)].state;
  }

  uint32_t GetPageActiveRef(int32_t page_id) const {
    if (page_id < 0 || static_cast<uint32_t>(page_id) >= counts_.total_pages) {
      throw std::out_of_range("KvPagePool page_id out of range");
    }
    return pages_[static_cast<size_t>(page_id)].active_ref;
  }

  std::vector<int32_t> SpillingPageIds() const {
    std::vector<int32_t> ids;
    ids.reserve(spilling_.size());
    for (const auto& [page_id, _] : spilling_) ids.push_back(page_id);
    std::sort(ids.begin(), ids.end());
    return ids;
  }

  // Drains GDP checkpoints detached by eviction or release so Phase 2B can reclaim their banks.
  std::vector<GdpCheckpointMeta> DrainEvictedGdpCheckpoints() {
    std::vector<GdpCheckpointMeta> out;
    out.swap(evicted_gdp_checkpoints_);
    return out;
  }

  // Drains newly enqueued SSD spill descriptors so Phase 2B's async writer can persist them.
  std::vector<EnqueuedSpillDesc> DrainEnqueuedSpills() {
    std::vector<EnqueuedSpillDesc> out;
    out.swap(enqueued_spills_);
    return out;
  }

  // Computes the longest exact prefix-tree match (bounded by max_match_tokens) and exact page
  // allocation requirement without mutating state.
  PrefixPlan PlanPrefix(const StateTenant& tenant, std::span<const int32_t> tokens,
                        std::span<const ImageSpanDesc> images = {},
                        size_t max_match_tokens = std::numeric_limits<size_t>::max(),
                        std::span<const TenantSpan> chain = {}) const {
    PrefixPlan plan;
    const size_t total_pages = PagesForTokens(tokens.size());
    plan.total_pages_needed = static_cast<uint32_t>(total_pages);
    const size_t full_blocks = std::min(tokens.size(), max_match_tokens) / kKvPageTokens;
    BlockDigest parent_hash{};
    uint32_t parent_node = kInvalidTreeNode;

    for (size_t b = 0; b < full_blocks; ++b) {
      const size_t start = b * kKvPageTokens;
      const auto block_tokens = tokens.subspan(start, kKvPageTokens);
      const BlockDigest img_digest = ComputeBlockImageDigest(images, start, kKvPageTokens);
      const StateTenant& owner = BlockTenant(tenant, chain, b);
      const BlockDigest block_hash = ComputePrefixBlockHash(owner, parent_hash, block_tokens, img_digest);
      const PageKey key{owner, block_hash, img_digest};
      const auto it = hash_index_.find(key);
      if (it == hash_index_.end()) break;
      const TreeNode& node = nodes_[it->second];
      if (!node.alive || node.parent != parent_node) break;
      if (!std::equal(node.tokens.begin(), node.tokens.end(), block_tokens.begin())) break;

      plan.matched_nodes.push_back(it->second);
      plan.matched_page_ids.push_back(node.page_id);
      plan.matched_hashes.push_back(block_hash);
      if (pages_[static_cast<size_t>(node.page_id)].state == PageState::ColdCached) {
        ++plan.cold_matched_pages;
      }
      parent_hash = block_hash;
      parent_node = it->second;
    }

    plan.new_pages_needed = static_cast<uint32_t>(total_pages - plan.matched_nodes.size());
    return plan;
  }

  // Recomputes counts when a caller already hashed the prefix and only narrows max_match_tokens
  // (or updates total_pages for a longer token vector sharing the same matched blocks).
  void TruncatePrefixPlan(PrefixPlan& plan, size_t max_match_tokens, size_t total_tokens) const noexcept {
    const size_t total_pages = PagesForTokens(total_tokens);
    const size_t keep = std::min(plan.matched_nodes.size(), std::min(total_tokens, max_match_tokens) / kKvPageTokens);
    plan.matched_nodes.resize(keep);
    plan.matched_page_ids.resize(keep);
    plan.matched_hashes.resize(keep);
    uint32_t cold = 0;
    for (int32_t pid : plan.matched_page_ids) {
      if (pages_[static_cast<size_t>(pid)].state == PageState::ColdCached) ++cold;
    }
    plan.cold_matched_pages = cold;
    plan.total_pages_needed = static_cast<uint32_t>(total_pages);
    plan.new_pages_needed = static_cast<uint32_t>(total_pages - keep);
  }

  // Returns true if the planned request can open without preempting any active sequence.
  bool CanAdmitPlan(const PrefixPlan& plan) const noexcept {
    if (config_.max_active_sequences > 0 && sequences_.size() >= config_.max_active_sequences) {
      return false;
    }
    const uint32_t evictable_cold =
        counts_.cold_cached_pages >= plan.cold_matched_pages ? counts_.cold_cached_pages - plan.cold_matched_pages : 0;
    return uint64_t(AllocatableFreePages()) + uint64_t(evictable_cold) >= uint64_t(plan.new_pages_needed);
  }

  // Opens an active sequence using a caller-supplied PrefixPlan computed against the current
  // pool state without re-hashing prefix blocks. Falls back to PlanPrefix if any planned node
  // changed residency or was evicted.
  bool OpenSequenceWithPlan(uint64_t seq_id, const StateTenant& tenant, std::span<const int32_t> tokens,
                            std::span<const ImageSpanDesc> images, PoolClock clock, uint64_t admit_order,
                            const PrefixPlan& plan, AdmitResult* out_result = nullptr,
                            size_t max_prefix_match_tokens = std::numeric_limits<size_t>::max(),
                            bool canonicalize_unmatched = true, std::span<const TenantSpan> chain = {},
                            PrefixUse use = PrefixUse::Prompt) {
    if (seq_id == 0 || tokens.empty() ||
        tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        sequences_.contains(seq_id)) {
      return false;
    }
    const uint32_t total_pages = static_cast<uint32_t>(PagesForTokens(tokens.size()));
    const size_t matched = plan.matched_nodes.size();
    bool valid = (plan.total_pages_needed == total_pages) &&
                 (matched == plan.matched_page_ids.size()) &&
                 (matched == plan.matched_hashes.size()) &&
                 (matched <= std::min(tokens.size(), max_prefix_match_tokens) / kKvPageTokens) &&
                 (plan.new_pages_needed == total_pages - static_cast<uint32_t>(matched));
    uint32_t cold = 0;
    uint32_t expected_parent = kInvalidTreeNode;
    for (size_t i = 0; valid && i < matched; ++i) {
      const uint32_t nid = plan.matched_nodes[i];
      if (nid >= nodes_.size()) {
        valid = false;
        break;
      }
      const TreeNode& node = nodes_[nid];
      const int32_t pid = node.page_id;
      if (!node.alive || pid < 0 || static_cast<uint32_t>(pid) >= counts_.total_pages ||
          pid != plan.matched_page_ids[i] || node.parent != expected_parent ||
          node.key.prefix_block_hash != plan.matched_hashes[i] ||
          node.key.tenant != BlockTenant(tenant, chain, i)) {
        valid = false;
        break;
      }
      if (pages_[static_cast<size_t>(pid)].state == PageState::ColdCached) ++cold;
      expected_parent = nid;
    }
    if (!valid || cold != plan.cold_matched_pages) {
      return OpenSequence(seq_id, tenant, tokens, images, clock, admit_order, out_result,
                          max_prefix_match_tokens, canonicalize_unmatched, chain, use);
    }
    return OpenSequenceFromPlan(seq_id, tenant, tokens, images, clock, admit_order, plan, out_result,
                                canonicalize_unmatched, chain, use);
  }

  // Opens an active sequence, sharing matched prefix pages (up to max_prefix_match_tokens) zero-copy
  // and allocating unmatched blocks. When canonicalize_unmatched=false, unmatched full blocks stay
  // private (active_ref=1, tree_node=kInvalidTreeNode) until the caller finishes writing KV and calls
  // CanonicalizeCompletedBlocks().
  bool OpenSequence(uint64_t seq_id, const StateTenant& tenant, std::span<const int32_t> tokens,
                    std::span<const ImageSpanDesc> images, PoolClock clock, uint64_t admit_order,
                    AdmitResult* out_result = nullptr,
                    size_t max_prefix_match_tokens = std::numeric_limits<size_t>::max(),
                    bool canonicalize_unmatched = true, std::span<const TenantSpan> chain = {},
                    PrefixUse use = PrefixUse::Prompt) {
    if (seq_id == 0 || tokens.empty() ||
        tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        sequences_.contains(seq_id)) {
      return false;
    }
    const PrefixPlan plan = PlanPrefix(tenant, tokens, images, max_prefix_match_tokens, chain);
    return OpenSequenceFromPlan(seq_id, tenant, tokens, images, clock, admit_order, plan, out_result,
                                canonicalize_unmatched, chain, use);
  }

 private:
  bool OpenSequenceFromPlan(uint64_t seq_id, const StateTenant& tenant, std::span<const int32_t> tokens,
                            std::span<const ImageSpanDesc> images, PoolClock clock, uint64_t admit_order,
                            const PrefixPlan& plan, AdmitResult* out_result,
                            bool canonicalize_unmatched, std::span<const TenantSpan> chain, PrefixUse use) {
    if (!CanAdmitPlan(plan)) return false;

    ActiveSequence seq;
    seq.request_id = seq_id;
    seq.admit_order = admit_order;
    seq.use = use;
    seq.tenant = tenant;
    seq.chain.assign(chain.begin(), chain.end());
    seq.tokens.assign(tokens.begin(), tokens.end());
    seq.images.assign(images.begin(), images.end());
    seq.page_ids.reserve(plan.total_pages_needed);
    seq.block_hashes.reserve(tokens.size() / kKvPageTokens);

    // 1. Pin matched prefix pages FIRST so subsequent eviction for new pages cannot touch them.
    for (size_t i = 0; i < plan.matched_nodes.size(); ++i) {
      const uint32_t node_id = plan.matched_nodes[i];
      const int32_t page_id = plan.matched_page_ids[i];
      PinTreeNodeActive(node_id, use == PrefixUse::Prompt);
      seq.page_ids.push_back(page_id);
      seq.block_hashes.push_back(plan.matched_hashes[i]);
      ++stats_.prefix_page_hits;
    }

    // 2. Allocate remaining unmatched full blocks and optional partial tail page.
    uint32_t allocated = 0;
    if (plan.new_pages_needed > 0) {
      const std::vector<int32_t> fresh = AllocateUrgentPages(plan.new_pages_needed, clock);
      if (fresh.size() != plan.new_pages_needed) {
        // Defensive rollback (CanAdmitPlan guarantees fresh.size() == plan.new_pages_needed).
        for (int32_t pid : fresh) ReleaseActivePage(pid, /*keep_in_cache=*/false);
        for (int32_t pid : seq.page_ids) ReleaseActivePage(pid, /*keep_in_cache=*/true);
        return false;
      }

      size_t fresh_idx = 0;
      const size_t full_blocks = tokens.size() / kKvPageTokens;
      for (size_t b = plan.matched_nodes.size(); b < full_blocks; ++b) {
        const int32_t page_id = fresh[fresh_idx++];
        seq.page_ids.push_back(page_id);
        ++stats_.prefix_page_misses;
        if (canonicalize_unmatched) {
          // A bounded restore can leave an identical block beyond the match limit.
          if (CanonicalizeBlockAt(seq, b)) continue;
        } else {
          const auto block_tokens = tokens.subspan(b * kKvPageTokens, kKvPageTokens);
          PageDesc& desc = pages_[static_cast<size_t>(page_id)];
          desc.partial_len = kKvPageTokens;
          std::copy(block_tokens.begin(), block_tokens.end(), desc.partial_tokens.begin());
        }
        ++allocated;
      }

      const size_t rem = tokens.size() % kKvPageTokens;
      if (rem > 0) {
        const int32_t tail_page = fresh[fresh_idx++];
        PageDesc& desc = pages_[static_cast<size_t>(tail_page)];
        desc.partial_len = static_cast<uint32_t>(rem);
        std::copy(tokens.end() - static_cast<std::ptrdiff_t>(rem), tokens.end(), desc.partial_tokens.begin());
        seq.page_ids.push_back(tail_page);
        seq.partial_tokens = static_cast<uint32_t>(rem);
        ++stats_.prefix_page_misses;
        ++allocated;
      }
    }

    seq.mapping_generation = ++mapping_nonce_;
    sequences_.emplace(seq_id, std::move(seq));
    if (out_result) {
      out_result->status = AdmitStatus::Admitted;
      out_result->matched_prefix_pages = static_cast<uint32_t>(plan.matched_nodes.size());
      out_result->matched_prefix_tokens = static_cast<uint32_t>(plan.matched_nodes.size() * kKvPageTokens);
      out_result->allocated_new_pages = allocated;
      out_result->queue_position = 0;
    }
    return true;
  }

 public:

  // Zero-copy fork of an active sequence (shares all full and partial pages; CoW triggers on first write).
  bool ForkSequence(uint64_t src_seq_id, uint64_t dst_seq_id, uint64_t admit_order) {
    if (src_seq_id == 0 || dst_seq_id == 0 || sequences_.contains(dst_seq_id)) return false;
    if (config_.max_active_sequences > 0 && sequences_.size() >= config_.max_active_sequences) return false;
    const auto it = sequences_.find(src_seq_id);
    if (it == sequences_.end()) return false;

    // A deferred full block is private. Publishing it from either fork would index
    // the other fork's unwritten page without committing its prefix metadata.
    if (it->second.block_hashes.size() < it->second.tokens.size() / kKvPageTokens) return false;
    ActiveSequence copy = it->second;
    copy.request_id = dst_seq_id;
    copy.mapping_generation = ++mapping_nonce_;
    copy.admit_order = admit_order;
    for (int32_t page_id : copy.page_ids) {
      PageDesc& desc = pages_[static_cast<size_t>(page_id)];
      ++desc.active_ref;
      if (desc.tree_node != kInvalidTreeNode) {
        PromoteNode(desc.tree_node);
      }
    }
    sequences_.emplace(dst_seq_id, std::move(copy));
    return true;
  }

  // Gives a forked sequence its own partial tail page. An engine writes decode rows into the bound tail before
  // AppendTokens commits them, so two sequences must not decode on one tail. The caller copies the rows of cow_copy
  // before the next write. When no page is free, ok is false and the tail stays shared.
  TailPrivateResult MakeTailPrivate(uint64_t seq_id, PoolClock clock) {
    TailPrivateResult res;
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return res;
    ActiveSequence& seq = it->second;
    if (seq.partial_tokens == 0) {
      res.ok = true;
      return res;
    }
    const int32_t old_tail_id = seq.page_ids.back();
    {
      const PageDesc& tail = pages_[static_cast<size_t>(old_tail_id)];
      if (tail.active_ref == 1 && tail.tree_node == kInvalidTreeNode) {
        res.ok = true;
        return res;
      }
    }
    if (uint64_t(AllocatableFreePages()) + uint64_t(counts_.cold_cached_pages) == 0) return res;
    const std::vector<int32_t> fresh = AllocateUrgentPages(1, clock);
    if (fresh.empty()) return res;
    const int32_t tail_id = fresh.front();
    CopyPartialTail(seq, tail_id);
    res.ok = true;
    res.cow_copy = CowCopyDesc{old_tail_id, tail_id, seq.partial_tokens};
    return res;
  }

  // Calculates exact pages required for AppendTokens (worst case before deduplication of full blocks).
  std::optional<uint32_t> PagesNeededToAppend(uint64_t seq_id, size_t new_token_count) const noexcept {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return std::nullopt;
    if (new_token_count == 0) return 0;
    const ActiveSequence& seq = it->second;
    if (seq.partial_tokens > 0) {
      const PageDesc& tail = pages_[static_cast<size_t>(seq.page_ids.back())];
      const bool needs_cow = (tail.active_ref > 1 || tail.tree_node != kInvalidTreeNode);
      const size_t space_in_tail = kKvPageTokens - seq.partial_tokens;
      const size_t after_tail = new_token_count > space_in_tail ? new_token_count - space_in_tail : 0;
      const size_t extra_pages = PagesForTokens(after_tail);
      return static_cast<uint32_t>((needs_cow ? 1 : 0) + extra_pages);
    }
    return static_cast<uint32_t>(PagesForTokens(new_token_count));
  }

  // Appends tokens to an active sequence with Copy-on-Write on shared/indexed partial pages and
  // optional prefix-tree canonicalization on completed 64-token page boundaries.
  // Passing canonicalize_completed=false keeps newly completed decode pages private until a
  // post-decode rebase (FinishTail) makes their KV values canonical for prefix sharing.
  GrowResult AppendTokens(uint64_t seq_id, std::span<const int32_t> new_tokens, PoolClock clock,
                          bool canonicalize_completed = true) {
    GrowResult res;
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
      res.status = GrowStatus::UnknownSequence;
      return res;
    }
    if (new_tokens.empty()) {
      res.status = GrowStatus::Ok;
      return res;
    }

    ActiveSequence& seq = it->second;
    const size_t max_tokens = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (new_tokens.size() > max_tokens - seq.tokens.size()) {
      res.status = GrowStatus::ExceedsPoolCapacity;
      return res;
    }
    const size_t final_pages = PagesForTokens(seq.tokens.size() + new_tokens.size());
    if (final_pages > counts_.total_pages) {
      res.status = GrowStatus::ExceedsPoolCapacity;
      return res;
    }

    const uint32_t need = *PagesNeededToAppend(seq_id, new_tokens.size());
    std::vector<int32_t> fresh;
    if (need > 0) {
      const uint64_t evictable = uint64_t(AllocatableFreePages()) + uint64_t(counts_.cold_cached_pages);
      if (evictable < need) {
        res.status = GrowStatus::WaitForSpill;
        return res;
      }

      fresh = AllocateUrgentPages(need, clock);
      if (fresh.size() != need) {
        for (int32_t pid : fresh) ReleaseActivePage(pid, /*keep_in_cache=*/false);
        res.status = GrowStatus::WaitForSpill;
        return res;
      }
    }

    size_t fresh_idx = 0;
    size_t tok_idx = 0;

    // 1. Handle existing partial tail page (with Copy-on-Write if shared or indexed).
    if (seq.partial_tokens > 0) {
      const int32_t old_tail_id = seq.page_ids.back();
      PageDesc& old_tail = pages_[static_cast<size_t>(old_tail_id)];
      if (old_tail.active_ref > 1 || old_tail.tree_node != kInvalidTreeNode) {
        const int32_t cow_page = fresh[fresh_idx++];
        CopyPartialTail(seq, cow_page);
        ++res.cow_copies;
        ++res.allocated_pages;
        res.cow_copy = CowCopyDesc{old_tail_id, cow_page, seq.partial_tokens};
      }

      const int32_t tail_id = seq.page_ids.back();
      PageDesc& tail = pages_[static_cast<size_t>(tail_id)];
      const size_t take = std::min(new_tokens.size(), size_t(kKvPageTokens - seq.partial_tokens));
      for (size_t i = 0; i < take; ++i) {
        tail.partial_tokens[seq.partial_tokens + i] = new_tokens[tok_idx + i];
        seq.tokens.push_back(new_tokens[tok_idx + i]);
      }
      seq.partial_tokens += static_cast<uint32_t>(take);
      tail.partial_len = seq.partial_tokens;
      tok_idx += take;

      if (seq.partial_tokens == kKvPageTokens) {
        if (canonicalize_completed) {
          bool tail_dedup = false;
          res.deduplicated_pages += CanonicalizeUpToTail(seq, tail_dedup);
          if (tail_dedup && res.cow_copy.has_value() && res.cow_copy->dst_page_id == tail_id) {
            res.cow_copy.reset();
          }
        }
        seq.partial_tokens = 0;
      }
    }

    // 2. Append any remaining full 64-token blocks and final partial tail.
    while (tok_idx < new_tokens.size()) {
      const size_t remain = new_tokens.size() - tok_idx;
      const size_t take = std::min(remain, size_t(kKvPageTokens));
      const int32_t page_id = fresh[fresh_idx++];
      PageDesc& desc = pages_[static_cast<size_t>(page_id)];
      for (size_t i = 0; i < take; ++i) {
        desc.partial_tokens[i] = new_tokens[tok_idx + i];
        seq.tokens.push_back(new_tokens[tok_idx + i]);
      }
      desc.partial_len = static_cast<uint32_t>(take);
      seq.page_ids.push_back(page_id);
      seq.mapping_generation = ++mapping_nonce_;
      ++res.allocated_pages;
      tok_idx += take;

      if (take == kKvPageTokens) {
        if (canonicalize_completed) {
          bool tail_dedup = false;
          res.deduplicated_pages += CanonicalizeUpToTail(seq, tail_dedup);
        }
        seq.partial_tokens = 0;
      } else {
        seq.partial_tokens = static_cast<uint32_t>(take);
      }
    }

    // Release any unused pre-allocated pages (defensive; fresh_idx always equals need).
    while (fresh_idx < fresh.size()) {
      ReleaseActivePage(fresh[fresh_idx++], /*keep_in_cache=*/false);
    }
    res.status = GrowStatus::Ok;
    return res;
  }

  // Changes the tenants of blocks that are still private. The caller learns the later ones as it writes rows.
  void SetSequenceChain(uint64_t seq_id, TenantChain chain) {
    ActiveSequence& seq = sequences_.at(seq_id);
    for (size_t b = 0; b < seq.block_hashes.size(); ++b) {
      if (BlockTenant(seq.tenant, seq.chain, b) != BlockTenant(seq.tenant, chain, b))
        throw std::logic_error("a published block cannot change its tenant");
    }
    seq.chain = std::move(chain);
  }

  // Canonicalizes any full 64-token pages that were kept private (e.g. during prefill before
  // kernels finish writing, or during decode before FinishTail rebases GEMV rows to WMMA rounding).
  // Returns the number of local private pages that deduplicated against existing prefix-tree nodes.
  uint32_t CanonicalizeCompletedBlocks(uint64_t seq_id, size_t max_blocks = std::numeric_limits<size_t>::max()) {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return 0;
    ActiveSequence& seq = it->second;
    const size_t full_blocks = std::min(seq.tokens.size() / kKvPageTokens, max_blocks);
    uint32_t dedup = 0;
    while (seq.block_hashes.size() < full_blocks) {
      if (CanonicalizeBlockAt(seq, seq.block_hashes.size())) ++dedup;
    }
    return dedup;
  }

  // Persisted daily wear ledger and auxiliary async write budget helpers (e.g. O(1) GDP checkpoints).
  void RestoreDailyWrittenBytes(uint64_t day_id, uint64_t written_bytes) noexcept {
    spill_budget_.RestoreDailyWrittenBytes(day_id, written_bytes);
  }
  SpillDecision TryReserveAuxiliarySpill(uint64_t bytes, PoolClock clock, SpillTicket& ticket_out) {
    return spill_budget_.TryReserveAuxiliaryWrite(bytes, clock.now_s, clock.day_id, clock.nvme_temp_c, ticket_out);
  }
  bool CompleteAuxiliarySpill(SpillTicket& ticket, bool succeeded) noexcept {
    return spill_budget_.Complete(ticket, succeeded);
  }

  // Attaches an O(1) GDP recurrent state checkpoint to a full 64-token prefix node of an active sequence.
  bool AttachGdpCheckpoint(uint64_t seq_id, size_t logical_full_page_index, uint64_t checkpoint_id,
                           uint64_t bytes = kNemoGdpCheckpointBytes) {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return false;
    const ActiveSequence& seq = it->second;
    const size_t full_pages = seq.tokens.size() / kKvPageTokens;
    if (logical_full_page_index >= full_pages) return false;
    const int32_t page_id = seq.page_ids[logical_full_page_index];
    const uint32_t node_id = pages_[static_cast<size_t>(page_id)].tree_node;
    if (node_id == kInvalidTreeNode) return false;

    TreeNode& node = nodes_[node_id];
    if (node.gdp_checkpoint.has_value()) {
      gdp_checkpoint_bytes_ -= node.gdp_checkpoint->bytes;
    } else {
      ++gdp_checkpoint_count_;
    }
    node.gdp_checkpoint = GdpCheckpointMeta{
        checkpoint_id,
        static_cast<uint32_t>((logical_full_page_index + 1) * kKvPageTokens),
        bytes,
    };
    if (node.proven) QueueWriteThrough(node_id);
    gdp_checkpoint_bytes_ = KvSaturatingAdd(gdp_checkpoint_bytes_, bytes);
    ++stats_.gdp_checkpoints_attached;
    return true;
  }

  // Queries the GDP checkpoint attached to a prefix-tree node (e.g. from PlanPrefix::matched_nodes).
  std::optional<GdpCheckpointMeta> GetNodeGdpCheckpoint(uint32_t node_id) const noexcept {
    if (node_id >= nodes_.size() || !nodes_[node_id].alive) return std::nullopt;
    return nodes_[node_id].gdp_checkpoint;
  }

  // The tree around a live node, for an owner that links its checkpoints. The children stay valid until the tree changes.
  uint32_t NodeParent(uint32_t node_id) const { return nodes_.at(node_id).parent; }
  std::span<const uint32_t> NodeChildren(uint32_t node_id) const { return nodes_.at(node_id).children; }
  std::span<const int32_t> NodeTokens(uint32_t node_id) const { return nodes_.at(node_id).tokens; }

  // The prefix-tree node of a sequence's full page, or kInvalidTreeNode if that page is not in the tree.
  uint32_t SequenceBlockNode(uint64_t seq_id, size_t logical_full_page_index) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return kInvalidTreeNode;
    const ActiveSequence& seq = it->second;
    if (logical_full_page_index >= seq.tokens.size() / kKvPageTokens) return kInvalidTreeNode;
    return pages_[static_cast<size_t>(seq.page_ids[logical_full_page_index])].tree_node;
  }

  // The prefix-tree key of a sequence's full page, or nullopt if that page is not in the tree.
  std::optional<PageKey> SequenceBlockKey(uint64_t seq_id, size_t logical_full_page_index) const {
    const uint32_t node_id = SequenceBlockNode(seq_id, logical_full_page_index);
    if (node_id == kInvalidTreeNode || !nodes_[node_id].alive) return std::nullopt;
    return nodes_[node_id].key;
  }

  // True while the prefix tree holds a page with this key. Leaves evict first, so a live node
  // implies that its whole prefix chain is live too.
  bool HasPrefixKey(const PageKey& key) const { return FindNode(key) != kInvalidTreeNode; }
  // The live node with this key, or kInvalidTreeNode.
  uint32_t FindNode(const PageKey& key) const {
    const auto it = hash_index_.find(key);
    return it != hash_index_.end() && nodes_[it->second].alive ? it->second : kInvalidTreeNode;
  }

  // Queries the GDP checkpoint attached to a sequence's matched full page (if present).
  std::optional<GdpCheckpointMeta> GetGdpCheckpoint(uint64_t seq_id, size_t logical_full_page_index) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return std::nullopt;
    const ActiveSequence& seq = it->second;
    const size_t full_pages = seq.tokens.size() / kKvPageTokens;
    if (logical_full_page_index >= full_pages) return std::nullopt;
    const int32_t page_id = seq.page_ids[logical_full_page_index];
    const uint32_t node_id = pages_[static_cast<size_t>(page_id)].tree_node;
    if (node_id == kInvalidTreeNode) return std::nullopt;
    return nodes_[node_id].gdp_checkpoint;
  }

  // Attaches an O(1) GDP recurrent state checkpoint to an existing ColdCached or Active prefix node by key.
  bool AttachGdpCheckpointByKey(const PageKey& key, uint32_t token_pos, uint64_t checkpoint_id,
                                uint64_t bytes = kNemoGdpCheckpointBytes) {
    const auto it = hash_index_.find(key);
    if (it == hash_index_.end()) return false;
    TreeNode& node = nodes_[it->second];
    if (!node.alive) return false;
    if (node.gdp_checkpoint.has_value()) {
      gdp_checkpoint_bytes_ -= node.gdp_checkpoint->bytes;
    } else {
      ++gdp_checkpoint_count_;
    }
    node.gdp_checkpoint = GdpCheckpointMeta{checkpoint_id, token_pos, bytes};
    gdp_checkpoint_bytes_ = KvSaturatingAdd(gdp_checkpoint_bytes_, bytes);
    ++stats_.gdp_checkpoints_attached;
    RestartColdAge(it->second);  // A resume can use these pages again.
    RestartUse(it->second);
    return true;
  }

  // Inserts a full 64-token page reloaded from the SSD spill tier into ColdCached.
  // Caller populates physical page `out_page_id` before opening any sequence that reads it.
  bool ReloadColdPage(const StateTenant& tenant, std::span<const int32_t> full_prefix_tokens,
                      std::span<const ImageSpanDesc> images, PoolClock clock, int32_t& out_page_id,
                      bool* already_present = nullptr) {
    out_page_id = kInvalidPageId;
    if (already_present) *already_present = false;
    if (full_prefix_tokens.empty() || (full_prefix_tokens.size() % kKvPageTokens) != 0) return false;
    const size_t start = full_prefix_tokens.size() - kKvPageTokens;
    const auto plan = PlanPrefix(tenant, full_prefix_tokens.first(start), images);
    if (plan.matched_nodes.size() != start / kKvPageTokens) return false;
    uint32_t parent = plan.matched_nodes.empty() ? kInvalidTreeNode : plan.matched_nodes.back();
    const BlockDigest hash = plan.matched_hashes.empty() ? BlockDigest{} : plan.matched_hashes.back();
    const auto block = full_prefix_tokens.last(kKvPageTokens);
    const auto image = ComputeBlockImageDigest(images, start, kKvPageTokens);
    const PageKey key{tenant, ComputePrefixBlockHash(tenant, hash, block, image), image};
    return ReloadColdPageAfter(parent, key, block, clock, out_page_id, already_present);
  }

  // Start at the last node matched by PlanPrefix (or kInvalidTreeNode for an empty prefix).
  // Advance only on success, including when another reload already inserted the page.
  // The first page of a tenant span needs `base`, the tenant of its parent.
  bool ReloadColdPageAfter(uint32_t& parent, const PageKey& key, std::span<const int32_t> block,
                           PoolClock clock, int32_t& out_page_id, bool* already_present = nullptr) {
    return RestoreColdPageAfter(parent, key, block, clock, [](int32_t) {}, &out_page_id, already_present);
  }

  // Publish a cold page only after the backend has populated it. A failed copy must
  // leave the caller's cursor and the prefix index at the last complete block.
  template<class Restore>
  bool RestoreColdPageAfter(uint32_t& parent, const PageKey& key, std::span<const int32_t> block,
                            PoolClock clock, Restore restore, int32_t* out_page_id = nullptr,
                            bool* already_present = nullptr, const StateTenant* base = nullptr) {
    if (out_page_id) *out_page_id = kInvalidPageId;
    if (already_present) *already_present = false;
    if (block.size() != kKvPageTokens) return false;

    // Node slots can be recycled. Verify the spill key against the live parent before allocating.
    BlockDigest parent_hash{};
    if (parent != kInvalidTreeNode) {
      if (parent >= nodes_.size() || !nodes_[parent].alive) return false;
      const StateTenant& owner = nodes_[parent].key.tenant;
      if (owner != key.tenant && !(base && owner == *base)) return false;
      parent_hash = nodes_[parent].key.prefix_block_hash;
    }
    if (ComputePrefixBlockHash(key.tenant, parent_hash, block, key.image_digest) != key.prefix_block_hash) return false;
    if (const auto it = hash_index_.find(key); it != hash_index_.end()) {
      const TreeNode& existing = nodes_[it->second];
      if (!existing.alive || existing.parent != parent ||
          !std::equal(existing.tokens.begin(), existing.tokens.end(), block.begin())) return false;
      parent = it->second;
      if (out_page_id) *out_page_id = existing.page_id;
      if (already_present) *already_present = true;
      return true;
    }

    RestartColdAge(parent);
    RestartUse(parent);  // Before the pin, which would give the parent alone a new use.
    // Only cold leaves can be evicted. Pinning the parent protects the entire ancestor chain.
    const bool pin_parent = parent != kInvalidTreeNode && AllocatableFreePages() == 0;
    if (pin_parent) PinTreeNodeActive(parent, /*promote=*/false);
    const auto fresh = AllocateUrgentPages(1, clock);
    if (pin_parent) ReleaseActivePage(nodes_[parent].page_id, /*keep_in_cache=*/true);
    if (fresh.empty()) return false;

    const int32_t pid = fresh.front();
    try {
      restore(pid);
    } catch (...) {
      ReleaseActivePage(pid, /*keep_in_cache=*/false);
      throw;
    }
    parent = AttachFullPageToTree(pid, key.tenant, parent, key.prefix_block_hash, key.image_digest, block);
    ReleaseActivePage(pid, /*keep_in_cache=*/true);
    if (out_page_id) *out_page_id = pid;
    return true;
  }

  // Releases an active sequence. Full indexed prefix pages become ColdCached when keep_in_cache is true;
  // unindexed partial pages return directly to Free.
  bool ReleaseSequence(uint64_t seq_id, bool keep_in_cache = true) {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return false;
    ++use_clock_;
    // Release from tip toward root so children detach cleanly before parents if keep_in_cache is false.
    const auto page_ids = std::move(it->second.page_ids);
    sequences_.erase(it);
    // A hit deep in a sequence, unlike a shared system prompt, indicates reuse of a large session.
    constexpr size_t kLargePages = (100000 + kKvPageTokens - 1) / kKvPageTokens;
    const auto anchor = page_ids.size() >= kLargePages ? pages_[page_ids[kLargePages - 1]].tree_node : kInvalidTreeNode;
    const bool hot = keep_in_cache && anchor != kInvalidTreeNode && nodes_[anchor].proven;
    for (auto rit = page_ids.rbegin(); rit != page_ids.rend(); ++rit) {
      const auto node = pages_[*rit].tree_node;
      if (hot && node != kInvalidTreeNode) nodes_[node].hot_large = true;
      ReleaseActivePage(*rit, keep_in_cache);
    }
    return true;
  }

  // Snapshots a live sequence's full token and image state (used before LIFO preemption).
  std::optional<SequenceRequest> SnapshotSequenceRequest(uint64_t seq_id, uint32_t max_new_tokens = 0) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return std::nullopt;
    SequenceRequest req;
    req.request_id = it->second.request_id;
    req.tenant = it->second.tenant;
    req.prompt_tokens = it->second.tokens;
    req.images = it->second.images;
    req.chain = it->second.chain;
    req.max_new_tokens = max_new_tokens;
    return req;
  }

  // Returns the newest active sequence ID (LIFO) excluding `exclude_seq_id` (0 = none excluded).
  std::optional<uint64_t> NewestActiveSequence(uint64_t exclude_seq_id = 0) const noexcept {
    std::optional<uint64_t> best;
    uint64_t best_order = 0;
    for (const auto& [id, seq] : sequences_) {
      if (id == exclude_seq_id) continue;
      if (!best.has_value() || seq.admit_order > best_order) {
        best = id;
        best_order = seq.admit_order;
      }
    }
    return best;
  }

  // Returns the GPU-compatible PageTableView for an active sequence.
  PageTableView GetPageTableView(uint64_t seq_id) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return {};
    return PageTableView{
        it->second.page_ids.data(),
        static_cast<int32_t>(it->second.page_ids.size()),
        static_cast<int32_t>(it->second.tokens.size()),
        it->second.mapping_generation,
    };
  }

  // Returns read-only metadata for an active sequence.
  std::optional<ActiveSequenceView> GetSequenceView(uint64_t seq_id) const {
    const auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return std::nullopt;
    return ActiveSequenceView{
        it->second.request_id,
        it->second.admit_order,
        it->second.tenant,
        it->second.tokens.size(),
        it->second.page_ids.size(),
        it->second.partial_tokens,
    };
  }

  // An allocation takes the leaves that no prompt used again first, so one long prompt does not flush the proven prefixes.
  // A contraction takes the least recently used leaf. The last turn of a conversation is not proven and its earlier turns
  // are, so the first order would take the last turn of each conversation in turn.
  enum class EvictOrder : uint8_t { UnprovenFirst, LeastRecentlyUsed };

  // The host can evict a payload while its page still carries the checkpoint ID. Each controller
  // owns its pool and installs a read-only probe of the live store before the first open.
  enum class CheckpointRetention { Missing, Resident, Shared };
  void SetCheckpointRetention(std::function<CheckpointRetention(uint64_t)> probe) {
    checkpoint_retention_ = std::move(probe);
  }

  struct TailCharge {
    size_t full_pages = 0;
    size_t count = 0;
    size_t suffix_rows = 0;
    double bytes = 0;
  };
  // A partial state of the host store: `full_pages` pages of a text, of which the last one has the key, and then `suffix`.
  struct TailState {
    const PageKey* last_full_key;
    size_t full_pages;
    std::span<const int32_t> suffix;
    std::optional<uint32_t> node{};  // of the key, from its first lookup
  };
  using TailStates = std::vector<TailState>;
  // `list` appends each partial state that has a full page. The pool calls it at most once for each victim and uses the
  // keys and tokens before it returns, so the store can change between two evictions.
  void SetTailCharge(std::function<TailCharge(const PageKey&)> probe, std::function<void(TailStates&)> list) {
    tail_charge_ = std::move(probe);
    list_tail_states_ = std::move(list);
  }

  // A fixed window of leaves bounds the number of checkpoint probes.
  // When allow_spill is true, reserve space through SpillBudget before queuing the victim.
  inline EvictResult EvictOneColdLeaf(PoolClock clock, bool allow_spill = true,
                                     EvictOrder order = EvictOrder::UnprovenFirst);

  SpillDecision TryReservePageWriteThrough(PoolClock clock, SpillTicket& ticket_out) {
    return spill_budget_.TryReserveWriteThrough(config_.page_bytes, clock.now_s, clock.day_id,
                                               clock.nvme_temp_c, ticket_out);
  }

  // Recheck protected pages at shutdown: disk eviction or a failed async write can invalidate a prior enqueue.
  void QueueShutdownWriteThroughs(bool include_probation) {
    for (uint32_t id = 0; id < nodes_.size(); ++id) {
      const auto& node = nodes_[id];
      if (node.alive && node.proven) QueueWriteThrough(id);
    }
    if (!include_probation) return;
    for (uint32_t id = 0; id < nodes_.size(); ++id) {
      const auto& node = nodes_[id];
      if (node.alive && !node.proven && pages_[size_t(node.page_id)].state == PageState::ColdCached) {
        QueueWriteThrough(id);
      }
    }
  }

  // A page and its checkpoint are independent writes. Keep the node queued until both have reservations.
  // A decode step can call this with thousands of active pages in the queue. A scan offers and drops nothing until a
  // queued page becomes cold or its node ends (write_through_changes_), so the calls between return at once.
  template<class Enqueue>
  void DrainProvenWriteThroughs(Enqueue enqueue) {
    if (write_through_nodes_.empty() || write_through_scanned_ == write_through_changes_) return;
    const uint64_t changes = write_through_changes_;
    std::vector<uint32_t> remaining;
    remaining.reserve(write_through_nodes_.size());
    bool stopped = false;
    for (uint32_t id : write_through_nodes_) {
      TreeNode& node = nodes_[id];
      if (!node.alive || !node.write_through_queued) continue;
      if (!stopped && pages_[size_t(node.page_id)].state == PageState::ColdCached) {
        if (enqueue(EnqueuedSpillDesc{node.page_id, node.key, node.gdp_checkpoint, node.proven})) {
          node.write_through_queued = false;
          continue;
        }
        stopped = true;
      }
      remaining.push_back(id);
    }
    write_through_nodes_.swap(remaining);
    if (!stopped) write_through_scanned_ = changes;
  }

  // Completes an async SSD spill for `page_id`, returning the physical page to Free in O(1).
  bool CompleteSpill(int32_t page_id, bool succeeded) {
    const auto it = spilling_.find(page_id);
    if (it == spilling_.end()) return false;
    SpillTicket ticket = it->second.ticket;
    spilling_.erase(it);

    spill_budget_.Complete(ticket, succeeded);
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    page.state = PageState::Free;
    page.active_ref = 0;
    page.tree_node = kInvalidTreeNode;
    page.partial_len = 0;
    --counts_.spilling_pages;
    ++counts_.free_pages;
    SegmentDesc& seg = SegmentForPage(page_id);
    --seg.pages_spilling;
    ++seg.pages_free;
    seg.free_list.push_back(page_id);
    if (succeeded) ++stats_.spills_completed;
    else ++stats_.spills_failed;
    return true;
  }

  // Notes a preemption event in pool telemetry (called by FifoAdmissionController).
  void RecordPreemption() noexcept { ++stats_.preemptions; }

  // kv_page_pool_invariants.h: exhaustive O(total_pages + nodes + active_pages) invariant verifier.
  inline void CheckInvariants() const;

  static constexpr size_t PagesForTokens(size_t token_count) noexcept {
    return token_count == 0 ? 0 : (token_count - 1) / kKvPageTokens + 1;
  }

 private:
  enum class EvictionTier : uint8_t { None = 0, Probation = 1, Protected = 2 };

  struct PageDesc {
    PageState state = PageState::Free;
    uint32_t active_ref = 0;
    uint32_t tree_node = kInvalidTreeNode;
    uint32_t partial_len = 0;
    double cold_since_s = -1.0;  // First ExpireColdPages call that saw this page cold.
    bool expired = false;
    std::array<int32_t, kKvPageTokens> partial_tokens{};
  };

  struct TreeNode {
    bool alive = false;
    bool proven = false;
    bool write_through_queued = false;
    bool hot_large = false;
    int32_t page_id = kInvalidPageId;
    uint32_t parent = kInvalidTreeNode;
    PageKey key{};
    std::array<int32_t, kKvPageTokens> tokens{};
    std::vector<uint32_t> children;
    std::optional<GdpCheckpointMeta> gdp_checkpoint;
    uint64_t last_use = 0;    // use_clock_ when its page became cold. No ancestor has a lower value.
    uint64_t reach_mark = 0;  // reach_scan_ of the last scan that found a checkpoint at or after this node
    EvictionTier in_eviction_list = EvictionTier::None;
    std::list<uint32_t>::iterator list_it{};
  };

  struct SpillingEntry {
    PageKey key{};
    SpillTicket ticket{};
  };

  struct ActiveSequence {
    uint64_t request_id = 0;
    uint64_t admit_order = 0;
    StateTenant tenant = kLocalTenant;
    TenantChain chain;
    PrefixUse use = PrefixUse::Prompt;
    std::vector<int32_t> tokens;
    std::vector<ImageSpanDesc> images;
    // Change the generation with every physical ID edit, including same-length
    // replacements. Token writes within a private page keep the binding valid.
    std::vector<int32_t> page_ids;
    uint64_t mapping_generation = 0;
    std::vector<BlockDigest> block_hashes;
    uint32_t partial_tokens = 0;
  };

  inline CheckpointRetention Retention(const TreeNode& node) const;
  inline double RecoveryPrice(uint32_t node_id, bool grid, const TailCharge& tails, std::optional<TailStates>& states) const;
  inline std::list<uint32_t>::iterator AllocationVictim(std::list<uint32_t>& leaves) const;

  bool NextVictimIsUnproven(EvictOrder order) const {
    if (probation_leaves_.empty() || protected_leaves_.empty()) return !probation_leaves_.empty();
    return order == EvictOrder::UnprovenFirst ||
           nodes_[probation_leaves_.front()].last_use <= nodes_[protected_leaves_.front()].last_use;
  }

  // The place of a leaf that left its eviction list: `at` is the leaf after it in the list of `tier`.
  struct LeafGap {
    EvictionTier tier = EvictionTier::None;
    std::list<uint32_t>::iterator at{};
  };

  LeafGap RemoveFromEvictionList(uint32_t node_id) noexcept {
    TreeNode& node = nodes_[node_id];
    LeafGap gap{node.in_eviction_list, {}};
    if (node.in_eviction_list == EvictionTier::Probation) {
      gap.at = probation_leaves_.erase(node.list_it);
    } else if (node.in_eviction_list == EvictionTier::Protected) {
      gap.at = protected_leaves_.erase(node.list_it);
    }
    node.in_eviction_list = EvictionTier::None;
    return gap;
  }

  // A reload uses the whole prefix, as an open does. The pages of one reload share a stamp, so only the first walk is long.
  void RestartUse(uint32_t node_id) {
    if (node_id == kInvalidTreeNode || nodes_[node_id].last_use == use_clock_) return;
    RemoveFromEvictionList(node_id);
    for (uint32_t up = node_id; up != kInvalidTreeNode && nodes_[up].last_use < use_clock_; up = nodes_[up].parent) {
      nodes_[up].last_use = use_clock_;
    }
    AddToEvictionListIfColdLeaf(node_id);
  }

  void AddToEvictionListIfColdLeaf(uint32_t node_id) { AddToEvictionListIfColdLeaf(node_id, LeafGap{}); }
  // `near`: where the search for the place starts, when it is in the list of this node. The place does not depend on it.
  void AddToEvictionListIfColdLeaf(uint32_t node_id, LeafGap near) {
    TreeNode& node = nodes_[node_id];
    if (!node.alive || node.in_eviction_list != EvictionTier::None) return;
    const PageDesc& page = pages_[static_cast<size_t>(node.page_id)];
    if (page.state != PageState::ColdCached || !node.children.empty()) return;
    // Oldest use first. The parent of an evicted leaf is as old as the leaf, so it goes next in its list: the pool gives up
    // one conversation from its end and does not take the end of each one in turn.
    const EvictionTier tier = node.proven ? EvictionTier::Protected : EvictionTier::Probation;
    auto& leaves = node.proven ? protected_leaves_ : probation_leaves_;
    auto at = leaves.end();
    if (!leaves.empty() && nodes_[leaves.back()].last_use > node.last_use) {
      // The place is before the first leaf that is not older.
      at = near.tier == tier ? near.at : leaves.begin();
      while (at != leaves.begin() && nodes_[*std::prev(at)].last_use >= node.last_use) --at;
      while (at != leaves.end() && nodes_[*at].last_use < node.last_use) ++at;
    }
    node.list_it = leaves.insert(at, node_id);
    node.in_eviction_list = tier;
  }

  void QueueWriteThrough(uint32_t node_id) {
    TreeNode& node = nodes_[node_id];
    if (node.write_through_queued) return;
    write_through_nodes_.push_back(node_id);
    node.write_through_queued = true;
    ++write_through_changes_;
  }

  void PromoteNode(uint32_t node_id) {
    TreeNode& node = nodes_[node_id];
    if (!node.alive || node.proven) return;
    node.proven = true;
    ++stats_.probation_promotions;
    QueueWriteThrough(node_id);
    if (node.in_eviction_list == EvictionTier::Probation) {
      probation_leaves_.erase(node.list_it);
      protected_leaves_.push_back(node_id);
      node.list_it = std::prev(protected_leaves_.end());
      node.in_eviction_list = EvictionTier::Protected;
    }
  }

  struct SegmentDesc {
    SegmentState state = SegmentState::Active;
    uint32_t pages_active = 0;
    uint32_t pages_cold = 0;
    uint32_t pages_spilling = 0;
    uint32_t pages_free = 0;
    uint32_t pages_expired = 0;  // Part of pages_cold.
    std::vector<int32_t> free_list;
  };

  struct ColdPageScan;  // kv_page_pool_segments.h

  uint32_t SegmentIndex(int32_t page_id) const noexcept {
    return static_cast<uint32_t>(page_id) / pages_per_segment_;
  }

  SegmentDesc& SegmentForPage(int32_t page_id) noexcept {
    return segments_[SegmentIndex(page_id)];
  }

  // kv_page_pool_segments.h: private dynamic segment helpers.
  inline uint32_t AppendSegmentInternal(bool count_as_expand);
  inline void RecordShrinkEvictions(const ShrinkResult& res, ShrinkReason reason, double now_s);
  inline void EvictColdSubtree(uint32_t root, uint32_t retiring_seg_id, PoolClock clock, bool allow_spill_retiring);
  inline void EvictColdLeafOfSegment(uint32_t node_id, uint32_t retiring_seg_id, PoolClock clock,
                                     bool allow_spill_retiring);
  inline int32_t PopLowestFreePage() noexcept;
  inline int32_t AllocateOneFreePageOutsideRetiring(PoolClock clock);
  inline void RelocateActivePage(int32_t src_pid, int32_t dst_pid);
  inline void RelocateColdPage(int32_t src_pid, int32_t dst_pid);

  // kv_page_pool_invariants.h: private invariant verifier sub-checks.
  inline std::vector<uint32_t> CheckActiveSequencesInvariants() const;
  inline void CheckPagesAndSegmentsInvariants(const std::vector<uint32_t>& computed_refs) const;
  inline void CheckPrefixTreeInvariants() const;

  void PinTreeNodeActive(uint32_t node_id, bool promote) noexcept {
    TreeNode& node = nodes_[node_id];
    RemoveFromEvictionList(node_id);
    if (promote) PromoteNode(node_id);
    PageDesc& page = pages_[static_cast<size_t>(node.page_id)];
    if (page.state == PageState::ColdCached) {
      ClearColdAge(node.page_id);
      page.state = PageState::Active;
      --counts_.cold_cached_pages;
      ++counts_.active_unique_pages;
      SegmentDesc& seg = SegmentForPage(node.page_id);
      --seg.pages_cold;
      ++seg.pages_active;
    }
    ++page.active_ref;
  }

  uint32_t AllocTreeNodeSlot() {
    if (!free_node_slots_.empty()) {
      const uint32_t id = free_node_slots_.back();
      free_node_slots_.pop_back();
      nodes_[id] = TreeNode{};
      return id;
    }
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    nodes_.emplace_back();
    return id;
  }

  uint32_t AttachFullPageToTree(int32_t page_id, const StateTenant& tenant, uint32_t parent_node,
                                const BlockDigest& block_hash, const BlockDigest& img_digest,
                                std::span<const int32_t> block_tokens) {
    const uint32_t node_id = AllocTreeNodeSlot();
    TreeNode& node = nodes_[node_id];
    node.alive = true;
    node.proven = false;
    node.page_id = page_id;
    node.parent = parent_node;
    node.key = PageKey{tenant, block_hash, img_digest};
    std::copy(block_tokens.begin(), block_tokens.end(), node.tokens.begin());

    if (parent_node != kInvalidTreeNode) {
      RemoveFromEvictionList(parent_node);
      nodes_[parent_node].children.push_back(node_id);
    }
    hash_index_.emplace(node.key, node_id);
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    page.tree_node = node_id;
    page.partial_len = 0;
    return node_id;
  }

  // Canonicalizes a full 64-token page at `block_idx` into the prefix tree, deduplicating
  // against any identical existing node in O(1). Returns true if deduplicated and freed.
  bool CanonicalizeBlockAt(ActiveSequence& seq, size_t block_idx) {
    const size_t start = block_idx * kKvPageTokens;
    const auto block_tokens = std::span<const int32_t>(seq.tokens).subspan(start, kKvPageTokens);
    const BlockDigest parent_hash = seq.block_hashes.empty() ? BlockDigest{} : seq.block_hashes.back();
    const uint32_t parent_node =
        block_idx == 0 ? kInvalidTreeNode : pages_[static_cast<size_t>(seq.page_ids[block_idx - 1])].tree_node;
    const BlockDigest img_digest = ComputeBlockImageDigest(seq.images, start, kKvPageTokens);
    const StateTenant& owner = BlockTenant(seq.tenant, seq.chain, block_idx);
    const BlockDigest block_hash = ComputePrefixBlockHash(owner, parent_hash, block_tokens, img_digest);
    const PageKey key{owner, block_hash, img_digest};

    const int32_t local_page = seq.page_ids[block_idx];
    const auto it = hash_index_.find(key);
    if (it != hash_index_.end()) {
      const TreeNode& existing = nodes_[it->second];
      if (existing.alive && existing.parent == parent_node &&
          std::equal(existing.tokens.begin(), existing.tokens.end(), block_tokens.begin())) {
        PinTreeNodeActive(it->second, seq.use == PrefixUse::Prompt);
        seq.page_ids[block_idx] = existing.page_id;
        seq.mapping_generation = ++mapping_nonce_;
        seq.block_hashes.push_back(block_hash);
        ReleaseActivePage(local_page, /*keep_in_cache=*/false);
        ++stats_.deduplicated_pages;
        return true;
      }
    }

    AttachFullPageToTree(local_page, owner, parent_node, block_hash, img_digest, block_tokens);
    seq.block_hashes.push_back(block_hash);
    return false;
  }

  uint32_t CanonicalizeUpToTail(ActiveSequence& seq, bool& tail_deduplicated) {
    tail_deduplicated = false;
    const size_t full_blocks = seq.tokens.size() / kKvPageTokens;
    if (full_blocks == 0) return 0;
    const size_t tail_block = full_blocks - 1;
    uint32_t dedup_count = 0;
    while (seq.block_hashes.size() < full_blocks) {
      const size_t idx = seq.block_hashes.size();
      const bool d = CanonicalizeBlockAt(seq, idx);
      if (d) {
        ++dedup_count;
        if (idx == tail_block) tail_deduplicated = true;
      }
    }
    return dedup_count;
  }

  // `gap`: the place that the node had in its eviction list. Its parent is as old or newer, so it goes near there.
  std::optional<GdpCheckpointMeta> DetachColdLeafNode(uint32_t node_id, LeafGap gap) {
    TreeNode& node = nodes_[node_id];
    const uint32_t parent_id = node.parent;
    std::optional<GdpCheckpointMeta> evicted_gdp = node.gdp_checkpoint;
    if (evicted_gdp.has_value()) {
      --gdp_checkpoint_count_;
      gdp_checkpoint_bytes_ =
          gdp_checkpoint_bytes_ >= evicted_gdp->bytes ? gdp_checkpoint_bytes_ - evicted_gdp->bytes : 0;
      evicted_gdp_checkpoints_.push_back(*evicted_gdp);
      ++stats_.gdp_checkpoints_evicted;
    }
    if (auto it = hash_index_.find(node.key); it != hash_index_.end() && it->second == node_id) {
      hash_index_.erase(it);
    }
    node.alive = false;
    if (node.write_through_queued) ++write_through_changes_;
    node.gdp_checkpoint.reset();
    node.children.clear();
    free_node_slots_.push_back(node_id);

    if (parent_id != kInvalidTreeNode) {
      TreeNode& parent = nodes_[parent_id];
      auto it = std::find(parent.children.begin(), parent.children.end(), node_id);
      if (it != parent.children.end()) {
        *it = parent.children.back();
        parent.children.pop_back();
      }
      AddToEvictionListIfColdLeaf(parent_id, gap);
    }
    return evicted_gdp;
  }

  // Each transition out of ColdCached calls this, so the next cold period starts at age 0.
  void ClearColdAge(int32_t page_id) noexcept {
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    page.cold_since_s = -1.0;
    if (!page.expired) return;
    page.expired = false;
    --expired_cold_pages_;
    --SegmentForPage(page_id).pages_expired;
  }

  // #297: a reload uses the whole prefix, so its ancestors must not expire before the new page. No ancestor is older
  // than its descendants, so the walk can stop at the first page without an age.
  void RestartColdAge(uint32_t node_id) noexcept {
    for (; node_id != kInvalidTreeNode; node_id = nodes_[node_id].parent) {
      const int32_t page_id = nodes_[node_id].page_id;
      if (pages_[static_cast<size_t>(page_id)].cold_since_s < 0.0) return;
      ClearColdAge(page_id);
    }
  }

  void TransitionColdToFree(int32_t page_id) noexcept {
    ClearColdAge(page_id);
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    page.state = PageState::Free;
    page.active_ref = 0;
    page.tree_node = kInvalidTreeNode;
    page.partial_len = 0;
    --counts_.cold_cached_pages;
    ++counts_.free_pages;
    SegmentDesc& seg = SegmentForPage(page_id);
    --seg.pages_cold;
    ++seg.pages_free;
    seg.free_list.push_back(page_id);
  }

  // Puts the partial tail tokens of seq into the fresh page and drops its reference to the old tail.
  void CopyPartialTail(ActiveSequence& seq, int32_t fresh_page) {
    const int32_t old_page = seq.page_ids.back();
    const PageDesc& src = pages_[static_cast<size_t>(old_page)];
    PageDesc& dst = pages_[static_cast<size_t>(fresh_page)];
    dst.partial_len = seq.partial_tokens;
    std::copy_n(src.partial_tokens.begin(), seq.partial_tokens, dst.partial_tokens.begin());
    seq.page_ids.back() = fresh_page;
    seq.mapping_generation = ++mapping_nonce_;
    ReleaseActivePage(old_page, /*keep_in_cache=*/true);
    ++stats_.cow_copies;
  }

  void ReleaseActivePage(int32_t page_id, bool keep_in_cache) {
    PageDesc& page = pages_[static_cast<size_t>(page_id)];
    if (page.active_ref == 0) return;
    --page.active_ref;
    if (page.active_ref > 0) return;

    SegmentDesc& seg = SegmentForPage(page_id);
    if (page.tree_node != kInvalidTreeNode) {
      if (keep_in_cache || !nodes_[page.tree_node].children.empty()) {
        page.state = PageState::ColdCached;
        if (nodes_[page.tree_node].write_through_queued) ++write_through_changes_;
        nodes_[page.tree_node].last_use = use_clock_;
        --counts_.active_unique_pages;
        ++counts_.cold_cached_pages;
        --seg.pages_active;
        ++seg.pages_cold;
        AddToEvictionListIfColdLeaf(page.tree_node);
      } else {
        const uint32_t node_id = page.tree_node;
        DetachColdLeafNode(node_id, RemoveFromEvictionList(node_id));
        page.state = PageState::Free;
        page.tree_node = kInvalidTreeNode;
        page.partial_len = 0;
        --counts_.active_unique_pages;
        ++counts_.free_pages;
        --seg.pages_active;
        ++seg.pages_free;
        seg.free_list.push_back(page_id);
      }
    } else {
      page.state = PageState::Free;
      page.partial_len = 0;
      --counts_.active_unique_pages;
      ++counts_.free_pages;
      --seg.pages_active;
      ++seg.pages_free;
      seg.free_list.push_back(page_id);
    }
  }

  // Allocates `count` physical pages for an active sequence (lowest active segment first).
  // Urgent demand allocation evicts only the exact deficit directly from ColdCached to Free
  // (never draining unrelated cold pages into Spilling); async SSD spills run through explicit
  // background EvictOneColdLeaf(clock, true).
  std::vector<int32_t> AllocateUrgentPages(uint32_t count, PoolClock clock) {
    std::vector<int32_t> out;
    out.reserve(count);
    while (AllocatableFreePages() < count && ColdLeafCount() > 0) {
      EvictOneColdLeaf(clock, /*allow_spill=*/false);
    }
    if (AllocatableFreePages() < count) return out;
    for (uint32_t i = 0; i < count; ++i) {
      const int32_t pid = PopLowestFreePage();
      if (pid == kInvalidPageId) break;
      PageDesc& p = pages_[static_cast<size_t>(pid)];
      p.state = PageState::Active;
      p.active_ref = 1;
      p.tree_node = kInvalidTreeNode;
      p.partial_len = 0;
      --counts_.free_pages;
      ++counts_.active_unique_pages;
      ++SegmentForPage(pid).pages_active;
      out.push_back(pid);
    }
    return out;
  }

  std::function<CheckpointRetention(uint64_t)> checkpoint_retention_;
  std::function<TailCharge(const PageKey&)> tail_charge_;
  std::function<void(TailStates&)> list_tail_states_;
  KvPagePoolConfig config_{};
  SpillBudget spill_budget_;
  PoolCounts counts_{};
  PoolStats stats_{};
  double last_shrink_log_s_ = -std::numeric_limits<double>::infinity();
  double last_expire_scan_s_ = -std::numeric_limits<double>::infinity();
  double last_stranded_scan_s_ = -std::numeric_limits<double>::infinity();
  uint32_t expired_cold_pages_ = 0;  // Part of counts_.cold_cached_pages.
  uint64_t use_clock_ = 0;           // the number of released sequences
  uint64_t reach_scan_ = 0;

  uint32_t pages_per_segment_ = 0;
  uint32_t min_segments_ = 1;
  uint32_t max_segments_ = 1;
  std::optional<uint32_t> retiring_seg_;
  std::vector<SegmentDesc> segments_;
  std::vector<PageDesc> pages_;
  std::unordered_map<int32_t, SpillingEntry> spilling_;
  std::vector<EnqueuedSpillDesc> enqueued_spills_;
  std::vector<uint32_t> write_through_nodes_;
  uint64_t write_through_changes_ = 0;  // counts each event that can give DrainProvenWriteThroughs work
  uint64_t write_through_scanned_ = 0;  // the count at the start of its last scan that offered every cold page

  std::vector<TreeNode> nodes_;
  std::vector<uint32_t> free_node_slots_;
  std::unordered_map<PageKey, uint32_t, PageKeyHash> hash_index_;
  std::list<uint32_t> probation_leaves_;
  std::list<uint32_t> protected_leaves_;
  size_t gdp_checkpoint_count_ = 0;
  uint64_t gdp_checkpoint_bytes_ = 0;
  std::vector<GdpCheckpointMeta> evicted_gdp_checkpoints_;

  uint64_t mapping_nonce_ = 0;
  std::unordered_map<uint64_t, ActiveSequence> sequences_;
};

}  // namespace crucible

// Member definitions and FIFO admission controller, one header for each concern.
#include "kv_page_pool_eviction.h"
#include "kv_page_pool_segments.h"
#include "kv_page_pool_invariants.h"
#include "kv_page_pool_admission.h"
