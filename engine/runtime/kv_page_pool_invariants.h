// KvPagePool members: exhaustive invariant verification for unit tests and fuzzing.
#pragma once

#include "kv_page_pool.h"

namespace crucible {

inline std::vector<uint32_t> KvPagePool::CheckActiveSequencesInvariants() const {
  std::vector<uint32_t> computed_refs(counts_.total_pages, 0);
  for (const auto& [seq_id, seq] : sequences_) {
    if (seq_id == 0 || seq.request_id != seq_id || seq.tokens.empty()) {
      throw std::logic_error("active sequence metadata corrupted");
    }
    const size_t expected_pages = PagesForTokens(seq.tokens.size());
    if (seq.page_ids.size() != expected_pages) {
      throw std::logic_error("active sequence page count mismatch");
    }
    const size_t full_blocks = seq.tokens.size() / kKvPageTokens;
    if (seq.block_hashes.size() > full_blocks) {
      throw std::logic_error("active sequence block_hashes size mismatch");
    }
    if (seq.partial_tokens != static_cast<uint32_t>(seq.tokens.size() % kKvPageTokens)) {
      throw std::logic_error("active sequence partial_tokens mismatch");
    }
    std::unordered_set<int32_t> unique_in_seq;
    uint32_t expected_parent = kInvalidTreeNode;
    for (size_t i = 0; i < seq.page_ids.size(); ++i) {
      const int32_t pid = seq.page_ids[i];
      if (pid < 0 || static_cast<uint32_t>(pid) >= counts_.total_pages) {
        throw std::logic_error("active sequence references out-of-range page");
      }
      if (!unique_in_seq.insert(pid).second) {
        throw std::logic_error("active sequence references duplicate page");
      }
      const PageDesc& p = pages_[static_cast<size_t>(pid)];
      if (p.state != PageState::Active) {
        throw std::logic_error("active sequence references non-Active page (use-after-evict)");
      }
      ++computed_refs[static_cast<size_t>(pid)];
      if (i < seq.block_hashes.size()) {
        if (p.tree_node == kInvalidTreeNode) {
          throw std::logic_error("committed full page missing prefix-tree node");
        }
        const TreeNode& node = nodes_[p.tree_node];
        if (!node.alive || node.page_id != pid || node.parent != expected_parent) {
          throw std::logic_error("prefix-tree parent linkage mismatch");
        }
        if (node.key.tenant != BlockTenant(seq.tenant, seq.chain, i)) {
          throw std::logic_error("tenant isolation violated in active sequence");
        }
        const auto tok_span = std::span<const int32_t>(seq.tokens).subspan(i * kKvPageTokens, kKvPageTokens);
        if (!std::equal(node.tokens.begin(), node.tokens.end(), tok_span.begin())) {
          throw std::logic_error("token content mismatch in active prefix page");
        }
        const BlockDigest img_d = ComputeBlockImageDigest(seq.images, i * kKvPageTokens, kKvPageTokens);
        if (node.key.image_digest != img_d) {
          throw std::logic_error("image digest isolation violated in active sequence");
        }
        expected_parent = p.tree_node;
      } else if (i < full_blocks) {
        if (p.tree_node != kInvalidTreeNode) {
          throw std::logic_error("deferred full decode page unexpectedly indexed in prefix tree");
        }
      } else {
        if (p.tree_node != kInvalidTreeNode) {
          throw std::logic_error("partial tail page unexpectedly indexed in prefix tree");
        }
        if (p.partial_len != seq.partial_tokens) {
          throw std::logic_error("partial tail page length mismatch");
        }
      }
    }
  }
  return computed_refs;
}

inline void KvPagePool::CheckPagesAndSegmentsInvariants(const std::vector<uint32_t>& computed_refs) const {
  uint32_t seen_free = 0, seen_active = 0, seen_cold = 0, seen_spilling = 0;
  uint32_t seen_expired = 0;
  std::vector<uint32_t> segment_expired(segments_.size(), 0);
  for (uint32_t pid = 0; pid < counts_.total_pages; ++pid) {
    const PageDesc& p = pages_[pid];
    if (p.state != PageState::ColdCached && (p.expired || p.cold_since_s >= 0.0)) {
      throw std::logic_error("page outside ColdCached has a cold age");
    }
    if (p.expired) {
      ++seen_expired;
      ++segment_expired[pid / pages_per_segment_];
    }
    if (p.active_ref != computed_refs[pid]) {
      throw std::logic_error("active_ref does not equal exact active sequence count");
    }
    switch (p.state) {
      case PageState::Free:
        ++seen_free;
        if (p.active_ref != 0 || p.tree_node != kInvalidTreeNode) {
          throw std::logic_error("Free page still has active_ref or tree_node");
        }
        break;
      case PageState::Active:
        ++seen_active;
        if (p.active_ref == 0) {
          throw std::logic_error("Active page has active_ref == 0");
        }
        break;
      case PageState::ColdCached:
        ++seen_cold;
        if (p.active_ref != 0 || p.tree_node == kInvalidTreeNode) {
          throw std::logic_error("ColdCached page has active_ref != 0 or missing tree_node");
        }
        break;
      case PageState::Spilling:
        ++seen_spilling;
        if (p.active_ref != 0 || p.tree_node != kInvalidTreeNode) {
          throw std::logic_error("Spilling page has active_ref != 0 or tree_node");
        }
        if (!spilling_.contains(static_cast<int32_t>(pid))) {
          throw std::logic_error("Spilling page missing from spilling map");
        }
        break;
    }
  }

  if (seen_free != counts_.free_pages || seen_active != counts_.active_unique_pages ||
      seen_cold != counts_.cold_cached_pages || seen_spilling != counts_.spilling_pages) {
    throw std::logic_error("cached PoolCounts disagree with page scan");
  }

  bool expired_ok = seen_expired == expired_cold_pages_;
  for (size_t s = 0; s < segments_.size(); ++s) expired_ok &= segments_[s].pages_expired == segment_expired[s];
  if (!expired_ok) throw std::logic_error("expired page counts disagree with page scan");

  if (segments_.size() * size_t(pages_per_segment_) != size_t(counts_.total_pages)) {
    throw std::logic_error("segment count * pages_per_segment disagrees with total_pages");
  }
  std::unordered_set<int32_t> free_seen;
  uint32_t seg_sum_free = 0, seg_sum_active = 0, seg_sum_cold = 0, seg_sum_spilling = 0;
  for (uint32_t s = 0; s < segments_.size(); ++s) {
    const SegmentDesc& seg = segments_[s];
    uint32_t sf = 0, sa = 0, sc = 0, ss = 0;
    const uint32_t base = s * pages_per_segment_;
    for (uint32_t off = 0; off < pages_per_segment_; ++off) {
      switch (pages_[base + off].state) {
        case PageState::Free: ++sf; break;
        case PageState::Active: ++sa; break;
        case PageState::ColdCached: ++sc; break;
        case PageState::Spilling: ++ss; break;
      }
    }
    if (sf != seg.pages_free || sa != seg.pages_active || sc != seg.pages_cold || ss != seg.pages_spilling) {
      throw std::logic_error("segment cached page counts disagree with page scan");
    }
    if (seg.free_list.size() != seg.pages_free) {
      throw std::logic_error("segment free_list size disagrees with segment pages_free");
    }
    for (int32_t pid : seg.free_list) {
      if (pid < static_cast<int32_t>(base) || pid >= static_cast<int32_t>(base + pages_per_segment_) ||
          pages_[static_cast<size_t>(pid)].state != PageState::Free || !free_seen.insert(pid).second) {
        throw std::logic_error("segment free_list contains invalid or duplicate page");
      }
    }
    seg_sum_free += sf;
    seg_sum_active += sa;
    seg_sum_cold += sc;
    seg_sum_spilling += ss;
  }
  if (seg_sum_free != counts_.free_pages || seg_sum_active != counts_.active_unique_pages ||
      seg_sum_cold != counts_.cold_cached_pages || seg_sum_spilling != counts_.spilling_pages) {
    throw std::logic_error("sum of segment counts disagrees with global PoolCounts");
  }

  if (spilling_.size() != counts_.spilling_pages || spill_budget_.PendingPages() != counts_.spilling_pages) {
    throw std::logic_error("spilling count disagrees with SpillBudget::PendingPages");
  }
}

inline void KvPagePool::CheckPrefixTreeInvariants() const {
  size_t expected_probation = 0, expected_protected = 0;
  size_t alive_nodes = 0;
  size_t gdp_count = 0;
  uint64_t gdp_bytes = 0;
  for (uint32_t nid = 0; nid < nodes_.size(); ++nid) {
    const TreeNode& n = nodes_[nid];
    if (!n.alive) continue;
    ++alive_nodes;
    const PageDesc& p = pages_[static_cast<size_t>(n.page_id)];
    if (p.tree_node != nid) {
      throw std::logic_error("tree node and page descriptor back-pointer mismatch");
    }
    if (p.state != PageState::Active && p.state != PageState::ColdCached) {
      throw std::logic_error("alive tree node points to Free or Spilling page");
    }
    if (n.parent != kInvalidTreeNode) {
      // Eviction of an expired page takes its descendants, so they must be expired too.
      const PageDesc& up = pages_[static_cast<size_t>(nodes_[n.parent].page_id)];
      if (up.state == PageState::ColdCached && nodes_[n.parent].last_use < n.last_use) {
        throw std::logic_error("cold prefix page has an older use than its descendant");
      }
      if ((up.expired && !p.expired) ||
          (up.cold_since_s >= 0.0 && (p.cold_since_s < 0.0 || p.cold_since_s > up.cold_since_s))) {
        throw std::logic_error("prefix page is older than its descendant");
      }
    }
    if (n.gdp_checkpoint.has_value()) {
      ++gdp_count;
      gdp_bytes = KvSaturatingAdd(gdp_bytes, n.gdp_checkpoint->bytes);
    }
    const bool should_be_leaf = (p.state == PageState::ColdCached && n.children.empty());
    if (should_be_leaf) {
      if (n.proven) {
        if (n.in_eviction_list != EvictionTier::Protected) {
          throw std::logic_error("proven cold leaf missing from protected eviction list");
        }
        ++expected_protected;
      } else {
        if (n.in_eviction_list != EvictionTier::Probation) {
          throw std::logic_error("unproven cold leaf missing from probation eviction list");
        }
        ++expected_probation;
      }
    } else if (n.in_eviction_list != EvictionTier::None) {
      throw std::logic_error("non-cold-leaf node present in eviction list");
    }
  }

  if (alive_nodes != hash_index_.size()) {
    throw std::logic_error("alive prefix-tree node count disagrees with hash_index");
  }
  if (probation_leaves_.size() != expected_probation || protected_leaves_.size() != expected_protected) {
    throw std::logic_error("eviction list size disagrees with cold leaf scan");
  }
  for (const auto* leaves : {&probation_leaves_, &protected_leaves_}) {
    uint64_t last = 0;
    for (const uint32_t id : *leaves) {
      if (nodes_[id].last_use < last) throw std::logic_error("eviction list is not in the order of last use");
      last = nodes_[id].last_use;
    }
  }
  if (write_through_scanned_ == write_through_changes_) {
    for (const uint32_t id : write_through_nodes_) {
      if (!nodes_[id].alive || !nodes_[id].write_through_queued ||
          pages_[static_cast<size_t>(nodes_[id].page_id)].state == PageState::ColdCached) {
        throw std::logic_error("a page write waits, but the queue has no mark for a scan");
      }
    }
  }
  if (counts_.cold_cached_pages > 0 && probation_leaves_.empty() && protected_leaves_.empty()) {
    throw std::logic_error("ColdCached pages exist with zero evictable cold leaves");
  }
  if (gdp_count != gdp_checkpoint_count_ || gdp_bytes != gdp_checkpoint_bytes_) {
    throw std::logic_error("GDP checkpoint accounting mismatch");
  }
}

// Exhaustive O(total_pages + nodes + active_pages) invariant verifier for unit tests and fuzzing.
// Throws std::logic_error on the first invariant violation.
inline void KvPagePool::CheckInvariants() const {
  if (!counts_.Conserved()) {
    throw std::logic_error("page conservation invariant violated");
  }
  const std::vector<uint32_t> computed_refs = CheckActiveSequencesInvariants();
  CheckPagesAndSegmentsInvariants(computed_refs);
  CheckPrefixTreeInvariants();
}

}  // namespace crucible
