// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "full_kv_storage.h"
#include "plugin_batch_serve.h"

#include <algorithm>
#include <filesystem>
#include <set>
#include <sys/stat.h>

namespace crucible::ffi {

// Scope disk state to the actual pack, including a replacement under the same path.
inline std::string FullKvPackIdentity(const std::string& root, const auto& checkpoint) {
  std::set<std::string> files{"config.json"};
  for (const auto& [_, shard] : checkpoint.IndexMap()) files.insert(shard);
  for (const char* file : {"model.safetensors.index.json", "tokenizer.json"}) {
    if (std::filesystem::exists(std::filesystem::path(root) / file)) files.insert(file);
  }
  Sha256 hash;
  for (const auto& file : files) {
    struct stat s{};
    const auto path = std::filesystem::path(root) / file;
    if (::stat(path.c_str(), &s) != 0 || !S_ISREG(s.st_mode))
      throw Failure(CRUCIBLE_E_CONFIG, "cannot identify checkpoint file: " + file);
    const uint64_t stamp[] = {s.st_dev, s.st_ino, uint64_t(s.st_size), uint64_t(s.st_mtim.tv_sec),
                              uint64_t(s.st_mtim.tv_nsec), uint64_t(s.st_ctim.tv_sec), uint64_t(s.st_ctim.tv_nsec)};
    hash.Update(reinterpret_cast<const uint8_t*>(stamp), sizeof(stamp));
  }
  return hash.HexDigest();
}

inline KvSegmentControllerConfig FullKvConfig(const SessionConfig& sc, const FullKvLayout& layout,
                                              const std::string& identity) {
  KvSegmentControllerConfig c;
  c.pages_per_segment = sc.kv_pages_per_segment ? sc.kv_pages_per_segment : layout.pages_per_segment;
  c.max_segments = sc.kv_max_segments ? sc.kv_max_segments : kKvMaxSegments;
  if (sc.kv_pool_pages) {
    c.pages_per_segment = sc.kv_pool_pages;
    c.max_segments = 1;
  }
  c.min_segments = sc.kv_min_segments ? sc.kv_min_segments : std::min(2u, c.max_segments);
  c.initial_segments = c.min_segments;
  c.max_active_sequences = std::max(1, sc.slots);
  c.page_payload_bytes = layout.PageBytes();
  if (!layout.row_bytes || !c.pages_per_segment || c.pages_per_segment > kKvDefaultPagesPerSegment * kKvMaxSegments ||
      c.max_segments > kKvMaxSegments || c.min_segments > c.max_segments ||
      (!sc.state_dir.empty() && identity.empty())) throw Failure(CRUCIBLE_E_CONFIG, "invalid full-attention KV pool");
  c.segment_alloc_bytes = c.page_payload_bytes * c.pages_per_segment;
  c.reserve_bytes = uint64_t(std::max(0, sc.host_reserve_mib)) << 20;
  c.idle_shrink_seconds = sc.kv_idle_shrink_seconds;
  c.cold_max_idle_seconds = sc.kv_cold_max_idle_seconds;
  c.state_dir = sc.state_dir;
  c.state_disk_gib = sc.state_disk_gib;
  c.state_disk_write_gib_per_day = sc.state_disk_write_gib_per_day;
  c.state_disk_max_temp_c = sc.state_disk_max_temp_c;
  c.state_disk_write_delay_ms = sc.state_disk_write_delay_ms;
  c.spill_identity = std::string(layout.family) + "|full-kv-v1|" + identity + "|page=" +
      std::to_string(c.page_payload_bytes) + "|fixed=" + std::to_string(layout.FixedBytes(layout.window)) +
      "|exact=" + std::to_string(NumericsExact());
  return c;
}

struct FullKvLease {
  int slot = -1;
  bool cache = false;
  uint64_t epoch = 0;
  size_t captured = 0, cut = 0;
  double opened = 0;
  StateTenant tenant{};
};

class FullKvPool : public PagedKvCoordinator<FullKvStorage> {
  using Tokens = std::span<const int>;
  using Tail = CheckpointStore::OffGridIterator;
  struct Match {
    size_t count = 0;
    uint64_t grid = 0;
    std::optional<Tail> tail;
    std::vector<uint8_t> private_rows{};
  };

 public:
  FullKvPool(FullKvLayout layout, const SessionConfig& sc, const std::string& identity,
             std::unique_ptr<FullKvMemory> memory)
      : FullKvPool(layout, FullKvConfig(sc, layout, identity), sc, std::move(memory)) {}

  std::string_view Family() const { return layout_.family; }
  uint64_t Epoch() const { return epoch_; }
  void Settle() {
    storage_.Synchronize();
    FlushSpills();
  }
  void CheckLane(int context, size_t draft_bytes) const {
    if (pool_.ActiveSequenceCount() >= MaxSlots()) throw Failure(CRUCIBLE_E_REFUSED, "no free KV execution lane");
    const auto bytes = layout_.FixedBytes(context) + (KvPagePool::PagesForTokens(context) + 1) * sizeof(uint8_t*);
    if (draft_bytes > SIZE_MAX - bytes || !storage_.HasRoom(bytes + draft_bytes, config_.reserve_bytes))
      throw Failure(CRUCIBLE_E_REFUSED, "kv_pool_busy: insufficient memory for private attention state");
  }
  bool CacheEnabled() const { return checkpoints_.CacheBudgetBytes() != 0; }
  bool CanRestore(const OpenRequest& req) const {
    return CacheEnabled() && resume_ && req.cache_control == "auto" && req.ids.size() > 1;
  }

  size_t Open(FullKvLease& lease, uint64_t id, uint64_t seq, const OpenRequest& req, Tokens keys,
              StateTenant tenant, uint8_t** table, int context, const auto& planes) {
    lease.opened = SteadyNowSeconds();
    lease.cache = CacheEnabled() && req.cache_control != "bypass";
    lease.tenant = lease.cache ? tenant : BypassTenant();
    for (int i = 0; i < int(MaxSlots()); ++i) if (storage_.IsIdle(i)) { lease.slot = i; break; }
    std::string error;
    if (lease.slot < 0) throw Failure(CRUCIBLE_E_REFUSED, "no free KV execution lane");
    if (!BeginOpen(lease.slot, seq, error)) throw Failure(CRUCIBLE_E_REFUSED, error);
    if (KvPagePool::PagesForTokens(keys.size()) > pool_.MaxTotalPages())
      throw Failure(CRUCIBLE_E_REFUSED, "prompt exceeds unified KV pool capacity");
    storage_.Connect(lease.slot, table, context);
    Match match;
    if (CanRestore(req)) {
      // Recompute the last logit. For an exact full-page hit, an unwrapped
      // Muse ring can also resume one row before the stored boundary.
      const bool trim = !layout_.convolution && keys.size() <= layout_.window && keys.size() % kKvPageTokens == 0;
      const auto prefix = trim ? keys : keys.first(keys.size() - 1);
      if (SpillStore()) Reload(tenant, prefix);
      match = Find(tenant, prefix, true);
      if (match.count == keys.size()) ShortenGrid(tenant, keys, match);
    }
    lease.epoch = epoch_;
    size_t restored = match.count;
    const bool admitted = AdmitAndBind(lease.slot, id, seq, lease.tenant, keys, {}, restored, error,
        [&] { return Restore(seq, match, planes); }, ClassifyPrefix(req.penalty_prompt, keys.size()));
    if (!admitted) throw Failure(CRUCIBLE_E_REFUSED, error);
    return restored;
  }

  // A producer can finish after another request opened. Copy only on this race, then
  // canonicalize. Re-admission could lose the consumer's reservation under pressure.
  size_t LateRestore(const FullKvLease& lease, uint64_t seq, Tokens keys, const auto& planes) {
    auto prefix = keys.first(keys.size() - 1);
    auto match = Find(lease.tenant, prefix, false);
    if (!match.count || !Restore(seq, match, planes)) return 0;
    const auto plan = pool_.PlanPrefix(lease.tenant, prefix, {});
    for (size_t i = 0; i < match.count / kKvPageTokens; ++i)
      storage_.CopyRelocatedPage(PageSpan(seq)[i], plan.matched_page_ids.at(i), kKvPageTokens);
    Written(lease, seq, match.count);
    return match.count;
  }

  void Written(const FullKvLease& lease, uint64_t seq, size_t n) {
    MarkWrittenTokens(seq, n);
    if (lease.cache) CanonicalizeCompletedBlocks(lease.slot, seq, n / kKvPageTokens);
  }

  void Save(uint64_t seq, const FullKvLease& lease, Tokens keys, bool refresh, const auto& planes) {
    const size_t n = keys.size(), blocks = n / kKvPageTokens, rem = n % kKvPageTokens;
    if (!lease.cache || !n || n != WrittenTokens(seq)) return;
    const size_t charge = rem ? sizeof(FullKvTail) + layout_.FixedBytes(n) + layout_.PageBytes(rem) + rem * sizeof(int)
                              : checkpoints_.GridEntryBytes();
    const size_t budget = checkpoints_.CacheBudgetBytes();
    if (charge > budget) return;
    PruneOrphans();
    // Sample available host memory once before eviction so OS frees are never double-counted with reclaimed bytes.
    const auto host_avail = config_.reserve_bytes ? storage_.AvailableHostBytes() : std::nullopt;
    if (rem) {
      const auto parent = blocks ? pool_.SequenceBlockKey(seq, blocks - 1) : std::nullopt;
      if (blocks && !parent) return;
      const auto found = FindTail(lease.tenant, parent, keys, blocks);
      Tail prior = checkpoints_.OffGrid().end();
      if (found && (*found)->tokens == n) prior = *found;
      const bool has_prior = prior != checkpoints_.OffGrid().end();
      if (has_prior && !refresh && prior->draft_rows >= planes.DraftRows()) {
        checkpoints_.TouchOffGrid(prior);
        return;
      }
      const size_t prior_bytes = has_prior ? prior->charge : 0;
      const auto* prior_ptr = has_prior ? &*prior : nullptr;
      const auto place = checkpoints_.PlaceAfter(parent, keys);
      const auto suffix = keys.last(rem);
      FullKvTail entry{parent, lease.tenant, n, charge, {suffix.begin(), suffix.end()}, {}};
      const auto draft = planes.Draft(n, planes.DraftRows(), false);
      size_t extra = 0;
      for (const auto& part : draft) extra += part.Bytes();
      bool admitted = false;
      if (extra && extra <= budget - charge) {
        admitted = EvictForHost(charge + extra, charge + extra, budget, place, host_avail,
                                prior_bytes, prior_bytes, {}, prior_ptr);
        if (admitted) {
          entry.charge += extra;
          entry.draft_rows = planes.DraftRows();
        }
      }
      if (!admitted) {
        if (has_prior && !refresh) {
          checkpoints_.TouchOffGrid(prior);
          return;
        }
        if (!EvictForHost(charge, charge, budget, place, host_avail, prior_bytes, prior_bytes, {}, prior_ptr))
          return;
      }
      if (has_prior) checkpoints_.EraseOffGrid(prior);
      Capture(seq, n, entry.state, planes);
      if (entry.draft_rows) {
        entry.draft.resize(extra);
        storage_.Transfer(draft, entry.draft, false);
      }
      checkpoints_.InsertOffGrid(std::move(entry));
    } else {
      auto previous = pool_.GetGdpCheckpoint(seq, blocks - 1);
      const auto* prev_data = previous ? checkpoints_.FindGrid(previous->checkpoint_id) : nullptr;
      if (!refresh && prev_data) return;
      const auto node = pool_.SequenceBlockNode(seq, blocks - 1);
      if (node == kInvalidTreeNode) return;
      const size_t host_need = layout_.FixedBytes(n);
      const size_t prev_budget = prev_data ? charge : 0;
      const size_t prev_host = prev_data ? prev_data->size() : 0;
      const uint64_t pinned_id = prev_data ? previous->checkpoint_id : 0;
      const std::span<const uint64_t> pinned = prev_data ? std::span(&pinned_id, 1) : std::span<const uint64_t>{};
      if (!EvictForHost(charge, host_need, budget, {node, n}, host_avail, prev_budget, prev_host, pinned)) return;
      if (prev_data) checkpoints_.EraseGrid(previous->checkpoint_id);
      std::vector<uint8_t> bytes;
      Capture(seq, n, bytes, planes);
      const auto id = checkpoints_.NextGridId();
      checkpoints_.StoreGrid(id, std::move(bytes), node, n);
      if (!pool_.AttachGdpCheckpoint(seq, blocks - 1, id, charge)) {
        checkpoints_.EraseGrid(id);
        return;
      }
      if (refresh && SpillStore()) checkpoints_.Upgraded().insert(id);
    }
    ++epoch_;
  }

 private:
  FullKvPool(FullKvLayout layout, const KvSegmentControllerConfig& c, const SessionConfig& sc,
             std::unique_ptr<FullKvMemory> memory)
      : PagedKvCoordinator(FullKvStorage(layout, c, std::move(memory)), c, layout.FixedBytes(layout.window),
                           size_t(std::max(0, sc.cache_mib)) << 20), layout_(layout), resume_(sc.slot_resume) {}

  bool HostHasRoom(std::optional<uint64_t> host_avail, size_t need, size_t reclaimed) const {
    if (!config_.reserve_bytes || !host_avail) return true;
    const uint64_t total = *host_avail > UINT64_MAX - reclaimed ? UINT64_MAX : *host_avail + reclaimed;
    return total >= config_.reserve_bytes && need <= total - config_.reserve_bytes;
  }

  // Evicts checkpoints until both `budget` and the host reserve hold for the incoming payload.
  // Evicts nothing when even removing every evictable entry cannot satisfy both bounds.
  bool EvictForHost(size_t budget_need, size_t host_need, size_t budget, const CheckpointPlace& incoming,
                    std::optional<uint64_t> host_avail, size_t budget_credit = 0, size_t host_credit = 0,
                    std::span<const uint64_t> pinned = {}, const FullKvTail* protected_off = nullptr) {
    const auto eff_budget = [&]() {
      const size_t total = checkpoints_.TotalBytes();
      return total >= budget_credit ? total - budget_credit : 0;
    };
    if (eff_budget() + budget_need <= budget && HostHasRoom(host_avail, host_need, host_credit)) return true;
    size_t evictable_budget = 0;
    size_t evictable_host = 0;
    for (const auto& [id, entry] : checkpoints_.Grid()) {
      if (std::find(pinned.begin(), pinned.end(), id) != pinned.end()) continue;
      evictable_budget += checkpoints_.GridEntryBytes();
      evictable_host += entry.data.size();
    }
    for (const auto& entry : checkpoints_.OffGrid()) {
      if (&entry == protected_off) continue;
      evictable_budget += entry.charge;
      evictable_host += entry.charge;
    }
    const size_t eff = eff_budget();
    const size_t min_budget = eff >= evictable_budget ? eff - evictable_budget : 0;
    const size_t max_reclaim = host_credit > SIZE_MAX - evictable_host ? SIZE_MAX : host_credit + evictable_host;
    if (min_budget + budget_need > budget || !HostHasRoom(host_avail, host_need, max_reclaim)) return false;
    size_t reclaimed = host_credit;
    while (eff_budget() + budget_need > budget || !HostHasRoom(host_avail, host_need, reclaimed)) {
      const auto ranked = checkpoints_.Rank(incoming);
      using Ranked = std::remove_cvref_t<decltype(ranked.front())>;
      const Ranked* victim = nullptr;
      for (const Ranked& c : ranked) {
        const bool keeps = c.off_grid ? &**c.off_grid == protected_off
                                      : !c.grid_id || std::find(pinned.begin(), pinned.end(), c.grid_id) != pinned.end();
        if (keeps) continue;
        const bool cheaper = !victim || c.cost < victim->cost ||
                             (c.cost == victim->cost && c.use.order < victim->use.order);
        if (cheaper) victim = &c;
      }
      if (!victim) return false;
      size_t freed = 0;
      if (victim->off_grid) {
        freed = (*victim->off_grid)->charge;
        checkpoints_.EraseOffGrid(*victim->off_grid);
      } else {
        const auto* data = checkpoints_.FindGrid(victim->grid_id);
        freed = data ? data->size() : 0;
        checkpoints_.EraseGrid(victim->grid_id);
      }
      reclaimed = reclaimed > SIZE_MAX - freed ? SIZE_MAX : reclaimed + freed;
    }
    return true;
  }

  std::optional<Tail> FindTail(const StateTenant& tenant, const std::optional<PageKey>& parent,
                               Tokens ids, size_t blocks) {
    std::optional<Tail> best;
    auto& tails = checkpoints_.OffGrid();
    for (auto it = tails.begin(); it != tails.end(); ++it) {
      if (it->tenant != tenant || it->last_full_key != parent || it->tokens > ids.size() ||
          it->tokens / kKvPageTokens != blocks || (best && it->tokens <= (*best)->tokens)) continue;
      if (std::ranges::equal(it->suffix, ids.subspan(blocks * kKvPageTokens, it->suffix.size()))) best = it;
    }
    return best;
  }
  void Reload(const StateTenant& tenant, Tokens ids) {
    const auto tail = [&](const PageKey& key, size_t blocks) { return bool(FindTail(tenant, key, ids, blocks)); };
    ReloadSpilledPrefix(tenant, ids, {}, tail, [&](const PageKey& key, size_t blocks) {
      return tail(key, blocks) || SpillStore()->HasGdpCheckpoint(key);
    });
  }
  Match BestTail(const StateTenant& tenant, Tokens ids, const PrefixPlan& plan) {
    Match best;
    auto& tails = checkpoints_.OffGrid();
    for (auto it = tails.begin(); it != tails.end(); ++it) {
      const size_t b = it->tokens / kKvPageTokens;
      if (it->tenant != tenant || b > plan.matched_nodes.size() || it->tokens <= best.count) continue;
      if (b && (!it->last_full_key || it->last_full_key->prefix_block_hash != plan.matched_hashes[b - 1])) continue;
      const auto suffix = ids.subspan(b * kKvPageTokens);
      const auto end = std::ranges::mismatch(it->suffix, suffix);
      const size_t common = size_t(end.in1 - it->suffix.begin());
      if (!common) continue;
      // Before the first ring wrap, Muse can take just the leading rows of
      // every plane. Inkling's convolution history requires an exact cut.
      if (common != it->suffix.size() && (layout_.convolution || it->tokens > layout_.window)) continue;
      const size_t n = b * kKvPageTokens + common;
      if (n > best.count) best = {n, 0, it};
    }
    return best;
  }
  Match Find(const StateTenant& tenant, Tokens ids, bool disk) {
    const auto plan = pool_.PlanPrefix(tenant, ids, {});
    const auto best = BestTail(tenant, ids, plan);
    for (size_t b = plan.matched_nodes.size(); b > 0; --b) {
      const size_t n = b * kKvPageTokens;
      if (best.count >= n) break;
      const auto node = plan.matched_nodes[b - 1];
      const auto meta = pool_.GetNodeGdpCheckpoint(node);
      if (meta && checkpoints_.FindGrid(meta->checkpoint_id)) return {n, meta->checkpoint_id, {}};
      const PageKey key{tenant, plan.matched_hashes[b - 1], {}};
      if (!disk || !SpillStore() || !SpillStore()->HasGdpCheckpoint(key) ||
          checkpoints_.GridEntryBytes() > checkpoints_.CacheBudgetBytes()) continue;
      const auto* keep = best.tail ? &**best.tail : nullptr;
      const auto charge = checkpoints_.GridEntryBytes();
      const auto budget = checkpoints_.CacheBudgetBytes();
      const size_t reload_peak = 2 * layout_.FixedBytes(n);
      const auto host_avail = config_.reserve_bytes ? storage_.AvailableHostBytes() : std::nullopt;
      if (!EvictForHost(charge, reload_peak, budget, {node, n}, host_avail, 0, 0, {}, keep)) continue;
      std::vector<uint8_t> bytes;
      if (!SpillStore()->TryReloadGdpCheckpoint(key, bytes, layout_.FixedBytes(n))) continue;
      const auto id = checkpoints_.NextGridId();
      checkpoints_.StoreGrid(id, std::move(bytes), node, n, {}, false, keep);
      if (pool_.AttachGdpCheckpointByKey(key, uint32_t(n), id, charge)) return {n, id, {}};
      checkpoints_.EraseGrid(id);
    }
    return best;
  }
  void ShortenGrid(const StateTenant& tenant, Tokens ids, Match& match) {
    const auto plan = pool_.PlanPrefix(tenant, ids);
    const size_t live = kKvPageTokens - 1;
    // Admission may evict this page to make room for its writable copy.
    // Keep just the live rows until the caller binds the new table.
    match.private_rows.resize(layout_.PageBytes(live));
    const auto block = storage_.Tail(plan.matched_page_ids.back(), live);
    storage_.Transfer(std::span(&block, 1), match.private_rows, false);
    --match.count;
  }
  std::vector<KvPlanes> Blocks(uint64_t seq, size_t n, const auto& planes) {
    auto blocks = planes(n);
    const size_t rem = n % kKvPageTokens;
    if (rem) blocks.push_back(storage_.Tail(PageSpan(seq)[n / kKvPageTokens], rem));
    return blocks;
  }
  void Capture(uint64_t seq, size_t n, std::vector<uint8_t>& bytes, const auto& planes) {
    bytes.resize(layout_.FixedBytes(n) + layout_.PageBytes(n % kKvPageTokens));
    storage_.Transfer(Blocks(seq, n, planes), bytes, false);
  }
  bool Restore(uint64_t seq, Match& match, const auto& planes) {
    auto blocks = Blocks(seq, match.count, planes);
    if (match.tail) {
      auto& entry = **match.tail;
      storage_.Transfer(blocks, entry.state, true, (entry.tokens - match.count) * layout_.row_bytes);
      if (match.count == entry.tokens && entry.draft_rows) {
        const auto draft = planes.Draft(match.count, entry.draft_rows, true);
        if (!draft.empty()) storage_.Transfer(draft, entry.draft, true);
      }
      checkpoints_.TouchOffGrid(*match.tail);
    } else {
      const auto* state = checkpoints_.FindGrid(match.grid);
      if (!state) return false;
      if (!match.private_rows.empty()) {
        storage_.Transfer(std::span(blocks).last(1), match.private_rows, true);
        blocks.pop_back();
      }
      storage_.Transfer(blocks, std::span(const_cast<uint8_t*>(state->data()), state->size()), true,
                        match.private_rows.empty() ? 0 : layout_.row_bytes);
      checkpoints_.TouchGrid(match.grid);
    }
    return true;
  }

  FullKvLayout layout_;
  bool resume_;
  uint64_t epoch_ = 0;
};

}  // namespace crucible::ffi
