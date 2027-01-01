// The recurrent states that the host keeps for one paged KV pool. Grid and off-grid checkpoints share one byte budget, and
// the one that costs least to lose leaves first. NemoChonk, GLM-5.3, DeepSeek-V4.1 and Hy4.1 use it. Pure host code: one
// controller thread calls every method.
#pragma once

#include "kv_page_pool.h"
#include "kv_spill_policy.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <list>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace crucible {

// Where a checkpoint is in the prefix tree: after the full page `node` and then the tokens of `suffix`.
struct CheckpointPlace {
  uint32_t node = kInvalidTreeNode;  // kInvalidTreeNode: no full page, or its page is not in the tree now
  size_t tokens = 0;                 // from the start of the text; 0: no place
  std::span<const int32_t> suffix{};  // shorter than one page
};

// The last save, match or load of a checkpoint.
struct CheckpointUse {
  uint64_t save = 0;   // the saves of the store until then
  uint64_t order = 0;  // its number among all uses
};

// What the store keeps with each checkpoint.
struct CheckpointRecord {
  uint64_t id = 0;      // the number of its save
  uint64_t before = 0;  // the ID of the nearest checkpoint before it in the same text at the last save; 0: none
  CheckpointUse use;
  uint64_t shared_use = 0;  // order of the last explicit shared-start hint, independent of ordinary resumes
};

// Suffix() gives the tokens after the page of last_full_key.
template <class E>
concept OffGridCheckpoint = requires(E& entry, const E& stored) {
  { stored.last_full_key } -> std::convertible_to<const std::optional<PageKey>&>;
  { stored.charge } -> std::convertible_to<size_t>;
  { entry.record } -> std::same_as<CheckpointRecord&>;
  { stored.TokenCount() } -> std::same_as<size_t>;
  { stored.Suffix() } -> std::convertible_to<std::span<const int32_t>>;
};

// A grid payload belongs to a full page: the pool holds its ID. An off-grid entry also holds the rows after its last full
// page.
template <OffGridCheckpoint OffGridEntry>
class HostCheckpointStore {
 public:
  struct GridEntry {
    CheckpointPayload data;
    uint32_t node = kInvalidTreeNode;
    CheckpointRecord record;
  };
  using GridMap = std::unordered_map<uint64_t, GridEntry>;
  using OffGridList = std::list<OffGridEntry>;  // most recently used first
  using OffGridIterator = typename OffGridList::iterator;

  // The pool must outlive the store.
  HostCheckpointStore(const KvPagePool& pool, size_t grid_entry_bytes, size_t cache_budget_bytes)
      : pool_(pool), grid_entry_bytes_(grid_entry_bytes), cache_budget_bytes_(cache_budget_bytes) {}

  size_t GridEntryBytes() const noexcept { return grid_entry_bytes_; }
  size_t CacheBudgetBytes() const noexcept { return cache_budget_bytes_; }
  size_t GridCount() const noexcept { return grid_.size(); }
  size_t OffGridCount() const noexcept { return off_grid_.size(); }
  size_t OffGridBytes() const noexcept { return off_grid_bytes_; }
  size_t TotalBytes() const noexcept { return grid_.size() * grid_entry_bytes_ + off_grid_bytes_; }
  const GridMap& Grid() const noexcept { return grid_; }
  // The payloads that must replace an older file with the same page key. The spill writer removes the IDs it queued.
  std::unordered_set<uint64_t>& Upgraded() noexcept { return upgraded_; }
  // In-flight upgrade spill tickets (ticket_id -> checkpoint_id) so failed writes restore upgraded_.
  std::unordered_map<uint64_t, uint64_t>& InFlightUpgrades() noexcept { return in_flight_upgrades_; }
  const std::unordered_map<uint64_t, uint64_t>& InFlightUpgrades() const noexcept { return in_flight_upgrades_; }

  uint64_t NextGridId() noexcept { return ++last_grid_id_; }
  const std::vector<uint8_t>* FindGrid(uint64_t cid) const noexcept {
    const auto it = grid_.find(cid);
    return it == grid_.end() ? nullptr : &it->second.data.Bytes();
  }
  // A resume is a use. Without this a shared prefix that every request resumes from gets old like one that none does.
  void TouchGrid(uint64_t cid) noexcept {
    if (const auto it = grid_.find(cid); it != grid_.end()) it->second.record.use = {saves_, ++uses_};
  }
  // The family has matched the tenant, text and images. An ordinary hit must not promote a shared start.
  void MarkSharedGrid(uint64_t cid) noexcept {
    if (const auto it = grid_.find(cid); it != grid_.end()) it->second.record.shared_use = ++shared_uses_;
  }
  void MarkSharedOffGrid(OffGridEntry& entry) noexcept {
    // A settings header shorter than one page can otherwise displace a long reusable start.
    if (entry.TokenCount() >= kKvPageTokens) entry.record.shared_use = ++shared_uses_;
  }
  // A longer hit skips capture at the shared boundary. Only follow full pages of this sequence.
  void MarkSharedGridPrefix(uint64_t seq, size_t tokens, size_t matched) {
    if (!tokens || tokens > matched || tokens % kKvPageTokens) return;
    if (const auto meta = pool_.GetGdpCheckpoint(seq, tokens / kKvPageTokens - 1)) MarkSharedGrid(meta->checkpoint_id);
  }

  struct RecycleScope {
    HostCheckpointStore& store;
    bool prev = false;
    explicit RecycleScope(HostCheckpointStore& s) : store(s), prev(s.recycle_armed_) { store.recycle_armed_ = true; }
    RecycleScope(const RecycleScope&) = delete;
    RecycleScope& operator=(const RecycleScope&) = delete;
    ~RecycleScope() {
      store.recycle_armed_ = prev;
      if (!prev) store.DropRecycledBuffer();
    }
  };
  RecycleScope ArmBufferRecycle() noexcept { return RecycleScope(*this); }
  // Reuses a superseded or evicted fixed-size checkpoint buffer to avoid mmap/page-fault churn
  // on 30+ MiB recurrent states, releasing any spare buffer when RecycleScope exits.
  std::vector<uint8_t> TakeCheckpointBuffer() {
    if (recycled_buf_.size() == grid_entry_bytes_) return std::exchange(recycled_buf_, {});
    return std::vector<uint8_t>(grid_entry_bytes_);
  }
  void DropRecycledBuffer() noexcept {
    recycled_buf_.clear();
    recycled_buf_.shrink_to_fit();
  }

  void EraseGrid(uint64_t cid) {
    upgraded_.erase(cid);
    const auto it = grid_.find(cid);
    if (it == grid_.end()) return;
    if (recycle_armed_ && recycled_buf_.empty() && it->second.data.size() == grid_entry_bytes_) {
      recycled_buf_ = it->second.data.Recycle();
    }
    const CheckpointRecord gone = it->second.record;
    grid_.erase(it);
    PassLinkOn(gone);
  }
  void ReclaimEvicted(KvPagePool& pool) {
    for (const auto& meta : pool.DrainEvictedGdpCheckpoints()) EraseGrid(meta.checkpoint_id);
  }

  // Stores the state after the full page `node`, which ends at `tokens`. The caller attaches the ID to the page before or
  // after this call. Returns false only for an optional payload that does not fit next to the pinned IDs and
  // protected_off.
  bool StoreGrid(uint64_t cid, std::vector<uint8_t> payload, uint32_t node, size_t tokens,
                 std::span<const uint64_t> pinned = {}, bool optional = false,
                 const OffGridEntry* protected_off = nullptr) {
    EraseGrid(cid);
    const size_t budget = std::max<size_t>(cache_budget_bytes_, 4 * grid_entry_bytes_);
    const CheckpointPlace place{node, tokens};
    EvictFor(grid_entry_bytes_, budget, place, pinned, protected_off);
    if (optional && TotalBytes() + grid_entry_bytes_ > budget) return false;
    const auto ranked = Rank(place);
    grid_.emplace(cid, GridEntry{CheckpointPayload(std::move(payload)), node, NewRecord(ranked)});
    EndSave(ranked);
    return true;
  }

  // The last full page of each off-grid checkpoint, if it is in the tree. nullopt: a checkpoint does not know its page. Two
  // requests that computed the same prompt at the same time have private pages, and one copy enters the tree later.
  std::optional<std::vector<uint32_t>> OffGridNodes() const {
    std::vector<uint32_t> nodes;
    for (const OffGridEntry& entry : off_grid_) {
      if (entry.TokenCount() < kKvPageTokens) continue;
      if (!entry.last_full_key) return std::nullopt;
      const uint32_t node = pool_.FindNode(*entry.last_full_key);
      if (node != kInvalidTreeNode) nodes.push_back(node);
    }
    return nodes;
  }
  // Entries can change in place. Only the methods below add, remove or recharge one.
  OffGridList& OffGrid() noexcept { return off_grid_; }
  const OffGridList& OffGrid() const noexcept { return off_grid_; }
  void TouchOffGrid(OffGridIterator it, bool shared_start = false) noexcept {
    off_grid_.splice(off_grid_.begin(), off_grid_, it);
    it->record.use = {saves_, ++uses_};
    if (shared_start) MarkSharedOffGrid(*it);
  }
  // The place of an off-grid entry for the text `ids`, before the caller makes room for it. The key names its last full page.
  CheckpointPlace PlaceAfter(const std::optional<PageKey>& last_full_key, std::span<const int32_t> ids) const {
    return PlaceAfter(last_full_key, ids.size(), ids.last(ids.size() % kKvPageTokens));
  }
  // Makes room for such an entry. A store with a small budget still holds two of them.
  void EvictForOffGrid(size_t charge, const std::optional<PageKey>& last_full_key, std::span<const int32_t> ids) {
    EvictFor(charge, std::max(cache_budget_bytes_, 2 * charge), PlaceAfter(last_full_key, ids));
  }
  void InsertOffGrid(OffGridEntry entry, bool shared_start = false) {
    const auto ranked = Rank(PlaceAfter(entry.last_full_key, entry.TokenCount(), entry.Suffix()));
    entry.record = NewRecord(ranked);
    off_grid_.push_front(std::move(entry));
    off_grid_bytes_ += off_grid_.front().charge;
    if (shared_start) MarkSharedOffGrid(off_grid_.front());
    EndSave(ranked);
  }
  OffGridIterator EraseOffGrid(OffGridIterator it) {
    if (recycle_armed_ && recycled_buf_.empty()) TryRecycleOffGrid(*it);
    off_grid_bytes_ -= it->charge;
    const CheckpointRecord gone = it->record;
    it = off_grid_.erase(it);
    PassLinkOn(gone);
    return it;
  }
  void RechargeOffGrid(OffGridIterator it, size_t charge) noexcept {
    off_grid_bytes_ = off_grid_bytes_ - it->charge + charge;
    it->charge = charge;
  }

  // Makes room for `bytes`, which are a new checkpoint at `incoming` or more bytes of a stored one. Grid and off-grid
  // checkpoints give way by the same rule. Stops when only pinned IDs and protected_off are left.
  void EvictFor(size_t bytes, size_t budget, const CheckpointPlace& incoming, std::span<const uint64_t> pinned = {},
                const OffGridEntry* protected_off = nullptr) {
    while (TotalBytes() + bytes > budget) {
      auto ranked = Rank(incoming);
      ReserveSharedStarts(ranked, budget);
      const Ranked* ordinary = nullptr;
      const Ranked* reserved = nullptr;
      for (const Ranked& c : ranked) {
        const bool keeps = c.off_grid ? &**c.off_grid == protected_off
                                      : !c.grid_id || std::find(pinned.begin(), pinned.end(), c.grid_id) != pinned.end();
        if (keeps) continue;
        auto& victim = c.reserved ? reserved : ordinary;
        const bool cheaper = !victim || c.cost < victim->cost ||
                             (c.cost == victim->cost && c.use.order < victim->use.order);
        if (cheaper) victim = &c;
      }
      const Ranked* victim = ordinary ? ordinary : reserved;
      if (!victim) return;
      if (victim->off_grid) EraseOffGrid(*victim->off_grid);
      else EraseGrid(victim->grid_id);
    }
  }

  // A checkpoint with its links and its cost.
  struct Ranked {
    uint64_t grid_id = 0;                     // 0: off-grid or incoming
    std::optional<OffGridIterator> off_grid;  // Unset: grid or incoming.
    CheckpointRecord* record = nullptr;       // nullptr: incoming
    CheckpointPlace at;
    uint64_t id = 0;
    CheckpointUse use{};
    size_t bytes = 0;
    size_t before = kNone;    // the index of the nearest checkpoint before it in the same text
    size_t continued = 0;     // the checkpoints that link to it
    size_t to_end = 0;        // the tokens from it to the nearest end of its text
    size_t saved_tokens = 0;  // the tokens that only it saves
    double cost = 0.0;
    bool reserved = false;
    bool IsEnd() const noexcept { return continued != 1 || (record && record->shared_use); }
  };
  static constexpr size_t kNone = std::numeric_limits<size_t>::max();
  // This far before the end of its text, a checkpoint costs half. QsaUnifiedKvController has the same value.
  static constexpr size_t kHalfCostTokens = 2048;

  // Ranks each stored checkpoint, and last the incoming one if it has a place. The links come from the prefix tree each
  // time, because a page can go to disk and come back as another node. An off-grid entry whose page is on disk has the link
  // of the last save. This call changes nothing, also when an allocation fails.
  std::vector<Ranked> Rank(const CheckpointPlace& incoming = {}) {
    std::vector<Ranked> all = Collect(incoming);
    LinkToNearest(all);
    LinkWithoutPages(all);
    MeasureEnds(all);
    // The cost is the tokens that only this checkpoint saves, for each byte, divided by its age: the number of saves since
    // its last use. A client seldom goes back far before the end of its text, so a busy conversation gives up its own early
    // checkpoints, and an idle one keeps the last one that it has.
    for (Ranked& c : all) {
      c.saved_tokens = c.at.tokens - (c.before == kNone ? 0 : all[c.before].at.tokens);
      c.cost = double(c.saved_tokens) * kHalfCostTokens / double(kHalfCostTokens + c.to_end) /
               double(saves_ + 2 - c.use.save) / double(std::max<size_t>(1, c.bytes));
    }
    return all;
  }

  // Drops off-grid entries whose last full page left both the pool and the disk: no prompt can reach them. Does work
  // only after a cold eviction, after MarkPruneRecheck, or while an entry depends on a page on disk.
  void PruneOrphans(const KvPagePool& pool, nemochonk::KvPageSpillStore* spill_store) {
    PruneOrphanedOffGridCheckpoints(pool, spill_store, off_grid_, off_grid_bytes_, pruned_at_evictions_, prune_recheck_,
                                    [this](const OffGridEntry& gone) { PassLinkOn(gone.record); });
  }
  // Call it when pages leave the pool without a cold eviction (a release that does not keep them).
  void MarkPruneRecheck() noexcept { prune_recheck_ = true; }

 private:
  // The record of the incoming checkpoint, which Rank puts last.
  CheckpointRecord NewRecord(const std::vector<Ranked>& ranked) const noexcept {
    CheckpointRecord record{.id = saves_ + 1, .use = {saves_ + 1, uses_ + 1}};
    if (!ranked.empty() && !ranked.back().record && ranked.back().before != kNone) {
      record.before = ranked[ranked.back().before].id;
    }
    return record;
  }
  // Counts the save and keeps the links that it made.
  void EndSave(const std::vector<Ranked>& ranked) noexcept {
    for (const Ranked& c : ranked)
      if (c.record && c.at.tokens) c.record->before = c.before == kNone ? 0 : ranked[c.before].id;
    ++saves_, ++uses_;
  }
  void PassLinkOn(const CheckpointRecord& gone) noexcept {
    const auto relink = [&](CheckpointRecord& record) {
      if (record.before == gone.id) record.before = gone.before;
    };
    for (auto& [cid, entry] : grid_) relink(entry.record);
    for (auto& entry : off_grid_) relink(entry.record);
  }
  void TryRecycleOffGrid(OffGridEntry& entry) noexcept {
    if constexpr (requires(OffGridEntry& e) { e.gdp_bytes; }) {
      if (entry.gdp_bytes.size() == grid_entry_bytes_) recycled_buf_ = std::move(entry.gdp_bytes);
    } else if constexpr (requires(OffGridEntry& e) { e.kda_bytes; }) {
      if (entry.kda_bytes.size() == grid_entry_bytes_) recycled_buf_ = std::move(entry.kda_bytes);
    }
  }

  CheckpointPlace PlaceAfter(const std::optional<PageKey>& last_full_key, size_t tokens,
                             std::span<const int32_t> suffix) const {
    return {last_full_key ? pool_.FindNode(*last_full_key) : kInvalidTreeNode, tokens, suffix};
  }
  // No place: the page left or names a newer checkpoint, or the incoming one replaces this one. Such a payload saves
  // nothing and leaves first.
  CheckpointPlace GridPlace(uint64_t cid, uint32_t node, const CheckpointPlace& incoming) const {
    const auto meta = pool_.GetNodeGdpCheckpoint(node);
    const bool replaced = incoming.node == node && incoming.suffix.empty();
    if (!meta || meta->checkpoint_id != cid || replaced) return {};
    return {node, meta->token_pos};
  }
  std::vector<Ranked> Collect(const CheckpointPlace& incoming) {
    std::vector<Ranked> all;
    all.reserve(grid_.size() + off_grid_.size() + 1);
    for (auto& [cid, entry] : grid_) {
      all.push_back({.grid_id = cid, .off_grid = {}, .record = &entry.record,
                     .at = GridPlace(cid, entry.node, incoming), .bytes = grid_entry_bytes_});
    }
    for (auto it = off_grid_.begin(); it != off_grid_.end(); ++it) {
      all.push_back({.off_grid = it, .record = &it->record,
                     .at = PlaceAfter(it->last_full_key, it->TokenCount(), it->Suffix()), .bytes = it->charge});
    }
    for (Ranked& c : all) c.id = c.record->id, c.use = c.record->use;
    if (incoming.tokens) all.push_back({.off_grid = {}, .at = incoming, .id = saves_ + 1, .use = {saves_ + 1, uses_ + 1}});
    return all;
  }

  // Links each checkpoint to the nearest one before it on its path in the tree. A path stays in one text and one tenant. In
  // the last page this compares tokens only: two texts with other images there get a link. That changes the order in which
  // they leave, and no match uses these links.
  void LinkToNearest(std::vector<Ranked>& all) const {
    std::unordered_map<uint32_t, std::vector<size_t>> at_node;
    for (size_t i = 0; i < all.size(); ++i)
      if (all[i].at.node != kInvalidTreeNode) at_node[all[i].at.node].push_back(i);
    // The last checkpoint after `node` whose suffix starts `text` and is shorter than `limit`.
    const auto last_in = [&](uint32_t node, std::span<const int32_t> text, size_t limit) {
      size_t last = kNone;
      const auto found = at_node.find(node);
      if (found == at_node.end()) return last;
      for (const size_t i : found->second) {
        const auto suffix = all[i].at.suffix;
        if (suffix.size() >= limit || (last != kNone && suffix.size() <= all[last].at.suffix.size())) continue;
        if (std::equal(suffix.begin(), suffix.end(), text.begin())) last = i;
      }
      return last;
    };
    // What the walks up from a page found. They meet only at a page with a checkpoint or with two children, so that one call
    // reads a long shared start once.
    std::unordered_map<uint32_t, size_t> from_page;
    std::vector<uint32_t> shared;
    for (Ranked& c : all) {
      if (c.at.node == kInvalidTreeNode) continue;
      c.before = last_in(c.at.node, c.at.suffix, c.at.suffix.size());
      shared.clear();
      for (uint32_t page = c.at.node, up; c.before == kNone; page = up) {
        if (page == c.at.node || pool_.NodeChildren(page).size() > 1) {
          if (const auto known = from_page.find(page); known != from_page.end()) {
            c.before = known->second;
            break;
          }
          shared.push_back(page);
        }
        up = pool_.NodeParent(page);
        if (up == kInvalidTreeNode) break;
        c.before = last_in(up, pool_.NodeTokens(page), kKvPageTokens);
      }
      for (const uint32_t page : shared) from_page.emplace(page, c.before);
    }
  }
  // An entry whose page is not in the tree keeps the link of the last save. A payload without a place counts as gone.
  static void LinkWithoutPages(std::vector<Ranked>& all) {
    const auto needs_link = [](const Ranked& c) {
      return c.at.node == kInvalidTreeNode && c.at.tokens && c.record && c.record->before;
    };
    if (std::ranges::none_of(all, needs_link)) return;
    std::unordered_map<uint64_t, size_t> index;
    for (size_t i = 0; i < all.size(); ++i) index.emplace(all[i].id, i);
    for (Ranked& c : all) {
      if (!needs_link(c)) continue;
      auto before = index.find(c.record->before);
      while (before != index.end() && !all[before->second].at.tokens) before = index.find(all[before->second].record->before);
      if (before != index.end()) c.before = before->second;
    }
  }

  // Only live checkpoints compete for a quarter of the effective budget. A large tail must not
  // displace smaller starts that fit. Pins take precedence even when only reserved entries can leave.
  static void ReserveSharedStarts(std::vector<Ranked>& ranked, size_t budget) {
    std::vector<Ranked*> shared;
    for (Ranked& c : ranked)
      if (c.at.tokens && c.record && c.record->shared_use) shared.push_back(&c);
    std::ranges::sort(shared, std::greater<>(), [](const Ranked* c) { return c->record->shared_use; });
    size_t room = budget / 4;
    for (Ranked* c : shared) {
      if (c->bytes > room) continue;
      c->reserved = true;
      room -= c->bytes;
    }
  }

  // A client can return to a shared start even when only one conversation continues it.
  static void MeasureEnds(std::vector<Ranked>& all) {
    for (const Ranked& c : all)
      if (c.before != kNone) ++all[c.before].continued;
    for (const Ranked& end : all) {
      if (!end.IsEnd()) continue;
      for (size_t at = end.before; at != kNone && !all[at].IsEnd(); at = all[at].before)
        all[at].to_end = end.at.tokens - all[at].at.tokens;
    }
  }

  const KvPagePool& pool_;
  size_t grid_entry_bytes_;
  size_t cache_budget_bytes_;
  uint64_t last_grid_id_ = 0;
  uint64_t saves_ = 0;
  uint64_t uses_ = 0;
  uint64_t shared_uses_ = 0;
  GridMap grid_;
  std::unordered_set<uint64_t> upgraded_;
  std::unordered_map<uint64_t, uint64_t> in_flight_upgrades_;
  OffGridList off_grid_;
  size_t off_grid_bytes_ = 0;
  uint64_t pruned_at_evictions_ = 0;
  bool prune_recheck_ = false;
  bool recycle_armed_ = false;
  std::vector<uint8_t> recycled_buf_;
};

}  // namespace crucible
