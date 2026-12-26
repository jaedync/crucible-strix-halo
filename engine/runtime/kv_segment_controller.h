// Segment growth and shrink, SSD spill, host pressure, clocks, telemetry and host checkpoints of one paged KV pool.
// PagedKvCoordinator (GLM-5.3, DeepSeek-V4.1) and NemoSession build on it. Pure host code: the storage type does all
// device work. One controller thread calls every method.
#pragma once

#include "kv_page_pool.h"
#include "kv_pool_release.h"
#include "kv_spill_policy.h"
#include "sha256.h"
#include "tenant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <ctime>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <list>
#include <locale>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace crucible {

struct KvSessionTelemetryItem {
  uint64_t request_id = 0;
  uint64_t pool_seq_id = 0;  // 0: no pool sequence
  const char* state = "prefill";
  uint64_t prompt_tokens = 0;
  uint64_t generated_tokens = 0;
  uint32_t spilled_pages = 0;
  double age_s = 0.0;
};

struct KvTelemetryFormatOptions {
  std::string_view model_name{};     // empty: no "model" field
  uint64_t reported_page_bytes = 0;  // 0: the page payload
  bool psi_null_when_absent = true;  // false: 0.00
};

struct KvSegmentControllerConfig {
  uint32_t pages_per_segment = 1024;
  uint32_t min_segments = 1;
  uint32_t initial_segments = 1;
  uint32_t max_segments = 1;
  uint32_t total_pages = 0;  // > 0: one fixed pool of this size, without segments
  uint32_t max_active_sequences = 1;
  uint64_t page_payload_bytes = 0;
  uint64_t segment_alloc_bytes = 0;  // 0: the page payloads without padding
  uint64_t reserve_bytes = uint64_t(8192) << 20;
  double idle_shrink_seconds = 45.0;  // 0: never. Negative: the default.
  double cold_max_idle_seconds = 0.0;
  std::string state_dir;  // empty: no SSD spill
  int state_disk_gib = 64;
  int state_disk_write_gib_per_day = 300;
  int state_disk_max_temp_c = 0;
  int state_disk_write_delay_ms = 0;
  std::string spill_identity;
  bool (*checkpoint_mtp_valid)(const std::vector<uint8_t>& payload) = nullptr;  // see SpillStoreConfig
  bool (*checkpoint_decoder_valid)(std::span<const uint8_t> trailer) = nullptr;
};

// Copies the memory and disk settings, which have the same names in the options of each family.
template <class Options>
void CopyKvResourceOptions(const Options& from, KvSegmentControllerConfig& to) {
  to.reserve_bytes = from.reserve_bytes;
  to.idle_shrink_seconds = from.idle_shrink_seconds;
  to.cold_max_idle_seconds = from.cold_max_idle_seconds;
  to.state_dir = from.state_dir;
  to.state_disk_gib = from.state_disk_gib;
  to.state_disk_write_gib_per_day = from.state_disk_write_gib_per_day;
  to.state_disk_max_temp_c = from.state_disk_max_temp_c;
  to.state_disk_write_delay_ms = from.state_disk_write_delay_ms;
}

// The tenant of one cache-bypass request. No other request has it, so no other request can match its pages.
inline StateTenant EphemeralBypassTenant(std::string_view family_tag, uint64_t nonce) {
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(family_tag.data()), family_tag.size());
  sha.Update(reinterpret_cast<const uint8_t*>(&nonce), sizeof(nonce));
  return sha.Digest();
}

inline std::span<const int32_t> SequencePages(const KvPagePool& pool, uint64_t seq_id) {
  const auto view = pool.GetPageTableView(seq_id);
  return {view.page_ids, size_t(std::max(0, view.num_pages))};
}

// The recurrent states that the host keeps for one pool, under one byte budget. A grid payload belongs to a full page:
// the pool holds its ID. An off-grid entry also holds the rows after its last full page. OffGridEntry needs
// std::optional<PageKey> last_full_key and size_t charge.
template <class OffGridEntry>
class HostCheckpointStore {
 public:
  using GridMap = std::unordered_map<uint64_t, std::vector<uint8_t>>;
  using OffGridList = std::list<OffGridEntry>;  // most recently used first
  using OffGridIterator = typename OffGridList::iterator;

  HostCheckpointStore(size_t grid_entry_bytes, size_t cache_budget_bytes)
      : grid_entry_bytes_(grid_entry_bytes), cache_budget_bytes_(cache_budget_bytes) {}

  size_t GridEntryBytes() const noexcept { return grid_entry_bytes_; }
  size_t CacheBudgetBytes() const noexcept { return cache_budget_bytes_; }
  size_t GridCount() const noexcept { return grid_.size(); }
  size_t GridLruSize() const noexcept { return grid_lru_.size(); }
  size_t OffGridCount() const noexcept { return off_grid_.size(); }
  size_t OffGridBytes() const noexcept { return off_grid_bytes_; }
  size_t TotalBytes() const noexcept { return grid_.size() * grid_entry_bytes_ + off_grid_bytes_; }
  const GridMap& Grid() const noexcept { return grid_; }
  // The payloads that must replace an older file with the same page key. The spill writer removes the IDs it queued.
  std::unordered_set<uint64_t>& Upgraded() noexcept { return upgraded_; }

  uint64_t NextGridId() noexcept { return ++last_grid_id_; }
  const std::vector<uint8_t>* FindGrid(uint64_t cid) const noexcept {
    const auto it = grid_.find(cid);
    return it == grid_.end() ? nullptr : &it->second;
  }
  // A resume is a use. Without this the LRU is insertion order, and a burst of new checkpoints evicts a shared prefix
  // that every request resumes from.
  void TouchGrid(uint64_t cid) { TouchCheckpointLru(grid_lru_, grid_lru_pos_, cid); }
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
    if (const auto it = grid_.find(cid); it != grid_.end()) {
      if (recycle_armed_ && recycled_buf_.empty() && it->second.size() == grid_entry_bytes_) {
        recycled_buf_ = std::move(it->second);
      }
      grid_.erase(it);
    }
    if (const auto it = grid_lru_pos_.find(cid); it != grid_lru_pos_.end()) {
      grid_lru_.erase(it->second);
      grid_lru_pos_.erase(it);
    }
  }
  void ReclaimEvicted(KvPagePool& pool) {
    for (const auto& meta : pool.DrainEvictedGdpCheckpoints()) EraseGrid(meta.checkpoint_id);
  }

  // Returns false only for an optional payload that does not fit next to the pinned IDs and protected_off.
  bool StoreGrid(uint64_t cid, std::vector<uint8_t> payload, std::span<const uint64_t> pinned = {},
                 bool optional = false, const OffGridEntry* protected_off = nullptr) {
    EraseGrid(cid);
    const size_t budget = std::max<size_t>(cache_budget_bytes_, 4 * grid_entry_bytes_);
    EvictFor(grid_entry_bytes_, budget, /*prefer_evict_off_grid=*/true, pinned, protected_off);
    if (optional && TotalBytes() + grid_entry_bytes_ > budget) return false;
    const auto pos = grid_lru_.insert(grid_lru_.end(), cid);
    try {
      grid_lru_pos_[cid] = pos;
      grid_.emplace(cid, std::move(payload));
    } catch (...) {
      grid_lru_pos_.erase(cid);
      grid_lru_.erase(pos);
      throw;
    }
    return true;
  }

  // Entries can change in place. Only the methods below add, remove or recharge one.
  OffGridList& OffGrid() noexcept { return off_grid_; }
  const OffGridList& OffGrid() const noexcept { return off_grid_; }
  void TouchOffGrid(OffGridIterator it) { off_grid_.splice(off_grid_.begin(), off_grid_, it); }
  void InsertOffGrid(OffGridEntry entry) {
    off_grid_.push_front(std::move(entry));
    off_grid_bytes_ += off_grid_.front().charge;
  }
  OffGridIterator EraseOffGrid(OffGridIterator it) {
    if (recycle_armed_ && recycled_buf_.empty()) TryRecycleOffGrid(*it);
    off_grid_bytes_ -= it->charge;
    return off_grid_.erase(it);
  }
  void RechargeOffGrid(OffGridIterator it, size_t charge) noexcept {
    off_grid_bytes_ = off_grid_bytes_ - it->charge + charge;
    it->charge = charge;
  }

  // Makes room for incoming bytes. The kind that holds more than half of the budget gives way first: an off-grid entry
  // for a grid payload (prefer_evict_off_grid) and a grid payload for an off-grid entry.
  void EvictFor(size_t incoming, size_t budget, bool prefer_evict_off_grid, std::span<const uint64_t> pinned = {},
                const OffGridEntry* protected_off = nullptr) {
    while (TotalBytes() + incoming > budget) {
      if (prefer_evict_off_grid) {
        if (off_grid_bytes_ > budget / 2 && EvictOldestOffGrid(protected_off)) continue;
        if (EvictOldestGrid(pinned) || EvictOldestOffGrid(protected_off)) continue;
      } else {
        if (grid_.size() * grid_entry_bytes_ > budget / 2 && EvictOldestGrid(pinned)) continue;
        if (EvictOldestOffGrid(protected_off) || EvictOldestGrid(pinned)) continue;
      }
      return;
    }
  }

  // Drops off-grid entries whose last full page left both the pool and the disk: no prompt can reach them. Does work
  // only after a cold eviction, after MarkPruneRecheck, or while an entry depends on a page on disk.
  void PruneOrphans(const KvPagePool& pool, nemochonk::KvPageSpillStore* spill_store) {
    PruneOrphanedOffGridCheckpoints(pool, spill_store, off_grid_, off_grid_bytes_, pruned_at_evictions_,
                                    prune_recheck_);
  }
  // Call it when pages leave the pool without a cold eviction (a release that does not keep them).
  void MarkPruneRecheck() noexcept { prune_recheck_ = true; }

 private:
  void TryRecycleOffGrid(OffGridEntry& entry) noexcept {
    if constexpr (requires(OffGridEntry& e) { e.gdp_bytes; }) {
      if (entry.gdp_bytes.size() == grid_entry_bytes_) recycled_buf_ = std::move(entry.gdp_bytes);
    } else if constexpr (requires(OffGridEntry& e) { e.kda_bytes; }) {
      if (entry.kda_bytes.size() == grid_entry_bytes_) recycled_buf_ = std::move(entry.kda_bytes);
    }
  }
  bool EvictOldestGrid(std::span<const uint64_t> pinned) {
    const auto victim = std::find_if(grid_lru_.begin(), grid_lru_.end(), [&](uint64_t id) {
      return std::find(pinned.begin(), pinned.end(), id) == pinned.end();
    });
    if (victim == grid_lru_.end()) return false;
    EraseGrid(uint64_t(*victim));
    return true;
  }
  bool EvictOldestOffGrid(const OffGridEntry* protected_off) {
    for (auto it = off_grid_.end(); it != off_grid_.begin();) {
      if (&*--it == protected_off) continue;
      EraseOffGrid(it);
      return true;
    }
    return false;
  }

  size_t grid_entry_bytes_;
  size_t cache_budget_bytes_;
  uint64_t last_grid_id_ = 0;
  GridMap grid_;
  std::list<uint64_t> grid_lru_;  // least recently used first
  std::unordered_map<uint64_t, std::list<uint64_t>::iterator> grid_lru_pos_;
  std::unordered_set<uint64_t> upgraded_;
  OffGridList off_grid_;
  size_t off_grid_bytes_ = 0;
  uint64_t pruned_at_evictions_ = 0;
  bool prune_recheck_ = false;
  bool recycle_armed_ = false;
  std::vector<uint8_t> recycled_buf_;
};

// The device work of one pool. RebindSequences uploads the new page tables of sequences whose pages moved.
template <class S>
concept KvSegmentStorage = requires(S& s, uint32_t segment, int32_t page, int rows, uint8_t* dst, const uint8_t* src,
                                    const KvPagePool& pool, std::span<const uint64_t> sequences) {
  { s.TryAllocateSegment(segment) } -> std::same_as<bool>;
  { s.FreeSegment(segment) } -> std::same_as<void>;
  { s.Synchronize() } -> std::same_as<void>;
  { s.CopyRelocatedPage(page, page, rows) } -> std::same_as<void>;
  { s.RebindSequences(pool, sequences) } -> std::same_as<void>;
  { s.ExtractKvPage(page, dst) } -> std::same_as<void>;
  { s.RestoreKvPage(page, src) } -> std::same_as<void>;
};

template <KvSegmentStorage Storage, class AdmissionQueue, class OffGridEntry>
class KvSegmentController {
  using SteadyClock = std::chrono::steady_clock;
  static constexpr double kNever = -1e9;
  static constexpr double kExpandBackoffSeconds = 5.0;
  static constexpr double kResizeStateSeconds = 5.0;  // how long the telemetry shows "expanding" or "shrinking"
  static constexpr double kTightPsi = 10.0;

 public:
  using CheckpointStore = HostCheckpointStore<OffGridEntry>;
  using HostPressureSample = nemochonk::HostPressureSample;

  KvSegmentController(Storage storage, KvSegmentControllerConfig config, size_t grid_checkpoint_bytes,
                      size_t cache_budget_bytes)
      : config_(std::move(config)),
        storage_(std::move(storage)),
        idle_shrink_seconds_(config_.idle_shrink_seconds >= 0.0 ? config_.idle_shrink_seconds : 45.0),
        pool_(PoolConfig(config_)),
        admission_(pool_),
        checkpoints_(grid_checkpoint_bytes, cache_budget_bytes) {
    NotePoolBytes();
    // GPU counters refresh on a background thread, never on the decode thread (#168).
    pressure_.StartGpuSampler();
    if (!config_.state_dir.empty()) OpenSpillStore();
    RefreshCachedClock();
  }
  KvSegmentController(const KvSegmentController&) = delete;
  KvSegmentController& operator=(const KvSegmentController&) = delete;

  const KvPagePool& Pool() const noexcept { return pool_; }
  KvPagePool& Pool() noexcept { return pool_; }
  AdmissionQueue& Admission() noexcept { return admission_; }
  CheckpointStore& Checkpoints() noexcept { return checkpoints_; }
  const CheckpointStore& Checkpoints() const noexcept { return checkpoints_; }
  nemochonk::KvPageSpillStore* SpillStore() noexcept { return spill_store_.get(); }
  bool PressureCeiling() const noexcept { return pressure_ceiling_; }
  void MarkPressureCeiling() noexcept { pressure_ceiling_ = true; }
  std::span<const int32_t> PageSpan(uint64_t seq_id) const { return SequencePages(pool_, seq_id); }
  bool IsSequenceActive(uint64_t seq_id) const noexcept {
    return seq_id != 0 && pool_.GetPageTableView(seq_id).num_pages > 0;
  }
  uint32_t PagesNeededToAppend(uint64_t seq_id, size_t extra_tokens) const noexcept {
    return pool_.PagesNeededToAppend(seq_id, extra_tokens).value_or(0);
  }
  uint64_t SegmentBytes() const noexcept {
    return config_.segment_alloc_bytes ? config_.segment_alloc_bytes
                                       : uint64_t(pool_.PagesPerSegment()) * config_.page_payload_bytes;
  }
  size_t CachedBytes() const noexcept {
    return size_t(pool_.Counts().cold_cached_pages) * config_.page_payload_bytes + checkpoints_.TotalBytes();
  }

  // ---- Clocks ----

  // Reads the wall day. Maintenance, admission and spill paths only.
  PoolClock NowClock() {
    RefreshCachedClock();
    return CheapClock();
  }
  // For the decode path: one steady_clock read and one atomic load of the background sensor reading (#168). The day is
  // the one of the last full clock.
  PoolClock CheapClock() const noexcept {
    return {ElapsedSeconds(), cached_day_id_, spill_store_ ? thermal_.CachedCelsius() : 40.0};
  }
  void RefreshCachedClock() {
    if (!spill_store_) return;
    const std::time_t wall = std::time(nullptr);
    struct tm lt{};
    ::localtime_r(&wall, &lt);
    cached_day_id_ =
        uint64_t(lt.tm_year + 1900) * 10000ULL + uint64_t(lt.tm_mon + 1) * 100ULL + uint64_t(lt.tm_mday);
    ++full_clock_reads_;
  }

  // ---- Growth ----

  // Grows a segment when free pages run low for need_pages. cold_matched_pages counts the cold pages that the request
  // itself uses, so they are no room for it. Returns true when the pool grew.
  bool ExpandIfLow(uint32_t need_pages, uint32_t cold_matched_pages = 0) {
    return NeedsLowWaterExpand(need_pages, cold_matched_pages) && EnsurePagesOrExpand(need_pages, cold_matched_pages);
  }
  bool NeedsLowWaterExpand(uint32_t need_pages, uint32_t cold_matched_pages) const noexcept {
    if (!pool_.CanExpandSegment()) return false;
    const bool backoff = InExpandBackoff();
    return RoomWithoutExpand(cold_matched_pages, backoff) < uint64_t(need_pages) + (backoff ? 0u : ExpandLowWater());
  }
  bool EnsurePagesOrExpand(uint32_t need_pages, uint32_t cold_matched_pages) {
    // A drained retiring segment would block the expansion.
    TryFinalizeRetiringSegment();
    bool expanded = false;
    while (pool_.CanExpandSegment()) {
      if (RoomWithoutExpand(cold_matched_pages, InExpandBackoff()) >= uint64_t(need_pages) + ExpandLowWater()) break;
      // Each segment takes host memory, so probe again for each one. MemAvailable can miss GPU allocations (LXC
      // containers), so the GPU counters must agree too.
      const uint64_t segment_bytes = SegmentBytes();
      const HostPressureSample ps = pressure_.ReadFresh();
      const uint32_t next_id = pool_.NextExpandSegmentId();
      // Allocate device memory before the pool changes, so a failure leaves the pool intact.
      if (HostLacksRoomForSegment(ps) ||
          !nemochonk::GpuMemHasRoomForSegment(ps, uint64_t(pool_.AllocatedSegments()) * segment_bytes, segment_bytes,
                                              config_.reserve_bytes) ||
          !storage_.TryAllocateSegment(next_id)) {
        pressure_ceiling_ = true;
        expand_backoff_until_s_ = ElapsedSeconds() + kExpandBackoffSeconds;
        break;
      }
      const auto id = pool_.ExpandSegment();
      if (!id.has_value() || *id != next_id) {
        storage_.Synchronize();
        storage_.FreeSegment(next_id);
        break;
      }
      last_expand_s_ = NoteResize();
      expanded = true;
    }
    return expanded;
  }

  // Appends tokens to a sequence. Grows a segment first when pages run low. If the pool is full, waits for the spill
  // writes in flight and tries once more.
  GrowResult AppendTokens(uint64_t seq_id, std::span<const int> tokens, bool canonicalize_completed) {
    const uint32_t need = PagesNeededToAppend(seq_id, tokens.size());
    if (need > 0) ExpandIfLow(need);
    GrowResult grown = AppendTokensOnce(seq_id, tokens, canonicalize_completed);
    if (grown.status != GrowStatus::Ok && FlushPendingPageSpills()) {
      if (need > 0) EnsurePagesOrExpand(need, 0);
      grown = AppendTokensOnce(seq_id, tokens, canonicalize_completed);
    }
    return grown;
  }
  GrowResult AppendTokensOnce(uint64_t seq_id, std::span<const int> tokens, bool canonicalize_completed) {
    GrowResult grown = pool_.AppendTokens(seq_id, tokens, CheapClock(), canonicalize_completed);
    checkpoints_.ReclaimEvicted(pool_);
    return grown;
  }

  // ---- Contraction ----

  // Restarts the idle timer while the occupied pages need the tail segment. No I/O.
  void TouchHighUsageIfNeeded() noexcept {
    if (!pool_.WithinIdleShrinkCap()) last_high_usage_s_ = ElapsedSeconds();
  }
  bool TryFinalizeRetiringSegment() {
    if (!pool_.CanFinalizeRetiringSegment()) return false;
    const auto id = pool_.RetiringSegmentId();
    if (!id.has_value()) return false;
    storage_.Synchronize();  // The device can still read the segment.
    // The pool drops the segment last: after a failed free both sides still have it, and the next call tries again.
    storage_.FreeSegment(*id);
    if (!pool_.FinalizeShrinkTailSegment(*id)) throw std::logic_error("retired KV segment still has pages");
    last_shrink_s_ = NoteResize();
    return true;
  }
  // Returns true when this call freed one segment.
  bool ShrinkTailSegmentNow(bool allow_spill_cold, ShrinkReason reason = ShrinkReason::Manual) {
    // The drain can free a segment that waited for disk writes. That is the one segment of this call.
    const uint32_t before = pool_.AllocatedSegments();
    DrainSpillCompletions();
    if (pool_.AllocatedSegments() < before) return true;
    if (pool_.HasRetiringSegment()) return TryFinalizeRetiringSegment();
    if (!pool_.CanShrinkTailSegment()) return false;
    const PoolClock clk = NowClock();
    // Without a disk no write completes, so a cold page must never enter Spilling.
    const auto shrink = pool_.BeginShrinkTailSegment(clk, allow_spill_cold && spill_store_ != nullptr, reason);
    if (!shrink.started) return false;
    // The pool has already moved the active pages. Copy and bind them before a disk write can fail. The two sets of pages
    // are disjoint: a spill reads the retiring segment, and a move writes outside it.
    try {
      for (const auto& move : shrink.relocations) {
        storage_.CopyRelocatedPage(move.dst_page_id, move.src_page_id, int(move.rows));
      }
      if (!shrink.relocations.empty()) storage_.RebindSequences(pool_, shrink.remapped_seq_ids);
    } catch (...) {
      ReturnEnqueuedSpills(pool_);
      checkpoints_.ReclaimEvicted(pool_);
      throw;
    }
    WriteEvictedPages(clk);
    return shrink.ready_to_finalize && TryFinalizeRetiringSegment();
  }
  // #297: releases tail segments on demand, down to target_segments or the segments that active pages need.
  std::string ReleaseSegmentsJson(uint32_t target_segments) {
    std::string json = ReleaseKvSegments(pool_, target_segments, SegmentBytes(),
                                         [this] { return ShrinkTailSegmentNow(/*allow_spill_cold=*/false); });
    PruneOrphans();
    return json;
  }
  // Probes /proc and can copy pages, so call it from maintenance and release, not from each decode step.
  void MaybeContractSegments() {
    if (pool_.MaxSegments() <= pool_.MinSegments()) return;
    if (pool_.HasRetiringSegment()) {
      DrainSpillCompletions();
      TryFinalizeRetiringSegment();
      return;
    }
    pool_.ExpireColdPages(ElapsedSeconds());
    TouchHighUsageIfNeeded();
    if (!pool_.CanShrinkTailSegment()) return;
    const HostPressureSample ps = pressure_.ReadFresh();
    const auto psi_tight = [](const HostPressureSample& s) {
      return s.psi_some_avg10.has_value() && *s.psi_some_avg10 >= kTightPsi;
    };
    if ((ps.valid && ps.host_available_bytes < config_.reserve_bytes) || psi_tight(ps)) {
      while (pool_.CanShrinkTailSegment() && ShrinkTailSegmentNow(/*allow_spill_cold=*/false, ShrinkReason::Pressure)) {
        const HostPressureSample after = pressure_.ReadFresh();
        if (after.valid && after.host_available_bytes >= config_.reserve_bytes && !psi_tight(after)) break;
      }
      return;
    }
    if (idle_shrink_seconds_ > 0.0 && ElapsedSeconds() - last_high_usage_s_ >= idle_shrink_seconds_) {
      // Each shrink restarts the idle timer.
      while (pool_.CanIdleShrinkTailSegment() &&
             ShrinkTailSegmentNow(/*allow_spill_cold=*/false, ShrinkReason::Idle) && pool_.IdleShrinkReleasesAll()) {
      }
    }
  }

  // ---- SSD spill ----

  // Applies finished disk writes and frees a retiring segment that waited for them.
  void DrainSpillCompletions() {
    if (spill_store_) {
      auto done = spill_store_->DrainCompleted();
      if (!done.empty()) CompleteSpills(pool_, admission_, std::move(done), CheapClock());
    }
    TryFinalizeRetiringSegment();
  }
  // Waits for the page writes in flight. Returns false when there are none.
  bool FlushPendingPageSpills() {
    if (!spill_store_ || pool_.Counts().spilling_pages == 0) return false;
    spill_store_->Flush();
    DrainSpillCompletions();
    return true;
  }
  size_t EnqueueProvenWriteThroughs(size_t max_pages = 64) {
    if (!spill_store_) return 0;
    DrainSpillCompletions();
    return SpillWriter(NowClock()).Proven(max_pages);
  }

  struct ColdEviction {
    size_t evicted = 0;   // pages that left the cold cache
    size_t enqueued = 0;  // of these, pages on their way to disk
  };
  // Evicts cold pages, to disk when the spill budget accepts them. stop_when_refused: stop after the first page that
  // the budget refused, so a closed gate does not drain the cache.
  ColdEviction EvictColdPages(size_t max_pages, bool stop_when_refused) {
    DrainSpillCompletions();
    ColdEviction out;
    const PoolClock clk = NowClock();
    while (out.evicted < max_pages && pool_.ColdLeafCount() > 0) {
      const auto ev = pool_.EvictOneColdLeaf(clk, /*allow_spill=*/spill_store_ != nullptr);
      if (!ev.evicted) break;
      ++out.evicted;
      const size_t enqueued = WriteEvictedPages(clk);
      out.enqueued += enqueued;
      if (stop_when_refused && enqueued == 0 && ev.spill_decision != SpillDecision::Enqueue) break;
    }
    return out;
  }
  // After a release: writes pages that a second request used, and frees a few cold pages when the pool is nearly full.
  void SpillAfterRelease(bool stop_when_refused) {
    if (!spill_store_) return;
    EnqueueProvenWriteThroughs();
    const uint32_t low_water = std::clamp<uint32_t>(pool_.TotalPages() / 8u, 1u, 64u);
    if (pool_.Counts().free_pages < low_water && pool_.ColdLeafCount() > 0) EvictColdPages(32, stop_when_refused);
  }
  void FlushSpills() {
    if (!spill_store_) return;
    FlushColdSpills(pool_, *spill_store_, /*include_probation=*/false,
                    [this](size_t n) { return EnqueueProvenWriteThroughs(n); }, [this] { DrainSpillCompletions(); });
  }

  // Reads the pages of keys from disk and chains them after the resident pages of plan, until one is missing.
  void RestoreSpilledPages(const PrefixPlan& plan, std::span<const PageKey> keys, const StateTenant& tenant,
                           std::span<const int> tokens, std::span<const TenantSpan> chain = {}) {
    if (keys.empty()) return;
    uint32_t parent = plan.matched_nodes.empty() ? kInvalidTreeNode : plan.matched_nodes.back();
    std::vector<uint8_t> payload(config_.page_payload_bytes);
    const PoolClock clk = CheapClock();
    for (size_t i = 0; i < keys.size(); ++i) {
      const size_t block = plan.matched_nodes.size() + i;
      // The restore evicts cold pages of other conversations at once, so grow a segment first while memory permits. The
      // cold pages of this prefix are no room for its next page.
      ExpandIfLow(1, uint32_t(plan.cold_matched_pages + i));
      if (!spill_store_->TryReloadPage(keys[i], payload.data(), payload.size())) return;
      const auto restore = [&](int32_t pid) {
        checkpoints_.ReclaimEvicted(pool_);  // The allocation already evicted a leaf, even if the copy fails.
        storage_.RestoreKvPage(pid, payload.data());
      };
      const StateTenant* parent_tenant = block ? &BlockTenant(tenant, chain, block - 1) : nullptr;
      if (!pool_.RestoreColdPageAfter(parent, keys[i], tokens.subspan(block * kKvPageTokens, kKvPageTokens), clk,
                                      restore, nullptr, nullptr, parent_tenant)) {
        return;
      }
    }
  }

  // ---- Maintenance and telemetry ----

  // Between batch commands, never from a decode step.
  void TickMaintenance() {
    NotePoolBytes();
    RefreshCachedClock();
    DrainSpillCompletions();
    EnqueueProvenWriteThroughs();
    MaybeContractSegments();
    PruneOrphans();
  }
  void PruneOrphans() { checkpoints_.PruneOrphans(pool_, spill_store_.get()); }
  // Records the pool size for the GPU headroom check. No I/O.
  void NotePoolBytes() noexcept { pressure_.NotePoolBytes(uint64_t(pool_.AllocatedSegments()) * SegmentBytes()); }

  // The schema_version 1 kv-pool telemetry. It holds no prompt text, path or tenant hash.
  std::string StatusJson(const KvTelemetryFormatOptions& format, std::span<const KvSessionTelemetryItem> sessions,
                         size_t active_streams) {
    DrainSpillCompletions();
    const double epoch_s = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::boolalpha << R"({"object":"crucible.kv_pool","schema_version":1,"supported":true,)";
    if (!format.model_name.empty()) out << R"("model":")" << format.model_name << R"(",)";
    out << R"("timestamp_s":)" << std::setprecision(3) << epoch_s;
    AppendPagesJson(out, format);
    AppendSegmentsJson(out, format);
    AppendSessionsJson(out, sessions, active_streams);
    AppendSpillJson(out);
    AppendStatsJson(out);
    out << '}';
    return std::move(out).str();
  }

  // ---- Test hooks ----

  void SetNvmeTempOverrideForTest(std::optional<double> temp_c) {
    thermal_.SetOverride(temp_c);
    RefreshCachedClock();
  }
  nemochonk::NvmeThermalReader& ThermalReaderForTest() noexcept { return thermal_; }
  // Reads of the full clock, which takes the wall day and the sensor value together. The decode path adds none.
  uint64_t ThermalReadsForTest() const noexcept { return full_clock_reads_; }
  void SetHostPressureOverrideForTest(std::optional<HostPressureSample> sample) {
    pressure_.SetOverrideForTest(sample);
  }
  void SetHostPressureProbeForTest(std::function<HostPressureSample()> hook) {
    pressure_.SetProbeHookForTest(std::move(hook));
  }
  void SetIdleShrinkSecondsForTest(double seconds) { idle_shrink_seconds_ = seconds; }
  // Moves the last high-usage time back by seconds, as if the pool had been idle that long.
  void AgeIdleTimerForTest(double seconds) { last_high_usage_s_ -= seconds; }
  void AdvanceTimeForTest(std::chrono::seconds delta) { start_time_ -= delta; }

 protected:
  uint32_t EvictableColdPages(uint32_t cold_matched_pages) const noexcept {
    const uint32_t cold = pool_.Counts().cold_cached_pages;
    return cold >= cold_matched_pages ? cold - cold_matched_pages : 0;
  }

  KvSegmentControllerConfig config_;
  Storage storage_;

 private:
  static KvPagePoolConfig PoolConfig(const KvSegmentControllerConfig& c) {
    KvPagePoolConfig pool;
    pool.cold_max_idle_seconds = c.cold_max_idle_seconds;
    if (c.total_pages > 0) {
      pool.total_pages = c.total_pages;
    } else {
      pool.pages_per_segment = c.pages_per_segment;
      pool.min_segments = c.min_segments;
      pool.initial_segments = c.initial_segments;
      pool.max_segments = c.max_segments;
      pool.total_pages = c.initial_segments * c.pages_per_segment;
    }
    pool.page_bytes = c.page_payload_bytes;
    pool.max_active_sequences = c.max_active_sequences;
    pool.spill.daily_write_cap_bytes = DailyWriteBytes(c.state_disk_write_gib_per_day);
    pool.spill.max_rate_bytes_per_sec = uint64_t(256) << 20;
    pool.spill.burst_bytes = uint64_t(512) << 20;
    pool.spill.max_pending_pages = 256;
    pool.spill.max_pending_bytes = uint64_t(128) << 20;
    pool.spill.thermal_gate_enabled = c.state_disk_max_temp_c > 0;
    pool.spill.max_nvme_temp_c = c.state_disk_max_temp_c;
    return pool;
  }

  void OpenSpillStore() {
    nemochonk::SpillStoreConfig store;
    store.state_dir = config_.state_dir;
    store.max_disk_bytes = uint64_t(std::max(1, config_.state_disk_gib)) << 30;
    store.write_delay_ms = uint32_t(std::max(0, config_.state_disk_write_delay_ms));
    store.page_payload_bytes = config_.page_payload_bytes;
    store.runtime_identity = nemochonk::KvPageSpillStore::ComputeRuntimeIdentity(config_.spill_identity);
    store.checkpoint_mtp_valid = config_.checkpoint_mtp_valid;
    store.checkpoint_decoder_valid = config_.checkpoint_decoder_valid;
    spill_store_ = nemochonk::KvPageSpillStore::Open(std::move(store));
    if (!spill_store_) return;
    if (pool_.GetSpillBudget().Config().thermal_gate_enabled) {
      thermal_.Configure(spill_store_->PageDirectory());
      thermal_.StartSampler();
    }
    const uint64_t day = NowClock().day_id;
    pool_.RestoreDailyWrittenBytes(day, spill_store_->ReadDailyLedger(day));
  }

  double ElapsedSeconds() const noexcept {
    return std::chrono::duration<double>(SteadyClock::now() - start_time_).count();
  }
  bool InExpandBackoff() const noexcept { return ElapsedSeconds() < expand_backoff_until_s_; }
  uint32_t ExpandLowWater() const noexcept { return std::max<uint32_t>(1u, pool_.PagesPerSegment() / 4u); }
  // Pages that a new allocation can use before the pool grows. While memory permits, the pool grows rather than evict
  // cached pages of live conversations, so cold pages count only in the backoff after a failed expansion. The backoff
  // also keeps a pool at the ceiling from a new /proc probe at each page boundary.
  uint64_t RoomWithoutExpand(uint32_t cold_matched_pages, bool backoff) const noexcept {
    return uint64_t(pool_.AllocatableFreePages()) + (backoff ? EvictableColdPages(cold_matched_pages) : 0u);
  }
  bool HostLacksRoomForSegment(const HostPressureSample& ps) const noexcept {
    return ps.valid && (ps.host_available_bytes < config_.reserve_bytes ||
                        ps.host_available_bytes - config_.reserve_bytes < SegmentBytes());
  }
  // A new segment count makes every earlier pressure reading stale. Returns the time of the change.
  double NoteResize() {
    pressure_.Invalidate();
    NotePoolBytes();
    pressure_ceiling_ = false;
    expand_backoff_until_s_ = kNever;
    last_high_usage_s_ = ElapsedSeconds();
    return last_high_usage_s_;
  }

  auto SpillWriter(PoolClock clk) {
    return KvSpillWriter{pool_, *spill_store_, clk, storage_, checkpoints_.Grid(), &checkpoints_.Upgraded()};
  }
  // Queues the evicted pages for the disk, then drops their checkpoints from the host, also when a write fails.
  size_t WriteEvictedPages(PoolClock clk) {
    const auto evicted = pool_.DrainEnqueuedSpills();
    try {
      if (spill_store_) SpillWriter(clk).EvictedAll(evicted);
    } catch (...) {
      checkpoints_.ReclaimEvicted(pool_);
      throw;
    }
    checkpoints_.ReclaimEvicted(pool_);
    return spill_store_ ? evicted.size() : 0;
  }

  void AppendPagesJson(std::ostream& out, const KvTelemetryFormatOptions& format) const {
    const auto counts = pool_.Counts();
    const auto [probation, protected_pages] = pool_.ColdTierPageCounts();
    out << R"(,"pages":{"page_tokens":)" << kKvPageTokens
        << R"(,"page_bytes":)" << (format.reported_page_bytes ? format.reported_page_bytes : config_.page_payload_bytes)
        << R"(,"total_pages":)" << counts.total_pages
        << R"(,"active_unique_pages":)" << counts.active_unique_pages
        << R"(,"active_shared_pages":)" << pool_.ActiveSharedPageCount()
        << R"(,"cold_cached_pages":)" << counts.cold_cached_pages
        << R"(,"probation_pages":)" << probation
        << R"(,"protected_pages":)" << protected_pages
        << R"(,"spilling_pages":)" << counts.spilling_pages
        << R"(,"free_pages":)" << counts.free_pages
        << R"(,"evictable_pages":)" << counts.cold_cached_pages
        << R"(},"tokens":{"active_tokens":)" << uint64_t(counts.active_unique_pages) * kKvPageTokens
        << R"(,"cached_tokens":)" << uint64_t(counts.cold_cached_pages) * kKvPageTokens
        << R"(,"free_tokens":)" << uint64_t(counts.free_pages) * kKvPageTokens
        << R"(,"total_tokens":)" << uint64_t(counts.total_pages) * kKvPageTokens
        << R"(,"dedup_saved_tokens":)" << pool_.DedupSavedTokens() << '}';
  }

  const char* PressureState(const HostPressureSample& ps) const {
    const double now_s = ElapsedSeconds();
    if (pool_.RetiringSegmentId().has_value() || now_s - last_shrink_s_ < kResizeStateSeconds) return "shrinking";
    const uint32_t low_water = std::max<uint32_t>(1u, pool_.PagesPerSegment() / 8u);
    const bool capped =
        pressure_ceiling_ || pool_.AllocatedSegments() >= pool_.MaxSegments() || HostLacksRoomForSegment(ps);
    if (capped && uint64_t(pool_.AllocatableFreePages()) + EvictableColdPages(0) < low_water) return "ceiling";
    return now_s - last_expand_s_ < kResizeStateSeconds ? "expanding" : "normal";
  }

  void AppendSegmentsJson(std::ostream& out, const KvTelemetryFormatOptions& format) {
    const HostPressureSample ps = pressure_.Read();
    const uint64_t segment_bytes = SegmentBytes();
    out << R"(,"segments":{"segment_bytes":)" << segment_bytes
        << R"(,"pages_per_segment":)" << pool_.PagesPerSegment()
        << R"(,"allocated_segments":)" << pool_.AllocatedSegments()
        << R"(,"min_segments":)" << pool_.MinSegments()
        << R"(,"max_segments":)" << pool_.MaxSegments()
        << R"(,"allocated_bytes":)" << uint64_t(pool_.AllocatedSegments()) * segment_bytes
        << R"(,"max_bytes":)" << uint64_t(pool_.MaxSegments()) * segment_bytes
        << R"(,"host_available_bytes":)" << ps.host_available_bytes
        << R"(,"reserve_bytes":)" << config_.reserve_bytes
        << R"(,"pressure_state":")" << PressureState(ps) << R"(","psi_some_avg10":)";
    if (ps.psi_some_avg10.has_value() && std::isfinite(*ps.psi_some_avg10)) {
      out << std::setprecision(2) << *ps.psi_some_avg10;
    } else {
      out << (format.psi_null_when_absent ? "null" : "0.00");
    }
    out << R"(,"items":[)";
    const char* separator = "";
    for (const auto& s : pool_.SegmentSnapshots()) {
      out << std::exchange(separator, ",") << R"({"id":)" << s.id
          << R"(,"state":")" << (s.state == SegmentState::Retiring ? "retiring" : "active")
          << R"(","pages_total":)" << s.pages_total
          << R"(,"pages_active":)" << s.pages_active
          << R"(,"pages_shared":)" << s.pages_shared
          << R"(,"pages_cold":)" << s.pages_cold
          << R"(,"pages_spilling":)" << s.pages_spilling
          << R"(,"pages_free":)" << s.pages_free << '}';
    }
    out << "]}";
  }

  void AppendSessionsJson(std::ostream& out, std::span<const KvSessionTelemetryItem> sessions,
                          size_t active_streams) const {
    out << R"(,"sessions":{"active_streams":)" << active_streams
        << R"(,"max_streams":)" << config_.max_active_sequences
        << R"(,"paused_count":0,"fifo_queue_depth":)" << admission_.QueueSize() << R"(,"items":[)";
    const char* separator = "";
    for (const auto& s : sessions) {
      const auto pages = IsSequenceActive(s.pool_seq_id) ? pool_.GetSequencePageBreakdown(s.pool_seq_id)
                                                         : SequencePageBreakdown{};
      out << std::exchange(separator, ",") << R"({"id":"req-)" << s.request_id
          << R"(","state":")" << s.state
          << R"(","prompt_tokens":)" << s.prompt_tokens
          << R"(,"generated_tokens":)" << s.generated_tokens
          << R"(,"private_pages":)" << pages.private_pages
          << R"(,"shared_prefix_pages":)" << pages.shared_prefix_pages
          << R"(,"spilled_pages":)" << s.spilled_pages
          << R"(,"age_s":)" << std::setprecision(2) << std::max(0.0, s.age_s)
          << R"(,"queue_wait_s":0.0,"paused_count":0})";
    }
    out << "]}";
  }

  const char* SpillState(double nvme_temp_c) const {
    if (!spill_store_) return "disabled";
    const auto& budget = pool_.GetSpillBudget();
    const auto& limits = budget.Config();
    const bool cool = std::isfinite(nvme_temp_c) && nvme_temp_c < limits.max_nvme_temp_c;
    if (limits.thermal_gate_enabled && !cool) return "throttled_thermal";
    if (budget.DailyLimitReached()) return "throttled_cap";
    if (pool_.Counts().spilling_pages > 0 || budget.PendingBytes() > 0) return "spilling";
    if (limits.max_rate_bytes_per_sec == 0 || budget.AvailableTokens() < double(config_.page_payload_bytes)) {
      return "throttled_rate";
    }
    return "idle";
  }

  void AppendSpillJson(std::ostream& out) {
    const auto& budget = pool_.GetSpillBudget();
    double nvme_temp_c = std::numeric_limits<double>::quiet_NaN();
    if (spill_store_ && budget.Config().thermal_gate_enabled) {
      nvme_temp_c = thermal_.CachedCelsius();
    }
    out << R"(,"spill":{"enabled":)" << (spill_store_ != nullptr)
        << R"(,"state":")" << SpillState(nvme_temp_c) << R"(","nvme_temp_c":)" << std::setprecision(1);
    if (std::isfinite(nvme_temp_c)) out << nvme_temp_c;
    else out << "null";
    out << R"(,"nvme_throttle_c":)" << budget.Config().max_nvme_temp_c
        << R"(,"spilled_pages_on_disk":)" << (spill_store_ ? spill_store_->SpilledPagesOnDisk() : 0)
        << R"(,"spilled_bytes_on_disk":)" << (spill_store_ ? spill_store_->SpilledBytesOnDisk() : 0)
        << R"(,"written_today_bytes":)" << budget.DayWrittenBytes()
        << R"(,"daily_budget_bytes":)" << DailyBudgetJson(budget.Config())
        << R"(,"write_rate_mb_s":)" << std::setprecision(2) << (spill_store_ ? spill_store_->WriteRateMbPerSec() : 0.0)
        << R"(,"pending_bytes":)" << budget.PendingBytes()
        << R"(,"pages_spilled_total":)" << pool_.Stats().spills_completed
        << R"(,"pages_reloaded_total":)" << (spill_store_ ? spill_store_->PagesReloadedTotal() : 0);
    AppendSpillDrops(out, budget.Stats());
    out << '}';
  }

  void AppendStatsJson(std::ostream& out) const {
    const auto& stats = pool_.Stats();
    const uint64_t hits = stats.prefix_page_hits, lookups = hits + stats.prefix_page_misses;
    out << R"(,"stats":{"prefix_page_hits":)" << hits
        << R"(,"prefix_page_misses":)" << stats.prefix_page_misses
        << R"(,"hit_rate":)" << std::setprecision(4) << (lookups ? double(hits) / double(lookups) : 0.0)
        << R"(,"deduplicated_pages":)" << stats.deduplicated_pages
        << R"(,"cow_copies":)" << stats.cow_copies
        << R"(,"cold_evictions":)" << stats.cold_evictions
        << R"(,"idle_shrink_evicted_pages":)" << stats.idle_shrink_evicted_pages
        << R"(,"pressure_shrink_evicted_pages":)" << stats.pressure_shrink_evicted_pages
        << R"(,"preemptions":)" << stats.preemptions
        << R"(,"segment_expands":)" << stats.segment_expands
        << R"(,"segment_shrinks":)" << stats.segment_shrinks << '}';
  }

  SteadyClock::time_point start_time_ = SteadyClock::now();
  double idle_shrink_seconds_;
  double last_high_usage_s_ = 0.0;
  double last_expand_s_ = kNever;
  double last_shrink_s_ = kNever;
  double expand_backoff_until_s_ = kNever;
  bool pressure_ceiling_ = false;
  uint64_t cached_day_id_ = 0;
  uint64_t full_clock_reads_ = 0;

 protected:
  KvPagePool pool_;
  AdmissionQueue admission_;

 private:
  std::unique_ptr<nemochonk::KvPageSpillStore> spill_store_;
  // Their sampler threads stop before the store closes.
  nemochonk::NvmeThermalReader thermal_;
  nemochonk::HostPressureReader pressure_;

 protected:
  CheckpointStore checkpoints_;
};

}  // namespace crucible
