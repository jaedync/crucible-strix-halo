// Shared policy for the four paged controllers. Only the controller thread touches the pool.
#pragma once

#include "fatal.h"
#include "kv_spill_io.h"

#include <atomic>
#include <exception>
#include <list>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace crucible {

// Moves a resident checkpoint ID to the most-recently-used end of the host LRU.
// Supports both map<id, list::iterator> (NemoChonk, GLM-5.3, DeepSeek-V4.1) and
// map<id, Entry{data, lru_it}> (Qwen4 / Flash-Next).
template <class IndexMap>
inline bool TouchCheckpointLru(std::list<uint64_t>& lru, IndexMap& index, uint64_t cid) {
  const auto it = index.find(cid);
  if (it == index.end()) return false;
  if constexpr (requires { it->second.lru_it; }) {
    lru.splice(lru.end(), lru, it->second.lru_it);
  } else {
    lru.splice(lru.end(), lru, it->second);
  }
  return true;
}

// Drops off-grid checkpoints whose last full page left both the pool and the spill tier.
// Sets prune_recheck when a page stays alive only on disk or in flight, because disk eviction
// does not increment pool.Stats().cold_evictions. on_drop gets each entry just before it leaves.
template <class OffGridList, class OnDrop = decltype([](const auto&) {})>
inline size_t PruneOrphanedOffGridCheckpoints(const KvPagePool& pool,
                                              nemochonk::KvPageSpillStore* spill_store,
                                              OffGridList& off_grid_ckpts,
                                              size_t& off_grid_used_bytes,
                                              uint64_t& pruned_at_evictions,
                                              bool& prune_recheck,
                                              OnDrop on_drop = {}) {
  const uint64_t evictions = pool.Stats().cold_evictions;
  if (evictions == pruned_at_evictions && !prune_recheck) return 0;
  pruned_at_evictions = evictions;
  prune_recheck = false;
  size_t removed = 0;
  for (auto it = off_grid_ckpts.begin(); it != off_grid_ckpts.end();) {
    if (!it->last_full_key.has_value() || pool.HasPrefixKey(*it->last_full_key)) {
      ++it;
    } else if (spill_store &&
               (spill_store->HasPendingPage(*it->last_full_key) || spill_store->HasPage(*it->last_full_key))) {
      prune_recheck = true;
      ++it;
    } else {
      on_drop(*it);
      off_grid_used_bytes -= it->charge;
      it = off_grid_ckpts.erase(it);
      ++removed;
    }
  }
  return removed;
}

// JSON null distinguishes unlimited from read-only without overflowing signed clients.
inline std::string DailyBudgetJson(const SpillBudgetConfig& config) {
  return config.daily_write_cap_bytes == kUnlimitedWriteBytes ? "null" : std::to_string(config.daily_write_cap_bytes);
}

inline void AppendSpillDrops(std::ostream& out, const SpillBudgetStats& stats) {
  const uint64_t total = stats.drop_thermal + stats.drop_write_cap + stats.drop_queue_full + stats.drop_rate_limited;
  out << R"(,"pages_dropped_total":)" << total
      << R"(,"dropped_thermal":)" << stats.drop_thermal
      << R"(,"dropped_write_cap":)" << stats.drop_write_cap
      << R"(,"dropped_queue_full":)" << stats.drop_queue_full
      << R"(,"dropped_rate_limited":)" << stats.drop_rate_limited;
}

// The reloads and the failed writes of the disk tier. Null: the pool has no disk tier. The reason words need no JSON escape.
inline void AppendSpillFileCounts(std::ostream& out, nemochonk::KvPageSpillStore* store) {
  const auto failures = store ? store->WriteFailures() : nemochonk::SpillWriteFailures{};
  out << R"(,"pages_reloaded_total":)" << (store ? store->PagesReloadedTotal() : 0)
      << R"(,"checkpoints_reloaded_total":)" << (store ? store->CheckpointsReloadedTotal() : 0)
      << R"(,"write_failures_total":)" << failures.count << R"(,"last_write_error":)";
  if (failures.last_error.empty()) out << "null";
  else out << '"' << failures.last_error << '"';
}

// Gives the pages of an eviction back to the pool, when an earlier step failed and no write will name them.
inline void ReturnEnqueuedSpills(KvPagePool& pool) {
  for (const auto& item : pool.DrainEnqueuedSpills()) pool.CompleteSpill(item.page_id, false);
}

// The controller alone can start a spill or recycle a buffer. The worker can release it
// concurrently. Count leases, not shared_ptr references: use_count() is not a read barrier.
class CheckpointPayload {
  struct Storage {
    explicit Storage(std::vector<uint8_t> data) : bytes(std::move(data)) {}
    std::vector<uint8_t> bytes;
    std::atomic<size_t> readers{0};
  };

 public:
  CheckpointPayload() = default;
  CheckpointPayload(CheckpointPayload&&) noexcept = default;
  CheckpointPayload& operator=(CheckpointPayload&&) noexcept = default;
  explicit CheckpointPayload(std::vector<uint8_t> bytes)
      : storage_(std::make_shared<Storage>(std::move(bytes))) {}
  const std::vector<uint8_t>& Bytes() const { return storage_->bytes; }
  const uint8_t* data() const { return Bytes().data(); }
  size_t size() const { return Bytes().size(); }
  std::shared_ptr<const std::vector<uint8_t>> Share() const {
    ++storage_->readers;
    // The deleter also runs if allocation of the lease fails. The captured owner keeps
    // evicted bytes alive until the last reader has finished.
    return {&storage_->bytes, [owner = storage_](const auto*) { --owner->readers; }};
  }
  std::vector<uint8_t> Recycle() {
    if (!storage_ || storage_->readers.load()) return {};
    return std::move(storage_->bytes);
  }

 private:
  std::shared_ptr<Storage> storage_;
};

template<class Backend, class Checkpoints>
struct KvSpillWriter {
  KvPagePool& pool;
  nemochonk::KvPageSpillStore& store;
  PoolClock clock;
  Backend& backend;
  const Checkpoints& checkpoints;
  std::unordered_set<uint64_t>* upgrades = nullptr;
  std::unordered_map<uint64_t, uint64_t>* in_flight_upgrades = nullptr;

  enum class Result { Unneeded, Queued, Blocked };

  Result Checkpoint(const EnqueuedSpillDesc& item) {
    if (!item.gdp_checkpoint) return Result::Unneeded;
    const uint64_t id = item.gdp_checkpoint->checkpoint_id;
    const bool replace = upgrades && upgrades->contains(id);
    if (!replace && (store.HasPendingGdp(item.key) || store.HasGdpCheckpoint(item.key))) return Result::Unneeded;
    const auto it = checkpoints.find(id);
    if (it == checkpoints.end()) return Result::Unneeded;  // The host cache can evict state independently.
    const auto& bytes = it->second.data;
    SpillTicket ticket;
    if (pool.TryReserveAuxiliarySpill(bytes.size(), clock, ticket) != SpillDecision::Enqueue) return Result::Blocked;
    bool tracked_upgrade = false;
    try {
      if (replace && in_flight_upgrades) {
        in_flight_upgrades->insert_or_assign(ticket.ticket_id, id);
        tracked_upgrade = true;
      }
      // FullKvPool credits the resident allocation to its host reserve on eviction. Its
      // writer must own a separate allocation even when the write is still pending.
      if constexpr (requires { backend.AvailableHostBytes(); }) {
        store.EnqueueGdpSpill(item.key, bytes.Bytes(), ticket, clock.day_id, item.is_protected);
      } else {
        store.EnqueueSharedGdp(item.key, bytes.Share(), ticket, clock.day_id, item.is_protected);
      }
      if (replace) upgrades->erase(id);
    } catch (...) {
      if (tracked_upgrade) in_flight_upgrades->erase(ticket.ticket_id);
      pool.CompleteAuxiliarySpill(ticket, false);
      throw;
    }
    return Result::Queued;
  }

  // After a failed write the pool gets the page back, because no completion will name it.
  void Evicted(const EnqueuedSpillDesc& item) {
    try {
      Checkpoint(item);
      if (auto bytes = ReadPage(item.page_id)) {
        store.EnqueueSpill(item.page_id, item.key, std::move(*bytes), clock.day_id, item.is_protected);
      } else {
        pool.CompleteSpill(item.page_id, false);
      }
    } catch (...) {
      pool.CompleteSpill(item.page_id, false);
      throw;
    }
  }

  // The pages behind a failed write go back to the pool with it.
  void EvictedAll(std::span<const EnqueuedSpillDesc> items) {
    for (size_t i = 0; i < items.size(); ++i) {
      try {
        Evicted(items[i]);
      } catch (...) {
        for (const auto& rest : items.subspan(i + 1)) pool.CompleteSpill(rest.page_id, false);
        throw;
      }
    }
  }

  size_t Proven(size_t max_pages) {
    size_t queued = 0;
    pool.DrainProvenWriteThroughs([&](const EnqueuedSpillDesc& item) {
      if (queued >= max_pages) return false;
      const auto state = Checkpoint(item);
      if (state == Result::Blocked) return false;
      if (state == Result::Queued) ++queued;
      if (store.HasPendingPage(item.key) || store.HasPage(item.key)) return true;
      SpillTicket ticket;
      if (pool.TryReservePageWriteThrough(clock, ticket) != SpillDecision::Enqueue) return false;
      try {
        auto bytes = ReadPage(item.page_id);
        if (!bytes) {
          pool.CompleteAuxiliarySpill(ticket, false);
          return false;
        }
        store.EnqueueWriteThrough(item.key, std::move(*bytes), ticket, clock.day_id, item.is_protected);
      } catch (...) {
        pool.CompleteAuxiliarySpill(ticket, false);
        throw;
      }
      if (state != Result::Queued) ++queued;
      return true;
    });
    return queued;
  }

 private:
  // A free of a session counts a failed device read and goes on (FatalMode::kRecord). The bytes are then not the rows of
  // the page, and a disk page with a correct hash would give them to a later request.
  std::optional<std::vector<uint8_t>> ReadPage(int32_t page_id) {
    const unsigned long failures = RecordedDeviceFailures();
    std::vector<uint8_t> bytes(store.PagePayloadBytes());
    backend.ExtractKvPage(page_id, bytes.data());
    if (RecordedDeviceFailures() != failures) return std::nullopt;
    return bytes;
  }
};

inline constexpr auto kAdmissionSpillWait = std::chrono::seconds(1);

// A busy open can defer the FIFO head until another session finishes. If spills alone
// can supply the missing pages, drain those completions instead of waiting for unrelated
// writes or preempting an active decoder. The controller must recheck the prefix after I/O.
template<class Drain>
bool WaitForAdmissionSpills(KvPagePool& pool, nemochonk::KvPageSpillStore& store,
                            const PrefixPlan& plan, Drain drain,
                            std::chrono::steady_clock::time_point deadline) {
  if (pool.CanAdmitPlan(plan) || !pool.Counts().spilling_pages) return false;
  bool drained = false;
  while (!pool.CanAdmitPlan(plan)) {
    const auto counts = pool.Counts();
    // When the writes end, each page that is not active is free or cold. The end of a retiring segment also lets the
    // pool grow again, and the controller expands it after this wait.
    const uint64_t capacity = pool.HasRetiringSegment() ? pool.MaxTotalPages() : counts.total_pages;
    const uint64_t required = uint64_t(plan.new_pages_needed) + plan.cold_matched_pages;
    if (!counts.spilling_pages || capacity - counts.active_unique_pages < required ||
        std::chrono::steady_clock::now() >= deadline || !store.WaitForCompletion(deadline)) break;
    drain();
    drained = true;
  }
  return drained;
}

template<class Drain>
bool WaitForAdmissionSpills(KvPagePool& pool, nemochonk::KvPageSpillStore& store,
                            const PrefixPlan& plan, Drain drain) {
  // Bound the whole admission, not each write. A stalled SSD must not stop active decoders.
  return WaitForAdmissionSpills(pool, store, plan, std::move(drain),
                                std::chrono::steady_clock::now() + kAdmissionSpillWait);
}

// Gives each finished write back to the pool. The ledger then raises the daily count to the count of all engines on the
// state folder, so running engines share one daily limit.
template<class Admission, class Checkpoints = std::unordered_map<uint64_t, uint8_t>>
void CompleteSpills(KvPagePool& pool, Admission& admission, std::vector<nemochonk::CompletedSpill> done, PoolClock clock,
                    std::unordered_map<uint64_t, uint64_t>* in_flight_upgrades = nullptr,
                    std::unordered_set<uint64_t>* upgrades = nullptr,
                    const Checkpoints* grid = nullptr) {
  std::exception_ptr first_error;
  for (auto& spill : done) {
    if (spill.is_gdp || spill.page_id == kInvalidPageId) {
      pool.CompleteAuxiliarySpill(spill.aux_ticket, spill.succeeded);
    } else {
      try {
        admission.CompleteSpill(spill.page_id, spill.succeeded, clock);
      } catch (...) {
        if (!first_error) first_error = std::current_exception();
      }
    }
    // After the completion: it adds the bytes of this write, which the ledger has too.
    if (spill.day_writes.day) pool.RestoreDailyWrittenBytes(spill.day_writes.day, spill.day_writes.bytes);
  }
  if (in_flight_upgrades) {
    for (const auto& spill : done) {
      if (!spill.is_gdp) continue;
      const auto it = in_flight_upgrades->find(spill.aux_ticket.ticket_id);
      if (it == in_flight_upgrades->end()) continue;
      const uint64_t cid = it->second;
      in_flight_upgrades->erase(it);
      if (!spill.succeeded && upgrades && grid && grid->contains(cid)) {
        try {
          upgrades->insert(cid);
        } catch (...) {
          if (!first_error) first_error = std::current_exception();
        }
      }
    }
  }
  if (first_error) std::rethrow_exception(first_error);
}

// A slow disk must not turn a clean stop into an unbounded sweep. Finish accepted jobs, but
// stop adding work at the first closed gate, after 1,024 pages, or after two seconds.
template<class Enqueue, class Drain>
void FlushColdSpills(KvPagePool& pool, nemochonk::KvPageSpillStore& store, bool include_probation,
                     Enqueue enqueue, Drain drain) {
  using Clock = std::chrono::steady_clock;
  constexpr size_t kPageLimit = 1024;
  constexpr size_t kBatch = 16;
  const auto deadline = Clock::now() + std::chrono::seconds(2);
  store.Flush();
  drain();
  pool.QueueShutdownWriteThroughs(include_probation);
  for (size_t left = kPageLimit; left && Clock::now() < deadline;) {
    const size_t n = enqueue(std::min(left, kBatch));
    if (!n) break;
    left -= n;
    store.Flush();
    drain();
  }
}

template<class Controller>
void FlushSpillsOnClose(Controller& controller) noexcept {
  try {
    controller.FlushSpills();
  } catch (...) {
    std::fprintf(stderr, "kv-pool: shutdown spill failed; check storage and device logs\n");
  }
}

// Plan the contiguous disk suffix before allocating a page. A RAM tail also needs its full
// ancestors, but only when the tokens, tenant and images match this request.
template<class MatchesTail>
std::vector<PageKey> PlanSpilledPrefix(nemochonk::KvPageSpillStore& store, const PrefixPlan& plan,
                                       const StateTenant& tenant, std::span<const int> tokens,
                                       std::span<const ImageSpanDesc> images, MatchesTail matches_tail,
                                       std::span<const TenantSpan> chain = {}) {
  BlockDigest parent = plan.matched_hashes.empty() ? BlockDigest{} : plan.matched_hashes.back();
  std::vector<PageKey> keys;
  size_t usable = 0;
  for (size_t b = plan.matched_nodes.size(); b < tokens.size() / kKvPageTokens; ++b) {
    const size_t start = b * kKvPageTokens;
    const auto image = ComputeBlockImageDigest(images, start, kKvPageTokens);
    const StateTenant& owner = BlockTenant(tenant, chain, b);
    parent = ComputePrefixBlockHash(owner, parent, tokens.subspan(start, kKvPageTokens), image);
    const PageKey key{owner, parent, image};
    if (!store.HasPage(key)) break;
    keys.push_back(key);
    if (store.HasGdpCheckpoint(key) || matches_tail(key, b + 1)) usable = keys.size();
  }
  if (!usable && !keys.empty()) {
    std::fprintf(stderr, "kv-pool: restore_miss reason=no_checkpoint disk_pages=%zu\n", keys.size());
  }
  keys.resize(usable);
  return keys;
}

}  // namespace crucible
