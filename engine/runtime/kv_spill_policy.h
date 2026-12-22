// Shared policy for the four paged controllers. Only the controller thread touches the pool.
#pragma once

#include "kv_spill_io.h"

#include <unordered_set>

namespace crucible {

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

template<class Backend, class Checkpoints>
struct KvSpillWriter {
  KvPagePool& pool;
  nemochonk::KvPageSpillStore& store;
  PoolClock clock;
  Backend& backend;
  const Checkpoints& checkpoints;
  std::unordered_set<uint64_t>* upgrades = nullptr;

  enum class Result { Unneeded, Queued, Blocked };

  Result Checkpoint(const EnqueuedSpillDesc& item) {
    if (!item.gdp_checkpoint) return Result::Unneeded;
    const uint64_t id = item.gdp_checkpoint->checkpoint_id;
    const bool replace = upgrades && upgrades->contains(id);
    if (!replace && (store.HasPendingGdp(item.key) || store.HasGdpCheckpoint(item.key))) return Result::Unneeded;
    const auto it = checkpoints.find(id);
    if (it == checkpoints.end()) return Result::Unneeded;  // The host cache can evict state independently.
    const auto& bytes = Payload(it->second);
    SpillTicket ticket;
    if (pool.TryReserveAuxiliarySpill(bytes.size(), clock, ticket) != SpillDecision::Enqueue) return Result::Blocked;
    try {
      store.EnqueueGdpSpill(item.key, bytes, ticket, clock.day_id, item.is_protected);
      if (replace) upgrades->erase(id);
    } catch (...) {
      pool.CompleteAuxiliarySpill(ticket, false);
      throw;
    }
    return Result::Queued;
  }

  void Evicted(const EnqueuedSpillDesc& item) {
    Checkpoint(item);
    std::vector<uint8_t> bytes(store.PagePayloadBytes());
    backend.ExtractKvPage(item.page_id, bytes.data());
    store.EnqueueSpill(item.page_id, item.key, std::move(bytes), clock.day_id, item.is_protected);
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
        std::vector<uint8_t> bytes(store.PagePayloadBytes());
        backend.ExtractKvPage(item.page_id, bytes.data());
        store.EnqueueWriteThrough(item.key, std::move(bytes), ticket, clock.day_id, item.is_protected);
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
  // Qwen stores the state with its LRU metadata. The other controllers store byte vectors.
  static const std::vector<uint8_t>& Payload(const typename Checkpoints::mapped_type& entry) {
    if constexpr (requires { entry.data; }) return entry.data;
    else return entry;
  }
};

// A busy open can defer the FIFO head until another session finishes. If spills alone
// can supply the missing pages, drain those completions instead of waiting for unrelated
// writes or preempting an active decoder. The controller must recheck the prefix after I/O.
template<class Drain>
bool WaitForAdmissionSpills(KvPagePool& pool, nemochonk::KvPageSpillStore& store,
                            const PrefixPlan& plan, Drain drain) {
  if (pool.CanAdmitPlan(plan) || !pool.Counts().spilling_pages) return false;
  // Bound the whole admission, not each write. A stalled SSD must not stop active decoders.
  constexpr auto kAdmissionWait = std::chrono::seconds(1);
  const auto deadline = std::chrono::steady_clock::now() + kAdmissionWait;
  bool drained = false;
  while (!pool.CanAdmitPlan(plan)) {
    const auto counts = pool.Counts();
    const uint64_t available = uint64_t(pool.AllocatableFreePages()) + counts.cold_cached_pages;
    const uint64_t required = uint64_t(plan.new_pages_needed) + plan.cold_matched_pages;
    if (!counts.spilling_pages || available + counts.spilling_pages < required ||
        !store.WaitForCompletion(deadline)) break;
    drain();
    drained = true;
  }
  return drained;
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
