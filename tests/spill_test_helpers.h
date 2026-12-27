#pragma once

#include "../engine/runtime/kv_spill_io.h"

#include <cassert>
#include <charconv>
#include <string_view>

namespace crucible::spill_test {

inline void CheckResidentCounters(std::string_view json, const KvPagePool& pool) {
  const auto count = [&](std::string_view field) {
    const auto pos = json.find(field);
    assert(pos != json.npos);
    uint64_t value = 0;
    const auto end = json.data() + json.size();
    const auto result = std::from_chars(json.data() + pos + field.size(), end, value);
    assert(result.ec == std::errc{} && result.ptr != end && (*result.ptr == ',' || *result.ptr == '}'));
    return value;
  };
  const auto c = pool.Counts();
  assert(count(R"("total_pages":)") == c.total_pages);
  assert(count(R"("active_unique_pages":)") == c.active_unique_pages);
  assert(count(R"("active_shared_pages":)") == pool.ActiveSharedPageCount());
  assert(count(R"("cold_cached_pages":)") == c.cold_cached_pages);
  assert(count(R"("probation_pages":)") + count(R"("protected_pages":)") == c.cold_cached_pages);
  assert(count(R"("spilling_pages":)") == c.spilling_pages);
  assert(count(R"("free_pages":)") == c.free_pages);
  assert(count(R"("cached_tokens":)") == uint64_t(c.cold_cached_pages) * kKvPageTokens);
  assert(count(R"("active_tokens":)") == uint64_t(c.active_unique_pages) * kKvPageTokens);
  assert(count(R"("dedup_saved_tokens":)") == pool.DedupSavedTokens());
  assert(count(R"("allocated_segments":)") == pool.AllocatedSegments());
  assert(count(R"("active_streams":)") == pool.ActiveSequenceCount());
  assert(count(R"("pending_bytes":)") == pool.GetSpillBudget().PendingBytes());
  assert(count(R"("written_today_bytes":)") == pool.GetSpillBudget().DayWrittenBytes());
}

inline void CheckDropCounters(std::string_view json, const SpillBudgetStats& stats) {
  const size_t start = json.find(R"("spill":{)");
  assert(start != json.npos);
  const auto spill = json.substr(start, json.find('}', start) - start);
  const auto count = [&](std::string_view field) {
    const auto pos = spill.find(field);
    assert(pos != spill.npos);
    uint64_t value = 0;
    const auto end = spill.data() + spill.size();
    const auto result = std::from_chars(spill.data() + pos + field.size(), end, value);
    assert(result.ec == std::errc{} && (result.ptr == end || *result.ptr == ','));
    return value;
  };
  const auto thermal = count(R"("dropped_thermal":)");
  const auto cap = count(R"("dropped_write_cap":)");
  const auto queue = count(R"("dropped_queue_full":)");
  const auto rate = count(R"("dropped_rate_limited":)");
  assert(thermal > 0 && thermal == stats.drop_thermal && cap == stats.drop_write_cap);
  assert(queue == stats.drop_queue_full && rate == stats.drop_rate_limited);
  assert(count(R"("pages_dropped_total":)") == thermal + cap + queue + rate);
}

inline PageKey BlockKey(std::span<const int> tokens, size_t blocks, const StateTenant& tenant = kLocalTenant) {
  BlockDigest hash{};
  const auto image = ComputeBlockImageDigest({}, 0, kKvPageTokens);
  for (size_t b = 0; b < blocks; ++b) {
    hash = ComputePrefixBlockHash(tenant, hash, tokens.subspan(b * kKvPageTokens, kKvPageTokens), image);
  }
  return {tenant, hash, image};
}

// Model a partial disk snapshot without relying on the controller's capture policy.
inline void SeedFourPages(nemochonk::KvPageSpillStore& store, std::span<const int> tokens,
                          size_t page_bytes, size_t checkpoint_bytes) {
  for (int i = 0; i < 4; ++i) {
    const auto key = BlockKey(tokens, i + 1);
    store.EnqueueSpill(i, key, std::vector<uint8_t>(page_bytes, 0x57));
    if (i == 1 && checkpoint_bytes) store.EnqueueGdpSpill(key, std::vector<uint8_t>(checkpoint_bytes), {});
  }
  store.Flush();
  assert(store.SpilledPagesOnDisk() == 4);
}

// The store knows the page of the grid checkpoint that ends at `tokens`. With another page it would count as useless.
template <class Store>
bool RanksGridAt(Store& store, size_t tokens) {
  for (const auto& c : store.Rank()) if (c.grid_id && c.at.tokens == tokens) return true;
  return false;
}

}  // namespace crucible::spill_test
