#pragma once

#include "../engine/runtime/kv_spill_io.h"

#include <cassert>
#include <charconv>
#include <string_view>

namespace crucible::spill_test {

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

inline PageKey BlockKey(std::span<const int> tokens, size_t blocks) {
  BlockDigest hash{};
  const auto image = ComputeBlockImageDigest({}, 0, kKvPageTokens);
  for (size_t b = 0; b < blocks; ++b) {
    hash = ComputePrefixBlockHash(kLocalTenant, hash, tokens.subspan(b * kKvPageTokens, kKvPageTokens), image);
  }
  return {kLocalTenant, hash, image};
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

}  // namespace crucible::spill_test
