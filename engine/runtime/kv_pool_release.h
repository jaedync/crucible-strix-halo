// On-demand release of paged KV segments (#297): POST /v1/crucible/kv-pool/release.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "kv_page_pool.h"

namespace crucible {

// The reply of a backend without a unified pool.
inline constexpr const char* kKvPoolReleaseUnsupportedJson =
    R"({"object":"crucible.kv_pool.release","schema_version":1,"supported":false})";

inline uint32_t ParseKvReleaseTarget(uint64_t segments) {
  if (segments > 256) throw std::runtime_error("target_segments must be in [0,256]");
  return uint32_t(segments);
}

// Retires tail segments down to max(target, min_segments), as a pressure contraction does. shrink_tail() retires one
// segment without disk writes: it relocates active pages, synchronizes the device and frees the segment. It returns
// false when active pages need the segment or when it still waits for disk writes; the release stops there.
template <class ShrinkTail>
std::string ReleaseKvSegments(const KvPagePool& pool, uint32_t target, uint64_t segment_bytes, ShrinkTail&& shrink_tail) {
  const uint32_t before = pool.AllocatedSegments();
  const uint64_t evicted_before = pool.Stats().cold_evictions;
  target = std::max(target, pool.MinSegments());
  while (pool.AllocatedSegments() > target && shrink_tail()) {
  }
  const uint32_t released = before - pool.AllocatedSegments();
  return R"({"object":"crucible.kv_pool.release","schema_version":1,"supported":true,"target_segments":)" +
         std::to_string(target) + R"(,"allocated_segments":)" + std::to_string(pool.AllocatedSegments()) +
         R"(,"min_segments":)" + std::to_string(pool.MinSegments()) + R"(,"released_segments":)" +
         std::to_string(released) + R"(,"released_bytes":)" + std::to_string(released * segment_bytes) +
         R"(,"evicted_pages":)" + std::to_string(pool.Stats().cold_evictions - evicted_before) + "}";
}

}  // namespace crucible
