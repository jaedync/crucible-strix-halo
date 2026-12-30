#pragma once
#include "backend.h"
#include "nemochonk_prompt_fifo.h"
#include "../model/nemochonk/flash_state.h"
#include "../model/nemochonk/flash_schema.h"

namespace crucible::nemochonk {
inline bool FitsNano(uint64_t need, uint64_t available, int reserve_mib) {
  return reserve_mib >= 0 && available >= need && available-need >= (uint64_t(reserve_mib) << 20);
}

inline bool FitsSession(uint64_t extra, int cache_mib, uint64_t host, uint64_t device, int reserve_mib) {
  const uint64_t cache=uint64_t(cache_mib)<<20;
  return cache_mib>=0 && host>=cache && device>=extra && FitsNano(extra,host-cache,reserve_mib);
}

struct NemoLayout {
  bool flash, draft;
  uint64_t PagePayload() const { return flash ? flash::State::PageBytes(draft) : kNemoPagePayloadBytes; }
  uint64_t PageBudget() const { return PagePayload() + kKvPageTokens * kNemoScoreSlotBytesPerToken; }
  uint64_t Checkpoint() const { return flash ? flash::State::kCheckpointBytes : kNemoGdpCheckpointBytes; }
  int Width() const { return flash ? flash::kDim : kWidth; }
};

inline void PlanNemoPool(const ffi::SessionConfig& cfg, int cap, const NemoLayout& layout,
                         uint64_t need, uint64_t host_avail, uint64_t available,
                         int reserve_mib, NemoPagedOptions& paged_opts) {
  const uint64_t min_pages = KvPagePool::PagesForTokens(size_t(cap));
  const uint32_t min_ctx_segs = std::clamp<uint32_t>(
      uint32_t((min_pages + kKvDefaultPagesPerSegment - 1) / kKvDefaultPagesPerSegment),
      1u, kKvMaxSegments);
  const uint64_t reserve_bytes = uint64_t(std::max(0, reserve_mib)) << 20;
  const uint64_t cache_bytes = uint64_t(std::max(0, cfg.cache_mib)) << 20;
  const uint64_t fixed_extra = need + cache_bytes + reserve_bytes;
  const uint64_t uma_avail = std::min<uint64_t>(host_avail, available);
  const uint64_t kv_avail = uma_avail > fixed_extra ? (uma_avail - fixed_extra) : 0;
  const uint64_t raw_pages = kv_avail / layout.PageBudget();
  const uint64_t max_uma_pages = raw_pages > uint64_t(cfg.slots) ? (raw_pages - uint64_t(cfg.slots)) : 0;
  const uint64_t max_uma_segs = max_uma_pages / kKvDefaultPagesPerSegment;
  if (max_uma_pages < min_pages || max_uma_segs < uint64_t(min_ctx_segs)) {
    throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk unified KV pool needs more free UMA memory for this context");
  }
  // Round allocations up to whole segments and the UMA ceiling down.
  // An explicit floor can exceed the non-fit target, but never the UMA limit.
  const uint64_t target_pages = cfg.fit
      ? std::min<uint64_t>(max_uma_pages, uint64_t(kKvMaxSegments) * kKvDefaultPagesPerSegment)
      : std::min<uint64_t>(std::max<uint64_t>(min_pages * uint64_t(std::max(cfg.slots, 2)),
                                              min_pages + cache_bytes / layout.PagePayload()),
                           max_uma_pages);
  const uint32_t target_segs = uint32_t((target_pages + kKvDefaultPagesPerSegment - 1) / kKvDefaultPagesPerSegment);
  const uint32_t max_segs = std::clamp<uint32_t>(
      std::min<uint32_t>(std::max(target_segs, cfg.kv_min_segments),
                         uint32_t(std::min<uint64_t>(max_uma_segs, kKvMaxSegments))),
      min_ctx_segs, kKvMaxSegments);
  paged_opts.kv_pages_per_segment = kKvDefaultPagesPerSegment;
  paged_opts.kv_max_segments = max_segs;
  paged_opts.kv_min_segments = std::min(cfg.kv_min_segments ? cfg.kv_min_segments : 1u, max_segs);
}
}  // namespace crucible::nemochonk
