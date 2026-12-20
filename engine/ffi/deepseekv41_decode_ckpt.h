// Pure host policy helper for periodic 512-token decode grid checkpointing in DeepSeek-V4.1.
#pragma once

#include "deepseekv41_paged_kv.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace crucible::ffi::deepseekv41 {

inline constexpr int kDsv41PeriodicDecodeCheckpointTokens = 512;

// Returns true when a surviving decode commit crossed a 512-token boundary and is eligible to capture a
// periodic checkpoint (caching enabled, canonicalization allowed, pool and token history synchronized).
inline bool ShouldCaptureDsv41PeriodicDecodeCheckpoint(int prev_pos, int new_pos, bool can_cache, bool can_canon,
                                                       size_t pool_token_count, size_t committed_token_count,
                                                       int stride = kDsv41PeriodicDecodeCheckpointTokens) noexcept {
  if (!can_cache || !can_canon || stride <= 0) return false;
  if (new_pos <= 0 || prev_pos < 0 || new_pos <= prev_pos) return false;
  if ((prev_pos / stride) >= (new_pos / stride)) return false;
  if (static_cast<size_t>(new_pos) != pool_token_count) return false;
  if (static_cast<size_t>(new_pos) != committed_token_count) return false;
  return true;
}

// Evaluates the periodic decode checkpoint trigger after CommitDecodeTokens(...) == Ok and captures the
// checkpoint through kv_mgr when eligible. On-grid crossings (new_pos % 64 == 0) attach directly to the
// completed prefix block; off-grid speculative crossings store a bounded off-grid checkpoint + partial tail.
inline bool MaybeCaptureDsv41PeriodicDecodeCheckpoint(Dsv41PagedKvManager& kv_mgr, int slot_idx, uint64_t seq_id,
                                                      const StateTenant& eff_tenant, std::span<const int> cache_key,
                                                      std::span<const dsv::Dsv41ImageInput> imgs,
                                                      const Dsv41CheckpointState& state, int committed_count,
                                                      bool can_cache, bool can_canon, bool refresh = false) {
  const int new_pos = state.pos;
  if (committed_count <= 0 || new_pos <= 0 || committed_count > new_pos) return false;
  const int prev_pos = new_pos - committed_count;
  if (!ShouldCaptureDsv41PeriodicDecodeCheckpoint(prev_pos, new_pos, can_cache, can_canon,
                                                  kv_mgr.SequencePoolTokenCount(seq_id), cache_key.size())) {
    return false;
  }
  return kv_mgr.CaptureCheckpoint(slot_idx, seq_id, eff_tenant, cache_key, imgs, state, refresh);
}

}  // namespace crucible::ffi::deepseekv41
