// Model-neutral execution limits of the engine and the EXL3 Hadamard norm.
// Rank 0, no includes: any module may include it, kernel headers too.
//
// The state epoch headers (tools/state_epoch_sources.txt) spec_span.h, gdn_pend.h and cache_storage.h use kMaxRows, but
// their include lines are part of the epoch hash, so they stay as they are. Include this file before them until the
// next epoch change adds the line there.
#pragma once

namespace crucible {
inline constexpr int kMaxRows = 8;      // rows of one forward, one verify span and one expert job
inline constexpr int kMaxStreams = 16;  // concurrent serve slots / batch streams (decoupled from kMaxRows)
inline constexpr int kPackedRows = 32;  // rows of one packed multi-session verify pass
// Most rows in one bulk prefill launch. Every layer's GDN and QSA kernels still run in kPrefillCoreRows parts; the
// GEMMs (MoE experts, dense projections) see all rows of the launch, so each decoded expert weight serves more rows.
inline constexpr int kMaxPrefillLaunchRows = 32768;
inline constexpr float kHadNorm = 0.088388347648f;  // 1/sqrt(128), ExLlamaV3's constant
}  // namespace crucible
