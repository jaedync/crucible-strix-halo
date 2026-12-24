// Context-aware contended prefill chunking and interleave cadence.
// Applied only while another slot is decoding. Solo prefill keeps the full grid.
// CPU-visible: NemoChonk session/serve and the host tests share these rules.
#pragma once
#include <cstdint>

namespace crucible {

// Below this prefix length, contended chunks and --prefill-interleave keep their current values.
inline constexpr int kPrefillAdaptStart = 100000;
// Layer-boundary interleave needs at least 256 rows; 512 also stays above the default
// --interleave-min-rows 300 and on the 16-row NemoChonk grid.
inline constexpr int kPrefillAdaptFloorRows = 512;
inline constexpr int kPrefillAdaptGrid = 16;
// Tightest automatic interval. --prefill-interleave 1 stays 1.
inline constexpr int kPrefillAdaptMinEvery = 2;

// Contended layer-interleave chunk rows. `base` is the advertised pass_rows (2048 on Nano).
// Exact mode and already-small grids keep `base`. `context_pos` is the prefix length at the
// start of the chunk, so the cheap early rows of a long prompt keep the short-context grid.
inline constexpr int AdaptiveContendedPrefillRows(int base, int context_pos) {
  if (base <= kPrefillAdaptFloorRows || context_pos < kPrefillAdaptStart) return base;
  int rows = int(int64_t(base) * kPrefillAdaptStart / context_pos);
  if (rows > base) rows = base;
  if (rows < kPrefillAdaptFloorRows) rows = kPrefillAdaptFloorRows;
  rows = rows / kPrefillAdaptGrid * kPrefillAdaptGrid;
  if (rows < kPrefillAdaptFloorRows) rows = kPrefillAdaptFloorRows;
  return rows;
}

// Tighten --prefill-interleave as the prefix grows. Never coarser than `base`.
// base 0 stays 0. base 1 stays 1.
inline constexpr int AdaptivePrefillInterleave(int base, int context_pos) {
  if (base <= 1 || context_pos < kPrefillAdaptStart) return base;
  int every = int(int64_t(base) * kPrefillAdaptStart / context_pos);
  if (every > base) every = base;
  if (every < kPrefillAdaptMinEvery) every = kPrefillAdaptMinEvery;
  return every;
}

// Event queues must hold the tightest interval the adapter may emit.
inline constexpr int PrefillInterleaveCapacityEvery(int base) {
  if (base <= 0) return 0;
  if (base == 1) return 1;
  return kPrefillAdaptMinEvery < base ? kPrefillAdaptMinEvery : base;
}

}  // namespace crucible
