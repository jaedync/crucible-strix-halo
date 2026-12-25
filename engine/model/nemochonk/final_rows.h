// SPDX-License-Identifier: Apache-2.0
// The rows of a prompt pass that the last recurrent and dense layers do not compute.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace crucible::nemochonk::final_rows {

enum class NativeGdpScan : uint8_t {
  kRing,
  kPanel,
  kParallelCompact,
  kParallelFp32,
  kPrefill,
};

// Select the recurrent scan kernel for native prefill. Compact (BF16) inputs must stay on a compact kernel so
// LaunchGdpParallel<true> rejects invalid row counts or separate-buffer I/O rather than reading BF16 as FP32.
// For FP32 inputs, separate-buffer I/O (io.key != nullptr, used for m <= 8) is accepted only by LaunchGdpPrefill;
// LaunchScanPanel and LaunchGdpParallel require packed I/O.
constexpr NativeGdpScan SelectNativeGdpScan(int m, bool separate_io, bool compact, int scan_tile = 8) noexcept {
  if (compact) {
    return (!separate_io && m > 0 && m % 128 == 0) ? NativeGdpScan::kRing : NativeGdpScan::kParallelCompact;
  }
  if (separate_io) return NativeGdpScan::kPrefill;
  if (m > 0 && m % 128 == 0) return NativeGdpScan::kPanel;
  if (m >= scan_tile) return NativeGdpScan::kParallelFp32;
  return NativeGdpScan::kPrefill;
}

// The leading rows of an m-row pass that can be skipped when only the last `read` rows have a reader. Whole 128-row
// panels keep each layout. At least `tile_min` rows stay, so each kernel choice and each bit of these rows is the same.
constexpr int Skipped(int m, int read, int tile_min) {
  constexpr int panel = 128;
  const int first = (m - std::max({read, panel, tile_min})) / panel * panel;
  return first >= m - first ? first : 0;  // The copies to the front must not overlap.
}

// The row of the pass that stands first in the input of a sublayer. Only the last sublayer runs without the skipped rows.
constexpr int First(size_t sublayer, size_t sublayers, int skipped) { return sublayer + 1 == sublayers ? skipped : 0; }

}  // namespace crucible::nemochonk::final_rows
