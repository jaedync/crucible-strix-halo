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
// For FP32 inputs, separate-buffer I/O (io.key != nullptr, used for m <= 4) is accepted only by LaunchGdpPrefill;
// LaunchScanRing and LaunchScanPanel handle packed I/O for any positive row count (including 1..7 mid-pass tails).
constexpr NativeGdpScan SelectNativeGdpScan(int m, bool separate_io, bool compact, int scan_tile = 8) noexcept {
  (void)scan_tile;
  if (compact) {
    return (!separate_io && m > 0) ? NativeGdpScan::kRing : NativeGdpScan::kParallelCompact;
  }
  if (separate_io) return NativeGdpScan::kPrefill;
  if (m > 0) return NativeGdpScan::kPanel;
  return NativeGdpScan::kPrefill;
}

// Native prefill panel fusions apply to any m >= tile_min (not only multiples of 128).
constexpr bool UseNativePanelPath(int m, int tile_min) noexcept { return m >= tile_min; }

// Guard NativeWide GDP panel output so non-native Recurrent (which only reads panels when use_panels is true)
// never receives transposed BF16 panel bytes for m = 65..127 (for example in native_prefill=mx8 mode).
constexpr bool UseGdpWidePanel(int m, bool bf16_ok, bool panel_ok, bool use_native_bf16, bool use_panels) noexcept {
  return (bf16_ok && panel_ok && (use_native_bf16 || use_panels)) || (m > 0 && m % 128 == 0);
}

inline constexpr int kHuffmanBriefMax = 64;
inline constexpr int kNativeQ5BriefMax = 64;

// Single-pass fused Huffman-to-WMMA short-prompt path avoids expanding full BF16 weights into DRAM for m = 5..64.
constexpr bool UseHuffmanBrief(int m, int brief_max = kHuffmanBriefMax) noexcept {
  return m > 4 && m <= std::min(kHuffmanBriefMax, brief_max);
}

// Default Q5/Q4/Q6 GDP mode routes un-paneled short passes through brief::LaunchDense (separate IO,
// zero DRAM weight expansion) up to min(dense_max, tile_min - 1) = 64 rows.
constexpr bool UseNativeQ5Brief(int m, bool input_panel, int skipped, int tile_min,
                                int dense_max = kNativeQ5BriefMax) noexcept {
  if (m <= 0 || input_panel || skipped != 0) return false;
  if (m <= 8) return true;
  return m <= std::min(dense_max, tile_min - 1);
}

// Direct FP8 windowed selection runs in AttendNative whenever scratch is present and context exceeds one window.
constexpr bool UseAttendNativeWide(bool has_scratch, int context, int window = 16384) noexcept {
  return has_scratch && window > 0 && context > window;
}

// Direct FP8 windowed selection runs in Cache::Attend for non-draft panel passes once pos reaches one window.
constexpr bool UseAttendWide(bool panel, bool draft, bool has_scratch, int pos, int context,
                             int window = 16384) noexcept {
  return panel && !draft && has_scratch && window > 0 && pos >= window && context > window;
}

// Fuse a trailing 64-token page-grid checkpoint inside one prefill pass when grid lies strictly inside
// (span_start, span_end) and leaves fewer than page_tokens tail rows. Returns the 1-based row count
// at which to snapshot GDP state and anchor, or 0 if not fusible.
constexpr int MidPassGridCut(int span_start, int span_end, int grid, bool can_fuse, int page_tokens = 64) noexcept {
  if (!can_fuse || grid <= span_start || grid >= span_end) return 0;
  return (span_end - grid) < page_tokens ? (grid - span_start) : 0;
}

// The leading rows of an m-row pass that can be skipped when only the last `read` rows have a reader. Whole 128-row
// panels keep each layout. At least `tile_min` rows stay, so each kernel choice and each bit of these rows is the same.
// When mid_ckpt_row is in (0, m), row mid_ckpt_row - 1 also has a reader (the mid-pass checkpoint anchor).
constexpr int Skipped(int m, int read, int tile_min, int mid_ckpt_row = 0) {
  constexpr int panel = 128;
  const int need = (mid_ckpt_row > 0 && mid_ckpt_row < m) ? std::max(read, m - mid_ckpt_row + 1) : read;
  const int first = (m - std::max({need, panel, tile_min})) / panel * panel;
  return first >= m - first ? first : 0;  // The copies to the front must not overlap.
}

// The row of the pass that stands first in the input of a sublayer. Only the last sublayer runs without the skipped rows.
constexpr int First(size_t sublayer, size_t sublayers, int skipped) { return sublayer + 1 == sublayers ? skipped : 0; }

}  // namespace crucible::nemochonk::final_rows
