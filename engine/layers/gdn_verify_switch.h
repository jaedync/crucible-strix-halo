// Resolution of CRUCIBLE_GDN_VERIFY, the smallest row count that runs GdnVerifyKernel: 0 (default) keeps GdnKernel,
// 1..8 run the verify core for forwards and packed passes of that many rows or more (gdn_verify.h).
// A pure function so a CPU test can check it (tests/gdn_verify_switch_test.cpp).
#pragma once
#include <cstring>

#include "../gfx1151/limits.h"
#include "../model/flashnext/geometry.h"

namespace crucible {
inline constexpr int kGdnVerifyOff = 0;
inline constexpr int kGdnVerifyMaxRows = 8;  // gdn_verify.h static_asserts that this is kMaxRows

// nullptr (unset) and "" give off; "0".."8" give their value; any other text gives -1 (the caller stops).
inline int ResolveGdnVerify(const char* v) {
  if (!v || !*v) return kGdnVerifyOff;
  if (std::strlen(v) == 1 && v[0] >= '0' && v[0] <= '0' + kGdnVerifyMaxRows) return v[0] - '0';
  return -1;
}

// min_rows is the resolved value. A forward of `rows` rows runs GdnVerifyKernel when it reaches the threshold.
inline constexpr bool GdnVerifyUses(int min_rows, int rows) { return min_rows > 0 && rows >= min_rows; }

// The 16-slot qkv ring preserves 3 prior rows; rows 13..15 of a solo verify span write to hist_side.
inline constexpr int kGdnSplitMaxRows = 16;
inline constexpr bool GdnVerifySplitBoundsValid(unsigned spans, int max_span_r, int max_span_kr, bool has_xh_base) {
  return spans > 0 && spans <= static_cast<unsigned>(kMaxStreams) && max_span_r >= 1 && max_span_r <= kGdnSplitMaxRows &&
         max_span_kr >= max_span_r && max_span_kr <= 31 && (spans == 1 || has_xh_base);
}

// Each Flash-Next span already supplies 48 heads (48 > 40 CUs, and 4x split = 192 blocks
// exceeds the 160-block LDS wave cap on gfx1151). Keep unsplit BF16 GdnVerifyKernel on
// 48-head Flash-Next; keep split verify up to eight spans on 32-head Qwen4.
inline constexpr bool PreferSplitGdnVerify(unsigned spans, int max_span_r, int max_span_kr) {
  constexpr unsigned kMaxSplitSpans = kGdnHeads <= 32 ? 8u : 0u;
  return spans <= kMaxSplitSpans && max_span_r >= 2 &&
         GdnVerifySplitBoundsValid(spans, max_span_r, max_span_kr, true);
}
}  // namespace crucible
