// Resolution of CRUCIBLE_GDN_VERIFY, the smallest row count that runs GdnVerifyKernel: 0 (default) keeps GdnKernel,
// 1..8 run the verify core for forwards and packed passes of that many rows or more (gdn_verify.h).
// A pure function so a CPU test can check it (tests/gdn_verify_switch_test.cpp).
#pragma once
#include <cstring>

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

// The 16-slot qkv ring must preserve the 3 prior rows until all column blocks finish reading them.
inline constexpr int kGdnSplitMaxRows = 16 - 3;
inline constexpr bool GdnVerifySplitBoundsValid(unsigned spans, int max_span_r, int max_span_kr, bool has_xh_base) {
  return spans > 0 && spans <= static_cast<unsigned>(kMaxStreams) && max_span_r >= 1 && max_span_r <= kGdnSplitMaxRows &&
         max_span_kr >= max_span_r && max_span_kr <= 31 && (spans == 1 || has_xh_base);
}

// Each Qwen4 span already provides 32 independent heads. At 9..16 spans the extra
// column blocks and final reduction cost more than the parallelism saves.
inline constexpr bool PreferSplitGdnVerify(unsigned spans, int max_span_r, int max_span_kr) {
  constexpr unsigned kMaxSplitSpans = 8;
  return spans <= kMaxSplitSpans && max_span_r >= 2 &&
         GdnVerifySplitBoundsValid(spans, max_span_r, max_span_kr, true);
}
}  // namespace crucible
