// The layout of the pending GDN rows of a sequence (SequenceState::gpend) in an engine with a verify span
// (CRUCIBLE_SPEC_SPAN, runtime/spec_span.h). Host only, so a CPU test checks it (tests/spec_span_test.cpp).
#pragma once
#include <cstddef>

#include "../model/flashnext/geometry.h"

namespace crucible {
// The place of pending row `row` of head `head`, in rows. Rows 0..7 of all heads come first, at the place that they
// have without a span, and rows 8..15 follow. So a pass that writes and reads at most eight pending rows runs the
// kernels of an engine without a span; only a pass with more rows (WidePend) needs the kernels that know both parts.
inline constexpr size_t SpanPendRow(int heads, int head, int row) {
  return size_t(row / kMaxRows) * size_t(heads * kMaxRows) + size_t(head * kMaxRows + row % kMaxRows);
}
inline constexpr bool WidePend(int rows, int replay) { return rows > kMaxRows || replay >= kMaxRows; }
}  // namespace crucible
