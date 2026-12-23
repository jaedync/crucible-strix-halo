// Single-session verify span. One session verifies up to CRUCIBLE_SPEC_SPAN rows in one pass (unset: 16; 8: the
// kMaxRows limit of a packed span). Exact: only the verify width changes, and every row's result is the row's own
// (tests/spec_span_parity_gpu_test.hip compares all logits). The pure rules are here so a CPU test checks them
// (tests/spec_span_test.cpp).
//
// Only copied history tokens (prompt lookup) use rows past kMaxRows, and only while they are accepted (CopySpan): a
// neural chain that long costs more draft passes than it saves, and a wide pass with an early miss costs more than
// the pass that it replaces.
//
// Why 16: the PLE ring reads 9 old rows, so rows from 8 on of a span go to ple_side_ and enter the ring only
// when the host keeps them (Engine::Truncate / SettlePleSide). The GDN qkv ring and the QSA raw-key ring have
// 16 slots and the next forward reads 3 old rows, so rows from 13 on go to gdn_side_ / qsa_raw_side_ and enter
// their rings on settlement as well. Past 16 hits GdnVerifySplitKernel's 32 KiB LDS and kHeadScreenMaxRows=16.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../layers/gdn_pend.h"
#include "../model/flashnext/geometry.h"
#include "../switches.h"
#include "fatal.h"

namespace crucible {
inline constexpr int kSpecSpanMax = 16;
inline constexpr int kSpecSpanPendRows = 2 * kMaxRows;  // 16 pending GDN rows per head for solo verify spans
inline constexpr int kSpecSpanDefault = kSpecSpanMax;
inline constexpr int kPleSideRows = kSpecSpanMax - kMaxRows;  // span rows past the PLE ring's safe 8
inline constexpr int kGdnRingSafeRows = 13;  // 16-slot GDN qkv ring keeps 3 old rows
inline constexpr int kGdnSideRows = kSpecSpanMax - kGdnRingSafeRows;  // 3 side rows for spans 14..16
inline constexpr int kQsaRawRingSafeRows = 13;  // 16-slot QSA raw-key ring keeps 3 old rows
inline constexpr int kQsaRawSideRows = kSpecSpanMax - kQsaRawRingSafeRows;  // 3 side rows for spans 14..16

// nullptr and "": the default. "8": off. "9".."16": that span. Anything else: -1 (the caller stops).
inline int ResolveSpecSpan(const char* v) {
  if (!v || !*v) return kSpecSpanDefault;
  const std::string s(v);
  for (int n = kMaxRows; n <= kSpecSpanMax; ++n)
    if (s == std::to_string(n)) return n;
  return -1;
}
// Pending GDN rows per head that SequenceState::gpend holds.
inline constexpr int SpecPendRows(int span) { return span > kMaxRows ? kSpecSpanPendRows : kMaxRows; }
// The deepest draft of a request: the API maximum (7) means "as deep as the span allows".
inline constexpr int SpanDraftDepth(int spec, int span) { return span > kMaxRows && spec == kMaxRows - 1 ? span - 1 : spec; }
// The copy depth of one request. It starts at the request's depth, rises after each fully accepted copy up to what the
// span allows, and falls back at the first miss, so text without long copies never runs a wide pass. A wide copy that
// keeps no more tokens than a normal one doubles the copied tokens that the next one needs (four copies at most):
// in JSON, a repeated key pattern ends soon after one full copy each time.
class CopySpan {
 public:
  constexpr CopySpan() = default;
  constexpr CopySpan(int depth, int span) : base_(depth), top_(SpanDraftDepth(depth, span)), depth_(depth) {}
  constexpr int Depth() const { return depth_; }
  constexpr void Observe(int proposed, int accepted) {
    const bool wide = proposed > base_;
    if (accepted < proposed) {
      if (wide && accepted <= base_) need_ = need_ * 2 < kMostCopies * base_ ? need_ * 2 : kMostCopies * base_;
      else if (wide) need_ = base_;
      depth_ = base_;
      copied_ = 0;
      return;
    }
    if (wide) need_ = base_;
    copied_ = copied_ + accepted < kMostCopies * base_ ? copied_ + accepted : kMostCopies * base_;
    // A copy that a cap, a stop token or the history end cut short says nothing about the rows past it.
    if (proposed >= depth_ && copied_ >= need_) depth_ = depth_ + kStep < top_ ? depth_ + kStep : top_;
  }
  // The lookup threshold falls and rises on the accepted half of a copy. It gets the rows of a normal copy only: 5 of
  // 11 tokens is as good a match as 5 of 7.
  template <class History>
  constexpr void Observe(History& history, int proposed, int accepted) {
    history.ObserveCopy(proposed < base_ ? proposed : base_, accepted < base_ ? accepted : base_);
    Observe(proposed, accepted);
  }

 private:
  static constexpr int kStep = kMaxRows / 2;
  static constexpr int kMostCopies = 4;
  int base_ = 0, top_ = 0, depth_ = 0;
  int need_ = base_, copied_ = 0;  // copied tokens in a row: needed for a wider copy, and seen
};
// One verify pass: a lone span may hold `span` rows; spans of a packed pass keep kMaxRows each.
inline constexpr bool SpanRowsFit(int rows, int span, int spans) { return rows <= (spans == 1 ? span : kMaxRows); }
// PLE ring: row r of a span goes to the side buffer when r >= kMaxRows.
inline constexpr bool PleSideRow(int row) { return row >= kMaxRows; }
// Side rows to copy into the ring when `kept` rows of a span of `rows` stay in the history.
inline constexpr int PleSideKeep(int rows, int kept) {
  const int k = kept < rows ? kept : rows;
  return k > kMaxRows ? k - kMaxRows : 0;
}
inline constexpr bool GdnSideRow(int row) { return row >= kGdnRingSafeRows; }
inline constexpr int GdnSideKeep(int rows, int kept) {
  const int k = kept < rows ? kept : rows;
  return k > kGdnRingSafeRows ? k - kGdnRingSafeRows : 0;
}
inline constexpr bool QsaRawSideRow(int row) { return row >= kQsaRawRingSafeRows; }
inline constexpr int QsaRawSideKeep(int rows, int kept) {
  const int k = kept < rows ? kept : rows;
  return k > kQsaRawRingSafeRows ? k - kQsaRawRingSafeRows : 0;
}
// MTP passes (rows each, oldest pairs first) that leave at most `keep` of `pending` pairs (keep >= 1). The MTP takes
// kMaxRows rows per call.
inline std::vector<int> SpanTrimPasses(int pending, int keep) {
  std::vector<int> passes;
  if (keep < 1) return passes;
  for (int left = pending; left > keep;) {
    const int n = left - keep < kMaxRows ? left - keep : kMaxRows;
    passes.push_back(n);
    left -= n;
  }
  return passes;
}
// The process setting: read once at the first call (the engine reads it at start), so a bad value stops there.
inline int SpecSpanRows() {
  static const int v = [] {
    const int n = ResolveSpecSpan(SwitchText("CRUCIBLE_SPEC_SPAN"));
    if (n < 0) {
      crucible::SwitchFatal(crucible::FatalText("CRUCIBLE_SPEC_SPAN must be %d..%d", kMaxRows, kSpecSpanMax));
    }
    return n;
  }();
  return v;
}
inline bool SpecSpanOn() { return SpecSpanRows() > kMaxRows; }
// Rows of a DFlash2 draft block and its verify pass: wider than kMaxRows only when the switch names a span.
inline int NeuralSpanRows(int span) {
  static const bool named = [] { const char* v = SwitchText("CRUCIBLE_SPEC_SPAN"); return v && *v; }();
  return named ? span : kMaxRows;
}
}  // namespace crucible
