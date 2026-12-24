// CPU checks of the single-session verify span (spec_span.h): the CRUCIBLE_SPEC_SPAN
// resolution, the GDN pending-row stride, the request depth map and the side rows of the PLE ring.
#include "../engine/gfx1151/limits.h"
#include "../engine/runtime/spec_span.h"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

using namespace crucible;

// Rows 0..7 of every head keep the place that the kernels without a span use, and all 16 rows have places of their own.
static void CheckPendLayout() {
  for (const int heads : {32, 48}) {
    std::vector<bool> used(size_t(heads * kSpecSpanPendRows));
    for (int h = 0; h < heads; ++h)
      for (int i = 0; i < kSpecSpanPendRows; ++i) {
        const size_t at = SpanPendRow(heads, h, i);
        if (i < kMaxRows) assert(at == size_t(h * kMaxRows + i));
        else assert(at >= size_t(heads * kMaxRows));
        assert(at < used.size() && !used[at]);
        used[at] = true;
      }
  }
  for (int rows = 1; rows <= kSpecSpanMax; ++rows)
    for (int replay = 0; replay < kSpecSpanMax; ++replay) {
      // A pass that is not wide writes rows - commit rows and reads `replay` rows, all of the first part.
      if (!WidePend(rows, replay)) assert(rows <= kMaxRows && replay < kMaxRows);
      else assert(rows > kMaxRows || replay >= kMaxRows);
    }
}

static void CheckCopySpan() {
  // Only the API maximum widens, and only with a span.
  for (int depth = 0; depth <= 7; ++depth) {
    CopySpan off(depth, 8);
    for (int i = 0; i < 4; ++i) off.Observe(off.Depth(), off.Depth());
    assert(off.Depth() == depth);
    CopySpan on(depth, 16);
    for (int i = 0; i < 4; ++i) on.Observe(on.Depth(), on.Depth());
    assert(on.Depth() == (depth == 7 ? 15 : depth));
  }
  CopySpan c(7, 16);
  assert(c.Depth() == 7);
  c.Observe(7, 7);
  assert(c.Depth() > 7 && c.Depth() <= 15);
  c.Observe(c.Depth(), c.Depth() - 1);
  assert(c.Depth() == 7);  // one miss ends the wide passes
  c.Observe(3, 3);
  assert(c.Depth() == 7);  // a copy that a cap cut short does not widen the next one
  // JSON keys repeat about 8 to 13 tokens. A wide copy that keeps no more than a normal one makes the next one wait
  // for twice as many copied tokens, up to four copies. A full wide copy ends the wait.
  CopySpan j(7, 16);
  for (const int copies : {1, 2, 4, 4}) {
    for (int i = 1; i < copies; ++i) { j.Observe(7, 7); assert(j.Depth() == 7); }
    j.Observe(7, 7);
    assert(j.Depth() == 11);
    j.Observe(11, copies == 2 ? 7 : 2);
    assert(j.Depth() == 7);
  }
  for (int i = 0; i < 4; ++i) j.Observe(7, 7);
  j.Observe(11, 11);
  assert(j.Depth() == 15);
  j.Observe(15, 9);  // better than a normal copy: the next wide copy waits for one copy only
  j.Observe(7, 7);
  assert(j.Depth() == 11);
  // The lookup threshold judges a wide copy by its first rows, as it judges a normal copy.
  struct { int proposed = 0, accepted = 0; void ObserveCopy(int p, int a) { proposed = p; accepted = a; } } history;
  j.Observe(history, 11, 5);
  assert(history.proposed == 7 && history.accepted == 5 && j.Depth() == 7);
  j.Observe(history, 4, 1);
  assert(history.proposed == 4 && history.accepted == 1);
  // Every event order: the depth stays in [7, span - 1], a miss gives 7, and only a full copy raises it.
  unsigned seed = 1;
  const auto next = [&](int n) { seed = seed * 1664525u + 1013904223u; return int((seed >> 16) % unsigned(n)); };
  for (int span = 9; span <= 16; ++span) {
    CopySpan s(7, span);
    for (int step = 0; step < 20000; ++step) {
      const int before = s.Depth(), proposed = 1 + next(before), accepted = next(3) ? proposed : next(proposed + 1);
      s.Observe(proposed, accepted);
      assert(s.Depth() >= 7 && s.Depth() <= span - 1);
      if (accepted < proposed) assert(s.Depth() == 7);
      else if (proposed < before) assert(s.Depth() == before);
      else assert(s.Depth() >= before);
      // From every state, four full copies are enough to widen.
      CopySpan again = s;
      for (int i = 0; i < 4; ++i) again.Observe(again.Depth(), again.Depth());
      assert(again.Depth() > 7);
    }
  }
}

int main() {
  static_assert(kMaxRows == 8 && kSpecSpanMax == 16 && kSpecSpanMax <= kPackedRows);
  // Unset and empty give the default span; "8" turns the span off; 9..16 select a span; any other text is an error.
  static_assert(kSpecSpanDefault == 16);
  assert(ResolveSpecSpan(nullptr) == kSpecSpanDefault);
  assert(ResolveSpecSpan("") == kSpecSpanDefault);
  assert(ResolveSpecSpan("8") == kMaxRows);
  for (int n = 9; n <= 16; ++n) assert(ResolveSpecSpan(std::to_string(n).c_str()) == n);
  for (const char* bad : {"0", "1", "7", "17", "24", "-9", "+9", " 9", "9 ", "09", "9x", "on", "1.0"})
    assert(ResolveSpecSpan(bad) == -1);
  // The GDN pending rows of one head: 8 on the trunk path (the default stride), 16 with a span.
  assert(SpecPendRows(8) == 8);
  for (int n = 9; n <= kSpecSpanMax; ++n) assert(SpecPendRows(n) == 16 && SpecPendRows(n) >= n - 1);
  CheckPendLayout();
  CheckCopySpan();
  // A request at the API maximum (7) drafts up to span - 1; a smaller spec stays as it is; span 8 changes nothing.
  for (int spec = 0; spec <= 7; ++spec) assert(SpanDraftDepth(spec, 8) == spec);
  assert(SpanDraftDepth(7, 16) == 15 && SpanDraftDepth(7, 13) == 12 && SpanDraftDepth(7, 9) == 8);
  assert(SpanDraftDepth(6, 16) == 6 && SpanDraftDepth(0, 16) == 0 && SpanDraftDepth(1, 16) == 1);
  // A span of span rows fits; one row more does not. Several spans keep the packed limit of kMaxRows each.
  assert(SpanRowsFit(1, 16, 1) && SpanRowsFit(16, 16, 1) && !SpanRowsFit(17, 16, 1));
  assert(SpanRowsFit(8, 16, 2) && !SpanRowsFit(9, 16, 2) && !SpanRowsFit(9, 8, 1));
  // PLE side rows: rows 0..7 of a span write the 16-slot ring; rows from 8 on go to the side buffer until the
  // host keeps them, so a rejected row never overwrites one of the nine old rows the next forward reads.
  assert(!PleSideRow(0) && !PleSideRow(7) && PleSideRow(8) && PleSideRow(12));
  // Rows to copy from the side buffer into the ring when the sequence keeps `kept` rows of a span of `rows`.
  assert(PleSideKeep(13, 1) == 0 && PleSideKeep(13, 8) == 0 && PleSideKeep(13, 9) == 1);
  assert(PleSideKeep(13, 13) == 5 && PleSideKeep(9, 9) == 1 && PleSideKeep(8, 8) == 0);
  // Pending MTP pairs past `keep` go to the MTP in passes of at most kMaxRows rows, oldest first (BatchSpecDecoder::Trim).
  assert(SpanTrimPasses(8, 8).empty() && SpanTrimPasses(1, 8).empty() && SpanTrimPasses(13, 13).empty());
  assert(SpanTrimPasses(9, 1) == std::vector<int>{8});    // the trunk Flush: nine pairs, eight flushed
  assert(SpanTrimPasses(13, 8) == std::vector<int>{5});   // a 13-row span: five pairs before drafting
  assert(SpanTrimPasses(14, 6) == std::vector<int>{8});   // Flush after a packed row: 14 pairs, 6 kept
  assert((SpanTrimPasses(17, 1) == std::vector<int>{8, 8}));
  assert(SpanTrimPasses(3, 0).empty());                   // keep 0 is not a valid request
  // GDN qkv & QSA raw-key side rows: rows 0..12 write the 16-slot rings; rows 13..15 go to side buffers until kept.
  assert(!GdnSideRow(0) && !GdnSideRow(12) && GdnSideRow(13) && GdnSideRow(15));
  assert(GdnSideKeep(16, 1) == 0 && GdnSideKeep(16, 13) == 0 && GdnSideKeep(16, 14) == 1 && GdnSideKeep(16, 16) == 3);
  assert(!QsaRawSideRow(0) && !QsaRawSideRow(12) && QsaRawSideRow(13) && QsaRawSideRow(15));
  assert(QsaRawSideKeep(16, 1) == 0 && QsaRawSideKeep(16, 13) == 0 && QsaRawSideKeep(16, 14) == 1 && QsaRawSideKeep(16, 16) == 3);
  static_assert(kGdnRingSafeRows + 3 <= 16 && kQsaRawRingSafeRows + 3 <= 16,
                "the 16-slot GDN qkv and QSA raw rings keep 3 old rows");
  std::cout << "spec_span_test: ok\n";
  return 0;
}
