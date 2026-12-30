// Validate all temporal spans before any request changes its recurrent prefix.
#pragma once
#include <set>
#include <span>
#include <vector>
#include "../gfx1151/limits.h"
#include "../model/flashnext/geometry.h"
#include "retained_prefix.h"
#ifdef __HIPCC__
#include "constraint_head_gpu.h"
#endif
namespace crucible {
struct ConstraintRow;
struct VerifySpan {
  int stream;
  std::vector<int> tokens;
  int replay=0,commit=1;
  // Borrowed from the proposal until Accept. Empty for requests that need all logits.
  std::span<ConstraintRow> constraint{};
};
// The grouped kernel reads the caller's device stacks directly. The row table
// travels in the launch arguments, not in another device allocation.
struct MtpStackRows {
  const float* rows[kPackedRows]{};
  void Bind(int first, const float* stacks, int count) {
    for (int i = 0; i < count; ++i) rows[first + i] = stacks + size_t(i) * kWide;
  }
};

// Spans are ordered and nonempty, so each source is at or after its destination.
// Copy in ascending order on one stream to avoid a second stack buffer.
template <class Spans, class Copy>
void CompactMtpLastRows(const Spans& spans, Copy copy) {
  int dst = 0;
  for (const auto& span : spans) {
    const int src = span.row + span.rows - 1;
    if (dst != src) copy(dst, src);
    ++dst;
  }
}
struct SpecPrefix {
  size_t length;
  int capacity;
  RetainedPrefix retained;
};
inline std::string SpecSpansError(const std::vector<VerifySpan>& spans,const std::vector<SpecPrefix>& prefixes,
                                  int projection_limit,int temporal_limit,int vocabulary) {
  if (spans.empty() || projection_limit<1 || temporal_limit<1 || vocabulary<1) return "invalid verification limits";
  int total=0;
  std::set<int> used;
  for (const auto& span:spans) {
    if (span.stream<0 || size_t(span.stream)>=prefixes.size() || !used.insert(span.stream).second)
      return "verification streams must be valid and distinct";
    if (span.tokens.empty() || span.tokens.size()>size_t(temporal_limit) || span.tokens.size()>size_t(projection_limit-total))
      return "verification spans exceed the row limits";
    total+=int(span.tokens.size());
    for (int token:span.tokens) if (token<0 || token>=vocabulary) return "verification token is out of range";
    const auto& source=prefixes[span.stream];
    if (source.capacity<=0 || source.length>size_t(source.capacity) || span.tokens.size()>size_t(source.capacity)-source.length)
      return "verification span exceeds its request context";
    auto retained=source.retained;
    if (const auto error=retained.Forward(int(span.tokens.size()),span.replay,span.commit); !error.empty()) return error;
  }
  return "";
}
} // namespace crucible
