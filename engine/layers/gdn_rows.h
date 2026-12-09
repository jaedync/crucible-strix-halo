// The GDN core launch for a.R = 1..8 rows (decode, verify forwards and short
// prefill chunks). GdnRowsKernel, a multi-row variant behind
// the GDN rows switch, was bitwise equal but gave no measurable gain
// an earlier change deleted it (git history has it).
#pragma once

#include "gdn_verify.h"
#include "ops.h"

namespace crucible {

// GdnKernel with a pending-row stride of 16 rows per head: the sequences of an engine with a single-session verify
// span (CRUCIBLE_SPEC_SPAN, runtime/spec_span.h). The engine refuses CRUCIBLE_GDN_VERIFY with a span.
// Args: GdnSpanArgs (one sequence, grid 48) or GdnSpanPackedArgs (one grid row per span).
template <class Args>
inline void LaunchGdnSpan(const Args& a, dim3 grid, int state_cache, hipStream_t stream = 0, bool state_bf16 = false) {
  static_assert(kGdnPendRows<Args> == 2 * kMaxRows);
  if (state_bf16) {
    if (state_cache == 6) GdnKernel<4, true, Args, uint16_t><<<grid, 256, 0, stream>>>(a);
    else if (state_cache == 4) GdnKernel<4, false, Args, uint16_t><<<grid, 256, 0, stream>>>(a);
    else GdnKernel<0, false, Args, uint16_t><<<grid, 256, 0, stream>>>(a);
    return;
  }
  if (state_cache == 6) GdnKernel<4, true, Args><<<grid, 256, 0, stream>>>(a);
  else if (state_cache == 4) GdnKernel<4, false, Args><<<grid, 256, 0, stream>>>(a);
  else GdnKernel<0, false, Args><<<grid, 256, 0, stream>>>(a);
}

// state_cache as LayerGroups. pend_rows: the pending rows per head of the sequence (kMaxRows, or kPackedRows with a
// verify span). state_bf16: opt-in BF16 recurrent state storage (CRUCIBLE_GDN_STATE_BF16=1).
// CRUCIBLE_GDN_VERIFY=N runs GdnVerifyKernel (bitwise equal) at N or more rows.
inline void LaunchGdnCore(const GdnArgs& a, int state_cache, hipStream_t stream = 0, int pend_rows = kMaxRows,
                          bool state_bf16 = false) {
  if (pend_rows != kMaxRows) LaunchGdnSpan(GdnSpanArgs{a}, dim3(kGdnHeads), state_cache, stream, state_bf16);
  else if (!a.ab_delta && GdnVerifyOn(a.R)) LaunchGdnVerify(a, 1, state_cache, stream, state_bf16);
  else if (state_bf16) {
    if (state_cache == 6) GdnKernel<4, true, GdnArgs, uint16_t><<<kGdnHeads, 256, 0, stream>>>(a);
    else if (state_cache == 4) GdnKernel<4, false, GdnArgs, uint16_t><<<kGdnHeads, 256, 0, stream>>>(a);
    else GdnKernel<0, false, GdnArgs, uint16_t><<<kGdnHeads, 256, 0, stream>>>(a);
  } else if (state_cache == 6) GdnKernel<4, true><<<kGdnHeads, 256, 0, stream>>>(a);
  else if (state_cache == 4) GdnKernel<4><<<kGdnHeads, 256, 0, stream>>>(a);
  else GdnKernel<0><<<kGdnHeads, 256, 0, stream>>>(a);
}

}  // namespace crucible
