// Dispatch uses the pass size, not the length of the entire prompt. Exact mode
// keeps the row order of single-token decode, including during verification.
#pragma once

#include <algorithm>
#include <stdexcept>

#include "../../layers/engram_prefetch.h"
#include "../../layers/numerics.h"
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include "../../runtime/fatal.h"
#endif
#include "../../runtime/pass_wait.h"
#include "geometry.h"

namespace crucible::hy4flash {

inline constexpr int kHy4EngramWorkers = kEngramHeads;
inline constexpr int kHy4IndexWindow = 16384, kHy4IndexSplits = 40;
inline constexpr int kHy4FlashMinRows = 64;
// The fused up projection converts its SwiGLU product to FP16 in one rounding
// from this pass size on. Shorter passes round to FP32 first, like the
// separate pack kernel, so their results do not depend on the fusion.
inline constexpr int kHy4SingleRoundRows = 1024;

struct Hy4Numerics {
  bool exact_mode, head_screen, draft_confidence, mid_prompt_checkpoints;
};

inline Hy4Numerics Hy4NumericsFromEnv() {
  const bool exact = NumericsExact();
  return {exact, HeadScreenFromEnv(), !exact, !exact};
}

struct Hy4ScreenRequest {
  int top_k = 1, rows = 1, head_k = 6, front_s = 1;
  bool enabled = true, exact_mode = false;
  bool grammar = false, logprobs = false, lora = false, logit_correction = false;
};

constexpr int ScreenBlocks(const Hy4ScreenRequest& r) {
  if (!r.enabled || r.exact_mode || r.grammar || r.logprobs || r.lora || r.logit_correction ||
      r.top_k <= 0 || r.top_k > kHeadScreenMaxShortlistK || r.rows <= 0 || r.rows > kHeadScreenMaxRows ||
      !HeadScreenSupportsLinear(kHidden, kVocab, r.head_k, r.front_s)) return 0;
  return r.top_k == 1 ? kHeadScreenTopBGreedy : kHeadScreenTopBSampled;
}

constexpr int PrefillChunk(int remaining, int capacity = kMaxPrefillRows) {
  if (remaining < 0 || capacity <= 0 || capacity > kMaxPrefillRows)
    throw std::invalid_argument("Hy4.1: invalid prefill capacity");
  return std::min(remaining, capacity);
}

// After the first window, each 16-row query tile starts with 511
// preceding keys. Pad its last 32-key read to an expansion block.
constexpr int Hy4SwaTailKeys(int rows) {
  // A single row-major slab avoids a second expansion for short passes.
  if (rows <= kIdxTokens - kSwaWindow) return 0;
  const int last = (rows - 1) / 16 * 16;
  return (last + 32 + 63) / 64 * 64;
}

struct Hy4PrefillPolicy {
  bool pass_wait;
  int engram_ahead, route_height, ihc_splits;
  bool packed_moe, expanded_flash, fast_index;
};

constexpr Hy4PrefillPolicy PlanPrefill(int rows, int context, bool sparse, bool exact, bool cap_vgpr = false) {
  if (rows < 1 || rows > kMaxPrefillRows || context <= 0 || context > kMaxContext)
    throw std::invalid_argument("Hy4.1: invalid pass dimensions");
  const bool packed = !exact && rows >= kHy4FlashMinRows;
  return {rows >= runtime::kLongPassMinRows,
          engram::IssueHints(engram::PassKind::kPrefill, rows) ? engram::kAheadPerWorker * kHy4EngramWorkers : 0,
          rows < kHy4FlashMinRows ? kVerifyRows : cap_vgpr ? 96 : 128,
          exact || rows >= kHy4FlashMinRows ? 1 : 4,
          packed, packed && (!sparse || context <= kIdxTokens), !exact};
}

}  // namespace crucible::hy4flash
