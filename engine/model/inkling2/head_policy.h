#pragma once

#include "../../exl3/head_screen_policy.h"

namespace crucible::inkling2 {

// The graph key includes this mode. Never replay a sparse projection for a request that needs full logits.
enum class ForwardLogitsMode {
  kAllRows,
  kLastRowOnly,
  kSkipLogits,
  kScreenGreedy,
  kScreenSampled,
};

constexpr int ScreenBlocks(ForwardLogitsMode mode) {
  if (mode == ForwardLogitsMode::kScreenGreedy) return kHeadScreenTopBGreedy;
  if (mode == ForwardLogitsMode::kScreenSampled) return kHeadScreenTopBSampled;
  return 0;
}

inline ForwardLogitsMode DecodeHeadMode(const auto& opts, int rows, bool enabled) {
  if (!enabled || rows < 1 || rows > 8 || opts.Penalized()) return ForwardLogitsMode::kAllRows;
  if (opts.temperature == 0) return ForwardLogitsMode::kScreenGreedy;
  // Only the measured distribution can use a shortlist. In particular, nucleus-only sampling needs
  // the full normalization mass, even when it selects the same token on a finite test set.
  if (opts.temperature == 1 && opts.top_k >= 1 && opts.top_k <= 20 && opts.top_p == 0.95 && opts.min_p == 0) {
    return ForwardLogitsMode::kScreenSampled;
  }
  return ForwardLogitsMode::kAllRows;
}

}  // namespace crucible::inkling2
