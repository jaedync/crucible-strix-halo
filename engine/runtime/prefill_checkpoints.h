// Shared pure-host prefill checkpoint planning for all four unified paged-KV families
// (NemoChonk, Qwen4/Flash-Next, GLM-5.3, DeepSeek-V4.1). Zero HIP dependencies.
#pragma once

#include "../exl3/safetensors.h"
#include "kv_page_pool.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible {

inline constexpr size_t kPrefillCheckpointGrid = kKvPageTokens;
inline constexpr size_t kMaxCacheBreakpoints = 16;
inline constexpr int kMaxPrefillCheckpointInterval = 1048576;

inline bool ValidatePrefillCheckpointInterval(int interval) noexcept {
  return interval == 0 ||
         (interval > 0 && interval <= kMaxPrefillCheckpointInterval &&
          (interval % static_cast<int>(kPrefillCheckpointGrid)) == 0);
}

inline void CheckPrefillCheckpointInterval(int interval, bool exact_mode = false) {
  if (!ValidatePrefillCheckpointInterval(interval)) {
    throw std::invalid_argument("--prefill-checkpoint-interval must be 0 or a positive multiple of 64 (up to 1048576)");
  }
  if (interval > 0 && exact_mode) {
    throw std::invalid_argument("--prefill-checkpoint-interval cannot be enabled under CRUCIBLE_EXACT=1");
  }
}

// Snaps `pos` down to the 64-token page grid, clamps out of multimodal image spans `[offset, end)`,
// respects `[min_pos, max_pos]`, and leaves strictly more than `min_tail_rows` tokens before
// `prompt_len` when `min_tail_rows > 0` (e.g. kMaxRows = 8 on Qwen4/Flash-Next). Returns 0 if no
// safe grid position exists.
inline size_t AlignSafeCheckpointPos(size_t pos, size_t min_pos, size_t max_pos,
                                     std::span<const ImageSpanDesc> images = {},
                                     size_t prompt_len = 0, size_t min_tail_rows = 0) noexcept {
  size_t upper = max_pos;
  if (prompt_len > 0) {
    if (min_tail_rows > 0) {
      if (prompt_len <= min_tail_rows || prompt_len - min_tail_rows <= 1) return 0;
      upper = std::min(upper, prompt_len - min_tail_rows - 1);
    } else {
      upper = std::min(upper, prompt_len);
    }
  }
  if (upper < kPrefillCheckpointGrid || min_pos > upper) return 0;

  size_t aligned = (std::min(pos, upper) / kPrefillCheckpointGrid) * kPrefillCheckpointGrid;
  bool moved = true;
  while (moved && aligned > 0) {
    moved = false;
    for (const auto& img : images) {
      if (img.offset < 0 || img.end <= img.offset) continue;
      const size_t start = static_cast<size_t>(img.offset);
      const size_t end = static_cast<size_t>(img.end);
      if (start < aligned && aligned < end) {
        aligned = (start / kPrefillCheckpointGrid) * kPrefillCheckpointGrid;
        moved = true;
        break;
      }
    }
  }
  if (aligned == 0 || aligned < min_pos || aligned > upper) return 0;
  return aligned;
}

struct PrefillCheckpointPlan {
  size_t range_start = 0;       // Exclusive lower bound (prefill cursor).
  size_t range_end = 0;         // Upper bound of current prefill chunk.
  size_t prompt_len = 0;        // Total prompt length.
  int shared_prefix_tokens = 0; // Optional shared-prefix hint (0 = none).
  size_t shared_min_tokens = kPrefillCheckpointGrid;
  std::span<const int> cache_breakpoints;
  int periodic_interval = 0;    // --prefill-checkpoint-interval (0 = off, else positive multiple of 64).
  std::span<const ImageSpanDesc> images;
  size_t min_tail_rows = 0;     // Qwen4/Flash-Next: kMaxRows (8), requiring prompt_len - cut > min_tail_rows.
  bool exact_mode = false;      // CRUCIBLE_EXACT=1 forces an empty schedule.
  std::string_view cache_control = "auto";  // "bypass" forces an empty schedule.
  bool allow_range_end = false; // false => strictly inside (range_start, range_end); true => (range_start, range_end].
};

// Merges shared_prefix_tokens, explicit cache_breakpoints (capped at kMaxCacheBreakpoints), and
// periodic_interval multiples into a sorted, deduplicated, image-safe list of 64-token grid cuts
// strictly before `prompt_len` and inside the current prefill chunk window.
inline std::vector<size_t> CollectPrefillCheckpoints(const PrefillCheckpointPlan& plan) {
  if (plan.exact_mode || plan.cache_control == "bypass") return {};
  if (plan.prompt_len <= kPrefillCheckpointGrid || plan.range_end <= plan.range_start) return {};

  const size_t prompt_limit = plan.min_tail_rows > 0
      ? ((plan.prompt_len > plan.min_tail_rows && plan.prompt_len - plan.min_tail_rows > 1)
             ? plan.prompt_len - plan.min_tail_rows - 1
             : 0)
      : (plan.prompt_len - 1);
  if (prompt_limit < kPrefillCheckpointGrid) return {};

  const size_t raw_window_max = plan.allow_range_end
      ? std::min(plan.range_end, prompt_limit)
      : std::min(plan.range_end > 0 ? plan.range_end - 1 : 0, prompt_limit);
  const size_t window_min = std::max(plan.range_start + 1, kPrefillCheckpointGrid);
  if (window_min > raw_window_max) return {};

  std::vector<size_t> cuts;
  auto maybe_add = [&](size_t candidate, size_t floor_pos) {
    // Align against the whole prompt limit first so future chunks' breakpoints are never
    // clamped backward into an earlier chunk window.
    const size_t aligned = AlignSafeCheckpointPos(
        candidate, std::max(floor_pos, kPrefillCheckpointGrid), prompt_limit,
        plan.images, plan.prompt_len, plan.min_tail_rows);
    if (aligned >= window_min && aligned <= raw_window_max) {
      cuts.push_back(aligned);
    }
  };

  if (plan.shared_prefix_tokens > 0 && static_cast<size_t>(plan.shared_prefix_tokens) >= plan.shared_min_tokens) {
    maybe_add(static_cast<size_t>(plan.shared_prefix_tokens), plan.shared_min_tokens);
  }

  const size_t bp_limit = std::min(plan.cache_breakpoints.size(), kMaxCacheBreakpoints);
  for (size_t i = 0; i < bp_limit; ++i) {
    if (plan.cache_breakpoints[i] > 0) {
      maybe_add(static_cast<size_t>(plan.cache_breakpoints[i]), kPrefillCheckpointGrid);
    }
  }

  if (plan.periodic_interval > 0 && ValidatePrefillCheckpointInterval(plan.periodic_interval)) {
    const size_t step = static_cast<size_t>(plan.periodic_interval);
    // Extend periodic scan past raw_window_max only when an image span straddles raw_window_max
    // (a periodic point inside that span clamps backward into this window).
    size_t scan_limit = raw_window_max;
    for (const auto& img : plan.images) {
      if (img.offset >= 0 && img.end > img.offset) {
        const size_t start = static_cast<size_t>(img.offset);
        const size_t end = static_cast<size_t>(img.end);
        if (start <= raw_window_max && end > scan_limit) {
          scan_limit = std::min(end, prompt_limit);
        }
      }
    }
    if (plan.range_start / step < std::numeric_limits<size_t>::max() / step) {
      const size_t first = ((plan.range_start / step) + 1) * step;
      for (size_t pos = first; pos <= scan_limit; pos += step) {
        maybe_add(pos, kPrefillCheckpointGrid);
        if (pos > std::numeric_limits<size_t>::max() - step) break;
      }
    }
  }

  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  return cuts;
}

inline std::vector<int> ParseCacheBreakpoints(st::Scanner& scanner) {
  std::vector<int> out;
  scanner.Expect('[');
  while (!scanner.Peek(']')) {
    if (out.size() >= kMaxCacheBreakpoints) {
      throw std::runtime_error("cache_breakpoints exceeds 16 entries");
    }
    const int64_t value = scanner.Int();
    if (value < 0 || value > std::numeric_limits<int>::max()) {
      throw std::runtime_error("cache_breakpoints entries must be nonnegative 32-bit integers");
    }
    out.push_back(static_cast<int>(value));
    scanner.Separator(']');
  }
  scanner.Expect(']');
  return out;
}

inline void ValidateCacheBreakpoints(std::span<const int> breakpoints, size_t prompt_len) {
  if (breakpoints.size() > kMaxCacheBreakpoints) {
    throw std::runtime_error("cache_breakpoints exceeds 16 entries");
  }
  for (const int bp : breakpoints) {
    if (bp < 0 || static_cast<size_t>(bp) > prompt_len) {
      throw std::runtime_error("cache_breakpoints must be inside the prompt");
    }
  }
}

inline std::string FormatPrefillCheckpointBudgetWarning(std::string_view family, int ctx, int interval,
                                                        uint64_t checkpoint_bytes, uint64_t cache_budget_bytes) {
  if (interval <= 0 || ctx <= 0 || checkpoint_bytes == 0) return {};
  // The planner only cuts strictly before the prompt end. Turn checkpoints share this budget.
  const uint64_t last = static_cast<uint64_t>(ctx - 1);
  const uint64_t count = last / interval;
  const uint64_t fits = cache_budget_bytes / checkpoint_bytes;
  if (count <= fits) return {};
  const double needed_mib = double(count) * double(checkpoint_bytes) / double(1ULL << 20);
  const double budget_mib = double(cache_budget_bytes) / double(1ULL << 20);

  // Doubling a valid interval preserves the page grid. Avoid suggesting an interval that saves nothing.
  int step = interval;
  while (step < kMaxPrefillCheckpointInterval && last / step > fits) {
    step = std::min(step * 2, kMaxPrefillCheckpointInterval);
  }
  const bool suggest = step <= ctx - 1 && last / step <= fits && ValidatePrefillCheckpointInterval(step);
  const std::string advice = suggest ? "try --prefill-checkpoint-interval " + std::to_string(step)
                                    : "disable periodic checkpoints";
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "warning: %.*s --prefill-checkpoint-interval %d at --ctx %d needs up to %llu periodic checkpoints "
                "(%.1f MiB), exceeding the %.1f MiB host checkpoint budget (holds %llu full checkpoints). "
                "To reduce evictions, %s or increase --conversation-cache-mib",
                static_cast<int>(family.size()), family.data(), interval, ctx,
                static_cast<unsigned long long>(count), needed_mib, budget_mib,
                static_cast<unsigned long long>(fits), advice.c_str());
  return std::string(buf);
}

}  // namespace crucible
