#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "../gfx1151/limits.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/qwen4_kv_pool.h"
#include "../runtime/sampling.h"
#include "serve_protocol.h"

namespace crucible {

// Minimum shared-prefix cut for paged KV (matches Rust prefix_admission_plan 256-token floor) so
// tiny system headers never pay a double prefill launch or churn the host checkpoint LRU.
inline constexpr size_t kPagedSharedMinTokens = 4 * kKvPageTokens;
// Match PrefillBatch's kShortPromptRows ceiling (1024) for multi-request PrefillBatch so short
// concurrent prompts <= 1024 tokens stay grouped in one launch. Single-stream PlanLaunch passes
// kKvPageTokens (64) so short follow-up turns persist a recurrent checkpoint every turn.
inline constexpr size_t kPagedPreTailMinTokens = 1024;
inline constexpr size_t kPrefillBatchShortPromptRows = 1024;

// The page boundary where PagedPrefillCut ends a chunk for the shared start of a prompt, or 0. The pool keeps the
// checkpoint there longer (QsaUnifiedKvController::MarkSharedStart).
inline size_t PagedSharedStart(size_t prompt_len, int shared_prefix_tokens, std::span<const ImageSpanDesc> images = {}) {
  if (shared_prefix_tokens < int(kPagedSharedMinTokens)) return 0;
  return AlignSafeCheckpointPos(size_t(shared_prefix_tokens), kPagedSharedMinTokens, prompt_len, images, prompt_len,
                                size_t(kMaxRows));
}

// Returns a smaller bulk prefill row count when unified paged KV should end a chunk on a 64-token
// page boundary to persist a reusable GDN checkpoint (explicit cache_breakpoints, opt-in periodic
// checkpoints, an explicit/inferred shared prefix boundary >= 256 tokens, or a pre-tail page
// boundary on a non-page-aligned prompt with >= pre_tail_min_tokens new page-aligned tokens).
// Always leaves > kMaxRows (8) trailing rows so the final chunk stays on bulk prefill kernels
// instead of flipping to small-row decode kernels, and never cuts inside an image span.
inline int PagedPrefillCut(size_t cursor, int rows, size_t prompt_len, int shared_prefix_tokens,
                           std::span<const ImageInput> images = std::span<const ImageInput>(),
                           std::span<const int> cache_breakpoints = std::span<const int>(),
                           int periodic_interval = 0, std::string_view cache_control = "auto",
                           bool exact_mode = false,
                           size_t pre_tail_min_tokens = kPagedPreTailMinTokens) {
  if (rows <= 0 || cursor >= prompt_len || exact_mode || cache_control != "auto") return rows;
  const size_t chunk_end = cursor + size_t(rows);
  std::vector<ImageSpanDesc> spans;
  spans.reserve(images.size());
  for (const auto& img : images) {
    if (img.offset >= 0 && img.End() > img.offset) {
      ImageSpanDesc span;
      span.offset = img.offset;
      span.end = img.End();
      spans.push_back(span);
    }
  }
  PrefillCheckpointPlan plan;
  plan.range_start = cursor;
  plan.range_end = chunk_end;
  plan.prompt_len = prompt_len;
  plan.shared_prefix_tokens = shared_prefix_tokens;
  plan.shared_min_tokens = kPagedSharedMinTokens;
  plan.cache_breakpoints = cache_breakpoints;
  plan.periodic_interval = periodic_interval;
  plan.images = spans;
  plan.min_tail_rows = size_t(kMaxRows);
  plan.exact_mode = exact_mode;
  plan.cache_control = cache_control;
  plan.allow_range_end = false;
  const auto cuts = CollectPrefillCheckpoints(plan);
  if (!cuts.empty()) return int(cuts.front() - cursor);
  const auto straddles_image = [&](size_t pos) {
    for (const auto& img : images) {
      if (img.offset >= 0 && img.End() > img.offset && size_t(img.offset) < pos && pos < size_t(img.End()))
        return true;
    }
    return false;
  };
  if (chunk_end == prompt_len && (prompt_len % kKvPageTokens) != 0) {
    size_t tail_cut = (prompt_len / kKvPageTokens) * kKvPageTokens;
    if (prompt_len - tail_cut <= size_t(kMaxRows)) {
      tail_cut = tail_cut >= kKvPageTokens ? tail_cut - kKvPageTokens : 0;
    }
    if (tail_cut > cursor && tail_cut - cursor >= pre_tail_min_tokens &&
        prompt_len - tail_cut > size_t(kMaxRows) && !straddles_image(tail_cut)) {
      return int(tail_cut - cursor);
    }
  }
  return rows;
}

struct PrefillBatchKey {
  int ablate = 0;
  int route_k = 0;
  bool route_alpha = false;
  bool operator==(const PrefillBatchKey&) const = default;
};

struct PrefillBatchEntry {
  uint64_t id = 0;
  int rows = 0;
  bool predict = true;
  sampling::Phase phase = sampling::Phase::Output;
};

struct PrefillBatchBucket {
  PrefillBatchKey key;
  int budget = 0;
  int total_rows = 0;
  std::vector<PrefillBatchEntry> entries;
};

struct PrefillBatchDecision {
  bool eligible = false;
  PrefillBatchKey key{};
  PrefillBatchEntry entry{};
};

inline PrefillBatchDecision PlanPrefillBatchSpan(uint64_t id, const ServeRequest& opts, size_t cursor,
                                                 sampling::Phase phase, int route_k, bool route_alpha,
                                                 bool engine_can_batch, int prefill_budget, int route_budget,
                                                 bool has_kv_pool, int checkpoint_interval, bool exact,
                                                 bool from_tail, int replay, bool core_point, bool has_vision,
                                                 bool spec_ok, size_t next_capture) {
  const size_t rem = opts.ids.size() - cursor;
  const AddonSet addons = RequestAddons(opts);
  const bool addons_ok = opts.loop_passes == 0 && !addons.HasLoop() && !addons.HasLora() &&
                         !addons.HasSteer() && addons.ablate_id().empty();
  int span_rows = int(std::min<size_t>(rem, kPrefillBatchShortPromptRows + 1));
  bool predict = true;
  bool paged_cut = false;
  if (has_kv_pool && opts.cache_control == "auto" && !exact) {
    const int max_cut_probe = int(std::min<size_t>(rem, size_t(std::max(1, route_budget))));
    const int cut_rows = PagedPrefillCut(cursor, max_cut_probe, opts.ids.size(), opts.shared_prefix_tokens,
                                         opts.images, opts.cache_breakpoints, checkpoint_interval,
                                         opts.cache_control, exact);
    if (cut_rows < max_cut_probe) {
      span_rows = cut_rows;
      predict = false;
      paged_cut = true;
    }
  }
  const auto crosses = [&](int64_t at) { return at > int64_t(cursor) && at < int64_t(cursor + span_rows); };
  const bool crosses_route = opts.think_moe_top_k && (crosses(opts.think_moe_start) || crosses(opts.think_moe_end));
  const bool eligible = engine_can_batch && prefill_budget > 0 && route_budget > 0 && addons_ok && !from_tail &&
                        !crosses_route && !replay && !core_point && !has_vision &&
                        span_rows > kMaxRows && size_t(span_rows) <= kPrefillBatchShortPromptRows &&
                        spec_ok && next_capture >= cursor + size_t(span_rows) && (predict || paged_cut);
  return PrefillBatchDecision{eligible, PrefillBatchKey{addons.HasAblate() ? 1 : 0, route_k, route_alpha},
                              PrefillBatchEntry{id, span_rows, predict, phase}};
}

inline bool AppendPrefillBatchEntry(std::vector<PrefillBatchBucket>& buckets, PrefillBatchKey key, int budget,
                                    PrefillBatchEntry entry) {
  auto it = std::find_if(buckets.begin(), buckets.end(),
                         [&](const PrefillBatchBucket& b) { return b.key == key; });
  if (it == buckets.end()) {
    buckets.push_back(PrefillBatchBucket{key, budget, 0, {}});
    it = std::prev(buckets.end());
  }
  if (it->total_rows + entry.rows > it->budget) return false;
  it->entries.push_back(entry);
  it->total_rows += entry.rows;
  return true;
}

inline void PromotePrefillBatchSingletons(std::vector<PrefillBatchBucket>& buckets,
                                          std::vector<uint64_t>& fallback) {
  std::vector<uint64_t> singletons;
  for (auto& bucket : buckets) {
    if (bucket.entries.size() < 2) {
      for (const auto& entry : bucket.entries) singletons.push_back(entry.id);
      bucket.entries.clear();
    }
  }
  if (!singletons.empty()) fallback.insert(fallback.begin(), singletons.begin(), singletons.end());
}

}  // namespace crucible
