// Memory of a Kimi K3 or K3.1 process: the exact sequence payload, the paged pool, the load and serve peaks, and the
// largest request that fits. All counts are bytes unless the name says otherwise.
#pragma once

#include "checked_bytes.h"
#include "geometry.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace crucible::kimi_k3 {

enum class ElementFormat { kFp32, kBf16, kFp8Scaled };  // kFp8Scaled adds one FP32 scale to each row

struct StorageFormats {
  ElementFormat kda_state = ElementFormat::kFp32, conv_history = ElementFormat::kFp32;
  ElementFormat latent = ElementFormat::kBf16, extra_key = ElementFormat::kBf16, index_key = ElementFormat::kBf16;
  ElementFormat attn_res = ElementFormat::kFp32;
};

inline uint64_t RowBytes(ElementFormat format, int elements) {
  if (elements < 1) throw std::invalid_argument("kimi_k3 byte plan: a row needs a positive number of elements");
  const uint64_t n = uint64_t(elements);
  switch (format) {
    case ElementFormat::kFp32:
      return 4 * n;
    case ElementFormat::kBf16:
      return 2 * n;
    case ElementFormat::kFp8Scaled:
      return n + 4;
  }
  throw std::invalid_argument("kimi_k3 byte plan: unknown element format");
}

struct StatePayload {
  uint64_t recurrent_bytes = 0;         // KDA matrices and convolution histories of one sequence
  uint64_t global_bytes_per_token = 0;  // latent, extra key and index key of all global layers
  uint64_t attn_res_bytes_per_row = 0;  // for each live row of one pass, not for each token of the context
};

namespace detail {

inline constexpr uint64_t kPlaneAlignment = 256;

struct RecurrentLayer {
  uint64_t matrix = 0, history = 0;
};

inline RecurrentLayer RecurrentLayerBytes(const KimiK3Geometry& g, const StorageFormats& formats) {
  // A recurrent update reads what it wrote, so a scaled 8-bit row would collect its rounding error.
  const auto plain = [](ElementFormat format, const char* name) {
    if (format == ElementFormat::kFp8Scaled)
      throw std::invalid_argument(std::string("kimi_k3 byte plan: ") + name + " cannot be FP8");
  };
  plain(formats.kda_state, "kda_state");
  plain(formats.conv_history, "conv_history");
  const uint64_t heads = uint64_t(g.kda_heads), d = uint64_t(g.kda_head_dim), past = uint64_t(g.kda_conv_taps - 1);
  return {CheckedProduct({heads, d, RowBytes(formats.kda_state, g.kda_head_dim)}),
          CheckedProduct({3, heads, past, RowBytes(formats.conv_history, g.kda_head_dim)})};
}

struct GlobalRow {
  uint64_t latent = 0, extra_key = 0, index_key = 0;
  uint64_t Total() const { return CheckedSum({latent, extra_key, index_key}); }
};

inline GlobalRow GlobalRowBytes(const KimiK3Geometry& g, const StorageFormats& formats) {
  return {RowBytes(formats.latent, g.kv_rank), RowBytes(formats.extra_key, g.qk_extra_dim),
          g.HasDsa() ? RowBytes(formats.index_key, g.index_head_dim) : 0};
}

}  // namespace detail

inline StatePayload ExactStatePayload(const KimiK3Geometry& g, const KimiK3Schedule& s,
                                      const StorageFormats& formats = {}) {
  RequireValid(g);
  RequireMatches(g, s);
  const detail::RecurrentLayer recurrent = detail::RecurrentLayerBytes(g, formats);
  StatePayload out;
  out.recurrent_bytes = CheckedProduct({uint64_t(s.kda_layers), CheckedSum({recurrent.matrix, recurrent.history})});
  out.global_bytes_per_token = CheckedProduct({uint64_t(s.global_layers), detail::GlobalRowBytes(g, formats).Total()});
  out.attn_res_bytes_per_row =
      CheckedProduct({uint64_t(AttnResRows(g.layers, g.attn_res_block)), RowBytes(formats.attn_res, g.hidden)});
  return out;
}

inline uint64_t ExactSequenceBytes(const StatePayload& payload, uint64_t tokens) {
  return CheckedSum({payload.recurrent_bytes, CheckedProduct({payload.global_bytes_per_token, tokens})});
}

// Bytes of a pack at an average rate in thousandths of a bit for each weight, rounded up. Use manifest bytes when a pack
// exists; this is for a budget before the pack is made.
inline uint64_t WeightBytesAtRate(uint64_t weights, int milli_bpw) {
  if (milli_bpw < 1) throw std::invalid_argument("kimi_k3 byte plan: milli_bpw must be positive");
  return CeilDivide(CheckedProduct({weights, uint64_t(milli_bpw)}), 8000);
}

struct PageLayout {
  int page_tokens = 64, pages_per_segment = 512;
  int min_segments = 2;
};

struct PagedState {
  uint64_t page_bytes = 0;                                    // payload of one page over all global layers
  uint64_t segment_bytes = 0;                                 // one allocation, with each plane aligned
  uint64_t pages_per_slot = 0, segments = 0, pool_bytes = 0;  // all slots take pages from one pool
  uint64_t recurrent_slot_bytes = 0, recurrent_bytes = 0;
};

inline PagedState PlanPagedState(const KimiK3Geometry& g, const KimiK3Schedule& s, const StorageFormats& formats,
                                 const PageLayout& pages, int slots, int64_t context) {
  RequireValid(g);
  RequireMatches(g, s);
  if (pages.page_tokens < 1 || pages.pages_per_segment < 1 || pages.min_segments < 1) {
    throw std::invalid_argument("kimi_k3 byte plan: each page layout value must be positive");
  }
  if (slots < 1) throw std::invalid_argument("kimi_k3 byte plan: slots must be positive");
  if (context < 1 || context > g.max_positions) {
    throw std::invalid_argument("kimi_k3 byte plan: the context must be in 1.." + std::to_string(g.max_positions));
  }
  const detail::GlobalRow row = detail::GlobalRowBytes(g, formats);
  const uint64_t layers = uint64_t(s.global_layers), page_tokens = uint64_t(pages.page_tokens);
  const uint64_t segment_tokens = page_tokens * uint64_t(pages.pages_per_segment);
  const auto plane = [&](uint64_t row_bytes) {
    return AlignUp(CheckedProduct({row_bytes, segment_tokens}), detail::kPlaneAlignment);
  };
  PagedState out;
  out.page_bytes = CheckedProduct({layers, page_tokens, row.Total()});
  out.segment_bytes =
      CheckedProduct({layers, CheckedSum({plane(row.latent), plane(row.extra_key), plane(row.index_key)})});
  out.pages_per_slot = CeilDivide(uint64_t(context), page_tokens);
  const uint64_t all_pages = CheckedProduct({out.pages_per_slot, uint64_t(slots)});
  out.segments = std::max(uint64_t(pages.min_segments), CeilDivide(all_pages, uint64_t(pages.pages_per_segment)));
  out.pool_bytes = CheckedProduct({out.segments, out.segment_bytes});
  const detail::RecurrentLayer recurrent = detail::RecurrentLayerBytes(g, formats);
  out.recurrent_slot_bytes =
      CheckedProduct({uint64_t(s.kda_layers), CheckedSum({AlignUp(recurrent.matrix, detail::kPlaneAlignment),
                                                          AlignUp(recurrent.history, detail::kPlaneAlignment)})});
  out.recurrent_bytes = CheckedProduct({out.recurrent_slot_bytes, uint64_t(slots)});
  return out;
}

// Bytes that do not depend on the request. media and draft are the weights of a vision tower and of a draft model, and
// they are zero unless the process loads them. Each of the three weight totals needs its largest single allocation from
// the load plan. The staging and the scratch count as one allocation each. The last three fields are budgets for memory
// that other code takes in parts.
struct FixedBytes {
  uint64_t weights = 0, largest_weight_allocation = 0;
  uint64_t media = 0, largest_media_allocation = 0;
  uint64_t draft = 0, largest_draft_allocation = 0;
  uint64_t load_staging = 0;     // in use only while the weights load
  uint64_t prefill_scratch = 0;  // in use only after the load
  uint64_t host_reserve = 0, conversation_cache = 0, other_reserve = 0;
};

struct SlotRequest {
  int slots = 1;
  int64_t context = 0;  // tokens for each slot
  int live_rows = 1;    // rows of the widest pass over all slots
  int snapshots = 0;    // saved recurrent states, without their pages
  int64_t min_context = 1;
};

struct MemoryPlan {
  PagedState state;
  uint64_t attn_res_bytes = 0, snapshot_bytes = 0;
  uint64_t load_peak_bytes = 0, serve_peak_bytes = 0, peak_bytes = 0;
  uint64_t largest_allocation_bytes = 0;
};

namespace detail {

inline void RequireLargest(uint64_t total, uint64_t largest, const char* name) {
  if (total == 0 ? largest == 0 : largest >= 1 && largest <= total) return;
  throw std::invalid_argument(std::string("kimi_k3 byte plan: ") + name +
                              " must be in 1..total, and zero only when the total is zero");
}

}  // namespace detail

inline MemoryPlan PlanMemory(const KimiK3Geometry& g, const KimiK3Schedule& s, const StorageFormats& formats,
                             const PageLayout& pages, const FixedBytes& fixed, const SlotRequest& request) {
  if (request.live_rows < 1) throw std::invalid_argument("kimi_k3 byte plan: live_rows must be positive");
  if (request.snapshots < 0) throw std::invalid_argument("kimi_k3 byte plan: snapshots must not be negative");
  detail::RequireLargest(fixed.weights, fixed.largest_weight_allocation, "largest_weight_allocation");
  detail::RequireLargest(fixed.media, fixed.largest_media_allocation, "largest_media_allocation");
  detail::RequireLargest(fixed.draft, fixed.largest_draft_allocation, "largest_draft_allocation");
  MemoryPlan out;
  out.state = PlanPagedState(g, s, formats, pages, request.slots, request.context);
  const StatePayload payload = ExactStatePayload(g, s, formats);
  out.attn_res_bytes =
      AlignUp(CheckedProduct({payload.attn_res_bytes_per_row, uint64_t(request.live_rows)}), detail::kPlaneAlignment);
  out.snapshot_bytes = CheckedProduct({out.state.recurrent_slot_bytes, uint64_t(request.snapshots)});
  const uint64_t always = CheckedSum(
      {fixed.weights, fixed.host_reserve, fixed.conversation_cache, fixed.other_reserve, fixed.media, fixed.draft});
  out.load_peak_bytes = CheckedSum({always, fixed.load_staging});
  out.serve_peak_bytes = CheckedSum({always, fixed.prefill_scratch, out.state.pool_bytes, out.state.recurrent_bytes,
                                     out.attn_res_bytes, out.snapshot_bytes});
  out.peak_bytes = std::max(out.load_peak_bytes, out.serve_peak_bytes);
  out.largest_allocation_bytes =
      std::max({fixed.largest_weight_allocation, fixed.largest_media_allocation, fixed.largest_draft_allocation,
                out.state.segment_bytes, out.state.recurrent_slot_bytes, out.attn_res_bytes, fixed.load_staging,
                fixed.prefill_scratch});
  return out;
}

// On unified memory the device and the host share one memory, so each of the first two limits must hold the whole plan.
struct MemoryLimits {
  uint64_t device_bytes = 0, host_available_bytes = 0;
  uint64_t largest_allocation_bytes = 0;
};

struct Admission {
  bool admitted = false, reduced = false;  // reduced: fewer slots or less context than the request
  int slots = 0;
  int64_t context = 0;
  MemoryPlan plan;     // of the admitted size, or of the smallest slot after a refusal
  std::string reason;  // empty when admitted
};

// The largest part of the request that fits. Context goes down first, to min_context, and then the slots go down. The
// request is refused when one slot of min_context does not fit.
inline Admission AdmitSlots(const KimiK3Geometry& g, const KimiK3Schedule& s, const StorageFormats& formats,
                            const PageLayout& pages, const FixedBytes& fixed, const SlotRequest& request,
                            const MemoryLimits& limits) {
  if (request.min_context < 1 || request.min_context > request.context) {
    throw std::invalid_argument("kimi_k3 byte plan: min_context must be in 1..context");
  }
  const uint64_t budget = std::min(limits.device_bytes, limits.host_available_bytes);
  const auto plan = [&](int slots, int64_t context) {
    SlotRequest at = request;
    at.slots = slots;
    at.context = context;
    return PlanMemory(g, s, formats, pages, fixed, at);
  };
  const auto fits = [&](const MemoryPlan& p) {
    return p.peak_bytes <= budget && p.largest_allocation_bytes <= limits.largest_allocation_bytes;
  };
  Admission out;
  int slots = request.slots;
  while (slots > 1 && !fits(plan(slots, request.min_context))) --slots;
  out.plan = plan(slots, request.min_context);
  if (!fits(out.plan)) {
    out.reason = out.plan.peak_bytes > budget
                     ? "one slot of " + std::to_string(request.min_context) + " tokens needs " +
                           std::to_string(out.plan.peak_bytes) + " bytes and the limit is " + std::to_string(budget)
                     : "one allocation of " + std::to_string(out.plan.largest_allocation_bytes) +
                           " bytes is larger than the limit of " + std::to_string(limits.largest_allocation_bytes);
    return out;
  }
  // The peak never goes down when the context grows, so the last size that fits is found by bisection.
  int64_t low = request.min_context, high = request.context;
  while (low < high) {
    const int64_t middle = low + (high - low + 1) / 2;
    if (fits(plan(slots, middle)))
      low = middle;
    else
      high = middle - 1;
  }
  out.admitted = true;
  out.slots = slots;
  out.context = low;
  out.reduced = slots != request.slots || low != request.context;
  out.plan = plan(slots, low);
  return out;
}

}  // namespace crucible::kimi_k3
