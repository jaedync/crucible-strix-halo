#pragma once
#include "backend.h"
#include "../model/nemochonk/model.h"
#include "../model/nemochonk/final_rows.h"
#include "../model/nemochonk/vision_cache.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/sha256.h"
#include <algorithm>
#include <list>

namespace crucible::nemochonk {
// An inactive adapter has exactly the stock state identity.
inline StateTenant NemoLoraTenant(const StateTenant& tenant, std::string_view runtime_fp) {
  if (runtime_fp.empty()) return tenant;
  static constexpr char kPrefix[] = "crucible-nemochonk-peft-lora-tenant-v1|";
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kPrefix), sizeof(kPrefix) - 1);
  sha.Update(reinterpret_cast<const uint8_t*>(runtime_fp.data()), runtime_fp.size());
  sha.Update(tenant.data(), tenant.size());
  return sha.Digest();
}

inline StateTenant NemoNativePrefillTenant(const StateTenant& tenant, std::string_view tag) {
  if (tag.empty()) return tenant;
  static constexpr char kPrefix[] = "crucible-nemochonk-native-prefill-v1|";
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kPrefix), sizeof(kPrefix) - 1);
  sha.Update(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());
  sha.Update(tenant.data(), tenant.size());
  return sha.Digest();
}
inline std::vector<ImageInput> ToImageInputs(const std::vector<ffi::RequestImage>& src) {
  std::vector<ImageInput> out;
  out.reserve(src.size());
  for (const auto& img : src) out.push_back({img.offset, img.height, img.width, img.digest, img.path});
  return out;
}

struct PrefillSplitResult {
  std::vector<int> split_points;
  bool end_planned_cut = false;
  int fused_grid_cut = 0;
};

inline PrefillSplitResult PlanPrefillSplits(int cursor, int end, int grid, bool capture_grid, bool can_fuse_grid,
                                            size_t safe_prompt_tokens, std::span<const int> cache_breakpoints,
                                            size_t periodic_interval, std::span<const ImageSpanDesc> pool_images,
                                            bool exact_mode, std::string_view cache_control, int page_tokens) {
  PrefillSplitResult out;
  PrefillCheckpointPlan plan;
  plan.range_start = size_t(cursor);
  plan.range_end = size_t(end);
  plan.prompt_len = safe_prompt_tokens;
  plan.shared_prefix_tokens = 0;
  plan.cache_breakpoints = cache_breakpoints;
  plan.periodic_interval = periodic_interval;
  plan.images = pool_images;
  plan.min_tail_rows = 0;
  plan.exact_mode = exact_mode;
  plan.cache_control = cache_control;
  plan.allow_range_end = true;
  for (const size_t cut : CollectPrefillCheckpoints(plan)) {
    if (cut < size_t(end)) out.split_points.push_back(int(cut));
    else if (cut == size_t(end)) out.end_planned_cut = true;
  }
  if (capture_grid && grid < end) out.split_points.push_back(grid);
  std::sort(out.split_points.begin(), out.split_points.end());
  out.split_points.erase(std::unique(out.split_points.begin(), out.split_points.end()), out.split_points.end());
  if (capture_grid && can_fuse_grid && !out.split_points.empty() && out.split_points.back() == grid) {
    const int after_prior = out.split_points.size() >= 2 ? out.split_points[out.split_points.size() - 2] : cursor;
    out.fused_grid_cut = final_rows::MidPassGridCut(after_prior, end, grid, true, page_tokens);
    if (out.fused_grid_cut > 0) out.split_points.pop_back();
  }
  return out;
}

// All slots share one LRU and one byte budget. A resident prefix, unlike a
// host checkpoint, can only be used in the idle slot that still owns its KV.
class PrefixCache {
  struct Entry {
    StateTenant tenant;
    std::vector<int> ids;
    std::vector<CachedImageMeta> images;
    std::unique_ptr<uint8_t[]> bytes;
    size_t charge;
  };
 public:
  struct Resident {
    StateTenant tenant{};
    std::vector<int> ids;
    std::vector<CachedImageMeta> images;
    bool host = false, live = false;
    size_t Match(const ffi::OpenRequest& r, const std::vector<ImageInput>& imgs) const {
      if (!live || r.cache_control != "auto" || tenant != r.tenant || !Matches(ids, r.ids)) return 0;
      if (!CachedImagesMatch(images, imgs, ids.size())) return 0;
      return size_t(ClampCachedTokens(int(ids.size()), imgs));
    }
    size_t Match(const ffi::OpenRequest& r) const { return Match(r, ToImageInputs(r.images)); }
    void Append(std::span<const int> tokens) {
      if (live) ids.insert(ids.end(), tokens.begin(), tokens.end());
    }
    void RememberImages(const std::vector<ImageInput>& imgs, size_t len) {
      if (live) images = ExtractCachedImageMeta(imgs, len);
    }
  };
  PrefixCache(Model& model, int mib, bool resume, bool draft)
      : model_(model), budget_(size_t(mib) << 20), resume_(resume), draft_(draft) {}
  size_t Bytes() const { return used_; }
  size_t PlannedMatch(const Resident& slot, const ffi::OpenRequest& r, const std::vector<ImageInput>& imgs) const {
    size_t match = slot.Match(r, imgs);
    if (r.cache_control == "auto") {
      for (const auto& entry : entries_) {
        const size_t n = entry.ids.size();
        if (n <= match || entry.tenant != r.tenant || !Matches(entry.ids, r.ids)) continue;
        if (!CachedImagesMatch(entry.images, imgs, n)) continue;
        match = size_t(ClampCachedTokens(int(n), imgs));
      }
    }
    return match;
  }
  int Open(Resident& slot, const ffi::OpenRequest& r, const std::vector<ImageInput>& imgs) {
    size_t match = slot.Match(r, imgs);
    if (r.cache_control == "auto") {
      auto best = entries_.end(), shared = entries_.end(), prefix = entries_.end();
      for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        const size_t n = it->ids.size();
        const bool boundary = n == size_t(r.cache_prefix_tokens) || n == size_t(r.shared_prefix_tokens);
        if ((!boundary && n <= match) || it->tenant != r.tenant || !Matches(it->ids, r.ids)) continue;
        if (!CachedImagesMatch(it->images, imgs, n)) continue;
        if (n == size_t(r.shared_prefix_tokens)) shared = it;
        if (n == size_t(r.cache_prefix_tokens)) prefix = it;
        if (n > match) {
          best = it;
          match = n;
        }
      }
      if (best != entries_.end()) {
        model_.Transfer(int(match), best->bytes.get(), true, draft_);
        entries_.splice(entries_.begin(), entries_, best);
      }
      // A live continuation still uses the system prefix. Keep it ahead of
      // the previous prompt when only two host checkpoints fit.
      if (prefix != entries_.end()) entries_.splice(entries_.begin(), entries_, prefix);
      if (shared != entries_.end()) entries_.splice(entries_.begin(), entries_, shared);
    }
    match = size_t(ClampCachedTokens(int(match), imgs));
    slot.host = budget_ && r.cache_control != "bypass";
    slot.live = resume_ && r.cache_control != "bypass";
    slot.tenant = r.tenant;
    slot.ids.clear();
    slot.images.clear();
    if (slot.live) {
      slot.ids.assign(r.ids.begin(), r.ids.begin() + match);
      slot.images = ExtractCachedImageMeta(imgs, match);
    }
    return int(match);
  }
  int Open(Resident& slot, const ffi::OpenRequest& r) { return Open(slot, r, ToImageInputs(r.images)); }
  void Finish(const Resident& slot, size_t prompt) {
    if (slot.ids.size() > prompt) model_.FinishTail(std::span(slot.ids).subspan(prompt), int(prompt), draft_);
  }
  void Capture(const Resident& slot, std::span<const int> ids, const std::vector<ImageInput>& imgs, bool refresh) {
    if (ClampCachedTokens(int(ids.size()), imgs) != int(ids.size())) return;
    auto meta = ExtractCachedImageMeta(imgs, ids.size());
    const size_t bytes = model_.SnapshotBytes(int(ids.size()), draft_);
    const size_t meta_bytes = meta.size() * (sizeof(CachedImageMeta) + 64u);
    const size_t charge = bytes + ids.size_bytes() + meta_bytes + sizeof(Entry);
    if (charge > budget_) return;
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->tenant == slot.tenant && it->ids.size() == ids.size() && Matches(it->ids, ids) &&
          CachedImageMetaEqualPrefix(it->images, meta, ids.size())) {
        entries_.splice(entries_.begin(), entries_, it);
        if (refresh) model_.Transfer(int(ids.size()), it->bytes.get(), false, draft_);
        return;
      }
    }
    while (used_ + charge > budget_) {
      used_ -= entries_.back().charge;
      entries_.pop_back();
    }
    auto data = std::make_unique_for_overwrite<uint8_t[]>(bytes);
    model_.Transfer(int(ids.size()), data.get(), false, draft_);
    entries_.push_front({slot.tenant, {ids.begin(), ids.end()}, std::move(meta), std::move(data), charge});
    used_ += charge;
  }
  void Capture(const Resident& slot, std::span<const int> ids, bool refresh) { Capture(slot, ids, {}, refresh); }
 private:
  static bool Matches(std::span<const int> prefix, std::span<const int> ids) {
    return prefix.size() <= ids.size() && std::equal(prefix.begin(), prefix.end(), ids.begin());
  }
  Model& model_;
  size_t budget_, used_ = 0;
  bool resume_, draft_;
  std::list<Entry> entries_;
};
}  // namespace crucible::nemochonk
