// GLM-5.3-Flash policy for the shared paged KV pool: KDA checkpoint capture, prefix matching with images, and
// cooperative prefill steps. Admission, growth, pause, spill and telemetry are in runtime/paged_kv_coordinator.h.
// Pure-host (zero HIP dependency): drives both CPU tests and libcrucible_glm5next.so GPU sessions.
#pragma once

#include "../model/glm5next/config.h"
#include "../model/glm5next/kv_pool_layout.h"
#include "../model/glm5next/vision_cache.h"
#include "../runtime/paged_kv_coordinator.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/tenant.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace crucible::ffi::glm5next {

struct Glm5NextPrefillStep {
  size_t rows = 0;
  bool split_for_frontier = false;
  bool should_yield_after = false;
};

// Plans one sub-pass inside Glm5NextGpuSession::Prefill while capping each call at `yield_at`
// so sub-chunk checkpoint intervals still yield cooperatively every <= pass_rows.
inline Glm5NextPrefillStep PlanGlm5NextPrefillStep(size_t off, size_t prompt_len, size_t pass_rows, size_t yield_at,
                                                   size_t next_capture) noexcept {
  size_t n = std::min(pass_rows, prompt_len > off ? prompt_len - off : 0u);
  if (yield_at > off && yield_at < off + n) n = yield_at - off;
  const bool split = next_capture > off && next_capture < off + n;
  if (split) n = next_capture - off;
  const size_t after = off + n;
  const bool is_last = (after >= prompt_len);
  const bool should_yield = !is_last && after >= yield_at;
  return {n, split, should_yield};
}

struct Glm5NextPagedStorage {
  virtual ~Glm5NextPagedStorage() = default;
  virtual bool TryAllocateSegment(uint32_t seg_id) = 0;
  virtual void FreeSegment(uint32_t seg_id) = 0;
  virtual void Synchronize() = 0;
  virtual void BindSlotPages(int slot_idx, std::span<const int32_t> pool_pages) = 0;
  virtual void CopyPageRows(int32_t dst_pool_pid, int dst_slot, int32_t src_pool_pid, int src_slot, int count,
                            bool include_mtp) = 0;
  virtual void CopyOverflowToPage(int slot_idx, int32_t dst_pool_pid, int rows, bool include_mtp) = 0;
  virtual void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) = 0;
  virtual void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) = 0;
  virtual void ExtractKdaCheckpoint(int slot_idx, uint8_t* dst_host) = 0;
  virtual void RestoreKdaCheckpoint(int slot_idx, const uint8_t* src_host) = 0;
  virtual void TransferPartialTail(int slot_idx, int page_idx, int rem, uint8_t* host_buf, bool restore,
                                   bool include_mtp) = 0;
};

struct Glm5NextPagedKvOptions {
  uint32_t pages_per_segment = crucible::glm5next::kGlm5NextKvDefaultPagesPerSegment;
  uint32_t min_segments = crucible::glm5next::kGlm5NextKvDefaultMinSegments;
  uint32_t initial_segments = crucible::glm5next::kGlm5NextKvDefaultMinSegments;
  uint32_t max_segments = crucible::glm5next::kGlm5NextKvDefaultMinSegments;
  uint32_t max_slots = 1;
  uint64_t reserve_bytes = uint64_t(8192) << 20;
  size_t cache_budget_bytes = 0;
  double idle_shrink_seconds = 45.0;
  double cold_max_idle_seconds = 0.0;
  bool mtp_enabled = true;
  std::string state_dir;
  int state_disk_gib = 64;
  int state_disk_write_gib_per_day = 300;
  int state_disk_max_temp_c = 0;
  int state_disk_write_delay_ms = 0;
  std::string spill_identity;
};

using Glm5NextSessionTelemetryItem = KvSessionTelemetryItem;

struct Glm5NextPagedOpenResult {
  bool admitted = false;
  size_t matched_tokens = 0;
  StateTenant effective_tenant{};
  std::vector<ImageSpanDesc> image_spans;
  std::string error;
};

struct Glm5NextPagedReopenResult {
  bool admitted = false;
  bool old_released = false;
  size_t matched_tokens = 0;
  StateTenant effective_tenant{};
  std::vector<ImageSpanDesc> image_spans;
  std::string error;
};

inline std::vector<ImageSpanDesc> ToGlm5NextImageSpanDescs(
    const std::vector<crucible::glm5next::Glm5NextImageInput>& imgs,
    const crucible::glm5next::Glm5NextVisionGeometry& vg) {
  std::vector<ImageSpanDesc> out;
  out.reserve(imgs.size());
  for (const auto& img : imgs) {
    ImageSpanDesc d;
    d.offset = img.offset;
    d.end = img.End(vg);
    d.height = img.height;
    d.width = img.width;
    if (const auto parsed = ParseTenantHex(img.digest)) d.digest = *parsed;
    out.push_back(d);
  }
  return out;
}

// The state after a position inside a page: the KDA state and the rows of that page.
struct Glm5NextOffGridCheckpoint {
  StateTenant tenant{};
  std::vector<int> ids;
  std::vector<crucible::glm5next::Glm5NextCachedImageMeta> images;
  std::optional<PageKey> last_full_key;
  std::vector<uint8_t> kda_bytes;
  std::vector<uint8_t> tail_bytes;
  size_t charge = 0;
  CheckpointRecord record{};
  size_t TokenCount() const noexcept { return ids.size(); }
  std::span<const int> Suffix() const noexcept { return std::span(ids).last(ids.size() % kKvPageTokens); }
};

class Glm5NextPagedKvPolicy : public PagedStoragePolicy<Glm5NextPagedStorage> {
 public:
  using OffGridEntry = Glm5NextOffGridCheckpoint;
  static constexpr std::string_view kBypassTag = "crucible-glm5next-bypass-v1";
  static constexpr std::string_view kFamilyLabel = "glm5next";
  static constexpr bool kBindOnGrowthOnly = false;

  Glm5NextPagedKvPolicy(Glm5NextPagedStorage& storage, bool include_mtp)
      : PagedStoragePolicy(storage), include_mtp_(include_mtp) {}
  void CopyRelocatedPage(int32_t dst, int32_t src, int rows) {
    storage_.CopyPageRows(dst, 0, src, 0, rows, include_mtp_);
  }
  void CopyOverflowToPage(int slot, int32_t dst, int rows) {
    storage_.CopyOverflowToPage(slot, dst, rows, include_mtp_);
  }
  void OnDecodeCowCopy(const CowCopyDesc& cow) {
    CopyRelocatedPage(cow.dst_page_id, cow.src_page_id, int(cow.partial_len));
  }

 private:
  bool include_mtp_;
};

class Glm5NextPagedKvManager : public PagedKvCoordinator<Glm5NextPagedKvPolicy> {
  using Coordinator = PagedKvCoordinator<Glm5NextPagedKvPolicy>;
  using Image = crucible::glm5next::Glm5NextImageInput;
  using OffGridIterator = CheckpointStore::OffGridIterator;

  // The longest checkpoint that a prompt can resume from: an off-grid entry, or else the grid payload grid_id.
  struct Match {
    size_t tokens = 0;
    std::optional<OffGridIterator> off_grid;
    uint64_t grid_id = 0;
  };

 public:
  Glm5NextPagedKvManager(const crucible::glm5next::Glm5NextConfig& cfg, Glm5NextPagedStorage& storage,
                         Glm5NextPagedKvOptions opts)
      : Glm5NextPagedKvManager(cfg, crucible::glm5next::ComputeGlm5NextPagedKvGeometry(cfg), storage, opts) {}

  const crucible::glm5next::Glm5NextPagedKvGeometry& Geom() const noexcept { return geom_; }
  size_t KdaStoreSizeForTest() const noexcept { return checkpoints_.GridCount(); }
  size_t OffGridCheckpointCountForTest() const noexcept { return checkpoints_.OffGridCount(); }
  size_t HostCheckpointBytesForTest() const noexcept { return checkpoints_.TotalBytes(); }

  // A KDA snapshot cannot be reconstructed from the state after a partial page.
  static size_t NextPrefillCapture(size_t off, size_t length, size_t cache, size_t shared,
                                   std::span<const int> cache_breakpoints = {}, int periodic_interval = 0,
                                   std::span<const ImageSpanDesc> images = {}, bool exact_mode = false,
                                   std::string_view cache_control = "auto") {
    if (off >= length || exact_mode || cache_control == "bypass") return length;
    size_t next = length;
    auto straddles_image = [&](size_t pos) {
      for (const auto& img : images) {
        if (img.offset >= 0 && img.end > img.offset && size_t(img.offset) < pos && pos < size_t(img.end)) {
          return true;
        }
      }
      return false;
    };
    for (size_t end : {length, std::min(cache, length - 1), std::min(shared, length - 1)}) {
      if (end < kKvPageTokens || end <= off) continue;
      const size_t grid = end - end % kKvPageTokens;
      if (grid > off) {
        if (grid < length) {
          const size_t safe = AlignSafeCheckpointPos(grid, off + 1, grid, images);
          if (safe > off) next = std::min(next, safe);
        }
      } else if (!straddles_image(end)) {
        next = std::min(next, end);
      }
    }
    PrefillCheckpointPlan plan;
    plan.range_start = off;
    plan.range_end = length;
    plan.prompt_len = length;
    plan.shared_prefix_tokens = 0;
    plan.cache_breakpoints = cache_breakpoints;
    plan.periodic_interval = periodic_interval;
    plan.images = images;
    plan.min_tail_rows = 0;
    plan.exact_mode = exact_mode;
    plan.cache_control = cache_control;
    plan.allow_range_end = false;
    const auto cuts = CollectPrefillCheckpoints(plan);
    if (!cuts.empty()) next = std::min(next, cuts.front());
    return next;
  }

  size_t PeekMatchTokens(const StateTenant& tenant, std::span<const int> ids, const std::vector<Image>& imgs) {
    if (ids.size() <= 1) return 0;
    return FindPagedMatch(tenant, ids.first(ids.size() - 1), imgs, Spans(imgs), /*allow_reload=*/false).tokens;
  }
  size_t PeekMatchLength(const StateTenant& tenant, std::span<const int> prompt_ids, const std::vector<Image>& imgs,
                         std::string_view cache_control) {
    return MayHit(cache_control) ? PeekMatchTokens(tenant, prompt_ids, imgs) : 0;
  }

  Glm5NextPagedOpenResult OpenSequence(int slot_idx, uint64_t req_id, uint64_t seq_id, const StateTenant& base_tenant,
                                       std::span<const int> prompt_ids, const std::vector<Image>& imgs,
                                       uint32_t /*max_new_tokens*/, std::string_view cache_control, bool allow_hit,
                                    PrefixUse use = PrefixUse::Prompt, size_t shared_prefix_tokens = 0) {
    Glm5NextPagedOpenResult out;
    if (!BeginOpen(slot_idx, seq_id, out.error)) return out;
    out.effective_tenant = cache_control == "bypass" ? BypassTenant() : base_tenant;
    out.image_spans = Spans(imgs);
    Match match;
    if (allow_hit && MayHit(cache_control) && prompt_ids.size() > 1) {
      const auto ids = prompt_ids.first(prompt_ids.size() - 1);  // The last token must run to produce logits.
      const auto matches_tail = [&](const PageKey& key, size_t blocks) {
        return std::ranges::any_of(checkpoints_.OffGrid(), [&](const OffGridEntry& c) {
          return c.ids.size() / kKvPageTokens == blocks && c.last_full_key == key && MatchesPrompt(c, ids, imgs);
        });
      };
      const auto usable = [](const PageKey&, size_t) { return true; };
      ReloadSpilledPrefix(out.effective_tenant, ids, out.image_spans, matches_tail, usable);
      match = FindPagedMatch(out.effective_tenant, ids, imgs, out.image_spans, /*allow_reload=*/true, shared_prefix_tokens);
    }
    out.matched_tokens = match.tokens;
    out.admitted = AdmitAndBind(slot_idx, req_id, seq_id, out.effective_tenant, prompt_ids, out.image_spans,
                                out.matched_tokens, out.error, [&] { return RestoreCheckpoint(slot_idx, match); }, use);
    if (!out.admitted) out.matched_tokens = 0;
    checkpoints_.MarkSharedGridPrefix(seq_id, shared_prefix_tokens, out.matched_tokens);
    return out;
  }

  // Replaces old_seq_id with a new sequence (for example when images arrive late). Validates slot/sequence
  // preconditions and guarantees capacity before releasing old_seq_id, without running premature contraction
  // or spill eviction between release and open.
  template <class ResetFn>
  Glm5NextPagedReopenResult ReopenSequence(int slot_idx, uint64_t req_id, uint64_t old_seq_id, uint64_t new_seq_id,
                                           const StateTenant& base_tenant, std::span<const int> prompt_ids,
                                           const std::vector<Image>& imgs, uint32_t max_new_tokens,
                                           std::string_view cache_control, bool allow_hit, ResetFn&& before_open,
                                           PrefixUse use = PrefixUse::Prompt, size_t shared_prefix_tokens = 0) {
    Glm5NextPagedReopenResult res;
    if (slot_idx < 0 || size_t(slot_idx) >= MaxSlots() || new_seq_id == 0 || prompt_ids.empty() ||
        prompt_ids.size() > size_t(std::numeric_limits<int32_t>::max())) {
      res.error = "invalid or occupied KV slot or invalid sequence ID";
      return res;
    }
    const bool old_active = IsSequenceActive(old_seq_id);
    if (old_active ? storage_.FindSlot(old_seq_id) != slot_idx : !storage_.IsIdle(slot_idx)) {
      res.error = "invalid or occupied KV slot or invalid sequence ID";
      return res;
    }
    if (new_seq_id != old_seq_id && IsSequenceActive(new_seq_id)) {
      res.error = "duplicate sequence ID";
      return res;
    }
    DrainSpillCompletions();
    const auto spans = Spans(imgs);
    PrefixPlan plan{};
    uint32_t returned = 0;
    uint32_t need = 0;
    const auto replan = [&] {
      // A bypass matches 0 tokens, so its plan is the same for every tenant.
      const size_t matched = allow_hit ? PeekMatchLength(base_tenant, prompt_ids, imgs, cache_control) : 0u;
      plan = pool_.PlanPrefix(base_tenant, prompt_ids, spans, matched);
      if (plan.matched_nodes.size() < matched / kKvPageTokens) {
        pool_.TruncatePrefixPlan(plan, 0, prompt_ids.size());
      }
      // Count only pages held exclusively by old_seq_id that plan does not reuse as matched prefix pages;
      // otherwise a matched page with active_ref==1 would be double-counted as both matched and returned.
      returned = 0;
      if (IsSequenceActive(old_seq_id)) {
        for (int32_t pid : PageSpan(old_seq_id)) {
          if (pid < 0 || pool_.GetPageActiveRef(pid) != 1u) continue;
          if (std::ranges::find(plan.matched_page_ids, pid) != plan.matched_page_ids.end()) continue;
          ++returned;
        }
      }
      need = plan.new_pages_needed > returned ? plan.new_pages_needed - returned : 0u;
    };
    const auto fits = [&] {
      const size_t rem_active = pool_.ActiveSequenceCount() - (IsSequenceActive(old_seq_id) ? 1u : 0u);
      if (pool_.MaxActiveSequences() > 0 && rem_active >= pool_.MaxActiveSequences()) return false;
      if (admission_.QueueSize() > 0 && (rem_active > 0 || pool_.Counts().spilling_pages > 0)) return false;
      return RoomForPlan(plan) + returned >= plan.new_pages_needed;
    };

    replan();
    if (!FitsPool(plan, res.error)) return res;
    if (need > 0) {
      ExpandIfLow(need, plan.cold_matched_pages);
      replan();
    }
    if (!fits() && FlushPendingPageSpills()) {
      replan();
      if (need > 0) {
        EnsurePagesOrExpand(need, plan.cold_matched_pages);
        replan();
      }
    }
    if (!fits()) {
      RefuseBusy(req_id, res.error);
      return res;
    }

    // Release old_seq_id's pages directly (preserving canonical cached blocks so matched prefix pages survive)
    // and defer metadata cleanup + contraction until after OpenSequence binds new_seq_id's pages.
    struct OldMetadataCleanup {
      Glm5NextPagedKvManager* mgr;
      uint64_t old_seq;
      bool active;
      ~OldMetadataCleanup() {
        if (!active) return;
        try {
          // old_seq is already inactive in pool_; this clears admit_order_/written_tokens_ and runs
          // contraction/pruning safely while unwinding from an exception.
          mgr->ReleaseSequence(-1, old_seq, /*keep_in_cache=*/false);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "glm5next paged kv: reopen cleanup failed: %s\n", e.what());
        } catch (...) {
          std::fprintf(stderr, "glm5next paged kv: reopen cleanup failed with unknown exception\n");
        }
      }
    } cleanup{this, old_seq_id, false};

    if (old_active) {
      pool_.ReleaseSequence(old_seq_id, /*keep_in_cache=*/true);
      cleanup.active = true;
      checkpoints_.ReclaimEvicted(pool_);
    }
    storage_.Detach(slot_idx, old_seq_id);
    res.old_released = true;

    before_open();
    auto opened = OpenSequence(slot_idx, req_id, new_seq_id, base_tenant, prompt_ids, imgs, max_new_tokens,
                               cache_control, allow_hit, use, shared_prefix_tokens);
    cleanup.active = false;
    if (old_active && !(opened.admitted && new_seq_id == old_seq_id)) {
      ReleaseSequence(-1, old_seq_id, /*keep_in_cache=*/false);
    }
    res.admitted = opened.admitted;
    res.matched_tokens = opened.matched_tokens;
    res.effective_tenant = opened.effective_tenant;
    res.image_spans = std::move(opened.image_spans);
    res.error = std::move(opened.error);
    return res;
  }

  // Keeps the KDA state after ids (and the rows of a partial last page) for later prompts.
  void CaptureCheckpoint(int slot_idx, uint64_t seq_id, const StateTenant& eff_tenant, std::span<const int> ids,
                         const std::vector<Image>& imgs, bool refresh, size_t shared_prefix_tokens = 0) {
    PruneOrphans();
    if (ids.empty() || !IsImageSafe(ids.size(), imgs)) return;
    if (ids.size() % kKvPageTokens == 0) {
      CaptureGridCheckpoint(slot_idx, seq_id, ids.size() / kKvPageTokens - 1, refresh);
      if (ids.size() == shared_prefix_tokens) checkpoints_.MarkSharedGridPrefix(seq_id, ids.size(), ids.size());
    } else {
      CaptureOffGridCheckpoint(slot_idx, seq_id, eff_tenant, ids, imgs, refresh, ids.size() == shared_prefix_tokens);
    }
  }

 private:
  static constexpr PagedKvSegmentLimits kLimits{
      .default_pages_per_segment = crucible::glm5next::kGlm5NextKvDefaultPagesPerSegment,
      .max_pages_per_segment = crucible::glm5next::kGlm5NextKvMaxPagesPerSeg,
      .max_segments = crucible::glm5next::kGlm5NextKvMaxSegments};

  Glm5NextPagedKvManager(const crucible::glm5next::Glm5NextConfig& cfg,
                         const crucible::glm5next::Glm5NextPagedKvGeometry& geom, Glm5NextPagedStorage& storage,
                         const Glm5NextPagedKvOptions& opts)
      : Coordinator(Glm5NextPagedKvPolicy(storage, opts.mtp_enabled),
                    MakePagedKvConfig(opts, geom, kLimits, "glm5next-v1"),
                    geom.kda_checkpoint_bytes, opts.cache_budget_bytes),
        cfg_(cfg),
        geom_(geom),
        device_(storage),
        mtp_enabled_(opts.mtp_enabled) {}

  static bool MayHit(std::string_view cache_control) { return cache_control != "bypass" && cache_control != "refresh"; }
  static bool StartsWith(std::span<const int> ids, std::span<const int> prefix) {
    return prefix.size() <= ids.size() && std::equal(prefix.begin(), prefix.end(), ids.begin());
  }
  std::vector<ImageSpanDesc> Spans(const std::vector<Image>& imgs) const {
    return ToGlm5NextImageSpanDescs(imgs, cfg_.vision);
  }
  // No image spans the boundary at n tokens.
  bool IsImageSafe(size_t n, const std::vector<Image>& imgs) const {
    return crucible::glm5next::ClampGlm5NextCachedTokens(n, imgs, cfg_.vision) == n;
  }
  bool MatchesPrompt(const OffGridEntry& c, std::span<const int> ids, const std::vector<Image>& imgs) const {
    return StartsWith(ids, c.ids) &&
           crucible::glm5next::Glm5NextImagesPrefixMatch(c.images, imgs, cfg_.vision, c.ids.size());
  }

  void CaptureGridCheckpoint(int slot_idx, uint64_t seq_id, size_t block, bool refresh) {
    const auto existing = pool_.GetGdpCheckpoint(seq_id, block);
    if (existing && !refresh && checkpoints_.FindGrid(existing->checkpoint_id)) return;
    std::vector<uint8_t> kda(geom_.kda_checkpoint_bytes);
    device_.ExtractKdaCheckpoint(slot_idx, kda.data());
    const uint32_t node = pool_.SequenceBlockNode(seq_id, block);
    if (node == kInvalidTreeNode) return;
    const uint64_t id = checkpoints_.NextGridId();
    const uint64_t prior = existing ? existing->checkpoint_id : 0;
    const uint64_t keep_ids[1]{prior};
    checkpoints_.StoreGrid(id, std::move(kda), node, (block + 1) * kKvPageTokens,
                           prior ? std::span<const uint64_t>(keep_ids) : std::span<const uint64_t>{});
    if (pool_.AttachGdpCheckpoint(seq_id, block, id, geom_.kda_checkpoint_bytes)) {
      if (prior) checkpoints_.EraseGrid(prior);
      return;
    }
    checkpoints_.EraseGrid(id);
  }

  void CaptureOffGridCheckpoint(int slot_idx, uint64_t seq_id, const StateTenant& tenant, std::span<const int> ids,
                                const std::vector<Image>& imgs, bool refresh, bool shared) {
    const size_t n = ids.size();
    const int page = int(n / kKvPageTokens), rem = int(n % kKvPageTokens);
    auto images = crucible::glm5next::ExtractGlm5NextCachedImageMeta(imgs, cfg_.vision, n);
    const size_t tail_bytes = geom_.PartialTailBytes(page, rem, mtp_enabled_);
    const size_t charge = geom_.kda_checkpoint_bytes + tail_bytes + ids.size_bytes() + sizeof(OffGridEntry);
    const auto last_full_key = [&] {
      return page > 0 ? pool_.SequenceBlockKey(seq_id, size_t(page) - 1) : std::nullopt;
    };
    const auto extract = [&](OffGridEntry& c) {
      c.kda_bytes.resize(geom_.kda_checkpoint_bytes);
      c.tail_bytes.resize(tail_bytes);
      device_.ExtractKdaCheckpoint(slot_idx, c.kda_bytes.data());
      device_.TransferPartialTail(slot_idx, page, rem, c.tail_bytes.data(), /*restore=*/false, mtp_enabled_);
    };
    auto& entries = checkpoints_.OffGrid();
    const auto same = std::ranges::find_if(entries, [&](const OffGridEntry& c) {
      return c.tenant == tenant && c.ids.size() == n && StartsWith(ids, c.ids) &&
             crucible::glm5next::Glm5NextCachedImageMetaPrefixMatch(c.images, images, n);
    });
    if (same != entries.end()) {
      checkpoints_.TouchOffGrid(same, shared);
      if (!same->last_full_key) same->last_full_key = last_full_key();
      if (refresh) extract(*same);
      return;
    }
    auto key = last_full_key();
    checkpoints_.EvictForOffGrid(charge, key, ids);
    OffGridEntry entry{.tenant = tenant,
                       .ids = {ids.begin(), ids.end()},
                       .images = std::move(images),
                       .last_full_key = std::move(key),
                       .kda_bytes = {},
                       .tail_bytes = {},
                       .charge = charge};
    extract(entry);
    checkpoints_.InsertOffGrid(std::move(entry), shared);
  }

  bool RestoreCheckpoint(int slot_idx, const Match& match) {
    if (match.off_grid) {
      auto& entry = **match.off_grid;
      device_.RestoreKdaCheckpoint(slot_idx, entry.kda_bytes.data());
      if (const int rem = int(match.tokens % kKvPageTokens); rem > 0) {
        device_.TransferPartialTail(slot_idx, int(match.tokens / kKvPageTokens), rem, entry.tail_bytes.data(),
                                    /*restore=*/true, mtp_enabled_);
      }
      checkpoints_.TouchOffGrid(*match.off_grid);
      return true;
    }
    const auto* kda = checkpoints_.FindGrid(match.grid_id);
    if (!kda) return false;
    device_.RestoreKdaCheckpoint(slot_idx, kda->data());
    checkpoints_.TouchGrid(match.grid_id);
    return true;
  }

  // ids: the prompt without its last token. allow_reload: read a grid payload from disk when only its page is resident.
  Match FindPagedMatch(const StateTenant& tenant, std::span<const int> ids, const std::vector<Image>& imgs,
                       std::span<const ImageSpanDesc> spans, bool allow_reload, size_t shared_prefix_tokens = 0) {
    const PrefixPlan plan = pool_.PlanPrefix(tenant, ids, spans);
    const size_t full_pages = plan.matched_nodes.size();
    Match best;
    auto& entries = checkpoints_.OffGrid();
    for (auto it = entries.begin(); it != entries.end(); ++it) {
      const size_t n = it->ids.size(), pages = n / kKvPageTokens;
      if ((n <= best.tokens && n != shared_prefix_tokens) || pages > full_pages || it->tenant != tenant) continue;
      if (!MatchesPrompt(*it, ids, imgs) || !IsImageSafe(n, imgs)) continue;
      // The tail and the KDA state continue the full pages below them, so those pages must be the ones of the capture.
      // A tail inside the first page has no full page to check.
      if (pages > 0 && it->last_full_key &&
          it->last_full_key->prefix_block_hash != plan.matched_hashes[pages - 1]) continue;
      if (n == shared_prefix_tokens) checkpoints_.MarkSharedOffGrid(*it);
      if (n > best.tokens) best = {.tokens = n, .off_grid = it, .grid_id = 0};
    }
    // Host state has its own budget. A page can still be resident after its checkpoint left RAM.
    for (size_t b = full_pages; b-- > 0;) {
      const size_t n = (b + 1) * kKvPageTokens;
      if (n <= best.tokens) break;
      if (!IsImageSafe(n, imgs)) continue;
      const auto meta = pool_.GetNodeGdpCheckpoint(plan.matched_nodes[b]);
      if (meta && checkpoints_.FindGrid(meta->checkpoint_id)) {
        return {.tokens = n, .off_grid = {}, .grid_id = meta->checkpoint_id};
      }
      if (!SpillStore() || !allow_reload) continue;
      const PageKey key{tenant, plan.matched_hashes[b],
                        ComputeBlockImageDigest(spans, b * kKvPageTokens, kKvPageTokens)};
      std::vector<uint8_t> bytes;
      if (!SpillStore()->TryReloadGdpCheckpoint(key, bytes, geom_.kda_checkpoint_bytes)) continue;
      // Store optionally while pinning best.off_grid before attaching to pool_, so an over-budget
      // reload or failed attach neither evicts best.off_grid nor leaves a dangling pool checkpoint ID.
      const uint64_t id = checkpoints_.NextGridId();
      const OffGridEntry* keep = best.off_grid ? &**best.off_grid : nullptr;
      if (!checkpoints_.StoreGrid(id, std::move(bytes), plan.matched_nodes[b], n, {}, /*optional=*/true, keep)) {
        continue;
      }
      if (pool_.AttachGdpCheckpointByKey(key, uint32_t(n), id, geom_.kda_checkpoint_bytes)) {
        return {.tokens = n, .off_grid = {}, .grid_id = id};
      }
      checkpoints_.EraseGrid(id);
    }
    return best;
  }

  crucible::glm5next::Glm5NextConfig cfg_;
  crucible::glm5next::Glm5NextPagedKvGeometry geom_;
  Glm5NextPagedStorage& device_;
  bool mtp_enabled_;
};

}  // namespace crucible::ffi::glm5next
