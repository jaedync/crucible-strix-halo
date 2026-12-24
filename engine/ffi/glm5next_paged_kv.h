// Shared unified dynamic paged KV pool, chunked GPU segment controller, async SSD spill/reload,
// strict FIFO admission, live LIFO preemption, and schema_version=1 telemetry for GLM-5.3-Flash.
// Pure-host (zero HIP dependency): drives both CPU tests and libcrucible_glm5next.so GPU sessions.
#pragma once

#include "../model/glm5next/config.h"
#include "../model/glm5next/kv_pool_layout.h"
#include "../model/glm5next/vision_cache.h"
#include "../runtime/kv_page_pool.h"
#include "../runtime/kv_pool_release.h"
#include "../runtime/kv_spill_policy.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/sha256.h"
#include "../runtime/tenant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <functional>
#include <iomanip>
#include <list>
#include <locale>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace crucible::ffi::glm5next {

struct Glm5NextPrefillStep {
  size_t rows = 0;
  bool split_for_frontier = false;
  bool should_yield_after = false;
};

// Plans one sub-pass inside Glm5NextGpuSession::Prefill while capping each call at `yield_at`
// (start + pass_rows) so sub-chunk checkpoint intervals still yield cooperatively every <= pass_rows.
inline Glm5NextPrefillStep PlanGlm5NextPrefillStep(size_t off, size_t prompt_len, size_t pass_rows, size_t yield_at,
                                                   size_t next_capture, bool has_images) noexcept {
  size_t n = std::min(pass_rows, prompt_len > off ? prompt_len - off : 0u);
  if (!has_images && yield_at > off && yield_at < off + n) n = yield_at - off;
  const bool split = next_capture > off && next_capture < off + n;
  if (split) n = next_capture - off;
  const size_t after = off + n;
  const bool is_last = (after >= prompt_len);
  const bool should_yield = !is_last && after >= yield_at && !has_images;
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

struct Glm5NextSessionTelemetryItem {
  uint64_t request_id = 0;
  uint64_t pool_seq_id = 0;
  const char* state = "prefill";
  uint64_t prompt_tokens = 0;
  uint64_t generated_tokens = 0;
  uint32_t spilled_pages = 0;
  double age_s = 0.0;
};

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

inline std::vector<ImageSpanDesc> ToGlm5NextImageSpanDescs(const std::vector<crucible::glm5next::Glm5NextImageInput>& imgs,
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

class Glm5NextPagedKvManager {
  using Clock = std::chrono::steady_clock;

  struct OffGridCheckpoint {
    StateTenant tenant{};
    std::vector<int> ids;
    std::vector<crucible::glm5next::Glm5NextCachedImageMeta> images;
    std::optional<PageKey> last_full_key;
    std::vector<uint8_t> kda_bytes;
    std::vector<uint8_t> tail_bytes;
    size_t charge = 0;
  };

 public:
  enum class CommitOutcome { Ok, SelfPaused, SingleSessionCeiling };

  Glm5NextPagedKvManager(const crucible::glm5next::Glm5NextConfig& cfg, Glm5NextPagedStorage& storage,
                         Glm5NextPagedKvOptions opts)
      : cfg_(cfg),
        geom_(crucible::glm5next::ComputeGlm5NextPagedKvGeometry(cfg)),
        storage_(storage),
        opts_(std::move(opts)),
        start_time_(Clock::now()),
        reserve_bytes_(opts_.reserve_bytes),
        cache_budget_bytes_(opts_.cache_budget_bytes),
        idle_shrink_seconds_(opts_.idle_shrink_seconds >= 0.0 ? opts_.idle_shrink_seconds : 45.0) {
    const uint32_t pps =
        std::clamp<uint32_t>(opts_.pages_per_segment ? opts_.pages_per_segment
                                                     : crucible::glm5next::kGlm5NextKvDefaultPagesPerSegment,
                             1u, crucible::glm5next::kGlm5NextKvMaxPagesPerSeg);
    const uint32_t max_s =
        std::clamp<uint32_t>(opts_.max_segments ? opts_.max_segments : 1u, 1u, crucible::glm5next::kGlm5NextKvMaxSegments);
    const uint32_t min_s = std::clamp<uint32_t>(opts_.min_segments ? opts_.min_segments : 1u, 1u, max_s);
    const uint32_t init_s = std::clamp<uint32_t>(opts_.initial_segments ? opts_.initial_segments : min_s, min_s, max_s);

    KvPagePoolConfig pcfg;
    pcfg.cold_max_idle_seconds = opts_.cold_max_idle_seconds;
    pcfg.pages_per_segment = pps;
    pcfg.min_segments = min_s;
    pcfg.initial_segments = init_s;
    pcfg.max_segments = max_s;
    pcfg.total_pages = init_s * pps;
    pcfg.page_bytes = geom_.page_payload_bytes;
    pcfg.max_active_sequences = opts_.max_slots;
    pcfg.spill.daily_write_cap_bytes = DailyWriteBytes(opts_.state_disk_write_gib_per_day);
    pcfg.spill.max_rate_bytes_per_sec = uint64_t(256) << 20;
    pcfg.spill.burst_bytes = uint64_t(512) << 20;
    pcfg.spill.max_pending_pages = 256;
    pcfg.spill.max_pending_bytes = uint64_t(128) << 20;
    pcfg.spill.thermal_gate_enabled = opts_.state_disk_max_temp_c > 0;
    pcfg.spill.max_nvme_temp_c = opts_.state_disk_max_temp_c;

    kv_pool_ = std::make_unique<KvPagePool>(pcfg);
    admission_ = std::make_unique<FifoAdmissionController>(*kv_pool_);
    NotePoolBytes();
    // GPU counters refresh on a background thread, never on the decode thread.
    pressure_.StartGpuSampler();

    if (!opts_.state_dir.empty()) {
      crucible::nemochonk::SpillStoreConfig scfg;
      scfg.state_dir = opts_.state_dir;
      scfg.max_disk_bytes = uint64_t(std::max(1, opts_.state_disk_gib)) << 30;
      scfg.write_delay_ms = uint32_t(std::max(0, opts_.state_disk_write_delay_ms));
      scfg.page_payload_bytes = geom_.page_payload_bytes;
      scfg.runtime_identity = crucible::nemochonk::KvPageSpillStore::ComputeRuntimeIdentity(
          opts_.spill_identity.empty() ? "glm5next-v1" : opts_.spill_identity);
      spill_store_ = crucible::nemochonk::KvPageSpillStore::Open(std::move(scfg));
      if (spill_store_ && pcfg.spill.thermal_gate_enabled) {
        thermal_.Configure(spill_store_->PageDirectory());
        thermal_.StartSampler();
      }
      if (spill_store_) {
        const PoolClock init_clk = NowClock();
        kv_pool_->RestoreDailyWrittenBytes(init_clk.day_id, spill_store_->ReadDailyLedger(init_clk.day_id));
      }
    }
    slot_seq_map_.assign(std::max<size_t>(1u, size_t(opts_.max_slots)), 0);
  }

  ~Glm5NextPagedKvManager() { FlushSpillsOnClose(*this); }

  Glm5NextPagedKvManager(const Glm5NextPagedKvManager&) = delete;
  Glm5NextPagedKvManager& operator=(const Glm5NextPagedKvManager&) = delete;

  const KvPagePool& Pool() const noexcept { return *kv_pool_; }
  KvPagePool& Pool() noexcept { return *kv_pool_; }
  const crucible::glm5next::Glm5NextPagedKvGeometry& Geom() const noexcept { return geom_; }
  crucible::nemochonk::KvPageSpillStore* SpillStore() noexcept { return spill_store_.get(); }
  uint32_t MaxSlots() const noexcept { return opts_.max_slots; }
  bool PressureCeiling() const noexcept { return pressure_ceiling_; }
  size_t KdaStoreSizeForTest() const noexcept { return kda_store_.size(); }
  size_t KdaLruSizeForTest() const noexcept { return kda_lru_.size(); }
  size_t OffGridCheckpointCountForTest() const noexcept { return off_grid_ckpts_.size(); }
  size_t HostCheckpointBytesForTest() const noexcept {
    return kda_store_.size() * geom_.kda_checkpoint_bytes + off_grid_used_bytes_;
  }

  void SetNvmeTempOverrideForTest(std::optional<double> temp_c) { thermal_.SetOverride(temp_c); }
  crucible::nemochonk::NvmeThermalReader& ThermalReaderForTest() noexcept { return thermal_; }
  void SetHostPressureOverrideForTest(std::optional<crucible::nemochonk::HostPressureSample> sample) {
    pressure_.SetOverrideForTest(sample);
  }
  void SetHostPressureProbeForTest(std::function<crucible::nemochonk::HostPressureSample()> hook) {
    pressure_.SetProbeHookForTest(std::move(hook));
  }
  void SetIdleShrinkSecondsForTest(double seconds) { idle_shrink_seconds_ = seconds; }
  void AdvanceTimeForTest(std::chrono::seconds delta) { start_time_ -= delta; }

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

  void FlushSpills() {
    if (!spill_store_) return;
    FlushColdSpills(*kv_pool_, *spill_store_, /*include_probation=*/false,
                    [this](size_t n) { return EnqueueProvenWriteThroughs(n); },
                    [this] { DrainSpillCompletions(); });
  }

  void TickMaintenance() {
    NotePoolBytes();
    DrainSpillCompletions();
    EnqueueProvenWriteThroughs();
    MaybeContractSegments();
  }

  std::span<const int32_t> PageSpan(uint64_t seq_id) const {
    const auto v = kv_pool_->GetPageTableView(seq_id);
    return {v.page_ids, size_t(std::max(0, v.num_pages))};
  }

  size_t CachedBytes() const noexcept {
    const auto counts = kv_pool_->Counts();
    size_t bytes = size_t(counts.cold_cached_pages) * geom_.page_payload_bytes;
    bytes += kda_store_.size() * geom_.kda_checkpoint_bytes;
    bytes += off_grid_used_bytes_;
    return bytes;
  }

  size_t PeekMatchTokens(const StateTenant& base_tenant, std::span<const int> ids,
                         const std::vector<crucible::glm5next::Glm5NextImageInput>& imgs) {
    if (ids.size() <= 1) return 0;
    const auto img_spans = ToGlm5NextImageSpanDescs(imgs, cfg_.vision);
    auto best_off = off_grid_ckpts_.end();
    uint64_t best_full_cid = 0;
    return FindPagedMatch(base_tenant, ids.first(ids.size() - 1), imgs, img_spans, best_off, best_full_cid);
  }

  Glm5NextPagedOpenResult OpenSequence(int slot_idx, uint64_t req_id, uint64_t seq_id,
                                       const StateTenant& base_tenant, std::span<const int> prompt_ids,
                                       const std::vector<crucible::glm5next::Glm5NextImageInput>& imgs,
                                       uint32_t max_new_tokens, std::string_view cache_control, bool allow_hit) {
    Glm5NextPagedOpenResult out;
    if (slot_idx < 0 || size_t(slot_idx) >= slot_seq_map_.size() || slot_seq_map_[size_t(slot_idx)] || !seq_id) {
      out.error = "invalid or occupied KV slot or invalid sequence ID";
      return out;
    }
    DrainSpillCompletions();
    const bool bypass = (cache_control == "bypass");
    const bool refresh = (cache_control == "refresh");
    const StateTenant eff_tenant = bypass ? EphemeralBypassTenant(++bypass_nonce_) : base_tenant;
    auto img_spans = ToGlm5NextImageSpanDescs(imgs, cfg_.vision);
    out.effective_tenant = eff_tenant;
    out.image_spans = img_spans;

    // Reload spilled prefix blocks from --state-dir before planning so prefix hits reuse disk pages.
    const auto counts_pre = kv_pool_->Counts();
    if (allow_hit && !bypass && !refresh && spill_store_ &&
        prompt_ids.size() > crucible::glm5next::kGlm5NextKvPageTokens &&
        (counts_pre.free_pages > 0 || counts_pre.cold_cached_pages > 0 || kv_pool_->CanExpandSegment())) {
      ReloadSpilledPrefixPages(eff_tenant, prompt_ids.first(prompt_ids.size() - 1), img_spans, imgs);
    }

    auto best_off = off_grid_ckpts_.end();
    uint64_t best_full_cid = 0;
    size_t matched = 0;
    if (allow_hit && !bypass && !refresh && prompt_ids.size() > 1) {
      matched = FindPagedMatch(eff_tenant, prompt_ids.first(prompt_ids.size() - 1), imgs, img_spans, best_off,
                               best_full_cid, /*allow_reload=*/true);
    }

    // Strict FIFO admission + dynamic segment expansion before refusing.
    const PrefixPlan plan = kv_pool_->PlanPrefix(eff_tenant, prompt_ids, img_spans, matched);
    if (plan.total_pages_needed > kv_pool_->MaxTotalPages()) {
      out.error = "glm5next: prompt exceeds unified KV pool capacity";
      return out;
    }
    NotePoolBytes();
    if (NeedsLowWaterExpand(plan.new_pages_needed, plan.cold_matched_pages)) {
      EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
    }

    auto try_open = [&]() -> AdmitStatus {
      if (admission_->QueueSize() > 0 && kv_pool_->ActiveSequenceCount() > 0) {
        return AdmitStatus::Queued;
      }
      const auto counts = kv_pool_->Counts();
      const uint32_t evictable_cold =
          counts.cold_cached_pages >= plan.cold_matched_pages ? (counts.cold_cached_pages - plan.cold_matched_pages) : 0;
      const uint64_t avail = uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(evictable_cold);
      if (avail < uint64_t(plan.new_pages_needed)) {
        return AdmitStatus::Queued;
      }
      const PoolClock clk = NowClock();
      const uint64_t next_order = admit_seq_ + 1u;
      if (!kv_pool_->OpenSequence(seq_id, eff_tenant, prompt_ids, img_spans, clk, next_order, nullptr, matched,
                                  /*canonicalize_unmatched=*/false)) {
        return AdmitStatus::Queued;
      }
      admit_seq_ = next_order;
      seq_admit_order_[seq_id] = next_order;
      ReclaimEvictedKdaCheckpoints();
      return AdmitStatus::Admitted;
    };

    AdmitStatus st = try_open();
    if (st != AdmitStatus::Admitted && spill_store_ &&
        WaitForAdmissionSpills(*kv_pool_, *spill_store_, plan, [this] { DrainSpillCompletions(); })) {
      EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
      st = try_open();
    }
    if (st != AdmitStatus::Admitted) {
      pressure_ceiling_ = true;
      out.error = "kv_pool_busy: waiting for unified KV pages (req=" + std::to_string(req_id) + ")";
      return out;
    }

    // H4: RAII rollback guard guarantees zero leaked KvPagePool pages/sequences or slot bindings
    // if storage_.BindSlotPages, RestoreKdaCheckpoint, or TransferPartialTail throws.
    bool committed = false;
    struct OpenRollbackGuard {
      Glm5NextPagedKvManager* self;
      int slot_idx;
      uint64_t seq_id;
      bool* committed;
      ~OpenRollbackGuard() {
        if (*committed) return;
        try {
          if (self->IsSequenceActive(seq_id)) {
            self->prune_recheck_ = true;
            self->kv_pool_->ReleaseSequence(seq_id, /*keep_in_cache=*/false);
            self->ReclaimEvictedKdaCheckpoints();
            self->PruneOrphanedOffGridCheckpoints();
          }
          self->seq_admit_order_.erase(seq_id);
          self->seq_written_tokens_.erase(seq_id);
          if (slot_idx >= 0 && size_t(slot_idx) < self->slot_seq_map_.size() &&
              self->slot_seq_map_[size_t(slot_idx)] == seq_id) {
            self->slot_seq_map_[size_t(slot_idx)] = 0;
          }
          if (slot_idx >= 0) {
            self->storage_.BindSlotPages(slot_idx, {});
          }
        } catch (...) {
        }
      }
    } rollback_guard{this, slot_idx, seq_id, &committed};

    slot_seq_map_[size_t(slot_idx)] = seq_id;
    storage_.BindSlotPages(slot_idx, PageSpan(seq_id));
    if (matched > 0) {
      if (best_off != off_grid_ckpts_.end()) {
        storage_.RestoreKdaCheckpoint(slot_idx, best_off->kda_bytes.data());
        const int page_idx = int(matched / kKvPageTokens);
        const int rem = int(matched % kKvPageTokens);
        if (rem > 0) {
          storage_.TransferPartialTail(slot_idx, page_idx, rem, best_off->tail_bytes.data(), /*restore=*/true,
                                       opts_.mtp_enabled);
        }
        off_grid_ckpts_.splice(off_grid_ckpts_.begin(), off_grid_ckpts_, best_off);
      } else if (best_full_cid != 0 && kda_store_.contains(best_full_cid)) {
        storage_.RestoreKdaCheckpoint(slot_idx, kda_store_.at(best_full_cid).data());
        TouchKdaPayload(best_full_cid);
      } else {
        matched = 0;
      }
    }
    TouchHighUsageIfNeeded();
    seq_written_tokens_[seq_id] = matched;
    out.admitted = true;
    out.matched_tokens = matched;
    committed = true;
    return out;
  }

  // H5: Pre-checks admission for a replacement sequence (e.g. legacy AttachImages) before discarding
  // `old_seq_id`, preserving `old_seq_id` intact on refusal; if reopened post-release fails, signals
  // `old_released = true` so callers can fail-closed without leaving an unbound live request.
  template <class ResetFn>
  Glm5NextPagedReopenResult ReopenSequence(int slot_idx, uint64_t req_id, uint64_t old_seq_id, uint64_t new_seq_id,
                                           const StateTenant& base_tenant, std::span<const int> prompt_ids,
                                           const std::vector<crucible::glm5next::Glm5NextImageInput>& imgs,
                                           uint32_t max_new_tokens, std::string_view cache_control, bool allow_hit,
                                           ResetFn&& before_open) {
    Glm5NextPagedReopenResult res;
    DrainSpillCompletions();
    const bool bypass = (cache_control == "bypass");
    const bool refresh = (cache_control == "refresh");
    const StateTenant eff_tenant = bypass ? EphemeralBypassTenant(bypass_nonce_ + 1u) : base_tenant;
    const auto img_spans = ToGlm5NextImageSpanDescs(imgs, cfg_.vision);
    auto best_off = off_grid_ckpts_.end();
    uint64_t best_full_cid = 0;
    size_t matched = 0;
    if (allow_hit && !bypass && !refresh && prompt_ids.size() > 1) {
      matched = FindPagedMatch(eff_tenant, prompt_ids.first(prompt_ids.size() - 1), imgs, img_spans, best_off,
                               best_full_cid);
    }
    const PrefixPlan plan = kv_pool_->PlanPrefix(eff_tenant, prompt_ids, img_spans, matched);
    if (plan.total_pages_needed > kv_pool_->MaxTotalPages()) {
      res.error = "glm5next: prompt exceeds unified KV pool capacity";
      return res;
    }

    const SequencePageBreakdown old_br =
        IsSequenceActive(old_seq_id) ? kv_pool_->GetSequencePageBreakdown(old_seq_id) : SequencePageBreakdown{};
    const uint64_t need_net =
        (uint64_t(plan.new_pages_needed) > uint64_t(old_br.private_pages))
            ? (uint64_t(plan.new_pages_needed) - uint64_t(old_br.private_pages))
            : 0u;
    if (need_net > 0 && NeedsLowWaterExpand(uint32_t(need_net), plan.cold_matched_pages)) {
      EnsurePagesOrExpand(uint32_t(need_net), plan.cold_matched_pages);
    }
    auto check_capacity = [&]() -> bool {
      if (admission_->QueueSize() > 0 && kv_pool_->ActiveSequenceCount() > 1) return false;
      const auto counts = kv_pool_->Counts();
      const uint32_t evictable_cold =
          counts.cold_cached_pages >= plan.cold_matched_pages ? (counts.cold_cached_pages - plan.cold_matched_pages) : 0;
      const uint64_t avail_after_release =
          uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(evictable_cold) + uint64_t(old_br.private_pages);
      return avail_after_release >= uint64_t(plan.new_pages_needed);
    };
    if (!check_capacity() && spill_store_ && kv_pool_->Counts().spilling_pages > 0) {
      spill_store_->Flush();
      DrainSpillCompletions();
      if (need_net > 0) EnsurePagesOrExpand(uint32_t(need_net), plan.cold_matched_pages);
    }
    if (!check_capacity()) {
      pressure_ceiling_ = true;
      res.error = "kv_pool_busy: waiting for unified KV pages (req=" + std::to_string(req_id) + ")";
      return res;
    }

    ReleaseSequence(slot_idx, old_seq_id, /*keep_in_cache=*/false);
    res.old_released = true;
    before_open();
    auto opened = OpenSequence(slot_idx, req_id, new_seq_id, base_tenant, prompt_ids, imgs, max_new_tokens,
                               cache_control, allow_hit);
    res.admitted = opened.admitted;
    res.matched_tokens = opened.matched_tokens;
    res.effective_tenant = opened.effective_tenant;
    res.image_spans = std::move(opened.image_spans);
    res.error = std::move(opened.error);
    return res;
  }

  void MarkWrittenTokens(uint64_t seq_id, size_t written_tokens) {
    const auto view = kv_pool_->GetPageTableView(seq_id);
    if (view.num_pages <= 0) return;
    const size_t clamped = std::min(written_tokens, size_t(std::max(0, view.token_count)));
    auto& w = seq_written_tokens_[seq_id];
    if (clamped > w) w = clamped;
  }

  size_t WrittenTokens(uint64_t seq_id) const noexcept {
    auto it = seq_written_tokens_.find(seq_id);
    return (it != seq_written_tokens_.end()) ? it->second : 0u;
  }

  size_t SequencePoolTokenCount(uint64_t seq_id) const noexcept {
    const auto view = kv_pool_->GetPageTableView(seq_id);
    return (view.num_pages > 0 && view.token_count > 0) ? size_t(view.token_count) : 0u;
  }

  void CanonicalizeCompletedBlocks(int slot_idx, uint64_t seq_id, size_t completed_blocks) {
    const size_t written_blocks = WrittenTokens(seq_id) / kKvPageTokens;
    const size_t safe_blocks = std::min(completed_blocks, written_blocks);
    if (safe_blocks == 0) return;
    if (kv_pool_->CanonicalizeCompletedBlocks(seq_id, safe_blocks) > 0) {
      storage_.BindSlotPages(slot_idx, PageSpan(seq_id));
    }
  }

  void CaptureCheckpoint(int slot_idx, uint64_t seq_id, const StateTenant& eff_tenant, std::span<const int> ids,
                         const std::vector<crucible::glm5next::Glm5NextImageInput>& imgs, bool refresh) {
    PruneOrphanedOffGridCheckpoints();
    if (ids.empty()) return;
    if (crucible::glm5next::ClampGlm5NextCachedTokens(ids.size(), imgs, cfg_.vision) != ids.size()) return;
    const size_t n = ids.size();
    const int rem = int(n % kKvPageTokens);
    if (rem == 0) {
      const size_t block_idx = n / kKvPageTokens - 1;
      const auto existing = kv_pool_->GetGdpCheckpoint(seq_id, block_idx);
      if (existing.has_value() && !refresh) {
        if (kda_store_.contains(existing->checkpoint_id)) return;
      }
      std::vector<uint8_t> kda(geom_.kda_checkpoint_bytes);
      storage_.ExtractKdaCheckpoint(slot_idx, kda.data());
      const uint64_t cid = ++next_kda_ckpt_id_;
      if (!kv_pool_->AttachGdpCheckpoint(seq_id, block_idx, cid, geom_.kda_checkpoint_bytes)) {
        return;
      }
      if (existing.has_value()) {
        EraseKdaPayload(existing->checkpoint_id);
      }
      StoreKdaPayload(cid, std::move(kda));
      return;
    }

    auto meta = crucible::glm5next::ExtractGlm5NextCachedImageMeta(imgs, cfg_.vision, n);
    const int page_idx = int(n / kKvPageTokens);
    const size_t tail_bytes_len = geom_.PartialTailBytes(page_idx, rem, opts_.mtp_enabled);
    const size_t charge = geom_.kda_checkpoint_bytes + tail_bytes_len + ids.size_bytes() + sizeof(OffGridCheckpoint);
    const size_t eff_budget = std::max<size_t>(cache_budget_bytes_, 2 * charge);
    if (charge > eff_budget) return;

    for (auto it = off_grid_ckpts_.begin(); it != off_grid_ckpts_.end(); ++it) {
      if (it->tenant == eff_tenant && it->ids.size() == n && PrefixMatches(it->ids, ids) &&
          crucible::glm5next::Glm5NextCachedImageMetaPrefixMatch(it->images, meta, n)) {
        off_grid_ckpts_.splice(off_grid_ckpts_.begin(), off_grid_ckpts_, it);
        if (!it->last_full_key.has_value() && n >= kKvPageTokens) {
          it->last_full_key = kv_pool_->SequenceBlockKey(seq_id, n / kKvPageTokens - 1);
        }
        if (refresh) {
          storage_.ExtractKdaCheckpoint(slot_idx, it->kda_bytes.data());
          it->tail_bytes.resize(tail_bytes_len);
          storage_.TransferPartialTail(slot_idx, page_idx, rem, it->tail_bytes.data(), /*restore=*/false,
                                       opts_.mtp_enabled);
        }
        return;
      }
    }
    EvictHostCheckpointsFor(charge, eff_budget, /*prefer_evict_off_grid=*/false);
    OffGridCheckpoint ckpt;
    ckpt.tenant = eff_tenant;
    ckpt.ids.assign(ids.begin(), ids.end());
    if (n >= kKvPageTokens) ckpt.last_full_key = kv_pool_->SequenceBlockKey(seq_id, n / kKvPageTokens - 1);
    ckpt.images = std::move(meta);
    ckpt.kda_bytes.resize(geom_.kda_checkpoint_bytes);
    ckpt.tail_bytes.resize(tail_bytes_len);
    ckpt.charge = charge;
    storage_.ExtractKdaCheckpoint(slot_idx, ckpt.kda_bytes.data());
    storage_.TransferPartialTail(slot_idx, page_idx, rem, ckpt.tail_bytes.data(), /*restore=*/false, opts_.mtp_enabled);
    off_grid_used_bytes_ += charge;
    off_grid_ckpts_.push_front(std::move(ckpt));
  }

  size_t PeekMatchLength(const StateTenant& tenant, std::span<const int> prompt_ids,
                         const std::vector<crucible::glm5next::Glm5NextImageInput>& imgs,
                         std::string_view cache_control) {
    if (prompt_ids.size() <= 1 || cache_control == "bypass" || cache_control == "refresh") return 0;
    const auto img_spans = ToGlm5NextImageSpanDescs(imgs, cfg_.vision);
    auto best_off = off_grid_ckpts_.end();
    uint64_t best_full_cid = 0;
    return FindPagedMatch(tenant, prompt_ids.first(prompt_ids.size() - 1), imgs, img_spans, best_off, best_full_cid);
  }

  uint64_t SequenceAdmitOrder(uint64_t seq_id) const noexcept {
    auto it = seq_admit_order_.find(seq_id);
    return (it != seq_admit_order_.end()) ? it->second : 0;
  }

  uint64_t AllocatableAndEvictablePages() const noexcept {
    return uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(kv_pool_->Counts().cold_cached_pages);
  }

  uint32_t PagesNeededToAppend(uint64_t seq_id, size_t extra_tokens) const noexcept {
    return kv_pool_->PagesNeededToAppend(seq_id, extra_tokens).value_or(0);
  }

  int SequenceRemainingInCurrentPage(uint64_t seq_id) const noexcept {
    const auto view = kv_pool_->GetPageTableView(seq_id);
    if (view.num_pages <= 0) return 0;
    const int cap = view.num_pages * int(kKvPageTokens);
    return std::max(0, cap - view.token_count);
  }

  bool IsPoolTight() const noexcept {
    return AllocatableAndEvictablePages() == 0 && (!kv_pool_->CanExpandSegment() || pressure_ceiling_);
  }

  // Non-preemptive dynamic expansion ahead of speculative verification so full 1+k accepted lengths
  // fit without stalling or preempting peer sequences for unverified draft tokens.
  bool TryExpandForSpeculativePages(uint32_t total_pages_needed) {
    if (total_pages_needed == 0) return false;
    DrainSpillCompletions();
    if (NeedsLowWaterExpand(total_pages_needed, 0)) {
      return EnsurePagesOrExpand(total_pages_needed, 0);
    }
    return false;
  }

  // Clamps a sequence's speculative draft count `desired_drafts` so `1 + k` tokens fit within
  // already-reserved base pages plus `avail_extra_pages`, deducting any extra pages consumed.
  int ClampSpeculativeDraftsToCapacity(uint64_t seq_id, int desired_drafts, uint64_t& avail_extra_pages) const noexcept {
    int k = std::clamp(desired_drafts, 0, int(kKvPageTokens) - 1);
    if (k <= 0) return 0;
    const uint32_t base_need = PagesNeededToAppend(seq_id, 1);
    const uint32_t spec_need = PagesNeededToAppend(seq_id, size_t(1 + k));
    const uint32_t extra = (spec_need > base_need) ? (spec_need - base_need) : 0u;
    if (uint64_t(extra) <= avail_extra_pages) {
      avail_extra_pages -= uint64_t(extra);
      return k;
    }
    // Hard pool ceiling: fit strictly inside current page (or base-reserved page when starting a new page).
    const int rem = SequenceRemainingInCurrentPage(seq_id);
    if (rem > 0) return std::min(k, rem - 1);
    // Starting at an exact page boundary with `base_need == 1` already reserved by PrepareDecodeSlots.
    return (base_need > 0) ? std::min(k, int(kKvPageTokens) - 1) : 0;
  }

  // Pre-step page reservation before mutating GPU KDA/KV state: expands segments or LIFO-pauses newer active
  // sequences while every sequence's KDA and KV state is still 100% clean and consistent.
  // `extra_reserved_pages` accounts for pages already promised to older peers in the same batch step.
  template <class PauseCallback>
  CommitOutcome EnsureCapacityForStep(uint64_t seq_id, size_t next_tokens, bool allow_preempt,
                                      PauseCallback&& on_pause_victim, uint32_t extra_reserved_pages = 0) {
    if (next_tokens == 0) return CommitOutcome::Ok;
    DrainSpillCompletions();
    const uint32_t need = kv_pool_->PagesNeededToAppend(seq_id, next_tokens).value_or(0);
    if (need == 0) return CommitOutcome::Ok;
    const uint32_t total_need = need + extra_reserved_pages;

    if (NeedsLowWaterExpand(total_need, 0)) EnsurePagesOrExpand(total_need, 0);
    uint64_t avail = AllocatableAndEvictablePages();
    if (avail < uint64_t(total_need) && spill_store_ && kv_pool_->Counts().spilling_pages > 0) {
      spill_store_->Flush();
      DrainSpillCompletions();
      EnsurePagesOrExpand(total_need, 0);
      avail = AllocatableAndEvictablePages();
    }
    if (avail < uint64_t(total_need) && allow_preempt) {
      pressure_ceiling_ = true;
      while (avail < uint64_t(total_need) && kv_pool_->ActiveSequenceCount() > 1) {
        const auto newest_seq = kv_pool_->NewestActiveSequence(0);
        if (!newest_seq.has_value()) break;
        if (*newest_seq == seq_id) {
          on_pause_victim(seq_id);
          if (IsSequenceActive(seq_id)) {
            PauseSequence(FindSlotForSeq(seq_id), seq_id, /*keep_in_cache=*/true);
          }
          return CommitOutcome::SelfPaused;
        }
        const uint64_t victim = *newest_seq;
        on_pause_victim(victim);
        if (IsSequenceActive(victim)) {
          PauseSequence(FindSlotForSeq(victim), victim, /*keep_in_cache=*/true);
        }
        avail = AllocatableAndEvictablePages();
      }
    }
    if (avail < uint64_t(total_need)) {
      pressure_ceiling_ = true;
      return CommitOutcome::SingleSessionCeiling;
    }
    return CommitOutcome::Ok;
  }

  // Commits newly generated tokens for an active sequence, expanding segments, promoting overflow pages,
  // and LIFO-pausing newer active sequences via `on_pause_victim(victim_seq_id)` if the hard ceiling is hit.
  template <class PauseCallback>
  CommitOutcome CommitDecodeTokens(int slot_idx, uint64_t seq_id, std::span<const int> committed, bool can_canonicalize,
                                   bool allow_preempt, PauseCallback&& on_pause_victim) {
    if (committed.empty()) return CommitOutcome::Ok;
    // M7: Each slot owns a single 64-token overflow page, so a commit batch may cross at most one page boundary.
    if (committed.size() > kKvPageTokens) {
      throw std::invalid_argument("glm5next paged kv: CommitDecodeTokens exceeds single 64-token overflow page");
    }
    DrainSpillCompletions();
    const auto prev = kv_pool_->GetPageTableView(seq_id);
    const int prev_pages = prev.num_pages;

    const uint32_t need = kv_pool_->PagesNeededToAppend(seq_id, committed.size()).value_or(0);
    if (need > 0 && NeedsLowWaterExpand(need, 0)) {
      EnsurePagesOrExpand(need, 0);
    }

    auto try_append = [&]() {
      // Copy overflow rows before a completed page can alias another sequence's page.
      const auto gr = kv_pool_->AppendTokens(seq_id, committed, NowClock(), /*canonicalize_completed=*/false);
      ReclaimEvictedKdaCheckpoints();
      return gr;
    };

    GrowResult gr = try_append();
    if (gr.status != GrowStatus::Ok && spill_store_ && kv_pool_->Counts().spilling_pages > 0) {
      spill_store_->Flush();
      DrainSpillCompletions();
      if (need > 0) EnsurePagesOrExpand(need, 0);
      gr = try_append();
    }

    if (gr.status != GrowStatus::Ok && allow_preempt) {
      pressure_ceiling_ = true;
      while (gr.status != GrowStatus::Ok && kv_pool_->ActiveSequenceCount() > 1) {
        const auto newest_seq = kv_pool_->NewestActiveSequence(0);
        if (!newest_seq.has_value()) break;
        if (*newest_seq == seq_id) {
          on_pause_victim(seq_id);
          if (IsSequenceActive(seq_id)) {
            PauseSequence(FindSlotForSeq(seq_id), seq_id, /*keep_in_cache=*/true);
          }
          return CommitOutcome::SelfPaused;
        }
        const uint64_t victim = *newest_seq;
        on_pause_victim(victim);
        // Ensure callback released victim from KvPagePool; if not, release here to prevent infinite loop.
        if (IsSequenceActive(victim)) {
          PauseSequence(FindSlotForSeq(victim), victim, /*keep_in_cache=*/true);
        }
        gr = try_append();
      }
    }

    if (gr.status != GrowStatus::Ok) {
      pressure_ceiling_ = true;
      return CommitOutcome::SingleSessionCeiling;
    }

    TouchHighUsageIfNeeded();
    if (gr.cow_copy.has_value()) {
      storage_.CopyPageRows(gr.cow_copy->dst_page_id, 0, gr.cow_copy->src_page_id, 0, int(gr.cow_copy->partial_len),
                            opts_.mtp_enabled);
    }
    const auto next = kv_pool_->GetPageTableView(seq_id);
    seq_written_tokens_[seq_id] = size_t(std::max(0, next.token_count));
    if (next.num_pages > prev_pages) {
      const int overflow_rows = std::min(next.token_count - prev_pages * int(kKvPageTokens), int(kKvPageTokens));
      if (overflow_rows > 0) {
        storage_.CopyOverflowToPage(slot_idx, next.page_ids[prev_pages], overflow_rows, opts_.mtp_enabled);
      }
    }
    if (can_canonicalize && prev.token_count / int(kKvPageTokens) != next.token_count / int(kKvPageTokens))
      kv_pool_->CanonicalizeCompletedBlocks(seq_id, size_t(next.token_count) / kKvPageTokens);
    storage_.BindSlotPages(slot_idx, PageSpan(seq_id));
    return CommitOutcome::Ok;
  }

  void PauseSequence(int slot_idx, uint64_t seq_id, bool keep_in_cache) {
    if (IsSequenceActive(seq_id)) {
      if (!keep_in_cache) prune_recheck_ = true;
      kv_pool_->ReleaseSequence(seq_id, keep_in_cache);
      kv_pool_->RecordPreemption();
      ReclaimEvictedKdaCheckpoints();
    }
    seq_admit_order_.erase(seq_id);
    seq_written_tokens_.erase(seq_id);
    UnbindSlot(slot_idx, seq_id);
    if (!keep_in_cache) PruneOrphanedOffGridCheckpoints();
  }

  void ReleaseSequence(int slot_idx, uint64_t seq_id, bool keep_in_cache) {
    if (IsSequenceActive(seq_id)) {
      if (!keep_in_cache) prune_recheck_ = true;
      kv_pool_->ReleaseSequence(seq_id, keep_in_cache);
      ReclaimEvictedKdaCheckpoints();
      EnqueueProvenWriteThroughs();
      if (spill_store_) {
        const uint32_t low_water = std::min<uint32_t>(std::max<uint32_t>(1u, kv_pool_->TotalPages() / 8u), 64u);
        if (kv_pool_->Counts().free_pages < low_water && kv_pool_->ColdLeafCount() > 0) {
          SpillColdPages(32);
        }
      }
    }
    seq_admit_order_.erase(seq_id);
    seq_written_tokens_.erase(seq_id);
    UnbindSlot(slot_idx, seq_id);
    MaybeContractSegments();
    PruneOrphanedOffGridCheckpoints();
  }

  size_t EnqueueProvenWriteThroughs(size_t max_pages = 64) {
    if (!spill_store_) return 0;
    DrainSpillCompletions();
    const PoolClock clk = NowClock();
    return KvSpillWriter{*kv_pool_, *spill_store_, clk, storage_, kda_store_}.Proven(max_pages);
  }

  uint32_t SpillColdPages(uint32_t max_pages) {
    if (!spill_store_ || max_pages == 0) return 0;
    DrainSpillCompletions();
    uint32_t enqueued_count = 0;
    const PoolClock clk = NowClock();
    for (uint32_t i = 0; i < max_pages; ++i) {
      if (kv_pool_->ColdLeafCount() == 0) break;
      const auto ev = kv_pool_->EvictOneColdLeaf(clk, /*allow_spill=*/true);
      if (!ev.evicted) break;
      auto spills = kv_pool_->DrainEnqueuedSpills();
      for (const auto& item : spills) {
        KvSpillWriter{*kv_pool_, *spill_store_, clk, storage_, kda_store_}.Evicted(item);
        ++enqueued_count;
      }
      ReclaimEvictedKdaCheckpoints();
      if (spills.empty() && ev.spill_decision != SpillDecision::Enqueue) break;
    }
    return enqueued_count;
  }

  // Pages that a new allocation can use without evicting cold cache. Cold pages count only while a
  // recent expansion hit the host-RAM reserve or a failed GTT allocation: while headroom permits,
  // the pool grows a segment rather than evict cached pages of live conversations. The backoff
  // keeps a pool at the ceiling from re-probing /proc on every page boundary.
  uint64_t ExpandAvailablePages(uint32_t cold_matched_pages) const noexcept {
    uint64_t avail = kv_pool_->AllocatableFreePages();
    if (ElapsedSeconds() < expand_backoff_until_s_) {
      const uint32_t cold = kv_pool_->Counts().cold_cached_pages;
      avail += cold >= cold_matched_pages ? cold - cold_matched_pages : 0;
    }
    return avail;
  }
  void NoteExpandCeiling() noexcept {
    pressure_ceiling_ = true;
    expand_backoff_until_s_ = ElapsedSeconds() + kExpandBackoffSeconds;
  }

  // Records the pool size for the GPU headroom check. No I/O.
  void NotePoolBytes() {
    pressure_.NotePoolBytes(uint64_t(kv_pool_->AllocatedSegments()) *
                            geom_.SegmentAllocBytes(kv_pool_->PagesPerSegment()));
  }

  bool NeedsLowWaterExpand(uint32_t need_pages, uint32_t cold_matched_pages) const noexcept {
    if (!kv_pool_->CanExpandSegment()) return false;
    const bool in_backoff = ElapsedSeconds() < expand_backoff_until_s_;
    uint64_t avail = kv_pool_->AllocatableFreePages();
    if (in_backoff) {
      const uint32_t cold = kv_pool_->Counts().cold_cached_pages;
      avail += cold >= cold_matched_pages ? cold - cold_matched_pages : 0;
      return avail < uint64_t(need_pages);
    }
    const uint32_t low_water = std::max<uint32_t>(1u, kv_pool_->PagesPerSegment() / 4u);
    return avail < uint64_t(need_pages) + uint64_t(low_water);
  }

  bool EnsurePagesOrExpand(uint32_t need_pages, uint32_t cold_matched_pages) {
    // H1: Finalize any drained retiring segment first so expansion is not blocked by an empty retiring tail.
    TryFinalizeRetiringSegment();
    bool expanded_any = false;
    const uint64_t seg_bytes = geom_.SegmentAllocBytes(kv_pool_->PagesPerSegment());
    const uint32_t low_water = std::max<uint32_t>(1u, kv_pool_->PagesPerSegment() / 4u);
    while (kv_pool_->CanExpandSegment()) {
      if (ExpandAvailablePages(cold_matched_pages) >= uint64_t(need_pages) + uint64_t(low_water)) break;
      // C2: Re-probe fresh host headroom on every expansion iteration.
      const auto ps = pressure_.ReadFresh();
      if (ps.valid && (ps.host_available_bytes < reserve_bytes_ || ps.host_available_bytes - reserve_bytes_ < seg_bytes)) {
        NoteExpandCeiling();
        break;
      }
      // MemAvailable can miss GPU allocations (LXC containers), so the GPU counters must agree too.
      const uint64_t pool_bytes = uint64_t(kv_pool_->AllocatedSegments()) * seg_bytes;
      if (!crucible::nemochonk::GpuMemHasRoomForSegment(ps, pool_bytes, seg_bytes, reserve_bytes_)) {
        NoteExpandCeiling();
        break;
      }
      // C3: Allocate device memory BEFORE mutating KvPagePool so OOM leaves pool state intact.
      const uint32_t next_seg_id = kv_pool_->NextExpandSegmentId();
      if (!storage_.TryAllocateSegment(next_seg_id)) {
        NoteExpandCeiling();
        break;
      }
      auto seg_id = kv_pool_->ExpandSegment();
      if (!seg_id.has_value() || *seg_id != next_seg_id) {
        storage_.Synchronize();
        storage_.FreeSegment(next_seg_id);
        break;
      }
      pressure_.Invalidate();
      NotePoolBytes();
      last_expand_s_ = ElapsedSeconds();
      last_high_usage_s_ = last_expand_s_;
      pressure_ceiling_ = false;
      expand_backoff_until_s_ = -1e9;
      expanded_any = true;
    }
    return expanded_any;
  }

  bool ShrinkTailSegmentNow(bool allow_spill_cold, ShrinkReason reason = ShrinkReason::Manual) {
    // The drain can free a segment that waited for disk writes. That is the one segment of this call.
    const uint32_t before = kv_pool_->AllocatedSegments();
    DrainSpillCompletions();
    if (kv_pool_->AllocatedSegments() < before) return true;
    if (kv_pool_->HasRetiringSegment()) return TryFinalizeRetiringSegment();
    if (!kv_pool_->CanShrinkTailSegment()) return false;
    const PoolClock clk = NowClock();
    // M3: Never transition cold pages into Spilling when --state-dir is not configured.
    const bool can_spill = allow_spill_cold && spill_store_ != nullptr;
    const auto sr = kv_pool_->BeginShrinkTailSegment(clk, can_spill, reason);
    if (!sr.started) return false;

    auto enqueued = kv_pool_->DrainEnqueuedSpills();
    if (spill_store_) {
      for (const auto& item : enqueued) {
        KvSpillWriter{*kv_pool_, *spill_store_, clk, storage_, kda_store_}.Evicted(item);
      }
    }
    if (!sr.relocations.empty()) {
      for (const auto& rel : sr.relocations) {
        storage_.CopyPageRows(rel.dst_page_id, 0, rel.src_page_id, 0, int(rel.rows), opts_.mtp_enabled);
      }
      for (uint64_t seq_id : sr.remapped_seq_ids) {
        const int slot_idx = FindSlotForSeq(seq_id);
        if (slot_idx >= 0) storage_.BindSlotPages(slot_idx, PageSpan(seq_id));
      }
    }
    ReclaimEvictedKdaCheckpoints();
    if (sr.ready_to_finalize) {
      // H3: Synchronize GPU BEFORE finalizing and freeing the retiring segment.
      return TryFinalizeRetiringSegment();
    }
    return false;
  }

  // #297: releases tail segments on demand, down to target_segments or the segments that active pages need.
  std::string ReleaseSegmentsJson(uint32_t target_segments) {
    std::string out =
        ReleaseKvSegments(*kv_pool_, target_segments, geom_.SegmentAllocBytes(kv_pool_->PagesPerSegment()),
                          [this] { return ShrinkTailSegmentNow(/*allow_spill_cold=*/false); });
    PruneOrphanedOffGridCheckpoints();
    return out;
  }

  void MaybeContractSegments() {
    if (kv_pool_->MaxSegments() <= kv_pool_->MinSegments()) return;
    if (kv_pool_->HasRetiringSegment()) {
      DrainSpillCompletions();
      TryFinalizeRetiringSegment();
      return;
    }
    kv_pool_->ExpireColdPages(ElapsedSeconds());
    TouchHighUsageIfNeeded();
    if (!kv_pool_->CanShrinkTailSegment()) return;
    const auto ps = pressure_.ReadFresh();
    const bool host_tight =
        (ps.valid && ps.host_available_bytes < reserve_bytes_) ||
        (ps.psi_some_avg10.has_value() && *ps.psi_some_avg10 >= 10.0);
    if (host_tight) {
      while (kv_pool_->CanShrinkTailSegment()) {
        if (!ShrinkTailSegmentNow(/*allow_spill_cold=*/false, ShrinkReason::Pressure)) break;
        const auto after = pressure_.ReadFresh();
        if (after.valid && after.host_available_bytes >= reserve_bytes_ &&
            (!after.psi_some_avg10.has_value() || *after.psi_some_avg10 < 10.0)) {
          break;
        }
      }
      return;
    }
    if (idle_shrink_seconds_ > 0.0 && ElapsedSeconds() - last_high_usage_s_ >= idle_shrink_seconds_) {
      // Each shrink restarts the idle timer.
      while (kv_pool_->CanIdleShrinkTailSegment() &&
             ShrinkTailSegmentNow(/*allow_spill_cold=*/false, ShrinkReason::Idle) && kv_pool_->IdleShrinkReleasesAll()) {
      }
    }
  }

  // Exact schema_version: 1 live KV pool telemetry JSON (zero prompt text, zero paths, zero tenant hashes).
  std::string StatusJson(std::string_view model_name, std::span<const Glm5NextSessionTelemetryItem> sessions,
                         size_t active_streams) {
    DrainSpillCompletions();
    const auto counts = kv_pool_->Counts();
    const auto& stats = kv_pool_->Stats();
    const auto segs = kv_pool_->SegmentSnapshots();
    const auto [probation_pages, protected_pages] = kv_pool_->ColdTierPageCounts();
    const uint32_t active_shared = kv_pool_->ActiveSharedPageCount();
    const uint64_t dedup_saved = kv_pool_->DedupSavedTokens();
    const auto ps = pressure_.Read();
    const double now_mono = ElapsedSeconds();
    const double epoch_s = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    const uint32_t pps = kv_pool_->PagesPerSegment();
    const uint64_t seg_bytes = geom_.SegmentAllocBytes(pps);
    const uint64_t alloc_bytes = uint64_t(kv_pool_->AllocatedSegments()) * seg_bytes;
    const uint64_t max_bytes = uint64_t(kv_pool_->MaxSegments()) * seg_bytes;
    const std::string pstate = ComputePressureState(now_mono, counts, ps);

    const uint64_t hits = stats.prefix_page_hits;
    const uint64_t misses = stats.prefix_page_misses;
    const double hit_rate = (hits + misses) > 0 ? double(hits) / double(hits + misses) : 0.0;

    const bool spill_enabled = (spill_store_ != nullptr);
    const auto& sb = kv_pool_->GetSpillBudget();
    const double nvme_temp = spill_enabled && sb.Config().thermal_gate_enabled
        ? thermal_.CachedCelsius() : std::numeric_limits<double>::quiet_NaN();
    const char* spill_state = "disabled";
    if (spill_enabled) {
      if (sb.Config().thermal_gate_enabled && (!std::isfinite(nvme_temp) || !(nvme_temp < sb.Config().max_nvme_temp_c))) {
        spill_state = "throttled_thermal";
      } else if (sb.DailyLimitReached()) {
        spill_state = "throttled_cap";
      } else if (counts.spilling_pages > 0 || sb.PendingBytes() > 0) {
        spill_state = "spilling";
      } else if (sb.Config().max_rate_bytes_per_sec == 0 || sb.AvailableTokens() < double(geom_.page_payload_bytes)) {
        spill_state = "throttled_rate";
      } else {
        spill_state = "idle";
      }
    }

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(4) << std::boolalpha;
    out << R"({"object":"crucible.kv_pool","schema_version":1,"supported":true,"model":")" << model_name
        << R"(","timestamp_s":)" << std::setprecision(3) << epoch_s
        << R"(,"pages":{"page_tokens":)" << kKvPageTokens
        << R"(,"page_bytes":)" << geom_.page_payload_bytes
        << R"(,"total_pages":)" << counts.total_pages
        << R"(,"active_unique_pages":)" << counts.active_unique_pages
        << R"(,"active_shared_pages":)" << active_shared
        << R"(,"cold_cached_pages":)" << counts.cold_cached_pages
        << R"(,"probation_pages":)" << probation_pages
        << R"(,"protected_pages":)" << protected_pages
        << R"(,"spilling_pages":)" << counts.spilling_pages
        << R"(,"free_pages":)" << counts.free_pages
        << R"(,"evictable_pages":)" << counts.cold_cached_pages
        << R"(},"tokens":{"active_tokens":)" << (uint64_t(counts.active_unique_pages) * kKvPageTokens)
        << R"(,"cached_tokens":)" << (uint64_t(counts.cold_cached_pages) * kKvPageTokens)
        << R"(,"free_tokens":)" << (uint64_t(counts.free_pages) * kKvPageTokens)
        << R"(,"total_tokens":)" << (uint64_t(counts.total_pages) * kKvPageTokens)
        << R"(,"dedup_saved_tokens":)" << dedup_saved
        << R"(},"segments":{"segment_bytes":)" << seg_bytes
        << R"(,"pages_per_segment":)" << pps
        << R"(,"allocated_segments":)" << kv_pool_->AllocatedSegments()
        << R"(,"min_segments":)" << kv_pool_->MinSegments()
        << R"(,"max_segments":)" << kv_pool_->MaxSegments()
        << R"(,"allocated_bytes":)" << alloc_bytes
        << R"(,"max_bytes":)" << max_bytes
        << R"(,"host_available_bytes":)" << ps.host_available_bytes
        << R"(,"reserve_bytes":)" << reserve_bytes_
        << R"(,"pressure_state":")" << pstate << R"(")"
        << R"(,"psi_some_avg10":)";
    if (ps.psi_some_avg10.has_value() && std::isfinite(*ps.psi_some_avg10)) {
      out << std::setprecision(2) << *ps.psi_some_avg10;
    } else {
      out << "null";
    }
    out << R"(,"items":[)";
    for (size_t i = 0; i < segs.size(); ++i) {
      if (i) out << ',';
      const char* st = segs[i].state == SegmentState::Retiring ? "retiring" : "active";
      out << R"({"id":)" << segs[i].id << R"(,"state":")" << st << R"(")"
          << R"(,"pages_total":)" << segs[i].pages_total
          << R"(,"pages_active":)" << segs[i].pages_active
          << R"(,"pages_shared":)" << segs[i].pages_shared
          << R"(,"pages_cold":)" << segs[i].pages_cold
          << R"(,"pages_spilling":)" << segs[i].pages_spilling
          << R"(,"pages_free":)" << segs[i].pages_free << '}';
    }
    out << R"(]},"sessions":{"active_streams":)" << active_streams
        << R"(,"max_streams":)" << opts_.max_slots
        << R"(,"paused_count":0,"fifo_queue_depth":)" << (admission_ ? admission_->QueueSize() : 0)
        << R"(,"items":[)";
    for (size_t i = 0; i < sessions.size(); ++i) {
      if (i) out << ',';
      const auto& s = sessions[i];
      const auto br = IsSequenceActive(s.pool_seq_id)
                          ? kv_pool_->GetSequencePageBreakdown(s.pool_seq_id)
                          : SequencePageBreakdown{};
      out << R"({"id":"req-)" << s.request_id << R"(","state":")" << s.state << R"(")"
          << R"(,"prompt_tokens":)" << s.prompt_tokens
          << R"(,"generated_tokens":)" << s.generated_tokens
          << R"(,"private_pages":)" << br.private_pages
          << R"(,"shared_prefix_pages":)" << br.shared_prefix_pages
          << R"(,"spilled_pages":)" << s.spilled_pages
          << R"(,"age_s":)" << std::setprecision(2) << std::max(0.0, s.age_s)
          << R"(,"queue_wait_s":0.0,"paused_count":0})";
    }
    out << R"(]},"spill":{"enabled":)" << spill_enabled
        << R"(,"state":")" << spill_state << R"(")"
        << R"(,"nvme_temp_c":)";
    if (std::isfinite(nvme_temp)) out << std::setprecision(1) << nvme_temp;
    else out << "null";
    out << R"(,"nvme_throttle_c":)" << std::setprecision(1) << sb.Config().max_nvme_temp_c
        << R"(,"spilled_pages_on_disk":)" << (spill_store_ ? spill_store_->SpilledPagesOnDisk() : 0)
        << R"(,"spilled_bytes_on_disk":)" << (spill_store_ ? spill_store_->SpilledBytesOnDisk() : 0)
        << R"(,"written_today_bytes":)" << sb.DayWrittenBytes()
        << R"(,"daily_budget_bytes":)" << DailyBudgetJson(sb.Config())
        << R"(,"write_rate_mb_s":)" << std::setprecision(2) << (spill_store_ ? spill_store_->WriteRateMbPerSec() : 0.0)
        << R"(,"pending_bytes":)" << sb.PendingBytes()
        << R"(,"pages_spilled_total":)" << stats.spills_completed
        << R"(,"pages_reloaded_total":)" << (spill_store_ ? spill_store_->PagesReloadedTotal() : 0);
    AppendSpillDrops(out, sb.Stats());
    out << R"(},"stats":{"prefix_page_hits":)" << hits
        << R"(,"prefix_page_misses":)" << misses
        << R"(,"hit_rate":)" << std::setprecision(4) << hit_rate
        << R"(,"deduplicated_pages":)" << stats.deduplicated_pages
        << R"(,"cow_copies":)" << stats.cow_copies
        << R"(,"cold_evictions":)" << stats.cold_evictions
        << R"(,"idle_shrink_evicted_pages":)" << stats.idle_shrink_evicted_pages
        << R"(,"pressure_shrink_evicted_pages":)" << stats.pressure_shrink_evicted_pages
        << R"(,"preemptions":)" << stats.preemptions
        << R"(,"segment_expands":)" << stats.segment_expands
        << R"(,"segment_shrinks":)" << stats.segment_shrinks << "}}";
    return out.str();
  }

 private:
  static StateTenant EphemeralBypassTenant(uint64_t nonce) {
    static constexpr char kTag[] = "crucible-glm5next-bypass-v1";
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
    sha.Update(reinterpret_cast<const uint8_t*>(&nonce), sizeof(nonce));
    return sha.Digest();
  }

  bool IsSequenceActive(uint64_t seq_id) const noexcept {
    return seq_id != 0 && kv_pool_->GetPageTableView(seq_id).num_pages > 0;
  }

  static bool PrefixMatches(std::span<const int> prefix, std::span<const int> ids) {
    return prefix.size() <= ids.size() && std::equal(prefix.begin(), prefix.end(), ids.begin());
  }

  void UnbindSlot(int slot_idx, uint64_t seq_id) {
    // A late close of a paused sequence must not unbind the next owner of this slot.
    if (slot_idx < 0 || size_t(slot_idx) >= slot_seq_map_.size() || slot_seq_map_[size_t(slot_idx)] != seq_id) return;
    slot_seq_map_[size_t(slot_idx)] = 0;
    storage_.BindSlotPages(slot_idx, {});
  }

  int FindSlotForSeq(uint64_t seq_id) const noexcept {
    for (size_t i = 0; i < slot_seq_map_.size(); ++i) {
      if (slot_seq_map_[i] == seq_id) return int(i);
    }
    return -1;
  }

  double ElapsedSeconds() const noexcept {
    return std::chrono::duration<double>(Clock::now() - start_time_).count();
  }

  PoolClock NowClock() {
    const double now_s = ElapsedSeconds();
    if (!spill_store_) return PoolClock{now_s, 0, 40.0};
    const std::time_t wall = std::time(nullptr);
    struct tm lt{};
    ::localtime_r(&wall, &lt);
    const uint64_t day_id = uint64_t(lt.tm_year + 1900) * 10000ULL + uint64_t(lt.tm_mon + 1) * 100ULL +
                            uint64_t(lt.tm_mday);
    return PoolClock{now_s, day_id, thermal_.CachedCelsius()};
  }

  void TouchHighUsageIfNeeded() {
    if (!kv_pool_->WithinIdleShrinkCap()) last_high_usage_s_ = ElapsedSeconds();
  }

  bool TryFinalizeRetiringSegment() {
    if (!kv_pool_->CanFinalizeRetiringSegment()) return false;
    const auto ret = kv_pool_->RetiringSegmentId();
    if (!ret.has_value()) return false;
    storage_.Synchronize();
    if (!kv_pool_->FinalizeShrinkTailSegment(*ret)) return false;
    storage_.FreeSegment(*ret);
    pressure_.Invalidate();
    NotePoolBytes();
    pressure_ceiling_ = false;
    expand_backoff_until_s_ = -1e9;
    last_shrink_s_ = ElapsedSeconds();
    last_high_usage_s_ = last_shrink_s_;
    return true;
  }

  void DrainSpillCompletions() {
    if (spill_store_ && admission_) {
      auto done = spill_store_->DrainCompleted();
      if (!done.empty()) {
        const PoolClock clk = NowClock();
        for (auto& c : done) {
          if (c.is_gdp || c.page_id == crucible::kInvalidPageId) {
            kv_pool_->CompleteAuxiliarySpill(c.aux_ticket, c.succeeded);
          } else {
            admission_->CompleteSpill(c.page_id, c.succeeded, clk);
          }
        }
      }
    }
    TryFinalizeRetiringSegment();
  }

  void EraseKdaPayload(uint64_t cid) {
    kda_store_.erase(cid);
    if (auto lit = kda_lru_pos_.find(cid); lit != kda_lru_pos_.end()) {
      kda_lru_.erase(lit->second);
      kda_lru_pos_.erase(lit);
    }
  }

  // A resume is a use: without this the LRU is insertion order, and a shared prefix that every request resumes from
  // is the first payload that a burst of new checkpoints evicts.
  void TouchKdaPayload(uint64_t cid) {
    crucible::TouchCheckpointLru(kda_lru_, kda_lru_pos_, cid);
  }

  // Drops off-grid checkpoints whose last full page left both the pool and the spill tier: no prompt can reach them,
  // but they hold host cache budget. A page on disk (or on its way there) can leave with no cold eviction, so an entry
  // that only the disk keeps alive is checked again at the next call.
  void PruneOrphanedOffGridCheckpoints() {
    crucible::PruneOrphanedOffGridCheckpoints(*kv_pool_, spill_store_.get(), off_grid_ckpts_, off_grid_used_bytes_,
                                              pruned_at_evictions_, prune_recheck_);
  }

  void ReclaimEvictedKdaCheckpoints() {
    const auto evicted = kv_pool_->DrainEvictedGdpCheckpoints();
    for (const auto& meta : evicted) EraseKdaPayload(meta.checkpoint_id);
  }

  size_t HostCheckpointBytes() const noexcept {
    return kda_store_.size() * geom_.kda_checkpoint_bytes + off_grid_used_bytes_;
  }

  void EvictHostCheckpointsFor(size_t incoming, size_t budget, bool prefer_evict_off_grid) {
    auto evict_oldest_kda = [&]() -> bool {
      if (kda_lru_.empty()) return false;
      const uint64_t cid = kda_lru_.front();
      kda_lru_.pop_front();
      kda_lru_pos_.erase(cid);
      EraseKdaPayload(cid);
      return true;
    };
    while (HostCheckpointBytes() + incoming > budget) {
      const size_t kda_bytes = kda_store_.size() * geom_.kda_checkpoint_bytes;
      if (prefer_evict_off_grid) {
        if (off_grid_used_bytes_ > budget / 2 && !off_grid_ckpts_.empty()) {
          off_grid_used_bytes_ -= off_grid_ckpts_.back().charge;
          off_grid_ckpts_.pop_back();
        } else if (evict_oldest_kda()) {
        } else if (!off_grid_ckpts_.empty()) {
          off_grid_used_bytes_ -= off_grid_ckpts_.back().charge;
          off_grid_ckpts_.pop_back();
        } else {
          break;
        }
      } else {
        if (kda_bytes > budget / 2 && evict_oldest_kda()) {
        } else if (!off_grid_ckpts_.empty()) {
          off_grid_used_bytes_ -= off_grid_ckpts_.back().charge;
          off_grid_ckpts_.pop_back();
        } else if (evict_oldest_kda()) {
        } else {
          break;
        }
      }
    }
  }

  void StoreKdaPayload(uint64_t cid, std::vector<uint8_t> payload) {
    EraseKdaPayload(cid);
    const size_t entry = geom_.kda_checkpoint_bytes;
    const size_t budget = std::max<size_t>(cache_budget_bytes_, 4 * entry);
    EvictHostCheckpointsFor(entry, budget, /*prefer_evict_off_grid=*/true);
    bool pushed = false;
    try {
      kda_lru_.push_back(cid);
      pushed = true;
      kda_lru_pos_[cid] = std::prev(kda_lru_.end());
      kda_store_.emplace(cid, std::move(payload));
    } catch (...) {
      kda_store_.erase(cid);
      if (auto pit = kda_lru_pos_.find(cid); pit != kda_lru_pos_.end()) {
        kda_lru_.erase(pit->second);
        kda_lru_pos_.erase(pit);
      } else if (pushed) {
        kda_lru_.pop_back();
      }
      throw;
    }
  }

  void ReloadSpilledPrefixPages(const StateTenant& tenant, std::span<const int> tokens,
                                std::span<const ImageSpanDesc> imgs, const std::vector<crucible::glm5next::Glm5NextImageInput>& inputs) {
    if (!spill_store_ || tokens.size() < kKvPageTokens) return;
    const PrefixPlan plan = kv_pool_->PlanPrefix(tenant, tokens, imgs);
    const auto keys = PlanSpilledPrefix(*spill_store_, plan, tenant, tokens, imgs, [&](const PageKey& key, size_t blocks) {
      for (const auto& c : off_grid_ckpts_) {
        if (c.ids.size() / kKvPageTokens == blocks && c.last_full_key == key && PrefixMatches(c.ids, tokens) &&
            crucible::glm5next::Glm5NextImagesPrefixMatch(c.images, inputs, cfg_.vision, c.ids.size())) return true;
      }
      return false;
    });
    if (keys.empty()) return;
    uint32_t parent_node = plan.matched_nodes.empty() ? kInvalidTreeNode : plan.matched_nodes.back();
    std::vector<uint8_t> page_buf(geom_.page_payload_bytes);
    const PoolClock clk = NowClock();
    for (size_t i = 0; i < keys.size(); ++i) {
      const auto& key = keys[i];
      const size_t b = plan.matched_nodes.size() + i;
      const auto blk = tokens.subspan(b * kKvPageTokens, kKvPageTokens);
      // ReloadColdPageAfter allocates with urgent allocation, which evicts cold pages of other
      // conversations at once. While headroom permits, grow a segment first. The cold pages already
      // matched or reloaded for this prompt do not count as available.
      const uint32_t reload_matched = uint32_t(plan.cold_matched_pages + (b - plan.matched_nodes.size()));
      if (NeedsLowWaterExpand(1, reload_matched)) EnsurePagesOrExpand(1, reload_matched);
      if (!spill_store_->TryReloadPage(key, page_buf.data(), page_buf.size())) break;
      const auto restore = [&](int32_t pid) {
        // Allocation already evicted the old leaf, even if the copy fails.
        ReclaimEvictedKdaCheckpoints();
        storage_.RestoreKvPage(pid, page_buf.data());
      };
      if (!kv_pool_->RestoreColdPageAfter(parent_node, key, blk, clk, restore)) break;
    }
  }

  size_t FindPagedMatch(const StateTenant& tenant, std::span<const int> ids,
                        const std::vector<crucible::glm5next::Glm5NextImageInput>& imgs,
                        const std::vector<ImageSpanDesc>& img_spans,
                        std::list<OffGridCheckpoint>::iterator& best_off, uint64_t& best_full_cid,
                        bool allow_reload = false) {
    best_off = off_grid_ckpts_.end();
    best_full_cid = 0;
    const PrefixPlan plan = kv_pool_->PlanPrefix(tenant, ids, img_spans);
    const size_t avail_full = plan.matched_nodes.size();
    size_t match = 0;
    for (auto it = off_grid_ckpts_.begin(); it != off_grid_ckpts_.end(); ++it) {
      const size_t n = it->ids.size();
      if (n <= match || (n / kKvPageTokens) > avail_full || it->tenant != tenant) continue;
      if (!PrefixMatches(it->ids, ids) || !crucible::glm5next::Glm5NextImagesPrefixMatch(it->images, imgs, cfg_.vision, n)) {
        continue;
      }
      if (crucible::glm5next::ClampGlm5NextCachedTokens(n, imgs, cfg_.vision) != n) continue;
      // The tail and the KDA state continue the full pages below them, so those pages must be the ones of the capture.
      // A tail inside the first page has no full page to check.
      if (n >= kKvPageTokens && it->last_full_key &&
          it->last_full_key->prefix_block_hash != plan.matched_hashes[n / kKvPageTokens - 1]) continue;
      match = n;
      best_off = it;
    }
    // Host state has its own LRU. A page can still be resident after its checkpoint left RAM.
    for (size_t b = avail_full; b-- > 0;) {
      const size_t n = (b + 1) * kKvPageTokens;
      if (n <= match) break;
      if (crucible::glm5next::ClampGlm5NextCachedTokens(n, imgs, cfg_.vision) != n) continue;
      const auto meta = kv_pool_->GetNodeGdpCheckpoint(plan.matched_nodes[b]);
      if (meta && kda_store_.contains(meta->checkpoint_id)) {
        best_full_cid = meta->checkpoint_id;
      } else {
        if (!spill_store_ || !allow_reload) continue;
        const auto image = ComputeBlockImageDigest(img_spans, b * kKvPageTokens, kKvPageTokens);
        const PageKey key{tenant, plan.matched_hashes[b], image};
        std::vector<uint8_t> bytes;
        if (!spill_store_->TryReloadGdpCheckpoint(key, bytes, geom_.kda_checkpoint_bytes)) continue;
        const auto id = ++next_kda_ckpt_id_;
        if (!kv_pool_->AttachGdpCheckpointByKey(key, uint32_t(n), id, geom_.kda_checkpoint_bytes)) continue;
        StoreKdaPayload(id, std::move(bytes));
        best_full_cid = id;
      }
      best_off = off_grid_ckpts_.end();
      return n;
    }
    return match;
  }

  std::string ComputePressureState(double now_mono, const PoolCounts& counts,
                                   const crucible::nemochonk::HostPressureSample& ps) const {
    if (kv_pool_->RetiringSegmentId().has_value() || (now_mono - last_shrink_s_) < 5.0) return "shrinking";
    const uint64_t seg_bytes = geom_.SegmentAllocBytes(kv_pool_->PagesPerSegment());
    const bool at_seg_cap = kv_pool_->AllocatedSegments() >= kv_pool_->MaxSegments();
    const bool host_capped =
        ps.valid && (ps.host_available_bytes < reserve_bytes_ || ps.host_available_bytes - reserve_bytes_ < seg_bytes);
    const uint32_t low_water = std::max<uint32_t>(1u, kv_pool_->PagesPerSegment() / 8u);
    if ((pressure_ceiling_ || at_seg_cap || host_capped) &&
        uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(counts.cold_cached_pages) < uint64_t(low_water)) {
      return "ceiling";
    }
    if ((now_mono - last_expand_s_) < 5.0) return "expanding";
    return "normal";
  }

  crucible::glm5next::Glm5NextConfig cfg_;
  crucible::glm5next::Glm5NextPagedKvGeometry geom_;
  Glm5NextPagedStorage& storage_;
  Glm5NextPagedKvOptions opts_;
  Clock::time_point start_time_;
  uint64_t reserve_bytes_ = 0;
  size_t cache_budget_bytes_ = 0;
  double idle_shrink_seconds_ = 45.0;
  double last_high_usage_s_ = 0.0;
  double last_expand_s_ = -1e9;
  static constexpr double kExpandBackoffSeconds = 5.0;
  double expand_backoff_until_s_ = -1e9;
  double last_shrink_s_ = -1e9;
  bool pressure_ceiling_ = false;
  uint64_t bypass_nonce_ = 0;
  uint64_t admit_seq_ = 0;
  uint64_t next_kda_ckpt_id_ = 0;

  std::unique_ptr<KvPagePool> kv_pool_;
  std::unique_ptr<FifoAdmissionController> admission_;
  std::unique_ptr<crucible::nemochonk::KvPageSpillStore> spill_store_;
  crucible::nemochonk::NvmeThermalReader thermal_;
  crucible::nemochonk::HostPressureReader pressure_;
  std::vector<uint64_t> slot_seq_map_;
  std::unordered_map<uint64_t, uint64_t> seq_admit_order_;
  std::unordered_map<uint64_t, size_t> seq_written_tokens_;
  std::unordered_map<uint64_t, std::vector<uint8_t>> kda_store_;
  std::list<uint64_t> kda_lru_;
  std::unordered_map<uint64_t, std::list<uint64_t>::iterator> kda_lru_pos_;
  std::list<OffGridCheckpoint> off_grid_ckpts_;
  uint64_t pruned_at_evictions_ = 0;
  bool prune_recheck_ = false;
  size_t off_grid_used_bytes_ = 0;
};

}  // namespace crucible::ffi::glm5next
