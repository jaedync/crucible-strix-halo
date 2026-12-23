// Shared unified dynamic paged KV pool, chunked GPU segment controller, async SSD spill and reload, strict FIFO
// admission, live LIFO preemption, and schema_version=1 telemetry for DeepSeek-V4.1.
// Pure host (zero HIP dependency): drives both CPU tests and libcrucible_deepseekv41.so GPU sessions.
//
// Pages hold the compressed latent rows and indexer key rows of every KV source layer. A prefix hit shares
// the full ancestor pages with zero copies and restores the O(1) turn checkpoint (window rings, DSpark
// window, partial compressor groups, Engram rolling tail) attached to the matched page.
#pragma once

#include "../model/deepseekv41/config.h"
#include "../model/deepseekv41/kv_pool_layout.h"
#include "../model/deepseekv41/vision_ref.h"
#include "../runtime/kv_page_pool.h"
#include "../runtime/kv_pool_release.h"
#include "../runtime/kv_spill_policy.h"
#include "../runtime/sha256.h"
#include "../runtime/tenant.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <functional>
#include <iomanip>
#include <limits>
#include <list>
#include <locale>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace crucible::ffi::deepseekv41 {

namespace dsv = crucible::deepseekv41;

// Device storage interface. Token arguments are page-relative token offsets; the storage converts them to
// compressed rows per source (token / ratio), which never straddle a page because every ratio divides 64.
struct Dsv41PagedStorage {
  virtual ~Dsv41PagedStorage() = default;
  virtual bool TryAllocateSegment(uint32_t seg_id) = 0;
  virtual void FreeSegment(uint32_t seg_id) = 0;
  virtual void Synchronize() = 0;
  virtual void BindSlotPages(int slot_idx, std::span<const int32_t> pool_pages) = 0;
  virtual void CopyPageRows(int32_t dst_pool_pid, int dst_token, int32_t src_pool_pid, int src_token, int tokens) = 0;
  virtual void CopyOverflowToPage(int slot_idx, int32_t dst_pool_pid, int tokens) = 0;
  virtual void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) = 0;
  virtual void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) = 0;
  virtual void ExtractTurnCheckpoint(int slot_idx, uint8_t* dst_host) = 0;
  virtual void RestoreTurnCheckpoint(int slot_idx, const uint8_t* src_host) = 0;
  virtual void TransferPartialTail(int slot_idx, int page_idx, int rem, uint8_t* host_buf, bool restore) = 0;
};

struct Dsv41PagedKvOptions {
  uint32_t pages_per_segment = dsv::kDsv41KvDefaultPagesPerSegment;
  uint32_t min_segments = dsv::kDsv41KvDefaultMinSegments;
  uint32_t initial_segments = dsv::kDsv41KvDefaultMinSegments;
  uint32_t max_segments = dsv::kDsv41KvDefaultMinSegments;
  uint32_t max_slots = 1;
  uint64_t reserve_bytes = uint64_t(8192) << 20;
  size_t cache_budget_bytes = 0;
  double idle_shrink_seconds = 45.0;
  double cold_max_idle_seconds = 0.0;
  bool mtp_enabled = true;
  // Row format of the device pages; must match the slab and the paged device states.
  dsv::KvPrecisionTier tier = dsv::KvPrecisionTier::kNativeFp4Fp8;
  std::string state_dir;
  int state_disk_gib = 64;
  int state_disk_write_gib_per_day = 300;
  int state_disk_max_temp_c = 0;
  int state_disk_write_delay_ms = 0;
  std::string spill_identity;
};

struct Dsv41SessionTelemetryItem {
  uint64_t request_id = 0;
  uint64_t pool_seq_id = 0;
  const char* state = "prefill";
  uint64_t prompt_tokens = 0;
  uint64_t generated_tokens = 0;
  uint32_t spilled_pages = 0;
  double age_s = 0.0;
};

struct Dsv41PagedOpenResult {
  bool admitted = false;
  size_t matched_tokens = 0;
  bool matched_mtp_valid = false;
  StateTenant effective_tenant{};
  std::vector<ImageSpanDesc> image_spans;
  std::string error;
};

// Device state at a candidate checkpoint boundary. A checkpoint is coherent only when every layer, the
// DSpark window and the host bookkeeping agree on the same position (invariant 3).
struct Dsv41CheckpointState {
  size_t tokens = 0;              // prompt or history length at the boundary
  size_t written_tokens = 0;      // tokens whose KV rows the device holds
  int pos = 0;                    // Dsv41DeviceState::pos
  int pending_decoder_begin = 0;  // fast prefill decoder gap (must be 0)
  int mtp_pos = 0;                // DSpark window position
  bool decoder_window_valid = false;
  bool mtp_window_valid = false;
  int think_moe_top_k = 0;        // dynamic thinking routing changes hidden states
};

inline bool Dsv41CheckpointCoherent(const Dsv41CheckpointState& s) noexcept {
  if (s.tokens == 0 || s.pending_decoder_begin != 0 || !s.decoder_window_valid || s.think_moe_top_k != 0) return false;
  if (s.written_tokens != s.tokens || s.pos < 0 || size_t(s.pos) != s.tokens) return false;
  if (s.mtp_window_valid && s.mtp_pos != s.pos) return false;
  return true;
}

// Largest cached boundary that does not split an image span.
inline size_t ClampDsv41CachedTokens(size_t cached, std::span<const dsv::Dsv41ImageInput> images,
                                     const dsv::DeepseekV41VisionGeometry& vg) noexcept {
  if (cached == 0 || images.empty() || !vg.IsValid()) return cached;
  for (const auto& img : images) {
    const int n_tok = img.Tokens(vg);
    if (img.offset < 0 || n_tok <= 0) continue;
    const size_t start = size_t(img.offset);
    const size_t end = start + size_t(n_tok);
    if (start < cached && cached < end) return start;
  }
  return cached;
}

inline std::vector<ImageSpanDesc> ToDsv41ImageSpanDescs(std::span<const dsv::Dsv41ImageInput> imgs,
                                                        const dsv::DeepseekV41VisionGeometry& vg) {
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

// Folds the conversation policy (exact mode, Engram map generation, routing) into the page tenant so pages
// written under different numerics never collide.
inline StateTenant Dsv41PolicyTenant(const StateTenant& base, std::string_view policy_key) {
  if (policy_key.empty()) return base;
  static constexpr char kTag[] = "crucible-dsv41-kv-policy-v1";
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
  sha.Update(base.data(), base.size());
  sha.Update(reinterpret_cast<const uint8_t*>(policy_key.data()), policy_key.size());
  return sha.Digest();
}

// A private refresh can replace a keyed checkpoint even if the canonical
// pages have spilled. Only compare this key; it does not prove residency.
inline std::optional<PageKey> Dsv41PrivatePrefixKey(const StateTenant& tenant, std::span<const int> ids,
                                                     std::span<const ImageSpanDesc> images) {
  if (ids.size() < kKvPageTokens) return std::nullopt;
  BlockDigest parent{}, image{};
  for (size_t b = 0; b < ids.size() / kKvPageTokens; ++b) {
    const size_t start = b * kKvPageTokens;
    image = ComputeBlockImageDigest(images, start, kKvPageTokens);
    parent = ComputePrefixBlockHash(tenant, parent, ids.subspan(start, kKvPageTokens), image);
  }
  return PageKey{tenant, parent, image};
}

// Routed thinking (think_moe_top_k > 0) may cross </think> and change expert widths mid-decode, so
// decode blocks under routed thinking must never be canonicalized into the shared prefix tree.
inline bool Dsv41CanCanonicalizeDecode(std::string_view cache_control, int think_moe_top_k) noexcept {
  return cache_control != "bypass" && think_moe_top_k == 0;
}

inline size_t Dsv41CloseCanonicalizeBlocks(size_t pos, size_t prompt_len, int think_moe_top_k) noexcept {
  const size_t safe_tokens = think_moe_top_k > 0 ? std::min(pos, prompt_len) : pos;
  return safe_tokens / kKvPageTokens;
}

// Stages any images in [actual_matched, planned_restored) that were skipped during PeekMatchTokens.
// Throws on verification/I/O errors without touching GPU state so the caller can release cleanly.
inline void StageDsv41MissedImages(std::span<const dsv::Dsv41ImageInput> images,
                                   const dsv::DeepseekV41VisionGeometry& vg, size_t actual_matched,
                                   size_t planned_restored, std::vector<dsv::Dsv41StagedImage>& staged_images) {
  if (images.empty() || actual_matched >= planned_restored) return;
  if (staged_images.size() < images.size()) staged_images.resize(images.size());
  const auto need_encode = dsv::Dsv41ImagesToEncode(images, vg, actual_matched);
  size_t staged_bytes = 0;
  for (const auto& si : staged_images) staged_bytes += si.rgb.size();
  for (size_t idx : need_encode) {
    if (staged_images[idx].verified) continue;
    const size_t nbytes = images[idx].Bytes();
    const bool keep_rgb = (staged_bytes + nbytes <= dsv::kDsv41StagedRgbBudgetBytes);
    staged_images[idx] = dsv::VerifyAndStageDsv41Image(images[idx], keep_rgb);
    if (keep_rgb) staged_bytes += nbytes;
  }
}

class Dsv41PagedKvManager {
  using Clock = std::chrono::steady_clock;
  // Stored checkpoint = turn checkpoint payload + 4-byte flag trailer (bit 0: DSpark window valid).
  static constexpr size_t kCkptTrailerBytes = 4;

  struct OffGridCheckpoint {
    StateTenant tenant{};
    std::optional<PageKey> last_full_key;
    size_t tokens = 0;
    // The pool chains complete pages at canonicalization. Keep only the unkeyed
    // suffix, or the exact IDs if a private page has no tree key yet.
    std::vector<int> suffix;
    std::vector<dsv::Dsv41CachedImageMeta> images;
    std::vector<uint8_t> ckpt_bytes;
    std::vector<uint8_t> tail_bytes;
    size_t charge = 0;
  };

 public:
  enum class CommitOutcome { Ok, SelfPaused, SingleSessionCeiling };

  Dsv41PagedKvManager(const dsv::DeepseekV41Config& cfg, Dsv41PagedStorage& storage, Dsv41PagedKvOptions opts)
      : cfg_(cfg),
        geom_(dsv::ComputeDsv41PagedKvGeometry(cfg, opts.mtp_enabled, opts.tier)),
        storage_(storage),
        opts_(std::move(opts)),
        start_time_(Clock::now()),
        reserve_bytes_(opts_.reserve_bytes),
        cache_budget_bytes_(opts_.cache_budget_bytes),
        idle_shrink_seconds_(opts_.idle_shrink_seconds >= 0.0 ? opts_.idle_shrink_seconds : 45.0) {
    const uint32_t pps = std::clamp<uint32_t>(
        opts_.pages_per_segment ? opts_.pages_per_segment : dsv::kDsv41KvDefaultPagesPerSegment, 1u,
        dsv::kDsv41KvMaxPagesPerSeg);
    const uint32_t max_s =
        std::clamp<uint32_t>(opts_.max_segments ? opts_.max_segments : 1u, 1u, dsv::kDsv41KvMaxSegments);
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
    // GPU counters refresh on a background thread, never on the decode thread (#168).
    pressure_.StartGpuSampler();

    if (!opts_.state_dir.empty()) {
      crucible::nemochonk::SpillStoreConfig scfg;
      scfg.state_dir = opts_.state_dir;
      scfg.max_disk_bytes = uint64_t(std::max(1, opts_.state_disk_gib)) << 30;
      scfg.write_delay_ms = uint32_t(std::max(0, opts_.state_disk_write_delay_ms));
      scfg.page_payload_bytes = geom_.page_payload_bytes;
      scfg.runtime_identity = crucible::nemochonk::KvPageSpillStore::ComputeRuntimeIdentity(
          opts_.spill_identity.empty() ? "deepseekv41-v1" : opts_.spill_identity);
      scfg.checkpoint_mtp_valid = [](const std::vector<uint8_t>& payload) { return CheckpointMtpValid(payload); };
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
    RefreshCachedClock();
    slot_seq_map_.assign(std::max<size_t>(1u, size_t(opts_.max_slots)), 0);
  }

  ~Dsv41PagedKvManager() { FlushSpillsOnClose(*this); }

  Dsv41PagedKvManager(const Dsv41PagedKvManager&) = delete;
  Dsv41PagedKvManager& operator=(const Dsv41PagedKvManager&) = delete;

  const KvPagePool& Pool() const noexcept { return *kv_pool_; }
  KvPagePool& Pool() noexcept { return *kv_pool_; }
  const dsv::Dsv41PagedKvGeometry& Geom() const noexcept { return geom_; }
  crucible::nemochonk::KvPageSpillStore* SpillStore() noexcept { return spill_store_.get(); }
  uint32_t MaxSlots() const noexcept { return opts_.max_slots; }
  bool PressureCeiling() const noexcept { return pressure_ceiling_; }
  size_t CheckpointStoreSizeForTest() const noexcept { return ckpt_store_.size(); }
  size_t OffGridCheckpointCountForTest() const noexcept { return off_grid_ckpts_.size(); }
  size_t HostCheckpointBytesForTest() const noexcept {
    return ckpt_store_.size() * StoredCheckpointBytes() + off_grid_used_bytes_;
  }
  size_t StoredCheckpointBytes() const noexcept { return geom_.checkpoint_bytes + kCkptTrailerBytes; }
  uint64_t ThermalReadsForTest() const noexcept { return thermal_reads_; }

  void SetNvmeTempOverrideForTest(std::optional<double> temp_c) {
    thermal_.SetOverride(temp_c);
    RefreshCachedClock();
  }
  void SetHostPressureOverrideForTest(std::optional<crucible::nemochonk::HostPressureSample> sample) {
    pressure_.SetOverrideForTest(sample);
  }
  void SetHostPressureProbeForTest(std::function<crucible::nemochonk::HostPressureSample()> hook) {
    pressure_.SetProbeHookForTest(std::move(hook));
  }
  void SetIdleShrinkSecondsForTest(double seconds) { idle_shrink_seconds_ = seconds; }
  crucible::nemochonk::NvmeThermalReader& ThermalReaderForTest() noexcept { return thermal_; }
  // Moves the last high-usage time back by seconds, as if the pool had been idle that long.
  void AgeIdleTimerForTest(double seconds) { last_high_usage_s_ -= seconds; }
  void AdvanceTimeForTest(std::chrono::seconds delta) { start_time_ -= delta; }

  void FlushSpills() {
    if (!spill_store_) return;
    FlushColdSpills(*kv_pool_, *spill_store_, /*include_probation=*/false,
                    [this](size_t n) { return EnqueueProvenWriteThroughs(n); },
                    [this] { DrainSpillCompletions(); });
  }

  // Maintenance path (between batch commands): refreshes the cached wall day and NVMe temperature, drains
  // spill completions, and contracts idle segments. Never called from the per-token decode path.
  void TickMaintenance() {
    NotePoolBytes();
    RefreshCachedClock();
    DrainSpillCompletions();
    EnqueueProvenWriteThroughs();
    PruneOrphanedOffGridCheckpoints();
    MaybeContractSegments();
  }

  std::span<const int32_t> PageSpan(uint64_t seq_id) const {
    const auto v = kv_pool_->GetPageTableView(seq_id);
    return {v.page_ids, size_t(std::max(0, v.num_pages))};
  }

  size_t CachedBytes() const noexcept {
    const auto counts = kv_pool_->Counts();
    size_t bytes = size_t(counts.cold_cached_pages) * geom_.page_payload_bytes;
    bytes += ckpt_store_.size() * StoredCheckpointBytes();
    bytes += off_grid_used_bytes_;
    return bytes;
  }

  size_t PeekMatchTokens(const StateTenant& base_tenant, std::string_view policy_key, std::span<const int> ids,
                         std::span<const dsv::Dsv41ImageInput> imgs, bool need_mtp,
                         std::string_view cache_control = "auto") {
    if (ids.size() <= 1 || cache_control == "bypass" || cache_control == "refresh") return 0;
    const StateTenant tenant = Dsv41PolicyTenant(base_tenant, policy_key);
    const auto img_spans = ToDsv41ImageSpanDescs(imgs, cfg_.vision);
    auto best_off = off_grid_ckpts_.end();
    uint64_t best_full_cid = 0;
    return FindPagedMatch(tenant, ids.first(ids.size() - 1), imgs, img_spans, need_mtp, best_off, best_full_cid);
  }

  Dsv41PagedOpenResult OpenSequence(int slot_idx, uint64_t req_id, uint64_t seq_id, const StateTenant& base_tenant,
                                    std::string_view policy_key, std::span<const int> prompt_ids,
                                    std::span<const dsv::Dsv41ImageInput> imgs, bool need_mtp,
                                    std::string_view cache_control, bool allow_hit) {
    Dsv41PagedOpenResult out;
    if (slot_idx < 0 || size_t(slot_idx) >= slot_seq_map_.size() || slot_seq_map_[size_t(slot_idx)] || !seq_id) {
      out.error = "invalid or occupied KV slot or invalid sequence ID";
      return out;
    }
    RefreshCachedClock();
    DrainSpillCompletions();
    const bool bypass = (cache_control == "bypass");
    const bool refresh = (cache_control == "refresh");
    const StateTenant eff_tenant =
        bypass ? EphemeralBypassTenant(++bypass_nonce_) : Dsv41PolicyTenant(base_tenant, policy_key);
    auto img_spans = ToDsv41ImageSpanDescs(imgs, cfg_.vision);
    out.effective_tenant = eff_tenant;
    out.image_spans = img_spans;

    // Reload spilled prefix pages from --state-dir before planning so prefix hits reuse disk pages.
    const auto counts_pre = kv_pool_->Counts();
    if (allow_hit && !bypass && !refresh && spill_store_ && prompt_ids.size() > kKvPageTokens &&
        (counts_pre.free_pages > 0 || counts_pre.cold_cached_pages > 0 || kv_pool_->CanExpandSegment())) {
      ReloadSpilledPrefixPages(eff_tenant, prompt_ids.first(prompt_ids.size() - 1), imgs, img_spans, need_mtp);
    }

    auto best_off = off_grid_ckpts_.end();
    uint64_t best_full_cid = 0;
    size_t matched = 0;
    // Invariant 2: never match the whole prompt, so the last token always runs and produces logits.
    if (allow_hit && !bypass && !refresh && prompt_ids.size() > 1) {
      matched = FindPagedMatch(eff_tenant, prompt_ids.first(prompt_ids.size() - 1), imgs, img_spans, need_mtp,
                               best_off, best_full_cid, /*allow_reload=*/true);
    }

    const PrefixPlan plan = kv_pool_->PlanPrefix(eff_tenant, prompt_ids, img_spans, matched);
    if (plan.total_pages_needed > kv_pool_->MaxTotalPages()) {
      out.error = "deepseekv41: prompt exceeds unified KV pool capacity";
      return out;
    }
    NotePoolBytes();
    if (NeedsLowWaterExpand(plan.new_pages_needed, plan.cold_matched_pages)) {
      EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
    }

    auto try_open = [&]() -> AdmitStatus {
      if (admission_->QueueSize() > 0 && kv_pool_->ActiveSequenceCount() > 0) return AdmitStatus::Queued;
      const auto counts = kv_pool_->Counts();
      const uint32_t evictable_cold =
          counts.cold_cached_pages >= plan.cold_matched_pages ? (counts.cold_cached_pages - plan.cold_matched_pages) : 0;
      const uint64_t avail = uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(evictable_cold);
      if (avail < uint64_t(plan.new_pages_needed)) return AdmitStatus::Queued;
      const uint64_t next_order = admit_seq_ + 1u;
      if (!kv_pool_->OpenSequence(seq_id, eff_tenant, prompt_ids, img_spans, CheapClock(), next_order, nullptr,
                                  matched, /*canonicalize_unmatched=*/false)) {
        return AdmitStatus::Queued;
      }
      admit_seq_ = next_order;
      seq_admit_order_[seq_id] = next_order;
      ReclaimEvictedCheckpoints();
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

    // RAII rollback guard: zero leaked pool pages, sequences or slot bindings if a storage call throws.
    bool committed = false;
    struct OpenRollbackGuard {
      Dsv41PagedKvManager* self;
      int slot_idx;
      uint64_t seq_id;
      bool* committed;
      ~OpenRollbackGuard() {
        if (*committed) return;
        try {
          if (self->IsSequenceActive(seq_id)) {
            self->kv_pool_->ReleaseSequence(seq_id, /*keep_in_cache=*/false);
            self->ReclaimEvictedCheckpoints();
          }
          self->seq_admit_order_.erase(seq_id);
          self->seq_written_tokens_.erase(seq_id);
          if (slot_idx >= 0 && size_t(slot_idx) < self->slot_seq_map_.size() &&
              self->slot_seq_map_[size_t(slot_idx)] == seq_id) {
            self->slot_seq_map_[size_t(slot_idx)] = 0;
          }
          if (slot_idx >= 0) self->storage_.BindSlotPages(slot_idx, {});
        } catch (...) {
        }
      }
    } rollback_guard{this, slot_idx, seq_id, &committed};

    slot_seq_map_[size_t(slot_idx)] = seq_id;
    storage_.BindSlotPages(slot_idx, PageSpan(seq_id));
    bool mtp_valid = false;
    if (matched > 0) {
      if (best_off != off_grid_ckpts_.end()) {
        storage_.RestoreTurnCheckpoint(slot_idx, best_off->ckpt_bytes.data());
        mtp_valid = CheckpointMtpValid(best_off->ckpt_bytes);
        const int page_idx = int(matched / kKvPageTokens);
        const int rem = int(matched % kKvPageTokens);
        if (rem > 0) storage_.TransferPartialTail(slot_idx, page_idx, rem, best_off->tail_bytes.data(), true);
        off_grid_ckpts_.splice(off_grid_ckpts_.begin(), off_grid_ckpts_, best_off);
      } else if (best_full_cid != 0 && ckpt_store_.contains(best_full_cid)) {
        const auto& bytes = ckpt_store_.at(best_full_cid);
        storage_.RestoreTurnCheckpoint(slot_idx, bytes.data());
        mtp_valid = CheckpointMtpValid(bytes);
        TouchCheckpoint(best_full_cid);
      } else {
        matched = 0;
      }
    }
    TouchHighUsageIfNeeded();
    seq_written_tokens_[seq_id] = matched;
    out.admitted = true;
    out.matched_tokens = matched;
    out.matched_mtp_valid = matched > 0 && mtp_valid;
    committed = true;
    return out;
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

  // Invariant 1: only pages whose 64 tokens the device has written may become shared immutable pages.
  void CanonicalizeCompletedBlocks(int slot_idx, uint64_t seq_id, size_t completed_blocks) {
    const size_t written_blocks = WrittenTokens(seq_id) / kKvPageTokens;
    const size_t safe_blocks = std::min(completed_blocks, written_blocks);
    if (safe_blocks == 0) return;
    if (kv_pool_->CanonicalizeCompletedBlocks(seq_id, safe_blocks) > 0) {
      storage_.BindSlotPages(slot_idx, PageSpan(seq_id));
    }
  }

  // Captures an O(1) turn checkpoint at ids.size() tokens. Returns false when the state is not coherent
  // (invariant 3) or the boundary splits an image.
  bool CaptureCheckpoint(int slot_idx, uint64_t seq_id, const StateTenant& eff_tenant, std::span<const int> ids,
                         std::span<const dsv::Dsv41ImageInput> imgs, const Dsv41CheckpointState& state, bool refresh) {
    if (ids.empty() || state.tokens != ids.size()) return false;
    Dsv41CheckpointState st = state;
    st.written_tokens = std::min(state.written_tokens, WrittenTokens(seq_id));
    if (!Dsv41CheckpointCoherent(st)) return false;
    if (ClampDsv41CachedTokens(ids.size(), imgs, cfg_.vision) != ids.size()) return false;
    const bool mtp_valid = opts_.mtp_enabled && state.mtp_window_valid;
    const size_t n = ids.size();
    const int rem = int(n % kKvPageTokens);
    PruneOrphanedOffGridCheckpoints();
    if (rem == 0) {
      const size_t block_idx = n / kKvPageTokens - 1;
      const auto existing = kv_pool_->GetGdpCheckpoint(seq_id, block_idx);
      if (existing.has_value() && !refresh) {
        auto it = ckpt_store_.find(existing->checkpoint_id);
        // Keep an existing checkpoint unless the new one adds a valid DSpark window.
        if (it != ckpt_store_.end() && (CheckpointMtpValid(it->second) || !mtp_valid)) return true;
      }
      std::vector<uint8_t> bytes(StoredCheckpointBytes(), 0);
      storage_.ExtractTurnCheckpoint(slot_idx, bytes.data());
      SetCheckpointFlags(bytes, mtp_valid);
      const uint64_t cid = ++next_ckpt_id_;
      if (!kv_pool_->AttachGdpCheckpoint(seq_id, block_idx, cid, StoredCheckpointBytes())) return false;
      if (existing.has_value()) EraseCheckpoint(existing->checkpoint_id);
      StoreCheckpoint(cid, std::move(bytes));
      // The same page key can also name an older state without a DSpark window.
      if (mtp_valid && spill_store_) upgraded_checkpoints_.insert(cid);
      return true;
    }

    auto meta = dsv::ExtractDsv41CachedImageMeta(imgs, cfg_.vision, n);
    const int page_idx = int(n / kKvPageTokens);
    const size_t tail_len = geom_.PartialTailBytes(rem);
    const auto key = page_idx ? kv_pool_->SequenceBlockKey(seq_id, page_idx - 1) : std::nullopt;
    const auto suffix = key ? ids.last(rem) : ids;
    const size_t charge = StoredCheckpointBytes() + tail_len + suffix.size_bytes() + sizeof(OffGridCheckpoint);
    const size_t eff_budget = std::max<size_t>(cache_budget_bytes_, 2 * charge);
    if (charge > eff_budget) return false;

    auto match_key = key;
    for (auto it = off_grid_ckpts_.begin(); it != off_grid_ckpts_.end(); ++it) {
      if (it->tenant != eff_tenant || it->tokens != n) continue;
      const auto candidate = it->last_full_key ? ids.last(rem) : ids;
      if (!std::equal(it->suffix.begin(), it->suffix.end(), candidate.begin(), candidate.end()) ||
          !dsv::Dsv41ImagesPrefixMatch(it->images, imgs, cfg_.vision, n)) continue;
      if (it->last_full_key && !match_key) {
        match_key = Dsv41PrivatePrefixKey(eff_tenant, ids, ToDsv41ImageSpanDescs(imgs, cfg_.vision));
      }
      if (!it->last_full_key || it->last_full_key == match_key) {
        off_grid_ckpts_.splice(off_grid_ckpts_.begin(), off_grid_ckpts_, it);
        if (key && !it->last_full_key) {
          std::vector<int>(suffix.begin(), suffix.end()).swap(it->suffix);
          it->last_full_key = key;
          off_grid_used_bytes_ -= it->charge - charge;
          it->charge = charge;
        }
        if (refresh || (mtp_valid && !CheckpointMtpValid(it->ckpt_bytes))) {
          storage_.ExtractTurnCheckpoint(slot_idx, it->ckpt_bytes.data());
          SetCheckpointFlags(it->ckpt_bytes, mtp_valid);
          it->tail_bytes.resize(tail_len);
          storage_.TransferPartialTail(slot_idx, page_idx, rem, it->tail_bytes.data(), /*restore=*/false);
        }
        return true;
      }
    }
    EvictHostCheckpointsFor(charge, eff_budget, /*prefer_evict_off_grid=*/false);
    OffGridCheckpoint ckpt;
    ckpt.tenant = eff_tenant;
    ckpt.tokens = n;
    ckpt.last_full_key = key;
    ckpt.suffix.assign(suffix.begin(), suffix.end());
    ckpt.images = std::move(meta);
    ckpt.ckpt_bytes.assign(StoredCheckpointBytes(), 0);
    ckpt.tail_bytes.resize(tail_len);
    ckpt.charge = charge;
    storage_.ExtractTurnCheckpoint(slot_idx, ckpt.ckpt_bytes.data());
    SetCheckpointFlags(ckpt.ckpt_bytes, mtp_valid);
    storage_.TransferPartialTail(slot_idx, page_idx, rem, ckpt.tail_bytes.data(), /*restore=*/false);
    off_grid_used_bytes_ += charge;
    off_grid_ckpts_.push_front(std::move(ckpt));
    return true;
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

  // Non-preemptive expansion ahead of speculative verification so full 1 + k accepted lengths fit.
  bool TryExpandForSpeculativePages(uint32_t total_pages_needed) {
    if (total_pages_needed == 0) return false;
    DrainSpillCompletions();
    if (NeedsLowWaterExpand(total_pages_needed, 0)) return EnsurePagesOrExpand(total_pages_needed, 0);
    return false;
  }

  // Clamps a speculative draft count so 1 + k tokens fit within reserved base pages plus avail_extra_pages.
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
    const int rem = SequenceRemainingInCurrentPage(seq_id);
    if (rem > 0) return std::min(k, rem - 1);
    return (base_need > 0) ? std::min(k, int(kKvPageTokens) - 1) : 0;
  }

  // Pre-step page reservation before any device state changes: expands segments or LIFO-pauses newer
  // sequences while every sequence is still consistent (invariant 4). extra_reserved_pages counts pages
  // already promised to older peers in the same batch step.
  template <class PauseCallback>
  CommitOutcome EnsureCapacityForStep(uint64_t seq_id, size_t next_tokens, bool allow_preempt,
                                      PauseCallback&& on_pause_victim, uint32_t extra_reserved_pages = 0) {
    if (next_tokens == 0) return CommitOutcome::Ok;
    const uint32_t need = kv_pool_->PagesNeededToAppend(seq_id, next_tokens).value_or(0);
    if (need == 0) return CommitOutcome::Ok;
    DrainSpillCompletions();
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
          if (IsSequenceActive(seq_id)) PauseSequence(FindSlotForSeq(seq_id), seq_id, /*keep_in_cache=*/true);
          return CommitOutcome::SelfPaused;
        }
        const uint64_t victim = *newest_seq;
        on_pause_victim(victim);
        if (IsSequenceActive(victim)) PauseSequence(FindSlotForSeq(victim), victim, /*keep_in_cache=*/true);
        avail = AllocatableAndEvictablePages();
      }
    }
    if (avail < uint64_t(total_need)) {
      pressure_ceiling_ = true;
      return CommitOutcome::SingleSessionCeiling;
    }
    return CommitOutcome::Ok;
  }

  // Commits newly generated tokens: expands segments, promotes overflow rows, and LIFO-pauses newer sequences
  // through on_pause_victim(victim_seq_id) at the hard ceiling. This is the decode path, so it uses the cached
  // clock and never reads the NVMe sensor or the wall clock.
  template <class PauseCallback>
  CommitOutcome CommitDecodeTokens(int slot_idx, uint64_t seq_id, std::span<const int> committed, bool can_canonicalize,
                                   bool allow_preempt, PauseCallback&& on_pause_victim) {
    if (committed.empty()) return CommitOutcome::Ok;
    // Each slot owns one 64-token overflow page, so one commit may cross at most one page boundary.
    if (committed.size() > kKvPageTokens) {
      throw std::invalid_argument("deepseekv41 paged kv: CommitDecodeTokens exceeds the 64-token overflow page");
    }
    const auto prev = kv_pool_->GetPageTableView(seq_id);
    const int prev_pages = prev.num_pages;
    const int prev_tokens = prev.token_count;
    const uint32_t need = kv_pool_->PagesNeededToAppend(seq_id, committed.size()).value_or(0);
    if (need > 0) {
      DrainSpillCompletions();
      if (NeedsLowWaterExpand(need, 0)) EnsurePagesOrExpand(need, 0);
    }

    // The forward pass already wrote these rows through the old page table (the tail page and the overflow
    // page). Append without canonicalization, so a page that completes here cannot be replaced by a shared
    // page before its rows are in place; canonicalize after the copy below.
    auto try_append = [&]() {
      const auto gr = kv_pool_->AppendTokens(seq_id, committed, CheapClock(), /*canonicalize_completed=*/false);
      ReclaimEvictedCheckpoints();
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
          if (IsSequenceActive(seq_id)) PauseSequence(FindSlotForSeq(seq_id), seq_id, /*keep_in_cache=*/true);
          return CommitOutcome::SelfPaused;
        }
        const uint64_t victim = *newest_seq;
        on_pause_victim(victim);
        if (IsSequenceActive(victim)) PauseSequence(FindSlotForSeq(victim), victim, /*keep_in_cache=*/true);
        gr = try_append();
      }
    }

    if (gr.status != GrowStatus::Ok) {
      pressure_ceiling_ = true;
      return CommitOutcome::SingleSessionCeiling;
    }

    if (need > 0) TouchHighUsageIfNeeded();
    // A shared partial tail would mean that the forward pass already wrote this sequence's rows into a page
    // that another reader holds. Partial tails are always private (only completed pages canonicalize, and an
    // off-grid restore copies the tail into a fresh page), so this is a broken invariant, not a copy to do.
    if (gr.cow_copy.has_value()) {
      throw std::logic_error("deepseekv41 paged kv: decode wrote rows into a shared tail page");
    }
    const auto next = kv_pool_->GetPageTableView(seq_id);
    seq_written_tokens_[seq_id] = size_t(std::max(0, next.token_count));
    if (next.num_pages > prev_pages) {
      const int overflow_tokens = std::min(next.token_count - prev_pages * int(kKvPageTokens), int(kKvPageTokens));
      if (overflow_tokens > 0) storage_.CopyOverflowToPage(slot_idx, next.page_ids[prev_pages], overflow_tokens);
    }
    // Page IDs change only on growth here; canonicalization below rebinds when a page becomes shared.
    if (next.num_pages != prev_pages) storage_.BindSlotPages(slot_idx, PageSpan(seq_id));
    if (can_canonicalize && (prev_tokens / int(kKvPageTokens)) != (next.token_count / int(kKvPageTokens))) {
      CanonicalizeCompletedBlocks(slot_idx, seq_id, size_t(next.token_count) / kKvPageTokens);
    }
    return CommitOutcome::Ok;
  }

  void PauseSequence(int slot_idx, uint64_t seq_id, bool keep_in_cache) {
    if (IsSequenceActive(seq_id)) {
      kv_pool_->ReleaseSequence(seq_id, keep_in_cache);
      kv_pool_->RecordPreemption();
      ReclaimEvictedCheckpoints();
    }
    seq_admit_order_.erase(seq_id);
    seq_written_tokens_.erase(seq_id);
    UnbindSlot(slot_idx, seq_id);
  }

  void ReleaseSequence(int slot_idx, uint64_t seq_id, bool keep_in_cache) {
    if (IsSequenceActive(seq_id)) {
      kv_pool_->ReleaseSequence(seq_id, keep_in_cache);
      ReclaimEvictedCheckpoints();
      EnqueueProvenWriteThroughs();
      if (spill_store_) {
        const uint32_t low_water = std::min<uint32_t>(std::max<uint32_t>(1u, kv_pool_->TotalPages() / 8u), 64u);
        if (kv_pool_->Counts().free_pages < low_water && kv_pool_->ColdLeafCount() > 0) SpillColdPages(32);
      }
    }
    seq_admit_order_.erase(seq_id);
    seq_written_tokens_.erase(seq_id);
    UnbindSlot(slot_idx, seq_id);
    PruneOrphanedOffGridCheckpoints();
    MaybeContractSegments();
  }

  auto SpillWriter(PoolClock clk) {
    return KvSpillWriter{*kv_pool_, *spill_store_, clk, storage_, ckpt_store_, &upgraded_checkpoints_};
  }

  size_t EnqueueProvenWriteThroughs(size_t max_pages = 64) {
    if (!spill_store_) return 0;
    DrainSpillCompletions();
    const PoolClock clk = NowClock();
    return SpillWriter(clk).Proven(max_pages);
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
        SpillWriter(clk).Evicted(item);
        ++enqueued_count;
      }
      ReclaimEvictedCheckpoints();
      if (spills.empty() && ev.spill_decision != SpillDecision::Enqueue) break;
    }
    return enqueued_count;
  }

  // Pages that a new allocation can use without evicting cold cache. Cold pages count only while a recent
  // expansion hit the host-RAM reserve, the GPU headroom or a failed allocation (same rule as #182): while
  // headroom permits, the pool grows a segment rather than evict cached pages of live conversations. The
  // backoff keeps a pool at the ceiling from re-probing /proc on every page boundary.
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
    // Invariant 8: finalize a drained retiring segment first so it never blocks expansion.
    TryFinalizeRetiringSegment();
    bool expanded_any = false;
    const uint64_t seg_bytes = geom_.SegmentAllocBytes(kv_pool_->PagesPerSegment());
    const uint32_t low_water = std::max<uint32_t>(1u, kv_pool_->PagesPerSegment() / 4u);
    while (kv_pool_->CanExpandSegment()) {
      if (ExpandAvailablePages(cold_matched_pages) >= uint64_t(need_pages) + uint64_t(low_water)) break;
      // Invariant 7: probe fresh host headroom on every expansion iteration.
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
      // Invariant 5: allocate device memory before the pool changes, so an OOM leaves the pool intact.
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
    // Invariant 8: never move cold pages into Spilling without --state-dir.
    const bool can_spill = allow_spill_cold && spill_store_ != nullptr;
    const auto sr = kv_pool_->BeginShrinkTailSegment(clk, can_spill, reason);
    if (!sr.started) return false;

    auto enqueued = kv_pool_->DrainEnqueuedSpills();
    if (spill_store_) {
      for (const auto& item : enqueued) {
        SpillWriter(clk).Evicted(item);
      }
    }
    if (!sr.relocations.empty()) {
      for (const auto& rel : sr.relocations) {
        storage_.CopyPageRows(rel.dst_page_id, 0, rel.src_page_id, 0, int(rel.rows));
      }
      for (uint64_t seq_id : sr.remapped_seq_ids) {
        const int slot_idx = FindSlotForSeq(seq_id);
        if (slot_idx >= 0) storage_.BindSlotPages(slot_idx, PageSpan(seq_id));
      }
    }
    ReclaimEvictedCheckpoints();
    // Invariant 6: TryFinalizeRetiringSegment synchronizes the device before the segment is freed.
    if (sr.ready_to_finalize) return TryFinalizeRetiringSegment();
    return false;
  }

  // #297: releases tail segments on demand, down to target_segments or the segments that active pages need.
  std::string ReleaseSegmentsJson(uint32_t target_segments) {
    auto json = ReleaseKvSegments(*kv_pool_, target_segments, geom_.SegmentAllocBytes(kv_pool_->PagesPerSegment()),
                                  [this] { return ShrinkTailSegmentNow(/*allow_spill_cold=*/false); });
    PruneOrphanedOffGridCheckpoints();
    return json;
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
    const bool host_tight = (ps.valid && ps.host_available_bytes < reserve_bytes_) ||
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

  // Exact schema_version 1 live KV pool telemetry JSON (zero prompt text, zero paths, zero tenant hashes).
  std::string StatusJson(std::string_view model_name, std::span<const Dsv41SessionTelemetryItem> sessions,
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
        ? ReadThermal() : std::numeric_limits<double>::quiet_NaN();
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
    // Invariant 9: JSON null when PSI is absent or not finite.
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
      const auto br = IsSequenceActive(s.pool_seq_id) ? kv_pool_->GetSequencePageBreakdown(s.pool_seq_id)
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
    static constexpr char kTag[] = "crucible-dsv41-bypass-v1";
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
    sha.Update(reinterpret_cast<const uint8_t*>(&nonce), sizeof(nonce));
    return sha.Digest();
  }

  bool IsSequenceActive(uint64_t seq_id) const noexcept {
    return seq_id != 0 && kv_pool_->GetPageTableView(seq_id).num_pages > 0;
  }

  int FindSlotForSeq(uint64_t seq_id) const noexcept {
    for (size_t i = 0; i < slot_seq_map_.size(); ++i) {
      if (slot_seq_map_[i] == seq_id) return int(i);
    }
    return -1;
  }

  void UnbindSlot(int slot_idx, uint64_t seq_id) {
    // A late close of a paused sequence must not unbind the next owner of this slot.
    if (slot_idx < 0 || size_t(slot_idx) >= slot_seq_map_.size() || slot_seq_map_[size_t(slot_idx)] != seq_id) return;
    slot_seq_map_[size_t(slot_idx)] = 0;
    storage_.BindSlotPages(slot_idx, {});
  }

  static bool CheckpointMtpValid(const std::vector<uint8_t>& bytes) noexcept {
    return !bytes.empty() && (bytes.back() & 1u) != 0;
  }

  static void SetCheckpointFlags(std::vector<uint8_t>& bytes, bool mtp_valid) noexcept {
    if (bytes.size() < kCkptTrailerBytes) return;
    std::fill(bytes.end() - kCkptTrailerBytes, bytes.end(), uint8_t{0});
    bytes.back() = mtp_valid ? 1u : 0u;
  }

  double ElapsedSeconds() const noexcept { return std::chrono::duration<double>(Clock::now() - start_time_).count(); }

  // The last reading of the background sampler: one atomic load, no sysfs access on this thread.
  double ReadThermal() {
    ++thermal_reads_;
    return thermal_.CachedCelsius();
  }

  static uint64_t LocalDayId() noexcept {
    const std::time_t wall = std::time(nullptr);
    struct tm lt{};
    ::localtime_r(&wall, &lt);
    return uint64_t(lt.tm_year + 1900) * 10000ULL + uint64_t(lt.tm_mon + 1) * 100ULL + uint64_t(lt.tm_mday);
  }

  // Full clock (wall day and fresh NVMe sensor). Maintenance and admission paths only.
  PoolClock NowClock() {
    const double now_s = ElapsedSeconds();
    if (!spill_store_) return PoolClock{now_s, 0, 40.0};
    cached_day_id_ = LocalDayId();
    cached_temp_c_ = ReadThermal();
    return PoolClock{now_s, cached_day_id_, cached_temp_c_};
  }

  void RefreshCachedClock() {
    if (!spill_store_) {
      cached_day_id_ = 0;
      cached_temp_c_ = 40.0;
      return;
    }
    cached_day_id_ = LocalDayId();
    cached_temp_c_ = ReadThermal();
  }

  // Cheap monotonic clock for the decode path: one steady_clock read and one lock-free atomic
  // thermal read (zero sysfs or wall clock access; enforces the 5 s stale-sampler +inf guard).
  PoolClock CheapClock() const noexcept {
    return PoolClock{ElapsedSeconds(), cached_day_id_, spill_store_ ? thermal_.CachedCelsius() : 40.0};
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
        const PoolClock clk = CheapClock();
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

  void EraseCheckpoint(uint64_t cid) {
    upgraded_checkpoints_.erase(cid);
    ckpt_store_.erase(cid);
    if (auto lit = ckpt_lru_pos_.find(cid); lit != ckpt_lru_pos_.end()) {
      ckpt_lru_.erase(lit->second);
      ckpt_lru_pos_.erase(lit);
    }
  }

  void ReclaimEvictedCheckpoints() {
    const auto evicted = kv_pool_->DrainEvictedGdpCheckpoints();
    for (const auto& meta : evicted) EraseCheckpoint(meta.checkpoint_id);
  }

  void TouchCheckpoint(uint64_t cid) {
    if (auto lit = ckpt_lru_pos_.find(cid); lit != ckpt_lru_pos_.end()) {
      ckpt_lru_.splice(ckpt_lru_.end(), ckpt_lru_, lit->second);
    }
  }

  size_t HostCheckpointBytes() const noexcept {
    return ckpt_store_.size() * StoredCheckpointBytes() + off_grid_used_bytes_;
  }

  void EvictHostCheckpointsFor(size_t incoming, size_t budget, bool prefer_evict_off_grid,
                               std::span<const uint64_t> pinned = {},
                               const OffGridCheckpoint* protected_off = nullptr) {
    auto is_pinned = [&](uint64_t id) {
      return std::find(pinned.begin(), pinned.end(), id) != pinned.end();
    };
    auto evict_oldest_grid = [&]() -> bool {
      auto victim = std::find_if(ckpt_lru_.begin(), ckpt_lru_.end(), [&](uint64_t id) { return !is_pinned(id); });
      if (victim == ckpt_lru_.end()) return false;
      const uint64_t cid = *victim;
      ckpt_lru_.erase(victim);
      ckpt_lru_pos_.erase(cid);
      EraseCheckpoint(cid);
      return true;
    };
    auto evict_oldest_off_grid = [&]() -> bool {
      for (auto it = off_grid_ckpts_.end(); it != off_grid_ckpts_.begin();) {
        --it;
        if (&(*it) == protected_off) continue;
        off_grid_used_bytes_ -= it->charge;
        off_grid_ckpts_.erase(it);
        return true;
      }
      return false;
    };
    while (HostCheckpointBytes() + incoming > budget) {
      const size_t grid_bytes = ckpt_store_.size() * StoredCheckpointBytes();
      if (prefer_evict_off_grid) {
        if (off_grid_used_bytes_ > budget / 2 && evict_oldest_off_grid()) {
        } else if (evict_oldest_grid()) {
        } else if (evict_oldest_off_grid()) {
        } else {
          break;
        }
      } else {
        if (grid_bytes > budget / 2 && evict_oldest_grid()) {
        } else if (evict_oldest_off_grid()) {
        } else if (evict_oldest_grid()) {
        } else {
          break;
        }
      }
    }
  }

  bool StoreCheckpoint(uint64_t cid, std::vector<uint8_t> payload, std::span<const uint64_t> pinned = {},
                       bool optional = false, const OffGridCheckpoint* protected_off = nullptr) {
    EraseCheckpoint(cid);
    const size_t entry = StoredCheckpointBytes();
    const size_t budget = std::max<size_t>(cache_budget_bytes_, 4 * entry);
    EvictHostCheckpointsFor(entry, budget, /*prefer_evict_off_grid=*/true, pinned, protected_off);
    if (optional && HostCheckpointBytes() + entry > budget) return false;
    bool pushed = false;
    try {
      ckpt_lru_.push_back(cid);
      pushed = true;
      ckpt_lru_pos_[cid] = std::prev(ckpt_lru_.end());
      ckpt_store_.emplace(cid, std::move(payload));
    } catch (...) {
      ckpt_store_.erase(cid);
      if (auto pit = ckpt_lru_pos_.find(cid); pit != ckpt_lru_pos_.end()) {
        ckpt_lru_.erase(pit->second);
        ckpt_lru_pos_.erase(pit);
      } else if (pushed) {
        ckpt_lru_.pop_back();
      }
      throw;
    }
    return true;
  }

  // Drops off-grid checkpoints whose last full page left both the pool and the spill tier.
  // Runs only after cold evictions, and never on the per-step decode path.
  void PruneOrphanedOffGridCheckpoints() {
    if (!kv_pool_) return;
    const uint64_t evictions = kv_pool_->Stats().cold_evictions;
    if (evictions == pruned_at_evictions_ && !prune_recheck_) return;
    pruned_at_evictions_ = evictions;
    prune_recheck_ = false;
    for (auto it = off_grid_ckpts_.begin(); it != off_grid_ckpts_.end();) {
      bool orphaned = it->last_full_key.has_value() && !kv_pool_->HasPrefixKey(*it->last_full_key);
      if (orphaned && spill_store_) {
        if (spill_store_->HasPendingPage(*it->last_full_key)) {
          prune_recheck_ = true;
          orphaned = false;
        } else {
          orphaned = !spill_store_->HasPage(*it->last_full_key);
        }
      }
      if (orphaned) {
        off_grid_used_bytes_ -= it->charge;
        it = off_grid_ckpts_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void ReloadSpilledPrefixPages(const StateTenant& tenant, std::span<const int> tokens,
                                std::span<const dsv::Dsv41ImageInput> imgs_input,
                                std::span<const ImageSpanDesc> imgs, bool need_mtp) {
    if (!spill_store_ || tokens.size() < kKvPageTokens) return;
    const PrefixPlan plan = kv_pool_->PlanPrefix(tenant, tokens, imgs);
    // Same rule as mtp_ok in FindPagedMatch (tokens is the prompt without its last token).
    auto window_required = [&](size_t n) {
      return need_mtp && tokens.size() + 1 - n < size_t(std::max(1, cfg_.geom.sliding_window));
    };
    auto matches_tail = [&](const PageKey& key, size_t blocks) {
      for (const auto& c : off_grid_ckpts_) {
        if (c.tokens / kKvPageTokens != blocks || c.tokens > tokens.size() || c.tenant != tenant) continue;
        if (c.last_full_key && c.last_full_key != key) continue;
        const auto suffix = tokens.first(c.tokens).last(c.suffix.size());
        if (!std::equal(c.suffix.begin(), c.suffix.end(), suffix.begin())) continue;
        if (window_required(c.tokens) && !CheckpointMtpValid(c.ckpt_bytes)) continue;
        if (dsv::Dsv41ImagesPrefixMatch(c.images, imgs_input, cfg_.vision, c.tokens) &&
            ClampDsv41CachedTokens(c.tokens, imgs_input, cfg_.vision) == c.tokens) return true;
      }
      return false;
    };
    auto keys = PlanSpilledPrefix(*spill_store_, plan, tenant, tokens, imgs, matches_tail);
    // The shared plan ends at the last page with any checkpoint. A page above the last checkpoint that this request can
    // resume from costs a read and a pool page, and FindPagedMatch then rejects it.
    while (!keys.empty()) {
      const size_t blocks = plan.matched_nodes.size() + keys.size();
      if (spill_store_->HasGdpCheckpoint(keys.back(), window_required(blocks * kKvPageTokens)) ||
          matches_tail(keys.back(), blocks)) break;
      keys.pop_back();
    }
    if (keys.empty()) return;
    uint32_t parent_node = plan.matched_nodes.empty() ? kInvalidTreeNode : plan.matched_nodes.back();
    std::vector<uint8_t> page_buf(geom_.page_payload_bytes);
    const PoolClock clk = CheapClock();
    for (size_t i = 0; i < keys.size(); ++i) {
      const auto& key = keys[i];
      const auto blk = tokens.subspan((plan.matched_nodes.size() + i) * kKvPageTokens, kKvPageTokens);
      // Do not count the cold ancestors of this prefix as space for its next page.
      const uint32_t reload_matched = uint32_t(plan.cold_matched_pages + i);
      if (NeedsLowWaterExpand(1, reload_matched)) EnsurePagesOrExpand(1, reload_matched);
      if (!spill_store_->TryReloadPage(key, page_buf.data(), page_buf.size())) break;
      const auto restore = [&](int32_t pid) {
        // Allocation already evicted the old leaf, even if the copy fails.
        ReclaimEvictedCheckpoints();
        storage_.RestoreKvPage(pid, page_buf.data());
      };
      if (!kv_pool_->RestoreColdPageAfter(parent_node, key, blk, clk, restore)) break;
    }
  }

  size_t FindPagedMatch(const StateTenant& tenant, std::span<const int> ids, std::span<const dsv::Dsv41ImageInput> imgs,
                        const std::vector<ImageSpanDesc>& img_spans, bool need_mtp,
                        std::list<OffGridCheckpoint>::iterator& best_off, uint64_t& best_full_cid,
                        bool allow_reload = false) {
    best_off = off_grid_ckpts_.end();
    best_full_cid = 0;
    const PrefixPlan plan = kv_pool_->PlanPrefix(tenant, ids, img_spans);
    const size_t avail_full = plan.matched_nodes.size();
    // ids is the prompt without its last token. Same rule as Dsv41SnapshotEligible: a checkpoint without a valid
    // MTP window serves a DSpark request only when the suffix prefill (>= 1 sliding window) rebuilds that window.
    const size_t prompt_len = ids.size() + 1;
    const size_t mtp_rebuild = size_t(std::max(1, cfg_.geom.sliding_window));
    auto mtp_ok = [&](const std::vector<uint8_t>& ckpt, size_t n) {
      return !need_mtp || CheckpointMtpValid(ckpt) || prompt_len - n >= mtp_rebuild;
    };
    size_t match = 0;
    for (size_t b = avail_full; b-- > 0;) {
      const auto meta = kv_pool_->GetNodeGdpCheckpoint(plan.matched_nodes[b]);
      if (!meta.has_value()) continue;
      auto it = ckpt_store_.find(meta->checkpoint_id);
      const size_t n = (b + 1) * kKvPageTokens;
      if (it == ckpt_store_.end() || !mtp_ok(it->second, n)) continue;
      if (ClampDsv41CachedTokens(n, imgs, cfg_.vision) == n) {
        match = n;
        best_full_cid = meta->checkpoint_id;
        break;
      }
    }
    for (auto it = off_grid_ckpts_.begin(); it != off_grid_ckpts_.end(); ++it) {
      const size_t n = it->tokens;
      if (n <= match || n > ids.size() || (n / kKvPageTokens) > avail_full || it->tenant != tenant) continue;
      if (!mtp_ok(it->ckpt_bytes, n)) continue;
      // PlanPrefix checked every full page against the tree, including the tokens
      // and parent. Its last matched hash covers the entire canonical prefix.
      if (it->last_full_key && it->last_full_key->prefix_block_hash != plan.matched_hashes[n / kKvPageTokens - 1]) continue;
      const auto suffix = ids.first(n).last(it->suffix.size());
      if (!std::equal(it->suffix.begin(), it->suffix.end(), suffix.begin()) ||
          !dsv::Dsv41ImagesPrefixMatch(it->images, imgs, cfg_.vision, n)) continue;
      if (ClampDsv41CachedTokens(n, imgs, cfg_.vision) != n) continue;
      match = n;
      best_off = it;
      best_full_cid = 0;
    }
    // Host checkpoints and physical pages have separate lifetimes. Peek stays RAM-only.
    // Validate a better disk candidate before it can displace a usable MTP or partial hit.
    if (allow_reload && spill_store_) {
      for (size_t b = avail_full; b-- > 0;) {
        const size_t n = (b + 1) * kKvPageTokens;
        if (n <= match) break;
        if (ClampDsv41CachedTokens(n, imgs, cfg_.vision) != n) continue;
        const auto meta = kv_pool_->GetNodeGdpCheckpoint(plan.matched_nodes[b]);
        // A resident checkpoint can lack the DSpark window present on disk.
        const auto image = ComputeBlockImageDigest(img_spans, b * kKvPageTokens, kKvPageTokens);
        const PageKey key{tenant, plan.matched_hashes[b], image};
        if (!spill_store_->HasGdpCheckpoint(key, need_mtp && prompt_len - n < mtp_rebuild)) continue;
        std::vector<uint8_t> bytes;
        if (!spill_store_->TryReloadGdpCheckpoint(key, bytes, StoredCheckpointBytes()) || !mtp_ok(bytes, n)) continue;
        // A new ID, not the resident one: the store can refuse the payload (budget) and the attach can fail, and the
        // node must then still name a resident checkpoint that is in the store.
        const uint64_t cid = ++next_ckpt_id_;
        const uint64_t resident_cid = meta ? meta->checkpoint_id : 0;
        const std::array<uint64_t, 2> pinned{best_full_cid, resident_cid};
        const auto* keep = best_off == off_grid_ckpts_.end() ? nullptr : &*best_off;
        if (!StoreCheckpoint(cid, std::move(bytes), pinned, /*optional=*/true, keep)) continue;
        if (!kv_pool_->AttachGdpCheckpointByKey(key, uint32_t(n), cid, StoredCheckpointBytes())) {
          EraseCheckpoint(cid);
          continue;
        }
        if (resident_cid != 0) EraseCheckpoint(resident_cid);
        best_off = off_grid_ckpts_.end();
        best_full_cid = cid;
        return n;
      }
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

  dsv::DeepseekV41Config cfg_;
  dsv::Dsv41PagedKvGeometry geom_;
  Dsv41PagedStorage& storage_;
  Dsv41PagedKvOptions opts_;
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
  uint64_t next_ckpt_id_ = 0;
  uint64_t cached_day_id_ = 0;
  double cached_temp_c_ = 40.0;
  uint64_t thermal_reads_ = 0;

  std::unique_ptr<KvPagePool> kv_pool_;
  std::unique_ptr<FifoAdmissionController> admission_;
  std::unique_ptr<crucible::nemochonk::KvPageSpillStore> spill_store_;
  crucible::nemochonk::NvmeThermalReader thermal_;
  crucible::nemochonk::HostPressureReader pressure_;
  std::vector<uint64_t> slot_seq_map_;
  std::unordered_map<uint64_t, uint64_t> seq_admit_order_;
  std::unordered_map<uint64_t, size_t> seq_written_tokens_;
  std::unordered_map<uint64_t, std::vector<uint8_t>> ckpt_store_;
  std::unordered_set<uint64_t> upgraded_checkpoints_;
  std::list<uint64_t> ckpt_lru_;
  std::unordered_map<uint64_t, std::list<uint64_t>::iterator> ckpt_lru_pos_;
  std::list<OffGridCheckpoint> off_grid_ckpts_;
  size_t off_grid_used_bytes_ = 0;
  uint64_t pruned_at_evictions_ = 0;
  bool prune_recheck_ = false;
};

}  // namespace crucible::ffi::deepseekv41
