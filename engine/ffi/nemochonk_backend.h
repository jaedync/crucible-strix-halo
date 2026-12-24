#pragma once
#include "nemochonk_cache.h"
#include "../switches.h"
#include <cstdio>
#include "../layers/numerics.h"
#include "../model/nemochonk/model.h"
#include "../model/nemochonk/dflash2_pack.h"
#include "../model/nemochonk/schema.h"
#include "../runtime/ablate_request.h"
#include "../runtime/constraint_vocab.h"
#include "../runtime/kv_page_pool.h"
#include "../runtime/kv_pool_release.h"
#include "../runtime/kv_spill_policy.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/sampling_penalty.h"
#include "../runtime/draft_policy.h"
#include "../serve/serve_settings.h"
#include "../gfx1151/runtime_memory_policy.h"
#ifdef __HIPCC__
#include "../runtime/batch_admission.h"
#include "../model/nemochonk/weights.h"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <deque>
#include <iomanip>
#include <iterator>
#include <list>
#include <locale>
#include <span>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace crucible::nemochonk {
inline constexpr int kEos = 2, kEndInst = 4, kEndToolResults = 8;
inline constexpr int kToolCalls = 9, kArgs = 32, kThinkStart = 34, kThinkEnd = 35;

inline bool FitsNano(uint64_t need, uint64_t available, int reserve_mib) {
  return reserve_mib >= 0 && available >= need && available-need >= (uint64_t(reserve_mib) << 20);
}

inline bool FitsSession(uint64_t extra, int cache_mib, uint64_t host, uint64_t device, int reserve_mib) {
  const uint64_t cache=uint64_t(cache_mib)<<20;
  return cache_mib>=0 && host>=cache && device>=extra && FitsNano(extra,host-cache,reserve_mib);
}

struct NemoPagedOptions {
  uint32_t kv_pool_pages = 0;
  uint32_t kv_pages_per_segment = 0;
  uint32_t kv_min_segments = 0;
  uint32_t kv_max_segments = 0;
  uint64_t reserve_bytes = uint64_t(8192) << 20;
  double idle_shrink_seconds = 45.0;
  double cold_max_idle_seconds = 0.0;
  std::string state_dir;
  int state_disk_gib = 64;
  int state_disk_write_gib_per_day = 300;
  int state_disk_max_temp_c = 0;
  int state_disk_write_delay_ms = 0;
  int prefill_checkpoint_interval = 0;
};

// The general FifoAdmissionController publishes unmatched blocks at admission.
// Nemo must reserve the full prompt but keep unwritten pages private, including
// when a queued request wakes after its safe prefix has changed residency.
class NemoPromptFifo {
  struct Pending {
    SequenceRequest request;
    size_t match_limit;
    uint64_t order;
  };
  KvPagePool& pool_;
  std::deque<Pending> queue_;
  uint64_t order_ = 0;

  bool Admit(const Pending& p, PoolClock clock, AdmitResult* result) {
    const auto& r = p.request;
    return pool_.OpenSequence(r.request_id, r.tenant, r.prompt_tokens, r.images, clock, p.order,
                              result, p.match_limit, /*canonicalize_unmatched=*/false);
  }
 public:
  explicit NemoPromptFifo(KvPagePool& pool) : pool_(pool) {}
  size_t QueueSize() const noexcept { return queue_.size(); }
  bool IsQueued(uint64_t id) const {
    return std::any_of(queue_.begin(), queue_.end(), [id](const Pending& p) { return p.request.request_id == id; });
  }
  AdmitResult Submit(SequenceRequest request, size_t match_limit, PoolClock clock) {
    if (request.prompt_tokens.empty()) return {AdmitStatus::RejectedEmpty};
    const auto id = request.request_id;
    if (!id || pool_.HasSequence(id) || IsQueued(id)) return {AdmitStatus::RejectedDuplicate};
    if (request.prompt_tokens.size() > size_t(std::numeric_limits<int32_t>::max()) ||
        KvPagePool::PagesForTokens(request.prompt_tokens.size()) > pool_.MaxTotalPages())
      return {AdmitStatus::RejectedExceedsPool};
    Pending pending{std::move(request), match_limit, ++order_};
    AdmitResult result;
    if (queue_.empty() && Admit(pending, clock, &result)) return result;
    result.queue_position = queue_.size();
    queue_.push_back(std::move(pending));
    return result;
  }
  std::vector<uint64_t> TryAdmitFront(PoolClock clock) {
    std::vector<uint64_t> admitted;
    while (!queue_.empty() && Admit(queue_.front(), clock, nullptr)) {
      admitted.push_back(queue_.front().request.request_id);
      queue_.pop_front();
    }
    return admitted;
  }
  std::vector<uint64_t> CompleteSequence(uint64_t id, PoolClock clock) {
    if (!pool_.ReleaseSequence(id, /*keep_in_cache=*/true)) return {};
    return TryAdmitFront(clock);
  }
  std::vector<uint64_t> CancelSequence(uint64_t id, PoolClock clock, bool keep_prefix = true) {
    const auto removed = std::erase_if(queue_, [id](const Pending& p) { return p.request.request_id == id; });
    if (!removed && !pool_.ReleaseSequence(id, keep_prefix)) return {};
    return TryAdmitFront(clock);
  }
  std::vector<uint64_t> CompleteSpill(int32_t page, bool success, PoolClock clock) {
    if (!pool_.CompleteSpill(page, success)) return {};
    return TryAdmitFront(clock);
  }
  void CheckInvariants() const {
    pool_.CheckInvariants();
    for (const auto& p : queue_)
      if (pool_.HasSequence(p.request.request_id)) throw std::logic_error("active request in prompt queue");
  }
};

inline StateTenant NemoRoutedTenant(const StateTenant& tenant, MoeRoute route,
                                    std::string_view router_bias_sha256 = {}) {
  static constexpr char kTag[] = "crucible-nemochonk-route-v1";
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
  sha.Update(tenant.data(), tenant.size());
  HashLittleEndian32(sha, uint32_t(route.top_k));
  HashLittleEndian32(sha, uint32_t(route.alpha_norm));
  if (route.bias && !router_bias_sha256.empty()) {
    static constexpr char kBiasTag[] = "|router_bias_v1:";
    sha.Update(reinterpret_cast<const uint8_t*>(kBiasTag), sizeof(kBiasTag) - 1);
    sha.Update(reinterpret_cast<const uint8_t*>(router_bias_sha256.data()), router_bias_sha256.size());
  }
  return sha.Digest();
}

class NemoSession final : public ffi::SessionBackend {
  using Clock = std::chrono::steady_clock;
  using Events = ffi::Events;
  using Event = ffi::Event;
  // The rows where a sequence changed between native and routed experts. The first change starts routed rows.
  // Equal tokens can have different histories: a follow-up reads part of an evicted reply again, or one prompt
  // holds what another request generated. KV and recurrent state depend on every earlier row, so the tenant
  // of each block covers every change before the end of that block.
  struct RouteHistory {
    StateTenant route{};  // from RoutedTenant
    std::vector<int> changes;

    bool operator==(const RouteHistory& o) const {
      return changes == o.changes && (changes.empty() || route == o.route);
    }
    bool Routed() const { return !changes.empty(); }
    bool RoutedAt(int row) const {
      return (std::upper_bound(changes.begin(), changes.end(), row) - changes.begin()) % 2 == 1;
    }
    // Returns true when row starts a new span.
    bool Note(int row, bool routed) {
      if (routed == (changes.size() % 2 == 1)) return false;
      changes.push_back(row);
      return true;
    }
    size_t CountBefore(size_t rows) const {
      return size_t(std::lower_bound(changes.begin(), changes.end(), int(rows)) - changes.begin());
    }
    RouteHistory Prefix(size_t rows) const {
      return {route, {changes.begin(), changes.begin() + std::ptrdiff_t(CountBefore(rows))}};
    }
    TenantChain Chain() const {
      TenantChain chain;
      StateTenant tenant = route;
      for (const int row : changes) {
        Sha256 sha;
        sha.Update(tenant.data(), tenant.size());
        HashLittleEndian32(sha, uint32_t(row));
        tenant = sha.Digest();
        const size_t block = size_t(row) / kKvPageTokens;
        if (chain.empty() || chain.back().first_block != block) chain.push_back({block, tenant});
        else chain.back().tenant = tenant;
      }
      return chain;
    }
  };
  // A resumed request replays its tokens. Its state must come from the same history as before the pause.
  struct PausedRoutes {
    uint64_t id = 0;  // slot_generation of the paused event
    std::vector<int> ids;
    size_t start = 0;  // where the paused reply began
    RouteHistory routes;
  };
  struct OffGridCheckpoint {
    StateTenant tenant{};
    // Set when the recurrent state includes routed rows. The pages follow this history, not the native chain.
    RouteHistory routes;
    std::vector<int> ids;
    std::vector<CachedImageMeta> images;
    std::vector<uint8_t> gdp_bytes;
    std::vector<uint8_t> tail_bytes;
    size_t charge = 0;
    // Key of the last full page. A restore needs that page, so once it is gone from the pool and
    // from the spill tier the checkpoint can never match again. nullopt: no full page, or the page
    // was not in the prefix tree at capture; such a checkpoint is never pruned as an orphan.
    std::optional<PageKey> last_full_key;
    // Captured at, or later named by, cache_prefix_tokens or shared_prefix_tokens: an explicit
    // branch point that other requests resume from. Supersede never drops it; the LRU budget can.
    bool branch_point = false;
  };
  struct PromptRoute {
    MoeRoute thinking;
    size_t safe_prompt_tokens, routed_end;
    bool operator==(const PromptRoute&) const = default;
    bool Routed() const { return thinking.NonNative(); }
  };
  struct PagedMatch {
    size_t tokens = 0;
    std::list<OffGridCheckpoint>::iterator off_grid;
    uint64_t full_cid = 0;
    RouteHistory routes;  // of the matched rows
  };
  // draft_steps excludes root-only passes. Keep the complete width distribution
  // separate so the diagnostic denominator includes every target pass.
  struct SpecStats {
    int probes=0, hits=0, proposed=0, accepted=0;
    std::array<int,dflash::kBlockRows> widths{};
  };
  struct DFlashLineage {
    bool valid = false;
    bool ablate = false;
    bool cacheable = true;
    StateTenant tenant{};
    RouteHistory routes;
    std::vector<int> ids;
    std::vector<ImageSpanDesc> images;
  };
  static std::vector<ImageSpanDesc> PrefixImages(const std::vector<ImageSpanDesc>& imgs, size_t len) {
    std::vector<ImageSpanDesc> out;
    for (const auto& img : imgs) {
      if (img.end <= int32_t(len)) out.push_back(img);
    }
    return out;
  }
  struct Slot {
    PromptRoute route{};
    int index = 0, cursor = 0, last = 0;
    uint64_t id = 0;
    uint64_t pool_seq_id = 0;
    uint64_t admit_order = 0;
    StateTenant pool_tenant{};
    // Set when this request publishes its routed rows. Unset: it keeps them private and records no history.
    std::optional<StateTenant> reply_tenant;
    RouteHistory routes;                 // of the rows up to cursor
    std::optional<RouteHistory> replay;  // The prompt rows must follow this history.
    std::vector<ImageSpanDesc> pool_images;
    bool pool_seq_opened = false;
    Clock::time_point opened_at{};
    uint32_t spilled_pages = 0;
    Event progress;
    ffi::OpenRequest request;
    sampling::Options options;
    sampling::PhaseState phase;
    sampling::PenaltyHistory history;
    std::vector<int> output;  // the emitted tokens, for the check of Append
    PrefixCache::Resident cache;
    std::optional<LookupIndex> lookup;
    SpecStats stats;
    std::shared_ptr<Constraint> grammar;
    bool dead_end = false;
    bool held = false;  // at request.pause_at: no decode until AppendTokens or ReleaseHold
    bool appended = false;  // The prompt holds rows that decode wrote.
    std::vector<ImageInput> images;
    std::vector<StagedImage> staged_images;
    std::vector<EncodedImageSpan> encoded_images;
    DFlashLineage dflash_lineage;
  };
 public:
  NemoSession(Model& model, int capacity, bool draft, int cache_mib=0, bool resume=false, int slots=1,
              ConstraintFactory constraints={}, NemoPagedOptions paged_opts={})
      : model_(model), cache_(model,cache_mib,resume,draft), capacity_(capacity), draft_(draft),
        cache_budget_bytes_(size_t(std::max(0, cache_mib)) << 20), resume_(resume),
        constraints_(std::move(constraints)), start_time_(Clock::now()),
        reserve_bytes_(paged_opts.reserve_bytes),
        idle_shrink_seconds_(paged_opts.idle_shrink_seconds >= 0.0 ? paged_opts.idle_shrink_seconds : 45.0),
        prefill_checkpoint_interval_(paged_opts.prefill_checkpoint_interval) {
    Check(slots>=1 && slots<=kMaxSlots, "invalid slot count");
    try {
      CheckPrefillCheckpointInterval(prefill_checkpoint_interval_, NumericsExact());
    } catch (const std::invalid_argument& e) {
      throw ffi::Failure(CRUCIBLE_E_REFUSED, e.what());
    }
    slots_.resize(slots);
    for (int i=0;i<slots;++i) slots_[i].index = i;
    if (model_.SupportsPagedKv()) {
      KvPagePoolConfig pcfg;
      pcfg.cold_max_idle_seconds = paged_opts.cold_max_idle_seconds;
      if (paged_opts.kv_pages_per_segment > 0) {
        const uint32_t pps = std::min<uint32_t>(paged_opts.kv_pages_per_segment, kKvDefaultPagesPerSegment);
        const uint32_t max_s = std::clamp<uint32_t>(
            paged_opts.kv_max_segments > 0 ? paged_opts.kv_max_segments : 1u, 1u, kKvMaxSegments);
        const uint32_t min_s = std::clamp<uint32_t>(
            paged_opts.kv_min_segments > 0 ? paged_opts.kv_min_segments : std::min<uint32_t>(2u, max_s), 1u, max_s);
        const uint32_t actual_pages = model_.ConfigureDynamicKvPool(pps, min_s, max_s, slots, resume);
        pcfg.pages_per_segment = pps;
        pcfg.min_segments = min_s;
        pcfg.initial_segments = std::max<uint32_t>(min_s, actual_pages / pps);
        pcfg.max_segments = max_s;
        pcfg.total_pages = pcfg.initial_segments * pps;
      } else {
        const uint32_t req_pages = paged_opts.kv_pool_pages
            ? paged_opts.kv_pool_pages
            : std::max<uint32_t>(1, uint32_t(KvPagePool::PagesForTokens(size_t(capacity))) * uint32_t(slots));
        const uint32_t actual_pages = model_.ConfigureKvPool(req_pages, slots, resume);
        pcfg.total_pages = actual_pages;
      }
      pcfg.page_bytes = kNemoPagePayloadBytes;
      pcfg.max_active_sequences = uint32_t(slots);
      pcfg.spill.daily_write_cap_bytes = DailyWriteBytes(paged_opts.state_disk_write_gib_per_day);
      pcfg.spill.max_rate_bytes_per_sec = uint64_t(256) << 20;
      pcfg.spill.burst_bytes = uint64_t(512) << 20;
      pcfg.spill.max_pending_pages = 256;
      pcfg.spill.max_pending_bytes = uint64_t(128) << 20;
      pcfg.spill.thermal_gate_enabled = paged_opts.state_disk_max_temp_c > 0;
      pcfg.spill.max_nvme_temp_c = paged_opts.state_disk_max_temp_c;
      kv_pool_ = std::make_unique<KvPagePool>(pcfg);
      admission_ = std::make_unique<NemoPromptFifo>(*kv_pool_);
      NotePoolBytes();
      // GPU counters refresh on a background thread, never on the decode thread.
      pressure_.StartGpuSampler();
      if (!paged_opts.state_dir.empty()) {
        SpillStoreConfig scfg;
        scfg.state_dir = paged_opts.state_dir;
        scfg.max_disk_bytes = uint64_t(std::max(1, paged_opts.state_disk_gib)) << 30;
        scfg.write_delay_ms = uint32_t(std::max(0, paged_opts.state_disk_write_delay_ms));
        scfg.page_payload_bytes = kNemoPagePayloadBytes;
        scfg.runtime_identity = KvPageSpillStore::ComputeRuntimeIdentity(model_.SpillIdentityKey(draft_));
        spill_store_ = KvPageSpillStore::Open(std::move(scfg));
        if (spill_store_ && pcfg.spill.thermal_gate_enabled) {
          thermal_.Configure(spill_store_->PageDirectory());
          thermal_.StartSampler();
        }
        if (spill_store_) {
          const PoolClock init_clk = NowClock();
          kv_pool_->RestoreDailyWrittenBytes(init_clk.day_id, spill_store_->ReadDailyLedger(init_clk.day_id));
        }
      }
      paged_ = true;
      if (prefill_checkpoint_interval_ > 0) {
        const size_t eff_budget = std::max<size_t>(cache_budget_bytes_, 4 * size_t(kNemoGdpCheckpointBytes));
        const std::string budget_warn = FormatPrefillCheckpointBudgetWarning(
            "nemochonk", capacity_, prefill_checkpoint_interval_, kNemoGdpCheckpointBytes, eff_budget);
        if (!budget_warn.empty()) std::fprintf(stderr, "%s\n", budget_warn.c_str());
      }
    } else {
      if (prefill_checkpoint_interval_ > 0)
        throw ffi::Failure(CRUCIBLE_E_REFUSED, "--prefill-checkpoint-interval requires unified paged KV");
      model_.Configure(slots,resume);
    }
  }
  ~NemoSession() override { FlushSpillsOnClose(*this); }
  const KvPagePool* PagePool() const noexcept { return kv_pool_.get(); }
  const NemoPromptFifo* AdmissionController() const noexcept { return admission_.get(); }
  NemoPromptFifo* AdmissionController() noexcept { return admission_.get(); }
  KvPageSpillStore* SpillStore() noexcept { return spill_store_.get(); }
  void SetNvmeTempOverrideForTest(std::optional<double> temp_c) { thermal_.SetOverride(temp_c); }
  NvmeThermalReader& ThermalReaderForTest() noexcept { return thermal_; }
  size_t OffGridCheckpointCountForTest() const noexcept { return off_grid_ckpts_.size(); }
  size_t OffGridCheckpointBytesForTest() const noexcept { return off_grid_used_bytes_; }
  size_t GdpCheckpointCountForTest() const noexcept { return gdp_store_.size(); }
  size_t GdpLruSizeForTest() const noexcept { return gdp_lru_.size(); }
  size_t HostCheckpointBytesForTest() const noexcept {
    return gdp_store_.size() * size_t(kNemoGdpCheckpointBytes) + off_grid_used_bytes_;
  }
  void SetHostPressureOverrideForTest(std::optional<HostPressureSample> sample) { pressure_.SetOverrideForTest(sample); }
  void SetHostPressureProbeForTest(std::function<HostPressureSample()> hook) {
    pressure_.SetProbeHookForTest(std::move(hook));
  }
  void SetIdleShrinkSecondsForTest(double seconds) { idle_shrink_seconds_ = seconds; }
  void AdvanceTimeForTest(std::chrono::seconds delta) { start_time_ -= delta; }
  bool ShrinkTailSegmentNow(bool allow_spill_cold) {
    if (!paged_ || !kv_pool_) return false;
    return ExecuteShrinkTailSegment(allow_spill_cold);
  }
  void TickMaintenance() override {
    if (!paged_ || !kv_pool_ || poisoned_) return;
    try {
      NotePoolBytes();
      DrainSpillCompletions();
      EnqueueProvenWriteThroughs();
      MaybeContractSegments();
      PruneOrphanedOffGridCheckpoints();
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }
  std::string KvPoolReleaseJson(uint32_t target_segments) override {
    if (!paged_ || !kv_pool_ || poisoned_) return {};
    try {
      auto json = ReleaseKvSegments(*kv_pool_, target_segments,
                                    uint64_t(kv_pool_->PagesPerSegment()) * kNemoPagePayloadBytes,
                                    [this] { return ExecuteShrinkTailSegment(/*allow_spill_cold=*/false); });
      PruneOrphanedOffGridCheckpoints();
      return json;
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }
  std::string KvPoolStatusJson() override {
    if (!paged_ || !kv_pool_ || poisoned_) return {};
    DrainSpillCompletions();
    const auto counts = kv_pool_->Counts();
    const auto& stats = kv_pool_->Stats();
    const auto segs = kv_pool_->SegmentSnapshots();
    const auto [probation_pages, protected_pages] = kv_pool_->ColdTierPageCounts();
    const uint32_t active_shared = kv_pool_->ActiveSharedPageCount();
    const uint64_t dedup_saved = kv_pool_->DedupSavedTokens();
    const HostPressureSample ps = pressure_.Read();
    const double now_mono = ElapsedSeconds();
    const double epoch_s = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    const uint32_t pps = kv_pool_->PagesPerSegment();
    const uint64_t seg_bytes = uint64_t(pps) * kNemoPagePayloadBytes;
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
      } else if (sb.Config().max_rate_bytes_per_sec == 0 || sb.AvailableTokens() < double(kNemoPagePayloadBytes)) {
        spill_state = "throttled_rate";
      } else {
        spill_state = "idle";
      }
    }

    size_t active_streams = 0;
    for (const auto& s : slots_) if (s.id) ++active_streams;

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(4) << std::boolalpha;
    out << R"({"object":"crucible.kv_pool","schema_version":1,"supported":true,"timestamp_s":)"
        << std::setprecision(3) << epoch_s
        << R"(,"pages":{"page_tokens":)" << kKvPageTokens
        << R"(,"page_bytes":)" << kNemoPageBudgetBytes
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
        << R"(,"psi_some_avg10":)" << std::setprecision(2) << ps.psi_some_avg10.value_or(0.0)
        << R"(,"items":[)";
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
        << R"(,"max_streams":)" << slots_.size()
        << R"(,"paused_count":0,"fifo_queue_depth":)" << (admission_ ? admission_->QueueSize() : 0)
        << R"(,"items":[)";
    bool first_sess = true;
    for (const auto& s : slots_) {
      if (!s.id) continue;
      if (!first_sess) out << ',';
      first_sess = false;
      const auto br = s.pool_seq_opened ? kv_pool_->GetSequencePageBreakdown(s.pool_seq_id) : SequencePageBreakdown{};
      const char* sstate = s.progress.completion_tokens > 0 ? "decode" : "prefill";
      const double age_s = std::max(0.0, Seconds(s.opened_at));
      out << R"({"id":"req-)" << s.id << R"(","state":")" << sstate << R"(")"
          << R"(,"prompt_tokens":)" << s.progress.prompt_tokens
          << R"(,"generated_tokens":)" << s.progress.completion_tokens
          << R"(,"private_pages":)" << br.private_pages
          << R"(,"shared_prefix_pages":)" << br.shared_prefix_pages
          << R"(,"spilled_pages":)" << s.spilled_pages
          << R"(,"age_s":)" << std::setprecision(2) << age_s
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
    return std::move(out).str();
  }
  size_t EnqueueProvenWriteThroughs(size_t max_pages = 64) {
    if (!paged_ || !kv_pool_ || !spill_store_) return 0;
    DrainSpillCompletions();
    const PoolClock clk = NowClock();
    return KvSpillWriter{*kv_pool_, *spill_store_, clk, model_, gdp_store_}.Proven(max_pages);
  }
  size_t SpillColdPages(size_t max_pages) {
    if (!paged_ || !kv_pool_) return 0;
    DrainSpillCompletions();
    size_t processed = 0;
    const bool allow_spill = (spill_store_ != nullptr);
    while (processed < max_pages && kv_pool_->ColdLeafCount() > 0) {
      const PoolClock clk = NowClock();
      const auto ev = kv_pool_->EvictOneColdLeaf(clk, allow_spill);
      if (!ev.evicted) break;
      ++processed;
      auto enqueued = kv_pool_->DrainEnqueuedSpills();
      if (spill_store_) {
        for (const auto& item : enqueued) {
          KvSpillWriter{*kv_pool_, *spill_store_, clk, model_, gdp_store_}.Evicted(item);
        }
      }
      ReclaimEvictedGdpCheckpoints();
    }
    return processed;
  }
  void FlushSpills() {
    if (!spill_store_) return;
    if (poisoned_ || !kv_pool_) {
      spill_store_->Flush();
      DrainSpillCompletions();
      return;
    }
    FlushColdSpills(*kv_pool_, *spill_store_, /*include_probation=*/false,
                    [this](size_t n) { return EnqueueProvenWriteThroughs(n); },
                    [this] { DrainSpillCompletions(); });
  }
  AdmitResult SubmitFifo(uint64_t id, const ffi::OpenRequest& r) {
    Check(paged_ && kv_pool_ && admission_, "SubmitFifo requires paged KV pool");
    const auto route = PromptRouteFor(r);
    DrainSpillCompletions();
    SequenceRequest sr;
    sr.request_id = id;
    sr.tenant = CacheTenant(r);
    sr.prompt_tokens = r.ids;
    sr.images = ToImageSpanDescs(ToImageInputs(r.images));
    const size_t match_limit = r.cache_control == "auto" ? route.safe_prompt_tokens : 0;
    return admission_->Submit(std::move(sr), match_limit, NowClock());
  }
  std::vector<uint64_t> DrainFifoQueue() {
    if (!paged_ || !admission_) return {};
    DrainSpillCompletions();
    return admission_->TryAdmitFront(NowClock());
  }
  ffi::SessionInfo Info() const override {
    const int rows = model_.PassRows();
    const int contended_cap = model_.SupportsLayerInterleave() ? 2048 : 512;
    return {int(slots_.size()),capacity_,slots_.size()==1 ? rows : std::min(rows,contended_cap),rows};
  }
  bool Poisoned() const override { return poisoned_; }
  void Settle() override {
    Guard([&] { model_.Synchronize(); return Events{}; });
  }
  void Close(uint64_t id) override {
    auto& s = Find(id);
    Guard([&] { Release(s); return Events{}; });
  }
  // Fast decode with the prompt-order rebase cannot publish an appended tail, so that mode keeps the replay path.
  bool SupportsAppend() const override { return !model_.NeedsRebase(); }
  void ReleaseHold(uint64_t id) override {
    auto& s = Find(id);
    Check(s.held, "append needs a held request");
    s.held = false;
    s.request.pause_at = 0;
  }
  // The slot keeps its pages and its recurrent state. Only the last output token and the new IDs run, as a prefill.
  // Everything that Open derives from a request (phases, penalties, grammar, lookup index) is built again from the
  // full token list, so the answer phase starts as it does after a cold prefill of the same IDs.
  Events AppendTokens(uint64_t id, const ffi::OpenRequest& r) override {
    auto& s = Find(id);
    Check(SupportsAppend() && s.held, "append needs a held request");
    Admitted in = Admit(r);
    const int room = int(s.progress.slot_context) - int(r.ids.size()) + 1;
    Check(room > 0 && r.max_tokens <= room, "append exceeds the context of the held slot");
    const auto& old = s.request;
    const size_t live = size_t(s.cursor);
    const size_t written = old.ids.size() + size_t(s.progress.completion_tokens);
    Check(live + 1 == written && s.output.size() == size_t(s.progress.completion_tokens), "append found an open decode pass");
    Check(r.ids.size() > written && std::equal(old.ids.begin(), old.ids.end(), r.ids.begin()) &&
          std::equal(s.output.begin(), s.output.end(), r.ids.begin() + std::ptrdiff_t(old.ids.size())),
          "append must extend the tokens of the held request");
    Check(CacheTenant(r) == old.tenant && r.ablate == old.ablate && r.cache_control == old.cache_control &&
          bool(r.spec) == bool(old.spec), "append cannot change the tenant, cache, ablation or draft mode");
    // Every live output row ran under the old phase. The new history must give each of them the same experts.
    const bool routed = s.route.Routed();
    Check(in.route.Routed() == routed && (!routed || (in.route.thinking == s.route.thinking &&
          in.route.safe_prompt_tokens == s.route.safe_prompt_tokens && in.route.routed_end >= live &&
          s.phase.phase == sampling::Phase::Thinking)), "append cannot change the experts of committed rows");
    Check(SameImages(in.images, s.images), "append cannot change the images");
    for (const auto& image : in.images) Check(size_t(image.End()) <= live, "append cannot change the images");
    // Reserve the pages outside Guard: a full pool refuses the append and the request stays held.
    if (paged_) GrowForAppend(s, std::span<const int>(r.ids).subspan(live));
    const auto tenant = old.tenant;
    BindRequest(s, r, std::move(in));
    s.request.tenant = tenant;
    // The release of a live slot captures the end of the whole reply. Without live reuse, the prefill can capture its
    // end only when decode wrote the draft rows too: want_mtp and the page publication follow this flag.
    s.cache.host = s.cache.host && !s.cache.live && (r.spec || !draft_);
    s.appended = true;
    const Event before = s.progress;
    s.progress = {};
    s.progress.request_id = id;
    s.progress.slot_generation = before.slot_generation;
    s.progress.slot_context = before.slot_context;
    s.progress.prompt_tokens = r.ids.size();
    s.progress.cached_tokens = live;
    s.progress.has_draft = r.spec > 0 || r.lookup > 0;
    s.progress.kind = CRUCIBLE_EVENT_OPENED;
    return Guard([&]() -> Events {
      model_.Select(s.index);
      model_.SetAblate(s.request.ablate);
      model_.SetRace(RaceFor(s));
      return {s.progress};
    });
  }
  Events Open(uint64_t id, const ffi::OpenRequest& r) override {
    CheckHealthy();
    Admitted in = Admit(r);
    const auto& route = in.route;
    const auto& imgs = in.images;
    // Bound every lookup, including legacy live slots and off-grid GDP. Admission
    // still reserves private space for the entire prompt, including native rows.
    ffi::OpenRequest eff = r;
    eff.tenant = CacheTenant(r);
    eff.ids.resize(route.safe_prompt_tokens);
    std::vector<ImageSpanDesc> img_spans = ToImageSpanDescs(imgs);
    StateTenant pool_tenant = eff.tenant;
    PagedMatch match{.off_grid = off_grid_ckpts_.end()};
    const auto reply_tenant = ReplyTenant(eff, route);
    const auto paused = reply_tenant ? FindPausedRoutes(r, *reply_tenant, route) : paused_routes_.end();
    const RouteHistory* const replay = paused == paused_routes_.end() ? nullptr : &paused->routes;
    if (paged_) {
      DrainSpillCompletions();
      if (eff.cache_control == "bypass") pool_tenant = EphemeralBypassTenant(generation_ + 1);
      PromoteBranchPoints(pool_tenant, reply_tenant, eff, imgs);
      // M3: check hard capacity and FIFO queue gate BEFORE touching SSD spill tier.
      if (KvPagePool::PagesForTokens(r.ids.size()) > kv_pool_->MaxTotalPages()) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, "request exceeds unified KV pool capacity");
      }
      if (admission_->QueueSize() > 0 || kv_pool_->ActiveSequenceCount() >= kv_pool_->MaxActiveSequences()) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, "kv_pool_busy: unified KV pool active pages full");
      }
      const auto plan_pages = [&] {
        return kv_pool_->PlanPrefix(pool_tenant, r.ids, img_spans, match.tokens, match.routes.Chain());
      };
      const auto plan_open = [&] {
        if (eff.cache_control == "auto")
          match = LongestPagedMatch(pool_tenant, reply_tenant, replay, eff, imgs, img_spans);
        return plan_pages();
      };
      PrefixPlan plan = plan_open();
      NotePoolBytes();
      if (!kv_pool_->CanAdmitPlan(plan) || NeedsLowWaterExpand(plan.new_pages_needed, plan.cold_matched_pages)) {
        EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
        plan = plan_pages();
      }
      if (spill_store_ && WaitForAdmissionSpills(*kv_pool_, *spill_store_, plan, [this] { DrainSpillCompletions(); })) {
        plan = plan_open();
        if (!kv_pool_->CanAdmitPlan(plan) || NeedsLowWaterExpand(plan.new_pages_needed, plan.cold_matched_pages)) {
          EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
          plan = plan_open();
        }
      }
      if (!kv_pool_->CanAdmitPlan(plan)) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, "kv_pool_busy: unified KV pool active pages full");
      }
    }
    auto& s = Choose(id,eff,imgs);
    std::vector<StagedImage> staged(imgs.size());
    if (!imgs.empty()) {
      const size_t planned = paged_ ? match.tokens : cache_.PlannedMatch(s.cache, eff, imgs);
      const auto need = ImagesToEncode(imgs, planned);
      size_t kept_bytes = 0;
      try {
        for (size_t idx : need) {
          const size_t bytes = imgs[idx].Bytes();
          const bool keep = kept_bytes + bytes <= kVisionStagedRgbBudget;
          staged[idx] = VerifyAndStageImage(imgs[idx], keep);
          if (keep) kept_bytes += bytes;
        }
      } catch (const std::runtime_error& e) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, e.what());
      }
    }
    const uint64_t next_gen = generation_ + 1;
    const uint64_t next_admit_order = admit_seq_ + 1;
    // C2 + C3: Reserve and allocate all prompt pages up front OUTSIDE Guard(...) so kv_pool_busy
    // never poisons the session, and keep unmatched prefill blocks strictly private until after
    // model_.Prefill finishes writing them.
    if (paged_) {
      const bool ok = kv_pool_->OpenSequence(
          next_gen, pool_tenant, r.ids, img_spans, NowClock(), next_admit_order, nullptr,
          match.tokens, /*canonicalize_unmatched=*/false, match.routes.Chain());
      ReclaimEvictedGdpCheckpoints();
      if (!ok) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, "kv_pool_busy: unified KV pool active pages full");
      }
      admit_seq_ = next_admit_order;
      TouchHighUsageIfNeeded();
    }
    BindRequest(s, r, std::move(in));
    s.request.tenant = eff.tenant;
    s.staged_images = std::move(staged);
    s.pool_tenant = pool_tenant;
    s.reply_tenant = reply_tenant;
    s.routes = std::move(match.routes);
    if (reply_tenant) s.routes.route = *reply_tenant;
    s.replay.reset();
    if (replay) {
      s.replay = std::move(paused->routes);
      paused_routes_.erase(paused);
    }
    s.pool_images = std::move(img_spans);
    StartLease(s, id, r, next_gen, next_admit_order);
    return Guard([&]() -> Events {
      auto start = Clock::now();
      model_.Select(s.index);
      model_.SetAblate(s.request.ablate);
      model_.SetRace(RaceFor(s));
      s.cursor = paged_ ? RestoreOpenedPagedSequence(s, match)
                        : cache_.Open(s.cache,eff,s.images);
      if (model_.HasDFlash()) {
        auto& lin = s.dflash_lineage;
        const auto req_imgs = PrefixImages(s.pool_images, size_t(s.cursor));
        const bool req_cacheable =
            (s.request.cache_control != "bypass") && (!s.route.Routed() || s.reply_tenant.has_value());
        bool restored = false;
        bool saved_old = false;
        // 1. Zero-copy in-place ring rewind when the slot already holds a superset of the cached prefix.
        if (s.cursor > 0 && lin.valid && lin.cacheable && lin.ablate == s.request.ablate &&
            lin.tenant == s.pool_tenant && lin.ids.size() >= size_t(s.cursor) &&
            lin.routes.Prefix(size_t(s.cursor)) == s.routes &&
            PrefixImages(lin.images, size_t(s.cursor)) == req_imgs &&
            std::equal(s.request.ids.begin(), s.request.ids.begin() + s.cursor, lin.ids.begin())) {
          if (model_.RewindDFlash(s.index, s.cursor)) {
            lin.ids.resize(size_t(s.cursor));
            lin.routes = s.routes;
            lin.images = req_imgs;
            lin.cacheable = req_cacheable;
            restored = true;
          }
        }
        // 2. Host populated-row snapshot restore for cross-prompt / multi-slot conversation cache hits.
        if (!restored && s.cursor > 0) {
          RememberDFlashSnap(s);
          saved_old = true;
          for (auto it = dflash_snaps_.rbegin(); it != dflash_snaps_.rend(); ++it) {
            const auto& cand = it->lineage;
            if (!cand.valid || !cand.cacheable || cand.ablate != s.request.ablate || cand.tenant != s.pool_tenant)
              continue;
            if (cand.ids.size() < size_t(s.cursor)) continue;
            if (!(cand.routes.Prefix(size_t(s.cursor)) == s.routes)) continue;
            if (PrefixImages(cand.images, size_t(s.cursor)) != req_imgs) continue;
            if (!std::equal(s.request.ids.begin(), s.request.ids.begin() + s.cursor, cand.ids.begin())) continue;
            if (model_.RestoreDFlash(s.index, it->snap, s.cursor)) {
              lin = cand;
              lin.ids.resize(size_t(s.cursor));
              lin.routes = s.routes;
              lin.images = req_imgs;
              lin.cacheable = req_cacheable;
              restored = true;
              break;
            }
          }
        }
        if (!restored) {
          if (!saved_old) RememberDFlashSnap(s);
          model_.ResetDFlash(s.index);
          s.dflash_lineage = {};
        }
      }
      s.progress.cached_tokens = s.cursor;
      if (s.cursor) s.progress.restore_seconds = Seconds(start);
      s.id = id;
      return {s.progress};
    });
  }
  bool SupportsFork() const override { return paged_; }
  // The child shares the prompt pages of the donor and copies its recurrent state. The end-of-prompt hidden row is
  // part of that state, so the prefill of the child runs no row and only reads its first token out. The child keeps
  // its own sampler, grammar and limits. Each doubt about the state of the donor runs the ordinary open.
  Events OpenFork(uint64_t id, const ffi::OpenRequest& r, uint64_t donor_id) override {
    CheckHealthy();
    const Slot* const donor = FindForkDonor(r, donor_id);
    if (!donor) return Open(id, r);
    Admitted in = Admit(r);
    if (!SameForkRows(*donor, r, in)) return Open(id, r);
    auto& s = Choose(id, r, in.images);
    ForkedSequence child{*kv_pool_, generation_ + 1};
    std::optional<CowCopyDesc> tail;
    if (!ForkPages(*donor, child.seq, tail)) {
      child.Release();
      return Open(id, r);
    }
    BindRequest(s, r, std::move(in));
    s.request.tenant = donor->request.tenant;
    s.pool_tenant = donor->pool_tenant;
    s.reply_tenant = donor->reply_tenant;
    s.routes = donor->routes;
    s.replay.reset();
    s.pool_images = donor->pool_images;
    s.cache = donor->cache;
    admit_seq_ += 1;
    StartLease(s, id, r, child.seq, admit_seq_);
    return Guard([&]() -> Events {
      const auto start = Clock::now();
      model_.Select(s.index);
      model_.SetAblate(s.request.ablate);
      model_.SetRace(RaceFor(s));
      if (tail) model_.CopyPageRows(tail->dst_page_id, 0, tail->src_page_id, 0, int(tail->partial_len), draft_);
      model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
      CopyRecurrentState(s.index, donor->index);
      if (model_.HasDFlash()) {
        if (s.index != donor->index) RememberDFlashSnap(s);
        if (donor->dflash_lineage.valid && donor->dflash_lineage.ids.size() == r.ids.size() &&
            model_.CopyDFlash(s.index, donor->index)) {
          s.dflash_lineage = donor->dflash_lineage;
          s.dflash_lineage.cacheable =
              (s.request.cache_control != "bypass") && (!s.route.Routed() || s.reply_tenant.has_value());
        } else {
          model_.ResetDFlash(s.index);
          s.dflash_lineage = {};
        }
      }
      s.cursor = int(r.ids.size());
      s.progress.cached_tokens = s.cursor;
      s.progress.restore_seconds = Seconds(start);
      s.id = id;
      child.armed = false;
      return {s.progress};
    });
  }
  Events PrefillBatch(const std::vector<uint64_t>& ids) override {
    auto batch = Resolve(ids,false);
    return Guard([&] {
      Events out;
      const int chunk_rows = Info().pass_rows;
      for (size_t i=0;i<ids.size();++i) PrefillOne(*batch[i],out,chunk_rows);
      return out;
    });
  }
  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int every,
                 const ffi::PartCallback& part) override {
    auto& s = Find(id);
    Check(!s.progress.completion_tokens, "invalid prefill");
    // Choose chunk size before part() so a decoder finishing inside VerifyStep
    // cannot desynchronize NemoSession and NemoServe on this chunk.
    const bool contended = !decoders.empty() || HasActiveDecoder(id);
    const int chunk_rows = Info().PrefillChunkRows(contended, !decoders.empty());
    if (!decoders.empty()) {
      Check(every>0 && part, "interleaved prefill needs a callback and interval");
      const int end = std::min(s.cursor + chunk_rows, int(s.request.ids.size()));
      const int span_rows = end - s.cursor;
      // Worst-case single VerifyStep needs up to 2 pages per decoder (shared tail CoW + boundary cross).
      const uint64_t min_pages = uint64_t(decoders.size()) * 2 + 2;
      const bool pool_room = !paged_ ||
          uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(kv_pool_->Counts().cold_cached_pages) >= min_pages;
      if (model_.SupportsLayerInterleave() && span_rows >= 256 && pool_room) {
        // Validate decoder IDs up front before modifying prefill state.
        (void)Resolve(decoders, true);
        const int passes = NemoInterleavePasses(every);
        LayerPauseState state{decoders, every, chunk_rows, passes, passes, part, s.index, 0.0};
        struct ClearPauseState {
          LayerPauseState*& active;
          uint64_t& pinned;
          uint64_t& pinned_seq;
          ~ClearPauseState() { active = nullptr; pinned = 0; pinned_seq = 0; }
        } clear{layer_pause_, pinned_prefill_id_, pinned_prefill_pool_seq_id_};
        layer_pause_ = &state;
        pinned_prefill_id_ = id;
        pinned_prefill_pool_seq_id_ = s.pool_seq_opened ? s.pool_seq_id : 0;
        return Guard([&] {
          Events out;
          PrefillOne(s, out, chunk_rows);
          return out;
        });
      }
      // Fallback for exact/CPU models, short tails (<256 rows), full cache hits, or near-full KV pool.
      part(VerifyStep(decoders));
      // Interleaved decode may have LIFO-paused this prefilling slot (newest sequence) during VerifyStep (C1).
      if (s.id != id) return {};
    }
    return Guard([&] {
      Events out;
      PrefillOne(s,out,chunk_rows);
      return out;
    });
  }
  Events Step(const std::vector<uint64_t>& ids) override { return Decode(ids,false); }
  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Decode(ids,true); }
  Events SpecStep(uint64_t id) override { return VerifyStep({id}); }

 private:
  static bool Valid(int token) { return token >= 0 && token < kVocab; }
  static void Check(bool ok, const char* reason) {
    if (!ok) throw ffi::Failure(CRUCIBLE_E_REFUSED, reason);
  }
  static double Seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
  }
  void CheckHealthy() const {
    if (poisoned_) throw ffi::Failure(CRUCIBLE_E_POISONED,"session state is uncertain");
  }
  template<class F> Events Guard(F run) {
    CheckHealthy();
    try { return run(); } catch (...) { poisoned_ = true; throw; }
  }
  Slot& Choose(uint64_t id, const ffi::OpenRequest& r, const std::vector<ImageInput>& imgs) {
    Slot* best = nullptr;
    size_t longest = 0;
    // Prefer the longest matching live continuation. Break ties by using
    // an empty slot first, then the oldest idle slot.
    auto age = [](const Slot& s) { return s.cache.ids.empty() ? 0 : s.progress.slot_generation; };
    for (auto& s : slots_) {
      Check(id && s.id!=id,"invalid or duplicate request ID");
      if (s.id) continue;
      const size_t match = s.cache.Match(r,imgs);
      if (!best || match>longest || (match==longest && age(s)<age(*best))) {
        best = &s;
        longest = match;
      }
    }
    Check(best,"no free slot");
    return *best;
  }
  Slot& Find(uint64_t id) {
    CheckHealthy();
    for (auto& s : slots_) if (id && s.id==id) return s;
    throw ffi::Failure(CRUCIBLE_E_REFUSED,"unknown request");
  }
  // Validate every request before changing state or producing a completion.
  std::array<Slot*,kMaxSlots> Resolve(const std::vector<uint64_t>& ids, bool decoding) {
    CheckHealthy();
    Check(!ids.empty() && ids.size()<=slots_.size(),"invalid batch size");
    std::array<Slot*,kMaxSlots> batch{};
    std::array<bool,kMaxSlots> seen{};
    for (size_t i=0;i<ids.size();++i) {
      auto& s = Find(ids[i]);
      Check(!seen[s.index] && bool(s.progress.completion_tokens)==decoding && !s.held,"duplicate or unready request");
      seen[s.index] = true;
      batch[i] = &s;
    }
    return batch;
  }
  // The request checks that Open and AppendTokens share. They change no slot.
  struct Admitted {
    PromptRoute route;
    sampling::Options options{};
    std::shared_ptr<Constraint> grammar{};
    std::vector<ImageInput> images{};
  };
  Admitted Admit(const ffi::OpenRequest& r) {
    Check(r.slot_context >= 0 && r.slot_context <= capacity_, "invalid slot context");
    const int cap = r.slot_context ? r.slot_context : capacity_;
    Check(!r.ids.empty() && r.ids.size() <= size_t(cap) && r.max_tokens >= 0 &&
          r.max_tokens <= cap - int(r.ids.size()) + 1, "request exceeds context");
    Check(r.pause_at == 0 || (r.pause_at > 0 && r.pause_at < r.max_tokens && SupportsAppend()), "invalid pause_at");
    Check(std::all_of(r.ids.begin(), r.ids.end(), Valid) &&
          std::all_of(r.stop_ids.begin(), r.stop_ids.end(), Valid), "invalid token ID");
    const int max_spec = model_.HasDFlash() ? model_.DFlashMaxSpec() : kTreeDepth;
    Check(r.spec >= 0 && r.spec <= max_spec && (!r.spec || draft_ || model_.HasDFlash()),
          model_.HasDFlash() ? "DFlash2 spec depth must be in [0,15]" : "MTP depth must be enabled and at most five");
    Admitted in{.route = PromptRouteFor(r)};
    Check(r.cache_prefix_tokens >= 0 && size_t(r.cache_prefix_tokens) <= r.ids.size() &&
          r.shared_prefix_tokens >= 0 && size_t(r.shared_prefix_tokens) <= r.ids.size(), "invalid cache prefix");
    try {
      ValidateCacheBreakpoints(r.cache_breakpoints, r.ids.size());
    } catch (const std::exception& e) {
      throw ffi::Failure(CRUCIBLE_E_REFUSED, e.what());
    }
    Check(r.lookup>=0 && r.lookup<kLookupRows && r.lookup_min>=1 && r.lookup_min<=32,
          "lookup must be in [0,7] and lookup_min in [1,32]");
    Check(r.top_logprobs >= 0 && r.top_logprobs <= kMaxTopLogprobs, "invalid logprob count");
    if (r.top_logprobs > 0) {
      Check(!r.constraint, "constraint_scoring: a constrained request has no top_logprobs");
    }
    Check(r.constraint_from >= -1 &&
          (r.constraint_from < 0 || (r.constraint && size_t(r.constraint_from) <= r.ids.size())),
          "constraint_from: the output start is past the prompt");
    in.options = {r.temperature,r.top_k,r.top_p,r.min_p,r.seed,r.presence_penalty,
                        r.frequency_penalty,r.repetition_penalty,r.penalty_prompt};
    const auto& o = in.options;
    Check(o.Error(kVocab).empty() && o.penalty_prompt <= int(r.ids.size()), "invalid sampling parameters");
    auto& grammar = in.grammar;
    if (r.constraint) {
      if (!constraints_)
        throw ffi::Failure(CRUCIBLE_E_REFUSED, "constraint_unsupported: this engine has no structured output");
      try {
        grammar = constraints_(*r.constraint);
      } catch (const ConstraintError& e) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, e.what());
      }
      const int stop_tok = grammar->StopToken();
      const bool has_stop = (r.default_stop && stop_tok == kEos) ||
                            std::find(r.stop_ids.begin(), r.stop_ids.end(), stop_tok) != r.stop_ids.end();
      Check(has_stop && grammar->ExcludeOtherStops(r.stop_ids),
            "constraint_stop: a constrained request must stop on the grammar's stop token");
      const size_t from = r.constraint_from < 0 ? r.ids.size() : size_t(r.constraint_from);
      for (size_t i = from; i < r.ids.size(); ++i) {
        Check(grammar->Accept(r.ids[i]), "constraint_replay: the output so far breaks the constraint");
      }
      Check(!grammar->Terminated(), "constraint_replay: the output so far is complete");
    }
    in.images = ToImageInputs(r.images);
    const auto& imgs = in.images;
    if (!imgs.empty()) {
      Check(model_.HasVision(), "this engine runs without the vision tower; start serve with --vision 1");
      try {
        ValidateImages(imgs, r.ids);
      } catch (const std::runtime_error& e) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED, e.what());
      }
    }
    return in;
  }
  static bool SameImages(const std::vector<ImageInput>& a, const std::vector<ImageInput>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const ImageInput& x, const ImageInput& y) {
      return x.offset == y.offset && x.height == y.height && x.width == y.width && x.digest == y.digest;
    });
  }
  // The request fields of a slot, apart from its cache, pages and progress.
  void BindRequest(Slot& s, const ffi::OpenRequest& r, Admitted in) {
    s.history = sampling::RequestPenalties(r.ids,in.options,r.phases,kVocab);
    s.route = in.route;
    s.request = r;
    s.options = in.options;
    s.phase = r.phases.InitialState();
    s.grammar = std::move(in.grammar);
    s.dead_end = false;
    s.held = false;
    s.output.clear();
    s.images = std::move(in.images);
    s.staged_images.clear();
    s.staged_images.resize(s.images.size());
    s.encoded_images.assign(s.images.size(), {});
    s.stats = {};
    s.lookup.reset();
    // Prefill emits the first token. A copy needs room for a draft and a correction.
    if (r.lookup && r.max_tokens>=3 && r.ids.size()+size_t(r.max_tokens)>size_t(r.lookup_min)+2) {
      // A copied span may start anywhere in the prompt, even after a prefix hit.
      s.lookup.emplace(r.lookup_min,r.ids.size()+size_t(r.max_tokens),LookupIndex::Mode::PrimaryOnly);
      s.lookup->Append(r.ids);
    }
  }
  // The page sequence and the progress of a request that BindRequest put in the slot.
  void StartLease(Slot& s, uint64_t id, const ffi::OpenRequest& r, uint64_t generation, uint64_t admit_order) {
    s.appended = false;
    s.pool_seq_opened = paged_;
    s.admit_order = admit_order;
    s.opened_at = Clock::now();
    s.spilled_pages = 0;
    s.progress = {};
    s.progress.slot_context = r.slot_context ? r.slot_context : capacity_;
    s.progress.prompt_tokens = r.ids.size();
    s.progress.has_draft = r.spec > 0 || r.lookup > 0;
    generation_ = generation;
    s.progress.slot_generation = generation;
    s.pool_seq_id = generation;
    s.progress.request_id = id;
    s.progress.kind = CRUCIBLE_EVENT_OPENED;
  }
  // Releases the pages of a child that did not open.
  struct ForkedSequence {
    KvPagePool& pool;
    uint64_t seq;
    bool armed = true;
    // An ordinary open that follows uses the same sequence ID, so a second release would free its pages.
    void Release() {
      if (std::exchange(armed, false)) pool.ReleaseSequence(seq, /*keep_in_cache=*/true);
    }
    ~ForkedSequence() { Release(); }
  };
  // The donor must still be at the end of a prompt that ran as a prefill, with its first token out.
  const Slot* FindForkDonor(const ffi::OpenRequest& r, uint64_t donor_id) const {
    if (!paged_ || !donor_id || admission_->QueueSize() > 0) return nullptr;
    const auto it = std::find_if(slots_.begin(), slots_.end(), [&](const Slot& s) { return s.id == donor_id; });
    if (it == slots_.end()) return nullptr;
    const Slot& s = *it;
    const auto& o = s.request;
    const size_t prompt = o.ids.size();
    const bool at_end = s.progress.completion_tokens == 1 && !s.held && !s.appended && s.pool_seq_opened &&
                        size_t(s.cursor) == prompt &&
                        size_t(kv_pool_->GetPageTableView(s.pool_seq_id).token_count) == prompt;
    // The draft rows of the prompt exist only when the donor needed them. A bypass or a refresh runs its own prompt.
    const bool same = CacheTenant(r) == o.tenant && r.ablate == o.ablate && r.cache_control == "auto" &&
                      o.cache_control == "auto" && bool(r.spec) == bool(o.spec) && r.ids == o.ids;
    return at_end && same ? &s : nullptr;
  }
  // A resumed request must follow the experts of its own reply, so neither side may have a pause to replay.
  bool SameForkRows(const Slot& donor, const ffi::OpenRequest& r, const Admitted& in) {
    return in.route == donor.route && SameImages(in.images, donor.images) && !donor.replay &&
           (!donor.reply_tenant || FindPausedRoutes(r, *donor.reply_tenant, in.route) == paused_routes_.end());
  }
  bool ForkPages(const Slot& donor, uint64_t seq, std::optional<CowCopyDesc>& tail) {
    DrainSpillCompletions();
    const uint32_t need = donor.request.ids.size() % kKvPageTokens ? 1 : 0;
    if (need && NeedsLowWaterExpand(need, 0)) EnsurePagesOrExpand(need, 0);
    if (!kv_pool_->ForkSequence(donor.pool_seq_id, seq, admit_seq_ + 1)) return false;
    // Decode writes its rows before the pool commits them, so two slots must not hold one partial page.
    const auto own = kv_pool_->MakeTailPrivate(seq, NowClock());
    ReclaimEvictedGdpCheckpoints();
    TouchHighUsageIfNeeded();
    tail = own.cow_copy;
    return own.ok;
  }
  void CopyRecurrentState(int dst, int src) {
    if (model_.CopyGdpState(dst, src)) return;
    std::vector<uint8_t> state(kNemoGdpCheckpointBytes);
    model_.ExtractGdpCheckpoint(src, state.data());
    model_.RestoreGdpCheckpoint(dst, state.data());
  }
  // Extend the page sequence of a held slot. The new rows stay private until their prefill writes them.
  void GrowForAppend(Slot& s, std::span<const int> rows) {
    Check(s.pool_seq_opened && kv_pool_->GetPageTableView(s.pool_seq_id).token_count == s.cursor,
          "append found an open decode pass");
    const uint32_t need = kv_pool_->PagesNeededToAppend(s.pool_seq_id, rows.size()).value_or(0);
    if (need > 0 && NeedsLowWaterExpand(need, 0)) EnsurePagesOrExpand(need, 0);
    const auto append = [&] {
      auto result = kv_pool_->AppendTokens(s.pool_seq_id, rows, NowClock(), /*canonicalize_completed=*/false);
      ReclaimEvictedGdpCheckpoints();
      return result;
    };
    auto grown = append();
    // A page that still goes to disk is free after its write, as in Open and CommitPagedDecodeOutcome.
    if (grown.status != GrowStatus::Ok && spill_store_ && kv_pool_->Counts().spilling_pages > 0) {
      spill_store_->Flush();
      DrainSpillCompletions();
      if (need > 0) EnsurePagesOrExpand(need, 0);
      grown = append();
    }
    if (grown.status != GrowStatus::Ok)
      throw ffi::Failure(CRUCIBLE_E_REFUSED, "kv_pool_busy: unified KV pool active pages full");
    TouchHighUsageIfNeeded();
    // From here the pages and the slot must agree, so a failure ends the session.
    Guard([&] {
      model_.Select(s.index);
      if (grown.cow_copy.has_value()) {
        model_.CopyPageRows(grown.cow_copy->dst_page_id, 0, grown.cow_copy->src_page_id, 0,
                            int(grown.cow_copy->partial_len), draft_);
      }
      model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
      return Events{};
    });
  }
  // The output count that ends the current run of decode passes: the pause, or max_tokens.
  static int RunLimit(const Slot& s) { return s.request.pause_at ? s.request.pause_at : s.request.max_tokens; }
  bool HasActiveDecoder(uint64_t exclude_id) const {
    for (const auto& s : slots_) {
      if (s.id && s.id != exclude_id && s.progress.completion_tokens > 0) return true;
    }
    return false;
  }
  static Race RaceFor(const Slot& s) {
    const auto& o=s.request.phases.Active(s.options,s.phase.phase);
    Race race{};
    if (!s.grammar && o.temperature>0 && o.top_k==0 && o.top_p==1 && o.min_p>0 && !o.Penalized()) {
      // Round outward. The host repeats the exact min-p comparison.
      race={o.temperature,o.temperature*(std::log(o.min_p)-1e-6),o.seed};
    }
    // Greedy grammar rejection can still request a full projection from the saved hidden row.
    race.screen=!s.request.top_logprobs && (!o.HostDraw() || race.temperature>0);
    return race;
  }
  static MoeRoute RouteFor(const sampling::Phases& phases, sampling::Phase phase, bool router_bias_active = false) {
    const int k = phases.RouteK(phase, kTop, kTop);
    const bool bias = router_bias_active && phase == sampling::Phase::Thinking;
    return {k, k != kTop && phases.RouteAlpha(phase, false), bias};
  }
  PromptRoute PromptRouteFor(const ffi::OpenRequest& r) const {
    Check(r.cache_control == "auto" || r.cache_control == "refresh" || r.cache_control == "bypass", "invalid cache policy");
    if (const auto error = r.phases.Error(kVocab, kMaxRouteK, /*allow_multi_tool=*/true,
                                          /*router_bias=*/model_.HasRouterBias()); !error.empty())
      throw ffi::Failure(CRUCIBLE_E_REFUSED, error);
    Check(r.phases.think_moe_start <= int64_t(r.ids.size()), "think_moe_start exceeds prompt length");
    Check(r.phases.think_moe_end <= int64_t(r.ids.size()), "think_moe_end exceeds prompt length");
    Check(!r.ablate || model_.AblateRequestMode(), "ablate needs an engine started with CRUCIBLE_ABLATE_MODE=request");
    const bool think_reachable = r.phases.in_thinking || r.phases.think_moe_start >= 0 || r.phases.think_moe_end > 0;
    const auto thinking = RouteFor(r.phases, sampling::Phase::Thinking, model_.HasRouterBias() && think_reachable);
    const size_t n = r.ids.size();
    if (!thinking.NonNative()) return {thinking, n, n};
    const size_t end = size_t(std::max(0, r.phases.think_moe_end));
    if (r.phases.think_moe_start >= 0) {
      const size_t start = size_t(r.phases.think_moe_start);
      return {thinking, start, r.phases.Initial() == sampling::Phase::Thinking ? n : std::max(start, end)};
    }
    // Legacy callers supplied only the closing delimiter. Fresh prompts always use native experts.
    return end ? PromptRoute{thinking, 0, end} : PromptRoute{thinking, n, n};
  }
  static StateTenant CacheTenant(const ffi::OpenRequest& r) {
    return r.ablate ? crucible::AblatedTenant(r.tenant) : r.tenant;
  }
  // The tenant of every page and state that depends on a row of this route. It covers the ablation,
  // any active thinking router bias sidecar digest, and the owner of the request too, because it
  // derives from the native tenant.
  static StateTenant RoutedTenant(const StateTenant& tenant, MoeRoute route,
                                  std::string_view router_bias_sha256 = {}) {
    return NemoRoutedTenant(tenant, route, router_bias_sha256);
  }
  // Without a native prompt (a legacy replay names no start), the routed rows are not a reply.
  std::optional<StateTenant> ReplyTenant(const ffi::OpenRequest& r, const PromptRoute& route) const {
    if (!paged_ || !resume_ || !route.Routed() || !route.safe_prompt_tokens || r.cache_control == "bypass" ||
        !model_.ReusesRoutedReply()) return std::nullopt;
    return RoutedTenant(r.tenant, route.thinking, model_.RouterBiasSha256());
  }
  // Call before the rows are published.
  void NoteRoute(Slot& s, int row, bool routed) {
    if (s.reply_tenant && s.routes.Note(row, routed)) kv_pool_->SetSequenceChain(s.pool_seq_id, s.routes.Chain());
  }
  // The server resubmits a paused request under a new request ID, with the prompt, the tokens so far and
  // think_moe_start. Two pauses can have equal tokens and different histories, so pause_id decides. A client
  // that does not send it gets the newest pause with these tokens.
  std::list<PausedRoutes>::iterator FindPausedRoutes(const ffi::OpenRequest& r, const StateTenant& reply_tenant,
                                                     const PromptRoute& route) {
    if (route.safe_prompt_tokens == r.ids.size()) return paused_routes_.end();
    return std::find_if(paused_routes_.begin(), paused_routes_.end(), [&](const PausedRoutes& p) {
      return (!r.pause_id || p.id == r.pause_id) && p.routes.route == reply_tenant && p.start == route.safe_prompt_tokens && p.ids.size() <= r.ids.size() &&
             PrefixMatches(p.ids, r.ids);
    });
  }
  static void InvalidateLive(Slot& s) {
    s.cache.live = false;
    s.cache.ids.clear();
    s.cache.images.clear();
  }
  void PrefillOne(Slot& s, Events& out, int chunk_rows) {
    auto start = Clock::now();
    model_.Select(s.index);
    if (!s.cursor) model_.Reset();
    auto prompt = std::span<const int>(s.request.ids);
    const int end = std::min(s.cursor+chunk_rows,int(prompt.size()));
    const bool final = end==int(prompt.size());
    // Split at branch points only while the recurrent state belongs to the prompt.
    auto prefill_to = [&](int stop) {
      if (s.cache.host && !NumericsExact()) {
        int a = s.request.cache_prefix_tokens, b = s.request.shared_prefix_tokens;
        if (a > b) std::swap(a, b);
        for (int prefix : {a, b}) {
          if (s.cursor < prefix && prefix < stop) PrefillTo(s, prompt, prefix, false);
        }
      }
      PrefillTo(s, prompt, stop, final && stop == end);
    };
    const int safe = int(s.route.safe_prompt_tokens), routed_end = int(s.route.routed_end);
    const auto routed_at = [&](int row) { return row < safe ? s.replay && s.replay->RoutedAt(row) : row < routed_end; };
    do {
      if (s.cursor == end) {
        prefill_to(end);  // A full hit still needs Readout.
        break;
      }
      int stop = end;
      for (const int row : {safe, routed_end}) if (row > s.cursor) stop = std::min(stop, row);
      if (s.replay) {
        const auto& changes = s.replay->changes;
        const auto next = std::upper_bound(changes.begin(), changes.end(), s.cursor);
        if (next != changes.end()) stop = std::min(stop, *next);
      }
      if (s.cursor >= safe) {
        // Even native output rows depend on the replayed reasoning state.
        if (!s.reply_tenant) InvalidateLive(s);
        s.cache.host = false;
      }
      const bool routed = routed_at(s.cursor);
      NoteRoute(s, s.cursor, routed);
      const auto run_prefill = [&] {
        if (routed) model_.WithRoutes({&s.route.thinking, 1}, [&] { prefill_to(stop); });
        else prefill_to(stop);
      };
      if (model_.RouteDumpEnabled()) {
        struct ClearMask {
          nemochonk::Model& m;
          ~ClearMask() { m.SetDumpThinkingMask(0); }
        } clear{model_};
        model_.SetDumpThinkingMask(routed ? ~uint64_t(0) : 0ull);
        run_prefill();
      } else {
        run_prefill();
      }
    } while (s.cursor < end);
    // M1: if sub-span splits kept every non-final sub-span <256 rows, yield once before returning.
    if ((!final || !s.request.max_tokens) && layer_pause_ &&
        layer_pause_->passes_left == layer_pause_->initial_passes) {
      RunInterleaveDecode();
    }
    if (final && !s.route.Routed() && s.cache.live && s.request.max_tokens > 1) model_.SavePrompt();
    if (final && s.request.max_tokens) Emit(s,out,0);
    const double pause_s = layer_pause_ ? layer_pause_->decode_seconds : 0.0;
    s.progress.prefill_seconds += std::max(0.0, Seconds(start) - pause_s);
    if (final) Finish(s,out);
  }
  void RunInterleaveDecode() {
    auto* st = layer_pause_;
    if (!st || st->passes_left <= 0 || st->live_decoders.empty()) return;
    if (paged_ &&
        uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(kv_pool_->Counts().cold_cached_pages) <
            uint64_t(st->live_decoders.size()) * 2 + 2) {
      return;
    }
    struct Suspend {
      LayerPauseState*& ptr;
      LayerPauseState* saved;
      nemochonk::Model& model;
      int slot_index;
      ~Suspend() {
        ptr = saved;
        model.Select(slot_index);
      }
    } suspend{layer_pause_, st, model_, st->prefill_slot_index};
    layer_pause_ = nullptr;
    const auto t0 = Clock::now();
    Events ev;
    model_.WithRoutes({}, [&] { ev = VerifyStep(st->live_decoders); });
    st->decode_seconds += Seconds(t0);
    --st->passes_left;
    st->part(ev);
    std::erase_if(st->live_decoders, [&](uint64_t did) {
      return !std::any_of(slots_.begin(), slots_.end(), [&](const Slot& sl) { return sl.id == did && !sl.held; });
    });
  }
  void PrefillTo(Slot& s, std::span<const int> prompt, int end, bool final) {
    // A resumed chunk can end between the last full page and the upcoming capture frontier.
    const bool exact_mode = NumericsExact();
    const int grid = end - end % int(kKvPageTokens);
    const auto precedes = [grid](int boundary) {
      return boundary > grid && boundary - grid < int(kKvPageTokens);
    };
    const bool capture_grid = paged_ && s.cache.host && !exact_mode && grid > s.cursor &&
        (precedes(int(s.route.safe_prompt_tokens)) || precedes(s.request.cache_prefix_tokens) ||
         precedes(s.request.shared_prefix_tokens)) && ClampCachedTokens(grid, s.images) == grid;
    std::vector<int> split_points;
    bool end_planned_cut = false;
    if (paged_ && s.cache.host && !exact_mode && s.request.cache_control != "bypass" && s.cursor < end) {
      PrefillCheckpointPlan plan;
      plan.range_start = size_t(s.cursor);
      plan.range_end = size_t(end);
      plan.prompt_len = s.route.safe_prompt_tokens;
      plan.shared_prefix_tokens = 0;
      plan.cache_breakpoints = s.request.cache_breakpoints;
      plan.periodic_interval = prefill_checkpoint_interval_;
      plan.images = s.pool_images;
      plan.min_tail_rows = 0;
      plan.exact_mode = exact_mode;
      plan.cache_control = s.request.cache_control;
      plan.allow_range_end = true;
      for (const size_t cut : CollectPrefillCheckpoints(plan)) {
        if (cut < size_t(end)) split_points.push_back(int(cut));
        else if (cut == size_t(end)) end_planned_cut = true;
      }
      if (capture_grid && grid < end) split_points.push_back(grid);
      std::sort(split_points.begin(), split_points.end());
      split_points.erase(std::unique(split_points.begin(), split_points.end()), split_points.end());
    }
    if (s.cursor<end) {
      auto chunk = prompt.subspan(s.cursor,end-s.cursor);
      const bool want_mtp = draft_ && (s.request.spec || s.cache.host || s.cache.live);
      const int want_logits = final && s.request.max_tokens ? 1 : 0;
      if (!s.images.empty()) {
        for (size_t i = 0; i < s.images.size(); ++i) {
          const auto& img = s.images[i];
          if (img.offset < end && img.End() > s.cursor && s.encoded_images[i].embeds.empty()) {
            auto rgb = ConsumeStagedImage(s.staged_images[i], img);
            auto embeds = model_.EncodeVisionImage(rgb.data(), img.height, img.width);
            s.encoded_images[i] = {img.offset, img.End(), img.GridH(), img.GridW(), std::move(embeds)};
          }
        }
      }
      auto run_span = [&](std::span<const int> span, int span_pos, int span_logits) {
        auto exec_prefill = [&] {
          if (!s.images.empty()) {
            std::vector<int> local_rows;
            std::vector<float> flat_embeds;
            CollectChunkOverrides(s.encoded_images, span_pos, int(span.size()), local_rows, flat_embeds);
            if (!local_rows.empty()) {
              model_.PrefillWithOverrides(span, span_pos, span_logits, want_mtp, local_rows, flat_embeds);
            } else {
              model_.Prefill(span, span_pos, span_logits, want_mtp);
            }
          } else {
            // A later request can enable MTP on a prefix produced with spec=0.
            model_.Prefill(span, span_pos, span_logits, want_mtp);
          }
        };
        if (layer_pause_ && layer_pause_->passes_left > 0 && !layer_pause_->live_decoders.empty() &&
            int(span.size()) >= 256) {
          const int scaled = int((int64_t(layer_pause_->every) * layer_pause_->chunk_rows +
                                  int64_t(span.size()) - 1) / int64_t(span.size()));
          const int sub_every = std::min(int(kPattern.size()) - 1, std::max(layer_pause_->every, scaled));
          model_.WithLayerPause({sub_every, [&] { RunInterleaveDecode(); }}, exec_prefill);
        } else {
          // M1: if boundary splits kept every sub-span <256 rows, run one verify pass before
          // the final logit-producing sub-span so Emit() reads fresh prefill logits.
          if (span_logits > 0 && layer_pause_ && layer_pause_->passes_left == layer_pause_->initial_passes) {
            RunInterleaveDecode();
          }
          exec_prefill();
        }
        // A routed refresh has no release-time replay. Publish its prompt only
        // after the target and any required draft rows are complete.
        const bool publish = s.request.cache_control == "auto" ||
                             (s.route.Routed() && s.request.cache_control == "refresh");
        if (paged_ && s.pool_seq_opened && publish && size_t(span_pos) < s.route.safe_prompt_tokens &&
            (!draft_ || want_mtp)) {
          const size_t done_tokens = std::min(size_t(span_pos) + span.size(), s.route.safe_prompt_tokens);
          const size_t done_blocks = done_tokens / kKvPageTokens;
          if (kv_pool_->CanonicalizeCompletedBlocks(s.pool_seq_id, done_blocks) > 0) {
            model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
          }
        }
      };
      int span_cursor = s.cursor;
      for (const int cut : split_points) {
        const auto sub = prompt.subspan(size_t(span_cursor), size_t(cut - span_cursor));
        run_span(sub, span_cursor, 0);
        // Recurrent state belongs to the exact row. Capture before later rows change it.
        const auto cap_start = Clock::now();
        CapturePagedCheckpoint(s, prompt.first(size_t(cut)), s.images, s.request.cache_control == "refresh", true);
        s.progress.capture_seconds += Seconds(cap_start);
        span_cursor = cut;
      }
      run_span(prompt.subspan(size_t(span_cursor), size_t(end - span_cursor)), span_cursor, want_logits);
      if (!s.images.empty()) {
        for (size_t i = 0; i < s.images.size(); ++i) {
          if (end >= s.images[i].End() && !s.encoded_images[i].embeds.empty()) {
            s.encoded_images[i].embeds.clear();
            s.encoded_images[i].embeds.shrink_to_fit();
          }
        }
      }
      s.cache.Append(chunk);
      s.cache.RememberImages(s.images, size_t(end));
      if (model_.HasDFlash()) {
        auto& lin = s.dflash_lineage;
        const bool cacheable =
            (s.request.cache_control != "bypass") && (!s.route.Routed() || s.reply_tenant.has_value());
        if (!lin.valid && s.cursor == 0) {
          lin.valid = true;
          lin.ablate = s.request.ablate;
          lin.cacheable = cacheable;
          lin.tenant = s.pool_tenant;
          lin.ids.clear();
          lin.images.clear();
        }
        if (lin.valid && lin.ids.size() == size_t(s.cursor)) {
          lin.ids.insert(lin.ids.end(), chunk.begin(), chunk.end());
          lin.routes = s.routes;
          lin.images = PrefixImages(s.pool_images, lin.ids.size());
          lin.cacheable = lin.cacheable && cacheable;
          if (final) RememberDFlashSnap(s);
        } else {
          lin.valid = false;
        }
      }
      s.cursor = end;
    } else if (s.request.max_tokens) model_.Readout();
    const bool grid_only = (capture_grid && grid == end) || end_planned_cut;
    const bool branch = !exact_mode && (end == s.request.cache_prefix_tokens || end == s.request.shared_prefix_tokens);
    if (s.cache.host && (grid_only || final || branch || size_t(end) == s.route.safe_prompt_tokens)) {
      auto start = Clock::now();
      if (paged_) {
        CapturePagedCheckpoint(s, prompt.first(end), s.images, s.request.cache_control == "refresh",
                               grid_only || branch);
      }
      else cache_.Capture(s.cache,prompt.first(end),s.images,s.request.cache_control=="refresh");
      s.progress.capture_seconds += Seconds(start);
    }
  }
  void Release(Slot& s) {
    const auto start = Clock::now();
    model_.Select(s.index);
    // A disconnect must not block the other slots for a full tail replay.
    // Further committed tokens stay in the client transcript. The next
    // turn prefills them under the usual interleave policy.
    if (s.cache.live && ClampCachedTokens(s.cursor, s.images) != s.cursor) {
      // A cancelled prefill that stopped mid-image leaves partial visual KV/GDP state.
      // Invalidate the live slot so no later request can match across a split image span.
      InvalidateLive(s);
    }
    const size_t prompt=s.request.ids.size();
    const size_t rebase_cap = size_t(std::min(Info().pass_rows, 512));
    if (slots_.size()>1 && model_.NeedsRebase() && s.cache.ids.size()>prompt+rebase_cap)
      s.cache.ids.resize(prompt+rebase_cap);
    if (model_.HasDFlash()) RememberDFlashSnap(s);
    if (paged_) {
      FinishPagedRelease(s, prompt);
    } else {
      cache_.Finish(s.cache,prompt);
    }
    model_.Synchronize();
    if (s.cache.live && size_t(s.cursor)>s.request.ids.size()) s.progress.capture_seconds += Seconds(start);
    s.images.clear();
    s.staged_images.clear();
    s.encoded_images.clear();
    s.pool_images.clear();
    s.reply_tenant.reset();
    s.routes = {};
    s.replay.reset();
    s.pool_seq_opened = false;
    s.pool_seq_id = 0;
    s.admit_order = 0;
    s.spilled_pages = 0;
    s.lookup.reset();
    s.grammar.reset();
    s.dead_end = false;
    s.held = false;
    s.output.clear();
    s.id = 0;
    if (paged_) MaybeContractSegments();
  }
  int Draw(Slot& s, int row, const sampling::Options& active) {
    const auto position = s.request.ids.size()+s.progress.completion_tokens;
    const Packet* p = model_.Candidates(row);
    if (p && p->count>0 && p->count<=Packet::capacity) {
      std::vector<sampling::Candidate> candidates;
      candidates.reserve(p->count);
      for (int i=0;i<p->count;++i) candidates.push_back({p->items[i].id,p->items[i].value});
      return sampling::FromCandidates(std::move(candidates),active).KeyedSample(active.seed,position);
    }
    return sampling::Draw(model_.Logits(row),active,s.history,position);
  }
  void Emit(Slot& s, Events& out, int row) {
    const auto& active = s.request.phases.Active(s.options,s.phase.phase);
    const auto greedy = model_.Greedy();
    if (s.grammar) {
      const auto position = s.request.ids.size() + s.progress.completion_tokens;
      if (active.Penalized() && s.history.Active()) {
        s.last = ChoosePenalized(*s.grammar,model_.Logits(row),active,s.history,position);
      } else if (active.temperature > 0) {
        s.last = ChooseKeyed(*s.grammar,model_.Logits(row),active,active.seed,position);
      } else {
        int g = -2;
        if (!greedy.empty() && greedy[row] != -2) {
          sampling::RequireFiniteHeadIds(greedy.subspan(row,1));
          g = greedy[row];
        } else {
          g = sampling::FromLogits(model_.Logits(row),active).KeyedSample(active.seed,position);
        }
        s.last = ChooseGreedy(*s.grammar,g,[&] {
          auto lg = model_.Logits(row);
          return std::vector<float>(lg.begin(),lg.end());
        });
      }
      if (s.grammar->DeadEnd()) {
        s.dead_end = true;
        auto event = s.progress;
        event.kind = CRUCIBLE_EVENT_ERROR;
        event.message = kConstraintDeadEndMessage;
        out.push_back(std::move(event));
        return;
      }
    } else if (!active.HostDraw() && !greedy.empty() && greedy[row]!=-2) {
      // Rejected rows never reach this point. Only a committed row can fail the request.
      sampling::RequireFiniteHeadIds(greedy.subspan(row,1));
      s.last = greedy[row];
    } else {
      s.last = Draw(s,row,active);
    }
    // Rejected proposals must never become suffix matches on a later pass.
    if (s.lookup) s.lookup->Append({&s.last,1});
    if (s.history.Active()) s.history.Add(s.last);
    // Tekken v15 can skip [THINK] after a user turn or tool results. In that
    // case the first draw can itself start a tool call. Never reinterpret a
    // marker inside an actual reasoning span or a resumed thinking prefix.
    if (!s.progress.completion_tokens && s.phase.phase==sampling::Phase::Thinking &&
        (s.options.penalty_prompt < 0 || size_t(s.options.penalty_prompt)==s.request.ids.size()) &&
        (s.request.phases.think_moe_start < 0 || size_t(s.request.phases.think_moe_start)==s.request.ids.size()) &&
        s.request.phases.think_end_id==kThinkEnd && s.last!=kThinkStart &&
        (s.request.ids.back()==kEndInst || s.request.ids.back()==kEndToolResults))
      s.phase={sampling::Phase::Output,0};
    s.phase = s.request.phases.Step(s.phase,s.last);
    auto& stops = s.request.stop_ids;
    s.progress.stopped = (s.request.default_stop && s.last == kEos) ||
                         std::find(stops.begin(),stops.end(),s.last) != stops.end();
    ++s.progress.completion_tokens;
    if (s.request.pause_at) s.output.push_back(s.last);
    auto event = s.progress;
    event.kind = CRUCIBLE_EVENT_TOKEN;
    event.token = s.last;
    if (s.request.top_logprobs) event.logprobs = TopLogprobs(model_.Logits(row),s.request.top_logprobs);
    out.push_back(std::move(event));
  }
  static void PrintSpecStats(const Slot& s, bool has_dflash = false) {
    const auto& p=s.progress;
    const auto& stats=s.stats;
    std::ostringstream line;
    line.imbue(std::locale::classic());
    line << "spec_stats id=" << s.id << " lookup=" << s.request.lookup << " spec=" << s.request.spec
         << " generated=" << p.completion_tokens << " proposed=" << p.draft_proposed
         << " accepted=" << p.draft_accepted << " steps=" << p.draft_steps
         << " lookup_probes=" << stats.probes << " lookup_steps=" << stats.hits
         << " lookup_proposed=" << stats.proposed << " lookup_accepted=" << stats.accepted << " rows=";
    const size_t n_widths = has_dflash ? stats.widths.size() : size_t(kLookupRows);
    for (size_t i=0;i<n_widths;++i) line << (i ? "," : "") << stats.widths[i];
    std::fprintf(stderr,"%s\n",line.str().c_str());
  }
  void Finish(Slot& s, Events& out) {
    if (s.dead_end) {
      Release(s);
      return;
    }
    if (!s.progress.stopped && !s.progress.pool_limit &&
        s.progress.completion_tokens<uint64_t(s.request.max_tokens)) {
      if (s.request.pause_at && s.progress.completion_tokens == uint64_t(s.request.pause_at)) {
        s.held = true;
        auto event = s.progress;
        event.kind = ffi::kEventHeld;
        out.push_back(std::move(event));
      }
      return;
    }
    if (s.grammar) s.progress.constraint_counts = s.grammar->counts;
    if (spec_stats_ && s.progress.has_draft) PrintSpecStats(s, model_.HasDFlash());
    Release(s);
    s.progress.cache_bytes = paged_ ? PagedCacheBytes() : cache_.Bytes();
    s.progress.kind = CRUCIBLE_EVENT_DONE;
    out.push_back(s.progress);
  }
  template<class ForkT>
  int Accept(Slot& s, Events& out, int offset, std::span<const int> input, ForkT fork,
             std::vector<int>* committed_out = nullptr) {
    if (input.size()>1) {
      s.progress.draft_proposed += int(input.size())-1;
      ++s.progress.draft_steps;
    }
    const auto& phases=s.request.phases;
    const auto start_phase=s.phase.phase;
    const bool bias_on=model_.HasRouterBias();
    const auto start_route=RouteFor(phases,start_phase,bias_on);
    const auto& start_active=phases.Active(s.options,start_phase);
    int row=0;
    for (;;) {
      Emit(s,out,offset+row);
      if (s.dead_end) break;
      // This row predicted the delimiter under the old policy. Its child would
      // consume it under that same policy. Leave it as the next pass's root.
      if (s.phase.phase!=start_phase && (RouteFor(phases,s.phase.phase,bias_on)!=start_route ||
          phases.Active(s.options,s.phase.phase)!=start_active)) break;
      const int next=fork.Child(input,row,s.last);
      if (next<0) break;
      ++s.progress.draft_accepted;
      if (s.progress.stopped || (s.grammar && s.grammar->Terminated())) break;
      row=next;
    }
    // The last emitted token is the next input, not part of this commit.
    // Append every accepted ancestor along the chosen tree path in root order.
    int8_t path[std::size(fork.parent)];
    const int depth = fork.Path(row, path);
    if (fork.Lateral(row)) {
      for (int d = 0; d <= depth; ++d) {
        s.cache.Append(input.subspan(path[d], 1));
        if (committed_out) committed_out->push_back(input[path[d]]);
        if (model_.HasDFlash() && s.dflash_lineage.valid) s.dflash_lineage.ids.push_back(input[path[d]]);
      }
    } else {
      s.cache.Append(input.first(row + 1));
      if (committed_out) committed_out->insert(committed_out->end(), input.begin(), input.begin() + row + 1);
      if (model_.HasDFlash() && s.dflash_lineage.valid) {
        s.dflash_lineage.ids.insert(s.dflash_lineage.ids.end(), input.begin(), input.begin() + row + 1);
      }
    }
    s.cursor += depth + 1;
    return row + 1;
  }
  static constexpr int kDecodeCheckpointRows = 512;
  // A resumed routed request replays its reply from the prompt. Publishing during that replay could
  // swap its pages for those of the interrupted run, so it waits for the release.
  bool CheckpointsReply(const Slot& s) const {
    return spill_store_ && s.cache.live && !model_.NeedsRebase() && s.request.cache_control == "auto" &&
           (!s.route.Routed() || (s.reply_tenant && s.route.safe_prompt_tokens == s.request.ids.size()));
  }

  Events Decode(const std::vector<uint64_t>& ids, bool verify) {
    auto batch = Resolve(ids,true);
    return Guard([&] {
      auto start = Clock::now();
      std::array<DecodeRow,kMaxSlots> rows;
      std::array<std::vector<int>,kMaxSlots> matches;
      std::array<std::vector<int>,kMaxSlots> committed;
      const int limit=kPackedRows/int(ids.size())-1;
      std::array<Events,kMaxSlots> events;
      for (size_t i=0;i<ids.size();++i) {
        auto& s = *batch[i];
        // Even a thinking-only decode can later switch widths. A legacy live
        // slot cannot roll its recurrent state back by truncating its token IDs.
        // A paged routed reply publishes under the tenants of its history instead.
        if (s.route.Routed() && !s.reply_tenant && s.cache.live) InvalidateLive(s);
        int remaining = RunLimit(s)-int(s.progress.completion_tokens);
        // A speculative commit must not jump over a spill checkpoint.
        if (CheckpointsReply(s)) {
          remaining = std::min(remaining, kDecodeCheckpointRows - s.cursor % kDecodeCheckpointRows);
        }
        const auto route=RouteFor(s.request.phases,s.phase.phase,model_.HasRouterBias());
        if (s.request.phases.HasSampling()) {
          model_.Select(s.index);
          model_.SetRace(RaceFor(s));
        }
#ifdef __HIPCC__
        const bool exact_batch = NumericsExact();
#else
        const bool exact_batch = true;  // The CPU model keeps the exact MTP path.
#endif
        const int slot_depth = model_.HasDFlash()
            ? (ids.size() == 1 ? model_.DFlashMaxSpec() : BatchDFlashDepth(int(ids.size())))
            : (ids.size() == 1 ? kTreeDepth : BatchDraftDepth(int(ids.size()), exact_batch));
        const int depth = verify ? std::min({s.request.spec,remaining-1,slot_depth}) : 0;
        if (verify && s.lookup && remaining>1) {
          matches[i]=s.lookup->Draft(std::min({limit,s.request.lookup,remaining-1}));
          if (spec_stats_) ++s.stats.probes;
        }
        rows[i] = {s.index,s.last,s.cursor,matches[i].empty() ? depth : 0,
                   draft_ && (s.request.spec || s.cache.live),matches[i],route,
                   s.phase.phase == sampling::Phase::Thinking};
      }
      auto handle_accept = [&](int i, int offset, std::span<const int> input, auto fork) {
        auto& s=*batch[i];
        const auto before=s.progress.draft_accepted;
        const int from=s.cursor;
        const int kept=Accept(s,events[i],offset,input,fork,paged_ ? &committed[i] : nullptr);
        NoteRoute(s,from,rows[i].route.NonNative());
        if (model_.HasDFlash() && s.dflash_lineage.valid) {
          s.dflash_lineage.routes = s.routes;
          if (rows[i].route.NonNative() && !s.reply_tenant) s.dflash_lineage.cacheable = false;
        }
        if (spec_stats_) {
          ++s.stats.widths.at(input.size()-1);
          if (!matches[i].empty()) {
            ++s.stats.hits;
            s.stats.proposed+=int(matches[i].size());
            s.stats.accepted+=int(s.progress.draft_accepted-before);
          }
        }
        return kept;
      };
      if (model_.HasDFlash()) {
        model_.DecodeBatchWide(std::span(rows).first(ids.size()),
                               [&](int i, int offset, std::span<const int> input, DFlashTreeFork fork) {
                                 return handle_accept(i, offset, input, fork);
                               });
      } else {
        model_.DecodeBatch(std::span(rows).first(ids.size()),
                           [&](int i, int offset, std::span<const int> input, TreeFork fork) {
                             return handle_accept(i, offset, input, fork);
                           });
      }
      const double seconds = Seconds(start);
      std::array<bool, kMaxSlots> done_or_paused{};
      Events extra_events;
      if (paged_) {
        // 1. Finish any slots that already reached EOS/stop/max_tokens or dead-ended first so their
        //    GPU pages free immediately before growing peers allocate new pages.
        for (size_t i = 0; i < ids.size(); ++i) {
          Slot& s = *batch[i];
          const bool completed =
              s.dead_end || s.progress.stopped || s.progress.completion_tokens >= uint64_t(s.request.max_tokens);
          if (!completed) continue;
          if (!s.dead_end && !CommitPagedDecode(s, committed[i], batch, ids.size(), events, done_or_paused, extra_events,
                                                /*allow_preempt=*/false)) {
            s.cache.live = false;
            s.cache.ids.clear();
          }
          s.progress.decode_seconds += seconds;
          Finish(s, events[i]);
          done_or_paused[i] = true;
        }
        // 2. Process remaining growing slots in ascending admit_order (oldest first -> strict LIFO preemption!).
        std::vector<size_t> order;
        order.reserve(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
          if (!done_or_paused[i]) order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
          return batch[a]->admit_order < batch[b]->admit_order;
        });
        for (size_t i : order) {
          if (done_or_paused[i]) continue;  // Preempted earlier in this same batch by an older peer!
          Slot& s = *batch[i];
          const CommitOutcome outcome =
              CommitPagedDecodeOutcome(s, committed[i], batch, ids.size(), events, done_or_paused, extra_events);
          if (outcome == CommitOutcome::SelfPaused) {
            done_or_paused[i] = true;
          } else if (outcome == CommitOutcome::SingleSessionCeiling) {
            // Single active session reached the hard pool ceiling: end cleanly with finish_reason="length".
            s.cache.live = false;
            s.cache.ids.clear();
            s.progress.stopped = false;
            s.progress.pool_limit = true;
            s.progress.decode_seconds += seconds;
            Finish(s, events[i]);
            done_or_paused[i] = true;
          }
        }
      }
      // Releasing a slot can rebase its live tail and overwrite the shared
      // workspace. Wait until every slot has sampled and committed its rows.
      for (size_t i=0;i<ids.size();++i) {
        if (!done_or_paused[i]) {
          batch[i]->progress.decode_seconds += seconds;
          Finish(*batch[i],events[i]);
        }
        if (i) events[0].insert(events[0].end(),std::make_move_iterator(events[i].begin()),
                                std::make_move_iterator(events[i].end()));
      }
      if (!extra_events.empty()) {
        events[0].insert(events[0].end(), std::make_move_iterator(extra_events.begin()),
                         std::make_move_iterator(extra_events.end()));
      }
      // Contraction probes /proc and can copy pages and synchronize, so it runs on the maintenance
      // path (TickMaintenance, Release), not once per decode step (#168). The high-usage mark is
      // O(1) and keeps the idle-shrink timer exact.
      if (paged_) TouchHighUsageIfNeeded();
      return std::move(events[0]);
    });
  }
  static StateTenant EphemeralBypassTenant(uint64_t nonce) {
    static constexpr char kTag[] = "crucible-nemochonk-bypass-v1";
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
    sha.Update(reinterpret_cast<const uint8_t*>(&nonce), sizeof(nonce));
    return sha.Digest();
  }
  static std::vector<ImageSpanDesc> ToImageSpanDescs(const std::vector<ImageInput>& imgs) {
    std::vector<ImageSpanDesc> out;
    out.reserve(imgs.size());
    for (const auto& img : imgs) {
      ImageSpanDesc d;
      d.offset = img.offset;
      d.end = img.End();
      d.height = img.height;
      d.width = img.width;
      if (const auto parsed = ParseTenantHex(img.digest)) d.digest = *parsed;
      out.push_back(d);
    }
    return out;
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
    if (kv_pool_ && !kv_pool_->WithinIdleShrinkCap()) last_high_usage_s_ = ElapsedSeconds();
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
    pressure_.NotePoolBytes(uint64_t(kv_pool_->AllocatedSegments()) * kv_pool_->PagesPerSegment() *
                            kNemoPagePayloadBytes);
  }
  bool NeedsLowWaterExpand(uint32_t need_pages, uint32_t cold_matched_pages) const noexcept {
    if (!kv_pool_ || !kv_pool_->CanExpandSegment()) return false;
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
  bool TryFinalizeRetiringSegment() {
    if (!kv_pool_ || !kv_pool_->CanFinalizeRetiringSegment()) return false;
    const auto ret = kv_pool_->RetiringSegmentId();
    if (!ret.has_value()) return false;
    model_.Synchronize();
    if (!kv_pool_->FinalizeShrinkTailSegment(*ret)) return false;
    model_.FreeKvSegment(*ret);
    pressure_.Invalidate();
    NotePoolBytes();
    pressure_ceiling_ = false;
    expand_backoff_until_s_ = -1e9;
    last_shrink_s_ = ElapsedSeconds();
    last_high_usage_s_ = last_shrink_s_;
    return true;
  }
  bool EnsurePagesOrExpand(uint32_t need_pages, uint32_t cold_matched_pages) {
    if (!kv_pool_) return false;
    // H1: Finalize any drained retiring segment first so expansion is not blocked by an empty retiring tail.
    TryFinalizeRetiringSegment();
    bool expanded_any = false;
    const uint64_t seg_bytes = uint64_t(kv_pool_->PagesPerSegment()) * kNemoPagePayloadBytes;
    const uint32_t low_water = std::max<uint32_t>(1u, kv_pool_->PagesPerSegment() / 4u);
    while (kv_pool_->CanExpandSegment()) {
      if (ExpandAvailablePages(cold_matched_pages) >= uint64_t(need_pages) + uint64_t(low_water)) break;
      // C2: Re-probe fresh host memory headroom on every expansion iteration.
      const HostPressureSample ps = pressure_.ReadFresh();
      if (ps.valid && (ps.host_available_bytes < reserve_bytes_ ||
                       ps.host_available_bytes - reserve_bytes_ < seg_bytes)) {
        NoteExpandCeiling();
        break;
      }
      // MemAvailable can miss GPU allocations (LXC containers), so the GPU counters must agree too.
      const uint64_t pool_bytes = uint64_t(kv_pool_->AllocatedSegments()) * seg_bytes;
      if (!GpuMemHasRoomForSegment(ps, pool_bytes, seg_bytes, reserve_bytes_)) {
        NoteExpandCeiling();
        break;
      }
      // C3: Allocate device memory BEFORE mutating KvPagePool so OOM leaves pool state intact.
      const uint32_t next_seg_id = kv_pool_->NextExpandSegmentId();
      if (!model_.TryAllocateKvSegment(next_seg_id)) {
        NoteExpandCeiling();
        break;
      }
      auto seg_id = kv_pool_->ExpandSegment();
      if (!seg_id.has_value() || *seg_id != next_seg_id) {
        model_.FreeKvSegment(next_seg_id);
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
  bool ExecuteShrinkTailSegment(bool allow_spill_cold, ShrinkReason reason = ShrinkReason::Manual) {
    if (!kv_pool_) return false;
    // The drain can free a segment that waited for disk writes. That is the one segment of this call.
    const uint32_t before = kv_pool_->AllocatedSegments();
    DrainSpillCompletions();
    if (kv_pool_->AllocatedSegments() < before) return true;
    if (kv_pool_->HasRetiringSegment()) {
      return TryFinalizeRetiringSegment();
    }
    if (!kv_pool_->CanShrinkTailSegment()) return false;
    const PoolClock clk = NowClock();
    // M3: Never transition cold pages into Spilling when --state-dir is not configured.
    const bool can_spill = allow_spill_cold && spill_store_ != nullptr;
    const auto sr = kv_pool_->BeginShrinkTailSegment(clk, can_spill, reason);
    if (!sr.started) return false;
    // Enqueue any cold pages from the retiring segment that entered Spilling before relocation.
    auto enqueued = kv_pool_->DrainEnqueuedSpills();
    if (spill_store_) {
      for (const auto& item : enqueued) {
        KvSpillWriter{*kv_pool_, *spill_store_, clk, model_, gdp_store_}.Evicted(item);
      }
    }
    // Relocate active pages out of the retiring segment and update device page tables.
    if (!sr.relocations.empty()) {
      for (const auto& rel : sr.relocations) {
        model_.CopyPageRows(rel.dst_page_id, 0, rel.src_page_id, 0, int(rel.rows), draft_);
      }
      for (uint64_t seq_id : sr.remapped_seq_ids) {
        for (auto& s : slots_) {
          if (s.id && s.pool_seq_opened && s.pool_seq_id == seq_id) {
            model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
            break;
          }
        }
      }
    }
    ReclaimEvictedGdpCheckpoints();
    if (sr.ready_to_finalize) {
      // H3: Always synchronize GPU before finalizing and freeing the retiring segment.
      return TryFinalizeRetiringSegment();
    }
    return false;
  }
  void MaybeContractSegments() {
    if (!kv_pool_ || kv_pool_->MaxSegments() <= kv_pool_->MinSegments()) return;
    if (kv_pool_->HasRetiringSegment()) {
      DrainSpillCompletions();
      TryFinalizeRetiringSegment();
      return;
    }
    kv_pool_->ExpireColdPages(ElapsedSeconds());
    TouchHighUsageIfNeeded();
    if (!kv_pool_->CanShrinkTailSegment()) return;
    // C2: Re-probe fresh host pressure so contraction reacts to current headroom.
    const HostPressureSample ps = pressure_.ReadFresh();
    const bool host_tight =
        (ps.valid && ps.host_available_bytes < reserve_bytes_) ||
        (ps.psi_some_avg10.has_value() && *ps.psi_some_avg10 >= 10.0);
    if (host_tight) {
      // Immediate pressure relief: drop cold pages in retiring tail segment(s) and hipFree!
      while (kv_pool_->CanShrinkTailSegment()) {
        if (!ExecuteShrinkTailSegment(/*allow_spill_cold=*/false, ShrinkReason::Pressure)) break;
        const HostPressureSample after = pressure_.ReadFresh();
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
             ExecuteShrinkTailSegment(/*allow_spill_cold=*/false, ShrinkReason::Idle) && kv_pool_->IdleShrinkReleasesAll()) {
      }
    }
  }
  std::string ComputePressureState(double now_mono, const PoolCounts& counts, const HostPressureSample& ps) const {
    if (kv_pool_->RetiringSegmentId().has_value() || (now_mono - last_shrink_s_) < 5.0) return "shrinking";
    const uint64_t seg_bytes = uint64_t(kv_pool_->PagesPerSegment()) * kNemoPagePayloadBytes;
    const bool at_seg_cap = kv_pool_->AllocatedSegments() >= kv_pool_->MaxSegments();
    const bool host_capped = ps.valid && (ps.host_available_bytes < reserve_bytes_ ||
                                          ps.host_available_bytes - reserve_bytes_ < seg_bytes);
    const uint32_t low_water = std::max<uint32_t>(1u, kv_pool_->PagesPerSegment() / 8u);
    if ((pressure_ceiling_ || at_seg_cap || host_capped) &&
        uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(counts.cold_cached_pages) < uint64_t(low_water)) {
      return "ceiling";
    }
    if ((now_mono - last_expand_s_) < 5.0) return "expanding";
    return "normal";
  }
  void DrainSpillCompletions() {
    if (spill_store_ && admission_) {
      auto done = spill_store_->DrainCompleted();
      if (!done.empty()) {
        const PoolClock clk = NowClock();
        for (auto& c : done) {
          if (c.is_gdp || c.page_id == kInvalidPageId) kv_pool_->CompleteAuxiliarySpill(c.aux_ticket, c.succeeded);
          else admission_->CompleteSpill(c.page_id, c.succeeded, clk);
        }
      }
    }
    // H1: Finalize retiring tail segment as soon as its in-flight spills drain.
    TryFinalizeRetiringSegment();
  }
  void EraseGdpPayload(uint64_t cid) {
    gdp_store_.erase(cid);
    if (auto lit = gdp_lru_pos_.find(cid); lit != gdp_lru_pos_.end()) {
      gdp_lru_.erase(lit->second);
      gdp_lru_pos_.erase(lit);
    }
  }
  size_t HostCheckpointBytes() const noexcept {
    return gdp_store_.size() * size_t(kNemoGdpCheckpointBytes) + off_grid_used_bytes_;
  }
  void EvictHostCheckpointsFor(size_t incoming, size_t budget, bool prefer_evict_off_grid) {
    auto evict_oldest_gdp = [&]() -> bool {
      if (gdp_lru_.empty()) return false;
      const uint64_t cid = gdp_lru_.front();
      gdp_lru_.pop_front();
      gdp_lru_pos_.erase(cid);
      gdp_store_.erase(cid);
      return true;
    };
    while (HostCheckpointBytes() + incoming > budget) {
      const size_t gdp_bytes = gdp_store_.size() * size_t(kNemoGdpCheckpointBytes);
      if (prefer_evict_off_grid) {
        if (off_grid_used_bytes_ > budget / 2 && !off_grid_ckpts_.empty()) {
          off_grid_used_bytes_ -= off_grid_ckpts_.back().charge;
          off_grid_ckpts_.pop_back();
        } else if (evict_oldest_gdp()) {
        } else if (!off_grid_ckpts_.empty()) {
          off_grid_used_bytes_ -= off_grid_ckpts_.back().charge;
          off_grid_ckpts_.pop_back();
        } else {
          break;
        }
      } else {
        if (gdp_bytes > budget / 2 && evict_oldest_gdp()) {
        } else if (!off_grid_ckpts_.empty()) {
          off_grid_used_bytes_ -= off_grid_ckpts_.back().charge;
          off_grid_ckpts_.pop_back();
        } else if (evict_oldest_gdp()) {
        } else {
          break;
        }
      }
    }
  }
  void ReclaimEvictedGdpCheckpoints() {
    if (!kv_pool_) return;
    const auto evicted = kv_pool_->DrainEvictedGdpCheckpoints();
    for (const auto& meta : evicted) EraseGdpPayload(meta.checkpoint_id);
  }
  size_t PagedCacheBytes() const noexcept {
    if (!kv_pool_) return 0;
    const auto counts = kv_pool_->Counts();
    size_t bytes = size_t(counts.cold_cached_pages) * size_t(kNemoPagePayloadBytes);
    bytes += gdp_store_.size() * size_t(kNemoGdpCheckpointBytes);
    bytes += off_grid_used_bytes_;
    return bytes;
  }
  std::span<const int32_t> PageSpan(uint64_t seq_id) const {
    const auto v = kv_pool_->GetPageTableView(seq_id);
    return {v.page_ids, size_t(std::max(0, v.num_pages))};
  }
  static bool PrefixMatches(std::span<const int> prefix, std::span<const int> ids) {
    return prefix.size() <= ids.size() && std::equal(prefix.begin(), prefix.end(), ids.begin());
  }
  size_t PartialTailBytes(int page_idx, int rem_tokens) const noexcept {
    const int draft_cnt = draft_ ? (rem_tokens - (page_idx == 0 ? 1 : 0)) : 0;
    return size_t(rem_tokens) * size_t(kNemoTargetDsaLayers * (kNemoTargetDsaKvRowBytes + kNemoIndexKeyBytes)) +
           size_t(std::max(0, draft_cnt)) * size_t(kNemoMtpDraftKvRowBytes + kNemoIndexKeyBytes);
  }
  std::vector<PageKey> SpilledPrefixKeys(const PrefixPlan& plan, const StateTenant& tenant, const RouteHistory& routes,
                                         const TenantChain& chain, std::span<const int> tokens,
                                         std::span<const ImageSpanDesc> imgs, const std::vector<ImageInput>& inputs) {
    return PlanSpilledPrefix(*spill_store_, plan, tenant, tokens, imgs, [&](const PageKey& key, size_t blocks) {
      for (const auto& c : off_grid_ckpts_) {
        if (c.ids.size() / kKvPageTokens == blocks && c.last_full_key == key && OnChain(c, tenant, routes) &&
            PrefixMatches(c.ids, tokens) && CachedImagesMatch(c.images, inputs, c.ids.size())) return true;
      }
      return false;
    }, chain);
  }
  // The longest hit that this history could give, and the pages and states to read from disk for it.
  // Changes nothing.
  struct ReachableHit { size_t tokens = 0, disk_reads = 0; };
  ReachableHit FindReachableHit(const StateTenant& tenant, const RouteHistory& routes, std::span<const int> ids,
                                const std::vector<ImageSpanDesc>& img_spans, const std::vector<ImageInput>& imgs,
                                bool reload) {
    const TenantChain chain = routes.Chain();
    const PrefixPlan plan = kv_pool_->PlanPrefix(tenant, ids, img_spans, ids.size(), chain);
    const auto keys = reload ? SpilledPrefixKeys(plan, tenant, routes, chain, ids, img_spans, imgs)
                             : std::vector<PageKey>{};
    const size_t resident = plan.matched_nodes.size(), full = resident + keys.size();
    ReachableHit hit{0, keys.size()};
    for (const auto& c : off_grid_ckpts_) {
      const size_t n = c.ids.size();
      if (n > hit.tokens && n / kKvPageTokens <= full && OnChain(c, tenant, routes) && PrefixMatches(c.ids, ids) &&
          CachedImagesMatch(c.images, imgs, n) && size_t(ClampCachedTokens(int(n), imgs)) == n) hit.tokens = n;
    }
    for (size_t b = full; b-- > 0;) {
      const size_t n = (b + 1) * kKvPageTokens;
      if (n <= hit.tokens) break;
      if (size_t(ClampCachedTokens(int(n), imgs)) != n) continue;
      if (b < resident) {
        const auto meta = kv_pool_->GetNodeGdpCheckpoint(plan.matched_nodes[b]);
        const auto image = ComputeBlockImageDigest(img_spans, b * kKvPageTokens, kKvPageTokens);
        if (!meta || !gdp_store_.contains(meta->checkpoint_id)) {
          if (!spill_store_->HasGdpCheckpoint({BlockTenant(tenant, chain, b), plan.matched_hashes[b], image})) continue;
          ++hit.disk_reads;
        }
      } else if (spill_store_->HasGdpCheckpoint(keys[b - resident])) ++hit.disk_reads;
      else continue;
      hit.tokens = n;
      break;
    }
    return hit;
  }
  void ReloadSpilledPrefixPages(const StateTenant& tenant, const RouteHistory& routes, std::span<const int> tokens,
                                std::span<const ImageSpanDesc> imgs, const std::vector<ImageInput>& inputs) {
    if (!spill_store_ || !kv_pool_ || tokens.size() < kKvPageTokens) return;
    const TenantChain chain = routes.Chain();
    const PrefixPlan plan = kv_pool_->PlanPrefix(tenant, tokens, imgs, tokens.size(), chain);
    const auto keys = SpilledPrefixKeys(plan, tenant, routes, chain, tokens, imgs, inputs);
    if (keys.empty()) return;
    uint32_t parent_node = plan.matched_nodes.empty() ? kInvalidTreeNode : plan.matched_nodes.back();
    std::vector<uint8_t> page_buf(kNemoPagePayloadBytes);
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
        ReclaimEvictedGdpCheckpoints();
        model_.RestoreKvPage(pid, page_buf.data());
      };
      if (!kv_pool_->RestoreColdPageAfter(parent_node, key, blk, clk, restore, nullptr, nullptr,
                                          b ? &BlockTenant(tenant, chain, b - 1) : nullptr)) break;
    }
  }
  void StoreGdpPayload(uint64_t cid, std::vector<uint8_t> payload) {
    EraseGdpPayload(cid);
    const size_t entry = size_t(kNemoGdpCheckpointBytes);
    const size_t budget = std::max<size_t>(cache_budget_bytes_, 4 * entry);
    EvictHostCheckpointsFor(entry, budget, /*prefer_evict_off_grid=*/true);
    bool pushed = false;
    try {
      gdp_lru_.push_back(cid);
      pushed = true;
      gdp_lru_pos_[cid] = std::prev(gdp_lru_.end());
      gdp_store_.emplace(cid, std::move(payload));
    } catch (...) {
      gdp_store_.erase(cid);
      if (auto pit = gdp_lru_pos_.find(cid); pit != gdp_lru_pos_.end()) {
        gdp_lru_.erase(pit->second);
        gdp_lru_pos_.erase(pit);
      } else if (pushed) {
        gdp_lru_.pop_back();
      }
      throw;
    }
  }
  static bool OnChain(const OffGridCheckpoint& c, const StateTenant& tenant, const RouteHistory& routes) {
    return c.tenant == tenant && c.routes == routes.Prefix(c.ids.size());
  }
  // Compare the native chain with every history that a reply of this route left for the same tokens. A tie goes
  // to the chain that needs fewer disk reads, then to the native chain. A native request passes no reply tenant, so it never sees a routed page or state.
  // A resumed request accepts only states of its own history.
  PagedMatch LongestPagedMatch(const StateTenant& tenant, const std::optional<StateTenant>& reply_tenant,
                               const RouteHistory* replay, const ffi::OpenRequest& r,
                               const std::vector<ImageInput>& imgs, const std::vector<ImageSpanDesc>& img_spans) {
    std::vector<RouteHistory> histories;
    if (replay) histories.push_back(*replay);
    else {
      histories.push_back({});
      if (reply_tenant) AppendReplyHistories(histories, tenant, *reply_tenant, r, img_spans);
    }
    PagedMatch best{.off_grid = off_grid_ckpts_.end()};
    const RouteHistory* chosen = nullptr;
    ReachableHit target;
    if (spill_store_) {
      // Reading a page or a state can evict a better hit. Choose one history first, and read only what it needs.
      const auto counts = kv_pool_->Counts();
      const bool reload = counts.free_pages || counts.cold_cached_pages || kv_pool_->CanExpandSegment();
      chosen = &histories.front();
      if (histories.size() > 1) {
        for (const auto& h : histories) {
          const auto hit = FindReachableHit(tenant, h, r.ids, img_spans, imgs, reload);
          if (hit.tokens < target.tokens || (hit.tokens == target.tokens && hit.disk_reads >= target.disk_reads)) continue;
          target = hit;
          chosen = &h;
        }
      }
      if (reload) ReloadSpilledPrefixPages(tenant, *chosen, r.ids, img_spans, imgs);
      ExtendPagedMatch(best, tenant, *chosen, r.ids, imgs, img_spans);
      if (best.tokens >= target.tokens) return best;  // Otherwise a disk read failed.
    }
    for (const auto& h : histories) if (&h != chosen) ExtendPagedMatch(best, tenant, h, r.ids, imgs, img_spans);
    return best;
  }
  // List the histories that can match r.ids, without those that another one covers for these tokens.
  void AppendReplyHistories(std::vector<RouteHistory>& out, const StateTenant& tenant, const StateTenant& reply_tenant,
                            const ffi::OpenRequest& r, const std::vector<ImageSpanDesc>& img_spans) const {
    std::vector<RouteHistory> known;
    for (const auto& h : route_histories_) if (h.route == reply_tenant) known.push_back(h);
    // A state whose reply ended inside the last prompt page has no page of its own.
    for (const auto& c : off_grid_ckpts_) {
      if (c.tenant == tenant && c.routes.Routed() && c.routes.route == reply_tenant && PrefixMatches(c.ids, r.ids))
        known.push_back(c.routes);
    }
    // After a restart the pages are on disk but the histories are gone. Try the usual ones: every reasoning span in
    // these tokens was generated on this route. Its first routed row is [THINK] itself when the model generated it,
    // as after the server's template, or the next row when [THINK] ended the prompt.
    for (const int offset : {0, 1}) {
      RouteHistory usual{reply_tenant, {}};
      for (size_t i = 0; i < r.ids.size(); ++i) {
        if (r.ids[i] == kThinkStart) usual.Note(int(i) + offset, true);
        else if (r.ids[i] == r.phases.think_end_id && usual.RoutedAt(int(i))) usual.Note(int(i), false);
      }
      if (usual.Routed()) known.push_back(std::move(usual));
    }
    if (known.empty()) return;
    std::sort(known.begin(), known.end(), [](const auto& a, const auto& b) { return a.changes < b.changes; });
    known.erase(std::unique(known.begin(), known.end()), known.end());

    const std::span<const int> ids = r.ids;
    const auto hash = [&](const StateTenant& owner, const BlockDigest& parent, size_t b) {
      const auto image = ComputeBlockImageDigest(img_spans, b * kKvPageTokens, kKvPageTokens);
      return PageKey{owner, ComputePrefixBlockHash(owner, parent, ids.subspan(b * kKvPageTokens, kKvPageTokens), image),
                     image};
    };
    const auto present = [&](const PageKey& key) {
      return kv_pool_->HasPrefixKey(key) || (spill_store_ && spill_store_->HasPage(key));
    };
    // Extend hashes along one chain and return how many full blocks exist.
    const auto walk = [&](std::vector<BlockDigest>& hashes, const TenantChain& chain) {
      while (hashes.size() < ids.size() / kKvPageTokens) {
        const size_t b = hashes.size();
        const auto key = hash(BlockTenant(tenant, chain, b), b ? hashes.back() : BlockDigest{}, b);
        if (!present(key)) break;
        hashes.push_back(key.prefix_block_hash);
      }
    };
    std::vector<BlockDigest> native;
    walk(native, {});
    struct Reach { RouteHistory routes; size_t rows; };
    std::vector<Reach> reached;
    std::vector<BlockDigest> hashes;
    const RouteHistory* prev = nullptr;
    for (const auto& h : known) {
      // Neighbors in sorted order share the most blocks, so a long chat does not hash its prompt once per turn.
      size_t shared = 0;
      if (prev) {
        const auto [a, b] = std::mismatch(h.changes.begin(), h.changes.end(), prev->changes.begin(), prev->changes.end());
        shared = std::min(a == h.changes.end() ? SIZE_MAX : size_t(*a) / kKvPageTokens,
                          b == prev->changes.end() ? SIZE_MAX : size_t(*b) / kKvPageTokens);
      }
      const size_t first = std::min(native.size(), size_t(h.changes.front()) / kKvPageTokens);
      if (std::min(shared, hashes.size()) > first) hashes.resize(std::min(shared, hashes.size()));
      else hashes.assign(native.begin(), native.begin() + std::ptrdiff_t(first));
      walk(hashes, h.Chain());
      prev = &h;
      const size_t rows = std::min(ids.size(), (hashes.size() + 1) * kKvPageTokens - 1);
      auto usable = h.Prefix(rows);
      if (usable.Routed()) reached.push_back({std::move(usable), rows});
    }
    for (size_t i = 0; i < reached.size(); ++i) {
      const auto& h = reached[i];
      const bool covered = std::any_of(reached.begin(), reached.end(), [&](const Reach& o) {
        const size_t j = size_t(&o - reached.data());
        if (j == i || o.rows < h.rows || !(o.routes.Prefix(h.rows) == h.routes)) return false;
        return j < i || o.rows > h.rows || !(o.routes == h.routes);
      });
      if (!covered) out.push_back(h.routes);
    }
  }
  void RememberRoutes(const RouteHistory& routes) {
    if (!routes.Routed()) return;
    const auto it = std::find(route_histories_.begin(), route_histories_.end(), routes);
    if (it != route_histories_.end()) return route_histories_.splice(route_histories_.begin(), route_histories_, it);
    route_histories_.push_front(routes);
    if (route_histories_.size() > kMaxRouteHistories) route_histories_.pop_back();
  }
  void ExtendPagedMatch(PagedMatch& best, const StateTenant& tenant, const RouteHistory& routes, std::span<const int> ids,
                        const std::vector<ImageInput>& imgs, const std::vector<ImageSpanDesc>& img_spans) {
    const TenantChain chain = routes.Chain();
    const PrefixPlan plan = kv_pool_->PlanPrefix(tenant, ids, img_spans, ids.size(), chain);
    const size_t avail_full = plan.matched_nodes.size();
    for (auto it = off_grid_ckpts_.begin(); it != off_grid_ckpts_.end(); ++it) {
      const size_t n = it->ids.size();
      if (n <= best.tokens || (n / kKvPageTokens) > avail_full || !OnChain(*it, tenant, routes)) continue;
      if (!PrefixMatches(it->ids, ids) || !CachedImagesMatch(it->images, imgs, n)) continue;
      const size_t clamped = size_t(ClampCachedTokens(int(n), imgs));
      if (clamped != n) continue;
      best = {n, it, 0, routes.Prefix(n)};
    }
    // Host state has its own LRU. A page can still be resident after its checkpoint left RAM.
    for (size_t b = avail_full; b-- > 0;) {
      const size_t n = (b + 1) * kKvPageTokens;
      if (n <= best.tokens) break;
      uint64_t cid = 0;
      if (size_t(ClampCachedTokens(int(n), imgs)) != n) continue;
      const auto meta = kv_pool_->GetNodeGdpCheckpoint(plan.matched_nodes[b]);
      if (meta && gdp_store_.contains(meta->checkpoint_id)) {
        cid = meta->checkpoint_id;
      } else {
        if (!spill_store_) continue;
        const auto image = ComputeBlockImageDigest(img_spans, b * kKvPageTokens, kKvPageTokens);
        const PageKey key{BlockTenant(tenant, chain, b), plan.matched_hashes[b], image};
        std::vector<uint8_t> bytes;
        if (!spill_store_->TryReloadGdpCheckpoint(key, bytes, kNemoGdpCheckpointBytes)) continue;
        cid = ++next_gdp_ckpt_id_;
        if (!kv_pool_->AttachGdpCheckpointByKey(key, uint32_t(n), cid, kNemoGdpCheckpointBytes)) continue;
        StoreGdpPayload(cid, std::move(bytes));
      }
      best = {n, off_grid_ckpts_.end(), cid, routes.Prefix(n)};
      return;
    }
  }
  int RestoreOpenedPagedSequence(Slot& s, const PagedMatch& found) {
    const auto& r = s.request;
    const size_t match = found.tokens;
    // Without a reply tenant, routed pages use prompt checkpoints only, never FinishTail or a decode
    // checkpoint. With resume alone, capture the prompt before decode mutates GDP.
    s.cache.host = (cache_budget_bytes_ > 0 || (resume_ && s.route.Routed())) && r.cache_control != "bypass";
    s.cache.live = resume_ && (!s.route.Routed() || s.reply_tenant) && r.cache_control != "bypass";
    s.cache.tenant = s.reply_tenant ? *s.reply_tenant : r.tenant;
    s.cache.ids.clear();
    s.cache.images.clear();

    model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
    if (match > 0) {
      if (found.off_grid != off_grid_ckpts_.end()) {
        model_.RestoreGdpCheckpoint(s.index, found.off_grid->gdp_bytes.data());
        const int page_idx = int(match / kKvPageTokens);
        const int rem = int(match % kKvPageTokens);
        if (rem > 0) {
          model_.TransferPartialTail(s.index, page_idx, rem, found.off_grid->tail_bytes.data(), /*restore=*/true, draft_);
        }
        off_grid_ckpts_.splice(off_grid_ckpts_.begin(), off_grid_ckpts_, found.off_grid);
      } else if (found.full_cid != 0) {
        model_.RestoreGdpCheckpoint(s.index, gdp_store_.at(found.full_cid).data());
        TouchCheckpointLru(gdp_lru_, gdp_lru_pos_, found.full_cid);
      }
      if (s.cache.live) {
        s.cache.ids.assign(r.ids.begin(), r.ids.begin() + static_cast<std::ptrdiff_t>(match));
        s.cache.images = ExtractCachedImageMeta(s.images, match);
      }
    }
    return int(match);
  }
  enum class CommitOutcome { Ok, SelfPaused, SingleSessionCeiling };

  void PauseSlotLifo(Slot& victim, Events& target_events) {
    // Emit structured pause event BEFORE clearing victim's slot fields so Rust preserves every emitted token.
    auto ev = victim.progress;
    ev.kind = ffi::kEventPaused;
    ev.message = "kv_pool_lifo";
    target_events.push_back(std::move(ev));

    // Preserve any completed full prefix pages in ColdCached (and optionally spill if surplus room) and release GPU slot.
    // A routed reply stays unpublished: the resumed request replays it from the prompt.
    // A pause during a replay keeps the history that the replay follows. A pause before the first token of a
    // fresh request needs none, because nothing was generated from it.
    const size_t start = victim.route.safe_prompt_tokens;
    const bool prefilled = size_t(victim.cursor) >= victim.request.ids.size();
    if (victim.reply_tenant && (prefilled || victim.replay)) {
      paused_routes_.push_front({victim.progress.slot_generation, prefilled ? victim.cache.ids : victim.request.ids, start,
                                 victim.replay ? *victim.replay : victim.routes.Prefix(start)});
      if (paused_routes_.size() > kMaxPausedRoutes) paused_routes_.pop_back();
    }
    if (victim.pool_seq_opened) {
      if (!victim.route.Routed() && !model_.NeedsRebase() && victim.request.cache_control == "auto" &&
          (!draft_ || victim.request.spec > 0 || victim.cache.live)) {
        kv_pool_->CanonicalizeCompletedBlocks(victim.pool_seq_id, victim.cache.ids.size() / kKvPageTokens);
      }
      const bool keep_victim = victim.request.cache_control != "bypass";
      if (!keep_victim) prune_recheck_ = true;
      kv_pool_->ReleaseSequence(victim.pool_seq_id, /*keep_in_cache=*/keep_victim);
      kv_pool_->RecordPreemption();
      ReclaimEvictedGdpCheckpoints();
      PruneOrphanedOffGridCheckpoints();
    }
    model_.BindSlotPages(victim.index, {});
    if (model_.HasDFlash()) {
      RememberDFlashSnap(victim);
      model_.ResetDFlash(victim.index);
      victim.dflash_lineage = {};
    }
    InvalidateLive(victim);
    victim.images.clear();
    victim.staged_images.clear();
    victim.encoded_images.clear();
    victim.pool_images.clear();
    victim.reply_tenant.reset();
    victim.routes = {};
    victim.replay.reset();
    victim.pool_seq_opened = false;
    victim.pool_seq_id = 0;
    victim.admit_order = 0;
    victim.spilled_pages = 0;
    victim.lookup.reset();
    victim.grammar.reset();
    victim.dead_end = false;
    victim.held = false;
    victim.output.clear();
    victim.id = 0;
  }

  CommitOutcome CommitPagedDecodeOutcome(Slot& s, std::span<const int> committed,
                                         const std::array<Slot*, kMaxSlots>& batch, size_t batch_len,
                                         std::array<Events, kMaxSlots>& events,
                                         std::array<bool, kMaxSlots>& done_or_paused,
                                         Events& extra_events, bool allow_preempt = true) {
    if (committed.empty() || !s.pool_seq_opened) return CommitOutcome::Ok;
    const auto prev = kv_pool_->GetPageTableView(s.pool_seq_id);
    const int prev_pages = prev.num_pages;
    const bool can_canonicalize = !s.route.Routed() && !model_.NeedsRebase() && s.request.cache_control == "auto" &&
                                  (!draft_ || s.request.spec > 0 || s.cache.live);

    const uint32_t need = kv_pool_->PagesNeededToAppend(s.pool_seq_id, committed.size()).value_or(0);
    if (need > 0 && NeedsLowWaterExpand(need, 0)) {
      EnsurePagesOrExpand(need, 0);
    }

    auto try_append = [&]() {
      const auto gr = kv_pool_->AppendTokens(s.pool_seq_id, committed, NowClock(), can_canonicalize);
      ReclaimEvictedGdpCheckpoints();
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
      // Multi-session ceiling: preempt newest active sequence (LIFO) until this older sequence fits or self-pauses.
      // Exclude any in-progress pinned prefilling sequence so decoders preempt newer decoders or self-pause cleanly.
      while (gr.status != GrowStatus::Ok && kv_pool_->ActiveSequenceCount() > 1) {
        const auto newest_seq = kv_pool_->NewestActiveSequence(pinned_prefill_pool_seq_id_);
        if (!newest_seq.has_value()) break;
        if (*newest_seq == s.pool_seq_id) {
          // Find our index in batch to attach the pause event directly after our token(s).
          Events* dst = &extra_events;
          for (size_t k = 0; k < batch_len; ++k) {
            if (batch[k] == &s) {
              dst = &events[k];
              done_or_paused[k] = true;
              break;
            }
          }
          PauseSlotLifo(s, *dst);
          return CommitOutcome::SelfPaused;
        }
        // Preempt newer peer slot so older `s` makes guaranteed forward progress!
        Slot* victim = nullptr;
        for (auto& cand : slots_) {
          if (cand.id && cand.pool_seq_opened && cand.pool_seq_id == *newest_seq) {
            victim = &cand;
            break;
          }
        }
        if (!victim || (pinned_prefill_id_ && victim->id == pinned_prefill_id_)) break;
        Events* vdst = &extra_events;
        for (size_t k = 0; k < batch_len; ++k) {
          if (batch[k] == victim) {
            vdst = &events[k];
            done_or_paused[k] = true;
            break;
          }
        }
        PauseSlotLifo(*victim, *vdst);
        gr = try_append();
      }
    }

    if (gr.status != GrowStatus::Ok) {
      pressure_ceiling_ = true;
      return CommitOutcome::SingleSessionCeiling;
    }

    TouchHighUsageIfNeeded();
    if (gr.cow_copy.has_value()) {
      model_.CopyPageRows(gr.cow_copy->dst_page_id, 0, gr.cow_copy->src_page_id, 0,
                          int(gr.cow_copy->partial_len), draft_);
    }
    const auto next = kv_pool_->GetPageTableView(s.pool_seq_id);
    if (next.num_pages > prev_pages) {
      const int overflow_rows = next.token_count - prev_pages * int(kKvPageTokens);
      if (overflow_rows > 0) {
        model_.CopyOverflowToPage(s.index, next.page_ids[prev_pages], overflow_rows, draft_);
      }
    }
    model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
    if (CheckpointsReply(s) && s.cursor % kDecodeCheckpointRows == 0 && s.cache.ids.size() == size_t(s.cursor)) {
      if (!can_canonicalize) {
        kv_pool_->CanonicalizeCompletedBlocks(s.pool_seq_id, s.cache.ids.size() / kKvPageTokens);
        model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
      }
      CapturePagedCheckpoint(s, s.cache.ids, s.images, false, true);
    }
    return CommitOutcome::Ok;
  }

  bool CommitPagedDecode(Slot& s, std::span<const int> committed,
                         const std::array<Slot*, kMaxSlots>& batch, size_t batch_len,
                         std::array<Events, kMaxSlots>& events,
                         std::array<bool, kMaxSlots>& done_or_paused,
                         Events& extra_events, bool allow_preempt = false) {
    return CommitPagedDecodeOutcome(s, committed, batch, batch_len, events, done_or_paused, extra_events,
                                    allow_preempt) == CommitOutcome::Ok;
  }
  // A linear conversation captures about 2 off-grid checkpoints per turn (prompt end and turn end),
  // each with a 30 MiB GDP state, and every one is a prefix of the next turn. Live traffic grew by
  // about 60 MiB per turn. When a checkpoint at ids is stored, keep only the longest strict prefix
  // on the same lineage (it serves a regenerate of the last turn) and drop the older ones.
  // A routed reply never drops the native prompt that it grew from: other routes resume there.
  void SupersedeOffGridLineage(const StateTenant& tenant, const RouteHistory& routes, std::span<const int> ids,
                               const std::vector<CachedImageMeta>& meta) {
    auto on_lineage = [&](const OffGridCheckpoint& c) {
      return !c.branch_point && c.routes.Routed() == routes.Routed() && OnChain(c, tenant, routes) && c.ids.size() < ids.size() &&
             PrefixMatches(c.ids, ids) && CachedImageMetaEqualPrefix(c.images, meta, c.ids.size());
    };
    auto keep = off_grid_ckpts_.end();
    for (auto it = off_grid_ckpts_.begin(); it != off_grid_ckpts_.end(); ++it) {
      if (on_lineage(*it) && (keep == off_grid_ckpts_.end() || it->ids.size() > keep->ids.size())) keep = it;
    }
    for (auto it = off_grid_ckpts_.begin(); it != off_grid_ckpts_.end();) {
      if (it != keep && on_lineage(*it)) {
        off_grid_used_bytes_ -= it->charge;
        it = off_grid_ckpts_.erase(it);
      } else {
        ++it;
      }
    }
  }
  // A request can name a boundary as shared after an earlier request captured it there without
  // the flag. The restore then skips that boundary, so no capture would set it: mark it here.
  void PromoteBranchPoints(const StateTenant& tenant, const std::optional<StateTenant>& reply_tenant,
                           const ffi::OpenRequest& r, const std::vector<ImageInput>& imgs) {
    for (const int prefix : {r.cache_prefix_tokens, r.shared_prefix_tokens}) {
      if (prefix <= 0 || size_t(prefix) > r.ids.size()) continue;
      const auto ids = std::span<const int>(r.ids).first(size_t(prefix));
      const auto meta = ExtractCachedImageMeta(imgs, ids.size());
      for (OffGridCheckpoint& c : off_grid_ckpts_) {
        const bool visible = !c.routes.Routed() || (reply_tenant && c.routes.route == *reply_tenant);
        if (visible && c.tenant == tenant && c.ids.size() == ids.size() && PrefixMatches(c.ids, ids) &&
            CachedImageMetaEqualPrefix(c.images, meta, ids.size())) {
          c.branch_point = true;
        }
      }
    }
  }
  // Drops off-grid checkpoints whose last full page left both the pool and the spill tier.
  // Runs only after cold evictions or discard releases, and never on the per-step decode path.
  void PruneOrphanedOffGridCheckpoints() {
    if (!kv_pool_) return;
    crucible::PruneOrphanedOffGridCheckpoints(*kv_pool_, spill_store_.get(), off_grid_ckpts_, off_grid_used_bytes_,
                                              pruned_at_evictions_, prune_recheck_);
  }
  void CapturePagedCheckpoint(Slot& s, std::span<const int> ids, const std::vector<ImageInput>& imgs, bool refresh,
                              bool branch_point = false) {
    if (!s.pool_seq_opened || ids.empty()) return;
    if (s.route.Routed() && !s.reply_tenant && ids.size() > s.route.safe_prompt_tokens) return;
    const auto routes = s.routes.Prefix(ids.size());
    if (ClampCachedTokens(int(ids.size()), imgs) != int(ids.size())) return;
    auto meta = ExtractCachedImageMeta(imgs, ids.size());
    const size_t n = ids.size();
    const int rem = int(n % kKvPageTokens);
    PruneOrphanedOffGridCheckpoints();
    RememberRoutes(routes);
    if (rem == 0) {
      // Full 64-token boundary: attach O(1) GDP checkpoint directly to the prefix-tree node (zero KV copy!).
      const size_t block_idx = n / kKvPageTokens - 1;
      const auto existing = kv_pool_->GetGdpCheckpoint(s.pool_seq_id, block_idx);
      if (existing.has_value() && !refresh && gdp_store_.contains(existing->checkpoint_id)) return;
      std::vector<uint8_t> gdp(kNemoGdpCheckpointBytes);
      model_.ExtractGdpCheckpoint(s.index, gdp.data());
      const uint64_t cid = ++next_gdp_ckpt_id_;
      if (kv_pool_->AttachGdpCheckpoint(s.pool_seq_id, block_idx, cid)) {
        if (existing.has_value()) EraseGdpPayload(existing->checkpoint_id);
        StoreGdpPayload(cid, std::move(gdp));
      }
      if (!branch_point) SupersedeOffGridLineage(s.pool_tenant, routes, ids, meta);
      return;
    }
    // Off-grid boundary: share all full 64-token pages zero-copy; save ONLY O(1) GDP + <= 63 tail rows!
    const int page_idx = int(n / kKvPageTokens);
    const size_t tail_bytes_len = PartialTailBytes(page_idx, rem);
    const size_t charge = size_t(kNemoGdpCheckpointBytes) + tail_bytes_len + ids.size_bytes() + sizeof(OffGridCheckpoint);
    const size_t eff_budget = std::max<size_t>(cache_budget_bytes_, resume_ ? (2 * charge) : 0);
    if (charge > eff_budget) return;
    for (auto it = off_grid_ckpts_.begin(); it != off_grid_ckpts_.end(); ++it) {
      if (it->tenant == s.pool_tenant && it->routes == routes && it->ids.size() == n && PrefixMatches(it->ids, ids) &&
          CachedImageMetaEqualPrefix(it->images, meta, n)) {
        off_grid_ckpts_.splice(off_grid_ckpts_.begin(), off_grid_ckpts_, it);
        it->branch_point = it->branch_point || branch_point;
        if (!it->last_full_key.has_value() && n >= kKvPageTokens) {
          it->last_full_key = kv_pool_->SequenceBlockKey(s.pool_seq_id, n / kKvPageTokens - 1);
        }
        if (refresh) {
          model_.ExtractGdpCheckpoint(s.index, it->gdp_bytes.data());
          it->tail_bytes.resize(tail_bytes_len);
          model_.TransferPartialTail(s.index, page_idx, rem, it->tail_bytes.data(), /*restore=*/false, draft_);
        }
        return;
      }
    }
    if (!branch_point) SupersedeOffGridLineage(s.pool_tenant, routes, ids, meta);
    EvictHostCheckpointsFor(charge, eff_budget, /*prefer_evict_off_grid=*/false);
    OffGridCheckpoint ckpt;
    ckpt.tenant = s.pool_tenant;
    ckpt.routes = routes;
    if (n >= kKvPageTokens) ckpt.last_full_key = kv_pool_->SequenceBlockKey(s.pool_seq_id, n / kKvPageTokens - 1);
    ckpt.branch_point = branch_point;
    ckpt.ids.assign(ids.begin(), ids.end());
    ckpt.images = std::move(meta);
    ckpt.gdp_bytes.resize(kNemoGdpCheckpointBytes);
    ckpt.tail_bytes.resize(tail_bytes_len);
    ckpt.charge = charge;
    model_.ExtractGdpCheckpoint(s.index, ckpt.gdp_bytes.data());
    model_.TransferPartialTail(s.index, page_idx, rem, ckpt.tail_bytes.data(), /*restore=*/false, draft_);
    off_grid_used_bytes_ += charge;
    off_grid_ckpts_.push_front(std::move(ckpt));
  }
  bool AllTailPagesPrivate(uint64_t seq_id, size_t prompt_len) const {
    const auto view = kv_pool_->GetPageTableView(seq_id);
    const int start_page = int(prompt_len / kKvPageTokens);
    for (int p = start_page; p < view.num_pages; ++p) {
      if (kv_pool_->GetPageActiveRef(view.page_ids[p]) > 1) return false;
    }
    return true;
  }
  void FinishPagedRelease(Slot& s, size_t prompt) {
    if (s.pool_seq_opened) {
      const bool keep_in_cache = (s.request.cache_control != "bypass");
      if (s.reply_tenant) {
        // Prompt capture already stored the state of the prompt. Only the reply is new here.
        if (s.cache.live && s.cache.ids.size() > s.route.safe_prompt_tokens) {
          kv_pool_->CanonicalizeCompletedBlocks(s.pool_seq_id, s.cache.ids.size() / kKvPageTokens);
          model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
          CapturePagedCheckpoint(s, s.cache.ids, s.images, /*refresh=*/true);
        }
      } else if (!s.route.Routed() && s.cache.live && !s.cache.ids.empty()) {
        if (s.cache.ids.size() > prompt && AllTailPagesPrivate(s.pool_seq_id, prompt)) {
          // Fast decode and prefill round differently. Only the replayed state can back a grid hit.
          const size_t end = s.cache.ids.size();
          const size_t grid = end - end % kKvPageTokens;
          const bool split = spill_store_ && model_.NeedsRebase() && grid > prompt && grid < end;
          const auto ids = std::span<const int>(s.cache.ids);
          model_.FinishTail(ids.first(split ? grid : end).subspan(prompt), int(prompt), draft_);
          kv_pool_->CanonicalizeCompletedBlocks(s.pool_seq_id, end / kKvPageTokens);
          model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
          if (split) {
            CapturePagedCheckpoint(s, ids.first(grid), s.images, true, true);
            model_.Prefill(ids.subspan(grid), int(grid), 0, draft_);
          }
        } else if (!model_.NeedsRebase()) {
          kv_pool_->CanonicalizeCompletedBlocks(s.pool_seq_id, s.cache.ids.size() / kKvPageTokens);
          model_.BindSlotPages(s.index, PageSpan(s.pool_seq_id));
        }
        CapturePagedCheckpoint(s, s.cache.ids, s.images, /*refresh=*/true);
      }
      if (!keep_in_cache) prune_recheck_ = true;
      kv_pool_->ReleaseSequence(s.pool_seq_id, keep_in_cache);
      ReclaimEvictedGdpCheckpoints();
      PruneOrphanedOffGridCheckpoints();
      EnqueueProvenWriteThroughs();
      if (spill_store_) {
        const uint32_t low_water = std::min<uint32_t>(std::max<uint32_t>(1u, kv_pool_->TotalPages() / 8u), 64u);
        if (kv_pool_->Counts().free_pages < low_water && kv_pool_->ColdLeafCount() > 0) {
          SpillColdPages(32);
        }
      }
    }
    model_.BindSlotPages(s.index, {});
  }
  Model& model_;
  const bool spec_stats_ = SwitchText("CRUCIBLE_SPEC_STATS") != nullptr;
  PrefixCache cache_;
  int capacity_;
  bool draft_, poisoned_ = false, paged_ = false;
  size_t cache_budget_bytes_ = 0;
  bool resume_ = false;
  ConstraintFactory constraints_;
  Clock::time_point start_time_;
  uint64_t reserve_bytes_ = uint64_t(8192) << 20;
  double idle_shrink_seconds_ = 45.0;
  int prefill_checkpoint_interval_ = 0;
  double last_high_usage_s_ = 0.0;
  double last_expand_s_ = -1e9;
  static constexpr double kExpandBackoffSeconds = 5.0;
  double expand_backoff_until_s_ = -1e9;
  double last_shrink_s_ = -1e9;
  bool pressure_ceiling_ = false;
  uint64_t generation_ = 0;
  uint64_t admit_seq_ = 0;
  uint64_t next_gdp_ckpt_id_ = 0;
  std::unique_ptr<KvPagePool> kv_pool_;
  std::unique_ptr<NemoPromptFifo> admission_;
  // Both lists are bounded and hold no KV. Without an entry, a request reads the reply again.
  static constexpr size_t kMaxRouteHistories = 1024, kMaxPausedRoutes = 32;
  std::list<RouteHistory> route_histories_;
  std::list<PausedRoutes> paused_routes_;
  std::unique_ptr<KvPageSpillStore> spill_store_;
  NvmeThermalReader thermal_;
  HostPressureReader pressure_;
  std::unordered_map<uint64_t, std::vector<uint8_t>> gdp_store_;
  std::list<uint64_t> gdp_lru_;
  std::unordered_map<uint64_t, std::list<uint64_t>::iterator> gdp_lru_pos_;
  std::list<OffGridCheckpoint> off_grid_ckpts_;
  size_t off_grid_used_bytes_ = 0;
  uint64_t pruned_at_evictions_ = 0;
  bool prune_recheck_ = false;  // a candidate waited for a pending spill write
  struct LayerPauseState {
    std::vector<uint64_t> live_decoders;
    int every = 0;
    int chunk_rows = 0;
    int initial_passes = 0;
    int passes_left = 0;
    ffi::PartCallback part;
    int prefill_slot_index = 0;
    double decode_seconds = 0.0;
  };
  LayerPauseState* layer_pause_ = nullptr;
  uint64_t pinned_prefill_id_ = 0;
  uint64_t pinned_prefill_pool_seq_id_ = 0;
  struct DFlashSnapEntry {
    DFlashLineage lineage;
    DFlashKvSnapshot snap;
  };
  static constexpr size_t kMaxDFlashSnapEntryBytes = 84ULL << 20;
  static constexpr size_t kMaxDFlashSnapTotalBytes = 192ULL << 20;
  void RememberDFlashSnap(const Slot& s) {
    const auto& lin = s.dflash_lineage;
    if (!model_.HasDFlash() || !lin.valid || !lin.cacheable || lin.ids.empty()) return;
    // Skip expensive device-to-host copies when the expected ring snapshot exceeds the per-entry cap.
    const size_t expected_bytes = model_.DFlashExpectedSnapshotBytes(s.index);
    if (expected_bytes > kMaxDFlashSnapEntryBytes) return;
    // Check coverage before copying from device so redundant supersets avoid D2H traffic.
    for (const auto& entry : dflash_snaps_) {
      const auto& old = entry.lineage;
      if (old.ablate == lin.ablate && old.tenant == lin.tenant && old.ids.size() >= lin.ids.size() &&
          old.routes.Prefix(lin.ids.size()) == lin.routes &&
          PrefixImages(old.images, lin.ids.size()) == lin.images &&
          std::equal(lin.ids.begin(), lin.ids.end(), old.ids.begin())) {
        return;
      }
    }
    DFlashKvSnapshot snap;
    if (!model_.SaveDFlash(s.index, snap) || snap.Bytes() > kMaxDFlashSnapEntryBytes) return;
    // Replace any strict prefix that shares tenant, ablation, routes, and image digests.
    for (auto it = dflash_snaps_.begin(); it != dflash_snaps_.end();) {
      const auto& old = it->lineage;
      const bool same_env = (old.ablate == lin.ablate && old.tenant == lin.tenant);
      const bool is_prefix = same_env && old.ids.size() <= lin.ids.size() &&
                             lin.routes.Prefix(old.ids.size()) == old.routes &&
                             PrefixImages(lin.images, old.ids.size()) == old.images &&
                             std::equal(old.ids.begin(), old.ids.end(), lin.ids.begin());
      if (is_prefix) {
        dflash_snap_bytes_ -= it->snap.Bytes();
        it = dflash_snaps_.erase(it);
      } else {
        ++it;
      }
    }
    dflash_snap_bytes_ += snap.Bytes();
    dflash_snaps_.push_back({lin, std::move(snap)});
    while (dflash_snaps_.size() > 16 || dflash_snap_bytes_ > kMaxDFlashSnapTotalBytes) {
      dflash_snap_bytes_ -= dflash_snaps_.front().snap.Bytes();
      dflash_snaps_.pop_front();
    }
  }
  std::deque<DFlashSnapEntry> dflash_snaps_;
  size_t dflash_snap_bytes_ = 0;
  std::vector<Slot> slots_;
};
class NemoClaim {
 public:
  NemoClaim() {
    if (loaded_.test_and_set()) throw ffi::Failure(CRUCIBLE_E_BUSY,"free the loaded engine first");
#ifdef __HIPCC__
    if (!SetRuntimeMemoryDefaults()) {
      loaded_.clear();
      throw ffi::Failure(CRUCIBLE_E_CONFIG,"cannot set ROCm memory defaults");
    }
#endif
  }
  ~NemoClaim() { loaded_.clear(); }
  NemoClaim(const NemoClaim&) = delete;
  NemoClaim& operator=(const NemoClaim&) = delete;
 private:
  inline static std::atomic_flag loaded_{};
};

template<class Network> class NemoEngine final : public ffi::EngineBackend {
 public:
  explicit NemoEngine(const ffi::LoadConfig& cfg)
      : context_(AdmitContext(cfg.context,cfg.host_reserve_mib,cfg.vision,cfg.dflash_dir)),
        reserve_mib_(cfg.host_reserve_mib),
        draft_(cfg.dflash_dir.empty() ? cfg.mtp_window != 0 : false),
        constraints_(StartConstraintService([ckpt = cfg.checkpoint] {
          return LoadTekkenConstraintVocab(ckpt + "/tekken.json", kVocab, kEos, {kToolCalls, kArgs});
        })),
        network_(cfg.checkpoint,context_,cfg.vision,cfg.draft_overlay,cfg.draft_overlay_sha256) {
    if (!cfg.dflash_dir.empty()) {
      if (!cfg.draft_overlay.empty())
        throw ffi::Failure(CRUCIBLE_E_CONFIG,"NemoChonk: --dflash cannot be combined with --draft-overlay");
      network_.LoadDFlash(cfg.dflash_dir, cfg.dflash_tree);
    }
  }
  ffi::EngineInfo Info() const override {
    return {kVocab,context_,kPrefillGrid,2,72,kWidth,false,network_.AblateRequestMode(),
            network_.HasVision(),network_.HasRouterBias(),network_.RouteDumpEnabled(),
            network_.HasDFlash(),network_.DFlashMaxSpec()};
  }
  std::unique_ptr<ffi::SessionBackend> CreateSession(const ffi::SessionConfig& cfg) override {
    if (created_) throw ffi::Failure(CRUCIBLE_E_BUSY,"reload the engine before creating another session");
    if (cfg.cache_mib < 0 || cfg.cache_mib > kServeMaxCacheMib)
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"invalid conversation cache budget");
    if (cfg.slots<1 || cfg.slots>kMaxSlots ||
        (!cfg.slot_contexts.empty() && cfg.slot_contexts.size()!=size_t(cfg.slots)))
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk needs one to sixteen slots");
    const int cap = cfg.slot_contexts.empty() ? context_ : cfg.slot_contexts[0];
    if (cap<1 || cap>context_ || !std::all_of(cfg.slot_contexts.begin(),cfg.slot_contexts.end(),
                                             [cap](int n) { return n==cap; }))
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"invalid or unequal session capacities");
    NemoPagedOptions paged_opts;
    paged_opts.kv_pool_pages = cfg.kv_pool_pages;
    paged_opts.kv_pages_per_segment = cfg.kv_pages_per_segment;
    paged_opts.kv_min_segments = cfg.kv_min_segments;
    paged_opts.kv_max_segments = cfg.kv_max_segments;
    paged_opts.reserve_bytes = uint64_t(std::max(0, reserve_mib_)) << 20;
    paged_opts.idle_shrink_seconds = cfg.kv_idle_shrink_seconds;
    paged_opts.cold_max_idle_seconds = cfg.kv_cold_max_idle_seconds;
    paged_opts.state_dir = cfg.state_dir;
    paged_opts.state_disk_gib = cfg.state_disk_gib;
    paged_opts.state_disk_write_gib_per_day = cfg.state_disk_write_gib_per_day;
    paged_opts.state_disk_max_temp_c = cfg.state_disk_max_temp_c;
    paged_opts.state_disk_write_delay_ms = cfg.state_disk_write_delay_ms;
    paged_opts.prefill_checkpoint_interval = cfg.prefill_checkpoint_interval;
#ifdef __HIPCC__
    const auto need =
        AdditionalReservation(context_, cfg.slots, cfg.slot_resume && network_.NeedsRebase(), 0) +
        (network_.HasDFlash() ? NemoDFlashExtraSlotBytes(network_.DFlashKvBytesPerSlot(), cfg.slots) : 0ULL);
    size_t available=0, total=0;
    HIP_OK(hipMemGetInfo(&available,&total));
    const uint64_t host_avail = AvailableHostMemoryForStart().value_or(0);
    if (!FitsSession(need,cfg.cache_mib,host_avail,available,reserve_mib_))
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk needs more free memory for these slots and cache");
    if (paged_opts.kv_pool_pages == 0 && paged_opts.kv_pages_per_segment == 0) {
      const uint64_t min_pages = KvPagePool::PagesForTokens(size_t(cap));
      const uint32_t min_ctx_segs = std::clamp<uint32_t>(
          uint32_t((min_pages + kKvDefaultPagesPerSegment - 1) / kKvDefaultPagesPerSegment),
          1u, kKvMaxSegments);
      const uint64_t reserve_bytes = uint64_t(std::max(0, reserve_mib_)) << 20;
      const uint64_t cache_bytes = uint64_t(std::max(0, cfg.cache_mib)) << 20;
      const uint64_t fixed_extra = need + cache_bytes + reserve_bytes;
      const uint64_t uma_avail = std::min<uint64_t>(host_avail, available);
      const uint64_t kv_avail = uma_avail > fixed_extra ? (uma_avail - fixed_extra) : 0;
      const uint64_t raw_pages = kv_avail / kNemoPageBudgetBytes;
      const uint64_t max_uma_pages = raw_pages > uint64_t(cfg.slots) ? (raw_pages - uint64_t(cfg.slots)) : 0;
      const uint64_t max_uma_segs = max_uma_pages / kKvDefaultPagesPerSegment;
      if (max_uma_pages < min_pages || max_uma_segs < uint64_t(min_ctx_segs)) {
        throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk unified KV pool needs more free UMA memory for this context");
      }
      // Phase 2C: Chunked dynamic GPU segments (1024 pages = 402.25 MiB each).
      // An explicit floor can exceed the non-fit target, but never the UMA limit.
      // M2: Always round up target_pages to full segments and guarantee max_segs >= min_ctx_segs.
      const uint64_t target_pages = cfg.fit
          ? std::min<uint64_t>(max_uma_pages, uint64_t(kKvMaxSegments) * kKvDefaultPagesPerSegment)
          : std::min<uint64_t>(std::max<uint64_t>(min_pages * uint64_t(std::max(cfg.slots, 2)),
                                                  min_pages + cache_bytes / kNemoPagePayloadBytes),
                               max_uma_pages);
      const uint32_t target_segs = uint32_t((target_pages + kKvDefaultPagesPerSegment - 1) / kKvDefaultPagesPerSegment);
      const uint32_t max_segs = std::clamp<uint32_t>(
          std::min<uint32_t>(std::max(target_segs, cfg.kv_min_segments),
                             uint32_t(std::min<uint64_t>(max_uma_segs, kKvMaxSegments))),
          min_ctx_segs, kKvMaxSegments);
      paged_opts.kv_pages_per_segment = kKvDefaultPagesPerSegment;
      paged_opts.kv_max_segments = max_segs;
      paged_opts.kv_min_segments = std::min(cfg.kv_min_segments ? cfg.kv_min_segments : 2u, max_segs);
    }
#endif
    auto session = std::make_unique<NemoSession>(
        network_,cap,draft_,cfg.cache_mib,cfg.slot_resume,cfg.slots,
        ServeConstraintFactory(constraints_,kThinkEnd,kThinkStart), std::move(paged_opts));
    created_ = true;
    return session;
  }
  int LogitRows() const override { return network_.LogitRows(); }
  void CopyLogits(int first, int rows, float* dst) override {
    for (int r=0; r<rows; ++r) {
      auto row = network_.Logits(first+r);
      std::copy(row.begin(),row.end(),dst+r*kVocab);
    }
  }
 private:
  static int AdmitContext(int context, [[maybe_unused]] int reserve_mib, [[maybe_unused]] bool vision,
                          [[maybe_unused]] const std::string& dflash_dir = {}) {
#ifdef __HIPCC__
    // Check the process claim first. A duplicate load must report BUSY even if memory is low.
    uint64_t need = Reservation(context, NumericsExact(), vision);
    if (!dflash_dir.empty()) {
      need += NemoDFlashReservationBytes(dflash_dir, 1);
    }
    if (!FitsNano(need,AvailableHostMemoryForStart().value_or(0),reserve_mib))
      throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk needs more free host memory for this context");
#endif
    return context;
  }
  NemoClaim claim_;  // Release only after all device buffers are free.
  bool created_ = false;
  int context_, reserve_mib_;
  bool draft_;
  std::shared_ptr<ConstraintService> constraints_;
  Network network_;
};
}  // namespace crucible::nemochonk
