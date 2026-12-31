// Host-testable unified dynamic paged KV pool controller for Qwen4 (qwen4_moe / qwen4_exp / qwen4_dense).
// Reuses Phase 2 core (KvPagePool, FifoAdmissionController, SpillBudget, KvPageSpillStore,
// HostPressureReader, NvmeThermalReader) with chunked dynamic GPU segments, O(1) GDN+PLE recurrent
// checkpoints, thermal-safe async SSD spill, mid-generation LIFO pause/resume, single-session
// pool_limit length ceiling, and exact schema_version: 1 KvPoolStatusJson telemetry.
#pragma once

#include "../gfx1151/limits.h"
#include "kv_page_pool.h"
#include "kv_pool_release.h"
#include "kv_spill_policy.h"
#include "sha256.h"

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
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace crucible {

// Abstract GPU/host slab backend consumed by QsaUnifiedKvController.
// Production GPU builds bind QsaUnifiedKvSlab; CPU tests bind MockQsaKvSlab.
class QsaKvSlabBackend {
 public:
  virtual ~QsaKvSlabBackend() = default;
  virtual void ConfigureDynamic(uint32_t pages_per_seg, uint32_t initial_segs, uint32_t max_segs, int max_slots) = 0;
  virtual bool TryAllocateKvSegment(uint32_t seg_id) = 0;
  virtual void FreeKvSegment(uint32_t seg_id) = 0;
  virtual void BindSlotPages(int slot, std::span<const int32_t> pool_page_ids, bool attach_overflow) = 0;
  virtual void CopyPageRows(int32_t dst_pool_pid, int dst_slot, int32_t src_pool_pid, int src_slot, int count) = 0;
  virtual void CopyFromOverflow(int32_t dst_pool_pid, int slot, int count) = 0;
  virtual void ExtractKvPage(int32_t pool_pid, uint8_t* dst_host) = 0;
  virtual void RestoreKvPage(int32_t pool_pid, const uint8_t* src_host) = 0;
  virtual bool SaveRecurrentCheckpoint(int slot, uint8_t* dst_host) = 0;
  // Returns true when SaveRecurrentCheckpointAtPos can fold unfolded speculative gpend rows into
  // the host checkpoint copy at `token_pos` without mutating live device state.
  virtual bool SupportsPendingCheckpointFold() const noexcept { return false; }
  // Saves the recurrent checkpoint at `token_pos`. Slabs without pending-row folding forward to
  // SaveRecurrentCheckpoint.
  virtual bool SaveRecurrentCheckpointAtPos(int slot, uint8_t* dst_host, size_t token_pos) {
    (void)token_pos;
    return SaveRecurrentCheckpoint(slot, dst_host);
  }
  // The state at `token_pos` that the slot's last launch copied at its cut (Engine::PagedCutCopies). The live state is
  // already past that row, so SaveRecurrentCheckpointAtPos cannot serve it. False: the slab holds no such copy.
  virtual bool SaveRecurrentCut(int /*slot*/, uint8_t* /*dst_host*/, size_t /*token_pos*/) { return false; }
  virtual void RestoreRecurrentCheckpoint(int slot, const uint8_t* src_host) = 0;
  // Copies every state outside the pages that a decode row of the slot reads: the recurrent state, the raw keys of the
  // open 4-row group and the token history. A page-boundary checkpoint has no raw keys, so it cannot serve a prompt end.
  // Returns false, with the target unchanged, when the source has rows that wait for replay.
  virtual bool CopyRecurrentState(int /*dst_slot*/, int /*src_slot*/) { return false; }
  virtual void Synchronize() = 0;
};

struct QsaKvPoolOptions {
  int max_slots = 1;
  uint32_t pages_per_segment = kQsaPagesPerSegment;
  uint32_t min_segments = 2;
  uint32_t max_segments = 16;
  uint64_t page_payload_bytes = kQwen4MoeFp16Bf16PageBytes;
  uint64_t page_budget_bytes = kQwen4MoeFp16Bf16PageBytes;
  uint64_t recurrent_checkpoint_bytes = 0;
  uint64_t cache_budget_bytes = uint64_t(2048) << 20;
  uint64_t reserve_bytes = uint64_t(8192) << 20;
  double idle_shrink_seconds = 45.0;
  double cold_max_idle_seconds = 0.0;
  std::string state_dir;
  int state_disk_gib = 64;
  int state_disk_write_gib_per_day = 300;
  int state_disk_max_temp_c = 0;
  int state_disk_write_delay_ms = 0;
  std::string runtime_identity_key;
};

struct QsaOpenResult {
  bool ok = false;
  bool busy = false;
  bool exceeds_pool = false;
  size_t matched_tokens = 0;
  uint64_t matched_checkpoint_id = 0;
  std::string error;
};

enum class QsaCommitOutcome : uint8_t {
  Ok = 0,
  SelfPaused = 1,
  SingleSessionCeiling = 2,
};

struct QsaPausedSlot {
  int slot = -1;
  uint64_t request_id = 0;
  uint64_t slot_generation = 0;
  std::string reason;
};

struct QsaCommitResult {
  QsaCommitOutcome outcome = QsaCommitOutcome::Ok;
  std::vector<QsaPausedSlot> paused_slots;
};

// Computes how many newly committed tokens landed in the dedicated overflow page when a decode
// or speculative verification step crosses a 64-token page boundary.
inline int QsaOverflowRowsToPromote(size_t prev_tokens, size_t committed_count) noexcept {
  if (committed_count == 0) return 0;
  const size_t prev_pages = KvPagePool::PagesForTokens(prev_tokens);
  const size_t new_tokens = prev_tokens + committed_count;
  const size_t new_pages = KvPagePool::PagesForTokens(new_tokens);
  if (new_pages <= prev_pages) return 0;
  const size_t boundary = prev_pages * size_t(kKvPageTokens);
  if (new_tokens <= boundary) return 0;
  const size_t spilled = new_tokens - boundary;
  return static_cast<int>(std::min<size_t>(spilled, kKvPageTokens));
}

class QsaUnifiedKvController {
  using Clock = std::chrono::steady_clock;

  // Which finished blocks of a slot other requests can use. Only a PD restore ends PdPendingPromote, and nothing ends
  // SharingStopped: the rows after the stop belong to another tenant.
  enum class SlotSharingPolicy : uint8_t { Auto, PdPendingPromote, SharingStopped, Bypass };

  static SlotSharingPolicy ParseSharing(std::string_view cache_control) noexcept {
    if (cache_control == "auto") return SlotSharingPolicy::Auto;
    if (cache_control == "refresh") return SlotSharingPolicy::PdPendingPromote;
    if (cache_control == "bypass") return SlotSharingPolicy::Bypass;
    return SlotSharingPolicy::SharingStopped;
  }

  struct SlotEntry {
    bool active = false;
    uint64_t request_id = 0;
    uint64_t slot_generation = 0;
    uint64_t pool_seq_id = 0;
    uint64_t bound_generation = 0;
    uint64_t admit_order = 0;
    StateTenant pool_tenant{};
    SlotSharingPolicy sharing = SlotSharingPolicy::Auto;
    bool decoded = false;  // a decode pass wrote rows, so the slot cannot be the source of a fork
    size_t prompt_tokens = 0;
    size_t generated_tokens = 0;
    size_t token_count = 0;
    size_t written_tokens = 0;
    size_t matched_tokens = 0;
    uint32_t spilled_pages = 0;
    uint64_t matched_ckpt_id = 0;
    size_t shared_start = 0;  // the page boundary at the end of the start that the client shares (0: none)
    Clock::time_point opened_at{};
  };

 public:
  QsaUnifiedKvController(QsaKvSlabBackend& slab, QsaKvPoolOptions opts)
      : slab_(slab),
        opts_(std::move(opts)),
        start_time_(Clock::now()),
        idle_shrink_seconds_(opts_.idle_shrink_seconds >= 0.0 ? opts_.idle_shrink_seconds : 45.0) {
    if (opts_.max_slots < 1 || opts_.max_slots > 16) {
      throw std::invalid_argument("QsaUnifiedKvController max_slots must be in [1,16]");
    }
    const uint32_t pps = std::clamp<uint32_t>(
        opts_.pages_per_segment > 0 ? opts_.pages_per_segment : kQsaPagesPerSegment, 1u, kQsaPagesPerSegment);
    const uint32_t max_s = std::clamp<uint32_t>(opts_.max_segments > 0 ? opts_.max_segments : 1u, 1u, kQsaMaxSegments);
    const uint32_t min_s = std::clamp<uint32_t>(
        opts_.min_segments > 0 ? opts_.min_segments : std::min<uint32_t>(2u, max_s), 1u, max_s);

    slab_.ConfigureDynamic(pps, min_s, max_s, opts_.max_slots);

    KvPagePoolConfig pcfg;
    pcfg.cold_max_idle_seconds = opts_.cold_max_idle_seconds;
    pcfg.pages_per_segment = pps;
    pcfg.min_segments = min_s;
    pcfg.initial_segments = min_s;
    pcfg.max_segments = max_s;
    pcfg.total_pages = min_s * pps;
    pcfg.page_bytes = opts_.page_payload_bytes;
    pcfg.max_active_sequences = static_cast<uint32_t>(opts_.max_slots);
    pcfg.spill.daily_write_cap_bytes = DailyWriteBytes(opts_.state_disk_write_gib_per_day);
    pcfg.spill.max_rate_bytes_per_sec = uint64_t(512) << 20;
    pcfg.spill.burst_bytes = uint64_t(1024) << 20;
    pcfg.spill.max_pending_pages = 128;
    pcfg.spill.max_pending_bytes = uint64_t(512) << 20;
    // Preserve capacity for multiple 145 MiB Flash-Next checkpoints during segment retirement.
    pcfg.spill.max_pending_aux_bytes = uint64_t(512) << 20;
    pcfg.spill.thermal_gate_enabled = opts_.state_disk_max_temp_c > 0;
    pcfg.spill.max_nvme_temp_c = opts_.state_disk_max_temp_c;

    kv_pool_ = std::make_unique<KvPagePool>(pcfg);
    kv_pool_->SetCheckpointRetention([this](uint64_t id) {
      using Retention = KvPagePool::CheckpointRetention;
      const auto it = ckpt_store_.find(id);
      if (it == ckpt_store_.end()) return Retention::Missing;
      // Count distinct live starts, not hits. Reuse one floor across all leaves in the eviction walk.
      if (!it->second.shared_use) return Retention::Resident;
      if (!page_reserve_floor_) page_reserve_floor_ = SharedReserveFloor(slots_.size());
      return it->second.shared_use >= page_reserve_floor_ ? Retention::Shared : Retention::Resident;
    });
    admission_ = std::make_unique<FifoAdmissionController>(*kv_pool_);
    NotePoolBytes();
    // GPU counters refresh on a background thread, never on the decode thread.
    pressure_.StartGpuSampler();
    slots_.resize(static_cast<size_t>(opts_.max_slots));

    if (!opts_.state_dir.empty()) {
      nemochonk::SpillStoreConfig scfg;
      scfg.state_dir = opts_.state_dir;
      scfg.max_disk_bytes = uint64_t(std::max(1, opts_.state_disk_gib)) << 30;
      scfg.write_delay_ms = static_cast<uint32_t>(std::max(0, opts_.state_disk_write_delay_ms));
      scfg.page_payload_bytes = static_cast<size_t>(opts_.page_payload_bytes);
      scfg.runtime_identity = nemochonk::KvPageSpillStore::ComputeRuntimeIdentity(opts_.runtime_identity_key);
      spill_store_ = nemochonk::KvPageSpillStore::Open(std::move(scfg));
      if (spill_store_ && pcfg.spill.thermal_gate_enabled) {
        thermal_.Configure(spill_store_->PageDirectory());
        thermal_.StartSampler();
      }
      if (spill_store_) {
        const PoolClock init_clk = NowClock();
        kv_pool_->RestoreDailyWrittenBytes(init_clk.day_id, spill_store_->ReadDailyLedger(init_clk.day_id));
      }
    }
  }

  ~QsaUnifiedKvController() {
    // BatchedServe::Finish runs the bounded sweep. Do not start a second sweep on destruction.
    if (spill_store_) {
      spill_store_->Flush();
      DrainSpillCompletions();
    }
  }

  const KvPagePool& Pool() const noexcept { return *kv_pool_; }
  KvPagePool& Pool() noexcept { return *kv_pool_; }
  const FifoAdmissionController& Admission() const noexcept { return *admission_; }
  nemochonk::KvPageSpillStore* SpillStore() noexcept { return spill_store_.get(); }

  void SetNvmeTempOverrideForTest(std::optional<double> temp_c) { thermal_.SetOverride(temp_c); }
  nemochonk::NvmeThermalReader& ThermalReaderForTest() noexcept { return thermal_; }
  void SetHostPressureOverrideForTest(std::optional<nemochonk::HostPressureSample> sample) {
    pressure_.SetOverrideForTest(sample);
  }
  void SetHostPressureProbeForTest(std::function<nemochonk::HostPressureSample()> hook) {
    pressure_.SetProbeHookForTest(std::move(hook));
  }
  void SetIdleShrinkSecondsForTest(double seconds) { idle_shrink_seconds_ = seconds; }
  void AdvanceTimeForTest(std::chrono::seconds delta) { start_time_ -= delta; }
  size_t CheckpointLruSizeForTest() const noexcept { return ckpt_lru_.size(); }
  size_t CheckpointStoreSizeForTest() const noexcept { return ckpt_store_.size(); }
  // Each checkpoint has one place in the order, and a link only to a stored checkpoint of an earlier block.
  bool CheckpointOrderSoundForTest() const {
    return ckpt_lru_.size() == ckpt_store_.size() &&
           std::all_of(ckpt_store_.begin(), ckpt_store_.end(), [&](const auto& item) {
             const auto before = ckpt_store_.find(item.second.before);
             return *item.second.lru_it == item.first &&
                    (item.second.before == 0 ||
                     (before != ckpt_store_.end() && before->second.token_pos < item.second.token_pos));
           });
  }

  // Each stored checkpoint, and the one that it links to or 0.
  std::unordered_map<uint64_t, uint64_t> CheckpointLinksForTest() const {
    std::unordered_map<uint64_t, uint64_t> links;
    for (const auto& [cid, entry] : ckpt_store_) links.emplace(cid, entry.before);
    return links;
  }

  bool ShrinkTailSegmentNow(bool allow_spill_cold) { return ExecuteShrinkTailSegment(allow_spill_cold); }

  void TickMaintenance() {
    NotePoolBytes();
    DrainSpillCompletions();
    EnqueueProvenWriteThroughs();
    MaybeContractSegments();
  }

  std::vector<int32_t> SlotPages(int slot) const {
    const auto& s = slots_.at(size_t(slot));
    if (!s.active) return {};
    const auto view = kv_pool_->GetPageTableView(s.pool_seq_id);
    if (!view.page_ids || view.num_pages <= 0) return {};
    return std::vector<int32_t>(view.page_ids, view.page_ids + view.num_pages);
  }

  bool SlotActive(int slot) const noexcept {
    return slot >= 0 && size_t(slot) < slots_.size() && slots_[size_t(slot)].active;
  }

  // Single-threaded engine-loop page I/O for PD export/import (default HIP stream only).
  size_t PagePayloadBytes() const noexcept { return static_cast<size_t>(opts_.page_payload_bytes); }
  void ExtractPage(int32_t pool_pid, uint8_t* dst_host) { slab_.ExtractKvPage(pool_pid, dst_host); }
  void RestorePage(int32_t pool_pid, const uint8_t* src_host) { slab_.RestoreKvPage(pool_pid, src_host); }
  void Synchronize() { slab_.Synchronize(); }

  // Opens a request on `slot`, sharing any cached 64-token prefix pages that have a stored O(1)
  // recurrent checkpoint, expanding GPU segments on demand, and binding the slot page table. The caller then resets the
  // slot and loads the matched checkpoint with RestoreSlotRecurrentCheckpoint. `shared_start` is the page boundary where
  // the start ends that the client shares between conversations (PagedSharedStart, 0: none): see MarkSharedStart.
  QsaOpenResult OpenRequest(uint64_t request_id, int slot, uint64_t slot_generation,
                            const StateTenant& effective_tenant, std::span<const int32_t> prompt_tokens,
                            std::span<const ImageSpanDesc> images, std::string_view cache_control,
                            size_t max_safe_match_tokens = std::numeric_limits<size_t>::max(),
                            size_t shared_start = 0, PrefixUse use = PrefixUse::Prompt) {
    QsaOpenResult res;
    if (slot < 0 || size_t(slot) >= slots_.size() || prompt_tokens.empty()) {
      res.error = "invalid slot or empty prompt";
      return res;
    }
    if (slots_[size_t(slot)].active) {
      res.error = "KV slot already active";
      return res;
    }
    DrainSpillCompletions();

    const SlotSharingPolicy sharing = ParseSharing(cache_control);
    StateTenant pool_tenant = effective_tenant;
    if (sharing == SlotSharingPolicy::Bypass) {
      pool_tenant = EphemeralBypassTenant(++bypass_nonce_);
    }

    // Check hard capacity and FIFO queue gate BEFORE touching SSD spill tier (Phase 2B M3).
    if (KvPagePool::PagesForTokens(prompt_tokens.size()) > kv_pool_->MaxTotalPages()) {
      res.exceeds_pool = true;
      res.error = "request exceeds unified KV pool capacity";
      return res;
    }
    if (admission_->QueueSize() > 0 || kv_pool_->ActiveSequenceCount() >= kv_pool_->MaxActiveSequences()) {
      res.busy = true;
      res.error = "kv_pool_busy: unified KV pool active pages full";
      return res;
    }

    // A peer may have published a deeper cut than this image prompt can use. Keep the final
    // launch on bulk kernels for both RAM and disk hits, just as PagedPrefillCut does on a miss.
    if (!images.empty()) {
      const size_t reserve = size_t(kMaxRows) + 1;
      max_safe_match_tokens = std::min(max_safe_match_tokens, prompt_tokens.size() - std::min(prompt_tokens.size(), reserve));
    }
    size_t matched_tokens = 0;
    uint64_t best_ckpt_id = 0;
    const auto plan_open = [&] {
      if (sharing == SlotSharingPolicy::Auto) {
        const auto counts = kv_pool_->Counts();
        if (spill_store_ && (counts.free_pages || counts.cold_cached_pages || kv_pool_->CanExpandSegment()))
          ReloadSpilledPrefixPages(pool_tenant, prompt_tokens, images, max_safe_match_tokens);
        matched_tokens = FindPrefixCheckpointMatch(pool_tenant, prompt_tokens, images, max_safe_match_tokens, best_ckpt_id);
      }
      return kv_pool_->PlanPrefix(pool_tenant, prompt_tokens, images, matched_tokens);
    };
    PrefixPlan plan = plan_open();
    NotePoolBytes();
    if (!kv_pool_->CanAdmitPlan(plan) || NeedsLowWaterExpand(plan.new_pages_needed, plan.cold_matched_pages)) {
      EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
      plan = kv_pool_->PlanPrefix(pool_tenant, prompt_tokens, images, matched_tokens);
    }
    if (spill_store_ && WaitForAdmissionSpills(*kv_pool_, *spill_store_, plan, [this] { DrainSpillCompletions(); })) {
      plan = plan_open();
      if (!kv_pool_->CanAdmitPlan(plan) || NeedsLowWaterExpand(plan.new_pages_needed, plan.cold_matched_pages)) {
        EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
        plan = plan_open();
      }
    }
    if (!kv_pool_->CanAdmitPlan(plan)) {
      res.busy = true;
      res.error = "kv_pool_busy: unified KV pool active pages full";
      return res;
    }

    const uint64_t next_seq_id = ++seq_nonce_;
    const uint64_t next_admit = ++admit_seq_;
    const bool opened = kv_pool_->OpenSequence(next_seq_id, pool_tenant, prompt_tokens, images, NowClock(), next_admit,
                                               nullptr, matched_tokens, /*canonicalize_unmatched=*/false, {}, use);
    ReclaimEvictedCheckpoints();
    if (!opened) {
      res.busy = true;
      res.error = "kv_pool_busy: unified KV pool active pages full";
      return res;
    }

    auto& entry = slots_[size_t(slot)];
    entry = SlotEntry{};
    entry.active = true;
    entry.request_id = request_id;
    entry.slot_generation = slot_generation;
    entry.pool_seq_id = next_seq_id;
    entry.admit_order = next_admit;
    entry.pool_tenant = pool_tenant;
    entry.sharing = sharing;
    entry.prompt_tokens = prompt_tokens.size();
    entry.token_count = prompt_tokens.size();
    entry.written_tokens = entry.matched_tokens = matched_tokens;
    entry.opened_at = Clock::now();
    entry.matched_ckpt_id = best_ckpt_id;
    entry.shared_start = shared_start;

    try {
      PrepareSlotForDecode(slot);
      if (best_ckpt_id != 0) TouchCheckpoint(best_ckpt_id);
      MarkSharedStart(entry);
    } catch (...) {
      // The caller takes ownership only after OpenRequest returns. Keep the verified
      // prefix, but drop this lease and its uninitialized private pages and binding.
      entry = SlotEntry{};
      kv_pool_->ReleaseSequence(next_seq_id, /*keep_in_cache=*/true);
      ReclaimEvictedCheckpoints();
      slab_.BindSlotPages(slot, {}, /*attach_overflow=*/false);
      throw;
    }

    // Decode commands skip TickMaintenance, so open and commit must restart the idle timer, as in
    // NemoChonk and GLM; otherwise a busy pool looks idle and shrinks after the next release.
    TouchHighUsageIfNeeded();
    res.ok = true;
    res.matched_tokens = matched_tokens;
    res.matched_checkpoint_id = best_ckpt_id;
    return res;
  }

  // Opens `request_id` on the free slot `dst_slot` at the prompt end of `src_slot`: the slots share every full page, and
  // the new slot gets its own copy of the open tail page and of the recurrent state. The caller has checked that the
  // two prompts are equal. Returns false with nothing changed when the source has decoded, has private blocks or uses
  // no shared cache, or when the pool has no page or lease for it; the caller then opens the request as any other.
  bool ForkSlot(uint64_t request_id, int src_slot, int dst_slot, uint64_t slot_generation) {
    if (!CanForkSlot(src_slot, dst_slot)) return false;
    const SlotEntry src = slots_[size_t(src_slot)];
    DrainSpillCompletions();
    const bool open_tail = src.token_count % kKvPageTokens != 0;
    if (open_tail && (kv_pool_->AllocatableFreePages() == 0 || NeedsLowWaterExpand(1, 0))) EnsurePagesOrExpand(1, 0);
    // Each refusal comes before the fork, because the fork marks the shared prefix as proven.
    if (open_tail && kv_pool_->AllocatableFreePages() == 0 && kv_pool_->Counts().cold_cached_pages == 0) return false;
    if (!slab_.CopyRecurrentState(dst_slot, src_slot)) return false;

    const uint64_t seq_id = ++seq_nonce_;
    const uint64_t admit = ++admit_seq_;
    if (!kv_pool_->ForkSequence(src.pool_seq_id, seq_id, admit)) return false;
    auto& entry = slots_[size_t(dst_slot)];
    const auto undo = [&] {
      entry = SlotEntry{};
      kv_pool_->ReleaseSequence(seq_id, /*keep_in_cache=*/true);
      ReclaimEvictedCheckpoints();
      slab_.BindSlotPages(dst_slot, {}, /*attach_overflow=*/false);
    };
    try {
      // Decode rows reach the bound tail before the pool commits them, so the tail must be private before any step.
      const TailPrivateResult tail = kv_pool_->MakeTailPrivate(seq_id, NowClock());
      ReclaimEvictedCheckpoints();
      if (!tail.ok) {
        undo();
        return false;
      }
      if (tail.cow_copy) {
        slab_.CopyPageRows(tail.cow_copy->dst_page_id, 0, tail.cow_copy->src_page_id, 0,
                           static_cast<int>(tail.cow_copy->partial_len));
      }
      entry = src;
      entry.request_id = request_id;
      entry.slot_generation = slot_generation;
      entry.pool_seq_id = seq_id;
      entry.bound_generation = 0;
      entry.admit_order = admit;
      entry.spilled_pages = 0;
      entry.matched_ckpt_id = entry.matched_tokens = 0;
      entry.opened_at = Clock::now();
      PrepareSlotForDecode(dst_slot);
    } catch (...) {
      undo();
      throw;
    }
    TouchHighUsageIfNeeded();
    return true;
  }

  // Requests that wait in the queue came first, so a fork does not pass them.
  bool CanForkSlot(int src_slot, int dst_slot) const {
    if (!SlotActive(src_slot) || dst_slot < 0 || size_t(dst_slot) >= slots_.size() || SlotActive(dst_slot)) return false;
    const SlotEntry& src = slots_[size_t(src_slot)];
    return !src.decoded && src.written_tokens == src.token_count && src.sharing == SlotSharingPolicy::Auto &&
           admission_->QueueSize() == 0 && kv_pool_->ActiveSequenceCount() < kv_pool_->MaxActiveSequences();
  }

  // Loads the recurrent checkpoint that the open matched, after the caller reset the slot. The matched pages give wrong
  // output without it, so a checkpoint that the slot can no longer use is an error and not a miss.
  void RestoreSlotRecurrentCheckpoint(int slot) {
    const auto& entry = slots_.at(size_t(slot));
    if (!entry.active || entry.matched_ckpt_id == 0) return;
    const auto it = ckpt_store_.find(entry.matched_ckpt_id);
    if (it == ckpt_store_.end() || entry.written_tokens != entry.matched_tokens)
      throw std::logic_error("the slot has lost its matched recurrent checkpoint");
    slab_.RestoreRecurrentCheckpoint(slot, it->second.data.data());
    TouchCheckpoint(entry.matched_ckpt_id);
  }

  size_t SlotTokenCount(int slot) const noexcept {
    if (slot < 0 || size_t(slot) >= slots_.size()) return 0;
    return slots_[size_t(slot)].token_count;
  }

  bool SupportsPendingCheckpointFold() const noexcept { return slab_.SupportsPendingCheckpointFold(); }

  uint32_t PagesNeededForSlotAppend(int slot, size_t tokens) const noexcept {
    if (!SlotActive(slot)) return std::numeric_limits<uint32_t>::max();
    return kv_pool_->PagesNeededToAppend(slots_[size_t(slot)].pool_seq_id, tokens)
        .value_or(std::numeric_limits<uint32_t>::max());
  }

  // Non-evicting admission check for PD receive tickets before claiming the single-use ticket.
  QsaOpenResult CanAdmitRequest(int slot, size_t prompt_tokens) {
    QsaOpenResult res;
    if (slot < 0 || size_t(slot) >= slots_.size() || prompt_tokens == 0) {
      res.error = "invalid slot or empty prompt";
      return res;
    }
    if (slots_[size_t(slot)].active) {
      res.error = "KV slot already active";
      return res;
    }
    DrainSpillCompletions();
    const size_t pages_needed = KvPagePool::PagesForTokens(prompt_tokens);
    if (pages_needed > kv_pool_->MaxTotalPages()) {
      res.exceeds_pool = true;
      res.error = "request exceeds unified KV pool capacity";
      return res;
    }
    if (admission_->QueueSize() > 0 || kv_pool_->ActiveSequenceCount() >= kv_pool_->MaxActiveSequences()) {
      res.busy = true;
      res.error = "kv_pool_busy: unified KV pool active pages full";
      return res;
    }
    PrefixPlan plan;
    plan.new_pages_needed = pages_needed;
    if (!kv_pool_->CanAdmitPlan(plan)) {
      EnsurePagesOrExpand(plan.new_pages_needed, 0);
    }
    if (spill_store_ && WaitForAdmissionSpills(*kv_pool_, *spill_store_, plan, [this] { DrainSpillCompletions(); })) {
      if (!kv_pool_->CanAdmitPlan(plan)) {
        EnsurePagesOrExpand(plan.new_pages_needed, 0);
      }
    }
    if (!kv_pool_->CanAdmitPlan(plan)) {
      res.busy = true;
      res.error = "kv_pool_busy: unified KV pool active pages full";
      return res;
    }
    res.ok = true;
    return res;
  }

  // Promotes a PD-restored slot (which was opened with cache_control="refresh" for the PD ticket)
  // to Auto so CanonicalizeCompleted and subsequent decode turns seed cross-turn decoder prefix reuse.
  void PromotePdRestoredSlot(int slot) {
    auto& entry = slots_.at(size_t(slot));
    if (entry.active && entry.sharing == SlotSharingPolicy::PdPendingPromote) entry.sharing = SlotSharingPolicy::Auto;
  }

  // The later rows of the slot do not belong to its tenant. Its finished blocks stay shared; no later block becomes so.
  void StopSharing(int slot) {
    auto& entry = slots_.at(size_t(slot));
    if (entry.active && entry.sharing != SlotSharingPolicy::Bypass) entry.sharing = SlotSharingPolicy::SharingStopped;
  }

  // Canonicalizes completed 64-token blocks after prefill writes finish into private pages (Phase 2B C3).
  void CanonicalizeCompleted(int slot, size_t written_tokens) {
    auto& entry = slots_.at(size_t(slot));
    if (entry.active && ShareWrittenBlocks(entry, written_tokens)) PrepareSlotForDecode(slot);
  }

  // Saves the O(1) recurrent (GDN + PLE) checkpoint at a completed 64-token page boundary and attaches
  // it to that prefix-tree node so future turns or sibling streams can resume zero-copy. With `from_cut` the boundary
  // is the cut of the slot's last launch, which ran past it (SaveRecurrentCut).
  void SaveRecurrentCheckpointAt(int slot, size_t token_pos, bool from_cut = false) {
    auto& entry = slots_.at(size_t(slot));
    if (!entry.active || entry.sharing != SlotSharingPolicy::Auto || opts_.recurrent_checkpoint_bytes == 0) return;
    if (token_pos < kKvPageTokens || (token_pos % kKvPageTokens) != 0) return;
    const size_t block_idx = (token_pos / kKvPageTokens) - 1;
    // The save writes every byte, so it can use the buffer of an evicted checkpoint. A new buffer of 95 MB costs its
    // zero fill and page faults, about 45 ms, inside a decode step.
    std::vector<uint8_t> payload = std::exchange(spare_ckpt_, {});
    payload.resize(static_cast<size_t>(opts_.recurrent_checkpoint_bytes));
    if (!(from_cut ? slab_.SaveRecurrentCut(slot, payload.data(), token_pos)
                   : slab_.SaveRecurrentCheckpointAtPos(slot, payload.data(), token_pos))) {
      spare_ckpt_ = std::move(payload);
      return;
    }
    // Recomputing the last prompt block replaces its state, not its host cache charge.
    const auto existing = kv_pool_->GetGdpCheckpoint(entry.pool_seq_id, block_idx);
    const uint64_t cid = existing ? existing->checkpoint_id : ++next_ckpt_id_;
    if (kv_pool_->AttachGdpCheckpoint(entry.pool_seq_id, block_idx, cid, opts_.recurrent_checkpoint_bytes)) {
      StoreCheckpointPayload(cid, std::move(payload), token_pos, kv_pool_->SequenceBlockNode(entry.pool_seq_id, block_idx),
                             /*shared_start=*/token_pos == entry.shared_start);
    }
  }

  // All active bindings include the slot's fixed overflow page. Release and
  // preemption detach it and reset the generation, even on slot reuse.
  void PrepareSlotForDecode(int slot) {
    auto& entry = slots_.at(size_t(slot));
    if (entry.active) BindIfChanged(slot, entry, kv_pool_->GetPageTableView(entry.pool_seq_id));
  }

  // Commits newly accepted decode/verify tokens on `slot`. Promotes rows from the dedicated overflow
  // page when crossing a 64-token boundary, expands GPU segments on demand, pauses newer active
  // peers LIFO if the pool hits its hard ceiling, or returns SingleSessionCeiling when a lone active
  // sequence cannot grow further.
  QsaCommitResult CommitDecodeTokens(int slot, std::span<const int32_t> committed_tokens,
                                     bool allow_preempt = true) {
    return Grow(slot, committed_tokens, allow_preempt, /*written=*/true);
  }

  // Adds prompt tokens to a live slot. Their rows run later, so no block becomes shared before CanonicalizeCompleted
  // sees its rows. A full pool returns false: the slot and its peers stay as they were.
  bool ExtendPrompt(int slot, std::span<const int32_t> tokens) {
    const bool ceiling = pressure_ceiling_;
    if (!SlotActive(slot) || tokens.empty()) return false;
    if (Grow(slot, tokens, /*allow_preempt=*/false, /*written=*/false).outcome == QsaCommitOutcome::Ok) {
      MarkSharedStart(slots_[size_t(slot)]);
      return true;
    }
    pressure_ceiling_ = ceiling;
    return false;
  }

 private:
  // Returns true when the page table of the slot changed, so a slot that stays open needs a new binding.
  bool ShareWrittenBlocks(SlotEntry& entry, size_t written_tokens) {
    entry.written_tokens = std::max(entry.written_tokens, std::min(written_tokens, entry.token_count));
    const size_t done_blocks = entry.written_tokens / kKvPageTokens;
    return entry.sharing == SlotSharingPolicy::Auto && done_blocks > 0 &&
           kv_pool_->CanonicalizeCompletedBlocks(entry.pool_seq_id, done_blocks) > 0;
  }

  QsaCommitResult Grow(int slot, std::span<const int32_t> committed_tokens, bool allow_preempt, bool written) {
    QsaCommitResult out;
    auto& entry = slots_.at(size_t(slot));
    if (!entry.active || committed_tokens.empty()) return out;

    const size_t prev_tokens = entry.token_count;
    const size_t final_pages = KvPagePool::PagesForTokens(prev_tokens + committed_tokens.size());
    const uint32_t need = kv_pool_->PagesNeededToAppend(entry.pool_seq_id, committed_tokens.size()).value_or(0);
    if (need > 0) {
      DrainSpillCompletions();
      if (uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(kv_pool_->Counts().cold_cached_pages) <
              uint64_t(need) ||
          NeedsLowWaterExpand(need, 0)) {
        EnsurePagesOrExpand(need, 0);
      }
      if (uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(kv_pool_->Counts().cold_cached_pages) <
              uint64_t(need) &&
          spill_store_ && kv_pool_->Counts().spilling_pages > 0) {
        spill_store_->Flush();
        DrainSpillCompletions();
        EnsurePagesOrExpand(need, 0);
      }

      while (uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(kv_pool_->Counts().cold_cached_pages) <
             uint64_t(need)) {
        if (!allow_preempt) {
          pressure_ceiling_ = true;
          out.outcome = QsaCommitOutcome::SingleSessionCeiling;
          return out;
        }
        // Pick newest active slot (strict LIFO by highest admit_order).
        int victim_slot = -1;
        uint64_t max_order = 0;
        size_t active_cnt = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
          if (!slots_[i].active) continue;
          ++active_cnt;
          if (slots_[i].admit_order >= max_order) {
            max_order = slots_[i].admit_order;
            victim_slot = static_cast<int>(i);
          }
        }
        // A slot that outgrew the pool at its full size ends here with finish_reason="length" (pool_limit=true), and no
        // peer pauses for it. While the pool can still grow later, a pause keeps the request.
        const bool self = victim_slot == slot;
        if (victim_slot < 0 || (self && active_cnt <= 1) || final_pages > kv_pool_->MaxTotalPages()) {
          pressure_ceiling_ = true;
          out.outcome = QsaCommitOutcome::SingleSessionCeiling;
          return out;
        }
        out.paused_slots.push_back(PauseSlotLifoInternal(victim_slot));
        if (self) {
          // Self-pause LIFO so older active sequence(s) can finish!
          out.outcome = QsaCommitOutcome::SelfPaused;
          return out;
        }
      }
    }

    const int overflow_rows = QsaOverflowRowsToPromote(prev_tokens, committed_tokens.size());
    // Overflow rows must reach a private page before deduplication can replace it with a shared page.
    const auto try_append = [&]() {
      const auto res = kv_pool_->AppendTokens(entry.pool_seq_id, committed_tokens, NowClock(), /*canonicalize_completed=*/false);
      ReclaimEvictedCheckpoints();
      return res;
    };
    GrowResult gr = try_append();
    if (gr.status != GrowStatus::Ok && spill_store_ && kv_pool_->Counts().spilling_pages > 0) {
      spill_store_->Flush();
      DrainSpillCompletions();
      if (need > 0) EnsurePagesOrExpand(need, 0);
      gr = try_append();
    }
    if (gr.status != GrowStatus::Ok) {
      pressure_ceiling_ = true;
      out.outcome = QsaCommitOutcome::SingleSessionCeiling;
      return out;
    }

    if (gr.cow_copy.has_value()) {
      slab_.CopyPageRows(gr.cow_copy->dst_page_id, 0, gr.cow_copy->src_page_id, 0,
                         static_cast<int>(gr.cow_copy->partial_len));
    }
    const auto pages_after = kv_pool_->GetPageTableView(entry.pool_seq_id);
    // Only a pass writes rows to the overflow page. The rows of an extended prompt have not run.
    if (written && overflow_rows > 0 && pages_after.num_pages > 0) {
      slab_.CopyFromOverflow(pages_after.page_ids[pages_after.num_pages - 1], slot, overflow_rows);
    }

    entry.token_count += committed_tokens.size();
    if (written) {
      entry.written_tokens = entry.token_count;
      entry.generated_tokens += committed_tokens.size();
      entry.decoded = true;
    } else {
      // The earlier output is a part of the longer prompt now.
      entry.prompt_tokens = entry.token_count;
      entry.generated_tokens = 0;
    }
    if (written && entry.sharing == SlotSharingPolicy::Auto && prev_tokens / kKvPageTokens != entry.token_count / kKvPageTokens)
      kv_pool_->CanonicalizeCompletedBlocks(entry.pool_seq_id, entry.token_count / kKvPageTokens);
    BindIfChanged(slot, entry, kv_pool_->GetPageTableView(entry.pool_seq_id));
    TouchHighUsageIfNeeded();
    return out;
  }

 public:
  // Returns active slot indices sorted in ascending admit_order (oldest first for strict LIFO).
  std::vector<int> ActiveSlotsByAdmitOrder(std::span<const int> candidate_slots) const {
    std::vector<int> out(candidate_slots.begin(), candidate_slots.end());
    std::sort(out.begin(), out.end(), [&](int a, int b) {
      return slots_.at(size_t(a)).admit_order < slots_.at(size_t(b)).admit_order;
    });
    return out;
  }

  void ReleaseSlot(int slot, size_t written_tokens, bool keep_in_cache) {
    auto& entry = slots_.at(size_t(slot));
    if (!entry.active) return;
    // The slot gives up its pages, so it gets no binding for the shared blocks: a failed upload would keep its lease.
    if (keep_in_cache) ShareWrittenBlocks(entry, written_tokens);
    kv_pool_->ReleaseSequence(entry.pool_seq_id, keep_in_cache && entry.sharing != SlotSharingPolicy::Bypass);
    ReclaimEvictedCheckpoints();
    entry = SlotEntry{};
    slab_.BindSlotPages(slot, {}, /*attach_overflow=*/false);
    pressure_ceiling_ = false;
    EnqueueProvenWriteThroughs();
    MaybeContractSegments();
  }

  // Enqueues eager async write-through for newly promoted (shared-prefix) ColdCached pages.
  // Pages remain ColdCached in RAM; SpillBudget (optional thermal gate and daily wear cap) is enforced.
  size_t EnqueueProvenWriteThroughs(size_t max_pages = 64) {
    if (!spill_store_) return 0;
    DrainSpillCompletions();
    const PoolClock clk = NowClock();
    return KvSpillWriter{*kv_pool_, *spill_store_, clk, slab_, ckpt_store_}.Proven(max_pages);
  }

  size_t SpillColdPages(size_t max_pages) {
    DrainSpillCompletions();
    size_t processed = 0;
    const bool allow_spill = (spill_store_ != nullptr);
    while (processed < max_pages && kv_pool_->ColdLeafCount() > 0) {
      const PoolClock clk = NowClock();
      const auto ev = kv_pool_->EvictOneColdLeaf(clk, allow_spill);
      if (!ev.evicted) break;
      ++processed;
      SpillEvictedPages(clk);
    }
    return processed;
  }

  void FlushSpills() {
    if (!spill_store_) return;
    FlushColdSpills(*kv_pool_, *spill_store_, /*include_probation=*/true,
                    [this](size_t n) { return EnqueueProvenWriteThroughs(n); },
                    [this] { DrainSpillCompletions(); });
  }

  size_t CachedBytes() const noexcept {
    const auto counts = kv_pool_->Counts();
    return size_t(counts.cold_cached_pages) * size_t(opts_.page_payload_bytes) +
           ckpt_store_.size() * size_t(opts_.recurrent_checkpoint_bytes);
  }

  // #297: releases tail segments on demand, down to target_segments or the segments that active pages need.
  std::string ReleaseSegmentsJson(uint32_t target_segments) {
    return ReleaseKvSegments(*kv_pool_, target_segments, uint64_t(kv_pool_->PagesPerSegment()) * opts_.page_payload_bytes,
                             [this] { return ExecuteShrinkTailSegment(/*allow_spill_cold=*/false); });
  }

  // Exact schema_version: 1 live telemetry snapshot matching GET /v1/crucible/kv-pool contract.
  // Contains ONLY numeric metrics and opaque request IDs (zero prompt text, paths, or tenant hashes).
  std::string KvPoolStatusJson() {
    DrainSpillCompletions();
    const auto counts = kv_pool_->Counts();
    const auto& stats = kv_pool_->Stats();
    const auto segs = kv_pool_->SegmentSnapshots();
    const auto [probation_pages, protected_pages] = kv_pool_->ColdTierPageCounts();
    const uint32_t active_shared = kv_pool_->ActiveSharedPageCount();
    const uint64_t dedup_saved = kv_pool_->DedupSavedTokens();
    const nemochonk::HostPressureSample ps = pressure_.Read();
    const double now_mono = ElapsedSeconds();
    const double epoch_s = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    const uint32_t pps = kv_pool_->PagesPerSegment();
    const uint64_t seg_bytes = uint64_t(pps) * opts_.page_payload_bytes;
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
      } else if (sb.Config().max_rate_bytes_per_sec == 0 || sb.AvailableTokens() < double(opts_.page_payload_bytes)) {
        spill_state = "throttled_rate";
      } else {
        spill_state = "idle";
      }
    }

    size_t active_streams = 0;
    for (const auto& s : slots_) if (s.active) ++active_streams;

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(4) << std::boolalpha;
    out << R"({"object":"crucible.kv_pool","schema_version":1,"supported":true,"timestamp_s":)"
        << std::setprecision(3) << epoch_s
        << R"(,"pages":{"page_tokens":)" << kKvPageTokens
        << R"(,"page_bytes":)" << opts_.page_budget_bytes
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
        << R"(,"reserve_bytes":)" << opts_.reserve_bytes
        << R"(,"pressure_state":")" << pstate << R"(")"
        << R"(,"psi_some_avg10":)";
    if (ps.psi_some_avg10.has_value() && std::isfinite(*ps.psi_some_avg10))
      out << std::setprecision(2) << *ps.psi_some_avg10;
    else out << "null";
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
        << R"(,"max_streams":)" << slots_.size()
        << R"(,"paused_count":0,"fifo_queue_depth":)" << admission_->QueueSize()
        << R"(,"items":[)";
    bool first_sess = true;
    for (const auto& s : slots_) {
      if (!s.active) continue;
      if (!first_sess) out << ',';
      first_sess = false;
      const auto br = kv_pool_->GetSequencePageBreakdown(s.pool_seq_id);
      const char* sstate = s.generated_tokens > 0 ? "decode" : "prefill";
      const double age_s = std::max(0.0, std::chrono::duration<double>(Clock::now() - s.opened_at).count());
      out << R"({"id":"req-)" << s.request_id << R"(","state":")" << sstate << R"(")"
          << R"(,"prompt_tokens":)" << s.prompt_tokens
          << R"(,"generated_tokens":)" << s.generated_tokens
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

 private:
  static StateTenant EphemeralBypassTenant(uint64_t nonce) {
    static constexpr char kTag[] = "crucible-qwen4-bypass-v1";
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
    sha.Update(reinterpret_cast<const uint8_t*>(&nonce), sizeof(nonce));
    return sha.Digest();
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

  void BindIfChanged(int slot, SlotEntry& entry, PageTableView view) {
    if (view.mapping_generation == 0) throw std::logic_error("active QSA slot has no page table");
    if (entry.bound_generation == view.mapping_generation) return;
    // A failed upload can leave a partial table. Retry even if the caller rolls back.
    entry.bound_generation = 0;
    slab_.BindSlotPages(slot, {view.page_ids, size_t(view.num_pages)}, /*attach_overflow=*/true);
    entry.bound_generation = view.mapping_generation;
  }

  QsaPausedSlot PauseSlotLifoInternal(int victim_slot) {
    auto& victim = slots_.at(size_t(victim_slot));
    QsaPausedSlot info{victim_slot, victim.request_id, victim.slot_generation, "kv_pool_lifo"};
    ShareWrittenBlocks(victim, victim.written_tokens);
    kv_pool_->ReleaseSequence(victim.pool_seq_id, /*keep_in_cache=*/victim.sharing != SlotSharingPolicy::Bypass);
    kv_pool_->RecordPreemption();
    ReclaimEvictedCheckpoints();
    victim = SlotEntry{};
    slab_.BindSlotPages(victim_slot, {}, /*attach_overflow=*/false);
    return info;
  }

  // Until its first own row, a slot can still load the checkpoint that its open matched.
  bool CheckpointInUse(uint64_t cid) const noexcept {
    return std::any_of(slots_.begin(), slots_.end(), [cid](const SlotEntry& s) {
      return s.active && s.matched_ckpt_id == cid && s.written_tokens == s.matched_tokens;
    });
  }

  // The stored checkpoint of a block, or 0. A block keeps the id of a checkpoint that left the store.
  uint64_t StoredCheckpointAt(uint32_t node) const {
    const auto meta = kv_pool_->GetNodeGdpCheckpoint(node);
    return meta && ckpt_store_.contains(meta->checkpoint_id) ? meta->checkpoint_id : 0;
  }

  // Puts a new checkpoint in its place in the prefix tree: it links to the nearest stored one before its block, and the
  // nearest stored ones after its block link to it. A tree path stays in one text and one tenant.
  void LinkCheckpoint(uint64_t cid, uint32_t node) {
    uint64_t before = 0;
    for (uint32_t at = kv_pool_->NodeParent(node); at != kInvalidTreeNode && !before; at = kv_pool_->NodeParent(at))
      before = StoredCheckpointAt(at);
    ckpt_store_.at(cid).before = before;
    std::vector<uint32_t> after{node};
    while (!after.empty()) {
      const auto children = kv_pool_->NodeChildren(after.back());
      after.pop_back();
      for (const uint32_t child : children) {
        if (const uint64_t later = StoredCheckpointAt(child)) ckpt_store_.at(later).before = cid;
        else after.push_back(child);
      }
    }
  }

  void TouchCheckpoint(uint64_t cid) {
    if (TouchCheckpointLru(ckpt_lru_, ckpt_store_, cid)) ckpt_store_.at(cid).last_use = ckpt_saves_;
  }

  uint64_t NextSharedUse() { page_reserve_floor_ = 0; return ++shared_uses_; }

  // The shared start counts as a text end and becomes the newest member of the reserve.
  void MarkSharedStart(const SlotEntry& entry) {
    if (entry.shared_start < kKvPageTokens || entry.shared_start > entry.written_tokens) return;
    const uint32_t node = kv_pool_->SequenceBlockNode(entry.pool_seq_id, entry.shared_start / kKvPageTokens - 1);
    if (node == kInvalidTreeNode) return;
    if (const uint64_t cid = StoredCheckpointAt(node)) ckpt_store_.at(cid).shared_use = NextSharedUse();
  }

  // Takes a checkpoint out of the store. The next checkpoint of the same text then saves its tokens too.
  std::vector<uint8_t> RemoveCheckpoint(uint64_t cid) {
    const auto it = ckpt_store_.find(cid);
    if (it == ckpt_store_.end()) return {};
    if (it->second.shared_use) page_reserve_floor_ = 0;
    for (auto& [id, other] : ckpt_store_)
      if (other.before == cid) other.before = it->second.before;
    ckpt_lru_.erase(it->second.lru_it);
    auto data = it->second.data.Recycle();
    ckpt_store_.erase(it);
    return data;
  }

  // Measures how far each checkpoint is from the nearest end of its text. An end is a checkpoint that no stored one
  // continues, or that two or more continue: then a client has gone back to it. The end of a shared start is one too:
  // the client goes back to it when it compacts the conversation or starts another one.
  void MeasureCheckpointEnds() {
    for (auto& [cid, entry] : ckpt_store_) entry.continued = entry.to_end = 0;
    for (auto& [cid, entry] : ckpt_store_)
      if (entry.before) ++ckpt_store_.at(entry.before).continued;
    for (const auto& [cid, end] : ckpt_store_) {
      if (!end.IsEnd()) continue;
      for (uint64_t at = end.before; at;) {
        CkptEntry& earlier = ckpt_store_.at(at);
        if (earlier.IsEnd()) break;
        earlier.to_end = end.token_pos - earlier.token_pos;
        at = earlier.before;
      }
    }
  }

  // The least shared_use in the reserve: the `reserve` most recently used shared starts stay whatever they cost. Their age
  // grows while a chat uses them, because its requests load later checkpoints, so the cost alone can drop them.
  uint64_t SharedReserveFloor(size_t reserve) {
    auto& uses = shared_scratch_;
    uses.clear();
    for (const auto& [cid, entry] : ckpt_store_)
      if (entry.shared_use) uses.push_back(entry.shared_use);
    if (uses.size() <= reserve) return 1;
    std::nth_element(uses.begin(), uses.begin() + ptrdiff_t(reserve), uses.end(), std::greater<>());
    return uses[reserve] + 1;
  }

  // The checkpoint that costs least to lose: the tokens that only it saves, divided by its age, the number of saves since
  // its last use. A client seldom goes back far before the end of its text, so kHalfCostTokens before it a checkpoint
  // costs half. A busy conversation thus gives up its own checkpoints, and an idle one keeps the last one that it has. On
  // a tie, the least recently used one goes. The reserve of shared starts goes only when nothing else can: the store must
  // not pass its cap for it. Returns 0 when all but `newest` are in use.
  uint64_t CheckpointToDrop(uint64_t newest, size_t reserve) {
    MeasureCheckpointEnds();
    const uint64_t victim = CheapestCheckpoint(newest, SharedReserveFloor(reserve));
    return victim ? victim : CheapestCheckpoint(newest, std::numeric_limits<uint64_t>::max());
  }

  uint64_t CheapestCheckpoint(uint64_t newest, uint64_t reserve_floor) const {
    uint64_t victim = 0;
    double least = 0.0;
    for (const uint64_t cid : ckpt_lru_) {
      if (cid == newest || CheckpointInUse(cid)) continue;
      const CkptEntry& entry = ckpt_store_.at(cid);
      if (entry.shared_use >= reserve_floor) continue;
      const size_t tokens = entry.token_pos - (entry.before ? ckpt_store_.at(entry.before).token_pos : 0);
      const double cost = double(tokens) * kHalfCostTokens / double(kHalfCostTokens + entry.to_end) /
                          double(ckpt_saves_ - entry.last_use + 1);
      if (victim && cost >= least) continue;
      victim = cid;
      least = cost;
    }
    return victim;
  }

  // The store passes its cap only while each older checkpoint is in use. The next save brings it back.
  void StoreCheckpointPayload(uint64_t cid, std::vector<uint8_t> payload, size_t token_pos, uint32_t node,
                              bool shared_start = false) {
    const size_t ckpt_bytes = std::max<size_t>(1, static_cast<size_t>(opts_.recurrent_checkpoint_bytes));
    const size_t cap = std::max<size_t>(4, static_cast<size_t>(opts_.cache_budget_bytes) / ckpt_bytes);
    const auto existing = ckpt_store_.find(cid);
    const bool adding = (existing == ckpt_store_.end());
    // Pre-allocate the LRU node and eviction scratch before mutating ckpt_store_ or ckpt_lru_ so
    // host std::bad_alloc never leaves a singular std::list iterator or dangling links.
    CheckpointPayload saved(std::move(payload));
    std::list<uint64_t> new_lru_node;
    if (adding) new_lru_node.push_back(cid);
    if (adding && shared_scratch_.capacity() <= ckpt_store_.size())
      shared_scratch_.reserve(2 * (ckpt_store_.size() + 1));
    CkptEntry* entry_ptr = nullptr;
    if (adding) {
      const auto [it, inserted] = ckpt_store_.try_emplace(cid);
      (void)inserted;
      entry_ptr = &it->second;
      ckpt_lru_.splice(ckpt_lru_.end(), new_lru_node);
      entry_ptr->lru_it = std::prev(ckpt_lru_.end());
      entry_ptr->token_pos = token_pos;
      try {
        LinkCheckpoint(cid, node);
      } catch (...) {
        (void)RemoveCheckpoint(cid);
        throw;
      }
    } else {
      entry_ptr = &existing->second;
      spare_ckpt_ = entry_ptr->data.Recycle();  // the same block again
      entry_ptr->token_pos = token_pos;
    }
    ++ckpt_saves_;
    CkptEntry& entry = *entry_ptr;
    entry.data = std::move(saved);
    if (shared_start) entry.shared_use = NextSharedUse();
    TouchCheckpoint(cid);
    while (ckpt_store_.size() > cap) {
      const uint64_t victim = CheckpointToDrop(cid, cap / 4);
      if (victim == 0) break;
      spare_ckpt_ = RemoveCheckpoint(victim);
    }
  }

  // Writes the pages that an eviction queued, then drops their checkpoints from the host. Both also happen when a write
  // fails: the pool gets back the pages that no completion will name.
  void SpillEvictedPages(PoolClock clock) {
    const auto enqueued = kv_pool_->DrainEnqueuedSpills();
    try {
      if (spill_store_) KvSpillWriter{*kv_pool_, *spill_store_, clock, slab_, ckpt_store_}.EvictedAll(enqueued);
    } catch (...) {
      ReclaimEvictedCheckpoints();
      throw;
    }
    ReclaimEvictedCheckpoints();
  }

  void ReclaimEvictedCheckpoints() {
    const auto evicted = kv_pool_->DrainEvictedGdpCheckpoints();
    for (const auto& meta : evicted) RemoveCheckpoint(meta.checkpoint_id);
  }

  size_t FindPrefixCheckpointMatch(const StateTenant& tenant, std::span<const int32_t> tokens,
                                   std::span<const ImageSpanDesc> images, size_t max_safe_match,
                                   uint64_t& out_ckpt_id) {
    out_ckpt_id = 0;
    if (tokens.size() <= 1 || max_safe_match == 0) return 0;
    const size_t bound = std::min(tokens.size() - 1, max_safe_match);
    const PrefixPlan plan = kv_pool_->PlanPrefix(tenant, tokens, images, bound);
    for (size_t b = plan.matched_nodes.size(); b-- > 0;) {
      const auto meta = kv_pool_->GetNodeGdpCheckpoint(plan.matched_nodes[b]);
      const size_t pos = (b + 1) * kKvPageTokens;
      bool straddles_image = false;
      for (const auto& img : images) {
        if (img.offset >= 0 && img.end > img.offset &&
            size_t(img.offset) < pos && pos < size_t(img.end)) {
          straddles_image = true;
          break;
        }
      }
      if (straddles_image || pos > bound) continue;
      if (meta && ckpt_store_.contains(meta->checkpoint_id)) {
        out_ckpt_id = meta->checkpoint_id;
      } else {
        // The host LRU can evict recurrent state while the page stays resident.
        if (!spill_store_ || !opts_.recurrent_checkpoint_bytes) continue;
        const auto image = ComputeBlockImageDigest(images, b * kKvPageTokens, kKvPageTokens);
        const PageKey key{tenant, plan.matched_hashes[b], image};
        std::vector<uint8_t> bytes;
        if (!spill_store_->TryReloadGdpCheckpoint(key, bytes, opts_.recurrent_checkpoint_bytes)) continue;
        const auto cid = ++next_ckpt_id_;
        if (!kv_pool_->AttachGdpCheckpointByKey(key, uint32_t(pos), cid, bytes.size())) continue;
        StoreCheckpointPayload(cid, std::move(bytes), pos, plan.matched_nodes[b]);
        out_ckpt_id = cid;
      }
      return pos;
    }
    return 0;
  }

  void ReloadSpilledPrefixPages(const StateTenant& tenant, std::span<const int32_t> tokens,
                                std::span<const ImageSpanDesc> imgs, size_t max_safe_match) {
    if (!spill_store_ || tokens.size() <= kKvPageTokens || max_safe_match < kKvPageTokens) return;
    const size_t bound = std::min(tokens.size() - 1, max_safe_match);
    const PrefixPlan plan = kv_pool_->PlanPrefix(tenant, tokens, imgs, bound);
    const auto keys = PlanSpilledPrefix(*spill_store_, plan, tenant, tokens.first(bound), imgs,
                                        [](const PageKey&, size_t) { return false; });
    if (keys.empty()) return;
    uint32_t parent_node = plan.matched_nodes.empty() ? kInvalidTreeNode : plan.matched_nodes.back();
    nemochonk::KvPageSpillStore::PageReload reload(*spill_store_, keys, static_cast<size_t>(opts_.page_payload_bytes));
    const PoolClock clk = NowClock();
    for (size_t i = 0; i < keys.size(); ++i) {
      const auto& key = keys[i];
      const auto blk = tokens.subspan((plan.matched_nodes.size() + i) * kKvPageTokens, kKvPageTokens);
      // Do not count the cold ancestors of this prefix as space for its next page.
      const uint32_t reload_matched = uint32_t(plan.cold_matched_pages + i);
      if (NeedsLowWaterExpand(1, reload_matched)) EnsurePagesOrExpand(1, reload_matched);
      const uint8_t* payload = reload.Next();
      if (!payload) break;
      const auto restore = [&](int32_t pid) {
        // Allocation already evicted the old leaf, even if the copy fails.
        ReclaimEvictedCheckpoints();
        slab_.RestoreKvPage(pid, payload);
      };
      if (!kv_pool_->RestoreColdPageAfter(parent_node, key, blk, clk, restore)) break;
    }
  }

  void TouchHighUsageIfNeeded() {
    if (!kv_pool_->WithinIdleShrinkCap()) last_high_usage_s_ = ElapsedSeconds();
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
                            opts_.page_payload_bytes);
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

  bool TryFinalizeRetiringSegment() {
    if (!kv_pool_->CanFinalizeRetiringSegment()) return false;
    const auto ret = kv_pool_->RetiringSegmentId();
    if (!ret.has_value()) return false;
    // Phase 2C H3: synchronize GPU BEFORE unbinding/freeing retired segment. The pool drops the segment last: after a
    // failed free both sides still have it, and the next call tries again.
    slab_.Synchronize();
    slab_.FreeKvSegment(*ret);
    if (!kv_pool_->FinalizeShrinkTailSegment(*ret)) throw std::logic_error("retired QSA segment still has pages");
    pressure_.Invalidate();
    NotePoolBytes();
    pressure_ceiling_ = false;
    expand_backoff_until_s_ = -1e9;
    last_shrink_s_ = ElapsedSeconds();
    last_high_usage_s_ = last_shrink_s_;
    if (retiring_from_pressure_) {
      last_psi_shrink_s_ = last_shrink_s_;
      retiring_from_pressure_ = false;
    }
    return true;
  }

  bool EnsurePagesOrExpand(uint32_t need_pages, uint32_t cold_matched_pages) {
    // Phase 2C H1: finalize any drained retiring segment first so expansion is never blocked.
    TryFinalizeRetiringSegment();
    bool expanded_any = false;
    const uint64_t seg_bytes = uint64_t(kv_pool_->PagesPerSegment()) * opts_.page_payload_bytes;
    const uint32_t low_water = std::max<uint32_t>(1u, kv_pool_->PagesPerSegment() / 4u);
    while (kv_pool_->CanExpandSegment()) {
      if (ExpandAvailablePages(cold_matched_pages) >= uint64_t(need_pages) + uint64_t(low_water)) break;
      // Phase 2C C2: re-probe fresh host memory headroom on every expansion iteration.
      const nemochonk::HostPressureSample ps = pressure_.ReadFresh();
      if (ps.valid && (ps.host_available_bytes < opts_.reserve_bytes ||
                       ps.host_available_bytes - opts_.reserve_bytes < seg_bytes)) {
        NoteExpandCeiling();
        break;
      }
      // MemAvailable can miss GPU allocations (LXC containers), so the GPU counters must agree too.
      const uint64_t pool_bytes = uint64_t(kv_pool_->AllocatedSegments()) * seg_bytes;
      if (!nemochonk::GpuMemHasRoomForSegment(ps, pool_bytes, seg_bytes, opts_.reserve_bytes)) {
        NoteExpandCeiling();
        break;
      }
      // Phase 2C C3: allocate GPU segment BEFORE mutating KvPagePool so OOM leaves pool intact.
      const uint32_t next_seg_id = kv_pool_->NextExpandSegmentId();
      if (!slab_.TryAllocateKvSegment(next_seg_id)) {
        NoteExpandCeiling();
        break;
      }
      auto seg_id = kv_pool_->ExpandSegment();
      if (!seg_id.has_value() || *seg_id != next_seg_id) {
        slab_.Synchronize();
        slab_.FreeKvSegment(next_seg_id);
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
    // The drain can free a segment that waited for disk writes. That is the one segment of this call.
    const uint32_t before = kv_pool_->AllocatedSegments();
    DrainSpillCompletions();
    if (kv_pool_->AllocatedSegments() < before) return true;
    if (kv_pool_->HasRetiringSegment()) {
      return TryFinalizeRetiringSegment();
    }
    if (!kv_pool_->CanShrinkTailSegment()) return false;
    const PoolClock clk = NowClock();
    // Phase 2C M3: never transition cold pages to Spilling without --state-dir.
    const bool can_spill = allow_spill_cold && spill_store_ != nullptr;
    const auto sr = kv_pool_->BeginShrinkTailSegment(clk, can_spill, reason);
    if (!sr.started) return false;
    retiring_from_pressure_ = (reason == ShrinkReason::Pressure);
    // The pool has already moved the active pages and the kept cold pages. Copy and bind them before a disk write can fail.
    // The two sets of pages are disjoint: a spill reads the retiring segment, and a move writes outside it.
    try {
      for (const auto& rel : sr.relocations) {
        slab_.CopyPageRows(rel.dst_page_id, 0, rel.src_page_id, 0, static_cast<int>(rel.rows));
      }
      for (size_t i = 0; i < slots_.size(); ++i) {
        const auto& moved = sr.remapped_seq_ids;
        if (slots_[i].active && std::find(moved.begin(), moved.end(), slots_[i].pool_seq_id) != moved.end())
          PrepareSlotForDecode(static_cast<int>(i));
      }
    } catch (...) {
      ReturnEnqueuedSpills(*kv_pool_);
      ReclaimEvictedCheckpoints();
      throw;
    }
    SpillEvictedPages(clk);
    if (sr.ready_to_finalize) {
      return TryFinalizeRetiringSegment();
    }
    return false;
  }

  void MaybeContractSegments() {
    if (kv_pool_->MaxSegments() <= kv_pool_->MinSegments()) return;
    if (kv_pool_->HasRetiringSegment()) {
      DrainSpillCompletions();
      TryFinalizeRetiringSegment();
      return;
    }
    kv_pool_->ExpireColdPages(ElapsedSeconds());
    if (!spill_store_) {
      kv_pool_->ExpireStrandedPages(ElapsedSeconds(), {}, [this](uint64_t id) { return ckpt_store_.contains(id); });
    }
    TouchHighUsageIfNeeded();
    if (!kv_pool_->CanShrinkTailSegment()) return;
    const nemochonk::HostPressureSample ps = pressure_.ReadFresh();
    const uint64_t seg_bytes = uint64_t(kv_pool_->PagesPerSegment()) * opts_.page_payload_bytes;
    if (nemochonk::HostBelowReserve(ps, opts_.reserve_bytes)) {
      while (kv_pool_->CanShrinkTailSegment() &&
             ExecuteShrinkTailSegment(/*allow_spill_cold=*/false, ShrinkReason::Pressure)) {
        if (!nemochonk::HostBelowReserve(pressure_.ReadFresh(), opts_.reserve_bytes)) break;
      }
      return;
    }
    if (nemochonk::PsiContractionEligible(ps, opts_.reserve_bytes, seg_bytes) &&
        ElapsedSeconds() - last_psi_shrink_s_ >= nemochonk::kPsiShrinkCooldownSeconds) {
      if (ExecuteShrinkTailSegment(/*allow_spill_cold=*/false, ShrinkReason::Pressure) ||
          kv_pool_->HasRetiringSegment()) {
        return;
      }
    }
    if (idle_shrink_seconds_ > 0.0 && ElapsedSeconds() - last_high_usage_s_ >= idle_shrink_seconds_) {
      // Each shrink restarts the idle timer.
      while (kv_pool_->CanIdleShrinkTailSegment() &&
             ExecuteShrinkTailSegment(/*allow_spill_cold=*/false, ShrinkReason::Idle) && kv_pool_->IdleShrinkReleasesAll()) {
      }
    }
  }

  std::string ComputePressureState(double now_mono, const PoolCounts& counts,
                                   const nemochonk::HostPressureSample& ps) const {
    if (kv_pool_->RetiringSegmentId().has_value()) return "shrinking";
    if (pressure_ceiling_) return "ceiling";
    if ((now_mono - last_shrink_s_) < 5.0) return "shrinking";
    const uint64_t seg_bytes = uint64_t(kv_pool_->PagesPerSegment()) * opts_.page_payload_bytes;
    const bool at_seg_cap = kv_pool_->AllocatedSegments() >= kv_pool_->MaxSegments();
    const bool host_capped = ps.valid && (ps.host_available_bytes < opts_.reserve_bytes ||
                                          ps.host_available_bytes - opts_.reserve_bytes < seg_bytes);
    const uint32_t low_water = std::max<uint32_t>(1u, kv_pool_->PagesPerSegment() / 8u);
    if ((at_seg_cap || host_capped) &&
        uint64_t(kv_pool_->AllocatableFreePages()) + uint64_t(counts.cold_cached_pages) < uint64_t(low_water)) {
      return "ceiling";
    }
    if ((now_mono - last_expand_s_) < 5.0) return "expanding";
    return "normal";
  }

  void DrainSpillCompletions() {
    if (spill_store_ && admission_) {
      auto done = spill_store_->DrainCompleted();
      if (!done.empty()) CompleteSpills(*kv_pool_, *admission_, std::move(done), NowClock());
    }
    TryFinalizeRetiringSegment();
  }

  QsaKvSlabBackend& slab_;
  QsaKvPoolOptions opts_;
  Clock::time_point start_time_;
  double idle_shrink_seconds_ = 45.0;
  double last_high_usage_s_ = 0.0;
  double last_expand_s_ = -100.0;
  static constexpr double kExpandBackoffSeconds = 5.0;
  double expand_backoff_until_s_ = -1e9;
  double last_shrink_s_ = -100.0;
  double last_psi_shrink_s_ = -1e9;
  bool retiring_from_pressure_ = false;
  bool pressure_ceiling_ = false;

  std::unique_ptr<KvPagePool> kv_pool_;
  std::unique_ptr<FifoAdmissionController> admission_;
  std::unique_ptr<nemochonk::KvPageSpillStore> spill_store_;
  nemochonk::NvmeThermalReader thermal_;
  nemochonk::HostPressureReader pressure_;
  std::vector<SlotEntry> slots_;

  struct CkptEntry {
    CheckpointPayload data;
    std::list<uint64_t>::iterator lru_it;
    size_t token_pos = 0;
    uint64_t before = 0;    // the stored checkpoint before it in the same text; 0: none
    uint64_t last_use = 0;  // ckpt_saves_ at its last save, match or load
    size_t continued = 0;   // MeasureCheckpointEnds: the stored checkpoints that link to it
    size_t to_end = 0;      // and the tokens from it to the nearest end
    uint64_t shared_use = 0;  // shared_uses_ at the last use as the end of a shared start; 0: no request shares it
    bool IsEnd() const noexcept { return continued != 1 || shared_use != 0; }
  };
  static constexpr size_t kHalfCostTokens = 2048;

  uint64_t seq_nonce_ = 0;
  uint64_t admit_seq_ = 0;
  uint64_t bypass_nonce_ = 0;
  uint64_t next_ckpt_id_ = 0;
  uint64_t ckpt_saves_ = 0;
  uint64_t shared_uses_ = 0, page_reserve_floor_ = 0;
  std::vector<uint64_t> shared_scratch_;
  std::unordered_map<uint64_t, CkptEntry> ckpt_store_;
  std::list<uint64_t> ckpt_lru_;
  std::vector<uint8_t> spare_ckpt_;  // at most one evicted buffer, for the next save
};

}  // namespace crucible
