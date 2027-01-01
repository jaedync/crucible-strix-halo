// Sequence lifecycle of a paged KV family whose sequences each hold one device slot: admission, decode growth, LIFO
// pause and release. GLM-5.3 and DeepSeek-V4.1 supply a policy for their storage and differ only in checkpoint layout
// and matching. Pure host code without virtual calls of its own.
#pragma once

#include "fatal.h"
#include "kv_segment_controller.h"

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace crucible {

enum class PagedCommitOutcome : uint8_t { Ok, SelfPaused, SingleSessionCeiling };

template <class P>
concept PagedKvFamilyPolicy = requires(P& p, int slot, uint32_t segment, int32_t page, int rows, uint8_t* dst,
                                       const uint8_t* src, std::span<const int32_t> pages, const CowCopyDesc& cow) {
  typename P::OffGridEntry;
  { P::kBypassTag } -> std::convertible_to<std::string_view>;
  { P::kFamilyLabel } -> std::convertible_to<std::string_view>;
  // true: a decode step uploads the page table only when its pages change.
  { P::kBindOnGrowthOnly } -> std::convertible_to<bool>;
  { p.TryAllocateSegment(segment) } -> std::same_as<bool>;
  { p.FreeSegment(segment) } -> std::same_as<void>;
  { p.Synchronize() } -> std::same_as<void>;
  { p.BindSlotPages(slot, pages) } -> std::same_as<void>;
  { p.CopyRelocatedPage(page, page, rows) } -> std::same_as<void>;
  { p.CopyOverflowToPage(slot, page, rows) } -> std::same_as<void>;
  { p.OnDecodeCowCopy(cow) } -> std::same_as<void>;
  { p.ExtractKvPage(page, dst) } -> std::same_as<void>;
  { p.RestoreKvPage(page, src) } -> std::same_as<void>;
};

// The part of a policy that passes calls to the storage interface of the family.
template <class DeviceStorage>
class PagedStoragePolicy {
 public:
  explicit PagedStoragePolicy(DeviceStorage& storage) : storage_(storage) {}
  bool TryAllocateSegment(uint32_t segment) { return storage_.TryAllocateSegment(segment); }
  void FreeSegment(uint32_t segment) { storage_.FreeSegment(segment); }
  void Synchronize() { storage_.Synchronize(); }
  void BindSlotPages(int slot, std::span<const int32_t> pages) { storage_.BindSlotPages(slot, pages); }
  void ExtractKvPage(int32_t page, uint8_t* dst) { storage_.ExtractKvPage(page, dst); }
  void RestoreKvPage(int32_t page, const uint8_t* src) { storage_.RestoreKvPage(page, src); }

 protected:
  DeviceStorage& storage_;
};

// Adds the sequence of each slot (0: idle) to a policy.
template <PagedKvFamilyPolicy Policy>
class SlotMappedStorage : public Policy {
 public:
  SlotMappedStorage(Policy policy, size_t slots) : Policy(std::move(policy)), sequences_(std::max<size_t>(1, slots)) {}

  bool IsIdle(int slot) const noexcept {
    return slot >= 0 && size_t(slot) < sequences_.size() && sequences_[size_t(slot)] == 0;
  }
  int FindSlot(uint64_t seq_id) const noexcept {
    const auto it = std::find(sequences_.begin(), sequences_.end(), seq_id);
    return it == sequences_.end() ? -1 : int(it - sequences_.begin());
  }
  void Attach(int slot, uint64_t seq_id, std::span<const int32_t> pages) {
    sequences_[size_t(slot)] = seq_id;
    this->BindSlotPages(slot, pages);
  }
  // A late close of a paused sequence must not unbind the next owner of this slot.
  void Detach(int slot, uint64_t seq_id) {
    if (slot < 0 || size_t(slot) >= sequences_.size() || sequences_[size_t(slot)] != seq_id) return;
    sequences_[size_t(slot)] = 0;
    this->BindSlotPages(slot, {});
  }
  void RebindSequences(const KvPagePool& pool, std::span<const uint64_t> seq_ids) {
    for (const uint64_t seq_id : seq_ids) {
      if (const int slot = FindSlot(seq_id); slot >= 0) this->BindSlotPages(slot, SequencePages(pool, seq_id));
    }
  }

 private:
  std::vector<uint64_t> sequences_;
};

struct PagedKvSegmentLimits {
  uint32_t default_pages_per_segment = 1;
  uint32_t max_pages_per_segment = 1;
  uint32_t max_segments = 1;
};

// Clamps the segment settings of a family (0: the default) and copies the rest.
template <class Options, class Geometry>
KvSegmentControllerConfig MakePagedKvConfig(const Options& options, const Geometry& geometry,
                                            const PagedKvSegmentLimits& limits, std::string_view default_identity) {
  const auto or_default = [](uint32_t value, uint32_t fallback) { return value ? value : fallback; };
  KvSegmentControllerConfig c;
  CopyKvResourceOptions(options, c);
  c.pages_per_segment = std::clamp<uint32_t>(or_default(options.pages_per_segment, limits.default_pages_per_segment),
                                             1u, limits.max_pages_per_segment);
  c.max_segments = std::clamp<uint32_t>(options.max_segments, 1u, limits.max_segments);
  c.min_segments = std::clamp<uint32_t>(options.min_segments, 1u, c.max_segments);
  c.initial_segments =
      std::clamp<uint32_t>(or_default(options.initial_segments, c.min_segments), c.min_segments, c.max_segments);
  c.max_active_sequences = options.max_slots;
  c.page_payload_bytes = geometry.page_payload_bytes;
  c.segment_alloc_bytes = geometry.SegmentAllocBytes(c.pages_per_segment);
  c.spill_identity = options.spill_identity.empty() ? std::string(default_identity) : options.spill_identity;
  return c;
}

template <PagedKvFamilyPolicy Policy>
class PagedKvCoordinator : public KvSegmentController<SlotMappedStorage<Policy>, FifoAdmissionController,
                                                      typename Policy::OffGridEntry> {
  using Base = KvSegmentController<SlotMappedStorage<Policy>, FifoAdmissionController, typename Policy::OffGridEntry>;

 public:
  using CommitOutcome = PagedCommitOutcome;
  using OffGridEntry = typename Policy::OffGridEntry;

  PagedKvCoordinator(Policy policy, KvSegmentControllerConfig config, size_t grid_checkpoint_bytes,
                     size_t cache_budget_bytes)
      : Base(SlotMappedStorage<Policy>(std::move(policy), config.max_active_sequences), std::move(config),
             grid_checkpoint_bytes, cache_budget_bytes) {}
  ~PagedKvCoordinator() { FlushSpillsOnClose(*this); }

  using Base::DrainSpillCompletions;
  using Base::EnsurePagesOrExpand;
  using Base::ExpandIfLow;
  using Base::FlushPendingPageSpills;
  using Base::IsSequenceActive;
  using Base::MarkPressureCeiling;
  using Base::PagesNeededToAppend;
  using Base::PageSpan;
  using Base::SpillStore;
  using Base::StatusJson;
  using Base::TouchHighUsageIfNeeded;

  uint32_t MaxSlots() const noexcept { return config_.max_active_sequences; }

  // ---- Written rows ----

  // The device holds the KV rows of the first written_tokens tokens. The count never moves back.
  void MarkWrittenTokens(uint64_t seq_id, size_t written_tokens) {
    if (!IsSequenceActive(seq_id)) return;
    auto& written = written_tokens_[seq_id];
    written = std::max(written, std::min(written_tokens, SequencePoolTokenCount(seq_id)));
  }
  size_t WrittenTokens(uint64_t seq_id) const noexcept {
    const auto it = written_tokens_.find(seq_id);
    return it == written_tokens_.end() ? 0u : it->second;
  }
  size_t SequencePoolTokenCount(uint64_t seq_id) const noexcept {
    return size_t(std::max(0, pool_.GetPageTableView(seq_id).token_count));
  }
  // Only pages whose 64 tokens the device has written may become shared immutable pages.
  void CanonicalizeCompletedBlocks(int slot, uint64_t seq_id, size_t completed_blocks) {
    const size_t blocks = std::min(completed_blocks, WrittenTokens(seq_id) / kKvPageTokens);
    if (blocks > 0 && pool_.CanonicalizeCompletedBlocks(seq_id, blocks) > 0) {
      storage_.BindSlotPages(slot, PageSpan(seq_id));
    }
  }

  // ---- Capacity ----

  uint64_t SequenceAdmitOrder(uint64_t seq_id) const noexcept {
    const auto it = admit_order_.find(seq_id);
    return it == admit_order_.end() ? 0 : it->second;
  }
  uint64_t AllocatableAndEvictablePages() const noexcept {
    return uint64_t(pool_.AllocatableFreePages()) + EvictableColdPages(0);
  }
  int SequenceRemainingInCurrentPage(uint64_t seq_id) const noexcept {
    const auto view = pool_.GetPageTableView(seq_id);
    return view.num_pages <= 0 ? 0 : std::max(0, view.num_pages * int(kKvPageTokens) - view.token_count);
  }
  bool IsPoolTight() const noexcept {
    return AllocatableAndEvictablePages() == 0 && (!pool_.CanExpandSegment() || this->PressureCeiling());
  }
  // Grows the pool before speculative verification, so that 1 + k accepted tokens fit. Never pauses a peer for draft
  // tokens.
  bool TryExpandForSpeculativePages(uint32_t total_pages_needed) {
    if (total_pages_needed == 0) return false;
    DrainSpillCompletions();
    return ExpandIfLow(total_pages_needed);
  }
  // Clamps a draft count so that 1 + k tokens fit in the pages of the next token plus avail_extra_pages. Deducts the
  // extra pages that it uses.
  int ClampSpeculativeDraftsToCapacity(uint64_t seq_id, int desired_drafts,
                                       uint64_t& avail_extra_pages) const noexcept {
    const int drafts = std::clamp(desired_drafts, 0, int(kKvPageTokens) - 1);
    if (drafts == 0) return 0;
    const uint32_t base_need = PagesNeededToAppend(seq_id, 1);
    const uint32_t full_need = PagesNeededToAppend(seq_id, size_t(1 + drafts));
    const uint64_t extra = full_need > base_need ? full_need - base_need : 0u;
    if (extra <= avail_extra_pages) {
      avail_extra_pages -= extra;
      return drafts;
    }
    if (const int room = SequenceRemainingInCurrentPage(seq_id); room > 0) return std::min(drafts, room - 1);
    // At a page boundary the next token already has a reserved page of its own.
    return base_need > 0 ? drafts : 0;
  }

  // Reserves the pages of a step before the device state changes: grows the pool, then pauses newer sequences while
  // every sequence is still consistent. extra_reserved_pages: pages already promised to older peers of the same batch.
  template <class PauseCallback>
  CommitOutcome EnsureCapacityForStep(uint64_t seq_id, size_t next_tokens, bool allow_preempt,
                                      PauseCallback&& on_pause_victim, uint32_t extra_reserved_pages = 0) {
    const uint32_t need = PagesNeededToAppend(seq_id, next_tokens);
    if (need == 0) return CommitOutcome::Ok;
    if (KvPagePool::PagesForTokens(SequencePoolTokenCount(seq_id) + next_tokens) > pool_.MaxTotalPages()) {
      MarkPressureCeiling();
      return CommitOutcome::SingleSessionCeiling;
    }
    DrainSpillCompletions();
    const uint32_t total = need + extra_reserved_pages;
    const auto fits = [&] { return AllocatableAndEvictablePages() >= total; };
    ExpandIfLow(total);
    if (!fits() && FlushPendingPageSpills()) EnsurePagesOrExpand(total, 0);
    if (fits()) return CommitOutcome::Ok;
    return AtCeiling(seq_id, allow_preempt, fits, on_pause_victim);
  }

  // Commits generated tokens whose rows the device wrote through the old page table (the tail page and the overflow
  // page of the slot). This is the decode path: it uses only the cached clock.
  template <class PauseCallback>
  CommitOutcome CommitDecodeTokens(int slot, uint64_t seq_id, std::span<const int> committed, bool can_canonicalize,
                                   bool allow_preempt, PauseCallback&& on_pause_victim) {
    if (committed.empty()) return CommitOutcome::Ok;
    if (committed.size() > kKvPageTokens) {
      throw std::invalid_argument(std::string(Policy::kFamilyLabel) +
                                  " paged kv: CommitDecodeTokens exceeds the 64-token overflow page");
    }
    const auto prev = pool_.GetPageTableView(seq_id);
    const int prev_pages = prev.num_pages, prev_tokens = prev.token_count;
    const uint32_t need = PagesNeededToAppend(seq_id, committed.size());
    if (need > 0) DrainSpillCompletions();
    // A completed page must not alias a shared page before its overflow rows are in place, so canonicalize below.
    GrowResult grown = this->AppendTokens(seq_id, committed, /*canonicalize_completed=*/false);
    if (grown.status != GrowStatus::Ok) {
      if (KvPagePool::PagesForTokens(size_t(prev_tokens) + committed.size()) > pool_.MaxTotalPages()) {
        MarkPressureCeiling();
        return CommitOutcome::SingleSessionCeiling;
      }
      const auto retry = [&] {
        grown = this->AppendTokensOnce(seq_id, committed, /*canonicalize_completed=*/false);
        return grown.status == GrowStatus::Ok;
      };
      const auto outcome = AtCeiling(seq_id, allow_preempt, retry, on_pause_victim);
      if (outcome != CommitOutcome::Ok) return outcome;
    }
    if (need > 0) TouchHighUsageIfNeeded();
    if (grown.cow_copy.has_value()) storage_.OnDecodeCowCopy(*grown.cow_copy);
    const auto next = pool_.GetPageTableView(seq_id);
    written_tokens_[seq_id] = SequencePoolTokenCount(seq_id);
    if (next.num_pages > prev_pages) {
      const int rows = std::min(next.token_count - prev_pages * int(kKvPageTokens), int(kKvPageTokens));
      if (rows > 0) storage_.CopyOverflowToPage(slot, next.page_ids[prev_pages], rows);
    }
    bool rebind = !Policy::kBindOnGrowthOnly || next.num_pages != prev_pages;
    const size_t blocks = size_t(next.token_count) / kKvPageTokens;
    if (can_canonicalize && size_t(prev_tokens) / kKvPageTokens != blocks) {
      rebind |= pool_.CanonicalizeCompletedBlocks(seq_id, blocks) > 0;
    }
    if (rebind) storage_.BindSlotPages(slot, PageSpan(seq_id));
    return CommitOutcome::Ok;
  }

  // ---- Release ----

  void PauseSequence(int slot, uint64_t seq_id, bool keep_in_cache) {
    if (ReleasePages(seq_id, keep_in_cache)) pool_.RecordPreemption();
    ForgetSequence(slot, seq_id);
    if (!keep_in_cache) this->PruneOrphans();
  }
  void ReleaseSequence(int slot, uint64_t seq_id, bool keep_in_cache) {
    const bool released = ReleasePages(seq_id, keep_in_cache);
    ForgetSequence(slot, seq_id);  // Before the disk writes: a failed page read must not keep the slot busy.
    if (released) this->SpillAfterRelease(/*stop_when_refused=*/true);
    this->MaybeContractSegments();
    this->PruneOrphans();
  }
  // Moves cold pages to disk while the spill budget accepts them. Returns the number of pages queued.
  uint32_t SpillColdPages(uint32_t max_pages) {
    return SpillStore() ? uint32_t(this->EvictColdPages(max_pages, /*stop_when_refused=*/true).enqueued) : 0u;
  }

  std::string StatusJson(std::string_view model_name, std::span<const KvSessionTelemetryItem> sessions,
                         size_t active_streams) {
    return StatusJson(KvTelemetryFormatOptions{.model_name = model_name}, sessions, active_streams);
  }

 protected:
  using Base::admission_;
  using Base::checkpoints_;
  using Base::config_;
  using Base::EvictableColdPages;
  using Base::pool_;
  using Base::storage_;

  StateTenant BypassTenant() { return EphemeralBypassTenant(Policy::kBypassTag, ++bypass_nonce_); }

  // Every open starts here. Refreshes the cached clock that the decode path reads.
  bool BeginOpen(int slot, uint64_t seq_id, std::string& error) {
    if (!storage_.IsIdle(slot) || seq_id == 0) {
      error = "invalid or occupied KV slot or invalid sequence ID";
      return false;
    }
    this->RefreshCachedClock();
    DrainSpillCompletions();
    return true;
  }

  // Reads the pages of a spilled prefix back from disk, so the plan of the open can match them. Reads only up to the
  // last page that has a checkpoint: matches_tail(key, blocks) finds a host checkpoint after that page, and
  // usable(key, blocks) refuses a last page that this request cannot resume from.
  template <class MatchesTail, class Usable>
  void ReloadSpilledPrefix(const StateTenant& tenant, std::span<const int> tokens,
                           std::span<const ImageSpanDesc> images, MatchesTail&& matches_tail, Usable&& usable) {
    if (!SpillStore() || tokens.size() < kKvPageTokens) return;
    const auto counts = pool_.Counts();
    if (counts.free_pages == 0 && counts.cold_cached_pages == 0 && !pool_.CanExpandSegment()) return;
    const PrefixPlan plan = pool_.PlanPrefix(tenant, tokens, images);
    auto keys = PlanSpilledPrefix(*SpillStore(), plan, tenant, tokens, images, matches_tail);
    while (!keys.empty() && !usable(keys.back(), plan.matched_nodes.size() + keys.size())) keys.pop_back();
    this->RestoreSpilledPages(plan, keys, tenant, tokens);
  }

  // Free pages plus the cold pages that plan does not match.
  uint64_t RoomForPlan(const PrefixPlan& plan) const noexcept {
    return uint64_t(pool_.AllocatableFreePages()) + EvictableColdPages(plan.cold_matched_pages);
  }
  bool FitsPool(const PrefixPlan& plan, std::string& error) const {
    if (plan.total_pages_needed <= pool_.MaxTotalPages()) return true;
    error = std::string(Policy::kFamilyLabel) + ": prompt exceeds unified KV pool capacity";
    return false;
  }
  bool RefuseBusy(uint64_t req_id, std::string& error) {
    MarkPressureCeiling();
    error = "kv_pool_busy: waiting for unified KV pages (req=" + std::to_string(req_id) + ")";
    return false;
  }

  void SetAdmissionWaitBudgetForTest(std::chrono::milliseconds budget) noexcept {
    admission_wait_budget_ = budget;
  }

  // Reserves the pages of the whole prompt, binds the slot and, when matched > 0, calls restore_checkpoint(). That call
  // returns false when the checkpoint is gone; the sequence then reopens with private pages and no matched tokens (or
  // refuses busy if private pages do not fit). If a storage call throws, the pool, slot and sequence maps stay intact.
  template <class RestoreCheckpoint>
  bool AdmitAndBind(int slot, uint64_t req_id, uint64_t seq_id, const StateTenant& tenant,
                    std::span<const int> prompt_ids, std::span<const ImageSpanDesc> images, size_t& matched,
                    std::string& error, RestoreCheckpoint&& restore_checkpoint, PrefixUse use = PrefixUse::Prompt) {
    PrefixPlan plan = pool_.PlanPrefix(tenant, prompt_ids, images, matched);
    if (!FitsPool(plan, error)) return false;
    this->NotePoolBytes();
    const auto normalize_plan = [&] {
      if (plan.matched_nodes.size() < matched / kKvPageTokens) {
        matched = 0;
        pool_.TruncatePrefixPlan(plan, 0, prompt_ids.size());
      }
    };
    normalize_plan();
    // Pre-allocate map nodes before admitting in pool_ so admit_order_ and written_tokens_ cannot
    // throw std::bad_alloc after pool_.OpenSequence succeeds; arm OpenRollback immediately on admit.
    auto admit_node = PrepareNode(admit_order_, seq_id, 0);
    auto written_node = PrepareNode(written_tokens_, seq_id, 0);
    ExpandIfLow(plan.new_pages_needed, plan.cold_matched_pages);
    OpenRollback rollback{nullptr, slot, seq_id};
    AdmitResult admit{};
    const auto open = [&] {
      if (admission_.QueueSize() > 0 && pool_.ActiveSequenceCount() > 0) return false;  // strict FIFO
      if (RoomForPlan(plan) < plan.new_pages_needed) return false;
      admit = {};
      if (!pool_.OpenSequence(seq_id, tenant, prompt_ids, images, this->CheapClock(), last_admit_order_ + 1, &admit,
                              matched, /*canonicalize_unmatched=*/false, {}, use)) return false;
      rollback.owner = this;
      checkpoints_.ReclaimEvicted(pool_);
      const uint64_t next_order = last_admit_order_ + 1;
      InsertPrepared(admit_order_, admit_node, seq_id, next_order);
      last_admit_order_ = next_order;
      return true;
    };
    bool opened = open();
    // Share one steady_clock deadline across all spill-wait iterations so a slow SSD cannot multiply the cap.
    const auto wait_deadline = std::chrono::steady_clock::now() + admission_wait_budget_;
    while (!opened && SpillStore() &&
           WaitForAdmissionSpills(pool_, *SpillStore(), plan, [this] { DrainSpillCompletions(); }, wait_deadline)) {
      // Draining spills can admit a queued FIFO request and evict cold prefix pages; recompute and normalize the plan.
      plan = pool_.PlanPrefix(tenant, prompt_ids, images, matched);
      normalize_plan();
      EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
      opened = open();
    }
    if (!opened) return RefuseBusy(req_id, error);

    // Never keep shared canonical pages bound with matched == 0: callers prefill from token 0 into bound pages.
    if (admit.matched_prefix_pages < matched / kKvPageTokens) {
      matched = 0;
      if (admit.matched_prefix_pages > 0) {
        ReleasePages(seq_id, /*keep_in_cache=*/true);
        admit_node = admit_order_.extract(seq_id);
        rollback.owner = nullptr;
        plan = pool_.PlanPrefix(tenant, prompt_ids, images, 0);
        EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
        if (!open()) return RefuseBusy(req_id, error);
      }
    }

    storage_.Attach(slot, seq_id, PageSpan(seq_id));
    if (matched > 0 && !restore_checkpoint()) {
      matched = 0;
      if (admit.matched_prefix_pages > 0) {
        ReleasePages(seq_id, /*keep_in_cache=*/true);
        admit_node = admit_order_.extract(seq_id);
        ForgetSequence(slot, seq_id);
        rollback.owner = nullptr;
        plan = pool_.PlanPrefix(tenant, prompt_ids, images, 0);
        EnsurePagesOrExpand(plan.new_pages_needed, plan.cold_matched_pages);
        if (!open()) return RefuseBusy(req_id, error);
        storage_.Attach(slot, seq_id, PageSpan(seq_id));
      }
    }
    TouchHighUsageIfNeeded();
    InsertPrepared(written_tokens_, written_node, seq_id, matched);
    rollback.owner = nullptr;
    return true;
  }

 private:
  template <class Map>
  static typename Map::node_type PrepareNode(Map& map, const typename Map::key_type& key,
                                             const typename Map::mapped_type& value) {
    map.reserve(map.size() + 1);
    Map staging;
    staging.emplace(key, value);
    return staging.extract(key);
  }
  template <class Map>
  static void InsertPrepared(Map& map, typename Map::node_type& node, const typename Map::key_type& key,
                             const typename Map::mapped_type& value) {
    if (const auto it = map.find(key); it != map.end()) {
      it->second = value;
      return;
    }
    if (node) {
      node.mapped() = value;
      map.insert(std::move(node));
      return;
    }
    map.insert_or_assign(key, value);
  }

  struct OpenRollback {
    PagedKvCoordinator* owner;
    int slot;
    uint64_t seq_id;
    ~OpenRollback() {
      if (!owner) return;
      // A failed page release must not leave the slot bound to a sequence that never opened.
      RunStep("release the pages", [&] { owner->ReleasePages(seq_id, /*keep_in_cache=*/false); });
      RunStep("prune the checkpoints", [&] { owner->PruneOrphans(); });
      RunStep("forget the sequence", [&] { owner->ForgetSequence(slot, seq_id); });
    }

   private:
    template <class Step>
    static void RunStep(const char* name, Step&& step) noexcept {
      try {
        step();
      } catch (const std::exception& e) {
        RecordFault(name, e.what());
      } catch (...) {
        RecordFault(name, "unknown error");
      }
    }
    // The caller reports the first error, and a session can survive that one. But after a fault here the pool can hold
    // half of a release, so count the fault as a device failure: the C layer then poisons the session.
    static void RecordFault(const char* name, const char* error) noexcept {
      std::fprintf(stderr, "paged KV open rollback: %s: %s\n", name, error);
      RecordDeviceFailures(1);
    }
  };

  bool ReleasePages(uint64_t seq_id, bool keep_in_cache) {
    if (!IsSequenceActive(seq_id)) return false;
    if (!keep_in_cache) checkpoints_.MarkPruneRecheck();
    pool_.ReleaseSequence(seq_id, keep_in_cache);
    checkpoints_.ReclaimEvicted(pool_);
    return true;
  }
  void ForgetSequence(int slot, uint64_t seq_id) {
    admit_order_.erase(seq_id);
    written_tokens_.erase(seq_id);
    storage_.Detach(slot, seq_id);
  }

  // The pool is full. Pauses the newest sequence, then the next newest, until fits() is true. The oldest sequences so
  // always make progress. A seq_id that is itself the newest pauses itself.
  template <class Fits, class PauseCallback>
  CommitOutcome AtCeiling(uint64_t seq_id, bool allow_preempt, Fits&& fits, PauseCallback&& on_pause_victim) {
    MarkPressureCeiling();
    while (allow_preempt && pool_.ActiveSequenceCount() > 1) {
      const auto victim = pool_.NewestActiveSequence(0);
      if (!victim.has_value()) break;
      on_pause_victim(*victim);
      // The callback can leave the release to us. Without it this loop would not end.
      if (IsSequenceActive(*victim)) PauseSequence(storage_.FindSlot(*victim), *victim, /*keep_in_cache=*/true);
      if (*victim == seq_id) return CommitOutcome::SelfPaused;
      if (fits()) return CommitOutcome::Ok;
    }
    return CommitOutcome::SingleSessionCeiling;
  }

  uint64_t bypass_nonce_ = 0;
  uint64_t last_admit_order_ = 0;
  std::chrono::milliseconds admission_wait_budget_{kAdmissionSpillWait};
  std::unordered_map<uint64_t, uint64_t> admit_order_;
  std::unordered_map<uint64_t, size_t> written_tokens_;
};

}  // namespace crucible
