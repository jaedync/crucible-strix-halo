// The host and disk cache of the unpaged batched serve loop: BatchPrefixCacheT, and its hooks for BatchSession.
#pragma once
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/prefill_rows.h"
#include "../switches.h"
#include "batch_conversation_cache.h"
#include "batch_mtp_history.h"
#include "batch_mtp_slots.h"
#include "batch_session_hooks.h"
#include "batch_state_disk.h"
#include "handover_spill.h"
#include "pd_native.h"
#include "slot_base.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

// One worker-owned LRU for every slot. Snapshots hold target state; from a full-window request (mtp_prefix 0) they
// also hold the MTP rows of the whole prefix, so a full-window hit continues the MTP warm-up.
template <class E>
class BatchPrefixCacheT {
 public:
  // a direct spill leaves the tail's full blocks on the device when they cover at least this many bytes; the
  // disk writer's staging (io_threads x one 8 MiB chunk) is the host memory beyond the rest of the state.
  static constexpr size_t kLazyMinBytes = size_t(64) << 20, kLazyStagingBytes = size_t(64) << 20;
  using Entry = crucible::BatchConversationCache<ConversationSnapshot>::Entry;
  // `streams`: sessions that run at once, each with one protected resume point.
  // `checkpoints`: in-slot resume points (slot_checkpoints.h). Their device bytes come out of the cache budget, so
  // the admitted memory does not change; a budget under twice their size turns them off.
  // Re-send fix A: each buffer also holds the MTP carry, and the logits rows of the End points come out of the same
  // budget.
  BatchPrefixCacheT(E& engine, size_t budget, bool session_replay = false, int streams = kMaxRows,
                   bool slot_resume = true, bool checkpoints = false,
                   uint64_t host_reserve = crucible::kDefaultHostReserve,
                   std::optional<crucible::StateDiskOptions> disk = std::nullopt, bool probation = true,
                   int idle_minutes = 0, const crucible::pd::Options& pd = {})
      : engine_(engine), session_replay_(session_replay), slot_resume_(slot_resume),
        checkpoint_bytes_(session_replay && checkpoints ? CheckpointBytes(engine, streams, budget) : 0),
        cut_bytes_(CutBytes(engine, budget - checkpoint_bytes_)),
        pd_(pd), pd_reserve_(PdReserve(engine, budget - checkpoint_bytes_ - cut_bytes_, pd)),
        // The snapshot format carries request stacks. spec=0 never reads them, so one zeroed pair serves all slots.
        stk_memory_(Zeros<float>(size_t(kMaxRows + 1) * kWide)), carry_memory_(Zeros<float>(kWide)),
        stk_(stk_memory_.get()), carry_(carry_memory_.get()),
        cache_(budget - checkpoint_bytes_ - cut_bytes_ - pd_reserve_.bytes, {}, size_t(std::max(streams, 1)), host_reserve, probation, 60.0 * idle_minutes),
        rows_(engine.PrefillRows() > 0 ? engine.PrefillRows() : kMaxRows) {
    // Admission reserved the whole budget, so evicted snapshot chunks stay pinned for the next save, up to the cache's
    // own budget in all (the slot checkpoints are separate device memory).
    crucible::SnapshotChunkPool::Instance().SetPinnedLimit(cache_.Budget() + pd_reserve_.pinned);
    if (pd_reserve_.bytes) {
      std::fprintf(stderr, "pd_reserve rows=%zu budget=%zu pinned=%zu cache=%zu\n",
                   pd_reserve_.rows, pd_reserve_.bytes, pd_reserve_.pinned, cache_.Budget());
      ReserveExpected();
    }
    std::fprintf(stderr, "conversation cache: %zu bytes budget, host reserve %llu MiB\n", budget,
                 static_cast<unsigned long long>(host_reserve >> 20));
    if (disk && session_replay_) {
      OpenDisk(std::move(*disk), host_reserve);
      // A producer can spill prompt frontiers, but must never match a
      // generated tail or install replay hooks on an export-only session.
      if (pd_.role == "send" && !slot_resume && !checkpoints)
        session_replay_ = false;
    }
    // x4-tail: one cut buffer for the server (a joined launch uses it, and the worker saves it before the next one).
    if (cut_bytes_) {
      cut_ = std::make_unique<SlotCheckpointIO::Buffer>(cut_bytes_);
      std::fprintf(stderr, "prefill cut buffer: %zu bytes from the cache budget\n", cut_bytes_);
    }
    if (!checkpoint_bytes_) return;
    const size_t each = BufferBytes(engine);
    for (int index = 0; index < streams * crucible::kSlotCheckpoints; ++index)
      buffers_.push_back(std::make_unique<SlotCheckpointIO::Buffer>(each, kCarryBytes));
    std::fprintf(stderr, "slot checkpoints: %d per slot, %zu bytes each, %zu bytes from the cache budget\n",
                 crucible::kSlotCheckpoints, each, checkpoint_bytes_);
    std::fprintf(stderr, "slot checkpoints: end outputs, %zu bytes of logits rows in that budget\n", LogitsBytes(streams));
    // slot frontiers are on with the checkpoints and slot resume (Hooks); the host live count follows them.
    cache_.SetSlotFrontiers(session_replay_ && slot_resume_);
  }
  crucible::BatchCacheHooks Hooks();
  // The reserve helper pins host memory through the HIP runtime: it ends before the server does.
  ~BatchPrefixCacheT() {
    receiver_.reset();
    crucible::SnapshotChunkPool::Instance().StopReserve();
  }
  // Part B (serve --state-disk-fork): fork points beside released tails. Set before Hooks().
  void SetForkPoints(bool on) { fork_points_ = on; }
  bool DiskOn() const { return disk_ != nullptr; }
  bool CheckpointsOn() const { return !buffers_.empty(); }
  // A stopping engine (stdin closed): each slot's Frontier points (`frontiers`: BatchSession::FrontierPoints)
  // and resident tail (the sessions in use now), then the host entries from the most recently used, go to disk, so
  // that the next start of this binary continues these sessions. The whole flush ends within `seconds`; the states
  // not written by then stay off the disk. Runs on the device worker after the last command.
  void FlushToDisk(double seconds, const std::vector<std::tuple<int, int, crucible::SlotCheckpoint>>& frontiers = {});
  // Set once, before the first request: full-window requests key, save and restore MTP history through it.
  void SetMtp(BatchMtpSlots* mtp) { mtp_ = mtp; }

 private:
  // The cache key of `tokens` (a prompt, a prefix or a generated tail of `r`). Text keys equal the token IDs; pad
  // tokens of two images must not match, so image tokens key by image digest.
  static std::vector<int> Key(const crucible::ServeRequest& r, std::span<const int> tokens) {
    return crucible::RequestCacheKey(r, tokens);
  }
  // Idle pool chunks are host memory that a save can take without the system.
  static uint64_t HostAvailable() {
    return crucible::AvailableHostMemory().value_or(0) + crucible::SnapshotChunkPool::Instance().IdleBytes();
  }
  uint64_t UnallocatedReadBytes() const { return disk_ ? disk_->Disk().UnallocatedReadBytes() : 0; }
  // Effective host memory for save admission after reserving pending unallocated disk reads.
  uint64_t SaveAvailable() const { return crucible::SaveHostAvailable(HostAvailable(), UnallocatedReadBytes()); }
  // W1: every cache, slot and disk match takes the policy of one tenant. Each caller names its tenant source:
  // the request (r.tenant), the held tail (held->tenant) or the slot point (point.tenant).
  crucible::ConversationPolicy Policy(const crucible::StateTenant& tenant) const {
    crucible::ConversationPolicy policy;
    policy.prefill_rows = rows_;
    policy.tenant = tenant;
    return policy;
  }
  // A full-window request saves and continues MTP history (batch_mtp_history.h).
  bool MtpHistory(const crucible::ServeRequest& r) const { return mtp_ && crucible::BatchMtpHistory(r); }
  int Slot() const { return engine_.ActiveStream(); }
  // Writes `snapshot` to the active slot. Full MTP history goes to the slot's pair buffers; target state keeps the
  // shared zero pair, so those restores write the same bytes as before.
  void RestoreSnapshot(const std::shared_ptr<const ConversationSnapshot>& restored) {
    WriteSnapshot(*restored);
    bases_.Hold(Slot(), restored);
  }
  // RestoreSnapshot without the base hold (RestoreSnapshot holds it).
  void WriteSnapshot(const ConversationSnapshot& snapshot) {
    const auto held = mtp_ ? crucible::MtpHeldOf(snapshot.resume) : std::nullopt;
    const int slot = Slot();
    LazyEnd(slot);  // this write ends the lazy reads of the slot's rows
    if (held) ConversationStateIO::Restore(engine_, engine_.ActiveSequence(), snapshot, mtp_->Stacks(slot), mtp_->Carry(slot));
    else ConversationStateIO::Restore(engine_, engine_.ActiveSequence(), snapshot, stk_, carry_);
    if (mtp_) mtp_->Restored(slot, held);
  }
  // the lazy snapshots of a slot read its device rows when the disk writer walks them. A
  // snapshot reads rows [0, Rows()) of the slot, which a resumed request keeps while it runs. Every write that can change
  // those rows (a restore, a reset, a checkpoint resume below them, a frontier copy) ends the sources first: a writer
  // that walks an ended source refuses the write ("lost"). The end waits for the one 8 MiB read in progress, so the
  // slot is never written while a read of it runs. Used on the device worker only.
  void LazyTrack(int slot, const std::shared_ptr<crucible::LazySource>& source) {
    auto& list = lazy_.at(size_t(slot));
    std::erase_if(list, [](const auto& weak) { return weak.expired(); });
    list.push_back(source);
  }
  // The rows from `kept` up can change: the sources that read past `kept` end.
  void LazyLimit(int slot, size_t kept) {
    auto& list = lazy_.at(size_t(slot));
    bool ended = false;
    for (const auto& weak : list)
      if (const auto source = weak.lock(); source && source->Rows() > kept && source->Valid()) source->Invalidate(), ended = true;
    std::erase_if(list, [](const auto& weak) {
      const auto source = weak.lock();
      return !source || !source->Valid();
    });
    // The jobs that wait for the writer leave the queue now (review finding 7); the one in progress ends as "lost".
    if (ended && disk_) disk_->Disk().DropLost();
  }
  void LazyEnd(int slot) { LazyLimit(slot, 0); }
  SaveBase Base(int slot) const {
    auto base = bases_.Get(slot);
    return {std::move(base.snapshot), base.rows};
  }
  // A save of the active slot that shares the host chunks of `base`, the state that the slot holds. The slot
  // then holds the save. The caller keeps `base` from the admission to the save, so the shared chunks stay.
  std::shared_ptr<const ConversationSnapshot> SaveSlot(SequenceState& sequence, const crucible::ConversationResume& state,
                                                       float* stk, float* carry, const SaveBase& base) {
    auto snapshot = ConversationStateIO::Save(engine_, sequence, state, stk, carry, base);
    bases_.Hold(Slot(), snapshot);
    return snapshot;
  }
  // The admission of that save: its new host memory (its bytes less the chunks that it shares) and those chunks.
  static crucible::SharedSave Share(SequenceState& sequence, const crucible::ConversationResume& state, size_t bytes,
                                    const SaveBase& base) {
    const size_t rows = ConversationStateIO::Settled(state);
    std::vector<const void*> owners;
    const size_t shared = ConversationStateIO::SharedBytes(sequence, rows, base, &owners);
    if (!shared || shared >= bytes) return {};
    return {bytes - shared, std::move(owners)};
  }
  // The bytes that the save shares instead of a copy (the serve log's shared_bytes).
  static size_t SharedOf(const crucible::SharedSave& share, size_t bytes) {
    return share.host_bytes ? bytes - share.host_bytes : 0;
  }
  // The pair buffers that a save of `state` reads.
  std::pair<float*, float*> Pairs(const crucible::ConversationResume& state, int slot) const {
    if (mtp_ && crucible::MtpResumeHeld(state)) return {mtp_->Stacks(slot), mtp_->Carry(slot)};
    return {stk_, carry_};
  }
  // x4-tail: one slot checkpoint's bytes for the cut buffer when the engine joins (CRUCIBLE_PF_LAUNCH_ROWS "L+T"), else
  // 0: the default takes no byte from the budget.
  static size_t CutBytes(E& engine, size_t budget) {
    if (engine.PrefillJoinRows() <= 0) return 0;
    engine.SelectStream(0);
    const size_t bytes = SlotCheckpointIO::MaxBytes(
        engine.ActiveSequence(), engine.MaxSlotPooledExtraGdn(), engine.MaxSlotPooledExtraQsa());
    if (bytes * 2 > budget) {
      std::fprintf(stderr, "prefill cut off: its buffer needs %zu bytes, more than half of the cache budget\n", bytes);
      return 0;
    }
    return bytes;
  }
  // Fix A: the MTP carry of a point's last row sits after the spans (SlotCheckpointIO::Bytes is their largest size).
  static constexpr size_t kCarryBytes = BatchMtpSlots::kCarryFloats * sizeof(float);
  static_assert(kCarryBytes == BatchMtpSlots::kCarryFloats * sizeof(float) && kCarryBytes == size_t(kWide) * sizeof(float),
                "the checkpoint carry tail holds exactly one BatchMtpSlots::Carry row");
  static size_t BufferBytes(E& engine) {
    engine.SelectStream(0);
    return SlotCheckpointIO::MaxBytes(
        engine.ActiveSequence(), engine.MaxSlotPooledExtraGdn(), engine.MaxSlotPooledExtraQsa()) + kCarryBytes;
  }
  // Fix A: an End point's logits row is host memory, at most one per general buffer, plus a final chunk's row.
  static size_t LogitsBytes(int streams) {
    return crucible::EndLogitsBytes(streams, size_t(kVocab));
  }
  void CopyCarry(SlotCheckpointIO::Buffer& buffer, int slot, bool save) {
    // The buffers of fix A hold the carry in their tail (Buffer::tail == kCarryBytes): Save leaves it alone.
    uint8_t* const kept = buffer.device + buffer.bytes - kCarryBytes;
    float* const carry = mtp_->Carry(slot);
    HIP_OK(hipMemcpyAsync(save ? static_cast<void*>(kept) : static_cast<void*>(carry),
                          save ? static_cast<const void*>(carry) : static_cast<const void*>(kept), kCarryBytes,
                          hipMemcpyDeviceToDevice, 0));
  }
  void ZeroCarry(SlotCheckpointIO::Buffer& buffer) {
    uint8_t* const kept = buffer.device + buffer.bytes - kCarryBytes;
    HIP_OK(hipMemsetAsync(kept, 0, kCarryBytes, 0));
  }
  static size_t CheckpointBytes(E& engine, int streams, size_t budget) {
    const size_t total = BufferBytes(engine) * size_t(streams) * crucible::kSlotCheckpoints + LogitsBytes(streams);
    if (total * 2 > budget) {
      std::fprintf(stderr, "slot checkpoints off: they need %zu bytes, more than half of the cache budget\n", total);
      return 0;
    }
    return total;
  }
  SlotCheckpointIO::Buffer& Buffer(int slot, int index) {
    return *buffers_.at(size_t(slot) * crucible::kSlotCheckpoints + size_t(index));
  }
  // The length that Restore would give this request, with no change to the cache (as Lookup).
  size_t Peek(const crucible::ServeRequest& r) const {
    if (r.cache_control != "auto" || r.ids.size() < 2) return 0;
    std::vector<int> storage;
    const auto key = crucible::BatchPromptKey(r, r.ids.size(), storage);
    if (session_replay_)
      if (const size_t tail = cache_.PeekTail(key, Policy(r.tenant))) return tail;
    return cache_.PeekFind(key, Policy(r.tenant), size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r), rows_);
  }
  crucible::DiskQuery Query(const crucible::ServeRequest& r, std::span<const int> key) const {
    return {key, Policy(r.tenant), size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r), rows_, session_replay_};
  }
  size_t DiskPeek(const crucible::ServeRequest& r) {
    if (!disk_ || r.cache_control != "auto" || r.ids.size() < 2) return 0;
    std::vector<int> storage;
    return disk_->Peek(Query(r, crucible::BatchPromptKey(r, r.ids.size(), storage)));
  }
  // The stage reason when the disk refused a read-ahead point (MakeRoom "spill"): a non-fault budget word of the
  // checker where one fits.
  static const char* SpillRefusal(std::string_view spill) {
    if (spill == "memory") return "room";
    if (spill == "busy") return "busy";
    if (spill == "daily") return "daily";
    return "spill";
  }
  // An open of `(key, tenant)` that did not restore its read-ahead point from disk (`restored`: what it restored). Counts only.
  crucible::BatchRestore MissedReadAhead(std::span<const int> key, const crucible::StateTenant& tenant,
                                         size_t restored) {
    if (!disk_) return 0;
    if (const auto [tag, tokens] = read_queue_.Missed(key, tenant); tag)
      std::fprintf(stderr, "state_disk read_ahead_miss tag=%llu tokens=%zu restored=%zu\n",
                   static_cast<unsigned long long>(tag), tokens, restored);
    return 0;
  }
  // MEDIUM-5 (BatchDiskTier::SpillDirect): the host cache refused this slot state, so it goes straight to
  // disk when the disk tier is on and host memory above the reserve holds its new bytes. Else it is lost, as before.
  // `record`: the lost record of the refused save (BatchConversationCache::NoteRefused).
  // `lazy`: the bytes of the snapshot that `save` leaves on the device (0: all of it is copied to the host).
  template<class Save>
  bool Direct(int slot, std::span<const int> key, const crucible::ConversationPolicy& policy, size_t tokens,
              bool guarded, size_t bytes, const crucible::SharedSave& share, uint64_t record, Save save,
              size_t lazy = 0) {
    if (!disk_) return false;
    const size_t host = lazy ? bytes - lazy : share.host_bytes ? share.host_bytes : bytes;
    // Shadow mode (CRUCIBLE_LAZY_SHADOW) keeps an eager host copy of the lazy rows too: the room check counts it.
    const size_t need = lazy ? host + kLazyStagingBytes + (lazy_shadow_ ? lazy : 0) : host;
    const std::string refused = cache_.Status().last.refused;
    // the room is MemAvailable above the floor and the direct margin (DirectRoom), no budget cap.
    const auto result = disk_->SpillDirect(key, policy, guarded, refused, bytes, need, cache_.DirectRoom(HostAvailable()), save,
                                       lazy ? host : 0);
    cache_.NoteSpill(key, policy, result, record);  // the miss ledger: the record of the refused save learns the disk's answer
    if (result.empty()) return false;
    // Numbers and fixed words only (the key and the tenant never go to a log line).
    std::fprintf(stderr, "state_disk direct slot=%d tokens=%zu bytes=%zu need=%zu result=%s reason=%s lazy=%zu host=%zu\n",
                 slot, tokens, bytes, need, result == "queued" ? "queued" : "refused", result == "queued" ? "-" : result.c_str(), lazy,
                 host);
    return result == "queued";
  }
  // MEDIUM-2: Find's rule for a host frontier of the point's length (Lookup), so the slot and the host restore the
  // same length for one prompt.
  bool FrontierFits(const crucible::ServeRequest& r, const crucible::SlotCheckpoint& point) const {
    if (r.cache_control != "auto" || r.ids.size() < 2) return false;
    return crucible::SlotFrontierFits(point.hist.size(), point.frontier.boundary, r.ids.size(),
                                      size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r), rows_);
  }
  // Whether Resume would restore a host tail instead of the slot's tail (FindTail and HostTailFirst, with no change
  // to the cache): then the open drops the slot's points, and the Frontier points go to the host first.
  bool ResumeHost(const crucible::ServeRequest& r, crucible::BatchResident resident) const {
    std::vector<int> storage;
    const auto [length, replay] =
        cache_.PeekTailState(crucible::BatchPromptKey(r, r.ids.size(), storage), Policy(r.tenant));
    return length && crucible::HostTailFirst(length, replay, resident);
  }
  // HIGH-2: the open resumes from the slot's own Frontier point. The slot's tail is the output that the prompt left
  // (Pi drops the reasoning), and the open writes over it: it leaves without a host copy.
  void Drop(int slot) {
    cache_.ClearResident(slot);
    auto held = std::move(held_.at(size_t(slot)));
    held_.at(size_t(slot)).reset();
    if (held) std::fprintf(stderr, "slot_frontier drop slot=%d tokens=%zu\n", slot, held->state.length);
  }
  // The first frontier after `cursor` that Capture may save (merged bulk launches end there).
  size_t NextCapture(const crucible::ServeRequest& r, size_t cursor) const {
    size_t next = SIZE_MAX;
    if (r.cache_control == "bypass") return next;
    for (const auto& frontier : crucible::BatchCacheFrontiers(r.ids.size(), size_t(r.cache_prefix_tokens), rows_,
                                                              size_t(r.shared_prefix_tokens)))
      if (frontier.position > cursor) next = std::min(next, frontier.position);
    return next;
  }
  static crucible::pd::Reserve PdReserve(E& engine, size_t budget, const crucible::pd::Options& pd) {
    if (pd.role.empty()) return {};
    engine.SelectStream(0);
    return crucible::pd::Reserve::For(engine.ActiveSequence(), budget, pd.role == "recv", pd);
  }
  // The tail that a slot keeps after its request (slot resume), with what Release needs to save it.
  // `hist`: the tail's tokens; `key`: its cache key; `tenant`: its request's tenant, the policy of its saves.
  struct Held {
    std::vector<int> hist, key;
    crucible::ConversationResume state;
    bool trusted = false, guarded = false;
    crucible::StateTenant tenant = crucible::kLocalTenant;
  };

  // batch_prefix_hooks.h: the parts of Hooks
  void InstallPdHooks(crucible::BatchCacheHooks& hooks);
  crucible::BatchCacheHooks::PdRestore ClaimPd(const crucible::ServeRequest& r);
  std::function<void()> ExportPrompt(uint64_t id, const crucible::ServeRequest& r, int greedy,
                                     std::vector<float> logits);
  void InstallLedgerHooks(crucible::BatchCacheHooks& hooks);
  void InstallCheckpointHooks(crucible::BatchCacheHooks& hooks);
  void InstallFrontierHooks(crucible::BatchCacheHooks& hooks);

  // batch_prefix_restore.h: what an open restores, from the host, the disk, a PD peer or another slot
  crucible::BatchRestore Restore(const crucible::ServeRequest& r,
                                 const std::shared_ptr<crucible::pd::Ready>& item = {});
  crucible::BatchRestore Lookup(const crucible::ServeRequest& r, std::span<const int> key,
                                std::shared_ptr<const Entry>& entry);
  crucible::BatchRestore Resume(const crucible::ServeRequest& r, crucible::BatchResident resident);
  crucible::BatchRestore FrontierCopy(const crucible::ServeRequest& r, int from, int index,
                                      const crucible::SlotCheckpoint& point);
  size_t PointCopy(const crucible::ServeRequest& r, int from, int index, const crucible::SlotCheckpoint& point);

  // batch_prefix_save.h: what a slot gives to the host cache
  std::vector<crucible::PrefillCutCopy> CutPrepare(size_t position, size_t window_start);
  void CutSave(SlotCheckpointIO::Buffer& buffer);
  void Release(int slot, bool resumed);
  std::shared_ptr<const ConversationSnapshot> SaveLazy(int slot, SequenceState& sequence,
                                                       const crucible::ConversationResume& state, float* stk,
                                                       float* carry, const ConversationStateIO::LazyPlan& plan);
  bool KeepFrontier(const crucible::ServeRequest& r, size_t cursor,
                    const std::function<bool(const crucible::SlotFrontier&)>& keep);
  void Handover(int slot, int index, const crucible::SlotCheckpoint& point);
  void Capture(const crucible::ServeRequest& r, size_t cursor, const SlotCheckpointIO::Buffer* from = nullptr);
  std::optional<crucible::BatchResident> Tail(const crucible::ServeRequest& r, std::span<const int> generated,
                                              int pending, crucible::BatchTailSource source);
  void Expect(const crucible::ServeRequest& r, int slot, size_t rows);
  void ReserveExpected();

  // batch_prefix_disk.h: the disk tier behind the host cache
  void OpenDisk(crucible::StateDiskOptions options, uint64_t host_reserve);
  crucible::BatchStage Stage(const crucible::ServeRequest& r, size_t floor, const crucible::BatchStageQueue& queue);
  void ForkPoint(int slot, int index, const crucible::SlotCheckpoint& point, std::span<const int> tail);
  std::string ForkSpill(int slot, int index, const crucible::SlotCheckpoint& point, std::span<const int> tail,
                        bool base_now, size_t& need);

  std::optional<crucible::pd::Config> sender_;
  std::unique_ptr<crucible::pd::Receiver> receiver_;
  E& engine_;
  BatchMtpSlots* mtp_ = nullptr;
  bool session_replay_;
  const bool slot_resume_;
  const size_t checkpoint_bytes_;
  const size_t cut_bytes_;  // x4-tail: the cut buffer, 0 without joins
  const crucible::pd::Options pd_;
  const crucible::pd::Reserve pd_reserve_;
  // The zeroed pair and its owners. They free it also when the constructor throws, and after the tiers below end.
  struct FreeDevice { void operator()(float* buffer) const noexcept { HIP_OK_CLEANUP(hipFree(buffer)); } };
  const std::unique_ptr<float, FreeDevice> stk_memory_, carry_memory_;
  float* const stk_;
  float* const carry_;
  std::vector<std::unique_ptr<SlotCheckpointIO::Buffer>> buffers_;
  std::unique_ptr<SlotCheckpointIO::Buffer> cut_;
  std::array<std::optional<Held>, kMaxStreams> held_;
  std::array<size_t, kMaxStreams> expected_{};  // per slot: the bytes of the tail that its request may save (Expect)
  crucible::SlotBases<ConversationSnapshot, kMaxStreams> bases_;  // an earlier change
  // CRUCIBLE_LAZY_SHADOW=1 (a soak check): a lazy spill keeps the eager copy and the writer compares its pieces with it.
  const bool lazy_shadow_ = [] { const char* on = crucible::SwitchText("CRUCIBLE_LAZY_SHADOW"); return on && on[0] == '1'; }();
  std::array<std::vector<std::weak_ptr<crucible::LazySource>>, kMaxStreams> lazy_;  // (LazyTrack)
  crucible::BatchConversationCache<ConversationSnapshot> cache_;
  // Declared after cache_: it is destroyed first, so no writer job outlives the entries that it holds.
  std::unique_ptr<crucible::BatchDiskTier<ConversationSnapshot>> disk_;
  bool fork_points_ = false;  // SetForkPoints
  int fork_base_ = -1;  // the slot whose Release queued its tail to disk in this open (ForkPoint's base), or -1
  crucible::BatchReadQueue read_queue_;  // the waiting turns and the points that reads took
  uint64_t request_ = 0;  // the request whose open runs now (the log tag of restore and handover lines)
  crucible::DurableMemo<crucible::StateTenant> durable_;  // the miss ledger's disk probes (hooks.durable)
  double drained_ = -1;   // the miss ledger: seconds that releases waited for the writer since the last open (hooks.drained)
  const int rows_;
  // Per-tier counters: Lookup counts the host and disk tiers, BatchSession the slot tier (slot_served).
  crucible::BatchCacheCounters counters_;
};

// The member definitions, one header for each concern. Each includes this file, so it also stands alone.
#include "batch_prefix_hooks.h"
#include "batch_prefix_restore.h"
#include "batch_prefix_save.h"
#include "batch_prefix_disk.h"
