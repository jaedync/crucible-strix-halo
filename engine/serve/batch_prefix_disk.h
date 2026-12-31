// BatchPrefixCacheT: the disk tier behind the host cache.
#pragma once
#include "batch_prefix_cache.h"

// The disk tier. The identity of this process (binary, checkpoint, settings) names the directory, so another
// build never reads these states. Spills only queue; the writer and reader threads do the disk work.
template <class E>
void BatchPrefixCacheT<E>::OpenDisk(crucible::StateDiskOptions options, uint64_t host_reserve) {
  engine_.SelectStream(0);
  // Spills wait in host memory below the host reserve: at most half of it.
  options.queue_bytes = std::min<uint64_t>(options.queue_bytes, host_reserve / 2);
  // The block plan's geometry: the snapshot bytes around the QSA layers.
  options.block_head_bytes = ConversationStateIO::HeadBytes(engine_.ActiveSequence());
  options.block_tail_bytes = ConversationStateIO::kTailBytes;
  options.qsa_pool_bf16 = ConversationStateIO::StatePoolBf16(engine_.ActiveSequence());
  options.kv_layout = ConversationStateIO::StateKvLayout(engine_.ActiveSequence());
  auto disk = std::make_unique<crucible::BatchDiskTier<ConversationSnapshot>>(std::move(options),
                                                                              engine_.ActiveSequence().compact_state);
  if (!disk->Enabled()) return;
  disk_ = std::move(disk);
  // Staged reads count in the cache budget: every save makes room for them too. so does
  // the writer's queue, which holds the evicted snapshots in pinned memory until their writes end (the part above the
  // spill slack, BatchConversationCache::SetQueued). A read does not count it: the read waits until the writer frees
  // its victims (ReadRoom Wait) before it allocates.
  cache_.SetOutside([this] { return size_t(disk_->Disk().StagedBytes()); });
  cache_.SetQueued([this] { return size_t(cache_.Reading() ? 0 : disk_->Disk().QueuedBytes()); });
  // one MemAvailable floor for the saves, the spills and the direct spills, as for the reads; and the
  // queue may pin only so many bytes beyond the budget while a save allocates beside it.
  cache_.SetHostFloor(crucible::kStageKeepFree);
  cache_.SetSpillSlack(crucible::kSpillSlack);
  cache_.SetDirectMargin(crucible::kDirectMargin);
  std::fprintf(stderr, "conversation cache: host floor %llu MiB, spill slack %llu MiB\n",
               static_cast<unsigned long long>(cache_.HostReserve() >> 20),
               static_cast<unsigned long long>(crucible::kSpillSlack >> 20));
  cache_.SetSpill([this](std::span<const int> key, const crucible::ConversationPolicy& policy,
                         const std::shared_ptr<const Entry>& entry, int, uint64_t room) {
    return disk_->Spill(key, policy, entry, room, cache_.Reading());
  });
  // The miss ledger: whether a spilled state reached the disk, the refusal word, and the lost list of the last stop.
  disk_->Attach(cache_);
}

// A read larger than its usable entry budget uses temporary staging only. For smaller reads the host cache evicts
// as for a client prompt's save; a live resume point leaves when the read queue lets it go
// (BatchReadQueue::MayTakeFor: not the reader's own prefix; a point of a session in a slot only if the disk can hold
// it, StateDisk::MinTokens). Victims go to disk, and a victim that the disk refuses stays. Then the read room (StageRoom) keeps MemAvailable at
// kStageKeepFree or more. A turn behind the first (`queue.read` false) only says that it waits. Host work only: no
// device copy, no slot change.
template <class E>
crucible::BatchStage BatchPrefixCacheT<E>::Stage(const crucible::ServeRequest& r, size_t floor,
                                                 const crucible::BatchStageQueue& queue) {
  std::vector<int> storage;
  const auto key = crucible::BatchPromptKey(r, r.ids.size(), storage);
  const double now = crucible::GenerationNow();
  read_queue_.Saw(key, r.tenant, queue.position, now);
  const auto room_now = [&] {
    return crucible::StageRoom(disk_->Disk().StagedBytes(), HostAvailable(), cache_.HostReserve(),
                               disk_->Disk().UnallocatedReadBytes());
  };
  uint64_t room = room_now();
  const size_t below = std::max(floor, Peek(r));
  const auto status = disk_->StageWith(Query(r, key), below, [&](const crucible::StateMeta& meta) {
    if (!queue.read) return crucible::StageAdmit{0, "queued"};
    const auto behind = [&](std::span<const int> point, const crucible::ConversationPolicy& policy) {
      // Start plan B3: any live point (MayTake), not only one of a turn behind (Behind). b3-fix: a point of a session
      // in a slot too, through the disk, when it has the disk's minimum length (MayTakeFor).
      return read_queue_.MayTakeFor(point, policy.tenant, key, r.tenant, queue.position,
                                    queue.in_slot && queue.in_slot(point, policy.tenant), disk_->Disk().MinTokens());
    };
    // Fix 2 (cause.md items 7 and 8): a point leaves only when its state is on disk or queued (Took gives its tag);
    // a refused spill keeps the point in the cache (kept=1, no tag) and names the disk's reason.
    const auto taken = [&](std::span<const int> point, const crucible::ConversationPolicy& policy, size_t bytes,
                           bool spilled) {
      // With the point's own policy (its tenant): a state of the same tokens of another tenant does not keep this one.
      const bool out = spilled || disk_->Holds(point, policy);
      const char* disk = spilled ? "queued" : out ? "present" : "refused";
      const uint64_t tag = out ? read_queue_.Took(point, policy.tenant) : 0;
      std::fprintf(stderr, "state_disk host_evict tokens=%zu bytes=%zu reason=read_ahead disk=%s spill=%s kept=%d "
                   "tag=%llu position=%zu job=%llu\n", point.size(), bytes, disk,
                   crucible::StageReason(spilled ? "" : disk_->LastSpill()).c_str(), int(!out),
                   static_cast<unsigned long long>(tag), queue.position, static_cast<unsigned long long>(queue.job));
      return out;
    };
    // The eviction plans with the bytes that the disk writer will free (so a poll during the wait evicts no more)
    // and keeps kStageKeepFree; the guard then uses only memory that is free now (ReadRoom).
    auto& disk = disk_->Disk();
    const auto retention = meta.shared ? crucible::CacheRetention::Shared : crucible::CacheRetention::Session;
    if (!cache_.MakeRoom(meta.payload,
                         crucible::StageMakeRoomAvailable(HostAvailable(), disk.QueuedBytes(),
                                                          disk.UnallocatedReadBytes()),
                         behind, taken, crucible::kStageKeepFree, retention)) {
      const std::string_view refused = cache_.LastRefusal();
      if (refused == "spill") return crucible::StageAdmit{0, SpillRefusal(disk_->LastSpill())};
      return crucible::StageAdmit{0, refused == "host" ? "room" : cache_.LastRefusal()};
    }
    switch (crucible::ReadRoom(disk.StagedBytes(), HostAvailable(), cache_.HostReserve(), disk.UnallocatedReadBytes(),
                               disk.QueuedBytes(), meta.payload)) {
      case crucible::ReadRoomStep::Start: return crucible::StageAdmit{room = room_now()};
      case crucible::ReadRoomStep::Wait: return crucible::StageAdmit{room = room_now(), nullptr, true};
      case crucible::ReadRoomStep::Refuse: break;
    }
    return crucible::StageAdmit{room = room_now(), "room"};
  });
  std::fputs(crucible::StageLine(status, r.ids.size(), below, room, queue.job).c_str(), stderr);
  // `tag`: a read took this turn's host point earlier (host_evict tag=); the turn line carries it (state_disk_tag).
  // Start plan B1a: the best disk state's length also for a refused read, and what the read waits for.
  return {crucible::StageName(status.state), status.state == crucible::StageState::None ? 0 : status.tokens,
          crucible::StageReason(status.reason), read_queue_.TagOf(key, r.tenant), status.tokens,
          crucible::StageWaitCause(status)};
}

template <class E>
void BatchPrefixCacheT<E>::FlushToDisk(double seconds,
                                       const std::vector<std::tuple<int, int, crucible::SlotCheckpoint>>& frontiers) {
  if (!disk_) return;
  const double start = crucible::GenerationNow();
  const auto left = [&] { return std::max(0.0, seconds - (crucible::GenerationNow() - start)); };
  size_t slots = 0, skipped = 0, points = 0;
  // The Frontier points first: Pi's next turn resumes from them, not from the tail (LOW-4).
  for (const auto& [slot, index, point] : frontiers) {
    if (left() <= 0) break;
    engine_.SelectStream(slot);
    SequenceState& sequence = engine_.ActiveSequence();
    const auto state = crucible::BatchFrontierResume(point.hist.size(), point.frontier.boundary);
    if (!disk_->Skip(point.key, Policy(point.tenant), ConversationStateIO::BytesAt(engine_, sequence, state, point.hist.size(),
                                                                       stk_, carry_)).empty()) {
      ++skipped;
      continue;
    }
    try {
      const auto snapshot = SlotCheckpointIO::SaveFrom(engine_, sequence, Buffer(slot, index), point, state, stk_,
                                                       carry_, Base(slot));
      points += disk_->FlushOne(point.key, Policy(point.tenant), false, snapshot, left());
    } catch (const std::bad_alloc&) {
      std::fprintf(stderr, "state_disk flush slot=%d frontier=1 result=refused reason=memory\n", slot);
    }
  }
  for (int slot = 0; slot < kMaxStreams && left() > 0; ++slot) {
    const auto& held = held_.at(size_t(slot));
    if (!held || cache_.HoldsTail(held->key, Policy(held->tenant), held->state.replay)) continue;
    engine_.SelectStream(slot);
    SequenceState& sequence = engine_.ActiveSequence();
    // No device copy for a state whose file is on disk, or that the daily write budget refuses.
    const auto [stk, carry] = Pairs(held->state, slot);
    if (!disk_->Skip(held->key, Policy(held->tenant), ConversationStateIO::Bytes(engine_, sequence, held->state, stk, carry)).empty()) {
      ++skipped;
      continue;
    }
    try {
      const auto snapshot = SaveSlot(sequence, held->state, stk, carry, Base(slot));
      slots += disk_->FlushOne(held->key, Policy(held->tenant), held->guarded, snapshot, left());
    } catch (const std::bad_alloc&) {
      std::fprintf(stderr, "state_disk flush slot=%d result=refused reason=memory\n", slot);
    }
  }
  const size_t host = left() > 0 ? disk_->FlushHost(cache_) : 0;
  const bool drained = disk_->Drain(left());
  const auto stats = disk_->Disk().Stats();
  std::fprintf(stderr, "state_disk flush host=%zu slots=%zu skipped=%zu drained=%d seconds=%.3f written_bytes=%llu "
               "read_bytes=%llu present=%llu refused_daily=%llu day_written=%llu frontiers=%zu\n", host, slots, skipped,
               int(drained && disk_->Drain(0)), crucible::GenerationNow() - start,
               static_cast<unsigned long long>(stats.written_bytes), static_cast<unsigned long long>(stats.read_bytes),
               static_cast<unsigned long long>(stats.present), static_cast<unsigned long long>(stats.refused_daily),
               static_cast<unsigned long long>(disk_->Disk().DayWritten()), points);
  // The miss ledger (start plan B1a): every state leaves with the process. Its record says whether its file is on
  // disk now (a state that the flush did not write is lost by the stop), and the list goes to the side folder that
  // the next start reads. Host work only, after the flush and outside its time limit (well under a second).
  // One state_release line for each slot state: on disk now, or lost by the stop.
  const auto stopped = [&](const char* kind, int slot, std::span<const int> key, const crucible::StateTenant& tenant,
                           size_t prompt) {
    const auto policy = Policy(tenant);
    const uint64_t lineage = cache_.LineageOf(key, policy);
    const bool durable = disk_->Disk().Present(key, policy, disk_->Compact());
    cache_.NoteStop(key, policy, prompt, lineage, durable);
    std::fputs(crucible::ReleaseLine(kind, slot, key.size(), durable ? "disk_queued" : "lost", durable ? "" : "stop", 0,
                                     crucible::GenerationNow() - start, lineage).c_str(), stderr);
  };
  for (const auto& [slot, index, point] : frontiers) stopped("stop_frontier", slot, point.key, point.tenant, point.hist.size());
  for (int slot = 0; slot < kMaxStreams; ++slot)
    if (const auto& held = held_.at(size_t(slot))) stopped("stop_tail", slot, held->key, held->tenant, held->state.length);
  disk_->NoteStop(cache_);
  disk_->SaveLedger(cache_);
}

// Part B: another session's open drops the slot's points, and Release has just given up
// the tail `tail`. The general point (slot, index) goes to disk as a derived state: its full trunk blocks are the
// tail's (StateDisk::SpillDerived), so the host copies only the fixed state from the checkpoint buffer, the rows of
// the open block and the stacks (about 152 to 260 MB). It restores as a tail does (contract A). A refusal or a fault
// (any std::exception, review M2) loses only this point (speed only); the open goes on. Only a tail that this release
// queued now is a base (review M1): a tail that was on disk before may hold the bytes of another computation.
template <class E>
void BatchPrefixCacheT<E>::ForkPoint(int slot, int index, const crucible::SlotCheckpoint& point,
                                     std::span<const int> tail) {
  if (!disk_) return;
  const bool base_now = fork_base_ == slot;
  fork_base_ = -1;
  const double start = crucible::GenerationNow();
  const size_t length = point.hist.size();
  std::string result;
  size_t need = 0;
  try {
    result = ForkSpill(slot, index, point, tail, base_now, need);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "state_disk fork_fault slot=%d tokens=%zu error=%s\n", slot, length, error.what());
    result = "fault";
  }
  const bool queued = result == "queued";
  std::fputs(crucible::ReleaseLine("fork", slot, length, queued ? "disk_queued" : "lost", queued ? "" : result, need,
                                   crucible::GenerationNow() - start,
                                   cache_.LineageOf(point.key, Policy(point.tenant))).c_str(), stderr);
}

// ForkPoint's copy and spill: "queued" or the refusal word; `need` gets the host bytes that the copy takes.
template <class E>
std::string BatchPrefixCacheT<E>::ForkSpill(int slot, int index, const crucible::SlotCheckpoint& point,
                                            std::span<const int> tail, bool base_now, size_t& need) {
  SequenceState& sequence = engine_.ActiveSequence();
  const size_t length = point.hist.size();
  crucible::ConversationResume state;  // a tail-class state with no pending rows and no MTP rows
  state.length = length;
  const size_t blocks = length / std::max<size_t>(disk_->Disk().BlockRows(), 1);
  const auto derived = ConversationStateIO::DerivedIntervals(sequence, state, disk_->Disk().BlockRows(),
                                                             disk_->Disk().BlockHeadBytes(),
                                                             disk_->Disk().BlockTailBytes(), blocks);
  const size_t bytes = ConversationStateIO::BytesAt(engine_, sequence, state, length, stk_, carry_) +
                       crucible::kConversationPolicyBytes;
  need = bytes - std::min<size_t>(bytes, crucible::RangeBytes(derived));
  if (derived.empty()) return "policy";
  return disk_->SpillFork(point.key, Policy(point.tenant), point.guarded, tail, base_now, blocks, need,
                          cache_.DirectRoom(HostAvailable()),
                          [&] { return SlotCheckpointIO::SaveDerived(engine_, sequence, Buffer(slot, index), point, state,
                                                                     stk_, carry_, derived); });
}
