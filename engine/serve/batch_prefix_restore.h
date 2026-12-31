// BatchPrefixCacheT: what an open restores, from the host, the disk, a PD peer or another slot.
#pragma once
#include "batch_prefix_cache.h"

template <class E>
crucible::BatchRestore BatchPrefixCacheT<E>::Restore(const crucible::ServeRequest& r,
                                                     const std::shared_ptr<crucible::pd::Ready>& item) {
  // Every host restore writes the slot, so the slot's MTP history is gone unless the restore brings it back.
  if (mtp_) mtp_->Restored(Slot(), std::nullopt);
  bases_.Clear(Slot());  // the open reset the slot; a restore below sets the base again
  LazyEnd(Slot());
  if (item) {
    crucible::BatchRestore hit{r.ids.size()};
    hit.tier = crucible::BatchCacheTier::Host;
    hit.pd_outputs = std::make_shared<const crucible::PromptOutputs>(
        crucible::PromptOutputs{item->greedy,item->logits,r.spec > 0});
    const double start = crucible::GenerationNow();
    if (r.spec) {
      const auto held = crucible::PdPromptHistory(r, item->snapshot->resume);
      const int slot = Slot();
      ConversationStateIO::Restore(engine_, engine_.ActiveSequence(), *item->snapshot,
                                   mtp_->Stacks(slot), mtp_->Carry(slot));
      mtp_->Restored(slot, held);
      bases_.Hold(slot, item->snapshot);
    } else {
      RestoreSnapshot(item->snapshot);
    }
    std::fprintf(stderr, "PD restore rows=%zu ms=%.6f\n", r.ids.size(),
                 (crucible::GenerationNow() - start) * 1000);
    return hit;
  }
  crucible::BatchRestore miss;
  miss.tier = crucible::BatchCacheTier::Host;
  if (r.ids.size() < 2) {
    miss.diag.miss = "too_short";
    return miss;
  }
  std::vector<int> storage;
  const auto key = crucible::BatchPromptKey(r, r.ids.size(), storage);
  if (disk_) read_queue_.Opened(key, r.tenant);
  if (r.cache_control != "auto") {
    // The client asked for no cache (`cache_control` bypass or guard); the read-ahead queue still notes the open.
    crucible::BatchRestore skipped = MissedReadAhead(key, r.tenant, 0);
    skipped.tier = crucible::BatchCacheTier::Host;
    skipped.diag.miss = "bypass";
    return skipped;
  }
  std::shared_ptr<const Entry> entry;
  const crucible::BatchRestore restored = Lookup(r, key, entry);
  MissedReadAhead(key, r.tenant, restored.tokens);
  // A replay miss by the prompt's own tokens: counts only, so the line is safe on user traffic.
  if (session_replay_)
    if (const auto missed = cache_.MissedTail(key, Policy(r.tenant), entry.get()))
      std::fputs(crucible::SessionReplayDivergenceLine(r.ids.size(), restored.tokens, *missed).c_str(), stderr);
  return restored;
}

// `key`: the prompt's cache key (BatchPromptKey).
template <class E>
crucible::BatchRestore BatchPrefixCacheT<E>::Lookup(const crucible::ServeRequest& r, std::span<const int> key,
                                                    std::shared_ptr<const Entry>& entry) {
  // A disk state that a stage step read, when it is longer than the host cache's state. The device copy is the
  // same as a host restore: the bytes are the bytes that Save wrote.
  if (disk_) {
    // The dedicated producer accepts one request at a time, with no HTTP
    // scheduler to issue read-ahead. Use the ordinary tier admission and
    // policy checks. A slow or failed disk read falls back to prefill.
    if (sender_) {
      using namespace std::chrono;
      const auto until = steady_clock::now() + seconds(1);
      while (Stage(r, 0, {}).state == "reading" && steady_clock::now() < until)
        std::this_thread::sleep_for(milliseconds(5));
    }
    const auto ready = disk_->Take(Query(r, key), Peek(r));
    if (ready.snapshot) {
      const double start = crucible::GenerationNow();
      RestoreSnapshot(ready.snapshot);
      disk_->Consume(ready);
      const auto& meta = ready.meta;
      std::fprintf(stderr, "state_disk restore tokens=%zu tail=%d bytes=%llu seconds=%.6f tag=%llu request=%llu\n",
                   meta.key.size(), int(!meta.resume.prompt_only), static_cast<unsigned long long>(meta.payload),
                   crucible::GenerationNow() - start,
                   static_cast<unsigned long long>(read_queue_.Restored(meta.key, r.tenant)),
                   static_cast<unsigned long long>(request_));
      counters_.Count(crucible::BatchCacheTier::Disk, meta.key.size());
      crucible::BatchRestore hit = meta.resume.prompt_only
          ? crucible::BatchRestore{meta.key.size(), meta.shared}
          : crucible::BatchRestore{meta.key.size(), false, ready.snapshot->resume.replay, true, false, meta.guarded};
      hit.tier = crucible::BatchCacheTier::Disk;
      return hit;
    }
    counters_.Count(crucible::BatchCacheTier::Disk, 0);  // the disk tier held nothing longer than the host state
  }
  if (session_replay_)
    if (const auto tail = entry = cache_.FindTail(key, Policy(r.tenant))) {
      RestoreSnapshot(tail->snapshot);
      counters_.Count(crucible::BatchCacheTier::Host, tail->snapshot->hist.size());
      std::fprintf(stderr, "cache_lookup tier=host result=hit tokens=%zu tail=1 closest=0 age_s=0.000 request=%llu "
                   "reason=none\n", tail->snapshot->hist.size(), static_cast<unsigned long long>(request_));
      crucible::BatchRestore hit{tail->snapshot->hist.size(), false, tail->snapshot->resume.replay, true, false,
                                 tail->guarded};
      hit.tier = crucible::BatchCacheTier::Host;
      return hit;
    }
  // Stop one row early: the final prompt row must run to produce the first token's logits.
  // A bounded MTP window that restores past its warm-up start warms up from the restored length.
  entry = cache_.Find(key, Policy(r.tenant), size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r), rows_);
  if (entry) {
    const size_t tokens = entry->snapshot->hist.size();
    RestoreSnapshot(entry->snapshot);
    counters_.Count(crucible::BatchCacheTier::Host, tokens);
    std::fprintf(stderr, "cache_lookup tier=host result=hit tokens=%zu tail=0 closest=0 age_s=0.000 request=%llu "
                 "reason=none\n", tokens, static_cast<unsigned long long>(request_));
    crucible::BatchRestore hit{tokens, entry->retention == crucible::CacheRetention::Shared};
    hit.tier = crucible::BatchCacheTier::Host;
    return hit;
  }
  // The host held nothing for this prompt: name why, and count the lookup.
  counters_.Count(crucible::BatchCacheTier::Host, 0);
  const auto diag = cache_.Diagnose(key, Policy(r.tenant), size_t(r.cache_prefix_tokens), crucible::BatchRestoreLimit(r),
                                   rows_, session_replay_);
  std::fprintf(stderr, "cache_lookup tier=host result=miss tokens=0 tail=0 closest=%zu age_s=%.3f request=%llu "
               "reason=%s\n", diag.shared, diag.age_s, static_cast<unsigned long long>(request_),
               diag.miss ? diag.miss : "unknown");
  crucible::BatchRestore miss;
  miss.tier = crucible::BatchCacheTier::Host;
  miss.diag = diag;
  if (!miss.diag.miss) miss.diag.miss = "unknown";
  return miss;
}

// The slot still holds the tail `resident`, which this prompt repeats. The host cache restores only a longer tail
// (or the same tokens with other pending rows); otherwise the slot state is the state a restore would write.
template <class E>
crucible::BatchRestore BatchPrefixCacheT<E>::Resume(const crucible::ServeRequest& r, crucible::BatchResident resident) {
  std::vector<int> storage;
  const auto key = crucible::BatchPromptKey(r, r.ids.size(), storage);
  if (const auto tail = cache_.FindTail(key, Policy(r.tenant))) {
    const auto& snapshot = *tail->snapshot;
    if (crucible::HostTailFirst(snapshot.hist.size(), snapshot.resume.replay, resident)) {
      RestoreSnapshot(tail->snapshot);
      return {snapshot.hist.size(), false, snapshot.resume.replay, true, false, tail->guarded};
    }
  } else {
    cache_.Touch(key, Policy(r.tenant));  // no host tail was hit: keep the session live
  }
  // The slot keeps its tail and the MTP history that Settle left with it.
  std::fprintf(stderr, "slot_resume tokens=%zu replay=%d\n", resident.length, resident.replay);
  return {resident.length, false, resident.replay, true, true, resident.guarded};
}

// frontier-copy: the open on the selected (target) slot missed the host, and
// another slot holds Frontier point (from, index) for its prefix. SlotCheckpointIO::CopyTo writes the target the
// device state that a host snapshot of that point (as Handover saves it) and its restore write, slot to slot (fc-d2d):
// the host keeps no bytes, the copy needs no cache room and evicts nothing, and the target holds no base. A refusal
// (0) leaves the open to the host restore.
template <class E>
crucible::BatchRestore BatchPrefixCacheT<E>::FrontierCopy(const crucible::ServeRequest& r, int from, int index,
                                                          const crucible::SlotCheckpoint& point) {
  const int target = Slot();
  const double start = crucible::GenerationNow();
  // W1: only a point of the request's own tenant is copied (BatchSession::Donor picks no other). Checked
  // before any write; the open then takes the host path.
  if (point.tenant != r.tenant) return 0;
  // As a slot Frontier load (checkpoint_load): a host frontier hit is a whole pool block and prefill chunk with no
  // pending rows (design section 2). Checked before any write.
  if (!crucible::SlotFrontierGrid(point.hist.size(), rows_, point.replay))
    throw std::logic_error("slot frontier resume needs a grid point with no pending rows");
  // As Restore: every host restore writes the slot, so its MTP history and base are gone.
  if (mtp_) mtp_->Restored(target, std::nullopt);
  bases_.Clear(target);
  LazyEnd(target);
  // The session selects the target again on every exit; this guard covers the hook alone.
  const struct Reselect { E& engine; int slot; ~Reselect() { engine.SelectStream(slot); } } reselect{engine_, target};
  engine_.SelectStream(from);
  SequenceState& donor = engine_.ActiveSequence();
  engine_.SelectStream(target);
  SequenceState& sequence = engine_.ActiveSequence();
  const size_t length = point.hist.size();
  const auto state = crucible::BatchFrontierResume(length, point.frontier.boundary);
  const size_t bytes = ConversationStateIO::BytesAt(engine_, donor, state, length, stk_, carry_) +
                       crucible::kConversationPolicyBytes;
  const size_t evictions = cache_.Evictions();
  const char* reason = nullptr;
  const double copy = crucible::GenerationNow();
  // Only an allocation may fall back: CopyTo makes its host lists before its first write to the target. Any other
  // failure poisons the worker, as a failed host restore does.
  try {
    SlotCheckpointIO::CopyTo(engine_, donor, Buffer(from, index), point, state, stk_, carry_, sequence);
  } catch (const std::bad_alloc&) {
    reason = "memory";
  }
  const double copied = reason ? 0 : crucible::GenerationNow() - copy;
  // A Frontier hit keeps the session live, as a slot Frontier load does.
  if (!reason) cache_.Touch(point.key, Policy(point.tenant));
  // Fixed identifiers and numbers only; the fields of the host copy, so the parsers do not change. copy_bytes: the
  // snapshot bytes that the device copied slot to slot (shared_bytes 0: no host chunks).
  std::fprintf(stderr, "slot_frontier_copy slot=%d from=%d tokens=%zu speculative=%d result=%s reason=%s evicted=%zu "
               "bytes=%zu copy_bytes=%zu shared_bytes=%zu cache_bytes=%zu pinned_bytes=%zu copy_seconds=%.6f "
               "seconds=%.6f\n", target, from, length, int(point.frontier.speculative), reason ? "refused" : "hit",
               reason ? reason : "none", cache_.Evictions() - evictions, bytes, reason ? 0 : bytes, size_t(0),
               cache_.Bytes(), crucible::SnapshotChunkPool::Instance().PinnedBytes(), copied,
               crucible::GenerationNow() - start);
  if (reason) return 0;
  return length;
}

// Header point: the first prefill command of a cold request on the selected (target) slot
// copies checkpoint (from, index) of another slot, whose rows below the point stay as they are while it runs. Device to
// device, no host stage and no cache room (SlotCheckpointIO::CopyPointTo). Returns the point's length, 0 for no copy.
template <class E>
size_t BatchPrefixCacheT<E>::PointCopy(const crucible::ServeRequest& r, int from, int index,
                                       const crucible::SlotCheckpoint& point) {
  const int target = Slot();
  // Twin prompts (CRUCIBLE_TWIN): an End point too, with the MTP carry that its outputs name (as checkpoint_load).
  const bool end = point.kind == crucible::CheckpointKind::End;
  if (point.tenant != r.tenant || (point.kind != crucible::CheckpointKind::Pre && !end) || point.replay != 0) return 0;
  if (target == from) return 0;
  // As a checkpoint load: a restore writes the slot, so its MTP history, base and lazy disk reads are gone.
  if (mtp_) mtp_->Restored(target, std::nullopt);
  bases_.Clear(target);
  LazyEnd(target);
  const struct Reselect { E& engine; int slot; ~Reselect() { engine.SelectStream(slot); } } reselect{engine_, target};
  engine_.SelectStream(from);
  SequenceState& donor = engine_.ActiveSequence();
  engine_.SelectStream(target);
  SequenceState& sequence = engine_.ActiveSequence();
  SlotCheckpointIO::CopyPointTo(donor, Buffer(from, index), point, sequence);
  if (end && mtp_ && point.outputs && point.outputs->carry) {
    CopyCarry(Buffer(from, index), target, false);
    mtp_->RestoredCarry(target);
  }
  return point.hist.size();
}
