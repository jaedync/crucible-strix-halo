// BatchPrefixCacheT: what a slot gives to the host cache.
#pragma once
#include "batch_prefix_cache.h"

namespace crucible {
// Text already has the right key. Only image rows need substitutions in a separate buffer.
inline std::span<const int> BatchPromptKey(const ServeRequest& request, size_t count, std::vector<int>& storage) {
  const auto tokens = std::span<const int>(request.ids).first(count);
  if (request.images.empty()) return tokens;
  storage = RequestCacheKey(request, tokens);
  return storage;
}
}  // namespace crucible

// The next request on `slot` overwrites its tail ("One copy"). The host saves that
// state now unless it holds it already. The stream is unchanged since Tail truncated and kept it, so these are the
// bytes that Tail would have saved. A request that continues from the tail repeats it: the save is trusted.
template <class E>
void BatchPrefixCacheT<E>::Release(int slot, bool resumed) {
  fork_base_ = -1;  // set below only when this release queues the tail to disk (ForkPoint's base, review M1)
  cache_.ClearResident(slot);
  auto held = std::move(held_.at(size_t(slot)));
  held_.at(size_t(slot)).reset();
  if (!held || cache_.HoldsTail(held->key, Policy(held->tenant), held->state.replay)) return;
  SequenceState& sequence = engine_.ActiveSequence();
  const double start = crucible::GenerationNow();
  const auto [stk, carry] = Pairs(held->state, slot);
  const size_t bytes = ConversationStateIO::Bytes(engine_, sequence, held->state, stk, carry) +
                       crucible::kConversationPolicyBytes;
  const size_t evictions = cache_.Evictions();
  const auto base = Base(slot);
  const auto share = Share(sequence, held->state, bytes, base);
  const bool saved = cache_.CaptureTail(held->key, Policy(held->tenant), bytes, SaveAvailable(),
                                        [&] { return SaveSlot(sequence, held->state, stk, carry, base); },
                                        held->trusted || resumed, held->guarded, false, held->hist, share);
  if (!saved) cache_.NoteRefused(held->key, Policy(held->tenant), held->state.length);  // the tail's prompt is its turn's start
  const auto status = cache_.Status();
  std::fprintf(stderr, "session_replay spill slot=%d tokens=%zu replay=%d resumed=%d saved=%d refused=%s evicted=%zu "
               "bytes=%zu cache_bytes=%zu copy_bytes=%zu shared_bytes=%zu seconds=%.6f\n", slot, held->state.length,
               held->state.replay, int(resumed), int(saved), saved ? "-" : status.last.refused.c_str(),
               cache_.Evictions() - evictions, bytes, cache_.Bytes(), cache_.CopyBytes(), SharedOf(share, bytes),
               crucible::GenerationNow() - start);
  // Start plan B1a: one line for each state that leaves a slot, with where it went.
  const uint64_t lineage = cache_.LineageOf(held->key, Policy(held->tenant));
  const auto released = [&](const char* outcome) {
    std::fputs(crucible::ReleaseLine("tail", slot, held->state.length, outcome, saved ? "" : status.last.refused, bytes,
                                     crucible::GenerationNow() - start, lineage).c_str(), stderr);
  };
  if (saved) return released("host");
  // the full blocks of the tail stay on the device and the disk writer reads them in chunks. The host holds
  // the rest of the state only (about 250 MB at 128K tokens), not the 3 to 5 GB snapshot that the old direct spill
  // pinned until its write ended. this holds for
  // a handover too. The next request overwrites the slot at once, so the release waits (bounded) until the writer
  // has read the device rows (crucible::kHandoverDrainSeconds); when the bound passes, the write is lost as before.
  if (disk_) {
    const auto plan = ConversationStateIO::PlanLazy(sequence, held->state, disk_->Disk().BlockRows(),
                                                    disk_->Disk().BlockHeadBytes(), disk_->Disk().BlockTailBytes());
    const auto spill = crucible::PlanReleaseSpill(resumed, true, plan.bytes, kLazyMinBytes);
    if (spill.lazy) {
      const bool queued = Direct(slot, held->key, Policy(held->tenant), held->state.length, held->guarded, bytes, share,
                                 [&] { return SaveLazy(slot, sequence, held->state, stk, carry, plan); }, plan.bytes);
      if (queued) fork_base_ = slot;
      if (spill.drain_seconds > 0 && queued) {
        const double waited = crucible::GenerationNow();
        const bool drained = crucible::DrainHandover(spill, queued, [&](double seconds) { return disk_->Drain(seconds); });
        drained_ = std::max(drained_, 0.0) + (crucible::GenerationNow() - waited);
        std::fprintf(stderr, "state_disk handover_drain slot=%d tokens=%zu drained=%d seconds=%.6f\n", slot, held->state.length,
                     int(drained), crucible::GenerationNow() - waited);
      }
      return released(queued ? "disk_queued" : resumed ? "resident" : "lost");
    }
  }
  const bool queued = Direct(slot, held->key, Policy(held->tenant), held->state.length, held->guarded, bytes, share,
                             [&] { return SaveSlot(sequence, held->state, stk, carry, base); });
  if (queued) fork_base_ = slot;
  released(queued ? "disk_queued" : resumed ? "resident" : "lost");
}

// A save that leaves the full blocks on the device (ConversationStateIO::SaveLazy). The slot's base does not hold it.
template <class E>
std::shared_ptr<const ConversationSnapshot> BatchPrefixCacheT<E>::SaveLazy(int slot, SequenceState& sequence,
                                                                           const crucible::ConversationResume& state,
                                                                           float* stk, float* carry,
                                                                           const ConversationStateIO::LazyPlan& plan) {
  const auto source = std::make_shared<crucible::LazySource>(crucible::DeviceLazyReader(), plan.rows);
  auto snapshot = ConversationStateIO::SaveLazy(engine_, sequence, state, stk, carry, plan, source, lazy_shadow_);
  LazyTrack(slot, source);
  return snapshot;
}

// the session frontier at `cursor` stays in the slot. Shared frontiers stay
// host copies (other sessions restore them). A full-window request that warmed its MTP rows keeps its host copy
// with them (a checkpoint holds target state only; LOW-1).
template <class E>
bool BatchPrefixCacheT<E>::KeepFrontier(const crucible::ServeRequest& r, size_t cursor,
                                        const std::function<bool(const crucible::SlotFrontier&)>& keep) {
  if (r.cache_control == "bypass") return false;
  for (const auto& frontier : crucible::BatchCacheFrontiers(r.ids.size(), size_t(r.cache_prefix_tokens), rows_,
                                                            size_t(r.shared_prefix_tokens))) {
    if (frontier.position != cursor) continue;
    // HIGH-1: off the 128-row grid (--prefill 0, or rows that are not a multiple of 128) the host
    // copy could not be made later, so the host copies it now.
    if (frontier.retention != crucible::CacheRetention::Session || !crucible::SlotFrontierGrid(cursor, rows_))
      return false;
    if (MtpHistory(r) && mtp_->Live(Slot(), cursor)) return false;
    std::vector<int> storage;
    const auto below = crucible::BatchPromptKey(r, cursor, storage);
    // Asked before the marks below, as Capture asks it before Admit.
    const crucible::SlotFrontier meta{size_t(r.cache_prefix_tokens), frontier.speculative,
                                      cache_.ProvenBelow(below, Policy(r.tenant))};
    if (!keep(meta)) return false;
    cache_.KeepInSlot(below, Policy(r.tenant), frontier.speculative);
    std::fprintf(stderr, "slot_frontier keep slot=%d tokens=%zu speculative=%d\n", Slot(), cursor,
                 int(frontier.speculative));
    return true;
  }
  return false;
}

// HIGH-1: an open writes over the slot's Frontier point (another session, a reset, a host restore): its host copy,
// as a Capture at its position would save it, with its speculative and proven flags (MEDIUM-3). The rows below
// the point are the slot's own and the fixed state is in the checkpoint buffer (SlotCheckpointIO::SaveFrom). A
// refused copy loses the state (speed only); the open goes on.
template <class E>
void BatchPrefixCacheT<E>::Handover(int slot, int index, const crucible::SlotCheckpoint& point) {
  SequenceState& sequence = engine_.ActiveSequence();
  const double start = crucible::GenerationNow();
  const size_t length = point.hist.size();
  const auto state = crucible::BatchFrontierResume(length, point.frontier.boundary);
  const size_t bytes = ConversationStateIO::BytesAt(engine_, sequence, state, length, stk_, carry_) +
                       crucible::kConversationPolicyBytes;
  const size_t evictions = cache_.Evictions();
  const auto base = Base(slot);
  const auto share = Share(sequence, state, bytes, base);
  const crucible::CacheFrontier frontier{length, crucible::CacheRetention::Session, point.frontier.speculative};
  const auto save = [&] {
    auto snapshot = SlotCheckpointIO::SaveFrom(engine_, sequence, Buffer(slot, index), point, state, stk_, carry_, base);
    // The slot holds the snapshot's rows. A base with more rows stays: it shares more with the tail save next.
    if (!base.snapshot || base.rows <= length) bases_.Hold(slot, snapshot);
    return snapshot;
  };
  const bool saved = cache_.Capture(point.key, Policy(point.tenant), frontier, bytes, SaveAvailable(), save, point.hist,
                                    share, point.frontier.proven);
  if (!saved) cache_.NoteRefused(point.key, Policy(point.tenant), point.hist.size());
  // Numeric fields only (a test script sums them). copy_bytes: the bytes that the device copied (not the cache's copy class).
  // `request`: the open that wrote over the point (fix 2, item 10).
  std::fprintf(stderr, "slot_frontier_handover slot=%d tokens=%zu speculative=%d saved=%d evicted=%zu bytes=%zu "
               "copy_bytes=%zu shared_bytes=%zu cache_bytes=%zu seconds=%.6f request=%llu\n", slot, length,
               int(point.frontier.speculative), int(saved), cache_.Evictions() - evictions, bytes,
               saved ? bytes - SharedOf(share, bytes) : 0, saved ? SharedOf(share, bytes) : 0, cache_.Bytes(),
               crucible::GenerationNow() - start, static_cast<unsigned long long>(request_));
  const bool queued = !saved && Direct(slot, point.key, Policy(point.tenant), length, false, bytes, share, save);
  std::fputs(crucible::ReleaseLine("frontier", slot, length, saved ? "host" : queued ? "disk_queued" : "lost",
                                   saved ? "" : cache_.Status().last.refused, bytes, crucible::GenerationNow() - start,
                                   cache_.LineageOf(point.key, Policy(point.tenant))).c_str(), stderr);
}

// x4-tail: `from` (the cut buffer) holds the fixed state at `cursor` while the slot holds later rows.
template <class E>
void BatchPrefixCacheT<E>::Capture(const crucible::ServeRequest& r, size_t cursor,
                                   const SlotCheckpointIO::Buffer* from) {
  if (r.cache_control == "bypass") return;
  for (const auto& frontier : crucible::BatchCacheFrontiers(r.ids.size(), size_t(r.cache_prefix_tokens), rows_,
                                                            size_t(r.shared_prefix_tokens))) {
    if (frontier.position != cursor) continue;
    auto state = crucible::BatchFrontierResume(cursor, size_t(r.cache_prefix_tokens));
    // A full-window request saves its MTP rows when it warmed the whole prefix (else target state, same key).
    const int slot = Slot();
    if (const auto held = MtpHistory(r) ? mtp_->Live(slot, cursor) : std::nullopt) {
      state.mpos = held->Mpos();
      state.have_carry = true;
    }
    const auto [stk, carry] = Pairs(state, slot);
    SequenceState& sequence = engine_.ActiveSequence();
    const size_t bytes = (from ? ConversationStateIO::BytesAt(engine_, sequence, state, cursor, stk, carry)
                               : ConversationStateIO::Bytes(engine_, sequence, state, stk, carry)) +
                         crucible::kConversationPolicyBytes;
    const size_t evictions = cache_.Evictions(), superseded = cache_.SupersededEvictions();
    const auto base = Base(slot);
    const auto save = [&] {
      if (!from) return SaveSlot(sequence, state, stk, carry, base);
      // Handover's rule: the slot holds the snapshot's rows; a base with more rows stays.
      crucible::SlotCheckpoint point;
      point.hist.assign(r.ids.begin(), r.ids.begin() + std::ptrdiff_t(cursor));
      auto snapshot = SlotCheckpointIO::SaveFrom(engine_, sequence, *from, point, state, stk, carry, base);
      if (!base.snapshot || base.rows <= cursor) bases_.Hold(slot, snapshot);
      return snapshot;
    };
    std::vector<int> storage;
    const auto prefix = crucible::BatchPromptKey(r, cursor, storage);
    const auto tokens = std::span<const int>(r.ids).first(cursor);
    const auto share = Share(sequence, state, bytes, base);
    const bool saved = cache_.Capture(prefix, Policy(r.tenant), frontier, bytes, SaveAvailable(), save, tokens, share);
    if (!saved) {
      cache_.NoteRefused(prefix, Policy(r.tenant));
      if (frontier.retention == crucible::CacheRetention::Session && !frontier.speculative)
        Direct(slot, prefix, Policy(r.tenant), cursor, false, bytes, share, save);
    }
    // Eviction trace for the retention policy check.
    std::fprintf(stderr, "cache_capture tokens=%zu class=%s saved=%d evicted=%zu superseded_evicted=%zu cache_bytes=%zu\n",
                 cursor, frontier.retention == crucible::CacheRetention::Shared ? "shared" : "session", int(saved),
                 cache_.Evictions() - evictions, cache_.SupersededEvictions() - superseded, cache_.Bytes());
  }
}

// Session replay (G15): save the finished request's state through its last published token but one. The rule is
// ConversationTailState, shared with serial serve: a window cut by a stop or limit is truncated, not skipped.
// A tail of a replayed turn is trusted: it replaces the older states of its branch. With a guard (reasoning, or a
// continuation job) it is trusted only when the replayed tail was guarded too, which shows that this client sends
// the reasoning back. Any other tail is speculative until a later prompt repeats it. Returns the tail state that
// the slot keeps for the next turn, saved or not.
template <class E>
std::optional<crucible::BatchResident> BatchPrefixCacheT<E>::Tail(const crucible::ServeRequest& r,
                                                                  std::span<const int> generated, int pending,
                                                                  crucible::BatchTailSource source) {
  const auto kept = crucible::ConversationTailState(engine_.Length(), r.ids.size(), generated.size(), pending);
  if (!kept) {
    std::fprintf(stderr, "session_replay skip length=%zu generated=%zu replay=%d\n", size_t(engine_.Length()),
                 generated.size(), pending);
    return std::nullopt;
  }
  const size_t logical = kept->length;
  const int replay = kept->replay;
  if (engine_.Length() > logical) engine_.Truncate(logical);
  SequenceState& sequence = engine_.ActiveSequence();
  std::vector<int> hist(r.ids);
  hist.insert(hist.end(), generated.begin(), generated.end() - 1);
  crucible::ConversationResume state;
  state.length = logical;
  state.replay = replay;
  state.next_id = generated.back();
  const int slot = Slot();
  const double start = crucible::GenerationNow();
  // A full-window tail keeps the MTP history up to its last row (the slot keeps it too, for slot resume).
  if (const auto held = MtpHistory(r) ? mtp_->Settle(slot, logical) : std::nullopt) {
    state.mpos = held->Mpos();
    state.have_carry = true;
  } else if (mtp_ && !MtpHistory(r)) {
    mtp_->Restored(slot, std::nullopt);  // the slot's MTP rows no longer match its target rows
  }
  const auto [stk, carry] = Pairs(state, slot);
  const size_t bytes = ConversationStateIO::Bytes(engine_, sequence, state, stk, carry) +
                       crucible::kConversationPolicyBytes;
  const bool guarded = r.cache_tail == "guard";
  const bool trusted = source.replayed && (!guarded || source.guarded);
  // With slot resume the slot keeps this state, so the host copy takes only free room (Release saves it later).
  const bool resident = slot_resume_ && source.slot >= 0;
  const size_t evictions = cache_.Evictions();
  auto key = Key(r, hist);
  const auto base = Base(slot);
  const auto share = Share(sequence, state, bytes, base);
  const bool saved = cache_.CaptureTail(key, Policy(r.tenant), bytes, SaveAvailable(),
                                        [&] { return SaveSlot(sequence, state, stk, carry, base); },
                                        trusted, guarded, resident, hist, share, r.ids.size());
  if (!saved) cache_.NoteRefused(key, Policy(r.tenant), r.ids.size());
  if (resident) {
    cache_.SetResident(source.slot, key, replay, Policy(r.tenant));
    held_.at(size_t(source.slot)) = Held{std::move(hist), std::move(key), state, trusted, guarded, r.tenant};
  }
  std::fprintf(stderr, "session_replay tail tokens=%zu replay=%d saved=%d trusted=%d evicted=%zu bytes=%zu "
               "cache_bytes=%zu copy_bytes=%zu shared_bytes=%zu seconds=%.6f\n", logical, replay, int(saved),
               int(trusted), cache_.Evictions() - evictions, bytes, cache_.Bytes(), cache_.CopyBytes(),
               SharedOf(share, bytes), crucible::GenerationNow() - start);
  // A resident copy stays in its slot: Release saves it, or sends it to disk, when the slot needs the room.
  if (!saved && !resident)
    Direct(slot, key, Policy(r.tenant), logical, guarded, bytes, share,
           [&] { return SaveSlot(sequence, state, stk, carry, base); });
  return crucible::BatchResident{logical, replay, guarded};
}

// a tail save that pinned new chunks on the device worker stopped every decoder (0.19 s at 32K, 0.65 s at
// 128K). The pool's helper pins the tails of the decoding slots while they decode, so the save takes idle chunks.
// It stays inside the pinned limit (the cache budget) and leaves the host reserve free.
template <class E>
void BatchPrefixCacheT<E>::Expect(const crucible::ServeRequest& r, int slot, size_t rows) {
  // less the chunks that the save shares with the state that the slot holds now.
  const size_t whole = rows ? ConversationStateIO::SaveBytes(engine_.ActiveSequence(), rows, MtpHistory(r)) : 0;
  const size_t shared = rows ? ConversationStateIO::SharedBytes(engine_.ActiveSequence(), rows, Base(slot)) : 0;
  expected_.at(size_t(slot)) = whole > shared ? whole - shared : 0;
  ReserveExpected();
}

template <class E>
void BatchPrefixCacheT<E>::ReserveExpected() {
  const uint64_t floor = cache_.HostReserve() + crucible::SnapshotChunkPool::kChunkBytes;
  crucible::SnapshotChunkPool::Instance().Reserve(std::accumulate(expected_.begin(), expected_.end(), pd_reserve_.pinned),
                                                  [floor] { return crucible::AvailableHostMemory().value_or(0) >= floor; },
                                                  pd_reserve_.receiver);
}

// x4-tail: the copies that put the selected slot's spans at `position` into the
// cut buffer in Save's layout, and the buffer's metadata as Save at `position` after a launch from `window_start`
// would set it (the engine checks each source and runs each copy once).
template <class E>
std::vector<crucible::PrefillCutCopy> BatchPrefixCacheT<E>::CutPrepare(size_t position, size_t window_start) {
  std::vector<crucible::PrefillCutCopy> copies;
  size_t offset = 0;
  for (const auto& span : SlotCheckpointIO::Spans(engine_.ActiveSequence(), position)) {
    if (offset + span.bytes > cut_->bytes) throw std::logic_error("prefill cut buffer is too small");
    copies.push_back({span.pointer, cut_->device + offset, span.bytes});
    offset += span.bytes;
  }
  // any position; Spans lists the pool block of a position off the 128-position grid.
  if (!crucible::RetainedPrefix::FromFields({position, position, window_start, 0}, cut_->retained))
    throw std::logic_error("prefill cut needs a position after its window start");
  cut_->position = position;
  cut_->saved_bytes = offset;
  cut_->pool_bf16 = ConversationStateIO::StatePoolBf16(engine_.ActiveSequence());
  cut_->kv_layout = ConversationStateIO::StateKvLayout(engine_.ActiveSequence());
  return copies;
}

// x4-tail: a slot frontier from the cut buffer, the bytes that checkpoint_save would copy at the cut.
template <class E>
void BatchPrefixCacheT<E>::CutSave(SlotCheckpointIO::Buffer& buffer) {
  size_t used = 0;
  for (const auto& span : SlotCheckpointIO::Spans(engine_.ActiveSequence(), cut_->position)) used += span.bytes;
  if (used != cut_->saved_bytes || cut_->pool_bf16 != ConversationStateIO::StatePoolBf16(engine_.ActiveSequence()) ||
      cut_->kv_layout != ConversationStateIO::StateKvLayout(engine_.ActiveSequence()))
    throw std::runtime_error("snapshot state layout changed");
  if (used > buffer.bytes - buffer.tail) throw std::logic_error("slot checkpoint buffer is too small");
  buffer.saved_bytes = 0;
  HIP_OK(hipMemcpyAsync(buffer.device, cut_->device, used, hipMemcpyDeviceToDevice, 0));
  buffer.position = cut_->position;
  buffer.retained = cut_->retained;
  buffer.saved_bytes = used;
  buffer.pool_bf16 = cut_->pool_bf16;
  buffer.kv_layout = cut_->kv_layout;
}
