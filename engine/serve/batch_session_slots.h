// BatchSession: the slot of a request and the states that a slot keeps.
#pragma once
#include "batch_session.h"

namespace crucible {
template <class E>
BatchStage BatchSession<E>::Stage(const ServeRequest& request, size_t position, bool read, uint64_t job) const {
  RequireHealthy();
  if (!cache_.stage || request.ids.size() < 2) return {};
  if (!request.pd_ticket.empty()) {
    if (!cache_.pd_skip_stage || request.cache_control != "refresh" ||
        cache_.pd_skip_stage(request, position == 0 && read)) return {};
    // Mirror Open on a missing claim. The ordinary scheduler polls this
    // asynchronous disk read without holding up other decode work.
    ServeRequest retry = request;
    retry.pd_ticket.clear();
    retry.cache_control = "auto";
    return Stage(retry, position, read, job);
  }
  if (request.cache_control != "auto") return {};
  const PromptMatches prompt = Matches(request);
  size_t floor = 0;
  for (int slot = 0; slot < slots_; ++slot) {
    if (Resumable(slot, request, prompt)) floor = std::max(floor, resident_[size_t(slot)]->key.size());
    if (cache_.checkpoint_load)
      if (const auto best = BestPoint(slot, request, prompt)) floor = std::max(floor, checkpoints_.At(slot, *best).hist.size());
  }
  // The slots' (tenant, key) pairs, made only when a read must evict: the held states and the running requests' prompts.
  std::optional<std::vector<std::pair<StateTenant, std::vector<int>>>> slot_keys;
  const auto in_slot = [&](std::span<const int> prefix, const StateTenant& tenant) {
    if (!slot_keys) {
      slot_keys.emplace();
      for (const auto& held : resident_)
        if (held) slot_keys->emplace_back(held->tenant, held->key);
      for (const auto& [id, state] : active_)
        slot_keys->emplace_back(state->options.tenant, Key(state->options, state->options.ids));
    }
    return std::any_of(slot_keys->begin(), slot_keys->end(), [&](const auto& held) {
      return held.first == tenant && prefix.size() <= held.second.size() &&
             std::equal(prefix.begin(), prefix.end(), held.second.begin());
    });
  };
  return cache_.stage(request, floor, BatchStageQueue{position, read, in_slot, job});
}

// The smallest free slot class that holds the prompt and all requested tokens; the frontend mirrors this rule.
// Within the class, a returning session takes the slot that still holds its tail, else its own older slot when the
// prompt repeats almost all of that state; then an empty slot; then a slot that shares more than the system prompt
// (its own older slot); else the slot left longest ago, so other sessions keep their states.
template <class E>
int BatchSession<E>::FreeSlot(const ServeRequest& request, const PromptMatches& prompt) const {
  int best = -1;
  std::tuple<int, size_t, uint64_t> best_key{};
  for (int slot = 0; slot < slots_; ++slot) {
    bool used = false;
    for (const auto& [id, state] : active_) used |= state->slot == slot;
    if (used || !RequestFitsContext(request.ids.size(), request.max_tokens, contexts_[slot])) continue;
    const auto rank = Affinity(slot, request, prompt);
    if (best < 0 || contexts_[slot] < contexts_[best] || (contexts_[slot] == contexts_[best] && rank > best_key))
      best = slot, best_key = rank;
  }
  if (best < 0) throw RecoverableOpenError("no free sequence slot holds this request; retry after a close");
  return best;
}

// `prompt`: the request's prompt key. Only the tail's own tenant and matching addons resume it.
template <class E>
bool BatchSession<E>::Resumable(int slot, const ServeRequest& request, const PromptMatches& prompt) const {
  const auto& held = resident_[size_t(slot)];
  return held && request.cache_control == "auto" && held->tenant == request.tenant &&
         held->addons == RequestAddons(request) && held->key.size() < prompt.Size() && prompt.StartsWith(held->key);
}

template <class E>
std::tuple<int, size_t, uint64_t> BatchSession<E>::Affinity(int slot, const ServeRequest& request,
                                                            const PromptMatches& prompt) const {
  const auto& held = resident_[size_t(slot)];
  if (held && Resumable(slot, request, prompt)) return {4, held->key.size(), 0};
  // A slot checkpoint that the prompt repeats is the session's own older state (with the pick rule of Checkpoint).
  const auto best = request.cache_control == "auto" ? BestPoint(slot, request, prompt) : std::nullopt;
  const size_t point = best ? checkpoints_.At(slot, *best).hist.size() : 0;
  // a tail of another tenant shares nothing with this prompt, so its slot ranks as the slot left longest ago.
  // merge-pen review L1: a bypass request uses no state, so it ranks as another tenant: an empty slot first, then
  // the smallest loss, then the oldest. It must not take the slot that holds the session's state.
  const bool checkpoint = point > size_t(request.shared_prefix_tokens);
  const uint64_t size_bonus = held ? std::min<uint64_t>(held->key.size() / 32768u, 8u) * 8u : 0;
  // Keep checkpoint and small-tail affinity. For size-protected tails, use the scheduler's half-length
  // rule: shared role tokens alone do not make a short helper a continuation of a large session.
  size_t common = 0;
  if (held && (checkpoint || !size_bonus || held->key.size() <= 2 * prompt.Size()) &&
      request.cache_control != "bypass" && held->tenant == request.tenant && held->addons == RequestAddons(request))
    common = prompt.Shared(held->key);
  if (checkpoint) return {3, std::max(point, common), 0};
  // A shared header favors an empty slot or a small tail over losing a large resident.
  const bool header_point = exact_resume_ && header_min_ && point >= header_min_;
  // a slot that holds only a Frontier point is not empty (HIGH-1). Among the slots that other sessions
  // left, the smallest loss goes first (the Frontier point that the handover must copy), then the oldest.
  const size_t loss = checkpoints_.FrontierLength(slot);
  const size_t keep = std::numeric_limits<size_t>::max() - loss;
  if (!held) return loss ? std::tuple<int, size_t, uint64_t>{0, keep, std::numeric_limits<uint64_t>::max() - slot_used_[size_t(slot)]}
                         : std::tuple<int, size_t, uint64_t>{2, header_point ? point : 0, 0};
  if (common > size_t(request.shared_prefix_tokens) && common >= held->key.size() - held->key.size() / 16)
    return {3, common, 0};
  if (common > size_t(request.shared_prefix_tokens)) return {1, common, 0};
  if (header_point && held->key.size() <= kHeaderSlotTail) return {1, point, 0};
  const uint64_t eff_used = held->used + size_bonus;
  return {0, keep, std::numeric_limits<uint64_t>::max() - eff_used};
}

// The slot checkpoint to resume from, when it is longer than what the host cache would restore.
// `prompt`: the request's prompt key.
template <class E>
std::optional<int> BatchSession<E>::Checkpoint(int slot, const ServeRequest& request,
                                               const PromptMatches& prompt) const {
  if (!cache_.checkpoint_load || !cache_.restore || request.cache_control != "auto") return std::nullopt;
  const auto best = BestPoint(slot, request, prompt);
  if (!best || (cache_.peek && cache_.peek(request) >= checkpoints_.At(slot, *best).hist.size())) return std::nullopt;
  return best;
}

// the end of the bulk rows in the cold plan of a prompt of `length` rows. A prompt of 4,096 k + t rows
// (k >= 1, t in 1..8) ends in a small-row launch of t rows (PrefillLaunchRows), which no bulk launch may take.
template <class E>
size_t BatchSession<E>::BulkEnd(size_t length) const {
  const int step = engine_.PrefillRows();
  if (step <= kPrefillJoinSmallRows || length <= size_t(step)) return length;
  const size_t tail = length % size_t(step);
  return tail >= 1 && tail <= size_t(kPrefillJoinSmallRows) ? length - tail : length;
}

// MEDIUM-2: a Frontier point resumes only where the host rule (Find) would restore a host frontier of its length,
// so the slot and the host give the same restore for one prompt.
template <class E>
std::optional<int> BatchSession<E>::BestPoint(int slot, const ServeRequest& request,
                                              const PromptMatches& prompt) const {
  const AddonSet addons = RequestAddons(request);
  return BestPoint(slot, request, prompt, [&](const SlotCheckpoint& point) {
    return point.addons == addons && PointFits(request, prompt.Size(), point);
  });
}

// The longest point of `slot` that starts the prompt and that `accept` takes.
template <class E>
template <class Accept>
std::optional<int> BatchSession<E>::BestPoint(int slot, const ServeRequest& request, const PromptMatches& prompt,
                                              Accept accept) const {
  return checkpoints_.Best(slot, prompt.Key(), request.tenant, accept,
                           [&](const std::vector<int>& point) { return prompt.StartsWith(point); });
}

// The resume rules for one point of a prompt of `length` tokens (BestPoint, and the header donors of another slot).
template <class E>
bool BatchSession<E>::PointFits(const ServeRequest& request, size_t length, const SlotCheckpoint& point) const {
  if (point.addons != RequestAddons(request)) return false;
  // Exact resume: an End point off the core grid is not a prefill state of a longer prompt (resume-exact);
  // a prompt that repeats it whole still resumes there (fix A).
  // an End point that resumes as bulk rows (BulkResumes) is exact off the grid too.
  // a Pre point is off the grid now (PreEndPoint), and 8 new rows or fewer run the small-row kernels
  // where the cold prompt runs bulk rows (its own Pre cut leaves more than 8), so a point of either kind needs
  // a multiple of the QSA tile rows and more than 8 new rows; the next older point (a Pre point) serves.
  // the new rows before the cold plan's small-row tail (BulkEnd) must be more than 8, and an End point
  // must hold bulk rows only: a prompt of 8 rows or fewer, or one that ended in a small-row tail, ran those rows
  // with the small-row kernels, which a longer cold prompt runs as bulk rows.
  const size_t at = point.hist.size();
  // Whole-prompt End resume for a speculative request requires the prompt's MTP carry.
  if (at == length && request.spec > 0 && request.max_tokens > 1 && !(point.outputs && point.outputs->carry))
    return false;
  // a core point (bulk rows, no head) that leaves 8 rows or fewer
  // before the end of the cold plan's bulk rows would run them with the small-row kernels where cold runs bulk
  // rows. The point is refused; the next older point or the host cache serves.
  if (!exact_resume_ && (point.kind == CheckpointKind::End || point.kind == CheckpointKind::Pre) &&
      point.replay == 0 && at < length && BulkResumes(at, length) && BulkEnd(length) > at &&
      BulkEnd(length) - at <= size_t(kMaxRows))
    return false;
  if (exact_resume_ && (point.kind == CheckpointKind::End || point.kind == CheckpointKind::Pre) &&
      at < length &&
      !(point.replay == 0 && BulkEnd(length) > at + size_t(kMaxRows) &&
        (point.kind == CheckpointKind::Pre ? at % size_t(kQsaUnionTileRows) == 0 : EndExtends(at))))
    return false;
  return point.kind != CheckpointKind::Frontier || (cache_.frontier_fits && cache_.frontier_fits(request, point));
}

// x4-tail: `from_cut`: the state at `cursor` is in the cut buffer (a joined launch passed it), not in the slot.
template <class E>
bool BatchSession<E>::KeepFrontierAt(Request& state, size_t cursor, bool from_cut) {
  if (!FrontiersOn() || state.options.cache_control == "bypass" || (from_cut && !cache_.cut_save)) return false;
  return cache_.frontier(state.options, cursor, [&](const SlotFrontier& meta) {
    const std::span<const int> below(state.options.ids.data(), cursor);
    auto key = Key(state.options, below);
    const AddonSet addons = RequestAddons(state.options);
    const auto pick = checkpoints_.FrontierVictim(state.slot, key, state.owner, state.options.tenant, addons);
    if (!pick.held && !pick.index) return false;
    if (pick.held) {
      // The slot holds this state already; a confirmed frontier confirms it (LOW-3).
      if (!meta.speculative) checkpoints_.Confirm(state.slot, *pick.index);
    } else {
      if (from_cut) cache_.cut_save(state.slot, *pick.index);
      else cache_.checkpoint_save(state.slot, *pick.index);
      checkpoints_.Store(state.slot, *pick.index, {std::vector<int>(below.begin(), below.end()), std::move(key), 0,
                                                   false, CheckpointKind::Frontier, state.owner, meta,
                                                   state.options.tenant, nullptr, state.cold_plan, addons});
    }
    state.saved_tokens = std::max(state.saved_tokens, cursor);
    return true;
  });
}

// HIGH-1: the Frontier points that this open would drop go to the host first, the longest first. The open keeps
// them (Keep, below) only on a slot resume (every point lies below the tail), unless `resume` restores a host tail
// instead, or on a checkpoint load at or above them. A reset, a host restore or another session keeps none.
template <class E>
void BatchSession<E>::GuardFrontiers(int slot, const ServeRequest& request,
                                     const std::optional<BatchResident>& resident, std::optional<int> point) {
  if (!FrontiersOn()) return;
  size_t keep = 0;
  if (resident) keep = cache_.resume_host && cache_.resume_host(request, *resident) ? 0 : SIZE_MAX;
  else if (point) keep = checkpoints_.At(slot, *point).hist.size();
  for (const int index : checkpoints_.Frontiers(slot))
    if (checkpoints_.At(slot, index).hist.size() > keep) cache_.handover(slot, index, checkpoints_.At(slot, index));
}

// Part B: the open drops the slot's points above what it keeps (GuardFrontiers' rule). The
// longest End, Pre or Grid point below the released tail `tail` that gains enough over the disk goes to disk. A fork
// point is speed only: a fault in it (review M2) loses the point and must not poison the batch (DeviceUpdate).
template <class E>
void BatchSession<E>::GuardForkPoint(int slot, const ServeRequest& request,
                                     const std::optional<BatchResident>& resident, std::optional<int> point,
                                     const Resident& tail) {
  size_t keep = 0;
  if (resident) keep = cache_.resume_host && cache_.resume_host(request, *resident) ? 0 : SIZE_MAX;
  else if (point) keep = checkpoints_.At(slot, *point).hist.size();
  const auto floor = [&](size_t rows) { return cache_.fork_floor(std::span<const int>(tail.key.data(), rows), tail.tenant); };
  try {
    if (const auto index = PickForkPoint(checkpoints_, slot, tail.key, tail.tenant, keep, floor, fork_rule_, tail.addons))
      cache_.fork_point(slot, *index, checkpoints_.At(slot, *index), tail.key);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "batch fork_point lost slot=%d tokens=%zu error=%s\n", slot, tail.key.size(), error.what());
  }
}

// Returns whether it saved a point (false: no checkpoints, a bypass request, or the slot holds that state).
// `cut`: the point is the cut buffer's state at that position (cut_save), not the slot's state at the cursor.
template <class E>
bool BatchSession<E>::SaveCheckpoint(Request& state, CheckpointKind kind, int replay, bool guarded,
                                     std::shared_ptr<const PromptOutputs> outputs, size_t cut) {
  if (!cache_.checkpoint_save || state.options.cache_control == "bypass" || (cut && !cache_.cut_save)) return false;
  const std::span<const int> below(state.options.ids.data(), cut ? cut : state.cursor);
  const size_t boundary = KeepBoundary(state);
  // Review M1 (cache-thinkcap): a continuation's End point that does not extend (EndExtends) resumes only the
  // continuation prompt, which no client sends. Its save would take the buffer of the continuation's Pre point (the
  // first job's point below the boundary stays: Victim), and the client's next prompt with the reasoning resumes there.
  if (boundary && exact_resume_ && kind == CheckpointKind::End && !cut && !EndExtends(below.size())) return false;
  auto key = Key(state.options, below);
  const AddonSet addons = RequestAddons(state.options);
  const auto victim = checkpoints_.Victim(state.slot, key, kind, state.owner, state.options.tenant, boundary, addons);
  if (!victim) return false;
  // Row 6: with its own Pre point in the slot, a request's End point does not evict
  // another request's point (the point it resumed from: a branch point of the chat). The Pre point serves its next
  // turn and an identical re-send (64 rows more than the End point); the branch point serves an edit or a second
  // follow-up of the earlier prompt, which would else prefill the whole prompt.
  if (exact_resume_ && kind == CheckpointKind::End && !cut && checkpoints_.DisplacesBase(state.slot, *victim, state.owner))
    return false;
  if (cut) cache_.cut_save(state.slot, *victim);
  else cache_.checkpoint_save(state.slot, *victim);
  checkpoints_.Store(state.slot, *victim, {std::vector<int>(below.begin(), below.end()), std::move(key),
                                           replay, guarded, kind, state.owner, {}, state.options.tenant,
                                           std::move(outputs), state.cold_plan && replay == 0, addons});
  return true;
}
}  // namespace crucible
