// BatchSession: token publication and the end of a request.
#pragma once
#include "batch_session.h"

namespace crucible {
// Publishes the tokens of one pass. With the paged pool, requests that end here go first, so that their pages serve
// the others; those then add their rows in admission order.
template <class E>
void BatchSession<E>::PublishOutputs(const std::vector<StepOutput>& outputs, std::vector<BatchEvent>& events) {
  std::vector<int> growing;
  std::map<int, const StepOutput*> by_slot;
  for (const StepOutput& output : outputs) {
    Request& state = *active_.at(output.id);
    if (kv_pool_ && !EndsWithin(state, output.tokens)) {
      growing.push_back(state.slot);
      by_slot[state.slot] = &output;
      continue;
    }
    state.decode += output.elapsed;
    // Read before Publish: a request that ends in this step loses its counters at its close.
    auto counts = output.speculative ? StepCounts(output.id) : std::nullopt;
    if (kv_pool_) FinishTailPageBeforeRelease(output.id, output.tokens);
    PublishTokens(output.id, output.tokens, counts, events);
  }
  if (!kv_pool_) return;
  for (const int slot : kv_pool_->ActiveSlotsByAdmitOrder(growing)) {
    const StepOutput& output = *by_slot.at(slot);
    if (!active_.contains(output.id)) continue;  // a peer's commit paused it
    active_.at(output.id)->decode += output.elapsed;
    auto counts = output.speculative ? StepCounts(output.id) : std::nullopt;
    if (CommitRows(output.id, output.tokens, counts, events)) PublishTokens(output.id, output.tokens, counts, events);
  }
}

// Adds the rows that a pass ran for tokens (the last published token, then all but the newest) to the paged pool.
// Returns whether the request still publishes them: a paused request does not, and a request at the pool limit has
// ended here.
template <class E>
bool BatchSession<E>::CommitRows(uint64_t id, std::span<const int> tokens, std::optional<BatchDraftCounts>& counts,
                                 std::vector<BatchEvent>& events) {
  const Request& state = *active_.at(id);
  const int slot = state.slot;
  const bool spec = state.spec;
  // The tenant of a request that opened in its thought names the thought's experts. After the thought the rows run with
  // the native ones, so their blocks must not serve a prompt of that tenant.
  if (state.PrivateDecode()) kv_pool_->StopSharing(slot);
  const size_t prev_tokens = kv_pool_->SlotTokenCount(slot);
  std::vector<int32_t> rows{state.last};
  rows.insert(rows.end(), tokens.begin(), tokens.end() - 1);
  const auto result = kv_pool_->CommitDecodeTokens(slot, rows);
  ApplyPausedSlots(result.paused_slots, events);
  if (result.outcome == QsaCommitOutcome::SelfPaused) return false;
  if (result.outcome == QsaCommitOutcome::SingleSessionCeiling) {
    PublishPoolLimit(id, tokens, std::move(counts), events);
    return false;
  }
  const size_t new_tokens = kv_pool_->SlotTokenCount(slot);
  MaybeSaveDecodeRecurrentCheckpoint(id, slot, spec, prev_tokens, new_tokens, new_tokens, /*turn_end=*/false);
  return true;
}

template <class E>
void BatchSession<E>::MaybeSaveDecodeRecurrentCheckpoint(uint64_t id, int slot, bool spec, size_t prev_tokens,
                                                         size_t committed_tokens, size_t live_tokens, bool turn_end) {
  if (!kv_pool_ || committed_tokens < kKvPageTokens) return;
  const size_t stride = turn_end ? kKvPageTokens : decode_checkpoint_interval_;
  if (stride == 0) return;
  const size_t boundary = (committed_tokens / stride) * stride;
  if (boundary <= prev_tokens) return;
  // Exact boundary with zero unfolded pending replay rows and live engine state at `boundary`:
  // always safe (including CRUCIBLE_EXACT=1 and non-folding slabs).
  if (live_tokens == boundary && CanSaveRecurrentCheckpoint(id, spec)) {
    kv_pool_->SaveRecurrentCheckpointAt(slot, boundary);
    return;
  }
  // Speculative decode crossing or landing on a checkpoint boundary with unfolded gpend rows
  // (or live state past `boundary`): fold pending rows into the host checkpoint copy when the
  // slab supports it and exact mode is off.
  if (!NumericsExact() && kv_pool_->SupportsPendingCheckpointFold()) {
    kv_pool_->SaveRecurrentCheckpointAt(slot, boundary);
  }
}

// When a finishing step completes the slot's already-allocated tail page (zero new pages needed),
// commit those rows and save the 64-token recurrent checkpoint before ReleaseSlot frees the slot.
template <class E>
void BatchSession<E>::FinishTailPageBeforeRelease(uint64_t id, std::span<const int> tokens) {
  if (!kv_pool_ || tokens.empty()) return;
  const Request& state = *active_.at(id);
  if (state.options.cache_control != "auto") return;
  const int slot = state.slot;
  const size_t prev_tokens = kv_pool_->SlotTokenCount(slot);
  if (prev_tokens == 0 || (prev_tokens % kKvPageTokens) == 0) return;
  const size_t boundary = ((prev_tokens / kKvPageTokens) + 1u) * kKvPageTokens;
  const size_t need_rows = boundary - prev_tokens;
  size_t emit_count = 0;
  size_t count = state.count;
  for (const int token : tokens) {
    if (DeadEnd(state, token)) return;
    ++emit_count;
    if (Stops(state, token) || ++count >= size_t(state.options.max_tokens)) break;
  }
  if (emit_count < need_rows) return;
  if (state.PrivateDecode()) kv_pool_->StopSharing(slot);
  if (kv_pool_->PagesNeededForSlotAppend(slot, need_rows) != 0) return;
  std::vector<int32_t> rows;
  rows.reserve(need_rows);
  rows.push_back(state.last);
  for (size_t i = 0; i + 1 < need_rows; ++i) rows.push_back(tokens[i]);
  const auto result = kv_pool_->CommitDecodeTokens(slot, rows, /*allow_preempt=*/false);
  if (result.outcome != QsaCommitOutcome::Ok) return;
  MaybeSaveDecodeRecurrentCheckpoint(id, slot, state.spec, prev_tokens, kv_pool_->SlotTokenCount(slot),
                                     prev_tokens + tokens.size(), /*turn_end=*/true);
}

// Publish stops at the first stop ID or the token limit, as serial generation trims its window. The first event
// carries the draft counters of the step.
template <class E>
void BatchSession<E>::PublishTokens(uint64_t id, std::span<const int> tokens, std::optional<BatchDraftCounts>& counts,
                                    std::vector<BatchEvent>& events) {
  for (const int token : tokens) {
    CheckToken(token);
    auto one = Publish(id, token);
    if (counts) one.front().step_draft = std::exchange(counts, std::nullopt);
    AppendEvents(events, std::move(one));
    if (!active_.contains(id)) return;
  }
}

template <class E>
std::vector<BatchEvent> BatchSession<E>::Publish(uint64_t id, int token) {
  Request& state = *active_.at(id);
  if (DeadEnd(state, token)) return EndDeadEnd(id);
  state.last = token;
  if (++state.count > 1) state.fork_outputs.reset();  // a decode row ran: no sibling can fork this state
  if (state.penalties.Active()) state.penalties.Add(token);
  state.phase = state.options.Next(state.phase, token);
  const bool stopped = Stops(state, token);
  const BatchEvent event{id, state.generation, token, false, stopped, state.options.ids.size(), state.count,
                         state.prefill, state.decode, state.cached,
                         kv_pool_ ? kv_pool_->CachedBytes() : (cache_.bytes ? cache_.bytes() : 0),
                         state.restore, state.capture, state.cache_shared};
  std::vector<BatchEvent> events{event};
  events.back().cache_tail = state.from_tail;
  events.back().logprobs = std::move(state.top);
  if (state.options.crucible_confidence) events.back().tok_conf = state.tok_conf;
  events.back().tail_replay = state.tail_replay;
  events.back().slot_resume = state.slot_resume;
  events.back().checkpoint_resume = state.from_checkpoint;
  events.back().frontier_copy = state.frontier_copy;
  events.back().end_resume = state.end_resumed;
  if (CanSaveTail(state.options)) state.generated.push_back(token);
  if (state.pause_at) state.output.push_back(token);
  if (stopped || state.count >= size_t(state.options.max_tokens)) {
    BatchEvent done = events.front();
    done.token.reset();
    done.logprobs.clear();
    done.done = true;
    done.cache_saved_tokens = state.saved_tokens;
    done.cache_save_refused = state.refused;
    done.cache_miss = state.diag.miss;
    done.closest_tokens = state.diag.shared;
    done.closest_age_s = state.diag.age_s;
    done.closest_outcome = state.diag.outcome;
    done.ledger = state.ledger;
    done.ledger_reported = state.ledger_set;
    done.handover_drain_s = state.handover_drain_s;
    done.slots_durable = state.slots_durable;
    done.slot_context = contexts_[size_t(state.slot)];
    done.rope = state.options.rope;
    done.rope_report = rope_setting_.allow != RopeMode::Plain;
    done.rope_counters = rope_counters_;
    const bool spec = state.spec;
    if (spec && spec_.stats) done.draft = spec_.stats(id);
    if (state.options.grammar) done.constraint = state.options.grammar->counts;
    events.push_back(done);
    if (CanSaveTail(state.options)) {
      const int replay = spec && spec_.replay ? spec_.replay(id) : 0;
      tails_.push_back({id, state.slot, std::move(state.options), std::move(state.generated), replay,
                        {state.from_tail && !state.from_checkpoint, state.tail_guarded, state.slot}});
    }
    const int slot = state.slot;  // the request ends here: its options can be gone
    if (kv_pool_) kv_pool_->ReleaseSlot(slot, kv_pool_->SlotTokenCount(slot), /*keep_in_cache=*/true);
    slot_used_[size_t(slot)] = ++resident_tick_;
    MarkSlotLoopIdle(slot);
    active_.erase(id);
    if (spec) spec_.close(id);
  } else if (state.pause_at && state.count >= state.pause_at) {
    state.held = true;
    BatchEvent held{id, state.generation};
    held.held = true;
    events.push_back(std::move(held));
  }
  return events;
}

// A request whose grammar has no legal token (constraint.h DeadEndToken): one error event in place of the stop
// sentinel, then the slot is free, as Close. Its tokens so far are published; no done event, no tail is saved.
template <class E>
std::vector<BatchEvent> BatchSession<E>::EndDeadEnd(uint64_t id) {
  const Request& state = *active_.at(id);
  BatchEvent failed{id, state.generation};
  failed.error = kConstraintDeadEndMessage;
  if (cache_.expect) cache_.expect(state.options, state.slot, 0);
  const int slot = state.slot;
  const size_t written = state.last >= 0 ? (kv_pool_ ? kv_pool_->SlotTokenCount(slot) : state.cursor) : state.cursor;
  if (kv_pool_) kv_pool_->ReleaseSlot(slot, written, /*keep_in_cache=*/true);
  slot_used_[size_t(slot)] = ++resident_tick_;
  MarkSlotLoopIdle(slot);
  const bool spec = state.spec;
  active_.erase(id);
  if (spec) spec_.close(id);
  return {failed};
}

template <class E>
void BatchSession<E>::ApplyPausedSlots(const std::vector<QsaPausedSlot>& paused, std::vector<BatchEvent>& events) {
  for (const auto& p : paused) {
    const auto found = active_.find(p.request_id);
    if (found == active_.end()) continue;
    const int slot = found->second->slot;
    const bool spec = found->second->spec;
    if (cache_.expect) cache_.expect(found->second->options, slot, 0);
    slot_used_[size_t(slot)] = ++resident_tick_;
    MarkSlotLoopIdle(slot);
    active_.erase(found);
    if (spec) spec_.close(p.request_id);
    BatchEvent ev{p.request_id, p.slot_generation};
    ev.paused = true;
    ev.pause_reason = p.reason.empty() ? std::string("kv_pool_lifo") : p.reason;
    events.push_back(std::move(ev));
  }
}

template <class E>
void BatchSession<E>::PublishPoolLimit(uint64_t id, std::span<const int> tokens, std::optional<BatchDraftCounts> counts,
                                       std::vector<BatchEvent>& events) {
  active_.at(id)->pause_at = 0;  // the request ends here, so it cannot wait for an append
  PublishTokens(id, tokens, counts, events);
  if (!active_.contains(id)) return;
  Request& state = *active_.at(id);
  BatchEvent done{id, state.generation, {}, true, false, state.options.ids.size(), state.count,
                  state.prefill, state.decode, state.cached, kv_pool_ ? kv_pool_->CachedBytes() : 0,
                  state.restore, state.capture, state.cache_shared};
  done.slot_context = contexts_[size_t(state.slot)];
  done.pool_limit = true;
  done.rope = state.options.rope;
  done.rope_report = rope_setting_.allow != RopeMode::Plain;
  done.rope_counters = rope_counters_;
  const bool spec = state.spec;
  if (spec && spec_.stats) done.draft = spec_.stats(id);
  if (state.options.grammar) done.constraint = state.options.grammar->counts;
  events.push_back(std::move(done));
  const int slot = state.slot;
  if (kv_pool_) kv_pool_->ReleaseSlot(slot, kv_pool_->SlotTokenCount(slot), /*keep_in_cache=*/true);
  slot_used_[size_t(slot)] = ++resident_tick_;
  MarkSlotLoopIdle(slot);
  active_.erase(id);
  if (spec) spec_.close(id);
}

template <class E>
void BatchSession<E>::Close(uint64_t id) {
  SettlePrompt();
  RequireHealthy();
  const auto found = active_.find(id);
  if (found == active_.end()) throw std::invalid_argument("request is not active");
  DeviceUpdate([&] {
    if (cache_.expect) cache_.expect(found->second->options, found->second->slot, 0);
    const int slot = found->second->slot;
    const size_t written = found->second->last >= 0
                               ? (kv_pool_ ? kv_pool_->SlotTokenCount(slot) : found->second->cursor)
                               : found->second->cursor;
    if (kv_pool_) kv_pool_->ReleaseSlot(slot, written, /*keep_in_cache=*/true);
    slot_used_[size_t(slot)] = ++resident_tick_;
    MarkSlotLoopIdle(slot);
    const bool spec = found->second->spec;
    active_.erase(found);
    if (spec) spec_.close(id);
  });
}

// Runs after the command's last publication and draft settle, so every stream holds its final state.
// The command's done events then report the tail saves and the cache they leave.
template <class E>
void BatchSession<E>::SaveTails(std::vector<BatchEvent>* events) {
  for (const auto& tail : tails_) {
    engine_.SelectStream(tail.slot);
    const uint64_t tried = CacheAttempts();
    // The tail is due now: the reserve helper must not pin a new share for this slot during its copy.
    if (cache_.expect) cache_.expect(tail.options, tail.slot, 0);
    const auto kept = cache_.tail(tail.options, tail.generated, tail.replay, tail.source);
    if (kept && kept->length >= tail.options.ids.size() &&
        kept->length - tail.options.ids.size() <= tail.generated.size()) {
      std::vector<int> tokens;
      tokens.reserve(kept->length);
      tokens.insert(tokens.end(), tail.options.ids.begin(), tail.options.ids.end());
      tokens.insert(tokens.end(), tail.generated.begin(),
                    tail.generated.begin() + std::ptrdiff_t(kept->length - tail.options.ids.size()));
      resident_[size_t(tail.slot)] = Resident{TokensAreKey(tail.options) ? std::move(tokens) : Key(tail.options, tokens),
                                              kept->replay, kept->guarded, ++resident_tick_, tail.options.tenant,
                                              RequestAddons(tail.options)};
    }
    if (events)
      for (auto& event : *events)
        if (event.done && event.request_id == tail.id)
          NoteSave(tried, event.cache_tail_tokens, event.cache_save_refused);
  }
  tails_.clear();
  // Decode steps without a done event skip the status read (it reads /proc/meminfo).
  if (!events || !cache_.status ||
      std::none_of(events->begin(), events->end(), [](const BatchEvent& event) { return event.done; })) return;
  const auto status = cache_.status();
  for (auto& event : *events) {
    if (!event.done) continue;
    event.cache_entries = status.entries;
    event.cache_bytes = status.bytes;
    event.cache_evictions = status.evictions;
    event.host_available = status.host_available;
    event.cache_pinned_bytes = status.pinned_bytes;
    // A worker that counts the cache tiers reports them: with the slot hook, never a bare mock.
    event.counters = status.counters;
    event.counters_reported = bool(cache_.slot_served);
    event.cache_reported = true;
  }
}

// Records the save that a hook just tried, if it tried one.
template <class E>
void BatchSession<E>::NoteSave(uint64_t tried, size_t& tokens, std::string& refused) const {
  if (!cache_.status) return;
  const auto status = cache_.status();
  if (status.attempts == tried) return;
  if (status.last.saved) tokens = std::max(tokens, status.last.tokens);
  else refused = status.last.refused;
}
}  // namespace crucible
