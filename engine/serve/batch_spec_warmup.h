// BatchSpecDecoderT: the draft state of a request from its open to the end of its prompt.
#pragma once
#include "batch_spec_decoder.h"

// Every pending pair but the newest enters the MTP cache. The newest stack becomes the carry: the next prompt row is
// the token that follows it, so the warm-up of the new rows continues the history as one more prompt chunk.
template <class E>
void BatchSpecDecoderT<E>::Extend(uint64_t id, int slot, const crucible::ServeRequest& r, size_t live) {
  State& s = states_.at(id);
  const bool same_tenant = (s.tenant == r.tenant);
  std::optional<Kept> kept;
  if (!s.dflash && !s.mtp_off && !s.mtp_needs_reset) {
    s.lead = 0;
    if (!s.ctoks.empty()) Trim(s, 1);
    Copy(carry_[slot], stk_[slot], kWide);
    kept = Kept{s.mpos, s.origin, s.mtp_restarts};
  }
  held_.at(size_t(slot)).reset();
  Open(id, slot, r, live, kept, true, same_tenant);
}

template <class E>
void BatchSpecDecoderT<E>::Open(uint64_t id, int slot, const crucible::ServeRequest& r, size_t cached,
                                const std::optional<Kept>& kept, bool extending, bool same_tenant) {
  State state;
  state.slot = slot; state.spec = crucible::SpanDraftDepth(r.spec, crucible::NeuralSpanRows(engine_.SpanRows())); state.draft_q = float(r.draft_q);
  state.ids = std::make_shared<const std::vector<int>>(r.ids);
  state.stops = r.stop_ids;
  state.sampling = r.sampling; state.phases = r; state.phase = r.Initial();
  state.penalties = crucible::sampling::RequestPenalties(r.ids, r.sampling, r, kVocab);
  // The serve default (7, server/backend.py LOOKUP_DEPTH) copies up to span - 1 tokens in a solo step.
  state.copy = crucible::CopySpan(r.lookup, engine_.SpanRows());
  state.lookup = state.copy.Depth(); state.lookup_min = r.lookup_min;
  state.value = r.draft_value != 0; state.tally.detail = r.draft_detail != 0;
  state.grammar = r.grammar; state.tenant = r.tenant;
  if (r.lookup) {
    // A mode can derive a nonzero tenant from an omitted wire key. Require both partitions.
    if (r.cache_control == "auto" && r.cache_tail == "auto") state.suffix_owner = {r.wire_tenant, r.tenant};
    // A closed request leaves empty tables in its slot. The minimum sets the table layout.
    auto& spare = spare_history_.at(size_t(slot));
    state.history = spare && spare->MinMatch() == r.lookup_min ? std::move(*spare) : crucible::LookupIndex(r.lookup_min);
    spare.reset();
    if constexpr (requires { engine_.TokenClasses(); }) {
      state.history.AppendSharedPrompt(state.ids, &engine_.TokenClasses());
    } else {
      state.history.Append(r.ids);
    }
  }
#ifdef QWEN4_MODEL_TARGET
  if (engine_.HasDFlash2()) {
    // Keep existing DFlash2 KV only on same-tenant Extend when the draft window ends right at `cached`.
    if (!extending || !same_tenant || !engine_.DFlashExtend(slot, int(r.ids.size()), int(cached)))
      engine_.DFlashStart(slot, int(r.ids.size()));
    state.dflash = true; state.mtp_off = true; state.value = false;
    // HTTP API defaults omitted draft_q to kDefaultDraftQ (0.30, MTP default); route default DFlash2
    // requests through the calibrated Logistic Dinkelbach verify-width selector (kDFlashDefaultDraftQ).
    if (std::fabs(r.draft_q - double(crucible::kDefaultDraftQ)) < 1e-6) {
      state.draft_q = crucible::kDFlashDefaultDraftQ;
    }
    state.mtp_start = r.ids.size();
    state.cached = cached;
    states_[id] = std::move(state);
    return;
  }
#endif
  state.mtp_start = DraftWarmupStart(r.ids.size(), r.mtp_prefix);
  const auto held = std::exchange(held_.at(size_t(slot)), std::nullopt);
  const bool restored_carry = std::exchange(restored_carry_.at(size_t(slot)), false);
  closed_.at(size_t(slot)).reset();
  if (kept) {
    state.mpos = kept->mpos;
    state.origin = kept->origin;
    state.mtp_restarts = kept->restarts;
    state.have_carry = state.continued = true;
    state.mtp_start = std::min(state.mtp_start, cached);  // the warm-up window must not leave a gap in the history
  } else if (!r.pd_ticket.empty() && cached == r.ids.size()) {
    // A complete PD prompt resumes without another Chunk. First must see the
    // transferred last-row carry, even for a one-row bounded window.
    if (!held || held->length != cached || held->origin < state.mtp_start || held->origin >= cached)
      throw std::logic_error("missing paired MTP state for PD resume");
    state.mpos = held->Mpos();
    state.origin = held->origin;
    state.have_carry = true;
    state.continued = true;
  } else if (crucible::MtpContinues(r, cached, held)) {
    // The restore wrote the MTP history of the whole prefix and its carry: the warm-up continues from there.
    state.mpos = held->Mpos();
    state.have_carry = true;
    state.continued = true;
  } else if (restored_carry && cached == r.ids.size()) {
    // Whole-prompt End checkpoint resume: checkpoint_load / PointCopy already restored carry_[slot].
    if (cached) engine_.ResetMtp();
    state.origin = std::max(cached, state.mtp_start);
    state.have_carry = true;
  } else {
    // A restored target-only prefix starts a fresh MTP warm-up, as RunGen does after a restore.
    if (cached) engine_.ResetMtp();
    Zero(carry_[slot], kWide);
    state.origin = std::max(cached, state.mtp_start);
  }
  state.cached = cached;
  states_[id] = std::move(state);
}

// x4-tail: a joined launch warms once per grid chunk, from the launch start, so
// the MTP calls, positions and carry rows are those of the launches without joins (each held one grid chunk of
// warm-up rows at most).
template <class E>
void BatchSpecDecoderT<E>::Chunk(State& s, size_t start, int rows, bool bulk) {
  if (s.dflash) return;
  if (!bulk || rows <= engine_.PrefillRows()) return ChunkRows(s, start, rows, bulk, 0);
  for (const auto& [offset, count] : crucible::PrefillGridPieces(rows, engine_.PrefillRows()))
    ChunkRows(s, start + size_t(offset), count, bulk, offset);
}

// `offset`: the rows of the launch before `start` (the bulk stacks hold the whole launch).
template <class E>
void BatchSpecDecoderT<E>::ChunkRows(State& s, size_t start, int rows, bool bulk, int offset) {
  const int start_row = DraftWarmupRow(start, rows, s.mtp_start);
  if (start_row >= rows) return;
  float* stk = stk_[s.slot];
  float* carry = carry_[s.slot];
  const int warm_rows = rows - start_row;
  float* source = engine_.H() + size_t(start_row) * kWide;
  if (bulk) {
    // A bulk chunk's stacks stay in the engine's padded buffer, not in H().
    if (warm_rows > engine_.PrefillRows()) std::abort();  // PromptStacks() holds one grid chunk
    engine_.CopyPrefillStacks(engine_.PromptStacks(), offset + start_row, warm_rows);
    source = engine_.PromptStacks();
  }
  const int pairs = warm_rows - 1 + int(s.have_carry);
  if (pairs > 0) FitMtp(s, pairs, 1);
  // A long warm-up (a large or full MTP window) runs in one bulk pass (mtp_bulk.h); the 8-row loop is skipped.
  const bool warmed = bulk && pairs > 0 &&
      engine_.MtpWarm(s.have_carry ? carry : nullptr, source, s.ids->data() + start + start_row + (s.have_carry ? 0 : 1),
                      pairs, s.mpos);
  if (warmed) s.mpos += pairs;
  for (int p = 0; p < pairs && !warmed; p += kMaxRows) {
    const int count = std::min(kMaxRows, pairs - p);
    const int first = p == 0 && s.have_carry ? 1 : 0;
    if (first) Copy(stk, carry, kWide);
    const int source_row = p - int(s.have_carry) + first;
    if (count > first) Copy(stk + size_t(first) * kWide, source + size_t(source_row) * kWide, size_t(count - first) * kWide);
    std::vector<int> tokens;
    for (int j = 0; j < count; ++j) tokens.push_back((*s.ids)[start + start_row + p + j + (s.have_carry ? 0 : 1)]);
    if (!bulk) Copy(carry, source + size_t(warm_rows - 1) * kWide, kWide);
    // Prompt warm-up populates only the MTP KV cache; no caller reads draft logits here.
    engine_.Mtp(stk, tokens.data(), count, s.mpos, false);
    s.mpos += count;
  }
  if (bulk || pairs == 0) Copy(carry, source + size_t(warm_rows - 1) * kWide, kWide);
  s.have_carry = true;
}

// Multi-slot prefill batch variant: copies only this span's warm_rows (<= 1024 <= PrefillRows()) from PrefillH(R).
// When skip_warm is true (high-concurrency AR mode), copies only the final carry row and defers MTP reset until drafting resumes.
template <class E>
void BatchSpecDecoderT<E>::ChunkFromPromptStacks(State& s, size_t start, int rows, int offset, bool skip_warm) {
  if (s.dflash) return;
  if (skip_warm) {
    engine_.CopyPrefillStacks(carry_[s.slot], offset + rows - 1, 1);
    s.have_carry = true;
    if (!s.mtp_needs_reset) {
      s.mtp_needs_reset = true;
      ++s.mtp_restarts;
    }
    return;
  }
  const int start_row = DraftWarmupRow(start, rows, s.mtp_start);
  if (start_row >= rows) return;
  float* stk = stk_[s.slot];
  float* carry = carry_[s.slot];
  const int warm_rows = rows - start_row;
  if (warm_rows > engine_.PrefillRows()) std::abort();
  engine_.CopyPrefillStacks(engine_.PromptStacks(), offset + start_row, warm_rows);
  float* const source = engine_.PromptStacks();
  const int pairs = warm_rows - 1 + int(s.have_carry);
  if (pairs > 0) FitMtp(s, pairs, 1);
  const bool warmed = pairs > 0 &&
      engine_.MtpWarm(s.have_carry ? carry : nullptr, source, s.ids->data() + start + start_row + (s.have_carry ? 0 : 1),
                      pairs, s.mpos);
  if (warmed) s.mpos += pairs;
  for (int p = 0; p < pairs && !warmed; p += kMaxRows) {
    const int count = std::min(kMaxRows, pairs - p);
    const int first = p == 0 && s.have_carry ? 1 : 0;
    if (first) Copy(stk, carry, kWide);
    const int source_row = p - int(s.have_carry) + first;
    if (count > first) Copy(stk + size_t(first) * kWide, source + size_t(source_row) * kWide, size_t(count - first) * kWide);
    std::vector<int> tokens;
    for (int j = 0; j < count; ++j) tokens.push_back((*s.ids)[start + start_row + p + j + (s.have_carry ? 0 : 1)]);
    engine_.Mtp(stk, tokens.data(), count, s.mpos, false);
    s.mpos += count;
  }
  Copy(carry, source + size_t(warm_rows - 1) * kWide, kWide);
  s.have_carry = true;
}
