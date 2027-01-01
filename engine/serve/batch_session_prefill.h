// BatchSession: prefill commands and the prompt end.
#pragma once
#include "batch_session.h"

namespace crucible {
template <class E>
std::vector<BatchEvent> BatchSession<E>::Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int every,
                                                 const PartSink& part) {
  SettlePrompt();
  RequireHealthy();
  const auto found = active_.find(id);
  if (found == active_.end() || found->second->last >= 0)
    throw std::invalid_argument("request is not waiting for prefill");
  // A PD sender publishes no first token, so a sent prompt still looks like a waiting one. A launch without rows would
  // fail on the device and end every request of the session.
  if (const Request& waiting = *found->second; waiting.cursor >= waiting.options.ids.size() && !waiting.end_outputs)
    throw std::invalid_argument("request is not waiting for prefill");
  if (!decoders.empty()) {
    if (every <= 0 || !part) throw std::invalid_argument("interleaved prefill needs a layer interval and a sink");
    if (std::find(decoders.begin(), decoders.end(), id) != decoders.end())
      throw std::invalid_argument("interleaved prefill cannot decode its own request");
    CheckVerify(decoders);
  }
  prefill_cursor_.reset();  // a command that ends early (below) names no cursor
  prefill_restored_ = 0;
  if (auto failed = PrepareNextImage(id)) return std::move(*failed);
  bool prefill_aborted = false;
  PrefillBetween between{every, [&] {
    std::vector<uint64_t> live;
    for (const uint64_t decoder : decoders)
      if (active_.contains(decoder) && !active_.at(decoder)->held) live.push_back(decoder);
    if (live.empty()) return;
    auto events = VerifyEvents(live, CheckVerify(live));
    SaveTails(&events);
    part(std::move(events));
    if (!active_.contains(id)) {
      prefill_aborted = true;
      return;
    }
    const auto& prompt = *active_.at(id);
    BindRoute(prompt, prompt.PromptPhase(prompt.cursor));
  }, &prefill_aborted};
  std::function<void()> send;
  auto events = DeviceUpdate(
      [&] { return PrefillOnDevice(id, decoders.empty() ? nullptr : &between, prefill_aborted, send); });
  if (send) {
    try {
      send();
    } catch (const std::exception& error) {
      std::fprintf(stderr, "pd_send failed: %s\n", error.what());
      prefill_cursor_.reset();
      if (cache_.pd_fenced && cache_.pd_fenced->load()) return FailRequest(id, "USB4 group fenced");
      return FailRequest(id, "PD transfer failed");
    }
  }
  return events;
}

// The next image's pixels are read and checked on the host before any device work, outside DeviceUpdate: a file
// that changed after the open ends only this request, and the session stays healthy (review F1). Returns the events
// of a request that ends here.
template <class E>
std::optional<std::vector<BatchEvent>> BatchSession<E>::PrepareNextImage(uint64_t id) {
  if constexpr (requires { engine_.PrepareVisionPixels(engine_.ActiveSequence()); }) {
    const Request& waiting = *active_.at(id);
    engine_.SelectStream(waiting.slot);
    // The longest chunk this command can run (a merged bulk launch, below, can pass the grid); a head chunk is
    // shorter, so at most it reads one chunk early.
    const int launch_rows = EngineLaunchRows(engine_) + EngineJoinRows(engine_);
    const size_t step = size_t(engine_.PrefillRows() > 0 ? std::max(engine_.PrefillRows(), launch_rows) : kMaxRows);
    const size_t end = waiting.cursor + std::min(step, waiting.options.ids.size() - waiting.cursor);
    try {
      if (engine_.VisionSlicesBefore(engine_.ActiveSequence(), end) > 0)
        engine_.PrepareVisionPixels(engine_.ActiveSequence());
    }
    catch (const std::runtime_error& error) { return FailRequest(id, error.what()); }
    // The host buffer of one image (up to 12 MB) is the only allocation here; no state changed.
    catch (const std::bad_alloc&) { return FailRequest(id, ImageBufferError()); }
  }
  return std::nullopt;
}

// The device part of one prefill command: an End resume, one encoder slice, or one launch with its save points.
// between: the verify passes between the layers (nullptr: none); aborted: one of them ended this request.
// send: set when the prompt goes to a PD peer.
template <class E>
std::vector<BatchEvent> BatchSession<E>::PrefillOnDevice(uint64_t id, PrefillBetween* between, const bool& aborted,
                                                         std::function<void()>& send) {
  Request& state = *active_.at(id);
  engine_.SelectStream(state.slot);
  prefill_cursor_.reset();
  prefill_restored_ = 0;
  if (state.end_outputs) return ResumeEnd(state);
  const size_t before = state.cached;
  CopyFromPeers(state);
  prefill_restored_ = state.cached - before;
  if (state.end_outputs) return ResumeEnd(state);
  const auto& ids = state.options.ids;
  LaunchPlan launch = PlanLaunch(state, between == nullptr);
  const int rows = launch.rows, replay = state.replay;
  const bool bulk = launch.bulk, final = state.cursor + rows == ids.size();
  BindRoute(state, state.PromptPhase(state.cursor));
  // The images that this chunk reads get their encoder slices first, one slice per command, so peers decode
  // between them; the embeddings of images behind the cursor are freed after the chunk.
  if constexpr (requires { engine_.VisionSlicesBefore(engine_.ActiveSequence(), size_t{0}); })
    if (engine_.VisionSlicesBefore(engine_.ActiveSequence(), state.cursor + size_t(rows)) > 0) {
      state.vision += engine_.EncodeVisionSlice(engine_.ActiveSequence());
      return {};
    }
  // The launch runs now: only here does the request take the cut. An encoder slice above ran no launch, and the
  // retry must take the same cut again (review, Oct 27: the flag was set before that return, so the retry saw a
  // request that had already taken its cut and saved no Pre point at all).
  if (launch.pre_cut) {
    state.pre_done = true;
    // The request takes no other Pre point, so the old one is not saved either. A launch can end at the old Pre
    // point: saving it would take the second general buffer, and the End save then evicts the cut point (the older
    // one). The cut point is the better one: the End point is exact for an identical prompt, so the Pre point is
    // for a later turn, and the cut is nearer to where such a turn diverges.
    launch.pre = 0;
  }
  const double start = Clock();
  const int keep = !state.spec ? rows : spec_.stacks ? spec_.stacks(id, state.cursor, rows) : 0;
  PrepareLaunch(state, launch);
  crucible::ScopedHeadScreenHint prompt_hs(engine_, PromptHint(state, final));
  const auto output = bulk ? engine_.Prefill(ids.data() + state.cursor, rows, "", final, between, keep)
                           : engine_.Forward(ids.data() + state.cursor, rows, replay, rows);
  if (aborted || !active_.contains(id)) return {};
  state.replay = 0;
  // x4-tail: the frontier inside the launch is saved first, as the launch that ended there saved it.
  if (launch.joined && launch.joined->cut) {
    if (launch.header_cut) SaveCutHeader(state, launch.joined->cut);
    else if (launch.joined->spec.pre) SaveCutPre(state, launch.joined->cut);
    else SaveCut(state, launch.joined->cut);
  }
  // A final chunk samples before the speculative hook: MTP pairing reuses the logits buffer, and serial
  // RunPrompt also reads the prompt logits before it pairs the MTP rows.
  if (final && output.empty()) throw std::runtime_error("engine returned no prompt prediction");
  // x4-tail with paged KV: the page boundary inside the launch gets its checkpoint from the engine's cut buffer, before
  // any other pass of the engine and before the first token can end the request. A launch that gave no prediction (above)
  // changes no page and no checkpoint.
  if (launch.paged_cut) SavePagedCut(state, launch);
  if (!final) {
    if (state.spec) spec_.chunk(id, state.cursor, rows, bulk);
    AdvancePrompt(state, rows, !NumericsExact());
    ReleaseReadImages(state);
    SaveChunkEnd(state, launch, start);
    return {};
  }
  return FinishLaunch(state, launch, output.back(), start, send);
}

// Header point: a cold request takes the shared header from the slot that holds it, before its first launch.
// Twin prompts first: the End or Pre point of another slot's prompt with the same first rows (TwinCopy).
template <class E>
void BatchSession<E>::CopyFromPeers(Request& state) {
  if (state.header_tried || state.cursor != 0) return;
  state.header_tried = true;
  // No donor serves these: the look-ups below would refuse each slot.
  if (state.cached != 0 || !exact_resume_ || (!twin_ && !header_min_) || !state.options.images.empty()) return;
  // No slot's points change before the first copy that succeeds, so all three look-ups share the counts of one prompt.
  const PromptMatches prompt = Matches(state.options);
  // A longer cold Frontier point of another slot goes before a twin point.
  const auto twin = TwinDonor(state, prompt);
  const size_t twin_rows = twin ? checkpoints_.At(twin->first, twin->second).hist.size() : 0;
  if (!SharedFrontierCopy(state, twin_rows, prompt) && !TwinCopy(state, twin)) HeaderCopy(state, prompt);
}

// The disk reads and the join of a launch, right before it runs.
template <class E>
void BatchSession<E>::PrepareLaunch(const Request& state, LaunchPlan& launch) {
  // The PLE rows of the next two launches start their disk reads now (CRUCIBLE_PLE_HOST).
  if constexpr (requires { engine_.HintPle(state.options.ids, 0, 0); }) {
    const size_t next = state.cursor + launch.rows;
    const size_t ahead = PrefillHintRows(launch.step, EngineLaunchRows(engine_), launch.merged);
    if (launch.bulk) engine_.HintPle(state.options.ids, next, next + ahead);
  }
  if (!launch.joined) return;
  JoinedLaunch& joined = *launch.joined;
  if (joined.cut) {
    joined.spec.copies = cache_.cut_prepare(joined.cut, joined.cut_window);
    if (joined.spec.copies.empty()) throw std::logic_error("a prefill cut needs device copies");
  }
  // x4-tail with paged KV: the copies of the page cut go to the engine's cut buffer (PlanPagedCut). Here and not in
  // the plan: an encoder slice can run in place of the launch, and the buffer serves the launch that runs next.
  // Without copies the launch runs whole and the boundary gets no checkpoint: a later prompt computes more rows, and
  // this one is right.
  if (launch.paged_cut) {
    if constexpr (requires { engine_.PagedCutCopies(size_t{0}); })
      joined.spec.copies = engine_.PagedCutCopies(launch.paged_cut);
    if (joined.spec.copies.empty()) {
      joined.spec.cut = 0;
      joined.spec.pre = false;
      joined.spec.start = 0;
      launch.paged_cut = 0;
    }
  }
  if constexpr (requires { engine_.SetPrefillJoin(PrefillJoinSpec{}); }) engine_.SetPrefillJoin(joined.spec);
}

template <class E>
HeadScreenHint BatchSession<E>::PromptHint(const Request& state, bool final) const {
  if (!final) return HeadScreenHint::kGreedy;
  // The decoder draws from the entire saved row. Skip the shortlist pass
  // that CopyLogits would otherwise expand before the final MTP pairing.
  if (cache_.pd_export && state.options.pd_full_logits) return HeadScreenHint::kExact;
  if (cache_.checkpoint_save && state.options.cache_control != "bypass") return HeadScreenHint::kExact;
  return RequestHeadScreenHint(state);
}

// Fix A: the End point keeps the first token's greedy ID and logits row, copied before MTP pairing reuses the
// buffer. The carry is the final chunk's MTP carry, which a speculative request warms before the End save.
template <class E>
void BatchSession<E>::KeepPromptOutputs(Request& state, int greedy, int row) {
  if (!cache_.checkpoint_save || state.options.cache_control == "bypass") return;
  state.outputs = std::make_shared<const PromptOutputs>(PromptOutputs{
      greedy, std::make_shared<const std::vector<float>>(engine_.CopyLogits(1, row)), state.spec});
}

// The prompt end after the launch that ran its last row: a PD export, or the first token.
template <class E>
std::vector<BatchEvent> BatchSession<E>::FinishLaunch(Request& state, const LaunchPlan& launch, int greedy,
                                                      double start, std::function<void()>& send) {
  const uint64_t id = state.id;
  const int rows = launch.rows, row = launch.bulk ? 0 : rows - 1;
  KeepForkOutputs(state, greedy, row);
  KeepPromptOutputs(state, greedy, row);
  if (cache_.pd_export) {
    // Pairing can overwrite target logits. Retain the exact row first and
    // stop before First appends the emitted token to the pending draft pairs.
    auto scores = engine_.CopyLogits(1, row);
    if (state.spec) spec_.chunk(id, state.cursor, rows, launch.bulk);
    send = cache_.pd_export(id, state.options, greedy, std::move(scores));
    AdvancePrompt(state, rows, true);
    state.prefill += Clock() - start;
    return {};  // Router closes this request. Only the decoder may sample and publish.
  }
  const int token = Sample(state, greedy, row, state.SavedLogits());
  // A first token that does not end its request is published before the rest of the prompt end:
  // SettlePrompt runs it before any later device work, in the old order. Outputs do not depend on drafts.
  const size_t start_cursor = state.cursor;
  const bool ends = Ends(state, token);
  if (ends && state.spec) spec_.chunk(id, start_cursor, rows, launch.bulk);
  AdvancePrompt(state, rows, true);
  // The MTP rows take token embeddings only (no image overlay), so the image rows go now.
  ReleaseReadImages(state);
  if (ends) FinishPrompt(state, token);
  state.prefill += Clock() - start;
  if (!ends) prompt_ends_.reserve(prompt_ends_.size() + 1);
  auto events = Publish(id, token);
  if (!ends && active_.contains(id)) prompt_ends_.push_back(PromptEnd{id, start_cursor, rows, launch.bulk, token, -1});
  return events;
}

// The prompt rows that a launch ran: the cursor, then the pages of the paged pool.
template <class E>
void BatchSession<E>::AdvancePrompt(Request& state, int rows, bool checkpoint) {
  state.cursor += rows;
  prefill_cursor_ = state.cursor;
  KeepPagedPrompt(state, checkpoint);
}

// The paged pool shares the completed pages. checkpoint: a cursor on a page boundary also keeps its recurrent state.
template <class E>
void BatchSession<E>::KeepPagedPrompt(const Request& state, bool checkpoint) {
  if (!kv_pool_) return;
  kv_pool_->CanonicalizeCompleted(state.slot, state.cursor);
  if (checkpoint && state.cursor > 0 && state.cursor % kKvPageTokens == 0)
    kv_pool_->SaveRecurrentCheckpointAt(state.slot, state.cursor);
}

// The checkpoint of the page boundary that the launch passed (PlanPagedCut). The pages up to the launch end need their
// nodes in the prefix tree first: the checkpoint attaches to the node of its block.
template <class E>
void BatchSession<E>::SavePagedCut(const Request& state, const LaunchPlan& launch) {
  kv_pool_->CanonicalizeCompleted(state.slot, state.cursor + size_t(launch.rows));
  kv_pool_->SaveRecurrentCheckpointAt(state.slot, launch.paged_cut, /*from_cut=*/true);
}

// The save points at the end of a chunk that is not the prompt's last.
template <class E>
void BatchSession<E>::SaveChunkEnd(Request& state, const LaunchPlan& launch, double start) {
  // A replayed turn saves no prompt frontiers (below), so its slot keeps the latest chunk boundary instead.
  // An exact-resume run from a core-grid point is no replayed turn: it saves its Pre point, not Grid points.
  if (state.from_tail && !(exact_resume_ && state.core_point)) SaveCheckpoint(state, CheckpointKind::Grid, 0, false);
  state.prefill += Clock() - start;
  // Fix B: the Pre point is not a grid point, so no host frontier or slot Frontier point is due there.
  if (state.cursor == launch.pre) {
    if (SaveCheckpoint(state, CheckpointKind::Pre, 0, false) && cache_.pre_saved)
      cache_.pre_saved(state.slot, launch.pre);
    // A point on the chunk grid (exact resume) is a grid frontier as well: the host capture below stays.
    if (launch.pre % size_t(launch.step)) return;
  }
  // A replayed turn's rows follow a shifted chunk schedule, so its prompt frontiers are not default-path state.
  if (cache_.capture && !state.from_tail) {
    const double saved = Clock();
    const uint64_t tried = CacheAttempts();
    if (!KeepFrontier(state)) cache_.capture(state.options, state.cursor);
    NoteSave(tried, state.saved_tokens, state.refused);
    state.capture += Clock() - saved;
  }
}

template <class E>
std::vector<BatchEvent> BatchSession<E>::PrefillBatch(const std::vector<uint64_t>& ids) {
  SettlePrompt();
  RequireHealthy();
  if (cache_.pd_export) throw std::invalid_argument("PD export requires single-request prefill");
  if (ids.empty() || ids.size() > size_t(slots_))
    throw std::invalid_argument("prefill_batch must contain one to sixteen active requests");
  std::set<uint64_t> unique;
  for (uint64_t id : ids) {
    if (!unique.insert(id).second || !active_.contains(id) || active_.at(id)->last >= 0)
      throw std::invalid_argument("prefill_batch contains a duplicate or non-prefilling request");
  }
  std::vector<BatchEvent> all_events;
  std::vector<PrefillBatchBucket> buckets;
  std::vector<uint64_t> fallback;
  const int prefill_budget = EngineLaunchRows(engine_);
  const bool engine_can_batch = [&]() -> bool {
    if constexpr (requires { engine_.CanPrefillBatch(); }) return engine_.CanPrefillBatch();
    else return false;
  }();
  // Phase 1: run per-slot prefix-cache copies first so twin/frontier/header hits are 100% preserved.
  auto phase1_events = DeviceUpdate([&]() -> std::vector<BatchEvent> {
    std::vector<BatchEvent> phase1;
    for (uint64_t id : ids) {
      Request& state = *active_.at(id);
      engine_.SelectStream(state.slot);
      if (!state.end_outputs) CopyFromPeers(state);
      if (state.end_outputs) {
        AppendEvents(phase1, ResumeEnd(state));
        continue;
      }
      bool has_vision = false;
      if constexpr (requires { engine_.VisionSlicesBefore(engine_.ActiveSequence(), size_t{0}); })
        has_vision = engine_.VisionSlicesBefore(engine_.ActiveSequence(), state.options.ids.size()) > 0;
      const auto phase = state.PromptPhase(state.cursor);
      const auto [route_k, route_alpha] = state.Route(phase);
      const int route_budget =
          route_k == 0 || route_k == kTopK ? prefill_budget : std::min(prefill_budget, PhaseRows(route_k));
      const size_t next_cap = (cache_.capture && cache_.next_capture)
                                  ? cache_.next_capture(state.options, state.cursor) : SIZE_MAX;
      const auto dec = PlanPrefillBatchSpan(
          id, state.options, state.cursor, phase, route_k, route_alpha, engine_can_batch, prefill_budget,
          route_budget, kv_pool_ != nullptr, prefill_checkpoint_interval_, NumericsExact(), state.from_tail,
          state.replay, state.core_point, has_vision, !state.spec || bool(spec_.chunk_stacks), next_cap);
      if (!dec.eligible || !AppendPrefillBatchEntry(buckets, dec.key, route_budget, dec.entry)) fallback.push_back(id);
    }
    return phase1;
  });
  AppendEvents(all_events, std::move(phase1_events));
  PromotePrefillBatchSingletons(buckets, fallback);
  for (const auto& bucket : buckets) {
    if (bucket.entries.size() < 2) continue;
    if constexpr (requires { typename E::PrefillSpan; }) {
      RunPrefillBatchBucket(bucket, all_events, fallback);
    } else {
      for (const auto& entry : bucket.entries) fallback.push_back(entry.id);
    }
  }
  for (uint64_t id : fallback) {
    if (!active_.contains(id)) continue;
    AppendEvents(all_events, PrefillToFirstEvent(id));
  }
  return all_events;
}

template <class E>
void BatchSession<E>::RunPrefillBatchBucket(const PrefillBatchBucket& bucket, std::vector<BatchEvent>& all_events,
                                            std::vector<uint64_t>& fallback) {
  if constexpr (requires { typename E::PrefillSpan; }) {
    // Settle any deferred prompt_ends from an earlier bucket before PrefillBatch overwrites PrefillH.
    if (!prompt_ends_.empty()) SettlePrompt();
    std::vector<uint64_t> partial_fallback;
    auto run_batch = [&](auto& eng) -> std::vector<BatchEvent> {
      using Span = typename std::remove_reference_t<decltype(eng)>::PrefillSpan;
      const double start = Clock();
      std::vector<Span> spans;
      std::vector<int> offsets;
      spans.reserve(bucket.entries.size());
      offsets.reserve(bucket.entries.size());
      int off = 0;
      for (const auto& entry : bucket.entries) {
        const Request& state = *active_.at(entry.id);
        spans.push_back(Span{state.slot, state.options.ids.data() + state.cursor, entry.rows, entry.predict});
        offsets.push_back(off);
        off += entry.rows;
      }
      BindRoute(*active_.at(bucket.entries.front().id), bucket.entries.front().phase);
      BindScores(bucket.entries, [](const auto& entry) { return entry.id; });
      const auto greedy = eng.PrefillBatch(spans);
      if (greedy.size() != bucket.entries.size())
        throw std::runtime_error("engine returned wrong prefill_batch width");
      std::vector<int> sampled(bucket.entries.size(), -1);
      std::vector<size_t> start_cursors(bucket.entries.size());
      for (size_t i = 0; i < bucket.entries.size(); ++i) {
        const auto& entry = bucket.entries[i];
        Request& state = *active_.at(entry.id);
        eng.SelectStream(state.slot);
        start_cursors[i] = state.cursor;
        if (!entry.predict) continue;
        KeepPromptOutputs(state, greedy[i], int(i));
        KeepForkOutputs(state, greedy[i], int(i));
        sampled[i] = Sample(state, greedy[i], int(i), state.SavedLogits());
      }
      const double elapsed = Clock() - start;
      int expected_decoders = 0;
      for (const auto& [aid, req] : active_)
        if (req->last >= 0) ++expected_decoders;
      for (size_t i = 0; i < bucket.entries.size(); ++i)
        if (bucket.entries[i].predict && !Ends(*active_.at(bucket.entries[i].id), sampled[i])) ++expected_decoders;
      std::vector<BatchEvent> events;
      for (size_t i = 0; i < bucket.entries.size(); ++i) {
        const auto& entry = bucket.entries[i];
        const uint64_t id = entry.id;
        Request& state = *active_.at(id);
        eng.SelectStream(state.slot);
        const int rows = spans[i].rows;
        state.cursor += size_t(rows);
        KeepPagedPrompt(state, entry.predict || !NumericsExact());
        ReleaseReadImages(state);
        state.prefill += elapsed;
        const int token = sampled[i];
        if (entry.predict && !Ends(state, token)) {
          auto published = Publish(id, token);
          if (active_.contains(id)) prompt_ends_.reserve(prompt_ends_.size() + 1);
          events.reserve(events.size() + published.size());
          if (active_.contains(id)) prompt_ends_.push_back(PromptEnd{id, start_cursors[i], rows, true, token, offsets[i]});
          AppendEvents(events, std::move(published));
          continue;
        }
        if (state.spec && !prompt_ends_.empty()) {
          SettlePromptInsideDevice(expected_decoders);
          eng.SelectStream(state.slot);
        }
        if (state.spec) spec_.chunk_stacks(id, start_cursors[i], rows, offsets[i], false);
        if (!entry.predict) {
          partial_fallback.push_back(id);
          continue;
        }
        FinishPrompt(state, token);
        AppendEvents(events, Publish(id, token));
      }
      return events;
    };
    auto batch_events = DeviceUpdate([&]() -> std::vector<BatchEvent> { return run_batch(engine_); });
    AppendEvents(all_events, std::move(batch_events));
    fallback.insert(fallback.end(), partial_fallback.begin(), partial_fallback.end());
  }
}

template <class E>
void BatchSession<E>::SettlePromptInsideDevice(int min_decoders) {
  if (prompt_ends_.empty()) return;
  auto ends = std::exchange(prompt_ends_, {});
  int active_decoders = 0;
  for (const auto& [id, req] : active_)
    if (req->last >= 0) ++active_decoders;
  // Skip sequential per-stream MtpWarm at C >= kArDecoders: prompts < 1024 tokens fall back to 8-row Mtp() loops
  // (~1.2 s stall across 12 streams); starting MTP fresh on step 1 eliminates the stall while keeping full batched
  // drafting.
  const bool skip_batch_warm = wide_from_ > 0 && std::max(active_decoders, min_decoders) >= kArDecoders;
  size_t next = 0;
  try {
    for (; next < ends.size(); ++next) {
      const PromptEnd& end = ends[next];
      if (!active_.contains(end.id)) continue;
      Request& state = *active_.at(end.id);
      const double start = Clock();
      engine_.SelectStream(state.slot);
      if (state.spec) {
        BindRoute(state, state.PromptPhase(end.start));
        if (end.batch_offset >= 0) spec_.chunk_stacks(end.id, end.start, end.rows, end.batch_offset, skip_batch_warm);
        else spec_.chunk(end.id, end.start, end.rows, end.bulk);
      }
      FinishPrompt(state, end.token);
      state.prefill += Clock() - start;
    }
  } catch (...) {
    // Keep remaining unsettled entries in order without re-queuing already-settled or failed items.
    if (next + 1 < ends.size()) {
      if (prompt_ends_.empty()) {
        ends.erase(ends.begin(), ends.begin() + std::ptrdiff_t(next + 1));
        prompt_ends_ = std::move(ends);
      } else {
        prompt_ends_.insert(prompt_ends_.begin(),
                            std::make_move_iterator(ends.begin() + std::ptrdiff_t(next + 1)),
                            std::make_move_iterator(ends.end()));
      }
    }
    throw;
  }
}

template <class E>
std::optional<std::string> BatchSession<E>::TrySettlePrompt() {
  if (poisoned_) return std::nullopt;
  try { SettlePrompt(); }
  // A FatalError exists only inside a C ABI call (runtime/fatal.h), where the CLI would have exited: the caller's C
  // layer maps it, so it must not become an error event.
  catch (const FatalError&) { throw; }
  catch (const std::exception& error) { return std::string(error.what()); }
  return std::nullopt;
}

// Fix A: the prompt end of an End resume. No engine call: the first token comes from the saved greedy ID, or from
// the saved logits row by the keyed law (seed, prompt length), as the run that saved the point drew it. Then the
// prompt end as after a final chunk with no rows: the draft start; the End point is on the slot already.
template <class E>
std::vector<BatchEvent> BatchSession<E>::ResumeEnd(Request& state) {
  const double start = Clock();
  const auto outputs = std::exchange(state.end_outputs, nullptr);
  ReleaseReadImages(state);  // as after a final chunk: no prompt row reads them
  const int token = Sample(state, outputs->greedy, 0, outputs->logits);
  // Twin prompts: the slot holds no End point of this prompt yet, so its End point keeps the copied outputs.
  if (state.twin) state.outputs = outputs;
  FinishPrompt(state, token);
  state.prefill += Clock() - start;
  return Publish(state.id, token);
}

// A donor keeps its greedy ID and its full logits row for the siblings' first tokens. The copy comes before MTP
// pairing, which reuses the buffer. The pass ran with the donor's own head hint, so the greedy ID is that of a run
// without siblings; the row is exact also after a screened pass (CopyLogits).
template <class E>
void BatchSession<E>::KeepForkOutputs(Request& state, int greedy, int row) {
  if (!state.fork_children || !ForksOn() || state.options.cache_control != "auto") return;
  state.fork_outputs = std::make_shared<const PromptOutputs>(PromptOutputs{
      greedy, std::make_shared<const std::vector<float>>(engine_.CopyLogits(1, row)), state.spec});
}

// x4-tail: the frontier at cut (inside the launch that just ran) from the cut buffer: a slot frontier, or a host
// frontier as the capture after a launch that ended there saves it.
template <class E>
void BatchSession<E>::SaveCut(Request& state, size_t cut) {
  const double saved = Clock();
  const uint64_t tried = CacheAttempts();
  if (!KeepFrontierAt(state, cut, true)) cache_.cut_capture(state.options, cut);
  NoteSave(tried, state.saved_tokens, state.refused);
  state.capture += Clock() - saved;
}
}  // namespace crucible
