// BatchSession: the rows, joins and save points of one prefill launch.
#pragma once
#include "batch_session.h"

namespace crucible {
// The next launch of a prompt: its rows, its joins and the save points in it. alone: no decoder waits for it.
template <class E>
typename BatchSession<E>::LaunchPlan BatchSession<E>::PlanLaunch(const Request& state, bool alone) const {
  const int prefill = engine_.PrefillRows();
  const size_t left = state.options.ids.size() - state.cursor;
  LaunchPlan launch;
  launch.step = prefill > 0 ? prefill : kMaxRows;
  // A restored tail first runs one small-row Forward (with its pending GDN rows, if any), as serial RunPrompt does.
  // A Grid checkpoint is a chunk end of a replayed turn, after its head: the resume continues that turn's chunk
  // schedule, so it gives the same rows. A second head would shift every later chunk end.
  // an End or Pre point on a core-part cut holds a bulk prompt state. It starts no head: the first 8 rows
  // A tail (session replay) keeps its head unless Append cleared replay == 0 (append_bulk).
  const bool head = state.replay || (state.from_tail && !state.append_bulk && state.cursor == state.cached &&
                                     !state.grid_point && !state.core_point);
  launch.bulk = prefill > 0 && !head;
  launch.merged = MergesChunks(state, launch, alone);
  launch.rows = int(std::min<size_t>(head ? std::min(launch.step, kMaxRows) : launch.step, left));
  if (launch.bulk && state.core_point) launch.rows = CorePointRows(state, launch.step, launch.rows);
  PlanSavePoints(state, alone, launch);
  LimitPhaseRows(state, launch);
  PlanPagedCut(state, alone, launch);
  return launch;
}

// Unified paged KV pool: cut on a 64-token page boundary for a shared prefix or a non-page-aligned
// prompt tail so SaveRecurrentCheckpointAt persists a reusable GDN checkpoint before the final tail.
// Single-stream prefill allows tail_cut down to kKvPageTokens (64) new tokens; multi-request
// PrefillBatch keeps kPagedPreTailMinTokens (1024) in PlanPrefillBatchSpan.
// Skip under CRUCIBLE_EXACT=1 so GDN materialization stays strictly on the cold anchor grid.
// x4-tail: a launch that ends the prompt can hold the cut instead of ending there. The engine copies the fixed state
// at the cut and the launch runs on, so the last 9 to 72 rows take no launch of their own; the checkpoint of the
// boundary comes from that copy (SavePagedCut). A launch holds one cut, so with another point due after this one
// (a shared prefix or a breakpoint before the tail) the launch ends here as before.
template <class E>
void BatchSession<E>::PlanPagedCut(const Request& state, bool alone, LaunchPlan& launch) const {
  if (!kv_pool_ || !launch.bulk || state.options.cache_control != "auto" || NumericsExact()) return;
  const auto due = [&](size_t at, int rows) {
    return PagedPrefillCut(at, rows, state.options.ids.size(), state.options.shared_prefix_tokens,
                           state.options.images, state.options.cache_breakpoints, prefill_checkpoint_interval_,
                           state.options.cache_control, NumericsExact(), kKvPageTokens);
  };
  const int cut = due(state.cursor, launch.rows);
  if (cut >= launch.rows) return;
  const int rest = launch.rows - cut;
  if (!PagedCutReady(state, launch, cut, alone) || due(state.cursor + size_t(cut), rest) < rest) return launch.Limit(cut);
  if (!launch.joined) launch.joined = JoinedLaunch{launch.rows};
  // Only the engine's spec takes the cut: JoinedLaunch::cut would ask the prefix cache, which a paged pool has not.
  launch.joined->spec.cut = cut;
  launch.joined->spec.pre = true;
  launch.joined->spec.start = state.cursor;
  launch.paged_cut = state.cursor + size_t(cut);
}

// As PreCutReady, for the cut of PlanPagedCut `cut` rows into the launch: an engine with a cut buffer for the active
// stream (CRUCIBLE_PAGED_CUT=0 has none) and with joins, the launch alone (the PLE ring copy at the cut needs it) and up
// to the prompt end, no other cut in it, and a cut that PrefillPreCutValid allows.
// That rule keeps the bits of a launch without the cut only where the parts run 4-row QSA tiles. Exact resume forces
// those; here a piece that ends at or before row 2,048 can run 8-row tiles (QsaUnionModeFor). A launch that starts at
// 4 mod 8, as one after an append can, then groups its rows after the cut in another way than cache_control=bypass does,
// so the last bits can differ from it. The plan that ends the launch at the cut starts its tiles at the same two rows.
template <class E>
bool BatchSession<E>::PagedCutReady(const Request& state, const LaunchPlan& launch, int cut, bool alone) const {
  if constexpr (requires { engine_.PagedCutCopies(size_t{0}); engine_.SetPrefillJoin(PrefillJoinSpec{}); }) {
    if (!alone || EngineJoinRows(engine_) <= 0 || NumericsOn("CRUCIBLE_PF_QSA_ROWS")) return false;
    if (launch.pre_cut || launch.header_cut) return false;
    if (launch.joined && (launch.joined->cut || launch.joined->spec.cut)) return false;
    if (state.cursor + size_t(launch.rows) != state.options.ids.size()) return false;
    if (!PrefillPreCutValid(state.cursor, launch.rows, cut, NumericsExact())) return false;
    if constexpr (requires { engine_.PagedCutAvailable(); }) return engine_.PagedCutAvailable();
    return true;
  } else {
    (void)state, (void)launch, (void)cut, (void)alone;
    return false;
  }
}

// a core-point resume runs grid chunks from its point (no merge: it is a tail), so its
// last piece can have 8 rows or fewer, which run the small-row kernels where cold runs bulk rows. That piece joins
// this chunk when the launch buffers hold it; else this chunk ends a multiple of the QSA tile rows earlier.
template <class E>
int BatchSession<E>::CorePointRows(const Request& state, int step, int rows) const {
  const size_t length = state.options.ids.size();
  // the launches end where the cold plan's bulk rows end (BulkEnd), also from a point off the grid, so a
  // small-row tail of the cold plan runs alone here too. This holds with exact resume off as well: a resume from
  // an End or Pre point 2,048 rows off the grid (6,144, then 8,196 rows) ran the tail as bulk rows.
  const size_t end = BulkEnd(length);
  if (state.cursor < end) rows = int(std::min(size_t(rows), end - state.cursor));
  const size_t rest = state.cursor < end ? end - state.cursor - size_t(rows) : 0;
  // F3: when the cold plan of this prompt ends in the same small-row tail (the prompt is 4,096 k + rest rows), the
  // tail stays small-row here too: joining it would run it as bulk rows where cold runs the small-row kernels.
  const bool cold_small_tail = end == length && length % size_t(step) == rest;
  if (rest == 0 || rest > size_t(kMaxRows) || cold_small_tail) return rows;
  if (size_t(rows) + rest <= size_t(std::max(step, EngineLaunchRows(engine_) + EngineJoinRows(engine_))))
    return rows + int(rest);
  const int cut = kQsaUnionTileRows * int((size_t(kMaxRows) + 1 - rest + kQsaUnionTileRows - 1) / kQsaUnionTileRows);
  return rows - cut > kMaxRows ? rows - cut : rows;  // chunks of 16 rows or fewer (test engines) keep their plan
}

// Whole grid chunks merge into one launch when no capture point falls between them and the launch ends before
// the MTP warm-up rows; a replayed turn keeps the grid (it saves a slot checkpoint at each chunk end). With
// decoders waiting the grid stays: a merged layer is longer, so the decode gap grows (3 x 32K, interleave 10:
// 0.75 s against 0.65 s) and the extra passes cancel the launch gain (TTFT 27.1 s against 27.0 s).
template <class E>
bool BatchSession<E>::MergesChunks(const Request& state, const LaunchPlan& launch, bool alone) const {
  return launch.bulk && (!state.from_tail || state.append_bulk) && alone && EngineLaunchRows(engine_) > launch.step &&
         (!cache_.capture || cache_.next_capture || state.append_bulk);
}

// The rows of the launch, and its joins, with point as a stop (0: none).
// capture_cut: false when the launch ends at its capture point (SplitAtCapture).
template <class E>
std::pair<int, std::optional<typename BatchSession<E>::JoinedLaunch>> BatchSession<E>::PlanRows(
    const Request& state, const LaunchPlan& launch, bool alone, size_t point, bool capture_cut) const {
  const size_t length = state.options.ids.size();
  const int step = launch.step;
  int planned = launch.rows;
  std::optional<JoinedLaunch> join_plan;
  if (MergesChunks(state, launch, alone)) {
    size_t stop = (cache_.capture && !state.from_tail) ? cache_.next_capture(state.options, state.cursor) : SIZE_MAX;
    if (state.spec) {
      const size_t warm = DraftWarmupStart(length, state.options.mtp_prefix);
      stop = std::min(stop, PrefillWarmupStop(state.options.mtp_prefix, step, warm));
    }
    if (point && point > state.cursor) stop = std::min(stop, point);
    planned = PrefillLaunchRows(state.cursor, length, step, EngineLaunchRows(engine_), stop);
    // x4-tail: with join rows the prompt's last partial chunk joins the launch before it, and a launch may pass
    // one capture point (the cut). The engine gets the spec right before the launch (PrepareLaunch).
    // Fix B: a join that reaches over the Pre point is dropped (the plain launch above ends at the point), and no
    // launch from the point on joins: the plan without joins has no ledger off the grid.
    if (EngineJoinRows(engine_) > 0 && !(point && state.cursor >= point)) {
      auto join = JoinLaunch(state, step, capture_cut && !state.from_tail);
      if (!(point > state.cursor && point < state.cursor + size_t(join.rows))) {
        planned = join.rows;
        join_plan = std::move(join);
      }
    }
  }
  // Fix B: the chunk that holds the Pre point ends there (a launch never passes it, above).
  if (point > state.cursor && point < state.cursor + size_t(planned)) planned = int(point - state.cursor);
  return {planned, std::move(join_plan)};
}

// The end Pre point and the header point of this launch: a cut inside it, or else its end.
template <class E>
void BatchSession<E>::PlanSavePoints(const Request& state, bool alone, LaunchPlan& launch) const {
  const int step = launch.step;
  const bool open = launch.bulk && !state.pre_done;
  launch.pre = open ? PreEndPoint(state, step) : 0;
  const size_t margin = open ? PreMarginPoint(state, step) : 0;
  const size_t header = open ? HeaderPoint(state, step) : 0;
  bool capture_cut = true;
  // the cut buffer saves the Pre point inside the launch that holds it, so the launch
  // does not end there (no extra launch of 9 to 12 rows). The launch is the one without a Pre point: the default
  // path's rows, plus a cut (PrefillPreCutValid keeps their bits).
  if (std::max({launch.pre, margin, header}) > state.cursor && PreCutReady(state, alone)) {
    auto [planned, join_plan] = PlanRows(state, launch, alone, 0, capture_cut);
    // Row 6: the frontier cut of this launch would take the cut of the end Pre point after it. The launch ends at
    // the frontier instead (the plan without the capture cut), and the next launch cuts at the Pre point.
    if (join_plan && SplitAtCapture(join_plan->cut, state.cursor + size_t(planned),
                                    margin > state.cursor ? margin : launch.pre)) {
      capture_cut = false;
      std::tie(planned, join_plan) = PlanRows(state, launch, alone, 0, capture_cut);
    }
    size_t cut = 0;
    if (!(join_plan && join_plan->cut))  // a launch takes one cut
      std::tie(cut, launch.header_cut) = PickCut(state, launch, planned, margin, header);
    if (cut) {
      launch.rows = planned;
      launch.joined = join_plan ? std::move(*join_plan) : JoinedLaunch{planned};
      launch.joined->cut = cut;
      launch.joined->cut_window = PreCutWindow(state, step, cut);
      launch.joined->spec.cut = int(cut - state.cursor);
      launch.joined->spec.pre = true;
      launch.joined->spec.start = state.cursor;
      launch.pre_cut = true;
      return;
    }
  }
  if (launch.pre && PreEndExact(state, step)) launch.pre = 0;
  std::tie(launch.rows, launch.joined) = PlanRows(state, launch, alone, launch.pre, capture_cut);
}

// Save points: a launch takes one cut. The header point wins a launch that holds it, unless a later launch holds
// the end Pre point (the End save would then evict the header point from its two buffers, so the cut is not made).
// The end Pre point is the margin point if it can be a cut, else the 9 to 12 row point of lever 2.
// Returns the cut (0: none), and whether it is the header point.
template <class E>
std::pair<size_t, bool> BatchSession<E>::PickCut(const Request& state, const LaunchPlan& launch, int planned,
                                                 size_t margin, size_t header) const {
  const size_t launch_end = state.cursor + size_t(planned);
  const auto cuttable = [&](size_t at) {
    return at > state.cursor && at < launch_end && at % size_t(launch.step) &&
           PrefillPreCutValid(state.cursor, planned, int(at - state.cursor), NumericsExact());
  };
  if (cuttable(header) && std::max(margin, launch.pre) < launch_end) return {header, true};
  for (size_t at = margin; at > state.cursor && margin - at <= kPreMarginSlack; at -= size_t(kQsaUnionTileRows))
    if (cuttable(at)) return {at, false};
  return {cuttable(launch.pre) ? launch.pre : 0, false};
}

// The longest launch of an expert route.
template <class E>
int BatchSession<E>::PhaseRows(int width) const {
  if constexpr (requires { engine_.PhaseMoePrefillRows(width); }) {
    const int cap = engine_.PhaseMoePrefillRows(width);
    if (cap > 0) return cap;
  }
  return kPhaseMoePrefillRows;
}

// A continuation can replay an earlier thinking prefix. Never join across its router boundary.
template <class E>
void BatchSession<E>::LimitPhaseRows(const Request& state, LaunchPlan& launch) const {
  const int width = state.Route(state.PromptPhase(state.cursor)).first;
  const int end = state.options.think_moe_end;
  const bool capped = width && width != kTopK;
  const int cap = capped ? PhaseRows(width) : launch.rows;
  int limit = cap;
  const auto start = state.options.think_moe_start;
  // Rejoin the cold grid after an image cut or restore. A new grid at the cut can switch
  // the last 1..8 rows between bulk and small-row kernels. Each phase has its own grid.
  if (kv_pool_ && launch.bulk && !state.options.images.empty() && state.options.cache_control == "auto" && !NumericsExact()) {
    const int step = capped ? std::min(cap, launch.step) : launch.step;
    size_t origin = start > 0 && start <= int64_t(state.cursor) ? size_t(start) : 0;
    if (end > int64_t(origin) && end <= int64_t(state.cursor)) origin = size_t(end);
    const int offset = int((state.cursor - origin) % size_t(step));
    if (offset && step % kKvPageTokens == 0 && offset % kKvPageTokens == 0) limit = std::min(limit, step - offset);
  }
  if (start > int64_t(state.cursor)) limit = std::min(limit, int(start) - int(state.cursor));
  if ((width != kTopK || start >= 0) && end > int64_t(state.cursor)) limit = std::min(limit, end - int(state.cursor));
  launch.Limit(limit);
  // The launches of a route with its own cap never reach the merged size, so the read hint stays at two grid chunks.
  // A phase boundary alone makes only this launch short.
  if (capped && cap < EngineLaunchRows(engine_)) launch.merged = false;
}

// Fix B: the Pre point of a prompt, or 0. It is the existing core cut of the final chunk (`core_rows_` past the
// chunk start on the zero-origin grid of `step` rows), so the cut does not change GDN or QSA arithmetic
// Only on the default chunk schedule (no tail, a restore on the grid), and only when
// both new pieces have more than 8 rows.
// Exact resume (SetExactResume): any length, and the point is the last multiple of the QSA tile rows that leaves more
// than 8 rows after it. The GDN scan carries its lazy scale across a cut
// (gdn-split-inv) and the QSA union tiles keep their 4-row grid, so a cut there keeps the cold bits.
// The engine anchor is on whenever `step` is a multiple of the core rows (checked below). A point that would leave 8
// rows or fewer since the start of its chunk moves to that start: the piece before the cut must run bulk rows too.
// It can be a chunk boundary (the host capture there stays) or a cut inside a chunk. A point within 8 rows of the
// restore point is not new. A length that is a multiple of 4 whose last chunk piece has more than 8 rows saves no Pre
// point (b-cut lever 1, PreEndExact): its End point is exact for an extension of more than 8 rows.
template <class E>
size_t BatchSession<E>::PreEndPoint(const Request& state, int step) const {
  const size_t length = state.options.ids.size();
  // A resume at a core-grid point (core_point) is a plain bulk prefill from there, so its run saves a Pre point too.
  if ((!pre_end_min_ && !exact_resume_) || !cache_.checkpoint_save || state.options.cache_control == "bypass" ||
      (state.from_tail && !(exact_resume_ && state.core_point)) || step <= core_rows_ || step % core_rows_ ||
      (exact_resume_ ? state.cached % size_t(core_rows_) && !state.core_point : state.cached % size_t(step) != 0))
    return 0;
  if (exact_resume_) {
    if (length <= size_t(kMaxRows)) return 0;
    // when the cold plan ends in a small-row tail, the Pre point is the tail start (a chunk end). A point
    // below it would end a launch there, and the next launch would run the tail as bulk rows.
    const size_t end = BulkEnd(length);
    if (end < length) return end > state.cached + size_t(kMaxRows) ? end : 0;
    constexpr size_t tile = size_t(kQsaUnionTileRows);
    size_t point = (length - size_t(kMaxRows) - 1) / tile * tile;
    if (point <= state.cached) return 0;
    const size_t chunk = state.cached + (point - state.cached) / size_t(step) * size_t(step);
    if (point - chunk <= size_t(kMaxRows)) point = chunk;
    return point > state.cached + size_t(kMaxRows) ? point : 0;
  }
  if (length < pre_end_min_) return 0;
  const size_t point = (length - 1) / size_t(step) * size_t(step) + size_t(core_rows_);
  return point < length && length - point > size_t(kMaxRows) ? point : 0;
}

// Save points: whether this request may save a point of its own choice (exact resume, a bulk run from a start that
// the core grid, or a core point, allows; the same conditions as PreEndPoint).
template <class E>
bool BatchSession<E>::SavePointReady(const Request& state, int step) const {
  return exact_resume_ && cache_.checkpoint_save && state.options.cache_control != "bypass" &&
         (!state.from_tail || state.core_point) && step > core_rows_ && step % core_rows_ == 0 &&
         (state.cached % size_t(core_rows_) == 0 || state.core_point);
}

// Save points: the Pre point `pre_margin_` rows before the prompt end, rounded down to a multiple of the QSA tile
// rows (0: none). Prefill takes it as a cut, with up to kPreMarginSlack rows less if the nearest one is no valid cut.
template <class E>
size_t BatchSession<E>::PreMarginPoint(const Request& state, int step) const {
  constexpr size_t tile = size_t(kQsaUnionTileRows);
  const size_t length = state.options.ids.size();
  if (pre_margin_ <= size_t(kMaxRows) + 1 || length <= pre_margin_ || !SavePointReady(state, step)) return 0;
  const size_t point = (length - pre_margin_) / tile * tile;
  return point > state.cursor + size_t(kMaxRows) ? point : 0;
}

// Save points: the end of the shared header block, rounded down to a multiple of the QSA tile rows (0: none). Only a
// cold open (the header is then below the first grid chunk, and no saved state holds it): the block must be at
// least `header_min_` rows, leave more than 8 rows after it, and no slot may hold that state already.
template <class E>
size_t BatchSession<E>::HeaderPoint(const Request& state, int step) const {
  constexpr size_t tile = size_t(kQsaUnionTileRows);
  const ServeRequest& request = state.options;
  const size_t shared = size_t(request.shared_prefix_tokens);
  if (!header_min_ || shared < header_min_ || state.cached != 0 || !request.images.empty() || !SavePointReady(state, step))
    return 0;
  const size_t point = shared / tile * tile;
  if (point <= state.cursor || point >= size_t(step) || request.ids.size() <= point + size_t(kMaxRows)) return 0;
  return checkpoints_.Holds(Key(request, std::span<const int>(request.ids.data(), point)), request.tenant,
                            RequestAddons(request))
             ? 0
             : point;
}

// b-cut lever 1 (exact resume): an End point on the tile grid whose last chunk piece has more than 8 rows (or is a
// whole chunk) is exact for any extension of more than 8 rows (BestPoint), so the Pre launch of 9 to 12 rows is not
// needed. Only an extension of 8 rows or fewer then loses (it resumes from an older point). Lever 2 (PreCutReady)
// saves the Pre point inside the launch instead, where it can.
template <class E>
bool BatchSession<E>::PreEndExact(const Request& state, int step) const {
  constexpr size_t tile = size_t(kQsaUnionTileRows);
  const size_t length = state.options.ids.size();
  // an End point after a small-row tail is no bulk state (BestPoint), so the Pre point stays.
  if (!exact_resume_ || length % tile || state.cached % tile || BulkEnd(length) < length) return false;
  const size_t rest = (length - state.cached) % size_t(step);
  return rest == 0 || rest > size_t(kMaxRows);
}

// the cut buffer can take the Pre point of this request inside a launch: exact resume
// only (the default path keeps its launches), an engine with joins, no decoders between the layers (the PLE ring
// copy at the cut needs the launch alone), and a request that may take a cut (no MTP history).
template <class E>
bool BatchSession<E>::PreCutReady(const Request& state, bool alone) const {
  if constexpr (!requires { engine_.SetPrefillJoin(PrefillJoinSpec{}); }) return false;
  // The cut's exactness rests on the 4-row QSA union tiles (PrefillPreCutValid). CRUCIBLE_PF_QSA_ROWS=1 drops the
  // union list, so every part runs the per-row flash, which groups rows in 16-row dense blocks when the part ends at
  // or before row 2,048 and runs one row per block above that (prefill_qsa.h LaunchQsaFlashSplit). A cut piece can
  // land on the other side of that boundary than the whole part, and the two forms are not proven bitwise equal
  // (review, Oct 27). No cut with the switch on.
  if (NumericsOn("CRUCIBLE_PF_QSA_ROWS")) return false;
  return exact_resume_ && alone && EngineJoinRows(engine_) > 0 && cache_.cut_ready && cache_.cut_prepare &&
         cache_.cut_save && cache_.checkpoint_save && cache_.cut_ready(state.options);
}

// The retained ledger of a Pre cut: the start of the launch that ends at `pre` in the plan with the Pre stop, as the
// Pre save after that launch records it.
template <class E>
size_t BatchSession<E>::PreCutWindow(const Request& state, int step, size_t pre) const {
  const ServeRequest& request = state.options;
  // The same branch as the merge in Prefill (decoders are none here: PreCutReady).
  if (state.from_tail || EngineLaunchRows(engine_) <= step || (cache_.capture && !cache_.next_capture))
    return state.cursor;
  const size_t warm = state.spec
      ? PrefillWarmupStop(request.mtp_prefix, step, DraftWarmupStart(request.ids.size(), request.mtp_prefix))
      : SIZE_MAX;
  const auto stop = [&](size_t at) {
    return std::min({cache_.capture ? cache_.next_capture(request, at) : SIZE_MAX, warm, pre});
  };
  return PrefillPlainStart(state.cursor, pre, request.ids.size(), step, EngineLaunchRows(engine_), stop);
}

// Row 6 (kSplitGainRows): whether a launch that ends at `launch_end` and saves the frontier at `capture` by its cut
// ends at the frontier instead, so that the next launch can cut at the end Pre point `point` (0: none). Only when
// the point is a valid cut of a launch from the frontier to `launch_end` (PrefillPreCutValid).
template <class E>
bool BatchSession<E>::SplitAtCapture(size_t capture, size_t launch_end, size_t point) {
  return capture && point >= capture + kSplitGainRows && point < launch_end &&
         PrefillPreCutValid(capture, int(launch_end - capture), int(point - capture), NumericsExact());
}

template <class E>
typename BatchSession<E>::JoinedLaunch BatchSession<E>::JoinLaunch(const Request& state, int step,
                                                                   bool capture_cut) const {
  const ServeRequest& request = state.options;
  const size_t end = request.ids.size();
  const int launch = EngineLaunchRows(engine_);
  const size_t raw_warm = state.spec ? DraftWarmupStart(end, request.mtp_prefix) : SIZE_MAX;
  const size_t warm = state.spec ? PrefillWarmupStop(request.mtp_prefix, step, raw_warm) : SIZE_MAX;
  const bool allow_capture = cache_.capture && !state.from_tail;
  const auto next = [&](size_t at) { return allow_capture ? cache_.next_capture(request, at) : SIZE_MAX; };
  // The stop of the plan without joins (above).
  const auto plain = [&](size_t at) { return std::min(next(at), warm); };
  PrefillJoinInput in;
  in.at = state.cursor;
  in.end = end;
  in.step = step;
  in.launch = launch;
  in.join = EngineJoinRows(engine_);
  in.first = next(state.cursor);
  in.second = in.first == SIZE_MAX ? SIZE_MAX : next(in.first);
  in.cut = capture_cut && allow_capture && cache_.cut_ready && cache_.cut_prepare && cache_.cut_capture &&
           cache_.cut_ready(request);
  // The same stop as `plain`: with a different one, the ledger and the cut window describe launches that the plan
  // without joins does not run.
  in.warm = warm;
  const auto plan = PrefillJoinPlan(in);
  JoinedLaunch out;
  out.rows = plan.rows;
  out.cut = plan.cut;
  out.spec.ledger = int(PrefillPlainStart(state.cursor, state.cursor + size_t(plan.rows), end, step, launch, plain) -
                        state.cursor);
  if (plan.cut) {
    out.spec.cut = int(plan.cut - state.cursor);
    out.cut_window = PrefillPlainStart(state.cursor, plan.cut, end, step, launch, plain);
  }
  return out;
}
}  // namespace crucible
