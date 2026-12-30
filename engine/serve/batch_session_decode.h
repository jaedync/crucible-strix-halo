// BatchSession: decode steps, packed verification and the token choice.
#pragma once
#include "batch_session.h"
#include "../runtime/constraint_batch.h"
#include "../runtime/head_support.h"

namespace crucible {
template <class E>
void BatchSession<E>::SetPassRows(int rows, int wide_from) {
  static_assert(kMaxRows == 8 && kPackedRows == 32, "the messages name the limits");
  if (rows < kMaxRows || rows > kPackedRows || wide_from < 0)
    throw std::invalid_argument("packed verify rows must be 8 to 32");
  int engine_max = kPackedRows;
  if (wide_from && rows > kMaxRows) {
    if (slots_ < wide_from) {
      rows = kMaxRows;
    } else {
      engine_max = engine_.MaxPassRows();
      if (engine_max < rows) rows = kMaxRows;
    }
  } else if (!wide_from && rows > kMaxRows && rows > engine_.MaxPassRows()) {
    throw std::invalid_argument("this engine runs packed verify passes of at most 8 rows");
  }
  pass_rows_ = rows;
  wide_from_ = rows > kMaxRows ? wide_from : 0;
  engine_max_pass_rows_ = std::clamp(engine_max, kMaxRows, kPackedRows);
}

template <class E>
std::vector<AddonBucket> BatchSession<E>::PlanStepBuckets(const std::vector<uint64_t>& ids,
                                                          const BucketPlannerOptions& options) const {
  std::map<std::pair<int, bool>, std::vector<BatchSlotAddon>> groups;
  std::map<int, const Request*> slot_to_req;
  for (uint64_t id : ids) {
    const Request& state = *active_.at(id);
    groups[state.Route(state.phase)].push_back(
        {state.slot, 1, state.options.base_tenant, RequestAddons(state.options)});
    slot_to_req[state.slot] = &state;
  }
  std::vector<AddonBucket> buckets;
  for (const auto& [route, slots] : groups) {
    auto group = PlanAddonBuckets(slots, options);
    buckets.insert(buckets.end(), std::make_move_iterator(group.begin()), std::make_move_iterator(group.end()));
  }
  for (AddonBucket& bucket : buckets) {
    for (size_t i = 0; i < bucket.slot_ids.size(); ++i) {
      const Request& state = *slot_to_req.at(bucket.slot_ids[i]);
      if (state.options.addons.IsStock() && state.options.ablate == 0 && state.options.loop_passes == 0) {
        bucket.derived_tenants[i] = state.options.tenant;
      } else if (!rope_setting_.Forced()) {
        bucket.derived_tenants[i] = RopeTenant(bucket.derived_tenants[i], state.options.rope);
      }
    }
  }
  return buckets;
}

template <class E>
std::vector<BatchEvent> BatchSession<E>::Step(const std::vector<uint64_t>& ids) {
  SettlePrompt();
  RequireHealthy();
  if (ids.empty() || ids.size() > size_t(slots_))
    throw std::invalid_argument("batch step must contain one to sixteen active requests");
  std::set<uint64_t> unique;
  for (uint64_t id : ids) {
    if (!unique.insert(id).second || !active_.contains(id) || active_.at(id)->last < 0)
      throw std::invalid_argument("batch step contains a duplicate or inactive request");
    RequireNotHeld(id);
    if (active_.at(id)->spec && (!spec_.commit || !spec_.packed))
      throw std::invalid_argument("this worker decodes a speculative request only with spec_step");
  }
  return DeviceUpdate([&] {
    std::vector<BatchEvent> events;
    const std::set<uint64_t> committed = CommitPending(ids, events);
    std::vector<uint64_t> batch;
    std::map<int, uint64_t> slot_to_id;
    for (uint64_t id : ids) {
      if (committed.contains(id) || !active_.contains(id)) continue;
      const int slot = active_.at(id)->slot;
      if (kv_pool_) kv_pool_->PrepareSlotForDecode(slot);
      batch.push_back(id);
      slot_to_id[slot] = id;
    }
    if (batch.empty()) return events;
    std::map<uint64_t, StepOutput> outputs;
    for (const AddonBucket& bucket : PlanStepBuckets(batch, addon_bucket_options_))
      RunStepBucket(bucket, slot_to_id, outputs);
    std::vector<StepOutput> ordered;
    ordered.reserve(batch.size());
    for (uint64_t id : batch) ordered.push_back(std::move(outputs.at(id)));
    PublishOutputs(ordered, events);
    return events;
  });
}

// The requests whose draft state already holds the next row: each publishes one token with no pass of its own.
template <class E>
std::set<uint64_t> BatchSession<E>::CommitPending(const std::vector<uint64_t>& ids, std::vector<BatchEvent>& events) {
  std::set<uint64_t> committed;
  for (uint64_t id : ids) {
    if (!active_.contains(id)) continue;
    Request& state = *active_.at(id);
    if (!state.spec) continue;
    if (kv_pool_) kv_pool_->PrepareSlotForDecode(state.slot);
    engine_.SelectStream(state.slot);
    const double start = Clock();
    BindRoute(state);
    crucible::ScopedHeadScreenHint commit_hs(engine_, RequestHeadScreenHint(state));
    const auto greedy = spec_.commit(id, state.last);
    if (!greedy) continue;
    const int token = Sample(state, *greedy, 0);
    spec_.packed({id}, {0}, {token});
    state.decode += Clock() - start;
    std::optional<BatchDraftCounts> counts;
    if (kv_pool_ && EndsWithin(state, {&token, 1})) {
      FinishTailPageBeforeRelease(id, {&token, 1});
      PublishTokens(id, {&token, 1}, counts, events);
    } else if (!kv_pool_ || CommitRows(id, {&token, 1}, counts, events)) {
      PublishTokens(id, {&token, 1}, counts, events);
    }
    committed.insert(id);
  }
  return committed;
}

// One forward pass of a bucket, one row for each request.
template <class E>
void BatchSession<E>::RunStepBucket(const AddonBucket& bucket, const std::map<int, uint64_t>& slot_to_id,
                                    std::map<uint64_t, StepOutput>& outputs) {
  std::vector<uint64_t> ids;
  std::vector<int> tokens, slots;
  ids.reserve(bucket.slot_ids.size());
  tokens.reserve(bucket.slot_ids.size());
  slots.reserve(bucket.slot_ids.size());
  for (int slot : bucket.slot_ids) {
    ids.push_back(slot_to_id.at(slot));
    tokens.push_back(active_.at(ids.back())->last);
    slots.push_back(slot);
  }
  const double start = Clock();
  crucible::ScopedHeadScreenHint step_hs(engine_, PassHeadHint(ids, HeadScreenHint::kGreedy));
  BindRoute(*active_.at(ids.front()));
  BindScores(ids, std::identity{});
  const auto& single = *active_.at(ids.front());
  rabitq::Scope screen(engine_, rabitq::MakePlan(single.ActiveSampling(), ids.size() != 1 ||
      single.options.grammar || single.options.top_logprobs || check_));
  const auto greedy = engine_.ForwardBatch(tokens, slots);
  if (greedy.size() != ids.size()) throw std::runtime_error("engine returned the wrong batch width");
  std::vector<int> sampled;
  sampled.reserve(ids.size());
  if (screen.request.packet) {
    const auto& options = single.ActiveSampling();
    const auto position = single.options.ids.size() + single.count;
    const auto id = rabitq::Draw(screen.request, kVocab, options, single.penalties, position);
    // Sample() can reuse the tentative argmax on a greedy row. A failed
    // certificate invalidates that ID as well as the sparse distribution.
    sampled.push_back(id ? *id : sampling::Draw(engine_.CopyLogits(1, 0), options, single.penalties, position));
  } else {
    const auto packets = CollectBatchShortlistPackets(ids);
    // Pre-fill guaranteed armed filtered grammar masks in parallel across independent requests.
    std::vector<Constraint*> batch_grammars(ids.size(), nullptr);
    size_t batch_grammar_count = 0;
    const bool screen_active = HeadScreenFromEnv();
    for (size_t row = 0; row < ids.size(); ++row) {
      Request& st = *active_.at(ids[row]);
      if (!st.options.grammar || st.options.grammar->Free()) continue;
      const sampling::Options& opt = st.ActiveSampling();
      const bool needs_mask = opt.temperature > 0 &&
          (opt.top_k == 0 || opt.top_k > constraint_detail::kFastTopKMax) &&
          (opt.top_k > 0 || opt.top_p < 1 || opt.min_p > 0);
      const bool may_screen = screen_active && !st.options.top_logprobs && sampling::CanScreenSupport(opt);
      if (needs_mask && !may_screen) {
        batch_grammars[row] = st.options.grammar.get();
        ++batch_grammar_count;
      }
    }
    std::vector<std::vector<uint32_t>> batch_masks;
    if (batch_grammar_count >= 2) {
      batch_masks.resize(ids.size());
      FillConstraintMasks(batch_grammars, batch_masks);
    }
    for (size_t row = 0; row < ids.size(); ++row) {
      const std::span<const uint32_t> prefilled =
          batch_masks.empty() ? std::span<const uint32_t>{} : std::span<const uint32_t>(batch_masks[row]);
      sampled.push_back(Sample(*active_.at(ids[row]), greedy[row], int(row), nullptr, packets, prefilled));
    }
  }
  // The draft catch-up reads the pass's rows, so it runs before any next bucket or publication can close a request.
  std::vector<uint64_t> spec_ids;
  std::vector<int> spec_rows, spec_tokens;
  for (size_t row = 0; row < ids.size(); ++row)
    if (active_.at(ids[row])->spec) {
      spec_ids.push_back(ids[row]);
      spec_rows.push_back(int(row));
      spec_tokens.push_back(sampled[row]);
    }
  if (!spec_ids.empty()) spec_.packed(spec_ids, spec_rows, spec_tokens);
  const double elapsed = Clock() - start;
  for (size_t row = 0; row < ids.size(); ++row)
    outputs[ids[row]] = StepOutput{ids[row], {sampled[row]}, elapsed, false};
}

// The head-screen hint that serves every request of one pass.
template <class E>
HeadScreenHint BatchSession<E>::PassHeadHint(const std::vector<uint64_t>& ids, HeadScreenHint hint) const {
  for (uint64_t id : ids) hint = CombineHeadScreenHint(hint, RequestHeadScreenHint(*active_.at(id)));
  return hint;
}

template <class E>
std::vector<bool> BatchSession<E>::CheckVerify(const std::vector<uint64_t>& ids) const {
  RequireHealthy();
  if (ids.empty() || ids.size() > size_t(slots_))
    throw std::invalid_argument("verify step must contain one to sixteen active requests");
  std::set<uint64_t> unique;
  std::vector<bool> speculative;
  for (uint64_t id : ids) {
    if (!unique.insert(id).second || !active_.contains(id) || active_.at(id)->last < 0)
      throw std::invalid_argument("verify step contains a duplicate or inactive request");
    RequireNotHeld(id);
    speculative.push_back(active_.at(id)->spec);
    if (speculative.back() && (!spec_.propose || !spec_.accept || !spec_.settle))
      throw std::invalid_argument("this worker has no packed verification");
  }
  return speculative;
}

// One verify pass for each bucket. All buckets run before the first token is published, so that the pages of a request
// that ends in one bucket serve the requests of the others.
template <class E>
std::vector<BatchEvent> BatchSession<E>::VerifyEvents(const std::vector<uint64_t>& ids,
                                                      const std::vector<bool>& speculative) {
  BucketPlannerOptions verify_opts = addon_bucket_options_;
  verify_opts.max_rows_per_bucket = 0;
  const auto buckets = PlanStepBuckets(ids, verify_opts);
  std::vector<StepOutput> steps;
  if (buckets.size() <= 1) {
    steps = RunVerifyBucket(ids, speculative);
  } else {
    std::map<int, size_t> slot_to_index;
    for (size_t i = 0; i < ids.size(); ++i) slot_to_index[active_.at(ids[i])->slot] = i;
    steps.resize(ids.size());
    for (const AddonBucket& bucket : buckets) {
      std::vector<uint64_t> b_ids;
      std::vector<bool> b_spec;
      b_ids.reserve(bucket.slot_ids.size());
      b_spec.reserve(bucket.slot_ids.size());
      for (int slot : bucket.slot_ids) {
        const size_t idx = slot_to_index.at(slot);
        b_ids.push_back(ids[idx]);
        b_spec.push_back(speculative[idx]);
      }
      auto part = RunVerifyBucket(b_ids, b_spec);
      for (size_t i = 0; i < part.size(); ++i) steps[slot_to_index.at(bucket.slot_ids[i])] = std::move(part[i]);
    }
  }
  std::vector<BatchEvent> events;
  PublishOutputs(steps, events);
  return events;
}

template <class E>
std::vector<typename BatchSession<E>::StepOutput> BatchSession<E>::RunVerifyBucket(
    const std::vector<uint64_t>& ids, const std::vector<bool>& speculative) {
  const double start = Clock();
  BindRoute(*active_.at(ids.front()));
  const std::vector<VerifySpan> spans = ProposeSpans(ids, speculative);
  std::vector<int> firsts;
  int rows = 0;
  for (const VerifySpan& span : spans) {
    firsts.push_back(rows);
    rows += int(span.tokens.size());
  }
  crucible::ScopedHeadScreenHint verify_hs(
      engine_, PassHeadHint(ids, check_ ? HeadScreenHint::kExact : HeadScreenHint::kGreedy));
  BindScores(ids, std::identity{});
  const auto greedy = engine_.ForwardVerifySpans(spans);
  if (greedy.size() != size_t(rows)) throw std::runtime_error("engine returned the wrong verify width");
  // Check mode: copy every row now; draft proposals for the next step reuse the logits buffer.
  std::vector<std::vector<float>> checked;
  if (check_) for (int row = 0; row < rows; ++row) checked.push_back(engine_.CopyLogits(1, row));
  std::vector<std::vector<int>> outputs = AcceptSpans(ids, spans, firsts, greedy);
  if (std::find(speculative.begin(), speculative.end(), true) != speculative.end()) spec_.settle();
  if (check_) CheckRows(ids, spans, firsts, outputs, checked);
  const double elapsed = Clock() - start;
  std::vector<StepOutput> steps;
  steps.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i)
    steps.push_back(StepOutput{ids[i], std::move(outputs[i]), elapsed, speculative[i]});
  return steps;
}

// The rows of one packed pass: each request's last token, then its drafts within its row cap.
template <class E>
std::vector<VerifySpan> BatchSession<E>::ProposeSpans(const std::vector<uint64_t>& ids,
                                                      const std::vector<bool>& speculative) {
  const int cap_rows = PackedCap(int(ids.size()));
  std::vector<int> want(ids.size(), 0);
  if (spec_.want && cap_rows > int(ids.size()))
    for (size_t i = 0; i < ids.size(); ++i)
      if (speculative[i]) want[i] = spec_.want(ids[i], active_.at(ids[i])->last);
  const auto caps = DraftCapsFor(speculative, want, cap_rows, verify_turn_++);
  std::map<uint64_t, VerifySpan> grouped;
  if (spec_.propose_all) grouped = ProposeGrouped(ids, caps);
  std::vector<VerifySpan> spans;
  spans.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    const Request& state = *active_.at(ids[i]);
    if (kv_pool_) kv_pool_->PrepareSlotForDecode(state.slot);
    VerifySpan span{state.slot, {state.last}, 0, 1};
    if (state.spec) {
      if (const auto found = grouped.find(ids[i]); found != grouped.end()) {
        span = std::move(found->second);
      } else {
        engine_.SelectStream(state.slot);
        span = spec_.propose(ids[i], state.last, state.Remaining(), state.options.ids.size() + state.count, caps[i]);
      }
      span.stream = state.slot;
      if (span.tokens.empty() || span.tokens.front() != state.last || span.tokens.size() > size_t(1 + caps[i]))
        throw std::logic_error("speculative proposal does not fit its row cap");
    }
    spans.push_back(std::move(span));
  }
  return spans;
}

// One proposal call for all speculative requests of the pass.
template <class E>
std::map<uint64_t, VerifySpan> BatchSession<E>::ProposeGrouped(const std::vector<uint64_t>& ids,
                                                               const std::vector<int>& caps) {
  std::vector<uint64_t> group, positions;
  std::vector<int> lasts, group_caps;
  std::vector<size_t> remaining;
  for (size_t i = 0; i < ids.size(); ++i) {
    const Request& state = *active_.at(ids[i]);
    if (!state.spec) continue;
    group.push_back(ids[i]);
    lasts.push_back(state.last);
    remaining.push_back(state.Remaining());
    positions.push_back(state.options.ids.size() + state.count);
    group_caps.push_back(caps[i]);
  }
  const auto proposed = spec_.propose_all(group, lasts, remaining, positions, group_caps);
  if (proposed.size() != group.size()) throw std::logic_error("grouped proposal count does not match");
  std::map<uint64_t, VerifySpan> grouped;
  for (size_t k = 0; k < group.size(); ++k) grouped.emplace(group[k], proposed[k]);
  return grouped;
}

// The tokens that each request takes from its rows: a sample for a plain request, the accepted drafts and the token
// after them for a speculative one.
template <class E>
std::vector<std::vector<int>> BatchSession<E>::AcceptSpans(const std::vector<uint64_t>& ids,
                                                           const std::vector<VerifySpan>& spans,
                                                           const std::vector<int>& firsts,
                                                           std::span<const int> greedy) {
  const auto packets = CollectVerifyShortlistPackets(ids, firsts, spans, int(greedy.size()));
  std::vector<std::vector<int>> outputs;
  for (size_t i = 0; i < ids.size(); ++i) {
    Request& state = *active_.at(ids[i]);
    const auto span = greedy.subspan(size_t(firsts[i]), spans[i].tokens.size());
    if (!state.spec) {
      outputs.push_back({Sample(state, span[0], firsts[i], nullptr, packets)});
      continue;
    }
    if (!packets.empty() && spec_.accept_compact)
      outputs.push_back(spec_.accept_compact(ids[i], firsts[i], span, packets.subspan(size_t(firsts[i]), span.size())));
    else
      outputs.push_back(spec_.accept(ids[i], firsts[i], span));
    if (outputs.back().empty() || outputs.back().size() > spans[i].tokens.size())
      throw std::runtime_error("speculative acceptance returned no tokens");
  }
  return outputs;
}

// Rows [0, n) of a span have fully accepted prefixes (row 0 reads the last token; row k the k-th accepted
// draft), so their logits depend only on the request: equal keys across runs must hash equal.
template <class E>
void BatchSession<E>::CheckRows(const std::vector<uint64_t>& ids, const std::vector<VerifySpan>& spans,
                                const std::vector<int>& firsts, const std::vector<std::vector<int>>& outputs,
                                const std::vector<std::vector<float>>& checked) {
  for (size_t i = 0; i < ids.size(); ++i) {
    const Request& state = *active_.at(ids[i]);
    const uint64_t prompt = Fnv1a(std::span<const int>(state.options.ids));
    const uint64_t position = state.options.ids.size() + state.count;
    for (size_t k = 0; k < outputs[i].size(); ++k) {
      const auto& row = checked.at(size_t(firsts[i]) + k);
      check_.Row(prompt, position + k, spans[i].tokens.at(k), Fnv1a(row.data(), row.size() * sizeof(float)));
    }
  }
}

template <class E>
std::vector<BatchEvent> BatchSession<E>::SpecStep(uint64_t id) {
  SettlePrompt();
  RequireHealthy();
  if (!active_.contains(id) || active_.at(id)->last < 0 || !active_.at(id)->spec)
    throw std::invalid_argument("spec_step needs an active speculative request after prefill");
  RequireNotHeld(id);
  return DeviceUpdate([&] {
    Request& state = *active_.at(id);
    if (kv_pool_) kv_pool_->PrepareSlotForDecode(state.slot);
    engine_.SelectStream(state.slot);
    const double start = Clock();
    BindRoute(state);
    const std::vector<int> tokens =
        spec_.step(id, state.last, state.Remaining(), state.options.ids.size() + state.count);
    // A solo step verifies at most kSpecSpanMax rows (CRUCIBLE_SPEC_SPAN; kMaxRows on the trunk path).
    if (tokens.empty() || tokens.size() > size_t(kSpecSpanMax))
      throw std::runtime_error("spec step returned no tokens");
    std::vector<BatchEvent> events;
    PublishOutputs({StepOutput{id, tokens, Clock() - start, true}}, events);
    return events;
  });
}

template <class E>
sampling::ShortlistPackets BatchSession<E>::CollectBatchShortlistPackets(const std::vector<uint64_t>& ids) {
  if constexpr (requires { engine_.TargetShortlistPackets(int(ids.size()), 0, sampling::ShortlistRowSpecs{}); }) {
    static_assert(std::is_same_v<decltype(engine_.TargetShortlistPackets(int(ids.size()), 0,
                                                                         sampling::ShortlistRowSpecs{})),
                                 sampling::ShortlistPackets>);
    const int rows = int(ids.size());
    if (rows < 1 || rows > sampling::kShortlistMaxRows) return {};
    sampling::ShortlistRowSpecs specs{};
    bool any = false;
    for (int r = 0; r < rows; ++r) {
      const Request& s = *active_.at(ids[size_t(r)]);
      if (s.options.grammar || s.options.top_logprobs) continue;
      sampling::FillShortlistRowSpec(specs, r, s.ActiveSampling(), std::nullopt, false, &s.penalties);
      any |= specs.k[r] > 0;
    }
    if (!any) return {};
    auto packets = engine_.TargetShortlistPackets(rows, 0, specs);
    if (!packets.empty() && packets.size() != size_t(rows))
      throw std::runtime_error("incorrect shortlist packet width");
    return packets;
  }
  return {};
}

template <class E>
sampling::ShortlistPackets BatchSession<E>::CollectVerifyShortlistPackets(const std::vector<uint64_t>& ids,
                                                                          const std::vector<int>& firsts,
                                                                          const std::vector<VerifySpan>& spans,
                                                                          int rows) {
  if constexpr (requires { engine_.TargetShortlistPackets(rows, 0, sampling::ShortlistRowSpecs{}); }) {
    static_assert(std::is_same_v<decltype(engine_.TargetShortlistPackets(rows, 0, sampling::ShortlistRowSpecs{})),
                                 sampling::ShortlistPackets>);
    if (rows < 1 || rows > sampling::kShortlistMaxRows) return {};
    sampling::ShortlistRowSpecs specs{};
    bool any = false;
    for (size_t i = 0; i < ids.size(); ++i) {
      const Request& s = *active_.at(ids[i]);
      if (s.options.grammar || s.options.top_logprobs) continue;
      const int first = firsts[i];
      const int len = int(spans[i].tokens.size());
      sampling::FillShortlistRowSpec(specs, first, s.ActiveSampling(), std::nullopt, false, &s.penalties);
      any |= specs.k[first] > 0;
      for (int r = 1; r < len; ++r) {
        const auto extra = std::span<const int>(spans[i].tokens).subspan(1, size_t(r));
        sampling::FillPhaseShortlist(specs, first + r, s.options.sampling, s.options, s.phase, &s.penalties, extra);
        any |= specs.k[first + r] > 0;
      }
    }
    if (!any) return {};
    auto packets = engine_.TargetShortlistPackets(rows, 0, specs);
    if (!packets.empty() && packets.size() != size_t(rows))
      throw std::runtime_error("incorrect shortlist packet width");
    return packets;
  }
  return {};
}

// `saved`: the row's logits, copied already (fix A); else they are copied from the engine's row `row`. An End
// resume runs no row, so the engine's buffer then holds a later step's logits: the saved row is the only source.
template <class E>
int BatchSession<E>::Sample(Request& state, int greedy, int row, const std::shared_ptr<const std::vector<float>>& saved,
                            sampling::ShortlistPackets packets, std::span<const uint32_t> prefilled_mask) {
  if constexpr (requires { engine_.TokenConfidence(row); }) {
    // A fork uses the donor's retained score. The mapped buffer may already contain a later pass.
    if (state.options.crucible_confidence && !(state.forked && !state.count))
      state.tok_conf = engine_.TokenConfidence(row);
  }
  const sampling::Options& active = state.ActiveSampling();
  if constexpr (requires { engine_.TargetHeadSupport(1, row, active.temperature); }) {
    if (!saved && !state.options.top_logprobs && (!active.top_k || state.options.grammar) &&
        sampling::CanScreenSupport(active) && HeadScreenFromEnv()) {
      const auto support = engine_.TargetHeadSupport(1, row, active.temperature);
      if (!support.empty()) {
        if (auto token = sampling::TryHeadDraw(support.front(), engine_.Vocabulary(), active, state.penalties,
                                               state.options.ids.size() + state.count, state.options.grammar.get()))
          return *token;
      }
    }
  }
  if (state.options.grammar) return ConstrainedSample(state, greedy, row, saved, prefilled_mask);
  if (!active.HostDraw() || state.penalties.DryKeepsGreedy(active, greedy)) {
    CheckToken(greedy);
    if (state.options.top_logprobs) {
      // The row the sampler would copy. The token stays the device's greedy ID; the event carries both.
      state.top = TopLogprobs(saved ? *saved : engine_.CopyLogits(1, row), state.options.top_logprobs);
    }
    return greedy;
  }
  if (!saved && !packets.empty() && !state.options.top_logprobs && row >= 0 && size_t(row) < packets.size()) {
    if (auto dist = sampling::VerifyShortlistPacket(packets[size_t(row)], active, state.penalties))
      return dist->KeyedSample(active.seed, state.options.ids.size() + state.count);
  }
  const auto logits = saved ? *saved : engine_.CopyLogits(1, row);
  // A penalized scoring request: raw log-probabilities (as other engines's default), the penalized greedy token.
  if (state.options.top_logprobs) state.top = TopLogprobs(logits, state.options.top_logprobs);
  // Keyed law: the draw depends only on (seed, absolute position, token), as in serial generation. The penalties
  // see the prompt and the published tokens only, so the draw depends on the request alone.
  return sampling::DrawAfterScreen(logits, active, state.penalties, state.options.ids.size() + state.count, greedy);
}

// Structured output: the masked target (constraint.h), committed to the request's grammar.
template <class E>
int BatchSession<E>::ConstrainedSample(Request& state, int greedy, int row,
                                       const std::shared_ptr<const std::vector<float>>& saved,
                                       std::span<const uint32_t> prefilled_mask) {
  Constraint& grammar = *state.options.grammar;
  const sampling::Options& active = state.ActiveSampling();
  const auto copy = [&] { return saved ? *saved : engine_.CopyLogits(1, row); };
  // Penalized: the penalties first, then the grammar's choice (ChoosePenalized); neutral phases skip this.
  if (active.Penalized() && !state.penalties.DryKeepsGreedy(active, greedy))
    return ChoosePenalized(grammar, copy(), active, state.penalties,
                           state.options.ids.size() + state.count, prefilled_mask);
  if (active.temperature == 0) {
    CheckToken(greedy);
    return ChooseGreedy(grammar, greedy, copy);
  }
  const auto logits = copy();
  return ChooseKeyed(grammar, logits, active, active.seed,
                     state.options.ids.size() + state.count, prefilled_mask);
}
}  // namespace crucible
