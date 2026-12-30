// BatchSpecDecoderT: the drafts of a step, for one request or for a group.
#pragma once
#include "batch_spec_decoder.h"
#include "../runtime/constraint_batch.h"

// Bound forced inputs by the same temporal, stop and routing limits as neural proposals.
template <class E>
void BatchSpecDecoderT<E>::PlanTargetsWithContext(State& s, Proposal& p, int cap, size_t remaining, int context_limit,
                                                  crucible::ConstraintRow first) {
  if (!s.grammar) return;
  std::vector<int> drafts(p.input.begin() + 1, p.input.end());
  if (s.grammar->Free() || s.phases.HasMultiTokenToolDelimiters()) {
    crucible::CutDrafts(*s.grammar, drafts);
  } else {
    const int room = std::min({cap, crucible::DraftRoom(remaining), context_limit - int(p.base) - 1});
    p.masks = crucible::PlanConstraint(*s.grammar, drafts, room, s.stops, std::move(first));
    // A forced replacement cannot calibrate a rejected neural prediction.
    if (!p.lookup && !std::equal(drafts.begin(), drafts.end(), p.input.begin() + 1, p.input.end())) s.buckets.clear();
    s.phases.LimitDrafts(drafts, s.phase, kTopK, s.buckets);
    p.masks.resize(drafts.size() + 1);
  }
  if (s.buckets.size() > drafts.size()) s.buckets.resize(drafts.size());
  p.input.resize(1);
  p.input.insert(p.input.end(), drafts.begin(), drafts.end());
}

template <class E>
void BatchSpecDecoderT<E>::PlanTargets(State& s, Proposal& p, int cap, size_t remaining,
                                       crucible::ConstraintRow first) {
  PlanTargetsWithContext(s, p, cap, remaining, engine_.Context(), std::move(first));
}

// Drafts up to `cap` tokens (bounded as serial generation bounds them) and returns the verify rows: the
// last emitted token, then the drafts. Mirrors one greedy RunGen iteration (lookup, overlap, and head_auto
// off) or SampledGeneration::Serial and Step (without lookup or snapshots).
template <class E>
std::vector<int> BatchSpecDecoderT<E>::Propose(State& s, int last, size_t remaining, uint64_t next, int cap,
                                               crucible::ConstraintRow prefilled_first) {
  Pending(s, last);
  if (cap > 0) EnsureMtpReady(s);
  if (!s.mtp_needs_reset) Trim(s, kMaxRows);
  s.buckets.clear();
  Proposal p;
  p.input = {last};
  p.base = engine_.Length();
  p.next = next;
  s.ar_skip_flush = false;
  crucible::ConstraintRow first = std::move(prefilled_first);
  if (first.mask.empty() && s.grammar && s.grammar->Armed() && !s.phases.HasMultiTokenToolDelimiters())
    first = crucible::LegalRow(*s.grammar);
#ifdef QWEN4_MODEL_TARGET
  if (s.dflash && first.Forced()) s.paired.reset();
  else if (s.dflash) ProposeDFlash(s, p, last, remaining, cap);
#endif
  if (!s.mtp_off) {
    // DRY can change a verified target, but need not change how the device proposes a draft.
    const bool sampled = !s.ActiveSampling().GreedyProposal();
    FitMtp(s, int(s.ctoks.size()), std::max(s.spec, s.lookup));
    const int bound = BoundedDraftDepth(std::max(s.spec, s.lookup), engine_.Context(), int(p.base), s.mpos,
                                        int(s.ctoks.size()), engine_.StreamMtpRows(s.slot));
    const int limit = sampled ? std::min(bound, int(remaining) - 1) : bound;
    // Greedy drafts stop at the token limit too: the step commits at most drafts + 1 tokens.
    const int room = crucible::DraftRoom(remaining);
    // One token left (a pause or the end) needs no draft, but a held request can go on after it.
    if (bound <= 0) s.mtp_off = true;
    else if (cap > 0 && limit > 0) {
      const int depth = std::min({s.spec, limit, cap, room});
      const int copy_depth = std::min({std::max(s.spec, s.lookup), limit, cap, room});
      if (s.lookup && (s.history.Empty() || s.history.Back() != last))
        throw std::logic_error("lookup history does not match the emitted tokens");
      auto drafts = first.Forced() ? std::vector<int>{} : Lookup(s, copy_depth);
      if (first.Forced() || !drafts.empty()) {
        // A lead already in flight uses the same stream. The KV-only write supersedes it.
        s.lead = 0;
        const int rows = int(s.ctoks.size());
        engine_.Mtp(stk_[s.slot], s.ctoks.data(), rows, s.mpos, false);
        s.mpos += rows;
        p.lookup = !drafts.empty();
        crucible::TrimDrafts(drafts, s.stops, copy_depth);
      } else {
        drafts = sampled ? SampledDrafts(s, depth, copy_depth, next, p.lookup)
                         : GreedyDrafts(s, depth, copy_depth, p.lookup);
      }
      s.phases.LimitDrafts(drafts, s.phase, kTopK, s.buckets);
      p.input.insert(p.input.end(), drafts.begin(), drafts.end());
      p.consumed = true;
    }
  }
  PlanTargets(s, p, p.consumed || s.mtp_off ? cap : 0, remaining, std::move(first));
  ++s.steps;
  if (p.lookup) { ++s.lookup_steps; s.lookup_proposed += int(p.input.size()) - 1; }
  s.proposal = std::move(p);
  return s.proposal.input;
}

// Group catch-up rows, then group each chain level. At wide concurrency (C >= kWideDecoders), sampled
// requests join grouped MTP passes too: Flash-Next draws exact keyed drafts from one GPU shortlist pass,
// while Qwen4 uses the device's greedy guesses. Only the target's keyed law and penalties emit tokens.
template <class E>
std::vector<crucible::VerifySpan> BatchSpecDecoderT<E>::ProposeAll(
    const std::vector<uint64_t>& ids, const std::vector<int>& last, const std::vector<size_t>& remaining,
    const std::vector<uint64_t>& position, const std::vector<int>& cap) {
  // High-concurrency pure AR pass (C >= kArDecoders with zero draft budget): skip MTP catch-up and Flush().
  const bool pure_ar_skip = ids.size() >= size_t(crucible::kArDecoders) &&
      std::all_of(cap.begin(), cap.end(), [](int c) { return c <= 0; });
  if (pure_ar_skip) return SkipDrafts(ids, last, position);
#ifdef QWEN4_MODEL_TARGET
  if (engine_.HasDFlash2()) PackDFlash(ids, last, remaining, cap);
#endif
  const bool group_draws = ids.size() >= size_t(crucible::kWideDecoders);
  const int context_limit = engine_.Context();
  // Pre-fill row-0 masks in parallel for independent requests that will take the Propose path.
  std::vector<crucible::Constraint*> propose_grammars(ids.size(), nullptr);
  size_t propose_grammar_count = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    State& s = states_.at(ids[i]);
    const bool direct_propose =
        (!group_draws && !s.ActiveSampling().GreedyProposal()) || s.mtp_off || cap[i] <= 0 || remaining[i] <= 1;
    if (direct_propose && s.grammar && s.grammar->Armed() && !s.phases.HasMultiTokenToolDelimiters()) {
      propose_grammars[i] = s.grammar.get();
      ++propose_grammar_count;
    }
  }
  std::vector<crucible::ConstraintRow> prefilled_firsts;
  if (propose_grammar_count >= 2) prefilled_firsts = crucible::LegalRowsBatch(propose_grammars);

  std::vector<crucible::VerifySpan> out(ids.size());
  std::vector<Chain> chains;
  for (size_t i = 0; i < ids.size(); ++i) {
    State& s = states_.at(ids[i]);
    engine_.SelectStream(s.slot);
    if ((!group_draws && !s.ActiveSampling().GreedyProposal()) || s.mtp_off || cap[i] <= 0 || remaining[i] <= 1) {
      crucible::ConstraintRow first = prefilled_firsts.empty() ? crucible::ConstraintRow{} : std::move(prefilled_firsts[i]);
      out[i] = {s.slot, Propose(s, last[i], remaining[i], position[i], cap[i], std::move(first)), s.replay, 1,
                s.proposal.masks};
      continue;
    }
    if (auto chain = OpenChain(s, last[i], remaining[i], position[i], cap[i], group_draws)) {
      chain->index = i;
      chains.push_back(std::move(*chain));
    } else {
      PlanTargetsWithContext(s, s.proposal, cap[i], remaining[i], context_limit);
      out[i] = {s.slot, s.proposal.input, s.replay, 1, s.proposal.masks};
    }
  }
  ChainCatchUp(chains);
  // At high concurrency (C >= kArDecoders), a 2nd draft chain adds ~16% step time (R=24 -> R=32 verify + extra MTP
  // pass); only open it when expected marginal yield exceeds that cost (code ~0.32 passes -> R=32, prose ~0.19 stays
  // R=24).
  const bool wide_batch = chains.size() >= size_t(crucible::kArDecoders);
  for (Chain& c : chains) FirstDraft(c, wide_batch);
  for (int k = 1; ChainLevel(chains, k, wide_batch);) ++k;
  std::vector<crucible::Constraint*> chain_grammars(chains.size(), nullptr);
  for (size_t k = 0; k < chains.size(); ++k) {
    Chain& c = chains[k];
    State& s = *c.s;
    Proposal& p = s.proposal;
    s.phases.LimitDrafts(c.drafts, s.phase, kTopK, s.buckets);
    p.input.insert(p.input.end(), c.drafts.begin(), c.drafts.end());
    if (s.grammar) chain_grammars[k] = s.grammar.get();
  }
  crucible::RunConstraintBatchAdaptive(chain_grammars, [&](size_t k) {
    Chain& c = chains[k];
    PlanTargetsWithContext(*c.s, c.s->proposal, cap[c.index], remaining[c.index], context_limit);
  });
  for (Chain& c : chains) {
    State& s = *c.s;
    Proposal& p = s.proposal;
    p.consumed = true;
    ++s.steps;
    if (p.lookup) { ++s.lookup_steps; s.lookup_proposed += int(p.input.size()) - 1; }
    out[c.index] = {s.slot, p.input, s.replay, 1, p.masks};
  }
  return out;
}

// One plain row for each request: no draft and no MTP pass.
template <class E>
std::vector<crucible::VerifySpan> BatchSpecDecoderT<E>::SkipDrafts(const std::vector<uint64_t>& ids,
                                                                   const std::vector<int>& last,
                                                                   const std::vector<uint64_t>& position) {
  const int context_limit = engine_.Context();
  std::vector<State*> states_vec;
  states_vec.reserve(ids.size());
  std::vector<crucible::Constraint*> skip_grammars(ids.size(), nullptr);
  for (size_t i = 0; i < ids.size(); ++i) {
    State& s = states_.at(ids[i]);
    engine_.SelectStream(s.slot);
    Pending(s, last[i]);
    s.buckets.clear();
    Proposal p;
    p.input = {last[i]};
    p.base = engine_.Length();
    p.next = position[i];
    p.consumed = false;
    s.proposal = std::move(p);
    s.ar_skip_flush = true;
    ++s.steps;
    states_vec.push_back(&s);
    if (s.grammar) skip_grammars[i] = s.grammar.get();
  }
  crucible::RunConstraintBatchAdaptive(skip_grammars, [&](size_t i) {
    State& s = *states_vec[i];
    PlanTargetsWithContext(s, s.proposal, 0, 1, context_limit);
  });
  std::vector<crucible::VerifySpan> out(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    State& s = *states_vec[i];
    out[i] = {s.slot, s.proposal.input, s.replay, 1, s.proposal.masks};
  }
  return out;
}

// Starts the grouped draft chain of a request whose slot is selected. Returns none when the context has no room for a
// draft: the proposal is then the last token alone.
template <class E>
std::optional<typename BatchSpecDecoderT<E>::Chain> BatchSpecDecoderT<E>::OpenChain(State& s, int last,
                                                                                    size_t remaining, uint64_t next,
                                                                                    int cap, bool group_draws) {
  Pending(s, last);
  EnsureMtpReady(s);
  Trim(s, kMaxRows);
  s.ar_skip_flush = false;
  s.buckets.clear();
  Proposal p;
  p.input = {last};
  p.base = engine_.Length();
  p.next = next;
  p.packed_draw = group_draws;
  s.proposal = p;
  FitMtp(s, int(s.ctoks.size()), std::max(s.spec, s.lookup));
  const int limit = BoundedDraftDepth(std::max(s.spec, s.lookup), engine_.Context(), int(p.base), s.mpos,
                                      int(s.ctoks.size()), engine_.StreamMtpRows(s.slot));
  if (limit <= 0) {
    s.mtp_off = true;
    ++s.steps;
    return std::nullopt;
  }
  if (s.lookup && (s.history.Empty() || s.history.Back() != last))
    throw std::logic_error("lookup history does not match the emitted tokens");
  Chain c;
  c.s = &s;
  c.rc = int(s.ctoks.size());
  c.draft_phase = s.phase;
  const int room = crucible::DraftRoom(remaining);
  c.depth = std::min({s.spec, limit, cap, room});
  c.copy_depth = std::min({std::max(s.spec, s.lookup), limit, cap, room});
  return c;
}

// The rows of one grouped MTP pass (all 12-16 streams in one pass when supported).
template <class E>
int BatchSpecDecoderT<E>::MtpRowCap() const {
  if constexpr (requires { engine_.MtpMaxRows(); }) return std::max(kMaxRows, engine_.MtpMaxRows());
  else return kMaxRows;
}

// Flash-Next grouped sampled drafts: collect per-row certified top-k packets in one GPU launch right
// after MtpSpans and draw each stream's keyed draft with its provisional penalty history.
// On Qwen4 C=16 (depth ~ 1), greedy guesses already reach ~74% acceptance and shortlist overhead costs net tok/s.
template <class E>
void BatchSpecDecoderT<E>::SampleGroupedDrafts([[maybe_unused]] std::vector<DraftChoice>& choices,
                                               [[maybe_unused]] std::span<Chain* const> chains) {
#ifndef QWEN4_MODEL_TARGET
  sampling::ShortlistRowSpecs specs{};
  if constexpr (requires { engine_.MtpSpanShortlistPackets(0, specs); }) {
    bool any = false;
    for (size_t j = 0; j < choices.size(); ++j) {
      const Chain& c = *chains[j];
      const State& s = *c.s;
      const auto& active = s.phases.Active(s.sampling, c.draft_phase);
      if (!active.HostDraw() || !sampling::CanPenaltyShortlist(active)) continue;
      specs.k[j] = uint8_t(active.top_k);
      specs.margin[j] = sampling::PenaltyShortlistMargin(active, s.penalties, c.drafts);
      any = true;
    }
    if (!any) return;
    const auto packets = engine_.MtpSpanShortlistPackets(int(choices.size()), specs);
    if (packets.size() != choices.size()) return;
    for (size_t j = 0; j < choices.size(); ++j) {
      if (!specs.k[j]) continue;
      Chain& c = *chains[j];
      State& s = *c.s;
      const auto& active = s.phases.Active(s.sampling, c.draft_phase);
      sampling::ProvisionalTokens prov(s.penalties);
      for (int tok : c.drafts) prov.Add(tok);
      if (auto dist = sampling::VerifyShortlistPacket(packets[j], active, s.penalties))
        choices[j].token = dist->KeyedSample(active.seed, s.proposal.next + uint64_t(c.drafts.size()));
    }
  }
#endif
}

// Catch-up rows, packed into passes up to MtpRowCap. Each pass gives its chains their first draft.
template <class E>
void BatchSpecDecoderT<E>::ChainCatchUp(std::vector<Chain>& chains) {
  const int row_cap = MtpRowCap();
  for (size_t begin = 0; begin < chains.size();) {
    std::vector<typename E::MtpSpan> spans;
    std::vector<Chain*> pass;
    int rows = 0;
    for (size_t i = begin; i < chains.size() && pass.size() < size_t(kMaxStreams) && rows + chains[i].rc <= row_cap;
         ++i) {
      State& s = *chains[i].s;
      rows += chains[i].rc;
      spans.push_back({s.slot, stk_[s.slot], s.ctoks, s.mpos, true});
      pass.push_back(&chains[i]);
    }
    auto choices = TimedShared(pass, [&] { return engine_.MtpSpans(spans); });
    SampleGroupedDrafts(choices, pass);
    for (size_t j = 0; j < pass.size(); ++j) {
      Chain& c = *pass[j];
      c.drafts = {choices[j].token};
      c.margin = choices[j].margin;
      c.draft_phase = c.s->phases.Next(c.draft_phase, c.drafts.back());
      c.s->mpos += c.rc;
      // All spans score, so MtpSpans leaves one stack per chain in span order.
      if (c.depth > 1) CopyTrunk(stk_[c.s->slot], kMaxRows, int(j), 1);
    }
    begin += pass.size();
  }
}

// First draft: lookup, then the chain policy decides whether the chain continues.
template <class E>
void BatchSpecDecoderT<E>::FirstDraft(Chain& c, bool wide_batch) {
  State& s = *c.s;
  Proposal& p = s.proposal;
  auto copied = Lookup(s, c.copy_depth, c.drafts.front());
  if (copied.size() > 1 && copied.front() == c.drafts.front()) {
    p.lookup = true;
    c.drafts = copied;
    crucible::TrimDrafts(c.drafts, s.stops, c.copy_depth);
    c.open = false;
  } else if (!KeepDraft(c, c.margin, 0, wide_batch)) {
    c.drafts.clear();
  }
  // No chain call follows a stop ID.
  if (!p.lookup && !c.drafts.empty() && crucible::IsStopToken(s.stops, c.drafts.front())) c.open = false;
}

// The chain policy for draft k: whether the verify pass takes it, and in c.open whether the chain computes one more.
template <class E>
bool BatchSpecDecoderT<E>::KeepDraft(Chain& c, float margin, int k, bool wide_batch) {
  constexpr float kWideChainMinYield = 0.22f;
  State& s = *c.s;
  const bool sampled = !s.ActiveSampling().GreedyProposal();
  const bool deeper = k + 1 < c.depth;
  c.open = false;
  if (s.value) {
    const int bucket = crucible::DraftMarginBucket(margin);
    const auto& cal = sampled ? s.sampled_cal : s.greedy_cal;
    const float pk = cal.P(bucket, k);
    if (!c.value.Keep(costs_, pk)) return false;
    c.value.Add(pk);
    s.buckets.push_back(bucket);
    const float mean = cal.NextMean(k + 1);
    const bool wide_ok = !wide_batch || (c.value.q * mean >= kWideChainMinYield * c.value.e);
    c.open = deeper && wide_ok && c.value.Try(costs_, mean);
    return true;
  }
#ifndef QWEN4_MODEL_TARGET
  c.q *= sampled ? SampledDepthConfidence(margin) : DraftAcceptProb(margin);
  const float next_q = c.q * (sampled ? 0.75f : engine_.DraftPrior());
#else
  c.q *= DraftAcceptProb(margin);
  const float next_q = c.q * engine_.DraftPrior();
#endif
  // The first draft costs no pass of its own, so the verify pass always takes it.
  if (k > 0 && c.q < s.draft_q) return false;
  const bool wide_ok = !wide_batch || next_q >= 0.50f;
  c.open = deeper && wide_ok && next_q >= s.draft_q;
  return true;
}

// Draft k of every open chain: up to min(MtpRowCap, kMaxStreams) streams in one MtpSpans launch. Returns false when no
// chain is open.
template <class E>
bool BatchSpecDecoderT<E>::ChainLevel(std::vector<Chain>& chains, int k, bool wide_batch) {
  std::vector<Chain*> level;
  for (Chain& c : chains)
    if (c.open) level.push_back(&c);
  const size_t level_cap = size_t(std::min(MtpRowCap(), kMaxStreams));
  for (size_t base = 0; base < level.size(); base += level_cap) {
    const auto pass = std::span<Chain* const>(level).subspan(base, std::min(level_cap, level.size() - base));
    std::vector<typename E::MtpSpan> spans;
    for (const Chain* c : pass)
      spans.push_back({c->s->slot, stk_[c->s->slot] + size_t(kMaxRows) * kWide, {c->drafts.back()},
                       c->s->mpos + k - 1, true});
    auto choices = TimedShared(pass, [&] { return engine_.MtpSpans(spans); });
    SampleGroupedDrafts(choices, pass);
    for (size_t j = 0; j < pass.size(); ++j) {
      Chain& c = *pass[j];
      State& s = *c.s;
      const int next = choices[j].token;
      if (!KeepDraft(c, choices[j].margin, k, wide_batch)) continue;
      c.drafts.push_back(next);
      c.draft_phase = s.phases.Next(c.draft_phase, next);
      if (crucible::IsStopToken(s.stops, next)) c.open = false;
      if (c.open) CopyTrunk(stk_[s.slot], kMaxRows, int(j), 1);
    }
  }
  return !level.empty();
}

// As RunGen with --lookup: a copied chain replaces the MTP chain when the MTP's first draft agrees with it.
template <class E>
std::vector<int> BatchSpecDecoderT<E>::GreedyDrafts(State& s, int depth, int copy_depth, bool& lookup) {
  float* stk = stk_[s.slot];
  const int rc = int(s.ctoks.size());
  // CRUCIBLE_DRAFT_CHAIN lead: the pass already ran for this exact state; take its choice (and its kept stack).
  const uint64_t epoch = std::exchange(s.lead, 0);
  const bool led = epoch != 0 && epoch == engine_.LeadEpoch() && s.lead_mpos == s.mpos &&
                   s.lead_base == engine_.Length() && s.lead_ctoks == s.ctoks;
  std::vector<int> drafts{led ? Timed(s, [&] { return engine_.MtpLeadWait(epoch).token; })
                              : Timed(s, [&] { return engine_.Mtp(stk, s.ctoks.data(), rc, s.mpos, true, false); })[rc - 1]};
  s.mpos += rc;
  auto copied = Lookup(s, copy_depth, drafts.front());
  if (copied.size() > 1) {
    lookup = true;
    crucible::TrimDrafts(copied, s.stops, copy_depth);
    return copied;
  }
  if (depth <= 0) return {};
  const auto chain = [&](int k, const int* previous) {
    const bool kept = led && k == 1;  // the lead copied its last stack to stk row kMaxRows; H() is scratch since
    if (!kept) CopyTrunk(stk, kMaxRows, k == 1 ? rc - 1 : 0, 1);
    return Timed(s, [&] { return engine_.Mtp(stk + size_t(kMaxRows) * kWide, previous, 1, s.mpos + k - 1, true, false); })[0];
  };
  if (s.value)
    return ValueChain(s, s.greedy_cal, drafts.front(), engine_.DraftMargin(), depth, [&](int k, int previous) {
      const int next = chain(k, &previous);
      return std::pair<int, float>{next, engine_.DraftMargin()};
    });
  float q = DraftAcceptProb(engine_.DraftMargin());
  for (int k = 1; k < depth; ++k) {
    if (q * engine_.DraftPrior() < s.draft_q || crucible::IsStopToken(s.stops, drafts.back())) break;
    const int next = chain(k, &drafts.back());
    q *= DraftAcceptProb(engine_.DraftMargin());
    if (q < s.draft_q) break;
    drafts.push_back(next);
  }
  return drafts;
}

// A copied chain replaces the MTP chain when the MTP's keyed first draw agrees with it, as for greedy. Keyed
// acceptance emits the target's own draws, so the choice of drafts changes speed only (an unchecked copy was
// 9% slower on sampled code).
template <class E>
std::vector<int> BatchSpecDecoderT<E>::SampledDrafts(State& s, int depth, int copy_depth, uint64_t next, bool& lookup) {
  float* stk = stk_[s.slot];
  const int rows = int(s.ctoks.size());
  const auto mtp_async_score = [&](const float* sptr, const int* toks, int count, int pos) {
    if constexpr (requires { engine_.Mtp(sptr, toks, count, pos, true, false, nullptr, false); }) {
      engine_.Mtp(sptr, toks, count, pos, true, false, nullptr, false);
    } else {
      engine_.Mtp(sptr, toks, count, pos, true);
    }
  };
  // A penalized draft sees the emitted tokens and the drafts before it, as its verify row does (chain.Add).
  crucible::sampling::ProvisionalTokens chain(s.penalties);
  auto draft_phase = s.phase;
  const auto draw = [&](int count, uint64_t position) {
    const auto& active = s.phases.Active(s.sampling, draft_phase);
    const auto pick = crucible::SampledDraftPick(engine_, count, active, s.penalties, position);
    draft_phase = s.phases.Next(draft_phase, pick.first);
    return pick;
  };
  const auto [first, margin] = Timed(s, [&] {
    mtp_async_score(stk, s.ctoks.data(), rows, s.mpos);
    return draw(rows, next);
  });
  s.mpos += rows;
  std::vector<int> drafts{first};
  auto copied = Lookup(s, copy_depth, first);
  if (copied.size() > 1) {
    lookup = true;
    crucible::TrimDrafts(copied, s.stops, copy_depth);
    return copied;
  }
  if (s.value)
    return ValueChain(s, s.sampled_cal, first, margin, depth, [&](int k, int previous) {
      CopyTrunk(stk, kMaxRows, k == 1 ? rows - 1 : 0, 1);
      chain.Add(previous);
      return Timed(s, [&] {
        mtp_async_score(stk + size_t(kMaxRows) * kWide, &previous, 1, s.mpos + k - 1);
        return draw(1, next + uint64_t(k));
      });
    });
  float confidence = SampledDepthConfidence(margin);
  for (int k = 1; k < depth; ++k) {
    if (confidence * 0.75f < s.draft_q || crucible::IsStopToken(s.stops, drafts.back())) break;
    CopyTrunk(stk, kMaxRows, k == 1 ? rows - 1 : 0, 1);
    chain.Add(drafts.back());
    const auto [token, next_margin] = Timed(s, [&] {
      mtp_async_score(stk + size_t(kMaxRows) * kWide, &drafts.back(), 1, s.mpos + k - 1);
      return draw(1, next + drafts.size());
    });
    confidence *= SampledDepthConfidence(next_margin);
    if (confidence < s.draft_q) break;
    drafts.push_back(token);
  }
  return drafts;
}

// CRUCIBLE_DRAFT_CHAIN lead: launches the first MTP pass of the next greedy Propose now (the step's tokens go to
// the server while it runs). The same checks as Propose: Pending holds (ctoks end with the last token), FitMtp,
// the depth bound. The pass writes the MTP cache rows of the pending pairs, as the next Propose would; its choice
// and its last stack (stk row kMaxRows) wait for GreedyDrafts. A step that never comes leaves only those rows.
template <class E>
void BatchSpecDecoderT<E>::Lead(State& s) {
  if (s.mtp_off || s.mtp_needs_reset || s.spec <= 0 || !s.proposal.consumed ||
      s.ctoks.empty() || s.ctoks.size() > size_t(kMaxRows))
    return;
  const int rc = int(s.ctoks.size());
  FitMtp(s, rc, std::max(s.spec, s.lookup));
  const int bound = BoundedDraftDepth(std::max(s.spec, s.lookup), engine_.Context(), int(engine_.Length()), s.mpos,
                                      rc, engine_.StreamMtpRows(s.slot));
  if (bound <= 0) return;
  engine_.SelectStream(s.slot);
  float* stk = stk_[s.slot];
  engine_.Mtp(stk, s.ctoks.data(), rc, s.mpos, true, false, stk + size_t(kMaxRows) * kWide);
  s.lead = engine_.LeadEpoch();
  s.lead_mpos = s.mpos;
  s.lead_base = engine_.Length();
  s.lead_ctoks = s.ctoks;
}
