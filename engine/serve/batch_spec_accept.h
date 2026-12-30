// BatchSpecDecoderT: solo steps, the accepted tokens and the pending draft pairs.
#pragma once
#include "batch_spec_decoder.h"
#include "../runtime/head_support.h"

// Only the complete accepted prefix determines the phase, mask and provisional penalties of a row.
template <class E>
sampling::ShortlistPackets BatchSpecDecoderT<E>::ConstraintPackets(State& s, int first, std::span<const int> greedy) {
  if constexpr (requires { engine_.MaskedSelector(); }) {
    const auto& p = s.proposal;
    const int vocab = engine_.Vocabulary(), n = int(p.input.size());
    if (p.masks.empty() || n > sampling::kShortlistMaxRows) return {};
    sampling::ShortlistRowSpecs specs{};
    auto phase = s.phase;
    bool any = false, retain_history = false, include_prompt = false;
    for (int r = 0; r < n; ++r) {
      const auto& mask = p.masks[r];
      auto opts = s.phases.Active(s.sampling, phase);
      if (r + 1 < n) phase = s.phases.Next(phase, p.input[r + 1]);
      if (mask.skipped || !mask.values.empty() || (!opts.HostDraw() && crucible::MaskAllows(mask.mask, greedy[r])))
        continue;
      // A legal maximum also supplies the peak for an unrestricted race or nucleus certificate.
      const bool wide_penalties = opts.temperature > 0 && !opts.top_k && opts.Penalized();
      retain_history |= wide_penalties || sampling::MayPromote(opts);
      include_prompt |= opts.repetition_penalty < 1 || (wide_penalties && opts.repetition_penalty != 1);
      if (opts.temperature == 0 || !opts.top_k) {
        opts.temperature = 1;
        opts.top_k = 1;
      }
      if (sampling::MayPromote(opts)) {
        opts.presence_penalty = std::max(0., opts.presence_penalty);
        opts.frequency_penalty = std::max(0., opts.frequency_penalty);
        opts.repetition_penalty = std::max(1., opts.repetition_penalty);
      }
      if (!sampling::CanPenaltyShortlist(opts)) continue;
      const auto extra = std::span<const int>(p.input).subspan(1, size_t(r));
      sampling::FillShortlistRowSpec(specs, r, opts, std::nullopt, false, &s.penalties, extra);
      any = true;
    }
    if (!any) return {};
    std::vector<uint32_t> words;
    words.reserve(size_t(n) * ((vocab + 31) / 32));
    for (const auto& row : p.masks) words.insert(words.end(), row.mask.begin(), row.mask.end());
    std::vector<uint32_t> required;
    if (retain_history)
      required = crucible::PromotionMask(s.penalties, std::span<const int>(p.input).subspan(1), vocab, include_prompt);
    const auto packets = engine_.MaskedSelector().SelectMaskedPackets(engine_.TargetLogits(n, first), n, vocab,
                                                                       vocab, specs, words, required);
    engine_.CheckLogitRead();
    return packets;
  }
  return {};
}

template <class E>
std::optional<int> BatchSpecDecoderT<E>::DrawConstraintPacket(State& s, int first, int r,
    const sampling::Options& active, const sampling::ShortlistPacket& packet) {
  const auto& p = s.proposal;
  const auto& mask = p.masks[r].mask;
  if (active.top_k || active.temperature == 0)
    return sampling::DrawMaskedPacket(packet, active, s.penalties, mask, p.next + r);
  if constexpr (requires { engine_.MaskedSelector(); }) {
    const int vocab = engine_.Vocabulary();
    auto greedy = active;
    greedy.temperature = 0;
    const auto peak = sampling::DrawMaskedPacket(packet, greedy, s.penalties, mask, p.next + r);
    if (peak && vocab <= kVocab) {
      const auto* required = active.Penalized() ? engine_.MaskedSelector().RequiredMask() : nullptr;
      const auto raw = sampling::ChosenLogit(packet, *peak);
      if (!raw || (active.Penalized() && !required)) return std::nullopt;
      const float value = active.Penalized() && s.penalties.Listed(*peak)
          ? s.penalties.Penalize(*raw, *peak, active) : *raw;
      if (!shortlists_) shortlists_.reset(Scratch<sampling::Shortlist>(kPackedRows));
      const auto lists = sampling::CollectShortlists<true>(engine_.TargetLogits(1, first + r), vocab,
          {&*peak, 1}, active, p.next + r, shortlists_.get(), engine_.MaskedSelector().MaskRow(r, vocab),
          required, &s.penalties, value);
      engine_.CheckLogitRead();
      return sampling::ShortlistDraw(lists.front(), active, p.next + r);
    }
  }
  return std::nullopt;
}

template <class E>
std::vector<int> BatchSpecDecoderT<E>::AcceptConstrained(State& s, int first, std::span<const int> greedy) {
  const auto& p = s.proposal;
  const int vocab = engine_.Vocabulary();
  const auto packets = ConstraintPackets(s, first, greedy);
  auto choose = [&](int r, const sampling::Options& active) -> std::optional<int> {
    if (p.masks.empty()) return std::nullopt;
    const auto& row = p.masks[r];
    if (row.skipped || !row.values.empty()) {
      if (auto id = crucible::DrawLegal(row, active, s.penalties, p.next + r)) {
        if (row.skipped) ++s.forced;
        else ++s.sparse;
        return id;
      }
      if constexpr (requires { engine_.RestoreConstraintLogits(); }) engine_.RestoreConstraintLogits();
      return std::nullopt;
    }
    if (!active.HostDraw() && crucible::MaskAllows(row.mask, greedy[r])) return greedy[r];
    if (!packets.empty()) {
      if (auto id = DrawConstraintPacket(s, first, r, active, packets[r])) {
        ++s.shortlisted;
        return id;
      }
    }
    if constexpr (requires { engine_.TargetHeadSupport(1, first, active.temperature); }) {
      if (sampling::CanScreenSupport(active) && HeadScreenFromEnv()) {
        const auto support = engine_.TargetHeadSupport(1, first + r, active.temperature);
        if (!support.empty()) {
          if (auto dist = sampling::VerifyHeadSupport(support.front(), vocab, active, s.penalties, row.mask)) {
            ++s.shortlisted;
            return dist->KeyedSample(active.seed, p.next + r);
          }
        }
      }
    }
    return std::nullopt;
  };
  return crucible::AcceptRows(s.grammar.get(), p.input, greedy, s.sampling, p.next, {}, vocab,
      [&](int row) { ++s.fallback; return engine_.CopyLogits(1, first + row); }, &s.penalties, s.phases, s.phase, choose);
}

// Verifies the proposal against its rows [first, first + rows) of the last pass. Greedy accepts the matching
// prefix; sampled accepts a draft only when it equals the target's own keyed draw. The emitted tokens are
// always the target's. A proposal without drafts appends its row as a pending pair (call Flush after the pass).
template <class E>
std::vector<int> BatchSpecDecoderT<E>::Accept(State& s, int first, std::span<const int> greedy, bool mtp_overlapped,
                                              [[maybe_unused]] bool packed, sampling::ShortlistPackets packets) {
  const Proposal& p = s.proposal;
  const int depth = int(p.input.size()) - 1;
  if (greedy.size() < p.input.size()) throw std::runtime_error("verify pass returned too few rows");
  std::vector<float> logits;
  const auto& o = s.ActiveSampling();
  const bool sampled = !o.GreedyProposal();
  const bool independent = !s.grammar && !s.phases.HasSampling() && !o.Penalized() && o.temperature > 0;
  const size_t vocab = size_t(engine_.Vocabulary());
  const auto copy_row = [&](int row) {
    if (s.grammar) ++s.fallback;
    return engine_.CopyLogits(1, first + row);
  };
  std::vector<int> verified;
  bool row_eligible = false;
  s.phases.Reachable(s.sampling, s.phase, [&](const auto& opts) { row_eligible |= sampling::CanPenaltyShortlist(opts); });
  bool use_packets = !s.grammar && !packets.empty() && row_eligible;
  if (!use_packets && !s.grammar && depth + 1 <= sampling::kShortlistMaxRows) {
    if constexpr (requires { engine_.TargetShortlistPackets(depth + 1, first, sampling::ShortlistRowSpecs{}); }) {
      sampling::ShortlistRowSpecs specs{};
      sampling::FillShortlistRowSpec(specs, 0, o, std::nullopt, false, &s.penalties);
      bool any = specs.k[0] > 0;
      for (int r = 1; r <= depth; ++r) {
        const auto extra = std::span<const int>(p.input).subspan(1, size_t(r));
        sampling::FillPhaseShortlist(specs, r, s.sampling, s.phases, s.phase, &s.penalties, extra);
        any |= specs.k[r] > 0;
      }
      if (any) {
        packets = engine_.TargetShortlistPackets(depth + 1, first, specs);
        use_packets = !packets.empty();
      }
    }
  }
  if constexpr (requires { engine_.TargetHeadSupport(depth + 1, first, o.temperature); }) {
    if (!use_packets && p.masks.empty() && (!o.top_k || s.grammar) && sampling::CanScreenSupport(o) && HeadScreenFromEnv()) {
      const auto support = engine_.TargetHeadSupport(depth + 1, first, o.temperature);
      if (!support.empty())
        verified = sampling::MatchHeadRows(support, p.input, greedy, int(vocab), s.sampling, s.phases, s.phase,
                                            p.next, s.penalties, s.grammar.get(), copy_row);
    }
  }
  if (!use_packets && independent && sampling::UseShortlist(o)) {
    auto compact = sampling::TargetCandidates(engine_, o, depth + 1, first);
    if (!compact.empty()) {
      verified = sampling::MatchAccept(std::span<const int>(p.input).subspan(1), nullptr, [&](size_t row) {
        return sampling::FromShortlist(std::move(compact[row]), o).KeyedSample(o.seed, p.next + row);
      });
    }
  }
#ifdef QWEN4_MODEL_TARGET
  else if (verified.empty() && !use_packets && independent && o.top_k == 0 && o.top_p == 1 && o.min_p > 0 &&
           vocab == kVocab && engine_.HasDeepConf() && !NumericsExact()) {
    verified = ShortlistVerify(p, first, greedy, o);
  }
#else
  else if (verified.empty() && !use_packets && independent && o.top_k == 0 && !mtp_overlapped &&
           vocab == kVocab && !NumericsExact()) {
    verified = ShortlistVerify(p, first, greedy, o);
  }
#endif
  // A rejected draft invalidates the rest of its span. Copy only rows that can change the winner.
  const bool lazy_penalties = !s.grammar && o.temperature == 0 && (p.packed_draw || (o.DryActive() && !sampled));
  if (!s.grammar && sampled && !lazy_penalties && !use_packets && verified.empty())
    logits = engine_.CopyLogits(depth + 1, first);
  if (s.grammar && verified.empty()) {
    verified = AcceptConstrained(s, first, greedy);
  } else if (verified.empty()) {
    // The penalties of row r see the drafts before r (MatchAcceptPhased), as a run without drafts would see them.
    verified = crucible::sampling::MatchAcceptPhased(
        std::span<const int>(p.input).subspan(1), greedy, s.sampling, s.phases,
        s.phase, p.next, logits, vocab, copy_row, &s.penalties, lazy_penalties, packets);
  }
  const int accepted = int(verified.size()) - 1;
  engine_.SelectStream(s.slot);
  if (depth > 0) engine_.Truncate(p.base + accepted + 1);
#ifdef QWEN4_MODEL_TARGET
  // Forward already commits a solo one-row step. Packed taps start at this span's first row.
  if (s.dflash && packed) draft_commits_.push_back({s.slot, int(p.base), first, accepted + 1});
  else if (s.dflash && depth > 0) engine_.DFlashCommit(int(p.base), accepted + 1, first);
#endif
  s.replay = accepted;
  s.proposed += depth;
  s.accepted += accepted;
  s.tally.Round(std::span<const int>(p.input).subspan(1), accepted, verified.back(), p.lookup);
  if (p.lookup) {
    s.lookup_accepted += accepted;
    s.copy.Observe(s.history, depth, accepted);
    s.lookup = s.copy.Depth();
  }
#ifdef QWEN4_MODEL_TARGET
  if (s.dflash) {
    if (p.lookup) s.dflash_burst.Reset();
    else s.dflash_burst.Observe(s.dflash_block, depth, accepted, !packed);
  }
#endif
  if (s.value && !p.lookup && depth > 0 && s.buckets.size() == size_t(depth))
    (sampled ? s.sampled_cal : s.greedy_cal).Observe(s.buckets, depth, accepted);
  Emit(s, verified);
  if (s.mtp_off) return verified;
  if (p.consumed) {
    if (mtp_overlapped) {
      s.mpos += accepted;
      CopyTrunk(stk_[s.slot], 0, first + accepted, 1);
      s.ctoks = {verified[size_t(accepted)]};
    } else {
      CopyTrunk(stk_[s.slot], 0, first, accepted + 1);
      s.ctoks = verified;
    }
  } else if (s.ar_skip_flush || s.mtp_needs_reset) {
    // High-concurrency AR fallback (or stale MTP cache awaiting reset): keep only the latest trunk stack and skip Flush().
    s.ar_skip_flush = false;
    CopyTrunk(stk_[s.slot], 0, first, 1);
    s.ctoks = {verified.front()};
    if (!s.mtp_needs_reset) {
      s.mtp_needs_reset = true;
      ++s.mtp_restarts;
    }
    ++s.packed_rows;
    s.resumed = true;
  } else {
    CopyTrunk(stk_[s.slot], int(s.ctoks.size()), first, 1);
    s.ctoks.push_back(verified.front());
    ++s.packed_rows;
    s.resumed = true;
  }
  return verified;
}

// A solo step is one proposal, one verify pass of its own rows, and one acceptance (G6a). Packed verification
// (G6d) runs the same Propose and Accept around one shared pass, so both apply the same policy.
template <class E>
std::vector<int> BatchSpecDecoderT<E>::Solo(State& s, int last, size_t remaining, uint64_t next) {
  int cap = s.spec > 0 ? std::max(s.spec, s.lookup) : 0;
  if (s.grammar && cap > 0) cap = std::max(cap, kMaxRows - 1);
  const auto input = Propose(s, last, remaining, next, cap);
  // The packed API also accepts a single causal span and carries its target masks to the projection.
  engine_.SelectStream(s.slot);
  bool overlap = false;
#ifdef QWEN4_MODEL_TARGET
  [&]<class Target>(const Target& e) {
    if constexpr (requires { e.CanOverlapMtp(s.mpos, int(input.size())); }) {
      // TargetShortlistPackets / CopyLogits read TargetLogits() -> overlap_->Logits(), so sampled solo steps
      // overlap MTP KV catch-up with the target LM head identically to greedy solo steps.
      overlap = input.size() > 1 && !s.grammar && !s.mtp_off &&
                !s.mtp_needs_reset && s.proposal.consumed && e.CanOverlapMtp(s.mpos, int(input.size()));
    }
  }(engine_);
#endif
  crucible::ScopedHeadScreenHint hs_scope(engine_, StateHeadScreenHint(s));
  const auto greedy = [&] {
    if constexpr (requires { engine_.ForwardConstraintSpan(crucible::VerifySpan{}); }) {
      if (!s.proposal.masks.empty()) return engine_.ForwardConstraintSpan({s.slot, input, s.replay, 1, s.proposal.masks});
    }
    return engine_.Forward(input.data(), int(input.size()), s.replay, 1, "", overlap ? s.mpos : -1);
  }();
  const auto verified_phase = s.phase;
  auto output = Accept(s, 0, greedy, overlap);
  if (s.resumed && s.proposal.consumed) {
    ++s.resumed_steps;
    s.resumed_proposed += int(input.size()) - 1;
    s.resumed_accepted += int(output.size()) - 1;
    if (s.resumed_steps % 8 == 0) s.resumed = false;
  }
  s.lead = 0;
  if (engine_.DraftLead() && crucible::PhaseAllowsDraftLead(s.sampling, s.phases, verified_phase, s.phase)) Lead(s);
  return output;
}

template <class E>
void BatchSpecDecoderT<E>::Packed(const std::vector<uint64_t>& ids, const std::vector<int>& rows,
                                  const std::vector<int>& tokens) {
  const bool skip_flush = ids.size() >= size_t(crucible::kArDecoders);
  for (size_t i = 0; i < ids.size(); ++i) {
    State& s = states_.at(ids[i]);
    if (s.mtp_off) { Emit(s, std::span<const int>(&tokens[i], 1)); continue; }
    Emit(s, std::span<const int>(&tokens[i], 1));
    if (skip_flush || s.mtp_needs_reset) {
      CopyTrunk(stk_[s.slot], 0, rows[i], 1);
      s.ctoks = {tokens[i]};
      if (!s.mtp_needs_reset) {
        s.mtp_needs_reset = true;
        ++s.mtp_restarts;
      }
    } else {
      CopyTrunk(stk_[s.slot], int(s.ctoks.size()), rows[i], 1);
      s.ctoks.push_back(tokens[i]);
    }
    ++s.packed_rows;
    s.resumed = true;
  }
  if (!skip_flush) {
    // Flushes overwrite the residual rows, so they run after every row of the pass is copied.
    for (const uint64_t id : ids) Flush(states_.at(id));
  }
}

template <class E>
void BatchSpecDecoderT<E>::Flush(State& s) {
  if (s.mtp_off || s.ctoks.size() <= size_t(kMaxRows)) return;
  if (s.mtp_needs_reset) {
    // Avoid flushing into stale MTP KV that EnsureMtpReady will discard before drafting resumes.
    Copy(stk_[s.slot], stk_[s.slot] + (s.ctoks.size() - 1) * kWide, kWide);
    s.ctoks = {s.ctoks.back()};
    return;
  }
  // More than kMaxRows + 1 pairs only after a verify span past kMaxRows rows (CRUCIBLE_SPEC_SPAN).
  if (s.ctoks.size() > size_t(kMaxRows) + 1) return Trim(s, s.ctoks.size() - kMaxRows);
  FitMtp(s, kMaxRows, 1);
  engine_.SelectStream(s.slot);
  float* stk = stk_[s.slot];
  engine_.Mtp(stk, s.ctoks.data(), kMaxRows, s.mpos, false);
  s.mpos += kMaxRows;
  ++s.flushes;
  Copy(stk, stk + size_t(kMaxRows) * kWide, kWide);
  s.ctoks = {s.ctoks.back()};
}

// Feeds the oldest pending pairs to the MTP in passes of at most kMaxRows rows until at most `keep` pairs are
// pending, and moves the rest to rows 0.. of the stacks. The MTP takes kMaxRows rows per call; after a verify span
// past kMaxRows rows (CRUCIBLE_SPEC_SPAN) more pairs are pending. Draft state only: the output does not change.
template <class E>
void BatchSpecDecoderT<E>::Trim(State& s, size_t keep) {
  if (s.mtp_off) return;
  float* stk = stk_[s.slot];
  for (const int n : crucible::SpanTrimPasses(int(s.ctoks.size()), int(keep))) {
    FitMtp(s, n, 1);
    engine_.SelectStream(s.slot);
    engine_.Mtp(stk, s.ctoks.data(), n, s.mpos, false);
    s.mpos += n;
    ++s.flushes;
    // Row by row, so a copy never overlaps its source (n >= 1).
    for (size_t i = 0; i + size_t(n) < s.ctoks.size(); ++i) Copy(stk + i * kWide, stk + (i + size_t(n)) * kWide, kWide);
    s.ctoks.erase(s.ctoks.begin(), s.ctoks.begin() + n);
  }
}
