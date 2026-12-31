// The draft side of batched serving: BatchSpecDecoderT, and its hooks for BatchSession.
#pragma once
#include "../runtime/draft_accept.h"
#include "../runtime/draft_policy.h"
#include "../runtime/suffix_tree.h"
#include "../runtime/draft_stop.h"
#include "../runtime/draft_value.h"
#include "../runtime/sampling_shortlist.h"
#include "../runtime/constraint_forced.h"
#include "../runtime/prefill_rows.h"
#include "../switches.h"
#include "batch_mtp_history.h"
#include "batch_mtp_slots.h"
#include "batch_session_hooks.h"
#include "draft_tally.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// Solo speculative steps for batch serving (G6a). Prompt pairing mirrors RunPrompt and
// each step mirrors one greedy RunGen iteration with overlap and head_auto off. Draft state is per request.
template <class E>
class BatchSpecDecoderT : public BatchMtpSlots {
 public:
  // blocks: the serve --draft-blocks selection; empty keeps the built-in 64K selection.
  explicit BatchSpecDecoderT(E& engine, const std::vector<int>& blocks = {}) : engine_(engine) {
    for (int slot = 0; slot < kMaxStreams; ++slot) {
      stk_[slot] = Zeros<float>(size_t(stk_rows_) * kWide);
      stk_memory_[slot].reset(stk_[slot]);
      carry_[slot] = Zeros<float>(kCarryFloats);
      carry_memory_[slot].reset(carry_[slot]);
    }
    if (crucible::SpecSpanOn())
      std::fprintf(stderr, "verify span: %d rows for a solo step (CRUCIBLE_SPEC_SPAN=%d)\n", engine_.SpanRows(),
                   crucible::SpecSpanRows());
    // One head for every request in last-row mode (draft_q > 0), never adapted. It changes only the drafts.
    if (blocks.empty()) {
#ifdef QWEN4_MODEL_TARGET
      if (engine_.HasDFlash2()) {
        engine_.DraftHead({kDFlashDraftBlocks98k.begin(), kDFlashDraftBlocks98k.end()}, true, false, false);
      } else
#endif
      engine_.DraftHead({kDefaultDraftBlocks.begin(), kDefaultDraftBlocks.end()}, true, false, false);
    } else {
      engine_.DraftHead(blocks, true, false, false);
      std::fprintf(stderr, "%s\n", ServeDraftHeadLine((int)blocks.size(), (int)kDefaultDraftBlocks.size(),
                                                      engine_.DraftTokenBytes()).c_str());
    }
  }
  crucible::BatchSpecHooks Hooks() {
    crucible::BatchSpecHooks hooks;
    hooks.check = [](const crucible::ServeRequest& r) { return Check(r); };
    hooks.open = [this](uint64_t id, int slot, const crucible::ServeRequest& r, size_t cached) { Open(id, slot, r, cached); };
    hooks.extend = [this](uint64_t id, int slot, const crucible::ServeRequest& r, size_t live) { Extend(id, slot, r, live); };
    hooks.fork = [this](uint64_t id, uint64_t donor) { Fork(states_.at(id), states_.at(donor)); };
    hooks.chunk = [this](uint64_t id, size_t start, int rows, bool bulk) { Chunk(states_.at(id), start, rows, bulk); };
    hooks.chunk_stacks = [this](uint64_t id, size_t start, int rows, int offset, bool skip_warm) {
      ChunkFromPromptStacks(states_.at(id), start, rows, offset, skip_warm);
    };
    hooks.stacks = [this](uint64_t id, size_t start, int rows) {
      return DraftWarmupRow(start, rows, states_.at(id).mtp_start);
    };
    hooks.first = [this](uint64_t id, int token) { First(states_.at(id), token); };
    hooks.step = [this](uint64_t id, int last, size_t remaining, uint64_t position) {
      return Solo(states_.at(id), last, remaining, position);
    };
    hooks.replay = [this](uint64_t id) { return states_.at(id).replay; };
    // The done event's draft counters (crucible_turn draft_proposed, draft_accepted, spec_rounds).
    hooks.stats = [this](uint64_t id) {
      const State& s = states_.at(id);
      return crucible::BatchDraftStats{s.proposed, s.accepted, s.steps, s.tally};
    };
    // The same counters after each speculative step (crucible_decode); no tally copy.
    hooks.counts = [this](uint64_t id) {
      const State& s = states_.at(id);
      return crucible::BatchDraftCounts{s.proposed, s.accepted, s.steps};
    };
    hooks.close = [this](uint64_t id) {
      State& s = states_.at(id);
      PublishSuffix(s);
      // The tail save (Settle) runs after the close and reads these pending pairs.
      closed_.at(size_t(s.slot)) = Closed{s.mpos, s.ctoks, s.Full()};
      // Opt-in draft statistics (G15 A/B: a tail restore starts the MTP warm-up at the restored length).
      if (crucible::SwitchText("CRUCIBLE_SPEC_STATS"))
        std::fprintf(stderr, "spec_stats id=%llu cached=%zu proposed=%ld accepted=%ld steps=%ld lookup_steps=%ld "
                     "lookup_proposed=%ld lookup_accepted=%ld mtp_origin=%zu mtp_continued=%d mtp_restarts=%d\n",
                     static_cast<unsigned long long>(id), s.cached, s.proposed, s.accepted, s.steps, s.lookup_steps,
                     s.lookup_proposed, s.lookup_accepted, s.origin, int(s.continued), s.mtp_restarts);
      // Draft catch-up counters: drafts after packed rows show whether the flushed MTP state still drafts well.
      if (s.grammar && crucible::SwitchText("CRUCIBLE_SPEC_STATS"))
        std::fprintf(stderr, "constraint_verify id=%llu forced=%ld sparse=%ld shortlist=%ld fallback=%ld\n",
                     static_cast<unsigned long long>(id), s.forced, s.sparse, s.shortlisted, s.fallback);
      if (s.packed_rows)
        std::fprintf(stderr, "spec_catchup id=%llu packed_rows=%d flushes=%d resumed_steps=%d resumed_proposed=%d "
                     "resumed_accepted=%d\n", static_cast<unsigned long long>(id), s.packed_rows, s.flushes,
                     s.resumed_steps, s.resumed_proposed, s.resumed_accepted);
      Zero(carry_[s.slot], kWide);
      restored_carry_.at(size_t(s.slot)) = false;
      if (s.lookup) {
        s.history.Clear();
        spare_history_.at(size_t(s.slot)).emplace(std::move(s.history));
      }
      states_.erase(id);
    };
    hooks.commit = [this](uint64_t id, int last) { return Commit(states_.at(id), last); };
    // Grouped proposals only. Accept still applies each request's target sampling law.
    hooks.propose_all = [this](const std::vector<uint64_t>& ids, const std::vector<int>& last,
                               const std::vector<size_t>& remaining, const std::vector<uint64_t>& position,
                               const std::vector<int>& cap) { return ProposeAll(ids, last, remaining, position, cap); };
    hooks.want = [this](uint64_t id, int last) {
      const State& s = states_.at(id);
      if ((s.mtp_off && !s.dflash) || s.history.Empty() || s.history.Back() != last) return 0;
      // Packed spans hold kMaxRows rows, so a wide solo copy depth does not rank a request before the others.
      return int(Lookup(s, std::min(kMaxRows - 1, std::max(s.spec, s.lookup))).size());
    };
    hooks.propose = [this](uint64_t id, int last, size_t remaining, uint64_t position, int cap) {
      State& s = states_.at(id);
      const int replay = s.replay;
      return crucible::VerifySpan{s.slot, Propose(s, last, remaining, position, cap), replay, 1, s.proposal.masks};
    };
    hooks.accept = [this](uint64_t id, int first, std::span<const int> greedy) {
      settle_.push_back(id);
      return Accept(states_.at(id), first, greedy, false, true);
    };
    hooks.accept_compact = [this](uint64_t id, int first, std::span<const int> greedy,
                                  sampling::ShortlistPackets rows) {
      settle_.push_back(id);
      return Accept(states_.at(id), first, greedy, false, true, rows);
    };
    hooks.settle = [this] {
#ifdef QWEN4_MODEL_TARGET
      if (!draft_commits_.empty()) {
        engine_.DFlashCommitPacked(draft_commits_);
        draft_commits_.clear();
      }
#endif
      // Flushes overwrite the residual rows, so they wait until every request has read its rows of the pass.
      for (const uint64_t id : settle_) Flush(states_.at(id));
      settle_.clear();
    };
    hooks.packed = [this](const std::vector<uint64_t>& ids, const std::vector<int>& rows, const std::vector<int>& tokens) {
      Packed(ids, rows, tokens);
    };
    return hooks;
  }
  static std::string Check(const crucible::ServeRequest& r) {
    if (r.draft_head != "64k" || r.draft_adapt != 0 || !(r.draft_q > 0))
      return "batch speculation needs draft_head 64k, draft_adapt 0, and draft_q > 0";
    return {};
  }
  float* Stacks(int slot) override { return stk_.at(size_t(slot)); }
  float* Carry(int slot) override { return carry_.at(size_t(slot)); }
  bool HasCarry(int slot) const override {
    for (const auto& [id, s] : states_)
      if (s.slot == slot) return !s.dflash && s.have_carry;
    return false;
  }
  void RestoredCarry(int slot) override { restored_carry_.at(size_t(slot)) = true; }
  bool CanPairPd(int slot, const crucible::ServeRequest& r) const override {
    if (r.spec <= 0) return true;
#ifdef QWEN4_MODEL_TARGET
    if (engine_.HasDFlash2()) return false;
#endif
    return crucible::PdMtpWarmupFits(r, engine_.StreamMtpRows(slot));
  }
  void Restored(int slot, std::optional<crucible::MtpHeld> held) override {
    held_.at(size_t(slot)) = held;
    closed_.at(size_t(slot)).reset();
    restored_carry_.at(size_t(slot)) = false;
    if (!held) Zero(carry_[slot], kWide);
  }
  std::optional<crucible::MtpHeld> Live(int slot, size_t cursor) const override {
    for (const auto& [id, s] : states_)
      if (s.slot == slot && s.Full() && s.have_carry && s.ctoks.empty() && cursor > 0 && s.mpos == int(cursor) - 1)
        return crucible::MtpHeld{cursor};
    return std::nullopt;
  }
  crucible::MtpHeld Paired(uint64_t id, int slot, size_t cursor) const override {
    const auto& s = states_.at(id);
    if (s.slot != slot || s.dflash || !s.have_carry || s.mtp_off || s.mtp_needs_reset || s.mtp_restarts ||
        !s.ctoks.empty() || s.replay || s.mpos < 0 || s.origin + size_t(s.mpos) + 1 != cursor)
      throw std::logic_error("PD requires settled MTP pairs and final carry");
    return {cursor, s.origin};
  }
  std::optional<crucible::MtpHeld> Settle(int slot, size_t logical) override {
    const auto closed = std::exchange(closed_.at(size_t(slot)), std::nullopt);
    held_.at(size_t(slot)).reset();
    if (!closed || !closed->full) return std::nullopt;
    const auto plan = crucible::MtpTailFlush(closed->mpos, closed->ctoks.size(), logical, kMaxRows,
                                             engine_.StreamMtpRows(slot));
    if (!plan) return std::nullopt;
    engine_.SelectStream(slot);
    if (plan->flush) engine_.Mtp(stk_[slot], closed->ctoks.data(), plan->flush, closed->mpos, false);
    Copy(carry_[slot], stk_[slot] + size_t(plan->carry) * kWide, kWide);
    held_.at(size_t(slot)) = crucible::MtpHeld{logical};
    return held_[slot];
  }

 private:
  // The verify rows of one step and what acceptance needs.
  struct Proposal {
    std::vector<int> input;  // the last emitted token, then the drafts
    size_t base = 0;         // stream length before the verify rows
    uint64_t next = 0;       // absolute position of the first verified token (keyed law)
    bool consumed = false;   // drafting fed the pending pairs to the MTP
    bool packed_draw = false;  // defer target logits until a verified row needs them
    bool lookup = false;     // the drafts are copied history tokens
    std::vector<crucible::ConstraintRow> masks;
  };
  struct State {
    int slot = 0, spec = 0, mpos = 0, replay = 0, lookup = 0, lookup_min = 8;
    float draft_q = 0;
    bool have_carry = false;
    bool dflash = false;
#ifdef QWEN4_MODEL_TARGET
    std::optional<qwen4::DFlashSelection> paired;
    crucible::DFlashBurstState dflash_burst;
    int dflash_block = qwen4::kDFlashBlock;
#endif
    // Set when the draft depth bound reaches zero: later steps are plain rows, and packed rows skip the catch-up.
    bool mtp_off = false;
    // Set when high-concurrency pure AR skipped MTP warm-up or Flush(); reset MTP cleanly before drafting resumes.
    bool mtp_needs_reset = false;
    bool ar_skip_flush = false;
    // Catch-up counters: rows appended by packed passes, MTP flushes, and drafts of the first solo steps after them.
    int packed_rows = 0, flushes = 0, resumed_steps = 0, resumed_proposed = 0, resumed_accepted = 0;
    long proposed = 0, accepted = 0;  // all drafts of this request (CRUCIBLE_SPEC_STATS)
    crucible::DraftTally tally;       // counters by position and by token (draft_tally.h)
    long steps = 0, lookup_steps = 0, lookup_proposed = 0, lookup_accepted = 0;
    size_t cached = 0;
    bool resumed = false;
    size_t mtp_start = 0;
    crucible::sampling::Options sampling;
    crucible::sampling::Phases phases;
    crucible::sampling::Phase phase{};
    const crucible::sampling::Options& ActiveSampling() const {
      return phases.Active(sampling, phase);
    }
    // The prompt and the emitted tokens of a penalized request (sampling_penalty.h); inactive for neutral ones.
    crucible::sampling::PenaltyHistory penalties;
    Proposal proposal;
    std::shared_ptr<const std::vector<int>> ids;
    std::vector<int> ctoks;
    std::vector<int> stops;      // the request's stop IDs: no draft follows one (draft_stop.h)
    crucible::LookupIndex history;  // prompt and emitted tokens (prompt lookup)
    crucible::SuffixTree::Owner suffix_owner;  // zero wire key disables cross-request copies
    crucible::CopySpan copy;     // the rule for `lookup`, the copy depth of the next step (spec_span.h)
    bool value = false;          // draft_value: chain length by expected tokens per ms
    crucible::DraftCalibration greedy_cal = crucible::DraftCalibration::ForTarget(),
                               sampled_cal = crucible::DraftCalibration::ForTarget();
    std::vector<int> buckets;    // margin buckets of the current proposal's drafts (value chains only)
    size_t origin = 0;           // the prompt row at MTP position 0
    bool continued = false;      // the warm-up continued restored MTP history (CRUCIBLE_SPEC_STATS)
    int mtp_restarts = 0;        // FitMtp restarts; the MTP history then starts after row 0
    // CRUCIBLE_DRAFT_CHAIN lead: the engine epoch of the first MTP pass launched for the next round (0: none), and
    // the state it was launched from; GreedyDrafts takes its choice only when the state still matches.
    uint64_t lead = 0;
    int lead_mpos = 0;
    size_t lead_base = 0;
    std::vector<int> lead_ctoks;
    // The MTP cache holds the pairs of every row from row 0 on (batch_mtp_history.h).
    bool Full() const { return origin == 0 && !mtp_off && mtp_restarts == 0 && !mtp_needs_reset; }
    // Structured output: the request's grammar (shared with the session), null for a request without one.
    std::shared_ptr<crucible::Constraint> grammar;
    long forced = 0, sparse = 0, shortlisted = 0, fallback = 0;
    crucible::StateTenant tenant = crucible::kLocalTenant;
  };
  // The grouped draft chain of one request in a step (ProposeAll).
  struct Chain {
    State* s = nullptr;
    size_t index = 0;  // its place in the step
    int rc = 0, depth = 0, copy_depth = 0;
    std::vector<int> drafts;
    float margin = 0, q = 1;
    crucible::DraftValue value;
    bool open = true;
    sampling::Phase draft_phase{};
  };
  // A closed request's MTP state, until its tail is saved or the slot opens again.
  struct Closed {
    int mpos = 0;
    std::vector<int> ctoks;
    bool full = false;
  };
  // The MTP history of a slot whose request goes on with a longer prompt. The carry is the trunk stack of the last row.
  struct Kept { int mpos = 0; size_t origin = 0; int restarts = 0; };
  // A fork runs no prompt row, so the trunk stack that First pairs with its first token comes from the donor. The MTP
  // cache starts empty, as after a restore of the whole prompt. Drafts only: the output does not depend on it.
  void Fork(State& s, const State& donor) {
    if (s.dflash || !donor.have_carry) return;
    Copy(carry_[s.slot], carry_[donor.slot], kWide);
    s.have_carry = true;
  }
  void Copy(float* dst, const float* src, size_t count) {
    HIP_OK(hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToDevice, 0));
  }
  void Zero(float* dst, size_t count) {
    HIP_OK(hipMemsetAsync(dst, 0, count * sizeof(float), 0));
  }
  // The trunk stacks [row, row + count) of the last pass go to rows [dst_row, dst_row + count) of dst.
  void CopyTrunk(float* dst, int dst_row, int row, int count) {
    Copy(dst + size_t(dst_row) * kWide, engine_.H() + size_t(row) * kWide, size_t(count) * kWide);
  }
  void First(State& s, int token) {
    Emit(s, std::span<const int>(&token, 1));
    if (s.dflash) return;
    // Pending trunk stacks pair with the exact tokens that follow them.
    if (s.have_carry) Copy(stk_[s.slot], carry_[s.slot], kWide);
    else Zero(stk_[s.slot], kWide);
    s.ctoks.clear();
    s.replay = 0;
  }
  // Pending draft pairs: stk rows [0, ctoks.size()) hold trunk stacks; ctoks[i] is the token that followed row i.
  // The last pending token is always the request's last emitted token.
  // a slot's MTP cache may hold fewer positions than its context (MtpSlotRows). A step that would pass them
  // restarts the MTP at position 0 (bounds.h MtpRestart); the pending pairs stay and start the new history.
  // Chunk fits one launch of prefill rows after a restart, so a bounded slot must hold more than one launch, or
  // MtpWarm exits the server.
  static_assert(crucible::kMtpSlotOutputRows > crucible::kMaxPrefillLaunchRows);
  void FitMtp(State& s, int catchup, int requested) {
    if (!crucible::MtpRestart(s.mpos, catchup, requested, engine_.StreamMtpRows(s.slot))) return;
    engine_.SelectStream(s.slot);
    engine_.ResetMtp();
    s.mpos = 0;
    ++s.mtp_restarts;
  }
  void Pending(State& s, int last) {
    if (s.mtp_off) return;
    if (s.ctoks.empty()) s.ctoks = {last};
    if (s.ctoks.back() != last || s.ctoks.size() > size_t(pend_cap_))
      throw std::logic_error("speculative draft state does not match the emitted tokens");
  }
  static crucible::HeadScreenHint StateHeadScreenHint(const State& s) {
    if (s.grammar) return crucible::HeadScreenHint::kExact;
    return crucible::PhaseHeadScreenHint(s.sampling, s.phases, s.phase);
  }
  std::optional<int> Commit(State& s, int last) {
    Pending(s, last);
    if (s.replay == 0) return std::nullopt;
    const int token = engine_.Forward(&last, 1, s.replay, 1)[0];
    s.replay = 0;
    return token;
  }
  // Each packed row adds one pending pair. Nine pairs flush eight through the MTP, so the next solo step drafts
  // from a current MTP cache; the newest pair stays pending as the draft input.
  void EnsureMtpReady(State& s) {
    if (!s.mtp_needs_reset) return;
    engine_.SelectStream(s.slot);
    engine_.ResetMtp();
    s.mpos = 0;
    s.mtp_needs_reset = false;
  }
  // Tokens the request emitted, in order. A stop inside a verified span only ends the request, so the extra
  // history entries are never read.
  static void Emit(State& s, std::span<const int> tokens) {
    if (s.lookup) s.history.Append(tokens);
    for (const int token : tokens) {
      if (s.penalties.Active()) s.penalties.Add(token);
      s.phase = s.phases.Next(s.phase, token);
    }
  }
  // Only target output goes into the shared tree. A verify step can run past a stop.
  void PublishSuffix(const State& s) {
    if (s.suffix_owner.wire == crucible::kLocalTenant) return;
    std::array<int, crucible::SuffixTree::kTokens> scratch;
    const auto output = s.history.Tail(scratch, s.ids->size());
    const auto stop = std::find_first_of(output.begin(), output.end(), s.stops.begin(), s.stops.end());
    suffixes_.Publish(s.suffix_owner, output.first(size_t(stop - output.begin())));
  }
  std::vector<int> Lookup(const State& s, int depth, int first = -1) const {
    return suffixes_.Lookup(s.suffix_owner, s.history, s.lookup_min, std::min(s.lookup, depth), first);
  }
  // Draft head pass counters: the host time of one head call, where the call already returns host values
  // (the choice and the margin), so these reads add no wait. Counters only.
  static double HeadMs(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
  }
  template <class F>
  decltype(auto) Timed(State& s, F&& call) {
    struct Pass {
      crucible::DraftTally& tally; std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
      ~Pass() { tally.Pass(HeadMs(since)); }
    } pass{s.tally};
    return call();
  }
  // One pass for several requests: each takes an equal share of its time, so the shares add up to the pass time.
  template <class F>
  decltype(auto) TimedShared(std::span<Chain* const> chains, F&& call) {
    struct Pass {
      std::span<Chain* const> chains;
      std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
      ~Pass() {
        const double share = HeadMs(since) / double(std::max<size_t>(chains.size(), 1));
        for (Chain* const c : chains) c->s->tally.Pass(share);
      }
    } pass{chains};
    return call();
  }
#ifdef QWEN4_MODEL_TARGET
  // A two-row prefix suffices when the target has room for just one proposal.
  void PackDFlash(const std::vector<uint64_t>& ids, const std::vector<int>& last,
                  const std::vector<size_t>& remaining, const std::vector<int>& cap) {
    std::array<size_t, kMaxStreams> index{};
    std::array<int, kMaxStreams> budgets{};
    size_t count = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
      State& s = states_.at(ids[i]);
      if (!s.dflash || !s.spec || remaining[i] < 2 || cap[i] < 1 || cap[i] >= qwen4::kDFlashHalf) continue;
      if (s.lookup && Lookup(s, std::min(cap[i], crucible::DraftRoom(remaining[i]))).size() > 1) continue;
      index[count] = i;
      budgets[count++] = cap[i];
    }
    auto run = [&]<int N>(size_t start) {
      std::array<int, N> slots, tokens;
      for (int j = 0; j < N; ++j) {
        const size_t i = index[start + j];
        slots[j] = states_.at(ids[i]).slot;
        tokens[j] = last[i];
      }
      const auto begin = std::chrono::steady_clock::now();
      const auto blocks = engine_.template DFlashPacked<N>(slots, tokens);
      const double share = HeadMs(begin) / N;
      for (int j = 0; j < N; ++j) {
        State& s = states_.at(ids[index[start + j]]);
        s.tally.Pass(share);
        s.paired = blocks[j];
      }
    };
    for (size_t i = 0; i + 1 < count;) {
      const int n = qwen4::DFlashGroupSize(std::span(budgets).subspan(i, count - i));
      if (n == 4) run.template operator()<4>(i);
      else run.template operator()<2>(i);
      i += n;
    }
  }
  void ProposeDFlash(State& s, Proposal& p, int last, size_t remaining, int cap) {
    const auto paired = std::exchange(s.paired, std::nullopt);
    const int room = std::min({cap, crucible::DraftRoom(remaining), engine_.Context() - int(p.base) - 1});
    if (room <= 0) return;
    auto drafts = Lookup(s, std::min(s.lookup, room));
    p.lookup = drafts.size() > 1;
    if (!p.lookup) {
      if (!s.spec) return;
      const bool solo = !paired && cap > qwen4::kDFlashProposals;
      const int block_sz = paired ? qwen4::kDFlashBlock
                                  : s.dflash_burst.BlockSize(std::min(room + 1, crucible::NeuralSpanRows(engine_.SpanRows())), solo);
      s.dflash_block = block_sz;
      const auto block = paired ? *paired : Timed(s, [&] {
        return engine_.DFlashDraft(last, int(p.base), false, {}, block_sz);
      });
      const int max_props = std::min(int(block.tokens.size()), block_sz - 1);
      const int n = crucible::DFlashAdaptiveProposalCount(block.tokens.data(), block.margins.data(),
                                                         max_props, s.draft_q);
      drafts.assign(block.tokens.begin(), block.tokens.begin() + std::min({n, s.spec, room}));
    }
    crucible::TrimDrafts(drafts, s.stops, room);
    s.phases.LimitDrafts(drafts, s.phase, kTopK, s.buckets);
    p.input.insert(p.input.end(), drafts.begin(), drafts.end());
  }
#endif
  // Value-aware chain (draft_value.h): keep each computed draft while it pays for its verify row, and compute the
  // next one while its expected acceptance (the request's recent mean) pays for the MTP call and the row.
  // `next(k, previous)` computes draft k from draft k - 1 and returns it with its MTP margin.
  template <class Next>
  std::vector<int> ValueChain(State& s, const crucible::DraftCalibration& cal, int first, float margin, int depth,
                              Next next) {
    crucible::DraftValue value;
    std::vector<int> drafts;
    int token = first;
    for (int k = 0;;) {
      const int bucket = crucible::DraftMarginBucket(margin);
      const float p = cal.P(bucket, k);
      if (!value.Keep(costs_, p)) break;
      value.Add(p);
      drafts.push_back(token);
      s.buckets.push_back(bucket);
      if (++k >= depth || crucible::IsStopToken(s.stops, token) || !value.Try(costs_, cal.NextMean(k))) break;
      std::tie(token, margin) = next(k, drafts.back());
    }
    return drafts;
  }
  void PlanTargets(State& s, Proposal& p, int cap, size_t remaining, crucible::ConstraintRow first = {});
  void PlanTargetsWithContext(State& s, Proposal& p, int cap, size_t remaining, int context_limit,
                              crucible::ConstraintRow first = {});
  std::vector<int> AcceptConstrained(State& s, int first, std::span<const int> greedy);
  sampling::ShortlistPackets ConstraintPackets(State& s, int first, std::span<const int> greedy);
  std::optional<int> DrawConstraintPacket(State& s, int first, int r, const sampling::Options& active,
                                           const sampling::ShortlistPacket& packet);
  // Only independent rows have one immutable sampling law for the entire span.
  // A rejected draft ends the span, so never copy a fallback row after it.
  std::vector<int> ShortlistVerify(const Proposal& p, int first, std::span<const int> greedy,
                                   const sampling::Options& o) {
    if (first < 0 || p.input.empty() || size_t(first) + p.input.size() > kPackedRows)
      throw std::runtime_error("invalid sampling logit rows");
    if (!shortlists_) shortlists_.reset(Scratch<sampling::Shortlist>(kPackedRows));
#ifdef QWEN4_MODEL_TARGET
    const auto rows = sampling::CollectShortlists<true>(engine_.TargetLogits(int(p.input.size()), first), kVocab,
                                                        greedy.first(p.input.size()), o, p.next, shortlists_.get());
#else
    const auto rows = sampling::CollectShortlists(engine_.logits() + size_t(first) * kVocab, kVocab,
                                                 greedy.first(p.input.size()), o, p.next, shortlists_.get());
#endif
    engine_.CheckLogitRead();
    return sampling::MatchAccept(std::span<const int>(p.input).subspan(1), nullptr, [&](size_t r) {
      if (auto token = sampling::ShortlistDraw(rows[r], o, p.next + r)) return *token;
      return sampling::KeyedDraw(engine_.CopyLogits(1, first + int(r)), o, p.next + r, {});
    });
  }
  struct FreeShortlists {
    void operator()(sampling::Shortlist* p) const noexcept { HIP_OK_CLEANUP(hipFree(p)); }
  };
  std::unique_ptr<sampling::Shortlist, FreeShortlists> shortlists_;

  // batch_spec_warmup.h: the draft state of a request from its open to the end of its prompt
  void Extend(uint64_t id, int slot, const crucible::ServeRequest& r, size_t live);
  void Open(uint64_t id, int slot, const crucible::ServeRequest& r, size_t cached,
            const std::optional<Kept>& kept = std::nullopt, bool extending = false, bool same_tenant = false);
  void Chunk(State& s, size_t start, int rows, bool bulk);
  void ChunkRows(State& s, size_t start, int rows, bool bulk, int offset);
  void ChunkFromPromptStacks(State& s, size_t start, int rows, int offset, bool skip_warm);

  // batch_spec_propose.h: the drafts of a step, for one request or for a group
  void Lead(State& s);
  std::vector<int> Propose(State& s, int last, size_t remaining, uint64_t next, int cap,
                           crucible::ConstraintRow prefilled_first = {});
  std::vector<crucible::VerifySpan> ProposeAll(const std::vector<uint64_t>& ids, const std::vector<int>& last,
                                               const std::vector<size_t>& remaining,
                                               const std::vector<uint64_t>& position, const std::vector<int>& cap);
  std::vector<crucible::VerifySpan> SkipDrafts(const std::vector<uint64_t>& ids, const std::vector<int>& last,
                                               const std::vector<uint64_t>& position);
  std::optional<Chain> OpenChain(State& s, int last, size_t remaining, uint64_t next, int cap, bool group_draws);
  int MtpRowCap() const;
  void SampleGroupedDrafts(std::vector<DraftChoice>& choices, std::span<Chain* const> chains);
  void ChainCatchUp(std::vector<Chain>& chains);
  void FirstDraft(Chain& c, bool wide_batch);
  bool KeepDraft(Chain& c, float margin, int k, bool wide_batch);
  bool ChainLevel(std::vector<Chain>& chains, int k, bool wide_batch);
  std::vector<int> GreedyDrafts(State& s, int depth, int copy_depth, bool& lookup);
  std::vector<int> SampledDrafts(State& s, int depth, int copy_depth, uint64_t next, bool& lookup);

  // batch_spec_accept.h: solo steps, the accepted tokens and the pending draft pairs
  void Trim(State& s, size_t keep);
  void Packed(const std::vector<uint64_t>& ids, const std::vector<int>& rows, const std::vector<int>& tokens);
  void Flush(State& s);
  std::vector<int> Solo(State& s, int last, size_t remaining, uint64_t next);
  std::vector<int> Accept(State& s, int first, std::span<const int> greedy, bool mtp_overlapped = false,
                          [[maybe_unused]] bool packed = false, sampling::ShortlistPackets packets = {});

  E& engine_;
  const crucible::DraftCosts costs_ = crucible::DraftCosts::ForTarget();
  // Pending pairs a slot may hold (Pending), and the rows of its stacks: kMaxRows pairs and the chain row on the
  // trunk path. With a verify span (CRUCIBLE_SPEC_SPAN) one solo step leaves up to span pairs, and a packed pass
  // adds one more before Flush, so the stacks hold kPackedRows pairs and the chain row.
  const int pend_cap_ = crucible::SpecSpanOn() ? crucible::kSpecSpanPendRows : kMaxRows;
  const int stk_rows_ = pend_cap_ + 1;
  // The owners of the pair buffers of stk_ and carry_: they free them also when the constructor throws.
  struct FreeDevice { void operator()(float* buffer) const noexcept { HIP_OK_CLEANUP(hipFree(buffer)); } };
  std::array<std::unique_ptr<float, FreeDevice>, kMaxStreams> stk_memory_, carry_memory_;
  std::array<float*, kMaxStreams> stk_{}, carry_{};
  // For each slot: the MTP history that its MTP cache and carry hold, and a closed request's pending pairs.
  std::array<std::optional<crucible::MtpHeld>, kMaxStreams> held_{};
  std::array<std::optional<Closed>, kMaxStreams> closed_{};
  std::array<std::optional<crucible::LookupIndex>, kMaxStreams> spare_history_{};
  std::array<bool, kMaxStreams> restored_carry_{};
  crucible::SuffixTree suffixes_;
  std::map<uint64_t, State> states_;
  std::vector<uint64_t> settle_;
#ifdef QWEN4_MODEL_TARGET
  std::vector<qwen4::DFlashCommitSpan> draft_commits_;
#endif
};

// The member definitions, one header for each concern. Each includes this file, so it also stands alone.
#include "batch_spec_warmup.h"
#include "batch_spec_propose.h"
#include "batch_spec_accept.h"
