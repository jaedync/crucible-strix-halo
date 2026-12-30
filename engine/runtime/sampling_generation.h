// Sampling owns probabilities and RNG state. The engine owns recurrent rollback.
#pragma once
#include "generation.h"
#include "sampling.h"
#include "sampling_penalty.h"
#include "rabitq_sampling.h"
#include "head_support.h"
#include "../layers/numerics.h"
#include "../exl3/head_screen_policy.h"
#include "draft_policy.h"
#include <optional>
#include "conversation_resume.h"
#include <functional>

namespace crucible {

struct SampledGenerationOptions {
  sampling::Options sampling;
  int n = 32, chunk = 8, spec = 0, lookup = 0, lookup_min = 8, mtp_prefix = 0;
  float draft_margin = 0, draft_q = 0;
  bool profile = false, score_prefill = false;
  std::vector<int> stop_ids;
  std::string dump;
  ConversationHooks* conversation = nullptr;
  std::function<void(std::span<const float>)> target_trace;
  // Optional DFlash2 parallel block-diffusion drafter callbacks (null for standard MTP).
  int dflash_block = 8;
  std::function<std::vector<int>(int anchor, int cur_pos, int limit, std::vector<float>* margins)> dflash_draft;
  std::function<void(int pos0, int count)> dflash_commit;
};

struct SampledGenerationResult : GenerationResult {
  long lookup_steps = 0, lookup_accepted = 0;
};

inline float SampledRawMargin(std::span<const float> logits) {
  float best = -INFINITY, second = -INFINITY;
  for (float value : logits) {
    if (!std::isfinite(value)) continue;
    if (value > best) { second = best; best = value; }
    else if (value > second) second = value;
  }
  return best - second;
}

// This estimate controls only work depth. It never replaces the p/q rule.
inline float SampledDepthConfidence(float margin) {
  static constexpr float edges[] = {1, 2, 3, 4, 6, 8, 12};
  static constexpr float values[] = {0.35f, 0.43f, 0.51f, 0.75f, 0.87f, 0.94f, 0.99f, 0.99f};
  int bucket = 0;
  while (bucket < 7 && margin >= edges[bucket]) ++bucket;
  return values[bucket];
}

// The same proposal law for the serial CLI and the server. Keep the top two raw
// logits for the margin even when the requested distribution has top_k == 1.
template <class Engine>
std::pair<int, float> SampledDraftPick(Engine& eng, int rows, const sampling::Options& options,
                                       const sampling::PenaltyHistory& history, uint64_t position) {
  if constexpr (requires { eng.DraftShortlistPacket(rows, options); }) {
    auto spec_opts_for = [&](const sampling::Options& base) {
      sampling::Options spec_opts = base;
      if (spec_opts.DryActive()) spec_opts.dry_penalty_cap = double(history.DryMaxPenalty(base));
      return spec_opts;
    };
    if (sampling::CanPenaltyShortlist(options)) {
      if (const sampling::ShortlistPacket* pkt = eng.DraftShortlistPacket(rows, spec_opts_for(options))) {
        if (auto dist = sampling::VerifyShortlistPacket(*pkt, options, history))
          return {dist->KeyedSample(options.seed, position), sampling::ShortlistRawMargin(*pkt)};
      }
    } else if (options.temperature > 0 && options.top_k == 0) {
      // Proposer-only fast path for unrestricted sampling (top_k == 0): draw the draft from the top-64 exact
      // rescored tokens instead of copying 65K logits to the host. Target verification always runs exact full-vocab.
      sampling::Options draft_opts = options;
      draft_opts.top_k = sampling::kShortlistMaxK;
      if (sampling::CanPenaltyShortlist(draft_opts)) {
        if (const sampling::ShortlistPacket* pkt = eng.DraftShortlistPacket(rows, spec_opts_for(draft_opts))) {
          if (auto dist = sampling::VerifyShortlistPacket(*pkt, draft_opts, history))
            return {dist->KeyedSample(options.seed, position), sampling::ShortlistRawMargin(*pkt)};
        }
      }
    }
  } else if constexpr (requires { eng.DraftShortlist(rows, options.top_k); }) {
    if (sampling::UseShortlist(options)) {
      auto candidates = eng.DraftShortlist(rows, options.top_k);
      if (!candidates.empty()) {
        float best = -INFINITY, second = -INFINITY;
        for (const auto& item : candidates.front()) {
          const float v = float(item.value);
          if (v > best) { second = best; best = v; }
          else if (v > second) second = v;
        }
        auto dist = sampling::FromShortlist(std::move(candidates.front()), options);
        return {dist.KeyedSample(options.seed, position), best - second};
      }
    }
  }
  const auto [logits, mapping] = eng.DraftLogits(rows);
  return {sampling::Draw(logits, options, history, position, mapping), SampledRawMargin(logits)};
}

template <class Engine, class Copy, class Emit, class Metrics>
class SampledGeneration {
 public:
  SampledGeneration(Engine& engine, std::span<const int> ids, const SampledGenerationOptions& options,
                    float* stacks, float* carry, Copy copy, Emit emit, Metrics& metrics)
      : eng_(engine), ids_(ids), o_(options), stk_(stacks), carry_(carry), copy_(copy),
        emit_(emit), metrics_(metrics), history_(std::max(1, options.lookup_min)) {
    // Validate() checks lookup_min later; the index is fed only when lookup is on.
    if (options.lookup > 0) {
      if constexpr (requires { eng_.TokenClasses(); }) {
        history_.AppendPrompt(ids, &eng_.TokenClasses());
      } else {
        history_.Append(ids);
      }
    }
  }

  SampledGenerationResult Run() {
    Validate();
    penalties_ = sampling::RequestPenalties(ids_, o_.sampling, eng_.Vocabulary());
    const double prefill_start = GenerationNow();
    if (o_.conversation && o_.conversation->restore) resume_ = o_.conversation->restore(stk_, carry_);
    else eng_.Reset();
    if constexpr (requires { eng_.DFlashStart(eng_.ActiveStream(), int(ids_.size())); }) {
      if (o_.dflash_draft) eng_.DFlashStart(eng_.ActiveStream(), int(ids_.size()));
    }
    // A replayed tail inside the warm-up window keeps its gap-free MTP state. A tail without MTP state (a spec 0
    // turn) restarts the warm-up at the restored length, as batch serve does. Otherwise a fresh window as usual.
    const size_t mtp_start = DraftWarmupStart(ids_.size(), o_.mtp_prefix);
    const bool tail = o_.conversation && o_.conversation->continue_tail;
    const bool continue_mtp = tail && resume_.length > mtp_start && resume_.mpos > 0;
    if (o_.spec && o_.mtp_prefix && resume_.length && !continue_mtp) {
      if (resume_.length > mtp_start && !tail)
        throw std::runtime_error("snapshot overlaps the new MTP warmup window");
      eng_.ResetMtp();
      resume_ = ConversationTargetResume(resume_);
    }
    mpos_ = resume_.mpos; replay_ = resume_.replay;
    if (resume_.length == ids_.size()) {
      tail_logits_ = resume_.logits;
      first_ = FirstDraw();
    }
    Prefill();
    eng_.Synchronize();
    result_.prefill_seconds = GenerationNow() - prefill_start;
    eng_.ClearExpertCounts();
    if (o_.profile) eng_.EnableProfile();
    const double decode_start = GenerationNow();
    Push(*first_);
    FlushDeferredPrompt(o_.conversation, stk_, carry_);
    Trace(tail_logits_);
    if (o_.spec > 0 && !o_.dflash_draft) {
      if (resume_.length == ids_.size() && !resume_.pending_tokens.empty()) {
        ctoks_ = resume_.pending_tokens;
        ctoks_.back() = result_.ids.back();
      } else { copy_(stk_, carry_, kWide); ctoks_ = {result_.ids.back()}; }
    }
    copy_rule_ = RunCopySpan(eng_, o_.lookup, o_.spec > 0 && !o_.dflash_draft && !o_.conversation);
    while (!Done()) {
      const int copy_span = copy_rule_.Depth();
      if (o_.spec == 0 && !(o_.dflash_draft && o_.lookup > 1)) { Serial(); continue; }
      const int bound = o_.dflash_draft
          ? std::min(std::max(o_.spec, o_.lookup), std::max(0, eng_.Context() - int(eng_.Length()) - 1))
          : BoundedDraftDepth(std::max(o_.spec, copy_span), eng_.Context(),
                              int(eng_.Length()), mpos_, int(ctoks_.size()));
      const int depth = std::min(bound, o_.n - int(result_.ids.size()) - 1);
      if (depth == 0) { Serial(); continue; }
      Step(depth, copy_span);
    }
    result_.decode_seconds = GenerationNow() - decode_start;
    if (o_.conversation && o_.conversation->save && o_.conversation->save_generated_tail &&
        result_.forwards && valid_mtp_tail_) {
      const size_t logical = ids_.size() + result_.ids.size() - 1;
      if (eng_.Length() > logical) {
        const size_t pending = o_.dflash_draft ? size_t(replay_) + 1 : ctoks_.size();
        const int keep = ConversationRetainedRows(eng_.Length(), logical, pending);
        if (!keep) valid_mtp_tail_ = false;
        else {
          eng_.Truncate(logical);
          replay_ = keep - 1;
          if (!o_.dflash_draft) ctoks_.resize(keep);
          tail_logits_ = eng_.CopyLogits(1, keep - 1);
        }
      }
      if (valid_mtp_tail_) {
        ConversationResume state{eng_.Length(), mpos_, replay_, result_.ids.back(), false, ctoks_, tail_logits_};
        o_.conversation->save(state, stk_, carry_);
      }
    }
    return result_;
  }

 private:
  void Validate() const {
    if (!ValidTokenIds(ids_, kVocab) || !ValidTokenIds(o_.stop_ids, kVocab) ||
        !RequestFitsContext(ids_.size(), o_.n, eng_.Context()) || o_.chunk < 1 || o_.chunk > kMaxRows ||
        o_.spec < 0 || o_.spec >= kMaxRows || o_.lookup < 0 || o_.lookup >= kMaxRows ||
        o_.lookup_min < 1 || o_.lookup_min > 32 || o_.mtp_prefix < 0 || o_.mtp_prefix > 262144 ||
        !o_.sampling.HostDraw() ||
        !o_.sampling.Error(kVocab).empty() || !std::isfinite(o_.draft_margin) || o_.draft_margin < 0 ||
        !std::isfinite(o_.draft_q) || o_.draft_q < 0 || o_.draft_q > 1)
      throw std::runtime_error("invalid sampled generation request; check sampling, IDs, lengths, and context");
  }

  void Rows(float* destination, int destination_row, int first, int count) {
    copy_(destination + size_t(destination_row) * kWide, eng_.H() + size_t(first) * kWide, size_t(count) * kWide);
  }

  // The shared prompt path keeps GEMM prefill, MTP pairing, and the warmup cap equal to greedy RunGen.
  void Prefill() {
    RunPrompt(eng_, ids_, o_.chunk, o_.spec > 0 && !o_.dflash_draft, o_.dump, stk_, carry_, mpos_, copy_,
        [&](float* stacks, const int* tokens, int count, int position) {
          eng_.Mtp(stacks, tokens, count, position, o_.score_prefill);
        },
        [&](int row) {
          tail_logits_ = eng_.CopyLogits(1, row);
          first_ = FirstDraw();
        }, o_.mtp_prefix, resume_, o_.conversation);
    if (resume_.length < ids_.size()) replay_ = 0;
  }

  void Trace(std::span<const float> logits) const { if (o_.target_trace) o_.target_trace(logits); }
  bool Done() const { return result_.stopped || int(result_.ids.size()) >= o_.n; }
  // Absolute sequence position of the next generated token.
  uint64_t Next() const { return ids_.size() + result_.ids.size(); }
  // The target's own draw of the prompt's next token, from the prompt's last logits row.
  int FirstDraw() const { return sampling::Draw(tail_logits_, o_.sampling, penalties_, ids_.size()); }
  void Push(int token) {
    if (Done()) return;
    result_.ids.push_back(token);
    if (penalties_.Active()) penalties_.Add(token);
    if (o_.lookup > 0) history_.Append(std::span<const int>(&token, 1));
    eng_.ObserveDraft(&token, 1);
    result_.stopped = std::find(o_.stop_ids.begin(), o_.stop_ids.end(), token) != o_.stop_ids.end();
    emit_(token);
  }

  std::vector<sampling::HeadSupport> TargetSupport(int rows) {
    const auto& opt = o_.sampling;
    if constexpr (requires { eng_.TargetHeadSupport(rows, 0, opt.temperature); }) {
      if (!opt.top_k && !o_.target_trace && !o_.conversation && o_.dump.empty() &&
          sampling::CanScreenSupport(opt) && HeadScreenFromEnv())
        return eng_.TargetHeadSupport(rows, 0, opt.temperature);
    }
    return {};
  }

  void Serial() {
    metrics_.Begin();
    const bool save = o_.conversation && o_.conversation->save;
    const auto hs_hint = (!o_.target_trace && !save && !o_.sampling.Penalized() &&
                          sampling::CanPenaltyShortlist(o_.sampling))
                             ? crucible::HeadScreenHint::kTopK
                             : crucible::HeadScreenHint::kExact;
    crucible::ScopedHeadScreenHint hs_scope(eng_, hs_hint);
    rabitq::Scope screen(eng_, rabitq::MakePlan(o_.sampling, o_.target_trace || save || !o_.dump.empty()));
    eng_.Forward(&result_.ids.back(), 1, replay_, 1, o_.dump);
    auto compact_token = rabitq::Draw(screen.request, eng_.Vocabulary(), o_.sampling, penalties_, Next());
    if (!screen.request.packet) {
      const auto support = TargetSupport(1);
      if (!support.empty())
        compact_token = sampling::TryHeadDraw(support.front(), eng_.Vocabulary(), o_.sampling, penalties_, Next(), nullptr);
    }
    if constexpr (requires { eng_.TargetShortlistPackets(1, 0, sampling::ShortlistRowSpecs{}); }) {
      if (!screen.request.packet && !o_.target_trace && !save && sampling::CanPenaltyShortlist(o_.sampling)) {
        sampling::ShortlistRowSpecs specs{};
        sampling::FillShortlistRowSpec(specs, 0, o_.sampling, std::nullopt, false, &penalties_);
        const auto packets = eng_.TargetShortlistPackets(1, 0, specs);
        if (!packets.empty()) {
          if (auto dist = sampling::VerifyShortlistPacket(packets[0], o_.sampling, penalties_))
            compact_token = dist->KeyedSample(o_.sampling.seed, Next());
        }
      }
    }
    const auto logits = compact_token ? std::vector<float>{} : eng_.CopyLogits(1);
    if (save) tail_logits_ = logits;
    const bool catchup = o_.spec && save && !o_.dflash_draft;
    // Keep the new trunk stack before predictor catch-up overwrites H().
    if (save) Rows(carry_, 0, 0, 1);
    if (catchup) {
      eng_.Mtp(stk_, ctoks_.data(), int(ctoks_.size()), mpos_, false);
      mpos_ += int(ctoks_.size());
      copy_(stk_, carry_, kWide);
    }
    if (o_.spec && !o_.dflash_draft) valid_mtp_tail_ = catchup;
    metrics_.End(Metrics::kVerify, 1);
    Push(compact_token ? *compact_token : sampling::Draw(logits, o_.sampling, penalties_, Next()));
    if (catchup) ctoks_ = {result_.ids.back()};
    if (!logits.empty()) Trace(logits);
    replay_ = 0;
    ++result_.forwards;
    metrics_.StepDone();
  }

  struct Proposals {
    std::vector<int> ids;
    bool lookup = false;
  };

  Proposals Drafts(int limit, int copy_span) {
    Proposals out;
    const int copy_depth = std::min(o_.lookup, limit);
    auto copied = history_.StackedDraft(std::min(copy_span, limit));
    const int rows = int(ctoks_.size());
    metrics_.Begin();
    eng_.Mtp(stk_, ctoks_.data(), rows, mpos_, copied.empty());
    metrics_.End(Metrics::kMtpFirst, rows);
    mpos_ += rows;
    float margin = 0;
    if (copied.empty()) {
      const auto first = SampledDraftPick(eng_, rows, o_.sampling, penalties_, Next());
      out.ids.push_back(first.first);
      margin = first.second;
      if (copy_depth > 1) copied = history_.Continue(copy_depth, first.first);
    }
    if (copied.size() > 1) {
      TrimDrafts(copied, o_.stop_ids, limit);
      out.lookup = true;
      out.ids = std::move(copied);
      metrics_.Margin(0, -1);
      ++result_.lookup_steps;
      return out;
    }
    metrics_.Margin(0, margin);
    sampling::ProvisionalTokens chain(penalties_);
    float confidence = SampledDepthConfidence(margin);
    for (int k = 1; k < std::min(o_.spec, limit) && ChainMayGrow(out.ids, o_.stop_ids, limit); ++k) {
      if (o_.draft_q > 0 ? confidence * 0.75f < o_.draft_q : margin < o_.draft_margin) break;
      metrics_.Begin();
      Rows(stk_, kMaxRows, k == 1 ? rows - 1 : 0, 1);
      eng_.Mtp(stk_ + size_t(kMaxRows) * kWide, &out.ids.back(), 1, mpos_ + k - 1);
      metrics_.End(Metrics::kMtpChain, 1);
      chain.Add(out.ids.back());
      const auto [token, next_margin] = SampledDraftPick(eng_, 1, o_.sampling, penalties_, Next() + out.ids.size());
      margin = next_margin;
      confidence *= SampledDepthConfidence(margin);
      if (o_.draft_q > 0 && confidence < o_.draft_q) break;
      metrics_.Margin(k, margin);
      out.ids.push_back(token);
    }
    return out;
  }

  void Step(int limit, int copy_span) {
    const size_t base = eng_.Length();
    const uint64_t next = Next();
    const Proposals proposals = [&] {
      if (!o_.dflash_draft) return Drafts(limit, copy_span);
      Proposals p;
      if (const int lu = std::min(o_.lookup, limit); lu > 1) {
        auto copied = history_.StackedDraft(lu);
        if (copied.size() > 1) {
          TrimDrafts(copied, o_.stop_ids, limit);
          p.ids = std::move(copied);
          p.lookup = true;
          metrics_.Margin(0, -1);
          ++result_.lookup_steps;
          return p;
        }
      }
      if (const int df = std::min(o_.spec, limit); df > 0) {
        std::vector<float> margins;
        metrics_.Begin();
        p.ids = o_.dflash_draft(result_.ids.back(), int(base), df, &margins);
        metrics_.End(Metrics::kMtpFirst, o_.dflash_block);
        TrimDrafts(p.ids, o_.stop_ids, limit);
        const int kept_m = std::min(int(p.ids.size()), int(margins.size()));
        for (int e = 0; e < kept_m; ++e) metrics_.Margin(e, margins[size_t(e)]);
      }
      return p;
    }();
    const int depth = int(proposals.ids.size());
    std::vector<int> input{result_.ids.back()};
    input.insert(input.end(), proposals.ids.begin(), proposals.ids.end());
    metrics_.Begin();
    const auto hs_hint = (!o_.target_trace && !o_.conversation && !o_.sampling.Penalized() &&
                          sampling::CanPenaltyShortlist(o_.sampling) && depth + 1 <= sampling::kShortlistMaxRows)
                             ? crucible::HeadScreenHint::kTopK
                             : crucible::HeadScreenHint::kExact;
    crucible::ScopedHeadScreenHint hs_scope(eng_, hs_hint);
    eng_.Forward(input.data(), depth + 1, replay_, 1);
    // Snapshots and traces need raw logits. Ordinary keyed verification only needs
    // the top-k candidates; on overflow or uncertified row fall back per row.
    sampling::ShortlistPackets packets;
    sampling::CandidateRows compact;
    if (!o_.target_trace && !o_.conversation) {
      if constexpr (requires { eng_.TargetShortlistPackets(depth + 1, 0, sampling::ShortlistRowSpecs{}); }) {
        if (sampling::CanPenaltyShortlist(o_.sampling) && depth + 1 <= sampling::kShortlistMaxRows) {
          sampling::ShortlistRowSpecs specs{};
          for (int r = 0; r <= depth; ++r)
            sampling::FillShortlistRowSpec(specs, r, o_.sampling, std::nullopt, false, &penalties_,
                                           std::span<const int>(proposals.ids).first(size_t(r)));
          packets = eng_.TargetShortlistPackets(depth + 1, 0, specs);
        }
      } else {
        compact = sampling::TargetCandidates(eng_, o_.sampling, depth + 1);
      }
    }
    const auto support = TargetSupport(depth + 1);
    const bool read_all = packets.empty() && compact.empty() && support.empty();
    const auto logits = read_all ? eng_.CopyLogits(depth + 1) : std::vector<float>{};
    metrics_.End(Metrics::kVerify, depth + 1);
    // Match acceptance: every emitted token is the target's own keyed draw at its position.
    const std::vector<int> verified = sampling::MatchAccept(proposals.ids, &penalties_, [&](size_t row) {
      if (!support.empty()) {
        if (auto token = sampling::TryHeadDraw(support.at(row), eng_.Vocabulary(), o_.sampling, penalties_,
                                               next + row, nullptr)) return *token;
        return sampling::Draw(eng_.CopyLogits(1, int(row)), o_.sampling, penalties_, next + row);
      }
      if (!packets.empty()) {
        if (auto dist = sampling::VerifyShortlistPacket(packets[row], o_.sampling, penalties_))
          return dist->KeyedSample(o_.sampling.seed, next + row);
        return sampling::Draw(eng_.CopyLogits(1, int(row)), o_.sampling, penalties_, next + row);
      }
      if (!compact.empty())
        return sampling::FromShortlist(std::move(compact[row]), o_.sampling).KeyedSample(o_.sampling.seed, next + row);
      const auto row_logits = std::span(logits).subspan(row * size_t(eng_.Vocabulary()), eng_.Vocabulary());
      return sampling::Draw(row_logits, o_.sampling, penalties_, next + row);
    });
    const int accepted = int(verified.size()) - 1;
    if (o_.conversation && o_.conversation->save)
      tail_logits_.assign(logits.begin() + size_t(accepted) * eng_.Vocabulary(),
                          logits.begin() + size_t(accepted + 1) * eng_.Vocabulary());
    eng_.Truncate(base + accepted + 1);
    if (o_.dflash_draft) {
      if (depth > 0 && o_.dflash_commit) o_.dflash_commit(int(base), accepted + 1);
    } else {
      const int prefix = HoldVerifiedPairs(eng_, stk_, verified, mpos_, copy_);
      ctoks_.assign(verified.begin() + prefix, verified.end());
    }
    for (size_t i = 0; i < verified.size() && !Done(); ++i) {
      Push(verified[i]);
      if (o_.target_trace) Trace(std::span(logits).subspan(i * eng_.Vocabulary(), eng_.Vocabulary()));
    }
    replay_ = accepted;
    result_.accepted += accepted;
    result_.attempted += depth;
    if (proposals.lookup) {
      result_.lookup_accepted += accepted;
      copy_rule_.Observe(history_, depth, accepted);
    }
    ++result_.forwards;
    metrics_.Accepted(depth, accepted);
    metrics_.StepDone();
  }

  Engine& eng_;
  std::span<const int> ids_;
  const SampledGenerationOptions& o_;
  float* stk_;
  float* carry_;
  Copy copy_;
  Emit emit_;
  Metrics& metrics_;
  std::optional<int> first_;  // the first token, drawn when the prompt's last row is on the host
  sampling::PenaltyHistory penalties_;  // inactive for neutral options
  LookupIndex history_;
  CopySpan copy_rule_;
  std::vector<int> ctoks_;
  std::vector<float> tail_logits_;
  ConversationResume resume_;
  bool valid_mtp_tail_ = true;
  int mpos_ = 0, replay_ = 0;
  SampledGenerationResult result_;
};

template <class Engine, class Copy, class Emit, class Metrics>
SampledGenerationResult GenerateSampled(Engine& engine, std::span<const int> ids,
    const SampledGenerationOptions& options, float* stacks, float* carry, Copy copy, Emit emit, Metrics& metrics) {
  return SampledGeneration<Engine, Copy, Emit, Metrics>(engine, ids, options, stacks, carry, copy, emit, metrics).Run();
}

}  // namespace crucible
