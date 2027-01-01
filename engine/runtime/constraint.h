// Structured output: the request's grammar state and the masked choice of a target.
// No library header here: constraint_vocab.h builds the grammar state from xgrammar (constraint_xgr.cc), and the
// tests build it from small vocabularies. A request with no constraint holds a null pointer and runs no code of
// this file, so its tokens stay those of an engine without it.
#pragma once
#include "sampling.h"
#include "sampling_penalty.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace crucible {
// The error event of a request whose grammar has no legal token (an empty grammar node): only that request ends.
inline constexpr const char* kConstraintDeadEndMessage = "constraint_dead_end: the grammar has no legal token";
// The checkpoint's `</think>` token (one added token): a request with reasoning arms its grammar after it.
inline constexpr int kConstraintThinkEnd = 248069;
// The rollback depth a grammar state keeps: a verify span has at most 8 rows, and the draft walk rolls back 7.
inline constexpr int kConstraintRollback = 32;
// The longest run of JSON whitespace a json_schema or json_object grammar allows (a model cannot loop on spaces).
inline constexpr int kConstraintMaxWhitespace = 16;

// The request line's constraint: kind json_schema, json_object or structural_tag; spec is the JSON text of the
// schema or of the structural tag (empty for json_object). reasoning: the output starts in the reasoning phase.
struct ConstraintSpec {
  std::string kind;
  std::string spec;
  bool reasoning = false;
  // A mandatory answer cannot end the turn inside reasoning. This affects sampling, not the compiled grammar.
  bool require_answer = false;
  // The server added the constraint, the client did not ask for it: it holds the calls only (Constraint::OnlyCalls).
  bool implicit = false;
};

// A fixed-message error: the text never holds schema or output text.
struct ConstraintError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

// One grammar state machine with rollback (the library side).
class GrammarState {
 public:
  virtual ~GrammarState() = default;
  // false: the grammar refuses the token; the state does not change.
  virtual bool Accept(int token) = 0;
  virtual void Rollback(int tokens) = 0;
  // Bit (t % 32) of words[t / 32] is set when token t is legal now.
  virtual void FillMask(std::span<uint32_t> words) = 0;
  // The stop token was accepted: no token is legal.
  virtual bool Terminated() const = 0;
};

// Counters of one constrained request (numbers only).
struct ConstraintCounts {
  long tokens = 0;      // tokens committed while armed
  long refusals = 0;    // targets whose unmasked choice the grammar refused
  long cut_drafts = 0;  // drafts cut before a verify pass
  double fallback_us = 0;  // host time of the masked choices after a refusal
  double compile_us = 0;
  int cache_hit = 0;
};

inline bool MaskAllows(std::span<const uint32_t> mask, int token) {
  return token >= 0 && size_t(token) / 32 < mask.size() && (mask[size_t(token) / 32] >> (token % 32) & 1u);
}
// The grammar starts at the think-end token. A mandatory answer also blocks early stops in reasoning.
// When think_start >= 0 (e.g. Mistral v15 optional [THINK]), a reasoning request starts in kPendingThink:
// token 0 may either enter reasoning via think_start or enter the grammar directly. Rollback undoes all phases.
class Constraint {
 public:
  Constraint(std::unique_ptr<GrammarState> grammar, int vocab, int stop_token, bool reasoning,
             int think_end = kConstraintThinkEnd, int think_start = -1, int think_min_token = 0,
             std::shared_ptr<const std::vector<uint32_t>> text_mask = nullptr)
      : grammar_(std::move(grammar)),
        vocab_(vocab),
        stop_(stop_token),
        think_end_(think_end),
        think_start_(think_start),
        think_min_token_(think_min_token),
        text_mask_(std::move(text_mask)),
        phase_(!reasoning ? Phase::kArmed : (think_start >= 0 ? Phase::kPendingThink : Phase::kInThink)) {
    if (!grammar_ || vocab_ <= 0 || (text_mask_ && text_mask_->size() != (size_t(vocab_) + 31) / 32))
      throw std::invalid_argument("constraint needs a grammar and a vocabulary");
  }
  // An implicit constraint (ConstraintSpec::implicit) holds the calls and no other text. So each token stays legal that
  // the reply parser of the family reads outside a call: all of a thought, and a new thought before the first call. A
  // call in an open thought is a call unless the think end follows it. Then it is a part of the thought. So that call
  // has its own grammar state (`start` makes one), and the think end stays legal in it.
  void OnlyCalls(int call_start, std::function<std::unique_ptr<GrammarState>()> start) {
    call_start_ = call_start;
    start_ = std::move(start);
  }
  bool Armed() const { return phase_ == Phase::kArmed; }
  bool Free() const { return phase_ == Phase::kInThink && (start_ || think_min_token_ <= 0) && !text_mask_; }
  int Vocab() const { return vocab_; }
  int StopToken() const { return stop_; }
  double LastFillUs() const { return last_fill_us_; }
  void SetLastFillUs(double us) { last_fill_us_ = us; }
  // A model can list a second end-of-turn ID as ordinary vocabulary. Only the grammar stop can
  // finish a mandatory answer. Usually all other stops are already absent from the shared mask.
  bool ExcludeOtherStops(std::span<const int> ids) {
    if (!text_mask_) return true;
    std::shared_ptr<std::vector<uint32_t>> local;
    for (int id : ids) {
      if (id == stop_) continue;
      if (!Armed() && (id == think_end_ || id == think_start_)) return false;
      if (id < 0 || id >= vocab_ || !MaskAllows(*text_mask_, id)) continue;
      if (!local) local = std::make_shared<std::vector<uint32_t>>(*text_mask_);
      (*local)[size_t(id) / 32] &= ~(1u << (id % 32));
    }
    if (local) text_mask_ = std::move(local);
    return true;
  }
  bool Terminated() const {
    return phase_ == Phase::kArmed ? grammar_->Terminated()
                                   : phase_ == Phase::kThoughtCall && thought_calls_.back()->Terminated();
  }
  // No token was legal at a choice (DeadEndToken): the session ends the request with kConstraintDeadEndMessage.
  bool DeadEnd() const { return dead_end_; }
  void MarkDeadEnd() { dead_end_ = true; }
  // Commits one token. false: refused, nothing changes.
  bool Accept(int token) {
    if (token < 0 || token >= vocab_) return false;
    if (phase_ == Phase::kPendingThink) {
      if (token == think_start_) {
        phase_ = Phase::kInThink;
        history_.push_back(kEnterThink);
        return true;
      }
      if (!AcceptGrammar(token)) return false;
      phase_ = Phase::kArmed;
      history_.push_back(kEnterGrammar);
      ++counts.tokens;
      return true;
    }
    if (phase_ == Phase::kInThink) {
      if (token == think_end_) { phase_ = Phase::kArmed; history_.push_back(kArm); return true; }
      // A grammar without calls refuses the call start. The thought then holds it as text, as the mask permits.
      if (start_ && token == call_start_ && AllowsReasoning(token) && OpenThoughtCall(token)) return true;
      if (!AllowsReasoning(token)) return false;
      history_.push_back(kFree);
      return true;
    }
    if (phase_ == Phase::kThoughtCall) {
      if (thought_calls_.back()->Terminated()) return false;
      if (token == think_end_) { phase_ = Phase::kArmed; history_.push_back(kDropThoughtCall); return true; }
      if (!thought_calls_.back()->Accept(token)) return false;
      history_.push_back(kThoughtCallToken);
      ++counts.tokens;
      return true;
    }
    if (ReopensThought(token)) { phase_ = Phase::kInThink; history_.push_back(kReopenThink); return true; }
    if (!AcceptGrammar(token)) return false;
    history_.push_back(kGrammar);
    ++counts.tokens;
    return true;
  }
  bool Allows(int token) {
    if (phase_ == Phase::kInThink)
      return token >= 0 && token < vocab_ && AllowsReasoning(token);
    if (!Accept(token)) return false;
    Rollback(1);
    return true;
  }
  void Rollback(int tokens) {
    if (tokens < 0 || size_t(tokens) > history_.size()) throw std::logic_error("constraint rollback exceeds its history");
    int grammar = 0, thought_call = 0;
    for (int i = 0; i < tokens; ++i) {
      const uint8_t kind = history_.back();
      history_.pop_back();
      if (kind == kGrammar || kind == kEnterGrammar) {
        ++grammar;
        --counts.tokens;
        if (call_tokens_ > 0) --call_tokens_;
        if (kind == kEnterGrammar) phase_ = Phase::kPendingThink;
      } else if (kind == kArm) {
        phase_ = Phase::kInThink;
      } else if (kind == kEnterThink) {
        phase_ = Phase::kPendingThink;
      } else if (kind == kReopenThink) {
        phase_ = Phase::kArmed;
      } else if (kind == kDropThoughtCall) {
        phase_ = Phase::kThoughtCall;
      } else if (kind == kThoughtCallToken) {
        ++thought_call;
        --counts.tokens;
      } else if (kind == kOpenThoughtCall) {
        thought_calls_.pop_back();
        thought_call = 0;
        --counts.tokens;
        phase_ = Phase::kInThink;
      }
    }
    if (grammar) grammar_->Rollback(grammar);
    if (thought_call) thought_calls_.back()->Rollback(thought_call);
    // Keep only the rollback window of grammar tokens; older history never rolls back.
    if (history_.size() > size_t(4 * kConstraintRollback)) history_.erase(history_.begin(), history_.end() - kConstraintRollback);
  }
  // The legal prefix of a draft chain; the state is the same after the call.
  int WalkDrafts(std::span<const int> drafts) {
    int legal = 0;
    for (const int token : drafts) {
      if (!Accept(token)) break;
      ++legal;
    }
    Rollback(legal);
    return legal;
  }
  // The legal tokens now, as 32-bit words.
  void FillMask(std::vector<uint32_t>& words) {
    if (phase_ == Phase::kInThink && text_mask_) {
      words = *text_mask_;
      if (think_end_ >= 0 && think_end_ < vocab_) words[size_t(think_end_) / 32] |= 1u << (think_end_ % 32);
      return;
    }
    if (phase_ == Phase::kInThink) {
      const int first = start_ ? 0 : std::clamp(think_min_token_, 0, vocab_);
      words.assign((size_t(vocab_) + 31) / 32, ~uint32_t{0});
      std::fill_n(words.begin(), first / 32, 0);
      if (first % 32) words[size_t(first) / 32] <<= first % 32;
      if (think_end_ >= 0 && think_end_ < vocab_)
        words[size_t(think_end_) / 32] |= 1u << (think_end_ % 32);
      if (vocab_ % 32) words.back() &= (1u << (vocab_ % 32)) - 1;
      return;
    }
    words.assign((size_t(vocab_) + 31) / 32, 0);
    if (phase_ == Phase::kThoughtCall) {
      if (!thought_calls_.back()->Terminated()) {
        thought_calls_.back()->FillMask(words);
        if (think_end_ >= 0 && think_end_ < vocab_) words[size_t(think_end_) / 32] |= 1u << (think_end_ % 32);
      }
      if (vocab_ % 32) words.back() &= (1u << (vocab_ % 32)) - 1;
      return;
    }
    if (!grammar_->Terminated()) grammar_->FillMask(words);
    if (text_mask_) {
      const bool complete = MaskAllows(words, stop_);
      for (size_t i = 0; i < words.size(); ++i) words[i] &= (*text_mask_)[i];
      if (complete) words[size_t(stop_) / 32] |= 1u << (stop_ % 32);
    }
    if ((phase_ == Phase::kPendingThink && think_start_ >= 0 && think_start_ < vocab_) || ReopensThought(think_start_))
      words[size_t(think_start_) / 32] |= 1u << (think_start_ % 32);
    // Rows past the vocabulary (pad bits of the last word) are never legal.
    if (vocab_ % 32) words.back() &= (1u << (vocab_ % 32)) - 1;
  }
  ConstraintCounts counts;

 private:
  bool AcceptGrammar(int token) {
    // Tekken tool controls have sentinel bytes in the matcher but no visible bytes in plain answers.
    // A mandatory marker must match the visible text, including across a draft or a replay.
    if (text_mask_ && token != stop_ && !MaskAllows(*text_mask_, token)) return false;
    if (grammar_->Terminated() || !grammar_->Accept(token)) return false;
    if (start_ && (call_tokens_ > 0 || token == call_start_)) ++call_tokens_;
    return true;
  }
  bool AllowsReasoning(int token) const {
    return token == think_end_ ||
           (text_mask_ ? MaskAllows(*text_mask_, token) : start_ || token >= think_min_token_);
  }
  bool ReopensThought(int token) const {
    return start_ && phase_ == Phase::kArmed && call_tokens_ == 0 && token == think_start_ && token >= 0 &&
           token < vocab_ && !grammar_->Terminated();
  }
  bool OpenThoughtCall(int token) {
    auto call = start_();
    if (!call->Accept(token)) return false;
    // A closed call needs its state only for a rollback, and each call has three tokens or more with its thought.
    if (thought_calls_.size() > size_t(kConstraintRollback)) thought_calls_.erase(thought_calls_.begin());
    thought_calls_.push_back(std::move(call));
    phase_ = Phase::kThoughtCall;
    history_.push_back(kOpenThoughtCall);
    ++counts.tokens;
    return true;
  }
  enum class Phase : uint8_t { kPendingThink, kInThink, kArmed, kThoughtCall };
  static constexpr uint8_t kFree = 0, kArm = 1, kGrammar = 2, kEnterThink = 3, kEnterGrammar = 4, kOpenThoughtCall = 5,
                           kThoughtCallToken = 6, kDropThoughtCall = 7, kReopenThink = 8;
  std::unique_ptr<GrammarState> grammar_;
  std::function<std::unique_ptr<GrammarState>()> start_;       // set: OnlyCalls
  std::vector<std::unique_ptr<GrammarState>> thought_calls_;   // the last one is open in kThoughtCall
  long call_tokens_ = 0;  // OnlyCalls: the grammar tokens from the first call on
  int vocab_, stop_, think_end_, think_start_, think_min_token_, call_start_ = -1;
  std::shared_ptr<const std::vector<uint32_t>> text_mask_;
  Phase phase_;
  bool dead_end_ = false;
  double last_fill_us_ = -1.0;
  std::vector<uint8_t> history_;
};

// Builds the request's constraint (compile, cache). Throws ConstraintError with a fixed message.
using ConstraintFactory = std::function<std::shared_ptr<Constraint>(const ConstraintSpec&)>;

// The masked greedy target: the largest logit among legal IDs, ties to the lower ID (as ArgmaxKernel). -1 if no ID
// is legal. A -inf logit can win only when every legal logit is -inf. Throws "nonfinite model logits" on any NaN or
// +Inf legal logit (matching sampling::FromLogits).
inline int MaskedArgmax(std::span<const float> row, std::span<const uint32_t> mask) {
  int best = -1;
  float value = -std::numeric_limits<float>::infinity();
  for (size_t w = 0; w < mask.size(); ++w) {
    uint32_t bits = mask[w];
    while (bits) {
      const int bit = __builtin_ctz(bits);
      bits &= bits - 1;
      const size_t token = w * 32 + size_t(bit);
      if (token >= row.size()) return best;
      const float v = row[token];
      if (std::isnan(v) || v == std::numeric_limits<float>::infinity())
        throw std::invalid_argument("nonfinite model logits");
      if (best < 0 || v > value) { best = int(token); value = v; }
    }
  }
  return best;
}

namespace constraint_detail {
inline double Since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
}
// No token is legal (an empty grammar node): the request is marked and the choice returns the stop token, which
// ends the span (AcceptRows) and which BatchSession::Publish turns into the request's error event. Nothing else
// of the batch changes (owner rule, Nov 16: a dead end ends only its own request).
inline int DeadEndToken(Constraint& c) {
  c.MarkDeadEnd();
  return c.StopToken();
}
}  // namespace constraint_detail

// Greedy: the device ID is the masked argmax when the grammar takes it, because
// the device argmax is the maximum of a superset with ties to the lower ID. Else `row()` copies the row's logits.
// Commits the returned token. A negative device ID (a nonfinite row) passes through to the caller's error.
template <class Row>
int ChooseGreedy(Constraint& c, int greedy, Row&& row) {
  if (greedy < 0 || c.Accept(greedy)) return greedy;
  const auto start = std::chrono::steady_clock::now();
  ++c.counts.refusals;
  std::vector<uint32_t> mask;
  c.FillMask(mask);
  const auto logits = row();
  const int target = MaskedArgmax(std::span<const float>(logits.data(), logits.size()), mask);
  if (target < 0 || !c.Accept(target)) return constraint_detail::DeadEndToken(c);
  c.counts.fallback_us += constraint_detail::Since(start);
  return target;
}

namespace constraint_detail {
// Rejects NaN and +Inf (only those fail `v < +Inf` in IEEE 754) in a vectorizable scan.
inline void RequireUpperFinite(std::span<const float> logits) {
  constexpr float kPInf = std::numeric_limits<float>::infinity();
  for (const float v : logits) {
    if (!(v < kPInf)) throw std::invalid_argument("nonfinite model logits");
  }
}

inline void ReplaceHeapTop(std::vector<sampling::Candidate>& heap, const sampling::Candidate& item, float& floor) {
  if (!sampling::Higher(item, heap.front())) return;
  std::pop_heap(heap.begin(), heap.end(), sampling::Higher);
  heap.back() = item;
  std::push_heap(heap.begin(), heap.end(), sampling::Higher);
  floor = float(heap.front().value);
}

inline std::vector<sampling::Candidate> MaskedTopCandidates(std::span<const float> logits,
                                                            std::span<const uint32_t> mask, size_t k) {
  constexpr float kPInf = std::numeric_limits<float>::infinity();
  const size_t n = logits.size(), nwords = mask.size(), word_limit = std::min(nwords, (n + 31) >> 5);
  std::vector<sampling::Candidate> heap;
  heap.reserve(std::min(k, n));
  float floor = -kPInf;
  bool more_than_k = false;
  size_t id = 0;
  // Phase 1: skip all-zero mask words with a vectorizable nonfinite scan until k + 1 legal finite tokens are seen.
  for (size_t w = 0; w < word_limit && !more_than_k; ++w) {
    const size_t base = w << 5, end = std::min(base + 32, n);
    const uint32_t bits = mask[w];
    if (bits == 0) { RequireUpperFinite(logits.subspan(base, end - base)); id = end; continue; }
    for (id = base; id < end; ++id) {
      const float v = logits[id];
      if (!(v < kPInf)) throw std::invalid_argument("nonfinite model logits");
      if (!std::isfinite(v) || !((bits >> (id - base)) & 1u)) continue;
      const sampling::Candidate item{int(id), v};
      if (heap.size() < k) {
        heap.push_back(item);
        std::push_heap(heap.begin(), heap.end(), sampling::Higher);
        if (heap.size() == k) floor = float(heap.front().value);
      } else {
        more_than_k = true;
        ReplaceHeapTop(heap, item, floor);
        ++id;
        break;
      }
    }
  }
  // Phase 2: any finite v <= floor loses to every heap entry (strictly larger ID); NaN/+Inf fail `v <= floor`.
  if (more_than_k) {
    for (; id < n; ++id) {
      const float v = logits[id];
      if (v <= floor) continue;
      if (!(v < kPInf)) throw std::invalid_argument("nonfinite model logits");
      const size_t w = id >> 5;
      if (std::isfinite(v) && w < nwords && ((mask[w] >> (id & 31)) & 1u))
        ReplaceHeapTop(heap, {int(id), v}, floor);
    }
  } else if (id < n) {
    RequireUpperFinite(logits.subspan(id));
  }
  // Any active top_k sums in rank order so MaskedKeyedDraw matches FromLogits and FromShortlist
  // bit for bit even when legal_count <= top_k.
  std::sort(heap.begin(), heap.end(), sampling::Higher);
  return heap;
}

inline std::vector<sampling::Candidate> MaskedAllCandidates(std::span<const float> logits,
                                                            std::span<const uint32_t> mask) {
  constexpr float kPInf = std::numeric_limits<float>::infinity();
  const size_t n = logits.size(), nwords = mask.size(), word_limit = std::min(nwords, (n + 31) >> 5);
  size_t cap = 0;
  for (size_t w = 0; w < word_limit; ++w) cap += size_t(__builtin_popcount(mask[w]));
  std::vector<sampling::Candidate> candidates;
  candidates.reserve(std::min(cap, n));
  size_t id = 0;
  for (size_t w = 0; w < word_limit; ++w) {
    const size_t base = w << 5, end = std::min(base + 32, n);
    const uint32_t bits = mask[w];
    if (bits == 0) {
      RequireUpperFinite(logits.subspan(base, end - base));
      id = end;
      continue;
    }
    for (id = base; id < end; ++id) {
      const float v = logits[id];
      if (!(v < kPInf)) throw std::invalid_argument("nonfinite model logits");
      if (((bits >> (id - base)) & 1u) && std::isfinite(v)) candidates.push_back({int(id), v});
    }
  }
  if (id < n) RequireUpperFinite(logits.subspan(id));
  return candidates;
}

// Upper bound for the unmasked per-candidate Allows() fast path in ChooseKeyed: above 64, FillMask plus
// MaskedTopCandidates is faster and avoids O(k) grammar probes and O(k^2) membership scans on large top_k.
inline constexpr int kFastTopKMax = 64;

// Proves legal_count > top_k by finding one finite legal token outside `top` within a bounded probe.
inline bool HasExtraLegalFinite(Constraint& c, std::span<const float> logits,
                                std::span<const sampling::Candidate> top) {
  constexpr int kMaxProbes = 32;
  int probes = 0;
  for (size_t id = 0; id < logits.size() && probes < kMaxProbes; ++id) {
    if (!std::isfinite(logits[id])) continue;
    bool in_top = false;
    for (const sampling::Candidate& cand : top) {
      if (cand.token == int(id)) { in_top = true; break; }
    }
    if (in_top) continue;
    ++probes;
    if (c.Allows(int(id))) return true;
  }
  return false;
}
}  // namespace constraint_detail

// Sampled: grammar mask first, then filters (temperature, top_k, top_p, min_p), then the keyed race. Any NaN or +Inf
// logit throws "nonfinite model logits". Returns -1 when no legal token has a finite logit.
inline int MaskedKeyedDraw(std::span<const float> logits, const sampling::Options& options,
                           std::span<const uint32_t> mask, uint64_t seed, uint64_t position) {
  if (logits.empty()) throw std::invalid_argument("empty logits or mismatched token mapping");
  if (const std::string error = options.Error(std::numeric_limits<int>::max()); !error.empty())
    throw std::invalid_argument(error);
  if (options.temperature == 0) {
    const size_t n = logits.size(), nwords = mask.size();
    int best = -1;
    float best_v = -std::numeric_limits<float>::infinity();
    for (size_t id = 0; id < n; ++id) {
      const float v = logits[id];
      if (std::isnan(v) || v == std::numeric_limits<float>::infinity())
        throw std::invalid_argument("nonfinite model logits");
      const size_t w = id >> 5;
      if (w < nwords && ((mask[w] >> (id & 31)) & 1u) && std::isfinite(v) && (best < 0 || v > best_v)) {
        best = int(id);
        best_v = v;
      }
    }
    return best;
  }
  if (options.top_k > 0 && size_t(options.top_k) < logits.size()) {
    auto candidates = constraint_detail::MaskedTopCandidates(logits, mask, size_t(options.top_k));
    if (candidates.empty()) return -1;
    return sampling::FromCandidates(std::move(candidates), options, true).KeyedSample(seed, position);
  }
  auto candidates = constraint_detail::MaskedAllCandidates(logits, mask);
  if (candidates.empty()) return -1;
  const bool rank_order = options.top_k > 0 && options.top_p < 1;
  if (rank_order) std::sort(candidates.begin(), candidates.end(), sampling::Higher);
  return sampling::FromCandidates(std::move(candidates), options, rank_order).KeyedSample(seed, position);
}
// Commits the returned token. Unarmed (reasoning) or unfiltered draws keep the lazy unmasked fast path; when armed
// with top_k, top_p or min_p, the grammar mask runs before the filters. When top_k > 0 and every global top-k
// candidate is legal (with at least one extra legal finite token), the unmasked top-k set equals the masked top-k set
// bit-for-bit without building a full vocabulary bitmask.
inline int ChooseKeyed(Constraint& c, std::span<const float> logits, const sampling::Options& options,
                       uint64_t seed, uint64_t position, std::span<const uint32_t> prefilled_mask = {}) {
  const bool filtered = options.top_k > 0 || options.top_p < 1 || options.min_p > 0;
  if (c.Free() || !filtered) {
    const int drawn = sampling::FromLogits(logits, options).KeyedSample(seed, position);
    if (c.Accept(drawn)) return drawn;
    const auto start = std::chrono::steady_clock::now();
    ++c.counts.refusals;
    std::vector<uint32_t> mask;
    c.FillMask(mask);
    const int target = MaskedKeyedDraw(logits, options, mask, seed, position);
    if (target < 0 || !c.Accept(target)) return constraint_detail::DeadEndToken(c);
    c.counts.fallback_us += constraint_detail::Since(start);
    return target;
  }
  if (prefilled_mask.empty() && options.temperature > 0 && options.top_k > 0 &&
      options.top_k <= constraint_detail::kFastTopKMax && size_t(options.top_k) < logits.size()) {
    if (const std::string error = options.Error(std::numeric_limits<int>::max()); !error.empty())
      throw std::invalid_argument(error);
    auto top = sampling::TopCandidates(logits, {}, size_t(options.top_k));
    if (top.size() == size_t(options.top_k)) {
      bool all_legal = true;
      for (const sampling::Candidate& cand : top) {
        if (!c.Allows(cand.token)) { all_legal = false; break; }
      }
      if (all_legal && constraint_detail::HasExtraLegalFinite(c, logits, top)) {
        const int target = sampling::FromCandidates(std::move(top), options, true).KeyedSample(seed, position);
        if (target < 0 || !c.Accept(target)) return constraint_detail::DeadEndToken(c);
        return target;
      }
    }
  }
  const auto start = std::chrono::steady_clock::now();
  std::vector<uint32_t> mask;
  std::span<const uint32_t> active_mask = prefilled_mask;
  if (active_mask.empty()) {
    c.FillMask(mask);
    active_mask = mask;
  }
  const int target = MaskedKeyedDraw(logits, options, active_mask, seed, position);
  if (target < 0 || !c.Accept(target)) return constraint_detail::DeadEndToken(c);
  c.counts.fallback_us += constraint_detail::Since(start);
  return target;
}

// Penalties with structured output: the penalties change a copy of the row first, then
// the grammar's rule above chooses on the penalized row (filters, mask, keyed race; or the masked argmax). The choice
// reads legal IDs only, so a penalty can change which legal ID wins but never makes a refused ID possible. A neutral
// request never calls this: it keeps ChooseGreedy (the device ID) or ChooseKeyed on the raw row. Commits the token.
inline int ChoosePenalized(Constraint& c, std::span<const float> logits, const sampling::Options& options,
                           const sampling::PenaltyHistory& history, uint64_t position,
                           std::span<const uint32_t> prefilled_mask = {}) {
  if (!options.Penalized() || !history.Active()) throw std::logic_error("ChoosePenalized needs an active penalty");
  if (options.temperature == 0) {
    // The penalized argmax of the full row stands in for the device ID: legal, it is the masked argmax too.
    const int greedy = sampling::PenalizedArgmax(logits, options, history);
    return ChooseGreedy(c, greedy, [&] {
      std::vector<float> row(logits.begin(), logits.end());
      history.Apply(row, options);
      return row;
    });
  }
  std::vector<float> row(logits.begin(), logits.end());
  history.Apply(row, options);
  return ChooseKeyed(c, row, options, options.seed, position, prefilled_mask);
}

// Cuts a draft chain at its first draft that the grammar refuses: that draft never equals a masked target, so the
// cut changes the rows of the pass only. Returns the drafts cut.
inline int CutDrafts(Constraint& c, std::vector<int>& drafts) {
  const int legal = c.WalkDrafts(drafts);
  const int cut = int(drafts.size()) - legal;
  drafts.resize(size_t(legal));
  c.counts.cut_drafts += cut;
  return cut;
}

// The verified tokens of one proposal of a constrained request (input: the last token, then the drafts): row r's
// masked target, up to the first target that differs from draft r + 1. Each target is committed to the grammar, so
// after the call the grammar holds the emitted tokens. greedy: the device IDs of the rows; logits: all rows when
// sampled (vocab floats each); copy_row(r): row r's logits for a greedy refusal. BatchSpecDecoder::Accept and the
// session tests call this, so both apply one rule. The span ends at an accepted stop token or a terminated grammar
// (review H1): the request ends there, and a row after it has no legal token, so it is never masked or sampled.
// penalties: a penalized request's history (its prompt and emitted tokens); row r then takes ChoosePenalized on
// logits row r, with the drafts before r counted (as a run without drafts counts them), and the history is the
// same again at the return. Null or inactive: the neutral rule above, unchanged.
// A compact draw is tentative. Only this loop commits it and advances the provisional history.
template <class CopyRow, class Compact = std::nullptr_t>
std::vector<int> AcceptRows(Constraint* c, std::span<const int> input, std::span<const int> greedy,
                            const sampling::Options& options, uint64_t next, std::span<const float> logits, size_t vocab,
                            CopyRow&& copy_row, sampling::PenaltyHistory* penalties = nullptr,
                            const sampling::Phases& phases = {}, sampling::Phase phase = sampling::Phase::Output,
                            Compact compact = nullptr) {
  if (!c) throw std::logic_error("AcceptRows needs a constraint");
  const int depth = int(input.size()) - 1;
  const bool history_active = penalties && penalties->Active();
  std::optional<sampling::ProvisionalTokens> drafts_seen;
  if (history_active) drafts_seen.emplace(*penalties);
  std::vector<int> verified;
  for (int row = 0; row <= depth; ++row) {
    const sampling::Options& active = phases.Active(options, phase);
    const bool row_penalized = active.Penalized() &&
        !(history_active && size_t(row) < greedy.size() && penalties->DryKeepsGreedy(active, greedy[size_t(row)]));
    const bool row_sampled = active.temperature > 0;
    std::vector<float> lazy_row;
    const auto row_logits = [&]() -> std::span<const float> {
      if (logits.size() >= size_t(row + 1) * vocab) return logits.subspan(size_t(row) * vocab, vocab);
      if (lazy_row.empty()) lazy_row = copy_row(row);
      return lazy_row;
    };
    const auto row_copy = [&]() -> std::vector<float> {
      if (logits.size() >= size_t(row + 1) * vocab) {
        const auto s = logits.subspan(size_t(row) * vocab, vocab);
        return std::vector<float>(s.begin(), s.end());
      }
      return copy_row(row);
    };
    std::optional<int> choice;
    if constexpr (!std::is_same_v<Compact, std::nullptr_t>) choice = compact(row, active);
    int target;
    if (choice) {
      target = c->Accept(*choice) ? *choice : constraint_detail::DeadEndToken(*c);
    } else if (row_penalized) {
      if (!history_active) throw std::logic_error("ChoosePenalized needs an active penalty");
      target = ChoosePenalized(*c, row_logits(), active, *penalties, next + uint64_t(row));
    } else if (row_sampled) {
      target = ChooseKeyed(*c, row_logits(), active, active.seed, next + uint64_t(row));
    } else {
      target = ChooseGreedy(*c, greedy[size_t(row)], row_copy);
    }
    verified.push_back(target);
    phase = phases.Next(phase, target);
    if (row == depth || target != input[size_t(row) + 1] || target == c->StopToken() || c->Terminated() ||
        c->DeadEnd())
      break;
    if (drafts_seen) drafts_seen->Add(target);
  }
  return verified;
}

// The done event's counters: numbers only.
inline std::string ConstraintCountsJson(const ConstraintCounts& k) {
  return "{\"tokens\":" + std::to_string(k.tokens) + ",\"refusals\":" + std::to_string(k.refusals) +
         ",\"cut_drafts\":" + std::to_string(k.cut_drafts) + ",\"fallback_us\":" + std::to_string(long(k.fallback_us)) +
         ",\"compile_us\":" + std::to_string(long(k.compile_us)) + ",\"cache_hit\":" + std::to_string(k.cache_hit) + "}";
}
}  // namespace crucible
