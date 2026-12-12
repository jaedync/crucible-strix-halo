// Sampling penalties per request. The semantics are those of the Hugging Face
// repetition penalty and the OpenAI penalties, in this order, on float logits:
//   1. repetition_penalty r, for each token in the prompt or in the output: a logit > 0 becomes logit / r, any other
//      logit becomes logit * r (Hugging Face RepetitionPenaltyLogitsProcessor, Keskar et al. 2019, with the sign fix).
//   2. frequency_penalty f and presence_penalty p (the OpenAI definition), for each token with c > 0 output copies:
//      logit - f * c, then - p.
// Prompt and output have no window: every ID counts, special tokens too. The output is the request's own tokens,
// with the earlier jobs of a server continuation (Options::penalty_prompt). A neutral request never reaches this file.
#pragma once
#include "sampling.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::sampling {

// The prompt tokens and the output counts of one request. A default-constructed history is inactive (no memory).
class PenaltyHistory {
 public:
  PenaltyHistory() = default;
  // ids: the request's IDs; the first `prompt` of them are the prompt, the rest are output of an earlier job.
  PenaltyHistory(std::span<const int> ids, size_t prompt, int vocabulary)
      : count_(size_t(vocabulary), 0), flags_(size_t(vocabulary), 0) {
    if (prompt > ids.size()) throw std::invalid_argument("penalty prompt boundary is outside the IDs");
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i < prompt) Mark(Checked(ids[i]), kPrompt);
      else Add(ids[i]);
    }
  }
  bool Active() const { return !count_.empty(); }
  void Add(int token) {
    Mark(Checked(token), 0);
    ++count_[size_t(token)];
  }
  // Undoes one Add: a draft row that the verify step did not keep.
  void Remove(int token) {
    if (count_[size_t(Checked(token))] == 0) throw std::invalid_argument("penalty history has no such output token");
    --count_[size_t(token)];
  }
  int Count(int token) const { return count_[size_t(Checked(token))]; }
  bool InPrompt(int token) const { return flags_[size_t(Checked(token))] & kPrompt; }
  // True for a token that the prompt or the output ever held; any other token keeps its logit.
  bool Listed(int token) const {
    return token >= 0 && size_t(token) < flags_.size() && (flags_[size_t(token)] & kListed);
  }
  // The penalized logit of a listed token, in float. A finite logit stays finite: the
  // result is clamped to the float range, so no request's options can make a +inf (an error that stops the batch
  // session for every user) or a -inf (a masked token). A nonfinite model logit is returned as it is.
  float Penalize(float logit, int token, const Options& o) const {
    if (!std::isfinite(logit)) return logit;
    const float raw = logit;
    const int count = count_[size_t(token)];
    if ((flags_[size_t(token)] & kPrompt) || count > 0) {
      const float r = float(o.repetition_penalty);
      if (r != 1) logit = logit > 0 ? logit / r : logit * r;
    }
    if (count > 0) {
      logit -= float(o.frequency_penalty) * float(count);
      logit -= float(o.presence_penalty);
    }
    constexpr float kMax = std::numeric_limits<float>::max();
    return std::isnan(logit) ? raw : std::clamp(logit, -kMax, kMax);  // NaN only from NaN options, which Error refuses
  }
  // Penalizes a logits row in place. mapping: the row's token for each index (a draft head subset); empty is the
  // identity.
  void Apply(std::span<float> logits, const Options& o, std::span<const int> mapping = {}) const {
    if (mapping.empty()) {
      for (const int token : listed_) {
        if (size_t(token) >= logits.size()) throw std::invalid_argument("penalty token is outside the logits row");
        logits[size_t(token)] = Penalize(logits[size_t(token)], token, o);
      }
      return;
    }
    if (mapping.size() != logits.size()) throw std::invalid_argument("empty logits or mismatched token mapping");
    for (size_t i = 0; i < logits.size(); ++i)
      if (Listed(mapping[i])) logits[i] = Penalize(logits[i], mapping[i], o);
  }

 private:
  static constexpr uint8_t kPrompt = 1, kListed = 2;
  int Checked(int token) const {
    if (token < 0 || size_t(token) >= count_.size()) throw std::invalid_argument("penalty token is outside the vocabulary");
    return token;
  }
  void Mark(int token, uint8_t flag) {
    if (!(flags_[size_t(token)] & kListed)) {
      flags_[size_t(token)] |= kListed;
      listed_.push_back(token);
    }
    flags_[size_t(token)] |= flag;
  }
  std::vector<int32_t> count_;
  std::vector<uint8_t> flags_;
  std::vector<int> listed_;  // the listed tokens, in first-seen order
};

// The history of a request: inactive (no memory) for neutral options.
inline PenaltyHistory RequestPenalties(std::span<const int> ids, const Options& o, int vocabulary) {
  if (!o.Penalized()) return {};
  const size_t prompt = o.penalty_prompt < 0 ? ids.size() : size_t(o.penalty_prompt);
  return PenaltyHistory(ids, prompt, vocabulary);
}

// Phase-dependent overload: active from token 0 whenever either the thinking or output phase applies a penalty,
// so output-phase penalties see exact output counts across the </think> boundary without re-scanning history.
inline PenaltyHistory RequestPenalties(std::span<const int> ids, const Options& base,
                                       const std::optional<Options>& output, int vocabulary) {
  if (!base.Penalized() && !(output && output->Penalized())) return {};
  const size_t prompt = base.penalty_prompt < 0 ? ids.size() : size_t(base.penalty_prompt);
  return PenaltyHistory(ids, prompt, vocabulary);
}

// Equals FromLogits(penalized copy, o with temperature 0, mapping): the same token, ties to the lower ID, the same
// errors in the same row order. One pass, with no copy and no candidate list.
inline int PenalizedArgmax(std::span<const float> logits, const Options& o, const PenaltyHistory& history,
                           std::span<const int> mapping = {}) {
  if (logits.empty() || (!mapping.empty() && mapping.size() != logits.size()))
    throw std::invalid_argument("empty logits or mismatched token mapping");
  if (const std::string error = o.Error(std::numeric_limits<int>::max()); !error.empty())
    throw std::invalid_argument(error);
  bool found = false;
  int best_token = 0;
  float best = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const int token = mapping.empty() ? int(i) : mapping[i];
    const float value = history.Listed(token) ? history.Penalize(logits[i], token, o) : logits[i];
    if (std::isnan(value) || value == std::numeric_limits<float>::infinity())
      throw std::invalid_argument("nonfinite model logits");
    if (!std::isfinite(value)) continue;
    if (token < 0) throw std::invalid_argument("negative token mapping");
    if (!found || value > best || (value == best && token < best_token)) {
      found = true; best = value; best_token = token;
    }
  }
  if (!found) throw std::invalid_argument("model logits have no finite value");
  return best_token;
}

// Keyed draws need one token, not a materialized distribution. Keep the full path for
// invalid mappings (including duplicates), small rows and top-k's existing heap.
inline bool SparseMapping(std::span<const int> mapping, size_t n) {
  if (mapping.empty()) return true;
  if (mapping.size() != n) return false;
  std::vector<uint64_t> seen((8 * n + 63) / 64);
  for (const int id : mapping) {
    if (id < 0 || size_t(id) / 64 >= seen.size()) return false;
    const uint64_t bit = uint64_t(1) << (id % 64);
    if (seen[id / 64] & bit) return false;
    seen[id / 64] |= bit;
  }
  return true;
}

// Every draw includes the maximum logit. Its unnormalized rate is at least 1/37
// because -log(2^-53) < 37. A smaller logit can win only with sufficiently small
// exponential noise. The strict bounds use -log(U) >= 1-U and leave rounding slack.
inline std::optional<int> SparseRace(std::span<const float> logits, const Options& o, uint64_t pos,
                                     std::span<const int> mapping, double peak) {
  const double cold = peak - 48 * o.temperature;  // 37 exp(-48) < 2^-53
  const double warm = peak - 8 * o.temperature;   // 37 exp(-8) < 0.02
  int winner = -1;
  double best = 0, second = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double x = logits[i];
    if (x < cold) continue;
    const int token = mapping.empty() ? int(i) : mapping[i];
    const double u = KeyedUniform(o.seed, pos, token);
    if (x < warm && u < .98) continue;
    const double w = std::exp((x - peak) / o.temperature);
    if (w < o.min_p) continue;
    const double rate = w / -std::log(u);
    if (rate > best) {
      second = best;
      best = rate;
      winner = token;
    } else second = std::max(second, rate);
  }
  // The reference divides by a common sum in [1,n] before dividing by the noise.
  // Only normal doubles can contend (w >= 2^-53/37). Replay close races including
  // ties to retain both rounded divisions and the reference's lower-ID tie rule.
  if (second >= best * (1 - 0x1p-40)) return std::nullopt;
  return winner;
}

// The same prefix must cross both mass bounds. Within that prefix all weights
// exceed the largest omitted weight. Thus sorting the full vocabulary cannot
// change the selected set, including the lower-ID tie break at the boundary.
inline std::optional<int> CertifiedNucleus(std::vector<Candidate> high, double lo, double hi,
                                           const Options& o, uint64_t pos, double omitted_bound) {
  Nucleus(high, hi, o.top_p);
  double before = 0;
  for (size_t i = 0; i + 1 < high.size(); ++i) before += high[i].value;
  if (before + high.back().value < o.top_p * hi || (high.size() > 1 && before >= o.top_p * lo) ||
      high.back().value <= omitted_bound) return std::nullopt;
  std::sort(high.begin(), high.end(), [](Candidate a, Candidate b) { return a.token < b.token; });
  std::vector<int> ids;
  std::vector<double> weights;
  for (const auto& item : high) {
    if (item.value < o.min_p) continue;
    ids.push_back(item.token);
    weights.push_back(item.value);
  }
  return Distribution(std::move(ids), std::move(weights)).KeyedSample(o.seed, pos);
}

// Preserve the full softmax sum in input order. Below the cutoff a token cannot
// enter the prefix if the retained weights already cross top_p. Otherwise replay.
inline std::optional<int> SparseNucleus(std::span<const float> logits, const Options& o, uint64_t pos,
                                       std::span<const int> mapping, double peak) {
  constexpr double kCutoff = 1e-5;
  std::vector<Candidate> high;
  double sum = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double w = std::exp((double(logits[i]) - peak) / o.temperature);
    sum += w;
    if (w >= kCutoff) high.push_back({mapping.empty() ? int(i) : mapping[i], w});
  }
  return CertifiedNucleus(std::move(high), sum, sum, o, pos, kCutoff);
}

inline std::optional<int> TrySparseDraw(std::span<const float> logits, const Options& o, uint64_t pos,
                                       std::span<const int> mapping) {
  if (o.temperature <= 0 || o.top_k != 0 || logits.size() < 1024 || logits.size() > size_t(INT32_MAX) ||
      !o.Error(std::numeric_limits<int>::max()).empty() || !SparseMapping(mapping, logits.size()))
    return std::nullopt;
  float peak = -std::numeric_limits<float>::infinity();
  for (float x : logits) {
    if (!(x < std::numeric_limits<float>::infinity())) return std::nullopt;
    peak = std::max(peak, x);
  }
  if (!std::isfinite(peak)) return std::nullopt;
  return o.top_p == 1 ? SparseRace(logits, o, pos, mapping, peak) : SparseNucleus(logits, o, pos, mapping, peak);
}

inline int KeyedDraw(std::span<const float> logits, const Options& o, uint64_t pos, std::span<const int> mapping) {
  if (auto token = TrySparseDraw(logits, o, pos, mapping)) return *token;
  return FromLogits(logits, o, mapping).KeyedSample(o.seed, pos);
}

// Penalties apply before filtering for the target and the draft.
inline int Draw(std::span<const float> logits, const Options& o, const PenaltyHistory& history, uint64_t position,
                std::span<const int> mapping = {}) {
  if (!o.Penalized()) return KeyedDraw(logits, o, position, mapping);
  if (!history.Active()) throw std::logic_error("penalized request without a penalty history");
  if (o.temperature == 0) return PenalizedArgmax(logits, o, history, mapping);
  std::vector<float> copy(logits.begin(), logits.end());
  history.Apply(copy, o, mapping);
  return KeyedDraw(copy, o, position, mapping);
}

// The filtered distribution of a penalized row (FromLogits on a penalized copy); neutral options take FromLogits as is.
inline Distribution PenalizedDistribution(std::span<const float> logits, const Options& o, const PenaltyHistory& history,
                                          std::span<const int> mapping = {}) {
  if (!o.Penalized()) return FromLogits(logits, o, mapping);
  if (!history.Active()) throw std::logic_error("penalized request without a penalty history");
  std::vector<float> copy(logits.begin(), logits.end());
  history.Apply(copy, o, mapping);
  return FromLogits(copy, o, mapping);
}

// Draft tokens that a draft chain counts while it proposes the next ones (a draft at depth k sees the drafts before
// it, as the verify row of depth k does). The destructor takes them out again. Does nothing for an inactive history.
class ProvisionalTokens {
 public:
  explicit ProvisionalTokens(PenaltyHistory& history) : history_(history) {}
  ProvisionalTokens(const ProvisionalTokens&) = delete;
  ProvisionalTokens& operator=(const ProvisionalTokens&) = delete;
  ~ProvisionalTokens() { for (const int token : added_) history_.Remove(token); }
  void Add(int token) {
    if (!history_.Active()) return;
    history_.Add(token);
    added_.push_back(token);
  }

 private:
  PenaltyHistory& history_;
  std::vector<int> added_;
};

// Match acceptance over the verify rows of one speculative step. target(row) gives the target's own draw at row
// `row`; while it runs, the history holds the drafts before that row, as a serial run would hold them (a row runs
// only when every draft before it equals the target's token). The history is the same again at the return; the
// caller adds the verified tokens it emits.
template <class Target>
std::vector<int> MatchAccept(std::span<const int> drafts, PenaltyHistory* history, Target&& target) {
  // Roll back provisional accepted drafts even if a later row throws (e.g. nonfinite logits on fallback).
  struct MatchedPrefix {
    PenaltyHistory* history;
    std::span<const int> drafts;
    size_t count = 0;
    ~MatchedPrefix() {
      if (history)
        for (size_t i = 0; i < count; ++i) history->Remove(drafts[i]);
    }
  } prefix{history && history->Active() ? history : nullptr, drafts};
  std::vector<int> verified;
  for (size_t row = 0;; ++row) {
    const int token = target(row);
    verified.push_back(token);
    if (row == drafts.size() || token != drafts[row]) break;
    if (prefix.history) {
      prefix.history->Add(token);
      ++prefix.count;
    }
  }
  return verified;
}

// For a checked device argmax, nonnegative penalties and repetition >= 1 can only lower competitors.
// The winner must be unaffected, including by earlier accepted drafts. Token 0 is also the device result
// for an all-masked row, which must still reach Draw and report an error.
inline bool PenaltiesKeepWinner(const Options& o, const PenaltyHistory& history, int token) {
  return token > 0 && o.temperature == 0 && o.presence_penalty >= 0 && o.frequency_penalty >= 0 &&
         o.repetition_penalty >= 1 && history.Active() && history.Count(token) == 0 &&
         (o.repetition_penalty == 1 || !history.InPrompt(token));
}

// Compact per-row candidate packet produced by the GPU top-k shortlist selector.
// Every finite logit >= cutoff is included (with all ties) whenever invalid == 0 and
// 1 <= count <= kShortlistCapacity. Non-increasing penalties (presence >= 0, frequency >= 0,
// repetition >= 1) can only decrease omitted logits, so when the k-th penalized candidate is
// >= cutoff, no omitted token can enter top-k or tie with the k-th candidate.
inline constexpr int kShortlistCapacity = 1024;
inline constexpr int kShortlistMaxRows = 32;

struct ShortlistRowSpecs {
  uint8_t k[kShortlistMaxRows]{};     // 0: skip row (greedy or ineligible)
  float margin[kShortlistMaxRows]{};  // nonnegative penalty margin subtracted from k-th shard maximum
};

struct ShortlistPacket {
  int count;
  int invalid;
  float cutoff;
  int pad;
  struct Item { int token; float value; } items[kShortlistCapacity];
};
using ShortlistPackets = std::span<const ShortlistPacket>;

inline bool CanPenaltyShortlist(const Options& o) {
  return o.temperature > 0 && o.top_k > 0 && o.top_k <= kShortlistMaxK &&
         o.presence_penalty >= 0 && o.frequency_penalty >= 0 && o.repetition_penalty >= 1;
}

// Proposed GPU cutoff margin for non-increasing penalties. For pure presence_penalty
// (frequency == 0, repetition == 1), float(presence_penalty) guarantees 100% certification
// whenever count <= kShortlistCapacity. For frequency or repetition penalties, a bounded margin
// covers typical drops while the host certificate remains exact with 1-row fallback.
inline float PenaltyShortlistMargin(const Options& o) {
  if (!CanPenaltyShortlist(o)) return 0.f;
  float m = float(o.presence_penalty);
  if (o.frequency_penalty > 0) m += float(o.frequency_penalty) * 2.f;
  if (o.repetition_penalty > 1) m += 2.f;
  return std::min(4.f, m);
}

inline void FillShortlistRowSpec(ShortlistRowSpecs& specs, int row, const Options& active,
                                 const std::optional<Options>& output, bool may_switch_phase) {
  if (row < 0 || row >= kShortlistMaxRows) return;
  uint8_t k = 0;
  float margin = 0.f;
  if (CanPenaltyShortlist(active)) {
    k = uint8_t(active.top_k);
    margin = PenaltyShortlistMargin(active);
  }
  if (may_switch_phase && output && CanPenaltyShortlist(*output)) {
    k = std::max(k, uint8_t(output->top_k));
    margin = std::max(margin, PenaltyShortlistMargin(*output));
  }
  specs.k[row] = k;
  specs.margin[row] = margin;
}

// Certify and build the exact filtered distribution from one GPU shortlist packet.
// Returns std::nullopt when invalid, overflowed, ineligible, or uncertified (caller falls back to 1-row copy).
inline std::optional<Distribution> VerifyShortlistPacket(const ShortlistPacket& p, const Options& o,
                                                         const PenaltyHistory& history) {
  if (!CanPenaltyShortlist(o) || p.invalid || p.count < 1 || p.count > kShortlistCapacity || std::isnan(p.cutoff))
    return std::nullopt;
  if (const std::string error = o.Error(std::numeric_limits<int>::max()); !error.empty())
    throw std::invalid_argument(error);
  if (o.Penalized() && !history.Active()) throw std::logic_error("penalized request without a penalty history");
  const bool penalized = o.Penalized();
  std::vector<Candidate> candidates;
  candidates.reserve(size_t(p.count));
  for (int i = 0; i < p.count; ++i) {
    const int id = p.items[i].token;
    const float raw = p.items[i].value;
    if (id < 0 || !std::isfinite(raw)) return std::nullopt;
    const float adjusted = penalized && history.Listed(id) ? history.Penalize(raw, id, o) : raw;
    candidates.push_back({id, adjusted});
  }
  const size_t keep = std::min(size_t(o.top_k), candidates.size());
  if (p.cutoff != -std::numeric_limits<float>::infinity() && candidates.size() < size_t(o.top_k))
    return std::nullopt;
  std::partial_sort(candidates.begin(), candidates.begin() + ptrdiff_t(keep), candidates.end(), Higher);
  candidates.resize(keep);
  // Every omitted finite logit is strictly below p.cutoff (including under GPU FTZ because
  // p.cutoff is never subnormal) and non-increasing penalties cannot raise it.
  if (p.cutoff != -std::numeric_limits<float>::infinity() && !(candidates.back().value >= p.cutoff))
    return std::nullopt;
  return FromCandidates(std::move(candidates), o, true);
}

// Exact top-2 raw logit margin from a certified shortlist packet (GPU enforces k_eff >= 2).
inline float ShortlistRawMargin(const ShortlistPacket& p) {
  float best = -std::numeric_limits<float>::infinity();
  float second = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < p.count; ++i) {
    const float v = p.items[i].value;
    if (!std::isfinite(v)) continue;
    if (v > best) { second = best; best = v; }
    else if (v > second) second = v;
  }
  return best - second;
}

// Phase-aware match acceptance for unconstrained speculative verification. Draws row r with ActiveSampling and
// flips `thinking` to false immediately after accepting `think_end_id`, so row r + 1 in the same span draws with
// `*output`. Lazily calls `copy_row(row)` only when a span enters a HostDraw() phase without pre-copied `logits`
// or when a compact shortlist packet does not certify row r.
template <class CopyRow>
std::vector<int> MatchAcceptPhased(std::span<const int> drafts, std::span<const int> greedy,
                                   const Options& base, const std::optional<Options>& output,
                                   int think_end_id, bool in_thinking, uint64_t next,
                                   std::span<const float> logits, size_t vocab,
                                   CopyRow&& copy_row, PenaltyHistory* history, bool checked_argmax = false,
                                   ShortlistPackets packets = {}) {
  static const PenaltyHistory kInactive;
  const PenaltyHistory& hist = history ? *history : kInactive;
  bool thinking = in_thinking;
  return MatchAccept(drafts, history, [&](size_t row) {
    const Options& active = ActiveSampling(base, output, thinking);
    int token;
    if (!active.HostDraw() || (checked_argmax && PenaltiesKeepWinner(active, hist, greedy[row]))) {
      token = greedy[row];
    } else if (logits.size() >= (row + 1) * vocab) {
      token = Draw(logits.subspan(row * vocab, vocab), active, hist, next + uint64_t(row));
    } else if (row < packets.size()) {
      if (auto dist = VerifyShortlistPacket(packets[row], active, hist))
        token = dist->KeyedSample(active.seed, next + uint64_t(row));
      else
        token = Draw(copy_row(int(row)), active, hist, next + uint64_t(row));
    } else {
      const auto row_logits = copy_row(int(row));
      token = Draw(row_logits, active, hist, next + uint64_t(row));
    }
    if (thinking && think_end_id >= 0 && token == think_end_id) thinking = false;
    return token;
  });
}

}  // namespace crucible::sampling
