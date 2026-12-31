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
#include "dflash_accept.h"
#include <algorithm>
#include <array>
#include <bit>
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
      : count_(size_t(vocabulary), 0), flags_(size_t(vocabulary), 0), listed_bits_((size_t(vocabulary) + 63) / 64, 0) {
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
    seq_.push_back(token);
    dry_cache_valid_ = false;
  }
  // Undoes one Add: a draft row that the verify step did not keep.
  void Remove(int token) {
    if (count_[size_t(Checked(token))] == 0) throw std::invalid_argument("penalty history has no such output token");
    --count_[size_t(token)];
    if (!seq_.empty() && seq_.back() == token) {
      seq_.pop_back();
    } else {
      for (size_t i = seq_.size(); i > 0; --i) {
        if (seq_[i - 1] == token) {
          seq_.erase(seq_.begin() + ptrdiff_t(i - 1));
          break;
        }
      }
    }
    dry_cache_valid_ = false;
  }
  // The two steps of a request that goes on with a longer prompt (its old prompt and output, then `suffix`, all of them
  // prompt now). Prepare checks the new tokens and takes the memory, and it changes no value. ExtendPrompt then cannot
  // fail. The result equals a new history of all the IDs: the listed order is the first-seen order in both.
  void PrepareExtend(std::span<const int> suffix) {
    for (const int token : suffix) Checked(token);
    listed_.reserve(std::min(listed_.size() + suffix.size(), count_.size()));
  }
  void ExtendPrompt(std::span<const int> suffix) noexcept {
    for (const int token : seq_) {
      flags_[size_t(token)] |= kPrompt;
      count_[size_t(token)] = 0;
    }
    seq_.clear();
    for (const int token : suffix) Mark(token, kPrompt);
    dry_cache_valid_ = false;
  }
  int Count(int token) const { return count_[size_t(Checked(token))]; }
  bool InPrompt(int token) const { return flags_[size_t(Checked(token))] & kPrompt; }
  std::span<const int> ListedTokens() const { return listed_; }
  // True for a token that the prompt or the output ever held; any other token keeps its logit.
  bool Listed(int token) const {
    return token >= 0 && size_t(token) < flags_.size() && (flags_[size_t(token)] & kListed);
  }
  float DryPenalty(int token, const Options& o) const {
    if (!o.DryActive() || !Active()) return 0.f;
    EnsureDryCache(o);
    for (const auto& [id, pen] : dry_penalties_)
      if (id == token) return pen;
    return 0.f;
  }
  bool DryMatched(int token, const Options& o) const { return DryPenalty(token, o) > 0.f; }
  float DryMaxPenalty(const Options& o, std::span<const int> extra = {}) const {
    if (!o.DryActive() || !Active()) return 0.f;
    if (extra.empty()) {
      EnsureDryCache(o);
      return dry_max_;
    }
    std::vector<std::pair<int, float>> tmp;
    return ComputeDryMatches(o, extra, tmp);
  }
  // Heads without a full-row fallback must check the entire verify span before launch.
  // The anchor is already in history. Include the bonus row after the last possible match.
  bool GreedySpan(const Options& o, std::span<const int> drafts = {}) const {
    if (!o.GreedyProposal()) return false;
    if (!o.DryActive()) return true;
    if (!Active()) return false;
    for (size_t row = 0; row <= drafts.size(); ++row)
      if (DryMaxPenalty(o, drafts.first(row)) > 0.f) return false;
    return true;
  }
  // A screened winner need not be the full head's winner. Rebuild the row on any DRY match.
  // ID zero can also denote an all-masked row, which Draw must reject.
  bool DryKeepsGreedy(const Options& o, int id) const {
    return id > 0 && o.DryActive() && GreedySpan(o);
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
    if (o.DryActive()) logit -= DryPenalty(token, o);
    constexpr float kMax = std::numeric_limits<float>::max();
    return std::isnan(logit) ? raw : std::clamp(logit, -kMax, kMax);  // NaN only from NaN options, which Error refuses
  }
  // Penalizes a logits row in place. mapping: the row's token for each index (a draft head subset); empty is the
  // identity.
  void Apply(std::span<float> logits, const Options& o, std::span<const int> mapping = {}) const {
    ForEachPenalized(logits, o, mapping, [&](size_t i, float value) { logits[i] = value; });
  }
  // The values that Apply would store, in index order, for a LogitRow over the unchanged row. The same errors as Apply.
  std::vector<LogitPatch> Patches(std::span<const float> logits, const Options& o,
                                  std::span<const int> mapping = {}) const {
    std::vector<LogitPatch> patches;
    if (mapping.empty()) patches.reserve(o.BasePenalized() ? listed_.size() : 0);
    ForEachPenalized(logits, o, mapping, [&](size_t i, float value) { patches.push_back({uint32_t(i), value}); });
    // Only an unmapped row with DRY alone comes in another order (few tokens).
    const auto by_index = [](const LogitPatch& a, const LogitPatch& b) { return a.index < b.index; };
    if (!std::is_sorted(patches.begin(), patches.end(), by_index)) std::sort(patches.begin(), patches.end(), by_index);
    return patches;
  }

 private:
  static constexpr uint8_t kPrompt = 1, kListed = 2;
  // Calls store(index, penalized value) once for each index that a penalty can change.
  template <class Store>
  void ForEachPenalized(std::span<const float> logits, const Options& o, std::span<const int> mapping,
                        Store&& store) const {
    if (!o.BasePenalized() && o.DryActive()) {
      EnsureDryCache(o);
      if (!mapping.empty() && mapping.size() != logits.size())
        throw std::invalid_argument("empty logits or mismatched token mapping");
      if (dry_penalties_.empty()) return;
      if (mapping.empty()) {
        for (const auto& [token, pen] : dry_penalties_) {
          if (size_t(token) >= logits.size()) throw std::invalid_argument("penalty token is outside the logits row");
          const float x = logits[size_t(token)];
          if (!std::isfinite(x)) continue;
          constexpr float kMax = std::numeric_limits<float>::max();
          const float v = x - pen;
          store(size_t(token), std::isnan(v) ? x : std::clamp(v, -kMax, kMax));
        }
        return;
      }
      for (size_t i = 0; i < logits.size(); ++i) {
        const float pen = DryPenalty(mapping[i], o);
        if (pen == 0.f || !std::isfinite(logits[i])) continue;
        constexpr float kMax = std::numeric_limits<float>::max();
        const float v = logits[i] - pen;
        store(i, std::isnan(v) ? logits[i] : std::clamp(v, -kMax, kMax));
      }
      return;
    }
    if (mapping.empty()) {
      // The bitmap gives the listed tokens in index order without a sort.
      for (size_t word = 0; word < listed_bits_.size(); ++word)
        for (uint64_t bits = listed_bits_[word]; bits; bits &= bits - 1) {
          const size_t token = word * 64 + size_t(std::countr_zero(bits));
          if (token >= logits.size()) throw std::invalid_argument("penalty token is outside the logits row");
          store(token, Penalize(logits[token], int(token), o));
        }
      return;
    }
    if (mapping.size() != logits.size()) throw std::invalid_argument("empty logits or mismatched token mapping");
    for (size_t i = 0; i < logits.size(); ++i)
      if (Listed(mapping[i])) store(i, Penalize(logits[i], mapping[i], o));
  }
  static float ComputeDryValue(int match_len, const Options& o) {
    if (match_len < o.dry_allowed_length || !o.DryActive() || o.dry_penalty_cap <= 0) return 0.f;
    const double raw = o.dry_multiplier * std::pow(o.dry_base, double(match_len - o.dry_allowed_length));
    const double clamped = std::min(o.dry_penalty_cap, raw);
    return !std::isfinite(clamped) ? float(o.dry_penalty_cap) : float(std::max(0.0, clamped));
  }
  static int DryCapLength(const Options& o) {
    if (!o.DryActive() || o.dry_penalty_cap <= 0 || o.dry_range <= 0) return 0;
    if (o.dry_multiplier >= o.dry_penalty_cap || o.dry_base <= 1.0) return o.dry_allowed_length;
    const double steps = std::ceil(std::log(o.dry_penalty_cap / o.dry_multiplier) / std::log(o.dry_base));
    const int cap_len = o.dry_allowed_length + int(std::min<double>(double(o.dry_range), std::max(0.0, steps) + 1.0));
    return std::min(cap_len, o.dry_range);
  }
  float ComputeDryMatches(const Options& o, std::span<const int> extra,
                          std::vector<std::pair<int, float>>& out) const {
    out.clear();
    const size_t n = seq_.size() + extra.size();
    if (!o.DryActive() || o.dry_penalty_cap <= 0 || o.dry_allowed_length < 1 || o.dry_range <= o.dry_allowed_length)
      return 0.f;
    // Options::Error() refuses these values on the wire. A direct caller can skip that check.
    if (o.dry_min_matches < 1 || o.dry_min_matches > kDryMaxMatches) return 0.f;
    const size_t al = size_t(o.dry_allowed_length);
    const size_t range = size_t(o.dry_range);
    if (std::min(n, range) < al + size_t(o.dry_min_matches)) return 0.f;
    const size_t window_start = n > range ? n - range : 0;
    const size_t first_j = window_start + al - 1;
    size_t cap_len = 0;
    const auto at = [&](size_t idx) -> int { return idx < seq_.size() ? seq_[idx] : extra[idx - seq_.size()]; };
    if (o.dry_min_distinct > 1) {
      // Stop at the diversity threshold without allocating a set on every token.
      int distinct = 0;
      for (size_t i = n - al; i < n; ++i) {
        size_t j = n - al;
        while (j < i && at(j) != at(i)) ++j;
        if (j == i && ++distinct == o.dry_min_distinct) break;
      }
      if (distinct < o.dry_min_distinct) return 0.f;
    }
    const int last_tok = at(n - 1);
    const int al_tok = at(n - al);
    // The longest matches of each continuation, longest first.
    struct Continuation { int token; std::array<int, kDryMaxMatches> length; };
    std::vector<Continuation> seen;
    for (size_t j = first_j; j + 1 < n; ++j) {
      if (at(j) != last_tok) continue;
      if (al > 1 && at(j - al + 1) != al_tok) continue;
      if (!cap_len) cap_len = size_t(DryCapLength(o));
      const size_t max_k = std::min(cap_len, j - window_start + 1);
      size_t k = 1;
      while (k < max_k && at(j - k) == at(n - 1 - k)) ++k;
      if (k < al) continue;
      const int cont = at(j + 1);
      auto it = std::find_if(seen.begin(), seen.end(), [&](const auto& c) { return c.token == cont; });
      if (it == seen.end()) it = seen.insert(it, {cont, {}});
      int length = int(k);
      for (int& kept : it->length)
        if (length > kept) std::swap(length, kept);
    }
    float max_pen = 0.f;
    for (const auto& c : seen) {
      const float pen = ComputeDryValue(c.length[size_t(o.dry_min_matches - 1)], o);
      if (pen <= 0.f) continue;
      max_pen = std::max(max_pen, pen);
      out.emplace_back(c.token, pen);
    }
    return max_pen;
  }
  void EnsureDryCache(const Options& o) const {
    if (dry_cache_valid_ && dry_c_mult_ == o.dry_multiplier && dry_c_base_ == o.dry_base &&
        dry_c_al_ == o.dry_allowed_length && dry_c_range_ == o.dry_range && dry_c_cap_ == o.dry_penalty_cap &&
        dry_c_matches_ == o.dry_min_matches && dry_c_distinct_ == o.dry_min_distinct)
      return;
    dry_max_ = ComputeDryMatches(o, {}, dry_penalties_);
    dry_c_mult_ = o.dry_multiplier;
    dry_c_base_ = o.dry_base;
    dry_c_al_ = o.dry_allowed_length;
    dry_c_range_ = o.dry_range;
    dry_c_cap_ = o.dry_penalty_cap;
    dry_c_matches_ = o.dry_min_matches;
    dry_c_distinct_ = o.dry_min_distinct;
    dry_cache_valid_ = true;
  }
  int Checked(int token) const {
    if (token < 0 || size_t(token) >= count_.size()) throw std::invalid_argument("penalty token is outside the vocabulary");
    return token;
  }
  void Mark(int token, uint8_t flag) {
    if (!(flags_[size_t(token)] & kListed)) {
      flags_[size_t(token)] |= kListed;
      listed_bits_[size_t(token) / 64] |= uint64_t(1) << (token % 64);
      listed_.push_back(token);
    }
    flags_[size_t(token)] |= flag;
  }
  std::vector<int32_t> count_;
  std::vector<uint8_t> flags_;
  std::vector<uint64_t> listed_bits_;  // the kListed flags as a bitmap
  std::vector<int> listed_;  // the listed tokens, in first-seen order
  std::vector<int> seq_;     // generated output sequence for exact DRY suffix matching & LIFO rollback
  mutable std::vector<std::pair<int, float>> dry_penalties_;
  mutable float dry_max_ = 0.f;
  mutable double dry_c_mult_ = 0.0, dry_c_base_ = 0.0, dry_c_cap_ = 0.0;
  mutable int dry_c_al_ = 0, dry_c_range_ = 0, dry_c_matches_ = 0, dry_c_distinct_ = 0;
  mutable bool dry_cache_valid_ = false;
};

// The history of a request: inactive (no memory) for neutral options.
inline PenaltyHistory RequestPenalties(std::span<const int> ids, const Options& o, int vocabulary) {
  if (!o.Penalized()) return {};
  const size_t prompt = o.penalty_prompt < 0 ? ids.size() : size_t(o.penalty_prompt);
  return PenaltyHistory(ids, prompt, vocabulary);
}

// A penalty in any later phase also counts tokens emitted before the switch.
inline PenaltyHistory RequestPenalties(std::span<const int> ids, const Options& base,
                                       const Phases& phases, int vocabulary) {
  if (!phases.Penalized(base)) return {};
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
// exponential noise. If the noise hash starts with b ones, -log(U) >= 1-U >= 2^(-b-1).
// A gap above (5+b)*T then gives a rate below exp(-5-b) * 2^(b+1) < 1/74, half of
// that minimum. The token cannot win, and it cannot come close to the winner.
inline std::optional<int> SparseRace(const LogitRow& row, const Options& o, uint64_t pos,
                                     std::span<const int> mapping, double peak) {
  const double cold = peak - 48 * o.temperature;  // 37 exp(-48) < 2^-53
  const RowNoise noise(o.seed, pos);
  int winner = -1;
  double best = 0, second = 0;
  for (LogitRuns runs(row); runs.Next();) {
    const size_t first = runs.First();
    const std::span<const float> values = runs.Values();
    for (size_t j = 0; j < values.size(); ++j) {
      const double x = values[j];
      if (x < cold) continue;
      const int token = mapping.empty() ? int(first + j) : mapping[first + j];
      const uint64_t hash = noise.Hash(token);
      if (peak - x > (5 + std::countl_zero(~hash | 0x800)) * o.temperature) continue;
      const double u = RowNoise::Uniform(hash);
      const double w = std::exp((x - peak) / o.temperature);
      if (w < o.min_p) continue;
      const double rate = w / -std::log(u);
      if (rate > best) {
        second = best;
        best = rate;
        winner = token;
      } else second = std::max(second, rate);
    }
  }
  // The reference divides by a common sum in [1,n] before dividing by the noise.
  // Only normal doubles can contend (w >= 2^-53/37). Replay close races including
  // ties to retain both rounded divisions and the reference's lower-ID tie rule.
  if (second >= best * (1 - 0x1p-40)) return std::nullopt;
  return winner;
}
inline std::optional<int> SparseRace(std::span<const float> logits, const Options& o, uint64_t pos,
                                     std::span<const int> mapping, double peak) {
  return SparseRace(LogitRow(logits), o, pos, mapping, peak);
}

// The same prefix must cross both mass bounds. Within that prefix all weights
// exceed the largest omitted weight. Thus sorting the full vocabulary cannot
// change the selected set, including the lower-ID tie break at the boundary.
inline std::optional<Distribution> CertifiedDistribution(std::vector<Candidate> high, double lo, double hi,
                                                         const Options& o, double omitted_bound) {
  if (high.empty() || !(lo > 0 && lo <= hi && std::isfinite(hi)) || !(omitted_bound >= 0)) return std::nullopt;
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
  return Distribution(std::move(ids), std::move(weights));
}

inline std::optional<int> CertifiedNucleus(std::vector<Candidate> high, double lo, double hi,
                                           const Options& o, uint64_t pos, double omitted_bound) {
  if (auto dist = CertifiedDistribution(std::move(high), lo, hi, o, omitted_bound))
    return dist->KeyedSample(o.seed, pos);
  return std::nullopt;
}

// The full softmax sum of a row, and its weights from kNucleusCutoff up.
struct NucleusMass { std::vector<Candidate> high; double sum = 0; };
inline constexpr double kNucleusCutoff = 1e-5;

// Add exp(gap / temperature) of each value to the mass, in input order. With kSkip, leave out the gaps below lowest.
// Out of line: each loop then gets its own registers, so the one without a test is as fast as a plain softmax.
template <bool kSkip>
[[gnu::noinline]] void AddWeights(std::span<const float> values, size_t first, std::span<const int> mapping, double peak,
                                  double temperature, double lowest, NucleusMass& mass) {
  double sum = mass.sum;
  for (size_t i = 0; i < values.size(); ++i) {
    const double gap = double(values[i]) - peak;
    if (kSkip && gap < lowest) continue;
    const double w = std::exp(gap / temperature);
    sum += w;
    if (w >= kNucleusCutoff) mass.high.push_back({mapping.empty() ? int(first + i) : mapping[first + i], w});
  }
  mass.sum = sum;
}

// Preserve the full softmax sum in input order. Some weights cannot change a bit of that sum, so they need no exp:
//   - below -kExpUnderflow the weight exp(z) is +0.0;
//   - below log(sum) - 38 the weight is under exp(-38) < 0.57 * 2^-54 of the sum. That is less than half an ulp,
//     and the addition rounds back to the sum. The sum only grows, so an earlier bound stays valid. This needs a sum
//     from kSmallestSum up: weights at the bound are then normal doubles. A subnormal exp can round up to half an ulp
//     of a tiny sum.
// Such a weight is also far below the cutoff: the sum is at most 2^31. Both bounds leave room for the rounding of
// the product with the temperature.
inline NucleusMass GatherNucleus(const LogitRow& row, const Options& o, std::span<const int> mapping, double peak) {
  constexpr double kAbsorbed = 38;
  constexpr double kSmallestSum = 0x1p-960;
  constexpr size_t kBlock = 1024;  // values between two updates of the bound
  constexpr size_t kProbe = 32;    // distance of the values that choose the loop
  NucleusMass mass;
  for (LogitRuns runs(row); runs.Next();) {
    for (size_t j = 0; j < runs.Values().size(); j += kBlock) {
      const auto values = runs.Values().subspan(j, std::min(kBlock, runs.Values().size() - j));
      const double bound = mass.sum >= kSmallestSum ? std::log(mass.sum) - kAbsorbed : -kExpUnderflow;
      const double lowest = bound * o.temperature;
      // The test costs a few percent where it skips almost nothing. The two loops give the same bits.
      size_t skips = 0;
      for (size_t i = 0; i < values.size(); i += kProbe) skips += double(values[i]) - peak < lowest;
      const auto add = skips * kProbe * 16 < values.size() ? AddWeights<false> : AddWeights<true>;
      add(values, runs.First() + j, mapping, peak, o.temperature, lowest, mass);
    }
  }
  return mass;
}

// Below the cutoff a token cannot enter the prefix if the retained weights already cross top_p. Otherwise replay.
inline std::optional<int> SparseNucleus(const LogitRow& row, const Options& o, uint64_t pos,
                                        std::span<const int> mapping, double peak) {
  NucleusMass mass = GatherNucleus(row, o, mapping, peak);
  return CertifiedNucleus(std::move(mass.high), mass.sum, mass.sum, o, pos, kNucleusCutoff);
}

// Raises peak to the largest value. False when a value is NaN or +Inf. The lanes let compilers vectorize the scan.
inline bool RaisePeak(std::span<const float> values, float& peak) {
  constexpr size_t kLanes = 16;
  constexpr float kInfinity = std::numeric_limits<float>::infinity();
  float high[kLanes];
  std::fill(high, high + kLanes, peak);
  unsigned invalid = 0;
  size_t i = 0;
  for (; i + kLanes <= values.size(); i += kLanes)
    for (size_t lane = 0; lane < kLanes; ++lane) {
      const float x = values[i + lane];
      invalid |= !(x < kInfinity);
      high[lane] = high[lane] < x ? x : high[lane];
    }
  for (; i < values.size(); ++i) {
    invalid |= !(values[i] < kInfinity);
    high[0] = std::max(high[0], values[i]);
  }
  peak = *std::max_element(high, high + kLanes);
  return !invalid;
}

inline std::optional<int> TrySparseDraw(const LogitRow& logits, const Options& o, uint64_t pos,
                                        std::span<const int> mapping) {
  if (o.temperature <= 0 || o.top_k != 0 || logits.size() < 1024 || logits.size() > size_t(INT32_MAX) ||
      !o.Error(std::numeric_limits<int>::max()).empty() || !SparseMapping(mapping, logits.size()))
    return std::nullopt;
  float peak = -std::numeric_limits<float>::infinity();
  for (LogitRuns runs(logits); runs.Next();)
    if (!RaisePeak(runs.Values(), peak)) return std::nullopt;
  if (!std::isfinite(peak)) return std::nullopt;
  return o.top_p == 1 ? SparseRace(logits, o, pos, mapping, peak) : SparseNucleus(logits, o, pos, mapping, peak);
}

inline std::optional<int> TrySparseDraw(std::span<const float> logits, const Options& o, uint64_t pos,
                                        std::span<const int> mapping) {
  return TrySparseDraw(LogitRow(logits), o, pos, mapping);
}

inline int KeyedDraw(const LogitRow& logits, const Options& o, uint64_t pos, std::span<const int> mapping) {
  if (auto token = TrySparseDraw(logits, o, pos, mapping)) return *token;
  return FromLogits(logits, o, mapping).KeyedSample(o.seed, pos);
}
inline int KeyedDraw(std::span<const float> logits, const Options& o, uint64_t pos, std::span<const int> mapping) {
  return KeyedDraw(LogitRow(logits), o, pos, mapping);
}

// Penalties apply before filtering for the target and the draft.
inline int Draw(std::span<const float> logits, const Options& o, const PenaltyHistory& history, uint64_t position,
                std::span<const int> mapping = {}) {
  if (!o.Penalized()) return KeyedDraw(logits, o, position, mapping);
  if (!history.Active()) throw std::logic_error("penalized request without a penalty history");
  if (o.temperature == 0) return PenalizedArgmax(logits, o, history, mapping);
  const std::vector<LogitPatch> patches = history.Patches(logits, o, mapping);
  return KeyedDraw(LogitRow(logits, patches), o, position, mapping);
}

// A screened head can legitimately pick zero even if a different block holds the full maximum.
// The native head also returns zero for an all-masked row. Validate the row before keeping zero.
inline int DrawAfterScreen(std::span<const float> logits, const Options& o, const PenaltyHistory& history,
                           uint64_t position, int greedy) {
  const int token = Draw(logits, o, history, position);
  if (greedy == 0 && o.DryActive() && history.GreedySpan(o) && std::isfinite(logits.front())) return 0;
  return token;
}

// The filtered distribution of a penalized row (FromLogits on the penalized values); neutral options take FromLogits as is.
inline Distribution PenalizedDistribution(std::span<const float> logits, const Options& o, const PenaltyHistory& history,
                                          std::span<const int> mapping = {}) {
  if (!o.Penalized()) return FromLogits(logits, o, mapping);
  if (!history.Active()) throw std::logic_error("penalized request without a penalty history");
  const std::vector<LogitPatch> patches = history.Patches(logits, o, mapping);
  return FromLogits(LogitRow(logits, patches), o, mapping);
}

// Draft tokens that a draft chain counts while it proposes the next ones (a draft at depth k sees the drafts before
// it, as the verify row of depth k does). The destructor takes them out again. Does nothing for an inactive history.
class ProvisionalTokens {
 public:
  explicit ProvisionalTokens(PenaltyHistory& history) : history_(history) {}
  ProvisionalTokens(const ProvisionalTokens&) = delete;
  ProvisionalTokens& operator=(const ProvisionalTokens&) = delete;
  ~ProvisionalTokens() {
    // Undo in reverse (LIFO) order so DRY output sequence rollback stays exact and O(1).
    for (size_t i = added_.size(); i > 0; --i) history_.Remove(added_[i - 1]);
  }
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
        for (size_t i = count; i > 0; --i) history->Remove(drafts[i - 1]);
    }
  } prefix{history && history->Active() ? history : nullptr, drafts};
  std::vector<int> verified;
  dflash::Walk(dflash::Linear{drafts}, [&](int row, int) { return target(size_t(row)); },
               [&](int token, bool matched) {
    verified.push_back(token);
    if (matched && prefix.history) {
      prefix.history->Add(token);
      ++prefix.count;
    }
    return false;
  });
  return verified;
}

// For a checked device argmax, nonnegative penalties and repetition >= 1 can only lower competitors.
// The winner must be unaffected, including by earlier accepted drafts. Token 0 is also the device result
// for an all-masked row, which must still reach Draw and report an error.
inline bool PenaltiesKeepWinner(const Options& o, const PenaltyHistory& history, int token) {
  if (!(token > 0 && o.temperature == 0 && o.presence_penalty >= 0 && o.frequency_penalty >= 0 &&
        o.repetition_penalty >= 1 && o.dry_multiplier >= 0 && history.Active()))
    return false;
  if (o.DryActive() && history.DryMatched(token, o)) return false;
  if (!o.BasePenalized()) return true;
  return history.Count(token) == 0 && (o.repetition_penalty == 1 || !history.InPrompt(token));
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

// Confidence uses the raw logit, not the penalized value or normalized weight.
// The same packet layout covers full and sparsely rescored target heads.
inline std::optional<float> ChosenLogit(const ShortlistPacket& packet, int chosen) {
  if (packet.invalid || packet.count > kShortlistCapacity) return std::nullopt;
  for (int i = 0; i < packet.count; ++i)
    if (packet.items[i].token == chosen) return packet.items[i].value;
  return std::nullopt;
}

inline bool CanPenaltyShortlist(const Options& o) {
  return o.temperature > 0 && o.top_k > 0 && o.top_k <= kShortlistMaxK &&
         o.presence_penalty >= 0 && o.frequency_penalty >= 0 && o.repetition_penalty >= 1 &&
         o.dry_multiplier >= 0;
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
  m = std::min(4.f, m);
  if (o.DryActive()) m += float(o.dry_penalty_cap);
  return m;
}

// History-aware cutoff margin: adds 0.0f for DRY on non-repeating steps, or the exact max active
// DRY penalty (including provisional draft tokens in `extra`) on repeating rescue steps.
inline float PenaltyShortlistMargin(const Options& o, const PenaltyHistory& history,
                                    std::span<const int> extra = {}) {
  if (!CanPenaltyShortlist(o)) return 0.f;
  float m = float(o.presence_penalty);
  if (o.frequency_penalty > 0) m += float(o.frequency_penalty) * 2.f;
  if (o.repetition_penalty > 1) m += 2.f;
  m = std::min(4.f, m);
  if (o.DryActive() && history.Active()) m += history.DryMaxPenalty(o, extra);
  return m;
}

inline void FillShortlistRowSpec(ShortlistRowSpecs& specs, int row, const Options& active,
                                 const std::optional<Options>& output, bool may_switch_phase,
                                 const PenaltyHistory* history = nullptr, std::span<const int> extra = {}) {
  if (row < 0 || row >= kShortlistMaxRows) return;
  uint8_t k = 0;
  float margin = 0.f;
  const auto margin_of = [&](const Options& o) {
    return history ? PenaltyShortlistMargin(o, *history, extra) : PenaltyShortlistMargin(o);
  };
  if (CanPenaltyShortlist(active)) {
    k = uint8_t(active.top_k);
    margin = margin_of(active);
  }
  if (may_switch_phase && output && CanPenaltyShortlist(*output)) {
    k = std::max(k, uint8_t(output->top_k));
    margin = std::max(margin, margin_of(*output));
  }
  specs.k[row] = k;
  specs.margin[row] = margin;
}

inline void FillPhaseShortlist(ShortlistRowSpecs& specs, int row, const Options& base,
                              const Phases& phases, Phase phase,
                              const PenaltyHistory* history = nullptr, std::span<const int> extra = {}) {
  if (row < 0 || row >= kShortlistMaxRows) return;
  specs.k[row] = 0;
  specs.margin[row] = 0;
  phases.Reachable(base, phase, [&](const Options& o) {
    if (!CanPenaltyShortlist(o)) return;
    specs.k[row] = std::max(specs.k[row], uint8_t(o.top_k));
    const float m = history ? PenaltyShortlistMargin(o, *history, extra) : PenaltyShortlistMargin(o);
    specs.margin[row] = std::max(specs.margin[row], m);
  });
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

// Use a provisional cursor and history. Copy a row only when a new phase needs logits or the packet fails.
template <class CopyRow>
std::vector<int> MatchAcceptPhased(std::span<const int> drafts, std::span<const int> greedy,
                                   const Options& base, const Phases& phases, Phase phase, uint64_t next,
                                   std::span<const float> logits, size_t vocab,
                                   CopyRow&& copy_row, PenaltyHistory* history, bool checked_argmax = false,
                                   ShortlistPackets packets = {}) {
  static const PenaltyHistory kInactive;
  const PenaltyHistory& hist = history ? *history : kInactive;
  return MatchAccept(drafts, history, [&](size_t row) {
    const Options& active = phases.Active(base, phase);
    const int device_id = checked_argmax ? greedy[row] : -1;
    const auto draw = [&](std::span<const float> values) {
      return DrawAfterScreen(values, active, hist, next + uint64_t(row), device_id);
    };
    const bool certified = active.BasePenalized() ? PenaltiesKeepWinner(active, hist, device_id)
                                                   : hist.DryKeepsGreedy(active, device_id);
    int token;
    if (!active.HostDraw() || certified) {
      token = greedy[row];
    } else if (logits.size() >= (row + 1) * vocab) {
      token = draw(logits.subspan(row * vocab, vocab));
    } else if (row < packets.size()) {
      if (auto dist = VerifyShortlistPacket(packets[row], active, hist))
        token = dist->KeyedSample(active.seed, next + uint64_t(row));
      else
        token = draw(copy_row(int(row)));
    } else {
      token = draw(copy_row(int(row)));
    }
    phase = phases.Next(phase, token);
    return token;
  });
}

}  // namespace crucible::sampling
