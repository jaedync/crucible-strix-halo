#pragma once

#include "../layers/keyed_noise.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::sampling {

inline constexpr int kDryMaxMatches = 4;

struct Options {
  double temperature = 0;
  int top_k = 0;
  double top_p = 1, min_p = 0;
  uint64_t seed = 0;
  // Penalties (sampling_penalty.h). The neutral values (0, 0, 1) leave every path as it
  // was: no logits copy, the device's greedy IDs.
  double presence_penalty = 0, frequency_penalty = 0, repetition_penalty = 1;
  // The IDs of the request before this boundary are its prompt; the IDs after it are output of an earlier job of the
  // same request (a server continuation). -1: every ID is prompt.
  int penalty_prompt = -1;
  // Anti-cycle DRY penalty (sampling_penalty.h). Neutral dry_multiplier == 0 leaves every path unchanged.
  double dry_multiplier = 0;
  double dry_base = 1.75;
  int dry_allowed_length = 8;
  int dry_range = 1024;
  double dry_penalty_cap = 12.0;
  // The same token must have followed the same context this many times before it gets a penalty.
  int dry_min_matches = 1;
  // The last dry_allowed_length tokens need this many different IDs. Number grids and padding have fewer.
  int dry_min_distinct = 1;

  bool operator==(const Options&) const = default;
  bool BasePenalized() const { return presence_penalty != 0 || frequency_penalty != 0 || repetition_penalty != 1; }
  bool DryActive() const { return dry_multiplier != 0; }
  bool Penalized() const { return BasePenalized() || DryActive(); }
  // A host draw is required unless the caller can certify the device result for this row.
  bool HostDraw() const { return temperature > 0 || Penalized(); }
  // A draft never commits a token. Its target must still check DRY at every accepted prefix.
  bool GreedyProposal() const { return temperature == 0 && !BasePenalized() && dry_multiplier >= 0; }

  std::string Error(int vocabulary) const {
    if (!std::isfinite(temperature) || temperature < 0) return "temperature must be finite and nonnegative";
    if (top_k < 0 || top_k > vocabulary) return "top_k must be in [0, vocabulary]";
    if (!std::isfinite(top_p) || top_p < 0 || top_p > 1) return "top_p must be in [0, 1]";
    if (!std::isfinite(min_p) || min_p < 0 || min_p > 1) return "min_p must be in [0, 1]";
    if (!(presence_penalty >= -2 && presence_penalty <= 2)) return "presence_penalty must be in [-2, 2]";
    if (!(frequency_penalty >= -2 && frequency_penalty <= 2)) return "frequency_penalty must be in [-2, 2]";
    // The floor 0.01 (review H1): a smaller value divides a logit past the float range (1e-50 is 0 as a float).
    if (!(repetition_penalty >= 0.01 && repetition_penalty <= 2)) return "repetition_penalty must be in [0.01, 2]";
    if (penalty_prompt < -1) return "penalty_prompt must be -1 or a prompt length";
    if (!std::isfinite(dry_multiplier) || dry_multiplier < 0 || dry_multiplier > 10)
      return "dry_multiplier must be in [0, 10]";
    if (!std::isfinite(dry_base) || dry_base < 1 || dry_base > 4) return "dry_base must be in [1, 4]";
    if (dry_allowed_length < 1 || dry_allowed_length > 64) return "dry_allowed_length must be in [1, 64]";
    if (dry_range < 0 || dry_range > 8192) return "dry_range must be in [0, 8192]";
    if (!std::isfinite(dry_penalty_cap) || dry_penalty_cap < 0 || dry_penalty_cap > 64)
      return "dry_penalty_cap must be in [0, 64]";
    if (dry_min_matches < 1 || dry_min_matches > kDryMaxMatches) return "dry_min_matches must be in [1, 4]";
    if (dry_min_distinct < 1 || dry_min_distinct > 64) return "dry_min_distinct must be in [1, 64]";
    return {};
  }
};

enum class Phase { Thinking, Output, ToolCall };

inline constexpr size_t kMaxToolDelimiterTokens = 16;

// Phase cursor for multi-token tool delimiter matching. Single-token phases keep match_len == 0.
struct PhaseState {
  Phase phase = Phase::Output;
  uint8_t match_len = 0;
  constexpr bool operator==(const PhaseState&) const = default;
};

// Requests share immutable settings. A speculative pass copies only the phase, never the committed cursor.
struct Phases {
  std::optional<Options> output_sampling, tool_sampling, thinking_sampling;
  int think_end_id = -1, tool_start_id = -1, tool_end_id = -1;
  std::vector<int> tool_start_ids, tool_end_ids;
  bool in_thinking = false, in_tool_call = false;
  int think_moe_top_k = 0, think_moe_end = -1;
  bool think_moe_alpha_norm = false;
  int tool_match_len = 0;
  int64_t think_moe_start = -1;
  // Rules of the family's reply parser. Without them, only think_end_id ends a thought and only the tool end ends a call.
  // 1: a tool start in an open thought ends the thought. 2: a thinking end in a call shows that it was a rehearsal.
  bool tool_start_closes_thinking = false, think_end_closes_tool = false;

  std::span<const int> ToolStartSeq() const {
    if (!tool_start_ids.empty()) return tool_start_ids;
    if (tool_start_id >= 0) return {&tool_start_id, 1};
    return {};
  }
  std::span<const int> ToolEndSeq() const {
    if (!tool_end_ids.empty()) return tool_end_ids;
    if (tool_end_id >= 0) return {&tool_end_id, 1};
    return {};
  }
  bool HasMultiTokenToolDelimiters() const { return !tool_start_ids.empty() || !tool_end_ids.empty(); }
  // The tool delimiter that can end this phase, or none.
  std::span<const int> NextDelimiter(Phase p) const {
    if (p == Phase::ToolCall) return ToolEndSeq();
    const bool opens = p == Phase::Thinking ? tool_start_closes_thinking : tool_sampling.has_value();
    return opens ? ToolStartSeq() : std::span<const int>{};
  }

  Phase Initial() const {
    return in_thinking ? Phase::Thinking : in_tool_call ? Phase::ToolCall : Phase::Output;
  }
  PhaseState InitialState() const { return {Initial(), static_cast<uint8_t>(tool_match_len)}; }
  // For single-token delimiters, which have no match to carry.
  Phase Next(Phase p, int token) const { return Step({p, 0}, token).phase; }
  // Allocation-free KMP advance over a short delimiter sequence (<= kMaxToolDelimiterTokens).
  static uint8_t AdvanceMatch(std::span<const int> pat, uint8_t matched, int token) {
    if (pat.empty()) return 0;
    if (matched == 0) return token == pat[0] ? 1 : 0;
    while (matched > 0 && (matched >= pat.size() || pat[matched] != token)) {
      uint8_t next = 0;
      for (uint8_t cand = static_cast<uint8_t>(matched - 1); cand > 0; --cand) {
        bool ok = true;
        for (uint8_t i = 0; i < cand; ++i) {
          if (pat[i] != pat[matched - cand + i]) { ok = false; break; }
        }
        if (ok) { next = cand; break; }
      }
      matched = next;
    }
    if (matched < pat.size() && pat[matched] == token) ++matched;
    return matched;
  }
  PhaseState Step(PhaseState s, int token) const {
    if (token < 0) return s;
    const bool in_tool = s.phase == Phase::ToolCall;
    if (token == think_end_id && (s.phase == Phase::Thinking || (in_tool && think_end_closes_tool)))
      return {Phase::Output, 0};
    const auto pat = NextDelimiter(s.phase);
    if (pat.empty()) return {s.phase, 0};
    const uint8_t m = AdvanceMatch(pat, s.match_len, token);
    if (m < pat.size()) return {s.phase, m};
    // Without tool settings, a call has the output settings.
    return {!in_tool && tool_sampling ? Phase::ToolCall : Phase::Output, 0};
  }
  const Options& Active(const Options& base, Phase p) const {
    if (p == Phase::Thinking && thinking_sampling) return *thinking_sampling;
    if (p == Phase::ToolCall && tool_sampling) return *tool_sampling;
    return p != Phase::Thinking && output_sampling ? *output_sampling : base;
  }
  bool HasSampling() const { return thinking_sampling || output_sampling || tool_sampling; }
  bool Penalized(const Options& base) const {
    return base.Penalized() || (thinking_sampling && thinking_sampling->Penalized()) ||
           (output_sampling && output_sampling->Penalized()) ||
           (tool_sampling && tool_sampling->Penalized());
  }
  template<class F> void Reachable(const Options& base, Phase p, F visit) const {
    if (p == Phase::Thinking) visit(thinking_sampling ? *thinking_sampling : base);
    if (output_sampling) visit(*output_sampling);
    else if (p != Phase::Thinking || thinking_sampling) visit(base);
    if (tool_sampling) visit(*tool_sampling);
  }
  int RouteK(Phase p, int stock, int native) const {
    if (!think_moe_top_k) return stock;
    return p == Phase::Thinking ? think_moe_top_k : native;
  }
  bool RouteAlpha(Phase p, bool stock) const {
    return think_moe_top_k ? p == Phase::Thinking && think_moe_alpha_norm : stock;
  }
  // A tool start that can end at drafts[i]. The committed tokens before the drafts can hold its first part.
  bool CompletesDelimiter(std::span<const int> pat, std::span<const int> drafts, size_t i) const {
    const size_t seen = std::min(i + 1, pat.size());
    return seen && std::equal(pat.end() - ptrdiff_t(seen), pat.end(), drafts.begin() + ptrdiff_t(i + 1 - seen));
  }
  // A forward pass has one router. The row that predicts the token that ends the thought still uses the thinking router;
  // the next pass consumes that token under native routing. A rejected close does not change the cursor.
  void LimitDrafts(std::vector<int>& drafts, Phase phase, int native, std::vector<int>& buckets) const {
    if (phase == Phase::Thinking && think_moe_top_k && think_moe_top_k != native) {
      const auto pat = NextDelimiter(phase);
      size_t keep = 0;
      while (keep < drafts.size() && drafts[keep] != think_end_id && !CompletesDelimiter(pat, drafts, keep)) ++keep;
      drafts.resize(keep);
    }
    // Only value chains have a margin bucket for each retained draft.
    if (buckets.size() > drafts.size()) buckets.resize(drafts.size());
  }
  std::string Error(int vocab, int max_route_k, bool allow_multi_tool = false, bool router_bias = false) const {
    for (const auto* opts : {&thinking_sampling, &output_sampling, &tool_sampling}) {
      if (*opts) {
        auto err = (*opts)->Error(vocab);
        if (!err.empty()) return err;
      }
    }
    const bool routed_thinking = think_moe_top_k != 0 || router_bias;
    if (think_end_id < -1 || think_end_id >= vocab) return "think_end_id must be in [0, vocabulary)";
    if (in_thinking && think_end_id < 0 && (HasSampling() || routed_thinking))
      return "in_thinking with a phase override requires think_end_id";
    if (!allow_multi_tool && HasMultiTokenToolDelimiters())
      return "multi-token tool delimiters are not supported by this engine";
    if ((tool_start_id >= 0 && !tool_start_ids.empty()) || (tool_end_id >= 0 && !tool_end_ids.empty()))
      return "specify either tool_start_id/tool_end_id or tool_start_ids/tool_end_ids, not both";
    if (tool_start_id < -1 || tool_start_id >= vocab || tool_end_id < -1 || tool_end_id >= vocab)
      return "tool token IDs must be in [0, vocabulary)";
    if (tool_start_ids.size() > kMaxToolDelimiterTokens || tool_end_ids.size() > kMaxToolDelimiterTokens)
      return "tool token delimiter sequences must have 1 to 16 token IDs";
    for (int id : tool_start_ids) {
      if (id < 0 || id >= vocab) return "tool token IDs must be in [0, vocabulary)";
    }
    for (int id : tool_end_ids) {
      if (id < 0 || id >= vocab) return "tool token IDs must be in [0, vocabulary)";
    }
    if (tool_sampling) {
      const auto start = ToolStartSeq();
      const auto end = ToolEndSeq();
      const bool same = start.size() == end.size() && std::equal(start.begin(), start.end(), end.begin());
      if (start.empty() || end.empty() || same) {
        if (HasMultiTokenToolDelimiters()) return "tool_sampling requires distinct tool delimiter sequences";
        return "tool_sampling requires distinct tool_start_id and tool_end_id";
      }
    }
    if (in_tool_call && (!tool_sampling || in_thinking)) return "invalid in_tool_call phase";
    // A resume can split a delimiter. A full match must already have advanced the phase.
    if (tool_match_len && (tool_match_len < 0 || size_t(tool_match_len) >= NextDelimiter(Initial()).size()))
      return "invalid tool delimiter prefix length";
    if (tool_start_closes_thinking || think_end_closes_tool) {
      const auto start = ToolStartSeq();
      if (think_end_id < 0 || start.empty() || std::find(start.begin(), start.end(), think_end_id) != start.end())
        return "thinking tool markers require think_end_id and a tool start without it";
    }
    if (think_moe_top_k < 0 || think_moe_top_k > std::min(32, max_route_k))
      return "think_moe_top_k exceeds the model routing limit";
    if (!think_moe_top_k && think_moe_alpha_norm) return "think_moe_alpha_norm requires think_moe_top_k";
    if (think_moe_start < -1) return "think_moe_start must be nonnegative";
    if (think_moe_start >= 0 && !routed_thinking) return "think_moe_start requires think_moe_top_k";
    if (think_moe_end >= 0 && think_moe_start > think_moe_end) return "think_moe_start exceeds think_moe_end";
    if (think_moe_end < -1 || (think_moe_end >= 0 && (!routed_thinking || in_thinking)))
      return "think_moe_end requires a routed continuation";
    return {};
  }
};

class Rng {
 public:
  explicit Rng(uint64_t seed) : state_(seed) {}
  // Avoid standard-library distribution differences between host platforms.
  double Unit() { return double(state_() >> 11) * 0x1p-53; }
 private:
  std::mt19937_64 state_;
};

// KeyedUniform for the tokens of one row. The seed and the position are mixed once.
class RowNoise {
 public:
  RowNoise(uint64_t seed, uint64_t position) : key_(Mix64(Mix64(seed) ^ position)) {}
  uint64_t Hash(int token) const { return Mix64(key_ ^ uint64_t(uint32_t(token))); }
  // The signed conversion is one instruction, and 52 bits fit.
  static double Uniform(uint64_t hash) { return (double(int64_t(hash >> 12)) + 0.5) * 0x1p-52; }
  double Uniform(int token) const { return Uniform(Hash(token)); }
 private:
  uint64_t key_;
};

class Distribution {
 public:
  // Takes the storage of both vectors: a full row has a quarter of a million entries.
  Distribution(std::vector<int> ids, std::vector<double> weights)
      : ids_(std::move(ids)), probabilities_(std::move(weights)) {
    if (ids_.size() != probabilities_.size() || ids_.empty())
      throw std::invalid_argument("empty or mismatched distribution");
    double sum = 0;
    for (size_t i = 0; i < ids_.size(); ++i) {
      const double weight = probabilities_[i];
      if (ids_[i] < 0 || (i && ids_[i] <= ids_[i - 1]) || !std::isfinite(weight) || weight < 0)
        throw std::invalid_argument("invalid distribution IDs or weights");
      sum += weight;
    }
    if (!(sum > 0) || !std::isfinite(sum)) throw std::invalid_argument("distribution has no finite positive mass");
    // Drop zero weights, and positive ones that round to zero during normalization. Keep the
    // support exact for constrained draws, including an empty legal subset.
    size_t kept = 0;
    for (size_t i = 0; i < probabilities_.size(); ++i) {
      const double p = probabilities_[i] / sum;
      if (p == 0) continue;
      if (kept != i) ids_[kept] = ids_[i];
      probabilities_[kept++] = p;
    }
    ids_.resize(kept);
    probabilities_.resize(kept);
  }

  static Distribution Point(int token) { return Distribution({token}, {1}); }
  double Probability(int token) const {
    const auto found = std::lower_bound(ids_.begin(), ids_.end(), token);
    return found == ids_.end() || *found != token ? 0 : probabilities_[found - ids_.begin()];
  }
  int Sample(Rng& rng) const {
    const double uniform = rng.Unit();
    double prefix = 0;
    for (size_t i = 0; i < ids_.size(); ++i) {
      prefix += probabilities_[i];
      if (uniform < prefix) return ids_[i];
    }
    return ids_.back();  // A normalized sum can round just below one.
  }
  // Exponential race over the support with keyed noise: the token with the largest p_i / E_i wins, where
  // E_i = -log U_i. This is Gumbel-max (log p_i - log E_i) without two logarithms per token, and it is an
  // exact draw from these probabilities. A draft with the same key matches the target's own draw whenever
  // both pick the same token.
  int KeyedSample(uint64_t seed, uint64_t position) const {
    const RowNoise noise(seed, position);
    const auto rate = [&](size_t i) { return probabilities_[i] / -std::log(noise.Uniform(ids_[i])); };
    // Start from the most probable token. E_i is never below kMinExponential, so a token with
    // p_i < best * kMinExponential cannot win and needs no hash. The factor 0.5 keeps the cut safe
    // against rounding; the result equals a full scan with ties to the lower ID.
    const size_t top = size_t(std::max_element(probabilities_.begin(), probabilities_.end()) - probabilities_.begin());
    double best_rate = rate(top);
    int best = ids_[top];
    const double floor = best_rate * kMinExponential * 0.5;
    for (size_t i = 0; i < ids_.size(); ++i) {
      if (i == top || probabilities_[i] < floor) continue;
      const double uniform = noise.Uniform(ids_[i]);
      if (!CanWin(probabilities_[i], uniform, best_rate)) continue;
      const double value = probabilities_[i] / -std::log(uniform);
      if (value > best_rate || (value == best_rate && ids_[i] < best)) { best_rate = value; best = ids_[i]; }
    }
    return best;
  }
  // KeyedSample over the tokens that `legal` takes (structured output, engine/runtime/constraint.h), with the same
  // rates and tie rule, so the result equals a full scan of the legal support: when the unrestricted winner is legal,
  // it is this result too. -1 when no token of the support is legal. KeyedSample itself is unchanged.
  template <class Legal>
  int KeyedSampleWhere(uint64_t seed, uint64_t position, Legal&& legal) const {
    const RowNoise noise(seed, position);
    const auto rate = [&](size_t i) { return probabilities_[i] / -std::log(noise.Uniform(ids_[i])); };
    size_t top = ids_.size();
    for (size_t i = 0; i < ids_.size(); ++i)
      if (legal(ids_[i]) && (top == ids_.size() || probabilities_[i] > probabilities_[top])) top = i;
    if (top == ids_.size()) return -1;
    double best_rate = rate(top);
    int best = ids_[top];
    const double floor = best_rate * kMinExponential * 0.5;
    for (size_t i = 0; i < ids_.size(); ++i) {
      if (i == top || probabilities_[i] < floor || !legal(ids_[i])) continue;
      const double uniform = noise.Uniform(ids_[i]);
      if (!CanWin(probabilities_[i], uniform, best_rate)) continue;
      const double value = probabilities_[i] / -std::log(uniform);
      if (value > best_rate || (value == best_rate && ids_[i] < best)) { best_rate = value; best = ids_[i]; }
    }
    return best;
  }
  // The smallest exponential noise: -log U at the largest KeyedUniform output.
  static inline const double kMinExponential = -std::log((double((uint64_t(1) << 52) - 1) + 0.5) * 0x1p-52);
  const std::vector<int>& Ids() const { return ids_; }
  const std::vector<double>& Probabilities() const { return probabilities_; }

 private:
  // False only for a rate strictly below best_rate, so ties still reach the lower-ID rule. -log U >= 1 - U bounds the
  // rate by p / (1 - U), and 1 - U is exact (KeyedUniform gives odd multiples of 2^-53). The margin 2^-40 is much
  // larger than the rounding of the logarithm, the division and the two products.
  static bool CanWin(double probability, double uniform, double best_rate) {
    return probability >= best_rate * (1 - uniform) * (1 - 0x1p-40);
  }

  std::vector<int> ids_;
  std::vector<double> probabilities_;
};

struct Candidate { int token; double value; };
using CandidateRows = std::vector<std::vector<Candidate>>;

// exp(x) rounds to +0.0 for every x below -745.14. The larger bound leaves room for the rounding of gap / temperature.
inline constexpr double kExpUnderflow = 750;

// One replaced value of a logits row.
struct LogitPatch { uint32_t index; float value; };

// A logits row with some values replaced (penalties), read without a copy of the row.
class LogitRow {
 public:
  // patches: strictly increasing indexes inside the row. Both spans must outlive this object.
  explicit LogitRow(std::span<const float> logits, std::span<const LogitPatch> patches = {})
      : logits_(logits), patches_(patches) {}
  size_t size() const { return logits_.size(); }
  bool empty() const { return logits_.empty(); }

 private:
  friend class LogitRuns;
  std::span<const float> logits_;
  std::span<const LogitPatch> patches_;
};

// Consecutive runs that cover a LogitRow in index order: for (LogitRuns runs(row); runs.Next();) read runs.Values().
// A part with no patch is one run of the row itself. A block with patches goes through a small buffer, so the inner loop
// of the caller stays a loop over plain floats.
class LogitRuns {
 public:
  explicit LogitRuns(const LogitRow& row) : logits_(row.logits_), patches_(row.patches_) {}
  LogitRuns(const LogitRuns&) = delete;  // values_ can point into block_
  LogitRuns& operator=(const LogitRuns&) = delete;
  bool Next() {
    first_ += values_.size();
    if (first_ == logits_.size()) return false;
    if (patches_.empty()) {
      values_ = logits_.subspan(first_);
      return true;
    }
    // Whole blocks before the next patch need no buffer.
    if (const size_t clean = (patches_.front().index - first_) / kBlock * kBlock) {
      values_ = logits_.subspan(first_, clean);
      return true;
    }
    const std::span<const float> source = logits_.subspan(first_, std::min(kBlock, logits_.size() - first_));
    std::copy(source.begin(), source.end(), block_);
    size_t used = 0;
    for (; used < patches_.size() && patches_[used].index < first_ + source.size(); ++used)
      block_[patches_[used].index - first_] = patches_[used].value;
    patches_ = patches_.subspan(used);
    values_ = {block_, source.size()};
    return true;
  }
  size_t First() const { return first_; }  // the row index of Values()[0]
  std::span<const float> Values() const { return values_; }

 private:
  static constexpr size_t kBlock = 1024;
  std::span<const float> logits_;
  std::span<const LogitPatch> patches_;  // the patches from first_ + values_.size() on
  size_t first_ = 0;
  std::span<const float> values_;
  float block_[kBlock];
};

inline bool Higher(const Candidate& a, const Candidate& b) {
  return a.value > b.value || (a.value == b.value && a.token < b.token);
}

inline void Nucleus(std::vector<Candidate>& candidates, double total, double top_p) {
  constexpr size_t kInitialNucleus = 64;
  const double target = top_p * total;
  size_t window = std::min(kInitialNucleus, candidates.size());
  for (;;) {
    if (window < candidates.size())
      std::nth_element(candidates.begin(), candidates.begin() + window, candidates.end(), Higher);
    std::sort(candidates.begin(), candidates.begin() + window, Higher);
    double prefix = 0;
    size_t keep = 0;
    do { prefix += candidates[keep++].value; }
    while (keep < window && prefix < target);
    if (prefix >= target || window == candidates.size()) { candidates.resize(keep); return; }
    // A broad distribution should fall back to one full sort, not many scans.
    const double estimated = std::ceil(double(window) * target / prefix);
    window = size_t(std::min(double(candidates.size()), std::max(double(window * 4), estimated)));
  }
}

// The greedy head (ArgmaxKernel, layers/ops.h) writes a negative ID for a row with a NaN or +Inf logit.
// A target row must end the turn with the error of the sampled path, never with a normal token.
inline void RequireFiniteHeadIds(std::span<const int> ids) {
  for (const int id : ids)
    if (id < 0) throw std::invalid_argument("nonfinite model logits");
}

// A draft only proposes: its row with a NaN or +Inf logit proposes token 0, so a request's output
// stays the same with speculation on and off.
inline void ReplaceNonfiniteDraftIds(std::span<int> ids) {
  for (int& id : ids)
    if (id < 0) id = 0;
}

inline std::vector<Candidate> AllCandidates(const LogitRow& row, std::span<const int> mapping) {
  std::vector<Candidate> candidates;
  candidates.reserve(row.size());
  for (LogitRuns runs(row); runs.Next();) {
    const size_t first = runs.First();
    const std::span<const float> values = runs.Values();
    for (size_t j = 0; j < values.size(); ++j) {
      const float value = values[j];
      if (std::isnan(value) || value == std::numeric_limits<float>::infinity())
        throw std::invalid_argument("nonfinite model logits");
      if (!std::isfinite(value)) continue;
      const Candidate item{mapping.empty() ? int(first + j) : mapping[first + j], value};
      if (item.token < 0) throw std::invalid_argument("negative token mapping");
      candidates.push_back(item);
    }
  }
  return candidates;
}
inline std::vector<Candidate> AllCandidates(std::span<const float> logits, std::span<const int> mapping) {
  return AllCandidates(LogitRow(logits), mapping);
}

// True when the values are one full block and each is below the floor (a NaN is not). The count has a fixed length and
// no early exit, so compilers vectorize it.
inline constexpr size_t kScanBlock = 64;
inline bool AllBelow(std::span<const float> values, float floor) {
  if (values.size() != kScanBlock) return false;
  unsigned rest = 0;
  for (size_t i = 0; i < kScanBlock; ++i) rest += !(values[i] < floor);
  return rest == 0;
}

// The exact top-k under Higher in one pass, sorted by Higher. Most logits fall below the current k-th
// candidate and cost one compare; the full candidate list and its selection cost about 2.4 ms per row.
// NaN and +inf never compare below the floor, so they still reach the nonfinite check.
inline std::vector<Candidate> TopCandidates(const LogitRow& row, std::span<const int> mapping, size_t k) {
  for (const int token : mapping)
    if (token < 0) throw std::invalid_argument("negative token mapping");
  std::vector<Candidate> heap;
  heap.reserve(k);
  float floor = std::numeric_limits<float>::lowest();  // -inf (a masked token) is below it
  const auto offer = [&](size_t i, float value) {
    if (value < floor) return;
    if (std::isnan(value) || value == std::numeric_limits<float>::infinity())
      throw std::invalid_argument("nonfinite model logits");
    const Candidate item{mapping.empty() ? int(i) : mapping[i], value};
    // A heap ordered by Higher keeps its lowest candidate at the front.
    if (heap.size() < k) {
      heap.push_back(item);
      std::push_heap(heap.begin(), heap.end(), Higher);
    } else if (Higher(item, heap.front())) {
      std::pop_heap(heap.begin(), heap.end(), Higher);
      heap.back() = item;
      std::push_heap(heap.begin(), heap.end(), Higher);
    }
    if (heap.size() == k) floor = float(heap.front().value);
  };
  for (LogitRuns runs(row); runs.Next();) {
    const std::span<const float> values = runs.Values();
    for (size_t j = 0; j < values.size(); j += kScanBlock) {
      const std::span<const float> block = values.subspan(j, std::min(kScanBlock, values.size() - j));
      if (AllBelow(block, floor)) continue;
      for (size_t lane = 0; lane < block.size(); ++lane) offer(runs.First() + j + lane, block[lane]);
    }
  }
  std::sort(heap.begin(), heap.end(), Higher);
  return heap;
}
inline std::vector<Candidate> TopCandidates(std::span<const float> logits, std::span<const int> mapping, size_t k) {
  return TopCandidates(LogitRow(logits), mapping, k);
}

// Builds the filtered sampling distribution from finite candidates. Precondition: caller validated
// options.Error(...) (for example via FromLogits or MaskedKeyedDraw). When pre_sorted_top_k is true, candidates
// must already hold the exact top-k finite entries sorted by Higher.
inline Distribution FromCandidates(std::vector<Candidate> candidates, const Options& options,
                                   bool pre_sorted_top_k = false) {
  if (candidates.empty()) throw std::invalid_argument("model logits have no finite value");
  const Candidate best = pre_sorted_top_k ? candidates.front()
                                          : *std::min_element(candidates.begin(), candidates.end(), Higher);
  if (options.temperature == 0) return Distribution::Point(best.token);
  if (!pre_sorted_top_k && options.top_k > 0 && size_t(options.top_k) < candidates.size()) {
    std::nth_element(candidates.begin(), candidates.begin() + options.top_k, candidates.end(), Higher);
    candidates.resize(options.top_k);
  }
  double sum = 0;
  const double underflow = -kExpUnderflow * options.temperature;
  for (Candidate& item : candidates) {
    const double gap = item.value - best.value;
    item.value = gap < underflow ? 0.0 : std::exp(gap / options.temperature);
    sum += item.value;
  }
  if (options.top_p < 1) Nucleus(candidates, sum, options.top_p);
  std::erase_if(candidates, [&](const Candidate& item) { return !(item.value > 0 && item.value >= options.min_p); });
  const auto by_token = [](const Candidate& a, const Candidate& b) { return a.token < b.token; };
  if (!std::is_sorted(candidates.begin(), candidates.end(), by_token))
    std::sort(candidates.begin(), candidates.end(), by_token);
  std::vector<int> ids;
  std::vector<double> weights;
  ids.reserve(candidates.size()); weights.reserve(candidates.size());
  for (const Candidate& item : candidates) { ids.push_back(item.token); weights.push_back(item.value); }
  return Distribution(std::move(ids), std::move(weights));
}

// Filter order: temperature, top-k, top-p, min-p, then final normalization.
// top-p keeps the crossing token. Ties use the lower global token ID.
inline Distribution FromLogits(const LogitRow& logits, const Options& options, std::span<const int> mapping = {}) {
  if (logits.empty() || (!mapping.empty() && mapping.size() != logits.size()))
    throw std::invalid_argument("empty logits or mismatched token mapping");
  if (const std::string error = options.Error(std::numeric_limits<int>::max()); !error.empty())
    throw std::invalid_argument(error);
  // Any active top-k with nucleus filtering must match the shortlist's rank-ordered sum.
  const bool use_top_k = options.temperature > 0 && options.top_k > 0 && size_t(options.top_k) < logits.size();
  const bool rank_order = use_top_k || (options.temperature > 0 && options.top_k > 0 && options.top_p < 1);
  std::vector<Candidate> candidates = use_top_k ? TopCandidates(logits, mapping, size_t(options.top_k))
                                                : AllCandidates(logits, mapping);
  if (rank_order && !use_top_k) std::sort(candidates.begin(), candidates.end(), Higher);
  return FromCandidates(std::move(candidates), options, rank_order);
}
inline Distribution FromLogits(std::span<const float> logits, const Options& options,
                               std::span<const int> mapping = {}) {
  return FromLogits(LogitRow(logits), options, mapping);
}

// Only a finite top-k lets a strict subset reproduce the host's normalization sum.
// A penalty can promote a token outside the unpenalized shortlist.
inline constexpr int kShortlistMaxK = 64;
inline bool UseShortlist(const Options& o) {
  return o.temperature > 0 && o.top_k > 0 && o.top_k <= kShortlistMaxK && !o.Penalized();
}

// Test engines and CPU builds only provide the full logits interface.
template <class Engine>
CandidateRows TargetCandidates(Engine& eng, const Options& o, int rows, int first = 0) {
  if constexpr (requires { eng.TargetShortlist(rows, first, o.top_k); }) {
    if (UseShortlist(o)) return eng.TargetShortlist(rows, first, o.top_k);
  }
  return {};
}

// The device may return extra candidates (including all boundary ties) in any order.
// Sort by global ID on ties *before* the cut and sum in the same order as TopCandidates.
inline Distribution FromShortlist(std::vector<Candidate> candidates, const Options& options) {
  if (const std::string error = options.Error(std::numeric_limits<int>::max()); !error.empty())
    throw std::invalid_argument(error);
  // Match AllCandidates before sorting: NaNs break the comparator's ordering.
  std::erase_if(candidates, [](const Candidate& item) {
    if (std::isnan(item.value) || item.value == std::numeric_limits<double>::infinity())
      throw std::invalid_argument("nonfinite model logits");
    if (!std::isfinite(item.value)) return true;
    if (item.token < 0) throw std::invalid_argument("negative token mapping");
    return false;
  });
  const bool rank_order = options.top_k > 0;
  if (rank_order) {
    std::sort(candidates.begin(), candidates.end(), Higher);
    if (candidates.size() > size_t(options.top_k)) candidates.resize(options.top_k);
  } else {
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.token < b.token; });
  }
  return FromCandidates(std::move(candidates), options, rank_order);
}

inline Distribution Residual(const Distribution& p, const Distribution& q) {
  std::vector<int> ids;
  std::vector<double> weights;
  const auto& pi = p.Ids();
  const auto& qi = q.Ids();
  const auto& pp = p.Probabilities();
  const auto& qp = q.Probabilities();
  size_t j = 0;
  for (size_t i = 0; i < pi.size(); ++i) {
    while (j < qi.size() && qi[j] < pi[i]) ++j;
    const double other = j < qi.size() && qi[j] == pi[i] ? qp[j] : 0;
    const double mass = std::max(0., pp[i] - other);
    if (mass > 0) { ids.push_back(pi[i]); weights.push_back(mass); }
  }
  return Distribution(std::move(ids), std::move(weights));
}

struct Decision { int token; bool accepted; };

inline Decision Verify(const Distribution& p, const Distribution& q, int proposed, Rng& rng) {
  const double proposal_probability = q.Probability(proposed);
  if (!(proposal_probability > 0)) throw std::invalid_argument("proposal has no draft probability");
  const double acceptance = std::min(1., p.Probability(proposed) / proposal_probability);
  if (rng.Unit() < acceptance) return {proposed, true};
  return {Residual(p, q).Sample(rng), false};
}

}  // namespace crucible::sampling
