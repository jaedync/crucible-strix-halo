// Per-trace DeepConf telemetry. Commit only sampled or accepted target rows.
#pragma once
#include "deepconf_device.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <locale>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace crucible {

inline constexpr size_t kConfidenceTopK = deepconf::kTop;
inline constexpr size_t kConfidenceWindow = 128;
inline constexpr size_t kConfidenceTail = 256;
inline constexpr int kDefaultConfidenceWarmup = 256;

struct ConfidenceSummary {
  uint64_t n_tokens = 0;
  double mean_conf = 0.0;
  double min_win_conf = 0.0;
  double tail_conf = 0.0;
  double bottom10_conf = 0.0;
  double mean_entropy = 0.0;
  double mean_chosen_logp = 0.0;
  bool stopped_early = false;
  double stop_window_conf = 0.0;
};

class ConfidenceTracker {
 public:
  struct TokenStats {
    double tok_conf = 0.0;
    double chosen_logp = 0.0;
    double tok_entropy = 0.0;
  };

  void Reset(bool enabled, double stop_threshold = 0.0, int warmup_tokens = kDefaultConfidenceWarmup) {
    enabled_ = enabled || stop_threshold > 0.0;
    stop_threshold_ = stop_threshold > 0.0 ? stop_threshold : 0.0;
    warmup_tokens_ = std::max(1, warmup_tokens);
    tok_confs_.clear();
    sum_conf_ = 0.0;
    sum_entropy_ = 0.0;
    sum_chosen_logp_ = 0.0;
    win_sum_ = 0.0;
    stopped_early_ = false;
    stop_window_conf_ = 0.0;
  }

  bool Enabled() const noexcept { return enabled_; }
  bool ShouldStop() const noexcept { return stopped_early_; }
  uint64_t Tokens() const noexcept { return tok_confs_.size(); }

  // Computes exact un-tempered (T = 1.0) DeepConf token confidence, chosen logprob, and entropy.
  static TokenStats ScoreLogits(std::span<const float> logits, int chosen) {
    if (logits.empty()) return {};
    float peak = -std::numeric_limits<float>::infinity();
    size_t finite_count = 0;
    // Min-heap of the kConfidenceTopK largest finite logits (smallest retained value at front).
    std::vector<float> top;
    top.reserve(kConfidenceTopK);
    float heap_floor = -std::numeric_limits<float>::infinity();
    for (const float x : logits) {
      if (!std::isfinite(x)) continue;
      ++finite_count;
      if (x > peak) peak = x;
      if (top.size() < kConfidenceTopK) {
        top.push_back(x);
        if (top.size() == kConfidenceTopK) {
          std::make_heap(top.begin(), top.end(), std::greater<float>{});
          heap_floor = top.front();
        }
      } else if (x > heap_floor) {
        std::pop_heap(top.begin(), top.end(), std::greater<float>{});
        top.back() = x;
        std::push_heap(top.begin(), top.end(), std::greater<float>{});
        heap_floor = top.front();
      }
    }
    if (finite_count == 0 || !std::isfinite(peak)) return {};

    // For large vocabularies (262K), skip exp() on cold logits below peak - 30 (exp(-30) < 1e-13).
    const float tail_floor = logits.size() > 1024 ? (peak - 30.0f) : -std::numeric_limits<float>::infinity();
    double z = 0.0;
    double weighted_diff = 0.0;
    const double dpeak = double(peak);
    for (const float x : logits) {
      if (x < tail_floor || !std::isfinite(x)) continue;
      const double diff = dpeak - double(x);
      const double w = std::exp(-diff);
      z += w;
      weighted_diff += w * diff;
    }
    if (!(z > 0.0) || !std::isfinite(z)) return {};
    const double log_z = std::log(z);

    double top_diff_sum = 0.0;
    for (const float v : top) top_diff_sum += (dpeak - double(v));
    const double tok_conf = log_z + top_diff_sum / double(top.size());

    double chosen_logp = 0.0;
    if (chosen >= 0 && size_t(chosen) < logits.size() && std::isfinite(logits[size_t(chosen)])) {
      chosen_logp = (double(logits[size_t(chosen)]) - dpeak) - log_z;
    }
    const double tok_entropy = std::max(0.0, log_z + weighted_diff / z);
    return {tok_conf, chosen_logp, tok_entropy};
  }

  void Record(const TokenStats& st, bool allow_early_stop = true) {
    if (!enabled_) return;
    const double conf = std::isfinite(st.tok_conf) ? st.tok_conf : 0.0;
    const double ent = std::isfinite(st.tok_entropy) ? std::max(0.0, st.tok_entropy) : 0.0;
    const double lp = std::isfinite(st.chosen_logp) ? st.chosen_logp : 0.0;
    const float fconf = float(conf);
    tok_confs_.push_back(fconf);
    sum_conf_ += conf;
    sum_entropy_ += ent;
    sum_chosen_logp_ += lp;

    const size_t n = tok_confs_.size();
    win_sum_ += double(fconf);
    if (n > kConfidenceWindow) {
      win_sum_ -= double(tok_confs_[n - 1 - kConfidenceWindow]);
    }
    if ((n & 1023u) == 0u) {
      // Periodic exact refresh prevents floating-point drift on long traces.
      const size_t start = n > kConfidenceWindow ? (n - kConfidenceWindow) : 0;
      double exact = 0.0;
      for (size_t i = start; i < n; ++i) exact += double(tok_confs_[i]);
      win_sum_ = exact;
    }

    const size_t w = std::min(n, kConfidenceWindow);
    const double cur_win = win_sum_ / double(w);
    if (allow_early_stop && !stopped_early_ && stop_threshold_ > 0.0 && n >= size_t(warmup_tokens_) &&
        cur_win < stop_threshold_) {
      stopped_early_ = true;
      stop_window_conf_ = cur_win;
    }
  }

  static double DeviceConfidence(const DeepConfRow& row) {
    if (!std::isfinite(row.log_z) || !std::isfinite(row.max_logit) || !std::isfinite(row.top20_logp_sum)) return 0;
    return -double(row.top20_logp_sum) / kConfidenceTopK;
  }

  void RecordDeviceRow(const DeepConfRow& row, float chosen_logit, bool allow_early_stop = true) {
    if (!enabled_) return;
    if (!std::isfinite(row.log_z) || !std::isfinite(row.max_logit)) {
      Record({}, allow_early_stop);
      return;
    }
    // Subtract the peak first. Adding log_z to a much larger logit can
    // lose the entire chosen log probability, even in double precision.
    const double lp = std::isfinite(chosen_logit)
                          ? (double(chosen_logit) - double(row.max_logit)) - double(row.log_z)
                          : 0.0;
    Record({DeviceConfidence(row), lp, row.entropy}, allow_early_stop);
  }

  void ObserveLogits(std::span<const float> logits, int chosen, bool allow_early_stop = true) {
    if (!enabled_) return;
    Record(ScoreLogits(logits, chosen), allow_early_stop);
  }

  ConfidenceSummary Summary() const {
    ConfidenceSummary out;
    const size_t n = tok_confs_.size();
    out.n_tokens = uint64_t(n);
    if (n == 0) return out;

    const auto clean = [](double v) { return std::isfinite(v) ? v : 0.0; };
    out.mean_conf = clean(sum_conf_ / double(n));
    out.mean_entropy = clean(sum_entropy_ / double(n));
    out.mean_chosen_logp = clean(sum_chosen_logp_ / double(n));

    const size_t tail_n = std::min(n, kConfidenceTail);
    double tail_sum = 0.0;
    for (size_t i = n - tail_n; i < n; ++i) tail_sum += double(tok_confs_[i]);
    out.tail_conf = clean(tail_sum / double(tail_n));

    if (n <= kConfidenceWindow) {
      out.min_win_conf = out.mean_conf;
      out.bottom10_conf = out.mean_conf;
      out.stopped_early = stopped_early_;
      out.stop_window_conf = clean(stopped_early_ ? stop_window_conf_ : out.mean_conf);
      return out;
    }

    const size_t num_windows = n - kConfidenceWindow + 1;
    std::vector<double> windows;
    windows.reserve(num_windows);
    std::vector<double> prefix(n + 1, 0.0);
    for (size_t i = 0; i < n; ++i) prefix[i + 1] = prefix[i] + double(tok_confs_[i]);
    double min_w = std::numeric_limits<double>::infinity();
    const double inv_w = 1.0 / double(kConfidenceWindow);
    for (size_t i = 0; i < num_windows; ++i) {
      const double wmean = (prefix[i + kConfidenceWindow] - prefix[i]) * inv_w;
      windows.push_back(wmean);
      if (wmean < min_w) min_w = wmean;
    }
    const double last_w = windows.back();
    const size_t k_bot = std::max<size_t>(1, num_windows / 10);
    std::nth_element(windows.begin(), windows.begin() + std::ptrdiff_t(k_bot), windows.end());
    double bot_sum = 0.0;
    for (size_t i = 0; i < k_bot; ++i) bot_sum += windows[i];

    out.min_win_conf = clean(min_w);
    out.bottom10_conf = clean(bot_sum / double(k_bot));
    out.stopped_early = stopped_early_;
    out.stop_window_conf = clean(stopped_early_ ? stop_window_conf_ : last_w);
    return out;
  }

 private:
  bool enabled_ = false;
  double stop_threshold_ = 0.0;
  int warmup_tokens_ = kDefaultConfidenceWarmup;
  std::vector<float> tok_confs_;
  double sum_conf_ = 0.0;
  double sum_entropy_ = 0.0;
  double sum_chosen_logp_ = 0.0;
  double win_sum_ = 0.0;
  bool stopped_early_ = false;
  double stop_window_conf_ = 0.0;
};

inline std::string ConfidenceSummaryJson(const ConfidenceSummary& c) {
  const auto clean = [](double v) { return std::isfinite(v) ? v : 0.0; };
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(6) << std::boolalpha
      << R"({"n_tokens":)" << c.n_tokens
      << R"(,"mean_conf":)" << clean(c.mean_conf)
      << R"(,"min_win_conf":)" << clean(c.min_win_conf)
      << R"(,"tail_conf":)" << clean(c.tail_conf)
      << R"(,"bottom10_conf":)" << clean(c.bottom10_conf)
      << R"(,"mean_entropy":)" << clean(c.mean_entropy)
      << R"(,"mean_chosen_logp":)" << clean(c.mean_chosen_logp)
      << R"(,"stopped_early":)" << c.stopped_early
      << R"(,"stop_window_conf":)" << clean(c.stop_window_conf) << '}';
  return std::move(out).str();
}

}  // namespace crucible
