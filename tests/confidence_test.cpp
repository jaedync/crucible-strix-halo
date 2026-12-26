// Unit + randomized invariant tests for CPU-side DeepConf confidence telemetry and online early stopping.
#include "../engine/runtime/confidence.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace crucible;

bool Near(double a, double b, double eps = 1e-6) {
  return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

// Direct full-vocab reference calculation of DeepConf token confidence, chosen logprob, and entropy.
ConfidenceTracker::TokenStats ReferenceScore(std::span<const float> logits, int chosen) {
  std::vector<double> finite;
  finite.reserve(logits.size());
  double peak = -INFINITY;
  for (float x : logits) {
    if (!std::isfinite(x)) continue;
    finite.push_back(double(x));
    peak = std::max(peak, double(x));
  }
  assert(!finite.empty());
  double z = 0.0;
  for (double x : finite) z += std::exp(x - peak);
  const double lse = peak + std::log(z);

  std::vector<double> sorted = finite;
  std::sort(sorted.begin(), sorted.end(), std::greater<double>());
  const size_t k = std::min(kConfidenceTopK, sorted.size());
  double sum_lp = 0.0;
  for (size_t i = 0; i < k; ++i) sum_lp += sorted[i] - lse;
  const double tok_conf = -sum_lp / double(k);

  double entropy = 0.0;
  for (double x : finite) {
    const double p = std::exp(x - lse);
    if (p > 0.0) entropy -= p * (x - lse);
  }
  const double chosen_logp =
      (chosen >= 0 && size_t(chosen) < logits.size() && std::isfinite(logits[chosen])) ? (double(logits[chosen]) - lse) : 0.0;
  return {tok_conf, chosen_logp, entropy};
}

void CheckExactSingleTokenMetrics() {
  // Uniform over 20 tokens: p_i = 1/20, log p_i = -log(20), conf = log(20), entropy = log(20).
  std::vector<float> uniform(20, 1.5f);
  auto st = ConfidenceTracker::ScoreLogits(uniform, 3);
  const double log20 = std::log(20.0);
  assert(Near(st.tok_conf, log20, 1e-9));
  assert(Near(st.chosen_logp, -log20, 1e-9));
  assert(Near(st.tok_entropy, log20, 1e-9));

  // Peaked distribution over 256 tokens: 1 dominant token (logit=20), rest logit=0.
  std::vector<float> peaked(256, 0.0f);
  peaked[7] = 20.0f;
  auto st_peak = ConfidenceTracker::ScoreLogits(peaked, 7);
  auto ref_peak = ReferenceScore(peaked, 7);
  assert(Near(st_peak.tok_conf, ref_peak.tok_conf, 1e-7));
  assert(Near(st_peak.chosen_logp, ref_peak.chosen_logp, 1e-7));
  assert(Near(st_peak.tok_entropy, ref_peak.tok_entropy, 1e-7));
  // Peaked must have strictly higher confidence and strictly lower entropy than uniform.
  assert(st_peak.tok_conf > st.tok_conf + 10.0);
  assert(st_peak.tok_entropy < 1e-4);

  // Large vocab (NemoChonk size 262,144) matches full reference within 1e-6 despite tail cutoff.
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 3.5f);
  std::vector<float> large(262144);
  for (float& v : large) v = dist(rng);
  large[12345] = 24.0f;
  large[54321] = 22.5f;
  auto st_large = ConfidenceTracker::ScoreLogits(large, 12345);
  auto ref_large = ReferenceScore(large, 12345);
  assert(Near(st_large.tok_conf, ref_large.tok_conf, 1e-5));
  assert(Near(st_large.chosen_logp, ref_large.chosen_logp, 1e-5));
  assert(Near(st_large.tok_entropy, ref_large.tok_entropy, 1e-5));
}

void CheckSlidingWindowAndBottom10() {
  ConfidenceTracker tr;
  tr.Reset(true, 0.0, 256);
  // 400 tokens:
  //   [0..127]:   10.0
  //   [128..255]:  2.0  (deep valley -> exact window [128..255] has mean 2.0)
  //   [256..399]:  8.0  (tail 256 covers [144..399]: 112 tokens of 2.0 + 144 tokens of 8.0)
  std::vector<double> seq;
  for (int i = 0; i < 128; ++i) seq.push_back(10.0);
  for (int i = 0; i < 128; ++i) seq.push_back(2.0);
  for (int i = 0; i < 144; ++i) seq.push_back(8.0);
  for (double c : seq) tr.Record({c, -0.5, 0.25});

  const auto s = tr.Summary();
  assert(s.n_tokens == 400);
  const double expected_mean = (128.0 * 10.0 + 128.0 * 2.0 + 144.0 * 8.0) / 400.0;
  const double expected_tail = (112.0 * 2.0 + 144.0 * 8.0) / 256.0;
  assert(Near(s.mean_conf, expected_mean, 1e-5));
  assert(Near(s.tail_conf, expected_tail, 1e-5));
  assert(Near(s.min_win_conf, 2.0, 1e-5));
  assert(Near(s.mean_entropy, 0.25, 1e-6));
  assert(Near(s.mean_chosen_logp, -0.5, 1e-6));
  assert(!s.stopped_early);

  // Compute exact bottom-10% window mean directly from seq.
  std::vector<double> wins;
  for (size_t i = 0; i + kConfidenceWindow <= seq.size(); ++i) {
    double sum = 0.0;
    for (size_t j = 0; j < kConfidenceWindow; ++j) sum += seq[i + j];
    wins.push_back(sum / double(kConfidenceWindow));
  }
  std::sort(wins.begin(), wins.end());
  const size_t k_bot = std::max<size_t>(1, wins.size() / 10);
  double bot_sum = 0.0;
  for (size_t i = 0; i < k_bot; ++i) bot_sum += wins[i];
  assert(Near(s.bottom10_conf, bot_sum / double(k_bot), 1e-5));
}

void CheckOnlineEarlyStop() {
  ConfidenceTracker tr;
  // Threshold 5.0, warmup 160 tokens.
  tr.Reset(true, 5.0, 160);
  // First 150 tokens are low confidence (3.0), must NOT stop during warmup (< 160).
  for (int i = 0; i < 150; ++i) {
    tr.Record({3.0, -1.0, 1.5});
    assert(!tr.ShouldStop());
  }
  // Raise confidence slightly, still below 5.0 at token 160 -> stops at exact token 160.
  for (int i = 150; i < 159; ++i) {
    tr.Record({3.0, -1.0, 1.5});
    assert(!tr.ShouldStop());
  }
  tr.Record({3.0, -1.0, 1.5});
  assert(tr.ShouldStop());
  const auto s = tr.Summary();
  assert(s.n_tokens == 160);
  assert(s.stopped_early);
  assert(Near(s.stop_window_conf, 3.0, 1e-5));

  // If allow_early_stop=false (natural EOS on the trigger token), stopped_early stays false.
  ConfidenceTracker tr_eos;
  tr_eos.Reset(true, 5.0, 10);
  for (int i = 0; i < 9; ++i) tr_eos.Record({2.0, -1.0, 1.0}, true);
  assert(!tr_eos.ShouldStop());
  tr_eos.Record({2.0, -1.0, 1.0}, /*allow_early_stop=*/false);
  assert(!tr_eos.ShouldStop());
  assert(!tr_eos.Summary().stopped_early);
}

void CheckRandomizedInvariants() {
  std::mt19937 rng(1729);
  std::uniform_real_distribution<double> u(0.0, 20.0);
  for (int trial = 0; trial < 100; ++trial) {
    const int n = 1 + (rng() % 500);
    ConfidenceTracker tr;
    tr.Reset(true, 0.0, 256);
    std::vector<double> seq(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      seq[size_t(i)] = u(rng);
      tr.Record({seq[size_t(i)], -0.1, 0.2});
    }
    const auto s = tr.Summary();
    assert(s.n_tokens == uint64_t(n));
    assert(s.min_win_conf <= s.bottom10_conf + 1e-5);
    assert(s.bottom10_conf <= s.mean_conf + 20.0);
    if (n <= int(kConfidenceWindow)) {
      assert(Near(s.min_win_conf, s.mean_conf, 1e-4));
      assert(Near(s.bottom10_conf, s.mean_conf, 1e-4));
    }
    if (n <= int(kConfidenceTail)) {
      assert(Near(s.tail_conf, s.mean_conf, 1e-4));
    }
    const std::string json = ConfidenceSummaryJson(s);
    assert(json.front() == '{' && json.back() == '}');
    assert(json.find("nan") == std::string::npos && json.find("inf") == std::string::npos);
  }
}
void CheckDeviceRows() {
  static_assert(sizeof(DeepConfRow) == 16 && alignof(DeepConfRow) == 16);
  ConfidenceTracker tr;
  tr.RecordDeviceRow({0, 0, 0, 1}, 1);
  assert(tr.Tokens() == 0);
  tr.Reset(true, 2, 1);
  tr.RecordDeviceRow({NAN, NAN, NAN, -INFINITY}, INFINITY, false);
  assert(tr.Tokens() == 1 && !tr.ShouldStop());
  tr.RecordDeviceRow({0, 0, -1, 10}, NAN, true);
  assert(tr.ShouldStop() && tr.Summary().mean_entropy == 0 && tr.Summary().mean_chosen_logp == 0);
  tr.Reset(true);
  tr.RecordDeviceRow({0x1p-40f, -20, 0, 0x1p+40f}, 0x1p+40f);
  assert(tr.Summary().mean_chosen_logp == -0x1p-40);
  for (auto xs : {std::vector<float>(256, 5), std::vector<float>{-INFINITY, NAN, 1, 2, INFINITY},
                  std::vector<float>{-100, 25, 24, 20}, std::vector<float>{INFINITY, NAN},
                  std::vector<float>{-INFINITY}, std::vector<float>{3}}) {
    float peak = -INFINITY;
    for (float x : xs) if (std::isfinite(x)) peak = std::max(peak, x);
    const auto ref = ConfidenceTracker::ScoreLogits(xs, 0);
    double z = 0;
    for (float x : xs) if (std::isfinite(x)) z += std::exp(double(x) - peak);
    DeepConfRow row{z ? float(std::log(z)) : NAN, float(-20 * ref.tok_conf), float(ref.tok_entropy), peak};
    for (int id = 0; id < int(xs.size()); ++id) {
      tr.Reset(true);
      tr.RecordDeviceRow(row, xs[id]);
      const auto want = ConfidenceTracker::ScoreLogits(xs, id);
      const auto got = tr.Summary();
      assert(Near(got.mean_conf, want.tok_conf, 1e-5));
      assert(Near(got.mean_entropy, want.tok_entropy));
      assert(Near(got.mean_chosen_logp, want.chosen_logp));
    }
  }
}

void CheckMergeAndTrace() {
  using M = deepconf::Moments<double>;
  std::mt19937 rng(1473);
  ConfidenceTracker device, cpu;
  device.Reset(true, 4.0, 150);
  cpu.Reset(true, 4.0, 150);
  for (int step = 0; step < 2049; ++step) {
    std::vector<float> xs(3 + rng() % 18);
    M a{}, b{}, c{};
    for (size_t j = 0; j < xs.size(); ++j) {
      xs[j] = float(int(rng() % 160) - 80) / 16;
      auto& part = j % 3 == 0 ? a : j % 3 == 1 ? b : c;
      part = part.Merge({xs[j], 1, 0});
    }
    const auto left = a.Merge(b).Merge(c), right = a.Merge(b.Merge(c));
    assert(Near(left.z, right.z, 1e-12) && Near(left.w, right.w, 1e-12) && left.m == right.m);
    const int chosen = int(rng() % xs.size());
    const auto ref = ConfidenceTracker::ScoreLogits(xs, chosen);
    const bool allow = rng() & 1;
    const double log_z = std::log(left.z);
    device.RecordDeviceRow({float(log_z), float(-20 * ref.tok_conf), float(log_z + left.w / left.z), float(left.m)},
                           xs[chosen], allow);
    cpu.Record(ref, allow);
    assert(device.ShouldStop() == cpu.ShouldStop());
  }
  const auto a = cpu.Summary(), b = device.Summary();
  assert(Near(a.mean_conf, b.mean_conf) && Near(a.min_win_conf, b.min_win_conf));
  assert(Near(a.mean_chosen_logp, b.mean_chosen_logp) && Near(a.mean_entropy, b.mean_entropy));
  assert(Near(a.tail_conf, b.tail_conf) && Near(a.bottom10_conf, b.bottom10_conf));
  const M corrected = M{2, 4, 3}.Stein(0.5);
  assert(Near(corrected.z, 4 * std::exp(-0.25)) && Near(corrected.w, 5 * std::exp(-0.25)));
  assert(!deepconf::NeedsExact(15.0, 100.0) && deepconf::NeedsExact(15.001, 100.0));
}
}  // namespace

int main() {
  assert(ConfidenceTracker::DeviceConfidence({2, -90, 0, 1}) == 4.5);
  assert(ConfidenceTracker::DeviceConfidence({NAN, -90, 0, 1}) == 0);
  assert(ConfidenceTracker::DeviceConfidence({2, -INFINITY, 0, 1}) == 0);
  assert(deepconf::ValidShape(deepconf::kMaxVocab, 32));
  assert(!deepconf::ValidShape(deepconf::kMaxVocab + 1, 1));
  assert(!deepconf::ValidShape(0, 1) && !deepconf::ValidShape(40, -1));
  assert(!deepconf::ValidShape(40, 33));
  CheckDeviceRows();
  CheckMergeAndTrace();
  CheckExactSingleTokenMetrics();
  CheckSlidingWindowAndBottom10();
  CheckOnlineEarlyStop();
  CheckRandomizedInvariants();
  std::puts("confidence_test passed");
  return 0;
}
