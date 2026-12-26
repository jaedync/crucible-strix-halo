// Live Qwen4 check. Build as a modular Engine TU, link the modular kernel
// objects and host libraries, and supply 16 lines of comma-separated IDs.
#define ENGINE_LIBRARY
#include "../../engine/engine.hip"

#include <bit>
#include <numeric>

namespace {
using Prompts = std::vector<std::vector<int>>;
constexpr int kSteps = 160;

void Require(bool ok, const char* failure) {
  if (!ok) throw std::runtime_error(failure);
}

// Change only the optional sink between arms. No checkpoint reload, weight
// migration, alternate binary, or random initial state enters the measurement.
struct EngineStateIO {
  static void Attach(Engine& eng, DeepConfReadout* sink) { eng.confidence_ = sink; }
  // Read statistics only from passes that kept the coarse storage. An exact
  // retry reuses this buffer for the full projection, including the other rows.
  static std::vector<double> RawAdjustment(Engine& eng, DeepConfReadout& sink) {
    if (!eng.HasHeadScreen() || sink.RetryMask()) return {};
    const int rows = int(sink.Rows().size()), blocks = kVocab / 128;
    std::vector<float> errors(blocks), norms(rows);
    std::vector<deepconf::Moments<float>> coarse(rows * blocks);
    HIP_OK(hipMemcpy(errors.data(), eng.head_screen_->BlockErrors(), blocks * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(norms.data(), eng.logits_, rows * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(coarse.data(), eng.logits_ + rows, coarse.size() * sizeof(coarse[0]), hipMemcpyDeviceToHost));
    std::vector<double> shift(rows);
    for (int r = 0; r < rows; ++r) {
      const auto& score = sink.Rows()[r];
      double delta = 0;
      for (int i = 0; i < blocks; ++i) {
        const auto& g = coarse[r * blocks + i];
        if (!g.z) continue;
        const double var = double(norms[r]) * errors[i] / (128 * kHidden);
        delta += std::exp(double(g.m) - score.max_logit) * g.z * std::expm1(0.5 * var);
      }
      shift[r] = std::log1p(delta * std::exp(-double(score.log_z)));
    }
    return shift;
  }
  static void Inspect(Engine& eng) {
    Require(eng.HasHeadScreen() != NumericsExact(), "unexpected head regime");
    if (!eng.HasHeadScreen()) return;
    std::vector<float> errors(kVocab / 128);
    HIP_OK(hipMemcpy(errors.data(), eng.head_screen_->BlockErrors(), errors.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (float v : errors) Require(v > 0 && std::isfinite(v), "invalid block error");
    const double sum = std::accumulate(errors.begin(), errors.end(), 0.0);
    std::printf("blocks=%zu weight_mse=%.9g\n", errors.size(), sum / (double(kVocab) * kHidden));
  }
};

Prompts ReadPrompts(const char* path) {
  Prompts prompts;
  std::ifstream file(path);
  for (std::string line; std::getline(file, line);) {
    auto ids = BatchIds(line);
    Require(!ids.empty() && ids.size() < 512 && ValidTokenIds(ids, kVocab), "invalid test prompt");
    prompts.push_back(std::move(ids));
  }
  Require(file.eof() && prompts.size() == kMaxStreams, "expected 16 prompts");
  return prompts;
}

std::vector<int> Start(Engine& eng, const Prompts& prompts, int streams) {
  std::vector<int> next(streams);
  for (int s = 0; s < streams; ++s) {
    eng.SelectStream(s);
    eng.Reset();
    const auto& ids = prompts[s];
    for (int i = 0; i < int(ids.size()); i += kMaxRows) {
      const int n = std::min(kMaxRows, int(ids.size()) - i);
      next[s] = eng.Forward(ids.data() + i, n, 0, n).back();
    }
  }
  return next;
}

void Timed(Engine& eng, DeepConfReadout& sink, const Prompts& prompts, int streams, std::string_view order) {
  std::vector<int> slots(streams);
  std::iota(slots.begin(), slots.end(), 0);
  std::vector<int> reference;
  std::vector<double> a, b;
  for (char arm : order) {
    EngineStateIO::Attach(eng, arm == 'B' ? &sink : nullptr);
    auto next = Start(eng, prompts, streams);
    std::vector<int> ids;
    ids.reserve(kSteps * streams);
    std::vector<ConfidenceTracker> traces(streams);
    for (auto& tr : traces) tr.Reset(true);
    int retries = 0;
    std::printf("BEGIN %c %d\n", arm, streams);
    std::fflush(stdout);
    const double start = Now();
    for (int i = 0; i < kSteps; ++i) {
      next = eng.ForwardBatch(next, slots);
      ids.insert(ids.end(), next.begin(), next.end());
      if (arm == 'B') {
        retries += std::popcount(sink.RetryMask());
        for (int s = 0; s < streams; ++s) sink.RecordGreedy(traces[s], s);
      }
    }
    const double elapsed = Now() - start;
    std::printf("END %c %d %.8f %zu %d\n", arm, streams, elapsed, ids.size(), retries);
    std::fflush(stdout);
    if (reference.empty()) reference = ids;
    Require(ids == reference, "token difference");
    if (arm == 'B') for (auto& tr : traces) Require(tr.Tokens() == kSteps, "missing scores");
    (arm == 'B' ? b : a).push_back(elapsed);
  }
  Require(a.size() == b.size() && !a.empty(), "unbalanced run");
  const double ratio = std::accumulate(a.begin(), a.end(), 0.0) / std::accumulate(b.begin(), b.end(), 0.0);
  std::printf("C=%d pairs=%zu diffs=0 throughput_drop_pct=%.5f\n", streams, a.size(), 100 * (1 - ratio));
}

void Calibrate(Engine& eng, DeepConfReadout& sink, const Prompts& prompts) {
  EngineStateIO::Attach(eng, &sink);
  constexpr int n = kMaxStreams;
  std::vector<int> slots(n);
  std::iota(slots.begin(), slots.end(), 0);
  auto ids = Start(eng, prompts, n);
  double conf = 0, entropy = 0, window = 0, worst = 0, chosen = 0;
  int retries = 0, packets_ok = 0, windows = 0, compared = 0;
  double raw_error = 0, corrected_error = 0;
  std::vector<std::vector<double>> errors(n);
  sampling::ShortlistRowSpecs specs{};
  std::fill_n(specs.k, n, 20);
  for (int step = 0; step < kSteps; ++step) {
    ids = eng.ForwardBatch(ids, slots);
    const auto adjustment = EngineStateIO::RawAdjustment(eng, sink);
    const auto packets = eng.TargetShortlistPackets(n, 0, specs);
    const auto logits = eng.CopyLogits(n);
    for (int r = 0; r < n; ++r) {
      const auto row = std::span(logits).subspan(size_t(r) * kVocab, kVocab);
      const auto ref = ConfidenceTracker::ScoreLogits(row, ids[r]);
      ConfidenceTracker tr;
      tr.Reset(true);
      sink.RecordGreedy(tr, r);
      const auto score = tr.Summary();
      const double delta = score.mean_conf - ref.tok_conf;
      errors[r].push_back(delta);
      if (!adjustment.empty()) {
        ++compared;
        raw_error += std::abs(delta + adjustment[r]);
        corrected_error += std::abs(delta);
      }
      conf += std::abs(delta);
      chosen += std::abs(score.mean_chosen_logp - ref.chosen_logp);
      entropy += std::abs(score.mean_entropy - ref.tok_entropy);
      const bool retry = sink.RetryMask() & (1u << r);
      if (retry) ++retries;
      if (NumericsExact() || retry) worst = std::max({worst, std::abs(delta), std::abs(score.mean_entropy - ref.tok_entropy)});
      if (!packets.empty() && sampling::ChosenLogit(packets[r], ids[r])) ++packets_ok;
      if (errors[r].size() >= kConfidenceWindow) {
        window += std::abs(std::accumulate(errors[r].end() - kConfidenceWindow, errors[r].end(), 0.0) / kConfidenceWindow);
        ++windows;
      }
    }
  }
  if (compared) std::printf("matched rows=%d raw_mae=%.8g corrected_mae=%.8g\n", compared,
                            raw_error / compared, corrected_error / compared);
  constexpr double total = kSteps * n;
  std::printf("calibration rows=%.0f retries=%d packets=%d conf_mae=%.8g entropy_mae=%.8g chosen_mae=%.8g "
              "windows=%d window_mae=%.8g exact_max=%.8g\n", total, retries, packets_ok, conf / total,
              entropy / total, chosen / total, windows, window / windows, worst);
  Require(worst < 1e-4 && window / windows < 0.05, "calibration tolerance");
}

void Overlap(Engine& eng, DeepConfReadout& sink, const Prompts& prompts) {
  EngineStateIO::Attach(eng, &sink);
  eng.SelectStream(0);
  eng.Reset();
  constexpr int n = 4;
  Require(prompts[0].size() >= n, "short prompt");
  const auto ids = eng.Forward(prompts[0].data(), n, 0, 1, {}, 0);
  const auto logits = eng.CopyLogits(n);
  for (int r = 0; r < n; ++r) {
    const auto row = std::span(logits).subspan(r * size_t(kVocab), kVocab);
    const auto ref = ConfidenceTracker::ScoreLogits(row, ids[r]);
    const auto got = sink.Rows()[r];
    const bool exact = NumericsExact() || (sink.RetryMask() & (1u << r));
    Require(std::abs(-got.top20_logp_sum / 20.0 - ref.tok_conf) < (exact ? 1e-4 : 0.3), "async head score");
  }
  std::puts("async verify: 4 rows passed");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4 || EngineStartDefaults() || EngineStartNumerics()) return 2;
  const auto prompts = ReadPrompts(argv[2]);
  DeepConfReadout sink;
  Engine eng(argv[1], 1024, 0, 0, false, false, &sink);
  eng.ConfigureStreams(kMaxStreams);
  Require(eng.MaxPassRows() >= kMaxStreams, "model cannot run 16 rows");
  eng.WarmPlans(kMaxStreams);
  EngineStateIO::Inspect(eng);
  if (std::string_view(argv[3]) == "check") {
    Overlap(eng, sink, prompts);
    Calibrate(eng, sink, prompts);
  } else {
    Timed(eng, sink, prompts, 1, argv[3]);
    Timed(eng, sink, prompts, kMaxStreams, argv[3]);
  }
}
