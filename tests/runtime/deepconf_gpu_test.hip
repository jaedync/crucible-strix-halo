// Build with hipcc -std=c++20 -O3 --offload-arch=gfx1151. Test without model files.
#include "../../engine/runtime/confidence.h"
#include "../../engine/runtime/sampling_shortlist.h"
#include "../../engine/runtime/sampling_topk_gpu.h"
#include "../../engine/exl3/head_screen.h"
#include "../../engine/runtime/deepconf_readout.h"

#include <bit>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace {
using namespace crucible;
namespace dc = crucible::deepconf;

void Check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
void Hip(hipError_t e) { Check(e == hipSuccess, hipGetErrorString(e)); }

template <typename T>
struct Buffer {
  T* p;
  explicit Buffer(size_t n) { Hip(hipMalloc(&p, n * sizeof(T))); }
  Buffer(const Buffer&) = delete;
  ~Buffer() { if (hipFree(p) != hipSuccess) std::abort(); }
  void Put(std::span<const T> v) { Hip(hipMemcpy(p, v.data(), v.size_bytes(), hipMemcpyHostToDevice)); }
  std::vector<T> Get(size_t n) const {
    std::vector<T> v(n);
    Hip(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

void Compare(DeepConfRow row, std::span<const float> xs, int chosen) {
  const auto want = ConfidenceTracker::ScoreLogits(xs, chosen);
  ConfidenceTracker tr;
  tr.Reset(true);
  tr.RecordDeviceRow(row, xs[chosen]);
  const auto got = tr.Summary();
  const bool empty = std::none_of(xs.begin(), xs.end(), [](float x) { return std::isfinite(x); });
  Check(std::isnan(row.log_z) == empty, "empty row sentinel");
  Check(std::abs(want.tok_conf - got.mean_conf) < 1e-4, "top-20 confidence");
  Check(std::abs(want.chosen_logp - got.mean_chosen_logp) < 1e-4, "chosen logp");
  Check(std::abs(want.tok_entropy - got.mean_entropy) < 1e-4, "entropy");
}

// Exercise the actual Q2 transform, both GEMVs, WMMA, and the sparse rescore.
// A zero input has exactly 128 units of mass per unselected block. A second
// copy of each GEMV half wave or a missing masked block fails this check.
void CheckQ2() {
  constexpr int h = kHeadScreenDimQwen4, n = 16384, k = 6, groups = n / 128, top_b = 32;
  constexpr int rows = kHeadScreenMaxRows;
  static_assert(rows == 32);
  std::mt19937 rng(77);
  std::vector<uint32_t> packed(size_t(h) * n * k / 32);
  for (auto& word : packed) word = rng();
  Buffer<uint32_t> tiles(packed.size());
  tiles.Put(packed);
  Buffer<__half> su(h), sv(n), xh(rows * h);
  su.Put(std::vector<__half>(h, __float2half(1)));
  sv.Put(std::vector<__half>(n, __float2half(0x1p-24f)));
  bool rejected = false;
  try { HeadScreenWeights bad(tiles.p, su.p, sv.p, h, n, k, 1, true); }
  catch (const std::domain_error&) { rejected = true; }
  Check(rejected, "subnormal FP16 screen scale");
  sv.Put(std::vector<__half>(n, __float2half(0.5)));
  HeadScreenWeights weights(tiles.p, su.p, sv.p, h, n, k, 1, true);
  std::vector<float> error(groups);
  Hip(hipMemcpy(error.data(), weights.BlockErrors(), groups * sizeof(float), hipMemcpyDeviceToHost));
  for (float v : error) Check(std::isfinite(v) && v > 0, "block error");
  HeadScreenWorkspace ws;
  ws.Init(h, n);
  Buffer<float> x(rows * h), logits(rows * n);
  Buffer<int> ids(rows);
  DeepConfReadout scores;
  std::vector<float> src(rows * h);
  for (int i = h; i < int(src.size()); ++i) src[i] = float(int(rng() % 1024) - 512) / 2048;
  x.Put(src);
  std::vector<DeepConfRow> ref_scores(rows);
  for (int off : {0, 16}) {
    weights.Score(x.p + off * h, xh.p, 16, top_b, ids.p, ws, nullptr, scores.Begin(16), logits.p);
    Hip(hipDeviceSynchronize());
    std::copy_n(scores.Rows().begin(), 16, ref_scores.begin() + off);
  }
  for (int r : {1, 2, 3, 4, 8, 16, 17, 24, 31, 32}) {
    weights.Score(x.p, xh.p, r, top_b, ids.p, ws);
    const auto expected = ids.Get(r);
    weights.Score(x.p, xh.p, r, top_b, ids.p, ws, nullptr, scores.Begin(r), logits.p);
    Hip(hipGetLastError());
    const auto tagged = ids.Get(r);
    if (r > 16) {
      Check(std::memcmp(scores.Rows().data(), ref_scores.data(), r * sizeof(DeepConfRow)) == 0,
            "wide Q2 confidence differs from 16-row tiles");
    }
    Check(dc::Fallback(tagged[0]), "missing flat Q2 retry");
    for (int i = 0; i < r; ++i) Check((tagged[i] & ~dc::kRetry) == expected[i], "screen draw changed");
    const auto norm = logits.Get(r);
    const auto inputs = xh.Get(size_t(r) * h);
    for (int i = 0; i < r; ++i) {
      double ref = 0;
      for (int j = 0; j < h; ++j) ref += std::pow(double(float(inputs[i * h + j])), 2);
      Check(std::abs(norm[i] - ref) < 1e-4, "rounded input norm");
    }
    std::vector<dc::Moments<float>> coarse(groups);
    Hip(hipMemcpy(coarse.data(), logits.p + r, groups * sizeof(coarse[0]), hipMemcpyDeviceToHost));
    int masked = 0;
    for (auto g : coarse) {
      if (!g.z) ++masked;
      else Check(g.z == 128 && g.w == 0 && g.m == 0, "Q2 block mass");
    }
    Check(masked == top_b, "Q2 excluded blocks");
  }
}

void CheckMappedRetry() {
  constexpr int rows = 4;
  Buffer<float> x(size_t(rows) * kVocab);
  Buffer<dc::TileSummary> tiles(dc::Tiles(kVocab) * rows);
  DeepConfReadout scores;
  std::vector<float> raw(size_t(rows) * kVocab, -2.0f);
  std::vector<int> ids{dc::kRetry, 1, dc::kRetry + 2, dc::kRetry + 3};
  for (int i = 0; i < rows; ++i) raw[i * kVocab + i] = 8;
  Hip(hipMemset(x.p, 0, raw.size() * sizeof(float)));
  dc::Launch(x.p, kVocab, rows, tiles.p, scores.Begin(rows), nullptr);
  Hip(hipDeviceSynchronize());
  int calls = 0;
  scores.Resolve(ids, x.p, reinterpret_cast<float*>(tiles.p), nullptr, [&] { ++calls; x.Put(raw); });
  Check(calls == 1 && scores.RetryMask() == 13, "mixed retry mask");
  for (int r : {0, 2, 3}) {
    Check(ids[r] == r, "retry changed token");
    Compare(scores.Rows()[r], std::span(raw).subspan(r * kVocab, kVocab), r);
  }
  Check(scores.Rows()[1].max_logit == 0, "retry changed a valid row");
  std::vector<DeepConfReadout::SavedRow> mixed(rows);
  scores.Save(mixed, 0, 1, 3);
  scores.Save(mixed, 3, 0, 1);
  scores.Restore(mixed);
  Check(scores.RetryMask() == 11 && scores.Rows()[2].max_logit == 0, "mixed pass order");
  ConfidenceTracker trace;
  trace.Reset(true);
  scores.RecordGreedy(trace, 0);
  Check(std::abs(trace.Summary().mean_chosen_logp + 8.0 + scores.Rows()[0].log_z) < 1e-6, "screened greedy logit");
  scores.Begin(rows);
  scores.Resolve(ids, x.p, reinterpret_cast<float*>(tiles.p), nullptr, [&] { ++calls; });
  Check(calls == 1 && scores.RetryMask() == 0, "retry persisted across passes");
  scores.BeginPrefill(rows);
  for (const auto& row : scores.Rows())
    Check(row.top20_logp_sum == 0 && row.max_logit == 0 && row.log_z == 0 && row.entropy == 0, "stale prefill row");
}

void CheckSampling() {
  using namespace crucible::sampling;
  constexpr int vocab = 8192, rows = 4;
  std::vector<float> x(vocab * rows, -4.0f);
  std::vector<int> peaks(rows);
  for (int r = 0; r < rows - 1; ++r) {
    peaks[r] = 300 + r;
    x[r * vocab + peaks[r]] = 0;
    x[r * vocab + 1] = -1;
    x[r * vocab + 2] = std::nextafter(-1.0f, -2.0f);
    x[r * vocab + 3] = std::nextafter(-1.0f, 0.0f);
  }
  Buffer<float> device(x.size());
  device.Put(x);
  Buffer<Shortlist> out(rows);
  Options o;
  o.temperature = 1;
  o.top_p = 1;
  o.min_p = std::exp(-1.0);
  o.seed = 134;
  const auto lists = CollectShortlists<true>(device.p, vocab, peaks, o, 123, out.p);
  for (int r = 0; r < rows - 1; ++r) {
    Check(lists[r].count == 3, "min-p boundary");
    const auto xs = std::span(x).subspan(r * vocab, vocab);
    const auto token = ShortlistDraw(lists[r], o, 123 + r);
    Check(token && *token == FromLogits(xs, o).KeyedSample(o.seed, 123 + r), "min-p draw");
    Check(ChosenLogit(lists[r], *token) == xs[*token], "min-p raw logit");
  }
  Check(!ShortlistDraw(lists.back(), o, 123), "min-p overflow");
  GpuShortlist gpu;
  ShortlistRowSpecs specs{};
  specs.k[0] = 2;
  int reverse[2] = {1, 0};
  Buffer<int> mapping(2);
  mapping.Put(reverse);
  const auto packets = gpu.SelectRescoredPackets(device.p, mapping.p, 2, 1, 256, specs);
  Check(!packets.empty() && ChosenLogit(packets[0], 129) == x[1], "rescored raw logit");
  Check(!ChosenLogit(packets[0], 999), "missing packet ID");
}

void CheckExact(int vocab) {
  constexpr int rows = 32;
  std::mt19937 rng(vocab);
  std::normal_distribution<float> dist(0, 4);
  std::vector<float> logits(rows * vocab);
  for (auto& v : logits) v = dist(rng);
  std::vector<int> want_ids;
  for (int r = 0; r < rows; ++r) {
    auto xs = std::span(logits).subspan(r * vocab, vocab);
    if (r == 1) std::fill(xs.begin(), xs.end(), 0.25f);
    if (r == 2) xs.back() = 80;
    if (r >= 3 && r <= 6) std::fill(xs.begin(), xs.end(), -INFINITY);
    if (r == 4) xs.front() = 7;
    if (r == 5) { xs[0] = NAN; xs[1] = INFINITY; }
    if (r == 6) for (int j = 0; j < std::min(17, vocab); ++j) xs[j] = float(j);
    if (r == 7) { xs[0] = NAN; xs.back() = INFINITY; }
    if (r == 8) xs[1] = xs.back() = 30;
    if (r == 9) std::fill_n(xs.begin(), std::min(26, vocab), 30);
    if (r == 10) std::fill(xs.begin(), xs.end(), 0x1p+50f);
    if (r == 11 && vocab > 1024) for (int j = 0; j < 4; ++j) xs[j * 256 + 1] = 21 + j;
    const bool bad = std::any_of(xs.begin(), xs.end(), [](float x) { return !(x < INFINITY); });
    want_ids.push_back(bad ? -1 : int(std::max_element(xs.begin(), xs.end()) - xs.begin()));
  }
  Buffer<float> x(logits.size());
  Buffer<int> ids(rows);
  Buffer<DeepConfRow> out(rows);
  Buffer<dc::TileSummary> tiles(rows * dc::Tiles(vocab));
  x.Put(logits);
  std::vector<DeepConfRow> ref;
  for (int r = rows; r > 0; --r) {
    dc::Launch(x.p, vocab, r, tiles.p, out.p, ids.p);
    Hip(hipGetLastError());
    const auto got = out.Get(r);
    if (r == rows) {
      ref = got;
      Check(ids.Get(r) == want_ids, "argmax id or nonfinite flag");
      for (int i = 0; i < rows; ++i)
        Compare(got[i], std::span(logits).subspan(i * vocab, vocab), i % vocab);
    }
    Check(!std::memcmp(ref.data(), got.data(), r * sizeof(DeepConfRow)), "batch dependence");
  }
  std::printf("exact V=%d R=1..32 passed\n", vocab);
}

// Screened blocks deliberately come in reverse order. Poison their coarse
// mass to detect double counting and require the lower global ID on ties.
void CheckScreened() {
  constexpr int blocks = 512, n = blocks * 128, keep = 32, selected = keep * 128;
  constexpr int rows = 16;
  std::vector<float> exact(rows * n, 0), sparse(rows * selected);
  std::vector<int> map(rows * keep);
  std::vector<dc::Moments<float>> tail(rows * blocks);
  std::mt19937 rng(721);
  std::normal_distribution<float> error(0, 0.75f);
  for (int r = 0; r < rows; ++r) {
    const bool flat = r == 0;
    auto raw = std::span(exact).subspan(r * n, n);
    for (int g = 0; g < blocks; ++g) {
      auto& stats = tail[r * blocks + g];
      if (g < keep) {
        stats = {50, 128, 0};
        map[r * keep + keep - 1 - g] = g;
        for (int j = 0; j < 128; ++j) {
          const float x = !flat && !j ? 10.0f : 0.0f;
          sparse[r * selected + (keep - 1 - g) * 128 + j] = raw[g * 128 + j] = x;
        }
      } else {
        const bool noisy = r > 1;
        for (int j = 0; j < 128; ++j) stats = stats.Merge({noisy ? error(rng) : 0, 1, 0});
        if (noisy) stats = stats.Stein(0.75f * 0.75f);
      }
    }
  }
  Buffer<dc::Moments<float>> coarse(tail.size());
  Buffer<float> x(sparse.size()), fractions(rows);
  Buffer<int> chosen(map.size()), ids(rows);
  Buffer<DeepConfRow> out(rows);
  Buffer<dc::TileSummary> tiles(rows * dc::Tiles(n));
  coarse.Put(tail);
  x.Put(sparse);
  chosen.Put(map);
  dc::Launch(x.p, selected, rows, tiles.p, out.p, ids.p, nullptr, chosen.p, {coarse.p, blocks, fractions.p});
  Hip(hipGetLastError());
  const auto got = out.Get(rows);
  const auto peaks = ids.Get(rows);
  const auto frac = fractions.Get(rows);
  Check(dc::Fallback(peaks.front()) && frac[0] > 0.15f, "flat tail must use full logits");
  Buffer<float> full(n);
  full.Put(std::span(exact).first(n));
  dc::Launch(full.p, n, 1, tiles.p, out.p, nullptr);
  Hip(hipGetLastError());
  Compare(out.Get(1)[0], std::span(exact).first(n), 0);
  Compare(got[1], std::span(exact).subspan(n, n), 0);
  double conf = 0, entropy = 0;
  for (int r = 1; r < rows; ++r) {
    Check(peaks[r] == 0 && frac[r] > 0 && frac[r] < 0.15f, "screen mapping or mass");
    const auto want = ConfidenceTracker::ScoreLogits(std::span(exact).subspan(r * n, n), 0);
    conf += std::abs(-double(got[r].top20_logp_sum) / 20 - want.tok_conf);
    entropy += std::abs(double(got[r].entropy) - want.tok_entropy);
  }
  conf /= rows - 1;
  entropy /= rows - 1;
  std::printf("Stein MAE: conf %.6g, entropy %.6g\n", conf, entropy);
  Check(conf < 0.002 && entropy < 0.01, "Stein correction");
}

}  // namespace

int main() {
  for (auto [n, r] : {std::pair{0, 1}, {dc::kMaxVocab + 1, 1}, {1, -1}, {1, 33}}) {
    bool refused = false;
    try { dc::Launch(nullptr, n, r, nullptr, nullptr, nullptr); }
    catch (const std::invalid_argument&) { refused = true; }
    Check(refused, "invalid DeepConf dimensions");
  }
  CheckMappedRetry();
  CheckQ2();
  CheckSampling();
  CheckScreened();
  for (int v : {7, 1023, 1024, 1025, 129280, 248320, 262144}) CheckExact(v);
}
