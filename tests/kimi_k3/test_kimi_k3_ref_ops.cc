// Kimi K3 reference parts one by one, each against a closed form: SiTU-GLU, the norms, Block AttnRes, KDA, gated MLA
// with extra NoPE key channels, DSA selection and the latent MoE.
#include "fixture.h"
#include "oracle.h"

#include <array>
#include <numeric>

using namespace kimi_k3_test;
using Values = std::vector<float>;

namespace {

bool Near(double a, double b, double tolerance = 1e-6) {
  return std::fabs(a - b) <= tolerance * std::max(1.0, std::fabs(b));
}

double Logistic(double x) { return 1.0 / (1.0 + std::exp(-x)); }

void TestSitu() {
  for (const float gate : {-30.0f, -4.0f, -0.5f, 0.0f, 0.25f, 3.0f, 9.0f}) {
    for (const float up : {-200.0f, -25.0f, -1.0f, 0.0f, 2.0f, 60.0f}) {
      const double want = 4 * std::tanh(gate / 4.0) * Logistic(gate) * 25 * std::tanh(up / 25.0);
      CHECK(Near(k3::SituGlu(gate, up, 4.0f, 25.0f), want));
    }
  }
  // Each factor saturates at its own cap, for both signs and past the FP32 range of exp.
  CHECK(k3::SituGlu(1e30f, 1e30f, 4.0f, 25.0f) == 100.0f && k3::SituGlu(INFINITY, -INFINITY, 4.0f, 25.0f) == -100.0f);
  CHECK(k3::SituGlu(1e30f, 1.0f, 4.0f, 25.0f) < 4.0f && k3::SituGlu(1e30f, 1.0f, 25.0f, 4.0f) > 24.0f);
  CHECK(k3::SituGlu(-1e30f, 1e30f, 4.0f, 25.0f) == 0.0f);
  CHECK(std::isnan(k3::SituGlu(NAN, 1.0f, 4.0f, 25.0f)) && std::isnan(k3::SituGlu(1.0f, NAN, 4.0f, 25.0f)));

  // A kernel stores the two projections in two planes or as adjacent pairs. Both layouts give the same row.
  Random rng(3);
  const int n = 37;
  const Values planes = rng.Values(size_t(2 * n), 60.0f);
  Values pairs(size_t(2 * n)), a(static_cast<size_t>(n)), b(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    pairs[size_t(2 * i)] = planes[size_t(i)];
    pairs[size_t(2 * i + 1)] = planes[size_t(n + i)];
  }
  const std::span<const float> plane(planes), pair(pairs);
  k3::SituGluRow(plane.first(n), plane.last(n), 1, 4.0f, 25.0f, a);
  k3::SituGluRow(pair, pair.subspan(1), 2, 4.0f, 25.0f, b);
  CHECK_REFUSES(k3::SituGluRow(plane.first(n - 1), plane.last(n), 1, 4.0f, 25.0f, a), "stride");
  CHECK_REFUSES(k3::SituGluRow(pair, pair.subspan(2), 2, 4.0f, 25.0f, b), "stride");
  CHECK_REFUSES(k3::SituGluRow(pair, pair, 0, 4.0f, 25.0f, b), "stride");
  CHECK(a == b && a[5] == k3::SituGlu(planes[5], planes[size_t(n + 5)], 4.0f, 25.0f));

  // BF16 storage rounds to the nearest value and to even on a tie.
  CHECK(k3::RoundToBf16(1.0f + 0x1p-8f) == 1.0f && k3::RoundToBf16(1.0f + 0x3p-8f) == 1.0f + 0x1p-6f);
  CHECK(k3::RoundToBf16(1.0f + 0x1.01p-8f) == 1.0f + 0x1p-7f && k3::RoundToBf16(-100.0f) == -100.0f);
  CHECK(std::isnan(k3::RoundToBf16(NAN)) && k3::RoundToBf16(3.4e38f) == INFINITY);

  // The MLP runs gate and up on the input and down on the product.
  const k3::GluMlp m{1, 2, {1.0f, -2.0f}, {3.0f, 0.5f}, {1.0f, 10.0f}};
  const Values x = {1.5f};
  const double want = k3::SituGlu(1.5f, 4.5f, 4.0f, 25.0f) + 10.0 * k3::SituGlu(-3.0f, 0.75f, 4.0f, 25.0f);
  CHECK(Near(k3::RunGlu(m, x, 4.0f, 25.0f)[0], want));
}

void TestNorms() {
  const Values x = {3.0f, 4.0f}, gain = {1.0f, 2.0f}, bias = {0.5f, -1.0f};
  const Values rms = k3::RmsNorm(x, gain, 0.5f);
  CHECK(Near(rms[0], 3 / std::sqrt(13.0)) &&
        Near(rms[1], 8 / std::sqrt(13.0)));  // mean square 12.5, epsilon in the root
  const Values layer = k3::LayerNorm(x, gain, bias, 0.75f);
  CHECK(Near(layer[0], -0.5 + 0.5) && Near(layer[1], 2 * 0.5 - 1.0));  // variance 0.25, epsilon in the root
  CHECK_REFUSES(k3::RmsNorm(x, Values{1.0f}, 0.5f), "size");
  CHECK_REFUSES(k3::Multiply(Values(5), x), "size");
  CHECK_REFUSES(k3::RmsNorm({}, {}, 0.5f), "empty");
  CHECK_REFUSES(k3::LayerNorm({}, {}, {}, 0.5f), "empty");
}

void TestAttnRes() {
  const float eps = 1e-12f;
  const Values x = {1.0f, -2.0f, 0.5f, 3.0f}, three = {3.0f, -6.0f, 1.5f, 9.0f}, ones(4, 1.0f);
  // Two collinear rows have one normalized value, so their scores are equal for each projection. The mix takes the raw
  // rows: the mean of x and 3x is 2x. A mix of normalized rows gives x / rms(x).
  for (const Values& projection : {Values(4, 0.0f), Values{0.7f, -0.2f, 1.1f, 0.4f}}) {
    const Values mixed = k3::ReadResiduals({ones, projection}, x, three, eps);
    for (size_t i = 0; i < 4; ++i) CHECK(Near(mixed[i], 2.0 * x[i]));
  }
  // Two other rows: the weights are a softmax of plain dot products, with no 1/sqrt(hidden) factor.
  const Values other = {2.0f, 0.0f, 0.0f, 0.0f}, gain = {0.5f, 1.0f, 1.0f, 1.0f}, projection = {1.0f, 0.0f, 0.0f, 0.5f};
  const double s0 = 0.5 * 1 / std::sqrt(14.25 / 4) + 0.5 * 3 / std::sqrt(14.25 / 4), s1 = 0.5 * 2 / 1.0;
  const double w0 = 1 / (1 + std::exp(s1 - s0));
  const Values mixed = k3::ReadResiduals({gain, projection}, x, other, eps);
  for (size_t i = 0; i < 4; ++i) CHECK(Near(mixed[i], w0 * x[i] + (1 - w0) * other[i]));
  // One source has the weight 1, and large scores stay finite.
  CHECK(k3::ReadResiduals({gain, projection}, Values{}, x, eps) == x);
  const Values far = k3::ReadResiduals({ones, Values{1e5f, 0, 0, 0}}, other, x, eps);
  CHECK(Near(far[0], 2.0) && Near(far[3], 0.0));
  CHECK_REFUSES(k3::ReadResiduals({ones, projection}, Values(5), x, eps), "size");
}

// Each sublayer adds its own basis vector and each read takes the plain mean of its sources, so an input shows exactly
// which outputs are in which source.
void TestAttnResSchedule() {
  const int layers = 9, block = 4, hidden = 2 * layers + 1;
  const auto unit = [&](int n) {
    Values v(size_t(hidden), 0.0f);
    v[size_t(n)] = 1.0f;
    return v;
  };
  const k3::ResidualRead mean{Values(size_t(hidden), 1.0f), Values(size_t(hidden), 0.0f)};
  const auto expect = [&](const Values& got, int sources, int seen) {
    for (int n = 0; n < hidden; ++n) CHECK(Near(got[size_t(n)], n < seen ? 1.0 / sources : 0.0));
  };
  const int attention_sources[] = {1, 2, 2, 2, 2, 3, 3, 3, 3}, mlp_sources[] = {2, 2, 2, 2, 3, 3, 3, 3, 4};
  k3::BlockResiduals residuals(block, layers, 1e-6f, unit(0));
  for (int l = 0; l < layers; ++l) {
    expect(residuals.AttentionInput(l, mean), attention_sources[l], 2 * l + 1);
    residuals.AddAttention(l, unit(2 * l + 1));
    expect(residuals.MlpInput(l, mean), mlp_sources[l], 2 * l + 2);
    residuals.AddMlp(l, unit(2 * l + 2));
  }
  expect(residuals.Output(mean), 4, hidden);
  CHECK(k3::AttnResRows(93, 12) == 9 && k3::AttnResRows(9, 4) == 4 && k3::AttnResRows(8, 4) == 3);
  k3::BlockResiduals early(block, layers, 1e-6f, unit(0));
  CHECK_REFUSES(early.MlpInput(0, mean), "order");
  CHECK_REFUSES(early.Output(mean), "order");
  // No sublayer comes after the last layer, and a refused output changes nothing.
  CHECK_REFUSES(residuals.AddAttention(layers, unit(0)), "order");
  CHECK_REFUSES(residuals.AttentionInput(INT32_MAX, mean), "order");
  CHECK_REFUSES(residuals.AttentionInput(-1, mean), "order");
  expect(residuals.Output(mean), 4, hidden);
  CHECK_REFUSES(k3::BlockResiduals(0, layers, 1e-6f, unit(0)), "block");
  CHECK_REFUSES(k3::BlockResiduals(block, layers, 1e-6f, {}), "embedding");
  CHECK_REFUSES(k3::AttnResRows(9, 0), "block");
}

// A sublayer output of the wrong width changes neither the step nor the bank, so the right output still fits after it.
void TestRefusedResidualOutput() {
  const k3::ResidualRead read{{1, 1}, {0, 0}};
  k3::BlockResiduals tried(1, 2, 1e-6f, {1, 2}), clean(1, 2, 1e-6f, {1, 2});
  for (int l = 0; l < 2; ++l) {
    CHECK_REFUSES(tried.AddAttention(l, Values{1}), "size");
    CHECK(tried.AttentionInput(l, read) == clean.AttentionInput(l, read));
    tried.AddAttention(l, Values{3, 4});
    clean.AddAttention(l, Values{3, 4});
    CHECK_REFUSES(tried.AddMlp(l, Values{1, 2, 3}), "size");
    CHECK(tried.MlpInput(l, read) == clean.MlpInput(l, read));
    tried.AddMlp(l, Values{5, 7});
    clean.AddMlp(l, Values{5, 7});
  }
  CHECK(tried.Output(read) == clean.Output(read));
}

k3::KimiK3Geometry OneHeadKda(int width) {
  auto g = TinyGeometry(false);
  g.hidden = width;
  g.kda_heads = 1;
  g.kda_head_dim = width;
  return g;
}

void TestKdaParts() {
  // The newest input meets the last tap.
  Values history(3 * 2, 0.0f);
  const Values newest_then_oldest = {0, 0, 0, 1, 1, 0, 0, 0};
  Values seen;
  for (float x : {5.0f, 6.0f, 7.0f, 8.0f, 9.0f}) {
    const Values y = k3::CausalConvStep(newest_then_oldest, 4, history, Values{x, x});
    seen.insert(seen.end(), y.begin(), y.end());
  }
  CHECK((seen == Values{5, 0, 6, 0, 7, 0, 8, 5, 9, 6}));
  CHECK((k3::PackConvFilters({1, 2}, {3, 4}, {5, 6}) == Values{1, 2, 3, 4, 5, 6}));
  CHECK_REFUSES(k3::PackConvFilters({1, 2}, {3}, {5, 6}), "size");

  // The decay is between exp(bound) and 1, and A_log multiplies the sum of the projection and the bias.
  auto g = OneHeadKda(2);
  Random rng(5);
  k3::KdaWeights w = RandomKda(rng, g);
  const Values x = {1.0f, -1.0f};
  std::fill(w.f_b.begin(), w.f_b.end(), 0.0f);
  w.a_log = {std::log(2.0f)};
  w.dt_bias = {1e6f, -1e6f};
  Values decay = k3::KdaDecay(w, g, x);
  CHECK(Near(decay[0], std::exp(-5.0)) && decay[1] == 1.0f);
  w.dt_bias = {0.5f, 0.0f};
  decay = k3::KdaDecay(w, g, x);
  CHECK(Near(decay[0], std::exp(-5.0 * Logistic(1.0))) && Near(decay[1], std::exp(-2.5)));
  w.f_a = {1, 0, 0, 1};
  w.f_b = {2, 0, 0, 3};
  decay = k3::KdaDecay(w, g, x);
  CHECK(Near(decay[0], std::exp(-5.0 * Logistic(5.0))) && Near(decay[1], std::exp(-5.0 * Logistic(-6.0))));

  // A write with a unit key and the gate 1 replaces the value under that key and keeps an orthogonal key.
  Values s(4, 0.0f);
  const Values one = {1, 1}, key = {0.6f, 0.8f}, across = {-0.8f, 0.6f};
  k3::KdaUpdate(s, one, key, Values{1, 2}, 1.0f);
  k3::KdaUpdate(s, one, across, Values{7, -7}, 1.0f);
  k3::KdaUpdate(s, one, key, Values{3, 4}, 1.0f);
  const auto read = [&](const Values& q) { return Values{s[0] * q[0] + s[2] * q[1], s[1] * q[0] + s[3] * q[1]}; };
  CHECK(MaxDiff(read(key), Values{3, 4}) < 1e-5f && MaxDiff(read(across), Values{7, -7}) < 1e-5f);
  // The decay multiplies the key axis before the write reads the old value.
  Values t = {1, 2, 3, 4};
  k3::KdaUpdate(t, Values{0.5f, 0.25f}, Values{1, 0}, Values{10, 20}, 0.5f);
  CHECK(MaxDiff(t, Values{5.25f, 10.5f, 0.75f, 1.0f}) < 1e-6f);
}

// A caller can use each operation without a whole model. So each one checks its own shapes before it reads or changes a
// value.
void TestKdaShapes() {
  Values s = {1, 2, 3, 4};
  const Values kept = s, two = {0.5f, 0.5f}, one = {1};
  CHECK_REFUSES(k3::KdaUpdate(s, two, two, one, 1.0f), "value");
  CHECK_REFUSES(k3::KdaUpdate(s, one, two, two, 1.0f), "decay");
  CHECK_REFUSES(k3::KdaUpdate(s, two, one, two, 1.0f), "matrix");
  CHECK(s == kept);
  Values history(2, 0.0f);
  CHECK_REFUSES(k3::CausalConvStep(Values{}, 0, history, two), "one tap");
  CHECK_REFUSES(k3::CausalConvStep(Values(3), 2, history, two), "filter");
  CHECK_REFUSES(k3::CausalConvStep(Values(6), 3, history, two), "history");

  const auto g = TinyGeometry(false);
  Random rng(9);
  const k3::KdaWeights w = RandomKda(rng, g);
  const Values x = rng.Values(size_t(g.hidden), 1.0f);
  k3::KdaState state(g);
  k3::KdaStep(w, g, state, x);
  const k3::KdaState before = state;
  const auto refuses = [&](auto edit, const char* name) {
    auto broken = w;
    edit(broken);
    CHECK_REFUSES(k3::KdaStep(broken, g, state, x), name);
    CHECK(state == before);
  };
  refuses([](auto& b) { b.q.pop_back(); }, "q has");
  refuses([](auto& b) { b.conv.pop_back(); }, "conv has");
  refuses([](auto& b) { b.b.resize(2 * 16); }, "b has");  // one write gate is missing
  refuses([](auto& b) { b.a_log.resize(2); }, "a_log has");
  refuses([](auto& b) { b.o_norm.pop_back(); }, "o_norm has");
  refuses([](auto& b) { b.o.clear(); }, "o has");
  auto broken = w;
  broken.a_log.resize(2);
  CHECK_REFUSES(k3::KdaDecay(broken, g, x), "a_log has");
  broken = w;
  broken.dt_bias.pop_back();
  CHECK_REFUSES(k3::KdaDecay(broken, g, x), "dt_bias has");
  CHECK_REFUSES(k3::KdaDecay(w, g, two), "size");
  auto flat = g;
  flat.kda_head_dim = 0;
  CHECK_REFUSES(k3::KdaDecay(w, flat, x), "kda_head_dim");
  CHECK_REFUSES(k3::KdaState{flat}, "kda_head_dim");
  auto cut = state;
  cut.matrix.pop_back();
  CHECK_REFUSES(k3::KdaStep(w, g, cut, x), "matrix");
  cut = state;
  cut.history.pop_back();
  CHECK_REFUSES(k3::KdaStep(w, g, cut, x), "the KDA history");
}

void TestKdaLayer() {
  const auto g = TinyGeometry(false);
  Random rng(7);
  const k3::KdaWeights w = RandomKda(rng, g);
  const auto run = [&](const k3::KdaWeights& weights) {
    Random input(8);
    k3::KdaState state(g);
    Values out;
    for (int t = 0; t < 6; ++t) {
      const Values y = k3::KdaStep(weights, g, state, input.Values(size_t(g.hidden), 1.0f));
      out.insert(out.end(), y.begin(), y.end());
    }
    return out;
  };
  const Values base = run(w);
  // A checkpoint can pad A_log to the head dimension. The tail has no meaning, and a read of it shows as NaN.
  auto padded = w;
  padded.a_log.push_back(NAN);
  CHECK(run(padded) == base);
  // Each of the separate projections, the full-width gate and the three filters has its own effect.
  const auto changes = [&](auto edit) {
    auto other = w;
    edit(other);
    return MaxDiff(run(other), base) > 1e-4f;
  };
  CHECK(changes([](auto& o) { std::swap(o.q, o.k); }));
  CHECK(changes([](auto& o) { std::swap(o.k, o.v); }));
  CHECK(changes([](auto& o) { o.g[o.g.size() - 1] += 2.0f; }));
  for (size_t stream = 0; stream < 3; ++stream) {
    CHECK(changes([&](auto& o) { o.conv[stream * o.conv.size() / 3 + 3] += 1.0f; }));
  }
  // The output norm has a fixed epsilon. The text epsilon of the configuration has no effect on this layer.
  auto other_eps = g;
  other_eps.rms_eps = 0.5f;
  k3::KdaState first(g), second(other_eps);
  const Values probe = rng.Values(size_t(g.hidden), 0.01f);
  CHECK(k3::KdaStep(w, g, first, probe) == k3::KdaStep(w, other_eps, second, probe));
  CHECK(k3::kKdaOutputEps == 1e-5f);
  // The output gate is sigmoid(g): with a zero gate projection, all outputs are half of the outputs of an open gate.
  auto half = w, open = w;
  half.g.assign(w.g.size(), 0.0f);
  const Values halves = run(half);
  Random input(8);
  k3::KdaState state(g);
  const Values x = input.Values(size_t(g.hidden), 1.0f);
  for (size_t i = 0; i < open.g.size(); ++i) open.g[i] = 1e4f * x[i % size_t(g.hidden)];  // x.x > 0: sigmoid is 1
  const Values y = k3::KdaStep(open, g, state, x);
  for (size_t i = 0; i < y.size(); ++i) CHECK(Near(y[i], 2.0 * halves[i], 1e-5));
  CHECK_REFUSES(k3::KdaStep(w, g, state, Values(3)), "size");
}

// One head, hidden width 4: channel 0 of the input drives the latent key, 1 the extra key, 2 the value and 3 the query.
struct ProbeMla {
  k3::KimiK3Geometry g;
  k3::MlaWeights w;
  explicit ProbeMla(int extra) {
    g = TinyGeometry(false);
    g.hidden = 4;
    g.mla_heads = 1;
    g.q_rank = 1;
    g.kv_rank = 2;
    g.qk_nope_dim = 1;
    g.qk_extra_dim = extra;
    g.v_dim = 1;
    g.rms_eps = 1e-5f;
    w.q_a = {0, 0, 0, 1};
    w.q_a_norm = {1};
    w.q_b.assign(size_t(1 + extra), 0.0f);
    w.kv_a.assign(size_t(2 + extra) * 4, 0.0f);
    w.kv_a[0] = w.kv_a[4 + 2] = 1.0f;  // latent = (x0, x2)
    for (int e = 0; e < extra; ++e) w.kv_a[size_t(2 + e) * 4 + 1] = 1.0f;
    w.kv_a_norm = {1, 1};
    w.kv_b = {0, 0, 0, 1};  // the latent part gives no key; the value is the second latent channel
    w.gate.assign(4, 0.0f);
    w.o = {2, 0, 0, 0};  // cancels the gate of 0.5
  }
  double Run(const std::vector<Values>& rows, k3::AttentionPath path) const {
    k3::GlobalCache cache;
    for (const Values& x : rows) k3::AppendGlobalRow(w, {}, g, x, cache);
    return k3::GlobalAttention(w, {}, g, rows.back(), cache, int(rows.size()) - 1, path)[0];
  }
};

void TestExtraKeyChannels() {
  for (const int extra : {1, 64}) {
    ProbeMla probe(extra);
    for (int e = 0; e < extra; ++e) probe.w.q_b[size_t(1 + e)] = 0.5f;
    // Latent (0, +-1) has the norm sqrt(2): the two values are +sqrt(2) and -sqrt(2). Only the extra key differs.
    const std::vector<Values> rows = {{0, 0.25f, 1, 1}, {0, -0.5f, -1, 1}};
    const double scale = 1 / std::sqrt(1.0 + extra);  // the divisor counts the extra channels
    const double a = extra * 0.5 * 0.25 * scale, b = extra * 0.5 * -0.5 * scale;
    const double want = std::sqrt(2.0) * (std::exp(a) - std::exp(b)) / (std::exp(a) + std::exp(b));
    for (const auto path : {k3::AttentionPath::kDecompressed, k3::AttentionPath::kAbsorbed}) {
      CHECK(Near(probe.Run(rows, path), want, 2e-5));
      // The extra key is not normalized: a key that is three times larger gives a score that is three times larger.
      const std::vector<Values> larger = {{0, 0.75f, 1, 1}, {0, -1.5f, -1, 1}};
      CHECK(Near(probe.Run(larger, path), std::sqrt(2.0) * std::tanh(1.5 * (a - b)), 2e-5));
      ProbeMla blind = probe;
      std::fill(blind.w.q_b.begin(), blind.w.q_b.end(), 0.0f);
      CHECK(Near(blind.Run(rows, path), 0.0));
    }
  }
  CHECK(PublishedGeometry(true).QkDim() == 192);
}

void TestAbsorbedEqualsDecompressed() {
  auto g = TinyGeometry(true);
  Random rng(11);
  const auto w = RandomMla(rng, g);
  const auto index = RandomIndexer(rng, g);
  k3::GlobalCache cache;
  std::vector<Values> rows;
  for (int t = 0; t < 20; ++t) {
    rows.push_back(rng.Values(size_t(g.hidden), 1.0f));
    k3::AppendGlobalRow(w, index, g, rows.back(), cache);
  }
  for (int t = 0; t < 20; ++t) {
    std::vector<int> a, b;
    const Values wide =
        k3::GlobalAttention(w, index, g, rows[size_t(t)], cache, t, k3::AttentionPath::kDecompressed, &a);
    const Values latent = k3::GlobalAttention(w, index, g, rows[size_t(t)], cache, t, k3::AttentionPath::kAbsorbed, &b);
    CHECK(MaxDiff(wide, latent) < 1e-5f);
    CHECK(a == b && int(a.size()) == std::min(t + 1, 5) && std::is_sorted(a.begin(), a.end()) && a.back() <= t);
  }
  CHECK_REFUSES(k3::GlobalAttention(w, index, g, rows[0], cache, 20, k3::AttentionPath::kAbsorbed), "position");
  cache.index.clear();  // the cache of a dense layer
  CHECK_REFUSES(k3::GlobalAttention(w, index, g, rows[0], cache, 3, k3::AttentionPath::kAbsorbed), "index row");
  const Values one = {1};
  CHECK_REFUSES(k3::SelectTokens({}, TinyGeometry(false), one, one, {}, 0), "no token index");  // K3 has no index
}

void TestAttentionShapes() {
  const auto g = TinyGeometry(true);
  Random rng(12);
  const auto w = RandomMla(rng, g);
  const auto index = RandomIndexer(rng, g);
  const Values x = rng.Values(size_t(g.hidden), 1.0f), latent = rng.Values(size_t(g.q_rank), 1.0f);
  k3::GlobalCache cache;
  k3::AppendGlobalRow(w, index, g, x, cache);
  const k3::GlobalCache before = cache;
  CHECK((k3::SelectTokens(index, g, x, latent, cache, 0) == std::vector<int>{0}));

  auto flat = g;
  flat.index_head_dim = 0;
  CHECK_REFUSES(k3::SelectTokens(index, flat, x, latent, cache, 0), "index_head_dim");
  const auto refuses_index = [&](auto edit, const char* name) {
    auto broken = index;
    edit(broken);
    CHECK_REFUSES(k3::SelectTokens(broken, g, x, latent, cache, 0), name);
    CHECK_REFUSES(k3::AppendGlobalRow(w, broken, g, x, cache), name);
    CHECK_REFUSES(k3::GlobalAttention(w, broken, g, x, cache, 0, k3::AttentionPath::kAbsorbed), name);
    CHECK(cache == before);
  };
  refuses_index([](auto& b) { b.wq_b.resize(4 * 6); }, "wq_b has");  // one of the two heads
  refuses_index([](auto& b) { b.weights_proj.resize(16); }, "weights_proj has");
  refuses_index([](auto& b) { b.wk.pop_back(); }, "wk has");
  refuses_index([](auto& b) { b.k_norm_bias.pop_back(); }, "k_norm_bias has");
  CHECK_REFUSES(k3::SelectTokens(index, g, x, std::span(latent).first(5), cache, 0), "size");
  CHECK_REFUSES(k3::SelectTokens(index, g, std::span(x).first(8), latent, cache, 0), "size");
  CHECK_REFUSES(k3::SelectTokens(index, g, x, latent, cache, 1), "index row");
  CHECK_REFUSES(k3::SelectTokens(index, g, x, latent, cache, -1), "index row");

  const auto refuses = [&](auto edit, const char* name) {
    auto broken = w;
    edit(broken);
    for (const auto path : {k3::AttentionPath::kDecompressed, k3::AttentionPath::kAbsorbed})
      CHECK_REFUSES(k3::GlobalAttention(broken, index, g, x, cache, 0, path), name);
    CHECK_REFUSES(k3::AppendGlobalRow(broken, index, g, x, cache), name);
    CHECK(cache == before);
  };
  refuses([](auto& b) { b.kv_b.resize(b.kv_b.size() / 2); }, "kv_b has");
  refuses([](auto& b) { b.q_b.resize(b.q_b.size() / 2); }, "q_b has");
  refuses([](auto& b) { b.gate.resize(b.gate.size() / 2); }, "gate has");
  refuses([](auto& b) { b.o.clear(); }, "o has");
  refuses([](auto& b) { b.kv_a_norm.clear(); }, "kv_a_norm has");
  const auto refuses_cache = [&](auto edit) {
    auto broken = cache;
    edit(broken);
    const auto damaged = broken;
    CHECK_REFUSES(k3::GlobalAttention(w, index, g, x, broken, 0, k3::AttentionPath::kAbsorbed), "index row");
    CHECK_REFUSES(k3::AppendGlobalRow(w, index, g, x, broken), "index row");
    CHECK(broken == damaged);
  };
  refuses_cache([](auto& c) { c.rows.push_back(0); });
  refuses_cache([](auto& c) { c.index.pop_back(); });
  refuses_cache([](auto& c) { c.index.clear(); });
  CHECK_REFUSES(k3::AppendGlobalRow(w, index, g, std::span(x).first(8), cache), "size");
  CHECK_REFUSES(k3::GlobalAttention(w, index, g, x, cache, -1, k3::AttentionPath::kAbsorbed), "position");
  auto narrow = g;
  narrow.kv_rank = 0;
  CHECK_REFUSES(k3::GlobalAttention(w, index, narrow, x, cache, 0, k3::AttentionPath::kAbsorbed), "kv_rank");
}

// The rank key at the cut is the scaled score as one FP32 value. 2,047 keys are clear winners, and two keys compete for
// the last place. The scale is 1/sqrt(2), so the raw scores 1.5 + a and 1.5 + b are compared after that product.
void TestRankPrecisionAtTheCut() {
  auto g = TinyGeometry(false);
  g.hidden = g.q_rank = 1;
  g.index_heads = 1;
  g.index_head_dim = 2;
  g.index_topk = 2048;
  k3::IndexerWeights index{{1, 1}, {0, 0}, {1}, {1, 1}, {0, 0}};
  const Values one = {1};
  int ties = 0, later_wins = 0;
  for (int a = 0; a < 16; ++a) {
    for (int b = a; b < 16; ++b) {
      k3::GlobalCache cache;
      for (int t = 0; t < 2047; ++t) cache.index.insert(cache.index.end(), {2, 0});
      cache.index.insert(cache.index.end(), {1.5f, float(a) * 0x1p-24f, 1.5f, float(b) * 0x1p-24f});
      const auto key = [](int step) { return float((1.5 + step * 0x1p-24) / std::sqrt(2.0)); };
      const bool tie = key(a) == key(b);
      (tie ? ties : later_wins) += 1;
      CHECK(k3::SelectTokens(index, g, one, one, cache, 2048).back() == (tie ? 2047 : 2048));
    }
  }
  CHECK(ties > 16 && later_wins > 16);  // ties between different raw scores also occur
}

void TestSelectTokens() {
  const int k = 2048;
  for (const int n : {511, 512, 513, 2047, 2048, 2049}) {
    const int kept = std::min(n, k);
    // All scores tie: the lower token IDs stay.
    const auto tied = k3::BestIds(n, k, [](int) { return 0.0f; });
    Values ids(static_cast<size_t>(kept));
    std::iota(ids.begin(), ids.end(), 0.0f);
    CHECK(int(tied.size()) == kept && std::equal(tied.begin(), tied.end(), ids.begin()));
    // Rising scores: the newest tokens stay, and the IDs come back in ascending order.
    const auto newest = k3::BestIds(n, k, [](int i) { return float(i); });
    CHECK(int(newest.size()) == kept && newest.front() == n - kept && newest.back() == n - 1 &&
          std::is_sorted(newest.begin(), newest.end()));
    // Two tied groups across the cut: the high group stays whole, and the low group gives its lower IDs.
    const auto groups = k3::BestIds(n, k, [](int i) { return i % 2 ? 1.0f : -1.0f; });
    const int high = n / 2;
    CHECK(std::count_if(groups.begin(), groups.end(), [](int i) { return i % 2 == 1; }) == high);
    int last_even = -2;
    for (int i : groups)
      if (i % 2 == 0) {
        CHECK(i == last_even + 2);
        last_even = i;
      }
    // Signed zeros tie, and the order of the physical pages does not change the answer.
    const auto zeros = k3::BestIds(n, k, [](int i) { return i % 2 ? 0.0f : -0.0f; });
    CHECK(zeros == tied);
    Random rng{uint64_t(n)};
    const int pages = (n + 63) / 64;
    std::vector<int> order(static_cast<size_t>(pages));
    std::iota(order.begin(), order.end(), 0);
    for (int p = pages - 1; p > 0; --p) std::swap(order[size_t(p)], order[size_t(rng.Below(p + 1))]);
    Values logical(static_cast<size_t>(n)), physical(size_t(pages) * 64, 1e9f);
    for (int i = 0; i < n; ++i) {
      logical[size_t(i)] = float(rng.Below(40));  // many ties
      physical[size_t(order[size_t(i / 64)] * 64 + i % 64)] = logical[size_t(i)];
    }
    const auto flat = k3::BestIds(n, k, [&](int i) { return logical[size_t(i)]; });
    const auto paged = k3::BestIds(n, k, [&](int i) { return physical[size_t(order[size_t(i / 64)] * 64 + i % 64)]; });
    CHECK(flat == paged && int(flat.size()) == kept);
  }
  CHECK_REFUSES(k3::BestIds(3, 2, [](int i) { return i == 2 ? NAN : 1.0f; }), "finite");
  CHECK_REFUSES(k3::BestIds(3, 2, [](int i) { return i == 2 ? INFINITY : 1.0f; }), "finite");
  CHECK_REFUSES(k3::BestIds(0, 2, [](int) { return 1.0f; }), "range");
}

// The global layer at the sizes where an older 512-key limit or a wrong cut shows. All attention scores tie, so the
// output is the mean value over the selected rows, and one marked row shows if it is in the set.
void TestDsaAtLimits() {
  ProbeMla probe(1);
  auto g = probe.g;
  g.index_heads = 1;
  g.index_head_dim = 2;
  g.index_topk = 2048;
  k3::IndexerWeights index;
  index.wq_b = {1, 0};
  index.wk = {0, 1, 0, 0, 0, -1, 0, 0};  // key = (x1, -x1); its LayerNorm is the sign of x1
  index.weights_proj = {0, 0, 0, 1};
  index.k_norm_gain = {1, 1};
  index.k_norm_bias = {0, 0};
  for (const int n : {511, 512, 513, 2047, 2048, 2049}) {
    for (const int marked : {0, 511, n - 1}) {
      if (marked >= n) continue;
      for (const bool marked_wins : {false, true}) {
        k3::GlobalCache cache;
        const auto row = [&](int t) {
          const float sign = t == marked ? 1.0f : -1.0f;
          return Values{0, marked_wins ? sign : 1.0f, sign, 1};  // without a winner, all index scores tie
        };
        for (int t = 0; t < n; ++t) k3::AppendGlobalRow(probe.w, index, g, row(t), cache);
        // Rows past the query have the best index score and another value. The mask must keep them out.
        for (int t = 0; t < 3; ++t) k3::AppendGlobalRow(probe.w, index, g, Values{0, 1, 1, 1}, cache);
        std::vector<int> selected;
        const double got = k3::GlobalAttention(probe.w, index, g, row(n - 1), cache, n - 1,
                                               k3::AttentionPath::kAbsorbed, &selected)[0];
        const bool in = marked_wins || marked < 2048;
        const int kept = std::min(n, 2048);
        CHECK(int(selected.size()) == kept && selected.back() < n);
        CHECK(std::binary_search(selected.begin(), selected.end(), marked) == in);
        CHECK(Near(got, std::sqrt(2.0) * ((in ? 2.0 : 0.0) - kept) / kept, 3e-5));
      }
    }
  }
}

k3::KimiK3Geometry ManyExperts() {
  auto g = TinyGeometry(false);
  g.hidden = 3;
  g.experts = 896;
  g.experts_per_token = 16;
  g.shared_experts = 1;
  g.latent_dim = 2;
  g.moe_intermediate = 1;
  g.rms_eps = 1e-12f;
  g.route_scale = 1.0f;
  return g;
}

void TestRouting() {
  auto g = ManyExperts();
  Random rng(13);
  k3::LatentMoeWeights w = RandomMoe(rng, g);
  const Values x = {1, 0, 0};
  const auto set_logits = [&](auto logit) {
    for (int e = 0; e < g.experts; ++e) w.router[size_t(e) * 3] = logit(e);
  };
  std::fill(w.correction_bias.begin(), w.correction_bias.end(), 0.0f);
  // IDs on both sides of 512 and the last ID.
  set_logits([](int e) { return e == 511 || e == 512 || e == 895 ? 2.0f : -1.0f; });
  auto routes = k3::RouteExperts(w, g, x);
  CHECK((routes.ids == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 511, 512, 895}));
  const double total = 3 * Logistic(2.0) + 13 * Logistic(-1.0);
  CHECK(Near(routes.weights[15], Logistic(2.0) / total) && Near(routes.weights[0], Logistic(-1.0) / total));
  set_logits([](int e) { return e >= 880 ? 1.0f : 0.0f; });
  CHECK(k3::RouteExperts(w, g, x).ids.front() == 880 && k3::RouteExperts(w, g, x).ids.back() == 895);
  set_logits([](int) { return 0.5f; });
  CHECK(k3::RouteExperts(w, g, x).ids.back() == 15);  // all tie: the lower IDs stay
  // The bias changes the order and not the weight.
  w.correction_bias[895] = 0.01f;
  routes = k3::RouteExperts(w, g, x);
  CHECK(routes.ids.back() == 895 && routes.ids[14] == 14 && Near(routes.weights[15], 1.0 / 16));
  g.renormalize_routes = false;
  g.route_scale = 2.5f;
  CHECK(Near(k3::RouteExperts(w, g, x).weights[15], 2.5 * Logistic(0.5)));
  w.router[3 * 700] = NAN;
  CHECK_REFUSES(k3::RouteExperts(w, g, x), "finite");
}

void TestMoeShapes() {
  const auto g = TinyGeometry(false);
  Random rng(14);
  const auto w = RandomMoe(rng, g);
  const Values x = rng.Values(size_t(g.hidden), 1.0f);
  const auto broken = [&](auto edit) {
    auto copy = w;
    edit(copy);
    return copy;
  };
  const auto short_bias = broken([](auto& b) { b.correction_bias.pop_back(); });
  const auto short_router = broken([](auto& b) { b.router.resize(11 * 16); });
  CHECK_REFUSES(k3::RouteExperts(short_bias, g, x), "correction_bias has");
  CHECK_REFUSES(k3::RouteExperts(short_router, g, x), "router has");
  CHECK_REFUSES(k3::RouteExperts(w, g, std::span(x).first(8)), "size");
  auto none = g;
  none.experts = 0;
  CHECK_REFUSES(k3::RouteExperts(w, none, x), "experts");
  CHECK_REFUSES(k3::LatentMoe(short_bias, g, x), "correction_bias has");
  CHECK_REFUSES(k3::LatentMoe(broken([](auto& b) { b.experts.pop_back(); }), g, x), "experts has");
  CHECK_REFUSES(k3::LatentMoe(broken([](auto& b) { b.experts[7].down.pop_back(); }), g, x), "experts.7 has");
  CHECK_REFUSES(k3::LatentMoe(broken([](auto& b) { b.expand.clear(); }), g, x), "expand has");
  CHECK_REFUSES(k3::LatentMoe(broken([](auto& b) { b.shared.up.pop_back(); }), g, x), "shared has");
  // One gated MLP by itself.
  const auto& m = w.experts[0];
  const Values latent = rng.Values(size_t(g.latent_dim), 1.0f);
  CHECK(k3::RunGlu(m, latent, 4.0f, 25.0f).size() == latent.size());
  auto empty = m;
  empty.down.clear();
  CHECK_REFUSES(k3::RunGlu(empty, latent, 4.0f, 25.0f), "MLP has");
  CHECK_REFUSES(k3::RunGlu({}, {}, 4.0f, 25.0f), "MLP has");
  CHECK_REFUSES(k3::RunGlu(m, std::span(latent).first(4), 4.0f, 25.0f), "size");
}

// The router ranks the sum of the sigmoid and the bias as one FP32 value, and it keeps FP64 only for sums. So two
// logits whose ranks round to one value are a tie, and the lower expert ID stays.
void TestRouteRankPrecision() {
  auto g = ManyExperts();
  g.hidden = g.latent_dim = 1;
  g.experts = 2;
  g.experts_per_token = 1;
  // The experts give opposite rows, so the sign of the output shows the choice.
  const k3::GluMlp plus{1, 1, {2}, {2}, {1}}, minus{1, 1, {2}, {2}, {-1}}, off{1, 1, {0}, {0}, {0}};
  k3::LatentMoeWeights w{{0, 0}, {0, 0}, {1}, {1}, {1}, off, {plus, minus}};
  const Values one = {1};
  const auto compare = [&](float first, float second, int want) {
    w.router = {first, second};
    CHECK(k3::RouteExperts(w, g, one).ids == std::vector<int>{want});
    const Values got = k3::LatentMoe(w, g, one);
    CHECK(got[0] * (want == 0 ? 1.0f : -1.0f) > 0.9f);
    CHECK(oracle::MaxRelDiff(got, oracle::Moe(w, {1.0}, g)) < 1e-6);
  };
  int ties = 0, later_wins = 0;
  for (const float bias : {0.0f, 1.0f}) {
    w.correction_bias = {bias, bias};
    const auto key = [&](int step) { return float(Logistic(step * 0x1p-24)) + bias; };
    for (int a = 0; a <= 16; ++a) {
      for (int b = a; b <= 16; ++b) {
        const bool tie = key(a) == key(b);
        (tie ? ties : later_wins) += 1;
        compare(float(a) * 0x1p-24f, float(b) * 0x1p-24f, tie ? 0 : 1);
      }
    }
  }
  CHECK(ties > 40 && later_wins > 40);
  // Far from zero, 1 + tanh(x / 2) cancels to nothing. The weights are small there and not zero.
  w.correction_bias = {0, 0};
  compare(-40.0f, -40.0f, 0);
  compare(-40.0f, -39.0f, 1);
  compare(40.0f, 40.0f, 0);
  CHECK(Near(oracle::Logistic(-40.0) / std::exp(-40.0), 1.0) &&
        Near(oracle::Logistic(3.0) + oracle::Logistic(-3.0), 1.0));
}

void TestLatentMoeOrder() {
  auto g = ManyExperts();
  Random rng(17);
  k3::LatentMoeWeights w = RandomMoe(rng, g);
  const Values x = {0.5f, -1.0f, 2.0f};
  std::fill(w.correction_bias.begin(), w.correction_bias.end(), 0.0f);
  for (int e = 0; e < g.experts; ++e) w.router[size_t(e) * 3] = e == 511 || e == 512 || e == 895 ? 40.0f : -40.0f;
  // Each marked expert gives one known latent row. All other weights are near zero.
  w.reduce = {1, 0, 0, 0, 1, 0};
  for (int e : {511, 512, 895})
    w.experts[size_t(e)] = {2, 1, {2, 0}, {0, -1}, e == 511 ? Values{1, 0} : e == 512 ? Values{0, 2} : Values{3, 1}};
  const double product = k3::SituGlu(1.0f, 1.0f, 4.0f, 25.0f);
  for (size_t e = 0; e < 3; ++e)
    for (int i = 0; i < g.experts; ++i) w.router[size_t(i) * 3 + 1 + e % 2] = 0.0f;
  const double latent[2] = {product * 4 / 3, product * 3 / 3};
  const double rms = std::sqrt((latent[0] * latent[0] + latent[1] * latent[1]) / 2);
  w.norm = {2, 0.5f};
  // The expansion is not orthogonal and has more rows than the latent space, so a norm after it gives another row.
  w.expand = {1, 2, 0, 5, -3, 1};
  w.shared = {3, 1, {1, 0, 0}, {0, 0, 1}, {1, 1, 1}};
  const double shared = k3::SituGlu(0.5f, 2.0f, 4.0f, 25.0f);
  const double a = 2 * latent[0] / rms, b = 0.5 * latent[1] / rms;
  const auto expect = [&](const Values& y) {
    CHECK(Near(y[0], a + 2 * b + shared, 1e-5) && Near(y[1], 5 * b + shared, 1e-5) &&
          Near(y[2], -3 * a + b + shared, 1e-5));
  };
  expect(k3::LatentMoe(w, g, x));
  // The norm removes the scale of the routed sum and does not touch the shared expert.
  g.route_scale = 7.0f;
  expect(k3::LatentMoe(w, g, x));
}

}  // namespace

int main() {
  TestSitu();
  TestNorms();
  TestAttnRes();
  TestAttnResSchedule();
  TestRefusedResidualOutput();
  TestKdaParts();
  TestKdaShapes();
  TestKdaLayer();
  TestExtraKeyChannels();
  TestAbsorbedEqualsDecompressed();
  TestAttentionShapes();
  TestRankPrecisionAtTheCut();
  TestSelectTokens();
  TestDsaAtLimits();
  TestRouting();
  TestMoeShapes();
  TestRouteRankPrecision();
  TestLatentMoeOrder();
  return Report("kimi_k3_ref_ops");
}
