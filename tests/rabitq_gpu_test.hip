// SPDX-License-Identifier: Apache-2.0
#include "../engine/exl3/rabitq_gpu.h"
#include <cassert>
#include <random>
#include "../engine/runtime/sampling.h"

using namespace crucible::rabitq;

// Scalar FP64 reference, independent of the lane shuffle and bit-plane dot.
static std::vector<double> Reference(const std::vector<float>& in, int rank) {
  const int d = int(in.size());
  std::vector<double> x(in.begin(), in.end());
  std::fill_n(x.begin(), rank, 0.);
  for (int r = 0; r < 3; ++r) {
    const auto old = x;
    for (int j = 0; j < d; ++j) {
      int source = (j % (d / 512)) * 512 + j / (d / 512);
      x[j] = Sign(r, j) * old[source] / std::sqrt(512.);
    }
    for (int stride = 1; stride < 512; stride *= 2)
      for (int j = 0; j < d; ++j) if (!(j & stride)) {
        double a = x[j], b = x[j + stride];
        x[j] = a + b;
        x[j + stride] = a - b;
      }
  }
  return x;
}

static bool Test(int d, int rank) {
  bool bounds_match = true;
  constexpr int n = 256;
  std::mt19937 rng(d);
  std::normal_distribution<float> normal;
  std::vector<float> w(n * d), x(d), b(rank * d);
  for (int i = 0; i < rank; ++i) b[i * d + i] = 1;
  for (auto& v : w) v = normal(rng);
  std::fill_n(w.begin(), rank, 0);
  for (auto& v : x) v = normal(rng);
  Index index;
  auto put = [&](const std::vector<float>& h) {
    float* device = index.Array<float>(h.size());
    Check(hipMemcpy(device, h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice));
    return device;
  };
  View v{d,n,rank,put(b),index.Array<int8_t>(n*rank),index.Array<unsigned>(n*d/32),
         index.Array<unsigned>(n*d/32),index.Array<Factors>(n),index.Array<Query>(1),index.Array<Packet>(1),
         index.Array<float>(n),index.Array<float>(n),index.Array<float>(n),index.Array<int>(n),
         index.Array<int>(n),index.Array<int>(n/128),index.Array<AuditRow>(n)};
  Check(hipMemset(v.packet, 0, sizeof(Packet)));
  Encode(v, put(w), index.Array<float>(n * rank), 0, n);
  Start(v, put(x));
  Check(hipMemsetAsync(&v.x->cutoff, 0, sizeof(double)));
  Query q{};
  Check(hipMemcpy(&q, v.x, sizeof(q), hipMemcpyDeviceToHost));
  const auto ref = Reference(x, rank);
  double norm = 0;
  for (int j = 0; j < d; ++j) {
    int code = 0;
    for (int bit = 0; bit < 8; ++bit) code |= ((q.plane[bit][j / 32] >> (j % 32)) & 1) << bit;
    assert(std::abs(int8_t(code) * q.quantum - ref[j]) <= .501 * q.quantum);
    norm += ref[j] * ref[j];
  }
  assert(std::abs(std::sqrt(norm) - q.residual) < 1e-4);
  std::vector<unsigned> signs(n*d/32), suffix(n*d/32);
  Check(hipMemcpy(signs.data(), v.high, signs.size()*4, hipMemcpyDeviceToHost));
  Check(hipMemcpy(suffix.data(), v.low, suffix.size()*4, hipMemcpyDeviceToHost));
  std::vector<Factors> factors(n);
  Check(hipMemcpy(factors.data(), v.factors, n*sizeof(Factors), hipMemcpyDeviceToHost));
  LaunchStage0(v);
  Stage2<<<n / 4, 128>>>(v);
  std::vector<AuditRow> scores(n);
  Check(hipMemcpy(scores.data(), v.audit, n * sizeof(AuditRow), hipMemcpyDeviceToHost));
  for (int row = 0; row < n; ++row) {
    auto wr = Reference({w.begin()+row*d, w.begin()+(row+1)*d}, rank);
    double ww = 0, wc = 0, wc2 = 0, sub = 0, dot0 = 0, dot2 = 0, real = 0;
    float peak = 0;
    for (int j = 0; j < rank; ++j) peak = std::max(peak, std::abs(w[row*d+j]));
    const float scale = peak / 127;
    assert(std::abs(factors[row].projection_step - scale) < 1e-7);
    double err2 = 0;
    for (int j = 0; j < d; ++j) {
      auto bit = [&](const auto& plane) { return 2*int(plane[(row*d+j)/32] >> (j%32) & 1u)-1; };
      if (std::abs(wr[j]) > 1e-5) assert(bit(signs)*wr[j] > 0);
      ww += wr[j]*wr[j];
      wc += wr[j]*bit(signs);
      wc2 += wr[j]*(2*bit(signs)+bit(suffix));
      real += double(w[row*d+j]) * x[j];
      if (j < rank) {
        float rounded = scale ? std::nearbyint(w[row*d+j] / scale) * scale : 0;
        sub += double(rounded) * x[j];
        err2 += std::pow(w[row*d+j] - rounded, 2);
      }
      int code = 0;
      for (int b = 0; b < 8; ++b) code |= ((q.plane[b][j/32] >> (j%32)) & 1) << b;
      dot0 += int8_t(code) * bit(signs);
      dot2 += int8_t(code) * (2 * bit(signs) + bit(suffix));
    }
    assert(std::abs(std::sqrt(err2) - factors[row].projection_error) < 1e-5);
    assert(std::abs(ww/wc - factors[row].alpha0) < 1e-5);
    assert(std::abs(ww/wc2 - factors[row].alpha2) < 1e-5);
    assert(std::abs(sub + factors[row].alpha0 * dot0 * q.quantum - scores[row].estimate[0]) < .001);
    assert(std::abs(sub + factors[row].alpha2 * dot2 * q.quantum - scores[row].estimate[1]) < .001);
    for (int s : {0, 1}) {
      const auto& f = factors[row];
      const auto& score = scores[row];
      assert(score.cs_lo[s] <= real && real <= score.cs_hi[s]);
      const double err = s ? f.error2 : f.error0;
      const double length = std::sqrt(ww + (d - 1) * err * err);
      const double slack = f.projection_error * q.sub_norm + .00005 * f.norm * q.norm;
      const double upper = score.estimate[s] + kZ * score.sigma[s] + slack + q.error * length;
      bounds_match &= std::abs(score.upper[s] - std::min(upper, double(score.cs_hi[s]))) < .002;
    }
  }
  // Verify the sparse wave path across partially active bit masks.
  std::vector<float> first(n);
  const double threshold = 0;
  int expected = 0;
  for (int j = 0; j < n; ++j) {
    first[j] = j < 128 && j % 5 == 0 ? scores[j].upper[0] : -1;
    expected += first[j] >= threshold && scores[j].upper[1] >= threshold;
  }
  Check(hipMemcpy(v.upper, first.data(), n * sizeof(float), hipMemcpyHostToDevice));
  Check(hipMemsetAsync(v.chosen, 0, n * sizeof(int)));
  Check(hipMemsetAsync(v.packet, 0, sizeof(Packet)));
  Check(hipMemsetAsync(v.flags, 0, n / 128 * sizeof(int)));
  v.audit = nullptr;
  SparseStage2<<<n / 128, 128>>>(v);
  std::vector<int> kept(n);
  Check(hipMemcpy(kept.data(), v.chosen, n * sizeof(int), hipMemcpyDeviceToHost));
  assert(std::count(kept.begin(), kept.end(), 1) == expected);
  int flags[n / 128]{};
  std::vector<float> upper(n);
  Check(hipMemcpy(flags, v.flags, sizeof(flags), hipMemcpyDeviceToHost));
  Check(hipMemcpy(upper.data(), v.upper, n * sizeof(float), hipMemcpyDeviceToHost));
  assert(expected && flags[0] == 1 && flags[1] == 0);
  for (int j = 0; j < n; ++j) {
    assert(bool(kept[j]) == (first[j] >= threshold && scores[j].upper[1] >= threshold));
    assert(upper[j] == (first[j] >= threshold ? std::min(first[j], scores[j].upper[1]) : first[j]));
  }
  // A negative omitted maximum must not be raised to zero by padding
  // the last reduction. Otherwise a valid nucleus proof can fail.
  std::vector<float> hi(n, -16.f);
  hi[17] = -14.f;
  Check(hipMemcpy(v.upper, hi.data(), n * sizeof(float), hipMemcpyHostToDevice));
  Check(hipMemsetAsync(v.chosen, 0, n * sizeof(int)));
  Check(hipMemsetAsync(v.packet, 0, sizeof(Packet)));
  v.audit = nullptr;
  Gather<true><<<1, 256>>>(v, 1.);
  Finish<<<1, 1>>>(v);
  Packet pkt{};
  Check(hipMemcpy(&pkt, v.packet, sizeof(pkt), hipMemcpyDeviceToHost));
  assert(pkt.omitted == -14.f);
  const double mass = std::exp(-14.) + (n - 1) * std::exp(-16.);
  assert(pkt.mass >= mass && pkt.mass < mass * 1.00001);
  // With an axis basis this weight has a nonzero exact dot with e_rank,
  // but an FP32 norm-squared calculation rounds to zero.
  std::vector<float> tiny(d, 0);
  tiny[rank] = 0x1p-80f;
  Check(hipMemsetAsync(v.packet, 0, sizeof(Packet)));
  Encode(v, put(tiny), index.Array<float>(rank), 0, 1);
  Check(hipMemcpy(&pkt, v.packet, sizeof(pkt), hipMemcpyDeviceToHost));
  assert(pkt.bad);
  std::fill(x.begin(), x.end(), 0);
  for (float bad : {0.f, NAN, INFINITY, 1e30f, 0x1p-80f}) {
    x[rank] = bad;
    Start(v, put(x));
    int flag = 0;
    Check(hipMemcpy(&flag, &v.packet->bad, sizeof(flag), hipMemcpyDeviceToHost));
    assert(flag);
  }
  if (!bounds_match) std::fprintf(stderr, "incorrect query rounding bound: dim=%d rank=%d\n", d, rank);
  return bounds_match;
}

// With a unit query in the PCA subspace, projection and exact scores
// coincide. The flat tail is inside the peak margin but below the kth seed.
static bool FlatTopK() {
  constexpr int d = 2048, n = 16384, rank = 64;
  std::vector<float> basis(d * rank), x(d), weights(size_t(n) * d), logits(n);
  for (int i = 0; i < rank; ++i) basis[i * d + i] = 1;
  x[0] = 1;
  for (int i = 0; i < n; ++i) weights[i * d] = logits[i] = i % 256 ? 9.f : 10.f;
  Index index;
  auto put = [&](const std::vector<float>& src) {
    auto* p = index.Array<float>(src.size());
    Check(hipMemcpy(p, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice));
    return p;
  };
  auto& v = index.view;
  v = {d, n, rank, put(basis), index.Array<int8_t>(n * rank), index.Array<unsigned>(n * d / 32),
       index.Array<unsigned>(n * d / 32), index.Array<Factors>(n), index.Array<Query>(1), index.Array<Packet>(1),
       index.Array<float>(n), index.Array<float>(n), put(logits), index.Array<int>(n), index.Array<int>(n),
       index.Array<int>(n / 128), nullptr};
  Check(hipMemset(v.packet, 0, sizeof(Packet)));
  Encode(v, put(weights), index.Array<float>(n * rank), 0, n);
  index.Done();
  const auto* input = put(x);
  bool ok = true;
  for (int k : {16, 17, 20, 32, 33, 64}) {
    crucible::sampling::Options o{.temperature = .6, .top_k = k, .top_p = .95};
    const Plan plan = MakePlan(o);
    int shards = 0;
    Evaluate(index, input, plan, false, [&](View, int seeds) { if (seeds) shards = seeds; });
    double cutoff = 0;
    Check(hipMemcpy(&cutoff, &v.x->cutoff, sizeof(cutoff), hipMemcpyDeviceToHost));
    const auto& p = index.result;
    if (shards < k || cutoff != 10 || p.bad || p.count != n / 256 || p.omitted >= 10) {
      std::fprintf(stderr, "flat top-%d: seeds=%d cutoff=%g count=%d bad=%d\n", k, shards, cutoff, p.count, p.bad);
      ok = false;
    }
  }
  return ok;
}

static bool InvalidShapes() {
  bool ok = true;
  for (auto [d, n] : {std::pair{2048, 8320}, {2048, 7936}, {1536, 8192}, {3072, 262400}}) {
    Index index;
    try {
      index.Init(d, n, "", {});
    } catch (const std::invalid_argument&) {
      continue;
    } catch (const std::runtime_error& e) {
      std::fprintf(stderr, "%dx%d reached cache: %s\n", d, n, e.what());
    }
    ok = false;
  }
  return ok;
}

static bool GreedyCertificate() {
  Index index;
  index.view.rows = 8192;
  auto& p = index.result;
  p.count = 2;
  p.items[0] = {7, 1};
  p.items[1] = {3, 1};
  auto winner = [&](float peak, float omitted, int id = 7) {
    p.peak = peak;
    p.omitted = omitted;
    p.items[0].id = id;
    return index.Winner();
  };
  const bool ok = winner(1, 0) == 3 && winner(1, 1) < 0 && winner(2, 0) < 0 &&
                  winner(NAN, 0) < 0 && winner(1, -INFINITY) < 0 && winner(1, 0, -1) < 0 &&
                  winner(1, 0, index.view.rows) < 0;
  if (!ok) std::fputs("invalid greedy certificate accepted\n", stderr);
  return ok;
}

int main() {
  bool ok = InvalidShapes();
  ok &= GreedyCertificate();
  ok &= FlatTopK();
  for (int d : {2048, 2560, 3072}) for (int rank : {64, 128}) ok &= Test(d, rank);
  if (!ok) return 1;
  std::puts("RaBitQ GPU transforms, bounds, flat top-k, index guards and greedy certificates passed");
}
