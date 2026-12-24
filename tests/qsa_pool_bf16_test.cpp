// BF16 QSA ik_pool storage (CRUCIBLE_QSA_POOL_BF16=1): layout, sizes and a CPU oracle of the score path.
// This TU turns the BF16 layout on before any engine header, so the sizes below are the BF16 build's sizes.
// The oracle keeps the kernels' arithmetic: per head a serial dimension-order fmaf chain in FP32, then
// ReLU, the head sum and the 1/sqrt(128) scale (QsaScoreKernel, QsaScoreRowsKernel, the prefill score kernels).
// Only the key storage differs: FP32 (the default pool) or BF16 (round to nearest even, read back as FP32).
// Checks:
//   1. Layout: the FP32 offsets are the old formula; the BF16 element and word offsets agree and tile the pool.
//   2. Sizes: pool bytes per position halve; snapshot spans and cache bytes follow.
//   3. Score parity: |s_bf16 - s_fp32| <= e(b), a bound from |q|, |k| and the BF16 rounding.
//   4. Top-512 recall on 256K, 512K and 1M contexts: a block that the BF16 pool drops from the FP32 top-512
//      is a near tie (s_fp32(A) - s_fp32(B) <= e(A) + e(B) for every swapped pair). Planted needles: recall 1.
//   5. High magnitude: keys of 2^20 scale overflow FP16 but not BF16; the BF16 selection is the same as at scale 1.
#define CRUCIBLE_QSA_POOL_BF16 1
#include "../engine/gfx1151/limits.h"
#include "../engine/layers/cache_storage.h"
#include "../engine/layers/gdn_state_bf16.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <set>
#include <vector>

using namespace crucible;

namespace {

constexpr int kDims = 128, kHeads = 4, kTopK = kSelBlocks;
constexpr float kScale = 0.08838834764831845f;
// BF16 round to nearest even: relative error <= 2^-9 for normal values. The FP32 chains of both arms add at most
// 2 * 128 * 2^-24 of sum |q||k| each; 2^-14 covers that with room.
constexpr double kRelBound = 1.0 / 512 + 1.0 / 16384;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 1) {}
  uint64_t Next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545f4914f6cdd1dull; }
  double Uniform() { return double(Next() >> 11) * 0x1.0p-53; }
  float Gauss() {
    const double u = std::max(Uniform(), 1e-300), v = Uniform();
    return float(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
  }
};

// The FP32 pool (the default layout) and the BF16 pool, written as the pool kernels write them (one element per
// dimension at QsaPoolOffsetOf) and read as the score kernels read them (one 32-bit word per kQsaPoolDimsPerWordOf).
struct Pools {
  int blocks;
  std::vector<float> f32;
  std::vector<uint16_t> bf16;
  explicit Pools(int nb) : blocks(nb), f32(QsaPoolElems(nb * 4)), bf16(QsaPoolElems(nb * 4)) {}
  void Store(int b, int d, float x) {
    f32[QsaPoolOffsetOf<false>(b, d)] = x;
    bf16[QsaPoolOffsetOf<true>(b, d)] = FloatToBf16Rne(x);
  }
  float KeyF32(int b, int d) const { return f32[QsaPoolWordOffsetOf<false>(b, d)]; }
  float KeyBf16(int b, int d) const {
    const int e = d % kQsaPoolDimsPerWordOf<true>;
    uint32_t w;
    std::memcpy(&w, bf16.data() + 2 * QsaPoolWordOffsetOf<true>(b, d - e), sizeof(w));
    return Bf16ToFloat(uint16_t(e ? w >> 16 : w));
  }
};

template <class Key>
float Score(const float* q, Key key, int b) {
  float d[kHeads] = {};
  for (int i = 0; i < kDims; ++i) {
    const float k = key(b, i);
    for (int h = 0; h < kHeads; ++h) d[h] = std::fma(q[h * kDims + i], k, d[h]);
  }
  float s = std::max(d[0], 0.f);
  for (int h = 1; h < kHeads; ++h) s += std::max(d[h], 0.f);
  return s * kScale;
}

std::vector<int> TopK(const std::vector<float>& s) {
  std::vector<int> id(s.size());
  std::iota(id.begin(), id.end(), 0);
  const auto better = [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); };
  std::nth_element(id.begin(), id.begin() + kTopK, id.end(), better);
  id.resize(kTopK);
  std::sort(id.begin(), id.end());
  return id;
}

struct Result { double recall, max_rel_err; int swaps; std::vector<int> top16; std::vector<float> s16; };

// Scores every block with both pools, checks the per-block bound and the swap rule, and returns the recall.
Result Compare(const Pools& p, const float* q, const char* name) {
  std::vector<float> s32(p.blocks), s16(p.blocks), bound(p.blocks);
  double max_rel = 0;
  for (int b = 0; b < p.blocks; ++b) {
    s32[b] = Score(q, [&](int bb, int d) { return p.KeyF32(bb, d); }, b);
    s16[b] = Score(q, [&](int bb, int d) { return p.KeyBf16(bb, d); }, b);
    double mass = 0;
    for (int h = 0; h < kHeads; ++h)
      for (int i = 0; i < kDims; ++i) mass += std::fabs(double(q[h * kDims + i]) * p.KeyF32(b, i));
    bound[b] = float(mass * kScale * kRelBound);
    assert(std::isfinite(s16[b]));
    const double err = std::fabs(double(s16[b]) - s32[b]);
    if (err > bound[b]) {
      std::fprintf(stderr, "%s: block %d score error %.9g above bound %.9g\n", name, b, err, double(bound[b]));
      assert(false);
    }
    if (mass > 0) max_rel = std::max(max_rel, err / (mass * kScale));
  }
  const auto t32 = TopK(s32), t16 = TopK(s16);
  std::vector<int> dropped, added;
  std::set_difference(t32.begin(), t32.end(), t16.begin(), t16.end(), std::back_inserter(dropped));
  std::set_difference(t16.begin(), t16.end(), t32.begin(), t32.end(), std::back_inserter(added));
  assert(dropped.size() == added.size());
  for (int a : dropped)
    for (int b : added) {
      const double gap = double(s32[a]) - s32[b];
      if (gap > double(bound[a]) + bound[b]) {
        std::fprintf(stderr, "%s: swap of %d for %d is not a near tie: gap %.9g, bounds %.9g + %.9g\n", name, a, b,
                     gap, double(bound[a]), double(bound[b]));
        assert(false);
      }
    }
  const double recall = 1.0 - double(dropped.size()) / kTopK;
  std::printf("%-34s blocks %7d  recall@%d %.4f  swaps %3zu  max rel score err %.3g (bound %.3g)\n", name, p.blocks,
              kTopK, recall, dropped.size(), max_rel, kRelBound);
  return {recall, max_rel, int(dropped.size()), t16, s16};
}

// Post-norm, post-RoPE indexer keys and queries are O(1) per dimension: unit Gaussians.
void FillGauss(Pools& p, Rng& rng, float scale) {
  for (int b = 0; b < p.blocks; ++b)
    for (int d = 0; d < kDims; ++d) p.Store(b, d, rng.Gauss() * scale);
}
std::vector<float> Query(Rng& rng, float scale) {
  std::vector<float> q(kHeads * kDims);
  for (auto& x : q) x = rng.Gauss() * scale;
  return q;
}

void LayoutTest() {
  static_assert(kQsaPoolBf16 && std::is_same_v<QsaPoolElem, QsaPoolBf16> && sizeof(QsaPoolBf16) == 2);
  static_assert(kQsaPoolDimsPerWordOf<false> == 1 && kQsaPoolDimsPerWordOf<true> == 2);
  static_assert(kQsaPoolDimsPerWord == 2 && kQsaPoolTileElems == 4096 && kQsaPoolTileBytes == 8192);
  for (int b : {0, 1, 31, 32, 33, 1000, 262143})
    for (int d = 0; d < kDims; ++d) {
      // FP32: the tiled layout of every release so far ([b / 32][d][b % 32] floats), word = element.
      assert(QsaPoolOffsetOf<false>(b, d) == size_t(b / 32) * 4096 + size_t(d) * 32 + b % 32);
      assert(QsaPoolWordOffsetOf<false>(b, d) == QsaPoolOffsetOf<false>(b, d));
      // BF16: [b / 32][d / 2][b % 32][d % 2] halves; the word of an even d holds d (low half) and d + 1 (high half).
      assert(QsaPoolOffsetOf<true>(b, d) == size_t(b / 32) * 4096 + size_t(d / 2) * 64 + (b % 32) * 2 + d % 2);
      assert(QsaPoolOffsetOf<true>(b, d) == 2 * QsaPoolWordOffsetOf<true>(b, d - d % 2) + d % 2);
      assert(QsaPoolOffset(b, d) == QsaPoolOffsetOf<true>(b, d));
    }
  // One tile (32 blocks, 128 positions) is a bijection onto its 4096 elements; a wave of 32 blocks reads one
  // 128-byte row of words per dimension pair.
  std::vector<int> seen(4096, 0);
  for (int b = 0; b < 32; ++b)
    for (int d = 0; d < kDims; ++d) ++seen.at(QsaPoolOffsetOf<true>(b, d));
  assert(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
  for (int d = 0; d < kDims; d += 2)
    for (int b = 0; b < 32; ++b) assert(QsaPoolWordOffsetOf<true>(b, d) == QsaPoolWordOffsetOf<true>(0, d) + b);
  // A value written at (b, d) is read back at (b, d), and only there.
  Pools p(64);
  for (int b = 0; b < 64; ++b)
    for (int d = 0; d < kDims; ++d) p.Store(b, d, float(b * kDims + d));  // exact in BF16 up to 256, then rounded
  for (int b = 0; b < 64; ++b)
    for (int d = 0; d < kDims; ++d) {
      assert(p.KeyF32(b, d) == float(b * kDims + d));
      assert(p.KeyBf16(b, d) == Bf16ToFloat(FloatToBf16Rne(float(b * kDims + d))));
    }
}

void SizeTest() {
  for (int ctx : {1, 127, 128, 129, 4096, 262144, 1048576}) {
    const size_t tiles = size_t(ctx + 127) / 128;
    assert(QsaPoolElems(ctx) == tiles * 4096);
    assert(QsaPoolBytesOf<false>(ctx) == tiles * 4096 * 4);
    assert(QsaPoolBytesOf<true>(ctx) == tiles * 4096 * 2);
    assert(QsaPoolBytes(ctx) == QsaPoolBytesOf<true>(ctx));
    assert(QsaCacheBytes(ctx, false)[3] == QsaPoolBytes(ctx));
    const auto spans = QsaSnapshotSpans(0, 0, size_t(ctx));
    assert(spans[3].bytes == tiles * 8192 && spans[3].unit_rows == 128 && spans[3].unit_bytes == 8192);
  }
  // One QSA layer at 1M positions: 128 MiB of FP32 pool, 64 MiB of BF16 pool. Ten Qwen4-35B-A3B QSA layers read
  // the whole pool every decode step: 1280 MiB FP32, 640 MiB BF16.
  assert(QsaPoolBytesOf<false>(1048576) == size_t(128) << 20);
  assert(QsaPoolBytesOf<true>(1048576) == size_t(64) << 20);
}

void OracleTest() {
  for (const int ctx : {262144, 524288, 1048576}) {
    const int nb = ctx / 4;
    Rng rng{uint64_t(ctx)};
    Pools p(nb);
    FillGauss(p, rng, 1.f);
    double worst = 1;
    for (int t = 0; t < 2; ++t) {
      const auto q = Query(rng, 1.f);
      char name[64];
      std::snprintf(name, sizeof(name), "gauss ctx %d q%d", ctx, t);
      worst = std::min(worst, Compare(p, q.data(), name).recall);
    }
    // Random scores are dense only far below the top-512 threshold: few near ties reach the cut.
    assert(worst >= 0.98);
    // Needles: 512 planted blocks whose keys follow the query; their margin is far above the BF16 error.
    const auto q = Query(rng, 1.f);
    std::vector<int> needles;
    for (int i = 0; i < kTopK; ++i) needles.push_back(int(rng.Next() % uint64_t(nb)));
    std::sort(needles.begin(), needles.end());
    needles.erase(std::unique(needles.begin(), needles.end()), needles.end());
    for (int b : needles)
      for (int d = 0; d < kDims; ++d) p.Store(b, d, 0.5f * (q[d] + q[kDims + d] + q[2 * kDims + d] + q[3 * kDims + d]) + 0.1f * rng.Gauss());
    char name[64];
    std::snprintf(name, sizeof(name), "needles ctx %d", ctx);
    const auto r = Compare(p, q.data(), name);
    for (int b : needles) assert(std::binary_search(r.top16.begin(), r.top16.end(), b));
  }
}

// Adversarial near ties: 4096 blocks share one key up to perturbations far below the BF16 step, so their FP32 scores
// differ but their BF16 scores tie. The BF16 cut among them is arbitrary; the swap rule must still hold.
void NearTieTest() {
  const int nb = 65536;
  Rng rng(7);
  Pools p(nb);
  FillGauss(p, rng, 1.f);
  const auto q = Query(rng, 1.f);
  std::vector<float> base(kDims);
  for (int d = 0; d < kDims; ++d) base[d] = 0.25f * (q[d] + q[kDims + d] + q[2 * kDims + d] + q[3 * kDims + d]);
  for (int i = 0; i < 4096; ++i) {
    const int b = int(rng.Next() % uint64_t(nb));
    for (int d = 0; d < kDims; ++d) p.Store(b, d, base[d] * (1.f + 1e-4f * rng.Gauss()));
  }
  const auto r = Compare(p, q.data(), "near ties ctx 262144");
  assert(r.swaps > 0);  // the case must reach the rule, or it tests nothing
}

// High magnitude: keys scaled by 2^20 (up to ~5e6) overflow FP16 (max 65504) but not BF16. A power-of-two scale is
// exact in BF16 and in the FP32 chains, so the BF16 selection and scores equal those at scale 1 times 2^20.
void MagnitudeTest() {
  const int nb = 65536;
  const float big = 1048576.f;
  Rng a(11), b(11);
  Pools small(nb), large(nb);
  FillGauss(small, a, 1.f);
  FillGauss(large, b, big);
  size_t fp16_inf = 0;
  for (int blk = 0; blk < nb; ++blk)
    for (int d = 0; d < kDims; ++d) fp16_inf += std::isinf(float(_Float16(large.KeyF32(blk, d))));
  assert(fp16_inf > size_t(nb) * kDims / 2);
  Rng qa(12);
  const auto q = Query(qa, 1.f);
  const auto rs = Compare(small, q.data(), "magnitude 1 ctx 262144");
  const auto rl = Compare(large, q.data(), "magnitude 2^20 ctx 262144");
  assert(rs.top16 == rl.top16);
  for (int blk = 0; blk < nb; ++blk) assert(rl.s16[blk] == rs.s16[blk] * big);
  std::printf("magnitude 2^20: %zu of %d keys are inf in FP16, 0 in BF16\n", fp16_inf, nb * kDims);
}

}  // namespace

int main() {
  LayoutTest();
  SizeTest();
  OracleTest();
  NearTieTest();
  MagnitudeTest();
  std::puts("qsa_pool_bf16_test: PASS");
}
