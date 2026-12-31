// CPU checks of the low-bit draft head host code (engine/runtime/draft_quant_host.h): the CRUCIBLE_DRAFT_HEAD values,
// the bit layout, the quantizer error, the reference dot product and the rescoring block order.
#include <dlfcn.h>
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <system_error>
#include <vector>

#include "../engine/runtime/draft_quant_host.h"

using namespace crucible;

// While threads_left is not negative, that many pthread_create calls succeed and each later call fails with EAGAIN.
static std::atomic<int> threads_left = -1, threads_started = 0;
extern "C" int pthread_create(pthread_t* thread, const pthread_attr_t* attr, void* (*start)(void*), void* arg) noexcept {
  static const auto real = reinterpret_cast<int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*)>(
      ::dlsym(RTLD_NEXT, "pthread_create"));
  if (threads_left >= 0 && threads_left.fetch_sub(1) == 0) {
    threads_left = 0;
    return EAGAIN;
  }
  ++threads_started;
  return real(thread, attr, start, arg);
}

static void Switch() {
  assert(ResolveDraftHeadBits(nullptr) == 0);
  assert(ResolveDraftHeadBits("") == 0);
  assert(ResolveDraftHeadBits("exl3") == 0);
  assert(ResolveDraftHeadBits("q4") == 4);
  assert(ResolveDraftHeadBits("q2") == 2);
  for (const char* bad : {"q3", "q8", "4", "Q4", "q4 ", " q4", "exl", "exl3x", "on", "1", "0", "q"})
    assert(ResolveDraftHeadBits(bad) == -1);
}

// Strided layout: every element has its own `bits` bits, every word is full, the pair (e, e + 1) shares a word at
// shifts s and s + 16, and the pairs of load c (words 4c .. 4c + 3) are pairs q * L + c, so that the lanes of a wave
// (consecutive c) read consecutive half2 words of x. One scale per load.
static void Layout(int bits) {
  constexpr int I = 2560;
  const int L = DraftQLoads(I, bits), words = DraftQWords(I, bits);
  assert(L * 4 == words && DraftQScales(I, bits) == L && L * (128 / bits) == I);
  std::vector<uint32_t> used(words, 0);
  for (int e = 0; e < I; ++e) {
    const int w = DraftQWord(e, I, bits), sh = DraftQShift(e, I, bits);
    assert(w >= 0 && w < words && sh >= 0 && sh + bits <= 32);
    const uint32_t mask = ((1u << bits) - 1) << sh;
    assert((used[w] & mask) == 0);
    used[w] |= mask;
    const int c = (e / 2) % L;
    assert(w / 4 == c && DraftQGroup(e, I, bits) == c);
    if (e % 2 == 0) assert(DraftQWord(e + 1, I, bits) == w && DraftQShift(e + 1, I, bits) == sh + 16);
    // Pair q of the load: word 4c + q / (16 / bits), pair slot q % (16 / bits).
    const int q = (e / 2) / L;
    assert(w == 4 * c + q / (16 / bits) && sh % 16 == (q % (16 / bits)) * bits);
  }
  for (uint32_t u : used) assert(u == 0xffffffffu);
}

// Gaussian rows (the EXL3 input transform makes the head rows close to Gaussian): relative RMS error near the
// uniform-quantizer bound (4 bits: 0.098, 2 bits: 0.34), and the reference dot equals the dequantized dot.
static void Quantizer(int bits, float bound) {
  constexpr int I = 2560, rows = 64;
  std::mt19937 rng(7 + bits);
  std::normal_distribution<float> normal(0.f, 0.02f);
  std::vector<float> w(I);
  std::vector<uint32_t> words(DraftQWords(I, bits));
  std::vector<_Float16> scales(DraftQScales(I, bits)), x(I);
  double err = 0, norm = 0, dot_err = 0, dot_norm = 0;
  for (int r = 0; r < rows; ++r) {
    for (auto& v : w) v = normal(rng);
    // One zero group and one outlier: the zero group stores scale 0, the outlier clips nothing else away.
    if (r == 0)
      for (int e = 0; e < I; ++e)
        if (DraftQGroup(e, I, bits) == 3) w[e] = 0.f;
    if (r == 1) w[100] = 0.5f;
    for (auto& v : x) v = _Float16(normal(rng) * 50.f);
    DraftQuantRow(w.data(), I, bits, words.data(), scales.data());
    if (r == 0) {
      assert(float(scales[3]) == 0.f);
      for (int e = 0; e < I; ++e)
        if (DraftQGroup(e, I, bits) == 3) assert(DraftQValue(words.data(), scales.data(), e, I, bits) == 0.f);
    }
    double exact = 0, deq = 0;
    for (int e = 0; e < I; ++e) {
      const float v = DraftQValue(words.data(), scales.data(), e, I, bits);
      if (r != 1) err += double(v - w[e]) * (v - w[e]), norm += double(w[e]) * w[e];
      exact += double(w[e]) * float(x[e]);
      deq += double(v) * float(x[e]);
    }
    const float ref = DraftQDotRef(words.data(), scales.data(), x.data(), I, bits);
    assert(std::fabs(ref - deq) <= 1e-3 * (std::fabs(deq) + 1.0));
    dot_err += (deq - exact) * (deq - exact);
    dot_norm += exact * exact;
  }
  const double rel = std::sqrt(err / norm);
  std::printf("draft q%d: weight relative RMS error %.4f (bound %.2f), dot relative RMS error %.4f\n", bits, rel,
              bound, std::sqrt(dot_err / dot_norm));
  assert(rel < bound);
}

// The definition of the row format: one scale trial after the other, with the words and shifts of DraftQWord and
// DraftQShift. DraftQuantizer must give these bits on each path.
static void ReferenceRow(const float* w, int I, int bits, uint32_t* words, _Float16* scales) {
  const int levels = 1 << bits, L = DraftQLoads(I, bits), n = 128 / bits;
  const float c = DraftQCenter(bits);
  std::fill(words, words + DraftQWords(I, bits), 0u);
  float x[64];
  int at[64];
  for (int g = 0; g < L; ++g) {
    for (int i = 0; i < n; ++i) at[i] = 2 * ((i / 2) * L + g) + (i & 1), x[i] = w[at[i]];
    float amax = 0.f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    float best_s = 0.f, best_err = std::numeric_limits<float>::infinity();
    if (amax > 0.f && std::isfinite(amax)) {
      for (int k = 0; k < 16; ++k) {
        const float s = float(_Float16(amax / c * (1.f - 0.03f * k)));
        if (!(s > 0.f)) continue;
        float err = 0.f;
        for (int i = 0; i < n; ++i) {
          const float q = std::clamp(std::nearbyint(x[i] / s + c), 0.f, float(levels - 1));
          const float d = x[i] - (q - c) * s;
          err += d * d;
        }
        if (err < best_err) best_err = err, best_s = s;
      }
    }
    scales[g] = _Float16(best_s);
    for (int i = 0; i < n; ++i) {
      const uint32_t q = best_s > 0.f ? uint32_t(std::clamp(std::nearbyint(x[i] / best_s + c), 0.f, float(levels - 1)))
                                      : uint32_t(c + 0.5f);
      words[DraftQWord(at[i], I, bits)] |= q << DraftQShift(at[i], I, bits);
    }
  }
}

// Row kinds of the parity check: Gaussian, few levels (equal errors and halves), every fp16 pattern (NaN, infinity,
// subnormals), wide float32 exponents (scales that round to 0 or infinity in fp16), and rows of zeros with one value.
static float Element(std::mt19937& rng, int kind, int e) {
  std::normal_distribution<float> normal(0.f, 0.02f);
  switch (kind) {
    case 0: return normal(rng);
    case 1: return float(int(rng() % 9) - 4) * 0.125f;
    case 2: return float(std::bit_cast<_Float16>(uint16_t(rng())));
    case 3: return std::ldexp(normal(rng), int(rng() % 60) - 40);
    case 4: return e % 97 ? 0.f : normal(rng);
    default: return rng() % 400 ? normal(rng) : rng() % 2 ? NAN : -INFINITY;
  }
}

// Each path that this CPU has gives the bits of the reference: words and scales, for the two head widths of the families.
static void PathsMatchReference(int bits) {
  std::mt19937 rng(41 + bits);
  size_t zero_scales = 0;
  for (const int I : {2048, 2560})
    for (int row = 0; row < 240; ++row) {
      std::vector<float> w(I);
      for (int e = 0; e < I; ++e) w[e] = Element(rng, row % 6, e);
      const size_t words = size_t(DraftQWords(I, bits)), scales = size_t(DraftQScales(I, bits));
      std::vector<uint32_t> want(words), got(words, 0xdeadbeefu);
      std::vector<_Float16> want_scales(scales), got_scales(scales, _Float16(7));
      ReferenceRow(w.data(), I, bits, want.data(), want_scales.data());
      for (const auto scale : want_scales) zero_scales += float(scale) == 0.f;
      for (const int lanes : {1, 8, 16}) {
        DraftQuantizer::MostLanes() = lanes;
        std::fill(got.begin(), got.end(), 0xdeadbeefu);
        DraftQuantRow(w.data(), I, bits, got.data(), got_scales.data());
        assert(got == want && !std::memcmp(got_scales.data(), want_scales.data(), scales * sizeof(_Float16)));
      }
    }
  assert(zero_scales > 0);  // the rows reached the branch with no usable scale
  const int most = DraftQuantizer::Lanes();
  std::printf("draft q%d: paths of 1 to %d trials side by side match%s\n", bits, most,
              most < kDraftQTrials ? ", AVX-512 path not run (this CPU has no AVX-512)" : "");
}

// The fp16 rows of a head through the pool give the bits of a row by row pass, for whole and partial items.
static void RowsMatchReference(int bits) {
  const size_t wpr = size_t(DraftQWords(kHidden, bits)), ng = size_t(DraftQScales(kHidden, bits));
  std::mt19937 rng(5 + bits);
  for (const int helpers : {0, 3}) {
    DraftQuantPool pool(helpers);
    for (const int lanes : {1, 8, 16})
      for (const size_t rows : {size_t(0), size_t(1), size_t(8), size_t(13), size_t(128)}) {
        DraftQuantizer::MostLanes() = lanes;
        std::vector<_Float16> dense(rows * kHidden), want_scales(rows * ng), got_scales(rows * ng);
        for (size_t e = 0; e < dense.size(); ++e) dense[e] = _Float16(Element(rng, int(e / kHidden % 6), int(e % kHidden)));
        std::vector<uint32_t> want(rows * wpr), got(rows * wpr);
        for (size_t row = 0; row < rows; ++row) {
          std::vector<float> w(dense.begin() + row * kHidden, dense.begin() + (row + 1) * kHidden);
          ReferenceRow(w.data(), kHidden, bits, want.data() + row * wpr, want_scales.data() + row * ng);
        }
        DraftQuantRows(pool, dense.data(), rows, bits, got.data(), got_scales.data());
        assert(got == want && (!rows || !std::memcmp(got_scales.data(), want_scales.data(), rows * ng * sizeof(_Float16))));
      }
  }
  assert(DraftQuantizer::MostLanes() == kDraftQTrials);
}

// Tile pair (tile, gp), lane r16 + 16 * odd holds load gp * 2 + odd of row tile * 16 + r16.
static void TilePairs() {
  constexpr size_t rows = 256, L = size_t(DraftQLoads(kHidden, 2));
  std::vector<uint32_t> words(rows * L * 4), tiles(words.size());
  std::vector<_Float16> scales(rows * L), tile_scales(scales.size());
  std::iota(words.begin(), words.end(), 1u);
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = std::bit_cast<_Float16>(uint16_t(i));
  DraftQuantPool pool(2);
  DraftQ2TilePairs(pool, words.data(), scales.data(), rows, tiles.data(), tile_scales.data());
  for (size_t row = 0; row < rows; ++row)
    for (size_t load = 0; load < L; ++load) {
      const size_t at = (row / 16 * (L / 2) + load / 2) * 32 + row % 16 + load % 2 * 16;
      assert(!std::memcmp(&tiles[at * 4], &words[(row * L + load) * 4], 16));
      assert(!std::memcmp(&tile_scales[at], &scales[row * L + load], sizeof(_Float16)));
    }
}

// Runs of one stage with different sizes (growth, reuse of a larger buffer that still holds other rows, more than one
// chunk) give the bits of the reference rows, plain or in the order of TilePairs.
static void StageMatchesReference(int bits, bool tiled) {
  const size_t L = size_t(DraftQLoads(kHidden, bits));
  constexpr int kMost = DraftQuantStage::kChunk + 3;
  std::mt19937 rng(17 + bits);
  std::vector<_Float16> dense(size_t(kMost) * 128 * kHidden), want_scales(size_t(kMost) * 128 * L);
  std::vector<uint32_t> want(want_scales.size() * 4);
  // 61 different rows are enough: the period shares no factor with a tile or a block.
  for (size_t row = 0; row < size_t(kMost) * 128; ++row) {
    if (row >= 61) {
      std::copy_n(&dense[(row - 61) * kHidden], kHidden, &dense[row * kHidden]);
      std::copy_n(&want[(row - 61) * L * 4], L * 4, &want[row * L * 4]);
      std::copy_n(&want_scales[(row - 61) * L], L, &want_scales[row * L]);
      continue;
    }
    std::vector<float> w(kHidden);
    for (int e = 0; e < kHidden; ++e) dense[row * kHidden + e] = _Float16(w[e] = float(_Float16(Element(rng, int(row % 6), e))));
    ReferenceRow(w.data(), kHidden, bits, &want[row * L * 4], &want_scales[row * L]);
  }
  for (const int helpers : {0, 3}) {
    DraftQuantPool pool(helpers);
    DraftQuantStage stage;
    int base = 0;  // each run starts at another block, so a buffer that keeps rows of the run before gives wrong bits
    for (const int blocks : {1, 2, 0, 1, kMost, 1, 3}) {
      base = (base + 1) % (kMost - blocks + 1);
      const size_t rows = size_t(blocks) * 128;
      std::vector<uint32_t> got(rows * L * 4, 0xdeadbeefu);
      std::vector<_Float16> got_scales(rows * L, _Float16(7));
      size_t next = 0;
      stage.Run(
          pool, blocks, bits, tiled,
          [&](int first, int count, _Float16* out) {
            assert(size_t(first) * 128 == next && count >= 1 && count <= DraftQuantStage::kChunk);
            std::copy_n(&dense[size_t(base + first) * 128 * kHidden], size_t(count) * 128 * kHidden, out);
          },
          [&](size_t row0, size_t n, const uint32_t* words, const _Float16* scales) {
            assert(row0 == next);
            std::copy_n(words, n * L * 4, &got[row0 * L * 4]);
            std::copy_n(scales, n * L, &got_scales[row0 * L]);
            next += n;
          });
      assert(next == rows);
      for (size_t row = 0; row < rows; ++row)
        for (size_t load = 0; load < L; ++load) {
          const size_t from = (size_t(base) * 128 + row) * L + load;
          const size_t at = tiled ? (row / 16 * (L / 2) + load / 2) * 32 + row % 16 + load % 2 * 16 : row * L + load;
          assert(!std::memcmp(&got[at * 4], &want[from * 4], 16));
          assert(!std::memcmp(&got_scales[at], &want_scales[from], sizeof(_Float16)));
        }
    }
  }
}

// Random calls on one pool: each item runs once, no item of a call runs after its return, and no call starts a thread.
static void PoolRunsEachItemOnce() {
  std::mt19937 rng(11);
  for (const int helpers : {0, 1, 7}) {
    DraftQuantPool pool(helpers);
    assert(pool.Helpers() == size_t(helpers));
    const int started = threads_started;
    for (int call = 0; call < 2000; ++call) {
      std::vector<int> runs(rng() % 20);  // plain ints: a second call of an item, or a late one, is a data race
      pool.ForEach(runs.size(), [&](size_t item) noexcept { ++runs[item]; });
      assert(std::count(runs.begin(), runs.end(), 1) == std::ptrdiff_t(runs.size()));
    }
    assert(threads_started == started);
  }
}

// A process limit stops the third helper: the constructor throws, and the first two ended (a joinable thread would end
// the process).
static void PoolStartFails() {
  threads_left = 2;
  bool threw = false;
  try {
    DraftQuantPool pool(5);
  } catch (const std::system_error&) {
    threw = true;
  }
  threads_left = -1;
  assert(threw);
}

// Ranks follow a stable sort by maximum (NaN last, ties by index); every rank below the cap is unique.
static void Order() {
  std::mt19937 rng(3);
  for (int trial = 0; trial < 200; ++trial) {
    const int n = 1 + int(rng() % 600);
    std::vector<float> m(n);
    for (auto& v : m) v = float(int(rng() % 40)) / 4.f;  // many ties
    if (trial % 5 == 0) m[rng() % n] = NAN;
    if (trial % 7 == 0) m[rng() % n] = -INFINITY;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return DraftQBefore(m[a], a, m[b], b); });
    for (int pos = 0; pos < n; ++pos) {
      assert(DraftQRank(m.data(), n, order[pos], n) == pos);
      assert(DraftQRank(m.data(), n, order[pos], kDraftQBlocks) == std::min(pos, kDraftQBlocks));
    }
  }
  assert(DraftQBefore(1.f, 5, NAN, 0) && !DraftQBefore(NAN, 0, 1.f, 5));
  assert(DraftQBefore(NAN, 0, NAN, 1) && DraftQBefore(-INFINITY, 0, NAN, 1));
}

// FN-02: Flash-Next and Qwen4 both support K=3..8 (matching ValidateLinear), including K7 EXL3 heads.
static void KDispatch() {
  for (int k = 0; k <= 10; ++k) {
    const bool want = (k >= 3 && k <= 8);
    assert(DraftQuantSupportedK(k) == want);
    int dispatched = -1;
    const bool ok = DispatchDraftQuantK(k, [&]<int K>() { dispatched = K; });
    assert(ok == want);
    assert(dispatched == (want ? k : -1));
  }
  assert(DraftQuantSupportedK(7));
  assert(DraftQuantSupportedK(4));
  assert(DraftQuantSupportedK(3));
}

int main() {
  Switch();
  Layout(4);
  Layout(2);
  Quantizer(4, 0.11f);
  Quantizer(2, 0.37f);
  for (const int bits : {4, 2}) PathsMatchReference(bits), RowsMatchReference(bits);
  TilePairs();
  StageMatchesReference(4, false);
  StageMatchesReference(2, false);
  StageMatchesReference(2, true);
  PoolRunsEachItemOnce();
  PoolStartFails();
  Order();
  KDispatch();
  std::puts("draft_quant_host_test: ok");
  return 0;
}
