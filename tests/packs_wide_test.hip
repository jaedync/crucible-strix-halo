// GPU test of the K7, K8 and K3.5 EXL3 paths (the h6_ng8 packs) against an independent CPU oracle on
// random tiles (CpuWeight: the circular-bit codec, as in bench/exl3_wide_codecs.hip; K3.5, code 35:
// a port of exllamav3 frac.cu, MASK 0xAAAA, as in tests/lane_window_test.cpp):
//   1. DecodeLane: every weight of every tile, bitwise, K2..K8 and K3.5.
//   2. Decode GEMV: LinGemvKernel and LinPolicyKernel with MaxK 8 (K7, K8, and K3/K6 through the
//      MaxK 8 dispatch), R 1/2/4/8, split S 1/2, cache policy 0/4; fp64 reference.
//   2b. Front order (p418-kernel; 4.18 loads its K8 dense groups in front order): LinPolicyKernel<R, 8, true>
//      R 1/4 and the wide ring LinRingFlowKernel<Front, 8> (R 1, both tile orders, grids 3 and 80) bitwise equal
//      to LinPolicyKernel<R, 8> on the engine-order tiles of the same matrix, K3/K6/K7/K8, split S 1/2.
//   3. Prefill dense GEMM: PrefillWideBody K7/K8, RM 2/4/8; fp64 reference. 3b: PrefillGemmOutWideKernel
//      with FRONT bitwise equal to the engine-order kernel, K7/K8, RM 2/4/8, S 1/2.
//   4. Prefill MoE GEMM: PrefillMoeGemmKernel<RM, packed, KMAX 7|8> with K4, K5 and KMAX jobs in one
//      launch (4.18: routed K4/K5 with a K8 shared expert), and KMAX kPrefillMoeK7Half with K3, K3.5
//      and K7 jobs (3.18, 3.68); fp64 reference. The fp16 form (HALF) bit-equal to the fp16 of the
//      fp32 form; the kPrefillMoeK7Half K3 and K7 jobs bit-equal to the KMAX 7 kernel.
//   5. Decode MoE bodies of MoeFusedKernelWide<R, KR, 7> (MoeAnyBody, MoeAnyBodyChunked) for the
//      3.18/3.68 pairs K3+7, K3.5+7, K4+7: routed rows 1..R at KR, shared rows R at K7, items of 16
//      and 8 column blocks, cache policy 0/4, full-span and 40-tile chunked x staging; fp64
//      reference. A mutant (one flipped tile word) must fail.
// Exit 0 and "packs_wide_test: PASS" when every case passes.
#include "../bench/prefill_common.h"
#include "../engine/layers/prefill_moe.h"
#include "../engine/layers/moe_rows.h"
#include "../engine/exl3/exl3_ring.h"
#include "../engine/exl3/front_order.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <type_traits>
#include <vector>

using namespace crucible;
using namespace prefill_bench;

namespace {

// exllamav3 frac.cu, MASK 0xAAAA: the ring bit where position pos's 16-bit window ends (K = KA + 0.5).
int FracEnd(int pos, int ka) {
  int s = (pos >> 4) * (16 * ka + 8);
  for (int j = 0; j <= (pos & 15); ++j) s += ka + ((0xAAAAu >> j) & 1);
  return s;
}

// Weight (input i, output o) of a matrix of I/16 x O/16 tiles in engine order (column-block-major).
// K is a width code: 2..8, or 35 for K3.5.
float CpuWeight(const std::vector<uint32_t>& tiles, int I, int K, int i, int o) {
  const int r = i & 15, c = o & 15, lane = 4 * (c & 7) + (r & 7) / 2;
  const int pos = 8 * lane + (r & 1) + ((r & 8) ? 2 : 0) + ((c & 8) ? 4 : 0), T = TileDwords(K), bits = 32 * T;
  const auto* t = tiles.data() + ((size_t)(o / 16) * (I / 16) + i / 16) * T;
  const int end = IsHalfK(K) ? FracEnd(pos, K / 10) : (pos + 1) * K;
  uint32_t state = 0;
  for (int z = 0; z < 16; ++z) {
    const int bit = (end - 16 + z + bits) % bits;
    state = (state << 1) | ((t[bit / 32] >> (31 - bit % 32)) & 1);
  }
  const uint32_t p = state * kMul1;
  const int sum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
  return __half2float(__float2half((float)((1024. + sum) * 0.00676727294921875 - 10.3828125)));
}

struct Mat {
  int I, O, K;
  std::vector<uint32_t> tiles;
  std::vector<float> w;  // [I][O]
};

Mat RandomMat(int I, int O, int K, unsigned seed) {
  Mat m{I, O, K, std::vector<uint32_t>((size_t)I * O / 256 * TileDwords(K)), std::vector<float>((size_t)I * O)};
  std::mt19937 rng(seed);
  for (auto& x : m.tiles) x = rng();
  for (int i = 0; i < I; ++i)
    for (int o = 0; o < O; ++o) m.w[(size_t)i * O + o] = CpuWeight(m.tiles, I, K, i, o);
  return m;
}

int failures = 0, cases = 0;

void Report(bool ok, const char* what, int K, int a, int b, int c, double err) {
  ++cases;
  if (!ok) ++failures;
  std::printf("%s K=%d %d %d %d err=%.3e %s\n", what, K, a, b, c, err, ok ? "PASS" : "FAIL");
}

// Relative error against fp64 y[r][o] = sum_i x[r][i] w[i][o]; got is [R][O].
double GemmError(const Mat& m, const std::vector<__half>& x, int R, const std::vector<float>& got) {
  double worst = 0;
  for (int r = 0; r < R; ++r)
    for (int o = 0; o < m.O; ++o) {
      double ref = 0, mag = 0;
      for (int i = 0; i < m.I; ++i) {
        const double p = Value(x[(size_t)r * m.I + i]) * m.w[(size_t)i * m.O + o];
        ref += p;
        mag += std::fabs(p);
      }
      const double e = std::fabs(got[(size_t)r * m.O + o] - ref) / (mag + 1e-30);
      if (!std::isfinite(e)) return INFINITY;
      worst = std::max(worst, e);
    }
  return worst;
}

// ---- 1. DecodeLane -------------------------------------------------------------------------------

template <int K>
__global__ void DecodeAllKernel(const uint32_t* tiles, __half* out) {
  constexpr int T = TileDwords(K);
  const int lane = threadIdx.x, tile = blockIdx.x;
  const LaneWindow<K> win(lane);
  const uint32_t* t = tiles + (size_t)tile * T;
  __half2 P[4];
  DecodeLane<K, kMulTrue16>(t[win.d0], t[(win.d0 + 1) % T], t[(win.d0 + 2) % T], win.shift, P);
  // P0 rows (r0, r0+1) col c0, P1 rows (r0+8, r0+9) col c0, P2 col c0+8, P3 rows r0+8.. col c0+8.
  const int r0 = 2 * (lane % 4), c0 = lane / 4;
  __half* o = out + (size_t)tile * 256;
  const int rows[4] = {r0, r0 + 8, r0, r0 + 8}, cols[4] = {c0, c0, c0 + 8, c0 + 8};
  for (int k = 0; k < 4; ++k) {
    o[rows[k] * 16 + cols[k]] = __low2half(P[k]);
    o[(rows[k] + 1) * 16 + cols[k]] = __high2half(P[k]);
  }
}

template <int K>
void DecodeCase() {
  const int I = 64, O = 64, tiles = (I / 16) * (O / 16);
  const Mat m = RandomMat(I, O, K, 100 + K);
  Buffer<uint32_t> dt(m.tiles);
  Buffer<__half> out((size_t)tiles * 256);
  out.Nan();
  DecodeAllKernel<K><<<tiles, 32>>>(dt.p, out.p);
  CheckLaunch();
  const auto got = out.Get();
  long bad = 0;
  for (int i = 0; i < I; ++i)
    for (int o = 0; o < O; ++o) {
      const size_t tile = (size_t)(o / 16) * (I / 16) + i / 16;
      const __half g = got[tile * 256 + (i % 16) * 16 + o % 16];
      const __half want = __float2half(m.w[(size_t)i * O + o]);
      bad += __half_as_ushort(g) != __half_as_ushort(want);
    }
  Report(bad == 0, "decode-lane bitwise", K, I, O, 0, (double)bad);
}

// ---- 2. Decode GEMV --------------------------------------------------------------------------------

template <int R>
void GemvCase(const Mat& m, int S, int cache, bool policy) {
  const auto x = Half(Random((size_t)R * m.I, .1f, 7 + R));
  Buffer<uint32_t> dt(m.tiles);
  Buffer<__half> dx(x);
  Buffer<float> partial((size_t)S * R * m.O);
  partial.Nan();
  LinJob j{};
  j.tiles = dt.p;
  j.xh = dx.p;
  j.partial = partial.p;
  j.cache_policy = cache;
  j.I = m.I; j.O = m.O; j.K = m.K; j.S = S; j.R = R;
  Buffer<LinJob> dj(std::vector<LinJob>{j});
  std::vector<GemvItem> items;
  for (int s = 0; s < S; ++s)
    for (int b = 0; b < m.O / 16; b += 8) items.push_back({0, s, b, 8});
  Buffer<GemvItem> di(items);
  const size_t lds = (size_t)R * (m.I / 16 / S) * 32;
  if (policy) LinPolicyKernel<R, kMaxWideDecodeK><<<items.size(), 256, lds>>>(dj.p, di.p, items.size(), false, false);
  else LinGemvKernel<R, kMaxWideDecodeK><<<items.size(), 256, lds>>>(dj.p, di.p, items.size());
  CheckLaunch();
  const auto raw = partial.Get();
  std::vector<float> got((size_t)R * m.O, 0.f);
  for (int s = 0; s < S; ++s)
    for (size_t i = 0; i < got.size(); ++i) got[i] += raw[(size_t)s * R * m.O + i];
  const double e = GemmError(m, x, R, got);
  Report(e < 1e-5, policy ? "gemv-policy" : "gemv", m.K, R, S, cache, e);
}

void GemvCases(int K) {
  const Mat m = RandomMat(512, 256, K, 200 + K);
  for (const int S : {1, 2})
    for (const int cache : {0, 4}) {
      GemvCase<1>(m, S, cache, false);
      GemvCase<2>(m, S, cache, false);
      GemvCase<4>(m, S, cache, false);
      GemvCase<8>(m, S, cache, false);
      GemvCase<1>(m, S, cache, true);
      GemvCase<4>(m, S, cache, true);
    }
}

// ---- 2b. Front order and the wide ring ----------------------------------------------------------------

// The tiles of m in front order for split S (the loader's Trellis rule: tile (a, b) moves to FrontTile).
std::vector<uint32_t> FrontTiles(const Mat& m, int S) {
  const int A = m.I / 16, B = m.O / 16, T = TileDwords(m.K);
  std::vector<uint32_t> f(m.tiles.size());
  for (int b = 0; b < B; ++b)
    for (int a = 0; a < A; ++a)
      std::memcpy(&f[FrontTile(b, a, A, B, S) * T], &m.tiles[((size_t)b * A + a) * T], T * 4);
  return f;
}

// form 0: LinPolicyKernel<R, 8> engine order (the reference); 1: LinPolicyKernel<R, 8, true> front order;
// 2, 3: LinRingFlowKernel<false | true, 8> (R 1). The split partials as raw bits.
template <int R>
std::vector<uint32_t> GemvForm(const Mat& m, const std::vector<__half>& x, int S, int cache, int form, int grid) {
  const bool front = form == 1 || form == 3;
  Buffer<uint32_t> dt(front ? FrontTiles(m, S) : m.tiles);
  Buffer<__half> dx(x);
  Buffer<float> partial((size_t)S * R * m.O);
  partial.Nan();
  LinJob j{};
  j.tiles = dt.p;
  j.xh = dx.p;
  j.partial = partial.p;
  j.cache_policy = cache;
  j.I = m.I; j.O = m.O; j.K = m.K; j.S = S; j.R = R;
  Buffer<LinJob> dj(std::vector<LinJob>{j});
  std::vector<GemvItem> items;
  for (int s = 0; s < S; ++s)
    for (int b = 0; b < m.O / 16; b += 8) items.push_back({0, s, b, 8});
  Buffer<GemvItem> di(items);
  const int n = (int)items.size(), words = (int)(m.I / 16 / S * 8);
  const size_t lds = (size_t)R * (m.I / 16 / S) * 32;
  if (form == 0) LinPolicyKernel<R, kMaxWideDecodeK><<<n, 256, lds>>>(dj.p, di.p, n, false, false);
  else if (form == 1) LinPolicyKernel<R, kMaxWideDecodeK, true><<<n, 256, lds>>>(dj.p, di.p, n, false, false);
  else if constexpr (R == 1) {
    if (form == 2)
      LinRingFlowKernel<false, kMaxWideDecodeK><<<std::min(grid, n), 320, 2 * lds>>>(dj.p, di.p, n, words, false, false);
    else
      LinRingFlowKernel<true, kMaxWideDecodeK><<<std::min(grid, n), 320, 2 * lds>>>(dj.p, di.p, n, words, false, false);
  }
  CheckLaunch();
  const auto raw = partial.Get();
  std::vector<uint32_t> bits(raw.size());
  std::memcpy(bits.data(), raw.data(), raw.size() * 4);
  return bits;
}

void FrontGemvCases(int K) {
  const Mat m = RandomMat(512, 256, K, 400 + K);
  static const char* names[] = {"", "gemv-policy-front", "gemv-ring8-engine", "gemv-ring8-front"};
  for (const int S : {1, 2})
    for (const int cache : {0, 4}) {
      const auto x1 = Half(Random((size_t)m.I, .1f, 31 + S)), x4 = Half(Random((size_t)4 * m.I, .1f, 41 + S));
      const auto ref1 = GemvForm<1>(m, x1, S, cache, 0, 0), ref4 = GemvForm<4>(m, x4, S, cache, 0, 0);
      for (const int form : {1, 2, 3})
        for (const int grid : {3, 80}) {
          if (form == 1 && grid != 80) continue;
          const bool same = GemvForm<1>(m, x1, S, cache, form, grid) == ref1;
          Report(same, names[form], K, 1, S, cache * 100 + grid, same ? 0. : 1.);
        }
      const bool same4 = GemvForm<4>(m, x4, S, cache, 1, 0) == ref4;
      Report(same4, names[1], K, 4, S, cache, same4 ? 0. : 1.);
    }
  // A mutant (one flipped tile word in the front copy) must differ: the check reads the tiles it compares.
  const auto x = Half(Random((size_t)m.I, .1f, 77));
  Mat bad = m;
  bad.tiles[5] ^= 0x10000u;
  const bool differs = GemvForm<1>(bad, x, 1, 0, 3, 80) != GemvForm<1>(m, x, 1, 0, 0, 0);
  Report(differs, "gemv-ring8-front mutant differs", K, 1, 1, 0, differs ? 0. : 1.);
}

// ---- 3. Prefill dense GEMM ---------------------------------------------------------------------------

std::vector<__half> PackX(const std::vector<__half>& x, int M, int I) {
  std::vector<__half> packed(x.size());
  for (int r = 0; r < M; ++r)
    for (int i = 0; i < I; ++i) packed[((size_t)(i / 16) * M + r) * 16 + i % 16] = x[(size_t)r * I + i];
  return packed;
}

// Match the four-wave launch. The default workgroup limit spills the RM8 accumulators.
template <int K, int RM, int NB>
__global__ void __launch_bounds__(128) WideBodyKernel(Exl3GemmJob j, const Exl3GemmItem* items, int n) {
  __shared__ uint32_t ws[kGemmWeightWords];
  if ((int)blockIdx.x >= n) return;
  PrefillWideBody<K, RM, NB>(j, items[blockIdx.x], ws);
}

template <int K, int RM>
void PrefillCase(const Mat& m, int M) {
  const auto x = Half(Random((size_t)M * m.I, .1f, 19 + M));
  Buffer<uint32_t> dt(m.tiles);
  Buffer<__half> dx(PackX(x, M, m.I));
  Buffer<float> y((size_t)M * m.O);
  y.Nan();
  Exl3GemmJob j{dt.p, dx.p, y.p, nullptr, m.I, m.O, M, 1, K, M};
  std::vector<Exl3GemmItem> items;
  for (int r = 0; r < M; r += 16 * RM)
    for (int b = 0; b < m.O / 16; b += 4 * 2) items.push_back({0, 0, r, b});
  Buffer<Exl3GemmItem> di(items);
  WideBodyKernel<K, RM, 2><<<items.size(), 128>>>(j, di.p, (int)items.size());
  CheckLaunch();
  const double e = GemmError(m, x, M, y.Get());
  Report(e < 1e-5, "prefill-dense", K, RM, M, 0, e);
}

// PrefillGemmOutWideKernel (the engine's fused K7/K8 output GEMM, kEpiStore) in engine order, or in front
// order for split S; the output rows as raw bits.
template <int K, int RM, bool FRONT>
std::vector<uint32_t> PrefillOutWide(const Mat& m, const std::vector<__half>& x, int M, int S) {
  Buffer<uint32_t> dt(FRONT ? FrontTiles(m, S) : m.tiles);
  Buffer<__half> dx(PackX(x, M, m.I));
  Buffer<__half> svh(Half(Random((size_t)m.O, 1.f, 61)));
  Buffer<float> y((size_t)M * m.O);
  y.Nan();
  LinJob L{};
  L.svh = svh.p;
  L.dst = y.p;
  L.ldd = m.O;
  L.epi = kEpiStore;
  L.I = m.I; L.O = m.O; L.K = K; L.R = M; L.S = 1;
  Buffer<LinJob> dl(std::vector<LinJob>{L});
  Buffer<Exl3GemmJob> dj(std::vector<Exl3GemmJob>{{dt.p, dx.p, nullptr, nullptr, m.I, m.O, M, 1, K, M, FRONT ? S : 0}});
  std::vector<Exl3GemmItem> items;
  for (int r = 0; r < M; r += 16 * RM)
    for (int b = 0; b < m.O / 16; b += kFusedWaves) items.push_back({0, 0, r, b});
  Buffer<Exl3GemmItem> di(items);
  if constexpr (FRONT) {
    LaunchPrefillGemmOutWide(K, RM, true, M, dl.p, dj.p, di.p, (int)items.size());
  } else {
    PrefillGemmOutWideKernel<RM, 2, true, K, false><<<items.size(), 32 * kFusedWaves / 2>>>(
        dl.p, dj.p, di.p, (int)items.size());
  }
  CheckLaunch();
  const auto raw = y.Get();
  std::vector<uint32_t> bits(raw.size());
  std::memcpy(bits.data(), raw.data(), raw.size() * 4);
  return bits;
}

template <int K, int RM>
void PrefillFrontCase(const Mat& m, int M, int S) {
  const auto x = Half(Random((size_t)M * m.I, .1f, 23 + M));
  const bool same = PrefillOutWide<K, RM, true>(m, x, M, S) == PrefillOutWide<K, RM, false>(m, x, M, S);
  Report(same, "prefill-out-wide-front", K, RM, M, S, same ? 0. : 1.);
}

template <int K>
void PrefillCases() {
  const Mat m = RandomMat(256, 128, K, 300 + K);
  for (const int M : {9, 16, 17, 32, 33, 64, 65, 129, 256}) {
    PrefillCase<K, 2>(m, M);
    PrefillCase<K, 4>(m, M);
    PrefillCase<K, 8>(m, M);
    for (const int S : {1, 2}) {
      PrefillFrontCase<K, 2>(m, M, S);
      PrefillFrontCase<K, 4>(m, M, S);
      PrefillFrontCase<K, 8>(m, M, S);
    }
  }
}

// ---- 4. Prefill MoE GEMM -----------------------------------------------------------------------------

// One PrefillMoeGemmKernel<RM, packed, KMAX, HALF> launch over the jobs of mats (inputs xs, M rows);
// each job's partial as raw bits (fp32, or fp16 with HALF).
template <int RM, int KMAX, bool HALF>
std::vector<std::vector<uint32_t>> MoeLaunch(const std::vector<Mat>& mats, const std::vector<std::vector<__half>>& xs,
                                             int M) {
  using Out = std::conditional_t<HALF, __half, float>;
  std::vector<std::unique_ptr<Buffer<uint32_t>>> dts;
  std::vector<std::unique_ptr<Buffer<__half>>> dxs;
  std::vector<std::unique_ptr<Buffer<Out>>> ys;
  std::vector<Exl3GemmJob> jobs;
  std::vector<Exl3GemmItem> items;
  for (size_t n = 0; n < mats.size(); ++n) {
    const Mat& m = mats[n];
    dts.push_back(std::make_unique<Buffer<uint32_t>>(m.tiles));
    dxs.push_back(std::make_unique<Buffer<__half>>(PackX(xs[n], M, m.I)));
    ys.push_back(std::make_unique<Buffer<Out>>((size_t)M * m.O));
    ys[n]->Nan();
    jobs.push_back({dts[n]->p, dxs[n]->p, reinterpret_cast<float*>(ys[n]->p), nullptr, m.I, m.O, M, 1, m.K, M});
    for (int r = 0; r < M; r += 16 * RM)
      for (int b = 0; b < m.O / 16; b += 4 * kMoeNb) items.push_back({(int)n, 0, r, b});
  }
  Buffer<Exl3GemmJob> dj(jobs);
  Buffer<Exl3GemmItem> di(items);
  Buffer<int> count(std::vector<int>{(int)items.size()});
  PrefillMoeGemmKernel<RM, true, KMAX, HALF><<<64, 128>>>(dj.p, di.p, count.p);
  CheckLaunch();
  std::vector<std::vector<uint32_t>> out;
  for (const auto& y : ys) {
    const std::vector<Out> v = y->Get();
    std::vector<uint32_t> bits(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
      if constexpr (HALF) bits[i] = __half_as_ushort(v[i]);
      else std::memcpy(&bits[i], &v[i], 4);
    }
    out.push_back(std::move(bits));
  }
  return out;
}

// Values of a and b that differ in their bits (a and b of the same size).
double BitsDiffer(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  double n = a.size() == b.size() ? 0 : 1;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) n += a[i] != b[i];
  return n;
}

// Jobs of widths K4, K5 and KMAX; for kPrefillMoeK7Half K3, K3.5 and K7 (a 3.18 layer, the K3.5
// layers of 3.68 with one more width). Checks:
//   - fp32 partials against the fp64 reference;
//   - the fp16 form (HALF, the down projection): bit-equal to the saturated fp16 of the fp32 partial;
//   - kPrefillMoeK7Half: its K3 and K7 jobs bit-equal to the KMAX 7 kernel (fp32 and fp16).
template <int RM, int KMAX>
void MoeCase(int M) {
  const int I = 256, O = 128;
  const std::vector<int> widths =
      KMAX == kPrefillMoeK7Half ? std::vector<int>{3, 35, 7}
      : KMAX == kPrefillMoeK8Half ? std::vector<int>{3, 5, 35, 8}
      : KMAX == kPrefillMoeK6Low  ? std::vector<int>{2, 25, 3, 5, 6}
      : KMAX == 5                 ? std::vector<int>{3, 4, 5}
                                  : std::vector<int>{4, 5, KMAX};
  std::vector<Mat> mats;
  std::vector<std::vector<__half>> xs;
  for (size_t n = 0; n < widths.size(); ++n) {
    mats.push_back(RandomMat(I, O, widths[n], 400 + 100 * n + M));
    xs.push_back(Half(Random((size_t)M * I, .1f, 50 + n)));
  }
  const auto full = MoeLaunch<RM, KMAX, false>(mats, xs, M);
  const auto half = MoeLaunch<RM, KMAX, true>(mats, xs, M);
  for (size_t n = 0; n < mats.size(); ++n) {
    std::vector<float> y(full[n].size());
    std::vector<uint32_t> want(full[n].size());
    for (size_t i = 0; i < y.size(); ++i) {
      std::memcpy(&y[i], &full[n][i], 4);
      const float v = std::fabs(y[i]) > 65504.f ? std::copysign(65504.f, y[i]) : y[i];
      want[i] = __half_as_ushort(__float2half(v));
    }
    const double e = GemmError(mats[n], xs[n], M, y);
    Report(e < 1e-5, "prefill-moe", mats[n].K, RM, M, KMAX, e);
    const double d = BitsDiffer(half[n], want);
    Report(d == 0, "prefill-moe fp16 out", mats[n].K, RM, M, KMAX, d);
  }
  if constexpr (KMAX == kPrefillMoeK7Half) {
    const std::vector<Mat> same{mats[0], mats[2]};
    const std::vector<std::vector<__half>> same_x{xs[0], xs[2]};
    const auto full7 = MoeLaunch<RM, 7, false>(same, same_x, M);
    const auto half7 = MoeLaunch<RM, 7, true>(same, same_x, M);
    for (size_t n = 0; n < same.size(); ++n) {
      const size_t k = n ? 2 : 0;
      Report(BitsDiffer(full[k], full7[n]) == 0, "prefill-moe K7half=KMAX7", same[n].K, RM, M, 32,
             BitsDiffer(full[k], full7[n]));
      Report(BitsDiffer(half[k], half7[n]) == 0, "prefill-moe K7half=KMAX7", same[n].K, RM, M, 16,
             BitsDiffer(half[k], half7[n]));
    }
  } else if constexpr (KMAX == kPrefillMoeK8Half) {
    const std::vector<Mat> same{mats[0], mats[1], mats[3]};
    const std::vector<std::vector<__half>> same_x{xs[0], xs[1], xs[3]};
    const auto full8 = MoeLaunch<RM, 8, false>(same, same_x, M);
    const auto half8 = MoeLaunch<RM, 8, true>(same, same_x, M);
    const size_t idx[3] = {0, 1, 3};
    for (size_t n = 0; n < same.size(); ++n) {
      const size_t k = idx[n];
      Report(BitsDiffer(full[k], full8[n]) == 0, "prefill-moe K8half=KMAX8", same[n].K, RM, M, 32,
             BitsDiffer(full[k], full8[n]));
      Report(BitsDiffer(half[k], half8[n]) == 0, "prefill-moe K8half=KMAX8", same[n].K, RM, M, 16,
             BitsDiffer(half[k], half8[n]));
    }
  } else if constexpr (KMAX == kPrefillMoeK6Low) {
    const std::vector<Mat> same{mats[3]};
    const std::vector<std::vector<__half>> same_x{xs[3]};
    const auto full5 = MoeLaunch<RM, 5, false>(same, same_x, M);
    const auto half5 = MoeLaunch<RM, 5, true>(same, same_x, M);
    Report(BitsDiffer(full[3], full5[0]) == 0, "prefill-moe K6low=KMAX5", 5, RM, M, 32,
           BitsDiffer(full[3], full5[0]));
    Report(BitsDiffer(half[3], half5[0]) == 0, "prefill-moe K6low=KMAX5", 5, RM, M, 16,
           BitsDiffer(half[3], half5[0]));
  }
}

template <int KMAX>
void MoeCases() {
  for (const int M : {16, 40, 96, 200}) {
    MoeCase<2, KMAX>(M);
    MoeCase<4, KMAX>(M);
    MoeCase<6, KMAX>(M);
  }
}

// ---- 5. Decode MoE bodies -------------------------------------------------------------------------

// The gate/up branch of MoeFusedKernelWide<R, KR, KS, kMoePf, CACHE, kMoeCols, XC> for one job.
template <int R, int KR, int KS, int CACHE, int XC>
__global__ void __launch_bounds__(256) MoeBodyKernel(const LinJob* jobs, const GemvItem* items) {
  extern __shared__ uint32_t xs[];
  const GemvItem item = items[blockIdx.x];
  const LinJob& job = jobs[item.job];
  const int K = __builtin_amdgcn_readfirstlane(job.K);
  const int rows = __builtin_amdgcn_readfirstlane(job.R);
  if constexpr (XC > 0) MoeAnyBodyChunked<R, KR, KS, kMoePf, kMoeCols, CACHE, XC>(K, rows, job, item, xs);
  else MoeAnyBody<R, KR, KS, kMoePf, kMoeCols, CACHE>(K, rows, job, item, xs, [&] { MoeFillX(job, item, rows, xs); });
}

// rows x m.I input, one job of width m.K; mutant: flip one tile word on the device copy.
template <int R, int KR, int KS, int CACHE, int XC>
double MoeBodyError(const Mat& m, int rows, bool mutant = false) {
  const auto x = Half(Random((size_t)rows * m.I, .1f, 900 + rows + m.K));
  std::vector<uint32_t> tiles = m.tiles;
  if (mutant) tiles[tiles.size() / 2 + 3] ^= 0x00100000u;
  Buffer<uint32_t> dt(tiles);
  Buffer<__half> dx(x);
  Buffer<float> partial((size_t)rows * m.O);
  partial.Nan();
  LinJob j{};
  j.tiles = dt.p;
  j.xh = dx.p;
  j.partial = partial.p;
  j.cache_policy = CACHE;
  j.I = m.I; j.O = m.O; j.K = m.K; j.S = 1; j.R = rows;
  Buffer<LinJob> dj(std::vector<LinJob>{j});
  std::vector<GemvItem> items;
  constexpr int ib = kMoeItemBlocks<kMoeCols>;
  for (int b = 0; b < m.O / 16; b += ib) items.push_back({0, 0, b, std::min(ib, m.O / 16 - b)});
  Buffer<GemvItem> di(items);
  const size_t lds = MoeFusedLds(R, XC, (size_t)R * (m.I / 16) * 32, 0);
  MoeBodyKernel<R, KR, KS, CACHE, XC><<<items.size(), 256, lds>>>(dj.p, di.p);
  CheckLaunch();
  return GemmError(m, x, rows, partial.Get());
}

// Routed rows 1, R / 2 and R at KR; shared rows R at KS. I 640 and 1280 (spans of one and two
// 40-tile chunks), O 256 (items of 16 blocks) and 128 (8 blocks).
template <int R, int KR, int KS, int CACHE, int XC>
void MoeBodyCases(const std::vector<Mat>& routed, const std::vector<Mat>& shared) {
  std::vector<int> counts{1};
  for (const int rows : {(R + 1) / 2, R})
    if (rows != counts.back()) counts.push_back(rows);
  for (const Mat& m : routed)
    for (const int rows : counts) {
      const double e = MoeBodyError<R, KR, KS, CACHE, XC>(m, rows);
      Report(e < 1e-5, XC ? "moe-body-chunked routed" : "moe-body routed", m.K, R, rows, m.I * 1000 + m.O, e);
    }
  for (const Mat& m : shared) {
    const double e = MoeBodyError<R, KR, KS, CACHE, XC>(m, R);
    Report(e < 1e-5, XC ? "moe-body-chunked shared" : "moe-body shared", m.K, R, R, m.I * 1000 + m.O, e);
  }
}

template <int KR>
void MoeBodyPair() {
  constexpr int KS = 7;
  std::vector<Mat> routed, shared;
  for (const auto& [I, O] : {std::pair{640, 256}, std::pair{1280, 128}}) {
    routed.push_back(RandomMat(I, O, KR, 700 + KR + I + O));
    shared.push_back(RandomMat(I, O, KS, 800 + KR + I + O));
  }
  MoeBodyCases<1, KR, KS, 0, 0>(routed, shared);
  MoeBodyCases<2, KR, KS, 0, 0>(routed, shared);
  MoeBodyCases<5, KR, KS, 0, 0>(routed, shared);
  MoeBodyCases<8, KR, KS, 0, 0>(routed, shared);
  MoeBodyCases<8, KR, KS, 4, 0>(routed, shared);
  // The engine stages K3 and K3.5 routed layers in chunks from R = 2 on (MoeFusedWideLaunch).
  if constexpr (KR == 3 || KR == 35) {
    MoeBodyCases<2, KR, KS, 0, kMoeChunk>(routed, shared);
    MoeBodyCases<8, KR, KS, 0, kMoeChunk>(routed, shared);
    MoeBodyCases<8, KR, KS, 4, kMoeChunk>(routed, shared);
  }
  // The check must reject a wrong tile (routed and shared).
  for (const Mat* m : {&routed[0], &shared[0]}) {
    const double e = MoeBodyError<8, KR, KS, 0, 0>(*m, 8, true);
    Report(!(e < 1e-5), "moe-body mutant rejected", m->K, 8, 8, 0, e);
  }
}

// ---- 6. Full MoeFusedKernelWide end-to-end (gate/up + mid + down, including split KRDN != KR and KR == KS) ----

void CpuWht128(double* v) {
  for (int step = 1; step < 128; step <<= 1) {
    for (int i = 0; i < 128; i += 2 * step) {
      for (int j = 0; j < step; ++j) {
        const double a = v[i + j], b = v[i + j + step];
        v[i + j] = a + b;
        v[i + j + step] = a - b;
      }
    }
  }
}

double CpuFusedWideJobErr(const Mat& mg, const Mat& mu, const Mat& md,
                          const std::vector<__half>& xg, const std::vector<__half>& xu,
                          const std::vector<__half>& svh_g, const std::vector<__half>& svh_u,
                          const std::vector<__half>& suh_d, int rows, const std::vector<float>& got) {
  const double had_norm = 1.0 / std::sqrt(128.0);
  std::vector<__half> xh_d((size_t)rows * kMoeInter);
  for (int r = 0; r < rows; ++r) {
    std::vector<double> gp(kMoeInter, 0.0), up(kMoeInter, 0.0);
    for (int c = 0; c < kMoeInter; ++c) {
      double sg = 0.0, su = 0.0;
      for (int i = 0; i < kHidden; ++i) {
        sg += Value(xg[(size_t)r * kHidden + i]) * mg.w[(size_t)i * kMoeInter + c];
        su += Value(xu[(size_t)r * kHidden + i]) * mu.w[(size_t)i * kMoeInter + c];
      }
      gp[c] = sg;
      up[c] = su;
    }
    for (int blk = 0; blk < kMoeInter; blk += 128) {
      CpuWht128(&gp[blk]);
      CpuWht128(&up[blk]);
      double mv[128];
      for (int j = 0; j < 128; ++j) {
        const double g = gp[blk + j] * had_norm * Value(svh_g[blk + j]);
        const double u = up[blk + j] * had_norm * Value(svh_u[blk + j]);
        const double silu = g / (1.0 + std::exp(-g));
        const float h1 = __half2float(__float2half(float(silu * u)));
        mv[j] = double(__half2float(__float2half(h1 * float(Value(suh_d[blk + j])))));
      }
      CpuWht128(mv);
      for (int j = 0; j < 128; ++j) xh_d[(size_t)r * kMoeInter + blk + j] = __float2half(float(mv[j] * had_norm));
    }
  }
  return GemmError(md, xh_d, rows, got);
}

template <int R, int KR, int KS, int KRDN, int CACHE, int XC>
void MoeFusedWideEndToEnd(int routed_rows, bool mutate_dn = false) {
  const Mat rg = RandomMat(kHidden, kMoeInter, KR, 1001 + KR * 7 + R);
  const Mat ru = RandomMat(kHidden, kMoeInter, KR, 1002 + KR * 7 + R);
  Mat rd = RandomMat(kMoeInter, kHidden, KRDN, 1003 + KRDN * 7 + R);
  const Mat sg = RandomMat(kHidden, kMoeInter, KS, 1004 + KS * 7 + R);
  const Mat su = RandomMat(kHidden, kMoeInter, KS, 1005 + KS * 7 + R);
  const Mat sd = RandomMat(kMoeInter, kHidden, KS, 1006 + KS * 7 + R);
  std::vector<uint32_t> rd_tiles_gpu = rd.tiles;
  if (mutate_dn) rd_tiles_gpu[rd_tiles_gpu.size() / 2 + 5] ^= 0x00100000u;

  const auto r_xg = Half(Random((size_t)routed_rows * kHidden, .1f, 2001 + R));
  const auto r_xu = Half(Random((size_t)routed_rows * kHidden, .1f, 2002 + R));
  const auto s_xg = Half(Random((size_t)R * kHidden, .1f, 2003 + R));
  const auto s_xu = Half(Random((size_t)R * kHidden, .1f, 2004 + R));
  const auto r_svh_g = Half(Random(kMoeInter, 1.f, 2011)), r_svh_u = Half(Random(kMoeInter, 1.f, 2012));
  const auto r_suh_d = Half(Random(kMoeInter, 1.f, 2013));
  const auto s_svh_g = Half(Random(kMoeInter, 1.f, 2014)), s_svh_u = Half(Random(kMoeInter, 1.f, 2015));
  const auto s_suh_d = Half(Random(kMoeInter, 1.f, 2016));

  Buffer<uint32_t> d_rg(rg.tiles), d_ru(ru.tiles), d_rd(rd_tiles_gpu);
  Buffer<uint32_t> d_sg(sg.tiles), d_su(su.tiles), d_sd(sd.tiles);
  Buffer<__half> d_rxg(r_xg), d_rxu(r_xu), d_sxg(s_xg), d_sxu(s_xu);
  Buffer<__half> d_rsvg(r_svh_g), d_rsvu(r_svh_u), d_rsud(r_suh_d);
  Buffer<__half> d_ssvg(s_svh_g), d_ssvu(s_svh_u), d_ssud(s_suh_d);
  Buffer<float> p_rg((size_t)routed_rows * kMoeInter), p_ru((size_t)routed_rows * kMoeInter),
      p_rd((size_t)routed_rows * kHidden);
  Buffer<float> p_sg((size_t)R * kMoeInter), p_su((size_t)R * kMoeInter), p_sd((size_t)R * kHidden);
  p_rg.Nan(); p_ru.Nan(); p_rd.Nan(); p_sg.Nan(); p_su.Nan(); p_sd.Nan();

  auto make_job = [&](uint32_t* t, __half* xh, __half* suh, __half* svh, float* p, int I, int O, int K, int rows) {
    LinJob j{};
    j.tiles = t; j.xh = xh; j.suh = suh; j.svh = svh; j.partial = p;
    j.cache_policy = CACHE; j.I = I; j.O = O; j.K = K; j.S = 1; j.R = rows;
    return j;
  };
  std::vector<LinJob> gu_jobs = {
      make_job(d_rg.p, d_rxg.p, nullptr, d_rsvg.p, p_rg.p, kHidden, kMoeInter, KR, routed_rows),
      make_job(d_ru.p, d_rxu.p, nullptr, d_rsvu.p, p_ru.p, kHidden, kMoeInter, KR, routed_rows),
      make_job(d_sg.p, d_sxg.p, nullptr, d_ssvg.p, p_sg.p, kHidden, kMoeInter, KS, R),
      make_job(d_su.p, d_sxu.p, nullptr, d_ssvu.p, p_su.p, kHidden, kMoeInter, KS, R),
  };
  std::vector<LinJob> dn_jobs = {
      make_job(d_rd.p, nullptr, d_rsud.p, nullptr, p_rd.p, kMoeInter, kHidden, KRDN, routed_rows),
      make_job(d_sd.p, nullptr, d_ssud.p, nullptr, p_sd.p, kMoeInter, kHidden, KS, R),
  };
  constexpr int ib = kMoeItemBlocks<kMoeCols>;
  std::vector<GemvItem> gu_items, dn_items;
  for (int ji = 0; ji < 4; ++ji)
    for (int b = 0; b < kMoeInter / 16; b += ib) gu_items.push_back({ji, 0, b, std::min(ib, kMoeInter / 16 - b)});
  for (int ji = 0; ji < 2; ++ji)
    for (int b = 0; b < kHidden / 16; b += ib) dn_items.push_back({ji, 0, b, std::min(ib, kHidden / 16 - b)});
  Buffer<LinJob> d_gu(gu_jobs), d_dn(dn_jobs);
  Buffer<GemvItem> d_gui(gu_items), d_dni(dn_items);
  Buffer<unsigned> d_done(std::vector<unsigned>{0u, 0u});

  const size_t gu_lds = (size_t)R * (kHidden / 16) * 32;
  const size_t dn_lds = (size_t)R * (kMoeInter / 16) * 32;
  const size_t lds = MoeFusedLds(R, XC, gu_lds, dn_lds);
  hipLaunchKernelGGL((MoeFusedKernelWide<R, KR, KS, kMoePf, CACHE, kMoeCols, XC, KRDN>),
                     dim3(gu_items.size() + dn_items.size()), dim3(256), lds, 0,
                     d_gu.p, d_gui.p, (int)gu_items.size(), d_dn.p, d_dni.p, (int)dn_items.size(), d_done.p);
  CheckLaunch();

  const double er = CpuFusedWideJobErr(rg, ru, rd, r_xg, r_xu, r_svh_g, r_svh_u, r_suh_d, routed_rows, p_rd.Get());
  const double es = CpuFusedWideJobErr(sg, su, sd, s_xg, s_xu, s_svh_g, s_svh_u, s_suh_d, R, p_sd.Get());
  if (mutate_dn) {
    Report(!(er < 1e-4), "moe-fused-wide split dn mutant rejected", KRDN, R, routed_rows, KS, er);
  } else {
    Report(er < 1e-4, XC ? "moe-fused-wide-chunked routed" : "moe-fused-wide routed", KR * 100 + KRDN, R, routed_rows,
           KS, er);
    Report(es < 1e-4, XC ? "moe-fused-wide-chunked shared" : "moe-fused-wide shared", KR * 100 + KRDN, R, R, KS, es);
  }
}

}  // namespace

int main() {
  DecodeCase<2>(); DecodeCase<25>(); DecodeCase<3>(); DecodeCase<4>(); DecodeCase<5>();
  DecodeCase<6>(); DecodeCase<7>(); DecodeCase<8>(); DecodeCase<35>();
  for (const int K : {3, 6, 7, 8}) GemvCases(K);
  for (const int K : {3, 6, 7, 8}) FrontGemvCases(K);
  PrefillCases<7>();
  PrefillCases<8>();
  MoeCases<5>();
  MoeCases<7>();
  MoeCases<8>();
  MoeCases<kPrefillMoeK6Low>();
  MoeCases<kPrefillMoeK7Half>();
  MoeCases<kPrefillMoeK8Half>();
  MoeBodyPair<3>();
  MoeBodyPair<35>();
  MoeBodyPair<4>();
  // End-to-end MoeFusedKernelWide checks for all 5 new v0.44.25 formats (v2-24GB, v2-16GB, MTP0, Flash-Next sc).
  constexpr int kTestChunk = (kHidden / 16) % kMoeChunk == 0 ? kMoeChunk : 0;
  MoeFusedWideEndToEnd<1, 4, 5, 4, 0, 0>(1);
  MoeFusedWideEndToEnd<4, 4, 5, 4, 4, 0>(3);
  MoeFusedWideEndToEnd<1, 25, 5, 25, 0, 0>(1);
  MoeFusedWideEndToEnd<4, 25, 5, 25, 4, kTestChunk>(3);
  MoeFusedWideEndToEnd<1, 4, 4, 4, 0, 0>(1);
  MoeFusedWideEndToEnd<4, 4, 4, 4, 4, 0>(2);
  MoeFusedWideEndToEnd<1, 3, 8, 5, 0, 0>(1);
  MoeFusedWideEndToEnd<4, 3, 8, 5, 4, kTestChunk>(3);
  MoeFusedWideEndToEnd<1, 35, 8, 5, 0, 0>(1);
  MoeFusedWideEndToEnd<4, 35, 8, 5, 4, kTestChunk>(3);
  MoeFusedWideEndToEnd<8, 35, 8, 5, 4, kTestChunk>(5);
  MoeFusedWideEndToEnd<4, 35, 8, 5, 0, 0>(3, /*mutate_dn=*/true);
  std::printf("packs_wide_test: %d cases, %d failures: %s\n", cases, failures, failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
