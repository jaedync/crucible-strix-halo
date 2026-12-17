// Host emulation of the deepseek_v41 WMMA prefill router (router_wmma.h).
// The kernel scales each FP32 input row by a power of two, splits it into two FP16 values (hi + lo), multiplies
// both by the same FP16 weight fragment with v_wmma_f32_16x16x16_f16 (lo first, C = 0), adds each K step into an
// FP32 VALU accumulator, splits K over four waves and adds the four partials pairwise. This test emulates that
// arithmetic for three models of the undocumented WMMA adder and compares it with a double reference and with the
// FP32 FMA order of Dsv41RouterTileKernel. Usage: test_deepseekv41_router_wmma_host [rows_per_case]
#pragma clang fp contract(off)

#include "../../engine/model/deepseekv41/router_wmma.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace rw = crucible::deepseekv41;

constexpr int kWidth = 5120;
constexpr int kCols = 384;
constexpr int kTopK = 6;
constexpr double kTargetRel = 1e-6;    // max |error| over the logit row max magnitude
constexpr double kRequiredRel = 1e-5;  // a tenth of the 1e-4 ceiling

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

uint32_t Bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

float FromBits(uint32_t u) {
  float f = 0;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// IEEE binary16 with round to nearest even and gradual underflow, as v_cvt_f16_f32 under the default MODE.
uint16_t F16Rne(float f) {
  const uint32_t x = Bits(f);
  const auto sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  const uint32_t ax = x & 0x7fffffffu;
  if (ax > 0x7f800000u) return sign | 0x7e00u;
  if (ax >= 0x477ff000u) return sign | 0x7c00u;  // 65520 and above round to infinity
  if (ax < 0x38800000u) {                         // below 2^-14: binary16 subnormal grid of 2^-24
    const double scaled = static_cast<double>(FromBits(ax)) * 16777216.0;  // exact
    return sign | static_cast<uint16_t>(std::nearbyint(scaled));
  }
  const uint32_t r = ax + 0x0fffu + ((ax >> 13) & 1u);
  return sign | static_cast<uint16_t>((r - 0x38000000u) >> 13);
}

float F16ToF32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t man = h & 0x3ffu;
  if (exp == 0) {
    const float v = static_cast<float>(man) * (1.0f / 16777216.0f);
    return sign ? -v : v;
  }
  if (exp == 31) return FromBits(sign | 0x7f800000u | (man << 13));
  return FromBits(sign | ((exp + 112u) << 23) | (man << 13));
}

float Pow2(int e) { return FromBits(static_cast<uint32_t>(e + 127) << 23); }

struct Split {
  float hi, lo;
};

Split SplitScaled(float xs) {
  const float hi = F16ToF32(F16Rne(xs));
  const float r = xs - hi;
  return {hi, F16ToF32(F16Rne(r))};
}

// ---------------------------------------------------------------------------------------------
// Contract checks for the host-visible helpers.

void TestShapeErrors() {
  Check(rw::RouterWmmaShapeError(64, kWidth, kCols) == nullptr, "shape 64x5120x384 accepted");
  Check(rw::RouterWmmaShapeError(67, kWidth, kCols) == nullptr, "shape 67x5120x384 accepted");
  Check(rw::RouterWmmaShapeError(4096, kWidth, kCols) == nullptr, "shape 4096x5120x384 accepted");
  Check(rw::RouterWmmaShapeError(1, 64, 16) == nullptr, "shape 1x64x16 accepted");
  Check(rw::RouterWmmaShapeError(5, 64, 400) == nullptr, "cols not a multiple of the 96-column tile accepted");
  Check(rw::RouterWmmaShapeError(0, kWidth, kCols) != nullptr, "rows 0 rejected");
  Check(rw::RouterWmmaShapeError(-3, kWidth, kCols) != nullptr, "negative rows rejected");
  Check(rw::RouterWmmaShapeError(64, 5120 + 16, kCols) != nullptr, "width % 64 != 0 rejected (four K quarters)");
  Check(rw::RouterWmmaShapeError(64, 0, kCols) != nullptr, "width 0 rejected");
  Check(rw::RouterWmmaShapeError(64, -64, kCols) != nullptr, "negative width rejected");
  Check(rw::RouterWmmaShapeError(64, kWidth, 392) != nullptr, "cols % 16 != 0 rejected");
  Check(rw::RouterWmmaShapeError(64, kWidth, 0) != nullptr, "cols 0 rejected");
  // Buffer descriptors hold 31-bit byte counts, and the padded tiles must stay addressable.
  Check(rw::RouterWmmaShapeError(104832, kWidth, kCols) == nullptr, "x bytes just under 2^31 accepted");
  Check(rw::RouterWmmaShapeError(104833, kWidth, kCols) != nullptr, "padded x bytes over 2^31 rejected");
  Check(rw::RouterWmmaShapeError(64, kWidth, 1 << 20) != nullptr, "weight bytes over 2^31 rejected");
  Check(rw::RouterWmmaShapeError(1 << 30, 1 << 30, 16) != nullptr, "products that overflow int rejected");
}

// Every finite peak maps to a scale that keeps peak * 2^e inside binary16 and away from its subnormals.
void TestScaleExponent() {
  const int s = rw::kRouterWmmaPrescaleExp;
  const float limit = rw::kRouterWmmaHalfMax / static_cast<float>(1 << s);
  Check(rw::RouterWmmaScaleExponent(0.0f) == s, "peak 0 keeps the prescale");
  Check(rw::RouterWmmaScaleExponent(std::numeric_limits<float>::quiet_NaN()) == s, "NaN peak keeps the prescale");
  Check(rw::RouterWmmaScaleExponent(std::numeric_limits<float>::infinity()) == s, "inf peak keeps the prescale");
  Check(rw::RouterWmmaScaleExponent(1.0f) == s, "typical peak keeps the prescale");
  Check(rw::RouterWmmaScaleExponent(limit) == s, "peak at the prescale limit keeps it");
  Check(rw::RouterWmmaScaleExponent(std::nextafter(limit, 1e9f)) != s, "peak above the prescale limit rescales");
  Check(rw::RouterWmmaScaleExponent(rw::kRouterWmmaMinPeak) == s, "peak 2^-4 keeps the prescale");
  Check(rw::RouterWmmaScaleExponent(std::nextafter(rw::kRouterWmmaMinPeak, 0.0f)) != s, "peak below 2^-4 rescales");
  Check(rw::RouterWmmaScaleExponent(std::numeric_limits<float>::max()) == -113, "FLT_MAX peak scales by 2^-113");
  Check(rw::RouterWmmaScaleExponent(std::numeric_limits<float>::denorm_min()) == 126, "tiny peak clamps at 2^126");
  std::mt19937_64 rng(0x5ca1e0001ull);
  std::uniform_int_distribution<uint32_t> bits(1u, 0x7f7fffffu);
  int bad = 0;
  for (int i = 0; i < 2000000; ++i) {
    const float peak = FromBits(bits(rng));
    const int e = rw::RouterWmmaScaleExponent(peak);
    const double scaled = std::ldexp(static_cast<double>(peak), e);
    const bool keep = e == s;
    bool ok = e >= -126 && e <= 126 && scaled <= rw::kRouterWmmaHalfMax;
    if (keep) ok = ok && peak >= rw::kRouterWmmaMinPeak && peak <= limit;
    // A rescale puts the peak in [2^14, 2^15) unless the exponent clamps at 126.
    if (!keep && e < 126) ok = ok && scaled >= 16384.0 && scaled < 32768.0;
    bad += ok ? 0 : 1;
  }
  Check(bad == 0, "scale exponent property over 2e6 random finite peaks (" + std::to_string(bad) + " bad)");
}

// |x' - hi - lo| <= 2^-22 |x'| + 2^-25 for every finite |x'| <= 65504 (the kernel never splits a larger value).
void TestSplitBound() {
  std::mt19937_64 rng(0x5b1170002ull);
  std::uniform_int_distribution<uint32_t> bits(0u, 0x477fe000u);
  int bad = 0, inexact = 0;
  double worst = 0.0;
  auto probe = [&](float xs) {
    for (float v : {xs, -xs}) {
      const Split sp = SplitScaled(v);
      // The residual subtraction must be exact.
      if (static_cast<double>(v) - sp.hi != static_cast<double>(v - sp.hi)) ++inexact;
      const double err = std::fabs(static_cast<double>(v) - sp.hi - static_cast<double>(sp.lo));
      const double bound = rw::RouterWmmaSplitErrorBound(std::fabs(static_cast<double>(v)));
      if (!(err <= bound)) ++bad;
      if (bound > 0) worst = std::max(worst, err / bound);
    }
  };
  for (int i = 0; i < 4000000; ++i) probe(FromBits(bits(rng)));
  for (uint32_t b = 0; b < 4096; ++b) probe(FromBits(b));                     // FP32 subnormals
  for (uint32_t b = 0x387ff000u; b < 0x38801000u; ++b) probe(FromBits(b));   // binary16 normal edge
  for (uint32_t b = 0x477fd000u; b <= 0x477fe000u; ++b) probe(FromBits(b));  // up to 65504
  for (uint32_t b = 0x33000000u; b < 0x33001000u; ++b) probe(FromBits(b));   // half of 2^-24
  Check(inexact == 0, "split residual x' - hi is exact in FP32 (" + std::to_string(inexact) + " inexact)");
  Check(bad == 0, "split error bound holds (" + std::to_string(bad) + " violations)");
  std::printf("split: worst error / bound = %.3f over 4.0e6 random and 16k edge values\n", worst);
}

// ---------------------------------------------------------------------------------------------
// Router emulation.

struct RowSplit {
  int exponent = 0;
  std::vector<float> hi, lo;
};

RowSplit SplitRow(const float* x, int width) {
  float peak = 0.0f;
  for (int k = 0; k < width; ++k) peak = std::fmax(peak, std::fabs(x[k]));
  RowSplit rs;
  rs.exponent = rw::RouterWmmaScaleExponent(peak);
  const float scale = Pow2(rs.exponent);
  rs.hi.resize(width);
  rs.lo.resize(width);
  for (int k = 0; k < width; ++k) {
    const Split sp = SplitScaled(x[k] * scale);
    rs.hi[k] = sp.hi;
    rs.lo[k] = sp.lo;
  }
  return rs;
}

// Models of the WMMA adder. Products of two binary16 values are exact in FP32 in every model.
// kSeq: adds the 16 products to C one at a time, each rounded to nearest even.
// kFused: one rounding per instruction. kTrunc: one at a time, each truncated toward zero (worst plausible).
enum Model { kSeq = 0, kFused = 1, kTrunc = 2, kModels = 3 };
constexpr const char* kModelName[kModels] = {"S", "F", "Z"};

float AddTrunc(float a, float b) {
  const double d = static_cast<double>(a) + b;
  float f = static_cast<float>(d);
  if (std::fabs(static_cast<double>(f)) > std::fabs(d)) f = std::nextafter(f, 0.0f);
  return f;
}

float WmmaStep(Model m, float c, const float* a, const float* w) {
  if (m == kFused) {
    double sum = c;
    for (int k = 0; k < 16; ++k) sum += static_cast<double>(a[k] * w[k]);
    return static_cast<float>(sum);
  }
  for (int k = 0; k < 16; ++k) c = (m == kSeq) ? c + a[k] * w[k] : AddTrunc(c, a[k] * w[k]);
  return c;
}

// One logit: wave q owns K quarter q. Per K step d = wmma(hi, w, wmma(lo, w, 0)); acc += d in the VALU.
float EmulateWmmaDot(Model m, const RowSplit& rs, const float* w, int width) {
  const int quarter = width / rw::kRouterWmmaKSplit;
  std::array<float, rw::kRouterWmmaKSplit> part{};
  for (int q = 0; q < rw::kRouterWmmaKSplit; ++q) {
    float acc = 0.0f;
    for (int k0 = q * quarter; k0 < (q + 1) * quarter; k0 += 16) {
      float d = WmmaStep(m, 0.0f, rs.lo.data() + k0, w + k0);
      d = WmmaStep(m, d, rs.hi.data() + k0, w + k0);
      acc = acc + d;
    }
    part[q] = acc;
  }
  static_assert(rw::kRouterWmmaKSplit == 4, "pairwise combine below assumes four quarters");
  return ((part[0] + part[1]) + (part[2] + part[3])) * Pow2(-rs.exponent);
}

// Dsv41RouterTileKernel: lane l owns columns 8l + 256j, eight sequential FMAs per step, then an XOR butterfly.
float EmulateFp32Tile(const float* x, const float* w, int width) {
  std::array<float, 32> lane{};
  for (int l = 0; l < 32; ++l) {
    float acc = 0.0f;
    for (int i = 8 * l; i < width; i += 256)
      for (int e = 0; e < 8; ++e) acc = std::fma(x[i + e], w[i + e], acc);
    lane[l] = acc;
  }
  for (int off = 16; off > 0; off >>= 1) {
    std::array<float, 32> next{};
    for (int l = 0; l < 32; ++l) next[l] = lane[l] + lane[l ^ off];
    lane = next;
  }
  return lane[0];
}

struct RowResult {
  double rowmax = 0;
  std::array<double, kModels> err_ref{}, err_fp32{};  // absolute, max over columns
  double err_fp32_ref = 0;
  double bound_ratio = 0;  // max over columns and models of |emulated - ref| / analytic bound
  double fp32_bound_ratio = 0;
  int exponent = 0;
  bool all_zero_ok = true;
  std::array<bool, kModels> topk_equal{};
  double topk_gap = 0;  // reference gap between rank 6 and rank 7
};

std::array<int, kTopK> TopK(const std::vector<double>& v) {
  std::vector<int> idx(v.size());
  for (size_t i = 0; i < v.size(); ++i) idx[i] = static_cast<int>(i);
  std::partial_sort(idx.begin(), idx.begin() + kTopK, idx.end(),
                    [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
  std::array<int, kTopK> out{};
  std::copy(idx.begin(), idx.begin() + kTopK, out.begin());
  std::sort(out.begin(), out.end());
  return out;
}

double Gamma(int n) {
  const double nu = n * std::ldexp(1.0, -24);
  return nu / (1.0 - nu);
}

RowResult EvaluateRow(const float* x, const std::vector<float>& w, int width, int cols) {
  RowResult rr;
  const RowSplit rs = SplitRow(x, width);
  rr.exponent = rs.exponent;
  const double inv = std::ldexp(1.0, -rs.exponent);
  const double gamma_wmma = Gamma(rw::RouterWmmaRoundingUnits(width));
  const double gamma_fp32 = Gamma(width / 32 + 5);
  std::vector<double> ref(cols), v32(cols);
  std::array<std::vector<double>, kModels> vm;
  for (auto& v : vm) v.resize(cols);
  for (int c = 0; c < cols; ++c) {
    const float* wc = w.data() + static_cast<size_t>(c) * width;
    double sum = 0, split_term = 0, acc_term = 0, abs_xw = 0;
    for (int k = 0; k < width; ++k) {
      sum += static_cast<double>(x[k]) * wc[k];
      const double aw = std::fabs(static_cast<double>(wc[k]));
      const double xs = std::fabs(std::ldexp(static_cast<double>(x[k]), rs.exponent));
      // The FP32 multiply x * 2^e can underflow: at most 2^-150 per element in scaled units.
      split_term += aw * (rw::RouterWmmaSplitErrorBound(xs) + std::ldexp(1.0, -150));
      acc_term += aw * (std::fabs(static_cast<double>(rs.hi[k])) + std::fabs(static_cast<double>(rs.lo[k])));
      abs_xw += aw * std::fabs(static_cast<double>(x[k]));
    }
    const double bound = inv * (split_term + gamma_wmma * acc_term) + std::fabs(sum) * 1e-14;
    ref[c] = sum;
    v32[c] = EmulateFp32Tile(x, wc, width);
    rr.rowmax = std::max(rr.rowmax, std::fabs(sum));
    rr.err_fp32_ref = std::max(rr.err_fp32_ref, std::fabs(v32[c] - sum));
    rr.fp32_bound_ratio =
        std::max(rr.fp32_bound_ratio, std::fabs(v32[c] - sum) / (gamma_fp32 * abs_xw + std::fabs(sum) * 1e-14));
    for (int m = 0; m < kModels; ++m) {
      vm[m][c] = EmulateWmmaDot(static_cast<Model>(m), rs, wc, width);
      const double e = std::fabs(vm[m][c] - sum);
      rr.err_ref[m] = std::max(rr.err_ref[m], e);
      rr.err_fp32[m] = std::max(rr.err_fp32[m], std::fabs(vm[m][c] - v32[c]));
      rr.bound_ratio = std::max(rr.bound_ratio, e / bound);
      if (abs_xw == 0.0) rr.all_zero_ok = rr.all_zero_ok && vm[m][c] == 0.0;
    }
  }
  const auto t_32 = TopK(v32);
  for (int m = 0; m < kModels; ++m) rr.topk_equal[m] = TopK(vm[m]) == t_32;
  std::vector<double> sorted = ref;
  std::sort(sorted.begin(), sorted.end(), std::greater<double>());
  rr.topk_gap = sorted[kTopK - 1] - sorted[kTopK];
  return rr;
}

enum class Kind { kGauss, kHeavy, kOutlier, kOverflow, kTiny, kRowMix };

struct Case {
  const char* name;
  Kind kind;
  uint64_t seed;
  bool realistic;  // RMS-normalized like sub_in: one pass at the prescale is expected
};

void RmsNormalize(float* x, int width, const std::vector<float>& gamma) {
  double ss = 0;
  for (int k = 0; k < width; ++k) ss += static_cast<double>(x[k]) * x[k];
  const double inv = 1.0 / std::sqrt(ss / width + 1e-6);
  for (int k = 0; k < width; ++k) x[k] = static_cast<float>(x[k] * inv) * gamma[k];
}

constexpr std::array<int, 6> kOutlierChannels = {7, 300, 1111, 2048, 3333, 5000};

void FillRow(Kind kind, std::mt19937_64& rng, const std::vector<float>& gamma, float* x, int width, int row) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::chi_squared_distribution<float> chi(3.0f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  switch (kind) {
    case Kind::kGauss:
      for (int k = 0; k < width; ++k) x[k] = normal(rng);
      RmsNormalize(x, width, gamma);
      return;
    case Kind::kHeavy:  // Student t with 3 degrees of freedom
      for (int k = 0; k < width; ++k) x[k] = normal(rng) / std::sqrt(std::max(chi(rng), 1e-6f) / 3.0f);
      RmsNormalize(x, width, gamma);
      return;
    case Kind::kOutlier:  // massive activations in a few channels, with large gamma there
      for (int k = 0; k < width; ++k) x[k] = normal(rng);
      for (int c : kOutlierChannels) x[c] *= 80.0f;
      RmsNormalize(x, width, gamma);
      for (int c : kOutlierChannels) x[c] *= 6.0f;
      return;
    case Kind::kOverflow: {  // peaks above the prescale limit and above binary16 max
      for (int k = 0; k < width; ++k) x[k] = normal(rng);
      const float big = (row % 2 == 0) ? 3000.0f : 2.5e5f;
      for (int c : kOutlierChannels) x[c] = (unit(rng) < 0.5f ? -big : big) * (0.5f + unit(rng));
      return;
    }
    case Kind::kTiny:  // magnitudes from 2^-30 to 2^-12 straddle the binary16 subnormal range
      for (int k = 0; k < width; ++k) {
        const float mag = std::ldexp(1.0f, -12 - static_cast<int>(unit(rng) * 18.0f)) * (1.0f + unit(rng));
        x[k] = (unit(rng) < 0.1f) ? 0.0f : (unit(rng) < 0.5f ? -mag : mag);
      }
      return;
    case Kind::kRowMix: {  // one 32-row tile mixes kinds: per-row scales keep the rows independent
      const Kind kinds[4] = {Kind::kGauss, Kind::kTiny, Kind::kOverflow, Kind::kHeavy};
      if (row % 8 == 7) {
        std::fill(x, x + width, 0.0f);
        return;
      }
      FillRow(kinds[row % 4], rng, gamma, x, width, row);
      return;
    }
  }
}

struct Summary {
  std::array<double, kModels> ref{}, fp32{};
  std::array<int, kModels> topk{};
  double fp32_ref = 0, bound = 0, fp32_bound = 0;
  int rows = 0, nonzero = 0, rescaled = 0, ties_bad = 0, zero_bad = 0;
};

Summary RunCase(const Case& cs, int rows, const std::vector<float>& w, const std::vector<float>& gamma) {
  std::vector<float> x(static_cast<size_t>(rows) * kWidth);
  std::mt19937_64 rng(cs.seed);
  for (int r = 0; r < rows; ++r) FillRow(cs.kind, rng, gamma, x.data() + static_cast<size_t>(r) * kWidth, kWidth, r);
  std::vector<RowResult> res(rows);
  const unsigned threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (int r = static_cast<int>(t); r < rows; r += static_cast<int>(threads))
        res[r] = EvaluateRow(x.data() + static_cast<size_t>(r) * kWidth, w, kWidth, kCols);
    });
  }
  for (auto& th : pool) th.join();
  Summary s;
  for (const RowResult& rr : res) {
    ++s.rows;
    s.zero_bad += rr.all_zero_ok ? 0 : 1;
    s.bound = std::max(s.bound, rr.bound_ratio);
    s.fp32_bound = std::max(s.fp32_bound, rr.fp32_bound_ratio);
    if (rr.rowmax == 0.0) continue;  // zero rows: exact zeros checked above
    ++s.nonzero;
    s.rescaled += rr.exponent != rw::kRouterWmmaPrescaleExp ? 1 : 0;
    s.fp32_ref = std::max(s.fp32_ref, rr.err_fp32_ref / rr.rowmax);
    double worst_ref = 0;
    bool all_equal = true;
    for (int m = 0; m < kModels; ++m) {
      s.ref[m] = std::max(s.ref[m], rr.err_ref[m] / rr.rowmax);
      s.fp32[m] = std::max(s.fp32[m], rr.err_fp32[m] / rr.rowmax);
      s.topk[m] += rr.topk_equal[m] ? 1 : 0;
      worst_ref = std::max(worst_ref, rr.err_ref[m]);
      all_equal = all_equal && rr.topk_equal[m];
    }
    // A top-6 disagreement is legal only for a near tie inside the combined error of both paths.
    if (!all_equal && rr.topk_gap > 2.0 * (worst_ref + rr.err_fp32_ref)) ++s.ties_bad;
  }
  return s;
}

std::vector<float> MakeWeights() {
  std::mt19937_64 wrng(0x3e7a0003ull);
  std::normal_distribution<float> wn(0.0f, 0.03f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  std::vector<float> w(static_cast<size_t>(kCols) * kWidth);
  for (size_t i = 0; i < w.size(); ++i) {
    float v = wn(wrng);
    if (i % 997 == 0) v = std::ldexp(1.0f, -20) * (unit(wrng) - 0.5f);  // a few binary16 subnormal weights
    w[i] = F16ToF32(F16Rne(v));
  }
  return w;
}

void TestRouterCases(int rows) {
  const std::vector<float> w = MakeWeights();
  std::mt19937_64 grng(0x9a33a004ull);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  std::vector<float> gamma(kWidth);
  for (float& g : gamma) g = 0.5f + unit(grng);

  const Case cases[] = {
      {"gauss", Kind::kGauss, 0x6a055001ull, true},     {"heavy_t3", Kind::kHeavy, 0x6a055002ull, true},
      {"outlier", Kind::kOutlier, 0x6a055003ull, true}, {"overflow", Kind::kOverflow, 0x6a055004ull, false},
      {"tiny", Kind::kTiny, 0x6a055005ull, false},      {"row_mix", Kind::kRowMix, 0x6a055006ull, false},
  };
  std::printf("max |error| / row max per case; models S (sequential RNE), F (fused), Z (truncating) WMMA adder\n");
  std::printf("%-9s %5s %4s | %-27s | %-9s | %-27s | %-6s %-6s | top6 = FP32 tile (S F Z)\n", "case", "rows", "resc",
              "WMMA vs exact (S F Z)", "FP32-exact", "WMMA vs FP32 tile (S F Z)", "bound", "fp32bd");
  std::array<int, kModels> total_topk{};
  int total_rows = 0;
  for (const Case& cs : cases) {
    const Summary s = RunCase(cs, rows, w, gamma);
    std::printf("%-9s %5d %4d | %.2e %.2e %.2e | %.2e | %.2e %.2e %.2e | %.4f %.4f | %d %d %d of %d\n", cs.name,
                s.rows, s.rescaled, s.ref[0], s.ref[1], s.ref[2], s.fp32_ref, s.fp32[0], s.fp32[1], s.fp32[2],
                s.bound, s.fp32_bound, s.topk[0], s.topk[1], s.topk[2], s.nonzero);
    total_rows += s.nonzero;
    for (int m = 0; m < kModels; ++m) total_topk[m] += s.topk[m];
    const std::string tag = std::string(cs.name) + ": ";
    Check(s.bound <= 1.0, tag + "analytic error bound holds for every logit (all adder models)");
    Check(s.fp32_bound <= 1.0, tag + "FP32 tile path inside its own analytic bound");
    Check(s.zero_bad == 0, tag + "zero rows give exact zero logits");
    Check(s.ties_bad == 0, tag + "every top-6 disagreement is a near tie inside the combined error");
    for (int m = 0; m < kModels; ++m) {
      const std::string mt = tag + "model " + kModelName[m] + ": ";
      // A truncating adder has twice the rounding error of RNE (2u vs u), so allow 2x target on outlier rows.
      const double ref_lim = (m == kTrunc) ? 2.0 * kTargetRel : kTargetRel;
      Check(s.ref[m] <= ref_lim, mt + "max |WMMA - exact| / row max inside target");
      // The FP32 tile path has its own error; the WMMA path may add at most the model target on top of it.
      Check(s.fp32[m] <= ref_lim + s.fp32_ref, mt + "max |WMMA - FP32 tile| / row max <= target + FP32 error");
      Check(s.fp32[m] <= kRequiredRel, mt + "max |WMMA - FP32 tile| / row max <= 1e-5");
    }
    if (cs.kind == Kind::kOverflow || cs.kind == Kind::kTiny) Check(s.rescaled == s.rows, tag + "every row rescales");
    if (cs.realistic) Check(s.rescaled == 0, tag + "RMS-normalized rows keep the prescale (one pass)");
  }
  for (int m = 0; m < kModels; ++m) {
    std::printf("top-6 expert set equal to the FP32 tile path, model %s: %d of %d rows (%.3f%%)\n", kModelName[m],
                total_topk[m], total_rows, 100.0 * total_topk[m] / total_rows);
  }
}

}  // namespace

int main(int argc, char** argv) {
  int rows = 128;
  if (argc > 1) {
    char* end = nullptr;
    const long v = std::strtol(argv[1], &end, 10);
    if (end == argv[1] || *end != '\0' || v < 8 || v > 65536) {
      std::fprintf(stderr, "usage: %s [rows_per_case in 8..65536]\n", argv[0]);
      return 2;
    }
    rows = static_cast<int>(v);
  }
  TestShapeErrors();
  TestScaleExponent();
  // 32 WMMA-internal roundings count twice (a truncating adder errs by up to 2u), then 80 VALU adds per quarter
  // and 2 pairwise combine adds.
  Check(rw::RouterWmmaRoundingUnits(kWidth) == 2 * 32 + kWidth / 64 + 2, "rounding units 146 at width 5120");
  TestSplitBound();
  TestRouterCases(rows);
  if (g_failures) {
    std::printf("router_wmma host test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("router_wmma host test: all checks pass\n");
  return 0;
}
