// AblateWriteKernel must equal the CPU reference bit for bit, for every row
// count and row stride, so that ablated runs keep row-count exactness.
#include "../engine/layers/ablation_device.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace crucible;

namespace {

std::vector<float> Values(size_t n, float scale, unsigned seed) {
  std::vector<float> v(n);
  uint32_t x = seed * 2654435761u + 1;
  for (float& f : v) {
    x = x * 1664525u + 1013904223u;
    f = scale * (float(x >> 8) / float(1u << 24) - 0.5f);
  }
  return v;
}

template <class T> T* Device(const std::vector<T>& h) {
  T* d;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

// stock: bit r marks a stock row (CRUCIBLE_ABLATE_MODE=request); it must equal AblateWriteStockRef.
void Check(int R, int ldh, uint32_t stock = 0) {
  std::vector<float> a = Values(kHidden, 1.f, 1);
  double n = 0;
  for (float v : a) n += double(v) * v;
  for (float& v : a) v = float(v / std::sqrt(n));
  std::vector<float> ab(a);
  for (float v : a) ab.push_back(2.5f * v);
  const std::vector<float> y = Values((size_t)R * kHidden, 4.f, 2 + R);
  const std::vector<float> post = Values((size_t)R * kStreams, 3.f, 3 + R);
  std::vector<float> H = Values((size_t)R * ldh, 50.f, 4 + R);
  std::vector<float> want(H);
  for (int r = 0; r < R; ++r) {
    if (r < 32 && (stock >> r & 1u))
      AblateWriteStockRef(y.data() + (size_t)r * kHidden, post.data() + r * kStreams, want.data() + (size_t)r * ldh);
    else
      AblateWriteRef(y.data() + (size_t)r * kHidden, ab.data(), ab.data() + kHidden, post.data() + r * kStreams,
                     want.data() + (size_t)r * ldh);
  }
  float *dy = Device(y), *dab = Device(ab), *dpost = Device(post), *dH = Device(H);
  AblateWriteKernel<<<R, kAblateThreads>>>(dy, dab, dpost, dH, ldh, stock);
  HIP_OK(hipGetLastError());
  std::vector<float> got(H.size());
  HIP_OK(hipMemcpy(got.data(), dH, got.size() * sizeof(float), hipMemcpyDeviceToHost));
  if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: R=%d ldh=%d stock=%x differs from the reference\n", R, ldh, stock);
    std::exit(1);
  }
  for (float* p : {dy, dab, dpost, dH}) HIP_OK(hipFree(p));
}

void CheckRank2(int R, int ldh, uint32_t stock = 0, bool zero_b = false) {
  auto unit = [](unsigned seed) {
    std::vector<float> v = Values(kHidden, 1.f, seed);
    double n = 0;
    for (float x : v) n += double(x) * x;
    for (float& x : v) x = float(x / std::sqrt(n));
    return v;
  };
  const std::vector<float> a0 = unit(101), a1 = unit(102);
  const std::vector<float> b0 = zero_b ? std::vector<float>(kHidden, 0.f) : Values(kHidden, 2.5f, 103);
  const std::vector<float> b1 = zero_b ? std::vector<float>(kHidden, 0.f) : Values(kHidden, 1.8f, 104);
  std::vector<float> a_cat(a0);
  a_cat.insert(a_cat.end(), a1.begin(), a1.end());
  std::vector<float> b_cat(b0);
  b_cat.insert(b_cat.end(), b1.begin(), b1.end());
  const std::vector<float> ab = PackAblationPair(a_cat, b_cat, 2, kHidden, kHidden);

  const std::vector<float> y = Values((size_t)R * kHidden, 4.f, 200 + R);
  const std::vector<float> post = Values((size_t)R * kStreams, 3.f, 300 + R);
  std::vector<float> H = Values((size_t)R * ldh, 50.f, 400 + R);
  std::vector<float> want(H), stock_want(H);
  for (int r = 0; r < R; ++r) {
    const float* yr = y.data() + (size_t)r * kHidden;
    const float* pr = post.data() + r * kStreams;
    AblateWriteStockRef(yr, pr, stock_want.data() + (size_t)r * ldh);
    if (r < 32 && (stock >> r & 1u)) {
      AblateWriteStockRef(yr, pr, want.data() + (size_t)r * ldh);
    } else {
      AblateWriteRankRef(yr, a_cat.data(), b_cat.data(), 2, pr, want.data() + (size_t)r * ldh);
      // Verify against independent CPU FP64 linear reference.
      std::vector<double> y_fp64_d(kHidden);
      AblateLinearRefFp64(yr, yr, kHidden, kHidden, a_cat.data(), b_cat.data(), 2, y_fp64_d.data());
      std::vector<float> y_fp64(kHidden);
      for (int i = 0; i < kHidden; ++i) y_fp64[i] = static_cast<float>(y_fp64_d[i]);
      std::vector<float> h_fp64(H.begin() + (size_t)r * ldh, H.begin() + (size_t)(r + 1) * ldh);
      AblateWriteStockRef(y_fp64.data(), pr, h_fp64.data());
      float max_diff = 0.f;
      for (int i = 0; i < kWide; ++i) {
        max_diff = std::max(max_diff, std::fabs(want[(size_t)r * ldh + i] - h_fp64[i]));
      }
      if (!(max_diff < 5e-4f)) {
        std::fprintf(stderr, "FAIL: rank-2 FP64 parity max_diff=%g\n", max_diff);
        std::exit(1);
      }
    }
  }
  if (zero_b && std::memcmp(want.data(), stock_want.data(), want.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: rank-2 b=0 reference is not stock write\n");
    std::exit(1);
  }
  float *dy = Device(y), *dab = Device(ab), *dpost = Device(post), *dH = Device(H);
  LaunchAblateWriteRank2(R, dy, dab, dpost, dH, ldh, stock);
  HIP_OK(hipGetLastError());
  std::vector<float> got(H.size());
  HIP_OK(hipMemcpy(got.data(), dH, got.size() * sizeof(float), hipMemcpyDeviceToHost));
  if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: rank-2 R=%d ldh=%d stock=%x zero_b=%d differs from reference\n", R, ldh, stock, zero_b);
    std::exit(1);
  }
  for (float* p : {dy, dab, dpost, dH}) HIP_OK(hipFree(p));
}

// The fp16 residual stream of a bulk prefill: the same y - dot(y, a) b, added in fp32 to the stored half and stored
// back clamped and rounded to nearest even (Fp16ResidualAdd4).
void CheckFp16(int R, int ldh) {
  std::vector<float> a = Values(kHidden, 1.f, 501);
  double n = 0;
  for (float v : a) n += double(v) * v;
  for (float& v : a) v = float(v / std::sqrt(n));
  std::vector<float> ab(a);
  for (float v : a) ab.push_back(1.5f * v);
  std::vector<float> y = Values((size_t)R * kHidden, 4.f, 502 + R);
  for (int i = 0; i < kHidden; i += 97) y[i] = 7e4f;  // row 0 overflows fp16 in places: the store must clamp
  const std::vector<float> post = Values((size_t)R * kStreams, 3.f, 503 + R), h0 = Values((size_t)R * ldh, 50.f, 504 + R);
  std::vector<uint16_t> H(h0.size());
  for (size_t i = 0; i < H.size(); ++i) { const _Float16 h = (_Float16)h0[i]; std::memcpy(&H[i], &h, 2); }
  std::vector<uint16_t> want(H);
  for (int r = 0; r < R; ++r) {
    const float* yr = y.data() + (size_t)r * kHidden;
    const float c = AblationDotRef(yr, ab.data());
    for (int d = 0; d < kHidden; ++d) {
      const float v = std::fmaf(-c, ab[kHidden + d], yr[d]);
      for (int s = 0; s < kStreams; ++s) {
        uint16_t* w = &want[(size_t)r * ldh + s * kHidden + d];
        _Float16 h;
        std::memcpy(&h, w, 2);
        h = (_Float16)ClampFp16Range(std::fmaf(post[r * kStreams + s], v, (float)h));
        std::memcpy(w, &h, 2);
      }
    }
  }
  float *dy = Device(y), *dab = Device(ab), *dpost = Device(post);
  uint16_t* dH = Device(H);
  LaunchAblateWriteFp16(R, dy, dab, dpost, dH, ldh);
  HIP_OK(hipGetLastError());
  std::vector<uint16_t> got(H.size());
  HIP_OK(hipMemcpy(got.data(), dH, got.size() * 2, hipMemcpyDeviceToHost));
  if (std::memcmp(got.data(), want.data(), got.size() * 2)) {
    size_t bad = 0, first = got.size();
    for (size_t i = 0; i < got.size(); ++i)
      if (got[i] != want[i]) { ++bad; first = std::min(first, i); }
    std::fprintf(stderr, "FAIL: fp16 R=%d ldh=%d: %zu of %zu differ, first %zu: %04x, not %04x\n", R, ldh, bad, got.size(),
                 first, got[first], want[first]);
    std::exit(1);
  }
  for (float* p : {dy, dab, dpost}) HIP_OK(hipFree(p));
  HIP_OK(hipFree(dH));
}

}  // namespace

int main() {
  for (int R : {1, 9, 64, 1000}) {
    CheckFp16(R, kWide);
    CheckFp16(R, kWide + 64);
  }
  for (int R : {1, 3, 8, 37}) {
    Check(R, kWide);
    Check(R, kWide + 64);  // padded prefill stride; the padding must stay unchanged
    CheckRank2(R, kWide, 0, false);
    CheckRank2(R, kWide + 64, 0, false);
    CheckRank2(R, kWide, 0, true);
  }
  // Mixed passes of per-request mode: stock rows first, last, alternating, and all but one.
  for (int R : {2, 4, 8, 16}) {
    Check(R, kWide, 1u);
    Check(R, kWide, 1u << (R - 1));
    Check(R, kWide, 0x5555u & ((1u << R) - 1));
    Check(R, kWide, ((1u << R) - 1) & ~2u);
    CheckRank2(R, kWide, 1u, false);
    CheckRank2(R, kWide, 1u << (R - 1), false);
    CheckRank2(R, kWide, 0x5555u & ((1u << R) - 1), false);
    CheckRank2(R, kWide, ((1u << R) - 1) & ~2u, false);
  }
  std::puts("ablation_kernel_test: ok (rank-1 + rank-2 + rank-1 fp16 0-ULP + FP64 parity)");
}
