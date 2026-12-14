// The extended ablation kernels (ablation_ext_device.h, format crucible.ablate.2) must equal their CPU
// references bit for bit (AblateAttnInWriteRef, AblateMoeWriteRef, AblateWriteStockRef), for every row count,
// row stride and request-mode stock mask. b = 0 must give the stock write. Built with the Qwen4 geometry.
#define QWEN4_MODEL_TARGET 1
#include "../engine/layers/ablation_ext_device.h"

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

std::vector<float> UnitValues(size_t n, unsigned seed) {
  std::vector<float> v = Values(n, 1.f, seed);
  double s = 0;
  for (float f : v) s += double(f) * f;
  for (float& f : v) f = float(f / std::sqrt(s));
  return v;
}

template <class T> T* Device(const std::vector<T>& h) {
  T* d;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

void Same(const std::vector<float>& want, float* dH, const char* what, int R, int ld, uint32_t stock) {
  std::vector<float> got(want.size());
  HIP_OK(hipMemcpy(got.data(), dH, got.size() * sizeof(float), hipMemcpyDeviceToHost));
  if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: %s R=%d ld=%d stock=%x differs from the reference\n", what, R, ld, stock);
    std::exit(1);
  }
}

void CheckAttnIn(int R, int ldh, uint32_t stock, bool zero_b) {
  std::vector<float> ab = UnitValues(kMixerOutWidth, 1);
  const std::vector<float> b = zero_b ? std::vector<float>(kHidden, 0.f) : Values(kHidden, 40.f, 9);
  ab.insert(ab.end(), b.begin(), b.end());
  const int ldx = kMixerOutWidth + (ldh == kWide ? 0 : 64);
  const std::vector<float> xf = Values((size_t)R * ldx, 6.f, 5 + R);
  std::vector<__half> x(xf.size());
  std::vector<float> xw(xf.size());
  for (size_t i = 0; i < xf.size(); ++i) {
    x[i] = __float2half(xf[i]);
    xw[i] = __half2float(x[i]);
  }
  const std::vector<float> y = Values((size_t)R * kHidden, 4.f, 2 + R);
  const std::vector<float> post = Values((size_t)R * kStreams, 3.f, 3 + R);
  std::vector<float> H = Values((size_t)R * ldh, 50.f, 4 + R), want(H), stock_want(H);
  for (int r = 0; r < R; ++r) {
    const float* yr = y.data() + (size_t)r * kHidden;
    const float* pr = post.data() + r * kStreams;
    AblateWriteStockRef(yr, pr, stock_want.data() + (size_t)r * ldh);
    if (r < 32 && (stock >> r & 1u)) AblateWriteStockRef(yr, pr, want.data() + (size_t)r * ldh);
    else AblateAttnInWriteRef(yr, xw.data() + (size_t)r * ldx, ab.data(), ab.data() + kMixerOutWidth, pr,
                              want.data() + (size_t)r * ldh);
  }
  if (zero_b && std::memcmp(want.data(), stock_want.data(), want.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: attn_in reference with b = 0 is not the stock write\n");
    std::exit(1);
  }
  float *dy = Device(y), *dab = Device(ab), *dpost = Device(post), *dH = Device(H);
  __half* dx = Device(x);
  LaunchAblateWriteAttnIn(R, dy, dx, ldx, dab, dpost, dH, ldh, stock);
  HIP_OK(hipGetLastError());
  Same(want, dH, zero_b ? "attn_in identity" : "attn_in", R, ldh, stock);
  for (float* p : {dy, dab, dpost, dH}) HIP_OK(hipFree(p));
  HIP_OK(hipFree(dx));
}

void CheckMoe(int R, int ldh, uint32_t stock, bool shexp, bool zero_b) {
  std::vector<float> ab = UnitValues(kHidden, 11);
  const auto put = [&](const std::vector<float>& v) { ab.insert(ab.end(), v.begin(), v.end()); };
  put(zero_b ? std::vector<float>(kHidden, 0.f) : Values(kHidden, 0.2f, 12));
  put(UnitValues(kHidden, 13));
  put(zero_b ? std::vector<float>(kHidden, 0.f) : Values(kHidden, 30.f, 14));
  const int ldys = kHidden + (ldh == kWide ? 0 : 128);
  const std::vector<float> y = Values((size_t)R * kHidden, 4.f, 2 + R);
  const std::vector<float> ys = Values((size_t)R * ldys, 5.f, 6 + R);
  std::vector<float> wts = Values((size_t)R * kSlots, 1.f, 7 + R);
  const std::vector<float> post = Values((size_t)R * kStreams, 3.f, 3 + R);
  std::vector<float> H = Values((size_t)R * ldh, 50.f, 4 + R), want(H), stock_want(H);
  const float* a_s = shexp ? ab.data() + 2 * kHidden : nullptr;
  const float* b_s = shexp ? ab.data() + 3 * kHidden : nullptr;
  for (int r = 0; r < R; ++r) {
    const float* yr = y.data() + (size_t)r * kHidden;
    const float* pr = post.data() + r * kStreams;
    AblateWriteStockRef(yr, pr, stock_want.data() + (size_t)r * ldh);
    if (r < 32 && (stock >> r & 1u)) AblateWriteStockRef(yr, pr, want.data() + (size_t)r * ldh);
    else AblateMoeWriteRef(yr, ys.data() + (size_t)r * ldys, wts[(size_t)r * kSlots + kTopK], ab.data(),
                           ab.data() + kHidden, a_s, b_s, pr, want.data() + (size_t)r * ldh);
  }
  if (zero_b && std::memcmp(want.data(), stock_want.data(), want.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: moe reference with b = 0 is not the stock write\n");
    std::exit(1);
  }
  float *dy = Device(y), *dys = Device(ys), *dab = Device(ab), *dw = Device(wts), *dpost = Device(post),
        *dH = Device(H);
  LaunchAblateWriteMoe(R, dy, dys, ldys, dab, shexp, dw, dpost, dH, ldh, stock);
  HIP_OK(hipGetLastError());
  Same(want, dH, zero_b ? "moe identity" : (shexp ? "moe+shexp" : "moe routed"), R, ldh, stock);
  for (float* p : {dy, dys, dab, dw, dpost, dH}) HIP_OK(hipFree(p));
}

void CheckAttnInRank2(int R, int ldh, uint32_t stock, bool zero_b) {
  std::vector<float> a_cat = UnitValues(kMixerOutWidth, 31);
  const std::vector<float> a1 = UnitValues(kMixerOutWidth, 32);
  a_cat.insert(a_cat.end(), a1.begin(), a1.end());
  std::vector<float> b_cat = zero_b ? std::vector<float>(2 * kHidden, 0.f) : Values(2 * kHidden, 20.f, 33);
  const std::vector<float> ab = PackAblationPair(a_cat, b_cat, 2, kMixerOutWidth, kHidden);

  const int ldx = kMixerOutWidth + (ldh == kWide ? 0 : 64);
  const std::vector<float> xf = Values((size_t)R * ldx, 6.f, 50 + R);
  std::vector<__half> x(xf.size());
  std::vector<float> xw(xf.size());
  for (size_t i = 0; i < xf.size(); ++i) {
    x[i] = __float2half(xf[i]);
    xw[i] = __half2float(x[i]);
  }
  const std::vector<float> y = Values((size_t)R * kHidden, 4.f, 20 + R);
  const std::vector<float> post = Values((size_t)R * kStreams, 3.f, 30 + R);
  std::vector<float> H = Values((size_t)R * ldh, 50.f, 40 + R), want(H), stock_want(H);
  for (int r = 0; r < R; ++r) {
    const float* yr = y.data() + (size_t)r * kHidden;
    const float* pr = post.data() + r * kStreams;
    AblateWriteStockRef(yr, pr, stock_want.data() + (size_t)r * ldh);
    if (r < 32 && (stock >> r & 1u)) {
      AblateWriteStockRef(yr, pr, want.data() + (size_t)r * ldh);
    } else {
      AblateAttnInWriteRankRef(yr, xw.data() + (size_t)r * ldx, a_cat.data(), b_cat.data(), 2, pr,
                               want.data() + (size_t)r * ldh);
    }
  }
  if (zero_b && std::memcmp(want.data(), stock_want.data(), want.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: rank-2 attn_in reference with b = 0 is not the stock write\n");
    std::exit(1);
  }
  float *dy = Device(y), *dab = Device(ab), *dpost = Device(post), *dH = Device(H);
  __half* dx = Device(x);
  LaunchAblateWriteAttnInRank2(R, dy, dx, ldx, dab, dpost, dH, ldh, stock);
  HIP_OK(hipGetLastError());
  Same(want, dH, zero_b ? "attn_in rank-2 identity" : "attn_in rank-2", R, ldh, stock);
  for (float* p : {dy, dab, dpost, dH}) HIP_OK(hipFree(p));
  HIP_OK(hipFree(dx));
}

void CheckMoeRank2(int R, int ldh, uint32_t stock, int routed_rank, int shexp_rank, bool zero_b) {
  std::vector<float> a_r = UnitValues(kHidden, 41);
  const std::vector<float> a_r1 = UnitValues(kHidden, 42);
  a_r.insert(a_r.end(), a_r1.begin(), a_r1.end());
  std::vector<float> b_r = zero_b ? std::vector<float>(2 * kHidden, 0.f) : Values(2 * kHidden, 0.2f, 43);

  std::vector<float> a_s = UnitValues(kHidden, 44);
  const std::vector<float> a_s1 = UnitValues(kHidden, 45);
  a_s.insert(a_s.end(), a_s1.begin(), a_s1.end());
  std::vector<float> b_s = zero_b ? std::vector<float>(2 * kHidden, 0.f) : Values(2 * kHidden, 15.f, 46);

  std::vector<float> ab = PackAblationPair(a_r, b_r, 2, kHidden, kHidden);
  const std::vector<float> ab_s = PackAblationPair(a_s, b_s, 2, kHidden, kHidden);
  ab.insert(ab.end(), ab_s.begin(), ab_s.end());

  const int ldys = kHidden + (ldh == kWide ? 0 : 128);
  const std::vector<float> y = Values((size_t)R * kHidden, 4.f, 22 + R);
  const std::vector<float> ys = Values((size_t)R * ldys, 5.f, 62 + R);
  std::vector<float> wts = Values((size_t)R * kSlots, 1.f, 72 + R);
  const std::vector<float> post = Values((size_t)R * kStreams, 3.f, 32 + R);
  std::vector<float> H = Values((size_t)R * ldh, 50.f, 42 + R), want(H), stock_want(H);
  for (int r = 0; r < R; ++r) {
    const float* yr = y.data() + (size_t)r * kHidden;
    const float* pr = post.data() + r * kStreams;
    AblateWriteStockRef(yr, pr, stock_want.data() + (size_t)r * ldh);
    if (r < 32 && (stock >> r & 1u)) {
      AblateWriteStockRef(yr, pr, want.data() + (size_t)r * ldh);
    } else {
      AblateMoeWriteRankRef(yr, ys.data() + (size_t)r * ldys, wts[(size_t)r * kSlots + kTopK],
                            routed_rank ? a_r.data() : nullptr, routed_rank ? b_r.data() : nullptr, routed_rank,
                            shexp_rank ? a_s.data() : nullptr, shexp_rank ? b_s.data() : nullptr, shexp_rank,
                            pr, want.data() + (size_t)r * ldh);
    }
  }
  if (zero_b && std::memcmp(want.data(), stock_want.data(), want.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: rank-2 moe reference with b = 0 is not the stock write\n");
    std::exit(1);
  }
  float *dy = Device(y), *dys = Device(ys), *dab = Device(ab), *dw = Device(wts), *dpost = Device(post),
        *dH = Device(H);
  LaunchAblateWriteMoeRank2(R, dy, dys, ldys, dab, routed_rank, shexp_rank, dw, dpost, dH, ldh, stock);
  HIP_OK(hipGetLastError());
  Same(want, dH, zero_b ? "moe rank-2 identity" : "moe rank-2", R, ldh, stock);
  for (float* p : {dy, dys, dab, dw, dpost, dH}) HIP_OK(hipFree(p));
}

// MoeRowsSharedYKernel before the an earlier change format-seam change (v0.42.6 rebase), verbatim: the rebased kernel calls
// LinScaleLane and LinOutLane<true> from engine/exl3/exl3.h and must give the same bits.
__global__ void __launch_bounds__(256) OldMoeRowsSharedYKernel(const LinJob* __restrict__ dn, float* __restrict__ ys,
                                                               int R) {
  constexpr int kCombBlocks = kHidden / 128;
  const int wv = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (wv >= R * kCombBlocks) return;
  const int r = wv / kCombBlocks, blk = wv % kCombBlocks, lane = threadIdx.x & 31;
  const int c0 = blk * 128 + lane * 4;
  const LinJob& d = dn[MoeSharedJob(R, r)];
  const float4 p = *reinterpret_cast<const float4*>(d.partial + (size_t)MoeSharedRow(r) * d.O + c0);
  const float raw[4] = {p.x, p.y, p.z, p.w};
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = 0.f + raw[i];
  Wht128Dpp(v);
#pragma unroll
  for (int i = 0; i < 4; ++i) ys[(size_t)r * kHidden + c0 + i] = v[i] * (kHadNorm * __half2float(d.svh[c0 + i]));
}

std::vector<float> SharedY(bool old_kernel, const LinJob* dn, int R) {
  float* d;
  const size_t n = (size_t)R * kHidden;
  HIP_OK(hipMalloc(&d, n * sizeof(float)));
  HIP_OK(hipMemset(d, 0xff, n * sizeof(float)));
  const int blocks = (R * (kHidden / 128) + 7) / 8;
  if (old_kernel) OldMoeRowsSharedYKernel<<<blocks, 256>>>(dn, d, R);
  else MoeRowsSharedYKernel<<<blocks, 256>>>(dn, d, R);
  HIP_OK(hipGetLastError());
  std::vector<float> h(n);
  HIP_OK(hipMemcpy(h.data(), d, n * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipFree(d));
  return h;
}

// The rebased shared-y kernel against the old body, bit for bit, over 1 and more shared jobs (R > kMaxRows).
void CheckSharedY(int R) {
  const int jobs = MoeSharedJob(R, R - 1) + 1;
  std::vector<LinJob> dn(jobs);
  std::vector<void*> owned;
  for (int u = R * kTopK; u < jobs; ++u) {
    std::vector<float> part = Values((size_t)kMaxRows * kHidden, 8.f, 1000 + u);
    std::vector<__half> svh(kHidden);
    const std::vector<float> sv = Values(kHidden, 4.f, 2000 + u);
    for (int i = 0; i < kHidden; ++i) svh[i] = __float2half(sv[i]);
    float* dp = Device(part);
    __half* ds = Device(svh);
    owned.push_back(dp);
    owned.push_back(ds);
    dn[u].partial = dp;
    dn[u].svh = ds;
    dn[u].O = kHidden;
    dn[u].S = 1;
    dn[u].R = R;
  }
  LinJob* ddn = Device(dn);
  const std::vector<float> want = SharedY(true, ddn, R), got = SharedY(false, ddn, R);
  if (std::memcmp(want.data(), got.data(), want.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: MoeRowsSharedYKernel differs from the pre-#86 body, R=%d\n", R);
    std::exit(1);
  }
  for (float f : want)
    if (!std::isfinite(f)) {
      std::fprintf(stderr, "FAIL: shared y has a value that is not finite (a row was not written), R=%d\n", R);
      std::exit(1);
    }
  // The comparison must see svh: a changed scale must change the output.
  const __half one = __float2half(1.f);
  HIP_OK(hipMemcpy(const_cast<__half*>(dn[R * kTopK].svh), &one, sizeof(__half), hipMemcpyHostToDevice));
  if (!std::memcmp(want.data(), SharedY(false, ddn, R).data(), want.size() * sizeof(float))) {
    std::fprintf(stderr, "FAIL: shared y does not depend on svh, R=%d\n", R);
    std::exit(1);
  }
  HIP_OK(hipFree(ddn));
  for (void* q : owned) HIP_OK(hipFree(q));
}

}  // namespace

int main() {
  for (int R : {1, 7, kMaxRows, kMaxRows + 5, 37}) CheckSharedY(R);
  for (int R : {1, 3, 8, 37}) {
    for (int ldh : {kWide, kWide + 64}) {
      CheckAttnIn(R, ldh, 0, false);
      CheckAttnIn(R, ldh, 0, true);
      CheckAttnInRank2(R, ldh, 0, false);
      CheckAttnInRank2(R, ldh, 0, true);
      for (bool shexp : {true, false}) CheckMoe(R, ldh, 0, shexp, false);
      CheckMoe(R, ldh, 0, true, true);
      CheckMoeRank2(R, ldh, 0, 2, 2, false);
      CheckMoeRank2(R, ldh, 0, 2, 1, false);
      CheckMoeRank2(R, ldh, 0, 2, 0, false);
      CheckMoeRank2(R, ldh, 0, 0, 2, false);
      CheckMoeRank2(R, ldh, 0, 2, 2, true);
    }
  }
  for (int R : {2, 4, 8, 16})
    for (uint32_t stock : {1u, 1u << (R - 1), 0x5555u & ((1u << R) - 1), ((1u << R) - 1) & ~2u}) {
      CheckAttnIn(R, kWide, stock, false);
      CheckAttnInRank2(R, kWide, stock, false);
      CheckMoe(R, kWide, stock, true, false);
      CheckMoeRank2(R, kWide, stock, 2, 2, false);
    }
  std::puts("qwen4_ablation_kernel_test: ok (rank-1 + rank-2 0-ULP + shared y bit-equal)");
}
