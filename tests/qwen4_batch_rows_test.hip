// Row invariance of the Qwen4 native FP8/BF16 decode kernels (see docs/QWEN4.md#batch-exactness). For R = 1..16,
// row r of an R-row launch must equal the 1-row launch of row r,
// bitwise. Batch decode (gen --batch-list, batched serve) packs B streams into one R = B pass, and a packed verify
// pass of the batched server reaches kPackedRows = 16 rows; single-stream decode runs R = 1. Exit 0 and a last line "qwen4_batch_rows_test: PASS" when every check holds.
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif
#include "../engine/layers/hc_int8.h"
#include "../engine/layers/hc_wmma.h"
#include "../engine/layers/prefill_hc.h"
#include "../engine/layers/qwen4_kernels.h"
#include "../engine/layers/ops.h"
#include "../engine/runtime/batch_spec_contract.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace crucible;
using namespace crucible::qwen4;

namespace {

#define CK(call)                                                                       \
  do {                                                                                 \
    const hipError_t e_ = (call);                                                      \
    if (e_ != hipSuccess) {                                                            \
      std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

constexpr int kRows = kPackedRows;
int g_fails = 0;

__device__ __forceinline__ uint32_t Hash(uint32_t seed, uint32_t i) {
  uint32_t x = seed * 0x9E3779B9u ^ (i * 0x85EBCA6Bu + 0x6B43A9B5u);
  x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
  return x;
}
__device__ __forceinline__ float Uniform(uint32_t seed, uint32_t i) {  // [-1, 1)
  return (float)(Hash(seed, i) >> 8) * (2.f / 16777216.f) - 1.f;
}
// kind 0: bf16 bits (uint16); 1: fp16-valued f32 (RoundH, as x_ from the HC read); 2: __half; 3: E4M3FN codes, no
// NaN; 4: plain f32; 5: positive f32 in [0.5, 1.5) * scale.
__global__ void FillKernel(void* p, size_t n, int kind, uint32_t seed, float scale) {
  for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) {
    const float u = Uniform(seed, (uint32_t)i) * scale;
    if (kind == 0) static_cast<uint16_t*>(p)[i] = (uint16_t)(__float_as_uint(u) >> 16);
    else if (kind == 1) static_cast<float*>(p)[i] = __half2float(__float2half(u));
    else if (kind == 2) static_cast<__half*>(p)[i] = __float2half(u);
    else if (kind == 3) {
      uint8_t b = (uint8_t)(Hash(seed, (uint32_t)i) & 0xffu);
      if ((b & 0x7fu) == 0x7fu) b ^= 1u;
      static_cast<uint8_t*>(p)[i] = b;
    } else if (kind == 4) static_cast<float*>(p)[i] = u;
    else static_cast<float*>(p)[i] = scale * (1.f + 0.5f * Uniform(seed, (uint32_t)i));
  }
}

template <class T> struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) { CK(hipMalloc(&p, n * sizeof(T))); CK(hipMemset(p, 0, n * sizeof(T))); }
  ~Dev() { (void)hipFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  void Fill(int kind, uint32_t seed, float scale) {
    FillKernel<<<1024, 256>>>(p, n, kind, seed, scale);
    CK(hipGetLastError());
  }
  std::vector<T> Get() const {
    std::vector<T> v(n);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
  void Set(const std::vector<T>& v) { CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); }
};

void Expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fails;
}

// Runs launch(R, r0) on rows [r0, r0 + R) and compares row r of every R-row launch with the 1-row launch of row r.
// out: the output buffer, "width" floats per row at row stride ld. reset() restores the output before each launch.
void CheckRows(const std::string& name, Dev<float>& out, int ld, int width, const std::function<void()>& reset,
               const std::function<void(int, int)>& launch) {
  std::vector<std::vector<float>> single(kRows);
  for (int r = 0; r < kRows; ++r) {
    reset();
    launch(1, r);
    const auto v = out.Get();
    single[r].assign(v.begin() + (size_t)r * ld, v.begin() + (size_t)r * ld + width);
  }
  std::string bad;
  for (int R = 1; R <= kRows; ++R) {
    reset();
    launch(R, 0);
    const auto v = out.Get();
    int rows_bad = 0;
    for (int r = 0; r < R; ++r)
      if (std::memcmp(v.data() + (size_t)r * ld, single[r].data(), sizeof(float) * width) != 0) ++rows_bad;
    if (rows_bad) bad += " R=" + std::to_string(R) + "(" + std::to_string(rows_bad) + " rows)";
  }
  Expect(bad.empty(), name + (bad.empty() ? ": every row of R = 1..16 equals its 1-row launch" : ": differs at" + bad));
}

void MtpStackCase() {
  Dev<uint16_t> embed(kHidden);
  Dev<int> tok(kRows);
  Dev<float> stacks(kRows * kWide), ne(kHidden), nh(kWide);
  Dev<float> e(kRows * kHidden), n(kRows * kWide);
  embed.Fill(0, 71, 1.f);
  stacks.Fill(4, 72, 1.f);
  ne.Fill(5, 73, 1.f);
  nh.Fill(5, 74, 1.f);
  MtpPrepKernel<<<kRows, 1024>>>(embed.p, tok.p, static_cast<const float*>(stacks.p), ne.p, nh.p, e.p, n.p);
  const auto ref = n.Get();
  MtpStackRows rows{};
  for (int r = 0; r < kRows; ++r) rows.Bind(r, stacks.p + (kRows - 1 - r) * kWide, 1);
  MtpPrepKernel<<<kRows, 1024>>>(embed.p, tok.p, rows, ne.p, nh.p, e.p, n.p);
  const auto got = n.Get();
  bool same = true;
  for (int r = 0; r < kRows; ++r)
    same &= std::memcmp(got.data() + r * kWide, ref.data() + (kRows - 1 - r) * kWide, sizeof(float) * kWide) == 0;
  Expect(same, "MTP indirect stack rows equal contiguous rows in reverse order");
}

void OprojCases() {
  // GDN and QSA output projection: BF16 [2048][4096], __half input, HC residual into H (the decode default).
  constexpr int O = kHidden, I = kMixerOutWidth;
  Dev<uint16_t> W((size_t)O * I);
  Dev<__half> x((size_t)kRows * I);
  Dev<float> post((size_t)kRows * kStreams), H((size_t)kRows * kWide), H0((size_t)kRows * kWide), y((size_t)kRows * O);
  W.Fill(0, 11, 0.05f); x.Fill(2, 12, 1.f); post.Fill(5, 13, 1.f); H0.Fill(4, 14, 2.f);
  CheckRows("Bf16Linear o-proj residual (O=2048, I=4096, half x)", H, kWide, kWide,
            [&] { CK(hipMemcpy(H.p, H0.p, H.n * sizeof(float), hipMemcpyDeviceToDevice)); },
            [&](int R, int r0) {
              LaunchBf16Linear(W.p, O, I, x.p + (size_t)r0 * I, I, H.p + (size_t)r0 * kWide, kWide,
                               post.p + (size_t)r0 * kStreams, R, true, true);
            });
  CheckRows("Bf16Linear o-proj store (ablation path)", y, O, O, [&] { CK(hipMemset(y.p, 0, y.n * sizeof(float))); },
            [&](int R, int r0) {
              LaunchBf16Linear(W.p, O, I, x.p + (size_t)r0 * I, I, y.p + (size_t)r0 * O, O, nullptr, R, true, false);
            });
}

void ProjCases() {
  Dev<float> x((size_t)kRows * kHidden);
  x.Fill(1, 21, 1.f);
  {
    Dev<uint16_t> W0((size_t)kGdnQkvWidth * kHidden), W1((size_t)kGdnValueWidth * kHidden);
    W0.Fill(0, 22, 0.05f); W1.Fill(0, 23, 0.05f);
    Dev<float> y0((size_t)kRows * kGdnQkvWidth), y1((size_t)kRows * kGdnValueWidth);
    auto launch = [&](int R, int r0) {
      LaunchBf16FusedProj2(W0.p, kGdnQkvWidth, y0.p + (size_t)r0 * kGdnQkvWidth, W1.p, kGdnValueWidth,
                           y1.p + (size_t)r0 * kGdnValueWidth, x.p + (size_t)r0 * kHidden, kHidden, R);
    };
    auto reset = [&] { CK(hipMemset(y0.p, 0, y0.n * 4)); CK(hipMemset(y1.p, 0, y1.n * 4)); };
    CheckRows("Bf16FusedProj2 GDN qkv", y0, kGdnQkvWidth, kGdnQkvWidth, reset, launch);
    CheckRows("Bf16FusedProj2 GDN z", y1, kGdnValueWidth, kGdnValueWidth, reset, launch);
  }
  {
    Dev<uint16_t> Wq((size_t)kQsaQWidth * kHidden), Wk((size_t)kQsaKvWidth * kHidden), Wv((size_t)kQsaKvWidth * kHidden),
        Wi((size_t)kQsaIdxWidth * kHidden);
    Wq.Fill(0, 24, 0.05f); Wk.Fill(0, 25, 0.05f); Wv.Fill(0, 26, 0.05f); Wi.Fill(0, 27, 0.05f);
    Dev<float> q((size_t)kRows * kQsaQWidth), k((size_t)kRows * kQsaKvWidth), v((size_t)kRows * kQsaKvWidth),
        idx((size_t)kRows * kQsaIdxWidth);
    auto launch = [&](int R, int r0) {
      LaunchBf16FusedProj4(Wq.p, kQsaQWidth, q.p + (size_t)r0 * kQsaQWidth, Wk.p, kQsaKvWidth,
                           k.p + (size_t)r0 * kQsaKvWidth, Wv.p, kQsaKvWidth, v.p + (size_t)r0 * kQsaKvWidth, Wi.p,
                           kQsaIdxWidth, idx.p + (size_t)r0 * kQsaIdxWidth, x.p + (size_t)r0 * kHidden, kHidden, R);
    };
    auto reset = [&] {
      for (Dev<float>* d : {&q, &k, &v, &idx}) CK(hipMemset(d->p, 0, d->n * 4));
    };
    CheckRows("Bf16FusedProj4 QSA q", q, kQsaQWidth, kQsaQWidth, reset, launch);
    CheckRows("Bf16FusedProj4 QSA idx", idx, kQsaIdxWidth, kQsaIdxWidth, reset, launch);
  }
  {
    Dev<__half> Wr((size_t)(kExperts + 1) * kHidden);
    Wr.Fill(2, 28, 0.05f);
    Dev<float> rl((size_t)kRows * (kExperts + 1));
    CheckRows("F16RouterSplit4 router", rl, kExperts + 1, kExperts + 1, [&] { CK(hipMemset(rl.p, 0, rl.n * 4)); },
              [&](int R, int r0) {
                LaunchF16RouterSplit4(Wr.p, kExperts + 1, x.p + (size_t)r0 * kHidden, kHidden,
                                      rl.p + (size_t)r0 * (kExperts + 1), kExperts + 1, R);
              });
  }
  {
    Dev<uint16_t> Wg((size_t)kMoeInter * kHidden), Wu((size_t)kMoeInter * kHidden);
    Wg.Fill(0, 29, 0.05f); Wu.Fill(0, 30, 0.05f);
    Dev<float> mid((size_t)kRows * kMoeInter);
    CheckRows("Bf16GateUpSwiglu shared expert", mid, kMoeInter, kMoeInter, [&] { CK(hipMemset(mid.p, 0, mid.n * 4)); },
              [&](int R, int r0) {
                LaunchBf16GateUpSwiglu(Wg.p, Wu.p, kMoeInter, x.p + (size_t)r0 * kHidden, kHidden,
                                       mid.p + (size_t)r0 * kMoeInter, kMoeInter, R);
              });
  }
  {
    Dev<uint16_t> Wh((size_t)kVocab * kHidden);
    Wh.Fill(0, 31, 0.05f);
    Dev<float> lg((size_t)kRows * kVocab);
    CheckRows("Bf16Linear lm head", lg, kVocab, kVocab, [&] { CK(hipMemset(lg.p, 0, lg.n * 4)); },
              [&](int R, int r0) {
                LaunchBf16Linear(Wh.p, kVocab, kHidden, x.p + (size_t)r0 * kHidden, kHidden,
                                 lg.p + (size_t)r0 * kVocab, kVocab, nullptr, R, false, false);
              });
  }
  {
    // Square O=I=2048 with plain float32 inputs (as MtpPrepKernel RMSNorm mN_ -> mtp.fc_hidden): must stay bitwise
    // identical across R=1..16 (rounding x to fp16 for R=5..8 fails this check).
    Dev<float> xf32((size_t)kRows * kHidden);
    xf32.Fill(4, 32, 1.f);
    Dev<uint16_t> Wsq((size_t)kHidden * kHidden);
    Wsq.Fill(0, 33, 0.05f);
    Dev<float> ysq((size_t)kRows * kHidden);
    CheckRows("Bf16Linear square float-x (O=2048, I=2048, MTP fc_hidden)", ysq, kHidden, kHidden,
              [&] { CK(hipMemset(ysq.p, 0, ysq.n * 4)); },
              [&](int R, int r0) {
                LaunchBf16Linear(Wsq.p, kHidden, kHidden, xf32.p + (size_t)r0 * kHidden, kHidden,
                                 ysq.p + (size_t)r0 * kHidden, kHidden, nullptr, R, false, false);
              });
    // DFlash2 q_proj / o_proj fixed R=8 opt-in must dispatch Bf16SquareSplit4R8Kernel bitwise (D-M1).
    Dev<float> yd_opt((size_t)8 * kHidden), yd_ref((size_t)8 * kHidden);
    LaunchBf16Linear(Wsq.p, kHidden, kHidden, xf32.p, kHidden, yd_opt.p, kHidden, nullptr, 8, false, false, nullptr, true);
    Bf16SquareSplit4R8Kernel<<<(kHidden + 1) / 2, 256>>>(Wsq.p, kHidden, xf32.p, kHidden, yd_ref.p, kHidden, 8);
    CK(hipGetLastError());
    const auto v_opt = yd_opt.Get();
    const auto v_ref = yd_ref.Get();
    Expect(std::memcmp(v_opt.data(), v_ref.data(), v_opt.size() * sizeof(float)) == 0,
           "Bf16Linear DFlash2 square fp16-R8 opt-in matches Bf16SquareSplit4R8Kernel bitwise");
  }
}

// Diagnostic for a MoE failure: which stage (gate-up mid or down dn) differs, and for which experts (one row or
// several rows of the launch). Prints only; the verdict is the MoeCase check.
void MoeStages(Fp8ExpertPtrs* experts, Dev<int>& sel, const std::vector<int>& sel_host, Dev<int>& u_exp, Dev<int>& u_off,
               Dev<int>& u_rows, Dev<int>& slot_map, Dev<int>& num_unique, Dev<float>& x, Dev<float>& mid,
               Dev<float>& dn) {
  auto run = [&](int R, int r0) {
    Fp8MoeUniqueKernel<<<1, kExperts>>>(sel.p + r0 * kTopK, R, u_exp.p, u_off.p, u_rows.p, slot_map.p, num_unique.p);
    LaunchFp8MoeDecode(experts, u_exp.p, u_off.p, u_rows.p, num_unique.p, x.p + (size_t)r0 * kHidden, mid.p, dn.p,
                       std::min(R * kTopK, kExperts), R);
  };
  std::vector<std::vector<float>> m1(kRows * kTopK), d1(kRows * kTopK);
  for (int r = 0; r < kRows; ++r) {
    run(1, r);
    const auto sm = slot_map.Get(); const auto mv = mid.Get(); const auto dv = dn.Get();
    for (int k = 0; k < kTopK; ++k) {
      const int s = sm[k];
      m1[r * kTopK + k].assign(mv.begin() + (size_t)s * kMoeInter, mv.begin() + (size_t)(s + 1) * kMoeInter);
      d1[r * kTopK + k].assign(dv.begin() + (size_t)s * kHidden, dv.begin() + (size_t)(s + 1) * kHidden);
    }
  }
  for (int R = 2; R <= kRows; R *= 2) {
    run(R, 0);
    const auto sm = slot_map.Get(); const auto mv = mid.Get(); const auto dv = dn.Get();
    int mid_bad[2] = {0, 0}, dn_bad[2] = {0, 0}, slots[2] = {0, 0};
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < kTopK; ++k) {
        int cnt = 0;
        for (int i = 0; i < R * kTopK; ++i) cnt += sel_host[i] == sel_host[r * kTopK + k];
        const int shared = cnt > 1;
        const int s = sm[r * kTopK + k];
        ++slots[shared];
        mid_bad[shared] += std::memcmp(mv.data() + (size_t)s * kMoeInter, m1[r * kTopK + k].data(), 4 * kMoeInter) != 0;
        dn_bad[shared] += std::memcmp(dv.data() + (size_t)s * kHidden, d1[r * kTopK + k].data(), 4 * kHidden) != 0;
      }
    std::printf("diag MoE R=%d: one-row experts %d slots (mid differs %d, dn differs %d); shared experts %d slots "
                "(mid differs %d, dn differs %d)\n", R, slots[0], mid_bad[0], dn_bad[0], slots[1], mid_bad[1], dn_bad[1]);
  }
}

void MoeCase() {
  // Routed FP8 experts (unique grouping, gate-up, down) and the fused shared down + combine into H. Experts share
  // 8 weight sets (the arithmetic does not depend on the expert index). Rows choose overlapping experts, so an
  // R-row launch has experts with cnt > 1 rows, as real batches do.
  constexpr int kSets = 8;
  Dev<uint8_t> wg((size_t)kSets * kMoeInter * kHidden), wu((size_t)kSets * kMoeInter * kHidden),
      wd((size_t)kSets * kHidden * kMoeInter);
  Dev<float> sg((size_t)kSets * Fp8Grid(kMoeInter) * Fp8Grid(kHidden)), su(sg.n),
      sd((size_t)kSets * Fp8Grid(kHidden) * Fp8Grid(kMoeInter));
  wg.Fill(3, 41, 1.f); wu.Fill(3, 42, 1.f); wd.Fill(3, 43, 1.f);
  sg.Fill(5, 44, 0.002f); su.Fill(5, 45, 0.002f); sd.Fill(5, 46, 0.002f);
  std::vector<Fp8ExpertPtrs> host(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    const int s = e % kSets;
    host[e].w[0] = wg.p + (size_t)s * kMoeInter * kHidden;
    host[e].w[1] = wu.p + (size_t)s * kMoeInter * kHidden;
    host[e].w[2] = wd.p + (size_t)s * kHidden * kMoeInter;
    host[e].scale[0] = sg.p + (size_t)s * Fp8Grid(kMoeInter) * Fp8Grid(kHidden);
    host[e].scale[1] = su.p + (size_t)s * Fp8Grid(kMoeInter) * Fp8Grid(kHidden);
    host[e].scale[2] = sd.p + (size_t)s * Fp8Grid(kHidden) * Fp8Grid(kMoeInter);
  }
  Fp8ExpertPtrs* experts = nullptr;
  CK(hipMalloc(&experts, sizeof(Fp8ExpertPtrs) * kExperts));
  CK(hipMemcpy(experts, host.data(), sizeof(Fp8ExpertPtrs) * kExperts, hipMemcpyHostToDevice));
  std::vector<int> sel_host(kRows * kTopK);
  // The router gives kTopK distinct experts per row: a duplicate would be an input no forward pass makes.
  for (int r = 0; r < kRows; ++r)
    for (int k = 0; k < kTopK; ++k) {
      int e = (k < 4) ? (7 * k + 3) % kExperts : (37 * r + 11 * k) % kExperts;
      while (std::find(sel_host.begin() + r * kTopK, sel_host.begin() + r * kTopK + k, e) != sel_host.begin() + r * kTopK + k)
        e = (e + 1) % kExperts;
      sel_host[r * kTopK + k] = e;
    }
  Dev<int> sel(sel_host.size()), u_exp(kExperts), u_off(kExperts + 1), u_rows(kPackedRows * kTopK),
      slot_map(kPackedRows * kTopK), num_unique(1);
  sel.Set(sel_host);
  Dev<float> x((size_t)kRows * kHidden), wts((size_t)kRows * kSlots), post((size_t)kRows * kStreams),
      mid((size_t)kPackedRows * kTopK * kMoeInter), dn((size_t)kPackedRows * kTopK * kHidden),
      shg((size_t)kRows * kMoeInter), shu((size_t)kRows * kMoeInter), shdn((size_t)kRows * kHidden),
      H((size_t)kRows * kWide), H0((size_t)kRows * kWide);
  Dev<uint16_t> Wsg((size_t)kMoeInter * kHidden), Wsu(Wsg.n), Wsd((size_t)kHidden * kMoeInter);
  x.Fill(1, 47, 1.f); wts.Fill(5, 48, 0.2f); post.Fill(5, 49, 1.f); H0.Fill(4, 50, 2.f);
  Wsg.Fill(0, 51, 0.05f); Wsu.Fill(0, 52, 0.05f); Wsd.Fill(0, 53, 0.05f);
  // Row r of a launch at r0 reads x, sel, wts and post of row r0 + r, as Block passes its packed rows.
  CheckRows("FP8 routed MoE + shared expert + combine into H", H, kWide, kWide,
            [&] { CK(hipMemcpy(H.p, H0.p, H.n * 4, hipMemcpyDeviceToDevice)); },
            [&](int R, int r0) {
              Fp8MoeUniqueKernel<<<1, kExperts>>>(sel.p + r0 * kTopK, R, u_exp.p, u_off.p, u_rows.p, slot_map.p,
                                                  num_unique.p);
              const int max_u = std::min(R * kTopK, kExperts);
              LaunchFp8MoeDecode(experts, u_exp.p, u_off.p, u_rows.p, num_unique.p, x.p + (size_t)r0 * kHidden, mid.p,
                                 dn.p, max_u, R);
              if (R > kMaxRows) {
                LaunchBf16FusedProj2Split4(Wsg.p, kMoeInter, shg.p + (size_t)r0 * kMoeInter, Wsu.p, kMoeInter,
                                           shu.p + (size_t)r0 * kMoeInter, x.p + (size_t)r0 * kHidden, kHidden, R);
                SwigluKernel<<<((size_t)R * kMoeInter + 255) / 256, 256>>>(
                    shg.p + (size_t)r0 * kMoeInter, shu.p + (size_t)r0 * kMoeInter, shg.p + (size_t)r0 * kMoeInter,
                    (size_t)R * kMoeInter);
                LaunchBf16Linear(Wsd.p, kHidden, kMoeInter, shg.p + (size_t)r0 * kMoeInter, kMoeInter,
                                 shdn.p + (size_t)r0 * kHidden, kHidden, nullptr, R, false, false);
                Fp8MoeCombineKernel<false><<<dim3((kHidden + 255) / 256, R), 256>>>(
                    dn.p, shdn.p + (size_t)r0 * kHidden, slot_map.p, wts.p + (size_t)r0 * kSlots,
                    post.p + (size_t)r0 * kStreams, H.p + (size_t)r0 * kWide, kWide, R);
              } else {
                LaunchBf16GateUpSwiglu(Wsg.p, Wsu.p, kMoeInter, x.p + (size_t)r0 * kHidden, kHidden,
                                       shg.p + (size_t)r0 * kMoeInter, kMoeInter, R);
                LaunchFp8MoeSharedDownCombine(Wsd.p, shg.p + (size_t)r0 * kMoeInter, dn.p, slot_map.p,
                                              wts.p + (size_t)r0 * kSlots, post.p + (size_t)r0 * kStreams,
                                              H.p + (size_t)r0 * kWide, kWide, R, false);
              }
            });
  // The ablation store of the same path: out gets the combined sum and ys the shared output before its gate.
  Dev<float> y((size_t)kRows * kHidden), ys((size_t)kRows * kHidden);
  auto ablate_reset = [&] { CK(hipMemset(y.p, 0, y.n * 4)); CK(hipMemset(ys.p, 0, ys.n * 4)); };
  auto ablate_launch = [&](int R, int r0) {
    Fp8MoeUniqueKernel<<<1, kExperts>>>(sel.p + r0 * kTopK, R, u_exp.p, u_off.p, u_rows.p, slot_map.p, num_unique.p);
    LaunchFp8MoeDecode(experts, u_exp.p, u_off.p, u_rows.p, num_unique.p, x.p + (size_t)r0 * kHidden, mid.p, dn.p,
                       std::min(R * kTopK, kExperts), R);
    if (R > kMaxRows) {
      LaunchBf16FusedProj2Split4(Wsg.p, kMoeInter, shg.p + (size_t)r0 * kMoeInter, Wsu.p, kMoeInter,
                                 shu.p + (size_t)r0 * kMoeInter, x.p + (size_t)r0 * kHidden, kHidden, R);
      SwigluKernel<<<((size_t)R * kMoeInter + 255) / 256, 256>>>(
          shg.p + (size_t)r0 * kMoeInter, shu.p + (size_t)r0 * kMoeInter, shg.p + (size_t)r0 * kMoeInter,
          (size_t)R * kMoeInter);
      LaunchBf16Linear(Wsd.p, kHidden, kMoeInter, shg.p + (size_t)r0 * kMoeInter, kMoeInter,
                       ys.p + (size_t)r0 * kHidden, kHidden, nullptr, R, false, false);
      Fp8MoeCombineKernel<true><<<dim3((kHidden + 255) / 256, R), 256>>>(
          dn.p, ys.p + (size_t)r0 * kHidden, slot_map.p, wts.p + (size_t)r0 * kSlots, nullptr,
          y.p + (size_t)r0 * kHidden, kHidden, R);
    } else {
      LaunchBf16GateUpSwiglu(Wsg.p, Wsu.p, kMoeInter, x.p + (size_t)r0 * kHidden, kHidden,
                             shg.p + (size_t)r0 * kMoeInter, kMoeInter, R);
      LaunchFp8MoeSharedDownCombine(Wsd.p, shg.p + (size_t)r0 * kMoeInter, dn.p, slot_map.p,
                                    wts.p + (size_t)r0 * kSlots, nullptr, y.p + (size_t)r0 * kHidden, kHidden, R, true,
                                    ys.p + (size_t)r0 * kHidden);
    }
  };
  CheckRows("FP8 routed MoE + shared expert, ablation store (out)", y, kHidden, kHidden, ablate_reset, ablate_launch);
  CheckRows("FP8 routed MoE + shared expert, ablation store (ys, shared output)", ys, kHidden, kHidden, ablate_reset,
            ablate_launch);
  if (g_fails) MoeStages(experts, sel, sel_host, u_exp, u_off, u_rows, slot_map, num_unique, x, mid, dn);
  CK(hipFree(experts));
}

void HcCase() {
  // The int8 HC read of every decode and verify pass (LaunchHcQ8Rows): x and post of each row.
  constexpr int M = kRank + kStreams;
  const size_t fn_bytes = Hc8Bytes(M, kWide, kHc8FnGroup), up_bytes = Hc8Bytes(kWide, kRank, kHc8UpGroup);
  Dev<uint8_t> fn(fn_bytes), up(up_bytes);
  fn.Fill(3, 61, 1.f); up.Fill(3, 62, 1.f);
  // fp16 scales: small positive values (the random bytes above are not valid fp16 scales).
  auto scales = [](Dev<uint8_t>& block, size_t offset, size_t count, uint32_t seed) {
    std::vector<_Float16> s(count);
    uint32_t v = seed;
    for (auto& f : s) { v = v * 1664525u + 1013904223u; f = (_Float16)(0.0005f + 0.001f * (float)(v >> 8) / 16777216.f); }
    CK(hipMemcpy(block.p + offset, s.data(), count * 2, hipMemcpyHostToDevice));
  };
  scales(fn, Hc8ScaleOffset(M, kWide), Hc8Tiles(M) * 16 * (kWide / kHc8FnGroup), 63);
  scales(up, Hc8ScaleOffset(kWide, kRank), Hc8Tiles(kWide) * 16 * (kRank / kHc8UpGroup), 64);
  Dev<float> w1(kWide), H((size_t)kRows * kWide), x((size_t)kRows * kHidden), post((size_t)kRows * kStreams);
  w1.Fill(5, 65, 1.f); H.Fill(4, 66, 2.f);
  Dev<float> part((size_t)4 * kStreams * kHcWRows * kHcWPad), pss((size_t)4 * kStreams * kHcWRows);
  HcWScratch sc{};
  sc.part = part.p;
  sc.pss = pss.p;
  HcW8 q8{fn.p, up.p};
  auto launch = [&](int R, int r0) {
    LaunchHcQ8Rows(q8, M, w1.p, H.p + (size_t)r0 * kWide, R, x.p + (size_t)r0 * kHidden, post.p + (size_t)r0 * kStreams,
                   sc);
  };
  auto reset = [&] { CK(hipMemset(x.p, 0, x.n * 4)); CK(hipMemset(post.p, 0, post.n * 4)); };
  CheckRows("HcQ8 read x", x, kHidden, kHidden, reset, launch);
  CheckRows("HcQ8 read post", post, kStreams, kStreams, reset, launch);
}

// The loader can split a row across more lanes, but the FP32 sum tree and WMMA order must stay fixed.
void PrefillHcCase() {
  constexpr int stride = kWide + 64, max_rows = 1798;
  Dev<__half> h(size_t(max_rows) * stride);
  h.Fill(2, 67, 2.f);
  const auto* input = reinterpret_cast<const float*>(h.p);
  for (int m : {kRank, kRank + kStreams}) {
    Dev<__half> fn(m * kWide), fnf(((m + 15) / 16) * 16 * kWide);
    fn.Fill(2, 68, .02f);
    LaunchHcFragFn(fn.p, m, fnf.p);
    for (int rows : {17, 1023, 1024, max_rows}) {
      const int shape = rows == 17 ? max_rows : rows;
      Dev<float> dots(rows * m * kStreams), ss(rows * kStreams);
      PrefillHcDotsWsKernel<64, 0, true, 2, 2, false, 4, true, true>
          <<<kStreams * ((rows + 63) / 64), (kHcWsCompute + 2) * 32>>>(fnf.p, m, input, dots.p, ss.p, rows, stride);
      CK(hipGetLastError());
      const auto ref_dots = dots.Get(), ref_ss = ss.Get();
      CK(hipMemset(dots.p, 0xff, dots.n * sizeof(float)));
      CK(hipMemset(ss.p, 0xff, ss.n * sizeof(float)));
      LaunchPrefillHcDots(false, false, shape, fn.p, fnf.p, m, input, dots.p, ss.p, rows, stride, true);
      CK(hipGetLastError());
      const auto got_dots = dots.Get(), got_ss = ss.Get();
      Expect(!std::memcmp(got_dots.data(), ref_dots.data(), dots.n * sizeof(float)) &&
                 !std::memcmp(got_ss.data(), ref_ss.data(), ss.n * sizeof(float)),
             "FP16 HC dots and sum of squares, rows=" + std::to_string(rows) + " M=" + std::to_string(m));
    }
  }
}

}  // namespace

int main() {
  MtpStackCase();
  OprojCases();
  ProjCases();
  MoeCase();
  HcCase();
  PrefillHcCase();
  std::printf("qwen4_batch_rows_test: %s (%d failed)\n", g_fails ? "FAIL" : "PASS", g_fails);
  return g_fails ? 1 : 0;
}
